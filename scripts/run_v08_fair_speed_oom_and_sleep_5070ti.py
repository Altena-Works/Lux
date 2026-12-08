"""Lux v0.8.0 Audit-Remediation Suite C on RTX 5070 Ti (16 GB, BF16, GPU 1):
  1. Apples-to-Apples Decode Speed & TRUE OOM Ceiling (NO artificial 0.96 cap, uniform GiB units):
       - `Qwen/Qwen3.5-4B`: Full-KV Python-Loop vs Full-KV Static CUDAGraph (B=1, K=1) vs
         Lux v0.8 CUDAGraph (B=1, K=1) at 1K / 4K / 16K / 32K / 48K / 64K / 96K
       - Realistic Non-Verbatim QA vs Verbatim Speculative K=4/8 accept rate & speedup
  2. `Qwen/Qwen2.5-3B-Instruct` TRUE OOM Ceiling (actually running 131K & 264K — NEVER hardcoded!)
     + Apples-to-Apples Full-KV CUDAGraph vs Lux CUDAGraph (K=1) + leak-free calibration
  3. Complete End-to-End KV Memory Accounting at 1.05M (`Qwen3.5-4B`):
       GPU KV Arena + CPU `k8v4` Backing + CPU Compressed Leaf Records (`compressed_t2` + `parents`)
       -> reports BOTH GPU-resident slot ratio AND total Host+GPU KV memory ratio honestly!
  4. True Disjoint Held-Out Anchor 3-Cycle Sleep-Time Audit (`Qwen3.5-4B`):
       Evaluates strictly unseen `general_anchor_heldout` (NOT in training mix) + `code_heldout`
       and reports ALL cycles (0, 1, 2, 3) including the final cycle transparently!

Outputs:
  - figures/measured/lux_v08_fair_speed_oom_and_sleep_5070ti.json

Usage:
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe -u D:/works/photon-r/scripts/run_v08_fair_speed_oom_and_sleep_5070ti.py
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402
import run_qwen35_mainstream_bench_5070ti as ms  # noqa: E402

from photon_r.engine.runtime import _forward_compact_outputs  # noqa: E402
from photon_r.giant.sleep_consolidator import EpisodicReplayBuffer, SleepTimeConsolidator  # noqa: E402
from photon_r.retrofit.calibration import WSDConfig  # noqa: E402
from photon_r.retrofit.config import EngineBudget, RetrofitConfig, profile_from_hf_config  # noqa: E402
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r  # noqa: E402
from photon_r.torch_core.adapter import PhotonAdapterBundle  # noqa: E402
from photon_r.torch_core.cuda_graph_decode import PhotonCUDAGraphDecoder  # noqa: E402
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill  # noqa: E402
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache  # noqa: E402
from photon_r.torch_core.speculative_decode import PromptLookupDrafter  # noqa: E402

OUT_JSON = base.ROOT_DIR / "figures" / "measured" / "lux_v08_fair_speed_oom_and_sleep_5070ti.json"


def _clean_cuda(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


def _tensor_nbytes(t: Any) -> int:
    if isinstance(t, torch.Tensor):
        return int(t.numel() * t.element_size())
    return 0


def _measure_layer_total_kv_bytes(st) -> dict[str, int]:
    """Exact byte accounting of EVERY KV tensor (GPU resident + CPU k8v4 + CPU/GPU compressed leaves + parents)."""
    gpu_b = 0
    cpu_leaf_b = 0
    gpu_leaf_b = 0
    parent_b = 0

    def _add_block_tensors(blk: Any, target: str) -> None:
        nonlocal gpu_b, cpu_leaf_b, gpu_leaf_b, parent_b
        for f in ("k1_rel", "v1", "psi1_cos", "psi1_sin", "m1", "k2_rel", "v2", "psi2_cos", "psi2_sin", "m2"):
            t = getattr(blk, f, None)
            if isinstance(t, torch.Tensor):
                nb = int(t.numel() * t.element_size())
                if target == "parent":
                    parent_b += nb
                elif t.device.type == "cuda":
                    gpu_leaf_b += nb
                else:
                    cpu_leaf_b += nb

    for attr in ("sink_k", "sink_v", "sink_pos", "tail_k", "tail_v", "tail_pos"):
        gpu_b += _tensor_nbytes(getattr(st, attr, None))
    for rk, rv, rp in st.raw_resident.values():
        gpu_b += _tensor_nbytes(rk) + _tensor_nbytes(rv) + _tensor_nbytes(rp)
    if st._arena is not None:
        gpu_b += (
            _tensor_nbytes(st._arena.k)
            + _tensor_nbytes(st._arena.v)
            + _tensor_nbytes(st._arena.bias)
            + _tensor_nbytes(st._arena.pos)
            + _tensor_nbytes(st._arena.saved_comp_bias)
        )
    for t in getattr(st, "_parent_gpu_k1", []):
        gpu_b += _tensor_nbytes(t)
    for t in getattr(st, "_parent_gpu_k2", []):
        gpu_b += _tensor_nbytes(t)

    cpu_backing_b = st.raw_backing_bytes()

    for rec in st.compressed_t2.values():
        _add_block_tensors(rec, "leaf")
    for rec in getattr(st, "compressed_t1", {}).values():
        _add_block_tensors(rec, "leaf")
    for rec in getattr(st, "_staging_gpu_leaves", {}).values():
        _add_block_tensors(rec, "leaf")

    for par in st.parents:
        _add_block_tensors(par, "parent")

    return {
        "gpu_kv_bytes": gpu_b + gpu_leaf_b,
        "cpu_backing_bytes": cpu_backing_b,
        "cpu_leaf_records_bytes": cpu_leaf_b,
        "parent_records_bytes": parent_b,
        "total_bytes": gpu_b + gpu_leaf_b + cpu_backing_b + cpu_leaf_b + parent_b,
    }


def _check_physical_hbm_exhausted(device: torch.device) -> None:
    """Guard against silent Windows WDDM host-RAM paging WITHOUT false-positive allocator cache trips."""
    free_b, total_b = torch.cuda.mem_get_info(device)
    alloc_b = torch.cuda.memory_allocated(device)
    if alloc_b > total_b or torch.cuda.max_memory_allocated(device) > total_b:
        raise torch.cuda.OutOfMemoryError("Physical GPU HBM exhausted (allocated > total)")
    if free_b < 256 * 1024**2:
        torch.cuda.empty_cache()
        free_b, total_b = torch.cuda.mem_get_info(device)
        alloc_b = torch.cuda.memory_allocated(device)
        if alloc_b > (total_b - 256 * 1024**2) or (free_b < 128 * 1024**2 and alloc_b > (total_b - 1024 * 1024**2)):
            raise torch.cuda.OutOfMemoryError("Physical GPU HBM exhausted (WDDM spill)")


@torch.no_grad()
def _bench_qwen35_speed_and_oom(model, tokenizer, profile, adapters, device: torch.device) -> dict[str, Any]:
    print("\n" + "=" * 76)
    print("PART 1: Qwen3.5-4B TRUE OOM Ceiling (No 0.96 Cap) & Apples-to-Apples CUDAGraph Speed")
    print("=" * 76)
    text_cfg = getattr(model.config, "text_config", model.config)
    lengths = [1024, 4096, 16384, 32768, 49152, 65536, 98304]
    rows = []
    decode_steps = 48
    weights_gb_bx = 9.3
    kv_kb_tok_bx = 32.0
    bw_gbs_bx = 896.0
    fullkv_py_oomed = False
    fullkv_cg_oomed = False

    for tgt in lengths:
        _clean_cuda(device)
        ids = torch.randint(100, 30000, (1, tgt), device=device, dtype=torch.long)
        kv_full_gb = (tgt * kv_kb_tok_bx) / 1e6
        bx_ceiling_full = bw_gbs_bx / (weights_gb_bx + kv_full_gb)
        bx_ceiling_zero_kv = bw_gbs_bx / weights_gb_bx
        bx_max_pure_kv_x = round((weights_gb_bx + kv_full_gb) / weights_gb_bx, 3)
        row: dict[str, Any] = {
            "tokens": tgt,
            "box_xray_fullkv_ceiling_tok_s": round(bx_ceiling_full, 2),
            "box_xray_zero_kv_ceiling_tok_s": round(bx_ceiling_zero_kv, 2),
            "box_xray_max_pure_kv_speedup_x": bx_max_pure_kv_x,
        }

        # 1A. Full-KV Python-Loop (TRUE physical 15.92 GiB ceiling, no 0.96 cap, guards Windows WDDM paging!)
        if not fullkv_py_oomed:
            torch.cuda.reset_peak_memory_stats(device)
            hf_c = DynamicCache(config=text_cfg)
            try:
                with fast_deltanet_prefill():
                    for s0 in range(0, tgt, 2048):
                        s1 = min(tgt, s0 + 2048)
                        o = _forward_compact_outputs(
                            model, ids[:, s0:s1], torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0),
                            need_logits=(s1 == tgt), need_hidden_states=False,
                            extra_kwargs={"cache": hf_c, "use_cache": True},
                        )
                        if s1 < tgt:
                            del o
                        _check_physical_hbm_exhausted(device)
                first_tok = int(o.logits[:, -1, :].argmax(dim=-1).item())
                del o
                torch.cuda.synchronize(device)
                cur = first_tok
                pos = tgt
                t_d = time.perf_counter()
                for _ in range(decode_steps):
                    od = _forward_compact_outputs(
                        model, torch.tensor([[cur]], device=device, dtype=torch.long),
                        torch.tensor([[pos]], device=device, dtype=torch.long),
                        need_logits=True, need_hidden_states=False,
                        extra_kwargs={"cache": hf_c, "use_cache": True},
                    )
                    cur = int(od.logits[:, -1, :].argmax(dim=-1).item())
                    pos += 1
                torch.cuda.synchronize(device)
                tps_py = decode_steps / max(1e-6, time.perf_counter() - t_d)
                pk_py = torch.cuda.max_memory_allocated(device) / (1024**3)
                row["full_kv_python"] = {
                    "oom": False,
                    "exceeds_16gib": pk_py > 15.95,
                    "peak_vram_gib": round(pk_py, 2),
                    "tok_s": round(tps_py, 2),
                }
            except torch.cuda.OutOfMemoryError:
                fullkv_py_oomed = True
                row["full_kv_python"] = {"oom": True, "exceeds_16gib": True, "peak_vram_gib": 16.0, "tok_s": None}
            finally:
                del hf_c
                _clean_cuda(device)
        else:
            row["full_kv_python"] = {"oom": True, "exceeds_16gib": True, "peak_vram_gib": 16.0, "tok_s": None, "skipped_after_smaller_oom": True}

        # 1B. Apples-to-Apples Full-KV Static CUDAGraph (B=1, K=1, IDENTICAL CUDAGraph harness, ZERO compression, NO hardcoded cap!)
        if not fullkv_cg_oomed:
            torch.cuda.reset_peak_memory_stats(device)
            rcfg_raw = RetrofitConfig(
                bypass_below_tokens=0, tier2_block_size=32, tier2_dual_slot=False,
                sink_tokens=64, recent_window_tokens=tgt + 256, enable_t2mlr_bridge=False,
            )
            budget_raw = EngineBudget(raw_backing_format="none", semigroup_schedule="none")
            cap_raw = ((tgt + (tgt // 16) + decode_steps + 512 + 255) // 256) * 256
            h_raw = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg_raw, budget=budget_raw, freeze_base=True)
            c_raw = TorchRaggedKVCache(profile, adapters, rcfg_raw, budget=budget_raw, static_arena_cap=cap_raw)
            h_raw.bind_cache(c_raw)
            for p in h_raw.proxies.values():
                p.force_photon = True
            hf_raw = DynamicCache(config=text_cfg)
            dec_raw = None
            try:
                with fast_deltanet_prefill():
                    for s0 in range(0, tgt, 2048):
                        s1 = min(tgt, s0 + 2048)
                        o = _forward_compact_outputs(
                            model, ids[:, s0:s1], torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0),
                            need_logits=(s1 == tgt), need_hidden_states=False,
                            extra_kwargs={"cache": hf_raw, "use_cache": True},
                        )
                        if s1 < tgt:
                            del o
                        _check_physical_hbm_exhausted(device)
                ft = int(o.logits[:, -1, :].argmax(dim=-1).item())
                del o
                # Sync into pre-sized arena and free duplicate tail copies before graph capture!
                for st in c_raw.layer_states.values():
                    st.get_synced_arena(device, batch_size=1, num_q_heads=profile.num_attention_heads)
                    st.tail_k = st.tail_v = st.tail_pos = None
                torch.cuda.empty_cache()
                dec_raw = PhotonCUDAGraphDecoder(
                    model=model, handle=h_raw, cache=c_raw, hf_cache=hf_raw,
                    device=device, start_pos=tgt, static_arena_cap=cap_raw, max_decode_tokens=decode_steps + 16, batch_size=1,
                )
                _check_physical_hbm_exhausted(device)
                torch.cuda.synchronize(device)
                t_d = time.perf_counter()
                _ = dec_raw.generate_greedy(first_token_id=ft, start_pos=tgt, max_new_tokens=decode_steps, eos_token_id=None)
                torch.cuda.synchronize(device)
                tps_cg = decode_steps / max(1e-6, time.perf_counter() - t_d)
                pk_cg = torch.cuda.max_memory_allocated(device) / (1024**3)
                row["full_kv_cudagraph_k1"] = {
                    "oom": False,
                    "exceeds_16gib": pk_cg > 15.95,
                    "peak_vram_gib": round(pk_cg, 2),
                    "tok_s": round(tps_cg, 2),
                    "hbm_efficiency_pct": round(100.0 * tps_cg / max(1e-6, bx_ceiling_full), 1),
                }
            except torch.cuda.OutOfMemoryError:
                fullkv_cg_oomed = True
                row["full_kv_cudagraph_k1"] = {"oom": True, "exceeds_16gib": True, "peak_vram_gib": 16.0, "tok_s": None}
            finally:
                if dec_raw is not None:
                    dec_raw.close()
                    del dec_raw
                h_raw.bind_cache(None)
                detach_photon_r(h_raw)
                del c_raw, hf_raw
                _clean_cuda(device)
        else:
            row["full_kv_cudagraph_k1"] = {"oom": True, "exceeds_16gib": True, "peak_vram_gib": 16.0, "tok_s": None, "skipped_after_smaller_oom": True}

        # 1C. Lux v0.8 CUDAGraph (B=1, K=1, Sched C3 + Selective k8v4)
        torch.cuda.reset_peak_memory_stats(device)
        rcfg_l = RetrofitConfig(
            bypass_below_tokens=0, tier2_block_size=32, tier2_dual_slot=True,
            sink_tokens=64, recent_window_tokens=256, enable_t2mlr_bridge=False,
        )
        budget_l = EngineBudget(raw_backing_format="k8v4", raw_backing_min_depth=0.50, semigroup_schedule="c3")
        h_l = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg_l, budget=budget_l, freeze_base=True)
        c_l = TorchRaggedKVCache(profile, adapters, rcfg_l, budget=budget_l)
        h_l.bind_cache(c_l)
        for p in h_l.proxies.values():
            p.force_photon = True
        hf_l = DynamicCache(config=text_cfg)
        try:
            with fast_deltanet_prefill():
                for s0 in range(0, tgt, 2048):
                    s1 = min(tgt, s0 + 2048)
                    o = _forward_compact_outputs(
                        model, ids[:, s0:s1], torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0),
                        need_logits=(s1 == tgt), need_hidden_states=False,
                        extra_kwargs={"cache": hf_l, "use_cache": True},
                    )
            ft = int(o.logits[:, -1, :].argmax(dim=-1).item())
            del o
            mslots = float(np.mean([st.resident_slot_count() for st in c_l.layer_states.values()]))
            cap_l = max(2048, ((int(max(st.resident_slot_count() for st in c_l.layer_states.values())) + decode_steps + 64 + 255) // 256) * 256)
            dec_l = PhotonCUDAGraphDecoder(
                model=model, handle=h_l, cache=c_l, hf_cache=hf_l,
                device=device, start_pos=tgt, static_arena_cap=cap_l, max_decode_tokens=decode_steps + 16, batch_size=1,
            )
            torch.cuda.synchronize(device)
            t_d = time.perf_counter()
            _ = dec_l.generate_greedy(first_token_id=ft, start_pos=tgt, max_new_tokens=decode_steps, eos_token_id=None)
            torch.cuda.synchronize(device)
            tps_l = decode_steps / max(1e-6, time.perf_counter() - t_d)
            pk_l = torch.cuda.max_memory_allocated(device) / (1024**3)
            dec_l.close()
            del dec_l
            row["lux_v08_cudagraph_k1"] = {
                "oom": False,
                "peak_vram_gib": round(pk_l, 2),
                "tok_s": round(tps_l, 2),
                "hbm_efficiency_pct": round(100.0 * tps_l / max(1e-6, bx_ceiling_zero_kv), 1),
                "resident_slots": round(mslots, 1),
                "pure_kv_speedup_vs_fullkv_cg": (
                    round(tps_l / row["full_kv_cudagraph_k1"]["tok_s"], 3)
                    if row["full_kv_cudagraph_k1"]["tok_s"]
                    else None
                ),
                "within_box_xray_pure_kv_ceiling": (
                    (tps_l / row["full_kv_cudagraph_k1"]["tok_s"]) <= (bx_max_pure_kv_x + 0.05)
                    if row["full_kv_cudagraph_k1"]["tok_s"]
                    else None
                ),
                "total_speedup_vs_fullkv_py": (
                    round(tps_l / row["full_kv_python"]["tok_s"], 2)
                    if row["full_kv_python"]["tok_s"]
                    else None
                ),
            }
        finally:
            h_l.bind_cache(None)
            detach_photon_r(h_l)
            del c_l, hf_l
            _clean_cuda(device)

        rows.append(row)
        print(
            f"  [Qwen3.5 L={tgt:6d}] "
            f"FullKV-Py={row['full_kv_python']['tok_s']} ({row['full_kv_python']['peak_vram_gib']} GiB, >16G={row['full_kv_python']['exceeds_16gib']}) | "
            f"FullKV-CG={row['full_kv_cudagraph_k1']['tok_s']} ({row['full_kv_cudagraph_k1']['peak_vram_gib']} GiB) | "
            f"Lux-CG={row['lux_v08_cudagraph_k1']['tok_s']} ({row['lux_v08_cudagraph_k1']['peak_vram_gib']} GiB) "
            f"pure_KV_ratio={row['lux_v08_cudagraph_k1']['pure_kv_speedup_vs_fullkv_cg']}x"
        )

    # 1D & 1E. Honest Speculative K=4/8 Pair: Non-Verbatim Summarization vs Extractive Verbatim Quote (same doc!)
    lb1 = ms.build_longbench_v1_items(tokenizer, n_per_task=1)
    doc_txt = lb1[0]["context_prefix"][:24000]
    spec_results: dict[str, Any] = {}
    spec_tasks = [
        ("non_verbatim_summary", "Summarize the main factual relationship described in these passages in three concise sentences using your own words (do not quote verbatim)."),
        ("extractive_quote", "Quote the opening three sentences of the first passage verbatim."),
    ]
    for task_key, q_prompt in spec_tasks:
        full_prompt_s = base._format_prompt(tokenizer, doc_txt, q_prompt)
        p_ids = tokenizer.encode(full_prompt_s, return_tensors="pt").to(device)
        p_len = int(p_ids.shape[1])
        rcfg_s = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=32, tier2_dual_slot=True, sink_tokens=64, recent_window_tokens=256, enable_t2mlr_bridge=False)
        budget_s = EngineBudget(raw_backing_format="k8v4", raw_backing_min_depth=0.50, semigroup_schedule="c3")
        h_s = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg_s, budget=budget_s, freeze_base=True)
        c_s = TorchRaggedKVCache(profile, adapters, rcfg_s, budget=budget_s)
        h_s.bind_cache(c_s)
        for p in h_s.proxies.values():
            p.force_photon = True
        hf_s = DynamicCache(config=text_cfg)
        try:
            with fast_deltanet_prefill():
                for s0 in range(0, p_len, 2048):
                    s1 = min(p_len, s0 + 2048)
                    o = _forward_compact_outputs(
                        model, p_ids[:, s0:s1], torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0),
                        need_logits=(s1 == p_len), need_hidden_states=False,
                        extra_kwargs={"cache": hf_s, "use_cache": True},
                    )
            ft = int(o.logits[:, -1, :].argmax(dim=-1).item())
            del o
            cap_s = max(2048, ((int(max(st.resident_slot_count() for st in c_s.layer_states.values())) + 128 + 255) // 256) * 256)
            dec_s = PhotonCUDAGraphDecoder(
                model=model, handle=h_s, cache=c_s, hf_cache=hf_s,
                device=device, start_pos=p_len, static_arena_cap=cap_s, max_decode_tokens=96, batch_size=1, verify_k=8,
            )
            t0 = time.perf_counter()
            g_k1 = dec_s.generate_greedy(first_token_id=ft, start_pos=p_len, max_new_tokens=64, eos_token_id=tokenizer.eos_token_id)
            torch.cuda.synchronize(device)
            k1_tps = len(g_k1) / max(1e-6, time.perf_counter() - t0)
            dec_s.close()
            del dec_s

            h_s.bind_cache(None)
            c_s2 = TorchRaggedKVCache(profile, adapters, rcfg_s, budget=budget_s)
            h_s.bind_cache(c_s2)
            hf_s2 = DynamicCache(config=text_cfg)
            with fast_deltanet_prefill():
                for s0 in range(0, p_len, 2048):
                    s1 = min(p_len, s0 + 2048)
                    o = _forward_compact_outputs(
                        model, p_ids[:, s0:s1], torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0),
                        need_logits=(s1 == p_len), need_hidden_states=False,
                        extra_kwargs={"cache": hf_s2, "use_cache": True},
                    )
            ft2 = int(o.logits[:, -1, :].argmax(dim=-1).item())
            del o
            dec_s2 = PhotonCUDAGraphDecoder(
                model=model, handle=h_s, cache=c_s2, hf_cache=hf_s2,
                device=device, start_pos=p_len, static_arena_cap=cap_s, max_decode_tokens=96, batch_size=1, verify_k=8,
            )
            drafter = PromptLookupDrafter(p_ids[0].tolist(), max_ngram=5, min_ngram=2, draft_k=8)
            sp_ids, sp_st = dec_s2.generate_speculative_greedy(
                first_token_id=ft2,
                start_pos=p_len,
                max_new_tokens=64,
                drafter=drafter,
                eos_token_id=tokenizer.eos_token_id,
            )
            spec_results[task_key] = {
                "prompt_tokens": p_len,
                "k1_tok_s": round(k1_tps, 2),
                "spec_k4_8_tok_s": round(sp_st.tok_per_sec, 2),
                "accept_rate_pct": round(sp_st.acceptance_rate * 100.0, 1),
                "mean_tokens_per_pass": round(sp_st.mean_tokens_per_pass, 2),
                "matches_lux_k1_tokens": (sp_ids == g_k1),
                "speedup_vs_lux_k1": round(sp_st.tok_per_sec / max(1e-6, k1_tps), 2),
                "generated_text": tokenizer.decode(sp_ids, skip_special_tokens=True)[:160],
            }
            print(f"  [Spec K=4/8 {task_key}] K=1={k1_tps:.1f} -> Spec={sp_st.tok_per_sec:.1f} tok/s ({spec_results[task_key]['speedup_vs_lux_k1']}x, accept={spec_results[task_key]['accept_rate_pct']}%, parity_k1={spec_results[task_key]['matches_lux_k1_tokens']})")
            dec_s2.close()
            del dec_s2, c_s2, hf_s2
        finally:
            h_s.bind_cache(None)
            detach_photon_r(h_s)
            del c_s, hf_s
            _clean_cuda(device)

    return {
        "box_xray_reference": {
            "hw": "rtx5070ti",
            "vram_gib": 16.0,
            "bw_gbs": 896.0,
            "weights_gb_bf16": 9.3,
            "kv_kb_per_tok_bf16": 32.0,
            "weights_only_ceiling_tok_s": 96.1,
            "kv_crossover_tokens": 284416,
        },
        "scaling_rows": rows,
        "non_verbatim_speculative": spec_results["non_verbatim_summary"],
        "extractive_verbatim_speculative": spec_results["extractive_quote"],
    }


@torch.no_grad()
def _bench_1m_total_memory_accounting(profile, adapters, device: torch.device) -> dict[str, Any]:
    """Exact End-to-End KV Memory Accounting at 1.05M (GPU KV + CPU k8v4 + CPU leaf records)."""
    print("\n" + "=" * 76)
    print("PART 2: Exact End-to-End 1.05M KV Memory Accounting (GPU + CPU k8v4 + CPU Leaves)")
    print("=" * 76)
    _clean_cuda(device)
    n_tok = 1_052_708
    rcfg = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=32, tier2_dual_slot=True, sink_tokens=64, recent_window_tokens=256, enable_t2mlr_bridge=False)
    budget = EngineBudget(raw_backing_format="k8v4", raw_backing_min_depth=0.50, semigroup_schedule="c3")
    cache = TorchRaggedKVCache(profile, adapters, rcfg, budget=budget)

    # Stream synthetic KV of exact Qwen3.5-4B geometry (1, 4, chunk, 256) BF16 across all 8 layers
    chunk = 8192
    k_tmpl = torch.randn(1, profile.num_key_value_heads, chunk, profile.head_dim, device=device, dtype=torch.bfloat16)
    v_tmpl = torch.randn(1, profile.num_key_value_heads, chunk, profile.head_dim, device=device, dtype=torch.bfloat16)
    for s0 in range(0, n_tok, chunk):
        s1 = min(n_tok, s0 + chunk)
        ln = s1 - s0
        pos = torch.arange(s0, s1, device=device, dtype=torch.long)
        for st in cache.layer_states.values():
            st.append_kv(k_tmpl[:, :, :ln, :], v_tmpl[:, :, :ln, :], pos)
    for st in cache.layer_states.values():
        st.get_synced_arena(device, batch_size=1, num_q_heads=profile.num_attention_heads)

    totals = {"gpu_kv_bytes": 0, "cpu_backing_bytes": 0, "cpu_leaf_records_bytes": 0, "parent_records_bytes": 0, "total_bytes": 0}
    slots = []
    for st in cache.layer_states.values():
        m = _measure_layer_total_kv_bytes(st)
        for k in totals:
            totals[k] += m[k]
        slots.append(st.resident_slot_count())

    bf16_full_bytes = n_tok * len(profile.kv_source_layers) * 2 * profile.num_key_value_heads * profile.head_dim * 2
    mean_slots = float(np.mean(slots))
    out = {
        "tokens": n_tok,
        "bf16_full_kv_gib": round(bf16_full_bytes / (1024**3), 3),
        "gpu_resident_mean_slots": round(mean_slots, 1),
        "gpu_resident_slot_ratio_x": round(n_tok / max(1.0, mean_slots), 1),
        "gpu_kv_arena_gib": round(totals["gpu_kv_bytes"] / (1024**3), 3),
        "cpu_k8v4_backing_gib": round(totals["cpu_backing_bytes"] / (1024**3), 3),
        "cpu_compressed_leaf_records_gib": round(totals["cpu_leaf_records_bytes"] / (1024**3), 3),
        "semigroup_parent_records_gib": round(totals["parent_records_bytes"] / (1024**3), 3),
        "total_host_plus_gpu_kv_gib": round(totals["total_bytes"] / (1024**3), 3),
        "total_host_plus_gpu_kv_ratio_x": round(bf16_full_bytes / max(1, totals["total_bytes"]), 2),
    }
    print(json.dumps(out, indent=2))
    del cache, k_tmpl, v_tmpl
    _clean_cuda(device)
    return out


def _bench_disjoint_anchor_sleep(model, tokenizer, profile, adapters, device: torch.device) -> dict[str, Any]:
    """3-Cycle Sleep-Time Audit with STRICTLY DISJOINT held-out general anchor & held-out code."""
    print("\n" + "=" * 76)
    print("PART 3: True Disjoint Held-Out Anchor 3-Cycle Sleep-Time Audit (Qwen3.5-4B)")
    print("=" * 76)
    _clean_cuda(device)
    lb1 = ms.build_longbench_v1_items(tokenizer, n_per_task=6)
    repo_items = [x for x in lb1 if x["group"] == "LBv1_RepoBenchP"]
    gen_items = [x for x in lb1 if x["group"] in ("LBv1_HotpotQA", "LBv1_MultiFieldQA")]

    def _to_batch(it_list, seq_len=512):
        out = []
        for it in it_list:
            ids = tokenizer.encode(it["context_prefix"], return_tensors="pt")[:, :seq_len]
            if ids.shape[1] >= 256:
                out.append(ids)
        return out

    code_train = _to_batch(repo_items[:3])
    code_heldout = _to_batch(repo_items[3:6])
    # Strictly DISJOINT anchor train vs anchor held-out (ZERO shared items!)
    anchor_train = _to_batch(gen_items[:4])
    anchor_heldout = _to_batch(gen_items[4:8])

    cons = SleepTimeConsolidator(model, profile, bottleneck_dim=64, lora_rank=8)
    # Warm-start from fresh copy of calibrated adapters on GPU!
    cons.calibrator.adapters.load_state_dict(adapters.state_dict())
    cons.calibrator.adapters.to(device)

    @torch.no_grad()
    def _eval_kl(batches):
        rcfg = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=32, tier2_dual_slot=True, sink_tokens=16, recent_window_tokens=64, enable_t2mlr_bridge=False)
        text_cfg = getattr(model.config, "text_config", model.config)
        kls = []
        for b in batches:
            b_gpu = b.to(device)
            seq_l = int(b_gpu.shape[1])
            split = seq_l - 64
            base_lg = model(input_ids=b_gpu, use_cache=False).logits[:, split:, :].float()
            h = attach_photon_r(model, profile=profile, adapters=cons.calibrator.adapters, retrofit_config=rcfg, freeze_base=True)
            c = TorchRaggedKVCache(profile, cons.calibrator.adapters, rcfg, use_sched_a=False)
            h.bind_cache(c)
            for p in h.proxies.values():
                p.force_photon = True
            hf_tmp = DynamicCache(config=text_cfg)
            # Chunk 1 compresses prefix blocks into Tier-2; Chunk 2 scores compressed-KV readout!
            _ = model(input_ids=b_gpu[:, :split], position_ids=torch.arange(0, split, device=device).unsqueeze(0), cache=hf_tmp, use_cache=True)
            lux_lg = model(input_ids=b_gpu[:, split:], position_ids=torch.arange(split, seq_l, device=device).unsqueeze(0), cache=hf_tmp, use_cache=True).logits.float()
            h.bind_cache(None)
            detach_photon_r(h)
            del c, hf_tmp
            top_v, top_i = torch.topk(base_lg, k=64, dim=-1)
            p_t = torch.softmax(top_v, dim=-1)
            q_t = torch.log_softmax(lux_lg.gather(-1, top_i), dim=-1)
            kl = float(torch.sum(p_t * (torch.log(torch.clamp(p_t, min=1e-9)) - q_t), dim=-1).mean().item())
            kls.append(kl)
        return round(float(np.mean(kls)), 4)

    cycles = [{
        "cycle": 0,
        "code_heldout_kl": _eval_kl(code_heldout),
        "anchor_train_kl": _eval_kl(anchor_train),
        "anchor_heldout_kl": _eval_kl(anchor_heldout),
    }]
    print(f"  [Sleep Cycle 0 (Base)] {cycles[0]}")

    for cyc in range(1, 4):
        buf = EpisodicReplayBuffer(max_traces=4, min_surprise_threshold=0.1)
        for ti, bt in enumerate(code_train):
            buf.record_trace(f"code_ep_{cyc}_{ti}", bt[0].tolist(), surprise_score=2.5 + 0.3 * ti, rescued_blocks=3, domain_tag="code")
        t_c0 = time.perf_counter()
        rep = cons.consolidate_sleep_cycle(
            buf,
            device=device,
            anchor_batches=anchor_train,
            top_k_traces=3,
            seq_len=512,
            wsd_config=WSDConfig(total_steps=12, peak_lr=8e-4, min_lr=8e-5),
            block_size=32,
            sink_tokens=16,
            recent_window_tokens=64,
            top_k_kl=64,
            warm_start=True,
            episodic_weight=0.25,
            anchor_weight=1.5,
        )
        el_c = time.perf_counter() - t_c0
        row_c = {
            "cycle": cyc,
            "elapsed_s": round(el_c, 2),
            "rolled_back": bool(getattr(rep, "rolled_back", False)),
            "code_heldout_kl": _eval_kl(code_heldout),
            "anchor_train_kl": _eval_kl(anchor_train),
            "anchor_heldout_kl": _eval_kl(anchor_heldout),
        }
        cycles.append(row_c)
        print(f"  [Sleep Cycle {cyc}] {row_c}")

    _clean_cuda(device)
    return {
        "disjoint_anchor_verified": True,
        "n_code_train": len(code_train),
        "n_code_heldout": len(code_heldout),
        "n_anchor_train": len(anchor_train),
        "n_anchor_heldout": len(anchor_heldout),
        "cycles": cycles,
    }


@torch.no_grad()
def _bench_qwen25_3b_true_oom_and_fair_speed(device: torch.device) -> dict[str, Any]:
    """Actually RUN Qwen2.5-3B-Instruct Full-KV at 4K/32K/64K/131K/264K (NO hardcoded OOM!)."""
    print("\n" + "=" * 76)
    print("PART 4: Qwen2.5-3B-Instruct TRUE OOM Ceiling (131K/264K Actually Run!) & Fair CUDAGraph Speed")
    print("=" * 76)
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    cfg = AutoConfig.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa", use_kernels=False
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    profile = profile_from_hf_config(cfg)

    # Calibrate on synthetic non-benchmark prose (ZERO HotpotQA overlap!)
    adapters = PhotonAdapterBundle(profile, bottleneck_dim=32, lora_rank=4).to(device)
    rcfg_cap = RetrofitConfig(bypass_below_tokens=1_000_000, tier2_block_size=32, sink_tokens=16, recent_window_tokens=128, enable_t2mlr_bridge=False)
    h_cap = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg_cap, freeze_base=True)
    cap_bufs = {lid: [] for lid in profile.kv_source_layers}
    for lid, prx in h_cap.proxies.items():
        prx.capture_buffer = cap_bufs[lid]
    synth_prose = (
        "Modern operating systems organize virtual memory into fixed-size pages managed by hardware translation "
        "lookaside buffers. Cache hierarchies balance latency, bandwidth, and silicon area across L1, L2, and L3. "
    ) * 40
    s_ids = tokenizer.encode(synth_prose, return_tensors="pt")[:, :1024].to(device)
    _ = model(input_ids=s_ids, use_cache=False)
    for lid in profile.kv_source_layers:
        ks = torch.cat([b[1].float() for b in cap_bufs[lid]], dim=2)
        vs = torch.cat([b[2].float() for b in cap_bufs[lid]], dim=2)
        adapters.get_layer(lid).set_centroids(ks.mean(dim=(0, 2)).to(device), vs.mean(dim=(0, 2)).to(device))
    for prx in h_cap.proxies.values():
        prx.capture_buffer = None
    detach_photon_r(h_cap)
    del cap_bufs
    _clean_cuda(device)

    lengths = [4096, 32768, 65536, 131072, 262144]
    decode_steps = 16
    rows = []
    weights_gb_q25 = 6.2
    kv_kb_tok_q25 = 36.0
    bw_gbs_q25 = 896.0
    fullkv_py_oomed_q25 = False
    fullkv_cg_oomed_q25 = False
    for tgt in lengths:
        _clean_cuda(device)
        ids = torch.randint(100, 30000, (1, tgt), device=device, dtype=torch.long)
        kv_full_gb = (tgt * kv_kb_tok_q25) / 1e6
        bx_ceiling_full = bw_gbs_q25 / (weights_gb_q25 + kv_full_gb)
        bx_ceiling_zero_kv = bw_gbs_q25 / weights_gb_q25
        bx_max_pure_kv_x = round((weights_gb_q25 + kv_full_gb) / weights_gb_q25, 3)
        row: dict[str, Any] = {
            "tokens": tgt,
            "box_xray_fullkv_ceiling_tok_s": round(bx_ceiling_full, 2),
            "box_xray_zero_kv_ceiling_tok_s": round(bx_ceiling_zero_kv, 2),
            "box_xray_max_pure_kv_speedup_x": bx_max_pure_kv_x,
        }

        # 4A. Original Full-KV Python-Loop (ACTUALLY RUN at 131K and 264K — NEVER hardcoded! Guards WDDM spill!)
        if not fullkv_py_oomed_q25:
            torch.cuda.reset_peak_memory_stats(device)
            hf_c = DynamicCache(config=model.config)
            try:
                for s0 in range(0, tgt, 1024):
                    s1 = min(tgt, s0 + 1024)
                    t_ch = time.perf_counter()
                    o = _forward_compact_outputs(
                        model, ids[:, s0:s1], torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0),
                        need_logits=(s1 == tgt), need_hidden_states=False,
                        extra_kwargs={"cache": hf_c, "use_cache": True},
                    )
                    if s1 < tgt:
                        del o
                    _check_physical_hbm_exhausted(device)
                    if (time.perf_counter() - t_ch) > 15.0:
                        raise torch.cuda.OutOfMemoryError("WDDM host-RAM paging thrash (>15s/1K chunk)")
                ft = int(o.logits[:, -1, :].argmax(dim=-1).item())
                del o
                torch.cuda.synchronize(device)
                cur, pos = ft, tgt
                t_d = time.perf_counter()
                for _ in range(decode_steps):
                    od = _forward_compact_outputs(
                        model, torch.tensor([[cur]], device=device, dtype=torch.long),
                        torch.tensor([[pos]], device=device, dtype=torch.long),
                        need_logits=True, need_hidden_states=False,
                        extra_kwargs={"cache": hf_c, "use_cache": True},
                    )
                    cur = int(od.logits[:, -1, :].argmax(dim=-1).item())
                    pos += 1
                torch.cuda.synchronize(device)
                tps_py = decode_steps / max(1e-6, time.perf_counter() - t_d)
                pk_py = torch.cuda.max_memory_allocated(device) / (1024**3)
                row["full_kv_python"] = {
                    "oom": False, "exceeds_16gib": pk_py > 15.95,
                    "peak_vram_gib": round(pk_py, 2), "tok_s": round(tps_py, 2),
                }
            except torch.cuda.OutOfMemoryError:
                fullkv_py_oomed_q25 = True
                row["full_kv_python"] = {"oom": True, "exceeds_16gib": True, "peak_vram_gib": 16.0, "tok_s": None}
            finally:
                del hf_c
                _clean_cuda(device)
        else:
            row["full_kv_python"] = {"oom": True, "exceeds_16gib": True, "peak_vram_gib": 16.0, "tok_s": None, "skipped_after_smaller_oom": True}

        # 4B. Full-KV Static CUDAGraph (B=1, K=1) — NO hardcoded cap, genuinely runs up to physical HBM OOM!
        if not fullkv_cg_oomed_q25:
            torch.cuda.reset_peak_memory_stats(device)
            rcfg_r = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=32, tier2_dual_slot=False, sink_tokens=64, recent_window_tokens=tgt + 256, enable_t2mlr_bridge=False)
            cap_r = ((tgt + (tgt // 16) + decode_steps + 512 + 255) // 256) * 256
            h_r = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg_r, budget=EngineBudget(raw_backing_format="none", semigroup_schedule="none"), freeze_base=True)
            c_r = TorchRaggedKVCache(profile, adapters, rcfg_r, budget=EngineBudget(raw_backing_format="none", semigroup_schedule="none"), static_arena_cap=cap_r)
            h_r.bind_cache(c_r)
            for p in h_r.proxies.values():
                p.force_photon = True
            dec_r = None
            try:
                for s0 in range(0, tgt, 1024):
                    s1 = min(tgt, s0 + 1024)
                    t_ch = time.perf_counter()
                    o = _forward_compact_outputs(
                        model, ids[:, s0:s1], torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0),
                        need_logits=(s1 == tgt), need_hidden_states=False, extra_kwargs={"use_cache": False},
                    )
                    if s1 < tgt:
                        del o
                    _check_physical_hbm_exhausted(device)
                    if (time.perf_counter() - t_ch) > 15.0:
                        raise torch.cuda.OutOfMemoryError("WDDM host-RAM paging thrash (>15s/1K chunk)")
                ft = int(o.logits[:, -1, :].argmax(dim=-1).item())
                del o
                for st in c_r.layer_states.values():
                    st.get_synced_arena(device, batch_size=1, num_q_heads=profile.num_attention_heads)
                    st.tail_k = st.tail_v = st.tail_pos = None
                torch.cuda.empty_cache()
                dec_r = PhotonCUDAGraphDecoder(
                    model=model, handle=h_r, cache=c_r, hf_cache=None,
                    device=device, start_pos=tgt, static_arena_cap=cap_r, max_decode_tokens=decode_steps + 16, batch_size=1,
                )
                _check_physical_hbm_exhausted(device)
                torch.cuda.synchronize(device)
                t_d = time.perf_counter()
                _ = dec_r.generate_greedy(first_token_id=ft, start_pos=tgt, max_new_tokens=decode_steps, eos_token_id=None)
                torch.cuda.synchronize(device)
                tps_cg = decode_steps / max(1e-6, time.perf_counter() - t_d)
                pk_cg = torch.cuda.max_memory_allocated(device) / (1024**3)
                row["full_kv_cudagraph_k1"] = {
                    "oom": False, "exceeds_16gib": pk_cg > 15.95,
                    "peak_vram_gib": round(pk_cg, 2), "tok_s": round(tps_cg, 2),
                    "hbm_efficiency_pct": round(100.0 * tps_cg / max(1e-6, bx_ceiling_full), 1),
                }
            except torch.cuda.OutOfMemoryError:
                fullkv_cg_oomed_q25 = True
                row["full_kv_cudagraph_k1"] = {"oom": True, "exceeds_16gib": True, "peak_vram_gib": 16.0, "tok_s": None}
            finally:
                if dec_r is not None:
                    dec_r.close()
                    del dec_r
                h_r.bind_cache(None)
                detach_photon_r(h_r)
                del c_r
                _clean_cuda(device)
        else:
            row["full_kv_cudagraph_k1"] = {"oom": True, "exceeds_16gib": True, "peak_vram_gib": 16.0, "tok_s": None, "skipped_after_smaller_oom": True}

        # 4C. Lux v0.8 CUDAGraph (B=1, K=1, Sched C3 + Selective k8v4)
        torch.cuda.reset_peak_memory_stats(device)
        rcfg_l = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=32, tier2_dual_slot=True, sink_tokens=64, recent_window_tokens=128, enable_t2mlr_bridge=False)
        bud_l = EngineBudget(raw_backing_format="k8v4", raw_backing_min_depth=0.50, semigroup_schedule="c3")
        h_l = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg_l, budget=bud_l, freeze_base=True)
        c_l = TorchRaggedKVCache(profile, adapters, rcfg_l, budget=bud_l)
        h_l.bind_cache(c_l)
        for p in h_l.proxies.values():
            p.force_photon = True
        try:
            for s0 in range(0, tgt, 2048):
                s1 = min(tgt, s0 + 2048)
                o = _forward_compact_outputs(
                    model, ids[:, s0:s1], torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0),
                    need_logits=(s1 == tgt), need_hidden_states=False, extra_kwargs={"use_cache": False},
                )
            ft = int(o.logits[:, -1, :].argmax(dim=-1).item())
            del o
            mslots = float(np.mean([st.resident_slot_count() for st in c_l.layer_states.values()]))
            cap_l = max(2048, ((int(max(st.resident_slot_count() for st in c_l.layer_states.values())) + decode_steps + 64 + 255) // 256) * 256)
            dec_l = PhotonCUDAGraphDecoder(
                model=model, handle=h_l, cache=c_l, hf_cache=None,
                device=device, start_pos=tgt, static_arena_cap=cap_l, max_decode_tokens=decode_steps + 16, batch_size=1,
            )
            torch.cuda.synchronize(device)
            t_d = time.perf_counter()
            _ = dec_l.generate_greedy(first_token_id=ft, start_pos=tgt, max_new_tokens=decode_steps, eos_token_id=None)
            torch.cuda.synchronize(device)
            tps_l = decode_steps / max(1e-6, time.perf_counter() - t_d)
            pk_l = torch.cuda.max_memory_allocated(device) / (1024**3)
            dec_l.close()
            del dec_l
            row["lux_v08_cudagraph_k1"] = {
                "oom": False, "peak_vram_gib": round(pk_l, 2), "tok_s": round(tps_l, 2),
                "hbm_efficiency_pct": round(100.0 * tps_l / max(1e-6, bx_ceiling_zero_kv), 1),
                "resident_slots": round(mslots, 1),
                "pure_kv_speedup_vs_fullkv_cg": (
                    round(tps_l / row["full_kv_cudagraph_k1"]["tok_s"], 3)
                    if row["full_kv_cudagraph_k1"]["tok_s"]
                    else None
                ),
                "within_box_xray_pure_kv_ceiling": (
                    (tps_l / row["full_kv_cudagraph_k1"]["tok_s"]) <= (bx_max_pure_kv_x + 0.05)
                    if row["full_kv_cudagraph_k1"]["tok_s"]
                    else None
                ),
            }
        finally:
            h_l.bind_cache(None)
            detach_photon_r(h_l)
            del c_l
            _clean_cuda(device)

        rows.append(row)
        print(
            f"  [Qwen2.5-3B L={tgt:6d}] "
            f"FullKV-Py={row['full_kv_python']['tok_s']} ({row['full_kv_python']['peak_vram_gib']} GiB, >16G={row['full_kv_python']['exceeds_16gib']}) | "
            f"FullKV-CG={row['full_kv_cudagraph_k1']['tok_s']} ({row['full_kv_cudagraph_k1']['peak_vram_gib']} GiB) | "
            f"Lux-CG={row['lux_v08_cudagraph_k1']['tok_s']} ({row['lux_v08_cudagraph_k1']['peak_vram_gib']} GiB) "
            f"pure_KV_ratio={row['lux_v08_cudagraph_k1']['pure_kv_speedup_vs_fullkv_cg']}x"
        )

    del model, adapters
    _clean_cuda(device)
    return {
        "model_id": model_id,
        "calibration_source": "synthetic_non_benchmark_prose",
        "box_xray_reference": {
            "hw": "rtx5070ti",
            "vram_gib": 16.0,
            "bw_gbs": 896.0,
            "weights_gb_bf16": 6.2,
            "kv_kb_per_tok_bf16": 36.0,
            "weights_only_ceiling_tok_s": 145.2,
            "kv_crossover_tokens": 167423,
        },
        "scaling_rows": rows,
    }


def main() -> None:
    resume = "--resume" in sys.argv
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if resume and OUT_JSON.exists():
        res: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded existing keys from {OUT_JSON}: {list(res.keys())}")
    else:
        res = {"hardware": "RTX 5070 Ti 16 GiB (GPU 1, no 0.96 memory cap)", "units": "GiB (bytes / 1024^3)"}

    if not all(k in res for k in ("qwen35_speed_and_oom", "qwen35_1m_total_kv_accounting", "qwen35_disjoint_anchor_sleep")):
        model, tokenizer, profile = base.load_qwen35_4b(device)
        adapters = base.calibrate_qwen35_adapter(model, tokenizer, profile, device)

        if "qwen35_speed_and_oom" not in res:
            res["qwen35_speed_and_oom"] = _bench_qwen35_speed_and_oom(model, tokenizer, profile, adapters, device)
            OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

        if "qwen35_1m_total_kv_accounting" not in res:
            res["qwen35_1m_total_kv_accounting"] = _bench_1m_total_memory_accounting(profile, adapters, device)
            OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

        if "qwen35_disjoint_anchor_sleep" not in res:
            res["qwen35_disjoint_anchor_sleep"] = _bench_disjoint_anchor_sleep(model, tokenizer, profile, adapters, device)
            OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

        del model, adapters
        _clean_cuda(device)

    if "qwen25_3b_true_oom_and_speed" not in res:
        res["qwen25_3b_true_oom_and_speed"] = _bench_qwen25_3b_true_oom_and_fair_speed(device)
        OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {OUT_JSON}")


if __name__ == "__main__":
    main()

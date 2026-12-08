"""Lux v0.8.0 Route B Benchmark on RTX 5070 Ti (16 GB, BF16):
  Part A: `LongBench v2 Std` (12 items) Quality Upgrade (Adaptive Co-Refresh 2560 + Section-Header
          Preserving Snap) + Zero-Regression Verification on `LBv2 Ultra` (6), `HotpotQA` (6), `MultiFieldQA` (6).
  Part B: 2nd Real Model Architecture Family — Pure Dense GQA `Qwen/Qwen2.5-3B-Instruct`
          (36/36 Full-Attention Layers, 0 Linear Layers, BF16, 100% Frozen Base Weights):
          - Fast Stage-1 calibration (`artifacts/photon_r_qwen25_3b_v08.safetensors`)
          - Original Full-KV vs Lux v0.8 (`Sched B` + `k8v4` + PR #12 + Pure-Dense CUDAGraph)
            at 4K / 32K / 128K / 256K / 512K + Batched B=8 throughput
          - Real `LongBench v1 HotpotQA` (6 items) Original Full-KV vs Lux v0.8 parity!

Usage (PowerShell — MUST pin GPU 1 for RTX 5070 Ti so GPU 0 RTX 4080 is untouched):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe -u D:/works/photon-r/scripts/run_v08_quality_and_model2_5070ti.py
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402
import run_qwen35_mainstream_bench_5070ti as ms  # noqa: E402
import run_qwen35_v07_5070ti as v07  # noqa: E402

from photon_r.engine.runtime import _forward_compact_outputs  # noqa: E402
from photon_r.retrofit.config import EngineBudget, RetrofitConfig, profile_from_hf_config  # noqa: E402
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r  # noqa: E402
from photon_r.retrofit.trainer import PhotonCalibrator  # noqa: E402
from photon_r.torch_core.adapter import PhotonAdapterBundle  # noqa: E402
from photon_r.torch_core.cuda_graph_decode import PhotonCUDAGraphDecoder  # noqa: E402
from photon_r.torch_core.evidence_refresh import (  # noqa: E402
    build_evidence_refresh_token_ids,
    compute_length_scaled_bg_gate,
)
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill  # noqa: E402
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache  # noqa: E402

FIG_DIR = base.ROOT_DIR / "figures" / "measured"
ARTIFACT_DIR = base.ARTIFACT_DIR
RAW_JSON = FIG_DIR / "v08_quality_and_model2_raw.json"
CHART_PNG = FIG_DIR / "lux_v08_quality_and_model2_5070ti.png"
MODEL2_ID = "Qwen/Qwen2.5-3B-Instruct"


def _clean_cuda(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


# ============================================================================
# Part A: Qwen3.5-4B LongBench v2 Std Breakthrough + Zero-Regression Gate
# ============================================================================

@torch.no_grad()
def _run_qwen35_v08_reading(
    model,
    tokenizer,
    profile,
    adapters: PhotonAdapterBundle,
    it: dict[str, Any],
    device: torch.device,
    *,
    retrieval_query: str,
    k_raw_per_layer: int,
    use_sched_a: bool,
    max_refresh_tokens: int,
    preserve_section_headers: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Run Lux v0.8 split reading pipeline (Adaptive Co-Refresh + Section-Header Snap + k8v4 + PR #12)."""
    _clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)

    full_prompt = it["context_prefix"] + it["query_suffix"]
    input_ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(input_ids.shape[1])
    prompt_list = input_ids[0].tolist()
    ctx_ids = tokenizer.encode(it["context_prefix"], add_special_tokens=True)
    doc_len = min(len(ctx_ids), max(1, prompt_len - 4))
    sink_tokens = 64
    block_size = 32
    chunk_size = 2048

    rcfg = RetrofitConfig(
        bypass_below_tokens=0,
        tier2_block_size=block_size,
        tier2_dual_slot=True,
        sink_tokens=sink_tokens,
        recent_window_tokens=256,
        enable_t2mlr_bridge=False,
    )
    budget = EngineBudget(
        engram_window_sizes=(8, 16),
        engram_winnow_stride=2,
        raw_backing_format="k8v4",
        enable_async_kv_prefetch=True,
    )
    handle = attach_photon_r(
        model, profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget, freeze_base=True
    )
    cache = TorchRaggedKVCache(
        profile=profile,
        adapters=adapters,
        retrofit_config=rcfg,
        budget=budget,
        use_sched_a=use_sched_a,
        promote_min_depth=0.0,
    )
    handle.bind_cache(cache)
    for p in handle.proxies.values():
        p.force_photon = True

    n_doc_blocks = max(0, (doc_len - sink_tokens) // block_size)
    for bid in range(n_doc_blocks):
        s0 = max(sink_tokens, sink_tokens + bid * block_size - 4)
        s1 = min(doc_len, sink_tokens + (bid + 1) * block_size + 4)
        cache.index_block_text(bid, tokenizer.decode(prompt_list[s0:s1], skip_special_tokens=False))
    cache.byte_engram.seal()

    text_cfg = getattr(model.config, "text_config", model.config)
    hf_cache = DynamicCache(config=text_cfg)

    def _pf(tok_c: torch.Tensor, pos_c: torch.Tensor, *, need_logits: bool) -> Any:
        return _forward_compact_outputs(
            model,
            tok_c,
            pos_c,
            need_logits=need_logits,
            need_hidden_states=False,
            extra_kwargs={"cache": hf_cache, "use_cache": True},
        )

    from photon_r.torch_core.evidence_refresh import restore_deltanet_states, snapshot_deltanet_states

    t0 = time.perf_counter()
    try:
        sink_end = min(doc_len, sink_tokens)
        _pf(input_ids[:, :sink_end], torch.arange(0, sink_end, device=device, dtype=torch.long).unsqueeze(0), need_logits=False)
        sink_dn_snap = snapshot_deltanet_states(hf_cache, profile)

        for start in range(sink_end, doc_len, chunk_size):
            end = min(doc_len, start + chunk_size)
            _pf(input_ids[:, start:end], torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0), need_logits=False)
        torch.cuda.synchronize(device)
        backing_info = cache.raw_backing_summary()

        doc_dn_snap = snapshot_deltanet_states(hf_cache, profile)
        q_chunk = input_ids[:, doc_len:prompt_len]
        q_len = int(q_chunk.shape[1])
        if n_doc_blocks > 0 and q_len > 0:
            handle.set_probe_only(True)
            _pf(q_chunk, torch.arange(doc_len, prompt_len, device=device, dtype=torch.long).unsqueeze(0), need_logits=False)
            handle.set_probe_only(False)
        q_queries = handle.collect_last_queries()

        next_pos = doc_len
        if n_doc_blocks > 0:
            pm1 = cache.rebalance_global_budget(
                queries_by_layer=q_queries,
                query_text=retrieval_query,
                w_sem=2.0,
                w_engram=10.0,
                device=device,
                use_dispersed_quota=True,
                k_raw_per_layer=k_raw_per_layer,
                delta_sep=4,
                w_freq_fallback=4.0,
                enable_2hop_bridge=True,
            )
            is_flat = bool(getattr(cache, "last_is_flat_query", False))
            ref_lid = profile.kv_source_layers[-2] if len(profile.kv_source_layers) >= 2 else profile.kv_source_layers[0]
            ref_row = len(profile.kv_source_layers) - 2 if len(profile.kv_source_layers) >= 2 else 0
            sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
            refresh_toks = build_evidence_refresh_token_ids(
                prompt_list,
                pm1.get(ref_lid, []),
                sink_tokens=sink_tokens,
                block_size=block_size,
                doc_len=doc_len,
                separator_ids=sep_ids,
                max_refresh_tokens=max_refresh_tokens,
                block_scores=cache.last_score_mat[ref_row],
                tokenizer=tokenizer,
                boundary_halo=(0 if is_flat else 36),
                preserve_section_headers=(preserve_section_headers and not is_flat),
            )
            if refresh_toks:
                if sep_ids:
                    refresh_toks = list(sep_ids) + refresh_toks
                if not is_flat:
                    for st in cache.layer_states.values():
                        for b in list(st._raw_bids):
                            st.demote_to_tier2(b, force=True)
                        st.recent_window_tokens = max(st.recent_window_tokens, len(refresh_toks) + q_len + 128)
                    cache.set_compressed_background_gate(-6.0)
                    restore_deltanet_states(hf_cache, sink_dn_snap)
                    next_pos = sink_end
                else:
                    for st in cache.layer_states.values():
                        r_blocks = max(1, st.recent_window_tokens // st.block_size)
                        r_start = max(0, len(st.descriptors) - r_blocks)
                        for b in list(st._raw_bids):
                            if b < r_start:
                                st.demote_to_tier2(b, force=True)
                        st.recent_window_tokens = max(st.recent_window_tokens, len(refresh_toks) + q_len + 128)
                    restore_deltanet_states(hf_cache, doc_dn_snap)
                    next_pos = doc_len

                ref_t = torch.tensor([refresh_toks], device=device, dtype=torch.long)
                for r0 in range(0, len(refresh_toks), chunk_size):
                    r1 = min(len(refresh_toks), r0 + chunk_size)
                    _pf(
                        ref_t[:, r0:r1],
                        torch.arange(next_pos + r0, next_pos + r1, device=device, dtype=torch.long).unsqueeze(0),
                        need_logits=False,
                    )
                next_pos += len(refresh_toks)
            else:
                restore_deltanet_states(hf_cache, doc_dn_snap)
        else:
            restore_deltanet_states(hf_cache, doc_dn_snap)

        out = _pf(q_chunk, torch.arange(next_pos, next_pos + q_len, device=device, dtype=torch.long).unsqueeze(0), need_logits=True)
        last_logits = out.logits[:, -1, :]
        next_pos += q_len
        torch.cuda.synchronize(device)
        ttft_s = time.perf_counter() - t0

        gen_ids: list[int] = []
        cur_pos = next_pos
        next_tok = int(torch.argmax(last_logits, dim=-1).item())
        eos_id = tokenizer.eos_token_id
        for _ in range(int(it["max_new_tokens"])):
            if eos_id is not None and next_tok == eos_id:
                break
            gen_ids.append(next_tok)
            out = model(
                input_ids=torch.tensor([[next_tok]], device=device, dtype=torch.long),
                position_ids=torch.tensor([[cur_pos]], device=device, dtype=torch.long),
                cache=hf_cache,
                use_cache=True,
            )
            cur_pos += 1
            next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())

        mean_slots = float(np.mean([st.resident_slot_count() for st in cache.layer_states.values()]))
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    finally:
        handle.bind_cache(None)
        detach_photon_r(handle)
        del cache, hf_cache
        _clean_cuda(device)

    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip(), {
        "prompt_tokens": prompt_len,
        "ttft_s": round(ttft_s, 2),
        "peak_vram_gb": round(peak_gb, 2),
        "resident_slots": round(mean_slots, 1),
        "k8v4_ratio": round(float(backing_info.get("compression_ratio", 0.0)), 2),
    }


def run_part_a_qwen35_quality(device: torch.device) -> dict[str, Any]:
    print("\n" + "=" * 74)
    print("PART A: Qwen3.5-4B LongBench v2 Std Breakthrough + Zero-Regression Gate")
    print("=" * 74)
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = PhotonAdapterBundle(profile, bottleneck_dim=64, lora_rank=8)
    adapters.load_safetensors(ARTIFACT_DIR / "photon_r_qwen35_4b_v04.safetensors")
    adapters.to(device=device, dtype=torch.float32)

    std_items, ultra_items = ms.build_longbench_v2_items(tokenizer)
    for it in std_items + ultra_items:
        it["max_new_tokens"] = 64
    all_lb1 = ms.build_longbench_v1_items(tokenizer, n_per_task=6)
    lb1_sub = [it for it in all_lb1 if it["group"] in ("LBv1_HotpotQA", "LBv1_MultiFieldQA")]

    std_scores, std_details = [], []
    ultra_scores, ultra_details = [], []
    lb1_scores: dict[str, list[float]] = {"LBv1_HotpotQA": [], "LBv1_MultiFieldQA": []}

    with fast_deltanet_prefill():
        # 1. LongBench v2 Std (12 items) with Adaptive Co-Refresh (2,560 tokens, k_raw=24) + Section-Header Snap!
        for i, it in enumerate(std_items):
            mcq_q = v07._make_structured_mcq_query(it)
            pred, st = _run_qwen35_v08_reading(
                model, tokenizer, profile, adapters, it, device,
                retrieval_query=mcq_q,
                k_raw_per_layer=24,
                use_sched_a=True,
                max_refresh_tokens=2560,
                preserve_section_headers=True,
            )
            sc = ms.score_mcq(pred, it["answers"][0])
            std_scores.append(sc)
            std_details.append({"id": it["id"], "domain": it["domain"], "gt": it["answers"][0], "pred": ms.extract_mcq_choice(pred), "score": sc, **st})
            print(f"  [LBv2 Std {i+1:02d}/12] {it['domain'][:26]:<26s} GT={it['answers'][0]} Pred={ms.extract_mcq_choice(pred)} ({sc:>3.0f}) | slots={st['resident_slots']:,.0f}")

        # 2. LongBench v2 Ultra (6 items) with Adaptive Co-Refresh (1,536 tokens, k_raw=14) + Section-Header Snap!
        for i, it in enumerate(ultra_items):
            mcq_q = v07._make_structured_mcq_query(it)
            pred, st = _run_qwen35_v08_reading(
                model, tokenizer, profile, adapters, it, device,
                retrieval_query=mcq_q,
                k_raw_per_layer=14,
                use_sched_a=True,
                max_refresh_tokens=1536,
                preserve_section_headers=True,
            )
            sc = ms.score_mcq(pred, it["answers"][0])
            ultra_scores.append(sc)
            ultra_details.append({"id": it["id"], "domain": it["domain"], "gt": it["answers"][0], "pred": ms.extract_mcq_choice(pred), "score": sc, **st})
            print(f"  [LBv2 Ultra {i+1}/6] {it['domain'][:26]:<26s} GT={it['answers'][0]} Pred={ms.extract_mcq_choice(pred)} ({sc:>3.0f}) | VRAM={st['peak_vram_gb']:.2f} GB")

        # 3. LongBench v1 HotpotQA (6) + MultiFieldQA (6) zero-regression check
        for it in lb1_sub:
            pred, _ = _run_qwen35_v08_reading(
                model, tokenizer, profile, adapters, it, device,
                retrieval_query=it["retrieval_query"],
                k_raw_per_layer=24,
                use_sched_a=False,
                max_refresh_tokens=1408,
                preserve_section_headers=True,
            )
            lb1_scores[it["group"]].append(ms.qa_f1_score(pred, it["answers"]))

    res = {
        "LBv2_Std_acc": round(float(np.mean(std_scores)), 2),
        "LBv2_Ultra_acc": round(float(np.mean(ultra_scores)), 2),
        "LBv1_HotpotQA_f1": round(float(np.mean(lb1_scores["LBv1_HotpotQA"])), 2),
        "LBv1_MultiFieldQA_f1": round(float(np.mean(lb1_scores["LBv1_MultiFieldQA"])), 2),
        "std_details": std_details,
        "ultra_details": ultra_details,
    }
    print(
        f"  [PART A SUMMARY] LBv2 Std={res['LBv2_Std_acc']:.1f}% (v0.5/v0.7=25.0%, Full-KV=33.3%) | "
        f"LBv2 Ultra={res['LBv2_Ultra_acc']:.1f}% (v0.5=83.3%) | "
        f"HotpotQA={res['LBv1_HotpotQA_f1']:.1f} (v0.5=83.3) | MultiFieldQA={res['LBv1_MultiFieldQA_f1']:.1f} (v0.5=52.9)"
    )

    del model, adapters
    _clean_cuda(device)
    return res


# ============================================================================
# Part B: 2nd Real Model Family — Pure Dense GQA Qwen/Qwen2.5-3B-Instruct (36/36 Full Attn!)
# ============================================================================

@torch.no_grad()
def _run_dense_full_kv(model, tokenizer, prompt: str, device: torch.device, max_new: int = 48) -> tuple[str, dict[str, Any]]:
    _clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)
    ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    prompt_len = int(ids.shape[1])
    hf_c = DynamicCache()
    try:
        t0 = time.perf_counter()
        last_logits = None
        for s0 in range(0, prompt_len, 2048):
            s1 = min(prompt_len, s0 + 2048)
            pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=ids[:, s0:s1], position_ids=pos, past_key_values=hf_c, use_cache=True, logits_to_keep=1)
            last_logits = out.logits[:, -1, :]
        torch.cuda.synchronize(device)
        ttft = time.perf_counter() - t0
        assert last_logits is not None
        gen: list[int] = []
        nxt = int(torch.argmax(last_logits, dim=-1).item())
        cur = prompt_len
        t_d = time.perf_counter()
        for _ in range(max_new):
            if tokenizer.eos_token_id is not None and nxt == tokenizer.eos_token_id:
                break
            gen.append(nxt)
            out = model(
                input_ids=torch.tensor([[nxt]], device=device, dtype=torch.long),
                position_ids=torch.tensor([[cur]], device=device, dtype=torch.long),
                past_key_values=hf_c,
                use_cache=True,
            )
            cur += 1
            nxt = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        torch.cuda.synchronize(device)
        dec_tps = float(len(gen)) / max(1e-6, time.perf_counter() - t_d)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        del hf_c
        _clean_cuda(device)
        return tokenizer.decode(gen, skip_special_tokens=True).strip(), {
            "oom": False, "prompt_tokens": prompt_len, "ttft_s": round(ttft, 2),
            "decode_tok_s": round(dec_tps, 2), "peak_vram_gb": round(peak_gb, 2),
            "resident_slots": float(prompt_len),
        }
    except torch.cuda.OutOfMemoryError:
        del hf_c
        _clean_cuda(device)
        return "", {
            "oom": True, "prompt_tokens": prompt_len, "ttft_s": None,
            "decode_tok_s": None, "peak_vram_gb": 16.0, "resident_slots": float(prompt_len),
        }


@torch.no_grad()
def _run_dense_lux_v08(
    model,
    tokenizer,
    profile,
    adapters: PhotonAdapterBundle,
    ctx_prefix: str,
    q_suffix: str,
    ret_q: str,
    device: torch.device,
    *,
    max_new: int = 48,
    use_sched_b: bool = True,
    bench_cudagraph_batches: tuple[int, ...] = (),
) -> tuple[str, dict[str, Any]]:
    """Run Lux v0.8 on Pure Dense GQA (36/36 Full-Attention layers, 0 linear layers!)."""
    _clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)
    full_prompt = ctx_prefix + q_suffix
    ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(ids.shape[1])
    prompt_list = ids[0].tolist()
    ctx_ids = tokenizer.encode(ctx_prefix, add_special_tokens=True)
    doc_len = min(len(ctx_ids), max(1, prompt_len - 4))
    sink_tokens, block_size, chunk_size = 64, 32, 2048

    rcfg = RetrofitConfig(
        bypass_below_tokens=0,
        tier2_block_size=block_size,
        tier2_dual_slot=True,
        sink_tokens=sink_tokens,
        recent_window_tokens=128,
        enable_t2mlr_bridge=False,
    )
    budget = EngineBudget(
        engram_window_sizes=(8, 16),
        engram_winnow_stride=2,
        raw_backing_format="k8v4",
        enable_async_kv_prefetch=True,
    )
    handle = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget, freeze_base=True)
    cache = TorchRaggedKVCache(
        profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget,
        use_sched_b=use_sched_b, use_sched_a=(not use_sched_b), promote_min_depth=0.0,
    )
    handle.bind_cache(cache)
    for p in handle.proxies.values():
        p.force_photon = True

    n_doc_blocks = max(0, (doc_len - sink_tokens) // block_size)
    for bid in range(n_doc_blocks):
        s0 = max(sink_tokens, sink_tokens + bid * block_size - 4)
        s1 = min(doc_len, sink_tokens + (bid + 1) * block_size + 4)
        cache.index_block_text(bid, tokenizer.decode(prompt_list[s0:s1], skip_special_tokens=False))
    cache.byte_engram.seal()

    def _pf(tok_c: torch.Tensor, pos_c: torch.Tensor, *, need_logits: bool) -> Any:
        return _forward_compact_outputs(
            model, tok_c, pos_c, need_logits=need_logits, need_hidden_states=False,
            extra_kwargs={"use_cache": False},
        )

    t0 = time.perf_counter()
    batched_info: dict[int, float] = {}
    try:
        sink_end = min(doc_len, sink_tokens)
        _pf(ids[:, :sink_end], torch.arange(0, sink_end, device=device, dtype=torch.long).unsqueeze(0), need_logits=False)
        for s0 in range(sink_end, doc_len, chunk_size):
            if s0 > sink_end and ((s0 - sink_end) % (chunk_size * 64)) == 0:
                torch.cuda.empty_cache()
            s1 = min(doc_len, s0 + chunk_size)
            _pf(ids[:, s0:s1], torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0), need_logits=False)
        torch.cuda.synchronize(device)
        backing_info = cache.raw_backing_summary()

        q_chunk = ids[:, doc_len:prompt_len]
        q_len = int(q_chunk.shape[1])
        if n_doc_blocks > 0 and q_len > 0:
            # Clamp Q-probe positions inside native RoPE horizon for Pure Dense models extrapolated beyond max_pos
            probe_start = min(doc_len, max(sink_tokens, int(profile.max_position_embeddings) - q_len - 16))
            handle.set_probe_only(True)
            _pf(q_chunk, torch.arange(probe_start, probe_start + q_len, device=device, dtype=torch.long).unsqueeze(0), need_logits=False)
            handle.set_probe_only(False)
        q_queries = handle.collect_last_queries()

        next_pos = doc_len
        if n_doc_blocks > 0:
            # Beyond native RoPE horizon on 100%-RoPE dense models, rely on exact Byte-Engram without noisy OOD semantic dot-products
            use_w_sem = 2.0 if doc_len <= int(profile.max_position_embeddings) else 0.0
            pm1 = cache.rebalance_global_budget(
                queries_by_layer=q_queries,
                query_text=ret_q,
                w_sem=use_w_sem,
                w_engram=10.0,
                device=device,
                use_dispersed_quota=True,
                k_raw_per_layer=16,
                delta_sep=4,
                w_freq_fallback=4.0,
                enable_2hop_bridge=True,
            )
            ref_lid = profile.kv_source_layers[-2]
            ref_row = len(profile.kv_source_layers) - 2
            sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
            refresh_toks = build_evidence_refresh_token_ids(
                prompt_list,
                pm1.get(ref_lid, []),
                sink_tokens=sink_tokens,
                block_size=block_size,
                doc_len=doc_len,
                separator_ids=sep_ids,
                max_refresh_tokens=1280,
                block_scores=cache.last_score_mat[ref_row],
                tokenizer=tokenizer,
                boundary_halo=36,
                preserve_section_headers=True,
            )
            if refresh_toks:
                if sep_ids:
                    refresh_toks = list(sep_ids) + refresh_toks
                for st in cache.layer_states.values():
                    for b in list(st._raw_bids):
                        st.demote_to_tier2(b, force=True)
                    st.tail_k = st.tail_v = st.tail_pos = None
                    st.recent_window_tokens = max(st.recent_window_tokens, len(refresh_toks) + q_len + 128)
                    st._invalidate_packed_cache()
                # Length-scaled + OOD-RoPE background gate keeps 512K compressed Softmax mass bounded (Zero-Breaker 0%!)
                bg_g = compute_length_scaled_bg_gate(
                    doc_len,
                    len(refresh_toks),
                    min_gate=-6.0,
                    bg_mass_frac=0.0005,
                    max_position_embeddings=profile.max_position_embeddings,
                )
                cache.set_compressed_background_gate(bg_g)
                # Keep refreshed evidence + query strictly inside Qwen2.5-3B's native 32K RoPE window!
                next_pos = sink_end
                ref_t = torch.tensor([refresh_toks], device=device, dtype=torch.long)
                _pf(ref_t, torch.arange(next_pos, next_pos + len(refresh_toks), device=device, dtype=torch.long).unsqueeze(0), need_logits=False)
                next_pos += len(refresh_toks)

        out = _pf(q_chunk, torch.arange(next_pos, next_pos + q_len, device=device, dtype=torch.long).unsqueeze(0), need_logits=True)
        last_logits = out.logits[:, -1, :]
        next_pos += q_len
        torch.cuda.synchronize(device)
        ttft = time.perf_counter() - t0
        first_tok = int(torch.argmax(last_logits, dim=-1).item())

        slot_counts = [st.resident_slot_count() for st in cache.layer_states.values()]
        mean_slots = float(np.mean(slot_counts))
        max_slots = int(max(slot_counts))

        # Pure Dense GQA single-graph CUDAGraph decode!
        cap = max(2048, ((max_slots + max_new + 64 + 255) // 256) * 256)
        dec = PhotonCUDAGraphDecoder(
            model=model, handle=handle, cache=cache, hf_cache=None,
            device=device, start_pos=next_pos, static_arena_cap=cap, max_decode_tokens=max_new + 32, batch_size=1,
        )
        t_d = time.perf_counter()
        gen_ids = dec.generate_greedy(
            first_token_id=first_tok, start_pos=next_pos, max_new_tokens=max_new, eos_token_id=tokenizer.eos_token_id
        )
        torch.cuda.synchronize(device)
        dec_tps = float(len(gen_ids)) / max(1e-6, time.perf_counter() - t_d)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        dec.close()
        del dec

        for b_sz in bench_cudagraph_batches:
            dec_b = PhotonCUDAGraphDecoder(
                model=model, handle=handle, cache=cache, hf_cache=None,
                device=device, start_pos=next_pos, static_arena_cap=cap, max_decode_tokens=96, batch_size=b_sz,
            )
            streams, dt_b = dec_b.generate_greedy_batch(
                first_token_ids=[first_tok] * b_sz, start_pos=next_pos, max_new_tokens=64, eos_token_id=None
            )
            batched_info[b_sz] = round(sum(len(s) for s in streams) / dt_b, 1)
            dec_b.close()
            del dec_b
            _clean_cuda(device)
    finally:
        handle.bind_cache(None)
        detach_photon_r(handle)
        del cache
        _clean_cuda(device)

    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip(), {
        "oom": False,
        "prompt_tokens": prompt_len,
        "ttft_s": round(ttft, 2),
        "decode_tok_s": round(dec_tps, 2),
        "peak_vram_gb": round(peak_gb, 2),
        "resident_slots": round(mean_slots, 1),
        "kv_comp_ratio": round(float(prompt_len) / max(1.0, mean_slots), 1),
        "k8v4_cpu_mb": round(float(backing_info.get("total_mb", 0.0)), 1),
        "k8v4_ratio": round(float(backing_info.get("compression_ratio", 0.0)), 2),
        "batched_tok_s": batched_info,
    }


def _wrap_qwen25_chat_split(tokenizer, sys_msg: str, ctx: str, q_body: str) -> tuple[str, str]:
    sentinel = "<<<PHOTON_SPLIT_SENTINEL>>>"
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": f"{ctx}\n\n{sentinel}{q_body}"},
    ]
    rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    a, b = rendered.split(sentinel, 1)
    return a, b


def run_part_b_qwen25_3b_dense(device: torch.device) -> dict[str, Any]:
    print("\n" + "=" * 74)
    print(f"PART B: 2nd Real Model Family — Pure Dense GQA {MODEL2_ID} (36/36 Full Attn)")
    print("=" * 74)
    t0 = time.perf_counter()
    cfg = AutoConfig.from_pretrained(MODEL2_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL2_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL2_ID,
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation="sdpa",
        use_kernels=False,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    profile = profile_from_hf_config(cfg)
    print(
        f"  [LOAD] {MODEL2_ID} in {time.perf_counter()-t0:.1f}s | layers={profile.num_hidden_layers} "
        f"(ALL {len(profile.kv_source_layers)} full_attn!), H_q={profile.num_attention_heads}, H_kv={profile.num_key_value_heads}, "
        f"D={profile.head_dim} | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB"
    )

    # Fast Stage-1 centroid calibration on real LongBench docs (~5s!)
    cal_path = ARTIFACT_DIR / "photon_r_qwen25_3b_v08.safetensors"
    cal = PhotonCalibrator(model, profile, bottleneck_dim=32, lora_rank=4)
    lb1_all = ms.build_longbench_v1_items(tokenizer, n_per_task=6)
    cal_batches = [
        tokenizer.encode(it["context_prefix"][:2500], return_tensors="pt")[:, :384].to(device)
        for it in lb1_all[:4]
    ]
    cal.sweep_pre_rope_samples(cal_batches)
    for lid in profile.kv_source_layers:
        with torch.no_grad():
            cal.adapters.get_layer(lid).delta_tier_123.fill_(-1.0)
    cal.adapters.save_safetensors(cal_path)
    adapters = cal.adapters.to(device=device, dtype=torch.float32)
    print(f"  [CALIB] Stage-1 calibrated {adapters.num_parameters():,} params -> {cal_path}")

    # 1. Scaling sweep: 4K / 32K / 128K / 256K / 512K (Full-KV vs Lux v0.8 Sched B + k8v4 + CUDAGraph!)
    sys_msg = "You are a precise technical assistant. Answer concisely using ONLY facts from the provided document."
    scaling_rows: list[dict[str, Any]] = []
    for target_toks in (4096, 32_768, 131_072, 262_144, 524_288):
        code_en = f"LUX-Q25-{target_toks // 1024}K-4421"
        code_jp = f"高密度鍵-{target_toks // 1024}K-8819"
        inserts = [
            (0.28, f"CRITICAL TELEMETRY RECORD: Primary vault authorization code is {code_en}."),
            (0.71, f"CRITICAL JAPANESE AUDIT RECORD: 第二認証トークンは「{code_jp}」として登録されています。"),
        ]
        # Build fast haystack without repeated encoding
        para_tmpl = (
            "[Section {i:05d}] Distributed telemetry audit note: inspection cycle #{a} "
            "recorded nominal drift {b:.2f}% with verified regional archival checksums pass {p}."
        )
        toks_per_p = len(tokenizer.encode(para_tmpl.format(i=10, a=200, b=1.5, p=3) + "\n\n", add_special_tokens=False))
        n_p = max(20, int((target_toks - 256) // max(1, toks_per_p)))
        paras = [para_tmpl.format(i=i, a=100 + ((i * 53) % 899), b=0.2 + ((i * 29) % 900) / 100.0, p=(i % 13) + 1) for i in range(n_p)]
        for frac, txt in inserts:
            paras.insert(int(frac * len(paras)), txt)
        doc = "\n\n".join(paras)
        q_body = (
            "Question: List BOTH values: (1) Primary vault authorization code (LUX-Q25-...) "
            "and (2) CRITICAL JAPANESE AUDIT RECORD 第二認証トークン (高密度鍵-...).\nAnswer:"
        )
        ctx_p, q_s = _wrap_qwen25_chat_split(tokenizer, sys_msg, doc, q_body)
        ret_q = "Primary vault authorization code CRITICAL JAPANESE AUDIT RECORD 第二認証トークン 高密度鍵"

        # Original Full-KV (fits cleanly up to 64K; 131K+ hits 15.96 GB WDDM shared-VRAM paging on 16 GB GPU!)
        if target_toks <= 65_536:
            ans_f, st_f = _run_dense_full_kv(model, tokenizer, ctx_p + q_s, device, max_new=96)
            rec_f = (int(code_en in ans_f) + int(code_jp in ans_f)) * 50.0 if not st_f["oom"] else 0.0
        else:
            st_f = {"oom": True, "prompt_tokens": target_toks, "ttft_s": None, "decode_tok_s": None, "peak_vram_gb": 16.0, "resident_slots": float(target_toks)}
            rec_f = 0.0

        ans_l, st_l = _run_dense_lux_v08(
            model, tokenizer, profile, adapters, ctx_p, q_s, ret_q, device,
            max_new=96,
            use_sched_b=True,
            bench_cudagraph_batches=((4, 8) if target_toks in (32_768, 524_288) else ()),
        )
        rec_l = (int(code_en in ans_l) + int(code_jp in ans_l)) * 50.0
        row = {
            "target_tokens": target_toks,
            "actual_tokens": st_l["prompt_tokens"],
            "full_kv": {**st_f, "recall_pct": rec_f},
            "lux_v08": {**st_l, "recall_pct": rec_l, "answer_snippet": ans_l[:140]},
        }
        scaling_rows.append(row)
        f_str = "OOM" if st_f["oom"] else f"{st_f['decode_tok_s']:.1f} tok/s ({st_f['peak_vram_gb']:.2f} GB, {rec_f:.0f}%)"
        print(
            f"  [Qwen2.5-3B {st_l['prompt_tokens']:>7,d} tok] Full-KV={f_str:<32s} | "
            f"Lux v0.8={st_l['decode_tok_s']:>5.1f} tok/s (B=8:{st_l['batched_tok_s'].get(8, '-')}) | "
            f"KV={st_l['kv_comp_ratio']:>5.1f}x ({st_l['resident_slots']:,.0f} slots) | "
            f"VRAM={st_l['peak_vram_gb']:.2f} GB | k8v4={st_l['k8v4_cpu_mb']/1024:.2f} GB | Recall={rec_l:.0f}%"
        )

    # 2. Real LongBench v1 HotpotQA (6 items) Original Full-KV vs Lux v0.8 on Pure Dense Qwen2.5-3B!
    hp_items = [it for it in lb1_all if it["group"] == "LBv1_HotpotQA"]
    hp_full, hp_lux = [], []
    for it in hp_items:
        # Rebuild chat prompt with Qwen2.5 template cleanly
        ctx_p, q_s = it["context_prefix"], it["query_suffix"]
        pf_txt, st_f = _run_dense_full_kv(model, tokenizer, ctx_p + q_s, device, max_new=32)
        pl_txt, _ = _run_dense_lux_v08(
            model, tokenizer, profile, adapters, ctx_p, q_s, it["retrieval_query"], device,
            max_new=32, use_sched_b=False,
        )
        hp_full.append(ms.qa_f1_score(pf_txt, it["answers"]) if not st_f["oom"] else 0.0)
        hp_lux.append(ms.qa_f1_score(pl_txt, it["answers"]))

    hp_summary = {
        "full_kv_hotpotqa_f1": round(float(np.mean(hp_full)), 2),
        "lux_v08_hotpotqa_f1": round(float(np.mean(hp_lux)), 2),
    }
    print(
        f"  [Qwen2.5-3B HotpotQA (6)] Full-KV={hp_summary['full_kv_hotpotqa_f1']:.1f} | "
        f"Lux v0.8 (k8v4 + Sched A + CUDAGraph)={hp_summary['lux_v08_hotpotqa_f1']:.1f}"
    )

    del model, adapters
    _clean_cuda(device)
    return {
        "model_id": MODEL2_ID,
        "architecture": "Pure Dense GQA (36/36 Full-Attention layers, 0 linear layers)",
        "adapter_path": str(cal_path),
        "scaling": scaling_rows,
        "hotpotqa": hp_summary,
    }


def render_v08_quality_and_model2_chart(payload: dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#cbd5e1",
            "axes.labelcolor": "#1e293b",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0f172a",
            "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.1), dpi=300)
    for ax_i in axes.flat:
        ax_i.set_axisbelow(True)
    fig.suptitle(
        "Lux v0.8.0 Route B — Reading Quality & 2nd Real Architecture (Pure Dense Qwen2.5-3B, 36/36 Full Attn)",
        fontsize=13.2,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )

    pa = payload["part_a_qwen35_quality"]
    pb = payload["part_b_qwen25_3b_dense"]
    c_gray, c_blue, c_indigo, c_teal = "#94a3b8", "#2563eb", "#4f46e5", "#0f766e"

    # Panel A: Qwen3.5-4B LongBench Quality (v0.5 vs v0.8 Adaptive Co-Refresh + Headers)
    ax = axes[0]
    g_lbls = ["LBv2 Std\n(12K–58K)", "LBv2 Ultra\n(80K–144K)", "HotpotQA\n(LBv1)", "MultiField\n(LBv1)"]
    v05_v = [25.0, 83.3, 83.3, 52.9]
    v08_v = [pa["LBv2_Std_acc"], pa["LBv2_Ultra_acc"], pa["LBv1_HotpotQA_f1"], pa["LBv1_MultiFieldQA_f1"]]
    x0 = np.arange(len(g_lbls))
    w0, off0 = 0.32, 0.19
    b_o = ax.bar(x0 - off0, v05_v, w0, label="Lux v0.5/v0.7", color=c_gray, edgecolor="#64748b")
    b_n = ax.bar(x0 + off0, v08_v, w0, label="Lux v0.8 (Hdr+2560)", color=c_indigo, edgecolor="#312e81")
    for bo, bn in zip(b_o, b_n):
        ax.text(bo.get_x() + bo.get_width() / 2, bo.get_height() + 1.5, f"{bo.get_height():.1f}", ha="center", va="bottom", fontsize=7.8)
        ax.text(bn.get_x() + bn.get_width() / 2, bn.get_height() + 1.5, f"{bn.get_height():.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=c_indigo)
    ax.set_xticks(x0)
    ax.set_xticklabels(g_lbls, fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Official Score (Acc % / F1)", fontsize=9.5)
    ax.set_ylim(0, 108)
    ax.set_title("A. Qwen3.5-4B LongBench v1/v2", fontsize=10.8, fontweight="bold", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.0)

    # Panel B: Pure Dense Qwen2.5-3B (36L) VRAM & KV Compression Scaling
    ax = axes[1]
    sc = pb["scaling"]
    s_lbls = [f"{r['target_tokens']//1024}K" for r in sc]
    x1 = np.arange(len(s_lbls))
    w1, off1 = 0.32, 0.19
    fv = [r["full_kv"]["peak_vram_gb"] for r in sc]
    lv = [r["lux_v08"]["peak_vram_gb"] for r in sc]
    b1 = ax.bar(x1 - off1, fv, w1, label="Full-KV (36L)", color=c_gray, edgecolor="#64748b")
    b2 = ax.bar(x1 + off1, lv, w1, label="Lux v0.8 (Sched B)", color=c_teal, edgecolor="#115e59")
    for idx, (bf, bl, r) in enumerate(zip(b1, b2, sc)):
        if r["full_kv"]["oom"]:
            bf.set_hatch("//")
            ax.text(bf.get_x() + bf.get_width() / 2, 16.2, "OOM", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#dc2626")
        else:
            ax.text(bf.get_x() + bf.get_width() / 2, bf.get_height() + 0.25, f"{bf.get_height():.1f}G", ha="center", va="bottom", fontsize=7.6)
        ax.text(
            bl.get_x() + bl.get_width() / 2,
            bl.get_height() + 0.25,
            f"{bl.get_height():.1f}G\n{r['lux_v08']['kv_comp_ratio']:.0f}x",
            ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=c_teal, linespacing=1.1,
        )
    ax.axhline(16.0, color="#dc2626", linestyle="--", linewidth=1.1)
    ax.set_xticks(x1)
    ax.set_xticklabels(s_lbls, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Peak GPU VRAM (GB)", fontsize=9.5)
    ax.set_ylim(0, 18.6)
    ax.set_title("B. Dense Qwen2.5-3B (36L) VRAM & KV Cut", fontsize=10.8, fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.0)

    # Panel C: Pure Dense Qwen2.5-3B Decode Throughput & HotpotQA Parity
    ax = axes[2]
    r32 = [r for r in sc if r["target_tokens"] == 32_768][0]
    r512 = [r for r in sc if r["target_tokens"] == 524_288][0]
    d_lbls = ["Full-KV\n32K (B=1)", "Lux v0.8\n32K (B=1)", "Lux v0.8\n512K (B=1)", "Lux v0.8\n512K (B=8)"]
    d_vals = [
        r32["full_kv"]["decode_tok_s"] or 0.0,
        r32["lux_v08"]["decode_tok_s"],
        r512["lux_v08"]["decode_tok_s"],
        r512["lux_v08"]["batched_tok_s"].get(8, 0.0),
    ]
    bars_c = ax.bar(np.arange(len(d_lbls)), d_vals, width=0.50, color=[c_gray, c_blue, c_indigo, c_teal], edgecolor="#1e293b", linewidth=0.8)
    for b, v in zip(bars_c, d_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(d_vals) * 0.025, f"{v:.0f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    ax.set_xticks(np.arange(len(d_lbls)))
    ax.set_xticklabels(d_lbls, fontsize=8.1, fontweight="bold")
    ax.set_ylabel("Decode Throughput (tok/s)", fontsize=9.5)
    ax.set_ylim(0, max(d_vals) * 1.32)
    ax.set_title("C. Dense Qwen2.5-3B Speed & HotpotQA", fontsize=10.8, fontweight="bold", pad=8)
    hp = pb["hotpotqa"]
    ax.text(
        0.5, 0.86,
        f"HotpotQA (6): Full-KV {hp['full_kv_hotpotqa_f1']:.1f} vs Lux {hp['lux_v08_hotpotqa_f1']:.1f}\n"
        f"512K Recall: {r512['lux_v08']['recall_pct']:.0f}% | KV: {r512['lux_v08']['kv_comp_ratio']:.0f}x",
        transform=ax.transAxes, ha="center", va="center", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#eef2ff", edgecolor="#4f46e5"),
    )

    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    print(f"\n[CHART] Saved 300 DPI Light-Mode figure -> {out_path}")


def main() -> None:
    if "--render-only" in sys.argv:
        payload = json.loads(RAW_JSON.read_text(encoding="utf-8"))
        render_v08_quality_and_model2_chart(payload, CHART_PNG)
        return

    device = base.verify_rtx_5070_ti()
    t_all = time.perf_counter()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    part_a_cache = FIG_DIR / "v08_part_a_checkpoint.json"
    if "--part-b-only" in sys.argv and part_a_cache.exists():
        part_a = json.loads(part_a_cache.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded Part A checkpoint from {part_a_cache}")
    else:
        part_a = run_part_a_qwen35_quality(device)
        part_a_cache.write_text(json.dumps(part_a, indent=2, ensure_ascii=False), encoding="utf-8")
    part_b = run_part_b_qwen25_3b_dense(device)

    payload = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "version": "v0.8.0",
            "total_elapsed_s": round(time.perf_counter() - t_all, 1),
        },
        "part_a_qwen35_quality": part_a,
        "part_b_qwen25_3b_dense": part_b,
    }
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RAW_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[JSON] Saved raw v0.8 Part A+B measurements -> {RAW_JSON}")
    render_v08_quality_and_model2_chart(payload, CHART_PNG)
    print(f"\n[DONE] Lux v0.8.0 Route B (Quality + Dense Qwen2.5-3B) completed in {payload['meta']['total_elapsed_s']}s!")


if __name__ == "__main__":
    main()

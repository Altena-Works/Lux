"""Lux v0.8.0 Real-Model Hardware Benchmark on 3rd Architecture Family:
  `thinkingmachines/Inkling-2-Mini` — Looped Transformer (24 physical -> 48 logical passes,
  8 independent looped global KV planes, pure NoPE rotary_dim=0, dynamic attention sinks,
  relative position bias, SWA=1024) + 128-Expert / Top-8 Active Sparse MoE (26.4B total / 3.4B active).

Runs 100% bit-exact official checkpoint weights (0.000e+00 diff vs HF `Inkling2LoopDequantizeExperts`)
on a single 16 GB RTX 5070 Ti (GPU 1) with 100% frozen base weights:
  - Gate 1: Real-Weight Uncompressed Lux Parity (Prefill + 4-step Decode) + Loop KV Isolation + Speed probe
  - Gate 2: Stage-1 Calibration across all 8 looped global KV planes + Pure-NoPE Zero-Breaker Audit (G=32/64/128)
  - Gate 3: Context Scaling Original Full-KV vs Lux v0.8 (`Sched C3 + Selective k8v4 d>=0.50`) + Bilingual Needle Recall
  - Gate 4: Official `LongBench v1 HotpotQA` (6 items) Original Full-KV vs Lux v0.8 Quality Parity

Usage (PowerShell — MUST pin GPU 1 so GPU 0 RTX 4080 is untouched):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe -u D:/works/photon-r/scripts/run_inkling2_v08_moe_5070ti.py --phase gate12
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkling2_compact_loader as ink_ld  # noqa: E402
import run_qwen35_5070ti_bench as base  # noqa: E402
import run_qwen35_mainstream_bench_5070ti as ms  # noqa: E402
from run_v08_audit_remediation_5070ti import _select_bm25_blocks, paired_stats  # noqa: E402

from photon_r.retrofit.config import EngineBudget, RetrofitConfig, profile_from_hf_config  # noqa: E402
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r  # noqa: E402
from photon_r.torch_core.adapter import PhotonAdapterBundle  # noqa: E402
from photon_r.torch_core.evidence_refresh import (  # noqa: E402
    build_evidence_refresh_token_ids,
    compute_length_scaled_bg_gate,
)
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache  # noqa: E402
from photon_r.torch_core.rope_ops import apply_dc_filter_torch, apply_rope_partial_torch  # noqa: E402
from photon_r.torch_core.semigroup_compactor import (  # noqa: E402
    default_sched_b_groups,
    default_sched_c3_groups,
)

FIG_DIR = base.ROOT_DIR / "figures" / "measured"
ARTIFACT_DIR = base.ARTIFACT_DIR
RAW_JSON = FIG_DIR / "inkling2_5070ti_v08_moe_raw.json"
ADAPTER_PATH = ARTIFACT_DIR / "photon_r_inkling2_mini_v08.safetensors"


def _clean_cuda(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


def _load_results() -> dict[str, Any]:
    if RAW_JSON.exists():
        return json.loads(RAW_JSON.read_text(encoding="utf-8"))
    return {
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "architecture": "Looped Hybrid SWA/Global + 128-Expert/Top-8 Sparse MoE (24 phys -> 48 logical, pure NoPE)",
        "hardware": "RTX 5070 Ti 16 GB (GPU 1) + Bit-Exact Compact NVFP4/MXFP8 Experts (0.000e+00 HF parity)",
        "version": "v0.8.0",
    }


def _save_results(res: dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RAW_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


def _clone_hf_cache(cache: DynamicCache | None) -> DynamicCache | None:
    """Deep-copy an Inkling2 DynamicCache (only holds bounded SWA<=1024 + 4-tok sconv states ~160 MB)."""
    if cache is None:
        return None
    return copy.deepcopy(cache)


def _wrap_inkling_chat_split(tokenizer, sys_msg: str, ctx: str, q_body: str) -> tuple[str, str]:
    sentinel = "<<<PHOTON_SPLIT_SENTINEL>>>"
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": f"{ctx}\n\n{sentinel}{q_body}"},
    ]
    try:
        rendered = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="none"
        )
        if sentinel in rendered:
            # Explicitly open the model's direct-answer text channel (skips <|content_thinking|>)
            if not rendered.endswith("<|content_text|>"):
                rendered = rendered + "<|message_model|><|content_text|>"
            a, b = rendered.split(sentinel, 1)
            return a, b
    except Exception:
        pass
    prefix = f"System: {sys_msg}\n\nDocument:\n{ctx}\n\n"
    suffix = f"Question: {q_body}\nAnswer:"
    return prefix, suffix


def _build_bilingual_haystack_prompt(tokenizer, target_tokens: int, needle_code: str, needle_ja: str) -> tuple[str, str, str]:
    """Build a deterministic benign bilingual long-context needle haystack (strictly mechanical retrieval_query == q_body)."""
    filler_block = (
        "Technical report excerpt: Distributed memory hierarchy telemetry recorded nominal latency across "
        "regional nodes during quarterly verification. Archive checkpoints confirmed consistent checksum "
        "alignment, thermal margins within specification, and balanced routing across parallel shards. "
        "定期点検記録：分散ノードのレイテンシとチェックサム整合性は全区間で基準値を満たしており、"
        "冷却・電力制御にも異常は観測されていない。\n"
    )
    needle_block = (
        f"\n[FACILITY TELEMETRY RECORD #7741]\n"
        f"The assigned radio callsign for Weather Station Orion-K is {needle_code}, "
        f"and the Japanese archive label registered by Kyoto Observatory is {needle_ja}.\n"
        f"[END TELEMETRY RECORD]\n\n"
    )
    f_toks = len(tokenizer.encode(filler_block, add_special_tokens=False))
    n_repeats = max(4, (target_tokens - 256) // max(1, f_toks))
    mid = n_repeats // 2
    ctx = (filler_block * mid) + needle_block + (filler_block * (n_repeats - mid))
    sys_msg = "You are a precise assistant. Answer strictly from the provided document."
    q_body = (
        "According to FACILITY TELEMETRY RECORD #7741 in the document, what is the assigned radio callsign "
        "for Weather Station Orion-K and what is the Japanese archive label registered by Kyoto Observatory? Reply concisely."
    )
    # Audit §4.1 / §6.4: retrieval_query is strictly mechanical (identical to q_body, zero manual keywords)
    ret_q = q_body
    ctx_prefix, q_suffix = _wrap_inkling_chat_split(tokenizer, sys_msg, ctx, q_body)
    return ctx_prefix, q_suffix, ret_q


# ============================================================================
# Gate 1: Real-Weight Uncompressed Parity + Loop KV Isolation + Speed Probe
# ============================================================================

@torch.no_grad()
def run_gate1_parity(model, tokenizer, profile, device: torch.device) -> dict[str, Any]:
    print("\n" + "=" * 74)
    print("GATE 1: Real-Weight Uncompressed Parity & Loop-Pass KV Isolation (GPU 1)")
    print("=" * 74)
    _clean_cuda(device)

    # Snapshot MoE router checksum before attaching Lux
    router_snap = {
        k: v.detach().float().sum().item()
        for k, v in model.named_parameters()
        if "mlp.gate.weight" in k
    }

    prompt = "The capital of Japan is Tokyo, and the capital of France is"
    ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    seq_len = int(ids.shape[1])

    # 1. Native unmodified Inkling2LoopForCausalLM (prefill + 4 decode steps) + capture Layer 5 exact input/output
    l5_rec: dict[str, Any] = {}

    def _hook_l5(mod, args, kwargs, out):
        if "out" not in l5_rec:
            l5_rec["args"] = args
            l5_rec["kwargs"] = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}
            l5_rec["out"] = out[0].detach().clone()

    h_l5 = model.model.layers[5].self_attn.register_forward_hook(_hook_l5, with_kwargs=True)
    t0 = time.perf_counter()
    base_out = model(input_ids=ids, use_cache=True)
    torch.cuda.synchronize(device)
    base_prefill_ms = (time.perf_counter() - t0) * 1000.0
    h_l5.remove()
    base_prefill_logits = base_out.logits[:, -1, :].float().clone()
    base_cache = base_out.cache
    base_gen: list[int] = [int(base_prefill_logits.argmax(dim=-1).item())]
    base_dec_logits: list[torch.Tensor] = []
    cur_pos = seq_len
    t_d0 = time.perf_counter()
    for _ in range(4):
        tok_t = torch.tensor([[base_gen[-1]]], device=device, dtype=torch.long)
        o_d = model(
            input_ids=tok_t,
            position_ids=torch.tensor([[cur_pos]], device=device, dtype=torch.long),
            cache=base_cache,
            use_cache=True,
        )
        base_dec_logits.append(o_d.logits[:, -1, :].float().clone())
        base_gen.append(int(o_d.logits[:, -1, :].argmax(dim=-1).item()))
        cur_pos += 1
    torch.cuda.synchronize(device)
    base_dec_tps = 4.0 / max(1e-6, time.perf_counter() - t_d0)
    del base_cache
    _clean_cuda(device)

    # 2. Lux v0.8 attached in uncompressed exact mode (all 8 looped global KV planes!)
    adapters = PhotonAdapterBundle(profile, bottleneck_dim=32, lora_rank=4).to(device)
    rcfg = RetrofitConfig(
        bypass_below_tokens=0,
        tier2_block_size=32,
        sink_tokens=4,
        recent_window_tokens=512,
        enable_t2mlr_bridge=False,
    )
    handle = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg, freeze_base=True)
    cache_l5 = TorchRaggedKVCache(profile, adapters, rcfg, use_sched_a=False)
    handle.bind_cache(cache_l5)
    for p in handle.proxies.values():
        p.force_photon = True

    try:
        # Direct Layer 5 exact-same-input parity (isolates BF16 vs FP32 attention ULP from 48-layer MoE routing)
        kw_l5 = dict(l5_rec["kwargs"])
        kw_l5["cache"] = DynamicCache(config=model.config)
        lux_l5_out, _ = model.model.layers[5].self_attn(*l5_rec["args"], **kw_l5)
        l5_diff = (lux_l5_out.float() - l5_rec["out"].float()).abs()
        l5_max_err = float(l5_diff.max().item())
        l5_mean_err = float(l5_diff.mean().item())
        del cache_l5, kw_l5

        cache = TorchRaggedKVCache(profile, adapters, rcfg, use_sched_a=False)
        handle.bind_cache(cache)
        lux_out = model(input_ids=ids, use_cache=True)
        lux_prefill_logits = lux_out.logits[:, -1, :].float().clone()
        lux_hf_cache = lux_out.cache
        lux_gen: list[int] = [int(lux_prefill_logits.argmax(dim=-1).item())]
        lux_dec_logits: list[torch.Tensor] = []
        cur_pos = seq_len
        for _ in range(4):
            tok_t = torch.tensor([[lux_gen[-1]]], device=device, dtype=torch.long)
            o_d = model(
                input_ids=tok_t,
                position_ids=torch.tensor([[cur_pos]], device=device, dtype=torch.long),
                cache=lux_hf_cache,
                use_cache=True,
            )
            lux_dec_logits.append(o_d.logits[:, -1, :].float().clone())
            lux_gen.append(int(o_d.logits[:, -1, :].argmax(dim=-1).item()))
            cur_pos += 1

        # Verify loop-pass KV isolation across logical passes (11, 23, 35) of physical layer 11
        k11 = cache.layer_states[11].sink_k.float()
        k23 = cache.layer_states[23].sink_k.float()
        k35 = cache.layer_states[35].sink_k.float()
        loop_diff_01 = (k11 - k23).abs().max().item()
        loop_diff_12 = (k23 - k35).abs().max().item()
        seq_lens = {str(lid): cache.layer_states[lid].total_tokens for lid in profile.kv_source_layers}
        del lux_hf_cache
    finally:
        handle.bind_cache(None)
        detach_photon_r(handle)
        del cache, adapters
        _clean_cuda(device)

    prefill_err = (lux_prefill_logits - base_prefill_logits).abs().max().item()
    prefill_cos = float(
        torch.nn.functional.cosine_similarity(lux_prefill_logits.flatten(), base_prefill_logits.flatten(), dim=0).item()
    )
    dec_errs = [(a - b).abs().max().item() for a, b in zip(lux_dec_logits, base_dec_logits)]
    exact_tokens = base_gen == lux_gen

    router_ok = all(
        abs(v.detach().float().sum().item() - router_snap[k]) == 0.0
        for k, v in model.named_parameters()
        if k in router_snap
    )

    # 3. Chunk prefill speed probe (512 vs 1024 vs 2048) to select optimal amortized MoE chunk size
    chunk_bench: dict[str, Any] = {}
    for csz in (512, 1024, 2048):
        _clean_cuda(device)
        torch.cuda.reset_peak_memory_stats(device)
        probe_ids = torch.randint(100, 20000, (1, csz), device=device, dtype=torch.long)
        t_c0 = time.perf_counter()
        _ = model(input_ids=probe_ids, use_cache=False, logits_to_keep=0)
        torch.cuda.synchronize(device)
        dt_c = time.perf_counter() - t_c0
        chunk_bench[str(csz)] = {
            "sec": round(dt_c, 3),
            "tok_s": round(float(csz) / max(1e-6, dt_c), 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 2),
        }
        del probe_ids
        _clean_cuda(device)

    out = {
        "prompt_tokens": seq_len,
        "physical_layers": profile.num_hidden_layers,
        "logical_passes": profile.logical_num_layers,
        "physical_global_kv_layers": list(profile.physical_kv_source_layers),
        "logical_global_kv_planes": list(profile.kv_source_layers),
        "rotary_dim": profile.rotary_dim,
        "moe_experts": profile.moe.num_experts if profile.moe else 0,
        "moe_active": profile.moe.num_experts_per_tok if profile.moe else 0,
        "layer5_exact_input_max_err": round(l5_max_err, 6),
        "layer5_exact_input_mean_err": round(l5_mean_err, 6),
        "prefill_max_logit_err": round(prefill_err, 5),
        "prefill_logit_cosine": round(prefill_cos, 6),
        "decode_max_logit_errs": [round(e, 5) for e in dec_errs],
        "exact_token_parity": exact_tokens,
        "base_gen_text": tokenizer.decode(base_gen),
        "lux_gen_text": tokenizer.decode(lux_gen),
        "loop_pass_kv_diff_11_vs_23": round(loop_diff_01, 4),
        "loop_pass_kv_diff_23_vs_35": round(loop_diff_12, 4),
        "distinct_loop_kv_planes": (loop_diff_01 > 1e-2 and loop_diff_12 > 1e-2),
        "logical_plane_seq_lens": seq_lens,
        "frozen_moe_verified": router_ok,
        "chunk_prefill_probe": chunk_bench,
        "short_decode_tok_s": round(base_dec_tps, 2),
    }
    print(
        f"  [GATE 1] L5 exact-input diff: mean={l5_mean_err:.4e}, max={l5_max_err:.4e} | "
        f"Full 48-pass cos={prefill_cos:.6f} | exact_tokens={exact_tokens} ({out['lux_gen_text']!r})"
    )
    print(f"  [GATE 1] Loop KV isolation (L11 vs L23 vs L35): diff01={loop_diff_01:.3f}, diff12={loop_diff_12:.3f} | frozen_moe={router_ok}")
    print(f"  [GATE 1] Chunk prefill probe: {chunk_bench} | Short decode={base_dec_tps:.2f} tok/s")
    assert l5_mean_err < 2e-3 and prefill_cos > 0.999, f"Layer 5 or cosine parity failed: {l5_mean_err}, {prefill_cos}"
    assert exact_tokens, f"Token parity mismatch: base={base_gen} vs lux={lux_gen}"
    assert out["distinct_loop_kv_planes"], "Loop KV planes were not distinct!"
    assert router_ok, "MoE router weights mutated!"
    return out


# ============================================================================
# Gate 2: Stage-1 Calibration + Pure-NoPE Zero-Breaker Audit (G=32/64/128)
# ============================================================================

@torch.no_grad()
def run_gate2_calibration_and_zero_breaker(model, tokenizer, profile, device: torch.device) -> tuple[PhotonAdapterBundle, dict[str, Any]]:
    print("\n" + "=" * 74)
    print("GATE 2: Stage-1 Calibration (8 Looped Global Planes) + Pure-NoPE Zero-Breaker Audit")
    print("=" * 74)
    _clean_cuda(device)

    # Audit §4.1: Strictly non-benchmark synthetic prose for Stage-1 calibration (ZERO HotpotQA overlap!)
    texts = [
        "Distributed computing systems coordinate replicated state machines via consensus protocols and quorum logs. " * 40,
        "Quantum mechanics describes physical properties at the scale of atoms, photons, and subatomic particles. " * 40,
        "日本の歴史において平安時代は貴族文化が栄え、仮名文字の発達とともに物語文学や和歌が生まれた。" * 35,
        "def quick_sort(arr):\n    if len(arr) <= 1: return arr\n    p = arr[len(arr)//2]\n    return quick_sort([x for x in arr if x < p]) + [x for x in arr if x == p] + quick_sort([x for x in arr if x > p])\n" * 18,
    ]

    adapters = PhotonAdapterBundle(profile, bottleneck_dim=32, lora_rank=4).to(device)
    rcfg = RetrofitConfig(bypass_below_tokens=1_000_000, tier2_block_size=32, sink_tokens=16, recent_window_tokens=128, enable_t2mlr_bridge=False)
    handle = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg, freeze_base=True)

    # Enable per-logical-layer capture buffers across ALL 8 looped global KV planes!
    cap_all: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
        lid: [] for lid in profile.kv_source_layers
    }
    for proxy in handle.proxies.values():
        proxy.capture_buffers_by_layer = cap_all

    t0 = time.perf_counter()
    try:
        for txt in texts:
            ids = tokenizer.encode(txt, return_tensors="pt")[:, :512].to(device)
            _ = model(input_ids=ids, use_cache=False)
    finally:
        for proxy in handle.proxies.values():
            proxy.capture_buffers_by_layer = None
        detach_photon_r(handle)
        _clean_cuda(device)

    # Fit exact per-logical-plane DC centroids (mu_k, mu_v)
    plane_stats: dict[str, Any] = {}
    for lid in profile.kv_source_layers:
        bufs = cap_all[lid]
        ks = torch.cat([b[1].float() for b in bufs], dim=2)  # (1, H_kv, T, D)
        vs = torch.cat([b[2].float() for b in bufs], dim=2)
        mu_k = ks.mean(dim=(0, 2))  # (H_kv, D)
        mu_v = vs.mean(dim=(0, 2))
        adapters.get_layer(lid).set_centroids(mu_k.to(device), mu_v.to(device))
        plane_stats[str(lid)] = {
            "n_tokens": int(ks.shape[2]),
            "mu_k_norm": round(float(mu_k.norm(dim=-1).mean().item()), 4),
            "mu_v_norm": round(float(mu_v.norm(dim=-1).mean().item()), 4),
        }

    # Verify distinct centroids across loop passes of physical layer 11 (logical 11, 23, 35)
    c11 = adapters.get_layer(11).mu_k.float()
    c23 = adapters.get_layer(23).mu_k.float()
    c35 = adapters.get_layer(35).mu_k.float()
    centroid_diff_01 = float((c11 - c23).abs().max().item())
    centroid_diff_12 = float((c23 - c35).abs().max().item())

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    adapters.save_safetensors(ADAPTER_PATH)
    cal_sec = time.perf_counter() - t0

    # Real-Activation Zero-Breaker Audit across G=32 (512x), G=64 (1024x), G=128 (2048x) on Pure NoPE!
    zb_audit: dict[str, Any] = {}
    block_size = 32
    inv_sqrt_d = 1.0 / math.sqrt(float(profile.head_dim))
    group_sz = profile.num_attention_heads // profile.num_key_value_heads
    for g_val in (32, 64, 128):
        total_checked = 0
        total_violations = 0
        worst_excess = -1e9
        worst_mass_err = 0.0
        for lid in profile.kv_source_layers:
            ad = adapters.get_layer(lid)
            bufs = cap_all[lid]
            qs = torch.cat([b[0].float() for b in bufs], dim=2).to(device)  # (1, H_q, T, D)
            ks = torch.cat([b[1].float() for b in bufs], dim=2).to(device)  # (1, H_kv, T, D)
            vs = torch.cat([b[2].float() for b in bufs], dim=2).to(device)
            t_tot = int(ks.shape[2])
            need_toks = g_val * block_size
            # Tile real captured activations cleanly to reach need_toks + sink + tail
            n_reps = (need_toks + 128 + t_tot - 1) // max(1, t_tot)
            k_long = ks.repeat(1, 1, n_reps, 1)[:, :, : need_toks + 128, :]
            v_long = vs.repeat(1, 1, n_reps, 1)[:, :, : need_toks + 128, :]

            # Run EXACT production _LayerRaggedState semigroup compaction (sink=0, recent=64)
            rcfg_zb = RetrofitConfig(
                bypass_below_tokens=0, tier2_block_size=block_size, tier2_dual_slot=True,
                sink_tokens=0, recent_window_tokens=64, enable_t2mlr_bridge=False,
            )
            c_zb = TorchRaggedKVCache(profile, adapters, rcfg_zb, compact_groups={lid: g_val})
            st = c_zb.layer_states[lid]
            pos_all = torch.arange(0, need_toks + 128, device=device, dtype=torch.long)
            st.append_kv(k_long.to(torch.bfloat16), v_long.to(torch.bfloat16), pos_all, defer_demote=False)
            assert len(st.parents) >= 1, f"Expected >=1 parent for G={g_val} on L{lid}"
            par = st.parents[0]

            # Mass conservation check
            mass_sum = (par.m1.float() + (par.m2.float() if par.m2 is not None else 0.0))
            mass_err = float((mass_sum - float(need_toks)).abs().max().item())
            worst_mass_err = max(worst_mass_err, mass_err)

            # Zero-Breaker convexity check over 64 real queries x 24 Q heads = 1,536 checks/plane!
            q_sample = qs[:, :, :64, :]  # (1, H_q, 64, D)
            k_raw_exp = k_long[:, :, :need_toks, :].repeat_interleave(group_sz, dim=1)  # (1, H_q, N, D)
            raw_dots = torch.matmul(q_sample, k_raw_exp.transpose(-1, -2)) * inv_sqrt_d  # (1, H_q, 64, N)
            raw_max = raw_dots.max(dim=-1).values  # (1, H_q, 64)

            mu_k = ad.mu_k.to(device=device, dtype=torch.float32).view(1, profile.num_key_value_heads, 1, profile.head_dim)
            k_slots = [par.k1_rel.to(device=device, dtype=torch.float32) + apply_dc_filter_torch(mu_k.squeeze(2), par.psi1_cos.to(device), par.psi1_sin.to(device), ad.spec)]
            if par.k2_rel is not None:
                k_slots.append(par.k2_rel.to(device=device, dtype=torch.float32) + apply_dc_filter_torch(mu_k.squeeze(2), par.psi2_cos.to(device), par.psi2_sin.to(device), ad.spec))
            k_par = torch.stack(k_slots, dim=2).repeat_interleave(group_sz, dim=1)  # (1, H_q, 2, D)
            par_dots = torch.matmul(q_sample, k_par.transpose(-1, -2)) * inv_sqrt_d  # (1, H_q, 64, 2)
            par_max = par_dots.max(dim=-1).values  # (1, H_q, 64)

            excess = par_max - raw_max
            n_q_heads = int(excess.numel())
            n_viol = int((excess > 1e-3).sum().item())
            total_checked += n_q_heads
            total_violations += n_viol
            worst_excess = max(worst_excess, float(excess.max().item()))
            del c_zb, k_raw_exp, raw_dots
        zb_audit[f"G={g_val}"] = {
            "effective_compression_x": g_val * block_size // 2,
            "checked_query_heads": total_checked,
            "violations": total_violations,
            "violation_rate_pct": round(100.0 * total_violations / max(1, total_checked), 4),
            "max_excess": round(worst_excess, 5),
            "max_mass_err": round(worst_mass_err, 6),
            "passed": total_violations == 0,
        }
        print(
            f"  [ZB Pure-NoPE G={g_val:3d} ({g_val*16:4d}x)] violations={total_violations}/{total_checked} "
            f"(0.0000%={total_violations==0}) | max_excess={worst_excess:+.5f} | max_mass_err={worst_mass_err:.6f}"
        )

    del cap_all
    _clean_cuda(device)

    out = {
        "calibration_sec": round(cal_sec, 2),
        "adapter_path": str(ADAPTER_PATH),
        "adapter_kb": round(ADAPTER_PATH.stat().st_size / 1024.0, 1),
        "planes_calibrated": len(profile.kv_source_layers),
        "loop_centroid_diff_11_vs_23": round(centroid_diff_01, 4),
        "loop_centroid_diff_23_vs_35": round(centroid_diff_12, 4),
        "sched_b_groups": {str(k): v for k, v in default_sched_b_groups(profile).items()},
        "sched_c3_groups": {str(k): v for k, v in default_sched_c3_groups(profile).items()},
        "plane_stats": plane_stats,
        "zero_breaker_audit": zb_audit,
    }
    print(f"  [GATE 2] Calibrated 8 looped planes in {cal_sec:.1f}s ({out['adapter_kb']} KB) | loop centroid diffs={centroid_diff_01:.3f}/{centroid_diff_12:.3f}")
    return adapters, out


# ============================================================================
# Shared Inference Runners for Original Full-KV vs Lux v0.8 on Inkling-2-Mini
# ============================================================================

def _measure_inkling_kv_bytes(cache: TorchRaggedKVCache) -> dict[str, float]:
    """Exact end-to-end KV memory accounting across all 8 looped global KV planes."""
    def _nb(t: Any) -> int:
        return int(t.numel() * t.element_size()) if isinstance(t, torch.Tensor) else 0

    gpu_b = cpu_b = leaf_b = par_b = 0
    for st in cache.layer_states.values():
        for attr in ("sink_k", "sink_v", "sink_pos", "tail_k", "tail_v", "tail_pos"):
            gpu_b += _nb(getattr(st, attr, None))
        for rk, rv, rp in st.raw_resident.values():
            gpu_b += _nb(rk) + _nb(rv) + _nb(rp)
        if st._arena is not None:
            for attr in ("k", "v", "bias", "pos", "saved_comp_bias"):
                gpu_b += _nb(getattr(st._arena, attr, None))
        cpu_b += st.raw_backing_bytes()
        for rec in st.compressed_t2.values():
            for f in ("k1_rel", "v1", "psi1_cos", "psi1_sin", "m1", "k2_rel", "v2", "psi2_cos", "psi2_sin", "m2"):
                leaf_b += _nb(getattr(rec, f, None))
        for rec in getattr(st, "compressed_t1", {}).values():
            for f in ("k1_rel", "v1", "psi1_cos", "psi1_sin", "m1", "k2_rel", "v2", "psi2_cos", "psi2_sin", "m2"):
                leaf_b += _nb(getattr(rec, f, None))
        for par in st.parents:
            for f in ("k1_rel", "v1", "psi1_cos", "psi1_sin", "m1", "k2_rel", "v2", "psi2_cos", "psi2_sin", "m2"):
                par_b += _nb(getattr(par, f, None))
    tot = gpu_b + cpu_b + leaf_b + par_b
    return {
        "gpu_kv_mb": round(gpu_b / (1024**2), 2),
        "cpu_k8v4_mb": round(cpu_b / (1024**2), 2),
        "cpu_leaf_mb": round(leaf_b / (1024**2), 2),
        "parent_mb": round(par_b / (1024**2), 2),
        "total_host_plus_gpu_kv_mb": round(tot / (1024**2), 2),
    }


@torch.no_grad()
def _run_inkling_fullkv(
    model,
    tokenizer,
    ctx_prefix: str,
    q_suffix: str,
    device: torch.device,
    *,
    max_new: int = 32,
    chunk_size: int = 512,
) -> tuple[str, dict[str, Any]]:
    """Run unmodified native `Inkling2LoopForCausalLM` with chunked prefill."""
    _clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)
    full_prompt = ctx_prefix + q_suffix
    ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(ids.shape[1])

    # Stop on <|end_message|> or <|content_model_end_sampling|> or eos_token_id
    stop_ids = {tokenizer.eos_token_id}
    for tok_s in ("<|end_message|>", "<|content_model_end_sampling|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    hf_cache = DynamicCache(config=model.config)
    t0 = time.perf_counter()
    try:
        out = None
        for s0 in range(0, prompt_len, chunk_size):
            s1 = min(prompt_len, s0 + chunk_size)
            pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
            out = model(
                input_ids=ids[:, s0:s1],
                position_ids=pos,
                cache=hf_cache,
                use_cache=True,
                logits_to_keep=1 if s1 == prompt_len else 0,
            )
            if s1 < prompt_len:
                del out
            free_b, total_b = torch.cuda.mem_get_info(device)
            res_b = torch.cuda.memory_reserved(device)
            if torch.cuda.max_memory_allocated(device) > total_b or (
                res_b > (total_b - 256 * 1024**2) and free_b < 128 * 1024**2
            ):
                raise torch.cuda.OutOfMemoryError("Physical GPU HBM exhausted (WDDM spill)")
        torch.cuda.synchronize(device)
        ttft = time.perf_counter() - t0
        first_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        del out

        gen = [first_tok]
        cur_pos = prompt_len
        t_d = time.perf_counter()
        for _ in range(max_new - 1):
            if gen[-1] in stop_ids:
                break
            tok_t = torch.tensor([[gen[-1]]], device=device, dtype=torch.long)
            o_d = model(
                input_ids=tok_t,
                position_ids=torch.tensor([[cur_pos]], device=device, dtype=torch.long),
                cache=hf_cache,
                use_cache=True,
                logits_to_keep=1,
            )
            gen.append(int(o_d.logits[:, -1, :].argmax(dim=-1).item()))
            cur_pos += 1
        torch.cuda.synchronize(device)
        dec_tps = float(max(1, len(gen) - 1)) / max(1e-6, time.perf_counter() - t_d)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        del hf_cache
        _clean_cuda(device)
        return tokenizer.decode(gen, skip_special_tokens=True).strip(), {
            "oom": False,
            "prompt_tokens": prompt_len,
            "ttft_s": round(ttft, 2),
            "decode_tok_s": round(dec_tps, 2),
            "peak_vram_gb": round(peak_gb, 2),
            "resident_slots": float(prompt_len),
            "kv_comp_ratio": 1.0,
        }
    except torch.cuda.OutOfMemoryError:
        del hf_cache
        _clean_cuda(device)
        return "", {
            "oom": True,
            "prompt_tokens": prompt_len,
            "ttft_s": None,
            "decode_tok_s": None,
            "peak_vram_gb": 16.0,
            "resident_slots": float(prompt_len),
            "kv_comp_ratio": 1.0,
        }


@torch.no_grad()
def _run_inkling_lux_v08(
    model,
    tokenizer,
    profile,
    adapters: PhotonAdapterBundle,
    ctx_prefix: str,
    q_suffix: str,
    ret_q: str,
    device: torch.device,
    *,
    max_new: int = 32,
    chunk_size: int = 512,
    schedule: str = "c3",
    backing_min_depth: float = 0.50,
    max_refresh_tokens: int = 1024,
    k_raw_per_layer: int = 16,
    preserve_section_headers: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Run Lux v0.8 (`Sched C3/B/A + Selective k8v4 + Clean-State Looped Co-Refresh`) on Inkling-2-Mini."""
    _clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)

    full_prompt = ctx_prefix + q_suffix
    ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(ids.shape[1])
    prompt_list = ids[0].tolist()
    ctx_ids = tokenizer.encode(ctx_prefix, add_special_tokens=True)
    doc_len = min(len(ctx_ids), max(1, prompt_len - 4))
    sink_tokens, block_size = 64, 32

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
        raw_backing_min_depth=backing_min_depth,
        semigroup_schedule=schedule,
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

    hf_cache = DynamicCache(config=model.config)
    t0 = time.perf_counter()
    try:
        # 1. Prefill Sink (64 tokens) & snapshot clean SWA+sconv state for Co-Refresh!
        sink_end = min(doc_len, sink_tokens)
        _ = model(
            input_ids=ids[:, :sink_end],
            position_ids=torch.arange(0, sink_end, device=device, dtype=torch.long).unsqueeze(0),
            cache=hf_cache,
            use_cache=True,
            logits_to_keep=0,
        )
        sink_hf_snap = _clone_hf_cache(hf_cache)

        # 2. Chunked Document Prefill (only 8 global planes go through Lux Ragged KV; 40 SWA passes stay <=1024!)
        for s0 in range(sink_end, doc_len, chunk_size):
            if s0 > sink_end and ((s0 - sink_end) % (chunk_size * 32)) == 0:
                torch.cuda.empty_cache()
            s1 = min(doc_len, s0 + chunk_size)
            _ = model(
                input_ids=ids[:, s0:s1],
                position_ids=torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0),
                cache=hf_cache,
                use_cache=True,
                logits_to_keep=0,
            )
        torch.cuda.synchronize(device)
        backing_info = cache.raw_backing_summary()

        # 3. Read-only Question Semantic Probe (on cloned bounded SWA cache so real SWA+sconv stays 100% clean!)
        q_chunk = ids[:, doc_len:prompt_len]
        q_len = int(q_chunk.shape[1])
        if n_doc_blocks > 0 and q_len > 0:
            probe_hf = _clone_hf_cache(hf_cache)
            handle.set_probe_only(True)
            _ = model(
                input_ids=q_chunk,
                position_ids=torch.arange(doc_len, prompt_len, device=device, dtype=torch.long).unsqueeze(0),
                cache=probe_hf,
                use_cache=True,
                logits_to_keep=0,
            )
            handle.set_probe_only(False)
            del probe_hf
        q_queries = handle.collect_last_queries()

        # 4. Clean-State Co-Refresh (promote top evidence spans into clean Tier-0 + SWA window!)
        next_pos = doc_len
        if n_doc_blocks > 0:
            pm1 = cache.rebalance_global_budget(
                queries_by_layer=q_queries,
                query_text=ret_q,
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
                max_refresh_tokens=max_refresh_tokens,
                block_scores=cache.last_score_mat[ref_row],
                tokenizer=tokenizer,
                boundary_halo=(0 if is_flat else 36),
                preserve_section_headers=(preserve_section_headers and not is_flat),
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
                bg_g = compute_length_scaled_bg_gate(
                    doc_len,
                    len(refresh_toks),
                    min_gate=-6.0,
                    bg_mass_frac=0.0005,
                    max_position_embeddings=profile.max_position_embeddings,
                )
                cache.set_compressed_background_gate(bg_g)
                # Restore clean Sink SWA+sconv state before replaying Co-Refresh evidence!
                del hf_cache
                hf_cache = sink_hf_snap
                sink_hf_snap = None
                next_pos = sink_end
                ref_t = torch.tensor([refresh_toks], device=device, dtype=torch.long)
                for r0 in range(0, len(refresh_toks), chunk_size):
                    r1 = min(len(refresh_toks), r0 + chunk_size)
                    _ = model(
                        input_ids=ref_t[:, r0:r1],
                        position_ids=torch.arange(next_pos + r0, next_pos + r1, device=device, dtype=torch.long).unsqueeze(0),
                        cache=hf_cache,
                        use_cache=True,
                        logits_to_keep=0,
                    )
                next_pos += len(refresh_toks)

        if sink_hf_snap is not None:
            del sink_hf_snap

        # 5. Final Query Pass + Autoregressive Greedy Decode
        out = model(
            input_ids=q_chunk,
            position_ids=torch.arange(next_pos, next_pos + q_len, device=device, dtype=torch.long).unsqueeze(0),
            cache=hf_cache,
            use_cache=True,
            logits_to_keep=1,
        )
        torch.cuda.synchronize(device)
        ttft = time.perf_counter() - t0
        first_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        del out
        next_pos += q_len

        slot_counts = [st.resident_slot_count() for st in cache.layer_states.values()]
        mean_slots = float(np.mean(slot_counts))
        # Also record pure document-compression slots (excluding refreshed evidence window)
        comp_only_slots = float(np.mean([
            st.resident_slot_count() - (0 if st.tail_pos is None else int(st.tail_pos.numel()))
            for st in cache.layer_states.values()
        ]))

        stop_ids = {tokenizer.eos_token_id}
        for tok_s in ("<|end_message|>", "<|content_model_end_sampling|>"):
            tid = tokenizer.convert_tokens_to_ids(tok_s)
            if isinstance(tid, int) and tid >= 0:
                stop_ids.add(tid)

        gen = [first_tok]
        t_d = time.perf_counter()
        for _ in range(max_new - 1):
            if gen[-1] in stop_ids:
                break
            tok_t = torch.tensor([[gen[-1]]], device=device, dtype=torch.long)
            o_d = model(
                input_ids=tok_t,
                position_ids=torch.tensor([[next_pos]], device=device, dtype=torch.long),
                cache=hf_cache,
                use_cache=True,
                logits_to_keep=1,
            )
            gen.append(int(o_d.logits[:, -1, :].argmax(dim=-1).item()))
            next_pos += 1
        torch.cuda.synchronize(device)
        dec_tps = float(max(1, len(gen) - 1)) / max(1e-6, time.perf_counter() - t_d)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        kv_mem = _measure_inkling_kv_bytes(cache)
    finally:
        handle.bind_cache(None)
        detach_photon_r(handle)
        del cache, hf_cache
        _clean_cuda(device)

    return tokenizer.decode(gen, skip_special_tokens=True).strip(), {
        "oom": False,
        "prompt_tokens": prompt_len,
        "doc_tokens": doc_len,
        "ttft_s": round(ttft, 2),
        "decode_tok_s": round(dec_tps, 2),
        "peak_vram_gb": round(peak_gb, 2),
        "resident_slots": round(mean_slots, 1),
        "pre_refresh_slots": round(comp_only_slots, 1),
        "kv_comp_ratio": round(float(prompt_len) / max(1.0, mean_slots), 1),
        "doc_kv_comp_ratio": round(float(doc_len) / max(1.0, comp_only_slots), 1),
        "k8v4_cpu_mb": round(float(backing_info.get("total_mb", 0.0)), 1),
        "k8v4_ratio": round(float(backing_info.get("compression_ratio", 0.0)), 2),
        **kv_mem,
    }


# ============================================================================
# Gate 3: Context Scaling Original Full-KV vs Lux v0.8 (Sched C3 + k8v4)
# ============================================================================

def _load_hotpotqa_raw(n_items: int = 6) -> list[dict[str, Any]]:
    """Load exact same deterministic LongBench v1 HotpotQA items used in Qwen3.5 & Qwen2.5 benchmarks."""
    import zipfile
    from huggingface_hub import hf_hub_download

    zip_path = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    with zipfile.ZipFile(zip_path) as zf:
        raw_rows = [json.loads(line.decode("utf-8")) for line in zf.open("data/hotpotqa.jsonl")]
    scored = sorted(raw_rows, key=lambda r: abs(len(r["context"]) - 36_000))
    return scored[:n_items]


def run_gate3_scaling(
    model,
    tokenizer,
    profile,
    adapters: PhotonAdapterBundle,
    device: torch.device,
    lengths: list[int],
    res: dict[str, Any],
) -> dict[str, Any]:
    print("\n" + "=" * 74)
    print(f"GATE 3: Inkling-2-Mini Context Scaling Full-KV vs Lux v0.8 ({lengths})")
    print("=" * 74)
    rows: list[dict[str, Any]] = []
    fullkv_oomed = False
    for idx, tgt_len in enumerate(lengths):
        code = f"ORION-{4820 + idx * 113}"
        ja_code = ["白鷺計画", "黒曜石塔", "蒼穹回路", "紅蓮機関", "翠玉座標", "琥珀回廊"][idx % 6]
        ctx_prefix, q_suffix, ret_q = _build_bilingual_haystack_prompt(tokenizer, tgt_len, code, ja_code)

        # 1. Original Full-KV (stop once it OOMs OR spills past physical 16 GB RTX 5070 Ti VRAM via WDDM!)
        if not fullkv_oomed:
            ans_f, met_f = _run_inkling_fullkv(model, tokenizer, ctx_prefix, q_suffix, device, max_new=64, chunk_size=1024)
            exceeded_16g = bool(met_f["oom"]) or (float(met_f["peak_vram_gb"]) > 15.95)
            met_f["exceeds_16gb_vram"] = exceeded_16g
            if exceeded_16g:
                fullkv_oomed = True
            rec_f = (not met_f["oom"]) and (code in ans_f) and (ja_code in ans_f)
        else:
            ans_f = ""
            n_toks = len(tokenizer.encode(ctx_prefix + q_suffix))
            met_f = {
                "oom": True, "exceeds_16gb_vram": True, "prompt_tokens": n_toks, "ttft_s": None, "decode_tok_s": None,
                "peak_vram_gb": 16.0, "resident_slots": float(n_toks), "kv_comp_ratio": 1.0,
            }
            rec_f = False

        # 2. Lux v0.8 (Sched C3 + Selective k8v4 d>=0.50)
        ans_l, met_l = _run_inkling_lux_v08(
            model, tokenizer, profile, adapters, ctx_prefix, q_suffix, ret_q, device,
            max_new=64, chunk_size=1024, schedule="c3", backing_min_depth=0.50, max_refresh_tokens=768,
        )
        met_l["exceeds_16gb_vram"] = float(met_l["peak_vram_gb"]) > 15.95
        rec_l = (code in ans_l) and (ja_code in ans_l)

        row = {
            "target_tokens": tgt_len,
            "prompt_tokens": met_l["prompt_tokens"],
            "needle_en": code,
            "needle_ja": ja_code,
            "full_kv": {**met_f, "recall_ok": rec_f, "answer": ans_f[:160]},
            "lux_v08": {**met_l, "recall_ok": rec_l, "answer": ans_l[:160]},
        }
        rows.append(row)
        res["gate3_scaling"] = {"lengths": lengths, "rows": rows}
        _save_results(res)
        fk_str = (
            "OOM"
            if met_f["oom"]
            else f"{met_f['peak_vram_gb']:.2f}GB {met_f['decode_tok_s']:.2f}tok/s rec={rec_f}"
        )
        print(
            f"  [L={met_l['prompt_tokens']:7d}] "
            f"Full-KV: {fk_str} | "
            f"Lux v0.8: {met_l['peak_vram_gb']:.2f}GB slots={met_l['resident_slots']:.0f} "
            f"({met_l['kv_comp_ratio']:.1f}x total / {met_l['doc_kv_comp_ratio']:.1f}x doc) "
            f"k8v4={met_l['k8v4_cpu_mb']:.1f}MB {met_l['decode_tok_s']:.2f}tok/s rec={rec_l}"
        )
        print(f"    Lux answer: {ans_l[:120]!r}")
    return {"lengths": lengths, "rows": rows}


# ============================================================================
# Gate 4: Real QA Benchmark — Official LongBench v1 HotpotQA (6 items)
# ============================================================================

def _run_inkling_bm25_rag(
    model,
    tokenizer,
    ctx_prefix: str,
    q_suffix: str,
    query_text: str,
    device: torch.device,
    *,
    max_new: int = 32,
    chunk_size: int = 1024,
    max_refresh_tokens: int = 1536,
    k_blocks: int = 24,
) -> tuple[str, dict[str, Any]]:
    """Fair Matched-Budget Okapi BM25-RAG baseline on unmodified Inkling-2-Mini Full-KV."""
    full_prompt = ctx_prefix + q_suffix
    prompt_list = tokenizer.encode(full_prompt, add_special_tokens=True)
    ctx_ids = tokenizer.encode(ctx_prefix, add_special_tokens=True)
    doc_len = min(len(ctx_ids), max(1, len(prompt_list) - 4))
    sink_tokens, block_size = 64, 32
    n_doc_blocks = max(0, (doc_len - sink_tokens) // block_size)
    block_texts = []
    for bid in range(n_doc_blocks):
        s0 = max(sink_tokens, sink_tokens + bid * block_size - 4)
        s1 = min(doc_len, sink_tokens + (bid + 1) * block_size + 4)
        block_texts.append(tokenizer.decode(prompt_list[s0:s1], skip_special_tokens=False))
    top_bids = _select_bm25_blocks(block_texts, query_text, top_k_blocks=k_blocks)
    sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
    ref_toks = build_evidence_refresh_token_ids(
        prompt_list,
        top_bids,
        sink_tokens=sink_tokens,
        block_size=block_size,
        doc_len=doc_len,
        separator_ids=sep_ids,
        max_refresh_tokens=max_refresh_tokens,
        block_scores=None,
        tokenizer=tokenizer,
        boundary_halo=36,
        preserve_section_headers=False,
    )
    compact_ctx = tokenizer.decode(prompt_list[: min(doc_len, sink_tokens)] + sep_ids + ref_toks, skip_special_tokens=False)
    return _run_inkling_fullkv(model, tokenizer, compact_ctx, q_suffix, device, max_new=max_new, chunk_size=chunk_size)


def run_gate4_hotpotqa(
    model,
    tokenizer,
    profile,
    adapters: PhotonAdapterBundle,
    device: torch.device,
    res: dict[str, Any],
    n_items: int = 6,
) -> dict[str, Any]:
    print("\n" + "=" * 74)
    print(f"GATE 4: Official LongBench v1 HotpotQA ({n_items} items) Full-KV vs BM25-RAG vs Lux v0.8")
    print("=" * 74)
    items = _load_hotpotqa_raw(n_items)
    f_scores, b_scores, l_scores = [], [], []
    per_item = []
    for idx, it in enumerate(items):
        q_str = it.get("input", "")
        ctx_p, q_s = _wrap_inkling_chat_split(
            tokenizer,
            "Answer the question concisely based ONLY on the given passages. Output only the short direct answer.",
            it["context"],
            f"Question: {q_str}\nAnswer:",
        )
        ans_f, met_f = _run_inkling_fullkv(model, tokenizer, ctx_p, q_s, device, max_new=32, chunk_size=1024)
        sc_f = 0.0 if met_f["oom"] else float(ms.qa_f1_score(ans_f, it["answers"]))

        ans_b, met_b = _run_inkling_bm25_rag(
            model, tokenizer, ctx_p, q_s, q_str, device,
            max_new=32, chunk_size=1024, max_refresh_tokens=1536, k_blocks=24,
        )
        sc_b = float(ms.qa_f1_score(ans_b, it["answers"]))

        ans_l, met_l = _run_inkling_lux_v08(
            model, tokenizer, profile, adapters, ctx_p, q_s, q_str, device,
            max_new=32, chunk_size=1024, schedule="a", backing_min_depth=0.50,
            max_refresh_tokens=1536, k_raw_per_layer=24, preserve_section_headers=False,
        )
        sc_l = float(ms.qa_f1_score(ans_l, it["answers"]))
        f_scores.append(sc_f)
        b_scores.append(sc_b)
        l_scores.append(sc_l)
        per_item.append({
            "idx": idx,
            "id": it.get("_id", str(idx))[:8],
            "prompt_tokens": met_l["prompt_tokens"],
            "full_kv_f1": round(sc_f, 2),
            "bm25_rag_f1": round(sc_b, 2),
            "lux_v08_f1": round(sc_l, 2),
            "full_kv_oom": met_f["oom"],
            "full_kv_vram_gb": met_f["peak_vram_gb"],
            "bm25_vram_gb": met_b["peak_vram_gb"],
            "lux_v08_vram_gb": met_l["peak_vram_gb"],
            "lux_comp_ratio": met_l["kv_comp_ratio"],
            "full_ans": ans_f[:100],
            "bm25_ans": ans_b[:100],
            "lux_ans": ans_l[:100],
            "gold": it["answers"][:2],
        })
        res["gate4_hotpotqa"] = {
            "n_items": len(per_item),
            "schedule": "a",
            "max_refresh_tokens": 1536,
            "full_kv_avg_f1": round(float(np.mean(f_scores)), 2),
            "bm25_rag_avg_f1": round(float(np.mean(b_scores)), 2),
            "lux_v08_avg_f1": round(float(np.mean(l_scores)), 2),
            "full_kv_ooms": sum(1 for x in per_item if x["full_kv_oom"]),
            "lux_vs_fullkv_stats": paired_stats(l_scores, f_scores),
            "lux_vs_bm25_stats": paired_stats(l_scores, b_scores),
            "items": per_item,
        }
        _save_results(res)
        print(
            f"  [Hotpot #{idx} L={met_l['prompt_tokens']:5d}] "
            f"Full-KV={sc_f:5.1f} | BM25={sc_b:5.1f} | Lux v0.8={sc_l:5.1f} | "
            f"gold={it['answers'][:1]} | lux={ans_l[:40]!r}"
        )
    out = res["gate4_hotpotqa"]
    print(
        f"  [GATE 4] HotpotQA Avg F1: Full-KV={out['full_kv_avg_f1']:.2f} | "
        f"BM25-RAG={out['bm25_rag_avg_f1']:.2f} | Lux v0.8={out['lux_v08_avg_f1']:.2f}"
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["gate12", "gate2", "gate3", "gate4", "gate34", "gate234", "all"], default="gate12")
    ap.add_argument("--lengths", type=str, default="4096,16384,32768,65536,131072")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tokenizer, load_info = ink_ld.load_inkling2_mini_compact(device=device)
    profile = profile_from_hf_config(model.config)
    print(f"[INIT] Loaded {profile.name}: {load_info}")

    res = _load_results()
    res["load_info"] = load_info
    res["box_xray_offload_disclosure"] = {
        "hw": "RTX 5070 Ti 16 GiB (896 GB/s)",
        "weight_source": "official_hf_safetensors_mixed_nvfp4_mxfp8",
        "fit_verdict": "載る（オフロード前提）",
        "gpu_resident_weights_gib": load_info.get("model_vram_gb"),
        "offload_destination": "CPU pinned host RAM (prelude L0-5 + coda L18-23; active-8 expert H2D transfer per step; core looped L6-17 resident on GPU)",
    }
    res["profile"] = {
        "physical_layers": profile.num_hidden_layers,
        "logical_passes": profile.logical_num_layers,
        "physical_kv_layers": list(profile.physical_kv_source_layers),
        "logical_kv_planes": list(profile.kv_source_layers),
        "rotary_dim": profile.rotary_dim,
        "sliding_window": profile.sliding_window,
        "num_experts": profile.moe.num_experts if profile.moe else 0,
        "num_experts_per_tok": profile.moe.num_experts_per_tok if profile.moe else 0,
    }

    adapters: PhotonAdapterBundle | None = None
    if args.phase in ("gate12", "all"):
        res["gate1_parity"] = run_gate1_parity(model, tokenizer, profile, device)
        _save_results(res)
    if args.phase in ("gate12", "gate2", "gate234", "all"):
        adapters, res["gate2_calibration_and_zb"] = run_gate2_calibration_and_zero_breaker(
            model, tokenizer, profile, device
        )
        _save_results(res)

    if args.phase in ("gate3", "gate4", "gate34", "gate234", "all"):
        if adapters is None:
            adapters = PhotonAdapterBundle(profile, bottleneck_dim=32, lora_rank=4).to(device)
            if ADAPTER_PATH.exists():
                adapters.load_safetensors(ADAPTER_PATH)
                adapters = adapters.to(device)
            else:
                adapters, res["gate2_calibration_and_zb"] = run_gate2_calibration_and_zero_breaker(
                    model, tokenizer, profile, device
                )
                _save_results(res)

    if args.phase in ("gate3", "gate34", "gate234", "all"):
        lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
        res["gate3_scaling"] = run_gate3_scaling(model, tokenizer, profile, adapters, device, lengths, res)
        _save_results(res)

    if args.phase in ("gate4", "gate34", "gate234", "all"):
        res["gate4_hotpotqa"] = run_gate4_hotpotqa(model, tokenizer, profile, adapters, device, res, n_items=6)
        _save_results(res)

    print(f"\n[SAVED] {RAW_JSON}")


if __name__ == "__main__":
    main()

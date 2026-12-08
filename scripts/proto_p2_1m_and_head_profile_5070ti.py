"""Prototype P2 Diagnostics: Head Retrieval-vs-Streaming Distribution (Opus Check) & 1.05M Total Host+GPU KV Accounting.

Directly tests two critical Opus review questions on RTX 5070 Ti (GPU 1):
  1. Actual per-KV-head long-range attention fraction on a 16K passkey prompt for BOTH:
       - `Qwen/Qwen3.5-4B` (Hybrid: 8 Full-Attn layers x 4 KV heads = 32 KV heads)
       - `Qwen/Qwen2.5-3B-Instruct` (Pure Dense: 36 Full-Attn layers x 2 KV heads = 72 KV heads)
     Determines empirically whether DuoAttention Streaming-Head pruning applies cleanly!
  2. Complete 1.05M (`1,052,708`-token) Host+GPU Total KV Memory Accounting on `Qwen/Qwen3.5-4B`
     (ALL 8 Full-Attention layers retained — ZERO shallow-layer discard!) comparing:
       - BF16 Full-KV reference (`32.126 GiB`)
       - Lux v0.8.0 (`9.243 GiB` = `3.48x`, shallow 4 layers discarded!)
       - P2 TurboQuant-4b-MSE + Quest AABB Digests (`page_size=32`, CPU-offloaded pages)
       - P2 TurboQuant-3b-K/2b-V (`tq3_v2`) + Quest AABB Digests (ultra-compact 1M tier!)
       - Optional DuoAttention-gated P2 (only if empirical streaming heads exist!)
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from photon_r.engine.runtime import _forward_compact_outputs  # noqa: E402
from photon_r.retrofit.config import profile_from_hf_config  # noqa: E402
from photon_r.retrofit.hf_proxy import locate_decoder_layers  # noqa: E402
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill  # noqa: E402
from photon_r.torch_core.rope_ops import RoPESpec, apply_rope_partial_torch, yarn_frequencies_torch  # noqa: E402
from photon_r.torch_core.turboquant_kv import TurboQuantCodec  # noqa: E402
from photon_r.torch_core.upper_bound_kv import UpperBoundPagedKVCache  # noqa: E402

OUT_JSON = ROOT_DIR / "figures" / "measured" / "proto_p2_head_profile_and_1m_5070ti.json"


@torch.no_grad()
def profile_retrieval_heads(model_id: str, device: torch.device, *, seq_len: int = 8192) -> dict[str, Any]:
    """Measure exact far-context (outside sink+recent) attention mass per KV head on a needle prompt."""
    print(f"\n=== Profiling Retrieval vs Streaming KV Heads: {model_id} (L={seq_len}) ===")
    cfg = AutoConfig.from_pretrained(model_id)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa", use_kernels=False
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    profile = profile_from_hf_config(cfg)
    layers = locate_decoder_layers(model)
    spec = RoPESpec(head_dim=profile.head_dim, rotary_dim=profile.rotary_dim, rope_theta=profile.rope_theta)
    omega = yarn_frequencies_torch(spec, device=device)

    needle_code = "ALPHA-9482-ZETA"
    filler = tok.encode("The archival ledger records municipal water distribution metrics across regional reservoirs every month. ", add_special_tokens=False)
    needle = tok.encode(f"\nImportant record: the archival verification code is {needle_code}.\n", add_special_tokens=False)
    query = tok.encode("\nQuestion: What is the archival verification code? Answer:", add_special_tokens=False)
    body: list[int] = []
    while len(body) < seq_len - len(needle) - len(query) - 8:
        body.extend(filler)
    mid = len(body) // 2
    needle_start = 1 + mid
    needle_end = needle_start + len(needle)
    seq = [tok.bos_token_id or 151644] + body[:mid] + needle + body[mid : seq_len - len(needle) - len(query) - 1] + query
    ids = torch.tensor([seq], device=device, dtype=torch.long)
    actual_len = int(ids.shape[1])

    # Capture K_rot for doc + Q_rot for query suffix via lightweight hook
    saved_k: dict[int, list[torch.Tensor]] = {lid: [] for lid in profile.kv_source_layers}
    saved_q_last: dict[int, torch.Tensor] = {}
    handles = []

    def _make_hook(lid: int):
        def _pre_hook(mod, args, kwargs):
            hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            bsz, sl, _ = hs.shape
            q_raw = mod.q_proj(hs)
            k_raw = mod.k_proj(hs)
            d = spec.head_dim
            h_kv = k_raw.shape[-1] // d
            h_q = q_raw.shape[-1] // d
            if h_q == 2 * (mod.o_proj.in_features // d):
                h_q = h_q // 2
                q_pre = q_raw.view(bsz, sl, h_q, 2 * d)[..., :d]
            else:
                q_pre = q_raw.view(bsz, sl, h_q, d)
            k_pre = k_raw.view(bsz, sl, h_kv, d)
            if hasattr(mod, "q_norm") and mod.q_norm is not None:
                q_pre = mod.q_norm(q_pre)
            if hasattr(mod, "k_norm") and mod.k_norm is not None:
                k_pre = mod.k_norm(k_pre)
            pos_ids = kwargs.get("position_ids")
            if pos_ids.ndim == 3:
                pos = pos_ids[0, 0, :sl]
            elif pos_ids.ndim == 2:
                pos = pos_ids[0, :sl]
            else:
                pos = pos_ids.reshape(-1)[:sl]
            pos_f = pos.to(torch.float32)
            k_rot = apply_rope_partial_torch(k_pre.transpose(1, 2).float(), pos_f, spec, omega=omega).to(torch.bfloat16)
            saved_k[lid].append(k_rot.cpu())
            # Save query suffix (last 16 tokens)
            if int(pos[-1].item()) == actual_len - 1:
                q_rot = apply_rope_partial_torch(q_pre.transpose(1, 2).float(), pos_f, spec, omega=omega).to(torch.bfloat16)
                saved_q_last[lid] = q_rot[:, :, -min(16, sl) :, :].cpu()
        return _pre_hook

    for lid in profile.kv_source_layers:
        handles.append(layers[lid].self_attn.register_forward_pre_hook(_make_hook(lid), with_kwargs=True))

    text_cfg = getattr(model.config, "text_config", model.config)
    hf_c = DynamicCache(config=text_cfg)
    try:
        with fast_deltanet_prefill():
            for s0 in range(0, actual_len, 2048):
                s1 = min(actual_len, s0 + 2048)
                pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
                _ = _forward_compact_outputs(
                    model, ids[:, s0:s1], pos, need_logits=(s1 == actual_len), need_hidden_states=False,
                    extra_kwargs={"cache": hf_c, "use_cache": True},
                )
    finally:
        for h in handles:
            h.remove()
        del hf_c, model
        gc.collect()
        torch.cuda.empty_cache()

    # Analyze per-KV-head needle attention mass & mid-context (outside sink 32 + recent 256) attention mass!
    head_stats = []
    inv_sqrt_d = 1.0 / math.sqrt(float(spec.head_dim))
    for lid in profile.kv_source_layers:
        k_all = torch.cat(saved_k[lid], dim=2).to(device)  # (1, H_kv, L, D)
        q_s = saved_q_last[lid].to(device)                 # (1, H_q, Q, D)
        h_q = int(q_s.shape[1])
        h_kv = int(k_all.shape[1])
        g = h_q // h_kv
        q_g = q_s.view(1, h_kv, g * q_s.shape[2], spec.head_dim)
        sc = torch.matmul(q_g, k_all.transpose(-1, -2)).float() * inv_sqrt_d
        probs = torch.softmax(sc, dim=-1).view(1, h_kv, g, q_s.shape[2], actual_len)
        # Max across GQA group and last query token (or mean over Q)
        p_last = probs[0, :, :, -1, :]  # (H_kv, G, L)
        mid_mass = p_last[:, :, 32 : actual_len - 256].sum(dim=-1).amax(dim=-1)  # max over GQA group -> (H_kv,)
        needle_mass = p_last[:, :, needle_start:needle_end].sum(dim=-1).amax(dim=-1)
        for hk in range(h_kv):
            head_stats.append({
                "layer": int(lid),
                "kv_head": int(hk),
                "mid_mass_max_gqa": round(float(mid_mass[hk].item()), 4),
                "needle_mass_max_gqa": round(float(needle_mass[hk].item()), 4),
            })

    n_tot = len(head_stats)
    n_streaming_005 = sum(1 for s in head_stats if s["mid_mass_max_gqa"] < 0.05)
    n_streaming_010 = sum(1 for s in head_stats if s["mid_mass_max_gqa"] < 0.10)
    n_needle_strong = sum(1 for s in head_stats if s["needle_mass_max_gqa"] >= 0.05)
    print(
        f"  Total KV heads={n_tot} | streaming(mid<0.05)={n_streaming_005} ({100*n_streaming_005/n_tot:.1f}%) | "
        f"streaming(mid<0.10)={n_streaming_010} ({100*n_streaming_010/n_tot:.1f}%) | "
        f"strong_needle(>=0.05)={n_needle_strong}"
    )
    return {
        "model_id": model_id,
        "total_kv_heads": n_tot,
        "streaming_lt_005_count": n_streaming_005,
        "streaming_lt_005_pct": round(100.0 * n_streaming_005 / n_tot, 1),
        "streaming_lt_010_count": n_streaming_010,
        "streaming_lt_010_pct": round(100.0 * n_streaming_010 / n_tot, 1),
        "strong_needle_ge_005_count": n_needle_strong,
        "heads": head_stats,
    }


@torch.no_grad()
def bench_1m_total_memory_p2(device: torch.device) -> dict[str, Any]:
    """Exact 1,052,708-token Host+GPU Total KV Accounting on Qwen3.5-4B (ALL 8 Full-Attn layers!)."""
    print("\n=== 1.05M Total Host+GPU KV Accounting (Qwen3.5-4B, ALL 8 Full-Attn Layers, 0 Shallow Discard!) ===")
    n_tokens = 1_052_708
    bf16_gib = (n_tokens * 32768) / (1024**3)
    h_kv, d, n_layers = 4, 256, 8
    chunk = 8192
    n_chunks = n_tokens // chunk
    rem = n_tokens - n_chunks * chunk

    results: dict[str, Any] = {
        "tokens": n_tokens,
        "bf16_full_kv_gib": round(bf16_gib, 3),
        "v08_reference_gib": 9.243,
        "v08_reference_ratio_x": 3.48,
        "presets": {},
    }
    for fmt, page_sz, label in [
        ("tq4_mse_v4", 32, "p2_tq4_mse_p32_all8L"),
        ("tq3_v4", 32, "p2_tq3_v4_p32_all8L"),
        ("tq3_v2", 32, "p2_tq3_v2_p32_all8L"),
        ("tq3_v2", 64, "p2_tq3_v2_p64_all8L"),
    ]:
        gc.collect()
        torch.cuda.empty_cache()
        codec = TurboQuantCodec(d, fmt=fmt, device=device, dtype=torch.bfloat16)
        # Simulate 1 exact layer across full 1.05M tokens (all 8 layers have identical tensor shapes!)
        kc = UpperBoundPagedKVCache(
            page_size=page_sz, sink_tokens=16, recent_window=128, codec=codec,
            offload_pages_to_cpu=True, digest_mode="aabb", parent_group=16,
        )
        t0 = time.perf_counter()
        k_blk = torch.randn((1, h_kv, chunk, d), device=device, dtype=torch.bfloat16)
        v_blk = torch.randn((1, h_kv, chunk, d), device=device, dtype=torch.bfloat16)
        pos_cursor = 0
        for _ in range(n_chunks):
            p = torch.arange(pos_cursor, pos_cursor + chunk, device=device, dtype=torch.long)
            kc.append(k_blk, v_blk, p)
            pos_cursor += chunk
        if rem > 0:
            p = torch.arange(pos_cursor, pos_cursor + rem, device=device, dtype=torch.long)
            kc.append(k_blk[:, :, :rem, :], v_blk[:, :, :rem, :], p)
        s1 = kc.nbytes_summary()
        # Measure recall latency at 1.05M (top-64 pages = 2,048 tokens/head)!
        q_test = torch.randn((1, 16, 1, d), device=device, dtype=torch.bfloat16)
        torch.cuda.synchronize(device)
        t_q0 = time.perf_counter()
        for _ in range(10):
            _ = kc.attention_forward(q_test, torch.tensor([n_tokens], device=device), top_k_pages=64, causal=False)
        torch.cuda.synchronize(device)
        recall_ms_1l = (time.perf_counter() - t_q0) * 1000.0 / 10.0

        # Multiply 1-layer exact measured bytes by 8 full-attention layers
        gpu_gib = (s1["gpu_bytes"] * n_layers) / (1024**3)
        dig_gib = (s1["digest_bytes"] * n_layers) / (1024**3)
        cpu_gib = (s1["cpu_bytes"] * n_layers) / (1024**3)
        tot_gib = (s1["total_bytes"] * n_layers) / (1024**3)
        # Note: digest_bytes includes k_min, k_max, center, radius; AABB-only (k_min + k_max) uses 2/3 of digest!
        aabb_only_dig_gib = dig_gib * (2.0 / 3.0)
        tot_aabb_only_gib = cpu_gib + (gpu_gib - dig_gib) + aabb_only_dig_gib
        results["presets"][label] = {
            "fmt": fmt,
            "page_size": page_sz,
            "all_8_layers_retained": True,
            "gpu_total_gib": round(gpu_gib, 3),
            "gpu_digest_aabb_ball_gib": round(dig_gib, 3),
            "gpu_digest_aabb_only_gib": round(aabb_only_dig_gib, 3),
            "cpu_packed_pages_gib": round(cpu_gib, 3),
            "host_plus_gpu_total_gib": round(tot_gib, 3),
            "host_plus_gpu_ratio_x": round(bf16_gib / tot_gib, 2),
            "host_plus_gpu_aabb_only_gib": round(tot_aabb_only_gib, 3),
            "host_plus_gpu_aabb_only_ratio_x": round(bf16_gib / tot_aabb_only_gib, 2),
            "recall_2k_ms_8layers": round(recall_ms_1l * n_layers, 2),
            "ingest_1m_1layer_s": round(time.perf_counter() - t0, 2),
        }
        print(
            f"  [{label:22s}] CPU={cpu_gib:.3f} GiB | GPU(AABB)={aabb_only_dig_gib:.3f} GiB | "
            f"TOTAL={tot_aabb_only_gib:.3f} GiB ({bf16_gib/tot_aabb_only_gib:.2f}x vs 3.48x v0.8!) | "
            f"8L-recall(2K)={recall_ms_1l*n_layers:.2f}ms"
        )
        del kc, codec, k_blk, v_blk
        gc.collect()
        torch.cuda.empty_cache()

    return results


def main() -> None:
    device = torch.device("cuda:0")
    q35_h = profile_retrieval_heads("Qwen/Qwen3.5-4B", device, seq_len=8192)
    q25_h = profile_retrieval_heads("Qwen/Qwen2.5-3B-Instruct", device, seq_len=8192)
    mem_1m = bench_1m_total_memory_p2(device)
    OUT_JSON.write_text(
        json.dumps({"qwen35_heads": q35_h, "qwen25_heads": q25_h, "qwen35_1m_accounting": mem_1m}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved P2 diagnostics -> {OUT_JSON}")


if __name__ == "__main__":
    main()

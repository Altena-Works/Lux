"""Prototype P1 Phase 1A: TurboQuant + 1-Bit QJL Unbiasedness, KL Parity & 131K 0-OOM Stress Test (GPU 1).

Tests on real `Qwen/Qwen3.5-4B` (24 GDN intact + all 8 Full-Attention layers TurboQuant):
  1. Preset comparison on real 4K/8K LongBench document:
       - Exact HF Full-KV (ground truth)
       - `tq4_v4` (3b MSE + 1b QJL K, 4b V -> 4.0b avg)
       - `tq4_v4_noqjl` (3b MSE K without QJL, 4b V -> QJL ablation!)
       - `tq3_v4` (2b MSE + 1b QJL K, 4b V -> 3.5b avg)
       - `tq3_v2` (2b MSE + 1b QJL K, 2b V -> 2.5b avg)
     Measures: Top-64 Logit KL vs Full-KV, Top-1 match, 16-token greedy parity, VRAM, TTFT, tok/s.
  2. 131,072-token (`128K`) full-context needle retrieval WITHOUT Co-Refresh & WITHOUT DeltaNet reset!
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from photon_r.engine.runtime import _forward_compact_outputs  # noqa: E402
from photon_r.retrofit.config import profile_from_hf_config  # noqa: E402
from photon_r.retrofit.hf_proxy import locate_decoder_layers  # noqa: E402
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill  # noqa: E402
from photon_r.torch_core.rope_ops import RoPESpec, apply_rope_partial_torch, yarn_frequencies_torch  # noqa: E402
from photon_r.torch_core.turboquant_kv import TurboQuantCodec, TurboQuantLayerCache  # noqa: E402

OUT_JSON = ROOT_DIR / "figures" / "measured" / "proto_p1_turboquant_sanity_5070ti.json"


class TurboQuantAttentionWrapper(torch.nn.Module):
    """Lightweight non-destructive wrapper around HF full-attention layers for TurboQuant P1."""

    def __init__(
        self,
        orig_attn: torch.nn.Module,
        layer_id: int,
        spec: RoPESpec,
        omega: torch.Tensor,
        kv_cache: TurboQuantLayerCache,
        *,
        q_tile_prefill: int = 512,
    ) -> None:
        super().__init__()
        self.orig_attn = orig_attn
        self.layer_id = layer_id
        self.spec = spec
        self.omega = omega
        self.kv_cache = kv_cache
        self.q_tile_prefill = q_tile_prefill

    def _extract_qkv(self, hs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, _ = hs.shape
        attn = self.orig_attn
        q_raw = attn.q_proj(hs)
        k_raw = attn.k_proj(hs)
        v_raw = attn.v_proj(hs)
        d = self.spec.head_dim
        h_kv = k_raw.shape[-1] // d
        h_q = q_raw.shape[-1] // d
        gate = None
        # Qwen3.5 full-attention outputs doubled Q (query + sigmoid gate interleaved per head!)
        if h_q == 2 * (attn.o_proj.in_features // d):
            h_q_eff = h_q // 2
            q_split = q_raw.view(bsz, seq_len, h_q_eff, 2 * d)
            q_pre = q_split[..., :d]
            gate = q_split[..., d:].reshape(bsz, seq_len, h_q_eff * d)
            h_q = h_q_eff
        else:
            q_pre = q_raw.view(bsz, seq_len, h_q, d)
        k_pre = k_raw.view(bsz, seq_len, h_kv, d)
        v_st = v_raw.view(bsz, seq_len, h_kv, d)
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q_pre = attn.q_norm(q_pre)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            k_pre = attn.k_norm(k_pre)
        return (
            q_pre.transpose(1, 2).contiguous(),
            k_pre.transpose(1, 2).contiguous(),
            v_st.transpose(1, 2).contiguous(),
            gate,
        )

    @torch.no_grad()
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        bsz, seq_len, _ = hs.shape
        q_pre, k_pre, v_st, gate = self._extract_qkv(hs)
        pos_ids = kwargs.get("position_ids")
        if pos_ids is not None:
            if pos_ids.ndim == 3:
                pos = pos_ids[0, 0, :seq_len].to(device=hs.device, dtype=torch.long)
            elif pos_ids.ndim == 2:
                pos = pos_ids[0, :seq_len].to(device=hs.device, dtype=torch.long)
            else:
                pos = pos_ids.reshape(-1)[:seq_len].to(device=hs.device, dtype=torch.long)
        else:
            s0 = self.kv_cache.total_tokens
            pos = torch.arange(s0, s0 + seq_len, device=hs.device, dtype=torch.long)
        pos_f = pos.to(torch.float32)
        q_rot = apply_rope_partial_torch(q_pre.float(), pos_f, self.spec, omega=self.omega).to(hs.dtype)
        k_rot = apply_rope_partial_torch(k_pre.float(), pos_f, self.spec, omega=self.omega).to(hs.dtype)
        self.kv_cache.append(k_rot, v_st, pos)

        # Sub-tile Q INSIDE attention_forward so each KV tile is unpacked ONCE per chunk!
        attn_out = self.kv_cache.attention_forward(q_rot, pos, causal=(seq_len > 1), q_subtile=self.q_tile_prefill)

        merged = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
        if gate is not None:
            merged = merged * torch.sigmoid(gate)
        return self.orig_attn.o_proj(merged), None


def attach_turboquant(
    model: torch.nn.Module,
    profile: Any,
    codec: TurboQuantCodec,
    *,
    sink_tokens: int = 16,
    recent_window: int = 128,
    tile_size: int = 2048,
) -> tuple[dict[int, TurboQuantAttentionWrapper], dict[int, TurboQuantLayerCache]]:
    layers = locate_decoder_layers(model)
    spec = RoPESpec(head_dim=profile.head_dim, rotary_dim=profile.rotary_dim, rope_theta=profile.rope_theta)
    omega = yarn_frequencies_torch(spec, device=codec.device)
    wrappers: dict[int, TurboQuantAttentionWrapper] = {}
    caches: dict[int, TurboQuantLayerCache] = {}
    for lid in profile.kv_source_layers:
        layer = layers[lid]
        orig = layer.self_attn
        kc = TurboQuantLayerCache(codec=codec, sink_tokens=sink_tokens, recent_window=recent_window, tile_size=tile_size)
        w = TurboQuantAttentionWrapper(orig, lid, spec, omega, kc)
        layer.self_attn = w
        wrappers[lid] = w
        caches[lid] = kc
    return wrappers, caches


def detach_turboquant(model: torch.nn.Module, wrappers: dict[int, TurboQuantAttentionWrapper]) -> None:
    layers = locate_decoder_layers(model)
    for lid, w in wrappers.items():
        layers[lid].self_attn = w.orig_attn


@torch.no_grad()
def run_prefill_and_decode(
    model: torch.nn.Module,
    ids: torch.Tensor,
    device: torch.device,
    *,
    chunk_size: int = 2048,
    decode_steps: int = 16,
) -> tuple[torch.Tensor, list[int], float, float, float]:
    text_cfg = getattr(model.config, "text_config", model.config)
    hf_cache = DynamicCache(config=text_cfg)
    prompt_len = int(ids.shape[1])
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    out = None
    with fast_deltanet_prefill():
        for s0 in range(0, prompt_len, chunk_size):
            s1 = min(prompt_len, s0 + chunk_size)
            pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
            out = _forward_compact_outputs(
                model, ids[:, s0:s1], pos, need_logits=(s1 == prompt_len), need_hidden_states=False,
                extra_kwargs={"cache": hf_cache, "use_cache": True},
            )
    torch.cuda.synchronize(device)
    ttft = time.perf_counter() - t0
    last_logits = out.logits[:, -1, :].float().clone()
    del out
    gen = [int(last_logits.argmax(dim=-1).item())]
    cur_pos = prompt_len
    t_d0 = time.perf_counter()
    for _ in range(decode_steps - 1):
        od = _forward_compact_outputs(
            model,
            torch.tensor([[gen[-1]]], device=device, dtype=torch.long),
            torch.tensor([[cur_pos]], device=device, dtype=torch.long),
            need_logits=True, need_hidden_states=False,
            extra_kwargs={"cache": hf_cache, "use_cache": True},
        )
        gen.append(int(od.logits[:, -1, :].argmax(dim=-1).item()))
        cur_pos += 1
    torch.cuda.synchronize(device)
    dec_tps = max(1, decode_steps - 1) / max(1e-6, time.perf_counter() - t_d0)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    del hf_cache
    return last_logits, gen, ttft, dec_tps, peak_gib


def topk_kl(ref_logits: torch.Tensor, test_logits: torch.Tensor, k: int = 64) -> float:
    topv, topi = torch.topk(ref_logits, k=k, dim=-1)
    p = F.softmax(topv, dim=-1)
    q_log = F.log_softmax(test_logits.gather(-1, topi), dim=-1)
    return float(F.kl_div(q_log, p, reduction="batchmean").item())


def main() -> None:
    device = torch.device("cuda:0")
    model_id = "Qwen/Qwen3.5-4B"
    print(f"Loading {model_id} on {torch.cuda.get_device_name(device)}...")
    cfg = AutoConfig.from_pretrained(model_id)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa", use_kernels=False
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    profile = profile_from_hf_config(cfg)

    # 1. Mathematical Unbiasedness Test (synthetic random Gaussian + heavy-tailed outlier keys)
    print("\n=== 1. TurboQuant-QJL Exact Mathematical Unbiasedness Check (D=256) ===")
    math_check = {}
    for fmt in ("tq4_mse_v4", "tq4_v4", "tq4_v4_noqjl", "tq3_v4", "tq3_v2"):
        codec = TurboQuantCodec(256, fmt=fmt, device=device, dtype=torch.bfloat16)
        torch.manual_seed(7)
        k_syn = torch.randn((1, 4, 2048, 256), device=device, dtype=torch.bfloat16)
        # Inject realistic RoPE channel outliers (10x magnitude on 4 channels!)
        k_syn[..., :4] *= 10.0
        v_syn = torch.randn((1, 4, 2048, 256), device=device, dtype=torch.bfloat16)
        q_syn = torch.randn((1, 4, 4, 256), device=device, dtype=torch.bfloat16)
        q_syn[..., :4] *= 5.0
        exact_dot = torch.matmul(q_syn.float(), k_syn.float().transpose(-1, -2))
        blk = codec.quantize_kv(k_syn, v_syn)
        q_r = torch.matmul(q_syn, codec.R_T)
        q_s = torch.matmul(q_r, codec.S_T)
        est_dot, _ = codec.tile_scores_and_v(q_r, q_s, blk)
        diff = est_dot - exact_dot
        rel_bias = float(diff.mean().item() / max(1e-6, exact_dot.std().item()))
        rel_rmse = float(diff.pow(2).mean().sqrt().item() / max(1e-6, exact_dot.std().item()))
        raw_bytes = k_syn.numel() * 2 + v_syn.numel() * 2
        q_bytes = sum(t.numel() * t.element_size() for t in blk.values())
        math_check[fmt] = {
            "rel_mean_bias": round(rel_bias, 5),
            "rel_rmse": round(rel_rmse, 4),
            "compression_x": round(raw_bytes / q_bytes, 2),
        }
        print(f"  {fmt:14s}: comp={math_check[fmt]['compression_x']:.2f}x | rel_bias={rel_bias:+.5f} | rel_rmse={rel_rmse:.4f}")

    # 2. Real 8K Document Logit KL & Greedy Parity vs Exact Full-KV
    print("\n=== 2. Real 8K Document Logit KL & 16-Token Greedy Parity (Qwen3.5-4B) ===")
    import proto_val_dataset as pvd
    pv_items = pvd.build_proto_val_items(tok, n_lb1_per_task=1, n_lb2_std_per_domain=0, n_lb2_ultra_per_domain=0)
    sample_it = pv_items[2]  # MultiFieldQA unseen item!
    full_text = sample_it["context_prefix"] + sample_it["query_suffix"]
    ids_8k = tok.encode(full_text, return_tensors="pt").to(device)
    print(f"  Test doc: {sample_it['id']} ({ids_8k.shape[1]} tokens)")

    gc.collect()
    torch.cuda.empty_cache()
    ref_logits, ref_gen, ref_ttft, ref_tps, ref_pk = run_prefill_and_decode(model, ids_8k, device, decode_steps=16)
    print(f"  [Full-KV BF16] TTFT={ref_ttft:.2f}s | dec={ref_tps:.1f} tok/s | peak={ref_pk:.2f} GiB | ans='{tok.decode(ref_gen, skip_special_tokens=True).strip()}'")

    parity_rows = {"full_kv": {"ttft_s": round(ref_ttft, 2), "dec_tok_s": round(ref_tps, 1), "peak_gib": round(ref_pk, 2), "ans": tok.decode(ref_gen, skip_special_tokens=True).strip()}}
    for fmt in ("tq4_mse_v4", "tq4_v4", "tq4_v4_noqjl", "tq3_v4", "tq3_v2"):
        gc.collect()
        torch.cuda.empty_cache()
        codec = TurboQuantCodec(profile.head_dim, fmt=fmt, device=device, dtype=torch.bfloat16)
        wrappers, caches = attach_turboquant(model, profile, codec, sink_tokens=16, recent_window=128, tile_size=2048)
        try:
            logits, gen, ttft, tps, pk = run_prefill_and_decode(model, ids_8k, device, decode_steps=16)
            kv_b = sum(c.nbytes_summary()["total_bytes"] for c in caches.values())
        finally:
            detach_turboquant(model, wrappers)
            del caches, wrappers, codec
            gc.collect()
            torch.cuda.empty_cache()
        kl64 = topk_kl(ref_logits, logits, k=64)
        cos = float(F.cosine_similarity(ref_logits, logits, dim=-1).item())
        match_n = sum(1 for a, b in zip(ref_gen, gen) if a == b)
        bf16_kv_b = ids_8k.shape[1] * 32768
        parity_rows[fmt] = {
            "top64_kl": round(kl64, 5),
            "logit_cos": round(cos, 6),
            "top1_match": (ref_gen[0] == gen[0]),
            "greedy_match_16": match_n,
            "kv_mib": round(kv_b / (1024**2), 2),
            "kv_comp_x": round(bf16_kv_b / max(1, kv_b), 2),
            "ttft_s": round(ttft, 2),
            "dec_tok_s": round(tps, 1),
            "peak_gib": round(pk, 2),
            "ans": tok.decode(gen, skip_special_tokens=True).strip(),
        }
        print(
            f"  [{fmt:12s}] KL64={kl64:.5f} | cos={cos:.6f} | match={match_n:2d}/16 | "
            f"KV={parity_rows[fmt]['kv_mib']:5.1f}MiB ({parity_rows[fmt]['kv_comp_x']:.2f}x) | "
            f"TTFT={ttft:.2f}s | dec={tps:.1f} tok/s | peak={pk:.2f}GiB | ans='{parity_rows[fmt]['ans']}'"
        )

    # 3. 131,072-Token (128K) Full-Context Needle Test WITHOUT Co-Refresh & WITHOUT DeltaNet Reset!
    print("\n=== 3. 131K Full-Context Needle Recall (0 Co-Refresh, 24/24 GDN Intact, 8/8 Attn TurboQuant) ===")
    needle_code = "ORION-7392-DELTA"
    filler_ids = tok.encode(
        "The regional transit authority publishes quarterly ridership statistics and station maintenance schedules for all commuter lines. ",
        add_special_tokens=False,
    )
    needle_ids = tok.encode(
        f"\n[CONFIDENTIAL RECORD] The primary reactor override authorization key is {needle_code}.\n",
        add_special_tokens=False,
    )
    q_ids = tok.encode(
        "\n\nQuestion: What is the primary reactor override authorization key mentioned in the text? Output ONLY the exact code.\nAnswer:",
        add_special_tokens=False,
    )
    target_len = 131_072
    body: list[int] = []
    while len(body) < target_len - len(needle_ids) - len(q_ids) - 16:
        body.extend(filler_ids)
    mid = len(body) // 2
    seq_128k = [tok.bos_token_id or 151644] + body[:mid] + needle_ids + body[mid : target_len - len(needle_ids) - len(q_ids) - 1] + q_ids
    ids_128k = torch.tensor([seq_128k], device=device, dtype=torch.long)

    gc.collect()
    torch.cuda.empty_cache()
    codec = TurboQuantCodec(profile.head_dim, fmt="tq4_mse_v4", device=device, dtype=torch.bfloat16)
    wrappers, caches = attach_turboquant(model, profile, codec, sink_tokens=16, recent_window=128, tile_size=2048)
    try:
        _, gen_128k, ttft_128k, tps_128k, pk_128k = run_prefill_and_decode(model, ids_128k, device, decode_steps=20)
        kv_128k_b = sum(c.nbytes_summary()["total_bytes"] for c in caches.values())
    finally:
        detach_turboquant(model, wrappers)
        del caches, wrappers, codec
        gc.collect()
        torch.cuda.empty_cache()
    ans_128k = tok.decode(gen_128k, skip_special_tokens=True).strip()
    hit_128k = needle_code in ans_128k
    stress_128k = {
        "tokens": int(ids_128k.shape[1]),
        "fmt": "tq4_mse_v4",
        "kv_gib": round(kv_128k_b / (1024**3), 3),
        "bf16_equiv_gib": round((ids_128k.shape[1] * 32768) / (1024**3), 3),
        "kv_comp_x": round((ids_128k.shape[1] * 32768) / max(1, kv_128k_b), 2),
        "peak_vram_gib": round(pk_128k, 2),
        "ttft_s": round(ttft_128k, 2),
        "dec_tok_s": round(tps_128k, 1),
        "needle_hit": hit_128k,
        "output": ans_128k,
    }
    print(
        f"  [131K tq4_v4] KV={stress_128k['kv_gib']:.3f} GiB (vs {stress_128k['bf16_equiv_gib']:.2f} GiB = {stress_128k['kv_comp_x']:.2f}x) | "
        f"peak={pk_128k:.2f} GiB | TTFT={ttft_128k:.1f}s | dec={tps_128k:.1f} tok/s | HIT={hit_128k} | out='{ans_128k}'"
    )

    OUT_JSON.write_text(
        json.dumps({"math_unbiasedness": math_check, "real_8k_parity": parity_rows, "stress_131k": stress_128k}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()

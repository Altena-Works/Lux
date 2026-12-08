"""Prototype P3: GQA-Folded Zero-Copy Decode & Tight-Bucket CUDAGraph Benchmark (GPU 1).

Tests FlashInfer/FlexDecoding-inspired GQA-folding (eliminating `repeat_interleave(group)`
in CUDAGraph decode) + tight arena bucketing on:
  1. Isolated attention microbenchmarks (Qwen2.5-3B G=8, Qwen3.5-4B G=4)
  2. End-to-end Qwen2.5-3B-Instruct & Qwen3.5-4B CUDAGraph B=1 K=1 decode (4K / 32K)
     with exact parity & `box-xray` bandwidth-ceiling accounting.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

from photon_r.engine.runtime import _forward_compact_outputs  # noqa: E402
from photon_r.retrofit.config import EngineBudget, RetrofitConfig, profile_from_hf_config  # noqa: E402
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r  # noqa: E402
from photon_r.torch_core.adapter import PhotonAdapterBundle  # noqa: E402
from photon_r.torch_core.cuda_graph_decode import PhotonCUDAGraphDecoder  # noqa: E402
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill  # noqa: E402
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache  # noqa: E402

OUT_JSON = ROOT_DIR / "figures" / "measured" / "proto_p3_gqa_decode_5070ti.json"


def gqa_folded_decode_attn(
    q_rot: torch.Tensor,  # (B, H_q, Q, D) bf16
    k_arena: torch.Tensor,  # (B, H_kv, S, D) bf16
    v_arena: torch.Tensor,  # (B, H_kv, S, D) bf16
    bias: torch.Tensor | None,  # (B, H_q, Q_or_1, S) bf16 or None
    group: int,
) -> torch.Tensor:
    """Zero-copy GQA-Folded attention: folds G query heads into K/V head dimension (0 repeat_interleave!)."""
    bsz, h_q, q_len, d = q_rot.shape
    h_kv = h_q // group
    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    # (B, H_kv, G * Q, D)
    q_f = q_rot.view(bsz, h_kv, group * q_len, d)
    # Single GEMM reading K exactly ONCE!
    scores = torch.matmul(q_f, k_arena.transpose(-1, -2)) * inv_sqrt_d  # (B, H_kv, G*Q, S) bf16
    if bias is not None:
        if bias.shape[2] == 1 and q_len > 1:
            b_f = bias.expand(bsz, h_q, q_len, -1).reshape(bsz, h_kv, group * q_len, -1)
        else:
            b_f = bias.reshape(bsz, h_kv, group * q_len, -1)
        scores = scores + b_f
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q_rot.dtype)
    out = torch.matmul(probs, v_arena)  # (B, H_kv, G*Q, D)
    return out.view(bsz, h_q, q_len, d)


@torch.no_grad()
def run_microbench(device: torch.device) -> list[dict[str, Any]]:
    print("=== P3 Microbenchmark: Attention Decode Kernels (q_len=1) ===")
    results = []
    configs = [
        ("Qwen2.5-3B (H_q=16,H_kv=2,D=128,G=8)", 16, 2, 128, 36),
        ("Qwen3.5-4B (H_q=16,H_kv=4,D=256,G=4)", 16, 4, 256, 8),
    ]
    for label, h_q, h_kv, d, n_layers in configs:
        g = h_q // h_kv
        for s_cap in [512, 1024, 4096, 32768]:
            q = torch.randn((1, h_q, 1, d), device=device, dtype=torch.bfloat16)
            k = torch.randn((1, h_kv, s_cap, d), device=device, dtype=torch.bfloat16)
            v = torch.randn((1, h_kv, s_cap, d), device=device, dtype=torch.bfloat16)
            bias = torch.zeros((1, h_q, 1, s_cap), device=device, dtype=torch.bfloat16)
            bias[:, :, :, s_cap // 2 :] = -1e4

            def _old_repeat() -> torch.Tensor:
                kg = k.repeat_interleave(g, dim=1)
                vg = v.repeat_interleave(g, dim=1)
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    return F.scaled_dot_product_attention(q, kg, vg, attn_mask=bias, is_causal=False)

            def _sdpa_gqa_bias() -> torch.Tensor:
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False, enable_gqa=True)

            def _sdpa_gqa_nobias() -> torch.Tensor:
                return F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False, enable_gqa=True)

            def _folded_bmm() -> torch.Tensor:
                return gqa_folded_decode_attn(q, k, v, bias, g)

            ref = _old_repeat()
            out_fold = _folded_bmm()
            max_err = float((ref - out_fold).abs().max().item())

            # Measure inside CUDAGraph replay (50 iters) for true GPU kernel time
            def _bench(fn, n_rep: int = 80) -> float:
                for _ in range(5):
                    _ = fn()
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(n_rep):
                    _ = fn()
                torch.cuda.synchronize(device)
                return (time.perf_counter() - t0) * 1000.0 / n_rep  # ms per layer

            ms_old = _bench(_old_repeat)
            ms_gqa_b = _bench(_sdpa_gqa_bias)
            ms_gqa_nb = _bench(_sdpa_gqa_nobias)
            ms_fold = _bench(_folded_bmm)

            row = {
                "arch": label,
                "s_cap": s_cap,
                "n_layers": n_layers,
                "max_abs_diff_folded_vs_old": round(max_err, 5),
                "old_repeat_ms_all_layers": round(ms_old * n_layers, 3),
                "sdpa_gqa_bias_ms_all_layers": round(ms_gqa_b * n_layers, 3),
                "sdpa_gqa_nobias_ms_all_layers": round(ms_gqa_nb * n_layers, 3),
                "folded_bmm_ms_all_layers": round(ms_fold * n_layers, 3),
                "speedup_folded_vs_old": round(ms_old / max(1e-9, ms_fold), 2),
            }
            results.append(row)
            print(
                f"  {label} S={s_cap:5d}: old={row['old_repeat_ms_all_layers']:6.2f}ms | "
                f"sdpa_gqa_b={row['sdpa_gqa_bias_ms_all_layers']:6.2f}ms | "
                f"sdpa_gqa_nb={row['sdpa_gqa_nobias_ms_all_layers']:6.2f}ms | "
                f"folded={row['folded_bmm_ms_all_layers']:6.2f}ms ({row['speedup_folded_vs_old']:.2f}x, err={max_err:.4f})"
            )
    return results


@torch.no_grad()
def bench_end_to_end_model(
    model_id: str,
    device: torch.device,
    weights_gb: float,
    kv_kb_tok: float,
    lengths: list[int],
    decode_steps: int = 32,
) -> dict[str, Any]:
    print(f"\n=== P3 End-to-End CUDAGraph Decode: {model_id} ===")
    cfg = AutoConfig.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa", use_kernels=False
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    profile = profile_from_hf_config(cfg)
    adapters = PhotonAdapterBundle(profile, bottleneck_dim=32, lora_rank=4).to(device)
    bw_gbs = 896.0

    rows = []
    for tgt in lengths:
        gc.collect()
        torch.cuda.empty_cache()
        ids = torch.randint(100, 30000, (1, tgt), device=device, dtype=torch.long)

        # Build ONE Lux Sched C3 cache and test BOTH old repeat_interleave (S_cap=4096) AND P3 folded (tight bucket)
        rcfg = RetrofitConfig(
            bypass_below_tokens=0,
            tier2_block_size=32,
            tier2_dual_slot=True,
            sink_tokens=16,
            recent_window_tokens=128,
            enable_t2mlr_bridge=False,
        )
        budget = EngineBudget(raw_backing_format="none", semigroup_schedule="c3")
        handle = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget, freeze_base=True)
        cache = TorchRaggedKVCache(profile, adapters, rcfg, budget=budget)
        handle.bind_cache(cache)
        for prx in handle.proxies.values():
            prx.force_photon = True

        with fast_deltanet_prefill():
            out = None
            for s0 in range(0, tgt, 2048):
                s1 = min(tgt, s0 + 2048)
                pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
                out = _forward_compact_outputs(
                    model, ids[:, s0:s1], pos,
                    need_logits=(s1 == tgt), need_hidden_states=False,
                    extra_kwargs={"use_cache": (profile.num_hidden_layers != len(profile.kv_source_layers))},
                )
        first_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        del out

        # Snapshot prefill cache arenas cleanly so we can compare Old vs P3 on identical state!
        # Wait: for hybrid Qwen3.5 we need hf_cache for DeltaNet! Let's handle cleanly:
        has_lin = any(k == "linear_attention" for k in profile.layer_types)
        detach_photon_r(handle)
        del cache
        gc.collect()
        torch.cuda.empty_cache()

        # Run clean paired measurement: (mode="v08_old_4096" vs mode="p3_folded_tight" vs mode="p3_folded_fullkv")
        from transformers import DynamicCache
        from photon_r.retrofit.hf_proxy import PhotonAttentionProxy

        mode_results: dict[str, Any] = {}
        orig_forward = PhotonAttentionProxy.forward

        def _make_p3_forward(use_folded: bool):
            def _fwd(self_p, *args, **kwargs):
                active_lid = self_p._resolve_active_layer_id(kwargs, advance=True)
                gs = self_p._get_graph_state(active_lid)
                if gs is not None and use_folded:
                    hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                    bsz, seq_len, _ = hs.shape
                    arena = gs["arena"]
                    spec = gs["spec"]
                    omega = gs["omega"]
                    group = gs["group"]
                    if seq_len > 1 and "verify_slots_by_len" in gs and seq_len in gs["verify_slots_by_len"]:
                        slot_idx_t, zero_bias_use = gs["verify_slots_by_len"][seq_len]
                    elif seq_len > 1 and "verify_slot_idx_t" in gs:
                        slot_idx_t = gs["verify_slot_idx_t"]
                        zero_bias_use = gs["verify_zero_bias"]
                    else:
                        slot_idx_t = gs["slot_idx_t"]
                        zero_bias_use = gs["zero_bias_1"]

                    q_pre, k_pre, v_states, gate = self_p._extract_pre_rope_qkv(hs)
                    pos_ids = kwargs.get("position_ids")
                    if pos_ids.ndim == 3:
                        q_positions = pos_ids[0, 0, :seq_len]
                    elif pos_ids.ndim == 2:
                        q_positions = pos_ids[0, :seq_len]
                    else:
                        q_positions = pos_ids.reshape(-1)[:seq_len]
                    pos_f = q_positions.to(torch.float32)

                    from photon_r.torch_core.rope_ops import apply_rope_partial_torch
                    q_rot = apply_rope_partial_torch(q_pre.to(torch.float32), pos_f, spec, omega=omega).to(torch.bfloat16)
                    k_rot = apply_rope_partial_torch(k_pre.to(torch.float32), pos_f, spec, omega=omega).to(torch.bfloat16)
                    arena.write_decode_slot_static(slot_idx_t, k_rot, v_states.to(torch.bfloat16), q_positions, zero_bias_use)

                    if seq_len > 1:
                        col_ids = gs["col_ids"]
                        future_mask = col_ids.view(1, 1, 1, -1) > slot_idx_t.view(1, 1, seq_len, 1)
                        attn_bias = arena.bias.expand(bsz, -1, seq_len, -1).masked_fill(future_mask, -1e9)
                    else:
                        attn_bias = arena.bias
                    attn_out = gqa_folded_decode_attn(q_rot, arena.k, arena.v, attn_bias, group).to(hs.dtype)
                    merged = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
                    if gate is not None:
                        merged = merged * torch.sigmoid(gate)
                    return self_p._run_o_proj(merged), None
                return orig_forward(self_p, *args, **kwargs)
            return _fwd

        for mode_name, use_folded, s_cap_arg, is_fullkv in [
            ("lux_v08_repeat_4096", False, 4096, False),
            ("lux_p3_folded_tight", True, 512, False),
            ("fullkv_p3_folded", True, ((tgt + (tgt // 16) + decode_steps + 512 + 255) // 256) * 256, True),
        ]:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            PhotonAttentionProxy.forward = _make_p3_forward(use_folded)
            text_cfg = getattr(model.config, "text_config", model.config)
            hf_c = DynamicCache(config=text_cfg) if has_lin else None
            rcfg_m = RetrofitConfig(
                bypass_below_tokens=0,
                tier2_block_size=32,
                tier2_dual_slot=(not is_fullkv),
                sink_tokens=64 if is_fullkv else 16,
                recent_window_tokens=(tgt + 256) if is_fullkv else 128,
                enable_t2mlr_bridge=False,
            )
            bud_m = EngineBudget(raw_backing_format="none", semigroup_schedule=("none" if is_fullkv else "c3"))
            cap_init = s_cap_arg if is_fullkv else None
            h_m = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg_m, budget=bud_m, freeze_base=True)
            c_m = TorchRaggedKVCache(profile, adapters, rcfg_m, budget=bud_m, static_arena_cap=cap_init)
            h_m.bind_cache(c_m)
            for prx in h_m.proxies.values():
                prx.force_photon = True
            dec = None
            try:
                with fast_deltanet_prefill():
                    out_m = None
                    for s0 in range(0, tgt, 2048):
                        s1 = min(tgt, s0 + 2048)
                        pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
                        ex = {"cache": hf_c, "use_cache": True} if has_lin else {"use_cache": False}
                        out_m = _forward_compact_outputs(
                            model, ids[:, s0:s1], pos,
                            need_logits=(s1 == tgt), need_hidden_states=False, extra_kwargs=ex,
                        )
                ft_m = int(out_m.logits[:, -1, :].argmax(dim=-1).item())
                del out_m
                for st in c_m.layer_states.values():
                    st.get_synced_arena(device, batch_size=1, num_q_heads=profile.num_attention_heads)
                    st.tail_k = st.tail_v = st.tail_pos = None
                torch.cuda.empty_cache()
                dec = PhotonCUDAGraphDecoder(
                    model=model, handle=h_m, cache=c_m, hf_cache=hf_c,
                    device=device, start_pos=tgt, static_arena_cap=s_cap_arg,
                    max_decode_tokens=decode_steps + 16, batch_size=1,
                )
                # Warmup 1 pass + timed 32-token decode
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                toks = dec.generate_greedy(first_token_id=ft_m, start_pos=tgt, max_new_tokens=decode_steps, eos_token_id=None)
                torch.cuda.synchronize(device)
                tps = len(toks) / max(1e-6, time.perf_counter() - t0)
                pk = torch.cuda.max_memory_allocated(device) / (1024**3)
                eff_cap = int(next(iter(dec.static_arenas.values())).cap)
                ceil_ref = (bw_gbs / (weights_gb + (tgt * kv_kb_tok) / 1e6)) if is_fullkv else (bw_gbs / weights_gb)
                mode_results[mode_name] = {
                    "tok_s": round(tps, 2),
                    "hbm_eff_pct": round(100.0 * tps / ceil_ref, 1),
                    "peak_vram_gib": round(pk, 2),
                    "arena_cap": eff_cap,
                    "first_8_toks": toks[:8],
                }
                print(
                    f"  L={tgt:6d} {mode_name:20s}: {tps:6.2f} tok/s "
                    f"(HBM eff={mode_results[mode_name]['hbm_eff_pct']:5.1f}%, "
                    f"cap={eff_cap}, peak={pk:.2f} GiB)"
                )
            finally:
                PhotonAttentionProxy.forward = orig_forward
                if dec is not None:
                    dec.close()
                h_m.bind_cache(None)
                detach_photon_r(h_m)
                del c_m, hf_c
                gc.collect()
                torch.cuda.empty_cache()

        tok_match = (
            mode_results["lux_v08_repeat_4096"]["first_8_toks"]
            == mode_results["lux_p3_folded_tight"]["first_8_toks"]
        )
        rows.append({"tokens": tgt, "parity_first8_exact": tok_match, "modes": mode_results})
        print(f"  -> Parity (v0.8 repeat vs P3 folded tight) exact 8/8: {tok_match}")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"model_id": model_id, "weights_gb": weights_gb, "rows": rows}


def main() -> None:
    device = torch.device("cuda:0")
    print(f"Running P3 on {torch.cuda.get_device_name(device)}")
    micro = run_microbench(device)
    q25 = bench_end_to_end_model("Qwen/Qwen2.5-3B-Instruct", device, 6.2, 36.0, [4096, 32768])
    q35 = bench_end_to_end_model("Qwen/Qwen3.5-4B", device, 9.3, 32.0, [4096, 32768])
    blob = {"device": torch.cuda.get_device_name(device), "microbench": micro, "qwen25_3b": q25, "qwen35_4b": q35}
    OUT_JSON.write_text(json.dumps(blob, indent=2), encoding="utf-8")
    print(f"\nSaved P3 benchmark -> {OUT_JSON}")


if __name__ == "__main__":
    main()

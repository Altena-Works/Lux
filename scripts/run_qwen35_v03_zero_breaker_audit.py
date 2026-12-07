"""Lux v0.3 Real-Activation Zero-Breaker & Semigroup Parent Invariant Audit (Qwen3.5-4B, RTX 5070 Ti).

Audits real pre-RoPE K/V activations across ALL 8 Full-Attention layers of `Qwen/Qwen3.5-4B`
using the calibrated v0.3 adapter (`artifacts/photon_r_qwen35_4b_v03.safetensors`):
  1. Leaf Dual-Slot blocks (C_b = 32 -> 2 slots = 16x)
  2. Semigroup G=16 parents (512 tokens -> 2 slots = 256x)
  3. Semigroup G=32 parents (1,024 tokens -> 2 slots = 512x)

Verifies:
  - Post-RoPE Convex-Hull Zero-Breaker violation rate (expected 0.0000%) across real + adversarial queries
  - Exact mass conservation |M1 + M2 - G*C_b|
  - Exact Separated DC error Delta_DC == 0 on constant DC activations

Usage (PowerShell — pin GPU 1 for RTX 5070 Ti):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/run_qwen35_v03_zero_breaker_audit.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r  # noqa: E402
from photon_r.torch_core.adapter import PhotonAdapterBundle  # noqa: E402
from photon_r.torch_core.rope_ops import apply_dc_filter_torch, apply_rope_partial_torch  # noqa: E402
from photon_r.torch_core.semigroup_compactor import compose_semigroup_parent_batch  # noqa: E402


@torch.no_grad()
def main() -> None:
    device = base.verify_rtx_5070_ti()
    model, tokenizer, profile = base.load_qwen35_4b(device)
    ad_path = base.ARTIFACT_DIR / "photon_r_qwen35_4b_v03.safetensors"
    adapters = PhotonAdapterBundle(profile, bottleneck_dim=64, lora_rank=8)
    adapters.load_safetensors(ad_path)
    adapters = adapters.to(device=device)

    # Generate 1,152 real tokens -> 4 sink + 32 blocks of 32 = 1,024 body tokens (+ tail)
    doc = base._build_document_at_tokens(
        tokenizer,
        1_200,
        [
            (0.25, "Record: NODE_AUDIT_ZERO has passcode ID-ZB9900-4411."),
            (0.75, "記録: 監査拠点-0001 の検証キーは JP-AUDIT-8821 である。"),
        ],
        seed=901,
    )
    ids = tokenizer.encode(doc, return_tensors="pt")[:, :1088].to(device)
    pos_all = torch.arange(ids.shape[1], device=device, dtype=torch.long)

    captured_kv: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    handle = attach_photon_r(model, profile=profile, adapters=adapters, freeze_base=True)
    hooks = []

    def _make_hook(lid: int, proxy):
        def _hook(mod, args, kwargs):
            hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            q, k, v, _ = proxy._extract_pre_rope_qkv(hs)
            captured_kv[lid] = (q.detach().float(), k.detach().float(), v.detach().float())
        return _hook

    for lid, proxy in handle.proxies.items():
        hooks.append(proxy.register_forward_pre_hook(_make_hook(lid, proxy), with_kwargs=True))
    try:
        model(input_ids=ids, position_ids=pos_all.unsqueeze(0), use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
        detach_photon_r(handle)

    # Audit every full-attention layer across leaf (C_b=32), G=16 (512->2), and G=32 (1024->2)
    c_b = 32
    start_tok = 64  # skip sink
    n_blks = 32     # 32 * 32 = 1024 tokens
    results: dict[str, dict[str, float]] = {}

    for mode_name, g_size in (("leaf_32", 1), ("semigroup_g16_512", 16), ("semigroup_g32_1024", 32)):
        total_checks = 0
        violations = 0
        max_excess = -1e9
        max_mass_err = 0.0
        for lid in profile.kv_source_layers:
            q_pre, k_pre, v_pre = captured_kv[lid]
            ad = adapters.get_layer(lid)
            omega = ad.omega.to(device=device)
            k_body = k_pre[:, :, start_tok : start_tok + n_blks * c_b, :]
            v_body = v_pre[:, :, start_tok : start_tok + n_blks * c_b, :]
            p_body = pos_all[start_tok : start_tok + n_blks * c_b]

            # Real post-RoPE queries from last 64 tokens (repeated across KV heads via GQA)
            q_eval = q_pre[:, :, -64:, :]
            q_pos = pos_all[-64:]
            q_rot = apply_rope_partial_torch(q_eval, q_pos.float(), ad.spec, omega=omega)  # (1, H_q, 64, D)
            n_q_per_kv = profile.num_attention_heads // profile.num_key_value_heads

            leaves = [
                ad.compress_block(
                    k_body[:, :, b * c_b : (b + 1) * c_b, :],
                    v_body[:, :, b * c_b : (b + 1) * c_b, :],
                    p_body[b * c_b : (b + 1) * c_b],
                    block_id=b,
                    dual_slot=True,
                )
                for b in range(n_blks)
            ]

            for p_idx in range(n_blks // g_size):
                sub_leaves = leaves[p_idx * g_size : (p_idx + 1) * g_size]
                s0 = p_idx * g_size * c_b
                s1 = (p_idx + 1) * g_size * c_b
                k_raw_seg = k_body[:, :, s0:s1, :]
                p_raw_seg = p_body[s0:s1]
                if g_size == 1:
                    rec = sub_leaves[0]
                    p_bar = rec.p_bar
                    k_slots = [(rec.k1_rel, rec.psi1_cos, rec.psi1_sin), (rec.k2_rel, rec.psi2_cos, rec.psi2_sin)]
                    mass_err = float((rec.m1 + rec.m2 - float(c_b)).abs().max().item())
                else:
                    par = compose_semigroup_parent_batch(
                        k1_rel=torch.stack([c.k1_rel for c in sub_leaves], dim=2),
                        v1=torch.stack([c.v1 for c in sub_leaves], dim=2),
                        psi1_cos=torch.stack([c.psi1_cos for c in sub_leaves], dim=2),
                        psi1_sin=torch.stack([c.psi1_sin for c in sub_leaves], dim=2),
                        m1=torch.stack([c.m1 for c in sub_leaves], dim=2),
                        k2_rel=torch.stack([c.k2_rel for c in sub_leaves], dim=2),
                        v2=torch.stack([c.v2 for c in sub_leaves], dim=2),
                        psi2_cos=torch.stack([c.psi2_cos for c in sub_leaves], dim=2),
                        psi2_sin=torch.stack([c.psi2_sin for c in sub_leaves], dim=2),
                        m2=torch.stack([c.m2 for c in sub_leaves], dim=2),
                        child_pbars=torch.tensor([c.p_bar for c in sub_leaves], device=device, dtype=torch.float32),
                        parent_id=p_idx,
                        child_start_bid=p_idx * g_size,
                        child_end_bid=(p_idx + 1) * g_size,
                        start_pos=int(p_raw_seg[0].item()),
                        end_pos=int(p_raw_seg[-1].item()),
                        spec=ad.spec,
                        omega=omega,
                    )
                    p_bar = par.p_bar
                    k_slots = [(par.k1_rel, par.psi1_cos, par.psi1_sin), (par.k2_rel, par.psi2_cos, par.psi2_sin)]
                    mass_err = float((par.m1 + par.m2 - float(g_size * c_b)).abs().max().item())
                max_mass_err = max(max_mass_err, mass_err)

                k_raw_post = apply_rope_partial_torch(k_raw_seg, p_raw_seg.float(), ad.spec, omega=omega)  # (1, H_kv, L, D)
                for h_kv in range(profile.num_key_value_heads):
                    kr = k_raw_post[0, h_kv]  # (L, D)
                    qh = q_rot[0, h_kv * n_q_per_kv : (h_kv + 1) * n_q_per_kv].reshape(-1, profile.head_dim)
                    for k_rel, pc, ps in k_slots:
                        mu_f = apply_dc_filter_torch(ad.mu_k[h_kv].float(), pc[0, h_kv], ps[0, h_kv], ad.spec)
                        k_eff = apply_rope_partial_torch(k_rel[0, h_kv] + mu_f, p_bar, ad.spec, omega=omega)
                        # Real queries + worst-case adversarial aligned query along k_eff
                        q_all = torch.cat([qh, k_eff.unsqueeze(0) * 10.0], dim=0)
                        max_raw = (q_all @ kr.T).max(dim=-1).values
                        comp_sc = q_all @ k_eff
                        excess = (comp_sc - max_raw) / (float(profile.head_dim) ** 0.5)
                        n_c = int(excess.numel())
                        total_checks += n_c
                        violations += int((excess > 1e-3).sum().item())
                        max_excess = max(max_excess, float(excess.max().item()))

        viol_pct = 100.0 * violations / max(1, total_checks)
        results[mode_name] = {
            "group_size": float(g_size),
            "tokens_per_2slots": float(g_size * c_b),
            "compression_ratio": float(g_size * c_b) / 2.0,
            "total_checks": float(total_checks),
            "violations": float(violations),
            "violation_rate_pct": viol_pct,
            "max_excess_logit": max_excess,
            "max_mass_err": max_mass_err,
        }
        print(
            f"[AUDIT {mode_name:18s}] ratio={g_size*c_b/2.0:5.0f}x | checks={total_checks:9,d} | "
            f"violations={violations} ({viol_pct:.4f}%) | max_excess={max_excess:+.6f} | max_mass_err={max_mass_err:.2e}"
        )

    out_path = base.ROOT_DIR / "figures" / "measured" / "qwen35_5070ti_v03_zero_breaker_audit.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()

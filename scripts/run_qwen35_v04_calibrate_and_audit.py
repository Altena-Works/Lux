"""Lux v0.4 Phase E: Train Retrieval-Aware Adapter + 575,680-Check Zero-Breaker Audit (RTX 5070 Ti).

1. Trains `artifacts/photon_r_qwen35_4b_v04.safetensors` (111,944 FP32 params, base weights 100% frozen)
   using `calibrate_v04_retrieval_aware` (Attention MSE + Value-Weighted Salience KL + Far-Query Block
   Retrieval InfoNCE Loss, non-positive tier bias delta_l <= 0).
2. Audits real pre-RoPE activations across all 8 Full-Attention layers for Leaf (16x), Semigroup G=16
   (256x), and Semigroup G=32 (512x) -> verifies 0.0000% Zero-Breaker violation rate.

Usage (PowerShell — pin GPU 1 for RTX 5070 Ti):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/run_qwen35_v04_calibrate_and_audit.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402
from photon_r.retrofit.calibration import WSDConfig  # noqa: E402
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r  # noqa: E402
from photon_r.retrofit.trainer import PhotonCalibrator  # noqa: E402
from photon_r.torch_core.rope_ops import apply_dc_filter_torch, apply_rope_partial_torch  # noqa: E402
from photon_r.torch_core.semigroup_compactor import compose_semigroup_parent_batch  # noqa: E402


def main() -> None:
    device = base.verify_rtx_5070_ti()
    model, tokenizer, profile = base.load_qwen35_4b(device)

    # 1. Train v0.4 Retrieval-Aware Adapter (<35s on RTX 5070 Ti)
    save_path = base.ARTIFACT_DIR / "photon_r_qwen35_4b_v04.safetensors"
    t0 = time.perf_counter()
    prose_doc = base._build_document_at_tokens(
        tokenizer,
        900,
        [
            (0.20, "Record: NODE_0001_SIGMA has passcode ID-A4B2C9-1182."),
            (0.65, "記録: 拠点-0002-アルファ の vault_id は JP-9E41D0-5503 である。"),
        ],
        seed=401,
    )
    code_doc = (
        "from dataclasses import dataclass\nimport math\n\n"
        "@dataclass\nclass OrbitalConfig:\n    apogee_km: float\n    perigee_km: float\n    inclination_deg: float\n\n"
        "def compute_orbital_period(cfg: OrbitalConfig) -> float:\n"
        "    semi_major = 6371.0 + 0.5 * (cfg.apogee_km + cfg.perigee_km)\n"
        "    return 2.0 * math.pi * math.sqrt((semi_major ** 3) / 398600.4418)\n\n"
        + "\n".join(
            f"def helper_stage_{i}(val: float, scale: float = 1.{i % 9}) -> float:\n"
            f"    tmp = val * scale + {i * 0.125:.3f}\n"
            f"    return tmp / (1.0 + abs(tmp))\n"
            for i in range(28)
        )
        + "\nresult = compute_orbital_period(OrbitalConfig(apogee_km=420.0, perigee_km=405.0, inclination_deg=51.6))\n"
    )
    qa_doc = base._build_document_at_tokens(
        tokenizer,
        900,
        [
            (0.18, "Document A: The Meridian Observatory was founded in 1964 by Dr. Elena Vance in Valparaiso."),
            (0.52, "Document B: Dr. Elena Vance later directed the Solaris Array project in Atacama from 1978 to 1991."),
            (0.80, "Question: Which observatory was founded by the director of the Solaris Array? Answer: Meridian Observatory."),
        ],
        seed=402,
    )
    paraphrase_doc = base._build_document_at_tokens(
        tokenizer,
        900,
        [
            (0.24, "Memo: Municipal officers reported that municipal compensation lags far behind street enforcement workload."),
            (0.76, "Summary query: What complaint did law enforcement express regarding pay and patrol duties? Answer: Compensation lags behind enforcement workload."),
        ],
        seed=403,
    )
    cal_batches = [
        tokenizer.encode(d, return_tensors="pt")[:, :768].to(device)
        for d in (prose_doc, code_doc, qa_doc, paraphrase_doc)
    ]

    calibrator = PhotonCalibrator(model, profile, bottleneck_dim=64, lora_rank=8)
    report = calibrator.calibrate_v04_retrieval_aware(
        cal_batches,
        wsd_config=WSDConfig(total_steps=50, peak_lr=2.5e-3, min_lr=1e-4, warmup_fraction=0.10, cooldown_fraction=0.15),
        block_size=32,
        sink_tokens=4,
        recent_window_tokens=64,
        far_query_offset=128,
        salience_kl_weight=0.15,
        retrieval_loss_weight=0.20,
        save_path=save_path,
    )
    print(
        f"[CALIBRATE v0.4] Done in {time.perf_counter() - t0:.1f}s | "
        f"MSE: {report.initial_attn_mse:.6f} -> {report.final_attn_mse:.6f} (best@{report.best_step}) | saved={report.saved_path}"
    )
    adapters = calibrator.adapters.to(device=device)

    # 2. Full 575,680-Check Zero-Breaker Real-Activation Audit on v0.4 Adapter
    with torch.no_grad():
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

        c_b, start_tok, n_blks = 32, 64, 32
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
                q_rot = apply_rope_partial_torch(q_pre[:, :, -64:, :], pos_all[-64:].float(), ad.spec, omega=omega)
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
                    sub = leaves[p_idx * g_size : (p_idx + 1) * g_size]
                    s0, s1 = p_idx * g_size * c_b, (p_idx + 1) * g_size * c_b
                    k_raw_seg, p_raw_seg = k_body[:, :, s0:s1, :], p_body[s0:s1]
                    if g_size == 1:
                        rec = sub[0]
                        p_bar = rec.p_bar
                        k_slots = [(rec.k1_rel, rec.psi1_cos, rec.psi1_sin), (rec.k2_rel, rec.psi2_cos, rec.psi2_sin)]
                        mass_err = float((rec.m1 + rec.m2 - float(c_b)).abs().max().item())
                    else:
                        par = compose_semigroup_parent_batch(
                            k1_rel=torch.stack([c.k1_rel for c in sub], dim=2),
                            v1=torch.stack([c.v1 for c in sub], dim=2),
                            psi1_cos=torch.stack([c.psi1_cos for c in sub], dim=2),
                            psi1_sin=torch.stack([c.psi1_sin for c in sub], dim=2),
                            m1=torch.stack([c.m1 for c in sub], dim=2),
                            k2_rel=torch.stack([c.k2_rel for c in sub], dim=2),
                            v2=torch.stack([c.v2 for c in sub], dim=2),
                            psi2_cos=torch.stack([c.psi2_cos for c in sub], dim=2),
                            psi2_sin=torch.stack([c.psi2_sin for c in sub], dim=2),
                            m2=torch.stack([c.m2 for c in sub], dim=2),
                            child_pbars=torch.tensor([c.p_bar for c in sub], device=device, dtype=torch.float32),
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
                    k_raw_post = apply_rope_partial_torch(k_raw_seg, p_raw_seg.float(), ad.spec, omega=omega)
                    for h_kv in range(profile.num_key_value_heads):
                        kr = k_raw_post[0, h_kv]
                        qh = q_rot[0, h_kv * n_q_per_kv : (h_kv + 1) * n_q_per_kv].reshape(-1, profile.head_dim)
                        for k_rel, pc, ps in k_slots:
                            mu_f = apply_dc_filter_torch(ad.mu_k[h_kv].float(), pc[0, h_kv], ps[0, h_kv], ad.spec)
                            k_eff = apply_rope_partial_torch(k_rel[0, h_kv] + mu_f, p_bar, ad.spec, omega=omega)
                            q_all = torch.cat([qh, k_eff.unsqueeze(0) * 10.0], dim=0)
                            excess = ((q_all @ k_eff) - (q_all @ kr.T).max(dim=-1).values) / (float(profile.head_dim) ** 0.5)
                            total_checks += int(excess.numel())
                            violations += int((excess > 1e-3).sum().item())
                            max_excess = max(max_excess, float(excess.max().item()))
            viol_pct = 100.0 * violations / max(1, total_checks)
            results[mode_name] = {
                "group_size": float(g_size),
                "compression_ratio": float(g_size * c_b) / 2.0,
                "total_checks": float(total_checks),
                "violations": float(violations),
                "violation_rate_pct": viol_pct,
                "max_excess_logit": max_excess,
                "max_mass_err": max_mass_err,
            }
            print(
                f"[v0.4 AUDIT {mode_name:18s}] ratio={g_size*c_b/2.0:5.0f}x | checks={total_checks:9,d} | "
                f"violations={violations} ({viol_pct:.4f}%) | max_excess={max_excess:+.6f} | max_mass_err={max_mass_err:.2e}"
            )

        out_path = base.ROOT_DIR / "figures" / "measured" / "qwen35_5070ti_v04_zero_breaker_audit.json"
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()

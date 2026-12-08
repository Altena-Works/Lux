"""Render Lux v0.8.0 -> v0.9.0 Audit-Clean & box-xray-Verified Summary (300 DPI Light-Mode PNG).

Matches the EXACT 2x2 layout, palette, typography, and callout card structure of
`lux_v08_vs_v07_gains_5070ti.png`, extending every panel with verified v0.9.0 results
(strictly causal 2-Tier Semigroup, P3 GQA-Folded 32K decode, decoupled optional MTP,
and Opus-audited honest disclaimers).

Outputs:
  - figures/measured/lux_v09_vs_v08_gains_5070ti.png

Usage (CPU only):
    $env:CUDA_VISIBLE_DEVICES="-1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/render_lux_v09_vs_v08_gains.py
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures" / "measured"
OUT_PNG = FIG_DIR / "lux_v09_vs_v08_gains_5070ti.png"


def _load(name: str) -> dict:
    return json.loads((FIG_DIR / name).read_text(encoding="utf-8"))


def render_v09_vs_v08_gains(out_path: Path = OUT_PNG, dpi: int = 300) -> Path:
    mc = _load("qwen35_5070ti_v08_carbon_contract_raw.json")
    suite_c = _load("lux_v08_fair_speed_oom_and_sleep_5070ti.json")
    ho9 = _load("qwen35_5070ti_v09_photon_semigroup_heldout.json")
    diag9 = _load("proto_photon_semigroup_diag_5070ti.json")
    p3 = _load("proto_p3_gqa_decode_5070ti.json")
    p4 = _load("proto_p4_mtp_spec_5070ti.json")
    m9 = _load("proto_photon_semigroup_1m_5070ti.json")
    tr9 = _load("v09_cross_arch_transfer_5070ti.json")

    c3 = mc["one_million_sched_c3_and_speed"]
    acc = suite_c["qwen35_1m_total_kv_accounting"]
    q35_spd = suite_c["qwen35_speed_and_oom"]
    slp_dj = suite_c["qwen35_disjoint_anchor_sleep"]
    m9_map = {r["label"]: r for r in m9["rows"]}
    r9_c16 = m9_map["photon_cum1_c16_tq4_all8L"]
    r9_c32 = m9_map["photon_cum1_c32_tq3v2_all8L"]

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

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.4), dpi=dpi)
    for ax_i in axes.flat:
        ax_i.set_axisbelow(True)
        ax_i.spines["top"].set_visible(False)
        ax_i.spines["right"].set_visible(False)

    fig.suptitle(
        "Lux v0.8.0 → v0.9.0: Audit-Clean & box-xray-Verified Measurements (RTX 5070 Ti 16 GiB, 896 GB/s)",
        fontsize=14.0, fontweight="bold", color="#0f172a", y=0.976,
    )
    fig.text(
        0.5, 0.943,
        "Qwen3.5-4B & Qwen2.5-3B (BF16, 100% Frozen Base) · Strictly Causal Prefill · 32K B=1 K=1 separated from Opt. MTP & Static B=24 · Uniform GiB",
        ha="center", va="center", fontsize=8.9, color="#475569",
    )

    c_gray = "#94a3b8"
    c_v7 = "#4f46e5"
    c_v8 = "#be123c"
    c_v9 = "#0f766e"
    c_gold = "#b45309"

    # =========================================================================
    # Panel A: 1.05M Total Host+GPU KV Accounting (All 8/8L v0.9 vs 4/8L v0.8)
    # =========================================================================
    ax = axes[0, 0]
    a_labels = [
        "Full-KV\nBF16\n(8/8L OOM)",
        "v0.8\nSched C3\n(4/8L drop)",
        "v0.9‡\nC=16 TQ4\n(All 8/8L)",
        "v0.9‡\nC=32 TQ3\n(All 8/8L)",
    ]
    a_vals = [
        float(acc["bf16_full_kv_gib"]),
        float(acc["total_host_plus_gpu_kv_gib"]),
        float(r9_c16["host_plus_gpu_total_8l_gib"]),
        float(r9_c32["host_plus_gpu_total_8l_gib"]),
    ]
    xa = np.arange(len(a_labels))
    bars_a = ax.bar(xa, a_vals, width=0.46, color=[c_gray, c_v8, "#0d9488", c_v9], edgecolor="#1e293b", linewidth=0.9)
    tags_a = [
        "32.13 GiB\n(OOM)",
        f"{a_vals[1]:.2f} GiB\n({acc['total_host_plus_gpu_kv_ratio_x']:.2f}x)",
        f"{a_vals[2]:.2f} GiB\n({r9_c16['total_compression_vs_bf16_x']:.2f}x)",
        f"{a_vals[3]:.2f} GiB\n({r9_c32['total_compression_vs_bf16_x']:.2f}x)",
    ]
    for b, v, tg in zip(bars_a, a_vals, tags_a):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, tg, ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels(a_labels, fontsize=8.4, fontweight="bold")
    ax.set_ylabel("1.05M Host + GPU Total KV (GiB, Lower ↓)", fontsize=9.3, fontweight="bold")
    ax.set_ylim(0, 48.0)
    ax.set_title("A. 1.05M Complete Host+GPU KV Accounting (‡Alloc Only, QA ≤151K)", fontsize=10.4, fontweight="bold", pad=8)

    ram_box = (
        f"Quantized Memory Tiering (All 8/8L Kept vs v0.8 4/8L Shallow Drop):\n"
        f"  v0.9 C=16 TQ4: GPU Leaf {r9_c16['gpu_leaf_summaries_8l_gib']:.2f} + Par {r9_c16['gpu_parent_summaries_8l_gib']:.2f} + CPU TQ4 {r9_c16['cpu_tq_raw_backing_8l_gib']:.2f} = {r9_c16['host_plus_gpu_total_8l_gib']:.2f} GiB\n"
        f"  v0.9 C=32 TQ3: GPU Leaf {r9_c32['gpu_leaf_summaries_8l_gib']:.2f} + Par {r9_c32['gpu_parent_summaries_8l_gib']:.2f} + CPU TQ3 {r9_c32['cpu_tq_raw_backing_8l_gib']:.2f} = {r9_c32['host_plus_gpu_total_8l_gib']:.2f} GiB"
    )
    ax.text(
        0.5, 0.87, ram_box, transform=ax.transAxes, ha="center", va="center", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#f0fdfa", edgecolor=c_v9),
    )

    # =========================================================================
    # Panel B: Apples-to-Apples Decode Regimes (box-xray 96.1 tok/s Ceiling!)
    # =========================================================================
    ax = axes[0, 1]
    r32 = next(r for r in q35_spd["scaling_rows"] if r["tokens"] == 32768)
    nv_sp = q35_spd["non_verbatim_speculative"]
    b24 = next(r for r in c3["batched_1m_serving"] if r["batch_size"] == 24)
    bx_ceil = float(q35_spd["box_xray_reference"]["weights_only_ceiling_tok_s"])
    q35_p3_32 = next(r for r in p3["qwen35_4b"]["rows"] if r["tokens"] == 32768)["modes"]["lux_p3_folded_tight"]
    p4_w = {w["label"]: w for w in p4["workloads"]}

    b_labels = [
        "Full-KV\nCG 32K\n(B=1 K=1)",
        "v0.8 CG\n32K\n(B=1 K=1)",
        "v0.9 P3*\n32K VRAM\n(B=1 K=1)",
        "v0.8 PLD\nNon-Verb\n(17% acc)",
        "v0.9 MTP\nFreeform\n(59% acc)",
        "v0.9 Hyb\nExtract\n(99% acc)",
        "Static B=24\n1.05M Agg\n(21.6/str)",
    ]
    b_vals = [
        float(r32["full_kv_cudagraph_k1"]["tok_s"]),
        float(r32["lux_v08_cudagraph_k1"]["tok_s"]),
        float(q35_p3_32["tok_s"]),
        float(nv_sp["spec_k4_8_tok_s"]),
        float(p4_w["freeform_technical_prose"]["hybrid_pld8_mtp3"]["tok_s"]),
        float(p4_w["verbatim_code_extraction"]["hybrid_pld8_mtp3"]["tok_s"]),
        float(b24["aggregate_tok_s"]),
    ]
    b_cols = [c_v7, c_v8, c_v9, c_gold, "#0d9488", "#0d9488", c_gray]
    xb = np.arange(len(b_labels))
    bars_b = ax.bar(xb, b_vals, width=0.58, color=b_cols, edgecolor="#1e293b", linewidth=0.8)
    ax.axvline(2.5, color="#475569", linestyle=":", linewidth=1.1, zorder=2)
    ax.axhline(bx_ceil, color="#dc2626", linestyle="--", linewidth=1.1, zorder=2, label=f"box-xray B=1 K=1 Ceiling ({bx_ceil:.1f} tok/s = 896/9.3)")
    for i, (b, v) in enumerate(zip(bars_b, b_vals)):
        cx = b.get_x() + b.get_width() / 2
        ax.text(
            cx, v + 5.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", zorder=7,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#ffffff", edgecolor="none", alpha=0.88),
        )
    ax.text(2.0, b_vals[2] * 0.45, f"{q35_p3_32['hbm_eff_pct']:.0f}%\nHBM", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#ffffff", zorder=6)
    ax.set_xticks(xb)
    ax.set_xticklabels(b_labels, fontsize=7.1, fontweight="bold")
    ax.set_ylabel("Decode Throughput (tok/s)", fontsize=9.3, fontweight="bold")
    ax.set_ylim(0, max(b_vals) * 1.24)
    ax.set_title("B. Qwen3.5-4B Decode Regimes (*P3 = 32K VRAM, 0 PCIe · MTP = Optional)", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=7.5)

    # =========================================================================
    # Panel C: Reused 107-Item Suite Quality Recovery (v0.8 -> v0.9 Non-Inf PASS)
    # =========================================================================
    ax = axes[1, 0]
    hg = ho9["summary"]["groups"]
    noom = ho9["summary"]["pooled_matched_non_oom_97"]
    lb1 = ho9["summary"]["primary_lb1_80"]
    q_labels = [
        "Non-OOM\n(n=97)",
        "LBv1\n(n=80)",
        "HotpotQA\n(n=20)",
        "2Wiki\n(n=20)",
        "MultiFld\n(n=20)",
        "LBv2 Std\n(n=17)",
    ]
    v_full = [noom["full_kv_mean"], lb1["full_kv_mean"], hg["LBv1_HotpotQA"]["full_kv_all_mean"], hg["LBv1_2WikiMQA"]["full_kv_all_mean"], hg["LBv1_MultiFieldQA"]["full_kv_all_mean"], hg["LBv2_Std"]["full_kv_all_mean"]]
    v_bm25 = [noom["bm25_rag_mean"], lb1["bm25_rag_mean"], hg["LBv1_HotpotQA"]["bm25_rag_all_mean"], hg["LBv1_2WikiMQA"]["bm25_rag_all_mean"], hg["LBv1_MultiFieldQA"]["bm25_rag_all_mean"], hg["LBv2_Std"]["bm25_rag_all_mean"]]
    v_v8 = [noom["lux_v08_mean"], lb1["lux_v08_mean"], hg["LBv1_HotpotQA"]["lux_v08_all_mean"], hg["LBv1_2WikiMQA"]["lux_v08_all_mean"], hg["LBv1_MultiFieldQA"]["lux_v08_all_mean"], hg["LBv2_Std"]["lux_v08_all_mean"]]
    v_v9 = [noom["lux_v09_mean"], lb1["lux_v09_mean"], hg["LBv1_HotpotQA"]["lux_v09_all_mean"], hg["LBv1_2WikiMQA"]["lux_v09_all_mean"], hg["LBv1_MultiFieldQA"]["lux_v09_all_mean"], hg["LBv2_Std"]["lux_v09_all_mean"]]

    xq = np.arange(len(q_labels))
    w = 0.20
    ax.bar(xq - 1.5 * w, v_full, width=w, label="Original Full-KV", color=c_gray, edgecolor="#334155", linewidth=0.7)
    ax.bar(xq - 0.5 * w, v_bm25, width=w, label="Matched BM25-RAG", color=c_gold, edgecolor="#78350f", linewidth=0.7)
    ax.bar(xq + 0.5 * w, v_v8, width=w, label="Lux v0.8.0", color=c_v8, edgecolor="#1e293b", linewidth=0.7)
    bl9 = ax.bar(xq + 1.5 * w, v_v9, width=w, label="Lux v0.9 (C=16→1)", color=c_v9, edgecolor="#0f172a", linewidth=0.8)
    for idx_i, b_l in enumerate(bl9):
        ax.text(b_l.get_x() + b_l.get_width() / 2, v_v9[idx_i] + 1.2, f"{v_v9[idx_i]:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=c_v9)

    ax.set_xticks(xq)
    ax.set_xticklabels(q_labels, fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Official Score (F1 / fuzz.ratio / Acc %)", fontsize=9.3, fontweight="bold")
    ax.set_ylim(0, 92)
    ax.set_title("C. Reused 107-Q Non-OOM Quality Recovery (Non-Inf PASS, disc 11/97)", fontsize=10.3, fontweight="bold", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=7.0, columnspacing=0.9, handletextpad=0.4)
    ax.text(
        0.5, 0.875,
        "Limits: LBv2 Ultra (n=10) = 40.0 vs BM25 50.0 (p=1.0, 0 OOM) · RULER_VT 32K = 25.0 vs Full 50.0",
        transform=ax.transAxes, ha="center", va="top", fontsize=6.9, color="#9f1239",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fff1f2", edgecolor="#fda4af", lw=0.8),
    )

    # =========================================================================
    # Panel D: Disjoint-Anchor 3-Cycle Sleep Audit + v0.9 Causal KL & Qwen2.5-3B
    # =========================================================================
    ax = axes[1, 1]
    cyc_rows = slp_dj["cycles"]
    cx = [int(c["cycle"]) for c in cyc_rows]
    c_code = [float(c["code_heldout_kl"]) for c in cyc_rows]
    c_atrain = [float(c["anchor_train_kl"]) for c in cyc_rows]
    c_aheld = [float(c["anchor_heldout_kl"]) for c in cyc_rows]

    ax.plot(cx, c_code, marker="o", linewidth=2.2, color=c_v8, label="Sleep Held-Out Code KL (unseen)")
    ax.plot(cx, c_aheld, marker="s", linewidth=2.2, color=c_v9, label="Sleep Disjoint General Anchor KL")
    ax.plot(cx, c_atrain, marker="^", linewidth=1.6, linestyle="--", color=c_v7, label="Sleep Train Anchor KL (in-mix)")
    for xi, vc, vh in zip(cx, c_code, c_aheld):
        ax.annotate(f"{vc:.3f}", (xi, vc), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.8, fontweight="bold", color=c_v8)
        ax.annotate(f"{vh:.3f}", (xi, vh), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7.8, fontweight="bold", color=c_v9)

    ax.set_xticks(cx)
    ax.set_xticklabels([f"Cycle {i}" + ("\n(Base)" if i == 0 else "") for i in cx], fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Top-64 Logit KL Divergence (nats, Lower ↓)", fontsize=9.1, fontweight="bold")
    y_min = min(c_code + c_atrain + c_aheld)
    y_max = max(c_code + c_atrain + c_aheld)
    ax.set_ylim(max(0.0, y_min - 0.14), y_max + 0.25)
    ax.set_title("D. 3-Cycle Sleep Audit + v0.9 Causal KL & Qwen2.5-3B P3 Speed", fontsize=10.3, fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=7.4)

    q25_p3_32 = next(r for r in p3["qwen25_3b"]["rows"] if r["tokens"] == 32768)["modes"]["lux_p3_folded_tight"]
    d_sum = diag9["summary"]
    q25_tr = tr9["qwen25_3b"]
    d_box = (
        f"v0.9 Strictly-Causal Fidelity & Pure Dense Qwen2.5-3B (36L GQA):\n"
        f"  • Qwen3.5 Causal KL: pfKL={d_sum['C_cumulant_c16_tau0']['prefill_kl_mean']:.4f} · decKL={d_sum['C_cumulant_c16_tau0']['decode_kl_mean']:.4f} (2-slot {d_sum['D_dualslot_cum_c16_tau0']['decode_kl_mean']:.4f}) · GDN cos={d_sum['C_cumulant_c16_tau0']['gdn_cos_min']:.4f}\n"
        f"  • Qwen2.5-3B: 32K P3 B=1 {q25_p3_32['tok_s']:.1f} tok/s ({q25_p3_32['hbm_eff_pct']:.1f}% HBM) · n=12 pilot {q25_tr['lux_v09_mean']:.1f} vs Full {q25_tr['full_kv_mean']:.1f} (2.08x)"
    )
    ax.text(
        0.5, 0.04, d_box, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#f0fdfa", edgecolor=c_v9),
    )

    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="#ffffff")
    plt.close(fig)
    print(f"[CHART] Saved audit-clean v0.8->v0.9 summary -> {out_path}")
    return out_path


if __name__ == "__main__":
    render_v09_vs_v08_gains()

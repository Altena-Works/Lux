"""Render Lux v0.9.0 Reused 107-Q Quality + Pure Dense Qwen2.5-3B Figure.

Matches the EXACT 1x3 layout, palette, typography, and annotation boxes of
`lux_v08_quality_and_model2_5070ti.png`, adding Lux v0.9.0 (`C=16->1` 2-Tier Semigroup
and P3 GQA-Folded 101.7 tok/s) side-by-side with v0.8.0, BM25-RAG, and Full-KV!

Outputs:
  - figures/measured/lux_v09_quality_and_model2_5070ti.png

Usage (CPU only):
    $env:CUDA_VISIBLE_DEVICES="-1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/render_lux_v09_quality_and_model2.py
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
OUT_PNG = FIG_DIR / "lux_v09_quality_and_model2_5070ti.png"


def _fmt_len(n: int) -> str:
    if n >= 1_000_000:
        return f"{n/1_000_000:.2f}M"
    return f"{round(n/1024)}K"


def main() -> None:
    ho9 = json.loads((FIG_DIR / "qwen35_5070ti_v09_photon_semigroup_heldout.json").read_text(encoding="utf-8"))
    suite_c = json.loads((FIG_DIR / "lux_v08_fair_speed_oom_and_sleep_5070ti.json").read_text(encoding="utf-8"))
    dense_1m = json.loads((FIG_DIR / "qwen25_3b_5070ti_v08_1m_dense_raw.json").read_text(encoding="utf-8"))
    p3 = json.loads((FIG_DIR / "proto_p3_gqa_decode_5070ti.json").read_text(encoding="utf-8"))
    tr9 = json.loads((FIG_DIR / "v09_cross_arch_transfer_5070ti.json").read_text(encoding="utf-8"))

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

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 6.1), dpi=300)
    for ax_i in axes.flat:
        ax_i.set_axisbelow(True)
        ax_i.spines["top"].set_visible(False)
        ax_i.spines["right"].set_visible(False)

    noom9 = ho9["summary"]["pooled_matched_non_oom_97"]
    lb1_9 = ho9["summary"]["primary_lb1_80"]
    fig.suptitle(
        "Lux v0.9.0 Audit-Clean Evaluation: Reused 107-Q Suite (v0.8 → v0.9) & Pure Dense Qwen2.5-3B (36/36 Full Attn)",
        fontsize=13.4, fontweight="bold", color="#0f172a", y=0.978,
    )
    fig.text(
        0.5, 0.935,
        "RTX 5070 Ti 16 GiB (896 GB/s, BF16, 100% Frozen Base) · Strictly Causal Prefill · Spec OFF · Reused 107-Q after v0.8 Failure Analysis · Units: GiB",
        ha="center", va="center", fontsize=8.6, color="#475569",
    )

    c_full = "#64748b"
    c_bm25 = "#d97706"
    c_v8 = "#be123c"
    c_v9 = "#0f766e"
    c_red = "#dc2626"

    # =========================================================================
    # Panel A: Reused 107-Q Suite (Full-KV vs BM25 vs Lux v0.8 vs Lux v0.9)
    # =========================================================================
    ax = axes[0]
    ho_g = ho9["summary"]["groups"]
    g_keys = ["LBv1_HotpotQA", "LBv1_2WikiMQA", "LBv1_MultiFieldQA", "LBv1_RepoBenchP", "LBv2_Std", "LBv2_Ultra"]
    g_lbls = [
        f"Hotpot\n(n={ho_g['LBv1_HotpotQA']['n']})",
        f"2Wiki\n(n={ho_g['LBv1_2WikiMQA']['n']})",
        f"MultiFld\n(n={ho_g['LBv1_MultiFieldQA']['n']})",
        f"RepoB\n(n={ho_g['LBv1_RepoBenchP']['n']})",
        f"LBv2 Std\n(n={ho_g['LBv2_Std']['n']})",
        f"LBv2 Ult\n(n={ho_g['LBv2_Ultra']['n']})",
    ]
    v_f = [float(ho_g[k]["full_kv_all_mean"]) for k in g_keys]
    v_b = [float(ho_g[k]["bm25_rag_all_mean"]) for k in g_keys]
    v_8 = [float(ho_g[k]["lux_v08_all_mean"]) for k in g_keys]
    v_9 = [float(ho_g[k]["lux_v09_all_mean"]) for k in g_keys]

    x0 = np.arange(len(g_keys))
    w0 = 0.20
    bf = ax.bar(x0 - 1.5 * w0, v_f, width=w0, color=c_full, edgecolor="#334155", linewidth=0.65, label="Original Full-KV")
    ax.bar(x0 - 0.5 * w0, v_b, width=w0, color=c_bm25, edgecolor="#92400e", linewidth=0.65, label="Matched BM25-RAG")
    ax.bar(x0 + 0.5 * w0, v_8, width=w0, color=c_v8, edgecolor="#881337", linewidth=0.65, label="Lux v0.8.0")
    b9 = ax.bar(x0 + 1.5 * w0, v_9, width=w0, color=c_v9, edgecolor="#0f172a", linewidth=0.8, label="Lux v0.9 (C=16→1)")

    for i, (b_i, b9_i) in enumerate(zip(bf, b9)):
        if ho_g[g_keys[i]]["full_kv_ooms"] == ho_g[g_keys[i]]["n"]:
            ax.text(b_i.get_x() + b_i.get_width() / 2, 2.5, "OOM", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=c_red, rotation=90)
        ax.text(b9_i.get_x() + b9_i.get_width() / 2, v_9[i] + 1.2, f"{v_9[i]:.0f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=c_v9)

    ax.set_xticks(x0)
    ax.set_xticklabels(g_lbls, fontsize=7.7, fontweight="bold")
    ax.set_ylabel("Official Score (F1 / fuzz.ratio / Acc %)", fontsize=9.1, fontweight="bold")
    ax.set_ylim(0, 96)
    ax.set_title("A. Reused 107-Q Breakdown (Qwen3.5-4B, Non-Inf PASS)", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="upper right", ncol=2, fontsize=6.6, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", columnspacing=0.8, handletextpad=0.4)
    ax.text(
        0.02, 0.97,
        f"Non-OOM (97): {noom9['full_kv_mean']:.1f} / {noom9['lux_v08_mean']:.1f} → {noom9['lux_v09_mean']:.1f}\n"
        f"LBv1 (80): {lb1_9['full_kv_mean']:.1f} / {lb1_9['lux_v08_mean']:.1f} → {lb1_9['lux_v09_mean']:.1f}\n"
        "disc 11/97 · Non-Inf PASS",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#f0fdfa", edgecolor=c_v9, lw=0.8),
    )

    # =========================================================================
    # Panel B: Qwen2.5-3B-Instruct TRUE Measured OOM Ceiling + v0.9 n=12 Pilot
    # =========================================================================
    ax = axes[1]
    q25_rows = suite_c["qwen25_3b_true_oom_and_speed"]["scaling_rows"]
    s_lbls = [_fmt_len(r["tokens"]) for r in q25_rows] + ["1.05M"]
    x1 = np.arange(len(s_lbls))
    w1, off1 = 0.34, 0.20
    fv = [float(r["full_kv_python"]["peak_vram_gib"]) for r in q25_rows] + [16.0]
    f_oom = [bool(r["full_kv_python"]["oom"]) for r in q25_rows] + [True]
    lv = [float(r["lux_v08_cudagraph_k1"]["peak_vram_gib"]) for r in q25_rows] + [float(dense_1m["peak_vram_prefill_gb"])]
    l_comp = [round(r["tokens"] / max(1.0, float(r["lux_v08_cudagraph_k1"]["resident_slots"])), 0) for r in q25_rows] + [float(dense_1m["kv_compression_ratio"])]

    b1 = ax.bar(x1 - off1, fv, width=w1, color="#cbd5e1", edgecolor="#475569", linewidth=0.8, label="Original Full-KV (36L, measured)")
    b2 = ax.bar(x1 + off1, lv, width=w1, color=c_v9, edgecolor="#115e59", linewidth=0.8, label="Lux Sched C3 (v0.8/v0.9 1M)")
    for bf_i, bl_i, is_o, v_f1, v_l1, cr in zip(b1, b2, f_oom, fv, lv, l_comp):
        if is_o:
            bf_i.set_facecolor("#fecaca")
            bf_i.set_edgecolor("#b91c1c")
            bf_i.set_hatch("///")
            ax.text(bf_i.get_x() + bf_i.get_width() / 2, 16.25, "OOM", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=c_red)
        else:
            ax.text(bf_i.get_x() + bf_i.get_width() / 2, v_f1 + 0.25, f"{v_f1:.1f}G", ha="center", va="bottom", fontsize=7.0, color="#334155")
        ax.text(bl_i.get_x() + bl_i.get_width() / 2, v_l1 + 0.25, f"{v_l1:.1f}G", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=c_v9)
        ax.text(bl_i.get_x() + bl_i.get_width() / 2, v_l1 * 0.50, f"{cr:.0f}x", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#ffffff")

    ax.axhline(16.0, color=c_red, linestyle="--", linewidth=1.1, label="16 GiB Physical HBM")
    ax.set_xticks(x1)
    ax.set_xticklabels(s_lbls, fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Peak GPU VRAM (GiB)", fontsize=9.1, fontweight="bold")
    ax.set_ylim(0, 19.6)
    ax.set_title("B. Pure Dense Qwen2.5-3B VRAM, OOM & v0.9 Pilot", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    q25_tr = tr9["qwen25_3b"]
    ax.text(
        0.02, 0.72,
        f"v0.9 Pilot (n=12, L0-1 BF16):\nFull {q25_tr['full_kv_mean']:.1f} | BM25 {q25_tr['bm25_rag_mean']:.1f} | v0.9 {q25_tr['lux_v09_mean']:.1f}\n(6.15 GiB, {q25_tr['mean_kv_comp_x']:.2f}x KV)",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f0fdfa", edgecolor=c_v9, lw=0.8),
    )

    # =========================================================================
    # Panel C: Fair B=1 K=1 Speed vs box-xray Ceiling (+ v0.9 P3 101.7 tok/s!)
    # =========================================================================
    ax = axes[2]
    q25_ref = suite_c["qwen25_3b_true_oom_and_speed"]["box_xray_reference"]
    r32 = next(r for r in q25_rows if r["tokens"] == 32768)
    r64 = next(r for r in q25_rows if r["tokens"] == 65536)
    r131 = next(r for r in q25_rows if r["tokens"] == 131072)
    q25_p3_32 = next(r for r in p3["qwen25_3b"]["rows"] if r["tokens"] == 32768)["modes"]["lux_p3_folded_tight"]["tok_s"]

    pts = [r32, r64, r131]
    c_lbls = ["32K", "64K", "131K"]
    xc = np.arange(len(c_lbls))
    wc = 0.20
    py_v = [float(r["full_kv_python"]["tok_s"] or 0.0) for r in pts]
    cg_v = [float(r["full_kv_cudagraph_k1"]["tok_s"] or 0.0) for r in pts]
    l8_v = [float(r["lux_v08_cudagraph_k1"]["tok_s"] or 0.0) for r in pts]
    # v0.9 P3 GQA-Folded measured at 32K (same fixed tight arena S_cap=512; only 32K bar plotted as measured!)
    l9_v = [float(q25_p3_32), 0.0, 0.0]

    bp = ax.bar(xc - 1.5 * wc, py_v, width=wc, color="#94a3b8", edgecolor="#475569", linewidth=0.7, label="Full-KV Python (B=1, K=1)")
    bc = ax.bar(xc - 0.5 * wc, cg_v, width=wc, color="#4f46e5", edgecolor="#312e81", linewidth=0.7, label="Full-KV CUDAGraph (B=1, K=1)")
    b8 = ax.bar(xc + 0.5 * wc, l8_v, width=wc, color=c_v8, edgecolor="#881337", linewidth=0.7, label="Lux v0.8 CG (repeat_kv)")
    b9c = ax.bar(xc[0:1] + 1.5 * wc, l9_v[0:1], width=wc, color=c_v9, edgecolor="#0f172a", linewidth=0.85, label="Lux v0.9 P3 (GQA-Folded, 32K)")

    for i, (b_p, b_c, b_8) in enumerate(zip(bp, bc, b8)):
        if py_v[i] > 0:
            ax.text(b_p.get_x() + b_p.get_width() / 2, py_v[i] + 2.0, f"{py_v[i]:.0f}", ha="center", va="bottom", fontsize=7.1, color="#475569")
        else:
            ax.text(b_p.get_x() + b_p.get_width() / 2, 3.0, "OOM", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=c_red)
        if cg_v[i] > 0:
            ax.text(b_c.get_x() + b_c.get_width() / 2, cg_v[i] + 2.0, f"{cg_v[i]:.0f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#3730a3")
        else:
            ax.text(b_c.get_x() + b_c.get_width() / 2, 3.0, "OOM", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=c_red)
        ax.text(b_8.get_x() + b_8.get_width() / 2, l8_v[i] + 2.0, f"{l8_v[i]:.0f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=c_v8)
    ax.text(b9c[0].get_x() + b9c[0].get_width() / 2, l9_v[0] + 2.5, f"{l9_v[0]:.1f}\n(70% BW)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=c_v9, linespacing=1.05)

    ax.axhline(float(q25_ref["weights_only_ceiling_tok_s"]), color=c_red, linestyle=":", linewidth=1.2, label=f"box-xray BW Ceiling ({q25_ref['weights_only_ceiling_tok_s']:.0f} tok/s)")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Single-Stream B=1 K=1 Decode (tok/s)", fontsize=9.1, fontweight="bold")
    ax.set_ylim(0, 175)
    ax.set_title("C. Fair B=1 K=1 Speed vs Ceiling (Qwen2.5-3B, 0 PCIe)", fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=6.8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.905])
    out_path = OUT_PNG
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    print(f"[RENDERED] {out_path}")


if __name__ == "__main__":
    main()

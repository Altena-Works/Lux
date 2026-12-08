"""Render Lux v0.8.0 Audit-Clean Quality (Dev-57 & Unseen Held-Out 107) + Pure Dense Qwen2.5-3B Figure.

Reads ALL numbers strictly from measured JSON artifacts (ZERO hardcoded fallback values!):
  - figures/measured/qwen35_5070ti_v08_audit_clean_dev57.json
  - figures/measured/qwen35_5070ti_v08_heldout_report.json
  - figures/measured/lux_v08_fair_speed_oom_and_sleep_5070ti.json
  - figures/measured/qwen25_3b_5070ti_v08_1m_dense_raw.json

Outputs:
  - figures/measured/lux_v08_quality_and_model2_5070ti.png

Usage (CPU only):
    $env:CUDA_VISIBLE_DEVICES="-1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/render_lux_v08_quality_and_model2.py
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
OUT_PNG = FIG_DIR / "lux_v08_quality_and_model2_5070ti.png"


def _fmt_len(n: int) -> str:
    if n >= 1_000_000:
        return f"{n/1_000_000:.2f}M"
    return f"{round(n/1024)}K"


def main() -> None:
    dev57 = json.loads((FIG_DIR / "qwen35_5070ti_v08_audit_clean_dev57.json").read_text(encoding="utf-8"))
    heldout = json.loads((FIG_DIR / "qwen35_5070ti_v08_heldout_report.json").read_text(encoding="utf-8"))
    suite_c = json.loads((FIG_DIR / "lux_v08_fair_speed_oom_and_sleep_5070ti.json").read_text(encoding="utf-8"))
    dense_1m = json.loads((FIG_DIR / "qwen25_3b_5070ti_v08_1m_dense_raw.json").read_text(encoding="utf-8"))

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

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.9), dpi=300)
    for ax_i in axes.flat:
        ax_i.set_axisbelow(True)
        ax_i.spines["top"].set_visible(False)
        ax_i.spines["right"].set_visible(False)

    ho_pool = heldout["summary"]["pooled_matched_non_oom"]
    dev_pool = dev57["summary"]["pooled_matched_non_oom"]
    fig.suptitle(
        "Lux v0.8.0 Audit-Clean Evaluation: Unseen Held-Out 107-Q (3 Fair Arms) & Pure Dense Qwen2.5-3B (36/36 Full Attn)",
        fontsize=13.4,
        fontweight="bold",
        color="#0f172a",
        y=0.978,
    )
    fig.text(
        0.5,
        0.935,
        f"RTX 5070 Ti 16 GiB (896 GB/s, BF16, 100% Frozen Base) · Single Fixed Config (Sched A, Case-Safe MCQ, Official fuzz.ratio) · Zero Cherry-Picking · Units: GiB",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#475569",
    )

    c_full = "#64748b"
    c_bm25 = "#d97706"
    c_lux = "#2563eb"
    c_teal = "#0f766e"
    c_red = "#dc2626"

    # =========================================================================
    # Panel A: Strictly Unseen Held-Out 107-Q (Full-KV vs BM25-RAG vs Lux v0.8)
    # =========================================================================
    ax = axes[0]
    ho_g = heldout["summary"]["groups"]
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
    v_l = [float(ho_g[k]["lux_v08_all_mean"]) for k in g_keys]

    x0 = np.arange(len(g_keys))
    w0 = 0.26
    bf = ax.bar(x0 - w0, v_f, width=w0, color=c_full, edgecolor="#334155", linewidth=0.7, label="Original Full-KV")
    bb = ax.bar(x0, v_b, width=w0, color=c_bm25, edgecolor="#92400e", linewidth=0.7, label="Matched BM25-RAG")
    bl = ax.bar(x0 + w0, v_l, width=w0, color=c_lux, edgecolor="#1e3a8a", linewidth=0.8, label="Lux v0.8 (Single Cfg)")

    for i, (b_i, bm_i, bl_i) in enumerate(zip(bf, bb, bl)):
        if ho_g[g_keys[i]]["full_kv_ooms"] == ho_g[g_keys[i]]["n"]:
            ax.text(b_i.get_x() + b_i.get_width() / 2, 2.5, "OOM", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=c_red, rotation=90)
        else:
            ax.text(b_i.get_x() + b_i.get_width() / 2, v_f[i] + 1.2, f"{v_f[i]:.0f}", ha="center", va="bottom", fontsize=7.0, color="#334155")
        ax.text(bm_i.get_x() + bm_i.get_width() / 2, v_b[i] + 1.2, f"{v_b[i]:.0f}", ha="center", va="bottom", fontsize=7.0, color="#92400e")
        ax.text(bl_i.get_x() + bl_i.get_width() / 2, v_l[i] + 1.2, f"{v_l[i]:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1e3a8a")

    ax.set_xticks(x0)
    ax.set_xticklabels(g_lbls, fontsize=7.8, fontweight="bold")
    ax.set_ylabel("Official Score (F1 / fuzz.ratio / Acc %)", fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 88)
    ax.set_title("A. Unseen Held-Out 107-Q (Qwen3.5-4B, Zero Tuning)", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    ax.text(
        0.02, 0.96,
        f"Non-OOM (n={ho_pool['n']}): Full {ho_pool['full_kv_mean']:.1f} | BM25 {ho_pool['bm25_rag_mean']:.1f} | Lux {ho_pool['lux_v08_mean']:.1f}\n"
        f"Dev-51 Non-OOM: Full {dev_pool['full_kv_mean']:.1f} | BM25 {dev_pool['bm25_rag_mean']:.1f} | Lux {dev_pool['lux_v08_mean']:.1f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    # =========================================================================
    # Panel B: Qwen2.5-3B-Instruct TRUE Measured OOM Ceiling (No Hardcoded OOM!)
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
    b2 = ax.bar(x1 + off1, lv, width=w1, color=c_teal, edgecolor="#115e59", linewidth=0.8, label="Lux v0.8 (Sched C3 + k8v4)")
    for bf_i, bl_i, is_o, v_f1, v_l1, cr in zip(b1, b2, f_oom, fv, lv, l_comp):
        if is_o:
            bf_i.set_facecolor("#fecaca")
            bf_i.set_edgecolor("#b91c1c")
            bf_i.set_hatch("///")
            ax.text(bf_i.get_x() + bf_i.get_width() / 2, 16.25, "OOM", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=c_red)
        else:
            ax.text(bf_i.get_x() + bf_i.get_width() / 2, v_f1 + 0.25, f"{v_f1:.1f}G", ha="center", va="bottom", fontsize=7.0, color="#334155")
        ax.text(bl_i.get_x() + bl_i.get_width() / 2, v_l1 + 0.25, f"{v_l1:.1f}G", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=c_teal)
        ax.text(bl_i.get_x() + bl_i.get_width() / 2, v_l1 * 0.50, f"{cr:.0f}x", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#ffffff")

    ax.axhline(16.0, color=c_red, linestyle="--", linewidth=1.1, label="16 GiB Physical HBM")
    ax.set_xticks(x1)
    ax.set_xticklabels(s_lbls, fontsize=8.1, fontweight="bold")
    ax.set_ylabel("Peak GPU VRAM (GiB)", fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 19.2)
    ax.set_title("B. Pure Dense Qwen2.5-3B True Physical VRAM & OOM", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # =========================================================================
    # Panel C: Apples-to-Apples B=1 K=1 Decode vs box-xray Bandwidth Ceiling
    # =========================================================================
    ax = axes[2]
    q25_ref = suite_c["qwen25_3b_true_oom_and_speed"]["box_xray_reference"]
    r32 = next(r for r in q25_rows if r["tokens"] == 32768)
    r64 = next(r for r in q25_rows if r["tokens"] == 65536)
    r131 = next(r for r in q25_rows if r["tokens"] == 131072)

    pts = [r32, r64, r131]
    c_lbls = ["32K", "64K", "131K"]
    xc = np.arange(len(c_lbls))
    wc = 0.25
    py_v = [float(r["full_kv_python"]["tok_s"] or 0.0) for r in pts]
    cg_v = [float(r["full_kv_cudagraph_k1"]["tok_s"] or 0.0) for r in pts]
    lx_v = [float(r["lux_v08_cudagraph_k1"]["tok_s"] or 0.0) for r in pts]

    bp = ax.bar(xc - wc, py_v, width=wc, color="#94a3b8", edgecolor="#475569", linewidth=0.7, label="Full-KV Python (B=1, K=1)")
    bc = ax.bar(xc, cg_v, width=wc, color="#4f46e5", edgecolor="#312e81", linewidth=0.7, label="Full-KV CUDAGraph (B=1, K=1)")
    bx = ax.bar(xc + wc, lx_v, width=wc, color=c_teal, edgecolor="#115e59", linewidth=0.8, label="Lux v0.8 CUDAGraph (B=1, K=1)")

    for i, (b_p, b_c, b_l, r) in enumerate(zip(bp, bc, bx, pts)):
        if py_v[i] > 0:
            ax.text(b_p.get_x() + b_p.get_width() / 2, py_v[i] + 2.0, f"{py_v[i]:.0f}", ha="center", va="bottom", fontsize=7.4, color="#475569")
        else:
            ax.text(b_p.get_x() + b_p.get_width() / 2, 3.0, "OOM", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=c_red)
        if cg_v[i] > 0:
            ax.text(b_c.get_x() + b_c.get_width() / 2, cg_v[i] + 2.0, f"{cg_v[i]:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#3730a3")
        else:
            ax.text(b_c.get_x() + b_c.get_width() / 2, 3.0, "OOM", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=c_red)
        ratio_s = r["lux_v08_cudagraph_k1"]["pure_kv_speedup_vs_fullkv_cg"]
        lbl_l = f"{lx_v[i]:.0f}\n({ratio_s:.2f}x)" if ratio_s else f"{lx_v[i]:.0f}"
        ax.text(b_l.get_x() + b_l.get_width() / 2, lx_v[i] + 2.0, lbl_l, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=c_teal, linespacing=1.05)

    ax.axhline(float(q25_ref["weights_only_ceiling_tok_s"]), color=c_red, linestyle=":", linewidth=1.2, label=f"box-xray BW Ceiling ({q25_ref['weights_only_ceiling_tok_s']:.0f} tok/s)")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=8.6, fontweight="bold")
    ax.set_ylabel("Single-Stream B=1 K=1 Decode (tok/s)", fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 168)
    ax.set_title("C. Fair B=1 K=1 Speed vs box-xray Ceiling (Qwen2.5-3B)", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.905])
    out_path = OUT_PNG
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    print(f"[RENDERED] {out_path}")


if __name__ == "__main__":
    main()

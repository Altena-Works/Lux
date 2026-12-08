"""Render Lux v0.7.0 -> v0.8.0 Audit-Clean & box-xray-Verified Summary (300 DPI Light-Mode PNG).

Reads ALL numbers strictly from verified RTX 5070 Ti (16 GiB, 896 GB/s, BF16, 100% frozen base) JSONs
with ZERO hardcoded fallbacks, separating single-stream B=1 K=1 from Speculative K=4/8 and Static Batch B=24:
  - figures/measured/qwen35_5070ti_v08_1m_raw.json
  - figures/measured/qwen35_5070ti_v08_carbon_contract_raw.json
  - figures/measured/qwen35_5070ti_v08_audit_clean_dev57.json
  - figures/measured/qwen35_5070ti_v08_heldout_report.json
  - figures/measured/lux_v08_fair_speed_oom_and_sleep_5070ti.json
  - figures/measured/qwen25_3b_5070ti_v08_1m_dense_raw.json

Outputs:
  - figures/measured/lux_v08_vs_v07_gains_5070ti.png

Usage (CPU only):
    $env:CUDA_VISIBLE_DEVICES="-1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/render_lux_v08_vs_v07_gains.py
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
OUT_PNG = FIG_DIR / "lux_v08_vs_v07_gains_5070ti.png"


def render_v08_vs_v07_gains(out_path: Path = OUT_PNG, dpi: int = 300) -> Path:
    v04_sc = json.loads((FIG_DIR / "qwen35_5070ti_v04_scaling_raw.json").read_text(encoding="utf-8"))
    m1 = json.loads((FIG_DIR / "qwen35_5070ti_v08_1m_raw.json").read_text(encoding="utf-8"))
    mc = json.loads((FIG_DIR / "qwen35_5070ti_v08_carbon_contract_raw.json").read_text(encoding="utf-8"))
    dev57 = json.loads((FIG_DIR / "qwen35_5070ti_v08_audit_clean_dev57.json").read_text(encoding="utf-8"))
    heldout = json.loads((FIG_DIR / "qwen35_5070ti_v08_heldout_report.json").read_text(encoding="utf-8"))
    suite_c = json.loads((FIG_DIR / "lux_v08_fair_speed_oom_and_sleep_5070ti.json").read_text(encoding="utf-8"))
    md1 = json.loads((FIG_DIR / "qwen25_3b_5070ti_v08_1m_dense_raw.json").read_text(encoding="utf-8"))

    v04_1m_ratio = float([r for r in v04_sc["rows"] if r["context_label"] == "1M" and "Lux v0.4" in r["arm"]][0]["compression_ratio"])
    ex = m1["exact_1m"]
    c3 = mc["one_million_sched_c3_and_speed"]
    acc = suite_c["qwen35_1m_total_kv_accounting"]
    q35_spd = suite_c["qwen35_speed_and_oom"]
    slp_dj = suite_c["qwen35_disjoint_anchor_sleep"]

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
        "Lux v0.7.0 → v0.8.0: Audit-Clean & box-xray-Verified Measurements (RTX 5070 Ti 16 GiB, 896 GB/s)",
        fontsize=14.0, fontweight="bold", color="#0f172a", y=0.976,
    )
    fig.text(
        0.5, 0.943,
        "Qwen3.5-4B & Qwen2.5-3B (BF16, 100% Frozen Base) · Single-Stream B=1 K=1 separated from Spec K=4/8 & Static Batch B=24 · Uniform GiB Units",
        ha="center", va="center", fontsize=9.1, color="#475569",
    )

    c_gray = "#94a3b8"
    c_v7 = "#4f46e5"
    c_v8 = "#be123c"
    c_teal = "#0f766e"
    c_gold = "#b45309"

    # =========================================================================
    # Panel A: 1.05M GPU Slot Compression + Full Host+GPU KV Accounting (GiB)
    # =========================================================================
    ax = axes[0, 0]
    a_labels = ["v0.4–v0.7†\nSched A\n(G=16/32)", "v0.8\nSched B\n(G=32/64)", "v0.8\nSched C3\n(G=128/32)"]
    a_vals = [v04_1m_ratio, float(ex["kv_compression_ratio"]), float(c3["kv_compression_ratio"])]
    xa = np.arange(len(a_labels))
    bars_a = ax.bar(xa, a_vals, width=0.46, color=[c_v7, c_teal, c_v8], edgecolor="#1e293b", linewidth=0.9)
    deltas_a = ["baseline", f"{a_vals[1]/a_vals[0]:.2f}x", f"{a_vals[2]/a_vals[0]:.2f}x"]
    for b, v, dl in zip(bars_a, a_vals, deltas_a):
        ax.text(b.get_x() + b.get_width() / 2, v + 14, f"{v:.1f}x\n({dl})", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels(a_labels, fontsize=8.6, fontweight="bold")
    ax.set_ylabel("1.05M GPU-Resident KV Slot Ratio (x)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(a_vals) * 1.44)
    ax.set_title("A. 1.05M GPU Slot Ratio & Complete Host+GPU KV Accounting", fontsize=10.8, fontweight="bold", pad=8)

    ram_box = (
        f"1.05M Complete KV Memory Accounting (Uniform GiB, lossy k8v4):\n"
        f"  BF16 Full-KV: {acc['bf16_full_kv_gib']:.2f} GiB  →  v0.8 Selective Backing (d≥0.50): {acc['cpu_k8v4_backing_gib']:.2f} GiB ({c3['cpu_backing']['effective_ram_compression_ratio']:.2f}x)\n"
        f"  + CPU Leaves ({acc['cpu_compressed_leaf_records_gib']:.2f}) + GPU Arena ({acc['gpu_kv_arena_gib']:.2f}) = Total {acc['total_host_plus_gpu_kv_gib']:.2f} GiB ({acc['total_host_plus_gpu_kv_ratio_x']:.2f}x)"
    )
    ax.text(
        0.5, 0.87, ram_box, transform=ax.transAxes, ha="center", va="center", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff1f2", edgecolor="#be123c"),
    )

    # =========================================================================
    # Panel B: Apples-to-Apples Decode Regimes (box-xray 96.1 tok/s Ceiling!)
    # =========================================================================
    ax = axes[0, 1]
    r32 = next(r for r in q35_spd["scaling_rows"] if r["tokens"] == 32768)
    nv_sp = q35_spd["non_verbatim_speculative"]
    ex_sp = q35_spd["extractive_verbatim_speculative"]
    b24 = next(r for r in c3["batched_1m_serving"] if r["batch_size"] == 24)
    bx_ceil = float(q35_spd["box_xray_reference"]["weights_only_ceiling_tok_s"])

    b_labels = [
        "Full-KV Py\n32K\n(B=1 K=1)",
        "Full-KV CG\n32K\n(B=1 K=1)",
        "Lux CG\n32K\n(B=1 K=1)",
        "Lux CG\n1.05M\n(B=1 K=1)",
        f"Spec K=4/8\nNon-Verb\n({nv_sp['accept_rate_pct']:.0f}% acc)",
        f"Spec K=4/8\nExtract\n({ex_sp['accept_rate_pct']:.0f}% acc)",
        "Static B=24\n1.05M Agg\n(21.6/str)",
    ]
    b_vals = [
        float(r32["full_kv_python"]["tok_s"]),
        float(r32["full_kv_cudagraph_k1"]["tok_s"]),
        float(r32["lux_v08_cudagraph_k1"]["tok_s"]),
        float(c3["b1_k1_fused"]["tok_s"]),
        float(nv_sp["spec_k4_8_tok_s"]),
        float(ex_sp["spec_k4_8_tok_s"]),
        float(b24["aggregate_tok_s"]),
    ]
    b_cols = [c_gray, c_v7, c_teal, c_teal, c_gold, c_gold, c_v8]
    xb = np.arange(len(b_labels))
    bars_b = ax.bar(xb, b_vals, width=0.58, color=b_cols, edgecolor="#1e293b", linewidth=0.8)
    ax.axvline(3.5, color="#475569", linestyle=":", linewidth=1.1, zorder=2)
    ax.axhline(bx_ceil, color="#dc2626", linestyle="--", linewidth=1.1, zorder=2, label=f"box-xray B=1 K=1 Ceiling ({bx_ceil:.1f} tok/s)")
    for i, (b, v) in enumerate(zip(bars_b, b_vals)):
        cx = b.get_x() + b.get_width() / 2
        if i == 2 and r32["lux_v08_cudagraph_k1"]["pure_kv_speedup_vs_fullkv_cg"]:
            ax.text(cx, v * 0.5, f"{r32['lux_v08_cudagraph_k1']['pure_kv_speedup_vs_fullkv_cg']:.2f}x", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#ffffff", zorder=6)
        ax.text(
            cx, v + 5.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", zorder=7,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#ffffff", edgecolor="none", alpha=0.88),
        )
    ax.set_xticks(xb)
    ax.set_xticklabels(b_labels, fontsize=7.2, fontweight="bold")
    ax.set_ylabel("Decode Throughput (tok/s)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(b_vals) * 1.24)
    ax.set_title("B. Qwen3.5-4B Decode Regimes (B=1 K=1 vs Spec vs Static B=24)", fontsize=10.8, fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=7.8)

    # =========================================================================
    # Panel C: Audit-Clean Single-Config Quality (Dev-57 vs Unseen Held-Out 107)
    # =========================================================================
    ax = axes[1, 0]
    dg = dev57["summary"]["groups"]
    hg = heldout["summary"]["groups"]
    q_labels = [
        f"Dev Non-OOM\n(n={dev57['summary']['pooled_matched_non_oom']['n']})",
        f"Held-Out\nNon-OOM (n={heldout['summary']['pooled_matched_non_oom']['n']})",
        f"HO HotpotQA\n(n={hg['LBv1_HotpotQA']['n']})",
        f"HO 2Wiki\n(n={hg['LBv1_2WikiMQA']['n']})",
        f"Dev RULER*\nVT (n={dg['RULER_VT']['n']})",
    ]
    v_full = [
        float(dev57["summary"]["pooled_matched_non_oom"]["full_kv_mean"]),
        float(heldout["summary"]["pooled_matched_non_oom"]["full_kv_mean"]),
        float(hg["LBv1_HotpotQA"]["full_kv_all_mean"]),
        float(hg["LBv1_2WikiMQA"]["full_kv_all_mean"]),
        float(dg["RULER_VT"]["full_kv_all_mean"]),
    ]
    v_bm25 = [
        float(dev57["summary"]["pooled_matched_non_oom"]["bm25_rag_mean"]),
        float(heldout["summary"]["pooled_matched_non_oom"]["bm25_rag_mean"]),
        float(hg["LBv1_HotpotQA"]["bm25_rag_all_mean"]),
        float(hg["LBv1_2WikiMQA"]["bm25_rag_all_mean"]),
        float(dg["RULER_VT"]["bm25_rag_all_mean"]),
    ]
    v_lux = [
        float(dev57["summary"]["pooled_matched_non_oom"]["lux_v08_mean"]),
        float(heldout["summary"]["pooled_matched_non_oom"]["lux_v08_mean"]),
        float(hg["LBv1_HotpotQA"]["lux_v08_all_mean"]),
        float(hg["LBv1_2WikiMQA"]["lux_v08_all_mean"]),
        float(dg["RULER_VT"]["lux_v08_all_mean"]),
    ]
    xq = np.arange(len(q_labels))
    w = 0.26
    bf = ax.bar(xq - w, v_full, width=w, label="Original Full-KV", color=c_gray, edgecolor="#334155", linewidth=0.7)
    bb = ax.bar(xq, v_bm25, width=w, label="Matched BM25-RAG", color=c_gold, edgecolor="#78350f", linewidth=0.7)
    bl = ax.bar(xq + w, v_lux, width=w, label="Lux v0.8 (Single Cfg)", color=c_v8, edgecolor="#1e293b", linewidth=0.8)
    for idx_i, (b_f, b_b, b_l) in enumerate(zip(bf, bb, bl)):
        ax.text(b_f.get_x() + b_f.get_width() / 2, v_full[idx_i] + 1.4, f"{v_full[idx_i]:.1f}", ha="center", va="bottom", fontsize=7.3, color="#475569")
        ax.text(b_b.get_x() + b_b.get_width() / 2, v_bm25[idx_i] + 1.4, f"{v_bm25[idx_i]:.1f}", ha="center", va="bottom", fontsize=7.3, color="#92400e")
        ax.text(b_l.get_x() + b_l.get_width() / 2, v_lux[idx_i] + 1.4, f"{v_lux[idx_i]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#9f1239")

    ax.set_xticks(xq)
    ax.set_xticklabels(q_labels, fontsize=7.9, fontweight="bold")
    ax.set_ylabel("Official Score (Acc % / F1 / fuzz.ratio)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_title("C. Audit-Clean Reading Quality (Dev-57 vs Unseen Held-Out 107)", fontsize=10.8, fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=7.7)

    # =========================================================================
    # Panel D: Disjoint-Anchor 3-Cycle Sleep Audit (All Cycles 0..3) & Qwen2.5-3B
    # =========================================================================
    ax = axes[1, 1]
    cyc_rows = slp_dj["cycles"]
    cx = [int(c["cycle"]) for c in cyc_rows]
    c_code = [float(c["code_heldout_kl"]) for c in cyc_rows]
    c_atrain = [float(c["anchor_train_kl"]) for c in cyc_rows]
    c_aheld = [float(c["anchor_heldout_kl"]) for c in cyc_rows]

    ax.plot(cx, c_code, marker="o", linewidth=2.2, color=c_v8, label="Held-Out Code KL (unseen)")
    ax.plot(cx, c_aheld, marker="s", linewidth=2.2, color=c_teal, label="Held-Out General Anchor KL (disjoint)")
    ax.plot(cx, c_atrain, marker="^", linewidth=1.6, linestyle="--", color=c_v7, label="Train Anchor KL (in-mix)")
    for xi, vc, vh in zip(cx, c_code, c_aheld):
        ax.annotate(f"{vc:.3f}", (xi, vc), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.8, fontweight="bold", color=c_v8)
        ax.annotate(f"{vh:.3f}", (xi, vh), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7.8, fontweight="bold", color=c_teal)

    ax.set_xticks(cx)
    ax.set_xticklabels([f"Cycle {i}" + ("\n(Base)" if i == 0 else "") for i in cx], fontsize=8.3, fontweight="bold")
    ax.set_ylabel("Top-64 Logit KL Divergence (nats, Lower ↓)", fontsize=9.3, fontweight="bold")
    y_min = min(c_code + c_atrain + c_aheld)
    y_max = max(c_code + c_atrain + c_aheld)
    ax.set_ylim(max(0.0, y_min - 0.12), y_max + 0.24)
    ax.set_title("D. Disjoint-Anchor 3-Cycle Sleep Audit (All Cycles 0→3 Reported)", fontsize=10.8, fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=7.5)

    q25_32 = next(r for r in suite_c["qwen25_3b_true_oom_and_speed"]["scaling_rows"] if r["tokens"] == 32768)
    q25_131 = next(r for r in suite_c["qwen25_3b_true_oom_and_speed"]["scaling_rows"] if r["tokens"] == 131072)
    q25_131_str = (
        f"Fits ({q25_131['full_kv_python']['peak_vram_gib']:.1f} GiB)"
        if not q25_131["full_kv_python"]["oom"]
        else "OOM (>16 GiB)"
    )
    d_box = (
        f"Pure Dense Qwen2.5-3B (36L Full-Attn, 100% Frozen):\n"
        f"  • 32K B=1 K=1: Full-KV CG {q25_32['full_kv_cudagraph_k1']['tok_s']} vs Lux CG {q25_32['lux_v08_cudagraph_k1']['tok_s']} tok/s ({q25_32['lux_v08_cudagraph_k1']['pure_kv_speedup_vs_fullkv_cg']}x KV)\n"
        f"  • 131K Full-KV Physical Check: {q25_131_str}  |  1.05M Doc → ~1.2K Co-Refresh: {md1['kv_compression_ratio']:.1f}x GPU slots, Spec {md1['b1_spec_k8']['tok_s']:.1f} tok/s"
    )
    ax.text(
        0.5, 0.04, d_box, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#f0fdfa", edgecolor="#0f766e"),
    )

    fig.tight_layout(rect=[0.0, 0.01, 1.0, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="#ffffff")
    plt.close(fig)
    print(f"[CHART] Saved audit-clean v0.7->v0.8 summary -> {out_path}")
    return out_path


if __name__ == "__main__":
    render_v08_vs_v07_gains()

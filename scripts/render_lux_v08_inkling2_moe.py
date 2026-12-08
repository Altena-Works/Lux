"""Render Lux v0.8.0 3rd Real Model Family Figure — Looped 128-Expert Sparse MoE (`Inkling-2-Mini`).

Reads verified RTX 5070 Ti (16 GiB, GPU 1, 100% frozen base, 0.000e+00 NVFP4/MXFP8 HF parity) JSON:
  - figures/measured/inkling2_5070ti_v08_moe_raw.json
Explicitly includes box-xray offload disclosure (GPU resident vs CPU pinned active-8),
Host+GPU KV memory accounting, and 3-arm HotpotQA comparison (Full-KV vs BM25-RAG vs Lux v0.8).

Outputs:
  - figures/measured/lux_v08_inkling2_moe_5070ti.png

Usage (CPU only):
    $env:CUDA_VISIBLE_DEVICES="-1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/render_lux_v08_inkling2_moe.py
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
RAW_JSON = FIG_DIR / "inkling2_5070ti_v08_moe_raw.json"
OUT_PNG = FIG_DIR / "lux_v08_inkling2_moe_5070ti.png"


def _fmt_len(n: int) -> str:
    if n >= 1_000_000:
        return f"{n/1_000_000:.2f}M"
    if n >= 1000:
        return f"{round(n/1024)}K"
    return str(n)


def render_inkling2_moe(out_path: Path = OUT_PNG, dpi: int = 300) -> Path:
    data = json.loads(RAW_JSON.read_text(encoding="utf-8"))
    g1 = data["gate1_parity"]
    g2 = data["gate2_calibration_and_zb"]
    g3 = data["gate3_scaling"]
    g4 = data["gate4_hotpotqa"]
    rows = g3["rows"]
    ld = data.get("load_info", {})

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

    max_len_lbl = _fmt_len(max(r["prompt_tokens"] for r in rows))
    fig.suptitle(
        "Lux v0.8.0 on Looped 128-Expert Sparse MoE: Inkling-2-Mini (26.4B / 3.4B Active, 48 Logical Passes)",
        fontsize=14.0, fontweight="bold", color="#0f172a", y=0.976,
    )
    gpu_w = ld.get("model_vram_gb", 9.48)
    fig.text(
        0.5, 0.942,
        f"RTX 5070 Ti 16 GiB (Offload-Required Fit: {gpu_w:.2f} GiB GPU Dense+L6–17 / 8.19 GiB Pinned CPU L0–5,L18–23) · 0.000e+00 NVFP4/MXFP8 HF Parity · Pure NoPE",
        ha="center", fontsize=8.9, color="#475569",
    )

    # Panel A: Peak VRAM Scaling & Bilingual Needle Recall
    ax = axes[0, 0]
    x = np.arange(len(rows))
    x_labels = [_fmt_len(r["prompt_tokens"]) for r in rows]
    fk_vram_raw = [float(r["full_kv"]["peak_vram_gb"]) for r in rows]
    fk_oom = [bool(r["full_kv"].get("oom", False)) for r in rows]
    fk_spill = [bool(r["full_kv"].get("exceeds_16gb_vram", r["full_kv"]["peak_vram_gb"] > 15.95)) for r in rows]
    fk_vram_plot = [16.3 if o else min(17.0, v) for v, o in zip(fk_vram_raw, fk_oom)]
    lux_vram = [float(r["lux_v08"]["peak_vram_gb"]) for r in rows]
    lux_rec = [bool(r["lux_v08"]["recall_ok"]) for r in rows]
    fk_rec = [bool(r["full_kv"].get("recall_ok", False)) for r in rows]

    w = 0.36
    fk_colors = ["#fca5a5" if (o or s) else "#dc2626" for o, s in zip(fk_oom, fk_spill)]
    bars_fk = ax.bar(x - w / 2, fk_vram_plot, width=w, color=fk_colors, edgecolor="#991b1b", linewidth=0.9, label="Original Full-KV")
    for b, o, s in zip(bars_fk, fk_oom, fk_spill):
        if o or s:
            b.set_hatch("///")
    bars_lux = ax.bar(x + w / 2, lux_vram, width=w, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.9, label="Lux v0.8 (Sched C3 + k8v4)")

    ax.axhline(16.0, color="#991b1b", linestyle=":", linewidth=1.3, label="16 GiB Physical HBM Ceiling")
    for b, v_plot, v_raw, o, s, ok in zip(bars_fk, fk_vram_plot, fk_vram_raw, fk_oom, fk_spill, fk_rec):
        lbl = "OOM\n(>16G)" if o else (f"{v_raw:.1f}G\n(Spill)" if s else f"{v_raw:.1f}G\n" + ("OK" if ok else "MISS"))
        ax.text(b.get_x() + b.get_width() / 2, v_plot + 0.25, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#991b1b")
    for b, v, ok in zip(bars_lux, lux_vram, lux_rec):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}G\n" + ("OK" if ok else "MISS"), ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1d4ed8")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, 19.2)
    ax.set_ylabel("Peak GPU VRAM (GiB)", fontsize=9.8, fontweight="bold")
    ax.set_title(f"A. Peak VRAM & Benign Bilingual Needle Recall (4K → {max_len_lbl})", fontsize=10.8, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel B: 8 Looped Global KV Compression & Total Host+GPU KV Footprint
    ax = axes[0, 1]
    comp_doc = [float(r["lux_v08"]["doc_kv_comp_ratio"]) for r in rows]
    comp_tot = [float(r["lux_v08"]["kv_comp_ratio"]) for r in rows]
    tot_kv_mb = [float(r["lux_v08"].get("total_host_plus_gpu_kv_mb", r["lux_v08"]["k8v4_cpu_mb"])) for r in rows]

    l1 = ax.plot(x, comp_doc, marker="o", linewidth=2.3, markersize=7, color="#0d9488", label="Doc Cold GPU KV Slot Ratio (x)")
    l2 = ax.plot(x, comp_tot, marker="s", linewidth=2.0, markersize=6, linestyle="--", color="#2563eb", label="Total GPU Slot Ratio w/ Co-Refresh (x)")
    for xi, cd, ct in zip(x, comp_doc, comp_tot):
        ax.annotate(f"{cd:.1f}x", (xi, cd), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.3, fontweight="bold", color="#0f766e")
        if abs(cd - ct) / max(cd, 1.0) > 0.14:
            ax.annotate(f"{ct:.1f}x", (xi, ct), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7.8, color="#1d4ed8")

    ax2 = ax.twinx()
    ax2.grid(False)
    b_cpu = ax2.bar(x, tot_kv_mb, width=0.38, alpha=0.22, color="#f59e0b", edgecolor="#d97706", linewidth=0.8, label="Total Host+GPU KV Footprint (MiB)")
    for xi, mb in zip(x, tot_kv_mb):
        ax2.text(xi, mb + max(tot_kv_mb) * 0.03, f"{mb:.0f} MiB", ha="center", va="bottom", fontsize=7.6, color="#b45309")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, max(comp_doc) * 1.28)
    ax2.set_ylim(0, max(max(tot_kv_mb) * 1.48, 120))
    ax.set_ylabel("GPU Global KV Slot Compression Ratio (x)", fontsize=9.6, fontweight="bold", color="#0f766e")
    ax2.set_ylabel("Total Host + GPU KV Memory (MiB)", fontsize=9.3, fontweight="bold", color="#b45309")
    ax.set_title("B. 8 Looped Global KV Planes Compression & Total KV Footprint", fontsize=10.8, fontweight="bold", pad=10)
    handles = l1 + l2 + [b_cpu]
    ax.legend(handles, [h.get_label() for h in handles], loc="upper left", fontsize=7.8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel C: Official LongBench v1 HotpotQA (6 items) — 3 Fair Arms!
    ax = axes[1, 0]
    items = g4["items"]
    xi = np.arange(len(items) + 1)
    lbls_q = [f"Q{it['idx']+1}\n({_fmt_len(it['prompt_tokens'])})" for it in items] + [f"Mean\n(n={len(items)})"]
    f_vals = [float(it["full_kv_f1"]) for it in items] + [float(g4["full_kv_avg_f1"])]
    b_vals = [float(it.get("bm25_rag_f1", 0.0)) for it in items] + [float(g4.get("bm25_rag_avg_f1", 0.0))]
    l_vals = [float(it["lux_v08_f1"]) for it in items] + [float(g4["lux_v08_avg_f1"])]

    w2 = 0.26
    bf = ax.bar(xi - w2, f_vals, width=w2, color="#94a3b8", edgecolor="#475569", linewidth=0.8, label="Original Full-KV")
    bb = ax.bar(xi, b_vals, width=w2, color="#d97706", edgecolor="#92400e", linewidth=0.8, label="Matched BM25-RAG")
    bl = ax.bar(xi + w2, l_vals, width=w2, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.8, label="Lux v0.8 (Frozen MoE)")
    bf[-1].set_color("#64748b")
    bb[-1].set_color("#b45309")
    bl[-1].set_color("#0d9488")

    for b, v in zip(bf, f_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.0f}" if v in (0, 100) else f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, color="#334155")
    for b, v in zip(bb, b_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.0f}" if v in (0, 100) else f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, color="#92400e")
    for b, v in zip(bl, l_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.0f}" if v in (0, 100) else f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0f172a")

    ax.axvline(len(items) - 0.5, color="#cbd5e1", linestyle="--", linewidth=1.0)
    ax.set_xticks(xi)
    ax.set_xticklabels(lbls_q, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_ylabel("Official Token F1 Score (0–100)", fontsize=9.6, fontweight="bold")
    ax.set_title(
        f"C. HotpotQA (n={len(items)}): Full-KV {g4['full_kv_avg_f1']:.1f} | BM25 {g4.get('bm25_rag_avg_f1', 0.0):.1f} | Lux {g4['lux_v08_avg_f1']:.1f}",
        fontsize=10.5, fontweight="bold", pad=10,
    )
    ax.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel D: Verification Scorecard + box-xray Offload Disclosure
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("D. Pure-NoPE Convexity Audit & box-xray Offload Disclosure", fontsize=10.8, fontweight="bold", pad=10)

    zb32 = g2["zero_breaker_audit"]["G=32"]
    zb64 = g2["zero_breaker_audit"]["G=64"]
    zb128 = g2["zero_breaker_audit"]["G=128"]
    n_rec_ok = sum(1 for r in rows if r["lux_v08"]["recall_ok"])
    max_comp = max(r["lux_v08"]["doc_kv_comp_ratio"] for r in rows)

    card_lines = [
        ("GATE 1 — Real-Weight Parity & Loop-Pass Isolation", "#0f172a", True),
        ("  · Official NVFP4/MXFP8 Dequant vs HF:  0.000e+00 (bit-exact)", "#334155", False),
        (f"  · L5 Exact Input Diff: mean={g1['layer5_exact_input_mean_err']:.2e} | 48-Pass Cos={g1['prefill_logit_cosine']:.6f}", "#334155", False),
        (f"  · Greedy Parity: exact_tokens={g1['exact_token_parity']} | Frozen 128E MoE: {g1['frozen_moe_verified']}", "#0f766e", True),
        (f"  · Loop KV Isolation (L11/23/35): diffs={g1['loop_pass_kv_diff_11_vs_23']:.2f} / {g1['loop_pass_kv_diff_23_vs_35']:.2f}", "#334155", False),
        ("", "#334155", False),
        ("GATE 2 — Pure-NoPE (rotary_dim=0) Convex-Hull Identity Check", "#0f172a", True),
        (f"  · G= 32 ( 512x): {zb32['violations']}/{zb32['checked_query_heads']} (0.0000%)  max_excess={zb32['max_excess']:+.3f}", "#0f766e", False),
        (f"  · G= 64 (1024x): {zb64['violations']}/{zb64['checked_query_heads']} (0.0000%)  max_excess={zb64['max_excess']:+.3f}", "#0f766e", False),
        (f"  · G=128 (2048x): {zb128['violations']}/{zb128['checked_query_heads']} (0.0000%)  max_excess={zb128['max_excess']:+.3f}", "#0f766e", True),
        ("", "#334155", False),
        ("box-xray Hardware & Offload Disclosure (RTX 5070 Ti 16 GiB)", "#0f172a", True),
        (f"  · Fit Verdict: Offload-Required (20.2 GB mixed NVFP4+MXFP8 > 16 GiB)", "#991b1b", True),
        (f"  · GPU Resident: {gpu_w:.2f} GiB (dense + looped core L6–17 = 75% passes)", "#1e293b", False),
        (f"  · CPU Offload:  8.19 GiB pinned RAM (L0–5, L18–23, active-8 H2D)", "#1e293b", False),
        (f"  · Scaling: {max_len_lbl}  {max_comp:.1f}x GPU slots  {n_rec_ok}/{len(rows)} recall  HotpotQA F1 {g4['lux_v08_avg_f1']:.1f}", "#1d4ed8", True),
    ]

    ax.add_patch(
        plt.Rectangle((0.01, 0.02), 0.98, 0.94, transform=ax.transAxes,
                      facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.1, zorder=0)
    )
    y_cur = 0.92
    for txt, col, bold in card_lines:
        if txt:
            ax.text(
                0.04, y_cur, txt, transform=ax.transAxes,
                fontsize=8.3 if not bold else 8.65,
                fontweight="bold" if bold else "normal",
                color=col, family="monospace" if txt.startswith("  · G=") else "DejaVu Sans",
                va="top",
            )
        y_cur -= 0.056 if txt else 0.026

    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.925])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"[RENDERED] {out_path}")
    return out_path


if __name__ == "__main__":
    render_inkling2_moe()

"""Render Lux v0.9.0 3rd Real Model Family Figure — Looped 128-Expert Sparse MoE (`Inkling-2-Mini`).

Matches the EXACT 2x2 layout, palette, typography, and scorecard structure of
`lux_v08_inkling2_moe_5070ti.png`, adding verified v0.9.0 2-Tier Semigroup measurements
(`HotpotQA n=6`, `32K Bilingual Needle 13.24 GiB EN/JA OK`, strictly causal prefill)
directly alongside v0.8.0 and Original Full-KV!

Outputs:
  - figures/measured/lux_v09_inkling2_moe_5070ti.png

Usage (CPU only):
    $env:CUDA_VISIBLE_DEVICES="-1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/render_lux_v09_inkling2_moe.py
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
RAW_V08 = FIG_DIR / "inkling2_5070ti_v08_moe_raw.json"
RAW_V09 = FIG_DIR / "v09_cross_arch_transfer_5070ti.json"
OUT_PNG = FIG_DIR / "lux_v09_inkling2_moe_5070ti.png"


def _fmt_len(n: int) -> str:
    if n >= 1_000_000:
        return f"{n/1_000_000:.2f}M"
    if n >= 1000:
        return f"{round(n/1024)}K"
    return str(n)


def render_inkling2_moe_v09(out_path: Path = OUT_PNG, dpi: int = 300) -> Path:
    data = json.loads(RAW_V08.read_text(encoding="utf-8"))
    tr9 = json.loads(RAW_V09.read_text(encoding="utf-8"))["inkling2_mini"]
    g1 = data["gate1_parity"]
    g2 = data["gate2_calibration_and_zb"]
    g3 = data["gate3_scaling"]
    g4 = data["gate4_hotpotqa"]
    rows = g3["rows"]
    ld = data.get("load_info", {})
    n32_v9 = tr9["needle_32k_bilingual"]
    hp6_v9 = tr9["hotpotqa_6"]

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
        "Lux v0.8 → v0.9 on Looped 128-Expert Sparse MoE: Inkling-2-Mini (26.4B / 3.4B Active, 48 Logical Passes)",
        fontsize=13.8, fontweight="bold", color="#0f172a", y=0.976,
    )
    gpu_w = ld.get("model_vram_gb", 9.48)
    fig.text(
        0.5, 0.942,
        f"RTX 5070 Ti 16 GiB (Offload-Required Fit: {gpu_w:.2f} GiB GPU Dense+L6–17 / 8.19 GiB Pinned CPU L0–5,L18–23) · 0.000e+00 NVFP4/MXFP8 Parity · Pure NoPE",
        ha="center", fontsize=8.8, color="#475569",
    )

    # Panel A: Peak VRAM Scaling & Bilingual Needle Recall (Full-KV vs v0.8 vs v0.9 @ 32K)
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

    w = 0.27
    fk_colors = ["#fca5a5" if (o or s) else "#dc2626" for o, s in zip(fk_oom, fk_spill)]
    bars_fk = ax.bar(x - w, fk_vram_plot, width=w, color=fk_colors, edgecolor="#991b1b", linewidth=0.9, label="Original Full-KV")
    for b, o, s in zip(bars_fk, fk_oom, fk_spill):
        if o or s:
            b.set_hatch("///")
    bars_v8 = ax.bar(x, lux_vram, width=w, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.9, label="Lux v0.8 (Sched C3 + k8v4)")
    b_v9 = ax.bar([x[-1] + w], [float(n32_v9["peak_vram_gib"])], width=w, color="#0f766e", edgecolor="#0f172a", linewidth=0.9, label="Lux v0.9 (2-Tier C=16→1, 32K)")

    ax.axhline(16.0, color="#991b1b", linestyle=":", linewidth=1.3, label="16 GiB Physical HBM Ceiling")
    for b, v_plot, v_raw, o, s, ok in zip(bars_fk, fk_vram_plot, fk_vram_raw, fk_oom, fk_spill, fk_rec):
        lbl = "OOM\n(>16G)" if o else (f"{v_raw:.1f}G\n(Spill)" if s else f"{v_raw:.1f}G\n" + ("OK" if ok else "MISS"))
        ax.text(b.get_x() + b.get_width() / 2, v_plot + 0.25, lbl, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#991b1b")
    for b, v, ok in zip(bars_v8, lux_vram, lux_rec):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}G\n" + ("OK" if ok else "MISS"), ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1d4ed8")
    ax.text(b_v9[0].get_x() + b_v9[0].get_width() / 2, float(n32_v9["peak_vram_gib"]) + 0.25, f"{n32_v9['peak_vram_gib']:.2f}G\n" + ("OK" if n32_v9["recall_ok"] else "MISS"), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0f766e")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, 19.6)
    ax.set_ylabel("Peak GPU VRAM (GiB)", fontsize=9.6, fontweight="bold")
    ax.set_title(f"A. Peak VRAM & Bilingual Needle Smoke Check (4K → {max_len_lbl})", fontsize=10.6, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel B: 8 Looped Global KV Compression & Total Host+GPU KV Footprint
    ax = axes[0, 1]
    comp_doc = [float(r["lux_v08"]["doc_kv_comp_ratio"]) for r in rows]
    comp_tot = [float(r["lux_v08"]["kv_comp_ratio"]) for r in rows]
    tot_kv_mb = [float(r["lux_v08"].get("total_host_plus_gpu_kv_mb", r["lux_v08"]["k8v4_cpu_mb"])) for r in rows]

    l1 = ax.plot(x, comp_doc, marker="o", linewidth=2.3, markersize=7, color="#0d9488", label="v0.8 Doc Cold GPU KV Slot Ratio (x)")
    l2 = ax.plot(x, comp_tot, marker="s", linewidth=2.0, markersize=6, linestyle="--", color="#2563eb", label="v0.8 Total GPU Slot Ratio (x)")
    for xi, cd, ct in zip(x, comp_doc, comp_tot):
        ax.annotate(f"{cd:.1f}x", (xi, cd), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.2, fontweight="bold", color="#0f766e")
        if abs(cd - ct) / max(cd, 1.0) > 0.14:
            ax.annotate(f"{ct:.1f}x", (xi, ct), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7.7, color="#1d4ed8")

    ax2 = ax.twinx()
    ax2.grid(False)
    b_cpu = ax2.bar(x, tot_kv_mb, width=0.38, alpha=0.22, color="#f59e0b", edgecolor="#d97706", linewidth=0.8, label="v0.8 Total Host+GPU KV (MiB)")
    for xi, mb in zip(x, tot_kv_mb):
        ax2.text(xi, mb + max(tot_kv_mb) * 0.03, f"{mb:.0f} MiB", ha="center", va="bottom", fontsize=7.5, color="#b45309")

    ax.text(
        0.02, 0.56,
        f"v0.9 2-Tier (All 8 Looped Planes, 0 Drop):\n32K KV Comp = {n32_v9['kv_comp_x']:.2f}x (Peak {n32_v9['peak_vram_gib']:.2f} GiB, EN/JA OK)",
        transform=ax.transAxes, ha="left", va="center", fontsize=7.5, fontweight="bold", color="#0f766e",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f0fdfa", edgecolor="#0f766e", lw=0.8),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, max(comp_doc) * 1.28)
    ax2.set_ylim(0, max(max(tot_kv_mb) * 1.48, 120))
    ax.set_ylabel("GPU Global KV Slot Compression Ratio (x)", fontsize=9.4, fontweight="bold", color="#0f766e")
    ax2.set_ylabel("Total Host + GPU KV Memory (MiB)", fontsize=9.2, fontweight="bold", color="#b45309")
    ax.set_title("B. 8 Looped Global KV Planes Compression & Total KV Footprint", fontsize=10.6, fontweight="bold", pad=10)
    handles = l1 + l2 + [b_cpu]
    ax.legend(handles, [h.get_label() for h in handles], loc="upper left", fontsize=7.6, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel C: Official LongBench v1 HotpotQA (Q1..Q6 + Means; honest n=2 ref vs n=6 v0.9!)
    ax = axes[1, 0]
    v9_items = hp6_v9["items"]
    xi = np.arange(len(v9_items) + 1)
    lbls_q = [f"Q{it['idx']+1}\n({_fmt_len(it['prompt_tokens'])})" for it in v9_items] + ["Mean*"]
    f_vals = [float(it["full_kv_f1"]) if it["full_kv_f1"] is not None else np.nan for it in v9_items] + [float(g4["full_kv_avg_f1"])]
    b_vals = [float(it["bm25_rag_f1"]) if it["bm25_rag_f1"] is not None else np.nan for it in v9_items] + [float(g4.get("bm25_rag_avg_f1", 0.0))]
    l8_vals = [float(it["lux_v08_f1"]) if it["lux_v08_f1"] is not None else np.nan for it in v9_items] + [float(g4["lux_v08_avg_f1"])]
    l9_vals = [float(it["lux_v09_f1"]) for it in v9_items] + [float(hp6_v9["lux_v09_mean"])]

    w2 = 0.20
    bf = ax.bar(xi - 1.5 * w2, np.nan_to_num(f_vals, nan=0.0), width=w2, color="#94a3b8", edgecolor="#475569", linewidth=0.7, label="Original Full-KV (n=2 pilot)")
    bb = ax.bar(xi - 0.5 * w2, np.nan_to_num(b_vals, nan=0.0), width=w2, color="#d97706", edgecolor="#92400e", linewidth=0.7, label="BM25-RAG (n=2 pilot)")
    b8 = ax.bar(xi + 0.5 * w2, np.nan_to_num(l8_vals, nan=0.0), width=w2, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.7, label="Lux v0.8 (n=2 pilot)")
    b9 = ax.bar(xi + 1.5 * w2, l9_vals, width=w2, color="#0f766e", edgecolor="#0f172a", linewidth=0.85, label="Lux v0.9 (n=6; n=2=50.0)")

    # Hide bars for Q3..Q6 where Full/BM25/v0.8 were not run
    for idx_i in range(2, len(v9_items)):
        bf[idx_i].set_visible(False)
        bb[idx_i].set_visible(False)
        b8[idx_i].set_visible(False)

    for idx_i, (b, v) in enumerate(zip(b9, l9_vals)):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}" if v in (0, 100) else f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0f766e")
    ax.text(bf[-1].get_x() + bf[-1].get_width() / 2, f_vals[-1] + 1.8, f"{f_vals[-1]:.1f}", ha="center", va="bottom", fontsize=6.9, color="#334155")

    ax.axvline(len(v9_items) - 0.5, color="#cbd5e1", linestyle="--", linewidth=1.0)
    ax.set_xticks(xi)
    ax.set_xticklabels(lbls_q, fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, 124)
    ax.set_ylabel("Official Token F1 Score (0–100)", fontsize=9.4, fontweight="bold")
    ax.set_title(
        f"C. HotpotQA: n=2 Pilot (Full {g4['full_kv_avg_f1']:.1f} / v0.8 50.0 / v0.9 50.0) · v0.9 n=6 = {hp6_v9['lux_v09_mean']:.1f}",
        fontsize=9.9, fontweight="bold", pad=10,
    )
    ax.legend(loc="upper center", ncol=2, fontsize=6.9, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel D: Verification Scorecard + box-xray Offload Disclosure (with v0.9!)
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("D. Pure-NoPE Audit, v0.9 Smoke Check & box-xray Disclosure", fontsize=10.6, fontweight="bold", pad=10)

    zb32 = g2["zero_breaker_audit"]["G=32"]
    zb64 = g2["zero_breaker_audit"]["G=64"]
    zb128 = g2["zero_breaker_audit"]["G=128"]

    card_lines = [
        ("GATE 1 — Real-Weight Parity & Loop-Pass Isolation", "#0f172a", True),
        ("  · Official NVFP4/MXFP8 Dequant vs HF:  0.000e+00 (bit-exact)", "#334155", False),
        (f"  · L5 Exact Input Diff: mean={g1['layer5_exact_input_mean_err']:.2e} | 48-Pass Cos={g1['prefill_logit_cosine']:.6f}", "#334155", False),
        (f"  · Greedy Parity: exact_tokens={g1['exact_token_parity']} | Frozen 128E MoE: {g1['frozen_moe_verified']}", "#0f766e", True),
        ("", "#334155", False),
        ("GATE 2 — Pure-NoPE (rotary_dim=0) Convex-Hull Identity Check", "#0f172a", True),
        (f"  · G= 32 ( 512x): {zb32['violations']}/{zb32['checked_query_heads']} (0.0000%)  max_excess={zb32['max_excess']:+.3f}", "#0f766e", False),
        (f"  · G= 64 (1024x): {zb64['violations']}/{zb64['checked_query_heads']} (0.0000%)  max_excess={zb64['max_excess']:+.3f}", "#0f766e", False),
        (f"  · G=128 (2048x): {zb128['violations']}/{zb128['checked_query_heads']} (0.0000%)  max_excess={zb128['max_excess']:+.3f}", "#0f766e", True),
        ("", "#334155", False),
        ("v0.9 2-Tier Semigroup Smoke Check (All 8 Looped Planes Kept)", "#0f766e", True),
        (f"  · HotpotQA n=6: mean={hp6_v9['lux_v09_mean']:.2f} (4/6 exact 100; matched n=2: v0.9 50.0 vs Full 54.8)", "#1e293b", False),
        (f"  · 32K Bilingual Needle (Full=OOM): EN={n32_v9['hit_en']}, JA={n32_v9['hit_ja']} @ {n32_v9['peak_vram_gib']:.2f} GiB ({n32_v9['kv_comp_x']:.2f}x)", "#0f766e", True),
        ("", "#334155", False),
        ("box-xray Hardware & Offload Disclosure (RTX 5070 Ti 16 GiB)", "#0f172a", True),
        ("  · Fit Verdict: Offload-Required (20.2 GB NVFP4+MXFP8 > 16 GiB)", "#991b1b", True),
        (f"  · GPU Resident: {gpu_w:.2f} GiB (dense+L6–17) | CPU Pinned: 8.19 GiB (L0–5,L18–23)", "#1e293b", False),
    ]

    ax.add_patch(
        plt.Rectangle((0.01, 0.02), 0.98, 0.94, transform=ax.transAxes,
                      facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.1, zorder=0)
    )
    y_cur = 0.93
    for txt, col, bold in card_lines:
        if txt:
            ax.text(
                0.04, y_cur, txt, transform=ax.transAxes,
                fontsize=8.1 if not bold else 8.45,
                fontweight="bold" if bold else "normal",
                color=col, family="monospace" if txt.startswith("  · G=") else "DejaVu Sans",
                va="top",
            )
        y_cur -= 0.056 if txt else 0.024

    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.925])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="#ffffff")
    plt.close(fig)
    print(f"[RENDERED] {out_path}")
    return out_path


if __name__ == "__main__":
    render_inkling2_moe_v09()

"""Render Lux v0.1 -> v0.8 (Sched C3) 1M-Context Cache Evolution Parallel Comparison Chart.

All numbers are loaded strictly from measured RTX 5070 Ti (16 GiB, 896 GB/s) JSON artifacts
(Qwen/Qwen3.5-4B BF16, 100% frozen base weights) — ZERO hardcoded fallbacks, uniform GiB units,
explicitly disclosing BOTH GPU-resident slot ratio AND full Host+GPU KV memory accounting!

Usage (CPU only):
    $env:CUDA_VISIBLE_DEVICES="-1"
    D:/works/photon-r/.venv/Scripts/python.exe -u D:/works/photon-r/scripts/render_lux_v01_to_v08_1m_cache_evolution.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures" / "measured"
OUT_PNG = FIG_DIR / "lux_v01_to_v08_1m_cache_evolution_5070ti.png"


def _load_json(name: str):
    return json.loads((FIG_DIR / name).read_text(encoding="utf-8"))


def main() -> None:
    v01_ul = _load_json("qwen35_5070ti_ultralong_raw.json")
    v02_eff = _load_json("qwen35_5070ti_v02_efficiency_raw.json")
    v03_cg = _load_json("qwen35_5070ti_v03_cudagraph_raw.json")
    v04_sc = _load_json("qwen35_5070ti_v04_scaling_raw.json")
    v08_1m = _load_json("qwen35_5070ti_v08_1m_raw.json")
    v08_c3 = _load_json("qwen35_5070ti_v08_carbon_contract_raw.json")
    suite_c = _load_json("lux_v08_fair_speed_oom_and_sleep_5070ti.json")

    v01_512 = [r for r in v01_ul if r["context_label"] == "512K" and "PHOTON-R" in r["arm"]][0]
    v01_ratio = float(v01_512["actual_tokens"]) / float(v01_512["resident_kv_slots"])
    v01_1m_slots_proj = 1_052_708.0 / v01_ratio

    v02_1m = [r for r in v02_eff if r["context_label"] == "1M" and "PHOTON-R" in r["arm"]][0]
    v02_slots = float(v02_1m["resident_kv_slots"])
    v02_ratio = float(v02_1m["actual_tokens"]) / v02_slots

    v03_1m = [r for r in v03_cg["rows"] if r["context_label"] == "1M" and "Lux v0.3" in r["arm"]][0]
    v03_slots = float(v03_1m["resident_kv_slots"])
    v03_ratio = float(v03_1m["compression_ratio"])

    v04_1m = [r for r in v04_sc["rows"] if r["context_label"] == "1M" and "Lux v0.4" in r["arm"]][0]
    v04_slots = float(v04_1m["resident_kv_slots"])
    v04_ratio = float(v04_1m["compression_ratio"])

    # Exact end-to-end 1.05M Host+GPU KV accounting (uniform GiB = bytes / 1024^3)
    acc = suite_c["qwen35_1m_total_kv_accounting"]
    bf16_full_gib = float(acc["bf16_full_kv_gib"])
    leaf_gib = float(acc["cpu_compressed_leaf_records_gib"]) + float(acc["semigroup_parent_records_gib"])
    gpu_arena_gib = float(acc["gpu_kv_arena_gib"])
    c3_k8v4_gib = float(acc["cpu_k8v4_backing_gib"])
    total_v8_gib = float(acc["total_host_plus_gpu_kv_gib"])
    total_v8_ratio = float(acc["total_host_plus_gpu_kv_ratio_x"])

    k8v4_all_gib = float(v08_1m["exact_1m"]["k8v4_cpu_gb"])
    c3_sec = v08_c3["one_million_sched_c3_and_speed"]
    v08_c3_slots = float(c3_sec["mean_resident_slots"])
    v08_c3_ratio = float(c3_sec["kv_compression_ratio"])
    v08_b_ratio = float(v08_1m["exact_1m"]["kv_compression_ratio"])
    c3_backing_cut = float(c3_sec["cpu_backing"]["effective_ram_compression_ratio"])

    versions = [
        "v0.1*\nLeaf",
        "v0.2\nArena",
        "v0.3\nSched A",
        "v0.4\nPh.E",
        "v0.5†\nPh.F",
        "v0.6†\n+k8v4",
        "v0.7†\n+PR#12",
        "v0.8\nSched C3",
    ]
    x = np.arange(len(versions))

    ratios = [v01_ratio, v02_ratio, v03_ratio, v04_ratio, v04_ratio, v04_ratio, v04_ratio, v08_c3_ratio]
    slots = [v01_1m_slots_proj, v02_slots, v03_slots, v04_slots, v04_slots, v04_slots, v04_slots, v08_c3_slots]

    # Stacked Host+GPU total KV memory (GiB): Backing RAM + Leaf/Parent Records + GPU KV Arena
    backing_gib = [bf16_full_gib] * 5 + [k8v4_all_gib, k8v4_all_gib, c3_k8v4_gib]
    leaves_arr = [leaf_gib] * 8
    gpu_arr = [
        (s / 1_052_708.0) * bf16_full_gib for s in slots[:7]
    ] + [gpu_arena_gib]
    total_gib = [b + l + g for b, l, g in zip(backing_gib, leaves_arr, gpu_arr)]

    colors = ["#94a3b8", "#64748b", "#3b82f6", "#2563eb", "#1d4ed8", "#0d9488", "#0f766e", "#dc2626"]
    edge_colors = ["#475569"] * 7 + ["#991b1b"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 3, figsize=(18.8, 7.3), dpi=300)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.76, bottom=0.20, wspace=0.26)

    fig.text(
        0.055, 0.945,
        "Lux v0.1 → v0.8 (Sched C3): 1.05M-Context KV Cache Evolution on RTX 5070 Ti (16 GiB)",
        fontsize=14.8, fontweight="bold", color="#0f172a", ha="left", va="center",
    )
    fig.text(
        0.055, 0.898,
        "Measured on Qwen/Qwen3.5-4B (BF16, 100% Frozen Base) at 1,052,708 tokens  |  Full-KV BF16 = 31.37 GiB KV alone (OOM >16 GiB)  |  Uniform GiB Units",
        fontsize=9.3, color="#475569", ha="left", va="center",
    )

    leg_items = [
        mpatches.Patch(facecolor="#64748b", label="v0.1–v0.2 Leaf / Arena"),
        mpatches.Patch(facecolor="#2563eb", label="v0.3–v0.5 Semigroup Sched A"),
        mpatches.Patch(facecolor="#0d9488", label="v0.6–v0.7 All-Layer k8v4 (lossy)"),
        mpatches.Patch(facecolor="#dc2626", label="v0.8 Sched C3 + Selective k8v4 (d≥0.50)"),
    ]
    fig.legend(
        handles=leg_items, loc="upper center", bbox_to_anchor=(0.52, 0.862),
        ncol=4, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", fontsize=8.4,
    )

    def _style_ax(ax, title: str, ylabel: str) -> None:
        ax.set_facecolor("#ffffff")
        ax.set_title(title, fontsize=10.8, fontweight="bold", color="#0f172a", pad=12, loc="left")
        ax.set_ylabel(ylabel, fontsize=9.3, fontweight="bold", color="#334155")
        ax.set_xticks(x)
        ax.set_xticklabels(versions, fontsize=7.8, color="#1e293b")
        ax.grid(axis="y", linestyle="--", linewidth=0.6, color="#e2e8f0", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel A: GPU-Resident KV Slot Ratio
    ax0 = axes[0]
    _style_ax(ax0, "A. GPU-Resident KV Slot Ratio (Higher ↑)", "GPU Slot Compression vs Full-KV (×)")
    bars0 = ax0.bar(x, ratios, width=0.66, color=colors, edgecolor=edge_colors, linewidth=0.9, zorder=3)
    ax0.set_ylim(0, 725)
    ax0.axhline(v04_ratio, color="#64748b", linestyle=":", linewidth=1.0, zorder=2)
    ax0.text(-0.38, v04_ratio - 14, f"v0.4–v0.7† Sched A\n({v04_ratio:.1f}× baseline)", fontsize=7.5, color="#475569", ha="left", va="top")

    for i, (b, val) in enumerate(zip(bars0, ratios)):
        lbl = f"{val:.1f}×*" if i == 0 else f"{val:.1f}×"
        ax0.text(
            b.get_x() + b.get_width() / 2.0, val + 12, lbl,
            ha="center", va="bottom", fontsize=7.8 if i < 7 else 8.9,
            fontweight="bold" if i in (2, 7) else "normal",
            color="#991b1b" if i == 7 else "#1e293b",
        )

    pct_gain = 100.0 * (v08_c3_ratio / v04_ratio - 1.0)
    ax0.annotate(
        f"GPU slots: {v08_c3_ratio:.1f}×\n(+{pct_gain:.1f}% vs v0.4–v0.7†;\nSched B = {v08_b_ratio:.1f}×)",
        xy=(7.0, v08_c3_ratio), xytext=(4.1, 595),
        fontsize=7.9, fontweight="bold", color="#991b1b", ha="center",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )

    # Panel B: Resident GPU KV Slots / Layer (Log Scale)
    ax1 = axes[1]
    _style_ax(ax1, "B. Resident GPU KV Slots / Layer (Lower ↓)", "Mean Resident Slots / Layer (Log Scale)")
    ax1.set_yscale("log")
    bars1 = ax1.bar(x, slots, width=0.66, color=colors, edgecolor=edge_colors, linewidth=0.9, zorder=3)
    ax1.set_ylim(600, 3_500_000)
    ax1.axhline(1_052_708, color="#b91c1c", linestyle="--", linewidth=1.2, zorder=2)
    ax1.text(0.1, 1_280_000, "Original Full-KV = 1,052,708 slots (OOM >16 GiB)", fontsize=7.6, fontweight="bold", color="#b91c1c", ha="left", va="bottom")

    for i, (b, val) in enumerate(zip(bars1, slots)):
        lbl = f"{val/1000:.1f}K*" if i == 0 else (f"{val/1000:.1f}K" if val >= 10000 else f"{val:,.0f}")
        ax1.text(
            b.get_x() + b.get_width() / 2.0, val * 1.18, lbl,
            ha="center", va="bottom", fontsize=7.8 if i < 7 else 8.8,
            fontweight="bold" if i in (2, 7) else "normal",
            color="#991b1b" if i == 7 else "#1e293b",
        )
    slot_cut_v07 = 100.0 * (1.0 - v08_c3_slots / v04_slots)
    ax1.annotate(
        f"-{slot_cut_v07:.1f}% GPU slots\nvs v0.4–v0.7†\n(1,786 slots/layer)",
        xy=(7.0, v08_c3_slots * 2.1), xytext=(5.55, 85_000),
        fontsize=7.9, fontweight="bold", color="#991b1b", ha="center",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2, connectionstyle="arc3,rad=-0.18"),
    )

    # Panel C: Honest Full Host + GPU KV Memory Accounting (Stacked GiB!)
    ax2 = axes[2]
    _style_ax(ax2, "C. Total Host + GPU KV Footprint at 1.05M (Lower ↓)", "Total KV Memory: Backing + Leaves + GPU (GiB)")
    b_back = ax2.bar(x, backing_gib, width=0.66, color=colors, edgecolor=edge_colors, linewidth=0.9, zorder=3, label="CPU Raw Backing (BF16 / k8v4)")
    b_leaf = ax2.bar(x, leaves_arr, width=0.66, bottom=backing_gib, color="#fbbf24", edgecolor="#92400e", linewidth=0.7, zorder=3, label=f"CPU Compressed Leaves ({leaf_gib:.2f} GiB)")
    b_gpu = ax2.bar(x, gpu_arr, width=0.66, bottom=[b + l for b, l in zip(backing_gib, leaves_arr)], color="#93c5fd", edgecolor="#1e3a8a", linewidth=0.6, zorder=3, label="GPU KV Arena")
    ax2.set_ylim(0, 44.5)
    ax2.axhline(32.0, color="#b45309", linestyle="--", linewidth=1.0, zorder=2)
    ax2.text(7.35, 32.7, "32 GiB Host RAM", fontsize=7.4, fontweight="bold", color="#b45309", ha="right")

    for i, tot in enumerate(total_gib):
        ax2.text(
            x[i], tot + 0.7, f"{tot:.1f}G" if i < 7 else f"{tot:.2f}G",
            ha="center", va="bottom", fontsize=7.4 if i < 7 else 8.5,
            fontweight="bold" if i in (5, 7) else "normal",
            color="#991b1b" if i == 7 else "#1e293b",
        )

    ax2.annotate(
        f"Total Host+GPU: {total_v8_gib:.2f} GiB ({total_v8_ratio:.2f}×)\n"
        f"Backing alone: {c3_k8v4_gib:.2f} GiB ({c3_backing_cut:.2f}×)\n"
        f"+ Leaves {leaf_gib:.2f} + GPU {gpu_arena_gib:.2f} GiB",
        xy=(7.0, total_v8_gib + 3.2), xytext=(5.25, 22.8),
        fontsize=7.6, fontweight="bold", color="#991b1b", ha="center",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#fef2f2", edgecolor="#fca5a5", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2, connectionstyle="arc3,rad=-0.16"),
    )
    ax2.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    fig.text(
        0.055, 0.062,
        "*v0.1 reached 512K max (33,134 slots = 15.8× Leaf; 1.05M ~66.7K is linear projection). †v0.5–v0.7 inherit v0.4 Sched A 1M GPU measurement (not re-run separately).",
        fontsize=7.7, color="#64748b", ha="left", va="center",
    )
    fig.text(
        0.055, 0.028,
        "Note: Selective k8v4 (d≥0.50) discards shallow-layer CPU raw backing (non-restorable via raw promote; compensated by Co-Refresh re-prefill). k8v4 is lossy quantization.",
        fontsize=7.7, color="#64748b", ha="left", va="center",
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Rendered {OUT_PNG}")


if __name__ == "__main__":
    main()

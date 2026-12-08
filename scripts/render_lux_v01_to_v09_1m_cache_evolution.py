"""Render Lux v0.1 -> v0.9 1M-Context Cache Evolution Parallel Comparison Chart.

Matches the EXACT 1x3 layout, typography, colors, callouts, and footer structure of
`lux_v01_to_v08_1m_cache_evolution_5070ti.png`, extending the timeline with v0.9 2-Tier
Semigroup presets (`C=16 TQ4` and `C=32 TQ3-V2`, all 8/8 Full-Attn layers retained).
All numbers are loaded strictly from measured RTX 5070 Ti (16 GiB, 896 GB/s) JSONs.

Usage (CPU only):
    $env:CUDA_VISIBLE_DEVICES="-1"
    D:/works/photon-r/.venv/Scripts/python.exe -u D:/works/photon-r/scripts/render_lux_v01_to_v09_1m_cache_evolution.py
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
OUT_PNG = FIG_DIR / "lux_v01_to_v09_1m_cache_evolution_5070ti.png"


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
    v09_1m = _load_json("proto_photon_semigroup_1m_5070ti.json")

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

    acc = suite_c["qwen35_1m_total_kv_accounting"]
    bf16_full_gib = float(acc["bf16_full_kv_gib"])
    leaf_gib = float(acc["cpu_compressed_leaf_records_gib"]) + float(acc["semigroup_parent_records_gib"])
    gpu_arena_gib = float(acc["gpu_kv_arena_gib"])
    c3_k8v4_gib = float(acc["cpu_k8v4_backing_gib"])

    k8v4_all_gib = float(v08_1m["exact_1m"]["k8v4_cpu_gb"])
    c3_sec = v08_c3["one_million_sched_c3_and_speed"]
    v08_c3_slots = float(c3_sec["mean_resident_slots"])
    v08_c3_ratio = float(c3_sec["kv_compression_ratio"])

    m9 = {r["label"]: r for r in v09_1m["rows"]}
    r9_c16 = m9["photon_cum1_c16_tq4_all8L"]
    r9_c32 = m9["photon_cum1_c32_tq3v2_all8L"]

    versions = [
        "v0.1*\nLeaf",
        "v0.2\nArena",
        "v0.3\nSched A",
        "v0.4\nPh.E",
        "v0.5†\nPh.F",
        "v0.6†\n+k8v4",
        "v0.7†\n+PR#12",
        "v0.8\nSched C3",
        "v0.9‡\nC16 TQ4",
        "v0.9‡\nC32 TQ3",
    ]
    x = np.arange(len(versions))

    ratios = [
        v01_ratio, v02_ratio, v03_ratio, v04_ratio, v04_ratio, v04_ratio, v04_ratio,
        v08_c3_ratio,
        float(r9_c16["gpu_slot_compression_parent_x"]),
        float(r9_c32["gpu_slot_compression_parent_x"]),
    ]
    slots = [
        v01_1m_slots_proj, v02_slots, v03_slots, v04_slots, v04_slots, v04_slots, v04_slots,
        v08_c3_slots,
        float(r9_c16["parent_slots_per_layer"]),
        float(r9_c32["parent_slots_per_layer"]),
    ]

    # Stacked Host+GPU total KV memory (GiB): Backing RAM + Leaf/Parent Summaries + GPU Arena
    backing_gib = [bf16_full_gib] * 5 + [k8v4_all_gib, k8v4_all_gib, c3_k8v4_gib, float(r9_c16["cpu_tq_raw_backing_8l_gib"]), float(r9_c32["cpu_tq_raw_backing_8l_gib"])]
    leaves_arr = [leaf_gib] * 8 + [float(r9_c16["gpu_leaf_summaries_8l_gib"]), float(r9_c32["gpu_leaf_summaries_8l_gib"])]
    gpu_arr = [(s / 1_052_708.0) * bf16_full_gib for s in slots[:7]] + [gpu_arena_gib, float(r9_c16["gpu_parent_summaries_8l_gib"]), float(r9_c32["gpu_parent_summaries_8l_gib"])]
    total_gib = [b + l + g for b, l, g in zip(backing_gib, leaves_arr, gpu_arr)]

    colors = ["#94a3b8", "#64748b", "#3b82f6", "#2563eb", "#1d4ed8", "#0d9488", "#0f766e", "#dc2626", "#059669", "#047857"]
    edge_colors = ["#475569"] * 7 + ["#991b1b", "#065f46", "#064e3b"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.9})
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 7.4), dpi=300)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.052, right=0.985, top=0.76, bottom=0.20, wspace=0.24)

    fig.text(
        0.052, 0.945,
        "Lux v0.1 → v0.9 (PHOTON-Inspired 2-Tier): 1.05M-Context KV Cache Evolution on RTX 5070 Ti (16 GiB)",
        fontsize=14.4, fontweight="bold", color="#0f172a", ha="left", va="center",
    )
    fig.text(
        0.052, 0.898,
        "Measured on Qwen/Qwen3.5-4B (BF16, 100% Frozen Base) at 1.05M tokens  |  Full-KV BF16 = 32.0 GiB (OOM >16 GiB)  |  Uniform GiB Units",
        fontsize=9.2, color="#475569", ha="left", va="center",
    )

    leg_items = [
        mpatches.Patch(facecolor="#64748b", label="v0.1–v0.2 Leaf / Arena"),
        mpatches.Patch(facecolor="#2563eb", label="v0.3–v0.5 Sched A"),
        mpatches.Patch(facecolor="#0d9488", label="v0.6–v0.7 All-Layer k8v4"),
        mpatches.Patch(facecolor="#dc2626", label="v0.8 Sched C3 (4/8L drop)"),
        mpatches.Patch(facecolor="#059669", label="v0.9 2-Tier Semigroup (All 8/8L, Alloc Only‡)"),
    ]
    fig.legend(
        handles=leg_items, loc="upper center", bbox_to_anchor=(0.52, 0.862),
        ncol=5, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", fontsize=8.0,
    )

    def _style_ax(ax, title: str, ylabel: str) -> None:
        ax.set_facecolor("#ffffff")
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a", pad=12, loc="left")
        ax.set_ylabel(ylabel, fontsize=9.1, fontweight="bold", color="#334155")
        ax.set_xticks(x)
        ax.set_xticklabels(versions, fontsize=7.1, color="#1e293b")
        ax.grid(axis="y", linestyle="--", linewidth=0.6, color="#e2e8f0", zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel A: GPU-Resident KV Slot Ratio
    ax0 = axes[0]
    _style_ax(ax0, "A. Parent / Resident GPU Slot Ratio (Higher ↑)", "GPU Slot Compression vs Full-KV (×)")
    bars0 = ax0.bar(x, ratios, width=0.66, color=colors, edgecolor=edge_colors, linewidth=0.9, zorder=3)
    ax0.set_ylim(0, 820)
    ax0.axhline(v04_ratio, color="#64748b", linestyle=":", linewidth=1.0, zorder=2)
    ax0.text(-0.4, v04_ratio - 14, f"v0.4–v0.7†\n({v04_ratio:.0f}×)", fontsize=7.2, color="#475569", ha="left", va="top")
    ax0.axvline(6.5, color="#334155", linestyle="--", linewidth=1.35, zorder=4)
    ax0.text(
        6.64, 795, "box-xray-based\nmethodology (v0.8+) →",
        fontsize=7.0, fontweight="bold", color="#334155", ha="left", va="top",
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.8),
        zorder=5,
    )

    for i, (b, val) in enumerate(zip(bars0, ratios)):
        lbl = f"{val:.0f}×*" if i == 0 else f"{val:.0f}×"
        ax0.text(
            b.get_x() + b.get_width() / 2.0, val + 12, lbl,
            ha="center", va="bottom", fontsize=7.4 if i < 7 else 8.2,
            fontweight="bold" if i >= 7 else "normal",
            color="#065f46" if i >= 8 else ("#991b1b" if i == 7 else "#1e293b"),
        )

    ax0.annotate(
        "v0.9 All 8/8L Retained:\nParent 256× (C=16) / 512× (C=32)\n(Leaf summaries: 16× / 32×)",
        xy=(9.0, ratios[9] + 42), xytext=(2.8, 630),
        fontsize=7.3, fontweight="bold", color="#065f46", ha="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ecfdf5", edgecolor="#6ee7b7", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2, connectionstyle="arc3,rad=-0.20"),
    )

    # Panel B: Resident GPU KV Slots / Layer (Log Scale)
    ax1 = axes[1]
    _style_ax(ax1, "B. Parent / Resident GPU Slots / Layer (Lower ↓)", "Slots / Layer (Log Scale)")
    ax1.set_yscale("log")
    bars1 = ax1.bar(x, slots, width=0.66, color=colors, edgecolor=edge_colors, linewidth=0.9, zorder=3)
    ax1.set_ylim(600, 3_600_000)
    ax1.axhline(1_052_708, color="#b91c1c", linestyle="--", linewidth=1.2, zorder=2)
    ax1.text(0.1, 1_280_000, "Original Full-KV = 1,052,708 slots (OOM >16 GiB)", fontsize=7.4, fontweight="bold", color="#b91c1c", ha="left", va="bottom")
    ax1.axvline(6.5, color="#334155", linestyle="--", linewidth=1.35, zorder=4)
    ax1.text(
        6.64, 580_000, "box-xray-based\n(v0.8+) →",
        fontsize=7.0, fontweight="bold", color="#334155", ha="left", va="top",
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.8),
        zorder=5,
    )

    for i, (b, val) in enumerate(zip(bars1, slots)):
        lbl = f"{val/1000:.0f}K*" if i == 0 else (f"{val/1000:.1f}K" if val >= 10000 else f"{val:,.0f}")
        ax1.text(
            b.get_x() + b.get_width() / 2.0, val * 1.18, lbl,
            ha="center", va="bottom", fontsize=7.2 if i < 7 else 7.9,
            fontweight="bold" if i >= 7 else "normal",
            color="#065f46" if i >= 8 else ("#991b1b" if i == 7 else "#1e293b"),
        )
    ax1.annotate(
        "v0.9 2-Stage Hierarchy:\n4,096 / 2,048 parent slots\n(+ 65.5K / 32.8K leaf slots)",
        xy=(8.5, slots[8] * 2.2), xytext=(3.1, 145_000),
        fontsize=7.4, fontweight="bold", color="#065f46", ha="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ecfdf5", edgecolor="#6ee7b7", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2, connectionstyle="arc3,rad=-0.16"),
    )

    # Panel C: Honest Full Host + GPU KV Memory Accounting (Stacked GiB!)
    ax2 = axes[2]
    _style_ax(ax2, "C. Total Host + GPU KV Footprint at 1.05M (Lower ↓)", "Total KV Memory: Backing + Summaries + GPU (GiB)")
    ax2.bar(x, backing_gib, width=0.66, color=colors, edgecolor=edge_colors, linewidth=0.9, zorder=3, label="CPU Raw Backing (BF16 / k8v4 / TQ4 / TQ3)")
    ax2.bar(x, leaves_arr, width=0.66, bottom=backing_gib, color="#fbbf24", edgecolor="#92400e", linewidth=0.7, zorder=3, label="Leaf Summaries (CPU v0.8 / GPU v0.9)")
    ax2.bar(x, gpu_arr, width=0.66, bottom=[b + l for b, l in zip(backing_gib, leaves_arr)], color="#93c5fd", edgecolor="#1e3a8a", linewidth=0.6, zorder=3, label="GPU Arena / Parent Summaries")
    ax2.set_ylim(0, 46.5)
    ax2.axhline(32.0, color="#b45309", linestyle="--", linewidth=1.0, zorder=2)
    ax2.text(9.35, 32.7, "32 GiB BF16", fontsize=7.2, fontweight="bold", color="#b45309", ha="right")
    ax2.axvline(6.5, color="#334155", linestyle="--", linewidth=1.35, zorder=4)
    ax2.text(
        6.64, 30.8, "box-xray-based\n(v0.8+) →",
        fontsize=7.0, fontweight="bold", color="#334155", ha="left", va="top",
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#f8fafc", edgecolor="#94a3b8", lw=0.8),
        zorder=5,
    )

    for i, tot in enumerate(total_gib):
        ax2.text(
            x[i], tot + 0.65, f"{tot:.1f}G" if i < 7 else f"{tot:.2f}G",
            ha="center", va="bottom", fontsize=6.9 if i < 7 else 7.6,
            fontweight="bold" if i in (5, 7, 8, 9) else "normal",
            color="#065f46" if i >= 8 else ("#991b1b" if i == 7 else "#1e293b"),
        )

    ax2.annotate(
        f"v0.9 All 8/8L (0 Drop):\n"
        f"C=16 TQ4: {r9_c16['host_plus_gpu_total_8l_gib']:.2f}G ({r9_c16['total_compression_vs_bf16_x']:.2f}×)\n"
        f"C=32 TQ3: {r9_c32['host_plus_gpu_total_8l_gib']:.2f}G ({r9_c32['total_compression_vs_bf16_x']:.2f}×)",
        xy=(8.95, total_gib[9] + 2.6), xytext=(8.28, 20.5),
        fontsize=6.4, fontweight="bold", color="#065f46", ha="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ecfdf5", edgecolor="#6ee7b7", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1, connectionstyle="arc3,rad=-0.10"),
        zorder=6,
    )
    leg2 = ax2.legend(loc="upper right", fontsize=6.7, frameon=True, facecolor="#ffffff", framealpha=1.0, edgecolor="#cbd5e1")
    leg2.set_zorder(10)

    fig.text(
        0.052, 0.068,
        "*v0.1 reached 512K max (15.8× Leaf; 1.05M projected). †v0.5–v0.7 inherit v0.4 Sched A 1M GPU measurement. v0.8 Selective k8v4 discards 4/8 shallow layers.",
        fontsize=7.5, color="#64748b", ha="left", va="center",
    )
    fig.text(
        0.052, 0.042,
        "Dashed divider (v0.7† | v0.8+): evaluation methodology realigned based on box-xray (full Host+GPU GiB accounting, hardware-ceiling & true-OOM rules; not apples-to-apples with pre-v0.8).",
        fontsize=7.5, fontweight="bold", color="#334155", ha="left", va="center",
    )
    fig.text(
        0.052, 0.017,
        "‡v0.9 1.05M values are real-tensor allocation accounting only (all 8/8 layers retained via quantized memory tiering); reading quality is verified up to 151K (C=16 TQ4) only.",
        fontsize=7.5, color="#64748b", ha="left", va="center",
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Rendered {OUT_PNG}")


if __name__ == "__main__":
    main()

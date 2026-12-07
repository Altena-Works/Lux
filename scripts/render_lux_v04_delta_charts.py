"""Render 3 Light-Mode 300 DPI Delta Charts (Lux v0.3.0 -> v0.4 Interim Improvements).

Produces 3 separate publication-grade white-background PNGs:
  1. `figures/measured/lux_v04_vs_v03_delta_1_reading.png`        (長文読解スコア相対変化率 %)
  2. `figures/measured/lux_v04_vs_v03_delta_2_speed.png`          (Decode / Prefill 速度向上率・TTFT 短縮率 %)
  3. `figures/measured/lux_v04_vs_v03_delta_3_memory_quality.png` (Peak VRAM オーバーヘッド・Zero-Breaker・テスト変化率 %)

Usage:
    $env:CUDA_VISIBLE_DEVICES=""
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/render_lux_v04_delta_charts.py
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

BG_WHITE = "#ffffff"
INK = "#0f172a"
BODY = "#334155"
MUTED = "#64748b"
GRID = "#cbd5e1"
BLUE = "#2563eb"
BLUE_DARK = "#1d4ed8"
CYAN = "#0ea5e9"
TEAL = "#0d9488"
SLATE = "#94a3b8"
RED = "#dc2626"
EMERALD = "#16a34a"


def _setup_fonts() -> None:
    plt.rcParams["font.sans-serif"] = ["BIZ UDPGothic", "Meiryo", "Yu Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _style_clean(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_WHITE)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=BODY, labelsize=9.2)


def render_chart_1_reading(out_path: Path, dpi: int = 300) -> Path:
    """Chart 1: Long-context reading comprehension % delta (v0.3.0 -> v0.4)."""
    v03_raw = json.loads((FIG_DIR / "qwen35_5070ti_v03_mainstream_raw.json").read_text(encoding="utf-8"))
    v04_raw = json.loads((FIG_DIR / "qwen35_5070ti_v04_mainstream_raw.json").read_text(encoding="utf-8"))

    def mean_g(rows: list[dict], g: str) -> float:
        return float(np.mean([r["photon_r"]["score"] for r in rows if r["group"] == g]))

    pub_groups = ["LBv1_HotpotQA", "LBv1_2WikiMQA", "LBv1_MultiFieldQA", "LBv1_RepoBenchP", "LBv1_GovReport", "LBv2_Std"]
    all_groups = pub_groups + ["LBv2_Ultra", "RULER_VT", "RULER_NIAH_MV", "RULER_FWE"]

    v03_pub = float(np.mean([mean_g(v03_raw, g) for g in pub_groups]))
    v04_pub = float(np.mean([mean_g(v04_raw, g) for g in pub_groups]))
    v03_all = float(np.mean([mean_g(v03_raw, g) for g in all_groups]))
    v04_all = float(np.mean([mean_g(v04_raw, g) for g in all_groups]))

    items = [
        ("HotpotQA (LB v1)", mean_g(v03_raw, "LBv1_HotpotQA"), mean_g(v04_raw, "LBv1_HotpotQA")),
        ("RepoBench-P (LB v1)", mean_g(v03_raw, "LBv1_RepoBenchP"), mean_g(v04_raw, "LBv1_RepoBenchP")),
        ("2WikiMQA (LB v1)", mean_g(v03_raw, "LBv1_2WikiMQA"), mean_g(v04_raw, "LBv1_2WikiMQA")),
        ("公開読解 6 グループ平均", v03_pub, v04_pub),
        ("LongBench v2 Ultra (80K–144K)", mean_g(v03_raw, "LBv2_Ultra"), mean_g(v04_raw, "LBv2_Ultra")),
        ("主流 57 問 10 グループ総合", v03_all, v04_all),
        ("LongBench v2 Std (12K–58K)", mean_g(v03_raw, "LBv2_Std"), mean_g(v04_raw, "LBv2_Std")),
        ("GovReport (LB v1)", mean_g(v03_raw, "LBv1_GovReport"), mean_g(v04_raw, "LBv1_GovReport")),
        ("MultiFieldQA (LB v1)", mean_g(v03_raw, "LBv1_MultiFieldQA"), mean_g(v04_raw, "LBv1_MultiFieldQA")),
    ]

    labels = [it[0] for it in items]
    v3s = [it[1] for it in items]
    v4s = [it[2] for it in items]
    pcts = [((b - a) / a) * 100.0 if a > 0 else 0.0 for a, b in zip(v3s, v4s)]

    fig, ax = plt.subplots(figsize=(11.4, 5.9), dpi=dpi)
    fig.patch.set_facecolor(BG_WHITE)
    _style_clean(ax)

    y = np.arange(len(items))
    colors = []
    for lbl, p in zip(labels, pcts):
        if "平均" in lbl or "総合" in lbl:
            colors.append(BLUE_DARK)
        elif p > 0.05:
            colors.append(BLUE)
        elif p < -0.05:
            colors.append(RED)
        else:
            colors.append(SLATE)

    ax.barh(y, pcts, height=0.60, color=colors, edgecolor="none", zorder=3)
    ax.axvline(0.0, color=INK, linewidth=1.1, zorder=4)
    ax.grid(axis="x", linestyle="--", color=GRID, alpha=0.55, zorder=1)
    ax.set_axisbelow(True)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.6, color=INK)
    for tick, lbl in zip(ax.get_yticklabels(), labels):
        if "平均" in lbl or "総合" in lbl:
            tick.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(-18, 122)
    ax.set_xlabel("v0.3.0 比 相対変化率 (%)", fontsize=10.0, color=BODY, labelpad=6)

    for i, (p, a, b) in enumerate(zip(pcts, v3s, v4s)):
        detail = f"{a:.1f} → {b:.1f}"
        if p > 0.05:
            ax.text(p + 1.8, i, f"+{p:.1f}%  ({detail})", va="center", ha="left", fontsize=8.8, fontweight="bold", color=BLUE_DARK)
        elif p < -0.05:
            # Place negative-bar label cleanly to the right of x=0 so it never collides with the Y-axis!
            ax.text(1.8, i, f"{p:.1f}%  ({detail})", va="center", ha="left", fontsize=8.6, fontweight="bold", color=RED)
        else:
            ax.text(1.8, i, f"±0.0%  ({detail})", va="center", ha="left", fontsize=8.6, color=MUTED)

    fig.suptitle("1. 長文読解スコアの相対変化率 — Lux v0.3.0 → v0.4", x=0.03, y=0.968, ha="left", fontsize=13.2, fontweight="bold", color=INK)
    fig.text(0.03, 0.895, "RTX 5070 Ti (16 GB, BF16) · Qwen/Qwen3.5-4B · 公開 LongBench v1 / v2 + 主流 57 問", ha="left", fontsize=9.2, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.855])
    fig.savefig(out_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    return out_path


def _load_v04_scaling_rows() -> list[dict]:
    """Load v0.4 scaling rows, merging from rows-backup if 1M is actively being re-benchmarked."""
    raw_rows = json.loads((FIG_DIR / "qwen35_5070ti_v04_scaling_raw.json").read_text(encoding="utf-8"))["rows"]
    have = {r["context_label"] for r in raw_rows if r.get("arm", "").startswith("Lux")}
    bak_p = FIG_DIR / "qwen35_5070ti_v04_scaling_rows.json"
    if "1M" not in have and bak_p.exists():
        for r in json.loads(bak_p.read_text(encoding="utf-8")):
            if r.get("context_label") == "1M" and r.get("arm", "").startswith("Lux"):
                raw_rows.append(r)
    return raw_rows


def render_chart_2_speed(out_path: Path, dpi: int = 300) -> Path:
    """Chart 2: Decode & Prefill throughput gain + TTFT reduction % (v0.3.0 -> v0.4)."""
    v03_cg = json.loads((FIG_DIR / "qwen35_5070ti_v03_cudagraph_raw.json").read_text(encoding="utf-8"))["rows"]
    v04_sc = _load_v04_scaling_rows()

    def get_lux(rows: list[dict], lbl: str) -> dict:
        return next(r for r in rows if r["context_label"] == lbl and r["arm"].startswith("Lux"))

    # Panel A: Decode % gain (32K, 512K, 1M)
    dec_labels = ["32K", "512K", "1M"]
    dec_v3 = [get_lux(v03_cg, k)["decode_tok_s"] for k in dec_labels]
    dec_v4 = [get_lux(v04_sc, k)["decode_tok_s"] for k in dec_labels]
    dec_pct = [((b - a) / a) * 100.0 for a, b in zip(dec_v3, dec_v4)]

    # Panel B: Prefill throughput % gain & TTFT % reduction (16K, 64K, 128K, 256K, 512K, 1M)
    pf_labels = ["16K", "64K", "128K", "256K", "512K", "1M"]
    pf_v3_tps = [get_lux(v03_cg, k)["actual_tokens"] / get_lux(v03_cg, k)["ttft_s"] for k in pf_labels]
    pf_v4_tps = [get_lux(v04_sc, k)["actual_tokens"] / get_lux(v04_sc, k)["ttft_s"] for k in pf_labels]
    pf_tps_pct = [((b - a) / a) * 100.0 for a, b in zip(pf_v3_tps, pf_v4_tps)]

    pf_v3_ttft = [get_lux(v03_cg, k)["ttft_s"] for k in pf_labels]
    pf_v4_ttft = [get_lux(v04_sc, k)["ttft_s"] for k in pf_labels]
    ttft_red_pct = [((b - a) / a) * 100.0 for a, b in zip(pf_v3_ttft, pf_v4_ttft)]  # negative = faster

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), dpi=dpi, gridspec_kw={"width_ratios": [1.0, 1.85]})
    fig.patch.set_facecolor(BG_WHITE)

    # Panel A
    _style_clean(ax1)
    x1 = np.arange(len(dec_labels))
    ax1.bar(x1, dec_pct, width=0.52, color=BLUE, zorder=3)
    ax1.axhline(0.0, color=INK, linewidth=0.9, zorder=4)
    ax1.grid(axis="y", linestyle="--", color=GRID, alpha=0.55, zorder=1)
    ax1.set_axisbelow(True)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(dec_labels, fontsize=9.8, color=INK)
    ax1.set_ylim(0, 11.2)
    ax1.set_ylabel("Decode 速度向上率 (%)", fontsize=9.8, color=BODY)
    ax1.set_title("A. CUDAGraph Decode 速度向上", loc="left", fontsize=11.0, fontweight="bold", color=INK, pad=10)
    for i, (p, a, b) in enumerate(zip(dec_pct, dec_v3, dec_v4)):
        ax1.text(i, p + 0.32, f"+{p:.1f}%\n{a:.1f}→{b:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=BLUE_DARK, linespacing=1.18)

    # Panel B: Diverging up (Prefill throughput +%) / down (TTFT -%)
    _style_clean(ax2)
    x2 = np.arange(len(pf_labels))
    ax2.bar(x2, pf_tps_pct, width=0.52, color=BLUE, label="Prefill 実効速度 (+%)", zorder=3)
    ax2.bar(x2, ttft_red_pct, width=0.52, color=TEAL, label="TTFT 待ち時間 (-%)", zorder=3)
    ax2.axhline(0.0, color=INK, linewidth=1.1, zorder=4)
    ax2.grid(axis="y", linestyle="--", color=GRID, alpha=0.55, zorder=1)
    ax2.set_axisbelow(True)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(pf_labels, fontsize=9.8, color=INK)
    ax2.set_ylim(-24.5, 27.5)
    ax2.set_ylabel("v0.3.0 比 変化率 (%)", fontsize=9.8, color=BODY)
    ax2.set_title("B. Prefill 速度向上と TTFT 短縮", loc="left", fontsize=11.0, fontweight="bold", color=INK, pad=10)
    for i, (pt, pr, t3, t4) in enumerate(zip(pf_tps_pct, ttft_red_pct, pf_v3_ttft, pf_v4_ttft)):
        ax2.text(i, pt + 0.8, f"+{pt:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=BLUE_DARK)
        ax2.text(i, pr - 0.9, f"{pr:.1f}%\n({t3:.0f}→{t4:.0f}s)" if t3 >= 10 else f"{pr:.1f}%\n({t3:.1f}→{t4:.1f}s)", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#0f766e", linespacing=1.12)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.985, 0.968), ncol=2, frameon=False, fontsize=9.0)
    fig.suptitle("2. 推論速度の向上率（Decode / Prefill）— Lux v0.3.0 → v0.4", x=0.025, y=0.968, ha="left", fontsize=13.2, fontweight="bold", color=INK)
    fig.text(0.025, 0.892, "RTX 5070 Ti (16 GB, BF16) · Qwen/Qwen3.5-4B · Windows Zero-Triton", ha="left", fontsize=9.2, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.845])
    fig.savefig(out_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    return out_path


def render_chart_3_memory_quality(out_path: Path, dpi: int = 300) -> Path:
    """Chart 3: Memory overhead, Peak VRAM, Zero-Breaker, and CPU test coverage % delta."""
    v03_cg = json.loads((FIG_DIR / "qwen35_5070ti_v03_cudagraph_raw.json").read_text(encoding="utf-8"))["rows"]
    v04_sc = _load_v04_scaling_rows()

    def get_lux(rows: list[dict], lbl: str) -> dict:
        return next(r for r in rows if r["context_label"] == lbl and r["arm"].startswith("Lux"))

    base_gb = 9.08
    v3_512 = get_lux(v03_cg, "512K")["peak_vram_gb"]
    v4_512 = get_lux(v04_sc, "512K")["peak_vram_gb"]
    v3_1m = get_lux(v03_cg, "1M")["peak_vram_gb"]
    v4_1m = get_lux(v04_sc, "1M")["peak_vram_gb"]

    ov3_512, ov4_512 = v3_512 - base_gb, v4_512 - base_gb
    ov3_1m, ov4_1m = v3_1m - base_gb, v4_1m - base_gb

    items = [
        ("512K KV・推論オーバーヘッド", ((ov4_512 - ov3_512) / ov3_512) * 100.0, f"{ov3_512:.2f} → {ov4_512:.2f} GB", TEAL),
        ("1M KV・推論オーバーヘッド", ((ov4_1m - ov3_1m) / ov3_1m) * 100.0, f"{ov3_1m:.2f} → {ov4_1m:.2f} GB", TEAL),
        ("512K Peak VRAM 総量", ((v4_512 - v3_512) / v3_512) * 100.0, f"{v3_512:.2f} → {v4_512:.2f} GB", CYAN),
        ("1M Peak VRAM 総量", ((v4_1m - v3_1m) / v3_1m) * 100.0, f"{v3_1m:.2f} → {v4_1m:.2f} GB", CYAN),
        ("Zero-Breaker 違反率 (575,680 回)", 0.0, "0.0000% 維持 (違反 0 件)", SLATE),
        ("CPU 自動テスト件数 (全 PASS)", ((36.0 - 30.0) / 30.0) * 100.0, "30 → 36 件", BLUE),
    ]

    labels = [it[0] for it in items]
    pcts = [it[1] for it in items]
    details = [it[2] for it in items]
    colors = [it[3] for it in items]

    fig, ax = plt.subplots(figsize=(11.4, 5.1), dpi=dpi)
    fig.patch.set_facecolor(BG_WHITE)
    _style_clean(ax)

    y = np.arange(len(items))
    ax.barh(y, pcts, height=0.58, color=colors, edgecolor="none", zorder=3)
    ax.axvline(0.0, color=INK, linewidth=1.1, zorder=4)
    ax.grid(axis="x", linestyle="--", color=GRID, alpha=0.55, zorder=1)
    ax.set_axisbelow(True)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.6, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(-30, 48)
    ax.set_xlabel("v0.3.0 比 相対変化率 (%)", fontsize=10.0, color=BODY, labelpad=6)

    for i, (p, det, col) in enumerate(zip(pcts, details, colors)):
        if p < -0.05:
            # Place negative-bar label cleanly to the right of x=0 so it never collides with the Y-axis!
            ax.text(1.2, i, f"{p:.1f}%  ({det})", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#0f766e" if col == TEAL else "#0369a1")
        elif p > 0.05:
            ax.text(p + 1.2, i, f"+{p:.1f}%  ({det})", va="center", ha="left", fontsize=8.8, fontweight="bold", color=BLUE_DARK)
        else:
            ax.text(1.2, i, f"±0.0%  ({det})", va="center", ha="left", fontsize=8.6, fontweight="bold", color=MUTED)

    fig.suptitle("3. メモリ・品質保証・テストの変化率 — Lux v0.3.0 → v0.4", x=0.03, y=0.968, ha="left", fontsize=13.2, fontweight="bold", color=INK)
    fig.text(0.03, 0.888, "RTX 5070 Ti (16 GB, BF16) · Qwen/Qwen3.5-4B（ベース重み 9.08 GB 固定・100% 凍結）", ha="left", fontsize=9.2, color=MUTED)
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.84])
    fig.savefig(out_path, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    return out_path


def main() -> None:
    _setup_fonts()
    p1 = render_chart_1_reading(FIG_DIR / "lux_v04_vs_v03_delta_1_reading.png")
    p2 = render_chart_2_speed(FIG_DIR / "lux_v04_vs_v03_delta_2_speed.png")
    p3 = render_chart_3_memory_quality(FIG_DIR / "lux_v04_vs_v03_delta_3_memory_quality.png")
    print(f"[SAVED] {p1}")
    print(f"[SAVED] {p2}")
    print(f"[SAVED] {p3}")


if __name__ == "__main__":
    main()

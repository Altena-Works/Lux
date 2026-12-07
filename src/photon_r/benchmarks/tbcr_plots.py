"""TBCR-paper-inspired 300 DPI horizontal comparison figure renderers.

Faithfully matches the visual design system of TBCR-Research figures
(`figure-8-wikibigedit.png` & `figure-7-wbe-tokens.png`):
- Pure white 300 DPI canvas, `DejaVu Sans` typography
- Palette: Royal Blue `#2563eb`, Sky Blue `#0ea5e9`, Warm Gold `#d9b25f`,
  Slate neutrals (`#64748b`, `#94a3b8`, `#cbd5e1`), Slate-900 text `#0f172a`
- Hidden top & right spines (`#cbd5e1`, 0.8pt), subtle dashed grid (`alpha=0.35`)
- Figure 1 (TBCR Fig. 8 style): Left horizontal `barh` overall score + Right grouped metric breakdown
- Figure 2 (TBCR Fig. 7 style): Wide horizontal `barh` (log or linear) KV footprint / efficiency chart
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")  # Strictly headless CPU rendering

import matplotlib.pyplot as plt
import numpy as np

from photon_r.benchmarks.compare_schema import ComparisonReport

# Exact TBCR paper palette tokens
TBCR_PALETTE = (
    "#2563eb",  # Primary proposed method (PHOTON-R)
    "#0ea5e9",  # Secondary variant (PHOTON-R + Drafter / Broad)
    "#d9b25f",  # Reference / comparator baseline
    "#94a3b8",  # Neutral baseline
    "#64748b",  # Darker slate comparator
    "#cbd5e1",  # Light slate (e.g., Full-KV / OOM ceiling)
)

TEXT_PRIMARY = "#0f172a"
TEXT_SECONDARY = "#334155"
TEXT_MUTED = "#475569"
SPINE_COLOR = "#cbd5e1"
GRID_COLOR = "#94a3b8"


def _apply_tbcr_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_PRIMARY,
        }
    )


def _add_template_watermark(fig: plt.Figure, is_template: bool) -> None:
    if not is_template:
        return
    fig.text(
        0.5,
        0.48,
        "TEMPLATE PREVIEW — NOT MEASURED",
        fontsize=28,
        fontweight="bold",
        color="#ef4444",
        alpha=0.12,
        ha="center",
        va="center",
        rotation=14,
        zorder=100,
    )


def render_tbcr_two_panel_comparison(
    report: ComparisonReport,
    out_path: str | Path,
    *,
    dpi: int = 300,
) -> Path:
    """Render TBCR Fig. 8 style unified two-panel chart (Panel A horizontal barh + Panel B breakdown)."""
    _apply_tbcr_rcparams()
    rows = report.quality_rows
    if not rows:
        raise ValueError("report.quality_rows must be non-empty")

    n_methods = len(rows)
    metrics = list(report.metric_order)
    n_metrics = len(metrics)

    labels_a = [f"{r.name}\n{r.subtitle}" if r.subtitle else r.name for r in rows]
    short_labels = [r.short_label for r in rows]
    colors = [r.color or TBCR_PALETTE[i % len(TBCR_PALETTE)] for i, r in enumerate(rows)]
    score_mat = np.array([[float(r.metrics.get(m, 0.0)) for m in metrics] for r in rows], dtype=np.float64)
    overall = score_mat.mean(axis=1)

    dense = n_metrics >= 8
    fig_h = max(4.6, 1.05 * n_methods + 0.6)
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14.6 if dense else 12.4, fig_h),
        gridspec_kw={"width_ratios": [0.82, 1.58] if dense else [1.05, 1.35]},
    )
    fig.patch.set_facecolor("white")

    # --- Panel A: Overall Mean Score (Horizontal barh, inverted Y-axis) ---
    y = np.arange(n_methods)
    bars = ax1.barh(y, overall, height=0.56, color=colors, edgecolor="none")
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_a, fontsize=9.3, color=TEXT_PRIMARY)
    ax1.set_xlim(0, 118)
    ax1.set_xlabel(report.panel_a_xlabel, fontsize=9.5, color=TEXT_SECONDARY)
    ax1.set_title(report.panel_a_title, loc="left", fontsize=11, fontweight="bold", color=TEXT_PRIMARY, pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, color=GRID_COLOR)
    ax1.set_axisbelow(True)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)

    for bar, val, row in zip(bars, overall, rows):
        tag = f"{val:.1f}% (OOM)" if row.is_oom else f"{val:.1f}%"
        ax1.text(
            val + 1.8,
            bar.get_y() + bar.get_height() / 2.0,
            tag,
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )

    # --- Panel B: Per-Metric Grouped Breakdown ---
    x = np.arange(n_metrics)
    group_width = 0.78 if dense else 0.76
    bar_stride = (0.40 if (dense and n_methods == 2) else (group_width / float(max(1, n_methods))))
    bar_w = (0.33 if (dense and n_methods == 2) else (group_width / float(max(1, n_methods))))
    center_offset = 0.5 * (n_methods - 1)
    for i in range(n_methods):
        offset = (i - center_offset) * bar_stride
        b = ax2.bar(
            x + offset,
            score_mat[i],
            width=bar_w,
            label=short_labels[i],
            color=colors[i],
            edgecolor="none",
        )
        for rect, val in zip(b, score_mat[i]):
            ax2.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + 1.5,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.1 if dense else 7.4,
                color=TEXT_SECONDARY,
            )

    metric_labels = [report.metric_display_names.get(m, m) for m in metrics]
    ax2.set_xticks(x)
    ax2.set_xticklabels(metric_labels, fontsize=8.0 if dense else 9.3, color=TEXT_PRIMARY)
    ax2.set_ylim(0, 126)
    ax2.set_ylabel(report.panel_b_ylabel, fontsize=9.5, color=TEXT_SECONDARY)
    ax2.set_title(
        report.panel_b_title,
        loc="left",
        fontsize=10.5 if dense else 11,
        fontweight="bold",
        color=TEXT_PRIMARY,
        pad=10,
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color=GRID_COLOR)
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=min(2, n_methods),
        frameon=False,
        fontsize=8.3,
    )

    fig.suptitle(
        report.title,
        x=0.02,
        y=0.985,
        ha="left",
        fontsize=12.8,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.text(
        0.02,
        0.922,
        report.subtitle,
        ha="left",
        fontsize=8.6,
        color=TEXT_MUTED,
    )
    _add_template_watermark(fig, report.is_template_preview)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out


def render_tbcr_horizontal_efficiency(
    report: ComparisonReport,
    out_path: str | Path,
    *,
    dpi: int = 300,
) -> Path:
    """Render TBCR Fig. 7 style wide horizontal barh chart (log or linear scale)."""
    _apply_tbcr_rcparams()
    rows = report.efficiency_rows
    if not rows:
        raise ValueError("report.efficiency_rows must be non-empty")

    n_rows = len(rows)
    labels = [f"{r.name}\n{r.detail}" if r.detail else r.name for r in rows]
    values = np.array([float(r.value) for r in rows], dtype=np.float64)
    colors = [r.color or TBCR_PALETTE[i % len(TBCR_PALETTE)] for i, r in enumerate(rows)]

    fig_h = max(4.2, 0.72 * n_rows + 1.45)
    fig, ax = plt.subplots(1, 1, figsize=(12.2, fig_h))
    fig.patch.set_facecolor("white")

    y = np.arange(n_rows)
    bars = ax.barh(y, values, height=0.56, color=colors, edgecolor="none")
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, color=TEXT_PRIMARY)

    max_v = float(np.max(values))
    min_v = float(np.min(values))
    if report.efficiency_log_scale and min_v > 0.0:
        ax.set_xscale("log")
        ax.set_xlim(min_v * 0.45, max_v * 4.2)
        for bar, val, row in zip(bars, values, rows):
            ax.text(
                val * 1.14,
                bar.get_y() + bar.get_height() / 2.0,
                row.value_label,
                va="center",
                ha="left",
                fontsize=9.3,
                fontweight="bold",
                color=TEXT_PRIMARY,
            )
    else:
        ax.set_xlim(0.0, max_v * 1.24)
        for bar, val, row in zip(bars, values, rows):
            ax.text(
                val + max_v * 0.018,
                bar.get_y() + bar.get_height() / 2.0,
                row.value_label,
                va="center",
                ha="left",
                fontsize=9.3,
                fontweight="bold",
                color=TEXT_PRIMARY,
            )

    ax.set_xlabel(report.efficiency_xlabel, fontsize=9.5, color=TEXT_SECONDARY)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color=GRID_COLOR)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.suptitle(
        report.efficiency_title,
        x=0.02,
        y=0.975,
        ha="left",
        fontsize=12.4,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    fig.text(
        0.02,
        0.905,
        report.efficiency_subtitle,
        ha="left",
        fontsize=8.7,
        color=TEXT_MUTED,
    )
    _add_template_watermark(fig, report.is_template_preview)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.86])
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out


def render_all_comparison_figures(
    report: ComparisonReport,
    out_dir: str | Path,
    *,
    prefix: str = "qwen35_vs_photon_r",
    dpi: int = 300,
) -> dict[str, Path]:
    """Render both TBCR-style comparison figures and save JSON metadata into `out_dir`."""
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    outputs["json"] = report.to_json(base / f"{prefix}_report.json")
    outputs["quality_png"] = render_tbcr_two_panel_comparison(
        report, base / f"{prefix}_quality.png", dpi=dpi
    )
    if report.efficiency_rows:
        outputs["efficiency_png"] = render_tbcr_horizontal_efficiency(
            report, base / f"{prefix}_efficiency.png", dpi=dpi
        )
    return outputs

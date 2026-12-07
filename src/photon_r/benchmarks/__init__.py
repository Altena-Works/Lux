"""Benchmarks, TBCR-style comparison plotting, and miniature reference models."""

from photon_r.benchmarks.compare_schema import (
    ComparisonReport,
    EfficiencyBarRow,
    MethodQualityRow,
    build_qwen35_placeholder_template,
)
from photon_r.benchmarks.suite import MiniQwen35Model
from photon_r.benchmarks.tbcr_plots import (
    TBCR_PALETTE,
    render_all_comparison_figures,
    render_tbcr_horizontal_efficiency,
    render_tbcr_two_panel_comparison,
)

__all__ = [
    "MiniQwen35Model",
    "MethodQualityRow",
    "EfficiencyBarRow",
    "ComparisonReport",
    "build_qwen35_placeholder_template",
    "TBCR_PALETTE",
    "render_tbcr_two_panel_comparison",
    "render_tbcr_horizontal_efficiency",
    "render_all_comparison_figures",
]

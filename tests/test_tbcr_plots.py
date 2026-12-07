"""CPU unit tests for TBCR-style horizontal comparison figure renderers & JSON schema."""

from __future__ import annotations

from pathlib import Path
from PIL import Image

from photon_r.benchmarks.compare_schema import (
    ComparisonReport,
    build_qwen35_placeholder_template,
)
from photon_r.benchmarks.tbcr_plots import render_all_comparison_figures
from photon_r.cli import main as cli_main


def test_comparison_report_json_roundtrip_and_png_rendering(tmp_path: Path) -> None:
    template = build_qwen35_placeholder_template()
    assert template.is_template_preview is True

    outputs = render_all_comparison_figures(template, tmp_path, prefix="test_tbcr", dpi=150)
    assert outputs["json"].exists()
    assert outputs["quality_png"].exists()
    assert outputs["efficiency_png"].exists()

    # Reload JSON identically
    reloaded = ComparisonReport.from_json(outputs["json"])
    assert reloaded.title == template.title
    assert len(reloaded.quality_rows) == len(template.quality_rows)
    assert len(reloaded.efficiency_rows) == len(template.efficiency_rows)

    # Verify non-empty valid high-res horizontal aspect ratio PNGs
    with Image.open(outputs["quality_png"]) as img_q:
        w_q, h_q = img_q.size
        assert w_q > h_q * 2.0
    with Image.open(outputs["efficiency_png"]) as img_e:
        w_e, h_e = img_e.size
        assert w_e > h_e * 2.0


def test_cli_plot_demo_template(tmp_path: Path) -> None:
    rc = cli_main(["plot", "--demo-template", "--out-dir", str(tmp_path), "--prefix", "cli_demo", "--dpi", "150"])
    assert rc == 0
    assert (tmp_path / "cli_demo_quality.png").exists()
    assert (tmp_path / "cli_demo_efficiency.png").exists()

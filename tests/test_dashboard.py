"""Tests for the light-mode systematic Lux (PHOTON-R) comparison report & 4-panel scaling figure."""

from __future__ import annotations

import json
from pathlib import Path

from photon_r.benchmarks.dashboard import (
    build_systematic_spec_from_measured,
    render_all_dashboard_artifacts,
)


def test_systematic_light_dashboard_and_scaling_grid(tmp_path: Path) -> None:
    sweep_path = tmp_path / "sweep.json"
    sweep_path.write_text(
        json.dumps(
            {
                "model_id": "Qwen/Qwen3.5-4B",
                "gpu": "NVIDIA GeForce RTX 5070 Ti",
                "arm_metrics": {
                    "orig_full": {"single_needle": 100.0, "multi_needle": 75.0, "multi_hop": 100.0, "global_summary": 100.0},
                    "photon_full": {"single_needle": 100.0, "multi_needle": 75.0, "multi_hop": 100.0, "global_summary": 80.0},
                },
                "scaling_sweep": [
                    {"ctx_target": 16384, "arm": "Original Qwen3.5-4B (Full-KV)", "oom": False, "prompt_tokens": 16463, "ttft_s": 3.92, "decode_tok_s": 20.25, "peak_vram_gb": 10.92, "resident_kv_slots": 16471},
                    {"ctx_target": 16384, "arm": "PHOTON-R + Qwen3.5-4B", "oom": False, "prompt_tokens": 16463, "ttft_s": 5.93, "decode_tok_s": 6.78, "peak_vram_gb": 9.90, "resident_kv_slots": 2261},
                ],
            }
        ),
        encoding="utf-8",
    )
    ul_path = tmp_path / "ul.json"
    ul_path.write_text(
        json.dumps(
            [
                {"context_label": "128K", "actual_tokens": 130964, "arm": "Original Qwen3.5-4B (Full-KV)", "oom": True, "needle_score_pct": 0.0, "peak_vram_gb": 16.0, "resident_kv_slots": 130964, "ttft_s": 0.0, "decode_tok_s": 0.0},
                {"context_label": "128K", "actual_tokens": 130964, "arm": "PHOTON-R + Qwen3.5-4B", "oom": False, "needle_score_pct": 100.0, "peak_vram_gb": 9.91, "resident_kv_slots": 8620, "ttft_s": 49.9, "decode_tok_s": 9.16},
            ]
        ),
        encoding="utf-8",
    )
    spec = build_systematic_spec_from_measured(sweep_json_path=sweep_path, ultralong_json_path=ul_path)
    assert len(spec.sections) == 5
    assert [s.section_id for s in spec.sections] == ["kv", "decode", "ttft", "prefill", "accuracy"]
    outs = render_all_dashboard_artifacts(spec, tmp_path / "out", dpi=120)
    assert outs["html"].exists()
    html_text = outs["html"].read_text(encoding="utf-8")
    assert "#ffffff" in html_text
    assert "Lux (PHOTON-R)" in html_text
    assert outs["scaling_png"].exists() and outs["scaling_png"].stat().st_size > 10_000

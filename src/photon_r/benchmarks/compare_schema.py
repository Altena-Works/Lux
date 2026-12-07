"""Typed JSON schema for comparing Original Qwen vs PHOTON-R variants (no measurement execution)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path


@dataclass(frozen=True)
class MethodQualityRow:
    """One row in Panel A (Overall horizontal bar) and Panel B (per-metric breakdown)."""

    name: str  # Main display name, e.g., "PHOTON-R + Qwen3.5-4B"
    subtitle: str  # Second line in Panel A y-label, e.g., "(Local, 2.1 GB KV @ 128K)"
    short_label: str  # Legend label in Panel B
    metrics: dict[str, float]  # metric_key -> score in [0, 100]
    color: str | None = None  # Optional override; defaults to TBCR palette by rank/role
    is_oom: bool = False  # If True, marks OOM clearly on the chart

    @property
    def overall_mean(self) -> float:
        if not self.metrics:
            return 0.0
        return float(sum(self.metrics.values()) / len(self.metrics))


@dataclass(frozen=True)
class EfficiencyBarRow:
    """One horizontal bar row in TBCR Fig. 7 style wide horizontal efficiency chart."""

    name: str  # Top line of y-axis label
    detail: str  # Bracketed second line, e.g., "[98.2% Needle | 0.0% Breaker]"
    value: float  # Positive numeric value (e.g., KV MB, Resident KV tokens, or tok/s)
    value_label: str  # Exact bold label on bar tip, e.g., "1.42 GB" or "128,000 tok (OOM)"
    color: str | None = None


@dataclass(frozen=True)
class ComparisonReport:
    """Complete serializable payload consumed by TBCR-style figure renderers."""

    title: str
    subtitle: str
    panel_a_title: str
    panel_a_xlabel: str
    panel_b_title: str
    panel_b_ylabel: str
    metric_order: tuple[str, ...]
    metric_display_names: dict[str, str]
    quality_rows: tuple[MethodQualityRow, ...]
    efficiency_title: str
    efficiency_subtitle: str
    efficiency_xlabel: str
    efficiency_log_scale: bool = True
    efficiency_rows: tuple[EfficiencyBarRow, ...] = field(default_factory=tuple)
    is_template_preview: bool = False  # Marks unmeasured template previews explicitly

    def to_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def from_json(cls, path: str | Path) -> ComparisonReport:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            title=raw["title"],
            subtitle=raw["subtitle"],
            panel_a_title=raw["panel_a_title"],
            panel_a_xlabel=raw["panel_a_xlabel"],
            panel_b_title=raw["panel_b_title"],
            panel_b_ylabel=raw["panel_b_ylabel"],
            metric_order=tuple(raw["metric_order"]),
            metric_display_names=dict(raw["metric_display_names"]),
            quality_rows=tuple(MethodQualityRow(**r) for r in raw["quality_rows"]),
            efficiency_title=raw["efficiency_title"],
            efficiency_subtitle=raw["efficiency_subtitle"],
            efficiency_xlabel=raw["efficiency_xlabel"],
            efficiency_log_scale=bool(raw.get("efficiency_log_scale", True)),
            efficiency_rows=tuple(EfficiencyBarRow(**r) for r in raw.get("efficiency_rows", [])),
            is_template_preview=bool(raw.get("is_template_preview", False)),
        )


def build_qwen35_placeholder_template() -> ComparisonReport:
    """Build a clearly marked DRY-RUN layout template (dummy numbers, NOT real measurements)."""
    return ComparisonReport(
        title="Qwen3.5-4B Long-Context (128K): PHOTON-R vs. Original Full-KV [TEMPLATE]",
        subtitle=(
            "DRY-RUN LAYOUT TEMPLATE (unmeasured placeholder values). "
            "Overall = unweighted mean of Single Needle, Multi-Needle, Multi-Hop State, and Global Summary."
        ),
        panel_a_title="A. Overall Long-Context Retention Score",
        panel_a_xlabel="Overall Mean Score (%)",
        panel_b_title="B. Metric Breakdown (128K Context, RTX 5070 Ti 16 GB)",
        panel_b_ylabel="Accuracy / Coverage (%)",
        metric_order=("single_needle", "multi_needle", "multi_hop", "global_summary"),
        metric_display_names={
            "single_needle": "Single\nNeedle",
            "multi_needle": "Multi-\nNeedle",
            "multi_hop": "Multi-Hop\nState",
            "global_summary": "Global\nSummary",
        },
        quality_rows=(
            MethodQualityRow(
                name="PHOTON-R + Qwen3.5-4B",
                subtitle="(Dual-Slot + Engram, 1.8 GB KV)",
                short_label="PHOTON-R (Full)",
                metrics={"single_needle": 98.0, "multi_needle": 94.0, "multi_hop": 91.0, "global_summary": 90.0},
                color="#2563eb",
            ),
            MethodQualityRow(
                name="PHOTON-R + Phrase Drafter",
                subtitle="(Lossless Speculative, 1.8 GB KV)",
                short_label="PHOTON-R + Drafter",
                metrics={"single_needle": 98.0, "multi_needle": 94.0, "multi_hop": 91.0, "global_summary": 90.0},
                color="#0ea5e9",
            ),
            MethodQualityRow(
                name="Naive 1/16 KV Compression",
                subtitle="(No DC-Strip / No Engram)",
                short_label="Naive 1/16 KV",
                metrics={"single_needle": 74.0, "multi_needle": 52.0, "multi_hop": 46.0, "global_summary": 61.0},
                color="#d9b25f",
            ),
            MethodQualityRow(
                name="Original Qwen3.5-4B (Full-KV)",
                subtitle="(Baseline, Truncated / OOM @ 128K)",
                short_label="Original Qwen3.5-4B",
                metrics={"single_needle": 99.0, "multi_needle": 96.0, "multi_hop": 93.0, "global_summary": 92.0},
                color="#94a3b8",
            ),
        ),
        efficiency_title="Qwen3.5-4B (128K Context): Active GPU KV Footprint Across Memory Regimes [TEMPLATE]",
        efficiency_subtitle=(
            "DRY-RUN LAYOUT TEMPLATE (placeholder numbers): "
            "PHOTON-R keeps GPU KV resident slots ~12x-16x smaller than Full-KV on RTX 5070 Ti (16 GB)."
        ),
        efficiency_xlabel="Effective Resident KV Slots per Layer (log scale, 128K Context)",
        efficiency_log_scale=True,
        efficiency_rows=(
            EfficiencyBarRow(
                name="PHOTON-R (Tier-2 1/16 + Ragged Promote)",
                detail="[0.0% Breaker | Dual-Path Engram | Placeholder]",
                value=8_192.0,
                value_label="8,192 slots",
                color="#2563eb",
            ),
            EfficiencyBarRow(
                name="PHOTON-R (Global Summary Tier-1 Broad)",
                detail="[KKT Water-Filling Broad Coverage | Placeholder]",
                value=16_384.0,
                value_label="16,384 slots",
                color="#0ea5e9",
            ),
            EfficiencyBarRow(
                name="Naive 1/16 Static Compression",
                detail="[No Dynamic Restore | Placeholder]",
                value=8_192.0,
                value_label="8,192 slots",
                color="#d9b25f",
            ),
            EfficiencyBarRow(
                name="Sliding Window (32K Truncated)",
                detail="[Drops 75% of 128K Prompt | Placeholder]",
                value=32_768.0,
                value_label="32,768 slots",
                color="#64748b",
            ),
            EfficiencyBarRow(
                name="Original Qwen3.5-4B (Full-KV 128K)",
                detail="[8 Full-Attn Layers, 4 KV Heads x 256d | Placeholder]",
                value=131_072.0,
                value_label="131,072 slots",
                color="#cbd5e1",
            ),
        ),
        is_template_preview=True,
    )

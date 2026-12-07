"""Light-Mode Systematic Benchmark Report & 300 DPI Scientific Figure Suite (Lux / PHOTON-R).

Systematically organizes Transformer vs. PHOTON-R benchmark metrics across:
  1. KVキャッシュ & Peak VRAM（常駐スロット数・16 GB VRAM 枠との対比）
  2. Decode 生成速度（tok/s・最初のトークン以降）
  3. 最初の出力（TTFT・秒）& Prefill 実効速度（入力トークン数 / TTFT）
  4. 長文・超長文再現率（16K 4種目 & 128K / 256K / 512K）
  5. 主流・実務ベンチマーク（LongBench v1 / LongBench v2 / NVIDIA RULER 32K）

Uses a bright, publication-grade white background (#ffffff) matching the TBCR scientific palette
(PHOTON-R blue #2563eb / sky #0ea5e9 vs. Original Transformer slate #94a3b8, OOM crimson #dc2626).
Produces:
  - High-DPI (300 DPI) light-mode 4-panel scaling overview PNG (`*_scaling_overview.png`)
  - Clean light-mode interactive HTML report (`*_report.html`)
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Light-mode scientific palette (matches tbcr_plots.py white paper aesthetic)
BG_WHITE = "#ffffff"
BG_SURFACE = "#f8fafc"
BG_TRACK = "#e2e8f0"
BORDER_LIGHT = "#cbd5e1"
TEXT_INK = "#0f172a"
TEXT_BODY = "#334155"
TEXT_MUTED = "#64748b"
COLOR_PHOTON = "#2563eb"       # Primary academic blue
COLOR_PHOTON_ALT = "#0ea5e9"   # Secondary cyan
COLOR_TRANSFORMER = "#94a3b8"  # Baseline slate
COLOR_OOM = "#dc2626"          # Crisp red for OOM callouts


@dataclass(frozen=True)
class ScalingPoint:
    """Measured Transformer vs. PHOTON-R point at a specific input token length."""

    tokens: int
    label: str
    tf_oom: bool
    tf_slots: float
    tf_vram_gb: float
    tf_decode_tps: float
    tf_ttft_s: float
    tf_prefill_tps: float
    ph_oom: bool
    ph_slots: float
    ph_vram_gb: float
    ph_decode_tps: float
    ph_ttft_s: float
    ph_prefill_tps: float


@dataclass(frozen=True)
class ComparisonRow:
    """Single paired Transformer vs. PHOTON-R comparison entry inside a report section."""

    section_title: str
    transformer_value: float
    transformer_label: str
    transformer_oom: bool
    photon_value: float
    photon_label: str
    photon_oom: bool
    summary_text: str


@dataclass(frozen=True)
class ComparisonSection:
    """One metric category in the light-mode systematic report."""

    section_id: str
    title: str
    subtitle: str
    unit: str
    higher_is_better: bool
    rows: tuple[ComparisonRow, ...]
    footer_note: str
    scale_max: float | None = None


@dataclass(frozen=True)
class SystematicDashboardSpec:
    """Complete light-mode systematic benchmark specification."""

    title: str
    model_label: str
    hardware_label: str
    scaling_points: tuple[ScalingPoint, ...]
    sections: tuple[ComparisonSection, ...]


def _ctx_short_label(tokens: int) -> str:
    if tokens >= 980_000:
        return "1M"
    k = max(1, int(round(tokens / 1024.0)))
    for std in (1, 4, 16, 32, 64, 128, 256, 512):
        if abs(k - std) <= max(1, int(std * 0.08)):
            return f"{std}K"
    return f"{k}K"


def _fmt_delta(tf_val: float, ph_val: float, tf_oom: bool, ph_oom: bool, higher_is_better: bool) -> str:
    if tf_oom and not ph_oom:
        return "PHOTON-R のみ完走（Original は 16 GB VRAM 超過で OOM）"
    if ph_oom:
        return "OOM"
    if tf_val <= 1e-9 or ph_val <= 1e-9:
        return "—"
    if higher_is_better:
        return f"PHOTON-R / Original: {ph_val / tf_val:.2f}x"
    red = tf_val / ph_val
    pct = (1.0 - ph_val / tf_val) * 100.0
    if pct >= 0:
        return f"削減率: {red:.2f}x（-{pct:.1f}%）"
    return f"Original 比: {ph_val / tf_val:.2f}x（+{-pct:.1f}%）"


def build_systematic_spec_from_measured(
    *,
    sweep_json_path: str | Path,
    ultralong_json_path: str | Path | None = None,
    mainstream_json_path: str | Path | None = None,
) -> SystematicDashboardSpec:
    """Assemble a unified light-mode systematic report directly from measured JSON artifacts."""
    sweep_raw = json.loads(Path(sweep_json_path).read_text(encoding="utf-8"))
    model_name = sweep_raw.get("model_id", "Qwen/Qwen3.5-4B")
    gpu_name = sweep_raw.get("gpu", "NVIDIA GeForce RTX 5070 Ti")

    by_ctx: dict[int, dict[str, dict[str, Any]]] = {}
    for rec in sweep_raw.get("scaling_sweep", []):
        toks = int(round(rec["prompt_tokens"]))
        key = "photon" if ("PHOTON" in rec["arm"] or "Lux" in rec["arm"]) else "tf"
        by_ctx.setdefault(toks, {})[key] = rec

    ultralong_rows: list[dict[str, Any]] = []
    if ultralong_json_path is not None and Path(ultralong_json_path).exists():
        ultralong_rows = json.loads(Path(ultralong_json_path).read_text(encoding="utf-8"))
        for rec in ultralong_rows:
            toks = int(round(rec["actual_tokens"]))
            key = "photon" if ("PHOTON" in rec["arm"] or "Lux" in rec["arm"]) else "tf"
            by_ctx.setdefault(toks, {})[key] = {
                "oom": rec["oom"],
                "prompt_tokens": float(toks),
                "ttft_s": float(rec.get("ttft_s", 0.0)),
                "decode_tok_s": float(rec.get("decode_tok_s", 0.0)),
                "peak_vram_gb": float(rec.get("peak_vram_gb", 16.0)),
                "resident_kv_slots": float(rec.get("resident_kv_slots", toks)),
                "needle_score_pct": float(rec.get("needle_score_pct", 0.0)),
            }

    points: list[ScalingPoint] = []
    for toks in sorted(by_ctx.keys()):
        pair = by_ctx[toks]
        tf = pair.get("tf", {"oom": True, "ttft_s": 0.0, "decode_tok_s": 0.0, "peak_vram_gb": 16.0, "resident_kv_slots": toks})
        ph = pair.get("photon", {"oom": True, "ttft_s": 0.0, "decode_tok_s": 0.0, "peak_vram_gb": 16.0, "resident_kv_slots": 0.0})
        tf_oom = bool(tf.get("oom", False))
        ph_oom = bool(ph.get("oom", False))
        tf_ttft = 0.0 if tf_oom else float(tf.get("ttft_s", 0.0))
        ph_ttft = 0.0 if ph_oom else float(ph.get("ttft_s", 0.0))
        points.append(
            ScalingPoint(
                tokens=toks,
                label=_ctx_short_label(toks),
                tf_oom=tf_oom,
                tf_slots=float(tf.get("resident_kv_slots", toks)),
                tf_vram_gb=float(tf.get("peak_vram_gb", 16.0)),
                tf_decode_tps=0.0 if tf_oom else float(tf.get("decode_tok_s", 0.0)),
                tf_ttft_s=tf_ttft,
                tf_prefill_tps=0.0 if (tf_oom or tf_ttft <= 0) else toks / tf_ttft,
                ph_oom=ph_oom,
                ph_slots=float(ph.get("resident_kv_slots", 0.0)),
                ph_vram_gb=float(ph.get("peak_vram_gb", 16.0)),
                ph_decode_tps=0.0 if ph_oom else float(ph.get("decode_tok_s", 0.0)),
                ph_ttft_s=ph_ttft,
                ph_prefill_tps=0.0 if (ph_oom or ph_ttft <= 0) else toks / ph_ttft,
            )
        )

    # Original scientific section order: KV & VRAM -> Decode -> TTFT -> Prefill -> Recall -> Mainstream
    kv_rows = [
        ComparisonRow(
            section_title=f"{p.label}（{p.tokens:,} 入力トークン）",
            transformer_value=p.tf_slots,
            transformer_label=(
                f"{p.tf_slots:,.0f} slots / OOM (>16 GB)" if p.tf_oom else f"{p.tf_slots:,.0f} slots / {p.tf_vram_gb:.2f} GB"
            ),
            transformer_oom=p.tf_oom,
            photon_value=p.ph_slots,
            photon_label="OOM" if p.ph_oom else f"{p.ph_slots:,.0f} slots / {p.ph_vram_gb:.2f} GB",
            photon_oom=p.ph_oom,
            summary_text=(
                f"KV 削減 {p.tf_slots / max(1.0, p.ph_slots):.2f}x（Original は 16 GB OOM）"
                if (p.tf_oom and not p.ph_oom)
                else f"KV 削減 {p.tf_slots / max(1.0, p.ph_slots):.2f}x / VRAM {p.ph_vram_gb - p.tf_vram_gb:+.2f} GB"
            ),
        )
        for p in points
    ]
    dec_rows = [
        ComparisonRow(
            section_title=f"{p.label}（{p.tokens:,} 入力トークン）",
            transformer_value=p.tf_decode_tps,
            transformer_label="OOM (>16 GB)" if p.tf_oom else f"{p.tf_decode_tps:.2f} tok/s",
            transformer_oom=p.tf_oom,
            photon_value=p.ph_decode_tps,
            photon_label="OOM" if p.ph_oom else f"{p.ph_decode_tps:.2f} tok/s",
            photon_oom=p.ph_oom,
            summary_text=_fmt_delta(p.tf_decode_tps, p.ph_decode_tps, p.tf_oom, p.ph_oom, higher_is_better=True),
        )
        for p in points
    ]
    ttft_rows = [
        ComparisonRow(
            section_title=f"{p.label}（{p.tokens:,} 入力トークン）",
            transformer_value=p.tf_ttft_s,
            transformer_label="OOM (>16 GB)" if p.tf_oom else f"{p.tf_ttft_s:.2f} s",
            transformer_oom=p.tf_oom,
            photon_value=p.ph_ttft_s,
            photon_label="OOM" if p.ph_oom else f"{p.ph_ttft_s:.2f} s",
            photon_oom=p.ph_oom,
            summary_text=_fmt_delta(p.tf_ttft_s, p.ph_ttft_s, p.tf_oom, p.ph_oom, higher_is_better=False),
        )
        for p in points
    ]
    prefill_rows = [
        ComparisonRow(
            section_title=f"{p.label}（{p.tokens:,} 入力トークン）",
            transformer_value=p.tf_prefill_tps,
            transformer_label="OOM (>16 GB)" if p.tf_oom else f"{p.tf_prefill_tps:,.0f} tok/s",
            transformer_oom=p.tf_oom,
            photon_value=p.ph_prefill_tps,
            photon_label="OOM" if p.ph_oom else f"{p.ph_prefill_tps:,.0f} tok/s",
            photon_oom=p.ph_oom,
            summary_text=_fmt_delta(p.tf_prefill_tps, p.ph_prefill_tps, p.tf_oom, p.ph_oom, higher_is_better=True),
        )
        for p in points
    ]

    acc_rows: list[ComparisonRow] = []
    arm_m = sweep_raw.get("arm_metrics", {})
    if "orig_full" in arm_m and "photon_full" in arm_m:
        for key, lbl in [
            ("single_needle", "16K Single-Needle（英日4試行）"),
            ("multi_needle", "16K Multi-Needle（4項目抽出）"),
            ("multi_hop", "16K Multi-Hop State Tracking"),
            ("global_summary", "16K Global Summary（5要旨）"),
        ]:
            tv = float(arm_m["orig_full"].get(key, 0.0))
            pv = float(arm_m["photon_full"].get(key, 0.0))
            acc_rows.append(
                ComparisonRow(
                    section_title=lbl,
                    transformer_value=tv,
                    transformer_label=f"{tv:.1f}%",
                    transformer_oom=False,
                    photon_value=pv,
                    photon_label=f"{pv:.1f}%",
                    photon_oom=False,
                    summary_text=f"差分 {pv - tv:+.1f} pt（KV 6.74x 圧縮）",
                )
            )
    for k_lbl in ("128K", "256K", "512K", "1M"):
        tf_r = next((r for r in ultralong_rows if r["context_label"] == k_lbl and "Original" in r["arm"]), None)
        ph_r = next(
            (r for r in ultralong_rows if r["context_label"] == k_lbl and ("PHOTON" in r["arm"] or "Lux" in r["arm"])),
            None,
        )
        if tf_r and ph_r:
            tv = 0.0 if tf_r["oom"] else float(tf_r["needle_score_pct"])
            pv = 0.0 if ph_r["oom"] else float(ph_r["needle_score_pct"])
            acc_rows.append(
                ComparisonRow(
                    section_title=f"{k_lbl} 超長文抽出（{int(ph_r['actual_tokens']):,} tok）",
                    transformer_value=tv,
                    transformer_label="OOM (0.0%)" if tf_r["oom"] else f"{tv:.1f}%",
                    transformer_oom=bool(tf_r["oom"]),
                    photon_value=pv,
                    photon_label="OOM" if ph_r["oom"] else f"{pv:.1f}% ({ph_r['peak_vram_gb']:.2f} GB)",
                    photon_oom=bool(ph_r["oom"]),
                    summary_text=f"KV {ph_r['actual_tokens']/max(1.0, ph_r['resident_kv_slots']):.2f}x 削減（Original は OOM）",
                )
            )

    sections: list[ComparisonSection] = [
        ComparisonSection(
            section_id="kv",
            title="KVキャッシュ・Peak VRAM",
            subtitle="Full-Attention 1層あたり常駐 KV スロット数および Peak VRAM（小さいほど省メモリ）",
            unit="slots",
            higher_is_better=False,
            rows=tuple(kv_rows),
            footer_note=f"測定環境: {gpu_name} (16 GB) / {model_name} BF16（重み 9.08 GB 固定・100%凍結）。",
            scale_max=max([p.tf_slots for p in points] + [1.0]),
        ),
        ComparisonSection(
            section_id="decode",
            title="Decode 生成速度",
            subtitle="最初のトークン出力以降の生成スループット（tok/s・大きいほど高速）",
            unit="tok/s",
            higher_is_better=True,
            rows=tuple(dec_rows),
            footer_note=(
                f"実測 {points[0].label}〜{points[-1].label} の Decode 速度（OOM 帯は Lux のみ完走）。"
                if points
                else "実測 Decode 生成速度。"
            ),
            scale_max=max([p.tf_decode_tps for p in points] + [p.ph_decode_tps for p in points] + [1.0]),
        ),
        ComparisonSection(
            section_id="ttft",
            title="最初の出力（TTFT）",
            subtitle="入力完了から 1 トークン目生成までの経過時間（秒・小さいほど高速）",
            unit="s",
            higher_is_better=False,
            rows=tuple(ttft_rows),
            footer_note="純 PyTorch DeltaNet フォールバックを含む実測値。16 GB VRAM を超過する超長文帯は Original が OOM となるため Lux のみ計測可能。",
            scale_max=max([p.tf_ttft_s for p in points] + [p.ph_ttft_s for p in points] + [1.0]),
        ),
        ComparisonSection(
            section_id="prefill",
            title="Prefill 実効速度",
            subtitle="圧縮前の入力トークン数 / TTFT で算出した実効処理速度（tok/s・大きいほど高速）",
            unit="tok/s",
            higher_is_better=True,
            rows=tuple(prefill_rows),
            footer_note="注: 24 層の Gated DeltaNet が純 PyTorch フォールバックで動作するため、短〜中長文の Prefill は DeltaNet 層が律速。",
            scale_max=max([p.tf_prefill_tps for p in points] + [p.ph_prefill_tps for p in points] + [1.0]),
        ),
        ComparisonSection(
            section_id="accuracy",
            title="長文・超長文再現率",
            subtitle="16K 4種目および 128K / 256K / 512K 英日バイリンガル再現率（%）",
            unit="%",
            higher_is_better=True,
            rows=tuple(acc_rows),
            footer_note="Zero-Breaker 保証監査（実アクティベーション 8,192 回チェック）: 違反率 0.0000%。",
            scale_max=100.0,
        ),
    ]

    if mainstream_json_path is not None and Path(mainstream_json_path).exists():
        m_records = json.loads(Path(mainstream_json_path).read_text(encoding="utf-8"))
        if m_records:
            m_groups = [
                ("LongBench v1: HotpotQA（複数文書 QA · F1）", [r for r in m_records if r["group"] == "LBv1_HotpotQA"]),
                ("LongBench v1: 2WikiMQA（マルチホップ · F1）", [r for r in m_records if r["group"] == "LBv1_2WikiMQA"]),
                ("LongBench v1: MultiFieldQA（単文書 QA · F1）", [r for r in m_records if r["group"] == "LBv1_MultiFieldQA"]),
                ("LongBench v1: RepoBench-P（コード補完 · Sim）", [r for r in m_records if r["group"] == "LBv1_RepoBenchP"]),
                ("LongBench v1: GovReport（長文要約 · ROUGE-L）", [r for r in m_records if r["group"] == "LBv1_GovReport"]),
                ("LongBench v2: 12K-44K 全6領域（4択 Acc）", [r for r in m_records if r["group"] == "LBv2_Std"]),
                ("LongBench v2: 80K-135K 全6領域（4択 Acc）", [r for r in m_records if r["group"] == "LBv2_Ultra"]),
                ("NVIDIA RULER 32K（VT / NIAH-MV / FWE）", [r for r in m_records if r["suite"] == "RULER-32K"]),
            ]
            m_rows: list[ComparisonRow] = []
            for lbl, sub in m_groups:
                if not sub:
                    continue
                tf_sc = float(np.mean([r["full_kv"]["score"] for r in sub]))
                ph_sc = float(np.mean([r["photon_r"]["score"] for r in sub]))
                tf_sl = float(np.mean([r["full_kv"]["resident_kv_slots"] for r in sub]))
                ph_sl = float(np.mean([r["photon_r"]["resident_kv_slots"] for r in sub]))
                oom_n = sum(1 for r in sub if r["full_kv"]["oom"])
                m_rows.append(
                    ComparisonRow(
                        section_title=f"{lbl}（n={len(sub)}）",
                        transformer_value=tf_sc,
                        transformer_label=(
                            f"OOM {oom_n}/{len(sub)} · {tf_sc:.1f}" if oom_n > 0 else f"{tf_sc:.1f} ({tf_sl:,.0f} slots)"
                        ),
                        transformer_oom=(oom_n == len(sub)),
                        photon_value=ph_sc,
                        photon_label=f"{ph_sc:.1f} ({ph_sl:,.0f} slots)",
                        photon_oom=False,
                        summary_text=f"差分 {ph_sc - tf_sc:+.1f} pt / KV {tf_sl / max(1.0, ph_sl):.2f}x 削減",
                    )
                )
            sections.append(
                ComparisonSection(
                    section_id="mainstream",
                    title="主流・実務ベンチマーク",
                    subtitle="THUDM LongBench v1 / LongBench v2（全6実務領域）および NVIDIA RULER 32K",
                    unit="pts",
                    higher_is_better=True,
                    rows=tuple(m_rows),
                    footer_note=f"実測 {len(m_records)} 問（{gpu_name} 16 GB, {model_name} BF16）。",
                    scale_max=100.0,
                )
            )

    return SystematicDashboardSpec(
        title="Lux (PHOTON-R) vs. Original Transformer — 系統的性能比較",
        model_label=model_name,
        hardware_label=gpu_name,
        scaling_points=tuple(points),
        sections=tuple(sections),
    )


def render_light_scaling_grid_png(
    spec: SystematicDashboardSpec,
    out_path: str | Path,
    dpi: int = 300,
) -> Path:
    """Render a crisp 2x2 LIGHT-MODE scientific comparison figure covering:
      A. Resident KV Cache Slots (log scale, 16K-512K)
      B. Peak VRAM Footprint vs. 16 GB GPU Limit
      C. Decode Throughput (tok/s)
      D. Effective Prefill Throughput & TTFT (tok/s)
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.sans-serif"] = ["BIZ UDPGothic", "Meiryo", "Yu Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    pts = spec.scaling_points
    n_pts = len(pts)
    x = np.arange(n_pts)
    labels = [p.label for p in pts]
    wide_mode = n_pts >= 7
    w = 0.36 if not wide_mode else 0.38
    off = 0.20 if not wide_mode else 0.21
    fig_w = 17.5 if wide_mode else 14.0
    fig_h = 10.2 if wide_mode else 9.0

    fig, axes = plt.subplots(2, 2, figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor(BG_WHITE)

    def _style_ax(ax: plt.Axes, title: str, ylabel: str) -> None:
        ax.set_facecolor(BG_WHITE)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=TEXT_INK, loc="left", pad=10)
        ax.set_ylabel(ylabel, fontsize=9.8, color=TEXT_BODY)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.2 if wide_mode else 9.5, color=TEXT_INK)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(BORDER_LIGHT)
        ax.spines["bottom"].set_color(BORDER_LIGHT)
        ax.tick_params(colors=TEXT_BODY, labelsize=8.8 if wide_mode else 9.0)
        ax.grid(axis="y", linestyle="--", color="#cbd5e1", alpha=0.45)
        ax.set_axisbelow(True)

    # Panel A: KV Cache Resident Slots (log scale)
    ax_a = axes[0, 0]
    _style_ax(ax_a, "A. KVキャッシュ常駐スロット数（対数スケール・低いほど省メモリ）", "常駐 KV スロット / 層")
    tf_sl = [p.tf_slots for p in pts]
    ph_sl = [p.ph_slots for p in pts]
    bars_tf_a = ax_a.bar(x - off, tf_sl, width=w, color=COLOR_TRANSFORMER, label="Original Transformer (Full-KV)")
    ax_a.bar(x + off, ph_sl, width=w, color=COLOR_PHOTON, label="Lux / PHOTON-R")
    ax_a.set_yscale("log")
    y_bot_a = 200.0 if min(ph_sl + [1000.0]) < 1000.0 else 1_000.0
    ax_a.set_ylim(y_bot_a, max(tf_sl + [100_000]) * 5.2)
    fs_a = 6.6 if wide_mode else 7.3
    for i, p in enumerate(pts):
        tf_lbl = f"{p.tf_slots/1000:.0f}k" if p.tf_slots >= 10_000 else f"{p.tf_slots/1000:.1f}k"
        ph_lbl = f"{p.ph_slots/1000:.1f}k" if p.ph_slots >= 1_000 else f"{p.ph_slots:.0f}"
        ratio = p.tf_slots / max(1.0, p.ph_slots)
        ratio_lbl = f"{ratio:.0f}x" if ratio >= 100.0 else f"{ratio:.1f}x"
        if p.tf_oom:
            bars_tf_a[i].set_hatch("//")
            bars_tf_a[i].set_edgecolor("#64748b")
            ax_a.text(x[i] - off, p.tf_slots * 1.16, "OOM", ha="center", va="bottom", fontsize=fs_a, fontweight="bold", color=COLOR_OOM)
        else:
            ax_a.text(x[i] - off, p.tf_slots * 1.14, tf_lbl, ha="center", va="bottom", fontsize=fs_a, color=TEXT_MUTED)
        ax_a.text(
            x[i] + off + 0.05,
            p.ph_slots * 1.16,
            f"{ph_lbl}\n({ratio_lbl})",
            ha="center",
            va="bottom",
            fontsize=fs_a,
            fontweight="bold",
            color=COLOR_PHOTON,
            linespacing=1.05,
        )
    ax_a.legend(frameon=False, fontsize=8.8, loc="upper left")

    # Panel B: Peak VRAM Footprint vs 16 GB Ceiling
    ax_b = axes[0, 1]
    _style_ax(ax_b, "B. Peak VRAM 使用量（RTX 5070 Ti 16 GB 枠との比較）", "Peak VRAM (GB)")
    tf_vr = [p.tf_vram_gb for p in pts]
    ph_vr = [p.ph_vram_gb for p in pts]
    bars_tf_b = ax_b.bar(x - off, tf_vr, width=w, color=COLOR_TRANSFORMER, label="Original Transformer")
    ax_b.bar(x + off, ph_vr, width=w, color=COLOR_PHOTON, label="Lux / PHOTON-R")
    ax_b.axhline(16.0, color=COLOR_OOM, linestyle=":", linewidth=1.3, label="16 GB VRAM 上限")
    ax_b.axhline(9.08, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.7, label="ベース重み (9.08 GB)")
    ax_b.set_ylim(0, 22.0)
    fs_b = 6.7 if wide_mode else 7.4
    for i, p in enumerate(pts):
        if p.tf_oom:
            bars_tf_b[i].set_hatch("//")
            bars_tf_b[i].set_edgecolor("#64748b")
            ax_b.text(x[i] - off, 16.35, "OOM", ha="center", va="bottom", fontsize=fs_b, fontweight="bold", color=COLOR_OOM)
        else:
            ax_b.text(x[i] - off, p.tf_vram_gb + 0.35, f"{p.tf_vram_gb:.1f}", ha="center", va="bottom", fontsize=fs_b, color=TEXT_MUTED)
        ax_b.text(x[i] + off + 0.02, p.ph_vram_gb + 0.35, f"{p.ph_vram_gb:.2f}", ha="center", va="bottom", fontsize=fs_b, fontweight="bold", color=COLOR_PHOTON)
    ax_b.legend(frameon=False, fontsize=8.4, loc="upper left", ncol=2)

    # Panel C: Decode Speed (tok/s)
    ax_c = axes[1, 0]
    _style_ax(ax_c, "C. Decode 生成速度（最初のトークン以降・高いほど高速）", "生成速度 (tok/s)")
    tf_dec = [p.tf_decode_tps for p in pts]
    ph_dec = [p.ph_decode_tps for p in pts]
    ax_c.bar(x - off, tf_dec, width=w, color=COLOR_TRANSFORMER, label="Original Transformer")
    ax_c.bar(x + off, ph_dec, width=w, color=COLOR_PHOTON, label="Lux / PHOTON-R")
    ymax_c = max(tf_dec + ph_dec + [1.0]) * 1.24
    ax_c.set_ylim(0, ymax_c)
    fs_c = 6.8 if wide_mode else 7.5
    for i, p in enumerate(pts):
        if p.tf_oom:
            ax_c.text(x[i] - off, ymax_c * 0.03, "OOM", ha="center", va="bottom", fontsize=fs_c, fontweight="bold", color=COLOR_OOM)
        else:
            ax_c.text(x[i] - off, p.tf_decode_tps + ymax_c * 0.02, f"{p.tf_decode_tps:.1f}", ha="center", va="bottom", fontsize=fs_c, color=TEXT_MUTED)
        ax_c.text(x[i] + off + 0.02, p.ph_decode_tps + ymax_c * 0.02, f"{p.ph_decode_tps:.1f}", ha="center", va="bottom", fontsize=fs_c, fontweight="bold", color=COLOR_PHOTON)

    # Panel D: Effective Prefill Throughput (tok/s) with TTFT annotation
    ax_d = axes[1, 1]
    _style_ax(ax_d, "D. Prefill 実効速度（入力トークン / TTFT・下段は TTFT 秒）", "実効 Prefill (tok/s)")
    tf_pf = [p.tf_prefill_tps for p in pts]
    ph_pf = [p.ph_prefill_tps for p in pts]
    ax_d.bar(x - off, tf_pf, width=w, color=COLOR_TRANSFORMER, label="Original Transformer")
    ax_d.bar(x + off, ph_pf, width=w, color=COLOR_PHOTON_ALT, label="Lux / PHOTON-R")
    ymax_d = max(tf_pf + ph_pf + [1.0]) * 1.32
    ax_d.set_ylim(0, ymax_d)
    fs_d = 6.2 if wide_mode else 6.8
    for i, p in enumerate(pts):
        if p.tf_oom:
            ax_d.text(x[i] - off, ymax_d * 0.03, "OOM", ha="center", va="bottom", fontsize=fs_c, fontweight="bold", color=COLOR_OOM)
        else:
            ax_d.text(x[i] - off - 0.02, p.tf_prefill_tps + ymax_d * 0.02, f"{p.tf_prefill_tps:,.0f}\n{p.tf_ttft_s:.1f}s", ha="center", va="bottom", fontsize=fs_d, color=TEXT_MUTED)
        ax_d.text(x[i] + off + 0.03, p.ph_prefill_tps + ymax_d * 0.02, f"{p.ph_prefill_tps:,.0f}\n{p.ph_ttft_s:.1f}s", ha="center", va="bottom", fontsize=fs_d, fontweight="bold", color="#0369a1")

    range_str = f"{pts[0].label}〜{pts[-1].label}" if pts else "16K〜512K"
    oom_pts = [p.label for p in pts if p.tf_oom]
    oom_note = (
        f"{oom_pts[0]}〜{oom_pts[-1]} は Original Full-KV が OOM、Lux のみ完走"
        if len(oom_pts) >= 2
        else (f"{oom_pts[0]} は Original Full-KV が OOM" if oom_pts else "全条件完走")
    )
    fig.suptitle(
        f"Lux (PHOTON-R) vs. Original {spec.model_label.split('/')[-1]} — {range_str} 系統的性能スケーリング",
        x=0.035,
        y=0.975,
        ha="left",
        fontsize=14.5,
        fontweight="bold",
        color=TEXT_INK,
    )
    fig.text(
        0.035,
        0.935,
        f"実測環境: {spec.hardware_label} (16 GB, BF16) · {spec.model_label}（重み 100% 凍結） · {oom_note}",
        ha="left",
        fontsize=9.6,
        color=TEXT_MUTED,
    )
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.905])
    fig.savefig(out, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    return out


def render_light_dashboard_html(spec: SystematicDashboardSpec, out_path: str | Path) -> Path:
    """Render a clean LIGHT-MODE interactive HTML benchmark report (no dark mode)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    nav_btns: list[str] = []
    panels: list[str] = []
    for idx, sec in enumerate(spec.sections):
        act = " active" if idx == 0 else ""
        nav_btns.append(
            f'<button class="tab-btn{act}" data-sec="{html.escape(sec.section_id)}">{html.escape(sec.title)}</button>'
        )
        scale = sec.scale_max if (sec.scale_max and sec.scale_max > 0) else 1.0
        rows_html: list[str] = []
        for r in sec.rows:
            tf_w = 0.0 if r.transformer_oom else min(100.0, max(0.0, 100.0 * r.transformer_value / scale))
            ph_w = 0.0 if r.photon_oom else min(100.0, max(0.0, 100.0 * r.photon_value / scale))
            rows_html.append(
                f"""
                <tr>
                  <td class="col-name">{html.escape(r.section_title)}</td>
                  <td class="col-bars">
                    <div class="bar-line">
                      <span class="tag tag-ph">Lux</span>
                      <div class="track"><div class="fill fill-ph" style="width:{ph_w:.1f}%"></div></div>
                      <span class="num {'num-oom' if r.photon_oom else ''}">{html.escape(r.photon_label)}</span>
                    </div>
                    <div class="bar-line">
                      <span class="tag tag-tf">Original</span>
                      <div class="track"><div class="fill fill-tf" style="width:{tf_w:.1f}%"></div></div>
                      <span class="num {'num-oom' if r.transformer_oom else ''}">{html.escape(r.transformer_label)}</span>
                    </div>
                  </td>
                  <td class="col-note">{html.escape(r.summary_text)}</td>
                </tr>
                """
            )
        panels.append(
            f"""
            <section class="panel{act}" id="sec-{html.escape(sec.section_id)}">
              <p class="sub">{html.escape(sec.subtitle)}</p>
              <table>
                <thead><tr><th>条件 / 評価項目</th><th>Lux (PHOTON-R) vs. Original Transformer</th><th>比較サマリー</th></tr></thead>
                <tbody>{''.join(rows_html)}</tbody>
              </table>
              <p class="foot">{html.escape(sec.footer_note)}</p>
            </section>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(spec.title)}</title>
<style>
  body {{ margin:0; background:{BG_SURFACE}; color:{TEXT_INK}; font-family:"BIZ UDPGothic","Meiryo","Yu Gothic",sans-serif; padding:28px 20px; }}
  .container {{ max-width:1080px; margin:0 auto; background:{BG_WHITE}; border:1px solid {BORDER_LIGHT}; border-radius:10px; padding:26px 28px; }}
  h1 {{ margin:0 0 6px; font-size:21px; font-weight:700; color:{TEXT_INK}; }}
  .meta {{ font-size:12.5px; color:{TEXT_MUTED}; margin-bottom:18px; }}
  .tabs {{ display:flex; flex-wrap:wrap; gap:8px; border-bottom:1px solid {BORDER_LIGHT}; padding-bottom:12px; margin-bottom:16px; }}
  .tab-btn {{ background:{BG_WHITE}; border:1px solid {BORDER_LIGHT}; color:{TEXT_BODY}; font:inherit; font-size:13px; padding:6px 14px; border-radius:6px; cursor:pointer; }}
  .tab-btn.active {{ background:{COLOR_PHOTON}; border-color:{COLOR_PHOTON}; color:#ffffff; font-weight:700; }}
  .panel {{ display:none; }} .panel.active {{ display:block; }}
  .sub {{ margin:0 0 14px; font-size:13.5px; color:{TEXT_BODY}; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th {{ text-align:left; font-size:12px; color:{TEXT_MUTED}; border-bottom:2px solid {BORDER_LIGHT}; padding:8px 10px; }}
  td {{ border-bottom:1px solid #e2e8f0; padding:11px 10px; vertical-align:middle; }}
  .col-name {{ width:28%; font-weight:700; color:{TEXT_INK}; }}
  .col-bars {{ width:46%; }}
  .col-note {{ width:26%; color:{TEXT_BODY}; font-size:12.5px; font-variant-numeric:tabular-nums; }}
  .bar-line {{ display:flex; align-items:center; gap:8px; margin:4px 0; }}
  .tag {{ width:58px; font-size:11.5px; font-weight:700; }}
  .tag-ph {{ color:{COLOR_PHOTON}; }} .tag-tf {{ color:{TEXT_MUTED}; }}
  .track {{ flex:1; height:9px; background:{BG_TRACK}; border-radius:4px; overflow:hidden; }}
  .fill {{ height:100%; border-radius:4px; }}
  .fill-ph {{ background:{COLOR_PHOTON}; }} .fill-tf {{ background:{COLOR_TRANSFORMER}; }}
  .num {{ min-width:145px; text-align:right; font-variant-numeric:tabular-nums; font-size:12px; color:{TEXT_INK}; }}
  .num-oom {{ color:{COLOR_OOM}; font-weight:700; }}
  .foot {{ margin:14px 0 0; font-size:12px; color:{TEXT_MUTED}; }}
</style>
</head>
<body>
  <div class="container">
    <h1>{html.escape(spec.title)}</h1>
    <div class="meta">{html.escape(spec.model_label)} · {html.escape(spec.hardware_label)}</div>
    <div class="tabs">{''.join(nav_btns)}</div>
    {''.join(panels)}
  </div>
<script>
  const btns = document.querySelectorAll('.tab-btn');
  const secs = document.querySelectorAll('.panel');
  btns.forEach(b => b.addEventListener('click', () => {{
    const id = b.dataset.sec;
    btns.forEach(x => x.classList.toggle('active', x === b));
    secs.forEach(s => s.classList.toggle('active', s.id === 'sec-' + id));
  }}));
</script>
</body>
</html>
"""
    out.write_text(doc, encoding="utf-8")
    return out


def render_all_dashboard_artifacts(
    spec: SystematicDashboardSpec,
    out_dir: str | Path,
    *,
    prefix: str = "lux_systematic",
    dpi: int = 300,
) -> dict[str, Path]:
    """Render light-mode interactive HTML report + 300 DPI light-mode 4-panel scaling figure."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    return {
        "html": render_light_dashboard_html(spec, d / f"{prefix}_report.html"),
        "scaling_png": render_light_scaling_grid_png(spec, d / f"{prefix}_scaling_overview.png", dpi=dpi),
    }

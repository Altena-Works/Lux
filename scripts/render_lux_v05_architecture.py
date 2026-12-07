"""Render Lux v0.5 Version-Coded Architecture & Evolution Map (300 DPI Light-Mode PNG, Zero SVG).

Preserves `lux_v03_architecture.png` and `lux_v04_architecture.png` completely untouched and renders
`figures/measured/lux_v05_architecture.png` with an unmistakable 3-tier version-diff color system:
  - Slate   (v0.1-v0.3 Core Foundation)
  - SkyBlue (v0.4 Speed & Phase E Upgrades)
  - Emerald (NEW v0.5 Phase F Retrieval, Native HF Looped/MoE Exact Parity, lux gguf-run)
plus a dedicated bottom Evolution Diff strip (`v0.3 -> v0.4 -> v0.5`) so every release delta is
immediately legible at a glance.

Usage:
    $env:CUDA_VISIBLE_DEVICES=""
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/render_lux_v05_architecture.py
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "figures" / "measured" / "lux_v05_architecture.png"

# Version-coded visual diff palette (Light Mode, high contrast, print-safe)
INK = "#0f172a"
MUTED = "#475569"
LANE_BG = "#f8fafc"
LANE_EDGE = "#cbd5e1"

# v0.1-v0.3 Core (muted slate)
V3_BG = "#f1f5f9"
V3_EDGE = "#64748b"
V3_PILL = "#475569"

# v0.4 Upgrade (sky blue)
V4_BG = "#e0f2fe"
V4_EDGE = "#0284c7"
V4_PILL = "#0369a1"

# v0.5 NEW (bold emerald)
V5_BG = "#ecfdf5"
V5_EDGE = "#059669"
V5_PILL = "#047857"

ARROW_CLR = "#334155"


def _rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str,
    ec: str,
    lw: float = 1.4,
    ls: str = "-",
    r: float = 0.14,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _pill(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    bg: str,
    fg: str = "#ffffff",
    w: float = 0.92,
    h: float = 0.25,
    fontsize: float = 7.2,
    zorder: int = 6,
) -> None:
    _rbox(ax, x, y, w, h, fc=bg, ec=bg, lw=0.6, r=0.09, zorder=zorder)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=fg,
        zorder=zorder + 1,
    )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = ARROW_CLR,
    lw: float = 1.6,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 5,
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=6.0,head_width=3.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    title: str,
    lines: list[str],
    tier: str = "v3",
    badge: str | None = None,
    badge_w: float = 0.96,
    dashed: bool = False,
    title_size: float = 9.0,
    body_size: float = 7.7,
) -> None:
    if tier == "v5":
        fc, ec, lw, pbg = V5_BG, V5_EDGE, 2.2, V5_PILL
    elif tier == "v4":
        fc, ec, lw, pbg = V4_BG, V4_EDGE, 1.6, V4_PILL
    else:
        fc, ec, lw, pbg = V3_BG, V3_EDGE, 1.3, V3_PILL

    _rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, ls=("--" if dashed else "-"), r=0.14, zorder=3)
    if badge:
        _pill(ax, x + w - badge_w - 0.10, y + h - 0.31, badge, bg=pbg, w=badge_w, h=0.23, fontsize=6.9, zorder=6)

    title_y = y + h - 0.23
    ax.text(
        x + 0.14,
        title_y,
        title,
        ha="left",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=INK,
        zorder=5,
    )
    if lines:
        body = "\n".join(lines)
        ax.text(
            x + 0.14,
            y + (h - 0.42) / 2.0,
            body,
            ha="left",
            va="center",
            fontsize=body_size,
            color="#1e293b",
            linespacing=1.35,
            zorder=5,
        )


def render_lux_v05_architecture(out_path: Path = OUT_PATH, dpi: int = 300) -> Path:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(16.8, 9.8), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 16.8)
    ax.set_ylim(0.0, 9.8)
    ax.axis("off")

    # =========================================================================
    # Header + Version-Diff Legend
    # =========================================================================
    ax.text(
        0.35, 9.42,
        "Lux v0.5 Architecture — Version-Coded System & Evolution Map",
        ha="left", va="center", fontsize=15.0, fontweight="bold", color=INK,
    )
    ax.text(
        0.35, 9.05,
        "100% Frozen Base Weights · Color-Coded by Release Origin (v0.1–v0.3 Core → v0.4 Speed & Phase E → v0.5 Phase F & Native Looped / MoE)",
        ha="left", va="center", fontsize=9.1, color=MUTED,
    )

    # Top-right Legend Pills
    _pill(ax, 11.45, 9.26, "v0.1–v0.3 Core", bg=V3_PILL, w=1.45, h=0.28, fontsize=7.8)
    _pill(ax, 13.05, 9.26, "v0.4 Upgrade", bg=V4_PILL, w=1.45, h=0.28, fontsize=7.8)
    _pill(ax, 14.65, 9.26, "NEW in v0.5", bg=V5_PILL, w=1.80, h=0.28, fontsize=7.8)

    # Subtle divider under header
    ax.plot([0.35, 16.45], [8.80, 8.80], color="#e2e8f0", lw=1.1)

    # =========================================================================
    # Main 4-Column Planar Pipeline (y = 2.65 .. 8.58)
    # =========================================================================
    lanes = [
        (0.35, 3.60, "1. Non-Destructive Model Proxy"),
        (4.35, 3.85, "2. Prefill & Hierarchical KV Arena"),
        (8.60, 4.15, "3. Dual-Path Routing & Co-Refresh"),
        (13.15, 3.30, "4. Fast Decode & Verified Gains"),
    ]
    for lx, lw_box, ltitle in lanes:
        _rbox(ax, lx, 2.68, lw_box, 5.90, fc=LANE_BG, ec=LANE_EDGE, lw=1.0, r=0.16, zorder=1)
        ax.text(lx + 0.16, 8.38, ltitle, ha="left", va="center", fontsize=9.6, fontweight="bold", color="#334155", zorder=4)

    # --- Lane 1: Model Proxy (Attention vs Frozen MoE) ---
    _card(
        ax, 0.52, 5.35, 3.26, 2.75,
        title="Global Attention Proxy",
        badge="NEW v0.5",
        badge_w=0.98,
        tier="v5",
        lines=[
            "• Dense & 3:1 Hybrid (Qwen3.5)",
            "• Native Inkling2LoopForCausalLM:",
            "  3-Loop NoPE, Dynamic sconv,",
            "  sink_proj, RelBias (1.19e-7 exact)",
            "• Native Qwen4ExpForCausalLM:",
            "  GDN+QSA, hc=4, 3D M-RoPE",
            "• Per-loop-pass KV isolation",
        ],
    )
    # Explicit arrow from Attention output to untouched MoE/FFN
    _arrow(ax, 2.15, 5.35, 2.15, 4.78, color=V5_EDGE, lw=1.7)
    ax.text(2.26, 5.06, "Normal Hidden State", ha="left", va="center", fontsize=7.2, color=MUTED, style="italic")

    _card(
        ax, 0.52, 2.90, 3.26, 1.85,
        title="Untouched Base Sublayers",
        badge="v0.1–v0.3",
        badge_w=0.96,
        tier="v3",
        dashed=True,
        lines=[
            "• Sparse MoE Router & Experts",
            "  (128–512 Experts 100% Frozen)",
            "• Gated DeltaNet / SWA untouched",
            "• MoE Router never sees raw",
            "  compressed KV directly",
        ],
    )

    # --- Lane 2: Prefill & KV Arena ---
    _card(
        ax, 4.52, 6.72, 3.51, 1.38,
        title="Fast Zero-Triton Prefill",
        badge="v0.4",
        badge_w=0.66,
        tier="v4",
        lines=[
            "• Batched-TRSM DeltaNet (<1e-5 exact)",
            "• Blackwell repeat_interleave SDPA",
            "• 512K -30s (+20%) · 1M -61s (+19.5%)",
        ],
    )
    _arrow(ax, 6.27, 6.72, 6.27, 6.32, color=ARROW_CLR, lw=1.5)

    # Contiguous GPU KV Arena with visual slot strip
    _card(
        ax, 4.52, 4.18, 3.51, 2.14,
        title="Contiguous GPU KV Arena",
        badge="v0.3 + v0.4",
        badge_w=1.08,
        tier="v3",
        lines=[],
    )
    # Mini 4-zone KV strip inside Arena card
    strip_y, strip_h = 5.56, 0.34
    segs = [
        (4.66, 0.58, "#cbd5e1", "Sink\n64"),
        (5.26, 1.36, "#93c5fd", "Semigroup\n512x (Tier-2/3)"),
        (6.64, 0.70, "#86efac", "Promoted\nRaw"),
        (7.36, 0.54, "#fde68a", "Recent"),
    ]
    for sx, sw, sfc, slbl in segs:
        _rbox(ax, sx, strip_y, sw, strip_h, fc=sfc, ec="#475569", lw=0.7, r=0.05, zorder=5)
        ax.text(sx + sw / 2.0, strip_y + strip_h / 2.0, slbl, ha="center", va="center", fontsize=6.1, fontweight="bold", color=INK, zorder=6)

    ax.text(
        4.66, 4.86,
        "• Dual-Slot + Separated-DC + log(m_b)\n"
        "• 112K Sidecar Adapter (0.0028% base)\n"
        "• Zero-Breaker 0.0000% (575K checks)\n"
        "• [v0.4] 512-Slot Slab → 1M @ 9.59 GB",
        ha="left", va="center", fontsize=7.45, color="#1e293b", linespacing=1.34, zorder=5,
    )

    _arrow(ax, 6.27, 4.18, 6.27, 3.84, color=ARROW_CLR, lw=1.4, ls="--")
    _card(
        ax, 4.52, 2.90, 3.51, 0.94,
        title="CPU Raw KV Backing (BF16)",
        badge="v0.1–v0.3",
        badge_w=0.96,
        tier="v3",
        lines=[
            "• Lossless token-level archive for",
            "  on-demand Tier-0 Raw promotion",
        ],
    )

    # --- Lane 3: Dual-Path Routing & Co-Refresh (Hero column!) ---
    _card(
        ax, 8.77, 6.92, 3.81, 1.18,
        title="Question Semantic Probe + 2-Hop",
        badge="v0.4",
        badge_w=0.66,
        tier="v4",
        lines=[
            "• Read-only probe_only (<40 ms) → MaxSim",
            "• Byte-Engram (8 B/entry) + 2-Hop Bridge",
        ],
    )
    _arrow(ax, 10.67, 6.92, 10.67, 6.55, color=V5_EDGE, lw=1.8)

    # HERO BOX: Phase F Post-2Hop Refinement (v0.5!)
    _card(
        ax, 8.77, 4.50, 3.81, 2.05,
        title="Phase F Post-2Hop Retrieval",
        badge="NEW v0.5",
        badge_w=0.98,
        tier="v5",
        lines=[
            "• Multi-Term Proximity Synergy:",
            "  ±3 blk (< delta_sep), O(1) df ≤ 256",
            "• Zero-Regression Uncovered Rescue:",
            "  Strict zero-op if covered / >16 terms",
            "• Entity Gate + max_span=14",
            "  → MultiFieldQA 40.4 → 52.9 (+30.9%)",
        ],
    )
    _arrow(ax, 10.67, 4.50, 10.67, 4.16, color=ARROW_CLR, lw=1.6)

    _card(
        ax, 8.77, 2.90, 3.81, 1.26,
        title="Clean-State Hybrid Co-Refresh",
        badge="v0.4",
        badge_w=0.66,
        tier="v4",
        lines=[
            "• Dispersed Quota + Boundary Snap (halo=36)",
            "• Post-Sink DeltaNet Restore + bg_gate ≤ 0",
            "• Contiguous RoPE → Zero state pollution",
        ],
    )

    # --- Lane 4: Fast Decode & Verified Results ---
    _card(
        ax, 13.32, 6.26, 2.96, 1.84,
        title="CUDAGraph Decode",
        badge="v0.3 + v0.4",
        badge_w=1.08,
        tier="v3",
        lines=[
            "• Single-Graph 32L + lm_head",
            "• ~60.0 tok/s (1K–512K)",
            "• 57.1 tok/s @ 1M (exact 32/32)",
            "• Mid-decode Circuit Breaker",
        ],
    )
    _card(
        ax, 13.32, 4.80, 2.96, 1.22,
        title="GGUF CLI & Modes",
        badge="NEW v0.5",
        badge_w=0.98,
        tier="v5",
        lines=[
            "• lux gguf-run (CPU-safe default)",
            "• Mode 1 View / Mode 2 Sidecar",
        ],
    )
    # Verified v0.5 scorecard
    _rbox(ax, 13.32, 2.90, 2.96, 1.66, fc="#ffffff", ec=V5_EDGE, lw=1.8, r=0.14, zorder=3)
    _pill(ax, 13.44, 4.22, "v0.5 Measured (RTX 5070 Ti)", bg=V5_PILL, w=2.72, h=0.24, fontsize=7.0, zorder=6)
    ax.text(
        13.46, 3.54,
        "Public Reading : 50.21 (101.8% Full-KV)\n"
        "MultiFieldQA   : 52.9  (+30.9% vs v0.4)\n"
        "LB-v2 Ultra    : 83.3% (107.8x, 9.23 GB)\n"
        "57-Item Mean   : 62.35 (0/57 OOM)\n"
        "1M Context     : 313.2x · 9.59 GB · 100%",
        ha="left", va="center", fontsize=7.25, fontweight="bold", color=INK, linespacing=1.42, zorder=5,
    )

    # Inter-lane horizontal arrows (clean, zero crossing!)
    _arrow(ax, 3.78, 7.25, 4.52, 7.25, color=ARROW_CLR, lw=1.7)
    _arrow(ax, 8.03, 5.45, 8.77, 7.45, color=V4_EDGE, lw=1.5, rad=-0.12)
    _arrow(ax, 8.77, 3.38, 8.03, 3.38, color=V4_EDGE, lw=1.5)
    _arrow(ax, 12.58, 3.55, 13.32, 6.80, color=ARROW_CLR, lw=1.6, rad=-0.14)

    # =========================================================================
    # Bottom Evolution Diff Strip: What Changed in v0.3 -> v0.4 -> v0.5
    # =========================================================================
    ax.text(
        0.35, 2.34,
        "Release Evolution — What Actually Changed Across Versions",
        ha="left", va="center", fontsize=10.2, fontweight="bold", color=INK,
    )

    evo_cards = [
        (
            0.35, 5.05, "v3", "v0.3.0 — Foundation",
            [
                "• Semigroup 512x KV + Zero-Breaker 0.0000%",
                "• Windows Zero-Triton CUDAGraph (~56 tok/s)",
                "• Phase D 2-Hop Engram + Dispersed Quota",
                "→ Reading 36.0 · Overall 53.3 · 1M TTFT 374s",
            ],
        ),
        (
            5.88, 5.05, "v4", "v0.4.0 — Speed + Phase E",
            [
                "• + Fast DeltaNet Prefill (-20% TTFT) & 60 tok/s",
                "• + 512-Slot Slab Quantization (1M @ 9.59 GB)",
                "• + Q-Probe + Boundary-Snapped Clean Co-Refresh",
                "→ Reading 47.8 (+32.8%) · LBv2 Ultra 83.3% · 1M 313s",
            ],
        ),
        (
            11.40, 5.05, "v5", "v0.5.0 — Phase F + Native Looped / MoE",
            [
                "• + Phase F Post-2Hop Synergy (O(1) df≤256) & Rescue",
                "• + Real HF Inkling2Loop & Qwen4Exp (1.19e-7 exact)",
                "• + lux gguf-run CLI · Zero group regressions (0/10)",
                "→ Reading 50.2 (101.8% Full-KV) · MFQA 52.9 · Overall 62.4",
            ],
        ),
    ]
    for ex, ew, etier, etitle, elines in evo_cards:
        _card(
            ax, ex, 0.30, ew, 1.84,
            title=etitle,
            lines=elines,
            tier=etier,
            title_size=9.1,
            body_size=7.75,
        )

    _arrow(ax, 5.42, 1.22, 5.86, 1.22, color=V4_EDGE, lw=2.2)
    _arrow(ax, 10.95, 1.22, 11.38, 1.22, color=V5_EDGE, lw=2.4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"Rendered {out_path}")
    return out_path


if __name__ == "__main__":
    render_lux_v05_architecture()

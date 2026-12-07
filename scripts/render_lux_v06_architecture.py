"""Render Lux v0.6 Version-Coded Architecture & Evolution Map (300 DPI Light-Mode PNG, Zero SVG).

Preserves `lux_v03_architecture.png`, `lux_v04_architecture.png`, and `lux_v05_architecture.png`
completely untouched and renders `figures/measured/lux_v06_architecture.png` with a clear 4-tier
version-diff color system:
  - Slate   (v0.1-v0.3 Core Foundation)
  - SkyBlue (v0.4 Speed & Phase E Upgrades)
  - Emerald (v0.5 Phase F Retrieval & Native HF Looped/MoE)
  - Amber   (NEW v0.6 Ultra-Giant Strata/Sync-Strata/ExStrata Engine & CLI Hardening)
plus a 4-stage bottom Evolution Diff strip (`v0.3 -> v0.4 -> v0.5 -> v0.6`).

Usage:
    $env:CUDA_VISIBLE_DEVICES=""
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/render_lux_v06_architecture.py
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "figures" / "measured" / "lux_v06_architecture.png"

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

# v0.5 Phase F + HF (emerald)
V5_BG = "#ecfdf5"
V5_EDGE = "#059669"
V5_PILL = "#047857"

# v0.6 NEW Ultra-Giant / Strata + ExStrata (luminous amber/gold)
V6_BG = "#fffbeb"
V6_EDGE = "#d97706"
V6_PILL = "#b45309"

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
    fontsize: float = 7.0,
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
        arrowstyle="-|>,head_length=5.8,head_width=3.5",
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
    title_size: float = 8.8,
    body_size: float = 7.45,
) -> None:
    if tier == "v6":
        fc, ec, lw, pbg = V6_BG, V6_EDGE, 2.2, V6_PILL
    elif tier == "v5":
        fc, ec, lw, pbg = V5_BG, V5_EDGE, 1.7, V5_PILL
    elif tier == "v4":
        fc, ec, lw, pbg = V4_BG, V4_EDGE, 1.5, V4_PILL
    else:
        fc, ec, lw, pbg = V3_BG, V3_EDGE, 1.3, V3_PILL

    _rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, ls=("--" if dashed else "-"), r=0.14, zorder=3)
    if badge:
        _pill(ax, x + w - badge_w - 0.10, y + h - 0.30, badge, bg=pbg, w=badge_w, h=0.22, fontsize=6.7, zorder=6)

    title_y = y + h - 0.21
    ax.text(
        x + 0.13,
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
            x + 0.13,
            y + (h - 0.38) / 2.0,
            body,
            ha="left",
            va="center",
            fontsize=body_size,
            color="#1e293b",
            linespacing=1.32,
            zorder=5,
        )


def render_lux_v06_architecture(out_path: Path = OUT_PATH, dpi: int = 300) -> Path:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(17.2, 10.6), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 17.2)
    ax.set_ylim(0.0, 10.6)
    ax.axis("off")

    # =========================================================================
    # Header + 4-Tier Version-Diff Legend
    # =========================================================================
    ax.text(
        0.35, 10.20,
        "Lux v0.6 Architecture — Ultra-Giant Model Suite & Evolution Map",
        ha="left", va="center", fontsize=15.0, fontweight="bold", color=INK,
    )
    ax.text(
        0.35, 9.83,
        "100% Frozen Base Weights · Color-Coded by Release Origin (v0.1–v0.3 Core → v0.4 Speed/Phase E → v0.5 Phase F/HF → v0.6 Strata/ExStrata)",
        ha="left", va="center", fontsize=8.9, color=MUTED,
    )

    _pill(ax, 10.62, 10.05, "v0.1–v0.3 Core", bg=V3_PILL, w=1.42, h=0.28, fontsize=7.5)
    _pill(ax, 12.16, 10.05, "v0.4 Upgrade", bg=V4_PILL, w=1.34, h=0.28, fontsize=7.5)
    _pill(ax, 13.62, 10.05, "v0.5 Phase F/HF", bg=V5_PILL, w=1.48, h=0.28, fontsize=7.5)
    _pill(ax, 15.22, 10.05, "NEW in v0.6", bg=V6_PILL, w=1.63, h=0.28, fontsize=7.6)

    ax.plot([0.35, 16.85], [9.58, 9.58], color="#e2e8f0", lw=1.1)

    # =========================================================================
    # Main 4-Column Planar Pipeline (y = 2.90 .. 9.38)
    # =========================================================================
    lanes = [
        (0.35, 3.72, "1. Model Proxy & Ultra-Giant MoE"),
        (4.45, 3.92, "2. Prefill, KV Arena & Streaming"),
        (8.75, 4.18, "3. Retrieval, Co-Refresh & Gate"),
        (13.31, 3.54, "4. Fast Decode, CLI & Metrics"),
    ]
    for lx, lw_box, ltitle in lanes:
        _rbox(ax, lx, 2.86, lw_box, 6.50, fc=LANE_BG, ec=LANE_EDGE, lw=1.0, r=0.16, zorder=1)
        ax.text(lx + 0.16, 9.16, ltitle, ha="left", va="center", fontsize=9.4, fontweight="bold", color="#334155", zorder=4)

    # --- Lane 1: Model Proxy & Ultra-Giant MoE ---
    _card(
        ax, 0.52, 6.54, 3.38, 2.38,
        title="Global Attention Proxy",
        badge="v0.5",
        badge_w=0.68,
        tier="v5",
        lines=[
            "• Dense & 3:1 Hybrid (Qwen3.5)",
            "• Native Inkling2LoopForCausalLM:",
            "  3-Loop NoPE, sconv, sink (1.19e-7)",
            "• Native Qwen4ExpForCausalLM:",
            "  GDN+QSA, hc=4, 3D M-RoPE",
            "• Per-loop-pass KV isolation",
        ],
    )
    _arrow(ax, 2.21, 6.54, 2.21, 6.14, color=V6_EDGE, lw=1.7)
    ax.text(2.32, 6.34, "Frozen MoE / KVA Path", ha="left", va="center", fontsize=7.0, color=MUTED, style="italic")

    _card(
        ax, 0.52, 3.08, 3.38, 3.04,
        title="Ultra-Giant MoE & KVA",
        badge="NEW v0.6",
        badge_w=0.98,
        tier="v6",
        lines=[
            "• Strata KVA 75% Split Prefill:",
            "  30/40 DeepSeek · 36/48 Qwen3.8",
            "  Reversible _ZeroMLPProxy + exact tail",
            "  → 32K Prefill +25.3% (100% recall)",
            "• Disjoint AdaptiveExpertCache:",
            "  EMA hot slots + peer_holds guard",
            "• Sync-Strata MoE Tail-Skip:",
            "  R4 / R7 / cum-prob + renorm",
        ],
    )

    # --- Lane 2: Prefill, KV Arena & Streaming ---
    _card(
        ax, 4.62, 7.64, 3.58, 1.28,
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
    _arrow(ax, 6.41, 7.64, 6.41, 7.28, color=ARROW_CLR, lw=1.5)

    _card(
        ax, 4.62, 5.20, 3.58, 2.06,
        title="Contiguous GPU KV Arena",
        badge="v0.3 + v0.4",
        badge_w=1.06,
        tier="v3",
        lines=[],
    )
    strip_y, strip_h = 6.54, 0.33
    segs = [
        (4.76, 0.56, "#cbd5e1", "Sink\n64"),
        (5.35, 1.38, "#93c5fd", "Semigroup\n512x (T2/T3)"),
        (6.76, 0.72, "#86efac", "Promoted\nRaw"),
        (7.51, 0.55, "#fde68a", "Recent"),
    ]
    for sx, sw, sfc, slbl in segs:
        _rbox(ax, sx, strip_y, sw, strip_h, fc=sfc, ec="#475569", lw=0.7, r=0.05, zorder=5)
        ax.text(sx + sw / 2.0, strip_y + strip_h / 2.0, slbl, ha="center", va="center", fontsize=6.0, fontweight="bold", color=INK, zorder=6)

    ax.text(
        4.76, 5.84,
        "• Dual-Slot + Separated-DC + log(m_b)\n"
        "• 112K Sidecar (0.0028%) · Zero-Breaker 0%\n"
        "• [v0.4] 512-Slot Slab → 1M @ 9.59 GB",
        ha="left", va="center", fontsize=7.35, color="#1e293b", linespacing=1.35, zorder=5,
    )

    _arrow(ax, 6.41, 5.20, 6.41, 4.86, color=V6_EDGE, lw=1.6, ls="--")
    _card(
        ax, 4.62, 3.08, 3.58, 1.76,
        title="Asymmetric KV & Streaming",
        badge="NEW v0.6",
        badge_w=0.98,
        tier="v6",
        lines=[
            "• Sync-Strata k8v4 (INT8 K + INT4 V):",
            "  2.46x vs BF16 · K_cos=0.99995",
            "• AsyncKVPrefetcher (Dual Stream):",
            "  H2D/Compute overlap -40.6% (8L)",
            "• MessageBoundaryCache: 113.1x reuse",
        ],
    )

    # --- Lane 3: Retrieval, Co-Refresh & Parity Gate ---
    _card(
        ax, 8.92, 7.82, 3.84, 1.10,
        title="Q-Semantic Probe + 2-Hop",
        badge="v0.4",
        badge_w=0.66,
        tier="v4",
        lines=[
            "• Read-only probe_only (<40 ms) → MaxSim",
            "• Byte-Engram (8 B/entry) + 2-Hop Bridge",
        ],
    )
    _arrow(ax, 10.84, 7.82, 10.84, 7.52, color=V5_EDGE, lw=1.5)

    _card(
        ax, 8.92, 5.90, 3.84, 1.60,
        title="Phase F Post-2Hop Retrieval",
        badge="v0.5",
        badge_w=0.68,
        tier="v5",
        lines=[
            "• Proximity Synergy (±3 blk, O(1) df≤256)",
            "• Zero-Regression Uncovered Rescue (>16 off)",
            "• Entity Gate + max_span=14",
            "  → Public Reading 50.21 (101.8% Full-KV)",
        ],
    )
    _arrow(ax, 10.84, 5.90, 10.84, 5.60, color=ARROW_CLR, lw=1.5)

    _card(
        ax, 8.92, 4.46, 3.84, 1.12,
        title="Clean-State Hybrid Co-Refresh",
        badge="v0.4",
        badge_w=0.66,
        tier="v4",
        lines=[
            "• Dispersed Quota + Boundary Snap (halo=36)",
            "• Post-Sink DeltaNet Restore + bg_gate ≤ 0",
        ],
    )
    _arrow(ax, 10.84, 4.46, 10.84, 4.18, color=V6_EDGE, lw=1.7)

    _card(
        ax, 8.92, 3.08, 3.84, 1.08,
        title="ExStrata ε_A Parity Gate",
        badge="NEW v0.6",
        badge_w=0.98,
        tier="v6",
        lines=[
            "• KL < 0.05 nats · top1 > 0.90 · rep4 < 0.15",
            "• KVA 24/32 + Co-Refresh: KL=0.0024, top1=1.00",
        ],
    )

    # --- Lane 4: Fast Decode, CLI & Verified v0.6 Metrics ---
    _card(
        ax, 13.48, 7.26, 3.20, 1.66,
        title="CUDAGraph Decode",
        badge="v0.3 + v0.4",
        badge_w=1.06,
        tier="v3",
        lines=[
            "• Single-Graph 32L + lm_head",
            "• ~60.0 tok/s (1K–512K)",
            "• 57.1 tok/s @ 1M (exact 32/32)",
            "• Mid-decode Circuit Breaker",
        ],
    )
    _card(
        ax, 13.48, 5.42, 3.20, 1.64,
        title="CLI & Giant Planner",
        badge="NEW v0.6",
        badge_w=0.98,
        tier="v6",
        lines=[
            "• lux giant-plan (VRAM/RAM/NVMe)",
            "• lux gguf-convert --force-fresh",
            "  (no silent sidecar reuse)",
            "• lux gguf-run (CPU-safe default)",
        ],
    )

    # Verified v0.6 scorecard
    _rbox(ax, 13.48, 3.08, 3.20, 2.14, fc="#ffffff", ec=V6_EDGE, lw=1.9, r=0.14, zorder=3)
    _pill(ax, 13.60, 4.88, "v0.6 Measured (RTX 5070 Ti)", bg=V6_PILL, w=2.96, h=0.24, fontsize=6.9, zorder=6)
    ax.text(
        13.60, 3.94,
        "KVA 32K Prefill : +25.3% (KL 0.0024)\n"
        "k8v4 Quant KV   : 2.46x (K_cos 0.99995)\n"
        "8L Async H2D    : -40.6% (1.81→1.08ms)\n"
        "32K Turn Reuse  : 113.1x (9.00→0.08s)\n"
        "Public Reading  : 50.21 (101.8% Full)\n"
        "1M Context      : 313.2x · 9.59 GB",
        ha="left", va="center", fontsize=7.15, fontweight="bold", color=INK, linespacing=1.42, zorder=5,
    )

    # Inter-lane horizontal arrows (clean, zero crossing)
    _arrow(ax, 3.90, 8.20, 4.62, 8.20, color=ARROW_CLR, lw=1.7)
    _arrow(ax, 3.90, 4.60, 4.62, 4.10, color=V6_EDGE, lw=1.6, rad=-0.08)
    _arrow(ax, 8.20, 6.20, 8.92, 8.35, color=V4_EDGE, lw=1.5, rad=-0.12)
    _arrow(ax, 8.92, 5.02, 8.20, 5.55, color=V4_EDGE, lw=1.4)
    _arrow(ax, 12.76, 3.62, 13.48, 7.80, color=ARROW_CLR, lw=1.5, rad=-0.12)

    # =========================================================================
    # Bottom Evolution Diff Strip: v0.3 -> v0.4 -> v0.5 -> v0.6
    # =========================================================================
    ax.text(
        0.35, 2.52,
        "Release Evolution — What Actually Changed Across Versions (v0.3 → v0.6)",
        ha="left", va="center", fontsize=10.1, fontweight="bold", color=INK,
    )

    evo_cards = [
        (
            0.35, 3.86, "v3", "v0.3.0 — Foundation",
            [
                "• Semigroup 512x + Zero-Breaker 0%",
                "• Zero-Triton CUDAGraph (~56 tok/s)",
                "• Phase D 2-Hop + Dispersed Quota",
                "→ Read 36.0 · 1M TTFT 374s",
            ],
        ),
        (
            4.56, 3.86, "v4", "v0.4.0 — Speed + Phase E",
            [
                "• Fast DeltaNet (-20%) & 60 tok/s",
                "• 512-Slot Slab (1M @ 9.59 GB)",
                "• Q-Probe + Clean Co-Refresh",
                "→ Read 47.8 (+32.8%) · 1M 313s",
            ],
        ),
        (
            8.77, 3.86, "v5", "v0.5.0 — Phase F + HF",
            [
                "• Post-2Hop Synergy + Rescue",
                "• Native Inkling2 & Qwen4 (1.19e-7)",
                "• lux gguf-run · 0/10 regressions",
                "→ Read 50.2 (101.8%) · MFQA 52.9",
            ],
        ),
        (
            12.99, 3.86, "v6", "v0.6.0 — Ultra-Giant / Strata",
            [
                "• KVA 75% Split + Disjoint MoE Cache",
                "• k8v4 (2.46x) + Async H2D (-40.6%)",
                "• Turn Cache (113x) + ExStrata ε_A",
                "→ 32K +25.3% · KL 0.0024 · --force-fresh",
            ],
        ),
    ]
    for ex, ew, etier, etitle, elines in evo_cards:
        _card(
            ax, ex, 0.30, ew, 1.98,
            title=etitle,
            lines=elines,
            tier=etier,
            title_size=8.6,
            body_size=7.3,
        )

    _arrow(ax, 4.23, 1.29, 4.54, 1.29, color=V4_EDGE, lw=2.1)
    _arrow(ax, 8.44, 1.29, 8.75, 1.29, color=V5_EDGE, lw=2.1)
    _arrow(ax, 12.65, 1.29, 12.97, 1.29, color=V6_EDGE, lw=2.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"Rendered {out_path}")
    return out_path


if __name__ == "__main__":
    render_lux_v06_architecture()

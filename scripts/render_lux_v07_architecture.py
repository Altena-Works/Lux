"""Render Lux v0.7 Version-Coded Architecture & Evolution Map (300 DPI Light-Mode PNG, Zero SVG).

Preserves `lux_v03_architecture.png`, `lux_v04_architecture.png`, `lux_v05_architecture.png`,
and `lux_v06_architecture.png` completely untouched and renders `figures/measured/lux_v07_architecture.png`
with exact RTX 5070 Ti v0.7.0 measured metrics and a clean color-coded version legend:
  - Slate   (v0.1–v0.3 Core Foundation)
  - SkyBlue (v0.4 Speed & Phase E)
  - Emerald (v0.5 Phase F & Native HF Looped/MoE)
  - Amber   (v0.6 Strata/ExStrata & Sharded GGUF)
  - Indigo  (NEW v0.7 PR #12 lm_head Skip, KV-Aware Stage-2, Phase G MCQ, DeepSeek MLA & Live k8v4)

Usage:
    $env:CUDA_VISIBLE_DEVICES=""
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/render_lux_v07_architecture.py
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "figures" / "measured" / "lux_v07_architecture.png"

INK = "#0f172a"
MUTED = "#475569"
LANE_BG = "#f8fafc"
LANE_EDGE = "#cbd5e1"

# v0.1-v0.3 Core (slate)
V3_BG, V3_EDGE, V3_PILL = "#f1f5f9", "#64748b", "#475569"
# v0.4 Upgrade (sky blue)
V4_BG, V4_EDGE, V4_PILL = "#e0f2fe", "#0284c7", "#0369a1"
# v0.5 Phase F + HF (emerald)
V5_BG, V5_EDGE, V5_PILL = "#ecfdf5", "#059669", "#047857"
# v0.6 Strata / Sharded (amber)
V6_BG, V6_EDGE, V6_PILL = "#fffbeb", "#d97706", "#b45309"
# v0.7 NEW (royal indigo)
V7_BG, V7_EDGE, V7_PILL = "#eef2ff", "#4f46e5", "#4338ca"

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
    title_size: float = 8.7,
    body_size: float = 7.35,
) -> None:
    palette = {
        "v7": (V7_BG, V7_EDGE, 2.2, V7_PILL),
        "v6": (V6_BG, V6_EDGE, 1.7, V6_PILL),
        "v5": (V5_BG, V5_EDGE, 1.5, V5_PILL),
        "v4": (V4_BG, V4_EDGE, 1.4, V4_PILL),
        "v3": (V3_BG, V3_EDGE, 1.3, V3_PILL),
    }
    fc, ec, lw, pbg = palette.get(tier, palette["v3"])
    _rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, ls=("--" if dashed else "-"), r=0.14, zorder=3)
    if badge:
        _pill(ax, x + w - badge_w - 0.10, y + h - 0.30, badge, bg=pbg, w=badge_w, h=0.22, fontsize=6.6, zorder=6)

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


def render_lux_v07_architecture(out_path: Path = OUT_PATH, dpi: int = 300) -> Path:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(17.2, 10.8), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 17.2)
    ax.set_ylim(0.0, 10.8)
    ax.axis("off")

    # =========================================================================
    # Header + 5-Tier Version-Diff Legend
    # =========================================================================
    ax.text(
        0.35, 10.38,
        "Lux v0.7 Architecture — Compact Prefill, Live k8v4 & Stage-2 MLA",
        ha="left", va="center", fontsize=13.5, fontweight="bold", color=INK,
    )
    ax.text(
        0.35, 10.01,
        "100% Frozen Base Weights · Python v0.x Research Prototype (Rust v1.0 Roadmap) · Color-Coded by Release Origin",
        ha="left", va="center", fontsize=8.8, color=MUTED,
    )

    _pill(ax, 9.60, 10.22, "v0.1–v0.3 Core", bg=V3_PILL, w=1.36, h=0.28, fontsize=7.3)
    _pill(ax, 11.06, 10.22, "v0.4 Speed/E", bg=V4_PILL, w=1.28, h=0.28, fontsize=7.3)
    _pill(ax, 12.44, 10.22, "v0.5 Ph.F/HF", bg=V5_PILL, w=1.32, h=0.28, fontsize=7.3)
    _pill(ax, 13.86, 10.22, "v0.6 Strata", bg=V6_PILL, w=1.22, h=0.28, fontsize=7.3)
    _pill(ax, 15.18, 10.22, "NEW in v0.7", bg=V7_PILL, w=1.67, h=0.28, fontsize=7.5)

    ax.plot([0.35, 16.85], [9.76, 9.76], color="#e2e8f0", lw=1.1)

    # =========================================================================
    # Main 4-Column Planar Pipeline (y = 2.94 .. 9.54)
    # =========================================================================
    lanes = [
        (0.35, 3.74, "1. Model Proxy, MLA & MoE"),
        (4.47, 3.92, "2. Compact Prefill, Arena & k8v4"),
        (8.77, 4.18, "3. Stage-2 Distill, Ph.F/G & Gate"),
        (13.33, 3.52, "4. Fast Decode, CLI & v0.7 Proof"),
    ]
    for lx, lw_box, ltitle in lanes:
        _rbox(ax, lx, 2.94, lw_box, 6.60, fc=LANE_BG, ec=LANE_EDGE, lw=1.0, r=0.16, zorder=1)
        ax.text(lx + 0.16, 9.34, ltitle, ha="left", va="center", fontsize=9.3, fontweight="bold", color="#334155", zorder=4)

    # --- Lane 1: Model Proxy, MLA & MoE ---
    _card(
        ax, 0.52, 6.46, 3.40, 2.62,
        title="Native HF & MLA Proxies",
        badge="NEW v0.7",
        badge_w=0.98,
        tier="v7",
        lines=[
            "• Dense & 3:1 Hybrid (Qwen3.5-4B)",
            "• Native DeepSeek MLA (V2/V3/V4.1):",
            "  [q_pe,q_nope] reorder + v_pad slice",
            "  → <1e-5 zero-comp parity + k8v4",
            "• Inkling-2-Mini (3-Loop, 1.19e-7)",
            "• Qwen3.8-FN (GDN+QSA, 512E MoE)",
        ],
    )
    _arrow(ax, 2.22, 6.46, 2.22, 6.10, color=V6_EDGE, lw=1.7)
    ax.text(2.33, 6.28, "Frozen MoE / Sharded", ha="left", va="center", fontsize=7.0, color=MUTED, style="italic")

    _card(
        ax, 0.52, 3.14, 3.40, 2.94,
        title="Ultra-Giant Strata & Shards",
        badge="v0.6.1",
        badge_w=0.80,
        tier="v6",
        lines=[
            "• Strata KVA 75% Split Prefill:",
            "  32K +25.3% · KL=0.0024 · top1=1.0",
            "• Disjoint AdaptiveExpertCache &",
            "  Sync-Strata MoE Tail-Skip",
            "• Multi-Shard GGUF (7-shard 322.6 GB",
            "  DeepSeek-V4.1) + Sharded Safetensors",
            "• MessageBoundaryCache (113.1x reuse)",
        ],
    )

    # --- Lane 2: Compact Prefill, Arena & Live k8v4 ---
    _card(
        ax, 4.64, 7.50, 3.58, 1.58,
        title="PR #12 Compact Prefill",
        badge="NEW v0.7",
        badge_w=0.98,
        tier="v7",
        lines=[
            "• Intermediate chunks skip lm_head (0 B)",
            "• Final chunk logits_to_keep=1 (1 row)",
            "• 4K +7.6% / 16K +5.2% · -69 MB VRAM",
            "• Fast Zero-Triton DeltaNet + Blackwell SDPA",
        ],
    )
    _arrow(ax, 6.43, 7.50, 6.43, 7.16, color=ARROW_CLR, lw=1.5)

    _card(
        ax, 4.64, 5.26, 3.58, 1.88,
        title="Contiguous GPU KV Arena",
        badge="v0.3 + v0.4",
        badge_w=1.06,
        tier="v3",
        lines=[],
    )
    strip_y, strip_h = 6.46, 0.31
    segs = [
        (4.78, 0.56, "#cbd5e1", "Sink\n64"),
        (5.37, 1.38, "#93c5fd", "Semigroup\n512x (T2/T3)"),
        (6.78, 0.72, "#86efac", "Promoted\nRaw"),
        (7.53, 0.55, "#fde68a", "Recent"),
    ]
    for sx, sw, sfc, slbl in segs:
        _rbox(ax, sx, strip_y, sw, strip_h, fc=sfc, ec="#475569", lw=0.7, r=0.05, zorder=5)
        ax.text(sx + sw / 2.0, strip_y + strip_h / 2.0, slbl, ha="center", va="center", fontsize=5.9, fontweight="bold", color=INK, zorder=6)

    ax.text(
        4.78, 5.82,
        "• Dual-Slot + Separated-DC + log(m_b)\n"
        "• Zero-Breaker 0.0000% (max_ex -0.019)\n"
        "• 512-Slot Slab → 1M @ 9.59 GB VRAM",
        ha="left", va="center", fontsize=7.25, color="#1e293b", linespacing=1.34, zorder=5,
    )

    _arrow(ax, 6.43, 5.26, 6.43, 4.92, color=V7_EDGE, lw=1.7, ls="--")
    _card(
        ax, 4.64, 3.14, 3.58, 1.76,
        title="Live k8v4 + Async Promotion",
        badge="NEW v0.7",
        badge_w=0.98,
        tier="v7",
        lines=[
            "• Wired live into TorchRaggedKVCache",
            "• Dual-Stream CUDA H2D/Compute overlap",
            "• 256K CPU RAM: 8.13 → 3.31 GB (2.46x)",
            "• 32K–256K Recall 100% · LBv1 exact parity",
        ],
    )

    # --- Lane 3: Stage-2 Distill, Phase F/G & Parity Gate ---
    _card(
        ax, 8.94, 7.26, 3.84, 1.82,
        title="KV-Aware Salience + Stage-2",
        badge="NEW v0.7",
        badge_w=0.98,
        tier="v7",
        lines=[
            "• Zero-init Value-Res + Key-Contrast gate",
            "  (100% v0.4 safetensors backward compat)",
            "• 2-Chunk Top-K Logit-KL + CE + EMA + WSD",
            "• _ReadOnlyCacheView (safe GDN autograd)",
            "• KL 0.77 → 0.073 nats (-90.5%) in 15.1s",
        ],
    )
    _arrow(ax, 10.86, 7.26, 10.86, 6.96, color=V7_EDGE, lw=1.5)

    _card(
        ax, 8.94, 5.28, 3.84, 1.66,
        title="Phase E/F + Phase G MCQ",
        badge="NEW v0.7",
        badge_w=0.98,
        tier="v7",
        lines=[
            "• Q-Probe + Proximity Synergy + 2-Hop",
            "• Phase G Choice-Contrastive MCQ Rescue:",
            "  Strict zero-op on non-MCQ · covered-opt",
            "  zero-noise guard (LBv2 Ultra 83.3% held)",
        ],
    )
    _arrow(ax, 10.86, 5.28, 10.86, 4.98, color=ARROW_CLR, lw=1.5)

    _card(
        ax, 8.94, 3.14, 3.84, 1.82,
        title="Co-Refresh & ExStrata Gate",
        badge="v0.4 + v0.6",
        badge_w=1.08,
        tier="v6",
        lines=[
            "• Dispersed Quota + Boundary Snap (h=36)",
            "• Post-Sink DeltaNet Restore + bg_gate ≤ 0",
            "• ExStrata ε_A Parity Gate + Resumable",
            "  Checkpoints (resume_from / --force-fresh)",
            "• Zero-Breaker Audit: 0 / 5,632 violations",
        ],
    )

    # --- Lane 4: Fast Decode, CLI & Verified v0.7 Scorecard ---
    _card(
        ax, 13.50, 7.46, 3.18, 1.62,
        title="CUDAGraph Decode",
        badge="v0.3 + v0.4",
        badge_w=1.06,
        tier="v3",
        lines=[
            "• Single-Graph 32L + lm_head",
            "• ~60.0 tok/s (1K–512K)",
            "• 57.1 tok/s @ 1M (32/32 exact)",
            "• Mid-decode Circuit Breaker",
        ],
    )
    _card(
        ax, 13.50, 5.76, 3.18, 1.50,
        title="CLI & GGUF Pipeline",
        badge="v0.6.1",
        badge_w=0.80,
        tier="v6",
        lines=[
            "• lux gguf-run --backing-format k8v4",
            "  --async-prefetch (CPU-safe default)",
            "• lux giant-plan · --force-fresh",
        ],
    )

    # Verified v0.7 scorecard
    _rbox(ax, 13.50, 3.14, 3.18, 2.42, fc="#ffffff", ec=V7_EDGE, lw=2.0, r=0.14, zorder=3)
    _pill(ax, 13.62, 5.22, "v0.7 Measured (RTX 5070 Ti)", bg=V7_PILL, w=2.94, h=0.24, fontsize=6.9, zorder=6)
    ax.text(
        13.62, 4.14,
        "PR #12 Prefill  : +7.6% / +5.2% (-69MB)\n"
        "Live k8v4 256K  : 8.13→3.31 GB (2.46x)\n"
        "k8v4 32–256K    : 100% Recall (~9.5 GB)\n"
        "k8v4 LBv1 QA    : 83.3 / 52.9 (0 diff)\n"
        "Stage-2 Top256  : KL 0.77→0.073 (15.1s)\n"
        "Zero-Breaker    : 0/5,632 (0.0000%)\n"
        "LBv2 Ultra 144K : 83.3% @ 9.49 GB",
        ha="left", va="center", fontsize=6.95, fontweight="bold", color=INK, linespacing=1.38, zorder=5,
    )

    # Inter-lane horizontal arrows
    _arrow(ax, 3.92, 8.20, 4.64, 8.20, color=ARROW_CLR, lw=1.7)
    _arrow(ax, 3.92, 4.60, 4.64, 4.10, color=V7_EDGE, lw=1.6, rad=-0.08)
    _arrow(ax, 8.22, 6.20, 8.94, 8.10, color=V7_EDGE, lw=1.5, rad=-0.10)
    _arrow(ax, 8.94, 4.10, 8.22, 5.60, color=V4_EDGE, lw=1.4)
    _arrow(ax, 12.78, 3.90, 13.50, 8.00, color=ARROW_CLR, lw=1.5, rad=-0.12)

    # =========================================================================
    # Bottom Evolution Diff Strip: v0.4 -> v0.5 -> v0.6 -> v0.7 -> v1.0 Roadmap
    # =========================================================================
    ax.text(
        0.35, 2.58,
        "Release Evolution & Roadmap (v0.4 → v0.7 Measured, v1.0 Rust Runtime Target)",
        ha="left", va="center", fontsize=10.0, fontweight="bold", color=INK,
    )

    evo_cards = [
        (
            0.35, 3.12, "v4", "v0.4 — Speed + Ph.E",
            [
                "• Fast DeltaNet & 60 tok/s",
                "• 512-Slot Slab (1M 9.59GB)",
                "• Q-Probe + Co-Refresh",
                "→ Read 47.8 · 1M 313s",
            ],
        ),
        (
            3.70, 3.12, "v5", "v0.5 — Ph.F + HF",
            [
                "• Proximity + Rescue",
                "• Inkling2 / Qwen4 (1e-7)",
                "• lux gguf-run · 0 regr.",
                "→ Read 50.2 (101.8%)",
            ],
        ),
        (
            7.05, 3.12, "v6", "v0.6 — Strata / Shard",
            [
                "• KVA 75% (+25.3%)",
                "• Turn Cache (113.1x)",
                "• 7-Shard GGUF (322GB)",
                "→ KL 0.0024 · ExStrata",
            ],
        ),
        (
            10.40, 3.12, "v7", "v0.7 — Full Stack",
            [
                "• PR #12 lm_head Skip",
                "• Live k8v4 + Async 2.46x",
                "• Stage-2 KL -90.5% / Ph.G",
                "• DeepSeek MLA (<1e-5)",
            ],
        ),
        (
            13.75, 3.10, "v3", "v1.0 — Rust Plan",
            [
                "• Zero-Python lux-core",
                "• C ABI / Android / iOS",
                "• ggml / Vulkan / Metal",
                "• Python: calibrate only",
            ],
        ),
    ]
    for idx_e, (ex, ew, etier, etitle, elines) in enumerate(evo_cards):
        _card(
            ax, ex, 0.30, ew, 2.02,
            title=etitle,
            lines=elines,
            tier=etier,
            dashed=(idx_e == 4),
            title_size=8.4,
            body_size=7.15,
        )

    _arrow(ax, 3.49, 1.31, 3.68, 1.31, color=V5_EDGE, lw=1.9)
    _arrow(ax, 6.84, 1.31, 7.03, 1.31, color=V6_EDGE, lw=1.9)
    _arrow(ax, 10.19, 1.31, 10.38, 1.31, color=V7_EDGE, lw=2.1)
    _arrow(ax, 13.54, 1.31, 13.73, 1.31, color=V3_EDGE, lw=1.8, ls="--")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"Rendered {out_path}")
    return out_path


if __name__ == "__main__":
    render_lux_v07_architecture()

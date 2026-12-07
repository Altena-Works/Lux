"""Render Lux v0.3 (PHOTON-R) Paper-Style Architecture Diagram (300 DPI Light-Mode PNG, Zero SVG).

Visual design grammar modeled on clean academic hybrid-Transformer architecture diagrams:
  - Pure white canvas (#ffffff), crisp thin borders, soft academic pastel blocks
  - Left column: 32-layer 3:1 Hybrid macro stack (24 Gated DeltaNet + 8 Lux Full-Attention)
  - Bottom-right bar: 64-bit UTF-8 Byte-Engram Exact Index & 2-Hop Bridge
  - Right dashed zoom-in panel: Micro architecture of one 3x GDN + 1x Lux Full-Attn block

Usage:
    $env:CUDA_VISIBLE_DEVICES=""
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/render_lux_architecture.py
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


BG_WHITE = "#ffffff"
INK = "#1e293b"
MUTED = "#475569"
BORDER = "#334155"
DASH_COLOR = "#64748b"

LAVENDER_BG = "#e8d9ef"
SAGE_BG = "#eaf2e8"
SAGE_INNER = "#dfece0"
BLUE_BG = "#e7eff8"
BLUE_INNER = "#d9e7f6"
CORAL_BG = "#f2cece"
GOLD_BG = "#f6e3b4"
PILL_READ = "#f6c185"
PILL_WRITE = "#a9c9ef"


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str = "",
    *,
    sublabel: str = "",
    fc: str = "#ffffff",
    ec: str = BORDER,
    lw: float = 1.05,
    rad: float = 0.8,
    fontsize: float = 8.6,
    sub_fontsize: float = 6.7,
    bold: bool = False,
    zorder: int = 3,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if label and sublabel:
        ax.text(
            x + w / 2.0,
            y + h * 0.63,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=INK,
            zorder=zorder + 1,
        )
        ax.text(
            x + w / 2.0,
            y + h * 0.27,
            sublabel,
            ha="center",
            va="center",
            fontsize=sub_fontsize,
            color=MUTED,
            zorder=zorder + 1,
        )
    elif label:
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=INK,
            zorder=zorder + 1,
        )


def _node_box(ax: plt.Axes, x: float, y: float, w: float, h: float, n_circles: int = 1, *, zorder: int = 4) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.5",
        facecolor="#ffffff",
        edgecolor=BORDER,
        linewidth=1.0,
        zorder=zorder,
    )
    ax.add_patch(patch)
    r = min(h * 0.24, 0.80)
    if n_circles == 1:
        ax.add_patch(Circle((x + w / 2.0, y + h / 2.0), r, facecolor="#ffffff", edgecolor=BORDER, lw=0.95, zorder=zorder + 1))
    else:
        xs = [x + w * (i + 1) / (n_circles + 1) for i in range(n_circles)]
        for cx in xs:
            ax.add_patch(Circle((cx, y + h / 2.0), r, facecolor="#ffffff", edgecolor=BORDER, lw=0.95, zorder=zorder + 1))


def _arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    *,
    color: str = INK,
    lw: float = 1.0,
    zorder: int = 5,
    ms: float = 8.5,
) -> None:
    if len(pts) == 2:
        p = FancyArrowPatch(
            pts[0],
            pts[1],
            arrowstyle="-|>",
            mutation_scale=ms,
            linewidth=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
        ax.add_patch(p)
    else:
        xs = [q[0] for q in pts[:-1]]
        ys = [q[1] for q in pts[:-1]]
        ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
        p = FancyArrowPatch(
            pts[-2],
            pts[-1],
            arrowstyle="-|>",
            mutation_scale=ms,
            linewidth=lw,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
        ax.add_patch(p)


def _draw_micro_block(
    ax: plt.Axes,
    *,
    y0: float,
    bg_color: str,
    inner_color: str,
    title_top: str,
    title_sub: str,
    mult_label: str,
    left_caption: str,
    pill_r1: str,
    pill_w1: str,
    pill_r2: str,
    pill_w2: str,
    op1_title: str,
    op1_sub: str,
    op2_title: str,
    op2_sub: str,
    draw_incoming_stem: bool = False,
) -> tuple[float, float]:
    """Draw one clean micro-architecture container matching the reference layout with zero overlaps."""
    bx, bw, bh = 33.8, 62.2, 32.5
    _box(ax, bx, y0, bw, bh, "", fc=bg_color, ec=BORDER, lw=1.1, rad=2.3, zorder=2)

    if title_sub:
        ax.text(28.4, y0 + bh - 2.6, title_top, ha="center", va="center", fontsize=9.1, fontweight="bold", color=INK)
        ax.text(28.4, y0 + bh - 4.9, title_sub, ha="center", va="center", fontsize=7.5, color=MUTED)
    else:
        ax.text(28.4, y0 + bh - 3.2, title_top, ha="center", va="center", fontsize=9.3, fontweight="bold", color=INK)
    ax.text(28.4, y0 + bh * 0.50, mult_label, ha="center", va="center", fontsize=11.0, fontweight="bold", color=INK)

    # Row geometry (strictly non-overlapping vertical bands!)
    r1_y = y0 + 2.7   # 3.2h -> 5.9
    op1_y = y0 + 6.7  # 4.2h -> 10.9
    r2_y = y0 + 11.7  # 3.2h -> 14.9
    r3_y = y0 + 17.5  # 3.2h -> 20.7
    op2_y = y0 + 21.5 # 4.2h -> 25.7
    r4_y = y0 + 26.5  # 3.2h -> 29.7
    rh = 3.2
    oph = 4.2

    lx, lw_box = 36.2, 15.5
    stem_x = lx + lw_box / 2.0  # 43.95
    px, pw = 58.0, 14.8
    nx, nw = 75.8, 4.6
    opx, opw = 79.4, 14.8
    op_cx = opx + opw / 2.0     # 86.8

    # Left 4-circle state/arena boxes
    _node_box(ax, lx, r1_y, lw_box, rh, n_circles=4)
    _node_box(ax, lx, r2_y, lw_box, rh, n_circles=4)
    _node_box(ax, lx, r4_y, lw_box, rh, n_circles=4)

    # Captions positioned strictly to the RIGHT of stem_x so vertical arrows NEVER cross text!
    ax.text(stem_x + 1.1, y0 + 1.25, left_caption, ha="left", va="center", fontsize=7.3, fontweight="bold", color=MUTED)
    ax.text(op_cx, y0 + 1.25, "Hidden States", ha="center", va="center", fontsize=7.3, fontweight="bold", color=MUTED)

    # Center pills
    _box(ax, px, r1_y, pw, rh, pill_r1, fc=PILL_READ, fontsize=8.0, rad=0.6)
    _box(ax, px, r2_y, pw, rh, pill_w1, fc=PILL_WRITE, fontsize=7.9, rad=0.6)
    _box(ax, px, r3_y, pw, rh, pill_r2, fc=PILL_READ, fontsize=8.0, rad=0.6)
    _box(ax, px, r4_y, pw, rh, pill_w2, fc=PILL_WRITE, fontsize=8.0, rad=0.6)

    # Right single-circle join nodes (strictly separated vertically from op1/op2!)
    _node_box(ax, nx, r1_y, nw, rh, n_circles=1)
    _node_box(ax, nx, r2_y, nw, rh, n_circles=1)
    _node_box(ax, nx, r3_y, nw, rh, n_circles=1)
    _node_box(ax, nx, r4_y, nw, rh, n_circles=1)

    # Compute blocks (placed cleanly between node rows — ZERO overlap!)
    _box(ax, opx, op1_y, opw, oph, op1_title, sublabel=op1_sub, fc=inner_color, fontsize=8.1, sub_fontsize=6.4, rad=0.7)
    _box(ax, opx, op2_y, opw, oph, op2_title, sublabel=op2_sub, fc=CORAL_BG, fontsize=8.1, sub_fontsize=6.4, rad=0.7)

    # Optional clean incoming arrow from container bottom edge to Row 1
    if draw_incoming_stem:
        _arrow(ax, [(stem_x, y0), (stem_x, r1_y)], ms=7.5)

    # Lower sub-block arrows (Row 1 -> Op1 -> Row 2)
    cy1 = r1_y + rh / 2.0
    cy2 = r2_y + rh / 2.0
    _arrow(ax, [(lx + lw_box, cy1), (px, cy1)], ms=7.2)
    _arrow(ax, [(px + pw, cy1), (nx, cy1)], ms=7.2)
    _arrow(ax, [(nx + nw, cy1), (op_cx, cy1), (op_cx, op1_y)], ms=7.2)
    _arrow(ax, [(op_cx, op1_y + oph), (op_cx, cy2), (nx + nw, cy2)], ms=7.2)
    _arrow(ax, [(nx, cy2), (px + pw, cy2)], ms=7.2)
    _arrow(ax, [(px, cy2), (lx + lw_box, cy2)], ms=7.2)
    # Bypass stem into Write pill 1
    _arrow(ax, [(stem_x, r1_y + rh), (stem_x, y0 + 9.0), (px + pw / 2.0, y0 + 9.0), (px + pw / 2.0, r2_y)], ms=7.2)

    # Upper sub-block arrows (Row 2 -> Row 3 -> Op2 -> Row 4)
    cy3 = r3_y + rh / 2.0
    cy4 = r4_y + rh / 2.0
    _arrow(ax, [(stem_x, r2_y + rh), (stem_x, cy3), (px, cy3)], ms=7.2)
    _arrow(ax, [(px + pw, cy3), (nx, cy3)], ms=7.2)
    _arrow(ax, [(nx + nw, cy3), (op_cx, cy3), (op_cx, op2_y)], ms=7.2)
    _arrow(ax, [(op_cx, op2_y + oph), (op_cx, cy4), (nx + nw, cy4)], ms=7.2)
    _arrow(ax, [(nx, cy4), (px + pw, cy4)], ms=7.2)
    _arrow(ax, [(px, cy4), (lx + lw_box, cy4)], ms=7.2)
    # Bypass stem into Write pill 2
    _arrow(ax, [(stem_x, cy3), (stem_x, y0 + 23.8), (px + pw / 2.0, y0 + 23.8), (px + pw / 2.0, r4_y)], ms=7.2)

    return stem_x, r4_y + rh


def render_lux_v03_architecture(out_path: str | Path, dpi: int = 300) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "BIZ UDPGothic", "Meiryo"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(13.6, 11.4), dpi=dpi)
    fig.patch.set_facecolor(BG_WHITE)
    ax.set_facecolor(BG_WHITE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 103.5)
    ax.axis("off")

    # Clean Title
    ax.text(
        1.5,
        101.4,
        "Lux v0.3 (PHOTON-R) — Hybrid Architecture (Qwen3.5-4B · Frozen Base Weights)",
        ha="left",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color=INK,
    )

    # Bottom Inputs & Lavender Bars
    ax.text(9.7, 1.8, "Input Tokens", ha="center", va="center", fontsize=9.2, fontweight="bold", color=INK)
    _arrow(ax, [(9.7, 3.0), (9.7, 5.8)])
    _arrow(ax, [(9.7, 4.1), (62.0, 4.1), (62.0, 5.8)])

    _box(ax, 1.5, 5.8, 18.0, 6.0, "Vocabulary Embedding", fc=LAVENDER_BG, fontsize=8.6, rad=0.9)
    _box(
        ax,
        26.0,
        5.8,
        72.0,
        6.0,
        "64-bit UTF-8 Byte-Engram Index & 2-Hop Bridge",
        sublabel="Tokenizer-Agnostic Rolling Hash · Quadratic IDF",
        fc=LAVENDER_BG,
        fontsize=9.1,
        sub_fontsize=7.3,
        rad=0.9,
    )

    # Left Macro Stack (32-Layer 3:1 Hybrid)
    stack_x = 2.8
    stack_w = 13.8
    layer_h = 3.65
    layer_gap = 1.45
    y_cur = 15.6
    stack_specs = [
        ("GDN Layer", SAGE_BG),
        ("GDN Layer", SAGE_BG),
        ("GDN Layer", SAGE_BG),
        ("Lux Full-Attn", BLUE_BG),
        ("GDN Layer", SAGE_BG),
        ("GDN Layer", SAGE_BG),
        ("GDN Layer", SAGE_BG),
        ("Lux Full-Attn", BLUE_BG),
        ("GDN Layer", SAGE_BG),
        ("GDN Layer", SAGE_BG),
        ("GDN Layer", SAGE_BG),
        ("Lux Full-Attn", BLUE_BG),
    ]

    _arrow(ax, [(9.7, 11.8), (9.7, y_cur)])
    zoom_y0 = 0.0
    zoom_y1 = 0.0
    layer_centers_y: list[float] = []
    for idx, (lbl, col) in enumerate(stack_specs):
        _box(ax, stack_x, y_cur, stack_w, layer_h, lbl, fc=col, fontsize=8.0, rad=0.55)
        layer_centers_y.append(y_cur + layer_h / 2.0)
        if idx == 4:
            zoom_y0 = y_cur - 0.85
        if idx == 7:
            zoom_y1 = y_cur + layer_h + 0.85
        nxt_y = y_cur + layer_h + layer_gap
        _arrow(ax, [(stack_x + stack_w / 2.0, y_cur + layer_h), (stack_x + stack_w / 2.0, nxt_y)], ms=7.2)
        y_cur = nxt_y

    _box(ax, stack_x, y_cur, stack_w, 3.2, "• • •   (32 Layers)", fc="#ffffff", fontsize=8.0, bold=True, rad=0.6)
    top_stack_y = y_cur + 3.2

    zoom_left = Rectangle(
        (stack_x - 1.1, zoom_y0),
        stack_w + 2.2,
        zoom_y1 - zoom_y0,
        fill=False,
        edgecolor=DASH_COLOR,
        linestyle="--",
        linewidth=1.25,
        zorder=6,
    )
    ax.add_patch(zoom_left)

    _arrow(ax, [(26.0, 8.8), (21.4, 8.8), (21.4, layer_centers_y[3]), (stack_x + stack_w, layer_centers_y[3])], ms=7.2)

    # Right Dashed Zoom Panel
    panel_x, panel_y, panel_w, panel_h = 23.0, 14.8, 75.0, 71.2
    zoom_panel = Rectangle(
        (panel_x, panel_y),
        panel_w,
        panel_h,
        fill=False,
        edgecolor=DASH_COLOR,
        linestyle="--",
        linewidth=1.3,
        zorder=2,
    )
    ax.add_patch(zoom_panel)
    ax.plot([stack_x + stack_w + 1.1, panel_x], [zoom_y1, panel_y + panel_h], linestyle="--", color=DASH_COLOR, lw=1.05, zorder=2)
    ax.plot([stack_x + stack_w + 1.1, panel_x], [zoom_y0, panel_y], linestyle="--", color=DASH_COLOR, lw=1.05, zorder=2)

    # Micro Block 1: GDN Layer (3x)
    stem_x, gdn_top_y = _draw_micro_block(
        ax,
        y0=16.5,
        bg_color=SAGE_BG,
        inner_color=SAGE_INNER,
        title_top="GDN Layer",
        title_sub="",
        mult_label="3×",
        left_caption="Static DeltaNet State",
        pill_r1="State Read",
        pill_w1="In-Place cuBLAS",
        pill_r2="RMSNorm",
        pill_w2="Residual Sync",
        op1_title="Gated DeltaNet",
        op1_sub="Zero-Alloc baddbmm",
        op2_title="Frozen FFN",
        op2_sub="SwiGLU",
        draw_incoming_stem=True,
    )

    # Micro Block 2: Lux Full-Attn Layer (1x)
    lux_y0 = 51.8
    _, lux_top_y = _draw_micro_block(
        ax,
        y0=lux_y0,
        bg_color=BLUE_BG,
        inner_color=BLUE_INNER,
        title_top="Lux Full-Attn",
        title_sub="(PHOTON-R)",
        mult_label="1×",
        left_caption="Static BF16 KV Arena",
        pill_r1="Dispersed Read",
        pill_w1="Semigroup Write",
        pill_r2="Residual Merge",
        pill_w2="Arena Sync",
        op1_title="Gated Full Attn",
        op1_sub="Zero-Breaker 0.0000%",
        op2_title="Frozen FFN",
        op2_sub="SwiGLU",
        draw_incoming_stem=False,
    )

    # Inter-block vertical arrow (GDN top 4-circle -> Lux bottom 4-circle)
    _arrow(ax, [(stem_x, gdn_top_y), (stem_x, lux_y0 + 2.7)], ms=8.0)

    # Top Head Row (strictly aligned on stem_x = 43.95!)
    _box(
        ax,
        1.8,
        92.4,
        20.0,
        6.0,
        "CUDAGraph Engine",
        sublabel="32L Single-Graph · 56.6 tok/s",
        fc=GOLD_BG,
        fontsize=8.9,
        sub_fontsize=6.9,
        bold=True,
        rad=0.9,
    )
    _arrow(ax, [(stack_x + stack_w / 2.0, top_stack_y), (stack_x + stack_w / 2.0, 92.4)])

    mid_top_y = 89.2
    _arrow(ax, [(stack_x + stack_w / 2.0, mid_top_y), (25.5, mid_top_y)])
    _box(
        ax,
        25.5,
        87.3,
        13.2,
        3.8,
        "Co-Refresh",
        sublabel="24 GDN + 8 Attn",
        fc=PILL_READ,
        fontsize=8.0,
        sub_fontsize=6.3,
        rad=0.65,
    )
    join_w = 4.6
    join_x = stem_x - join_w / 2.0
    _arrow(ax, [(38.7, mid_top_y), (join_x, mid_top_y)], ms=7.8)
    _node_box(ax, join_x, 87.4, join_w, 3.6, n_circles=1)
    # Straight vertical stem directly from Lux Full-Attn top 4-circle box -> ○ -> Prediction Head!
    _arrow(ax, [(stem_x, lux_top_y), (stem_x, 87.4)], ms=7.8)
    _arrow(ax, [(stem_x, 91.0), (stem_x, 92.4)], ms=7.8)
    pred_w = 22.8
    _box(
        ax,
        stem_x - pred_w / 2.0,
        92.4,
        pred_w,
        6.0,
        "Prediction Head",
        sublabel="Frozen lm_head",
        fc=GOLD_BG,
        fontsize=9.1,
        sub_fontsize=7.0,
        bold=True,
        rad=0.9,
    )

    fig.tight_layout(pad=0.35)
    fig.savefig(out, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    return out


if __name__ == "__main__":
    p = render_lux_v03_architecture("D:/works/photon-r/figures/measured/lux_v03_architecture.png", dpi=300)
    print(f"[SAVED] {p}")

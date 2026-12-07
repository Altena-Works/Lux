"""Render Lux v0.3 (PHOTON-R) Paper-Style Architecture Diagram (300 DPI Light-Mode PNG, Zero SVG).

Follows the user's reference paper-diagram aesthetic (pure white canvas, soft pastel palette,
left 3:1 hybrid macro stack, dashed zoom-in panel, orange Read / blue Write pills, orthogonal arrows)
while accurately depicting Lux v0.3's true single-residual dataflow:
  - Standard single frozen residual stream (+ add nodes) through Gated DeltaNet / Full-Attn & Frozen FFN
  - Static DeltaNet State ([conv] [recurrent S]) connected ONLY to Gated DeltaNet
  - Static BF16 KV Arena ([Sink | Semigroup | Raw | Recent]) connected ONLY to Gated Full Attn
  - Bottom 64-bit UTF-8 Byte-Engram Index routing directly into Router Read & Promote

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
SAGE_INNER = "#d9ead9"
BLUE_BG = "#e7eff8"
BLUE_INNER = "#d4e5f7"
CORAL_BG = "#f2cece"
GOLD_BG = "#f6e3b4"
PILL_READ = "#f6c185"
PILL_WRITE = "#a9c9ef"

SLOT_SINK = "#e2e8f0"
SLOT_SEMI = "#bfdbfe"
SLOT_RAW = "#fed7aa"
SLOT_REC = "#dcfce7"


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
            y + h * 0.64,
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


def _plus_node(ax: plt.Axes, cx: float, cy: float, r: float = 1.25, *, zorder: int = 6) -> None:
    ax.add_patch(Circle((cx, cy), r, facecolor="#ffffff", edgecolor=BORDER, lw=1.05, zorder=zorder))
    ax.text(cx, cy + 0.04, "+", ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK, zorder=zorder + 1)


def _arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    *,
    color: str = INK,
    lw: float = 1.05,
    ls: str = "-",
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
            linestyle=ls,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
        ax.add_patch(p)
    else:
        xs = [q[0] for q in pts[:-1]]
        ys = [q[1] for q in pts[:-1]]
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
        p = FancyArrowPatch(
            pts[-2],
            pts[-1],
            arrowstyle="-|>",
            mutation_scale=ms,
            linewidth=lw,
            linestyle=ls,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
        ax.add_patch(p)


def render_lux_v03_architecture(out_path: str | Path, dpi: int = 300) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "BIZ UDPGothic", "Meiryo"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(14.0, 11.2), dpi=dpi)
    fig.patch.set_facecolor(BG_WHITE)
    ax.set_facecolor(BG_WHITE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 103.5)
    ax.axis("off")

    # =========================================================================
    # Title
    # =========================================================================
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

    # =========================================================================
    # Bottom Inputs & Lavender Bars
    # =========================================================================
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
        sublabel="Tokenizer-Agnostic Rolling Hash · Quadratic IDF · CPU Resident",
        fc=LAVENDER_BG,
        fontsize=9.0,
        sub_fontsize=7.3,
        rad=0.9,
    )

    # =========================================================================
    # Left Macro Stack (32-Layer 3:1 Hybrid: 24 GDN + 8 Lux Full-Attn)
    # =========================================================================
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

    # Byte-Engram -> first Lux Full-Attn on macro stack
    _arrow(ax, [(26.0, 8.8), (21.2, 8.8), (21.2, layer_centers_y[3]), (stack_x + stack_w, layer_centers_y[3])], ms=7.2)

    # =========================================================================
    # Right Dashed Zoom Panel (True Single-Residual Lux v0.3 Micro Architecture)
    # =========================================================================
    panel_x, panel_y, panel_w, panel_h = 23.2, 14.8, 74.8, 71.2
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

    # Shared right-hand layout: State/Arena (left) <-> Pills (center) <-> Compute (right-center) <-> Residual Spine (far right)
    # Putting the vertical Residual Stream spine on the FAR RIGHT guarantees ZERO arrow crossings!
    op_x = 73.2      # Frozen compute blocks (Gated DeltaNet / Gated Full Attn / Frozen FFN)
    op_w = 15.0
    op_cx = op_x + op_w / 2.0  # 80.7
    res_x = 92.2     # Far-right vertical Residual Stream spine (zero crossings!)

    # -------------------------------------------------------------------------
    # Bottom Micro Block: GDN Layer (3x)
    # -------------------------------------------------------------------------
    g_x, g_y, g_w, g_h = 32.8, 16.5, 63.4, 32.0
    _box(ax, g_x, g_y, g_w, g_h, "", fc=SAGE_BG, ec=BORDER, lw=1.1, rad=2.3, zorder=2)
    ax.text(28.0, g_y + g_h - 3.2, "GDN Layer", ha="center", va="center", fontsize=9.3, fontweight="bold", color=INK)
    ax.text(28.0, g_y + g_h * 0.50, "3×", ha="center", va="center", fontsize=11.0, fontweight="bold", color=INK)

    # Left memory card: Static DeltaNet State (2 concrete labelled compartments!)
    st_x, st_y, st_w, st_h = 34.8, 20.4, 21.0, 12.6
    _box(ax, st_x, st_y, st_w, st_h, "", fc="#ffffff", ec=BORDER, lw=1.05, rad=1.0, zorder=3)
    ax.text(st_x + st_w / 2.0, st_y + st_h - 2.0, "Static DeltaNet State", ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK, zorder=4)
    ax.text(st_x + st_w / 2.0, st_y + st_h - 4.0, "Fixed data_ptr · 24 Layers", ha="center", va="center", fontsize=6.7, color=MUTED, zorder=4)
    _box(ax, st_x + 1.2, st_y + 1.5, 8.6, 5.2, "conv_state", sublabel="1D Causal", fc=SLOT_SINK, fontsize=7.4, sub_fontsize=6.2, rad=0.55, zorder=4)
    _box(ax, st_x + 10.8, st_y + 1.5, 9.0, 5.2, "recurrent S", sublabel="In-Place FP32", fc=SLOT_REC, fontsize=7.4, sub_fontsize=6.2, rad=0.55, zorder=4)

    # Center Read / Write pills between Static DeltaNet State and Gated DeltaNet
    _box(ax, 58.6, 28.0, 12.6, 3.6, "State Read", fc=PILL_READ, fontsize=7.9, rad=0.6, zorder=4)
    _box(ax, 58.6, 21.4, 12.6, 3.6, "In-Place Write", fc=PILL_WRITE, fontsize=7.8, rad=0.6, zorder=4)

    # Right frozen compute blocks inside GDN Layer
    _box(ax, op_x, 22.8, op_w, 7.2, "Gated DeltaNet", sublabel="Zero-Alloc baddbmm", fc=SAGE_INNER, fontsize=8.3, sub_fontsize=6.6, bold=True, rad=0.8, zorder=4)
    _box(ax, op_x, 38.2, op_w, 6.2, "Frozen FFN", sublabel="SwiGLU · Residual Only", fc=CORAL_BG, fontsize=8.3, sub_fontsize=6.5, bold=True, rad=0.8, zorder=4)

    # Clean single Residual Stream spine on far right through GDN Layer (ZERO arrow crossings!)
    ax.text(res_x, g_y + 1.4, "Residual (1×)", ha="center", va="center", fontsize=7.1, fontweight="bold", color=MUTED)
    _arrow(ax, [(res_x, g_y + 2.4), (res_x, 33.4)], ms=7.8)  # Bottom -> first (+)
    _plus_node(ax, res_x, 34.7)
    _arrow(ax, [(res_x, 36.0), (res_x, 45.2)], ms=7.8)  # first (+) -> second (+)
    _plus_node(ax, res_x, 46.5)

    # Branch left from Residual Spine into Gated DeltaNet & merge back to first (+)
    _arrow(ax, [(res_x, 20.0), (op_cx, 20.0), (op_cx, 22.8)], ms=7.5)
    _arrow(ax, [(op_cx, 30.0), (op_cx, 34.7), (res_x - 1.3, 34.7)], ms=7.5)
    # Branch left from Residual Spine into Frozen FFN & merge back to second (+) — strictly residual only!
    _arrow(ax, [(res_x, 36.5), (op_cx, 36.5), (op_cx, 38.2)], ms=7.5)
    _arrow(ax, [(op_cx, 44.4), (op_cx, 46.5), (res_x - 1.3, 46.5)], ms=7.5)

    # State Read (State -> Gated DeltaNet) & In-Place Write (Gated DeltaNet -> State) — straight, ZERO crossings!
    _arrow(ax, [(st_x + st_w, 29.8), (58.6, 29.8)], ms=7.2)
    _arrow(ax, [(71.2, 29.8), (72.2, 29.8), (72.2, 28.0), (op_x, 28.0)], ms=7.2)
    _arrow(ax, [(op_x, 24.4), (72.2, 24.4), (72.2, 23.2), (71.2, 23.2)], ms=7.2)
    _arrow(ax, [(58.6, 23.2), (st_x + st_w, 23.2)], ms=7.2)

    # -------------------------------------------------------------------------
    # Top Micro Block: Lux Full-Attn Layer (1x)
    # -------------------------------------------------------------------------
    q_x, q_y, q_w, q_h = 32.8, 51.4, 63.4, 33.0
    _box(ax, q_x, q_y, q_w, q_h, "", fc=BLUE_BG, ec=BORDER, lw=1.1, rad=2.3, zorder=2)
    ax.text(28.0, q_y + q_h - 2.6, "Lux Full-Attn", ha="center", va="center", fontsize=9.1, fontweight="bold", color=INK)
    ax.text(28.0, q_y + q_h - 4.9, "(PHOTON-R)", ha="center", va="center", fontsize=7.5, color=MUTED)
    ax.text(28.0, q_y + q_h * 0.50, "1×", ha="center", va="center", fontsize=11.0, fontweight="bold", color=INK)

    # Residual spine continuation from GDN Layer -> Lux Full-Attn Layer
    _arrow(ax, [(res_x, 47.8), (res_x, 69.2)], ms=7.8)
    _plus_node(ax, res_x, 70.5)
    _arrow(ax, [(res_x, 71.8), (res_x, 80.7)], ms=7.8)
    _plus_node(ax, res_x, 82.0)

    # Left memory card: Static BF16 KV Arena (actual 4-segment ragged layout!)
    ar_x, ar_y, ar_w, ar_h = 34.8, 55.2, 21.8, 14.8
    _box(ax, ar_x, ar_y, ar_w, ar_h, "", fc="#ffffff", ec=BORDER, lw=1.05, rad=1.0, zorder=3)
    ax.text(ar_x + ar_w / 2.0, ar_y + ar_h - 2.0, "Static BF16 KV Arena", ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK, zorder=4)
    ax.text(ar_x + ar_w / 2.0, ar_y + ar_h - 4.1, "Sched A · 283.6x @ 512K · 321.9x @ 1M", ha="center", va="center", fontsize=6.4, color=MUTED, zorder=4)
    # 4 labelled KV Arena partitions (2x2 clean grid inside Arena card!)
    _box(ax, ar_x + 1.0, ar_y + 5.6, 9.5, 4.1, "Tier-0 Sink", sublabel="64 tok", fc=SLOT_SINK, fontsize=7.1, sub_fontsize=6.0, rad=0.45, zorder=4)
    _box(ax, ar_x + 11.3, ar_y + 5.6, 9.5, 4.1, "Semigroup", sublabel="G=16/32 (Δ_DC=0)", fc=SLOT_SEMI, fontsize=7.1, sub_fontsize=5.8, rad=0.45, zorder=4)
    _box(ax, ar_x + 1.0, ar_y + 1.0, 9.5, 4.1, "Promoted Raw", sublabel="Dispersed Quota", fc=SLOT_RAW, fontsize=7.0, sub_fontsize=5.8, rad=0.45, zorder=4)
    _box(ax, ar_x + 11.3, ar_y + 1.0, 9.5, 4.1, "Recent Win", sublabel="O(1) Append", fc=SLOT_REC, fontsize=7.0, sub_fontsize=5.9, rad=0.45, zorder=4)

    # Center Read / Write pills between KV Arena and Gated Full Attn
    _box(ax, 58.6, 63.8, 12.6, 4.4, "Router Read", sublabel="Promote · 0% Breaker", fc=PILL_READ, fontsize=7.8, sub_fontsize=5.9, rad=0.6, zorder=4)
    _box(ax, 58.6, 56.2, 12.6, 4.4, "Semigroup Write", sublabel="Dual-Slot C_b=32", fc=PILL_WRITE, fontsize=7.5, sub_fontsize=5.9, rad=0.6, zorder=4)

    # Right frozen compute blocks inside Lux Full-Attn Layer
    _box(ax, op_x, 58.2, op_w, 7.6, "Gated Full Attn", sublabel="Frozen Q/K/V/O · SDPA", fc=BLUE_INNER, fontsize=8.2, sub_fontsize=6.5, bold=True, rad=0.8, zorder=4)
    _box(ax, op_x, 73.6, op_w, 6.2, "Frozen FFN", sublabel="SwiGLU · Residual Only", fc=CORAL_BG, fontsize=8.3, sub_fontsize=6.5, bold=True, rad=0.8, zorder=4)

    # Branch left from Residual Spine into Gated Full Attn & back to first (+)
    _arrow(ax, [(res_x, 54.6), (op_cx, 54.6), (op_cx, 58.2)], ms=7.5)
    _arrow(ax, [(op_cx, 65.8), (op_cx, 70.5), (res_x - 1.3, 70.5)], ms=7.5)
    # Branch left from Residual Spine into Frozen FFN & back to second (+) — strictly residual only!
    _arrow(ax, [(res_x, 72.2), (op_cx, 72.2), (op_cx, 73.6)], ms=7.5)
    _arrow(ax, [(op_cx, 79.8), (op_cx, 82.0), (res_x - 1.3, 82.0)], ms=7.5)

    # Router Read (Arena -> Full Attn) & Semigroup Write (Full Attn -> Arena) — ZERO crossings!
    _arrow(ax, [(ar_x + ar_w, 66.0), (58.6, 66.0)], ms=7.2)
    _arrow(ax, [(71.2, 66.0), (72.2, 66.0), (72.2, 63.6), (op_x, 63.6)], ms=7.2)
    _arrow(ax, [(op_x, 60.0), (72.2, 60.0), (72.2, 58.4), (71.2, 58.4)], ms=7.2)
    _arrow(ax, [(58.6, 58.4), (ar_x + ar_w, 58.4)], ms=7.2)

    # Clean self-contained Byte-Engram input into Router Read inside Lux Full-Attn (no dead-end frame stub!)
    _arrow(ax, [(64.9, 71.2), (64.9, 68.2)], color=DASH_COLOR, lw=1.0, ls="--", ms=7.2)
    ax.text(64.9, 72.5, "from Byte-Engram\n(Exact & 2-Hop)", ha="center", va="center", fontsize=6.6, color=MUTED, linespacing=1.15)

    # =========================================================================
    # Top Head Row (CUDAGraph Engine + Co-Refresh + Prediction Head)
    # =========================================================================
    _box(
        ax,
        1.8,
        92.2,
        20.2,
        6.0,
        "CUDAGraph Engine",
        sublabel="32L Single-Graph · 56.6 tok/s",
        fc=GOLD_BG,
        fontsize=8.9,
        sub_fontsize=6.9,
        bold=True,
        rad=0.9,
    )
    _arrow(ax, [(stack_x + stack_w / 2.0, top_stack_y), (stack_x + stack_w / 2.0, 92.2)])

    # Co-Refresh pill bridging Macro Stack & Residual Exit -> Prediction Head
    mid_top_y = 89.0
    _arrow(ax, [(stack_x + stack_w / 2.0, mid_top_y), (40.0, mid_top_y)])
    _box(
        ax,
        40.0,
        87.1,
        19.6,
        3.8,
        "Hybrid Co-Refresh",
        sublabel="Promoted Spans → 24 GDN + 8 Attn",
        fc=PILL_READ,
        fontsize=7.9,
        sub_fontsize=6.1,
        rad=0.65,
    )
    _arrow(ax, [(59.6, mid_top_y), (res_x - 1.3, mid_top_y)], ms=7.8)
    _plus_node(ax, res_x, mid_top_y)
    # Straight vertical residual exit from Lux Full-Attn top (+) -> Co-Refresh (+) -> Prediction Head!
    _arrow(ax, [(res_x, 83.3), (res_x, mid_top_y - 1.3)], ms=7.8)
    _arrow(ax, [(res_x, mid_top_y + 1.3), (res_x, 92.2)], ms=7.8)
    # Prediction Head positioned cleanly above top (+) while staying well inside [0..100] canvas!
    pred_w = 22.0
    pred_x = min(98.0 - pred_w, res_x - pred_w / 2.0)
    _box(
        ax,
        pred_x,
        92.2,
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

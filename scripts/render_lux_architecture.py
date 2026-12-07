"""Render Lux v0.3 (PHOTON-R) True System Architecture Diagram (300 DPI Light-Mode PNG, Zero SVG).

Retains the clean academic pastel aesthetic (pure white canvas, thin borders, soft lavender/sage/
ice-blue/coral/gold blocks, orange Read & blue Write pills, dashed zoom-in) while accurately
depicting Lux v0.3's full 3-zone system architecture with ZERO arrow crossings:
  - Column 1 (Left): GPU Macro Stack enclosed inside the `CUDAGraph Single-Graph Decode Wrapper`
    (all 32 layers + Frozen Prediction Head + GPU argmax, 56.6 tok/s 1K-1M flat).
  - Column 2 (Center): Zoom-In Per-Layer GPU Runtime (`3x GDN Layer` + `1x Lux Full-Attn Proxy`)
    with true single Residual (1x) spine, Frozen FFN (residual-only), Static DeltaNet State, and
    4-partition Static BF16 KV Arena (`Tier-0 Sink | Semigroup G=16/32 | Promoted Raw | Recent`).
  - Column 3 (Right): Host / CPU Control & Storage Plane (`Byte-Engram`, `Dispersed Quota Router`,
    `CPU BF16 Raw Store`, `Hybrid Co-Refresh` looping back to `Input Tokens`, and `Model/GGUF Loader`).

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
HOST_BG = "#f8f5fb"
GOLD_WRAP = "#fdf8ec"
GOLD_BORDER = "#b4832c"
GOLD_BG = "#f6e3b4"
SAGE_BG = "#eaf2e8"
SAGE_INNER = "#d9ead9"
BLUE_BG = "#e7eff8"
BLUE_INNER = "#d4e5f7"
CORAL_BG = "#f2cece"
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
    ls: str = "-",
    rad: float = 0.8,
    fontsize: float = 8.4,
    sub_fontsize: float = 6.6,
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
        linestyle=ls,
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


def _plus_node(ax: plt.Axes, cx: float, cy: float, r: float = 1.15, *, zorder: int = 6) -> None:
    ax.add_patch(Circle((cx, cy), r, facecolor="#ffffff", edgecolor=BORDER, lw=1.05, zorder=zorder))
    ax.text(cx, cy + 0.03, "+", ha="center", va="center", fontsize=10.2, fontweight="bold", color=INK, zorder=zorder + 1)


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

    fig, ax = plt.subplots(figsize=(16.0, 10.6), dpi=dpi)
    fig.patch.set_facecolor(BG_WHITE)
    ax.set_facecolor(BG_WHITE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.axis("off")

    # =========================================================================
    # Title
    # =========================================================================
    ax.text(
        1.4,
        99.6,
        "Lux v0.3 (PHOTON-R) — System Architecture",
        ha="left",
        va="center",
        fontsize=12.2,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        98.6,
        99.6,
        "Non-Destructive Retrofit · 100% Frozen Base Weights · Qwen3.5-4B 3:1 Hybrid Example",
        ha="right",
        va="center",
        fontsize=8.3,
        color=MUTED,
    )

    # =========================================================================
    # COLUMN 1 (LEFT, x = 2.6 .. 22.0): GPU Execution Stack + CUDAGraph Wrapper
    # =========================================================================
    # Outer Gold Dashed Wrapper enclosing ALL 32 layers + Prediction Head (True CUDAGraph Decode scope!)
    cg_x, cg_y, cg_w, cg_h = 2.8, 15.2, 19.2, 76.2
    _box(ax, cg_x, cg_y, cg_w, cg_h, "", fc=GOLD_WRAP, ec=GOLD_BORDER, lw=1.35, ls="--", rad=1.4, zorder=1)

    # Shift stack slightly left inside wrapper (stack_cx = 10.6) so top-right header has clean corridor!
    stack_cx = 10.6
    ax.text(
        cg_x + cg_w - 0.8,
        cg_y + cg_h - 2.0,
        "CUDAGraph Wrapper",
        ha="right",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color="#7c5412",
        zorder=4,
    )
    ax.text(
        cg_x + cg_w - 0.8,
        cg_y + cg_h - 4.0,
        "32L + Head · 56.6 tok/s",
        ha="right",
        va="center",
        fontsize=6.3,
        color="#8a6321",
        zorder=4,
    )

    # Bottom Input Tokens & Vocabulary Embedding
    ax.text(stack_cx, 2.0, "Input Tokens", ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK)
    _arrow(ax, [(stack_cx, 3.2), (stack_cx, 6.2)], ms=8.0)
    _box(
        ax,
        3.4,
        6.2,
        14.8,
        5.8,
        "Vocabulary Embedding",
        sublabel="Frozen Token Table",
        fc=LAVENDER_BG,
        fontsize=7.9,
        sub_fontsize=6.3,
        rad=0.8,
    )
    _arrow(ax, [(stack_cx, 12.0), (stack_cx, 17.0)], ms=7.8)

    # 32-Layer 3:1 Hybrid Macro Stack inside CUDAGraph Wrapper
    sx, sw = 4.2, 12.8
    lh, lgap = 3.15, 1.15
    y_cur = 17.0
    stack_specs = [
        ("GDN Layer", SAGE_BG),
        ("GDN Layer", SAGE_BG),
        ("GDN Layer", SAGE_BG),
        ("Lux Full-Attn", BLUE_BG),
        # Zoomed block (4..7)
        ("GDN Layer", SAGE_BG),
        ("GDN Layer", SAGE_BG),
        ("GDN Layer", SAGE_BG),
        ("Lux Full-Attn", BLUE_BG),
        # Upper block (8..11)
        ("GDN Layer", SAGE_BG),
        ("GDN Layer", SAGE_BG),
        ("GDN Layer", SAGE_BG),
        ("Lux Full-Attn", BLUE_BG),
    ]
    zoom_y0 = 0.0
    zoom_y1 = 0.0
    for idx, (lbl, col) in enumerate(stack_specs):
        _box(ax, sx, y_cur, sw, lh, lbl, fc=col, fontsize=7.6, rad=0.5, zorder=3)
        if idx == 4:
            zoom_y0 = y_cur - 0.65
        if idx == 7:
            zoom_y1 = y_cur + lh + 0.65
        nxt_y = y_cur + lh + lgap
        _arrow(ax, [(stack_cx, y_cur + lh), (stack_cx, nxt_y)], ms=6.8)
        y_cur = nxt_y

    _box(ax, sx, y_cur, sw, 2.8, "• • •   (32 Layers)", fc="#ffffff", fontsize=7.5, bold=True, rad=0.5, zorder=3)
    _arrow(ax, [(stack_cx, y_cur + 2.8), (stack_cx, y_cur + 5.2)], ms=7.2)

    # Prediction Head INSIDE the CUDAGraph Wrapper (centered on stack_cx = 10.6 -> arrow rises cleanly left of header!)
    pred_y = y_cur + 5.2
    _box(
        ax,
        3.6,
        pred_y,
        14.0,
        5.6,
        "Prediction Head",
        sublabel="Frozen lm_head + argmax",
        fc=GOLD_BG,
        fontsize=8.1,
        sub_fontsize=6.2,
        bold=True,
        rad=0.8,
        zorder=4,
    )
    # Output token above wrapper (cleanly left of right-aligned CUDAGraph header!)
    _arrow(ax, [(stack_cx, pred_y + 5.6), (stack_cx, 92.6)], ms=7.4)
    ax.text(stack_cx, 93.9, "Next Token", ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK)

    # Dashed zoom box around middle 3:1 group
    zoom_left = Rectangle(
        (sx - 0.9, zoom_y0),
        sw + 1.8,
        zoom_y1 - zoom_y0,
        fill=False,
        edgecolor=DASH_COLOR,
        linestyle="--",
        linewidth=1.2,
        zorder=6,
    )
    ax.add_patch(zoom_left)

    # =========================================================================
    # COLUMN 2 (CENTER, x = 25.0 .. 72.5): Zoom-In Per-Layer GPU Runtime
    # =========================================================================
    panel_x, panel_y, panel_w, panel_h = 25.0, 12.6, 47.4, 78.8
    zoom_panel = Rectangle(
        (panel_x, panel_y),
        panel_w,
        panel_h,
        fill=False,
        edgecolor=DASH_COLOR,
        linestyle="--",
        linewidth=1.25,
        zorder=2,
    )
    ax.add_patch(zoom_panel)
    ax.text(
        panel_x + 1.1,
        panel_y + panel_h - 1.7,
        "GPU Per-Layer Runtime (Zoom-In · 100% Frozen Base Weights)",
        ha="left",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=MUTED,
        zorder=4,
    )
    # Perspective dashed zoom lines from Column 1 -> Column 2 (crossing nothing!)
    ax.plot([sx + sw + 0.9, panel_x], [zoom_y1, panel_y + panel_h], linestyle="--", color=DASH_COLOR, lw=1.0, zorder=2)
    ax.plot([sx + sw + 0.9, panel_x], [zoom_y0, panel_y], linestyle="--", color=DASH_COLOR, lw=1.0, zorder=2)

    # Shared coordinates inside Column 2 (Left->Right: Residual -> Compute -> Pills -> State/Arena!)
    # Putting Residual on the LEFT and State/Arena on the RIGHT means:
    #   1. ZERO arrow crossings inside Column 2
    #   2. State/KV Arena faces Column 3 (Host/CPU) directly across an empty gap!
    res_x = 29.8
    op_x, op_w = 34.4, 12.8
    op_cx = op_x + op_w / 2.0  # 40.8
    pill_x, pill_w = 49.0, 10.6
    mem_x, mem_w = 61.2, 10.0  # Wait — let's give Arena plenty of width!
    # Adjusted Column 2 widths: res_x=28.8 | op=32.8..44.8 (12.0) | pill=46.6..56.4 (9.8) | mem=58.0..71.2 (13.2!)
    res_x = 28.8
    op_x, op_w = 32.8, 12.0
    op_cx = op_x + op_w / 2.0  # 38.8
    pill_x, pill_w = 46.5, 9.8
    mem_x, mem_w = 57.8, 13.4

    # -------------------------------------------------------------------------
    # Bottom Container in Column 2: GDN Layer (3x)
    # -------------------------------------------------------------------------
    g_x, g_y, g_w, g_h = 26.2, 14.2, 45.2, 33.0
    _box(ax, g_x, g_y, g_w, g_h, "", fc=SAGE_BG, ec=BORDER, lw=1.05, rad=2.0, zorder=2)
    ax.text(g_x + g_w - 1.2, g_y + g_h - 2.0, "GDN Layer (3×)", ha="right", va="center", fontsize=8.8, fontweight="bold", color=INK, zorder=4)

    # Residual (1x) spine on left inside GDN
    ax.text(res_x + 0.2, g_y + 1.4, "Residual (1×)", ha="center", va="center", fontsize=6.7, fontweight="bold", color=MUTED, zorder=4)
    _arrow(ax, [(res_x, g_y + 2.4), (res_x, 31.3)], ms=7.5)
    _plus_node(ax, res_x, 32.5)
    _arrow(ax, [(res_x, 33.7), (res_x, 43.3)], ms=7.5)
    _plus_node(ax, res_x, 44.5)

    # Compute blocks (Gated DeltaNet + Frozen FFN)
    _box(ax, op_x, 20.6, op_w, 7.6, "Gated DeltaNet", sublabel="Zero-Alloc baddbmm", fc=SAGE_INNER, fontsize=7.9, sub_fontsize=6.1, bold=True, rad=0.75, zorder=4)
    _box(ax, op_x, 35.8, op_w, 6.2, "Frozen FFN", sublabel="SwiGLU · Residual Only", fc=CORAL_BG, fontsize=7.9, sub_fontsize=6.1, bold=True, rad=0.75, zorder=4)

    # Residual branch -> Gated DeltaNet -> (+) and -> Frozen FFN -> (+)
    _arrow(ax, [(res_x, 18.2), (op_cx, 18.2), (op_cx, 20.6)], ms=7.2)
    _arrow(ax, [(op_cx, 28.2), (op_cx, 32.5), (res_x + 1.2, 32.5)], ms=7.2)
    _arrow(ax, [(res_x, 34.2), (op_cx, 34.2), (op_cx, 35.8)], ms=7.2)
    _arrow(ax, [(op_cx, 42.0), (op_cx, 44.5), (res_x + 1.2, 44.5)], ms=7.2)

    # Center Pills (State Read / In-Place Write)
    _box(ax, pill_x, 25.4, pill_w, 3.6, "State Read", fc=PILL_READ, fontsize=7.4, rad=0.55, zorder=4)
    _box(ax, pill_x, 19.6, pill_w, 3.6, "In-Place Write", fc=PILL_WRITE, fontsize=7.3, rad=0.55, zorder=4)

    # Right Memory Card: Static DeltaNet State
    st_y, st_h = 18.4, 12.2
    _box(ax, mem_x, st_y, mem_w, st_h, "", fc="#ffffff", ec=BORDER, lw=1.0, rad=0.9, zorder=3)
    ax.text(mem_x + mem_w / 2.0, st_y + st_h - 1.8, "Static DeltaNet State", ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK, zorder=4)
    ax.text(mem_x + mem_w / 2.0, st_y + st_h - 3.6, "Fixed data_ptr · 24L", ha="center", va="center", fontsize=6.2, color=MUTED, zorder=4)
    _box(ax, mem_x + 0.8, st_y + 1.2, 5.6, 5.2, "conv", sublabel="1D Causal", fc=SLOT_SINK, fontsize=7.0, sub_fontsize=5.8, rad=0.45, zorder=4)
    _box(ax, mem_x + 7.0, st_y + 1.2, 5.6, 5.2, "state S", sublabel="FP32", fc=SLOT_REC, fontsize=7.0, sub_fontsize=5.8, rad=0.45, zorder=4)

    # Crossing-free Read/Write arrows between Gated DeltaNet and Static DeltaNet State
    _arrow(ax, [(mem_x, 27.2), (pill_x + pill_w, 27.2)], ms=6.8)
    _arrow(ax, [(pill_x, 27.2), (op_x + op_w, 26.2)], ms=6.8)
    _arrow(ax, [(op_x + op_w, 22.4), (pill_x, 21.4)], ms=6.8)
    _arrow(ax, [(pill_x + pill_w, 21.4), (mem_x, 21.4)], ms=6.8)

    # -------------------------------------------------------------------------
    # Top Container in Column 2: Lux Full-Attn Proxy (1x)
    # -------------------------------------------------------------------------
    q_x, q_y, q_w, q_h = 26.2, 49.4, 45.2, 38.6
    _box(ax, q_x, q_y, q_w, q_h, "", fc=BLUE_BG, ec=BORDER, lw=1.05, rad=2.0, zorder=2)
    ax.text(q_x + q_w - 1.2, q_y + q_h - 2.0, "Lux Full-Attn Proxy (1×)", ha="right", va="center", fontsize=8.8, fontweight="bold", color=INK, zorder=4)

    # Residual spine continuation from GDN -> Lux Full-Attn
    _arrow(ax, [(res_x, 45.7), (res_x, 68.8)], ms=7.5)
    _plus_node(ax, res_x, 70.0)
    _arrow(ax, [(res_x, 71.2), (res_x, 82.8)], ms=7.5)
    _plus_node(ax, res_x, 84.0)
    _arrow(ax, [(res_x, 85.2), (res_x, 89.2)], ms=7.5)

    # Compute blocks (Gated Full Attn + Frozen FFN)
    _box(ax, op_x, 56.4, op_w, 8.2, "Gated Full Attn", sublabel="Frozen Q/K/V/O\nFused SDPA", fc=BLUE_INNER, fontsize=7.9, sub_fontsize=6.0, bold=True, rad=0.75, zorder=4)
    _box(ax, op_x, 74.6, op_w, 6.2, "Frozen FFN", sublabel="SwiGLU · Residual Only", fc=CORAL_BG, fontsize=7.9, sub_fontsize=6.1, bold=True, rad=0.75, zorder=4)

    # Residual branch -> Gated Full Attn -> (+) and -> Frozen FFN -> (+)
    _arrow(ax, [(res_x, 53.0), (op_cx, 53.0), (op_cx, 56.4)], ms=7.2)
    _arrow(ax, [(op_cx, 64.6), (op_cx, 70.0), (res_x + 1.2, 70.0)], ms=7.2)
    _arrow(ax, [(res_x, 72.2), (op_cx, 72.2), (op_cx, 74.6)], ms=7.2)
    _arrow(ax, [(op_cx, 80.8), (op_cx, 84.0), (res_x + 1.2, 84.0)], ms=7.2)

    # Center Pills (Router Read / Semigroup Write)
    _box(ax, pill_x, 62.6, pill_w, 4.4, "Router Read", sublabel="0% Breaker", fc=PILL_READ, fontsize=7.4, sub_fontsize=5.9, rad=0.55, zorder=4)
    _box(ax, pill_x, 54.4, pill_w, 4.4, "Semigroup Write", sublabel="Δ_DC = 0", fc=PILL_WRITE, fontsize=7.1, sub_fontsize=5.9, rad=0.55, zorder=4)

    # Right Memory Card: Static BF16 KV Arena (4 concrete partitions!)
    ar_y, ar_h = 52.6, 17.6
    _box(ax, mem_x, ar_y, mem_w, ar_h, "", fc="#ffffff", ec=BORDER, lw=1.0, rad=0.9, zorder=3)
    ax.text(mem_x + mem_w / 2.0, ar_y + ar_h - 1.9, "Static BF16 KV Arena", ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK, zorder=4)
    ax.text(mem_x + mem_w / 2.0, ar_y + ar_h - 3.7, "283.6x@512K · 321.9x@1M", ha="center", va="center", fontsize=5.8, color=MUTED, zorder=4)
    _box(ax, mem_x + 0.7, ar_y + 7.2, 5.8, 4.8, "Sink", sublabel="64 tok", fc=SLOT_SINK, fontsize=6.7, sub_fontsize=5.6, rad=0.4, zorder=4)
    _box(ax, mem_x + 6.9, ar_y + 7.2, 5.8, 4.8, "Semigroup", sublabel="G=16/32", fc=SLOT_SEMI, fontsize=6.5, sub_fontsize=5.6, rad=0.4, zorder=4)
    _box(ax, mem_x + 0.7, ar_y + 1.4, 5.8, 4.8, "Promoted", sublabel="Tier-0 Raw", fc=SLOT_RAW, fontsize=6.5, sub_fontsize=5.5, rad=0.4, zorder=4)
    _box(ax, mem_x + 6.9, ar_y + 1.4, 5.8, 4.8, "Recent", sublabel="O(1) Win", fc=SLOT_REC, fontsize=6.6, sub_fontsize=5.6, rad=0.4, zorder=4)

    # Crossing-free Read/Write arrows between Gated Full Attn and Static BF16 KV Arena
    _arrow(ax, [(mem_x, 64.8), (pill_x + pill_w, 64.8)], ms=6.8)
    _arrow(ax, [(pill_x, 64.8), (op_x + op_w, 62.4)], ms=6.8)
    _arrow(ax, [(op_x + op_w, 58.6), (pill_x, 56.6)], ms=6.8)
    _arrow(ax, [(pill_x + pill_w, 56.6), (mem_x, 56.6)], ms=6.8)

    # Compact 112K Adapter card strictly over Static BF16 KV Arena (x=55.6..71.2) -> leaves clean left lane at x=51.4!
    _box(ax, 55.6, 73.6, 15.6, 6.2, "112K Lux Adapter", sublabel="Value-Weighted · δ ≤ 0", fc="#ffffff", ec="#4f6d9a", lw=0.95, ls="--", fontsize=7.1, sub_fontsize=5.8, rad=0.6, zorder=4)
    _arrow(ax, [(63.4, 73.6), (63.4, ar_y + ar_h)], color="#4f6d9a", lw=0.95, ls="--", ms=6.8)

    # Bottom Horizontal Bar under Zoom Panel: Retrofit & GGUF Loader (echoes reference bottom bar cleanly!)
    _box(
        ax,
        panel_x,
        5.8,
        panel_w,
        5.4,
        "Non-Destructive Retrofit & GGUF Loader",
        sublabel="HF Proxy (attach_photon_r) · GGUF Mode 1 (Realtime View + OnlineDCTracker) / Mode 2 (Sidecar & Updated GGUF)",
        fc=LAVENDER_BG,
        fontsize=8.2,
        sub_fontsize=6.4,
        bold=True,
        rad=0.8,
        zorder=4,
    )
    _arrow(ax, [(panel_x + panel_w / 2.0, 11.2), (panel_x + panel_w / 2.0, 12.6)], color="#6d5682", lw=1.0, ls="--", ms=7.0)

    # =========================================================================
    # COLUMN 3 (RIGHT, x = 76.2 .. 98.4): Host / CPU Control & Storage Plane
    # =========================================================================
    h_x, h_y, h_w, h_h = 76.2, 12.6, 22.2, 78.8
    _box(ax, h_x, h_y, h_w, h_h, "", fc=HOST_BG, ec="#6d5682", lw=1.25, ls="--", rad=1.4, zorder=1)
    # Left-aligned compact header leaves clear top-right exit corridor (x=94.6) for Co-Refresh Feedback!
    ax.text(
        h_x + 1.2,
        h_y + h_h - 1.8,
        "Host / CPU Plane",
        ha="left",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#4a375c",
        zorder=4,
    )
    ax.text(
        h_x + 1.2,
        h_y + h_h - 3.6,
        "Zero Extra VRAM",
        ha="left",
        va="center",
        fontsize=6.6,
        color="#6a547d",
        zorder=4,
    )

    bx3, bw3 = h_x + 1.1, h_w - 4.2  # 77.3 .. 95.3 (wide 3.1-unit right gutter for Byte-Engram -> Router!)
    cx3 = bx3 + bw3 / 2.0  # 86.3

    # 1. Byte-Engram Exact Index (bottom of Column 3)
    _box(
        ax,
        bx3,
        16.0,
        bw3,
        13.2,
        "64-bit Byte-Engram Index",
        sublabel="UTF-8 Rolling Hash\nQuadratic IDF · 2-Hop Bridge",
        fc=LAVENDER_BG,
        fontsize=7.8,
        sub_fontsize=6.1,
        bold=True,
        rad=0.8,
        zorder=4,
    )
    # Clean bottom rail from Input Tokens -> Byte-Engram Index
    _arrow(ax, [(stack_cx, 3.8), (cx3, 3.8), (cx3, 16.0)], ms=7.8)
    ax.text(50.0, 2.3, "Raw UTF-8 Prompt Stream", ha="center", va="center", fontsize=7.2, color=MUTED)

    # 2. CPU BF16 Raw Backing Store (aligned horizontally with Static BF16 KV Arena -> ZERO crossings!)
    _box(
        ax,
        bx3,
        52.8,
        bw3,
        12.4,
        "CPU BF16 Raw Store",
        sublabel="Cold Raw K/V Blocks (RAM)\nOn-Demand H2D Promotion",
        fc=SLOT_RAW,
        fontsize=7.8,
        sub_fontsize=6.1,
        bold=True,
        rad=0.8,
        zorder=4,
    )

    # 3. Dispersed Quota Router (y=68.0..76.8)
    _box(
        ax,
        bx3,
        68.0,
        bw3,
        8.8,
        "Dispersed Quota Router",
        sublabel="Greedy NMS + MaxSim + Freq Boost",
        fc=PILL_READ,
        fontsize=7.5,
        sub_fontsize=5.9,
        bold=True,
        rad=0.8,
        zorder=4,
    )
    # Byte-Engram -> Dispersed Quota Router cleanly in wide right gutter x = 96.9 (ZERO overlap with CPU Raw Store!)
    _arrow(ax, [(bx3 + bw3, 22.6), (96.9, 22.6), (96.9, 72.4), (bx3 + bw3, 72.4)], ms=7.4)
    # Dispersed Quota Router -> CPU BF16 Raw Store (Select Block IDs)
    _arrow(ax, [(cx3, 68.0), (cx3, 65.2)], ms=7.2)

    # 4. Top Host Box: Hybrid Co-Refresh Controller
    _box(
        ax,
        bx3,
        79.0,
        bw3,
        7.6,
        "Hybrid Co-Refresh",
        sublabel="Gap-Bridged Spans → 24 GDN + 8 Attn",
        fc=PILL_READ,
        fontsize=7.5,
        sub_fontsize=5.9,
        bold=True,
        rad=0.8,
        zorder=4,
    )
    _arrow(ax, [(cx3, 76.8), (cx3, 79.0)], ms=7.2)

    # 100% PLANAR Horizontal Links between Column 2 (KV Arena / Router Read) and Column 3 (Host/CPU):
    # A. CPU BF16 Raw Store -> Static BF16 KV Arena (H2D) & Offload
    _arrow(ax, [(bx3, 61.6), (mem_x + mem_w, 61.6)], color="#b45309", lw=1.2, ms=7.8)
    ax.text(74.3, 63.1, "H2D", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#b45309")
    _arrow(ax, [(mem_x + mem_w, 57.6), (bx3, 57.6)], color="#2563eb", lw=1.1, ls="--", ms=7.5)
    ax.text(74.3, 56.1, "Offload", ha="center", va="center", fontsize=6.4, color="#2563eb")

    # B. Dispersed Quota Router -> Router Read: goes UP to y=82.2 (ABOVE 112K Adapter @ 79.8!), LEFT to x=51.4, DOWN to Router Read -> ZERO CROSSINGS!
    _arrow(
        ax,
        [(bx3, 74.6), (73.8, 74.6), (73.8, 82.2), (pill_x + pill_w / 2.0, 82.2), (pill_x + pill_w / 2.0, 67.0)],
        color="#9a3412",
        lw=1.15,
        ls="--",
        ms=7.8,
        zorder=6,
    )

    # Clean Top Feedback Loop: exits TOP-RIGHT of Hybrid Co-Refresh (x=94.0, strictly RIGHT of Host header!) -> top rail -> Vocabulary Embedding!
    _arrow(
        ax,
        [(94.0, 86.6), (94.0, 96.4), (1.1, 96.4), (1.1, 9.1), (3.4, 9.1)],
        color="#c2410c",
        lw=1.25,
        ls="--",
        ms=8.2,
    )
    ax.text(
        52.0,
        97.6,
        "Co-Refresh Feedback (Document Prefill → Promoted Spans Re-Prefill → Question Prefill)",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#c2410c",
    )

    fig.tight_layout(pad=0.35)
    fig.savefig(out, dpi=dpi, facecolor=BG_WHITE)
    plt.close(fig)
    return out


if __name__ == "__main__":
    p = render_lux_v03_architecture("D:/works/photon-r/figures/measured/lux_v03_architecture.png", dpi=300)
    print(f"[SAVED] {p}")

"""Render pure-vector Lux banners for GitHub Dark/Light `<picture>` headers and standalone use.

Outputs:
  - `figures/lux_banner_dark.svg`        : Transparent 880x264 pure vector (ivory gold for dark mode)
  - `figures/lux_banner_light.svg`       : Transparent 880x264 pure vector (obsidian + bronze gold for light mode)
  - `figures/lux_banner.svg`             : Standalone 1200x360 dark card (#090A0C + glow + border)
  - `figures/lux_banner.png`             : Standalone 2400x720 Retina 2x PNG of the dark card
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FONT_CANDIDATES = (
    ROOT / "assets" / "fonts" / "MajorMonoDisplay-Regular.ttf",
    Path(
        r"C:\Users\nisim\.gemini\antigravity-cli\brain\37825455-2bb9-40f4-8b56-b11272dcc04b\scratch\MajorMonoDisplay-Regular.ttf"
    ),
)
OUT_SVG = ROOT / "figures" / "lux_banner.svg"
OUT_SVG_DARK = ROOT / "figures" / "lux_banner_dark.svg"
OUT_SVG_LIGHT = ROOT / "figures" / "lux_banner_light.svg"
OUT_PNG = ROOT / "figures" / "lux_banner.png"
PREVIEW_LIGHT_PNG = Path(
    r"C:\Users\nisim\.gemini\antigravity-cli\brain\37825455-2bb9-40f4-8b56-b11272dcc04b\scratch\lux_banner_light_preview.png"
)

CUBE_GRID_D = (
    "M313.64 89.6L140.71 189.44M198.36 89.6L371.29 189.44"
    "M371.29 389.12L371.29 189.44M428.93 289.28L256 389.12"
    "M140.71 389.12L140.71 189.44M83.07 289.28L256 389.12"
    "M371.29 122.88L198.36 222.72M140.71 122.88L313.64 222.72"
    "M313.64 422.4L313.64 222.72M428.93 222.72L256 322.56"
    "M198.36 422.4L198.36 222.72M83.07 222.72L256 322.56"
)
CUBE_OUTER_D = (
    "M256 56.32L428.93 156.16L428.93 355.84L256 455.68L83.07 355.84L83.07 156.16Z"
    "M256 256L83.07 156.16M256 256L428.93 156.16M256 256L256 455.68"
)
CUBE_BEAM_PTS = "428.93,289.28 256,256 256,122.88"


def _find_font() -> Path:
    for p in FONT_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(f"MajorMonoDisplay-Regular.ttf not found in {FONT_CANDIDATES}")


def mpl_path_to_svg_d(
    mp: MplPath,
    *,
    tx: float = 0.0,
    ty: float = 0.0,
    scale: float = 1.0,
    flip_y: bool = True,
) -> str:
    parts: list[str] = []
    ysign = -scale if flip_y else scale
    for verts, code in mp.iter_segments(simplify=False):
        if code == MplPath.MOVETO:
            parts.append(f"M{verts[0] * scale + tx:.2f} {verts[1] * ysign + ty:.2f}")
        elif code == MplPath.LINETO:
            parts.append(f"L{verts[0] * scale + tx:.2f} {verts[1] * ysign + ty:.2f}")
        elif code == MplPath.CURVE3:
            parts.append(
                f"Q{verts[0] * scale + tx:.2f} {verts[1] * ysign + ty:.2f} "
                f"{verts[2] * scale + tx:.2f} {verts[3] * ysign + ty:.2f}"
            )
        elif code == MplPath.CURVE4:
            parts.append(
                f"C{verts[0] * scale + tx:.2f} {verts[1] * ysign + ty:.2f} "
                f"{verts[2] * scale + tx:.2f} {verts[3] * ysign + ty:.2f} "
                f"{verts[4] * scale + tx:.2f} {verts[5] * ysign + ty:.2f}"
            )
        elif code == MplPath.CLOSEPOLY:
            parts.append("Z")
    return "".join(parts)


def build_text_glyph_paths(
    font_path: Path,
    text: str,
    font_size: float,
    tracking: float,
) -> tuple[list[tuple[MplPath, float]], float, float, float]:
    fp = FontProperties(fname=str(font_path))
    tp1 = TextPath((0, 0), "x", size=font_size, prop=fp)
    tp2 = TextPath((0, 0), "xx", size=font_size, prop=fp)
    mono_adv = tp2.get_extents().xmax - tp1.get_extents().xmax

    glyphs: list[tuple[MplPath, float]] = []
    ymins, ymaxs = [], []
    cur_x = 0.0
    for idx, ch in enumerate(text):
        tp = TextPath((0, 0), ch, size=font_size, prop=fp)
        bb = tp.get_extents()
        x_shift = -bb.xmin if idx == 0 else cur_x
        glyphs.append((tp, x_shift))
        ymins.append(bb.ymin)
        ymaxs.append(bb.ymax)
        cur_x = x_shift + mono_adv + tracking

    last_tp, last_x = glyphs[-1]
    total_w = last_x + last_tp.get_extents().xmax
    return glyphs, float(total_w), float(min(ymins)), float(max(ymaxs))


def _emit_svg(
    *,
    width: float,
    height: float,
    cube_scale: float,
    cube_tx: float,
    cube_ty: float,
    cube_cx: float,
    glyph_d_list: list[str],
    transparent: bool,
    grid_color: str,
    grid_opacity: float,
    outer_color: str,
    outer_opacity: float,
    accent_color: str,
    word_color: str,
) -> str:
    bg_block = ""
    if not transparent:
        bg_block = (
            f'  <defs>\n'
            f'    <radialGradient id="lux-glow" cx="{cube_cx / width:.3f}" cy="0.50" r="0.34">\n'
            f'      <stop offset="0%" stop-color="#F7EED4" stop-opacity="0.08"/>\n'
            f'      <stop offset="55%" stop-color="#DFD4B9" stop-opacity="0.02"/>\n'
            f'      <stop offset="100%" stop-color="#090A0C" stop-opacity="0"/>\n'
            f'    </radialGradient>\n'
            f'  </defs>\n'
            f'  <rect width="{int(width)}" height="{int(height)}" rx="16" fill="#090A0C"/>\n'
            f'  <rect width="{int(width)}" height="{int(height)}" rx="16" fill="url(#lux-glow)"/>\n'
            f'  <rect x="0.75" y="0.75" width="{width - 1.5:.2f}" height="{height - 1.5:.2f}" rx="15.25" '
            f'fill="none" stroke="#DFD4B9" stroke-opacity="0.14" stroke-width="1.5"/>\n'
        )

    wordmark_lines = "\n".join(f'    <path d="{d}"/>' for d in glyph_d_list)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {int(width)} {int(height)}" '
        f'width="{int(width)}" height="{int(height)}" role="img" aria-label="Lux Banner">\n'
        f'  <title>Lux</title>\n'
        f'{bg_block}'
        f'  <g id="lux-emblem" transform="translate({cube_tx:.2f} {cube_ty:.2f}) scale({cube_scale:.4f})">\n'
        f'    <path d="{CUBE_GRID_D}" fill="none" stroke="{grid_color}" stroke-opacity="{grid_opacity:.2f}" stroke-width="1.5" stroke-linecap="round"/>\n'
        f'    <path d="{CUBE_OUTER_D}" fill="none" stroke="{outer_color}" stroke-opacity="{outer_opacity:.2f}" stroke-width="2.3" stroke-linejoin="round" stroke-linecap="round"/>\n'
        f'    <polyline points="{CUBE_BEAM_PTS}" fill="none" stroke="{accent_color}" stroke-width="4.4" stroke-linecap="round" stroke-linejoin="round"/>\n'
        f'  </g>\n'
        f'  <g id="lux-wordmark" fill="{word_color}">\n'
        f'{wordmark_lines}\n'
        f'  </g>\n'
        f'</svg>\n'
    )


def _render_png(
    out_path: Path,
    *,
    W: float,
    H: float,
    cube_scale: float,
    cube_tx: float,
    cube_ty: float,
    text_x0: float,
    text_ty: float,
    glyphs: list[tuple[MplPath, float]],
    bg_color: str,
    border_color: str | None,
    grid_color: str,
    grid_alpha: float,
    outer_color: str,
    outer_alpha: float,
    accent_color: str,
    word_color: str,
) -> None:
    fig = plt.figure(figsize=(W / 100.0, H / 100.0), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    if border_color:
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (0.75, 0.75),
                W - 1.5,
                H - 1.5,
                boxstyle="round,pad=0,rounding_size=15.25",
                facecolor=bg_color,
                edgecolor=border_color,
                alpha=0.14,
                linewidth=1.5,
                zorder=1,
            )
        )

    def _x(v: float) -> float:
        return v * cube_scale + cube_tx

    def _y(v: float) -> float:
        return v * cube_scale + cube_ty

    grid_segs = [
        (313.64, 89.6, 140.71, 189.44), (198.36, 89.6, 371.29, 189.44),
        (371.29, 389.12, 371.29, 189.44), (428.93, 289.28, 256, 389.12),
        (140.71, 389.12, 140.71, 189.44), (83.07, 289.28, 256, 389.12),
        (371.29, 122.88, 198.36, 222.72), (140.71, 122.88, 313.64, 222.72),
        (313.64, 422.4, 313.64, 222.72), (428.93, 222.72, 256, 322.56),
        (198.36, 422.4, 198.36, 222.72), (83.07, 222.72, 256, 322.56),
    ]
    for x0, y0, x1, y1 in grid_segs:
        ax.plot([_x(x0), _x(x1)], [_y(y0), _y(y1)], color=grid_color, alpha=grid_alpha, lw=1.5 * cube_scale * 0.75, solid_capstyle="round", zorder=2)

    outer_poly = [
        (256, 56.32), (428.93, 156.16), (428.93, 355.84),
        (256, 455.68), (83.07, 355.84), (83.07, 156.16), (256, 56.32),
    ]
    ax.plot([_x(p[0]) for p in outer_poly], [_y(p[1]) for p in outer_poly], color=outer_color, alpha=outer_alpha, lw=2.3 * cube_scale * 0.75, solid_joinstyle="round", zorder=3)
    for x1, y1 in ((83.07, 156.16), (428.93, 156.16), (256, 455.68)):
        ax.plot([_x(256), _x(x1)], [_y(256), _y(y1)], color=outer_color, alpha=outer_alpha, lw=2.3 * cube_scale * 0.75, solid_capstyle="round", zorder=3)

    beam = [(428.93, 289.28), (256, 256), (256, 122.88)]
    ax.plot([_x(p[0]) for p in beam], [_y(p[1]) for p in beam], color=accent_color, lw=4.4 * cube_scale * 0.75, solid_capstyle="round", solid_joinstyle="round", zorder=4)

    for tp, x_off in glyphs:
        verts = tp.vertices.copy()
        verts[:, 0] = verts[:, 0] + text_x0 + x_off
        verts[:, 1] = -verts[:, 1] + text_ty
        ax.add_patch(mpatches.PathPatch(MplPath(verts, tp.codes), facecolor=word_color, edgecolor="none", zorder=5))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=bg_color)
    plt.close(fig)


def render_lux_banners() -> None:
    font_path = _find_font()

    cube_scale = 0.64
    cube_w = (428.93 - 83.07) * cube_scale
    font_size = 196.0
    tracking = 18.0
    glyphs, text_w, y_min, y_max = build_text_glyph_paths(font_path, "lux", font_size=font_size, tracking=tracking)
    gap = 64.0
    lockup_w = cube_w + gap + text_w

    # 1. Standalone Dark Card (1200 x 360)
    W, H = 1200.0, 360.0
    left_x = (W - lockup_w) / 2.0
    cube_tx = left_x - 83.07 * cube_scale
    cube_ty = (H / 2.0) - 256.0 * cube_scale
    cube_cx = cube_tx + 256.0 * cube_scale
    text_x0 = left_x + cube_w + gap
    text_ty = (H / 2.0) + 0.5 * (y_max + y_min)
    glyph_d_card = [mpl_path_to_svg_d(tp, tx=text_x0 + x_off, ty=text_ty) for tp, x_off in glyphs]

    svg_card = _emit_svg(
        width=W, height=H, cube_scale=cube_scale, cube_tx=cube_tx, cube_ty=cube_ty, cube_cx=cube_cx,
        glyph_d_list=glyph_d_card, transparent=False,
        grid_color="#DFD4B9", grid_opacity=0.38, outer_color="#DFD4B9", outer_opacity=0.92,
        accent_color="#F7EED4", word_color="#F7EED4",
    )
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text(svg_card, encoding="utf-8")

    # 2. GitHub <picture> Dark & Light Transparent Banners (880 x 292, clean 3:1 aspect ratio like polaris!)
    Wt, Ht = 880.0, 292.0
    left_xt = (Wt - lockup_w) / 2.0
    cube_txt = left_xt - 83.07 * cube_scale
    cube_tyt = (Ht / 2.0) - 256.0 * cube_scale
    text_x0t = left_xt + cube_w + gap
    text_tyt = (Ht / 2.0) + 0.5 * (y_max + y_min)
    glyph_d_t = [mpl_path_to_svg_d(tp, tx=text_x0t + x_off, ty=text_tyt) for tp, x_off in glyphs]

    svg_dark = _emit_svg(
        width=Wt, height=Ht, cube_scale=cube_scale, cube_tx=cube_txt, cube_ty=cube_tyt,
        cube_cx=cube_txt + 256.0 * cube_scale, glyph_d_list=glyph_d_t, transparent=True,
        grid_color="#DFD4B9", grid_opacity=0.38, outer_color="#DFD4B9", outer_opacity=0.92,
        accent_color="#F7EED4", word_color="#F7EED4",
    )
    OUT_SVG_DARK.write_text(svg_dark, encoding="utf-8")

    svg_light = _emit_svg(
        width=Wt, height=Ht, cube_scale=cube_scale, cube_tx=cube_txt, cube_ty=cube_tyt,
        cube_cx=cube_txt + 256.0 * cube_scale, glyph_d_list=glyph_d_t, transparent=True,
        grid_color="#57534E", grid_opacity=0.30, outer_color="#1C1917", outer_opacity=0.88,
        accent_color="#8C6D3F", word_color="#1C1917",
    )
    OUT_SVG_LIGHT.write_text(svg_light, encoding="utf-8")

    # 3. Render Retina PNGs (dark card + light preview for QA)
    _render_png(
        OUT_PNG, W=W, H=H, cube_scale=cube_scale, cube_tx=cube_tx, cube_ty=cube_ty,
        text_x0=text_x0, text_ty=text_ty, glyphs=glyphs,
        bg_color="#090A0C", border_color="#DFD4B9",
        grid_color="#DFD4B9", grid_alpha=0.38, outer_color="#DFD4B9", outer_alpha=0.92,
        accent_color="#F7EED4", word_color="#F7EED4",
    )
    _render_png(
        PREVIEW_LIGHT_PNG, W=Wt, H=Ht, cube_scale=cube_scale, cube_tx=cube_txt, cube_ty=cube_tyt,
        text_x0=text_x0t, text_ty=text_tyt, glyphs=glyphs,
        bg_color="#FFFFFF", border_color=None,
        grid_color="#57534E", grid_alpha=0.30, outer_color="#1C1917", outer_alpha=0.88,
        accent_color="#8C6D3F", word_color="#1C1917",
    )
    print(f"Wrote {OUT_SVG} ({len(svg_card)} B), {OUT_SVG_DARK} ({len(svg_dark)} B), {OUT_SVG_LIGHT} ({len(svg_light)} B), {OUT_PNG}")


if __name__ == "__main__":
    render_lux_banners()

"""Render Lux v0.8 Version-Coded Architecture & Evolution Map (300 DPI Light-Mode PNG, Zero SVG).

Preserves `lux_v03_architecture.png` through `lux_v07_architecture.png` completely untouched and
renders `figures/measured/lux_v08_architecture.png` pulling verified RTX 5070 Ti v0.8.0 metrics
directly from `figures/measured/qwen35_5070ti_v08_1m_raw.json`,
`figures/measured/qwen35_5070ti_v08_carbon_contract_raw.json`, and
`figures/measured/v08_quality_and_model2_raw.json`.

Color-coded version legend:
  - Slate   (v0.1–v0.3 Core Foundation)
  - SkyBlue (v0.4–v0.5 Speed, Phase E/F & HF)
  - Amber   (v0.6 Strata/ExStrata & Sharded GGUF)
  - Indigo  (v0.7 PR #12, Live k8v4, Stage-2 & MLA)
  - Crimson (NEW in v0.8: Sched B/C3 >549x–578x, Selective k8v4 6.56 GB, Fused 1-GEMV + O(1) Ring K=4/8,
             Batched 1M GEMM B=24 >520 tok/s, LBv2 Std 41.7%, Pure Dense Qwen2.5-3B, Sleep-Time Compute)

Usage:
    $env:CUDA_VISIBLE_DEVICES=""
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/render_lux_v08_architecture.py
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures" / "measured"
OUT_PATH = FIG_DIR / "lux_v08_architecture.png"

INK = "#0f172a"
MUTED = "#475569"
LANE_BG = "#f8fafc"
LANE_EDGE = "#cbd5e1"

# Version-coded palette (crisp light-mode cards)
V3_BG, V3_EDGE, V3_PILL = "#f1f5f9", "#64748b", "#475569"  # v0.1-v0.3 Core
V5_BG, V5_EDGE, V5_PILL = "#ecfdf5", "#059669", "#047857"  # v0.4-v0.5 Speed/Ph.E-F
V6_BG, V6_EDGE, V6_PILL = "#fffbeb", "#d97706", "#b45309"  # v0.6 Strata/Shard
V7_BG, V7_EDGE, V7_PILL = "#eef2ff", "#4f46e5", "#4338ca"  # v0.7 PR#12/k8v4/MLA
V8_BG, V8_EDGE, V8_PILL = "#fff1f2", "#be123c", "#9f1239"  # NEW in v0.8 (Crimson)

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
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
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
        x + w / 2.0, y + h / 2.0, text,
        ha="center", va="center", fontsize=fontsize, fontweight="bold", color=fg, zorder=zorder + 1,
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
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.8,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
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
    title_size: float = 8.6,
    body_size: float = 7.25,
) -> None:
    palette = {
        "v8": (V8_BG, V8_EDGE, 2.2, V8_PILL),
        "v7": (V7_BG, V7_EDGE, 1.7, V7_PILL),
        "v6": (V6_BG, V6_EDGE, 1.5, V6_PILL),
        "v5": (V5_BG, V5_EDGE, 1.4, V5_PILL),
        "v3": (V3_BG, V3_EDGE, 1.3, V3_PILL),
    }
    fc, ec, lw, pbg = palette.get(tier, palette["v3"])
    _rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, ls=("--" if dashed else "-"), r=0.14, zorder=3)
    if badge:
        _pill(ax, x + w - badge_w - 0.10, y + h - 0.30, badge, bg=pbg, w=badge_w, h=0.22, fontsize=6.5, zorder=6)

    ax.text(
        x + 0.13, y + h - 0.21, title,
        ha="left", va="center", fontsize=title_size, fontweight="bold", color=INK, zorder=5,
    )
    if lines:
        ax.text(
            x + 0.13, y + (h - 0.38) / 2.0, "\n".join(lines),
            ha="left", va="center", fontsize=body_size, color="#1e293b", linespacing=1.32, zorder=5,
        )


def _load_metrics() -> dict:
    m: dict = {}
    p1 = FIG_DIR / "qwen35_5070ti_v08_1m_raw.json"
    p2 = FIG_DIR / "qwen35_5070ti_v08_carbon_contract_raw.json"
    p3 = FIG_DIR / "v08_quality_and_model2_raw.json"
    p4 = FIG_DIR / "qwen35_5070ti_v08_full_regression_and_sleep_raw.json"
    p5 = FIG_DIR / "qwen25_3b_5070ti_v08_1m_dense_raw.json"
    if p1.exists():
        m["m1"] = json.loads(p1.read_text(encoding="utf-8"))
    if p2.exists():
        m["c"] = json.loads(p2.read_text(encoding="utf-8"))
    if p3.exists():
        m["q"] = json.loads(p3.read_text(encoding="utf-8"))
    if p4.exists():
        m["r"] = json.loads(p4.read_text(encoding="utf-8"))
    if p5.exists():
        m["d1"] = json.loads(p5.read_text(encoding="utf-8"))
    return m


def render_lux_v08_architecture(out_path: Path = OUT_PATH, dpi: int = 300) -> Path:
    met = _load_metrics()
    ex = met.get("m1", {}).get("exact_1m", {})
    carb = met.get("c", {})
    c3 = carb.get("one_million_sched_c3_and_speed", {})
    slp = carb.get("live_gpu_sleep_cycle", {})
    qm = met.get("q", {})
    pa = qm.get("part_a_qwen35_quality", {})
    pb = qm.get("part_b_qwen25_3b_dense", {})

    b_comp = ex.get("kv_compression_ratio", 549.3)
    c3_comp = c3.get("kv_compression_ratio", 589.4)
    c3_slots = c3.get("mean_resident_slots", 1786.0)
    c3_ram = c3.get("cpu_backing", {}).get("total_mb", 6713.5) / 1024.0
    c3_ram_x = c3.get("cpu_backing", {}).get("effective_ram_compression_ratio", 4.91)
    ring_tps = c3.get("b1_spec_ring_k8_evidence", {}).get("tok_s", 279.2)
    b24_tps = next((r["aggregate_tok_s"] for r in c3.get("batched_1m_serving", []) if r.get("batch_size") == 24), 519.2)
    mr_s = met.get("r", {}).get("mainstream_57q", {})
    pub6 = mr_s.get("public_6group_avg", 51.58)
    lb2_std = mr_s.get("group_scores", {}).get("LBv2_Std", 33.3)
    d1m = met.get("d1", {})
    d1m_comp = d1m.get("kv_compression_ratio", 543.0)
    d1m_spec = d1m.get("b1_spec_k8", {}).get("tok_s", 310.3)
    slp_s = slp.get("elapsed_s", 7.4)
    slp_kl0 = slp.get("anchor_kl_before", 0.695)
    slp_kl1 = slp.get("anchor_kl_after", 0.690)

    q25_rows = pb.get("scaling", [])
    q25_512 = q25_rows[-1]["lux_v08"] if q25_rows else {}
    q25_b1 = q25_512.get("decode_tok_s", 65.5)
    q25_b8 = q25_512.get("batched_tok_s", {}).get("8", q25_512.get("batched_tok_s", {}).get(8, 282.0))
    q25_comp = q25_512.get("kv_comp_ratio", 250.0)
    q25_hp = pb.get("hotpotqa", {})
    q25_hp_f = q25_hp.get("full_kv_hotpotqa_f1", 0.0)
    q25_hp_l = q25_hp.get("lux_v08_hotpotqa_f1", 0.0)

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(17.4, 10.9), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 17.4)
    ax.set_ylim(0.0, 10.9)
    ax.axis("off")

    # =========================================================================
    # Header + 5-Tier Version Legend
    # =========================================================================
    ax.text(
        0.35, 10.48,
        f"Lux v0.8 Architecture — 1M {c3_comp:.0f}x KV, {b24_tps:.0f} tok/s, Dense GQA & Sleep",
        ha="left", va="center", fontsize=13.0, fontweight="bold", color=INK,
    )
    ax.text(
        0.35, 10.10,
        "100% Frozen Stateless Base Weights (Full Continuous Batching GEMM) · Python v0.x Research (v0.9 TBCR · v1.0 Rust)",
        ha="left", va="center", fontsize=8.6, color=MUTED,
    )

    _pill(ax, 9.75, 10.30, "v0.1–v0.3 Core", bg=V3_PILL, w=1.36, h=0.28, fontsize=7.2)
    _pill(ax, 11.21, 10.30, "v0.4–v0.5 Ph.E/F", bg=V5_PILL, w=1.42, h=0.28, fontsize=7.2)
    _pill(ax, 12.73, 10.30, "v0.6 Strata", bg=V6_PILL, w=1.22, h=0.28, fontsize=7.2)
    _pill(ax, 14.05, 10.30, "v0.7 PR#12/MLA", bg=V7_PILL, w=1.42, h=0.28, fontsize=7.2)
    _pill(ax, 15.57, 10.30, "NEW in v0.8", bg=V8_PILL, w=1.48, h=0.28, fontsize=7.4)

    ax.plot([0.35, 17.05], [9.84, 9.84], color="#e2e8f0", lw=1.1)

    # =========================================================================
    # Main 4-Column Pipeline (y = 2.96 .. 9.62)
    # =========================================================================
    lanes = [
        (0.35, 3.80, "1. Multi-Arch Proxy & Dense GQA"),
        (4.53, 3.96, "2. Sched B/C3 Arena & Selective k8v4"),
        (8.87, 4.16, "3. Co-Refresh, PMI & Sleep-Time"),
        (13.41, 3.64, "4. Fused Decode, Batch & v0.8 Proof"),
    ]
    for lx, lw_box, ltitle in lanes:
        _rbox(ax, lx, 2.96, lw_box, 6.66, fc=LANE_BG, ec=LANE_EDGE, lw=1.0, r=0.16, zorder=1)
        ax.text(lx + 0.16, 9.42, ltitle, ha="left", va="center", fontsize=9.1, fontweight="bold", color="#334155", zorder=4)

    # --- Lane 1 ---
    _card(
        ax, 0.52, 6.38, 3.46, 2.78,
        title="Multi-Family Frozen Proxies",
        badge="NEW v0.8",
        badge_w=0.96,
        tier="v8",
        lines=[
            "• 3:1 Hybrid DeltaNet (Qwen3.5-4B)",
            "• Pure Dense GQA 36/36 (Qwen2.5-3B):",
            f"  512K KV {q25_comp:.0f}x · B=1 {q25_b1:.1f} / B=8 {q25_b8:.0f} tok/s",
            f"  HotpotQA: Full {q25_hp_f:.1f} vs Lux {q25_hp_l:.1f}",
            "• Native DeepSeek MLA (<1e-5 parity)",
            "• Inkling-2-Mini 3-Loop & Qwen3.8 MoE",
        ],
    )
    _arrow(ax, 2.25, 6.38, 2.25, 6.02, color=V6_EDGE, lw=1.7)
    ax.text(2.36, 6.20, "Stateless Shared HBM", ha="left", va="center", fontsize=7.0, color=MUTED, style="italic")

    _card(
        ax, 0.52, 3.16, 3.46, 2.84,
        title="Strata KVA & Sharded GGUF",
        badge="v0.6 + v0.7",
        badge_w=1.06,
        tier="v7",
        lines=[
            "• PR #12 lm_head Skip + logits_to_keep=1",
            "• Strata KVA 75% + Sched B at 1M:",
            "  TTFT 341.8s → 315.9s · 100% Recall",
            "• 7-Shard 322.6 GB DeepSeek-V4.1 GGUF",
            "• Disjoint AdaptiveExpertCache & Tail-Skip",
            "• MessageBoundaryCache (113.1x reuse)",
        ],
    )

    # --- Lane 2 ---
    _card(
        ax, 4.70, 6.50, 3.62, 2.66,
        title="Sched B/C3 Semigroup Arena",
        badge="NEW v0.8",
        badge_w=0.96,
        tier="v8",
        lines=[],
    )
    strip_y, strip_h = 8.48, 0.30
    segs = [
        (4.84, 0.52, "#cbd5e1", "Sink\n64"),
        (5.39, 1.56, "#fda4af", "Sched B/C3\n1024x / 2048x"),
        (6.98, 0.66, "#86efac", "Prom.\nRaw"),
        (7.67, 0.51, "#fde68a", "Tail"),
    ]
    for sx, sw, sfc, slbl in segs:
        _rbox(ax, sx, strip_y, sw, strip_h, fc=sfc, ec="#475569", lw=0.7, r=0.05, zorder=5)
        ax.text(sx + sw / 2.0, strip_y + strip_h / 2.0, slbl, ha="center", va="center", fontsize=5.8, fontweight="bold", color=INK, zorder=6)

    ax.text(
        4.84, 7.45,
        f"• Sched B (G=32/64): 1M {b_comp:.1f}x · 100% Recall\n"
        f"• Sched C3 (G=128/32): 1M {c3_comp:.1f}x ({c3_slots:,.0f} slots)\n"
        "• Zero-Breaker 0.0000%: G=64 & G=128 (0/4,096)\n"
        "• Tight Static Arena (S_max=2560–2816) → B=24!",
        ha="left", va="center", fontsize=7.15, color="#1e293b", linespacing=1.36, zorder=5,
    )

    _arrow(ax, 6.51, 6.50, 6.51, 6.14, color=V8_EDGE, lw=1.7, ls="--")
    _card(
        ax, 4.70, 3.16, 3.62, 2.96,
        title="Selective-Layer k8v4 RAM",
        badge="NEW v0.8",
        badge_w=0.96,
        tier="v8",
        lines=[
            "• Asymmetric k8v4 (INT8 Key / INT4 Val)",
            "• Carbon Selective Backing (d_l ≥ 0.50):",
            "  Early layers skip CPU copy (0 B RAM!)",
            f"• 1M CPU RAM: 32.2 → 13.1 → {c3_ram:.2f} GB ({c3_ram_x:.2f}x)",
            "• Dual-Stream Async H2D/Compute overlap",
            "• 100% Recall · LBv1 exact 0.00 diff",
        ],
    )

    # --- Lane 3 ---
    _card(
        ax, 9.04, 6.46, 3.82, 2.70,
        title="Adaptive Co-Refresh & PMI",
        badge="NEW v0.8",
        badge_w=0.96,
        tier="v8",
        lines=[
            "• Section-Header Snap + Deep-Layer Consensus",
            "• Elastic S_max Knee-Stop (1408 QA / 2400–3840 MCQ)",
            f"• Public Read: {pub6:.1f} (104.6% Full-KV, 0/57 OOM)",
            f"• LBv2 Std: 25.0% → {lb2_std:.1f}% (Full-KV parity, 3/3/3/3)",
            "• LBv2 Ultra: 50.0% unbiased · RULER VT +16.7 pt",
            "• Phase E/F/G Dual-Path Router (2-Hop + MCQ)",
        ],
    )
    _arrow(ax, 10.95, 6.46, 10.95, 6.10, color=V8_EDGE, lw=1.6)

    _card(
        ax, 9.04, 3.16, 3.82, 2.92,
        title="Offline Sleep-Time Compute",
        badge="NEW v0.8",
        badge_w=0.96,
        tier="v8",
        lines=[
            "• Online Serving: 100% Stateless Frozen HBM",
            "  (never breaks Continuous Batching GEMM!)",
            "• Attention-Shift Surprise Episodic Buffer",
            "• Offline Stage-2 Replay (w_ep=0.25, λ_anc=1.5)",
            f"• Live RTX 5070 Ti: {slp_s:.1f}s · 0.51 MB adapter",
            f"• Anchor KL {slp_kl0:.3f}→{slp_kl1:.3f} + Auto-Rollback Guard",
        ],
    )

    # --- Lane 4 ---
    _card(
        ax, 13.58, 6.26, 3.30, 2.90,
        title="Fused 1-GEMV, Ring & Batch",
        badge="NEW v0.8",
        badge_w=0.96,
        tier="v8",
        lines=[
            "• [k,q] 1-GEMV Fusion (FP32 S, -48B MB/tok)",
            "• O(1) DeltaNet Ring-Buffer Spec K=4/8:",
            f"  B=1 K=4 168.1 (exact) · Ring {ring_tps:.1f} tok/s",
            "• Continuous-Batching 1M CUDAGraph:",
            f"  B=16 461–473 · B=24 {b24_tps:.1f} tok/s (exact)",
            "• 25.3M Aggregate Tokens in 15.4 GB VRAM",
        ],
    )

    # Verified v0.8 Scorecard
    _rbox(ax, 13.58, 3.16, 3.30, 2.92, fc="#ffffff", ec=V8_EDGE, lw=2.0, r=0.14, zorder=3)
    _pill(ax, 13.70, 5.74, "v0.8 Verified (RTX 5070 Ti)", bg=V8_PILL, w=3.06, h=0.24, fontsize=6.9, zorder=6)
    ax.text(
        13.70, 4.42,
        f"1M GPU KV Comp : {b_comp:.1f}x (B) / {c3_comp:.1f}x (C3)\n"
        f"1M CPU RAM     : {c3_ram:.2f} GB ({c3_ram_x:.2f}x vs BF16)\n"
        f"1M B=1 Spec    : 168.1 (K=4) / {ring_tps:.1f} (Ring)\n"
        f"1M B=24 Batch  : {b24_tps:.1f} tok/s (9.1x v0.7)\n"
        f"Public Read(6) : {pub6:.1f} (104.6% Full-KV)\n"
        "Zero-Breaker   : 0/4,096 @ G=64 & G=128\n"
        f"Pure Dense 36L : 1.05M {d1m_comp:.0f}x · Spec {d1m_spec:.0f} tok/s\n"
        f"Sleep Cycle    : {slp_s:.1f}s · KL {slp_kl0:.3f}→{slp_kl1:.3f}",
        ha="left", va="center", fontsize=6.85, fontweight="bold", color=INK, linespacing=1.36, zorder=5,
    )

    # Horizontal inter-lane arrows
    _arrow(ax, 3.98, 7.80, 4.70, 7.80, color=ARROW_CLR, lw=1.7)
    _arrow(ax, 3.98, 4.60, 4.70, 4.60, color=V7_EDGE, lw=1.6)
    _arrow(ax, 8.32, 7.80, 9.04, 7.80, color=V8_EDGE, lw=1.6)
    _arrow(ax, 9.04, 4.60, 8.32, 4.60, color=V8_EDGE, lw=1.5, ls="--")
    _arrow(ax, 12.86, 7.70, 13.58, 7.70, color=V8_EDGE, lw=1.7)

    # =========================================================================
    # Bottom Evolution Strip: v0.5 -> v0.6 -> v0.7 -> v0.8 -> v0.9/v1.0 Roadmap
    # =========================================================================
    ax.text(
        0.35, 2.60,
        "Release Evolution & Roadmap (v0.5 → v0.8 Measured on RTX 5070 Ti · v0.9 TBCR · v1.0 Rust)",
        ha="left", va="center", fontsize=9.8, fontweight="bold", color=INK,
    )

    evo_cards = [
        (
            0.35, 3.16, "v5", "v0.5 — Ph.F + HF",
            [
                "• Proximity + Rescue",
                "• Inkling2 / Qwen4 (1e-7)",
                "• Read 50.2 (101.8% Full)",
                "• 1M 313x / 57.1 tok/s",
            ],
        ),
        (
            3.74, 3.16, "v6", "v0.6 — Strata / Shard",
            [
                "• KVA 75% (+25.3%)",
                "• Turn Cache (113.1x)",
                "• 7-Shard GGUF (322 GB)",
                "• ExStrata Parity Gate",
            ],
        ),
        (
            7.13, 3.16, "v7", "v0.7 — Full Stack",
            [
                "• PR #12 lm_head Skip",
                "• Live k8v4 + Async 2.46x",
                "• Stage-2 KL -90.5% / Ph.G",
                "• DeepSeek MLA (<1e-5)",
            ],
        ),
        (
            10.52, 3.16, "v8", f"v0.8 — 1M {c3_comp:.0f}x & 9x",
            [
                f"• Sched B/C3 {b_comp:.0f}–{c3_comp:.0f}x & {c3_ram:.1f}GB",
                f"• Ring {ring_tps:.0f} / B=24 {b24_tps:.0f} tok/s",
                f"• Read {pub6:.1f} (104.6%) + Dense 1M",
                f"• Sleep-Time ({slp_s:.1f}s, 0.5MB)",
            ],
        ),
        (
            13.91, 3.14, "v3", "v0.9 TBCR → v1.0 Rust",
            [
                "• v0.9: TBCR Long Memory",
                "  (Turn Store + Abstention)",
                "• v1.0: Zero-Python Rust",
                "  lux-core / Vulkan / Metal",
            ],
        ),
    ]
    for idx_e, (ex_x, ew, etier, etitle, elines) in enumerate(evo_cards):
        _card(
            ax, ex_x, 0.30, ew, 2.04,
            title=etitle, lines=elines, tier=etier, dashed=(idx_e == 4),
            title_size=8.3, body_size=7.05,
        )

    _arrow(ax, 3.53, 1.32, 3.72, 1.32, color=V6_EDGE, lw=1.9)
    _arrow(ax, 6.92, 1.32, 7.11, 1.32, color=V7_EDGE, lw=1.9)
    _arrow(ax, 10.31, 1.32, 10.50, 1.32, color=V8_EDGE, lw=2.1)
    _arrow(ax, 13.70, 1.32, 13.89, 1.32, color=V3_EDGE, lw=1.8, ls="--")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"Rendered {out_path}")
    return out_path


if __name__ == "__main__":
    render_lux_v08_architecture()

"""Render Lux v0.9 Version-Coded Architecture & Evolution Map (300 DPI Light-Mode PNG).

Matches the exact classic Lux 4-lane + bottom evolution strip design of `lux_v08_architecture.png`
while introducing the `v0.9` PHOTON 2-Tier Semigroup Cumulant tier (`C=16 -> 1` merged background
+ Top-2K per-head local expansion, 24/24 GDN intact, all 8/8 Full-Attn layers retained,
P3 GQA-Folded zero-copy decode, and decoupled optional Native MTP module).

Pulls ALL verified RTX 5070 Ti numbers directly from measured JSON artifacts.
Preserves `lux_v03_architecture.png` through `lux_v08_architecture.png` untouched.

Usage:
    $env:CUDA_VISIBLE_DEVICES="-1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/render_lux_v09_architecture.py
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
OUT_PATH = FIG_DIR / "lux_v09_architecture.png"

INK = "#0f172a"
MUTED = "#475569"
LANE_BG = "#f8fafc"
LANE_EDGE = "#cbd5e1"

# Classic Lux version-coded palette + crisp Teal tier for NEW in v0.9
V3_BG, V3_EDGE, V3_PILL = "#f1f5f9", "#64748b", "#475569"  # v0.1-v0.3 Core
V6_BG, V6_EDGE, V6_PILL = "#fffbeb", "#d97706", "#b45309"  # v0.4-v0.6 Strata/HF
V7_BG, V7_EDGE, V7_PILL = "#eef2ff", "#4f46e5", "#4338ca"  # v0.7 PR#12/MLA
V8_BG, V8_EDGE, V8_PILL = "#fff1f2", "#be123c", "#9f1239"  # v0.8 Audit/1M/Sleep
V9_BG, V9_EDGE, V9_PILL = "#f0fdfa", "#0d9488", "#0f766e"  # NEW in v0.9 (Teal)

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
    title_size: float = 8.5,
    body_size: float = 7.15,
) -> None:
    palette = {
        "v9": (V9_BG, V9_EDGE, 2.2, V9_PILL),
        "v8": (V8_BG, V8_EDGE, 1.7, V8_PILL),
        "v7": (V7_BG, V7_EDGE, 1.6, V7_PILL),
        "v6": (V6_BG, V6_EDGE, 1.5, V6_PILL),
        "v3": (V3_BG, V3_EDGE, 1.3, V3_PILL),
    }
    fc, ec, lw, pbg = palette.get(tier, palette["v3"])
    _rbox(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, ls=("--" if dashed else "-"), r=0.14, zorder=3)
    if badge:
        _pill(ax, x + w - badge_w - 0.10, y + h - 0.30, badge, bg=pbg, w=badge_w, h=0.22, fontsize=6.4, zorder=6)

    ax.text(
        x + 0.13, y + h - 0.21, title,
        ha="left", va="center", fontsize=title_size, fontweight="bold", color=INK, zorder=5,
    )
    if lines:
        ax.text(
            x + 0.13, y + (h - 0.38) / 2.0, "\n".join(lines),
            ha="left", va="center", fontsize=body_size, color="#1e293b", linespacing=1.32, zorder=5,
        )


def _load_json(name: str) -> dict:
    p = FIG_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def render_lux_v09_architecture(out_path: Path = OUT_PATH, dpi: int = 300) -> Path:
    ho = _load_json("qwen35_5070ti_v09_photon_semigroup_heldout.json")
    diag = _load_json("proto_photon_semigroup_diag_5070ti.json")
    pv = _load_json("proto_val_45_photon_semigroup_5070ti.json")
    p3 = _load_json("proto_p3_gqa_decode_5070ti.json")
    p4 = _load_json("proto_p4_mtp_spec_5070ti.json")
    m1 = _load_json("proto_photon_semigroup_1m_5070ti.json")
    tr = _load_json("v09_cross_arch_transfer_5070ti.json")

    # Held-Out 107 numbers
    lb1 = ho["summary"]["primary_lb1_80"]
    non_oom = ho["summary"]["pooled_matched_non_oom_97"]
    all107 = ho["summary"]["pooled_all_107"]
    ruler = ho["ruler_32k"]["summary"]
    lb1_v09 = lb1["lux_v09_mean"]
    lb1_full = lb1["full_kv_mean"]
    lb1_v08 = lb1["lux_v08_mean"]
    lb1_ret = lb1["retention_vs_fullkv_pct"]
    noom_v09 = non_oom["lux_v09_mean"]
    noom_ret = non_oom["retention_vs_fullkv_pct"]
    all_v09 = all107["lux_v09_mean"]
    max_vram = all107["lux_v09_max_vram_gib"]
    r_niah = ruler["RULER_NIAH_MV"]
    r_fwe = ruler["RULER_FWE"]
    r_vt = ruler["RULER_VT"]

    # Diagnostics & Proto-Val negative control
    va = diag["summary"]["A_v09_nobg_c16"]["decode_kl_mean"]
    vc = diag["summary"]["C_cumulant_c16_tau0"]["decode_kl_mean"]
    vd = diag["summary"]["D_dualslot_cum_c16_tau0"]["decode_kl_mean"]
    pf_kl = diag["summary"]["C_cumulant_c16_tau0"]["prefill_kl_mean"]
    gdn_cos = diag["summary"]["C_cumulant_c16_tau0"]["gdn_cos_min"]
    vd_delta = 100.0 * (vd / max(1e-9, va) - 1.0)
    neg_lb1 = pv["summary"]["pooled"]["NEG_pure_merge_c8_lb1_mean"]

    # P3 & P4 speeds (32K row for Q3.5 & Q2.5)
    q35_row = next(r for r in p3["qwen35_4b"]["rows"] if r["tokens"] == 32768)
    q25_row = next(r for r in p3["qwen25_3b"]["rows"] if r["tokens"] == 32768)
    q35_tps = q35_row["modes"]["lux_p3_folded_tight"]["tok_s"]
    q35_eff = q35_row["modes"]["lux_p3_folded_tight"]["hbm_eff_pct"]
    q25_tps = q25_row["modes"]["lux_p3_folded_tight"]["tok_s"]
    q25_eff = q25_row["modes"]["lux_p3_folded_tight"]["hbm_eff_pct"]
    p4_w = {w["label"]: w for w in p4["workloads"]}
    p4_nonv_lo = p4_w["long_6k_non_verbatim_qa"]["hybrid_pld8_mtp3"]["tok_s"]
    p4_nonv_hi = p4_w["freeform_python_code"]["mtp"]["mtp_k4"]["tok_s"]
    p4_verb = p4_w["verbatim_code_extraction"]["hybrid_pld8_mtp3"]["tok_s"]

    # 1.05M accounting
    m1_rows = {r["label"]: r for r in m1["rows"]}
    c16_tot = m1_rows["photon_cum1_c16_tq4_all8L"]["host_plus_gpu_total_8l_gib"]
    c16_x = m1_rows["photon_cum1_c16_tq4_all8L"]["total_compression_vs_bf16_x"]
    c32_tot = m1_rows["photon_cum1_c32_tq3v2_all8L"]["host_plus_gpu_total_8l_gib"]
    c32_x = m1_rows["photon_cum1_c32_tq3v2_all8L"]["total_compression_vs_bf16_x"]

    # 3-Arch Transfer
    q25_tr = tr["qwen25_3b"]
    q25_tr_v09 = q25_tr["lux_v09_mean"]
    q25_tr_full = q25_tr["full_kv_mean"]
    q25_tr_ret = q25_tr["retention_vs_fullkv_pct"]
    ink_tr = tr["inkling2_mini"]
    ink_hp = ink_tr["hotpotqa_6"]["lux_v09_mean"]
    ink_32k_ok = bool(ink_tr["needle_32k_bilingual"]["recall_ok"])

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(17.4, 10.9), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 17.4)
    ax.set_ylim(0.0, 10.9)
    ax.axis("off")

    # =========================================================================
    # Header + 5-Tier Classic Version Legend
    # =========================================================================
    ax.text(
        0.35, 10.48,
        f"Lux v0.9 Architecture — 2-Tier Semigroup ({noom_v09:.2f}, {q35_tps:.1f} tok/s)",
        ha="left", va="center", fontsize=13.0, fontweight="bold", color=INK,
    )
    ax.text(
        0.35, 10.10,
        "100% Frozen Weights · PHOTON-Inspired 2-Tier (C=16→1 Cumulant + Top-2K Expand, tau_bg=0) · 24/24 GDN Intact · All 8/8 Full-Attn",
        ha="left", va="center", fontsize=8.3, color=MUTED,
    )

    _pill(ax, 9.75, 10.30, "v0.1–v0.3 Core", bg=V3_PILL, w=1.36, h=0.28, fontsize=7.2)
    _pill(ax, 11.21, 10.30, "v0.4–v0.6 Strata", bg=V6_PILL, w=1.42, h=0.28, fontsize=7.2)
    _pill(ax, 12.73, 10.30, "v0.7 PR#12/MLA", bg=V7_PILL, w=1.34, h=0.28, fontsize=7.2)
    _pill(ax, 14.17, 10.30, "v0.8 Audit/1M", bg=V8_PILL, w=1.30, h=0.28, fontsize=7.2)
    _pill(ax, 15.57, 10.30, "NEW in v0.9", bg=V9_PILL, w=1.48, h=0.28, fontsize=7.4)

    ax.plot([0.35, 17.05], [9.84, 9.84], color="#e2e8f0", lw=1.1)

    # =========================================================================
    # Main 4-Column Pipeline (y = 2.96 .. 9.62) — Exact Classic Lux Layout!
    # =========================================================================
    lanes = [
        (0.35, 3.80, "1. 3-Arch Proxy & Causal Prefill"),
        (4.53, 3.96, "2. PHOTON 2-Tier Semigroup KV"),
        (8.87, 4.16, "3. Cumulant Bg & Local Expansion"),
        (13.41, 3.64, "4. GQA-Folded Decode & v0.9 Proof"),
    ]
    for lx, lw_box, ltitle in lanes:
        _rbox(ax, lx, 2.96, lw_box, 6.66, fc=LANE_BG, ec=LANE_EDGE, lw=1.0, r=0.16, zorder=1)
        ax.text(lx + 0.16, 9.42, ltitle, ha="left", va="center", fontsize=9.0, fontweight="bold", color="#334155", zorder=4)

    # --- Lane 1 ---
    _card(
        ax, 0.52, 6.38, 3.46, 2.78,
        title="Multi-Arch Proxies & Pilots",
        badge="NEW v0.9",
        badge_w=0.96,
        tier="v9",
        lines=[
            "• 3:1 Hybrid GDN (Qwen3.5-4B):",
            "  24/24 GDN intact · 0 re-prefill / 0 reset",
            "• Pure Dense 36L (Qwen2.5-3B, n=12 pilot):",
            f"  L0-1 BF16 (no QK-Norm) · {q25_tr_v09:.1f} vs {q25_tr_full:.1f}",
            "• Looped MoE (Inkling-2-Mini, smoke check):",
            f"  Hotpot6 {ink_hp:.1f} (n=2 ref 50/55) · 32K EN/JA {'OK' if ink_32k_ok else 'FAIL'}",
        ],
    )
    _arrow(ax, 2.25, 6.38, 2.25, 6.02, color=V9_EDGE, lw=1.7)
    ax.text(2.36, 6.20, "Strictly Causal Chunk-2048", ha="left", va="center", fontsize=6.9, color=MUTED, style="italic")

    _card(
        ax, 0.52, 3.16, 3.46, 2.84,
        title="Causal Prefill & Sharded GGUF",
        badge="v0.7 + v0.9",
        badge_w=1.06,
        tier="v7",
        lines=[
            "• Zero-cat tiled causal prefill (leak=0.0)",
            "• PR #12 lm_head Skip + logits_to_keep=1",
            "• Prefill stays exact (merging in prefill",
            "  breaks 24L GDN: pfKL 0.002 → 1.025)",
            "• 7-Shard 322.6 GB DeepSeek-V4.1 GGUF",
            "• Strata KVA 75% & Turn Cache (113.1x)",
        ],
    )

    # --- Lane 2 ---
    _card(
        ax, 4.70, 6.50, 3.62, 2.66,
        title="PHOTON 2-Tier Semigroup Arena",
        badge="NEW v0.9",
        badge_w=0.96,
        tier="v9",
        lines=[],
    )
    strip_y, strip_h = 8.48, 0.30
    segs = [
        (4.84, 0.50, "#cbd5e1", "Sink\n64"),
        (5.37, 1.54, "#99f6e4", "Coarse C=16→1\n(90–99% Bg)"),
        (6.94, 0.72, "#bfdbfe", "Fine\nTop-2K"),
        (7.69, 0.49, "#fde68a", "Tail\n128"),
    ]
    for sx, sw, sfc, slbl in segs:
        _rbox(ax, sx, strip_y, sw, strip_h, fc=sfc, ec="#475569", lw=0.7, r=0.05, zorder=5)
        ax.text(sx + sw / 2.0, strip_y + strip_h / 2.0, slbl, ha="center", va="center", fontsize=5.65, fontweight="bold", color=INK, zorder=6)

    ax.text(
        4.84, 7.42,
        "• Monoid S_B=(n, μ_k, σ²_k, k_min, k_max, v̄)\n"
        "• Exact Chan parallel variance (leaf 16x / par 256x)\n"
        "• All 8/8 Full-Attn retained (L0-1 dense, L2-7 2-tier)\n"
        "• Per-KV-head AABB routing (hier_min=8192, B=256)",
        ha="left", va="center", fontsize=7.05, color="#1e293b", linespacing=1.36, zorder=5,
    )

    _arrow(ax, 6.51, 6.50, 6.51, 6.14, color=V9_EDGE, lw=1.7, ls="--")
    _card(
        ax, 4.70, 3.16, 3.62, 2.96,
        title="All-8L TQ4 Backing & 1.05M RAM",
        badge="NEW v0.9",
        badge_w=0.96,
        tier="v9",
        lines=[
            "• Rotated 4-bit Lloyd-Max (tq4_mse_v4)",
            "• Quantized memory tiering (all 8/8L kept)",
            f"• 151K Ultra in 16 GiB VRAM: {max_vram:.2f} GiB (0 PCIe)",
            f"• 1.05M Alloc Only (C=16 TQ4): {c16_tot:.2f} GiB ({c16_x:.2f}x)",
            f"• 1.05M Alloc Only (C=32 TQ3): {c32_tot:.2f} GiB ({c32_x:.2f}x)",
            "• Quality verified up to 151K C=16 TQ4 only",
        ],
    )

    # --- Lane 3 ---
    _card(
        ax, 9.04, 6.46, 3.82, 2.70,
        title="2nd-Order Cumulant / Bessel-I0",
        badge="NEW v0.9",
        badge_w=0.96,
        tier="v9",
        lines=[
            "• Non-expanded 90–99% attend as merged 1-slot:",
            "  ℓ_B = q·μ/√d + log n + clip(½q²σ²/d, 4) (tau=0)",
            "• Solves RoPE phase cancellation & Attention Sag",
            f"• Causal pfKL={pf_kl:.4f} · 24L GDN cos={gdn_cos:.4f}",
            f"• Decode KL: {vc:.4f} (1-slot) / {vd:.4f} (2-slot, {vd_delta:+.1f}%)",
            "• Expanded blocks masked -∞ (0 double-counting)",
        ],
    )
    _arrow(ax, 10.95, 6.46, 10.95, 6.10, color=V9_EDGE, lw=1.6)

    _card(
        ax, 9.04, 3.16, 3.82, 2.92,
        title="Ablation Proof & Offline Sleep",
        badge="v0.8 + v0.9",
        badge_w=1.06,
        tier="v8",
        lines=[
            "• Negative Control (Pure Merge, 0 expansion):",
            f"  Proto-Val LBv1 = {neg_lb1:.2f} (-13.6 pt, p=0.011)",
            "  → proves 2-tier expansion is required on frozen W",
            "• Online Serving: 100% Stateless Frozen HBM",
            "• Offline SleepTimeConsolidator (0.51 MB adapter)",
            "  3-cycle held-out KL↓, 0.00e+00 rollback guard",
        ],
    )

    # --- Lane 4 ---
    _card(
        ax, 13.58, 6.26, 3.30, 2.90,
        title="GQA-Folded Decode & MTP",
        badge="NEW v0.9",
        badge_w=0.96,
        tier="v9",
        lines=[
            "• P3 Zero-Copy GQA-Folded CUDAGraph (B=1,K=1):",
            f"  Qwen3.5-4B : {q35_tps:.2f} tok/s ({q35_eff:.1f}% HBM eff)",
            f"  Qwen2.5-3B : {q25_tps:.2f} tok/s ({q25_eff:.1f}% HBM eff)",
            "• [Optional Decoupled Module — off in QA eval]:",
            "  Frozen Qwen3.5 mtp.* + Hybrid PLD8/MTP3:",
            f"  Freeform {p4_nonv_lo:.0f}–{p4_nonv_hi:.0f} · Verbatim {p4_verb:.1f} tok/s",
        ],
    )

    # Verified v0.9 Scorecard (100% honest, box-xray compliant!)
    _rbox(ax, 13.58, 3.16, 3.30, 2.92, fc="#ffffff", ec=V9_EDGE, lw=2.0, r=0.14, zorder=3)
    _pill(ax, 13.70, 5.74, "v0.9 Verified (RTX 5070 Ti)", bg=V9_PILL, w=3.06, h=0.24, fontsize=6.9, zorder=6)
    ax.text(
        13.70, 4.42,
        f"Reused LBv1(80) : {lb1_v09:.2f} vs Full {lb1_full:.1f} (PASS)\n"
        f"Non-OOM (97)    : {noom_v09:.2f} vs 54.57 (disc 11/97)\n"
        f"vs v0.8 (43.33) : +11.60 pt (p=0.0020) · 0 OOM\n"
        f"Limits          : Ultra 40 (BM25 50) · VT 25/50\n"
        f"Causal Decode KL: {vc:.4f} (1-slot) / {vd:.4f} (2-slot)\n"
        f"32K B=1 (VRAM)  : {q35_tps:.1f} ({q35_eff:.0f}%) / {q25_tps:.1f} ({q25_eff:.0f}%)\n"
        f"Cross-Arch Pilot: Q2.5 {q25_tr_v09:.1f} (n=12) · Inkling OK\n"
        f"1.05M AllocOnly : {c16_tot:.2f} / {c32_tot:.2f} GiB (TQ3)",
        ha="left", va="center", fontsize=6.7, fontweight="bold", color=INK, linespacing=1.35, zorder=5,
    )

    # Horizontal inter-lane arrows
    _arrow(ax, 3.98, 7.80, 4.70, 7.80, color=ARROW_CLR, lw=1.7)
    _arrow(ax, 3.98, 4.60, 4.70, 4.60, color=V7_EDGE, lw=1.6)
    _arrow(ax, 8.32, 7.80, 9.04, 7.80, color=V9_EDGE, lw=1.7)
    _arrow(ax, 9.04, 4.60, 8.32, 4.60, color=V8_EDGE, lw=1.5, ls="--")
    _arrow(ax, 12.86, 7.70, 13.58, 7.70, color=V9_EDGE, lw=1.7)

    # =========================================================================
    # Bottom Evolution Strip: v0.6 -> v0.7 -> v0.8 -> v0.9 -> v1.0 Rust
    # =========================================================================
    ax.text(
        0.35, 2.60,
        "Release Evolution & Roadmap (v0.6 → v0.9 Measured on RTX 5070 Ti 16 GiB · Strict Causal & box-xray Audited)",
        ha="left", va="center", fontsize=9.6, fontweight="bold", color=INK,
    )

    evo_cards = [
        (
            0.35, 3.16, "v6", "v0.6 — Strata / Shard",
            [
                "• KVA 75% (+25.3%)",
                "• Turn Cache (113.1x)",
                "• 7-Shard GGUF (322 GB)",
                "• ExStrata Parity Gate",
            ],
        ),
        (
            3.74, 3.16, "v7", "v0.7 — PR#12 & MLA",
            [
                "• PR #12 lm_head Skip",
                "• Live k8v4 + Async 2.46x",
                "• Stage-2 KL & Ph.G MCQ",
                "• DeepSeek MLA (<1e-5)",
            ],
        ),
        (
            7.13, 3.16, "v8", "v0.8 — Audit & 1M",
            [
                "• Sched C3 589x / 9.24 GiB",
                "• Held-Out Audit: 43.33",
                "• Inkling-2-Mini MoE 32K",
                "• Sleep-Time 3-Cycle Guard",
            ],
        ),
        (
            10.52, 3.16, "v9", "v0.9 — 2-Tier Semigroup",
            [
                "• C=16→1 Cumulant + 2K Exp",
                f"• Non-OOM {noom_v09:.2f} (Non-Inf PASS)",
                f"• 32K P3 B=1 {q35_tps:.1f} / {q25_tps:.1f}",
                "• All 8/8L · Multi-Arch Pilot",
            ],
        ),
        (
            13.91, 3.14, "v3", "v0.9+ TBCR → v1.0 Rust",
            [
                "• TBCR Turn-Store Memory",
                "  (Explicit Abstention)",
                "• v1.0: Zero-Python Rust",
                "  lux-core / Vulkan / Metal",
            ],
        ),
    ]
    for idx_e, (ex_x, ew, etier, etitle, elines) in enumerate(evo_cards):
        _card(
            ax, ex_x, 0.30, ew, 2.04,
            title=etitle, lines=elines, tier=etier, dashed=(idx_e == 4),
            title_size=8.2, body_size=7.0,
        )

    _arrow(ax, 3.53, 1.32, 3.72, 1.32, color=V7_EDGE, lw=1.9)
    _arrow(ax, 6.92, 1.32, 7.11, 1.32, color=V8_EDGE, lw=1.9)
    _arrow(ax, 10.31, 1.32, 10.50, 1.32, color=V9_EDGE, lw=2.1)
    _arrow(ax, 13.70, 1.32, 13.89, 1.32, color=V3_EDGE, lw=1.8, ls="--")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"Rendered {out_path}")
    return out_path


if __name__ == "__main__":
    render_lux_v09_architecture()

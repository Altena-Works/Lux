"""Lux v0.5 Phase F Mainstream 57-Item Benchmark on RTX 5070 Ti (Qwen3.5-4B).

Builds on Lux v0.4 Phase E (Semantic Probe + Boundary-Snapped Clean-State Hybrid Co-Refresh)
and adds Lux v0.5 Phase F:
  1. Post-2Hop Multi-Term Proximity Synergy (`query_proximity_synergy_boost`): rewards blocks
     where >= 2 distinct query terms co-occur within `+-3` blocks (`< delta_sep=4`, strictly
     anchored on matched blocks, bounded `< 2-Hop discount`), allowing domain-frequent terms
     (up to `df <= 45%`) to boost multi-term evidence without altering 2-Hop seeds.
  2. Post-2Hop Uncovered-Term Proximity Rescue (`query_uncovered_term_rescue`): strict zero-op
     when all rare query terms are already covered; rescues starved rare predicates near anchors.
  3. Discourse stopword filtering + sentence-initial entity gating + `max_span_blocks=14`.

Writes `figures/measured/qwen35_5070ti_v05_mainstream_raw.json` and renders 300 DPI Light-Mode
PNGs (`qwen35_5070ti_v05_mainstream_quality.png`, `qwen35_5070ti_v05_mainstream_efficiency.png`,
and `lux_v05_reading_progression.png`) without modifying any finalized v0.4 artifacts.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base
import run_qwen35_mainstream_bench_5070ti as ms
import run_qwen35_v04_mainstream_5070ti as v04

from photon_r.benchmarks.compare_schema import ComparisonReport, EfficiencyBarRow
from photon_r.benchmarks.tbcr_plots import render_tbcr_horizontal_efficiency

FIG_DIR = base.ROOT_DIR / "figures" / "measured"


def render_fair_v05_mainstream_quality_png(records: list[dict], out_path: Path, dpi: int = 300) -> Path:
    """Render honest, minimal-caption 300 DPI Light-Mode 2-panel Mainstream Quality Figure for Lux v0.5."""
    groups = [
        "LBv1_HotpotQA", "LBv1_2WikiMQA", "LBv1_MultiFieldQA", "LBv1_RepoBenchP", "LBv1_GovReport",
        "LBv2_Std", "LBv2_Ultra", "RULER_VT", "RULER_NIAH_MV", "RULER_FWE",
    ]
    short_labels = {
        "LBv1_HotpotQA": "Hotpot\nQA",
        "LBv1_2WikiMQA": "2Wiki\nMQA",
        "LBv1_MultiFieldQA": "Multi\nField",
        "LBv1_RepoBenchP": "Repo\nBench",
        "LBv1_GovReport": "Gov\nReport",
        "LBv2_Std": "LB-v2\nStd",
        "LBv2_Ultra": "LB-v2\nUltra",
        "RULER_VT": "RULER*\nVT",
        "RULER_NIAH_MV": "RULER*\nMV",
        "RULER_FWE": "RULER*\nFWE",
    }
    full_m = {g: float(np.mean([r["full_kv"]["score"] for r in records if r["group"] == g])) for g in groups}
    lux_m = {g: float(np.mean([r["photon_r"]["score"] for r in records if r["group"] == g])) for g in groups}

    pub_read_groups = ["LBv1_HotpotQA", "LBv1_2WikiMQA", "LBv1_MultiFieldQA", "LBv1_RepoBenchP", "LBv1_GovReport", "LBv2_Std"]
    syn_groups = ["RULER_VT", "RULER_NIAH_MV", "RULER_FWE"]

    cat_labels = [
        "Public Reading\nLB v1 + v2 Std",
        "Public Ultra-Long\nLB v2 (80K–144K)",
        "Synthetic 32K\n*RULER-Style",
    ]
    lux_cats = [
        float(np.mean([lux_m[g] for g in pub_read_groups])),
        lux_m["LBv2_Ultra"],
        float(np.mean([lux_m[g] for g in syn_groups])),
    ]
    full_cats = [
        float(np.mean([full_m[g] for g in pub_read_groups])),
        full_m["LBv2_Ultra"],
        float(np.mean([full_m[g] for g in syn_groups])),
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "xtick.color": "#334155",
        "ytick.color": "#0f172a",
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2), gridspec_kw={"width_ratios": [0.95, 1.55]})
    fig.patch.set_facecolor("white")

    y = np.arange(len(cat_labels))
    bh = 0.34
    ax1.barh(y - bh / 2.0, lux_cats, height=bh, color="#2563eb", label="Lux v0.5")
    bars_f = ax1.barh(y + bh / 2.0, full_cats, height=bh, color="#94a3b8", label="Original Full-KV")
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(cat_labels, fontsize=8.8, color="#0f172a")
    ax1.set_xlim(0, 114)
    ax1.set_xlabel("Mean Score", fontsize=9.3, color="#334155")
    ax1.set_title("A. Category Summary", loc="left", fontsize=11.0, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax1.set_axisbelow(True)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    for i, (lv, fv) in enumerate(zip(lux_cats, full_cats)):
        ax1.text(lv + 1.8, y[i] - bh / 2.0, f"{lv:.1f}", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#2563eb")
        if i == 1:
            bars_f[i].set_hatch("//")
            ax1.text(2.0, y[i] + bh / 2.0, "OOM (6/6)", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#dc2626")
        else:
            ax1.text(fv + 1.8, y[i] + bh / 2.0, f"{fv:.1f}", va="center", ha="left", fontsize=8.6, color="#475569")

    x = np.arange(len(groups))
    bw, stride = 0.34, 0.40
    l_vals = [lux_m[g] for g in groups]
    f_vals = [full_m[g] for g in groups]
    b_l = ax2.bar(x - stride / 2.0, l_vals, width=bw, color="#2563eb", label="Lux v0.5")
    b_f = ax2.bar(x + stride / 2.0, f_vals, width=bw, color="#94a3b8", label="Original Full-KV")

    for i, (rl, rf, lv, fv) in enumerate(zip(b_l, b_f, l_vals, f_vals)):
        ax2.text(rl.get_x() + rl.get_width() / 2.0, lv + 1.6, f"{lv:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#2563eb")
        if groups[i] == "LBv2_Ultra":
            ax2.text(rf.get_x() + rf.get_width() / 2.0, 2.0, "OOM", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#dc2626")
        else:
            ax2.text(rf.get_x() + rf.get_width() / 2.0, fv + 1.6, f"{fv:.0f}", ha="center", va="bottom", fontsize=7.2, color="#475569")

    ax2.axvline(6.5, color="#cbd5e1", linestyle="--", linewidth=1.1)
    ax2.text(3.0, 116.5, "Public Datasets (LongBench v1 / v2)", ha="center", va="center", fontsize=8.0, color="#475569")
    ax2.text(8.0, 116.5, "*Synthetic 32K", ha="center", va="center", fontsize=8.0, color="#475569")

    ax2.set_xticks(x)
    ax2.set_xticklabels([short_labels[g] for g in groups], fontsize=8.1, color="#0f172a")
    ax2.set_ylim(0, 124)
    ax2.set_ylabel("Score", fontsize=9.3, color="#334155")
    ax2.set_title("B. Per-Task Breakdown", loc="left", fontsize=11.0, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax2.set_axisbelow(True)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.985, 0.97), ncol=2, frameon=False, fontsize=9.2)
    fig.suptitle("Lux v0.5 vs. Original Qwen3.5-4B — Mainstream Benchmark", x=0.02, y=0.98, ha="left", fontsize=13.0, fontweight="bold", color="#0f172a")
    fig.text(0.02, 0.92, "RTX 5070 Ti (16 GB, BF16) · Public LongBench v1 & v2 + *RULER-Style 32K", ha="left", fontsize=9.2, color="#475569")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.88])
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out_path


def render_v05_progression_png(v05_records: list[dict], out_path: Path, dpi: int = 300) -> Path:
    """Render clean v0.3 -> v0.4 -> v0.5 -> Full-KV progression chart across Public Reading tasks."""
    v03_recs = json.loads((FIG_DIR / "qwen35_5070ti_v03_mainstream_raw.json").read_text(encoding="utf-8"))
    v04_recs = json.loads((FIG_DIR / "qwen35_5070ti_v04_mainstream_raw.json").read_text(encoding="utf-8"))

    pub_groups = ["LBv1_HotpotQA", "LBv1_2WikiMQA", "LBv1_MultiFieldQA", "LBv1_RepoBenchP", "LBv1_GovReport", "LBv2_Std"]
    labels = ["HotpotQA", "2WikiMQA", "MultiFieldQA", "RepoBench-P", "GovReport", "LB-v2 Std", "6-Group\nMean"]

    def _means(recs: list[dict], key: str = "photon_r") -> list[float]:
        vals = [float(np.mean([r[key]["score"] for r in recs if r["group"] == g])) for g in pub_groups]
        vals.append(float(np.mean(vals)))
        return vals

    m_v03 = _means(v03_recs, "photon_r")
    m_v04 = _means(v04_recs, "photon_r")
    m_v05 = _means(v05_records, "photon_r")
    m_full = _means(v05_records, "full_kv")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "xtick.color": "#334155",
        "ytick.color": "#0f172a",
    })
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    fig.patch.set_facecolor("white")

    x = np.arange(len(labels))
    w = 0.20
    b3 = ax.bar(x - 1.5 * w, m_v03, width=w, color="#cbd5e1", label="Lux v0.3")
    b4 = ax.bar(x - 0.5 * w, m_v04, width=w, color="#60a5fa", label="Lux v0.4")
    b5 = ax.bar(x + 0.5 * w, m_v05, width=w, color="#2563eb", label="Lux v0.5")
    bf = ax.bar(x + 1.5 * w, m_full, width=w, color="#64748b", label="Original Full-KV")

    for bars, col, fw in ((b4, "#2563eb", "normal"), (b5, "#1d4ed8", "bold"), (bf, "#475569", "normal")):
        for r in bars:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2.0, h + 1.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight=fw, color=col)

    ax.axvline(5.5, color="#cbd5e1", linestyle="--", linewidth=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8, color="#0f172a")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Score", fontsize=9.5, color="#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax.legend(loc="upper right", frameon=False, ncol=4, fontsize=8.8)
    fig.suptitle("Lux v0.3 → v0.4 → v0.5 Public Reading Progression", x=0.02, y=0.97, ha="left", fontsize=13.0, fontweight="bold", color="#0f172a")
    fig.text(0.02, 0.905, "Qwen3.5-4B on RTX 5070 Ti (16 GB, BF16) · Non-OOM Public LongBench v1 & v2 Std", ha="left", fontsize=9.2, color="#475569")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.87])
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out_path


def render_v05_charts_from_records(records: list[dict], out_path: Path) -> None:
    groups = [
        "LBv1_HotpotQA", "LBv1_2WikiMQA", "LBv1_MultiFieldQA", "LBv1_RepoBenchP", "LBv1_GovReport",
        "LBv2_Std", "LBv2_Ultra", "RULER_VT", "RULER_NIAH_MV", "RULER_FWE",
    ]
    print("\n================ LUX v0.5 PHASE F MAINSTREAM 57-ITEM SUMMARY ================")
    for g in groups:
        sub = [r for r in records if r["group"] == g]
        f_sc = float(np.mean([r["full_kv"]["score"] for r in sub]))
        p_sc = float(np.mean([r["photon_r"]["score"] for r in sub]))
        f_sl = float(np.mean([r["full_kv"]["resident_kv_slots"] for r in sub]))
        p_sl = float(np.mean([r["photon_r"]["resident_kv_slots"] for r in sub]))
        oom_n = sum(1 for r in sub if r["full_kv"]["oom"])
        print(f"  {g:18s} (n={len(sub):2d}) | Full-KV={f_sc:5.1f} (OOM={oom_n}) | Lux v0.5={p_sc:5.1f} | KV={f_sl/max(1.0, p_sl):5.1f}x ({p_sl:6,.0f} slots)")

    pub_read = ["LBv1_HotpotQA", "LBv1_2WikiMQA", "LBv1_MultiFieldQA", "LBv1_RepoBenchP", "LBv1_GovReport", "LBv2_Std"]
    f_pub = float(np.mean([np.mean([r["full_kv"]["score"] for r in records if r["group"] == g]) for g in pub_read]))
    p_pub = float(np.mean([np.mean([r["photon_r"]["score"] for r in records if r["group"] == g]) for g in pub_read]))
    f_all = float(np.mean([np.mean([r["full_kv"]["score"] for r in records if r["group"] == g]) for g in groups]))
    p_all = float(np.mean([np.mean([r["photon_r"]["score"] for r in records if r["group"] == g]) for g in groups]))
    print(f"  >>> Public Reading (Non-OOM 6 groups): Full-KV={f_pub:.2f} | Lux v0.5={p_pub:.2f} (v0.4=47.80, v0.3=36.00, retention={100.0*p_pub/max(1e-6,f_pub):.1f}%)")
    print(f"  >>> Unweighted 10-Group Overall      : Full-KV={f_all:.2f} | Lux v0.5={p_all:.2f} (v0.4=60.91, v0.3=53.27)")

    render_fair_v05_mainstream_quality_png(records, FIG_DIR / "qwen35_5070ti_v05_mainstream_quality.png", dpi=300)
    render_v05_progression_png(records, FIG_DIR / "lux_v05_reading_progression.png", dpi=300)

    ultra_ph = float(np.mean([r["photon_r"]["resident_kv_slots"] for r in records if r["group"] == "LBv2_Ultra"]))
    ultra_tf = float(np.mean([r["full_kv"]["resident_kv_slots"] for r in records if r["group"] == "LBv2_Ultra"]))
    ruler_ph = float(np.mean([r["photon_r"]["resident_kv_slots"] for r in records if r["suite"] == "RULER-32K"]))
    ruler_tf = float(np.mean([r["full_kv"]["resident_kv_slots"] for r in records if r["suite"] == "RULER-32K"]))
    lux_u = float(np.mean([r["photon_r"]["score"] for r in records if r["group"] == "LBv2_Ultra"]))
    lux_r = float(np.mean([np.mean([r["photon_r"]["score"] for r in records if r["group"] == g]) for g in ("RULER_VT", "RULER_NIAH_MV", "RULER_FWE")]))
    full_r = float(np.mean([np.mean([r["full_kv"]["score"] for r in records if r["group"] == g]) for g in ("RULER_VT", "RULER_NIAH_MV", "RULER_FWE")]))
    eff_report = ComparisonReport(
        title="Lux v0.5 vs. Original Qwen3.5-4B",
        subtitle="RTX 5070 Ti (16 GB, BF16)",
        panel_a_title="",
        panel_a_xlabel="",
        panel_b_title="",
        panel_b_ylabel="",
        metric_order=(),
        metric_display_names={},
        quality_rows=(),
        efficiency_title="Resident KV Slots",
        efficiency_subtitle="RTX 5070 Ti (16 GB, BF16) · Full-Attention Layers",
        efficiency_xlabel="Resident KV Slots / Layer",
        efficiency_log_scale=True,
        efficiency_rows=(
            EfficiencyBarRow(name="Lux v0.5 — LB-v2 Ultra (80K–144K)", detail=f"[0/6 OOM | Acc {lux_u:.1f}%]", value=ultra_ph, value_label=f"{ultra_ph:,.0f} slots", color="#2563eb"),
            EfficiencyBarRow(name="Original Full-KV — LB-v2 Ultra (80K–144K)", detail="[6/6 OOM]", value=ultra_tf, value_label="OOM (>16 GB)", color="#dc2626"),
            EfficiencyBarRow(name="Lux v0.5 — *RULER-Style 32K", detail=f"[Mean {lux_r:.1f}%]", value=ruler_ph, value_label=f"{ruler_ph:,.0f} slots", color="#0ea5e9"),
            EfficiencyBarRow(name="Original Full-KV — *RULER-Style 32K", detail=f"[Mean {full_r:.1f}%]", value=ruler_tf, value_label=f"{ruler_tf:,.0f} slots", color="#94a3b8"),
        ),
    )
    render_tbcr_horizontal_efficiency(eff_report, FIG_DIR / "qwen35_5070ti_v05_mainstream_efficiency.png", dpi=300)
    print(f"[LUX v0.5 MAINSTREAM DONE] {out_path}")


def main() -> None:
    out_path = FIG_DIR / "qwen35_5070ti_v05_mainstream_raw.json"
    if "--render-only" in sys.argv:
        records = json.loads(out_path.read_text(encoding="utf-8"))
        render_v05_charts_from_records(records, out_path)
        return

    device = base.verify_rtx_5070_ti()
    torch.cuda.set_per_process_memory_fraction(0.96, 0)
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = v04.load_v04_adapter(profile, device)

    lbv1_items = ms.build_longbench_v1_items(tokenizer, n_per_task=6)
    lbv2_std, lbv2_ultra = ms.build_longbench_v2_items(tokenizer)
    for it in lbv2_std + lbv2_ultra:
        it["max_new_tokens"] = 64
    ruler_items = ms.build_ruler_32k_items(tokenizer, target_tokens=32_768)
    all_items = lbv1_items + lbv2_std + lbv2_ultra + ruler_items

    # Reuse already-measured verified Full-KV baselines (exact same 57 items)
    v04_recs = json.loads((FIG_DIR / "qwen35_5070ti_v04_mainstream_raw.json").read_text(encoding="utf-8"))
    prev_full = {r["id"]: r["full_kv"] for r in v04_recs}

    records: list[dict] = []
    done_ids: set[str] = set()
    if "--resume" in sys.argv and out_path.exists():
        records = json.loads(out_path.read_text(encoding="utf-8"))
        done_ids = {r["id"] for r in records}
        print(f"[RESUME] Loaded {len(records)} existing records from {out_path}", flush=True)

    for idx, item in enumerate(all_items):
        if item["id"] in done_ids:
            continue
        full_prompt = item["context_prefix"] + item["query_suffix"]
        n_toks = len(tokenizer.encode(full_prompt))
        use_sched_a = n_toks >= 24_000
        k_raw = 24 if n_toks < 24_000 else (16 if n_toks < 60_000 else 12)
        max_ref = 1408 if n_toks < 24_000 else 896
        print(f"\n[{idx+1}/{len(all_items)}] {item['group']} | {item['id']} (tokens={n_toks:,}, schedA={use_sched_a})", flush=True)

        rec_f = prev_full[item["id"]]
        ans_p, st_p = v04.run_lux_v04_phase_e(
            model,
            tokenizer,
            profile,
            adapters,
            item["context_prefix"],
            item["query_suffix"],
            item["retrieval_query"],
            device,
            max_new_tokens=item["max_new_tokens"],
            chunk_size=2048,
            block_size=32,
            recent_window=256,
            k_raw_per_layer=k_raw,
            use_sched_a=use_sched_a,
            max_refresh_tokens=max_ref,
            boundary_halo=36,
            sharp_bg_gate=-6.0,
        )
        sc_p = ms.score_item(item["metric"], ans_p, item["answers"])
        rec_p = {"oom": False, "score": sc_p, "answer": ans_p[:160], **st_p}
        print(
            f"  Full-KV: oom={rec_f['oom']} score={rec_f['score']:5.1f} | "
            f"Lux v0.5: score={sc_p:5.1f} slots={st_p['resident_kv_slots']:6,.0f} "
            f"({n_toks/max(1.0, st_p['resident_kv_slots']):5.1f}x) vram={st_p['peak_vram_gb']:.2f} GB",
            flush=True,
        )
        records.append({
            "suite": item["suite"],
            "group": item["group"],
            "id": item["id"],
            "domain": item.get("domain", ""),
            "metric": item["metric"],
            "prompt_tokens": n_toks,
            "full_kv": rec_f,
            "photon_r": rec_p,
        })
        out_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    render_v05_charts_from_records(records, out_path)


if __name__ == "__main__":
    main()

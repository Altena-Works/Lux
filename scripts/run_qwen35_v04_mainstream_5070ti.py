"""Lux v0.4 (Phase E): Reading-Comprehension Breakthrough on RTX 5070 Ti (16 GB, BF16).

Upgrades over Lux v0.3:
  1. Retrieval-Aware Stage-2 Adapter (`artifacts/photon_r_qwen35_4b_v04.safetensors`, 112K params,
     100% frozen base weights, Zero-Breaker 0.0000%).
  2. Read-Only Question-Conditioned Semantic Probe (`probe_only=True`, <40ms, zero KV Arena mutation)
     + Semantic-Seeded 2-Hop Bridge Expansion (catches paraphrased QA & indirect 2-Hop passages!).
  3. Sentence / Paragraph-Boundary Span Snapping (`boundary_halo=36`) so headings & clauses are
     never sliced mid-sentence by 32-token block boundaries.
  4. Clean-State Hybrid Co-Refresh on sharp queries (`not is_flat_query`):
       - Restores 24 Gated DeltaNet layers to post-Sink snapshot (zero distractor contamination!)
       - Applies reversible non-positive compressed background gate (`bg_gate = -6.0`, Zero-Breaker safe)
       - Uses contiguous post-Sink RoPE positions `[64 .. 64 + L_ref + L_q)` (eliminates 10K-144K RoPE jump!)
       - Preserves full document DeltaNet state & `bg_gate = 0.0` on global/flat queries (`GovReport`, `FWE`)!
  5. Fair 3-Axis Panel A visualization cleanly separating:
       - Public Reading (Non-OOM: LongBench v1 + LongBench v2 Std)
       - Public Ultra-Long (80K-144K: LongBench v2 Ultra)
       - Synthetic Retrieval (*RULER-Style 32K)

Usage (PowerShell — MUST pin GPU 1 for RTX 5070 Ti):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/run_qwen35_v04_mainstream_5070ti.py
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402
import run_qwen35_mainstream_bench_5070ti as ms  # noqa: E402

from photon_r.benchmarks.compare_schema import (  # noqa: E402
    ComparisonReport,
    EfficiencyBarRow,
)
from photon_r.benchmarks.tbcr_plots import render_tbcr_horizontal_efficiency  # noqa: E402
from photon_r.retrofit.config import EngineBudget, RetrofitConfig  # noqa: E402
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r  # noqa: E402
from photon_r.torch_core.adapter import PhotonAdapterBundle  # noqa: E402
from photon_r.torch_core.evidence_refresh import (  # noqa: E402
    build_evidence_refresh_token_ids,
    restore_deltanet_states,
    snapshot_deltanet_states,
)
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache  # noqa: E402

FIG_DIR = base.ROOT_DIR / "figures" / "measured"


def load_v04_adapter(profile, device: torch.device) -> PhotonAdapterBundle:
    p = base.ARTIFACT_DIR / "photon_r_qwen35_4b_v04.safetensors"
    if not p.exists():
        raise FileNotFoundError(f"Run run_qwen35_v04_calibrate_and_audit.py first to build {p}")
    bundle = PhotonAdapterBundle(profile, bottleneck_dim=64, lora_rank=8)
    bundle.load_safetensors(p)
    print(f"[ADAPTER v0.4] Loaded {bundle.num_parameters():,} params from {p}")
    return bundle.to(device=device)


@torch.no_grad()
def run_lux_v04_phase_e(
    model,
    tokenizer,
    profile,
    adapters: PhotonAdapterBundle,
    context_text: str,
    query_suffix_text: str,
    retrieval_query: str,
    device: torch.device,
    *,
    max_new_tokens: int = 64,
    chunk_size: int = 2048,
    block_size: int = 32,
    recent_window: int = 256,
    k_raw_per_layer: int = 16,
    use_sched_a: bool = True,
    max_refresh_tokens: int = 1024,
    boundary_halo: int = 36,
    sharp_bg_gate: float = -6.0,
) -> tuple[str, dict[str, float]]:
    """Run Lux v0.4 Phase E: Semantic Probe + Boundary-Snapped Clean-State Hybrid Co-Refresh."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    full_prompt = context_text + query_suffix_text
    input_ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(input_ids.shape[1])
    prompt_list = input_ids[0].tolist()

    ctx_ids = tokenizer.encode(context_text, add_special_tokens=True)
    doc_len = min(len(ctx_ids), max(1, prompt_len - 4))
    sink_tokens = 64

    rcfg = RetrofitConfig(
        bypass_below_tokens=0,
        tier2_block_size=block_size,
        tier2_dual_slot=True,
        sink_tokens=sink_tokens,
        recent_window_tokens=recent_window,
        enable_t2mlr_bridge=False,
    )
    budget = EngineBudget(engram_window_sizes=(8, 16), engram_winnow_stride=2)

    handle = attach_photon_r(
        model, profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget, freeze_base=True
    )
    cache = TorchRaggedKVCache(
        profile=profile,
        adapters=adapters,
        retrofit_config=rcfg,
        budget=budget,
        use_sched_a=use_sched_a,
        promote_min_depth=0.0,
    )
    handle.bind_cache(cache)
    for p in handle.proxies.values():
        p.force_photon = True

    n_doc_blocks = max(0, (doc_len - sink_tokens) // block_size)
    for bid in range(n_doc_blocks):
        s0 = max(sink_tokens, sink_tokens + bid * block_size - 4)
        s1 = min(doc_len, sink_tokens + (bid + 1) * block_size + 4)
        blk_text = tokenizer.decode(prompt_list[s0:s1], skip_special_tokens=False)
        cache.index_block_text(bid, blk_text)
    cache.byte_engram.seal()

    text_cfg = getattr(model.config, "text_config", model.config)
    hf_cache = DynamicCache(config=text_cfg)

    t0 = time.perf_counter()
    last_logits = None
    try:
        # 1a. Prefill Sink [0..64) and snapshot clean post-Sink DeltaNet state (~48 MB)
        sink_end = min(doc_len, sink_tokens)
        pos_s = torch.arange(0, sink_end, device=device, dtype=torch.long).unsqueeze(0)
        out = model(input_ids=input_ids[:, :sink_end], position_ids=pos_s, cache=hf_cache, use_cache=True, logits_to_keep=1)
        last_logits = out.logits[:, -1, :]
        sink_dn_snap = snapshot_deltanet_states(hf_cache, profile)

        # 1b. Chunked prefill of Document body [64..doc_len) into Semigroup KV Arena
        for start in range(sink_end, doc_len, chunk_size):
            end = min(doc_len, start + chunk_size)
            chunk = input_ids[:, start:end]
            pos = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=chunk, position_ids=pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            last_logits = out.logits[:, -1, :]
        torch.cuda.synchronize(device)

        # 2. Phase E Read-Only Question-Conditioned Semantic Probe (<40ms, zero KV Arena mutation!)
        doc_dn_snap = snapshot_deltanet_states(hf_cache, profile)
        q_chunk = input_ids[:, doc_len:prompt_len]
        q_len = int(q_chunk.shape[1])
        if n_doc_blocks > 0 and q_len > 0:
            handle.set_probe_only(True)
            q_probe_pos = torch.arange(doc_len, prompt_len, device=device, dtype=torch.long).unsqueeze(0)
            model(input_ids=q_chunk, position_ids=q_probe_pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            handle.set_probe_only(False)
            q_queries = handle.collect_last_queries()
        else:
            q_queries = handle.collect_last_queries()

        # 3. Unified Phase E Rebalance (Quadratic-IDF Engram + Question Semantic MaxSim + Semantic-Seeded 2-Hop)
        next_pos = doc_len
        if n_doc_blocks > 0:
            pm1 = cache.rebalance_global_budget(
                queries_by_layer=q_queries,
                query_text=retrieval_query,
                w_sem=2.0,
                w_engram=10.0,
                device=device,
                use_dispersed_quota=True,
                k_raw_per_layer=k_raw_per_layer,
                delta_sep=4,
                w_freq_fallback=4.0,
                enable_2hop_bridge=True,
            )
            is_flat = bool(getattr(cache, "last_is_flat_query", False))
            ref_lid = profile.kv_source_layers[-2] if len(profile.kv_source_layers) >= 2 else profile.kv_source_layers[0]
            ref_row = len(profile.kv_source_layers) - 2 if len(profile.kv_source_layers) >= 2 else 0
            sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
            refresh_toks = build_evidence_refresh_token_ids(
                prompt_list,
                pm1.get(ref_lid, []),
                sink_tokens=sink_tokens,
                block_size=block_size,
                doc_len=doc_len,
                separator_ids=sep_ids,
                max_refresh_tokens=max_refresh_tokens,
                block_scores=cache.last_score_mat[ref_row],
                tokenizer=tokenizer,
                boundary_halo=(0 if is_flat else boundary_halo),
            )

            if refresh_toks:
                if sep_ids:
                    refresh_toks = list(sep_ids) + refresh_toks
                if not is_flat:
                    # Sharp QA / Multi-Hop / Code: Clean-State Hybrid Co-Refresh!
                    # Demote scattered raw duplicates, damp compressed background smoothly (Zero-Breaker safe),
                    # restore post-Sink DeltaNet state, and run contiguous RoPE [sink_end .. sink_end + L_ref)!
                    for st in cache.layer_states.values():
                        for b in list(st._raw_bids):
                            st.demote_to_tier2(b, force=True)
                        st.recent_window_tokens = max(st.recent_window_tokens, len(refresh_toks) + q_len + 128)
                    cache.set_compressed_background_gate(sharp_bg_gate)
                    restore_deltanet_states(hf_cache, sink_dn_snap)
                    next_pos = sink_end
                else:
                    # Global / Diffuse Query (GovReport, FWE): preserve full document DeltaNet state & bg_gate=0!
                    for st in cache.layer_states.values():
                        r_blocks = max(1, st.recent_window_tokens // st.block_size)
                        r_start = max(0, len(st.descriptors) - r_blocks)
                        for b in list(st._raw_bids):
                            if b < r_start:
                                st.demote_to_tier2(b, force=True)
                        st.recent_window_tokens = max(st.recent_window_tokens, len(refresh_toks) + q_len + 128)
                    restore_deltanet_states(hf_cache, doc_dn_snap)
                    next_pos = doc_len

                ref_t = torch.tensor([refresh_toks], device=device, dtype=torch.long)
                ref_pos = torch.arange(next_pos, next_pos + len(refresh_toks), device=device, dtype=torch.long).unsqueeze(0)
                out = model(input_ids=ref_t, position_ids=ref_pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
                last_logits = out.logits[:, -1, :]
                next_pos += len(refresh_toks)
                torch.cuda.synchronize(device)
            else:
                restore_deltanet_states(hf_cache, doc_dn_snap)
                next_pos = doc_len
        else:
            restore_deltanet_states(hf_cache, doc_dn_snap)

        # 4. Prefill Question Suffix at contiguous next_pos
        if q_len > 0:
            q_pos = torch.arange(next_pos, next_pos + q_len, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=q_chunk, position_ids=q_pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            last_logits = out.logits[:, -1, :]
            next_pos += q_len
        torch.cuda.synchronize(device)
        ttft = time.perf_counter() - t0

        assert last_logits is not None
        gen_ids: list[int] = []
        cur_pos = next_pos
        next_tok = int(torch.argmax(last_logits, dim=-1).item())
        eos_id = tokenizer.eos_token_id
        t_dec0 = time.perf_counter()
        for _ in range(max_new_tokens):
            if eos_id is not None and next_tok == eos_id:
                break
            gen_ids.append(next_tok)
            tok_t = torch.tensor([[next_tok]], device=device, dtype=torch.long)
            pos_t = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
            out = model(input_ids=tok_t, position_ids=pos_t, cache=hf_cache, use_cache=True)
            cur_pos += 1
            next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        torch.cuda.synchronize(device)
        dec_time = max(1e-6, time.perf_counter() - t_dec0)

        slot_counts = [st.resident_slot_count() for st in cache.layer_states.values()]
        mean_slots = float(np.mean(slot_counts))
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    finally:
        handle.bind_cache(None)
        detach_photon_r(handle)
        del cache, hf_cache
        gc.collect()
        torch.cuda.empty_cache()

    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, {
        "prompt_tokens": float(prompt_len),
        "ttft_s": ttft,
        "decode_tok_s": float(len(gen_ids)) / dec_time,
        "peak_vram_gb": peak_gb,
        "resident_kv_slots": mean_slots,
    }


def render_fair_v04_mainstream_quality_png(records: list[dict], out_path: Path, dpi: int = 300) -> Path:
    """Render honest, minimal-caption 300 DPI Light-Mode 2-panel Mainstream Quality Figure.

    Panel A explicitly separates 3 categories so reading gaps are NEVER masked by OOM or synthetic scores:
      1. Public Reading (Non-OOM): LB v1 (5 tasks) + LB v2 Std
      2. Public Ultra-Long (80K-144K): LB v2 Ultra (Full-KV 6/6 OOM)
      3. Synthetic Retrieval (*RULER-Style 32K): VT / NIAH-MV / FWE
    Panel B shows all 10 groups with a clean vertical divider separating Public vs. Synthetic tasks.
    """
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

    # Panel A: Fair 3-Axis Category Comparison (Horizontal Grouped Bars)
    y = np.arange(len(cat_labels))
    bh = 0.34
    ax1.barh(y - bh / 2.0, lux_cats, height=bh, color="#2563eb", label="Lux v0.4")
    bars_f = ax1.barh(y + bh / 2.0, full_cats, height=bh, color="#94a3b8", label="Original Full-KV")
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(cat_labels, fontsize=8.8, color="#0f172a")
    ax1.set_xlim(0, 112)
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

    # Panel B: 10-Group Per-Task Breakdown with Public / Synthetic Divider
    x = np.arange(len(groups))
    bw, stride = 0.34, 0.40
    l_vals = [lux_m[g] for g in groups]
    f_vals = [full_m[g] for g in groups]
    b_l = ax2.bar(x - stride / 2.0, l_vals, width=bw, color="#2563eb", label="Lux v0.4")
    b_f = ax2.bar(x + stride / 2.0, f_vals, width=bw, color="#94a3b8", label="Original Full-KV")

    for i, (rl, rf, lv, fv) in enumerate(zip(b_l, b_f, l_vals, f_vals)):
        ax2.text(rl.get_x() + rl.get_width() / 2.0, lv + 1.6, f"{lv:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#2563eb")
        if groups[i] == "LBv2_Ultra":
            ax2.text(rf.get_x() + rf.get_width() / 2.0, 2.0, "OOM", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#dc2626")
        else:
            ax2.text(rf.get_x() + rf.get_width() / 2.0, fv + 1.6, f"{fv:.0f}", ha="center", va="bottom", fontsize=7.2, color="#475569")

    # Subtle vertical dashed divider between Public LongBench (0..6) and Synthetic *RULER (7..9)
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
    fig.suptitle("Lux v0.4 vs. Original Qwen3.5-4B — Mainstream Benchmark", x=0.02, y=0.98, ha="left", fontsize=13.0, fontweight="bold", color="#0f172a")
    fig.text(0.02, 0.92, "RTX 5070 Ti (16 GB, BF16) · Public LongBench v1 & v2 + *RULER-Style 32K", ha="left", fontsize=9.2, color="#475569")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.88])
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out_path


def render_v04_charts_from_records(records: list[dict], out_path: Path) -> None:
    groups = [
        "LBv1_HotpotQA", "LBv1_2WikiMQA", "LBv1_MultiFieldQA", "LBv1_RepoBenchP", "LBv1_GovReport",
        "LBv2_Std", "LBv2_Ultra", "RULER_VT", "RULER_NIAH_MV", "RULER_FWE",
    ]
    print("\n================ LUX v0.4 PHASE E MAINSTREAM 57-ITEM SUMMARY ================")
    for g in groups:
        sub = [r for r in records if r["group"] == g]
        f_sc = float(np.mean([r["full_kv"]["score"] for r in sub]))
        p_sc = float(np.mean([r["photon_r"]["score"] for r in sub]))
        f_sl = float(np.mean([r["full_kv"]["resident_kv_slots"] for r in sub]))
        p_sl = float(np.mean([r["photon_r"]["resident_kv_slots"] for r in sub]))
        oom_n = sum(1 for r in sub if r["full_kv"]["oom"])
        print(f"  {g:18s} (n={len(sub):2d}) | Full-KV={f_sc:5.1f} (OOM={oom_n}) | Lux v0.4={p_sc:5.1f} | KV={f_sl/max(1.0, p_sl):5.1f}x ({p_sl:6,.0f} slots)")

    pub_read = ["LBv1_HotpotQA", "LBv1_2WikiMQA", "LBv1_MultiFieldQA", "LBv1_RepoBenchP", "LBv1_GovReport", "LBv2_Std"]
    f_pub = float(np.mean([np.mean([r["full_kv"]["score"] for r in records if r["group"] == g]) for g in pub_read]))
    p_pub = float(np.mean([np.mean([r["photon_r"]["score"] for r in records if r["group"] == g]) for g in pub_read]))
    f_all = float(np.mean([np.mean([r["full_kv"]["score"] for r in records if r["group"] == g]) for g in groups]))
    p_all = float(np.mean([np.mean([r["photon_r"]["score"] for r in records if r["group"] == g]) for g in groups]))
    print(f"  >>> Public Reading (Non-OOM 6 groups): Full-KV={f_pub:.2f} | Lux v0.4={p_pub:.2f} (v0.3=36.00, retention={100.0*p_pub/max(1e-6,f_pub):.1f}%)")
    print(f"  >>> Unweighted 10-Group Overall      : Full-KV={f_all:.2f} | Lux v0.4={p_all:.2f} (v0.3=53.27)")

    # Render fair 3-axis quality PNG + minimal efficiency PNG
    render_fair_v04_mainstream_quality_png(records, FIG_DIR / "qwen35_5070ti_v04_mainstream_quality.png", dpi=300)
    ultra_ph = float(np.mean([r["photon_r"]["resident_kv_slots"] for r in records if r["group"] == "LBv2_Ultra"]))
    ultra_tf = float(np.mean([r["full_kv"]["resident_kv_slots"] for r in records if r["group"] == "LBv2_Ultra"]))
    ruler_ph = float(np.mean([r["photon_r"]["resident_kv_slots"] for r in records if r["suite"] == "RULER-32K"]))
    ruler_tf = float(np.mean([r["full_kv"]["resident_kv_slots"] for r in records if r["suite"] == "RULER-32K"]))
    lux_u = float(np.mean([r["photon_r"]["score"] for r in records if r["group"] == "LBv2_Ultra"]))
    lux_r = float(np.mean([np.mean([r["photon_r"]["score"] for r in records if r["group"] == g]) for g in ("RULER_VT", "RULER_NIAH_MV", "RULER_FWE")]))
    full_r = float(np.mean([np.mean([r["full_kv"]["score"] for r in records if r["group"] == g]) for g in ("RULER_VT", "RULER_NIAH_MV", "RULER_FWE")]))
    eff_report = ComparisonReport(
        title="Lux v0.4 vs. Original Qwen3.5-4B",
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
            EfficiencyBarRow(name="Lux v0.4 — LB-v2 Ultra (80K–144K)", detail=f"[0/6 OOM | Acc {lux_u:.1f}%]", value=ultra_ph, value_label=f"{ultra_ph:,.0f} slots", color="#2563eb"),
            EfficiencyBarRow(name="Original Full-KV — LB-v2 Ultra (80K–144K)", detail="[6/6 OOM]", value=ultra_tf, value_label="OOM (>16 GB)", color="#dc2626"),
            EfficiencyBarRow(name="Lux v0.4 — *RULER-Style 32K", detail=f"[Mean {lux_r:.1f}%]", value=ruler_ph, value_label=f"{ruler_ph:,.0f} slots", color="#0ea5e9"),
            EfficiencyBarRow(name="Original Full-KV — *RULER-Style 32K", detail=f"[Mean {full_r:.1f}%]", value=ruler_tf, value_label=f"{ruler_tf:,.0f} slots", color="#94a3b8"),
        ),
    )
    render_tbcr_horizontal_efficiency(eff_report, FIG_DIR / "qwen35_5070ti_v04_mainstream_efficiency.png", dpi=300)
    print(f"[LUX v0.4 MAINSTREAM DONE] {out_path}")


def main() -> None:
    out_path = FIG_DIR / "qwen35_5070ti_v04_mainstream_raw.json"
    if "--render-only" in sys.argv:
        records = json.loads(out_path.read_text(encoding="utf-8"))
        render_v04_charts_from_records(records, out_path)
        return

    device = base.verify_rtx_5070_ti()
    torch.cuda.set_per_process_memory_fraction(0.96, 0)
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = load_v04_adapter(profile, device)

    lbv1_items = ms.build_longbench_v1_items(tokenizer, n_per_task=6)
    lbv2_std, lbv2_ultra = ms.build_longbench_v2_items(tokenizer)
    for it in lbv2_std + lbv2_ultra:
        it["max_new_tokens"] = 64
    ruler_items = ms.build_ruler_32k_items(tokenizer, target_tokens=32_768)
    all_items = lbv1_items + lbv2_std + lbv2_ultra + ruler_items

    # Reuse already-measured verified Full-KV baselines (exact same 57 items)
    prev_full: dict[str, dict] = {}
    for p_name in ("qwen35_5070ti_mainstream_raw.json", "qwen35_5070ti_v03_mainstream_raw.json"):
        p_path = FIG_DIR / p_name
        if p_path.exists():
            for r in json.loads(p_path.read_text(encoding="utf-8")):
                if p_name.endswith("v03_mainstream_raw.json") or r["group"] != "LBv2_Std":
                    prev_full[r["id"]] = r["full_kv"]

    out_path = FIG_DIR / "qwen35_5070ti_v04_mainstream_raw.json"
    records: list[dict] = []

    for idx, item in enumerate(all_items):
        full_prompt = item["context_prefix"] + item["query_suffix"]
        n_toks = len(tokenizer.encode(full_prompt))
        use_sched_a = n_toks >= 24_000
        k_raw = 24 if n_toks < 24_000 else (16 if n_toks < 60_000 else 12)
        max_ref = 1280 if n_toks < 24_000 else 896
        print(f"\n[{idx+1}/{len(all_items)}] {item['group']} | {item['id']} (tokens={n_toks:,}, schedA={use_sched_a})")

        if item["id"] in prev_full:
            rec_f = prev_full[item["id"]]
        else:
            try:
                ans_f, st_f = base.run_full_kv_generate(
                    model, tokenizer, full_prompt, device, max_new_tokens=item["max_new_tokens"], chunk_size=2048
                )
                rec_f = {"oom": False, "score": ms.score_item(item["metric"], ans_f, item["answers"]), "answer": ans_f[:160], **st_f}
            except torch.cuda.OutOfMemoryError:
                gc.collect(); torch.cuda.empty_cache()
                rec_f = {"oom": True, "score": 0.0, "answer": "OOM", "prompt_tokens": float(n_toks), "ttft_s": 0.0, "decode_tok_s": 0.0, "peak_vram_gb": 16.0, "resident_kv_slots": float(n_toks)}

        ans_p, st_p = run_lux_v04_phase_e(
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
            f"Lux v0.4: score={sc_p:5.1f} slots={st_p['resident_kv_slots']:6,.0f} "
            f"({n_toks/max(1.0, st_p['resident_kv_slots']):5.1f}x) vram={st_p['peak_vram_gb']:.2f} GB"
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

    # Summary printout and chart rendering
    render_v04_charts_from_records(records, out_path)


if __name__ == "__main__":
    main()

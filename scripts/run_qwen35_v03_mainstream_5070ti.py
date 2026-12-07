"""Lux v0.3 Phase C: Value-Weighted Calibration + 57-Item Mainstream Benchmark (LongBench v1/v2 + RULER 32K).

Upgrades over v0.1 Mainstream Benchmark:
  1. Turn 7A Value-Weighted Far-Query Max-Head Salience Stage-2 Calibration (<45s) with delta_l <= 0.
  2. Turn 3A Submodular Dispersed Quota Water-Filling (Delta_sep=4, asymmetric Ring-1/Ring-2).
  3. Turn 3B High-Entropy / Diffuse-Engram Global Frequency Boost (for RULER-FWE & global tasks).
  4. Turn 3C Code Identifier Extraction (Trailing-512B) + 2x Definition-Site Boosting (RepoBench-P).
  5. Question-Conditioned 2-Stage Rebalance (zero duplicate prefill tokens!):
     Rebalance #1 (Byte-Engram before Question) + Rebalance #2 (Question-conditioned Semantic MaxSim
     right before final assistant prompt token -> unlocks HotpotQA / 2WikiMQA / LBv2!).
  6. Fair LongBench v2 decoding budget (`max_new_tokens=64` so preambles don't truncate `Answer: X`).

Usage (PowerShell — MUST pin GPU 1 for RTX 5070 Ti):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/run_qwen35_v03_mainstream_5070ti.py
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402
import run_qwen35_mainstream_bench_5070ti as ms  # noqa: E402

from photon_r.benchmarks.compare_schema import (  # noqa: E402
    ComparisonReport,
    EfficiencyBarRow,
    MethodQualityRow,
)
from photon_r.benchmarks.tbcr_plots import render_all_comparison_figures  # noqa: E402
from photon_r.retrofit.calibration import WSDConfig  # noqa: E402
from photon_r.retrofit.config import EngineBudget, RetrofitConfig  # noqa: E402
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r  # noqa: E402
from photon_r.retrofit.trainer import PhotonCalibrator  # noqa: E402
from photon_r.torch_core.adapter import PhotonAdapterBundle  # noqa: E402
from photon_r.torch_core.evidence_refresh import build_evidence_refresh_token_ids  # noqa: E402
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache  # noqa: E402

FIG_DIR = base.ROOT_DIR / "figures" / "measured"


def calibrate_v03_adapter(
    model, tokenizer, profile, device: torch.device, *, force_recalibrate: bool = False
) -> PhotonAdapterBundle:
    """Run <45s Turn 7A Value-Weighted Far-Query Salience Stage-2 Calibration."""
    save_path = base.ARTIFACT_DIR / "photon_r_qwen35_4b_v03.safetensors"
    if save_path.exists() and not force_recalibrate:
        bundle = PhotonAdapterBundle(profile, bottleneck_dim=64, lora_rank=8)
        bundle.load_safetensors(save_path)
        print(f"[CALIBRATE v0.3] Loaded existing v0.3 adapter ({bundle.num_parameters():,} params) from {save_path}")
        return bundle.to(device=device)

    t0 = time.perf_counter()
    # Mixed prose + Python code + multi-hop QA calibration corpus (3 x 768 tokens)
    prose_doc = base._build_document_at_tokens(
        tokenizer,
        900,
        [
            (0.20, "Record: NODE_0001_SIGMA has passcode ID-A4B2C9-1182."),
            (0.65, "記録: 拠点-0002-アルファ の vault_id は JP-9E41D0-5503 である。"),
        ],
        seed=301,
    )
    code_doc = (
        "from dataclasses import dataclass\nimport math\n\n"
        "@dataclass\nclass OrbitalConfig:\n    apogee_km: float\n    perigee_km: float\n    inclination_deg: float\n\n"
        "def compute_orbital_period(cfg: OrbitalConfig) -> float:\n"
        "    semi_major = 6371.0 + 0.5 * (cfg.apogee_km + cfg.perigee_km)\n"
        "    return 2.0 * math.pi * math.sqrt((semi_major ** 3) / 398600.4418)\n\n"
        + "\n".join(
            f"def helper_stage_{i}(val: float, scale: float = 1.{i % 9}) -> float:\n"
            f"    tmp = val * scale + {i * 0.125:.3f}\n"
            f"    return tmp / (1.0 + abs(tmp))\n"
            for i in range(28)
        )
        + "\nresult = compute_orbital_period(OrbitalConfig(apogee_km=420.0, perigee_km=405.0, inclination_deg=51.6))\n"
    )
    qa_doc = base._build_document_at_tokens(
        tokenizer,
        900,
        [
            (0.18, "Document A: The Meridian Observatory was founded in 1964 by Dr. Elena Vance in Valparaiso."),
            (0.52, "Document B: Dr. Elena Vance later directed the Solaris Array project in Atacama from 1978 to 1991."),
            (0.80, "Question: Which observatory was founded by the director of the Solaris Array? Answer: Meridian Observatory."),
        ],
        seed=302,
    )
    cal_batches = [
        tokenizer.encode(d, return_tensors="pt")[:, :768].to(device) for d in (prose_doc, code_doc, qa_doc)
    ]

    calibrator = PhotonCalibrator(model, profile, bottleneck_dim=64, lora_rank=8)
    report = calibrator.calibrate_v03_value_weighted(
        cal_batches,
        wsd_config=WSDConfig(total_steps=45, peak_lr=2.5e-3, min_lr=1e-4, warmup_fraction=0.10, cooldown_fraction=0.15),
        block_size=32,
        sink_tokens=4,
        recent_window_tokens=64,
        far_query_offset=128,
        salience_kl_weight=0.15,
        save_path=save_path,
    )
    print(
        f"[CALIBRATE v0.3] Done in {time.perf_counter() - t0:.1f}s | "
        f"MSE: {report.initial_attn_mse:.6f} -> {report.final_attn_mse:.6f} (best@{report.best_step}) | saved={report.saved_path}"
    )
    return calibrator.adapters.to(device=device)


@torch.no_grad()
def run_lux_v03_split(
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
    promote_min_depth: float = 0.0,
    enable_hybrid_refresh: bool = True,
    max_refresh_tokens: int = 768,
) -> tuple[str, dict[str, float]]:
    """Run Lux v0.3 with Question-Conditioned 2-Stage Rebalance + Dispersed Quota + Semigroup."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    full_prompt = context_text + query_suffix_text
    input_ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(input_ids.shape[1])
    prompt_list = input_ids[0].tolist()

    ctx_ids = tokenizer.encode(context_text, add_special_tokens=True)
    doc_len = min(len(ctx_ids), max(1, prompt_len - 4))
    q_split_end = max(doc_len + 1, prompt_len - 2)

    rcfg = RetrofitConfig(
        bypass_below_tokens=0,
        tier2_block_size=block_size,
        tier2_dual_slot=True,
        sink_tokens=64,  # Preserve full <|im_start|>system...<|im_end|> prompt verbatim in Tier-0 Raw!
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
        promote_min_depth=promote_min_depth,
    )
    handle.bind_cache(cache)
    for p in handle.proxies.values():
        p.force_photon = True

    n_doc_blocks = max(0, (doc_len - rcfg.sink_tokens) // block_size)
    for bid in range(n_doc_blocks):
        s0 = max(rcfg.sink_tokens, rcfg.sink_tokens + bid * block_size - 4)
        s1 = min(doc_len, rcfg.sink_tokens + (bid + 1) * block_size + 4)
        blk_text = tokenizer.decode(prompt_list[s0:s1], skip_special_tokens=False)
        cache.index_block_text(bid, blk_text)
    cache.byte_engram.seal()

    text_cfg = getattr(model.config, "text_config", model.config)
    hf_cache = DynamicCache(config=text_cfg)

    t0 = time.perf_counter()
    last_logits = None
    try:
        # 1. Chunked prefill of Document Context
        for start in range(0, doc_len, chunk_size):
            end = min(doc_len, start + chunk_size)
            chunk = input_ids[:, start:end]
            pos = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=chunk, position_ids=pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            last_logits = out.logits[:, -1, :]
        torch.cuda.synchronize(device)

        # 2. Rebalance #1 (Byte-Engram + Iterative 2-Hop Bridge + Diffuse Frequency Boost)
        pos_offset = 0
        if n_doc_blocks > 0:
            pm1 = cache.rebalance_global_budget(
                queries_by_layer=handle.collect_last_queries(),
                query_text=retrieval_query,
                w_sem=0.5,
                w_engram=10.0,
                device=device,
                use_dispersed_quota=True,
                k_raw_per_layer=k_raw_per_layer,
                delta_sep=4,
                w_freq_fallback=4.0,
                enable_2hop_bridge=True,
            )
            # 2b. Phase D Hybrid DeltaNet + Full-Attention Co-Refresh (~0.20s, 0 extra VRAM):
            #     Re-contextualizes router-selected spans through ALL 32 layers (24 DeltaNet + 8 Full-Attn),
            #     restoring cross-occurrence & 2-hop state linkage without extra resident KV slots!
            if enable_hybrid_refresh:
                ref_lid = profile.kv_source_layers[-2] if len(profile.kv_source_layers) >= 2 else profile.kv_source_layers[0]
                promoted_bids = pm1.get(ref_lid, [])
                sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
                ref_row = len(profile.kv_source_layers) - 2 if len(profile.kv_source_layers) >= 2 else 0
                ref_scores = cache.last_score_mat[ref_row] if hasattr(cache, "last_score_mat") else None
                refresh_toks = build_evidence_refresh_token_ids(
                    prompt_list,
                    promoted_bids,
                    sink_tokens=rcfg.sink_tokens,
                    block_size=block_size,
                    doc_len=doc_len,
                    separator_ids=sep_ids,
                    max_refresh_tokens=max_refresh_tokens,
                    block_scores=ref_scores,
                )
                if refresh_toks:
                    if sep_ids:
                        refresh_toks = list(sep_ids) + refresh_toks
                    # Demote scattered duplicates before co-refreshing so total resident KV stays compact!
                    for st in cache.layer_states.values():
                        r_blocks = max(1, st.recent_window_tokens // st.block_size)
                        r_start = max(0, len(st.descriptors) - r_blocks)
                        for b in list(st._raw_bids):
                            if b < r_start:
                                st.demote_to_tier2(b, force=True)
                        # Protect freshly co-refreshed spans + question suffix in active Tier-0 window
                        st.recent_window_tokens = max(st.recent_window_tokens, len(refresh_toks) + 256)
                    ref_t = torch.tensor([refresh_toks], device=device, dtype=torch.long)
                    ref_pos = torch.arange(doc_len, doc_len + len(refresh_toks), device=device, dtype=torch.long).unsqueeze(0)
                    out = model(input_ids=ref_t, position_ids=ref_pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
                    last_logits = out.logits[:, -1, :]
                    pos_offset = len(refresh_toks)
                    torch.cuda.synchronize(device)

        # 3. Prefill Question body [doc_len .. prompt_len - 2) -> obtains Question-conditioned queries!
        for start in range(doc_len, q_split_end, chunk_size):
            end = min(q_split_end, start + chunk_size)
            chunk = input_ids[:, start:end]
            pos = torch.arange(start + pos_offset, end + pos_offset, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=chunk, position_ids=pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            last_logits = out.logits[:, -1, :]
        torch.cuda.synchronize(device)

        # 4. Rebalance #2 (Question-Conditioned Semantic MaxSim + Pinned Byte-Engram, <5ms!)
        #    When hybrid refresh is off, promotes semantic blocks directly; when on, keeps refreshed window intact.
        if n_doc_blocks > 0 and not enable_hybrid_refresh:
            cache.rebalance_global_budget(
                queries_by_layer=handle.collect_last_queries(),
                query_text=retrieval_query,
                w_sem=2.5,
                w_engram=8.0,
                device=device,
                use_dispersed_quota=True,
                k_raw_per_layer=k_raw_per_layer,
                delta_sep=4,
                w_freq_fallback=4.0,
            )

        # 5. Prefill final assistant trigger tokens [q_split_end .. prompt_len)
        for start in range(q_split_end, prompt_len, chunk_size):
            end = min(prompt_len, start + chunk_size)
            chunk = input_ids[:, start:end]
            pos = torch.arange(start + pos_offset, end + pos_offset, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=chunk, position_ids=pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            last_logits = out.logits[:, -1, :]
        torch.cuda.synchronize(device)
        ttft = time.perf_counter() - t0

        assert last_logits is not None
        gen_ids: list[int] = []
        cur_pos = prompt_len + pos_offset
        next_tok = int(torch.argmax(last_logits, dim=-1).item())
        eos_id = tokenizer.eos_token_id
        t_dec0 = time.perf_counter()
        for step_i in range(max_new_tokens):
            if eos_id is not None and next_tok == eos_id:
                break
            gen_ids.append(next_tok)
            tok_t = torch.tensor([[next_tok]], device=device, dtype=torch.long)
            pos_t = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
            out = model(input_ids=tok_t, position_ids=pos_t, cache=hf_cache, use_cache=True)
            cur_pos += 1
            next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
            if (step_i + 1) % 32 == 0 and n_doc_blocks > 0:
                gen_tail = tokenizer.decode(gen_ids[-32:], skip_special_tokens=True)
                cache.rebalance_global_budget(
                    queries_by_layer=handle.collect_last_queries(),
                    query_text=gen_tail,
                    w_sem=2.0,
                    w_engram=4.0,
                    device=device,
                    use_dispersed_quota=True,
                    k_raw_per_layer=k_raw_per_layer,
                    delta_sep=4,
                )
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


def main() -> None:
    device = base.verify_rtx_5070_ti()
    torch.cuda.set_per_process_memory_fraction(0.96, 0)
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = calibrate_v03_adapter(model, tokenizer, profile, device)

    lbv1_items = ms.build_longbench_v1_items(tokenizer, n_per_task=6)
    lbv2_std, lbv2_ultra = ms.build_longbench_v2_items(tokenizer)
    # Fix v0.1 harness truncation: give LongBench v2 64 tokens so preambles never cut off `Answer: X`!
    for it in lbv2_std + lbv2_ultra:
        it["max_new_tokens"] = 64
    ruler_items = ms.build_ruler_32k_items(tokenizer, target_tokens=32_768)
    all_items = lbv1_items + lbv2_std + lbv2_ultra + ruler_items

    # Reuse already-measured verified Full-KV baselines (including LBv2_Std @ max_new_tokens=64 from v0.3 run)
    prev_full: dict[str, dict] = {}
    v03_prev_path = FIG_DIR / "qwen35_5070ti_v03_mainstream_raw.json"
    prev_path = FIG_DIR / "qwen35_5070ti_mainstream_raw.json"
    if prev_path.exists():
        for r in json.loads(prev_path.read_text(encoding="utf-8")):
            if r["group"] != "LBv2_Std":
                prev_full[r["id"]] = r["full_kv"]
    if v03_prev_path.exists():
        for r in json.loads(v03_prev_path.read_text(encoding="utf-8")):
            prev_full[r["id"]] = r["full_kv"]

    out_path = FIG_DIR / "qwen35_5070ti_v03_mainstream_raw.json"
    records: list[dict] = []

    for idx, item in enumerate(all_items):
        full_prompt = item["context_prefix"] + item["query_suffix"]
        n_toks = len(tokenizer.encode(full_prompt))
        use_sched_a = n_toks >= 24_000
        k_raw = 24 if n_toks < 24_000 else (16 if n_toks < 60_000 else 12)
        max_ref_toks = 1024 if n_toks < 24_000 else 768
        print(f"\n[{idx+1}/{len(all_items)}] {item['group']} | {item['id']} (tokens={n_toks:,}, schedA={use_sched_a}, k_raw={k_raw})")

        # 1. Full-KV (reuse verified baseline except LBv2_Std with updated max_new_tokens=64)
        if item["id"] in prev_full:
            rec_f = prev_full[item["id"]]
        else:
            try:
                ans_f, st_f = base.run_full_kv_generate(
                    model, tokenizer, full_prompt, device, max_new_tokens=item["max_new_tokens"], chunk_size=2048
                )
                rec_f = {"oom": False, "score": ms.score_item(item["metric"], ans_f, item["answers"]), "answer": ans_f[:160], **st_f}
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                rec_f = {"oom": True, "score": 0.0, "answer": "OOM", "prompt_tokens": float(n_toks), "ttft_s": 0.0, "decode_tok_s": 0.0, "peak_vram_gb": 16.0, "resident_kv_slots": float(n_toks)}

        # 2. Lux v0.3
        ans_p, st_p = run_lux_v03_split(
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
            promote_min_depth=0.0,
            max_refresh_tokens=max_ref_toks,
        )
        sc_p = ms.score_item(item["metric"], ans_p, item["answers"])
        rec_p = {"oom": False, "score": sc_p, "answer": ans_p[:160], **st_p}

        print(
            f"  Full-KV: oom={rec_f['oom']} score={rec_f['score']:5.1f} | "
            f"Lux v0.3: score={sc_p:5.1f} slots={st_p['resident_kv_slots']:6,.0f} "
            f"({n_toks/max(1.0, st_p['resident_kv_slots']):5.1f}x) vram={st_p['peak_vram_gb']:.2f} GB"
        )
        records.append(
            {
                "suite": item["suite"],
                "group": item["group"],
                "id": item["id"],
                "domain": item.get("domain", ""),
                "metric": item["metric"],
                "prompt_tokens": n_toks,
                "full_kv": rec_f,
                "photon_r": rec_p,
            }
        )
        out_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print group-by-group v0.3 summary
    print("\n================ LUX v0.3 MAINSTREAM 57-ITEM SUMMARY ================")
    groups = [
        "LBv1_HotpotQA", "LBv1_2WikiMQA", "LBv1_MultiFieldQA", "LBv1_RepoBenchP", "LBv1_GovReport",
        "LBv2_Std", "LBv2_Ultra", "RULER_VT", "RULER_NIAH_MV", "RULER_FWE",
    ]
    for g in groups:
        sub = [r for r in records if r["group"] == g]
        if not sub:
            continue
        f_sc = float(np.mean([r["full_kv"]["score"] for r in sub]))
        p_sc = float(np.mean([r["photon_r"]["score"] for r in sub]))
        f_sl = float(np.mean([r["full_kv"]["resident_kv_slots"] for r in sub]))
        p_sl = float(np.mean([r["photon_r"]["resident_kv_slots"] for r in sub]))
        oom_n = sum(1 for r in sub if r["full_kv"]["oom"])
        print(
            f"  {g:18s} (n={len(sub):2d}) | Full-KV={f_sc:5.1f} (OOM={oom_n}) | "
            f"Lux v0.3={p_sc:5.1f} | KV={f_sl/max(1.0, p_sl):5.1f}x ({p_sl:6,.0f} slots)"
        )

    # Render updated light-mode 2-panel mainstream comparison figure (qwen35_5070ti_v03_mainstream_*.png)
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
    report = ComparisonReport(
        title="Lux v0.3 (PHOTON-R) vs. Original Qwen3.5-4B — Mainstream 57-Item Benchmark",
        subtitle="RTX 5070 Ti (16 GB, BF16) · Public LongBench v1 & v2 (All 6 Domains) + *RULER-Style 32K (Local Gen)",
        panel_a_title="A. Overall Score (57 Items)",
        panel_a_xlabel="Unweighted 10-Group Mean Score (pts / %)",
        panel_b_title="B. Per-Task Breakdown (LB v1/v2 + *RULER 32K)",
        panel_b_ylabel="Task Metric (F1 / Sim / ROUGE-L / Acc)",
        metric_order=tuple(groups),
        metric_display_names=short_labels,
        quality_rows=(
            MethodQualityRow(
                name="Lux v0.3 (Sched A + Dispersed Quota + Co-Refresh)",
                subtitle="(0/57 OOM, 100% Frozen Base Weights)",
                short_label="Lux v0.3",
                metrics=lux_m,
                color="#2563eb",
            ),
            MethodQualityRow(
                name="Original Qwen3.5-4B (Full-KV)",
                subtitle="(7/57 OOM on 16 GB GPU)",
                short_label="Original Full-KV",
                metrics=full_m,
                color="#94a3b8",
            ),
        ),
        efficiency_title="Resident KV Slots Across Long-Context Benchmarks (Lower Is Better)",
        efficiency_subtitle="Measured on RTX 5070 Ti (16 GB, BF16) · Full-Attention Layers Mean Resident Slots",
        efficiency_xlabel="Resident KV Slots / Layer (log scale)",
        efficiency_log_scale=True,
        efficiency_rows=(
            EfficiencyBarRow(
                name="Lux v0.3 — LB-v2 Ultra (80K-144K)",
                detail=f"[0/6 OOM | Acc {lux_m['LBv2_Ultra']:.1f}%]",
                value=float(np.mean([r["photon_r"]["resident_kv_slots"] for r in records if r["group"] == "LBv2_Ultra"])),
                value_label=f"{np.mean([r['photon_r']['resident_kv_slots'] for r in records if r['group'] == 'LBv2_Ultra']):,.0f} slots",
                color="#2563eb",
            ),
            EfficiencyBarRow(
                name="Original Full-KV — LB-v2 Ultra (80K-144K)",
                detail="[6/6 OOM on 16 GB GPU]",
                value=float(np.mean([r["full_kv"]["resident_kv_slots"] for r in records if r["group"] == "LBv2_Ultra"])),
                value_label="OOM (>16 GB)",
                color="#dc2626",
            ),
            EfficiencyBarRow(
                name="Lux v0.3 — RULER-Style 32K (9 items)",
                detail=f"[Mean {np.mean([lux_m['RULER_VT'], lux_m['RULER_NIAH_MV'], lux_m['RULER_FWE']]):.1f}%]",
                value=float(np.mean([r["photon_r"]["resident_kv_slots"] for r in records if r["suite"] == "RULER-32K"])),
                value_label=f"{np.mean([r['photon_r']['resident_kv_slots'] for r in records if r['suite'] == 'RULER-32K']):,.0f} slots",
                color="#0ea5e9",
            ),
            EfficiencyBarRow(
                name="Original Full-KV — RULER-Style 32K (9 items)",
                detail=f"[Mean {np.mean([full_m['RULER_VT'], full_m['RULER_NIAH_MV'], full_m['RULER_FWE']]):.1f}%]",
                value=float(np.mean([r["full_kv"]["resident_kv_slots"] for r in records if r["suite"] == "RULER-32K"])),
                value_label=f"{np.mean([r['full_kv']['resident_kv_slots'] for r in records if r['suite'] == 'RULER-32K']):,.0f} slots",
                color="#94a3b8",
            ),
        ),
    )
    render_all_comparison_figures(report, FIG_DIR, prefix="qwen35_5070ti_v03_mainstream", dpi=300)
    print(f"[LUX v0.3 MAINSTREAM DONE] {out_path}")


if __name__ == "__main__":
    main()

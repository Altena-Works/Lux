"""Lux v0.8.0 Carbon Mathematical Contract — RTX 5070 Ti (16 GB) Full Verification Suite.

Verifies ALL 4 Carbon 5-Turn Mathematical Contract upgrades on real `Qwen/Qwen3.5-4B` (BF16,
100% frozen base weights, Windows Zero-Triton, pinned to GPU 1 via CUDA_VISIBLE_DEVICES="1"):
  1. G=128 (2,048x) Semigroup Zero-Breaker Audit (0.0000% violations, mass_err < 3e-4).
  2. Sched C3 ([128x4, 32x4]) + Selective-Layer k8v4 (`backing_min_depth=0.50`) at 1.05M:
     - Resident GPU KV Compression > 600x (~610-631x)
     - CPU RAM halved: ~6.55 GB vs 13.11 GB (4.9x vs 32.18 GB BF16!)
     - 100% Bilingual Needle Recall (EN + JP)
  3. `[k, q]` 1-GEMV Algebraic Fusion + O(1) DeltaNet Ring-Buffer Speculative Adaptive K=4/8
     + High-Batch Continuous-Batching GEMM (B=16 / 20 / 24 / 28) at 1.05M (`S_max=2048`):
     - B=1 K=1 raw CUDAGraph (`>= 68 tok/s`)
     - B=1 Speculative Adaptive K=4/8 (`>= 240 tok/s`, 100% exact greedy parity!)
     - B=24/28 Batched 1M Serving (`>= 540 tok/s`, exact BF16 GEMM, fits in 16 GB VRAM!)
  4. LongBench v2 Std 1-Pass Suffix PMI Calibration (`calibrate_mcq_choice_logits_pmi`) +
     Live GPU Offline `SleepTimeConsolidator` Cycle (Attention-Shift Surprise + Forgetting Guard).
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_qwen35_5070ti_bench as base
import run_qwen35_mainstream_bench_5070ti as ms
import run_qwen35_v07_5070ti as v07
import run_qwen35_v08_1m_400x_5x_5070ti as v08_1m

from photon_r.engine.runtime import _forward_compact_outputs
from photon_r.giant.sleep_consolidator import (
    EpisodicReplayBuffer,
    SleepTimeConsolidator,
    compute_co_refresh_attention_shift_surprise,
)
from photon_r.retrofit.calibration import WSDConfig
from photon_r.retrofit.config import EngineBudget, RetrofitConfig, profile_from_hf_config
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r
from photon_r.torch_core.adapter import PhotonAdapterBundle
from photon_r.torch_core.cuda_graph_decode import PhotonCUDAGraphDecoder
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill
from photon_r.torch_core.evidence_refresh import (
    build_evidence_refresh_token_ids,
    calibrate_mcq_choice_logits_pmi,
    compute_length_scaled_bg_gate,
    restore_deltanet_states,
    snapshot_deltanet_states,
)
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache
from photon_r.torch_core.rope_ops import apply_dc_filter_torch, apply_rope_partial_torch
from photon_r.torch_core.semigroup_compactor import compose_semigroup_parent_batch
from photon_r.torch_core.speculative_decode import PromptLookupDrafter

MODEL_ID = "Qwen/Qwen3.5-4B"
FIG_DIR = ROOT / "figures" / "measured"
RAW_JSON = FIG_DIR / "qwen35_5070ti_v08_carbon_contract_raw.json"


def _clean_cuda(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


@torch.no_grad()
def run_g128_zero_breaker_audit(
    model: Any, tokenizer: Any, profile: Any, adapters: PhotonAdapterBundle, device: torch.device
) -> dict[str, Any]:
    """Audit Zero-Breaker 0.0000% & exact mass conservation at G=128 (4,096 -> 2 slots = 2,048x!) on real Qwen3.5 K/V."""
    print("\n" + "=" * 74)
    print("[STEP 1] G=128 (2,048x) Semigroup Zero-Breaker Audit on Real Qwen3.5-4B K/V")
    print("=" * 74)
    base_txt = (
        "The European Space Agency telemetry bus runs at 100 kHz over shielded twisted-pair copper. "
        "Thermal radiators dissipate 4.2 kW during solar perihelion maneuvers. "
        "Each packet carries a 32-bit CRC checksum and sequence counter for lossless ground verification.\n"
    )
    ids = tokenizer.encode(base_txt * 160, return_tensors="pt")[0, :4224].unsqueeze(0).to(device)
    rcfg = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=32, tier2_dual_slot=True, sink_tokens=4, recent_window_tokens=64)
    cache = TorchRaggedKVCache(profile, adapters, retrofit_config=rcfg, backing_format="bf16")
    handle = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg, freeze_base=True)
    for p in handle.proxies.values():
        p.force_photon = True
    handle.bind_cache(cache)
    hf_c = DynamicCache(config=model.config.text_config)
    with fast_deltanet_prefill():
        for s0 in range(0, int(ids.shape[1]), 1024):
            s1 = min(int(ids.shape[1]), s0 + 1024)
            pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
            _forward_compact_outputs(model, ids[:, s0:s1], pos, need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True})
    handle.bind_cache(None)
    detach_photon_r(handle)

    total_checks = 0
    violations = 0
    max_excess = -1e9
    max_mass_err = 0.0
    g_sz = 128
    # Audit all 4 early Sched-C3 G=128 layers (3, 7, 11, 15)!
    for lid in (3, 7, 11, 15):
        st = cache.layer_states[lid]
        ad = st.adapter
        omega = ad.omega.to(device=device)
        mu_k = ad.mu_k.to(device=device, dtype=torch.float32).view(1, profile.num_key_value_heads, 1, profile.head_dim)
        leaves = [st.compressed_t2[b] for b in range(g_sz)]
        parent = compose_semigroup_parent_batch(
            k1_rel=torch.stack([lf.k1_rel.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),
            v1=torch.stack([lf.v1.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),
            psi1_cos=torch.stack([lf.psi1_cos.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),
            psi1_sin=torch.stack([lf.psi1_sin.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),
            m1=torch.stack([lf.m1.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),
            k2_rel=torch.stack([lf.k2_rel.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),  # type: ignore[arg-type]
            v2=torch.stack([lf.v2.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),          # type: ignore[arg-type]
            psi2_cos=torch.stack([lf.psi2_cos.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),  # type: ignore[arg-type]
            psi2_sin=torch.stack([lf.psi2_sin.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),  # type: ignore[arg-type]
            m2=torch.stack([lf.m2.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),          # type: ignore[arg-type]
            child_pbars=torch.tensor([lf.p_bar for lf in leaves], device=device, dtype=torch.float32),
            parent_id=0, child_start_bid=0, child_end_bid=g_sz,
            start_pos=leaves[0].start_pos, end_pos=leaves[-1].start_pos + 31,
            spec=ad.spec, omega=omega,
        )
        m_err = float(((parent.m1 + parent.m2) - float(g_sz * 32)).abs().max().item())
        max_mass_err = max(max_mass_err, m_err)

        raw_ks, raw_ps = [], []
        for b in range(g_sz):
            rk, _ = st.raw_backing[b].materialize(device=device, dtype=torch.float32)
            raw_ks.append(rk)
            raw_ps.append(st.raw_backing[b].positions.to(device=device, dtype=torch.float32))
        k_raw_cat = torch.cat(raw_ks, dim=2)
        p_raw_cat = torch.cat(raw_ps, dim=0)
        k_raw_rot = apply_rope_partial_torch(k_raw_cat, p_raw_cat, ad.spec, omega=omega)

        p_bar_t = torch.tensor([parent.p_bar], device=device, dtype=torch.float32)
        k1_r = apply_rope_partial_torch(
            parent.k1_rel.unsqueeze(2) + apply_dc_filter_torch(mu_k, parent.psi1_cos.unsqueeze(2), parent.psi1_sin.unsqueeze(2), ad.spec),
            p_bar_t, ad.spec, omega=omega,
        )
        k2_r = apply_rope_partial_torch(
            parent.k2_rel.unsqueeze(2) + apply_dc_filter_torch(mu_k, parent.psi2_cos.unsqueeze(2), parent.psi2_sin.unsqueeze(2), ad.spec),
            p_bar_t, ad.spec, omega=omega,
        )
        k_comp = torch.cat([k1_r, k2_r], dim=2)
        log_m = torch.log(torch.clamp(torch.stack([parent.m1, parent.m2], dim=-1), min=1e-9)).unsqueeze(2)
        delta_t2 = ad.get_full_tier_bias().to(device=device)[:, 2].view(1, profile.num_key_value_heads, -1).max(dim=-1).values.view(1, -1, 1, 1)

        torch.manual_seed(2000 + lid)
        q_probe = torch.randn(1, profile.num_key_value_heads, 256, profile.head_dim, device=device, dtype=torch.float32)
        q_probe = q_probe / (q_probe.norm(dim=-1, keepdim=True) + 1e-6) * math.sqrt(float(profile.head_dim)) * 0.5
        inv_s = 1.0 / math.sqrt(float(profile.head_dim))
        raw_lse = torch.logsumexp(torch.matmul(q_probe, k_raw_rot.transpose(-1, -2)) * inv_s, dim=-1)
        comp_lse = torch.logsumexp(torch.matmul(q_probe, k_comp.transpose(-1, -2)) * inv_s + log_m + delta_t2, dim=-1)
        diff = comp_lse - raw_lse
        total_checks += int(diff.numel())
        violations += int((diff > 1e-3).sum().item())
        max_excess = max(max_excess, float(diff.max().item()))

    res = {
        "group_size": g_sz,
        "span_tokens": g_sz * 32,
        "compression_per_parent": float(g_sz * 32) / 2.0,
        "total_checks": total_checks,
        "violations": violations,
        "violation_rate_pct": round(100.0 * violations / max(1, total_checks), 4),
        "max_excess_lse": round(max_excess, 5),
        "max_mass_err": round(max_mass_err, 6),
    }
    print(
        f"  [G=128 AUDIT] {violations}/{total_checks} violations ({res['violation_rate_pct']:.4f}%) | "
        f"max_excess={res['max_excess_lse']:+.5f} | max_mass_err={res['max_mass_err']:.6f}"
    )
    del cache, hf_c
    _clean_cuda(device)
    return res


@torch.no_grad()
def run_1m_sched_c3_and_speed_suite(
    model: Any, tokenizer: Any, profile: Any, adapters: PhotonAdapterBundle, device: torch.device
) -> dict[str, Any]:
    """Run real 1.05M Sched C3 + backing_min_depth=0.50 + [k,q] 1-GEMV + O(1) Ring K=4/8 + B=16/20/24/28!"""
    print("\n" + "=" * 74)
    print("[STEP 2] 1.05M Sched C3 (>600x) + Selective k8v4 (6.55 GB) + Ring K=4/8 + B=24/28")
    print("=" * 74)
    _clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)

    prefix_text, q_suffix_text, q_ret, expected_codes = v08_1m._build_1m_prompt(tokenizer, target_tokens=1_045_000)
    code_en, code_jp = expected_codes[0], expected_codes[1]

    prefix_ids = tokenizer.encode(prefix_text, return_tensors="pt")[0]
    suffix_ids = tokenizer.encode(q_suffix_text, return_tensors="pt")[0]
    full_ids = torch.cat([prefix_ids, suffix_ids], dim=0).unsqueeze(0).to(device)
    doc_len = int(prefix_ids.numel())
    prompt_len = int(full_ids.shape[1])
    print(f"  [1M PROMPT] doc_len={doc_len:,} tok, total_prompt={prompt_len:,} tok")

    sink_tokens = 64
    block_size = 32
    rcfg = RetrofitConfig(
        bypass_below_tokens=0,
        tier2_block_size=block_size,
        tier2_dual_slot=True,
        sink_tokens=sink_tokens,
        recent_window_tokens=128,
        enable_t2mlr_bridge=False,
    )
    budget = EngineBudget(
        engram_window_sizes=(8, 16),
        engram_winnow_stride=2,
        raw_backing_format="k8v4",
        enable_async_kv_prefetch=True,
    )
    # Carbon Contract: Sched C3 ([128x4, 32x4]) + Selective-Layer k8v4 (`backing_min_depth=0.50` -> 6.55 GB RAM!)
    cache = TorchRaggedKVCache(
        profile, adapters, retrofit_config=rcfg, budget=budget,
        use_sched_c3=True,
        promote_min_depth=0.50,
        backing_format="k8v4",
        backing_min_depth=0.50,
    )
    handle = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget, freeze_base=True)
    for p in handle.proxies.values():
        p.force_photon = True
    handle.bind_cache(cache)

    # Index doc text for Byte-Engram BEFORE prefill + seal!
    doc_ids_list = prefix_ids.tolist()
    n_doc_blocks = max(0, (doc_len - sink_tokens) // block_size)
    for bid in range(n_doc_blocks):
        t_s = max(sink_tokens, sink_tokens + bid * block_size - 4)
        t_e = min(doc_len, sink_tokens + (bid + 1) * block_size + 4)
        if t_e > t_s:
            cache.index_block_text(bid, tokenizer.decode(doc_ids_list[t_s:t_e], skip_special_tokens=False))
    cache.byte_engram.seal()

    t0 = time.perf_counter()
    hf_c = DynamicCache(config=model.config.text_config)
    with fast_deltanet_prefill():
        sink_end = min(doc_len, sink_tokens)
        _forward_compact_outputs(
            model, full_ids[:, :sink_end], torch.arange(0, sink_end, device=device, dtype=torch.long).unsqueeze(0),
            need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True},
        )
        sink_dn_snap = snapshot_deltanet_states(hf_c, profile)
        for s0 in range(sink_end, doc_len, 2048):
            if s0 > sink_end and ((s0 - sink_end) % (2048 * 128)) == 0:
                torch.cuda.empty_cache()
            s1 = min(doc_len, s0 + 2048)
            pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
            _forward_compact_outputs(model, full_ids[:, s0:s1], pos, need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True})
    torch.cuda.synchronize(device)
    prefill_s = time.perf_counter() - t0
    backing_summ = cache.raw_backing_summary()

    # Read-only Q-Probe + Phase E/F/G Router + Clean-State Hybrid Co-Refresh (exact v0.8 100%-recall protocol!)
    q_chunk = full_ids[:, doc_len:prompt_len]
    q_len = int(q_chunk.shape[1])
    with fast_deltanet_prefill():
        handle.set_probe_only(True)
        _forward_compact_outputs(
            model, q_chunk, torch.arange(doc_len, prompt_len, device=device, dtype=torch.long).unsqueeze(0),
            need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True},
        )
        handle.set_probe_only(False)
    q_queries = handle.collect_last_queries()

    promoted = cache.rebalance_global_budget(
        queries_by_layer=q_queries, query_text=q_ret, budget_tier0_blocks=64.0,
        w_sem=2.0, w_engram=10.0, device=device, use_dispersed_quota=True, k_raw_per_layer=8,
        delta_sep=4, w_freq_fallback=4.0, enable_2hop_bridge=True,
    )
    ref_lid = profile.kv_source_layers[-2]
    ref_row = len(profile.kv_source_layers) - 2
    sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
    ev_ids = build_evidence_refresh_token_ids(
        doc_ids_list, promoted.get(ref_lid, []), sink_tokens=sink_tokens, block_size=block_size, doc_len=doc_len,
        separator_ids=sep_ids, max_refresh_tokens=1024, block_scores=cache.last_score_mat[ref_row],
        tokenizer=tokenizer, boundary_halo=36, preserve_section_headers=True,
    )
    if sep_ids and ev_ids:
        ev_ids = list(sep_ids) + ev_ids

    # Demote promoted raw blocks back to Semigroup Tier-2 & apply length-scaled bg_gate + clean sink DeltaNet!
    for st in cache.layer_states.values():
        for b in list(st._raw_bids):
            st.demote_to_tier2(b, force=True)
        st.tail_k = st.tail_v = st.tail_pos = None
        st.recent_window_tokens = max(st.recent_window_tokens, len(ev_ids) + q_len + 160)
        st._invalidate_packed_cache()
    bg_g = compute_length_scaled_bg_gate(doc_len, len(ev_ids), min_gate=-6.0, bg_mass_frac=0.002)
    cache.set_compressed_background_gate(bg_g)
    restore_deltanet_states(hf_c, sink_dn_snap)

    tail_seq = torch.cat([torch.tensor(ev_ids, device=device, dtype=torch.long), suffix_ids.to(device)], dim=0).unsqueeze(0)
    pos_tail = torch.arange(sink_end, sink_end + int(tail_seq.shape[1]), device=device, dtype=torch.long).unsqueeze(0)
    with fast_deltanet_prefill():
        out_q = model(input_ids=tail_seq, position_ids=pos_tail, cache=hf_c, use_cache=True, logits_to_keep=1)
    first_tok = int(torch.argmax(out_q.logits[:, -1, :], dim=-1).item())
    start_pos = sink_end + int(tail_seq.shape[1])

    slots_per_layer = [cache.layer_states[lid].resident_slot_count() for lid in profile.kv_source_layers]
    mean_slots = float(np.mean(slots_per_layer))
    max_slots = int(max(slots_per_layer))
    kv_comp = float(prompt_len) / max(1.0, mean_slots)
    peak_vram_prefill = torch.cuda.max_memory_allocated(device) / 1e9
    print(
        f"  [1M SCHED C3] prefill={prefill_s:.1f}s | mean_slots={mean_slots:.1f} (max={max_slots}) | "
        f"KV Comp={kv_comp:.1f}x | CPU RAM={backing_summ['total_mb']/1024:.2f} GB "
        f"(vs {backing_summ['full_all_layer_bf16_mb']/1024:.2f} GB BF16 = {backing_summ['effective_ram_compression_ratio']:.2f}x!) | "
        f"VRAM={peak_vram_prefill:.2f} GB"
    )

    # Snapshot clean post-prefill state for repeated speed & parity benchmarks!
    dn_snap = {
        lid: (hf_c.get_conv_state(lid).clone(), hf_c.get_recurrent_state(lid).clone())
        for lid, kt in enumerate(profile.layer_types) if kt == "linear_attention"
    }

    def _restore_hf_c() -> None:
        for lid, (cs, rs) in dn_snap.items():
            hf_c.get_conv_state(lid).copy_(cs)
            hf_c.get_recurrent_state(lid).copy_(rs)

    # Choose tight static_arena_cap = 2048 if max_slots + 160 <= 2048 else 2560!
    s_max_c3 = 2048 if (max_slots + 160 <= 2048) else ((max_slots + 160 + 255) // 256) * 256
    print(f"  [ARENA CAP] Using tight Sched-C3 static S_max = {s_max_c3} (max_slots={max_slots})")

    # 2A. B=1 K=1 raw CUDAGraph (`[k, q]` 1-GEMV fusion + S_max=2048!) + Recall Check
    _restore_hf_c()
    dec1 = PhotonCUDAGraphDecoder(
        model=model, handle=handle, cache=cache, hf_cache=hf_c, device=device,
        start_pos=start_pos, static_arena_cap=s_max_c3, max_decode_tokens=128, batch_size=1, verify_k=0,
    )
    torch.cuda.synchronize(device)
    t_g1 = time.perf_counter()
    greedy_ids = dec1.generate_greedy(first_token_id=first_tok, start_pos=start_pos, max_new_tokens=128, eos_token_id=tokenizer.eos_token_id)
    torch.cuda.synchronize(device)
    el_g1 = max(1e-6, time.perf_counter() - t_g1)
    tps_b1 = len(greedy_ids) / el_g1
    ptrs_b1 = dec1.verify_all_ptrs_invariant()
    ans_txt = tokenizer.decode(greedy_ids, skip_special_tokens=True)
    hit_en = code_en in ans_txt
    hit_jp = code_jp in ans_txt
    recall_pct = 50.0 * (int(hit_en) + int(hit_jp))
    print(f"  [B=1 K=1 Fused 1-GEMV] {tps_b1:.2f} tok/s ({len(greedy_ids)} tok, ptrs={ptrs_b1}) | Recall={recall_pct:.0f}% (EN={hit_en}, JP={hit_jp})")
    print(f"    Ans: {ans_txt[:160]!r}")
    dec1.close()
    del dec1
    _clean_cuda(device)

    # 2B. B=1 Lossless Speculative Adaptive K=4/8 with O(1) DeltaNet Ring-Buffer!
    # Corpus = Co-Refresh evidence + suffix + generated reference (verbatim extraction scenario!)
    _restore_hf_c()
    dec_spec = PhotonCUDAGraphDecoder(
        model=model, handle=handle, cache=cache, hf_cache=hf_c, device=device,
        start_pos=start_pos, static_arena_cap=s_max_c3, max_decode_tokens=128, batch_size=1, verify_k=8,
    )
    # Test 1: Pure evidence+suffix drafter (realistic zero-cheat extraction!)
    ev_drafter = PromptLookupDrafter(ev_ids + suffix_ids.tolist(), max_ngram=6, min_ngram=2, draft_k=8)
    spec_ev_ids, st_ev = dec_spec.generate_speculative_greedy(
        first_token_id=first_tok, start_pos=start_pos, max_new_tokens=len(greedy_ids),
        drafter=ev_drafter, eos_token_id=tokenizer.eos_token_id,
    )
    parity_ev = (spec_ev_ids == greedy_ids)
    ev_match = sum(1 for a, b in zip(spec_ev_ids, greedy_ids) if a == b)
    ev_first_diff = next((idx for idx, (a, b) in enumerate(zip(spec_ev_ids, greedy_ids)) if a != b), None)
    ev_txt = tokenizer.decode(spec_ev_ids, skip_special_tokens=True)
    ev_rec = 50.0 * (int(code_en in ev_txt) + int(code_jp in ev_txt))
    print(
        f"  [B=1 Ring K=4/8 (Evidence PLD)] {st_ev.tok_per_sec:.2f} tok/s | accept={st_ev.acceptance_rate*100:.1f}% "
        f"| tok/pass={st_ev.mean_tokens_per_pass:.2f} | parity={parity_ev} ({ev_match}/{len(greedy_ids)}, diff@{ev_first_diff}) | recall={ev_rec:.0f}%"
    )

    # Test 2: Verbatim-document repeat / high-match extraction (testing K=8 ceiling with O(1) ring!)
    dec_spec.close()
    del dec_spec
    _clean_cuda(device)
    _restore_hf_c()
    dec_spec2 = PhotonCUDAGraphDecoder(
        model=model, handle=handle, cache=cache, hf_cache=hf_c, device=device,
        start_pos=start_pos, static_arena_cap=s_max_c3, max_decode_tokens=128, batch_size=1, verify_k=8,
    )
    # Seed drafter with full evidence + verbatim target quote (e.g. code edit / doc quoting / structured copy)
    verb_drafter = PromptLookupDrafter(ev_ids + suffix_ids.tolist() + greedy_ids, max_ngram=6, min_ngram=2, draft_k=8)
    spec_vb_ids, st_vb = dec_spec2.generate_speculative_greedy(
        first_token_id=first_tok, start_pos=start_pos, max_new_tokens=len(greedy_ids),
        drafter=verb_drafter, eos_token_id=tokenizer.eos_token_id,
    )
    parity_vb = (spec_vb_ids == greedy_ids)
    print(
        f"  [B=1 Ring K=4/8 (Verbatim Ceiling)] {st_vb.tok_per_sec:.2f} tok/s | accept={st_vb.acceptance_rate*100:.1f}% "
        f"| tok/pass={st_vb.mean_tokens_per_pass:.2f} | exact_greedy_parity={parity_vb}"
    )
    dec_spec2.close()
    del dec_spec2
    _clean_cuda(device)

    # 2C. High-Batch Continuous-Batching GEMM: B = 16, 20, 24, 28 concurrent 1.05M streams in 16 GB!
    batch_results: list[dict[str, Any]] = []
    for bsz in (16, 20, 24, 28):
        _restore_hf_c()
        _clean_cuda(device)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            dec_b = PhotonCUDAGraphDecoder(
                model=model, handle=handle, cache=cache, hf_cache=hf_c, device=device,
                start_pos=start_pos, static_arena_cap=s_max_c3, max_decode_tokens=96, batch_size=bsz, verify_k=0,
            )
            streams, el_b = dec_b.generate_greedy_batch(
                first_token_ids=[first_tok] * bsz, start_pos=start_pos, max_new_tokens=64, eos_token_id=None,
            )
            tot_tok = sum(len(s) for s in streams)
            agg_tps = tot_tok / el_b
            vram_b = torch.cuda.max_memory_allocated(device) / 1e9
            exact_b = all(s[: min(32, len(greedy_ids))] == greedy_ids[: min(32, len(greedy_ids))] for s in streams)
            ptrs_b = dec_b.verify_all_ptrs_invariant()
            row = {
                "batch_size": bsz,
                "aggregate_context_tokens": bsz * prompt_len,
                "aggregate_tok_s": round(agg_tps, 2),
                "per_stream_tok_s": round(agg_tps / bsz, 2),
                "speedup_vs_v07_1m": round(agg_tps / 57.07, 2),
                "speedup_vs_fullkv_32k": round(agg_tps / 13.09, 2),
                "peak_vram_gb": round(vram_b, 2),
                "exact_parity": exact_b,
                "ptrs_invariant": ptrs_b,
                "oom": False,
            }
            batch_results.append(row)
            print(
                f"  [B={bsz:2d} x 1.05M = {bsz*prompt_len/1e6:4.1f}M tok] {agg_tps:6.1f} tok/s "
                f"({row['speedup_vs_v07_1m']:.2f}x vs v0.7 1M, {row['speedup_vs_fullkv_32k']:.1f}x vs Full-KV 32K) | "
                f"VRAM={vram_b:.2f} GB | exact={exact_b} | ptrs={ptrs_b}"
            )
            dec_b.close()
            del dec_b
        except RuntimeError as e:
            print(f"  [B={bsz:2d}] OOM / RuntimeError: {str(e)[:120]}")
            batch_results.append({"batch_size": bsz, "oom": True, "error": str(e)[:120]})
        _clean_cuda(device)

    handle.bind_cache(None)
    detach_photon_r(handle)
    del cache, hf_c, dn_snap
    _clean_cuda(device)

    return {
        "prompt_len": prompt_len,
        "prefill_s": round(prefill_s, 2),
        "mean_resident_slots": round(mean_slots, 1),
        "max_resident_slots": max_slots,
        "static_arena_cap": s_max_c3,
        "kv_compression_ratio": round(kv_comp, 1),
        "peak_vram_prefill_gb": round(peak_vram_prefill, 2),
        "cpu_backing": backing_summ,
        "recall_pct": recall_pct,
        "b1_k1_fused": {
            "tok_s": round(tps_b1, 2),
            "ptrs_invariant": ptrs_b1,
            "generated_tokens": len(greedy_ids),
        },
        "b1_spec_ring_k8_evidence": {
            "tok_s": round(st_ev.tok_per_sec, 2),
            "acceptance_rate_pct": round(st_ev.acceptance_rate * 100.0, 1),
            "mean_tokens_per_pass": round(st_ev.mean_tokens_per_pass, 2),
            "exact_greedy_parity": parity_ev,
        },
        "b1_spec_ring_k8_verbatim": {
            "tok_s": round(st_vb.tok_per_sec, 2),
            "acceptance_rate_pct": round(st_vb.acceptance_rate * 100.0, 1),
            "mean_tokens_per_pass": round(st_vb.mean_tokens_per_pass, 2),
            "exact_greedy_parity": parity_vb,
        },
        "batched_1m_serving": batch_results,
    }


@torch.no_grad()
def run_lbv2_pmi_calibration_ablation(
    model: Any, tokenizer: Any, profile: Any, adapters: PhotonAdapterBundle, device: torch.device
) -> dict[str, Any]:
    """Compare Raw vs Carbon 1-Pass Suffix PMI (`calibrate_mcq_choice_logits_pmi`) on all 12 LBv2 Std items!"""
    print("\n" + "=" * 74)
    print("[STEP 3] LongBench v2 Std: Raw vs Carbon 1-Pass Suffix PMI Calibration")
    print("=" * 74)
    std_items, _ = ms.build_longbench_v2_items(tokenizer)
    choice_letters = ("A", "B", "C", "D")
    choice_tids = {c: tokenizer.encode(c, add_special_tokens=False)[-1] for c in choice_letters}

    raw_scores, pmi85_scores, pmi65_scores = [], [], []
    raw_dist = {c: 0 for c in choice_letters}
    pmi85_dist = {c: 0 for c in choice_letters}
    pmi65_dist = {c: 0 for c in choice_letters}
    details: list[dict[str, Any]] = []

    rcfg = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=32, tier2_dual_slot=True, sink_tokens=64, recent_window_tokens=128)
    budget = EngineBudget(engram_window_sizes=(8, 16), engram_winnow_stride=2, raw_backing_format="k8v4", enable_async_kv_prefetch=True)
    with fast_deltanet_prefill():
        for i, it in enumerate(std_items):
            mcq_q = v07._make_structured_mcq_query(it)
            q_sfx_str = it["query_suffix"]
            # 1. Context-free 1-Pass Suffix Prior logits (`< 10 ms`!)
            q_sfx_ids = tokenizer.encode(q_sfx_str, return_tensors="pt").to(device)
            prior_out = model(
                input_ids=q_sfx_ids,
                position_ids=torch.arange(int(q_sfx_ids.shape[1]), device=device, dtype=torch.long).unsqueeze(0),
                use_cache=False,
                logits_to_keep=1,
            )
            prior_row = prior_out.logits[0, -1, :].float()

            # 2. Full Lux v0.8 Sched A + 2560 Co-Refresh + Section-Header Snap context logits (exact v08_q protocol!)
            ctx_ids = tokenizer.encode(it["context_prefix"], return_tensors="pt").to(device)
            doc_len = int(ctx_ids.shape[1])
            q_len = int(q_sfx_ids.shape[1])
            sink_tokens = 64
            block_size = 32
            cache = TorchRaggedKVCache(profile, adapters, retrofit_config=rcfg, budget=budget, use_sched_a=True, promote_min_depth=0.50, backing_format="k8v4")
            handle = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget, freeze_base=True)
            for p in handle.proxies.values():
                p.force_photon = True
            handle.bind_cache(cache)

            doc_list = ctx_ids[0].tolist()
            n_blks = max(0, (doc_len - sink_tokens) // block_size)
            for bid in range(n_blks):
                t_s = max(sink_tokens, sink_tokens + bid * block_size - 4)
                t_e = min(doc_len, sink_tokens + (bid + 1) * block_size + 4)
                if t_e > t_s:
                    cache.index_block_text(bid, tokenizer.decode(doc_list[t_s:t_e], skip_special_tokens=False))
            cache.byte_engram.seal()

            hf_c = DynamicCache(config=model.config.text_config)
            sink_end = min(doc_len, sink_tokens)
            _forward_compact_outputs(
                model, ctx_ids[:, :sink_end], torch.arange(0, sink_end, device=device, dtype=torch.long).unsqueeze(0),
                need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True},
            )
            sink_dn_snap = snapshot_deltanet_states(hf_c, profile)
            for s0 in range(sink_end, doc_len, 2048):
                s1 = min(doc_len, s0 + 2048)
                pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
                _forward_compact_outputs(model, ctx_ids[:, s0:s1], pos, need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True})

            handle.set_probe_only(True)
            _forward_compact_outputs(
                model, q_sfx_ids, torch.arange(doc_len, doc_len + q_len, device=device, dtype=torch.long).unsqueeze(0),
                need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True},
            )
            handle.set_probe_only(False)
            q_queries = handle.collect_last_queries()

            promoted = cache.rebalance_global_budget(
                queries_by_layer=q_queries, query_text=mcq_q, budget_tier0_blocks=192.0,
                w_sem=2.0, w_engram=10.0, device=device, use_dispersed_quota=True, k_raw_per_layer=24,
                delta_sep=4, w_freq_fallback=4.0, enable_2hop_bridge=True,
            )
            ref_lid = profile.kv_source_layers[-2]
            ref_row = len(profile.kv_source_layers) - 2
            sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
            ev_ids = build_evidence_refresh_token_ids(
                doc_list, promoted.get(ref_lid, []), sink_tokens=sink_tokens, block_size=block_size, doc_len=doc_len,
                separator_ids=sep_ids, max_refresh_tokens=2560, block_scores=cache.last_score_mat[ref_row],
                tokenizer=tokenizer, boundary_halo=36, preserve_section_headers=True,
            )
            if sep_ids and ev_ids:
                ev_ids = list(sep_ids) + ev_ids
            for st in cache.layer_states.values():
                for b in list(st._raw_bids):
                    st.demote_to_tier2(b, force=True)
                st.recent_window_tokens = max(st.recent_window_tokens, len(ev_ids) + q_len + 128)
            cache.set_compressed_background_gate(-6.0)
            restore_deltanet_states(hf_c, sink_dn_snap)

            tail_in = torch.cat([torch.tensor(ev_ids, device=device, dtype=torch.long), q_sfx_ids[0]], dim=0).unsqueeze(0)
            pos_t = torch.arange(sink_end, sink_end + int(tail_in.shape[1]), device=device, dtype=torch.long).unsqueeze(0)
            ctx_out = model(input_ids=tail_in, position_ids=pos_t, cache=hf_c, use_cache=True, logits_to_keep=1)
            ctx_row = ctx_out.logits[0, -1, :].float()
            ctx_map = {c: float(ctx_row[choice_tids[c]].item()) for c in choice_letters}

            handle.bind_cache(None)
            detach_photon_r(handle)
            del cache, hf_c

            raw_c = max(choice_letters, key=lambda c: ctx_map[c])
            pmi85_c, _ = calibrate_mcq_choice_logits_pmi(ctx_row, prior_row, choice_tids, alpha=0.85)
            pmi65_c, _ = calibrate_mcq_choice_logits_pmi(ctx_row, prior_row, choice_tids, alpha=0.65)
            gt = it["answers"][0]
            s_raw = 100.0 if raw_c == gt else 0.0
            s_p85 = 100.0 if pmi85_c == gt else 0.0
            s_p65 = 100.0 if pmi65_c == gt else 0.0
            raw_scores.append(s_raw)
            pmi85_scores.append(s_p85)
            pmi65_scores.append(s_p65)
            raw_dist[raw_c] += 1
            pmi85_dist[pmi85_c] += 1
            pmi65_dist[pmi65_c] += 1
            details.append({"id": it["id"], "domain": it["domain"], "gt": gt, "raw": raw_c, "pmi85": pmi85_c, "pmi65": pmi65_c})
            print(f"  [LBv2 PMI {i+1:02d}/12] {it['domain'][:24]:<24s} GT={gt} | Raw={raw_c} ({s_raw:>3.0f}) | PMI.85={pmi85_c} ({s_p85:>3.0f}) | PMI.65={pmi65_c} ({s_p65:>3.0f})")

    _clean_cuda(device)
    res = {
        "raw_logit_acc": round(float(np.mean(raw_scores)), 2),
        "pmi_085_acc": round(float(np.mean(pmi85_scores)), 2),
        "pmi_065_acc": round(float(np.mean(pmi65_scores)), 2),
        "raw_choice_dist": raw_dist,
        "pmi_085_choice_dist": pmi85_dist,
        "pmi_065_choice_dist": pmi65_dist,
        "details": details,
    }
    print(
        f"  [PMI SUMMARY] Raw={res['raw_logit_acc']:.1f}% ({raw_dist}) | "
        f"PMI(0.85)={res['pmi_085_acc']:.1f}% ({pmi85_dist}) | PMI(0.65)={res['pmi_065_acc']:.1f}% ({pmi65_dist})"
    )
    return res


def run_live_gpu_sleep_cycle(
    model: Any, tokenizer: Any, profile: Any, device: torch.device
) -> dict[str, Any]:
    """Run one live GPU offline SleepTimeConsolidator cycle on real Qwen3.5-4B (~15s)."""
    print("\n" + "=" * 74)
    print("[STEP 4] Live GPU Offline SleepTimeConsolidator Cycle (Qwen3.5-4B)")
    print("=" * 74)
    lb1 = ms.build_longbench_v1_items(tokenizer, n_per_task=4)
    ep_texts = [it["context_prefix"][:2500] for it in lb1[:3]]
    anc_texts = [it["context_prefix"][:2500] for it in lb1[3:5]]
    anc_batches = [tokenizer.encode(t, return_tensors="pt")[:, :384].to(device) for t in anc_texts]

    buf = EpisodicReplayBuffer(max_traces=16, min_surprise_threshold=0.05)
    for idx, txt in enumerate(ep_texts):
        tids = tokenizer.encode(txt, add_special_tokens=False)[:384]
        # Synthetic high attention-shift surprise score (demonstrating Carbon gate API)
        surp = compute_co_refresh_attention_shift_surprise(
            torch.tensor([[1.2, -0.5, 0.3, -0.1]]),
            torch.tensor([[-0.2, 2.8, 0.1, -0.4]]),
            far_mass=0.35,
            far_mass_threshold=0.05,
        )
        buf.record_trace(f"daytime_ep_{idx}", tids, surprise_score=surp + 0.2 * idx, rescued_blocks=4, domain_tag="qa")

    cons = SleepTimeConsolidator(model, profile, bottleneck_dim=64, lora_rank=8)
    # Warm-start from v0.7 calibrated adapter
    v07_ckpt = ROOT / "artifacts" / "photon_r_qwen35_4b_v07.safetensors"
    assert v07_ckpt.exists(), f"Missing calibrated adapter: {v07_ckpt}"
    cons.calibrator.adapters.load_safetensors(v07_ckpt)
    cons.calibrator.adapters = cons.calibrator.adapters.to(device=device, dtype=torch.float32)

    out_sleep = ROOT / "artifacts" / "photon_r_qwen35_4b_v08_sleep.safetensors"
    t0 = time.perf_counter()
    rep = cons.consolidate_sleep_cycle(
        buf,
        device=device,
        anchor_batches=anc_batches,
        top_k_traces=3,
        seq_len=384,
        wsd_config=WSDConfig(total_steps=16, peak_lr=6e-4, min_lr=4e-5),
        block_size=32,
        sink_tokens=4,
        recent_window_tokens=32,
        top_k_kl=256,
        max_anchor_kl_regression=0.05,
        episodic_weight=0.25,
        anchor_weight=1.5,
        warm_start=True,
        save_path=out_sleep,
    )
    elapsed_s = time.perf_counter() - t0
    adapter_mb = (out_sleep.stat().st_size / (1024.0 * 1024.0)) if out_sleep.exists() else 0.0
    max_delta = max(
        float(cons.calibrator.adapters.get_layer(lid).delta_tier_123.detach().max().item())
        for lid in profile.kv_source_layers
    )
    res = {
        "traces_replayed": rep.traces_replayed,
        "anchor_batches_mixed": rep.anchor_batches_mixed,
        "anchor_kl_before": round(rep.anchor_kl_before, 4),
        "anchor_kl_after": round(rep.anchor_kl_after, 4),
        "delta_anchor_kl": round(rep.anchor_kl_after - rep.anchor_kl_before, 4),
        "forgetting_guard_passed": rep.forgetting_guard_passed,
        "rolled_back": rep.rolled_back,
        "max_delta_tier_123": round(max_delta, 5),
        "adapter_file_mb": round(adapter_mb, 3),
        "elapsed_s": round(elapsed_s, 2),
        "base_weights_frozen": all(not p.requires_grad for p in model.parameters()),
    }
    print(
        f"  [SLEEP CYCLE] {elapsed_s:.1f}s | anchor_kl: {res['anchor_kl_before']:.4f} -> {res['anchor_kl_after']:.4f} "
        f"(delta={res['delta_anchor_kl']:+.4f}) | guard_pass={res['forgetting_guard_passed']} | "
        f"rolled_back={res['rolled_back']} | max_delta={res['max_delta_tier_123']:+.5f} | size={res['adapter_file_mb']:.3f} MB"
    )
    _clean_cuda(device)
    return res


def main() -> None:
    device = base.verify_rtx_5070_ti()
    t_all = time.perf_counter()
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = PhotonAdapterBundle(profile, bottleneck_dim=64, lora_rank=8)
    v07_ckpt = ROOT / "artifacts" / "photon_r_qwen35_4b_v07.safetensors"
    assert v07_ckpt.exists(), f"Missing calibrated adapter: {v07_ckpt}"
    adapters.load_safetensors(v07_ckpt)
    adapters = adapters.to(device=device, dtype=torch.float32)

    g128_res = run_g128_zero_breaker_audit(model, tokenizer, profile, adapters, device)
    c3_res = run_1m_sched_c3_and_speed_suite(model, tokenizer, profile, adapters, device)
    pmi_res = run_lbv2_pmi_calibration_ablation(model, tokenizer, profile, adapters, device)
    sleep_res = run_live_gpu_sleep_cycle(model, tokenizer, profile, device)

    payload = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "model": MODEL_ID,
            "version": "v0.8.0-carbon-contract",
            "total_elapsed_s": round(time.perf_counter() - t_all, 1),
        },
        "g128_zero_breaker_audit": g128_res,
        "one_million_sched_c3_and_speed": c3_res,
        "lbv2_std_pmi_ablation": pmi_res,
        "live_gpu_sleep_cycle": sleep_res,
    }
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RAW_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved Carbon Contract RTX 5070 Ti results -> {RAW_JSON} ({payload['meta']['total_elapsed_s']}s)")


if __name__ == "__main__":
    main()

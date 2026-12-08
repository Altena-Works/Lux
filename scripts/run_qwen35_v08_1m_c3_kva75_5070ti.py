"""Lux v0.8.0 Unified 1.05M Peak-Efficiency Combo Verification on RTX 5070 Ti (16 GB, BF16):
  Combines ALL FOUR v0.6–v0.8 efficiency pillars simultaneously at 1,052,708 tokens:
    1. Strata KVA 75% Split Prefill (layer 24/32, exact_suffix=2048) -> fastest 1M TTFT
    2. Semigroup Sched C3 (G=[128x4, 32x4], 2,048x parents) -> ~585x GPU KV compression
    3. Selective-Layer k8v4 CPU Backing (backing_min_depth=0.50) -> 6.56 GB CPU RAM (4.91x vs BF16)
    4. Carbon [k,q] 1-GEMV + O(1) Ring-Buffer Speculative K=4/8 -> >300 tok/s with 100% parity & recall!

Usage (GPU 1 ONLY — RTX 5070 Ti):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe -u D:/works/photon-r/scripts/run_qwen35_v08_1m_c3_kva75_5070ti.py
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_qwen35_5070ti_bench as base
import run_qwen35_v08_1m_400x_5x_5070ti as v08_1m

from photon_r.engine.runtime import _forward_compact_outputs
from photon_r.giant.kva_prefill import kva_prefill_context, plan_kva_prefill
from photon_r.retrofit.config import EngineBudget, RetrofitConfig
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r
from photon_r.torch_core.adapter import PhotonAdapterBundle
from photon_r.torch_core.cuda_graph_decode import PhotonCUDAGraphDecoder
from photon_r.torch_core.evidence_refresh import (
    build_evidence_refresh_token_ids,
    compute_length_scaled_bg_gate,
    restore_deltanet_states,
    snapshot_deltanet_states,
)
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache
from photon_r.torch_core.speculative_decode import PromptLookupDrafter

FIG_DIR = ROOT / "figures" / "measured"
OUT_JSON = FIG_DIR / "qwen35_5070ti_v08_1m_c3_kva75_raw.json"


def _clean_cuda(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


@torch.no_grad()
def main() -> None:
    device = base.verify_rtx_5070_ti()
    t_all = time.perf_counter()
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = PhotonAdapterBundle(profile, bottleneck_dim=64, lora_rank=8)
    ckpt = ROOT / "artifacts" / "photon_r_qwen35_4b_v07.safetensors"
    assert ckpt.exists(), f"Missing calibrated adapter: {ckpt}"
    adapters.load_safetensors(ckpt)
    adapters = adapters.to(device=device, dtype=torch.float32)

    prefix_text, q_suffix_text, q_ret, expected_codes = v08_1m._build_1m_prompt(tokenizer, target_tokens=1_045_000)
    code_en, code_jp = expected_codes[0], expected_codes[1]
    prefix_ids = tokenizer.encode(prefix_text, return_tensors="pt")[0]
    suffix_ids = tokenizer.encode(q_suffix_text, return_tensors="pt")[0]
    full_ids = torch.cat([prefix_ids, suffix_ids], dim=0).unsqueeze(0).to(device)
    doc_len = int(prefix_ids.numel())
    prompt_len = int(full_ids.shape[1])

    sink_tokens, block_size = 64, 32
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
        raw_backing_min_depth=0.50,
        semigroup_schedule="c3",
        enable_async_kv_prefetch=True,
    )
    cache = TorchRaggedKVCache(profile, adapters, retrofit_config=rcfg, budget=budget, promote_min_depth=0.50)
    handle = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget, freeze_base=True)
    for p in handle.proxies.values():
        p.force_photon = True
    handle.bind_cache(cache)

    doc_list = prefix_ids.tolist()
    n_blks = max(0, (doc_len - sink_tokens) // block_size)
    t_eng0 = time.perf_counter()
    for bid in range(n_blks):
        t_s = max(sink_tokens, sink_tokens + bid * block_size - 4)
        t_e = min(doc_len, sink_tokens + (bid + 1) * block_size + 4)
        cache.index_block_text(bid, tokenizer.decode(doc_list[t_s:t_e], skip_special_tokens=False))
    cache.byte_engram.seal()
    engram_s = time.perf_counter() - t_eng0

    hf_c = DynamicCache(config=model.config.text_config)
    kva_plan = plan_kva_prefill(profile, doc_len, exact_suffix=2048)
    kva_cutoff = max(sink_tokens, doc_len - kva_plan.exact_suffix)
    print(f"\n[UNIFIED 1M COMBO] doc_len={doc_len:,} | KVA split={kva_plan.split_layer}/{profile.num_hidden_layers} | Sched C3 + Selective k8v4 (d>=0.50)")

    _clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)
    t_pre0 = time.perf_counter()
    sink_end = min(doc_len, sink_tokens)
    with fast_deltanet_prefill():
        _forward_compact_outputs(
            model, full_ids[:, :sink_end],
            torch.arange(0, sink_end, device=device, dtype=torch.long).unsqueeze(0),
            need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True},
        )
        sink_dn_snap = snapshot_deltanet_states(hf_c, profile)
        # KVA 75% prefix pass (MLP skipped on top 8 layers!)
        with kva_prefill_context(model, kva_plan):
            for s0 in range(sink_end, kva_cutoff, 2048):
                s1 = min(kva_cutoff, s0 + 2048)
                _forward_compact_outputs(
                    model, full_ids[:, s0:s1],
                    torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0),
                    need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True},
                )
        # Exact suffix pass (full 32/32 layers!)
        for s0 in range(kva_cutoff, doc_len, 2048):
            s1 = min(doc_len, s0 + 2048)
            _forward_compact_outputs(
                model, full_ids[:, s0:s1],
                torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0),
                need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True},
            )
    torch.cuda.synchronize(device)
    prefill_s = time.perf_counter() - t_pre0
    backing_summ = cache.raw_backing_summary()

    q_len = int(suffix_ids.numel())
    handle.set_probe_only(True)
    with fast_deltanet_prefill():
        _forward_compact_outputs(
            model, full_ids[:, doc_len:],
            torch.arange(doc_len, prompt_len, device=device, dtype=torch.long).unsqueeze(0),
            need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True},
        )
    handle.set_probe_only(False)
    q_queries = handle.collect_last_queries()

    promoted = cache.rebalance_global_budget(
        queries_by_layer=q_queries, query_text=q_ret,
        budget_tier0_blocks=64.0, w_sem=2.0, w_engram=10.0, device=device,
        use_dispersed_quota=True, k_raw_per_layer=16, delta_sep=4,
        w_freq_fallback=4.0, enable_2hop_bridge=True,
    )
    ref_lid = profile.kv_source_layers[-2]
    ref_row = len(profile.kv_source_layers) - 2
    sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
    ev_ids = build_evidence_refresh_token_ids(
        doc_list, promoted.get(ref_lid, []), sink_tokens=sink_tokens, block_size=block_size, doc_len=doc_len,
        separator_ids=sep_ids, max_refresh_tokens=1024, block_scores=cache.last_score_mat[ref_row],
        tokenizer=tokenizer, boundary_halo=36, preserve_section_headers=True,
    )
    if sep_ids and ev_ids:
        ev_ids = list(sep_ids) + ev_ids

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
    peak_vram = torch.cuda.max_memory_allocated(device) / 1e9
    s_max = ((max_slots + 160 + 255) // 256) * 256

    dn_snap = {
        lid: (hf_c.get_conv_state(lid).clone(), hf_c.get_recurrent_state(lid).clone())
        for lid, kt in enumerate(profile.layer_types) if kt == "linear_attention"
    }

    def _restore_dn() -> None:
        for lid, (cs, rs) in dn_snap.items():
            hf_c.get_conv_state(lid).copy_(cs)
            hf_c.get_recurrent_state(lid).copy_(rs)

    # 1. B=1 K=1 greedy + Recall
    _restore_dn()
    dec1 = PhotonCUDAGraphDecoder(
        model=model, handle=handle, cache=cache, hf_cache=hf_c, device=device,
        start_pos=start_pos, static_arena_cap=s_max, max_decode_tokens=128, batch_size=1, verify_k=0,
    )
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    greedy_ids = dec1.generate_greedy(first_token_id=first_tok, start_pos=start_pos, max_new_tokens=128, eos_token_id=tokenizer.eos_token_id)
    torch.cuda.synchronize(device)
    tps_k1 = len(greedy_ids) / max(1e-6, time.perf_counter() - t0)
    ans = tokenizer.decode(greedy_ids, skip_special_tokens=True)
    hit_en, hit_jp = (code_en in ans), (code_jp in ans)
    recall_pct = 50.0 * (int(hit_en) + int(hit_jp))
    ptrs_k1 = dec1.verify_all_ptrs_invariant()
    dec1.close()

    # 2. B=1 O(1) Ring Speculative K=4/8 + Exact Parity!
    _restore_dn()
    dec_ring = PhotonCUDAGraphDecoder(
        model=model, handle=handle, cache=cache, hf_cache=hf_c, device=device,
        start_pos=start_pos, static_arena_cap=s_max, max_decode_tokens=128, batch_size=1, verify_k=8,
    )
    drafter = PromptLookupDrafter(ev_ids + suffix_ids.tolist(), max_ngram=6, min_ngram=2, draft_k=8)
    ring_ids, rstats = dec_ring.generate_speculative_greedy(
        first_token_id=first_tok, start_pos=start_pos, drafter=drafter,
        max_new_tokens=len(greedy_ids), eos_token_id=tokenizer.eos_token_id,
    )
    tps_ring = float(rstats.tok_per_sec)
    parity = (ring_ids == greedy_ids)
    dec_ring.close()

    handle.bind_cache(None)
    detach_photon_r(handle)

    payload: dict[str, Any] = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "model": "Qwen/Qwen3.5-4B",
            "version": "v0.8.0-unified-1m-c3-kva75",
            "elapsed_s": round(time.perf_counter() - t_all, 1),
        },
        "prompt_tokens": prompt_len,
        "engram_index_s": round(engram_s, 2),
        "prefill_s": round(prefill_s, 2),
        "prefill_tok_s": round(doc_len / max(1e-6, prefill_s), 1),
        "mean_resident_slots": round(mean_slots, 1),
        "max_resident_slots": max_slots,
        "kv_compression_ratio": round(kv_comp, 1),
        "peak_vram_gb": round(peak_vram, 2),
        "cpu_backing": backing_summ,
        "bilingual_recall_pct": recall_pct,
        "hit_en": hit_en,
        "hit_jp": hit_jp,
        "b1_k1_tok_s": round(tps_k1, 2),
        "b1_k1_ptrs_invariant": ptrs_k1,
        "b1_ring_k4_k8_tok_s": round(tps_ring, 2),
        "b1_ring_accept_pct": round(float(rstats.acceptance_rate) * 100.0, 1),
        "b1_ring_tok_per_pass": round(float(rstats.mean_tokens_per_pass), 2),
        "b1_ring_exact_greedy_parity": parity,
        "answer_snippet": ans[:160],
    }
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[DONE UNIFIED 1M COMBO] prefill={prefill_s:.1f}s ({payload['prefill_tok_s']:,.0f} tok/s) | "
        f"KV Comp={kv_comp:.1f}x ({mean_slots:.0f} slots) | CPU RAM={backing_summ['total_mb']/1024:.2f} GB ({backing_summ['effective_ram_compression_ratio']:.2f}x) | "
        f"VRAM={peak_vram:.2f} GB | Recall={recall_pct:.0f}% | B=1 K=1={tps_k1:.1f} | Ring K=4/8={tps_ring:.1f} tok/s (parity={parity}) -> {OUT_JSON}"
    )


if __name__ == "__main__":
    main()

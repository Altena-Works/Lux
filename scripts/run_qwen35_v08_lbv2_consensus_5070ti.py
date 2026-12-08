"""Lux v0.8.0 LongBench v2 Std & Ultra — Multi-Layer Consensus Fusion + 3,840-tok Co-Refresh Evaluation.

Tests genuine, unbiased MCQ reasoning with exact `active_dirty=True` attention parity:
  - Fuses block relevance scores across all 4 deep retrieval layers (L19, L23, L27, L31)
    via `fuse_multilayer_block_scores` instead of a single reference layer.
  - Scales Co-Refresh evidence budget to 3,840 tokens (still ~30x compression at 120K Ultra, <10 GB VRAM).
  - Evaluates raw greedy generation (`raw_gen`) and Shared-KV Cyclic 4-Shift (`cyclic_4shift`)
    on both LBv2 Std (12 items) and LBv2 Ultra (6 items).

Usage (GPU 1 ONLY — RTX 5070 Ti):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe -u D:/works/photon-r/scripts/run_qwen35_v08_lbv2_consensus_5070ti.py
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
import run_qwen35_mainstream_bench_5070ti as ms
import run_qwen35_v07_5070ti as v07
import run_qwen35_v08_lbv2_cyclic_pmi_5070ti as cyc

from photon_r.engine.runtime import _forward_compact_outputs
from photon_r.retrofit.config import EngineBudget, RetrofitConfig
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r
from photon_r.torch_core.adapter import PhotonAdapterBundle
from photon_r.torch_core.evidence_refresh import (
    aggregate_cyclic_mcq_logprobs,
    build_cyclic_mcq_shifts,
    build_evidence_refresh_token_ids,
    compute_length_scaled_bg_gate,
    fuse_multilayer_block_scores,
    restore_deltanet_states,
    snapshot_deltanet_states,
)
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache

FIG_DIR = ROOT / "figures" / "measured"
OUT_JSON = FIG_DIR / "qwen35_5070ti_v08_lbv2_consensus_raw.json"


def _clean_cuda(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


@torch.no_grad()
def eval_split_consensus(
    model: Any,
    tokenizer: Any,
    profile: Any,
    adapters: PhotonAdapterBundle,
    items: list[dict[str, Any]],
    device: torch.device,
    *,
    label: str,
    max_refresh_tokens: int = 3840,
    top_k_blocks: int = 120,
) -> dict[str, Any]:
    choice_letters = ("A", "B", "C", "D")
    choice_tids = {c: tokenizer.encode(c, add_special_tokens=False)[-1] for c in choice_letters}

    rcfg = RetrofitConfig(
        bypass_below_tokens=0,
        tier2_block_size=32,
        tier2_dual_slot=True,
        sink_tokens=64,
        recent_window_tokens=128,
        enable_t2mlr_bridge=False,
    )
    budget = EngineBudget(
        engram_window_sizes=(8, 16),
        engram_winnow_stride=2,
        raw_backing_format="k8v4",
        enable_async_kv_prefetch=True,
    )

    scores: dict[str, list[float]] = {"raw_gen": [], "cyclic_4shift": []}
    dists: dict[str, dict[str, int]] = {m: {c: 0 for c in choice_letters} for m in scores}
    rows: list[dict[str, Any]] = []

    with fast_deltanet_prefill():
        for i, it in enumerate(items):
            _clean_cuda(device)
            torch.cuda.reset_peak_memory_stats(device)
            gt = it["answers"][0]
            mcq_q = v07._make_structured_mcq_query(it)
            q_hdr, opts, chat_tail = cyc._parse_mcq_suffix(it["query_suffix"])
            shifts = build_cyclic_mcq_shifts(opts, choice_letters)

            ctx_ids = tokenizer.encode(it["context_prefix"], return_tensors="pt").to(device)
            q_orig_ids = tokenizer.encode(it["query_suffix"], return_tensors="pt").to(device)
            doc_len = int(ctx_ids.shape[1])
            q_len = int(q_orig_ids.shape[1])
            sink_tokens, block_size = 64, 32

            cache = TorchRaggedKVCache(
                profile, adapters, retrofit_config=rcfg, budget=budget,
                use_sched_a=True, promote_min_depth=0.0, backing_format="k8v4",
            )
            handle = attach_photon_r(
                model, profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget, freeze_base=True
            )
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
                model, ctx_ids[:, :sink_end],
                torch.arange(0, sink_end, device=device, dtype=torch.long).unsqueeze(0),
                need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True},
            )
            sink_dn_snap = snapshot_deltanet_states(hf_c, profile)
            for s0 in range(sink_end, doc_len, 2048):
                s1 = min(doc_len, s0 + 2048)
                _forward_compact_outputs(
                    model, ctx_ids[:, s0:s1],
                    torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0),
                    need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True},
                )

            handle.set_probe_only(True)
            _forward_compact_outputs(
                model, q_orig_ids,
                torch.arange(doc_len, doc_len + q_len, device=device, dtype=torch.long).unsqueeze(0),
                need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True},
            )
            handle.set_probe_only(False)
            q_queries = handle.collect_last_queries()

            pm1 = cache.rebalance_global_budget(
                queries_by_layer=q_queries, query_text=mcq_q,
                budget_tier0_blocks=float(top_k_blocks * 8),
                w_sem=2.0, w_engram=10.0, device=device,
                use_dispersed_quota=True, k_raw_per_layer=top_k_blocks,
                delta_sep=2, w_freq_fallback=4.0, enable_2hop_bridge=True,
            )
            cand_bids, cons_scores = fuse_multilayer_block_scores(
                cache.last_score_mat,
                promoted_by_layer=pm1,
                layer_ids=profile.kv_source_layers,
                deep_layer_fraction=0.50,
                mean_weight=0.60,
                top_k_blocks=top_k_blocks,
            )
            sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
            ev_ids = build_evidence_refresh_token_ids(
                doc_list, cand_bids, sink_tokens=sink_tokens, block_size=block_size, doc_len=doc_len,
                separator_ids=sep_ids, max_refresh_tokens=max_refresh_tokens, block_scores=cons_scores,
                tokenizer=tokenizer, boundary_halo=36, preserve_section_headers=True,
            )
            if sep_ids and ev_ids:
                ev_ids = list(sep_ids) + ev_ids

            for st in cache.layer_states.values():
                for b in list(st._raw_bids):
                    st.demote_to_tier2(b, force=True)
                st.tail_k = st.tail_v = st.tail_pos = None
                st.recent_window_tokens = max(st.recent_window_tokens, len(ev_ids) + q_len + 256)
                st._invalidate_packed_cache()
            bg_g = compute_length_scaled_bg_gate(doc_len, len(ev_ids), min_gate=-6.0, bg_mass_frac=0.002)
            cache.set_compressed_background_gate(bg_g)
            restore_deltanet_states(hf_c, sink_dn_snap)

            next_pos = sink_end
            if ev_ids:
                ev_t = torch.tensor([ev_ids], device=device, dtype=torch.long)
                for r0 in range(0, len(ev_ids), 2048):
                    r1 = min(len(ev_ids), r0 + 2048)
                    _forward_compact_outputs(
                        model, ev_t[:, r0:r1],
                        torch.arange(next_pos + r0, next_pos + r1, device=device, dtype=torch.long).unsqueeze(0),
                        need_logits=False, extra_kwargs={"cache": hf_c, "use_cache": True},
                    )
                next_pos += len(ev_ids)

            post_ref_dn = snapshot_deltanet_states(hf_c, profile)

            # 1. Shared-KV Cyclic 4-Shift
            ctx_shift_logits: list[torch.Tensor] = []
            for sh in shifts:
                sh_str = cyc._build_shifted_suffix(q_hdr, sh, chat_tail)
                sh_ids = tokenizer.encode(sh_str, return_tensors="pt").to(device)
                sh_len = int(sh_ids.shape[1])
                sh_out = model(
                    input_ids=sh_ids,
                    position_ids=torch.arange(next_pos, next_pos + sh_len, device=device, dtype=torch.long).unsqueeze(0),
                    cache=hf_c, use_cache=True, logits_to_keep=1,
                )
                ctx_shift_logits.append(sh_out.logits[0, -1, :].float().detach())
                for st in cache.layer_states.values():
                    st.rollback_tokens(sh_len)
                restore_deltanet_states(hf_c, post_ref_dn)
            cyc_c, _ = aggregate_cyclic_mcq_logprobs(ctx_shift_logits, choice_tids, choice_letters)

            # 2. Raw Greedy Generation
            out_g = model(
                input_ids=q_orig_ids,
                position_ids=torch.arange(next_pos, next_pos + q_len, device=device, dtype=torch.long).unsqueeze(0),
                cache=hf_c, use_cache=True, logits_to_keep=1,
            )
            gen_ids: list[int] = []
            ntok = int(torch.argmax(out_g.logits[:, -1, :], dim=-1).item())
            cur_p = next_pos + q_len
            for _ in range(16):
                if tokenizer.eos_token_id is not None and ntok == tokenizer.eos_token_id:
                    break
                gen_ids.append(ntok)
                o2 = model(
                    input_ids=torch.tensor([[ntok]], device=device, dtype=torch.long),
                    position_ids=torch.tensor([[cur_p]], device=device, dtype=torch.long),
                    cache=hf_c, use_cache=True, logits_to_keep=1,
                )
                ntok = int(torch.argmax(o2.logits[:, -1, :], dim=-1).item())
                cur_p += 1
            raw_gen_c = ms.extract_mcq_choice(tokenizer.decode(gen_ids, skip_special_tokens=True))
            mean_slots = float(np.mean([st.resident_slot_count() for st in cache.layer_states.values()]))
            peak_gb = torch.cuda.max_memory_allocated(device) / 1e9

            handle.bind_cache(None)
            detach_photon_r(handle)
            del cache, hf_c

            for m_name, pr in (("raw_gen", raw_gen_c), ("cyclic_4shift", cyc_c)):
                scores[m_name].append(100.0 if pr == gt else 0.0)
                if pr in dists[m_name]:
                    dists[m_name][pr] += 1
            rows.append({
                "id": it["id"], "domain": it["domain"], "gt": gt,
                "raw_gen": raw_gen_c, "cyclic_4shift": cyc_c,
                "ev_tokens": len(ev_ids), "mean_slots": round(mean_slots, 1), "peak_vram_gb": round(peak_gb, 2),
            })
            print(
                f"  [{label} {i+1:02d}/{len(items)}] {it['domain'][:22]:<22s} GT={gt} | "
                f"Gen={raw_gen_c} Cyc4={cyc_c} | ev={len(ev_ids):,} tok | slots={mean_slots:,.0f} | VRAM={peak_gb:.2f} GB"
            )

    summary = {
        m_name: {
            "acc_pct": round(float(np.mean(scores[m_name])), 2),
            "correct": int(sum(1 for s in scores[m_name] if s > 50.0)),
            "total": len(items),
            "choice_dist": dists[m_name],
        }
        for m_name in scores
    }
    print(f"\n  [{label} CONSENSUS SUMMARY]")
    for m_name, info in summary.items():
        print(f"    {m_name:<16s}: {info['acc_pct']:5.1f}% ({info['correct']:2d}/{info['total']}) | dist={info['choice_dist']}")
    return {"summary": summary, "rows": rows}


def main() -> None:
    device = base.verify_rtx_5070_ti()
    t0 = time.perf_counter()
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = PhotonAdapterBundle(profile, bottleneck_dim=64, lora_rank=8)
    ckpt = ROOT / "artifacts" / "photon_r_qwen35_4b_v07.safetensors"
    assert ckpt.exists(), f"Missing calibrated adapter: {ckpt}"
    adapters.load_safetensors(ckpt)
    adapters = adapters.to(device=device, dtype=torch.float32)

    std_items, ultra_items = ms.build_longbench_v2_items(tokenizer)
    print("\n" + "=" * 74)
    print("PART 1: LongBench v2 Std (12 items) — Deep-Layer Consensus + 3,840-tok Co-Refresh")
    print("=" * 74)
    std_res = eval_split_consensus(model, tokenizer, profile, adapters, std_items, device, label="LBv2 Std", max_refresh_tokens=3840, top_k_blocks=120)
    print("\n" + "=" * 74)
    print("PART 2: LongBench v2 Ultra (6 items) — Deep-Layer Consensus + 3,840-tok Co-Refresh")
    print("=" * 74)
    ultra_res = eval_split_consensus(model, tokenizer, profile, adapters, ultra_items, device, label="LBv2 Ultra", max_refresh_tokens=3840, top_k_blocks=120)

    payload = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "version": "v0.8.0-multilayer-consensus-3840",
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "lbv2_std": std_res,
        "lbv2_ultra": ultra_res,
    }
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved Multi-Layer Consensus LBv2 results -> {OUT_JSON} ({payload['meta']['elapsed_s']}s)")


if __name__ == "__main__":
    main()

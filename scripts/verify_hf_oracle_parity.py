"""Reproducible Unmodified-HF Oracle & CUDAGraph Parity Verification on RTX 5070 Ti (GPU 1).

Addresses Lux v0.8 audit items:
  1. Verifies in-repo that Lux v0.8 Co-Refresh (after `active_dirty=True` fix, with strong
     compressed background damping `bg_gate=-25.0`) matches an unmodified HuggingFace
     `Qwen/Qwen3.5-4B` forward pass on `[Sink + Refreshed Evidence + Query]`.
  2. Logs BOTH `top1_match` AND `mean/p95/max_logit_diff` between Lux Eager and
     `PhotonCUDAGraphDecoder` transparently (no omitted error tails).

Outputs:
  - figures/measured/qwen35_5070ti_v08_hf_oracle_parity.json

Usage:
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe -u D:/works/photon-r/scripts/verify_hf_oracle_parity.py
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402
import run_qwen35_mainstream_bench_5070ti as ms  # noqa: E402

from photon_r.engine.runtime import _forward_compact_outputs  # noqa: E402
from photon_r.retrofit.config import EngineBudget, RetrofitConfig  # noqa: E402
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r  # noqa: E402
from photon_r.torch_core.cuda_graph_decode import PhotonCUDAGraphDecoder  # noqa: E402
from photon_r.torch_core.evidence_refresh import (  # noqa: E402
    build_evidence_refresh_token_ids,
    restore_deltanet_states,
    snapshot_deltanet_states,
)
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill  # noqa: E402
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache  # noqa: E402

OUT_JSON = base.ROOT_DIR / "figures" / "measured" / "qwen35_5070ti_v08_hf_oracle_parity.json"


def _clean_cuda(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = base.calibrate_qwen35_adapter(model, tokenizer, profile, device)

    # Load 1 real LongBench v1 HotpotQA sample
    lb1 = ms.build_longbench_v1_items(tokenizer, n_per_task=1)
    it = lb1[0]
    full_prompt = it["context_prefix"] + it["query_suffix"]
    input_ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(input_ids.shape[1])
    prompt_list = input_ids[0].tolist()
    ctx_ids = tokenizer.encode(it["context_prefix"], add_special_tokens=True)
    doc_len = min(len(ctx_ids), max(1, prompt_len - 4))
    sink_tokens, block_size, chunk_size = 64, 32, 2048

    # 1. Run Lux v0.8 Co-Refresh with bg_gate=-25.0 (clean isolation against unmodified HF oracle)
    rcfg = RetrofitConfig(
        bypass_below_tokens=0,
        tier2_block_size=block_size,
        tier2_dual_slot=True,
        sink_tokens=sink_tokens,
        recent_window_tokens=256,
        enable_t2mlr_bridge=False,
    )
    budget = EngineBudget(
        engram_window_sizes=(8, 16),
        engram_winnow_stride=2,
        raw_backing_format="k8v4",
        raw_backing_min_depth=0.50,
        semigroup_schedule="a",
        enable_async_kv_prefetch=True,
    )
    handle = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget, freeze_base=True)
    cache = TorchRaggedKVCache(profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget, promote_min_depth=0.0)
    handle.bind_cache(cache)
    for p in handle.proxies.values():
        p.force_photon = True

    n_doc_blocks = max(0, (doc_len - sink_tokens) // block_size)
    for bid in range(n_doc_blocks):
        s0 = max(sink_tokens, sink_tokens + bid * block_size - 4)
        s1 = min(doc_len, sink_tokens + (bid + 1) * block_size + 4)
        cache.index_block_text(bid, tokenizer.decode(prompt_list[s0:s1], skip_special_tokens=False))
    cache.byte_engram.seal()

    text_cfg = getattr(model.config, "text_config", model.config)
    hf_cache = DynamicCache(config=text_cfg)

    def _pf(tok_c: torch.Tensor, pos_c: torch.Tensor, *, need_logits: bool) -> Any:
        return _forward_compact_outputs(
            model, tok_c, pos_c, need_logits=need_logits, need_hidden_states=False,
            extra_kwargs={"cache": hf_cache, "use_cache": True},
        )

    with fast_deltanet_prefill():
        sink_end = min(doc_len, sink_tokens)
        _pf(input_ids[:, :sink_end], torch.arange(0, sink_end, device=device, dtype=torch.long).unsqueeze(0), need_logits=False)
        sink_dn = snapshot_deltanet_states(hf_cache, profile)

        for s0 in range(sink_end, doc_len, chunk_size):
            s1 = min(doc_len, s0 + chunk_size)
            _pf(input_ids[:, s0:s1], torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0), need_logits=False)

        doc_dn = snapshot_deltanet_states(hf_cache, profile)
        q_chunk = input_ids[:, doc_len:prompt_len]
        q_len = int(q_chunk.shape[1])
        handle.set_probe_only(True)
        _pf(q_chunk, torch.arange(doc_len, prompt_len, device=device, dtype=torch.long).unsqueeze(0), need_logits=False)
        handle.set_probe_only(False)
        q_queries = handle.collect_last_queries()
        restore_deltanet_states(hf_cache, doc_dn)

        pm1 = cache.rebalance_global_budget(
            queries_by_layer=q_queries,
            query_text=it["retrieval_query"],
            w_sem=2.0,
            w_engram=10.0,
            device=device,
            use_dispersed_quota=True,
            k_raw_per_layer=24,
            delta_sep=4,
            w_freq_fallback=4.0,
            enable_2hop_bridge=True,
        )
        ref_lid = profile.kv_source_layers[-2]
        ref_row = len(profile.kv_source_layers) - 2
        sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
        refresh_toks = build_evidence_refresh_token_ids(
            prompt_list,
            pm1.get(ref_lid, []),
            sink_tokens=sink_tokens,
            block_size=block_size,
            doc_len=doc_len,
            separator_ids=sep_ids,
            max_refresh_tokens=1536,
            block_scores=cache.last_score_mat[ref_row],
            tokenizer=tokenizer,
            boundary_halo=36,
            preserve_section_headers=False,
        )
        if sep_ids:
            refresh_toks = list(sep_ids) + refresh_toks

        for st in cache.layer_states.values():
            for b in list(st._raw_bids):
                st.demote_to_tier2(b, force=True)
            st.tail_k = st.tail_v = st.tail_pos = None
            st.recent_window_tokens = max(st.recent_window_tokens, len(refresh_toks) + q_len + 128)
            st._invalidate_packed_cache()
        cache.set_compressed_background_gate(-25.0)
        restore_deltanet_states(hf_cache, sink_dn)
        ref_t = torch.tensor([refresh_toks], device=device, dtype=torch.long)
        _pf(ref_t, torch.arange(sink_end, sink_end + len(refresh_toks), device=device, dtype=torch.long).unsqueeze(0), need_logits=False)
        next_pos = sink_end + len(refresh_toks)
        out_lux = _pf(q_chunk, torch.arange(next_pos, next_pos + q_len, device=device, dtype=torch.long).unsqueeze(0), need_logits=True)
        lux_first_logits = out_lux.logits[:, -1, :].float().clone()
        next_pos += q_len

    # Capture 16 greedy decode steps on Lux Eager (also snapshot hf_cache before decode for CUDAGraph parity!)
    import copy
    cg_dn_snap = snapshot_deltanet_states(hf_cache, profile)
    lux_first_tok = int(lux_first_logits.argmax(dim=-1).item())
    lux_eager_ids = [lux_first_tok]
    lux_eager_logits = [lux_first_logits]
    p_cur = next_pos
    for _ in range(15):
        o_e = _pf(torch.tensor([[lux_eager_ids[-1]]], device=device, dtype=torch.long),
                  torch.tensor([[p_cur]], device=device, dtype=torch.long), need_logits=True)
        lg = o_e.logits[:, -1, :].float().clone()
        lux_eager_logits.append(lg)
        lux_eager_ids.append(int(lg.argmax(dim=-1).item()))
        p_cur += 1

    # Rollback cache tail & DeltaNet state cleanly for CUDAGraph 16-step comparison!
    for st in cache.layer_states.values():
        st.rollback_tokens(15)
    restore_deltanet_states(hf_cache, cg_dn_snap)
    max_slots = max(st.resident_slot_count() for st in cache.layer_states.values())
    cap = max(2048, ((max_slots + 64 + 255) // 256) * 256)
    dec = PhotonCUDAGraphDecoder(
        model=model, handle=handle, cache=cache, hf_cache=hf_cache,
        device=device, start_pos=next_pos, static_arena_cap=cap, max_decode_tokens=48, batch_size=1,
    )
    cg_ids = [lux_first_tok]
    cg_logit_diffs: list[float] = []
    cg_mean_diffs: list[float] = []
    cur_tok = lux_first_tok
    for step_i in range(15):
        next_t, lg_cg = dec.step(cur_tok, next_pos + step_i)
        diff = (lg_cg.float() - lux_eager_logits[step_i + 1]).abs()
        cg_logit_diffs.append(float(diff.max().item()))
        cg_mean_diffs.append(float(diff.mean().item()))
        cur_tok = int(next_t)
        cg_ids.append(cur_tok)
    dec.close()
    del dec

    # Detach Lux completely and run 100% UNMODIFIED HF Qwen3.5-4B Oracle on [Sink + refresh_toks + q_chunk]!
    handle.bind_cache(None)
    detach_photon_r(handle)
    del cache, hf_cache
    _clean_cuda(device)

    oracle_ids_t = torch.cat([input_ids[:, :sink_end], ref_t, q_chunk], dim=1)
    oracle_cache = DynamicCache(config=text_cfg)
    with fast_deltanet_prefill():
        o_or = model(input_ids=oracle_ids_t, cache=oracle_cache, use_cache=True, logits_to_keep=1)
    or_first_logits = o_or.logits[:, -1, :].float().clone()
    or_gen = [int(or_first_logits.argmax(dim=-1).item())]
    or_pos = int(oracle_ids_t.shape[1])
    for _ in range(15):
        o_s = model(
            input_ids=torch.tensor([[or_gen[-1]]], device=device, dtype=torch.long),
            position_ids=torch.tensor([[or_pos]], device=device, dtype=torch.long),
            cache=oracle_cache,
            use_cache=True,
            logits_to_keep=1,
        )
        or_gen.append(int(o_s.logits[:, -1, :].argmax(dim=-1).item()))
        or_pos += 1
    del oracle_cache
    _clean_cuda(device)

    or_diff = (lux_first_logits - or_first_logits).abs()
    or_cos = float(torch.nn.functional.cosine_similarity(lux_first_logits.flatten(), or_first_logits.flatten(), dim=0).item())
    or_tok_matches = sum(int(a == b) for a, b in zip(lux_eager_ids, or_gen))
    cg_tok_matches = sum(int(a == b) for a, b in zip(lux_eager_ids, cg_ids))

    report = {
        "model_id": "Qwen/Qwen3.5-4B",
        "item_id": it["id"],
        "prompt_tokens": prompt_len,
        "oracle_seq_tokens": int(oracle_ids_t.shape[1]),
        "bg_gate_used": -25.0,
        "unmodified_hf_oracle_vs_lux_corefresh": {
            "prefill_max_logit_diff": round(float(or_diff.max().item()), 5),
            "prefill_mean_logit_diff": round(float(or_diff.mean().item()), 6),
            "prefill_logit_cosine": round(or_cos, 6),
            "top1_first_token_match": bool(lux_eager_ids[0] == or_gen[0]),
            "greedy_16tok_exact_matches": f"{or_tok_matches}/16",
            "lux_text": tokenizer.decode(lux_eager_ids, skip_special_tokens=True),
            "oracle_text": tokenizer.decode(or_gen, skip_special_tokens=True),
        },
        "lux_eager_vs_cudagraph_16tok": {
            "top1_matches": f"{cg_tok_matches}/16",
            "max_logit_diff": round(float(max(cg_logit_diffs)), 5),
            "p95_logit_diff": round(float(np.percentile(cg_logit_diffs, 95)), 5),
            "mean_logit_diff": round(float(np.mean(cg_mean_diffs)), 6),
            "per_step_max_logit_diff": [round(x, 4) for x in cg_logit_diffs],
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[SAVED] {OUT_JSON}")


if __name__ == "__main__":
    main()

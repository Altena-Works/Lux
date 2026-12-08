"""Prototype P4: Production Native Qwen3.5 MTP (230 MiB) + Hybrid PLD + Lux P3 K+1 Verify Benchmark (GPU 1).

Uses the production `PhotonCUDAGraphDecoder.generate_mtp_speculative_greedy()` directly (zero monkey-patches,
zero forward hooks, native `commit_step0=True`, and 64-token prompt-tail MTP KV warm-seeding!).

Tests 4 workloads:
  1. `freeform_technical_prose`   (0% prompt overlap — pure non-verbatim prose)
  2. `freeform_python_code`       (0% prompt overlap — pure non-verbatim code)
  3. `long_6k_non_verbatim_qa`    (6K distractor prompt + non-verbatim synthesis)
  4. `verbatim_code_extraction`   (verbatim quote/extraction from 6K prompt — verifies Hybrid PLD wins both!)

Compares:
  - Lux P3 GQA-Folded B=1 K=1 (~74 tok/s)
  - PromptLookupDrafter K=4/8
  - Native Qwen3.5 MTP (K=2, 3, 4) with `commit_step0=True` + 64-tok prompt seed
  - Hybrid PLD (K=8) + Native MTP (K=3) single dual-graph decoder
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
from transformers import DynamicCache

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import run_qwen35_5070ti_bench as base  # noqa: E402
from photon_r.engine.runtime import _forward_compact_outputs  # noqa: E402
from photon_r.retrofit.config import EngineBudget, RetrofitConfig  # noqa: E402
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r  # noqa: E402
from photon_r.torch_core.cuda_graph_decode import PhotonCUDAGraphDecoder  # noqa: E402
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill  # noqa: E402
from photon_r.torch_core.mtp_drafter import (  # noqa: E402
    Qwen35NativeMTPDrafter,
    find_hf_snapshot_dir,
    load_mtp_state_dict,
)
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache  # noqa: E402
from photon_r.torch_core.rope_ops import RoPESpec  # noqa: E402
from photon_r.torch_core.speculative_decode import PromptLookupDrafter  # noqa: E402

OUT_JSON = ROOT_DIR / "figures" / "measured" / "proto_p4_mtp_spec_5070ti.json"


@torch.no_grad()
def probe_mtp_alignment(model, tokenizer, mtp: Qwen35NativeMTPDrafter, device: torch.device) -> dict[str, Any]:
    text = (
        "In distributed consensus algorithms such as Raft and Paxos, leader election and log replication "
        "ensure fault tolerance across asynchronous networks even when nodes fail or messages are delayed."
    )
    ids = tokenizer.encode(text, return_tensors="pt").to(device)
    seq_len = int(ids.shape[1])
    text_model = model.model.language_model if hasattr(model.model, "language_model") else model.model
    lm_head = model.lm_head

    out = text_model(input_ids=ids, use_cache=False)
    h_post = out.last_hidden_state
    logits = lm_head(h_post)
    true_next = torch.argmax(logits[0], dim=-1)

    results = {}
    for pos_offset in (0, 1):
        mtp.reset_cache()
        n_eval = min(24, seq_len - 3)
        hits = 0
        for i in range(n_eval):
            tok_next = ids[:, i + 1 : i + 2]
            hid_prev = h_post[:, i : i + 1, :]
            p_t = torch.tensor([i + pos_offset], device=device, dtype=torch.long)
            s_t = torch.tensor([i], device=device, dtype=torch.long)
            oh, _ = mtp._layer0_forward_step(tok_next, hid_prev, p_t, s_t, is_causal_multi=False)
            pred_i2 = int(torch.argmax(lm_head(oh)[:, -1, :], dim=-1).item())
            if pred_i2 == int(true_next[i + 1].item()):
                hits += 1
        acc = round(100.0 * hits / max(1, n_eval), 1)
        results[f"post_norm_pos_off_{pos_offset}"] = {"hits": hits, "n": n_eval, "top1_match_pct": acc}
        print(f"  [MTP Alignment Probe] post_norm, pos_off={pos_offset}: {hits}/{n_eval} ({acc:.1f}%)")
    return results


@torch.no_grad()
def bench_mtp_spec_workload(
    model,
    tokenizer,
    profile,
    adapters,
    mtp: Qwen35NativeMTPDrafter,
    prompt_text: str,
    label: str,
    device: torch.device,
    *,
    max_new_tokens: int = 96,
    pos_offset: int = 1,
    seed_tail: int = 64,
) -> dict[str, Any]:
    print(f"\n--- Workload: {label} ---")
    ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)
    prompt_len = int(ids.shape[1])
    text_cfg = getattr(model.config, "text_config", model.config)
    text_model = model.model.language_model if hasattr(model.model, "language_model") else model.model
    lm_head = model.lm_head

    def _setup(verify_k: int, verify_k_short: int | None = None):
        gc.collect()
        torch.cuda.empty_cache()
        rcfg = RetrofitConfig(
            bypass_below_tokens=0,
            tier2_block_size=32,
            tier2_dual_slot=True,
            sink_tokens=16,
            recent_window_tokens=256,
            enable_t2mlr_bridge=False,
        )
        bud = EngineBudget(raw_backing_format="none", semigroup_schedule="c3")
        h = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg, budget=bud, freeze_base=True)
        c = TorchRaggedKVCache(profile, adapters, rcfg, budget=bud)
        h.bind_cache(c)
        for prx in h.proxies.values():
            prx.force_photon = True
        hf_c = DynamicCache(config=text_cfg)
        last_chunk_h = None
        last_chunk_ids = None
        last_chunk_s0 = 0
        with fast_deltanet_prefill():
            for s0 in range(0, prompt_len, 2048):
                s1 = min(prompt_len, s0 + 2048)
                pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
                if s1 == prompt_len:
                    out_bb = text_model(input_ids=ids[:, s0:s1], position_ids=pos, cache=hf_c, use_cache=True)
                    last_chunk_h = out_bb.last_hidden_state
                    last_chunk_ids = ids[:, s0:s1]
                    last_chunk_s0 = s0
                    first_tok = int(torch.argmax(lm_head(last_chunk_h[:, -1:, :])[:, -1, :], dim=-1).item())
                else:
                    _ = _forward_compact_outputs(
                        model, ids[:, s0:s1], pos, need_logits=False, need_hidden_states=False,
                        extra_kwargs={"cache": hf_c, "use_cache": True},
                    )
        assert last_chunk_h is not None and last_chunk_ids is not None
        last_h = last_chunk_h[:, -1:, :].clone()
        # Extract up to `seed_tail` prompt (tok_j, hid_{j-1}) pairs for warm MTP KV seeding!
        c_len = int(last_chunk_h.shape[1])
        m_seed = min(int(seed_tail), max(0, c_len - 1))
        seed_info = None
        if m_seed > 0:
            seed_toks = last_chunk_ids[:, -m_seed:].clone()
            seed_hids = last_chunk_h[:, -m_seed - 1 : -1, :].clone()
            seed_start_pos = (last_chunk_s0 + c_len - m_seed) - 1 + pos_offset
            seed_info = (seed_toks, seed_hids, seed_start_pos)

        for st in c.layer_states.values():
            st.get_synced_arena(device, batch_size=1, num_q_heads=profile.num_attention_heads)
            st.tail_k = st.tail_v = st.tail_pos = None
        torch.cuda.empty_cache()
        dec = PhotonCUDAGraphDecoder(
            model=model,
            handle=h,
            cache=c,
            hf_cache=hf_c,
            device=device,
            start_pos=prompt_len,
            max_decode_tokens=max_new_tokens + 32,
            batch_size=1,
            verify_k=verify_k,
            verify_k_short=verify_k_short,
        )
        return h, c, hf_c, dec, first_tok, last_h, seed_info

    # 1. Baseline Lux P3 K=1 (production hf_proxy GQA-Folded + tight-bucket CUDAGraph!)
    h1, c1, hf1, dec1, ft1, _, _ = _setup(verify_k=0)
    try:
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        k1_toks = dec1.generate_greedy(
            first_token_id=ft1, start_pos=prompt_len, max_new_tokens=max_new_tokens, eos_token_id=tokenizer.eos_token_id
        )
        torch.cuda.synchronize(device)
        k1_tps = len(k1_toks) / max(1e-6, time.perf_counter() - t0)
    finally:
        dec1.close()
        h1.bind_cache(None)
        detach_photon_r(h1)
        del c1, hf1
    print(f"  [P3 K=1 baseline] {k1_tps:6.2f} tok/s ({len(k1_toks)} toks) | text='{tokenizer.decode(k1_toks[:20], skip_special_tokens=True).strip()}'")

    # 2. PromptLookupDrafter K=4/8 baseline
    hp, cp, hfp, decp, ftp, _, _ = _setup(verify_k=8)
    try:
        pld = PromptLookupDrafter(ids[0].tolist(), max_ngram=5, min_ngram=1, draft_k=8)
        pld_toks, pld_st = decp.generate_speculative_greedy(
            first_token_id=ftp, start_pos=prompt_len, max_new_tokens=max_new_tokens,
            drafter=pld, eos_token_id=tokenizer.eos_token_id,
        )
    finally:
        decp.close()
        hp.bind_cache(None)
        detach_photon_r(hp)
        del cp, hfp
    pld_match = (pld_toks == k1_toks)
    print(
        f"  [PLD K=4/8      ] {pld_st.tok_per_sec:6.2f} tok/s ({pld_st.tok_per_sec/k1_tps:.2f}x) | "
        f"acc={pld_st.acceptance_rate*100:5.1f}% | tok/pass={pld_st.mean_tokens_per_pass:.2f} | exact_k1={pld_match}"
    )

    # 3. Pure Native Qwen3.5 MTP (K=2, 3, 4) with commit_step0=True & 64-tok prompt seed!
    mtp_rows: dict[str, Any] = {}
    for k_draft in (2, 3, 4):
        hm, cm, hfm, decm, ftm, init_h, seed_info = _setup(verify_k=k_draft, verify_k_short=0)
        try:
            mtp.reset_cache()
            mtp.warmup_and_capture_step_graph()
            if seed_info is not None:
                mtp.ingest_accepted(*seed_info)
            m_toks, m_st = decm.generate_mtp_speculative_greedy(
                first_token_id=ftm,
                first_hidden=init_h,
                start_pos=prompt_len,
                max_new_tokens=max_new_tokens,
                mtp_drafter=mtp,
                pld_drafter=None,
                pos_offset=pos_offset,
                eos_token_id=tokenizer.eos_token_id,
            )
            exact_m = (m_toks == k1_toks)
            mtp_rows[f"mtp_k{k_draft}"] = {
                "tok_s": round(m_st.tok_per_sec, 2),
                "speedup_vs_p3_k1": round(m_st.tok_per_sec / k1_tps, 2),
                "accept_rate_pct": round(m_st.acceptance_rate * 100.0, 1),
                "mean_tok_per_round": round(m_st.mean_tokens_per_pass, 2),
                "exact_k1_match": exact_m,
                "n_tokens": len(m_toks),
            }
            print(
                f"  [Native MTP K={k_draft}] {m_st.tok_per_sec:6.2f} tok/s ({m_st.tok_per_sec/k1_tps:.2f}x) | "
                f"acc={m_st.acceptance_rate*100:5.1f}% | tok/round={m_st.mean_tokens_per_pass:.2f} | exact_k1={exact_m}"
            )
        finally:
            decm.close()
            hm.bind_cache(None)
            detach_photon_r(hm)
            del cm, hfm

    # 4. Hybrid PLD (K=8 on verbatim >= 4-gram) + Native MTP (K=3 on non-verbatim)!
    hh, ch, hfh, dech, fth, init_hh, seed_h = _setup(verify_k=8, verify_k_short=3)
    try:
        mtp.reset_cache()
        mtp.warmup_and_capture_step_graph()
        if seed_h is not None:
            mtp.ingest_accepted(*seed_h)
        pld_h = PromptLookupDrafter(ids[0].tolist(), max_ngram=5, min_ngram=1, draft_k=8)
        hy_toks, hy_st = dech.generate_mtp_speculative_greedy(
            first_token_id=fth,
            first_hidden=init_hh,
            start_pos=prompt_len,
            max_new_tokens=max_new_tokens,
            mtp_drafter=mtp,
            pld_drafter=pld_h,
            pld_min_match=4,
            pos_offset=pos_offset,
            eos_token_id=tokenizer.eos_token_id,
        )
        exact_hy = (hy_toks == k1_toks)
        hybrid_row = {
            "tok_s": round(hy_st.tok_per_sec, 2),
            "speedup_vs_p3_k1": round(hy_st.tok_per_sec / k1_tps, 2),
            "accept_rate_pct": round(hy_st.acceptance_rate * 100.0, 1),
            "mean_tok_per_round": round(hy_st.mean_tokens_per_pass, 2),
            "exact_k1_match": exact_hy,
            "n_tokens": len(hy_toks),
        }
        print(
            f"  [Hybrid PLD8+MTP3] {hy_st.tok_per_sec:6.2f} tok/s ({hy_st.tok_per_sec/k1_tps:.2f}x) | "
            f"acc={hy_st.acceptance_rate*100:5.1f}% | tok/round={hy_st.mean_tokens_per_pass:.2f} | exact_k1={exact_hy}"
        )
    finally:
        dech.close()
        hh.bind_cache(None)
        detach_photon_r(hh)
        del ch, hfh

    return {
        "label": label,
        "prompt_tokens": prompt_len,
        "p3_k1_tok_s": round(k1_tps, 2),
        "pld_k4_8": {
            "tok_s": round(pld_st.tok_per_sec, 2),
            "speedup_vs_p3_k1": round(pld_st.tok_per_sec / k1_tps, 2),
            "accept_rate_pct": round(pld_st.acceptance_rate * 100.0, 1),
            "mean_tok_per_pass": round(pld_st.mean_tokens_per_pass, 2),
            "exact_k1_match": pld_match,
        },
        "mtp": mtp_rows,
        "hybrid_pld8_mtp3": hybrid_row,
    }


def main() -> None:
    device = torch.device("cuda:0")
    print(f"Loading Qwen/Qwen3.5-4B + Official Frozen MTP on {torch.cuda.get_device_name(device)}...")
    model, tok, profile = base.load_qwen35_4b(device)
    adapters = base.calibrate_qwen35_adapter(model, tok, profile, device)

    snap = find_hf_snapshot_dir("Qwen/Qwen3.5-4B")
    assert snap is not None, "Qwen/Qwen3.5-4B snapshot not found"
    mtp_w = load_mtp_state_dict(snap, device=device, dtype=torch.bfloat16)
    text_model = model.model.language_model if hasattr(model.model, "language_model") else model.model
    spec = RoPESpec(head_dim=profile.head_dim, rotary_dim=profile.rotary_dim, rope_theta=profile.rope_theta)
    mtp = Qwen35NativeMTPDrafter(
        mtp_w,
        embed_tokens=text_model.embed_tokens,
        lm_head=model.lm_head,
        spec=spec,
        num_q_heads=profile.num_attention_heads,
        num_kv_heads=profile.num_key_value_heads,
        kv_cap=1024,
        device=device,
        dtype=torch.bfloat16,
    )
    print(f"Loaded official frozen MTP weights: {mtp.parameter_nbytes / (1024**2):.1f} MiB (1 layer)")

    align = probe_mtp_alignment(model, tok, mtp, device)
    best_off = 1 if align["post_norm_pos_off_1"]["hits"] >= align["post_norm_pos_off_0"]["hits"] else 0
    print(f"Selected MTP pos_offset = {best_off}")

    verbatim_snippet = (
        "def compute_bounded_ring_offset(slot_index: int, capacity: int, window: int) -> tuple[int, int]:\n"
        "    if capacity <= 0:\n"
        "        raise ValueError('capacity must be strictly positive')\n"
        "    start = slot_index % capacity\n"
        "    end = (slot_index + window) % capacity\n"
        "    return start, end\n"
    )
    workloads = [
        (
            "freeform_technical_prose",
            tok.apply_chat_template(
                [{"role": "user", "content": "Explain in detail how modern GPUs hide memory latency using warp scheduling, register files, and Tensor Core pipelining. Write a clear technical overview."}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ),
        ),
        (
            "freeform_python_code",
            tok.apply_chat_template(
                [{"role": "user", "content": "Write a clean Python implementation of an LRU cache using a doubly linked list and hash map, with type annotations and O(1) get and put methods."}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ),
        ),
        (
            "long_6k_non_verbatim_qa",
            tok.apply_chat_template(
                [{"role": "user", "content": ("Background note on industrial turbine design and thermal efficiency standards in power engineering. " * 320) + "\n\nIgnoring the background filler, summarize the key differences between TCP and UDP in computer networking in three concise sentences."}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ),
        ),
        (
            "verbatim_code_extraction",
            tok.apply_chat_template(
                [{"role": "user", "content": ("Background note on industrial turbine design and thermal efficiency standards in power engineering. " * 260) + "\n\nReference function:\n```python\n" + verbatim_snippet + "```\n\nRepeat the exact Reference function verbatim inside a Python code block without changing a single character."}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ),
        ),
    ]
    results = []
    for lbl, txt in workloads:
        results.append(bench_mtp_spec_workload(model, tok, profile, adapters, mtp, txt, lbl, device, max_new_tokens=96, pos_offset=best_off))

    OUT_JSON.write_text(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(device),
                "mtp_mib": round(mtp.parameter_nbytes / (1024**2), 1),
                "alignment": align,
                "pos_offset": best_off,
                "commit_step0": True,
                "seed_tail_tokens": 64,
                "workloads": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved P4 Production MTP + Hybrid PLD benchmark -> {OUT_JSON}")


if __name__ == "__main__":
    main()

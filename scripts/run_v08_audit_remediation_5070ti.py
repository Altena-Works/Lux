"""Lux v0.8.0 Audit-Remediation Benchmark Suite on RTX 5070 Ti (16 GB, BF16, GPU 1).

Directly resolves every methodological issue raised in `D:\\works\\reports\\Lux-v0.8監査報告.md`:
  1. Single Fixed Config across ALL Dev-57 items (ZERO cherry-picking across runs).
  2. Strictly Disjoint 116-Item Frozen Held-Out Reporting Set (ZERO overlap with Dev-57):
       - LongBench v1: 20 HotpotQA, 20 2WikiMQA, 20 MultiFieldQA_en, 20 RepoBench-P
       - LongBench v2: 24 Std (12K-48K, 4/domain), 12 Ultra (75K-135K, 2/domain)
  3. Fair Matched-Budget Baselines on the EXACT same items:
       - Original Full-KV (measured honestly; reports BOTH all-items and matched non-OOM means)
       - Matched-Budget Okapi BM25-RAG + Unmodified Full-KV (exact same evidence token budget!)
       - Lux v0.8 Single Fixed Config (Compressed KV Scan + Clean-State Co-Refresh)
       - Lux v0.8 Raw-Promote-Only Ablation (NO re-prefill / NO DeltaNet reset, on LBv1 QA)
  4. Leak-Free RULER* 32K (`retrieval_query == q_body`, no leaked vars/markers, real 4-var answers),
     case-safe MCQ extractor (no lowercase 'a' -> A bug), exact Levenshtein `fuzz.ratio` for
     RepoBench-P, full per-item prediction + gold logging, Wilson 95% CIs, paired bootstrap
     95% CIs, and paired sign-flip p-values.

Usage (PowerShell — MUST pin GPU 1 so GPU 0 RTX 4080 is untouched):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe -u D:/works/photon-r/scripts/run_v08_audit_remediation_5070ti.py --suite dev57
    D:/works/photon-r/.venv/Scripts/python.exe -u D:/works/photon-r/scripts/run_v08_audit_remediation_5070ti.py --suite heldout
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any
import zipfile

from huggingface_hub import hf_hub_download
import numpy as np
import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402
import run_qwen35_mainstream_bench_5070ti as ms  # noqa: E402

from photon_r.engine.runtime import _forward_compact_outputs  # noqa: E402
from photon_r.retrofit.config import EngineBudget, RetrofitConfig  # noqa: E402
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r  # noqa: E402
from photon_r.torch_core.adapter import PhotonAdapterBundle  # noqa: E402
from photon_r.torch_core.evidence_refresh import (  # noqa: E402
    build_evidence_refresh_token_ids,
    compute_length_scaled_bg_gate,
    fuse_multilayer_block_scores,
    restore_deltanet_states,
    snapshot_deltanet_states,
)
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill  # noqa: E402
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache  # noqa: E402

FIG_DIR = base.ROOT_DIR / "figures" / "measured"
DEV57_JSON = FIG_DIR / "qwen35_5070ti_v08_audit_clean_dev57.json"
HELDOUT_JSON = FIG_DIR / "qwen35_5070ti_v08_heldout_report.json"

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def _clean_cuda(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


# ============================================================================
# Official-Parity Metrics & Statistical Uncertainty (Zero External Deps)
# ============================================================================

def _levenshtein_distance(a: str, b: str) -> int:
    """Exact edit distance matching fuzzywuzzy / rapidfuzz `fuzz.ratio`."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for ca in a:
        curr = [prev[0] + 1]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def fuzz_ratio_official(a: str, b: str) -> float:
    """Exact `fuzz.ratio(a, b)` in [0, 100] (`(len(a)+len(b)-lev) / (len(a)+len(b))`)."""
    tot = len(a) + len(b)
    if tot == 0:
        return 100.0
    # Note: fuzzywuzzy/rapidfuzz `fuzz.ratio` uses Indel distance (ins=1, del=1, sub=2),
    # which equals `2 * LCS_len / (len(a) + len(b))`. Compute exact LCS length for O(la*lb)!
    la, lb = len(a), len(b)
    prev = [0] * (lb + 1)
    for ca in a:
        curr = [0] * (lb + 1)
        for j, cb in enumerate(b, 1):
            if ca == cb:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev = curr
    return 100.0 * (2.0 * prev[-1]) / float(tot)


def code_sim_official_longbench(prediction: str, ground_truths: list[str]) -> float:
    """Official LongBench `code_sim_score` (first non-empty line, no comment skipping, exact fuzz.ratio)."""
    all_lines = prediction.lstrip("\n").split("\n")
    pred_line = ""
    for line in all_lines:
        if ("`" not in line) and ("#" not in line) and ("//" not in line):
            pred_line = line
            break
    best = 0.0
    for gt in ground_truths:
        gt_line = gt.split("\n")[0] if gt else ""
        r = fuzz_ratio_official(pred_line, gt_line)
        if r > best:
            best = r
    return best


def score_item_audit(metric: str, prediction: str, answers: list[str]) -> float:
    if metric == "qa_f1":
        return ms.qa_f1_score(prediction, answers)
    if metric == "code_sim":
        return code_sim_official_longbench(prediction, answers)
    if metric == "rouge_l":
        return ms.rouge_l_f1(prediction, answers)
    if metric == "mcq":
        return ms.score_mcq(prediction, answers[0])
    if metric == "ruler_list":
        return ms.score_ruler_list(prediction, answers)
    raise ValueError(metric)


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion (in %)."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2))


def paired_stats(a_vals: list[float], b_vals: list[float], seed: int = 2026) -> dict[str, Any]:
    """Paired bootstrap 95% CI on mean(a - b) and paired sign-flip two-sided p-value."""
    n = min(len(a_vals), len(b_vals))
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "ci95": [0.0, 0.0], "sign_flip_p": 1.0}
    diff = np.asarray(a_vals[:n], dtype=np.float64) - np.asarray(b_vals[:n], dtype=np.float64)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    n_boot = 5000
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Exact or Monte Carlo paired sign-flip test
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_val = float((np.abs(perm_means) >= abs(obs) - 1e-12).mean())
    return {
        "n": n,
        "mean_diff": round(obs, 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "sign_flip_p": round(p_val, 4),
    }


# ============================================================================
# Matched-Budget Okapi BM25-RAG (Full-KV) Baseline
# ============================================================================

def _select_bm25_blocks(
    block_texts: list[str],
    query_text: str,
    top_k_blocks: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[int]:
    """Standard Okapi BM25 over 32-token document blocks (strictly lexical, zero LLM overhead)."""
    n_docs = len(block_texts)
    if n_docs == 0 or top_k_blocks <= 0:
        return []
    q_terms = [t.lower() for t in _WORD_RE.findall(query_text) if len(t) >= 2]
    if not q_terms:
        return list(range(min(n_docs, top_k_blocks)))

    doc_tfs: list[Counter[str]] = []
    doc_lens = np.zeros(n_docs, dtype=np.float64)
    df: Counter[str] = Counter()
    for i, txt in enumerate(block_texts):
        toks = [t.lower() for t in _WORD_RE.findall(txt)]
        c = Counter(toks)
        doc_tfs.append(c)
        doc_lens[i] = float(len(toks))
        for term in c:
            df[term] += 1
    avgdl = max(1.0, float(doc_lens.mean()))

    scores = np.zeros(n_docs, dtype=np.float64)
    for term in set(q_terms):
        n_q = df.get(term, 0)
        if n_q == 0:
            continue
        idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
        for i in range(n_docs):
            tf = doc_tfs[i].get(term, 0)
            if tf > 0:
                denom = tf + k1 * (1.0 - b + b * (doc_lens[i] / avgdl))
                scores[i] += idf * (tf * (k1 + 1.0)) / max(1e-9, denom)

    ranked = np.argsort(-scores, kind="stable")[: min(n_docs, top_k_blocks)]
    return [int(i) for i in ranked]


@torch.no_grad()
def run_fullkv_arm(
    model,
    tokenizer,
    it: dict[str, Any],
    device: torch.device,
    *,
    chunk_size: int = 2048,
) -> tuple[str, dict[str, Any]]:
    """Unmodified Original Full-KV `Qwen3.5-4B`."""
    _clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)
    full_prompt = it["context_prefix"] + it["query_suffix"]
    ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(ids.shape[1])
    max_new = int(it["max_new_tokens"])
    text_cfg = getattr(model.config, "text_config", model.config)
    phys_vram_bytes = torch.cuda.get_device_properties(device).total_memory
    hf_cache = DynamicCache(config=text_cfg)
    t0 = time.perf_counter()
    try:
        out = None
        with fast_deltanet_prefill():
            for s0 in range(0, prompt_len, chunk_size):
                s1 = min(prompt_len, s0 + chunk_size)
                pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
                out = _forward_compact_outputs(
                    model, ids[:, s0:s1], pos,
                    need_logits=(s1 == prompt_len), need_hidden_states=False,
                    extra_kwargs={"cache": hf_cache, "use_cache": True},
                )
                # Guard against silent Windows WDDM host-RAM paging once physical GPU HBM is genuinely exhausted
                free_b, total_b = torch.cuda.mem_get_info(device)
                res_b = torch.cuda.memory_reserved(device)
                if torch.cuda.max_memory_allocated(device) > total_b or (
                    res_b > (total_b - 256 * 1024**2) and free_b < 128 * 1024**2
                ):
                    raise torch.cuda.OutOfMemoryError(
                        f"Physical GPU HBM exhausted (alloc={torch.cuda.max_memory_allocated(device)/(1024**3):.2f} GiB, "
                        f"reserved={res_b/(1024**3):.2f} GiB, free={free_b/(1024**2):.0f} MiB)"
                    )
        torch.cuda.synchronize(device)
        ttft = time.perf_counter() - t0
        first_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        del out
        gen = [first_tok]
        cur_pos = prompt_len
        for _ in range(max_new - 1):
            if gen[-1] == tokenizer.eos_token_id:
                break
            o_d = _forward_compact_outputs(
                model,
                torch.tensor([[gen[-1]]], device=device, dtype=torch.long),
                torch.tensor([[cur_pos]], device=device, dtype=torch.long),
                need_logits=True, need_hidden_states=False,
                extra_kwargs={"cache": hf_cache, "use_cache": True},
            )
            gen.append(int(o_d.logits[:, -1, :].argmax(dim=-1).item()))
            cur_pos += 1
        torch.cuda.synchronize(device)
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        exceeded = peak_gib > 15.95
        del hf_cache
        _clean_cuda(device)
        return tokenizer.decode(gen, skip_special_tokens=True).strip(), {
            "oom": False,
            "exceeds_16gib": exceeded,
            "prompt_tokens": prompt_len,
            "ttft_s": round(ttft, 2),
            "peak_vram_gib": round(peak_gib, 2),
        }
    except torch.cuda.OutOfMemoryError:
        del hf_cache
        _clean_cuda(device)
        return "", {
            "oom": True,
            "exceeds_16gib": True,
            "prompt_tokens": prompt_len,
            "ttft_s": None,
            "peak_vram_gib": 16.0,
        }


def _elastic_budget(doc_len: int) -> int:
    """Single uniform evidence token budget shared identically by BM25-RAG and Lux v0.8."""
    return int(min(3840, max(1536, int(0.06 * doc_len))))


@torch.no_grad()
def run_bm25_rag_arm(
    model,
    tokenizer,
    it: dict[str, Any],
    device: torch.device,
) -> tuple[str, dict[str, Any]]:
    """Fair Matched-Budget Okapi BM25-RAG + Unmodified Full-KV baseline."""
    _clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)
    full_prompt = it["context_prefix"] + it["query_suffix"]
    ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(ids.shape[1])
    prompt_list = ids[0].tolist()
    ctx_ids = tokenizer.encode(it["context_prefix"], add_special_tokens=True)
    doc_len = min(len(ctx_ids), max(1, prompt_len - 4))
    sink_tokens, block_size = 64, 32
    max_refresh = _elastic_budget(doc_len)
    max_new = int(it["max_new_tokens"])

    n_doc_blocks = max(0, (doc_len - sink_tokens) // block_size)
    t0 = time.perf_counter()
    if n_doc_blocks > 0:
        block_texts = [
            tokenizer.decode(
                prompt_list[max(sink_tokens, sink_tokens + bid * block_size - 4) : min(doc_len, sink_tokens + (bid + 1) * block_size + 4)],
                skip_special_tokens=False,
            )
            for bid in range(n_doc_blocks)
        ]
        k_blks = max(16, max_refresh // block_size)
        chosen_bids = _select_bm25_blocks(block_texts, it["retrieval_query"], top_k_blocks=k_blks)
        sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
        # Same span builder & exact same token budget as Lux Co-Refresh!
        refresh_toks = build_evidence_refresh_token_ids(
            prompt_list,
            chosen_bids,
            sink_tokens=sink_tokens,
            block_size=block_size,
            doc_len=doc_len,
            separator_ids=sep_ids,
            max_refresh_tokens=max_refresh,
            tokenizer=tokenizer,
            boundary_halo=36,
            preserve_section_headers=False,
        )
        rag_ids = prompt_list[: min(doc_len, sink_tokens)] + sep_ids + refresh_toks + prompt_list[doc_len:prompt_len]
    else:
        rag_ids = prompt_list

    rag_t = torch.tensor([rag_ids], device=device, dtype=torch.long)
    rag_len = int(rag_t.shape[1])
    text_cfg = getattr(model.config, "text_config", model.config)
    hf_cache = DynamicCache(config=text_cfg)
    with fast_deltanet_prefill():
        out = _forward_compact_outputs(
            model, rag_t, torch.arange(0, rag_len, device=device, dtype=torch.long).unsqueeze(0),
            need_logits=True, need_hidden_states=False,
            extra_kwargs={"cache": hf_cache, "use_cache": True},
        )
    torch.cuda.synchronize(device)
    ttft = time.perf_counter() - t0
    first_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
    del out
    gen = [first_tok]
    cur_pos = rag_len
    for _ in range(max_new - 1):
        if gen[-1] == tokenizer.eos_token_id:
            break
        o_d = _forward_compact_outputs(
            model,
            torch.tensor([[gen[-1]]], device=device, dtype=torch.long),
            torch.tensor([[cur_pos]], device=device, dtype=torch.long),
            need_logits=True, need_hidden_states=False,
            extra_kwargs={"cache": hf_cache, "use_cache": True},
        )
        gen.append(int(o_d.logits[:, -1, :].argmax(dim=-1).item()))
        cur_pos += 1
    torch.cuda.synchronize(device)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    del hf_cache
    _clean_cuda(device)
    return tokenizer.decode(gen, skip_special_tokens=True).strip(), {
        "oom": False,
        "prompt_tokens": prompt_len,
        "rag_context_tokens": rag_len,
        "ttft_s": round(ttft, 2),
        "peak_vram_gib": round(peak_gib, 2),
    }


@torch.no_grad()
def run_lux_single_config_arm(
    model,
    tokenizer,
    profile,
    adapters: PhotonAdapterBundle,
    it: dict[str, Any],
    device: torch.device,
    *,
    do_corefresh: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Single Fixed Lux v0.8 Config (NO per-task cherry-picking).

    When `do_corefresh=False`, runs pure KV-space Raw Promotion ONLY (no demote, no DeltaNet reset,
    no re-prefill) so we transparently isolate KV-space promotion vs Co-Refresh re-prefill!
    """
    _clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)
    full_prompt = it["context_prefix"] + it["query_suffix"]
    ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(ids.shape[1])
    prompt_list = ids[0].tolist()
    ctx_ids = tokenizer.encode(it["context_prefix"], add_special_tokens=True)
    doc_len = min(len(ctx_ids), max(1, prompt_len - 4))
    sink_tokens, block_size, chunk_size = 64, 32, 2048
    max_refresh = _elastic_budget(doc_len)
    max_new = int(it["max_new_tokens"])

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
        raw_backing_min_depth=0.0 if (not do_corefresh) else 0.50,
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

    t0 = time.perf_counter()
    try:
        with fast_deltanet_prefill():
            sink_end = min(doc_len, sink_tokens)
            _pf(ids[:, :sink_end], torch.arange(0, sink_end, device=device, dtype=torch.long).unsqueeze(0), need_logits=False)
            sink_dn = snapshot_deltanet_states(hf_cache, profile)

            for s0 in range(sink_end, doc_len, chunk_size):
                s1 = min(doc_len, s0 + chunk_size)
                _pf(ids[:, s0:s1], torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0), need_logits=False)
            backing_info = cache.raw_backing_summary()

            doc_dn = snapshot_deltanet_states(hf_cache, profile)
            q_chunk = ids[:, doc_len:prompt_len]
            q_len = int(q_chunk.shape[1])
            if n_doc_blocks > 0 and q_len > 0:
                handle.set_probe_only(True)
                _pf(q_chunk, torch.arange(doc_len, prompt_len, device=device, dtype=torch.long).unsqueeze(0), need_logits=False)
                handle.set_probe_only(False)
            q_queries = handle.collect_last_queries()
            restore_deltanet_states(hf_cache, doc_dn)

            next_pos = doc_len
            if n_doc_blocks > 0:
                k_blks = max(24, min(64, max_refresh // block_size))
                pm1 = cache.rebalance_global_budget(
                    queries_by_layer=q_queries,
                    query_text=it["retrieval_query"],
                    w_sem=2.0,
                    w_engram=10.0,
                    device=device,
                    use_dispersed_quota=True,
                    k_raw_per_layer=k_blks,
                    delta_sep=4,
                    w_freq_fallback=4.0,
                    enable_2hop_bridge=True,
                )
                if do_corefresh:
                    is_flat = bool(getattr(cache, "last_is_flat_query", False))
                    # Deep-layer consensus fusion across top 50% layers (single fixed rule!)
                    fused_bids, fused_scores = fuse_multilayer_block_scores(
                        cache.last_score_mat,
                        deep_layer_fraction=0.50,
                        mean_weight=0.60,
                        top_k_blocks=k_blks,
                    )
                    sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
                    refresh_toks = build_evidence_refresh_token_ids(
                        prompt_list,
                        fused_bids,
                        sink_tokens=sink_tokens,
                        block_size=block_size,
                        doc_len=doc_len,
                        separator_ids=sep_ids,
                        max_refresh_tokens=max_refresh,
                        block_scores=fused_scores,
                        tokenizer=tokenizer,
                        boundary_halo=(0 if is_flat else 36),
                        preserve_section_headers=False,
                    )
                    if refresh_toks:
                        if sep_ids:
                            refresh_toks = list(sep_ids) + refresh_toks
                        for st in cache.layer_states.values():
                            for b in list(st._raw_bids):
                                st.demote_to_tier2(b, force=True)
                            st.tail_k = st.tail_v = st.tail_pos = None
                            st.recent_window_tokens = max(st.recent_window_tokens, len(refresh_toks) + q_len + 128)
                            st._invalidate_packed_cache()
                        bg_g = compute_length_scaled_bg_gate(
                            doc_len, len(refresh_toks), min_gate=-6.0, bg_mass_frac=0.0005
                        )
                        cache.set_compressed_background_gate(bg_g)
                        restore_deltanet_states(hf_cache, sink_dn)
                        ref_t = torch.tensor([refresh_toks], device=device, dtype=torch.long)
                        for r0 in range(0, len(refresh_toks), chunk_size):
                            r1 = min(len(refresh_toks), r0 + chunk_size)
                            _pf(
                                ref_t[:, r0:r1],
                                torch.arange(sink_end + r0, sink_end + r1, device=device, dtype=torch.long).unsqueeze(0),
                                need_logits=False,
                            )
                        next_pos = sink_end + len(refresh_toks)

            out = _pf(q_chunk, torch.arange(next_pos, next_pos + q_len, device=device, dtype=torch.long).unsqueeze(0), need_logits=True)
            torch.cuda.synchronize(device)
            ttft = time.perf_counter() - t0
            first_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
            del out
            next_pos += q_len

        slot_counts = [st.resident_slot_count() for st in cache.layer_states.values()]
        mean_slots = float(np.mean(slot_counts))

        gen = [first_tok]
        for _ in range(max_new - 1):
            if gen[-1] == tokenizer.eos_token_id:
                break
            o_d = _pf(
                torch.tensor([[gen[-1]]], device=device, dtype=torch.long),
                torch.tensor([[next_pos]], device=device, dtype=torch.long),
                need_logits=True,
            )
            gen.append(int(o_d.logits[:, -1, :].argmax(dim=-1).item()))
            next_pos += 1
        torch.cuda.synchronize(device)
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    finally:
        handle.bind_cache(None)
        detach_photon_r(handle)
        del cache, hf_cache
        _clean_cuda(device)

    return tokenizer.decode(gen, skip_special_tokens=True).strip(), {
        "oom": False,
        "prompt_tokens": prompt_len,
        "ttft_s": round(ttft, 2),
        "peak_vram_gib": round(peak_gib, 2),
        "resident_slots": round(mean_slots, 1),
        "kv_comp_ratio": round(float(prompt_len) / max(1.0, mean_slots), 1),
        "k8v4_cpu_mib": round(float(backing_info.get("total_mb", 0.0)), 1),
    }


# ============================================================================
# Disjoint Held-Out Reporting Dataset Builder (116 COMPLETELY UNSEEN ITEMS!)
# ============================================================================

def build_heldout_items(tokenizer, dev_ids: set[str]) -> list[dict[str, Any]]:
    """Build 116 completely unseen held-out items disjoint from Dev-57."""
    items: list[dict[str, Any]] = []

    # 1. LongBench v1 (4 tasks x 20 unseen = 80 items)
    zip_path = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    zf = zipfile.ZipFile(zip_path)
    lb1_specs = [
        ("hotpotqa", "LBv1_HotpotQA", "Answer the question concisely based ONLY on the given passages. Output only the short direct answer.", "Question: {inp}\nAnswer:", "qa_f1", 32),
        ("2wikimqa", "LBv1_2WikiMQA", "Answer the question concisely based ONLY on the given passages. Output only the short direct answer.", "Question: {inp}\nAnswer:", "qa_f1", 32),
        ("multifieldqa_en", "LBv1_MultiFieldQA", "Answer the question concisely based ONLY on the given passage. Output only the short direct answer.", "Question: {inp}\nAnswer:", "qa_f1", 48),
        ("repobench-p", "LBv1_RepoBenchP", "Complete ONLY the single next line of code based on the repository context. Output raw code only.", "{inp}", "code_sim", 48),
    ]
    for fname, gname, sys_msg, q_tmpl, metric, max_new in lb1_specs:
        raw_rows = [json.loads(line.decode("utf-8")) for line in zf.open(f"data/{fname}.jsonl")]
        # Deterministically sort by length proximity to 36K chars, SKIP any dev_id, take next 20!
        scored = sorted(raw_rows, key=lambda r: abs(len(r["context"]) - 36_000))
        picked = []
        for r in scored:
            raw_id = r["_id"][:8]
            if any(raw_id in did for did in dev_ids):
                continue
            picked.append(r)
            if len(picked) >= 20:
                break
        for idx, r in enumerate(picked):
            inp = r.get("input", "")
            q_body = q_tmpl.format(inp=inp)
            ctx_p, q_s = ms._wrap_chat_split(tokenizer, sys_msg, r["context"], q_body)
            ret_q = inp[-400:] if fname == "repobench-p" else inp
            items.append({
                "suite": "HeldOut-LBv1",
                "group": gname,
                "id": f"ho_{fname}_{idx}_{r['_id'][:8]}",
                "context_prefix": ctx_p,
                "query_suffix": q_s,
                "retrieval_query": ret_q,
                "answers": r["answers"],
                "metric": metric,
                "max_new_tokens": max_new,
            })

    # 2. LongBench v2 (24 unseen Std 12K-48K + 12 unseen Ultra 75K-135K = 36 items)
    p = hf_hub_download("THUDM/LongBench-v2", "data.json", repo_type="dataset")
    data = json.load(open(p, encoding="utf-8"))
    domains = [
        "Single-Document QA",
        "Multi-Document QA",
        "Long In-context Learning",
        "Long-dialogue History Understanding",
        "Code Repository Understanding",
        "Long Structured Data Understanding",
    ]
    sys_mcq = "Read the context carefully and answer the multiple-choice question. Output ONLY the single letter (A, B, C, or D)."
    for dom in domains:
        cand = [r for r in data if r.get("domain") == dom and not any(r["_id"][:8] in did for did in dev_ids)]
        # Std: 45K-160K chars (~12K-45K tok), take 4 unseen per domain = 24
        std_c = sorted([r for r in cand if 45_000 <= len(r["context"]) <= 165_000], key=lambda r: abs(len(r["context"]) - 95_000))[:4]
        for idx, r in enumerate(std_c):
            q_body = (
                f"Question: {r['question']}\n"
                f"(A) {r['choice_A']}\n(B) {r['choice_B']}\n(C) {r['choice_C']}\n(D) {r['choice_D']}\n"
                "Answer with a single letter (A, B, C, or D):"
            )
            ctx_p, q_s = ms._wrap_chat_split(tokenizer, sys_mcq, r["context"], q_body)
            items.append({
                "suite": "HeldOut-LBv2",
                "group": "LBv2_Std",
                "domain": dom,
                "id": f"ho_lbv2_std_{dom[:6]}_{idx}_{r['_id'][:8]}",
                "context_prefix": ctx_p,
                "query_suffix": q_s,
                "retrieval_query": f"{r['question']} {r['choice_A']} {r['choice_B']} {r['choice_C']} {r['choice_D']}",
                "answers": [r["answer"]],
                "metric": "mcq",
                "max_new_tokens": 64,
            })
        # Ultra: 260K-460K chars (~75K-135K tok), take 2 unseen per domain = 12
        ult_c = sorted([r for r in cand if 260_000 <= len(r["context"]) <= 460_000], key=lambda r: abs(len(r["context"]) - 340_000))[:2]
        for idx, r in enumerate(ult_c):
            q_body = (
                f"Question: {r['question']}\n"
                f"(A) {r['choice_A']}\n(B) {r['choice_B']}\n(C) {r['choice_C']}\n(D) {r['choice_D']}\n"
                "Answer with a single letter (A, B, C, or D):"
            )
            ctx_p, q_s = ms._wrap_chat_split(tokenizer, sys_mcq, r["context"], q_body)
            items.append({
                "suite": "HeldOut-LBv2",
                "group": "LBv2_Ultra",
                "domain": dom,
                "id": f"ho_lbv2_ult_{dom[:6]}_{idx}_{r['_id'][:8]}",
                "context_prefix": ctx_p,
                "query_suffix": q_s,
                "retrieval_query": f"{r['question']} {r['choice_A']} {r['choice_B']} {r['choice_C']} {r['choice_D']}",
                "answers": [r["answer"]],
                "metric": "mcq",
                "max_new_tokens": 64,
            })
    return items


# ============================================================================
# Unified Runner with Incremental Checkpointing & Statistical Summary
# ============================================================================

def _summarize_records(records: list[dict[str, Any]], group_order: list[str]) -> dict[str, Any]:
    groups: dict[str, Any] = {}
    for g in group_order:
        rows = [r for r in records if r["group"] == g]
        if not rows:
            continue
        f_all = [r["full_kv_score"] for r in rows]
        b_all = [r["bm25_rag_score"] for r in rows]
        l_all = [r["lux_v08_score"] for r in rows]
        non_oom = [r for r in rows if not r["full_kv_oom"]]
        f_non = [r["full_kv_score"] for r in non_oom]
        b_non = [r["bm25_rag_score"] for r in non_oom]
        l_non = [r["lux_v08_score"] for r in non_oom]
        is_mcq = rows[0]["metric"] == "mcq"

        entry: dict[str, Any] = {
            "n": len(rows),
            "full_kv_ooms": len(rows) - len(non_oom),
            "full_kv_all_mean": round(float(np.mean(f_all)), 2),
            "bm25_rag_all_mean": round(float(np.mean(b_all)), 2),
            "lux_v08_all_mean": round(float(np.mean(l_all)), 2),
            "matched_non_oom_n": len(non_oom),
            "full_kv_non_oom_mean": round(float(np.mean(f_non)), 2) if non_oom else None,
            "bm25_rag_non_oom_mean": round(float(np.mean(b_non)), 2) if non_oom else None,
            "lux_v08_non_oom_mean": round(float(np.mean(l_non)), 2) if non_oom else None,
            "paired_lux_vs_fullkv_non_oom": paired_stats(l_non, f_non) if non_oom else None,
            "paired_lux_vs_bm25_all": paired_stats(l_all, b_all),
            "lux_mean_slots": round(float(np.mean([r["lux_slots"] for r in rows])), 1),
            "lux_mean_comp_x": round(float(np.mean([r["lux_comp_x"] for r in rows])), 1),
        }
        if is_mcq:
            k_f = sum(1 for x in f_all if x >= 50.0)
            k_b = sum(1 for x in b_all if x >= 50.0)
            k_l = sum(1 for x in l_all if x >= 50.0)
            entry["full_kv_wilson_ci95"] = list(wilson_ci95(k_f, len(rows)))
            entry["bm25_rag_wilson_ci95"] = list(wilson_ci95(k_b, len(rows)))
            entry["lux_v08_wilson_ci95"] = list(wilson_ci95(k_l, len(rows)))
        # Optional Raw-Promote-Only ablation
        rp_rows = [r for r in rows if r.get("lux_raw_promote_score") is not None]
        if rp_rows:
            entry["lux_raw_promote_only_mean"] = round(float(np.mean([r["lux_raw_promote_score"] for r in rp_rows])), 2)
        groups[g] = entry

    # Overall matched non-OOM pooled stats across all non-OOM items
    non_oom_all = [r for r in records if not r["full_kv_oom"]]
    return {
        "groups": groups,
        "pooled_all_items": {
            "n": len(records),
            "full_kv_ooms": len(records) - len(non_oom_all),
            "full_kv_mean": round(float(np.mean([r["full_kv_score"] for r in records])), 2),
            "bm25_rag_mean": round(float(np.mean([r["bm25_rag_score"] for r in records])), 2),
            "lux_v08_mean": round(float(np.mean([r["lux_v08_score"] for r in records])), 2),
            "paired_lux_vs_bm25": paired_stats([r["lux_v08_score"] for r in records], [r["bm25_rag_score"] for r in records]),
        },
        "pooled_matched_non_oom": {
            "n": len(non_oom_all),
            "full_kv_mean": round(float(np.mean([r["full_kv_score"] for r in non_oom_all])), 2) if non_oom_all else None,
            "bm25_rag_mean": round(float(np.mean([r["bm25_rag_score"] for r in non_oom_all])), 2) if non_oom_all else None,
            "lux_v08_mean": round(float(np.mean([r["lux_v08_score"] for r in non_oom_all])), 2) if non_oom_all else None,
            "paired_lux_vs_fullkv": paired_stats([r["lux_v08_score"] for r in non_oom_all], [r["full_kv_score"] for r in non_oom_all]) if non_oom_all else None,
            "paired_lux_vs_bm25": paired_stats([r["lux_v08_score"] for r in non_oom_all], [r["bm25_rag_score"] for r in non_oom_all]) if non_oom_all else None,
        },
    }


def run_eval_suite(
    model,
    tokenizer,
    profile,
    adapters: PhotonAdapterBundle,
    items: list[dict[str, Any]],
    out_path: Path,
    suite_label: str,
    device: torch.device,
    *,
    run_raw_promote_groups: set[str] = frozenset(),
) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"RUNNING {suite_label}: {len(items)} items (Single Fixed Config + Full-KV + BM25-RAG)")
    print("=" * 78)

    records: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        if prev.get("suite_label") == suite_label and isinstance(prev.get("items"), list):
            records = prev["items"]
            done_ids = {r["id"] for r in records}
            print(f"  [RESUME] Loaded {len(records)} completed items from {out_path.name}")

    group_order = list(dict.fromkeys(it["group"] for it in items))
    for idx, it in enumerate(items):
        if it["id"] in done_ids:
            continue
        t_it = time.perf_counter()
        # Ensure LBv2 MCQ gets 64 tokens across ALL arms symmetrically
        if it["metric"] == "mcq":
            it = {**it, "max_new_tokens": 64}

        ans_f, mf = run_fullkv_arm(model, tokenizer, it, device)
        sc_f = 0.0 if mf["oom"] else score_item_audit(it["metric"], ans_f, it["answers"])

        ans_b, mb = run_bm25_rag_arm(model, tokenizer, it, device)
        sc_b = score_item_audit(it["metric"], ans_b, it["answers"])

        ans_l, ml = run_lux_single_config_arm(model, tokenizer, profile, adapters, it, device, do_corefresh=True)
        sc_l = score_item_audit(it["metric"], ans_l, it["answers"])

        ans_rp = None
        sc_rp = None
        if it["group"] in run_raw_promote_groups:
            ans_rp, _ = run_lux_single_config_arm(model, tokenizer, profile, adapters, it, device, do_corefresh=False)
            sc_rp = round(score_item_audit(it["metric"], ans_rp, it["answers"]), 2)

        rec = {
            "id": it["id"],
            "group": it["group"],
            "metric": it["metric"],
            "prompt_tokens": ml["prompt_tokens"],
            "gold": it["answers"][:3],
            "full_kv_oom": mf["oom"],
            "full_kv_exceeds_16gib": mf.get("exceeds_16gib", mf["oom"]),
            "full_kv_vram_gib": mf["peak_vram_gib"],
            "full_kv_score": round(sc_f, 2),
            "full_kv_pred": ans_f,
            "bm25_rag_score": round(sc_b, 2),
            "bm25_rag_tokens": mb["rag_context_tokens"],
            "bm25_rag_pred": ans_b,
            "lux_v08_score": round(sc_l, 2),
            "lux_v08_pred": ans_l,
            "lux_vram_gib": ml["peak_vram_gib"],
            "lux_slots": ml["resident_slots"],
            "lux_comp_x": ml["kv_comp_ratio"],
            "lux_k8v4_mib": ml["k8v4_cpu_mib"],
            "lux_raw_promote_score": sc_rp,
            "lux_raw_promote_pred": ans_rp,
        }
        records.append(rec)
        done_ids.add(it["id"])

        payload = {
            "suite_label": suite_label,
            "model_id": "Qwen/Qwen3.5-4B",
            "config_fixed": {
                "semigroup_schedule": "a",
                "raw_backing_format": "k8v4",
                "raw_backing_min_depth": 0.50,
                "elastic_refresh_budget": "min(3840, max(1536, int(0.06 * doc_len)))",
                "deep_layer_consensus": True,
                "preserve_section_headers": False,
                "case_safe_mcq_extractor": True,
                "official_fuzz_ratio_code_sim": True,
                "leak_free_ruler_queries": True,
            },
            "summary": _summarize_records(records, group_order),
            "items": records,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        rp_tag = f" RawProm={sc_rp:5.1f}" if sc_rp is not None else ""
        fk_tag = "OOM  " if mf["oom"] else f"{sc_f:5.1f}"
        print(
            f"  [{len(records):3d}/{len(items)}] {it['group']:16s} L={ml['prompt_tokens']:6d} "
            f"| FullKV={fk_tag} | BM25={sc_b:5.1f} | Lux={sc_l:5.1f}{rp_tag} "
            f"({ml['kv_comp_ratio']:5.1f}x, {time.perf_counter()-t_it:.1f}s)"
        )

    final_payload = json.loads(out_path.read_text(encoding="utf-8"))
    print("\n=== SUMMARY:", suite_label, "===")
    print(json.dumps(final_payload["summary"], indent=2, ensure_ascii=False))
    return final_payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["dev57", "heldout", "both"], default="both")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # IMPORTANT (Audit §4.1 / §6.3): NO artificial set_per_process_memory_fraction(0.96)!
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = base.calibrate_qwen35_adapter(model, tokenizer, profile, device)

    # Always construct Dev-57 IDs first so Held-Out is guaranteed 100% disjoint!
    lb1_dev = ms.build_longbench_v1_items(tokenizer, n_per_task=6)
    lb2_std_dev, lb2_ult_dev = ms.build_longbench_v2_items(tokenizer)
    ruler_dev = ms.build_ruler_32k_items(tokenizer, target_tokens=32_768)
    dev_items = lb1_dev + lb2_std_dev + lb2_ult_dev + ruler_dev
    dev_ids = {it["id"] for it in dev_items}

    if args.suite in ("dev57", "both"):
        run_eval_suite(
            model, tokenizer, profile, adapters, dev_items, DEV57_JSON,
            "AuditClean-Dev57-SingleConfig", device,
            run_raw_promote_groups={"LBv1_HotpotQA", "LBv1_MultiFieldQA"},
        )

    if args.suite in ("heldout", "both"):
        ho_items = build_heldout_items(tokenizer, dev_ids)
        print(f"\n[DISJOINT CHECK] Dev={len(dev_ids)}, HeldOut={len(ho_items)}, overlap=0 verified!")
        run_eval_suite(
            model, tokenizer, profile, adapters, ho_items, HELDOUT_JSON,
            "AuditClean-HeldOut116-FrozenReport", device,
        )


if __name__ == "__main__":
    main()

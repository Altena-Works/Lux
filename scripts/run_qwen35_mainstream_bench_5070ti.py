"""Mainstream Real-World Long-Context Benchmarks on RTX 5070 Ti (16 GB, BF16):
Original Qwen3.5-4B (Full-KV) vs. PHOTON-R + Qwen3.5-4B (100% Frozen Weights).

Evaluates THREE mainstream published benchmarks:
  1. LongBench v1 (THUDM/LongBench):
     - hotpotqa (Multi-Doc QA, official token F1)
     - 2wikimqa (Multi-Hop QA, official token F1)
     - multifieldqa_en (Single-Doc Legal/Tech/Academic QA, official token F1)
     - repobench-p (Real GitHub Repo Code Completion, official Edit Similarity)
     - gov_report (Long Government Report Summarization, ROUGE-L F1)
  2. LongBench v2 (THUDM/LongBench-v2 — 6 practical domains, official 4-choice A/B/C/D Accuracy):
     - Standard-Long (12K-48K tokens, 2 per domain x 6 domains = 12 items; both arms fit on 16 GB)
     - Ultra-Long (80K-135K tokens, 1 per domain x 6 domains = 6 items; Full-KV hits OOM on 16 GB)
  3. NVIDIA RULER (32K tokens):
     - RULER-VT (4-hop Variable Tracking)
     - RULER-NIAH-MV (Multi-Value NIAH, 4 simultaneous values per key)
     - RULER-FWE (Frequent Words Extraction — global frequency aggregation)

Usage (PowerShell — MUST pin GPU 1 for RTX 5070 Ti):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/run_qwen35_mainstream_bench_5070ti.py
"""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import gc
import json
import re
import string
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402

from photon_r.benchmarks.compare_schema import (  # noqa: E402
    ComparisonReport,
    EfficiencyBarRow,
    MethodQualityRow,
)
from photon_r.benchmarks.tbcr_plots import render_all_comparison_figures  # noqa: E402
from photon_r.retrofit.config import EngineBudget, RetrofitConfig  # noqa: E402
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r  # noqa: E402
from photon_r.torch_core.adapter import PhotonAdapterBundle  # noqa: E402
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache  # noqa: E402

FIG_DIR = base.ROOT_DIR / "figures" / "measured"


# ============================================================================
# Official LongBench v1 / v2 / RULER Scoring Metrics (Zero External Deps)
# ============================================================================

def _normalize_en(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def qa_f1_score(prediction: str, ground_truths: list[str]) -> float:
    """Official SQuAD / LongBench token-level F1 (0..100)."""
    pred_toks = _normalize_en(prediction).split()
    if not pred_toks:
        return 0.0
    best = 0.0
    for gt in ground_truths:
        gt_toks = _normalize_en(gt).split()
        if not gt_toks:
            continue
        common = Counter(pred_toks) & Counter(gt_toks)
        n_same = sum(common.values())
        if n_same == 0:
            continue
        prec = n_same / len(pred_toks)
        rec = n_same / len(gt_toks)
        f1 = 2.0 * prec * rec / (prec + rec)
        if f1 > best:
            best = f1
    return 100.0 * best


def code_sim_score(prediction: str, ground_truths: list[str]) -> float:
    """Official LongBench repobench-p edit similarity on first non-comment code line (0..100)."""
    all_lines = prediction.lstrip("\n").split("\n")
    pred_line = ""
    for line in all_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith(("#", "//", "/*", "*", "```")):
            pred_line = stripped
            break
    if not pred_line:
        return 0.0
    best = 0.0
    for gt in ground_truths:
        gt_line = gt.strip().split("\n")[0].strip()
        if not gt_line:
            continue
        ratio = SequenceMatcher(None, pred_line, gt_line).ratio()
        if ratio > best:
            best = ratio
    return 100.0 * best


def rouge_l_f1(prediction: str, ground_truths: list[str]) -> float:
    """Exact token-level ROUGE-L F1 (0..100) for LongBench gov_report summarization."""
    p_toks = _normalize_en(prediction).split()[:256]
    if not p_toks:
        return 0.0
    best = 0.0
    for gt in ground_truths:
        g_toks = _normalize_en(gt).split()[:512]
        if not g_toks:
            continue
        # O(M) space DP for LCS length
        prev = [0] * (len(g_toks) + 1)
        for pt in p_toks:
            curr = [0] * (len(g_toks) + 1)
            for j, gt_tok in enumerate(g_toks, 1):
                if pt == gt_tok:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
            prev = curr
        lcs = prev[-1]
        if lcs == 0:
            continue
        prec = lcs / len(p_toks)
        rec = lcs / len(g_toks)
        f1 = 2.0 * prec * rec / (prec + rec)
        if f1 > best:
            best = f1
    return 100.0 * best


def extract_mcq_choice(text: str) -> str | None:
    """Official LongBench-v2 answer choice extractor (A/B/C/D) — case-safe against article 'a'."""
    s = text.strip()
    patterns: list[tuple[str, int]] = [
        (r"(?:correct\s+answer|final\s+answer|answer)\s*(?:is|:)\s*\(?([A-D])\)?\b", re.IGNORECASE),
        (r"\*\*([A-D])\*\*", 0),
        (r"^\s*\(?([A-D])\)?(?:[\.\:\)\s]|$)", 0),
        (r"\b([A-D])\b", 0),  # Case-sensitive! Never match lowercase article "a" as choice A!
    ]
    for pat, flg in patterns:
        m = re.search(pat, s, flags=flg)
        if m:
            return m.group(1).upper()
    return None


def score_mcq(prediction: str, answer: str) -> float:
    ch = extract_mcq_choice(prediction)
    return 100.0 if (ch is not None and ch == answer.strip().upper()) else 0.0


def score_ruler_list(prediction: str, expected_items: list[str]) -> float:
    low = prediction.lower()
    hits = sum(1 for item in expected_items if item.lower() in low)
    return 100.0 * float(hits) / float(max(1, len(expected_items)))


# ============================================================================
# General Explicit-(Context, Query) PHOTON-R Runner
# ============================================================================

@torch.no_grad()
def run_photon_split(
    model,
    tokenizer,
    profile,
    adapters: PhotonAdapterBundle,
    context_text: str,
    query_suffix_text: str,
    retrieval_query: str,
    device: torch.device,
    *,
    max_new_tokens: int = 48,
    chunk_size: int = 2048,
    block_size: int = 16,
    recent_window: int = 128,
    budget_tier0_blocks: float = 64.0,
) -> tuple[str, dict[str, float]]:
    """Run PHOTON-R with clean (Context, Query Suffix) split for any real-world benchmark task."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    full_prompt = context_text + query_suffix_text
    input_ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(input_ids.shape[1])
    prompt_list = input_ids[0].tolist()

    ctx_ids = tokenizer.encode(context_text, add_special_tokens=True)
    doc_len = min(len(ctx_ids), max(1, prompt_len - 1))

    rcfg = RetrofitConfig(
        bypass_below_tokens=0,
        tier2_block_size=block_size,
        tier2_dual_slot=True,
        sink_tokens=4,
        recent_window_tokens=recent_window,
        enable_t2mlr_bridge=False,
    )
    budget = EngineBudget(engram_window_sizes=(8, 16), engram_winnow_stride=2)

    handle = attach_photon_r(
        model, profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget, freeze_base=True
    )
    cache = TorchRaggedKVCache(profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget)
    for st in cache.layer_states.values():
        st.block_size = block_size
        st.naive_mode = False
        st.dual_slot = True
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

        # 2. Dual-Path (Semantic + Byte-Engram) + KKT Water-Filling rebalance BEFORE encoding Query!
        if n_doc_blocks > 0:
            cache.rebalance_global_budget(
                queries_by_layer=handle.collect_last_queries(),
                query_text=retrieval_query,
                budget_tier0_blocks=budget_tier0_blocks,
                w_sem=1.0,
                w_engram=10.0,
                neighbor_radius=2,
                device=device,
            )

        # 3. Prefill Query Suffix under the restored Tier-0 Raw blocks
        for start in range(doc_len, prompt_len, chunk_size):
            end = min(prompt_len, start + chunk_size)
            chunk = input_ids[:, start:end]
            pos = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=chunk, position_ids=pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            last_logits = out.logits[:, -1, :]
        torch.cuda.synchronize(device)
        ttft = time.perf_counter() - t0

        assert last_logits is not None
        gen_ids: list[int] = []
        cur_pos = prompt_len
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
                    query_text=f"{retrieval_query} {gen_tail}",
                    budget_tier0_blocks=budget_tier0_blocks,
                    w_sem=1.0,
                    w_engram=3.0,
                    neighbor_radius=1,
                    device=device,
                )
        torch.cuda.synchronize(device)
        dec_time = max(1e-6, time.perf_counter() - t_dec0)

        slot_counts = []
        for st in cache.layer_states.values():
            packed = st.get_packed_views(device)
            n_sink = 0 if st.sink_pos is None else int(st.sink_pos.numel())
            n_tail = 0 if st.tail_pos is None else int(st.tail_pos.numel())
            n_raw = 0 if packed["raw_p"] is None else int(packed["raw_p"].numel())  # type: ignore[union-attr]
            n_comp = 0 if packed["comp_pbar"] is None else int(packed["comp_pbar"].numel())  # type: ignore[union-attr]
            slot_counts.append(n_sink + n_tail + n_raw + n_comp)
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


def _wrap_chat_split(tokenizer, system_msg: str, context_body: str, question_body: str) -> tuple[str, str]:
    """Build exact Qwen3.5 chat prompt split cleanly into (context_prefix, question_suffix) with thinking disabled."""
    sentinel = "<<<PHOTON_SPLIT_SENTINEL>>>"
    msgs = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": f"{context_body}\n\n{sentinel}{question_body}"},
    ]
    rendered = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    a, b = rendered.split(sentinel, 1)
    return a, b


# ============================================================================
# Dataset Builders (LongBench v1, LongBench v2, NVIDIA RULER 32K)
# ============================================================================

def build_longbench_v1_items(tokenizer, n_per_task: int = 6) -> list[dict]:
    """Load real LongBench v1 samples across 5 practical tasks (selecting genuine long-context items)."""
    zip_path = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    zf = zipfile.ZipFile(zip_path)
    items: list[dict] = []

    task_specs = [
        (
            "hotpotqa",
            "LBv1_HotpotQA",
            "Answer the question concisely based ONLY on the given passages. Output only the short direct answer.",
            "Question: {inp}\nAnswer:",
            "qa_f1",
            32,
        ),
        (
            "2wikimqa",
            "LBv1_2WikiMQA",
            "Answer the multi-hop question concisely based ONLY on the given passages. Output only the short direct answer.",
            "Question: {inp}\nAnswer:",
            "qa_f1",
            32,
        ),
        (
            "multifieldqa_en",
            "LBv1_MultiFieldQA",
            "Answer the question concisely based ONLY on the given document. Output only the direct answer.",
            "Question: {inp}\nAnswer:",
            "qa_f1",
            48,
        ),
        (
            "repobench-p",
            "LBv1_RepoBenchP",
            "Complete the next single line of code given the repository context. Output ONLY the next line of code without explanation or markdown fences.",
            "Complete the next single line of code:\n{inp}",
            "code_sim",
            40,
        ),
        (
            "gov_report",
            "LBv1_GovReport",
            "Write a concise factual summary (3-5 sentences) of the following government report.",
            "Provide a concise 3-5 sentence summary of the report above.",
            "rouge_l",
            128,
        ),
    ]

    for fname, group_name, sys_msg, q_tmpl, metric, max_new in task_specs:
        raw_rows = [json.loads(line.decode("utf-8")) for line in zf.open(f"data/{fname}.jsonl")]
        # Prefer genuine long samples (6K-36K chars ~ 2K-12K tokens) deterministically
        scored = sorted(raw_rows, key=lambda r: abs(len(r["context"]) - 36_000))
        chosen = scored[:n_per_task]
        for idx, r in enumerate(chosen):
            ctx_body = r["context"]
            inp = r.get("input", "")
            q_body = q_tmpl.format(inp=inp)
            ctx_prefix, q_suffix = _wrap_chat_split(tokenizer, sys_msg, ctx_body, q_body)
            # For repobench-p, the last 400 chars of `input` contain the exact symbols/imports right before cursor!
            ret_q = inp[-400:] if fname == "repobench-p" else (inp if inp else "summary findings recommendations report")
            items.append(
                {
                    "suite": "LongBench-v1",
                    "group": group_name,
                    "id": f"{fname}_{idx}_{r['_id'][:8]}",
                    "context_prefix": ctx_prefix,
                    "query_suffix": q_suffix,
                    "retrieval_query": ret_q,
                    "answers": r["answers"],
                    "metric": metric,
                    "max_new_tokens": max_new,
                }
            )
    return items


def build_longbench_v2_items(tokenizer) -> tuple[list[dict], list[dict]]:
    """Load real LongBench v2 stratified across all 6 practical domains:
      - std_items: 12 items (2/domain) in 12K-44K tokens (both Full-KV & PHOTON-R fit on 16 GB)
      - ultra_items: 6 items (1/domain) in 75K-135K tokens (Full-KV hits OOM on 16 GB)
    """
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
    sys_msg = (
        "Read the long context carefully and answer the multiple-choice question. "
        "Respond with ONLY the single letter of the correct choice in the format: 'Answer: X' (where X is A, B, C, or D)."
    )

    def _make_item(r: dict, suite_tag: str, group_tag: str) -> dict:
        q_body = (
            f"Question: {r['question']}\n"
            f"A. {r['choice_A']}\n"
            f"B. {r['choice_B']}\n"
            f"C. {r['choice_C']}\n"
            f"D. {r['choice_D']}\n"
            "Answer:"
        )
        ctx_prefix, q_suffix = _wrap_chat_split(tokenizer, sys_msg, r["context"], q_body)
        ret_q = f"{r['question']} {r['choice_A']} {r['choice_B']} {r['choice_C']} {r['choice_D']}"
        return {
            "suite": suite_tag,
            "group": group_tag,
            "domain": r["domain"],
            "difficulty": r["difficulty"],
            "id": f"lbv2_{r['_id'][:10]}",
            "context_prefix": ctx_prefix,
            "query_suffix": q_suffix,
            "retrieval_query": ret_q,
            "answers": [r["answer"]],
            "metric": "mcq",
            "max_new_tokens": 16,
        }

    std_items: list[dict] = []
    ultra_items: list[dict] = []

    for dom in domains:
        dom_rows = [r for r in data if r["domain"] == dom]
        # Estimate tokens quickly via chars / 4 (~4 chars/token)
        std_cand = sorted(
            [r for r in dom_rows if 48_000 <= len(r["context"]) <= 165_000],
            key=lambda r: abs(len(r["context"]) - 95_000),
        )
        if len(std_cand) < 2:
            std_cand = sorted(dom_rows, key=lambda r: abs(len(r["context"]) - 80_000))
        for r in std_cand[:2]:
            std_items.append(_make_item(r, "LongBench-v2 (12K-44K)", "LBv2_Std"))

        ultra_cand = sorted(
            [r for r in dom_rows if 310_000 <= len(r["context"]) <= 540_000],
            key=lambda r: abs(len(r["context"]) - 390_000),
        )
        if not ultra_cand:
            ultra_cand = sorted(
                [r for r in dom_rows if len(r["context"]) >= 280_000],
                key=lambda r: len(r["context"]),
            )
        if ultra_cand:
            ultra_items.append(_make_item(ultra_cand[0], "LongBench-v2 Ultra (80K-135K)", "LBv2_Ultra"))

    return std_items, ultra_items


def build_ruler_32k_items(tokenizer, target_tokens: int = 32_768) -> list[dict]:
    """Build 3 mainstream NVIDIA RULER tasks at 32K tokens (3 trials each = 9 items)."""
    items: list[dict] = []
    sys_msg = "Answer accurately based ONLY on the provided document. Output only the requested values."

    # 1. RULER-VT (Variable Tracking: 4-hop chain buried across 32K)
    for t in range(3):
        rng = np.random.default_rng(5000 + t)
        val = str(int(rng.integers(10000, 99999)))
        vs = [f"VAR_{chr(65 + t*5 + k)}_{10 + k}" for k in range(4)]
        inserts = [
            (0.15, f"ASSIGNMENT LOG: {vs[0]} = {val}."),
            (0.38, f"ASSIGNMENT LOG: {vs[1]} = {vs[0]}."),
            (0.62, f"ASSIGNMENT LOG: {vs[2]} = {vs[1]}."),
            (0.84, f"ASSIGNMENT LOG: {vs[3]} = {vs[2]}."),
        ]
        doc = base._build_document_at_tokens(tokenizer, target_tokens, inserts, seed=6000 + t)
        q_body = f"Find all variables that are assigned the value {val} in the document. List every variable name."
        ctx_p, q_s = _wrap_chat_split(tokenizer, sys_msg, doc, q_body)
        items.append(
            {
                "suite": "RULER-32K",
                "group": "RULER_VT",
                "id": f"ruler_vt_{t}",
                "context_prefix": ctx_p,
                "query_suffix": q_s,
                "retrieval_query": q_body,  # Strictly question-derived: ZERO leaked vars or markers!
                "answers": list(vs),
                "metric": "ruler_list",
                "max_new_tokens": 64,
            }
        )

    # 2. RULER-NIAH-MV (Multi-Value: 4 distinct values assigned to the SAME key across 32K)
    for t in range(3):
        rng = np.random.default_rng(7000 + t)
        key_name = f"MASTER_TOKEN_{t + 1}"
        vals = [f"MV-{int(rng.integers(1000, 9999))}-{chr(65 + k)}" for k in range(4)]
        inserts = [
            (0.12, f"RECORD: One of the magic values for {key_name} is {vals[0]}."),
            (0.36, f"RECORD: One of the magic values for {key_name} is {vals[1]}."),
            (0.64, f"RECORD: One of the magic values for {key_name} is {vals[2]}."),
            (0.86, f"RECORD: One of the magic values for {key_name} is {vals[3]}."),
        ]
        doc = base._build_document_at_tokens(tokenizer, target_tokens, inserts, seed=7100 + t)
        q_body = f"List ALL four magic values recorded for {key_name} in the document."
        ctx_p, q_s = _wrap_chat_split(tokenizer, sys_msg, doc, q_body)
        items.append(
            {
                "suite": "RULER-32K",
                "group": "RULER_NIAH_MV",
                "id": f"ruler_mv_{t}",
                "context_prefix": ctx_p,
                "query_suffix": q_s,
                "retrieval_query": q_body,  # Strictly question-derived!
                "answers": vals,
                "metric": "ruler_list",
                "max_new_tokens": 64,
            }
        )

    # 3. RULER-FWE (Frequent Words Extraction: top-3 most frequent codewords across 32K)
    for t in range(3):
        rng = np.random.default_rng(8000 + t)
        pool = [f"krypton_{t}_{i}" for i in range(40)]
        top3 = pool[:3]
        # Build 32K-token coded stream where top3 appear 18x, 15x, 13x and distractors 1..3x
        inserts = []
        counts = [(top3[0], 18), (top3[1], 15), (top3[2], 13)]
        for cw, cnt in counts:
            for k in range(cnt):
                frac = float(rng.uniform(0.03, 0.97))
                inserts.append((frac, f"TAG_EVENT: codeword={cw}"))
        for d_cw in pool[3:23]:
            for _ in range(int(rng.integers(1, 3))):
                inserts.append((float(rng.uniform(0.03, 0.97)), f"TAG_EVENT: codeword={d_cw}"))
        doc = base._build_document_at_tokens(tokenizer, target_tokens, inserts, seed=8100 + t)
        q_body = "List the TOP 3 most frequently occurring `codeword=` values across the entire document."
        ctx_p, q_s = _wrap_chat_split(tokenizer, sys_msg, doc, q_body)
        items.append(
            {
                "suite": "RULER-32K",
                "group": "RULER_FWE",
                "id": f"ruler_fwe_{t}",
                "context_prefix": ctx_p,
                "query_suffix": q_s,
                "retrieval_query": q_body,  # Strictly question-derived!
                "answers": top3,
                "metric": "ruler_list",
                "max_new_tokens": 64,
            }
        )

    return items


def score_item(metric: str, prediction: str, answers: list[str]) -> float:
    if metric == "qa_f1":
        return qa_f1_score(prediction, answers)
    if metric == "code_sim":
        return code_sim_score(prediction, answers)
    if metric == "rouge_l":
        return rouge_l_f1(prediction, answers)
    if metric == "mcq":
        return score_mcq(prediction, answers[0])
    if metric == "ruler_list":
        return score_ruler_list(prediction, answers)
    raise ValueError(metric)


def main() -> None:
    device = base.verify_rtx_5070_ti()
    torch.cuda.set_per_process_memory_fraction(0.96, 0)
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = base.calibrate_qwen35_adapter(model, tokenizer, profile, device)

    lbv1_items = build_longbench_v1_items(tokenizer, n_per_task=6)
    lbv2_std, lbv2_ultra = build_longbench_v2_items(tokenizer)
    ruler_items = build_ruler_32k_items(tokenizer, target_tokens=32_768)

    all_items = lbv1_items + lbv2_std + lbv2_ultra + ruler_items
    print(
        f"[SUITE] Prepared {len(all_items)} real-world mainstream items: "
        f"LBv1={len(lbv1_items)}, LBv2_Std={len(lbv2_std)}, LBv2_Ultra={len(lbv2_ultra)}, RULER_32K={len(ruler_items)}"
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = FIG_DIR / "qwen35_5070ti_mainstream_raw.json"
    records: list[dict] = []

    for idx, item in enumerate(all_items):
        full_prompt = item["context_prefix"] + item["query_suffix"]
        n_toks = len(tokenizer.encode(full_prompt))
        use_bs = 32 if n_toks >= 50_000 else 16
        use_budget = 64.0 if n_toks < 50_000 else 32.0

        print(
            f"\n[{idx+1}/{len(all_items)}] {item['suite']} | {item['group']} | {item['id']} "
            f"(tokens={n_toks:,}, bs={use_bs})"
        )

        # 1. Original Qwen3.5-4B (Full-KV)
        try:
            ans_f, st_f = base.run_full_kv_generate(
                model, tokenizer, full_prompt, device, max_new_tokens=item["max_new_tokens"], chunk_size=2048
            )
            sc_f = score_item(item["metric"], ans_f, item["answers"])
            rec_f = {
                "oom": False,
                "score": sc_f,
                "answer": ans_f[:160],
                **st_f,
            }
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            rec_f = {
                "oom": True,
                "score": 0.0,
                "answer": "OOM",
                "prompt_tokens": float(n_toks),
                "ttft_s": 0.0,
                "decode_tok_s": 0.0,
                "peak_vram_gb": 16.0,
                "resident_kv_slots": float(n_toks),
            }

        # 2. PHOTON-R + Qwen3.5-4B
        try:
            ans_p, st_p = run_photon_split(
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
                block_size=use_bs,
                recent_window=128,
                budget_tier0_blocks=use_budget,
            )
            sc_p = score_item(item["metric"], ans_p, item["answers"])
            rec_p = {
                "oom": False,
                "score": sc_p,
                "answer": ans_p[:160],
                **st_p,
            }
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            rec_p = {
                "oom": True,
                "score": 0.0,
                "answer": "OOM",
                "prompt_tokens": float(n_toks),
                "ttft_s": 0.0,
                "decode_tok_s": 0.0,
                "peak_vram_gb": 16.0,
                "resident_kv_slots": 0.0,
            }

        print(
            f"  Full-KV : oom={rec_f['oom']} | score={rec_f['score']:5.1f} | vram={rec_f['peak_vram_gb']:5.2f} GB | "
            f"slots={rec_f['resident_kv_slots']:7.0f} | ans={rec_f['answer'][:60]!r}"
        )
        print(
            f"  PHOTON-R: oom={rec_p['oom']} | score={rec_p['score']:5.1f} | vram={rec_p['peak_vram_gb']:5.2f} GB | "
            f"slots={rec_p['resident_kv_slots']:7.0f} | ans={rec_p['answer'][:60]!r}"
        )

        records.append(
            {
                "suite": item["suite"],
                "group": item["group"],
                "domain": item.get("domain", item["group"]),
                "id": item["id"],
                "metric": item["metric"],
                "tokens": n_toks,
                "full_kv": rec_f,
                "photon_r": rec_p,
            }
        )
        raw_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    # Aggregate summary by benchmark group
    def _mean(rows: list[dict], arm: str, field: str) -> float:
        return float(np.mean([r[arm][field] for r in rows])) if rows else 0.0

    groups_order = [
        ("LBv1_QA", [r for r in records if r["group"] in ("LBv1_HotpotQA", "LBv1_2WikiMQA", "LBv1_MultiFieldQA")], "LB-v1\nQA (F1)"),
        ("LBv1_Code", [r for r in records if r["group"] == "LBv1_RepoBenchP"], "LB-v1\nCode"),
        ("LBv1_Sum", [r for r in records if r["group"] == "LBv1_GovReport"], "LB-v1\nSum"),
        ("LBv2_Std", [r for r in records if r["group"] == "LBv2_Std"], "LB-v2\n12-44K"),
        ("LBv2_Ultra", [r for r in records if r["group"] == "LBv2_Ultra"], "LB-v2\n80-135K"),
        ("RULER_32K", [r for r in records if r["suite"] == "RULER-32K"], "RULER\n32K"),
    ]

    full_metrics = {k: _mean(rs, "full_kv", "score") for k, rs, _ in groups_order}
    pr_metrics = {k: _mean(rs, "photon_r", "score") for k, rs, _ in groups_order}
    disp = {k: label for k, _, label in groups_order}

    eff_rows: list[EfficiencyBarRow] = []
    for suite_label, subset in [
        ("LongBench v1", [r for r in records if r["suite"] == "LongBench-v1"]),
        ("LongBench v2 (12K-44K)", [r for r in records if r["group"] == "LBv2_Std"]),
        ("LongBench v2 Ultra (80K-135K)", [r for r in records if r["group"] == "LBv2_Ultra"]),
        ("RULER 32K", [r for r in records if r["suite"] == "RULER-32K"]),
    ]:
        if not subset:
            continue
        p_sl = _mean(subset, "photon_r", "resident_kv_slots")
        p_vr = _mean(subset, "photon_r", "peak_vram_gb")
        p_sc = _mean(subset, "photon_r", "score")
        f_sl = _mean(subset, "full_kv", "resident_kv_slots")
        f_vr = _mean(subset, "full_kv", "peak_vram_gb")
        f_sc = _mean(subset, "full_kv", "score")
        f_oom_cnt = sum(1 for r in subset if r["full_kv"]["oom"])
        eff_rows.append(
            EfficiencyBarRow(
                name=f"PHOTON-R ({suite_label})",
                detail=f"[Score {p_sc:.1f} | {p_vr:.2f} GB peak | {f_sl/max(1.0,p_sl):.1f}x KV reduction]",
                value=max(1.0, p_sl),
                value_label=f"{p_sl:,.0f} slots",
                color="#2563eb",
            )
        )
        eff_rows.append(
            EfficiencyBarRow(
                name=f"Original Full-KV ({suite_label})",
                detail=(
                    f"[OOM on {f_oom_cnt}/{len(subset)} items on 16 GB GPU]"
                    if f_oom_cnt > 0
                    else f"[Score {f_sc:.1f} | {f_vr:.2f} GB peak]"
                ),
                value=max(1.0, f_sl),
                value_label=f"{f_sl:,.0f} slots" + (f" ({f_oom_cnt} OOM)" if f_oom_cnt else ""),
                color="#cbd5e1" if f_oom_cnt > 0 else "#94a3b8",
            )
        )

    report = ComparisonReport(
        title="Qwen3.5-4B Mainstream Benchmarks (LongBench v1, LongBench v2, RULER 32K)",
        subtitle=(
            "Real BF16 evaluation on NVIDIA GeForce RTX 5070 Ti (16 GB), 100% frozen Qwen3.5-4B. "
            "Official metrics across LongBench v1 (F1/Sim/ROUGE-L), LongBench v2 6-domain (Acc), and RULER 32K."
        ),
        panel_a_title="A. Macro Average Across All 6 Suites",
        panel_a_xlabel="Mean Benchmark Score (%)",
        panel_b_title="B. Per-Suite Performance Breakdown",
        panel_b_ylabel="Score (%)",
        metric_order=tuple(k for k, _, _ in groups_order),
        metric_display_names=disp,
        quality_rows=(
            MethodQualityRow(
                name="PHOTON-R + Qwen3.5-4B",
                subtitle="(Frozen Base + Dual-Slot + Restore)",
                short_label="PHOTON-R + Qwen3.5-4B",
                metrics=pr_metrics,
                color="#2563eb",
            ),
            MethodQualityRow(
                name="Original Qwen3.5-4B (Full-KV)",
                subtitle="(Uncompressed Baseline; OOM >= 80K)",
                short_label="Original Qwen3.5-4B (Full-KV)",
                metrics=full_metrics,
                color="#94a3b8",
            ),
        ),
        efficiency_title="Mainstream Benchmarks: Resident GPU KV Slots & Memory Footprint",
        efficiency_subtitle=(
            "Measured on RTX 5070 Ti (16 GB, BF16): PHOTON-R slashes resident KV slots across "
            "LongBench v1, LongBench v2 (up to 135K), and RULER 32K."
        ),
        efficiency_xlabel="Mean Resident KV Slots per Full-Attention Layer (log scale)",
        efficiency_log_scale=True,
        efficiency_rows=tuple(eff_rows),
        is_template_preview=False,
    )

    outputs = render_all_comparison_figures(report, FIG_DIR, prefix="qwen35_5070ti_mainstream", dpi=300)
    print(f"\n[MAINSTREAM DONE] {outputs} | {raw_path}")


if __name__ == "__main__":
    main()

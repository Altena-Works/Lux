"""Official-Style Pure Zipf RULER 32K Verification (RTX 5070 Ti, Original Full-KV vs Lux v0.4).

Tests Lux v0.4 on a stricter NVIDIA/RULER-faithful task construction WITHOUT artificial `TAG_EVENT:`
markers:
  1. Pure Zipf-FWE (32K tokens, 3 trials): continuous stream of coded 6-letter pseudo-words drawn
     from a heavy-tailed Zipf distribution (top-3 words occur ~35-50x vs tail ~1-3x, zero markers!).
  2. Essay-Background NIAH-MV (32K tokens, 3 trials): diverse multi-paragraph narrative background
     with 4 independent values assigned to a single key, zero `RECORD:` prefix.

Usage (PowerShell — pin GPU 1 for RTX 5070 Ti):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/run_qwen35_v04_zipf_ruler_5070ti.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402
import run_qwen35_mainstream_bench_5070ti as ms  # noqa: E402
import run_qwen35_v04_mainstream_5070ti as v04  # noqa: E402

FIG_DIR = base.ROOT_DIR / "figures" / "measured"


def build_pure_zipf_ruler_items(tokenizer, target_tokens: int = 32_768) -> list[dict]:
    items: list[dict] = []
    # 1. Pure Zipf FWE (NVIDIA/RULER fwe.py style: raw space-separated coded words, NO tags!)
    vowels = "aeiou"
    cons = "bcdfghjklmnpqrstvwxyz"
    for t in range(3):
        rng = np.random.default_rng(9100 + t)
        vocab: list[str] = []
        seen: set[str] = set()
        while len(vocab) < 800:
            w = "".join(
                (cons[int(rng.integers(0, len(cons)))] if i % 2 == 0 else vowels[int(rng.integers(0, len(vowels)))])
                for i in range(6)
            )
            if w not in seen:
                seen.add(w)
                vocab.append(w)
        # Zipf weights with clear top-3 separation (like NVIDIA RULER alpha=2.0)
        ranks = np.arange(1, len(vocab) + 1, dtype=np.float64)
        probs = 1.0 / (ranks ** 1.35)
        probs /= probs.sum()
        # Generate ~11,000 coded words (~32K tokens)
        n_words = max(2000, target_tokens // 3)
        draws = rng.choice(len(vocab), size=n_words, p=probs)
        counts = np.bincount(draws, minlength=len(vocab))
        top3_idx = np.argsort(-counts)[:3]
        top3_words = [vocab[int(i)] for i in top3_idx]
        stream = " ".join(vocab[int(i)] for i in draws)
        # Trim near target_tokens
        s_ids = tokenizer.encode(stream, add_special_tokens=False)[: target_tokens - 160]
        stream = tokenizer.decode(s_ids, skip_special_tokens=True)
        # Recompute exact top-3 in the trimmed stream!
        word_counts: dict[str, int] = {}
        for w in stream.split():
            if len(w) == 6 and w.isalpha():
                word_counts[w] = word_counts.get(w, 0) + 1
        top3_exact = [w for w, _ in sorted(word_counts.items(), key=lambda kv: kv[1], reverse=True)[:3]]

        sys_msg = "Read the coded text and list ONLY the 3 most frequently occurring words, one per line."
        q_body = "What are the 3 most frequently appearing words in the above coded text?"
        ctx_p, q_s = ms._wrap_chat_split(tokenizer, sys_msg, stream, q_body)
        items.append({
            "suite": "RULER-Zipf-32K",
            "group": "Zipf_FWE",
            "id": f"zipf_fwe_{t}",
            "context_prefix": ctx_p,
            "query_suffix": q_s,
            "retrieval_query": q_body,
            "answers": top3_exact,
            "metric": "ruler_list",
            "max_new_tokens": 48,
        })

    # 2. Clean Narrative NIAH-MV (no `RECORD:` tag, 4 values for same entity buried in prose)
    for t in range(3):
        rng = np.random.default_rng(9200 + t)
        key_name = f"albatross-beacon-{t + 1}"
        vals = [str(int(rng.integers(100000, 999999))) for _ in range(4)]
        inserts = [
            (0.14, f"One of the special magic numbers for {key_name} is: {vals[0]}."),
            (0.39, f"One of the special magic numbers for {key_name} is: {vals[1]}."),
            (0.63, f"One of the special magic numbers for {key_name} is: {vals[2]}."),
            (0.87, f"One of the special magic numbers for {key_name} is: {vals[3]}."),
        ]
        doc = base._build_document_at_tokens(tokenizer, target_tokens, inserts, seed=9300 + t)
        sys_msg = "Answer based ONLY on the text. Output ONLY the four numbers, one per line."
        q_body = f"What are all the special magic numbers for {key_name} mentioned in the provided text?"
        ctx_p, q_s = ms._wrap_chat_split(tokenizer, sys_msg, doc, q_body)
        items.append({
            "suite": "RULER-Zipf-32K",
            "group": "Clean_NIAH_MV",
            "id": f"clean_mv_{t}",
            "context_prefix": ctx_p,
            "query_suffix": q_s,
            "retrieval_query": q_body,
            "answers": vals,
            "metric": "ruler_list",
            "max_new_tokens": 64,
        })
    return items


def main() -> None:
    device = base.verify_rtx_5070_ti()
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = v04.load_v04_adapter(profile, device)
    items = build_pure_zipf_ruler_items(tokenizer, target_tokens=32_768)

    records = []
    for item in items:
        full_p = item["context_prefix"] + item["query_suffix"]
        n_toks = len(tokenizer.encode(full_p))
        ans_f, st_f = base.run_full_kv_generate(model, tokenizer, full_p, device, max_new_tokens=item["max_new_tokens"], chunk_size=2048)
        sc_f = ms.score_item(item["metric"], ans_f, item["answers"])
        ans_p, st_p = v04.run_lux_v04_phase_e(
            model, tokenizer, profile, adapters,
            item["context_prefix"], item["query_suffix"], item["retrieval_query"], device,
            max_new_tokens=item["max_new_tokens"], block_size=32, recent_window=256,
            k_raw_per_layer=16, use_sched_a=True, max_refresh_tokens=896,
        )
        sc_p = ms.score_item(item["metric"], ans_p, item["answers"])
        print(
            f"[{item['group']:14s}] {item['id']} ({n_toks:,}t) | Full-KV={sc_f:5.1f} | "
            f"Lux v0.4={sc_p:5.1f} ({n_toks/max(1.0,st_p['resident_kv_slots']):5.1f}x, {st_p['resident_kv_slots']:,.0f} slots) | "
            f"exp={item['answers']} | lux={ans_p[:70]!r}"
        )
        records.append({
            "group": item["group"], "id": item["id"], "prompt_tokens": n_toks,
            "full_kv": {"score": sc_f, "answer": ans_f[:120], **st_f},
            "photon_r": {"score": sc_p, "answer": ans_p[:120], **st_p},
        })

    for g in ("Zipf_FWE", "Clean_NIAH_MV"):
        sub = [r for r in records if r["group"] == g]
        print(f"=== {g:14s} | Full-KV={np.mean([r['full_kv']['score'] for r in sub]):5.1f}% | Lux v0.4={np.mean([r['photon_r']['score'] for r in sub]):5.1f}% ===")
    out_p = FIG_DIR / "qwen35_5070ti_v04_zipf_ruler_raw.json"
    out_p.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()

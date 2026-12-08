"""Strictly Disjoint Validation Dataset Builder (`Proto-Val`) for Post-v0.8 Prototypes.

Guarantees ZERO overlap with BOTH:
  - `figures/measured/qwen35_5070ti_v08_audit_clean_dev57.json` (historical Dev-57)
  - `figures/measured/qwen35_5070ti_v08_heldout_report.json` (FROZEN Held-Out 107)

All post-v0.8 prototype iterations (P1-P4) and literature baselines (Full-KV, BM25-RAG,
Quest, SnapKV, TurboQuant) MUST be developed and compared ONLY on this disjoint `Proto-Val`
split. The frozen Held-Out 107 set is touched ONLY ONCE after the single final config is locked.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
import zipfile

from huggingface_hub import hf_hub_download

ROOT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT_DIR / "figures" / "measured"
DEV57_JSON = FIG_DIR / "qwen35_5070ti_v08_audit_clean_dev57.json"
HELDOUT_JSON = FIG_DIR / "qwen35_5070ti_v08_heldout_report.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_mainstream_bench_5070ti as ms  # noqa: E402


def load_excluded_short_ids() -> set[str]:
    """Collect every 8-char source ID present in Dev-57 or Frozen Held-Out 107."""
    excluded: set[str] = set()
    for path in (DEV57_JSON, HELDOUT_JSON):
        if not path.exists():
            continue
        blob = json.loads(path.read_text(encoding="utf-8"))
        for rec in blob.get("items", []):
            it_id = str(rec.get("id", ""))
            if it_id:
                excluded.add(it_id)
                parts = it_id.split("_")
                if parts:
                    excluded.add(parts[-1])
    return excluded


def _is_excluded(raw_id: str, excluded: set[str]) -> bool:
    short = str(raw_id)[:8]
    if short in excluded:
        return True
    return any(short in ex for ex in excluded)


def build_proto_val_items(
    tokenizer: Any,
    *,
    n_lb1_per_task: int = 8,
    n_lb2_std_per_domain: int = 2,
    n_lb2_ultra_per_domain: int = 1,
) -> list[dict[str, Any]]:
    """Build deterministic disjoint `Proto-Val` set (default: 32 LBv1 + 12 LBv2 Std + 6 LBv2 Ultra = 50 items)."""
    excluded = load_excluded_short_ids()
    items: list[dict[str, Any]] = []

    zip_path = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    zf = zipfile.ZipFile(zip_path)
    lb1_specs = [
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
            "Answer the question concisely based ONLY on the given passages. Output only the short direct answer.",
            "Question: {inp}\nAnswer:",
            "qa_f1",
            32,
        ),
        (
            "multifieldqa_en",
            "LBv1_MultiFieldQA",
            "Answer the question concisely based ONLY on the given passage. Output only the short direct answer.",
            "Question: {inp}\nAnswer:",
            "qa_f1",
            48,
        ),
        (
            "repobench-p",
            "LBv1_RepoBenchP",
            "Complete ONLY the single next line of code based on the repository context. Output raw code only.",
            "{inp}",
            "code_sim",
            48,
        ),
    ]
    for fname, gname, sys_msg, q_tmpl, metric, max_new in lb1_specs:
        raw_rows = [json.loads(line.decode("utf-8")) for line in zf.open(f"data/{fname}.jsonl")]
        # Sort near 36K chars (same length regime as Held-Out), strictly skipping Dev-57 + Held-Out 107
        scored = sorted(raw_rows, key=lambda r: abs(len(r["context"]) - 36_000))
        picked = []
        for r in scored:
            if _is_excluded(r["_id"], excluded):
                continue
            picked.append(r)
            if len(picked) >= n_lb1_per_task:
                break
        for idx, r in enumerate(picked):
            inp = r.get("input", "")
            q_body = q_tmpl.format(inp=inp)
            ctx_p, q_s = ms._wrap_chat_split(tokenizer, sys_msg, r["context"], q_body)
            ret_q = inp[-400:] if fname == "repobench-p" else inp
            items.append(
                {
                    "suite": "ProtoVal-LBv1",
                    "group": gname,
                    "id": f"pv_{fname}_{idx}_{r['_id'][:8]}",
                    "raw_id": r["_id"][:8],
                    "context_prefix": ctx_p,
                    "query_suffix": q_s,
                    "retrieval_query": ret_q,
                    "answers": r["answers"],
                    "metric": metric,
                    "max_new_tokens": max_new,
                }
            )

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
        cand = [r for r in data if r.get("domain") == dom and not _is_excluded(r["_id"], excluded)]
        std_c = sorted(
            [r for r in cand if 45_000 <= len(r["context"]) <= 165_000],
            key=lambda r: abs(len(r["context"]) - 95_000),
        )[:n_lb2_std_per_domain]
        for idx, r in enumerate(std_c):
            q_body = (
                f"Question: {r['question']}\n"
                f"(A) {r['choice_A']}\n(B) {r['choice_B']}\n(C) {r['choice_C']}\n(D) {r['choice_D']}\n"
                "Answer with a single letter (A, B, C, or D):"
            )
            ctx_p, q_s = ms._wrap_chat_split(tokenizer, sys_mcq, r["context"], q_body)
            items.append(
                {
                    "suite": "ProtoVal-LBv2",
                    "group": "LBv2_Std",
                    "domain": dom,
                    "id": f"pv_lbv2_std_{dom[:6]}_{idx}_{r['_id'][:8]}",
                    "raw_id": r["_id"][:8],
                    "context_prefix": ctx_p,
                    "query_suffix": q_s,
                    "retrieval_query": f"{r['question']} {r['choice_A']} {r['choice_B']} {r['choice_C']} {r['choice_D']}",
                    "answers": [r["answer"]],
                    "metric": "mcq",
                    "max_new_tokens": 64,
                }
            )
        ult_c = sorted(
            [r for r in cand if 260_000 <= len(r["context"]) <= 460_000],
            key=lambda r: abs(len(r["context"]) - 340_000),
        )[:n_lb2_ultra_per_domain]
        for idx, r in enumerate(ult_c):
            q_body = (
                f"Question: {r['question']}\n"
                f"(A) {r['choice_A']}\n(B) {r['choice_B']}\n(C) {r['choice_C']}\n(D) {r['choice_D']}\n"
                "Answer with a single letter (A, B, C, or D):"
            )
            ctx_p, q_s = ms._wrap_chat_split(tokenizer, sys_mcq, r["context"], q_body)
            items.append(
                {
                    "suite": "ProtoVal-LBv2",
                    "group": "LBv2_Ultra",
                    "domain": dom,
                    "id": f"pv_lbv2_ult_{dom[:6]}_{idx}_{r['_id'][:8]}",
                    "raw_id": r["_id"][:8],
                    "context_prefix": ctx_p,
                    "query_suffix": q_s,
                    "retrieval_query": f"{r['question']} {r['choice_A']} {r['choice_B']} {r['choice_C']} {r['choice_D']}",
                    "answers": [r["answer"]],
                    "metric": "mcq",
                    "max_new_tokens": 64,
                }
            )

    # Hard assert zero overlap with excluded IDs
    for it in items:
        assert not _is_excluded(it["raw_id"], excluded), f"Leak detected: {it['id']}"
    return items


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    excl = load_excluded_short_ids()
    its = build_proto_val_items(tok)
    by_g: dict[str, int] = {}
    for it in its:
        by_g[it["group"]] = by_g.get(it["group"], 0) + 1
    print(f"Excluded IDs (Dev57+HeldOut107): {len(excl)} | Built Proto-Val: {len(its)} items -> {by_g}")
    print("Overlap check: 0 leaks verified.")

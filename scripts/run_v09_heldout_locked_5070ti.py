"""ONE-SHOT Pre-Registered Frozen Held-Out 107 + Leak-Free RULER* 32K Evaluation (`Lux v0.9-TQ-Quest`).

Strictly adheres to `v09_heldout_preregistration.md`:
  - Evaluates ONLY the single locked configuration (`lux_tq_quest_dec2k`, chosen on disjoint `Proto-Val` 45):
      * 100% frozen `Qwen/Qwen3.5-4B` (BF16)
      * 24/24 Gated DeltaNet layers intact (0 Co-Refresh, 0 state reset)
      * ALL 8/8 Full-Attention layers retained in `TurboQuant 4-bit Rotated Lloyd-Max MSE` (`tq4_mse_v4`)
      * Unquantized, unrotated BF16 post-RoPE Quest AABB digests (`digest_mode="aabb"`, `page_size=32`)
      * Quest paper-faithful phase split: dense chunked prefill over entire flat prompt (ZERO boundary info!),
        per-KV-head independent Quest AABB Top-2048/head sparse decode on `L2-7` (`L0-1` dense),
        `sink_tokens=64`, `recent_window=128`, speculative decoding OFF (deterministic greedy K=1).
  - Loads the EXACT 107 frozen item IDs and saved baselines (`Original Full-KV`, `BM25-RAG`, `Lux v0.8.0`)
    from `figures/measured/qwen35_5070ti_v08_heldout_report.json` with exact ID & gold verification.
  - Reports Primary Endpoint (`LBv1 n=80`, `Matched Non-OOM n=97` non-inferiority delta=-3.0pt),
    Secondary Endpoints (`LBv2_Std n=17`, `LBv2_Ultra n=10` with Wilson 95% CI & exact McNemar p),
    and Leak-Free `RULER* 32K`.

Usage (PowerShell — MUST pin GPU 1):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe -u D:/works/photon-r/scripts/run_v09_heldout_locked_5070ti.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import proto_val_benchmark_5070ti as pvb  # noqa: E402
import run_qwen35_5070ti_bench as base  # noqa: E402
import run_qwen35_mainstream_bench_5070ti as ms  # noqa: E402
import run_v08_audit_remediation_5070ti as aud  # noqa: E402

FIG_DIR = ROOT_DIR / "figures" / "measured"
FROZEN_V08_JSON = FIG_DIR / "qwen35_5070ti_v08_heldout_report.json"
OUT_JSON = FIG_DIR / "qwen35_5070ti_v09_heldout_locked.json"

LOCKED_CONFIG = {
    "name": "lux_v09_tq_quest_dec2k",
    "base_weights": "100% frozen BF16",
    "gdn_layers_intact": "24/24 (0 Co-Refresh, 0 state reset)",
    "full_attn_layers_retained": "8/8 (ALL full-attention layers)",
    "cold_kv_format": "tq4_mse_v4",
    "digest_mode": "aabb",
    "page_size": 32,
    "sink_tokens": 64,
    "recent_window": 128,
    "dense_first_n_kv_layers": 2,
    "decode_top_k_tokens": 2048,
    "sparse_query_suffix": False,
    "speculative_decoding": False,
    "chunk_size": 2048,
    "prereg_noninferiority_margin_pt": -3.0,
}


def exact_mcnemar_p(a_hits: list[bool], b_hits: list[bool]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar p-value for paired binary MCQ outcomes."""
    b_cnt = sum(1 for a, b in zip(a_hits, b_hits) if a and not b)  # a wins
    c_cnt = sum(1 for a, b in zip(a_hits, b_hits) if (not a) and b)  # b wins
    n = b_cnt + c_cnt
    if n == 0:
        return {"a_only": 0, "b_only": 0, "mcnemar_exact_p": 1.0}
    k = min(b_cnt, c_cnt)
    p = 2.0 * sum(math.comb(n, i) * (0.5**n) for i in range(k + 1))
    return {"a_only": b_cnt, "b_only": c_cnt, "mcnemar_exact_p": round(min(1.0, p), 4)}


def summarize_locked_heldout(records: list[dict[str, Any]]) -> dict[str, Any]:
    group_order = [
        "LBv1_HotpotQA",
        "LBv1_2WikiMQA",
        "LBv1_MultiFieldQA",
        "LBv1_RepoBenchP",
        "LBv2_Std",
        "LBv2_Ultra",
    ]
    groups: dict[str, Any] = {}
    for g in group_order:
        rows = [r for r in records if r["group"] == g]
        if not rows:
            continue
        non_oom = [r for r in rows if not r["full_kv_oom"]]
        v9_all = [float(r["lux_v09_score"]) for r in rows]
        fk_all = [float(r["full_kv_score"]) for r in rows]
        bm_all = [float(r["bm25_rag_score"]) for r in rows]
        v8_all = [float(r["lux_v08_score"]) for r in rows]

        v9_no = [float(r["lux_v09_score"]) for r in non_oom]
        fk_no = [float(r["full_kv_score"]) for r in non_oom]
        bm_no = [float(r["bm25_rag_score"]) for r in non_oom]
        v8_no = [float(r["lux_v08_score"]) for r in non_oom]

        is_mcq = rows[0]["metric"] == "mcq"
        entry: dict[str, Any] = {
            "n": len(rows),
            "full_kv_ooms": len(rows) - len(non_oom),
            "lux_v09_ooms": sum(1 for r in rows if r["lux_v09_oom"]),
            "full_kv_all_mean": round(float(np.mean(fk_all)), 2),
            "bm25_rag_all_mean": round(float(np.mean(bm_all)), 2),
            "lux_v08_all_mean": round(float(np.mean(v8_all)), 2),
            "lux_v09_all_mean": round(float(np.mean(v9_all)), 2),
            "matched_non_oom_n": len(non_oom),
            "full_kv_non_oom_mean": round(float(np.mean(fk_no)), 2) if non_oom else None,
            "lux_v08_non_oom_mean": round(float(np.mean(v8_no)), 2) if non_oom else None,
            "lux_v09_non_oom_mean": round(float(np.mean(v9_no)), 2) if non_oom else None,
            "paired_v09_vs_fullkv_non_oom": aud.paired_stats(v9_no, fk_no) if non_oom else None,
            "paired_v09_vs_bm25_all": aud.paired_stats(v9_all, bm_all),
            "paired_v09_vs_v08_all": aud.paired_stats(v9_all, v8_all),
            "lux_v09_mean_comp_x": round(float(np.mean([r["lux_v09_comp_x"] for r in rows if r["lux_v09_comp_x"]])), 2),
            "lux_v09_max_vram_gib": round(max(float(r["lux_v09_vram_gib"]) for r in rows), 2),
            "lux_v09_mean_ttft_s": round(float(np.mean([r["lux_v09_ttft_s"] for r in rows if r["lux_v09_ttft_s"] is not None])), 2),
        }
        if is_mcq:
            k_v9 = sum(1 for x in v9_all if x >= 50.0)
            k_fk = sum(1 for x in fk_all if x >= 50.0)
            k_bm = sum(1 for x in bm_all if x >= 50.0)
            k_v8 = sum(1 for x in v8_all if x >= 50.0)
            entry["lux_v09_wilson_ci95"] = list(aud.wilson_ci95(k_v9, len(rows)))
            entry["full_kv_wilson_ci95"] = list(aud.wilson_ci95(k_fk, len(rows)))
            entry["bm25_rag_wilson_ci95"] = list(aud.wilson_ci95(k_bm, len(rows)))
            entry["lux_v08_wilson_ci95"] = list(aud.wilson_ci95(k_v8, len(rows)))
            entry["mcnemar_v09_vs_fullkv"] = exact_mcnemar_p([x >= 50.0 for x in v9_all], [x >= 50.0 for x in fk_all])
            entry["mcnemar_v09_vs_bm25"] = exact_mcnemar_p([x >= 50.0 for x in v9_all], [x >= 50.0 for x in bm_all])
            entry["mcnemar_v09_vs_v08"] = exact_mcnemar_p([x >= 50.0 for x in v9_all], [x >= 50.0 for x in v8_all])
        groups[g] = entry

    # Primary Endpoint 1: Pooled LongBench v1 (n=80)
    lb1_rows = [r for r in records if r["group"].startswith("LBv1_")]
    primary_lb1: dict[str, Any] = {}
    if lb1_rows:
        v9_1 = [float(r["lux_v09_score"]) for r in lb1_rows]
        fk_1 = [float(r["full_kv_score"]) for r in lb1_rows]
        bm_1 = [float(r["bm25_rag_score"]) for r in lb1_rows]
        v8_1 = [float(r["lux_v08_score"]) for r in lb1_rows]
        p_fk = aud.paired_stats(v9_1, fk_1)
        primary_lb1 = {
            "n": len(lb1_rows),
            "full_kv_mean": round(float(np.mean(fk_1)), 2),
            "bm25_rag_mean": round(float(np.mean(bm_1)), 2),
            "lux_v08_mean": round(float(np.mean(v8_1)), 2),
            "lux_v09_mean": round(float(np.mean(v9_1)), 2),
            "retention_vs_fullkv_pct": round(100.0 * float(np.mean(v9_1)) / max(1e-6, float(np.mean(fk_1))), 2),
            "paired_v09_vs_fullkv": p_fk,
            "noninferiority_pass_delta_neg3": bool(p_fk["ci95"][0] > -3.0),
            "paired_v09_vs_bm25": aud.paired_stats(v9_1, bm_1),
            "paired_v09_vs_v08": aud.paired_stats(v9_1, v8_1),
        }

    # Primary Endpoint 2: Pooled Matched Non-OOM (n=97)
    non_oom_all = [r for r in records if not r["full_kv_oom"]]
    pooled_non_oom: dict[str, Any] = {}
    if non_oom_all:
        v9_n = [float(r["lux_v09_score"]) for r in non_oom_all]
        fk_n = [float(r["full_kv_score"]) for r in non_oom_all]
        bm_n = [float(r["bm25_rag_score"]) for r in non_oom_all]
        v8_n = [float(r["lux_v08_score"]) for r in non_oom_all]
        p_fkn = aud.paired_stats(v9_n, fk_n)
        pooled_non_oom = {
            "n": len(non_oom_all),
            "full_kv_mean": round(float(np.mean(fk_n)), 2),
            "bm25_rag_mean": round(float(np.mean(bm_n)), 2),
            "lux_v08_mean": round(float(np.mean(v8_n)), 2),
            "lux_v09_mean": round(float(np.mean(v9_n)), 2),
            "retention_vs_fullkv_pct": round(100.0 * float(np.mean(v9_n)) / max(1e-6, float(np.mean(fk_n))), 2),
            "paired_v09_vs_fullkv": p_fkn,
            "noninferiority_pass_delta_neg3": bool(p_fkn["ci95"][0] > -3.0),
            "paired_v09_vs_bm25": aud.paired_stats(v9_n, bm_n),
            "paired_v09_vs_v08": aud.paired_stats(v9_n, v8_n),
        }

    # Pooled All 107 (disclosing Full-KV 10/10 Ultra OOMs explicitly!)
    v9_a = [float(r["lux_v09_score"]) for r in records]
    fk_a = [float(r["full_kv_score"]) for r in records]
    bm_a = [float(r["bm25_rag_score"]) for r in records]
    v8_a = [float(r["lux_v08_score"]) for r in records]
    pooled_all = {
        "n": len(records),
        "full_kv_ooms": sum(1 for r in records if r["full_kv_oom"]),
        "lux_v09_ooms": sum(1 for r in records if r["lux_v09_oom"]),
        "full_kv_mean": round(float(np.mean(fk_a)), 2),
        "bm25_rag_mean": round(float(np.mean(bm_a)), 2),
        "lux_v08_mean": round(float(np.mean(v8_a)), 2),
        "lux_v09_mean": round(float(np.mean(v9_a)), 2),
        "paired_v09_vs_bm25": aud.paired_stats(v9_a, bm_a),
        "paired_v09_vs_v08": aud.paired_stats(v9_a, v8_a),
        "lux_v09_max_vram_gib": round(max(float(r["lux_v09_vram_gib"]) for r in records), 2) if records else 0.0,
    }

    return {
        "primary_lb1_80": primary_lb1,
        "pooled_matched_non_oom_97": pooled_non_oom,
        "pooled_all_107": pooled_all,
        "groups": groups,
    }


def main() -> None:
    assert FROZEN_V08_JSON.exists(), f"Missing frozen v0.8 held-out JSON: {FROZEN_V08_JSON}"
    frozen_v08 = json.loads(FROZEN_V08_JSON.read_text(encoding="utf-8"))
    frozen_items_meta: list[dict[str, Any]] = frozen_v08["items"]
    frozen_by_id = {r["id"]: r for r in frozen_items_meta}
    frozen_order = [r["id"] for r in frozen_items_meta]
    print(f"Loaded Frozen Held-Out baseline: {len(frozen_order)} items from {FROZEN_V08_JSON.name}")

    device = torch.device("cuda:0")
    model, tok, profile = base.load_qwen35_4b(device)

    # Reconstruct exact frozen 107 prompts using identical builder & dev_ids exclusion!
    lb1_dev = ms.build_longbench_v1_items(tok, n_per_task=6)
    lb2_std_dev, lb2_ult_dev = ms.build_longbench_v2_items(tok)
    ruler_dev = ms.build_ruler_32k_items(tok, target_tokens=32_768)
    dev_ids = {it["id"] for it in (lb1_dev + lb2_std_dev + lb2_ult_dev + ruler_dev)}

    all_ho = aud.build_heldout_items(tok, dev_ids)
    ho_by_id = {it["id"]: it for it in all_ho}
    missing = [fid for fid in frozen_order if fid not in ho_by_id]
    assert not missing, f"Could not reconstruct frozen IDs: {missing[:5]}"
    ho_items = [ho_by_id[fid] for fid in frozen_order]
    assert len(ho_items) == len(frozen_order) == 107
    # Verify exact gold-answer parity on all 107 items!
    for it in ho_items:
        ref = frozen_by_id[it["id"]]
        assert it["group"] == ref["group"] and it["metric"] == ref["metric"], f"Mismatch on {it['id']}"
        assert it["answers"][:3] == ref["gold"], f"Gold mismatch on {it['id']}"
    print("[VERIFIED] Reconstructed ALL 107 frozen items with 100% exact ID, group, metric, and gold parity!")

    # Resume safely if interrupted mid-run (NEVER re-runs completed items)
    records_by_id: dict[str, dict[str, Any]] = {}
    ruler_records: list[dict[str, Any]] = []
    if OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        for r in prev.get("items", []):
            records_by_id[r["id"]] = r
        ruler_records = prev.get("ruler_32k", {}).get("items", [])
        print(f"[RESUME] Loaded {len(records_by_id)}/107 completed held-out items + {len(ruler_records)} RULER items")

    t_start = time.perf_counter()
    for idx, it in enumerate(ho_items, 1):
        if it["id"] in records_by_id:
            continue
        if it["metric"] == "mcq":
            it = {**it, "max_new_tokens": 64}
        ref = frozen_by_id[it["id"]]

        # ONE-SHOT LOCKED CONFIG (`lux_tq_quest_dec2k`, speculative decoding OFF!)
        pred, meta = pvb.run_upperbound_arm(
            model,
            tok,
            profile,
            it,
            device,
            use_turboquant=True,
            tq_fmt="tq4_mse_v4",
            digest_mode="aabb",
            top_k_tokens=2048,
            dense_first_n_kv_layers=2,
            sink_tokens=64,
            sparse_query_suffix=False,
            chunk_size=2048,
        )
        # Strict physical HBM guard check (no silent WDDM spill!)
        vram_gib = float(meta.get("peak_vram_gib") or 0.0)
        is_oom = bool(meta.get("oom", False)) or (vram_gib > 15.90)
        sc_v09 = 0.0 if is_oom else aud.score_item_audit(it["metric"], pred, it["answers"])

        rec = {
            "id": it["id"],
            "group": it["group"],
            "metric": it["metric"],
            "prompt_tokens": int(meta["prompt_tokens"]),
            "gold": ref["gold"],
            "full_kv_oom": bool(ref["full_kv_oom"]),
            "full_kv_score": float(ref["full_kv_score"]),
            "bm25_rag_score": float(ref["bm25_rag_score"]),
            "lux_v08_score": float(ref["lux_v08_score"]),
            "lux_v09_oom": is_oom,
            "lux_v09_score": round(float(sc_v09), 2),
            "lux_v09_pred": pred[:240],
            "lux_v09_vram_gib": round(vram_gib, 2),
            "lux_v09_ttft_s": meta.get("ttft_s"),
            "lux_v09_kv_gpu_mib": meta.get("kv_gpu_mib"),
            "lux_v09_kv_total_mib": meta.get("kv_total_mib"),
            "lux_v09_comp_x": meta.get("kv_comp_x"),
        }
        records_by_id[it["id"]] = rec
        ordered = [records_by_id[fid] for fid in frozen_order if fid in records_by_id]
        summary = summarize_locked_heldout(ordered)

        OUT_JSON.write_text(
            json.dumps(
                {
                    "suite_label": "Frozen-HeldOut-107-OneShot-Locked-v09",
                    "model_id": "Qwen/Qwen3.5-4B",
                    "locked_config": LOCKED_CONFIG,
                    "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
                    "summary": summary,
                    "items": ordered,
                    "ruler_32k": {"items": ruler_records},
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        fk_tag = "OOM  " if ref["full_kv_oom"] else f"{ref['full_kv_score']:5.1f}"
        print(
            f"[{len(ordered):3d}/107] {it['group']:17s} L={rec['prompt_tokens']:6d} | "
            f"FullKV={fk_tag} | BM25={ref['bm25_rag_score']:5.1f} | v0.8={ref['lux_v08_score']:5.1f} | "
            f"v0.9={rec['lux_v09_score']:5.1f} | VRAM={vram_gib:5.2f}GiB | {meta.get('kv_comp_x')}x | {meta.get('ttft_s')}s"
        )

    # Also run Leak-Free RULER* 32K (6 items) with the EXACT same locked config!
    print("\n=== Leak-Free RULER* 32K (Exact Same Locked Config) ===")
    done_r = {r["id"] for r in ruler_records}
    for r_it in ruler_dev:
        if r_it["id"] in done_r:
            continue
        pred_r, meta_r = pvb.run_upperbound_arm(
            model,
            tok,
            profile,
            r_it,
            device,
            use_turboquant=True,
            tq_fmt="tq4_mse_v4",
            digest_mode="aabb",
            top_k_tokens=2048,
            dense_first_n_kv_layers=2,
            sink_tokens=64,
            sparse_query_suffix=False,
            chunk_size=2048,
        )
        sc_r = aud.score_item_audit(r_it["metric"], pred_r, r_it["answers"])
        rec_r = {
            "id": r_it["id"],
            "group": r_it["group"],
            "metric": r_it["metric"],
            "answers": r_it["answers"],
            "score": round(float(sc_r), 2),
            "pred": pred_r[:200],
            **meta_r,
        }
        ruler_records.append(rec_r)
        print(f"  [RULER 32K] {r_it['group']:16s} {r_it['id']} | score={sc_r:5.1f} | VRAM={meta_r['peak_vram_gib']:.2f}GiB | {meta_r['kv_comp_x']}x | pred={pred_r[:60]!r}")

    ruler_summary: dict[str, Any] = {}
    for g in ("RULER_VT", "RULER_NIAH_MV", "RULER_FWE"):
        rows = [r for r in ruler_records if r["group"] == g]
        if rows:
            ruler_summary[g] = round(float(np.mean([r["score"] for r in rows])), 2)
    if ruler_records:
        ruler_summary["overall_mean"] = round(float(np.mean([r["score"] for r in ruler_records])), 2)

    ordered = [records_by_id[fid] for fid in frozen_order if fid in records_by_id]
    final_summary = summarize_locked_heldout(ordered)
    OUT_JSON.write_text(
        json.dumps(
            {
                "suite_label": "Frozen-HeldOut-107-OneShot-Locked-v09",
                "model_id": "Qwen/Qwen3.5-4B",
                "locked_config": LOCKED_CONFIG,
                "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
                "summary": final_summary,
                "items": ordered,
                "ruler_32k": {"summary": ruler_summary, "items": ruler_records},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("\n" + "=" * 78)
    print("FROZEN HELD-OUT 107 FINAL LOCKED SUMMARY (`Lux v0.9-TQ-Quest`)")
    print("=" * 78)
    print(json.dumps(final_summary, indent=2))
    print("\nRULER* 32K SUMMARY:", json.dumps(ruler_summary, indent=2))


if __name__ == "__main__":
    main()

"""Confirmatory Frozen Held-Out 107 + Leak-Free RULER* 32K Run for PHOTON Hierarchical Semigroup Merging (`C -> 1..2` Slots).

Evaluates the SINGLE locked PHOTON-faithful configuration chosen strictly on Disjoint `Proto-Val` 45
(explicitly documented as the 2nd confirmatory evaluation on Frozen Held-Out 107 alongside v0.9-nobg):
  - 100% frozen `Qwen/Qwen3.5-4B` (BF16)
  - 24/24 Gated DeltaNet layers intact (0 Co-Refresh, 0 state reset)
  - ALL 8/8 Full-Attention layers retained
  - Associative Semigroup Block Summaries `S_B = (n, mu_k, var_k, k_min, k_max, mean_v)` (+ optional Dual-Slot peak)
  - 2-Stage Hierarchical Semigroup Routing (Parent 256-tok -> Leaf 16-tok) + Zero-Double-Counting Local Expansion (Top-2K)
  - ALL remaining 90-99% cold blocks genuinely participate in attention as merged `C -> 1..2` PHOTON slots
    with 2nd-order Cumulant / Bessel-I0 logit (`tau=0.0`, zero tunable scalars!)
  - Speculative decoding OFF (pure deterministic greedy K=1)

Usage:
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe -u D:/works/photon-r/scripts/run_v09_photon_semigroup_heldout_5070ti.py --dual-slot 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import proto_val_photon_semigroup_5070ti as pv_sg  # noqa: E402
import run_qwen35_5070ti_bench as base  # noqa: E402
import run_qwen35_mainstream_bench_5070ti as ms  # noqa: E402
import run_v08_audit_remediation_5070ti as aud  # noqa: E402
import run_v09_heldout_locked_5070ti as ho_v09  # noqa: E402

FIG_DIR = ROOT_DIR / "figures" / "measured"
FROZEN_V08_JSON = FIG_DIR / "qwen35_5070ti_v08_heldout_report.json"
V09_NOBG_JSON = FIG_DIR / "qwen35_5070ti_v09_heldout_locked.json"
OUT_JSON = FIG_DIR / "qwen35_5070ti_v09_photon_semigroup_heldout.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dual-slot", type=int, choices=[0, 1], default=0)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--parent-group", type=int, default=16)
    ap.add_argument("--parent-beam", type=int, default=64)
    ap.add_argument("--tau-bg", type=float, default=0.0)
    args = ap.parse_args()
    dual_slot = bool(args.dual_slot)

    frozen_v08 = json.loads(FROZEN_V08_JSON.read_text(encoding="utf-8"))
    frozen_items_meta: list[dict[str, Any]] = frozen_v08["items"]
    frozen_by_id = {r["id"]: r for r in frozen_items_meta}
    frozen_order = [r["id"] for r in frozen_items_meta]
    v09_nobg_by_id = {}
    if V09_NOBG_JSON.exists():
        v09_nobg_by_id = {r["id"]: r for r in json.loads(V09_NOBG_JSON.read_text(encoding="utf-8")).get("items", [])}

    locked_cfg = {
        "name": f"lux_v09_photon_semigroup_{'dual2' if dual_slot else 'cum1'}_c{args.block_size}",
        "evaluation_role": "2nd confirmatory Held-Out evaluation (locked strictly on Disjoint Proto-Val 45 + PHOTON fidelity)",
        "base_weights": "100% frozen BF16",
        "gdn_layers_intact": "24/24 (0 Co-Refresh, 0 state reset)",
        "full_attn_layers_retained": "8/8 (ALL full-attention layers)",
        "block_size": int(args.block_size),
        "parent_group": int(args.parent_group),
        "parent_beam": int(args.parent_beam),
        "dual_slot": dual_slot,
        "bg_mode": "cumulant",
        "cumulant_clip": 4.0,
        "tau_bg": float(args.tau_bg),
        "cold_raw_backing": "tq4_mse_v4",
        "sink_tokens": 64,
        "recent_window": 128,
        "dense_first_n_kv_layers": 2,
        "decode_top_k_tokens": 2048,
        "speculative_decoding": False,
    }

    device = torch.device("cuda:0")
    model, tok, profile = base.load_qwen35_4b(device)

    lb1_dev = ms.build_longbench_v1_items(tok, n_per_task=6)
    lb2_std_dev, lb2_ult_dev = ms.build_longbench_v2_items(tok)
    ruler_dev = ms.build_ruler_32k_items(tok, target_tokens=32_768)
    dev_ids = {it["id"] for it in (lb1_dev + lb2_std_dev + lb2_ult_dev + ruler_dev)}

    all_ho = aud.build_heldout_items(tok, dev_ids)
    ho_by_id = {it["id"]: it for it in all_ho}
    ho_items = [ho_by_id[fid] for fid in frozen_order]
    assert len(ho_items) == 107

    records_by_id: dict[str, dict[str, Any]] = {}
    ruler_records: list[dict[str, Any]] = []
    if OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        if prev.get("locked_config", {}).get("name") == locked_cfg["name"]:
            for r in prev.get("items", []):
                records_by_id[r["id"]] = r
            ruler_records = prev.get("ruler_32k", {}).get("items", [])
            print(f"[RESUME] Loaded {len(records_by_id)}/107 items from {OUT_JSON.name}")

    t_start = time.perf_counter()
    for idx, it in enumerate(ho_items, 1):
        if it["id"] in records_by_id:
            continue
        if it["metric"] == "mcq":
            it = {**it, "max_new_tokens": 64}
        ref = frozen_by_id[it["id"]]
        nb_ref = v09_nobg_by_id.get(it["id"], {})
        is_ultra = (it["group"] == "LBv2_Ultra")

        pred, meta = pv_sg.run_photon_semigroup_arm(
            model,
            tok,
            profile,
            it,
            device,
            block_size=args.block_size,
            parent_group=args.parent_group,
            parent_beam=args.parent_beam,
            dual_slot=dual_slot,
            bg_mode="cumulant",
            cumulant_clip=4.0,
            tau_bg=args.tau_bg,
            decode_top_k_tokens=2048,
            dense_first_n_kv_layers=2,
            sink_tokens=64,
            recent_window=128,
            use_tq=True,
            tq_fmt="tq4_mse_v4",
            chunk_size=2048,
            measure_routing_overlap=is_ultra,
        )
        vram_gib = float(meta.get("peak_vram_gib") or 0.0)
        is_oom = bool(meta.get("oom", False)) or (vram_gib > 15.90)
        sc = 0.0 if is_oom else aud.score_item_audit(it["metric"], pred, it["answers"])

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
            "v09_nobg_score": nb_ref.get("lux_v09_score"),
            "lux_v09_oom": is_oom,
            "lux_v09_score": round(float(sc), 2),
            "lux_v09_pred": pred[:240],
            "lux_v09_vram_gib": round(vram_gib, 2),
            "lux_v09_ttft_s": meta.get("ttft_s"),
            "lux_v09_kv_total_mib": meta.get("kv_total_mib"),
            "lux_v09_summary_mib": meta.get("summary_mib"),
            "lux_v09_comp_x": meta.get("kv_comp_x"),
            "hier_routing_overlap": meta.get("hier_routing_overlap"),
        }
        records_by_id[it["id"]] = rec
        ordered = [records_by_id[fid] for fid in frozen_order if fid in records_by_id]
        summary = ho_v09.summarize_locked_heldout(ordered)

        OUT_JSON.write_text(
            json.dumps(
                {
                    "suite_label": "Frozen-HeldOut-107-Confirmatory-PhotonSemigroup",
                    "model_id": "Qwen/Qwen3.5-4B",
                    "locked_config": locked_cfg,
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
        ov_s = f" | ov={meta['hier_routing_overlap']:.4f}" if "hier_routing_overlap" in meta else ""
        print(
            f"[{len(ordered):3d}/107] {it['group']:17s} L={rec['prompt_tokens']:6d} | "
            f"FullKV={fk_tag} | v0.8={ref['lux_v08_score']:5.1f} | noBG={str(nb_ref.get('lux_v09_score')):5s} | "
            f"PHOTON={rec['lux_v09_score']:5.1f} | VRAM={vram_gib:5.2f}GiB | {meta.get('kv_comp_x')}x{ov_s}"
        )

    # Leak-Free RULER* 32K
    print("\n=== Leak-Free RULER* 32K (PHOTON Semigroup Locked Config) ===")
    done_r = {r["id"] for r in ruler_records}
    for r_it in ruler_dev:
        if r_it["id"] in done_r:
            continue
        pred_r, meta_r = pv_sg.run_photon_semigroup_arm(
            model, tok, profile, r_it, device,
            block_size=args.block_size, parent_group=args.parent_group, parent_beam=args.parent_beam,
            dual_slot=dual_slot, bg_mode="cumulant", cumulant_clip=4.0, tau_bg=args.tau_bg,
            decode_top_k_tokens=2048, dense_first_n_kv_layers=2, sink_tokens=64, recent_window=128,
        )
        sc_r = aud.score_item_audit(r_it["metric"], pred_r, r_it["answers"])
        ruler_records.append({"id": r_it["id"], "group": r_it["group"], "score": round(float(sc_r), 2), "pred": pred_r[:180], **meta_r})
        print(f"  [RULER 32K] {r_it['group']:16s} {r_it['id']} | score={sc_r:5.1f} | VRAM={meta_r['peak_vram_gib']:.2f}GiB")

    ruler_summary = {
        g: round(float(np.mean([r["score"] for r in ruler_records if r["group"] == g])), 2)
        for g in ("RULER_VT", "RULER_NIAH_MV", "RULER_FWE")
        if any(r["group"] == g for r in ruler_records)
    }
    if ruler_records:
        ruler_summary["overall_mean"] = round(float(np.mean([r["score"] for r in ruler_records])), 2)

    ordered = [records_by_id[fid] for fid in frozen_order if fid in records_by_id]
    final_summary = ho_v09.summarize_locked_heldout(ordered)
    OUT_JSON.write_text(
        json.dumps(
            {
                "suite_label": "Frozen-HeldOut-107-Confirmatory-PhotonSemigroup",
                "model_id": "Qwen/Qwen3.5-4B",
                "locked_config": locked_cfg,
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
    print("PHOTON SEMIGROUP CONFIRMATORY FROZEN HELD-OUT 107 SUMMARY")
    print("=" * 78)
    print(json.dumps(final_summary, indent=2))
    print("\nRULER* 32K:", json.dumps(ruler_summary, indent=2))


if __name__ == "__main__":
    main()

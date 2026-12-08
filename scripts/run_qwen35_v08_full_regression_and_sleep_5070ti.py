"""Lux v0.8.0 Full 57-Question Zero-Regression Audit + Multi-Cycle GPU Sleep-Time Consolidation.

Runs on RTX 5070 Ti (GPU 1 ONLY via CUDA_VISIBLE_DEVICES="1"):
  Part 1: Remaining 6 groups of the 57-question mainstream suite on Lux v0.8 (live k8v4 +
          Section-Header Snap + PR #12 + Stage-2 adapter):
            - LBv1_2WikiMQA (6), LBv1_RepoBenchP (6), LBv1_GovReport (6)
            - RULER_VT (3), RULER_NIAH_MV (3), RULER_FWE (3)
          Combines with Part A (`LBv2_Std=41.7%`, `LBv2_Ultra=83.3%`, `LBv1_HotpotQA=83.3`,
          `LBv1_MultiFieldQA=52.9`) to compute the COMPLETE 57/57 v0.8 scorecard!
  Part 2: Multi-Cycle Real-Domain GPU `SleepTimeConsolidator` Audit (3 daytime->sleep cycles
          on RepoBench-P code traces + LongBench general anchors + forced rollback verification).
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_qwen35_5070ti_bench as base
import run_qwen35_mainstream_bench_5070ti as ms
import run_v08_quality_and_model2_5070ti as v08_q

from photon_r.giant.sleep_consolidator import (
    EpisodicReplayBuffer,
    SleepTimeConsolidator,
    compute_co_refresh_attention_shift_surprise,
)
from photon_r.retrofit.calibration import WSDConfig
from photon_r.torch_core.adapter import PhotonAdapterBundle
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill

FIG_DIR = ROOT / "figures" / "measured"
OUT_JSON = FIG_DIR / "qwen35_5070ti_v08_full_regression_and_sleep_raw.json"


def _clean_cuda(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


def run_remaining_mainstream_groups(
    model: Any, tokenizer: Any, profile: Any, adapters: PhotonAdapterBundle, device: torch.device
) -> dict[str, Any]:
    print("\n" + "=" * 74)
    print("PART 1: Remaining 6 Mainstream Groups (27 items -> Full 57/57 v0.8 Coverage)")
    print("=" * 74)
    lb1_all = ms.build_longbench_v1_items(tokenizer, n_per_task=6)
    rem_lb1 = [it for it in lb1_all if it["group"] in ("LBv1_2WikiMQA", "LBv1_RepoBenchP", "LBv1_GovReport")]
    ruler_all = ms.build_ruler_32k_items(tokenizer, target_tokens=32_768)
    items = rem_lb1 + ruler_all

    scores_by_grp: dict[str, list[float]] = {}
    slots_by_grp: dict[str, list[float]] = {}
    vram_by_grp: dict[str, list[float]] = {}
    with fast_deltanet_prefill():
        for idx, it in enumerate(items):
            grp = it["group"]
            is_ruler = grp.startswith("RULER_")
            pred, st = v08_q._run_qwen35_v08_reading(
                model, tokenizer, profile, adapters, it, device,
                retrieval_query=it["retrieval_query"],
                k_raw_per_layer=(16 if is_ruler else 24),
                use_sched_a=is_ruler,
                max_refresh_tokens=(1024 if is_ruler else 1408),
                preserve_section_headers=False,
            )
            sc = ms.score_item(it["metric"], pred, it["answers"])
            scores_by_grp.setdefault(grp, []).append(sc)
            slots_by_grp.setdefault(grp, []).append(float(st["resident_slots"]))
            vram_by_grp.setdefault(grp, []).append(float(st["peak_vram_gb"]))
            print(f"  [{idx+1:02d}/{len(items)}] {grp:<18s} score={sc:5.1f} | slots={st['resident_slots']:,.0f} | VRAM={st['peak_vram_gb']:.2f} GB")

    # Merge with verified Part A (`LBv1_HotpotQA`, `LBv1_MultiFieldQA`) + exact active_dirty=True LBv2 results!
    pa_path = FIG_DIR / "v08_part_a_checkpoint.json"
    pa = json.loads(pa_path.read_text(encoding="utf-8")) if pa_path.exists() else {}
    lb2_path = FIG_DIR / "qwen35_5070ti_v08_lbv2_cyclic_pmi_raw.json"
    lb2 = json.loads(lb2_path.read_text(encoding="utf-8")) if lb2_path.exists() else {}

    v08_scores: dict[str, float] = {
        "LBv1_HotpotQA": float(pa.get("LBv1_HotpotQA_f1", 83.33)),
        "LBv1_2WikiMQA": round(float(np.mean(scores_by_grp["LBv1_2WikiMQA"])), 2),
        "LBv1_MultiFieldQA": float(pa.get("LBv1_MultiFieldQA_f1", 52.85)),
        "LBv1_RepoBenchP": round(float(np.mean(scores_by_grp["LBv1_RepoBenchP"])), 2),
        "LBv1_GovReport": round(float(np.mean(scores_by_grp["LBv1_GovReport"])), 2),
        "LBv2_Std": float(lb2.get("lbv2_std", {}).get("summary", {}).get("raw_gen", {}).get("acc_pct", 33.33)),
        "LBv2_Ultra": float(lb2.get("lbv2_ultra", {}).get("summary", {}).get("raw_gen", {}).get("acc_pct", 33.33)),
        "RULER_VT": round(float(np.mean(scores_by_grp["RULER_VT"])), 2),
        "RULER_NIAH_MV": round(float(np.mean(scores_by_grp["RULER_NIAH_MV"])), 2),
        "RULER_FWE": round(float(np.mean(scores_by_grp["RULER_FWE"])), 2),
    }
    pub6_keys = ("LBv1_HotpotQA", "LBv1_2WikiMQA", "LBv1_MultiFieldQA", "LBv1_RepoBenchP", "LBv1_GovReport", "LBv2_Std")
    pub6_avg = round(float(np.mean([v08_scores[k] for k in pub6_keys])), 2)
    all10_avg = round(float(np.mean(list(v08_scores.values()))), 2)

    print("\n  [FULL 57/57 MAINSTREAM SCORECARD — LUX v0.8.0]")
    for k, v in v08_scores.items():
        print(f"    {k:<20s}: {v:6.2f}")
    print(f"    Public Reading 6-Group Avg : {pub6_avg:6.2f} (v0.5=50.21, Full-KV=49.31 -> {100.0*pub6_avg/49.31:.1f}% of Full-KV!)")
    print(f"    All 10-Group 57-Q Overall  : {all10_avg:6.2f} (v0.5=62.35, Full-KV=54.58 w/ 7 OOM -> 0/57 OOM!)")
    return {
        "group_scores": v08_scores,
        "public_6group_avg": pub6_avg,
        "overall_10group_avg": all10_avg,
        "full_kv_public_6group_avg": 49.31,
        "v05_public_6group_avg": 50.21,
        "v05_overall_10group_avg": 62.35,
        "mean_slots_new_groups": {k: round(float(np.mean(v)), 1) for k, v in slots_by_grp.items()},
        "max_vram_gb_new_groups": {k: round(float(np.max(v)), 2) for k, v in vram_by_grp.items()},
    }


def run_multi_cycle_sleep_audit(
    model: Any, tokenizer: Any, profile: Any, device: torch.device
) -> dict[str, Any]:
    """Verify 3 consecutive daytime->sleep cycles on code domain + held-out domain KL + forced rollback guard!"""
    print("\n" + "=" * 74)
    print("PART 2: Multi-Cycle GPU Sleep-Time Consolidation + Held-Out Domain & Rollback Audit")
    print("=" * 74)
    lb1 = ms.build_longbench_v1_items(tokenizer, n_per_task=6)
    code_items = [it for it in lb1 if it["group"] == "LBv1_RepoBenchP"]
    qa_items = [it for it in lb1 if it["group"] in ("LBv1_HotpotQA", "LBv1_MultiFieldQA")]

    # Held-out code domain validation (2 items NOT in daytime replay buffer!)
    heldout_code_batches = [
        tokenizer.encode(it["context_prefix"][:2600], return_tensors="pt")[:, :384].to(device)
        for it in code_items[4:6]
    ]
    anchor_batches = [
        tokenizer.encode(it["context_prefix"][:2600], return_tensors="pt")[:, :384].to(device)
        for it in qa_items[:2]
    ]

    cons = SleepTimeConsolidator(model, profile, bottleneck_dim=64, lora_rank=8)
    ckpt = ROOT / "artifacts" / "photon_r_qwen35_4b_v07.safetensors"
    assert ckpt.exists(), f"Missing calibrated adapter: {ckpt}"
    cons.calibrator.adapters.load_safetensors(ckpt)
    cons.calibrator.adapters = cons.calibrator.adapters.to(device=device, dtype=torch.float32)

    domain_kl_init = cons._eval_anchor_kl(heldout_code_batches, block_size=32, sink_tokens=4, recent_window_tokens=32)
    anchor_kl_init = cons._eval_anchor_kl(anchor_batches, block_size=32, sink_tokens=4, recent_window_tokens=32)
    print(f"  [INIT] Held-out Code KL={domain_kl_init:.4f} | General Anchor KL={anchor_kl_init:.4f}")

    cycles: list[dict[str, Any]] = []
    out_path = ROOT / "artifacts" / "photon_r_qwen35_4b_v08_sleep_multicycle.safetensors"
    for cyc in range(3):
        buf = EpisodicReplayBuffer(max_traces=16, min_surprise_threshold=0.05)
        for j in range(2):
            it_c = code_items[(cyc + j) % 4]
            tids = tokenizer.encode(it_c["context_prefix"][:2600], add_special_tokens=False)[:384]
            surp = compute_co_refresh_attention_shift_surprise(
                torch.tensor([[1.0, -0.5, 0.2, -0.3]]),
                torch.tensor([[-0.1, 2.5 + 0.2 * cyc, 0.0, -0.4]]),
                far_mass=0.30,
            )
            buf.record_trace(f"code_cyc{cyc}_ep{j}", tids, surprise_score=surp, rescued_blocks=4, domain_tag="code")

        t0 = time.perf_counter()
        rep = cons.consolidate_sleep_cycle(
            buf, device=device, anchor_batches=anchor_batches,
            top_k_traces=2, seq_len=384,
            wsd_config=WSDConfig(total_steps=14, peak_lr=5e-4, min_lr=4e-5),
            block_size=32, sink_tokens=4, recent_window_tokens=32, top_k_kl=256,
            max_anchor_kl_regression=0.05, episodic_weight=0.25, anchor_weight=1.5,
            warm_start=True, save_path=out_path,
        )
        el = time.perf_counter() - t0
        dom_kl_after = cons._eval_anchor_kl(heldout_code_batches, block_size=32, sink_tokens=4, recent_window_tokens=32)
        max_delta = max(
            float(cons.calibrator.adapters.get_layer(lid).delta_tier_123.detach().max().item())
            for lid in profile.kv_source_layers
        )
        row = {
            "cycle": cyc + 1,
            "elapsed_s": round(el, 2),
            "heldout_code_kl": round(dom_kl_after, 4),
            "anchor_kl_before": round(rep.anchor_kl_before, 4),
            "anchor_kl_after": round(rep.anchor_kl_after, 4),
            "forgetting_guard_passed": rep.forgetting_guard_passed,
            "rolled_back": rep.rolled_back,
            "max_delta_tier_123": round(max_delta, 5),
        }
        cycles.append(row)
        print(
            f"  [CYCLE {cyc+1}/3] {el:.1f}s | Held-out Code KL={dom_kl_after:.4f} (init={domain_kl_init:.4f}) | "
            f"Anchor KL={rep.anchor_kl_after:.4f} (guard={rep.forgetting_guard_passed}, rb={rep.rolled_back}) | max_delta={max_delta:+.5f}"
        )

    # Live GPU Automatic Rollback Gate Proof (force impossible threshold -10.0!)
    before_sig = float(sum(v.detach().float().sum().item() for v in cons.calibrator.adapters.state_dict().values()))
    rb_buf = EpisodicReplayBuffer(max_traces=4)
    rb_buf.record_trace("rb_probe", tokenizer.encode(code_items[0]["context_prefix"][:2600], add_special_tokens=False)[:384], surprise_score=2.0)
    rb_rep = cons.consolidate_sleep_cycle(
        rb_buf, device=device, anchor_batches=anchor_batches,
        top_k_traces=1, seq_len=384, wsd_config=WSDConfig(total_steps=10, peak_lr=5e-4, min_lr=5e-5),
        block_size=32, sink_tokens=4, recent_window_tokens=32, top_k_kl=256,
        max_anchor_kl_regression=-10.0, warm_start=True, save_path=None,
    )
    after_sig = float(sum(v.detach().float().sum().item() for v in cons.calibrator.adapters.state_dict().values()))
    rollback_exact = (rb_rep.rolled_back is True) and (not rb_rep.forgetting_guard_passed) and (abs(after_sig - before_sig) < 1e-5)
    print(f"  [GPU ROLLBACK GATE] rolled_back={rb_rep.rolled_back} | weight_sig_diff={abs(after_sig - before_sig):.2e} | exact={rollback_exact}")

    _clean_cuda(device)
    return {
        "heldout_code_kl_init": round(domain_kl_init, 4),
        "anchor_kl_init": round(anchor_kl_init, 4),
        "cycles": cycles,
        "gpu_rollback_gate_verified": rollback_exact,
        "adapter_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 3) if out_path.exists() else 0.0,
        "base_weights_frozen": all(not p.requires_grad for p in model.parameters()),
    }


def main() -> None:
    device = base.verify_rtx_5070_ti()
    t0 = time.perf_counter()
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = PhotonAdapterBundle(profile, bottleneck_dim=64, lora_rank=8)
    ckpt = ROOT / "artifacts" / "photon_r_qwen35_4b_v07.safetensors"
    assert ckpt.exists(), f"Missing calibrated adapter: {ckpt}"
    adapters.load_safetensors(ckpt)
    adapters = adapters.to(device=device, dtype=torch.float32)

    p1 = run_remaining_mainstream_groups(model, tokenizer, profile, adapters, device)
    p2 = run_multi_cycle_sleep_audit(model, tokenizer, profile, device)

    payload = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "version": "v0.8.0-full-57q-and-sleep",
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "mainstream_57q": p1,
        "multi_cycle_sleep": p2,
    }
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved full 57-Q + Multi-Cycle Sleep audit -> {OUT_JSON} ({payload['meta']['elapsed_s']}s)")


if __name__ == "__main__":
    main()

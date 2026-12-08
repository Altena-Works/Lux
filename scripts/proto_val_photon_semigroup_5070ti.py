"""Disjoint `Proto-Val` 45-Item Benchmark for PHOTON Hierarchical Multi-Token Merging (`C -> 1..2` Slots).

Compares side-by-side against saved baselines (`full_kv`, `bm25_rag`, `lux_v08`, `A_v09_nobg` = `lux_tq_quest_dec2k`)
on the EXACT same 45 strictly disjoint `Proto-Val` items (0 overlap with Dev-57 and Frozen Held-Out 107):
  1. `B_jensen_c16`        : PHOTON `C=16->1` Semigroup merged bg (`+log n`, Jensen lower bound, `tau=0`) + 2-Stage Local Expansion
  2. `C_cumulant_c16`      : PHOTON `C=16->1` Semigroup Cumulant / Bessel-I0 merged bg (`tau=0`) + 2-Stage Local Expansion
  3. `D_dualslot_cum_c16`  : PHOTON `C=16->2` Dual-Slot (1 exact peak + 1 Cumulant residual, `tau=0`) + 2-Stage Local Expansion
  4. `NEG_pure_merge_c8`   : Negative Control — Pure Multi-Token Merging ONLY (`C=8->2` Dual-Slot Cumulant, 0 raw expansion in decode!)

Also logs 2-stage Hierarchical Semigroup Routing overlap vs flat Quest Top-2K on 75K–105K `LBv2_Ultra` items!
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
from transformers import DynamicCache

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import proto_photon_semigroup_diag_5070ti as diag  # noqa: E402
import proto_val_dataset as pvd  # noqa: E402
import run_qwen35_5070ti_bench as base  # noqa: E402
import run_v08_audit_remediation_5070ti as aud  # noqa: E402

from photon_r.engine.runtime import _forward_compact_outputs  # noqa: E402
from photon_r.retrofit.hf_proxy import locate_decoder_layers  # noqa: E402
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill  # noqa: E402
from photon_r.torch_core.photon_semigroup_kv import PhotonSemigroupPagedKVCache  # noqa: E402
from photon_r.torch_core.rope_ops import RoPESpec, yarn_frequencies_torch  # noqa: E402
from photon_r.torch_core.turboquant_kv import TurboQuantCodec  # noqa: E402

BASE_PV_JSON = ROOT_DIR / "figures" / "measured" / "proto_val_45_qwen35_5070ti.json"
OUT_JSON = ROOT_DIR / "figures" / "measured" / "proto_val_45_photon_semigroup_5070ti.json"


@torch.no_grad()
def run_photon_semigroup_arm(
    model,
    tokenizer,
    profile,
    it: dict[str, Any],
    device: torch.device,
    *,
    block_size: int = 16,
    parent_group: int = 16,
    parent_beam: int = 64,
    dual_slot: bool = False,
    bg_mode: str = "cumulant",
    cumulant_clip: float = 4.0,
    tau_bg: float = 0.0,
    decode_top_k_tokens: int = 2048,
    dense_first_n_kv_layers: int = 2,
    sink_tokens: int = 64,
    recent_window: int = 128,
    use_tq: bool = True,
    tq_fmt: str = "tq4_mse_v4",
    chunk_size: int = 2048,
    measure_routing_overlap: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Run PHOTON Hierarchical Semigroup Multi-Token Merging (`C -> 1..2` Slots) + Local Expansion (0 GDN reset)."""
    aud._clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)
    full_prompt = it["context_prefix"] + it["query_suffix"]
    ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(ids.shape[1])
    max_new = int(it["max_new_tokens"])

    top_k_blocks = 0 if decode_top_k_tokens == 0 else max(8, decode_top_k_tokens // block_size)
    codec = TurboQuantCodec(profile.head_dim, fmt=tq_fmt, device=device, dtype=torch.bfloat16) if use_tq else None
    layers = locate_decoder_layers(model)
    spec = RoPESpec(head_dim=profile.head_dim, rotary_dim=profile.rotary_dim, rope_theta=profile.rope_theta)
    omega = yarn_frequencies_torch(spec, device=device)

    wrappers: dict[int, diag.PhotonSemigroupWrapper] = {}
    caches: dict[int, PhotonSemigroupPagedKVCache] = {}
    for rank_i, lid in enumerate(profile.kv_source_layers):
        kc = PhotonSemigroupPagedKVCache(
            block_size=block_size,
            parent_group=parent_group,
            sink_tokens=sink_tokens,
            recent_window=recent_window,
            codec=codec,
            offload_raw_to_cpu=False,
            dual_slot=dual_slot,
            bg_mode=bg_mode,
            cumulant_clip=cumulant_clip,
            tau_bg=tau_bg,
            parent_beam=parent_beam,
            use_hierarchical_routing=True,
            drop_raw_backing=False,
        )
        w = diag.PhotonSemigroupWrapper(
            layers[lid].self_attn,
            lid,
            rank_i,
            spec,
            omega,
            kc,
            decode_top_k_blocks=top_k_blocks,
            dense_first_n_kv_layers=dense_first_n_kv_layers,
            merge_during_prefill=False,
        )
        layers[lid].self_attn = w
        wrappers[lid] = w
        caches[lid] = kc

    text_cfg = getattr(model.config, "text_config", model.config)
    hf_cache = DynamicCache(config=text_cfg)
    t0 = time.perf_counter()
    routing_ov_vals: list[float] = []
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
        for w in wrappers.values():
            w.use_sparse_now = True
        torch.cuda.synchronize(device)
        ttft = time.perf_counter() - t0
        first_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        del out
        gen = [first_tok]
        cur_pos = prompt_len
        for dec_i in range(max_new - 1):
            if gen[-1] == tokenizer.eos_token_id:
                break
            od = _forward_compact_outputs(
                model,
                torch.tensor([[gen[-1]]], device=device, dtype=torch.long),
                torch.tensor([[cur_pos]], device=device, dtype=torch.long),
                need_logits=True, need_hidden_states=False,
                extra_kwargs={"cache": hf_cache, "use_cache": True},
            )
            gen.append(int(od.logits[:, -1, :].argmax(dim=-1).item()))
            if measure_routing_overlap and dec_i == 0 and top_k_blocks > 0:
                for lid, w in wrappers.items():
                    if w.kv_rank_idx >= dense_first_n_kv_layers and w.last_q_rot is not None:
                        kc = caches[lid]
                        if kc.num_blocks > top_k_blocks:
                            f_ids = kc.select_topk_blocks_hierarchical(w.last_q_rot, top_k_blocks=top_k_blocks, force_flat=True)
                            h_ids = kc.select_topk_blocks_hierarchical(w.last_q_rot, top_k_blocks=top_k_blocks, force_flat=False)
                            for hi in range(f_ids.shape[1]):
                                sf = set(f_ids[0, hi].tolist())
                                sh = set(h_ids[0, hi].tolist())
                                routing_ov_vals.append(len(sf & sh) / max(1, len(sf)))
            cur_pos += 1
        torch.cuda.synchronize(device)
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        mem_tot = sum(c.nbytes_summary()["total_bytes"] for c in caches.values())
        mem_sum = sum(c.nbytes_summary()["summary_bytes"] for c in caches.values())
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if "out of memory" not in str(exc).lower():
            raise
        for lid, w in wrappers.items():
            layers[lid].self_attn = w.orig_attn
        del caches, wrappers, codec, hf_cache
        aud._clean_cuda(device)
        return "", {"oom": True, "prompt_tokens": prompt_len, "ttft_s": None, "peak_vram_gib": 16.0, "kv_total_mib": None, "summary_mib": None, "kv_comp_x": None}
    finally:
        for lid, w in list(wrappers.items()):
            if layers[lid].self_attn is w:
                layers[lid].self_attn = w.orig_attn
        try:
            del caches, wrappers, codec, hf_cache
        except UnboundLocalError:
            pass
        aud._clean_cuda(device)

    bf16_kv_b = prompt_len * 32768
    meta: dict[str, Any] = {
        "oom": bool(peak_gib > 15.90),
        "prompt_tokens": prompt_len,
        "ttft_s": round(ttft, 2),
        "peak_vram_gib": round(peak_gib, 2),
        "kv_total_mib": round(mem_tot / (1024**2), 2),
        "summary_mib": round(mem_sum / (1024**2), 2),
        "kv_comp_x": round(bf16_kv_b / max(1, mem_tot), 2),
    }
    if routing_ov_vals:
        meta["hier_routing_overlap"] = round(float(np.mean(routing_ov_vals)), 4)
    return tokenizer.decode(gen, skip_special_tokens=True).strip(), meta


def summarize(records: list[dict[str, Any]], arms: list[str]) -> dict[str, Any]:
    group_order = ["LBv1_HotpotQA", "LBv1_2WikiMQA", "LBv1_MultiFieldQA", "LBv1_RepoBenchP", "LBv2_Std", "LBv2_Ultra"]
    groups: dict[str, Any] = {}
    for g in group_order:
        rows = [r for r in records if r["group"] == g]
        if not rows:
            continue
        gi: dict[str, Any] = {"n": len(rows)}
        for arm in arms:
            vals = [float(r[arm]["score"]) for r in rows if arm in r]
            gi[f"{arm}_mean"] = round(float(np.mean(vals)), 2) if vals else None
        groups[g] = gi

    lb1 = [r for r in records if r["group"].startswith("LBv1_")]
    non_oom = [r for r in records if not r.get("full_kv", {}).get("oom", False)]
    pooled: dict[str, Any] = {"all_n": len(records), "non_oom_n": len(non_oom), "lb1_n": len(lb1)}
    for arm in arms:
        v_lb1 = [float(r[arm]["score"]) for r in lb1 if arm in r]
        v_no = [float(r[arm]["score"]) for r in non_oom if arm in r]
        v_all = [float(r[arm]["score"]) for r in records if arm in r]
        pooled[f"{arm}_lb1_mean"] = round(float(np.mean(v_lb1)), 2) if v_lb1 else None
        pooled[f"{arm}_non_oom_mean"] = round(float(np.mean(v_no)), 2) if v_no else None
        pooled[f"{arm}_all_mean"] = round(float(np.mean(v_all)), 2) if v_all else None
        if arm not in ("full_kv", "bm25_rag", "lux_v08", "A_v09_nobg") and v_lb1:
            a_lb1 = [float(r["A_v09_nobg"]["score"]) for r in lb1 if "A_v09_nobg" in r]
            if len(a_lb1) == len(v_lb1):
                pooled[f"{arm}_vs_A_v09_lb1"] = aud.paired_stats(v_lb1, a_lb1)
            f_lb1 = [float(r["full_kv"]["score"]) for r in lb1 if "full_kv" in r]
            if len(f_lb1) == len(v_lb1):
                pooled[f"{arm}_vs_fullkv_lb1"] = aud.paired_stats(v_lb1, f_lb1)
    return {"groups": groups, "pooled": pooled}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arms",
        type=str,
        default="C_cumulant_c16,D_dualslot_cum_c16,B_jensen_c16,NEG_pure_merge_c8",
    )
    args = ap.parse_args()
    new_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    all_arms = ["full_kv", "bm25_rag", "lux_v08", "A_v09_nobg"] + new_arms

    device = torch.device("cuda:0")
    model, tok, profile = base.load_qwen35_4b(device)
    items = pvd.build_proto_val_items(tok)

    # Seed baseline arms from existing Disjoint Proto-Val 45 checkpoint!
    base_blob = json.loads(BASE_PV_JSON.read_text(encoding="utf-8"))
    base_by_id = {r["id"]: r for r in base_blob["items"]}

    records_by_id: dict[str, dict[str, Any]] = {}
    if OUT_JSON.exists():
        prev = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        for r in prev.get("items", []):
            records_by_id[r["id"]] = r
        print(f"Resumed {len(records_by_id)} records from {OUT_JSON.name}")

    t_start = time.perf_counter()
    for idx, it in enumerate(items, 1):
        b_rec = base_by_id[it["id"]]
        rec = records_by_id.get(
            it["id"],
            {
                "id": it["id"],
                "group": it["group"],
                "metric": it["metric"],
                "answers": it["answers"],
                "full_kv": b_rec["full_kv"],
                "bm25_rag": b_rec["bm25_rag"],
                "lux_v08": b_rec["lux_v08"],
                "A_v09_nobg": b_rec["lux_tq_quest_dec2k"],
            },
        )
        changed = False
        is_ultra = (it["group"] == "LBv2_Ultra")
        for arm in new_arms:
            if arm in rec:
                continue
            if arm == "C_cumulant_c16":
                pred, meta = run_photon_semigroup_arm(
                    model, tok, profile, it, device,
                    block_size=16, parent_group=16, parent_beam=64,
                    dual_slot=False, bg_mode="cumulant", cumulant_clip=4.0, tau_bg=0.0,
                    decode_top_k_tokens=2048, dense_first_n_kv_layers=2,
                    measure_routing_overlap=is_ultra,
                )
            elif arm == "D_dualslot_cum_c16":
                pred, meta = run_photon_semigroup_arm(
                    model, tok, profile, it, device,
                    block_size=16, parent_group=16, parent_beam=64,
                    dual_slot=True, bg_mode="cumulant", cumulant_clip=4.0, tau_bg=0.0,
                    decode_top_k_tokens=2048, dense_first_n_kv_layers=2,
                    measure_routing_overlap=False,
                )
            elif arm == "B_jensen_c16":
                pred, meta = run_photon_semigroup_arm(
                    model, tok, profile, it, device,
                    block_size=16, parent_group=16, parent_beam=64,
                    dual_slot=False, bg_mode="jensen", tau_bg=0.0,
                    decode_top_k_tokens=2048, dense_first_n_kv_layers=2,
                )
            elif arm == "NEG_pure_merge_c8":
                # Negative Control: Pure multi-token merging ONLY during decode (0 raw expansion!)
                pred, meta = run_photon_semigroup_arm(
                    model, tok, profile, it, device,
                    block_size=8, parent_group=16, parent_beam=64,
                    dual_slot=True, bg_mode="cumulant", cumulant_clip=4.0, tau_bg=0.0,
                    decode_top_k_tokens=0, dense_first_n_kv_layers=0,
                )
            else:
                raise ValueError(arm)
            sc = 0.0 if meta.get("oom") else aud.score_item_audit(it["metric"], pred, it["answers"])
            rec[arm] = {"score": round(float(sc), 2), "pred": pred[:180], **meta}
            changed = True

        records_by_id[it["id"]] = rec
        parts = [f"[{idx:2d}/45] {it['group']:17s}"]
        for arm in all_arms:
            ar = rec[arm]
            tag = "OOM" if ar.get("oom") else f"{ar['score']:5.1f}"
            parts.append(f"{arm}={tag}")
        if is_ultra and "C_cumulant_c16" in rec and "hier_routing_overlap" in rec["C_cumulant_c16"]:
            parts.append(f"ov={rec['C_cumulant_c16']['hier_routing_overlap']:.4f}")
        print(" | ".join(parts))

        if changed:
            ordered = [records_by_id[x["id"]] for x in items if x["id"] in records_by_id]
            OUT_JSON.write_text(
                json.dumps(
                    {
                        "suite_label": "Disjoint-ProtoVal-45-PhotonSemigroup",
                        "arms": all_arms,
                        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
                        "summary": summarize(ordered, all_arms),
                        "items": ordered,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    ordered = [records_by_id[x["id"]] for x in items if x["id"] in records_by_id]
    summ = summarize(ordered, all_arms)
    print("\n" + "=" * 78)
    print("DISJOINT PROTO-VAL 45 — PHOTON SEMIGROUP MERGING SUMMARY")
    print("=" * 78)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()

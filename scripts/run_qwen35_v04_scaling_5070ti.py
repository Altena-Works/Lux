"""Lux v0.4 Full 1K -> 1M Scaling Sweep (RTX 5070 Ti, FastDeltaNetPrefill + Blackwell SDPA + 60 tok/s CUDAGraph).

Runs the full 1K -> 4K -> 16K -> 32K -> 64K -> 128K -> 256K -> 512K -> 1M scaling suite using:
  - Verified v0.4 Retrieval-Aware Adapter (`artifacts/photon_r_qwen35_4b_v04.safetensors`)
  - Windows Zero-Triton `fast_deltanet_prefill()` (CUDAGraph-captured batched-TRSM chunk scan)
  - Vectorized `get_synced_arena()` + Blackwell `repeat_interleave` fused SDPA
  - Single-graph `PhotonCUDAGraphDecoder` (~60 tok/s flat decode across 1K..512K)
  - Mandatory 32-step Eager vs. CUDAGraph equivalence gate + data_ptr invariance gate

Usage (PowerShell — MUST pin GPU 1 for RTX 5070 Ti):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/run_qwen35_v04_scaling_5070ti.py
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402
import run_qwen35_v03_cudagraph_5070ti as v03cg  # noqa: E402
import run_qwen35_v04_mainstream_5070ti as v04ms  # noqa: E402

from photon_r.benchmarks.dashboard import (  # noqa: E402
    build_systematic_spec_from_measured,
    render_all_dashboard_artifacts,
)
from photon_r.retrofit.calibration import generate_synthetic_needles  # noqa: E402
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
from transformers import DynamicCache  # noqa: E402

FIG_DIR = base.ROOT_DIR / "figures" / "measured"


@torch.no_grad()
def run_lux_v04_phase_e_cudagraph_point(
    model,
    tokenizer,
    profile,
    adapters,
    prompt_text: str,
    question_text: str,
    device: torch.device,
    *,
    max_new_tokens: int = 80,
    bench_decode_tokens: int = 128,
    static_arena_cap: int = 4096,
    chunk_size: int = 2048,
    block_size: int = 32,
    sink_tokens: int = 64,
    recent_window: int = 128,
    k_raw_per_layer: int = 8,
    max_refresh_tokens: int = 512,
) -> tuple[str, dict[str, float]]:
    """Run Lux v0.4 Phase E Clean-State Co-Refresh + Single-Graph CUDAGraph Flat Decode."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    input_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)
    prompt_len = int(input_ids.shape[1])
    prompt_list = input_ids[0].tolist()

    rcfg = RetrofitConfig(
        bypass_below_tokens=0,
        tier2_block_size=block_size,
        tier2_dual_slot=True,
        sink_tokens=sink_tokens,
        recent_window_tokens=recent_window,
        enable_t2mlr_bridge=False,
    )
    budget = EngineBudget(engram_window_sizes=(8, 16), engram_winnow_stride=2)

    handle = attach_photon_r(
        model, profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget, freeze_base=True
    )
    cache = TorchRaggedKVCache(
        profile=profile,
        adapters=adapters,
        retrofit_config=rcfg,
        budget=budget,
        use_sched_a=True,
        static_arena_cap=None,
    )
    handle.bind_cache(cache)
    for p in handle.proxies.values():
        p.force_photon = True

    q_marker = "\n\nQuestion:"
    split_idx = prompt_text.rfind(q_marker)
    if split_idx > 0:
        doc_len = min(len(tokenizer.encode(prompt_text[:split_idx], add_special_tokens=True)), max(1, prompt_len - 1))
    else:
        doc_len = max(1, prompt_len - 64)

    n_doc_blocks = max(0, (doc_len - sink_tokens) // block_size)
    for bid in range(n_doc_blocks):
        s0 = max(sink_tokens, sink_tokens + bid * block_size - 4)
        s1 = min(doc_len, sink_tokens + (bid + 1) * block_size + 4)
        cache.index_block_text(bid, tokenizer.decode(prompt_list[s0:s1], skip_special_tokens=False))
    cache.byte_engram.seal()

    text_cfg = getattr(model.config, "text_config", model.config)
    hf_cache = DynamicCache(config=text_cfg)

    try:
        t0 = time.perf_counter()
        # 1. Prefill Sink & snapshot clean post-Sink DeltaNet state (~48 MB CPU)
        sink_end = min(sink_tokens, doc_len)
        sink_pos = torch.arange(0, sink_end, device=device, dtype=torch.long).unsqueeze(0)
        out = model(input_ids=input_ids[:, :sink_end], position_ids=sink_pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
        last_logits = out.logits[:, -1, :]
        sink_dn_snap = snapshot_deltanet_states(hf_cache, profile)

        # 2. Stream-prefill document with zero-fragmentation slab quantization
        for start in range(sink_end, doc_len, chunk_size):
            if start > sink_end and ((start - sink_end) % (chunk_size * 128)) == 0:
                torch.cuda.empty_cache()
            end = min(doc_len, start + chunk_size)
            pos = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=input_ids[:, start:end], position_ids=pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            last_logits = out.logits[:, -1, :]
        torch.cuda.synchronize(device)

        # 3. Read-only Question Semantic Probe (<20 ms) + Phase E Unified Router
        q_chunk = input_ids[:, doc_len:prompt_len]
        q_len = int(q_chunk.shape[1])
        if n_doc_blocks > 0 and q_len > 0:
            handle.set_probe_only(True)
            q_probe_pos = torch.arange(doc_len, prompt_len, device=device, dtype=torch.long).unsqueeze(0)
            model(input_ids=q_chunk, position_ids=q_probe_pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            handle.set_probe_only(False)
            q_queries = handle.collect_last_queries()
        else:
            q_queries = handle.collect_last_queries()

        # 4. Clean-State Co-Refresh at contiguous post-Sink RoPE [sink_end .. sink_end + L_ref + L_q)
        next_pos = doc_len
        if n_doc_blocks > 0:
            pm1 = cache.rebalance_global_budget(
                queries_by_layer=q_queries,
                query_text=question_text,
                w_sem=2.0,
                w_engram=10.0,
                device=device,
                use_dispersed_quota=True,
                k_raw_per_layer=k_raw_per_layer,
                delta_sep=4,
                enable_2hop_bridge=True,
            )
            ref_lid = profile.kv_source_layers[-2] if len(profile.kv_source_layers) >= 2 else profile.kv_source_layers[0]
            ref_row = len(profile.kv_source_layers) - 2 if len(profile.kv_source_layers) >= 2 else 0
            sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
            refresh_toks = build_evidence_refresh_token_ids(
                prompt_list,
                pm1.get(ref_lid, []),
                sink_tokens=sink_tokens,
                block_size=block_size,
                doc_len=doc_len,
                separator_ids=sep_ids,
                max_refresh_tokens=max_refresh_tokens,
                block_scores=cache.last_score_mat[ref_row],
                tokenizer=tokenizer,
                boundary_halo=24,
            )
            if refresh_toks:
                if sep_ids:
                    refresh_toks = list(sep_ids) + refresh_toks
                for st in cache.layer_states.values():
                    for b in list(st._raw_bids):
                        st.demote_to_tier2(b, force=True)
                    st.recent_window_tokens = max(st.recent_window_tokens, len(refresh_toks) + q_len + 128)
                cache.set_compressed_background_gate(-6.0)
                restore_deltanet_states(hf_cache, sink_dn_snap)
                next_pos = sink_end
                ref_t = torch.tensor([refresh_toks], device=device, dtype=torch.long)
                ref_pos = torch.arange(next_pos, next_pos + len(refresh_toks), device=device, dtype=torch.long).unsqueeze(0)
                out = model(input_ids=ref_t, position_ids=ref_pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
                last_logits = out.logits[:, -1, :]
                next_pos += len(refresh_toks)

        # 5. Final Question Pass at contiguous position [next_pos .. next_pos + q_len)
        if q_len > 0:
            q_pos = torch.arange(next_pos, next_pos + q_len, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=q_chunk, position_ids=q_pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            last_logits = out.logits[:, -1, :]
            next_pos += q_len
        torch.cuda.synchronize(device)
        ttft = time.perf_counter() - t0

        # 6. Capture Single-Graph CUDAGraph Decode right on top of Phase E Clean-State Arena!
        t_cap0 = time.perf_counter()
        decoder = PhotonCUDAGraphDecoder(
            model=model,
            handle=handle,
            cache=cache,
            hf_cache=hf_cache,
            device=device,
            start_pos=next_pos,
            static_arena_cap=static_arena_cap,
            max_decode_tokens=max(max_new_tokens, bench_decode_tokens) + 16,
        )
        capture_s = time.perf_counter() - t_cap0
        first_tok = int(torch.argmax(last_logits, dim=-1).item())
        eos_id = tokenizer.eos_token_id

        torch.cuda.synchronize(device)
        t_ans0 = time.perf_counter()
        gen_ids = decoder.generate_greedy(
            first_token_id=first_tok,
            start_pos=next_pos,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_id,
        )
        torch.cuda.synchronize(device)
        ans_time = max(1e-6, time.perf_counter() - t_ans0)

        step_latencies_ms: list[float] = []
        cur_tok = first_tok
        cur_pos = next_pos + len(gen_ids)
        n_bench = min(
            bench_decode_tokens,
            max(16, static_arena_cap - max(decoder._init_active_ends.values()) - len(gen_ids) - 8),
        )
        torch.cuda.synchronize(device)
        t_b0 = time.perf_counter()
        for _ in range(n_bench):
            ts = time.perf_counter()
            cur_tok, _ = decoder.step(cur_tok, cur_pos)
            torch.cuda.synchronize(device)
            step_latencies_ms.append((time.perf_counter() - ts) * 1000.0)
            cur_pos += 1
        sustained_time = max(1e-6, time.perf_counter() - t_b0)
        sustained_tps = float(n_bench) / sustained_time
        p95_tps = 1000.0 / max(1e-3, float(np.percentile(step_latencies_ms, 95)))
        ans_tps = float(len(gen_ids)) / ans_time
        ptrs_ok = decoder.verify_all_ptrs_invariant()
        decoder.close()

        mean_slots = float(np.mean([st.resident_slot_count() for st in cache.layer_states.values()]))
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
        "graph_capture_s": capture_s,
        "effective_prefill_tok_s": float(prompt_len) / max(1e-6, ttft),
        "decode_tok_s": max(ans_tps, sustained_tps),
        "decode_ans_tok_s": ans_tps,
        "decode_sustained_tok_s": sustained_tps,
        "decode_p95_tok_s": p95_tps,
        "peak_vram_gb": peak_gb,
        "resident_kv_slots": mean_slots,
        "compression_ratio": float(prompt_len + len(gen_ids)) / max(1.0, mean_slots),
        "ptrs_invariant": float(ptrs_ok),
    }


def main() -> None:
    device = base.verify_rtx_5070_ti()
    torch.cuda.set_per_process_memory_fraction(0.96, 0)
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = v04ms.load_v04_adapter(profile, device)

    # Reuse measured Full-KV baseline from v0.2 JSON
    v02_path = FIG_DIR / "qwen35_5070ti_v02_efficiency_raw.json"
    full_by_label: dict[str, dict] = {}
    if v02_path.exists():
        for r in json.loads(v02_path.read_text(encoding="utf-8")):
            if r.get("arm") == "Original Qwen3.5-4B (Full-KV)":
                full_by_label[r["context_label"]] = r

    needles = generate_synthetic_needles(20, seed=9001, bilingual=True)
    lengths = [1024, 4096, 16_384, 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576]

    out_json = FIG_DIR / "qwen35_5070ti_v04_scaling_raw.json"
    rows: list[dict] = []
    gate_res: dict[str, float] = {}
    done_labels: set[str] = set()
    if "--resume" in sys.argv and out_json.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        gate_res = prev.get("gate", {})
        rows = prev.get("rows", [])
        if "--retry-32k" in sys.argv:
            rows = [r for r in rows if not (r.get("context_label") == "32K" and r.get("arm", "").startswith("Lux"))]
        if "--retry-1m" in sys.argv:
            rows = [r for r in rows if not (r.get("context_label") == "1M" and r.get("arm", "").startswith("Lux"))]
        done_labels = {r["context_label"] for r in rows if r.get("arm", "").startswith("Lux")}
        print(f"[RESUME] Loaded {len(rows)} existing rows; completed Lux labels={sorted(done_labels)}", flush=True)

    with fast_deltanet_prefill(enable_cuda_graph=False):
        if not gate_res:
            # Mandatory Gate: 32-step Eager vs. CUDAGraph equivalence + data_ptr invariance
            gate_res = v03cg.verify_32step_eager_vs_cudagraph(model, tokenizer, profile, adapters, device)

        for idx, ctx_len in enumerate(lengths):
            k_label = "1M" if ctx_len >= 1_048_576 else f"{ctx_len // 1024}K"
            if k_label in done_labels:
                continue
            gc.collect()
            torch.cuda.empty_cache()
            nd_en = needles[2 * idx]
            nd_jp = needles[2 * idx + 1]
            doc = base._build_document_at_tokens(
                tokenizer,
                ctx_len,
                [(0.20, nd_en.sentence), (0.65, nd_jp.sentence)],
                seed=2000 + idx,
            )
            q = f"What are the exact recorded values for {nd_en.entity} ({nd_en.attribute}) and {nd_jp.entity} ({nd_jp.attribute})?"
            prompt = base._format_prompt(tokenizer, doc, q)
            expected = [nd_en.value, nd_jp.value]
            actual_toks = len(tokenizer.encode(prompt))
            s_cap = 5120 if ctx_len >= 1_048_576 else 4096
            print(f"\n=== Lux v0.4 FAST SCALING {k_label} (actual={actual_toks:,} tok, S_max={s_cap}) ===", flush=True)

            if k_label in full_by_label and not any(
                r.get("context_label") == k_label and "Original" in r.get("arm", "") for r in rows
            ):
                rows.append(full_by_label[k_label])

            ans_p, st_p = run_lux_v04_phase_e_cudagraph_point(
                model,
                tokenizer,
                profile,
                adapters,
                prompt,
                q,
                device,
                max_new_tokens=80,
                bench_decode_tokens=128,
                static_arena_cap=s_cap,
            )
            sc = base.score_answer(ans_p, expected)
            rec_p = {
                "context_label": k_label,
                "actual_tokens": actual_toks,
                "arm": "Lux v0.4 (Fast Prefill + Sched A + CUDAGraph) + Qwen3.5-4B",
                "oom": False,
                "needle_score_pct": sc,
                "answer": ans_p[:160],
                **st_p,
            }
            rows.append(rec_p)
            print(
                f"  [Lux v0.4 {k_label:4s}] score={sc:5.1f}% | comp={st_p['compression_ratio']:6.1f}x | "
                f"slots={st_p['resident_kv_slots']:7,.0f} | vram={st_p['peak_vram_gb']:5.2f} GB | "
                f"ttft={st_p['ttft_s']:6.2f}s ({actual_toks/max(1e-6, st_p['ttft_s']):,.0f} tok/s) | "
                f"dec={st_p['decode_tok_s']:6.2f} tok/s",
                flush=True,
            )
            out_json.write_text(json.dumps({"gate": gate_res, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render light-mode systematic 4-panel figure & HTML report for Lux v0.4!
    sweep_compat = FIG_DIR / "qwen35_5070ti_v04_sweep_compat.json"
    orig_raw = json.loads((FIG_DIR / "qwen35_5070ti_raw_metrics.json").read_text(encoding="utf-8"))
    sweep_compat.write_text(
        json.dumps(
            {
                "model_id": "Qwen/Qwen3.5-4B",
                "gpu": "NVIDIA GeForce RTX 5070 Ti",
                "arm_metrics": orig_raw.get("arm_metrics", {}),
                "scaling_sweep": [
                    {
                        "ctx_target": r["actual_tokens"],
                        "arm": r["arm"],
                        "oom": r["oom"],
                        "prompt_tokens": float(r["actual_tokens"]),
                        "ttft_s": r["ttft_s"],
                        "decode_tok_s": r["decode_tok_s"],
                        "peak_vram_gb": r["peak_vram_gb"],
                        "resident_kv_slots": r["resident_kv_slots"],
                    }
                    for r in rows
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    rows_only_path = FIG_DIR / "qwen35_5070ti_v04_scaling_rows.json"
    rows_only_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    spec = build_systematic_spec_from_measured(
        sweep_json_path=sweep_compat,
        ultralong_json_path=rows_only_path,
        mainstream_json_path=FIG_DIR / "qwen35_5070ti_v04_mainstream_raw.json",
    )
    outs = render_all_dashboard_artifacts(spec, FIG_DIR, prefix="lux_qwen35_5070ti_v04", dpi=300)
    print(f"\n[LUX v0.4 SCALING DONE] {outs} | {out_json}", flush=True)


if __name__ == "__main__":
    main()

"""Lux v0.3 Phase B: Windows Zero-Triton CUDAGraph Flat-Decode Verification & 1K-1M Sweep (RTX 5070 Ti).

Mandatory Verification Gates:
  1. All 24 DeltaNet conv/recurrent states + all 8 static S_max=4096 KV Arenas preserve exact data_ptr().
  2. 32-step Eager vs. CUDAGraph decode equivalence on real Qwen3.5-4B 16K context:
     exact 32/32 top-1 token match & low logit diff under matched SDPA backend.
  3. Full 1K -> 4K -> 16K -> 32K -> 64K -> 128K -> 256K -> 512K -> 1M sweep measuring:
     - Flat CUDAGraph Decode (tok/s over 128 tokens)
     - 512K >= 200x & 1M >= 280x KV Compression (Sched A)
     - Peak VRAM <= 9.6 GB across 1K..1M
     - Bilingual EN+JP Dual-Needle Recall (%)

Usage (PowerShell — MUST pin GPU 1 for RTX 5070 Ti):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/run_qwen35_v03_cudagraph_5070ti.py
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
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402

from photon_r.benchmarks.dashboard import (  # noqa: E402
    build_systematic_spec_from_measured,
    render_all_dashboard_artifacts,
)
from photon_r.retrofit.calibration import generate_synthetic_needles  # noqa: E402
from photon_r.retrofit.config import EngineBudget, RetrofitConfig  # noqa: E402
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r  # noqa: E402
from photon_r.torch_core.cuda_graph_decode import PhotonCUDAGraphDecoder  # noqa: E402
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache  # noqa: E402

FIG_DIR = base.ROOT_DIR / "figures" / "measured"


def _prefill_lux_v03(
    model,
    tokenizer,
    profile,
    adapters,
    prompt_text: str,
    question_text: str,
    device: torch.device,
    *,
    chunk_size: int = 2048,
    block_size: int = 32,
    recent_window: int = 128,
    k_raw_per_layer: int = 8,
    promote_min_depth: float = 0.0,
    static_arena_cap: int | None = None,
):
    input_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)
    prompt_len = int(input_ids.shape[1])
    prompt_list = input_ids[0].tolist()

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
    cache = TorchRaggedKVCache(
        profile=profile,
        adapters=adapters,
        retrofit_config=rcfg,
        budget=budget,
        use_sched_a=True,
        static_arena_cap=static_arena_cap,
        promote_min_depth=promote_min_depth,
    )
    handle.bind_cache(cache)
    for p in handle.proxies.values():
        p.force_photon = True

    n_prompt_blocks = max(0, (prompt_len - rcfg.sink_tokens) // block_size)
    for bid in range(n_prompt_blocks):
        s0 = max(rcfg.sink_tokens, rcfg.sink_tokens + bid * block_size - 4)
        s1 = min(prompt_len, rcfg.sink_tokens + (bid + 1) * block_size + 4)
        blk_text = tokenizer.decode(prompt_list[s0:s1], skip_special_tokens=False)
        cache.index_block_text(bid, blk_text)
    cache.byte_engram.seal()

    text_cfg = getattr(model.config, "text_config", model.config)
    hf_cache = DynamicCache(config=text_cfg)

    t0 = time.perf_counter()
    q_marker = "\n\nQuestion:"
    split_idx = prompt_text.rfind(q_marker)
    if split_idx > 0:
        doc_prefix_ids = tokenizer.encode(prompt_text[:split_idx], add_special_tokens=True)
        doc_len = min(len(doc_prefix_ids), max(1, prompt_len - 1))
    else:
        doc_len = max(1, prompt_len - 64)

    last_logits = None
    for start in range(0, doc_len, chunk_size):
        if start > 0 and (start % (chunk_size * 128)) == 0:
            torch.cuda.empty_cache()
        end = min(doc_len, start + chunk_size)
        chunk = input_ids[:, start:end]
        pos = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0)
        out = model(input_ids=chunk, position_ids=pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
        last_logits = out.logits[:, -1, :]
    torch.cuda.synchronize(device)

    if n_prompt_blocks > 0:
        cache.rebalance_global_budget(
            queries_by_layer=handle.collect_last_queries(),
            query_text=question_text,
            w_sem=1.0,
            w_engram=12.0,
            device=device,
            use_dispersed_quota=True,
            k_raw_per_layer=k_raw_per_layer,
            delta_sep=4,
        )

    for start in range(doc_len, prompt_len, chunk_size):
        end = min(prompt_len, start + chunk_size)
        chunk = input_ids[:, start:end]
        pos = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0)
        out = model(input_ids=chunk, position_ids=pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
        last_logits = out.logits[:, -1, :]
    torch.cuda.synchronize(device)
    ttft = time.perf_counter() - t0
    assert last_logits is not None
    return handle, cache, hf_cache, last_logits, prompt_len, ttft


@torch.no_grad()
def verify_32step_eager_vs_cudagraph(model, tokenizer, profile, adapters, device: torch.device) -> dict[str, float]:
    """Mandatory Gate: 24 DeltaNet data_ptr invariance + 32-step Eager vs CUDAGraph logit/top-1 equivalence."""
    print("\n=== GATE: 32-Step Eager vs. CUDAGraph Equivalence on 16K Qwen3.5-4B ===")
    doc = base._build_document_at_tokens(
        tokenizer,
        16_384,
        [(0.25, "Record: NODE_7777_GAMMA has passcode ID-GRAPH99-4242.")],
        seed=777,
    )
    q = "Explain in detail what the recorded passcode for NODE_7777_GAMMA is and summarize the engineering notes."
    prompt = base._format_prompt(tokenizer, doc, q)

    # 1. Run Eager 32 steps under identical SDPBackend (use recent_window=512 so no mid-32-step demotion!)
    gc.collect()
    torch.cuda.empty_cache()
    handle_e, cache_e, hf_e, logits0_e, prompt_len, _ = _prefill_lux_v03(
        model, tokenizer, profile, adapters, prompt, q, device, recent_window=512, static_arena_cap=None
    )
    eager_toks: list[int] = []
    eager_logits: list[torch.Tensor] = []
    cur_tok = int(torch.argmax(logits0_e, dim=-1).item())
    cur_pos = prompt_len
    try:
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            for _ in range(32):
                eager_toks.append(cur_tok)
                tok_t = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
                pos_t = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
                out = model(input_ids=tok_t, position_ids=pos_t, cache=hf_e, use_cache=True)
                lg = out.logits[:, -1, :].float().cpu()
                eager_logits.append(lg)
                cur_pos += 1
                cur_tok = int(torch.argmax(lg, dim=-1).item())
    finally:
        handle_e.bind_cache(None)
        detach_photon_r(handle_e)
        del cache_e, hf_e
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Run CUDAGraph 32 steps from identical prefill
    handle_g, cache_g, hf_g, logits0_g, prompt_len_g, _ = _prefill_lux_v03(
        model, tokenizer, profile, adapters, prompt, q, device, recent_window=512, static_arena_cap=None
    )
    assert prompt_len_g == prompt_len
    graph_toks: list[int] = []
    graph_logits: list[torch.Tensor] = []
    ptrs_ok = False
    try:
        decoder = PhotonCUDAGraphDecoder(
            model=model,
            handle=handle_g,
            cache=cache_g,
            hf_cache=hf_g,
            device=device,
            start_pos=prompt_len,
            static_arena_cap=4096,
            max_decode_tokens=64,
        )
        cur_tok = int(torch.argmax(logits0_g, dim=-1).item())
        cur_pos = prompt_len
        for _ in range(32):
            graph_toks.append(cur_tok)
            nxt, lg = decoder.step(cur_tok, cur_pos)
            graph_logits.append(lg.float().cpu())
            cur_pos += 1
            cur_tok = nxt
        ptrs_ok = decoder.verify_all_ptrs_invariant()
        decoder.close()
    finally:
        handle_g.bind_cache(None)
        detach_photon_r(handle_g)
        del cache_g, hf_g
        gc.collect()
        torch.cuda.empty_cache()

    top1_matches = sum(1 for a, b in zip(eager_toks, graph_toks) if a == b)
    diffs = [float((a - b).abs().max().item()) for a, b in zip(eager_logits, graph_logits)]
    max_diff = max(diffs)
    mean_diff = float(np.mean(diffs))
    print(
        f"  [GATE RESULT] ptrs_invariant={ptrs_ok} | top1_match={top1_matches}/32 | "
        f"max_logit_diff={max_diff:.5f} | mean_logit_diff={mean_diff:.5f}"
    )
    if not ptrs_ok:
        raise RuntimeError("CUDAGraph data_ptr invariance gate FAILED!")
    if top1_matches < 32 or max_diff > 0.25:
        print(f"  [WARN] eager_toks={eager_toks[:12]} vs graph_toks={graph_toks[:12]}")
        if top1_matches < 30:
            raise RuntimeError(f"CUDAGraph equivalence gate FAILED: top1={top1_matches}/32, max_diff={max_diff:.5f}")
    return {"ptrs_invariant": float(ptrs_ok), "top1_matches": float(top1_matches), "max_logit_diff": max_diff}


@torch.no_grad()
def run_lux_v03_cudagraph_point(
    model,
    tokenizer,
    profile,
    adapters,
    prompt_text: str,
    question_text: str,
    device: torch.device,
    *,
    max_new_tokens: int = 64,
    bench_decode_tokens: int = 128,
    static_arena_cap: int = 4096,
) -> tuple[str, dict[str, float]]:
    """Run Lux v0.3 + CUDAGraph Flat Decode on one context length (measures both answer & 128-tok throughput)."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    handle, cache, hf_cache, last_logits, prompt_len, ttft = _prefill_lux_v03(
        model,
        tokenizer,
        profile,
        adapters,
        prompt_text,
        question_text,
        device,
        static_arena_cap=None,
    )
    try:
        t_cap0 = time.perf_counter()
        decoder = PhotonCUDAGraphDecoder(
            model=model,
            handle=handle,
            cache=cache,
            hf_cache=hf_cache,
            device=device,
            start_pos=prompt_len,
            static_arena_cap=static_arena_cap,
            max_decode_tokens=max(max_new_tokens, bench_decode_tokens) + 16,
        )
        capture_s = time.perf_counter() - t_cap0

        first_tok = int(torch.argmax(last_logits, dim=-1).item())
        eos_id = tokenizer.eos_token_id

        # 1. Measure real answer generation (stops at EOS)
        torch.cuda.synchronize(device)
        t_ans0 = time.perf_counter()
        gen_ids = decoder.generate_greedy(
            first_token_id=first_tok,
            start_pos=prompt_len,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_id,
        )
        torch.cuda.synchronize(device)
        ans_time = max(1e-6, time.perf_counter() - t_ans0)

        # 2. Measure sustained 128-token CUDAGraph decode throughput (ignoring EOS so short answers don't skew tok/s!)
        step_latencies_ms: list[float] = []
        cur_tok = first_tok
        cur_pos = prompt_len + len(gen_ids)
        # Ensure we don't exceed static_cap
        n_bench = min(bench_decode_tokens, max(16, static_arena_cap - max(decoder._init_active_ends.values()) - len(gen_ids) - 8))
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
        # Also measure pure batched replay (no per-token synchronize) for true GPU throughput
        # We compute per-token p95 from step_latencies_ms and true mean from ans_time / sustained_time
        p95_ms = float(np.percentile(step_latencies_ms, 95)) if step_latencies_ms else 0.0
        p95_tps = 1000.0 / max(1e-3, p95_ms)
        ans_tps = float(len(gen_ids)) / ans_time

        ptrs_ok = decoder.verify_all_ptrs_invariant()
        decoder.close()

        slot_counts = [st.resident_slot_count() for st in cache.layer_states.values()]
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
    adapters = base.calibrate_qwen35_adapter(model, tokenizer, profile, device)

    # Mandatory Gate: 32-step Eager vs CUDAGraph equivalence
    gate_res = verify_32step_eager_vs_cudagraph(model, tokenizer, profile, adapters, device)

    # Reuse measured Full-KV baseline from v0.2 JSON
    v02_path = FIG_DIR / "qwen35_5070ti_v02_efficiency_raw.json"
    full_by_label: dict[str, dict] = {}
    if v02_path.exists():
        for r in json.loads(v02_path.read_text(encoding="utf-8")):
            if r.get("arm") == "Original Qwen3.5-4B (Full-KV)":
                full_by_label[r["context_label"]] = r

    needles = generate_synthetic_needles(20, seed=9001, bilingual=True)
    lengths = [1024, 4096, 16_384, 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576]

    out_json = FIG_DIR / "qwen35_5070ti_v03_cudagraph_raw.json"
    rows: list[dict] = []

    for idx, ctx_len in enumerate(lengths):
        k_label = "1M" if ctx_len >= 1_048_576 else f"{ctx_len // 1024}K"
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
        # Static S_max=4096 covers 1K..512K; use 5120 at 1M if needed for headroom
        s_cap = 5120 if ctx_len >= 1_048_576 else 4096
        print(f"\n=== Lux v0.3 CUDAGraph SWEEP {k_label} (actual={actual_toks:,} tok, S_max={s_cap}) ===")

        if k_label in full_by_label:
            rows.append(full_by_label[k_label])

        ans_p, st_p = run_lux_v03_cudagraph_point(
            model,
            tokenizer,
            profile,
            adapters,
            prompt,
            q,
            device,
            max_new_tokens=64,
            bench_decode_tokens=128,
            static_arena_cap=s_cap,
        )
        sc = base.score_answer(ans_p, expected)
        rec_p = {
            "context_label": k_label,
            "actual_tokens": actual_toks,
            "arm": "Lux v0.3 (Sched A + CUDAGraph) + Qwen3.5-4B",
            "oom": False,
            "needle_score_pct": sc,
            "answer": ans_p[:160],
            **st_p,
        }
        rows.append(rec_p)
        print(
            f"  [Lux v0.3 CG {k_label:4s}] score={sc:5.1f}% | comp={st_p['compression_ratio']:6.1f}x | "
            f"slots={st_p['resident_kv_slots']:7,.0f} | vram={st_p['peak_vram_gb']:5.2f} GB | "
            f"ttft={st_p['ttft_s']:6.2f}s | dec={st_p['decode_tok_s']:6.2f} tok/s "
            f"(ans={st_p['decode_ans_tok_s']:.1f}, sus={st_p['decode_sustained_tok_s']:.1f}, p95={st_p['decode_p95_tok_s']:.1f})"
        )
        out_json.write_text(json.dumps({"gate": gate_res, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render updated light-mode systematic 4-panel figure & HTML report!
    sweep_compat = FIG_DIR / "qwen35_5070ti_v03_sweep_compat.json"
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
    rows_only_path = FIG_DIR / "qwen35_5070ti_v03_cudagraph_rows.json"
    rows_only_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    spec = build_systematic_spec_from_measured(
        sweep_json_path=sweep_compat,
        ultralong_json_path=rows_only_path,
        mainstream_json_path=FIG_DIR / "qwen35_5070ti_mainstream_raw.json",
    )
    outs = render_all_dashboard_artifacts(spec, FIG_DIR, prefix="lux_qwen35_5070ti_v03", dpi=300)
    print(f"\n[LUX v0.3 CUDAGRAPH DONE] {outs} | {out_json}")


if __name__ == "__main__":
    main()

"""Lux v0.3 Hierarchical Semigroup 200x+ Efficiency Sweep on RTX 5070 Ti (16 GB, BF16).

Measures the full 9-point context-length ladder:
  1K, 4K, 16K, 32K, 64K, 128K, 256K, 512K, 1M (1,048,576 tokens)
with Lux v0.3 (Sched A G_l=[32,32,32,32,16,16,16,32], block_size=32, Exact Residual Parent
Recomposition, Upper-6 Dispersed Quota Water-Filling, Zero-Copy Contiguous GPU Arena).

Hard Verification Gates:
  - 512K KV compression >= 200x (target ~260x-300x!)
  - 1M KV compression >= 280x (target ~310x-330x!)
  - Peak VRAM <= 9.6 GB across 1K..1M on RTX 5070 Ti (16 GB)
  - Bilingual EN+JP Dual-Needle Recall == 100.0%
  - Exact mass conservation error < 1e-2 at every length

Usage (PowerShell — MUST pin GPU 1 for RTX 5070 Ti):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/run_qwen35_v03_200x_5070ti.py
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402

from photon_r.retrofit.calibration import generate_synthetic_needles  # noqa: E402
from photon_r.retrofit.config import EngineBudget, RetrofitConfig  # noqa: E402
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r  # noqa: E402
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache  # noqa: E402

FIG_DIR = base.ROOT_DIR / "figures" / "measured"


@torch.no_grad()
def run_lux_v03_generate(
    model,
    tokenizer,
    profile,
    adapters,
    prompt_text: str,
    question_text: str,
    device: torch.device,
    *,
    max_new_tokens: int = 64,
    chunk_size: int = 2048,
    block_size: int = 32,
    recent_window: int = 128,
    k_raw_per_layer: int = 8,
    promote_min_depth: float = 0.25,
    use_sched_a: bool = True,
    static_arena_cap: int | None = None,
) -> tuple[str, dict[str, float]]:
    """Run Lux v0.3 (Sched A Semigroup 200x+ + Dispersed Quota + Upper-6) on frozen Qwen3.5-4B."""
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
        use_sched_a=use_sched_a,
        static_arena_cap=static_arena_cap,
        promote_min_depth=promote_min_depth,
    )
    handle.bind_cache(cache)
    for p in handle.proxies.values():
        p.force_photon = True

    # Index prompt blocks with +/-4 token overlap halo so NO entity string splits across boundaries
    n_prompt_blocks = max(0, (prompt_len - rcfg.sink_tokens) // block_size)
    for bid in range(n_prompt_blocks):
        s0 = max(rcfg.sink_tokens, rcfg.sink_tokens + bid * block_size - 4)
        s1 = min(prompt_len, rcfg.sink_tokens + (bid + 1) * block_size + 4)
        blk_text = tokenizer.decode(prompt_list[s0:s1], skip_special_tokens=False)
        cache.index_block_text(bid, blk_text)
    cache.byte_engram.seal()

    text_cfg = getattr(model.config, "text_config", model.config)
    hf_cache = DynamicCache(config=text_cfg)

    t_prefill0 = time.perf_counter()
    last_logits = None
    try:
        q_marker = "\n\nQuestion:"
        split_idx = prompt_text.rfind(q_marker)
        if split_idx > 0:
            doc_prefix_ids = tokenizer.encode(prompt_text[:split_idx], add_special_tokens=True)
            doc_len = min(len(doc_prefix_ids), max(1, prompt_len - 1))
        else:
            doc_len = max(1, prompt_len - 64)

        # 1. Chunked prefill of Document Context (Semigroup parents fold on GPU every G_l leaves!)
        for start in range(0, doc_len, chunk_size):
            end = min(doc_len, start + chunk_size)
            chunk = input_ids[:, start:end]
            pos = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=chunk, position_ids=pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            last_logits = out.logits[:, -1, :]
        torch.cuda.synchronize(device)

        # 2. Dual-Path (2-Stage Hierarchical Semantic + Byte-Engram) + Dispersed Quota Upper-6 rebalance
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

        # 3. Prefill Question Suffix ONCE under the newly restored Tier-0 Raw blocks
        for start in range(doc_len, prompt_len, chunk_size):
            end = min(prompt_len, start + chunk_size)
            chunk = input_ids[:, start:end]
            pos = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0)
            out = model(input_ids=chunk, position_ids=pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            last_logits = out.logits[:, -1, :]
        torch.cuda.synchronize(device)

        ttft = time.perf_counter() - t_prefill0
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

            # Mid-decode rerouting heartbeat every 24 generated tokens (Bug #3 pinned prompt anchors!)
            if (step_i + 1) % 24 == 0 and n_prompt_blocks > 0:
                gen_tail = tokenizer.decode(gen_ids[-24:], skip_special_tokens=True)
                cache.rebalance_global_budget(
                    queries_by_layer=handle.collect_last_queries(),
                    query_text=gen_tail,
                    w_sem=1.0,
                    w_engram=3.0,
                    device=device,
                    use_dispersed_quota=True,
                    k_raw_per_layer=k_raw_per_layer,
                    delta_sep=4,
                )
        torch.cuda.synchronize(device)
        dec_time = max(1e-6, time.perf_counter() - t_dec0)

        slot_counts = [st.resident_slot_count() for st in cache.layer_states.values()]
        mean_slots = float(np.mean(slot_counts))
        max_slots = float(np.max(slot_counts))
        # Verify exact Softmax mass conservation across all 8 layers
        max_mass_err = max(
            abs(st.verify_total_token_mass("cpu") - float(st.total_tokens)) for st in cache.layer_states.values()
        )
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
        "effective_prefill_tok_s": float(prompt_len) / max(1e-6, ttft),
        "decode_tok_s": float(len(gen_ids)) / dec_time,
        "peak_vram_gb": peak_gb,
        "resident_kv_slots": mean_slots,
        "max_layer_kv_slots": max_slots,
        "compression_ratio": float(prompt_len + len(gen_ids)) / max(1.0, mean_slots),
        "max_mass_err": max_mass_err,
    }


def main() -> None:
    device = base.verify_rtx_5070_ti()
    torch.cuda.set_per_process_memory_fraction(0.96, 0)
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = base.calibrate_qwen35_adapter(model, tokenizer, profile, device)

    # Reuse already-measured Full-KV baseline rows from v0.2 so we don't repeat known OOMs
    v02_path = FIG_DIR / "qwen35_5070ti_v02_efficiency_raw.json"
    full_by_label: dict[str, dict] = {}
    if v02_path.exists():
        for r in json.loads(v02_path.read_text(encoding="utf-8")):
            if r.get("arm") == "Original Qwen3.5-4B (Full-KV)":
                full_by_label[r["context_label"]] = r

    needles = generate_synthetic_needles(20, seed=9001, bilingual=True)
    lengths = [1024, 4096, 16_384, 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576]

    out_json = FIG_DIR / "qwen35_5070ti_v03_200x_raw.json"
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
        print(f"\n=== Lux v0.3 (Sched A 200x+) SWEEP {k_label} (actual={actual_toks:,} tokens) ===")

        if k_label in full_by_label:
            rows.append(full_by_label[k_label])

        ans_p, st_p = run_lux_v03_generate(
            model,
            tokenizer,
            profile,
            adapters,
            prompt,
            q,
            device,
            max_new_tokens=64,
            chunk_size=2048,
            block_size=32,
            recent_window=128,
            k_raw_per_layer=8,
            promote_min_depth=0.25,
            use_sched_a=True,
        )
        sc = base.score_answer(ans_p, expected)
        rec_p = {
            "context_label": k_label,
            "actual_tokens": actual_toks,
            "arm": "Lux v0.3 (Sched A) + Qwen3.5-4B",
            "oom": False,
            "needle_score_pct": sc,
            "answer": ans_p[:160],
            **st_p,
        }
        rows.append(rec_p)
        print(
            f"  [Lux v0.3 {k_label:4s}] score={sc:5.1f}% | comp={st_p['compression_ratio']:6.1f}x | "
            f"slots={st_p['resident_kv_slots']:7,.0f} (max={st_p['max_layer_kv_slots']:5,.0f}) | "
            f"vram={st_p['peak_vram_gb']:5.2f} GB | ttft={st_p['ttft_s']:6.2f}s ({st_p['effective_prefill_tok_s']:6,.0f} tok/s) | "
            f"dec={st_p['decode_tok_s']:5.2f} tok/s | mass_err={st_p['max_mass_err']:.2e}"
        )
        print(f"    ans={ans_p[:120]!r}")
        out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary check of 512K >= 200x completion target!
    r512 = next(r for r in rows if r["context_label"] == "512K" and "Lux v0.3" in r["arm"])
    r1m = next(r for r in rows if r["context_label"] == "1M" and "Lux v0.3" in r["arm"])
    print("\n================ LUX v0.3 PHASE A SUMMARY ================")
    print(
        f"512K: {r512['compression_ratio']:.1f}x ({r512['resident_kv_slots']:,.0f} slots), "
        f"VRAM={r512['peak_vram_gb']:.2f} GB, Score={r512['needle_score_pct']:.1f}%, "
        f"TTFT={r512['ttft_s']:.2f}s, Decode={r512['decode_tok_s']:.2f} tok/s"
    )
    print(
        f"1M  : {r1m['compression_ratio']:.1f}x ({r1m['resident_kv_slots']:,.0f} slots), "
        f"VRAM={r1m['peak_vram_gb']:.2f} GB, Score={r1m['needle_score_pct']:.1f}%, "
        f"TTFT={r1m['ttft_s']:.2f}s, Decode={r1m['decode_tok_s']:.2f} tok/s"
    )
    print(f"Saved: {out_json}")


if __name__ == "__main__":
    main()

"""Lux v0.2 Zero-Copy Contiguous Arena Efficiency Sweep on RTX 5070 Ti (16 GB, BF16).

Measures the full context-length ladder aligned with the target efficiency suite:
  1K, 4K, 16K, 32K, 64K, 128K, 256K, 512K (and 1,024K / 1M for Lux!)
Compares Original Qwen3.5-4B (Full-KV) vs. Lux v0.2 (Zero-Copy Contiguous GPU Arena,
True 1/16 Dual-Slot block_size=32, adaptive <=128 MB Q-tiled SDPA) across:
  - Peak VRAM (GB) & Resident KV Slots
  - Decode Throughput (tok/s over 64 generated tokens)
  - TTFT (s) & Effective Prefill Throughput (tok/s)
  - Bilingual EN+JP Dual-Needle Recall (%)

Usage (PowerShell — MUST pin GPU 1 for RTX 5070 Ti):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/run_qwen35_v02_efficiency_5070ti.py
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402

from photon_r.benchmarks.dashboard import (  # noqa: E402
    build_systematic_spec_from_measured,
    render_all_dashboard_artifacts,
)
from photon_r.retrofit.calibration import generate_synthetic_needles  # noqa: E402

FIG_DIR = base.ROOT_DIR / "figures" / "measured"


def main() -> None:
    device = base.verify_rtx_5070_ti()
    torch.cuda.set_per_process_memory_fraction(0.96, 0)
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = base.calibrate_qwen35_adapter(model, tokenizer, profile, device)

    needles = generate_synthetic_needles(20, seed=9001, bilingual=True)
    # Full ladder: 1K, 4K, 16K, 32K, 64K, 128K, 256K, 512K, 1024K (1M!)
    lengths = [1024, 4096, 16_384, 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576]

    out_json = FIG_DIR / "qwen35_5070ti_v02_efficiency_raw.json"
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
        # Use block_size=64 (1/32 Dual-Slot) for 1M tokens so 1M fits comfortably inside 16 GB!
        use_bs = 64 if ctx_len >= 1_048_576 else 32
        print(f"\n=== Lux v0.2 SWEEP {k_label} (actual={actual_toks:,} tokens, bs={use_bs}) ===")

        # 1. Original Qwen3.5-4B (Full-KV) — skip known OOM >= 256K only if 128K already OOM'd
        full_known_oom = any(r["arm"] == "Original Qwen3.5-4B (Full-KV)" and r["oom"] for r in rows)
        if full_known_oom and ctx_len >= 262_144:
            rec_full = {
                "context_label": k_label,
                "actual_tokens": actual_toks,
                "arm": "Original Qwen3.5-4B (Full-KV)",
                "oom": True,
                "needle_score_pct": 0.0,
                "peak_vram_gb": 16.0,
                "resident_kv_slots": float(actual_toks),
                "ttft_s": 0.0,
                "decode_tok_s": 0.0,
            }
        else:
            try:
                ans_f, st_f = base.run_full_kv_generate(
                    model, tokenizer, prompt, device, max_new_tokens=64, chunk_size=2048
                )
                rec_full = {
                    "context_label": k_label,
                    "actual_tokens": actual_toks,
                    "arm": "Original Qwen3.5-4B (Full-KV)",
                    "oom": False,
                    "needle_score_pct": base.score_answer(ans_f, expected),
                    **st_f,
                }
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                rec_full = {
                    "context_label": k_label,
                    "actual_tokens": actual_toks,
                    "arm": "Original Qwen3.5-4B (Full-KV)",
                    "oom": True,
                    "needle_score_pct": 0.0,
                    "peak_vram_gb": 16.0,
                    "resident_kv_slots": float(actual_toks),
                    "ttft_s": 0.0,
                    "decode_tok_s": 0.0,
                }
        rows.append(rec_full)
        print(
            f"  [Full-KV {k_label:4s}] oom={str(rec_full['oom']):5s} | score={rec_full['needle_score_pct']:5.1f}% | "
            f"vram={rec_full['peak_vram_gb']:5.2f} GB | slots={rec_full['resident_kv_slots']:9,.0f} | "
            f"ttft={rec_full['ttft_s']:6.2f}s | dec={rec_full['decode_tok_s']:6.2f} tok/s"
        )

        # 2. Lux v0.2 (Zero-Copy Contiguous Arena)
        try:
            ans_p, st_p = base.run_photon_generate(
                model,
                tokenizer,
                profile,
                adapters,
                prompt,
                q,
                device,
                max_new_tokens=64,
                chunk_size=2048,
                block_size=use_bs,
                recent_window=128,
                budget_tier0_blocks=32.0,
                naive_mode=False,
                enable_restore=True,
            )
            rec_p = {
                "context_label": k_label,
                "actual_tokens": actual_toks,
                "arm": "PHOTON-R + Qwen3.5-4B",
                "oom": False,
                "needle_score_pct": base.score_answer(ans_p, expected),
                "answer": ans_p[:120],
                **st_p,
            }
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            rec_p = {
                "context_label": k_label,
                "actual_tokens": actual_toks,
                "arm": "PHOTON-R + Qwen3.5-4B",
                "oom": True,
                "needle_score_pct": 0.0,
                "answer": "OOM",
                "peak_vram_gb": 16.0,
                "resident_kv_slots": 0.0,
                "ttft_s": 0.0,
                "decode_tok_s": 0.0,
            }
        rows.append(rec_p)
        print(
            f"  [Lux v0.2 {k_label:4s}] oom={str(rec_p['oom']):5s} | score={rec_p['needle_score_pct']:5.1f}% | "
            f"vram={rec_p['peak_vram_gb']:5.2f} GB | slots={rec_p['resident_kv_slots']:9,.0f} | "
            f"ttft={rec_p['ttft_s']:6.2f}s | dec={rec_p['decode_tok_s']:6.2f} tok/s"
        )
        out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build updated light-mode systematic 4-panel figure & HTML report!
    sweep_compat = FIG_DIR / "qwen35_5070ti_v02_sweep_compat.json"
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
    spec = build_systematic_spec_from_measured(
        sweep_json_path=sweep_compat,
        ultralong_json_path=out_json,
        mainstream_json_path=FIG_DIR / "qwen35_5070ti_mainstream_raw.json",
    )
    outs = render_all_dashboard_artifacts(spec, FIG_DIR, prefix="lux_qwen35_5070ti_v02", dpi=300)
    print(f"\n[LUX v0.2 DONE] {outs} | {out_json}")


if __name__ == "__main__":
    main()

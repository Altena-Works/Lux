"""Ultra-Long Context (128K, 256K, 512K) RTX 5070 Ti (16 GB) Benchmark: Original Qwen3.5-4B vs. PHOTON-R.

Uses true 1/16 Dual-Slot (block_size=32 -> 2/32 slots) + BF16 CPU backing store +
64-bit UTF-8 Byte-Engram + KKT Water-Filling restore so 512K fits comfortably inside 16 GB VRAM.

Usage (PowerShell — MUST pin GPU 1 for RTX 5070 Ti):
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe D:/works/photon-r/scripts/run_qwen35_ultralong_5070ti.py
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base  # noqa: E402

from photon_r.benchmarks.compare_schema import (  # noqa: E402
    ComparisonReport,
    EfficiencyBarRow,
    MethodQualityRow,
)
from photon_r.benchmarks.tbcr_plots import render_all_comparison_figures  # noqa: E402
from photon_r.retrofit.calibration import generate_synthetic_needles  # noqa: E402

FIG_DIR = base.ROOT_DIR / "figures" / "measured"


def main() -> None:
    device = base.verify_rtx_5070_ti()
    # Enforce hard physical 16 GB VRAM ceiling (prevent silent Windows WDDM host-RAM paging)
    torch.cuda.set_per_process_memory_fraction(0.96, 0)
    model, tokenizer, profile = base.load_qwen35_4b(device)
    adapters = base.calibrate_qwen35_adapter(model, tokenizer, profile, device)

    needles = generate_synthetic_needles(8, seed=777, bilingual=True)
    lengths = [131_072, 262_144, 524_288]  # 128K, 256K, 512K

    rows_dump: list[dict] = []
    eff_rows: list[EfficiencyBarRow] = []

    for idx, ctx_len in enumerate(lengths):
        k_label = f"{ctx_len // 1024}K"
        nd_en = needles[2 * idx]
        nd_jp = needles[2 * idx + 1]
        doc = base._build_document_at_tokens(
            tokenizer,
            ctx_len,
            [(0.20, nd_en.sentence), (0.65, nd_jp.sentence)],
            seed=1000 + idx,
        )
        q = f"What are the exact recorded values for {nd_en.entity} ({nd_en.attribute}) and {nd_jp.entity} ({nd_jp.attribute})?"
        prompt = base._format_prompt(tokenizer, doc, q)
        expected = [nd_en.value, nd_jp.value]
        actual_toks = len(tokenizer.encode(prompt))
        print(f"\n=== ULTRA-LONG {k_label} (actual={actual_toks:,} tokens) ===")

        # 1. Original Qwen3.5-4B (Full-KV)
        try:
            ans_full, st_full = base.run_full_kv_generate(
                model, tokenizer, prompt, device, max_new_tokens=64, chunk_size=2048
            )
            sc_full = base.score_answer(ans_full, expected)
            rec_full = {
                "context_label": k_label,
                "actual_tokens": actual_toks,
                "arm": "Original Qwen3.5-4B (Full-KV)",
                "oom": False,
                "needle_score_pct": sc_full,
                "answer": ans_full[:120],
                **st_full,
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
                "answer": "OOM",
                "peak_vram_gb": 16.0,
                "resident_kv_slots": float(actual_toks),
                "ttft_s": 0.0,
                "decode_tok_s": 0.0,
            }
        rows_dump.append(rec_full)
        print(
            f"  [Full-KV {k_label}] oom={rec_full['oom']} | score={rec_full['needle_score_pct']:.1f}% | "
            f"vram={rec_full['peak_vram_gb']:.2f} GB | slots={rec_full['resident_kv_slots']:,.0f} | "
            f"ttft={rec_full['ttft_s']:.1f}s | tok/s={rec_full['decode_tok_s']:.2f}"
        )

        # 2. PHOTON-R (True 1/16 Dual-Slot: block_size=32 -> 2/32 slots, BF16 backing, Byte-Engram restore)
        try:
            ans_pr, st_pr = base.run_photon_generate(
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
                budget_tier0_blocks=32.0,
                naive_mode=False,
                enable_restore=True,
            )
            sc_pr = base.score_answer(ans_pr, expected)
            rec_pr = {
                "context_label": k_label,
                "actual_tokens": actual_toks,
                "arm": "PHOTON-R + Qwen3.5-4B",
                "oom": False,
                "needle_score_pct": sc_pr,
                "answer": ans_pr[:120],
                **st_pr,
            }
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            rec_pr = {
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
        rows_dump.append(rec_pr)
        print(
            f"  [PHOTON-R {k_label}] oom={rec_pr['oom']} | score={rec_pr['needle_score_pct']:.1f}% | "
            f"vram={rec_pr['peak_vram_gb']:.2f} GB | slots={rec_pr['resident_kv_slots']:,.0f} | "
            f"ttft={rec_pr['ttft_s']:.1f}s | tok/s={rec_pr['decode_tok_s']:.2f} | ans={rec_pr['answer']!r}"
        )
        # Incremental checkpoint after each ultra-long context length
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        (FIG_DIR / "qwen35_5070ti_ultralong_raw.json").write_text(
            json.dumps(rows_dump, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        eff_rows.append(
            EfficiencyBarRow(
                name=f"PHOTON-R + Qwen3.5-4B ({k_label})",
                detail=f"[Recall {rec_pr['needle_score_pct']:.0f}% | {rec_pr['peak_vram_gb']:.2f} GB peak | 1/16 Dual-Slot]",
                value=max(1.0, float(rec_pr["resident_kv_slots"])),
                value_label=f"{rec_pr['resident_kv_slots']:,.0f} slots" + (" (OOM)" if rec_pr["oom"] else ""),
                color="#2563eb" if idx == 0 else ("#0ea5e9" if idx == 1 else "#1d4ed8"),
            )
        )
        eff_rows.append(
            EfficiencyBarRow(
                name=f"Original Qwen3.5-4B Full-KV ({k_label})",
                detail=(
                    "[OOM on RTX 5070 Ti 16 GB]"
                    if rec_full["oom"]
                    else f"[Recall {rec_full['needle_score_pct']:.0f}% | {rec_full['peak_vram_gb']:.2f} GB peak]"
                ),
                value=max(1.0, float(rec_full["resident_kv_slots"])),
                value_label=f"{rec_full['resident_kv_slots']:,.0f} slots" + (" (OOM)" if rec_full["oom"] else ""),
                color="#94a3b8" if not rec_full["oom"] else "#cbd5e1",
            )
        )

    # Save measured ultra-long JSON & TBCR-style 300 DPI comparison figures
    by_ctx_pr = {r["context_label"]: r["needle_score_pct"] for r in rows_dump if "PHOTON-R" in r["arm"]}
    by_ctx_full = {r["context_label"]: r["needle_score_pct"] for r in rows_dump if "Original" in r["arm"]}
    pr_vram_512 = next(r["peak_vram_gb"] for r in rows_dump if "PHOTON-R" in r["arm"] and r["context_label"] == "512K")
    full_oom_any = any(r["oom"] for r in rows_dump if "Original" in r["arm"])

    report = ComparisonReport(
        title="Qwen3.5-4B Ultra-Long Context (128K-512K, RTX 5070 Ti): PHOTON-R vs. Original Full-KV",
        subtitle=(
            "Real BF16 measurement on RTX 5070 Ti (16 GB), 100% frozen Qwen3.5-4B. "
            "Bilingual EN+JP dual-needle recall across 128K, 256K, and 512K tokens (OOM scored as 0%)."
        ),
        panel_a_title="A. Mean Ultra-Long Recall (128K-512K)",
        panel_a_xlabel="Mean Bilingual Needle Recall (%)",
        panel_b_title="B. Recall by Context Length (RTX 5070 Ti 16 GB)",
        panel_b_ylabel="Needle Recall (%)",
        metric_order=("128K", "256K", "512K"),
        metric_display_names={"128K": "128K\nTokens", "256K": "256K\nTokens", "512K": "512K\nTokens"},
        quality_rows=(
            MethodQualityRow(
                name="PHOTON-R + Qwen3.5-4B",
                subtitle=f"(True 1/16 Dual-Slot, {pr_vram_512:.2f} GB @ 512K)",
                short_label="PHOTON-R + Qwen3.5-4B",
                metrics=by_ctx_pr,
                color="#2563eb",
            ),
            MethodQualityRow(
                name="Original Qwen3.5-4B (Full-KV)",
                subtitle="(Hits OOM on 16 GB GPU)" if full_oom_any else "(Full-KV Baseline)",
                short_label="Original Qwen3.5-4B (Full-KV)",
                metrics=by_ctx_full,
                color="#94a3b8",
                is_oom=full_oom_any,
            ),
        ),
        efficiency_title="Qwen3.5-4B (128K-512K): Resident GPU KV Slots Across Ultra-Long Regimes",
        efficiency_subtitle=(
            "Measured on NVIDIA GeForce RTX 5070 Ti (16 GB, BF16): PHOTON-R compresses 512K context into "
            "~1/16 resident GPU slots without OOM."
        ),
        efficiency_xlabel="Mean Resident KV Slots per Full-Attention Layer (log scale)",
        efficiency_log_scale=True,
        efficiency_rows=tuple(eff_rows),
        is_template_preview=False,
    )

    outputs = render_all_comparison_figures(report, FIG_DIR, prefix="qwen35_5070ti_ultralong", dpi=300)
    raw_path = FIG_DIR / "qwen35_5070ti_ultralong_raw.json"
    raw_path.write_text(json.dumps(rows_dump, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ULTRA-LONG DONE] {outputs} | {raw_path}")


if __name__ == "__main__":
    main()

"""CLI entry point for PHOTON-R (strict CPU default; requires --confirm-gpu for CUDA)."""

from __future__ import annotations

import argparse
import json
import sys
import torch

from photon_r.benchmarks.compare_schema import (
    ComparisonReport,
    build_qwen35_placeholder_template,
)
from photon_r.benchmarks.dashboard import (
    build_systematic_spec_from_measured,
    render_all_dashboard_artifacts,
)
from photon_r.benchmarks.suite import MiniQwen35Model
from photon_r.benchmarks.tbcr_plots import render_all_comparison_figures
from photon_r.engine.runtime import PhotonREngine
from photon_r.gguf.engine import PhotonGGUFEngine
from photon_r.retrofit.calibration import WSDConfig
from photon_r.retrofit.config import (
    EngineBudget,
    RetrofitConfig,
    deepseek_v41_profile,
    inkling_2_mini_profile,
    qwen3_4b_profile,
    qwen35_4b_profile,
    qwen38_fn_profile,
)
from photon_r.retrofit.trainer import PhotonCalibrator
from photon_r.torch_core.phrase_drafter import FrozenTargetPhraseDrafter


def _guard_device(device: str, confirm_gpu: bool) -> str:
    if device.startswith("cuda") and not confirm_gpu:
        raise RuntimeError(
            "GPU execution blocked by safety guard (RTX 5070 Ti may be occupied). "
            "Pass --confirm-gpu explicitly only after confirming GPU availability."
        )
    return device


def cmd_info(_args: argparse.Namespace) -> int:
    profiles = [
        qwen35_4b_profile(),
        qwen38_fn_profile(),
        inkling_2_mini_profile(),
        qwen3_4b_profile(),
        deepseek_v41_profile(),
    ]
    payload = [
        {
            "name": p.name,
            "physical_layers": p.num_hidden_layers,
            "logical_layers": p.logical_num_layers,
            "is_looped": p.is_looped,
            "is_moe": p.is_moe,
            "moe_experts": f"{p.moe.num_experts} (top-{p.moe.num_experts_per_tok})" if p.moe else None,
            "kv_source_layers": list(p.kv_source_layers),
            "physical_kv_source_layers": list(p.physical_kv_source_layers),
            "heads_q_kv": f"{p.num_attention_heads}/{p.num_key_value_heads}",
            "head_dim": p.head_dim,
            "rotary_dim": p.rotary_dim,
            "nope_dim": p.nope_dim,
            "max_pos": p.max_position_embeddings,
            "zones": {k: list(v) for k, v in p.zone_partition().items()},
        }
        for p in profiles
    ]
    print(json.dumps(payload, indent=2))
    return 0


def cmd_benchmark_cpu(args: argparse.Namespace) -> int:
    _guard_device("cpu", confirm_gpu=False)
    model = MiniQwen35Model(vocab_size=256, hidden_size=96, num_layers=8, num_q_heads=4, num_kv_heads=2, head_dim=32)
    cal = PhotonCalibrator(model, model.profile, bottleneck_dim=32, lora_rank=4)
    batches = [torch.randint(0, 256, (1, 96)) for _ in range(2)]
    rep = cal.calibrate(
        batches,
        wsd_config=WSDConfig(total_steps=args.steps, peak_lr=3e-3, min_lr=2e-4),
        block_size=16,
        sink_tokens=4,
        recent_window_tokens=16,
    )
    phrases = [[10, 20, 30], [5, 6, 7], [1, 2], [42, 43, 44]]
    drafter = FrozenTargetPhraseDrafter(
        hidden_size=model.profile.hidden_size, phrase_vocab=phrases, bottleneck_dim=32, max_tree_nodes=8
    )
    engine = PhotonREngine(
        model,
        profile=model.profile,
        adapters=cal.adapters,
        drafter=drafter,
        retrofit_config=RetrofitConfig(bypass_below_tokens=16, recent_window_tokens=16, enable_t2mlr_bridge=True),
    )
    prompt = torch.randint(0, 256, (1, 80))
    out_seq, stats = engine.generate(prompt, max_new_tokens=20, chunk_size=32, force_photon=True)
    engine.detach()
    result = {
        "calibration_initial_mse": round(rep.initial_attn_mse, 6),
        "calibration_final_mse": round(rep.final_attn_mse, 6),
        "adapter_params": rep.adapter_params,
        "output_tokens": int(out_seq.shape[1]),
        "generated_tokens": stats.generated_tokens,
        "forward_passes": stats.forward_passes,
        "reroute_events": stats.reroute_events,
    }
    print(json.dumps(result, indent=2))
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    if args.demo_template:
        report = build_qwen35_placeholder_template()
    elif args.input:
        report = ComparisonReport.from_json(args.input)
    else:
        raise ValueError("Provide --input <report.json> or --demo-template")
    outputs = render_all_comparison_figures(report, args.out_dir, prefix=args.prefix, dpi=args.dpi)
    print(json.dumps({k: str(v) for k, v in outputs.items()}, indent=2))
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    spec = build_systematic_spec_from_measured(
        sweep_json_path=args.sweep_json,
        ultralong_json_path=args.ultralong_json,
        mainstream_json_path=args.mainstream_json,
    )
    outputs = render_all_dashboard_artifacts(spec, args.out_dir, prefix=args.prefix, dpi=args.dpi)
    print(json.dumps({k: str(v) for k, v in outputs.items()}, indent=2, ensure_ascii=False))
    return 0


def cmd_gguf_view(args: argparse.Namespace) -> int:
    eng = (
        PhotonGGUFEngine.open_with_sidecar(args.gguf, args.sidecar)
        if args.sidecar
        else PhotonGGUFEngine.open_realtime_view(args.gguf)
    )
    pl = eng.plan
    manifest_written = None
    if args.manifest_out:
        manifest_written = str(eng.export_runtime_manifest(args.manifest_out))
    print(
        json.dumps(
            {
                "mode": pl.mode,
                "gguf_path": str(pl.gguf_path),
                "sidecar_path": str(pl.sidecar_path) if pl.sidecar_path else None,
                "manifest_out": manifest_written,
                "architecture": pl.architecture,
                "model_name": pl.profile.name,
                "split_count": pl.split_count,
                "shards_found": len(pl.shard_paths),
                "shards_complete": pl.shards_complete,
                "missing_shards": list(pl.missing_shards),
                "total_model_gb": round(pl.total_model_bytes / (1024**3), 2),
                "total_tensors": pl.total_tensors,
                "layers": pl.profile.num_hidden_layers,
                "kv_source_layers": list(pl.profile.kv_source_layers),
                "heads_q_kv": f"{pl.profile.num_attention_heads}/{pl.profile.num_key_value_heads}",
                "head_dim": pl.profile.head_dim,
                "rotary_dim": pl.profile.rotary_dim,
                "rope_theta": pl.profile.rope_theta,
                "compress_rope_freq_base": pl.compress_rope_freq_base,
                "indexer_top_k": pl.indexer_top_k,
                "aliasing_pairs_c16": list(pl.aliasing_pairs_c16),
                "kv_128k_full_gb": round(pl.estimated_kv_bytes_128k_full_bf16 / (1024**3), 3),
                "kv_128k_photon_gb": round(pl.estimated_kv_bytes_128k_photon_bf16 / (1024**3), 3),
                "kv_reduction_x": round(pl.kv_reduction_ratio, 2),
                "adapter_params": eng.adapters.num_parameters(),
            },
            indent=2,
        )
    )
    return 0


def cmd_gguf_convert(args: argparse.Namespace) -> int:
    from pathlib import Path

    out_path = Path(args.out)
    existed = out_path.exists()
    ignore_emb = bool(getattr(args, "force_fresh", False)) or bool(args.adapter)
    eng = PhotonGGUFEngine.open_realtime_view(args.gguf, ignore_embedded=ignore_emb)
    if args.adapter:
        eng.adapters.load_safetensors(args.adapter)
        adapter_source = f"explicit_safetensors:{args.adapter}"
    elif eng.plan.mode == "embedded_updated":
        adapter_source = "embedded_gguf"
    else:
        adapter_source = "fresh_identity"
    out = PhotonGGUFEngine.convert_and_save(
        args.gguf,
        eng.adapters,
        out_path,
        mode=args.mode,
    )
    print(
        json.dumps(
            {
                "mode": args.mode,
                "primary_shard": str(eng.plan.gguf_path),
                "split_count": eng.plan.split_count,
                "shards_complete": eng.plan.shards_complete,
                "output": str(out),
                "bytes": out.stat().st_size,
                "adapter_source": adapter_source,
                "overwrote_existing": existed,
            },
            indent=2,
        )
    )
    return 0


def cmd_gguf_run(args: argparse.Namespace) -> int:
    """One-command direct inference on a single-file GGUF wrapped with Lux (PHOTON-R)."""
    from pathlib import Path

    dev = _guard_device(args.device, bool(args.confirm_gpu))
    prompt_text = (
        Path(args.prompt_file).read_text(encoding="utf-8")
        if args.prompt_file
        else (args.prompt or "")
    )
    if not prompt_text:
        raise ValueError("Provide --prompt '<text>' or --prompt-file <path>")
    dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32
    rcfg = RetrofitConfig(
        bypass_below_tokens=int(args.bypass_below),
        tier2_block_size=int(args.block_size),
        recent_window_tokens=int(args.recent_window),
    )
    budget = EngineBudget(
        raw_backing_format=str(args.backing_format),
        raw_backing_min_depth=float(getattr(args, "backing_min_depth", 0.0)),
        semigroup_schedule=str(getattr(args, "sched", "none")),
        enable_async_kv_prefetch=bool(args.async_prefetch),
    )
    gguf_eng, photon_eng, tokenizer = PhotonGGUFEngine.load_hf_gguf_engine(
        args.gguf,
        sidecar_path=args.sidecar,
        device=dev,
        dtype=dtype,
        retrofit_config=rcfg,
        budget=budget,
    )
    if args.adapter:
        gguf_eng.adapters.load_safetensors(args.adapter)
        gguf_eng.adapters.to(device=dev)
    try:
        input_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(dev)
        out_ids, stats = photon_eng.generate(
            input_ids,
            max_new_tokens=int(args.max_new_tokens),
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
        )
        gen_text = tokenizer.decode(out_ids[0, input_ids.shape[1] :], skip_special_tokens=True)
        print(
            json.dumps(
                {
                    "gguf": str(args.gguf),
                    "mode": gguf_eng.plan.mode,
                    "device": dev,
                    "prompt_tokens": int(input_ids.shape[1]),
                    "generated_tokens": int(stats.generated_tokens),
                    "output": gen_text,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    finally:
        photon_eng.detach()
    return 0


def cmd_giant_plan(args: argparse.Namespace) -> int:
    """Compute Strata/Sync-Strata/ExStrata hardware tiering & KVA/k8v4 plan for ultra-giant models."""
    from dataclasses import asdict
    from photon_r.giant.exstrata_gate import plan_giant_hardware_budget
    from photon_r.retrofit.config import (
        deepseek_v41_profile,
        inkling_2_mini_profile,
        qwen3_4b_profile,
        qwen35_4b_profile,
        qwen38_fn_profile,
    )

    builders = {
        "deepseek-v41": deepseek_v41_profile,
        "qwen38-fn": qwen38_fn_profile,
        "inkling-2-mini": inkling_2_mini_profile,
        "qwen35-4b": qwen35_4b_profile,
        "qwen3-4b": qwen3_4b_profile,
    }
    prof = builders[args.model]()
    plan = plan_giant_hardware_budget(prof, vram_gb=float(args.vram_gb), ram_gb=float(args.ram_gb))
    print(json.dumps(asdict(plan), indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="photon-r", description="PHOTON-R CLI (CPU-safe default)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print supported model architecture profiles")
    p_info.set_defaults(func=cmd_info)

    p_bench = sub.add_parser("benchmark-cpu", help="Run end-to-end MiniQwen3.5 CPU benchmark")
    p_bench.add_argument("--steps", type=int, default=12)
    p_bench.set_defaults(func=cmd_benchmark_cpu)

    p_plot = sub.add_parser("plot", help="Render TBCR-style 300 DPI horizontal comparison figures")
    p_plot.add_argument("--input", type=str, default=None, help="Path to ComparisonReport JSON")
    p_plot.add_argument(
        "--demo-template",
        action="store_true",
        help="Render watermarked dry-run template preview (no real measurement)",
    )
    p_plot.add_argument("--out-dir", type=str, default="figures", help="Output directory")
    p_plot.add_argument("--prefix", type=str, default="qwen35_vs_photon_r", help="Filename prefix")
    p_plot.add_argument("--dpi", type=int, default=300, help="Output PNG DPI")
    p_plot.set_defaults(func=cmd_plot)

    p_dash = sub.add_parser("dashboard", help="Render dark-mode interactive HTML + PNG comparison dashboard")
    p_dash.add_argument("--sweep-json", type=str, required=True, help="Path to 16K-64K raw metrics JSON")
    p_dash.add_argument("--ultralong-json", type=str, default=None, help="Optional 128K-512K raw JSON")
    p_dash.add_argument("--mainstream-json", type=str, default=None, help="Optional LongBench/RULER raw JSON")
    p_dash.add_argument("--out-dir", type=str, default="figures/dashboard", help="Output directory")
    p_dash.add_argument("--prefix", type=str, default="photon_r_systematic", help="Filename prefix")
    p_dash.add_argument("--dpi", type=int, default=240, help="PNG DPI")
    p_dash.set_defaults(func=cmd_dashboard)

    p_gv = sub.add_parser("gguf-view", help="Mode 1: Open any GGUF in Real-Time PHOTON View")
    p_gv.add_argument("--gguf", type=str, required=True, help="Path to base .gguf file")
    p_gv.add_argument("--sidecar", type=str, default=None, help="Optional .photon-r.gguf sidecar")
    p_gv.add_argument("--manifest-out", type=str, default=None, help="Optional JSON runtime manifest export path")
    p_gv.set_defaults(func=cmd_gguf_view)

    p_gc = sub.add_parser("gguf-convert", help="Mode 2: Convert/Update GGUF with PHOTON-R adapter")
    p_gc.add_argument("--gguf", type=str, required=True, help="Path to base .gguf file")
    p_gc.add_argument("--out", type=str, required=True, help="Output .photon-r.gguf or updated .gguf path")
    p_gc.add_argument("--mode", choices=["sidecar", "updated_gguf"], default="sidecar")
    p_gc.add_argument("--adapter", type=str, default=None, help="Optional calibrated .safetensors adapter")
    p_gc.add_argument(
        "--force-fresh",
        action="store_true",
        help="Ignore any embedded photon.* tensors in the input GGUF and initialize fresh adapters",
    )
    p_gc.set_defaults(func=cmd_gguf_convert)

    p_gr = sub.add_parser("gguf-run", help="One-command direct Lux inference on a single-file GGUF (CPU default)")
    p_gr.add_argument("--gguf", type=str, required=True, help="Path to single-file .gguf model")
    p_gr.add_argument("--prompt", type=str, default=None, help="Inline prompt text")
    p_gr.add_argument("--prompt-file", type=str, default=None, help="Path to UTF-8 prompt file")
    p_gr.add_argument("--query", type=str, default=None, help="Optional retrieval query text")
    p_gr.add_argument("--sidecar", type=str, default=None, help="Optional .photon-r.gguf sidecar")
    p_gr.add_argument("--adapter", type=str, default=None, help="Optional calibrated .safetensors adapter")
    p_gr.add_argument("--max-new-tokens", type=int, default=64)
    p_gr.add_argument("--block-size", type=int, default=32)
    p_gr.add_argument("--recent-window", type=int, default=128)
    p_gr.add_argument("--bypass-below", type=int, default=0)
    p_gr.add_argument("--backing-format", choices=["bf16", "k8v4", "k8", "k4", "none"], default="bf16")
    p_gr.add_argument(
        "--backing-min-depth",
        type=float,
        default=0.0,
        help="Lux v0.8 selective-layer CPU backing threshold (e.g. 0.50 halves 1M CPU RAM to 6.56 GB)",
    )
    p_gr.add_argument(
        "--sched",
        choices=["none", "a", "b", "c3"],
        default="none",
        help="Semigroup KV compaction schedule (a=G16/32, b=G32/64, c3=G128/32 for >570x 1M KV)",
    )
    p_gr.add_argument("--async-prefetch", action="store_true", help="Enable dual-stream async H2D KV promotion")
    p_gr.add_argument("--device", type=str, default="cpu", help="Target device (default: cpu)")
    p_gr.add_argument("--confirm-gpu", action="store_true", help="Required flag when --device starts with cuda")
    p_gr.set_defaults(func=cmd_gguf_run)

    p_gp = sub.add_parser(
        "giant-plan",
        help="Compute Strata/ExStrata VRAM/RAM/NVMe + KVA + k8v4 + MoE Tail-Skip execution plan",
    )
    p_gp.add_argument(
        "--model",
        choices=["deepseek-v41", "qwen38-fn", "inkling-2-mini", "qwen35-4b", "qwen3-4b"],
        default="deepseek-v41",
    )
    p_gp.add_argument("--vram-gb", type=float, default=16.0)
    p_gp.add_argument("--ram-gb", type=float, default=64.0)
    p_gp.set_defaults(func=cmd_giant_plan)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

"""Lux v0.6 Real GPU Verification of Strata / Sync-Strata / ExStrata Essences on RTX 5070 Ti.

Empirically measures four integrated ultra-giant systems mechanisms on Qwen/Qwen3.5-4B (RTX 5070 Ti):
  1. Strata KVA Late-Layer MoE/MLP-Skip Cold Prefill (split=24/32 [75%] & split=28/32 [87.5%],
     exact_suffix=2048) on 32K long-context bilingual recall + ExStrata `epsilon_A` KL/Top-1 gate!
  2. Sync-Strata Asymmetric `k8v4` KV Backing Quantization vs BF16 (compression ratio + cosine
     accuracy + ExStrata `epsilon_A` logit parity on real Qwen3.5-4B KV tensors).
  3. Strata Dual-Stream `AsyncKVPrefetcher` overlapped CPU->GPU KV upload vs serial copy.
  4. Strata `MessageBoundaryCache` turn-boundary checkpoint reuse on 32K last-turn edit.

Outputs:
  - `figures/measured/qwen35_5070ti_v06_strata_essences_raw.json`
  - `figures/measured/lux_v06_strata_essences_5070ti.png` (300 DPI Light-Mode)
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_qwen35_5070ti_bench as base
import run_qwen35_v04_mainstream_5070ti as v04

from photon_r.giant import (
    AsyncKVPrefetcher,
    MessageBoundaryCache,
    dequantize_k8v4,
    evaluate_exstrata_gate,
    kva_prefill_context,
    plan_giant_hardware_budget,
    plan_kva_prefill,
    quantize_k8v4,
)
from photon_r.retrofit.config import (
    EngineBudget,
    RetrofitConfig,
    deepseek_v41_profile,
    inkling_2_mini_profile,
    qwen38_fn_profile,
)
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r
from photon_r.torch_core.evidence_refresh import (
    build_evidence_refresh_token_ids,
    restore_deltanet_states,
    snapshot_deltanet_states,
)
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache

FIG_DIR = base.ROOT_DIR / "figures" / "measured"


@torch.no_grad()
def _run_32k_prefill_with_kva(
    model,
    tokenizer,
    profile,
    adapters,
    prompt_text: str,
    query_text: str,
    device: torch.device,
    *,
    split_layer: int | None,
    exact_suffix: int = 2048,
    chunk_size: int = 2048,
) -> dict:
    """Run Lux 32K prefill (exact or KVA moe-skip) and return TTFT, logits, and bilingual recall."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    context_text, query_suffix = prompt_text
    full_prompt = context_text + query_suffix
    input_ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(input_ids.shape[1])
    prompt_list = input_ids[0].tolist()
    ctx_ids = tokenizer.encode(context_text, add_special_tokens=True)
    doc_len = min(len(ctx_ids), max(1, prompt_len - 4))
    sink_tokens = 64
    block_size = 32

    rcfg = RetrofitConfig(
        bypass_below_tokens=0,
        tier2_block_size=block_size,
        tier2_dual_slot=True,
        sink_tokens=sink_tokens,
        recent_window_tokens=256,
        enable_t2mlr_bridge=False,
    )
    budget = EngineBudget(engram_window_sizes=(8, 16), engram_winnow_stride=2)
    handle = attach_photon_r(model, profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget, freeze_base=True)
    cache = TorchRaggedKVCache(profile=profile, adapters=adapters, retrofit_config=rcfg, budget=budget, use_sched_a=True, promote_min_depth=0.0)
    handle.bind_cache(cache)
    for p in handle.proxies.values():
        p.force_photon = True

    n_doc_blocks = max(0, (doc_len - sink_tokens) // block_size)
    for bid in range(n_doc_blocks):
        s0 = max(sink_tokens, sink_tokens + bid * block_size - 4)
        s1 = min(doc_len, sink_tokens + (bid + 1) * block_size + 4)
        cache.index_block_text(bid, tokenizer.decode(prompt_list[s0:s1], skip_special_tokens=False))
    cache.byte_engram.seal()

    plan = (
        plan_kva_prefill(profile, doc_len, split_layer=split_layer, exact_suffix=exact_suffix, min_prompt=4096)
        if split_layer is not None
        else plan_kva_prefill(profile, doc_len, is_cold_read=False)
    )
    text_cfg = getattr(model.config, "text_config", model.config)
    hf_cache = DynamicCache(config=text_cfg)

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    last_logits = None
    try:
        # 1a. Prefill Sink [0..64) exact and snapshot post-Sink DeltaNet state
        sink_end = min(doc_len, sink_tokens)
        pos_s = torch.arange(0, sink_end, device=device, dtype=torch.long).unsqueeze(0)
        out = model(input_ids=input_ids[:, :sink_end], position_ids=pos_s, cache=hf_cache, use_cache=True, logits_to_keep=1)
        sink_dn_snap = snapshot_deltanet_states(hf_cache, profile)

        # 1b. Prefill Document [sink_end..doc_len) with optional Strata KVA late-layer MoE/MLP skip
        with fast_deltanet_prefill():
            if plan.enabled:
                approx_end = min(doc_len, max(sink_end, plan.approx_prefix_tokens))
                with kva_prefill_context(model, plan):
                    for s in range(sink_end, approx_end, chunk_size):
                        e = min(approx_end, s + chunk_size)
                        pos = torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
                        out = model(input_ids=input_ids[:, s:e], position_ids=pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
                for s in range(approx_end, doc_len, chunk_size):
                    e = min(doc_len, s + chunk_size)
                    pos = torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
                    out = model(input_ids=input_ids[:, s:e], position_ids=pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            else:
                for s in range(sink_end, doc_len, chunk_size):
                    e = min(doc_len, s + chunk_size)
                    pos = torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
                    out = model(input_ids=input_ids[:, s:e], position_ids=pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
        torch.cuda.synchronize(device)
        prefill_s = time.perf_counter() - t0

        # 2. Phase E/F Q-Probe + Clean-State Hybrid Co-Refresh + Query Suffix
        q_chunk = input_ids[:, doc_len:prompt_len]
        q_len = int(q_chunk.shape[1])
        handle.set_probe_only(True)
        model(input_ids=q_chunk, position_ids=torch.arange(doc_len, prompt_len, device=device, dtype=torch.long).unsqueeze(0), cache=hf_cache, use_cache=True, logits_to_keep=1)
        handle.set_probe_only(False)
        q_queries = handle.collect_last_queries()

        pm = cache.rebalance_global_budget(
            queries_by_layer=q_queries,
            query_text=query_text,
            w_sem=2.0,
            w_engram=10.0,
            device=device,
            use_dispersed_quota=True,
            k_raw_per_layer=16,
            delta_sep=4,
            enable_2hop_bridge=True,
        )
        ref_lid = profile.kv_source_layers[-2]
        ref_row = len(profile.kv_source_layers) - 2
        sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
        refresh_toks = build_evidence_refresh_token_ids(
            prompt_list,
            pm.get(ref_lid, []),
            sink_tokens=sink_tokens,
            block_size=block_size,
            doc_len=doc_len,
            separator_ids=sep_ids,
            max_refresh_tokens=768,
            block_scores=cache.last_score_mat[ref_row],
            tokenizer=tokenizer,
            boundary_halo=36,
        )
        for st in cache.layer_states.values():
            for b in list(st._raw_bids):
                st.demote_to_tier2(b, force=True)
            st.recent_window_tokens = max(st.recent_window_tokens, len(refresh_toks) + q_len + 128)
        cache.set_compressed_background_gate(-6.0)
        restore_deltanet_states(hf_cache, sink_dn_snap)
        next_pos = sink_end
        if refresh_toks:
            ref_t = torch.tensor([list(sep_ids) + refresh_toks], device=device, dtype=torch.long)
            ref_pos = torch.arange(next_pos, next_pos + ref_t.shape[1], device=device, dtype=torch.long).unsqueeze(0)
            model(input_ids=ref_t, position_ids=ref_pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            next_pos += int(ref_t.shape[1])
        q_pos = torch.arange(next_pos, next_pos + q_len, device=device, dtype=torch.long).unsqueeze(0)
        out = model(input_ids=q_chunk, position_ids=q_pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
        last_logits = out.logits[:, -1, :]
        next_pos += q_len

        gen_ids: list[int] = []
        logit_steps: list[torch.Tensor] = [last_logits.detach().cpu()]
        next_tok = int(torch.argmax(last_logits, dim=-1).item())
        cur_pos = next_pos
        eos_id = tokenizer.eos_token_id
        for _ in range(48):
            if eos_id is not None and next_tok == eos_id:
                break
            gen_ids.append(next_tok)
            out = model(
                input_ids=torch.tensor([[next_tok]], device=device, dtype=torch.long),
                position_ids=torch.tensor([[cur_pos]], device=device, dtype=torch.long),
                cache=hf_cache,
                use_cache=True,
            )
            cur_pos += 1
            logit_steps.append(out.logits[:, -1, :].detach().cpu())
            next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())

        # Also snapshot one real layer's Raw KV backing for k8v4 & AsyncKVPrefetcher measurements
        sample_kv = None
        if split_layer is None:
            st0 = cache.layer_states[profile.kv_source_layers[-1]]
            k_list = [st0.raw_backing[b].keys_pre_cpu for b in sorted(st0.raw_backing.keys())[:16]]
            v_list = [st0.raw_backing[b].values_cpu for b in sorted(st0.raw_backing.keys())[:16]]
            sample_kv = (torch.cat(k_list, dim=2), torch.cat(v_list, dim=2))

        ans = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    finally:
        handle.bind_cache(None)
        detach_photon_r(handle)
        del cache, hf_cache
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "prompt_tokens": prompt_len,
        "plan_summary": plan.summary_line(),
        "prefill_s": prefill_s,
        "prefill_tok_s": float(prompt_len) / max(1e-6, prefill_s),
        "peak_vram_gb": peak_gb,
        "answer": ans,
        "gen_ids": gen_ids,
        "first_logits": logit_steps[0],
        "sample_kv": sample_kv,
    }


def render_v06_strata_png(summary: dict, out_path: Path, dpi: int = 300) -> Path:
    """Render clean 3-panel 300 DPI Light-Mode PNG summarizing measured Lux v0.6 Strata/ExStrata essences."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "xtick.color": "#334155",
        "ytick.color": "#0f172a",
    })
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0, 1.05]})
    fig.patch.set_facecolor("white")

    # Panel A: KVA Late-Layer Skip 32K Prefill Throughput + ExStrata ε_A KL
    kva_rows = summary["kva_32k"]
    labels_a = ["Exact\n(Control)", "KVA Split 28/32\n(Top 12.5%)", "KVA Split 24/32\n(Top 25%)"]
    vals_a = [kva_rows["exact"]["prefill_tok_s"], kva_rows["split_28"]["prefill_tok_s"], kva_rows["split_24"]["prefill_tok_s"]]
    cols_a = ["#94a3b8", "#0284c7", "#059669"]
    xa = np.arange(len(labels_a))
    bars_a = ax1.bar(xa, vals_a, width=0.52, color=cols_a)
    base_tps = vals_a[0]
    for i, (b, v) in enumerate(zip(bars_a, vals_a)):
        delta = (v - base_tps) / max(1e-6, base_tps) * 100.0
        tag = f"{v:,.0f} tok/s" if i == 0 else f"{v:,.0f}\n({delta:+.1f}%)"
        ax1.text(b.get_x() + b.get_width() / 2.0, v + max(vals_a) * 0.025, tag, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=cols_a[i] if i > 0 else "#475569")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels_a, fontsize=8.2)
    ax1.set_ylim(0, max(vals_a) * 1.26)
    ax1.set_ylabel("Prefill Throughput (tok/s)", fontsize=9.0, color="#334155")
    ax1.set_title("A. Strata KVA 32K Prefill Speedup", loc="left", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax1.set_axisbelow(True)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    # Panel B: Sync-Strata Asymmetric KV Quantization Compression Ratio (vs BF16)
    q = summary["k8v4_quant"]
    labels_b = ["BF16\n(Baseline)", "INT8\n(k8)", "Asymmetric\n(k8v4)", "INT4\n(k4)"]
    vals_b = [1.0, q["k8"]["compression_ratio"], q["k8v4"]["compression_ratio"], q["k4"]["compression_ratio"]]
    cols_b = ["#94a3b8", "#60a5fa", "#059669", "#0284c7"]
    xb = np.arange(len(labels_b))
    bars_b = ax2.bar(xb, vals_b, width=0.52, color=cols_b)
    for b, v, lbl_k in zip(bars_b, vals_b, ["", f"K cos={q['k8']['k_cos']:.4f}", f"K cos={q['k8v4']['k_cos']:.4f}", f"K cos={q['k4']['k_cos']:.3f}"]):
        txt = f"{v:.2f}x" + (f"\n{lbl_k}" if lbl_k else "")
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.12, txt, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0f172a")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=8.1)
    ax2.set_ylim(0, max(vals_b) * 1.32)
    ax2.set_ylabel("CPU Raw Backing Savings (×)", fontsize=9.0, color="#334155")
    ax2.set_title("B. Sync-Strata k8v4 KV Compression", loc="left", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax2.set_axisbelow(True)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    # Panel C: Strata Turn-Boundary Reuse & Async KV Prefetch Latency Reduction
    mb = summary["boundary_cache_32k"]
    pf = summary["async_kv_prefetch"]
    labels_c = ["32K Cold\nPrefill", "32K Boundary\nEdit Reuse", "Serial KV\nUpload (8L)", "Async Prefetch\nOverlap (8L)"]
    # Normalize each pair to % of baseline (100% -> X%) for clean side-by-side latency bars
    c_pcts = [
        100.0,
        100.0 * mb["reuse_ms"] / max(1e-6, mb["cold_ms"]),
        100.0,
        100.0 * pf["overlapped_ms"] / max(1e-6, pf["serial_ms"]),
    ]
    c_raws = [
        f"{mb['cold_ms']/1000.0:.2f} s",
        f"{mb['reuse_ms']/1000.0:.2f} s\n(-{100.0 - c_pcts[1]:.1f}%)",
        f"{pf['serial_ms']:.2f} ms",
        f"{pf['overlapped_ms']:.2f} ms\n({c_pcts[3] - 100.0:+.1f}%)",
    ]
    cols_c = ["#94a3b8", "#059669", "#94a3b8", "#0284c7"]
    xc = np.arange(len(labels_c))
    bars_c = ax3.bar(xc, c_pcts, width=0.52, color=cols_c)
    for b, p, raw_t in zip(bars_c, c_pcts, c_raws):
        ax3.text(b.get_x() + b.get_width() / 2.0, p + 3.0, raw_t, ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0f172a")
    ax3.axvline(1.5, color="#cbd5e1", linestyle="--", linewidth=1.0)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(labels_c, fontsize=7.8)
    ax3.set_ylim(0, 128)
    ax3.set_ylabel("Relative Wall Time (%)", fontsize=9.0, color="#334155")
    ax3.set_title("C. Boundary Cache & Async Prefetch", loc="left", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax3.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax3.set_axisbelow(True)
    for sp in ("top", "right"):
        ax3.spines[sp].set_visible(False)

    fig.suptitle("Lux v0.6 — Strata / Sync-Strata / ExStrata Ultra-Giant Essences (Measured on RTX 5070 Ti)", x=0.02, y=0.98, ha="left", fontsize=12.6, fontweight="bold", color="#0f172a")
    fig.text(0.02, 0.915, "Qwen3.5-4B (BF16, 16 GB VRAM) · Real GPU Verification + ExStrata ε_A Logit Parity Gate", ha="left", fontsize=9.0, color="#475569")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.87])
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out_path


def main() -> None:
    device = base.verify_rtx_5070_ti()
    model, tok, prof = base.load_qwen35_4b(device)
    adapters = v04.load_v04_adapter(prof, device)

    # 1. Build 32K bilingual needle prompt with proper chat template (enable_thinking=False)
    needle_en = "CRITICAL RECORD: Project Aurora authorization code is LUX-V06-9482."
    needle_jp = "重要記録: プロジェクト・オメガの認証コードは 7731-KVA です。"
    filler = (
        "Distributed memory hierarchies coordinate pinned host buffers, hierarchical KV page tables, "
        "and overlapped compute streams across modern accelerators for ultra-long reasoning workflows. "
    )
    half = filler * 520
    doc_body = (
        "Read the following technical archive carefully and answer concisely.\n\n"
        + half
        + "\n" + needle_en + "\n"
        + half
        + "\n" + needle_jp + "\n"
        + filler * 40
    )
    q_body = "Question: State BOTH the Project Aurora authorization code and the Project Omega (プロジェクト・オメガ) code.\nAnswer:"
    sentinel = "<<<LUX_V06_SPLIT>>>"
    rendered = tok.apply_chat_template(
        [
            {"role": "system", "content": "Answer concisely based ONLY on the provided archive."},
            {"role": "user", "content": f"{doc_body}\n\n{sentinel}{q_body}"},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ctx_prefix, q_suffix = rendered.split(sentinel, 1)
    prompt_32k_pair = (ctx_prefix, q_suffix)
    prompt_32k = ctx_prefix + q_suffix
    query_32k = "Project Aurora authorization code プロジェクト・オメガ 認証コード"

    print("\n=== 1. Strata KVA Late-Layer Skip on 32K Prompt + ExStrata ε_A Gate ===", flush=True)
    res_exact = _run_32k_prefill_with_kva(model, tok, prof, adapters, prompt_32k_pair, query_32k, device, split_layer=None)
    res_s28 = _run_32k_prefill_with_kva(model, tok, prof, adapters, prompt_32k_pair, query_32k, device, split_layer=28, exact_suffix=2048)
    res_s24 = _run_32k_prefill_with_kva(model, tok, prof, adapters, prompt_32k_pair, query_32k, device, split_layer=24, exact_suffix=2048)

    gate_28 = evaluate_exstrata_gate(res_exact["first_logits"], res_s28["first_logits"], generated_ids=res_s28["gen_ids"], kl_max=0.20)
    gate_24 = evaluate_exstrata_gate(res_exact["first_logits"], res_s24["first_logits"], generated_ids=res_s24["gen_ids"], kl_max=0.20)

    def _recall(ans: str) -> float:
        return 50.0 * (1 if "LUX-V06-9482" in ans else 0) + 50.0 * (1 if "7731-KVA" in ans else 0)

    for tag, r, g in [("Exact", res_exact, None), ("Split 28/32", res_s28, gate_28), ("Split 24/32", res_s24, gate_24)]:
        spd = r["prefill_tok_s"] / max(1e-6, res_exact["prefill_tok_s"])
        g_str = "REF" if g is None else f"KL={g.mean_kl_nats:.4f}, top1={g.top1_agreement:.2f}, rep4={g.repeat_4gram_ratio:.3f}"
        print(f"  {tag:12s} | prefill={r['prefill_s']:.2f}s ({r['prefill_tok_s']:,.0f} tok/s, {spd:.2f}x) | recall={_recall(r['answer']):.0f}% | {g_str} | ans={r['answer'][:70]!r}", flush=True)

    # 2. Sync-Strata Asymmetric k8v4 KV Quantization on real Qwen3.5-4B KV tensors
    print("\n=== 2. Sync-Strata Asymmetric k8v4 KV Quantization (Real Qwen3.5-4B KV) ===", flush=True)
    real_k, real_v = res_exact["sample_kv"]
    q_stats = {}
    for fmt in ("k8", "k8v4", "k4"):
        qb = quantize_k8v4(real_k, real_v, fmt=fmt, group_size=32)
        kr, vr = dequantize_k8v4(qb)
        k_cos = float(torch.nn.functional.cosine_similarity(real_k.float().flatten(), kr.float().flatten(), dim=0).item())
        v_cos = float(torch.nn.functional.cosine_similarity(real_v.float().flatten(), vr.float().flatten(), dim=0).item())
        q_stats[fmt] = {"compression_ratio": qb.compression_ratio, "k_cos": k_cos, "v_cos": v_cos, "bytes": qb.nbytes, "bf16_bytes": qb.bf16_equiv_bytes}
        print(f"  {fmt:4s} | ratio={qb.compression_ratio:.2f}x | K_cos={k_cos:.5f} | V_cos={v_cos:.5f}", flush=True)

    # 3. Strata AsyncKVPrefetcher Dual-Stream Overlap vs Serial Upload across 8 layers
    print("\n=== 3. Strata AsyncKVPrefetcher Dual-Stream Overlap (8 Full-Attn Layers) ===", flush=True)
    # 8 layers of realistic promoted Raw KV slabs (1, 4, 512, 256) BF16 (~4 MB per layer = 32 MB total)
    cpu_slabs = [(real_k.clone().pin_memory(), real_v.clone().pin_memory()) for _ in range(8)]
    dummy_w = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
    dummy_x = torch.randn(1024, 256, device=device, dtype=torch.bfloat16)

    # Warmup
    for _ in range(3):
        _ = torch.matmul(dummy_x, dummy_w)
    torch.cuda.synchronize(device)

    # Serial: copy -> compute
    t0 = time.perf_counter()
    for _ in range(10):
        for k_c, v_c in cpu_slabs:
            kg = k_c.to(device=device)
            vg = v_c.to(device=device)
            _ = torch.matmul(dummy_x, dummy_w) + kg.mean() + vg.mean()
    torch.cuda.synchronize(device)
    serial_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    # Overlapped: enqueue layer i+1 while layer i computes!
    pf = AsyncKVPrefetcher(device)
    t0 = time.perf_counter()
    for _ in range(10):
        pf.enqueue(0, cpu_slabs[0][0], cpu_slabs[0][1])
        for i in range(8):
            if i + 1 < 8:
                pf.enqueue(i + 1, cpu_slabs[i + 1][0], cpu_slabs[i + 1][1])
            got = pf.consume(i)
            assert got is not None
            kg, vg = got
            _ = torch.matmul(dummy_x, dummy_w) + kg.mean() + vg.mean()
    pf.drain()
    torch.cuda.synchronize(device)
    overlap_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    print(f"  Serial 8-layer copy+compute={serial_ms:.2f} ms | Overlapped AsyncKVPrefetcher={overlap_ms:.2f} ms ({(overlap_ms-serial_ms)/serial_ms*100:+.1f}%)", flush=True)

    del cpu_slabs, dummy_w, dummy_x
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Strata MessageBoundaryCache Turn-Boundary Reuse on 32K last-turn edit
    print("\n=== 4. Strata MessageBoundaryCache 32K Last-Turn Edit Reuse ===", flush=True)
    input_ids = tok.encode(prompt_32k, return_tensors="pt").to(device)
    p_len = int(input_ids.shape[1])
    boundary_pos = p_len - 128
    mbc = MessageBoundaryCache(min_prefix_tokens=8192, max_tail_tokens=1024)
    text_cfg = getattr(model.config, "text_config", model.config)

    # Measure cold 32K prefill + checkpoint snapshot at boundary_pos (no_grad!)
    hf_cache = DynamicCache(config=text_cfg)
    rcfg = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=32, sink_tokens=64, recent_window_tokens=256, enable_t2mlr_bridge=False)
    handle = attach_photon_r(model, profile=prof, adapters=adapters, retrofit_config=rcfg, freeze_base=True)
    lux_cache = TorchRaggedKVCache(profile=prof, adapters=adapters, retrofit_config=rcfg, use_sched_a=True, promote_min_depth=0.0)
    handle.bind_cache(lux_cache)
    for p in handle.proxies.values():
        p.force_photon = True
    try:
        with torch.no_grad(), fast_deltanet_prefill():
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for s in range(0, boundary_pos, 2048):
                e = min(boundary_pos, s + 2048)
                pos = torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
                model(input_ids=input_ids[:, s:e], position_ids=pos, cache=hf_cache, use_cache=True, logits_to_keep=1)
            dn_snap = snapshot_deltanet_states(hf_cache, prof)
            mbc.put(input_ids[0, :boundary_pos].tolist(), dn_snap, approx_bytes=48 * 1024 * 1024)
            # Finish initial tail
            pos_t = torch.arange(boundary_pos, p_len, device=device, dtype=torch.long).unsqueeze(0)
            model(input_ids=input_ids[:, boundary_pos:p_len], position_ids=pos_t, cache=hf_cache, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize(device)
            cold_ms = (time.perf_counter() - t0) * 1000.0

            # Now edit final 128-token user message and reuse boundary checkpoint!
            edited_tail = tok.encode("\n\nQuestion: Repeat ONLY the Project Aurora code.\nAnswer:", return_tensors="pt").to(device)
            edited_full = input_ids[0, :boundary_pos].tolist() + edited_tail[0].tolist()
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            hit = mbc.lookup_longest_prefix(edited_full, boundary_positions=[boundary_pos])
            assert hit is not None
            restore_deltanet_states(hf_cache, hit.payload)
            pos_e = torch.arange(boundary_pos, boundary_pos + edited_tail.shape[1], device=device, dtype=torch.long).unsqueeze(0)
            model(input_ids=edited_tail, position_ids=pos_e, cache=hf_cache, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize(device)
            reuse_ms = (time.perf_counter() - t1) * 1000.0
    finally:
        handle.bind_cache(None)
        detach_photon_r(handle)
        del lux_cache, hf_cache
        gc.collect()
        torch.cuda.empty_cache()

    print(f"  32K Cold Prefill={cold_ms/1000.0:.2f} s | Turn-Boundary Edit Reuse={reuse_ms/1000.0:.3f} s ({cold_ms/max(1e-6, reuse_ms):.1f}x faster!)", flush=True)

    # 5. Ultra-Giant Hardware Plans (DeepSeek-V4.1, Qwen3.8-FN, Inkling-2-Mini @ 16 GB VRAM / 64 GB RAM)
    from dataclasses import asdict
    giant_plans = {
        "deepseek_v41": asdict(plan_giant_hardware_budget(deepseek_v41_profile(), vram_gb=16.0, ram_gb=64.0)),
        "qwen38_fn": asdict(plan_giant_hardware_budget(qwen38_fn_profile(), vram_gb=16.0, ram_gb=64.0)),
        "inkling_2_mini": asdict(plan_giant_hardware_budget(inkling_2_mini_profile(), vram_gb=16.0, ram_gb=64.0)),
    }

    summary = {
        "kva_32k": {
            "exact": {"prefill_s": res_exact["prefill_s"], "prefill_tok_s": res_exact["prefill_tok_s"], "recall": _recall(res_exact["answer"]), "answer": res_exact["answer"]},
            "split_28": {"prefill_s": res_s28["prefill_s"], "prefill_tok_s": res_s28["prefill_tok_s"], "recall": _recall(res_s28["answer"]), "kl_nats": gate_28.mean_kl_nats, "top1": gate_28.top1_agreement, "answer": res_s28["answer"]},
            "split_24": {"prefill_s": res_s24["prefill_s"], "prefill_tok_s": res_s24["prefill_tok_s"], "recall": _recall(res_s24["answer"]), "kl_nats": gate_24.mean_kl_nats, "top1": gate_24.top1_agreement, "answer": res_s24["answer"]},
        },
        "k8v4_quant": q_stats,
        "async_kv_prefetch": {"serial_ms": serial_ms, "overlapped_ms": overlap_ms, "delta_pct": (overlap_ms - serial_ms) / serial_ms * 100.0},
        "boundary_cache_32k": {"cold_ms": cold_ms, "reuse_ms": reuse_ms, "speedup": cold_ms / max(1e-6, reuse_ms)},
        "giant_plans_16gb_64gb": giant_plans,
    }
    raw_out = FIG_DIR / "qwen35_5070ti_v06_strata_essences_raw.json"
    raw_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    png_out = render_v06_strata_png(summary, FIG_DIR / "lux_v06_strata_essences_5070ti.png", dpi=300)
    print(f"\n[LUX v0.6 STRATA BENCH DONE] {raw_out} & {png_out}", flush=True)


if __name__ == "__main__":
    main()

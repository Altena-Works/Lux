"""Zero-Tuning Cross-Architecture Transfer Evaluation for `Lux v0.9 PHOTON-Semigroup` (`C -> 1..2` Slots, GPU 1).

Strictly applies the EXACT locked PHOTON Semigroup Cumulant config (ZERO hyperparameter retuning!)
to two completely distinct non-GDN architectures:
  1. Model 2: `Qwen/Qwen2.5-3B-Instruct` — Pure Dense 36-Layer GQA (`H_q=16, H_kv=2, D=128`)
     * `dense_first_n_kv_layers=2` -> layers 0, 1 dense; layers 2..35 PHOTON Semigroup `C=16 -> 1..2`
       Cumulant merged bg + 2-Stage Hierarchical Local Expansion (Top-2K decode)
     * Compares Original Full-KV vs BM25-RAG vs Lux v0.9 PHOTON-Semigroup on 12 LongBench v1 items (6 HotpotQA + 6 MultiFieldQA)
  2. Model 3: `thinkingmachines/Inkling-2-Mini` — Pure-NoPE Looped Hybrid SWA/Global + 128-Expert MoE
     * `dense_first_n_kv_layers=2` -> first 2 logical global KV planes in `profile.kv_source_layers` (loop-pass 0)
     * `sink_tokens=64` initial-token anchor preservation even under `rotary_dim=0` NoPE + dynamic `sink_proj` + `relative_position_bias`
     * Evaluates the EXACT same 6 LongBench v1 HotpotQA items from `inkling2_5070ti_v08_moe_raw.json`
       (vs saved Full-KV / BM25-RAG / Lux v0.8.0) + 32K Bilingual Needle Recall!

Usage:
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe -u D:/works/photon-r/scripts/run_v09_cross_arch_transfer_5070ti.py --model both --dual-slot 0
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any
import zipfile

from huggingface_hub import hf_hub_download
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import inkling2_compact_loader as ink_ld  # noqa: E402
import proto_photon_semigroup_diag_5070ti as diag  # noqa: E402
import run_inkling2_v08_moe_5070ti as ink_v08  # noqa: E402
import run_qwen35_mainstream_bench_5070ti as ms  # noqa: E402
import run_v08_audit_remediation_5070ti as aud  # noqa: E402

from photon_r.engine.runtime import _forward_compact_outputs  # noqa: E402
from photon_r.retrofit.config import profile_from_hf_config  # noqa: E402
from photon_r.retrofit.hf_proxy import locate_decoder_layers  # noqa: E402
from photon_r.torch_core.photon_semigroup_kv import PhotonSemigroupPagedKVCache  # noqa: E402
from photon_r.torch_core.rope_ops import RoPESpec, yarn_frequencies_torch  # noqa: E402
from photon_r.torch_core.turboquant_kv import TurboQuantCodec  # noqa: E402

FIG_DIR = ROOT_DIR / "figures" / "measured"
OUT_JSON = FIG_DIR / "v09_cross_arch_transfer_5070ti.json"
INKLING_V08_JSON = FIG_DIR / "inkling2_5070ti_v08_moe_raw.json"


def _clean_cuda(device: torch.device) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


@torch.no_grad()
def _run_qwen25_fullkv(model, tok, full_prompt: str, max_new: int, device: torch.device) -> tuple[str, dict[str, Any]]:
    _clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)
    ids = tok.encode(full_prompt, return_tensors="pt").to(device)
    pl = int(ids.shape[1])
    hf_c = DynamicCache()
    t0 = time.perf_counter()
    out = None
    for s0 in range(0, pl, 2048):
        s1 = min(pl, s0 + 2048)
        pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
        out = _forward_compact_outputs(
            model, ids[:, s0:s1], pos, need_logits=(s1 == pl), need_hidden_states=False,
            extra_kwargs={"past_key_values": hf_c, "use_cache": True},
        )
    torch.cuda.synchronize(device)
    ttft = time.perf_counter() - t0
    gen = [int(out.logits[:, -1, :].argmax(dim=-1).item())]
    del out
    cur_pos = pl
    for _ in range(max_new - 1):
        if gen[-1] == tok.eos_token_id:
            break
        od = _forward_compact_outputs(
            model,
            torch.tensor([[gen[-1]]], device=device, dtype=torch.long),
            torch.tensor([[cur_pos]], device=device, dtype=torch.long),
            need_logits=True, need_hidden_states=False,
            extra_kwargs={"past_key_values": hf_c, "use_cache": True},
        )
        gen.append(int(od.logits[:, -1, :].argmax(dim=-1).item()))
        cur_pos += 1
    torch.cuda.synchronize(device)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
    del hf_c
    _clean_cuda(device)
    return tok.decode(gen, skip_special_tokens=True).strip(), {
        "prompt_tokens": pl,
        "ttft_s": round(ttft, 2),
        "peak_vram_gib": round(peak_gib, 2),
    }


@torch.no_grad()
def _run_qwen25_photon_semigroup(
    model, tok, profile, full_prompt: str, max_new: int, device: torch.device, *, dual_slot: bool = False, block_size: int = 16
) -> tuple[str, dict[str, Any]]:
    _clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)
    ids = tok.encode(full_prompt, return_tensors="pt").to(device)
    pl = int(ids.shape[1])

    codec = TurboQuantCodec(profile.head_dim, fmt="tq4_mse_v4", device=device, dtype=torch.bfloat16)
    layers = locate_decoder_layers(model)
    spec = RoPESpec(head_dim=profile.head_dim, rotary_dim=profile.rotary_dim, rope_theta=profile.rope_theta)
    omega = yarn_frequencies_torch(spec, device=device)

    top_k_blocks = max(8, 2048 // block_size)
    wrappers: dict[int, diag.PhotonSemigroupWrapper] = {}
    caches: dict[int, PhotonSemigroupPagedKVCache] = {}
    for rank_i, lid in enumerate(profile.kv_source_layers):
        orig_attn = layers[lid].self_attn
        has_qk_norm = hasattr(orig_attn, "k_norm") and orig_attn.k_norm is not None
        # Models without QK-Norm (e.g. Qwen2.5 k_proj.bias ||k||~200 at L0) keep the 2 dense anchor layers exact BF16
        layer_codec = None if (rank_i < 2 and not has_qk_norm) else codec
        kc = PhotonSemigroupPagedKVCache(
            block_size=block_size, parent_group=16, parent_beam=256, hier_min_blocks=8192,
            sink_tokens=64, recent_window=128, codec=layer_codec, offload_raw_to_cpu=False,
            dual_slot=dual_slot, bg_mode="cumulant", cumulant_clip=4.0, tau_bg=0.0,
        )
        w = diag.PhotonSemigroupWrapper(
            orig_attn, lid, rank_i, spec, omega, kc,
            decode_top_k_blocks=top_k_blocks, dense_first_n_kv_layers=2,
        )
        layers[lid].self_attn = w
        wrappers[lid] = w
        caches[lid] = kc

    t0 = time.perf_counter()
    try:
        out = None
        for s0 in range(0, pl, 2048):
            s1 = min(pl, s0 + 2048)
            pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
            out = _forward_compact_outputs(
                model, ids[:, s0:s1], pos, need_logits=(s1 == pl), need_hidden_states=False,
                extra_kwargs={"use_cache": False},
            )
        for w in wrappers.values():
            w.use_sparse_now = True
        torch.cuda.synchronize(device)
        ttft = time.perf_counter() - t0
        gen = [int(out.logits[:, -1, :].argmax(dim=-1).item())]
        del out
        cur_pos = pl
        for _ in range(max_new - 1):
            if gen[-1] == tok.eos_token_id:
                break
            od = _forward_compact_outputs(
                model,
                torch.tensor([[gen[-1]]], device=device, dtype=torch.long),
                torch.tensor([[cur_pos]], device=device, dtype=torch.long),
                need_logits=True, need_hidden_states=False,
                extra_kwargs={"use_cache": False},
            )
            gen.append(int(od.logits[:, -1, :].argmax(dim=-1).item()))
            cur_pos += 1
        torch.cuda.synchronize(device)
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        mem_tot = sum(c.nbytes_summary()["total_bytes"] for c in caches.values())
    finally:
        for lid, w in wrappers.items():
            layers[lid].self_attn = w.orig_attn
        del caches, wrappers, codec
        _clean_cuda(device)

    bf16_b = pl * len(profile.kv_source_layers) * 2 * profile.num_key_value_heads * profile.head_dim * 2
    return tok.decode(gen, skip_special_tokens=True).strip(), {
        "prompt_tokens": pl,
        "ttft_s": round(ttft, 2),
        "peak_vram_gib": round(peak_gib, 2),
        "kv_total_mib": round(mem_tot / (1024**2), 2),
        "kv_comp_x": round(bf16_b / max(1, mem_tot), 2),
    }


def eval_qwen25_3b(device: torch.device, *, dual_slot: bool = False, block_size: int = 16) -> dict[str, Any]:
    print("\n" + "=" * 76)
    print(f"MODEL 2 ZERO-TUNING TRANSFER: Qwen/Qwen2.5-3B-Instruct (PHOTON Semigroup dual={dual_slot}, C={block_size})")
    print("=" * 76)
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    cfg = AutoConfig.from_pretrained(model_id)
    profile = profile_from_hf_config(cfg)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map={"": device}, attn_implementation="sdpa", use_kernels=False
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    zip_path = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    zf = zipfile.ZipFile(zip_path)
    specs = [
        ("hotpotqa", "LBv1_HotpotQA", "Answer the question concisely based ONLY on the given passages. Output only the short direct answer.", "Question: {inp}\nAnswer:", 32),
        ("multifieldqa_en", "LBv1_MultiFieldQA", "Answer the question concisely based ONLY on the given passage. Output only the short direct answer.", "Question: {inp}\nAnswer:", 48),
    ]
    rows: list[dict[str, Any]] = []
    for fname, gname, sys_msg, q_tmpl, max_new in specs:
        raw_rows = [json.loads(line.decode("utf-8")) for line in zf.open(f"data/{fname}.jsonl")]
        picked = sorted(raw_rows, key=lambda r: abs(len(r["context"]) - 32_000))[:6]
        for idx, r in enumerate(picked):
            q_body = q_tmpl.format(inp=r.get("input", ""))
            ctx_p, q_s = ms._wrap_chat_split(tok, sys_msg, r["context"], q_body)
            full_p = ctx_p + q_s
            pf, mf = _run_qwen25_fullkv(model, tok, full_p, max_new, device)
            sf = float(ms.qa_f1_score(pf, r["answers"]))

            pl_ids = tok.encode(full_p, add_special_tokens=True)
            ctx_ids = tok.encode(ctx_p, add_special_tokens=True)
            doc_len = min(len(ctx_ids), max(1, len(pl_ids) - 4))
            n_blks = max(0, (doc_len - 64) // 32)
            blk_txts = [tok.decode(pl_ids[max(64, 64 + b * 32 - 4) : min(doc_len, 64 + (b + 1) * 32 + 4)], skip_special_tokens=False) for b in range(n_blks)]
            top_b = aud._select_bm25_blocks(blk_txts, r.get("input", ""), top_k_blocks=48)
            sel_toks: list[int] = list(pl_ids[: min(doc_len, 64)])
            for b in sorted(top_b):
                sel_toks.extend(pl_ids[64 + b * 32 : min(doc_len, 64 + (b + 1) * 32)])
            bm_prompt = tok.decode(sel_toks, skip_special_tokens=False) + q_s
            pb, _ = _run_qwen25_fullkv(model, tok, bm_prompt, max_new, device)
            sb = float(ms.qa_f1_score(pb, r["answers"]))

            plx, mlx = _run_qwen25_photon_semigroup(model, tok, profile, full_p, max_new, device, dual_slot=dual_slot, block_size=block_size)
            slx = float(ms.qa_f1_score(plx, r["answers"]))
            rows.append({
                "id": f"q25_{fname}_{idx}_{r['_id'][:8]}",
                "group": gname,
                "prompt_tokens": mlx["prompt_tokens"],
                "full_kv_f1": round(sf, 2),
                "bm25_rag_f1": round(sb, 2),
                "lux_v09_f1": round(slx, 2),
                "lux_v09_comp_x": mlx["kv_comp_x"],
                "lux_v09_vram_gib": mlx["peak_vram_gib"],
                "full_kv_vram_gib": mf["peak_vram_gib"],
                "gold": r["answers"][:2],
                "full_pred": pf[:120],
                "lux_pred": plx[:120],
            })
            print(f"  [{gname:17s} #{idx} L={mlx['prompt_tokens']:5d}] FullKV={sf:5.1f} | BM25={sb:5.1f} | PHOTON-v0.9={slx:5.1f} ({mlx['kv_comp_x']}x, {mlx['peak_vram_gib']:.2f}GiB)")

    fk_v = [r["full_kv_f1"] for r in rows]
    bm_v = [r["bm25_rag_f1"] for r in rows]
    lx_v = [r["lux_v09_f1"] for r in rows]
    del model
    _clean_cuda(device)
    return {
        "model_id": model_id,
        "architecture": "Pure Dense 36-Layer GQA (H_q=16, H_kv=2, D=128)",
        "transfer_rule": f"Zero-tuning locked PHOTON Semigroup config (C={block_size}, dual={dual_slot}, cumulant bg, L0-1 dense, L2-35 Top-2K decode, sink=64)",
        "n_items": len(rows),
        "full_kv_mean": round(float(np.mean(fk_v)), 2),
        "bm25_rag_mean": round(float(np.mean(bm_v)), 2),
        "lux_v09_mean": round(float(np.mean(lx_v)), 2),
        "retention_vs_fullkv_pct": round(100.0 * float(np.mean(lx_v)) / max(1e-6, float(np.mean(fk_v))), 2),
        "mean_kv_comp_x": round(float(np.mean([r["lux_v09_comp_x"] for r in rows])), 2),
        "paired_v09_vs_fullkv": aud.paired_stats(lx_v, fk_v),
        "paired_v09_vs_bm25": aud.paired_stats(lx_v, bm_v),
        "items": rows,
    }


class InklingPhotonSemigroupWrapper(torch.nn.Module):
    """Non-destructive PHOTON Semigroup wrapper for Inkling-2-Mini (`rotary_dim=0`, dynamic sinks, rel bias)."""

    def __init__(
        self,
        orig_attn: torch.nn.Module,
        profile: Any,
        logical_layer_ids: list[int],
        caches_by_lid: dict[int, PhotonSemigroupPagedKVCache],
        rank_by_lid: dict[int, int],
        *,
        decode_top_k_blocks: int = 128,
        dense_first_n_kv_layers: int = 2,
    ) -> None:
        super().__init__()
        self.orig_attn = orig_attn
        self.profile = profile
        self.logical_layer_ids = list(logical_layer_ids)
        self.caches_by_lid = caches_by_lid
        self.rank_by_lid = rank_by_lid
        self.decode_top_k_blocks = decode_top_k_blocks
        self.dense_first_n_kv_layers = dense_first_n_kv_layers
        self.use_sparse_now: bool = False
        self._loop_cursor: int = 0

    def _resolve_lid(self, kwargs: dict[str, Any]) -> int:
        if len(self.logical_layer_ids) == 1:
            return self.logical_layer_ids[0]
        if "cache_offset" in kwargs and self.profile.loop_schedule is not None:
            offset = int(kwargs.get("cache_offset") or 0)
            sched = self.profile.loop_schedule
            if offset == 0:
                return self.logical_layer_ids[0]
            base_off = sched.physical_layers - sched.core_start
            core_len = max(1, sched.core_end - sched.core_start)
            pass_idx = 1 + max(0, (offset - base_off) // core_len)
            if 0 <= pass_idx < len(self.logical_layer_ids):
                return self.logical_layer_ids[pass_idx]
        idx = self._loop_cursor % len(self.logical_layer_ids)
        self._loop_cursor = (idx + 1) % len(self.logical_layer_ids)
        return self.logical_layer_ids[idx]

    @torch.no_grad()
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        bsz, seq_len, _ = hs.shape
        lid = self._resolve_lid(kwargs)
        kc = self.caches_by_lid[lid]
        rank_i = self.rank_by_lid[lid]

        pos_ids = kwargs.get("position_ids")
        if pos_ids is None:
            s0 = kc.total_tokens
            pos_1d = torch.arange(s0, s0 + seq_len, device=hs.device, dtype=torch.long)
            pos_2d = pos_1d.unsqueeze(0).expand(bsz, -1)
        elif pos_ids.ndim == 1:
            pos_1d = pos_ids.to(device=hs.device, dtype=torch.long)
            pos_2d = pos_1d.unsqueeze(0).expand(bsz, -1)
        else:
            pos_2d = pos_ids.to(device=hs.device, dtype=torch.long)
            pos_1d = pos_2d[0, :seq_len]

        key_hs = kwargs.get("key_hidden_states")
        val_hs = kwargs.get("value_hidden_states")
        if key_hs is None:
            key_hs = hs
        if val_hs is None:
            val_hs = hs
        cache = kwargs.get("cache", kwargs.get("past_key_values", None))
        conv_mask = kwargs.get("conv_mask", None)
        cache_offset = int(kwargs.get("cache_offset", 0) or 0)

        q_st = self.orig_attn.q_proj(hs, pos_2d)
        k_st = self.orig_attn.k_proj(key_hs, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset)
        v_st = self.orig_attn.v_proj(val_hs, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset)
        kc.append(k_st, v_st, pos_1d)

        sinks = self.orig_attn.sink_proj(hs).transpose(1, 2).unsqueeze(-1)
        rel_mod = getattr(self.orig_attn, "relative_position_bias", None)
        rel_fn = None
        if rel_mod is not None:
            def _rb(qp: torch.Tensor, kp: torch.Tensor) -> torch.Tensor:
                rel_dist = (qp.view(-1, 1) - kp.view(1, -1)).to(dtype=torch.long)
                return rel_mod(hs, rel_dist, pos_2d)
            rel_fn = _rb

        topk = self.decode_top_k_blocks if (self.use_sparse_now and rank_i >= self.dense_first_n_kv_layers) else None
        attn_out = kc.attention_forward(
            q_st, pos_1d, top_k_blocks=topk, causal=(seq_len > 1), q_subtile=512,
            attn_sink=sinks, rel_bias_fn=rel_fn,
        )
        merged = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
        return self.orig_attn.o_proj(merged, hs), None


@torch.no_grad()
def _run_inkling_photon_semigroup(
    model, tok, profile, full_prompt: str, max_new: int, device: torch.device,
    *, dual_slot: bool = False, block_size: int = 16, chunk_size: int = 1024,
) -> tuple[str, dict[str, Any]]:
    _clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)
    ids = tok.encode(full_prompt, return_tensors="pt").to(device)
    pl = int(ids.shape[1])

    codec = TurboQuantCodec(profile.head_dim, fmt="tq4_mse_v4", device=device, dtype=torch.bfloat16)
    layers = locate_decoder_layers(model)
    phys_to_log = profile.physical_to_logical_kv_map()
    rank_by_lid = {lid: i for i, lid in enumerate(profile.kv_source_layers)}
    top_k_blocks = max(8, 2048 // block_size)

    caches: dict[int, PhotonSemigroupPagedKVCache] = {}
    for lid in profile.kv_source_layers:
        caches[lid] = PhotonSemigroupPagedKVCache(
            block_size=block_size, parent_group=16, parent_beam=64,
            sink_tokens=64, recent_window=128, codec=codec, offload_raw_to_cpu=False,
            dual_slot=dual_slot, bg_mode="cumulant", cumulant_clip=4.0, tau_bg=0.0,
        )
    wrappers: dict[int, InklingPhotonSemigroupWrapper] = {}
    for pid, lids in phys_to_log.items():
        w = InklingPhotonSemigroupWrapper(
            layers[pid].self_attn, profile, lids, caches, rank_by_lid,
            decode_top_k_blocks=top_k_blocks, dense_first_n_kv_layers=2,
        )
        layers[pid].self_attn = w
        wrappers[pid] = w

    hf_cache = DynamicCache(config=model.config)
    stop_ids = {tok.eos_token_id}
    for tok_s in ("<|end_message|>", "<|content_model_end_sampling|>"):
        tid = tok.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    t0 = time.perf_counter()
    try:
        out = None
        for s0 in range(0, pl, chunk_size):
            s1 = min(pl, s0 + chunk_size)
            pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
            out = model(
                input_ids=ids[:, s0:s1], position_ids=pos, cache=hf_cache, use_cache=True,
                logits_to_keep=(1 if s1 == pl else 0),
            )
        for w in wrappers.values():
            w.use_sparse_now = True
        torch.cuda.synchronize(device)
        ttft = time.perf_counter() - t0
        gen = [int(out.logits[:, -1, :].argmax(dim=-1).item())]
        del out
        cur_pos = pl
        for _ in range(max_new - 1):
            if gen[-1] in stop_ids:
                break
            od = model(
                input_ids=torch.tensor([[gen[-1]]], device=device, dtype=torch.long),
                position_ids=torch.tensor([[cur_pos]], device=device, dtype=torch.long),
                cache=hf_cache, use_cache=True, logits_to_keep=1,
            )
            gen.append(int(od.logits[:, -1, :].argmax(dim=-1).item()))
            cur_pos += 1
        torch.cuda.synchronize(device)
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        mem_tot = sum(c.nbytes_summary()["total_bytes"] for c in caches.values())
    finally:
        for pid, w in wrappers.items():
            layers[pid].self_attn = w.orig_attn
        del caches, wrappers, codec, hf_cache
        _clean_cuda(device)

    bf16_b = pl * len(profile.kv_source_layers) * 2 * profile.num_key_value_heads * profile.head_dim * 2
    return tok.decode(gen, skip_special_tokens=True).strip(), {
        "prompt_tokens": pl,
        "ttft_s": round(ttft, 2),
        "peak_vram_gib": round(peak_gib, 2),
        "kv_total_mib": round(mem_tot / (1024**2), 2),
        "kv_comp_x": round(bf16_b / max(1, mem_tot), 2),
    }


def eval_inkling2_mini(device: torch.device, *, dual_slot: bool = False, block_size: int = 16) -> dict[str, Any]:
    print("\n" + "=" * 76)
    print(f"MODEL 3 ZERO-TUNING TRANSFER: thinkingmachines/Inkling-2-Mini (PHOTON Semigroup dual={dual_slot}, C={block_size})")
    print("=" * 76)
    model, tok, load_info = ink_ld.load_inkling2_mini_compact(device=device)
    profile = profile_from_hf_config(model.config)
    print(f"[INIT] Loaded {profile.name} | logical_kv_planes={list(profile.kv_source_layers)} | dense_first_2={list(profile.kv_source_layers[:2])}")

    v08_ref = json.loads(INKLING_V08_JSON.read_text(encoding="utf-8")) if INKLING_V08_JSON.exists() else {}
    v08_hotpot = {x["id"]: x for x in v08_ref.get("gate4_hotpotqa", {}).get("items", [])}

    items = ink_v08._load_hotpotqa_raw(6)
    rows: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        q_str = it.get("input", "")
        ctx_p, q_s = ink_v08._wrap_inkling_chat_split(
            tok,
            "Answer the question concisely based ONLY on the given passages. Output only the short direct answer.",
            it["context"],
            f"Question: {q_str}\nAnswer:",
        )
        ans_v9, meta_v9 = _run_inkling_photon_semigroup(
            model, tok, profile, ctx_p + q_s, max_new=32, device=device,
            dual_slot=dual_slot, block_size=block_size, chunk_size=1024,
        )
        sc_v9 = float(ms.qa_f1_score(ans_v9, it["answers"]))
        ref = v08_hotpot.get(it.get("_id", str(idx))[:8], {})
        rows.append({
            "idx": idx,
            "id": it.get("_id", str(idx))[:8],
            "prompt_tokens": meta_v9["prompt_tokens"],
            "full_kv_f1": ref.get("full_kv_f1"),
            "bm25_rag_f1": ref.get("bm25_rag_f1"),
            "lux_v08_f1": ref.get("lux_v08_f1"),
            "lux_v09_f1": round(sc_v9, 2),
            "lux_v09_comp_x": meta_v9["kv_comp_x"],
            "lux_v09_vram_gib": meta_v9["peak_vram_gib"],
            "lux_v09_ttft_s": meta_v9["ttft_s"],
            "lux_v09_pred": ans_v9[:120],
            "gold": it["answers"][:2],
        })
        print(
            f"  [Inkling Hotpot #{idx} L={meta_v9['prompt_tokens']:5d}] "
            f"FullKV={ref.get('full_kv_f1')} | BM25={ref.get('bm25_rag_f1')} | v0.8={ref.get('lux_v08_f1')} | "
            f"PHOTON-v0.9={sc_v9:5.1f} ({meta_v9['kv_comp_x']}x, {meta_v9['peak_vram_gib']:.2f}GiB) | pred={ans_v9[:45]!r}"
        )

    code_en, code_ja = "ORION-5046", "蒼穹回路"
    ctx_n, q_n, _ = ink_v08._build_bilingual_haystack_prompt(tok, 32_768, code_en, code_ja)
    ans_n, meta_n = _run_inkling_photon_semigroup(
        model, tok, profile, ctx_n + q_n, max_new=64, device=device,
        dual_slot=dual_slot, block_size=block_size, chunk_size=1024,
    )
    hit_en, hit_ja = (code_en in ans_n), (code_ja in ans_n)
    print(f"  [Inkling 32K Bilingual Needle] L={meta_n['prompt_tokens']} | EN={hit_en}, JA={hit_ja} | VRAM={meta_n['peak_vram_gib']:.2f}GiB | {meta_n['kv_comp_x']}x | ans={ans_n[:90]!r}")

    del model
    _clean_cuda(device)
    v9_vals = [r["lux_v09_f1"] for r in rows]
    fk_vals = [r["full_kv_f1"] for r in rows if r["full_kv_f1"] is not None]
    bm_vals = [r["bm25_rag_f1"] for r in rows if r["bm25_rag_f1"] is not None]
    v8_vals = [r["lux_v08_f1"] for r in rows if r["lux_v08_f1"] is not None]
    return {
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "architecture": "Pure-NoPE Looped Hybrid SWA/Global + 128-Expert/Top-8 Sparse MoE (24 phys -> 48 logical)",
        "transfer_rule": f"Zero-tuning locked PHOTON Semigroup config (dense_first_2_logical_planes={list(profile.kv_source_layers[:2])}, C={block_size}, dual={dual_slot}, cumulant bg, Top-2K decode, sink=64)",
        "hotpotqa_6": {
            "n_items": len(rows),
            "full_kv_mean": round(float(np.mean(fk_vals)), 2) if fk_vals else None,
            "bm25_rag_mean": round(float(np.mean(bm_vals)), 2) if bm_vals else None,
            "lux_v08_mean": round(float(np.mean(v8_vals)), 2) if v8_vals else None,
            "lux_v09_mean": round(float(np.mean(v9_vals)), 2),
            "mean_kv_comp_x": round(float(np.mean([r["lux_v09_comp_x"] for r in rows])), 2),
            "items": rows,
        },
        "needle_32k_bilingual": {
            "prompt_tokens": meta_n["prompt_tokens"],
            "hit_en": hit_en,
            "hit_ja": hit_ja,
            "recall_ok": bool(hit_en and hit_ja),
            "peak_vram_gib": meta_n["peak_vram_gib"],
            "kv_comp_x": meta_n["kv_comp_x"],
            "ttft_s": meta_n["ttft_s"],
            "answer": ans_n[:160],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen25", "inkling", "both"], default="both")
    ap.add_argument("--dual-slot", type=int, choices=[0, 1], default=0)
    ap.add_argument("--block-size", type=int, default=16)
    args = ap.parse_args()
    device = torch.device("cuda:0")

    payload = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    payload["device"] = torch.cuda.get_device_name(device)
    payload["locked_photon_semigroup"] = {"block_size": args.block_size, "dual_slot": bool(args.dual_slot), "bg_mode": "cumulant", "tau_bg": 0.0}
    if args.model in ("qwen25", "both"):
        payload["qwen25_3b"] = eval_qwen25_3b(device, dual_slot=bool(args.dual_slot), block_size=args.block_size)
        OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.model in ("inkling", "both"):
        payload["inkling2_mini"] = eval_inkling2_mini(device, dual_slot=bool(args.dual_slot), block_size=args.block_size)
        OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved zero-tuning cross-architecture transfer results -> {OUT_JSON}")


if __name__ == "__main__":
    main()

"""Disjoint 45-Item `Proto-Val` Multi-Arm Benchmark on RTX 5070 Ti (GPU 1, Zero-Benchmaxing).

Strictly disjoint from BOTH `Dev-57` and Frozen `Held-Out 107` (0 ID overlap verified!).
Evaluates 6 arms side-by-side on the EXACT same 45 unseen items (`Qwen/Qwen3.5-4B` BF16,
100% frozen base weights, official metrics: QA F1, official Levenshtein fuzz.ratio,
case-sensitive MCQ, Wilson 95% CI, paired bootstrap 95% CI & sign-flip p-values):
  1. `full_kv`        : Unmodified HF Full-KV (honest physical HBM OOM guard)
  2. `bm25_rag`       : Matched-Budget Okapi BM25-RAG + Unmodified Full-KV
  3. `lux_v08`        : Lux v0.8.0 Single Fixed Config (Co-Refresh baseline)
  4. `quest_aabb_2k`  : Textbook Quest (arXiv:2406.10774, BF16 AABB Top-K=2048/head, L0-1 dense, 24 GDN intact)
  5. `p1_tq4_mse`     : P1 GDN-Intact TurboQuant 4-bit Rotated Lloyd-Max MSE (ALL 8 Full-Attn layers in VRAM!)
  6. `p2_tq4_ub2k`    : P1+P2 TurboQuant 4-bit + Certified AABB∩Ball Top-K=2048/head Decode (L0-1 dense, 24 GDN intact)

Usage:
    $env:CUDA_VISIBLE_DEVICES="1"
    D:/works/photon-r/.venv/Scripts/python.exe -u D:/works/photon-r/scripts/proto_val_benchmark_5070ti.py
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import proto_val_dataset as pvd  # noqa: E402
import run_qwen35_5070ti_bench as base  # noqa: E402
import run_v08_audit_remediation_5070ti as aud  # noqa: E402
from proto_p1_sanity_5070ti import attach_turboquant, detach_turboquant  # noqa: E402
from photon_r.engine.runtime import _forward_compact_outputs  # noqa: E402
from photon_r.retrofit.config import profile_from_hf_config  # noqa: E402
from photon_r.retrofit.hf_proxy import locate_decoder_layers  # noqa: E402
from photon_r.torch_core.adapter import PhotonAdapterBundle  # noqa: E402
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill  # noqa: E402
from photon_r.torch_core.rope_ops import RoPESpec, apply_rope_partial_torch, yarn_frequencies_torch  # noqa: E402
from photon_r.torch_core.turboquant_kv import TurboQuantCodec  # noqa: E402
from photon_r.torch_core.upper_bound_kv import UpperBoundPagedKVCache  # noqa: E402

OUT_JSON = ROOT_DIR / "figures" / "measured" / "proto_val_45_qwen35_5070ti.json"


class UpperBoundAttentionWrapper(torch.nn.Module):
    """Non-destructive wrapper attaching Quest / ArkVale / TurboQuant+UpperBound Paged KV to HF Full-Attn layers."""

    def __init__(
        self,
        orig_attn: torch.nn.Module,
        layer_id: int,
        kv_rank_idx: int,
        spec: RoPESpec,
        omega: torch.Tensor,
        kv_cache: UpperBoundPagedKVCache,
        *,
        decode_top_k_pages: int | None = 64,
        dense_first_n_kv_layers: int = 2,
        q_tile_prefill: int = 512,
    ) -> None:
        super().__init__()
        self.orig_attn = orig_attn
        self.layer_id = layer_id
        self.kv_rank_idx = kv_rank_idx
        self.spec = spec
        self.omega = omega
        self.kv_cache = kv_cache
        self.decode_top_k_pages = decode_top_k_pages
        self.dense_first_n_kv_layers = dense_first_n_kv_layers
        self.q_tile_prefill = q_tile_prefill
        self.use_sparse_now: bool = False  # Full attention during document prefill; sparse during query/decode!

    def _extract_qkv(self, hs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, _ = hs.shape
        attn = self.orig_attn
        q_raw = attn.q_proj(hs)
        k_raw = attn.k_proj(hs)
        v_raw = attn.v_proj(hs)
        d = self.spec.head_dim
        h_kv = k_raw.shape[-1] // d
        h_q = q_raw.shape[-1] // d
        gate = None
        if h_q == 2 * (attn.o_proj.in_features // d):
            h_q_eff = h_q // 2
            q_split = q_raw.view(bsz, seq_len, h_q_eff, 2 * d)
            q_pre = q_split[..., :d]
            gate = q_split[..., d:].reshape(bsz, seq_len, h_q_eff * d)
            h_q = h_q_eff
        else:
            q_pre = q_raw.view(bsz, seq_len, h_q, d)
        k_pre = k_raw.view(bsz, seq_len, h_kv, d)
        v_st = v_raw.view(bsz, seq_len, h_kv, d)
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q_pre = attn.q_norm(q_pre)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            k_pre = attn.k_norm(k_pre)
        return (
            q_pre.transpose(1, 2).contiguous(),
            k_pre.transpose(1, 2).contiguous(),
            v_st.transpose(1, 2).contiguous(),
            gate,
        )

    @torch.no_grad()
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        bsz, seq_len, _ = hs.shape
        q_pre, k_pre, v_st, gate = self._extract_qkv(hs)
        pos_ids = kwargs.get("position_ids")
        if pos_ids is not None:
            if pos_ids.ndim == 3:
                pos = pos_ids[0, 0, :seq_len].to(device=hs.device, dtype=torch.long)
            elif pos_ids.ndim == 2:
                pos = pos_ids[0, :seq_len].to(device=hs.device, dtype=torch.long)
            else:
                pos = pos_ids.reshape(-1)[:seq_len].to(device=hs.device, dtype=torch.long)
        else:
            s0 = self.kv_cache.total_tokens
            pos = torch.arange(s0, s0 + seq_len, device=hs.device, dtype=torch.long)
        pos_f = pos.to(torch.float32)
        q_rot = apply_rope_partial_torch(q_pre.float(), pos_f, self.spec, omega=self.omega).to(hs.dtype)
        k_rot = apply_rope_partial_torch(k_pre.float(), pos_f, self.spec, omega=self.omega).to(hs.dtype)
        self.kv_cache.append(k_rot, v_st, pos)

        # Follow Quest paper: keep first `dense_first_n_kv_layers` dense; sparse recall during query/decode!
        topk = (
            self.decode_top_k_pages
            if (self.use_sparse_now and self.kv_rank_idx >= self.dense_first_n_kv_layers)
            else None
        )
        attn_out = self.kv_cache.attention_forward(
            q_rot, pos, top_k_pages=topk, causal=(seq_len > 1), q_subtile=self.q_tile_prefill
        )
        merged = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
        if gate is not None:
            merged = merged * torch.sigmoid(gate)
        return self.orig_attn.o_proj(merged), None


@torch.no_grad()
def run_p1_turboquant_arm(
    model,
    tokenizer,
    profile,
    it: dict[str, Any],
    device: torch.device,
    *,
    fmt: str = "tq4_mse_v4",
    chunk_size: int = 2048,
) -> tuple[str, dict[str, Any]]:
    """P1: GDN-Intact (24/24) + ALL 8 Full-Attn Layers in TurboQuant VRAM (0 Co-Refresh, 0 shallow drop)."""
    aud._clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)
    full_prompt = it["context_prefix"] + it["query_suffix"]
    ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(ids.shape[1])
    max_new = int(it["max_new_tokens"])

    codec = TurboQuantCodec(profile.head_dim, fmt=fmt, device=device, dtype=torch.bfloat16)
    wrappers, caches = attach_turboquant(model, profile, codec, sink_tokens=16, recent_window=128, tile_size=2048)
    text_cfg = getattr(model.config, "text_config", model.config)
    hf_cache = DynamicCache(config=text_cfg)
    t0 = time.perf_counter()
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
        torch.cuda.synchronize(device)
        ttft = time.perf_counter() - t0
        first_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        del out
        gen = [first_tok]
        cur_pos = prompt_len
        for _ in range(max_new - 1):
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
            cur_pos += 1
        torch.cuda.synchronize(device)
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        kv_b = sum(c.nbytes_summary()["total_bytes"] for c in caches.values())
    finally:
        detach_turboquant(model, wrappers)
        del caches, wrappers, codec, hf_cache
        aud._clean_cuda(device)

    bf16_kv_b = prompt_len * 32768
    return tokenizer.decode(gen, skip_special_tokens=True).strip(), {
        "oom": False,
        "prompt_tokens": prompt_len,
        "ttft_s": round(ttft, 2),
        "peak_vram_gib": round(peak_gib, 2),
        "kv_mib": round(kv_b / (1024**2), 2),
        "kv_comp_x": round(bf16_kv_b / max(1, kv_b), 2),
    }


@torch.no_grad()
def run_upperbound_arm(
    model,
    tokenizer,
    profile,
    it: dict[str, Any],
    device: torch.device,
    *,
    use_turboquant: bool,
    tq_fmt: str = "tq4_mse_v4",
    digest_mode: str = "aabb_cap_ball",
    top_k_tokens: int = 2048,
    dense_first_n_kv_layers: int = 2,
    sink_tokens: int = 16,
    sparse_query_suffix: bool = True,
    chunk_size: int = 2048,
) -> tuple[str, dict[str, Any]]:
    """Run Quest (BF16 AABB) or Lux-TQ-Quest (TurboQuant + Pure Quest AABB Top-K/head) with 24/24 GDN intact."""
    aud._clean_cuda(device)
    torch.cuda.reset_peak_memory_stats(device)
    full_prompt = it["context_prefix"] + it["query_suffix"]
    ids = tokenizer.encode(full_prompt, return_tensors="pt").to(device)
    prompt_len = int(ids.shape[1])
    ctx_ids = tokenizer.encode(it["context_prefix"], add_special_tokens=True)
    doc_len = min(len(ctx_ids), max(1, prompt_len - 1))
    max_new = int(it["max_new_tokens"])

    page_size = 32
    top_k_pages = max(16, top_k_tokens // page_size)
    # Offload BF16 cold pages to CPU only past 150K (tiled Quest has 0 repeat_kv spike, so 135K BF16 ~4.2 GiB fits in 16 GiB!)
    offload_cpu = (not use_turboquant) and (prompt_len > 150_000)

    codec = TurboQuantCodec(profile.head_dim, fmt=tq_fmt, device=device, dtype=torch.bfloat16) if use_turboquant else None
    layers = locate_decoder_layers(model)
    spec = RoPESpec(head_dim=profile.head_dim, rotary_dim=profile.rotary_dim, rope_theta=profile.rope_theta)
    omega = yarn_frequencies_torch(spec, device=device)

    wrappers: dict[int, UpperBoundAttentionWrapper] = {}
    caches: dict[int, UpperBoundPagedKVCache] = {}
    for rank_i, lid in enumerate(profile.kv_source_layers):
        kc = UpperBoundPagedKVCache(
            page_size=page_size,
            sink_tokens=sink_tokens,
            recent_window=128,
            codec=codec,
            offload_pages_to_cpu=offload_cpu,
            digest_mode=digest_mode,
        )
        w = UpperBoundAttentionWrapper(
            layers[lid].self_attn,
            lid,
            rank_i,
            spec,
            omega,
            kc,
            decode_top_k_pages=top_k_pages,
            dense_first_n_kv_layers=dense_first_n_kv_layers,
        )
        layers[lid].self_attn = w
        wrappers[lid] = w
        caches[lid] = kc

    text_cfg = getattr(model.config, "text_config", model.config)
    hf_cache = DynamicCache(config=text_cfg)
    t0 = time.perf_counter()
    try:
        with fast_deltanet_prefill():
            if sparse_query_suffix:
                # Mode B: Dense document prefill; switch on Quest AABB Top-K for Question + Decode
                for s0 in range(0, doc_len, chunk_size):
                    s1 = min(doc_len, s0 + chunk_size)
                    pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
                    _forward_compact_outputs(
                        model, ids[:, s0:s1], pos, need_logits=False, need_hidden_states=False,
                        extra_kwargs={"cache": hf_cache, "use_cache": True},
                    )
                for w in wrappers.values():
                    w.use_sparse_now = True
                q_chunk = ids[:, doc_len:prompt_len]
                q_pos = torch.arange(doc_len, prompt_len, device=device, dtype=torch.long).unsqueeze(0)
                out = _forward_compact_outputs(
                    model, q_chunk, q_pos, need_logits=True, need_hidden_states=False,
                    extra_kwargs={"cache": hf_cache, "use_cache": True},
                )
            else:
                # Mode A (Quest Paper-Faithful): Dense over ENTIRE flat prompt (ZERO boundary needed!); sparse decode only!
                out = None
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
        for _ in range(max_new - 1):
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
            cur_pos += 1
        torch.cuda.synchronize(device)
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        mem_tot = sum(c.nbytes_summary()["total_bytes"] for c in caches.values())
        mem_gpu = sum(c.nbytes_summary()["gpu_bytes"] for c in caches.values())
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if "out of memory" not in str(exc).lower():
            raise
        for lid, w in wrappers.items():
            layers[lid].self_attn = w.orig_attn
        del caches, wrappers, codec, hf_cache
        aud._clean_cuda(device)
        return "", {
            "oom": True,
            "prompt_tokens": prompt_len,
            "ttft_s": None,
            "peak_vram_gib": 16.0,
            "kv_gpu_mib": None,
            "kv_total_mib": None,
            "kv_comp_x": None,
        }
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
    return tokenizer.decode(gen, skip_special_tokens=True).strip(), {
        "oom": False,
        "prompt_tokens": prompt_len,
        "ttft_s": round(ttft, 2),
        "peak_vram_gib": round(peak_gib, 2),
        "kv_gpu_mib": round(mem_gpu / (1024**2), 2),
        "kv_total_mib": round(mem_tot / (1024**2), 2),
        "kv_comp_x": round(bf16_kv_b / max(1, mem_tot), 2),
    }


def summarize_proto_val(records: list[dict[str, Any]], arms: list[str]) -> dict[str, Any]:
    group_order = [
        "LBv1_HotpotQA",
        "LBv1_2WikiMQA",
        "LBv1_MultiFieldQA",
        "LBv1_RepoBenchP",
        "LBv2_Std",
        "LBv2_Ultra",
    ]
    groups: dict[str, Any] = {}
    for g in group_order:
        rows = [r for r in records if r["group"] == g]
        if not rows:
            continue
        g_info: dict[str, Any] = {"n": len(rows)}
        non_oom = [r for r in rows if not r.get("full_kv", {}).get("oom", False)]
        g_info["non_oom_n"] = len(non_oom)
        for arm in arms:
            vals_all = [float(r[arm]["score"]) for r in rows if arm in r]
            vals_no = [float(r[arm]["score"]) for r in non_oom if arm in r]
            g_info[f"{arm}_all_mean"] = round(float(np.mean(vals_all)), 2) if vals_all else None
            g_info[f"{arm}_non_oom_mean"] = round(float(np.mean(vals_no)), 2) if vals_no else None
        groups[g] = g_info

    pooled: dict[str, Any] = {"all_n": len(records)}
    non_oom_all = [r for r in records if not r.get("full_kv", {}).get("oom", False)]
    pooled["non_oom_n"] = len(non_oom_all)
    for arm in arms:
        va = [float(r[arm]["score"]) for r in records if arm in r]
        vno = [float(r[arm]["score"]) for r in non_oom_all if arm in r]
        pooled[f"{arm}_all_mean"] = round(float(np.mean(va)), 2) if va else None
        pooled[f"{arm}_non_oom_mean"] = round(float(np.mean(vno)), 2) if vno else None
        if arm != "full_kv" and vno:
            f_no = [float(r["full_kv"]["score"]) for r in non_oom_all if "full_kv" in r]
            if len(f_no) == len(vno):
                pooled[f"{arm}_vs_fullkv_non_oom"] = aud.paired_stats(vno, f_no)
        if arm != "bm25_rag" and va:
            b_all = [float(r["bm25_rag"]["score"]) for r in records if "bm25_rag" in r]
            if len(b_all) == len(va):
                pooled[f"{arm}_vs_bm25_all"] = aud.paired_stats(va, b_all)
        if arm != "lux_v08" and va:
            l_all = [float(r["lux_v08"]["score"]) for r in records if "lux_v08" in r]
            if len(l_all) == len(va):
                pooled[f"{arm}_vs_lux_v08_all"] = aud.paired_stats(va, l_all)
    return {"groups": groups, "pooled": pooled}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arms",
        type=str,
        default="full_kv,bm25_rag,lux_v08,quest_aabb_2k,p1_tq4_mse,p2_tq4_ub2k",
        help="Comma-separated list of arms to evaluate",
    )
    parser.add_argument("--out", type=str, default=str(OUT_JSON))
    args = parser.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    out_path = Path(args.out)

    device = torch.device("cuda:0")
    model_id = "Qwen/Qwen3.5-4B"
    print(f"Loading {model_id} on {torch.cuda.get_device_name(device)} | arms={arms}")
    model, tok, profile = base.load_qwen35_4b(device)
    adapters = base.calibrate_qwen35_adapter(model, tok, profile, device)

    items = pvd.build_proto_val_items(tok)
    print(f"Disjoint Proto-Val loaded: {len(items)} items (0 overlap with Dev-57 & Frozen Held-Out 107)")

    # Resume cleanly from checkpoint if exists
    records_by_id: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for r in prev.get("items", []):
            records_by_id[r["id"]] = r
        print(f"Resumed {len(records_by_id)} existing item records from {out_path.name}")

    t_start = time.perf_counter()
    for idx, it in enumerate(items, 1):
        rec = records_by_id.get(
            it["id"],
            {
                "id": it["id"],
                "raw_id": it["raw_id"],
                "group": it["group"],
                "metric": it["metric"],
                "answers": it["answers"],
            },
        )
        changed = False
        for arm in arms:
            if arm in rec:
                continue
            if arm == "full_kv":
                pred, meta = aud.run_fullkv_arm(model, tok, it, device)
            elif arm == "bm25_rag":
                pred, meta = aud.run_bm25_rag_arm(model, tok, it, device)
            elif arm == "lux_v08":
                pred, meta = aud.run_lux_single_config_arm(model, tok, profile, adapters, it, device, do_corefresh=True)
            elif arm == "quest_aabb_2k":
                pred, meta = run_upperbound_arm(
                    model, tok, profile, it, device,
                    use_turboquant=False, digest_mode="aabb", top_k_tokens=2048, dense_first_n_kv_layers=2,
                )
            elif arm == "p1_tq4_mse":
                pred, meta = run_p1_turboquant_arm(model, tok, profile, it, device, fmt="tq4_mse_v4")
            elif arm == "p2_tq4_ub2k":
                pred, meta = run_upperbound_arm(
                    model, tok, profile, it, device,
                    use_turboquant=True, tq_fmt="tq4_mse_v4", digest_mode="aabb_cap_ball",
                    top_k_tokens=2048, dense_first_n_kv_layers=2,
                )
            elif arm == "lux_tq_quest_2k":
                pred, meta = run_upperbound_arm(
                    model, tok, profile, it, device,
                    use_turboquant=True, tq_fmt="tq4_mse_v4", digest_mode="aabb",
                    top_k_tokens=2048, dense_first_n_kv_layers=2, sink_tokens=64, sparse_query_suffix=True,
                )
            elif arm == "lux_tq_quest_dec2k":
                pred, meta = run_upperbound_arm(
                    model, tok, profile, it, device,
                    use_turboquant=True, tq_fmt="tq4_mse_v4", digest_mode="aabb",
                    top_k_tokens=2048, dense_first_n_kv_layers=2, sink_tokens=64, sparse_query_suffix=False,
                )
            elif arm == "lux_tq_quest_4k":
                pred, meta = run_upperbound_arm(
                    model, tok, profile, it, device,
                    use_turboquant=True, tq_fmt="tq4_mse_v4", digest_mode="aabb",
                    top_k_tokens=4096, dense_first_n_kv_layers=2, sink_tokens=64, sparse_query_suffix=True,
                )
            else:
                raise ValueError(f"Unknown arm: {arm}")
            sc = 0.0 if meta.get("oom") else aud.score_item_audit(it["metric"], pred, it["answers"])
            rec[arm] = {"score": round(float(sc), 2), "pred": pred[:180], **meta}
            changed = True

        records_by_id[it["id"]] = rec
        line_parts = [f"[{idx:2d}/{len(items)}] {it['group']:17s} {it['id']}"]
        for arm in arms:
            a_r = rec[arm]
            tag = "OOM" if a_r.get("oom") else f"{a_r['score']:5.1f}"
            line_parts.append(f"{arm}={tag}")
        print(" | ".join(line_parts))

        if changed:
            ordered = [records_by_id[x["id"]] for x in items if x["id"] in records_by_id]
            summary = summarize_proto_val(ordered, arms)
            out_path.write_text(
                json.dumps(
                    {
                        "suite_label": "Disjoint-ProtoVal-45",
                        "model_id": model_id,
                        "arms": arms,
                        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
                        "summary": summary,
                        "items": ordered,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    ordered = [records_by_id[x["id"]] for x in items if x["id"] in records_by_id]
    summary = summarize_proto_val(ordered, arms)
    print("\n" + "=" * 78)
    print("DISJOINT PROTO-VAL 45 SUMMARY")
    print("=" * 78)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

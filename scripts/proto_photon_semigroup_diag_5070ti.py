"""Stage-1 Diagnostic Harness for PHOTON Hierarchical Multi-Token Merging (`C -> 1..2` Slots) on GPU 1.

Diagnostic protocol on 3 disjoint `Proto-Val` items (HotpotQA, 2WikiMQA, RepoBench-P):
  1. **Exact Prefill-Time Merging Kill-Gate**:
     Measures 24-layer GDN state cosine similarity + query logit Top-64 KL when merging during prefill
     (`W=1024, C=8/16`, dual-slot Cumulant) vs exact prefill!
  2. **Pure Multi-Token Merging Negative Control** (0 Raw Expansion, `drop_raw_backing=True`):
     Tests `C=4->2` (L0-1) / `C=8->2` (L2-7) and `C=16->2` with Cumulant vs Jensen `+log n`!
  3. **2-Stage Hierarchical Semigroup Routing Overlap** (Parent 256-tok -> Leaf 16-tok vs Flat Quest Top-2K):
     Verifies overlap >= 0.98 across beams (B=32, 48, 64)!
  4. **Decode Merged-Background KL Comparison** (vs Exact Full-KV decode logits across 16 steps):
     - Var A (`bg_mode="none"`): v0.9 Top-2K local expansion, background dropped
     - Var B (`bg_mode="jensen"`): PHOTON `C=16->1` merged background with `+log n` (Jensen lower bound)
     - Var C (`bg_mode="cumulant"`): PHOTON `C=16->1` merged background with exact 2nd-order Cumulant / Bessel-I0
     - Var D (`bg_mode="cumulant"`, `dual_slot=True`): PHOTON `C=16->2` Dual-Slot (1 Peak + 1 Cumulant) merged background!
     Also tests `tau_bg in (0.0, -1.0, -2.0)` to check whether `KL(C/D) <= KL(A)`!
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR / "scripts"))

import proto_val_dataset as pvd  # noqa: E402
import run_qwen35_5070ti_bench as base  # noqa: E402
import run_v08_audit_remediation_5070ti as aud  # noqa: E402

from photon_r.engine.runtime import _forward_compact_outputs  # noqa: E402
from photon_r.retrofit.hf_proxy import locate_decoder_layers  # noqa: E402
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill  # noqa: E402
from photon_r.torch_core.photon_semigroup_kv import PhotonSemigroupPagedKVCache  # noqa: E402
from photon_r.torch_core.rope_ops import RoPESpec, apply_rope_partial_torch, yarn_frequencies_torch  # noqa: E402
from photon_r.torch_core.turboquant_kv import TurboQuantCodec  # noqa: E402

OUT_JSON = ROOT_DIR / "figures" / "measured" / "proto_photon_semigroup_diag_5070ti.json"


def _top64_kl(ref_logits: torch.Tensor, test_logits: torch.Tensor) -> float:
    r = ref_logits.float().reshape(-1)
    t = test_logits.float().reshape(-1)
    top_idx = torch.topk(r, k=64).indices
    pr = torch.softmax(r[top_idx], dim=-1).clamp(min=1e-12)
    pt = torch.softmax(t[top_idx], dim=-1).clamp(min=1e-12)
    return float((pr * (torch.log(pr) - torch.log(pt))).sum().item())


class PhotonSemigroupWrapper(torch.nn.Module):
    def __init__(
        self,
        orig_attn: torch.nn.Module,
        layer_id: int,
        kv_rank_idx: int,
        spec: RoPESpec,
        omega: torch.Tensor,
        kv_cache: PhotonSemigroupPagedKVCache,
        *,
        decode_top_k_blocks: int | None = 128,
        dense_first_n_kv_layers: int = 2,
        merge_during_prefill: bool = False,
    ) -> None:
        super().__init__()
        self.orig_attn = orig_attn
        self.layer_id = layer_id
        self.kv_rank_idx = kv_rank_idx
        self.spec = spec
        self.omega = omega
        self.kv_cache = kv_cache
        self.decode_top_k_blocks = decode_top_k_blocks
        self.dense_first_n_kv_layers = dense_first_n_kv_layers
        self.merge_during_prefill = merge_during_prefill
        self.use_sparse_now: bool = False
        self.last_q_rot: torch.Tensor | None = None

    def _extract_qkv(self, hs: torch.Tensor):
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
        else:
            q_pre = q_raw.view(bsz, seq_len, h_q, d)
        k_pre = k_raw.view(bsz, seq_len, h_kv, d)
        v_st = v_raw.view(bsz, seq_len, h_kv, d)
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            q_pre = attn.q_norm(q_pre)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            k_pre = attn.k_norm(k_pre)
        return q_pre.transpose(1, 2).contiguous(), k_pre.transpose(1, 2).contiguous(), v_st.transpose(1, 2).contiguous(), gate

    @torch.no_grad()
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        bsz, seq_len, _ = hs.shape
        q_pre, k_pre, v_st, gate = self._extract_qkv(hs)
        pos_ids = kwargs.get("position_ids")
        if pos_ids is not None:
            pos = (pos_ids[0, 0, :seq_len] if pos_ids.ndim == 3 else pos_ids[0, :seq_len]).to(device=hs.device, dtype=torch.long)
        else:
            s0 = self.kv_cache.total_tokens
            pos = torch.arange(s0, s0 + seq_len, device=hs.device, dtype=torch.long)
        pos_f = pos.to(torch.float32)
        q_rot = apply_rope_partial_torch(q_pre.float(), pos_f, self.spec, omega=self.omega).to(hs.dtype)
        k_rot = apply_rope_partial_torch(k_pre.float(), pos_f, self.spec, omega=self.omega).to(hs.dtype)
        self.kv_cache.append(k_rot, v_st, pos)
        if seq_len == 1:
            self.last_q_rot = q_rot.detach()

        if self.merge_during_prefill and (not self.use_sparse_now):
            topk = 0  # Pure merged blocks during prefill (prefill-merge kill-gate)
        elif self.use_sparse_now and self.kv_rank_idx >= self.dense_first_n_kv_layers:
            topk = self.decode_top_k_blocks
        else:
            topk = None

        attn_out = self.kv_cache.attention_forward(q_rot, pos, top_k_blocks=topk, causal=(seq_len > 1), q_subtile=512)
        merged = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
        if gate is not None:
            merged = merged * torch.sigmoid(gate)
        return self.orig_attn.o_proj(merged), None


@torch.no_grad()
def run_fullkv_ref(model, ids: torch.Tensor, device: torch.device, n_dec: int = 16) -> dict[str, Any]:
    aud._clean_cuda(device)
    pl = int(ids.shape[1])
    tc = getattr(model.config, "text_config", model.config)
    hf = DynamicCache(config=tc)
    out = None
    with fast_deltanet_prefill():
        for s0 in range(0, pl, 2048):
            s1 = min(pl, s0 + 2048)
            pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
            out = _forward_compact_outputs(model, ids[:, s0:s1], pos, need_logits=(s1 == pl), need_hidden_states=False, extra_kwargs={"cache": hf, "use_cache": True})
    prefill_logits = out.logits[:, -1, :].detach().cpu()
    # Snapshot 24 GDN recurrent states at end of prefill for prefill-merge drift test.
    gdn_states = {}
    for i in range(int(getattr(tc, "num_hidden_layers", 32))):
        try:
            s = hf.get_recurrent_state(i) if hasattr(hf, "get_recurrent_state") else None
        except ValueError:
            s = None
        if s is not None:
            gdn_states[i] = s.detach().float().cpu()
    ref_toks = [int(prefill_logits.argmax(-1).item())]
    dec_logits = [prefill_logits]
    cur_pos = pl
    for _ in range(n_dec - 1):
        od = _forward_compact_outputs(
            model, torch.tensor([[ref_toks[-1]]], device=device, dtype=torch.long),
            torch.tensor([[cur_pos]], device=device, dtype=torch.long),
            need_logits=True, need_hidden_states=False, extra_kwargs={"cache": hf, "use_cache": True},
        )
        lg = od.logits[:, -1, :].detach().cpu()
        dec_logits.append(lg)
        ref_toks.append(int(lg.argmax(-1).item()))
        cur_pos += 1
    del hf, out
    aud._clean_cuda(device)
    return {"prefill_logits": prefill_logits, "gdn_states": gdn_states, "ref_toks": ref_toks, "dec_logits": dec_logits}


@torch.no_grad()
def eval_variant_on_doc(
    model,
    profile,
    ids: torch.Tensor,
    ref: dict[str, Any],
    device: torch.device,
    *,
    block_size: int = 16,
    parent_group: int = 16,
    recent_window: int = 128,
    dual_slot: bool = False,
    bg_mode: str = "cumulant",
    cumulant_clip: float = 4.0,
    tau_bg: float = 0.0,
    decode_top_k_tokens: int = 2048,
    dense_first_n: int = 2,
    use_tq: bool = True,
    merge_during_prefill: bool = False,
    drop_raw_backing: bool = False,
    parent_beam: int = 48,
    check_routing_overlap: bool = False,
    pyramid_block_sizes: tuple[int, int] | None = None,
) -> dict[str, Any]:
    aud._clean_cuda(device)
    pl = int(ids.shape[1])
    codec = TurboQuantCodec(profile.head_dim, fmt="tq4_mse_v4", device=device, dtype=torch.bfloat16) if (use_tq and not drop_raw_backing) else None
    layers = locate_decoder_layers(model)
    spec = RoPESpec(head_dim=profile.head_dim, rotary_dim=profile.rotary_dim, rope_theta=profile.rope_theta)
    omega = yarn_frequencies_torch(spec, device=device)

    wrappers: dict[int, PhotonSemigroupWrapper] = {}
    caches: dict[int, PhotonSemigroupPagedKVCache] = {}
    for rank_i, lid in enumerate(profile.kv_source_layers):
        bs = (pyramid_block_sizes[0] if rank_i < dense_first_n else pyramid_block_sizes[1]) if pyramid_block_sizes else block_size
        topk_b = 0 if (drop_raw_backing or decode_top_k_tokens == 0) else max(8, decode_top_k_tokens // bs)
        kc = PhotonSemigroupPagedKVCache(
            block_size=bs,
            parent_group=parent_group,
            sink_tokens=64,
            recent_window=recent_window,
            codec=codec,
            offload_raw_to_cpu=False,
            dual_slot=dual_slot,
            bg_mode=bg_mode,
            cumulant_clip=cumulant_clip,
            tau_bg=tau_bg,
            parent_beam=parent_beam,
            use_hierarchical_routing=True,
            drop_raw_backing=drop_raw_backing,
        )
        w = PhotonSemigroupWrapper(
            layers[lid].self_attn, lid, rank_i, spec, omega, kc,
            decode_top_k_blocks=topk_b, dense_first_n_kv_layers=dense_first_n,
            merge_during_prefill=merge_during_prefill,
        )
        layers[lid].self_attn = w
        wrappers[lid] = w
        caches[lid] = kc

    tc = getattr(model.config, "text_config", model.config)
    hf = DynamicCache(config=tc)
    try:
        out = None
        with fast_deltanet_prefill():
            for s0 in range(0, pl, 2048):
                s1 = min(pl, s0 + 2048)
                pos = torch.arange(s0, s1, device=device, dtype=torch.long).unsqueeze(0)
                out = _forward_compact_outputs(model, ids[:, s0:s1], pos, need_logits=(s1 == pl), need_hidden_states=False, extra_kwargs={"cache": hf, "use_cache": True})
        pf_lg = out.logits[:, -1, :].detach().cpu()
        pf_kl = _top64_kl(ref["prefill_logits"], pf_lg)

        # Measure 24-layer GDN state cosine similarity vs exact Full-KV
        gdn_cos_list = []
        for i, ref_s in ref["gdn_states"].items():
            try:
                cur_s = hf.get_recurrent_state(i) if hasattr(hf, "get_recurrent_state") else None
            except ValueError:
                cur_s = None
            if cur_s is not None:
                c = float(F.cosine_similarity(ref_s.reshape(-1), cur_s.detach().float().cpu().reshape(-1), dim=0).item())
                gdn_cos_list.append(c)
        gdn_cos_min = min(gdn_cos_list) if gdn_cos_list else 1.0
        gdn_cos_mean = float(np.mean(gdn_cos_list)) if gdn_cos_list else 1.0

        for w in wrappers.values():
            w.use_sparse_now = True

        # Teacher-forced decode KL across the exact 16 reference tokens + free-running exact-match check
        dec_kls = [pf_kl]
        tf_matches = int(int(pf_lg.argmax(-1).item()) == ref["ref_toks"][0])
        routing_overlaps: dict[int, list[float]] = {32: [], 48: [], 64: []}
        cur_pos = pl
        for step_i in range(len(ref["ref_toks"]) - 1):
            tok_in = ref["ref_toks"][step_i]
            od = _forward_compact_outputs(
                model, torch.tensor([[tok_in]], device=device, dtype=torch.long),
                torch.tensor([[cur_pos]], device=device, dtype=torch.long),
                need_logits=True, need_hidden_states=False, extra_kwargs={"cache": hf, "use_cache": True},
            )
            lg = od.logits[:, -1, :].detach().cpu()
            dec_kls.append(_top64_kl(ref["dec_logits"][step_i + 1], lg))
            if int(lg.argmax(-1).item()) == ref["ref_toks"][step_i + 1]:
                tf_matches += 1
            if check_routing_overlap and step_i < 4:
                for lid, w in wrappers.items():
                    if w.kv_rank_idx >= dense_first_n and w.last_q_rot is not None:
                        kc = caches[lid]
                        k_b = max(8, decode_top_k_tokens // kc.block_size)
                        flat_ids = kc.select_topk_blocks_hierarchical(w.last_q_rot, top_k_blocks=k_b, force_flat=True)
                        for b_val in (32, 48, 64):
                            kc.parent_beam = b_val
                            hier_ids = kc.select_topk_blocks_hierarchical(w.last_q_rot, top_k_blocks=k_b, force_flat=False)
                            # Overlap fraction per head
                            ov_l = []
                            for h_i in range(flat_ids.shape[1]):
                                s_f = set(flat_ids[0, h_i].tolist())
                                s_h = set(hier_ids[0, h_i].tolist())
                                ov_l.append(len(s_f & s_h) / max(1, len(s_f)))
                            routing_overlaps[b_val].append(float(np.mean(ov_l)))
            cur_pos += 1
        mem_tot = sum(c.nbytes_summary()["total_bytes"] for c in caches.values())
        mem_sum = sum(c.nbytes_summary()["summary_bytes"] for c in caches.values())
    finally:
        for lid, w in wrappers.items():
            layers[lid].self_attn = w.orig_attn
        del caches, wrappers, codec, hf
        aud._clean_cuda(device)

    out_d: dict[str, Any] = {
        "prefill_kl": round(pf_kl, 5),
        "decode_kl_mean": round(float(np.mean(dec_kls[1:])), 5),
        "all16_kl_mean": round(float(np.mean(dec_kls)), 5),
        "tf_match_16": tf_matches,
        "gdn_cos_mean": round(gdn_cos_mean, 5),
        "gdn_cos_min": round(gdn_cos_min, 5),
        "kv_total_mib": round(mem_tot / (1024**2), 2),
        "summary_mib": round(mem_sum / (1024**2), 2),
    }
    if check_routing_overlap:
        out_d["routing_overlap_by_beam"] = {str(k): round(float(np.mean(v)), 4) for k, v in routing_overlaps.items() if v}
    return out_d


def main() -> None:
    device = torch.device("cuda:0")
    model, tok, profile = base.load_qwen35_4b(device)
    items = pvd.build_proto_val_items(tok)
    # Pick 3 diverse unseen Proto-Val docs (1 HotpotQA, 1 2WikiMQA, 1 RepoBench-P)
    picked = [
        next(x for x in items if x["group"] == "LBv1_HotpotQA"),
        next(x for x in items if x["group"] == "LBv1_2WikiMQA"),
        next(x for x in items if x["group"] == "LBv1_RepoBenchP"),
    ]
    print(f"Stage-1 Diagnostic on 3 Disjoint Proto-Val Docs: {[x['id'] for x in picked]}")

    variants = [
        # 1. Baseline Var A: v0.9 (Top-2K local expansion, bg=none, C=16) + routing overlap check!
        ("A_v09_nobg_c16", dict(block_size=16, bg_mode="none", dual_slot=False, check_routing_overlap=True)),
        # 2. Var B: PHOTON C=16->1 merged background with +log n (Jensen lower bound)
        ("B_jensen_c16_tau0", dict(block_size=16, bg_mode="jensen", dual_slot=False, tau_bg=0.0)),
        ("B_jensen_c16_tau_m1", dict(block_size=16, bg_mode="jensen", dual_slot=False, tau_bg=-1.0)),
        # 3. Var C: PHOTON C=16->1 Cumulant-corrected merged background!
        ("C_cumulant_c16_tau0", dict(block_size=16, bg_mode="cumulant", dual_slot=False, cumulant_clip=4.0, tau_bg=0.0)),
        ("C_cumulant_c16_tau_m1", dict(block_size=16, bg_mode="cumulant", dual_slot=False, cumulant_clip=4.0, tau_bg=-1.0)),
        ("C_cumulant_c16_tau_m2", dict(block_size=16, bg_mode="cumulant", dual_slot=False, cumulant_clip=4.0, tau_bg=-2.0)),
        # 4. Var D: PHOTON Dual-Slot C=16->2 (1 Peak + 1 Cumulant background)!
        ("D_dualslot_cum_c16_tau0", dict(block_size=16, bg_mode="cumulant", dual_slot=True, cumulant_clip=4.0, tau_bg=0.0)),
        ("D_dualslot_cum_c16_tau_m1", dict(block_size=16, bg_mode="cumulant", dual_slot=True, cumulant_clip=4.0, tau_bg=-1.0)),
        ("D_dualslot_cum_c32_tau_m1", dict(block_size=32, bg_mode="cumulant", dual_slot=True, cumulant_clip=4.0, tau_bg=-1.0)),
        # 5. Negative Control (Pure Merging ONLY, 0 Raw Expansion, exact prefill -> pure C->2 decode!)
        ("NEG_pure_merge_dec_c4_8_dual", dict(pyramid_block_sizes=(4, 8), bg_mode="cumulant", dual_slot=True, decode_top_k_tokens=0, dense_first_n=0, drop_raw_backing=True, merge_during_prefill=True, recent_window=512)),
        ("NEG_pure_merge_dec_c8_16_dual", dict(pyramid_block_sizes=(8, 16), bg_mode="cumulant", dual_slot=True, decode_top_k_tokens=0, dense_first_n=0, drop_raw_backing=True, merge_during_prefill=True, recent_window=1024)),
        # 6. Opus §2.3 Prefill-Time Merging Kill-Gate (W=1024, C=8/16 dual-slot merged during prefill + Top-2K local decode!)
        ("PREFILL_merge_w1024_c8_dual", dict(block_size=8, recent_window=1024, bg_mode="cumulant", dual_slot=True, merge_during_prefill=True, tau_bg=-1.0)),
        ("PREFILL_merge_w2048_c16_dual", dict(block_size=16, recent_window=2048, bg_mode="cumulant", dual_slot=True, merge_during_prefill=True, tau_bg=-1.0)),
    ]

    all_res: dict[str, Any] = {"docs": [], "summary": {}}
    by_var: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in variants}

    for it in picked:
        full_p = it["context_prefix"] + it["query_suffix"]
        ids = tok.encode(full_p, return_tensors="pt").to(device)
        print(f"\n=== Doc: {it['id']} ({it['group']}, L={ids.shape[1]}) ===")
        ref = run_fullkv_ref(model, ids, device, n_dec=16)
        doc_rec: dict[str, Any] = {"id": it["id"], "group": it["group"], "prompt_tokens": int(ids.shape[1]), "variants": {}}
        for name, kw in variants:
            r = eval_variant_on_doc(model, profile, ids, ref, device, **kw)
            doc_rec["variants"][name] = r
            by_var[name].append(r)
            ov = f" | ov={r['routing_overlap_by_beam']}" if "routing_overlap_by_beam" in r else ""
            print(
                f"  {name:30s} | pfKL={r['prefill_kl']:.4f} | decKL={r['decode_kl_mean']:.4f} | "
                f"TF={r['tf_match_16']:2d}/16 | gdnCos={r['gdn_cos_min']:.4f} | KV={r['kv_total_mib']:5.1f}MiB{ov}"
            )
        all_res["docs"].append(doc_rec)

    print("\n=== AGGREGATE 3-DOC SUMMARY ===")
    for name, rows in by_var.items():
        agg = {
            "prefill_kl_mean": round(float(np.mean([r["prefill_kl"] for r in rows])), 5),
            "decode_kl_mean": round(float(np.mean([r["decode_kl_mean"] for r in rows])), 5),
            "tf_match_mean_16": round(float(np.mean([r["tf_match_16"] for r in rows])), 2),
            "gdn_cos_min": round(float(min(r["gdn_cos_min"] for r in rows)), 5),
            "kv_total_mib_mean": round(float(np.mean([r["kv_total_mib"] for r in rows])), 2),
        }
        all_res["summary"][name] = agg
        print(f"  {name:30s} | pfKL={agg['prefill_kl_mean']:.5f} | decKL={agg['decode_kl_mean']:.5f} | TF={agg['tf_match_mean_16']:5.2f}/16 | gdnMin={agg['gdn_cos_min']:.5f}")

    OUT_JSON.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved Stage-1 PHOTON Semigroup diagnostic -> {OUT_JSON}")


if __name__ == "__main__":
    main()

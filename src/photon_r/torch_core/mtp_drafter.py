"""Native Qwen3.5 Multi-Token Prediction (MTP) 1-Layer Speculative Drafter + Hybrid PLD Fallback.

Loads the official frozen `mtp.*` weights already bundled inside `Qwen/Qwen3.5-*` checkpoints
(`~241 MB` BF16 for Qwen3.5-4B, ZERO extra model downloads, 100% frozen base weights) and runs
fast CUDAGraph-compatible single-layer GQA-Folded autoregressive drafting for non-verbatim prose.

Exact Qwen3-Next / Qwen3.5 MTP forward formulation:
  1. `e = pre_fc_norm_embedding(embed_tokens(tok))`  (zero-centered Qwen3_5RMSNorm: `(1 + w)`)
  2. `h = pre_fc_norm_hidden(prev_hidden)`
  3. `x = fc(cat([e, h], dim=-1))`
  4. `x = mtp_layer_0(x, pos)`  (Gated Q + QK-Norm + Partial-RoPE + GQA-Folded Attention + SwiGLU MLP)
  5. `out_h = mtp_norm(x)`
  6. `logits = lm_head(out_h)` -> `next_draft_tok = argmax(logits)`

Paired with Lux's `PromptLookupDrafter` (instant hit on verbatim/code spans -> K=8) and Lux's
`O(1)` DeltaNet Ring-Buffer + `(K+1)` Verify CUDAGraph for greedy verification against Lux K=1
(BF16 M=1 vs M=K+1 rounding may diverge on some prompts).
"""

from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path
from typing import Any

from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

from photon_r.torch_core.rope_ops import RoPESpec, apply_rope_partial_torch, yarn_frequencies_torch


def _qwen35_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact Qwen3.5 zero-centered RMSNorm: `rmsnorm(x) * (1.0 + weight)` in FP32."""
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    return (y * (1.0 + weight.float())).to(x.dtype)


def find_hf_snapshot_dir(model_id_or_path: str) -> Path | None:
    """Resolve local HF snapshot directory containing `model.safetensors.index.json` or `model.safetensors`."""
    p = Path(model_id_or_path)
    if p.is_dir() and ((p / "model.safetensors.index.json").exists() or (p / "model.safetensors").exists()):
        return p
    slug = "models--" + model_id_or_path.replace("/", "--")
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        hub_cache = Path(HF_HUB_CACHE)
    except Exception:
        hub_cache = Path(os.path.expanduser("~/.cache/huggingface/hub"))
    root = hub_cache / slug / "snapshots"
    snaps = sorted(glob.glob(str(root / "*")))
    for s in reversed(snaps):
        sp = Path(s)
        if (sp / "model.safetensors.index.json").exists() or (sp / "model.safetensors").exists():
            return sp
    return None


def load_mtp_state_dict(snapshot_dir: Path, *, device: torch.device | str, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
    """Load all `mtp.*` tensors directly from local safetensors without touching base model weights."""
    idx_path = snapshot_dir / "model.safetensors.index.json"
    out: dict[str, torch.Tensor] = {}
    if idx_path.exists():
        wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        by_file: dict[str, list[str]] = {}
        for k, fn in wm.items():
            if k.startswith("mtp."):
                by_file.setdefault(fn, []).append(k)
        for fn, keys in by_file.items():
            with safe_open(str(snapshot_dir / fn), framework="pt", device="cpu") as f:
                for k in keys:
                    out[k] = f.get_tensor(k).to(device=device, dtype=dtype).contiguous()
    else:
        st_path = snapshot_dir / "model.safetensors"
        if st_path.exists():
            with safe_open(str(st_path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith("mtp."):
                        out[k] = f.get_tensor(k).to(device=device, dtype=dtype).contiguous()
    if not out:
        raise FileNotFoundError(f"No 'mtp.*' weights found in {snapshot_dir}")
    return out


class Qwen35NativeMTPDrafter(nn.Module):
    """Frozen 1-layer Qwen3.5 Native MTP Drafter with static zero-copy GQA-Folded KV ring buffer."""

    def __init__(
        self,
        mtp_weights: dict[str, torch.Tensor],
        *,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        spec: RoPESpec,
        num_q_heads: int,
        num_kv_heads: int,
        rms_norm_eps: float = 1e-6,
        kv_cap: int = 1024,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.dtype = dtype
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.spec = spec
        self.omega = yarn_frequencies_torch(spec, device=self.device)
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.group = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(spec.head_dim)
        self.inv_sqrt_d = 1.0 / math.sqrt(float(self.head_dim))
        self.rms_norm_eps = float(rms_norm_eps)
        self.kv_cap = int(kv_cap)

        # Register frozen MTP tensors directly (zero copy!)
        self.w_pre_emb = mtp_weights["mtp.pre_fc_norm_embedding.weight"]
        self.w_pre_hid = mtp_weights["mtp.pre_fc_norm_hidden.weight"]
        self.w_fc = mtp_weights["mtp.fc.weight"]  # (H, 2H)
        self.w_in_ln = mtp_weights["mtp.layers.0.input_layernorm.weight"]
        self.w_post_ln = mtp_weights["mtp.layers.0.post_attention_layernorm.weight"]
        self.w_q = mtp_weights["mtp.layers.0.self_attn.q_proj.weight"]
        self.w_k = mtp_weights["mtp.layers.0.self_attn.k_proj.weight"]
        self.w_v = mtp_weights["mtp.layers.0.self_attn.v_proj.weight"]
        self.w_o = mtp_weights["mtp.layers.0.self_attn.o_proj.weight"]
        self.w_q_norm = mtp_weights["mtp.layers.0.self_attn.q_norm.weight"]
        self.w_k_norm = mtp_weights["mtp.layers.0.self_attn.k_norm.weight"]
        self.w_gate = mtp_weights["mtp.layers.0.mlp.gate_proj.weight"]
        self.w_up = mtp_weights["mtp.layers.0.mlp.up_proj.weight"]
        self.w_down = mtp_weights["mtp.layers.0.mlp.down_proj.weight"]
        self.w_norm = mtp_weights["mtp.norm.weight"]

        # Static compact KV buffer for the 1 MTP layer (CUDAGraph-compatible!)
        self.k_buf = torch.zeros((1, self.num_kv_heads, self.kv_cap, self.head_dim), device=self.device, dtype=dtype)
        self.v_buf = torch.zeros((1, self.num_kv_heads, self.kv_cap, self.head_dim), device=self.device, dtype=dtype)
        self.valid_bias = torch.full((1, self.num_kv_heads, 1, self.kv_cap), -1e4, device=self.device, dtype=dtype)
        self.col_ids = torch.arange(self.kv_cap, device=self.device, dtype=torch.long)
        self.kv_len: int = 0

        # Static CUDAGraph buffers for 1-step autoregressive MTP draft
        self._cg: torch.cuda.CUDAGraph | None = None
        self._cg_tok = torch.zeros((1, 1), device=self.device, dtype=torch.long)
        self._cg_hid = torch.zeros((1, 1, self.w_fc.shape[0]), device=self.device, dtype=dtype)
        self._cg_pos = torch.zeros((1,), device=self.device, dtype=torch.long)
        self._cg_slot = torch.zeros((1,), device=self.device, dtype=torch.long)
        self._cg_out_hid: torch.Tensor | None = None
        self._cg_out_tok: torch.Tensor | None = None

    @property
    def parameter_nbytes(self) -> int:
        tensors = (
            self.w_pre_emb, self.w_pre_hid, self.w_fc, self.w_in_ln, self.w_post_ln,
            self.w_q, self.w_k, self.w_v, self.w_o, self.w_q_norm, self.w_k_norm,
            self.w_gate, self.w_up, self.w_down, self.w_norm,
        )
        return sum(int(t.numel() * t.element_size()) for t in tensors)

    @torch.no_grad()
    def reset_cache(self) -> None:
        self.k_buf.zero_()
        self.v_buf.zero_()
        self.valid_bias.fill_(-1e4)
        self.kv_len = 0

    @torch.no_grad()
    def _layer0_forward_step(
        self,
        tok_ids: torch.Tensor,      # (1, L)
        prev_hidden: torch.Tensor,  # (1, L, H)
        pos_ids: torch.Tensor,      # (L,)
        slot_ids: torch.Tensor,     # (L,)
        *,
        is_causal_multi: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute 1-layer MTP forward; returns `(out_hidden_post_norm, raw_hidden_pre_norm)`."""
        bsz, seq_len, _ = prev_hidden.shape
        emb = self.embed_tokens(tok_ids)
        e_n = _qwen35_rmsnorm(emb, self.w_pre_emb, self.rms_norm_eps)
        h_n = _qwen35_rmsnorm(prev_hidden, self.w_pre_hid, self.rms_norm_eps)
        x = F.linear(torch.cat([e_n, h_n], dim=-1), self.w_fc)

        # Self-attention (Gated Q + QK-Norm + Partial-RoPE + GQA-Folded bmm)
        res = x
        xn = _qwen35_rmsnorm(x, self.w_in_ln, self.rms_norm_eps)
        q_raw = F.linear(xn, self.w_q)
        k_raw = F.linear(xn, self.w_k)
        v_raw = F.linear(xn, self.w_v)
        q_split = q_raw.view(bsz, seq_len, self.num_q_heads, 2 * self.head_dim)
        q_pre = _qwen35_rmsnorm(q_split[..., : self.head_dim], self.w_q_norm, self.rms_norm_eps)
        gate = q_split[..., self.head_dim :].reshape(bsz, seq_len, self.num_q_heads * self.head_dim)
        k_pre = _qwen35_rmsnorm(k_raw.view(bsz, seq_len, self.num_kv_heads, self.head_dim), self.w_k_norm, self.rms_norm_eps)
        v_st = v_raw.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        pos_f = pos_ids.to(torch.float32)
        q_rot = apply_rope_partial_torch(q_pre.transpose(1, 2).float(), pos_f, self.spec, omega=self.omega).to(self.dtype)
        k_rot = apply_rope_partial_torch(k_pre.transpose(1, 2).float(), pos_f, self.spec, omega=self.omega).to(self.dtype)

        # Write into static ring buffer modulo kv_cap
        slots = slot_ids % self.kv_cap
        self.k_buf.index_copy_(2, slots, k_rot)
        self.v_buf.index_copy_(2, slots, v_st)
        self.valid_bias.index_fill_(3, slots, 0.0)

        # GQA-Folded attention (ZERO repeat_interleave!)
        q_f = q_rot.reshape(bsz, self.num_kv_heads, self.group * seq_len, self.head_dim)
        scores = torch.matmul(q_f, self.k_buf.transpose(-1, -2)) * self.inv_sqrt_d  # (1, H_kv, G*L, kv_cap)
        if is_causal_multi and seq_len > 1:
            # Mask future positions within the same write batch + invalid slots
            b_exp = self.valid_bias.expand(bsz, self.num_kv_heads, seq_len, self.kv_cap)
            fut = self.col_ids.view(1, 1, 1, self.kv_cap) > slots.view(1, 1, seq_len, 1)
            b_exp = b_exp.masked_fill(fut, -1e4)
            b_f = b_exp.unsqueeze(2).expand(bsz, self.num_kv_heads, self.group, seq_len, self.kv_cap).reshape(
                bsz, self.num_kv_heads, self.group * seq_len, self.kv_cap
            )
            scores = scores + b_f
        else:
            scores = scores + self.valid_bias

        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(self.dtype)
        attn_out = torch.matmul(probs, self.v_buf).view(bsz, self.num_q_heads, seq_len, self.head_dim)
        merged = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1) * torch.sigmoid(gate)
        x = res + F.linear(merged, self.w_o)

        # SwiGLU MLP
        res2 = x
        xn2 = _qwen35_rmsnorm(x, self.w_post_ln, self.rms_norm_eps)
        mlp_out = F.linear(F.silu(F.linear(xn2, self.w_gate)) * F.linear(xn2, self.w_up), self.w_down)
        x = res2 + mlp_out
        out_norm = _qwen35_rmsnorm(x, self.w_norm, self.rms_norm_eps)
        return out_norm, x

    @torch.no_grad()
    def warmup_and_capture_step_graph(self) -> None:
        """Capture a zero-overhead CUDAGraph for single-step MTP drafting (~2 ms/step!)."""
        if self.device.type != "cuda":
            return
        # Save clean cache state around capture
        k_sav = self.k_buf.clone()
        v_sav = self.v_buf.clone()
        b_sav = self.valid_bias.clone()

        def _op() -> tuple[torch.Tensor, torch.Tensor]:
            out_h, _ = self._layer0_forward_step(
                self._cg_tok, self._cg_hid, self._cg_pos, self._cg_slot, is_causal_multi=False
            )
            logits = self.lm_head(out_h)  # (1, 1, V)
            nxt = torch.argmax(logits[:, -1, :], dim=-1)  # (1,)
            return out_h, nxt

        self._cg_slot.fill_(0)
        self._cg_pos.fill_(0)
        for _ in range(2):
            _ = _op()
        torch.cuda.synchronize(self.device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._cg_out_hid, self._cg_out_tok = _op()
        torch.cuda.synchronize(self.device)
        self._cg = g

        # Restore exact clean state
        self.k_buf.copy_(k_sav)
        self.v_buf.copy_(v_sav)
        self.valid_bias.copy_(b_sav)

    @torch.no_grad()
    def ingest_accepted(
        self,
        tok_ids: torch.Tensor,      # (1, L) newly accepted token IDs (e.g. target outputs)
        prev_hidden: torch.Tensor,  # (1, L, H) corresponding target hidden states
        start_pos: int,
    ) -> torch.Tensor:
        """Advance MTP KV cache cleanly with verified target tokens & hidden states; returns last MTP hidden."""
        seq_len = int(tok_ids.shape[1])
        if seq_len == 0:
            return prev_hidden
        if self.kv_len + seq_len > self.kv_cap:
            raise ValueError(
                f"MTP kv_cap ({self.kv_cap}) exceeded in ingest_accepted: kv_len={self.kv_len} + seq_len={seq_len}"
            )
        pos_ids = torch.arange(start_pos, start_pos + seq_len, device=self.device, dtype=torch.long)
        slot_ids = torch.arange(self.kv_len, self.kv_len + seq_len, device=self.device, dtype=torch.long)
        out_h, _ = self._layer0_forward_step(tok_ids, prev_hidden, pos_ids, slot_ids, is_causal_multi=(seq_len > 1))
        self.kv_len += seq_len
        return out_h

    @torch.no_grad()
    def propose_k_tokens(
        self,
        last_verified_tok: int,
        last_verified_hidden: torch.Tensor,  # (1, 1, H)
        cur_pos: int,
        *,
        k: int = 3,
        commit_step0: bool = False,
    ) -> list[int]:
        """Autoregressively propose `k` draft tokens without corrupting committed MTP KV slots.

        When `commit_step0=True`, step 0's verified `(last_verified_tok, last_verified_hidden)`
        entry stays committed in the MTP KV buffer (`kv_len += 1`) so callers don't have to
        recompute step 0 during `ingest_accepted`!
        """
        committed_len = self.kv_len
        if committed_len + int(k) > self.kv_cap:
            raise ValueError(
                f"MTP kv_cap ({self.kv_cap}) exceeded in propose_k_tokens: kv_len={committed_len} + k={int(k)}"
            )
        drafts: list[int] = []
        tok_in = int(last_verified_tok)
        hid_in = last_verified_hidden

        for step in range(int(k)):
            slot_val = committed_len + step
            if self._cg is not None:
                self._cg_tok.fill_(tok_in)
                self._cg_hid.copy_(hid_in)
                self._cg_pos.fill_(cur_pos + step)
                self._cg_slot.fill_(slot_val)
                self._cg.replay()
                assert self._cg_out_tok is not None and self._cg_out_hid is not None
                nxt = int(self._cg_out_tok.item())
                hid_in = self._cg_out_hid
            else:
                t_in = torch.tensor([[tok_in]], device=self.device, dtype=torch.long)
                p_in = torch.tensor([cur_pos + step], device=self.device, dtype=torch.long)
                s_in = torch.tensor([slot_val], device=self.device, dtype=torch.long)
                out_h, _ = self._layer0_forward_step(t_in, hid_in, p_in, s_in, is_causal_multi=False)
                nxt = int(torch.argmax(self.lm_head(out_h)[:, -1, :], dim=-1).item())
                hid_in = out_h
            drafts.append(nxt)
            tok_in = nxt

        # Mask out only temporary speculative slots (step 1..k-1 when commit_step0=True, else 0..k-1)
        start_mask = 1 if commit_step0 else 0
        if commit_step0:
            self.kv_len = committed_len + 1
        if int(k) > start_mask:
            spec_slots = (
                torch.arange(committed_len + start_mask, committed_len + int(k), device=self.device, dtype=torch.long)
            ) % self.kv_cap
            self.valid_bias.index_fill_(3, spec_slots, -1e4)
        return drafts

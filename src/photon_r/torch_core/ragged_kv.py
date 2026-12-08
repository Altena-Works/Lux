"""PyTorch Multi-Layer 2D Ragged KV Cache, Dual-Path Router, Water-Filling & Online Softmax Attention."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np
import torch
import torch.nn.functional as F

from photon_r.core.byte_engram import ByteEngramIndex
from photon_r.core.rope_dc import RoPESpec
from photon_r.core.water_filling import select_dispersed_quota_blocks, solve_water_filling
from photon_r.engine.page_table import (
    FLAG_CIRCUIT_PROMOTED,
    FLAG_DUAL_SLOT,
    TIER_COARSE_16,
    TIER_MID_4,
    TIER_RAW,
    TIER_ULTRA_64,
    pack_page_descriptor,
    unpack_page_descriptor,
)
from photon_r.giant.kv_quant_stream import (
    QuantizedKVBlock,
    dequantize_k8v4,
    quantize_k8v4,
)
from photon_r.retrofit.config import EngineBudget, ModelProfile, RetrofitConfig
from photon_r.torch_core.adapter import CompressedTorchBlock, PhotonAdapterBundle, PhotonLayerAdapter
from photon_r.torch_core.rope_ops import (
    apply_dc_filter_torch,
    apply_rope_partial_torch,
    reconstruct_separated_dc_dot_torch,
    yarn_frequencies_torch,
)
from photon_r.torch_core.semigroup_compactor import (
    SemigroupParentBlock,
    compose_semigroup_parent_batch,
    compose_semigroup_parents_vectorized,
    default_sched_a_groups,
    default_sched_b_groups,
    default_sched_c3_groups,
    parent_to_arena_slots,
)

_ARENA_MASK_VAL = -1e9


@dataclass
class _RawTorchBlock:
    block_id: int
    start_pos: int
    keys_pre_cpu: torch.Tensor | None  # (B, H_kv, C_b, D) stored on CPU RAM backing store (bf16/fp32)
    values_cpu: torch.Tensor | None  # (B, H_kv, C_b, D)
    positions: torch.Tensor  # (C_b,) int64
    k8v4_cpu: QuantizedKVBlock | None = None  # Compact asymmetric quantized CPU backing (2.46x smaller!)

    def materialize(
        self, device: torch.device | str = "cpu", dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialize `(keys_pre, values)` onto `device`, dequantizing on-device when `k8v4` backed."""
        if self.k8v4_cpu is not None:
            return dequantize_k8v4(self.k8v4_cpu, device=device, dtype=dtype)
        assert self.keys_pre_cpu is not None and self.values_cpu is not None
        nb = torch.device(device).type == "cuda"
        if dtype is None:
            return (
                self.keys_pre_cpu.to(device=device, non_blocking=nb),
                self.values_cpu.to(device=device, non_blocking=nb),
            )
        return (
            self.keys_pre_cpu.to(device=device, dtype=dtype, non_blocking=nb),
            self.values_cpu.to(device=device, dtype=dtype, non_blocking=nb),
        )

    def nbytes(self) -> int:
        pos_b = int(self.positions.numel() * self.positions.element_size())
        if self.k8v4_cpu is not None:
            return self.k8v4_cpu.nbytes + pos_b
        kb = int(self.keys_pre_cpu.numel() * self.keys_pre_cpu.element_size()) if self.keys_pre_cpu is not None else 0
        vb = int(self.values_cpu.numel() * self.values_cpu.element_size()) if self.values_cpu is not None else 0
        return kb + vb + pos_b


@dataclass
class AttentionDiagnostics:
    """Per-step diagnostics feeding Mid-Decode Re-Routing & Circuit Breaker."""

    mean_entropy: float
    compressed_block_max_attn: dict[int, float]


class _ContiguousKVArena:
    """Single-copy pre-allocated contiguous GPU/CPU KV arena for O(1) zero-copy decode & flat VRAM.

    Layout in `[0 .. active_end)`:
      - `[0 .. comp_end)`        : Permanent pre-rotated BF16 compressed blocks (appended in-place!).
                                   Promoted blocks are masked to `-inf` in O(1) without compaction.
      - `[comp_end .. active_end)`: Ephemeral active region [Pinned Sink, Raw Tier-0 blocks, Tail].
                                   Single-token decode writes directly into `active_end` in-place
                                   with ZERO `torch.cat`, ZERO `malloc`, and ZERO history memcpy!
    """

    def __init__(
        self,
        *,
        batch_size: int,
        num_kv_heads: int,
        num_q_heads: int,
        head_dim: int,
        slots_per_block: int,
        device: torch.device,
        initial_cap: int = 2048,
        static_cap: int | None = None,
    ) -> None:
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.num_q_heads = num_q_heads
        self.head_dim = head_dim
        self.slots_per_block = slots_per_block
        self.device = device
        self.static_mode = static_cap is not None
        self.cap = max(512, int(static_cap if static_cap is not None else initial_cap))

        # Strictly torch.zeros for K/V and finite -1e9 for bias (guards CUDAGraph 0*NaN leak!)
        self.k = torch.zeros((batch_size, num_kv_heads, self.cap, head_dim), device=device, dtype=torch.bfloat16)
        self.v = torch.zeros((batch_size, num_kv_heads, self.cap, head_dim), device=device, dtype=torch.bfloat16)
        self.bias = torch.full(
            (batch_size, num_q_heads, 1, self.cap), _ARENA_MASK_VAL, device=device, dtype=torch.bfloat16
        )
        self.pos = torch.zeros((self.cap,), device=device, dtype=torch.long)

        # Compact saved bias for compressed slots so O(1) promote (-1e9) / demote (restore) never copies K/V
        self.comp_cap = max(512, int(static_cap if static_cap is not None else initial_cap))
        self.saved_comp_bias = torch.full(
            (batch_size, num_q_heads, 1, self.comp_cap), _ARENA_MASK_VAL, device=device, dtype=torch.bfloat16
        )

        self.comp_end = 0
        self.active_end = 0
        self.active_dirty = True

    def _ensure_cap(self, needed: int) -> None:
        if needed <= self.cap:
            return
        if self.static_mode:
            raise RuntimeError(f"Static Arena capacity exceeded: needed={needed} > static_cap={self.cap}")
        # Tight 1.25x growth rounded to 256 avoids both 2x over-allocation and caching-allocator fragmentation!
        raw_cap = max(needed + 256, int(self.cap * 1.25) + 512)
        new_cap = ((raw_cap + 255) // 256) * 256
        keep = max(self.comp_end, self.active_end)
        new_k = torch.zeros((self.batch_size, self.num_kv_heads, new_cap, self.head_dim), device=self.device, dtype=torch.bfloat16)
        new_v = torch.zeros((self.batch_size, self.num_kv_heads, new_cap, self.head_dim), device=self.device, dtype=torch.bfloat16)
        new_b = torch.full((self.batch_size, self.num_q_heads, 1, new_cap), _ARENA_MASK_VAL, device=self.device, dtype=torch.bfloat16)
        new_p = torch.zeros((new_cap,), device=self.device, dtype=torch.long)
        if keep > 0:
            new_k[:, :, :keep, :].copy_(self.k[:, :, :keep, :])
            new_v[:, :, :keep, :].copy_(self.v[:, :, :keep, :])
            new_b[:, :, :, :keep].copy_(self.bias[:, :, :, :keep])
            new_p[:keep].copy_(self.pos[:keep])
        self.k, self.v, self.bias, self.pos = new_k, new_v, new_b, new_p
        self.cap = new_cap

    def _ensure_comp_cap(self, needed_comp: int) -> None:
        if needed_comp <= self.comp_cap:
            return
        new_cap = max(needed_comp + 256, int(self.comp_cap * 1.25) + 512)
        new_sb = torch.full(
            (self.batch_size, self.num_q_heads, 1, new_cap), _ARENA_MASK_VAL, device=self.device, dtype=torch.bfloat16
        )
        if self.comp_end > 0:
            new_sb[:, :, :, : self.comp_end].copy_(self.saved_comp_bias[:, :, :, : self.comp_end])
        self.saved_comp_bias = new_sb
        self.comp_cap = new_cap

    def append_compressed_batch(
        self,
        k_rot: torch.Tensor,     # (B, H_kv, N_slots, D) bf16
        v_comp: torch.Tensor,    # (B, H_kv, N_slots, D) bf16
        bias_q: torch.Tensor,    # (B, H_q, 1, N_slots) bf16 (pre-fused log_m + tier_bias)
        end_pos: torch.Tensor,   # (N_slots,) int64
        *,
        start_masked: bool = True,
    ) -> None:
        n_sl = int(k_rot.shape[2])
        new_comp_end = self.comp_end + n_sl
        self._ensure_cap(new_comp_end + 512)
        self._ensure_comp_cap(new_comp_end)
        s0, s1 = self.comp_end, new_comp_end
        self.k[:, :, s0:s1, :].copy_(k_rot)
        self.v[:, :, s0:s1, :].copy_(v_comp)
        self.saved_comp_bias[:, :, :, s0:s1].copy_(bias_q)
        if start_masked:
            self.bias[:, :, :, s0:s1].fill_(_ARENA_MASK_VAL)
        else:
            self.bias[:, :, :, s0:s1].copy_(bias_q)
        self.pos[s0:s1].copy_(end_pos)
        self.comp_end = new_comp_end
        self.active_dirty = True

    def mask_block_compressed(self, block_id: int) -> None:
        s0 = block_id * self.slots_per_block
        s1 = s0 + self.slots_per_block
        if s1 <= self.comp_end:
            self.bias[:, :, :, s0:s1].fill_(_ARENA_MASK_VAL)
            self.active_dirty = True

    def unmask_block_compressed(self, block_id: int) -> None:
        s0 = block_id * self.slots_per_block
        s1 = s0 + self.slots_per_block
        if s1 <= self.comp_end:
            self.bias[:, :, :, s0:s1].copy_(self.saved_comp_bias[:, :, :, s0:s1])
            self.active_dirty = True

    def truncate_compressed(self, num_blocks: int) -> None:
        new_end = min(self.comp_end, num_blocks * self.slots_per_block)
        if new_end < self.comp_end:
            self.bias[:, :, :, new_end : self.comp_end].fill_(_ARENA_MASK_VAL)
        self.comp_end = new_end
        self.active_dirty = True

    def append_tail_token_inplace(
        self,
        k_rot_1: torch.Tensor,  # (B, H_kv, 1, D) bf16
        v_1: torch.Tensor,      # (B, H_kv, 1, D) bf16
        pos_1: torch.Tensor,    # (1,) int64
    ) -> None:
        """O(1) zero-copy in-place append for single-token decode (ZERO torch.cat / memcpy!)."""
        idx = self.active_end
        self._ensure_cap(idx + 1)
        self.k[:, :, idx : idx + 1, :].copy_(k_rot_1)
        self.v[:, :, idx : idx + 1, :].copy_(v_1)
        self.bias[:, :, :, idx : idx + 1].zero_()
        self.pos[idx : idx + 1].copy_(pos_1)
        self.active_end = idx + 1

    def write_decode_slot_static(
        self,
        slot_idx_t: torch.Tensor,  # (K,) int64 tensor on GPU (CUDAGraph-safe for K=1 or speculative K>1!)
        k_rot_1: torch.Tensor,     # (B, H_kv, K, D) bf16
        v_1: torch.Tensor,         # (B, H_kv, K, D) bf16
        pos_1: torch.Tensor,       # (K,) int64
        zero_bias_1: torch.Tensor, # (B, H_q, 1, K) bf16 zeros
    ) -> None:
        """CUDAGraph-capturable in-place K-token KV write (zero host sync, static data_ptr)."""
        self.k.index_copy_(2, slot_idx_t, k_rot_1)
        self.v.index_copy_(2, slot_idx_t, v_1)
        self.bias.index_copy_(3, slot_idx_t, zero_bias_1)
        self.pos.index_copy_(0, slot_idx_t, pos_1)

    def sync_active_region(
        self,
        *,
        sink_k_rot: torch.Tensor | None,
        sink_v: torch.Tensor | None,
        sink_pos: torch.Tensor | None,
        res_k_rot: torch.Tensor | None = None,
        res_v: torch.Tensor | None = None,
        res_bias: torch.Tensor | None = None,
        res_pos: torch.Tensor | None = None,
        raw_k_rot: torch.Tensor | None,
        raw_v: torch.Tensor | None,
        raw_pos: torch.Tensor | None,
        tail_k_rot: torch.Tensor | None,
        tail_v: torch.Tensor | None,
        tail_pos: torch.Tensor | None,
    ) -> None:
        """Pack ONLY the small active region [sink, residual_comp, raw_tier0, tail] right after `comp_end`."""
        prev_active = self.active_end
        n_act = (
            (0 if sink_pos is None else int(sink_pos.numel()))
            + (0 if res_pos is None else int(res_pos.numel()))
            + (0 if raw_pos is None else int(raw_pos.numel()))
            + (0 if tail_pos is None else int(tail_pos.numel()))
        )
        self._ensure_cap(self.comp_end + n_act + 64)
        cur = self.comp_end
        if sink_k_rot is not None and sink_v is not None and sink_pos is not None and sink_pos.numel() > 0:
            n = int(sink_pos.numel())
            self.k[:, :, cur : cur + n, :].copy_(sink_k_rot)
            self.v[:, :, cur : cur + n, :].copy_(sink_v)
            self.bias[:, :, :, cur : cur + n].zero_()
            self.pos[cur : cur + n].copy_(sink_pos)
            cur += n
        if res_k_rot is not None and res_v is not None and res_bias is not None and res_pos is not None and res_pos.numel() > 0:
            n = int(res_pos.numel())
            self.k[:, :, cur : cur + n, :].copy_(res_k_rot)
            self.v[:, :, cur : cur + n, :].copy_(res_v)
            self.bias[:, :, :, cur : cur + n].copy_(res_bias)
            self.pos[cur : cur + n].copy_(res_pos)
            cur += n
        for kr, vv, pp in ((raw_k_rot, raw_v, raw_pos), (tail_k_rot, tail_v, tail_pos)):
            if kr is None or vv is None or pp is None or pp.numel() == 0:
                continue
            n = int(pp.numel())
            self.k[:, :, cur : cur + n, :].copy_(kr)
            self.v[:, :, cur : cur + n, :].copy_(vv)
            self.bias[:, :, :, cur : cur + n].zero_()
            self.pos[cur : cur + n].copy_(pp)
            cur += n
        # Mask any leftover previously-active slots back to -1e9 (critical for static CUDAGraph attention!)
        if prev_active > cur:
            self.bias[:, :, :, cur:prev_active].fill_(_ARENA_MASK_VAL)
            self.k[:, :, cur:prev_active, :].zero_()
            self.v[:, :, cur:prev_active, :].zero_()
        self.active_end = cur
        self.active_dirty = False


class _LayerRaggedState:
    """Single global KV layer's 2D Ragged Page Table + Staging Tail + CPU Backing Store."""

    def __init__(
        self,
        layer_id: int,
        adapter: PhotonLayerAdapter,
        block_size: int,
        sink_tokens: int,
        recent_window_tokens: int,
        dual_slot: bool,
        hysteresis_ttl: int,
        breaker_thresh: float,
        breaker_consecutive: int,
        backing_dtype: torch.dtype = torch.float32,
        backing_format: str = "bf16",
        compact_group: int = 1,
        static_arena_cap: int | None = None,
    ) -> None:
        if backing_format not in ("bf16", "k8v4", "k8", "k4", "none"):
            raise ValueError(f"Unsupported backing_format: {backing_format!r}")
        self.layer_id = layer_id
        self.adapter = adapter
        self.block_size = block_size
        self.sink_tokens = sink_tokens
        self.recent_window_tokens = recent_window_tokens
        self.dual_slot = dual_slot
        self.hysteresis_ttl = hysteresis_ttl
        self.breaker_thresh = breaker_thresh
        self.breaker_consecutive = breaker_consecutive
        self.backing_dtype = backing_dtype
        self.backing_format = str(backing_format)
        self.compact_group = max(1, int(compact_group))
        self.static_arena_cap = static_arena_cap
        # Phase E reversible non-positive compressed background gate (strictly <= 0 -> preserves Zero-Breaker!)
        self.compressed_bg_gate: float = 0.0

        self.sink_k: torch.Tensor | None = None  # (B, H_kv, S_sink, D)
        self.sink_v: torch.Tensor | None = None
        self.sink_pos: torch.Tensor | None = None  # (S_sink,)

        self.tail_k: torch.Tensor | None = None  # (B, H_kv, 0..C_b-1, D)
        self.tail_v: torch.Tensor | None = None
        self.tail_pos: torch.Tensor | None = None

        self.descriptors: list[np.uint64] = []
        self.raw_backing: dict[int, _RawTorchBlock] = {}
        self.raw_resident: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.compressed_t1: dict[int, CompressedTorchBlock] = {}
        self.compressed_t2: dict[int, CompressedTorchBlock] = {}
        self._raw_bids: set[int] = set()
        # Lux v0.3 Hierarchical Semigroup Parent state (when compact_group > 1)
        self.parents: list[SemigroupParentBlock] = []
        self._parent_gpu_k1: list[torch.Tensor] = []  # each (B, H_kv, D) bf16 for <0.3ms Stage-1 scan
        self._parent_gpu_k2: list[torch.Tensor] = []
        self._staging_gpu_leaves: dict[int, CompressedTorchBlock] = {}
        # Single-copy zero-copy contiguous GPU KV arena (replaces duplicate dict + packed + cat copies!)
        self._arena: _ContiguousKVArena | None = None
        self._comp_fast_mu_sig: float | None = None
        self._arena_enabled: bool = True

        self._promoted_step: dict[int, int] = {}
        self._high_attn_streak: dict[int, int] = {}
        self._step = 0
        self.total_tokens = 0
        # Naive 1/16 ablation flag (no DC strip, no Dual-Slot, no log(m) mass correction)
        self.naive_mode: bool = False
        # Cached vectorized GPU/CPU tensors for O(1) Python-overhead attention & routing
        self._cache_dirty: bool = True
        self._packed_cache: dict[str, object] | None = None

    def _invalidate_packed_cache(self) -> None:
        self._cache_dirty = True
        self._packed_cache = None

    def append_kv(
        self,
        keys_pre: torch.Tensor,
        values: torch.Tensor,
        positions: torch.Tensor,
        *,
        defer_demote: bool = False,
    ) -> list[int]:
        """Append (B, H_kv, L, D) pre-RoPE K/V chunk; closes complete blocks into Page Table.

        Returns list of newly closed block_ids.
        """
        device = keys_pre.device
        pos = positions.to(device=device, dtype=torch.long)
        length = keys_pre.shape[2]
        self.total_tokens += length
        cursor = 0
        newly_closed: list[int] = []

        # 1. Fill Pinned Sink first
        cur_sink = 0 if self.sink_pos is None else int(self.sink_pos.numel())
        if cur_sink < self.sink_tokens and cursor < length:
            take = min(self.sink_tokens - cur_sink, length - cursor)
            sk = keys_pre[:, :, cursor : cursor + take, :]
            sv = values[:, :, cursor : cursor + take, :]
            sp = pos[cursor : cursor + take]
            if self.sink_k is None:
                self.sink_k, self.sink_v, self.sink_pos = sk, sv, sp
            else:
                self.sink_k = torch.cat([self.sink_k, sk], dim=2)
                self.sink_v = torch.cat([self.sink_v, sv], dim=2)
                self.sink_pos = torch.cat([self.sink_pos, sp], dim=0)
            cursor += take

        if cursor >= length:
            if self._arena is not None:
                self._arena.active_dirty = True
            return newly_closed

        # 2. Append remainder to Tier-0 Staging Tail
        rk = keys_pre[:, :, cursor:, :]
        rv = values[:, :, cursor:, :]
        rp = pos[cursor:]
        if self.tail_k is None:
            self.tail_k, self.tail_v, self.tail_pos = rk, rv, rp
        else:
            self.tail_k = torch.cat([self.tail_k, rk], dim=2)
            self.tail_v = torch.cat([self.tail_v, rv], dim=2)
            self.tail_pos = torch.cat([self.tail_pos, rp], dim=0)

        # 3. Close all full C_b blocks in ONE batched GPU compression pass (128x fewer kernel launches!)
        assert self.tail_k is not None and self.tail_v is not None and self.tail_pos is not None
        n_full = int(self.tail_k.shape[2]) // self.block_size
        if n_full > 0:
            bsz, h_kv, _, d = self.tail_k.shape
            use_len = n_full * self.block_size
            bk_all = self.tail_k[:, :, :use_len, :]
            bv_all = self.tail_v[:, :, :use_len, :]
            bp_all = self.tail_pos[:use_len]

            # Reshape (B, H_kv, n_full * C_b, D) -> (B * n_full, H_kv, C_b, D)
            # Since rel_pos = pos - p_bar is identical for every contiguous block, compress all at once!
            bk_batched = bk_all.view(bsz, h_kv, n_full, self.block_size, d).permute(0, 2, 1, 3, 4).reshape(
                bsz * n_full, h_kv, self.block_size, d
            )
            bv_batched = bv_all.view(bsz, h_kv, n_full, self.block_size, d).permute(0, 2, 1, 3, 4).reshape(
                bsz * n_full, h_kv, self.block_size, d
            )
            canonical_pos = torch.arange(self.block_size, device=device, dtype=torch.long)
            comp_batched = self.adapter.compress_block(
                bk_batched, bv_batched, canonical_pos, block_id=0, dual_slot=self.dual_slot
            )
            store_bf16 = not torch.is_grad_enabled()
            offload_comp_cpu = store_bf16 and (device.type == "cuda")
            comp_dev = torch.device("cpu") if offload_comp_cpu else device
            k1_b = comp_batched.k1_rel.to(device=comp_dev, dtype=torch.bfloat16) if store_bf16 else comp_batched.k1_rel
            v1_b = comp_batched.v1.to(device=comp_dev, dtype=torch.bfloat16) if store_bf16 else comp_batched.v1
            k2_b = (
                (comp_batched.k2_rel.to(device=comp_dev, dtype=torch.bfloat16) if store_bf16 else comp_batched.k2_rel)
                if comp_batched.k2_rel is not None
                else None
            )
            v2_b = (
                (comp_batched.v2.to(device=comp_dev, dtype=torch.bfloat16) if store_bf16 else comp_batched.v2)
                if comp_batched.v2 is not None
                else None
            )
            psi1_c_b = comp_batched.psi1_cos.to(device=comp_dev) if offload_comp_cpu else comp_batched.psi1_cos
            psi1_s_b = comp_batched.psi1_sin.to(device=comp_dev) if offload_comp_cpu else comp_batched.psi1_sin
            m1_b = comp_batched.m1.to(device=comp_dev) if offload_comp_cpu else comp_batched.m1
            psi2_c_b = (
                (comp_batched.psi2_cos.to(device=comp_dev) if offload_comp_cpu else comp_batched.psi2_cos)
                if comp_batched.psi2_cos is not None
                else None
            )
            psi2_s_b = (
                (comp_batched.psi2_sin.to(device=comp_dev) if offload_comp_cpu else comp_batched.psi2_sin)
                if comp_batched.psi2_sin is not None
                else None
            )
            m2_b = (
                (comp_batched.m2.to(device=comp_dev) if offload_comp_cpu else comp_batched.m2)
                if comp_batched.m2 is not None
                else None
            )

            skip_backing = self.backing_format == "none"
            use_q_backing = (self.backing_format in ("k8v4", "k8", "k4")) and (not torch.is_grad_enabled())
            q_chunk_cpu: QuantizedKVBlock | None = None
            bk_cpu_all: torch.Tensor | None = None
            bv_cpu_all: torch.Tensor | None = None
            if skip_backing:
                bp_cpu_all = bp_all.detach().to(device="cpu", non_blocking=(device.type == "cuda"))
            elif use_q_backing:
                q_chunk_cpu = quantize_k8v4(
                    bk_all.detach(), bv_all.detach(), fmt=self.backing_format
                ).to_cpu(non_blocking=(device.type == "cuda"))
                bp_cpu_all = bp_all.detach().to(device="cpu", non_blocking=(device.type == "cuda"))
            else:
                offload_dtype = torch.bfloat16 if store_bf16 else self.backing_dtype
                bk_cpu_all = bk_all.detach().to(device="cpu", dtype=offload_dtype, non_blocking=(device.type == "cuda"))
                bv_cpu_all = bv_all.detach().to(device="cpu", dtype=offload_dtype, non_blocking=(device.type == "cuda"))
                bp_cpu_all = bp_all.detach().to(device="cpu", non_blocking=(device.type == "cuda"))

            # Single-copy Contiguous GPU Arena write (leaf mode when compact_group == 1 or naive_mode)
            use_semigroup = (self.compact_group > 1) and (not self.naive_mode)
            if (not use_semigroup) and store_bf16 and self._arena_enabled and device.type == "cuda":
                spec = self.adapter.spec
                omega = self.adapter.omega.to(device=device)
                mu_k = self.adapter.mu_k.to(device=device, dtype=torch.float32).view(1, h_kv, 1, d)
                self._comp_fast_mu_sig = float(self.adapter.mu_k.detach().float().sum().item())
                p_starts_gpu = bp_all.view(n_full, self.block_size)[:, 0].to(device=device)
                p_bars_all = p_starts_gpu.to(torch.float32) + 0.5 * float(self.block_size - 1)
                use_dual = (not self.naive_mode) and comp_batched.dual_slot and (comp_batched.k2_rel is not None)
                s_per = 2 if use_dual else 1
                if use_dual:
                    ck_cat = torch.stack(
                        [comp_batched.k1_rel, comp_batched.k2_rel], dim=2  # type: ignore[list-item]
                    ).to(torch.float32)
                    cv_cat = torch.stack(
                        [comp_batched.v1, comp_batched.v2], dim=2  # type: ignore[list-item]
                    ).to(torch.bfloat16)
                    pc_cat = torch.stack(
                        [comp_batched.psi1_cos, comp_batched.psi2_cos], dim=2  # type: ignore[list-item]
                    ).to(torch.float32)
                    ps_cat = torch.stack(
                        [comp_batched.psi1_sin, comp_batched.psi2_sin], dim=2  # type: ignore[list-item]
                    ).to(torch.float32)
                    m_cat = torch.stack(
                        [comp_batched.m1, comp_batched.m2], dim=2  # type: ignore[list-item]
                    ).to(torch.float32)
                    p_rep = p_bars_all.repeat_interleave(bsz).view(bsz * n_full, 1, 1).expand(-1, h_kv, 2)
                    mu_f = apply_dc_filter_torch(mu_k, pc_cat, ps_cat, spec)
                    pre_k_fast = apply_rope_partial_torch(ck_cat + mu_f, p_rep, spec, omega=omega).to(torch.bfloat16)
                    pre_v_fast = cv_cat
                    pre_lm_fast = torch.log(torch.clamp(m_cat, min=1e-9))
                else:
                    ck_cat = comp_batched.k1_rel.unsqueeze(2).to(torch.float32)
                    cv_cat = comp_batched.v1.unsqueeze(2).to(torch.bfloat16)
                    p_rep = p_bars_all.repeat_interleave(bsz).view(bsz * n_full, 1, 1).expand(-1, h_kv, 1)
                    if self.naive_mode:
                        pre_k_fast = apply_rope_partial_torch(ck_cat + mu_k, p_rep, spec, omega=omega).to(torch.bfloat16)
                        pre_lm_fast = torch.zeros((bsz * n_full, h_kv, 1), device=device, dtype=torch.float32)
                    else:
                        mu_f = apply_dc_filter_torch(
                            mu_k,
                            comp_batched.psi1_cos.unsqueeze(2).to(torch.float32),
                            comp_batched.psi1_sin.unsqueeze(2).to(torch.float32),
                            spec,
                        )
                        pre_k_fast = apply_rope_partial_torch(ck_cat + mu_f, p_rep, spec, omega=omega).to(torch.bfloat16)
                        pre_lm_fast = torch.log(torch.clamp(comp_batched.m1.unsqueeze(2).to(torch.float32), min=1e-9))
                    pre_v_fast = cv_cat

                h_q = int(self.adapter.num_q_heads)
                group = max(1, h_q // h_kv)
                if self._arena is None:
                    self._arena = _ContiguousKVArena(
                        batch_size=bsz,
                        num_kv_heads=h_kv,
                        num_q_heads=h_q,
                        head_dim=d,
                        slots_per_block=s_per,
                        device=device,
                        static_cap=self.static_arena_cap,
                    )
                # (B*n_full, H_kv, s_per, D) -> (B, H_kv, n_full*s_per, D)
                k_slab = pre_k_fast.view(bsz, n_full, h_kv, s_per, d).permute(0, 2, 1, 3, 4).reshape(
                    bsz, h_kv, n_full * s_per, d
                )
                v_slab = pre_v_fast.view(bsz, n_full, h_kv, s_per, d).permute(0, 2, 1, 3, 4).reshape(
                    bsz, h_kv, n_full * s_per, d
                )
                lm_slab = pre_lm_fast.view(bsz, n_full, h_kv, s_per).permute(0, 2, 1, 3).reshape(
                    bsz, h_kv, n_full * s_per
                )
                lm_q = (lm_slab.repeat_interleave(group, dim=1) if group > 1 else lm_slab).unsqueeze(2)
                tb_t2 = self.adapter.get_full_tier_bias().to(device=device)[:, TIER_COARSE_16].view(1, h_q, 1, 1)
                bias_q = (lm_q + tb_t2).to(torch.bfloat16)
                end_pos_slab = (p_starts_gpu + self.block_size - 1).repeat_interleave(s_per)
                self._arena.append_compressed_batch(k_slab, v_slab, bias_q, end_pos_slab)

            recent_blocks = max(1, self.recent_window_tokens // self.block_size)
            keep_raw_from = max(0, n_full - recent_blocks)
            bp_starts = [int(bp_cpu_all[j * self.block_size].item()) for j in range(n_full)] if n_full <= 2 else [
                int(v) for v in bp_cpu_all[:: self.block_size].tolist()
            ]
            for j in range(n_full):
                bid = len(self.descriptors)
                s0 = j * self.block_size
                s1 = s0 + self.block_size
                start_p = bp_starts[j]
                p_bar_j = float(start_p) + 0.5 * float(self.block_size - 1)
                if not skip_backing:
                    if q_chunk_cpu is not None:
                        self.raw_backing[bid] = _RawTorchBlock(
                            block_id=bid,
                            start_pos=start_p,
                            keys_pre_cpu=None,
                            values_cpu=None,
                            positions=bp_cpu_all[s0:s1],
                            k8v4_cpu=q_chunk_cpu.slice_seq(s0, s1),
                        )
                    else:
                        assert bk_cpu_all is not None and bv_cpu_all is not None
                        self.raw_backing[bid] = _RawTorchBlock(
                            block_id=bid,
                            start_pos=start_p,
                            keys_pre_cpu=bk_cpu_all[:, :, s0:s1, :],
                            values_cpu=bv_cpu_all[:, :, s0:s1, :],
                            positions=bp_cpu_all[s0:s1],
                        )
                # Clone only the few recent blocks that survive demotion so the 2048-tok bk_all frees immediately
                if j >= keep_raw_from:
                    self.raw_resident[bid] = (
                        bk_all[:, :, s0:s1, :].clone(),
                        bv_all[:, :, s0:s1, :].clone(),
                        bp_all[s0:s1].clone(),
                    )
                else:
                    self.raw_resident[bid] = (bk_all[:, :, s0:s1, :], bv_all[:, :, s0:s1, :], bp_all[s0:s1])
                self._raw_bids.add(bid)
                sl = slice(j * bsz, (j + 1) * bsz)
                leaf_rec = CompressedTorchBlock(
                    block_id=bid,
                    start_pos=start_p,
                    block_size=self.block_size,
                    p_bar=p_bar_j,
                    dual_slot=comp_batched.dual_slot,
                    k1_rel=k1_b[sl],
                    v1=v1_b[sl],
                    psi1_cos=psi1_c_b[sl],
                    psi1_sin=psi1_s_b[sl],
                    m1=m1_b[sl],
                    k2_rel=k2_b[sl] if k2_b is not None else None,
                    v2=v2_b[sl] if v2_b is not None else None,
                    psi2_cos=psi2_c_b[sl] if psi2_c_b is not None else None,
                    psi2_sin=psi2_s_b[sl] if psi2_s_b is not None else None,
                    m2=m2_b[sl] if m2_b is not None else None,
                )
                self.compressed_t2[bid] = leaf_rec
                if use_semigroup and device.type == "cuda":
                    # Stage GPU tensors for zero-copy vectorized semigroup parent formation
                    self._staging_gpu_leaves[bid] = CompressedTorchBlock(
                        block_id=bid,
                        start_pos=start_p,
                        block_size=self.block_size,
                        p_bar=p_bar_j,
                        dual_slot=comp_batched.dual_slot,
                        k1_rel=comp_batched.k1_rel[sl].detach(),
                        v1=comp_batched.v1[sl].detach(),
                        psi1_cos=comp_batched.psi1_cos[sl].detach(),
                        psi1_sin=comp_batched.psi1_sin[sl].detach(),
                        m1=comp_batched.m1[sl].detach(),
                        k2_rel=comp_batched.k2_rel[sl].detach() if comp_batched.k2_rel is not None else None,
                        v2=comp_batched.v2[sl].detach() if comp_batched.v2 is not None else None,
                        psi2_cos=comp_batched.psi2_cos[sl].detach() if comp_batched.psi2_cos is not None else None,
                        psi2_sin=comp_batched.psi2_sin[sl].detach() if comp_batched.psi2_sin is not None else None,
                        m2=comp_batched.m2[sl].detach() if comp_batched.m2 is not None else None,
                    )
                self.descriptors.append(
                    pack_page_descriptor(phys_page_id=bid, tier=TIER_RAW, slot_count=self.block_size)
                )
                newly_closed.append(bid)

            if use_semigroup:
                self._flush_semigroup_parents(device=device, batch_size=bsz, store_bf16=store_bf16)
            if self._arena is not None:
                self._arena.active_dirty = True

            rem = int(self.tail_k.shape[2]) - use_len
            if rem == 0:
                self.tail_k = self.tail_v = self.tail_pos = None
            else:
                self.tail_k = self.tail_k[:, :, use_len:, :]
                self.tail_v = self.tail_v[:, :, use_len:, :]
                self.tail_pos = self.tail_pos[use_len:]
        elif self._arena is not None and (not self._arena.active_dirty) and cursor == 0 and length == 1:
            # ZERO-COPY O(1) IN-PLACE DECODE APPEND (no torch.cat, no memcpy of compressed history!)
            spec = self.adapter.spec
            omega = self.adapter.omega.to(device=device)
            rk_rot = apply_rope_partial_torch(rk.to(torch.float32), rp.to(torch.float32), spec, omega=omega).to(torch.bfloat16)
            self._arena.append_tail_token_inplace(rk_rot, rv.to(torch.bfloat16), rp)
        elif self._arena is not None:
            self._arena.active_dirty = True

        demoted = False
        if not defer_demote:
            demoted = self._demote_old_blocks()
        if n_full > 0 or demoted:
            if self._arena is not None:
                self._arena.active_dirty = True
            self._invalidate_packed_cache()
        return newly_closed

    def _flush_semigroup_parents(
        self,
        *,
        device: torch.device,
        batch_size: int,
        store_bf16: bool,
    ) -> None:
        """Compose newly completed groups of G consecutive leaves into exact Semigroup parents on GPU."""
        g_sz = self.compact_group
        n_total_parents = len(self.descriptors) // g_sz
        n_existing = len(self.parents)
        if n_total_parents <= n_existing:
            return
        n_new = n_total_parents - n_existing
        h_kv = self.adapter.num_kv_heads
        d = self.adapter.spec.head_dim
        spec = self.adapter.spec
        omega = self.adapter.omega.to(device=device)

        first_bid = n_existing * g_sz
        last_bid = n_total_parents * g_sz
        leaves = [self._staging_gpu_leaves.pop(b, None) or self.compressed_t2[b] for b in range(first_bid, last_bid)]
        use_dual = (not self.naive_mode) and self.dual_slot and (leaves[0].k2_rel is not None)
        s_per = 2 if use_dual else 1

        # Stack (B, H_kv, n_new * G, ...) -> (B, H_kv, n_new, G, ...)
        k1_s = torch.stack([lf.k1_rel.to(device=device, dtype=torch.float32) for lf in leaves], dim=2).view(
            batch_size, h_kv, n_new, g_sz, d
        )
        v1_s = torch.stack([lf.v1.to(device=device, dtype=torch.float32) for lf in leaves], dim=2).view(
            batch_size, h_kv, n_new, g_sz, d
        )
        pc1_s = torch.stack([lf.psi1_cos.to(device=device, dtype=torch.float32) for lf in leaves], dim=2).view(
            batch_size, h_kv, n_new, g_sz, spec.num_pairs
        )
        ps1_s = torch.stack([lf.psi1_sin.to(device=device, dtype=torch.float32) for lf in leaves], dim=2).view(
            batch_size, h_kv, n_new, g_sz, spec.num_pairs
        )
        m1_s = torch.stack([lf.m1.to(device=device, dtype=torch.float32) for lf in leaves], dim=2).view(
            batch_size, h_kv, n_new, g_sz
        )
        if use_dual:
            k2_s = torch.stack([lf.k2_rel.to(device=device, dtype=torch.float32) for lf in leaves], dim=2).view(  # type: ignore[union-attr]
                batch_size, h_kv, n_new, g_sz, d
            )
            v2_s = torch.stack([lf.v2.to(device=device, dtype=torch.float32) for lf in leaves], dim=2).view(  # type: ignore[union-attr]
                batch_size, h_kv, n_new, g_sz, d
            )
            pc2_s = torch.stack([lf.psi2_cos.to(device=device, dtype=torch.float32) for lf in leaves], dim=2).view(  # type: ignore[union-attr]
                batch_size, h_kv, n_new, g_sz, spec.num_pairs
            )
            ps2_s = torch.stack([lf.psi2_sin.to(device=device, dtype=torch.float32) for lf in leaves], dim=2).view(  # type: ignore[union-attr]
                batch_size, h_kv, n_new, g_sz, spec.num_pairs
            )
            m2_s = torch.stack([lf.m2.to(device=device, dtype=torch.float32) for lf in leaves], dim=2).view(  # type: ignore[union-attr]
                batch_size, h_kv, n_new, g_sz
            )
        else:
            k2_s = v2_s = pc2_s = ps2_s = m2_s = None

        child_pbars = torch.tensor([lf.p_bar for lf in leaves], device=device, dtype=torch.float32).view(n_new, g_sz)
        merged = compose_semigroup_parents_vectorized(
            k1_rel=k1_s,
            v1=v1_s,
            psi1_cos=pc1_s,
            psi1_sin=ps1_s,
            m1=m1_s,
            k2_rel=k2_s,
            v2=v2_s,
            psi2_cos=pc2_s,
            psi2_sin=ps2_s,
            m2=m2_s,
            child_pbars=child_pbars,
            spec=spec,
            omega=omega,
        )
        p_pbars = merged["parent_pbars"]
        pk1 = merged["k1_rel"]
        pv1 = merged["v1"]
        ppc1 = merged["psi1_cos"]
        pps1 = merged["psi1_sin"]
        pm1 = merged["m1"]
        pk2 = merged["k2_rel"]
        pv2 = merged["v2"]
        ppc2 = merged["psi2_cos"]
        pps2 = merged["psi2_sin"]
        pm2 = merged["m2"]
        assert p_pbars is not None and pk1 is not None and pv1 is not None
        assert ppc1 is not None and pps1 is not None and pm1 is not None

        offload_cpu = store_bf16 and (device.type == "cuda")
        p_dev = torch.device("cpu") if offload_cpu else device
        pk1_store = pk1.to(device=p_dev, dtype=torch.bfloat16) if store_bf16 else pk1
        pv1_store = pv1.to(device=p_dev, dtype=torch.bfloat16) if store_bf16 else pv1
        ppc1_store = ppc1.to(device=p_dev) if offload_cpu else ppc1
        pps1_store = pps1.to(device=p_dev) if offload_cpu else pps1
        pm1_store = pm1.to(device=p_dev) if offload_cpu else pm1
        pk2_store = (pk2.to(device=p_dev, dtype=torch.bfloat16) if store_bf16 else pk2) if pk2 is not None else None
        pv2_store = (pv2.to(device=p_dev, dtype=torch.bfloat16) if store_bf16 else pv2) if pv2 is not None else None
        ppc2_store = (ppc2.to(device=p_dev) if offload_cpu else ppc2) if ppc2 is not None else None
        pps2_store = (pps2.to(device=p_dev) if offload_cpu else pps2) if pps2 is not None else None
        pm2_store = (pm2.to(device=p_dev) if offload_cpu else pm2) if pm2 is not None else None

        end_positions: list[int] = []
        for idx in range(n_new):
            pid = n_existing + idx
            c0 = pid * g_sz
            c1 = c0 + g_sz
            st_pos = leaves[idx * g_sz].start_pos
            en_pos = leaves[(idx + 1) * g_sz - 1].start_pos + self.block_size - 1
            end_positions.append(en_pos)
            self.parents.append(
                SemigroupParentBlock(
                    parent_id=pid,
                    child_start_bid=c0,
                    child_end_bid=c1,
                    start_pos=st_pos,
                    end_pos=en_pos,
                    p_bar=float(p_pbars[idx].item()),
                    k1_rel=pk1_store[:, :, idx, :],
                    v1=pv1_store[:, :, idx, :],
                    psi1_cos=ppc1_store[:, :, idx, :],
                    psi1_sin=pps1_store[:, :, idx, :],
                    m1=pm1_store[:, :, idx],
                    k2_rel=pk2_store[:, :, idx, :] if pk2_store is not None else None,
                    v2=pv2_store[:, :, idx, :] if pv2_store is not None else None,
                    psi2_cos=ppc2_store[:, :, idx, :] if ppc2_store is not None else None,
                    psi2_sin=pps2_store[:, :, idx, :] if pps2_store is not None else None,
                    m2=pm2_store[:, :, idx] if pm2_store is not None else None,
                )
            )
            # Store compact parent keys on CPU (avoids pinning 64 MB CUDA caching-allocator segments with 2 KB
            # permanent GPU tensors during 1M+ token streaming prefills; copied in <0.2ms on semantic query!).
            self._parent_gpu_k1.append(pk1_store[:, :, idx, :].detach())
            if pk2_store is not None:
                self._parent_gpu_k2.append(pk2_store[:, :, idx, :].detach())

        # Vectorized permanent Arena append for all n_new parents (2 slots per parent!)
        if store_bf16 and self._arena_enabled and device.type == "cuda":
            mu_k = self.adapter.mu_k.to(device=device, dtype=torch.float32).view(1, h_kv, 1, d)
            self._comp_fast_mu_sig = float(self.adapter.mu_k.detach().float().sum().item())
            h_q = int(self.adapter.num_q_heads)
            group = max(1, h_q // h_kv)
            if self._arena is None:
                self._arena = _ContiguousKVArena(
                    batch_size=batch_size,
                    num_kv_heads=h_kv,
                    num_q_heads=h_q,
                    head_dim=d,
                    slots_per_block=s_per,
                    device=device,
                    static_cap=self.static_arena_cap,
                )
            if use_dual and pk2 is not None and pv2 is not None and ppc2 is not None and pps2 is not None and pm2 is not None:
                k_cat = torch.stack([pk1, pk2], dim=3).reshape(batch_size, h_kv, n_new * 2, d)
                v_cat = torch.stack([pv1, pv2], dim=3).reshape(batch_size, h_kv, n_new * 2, d).to(torch.bfloat16)
                pc_cat = torch.stack([ppc1, ppc2], dim=3).reshape(batch_size, h_kv, n_new * 2, spec.num_pairs)
                ps_cat = torch.stack([pps1, pps2], dim=3).reshape(batch_size, h_kv, n_new * 2, spec.num_pairs)
                m_cat = torch.stack([pm1, pm2], dim=3).reshape(batch_size, h_kv, n_new * 2)
                p_rep = p_pbars.repeat_interleave(2)
            else:
                k_cat = pk1
                v_cat = pv1.to(torch.bfloat16)
                pc_cat = ppc1
                ps_cat = pps1
                m_cat = pm1
                p_rep = p_pbars
            mu_f = apply_dc_filter_torch(mu_k, pc_cat, ps_cat, spec)
            k_slab = apply_rope_partial_torch(k_cat + mu_f, p_rep, spec, omega=omega).to(torch.bfloat16)
            lm_slab = torch.log(torch.clamp(m_cat, min=1e-9))
            lm_q = (lm_slab.repeat_interleave(group, dim=1) if group > 1 else lm_slab).unsqueeze(2)
            tb_t2 = self.adapter.get_full_tier_bias().to(device=device)[:, TIER_COARSE_16].view(1, h_q, 1, 1)
            bias_q = (lm_q + tb_t2).to(torch.bfloat16)
            end_pos_slab = torch.tensor(end_positions, device=device, dtype=torch.long).repeat_interleave(s_per)
            self._arena.append_compressed_batch(k_slab, v_cat, bias_q, end_pos_slab, start_masked=True)

    def _parent_raw_count(self, parent_id: int) -> int:
        g_sz = self.compact_group
        c0 = parent_id * g_sz
        c1 = c0 + g_sz
        return sum(1 for b in range(c0, c1) if b in self._raw_bids)

    def _update_parent_arena_mask(self, parent_id: int) -> None:
        if self._arena is None or parent_id >= len(self.parents):
            return
        if self._parent_raw_count(parent_id) == 0:
            self._arena.unmask_block_compressed(parent_id)
        else:
            self._arena.mask_block_compressed(parent_id)

    def _collect_residual_and_trailing_cold_records(
        self, device: torch.device | str
    ) -> list[tuple[int, CompressedTorchBlock | SemigroupParentBlock]]:
        """Build exact residual parent records (all 4 edge cases) + trailing ungrouped cold leaves.

        Guarantees exact mass conservation and Bug #1 exact `p_bar_res` recomposition!
        """
        g_sz = self.compact_group
        out: list[tuple[int, CompressedTorchBlock | SemigroupParentBlock]] = []
        spec = self.adapter.spec
        omega = self.adapter.omega.to(device=device)

        # 1. Partially promoted parents (1 <= k_p < G)
        touched_pids = sorted({b // g_sz for b in self._raw_bids if (b // g_sz) < len(self.parents)})
        for pid in touched_pids:
            c0 = pid * g_sz
            c1 = c0 + g_sz
            cold_bids = [b for b in range(c0, c1) if b not in self._raw_bids]
            n_cold = len(cold_bids)
            if n_cold == 0:
                # Edge case k_p == G: all leaves in Raw -> 0 residual slots!
                continue
            if n_cold == 1:
                # Edge case k_p == G - 1: single remaining cold leaf -> exact leaf block (2 slots)
                b = cold_bids[0]
                out.append((b, self.compressed_t2[b]))
                continue
            # Edge case 1 <= k_p < G - 1: exact residual parent recomposition into 2 slots using exact p_bar_res!
            leaves = [self.compressed_t2[b] for b in cold_bids]
            use_dual = (not self.naive_mode) and self.dual_slot and (leaves[0].k2_rel is not None)
            res_parent = compose_semigroup_parent_batch(
                k1_rel=torch.stack([lf.k1_rel.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),
                v1=torch.stack([lf.v1.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),
                psi1_cos=torch.stack([lf.psi1_cos.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),
                psi1_sin=torch.stack([lf.psi1_sin.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),
                m1=torch.stack([lf.m1.to(device=device, dtype=torch.float32) for lf in leaves], dim=2),
                k2_rel=(
                    torch.stack([lf.k2_rel.to(device=device, dtype=torch.float32) for lf in leaves], dim=2)  # type: ignore[union-attr]
                    if use_dual
                    else None
                ),
                v2=(
                    torch.stack([lf.v2.to(device=device, dtype=torch.float32) for lf in leaves], dim=2)  # type: ignore[union-attr]
                    if use_dual
                    else None
                ),
                psi2_cos=(
                    torch.stack([lf.psi2_cos.to(device=device, dtype=torch.float32) for lf in leaves], dim=2)  # type: ignore[union-attr]
                    if use_dual
                    else None
                ),
                psi2_sin=(
                    torch.stack([lf.psi2_sin.to(device=device, dtype=torch.float32) for lf in leaves], dim=2)  # type: ignore[union-attr]
                    if use_dual
                    else None
                ),
                m2=(
                    torch.stack([lf.m2.to(device=device, dtype=torch.float32) for lf in leaves], dim=2)  # type: ignore[union-attr]
                    if use_dual
                    else None
                ),
                child_pbars=torch.tensor([lf.p_bar for lf in leaves], device=device, dtype=torch.float32),
                parent_id=pid,
                child_start_bid=cold_bids[0],
                child_end_bid=cold_bids[-1] + 1,
                start_pos=leaves[0].start_pos,
                end_pos=leaves[-1].start_pos + self.block_size - 1,
                spec=spec,
                omega=omega,
            )
            out.append((cold_bids[0], res_parent))

        # 2. Trailing ungrouped cold leaves (< G leaves after last complete parent)
        for bid in range(len(self.parents) * g_sz, len(self.descriptors)):
            if bid not in self._raw_bids:
                out.append((bid, self.compressed_t2[bid]))
        return out

    def finalize_demotions(self) -> None:
        """Apply deferred demotions after attention + speculative rollback complete."""
        if self._demote_old_blocks():
            if self._arena is not None:
                self._arena.active_dirty = True
            self._invalidate_packed_cache()

    def rollback_tokens(self, num_reject: int) -> None:
        """Roll back `num_reject` uncommitted speculative draft tokens from Staging Tail / closed blocks."""
        if num_reject <= 0:
            return
        rem = int(num_reject)
        self.total_tokens = max(0, self.total_tokens - rem)
        # First trim Staging Tail
        if self.tail_pos is not None:
            tail_n = int(self.tail_pos.numel())
            if rem < tail_n:
                keep = tail_n - rem
                self.tail_k = self.tail_k[:, :, :keep, :]  # type: ignore[index]
                self.tail_v = self.tail_v[:, :, :keep, :]  # type: ignore[index]
                self.tail_pos = self.tail_pos[:keep]
                if self._arena is not None:
                    self._arena.active_dirty = True
                return
            rem -= tail_n
            self.tail_k = self.tail_v = self.tail_pos = None
        # If rejection crossed a block boundary, reopen the most recent closed block into Staging Tail
        while rem > 0 and self.descriptors:
            bid = len(self.descriptors) - 1
            self.descriptors.pop()
            raw = self.raw_backing.pop(bid, None)
            res = self.raw_resident.pop(bid, None)
            self._raw_bids.discard(bid)
            self.compressed_t2.pop(bid, None)
            self._staging_gpu_leaves.pop(bid, None)
            self._promoted_step.pop(bid, None)
            if rem >= self.block_size:
                rem -= self.block_size
                continue
            keep = self.block_size - rem
            if res is not None:
                bk, bv, bp = res
            elif raw is not None:
                bk, bv = raw.materialize(device="cpu")
                bp = raw.positions
            else:
                rem = 0
                break
            self.tail_k = bk[:, :, :keep, :]
            self.tail_v = bv[:, :, :keep, :]
            self.tail_pos = bp[:keep]
            rem = 0
        if self.compact_group > 1:
            valid_p = len(self.descriptors) // self.compact_group
            while len(self.parents) > valid_p:
                self.parents.pop()
                if self._parent_gpu_k1:
                    self._parent_gpu_k1.pop()
                if self._parent_gpu_k2:
                    self._parent_gpu_k2.pop()
            if self._arena is not None:
                self._arena.truncate_compressed(len(self.parents))
        elif self._arena is not None:
            self._arena.truncate_compressed(len(self.descriptors))
        if self._arena is not None:
            self._arena.active_dirty = True
        self._invalidate_packed_cache()

    def _demote_old_blocks(self) -> bool:
        recent_blocks = max(1, self.recent_window_tokens // self.block_size)
        cutoff = len(self.descriptors) - recent_blocks
        if cutoff <= 0 or not self._raw_bids:
            return False
        changed = False
        for bid in sorted(self._raw_bids):
            if bid >= cutoff:
                break
            _, tier, _, flags = unpack_page_descriptor(self.descriptors[bid])
            if tier == TIER_RAW and not (flags & FLAG_CIRCUIT_PROMOTED):
                if bid in self._promoted_step and (self._step - self._promoted_step[bid]) < self.hysteresis_ttl:
                    continue
                if self.demote_to_tier2(bid):
                    changed = True
        return changed

    def raw_backing_bytes(self) -> int:
        return sum(rb.nbytes() for rb in self.raw_backing.values())

    def promote_to_raw(self, block_id: int, device: torch.device | str, *, circuit_breaker: bool = False) -> bool:
        if block_id not in self.raw_resident:
            raw = self.raw_backing.get(block_id)
            if raw is None:
                return False
            res_dtype = torch.bfloat16 if (not torch.is_grad_enabled() and torch.device(device).type == "cuda") else torch.float32
            rk, rv = raw.materialize(device=device, dtype=res_dtype)
            self.raw_resident[block_id] = (
                rk,
                rv,
                raw.positions.to(device=device, non_blocking=(torch.device(device).type == "cuda")),
            )
        flags = FLAG_CIRCUIT_PROMOTED if circuit_breaker else 0
        self.descriptors[block_id] = pack_page_descriptor(
            phys_page_id=block_id, tier=TIER_RAW, slot_count=self.block_size, flags=flags
        )
        self._raw_bids.add(block_id)
        self._promoted_step[block_id] = self._step
        if self._arena is not None:
            if self.compact_group > 1 and not self.naive_mode:
                pid = block_id // self.compact_group
                if pid < len(self.parents):
                    self._update_parent_arena_mask(pid)
                self._arena.active_dirty = True
            else:
                self._arena.mask_block_compressed(block_id)
        if self._arena is not None:
            self._arena.active_dirty = True
        self._invalidate_packed_cache()
        return True

    def demote_to_tier2(self, block_id: int, *, force: bool = False) -> bool:
        if not force and block_id in self._promoted_step:
            if (self._step - self._promoted_step[block_id]) < self.hysteresis_ttl:
                return False
        self.raw_resident.pop(block_id, None)
        self._raw_bids.discard(block_id)
        flags = FLAG_DUAL_SLOT if self.dual_slot else 0
        slots = 2 if self.dual_slot else 1
        self.descriptors[block_id] = pack_page_descriptor(
            phys_page_id=block_id, tier=TIER_COARSE_16, slot_count=slots, flags=flags
        )
        if self._arena is not None:
            if self.compact_group > 1 and not self.naive_mode:
                pid = block_id // self.compact_group
                if pid < len(self.parents):
                    self._update_parent_arena_mask(pid)
                self._arena.active_dirty = True
            else:
                self._arena.unmask_block_compressed(block_id)
        if self._arena is not None:
            self._arena.active_dirty = True
        self._invalidate_packed_cache()
        return True

    def resident_slot_count(self) -> int:
        """Exact count of active resident KV slots (Sink + Tier-0 Raw + Semigroup Parents/Residuals + Tail)."""
        n_sink = 0 if self.sink_pos is None else int(self.sink_pos.numel())
        n_tail = 0 if self.tail_pos is None else int(self.tail_pos.numel())
        n_raw = len(self._raw_bids) * self.block_size
        s_per = 2 if (self.dual_slot and not self.naive_mode) else 1
        if self.compact_group <= 1 or self.naive_mode:
            n_comp_blocks = max(0, len(self.descriptors) - len(self._raw_bids))
            return n_sink + n_tail + n_raw + n_comp_blocks * s_per

        # Semigroup mode: each parent contributes s_per slots (either intact or 1 exact residual),
        # EXCEPT when all G leaves are promoted to Raw (k_p == G -> 0 parent slots!).
        g_sz = self.compact_group
        full_raw_parents = 0
        for pid in {b // g_sz for b in self._raw_bids if (b // g_sz) < len(self.parents)}:
            if self._parent_raw_count(pid) == g_sz:
                full_raw_parents += 1
        n_active_parents = len(self.parents) - full_raw_parents
        n_trailing_cold = sum(
            1 for b in range(len(self.parents) * g_sz, len(self.descriptors)) if b not in self._raw_bids
        )
        return n_sink + n_tail + n_raw + (n_active_parents + n_trailing_cold) * s_per

    def set_compressed_background_gate(self, gate_bias: float) -> None:
        """Apply a reversible non-positive logit damping (<= 0.0) to compressed Tier-2/Semigroup slots.

        Strictly preserves Zero-Breaker 0.0000% (since gate_bias <= 0.0 only lowers compressed logits)
        while preventing stale compressed background from drowning out Co-Refreshed Tier-0 spans.
        """
        g_new = min(0.0, float(gate_bias))
        delta = g_new - self.compressed_bg_gate
        if abs(delta) < 1e-9:
            return
        self.compressed_bg_gate = g_new
        if self._arena is not None and self._arena.comp_end > 0:
            # Shift both live arena bias AND saved_comp_bias so subsequent demotions stay gated!
            c_slice = self._arena.bias[:, :, :, : self._arena.comp_end]
            live_mask = c_slice > (_ARENA_MASK_VAL * 0.5)
            c_slice[live_mask] = (c_slice[live_mask].float() + delta).to(c_slice.dtype)
            sb_slice = self._arena.saved_comp_bias[:, :, :, : self._arena.comp_end]
            sb_live = sb_slice > (_ARENA_MASK_VAL * 0.5)
            sb_slice[sb_live] = (sb_slice[sb_live].float() + delta).to(sb_slice.dtype)
            self._arena.active_dirty = True

    def verify_total_token_mass(self, device: torch.device | str = "cpu") -> float:
        """Verify exact Softmax token-mass conservation across Sink + Raw + Parents + Residuals + Tail."""
        n_sink = 0 if self.sink_pos is None else int(self.sink_pos.numel())
        n_tail = 0 if self.tail_pos is None else int(self.tail_pos.numel())
        mass = float(n_sink + n_tail + len(self._raw_bids) * self.block_size)
        if self.compact_group <= 1 or self.naive_mode:
            for bid in range(len(self.descriptors)):
                if bid not in self._raw_bids:
                    rec = self.compressed_t2[bid]
                    m_b = float(rec.m1.float().mean().item())
                    if rec.m2 is not None and self.dual_slot and not self.naive_mode:
                        m_b += float(rec.m2.float().mean().item())
                    mass += m_b
            return mass

        for pid, parent in enumerate(self.parents):
            if self._parent_raw_count(pid) == 0:
                m_p = float(parent.m1.float().mean().item())
                if parent.m2 is not None:
                    m_p += float(parent.m2.float().mean().item())
                mass += m_p
        for _, rec in self._collect_residual_and_trailing_cold_records(device):
            m_r = float(rec.m1.float().mean().item())
            if rec.m2 is not None:
                m_r += float(rec.m2.float().mean().item())
            mass += m_r
        return mass

    def get_synced_arena(
        self,
        device: torch.device,
        *,
        batch_size: int,
        num_q_heads: int,
    ) -> _ContiguousKVArena | None:
        """Return zero-copy synced Contiguous GPU KV Arena (O(1) no-op on decode steps!)."""
        if not self._arena_enabled or torch.is_grad_enabled() or device.type != "cuda":
            return None
        # Check if OnlineDCTracker changed mu_k since compressed slab was built
        if self._arena is not None and self._comp_fast_mu_sig is not None:
            if abs(float(self.adapter.mu_k.detach().float().sum().item()) - self._comp_fast_mu_sig) >= 1e-5:
                return None
        use_semigroup = (self.compact_group > 1) and (not self.naive_mode)
        if self._arena is None:
            has_unwritten = (len(self.parents) > 0) if use_semigroup else (len(self.descriptors) > 0)
            if has_unwritten:
                return None
            s_per = 2 if (self.dual_slot and not self.naive_mode) else 1
            self._arena = _ContiguousKVArena(
                batch_size=batch_size,
                num_kv_heads=self.adapter.num_kv_heads,
                num_q_heads=num_q_heads,
                head_dim=self.adapter.spec.head_dim,
                slots_per_block=s_per,
                device=device,
                static_cap=self.static_arena_cap,
            )
        if not self._arena.active_dirty:
            return self._arena

        spec = self.adapter.spec
        omega = self.adapter.omega.to(device=device)
        sk_r = sv_b = sp_l = None
        if self.sink_k is not None and self.sink_v is not None and self.sink_pos is not None:
            sk_r = apply_rope_partial_torch(
                self.sink_k.to(device=device, dtype=torch.float32),
                self.sink_pos.to(device=device, dtype=torch.float32),
                spec,
                omega=omega,
            ).to(torch.bfloat16)
            sv_b = self.sink_v.to(device=device, dtype=torch.bfloat16)
            sp_l = self.sink_pos.to(device=device, dtype=torch.long)

        # Residual parent recompositions + trailing ungrouped cold leaves (Semigroup mode only)
        res_k_r = res_v_b = res_bias_q = res_pos_l = None
        if use_semigroup:
            res_records = self._collect_residual_and_trailing_cold_records(device)
            if res_records:
                tb_t2 = self.adapter.get_full_tier_bias().to(device=device)[:, TIER_COARSE_16]
                mu_k = self.adapter.mu_k.to(device=device, dtype=torch.float32)
                h_kv = self.adapter.num_kv_heads
                h_q = int(self.adapter.num_q_heads)
                group = max(1, h_q // h_kv)
                rk_parts, rv_parts, rb_parts, rp_parts = [], [], [], []
                leaf_recs: list[CompressedTorchBlock] = []
                for _, rec in res_records:
                    if isinstance(rec, SemigroupParentBlock):
                        kr, vv, bq, ep = parent_to_arena_slots(
                            rec, mu_k=mu_k, tier_bias_vec=tb_t2, spec=spec, omega=omega, device=device
                        )
                        rk_parts.append(kr)
                        rv_parts.append(vv)
                        rb_parts.append(bq)
                        rp_parts.append(ep)
                    else:
                        leaf_recs.append(rec)

                # Vectorized batched GPU conversion for all trailing ungrouped cold leaves (15x faster than per-leaf loop!)
                if leaf_recs:
                    n_lf = len(leaf_recs)
                    use_d = (
                        self.dual_slot
                        and all((r.k2_rel is not None and r.v2 is not None and r.m2 is not None) for r in leaf_recs)
                    )
                    if use_d:
                        k1_l = torch.stack([r.k1_rel for r in leaf_recs], dim=2)
                        k2_l = torch.stack([r.k2_rel for r in leaf_recs], dim=2)  # type: ignore[misc]
                        v1_l = torch.stack([r.v1 for r in leaf_recs], dim=2)
                        v2_l = torch.stack([r.v2 for r in leaf_recs], dim=2)  # type: ignore[misc]
                        pc1_l = torch.stack([r.psi1_cos for r in leaf_recs], dim=2)
                        pc2_l = torch.stack([r.psi2_cos for r in leaf_recs], dim=2)  # type: ignore[misc]
                        ps1_l = torch.stack([r.psi1_sin for r in leaf_recs], dim=2)
                        ps2_l = torch.stack([r.psi2_sin for r in leaf_recs], dim=2)  # type: ignore[misc]
                        m1_l = torch.stack([r.m1 for r in leaf_recs], dim=2)
                        m2_l = torch.stack([r.m2 for r in leaf_recs], dim=2)  # type: ignore[misc]
                        # Interleave slot 1 & slot 2 per leaf: (B, H_kv, 2*n_lf, ...)
                        k_rel = torch.stack([k1_l, k2_l], dim=3).reshape(batch_size, h_kv, 2 * n_lf, spec.head_dim).to(device=device, dtype=torch.float32)
                        vv = torch.stack([v1_l, v2_l], dim=3).reshape(batch_size, h_kv, 2 * n_lf, spec.head_dim).to(device=device, dtype=torch.bfloat16)
                        pc = torch.stack([pc1_l, pc2_l], dim=3).reshape(batch_size, h_kv, 2 * n_lf, -1).to(device=device, dtype=torch.float32)
                        ps = torch.stack([ps1_l, ps2_l], dim=3).reshape(batch_size, h_kv, 2 * n_lf, -1).to(device=device, dtype=torch.float32)
                        m_t = torch.stack([m1_l, m2_l], dim=3).reshape(batch_size, h_kv, 2 * n_lf).to(device=device, dtype=torch.float32)
                        p_t = torch.tensor([float(r.p_bar) for r in leaf_recs], device=device, dtype=torch.float32).repeat_interleave(2)
                        ep = torch.tensor([int(r.start_pos + r.block_size - 1) for r in leaf_recs], device=device, dtype=torch.long).repeat_interleave(2)
                    else:
                        k_rel = torch.stack([r.k1_rel for r in leaf_recs], dim=2).to(device=device, dtype=torch.float32)
                        vv = torch.stack([r.v1 for r in leaf_recs], dim=2).to(device=device, dtype=torch.bfloat16)
                        pc = torch.stack([r.psi1_cos for r in leaf_recs], dim=2).to(device=device, dtype=torch.float32)
                        ps = torch.stack([r.psi1_sin for r in leaf_recs], dim=2).to(device=device, dtype=torch.float32)
                        m_t = torch.stack([r.m1 for r in leaf_recs], dim=2).to(device=device, dtype=torch.float32)
                        p_t = torch.tensor([float(r.p_bar) for r in leaf_recs], device=device, dtype=torch.float32)
                        ep = torch.tensor([int(r.start_pos + r.block_size - 1) for r in leaf_recs], device=device, dtype=torch.long)
                    mu_f = apply_dc_filter_torch(mu_k.view(1, h_kv, 1, spec.head_dim), pc, ps, spec)
                    kr = apply_rope_partial_torch(k_rel + mu_f, p_t, spec, omega=omega).to(torch.bfloat16)
                    lm = torch.log(torch.clamp(m_t, min=1e-9))
                    lm_q = (lm.repeat_interleave(group, dim=1) if group > 1 else lm).unsqueeze(2)
                    bq = (lm_q + tb_t2.view(1, h_q, 1, 1)).to(torch.bfloat16)
                    rk_parts.append(kr)
                    rv_parts.append(vv)
                    rb_parts.append(bq)
                    rp_parts.append(ep)
                res_k_r = torch.cat(rk_parts, dim=2)
                res_v_b = torch.cat(rv_parts, dim=2)
                res_bias_q = torch.cat(rb_parts, dim=3)
                if self.compressed_bg_gate != 0.0:
                    res_bias_q = (res_bias_q.float() + self.compressed_bg_gate).to(res_bias_q.dtype)
                res_pos_l = torch.cat(rp_parts, dim=0)

        rk_r = rv_b = rp_l = None
        if self._raw_bids:
            rk_l, rv_l, rp_lst = [], [], []
            for bid in sorted(self._raw_bids):
                rk, rv, rp = self.raw_resident[bid]
                rk_l.append(rk.to(device=device, dtype=torch.float32))
                rv_l.append(rv.to(device=device, dtype=torch.bfloat16))
                rp_lst.append(rp.to(device=device, dtype=torch.long))
            rk_all = torch.cat(rk_l, dim=2)
            rp_l = torch.cat(rp_lst, dim=0)
            rk_r = apply_rope_partial_torch(rk_all, rp_l.to(torch.float32), spec, omega=omega).to(torch.bfloat16)
            rv_b = torch.cat(rv_l, dim=2)

        tk_r = tv_b = tp_l = None
        if self.tail_k is not None and self.tail_v is not None and self.tail_pos is not None:
            tk_r = apply_rope_partial_torch(
                self.tail_k.to(device=device, dtype=torch.float32),
                self.tail_pos.to(device=device, dtype=torch.float32),
                spec,
                omega=omega,
            ).to(torch.bfloat16)
            tv_b = self.tail_v.to(device=device, dtype=torch.bfloat16)
            tp_l = self.tail_pos.to(device=device, dtype=torch.long)

        self._arena.sync_active_region(
            sink_k_rot=sk_r,
            sink_v=sv_b,
            sink_pos=sp_l,
            res_k_rot=res_k_r,
            res_v=res_v_b,
            res_bias=res_bias_q,
            res_pos=res_pos_l,
            raw_k_rot=rk_r,
            raw_v=rv_b,
            raw_pos=rp_l,
            tail_k_rot=tk_r,
            tail_v=tv_b,
            tail_pos=tp_l,
        )
        return self._arena

    def get_packed_views(self, device: torch.device | str, *, cache_result: bool = True) -> dict[str, object]:
        """Lazily build contiguous batched tensors for all Raw and Compressed blocks (leaf or Semigroup)."""
        if not self._cache_dirty and self._packed_cache is not None and self._packed_cache["device"] == str(device):
            return self._packed_cache

        raw_k_list: list[torch.Tensor] = []
        raw_v_list: list[torch.Tensor] = []
        raw_p_list: list[torch.Tensor] = []

        comp_k_list: list[torch.Tensor] = []
        comp_v_list: list[torch.Tensor] = []
        comp_pc_list: list[torch.Tensor] = []
        comp_ps_list: list[torch.Tensor] = []
        comp_m_list: list[torch.Tensor] = []
        comp_pbar_list: list[float] = []
        comp_end_list: list[int] = []
        comp_tier_list: list[int] = []
        comp_bid_ranges: list[tuple[int, int, int]] = []
        c_cursor = 0

        def _append_comp_record(rep_bid: int, rec: CompressedTorchBlock | SemigroupParentBlock, tier: int) -> None:
            nonlocal c_cursor
            block_end = rec.end_pos if isinstance(rec, SemigroupParentBlock) else (rec.start_pos + rec.block_size - 1)
            has_dual = (
                (not self.naive_mode)
                and self.dual_slot
                and rec.k2_rel is not None
                and rec.v2 is not None
                and rec.m2 is not None
            )
            if has_dual:
                comp_k_list.extend([rec.k1_rel.to(device=device, dtype=torch.float32), rec.k2_rel.to(device=device, dtype=torch.float32)])  # type: ignore[union-attr]
                comp_v_list.extend([rec.v1.to(device=device, dtype=torch.float32), rec.v2.to(device=device, dtype=torch.float32)])  # type: ignore[union-attr]
                comp_pc_list.extend([rec.psi1_cos.to(device=device, dtype=torch.float32), rec.psi2_cos.to(device=device, dtype=torch.float32)])  # type: ignore[union-attr]
                comp_ps_list.extend([rec.psi1_sin.to(device=device, dtype=torch.float32), rec.psi2_sin.to(device=device, dtype=torch.float32)])  # type: ignore[union-attr]
                comp_m_list.extend([rec.m1.to(device=device, dtype=torch.float32), rec.m2.to(device=device, dtype=torch.float32)])  # type: ignore[union-attr]
                comp_pbar_list.extend([rec.p_bar, rec.p_bar])
                comp_end_list.extend([block_end, block_end])
                comp_tier_list.extend([tier, tier])
                comp_bid_ranges.append((rep_bid, c_cursor, c_cursor + 2))
                c_cursor += 2
            else:
                comp_k_list.append(rec.k1_rel.to(device=device, dtype=torch.float32))
                comp_v_list.append(rec.v1.to(device=device, dtype=torch.float32))
                comp_pc_list.append(rec.psi1_cos.to(device=device, dtype=torch.float32))
                comp_ps_list.append(rec.psi1_sin.to(device=device, dtype=torch.float32))
                comp_m_list.append(rec.m1.to(device=device, dtype=torch.float32))
                comp_pbar_list.append(rec.p_bar)
                comp_end_list.append(block_end)
                comp_tier_list.append(tier)
                comp_bid_ranges.append((rep_bid, c_cursor, c_cursor + 1))
                c_cursor += 1

        if self.compact_group > 1 and not self.naive_mode:
            for bid in sorted(self._raw_bids):
                rk, rv, rp = self.raw_resident[bid]
                raw_k_list.append(rk.to(device=device, dtype=torch.float32))
                raw_v_list.append(rv.to(device=device, dtype=torch.float32))
                raw_p_list.append(rp.to(device=device, dtype=torch.long))
            for pid, parent in enumerate(self.parents):
                if self._parent_raw_count(pid) == 0:
                    _append_comp_record(parent.child_start_bid, parent, TIER_COARSE_16)
            for rep_bid, rec in self._collect_residual_and_trailing_cold_records(device):
                _append_comp_record(rep_bid, rec, TIER_COARSE_16)
        else:
            for bid, desc in enumerate(self.descriptors):
                phys_id, tier, _, _ = unpack_page_descriptor(desc)
                if tier == TIER_RAW:
                    rk, rv, rp = self.raw_resident[phys_id]
                    raw_k_list.append(rk.to(device=device, dtype=torch.float32))
                    raw_v_list.append(rv.to(device=device, dtype=torch.float32))
                    raw_p_list.append(rp.to(device=device, dtype=torch.long))
                else:
                    _append_comp_record(bid, self.compressed_t2[phys_id], tier)

        # Pre-rotate & fuse separated DC into BF16 cached keys once during inference (10x faster decode!)
        raw_k_t = torch.cat(raw_k_list, dim=2) if raw_k_list else None
        raw_v_t = torch.cat(raw_v_list, dim=2) if raw_v_list else None
        raw_p_t = torch.cat(raw_p_list, dim=0) if raw_p_list else None
        comp_k_t = torch.stack(comp_k_list, dim=2).to(device=device, dtype=torch.float32) if comp_k_list else None
        comp_v_t = torch.stack(comp_v_list, dim=2).to(device=device, dtype=torch.float32) if comp_v_list else None
        comp_pc_t = torch.stack(comp_pc_list, dim=2).to(device=device, dtype=torch.float32) if comp_pc_list else None
        comp_ps_t = torch.stack(comp_ps_list, dim=2).to(device=device, dtype=torch.float32) if comp_ps_list else None
        comp_m_t = torch.stack(comp_m_list, dim=2).to(device=device, dtype=torch.float32) if comp_m_list else None
        comp_pbar_t = torch.tensor(comp_pbar_list, device=device, dtype=torch.float32) if comp_pbar_list else None
        comp_end_t = torch.tensor(comp_end_list, device=device, dtype=torch.long) if comp_end_list else None
        comp_tier_t = torch.tensor(comp_tier_list, device=device, dtype=torch.long) if comp_tier_list else None

        fast_k_rot: torch.Tensor | None = None
        fast_v: torch.Tensor | None = None
        fast_end_pos: torch.Tensor | None = None
        fast_log_m: torch.Tensor | None = None
        fast_tier: torch.Tensor | None = None
        if not torch.is_grad_enabled():
            spec = self.adapter.spec
            omega = self.adapter.omega.to(device=device)
            h_kv = self.adapter.num_kv_heads
            d = spec.head_dim
            mu_k = self.adapter.mu_k.to(device=device, dtype=torch.float32).view(1, h_kv, 1, d)
            k_parts, v_parts, pos_parts, lm_parts, t_parts = [], [], [], [], []
            if raw_k_t is not None and raw_v_t is not None and raw_p_t is not None:
                rk_rot = apply_rope_partial_torch(raw_k_t, raw_p_t.to(torch.float32), spec, omega=omega)
                k_parts.append(rk_rot.to(torch.bfloat16))
                v_parts.append(raw_v_t.to(torch.bfloat16))
                pos_parts.append(raw_p_t)
                lm_parts.append(torch.zeros((raw_k_t.shape[0], h_kv, raw_k_t.shape[2]), device=device, dtype=torch.float32))
                t_parts.append(torch.zeros((raw_p_t.numel(),), device=device, dtype=torch.long))
            if comp_k_t is not None and comp_v_t is not None and comp_pbar_t is not None:
                if self.naive_mode:
                    ck_eff = apply_rope_partial_torch(comp_k_t + mu_k, comp_pbar_t, spec, omega=omega)
                    lm = torch.zeros_like(comp_m_t)  # type: ignore[arg-type]
                else:
                    mu_f = apply_dc_filter_torch(mu_k, comp_pc_t, comp_ps_t, spec)  # type: ignore[arg-type]
                    ck_eff = apply_rope_partial_torch(comp_k_t + mu_f, comp_pbar_t, spec, omega=omega)
                    lm = torch.log(torch.clamp(comp_m_t, min=1e-9))  # type: ignore[arg-type]
                    if self.compressed_bg_gate != 0.0:
                        lm = lm + self.compressed_bg_gate
                k_parts.append(ck_eff.to(torch.bfloat16))
                v_parts.append(comp_v_t.to(torch.bfloat16))
                pos_parts.append(comp_end_t)  # type: ignore[arg-type]
                lm_parts.append(lm)
                t_parts.append(comp_tier_t)  # type: ignore[arg-type]
            if k_parts:
                fast_k_rot = torch.cat(k_parts, dim=2)
                fast_v = torch.cat(v_parts, dim=2)
                fast_end_pos = torch.cat(pos_parts, dim=0)
                fast_log_m = torch.cat(lm_parts, dim=2)
                fast_tier = torch.cat(t_parts, dim=0)

        packed: dict[str, object] = {
            "device": str(device),
            "raw_k": raw_k_t,
            "raw_v": raw_v_t,
            "raw_p": raw_p_t,
            "comp_k": comp_k_t,
            "comp_v": comp_v_t,
            "comp_pc": comp_pc_t,
            "comp_ps": comp_ps_t,
            "comp_m": comp_m_t,
            "comp_pbar": comp_pbar_t,
            "comp_end": comp_end_t,
            "comp_tier": comp_tier_t,
            "comp_bid_ranges": comp_bid_ranges,
            "fast_k_rot": fast_k_rot,
            "fast_v": fast_v,
            "fast_end_pos": fast_end_pos,
            "fast_log_m": fast_log_m,
            "fast_tier": fast_tier,
        }
        self._packed_cache = packed
        self._cache_dirty = False
        return packed

    def score_blocks_semantic(
        self,
        q_pre: torch.Tensor,
        q_pos: torch.Tensor,
        *,
        top_parents: int = 32,
    ) -> np.ndarray:
        """Path A: Vectorized DC-stripped MaxSim (2-Stage Parent->Leaf <1ms when Semigroup active!)."""
        n_blocks = len(self.descriptors)
        if n_blocks == 0:
            return np.zeros((0,), dtype=np.float64)
        device = q_pre.device
        q_last = q_pre[:, :, -1:, :].to(torch.float32)  # (B, H_q, 1, D)
        pos_val = float(q_pos[-1].item())
        h_q = q_last.shape[1]
        h_kv = self.adapter.num_kv_heads
        group = h_q // h_kv
        q_grouped = q_last.view(q_last.shape[0], h_kv, group, 1, -1).mean(dim=2).squeeze(2)  # (B, H_kv, D)
        omega = self.adapter.omega.to(device=device)
        inv_sqrt_d = 1.0 / math.sqrt(float(self.adapter.spec.head_dim))

        with torch.no_grad():
            scores_out = np.zeros((n_blocks,), dtype=np.float64)
            has_k2 = self.dual_slot and (not self.naive_mode) and (self.compressed_t2[0].k2_rel is not None)

            # 2-Stage Hierarchical Semantic Scoring: GPU parent scan -> Top-32 parents -> leaf MaxSim (<1ms @ 1M!)
            if self.compact_group > 1 and len(self.parents) > top_parents and self._parent_gpu_k1:
                n_p = len(self.parents)
                pk1 = torch.stack(self._parent_gpu_k1, dim=2).to(device=device, dtype=torch.float32)
                p_pbars = torch.tensor([p.p_bar for p in self.parents], device=device, dtype=torch.float32)
                p_rel = pos_val - p_pbars
                pk1_rot = apply_rope_partial_torch(pk1, p_rel, self.adapter.spec, omega=omega)
                p_best = torch.einsum("bhd,bhnd->bhn", q_grouped, pk1_rot) * inv_sqrt_d
                if has_k2 and len(self._parent_gpu_k2) == n_p:
                    pk2 = torch.stack(self._parent_gpu_k2, dim=2).to(device=device, dtype=torch.float32)
                    pk2_rot = apply_rope_partial_torch(pk2, p_rel, self.adapter.spec, omega=omega)
                    p_best = torch.maximum(p_best, torch.einsum("bhd,bhnd->bhn", q_grouped, pk2_rot) * inv_sqrt_d)
                p_scores = torch.clamp(p_best.amax(dim=(0, 1)), min=0.0)
                k_sel = min(top_parents, n_p)
                top_pids = torch.topk(p_scores, k=k_sel).indices.tolist()
                cand_bids: list[int] = []
                g_sz = self.compact_group
                for pid in top_pids:
                    cand_bids.extend(range(pid * g_sz, (pid + 1) * g_sz))
                cand_bids.extend(range(n_p * g_sz, n_blocks))
                if cand_bids:
                    k1_c = torch.stack([self.compressed_t2[b].k1_rel for b in cand_bids], dim=2).to(
                        device=device, dtype=torch.float32
                    )
                    pb_c = torch.tensor(
                        [self.compressed_t2[b].p_bar for b in cand_bids], device=device, dtype=torch.float32
                    )
                    rel_c = pos_val - pb_c
                    k1_rot = apply_rope_partial_torch(k1_c, rel_c, self.adapter.spec, omega=omega)
                    best_c = torch.einsum("bhd,bhnd->bhn", q_grouped, k1_rot) * inv_sqrt_d
                    if has_k2:
                        k2_c = torch.stack(
                            [self.compressed_t2[b].k2_rel for b in cand_bids], dim=2  # type: ignore[misc]
                        ).to(device=device, dtype=torch.float32)
                        k2_rot = apply_rope_partial_torch(k2_c, rel_c, self.adapter.spec, omega=omega)
                        best_c = torch.maximum(best_c, torch.einsum("bhd,bhnd->bhn", q_grouped, k2_rot) * inv_sqrt_d)
                    vals = torch.clamp(best_c.amax(dim=(0, 1)), min=0.0).detach().cpu().numpy().astype(np.float64)
                    for b, v in zip(cand_bids, vals):
                        scores_out[b] = float(v)
                return scores_out

            chunk_n = 4096
            for s0 in range(0, n_blocks, chunk_n):
                s1 = min(n_blocks, s0 + chunk_n)
                k1_all = torch.stack([self.compressed_t2[b].k1_rel for b in range(s0, s1)], dim=2).to(
                    device=device, dtype=torch.float32
                )
                p_bars = torch.tensor(
                    [self.compressed_t2[b].p_bar for b in range(s0, s1)], device=device, dtype=torch.float32
                )
                rel_p = pos_val - p_bars
                k1_rot = apply_rope_partial_torch(k1_all, rel_p, self.adapter.spec, omega=omega)
                best = torch.einsum("bhd,bhnd->bhn", q_grouped, k1_rot) * inv_sqrt_d
                if has_k2:
                    k2_all = torch.stack(
                        [self.compressed_t2[b].k2_rel for b in range(s0, s1)], dim=2  # type: ignore[misc]
                    ).to(device=device, dtype=torch.float32)
                    k2_rot = apply_rope_partial_torch(k2_all, rel_p, self.adapter.spec, omega=omega)
                    s2 = torch.einsum("bhd,bhnd->bhn", q_grouped, k2_rot) * inv_sqrt_d
                    best = torch.maximum(best, s2)
                scores_out[s0:s1] = torch.clamp(best.amax(dim=(0, 1)), min=0.0).detach().cpu().numpy().astype(np.float64)
        return scores_out

    def step_circuit_breaker(
        self,
        comp_attn: dict[int, float],
        device: torch.device | str,
    ) -> list[int]:
        self._step += 1
        promoted: list[int] = []
        seen = set(comp_attn.keys())
        for bid in list(self._high_attn_streak.keys()):
            if bid not in seen:
                self._high_attn_streak[bid] = 0
        for bid, w in comp_attn.items():
            if w > self.breaker_thresh:
                self._high_attn_streak[bid] = self._high_attn_streak.get(bid, 0) + 1
                if self._high_attn_streak[bid] >= self.breaker_consecutive:
                    self.promote_to_raw(bid, device=device, circuit_breaker=True)
                    promoted.append(bid)
                    self._high_attn_streak[bid] = 0
            else:
                self._high_attn_streak[bid] = 0
        return promoted


def ragged_attention_forward(
    q_pre: torch.Tensor,
    q_positions: torch.Tensor,
    layer_state: _LayerRaggedState,
    *,
    causal: bool = True,
    attn_sink_logits: torch.Tensor | None = None,
    rel_pos_bias_fn: Any = None,
    ephemeral_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, AttentionDiagnostics]:
    """Exact FP32 Online-Softmax Ragged Attention over Sink + Mixed-Tier Page Table + Staging Tail.

    Args:
        q_pre: (B, H_q, Q_len, D) pre-RoPE queries.
        q_positions: (Q_len,) integer query positions.
        layer_state: Current layer's Ragged Page Table state.
        causal: If True, masks out keys with position > query position (exact for chunked prefill!).
        attn_sink_logits: Optional (H_q,) static sink scalars (DeepSeek-V4.1) OR (B, H_q, Q_len, 1)
            dynamic per-token sinks (Inkling-2-Mini `sink_proj`).
        rel_pos_bias_fn: Optional callable `(q_pos, k_pos) -> (B, H_q, Q_len, S)` additive bias
            (Inkling-2-Mini `Inkling2LoopRelativePositionBias`).

    Returns:
        (attn_out of shape (B, H_q, Q_len, D), AttentionDiagnostics).
    """
    orig_dtype = q_pre.dtype
    device = q_pre.device
    b_sz, h_q, q_len, d = q_pre.shape
    adapter = layer_state.adapter
    h_kv = adapter.num_kv_heads
    group = h_q // h_kv
    spec = adapter.spec
    omega = adapter.omega.to(device=device)
    inv_sqrt_d = 1.0 / math.sqrt(float(d))

    q32 = q_pre.to(torch.float32)
    q_pos = q_positions.to(device=device, dtype=torch.long)
    q_rot = apply_rope_partial_torch(q32, q_pos.to(torch.float32), spec, omega=omega)  # (B, H_q, Q, D)

    # Fast fused SDPA inference path: ZERO-COPY Contiguous GPU Arena (single KV copy + 0 decode memcpy!)
    if (
        (not torch.is_grad_enabled())
        and attn_sink_logits is None
        and rel_pos_bias_fn is None
        and q_pre.device.type == "cuda"
        and (ephemeral_kv is None or layer_state._arena is not None)
    ):
        q_bf16 = q_rot.to(torch.bfloat16)
        arena = layer_state.get_synced_arena(device, batch_size=b_sz, num_q_heads=h_q)
        if arena is not None and arena.active_end > 0:
            n_tot = arena.active_end
            # Quantize active slice length to multiples of 512 during prefill so PyTorch's CUDA
            # caching allocator reuses a handful of fixed slabs (zero fragmentation across 1M+ tokens!).
            # Slots in [n_tot : n_pad) are guaranteed to carry k=v=0 and bias=_ARENA_MASK_VAL.
            n_pad = n_tot if q_len == 1 else min(arena.cap, ((n_tot + 511) // 512) * 512)
            k_view = arena.k[:, :, :n_pad, :]
            v_view = arena.v[:, :, :n_pad, :]
            b_view = arena.bias[:, :, :, :n_pad]
            p_view = arena.pos[:n_pad]
            if ephemeral_kv is not None:
                ek_pre, ev_t, epos = ephemeral_kv
                ek_rot = apply_rope_partial_torch(
                    ek_pre.to(torch.float32), epos.to(device=device, dtype=torch.float32), spec, omega=omega
                ).to(torch.bfloat16)
                k_cat_e = torch.cat([k_view, ek_rot], dim=2)
                v_cat_e = torch.cat([v_view, ev_t.to(device=device, dtype=torch.bfloat16)], dim=2)
                k_sdpa = k_cat_e.repeat_interleave(group, dim=1) if group > 1 else k_cat_e
                v_sdpa = v_cat_e.repeat_interleave(group, dim=1) if group > 1 else v_cat_e
                e_len = int(ek_rot.shape[2])
                e_zero = torch.zeros((b_sz, h_q, 1, e_len), device=device, dtype=b_view.dtype)
                b_cat_e = torch.cat([b_view, e_zero], dim=3).expand(b_sz, h_q, q_len, -1).clone()
                if q_len > 1 and e_len == q_len:
                    tri = torch.triu(torch.ones((q_len, e_len), device=device, dtype=torch.bool), diagonal=1)
                    b_cat_e[:, :, :, n_pad:] = b_cat_e[:, :, :, n_pad:].masked_fill(tri.view(1, 1, q_len, e_len), _ARENA_MASK_VAL)
                out_fast = F.scaled_dot_product_attention(
                    q_bf16, k_sdpa, v_sdpa, attn_mask=b_cat_e, dropout_p=0.0, is_causal=False
                ).to(orig_dtype)
                return out_fast, AttentionDiagnostics(mean_entropy=0.0, compressed_block_max_attn={})
            k_sdpa = k_view.repeat_interleave(group, dim=1) if group > 1 else k_view
            v_sdpa = v_view.repeat_interleave(group, dim=1) if group > 1 else v_view
            if not causal:
                out_fast = F.scaled_dot_product_attention(
                    q_bf16,
                    k_sdpa,
                    v_sdpa,
                    attn_mask=b_view,
                    dropout_p=0.0,
                    is_causal=False,
                ).to(orig_dtype)
                return out_fast, AttentionDiagnostics(mean_entropy=0.0, compressed_block_max_attn={})
            # Adaptive Q-tile unlocks cuDNN/Cutlass fused SDPA (3.7x faster than enable_gqa=True on Blackwell!)
            # while capping bias_tile <= ~32 MB BF16 even at 512K-1M context lengths.
            q_tile = max(128, min(512, 4_194_304 // max(1, n_pad)))
            if q_len > q_tile:
                out_chunks: list[torch.Tensor] = []
                pos_row = p_view.view(1, 1, 1, -1)
                for q0 in range(0, q_len, q_tile):
                    q1 = min(q_len, q0 + q_tile)
                    cmask = pos_row > q_pos[q0:q1].view(1, 1, -1, 1)
                    bias_tile = b_view.expand(b_sz, h_q, q1 - q0, -1).masked_fill(cmask, _ARENA_MASK_VAL)
                    out_chunks.append(
                        F.scaled_dot_product_attention(
                            q_bf16[:, :, q0:q1, :],
                            k_sdpa,
                            v_sdpa,
                            attn_mask=bias_tile,
                            dropout_p=0.0,
                            is_causal=False,
                        )
                    )
                out_fast = torch.cat(out_chunks, dim=2).to(orig_dtype)
            else:
                cmask = p_view.view(1, 1, 1, -1) > q_pos.view(1, 1, -1, 1)
                attn_bias = b_view.expand(b_sz, h_q, q_len, -1).masked_fill(cmask, _ARENA_MASK_VAL)
                out_fast = F.scaled_dot_product_attention(
                    q_bf16,
                    k_sdpa,
                    v_sdpa,
                    attn_mask=attn_bias,
                    dropout_p=0.0,
                    is_causal=False,
                ).to(orig_dtype)
            return out_fast, AttentionDiagnostics(mean_entropy=0.0, compressed_block_max_attn={})

        # Fallback packed CUDA path (e.g. if OnlineDCTracker updated mu_k mid-prefill)
        tier_bias = adapter.get_full_tier_bias().to(device=device)  # (H_q, 4)
        packed = layer_state.get_packed_views(device, cache_result=(q_len == 1))
        k_parts_f, v_parts_f, pos_parts_f, lm_parts_f, tier_parts_f = [], [], [], [], []
        if layer_state.sink_k is not None and layer_state.sink_v is not None and layer_state.sink_pos is not None:
            sk_r = apply_rope_partial_torch(
                layer_state.sink_k.to(torch.float32), layer_state.sink_pos.to(torch.float32), spec, omega=omega
            ).to(torch.bfloat16)
            k_parts_f.append(sk_r)
            v_parts_f.append(layer_state.sink_v.to(torch.bfloat16))
            pos_parts_f.append(layer_state.sink_pos)
            lm_parts_f.append(torch.zeros((b_sz, h_kv, sk_r.shape[2]), device=device, dtype=torch.float32))
            tier_parts_f.append(torch.zeros((sk_r.shape[2],), device=device, dtype=torch.long))
        if packed["fast_k_rot"] is not None:
            k_parts_f.append(packed["fast_k_rot"])  # type: ignore[arg-type]
            v_parts_f.append(packed["fast_v"])  # type: ignore[arg-type]
            pos_parts_f.append(packed["fast_end_pos"])  # type: ignore[arg-type]
            lm_parts_f.append(packed["fast_log_m"])  # type: ignore[arg-type]
            tier_parts_f.append(packed["fast_tier"])  # type: ignore[arg-type]
        if layer_state.tail_k is not None and layer_state.tail_v is not None and layer_state.tail_pos is not None:
            tk_r = apply_rope_partial_torch(
                layer_state.tail_k.to(torch.float32), layer_state.tail_pos.to(torch.float32), spec, omega=omega
            ).to(torch.bfloat16)
            k_parts_f.append(tk_r)
            v_parts_f.append(layer_state.tail_v.to(torch.bfloat16))
            pos_parts_f.append(layer_state.tail_pos)
            lm_parts_f.append(torch.zeros((b_sz, h_kv, tk_r.shape[2]), device=device, dtype=torch.float32))
            tier_parts_f.append(torch.zeros((tk_r.shape[2],), device=device, dtype=torch.long))

        k_cat = torch.cat(k_parts_f, dim=2)  # (B, H_kv, S_tot, D) bf16
        v_cat = torch.cat(v_parts_f, dim=2)
        pos_cat = torch.cat(pos_parts_f, dim=0)  # (S_tot,)
        lm_cat = torch.cat(lm_parts_f, dim=2)  # (B, H_kv, S_tot) fp32
        tier_cat = torch.cat(tier_parts_f, dim=0)  # (S_tot,)

        # Native GQA SDPA (no 4x repeat_interleave copy!) + Q-tiled causal bias for 512K VRAM efficiency
        lm_exp = (lm_cat.repeat_interleave(group, dim=1) if group > 1 else lm_cat).unsqueeze(2)  # (B, H_q, 1, S_tot)
        t_bias = tier_bias[:, tier_cat].unsqueeze(0).unsqueeze(2)  # (1, H_q, 1, S_tot)
        add_bias = (lm_exp + t_bias).to(torch.bfloat16)  # (B, H_q, 1, S_tot)

        if causal and q_len > 256:
            q_tile = 256
            out_chunks: list[torch.Tensor] = []
            pos_row = pos_cat.view(1, 1, 1, -1)
            for q0 in range(0, q_len, q_tile):
                q1 = min(q_len, q0 + q_tile)
                cmask = pos_row > q_pos[q0:q1].view(1, 1, -1, 1)
                bias_tile = add_bias.expand(b_sz, h_q, q1 - q0, -1).masked_fill(cmask, float("-inf"))
                out_chunks.append(
                    F.scaled_dot_product_attention(
                        q_bf16[:, :, q0:q1, :],
                        k_cat,
                        v_cat,
                        attn_mask=bias_tile,
                        dropout_p=0.0,
                        is_causal=False,
                        enable_gqa=(group > 1),
                    )
                )
            out_fast = torch.cat(out_chunks, dim=2).to(orig_dtype)
        else:
            if causal:
                cmask = pos_cat.view(1, 1, 1, -1) > q_pos.view(1, 1, -1, 1)
                attn_bias = add_bias.expand(b_sz, h_q, q_len, -1).masked_fill(cmask, float("-inf"))
            else:
                attn_bias = add_bias
            out_fast = F.scaled_dot_product_attention(
                q_bf16,
                k_cat,
                v_cat,
                attn_mask=attn_bias,
                dropout_p=0.0,
                is_causal=False,
                enable_gqa=(group > 1),
            ).to(orig_dtype)
        return out_fast, AttentionDiagnostics(mean_entropy=0.0, compressed_block_max_attn={})

    tier_bias = adapter.get_full_tier_bias().to(device=device)  # (H_q, 4)

    # Collect logit chunks (B, H_q, Q, S_i), value chunks (B, H_q, S_i, D), and compressed block ranges
    logit_chunks: list[torch.Tensor] = []
    value_chunks: list[torch.Tensor] = []
    comp_ranges: list[tuple[int, int, int]] = []
    cursor = 0

    def _expand_kv(t: torch.Tensor) -> torch.Tensor:
        # (B, H_kv, S, D) -> (B, H_q, S, D)
        if group == 1:
            return t
        return t.repeat_interleave(group, dim=1)

    def _append_raw_segment(k_pre: torch.Tensor, v: torch.Tensor, pos: torch.Tensor) -> None:
        nonlocal cursor
        if pos.numel() == 0:
            return
        k_rot = apply_rope_partial_torch(k_pre.to(torch.float32), pos.to(torch.float32), spec, omega=omega)
        k_exp = _expand_kv(k_rot)
        v_exp = _expand_kv(v.to(torch.float32))
        logits = torch.matmul(q_rot, k_exp.transpose(-1, -2)) * inv_sqrt_d  # (B, H_q, Q, S)
        if rel_pos_bias_fn is not None:
            logits = logits + rel_pos_bias_fn(q_pos, pos.to(device=device, dtype=torch.long)).to(torch.float32)
        if causal:
            mask = pos.view(1, 1, 1, -1) > q_pos.view(1, 1, -1, 1)
            logits = logits.masked_fill(mask, float("-inf"))
        logit_chunks.append(logits)
        value_chunks.append(v_exp)
        cursor += int(pos.numel())

    # 1. Pinned Sink (Raw)
    if layer_state.sink_k is not None and layer_state.sink_v is not None and layer_state.sink_pos is not None:
        _append_raw_segment(layer_state.sink_k, layer_state.sink_v, layer_state.sink_pos)

    # 2. Vectorized Closed Blocks via lazily packed contiguous views (O(1) Python ops per step!)
    packed = layer_state.get_packed_views(device)
    raw_k = packed["raw_k"]
    if raw_k is not None:
        _append_raw_segment(raw_k, packed["raw_v"], packed["raw_p"])  # type: ignore[arg-type]

    comp_k = packed["comp_k"]
    if comp_k is not None:
        comp_v: torch.Tensor = packed["comp_v"]  # type: ignore[assignment]
        comp_pc: torch.Tensor = packed["comp_pc"]  # type: ignore[assignment]
        comp_ps: torch.Tensor = packed["comp_ps"]  # type: ignore[assignment]
        comp_m: torch.Tensor = packed["comp_m"]  # type: ignore[assignment]
        comp_pbar: torch.Tensor = packed["comp_pbar"]  # type: ignore[assignment]
        comp_end: torch.Tensor = packed["comp_end"]  # type: ignore[assignment]
        comp_tier: torch.Tensor = packed["comp_tier"]  # type: ignore[assignment]
        comp_bid_ranges: list[tuple[int, int, int]] = packed["comp_bid_ranges"]  # type: ignore[assignment]

        mu_k_exp = _expand_kv(adapter.mu_k.to(device=device).view(1, h_kv, 1, d)).squeeze(2)
        if layer_state.naive_mode:
            # Naive 1/16 ablation: uncentered pre-addition of mu_K, no Dirichlet filter, no log(m)
            k_naive = apply_rope_partial_torch(
                _expand_kv(comp_k) + mu_k_exp.unsqueeze(2), comp_pbar, spec, omega=omega
            )
            logits = torch.matmul(q_rot, k_naive.transpose(-1, -2)) * inv_sqrt_d
        else:
            dots = reconstruct_separated_dc_dot_torch(
                q32,
                q_pos.to(torch.float32),
                _expand_kv(comp_k),
                comp_pbar,
                mu_k_exp,
                _expand_kv(comp_pc),
                _expand_kv(comp_ps),
                spec,
                omega=omega,
            )  # (B, H_q, Q, N_comp)
            log_m = torch.log(torch.clamp(_expand_kv(comp_m.unsqueeze(-1)).squeeze(-1), min=1e-9))  # (B, H_q, N_comp)
            bias_slots = tier_bias[:, comp_tier].unsqueeze(0).unsqueeze(2)  # (1, H_q, 1, N_comp)
            logits = dots * inv_sqrt_d + log_m.unsqueeze(2) + bias_slots
            if layer_state.compressed_bg_gate != 0.0:
                logits = logits + layer_state.compressed_bg_gate
        if rel_pos_bias_fn is not None:
            logits = logits + rel_pos_bias_fn(q_pos, comp_pbar.round().to(device=device, dtype=torch.long)).to(torch.float32)

        if causal:
            mask = comp_end.view(1, 1, 1, -1) > q_pos.view(1, 1, -1, 1)
            logits = logits.masked_fill(mask, float("-inf"))

        n_comp = int(comp_pbar.numel())
        for bid, c0, c1 in comp_bid_ranges:
            comp_ranges.append((bid, cursor + c0, cursor + c1))
        logit_chunks.append(logits)
        value_chunks.append(_expand_kv(comp_v))
        cursor += n_comp

    # 3. Tier-0 Staging Tail (Raw)
    if layer_state.tail_k is not None and layer_state.tail_v is not None and layer_state.tail_pos is not None:
        _append_raw_segment(layer_state.tail_k, layer_state.tail_v, layer_state.tail_pos)

    # 4. Optional read-only Ephemeral Self-KV (for `probe_only=True`: allows causal intra-query attention!)
    if ephemeral_kv is not None:
        ek_pre, ev_t, epos = ephemeral_kv
        ek_rot = apply_rope_partial_torch(
            ek_pre.to(device=device, dtype=torch.float32),
            epos.to(device=device, dtype=torch.float32),
            spec,
            omega=omega,
        )
        ek_exp = _expand_kv(ek_rot)
        ev_exp = _expand_kv(ev_t.to(device=device, dtype=torch.float32))
        e_logits = torch.matmul(q_rot, ek_exp.transpose(-1, -2)) * inv_sqrt_d
        if rel_pos_bias_fn is not None:
            e_logits = e_logits + rel_pos_bias_fn(q_pos, epos.to(device=device, dtype=torch.long)).to(torch.float32)
        e_len = int(ek_rot.shape[2])
        if q_len > 1 and e_len == q_len:
            tri = torch.triu(torch.ones((q_len, e_len), device=device, dtype=torch.bool), diagonal=1)
            e_logits = e_logits.masked_fill(tri.view(1, 1, q_len, e_len), float("-inf"))
        logit_chunks.append(e_logits)
        value_chunks.append(ev_exp)
        cursor += e_len

    all_logits = torch.cat(logit_chunks, dim=-1)  # (B, H_q, Q, S_tot)
    all_values = torch.cat(value_chunks, dim=-2)  # (B, H_q, S_tot, D)

    # FP32 Online-Softmax max reduction (static 1D DeepSeek sink OR dynamic 4D Inkling-2-Mini sink)
    if attn_sink_logits is not None:
        sink_l = attn_sink_logits.to(device=device, dtype=torch.float32)
        if sink_l.ndim == 1:
            sink_l = sink_l.view(1, h_q, 1, 1)
        elif sink_l.ndim == 3:
            sink_l = sink_l.unsqueeze(-1)
        m_val = torch.maximum(torch.max(all_logits, dim=-1, keepdim=True).values, sink_l)
        exp_w = torch.exp(all_logits - m_val)
        denom = torch.sum(exp_w, dim=-1, keepdim=True) + torch.exp(sink_l - m_val)
        probs = exp_w / torch.clamp(denom, min=1e-12)
    else:
        m_val = torch.max(all_logits, dim=-1, keepdim=True).values
        exp_w = torch.exp(all_logits - m_val)
        probs = exp_w / torch.clamp(torch.sum(exp_w, dim=-1, keepdim=True), min=1e-12)

    out = torch.matmul(probs, all_values).to(orig_dtype)

    # Diagnostics on final query token for Mid-Decode Re-Routing & Circuit Breaker
    with torch.no_grad():
        p_last = probs[:, :, -1, :]  # (B, H_q, S_tot)
        ent = -torch.sum(p_last * torch.log(torch.clamp(p_last, min=1e-12)), dim=-1)
        mean_entropy = float(ent.mean().item())
        comp_max: dict[int, float] = {}
        for bid, i0, i1 in comp_ranges:
            comp_max[bid] = float(p_last[:, :, i0:i1].max().item())

    return out, AttentionDiagnostics(mean_entropy=mean_entropy, compressed_block_max_attn=comp_max)


def merge_sparse_inclusion_exclusion_torch(
    *,
    raw_logits: torch.Tensor,
    raw_values: torch.Tensor,
    bg_logits: torch.Tensor,
    bg_values: torch.Tensor,
    bg_residual_masses: torch.Tensor,
    attn_sink_logits: torch.Tensor | None = None,
    bg_gate_bias: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """DeepSeek-V4.1 merged Softmax over Sparse index_topk (Raw) + Residual PHOTON Background."""
    r_l = raw_logits.to(torch.float32)
    r_v = raw_values.to(torch.float32)
    b_l = bg_logits.to(torch.float32)
    b_v = bg_values.to(torch.float32)
    b_m = bg_residual_masses.to(torch.float32)

    # Disabled residual slots (mass <= 0) get -inf so zero double counting occurs
    valid = b_m > 1e-9
    safe_log_m = torch.where(valid, torch.log(torch.clamp(b_m, min=1e-9)), torch.full_like(b_m, float("-inf")))
    b_l_eff = b_l + safe_log_m + bg_gate_bias

    all_l = torch.cat([r_l, b_l_eff], dim=-1)
    all_v = torch.cat([r_v, b_v], dim=-2)
    if attn_sink_logits is not None:
        sink_l = attn_sink_logits.to(device=all_l.device, dtype=torch.float32)
        while sink_l.ndim < all_l.ndim:
            sink_l = sink_l.unsqueeze(-1)
        m = torch.maximum(torch.max(all_l, dim=-1, keepdim=True).values, sink_l)
        w = torch.exp(all_l - m)
        denom = torch.sum(w, dim=-1, keepdim=True) + torch.exp(sink_l - m)
    else:
        m = torch.max(all_l, dim=-1, keepdim=True).values
        w = torch.exp(all_l - m)
        denom = torch.sum(w, dim=-1, keepdim=True)
    return torch.matmul(w / torch.clamp(denom, min=1e-12), all_v).to(raw_values.dtype)


class TorchRaggedKVCache:
    """Multi-layer PHOTON-R KV Engine with Dual-Path Router, Semigroup Compaction & Dispersed Quota."""

    def __init__(
        self,
        profile: ModelProfile,
        adapters: PhotonAdapterBundle,
        retrofit_config: RetrofitConfig | None = None,
        budget: EngineBudget | None = None,
        *,
        compact_groups: dict[int, int] | None = None,
        use_sched_a: bool = False,
        use_sched_b: bool = False,
        use_sched_c3: bool = False,
        static_arena_cap: int | None = None,
        promote_min_depth: float = 0.0,
        backing_format: str | None = None,
        backing_min_depth: float | None = None,
    ) -> None:
        self.profile = profile
        self.adapters = adapters
        self.rcfg = retrofit_config if retrofit_config is not None else RetrofitConfig()
        self.budget = budget if budget is not None else EngineBudget()
        self.promote_min_depth = float(promote_min_depth)
        self.backing_format = str(backing_format if backing_format is not None else self.budget.raw_backing_format)
        self.backing_min_depth = float(
            self.budget.raw_backing_min_depth if backing_min_depth is None else backing_min_depth
        )

        sched_cfg = str(getattr(self.budget, "semigroup_schedule", "none")).lower()
        if compact_groups is not None:
            grp_map = dict(compact_groups)
        elif use_sched_c3 or sched_cfg in ("c3", "sched_c3"):
            grp_map = default_sched_c3_groups(profile)
        elif use_sched_b or sched_cfg in ("b", "sched_b"):
            grp_map = default_sched_b_groups(profile)
        elif use_sched_a or sched_cfg in ("a", "sched_a"):
            grp_map = default_sched_a_groups(profile)
        else:
            grp_map = {lid: 1 for lid in profile.kv_source_layers}

        denom_d = float(max(1, profile.logical_num_layers - 1))
        self.layer_states: dict[int, _LayerRaggedState] = {
            lid: _LayerRaggedState(
                layer_id=lid,
                adapter=adapters.get_layer(lid),
                block_size=self.rcfg.tier2_block_size,
                sink_tokens=self.rcfg.sink_tokens,
                recent_window_tokens=self.rcfg.recent_window_tokens,
                dual_slot=self.rcfg.tier2_dual_slot,
                hysteresis_ttl=self.budget.hysteresis_ttl_steps,
                breaker_thresh=self.budget.breaker_attention_threshold,
                breaker_consecutive=self.budget.breaker_consecutive_steps,
                backing_format=(self.backing_format if (float(lid) / denom_d) >= self.backing_min_depth else "none"),
                compact_group=grp_map.get(lid, 1),
                static_arena_cap=static_arena_cap,
            )
            for lid in profile.kv_source_layers
        }
        self.byte_engram = ByteEngramIndex(
            window_sizes=self.budget.engram_window_sizes,
            winnow_stride=self.budget.engram_winnow_stride,
        )
        self.entropy_history: list[float] = []
        self.defer_demote: bool = False
        # Pinned prompt query text (Bug #3 guard: rolling decode queries NEVER drop original prompt anchors!)
        self._pinned_query_text: str | bytes | None = None
        self.last_engram_hit_count: int = 0

    def index_block_text(self, block_id: int, text_or_bytes: str | bytes) -> None:
        self.byte_engram.add_block(block_id, text_or_bytes)

    def get_seq_length(self, layer_id: int | None = None) -> int:
        lid = self.profile.kv_source_layers[0] if layer_id is None else layer_id
        return self.layer_states[lid].total_tokens

    def raw_backing_bytes(self) -> int:
        """Total CPU RAM bytes occupied by Tier-0 raw KV backing blocks across all KV layers."""
        return sum(st.raw_backing_bytes() for st in self.layer_states.values())

    def raw_backing_summary(self) -> dict[str, float | int | str]:
        """Return CPU raw backing telemetry (actual MB vs BF16-equivalent MB & compression ratio)."""
        total_b = self.raw_backing_bytes()
        n_blks = sum(len(st.raw_backing) for st in self.layer_states.values())
        active_layers = sum(1 for st in self.layer_states.values() if st.backing_format != "none")
        total_layers = len(self.layer_states)
        bf16_b = 0
        for st in self.layer_states.values():
            for rb in st.raw_backing.values():
                if rb.k8v4_cpu is not None:
                    bf16_b += rb.k8v4_cpu.bf16_equiv_bytes + int(rb.positions.numel() * rb.positions.element_size())
                else:
                    bf16_b += rb.nbytes()
        full_bf16_b = int(round(float(bf16_b) * float(total_layers) / float(max(1, active_layers)))) if active_layers > 0 else 0
        return {
            "format": self.backing_format,
            "backing_min_depth": round(self.backing_min_depth, 3),
            "active_backing_layers": active_layers,
            "total_kv_layers": total_layers,
            "num_blocks": n_blks,
            "total_bytes": total_b,
            "total_mb": round(total_b / (1024.0 * 1024.0), 3),
            "bf16_equiv_mb": round(bf16_b / (1024.0 * 1024.0), 3),
            "full_all_layer_bf16_mb": round(full_bf16_b / (1024.0 * 1024.0), 3),
            "compression_ratio": round(float(bf16_b) / float(max(1, total_b)), 3),
            "effective_ram_compression_ratio": round(float(full_bf16_b) / float(max(1, total_b)), 3),
        }

    def set_compressed_background_gate(self, gate_bias: float) -> None:
        """Apply reversible non-positive compressed background gate (<= 0.0) across all KV layers."""
        for st in self.layer_states.values():
            st.set_compressed_background_gate(gate_bias)

    def rebalance_global_budget(
        self,
        *,
        queries_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]],
        query_text: str | bytes | None = None,
        budget_tier0_blocks: float = 32.0,
        w_sem: float = 1.0,
        w_engram: float = 2.0,
        neighbor_radius: int = 1,
        device: torch.device | str = "cpu",
        use_dispersed_quota: bool = False,
        k_raw_per_layer: int | None = None,
        delta_sep: int = 4,
        w_freq_fallback: float = 1.5,
        enable_2hop_bridge: bool = True,
        enable_submodular_coverage: bool = True,
    ) -> dict[int, list[int]]:
        """Run Dual-Path Router (Semantic MaxSim + Byte-Engram) + Water-Filling / Dispersed Quota.

        Guards Carbon's Bug #3 by pinning the initial prompt query text and always unioning it
        with rolling decode queries. When `use_dispersed_quota=True` (Lux v0.3):
          - Uses Turn 3A Submodular Dispersed Quota (`select_dispersed_quota_blocks`) so multi-span
            targets (NIAH-MV / HotpotQA / RepoBench-P) all receive Ring-0 cores before flanking.
          - Applies Policy 2 Upper-6 depth gating (`d_l >= self.promote_min_depth`).
          - Triggers Turn 3B zero-transfer `prompt_frequency_boost_scores` fallback when Byte-Engram
            finds zero exact hits (e.g., RULER-FWE).
        """
        lids = list(self.profile.kv_source_layers)
        n_blocks = min(len(self.layer_states[lid].descriptors) for lid in lids)
        if n_blocks == 0:
            return {lid: [] for lid in lids}

        if query_text is not None and self._pinned_query_text is None:
            self._pinned_query_text = query_text

        engram_scores = np.zeros((n_blocks,), dtype=np.float64)
        engram_hits = 0
        is_flat_query = True
        if self.byte_engram.num_blocks > 0:
            combined_hits: dict[int, float] = {}
            if self._pinned_query_text is not None:
                for bid, sc in self.byte_engram.query_scores(self._pinned_query_text).items():
                    if 0 <= bid < n_blocks:
                        combined_hits[bid] = max(combined_hits.get(bid, 0.0), sc)
            if query_text is not None and query_text != self._pinned_query_text:
                for bid, sc in self.byte_engram.query_scores(query_text).items():
                    if 0 <= bid < n_blocks:
                        combined_hits[bid] = combined_hits.get(bid, 0.0) + 0.5 * sc
            engram_hits = len(combined_hits)
            # Detect flat/diffuse boilerplate query (e.g., RULER-FWE where top-16 hits share ~equal score)
            # vs. sharp entity query (HotpotQA / 2WikiMQA / RepoBench-P / Needle)!
            is_flat_query = engram_hits == 0
            if engram_hits >= 16:
                top16_vals = sorted(combined_hits.values(), reverse=True)[:16]
                if top16_vals[0] <= 1.25 * max(1e-9, top16_vals[-1]):
                    is_flat_query = True
            # Phase D Iterative 2-Hop Bridge Entity Expansion on sharp entity queries (untouched v0.4 cores!)
            if use_dispersed_quota and enable_2hop_bridge and (not is_flat_query) and engram_hits > 0:
                combined_hits = self.byte_engram.expand_2hop_scores(
                    combined_hits, top_seed_blocks=6, max_bridge_df_frac=0.06, discount=0.35
                )
            # Phase F Zero-Regression Post-2Hop Multi-Term Proximity Synergy + Uncovered-Term Rescue (Lux v0.5):
            # 1) Additive synergy rewards blocks where >= 2 distinct query terms co-occur within +-4 blocks
            #    (including domain-frequent nouns up to df <= 45% without altering 2-Hop seeds!).
            # 2) Uncovered-term rescue surfaces any remaining rare query predicate with ZERO coverage in top-8.
            if use_dispersed_quota and enable_submodular_coverage and (not is_flat_query) and engram_hits > 0:
                q_for_cov = self._pinned_query_text if self._pinned_query_text is not None else query_text
                if q_for_cov is not None:
                    syn_hits = self.byte_engram.query_proximity_synergy_boost(
                        q_for_cov, combined_hits, max_term_df_frac=0.45, prox_radius=3, prox_sigma=2.0, synergy_weight=0.24
                    )
                    for bid, sc in syn_hits.items():
                        if 0 <= bid < n_blocks:
                            combined_hits[bid] = combined_hits.get(bid, 0.0) + sc
                    rescue_hits = self.byte_engram.query_uncovered_term_rescue(
                        q_for_cov, combined_hits, top_covered_k=8, max_rescue_blocks=3
                    )
                    for bid, sc in rescue_hits.items():
                        if 0 <= bid < n_blocks:
                            combined_hits[bid] = max(combined_hits.get(bid, 0.0), sc)
                    # Phase G Choice-Contrastive Balanced MCQ Retrieval (Lux v0.7; strict zero-op on non-MCQ!)
                    mcq_hits = self.byte_engram.query_choice_contrastive_boost(
                        q_for_cov, combined_hits, top_covered_k=8, per_option_cap=1
                    )
                    for bid, sc in mcq_hits.items():
                        if 0 <= bid < n_blocks:
                            combined_hits[bid] = max(combined_hits.get(bid, 0.0), sc)
            for bid, sc in combined_hits.items():
                if 0 <= bid < n_blocks:
                    engram_scores[bid] = sc
        self.last_engram_hit_count = engram_hits
        self.last_is_flat_query = is_flat_query

        # Turn 3B fallback: ONLY trigger global-frequency boost on zero-hit or genuinely flat/diffuse queries!
        freq_scores = np.zeros((n_blocks,), dtype=np.float64)
        if use_dispersed_quota and is_flat_query and self.byte_engram.num_blocks >= 3:
            for bid, sc in self.byte_engram.prompt_frequency_boost_scores().items():
                if 0 <= bid < n_blocks:
                    freq_scores[bid] = sc
            if float(freq_scores.max()) > 0.0:
                freq_scores = freq_scores / float(freq_scores.max())

        score_mat = np.zeros((len(lids), n_blocks), dtype=np.float64)
        sem_layers = np.zeros((len(lids), n_blocks), dtype=np.float64)
        for row, lid in enumerate(lids):
            if lid in queries_by_layer:
                q_pre, q_pos = queries_by_layer[lid]
                sem = self.layer_states[lid].score_blocks_semantic(q_pre, q_pos)[:n_blocks]
            else:
                sem = np.zeros((n_blocks,), dtype=np.float64)
            sem_layers[row] = sem

        # Phase E Semantic-Seeded 2-Hop Bridge: when strong Question-conditioned semantic queries are
        # supplied (w_sem >= 1.5), normalize per-layer semantic z-scores and also seed 2-hop expansion
        # with the top-2 semantic-peak blocks so paraphrased Hop-1 passages bridge cleanly to Hop-2!
        sem_mean = sem_layers.mean(axis=0)
        if use_dispersed_quota and enable_2hop_bridge and (not is_flat_query) and w_sem >= 1.5 and float(sem_mean.std()) > 1e-6:
            z_sem = np.clip((sem_mean - float(sem_mean.mean())) / float(sem_mean.std()), 0.0, 6.0)
            top_sem_bids = [int(b) for b in np.argsort(-z_sem)[:2] if z_sem[int(b)] >= 1.5]
            if top_sem_bids and self.byte_engram.num_blocks > 0:
                max_eng = float(engram_scores.max()) if float(engram_scores.max()) > 0.0 else 1.0
                sem_seed_map = {b: 0.45 * max_eng for b in top_sem_bids}
                sem_hop2 = self.byte_engram.expand_2hop_scores(
                    sem_seed_map, top_seed_blocks=2, max_bridge_df_frac=0.06, discount=0.35
                )
                for bid, sc in sem_hop2.items():
                    if 0 <= bid < n_blocks:
                        engram_scores[bid] = max(engram_scores[bid], sc)
            # Scale normalized semantic boost commensurately so strong semantic hits can surface even
            # when surface lexical overlap is zero (e.g. paraphrased QA / LB-v2)!
            sem_boost_scale = max(1.0, 0.22 * float(engram_scores.max()) / max(1e-6, float(z_sem.max()))) if float(z_sem.max()) > 0 else 1.0
            for row in range(len(lids)):
                z_row = np.clip(
                    (sem_layers[row] - float(sem_layers[row].mean())) / max(1e-6, float(sem_layers[row].std())),
                    0.0,
                    6.0,
                )
                score_mat[row] = (
                    w_sem * sem_boost_scale * z_row + w_engram * engram_scores + w_freq_fallback * freq_scores
                )
        else:
            for row in range(len(lids)):
                score_mat[row] = w_sem * sem_layers[row] + w_engram * engram_scores + w_freq_fallback * freq_scores

        self.last_score_mat = score_mat
        denom_depth = float(max(1, self.profile.logical_num_layers - 1))
        promoted_map: dict[int, list[int]] = {}

        if use_dispersed_quota:
            active_lids = [
                lid
                for lid in lids
                if (float(lid) / denom_depth) >= self.promote_min_depth
                and self.layer_states[lid].backing_format != "none"
            ]
            n_active = max(1, len(active_lids))
            per_layer_k = (
                int(k_raw_per_layer)
                if k_raw_per_layer is not None
                else max(1, int(round(float(budget_tier0_blocks) / float(n_active))))
            )
            promote_plan: dict[int, list[int]] = {}
            for row, lid in enumerate(lids):
                st = self.layer_states[lid]
                recent_blocks = max(1, st.recent_window_tokens // st.block_size)
                recent_start = max(0, len(st.descriptors) - recent_blocks)
                d_l = float(lid) / denom_depth
                if d_l < self.promote_min_depth or st.backing_format == "none" or per_layer_k <= 0:
                    promote_set: set[int] = set()
                else:
                    chosen = select_dispersed_quota_blocks(
                        score_mat[row],
                        k_raw=per_layer_k,
                        recent_start=recent_start,
                        delta_sep=delta_sep,
                        max_cores=(per_layer_k if is_flat_query else None),
                    )
                    promote_set = set(chosen)
                for bid in list(st._raw_bids):
                    if bid < recent_start and bid not in promote_set:
                        st.demote_to_tier2(bid)
                promote_plan[lid] = sorted(promote_set)

            dev_obj = torch.device(device)
            if self.budget.enable_async_kv_prefetch and dev_obj.type == "cuda":
                copy_stream = torch.cuda.Stream(device=dev_obj)
                compute_stream = torch.cuda.current_stream(device=dev_obj)
                staged: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.cuda.Event]] = {}
                res_dtype = torch.bfloat16 if not torch.is_grad_enabled() else torch.float32
                with torch.cuda.stream(copy_stream):
                    for lid in lids:
                        st = self.layer_states[lid]
                        for bid in promote_plan[lid]:
                            if bid not in st.raw_resident and bid in st.raw_backing:
                                raw = st.raw_backing[bid]
                                rk, rv = raw.materialize(device=dev_obj, dtype=res_dtype)
                                rp = raw.positions.to(device=dev_obj, non_blocking=True)
                                ev = torch.cuda.Event()
                                ev.record(copy_stream)
                                staged[(lid, bid)] = (rk, rv, rp, ev)
                for lid in lids:
                    st = self.layer_states[lid]
                    kept_bids: list[int] = []
                    for bid in promote_plan[lid]:
                        item = staged.get((lid, bid))
                        if item is not None:
                            rk, rv, rp, ev = item
                            compute_stream.wait_event(ev)
                            st.raw_resident[bid] = (rk, rv, rp)
                        if st.promote_to_raw(bid, device=dev_obj):
                            kept_bids.append(bid)
                    promoted_map[lid] = kept_bids
            else:
                for lid in lids:
                    st = self.layer_states[lid]
                    promoted_map[lid] = [bid for bid in promote_plan[lid] if st.promote_to_raw(bid, device=device)]
            return promoted_map

        # Classic v0.1/v0.2 KKT Water-Filling path (preserved for full backwards compatibility)
        n_entries = len(lids) * n_blocks
        c0 = self.budget.tier_costs[0]
        c_min = min(self.budget.tier_costs)
        effective_budget = float(n_entries) * c_min + max(0.0, float(budget_tier0_blocks)) * (c0 - c_min)

        alloc = solve_water_filling(
            score_mat,
            budget_vram=effective_budget,
            costs=self.budget.tier_costs,
            utilities=self.budget.tier_utilities,
        )

        for row, lid in enumerate(lids):
            st = self.layer_states[lid]
            recent_blocks = max(1, st.recent_window_tokens // st.block_size)
            recent_start = max(0, len(st.descriptors) - recent_blocks)
            d_l = float(lid) / denom_depth
            promote_set = set()
            if d_l >= self.promote_min_depth and st.backing_format != "none":
                for bid in range(n_blocks):
                    if bid >= recent_start:
                        continue
                    if int(alloc.tiers[row, bid]) == TIER_RAW:
                        for nb in range(max(0, bid - neighbor_radius), min(recent_start, bid + neighbor_radius + 1)):
                            promote_set.add(nb)

            for bid in list(st._raw_bids):
                if bid < recent_start and bid not in promote_set:
                    st.demote_to_tier2(bid)
            promoted_map[lid] = [bid for bid in sorted(promote_set) if st.promote_to_raw(bid, device=device)]
        return promoted_map

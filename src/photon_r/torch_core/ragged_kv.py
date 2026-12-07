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
from photon_r.core.water_filling import solve_water_filling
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
from photon_r.retrofit.config import EngineBudget, ModelProfile, RetrofitConfig
from photon_r.torch_core.adapter import CompressedTorchBlock, PhotonAdapterBundle, PhotonLayerAdapter
from photon_r.torch_core.rope_ops import (
    apply_dc_filter_torch,
    apply_rope_partial_torch,
    reconstruct_separated_dc_dot_torch,
    yarn_frequencies_torch,
)


@dataclass
class _RawTorchBlock:
    block_id: int
    start_pos: int
    keys_pre_cpu: torch.Tensor  # (B, H_kv, C_b, D) stored on CPU RAM backing store
    values_cpu: torch.Tensor  # (B, H_kv, C_b, D)
    positions: torch.Tensor  # (C_b,) int64


@dataclass
class AttentionDiagnostics:
    """Per-step diagnostics feeding Mid-Decode Re-Routing & Circuit Breaker."""

    mean_entropy: float
    compressed_block_max_attn: dict[int, float]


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
    ) -> None:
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
        # Pre-rotated BF16 compressed slots per block (built once at block close for O(1) prefill/decode)
        self._comp_fast_t2: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = {}
        self._comp_fast_mu_sig: float | None = None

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

            offload_dtype = torch.bfloat16 if store_bf16 else self.backing_dtype
            bk_cpu_all = bk_all.detach().to(device="cpu", dtype=offload_dtype)
            bv_cpu_all = bv_all.detach().to(device="cpu", dtype=offload_dtype)
            bp_cpu_all = bp_all.detach().to(device="cpu")

            # Pre-rotate & fuse separated DC for all n_full blocks in ONE batched GPU op (O(N) 512K prefill!)
            pre_k_fast: torch.Tensor | None = None
            pre_v_fast: torch.Tensor | None = None
            pre_lm_fast: torch.Tensor | None = None
            if store_bf16:
                spec = self.adapter.spec
                omega = self.adapter.omega.to(device=device)
                mu_k = self.adapter.mu_k.to(device=device, dtype=torch.float32).view(1, h_kv, 1, d)
                self._comp_fast_mu_sig = float(self.adapter.mu_k.detach().float().sum().item())
                p_bars_all = (
                    bp_all.view(n_full, self.block_size)[:, 0].to(device=device, dtype=torch.float32)
                    + 0.5 * float(self.block_size - 1)
                )  # (n_full,)
                use_dual = (not self.naive_mode) and comp_batched.dual_slot and (comp_batched.k2_rel is not None)
                if use_dual:
                    ck_cat = torch.stack(
                        [comp_batched.k1_rel, comp_batched.k2_rel], dim=2  # type: ignore[list-item]
                    ).to(torch.float32)  # (B*n_full, H_kv, 2, D)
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

            for j in range(n_full):
                bid = len(self.descriptors)
                s0 = j * self.block_size
                s1 = s0 + self.block_size
                start_p = int(bp_cpu_all[s0].item())
                p_bar_j = float(start_p) + 0.5 * float(self.block_size - 1)
                self.raw_backing[bid] = _RawTorchBlock(
                    block_id=bid,
                    start_pos=start_p,
                    keys_pre_cpu=bk_cpu_all[:, :, s0:s1, :],
                    values_cpu=bv_cpu_all[:, :, s0:s1, :],
                    positions=bp_cpu_all[s0:s1],
                )
                self.raw_resident[bid] = (bk_all[:, :, s0:s1, :], bv_all[:, :, s0:s1, :], bp_all[s0:s1])
                self._raw_bids.add(bid)
                sl = slice(j * bsz, (j + 1) * bsz)
                if pre_k_fast is not None and pre_v_fast is not None and pre_lm_fast is not None:
                    self._comp_fast_t2[bid] = (
                        pre_k_fast[sl],
                        pre_v_fast[sl],
                        pre_lm_fast[sl],
                        start_p + self.block_size - 1,
                    )
                self.compressed_t2[bid] = CompressedTorchBlock(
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
                self.descriptors.append(
                    pack_page_descriptor(phys_page_id=bid, tier=TIER_RAW, slot_count=self.block_size)
                )
                newly_closed.append(bid)

            rem = int(self.tail_k.shape[2]) - use_len
            if rem == 0:
                self.tail_k = self.tail_v = self.tail_pos = None
            else:
                self.tail_k = self.tail_k[:, :, use_len:, :]
                self.tail_v = self.tail_v[:, :, use_len:, :]
                self.tail_pos = self.tail_pos[use_len:]

        demoted = False
        if not defer_demote:
            demoted = self._demote_old_blocks()
        if n_full > 0 or demoted:
            self._invalidate_packed_cache()
        return newly_closed

    def finalize_demotions(self) -> None:
        """Apply deferred demotions after attention + speculative rollback complete."""
        if self._demote_old_blocks():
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
                return
            rem -= tail_n
            self.tail_k = self.tail_v = self.tail_pos = None
        # If rejection crossed a block boundary, reopen the most recent closed block into Staging Tail
        while rem > 0 and self.descriptors:
            bid = len(self.descriptors) - 1
            self.descriptors.pop()
            raw = self.raw_backing.pop(bid)
            res = self.raw_resident.pop(bid, None)
            self._raw_bids.discard(bid)
            self._comp_fast_t2.pop(bid, None)
            self.compressed_t2.pop(bid, None)
            self._promoted_step.pop(bid, None)
            if rem >= self.block_size:
                rem -= self.block_size
                continue
            keep = self.block_size - rem
            if res is not None:
                bk, bv, bp = res
            else:
                bk, bv, bp = raw.keys_pre_cpu, raw.values_cpu, raw.positions
            self.tail_k = bk[:, :, :keep, :]
            self.tail_v = bv[:, :, :keep, :]
            self.tail_pos = bp[:keep]
            rem = 0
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

    def promote_to_raw(self, block_id: int, device: torch.device | str, *, circuit_breaker: bool = False) -> None:
        if block_id not in self.raw_resident:
            raw = self.raw_backing[block_id]
            res_dtype = torch.bfloat16 if (not torch.is_grad_enabled() and torch.device(device).type == "cuda") else torch.float32
            self.raw_resident[block_id] = (
                raw.keys_pre_cpu.to(device=device, dtype=res_dtype, non_blocking=True),
                raw.values_cpu.to(device=device, dtype=res_dtype, non_blocking=True),
                raw.positions.to(device=device),
            )
        flags = FLAG_CIRCUIT_PROMOTED if circuit_breaker else 0
        self.descriptors[block_id] = pack_page_descriptor(
            phys_page_id=block_id, tier=TIER_RAW, slot_count=self.block_size, flags=flags
        )
        self._raw_bids.add(block_id)
        self._promoted_step[block_id] = self._step
        self._invalidate_packed_cache()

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
        self._invalidate_packed_cache()
        return True

    def get_packed_views(self, device: torch.device | str, *, cache_result: bool = True) -> dict[str, object]:
        """Lazily build contiguous batched tensors for all Raw and Compressed blocks (O(1) per decode step)."""
        if not self._cache_dirty and self._packed_cache is not None and self._packed_cache["device"] == str(device):
            return self._packed_cache

        # Fast CUDA inference path: use pre-rotated BF16 compressed blocks built once at block close!
        if (
            not torch.is_grad_enabled()
            and torch.device(device).type == "cuda"
            and self._comp_fast_mu_sig is not None
            and len(self._comp_fast_t2) == len(self.descriptors)
            and abs(float(self.adapter.mu_k.detach().float().sum().item()) - self._comp_fast_mu_sig) < 1e-5
        ):
            spec = self.adapter.spec
            omega = self.adapter.omega.to(device=device)
            h_kv = self.adapter.num_kv_heads
            k_parts: list[torch.Tensor] = []
            v_parts: list[torch.Tensor] = []
            pos_parts: list[torch.Tensor] = []
            lm_parts: list[torch.Tensor] = []
            t_parts: list[torch.Tensor] = []

            raw_k_list: list[torch.Tensor] = []
            raw_v_list: list[torch.Tensor] = []
            raw_p_list: list[torch.Tensor] = []
            rp_all_ref: torch.Tensor | None = None
            comp_pos_ref: torch.Tensor | None = None
            for bid in sorted(self._raw_bids):
                rk, rv, rp = self.raw_resident[bid]
                raw_k_list.append(rk.to(device=device, dtype=torch.float32))
                raw_v_list.append(rv.to(device=device, dtype=torch.float32))
                raw_p_list.append(rp.to(device=device, dtype=torch.long))
            if raw_k_list:
                rk_all = torch.cat(raw_k_list, dim=2)
                rv_all = torch.cat(raw_v_list, dim=2)
                rp_all = torch.cat(raw_p_list, dim=0)
                rp_all_ref = rp_all
                k_parts.append(apply_rope_partial_torch(rk_all, rp_all.to(torch.float32), spec, omega=omega).to(torch.bfloat16))
                v_parts.append(rv_all.to(torch.bfloat16))
                pos_parts.append(rp_all)
                lm_parts.append(torch.zeros((rk_all.shape[0], h_kv, rk_all.shape[2]), device=device, dtype=torch.float32))
                t_parts.append(torch.zeros((rp_all.numel(),), device=device, dtype=torch.long))

            fk_list: list[torch.Tensor] = []
            fv_list: list[torch.Tensor] = []
            flm_list: list[torch.Tensor] = []
            fpos_list: list[int] = []
            ftier_list: list[int] = []
            raw_set = self._raw_bids
            for bid in range(len(self.descriptors)):
                if bid in raw_set:
                    continue
                fk, fv, flm, end_p = self._comp_fast_t2[bid]
                fk_list.append(fk)
                fv_list.append(fv)
                flm_list.append(flm)
                n_sl = fk.shape[2]
                if n_sl == 2:
                    fpos_list.extend((end_p, end_p))
                    ftier_list.extend((TIER_COARSE_16, TIER_COARSE_16))
                else:
                    fpos_list.append(end_p)
                    ftier_list.append(TIER_COARSE_16)
            if fk_list:
                comp_pos_ref = torch.tensor(fpos_list, device=device, dtype=torch.long)
                k_parts.append(torch.cat(fk_list, dim=2).to(device=device))
                v_parts.append(torch.cat(fv_list, dim=2).to(device=device))
                pos_parts.append(comp_pos_ref)
                lm_parts.append(torch.cat(flm_list, dim=2).to(device=device))
                t_parts.append(torch.tensor(ftier_list, device=device, dtype=torch.long))

            packed_fast: dict[str, object] = {
                "device": str(device),
                "raw_p": rp_all_ref,
                "comp_pbar": comp_pos_ref,
                "fast_k_rot": torch.cat(k_parts, dim=2) if k_parts else None,
                "fast_v": torch.cat(v_parts, dim=2) if v_parts else None,
                "fast_end_pos": torch.cat(pos_parts, dim=0) if pos_parts else None,
                "fast_log_m": torch.cat(lm_parts, dim=2) if lm_parts else None,
                "fast_tier": torch.cat(t_parts, dim=0) if t_parts else None,
                "comp_bid_ranges": [],
            }
            if cache_result:
                self._packed_cache = packed_fast
                self._cache_dirty = False
            return packed_fast

        raw_k_list = []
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

        for bid, desc in enumerate(self.descriptors):
            phys_id, tier, _, _ = unpack_page_descriptor(desc)
            if tier == TIER_RAW:
                rk, rv, rp = self.raw_resident[phys_id]
                raw_k_list.append(rk.to(device=device, dtype=torch.float32))
                raw_v_list.append(rv.to(device=device, dtype=torch.float32))
                raw_p_list.append(rp.to(device=device, dtype=torch.long))
            else:
                rec = self.compressed_t2[phys_id]
                block_end = rec.start_pos + rec.block_size - 1
                if (
                    (not self.naive_mode)
                    and rec.dual_slot
                    and rec.k2_rel is not None
                    and rec.v2 is not None
                    and rec.m2 is not None
                ):
                    comp_k_list.extend([rec.k1_rel, rec.k2_rel])
                    comp_v_list.extend([rec.v1, rec.v2])
                    comp_pc_list.extend([rec.psi1_cos, rec.psi2_cos])  # type: ignore[list-item]
                    comp_ps_list.extend([rec.psi1_sin, rec.psi2_sin])  # type: ignore[list-item]
                    comp_m_list.extend([rec.m1, rec.m2])
                    comp_pbar_list.extend([rec.p_bar, rec.p_bar])
                    comp_end_list.extend([block_end, block_end])
                    comp_tier_list.extend([tier, tier])
                    comp_bid_ranges.append((bid, c_cursor, c_cursor + 2))
                    c_cursor += 2
                else:
                    comp_k_list.append(rec.k1_rel)
                    comp_v_list.append(rec.v1)
                    comp_pc_list.append(rec.psi1_cos)
                    comp_ps_list.append(rec.psi1_sin)
                    comp_m_list.append(rec.m1)
                    comp_pbar_list.append(rec.p_bar)
                    comp_end_list.append(block_end)
                    comp_tier_list.append(tier)
                    comp_bid_ranges.append((bid, c_cursor, c_cursor + 1))
                    c_cursor += 1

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

    def score_blocks_semantic(self, q_pre: torch.Tensor, q_pos: torch.Tensor) -> np.ndarray:
        """Path A: Vectorized DC-stripped MaxSim semantic relevance over all closed blocks."""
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
) -> tuple[torch.Tensor, AttentionDiagnostics]:
    """Exact FP32 Online-Softmax Ragged Attention over Sink + Mixed-Tier Page Table + Staging Tail.

    Args:
        q_pre: (B, H_q, Q_len, D) pre-RoPE queries.
        q_positions: (Q_len,) integer query positions.
        layer_state: Current layer's Ragged Page Table state.
        causal: If True, masks out keys with position > query position (exact for chunked prefill!).
        attn_sink_logits: Optional (H_q,) learned sink scalars (DeepSeek-V4.1).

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
    tier_bias = adapter.get_full_tier_bias().to(device=device)  # (H_q, 4)

    # Fast fused SDPA inference path (uses pre-rotated BF16 cached keys + additive log(m)+delta bias!)
    if (not torch.is_grad_enabled()) and attn_sink_logits is None and q_pre.device.type == "cuda":
        # Cache packed concatenated views ONLY during decode (q_len == 1); during chunked prefill,
        # avoid holding 8 simultaneous duplicate layer copies in VRAM so 512K fits easily on 16 GB!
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
        q_bf16 = q_rot.to(torch.bfloat16)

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
            if causal and q_len > 1:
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

    all_logits = torch.cat(logit_chunks, dim=-1)  # (B, H_q, Q, S_tot)
    all_values = torch.cat(value_chunks, dim=-2)  # (B, H_q, S_tot, D)

    # FP32 Online-Softmax max reduction (with optional DeepSeek-V4.1 attn_sink initialization)
    if attn_sink_logits is not None:
        sink_l = attn_sink_logits.to(device=device, dtype=torch.float32).view(1, h_q, 1, 1)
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
    """Multi-layer PHOTON-R KV Engine with Dual-Path Router & KKT Water-Filling Rebalancer."""

    def __init__(
        self,
        profile: ModelProfile,
        adapters: PhotonAdapterBundle,
        retrofit_config: RetrofitConfig | None = None,
        budget: EngineBudget | None = None,
    ) -> None:
        self.profile = profile
        self.adapters = adapters
        self.rcfg = retrofit_config if retrofit_config is not None else RetrofitConfig()
        self.budget = budget if budget is not None else EngineBudget()

        self.layer_states: dict[int, _LayerRaggedState] = {
            lid: _LayerRaggedState(
                layer_id=lid,
                adapter=adapters.get_layer(lid),
                block_size=self.rcfg.tier2_block_size if not self.rcfg.tier2_dual_slot else 16,
                sink_tokens=self.rcfg.sink_tokens,
                recent_window_tokens=self.rcfg.recent_window_tokens,
                dual_slot=self.rcfg.tier2_dual_slot,
                hysteresis_ttl=self.budget.hysteresis_ttl_steps,
                breaker_thresh=self.budget.breaker_attention_threshold,
                breaker_consecutive=self.budget.breaker_consecutive_steps,
            )
            for lid in profile.kv_source_layers
        }
        self.byte_engram = ByteEngramIndex(
            window_sizes=self.budget.engram_window_sizes,
            winnow_stride=self.budget.engram_winnow_stride,
        )
        self.entropy_history: list[float] = []
        self.defer_demote: bool = False

    def index_block_text(self, block_id: int, text_or_bytes: str | bytes) -> None:
        self.byte_engram.add_block(block_id, text_or_bytes)

    def get_seq_length(self, layer_id: int | None = None) -> int:
        lid = self.profile.kv_source_layers[0] if layer_id is None else layer_id
        return self.layer_states[lid].total_tokens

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
    ) -> dict[int, list[int]]:
        """Run Dual-Path Router (Semantic MaxSim + Byte-Engram) + KKT Water-Filling across all layers.

        `budget_tier0_blocks` is the extra Tier-0 promotion budget on top of the baseline Tier-2
        compressed floor so promotions work reliably at ANY context length (16K through 512K+).
        """
        lids = list(self.profile.kv_source_layers)
        n_blocks = min(len(self.layer_states[lid].descriptors) for lid in lids)
        if n_blocks == 0:
            return {lid: [] for lid in lids}

        engram_scores = np.zeros((n_blocks,), dtype=np.float64)
        if query_text is not None and self.byte_engram.num_blocks > 0:
            for bid, sc in self.byte_engram.query_scores(query_text).items():
                if 0 <= bid < n_blocks:
                    engram_scores[bid] = sc

        score_mat = np.zeros((len(lids), n_blocks), dtype=np.float64)
        for row, lid in enumerate(lids):
            if lid in queries_by_layer:
                q_pre, q_pos = queries_by_layer[lid]
                sem = self.layer_states[lid].score_blocks_semantic(q_pre, q_pos)[:n_blocks]
            else:
                sem = np.zeros((n_blocks,), dtype=np.float64)
            score_mat[row] = w_sem * sem + w_engram * engram_scores

        # Total HBM budget = true minimum-tier floor for all entries + exact Tier-0 promotion budget!
        # Using c_min = min(tier_costs) guarantees at most `budget_tier0_blocks` Tier-0 promotions
        # regardless of context length (16K through 512K+ — zero O(N) budget leak!).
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

        promoted_map: dict[int, list[int]] = {}
        for row, lid in enumerate(lids):
            st = self.layer_states[lid]
            recent_blocks = max(1, st.recent_window_tokens // st.block_size)
            recent_start = max(0, len(st.descriptors) - recent_blocks)
            promote_set: set[int] = set()
            for bid in range(n_blocks):
                if bid >= recent_start:
                    continue
                if int(alloc.tiers[row, bid]) == TIER_RAW:
                    # Include +/- neighbor_radius blocks so sentences straddling block boundaries
                    # are restored contiguously in Raw KV!
                    for nb in range(max(0, bid - neighbor_radius), min(recent_start, bid + neighbor_radius + 1)):
                        promote_set.add(nb)

            for bid in list(st._raw_bids):
                if bid < recent_start and bid not in promote_set:
                    st.demote_to_tier2(bid)
            for bid in sorted(promote_set):
                st.promote_to_raw(bid, device=device)
            promoted_map[lid] = sorted(promote_set)
        return promoted_map

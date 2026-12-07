"""2D Multi-Resolution Ragged KV Page Table, Tier-0 Staging Tail, and 64-bit Atomic Descriptors.

Implements audited Section 4 guarantees:
1. Tier-0 Staging Tail (0..C_b-1 tokens): tokens remain strictly Raw until a full block of C_b
   tokens closes (prevents partial-block compression distortion and causal-mask races).
2. 64-bit Atomic Page Descriptor packing `(tier: 2b | flags: 6b | slot_count: 8b | phys_page_id: 48b)`
   so `page_table[layer][block]` and `res_tag` swap atomically in a single 64-bit write
   (prevents race where Raw KV momentarily inherits log(C_b) mass bias).
3. Backing store (CPU RAM) retains exact Raw KV; promotion/eviction respects hysteresis TTL
   and Circuit Breaker forced Tier-0 promotion on suspicious high-attention compressed slots.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from photon_r.core.convex_guard import compress_key_convex_post_rope
from photon_r.core.dual_slot import compute_dual_slot_weights, hard_one_peak_weights
from photon_r.core.rope_dc import RoPESpec

TIER_RAW = 0
TIER_MID_4 = 1
TIER_COARSE_16 = 2
TIER_ULTRA_64 = 3

FLAG_DUAL_SLOT = 1 << 0
FLAG_PINNED_SINK = 1 << 1
FLAG_CIRCUIT_PROMOTED = 1 << 2


def pack_page_descriptor(
    phys_page_id: int,
    tier: int,
    slot_count: int = 1,
    flags: int = 0,
) -> np.uint64:
    """Pack (tier:2b | flags:6b | slot_count:8b | phys_page_id:48b) into one uint64."""
    if not (0 <= tier <= 3):
        raise ValueError(f"tier must be in 0..3, got {tier}")
    if not (0 <= flags <= 0x3F):
        raise ValueError(f"flags must fit in 6 bits, got {flags}")
    if not (0 <= slot_count <= 0xFF):
        raise ValueError(f"slot_count must fit in 8 bits, got {slot_count}")
    if not (0 <= phys_page_id < (1 << 48)):
        raise ValueError(f"phys_page_id out of 48-bit range: {phys_page_id}")
    val = (tier << 62) | (flags << 56) | (slot_count << 48) | phys_page_id
    return np.uint64(val)


def unpack_page_descriptor(desc: np.uint64 | int) -> tuple[int, int, int, int]:
    """Unpack uint64 descriptor into (phys_page_id, tier, slot_count, flags)."""
    v = int(desc)
    phys_page_id = v & ((1 << 48) - 1)
    slot_count = (v >> 48) & 0xFF
    flags = (v >> 56) & 0x3F
    tier = (v >> 62) & 0x3
    return phys_page_id, tier, slot_count, flags


@dataclass
class CompressedBlockRecord:
    """In-memory compressed representation of one closed block of C_b tokens."""

    block_id: int
    start_pos: int
    block_size: int
    p_bar: float
    dual_slot: bool
    # Each array has shape (n_kv_heads, head_dim) or (n_kv_heads, num_pairs)
    k1_rel: np.ndarray
    v1: np.ndarray
    psi1_cos: np.ndarray
    psi1_sin: np.ndarray
    m1: np.ndarray  # (n_kv_heads,)
    k2_rel: np.ndarray | None = None
    v2: np.ndarray | None = None
    psi2_cos: np.ndarray | None = None
    psi2_sin: np.ndarray | None = None
    m2: np.ndarray | None = None
    peak_offset_u8: np.ndarray | None = None  # (n_kv_heads,) uint8 if hard 1-peak


@dataclass
class RawBlockRecord:
    """CPU backing-store record for exact Raw KV recovery."""

    block_id: int
    start_pos: int
    keys_pre: np.ndarray  # (n_kv_heads, C_b, head_dim)
    values: np.ndarray  # (n_kv_heads, C_b, head_dim)
    positions: np.ndarray  # (C_b,)


class RaggedKVPageTable:
    """Single-layer 2D Ragged KV Page Table with Staging Tail, CPU Backing Store, and Hysteresis."""

    def __init__(
        self,
        *,
        layer_id: int,
        num_kv_heads: int,
        spec: RoPESpec,
        mu_k: np.ndarray,
        mu_v: np.ndarray,
        block_size: int = 16,
        sink_tokens: int = 4,
        recent_window_tokens: int = 64,
        dual_slot: bool = True,
        hard_one_peak: bool = False,
        hysteresis_ttl: int = 16,
        breaker_attn_thresh: float = 0.45,
        breaker_consecutive: int = 3,
    ) -> None:
        self.layer_id = int(layer_id)
        self.num_kv_heads = int(num_kv_heads)
        self.spec = spec
        self.mu_k = np.asarray(mu_k, dtype=np.float64)  # (n_kv_heads, head_dim)
        self.mu_v = np.asarray(mu_v, dtype=np.float64)  # (n_kv_heads, head_dim)
        self.block_size = int(block_size)
        self.sink_tokens = int(sink_tokens)
        self.recent_window_tokens = int(recent_window_tokens)
        self.dual_slot = bool(dual_slot)
        self.hard_one_peak = bool(hard_one_peak)
        self.hysteresis_ttl = int(hysteresis_ttl)
        self.breaker_attn_thresh = float(breaker_attn_thresh)
        self.breaker_consecutive = int(breaker_consecutive)

        # Pinned Sink tokens (Raw)
        self._sink_k: list[np.ndarray] = []
        self._sink_v: list[np.ndarray] = []
        self._sink_pos: list[int] = []

        # Tier-0 Staging Tail (0..block_size-1 unclosed tokens, ALWAYS Raw)
        self._tail_k: list[np.ndarray] = []
        self._tail_v: list[np.ndarray] = []
        self._tail_pos: list[int] = []

        # Closed blocks
        self.descriptors: list[np.uint64] = []
        self.raw_backing: dict[int, RawBlockRecord] = {}
        self.compressed_tier2: dict[int, CompressedBlockRecord] = {}
        self._promoted_step: dict[int, int] = {}
        self._high_attn_streak: dict[int, int] = {}
        self._step = 0
        self._total_tokens = 0

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def staging_tail_len(self) -> int:
        return len(self._tail_pos)

    @property
    def num_closed_blocks(self) -> int:
        return len(self.descriptors)

    def _compress_block(self, raw: RawBlockRecord) -> CompressedBlockRecord:
        # Compute per-KV-head salience from centered key norm ||k_i - mu_K||_2
        k_centered = raw.keys_pre - self.mu_k[:, None, :]
        salience = np.linalg.norm(k_centered, axis=-1)  # (n_kv_heads, C_b)

        if self.dual_slot and self.hard_one_peak:
            dsw, peak_u8 = hard_one_peak_weights(salience)
        elif self.dual_slot:
            dsw = compute_dual_slot_weights(salience, tau=1.0)
            peak_u8 = None
        else:
            # 1-slot uniform convex average
            n_h, c_b = salience.shape
            w_u = np.full((n_h, c_b), 1.0 / float(c_b), dtype=np.float64)
            k_rel, psi_c, psi_s, center = compress_key_convex_post_rope(
                raw.keys_pre, raw.positions, w_u, self.mu_k, self.spec
            )
            v_mean = np.sum(w_u[:, :, None] * raw.values, axis=1)
            return CompressedBlockRecord(
                block_id=raw.block_id,
                start_pos=raw.start_pos,
                block_size=c_b,
                p_bar=center,
                dual_slot=False,
                k1_rel=k_rel,
                v1=v_mean,
                psi1_cos=psi_c,
                psi1_sin=psi_s,
                m1=np.full((n_h,), float(c_b), dtype=np.float64),
            )

        k1_rel, psi1_c, psi1_s, center = compress_key_convex_post_rope(
            raw.keys_pre, raw.positions, dsw.p1, self.mu_k, self.spec
        )
        k2_rel, psi2_c, psi2_s, _ = compress_key_convex_post_rope(
            raw.keys_pre, raw.positions, dsw.p2, self.mu_k, self.spec, p_bar=center
        )
        v1 = np.sum(dsw.p1[:, :, None] * raw.values, axis=1)
        v2 = np.sum(dsw.p2[:, :, None] * raw.values, axis=1)
        return CompressedBlockRecord(
            block_id=raw.block_id,
            start_pos=raw.start_pos,
            block_size=dsw.block_size,
            p_bar=center,
            dual_slot=True,
            k1_rel=k1_rel,
            v1=v1,
            psi1_cos=psi1_c,
            psi1_sin=psi1_s,
            m1=dsw.m1,
            k2_rel=k2_rel,
            v2=v2,
            psi2_cos=psi2_c,
            psi2_sin=psi2_s,
            m2=dsw.m2,
            peak_offset_u8=peak_u8,
        )

    def append_token(self, k_pre: np.ndarray, v: np.ndarray, position: int) -> None:
        """Append one token's pre-RoPE K and V of shape (n_kv_heads, head_dim)."""
        k_tok = np.asarray(k_pre, dtype=np.float64)
        v_tok = np.asarray(v, dtype=np.float64)
        self._total_tokens += 1

        if len(self._sink_pos) < self.sink_tokens:
            self._sink_k.append(k_tok)
            self._sink_v.append(v_tok)
            self._sink_pos.append(int(position))
            return

        self._tail_k.append(k_tok)
        self._tail_v.append(v_tok)
        self._tail_pos.append(int(position))

        if len(self._tail_pos) == self.block_size:
            bid = len(self.descriptors)
            raw = RawBlockRecord(
                block_id=bid,
                start_pos=self._tail_pos[0],
                keys_pre=np.stack(self._tail_k, axis=1),  # (H, C_b, D)
                values=np.stack(self._tail_v, axis=1),
                positions=np.array(self._tail_pos, dtype=np.int64),
            )
            self.raw_backing[bid] = raw
            self.compressed_tier2[bid] = self._compress_block(raw)
            # Newly closed block starts in Tier 0 (recent window) until pushed outside recent window
            self.descriptors.append(
                pack_page_descriptor(phys_page_id=bid, tier=TIER_RAW, slot_count=self.block_size)
            )
            self._tail_k.clear()
            self._tail_v.clear()
            self._tail_pos.clear()
            self._demote_outside_recent_window()

    def _demote_outside_recent_window(self) -> None:
        recent_blocks = max(1, self.recent_window_tokens // self.block_size)
        cutoff = len(self.descriptors) - recent_blocks
        for bid in range(max(0, cutoff)):
            _, tier, _, flags = unpack_page_descriptor(self.descriptors[bid])
            if tier == TIER_RAW and not (flags & FLAG_CIRCUIT_PROMOTED):
                # Check hysteresis TTL before evicting a promoted block
                if bid in self._promoted_step and (self._step - self._promoted_step[bid]) < self.hysteresis_ttl:
                    continue
                self.demote_to_compressed(bid)

    def promote_to_raw(self, block_id: int, *, circuit_breaker: bool = False) -> None:
        """Atomically swap block descriptor to Tier 0 (Raw) after CPU->GPU DMA completes."""
        flags = FLAG_CIRCUIT_PROMOTED if circuit_breaker else 0
        self.descriptors[block_id] = pack_page_descriptor(
            phys_page_id=block_id,
            tier=TIER_RAW,
            slot_count=self.block_size,
            flags=flags,
        )
        self._promoted_step[block_id] = self._step

    def demote_to_compressed(self, block_id: int, *, force: bool = False) -> bool:
        """Atomically swap block descriptor to Tier 2 (Compressed), respecting hysteresis TTL."""
        if not force and block_id in self._promoted_step:
            if (self._step - self._promoted_step[block_id]) < self.hysteresis_ttl:
                return False
        flags = FLAG_DUAL_SLOT if self.dual_slot else 0
        slots = 2 if self.dual_slot else 1
        self.descriptors[block_id] = pack_page_descriptor(
            phys_page_id=block_id,
            tier=TIER_COARSE_16,
            slot_count=slots,
            flags=flags,
        )
        return True

    def step_circuit_breaker(self, compressed_block_attn_weights: dict[int, float]) -> list[int]:
        """Monitor compressed slot attention weights and auto-promote suspicious blocks to Tier 0."""
        self._step += 1
        promoted: list[int] = []
        seen = set(compressed_block_attn_weights.keys())
        for bid in list(self._high_attn_streak.keys()):
            if bid not in seen:
                self._high_attn_streak[bid] = 0

        for bid, weight in compressed_block_attn_weights.items():
            if weight > self.breaker_attn_thresh:
                self._high_attn_streak[bid] = self._high_attn_streak.get(bid, 0) + 1
                if self._high_attn_streak[bid] >= self.breaker_consecutive:
                    self.promote_to_raw(bid, circuit_breaker=True)
                    promoted.append(bid)
                    self._high_attn_streak[bid] = 0
            else:
                self._high_attn_streak[bid] = 0
        return promoted

    def total_effective_mass(self) -> float:
        """Verify exact mass conservation across Sink + all Closed Blocks + Staging Tail."""
        total = float(len(self._sink_pos) + len(self._tail_pos))
        for bid, desc in enumerate(self.descriptors):
            _, tier, _, _ = unpack_page_descriptor(desc)
            if tier == TIER_RAW:
                total += float(self.block_size)
            else:
                rec = self.compressed_tier2[bid]
                # Mass per KV head is identical to block_size; take head 0
                m = float(rec.m1[0]) + (float(rec.m2[0]) if rec.m2 is not None else 0.0)
                total += m
        return total

    def get_sink_raw(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._sink_pos:
            empty = np.empty((self.num_kv_heads, 0, self.spec.head_dim), dtype=np.float64)
            return empty, empty, np.empty((0,), dtype=np.int64)
        return (
            np.stack(self._sink_k, axis=1),
            np.stack(self._sink_v, axis=1),
            np.array(self._sink_pos, dtype=np.int64),
        )

    def get_tail_raw(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._tail_pos:
            empty = np.empty((self.num_kv_heads, 0, self.spec.head_dim), dtype=np.float64)
            return empty, empty, np.empty((0,), dtype=np.int64)
        return (
            np.stack(self._tail_k, axis=1),
            np.stack(self._tail_v, axis=1),
            np.array(self._tail_pos, dtype=np.int64),
        )

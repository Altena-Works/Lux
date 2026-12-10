//! Asymmetric `k8v4` KV Chunk Streaming, Double-Buffered CPU Prefetch Simulator, and
//! Deterministic 128-bit Turn-Boundary LRU Checkpoint Cache
//! (`src/photon_r/giant/kv_quant_stream.py`).
//!
//! Built directly on `lux_math::k8v4` and `lux_verified_core::quant_pack` with zero external
//! crates and zero `unsafe`:
//! 1. [`MessageBoundaryCache`]: bounded LRU turn-boundary KV checkpoint cache keyed by a pure-Rust
//!    RFC 7693 BLAKE2b-128 deterministic hash matching Python `hashlib.blake2b(digest_size=16)`.
//! 2. [`KvStreamPlan`] & [`DoubleBufferedKvPrefetcher`]: deterministic ping-pong double-buffered
//!    CPU prefetch simulator with explicit `ready` / `release` event tracking.
//! 3. [`QuantizedKvChunk`] & [`K8V4ChunkStream`]: `k8v4` / `k8` / `k4` chunk stream wrapper over
//!    `lux_math::k8v4::{quantize_kv_row, dequantize_kv_row}`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use lux_math::k8v4::{dequantize_kv_row, quantize_kv_row, KvQuantFmt, QuantizedKvRow};
use lux_verified_core::quant_pack::{bf16_bytes, eff_g, k8v4_bytes};

use crate::GiantError;

// ---------------------------------------------------------------------------
// Deterministic RFC 7693 BLAKE2b-128 (pure stdlib Rust, zero external crates)
// ---------------------------------------------------------------------------

const BLAKE2B_IV: [u64; 8] = [
    0x6a09_e667_f3bc_c908,
    0xbb67_ae85_84ca_a73b,
    0x3c6e_f372_fe94_f82b,
    0xa54f_f53a_5f1d_36f1,
    0x510e_527f_ade6_82d1,
    0x9b05_688c_2b3e_6c1f,
    0x1f83_d9ab_fb41_bd6b,
    0x5be0_cd19_137e_2179,
];

const BLAKE2B_SIGMA: [[usize; 16]; 10] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
];

struct Blake2b128 {
    h: [u64; 8],
    buf: [u8; 128],
    buf_len: usize,
    total_len: u128,
}

impl Blake2b128 {
    fn new() -> Self {
        let mut h = BLAKE2B_IV;
        // Parameter block word 0: digest_length=16, key_length=0, fanout=1, depth=1.
        h[0] ^= 0x0101_0000 ^ 16u64;
        Self {
            h,
            buf: [0u8; 128],
            buf_len: 0,
            total_len: 0,
        }
    }

    #[inline]
    fn g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
        v[d] = (v[d] ^ v[a]).rotate_right(32);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(24);
        v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
        v[d] = (v[d] ^ v[a]).rotate_right(16);
        v[c] = v[c].wrapping_add(v[d]);
        v[b] = (v[b] ^ v[c]).rotate_right(63);
    }

    fn compress(&mut self, block: &[u8; 128], last: bool) {
        let mut m = [0u64; 16];
        for (i, slot) in m.iter_mut().enumerate() {
            let off = i * 8;
            *slot = u64::from_le_bytes([
                block[off],
                block[off + 1],
                block[off + 2],
                block[off + 3],
                block[off + 4],
                block[off + 5],
                block[off + 6],
                block[off + 7],
            ]);
        }

        let mut v = [0u64; 16];
        v[..8].copy_from_slice(&self.h);
        v[8..].copy_from_slice(&BLAKE2B_IV);
        v[12] ^= self.total_len as u64;
        v[13] ^= (self.total_len >> 64) as u64;
        if last {
            v[14] = !v[14];
        }

        for r in 0..12 {
            let s = &BLAKE2B_SIGMA[r % 10];
            Self::g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
            Self::g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
            Self::g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
            Self::g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
            Self::g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
            Self::g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
            Self::g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
            Self::g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
        }

        for i in 0..8 {
            self.h[i] ^= v[i] ^ v[i + 8];
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            if self.buf_len == 128 {
                let block = self.buf;
                self.total_len = self.total_len.wrapping_add(128);
                self.compress(&block, false);
                self.buf_len = 0;
            }
            let take = (128 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
        }
    }

    fn finalize(mut self) -> [u8; 16] {
        self.total_len = self.total_len.wrapping_add(self.buf_len as u128);
        for b in &mut self.buf[self.buf_len..] {
            *b = 0;
        }
        let block = self.buf;
        self.compress(&block, true);
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&self.h[0].to_le_bytes());
        out[8..16].copy_from_slice(&self.h[1].to_le_bytes());
        out
    }
}

/// Computes a deterministic 128-bit BLAKE2b digest over arbitrary bytes (RFC 7693).
pub fn blake2b_128_bytes(data: &[u8]) -> [u8; 16] {
    let mut h = Blake2b128::new();
    h.update(data);
    h.finalize()
}

/// Formats a 16-byte digest as a 32-character lowercase hexadecimal string.
pub fn digest_to_hex(digest: [u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

// ---------------------------------------------------------------------------
// 1. MessageBoundaryCache (Bounded LRU Turn-Boundary Prefix Cache)
// ---------------------------------------------------------------------------

/// Default maximum turn-boundary entries cached in [`MessageBoundaryCache`].
pub const DEFAULT_BOUNDARY_MAX_ENTRIES: usize = 8;

/// Default maximum byte budget (`2 GiB`) for [`MessageBoundaryCache`].
pub const DEFAULT_BOUNDARY_MAX_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Default minimum prefix length before checkpointing (`8192` tokens).
pub const DEFAULT_BOUNDARY_MIN_PREFIX_TOKENS: usize = 8192;

/// Default maximum trailing user-turn tokens (`1024` tokens).
pub const DEFAULT_BOUNDARY_MAX_TAIL_TOKENS: usize = 1024;

/// Saved prefix checkpoint at a conversation turn boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundaryCheckpoint<T> {
    /// Deterministic 128-bit BLAKE2b prefix key (`u128::from_be_bytes(digest)`).
    pub prefix_hash: u128,
    /// Lowercase 32-char hex representation matching Python `MessageBoundaryCache.hash_tokens`.
    pub prefix_hash_hex: String,
    pub prefix_len: usize,
    pub payload: T,
    pub approx_bytes: usize,
}

/// Bounded Turn-Boundary Prefix Cache (`kv_quant_stream.py:254-314`).
///
/// Keyed by deterministic 128-bit BLAKE2b hash over `"{len}:" || le32(tokens)` with strict LRU
/// eviction by both `max_entries` and `max_bytes`.
pub struct MessageBoundaryCache<T> {
    max_entries: usize,
    max_bytes: usize,
    min_prefix_tokens: usize,
    max_tail_tokens: usize,
    entries: BTreeMap<u128, (u64, BoundaryCheckpoint<T>)>,
    lru_order: BTreeMap<u64, u128>,
    tick: u64,
    used_bytes: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl<T> MessageBoundaryCache<T> {
    /// Creates a bounded LRU turn-boundary cache with explicit entry, byte, and length policies.
    pub fn new(
        max_entries: usize,
        max_bytes: usize,
        min_prefix_tokens: usize,
        max_tail_tokens: usize,
    ) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
            min_prefix_tokens: min_prefix_tokens.max(1),
            max_tail_tokens: max_tail_tokens.max(1),
            entries: BTreeMap::new(),
            lru_order: BTreeMap::new(),
            tick: 0,
            used_bytes: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Creates a cache using Strata's default limits (`8` entries, `2 GiB`, `8192` min prefix,
    /// `1024` max tail).
    pub fn with_defaults() -> Self {
        Self::new(
            DEFAULT_BOUNDARY_MAX_ENTRIES,
            DEFAULT_BOUNDARY_MAX_BYTES,
            DEFAULT_BOUNDARY_MIN_PREFIX_TOKENS,
            DEFAULT_BOUNDARY_MAX_TAIL_TOKENS,
        )
    }

    /// Deterministic 128-bit BLAKE2b digest of a token ID sequence, matching Python
    /// `MessageBoundaryCache.hash_tokens` (`"{len}:" + le_i32(tokens)`).
    pub fn hash_tokens_digest(token_ids: &[u32]) -> [u8; 16] {
        let mut h = Blake2b128::new();
        let header = format!("{}:", token_ids.len());
        h.update(header.as_bytes());
        for &tid in token_ids {
            h.update(&tid.to_le_bytes());
        }
        h.finalize()
    }

    /// Deterministic 128-bit integer key for `token_ids`.
    pub fn hash_tokens(token_ids: &[u32]) -> u128 {
        u128::from_be_bytes(Self::hash_tokens_digest(token_ids))
    }

    /// Deterministic 32-char lowercase hex hash for `token_ids`.
    pub fn hash_tokens_hex(token_ids: &[u32]) -> String {
        digest_to_hex(Self::hash_tokens_digest(token_ids))
    }

    /// Returns `true` iff a turn boundary with `(prefix_len, tail_len)` should be checkpointed.
    pub fn should_checkpoint(&self, prefix_len: usize, tail_len: usize) -> bool {
        prefix_len >= self.min_prefix_tokens && tail_len > 0 && tail_len <= self.max_tail_tokens
    }

    /// Inserts or replaces a turn-boundary checkpoint, evicting LRU entries as needed to enforce
    /// `max_entries` and `max_bytes`.
    pub fn put(&mut self, prefix_tokens: &[u32], payload: T, approx_bytes: usize) -> u128 {
        let digest = Self::hash_tokens_digest(prefix_tokens);
        let key = u128::from_be_bytes(digest);
        let sz = approx_bytes.max(1);

        if let Some((old_tick, old_ckpt)) = self.entries.remove(&key) {
            self.lru_order.remove(&old_tick);
            self.used_bytes = self.used_bytes.saturating_sub(old_ckpt.approx_bytes);
        }

        while (!self.entries.is_empty())
            && (self.entries.len() >= self.max_entries
                || self.used_bytes.saturating_add(sz) > self.max_bytes)
        {
            if let Some((_, oldest_key)) = self.lru_order.pop_first() {
                if let Some((_, evicted)) = self.entries.remove(&oldest_key) {
                    self.used_bytes = self.used_bytes.saturating_sub(evicted.approx_bytes);
                    self.evictions += 1;
                }
            } else {
                break;
            }
        }

        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let ckpt = BoundaryCheckpoint {
            prefix_hash: key,
            prefix_hash_hex: digest_to_hex(digest),
            prefix_len: prefix_tokens.len(),
            payload,
            approx_bytes: sz,
        };
        self.entries.insert(key, (tick, ckpt));
        self.lru_order.insert(tick, key);
        self.used_bytes = self.used_bytes.saturating_add(sz);
        key
    }

    /// Returns the longest cached turn-boundary checkpoint matching `full_tokens` among
    /// `boundary_positions`, promoting the hit to most-recently-used.
    pub fn lookup_longest_prefix(
        &mut self,
        full_tokens: &[u32],
        boundary_positions: &[usize],
    ) -> Option<&BoundaryCheckpoint<T>> {
        let mut sorted: Vec<usize> = boundary_positions
            .iter()
            .copied()
            .filter(|&p| p > 0 && p <= full_tokens.len())
            .collect();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        sorted.dedup();

        let mut matched_key = None;
        for pos in sorted {
            let key = Self::hash_tokens(&full_tokens[..pos]);
            if self.entries.contains_key(&key) {
                matched_key = Some(key);
                break;
            }
        }

        if let Some(key) = matched_key {
            self.tick = self.tick.wrapping_add(1);
            let new_tick = self.tick;
            if let Some((old_tick, _)) = self.entries.get_mut(&key) {
                let prev = *old_tick;
                *old_tick = new_tick;
                self.lru_order.remove(&prev);
                self.lru_order.insert(new_tick, key);
            }
            self.hits += 1;
            self.entries.get(&key).map(|(_, ckpt)| ckpt)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru_order.clear();
        self.used_bytes = 0;
    }
}

// ---------------------------------------------------------------------------
// 2. KvStreamPlan & Double-Buffered CPU Prefetch Simulator
// ---------------------------------------------------------------------------

/// Computes exact packed byte size for one `(K, V)` head row under `fmt` and `eff_group_size`.
fn format_row_bytes(fmt: KvQuantFmt, head_dim: u64, eff_group: u64) -> Option<u64> {
    if eff_group == 0 || !head_dim.is_multiple_of(eff_group) {
        return None;
    }
    let groups = head_dim / eff_group;
    let scale_bytes = groups.checked_mul(4)?; // 2 bytes/group for K + 2 bytes/group for V (f16)
    match fmt {
        KvQuantFmt::K8V4 => k8v4_bytes(head_dim, eff_group),
        KvQuantFmt::K8 => head_dim.checked_mul(2)?.checked_add(scale_bytes),
        KvQuantFmt::K4 => head_dim.checked_add(scale_bytes),
    }
}

/// Sizing and bandwidth plan for double-buffered CPU->GPU quantized KV streaming.
#[derive(Clone, Debug, PartialEq)]
pub struct KvStreamPlan {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub chunk_tokens: usize,
    pub fmt: KvQuantFmt,
    pub eff_group_size: usize,
    pub double_buffer_slots: usize,
    pub bytes_per_token_per_layer: u64,
    pub chunk_bytes_per_layer: u64,
    pub staging_vram_bytes: u64,
    pub bf16_equiv_chunk_bytes: u64,
    pub compression_ratio: f64,
}

impl KvStreamPlan {
    /// Computes an exact double-buffered KV streaming plan using `lux_verified_core::quant_pack`.
    pub fn new(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        chunk_tokens: usize,
        fmt: KvQuantFmt,
        group_size: usize,
    ) -> Result<Self, GiantError> {
        if num_layers == 0 || num_kv_heads == 0 || head_dim == 0 || chunk_tokens == 0 {
            return Err(GiantError::InvalidParameter(
                "num_layers, num_kv_heads, head_dim, and chunk_tokens must be > 0",
            ));
        }
        if !head_dim.is_multiple_of(2) && matches!(fmt, KvQuantFmt::K8V4 | KvQuantFmt::K4) {
            return Err(GiantError::InvalidParameter(
                "head_dim must be even for packed int4 formats",
            ));
        }
        let eg = eff_g(group_size as u64, head_dim as u64);
        if eg == 0 || !(head_dim as u64).is_multiple_of(eg) {
            return Err(GiantError::InvalidParameter(
                "group_size must yield a positive divisor of head_dim",
            ));
        }
        let row_bytes = format_row_bytes(fmt, head_dim as u64, eg)
            .ok_or(GiantError::InvalidParameter("row byte calculation overflow"))?;
        let bytes_per_token_per_layer = row_bytes
            .checked_mul(num_kv_heads as u64)
            .ok_or(GiantError::InvalidParameter("token byte size overflow"))?;
        let chunk_bytes_per_layer = bytes_per_token_per_layer
            .checked_mul(chunk_tokens as u64)
            .ok_or(GiantError::InvalidParameter("chunk byte size overflow"))?;
        let double_buffer_slots = 2usize;
        let staging_vram_bytes = chunk_bytes_per_layer
            .checked_mul(double_buffer_slots as u64)
            .ok_or(GiantError::InvalidParameter("staging VRAM size overflow"))?;
        let bf16_row = bf16_bytes(head_dim as u64)
            .ok_or(GiantError::InvalidParameter("bf16 byte size overflow"))?;
        let bf16_equiv_chunk_bytes = bf16_row
            .checked_mul(num_kv_heads as u64)
            .and_then(|v| v.checked_mul(chunk_tokens as u64))
            .ok_or(GiantError::InvalidParameter("bf16 chunk size overflow"))?;
        let compression_ratio =
            bf16_equiv_chunk_bytes as f64 / chunk_bytes_per_layer.max(1) as f64;

        Ok(Self {
            num_layers,
            num_kv_heads,
            head_dim,
            chunk_tokens,
            fmt,
            eff_group_size: eg as usize,
            double_buffer_slots,
            bytes_per_token_per_layer,
            chunk_bytes_per_layer,
            staging_vram_bytes,
            bf16_equiv_chunk_bytes,
            compression_ratio,
        })
    }
}

/// Telemetry counters from [`DoubleBufferedKvPrefetcher`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefetchStats {
    pub prefetches_issued: u64,
    pub prefetches_consumed: u64,
    pub overlapped_steps: u64,
    pub peak_in_flight: usize,
    pub drains: u64,
}

struct PrefetchSlot<T> {
    layer_id: usize,
    ready_event_seq: u64,
    payload: T,
}

/// Deterministic CPU simulator for Strata's dual-stream double-buffered KV prefetcher.
///
/// Models `num_slots` (default 2: ping-pong) staging buffers synchronized with monotonic
/// `ready_event` / `release_event` sequence IDs so a slot can never be overwritten before the
/// compute stream consumes and releases it.
pub struct DoubleBufferedKvPrefetcher<T> {
    slots: Vec<Option<PrefetchSlot<T>>>,
    next_slot_cursor: usize,
    event_seq: u64,
    stats: PrefetchStats,
}

impl<T> DoubleBufferedKvPrefetcher<T> {
    /// Creates a prefetcher with `num_slots >= 1` staging buffers.
    pub fn new(num_slots: usize) -> Result<Self, GiantError> {
        if num_slots == 0 {
            return Err(GiantError::InvalidParameter("num_slots must be >= 1"));
        }
        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(None);
        }
        Ok(Self {
            slots,
            next_slot_cursor: 0,
            event_seq: 0,
            stats: PrefetchStats::default(),
        })
    }

    /// Creates a standard 2-slot ping-pong double-buffered prefetcher.
    pub fn double_buffered() -> Self {
        Self {
            slots: vec![None, None],
            next_slot_cursor: 0,
            event_seq: 0,
            stats: PrefetchStats::default(),
        }
    }

    /// Number of currently occupied staging slots.
    pub fn in_flight(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Enqueues a CPU->staging upload for `layer_id` into the next free ping-pong slot.
    /// Returns the assigned `(slot_idx, ready_event_seq)` or [`GiantError::PrefetchSlotsFull`]
    /// if all staging slots are still unreleased.
    pub fn enqueue(&mut self, layer_id: usize, payload: T) -> Result<(usize, u64), GiantError> {
        let n = self.slots.len();
        let mut chosen = None;
        for offset in 0..n {
            let idx = (self.next_slot_cursor + offset) % n;
            if self.slots[idx].is_none() {
                chosen = Some(idx);
                break;
            }
        }
        let slot_idx = chosen.ok_or(GiantError::PrefetchSlotsFull)?;
        self.event_seq = self.event_seq.wrapping_add(1);
        let ready_seq = self.event_seq;
        self.slots[slot_idx] = Some(PrefetchSlot {
            layer_id,
            ready_event_seq: ready_seq,
            payload,
        });
        self.next_slot_cursor = (slot_idx + 1) % n;
        self.stats.prefetches_issued += 1;
        let inflight = self.in_flight();
        if inflight > self.stats.peak_in_flight {
            self.stats.peak_in_flight = inflight;
        }
        Ok((slot_idx, ready_seq))
    }

    /// Consumes the ready staging slot for `layer_id`, releasing the buffer for subsequent
    /// prefetches. Returns `(payload, ready_event_seq)` if present.
    pub fn consume(&mut self, layer_id: usize) -> Option<(T, u64)> {
        let pos = self
            .slots
            .iter()
            .position(|s| matches!(s, Some(slot) if slot.layer_id == layer_id))?;
        let inflight_before = self.in_flight();
        let entry = self.slots[pos].take()?;
        self.stats.prefetches_consumed += 1;
        if inflight_before >= 2 {
            self.stats.overlapped_steps += 1;
        }
        Some((entry.payload, entry.ready_event_seq))
    }

    /// Simulates a full overlapped layer pass over `layer_ids`: prefetches `layer[i+1]` into the
    /// alternate buffer before consuming `layer[i]`, guaranteeing bounded `peak_in_flight <= 2`.
    pub fn simulate_layer_pass<F>(
        &mut self,
        layer_ids: &[usize],
        mut load_layer: F,
    ) -> Result<Vec<(usize, T)>, GiantError>
    where
        F: FnMut(usize) -> Result<T, GiantError>,
    {
        if layer_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(layer_ids.len());
        self.enqueue(layer_ids[0], load_layer(layer_ids[0])?)?;
        for i in 0..layer_ids.len() {
            if i + 1 < layer_ids.len() && self.slots.len() >= 2 {
                let next_lid = layer_ids[i + 1];
                self.enqueue(next_lid, load_layer(next_lid)?)?;
            }
            let cur_lid = layer_ids[i];
            let (payload, _) = self
                .consume(cur_lid)
                .ok_or(GiantError::InvalidParameter("missing prefetched layer"))?;
            out.push((cur_lid, payload));
            if i + 1 < layer_ids.len() && self.slots.len() == 1 {
                let next_lid = layer_ids[i + 1];
                self.enqueue(next_lid, load_layer(next_lid)?)?;
            }
        }
        self.drain();
        Ok(out)
    }

    /// Drains any pending staging transfers cleanly (required on cancel, relayout, or shutdown).
    pub fn drain(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
        self.stats.drains += 1;
    }

    pub fn stats(&self) -> PrefetchStats {
        self.stats
    }
}

// ---------------------------------------------------------------------------
// 3. k8v4 Chunk Stream Wrapper over `lux_math::k8v4`
// ---------------------------------------------------------------------------

/// Multi-head, multi-token quantized KV chunk backed by `lux_math::k8v4::QuantizedKvRow`.
///
/// Layout of input/output flat slices `k` and `v`: `[num_kv_heads, seq_len, head_dim]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantizedKvChunk {
    pub fmt: KvQuantFmt,
    pub num_kv_heads: usize,
    pub seq_len: usize,
    pub head_dim: usize,
    pub eff_group_size: usize,
    /// Rows stored in `[head * seq_len + token]` order.
    pub rows: Vec<QuantizedKvRow>,
}

impl QuantizedKvChunk {
    /// Quantizes a `[num_kv_heads, seq_len, head_dim]` KV chunk via `lux_math::k8v4::quantize_kv_row`.
    pub fn quantize(
        fmt: KvQuantFmt,
        group_size: usize,
        num_kv_heads: usize,
        seq_len: usize,
        head_dim: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<Self, GiantError> {
        let expected = num_kv_heads
            .checked_mul(seq_len)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or(GiantError::InvalidParameter("chunk dimensions overflow"))?;
        if k.len() != expected || v.len() != expected {
            return Err(GiantError::ShapeMismatch(
                "k and v slice lengths must equal num_kv_heads * seq_len * head_dim",
            ));
        }
        if head_dim == 0 {
            return Err(GiantError::InvalidParameter("head_dim must be > 0"));
        }
        let n_rows = num_kv_heads * seq_len;
        let mut rows = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let off = r * head_dim;
            let qrow = quantize_kv_row(fmt, group_size, &k[off..off + head_dim], &v[off..off + head_dim])?;
            rows.push(qrow);
        }
        let eff_group_size = rows
            .first()
            .map(|r| r.eff_group_size)
            .unwrap_or_else(|| eff_g(group_size as u64, head_dim as u64) as usize);
        Ok(Self {
            fmt,
            num_kv_heads,
            seq_len,
            head_dim,
            eff_group_size,
            rows,
        })
    }

    /// Dequantizes the entire chunk back to `[num_kv_heads, seq_len, head_dim]` `f32` `(K, V)`.
    pub fn dequantize(&self) -> Result<(Vec<f32>, Vec<f32>), GiantError> {
        let total = self.num_kv_heads * self.seq_len * self.head_dim;
        let mut k_out = Vec::with_capacity(total);
        let mut v_out = Vec::with_capacity(total);
        for row in &self.rows {
            let (dk, dv) = dequantize_kv_row(row)?;
            k_out.extend_from_slice(&dk);
            v_out.extend_from_slice(&dv);
        }
        Ok((k_out, v_out))
    }

    /// Slices `[start .. end)` along the sequence dimension across all KV heads.
    pub fn slice_seq(&self, start: usize, end: usize) -> Result<Self, GiantError> {
        if start > end || end > self.seq_len {
            return Err(GiantError::InvalidParameter(
                "slice_seq bounds must satisfy start <= end <= seq_len",
            ));
        }
        let new_len = end - start;
        let mut sliced = Vec::with_capacity(self.num_kv_heads * new_len);
        for h in 0..self.num_kv_heads {
            let base = h * self.seq_len;
            for t in start..end {
                sliced.push(self.rows[base + t].clone());
            }
        }
        Ok(Self {
            fmt: self.fmt,
            num_kv_heads: self.num_kv_heads,
            seq_len: new_len,
            head_dim: self.head_dim,
            eff_group_size: self.eff_group_size,
            rows: sliced,
        })
    }

    /// Exact quantized payload size in bytes across all heads and tokens.
    pub fn nbytes(&self) -> usize {
        self.rows.iter().map(QuantizedKvRow::nbytes).sum()
    }

    /// BF16 equivalent byte size (`4 * num_kv_heads * seq_len * head_dim`).
    pub fn bf16_equiv_bytes(&self) -> u64 {
        (self.num_kv_heads as u64)
            .saturating_mul(self.seq_len as u64)
            .saturating_mul(bf16_bytes(self.head_dim as u64).unwrap_or(0))
    }

    /// Compression ratio vs. BF16 (`>= 2.4x` for `k8v4` with `head_dim=256, group_size=32`).
    pub fn compression_ratio(&self) -> f64 {
        self.bf16_equiv_bytes() as f64 / self.nbytes().max(1) as f64
    }
}

/// Streaming sequence of quantized KV chunks (`k8v4` / `k8` / `k4`) for CPU backing and prefetch.
#[derive(Clone, Debug)]
pub struct K8V4ChunkStream {
    fmt: KvQuantFmt,
    group_size: usize,
    num_kv_heads: usize,
    head_dim: usize,
    chunks: Vec<QuantizedKvChunk>,
}

impl K8V4ChunkStream {
    /// Creates an empty quantized KV chunk stream.
    pub fn new(
        fmt: KvQuantFmt,
        group_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, GiantError> {
        if num_kv_heads == 0 || head_dim == 0 || group_size == 0 {
            return Err(GiantError::InvalidParameter(
                "num_kv_heads, head_dim, and group_size must be > 0",
            ));
        }
        Ok(Self {
            fmt,
            group_size,
            num_kv_heads,
            head_dim,
            chunks: Vec::new(),
        })
    }

    /// Quantizes and appends a chunk of shape `[num_kv_heads, seq_len, head_dim]`, returning its
    /// chunk index.
    pub fn push_chunk(
        &mut self,
        seq_len: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<usize, GiantError> {
        let chunk = QuantizedKvChunk::quantize(
            self.fmt,
            self.group_size,
            self.num_kv_heads,
            seq_len,
            self.head_dim,
            k,
            v,
        )?;
        let idx = self.chunks.len();
        self.chunks.push(chunk);
        Ok(idx)
    }

    pub fn get_chunk(&self, idx: usize) -> Option<&QuantizedKvChunk> {
        self.chunks.get(idx)
    }

    pub fn dequantize_chunk(&self, idx: usize) -> Result<(Vec<f32>, Vec<f32>), GiantError> {
        let chunk = self
            .chunks
            .get(idx)
            .ok_or(GiantError::InvalidParameter("chunk index out of range"))?;
        chunk.dequantize()
    }

    pub fn num_chunks(&self) -> usize {
        self.chunks.len()
    }

    pub fn total_tokens(&self) -> usize {
        self.chunks.iter().map(|c| c.seq_len).sum()
    }

    pub fn total_bytes(&self) -> usize {
        self.chunks.iter().map(QuantizedKvChunk::nbytes).sum()
    }

    pub fn bf16_equiv_bytes(&self) -> u64 {
        self.chunks
            .iter()
            .map(QuantizedKvChunk::bf16_equiv_bytes)
            .sum()
    }

    pub fn compression_ratio(&self) -> f64 {
        self.bf16_equiv_bytes() as f64 / self.total_bytes().max(1) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    #[test]
    fn blake2b_128_deterministic_rfc_vectors() {
        // Known RFC 7693 / Python `hashlib.blake2b(b"", digest_size=16).hexdigest()`
        assert_eq!(
            digest_to_hex(blake2b_128_bytes(b"")),
            "cae66941d9efbd404e4d88758ea67670"
        );
        // Python `hashlib.blake2b(b"abc", digest_size=16).hexdigest()`
        assert_eq!(
            digest_to_hex(blake2b_128_bytes(b"abc")),
            "cf4ab791c62b8d2b2109c90275287816"
        );
        // Cross-language parity with Python `MessageBoundaryCache.hash_tokens([0, 1, 2, 3])`
        assert_eq!(
            MessageBoundaryCache::<()>::hash_tokens_hex(&[0, 1, 2, 3]),
            "7b03396af51065c3b5e27715d5f6974c"
        );
        // Multi-block input (> 128 bytes) exercises non-final compress path deterministically.
        let long_a = vec![0x42u8; 300];
        let long_b = vec![0x42u8; 300];
        let mut long_c = vec![0x42u8; 300];
        long_c[299] = 0x43;
        assert_eq!(blake2b_128_bytes(&long_a), blake2b_128_bytes(&long_b));
        assert_ne!(blake2b_128_bytes(&long_a), blake2b_128_bytes(&long_c));
    }

    #[test]
    fn message_boundary_cache_lru_hit_longest_prefix_and_eviction() {
        let mut mbc = MessageBoundaryCache::new(2, 250, 16, 8);
        assert!(mbc.should_checkpoint(20, 4));
        assert!(!mbc.should_checkpoint(8, 4));
        assert!(!mbc.should_checkpoint(20, 0));
        assert!(!mbc.should_checkpoint(20, 9));

        let toks: Vec<u32> = (0..24).collect();
        let h1 = mbc.put(&toks[..20], "turn1", 100);
        assert_eq!(h1, MessageBoundaryCache::<&str>::hash_tokens(&toks[..20]));

        // Editing the final 4 tokens still hits the turn-boundary checkpoint at pos=20!
        let mut edited = toks[..20].to_vec();
        edited.extend_from_slice(&[99, 98, 97, 96]);
        let hit = mbc.lookup_longest_prefix(&edited, &[10, 20]).unwrap();
        assert_eq!(hit.prefix_len, 20);
        assert_eq!(hit.payload, "turn1");
        assert_eq!(mbc.hits(), 1);
        assert_eq!(mbc.misses(), 0);

        // Insert a second entry (at pos=16), then touch pos=20 so pos=16 becomes LRU!
        let p2: Vec<u32> = (100..116).collect();
        mbc.put(&p2, "turn2", 100);
        assert_eq!(mbc.len(), 2);
        assert_eq!(mbc.used_bytes(), 200);
        assert!(mbc.lookup_longest_prefix(&edited, &[20]).is_some());

        // Inserting a third entry must evict "turn2" (LRU), preserving "turn1"!
        let p3: Vec<u32> = (200..218).collect();
        mbc.put(&p3, "turn3", 100);
        assert_eq!(mbc.len(), 2);
        assert_eq!(mbc.evictions(), 1);
        assert!(mbc.lookup_longest_prefix(&edited, &[20]).is_some());
        assert!(mbc.lookup_longest_prefix(&p2, &[16]).is_none());
        assert!(mbc.lookup_longest_prefix(&p3, &[18]).is_some());
        assert_eq!(mbc.misses(), 1);

        // Byte-budget eviction: adding 200-byte entry into 250-byte cap evicts both 100-byte entries
        let p4: Vec<u32> = (300..320).collect();
        mbc.put(&p4, "large_turn", 200);
        assert_eq!(mbc.len(), 1);
        assert_eq!(mbc.used_bytes(), 200);
    }

    #[test]
    fn kv_stream_plan_and_double_buffered_prefetch_simulator() {
        // 48L Qwen3.8-FN style: 2 KV heads, head_dim=256, chunk=32, k8v4, group_size=32
        let plan = KvStreamPlan::new(48, 2, 256, 32, KvQuantFmt::K8V4, 32).unwrap();
        assert_eq!(plan.eff_group_size, 32);
        assert_eq!(plan.double_buffer_slots, 2);
        assert!(
            plan.compression_ratio >= 2.4,
            "expected >=2.4x k8v4 compression, got {}",
            plan.compression_ratio
        );
        assert_eq!(plan.staging_vram_bytes, 2 * plan.chunk_bytes_per_layer);

        // Double-buffered simulator enforces max 2 in-flight slots & overlaps N-1 layers
        let mut pf = DoubleBufferedKvPrefetcher::<Vec<u8>>::double_buffered();
        pf.enqueue(0, vec![10]).unwrap();
        pf.enqueue(1, vec![11]).unwrap();
        // 3rd concurrent enqueue before release must fail with PrefetchSlotsFull!
        assert_eq!(pf.enqueue(2, vec![12]), Err(GiantError::PrefetchSlotsFull));
        let (p0, seq0) = pf.consume(0).unwrap();
        assert_eq!(p0, vec![10]);
        assert_eq!(seq0, 1);
        pf.enqueue(2, vec![12]).unwrap();
        pf.drain();
        assert_eq!(pf.in_flight(), 0);

        // Full 6-layer simulated overlapped pass
        let mut sim = DoubleBufferedKvPrefetcher::<usize>::double_buffered();
        let layers = [3, 7, 11, 15, 19, 23];
        let results = sim
            .simulate_layer_pass(&layers, |lid| Ok(lid * 100))
            .unwrap();
        assert_eq!(
            results,
            vec![
                (3, 300),
                (7, 700),
                (11, 1100),
                (15, 1500),
                (19, 1900),
                (23, 2300)
            ]
        );
        let st = sim.stats();
        assert_eq!(st.prefetches_issued, 6);
        assert_eq!(st.prefetches_consumed, 6);
        assert_eq!(st.overlapped_steps, 5);
        assert_eq!(st.peak_in_flight, 2);
    }

    #[test]
    fn k8v4_chunk_stream_roundtrip_slice_and_compression_ratio() {
        let num_kv_heads = 4;
        let seq_len = 16;
        let head_dim = 256;
        let n = num_kv_heads * seq_len * head_dim;
        // Deterministic pseudo-normal signal without external RNG crates
        let k: Vec<f32> = (0..n)
            .map(|i| (((i * 73 + 19) % 251) as f32 - 125.0) * 0.02)
            .collect();
        let v: Vec<f32> = (0..n)
            .map(|i| (((i * 41 + 7) % 199) as f32 - 99.0) * 0.025)
            .collect();

        let mut stream = K8V4ChunkStream::new(KvQuantFmt::K8V4, 32, num_kv_heads, head_dim).unwrap();
        let idx0 = stream.push_chunk(seq_len, &k, &v).unwrap();
        assert_eq!(idx0, 0);
        assert_eq!(stream.num_chunks(), 1);
        assert_eq!(stream.total_tokens(), seq_len);
        assert!(
            stream.compression_ratio() >= 2.4,
            "expected >=2.4x k8v4 vs BF16, got {}",
            stream.compression_ratio()
        );

        let (dk, dv) = stream.dequantize_chunk(0).unwrap();
        let k_cos = cosine_sim(&k, &dk);
        let v_cos = cosine_sim(&v, &dv);
        assert!(k_cos > 0.999, "expected K cosine > 0.999, got {k_cos}");
        assert!(v_cos > 0.985, "expected V cosine > 0.985, got {v_cos}");

        // Sequence slicing preserves head structure and exact byte accounting
        let sliced = stream.get_chunk(0).unwrap().slice_seq(4, 12).unwrap();
        assert_eq!(sliced.seq_len, 8);
        assert_eq!(sliced.nbytes() * 2, stream.get_chunk(0).unwrap().nbytes());

        // K8 and K4 modes also round-trip cleanly with expected compression ordering (K4 > K8V4 > K8)
        let q_k8 =
            QuantizedKvChunk::quantize(KvQuantFmt::K8, 32, num_kv_heads, seq_len, head_dim, &k, &v)
                .unwrap();
        let q_k4 =
            QuantizedKvChunk::quantize(KvQuantFmt::K4, 32, num_kv_heads, seq_len, head_dim, &k, &v)
                .unwrap();
        assert!(q_k4.compression_ratio() > stream.compression_ratio());
        assert!(stream.compression_ratio() > q_k8.compression_ratio());
        assert!(q_k8.dequantize().is_ok());
        assert!(q_k4.dequantize().is_ok());
    }
}

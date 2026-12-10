//! v0.8 Compatibility `RaggedKVCache` (`torch_core/ragged_kv.py`, `Lux.Exec.Ragged`).
//!
//! Incorporates all audited v1.0 formal-verification decisions:
//! - **C4 / D7**: Stores direct effective post-RoPE key `E = sum_i p_i R(p_i) k_i` per slot so
//!   Semigroup parent composition and residual recomposition form a rotation-free additive monoid
//!   `(m, m·E, m·v)` with zero `mu_k` drift and exact Zero-Breaker convex hull at 1M+ positions.
//! - **D8**: Explicit decode clock (`decode_step`) incremented via [`RaggedKVCache::advance_decode_clock`]
//!   and [`RaggedKVCache::step_circuit_breaker`] so hysteresis TTL advances deterministically.
//! - **D9**: Separated non-positive background gate (`compressed_bg_gate <= 0.0`) kept independent
//!   of per-slot `log(m) + tier_bias` so gating is uniformly applied to all compressed slots
//!   (including newly appended/demoted blocks) and is bit-exact reversible without BF16 re-rounding.
//! - **D13**: Prefill and append strictly enforce `batch_size == 1`.
//! - Selective `k8v4` / `k8` / `k4` / `bf16` / `f32` / `none` CPU raw backing store, speculative
//!   `rollback_tokens`, `promote_to_raw`, `demote_to_tier2`, and exact FP64 attention forward.

use std::collections::{BTreeMap, BTreeSet};

use lux_math::float_bits::round_to_bf16;
use lux_math::k8v4::{dequantize_kv_row, quantize_kv_row, KvQuantFmt, QuantizedKvRow};
use lux_math::rope::apply_rope_partial;
use lux_verified_core::descriptor::{
    pack_checked, unpack, PageDesc, FLAG_CIRCUIT_PROMOTED, FLAG_DUAL_SLOT, TIER_COARSE_16,
    TIER_RAW,
};

use crate::adapter::{validate_non_positive_gate, CompressedBlock, PhotonLayerAdapter};
use crate::semigroup_v08::{ResidualParent, SemigroupCompactor, SemigroupParentBlock};
use crate::{KvError, RelBiasFn};

/// Backing store representation for closed raw blocks (`ragged_kv.py:331`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackingFormat {
    F32,
    Bf16,
    K8V4,
    K8,
    K4,
    None,
}

impl BackingFormat {
    pub fn parse(name: &str) -> Result<Self, KvError> {
        match name {
            "f32" => Ok(Self::F32),
            "bf16" => Ok(Self::Bf16),
            "k8v4" => Ok(Self::K8V4),
            "k8" => Ok(Self::K8),
            "k4" => Ok(Self::K4),
            "none" => Ok(Self::None),
            _ => Err(KvError::InvalidParameter("unsupported backing_format")),
        }
    }
}

/// Per-step attention diagnostics feeding Mid-Decode Re-Routing & Circuit Breaker.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionDiagnostics {
    pub mean_entropy: f64,
    pub compressed_block_max_attn: BTreeMap<usize, f64>,
}

/// Stored raw block payload on CPU backing store (exact or `k8v4`-quantized).
#[derive(Clone, Debug)]
enum RawBackingPayload {
    Exact {
        keys_pre: Vec<f32>, // [H_kv, C_b, D]
        values: Vec<f32>,
    },
    Quantized {
        /// `[H_kv * C_b]` quantized rows (one per `(h_kv, token)`).
        rows: Vec<QuantizedKvRow>,
    },
}

#[derive(Clone, Debug)]
struct RawBlockStore {
    positions: Vec<u64>,
    payload: RawBackingPayload,
    num_kv_heads: usize,
    head_dim: usize,
}

impl RawBlockStore {
    fn materialize(&self) -> Result<(Vec<f64>, Vec<f64>), KvError> {
        match &self.payload {
            RawBackingPayload::Exact { keys_pre, values } => Ok((
                keys_pre.iter().map(|&x| f64::from(x)).collect(),
                values.iter().map(|&x| f64::from(x)).collect(),
            )),
            RawBackingPayload::Quantized { rows } => {
                let total = self.num_kv_heads * self.positions.len() * self.head_dim;
                let mut k_out = Vec::with_capacity(total);
                let mut v_out = Vec::with_capacity(total);
                for row in rows {
                    let (dk, dv) = dequantize_kv_row(row)?;
                    k_out.extend(dk.into_iter().map(f64::from));
                    v_out.extend(dv.into_iter().map(f64::from));
                }
                Ok((k_out, v_out))
            }
        }
    }

    fn nbytes(&self) -> usize {
        let pos_b = self.positions.len() * 8;
        match &self.payload {
            RawBackingPayload::Exact { keys_pre, values } => {
                (keys_pre.len() + values.len()) * 4 + pos_b
            }
            RawBackingPayload::Quantized { rows } => {
                rows.iter().map(QuantizedKvRow::nbytes).sum::<usize>() + pos_b
            }
        }
    }
}

/// Configuration for [`RaggedKVCache`].
#[derive(Clone, Debug)]
pub struct RaggedConfig {
    pub block_size: usize,
    pub sink_tokens: usize,
    pub recent_window_tokens: usize,
    pub dual_slot: bool,
    pub hysteresis_ttl: u64,
    pub breaker_thresh: f64,
    pub breaker_consecutive: usize,
    pub backing_format: BackingFormat,
    pub backing_quant_group_size: usize,
    pub compact_group: usize,
}

impl Default for RaggedConfig {
    fn default() -> Self {
        Self {
            block_size: 32,
            sink_tokens: 4,
            recent_window_tokens: 128,
            dual_slot: true,
            hysteresis_ttl: 16,
            breaker_thresh: 0.45,
            breaker_consecutive: 3,
            backing_format: BackingFormat::K8V4,
            backing_quant_group_size: 32,
            compact_group: 1,
        }
    }
}

type RawResidentEntry = (Vec<f64>, Vec<f64>, Vec<u64>);

/// Single-layer v0.8 compatibility `RaggedKVCache` (`B = 1`, D7/D8/D9/D13).
pub struct RaggedKVCache {
    cfg: RaggedConfig,
    adapter: PhotonLayerAdapter,

    // D9: separated non-positive compressed background gate (<= 0.0, bit-exact reversible!)
    compressed_bg_gate: f64,

    // D8: explicit decode step clock
    decode_step: u64,
    total_tokens: usize,

    // Sink & Staging Tail: per `h_kv`, contiguous `[T, D]`
    sink_k: Vec<Vec<f64>>,
    sink_v: Vec<Vec<f64>>,
    sink_pos: Vec<u64>,

    tail_k: Vec<Vec<f64>>,
    tail_v: Vec<Vec<f64>>,
    tail_pos: Vec<u64>,

    // Closed blocks backed by verified 64-bit PageDesc
    descriptors: Vec<u64>,
    raw_backing: BTreeMap<usize, RawBlockStore>,
    raw_resident: BTreeMap<usize, RawResidentEntry>,
    compressed_t2: Vec<CompressedBlock>,
    raw_bids: BTreeSet<usize>,

    // Semigroup parent blocks (when `compact_group > 1`)
    parents: Vec<SemigroupParentBlock>,

    promoted_step: BTreeMap<usize, u64>,
    high_attn_streak: BTreeMap<usize, usize>,
}

impl RaggedKVCache {
    pub fn new(cfg: RaggedConfig, adapter: PhotonLayerAdapter) -> Result<Self, KvError> {
        adapter.validate_invariants()?;
        if cfg.block_size == 0 || cfg.block_size > 255 {
            return Err(KvError::InvalidParameter(
                "block_size must be in 1..=255",
            ));
        }
        if cfg.compact_group == 0 {
            return Err(KvError::InvalidParameter("compact_group must be >= 1"));
        }
        let h_kv = adapter.num_kv_heads;
        let tau_bg = adapter.tau_bg;
        Ok(Self {
            cfg,
            adapter,
            compressed_bg_gate: tau_bg,
            decode_step: 0,
            total_tokens: 0,
            sink_k: vec![Vec::new(); h_kv],
            sink_v: vec![Vec::new(); h_kv],
            sink_pos: Vec::new(),
            tail_k: vec![Vec::new(); h_kv],
            tail_v: vec![Vec::new(); h_kv],
            tail_pos: Vec::new(),
            descriptors: Vec::new(),
            raw_backing: BTreeMap::new(),
            raw_resident: BTreeMap::new(),
            compressed_t2: Vec::new(),
            raw_bids: BTreeSet::new(),
            parents: Vec::new(),
            promoted_step: BTreeMap::new(),
            high_attn_streak: BTreeMap::new(),
        })
    }

    pub fn config(&self) -> &RaggedConfig {
        &self.cfg
    }

    pub fn adapter(&self) -> &PhotonLayerAdapter {
        &self.adapter
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn num_closed_blocks(&self) -> usize {
        self.descriptors.len()
    }

    pub fn num_parents(&self) -> usize {
        self.parents.len()
    }

    pub fn sink_len(&self) -> usize {
        self.sink_pos.len()
    }

    pub fn tail_len(&self) -> usize {
        self.tail_pos.len()
    }

    pub fn decode_step(&self) -> u64 {
        self.decode_step
    }

    /// D8: Explicitly advances the decode clock by 1 step so hysteresis TTL progresses.
    pub fn advance_decode_clock(&mut self) {
        self.decode_step = self.decode_step.saturating_add(1);
    }

    /// D9: Returns the current separated compressed background gate (`<= 0.0`).
    pub fn compressed_background_gate(&self) -> f64 {
        self.compressed_bg_gate
    }

    /// D9: Sets the separated compressed background gate (`<= 0.0`), preserving Zero-Breaker 0.0000%
    /// and bit-exact reversibility with zero BF16 re-rounding.
    pub fn set_compressed_background_gate(&mut self, gate_bias: f64) -> Result<(), KvError> {
        validate_non_positive_gate(gate_bias)?;
        self.compressed_bg_gate = gate_bias;
        Ok(())
    }

    pub fn descriptor(&self, block_id: usize) -> Result<PageDesc, KvError> {
        let word = *self
            .descriptors
            .get(block_id)
            .ok_or(KvError::OutOfRange("block_id >= num_closed_blocks"))?;
        Ok(unpack(word))
    }

    pub fn compressed_block(&self, block_id: usize) -> Option<&CompressedBlock> {
        self.compressed_t2.get(block_id)
    }

    pub fn parent_block(&self, parent_id: usize) -> Option<&SemigroupParentBlock> {
        self.parents.get(parent_id)
    }

    pub fn raw_backing_bytes(&self) -> usize {
        self.raw_backing.values().map(RawBlockStore::nbytes).sum()
    }

    pub fn is_raw_resident(&self, block_id: usize) -> bool {
        self.raw_bids.contains(&block_id)
    }

    /// Appends a pre-RoPE K/V chunk `[B, H_kv, L, D]` (D13 enforces `batch_size == 1`).
    ///
    /// Returns the list of newly closed block IDs.
    pub fn append_kv(
        &mut self,
        keys_pre: &[f64],
        values: &[f64],
        positions: &[u64],
        batch_size: usize,
        defer_demote: bool,
    ) -> Result<Vec<usize>, KvError> {
        if batch_size != 1 {
            return Err(KvError::InvalidParameter(
                "RaggedKVCache enforces batch_size == 1 (decision D13)",
            ));
        }
        let len = positions.len();
        if len == 0 {
            return Ok(Vec::new());
        }
        let h_kv = self.adapter.num_kv_heads;
        let d = self.adapter.spec.head_dim;
        if keys_pre.len() != h_kv * len * d || values.len() != h_kv * len * d {
            return Err(KvError::ShapeMismatch(
                "keys_pre/values length != H_kv * L * D",
            ));
        }

        self.total_tokens += len;
        let mut cursor = 0usize;
        let mut newly_closed = Vec::new();

        // 1. Pinned Sink
        let cur_sink = self.sink_pos.len();
        if cur_sink < self.cfg.sink_tokens && cursor < len {
            let take = (self.cfg.sink_tokens - cur_sink).min(len - cursor);
            for h in 0..h_kv {
                let base = h * len * d;
                self.sink_k[h].extend_from_slice(&keys_pre[base + cursor * d..base + (cursor + take) * d]);
                self.sink_v[h].extend_from_slice(&values[base + cursor * d..base + (cursor + take) * d]);
            }
            self.sink_pos.extend_from_slice(&positions[cursor..cursor + take]);
            cursor += take;
        }

        // 2. Append remainder to Staging Tail
        if cursor < len {
            for h in 0..h_kv {
                let base = h * len * d;
                self.tail_k[h].extend_from_slice(&keys_pre[base + cursor * d..base + len * d]);
                self.tail_v[h].extend_from_slice(&values[base + cursor * d..base + len * d]);
            }
            self.tail_pos.extend_from_slice(&positions[cursor..len]);
        }

        // 3. Close complete blocks of size `block_size`
        let c_b = self.cfg.block_size;
        while self.tail_pos.len() >= c_b {
            let bid = self.descriptors.len();
            let mut blk_k = Vec::with_capacity(h_kv * c_b * d);
            let mut blk_v = Vec::with_capacity(h_kv * c_b * d);
            for h in 0..h_kv {
                blk_k.extend_from_slice(&self.tail_k[h][..c_b * d]);
                blk_v.extend_from_slice(&self.tail_v[h][..c_b * d]);
                self.tail_k[h].drain(..c_b * d);
                self.tail_v[h].drain(..c_b * d);
            }
            let blk_pos: Vec<u64> = self.tail_pos.drain(..c_b).collect();

            // Compress into D7 direct-E + relative-phase record
            let comp = self
                .adapter
                .compress_block(&blk_k, &blk_v, &blk_pos, bid, self.cfg.dual_slot)?;
            self.compressed_t2.push(comp);

            // Store optional CPU raw backing (exact or selective k8v4/k8/k4)
            if self.cfg.backing_format != BackingFormat::None {
                let store = self.build_raw_store(&blk_k, &blk_v, &blk_pos)?;
                self.raw_backing.insert(bid, store);
            }

            // Newly closed block starts resident in Tier-0 Raw
            self.raw_resident.insert(bid, (blk_k, blk_v, blk_pos));
            self.raw_bids.insert(bid);
            let word = pack_checked(bid as u64, u64::from(TIER_RAW), c_b as u64, 0)
                .ok_or(KvError::Overflow)?;
            self.descriptors.push(word);
            newly_closed.push(bid);
        }

        // 4. Flush complete Semigroup parents when `compact_group > 1`
        self.flush_semigroup_parents()?;

        // 5. Demote blocks outside recent window unless deferred
        if !defer_demote {
            let _ = self.demote_old_blocks()?;
        }

        Ok(newly_closed)
    }

    fn build_raw_store(
        &self,
        keys_pre: &[f64],
        values: &[f64],
        positions: &[u64],
    ) -> Result<RawBlockStore, KvError> {
        let h_kv = self.adapter.num_kv_heads;
        let d = self.adapter.spec.head_dim;
        let c_b = positions.len();
        let payload = match self.cfg.backing_format {
            BackingFormat::F32 => RawBackingPayload::Exact {
                keys_pre: keys_pre.iter().map(|&x| x as f32).collect(),
                values: values.iter().map(|&x| x as f32).collect(),
            },
            BackingFormat::Bf16 => RawBackingPayload::Exact {
                keys_pre: keys_pre.iter().map(|&x| round_to_bf16(x as f32)).collect(),
                values: values.iter().map(|&x| round_to_bf16(x as f32)).collect(),
            },
            BackingFormat::K8V4 | BackingFormat::K8 | BackingFormat::K4 => {
                let qfmt = match self.cfg.backing_format {
                    BackingFormat::K8V4 => KvQuantFmt::K8V4,
                    BackingFormat::K8 => KvQuantFmt::K8,
                    BackingFormat::K4 => KvQuantFmt::K4,
                    _ => unreachable!(),
                };
                let n_rows = h_kv * c_b;
                let mut rows = Vec::with_capacity(n_rows);
                for r in 0..n_rows {
                    let kf: Vec<f32> = keys_pre[r * d..(r + 1) * d]
                        .iter()
                        .map(|&x| x as f32)
                        .collect();
                    let vf: Vec<f32> = values[r * d..(r + 1) * d]
                        .iter()
                        .map(|&x| x as f32)
                        .collect();
                    rows.push(quantize_kv_row(
                        qfmt,
                        self.cfg.backing_quant_group_size,
                        &kf,
                        &vf,
                    )?);
                }
                RawBackingPayload::Quantized { rows }
            }
            BackingFormat::None => unreachable!(),
        };
        Ok(RawBlockStore {
            positions: positions.to_vec(),
            payload,
            num_kv_heads: h_kv,
            head_dim: d,
        })
    }

    fn flush_semigroup_parents(&mut self) -> Result<(), KvError> {
        let g = self.cfg.compact_group;
        if g <= 1 {
            return Ok(());
        }
        let target_parents = self.descriptors.len() / g;
        while self.parents.len() < target_parents {
            let pid = self.parents.len();
            let c0 = pid * g;
            let c1 = c0 + g;
            let children: Vec<&CompressedBlock> =
                (c0..c1).map(|bid| &self.compressed_t2[bid]).collect();
            let parent = SemigroupCompactor::compose_parent(
                &children,
                pid,
                self.adapter.num_kv_heads,
                &self.adapter.spec,
                &self.adapter.omega,
            )?;
            self.parents.push(parent);
        }
        Ok(())
    }

    /// Applies deferred demotions after attention + speculative rollback complete.
    pub fn finalize_demotions(&mut self) -> Result<bool, KvError> {
        self.demote_old_blocks()
    }

    fn demote_old_blocks(&mut self) -> Result<bool, KvError> {
        let recent_blocks = (self.cfg.recent_window_tokens / self.cfg.block_size).max(1);
        let cutoff = self.descriptors.len().saturating_sub(recent_blocks);
        if cutoff == 0 || self.raw_bids.is_empty() {
            return Ok(false);
        }
        let candidates: Vec<usize> = self
            .raw_bids
            .iter()
            .copied()
            .take_while(|&bid| bid < cutoff)
            .collect();
        let mut changed = false;
        for bid in candidates {
            let desc = unpack(self.descriptors[bid]);
            if desc.tier == TIER_RAW
                && (desc.flags & FLAG_CIRCUIT_PROMOTED) == 0
                && self.demote_to_tier2(bid, false)?
            {
                changed = true;
            }
        }
        Ok(changed)
    }

    /// Rolls back `num_reject` speculative draft tokens from Staging Tail and, if crossing block
    /// boundaries, reopens closed blocks into Staging Tail (`ragged_kv.py:977-1036`).
    pub fn rollback_tokens(&mut self, num_reject: usize) -> Result<(), KvError> {
        if num_reject == 0 {
            return Ok(());
        }
        let h_kv = self.adapter.num_kv_heads;
        let d = self.adapter.spec.head_dim;
        let c_b = self.cfg.block_size;

        let mut rem = num_reject;
        self.total_tokens = self.total_tokens.saturating_sub(rem);

        // 1. Trim Staging Tail
        let tail_n = self.tail_pos.len();
        if tail_n > 0 {
            if rem < tail_n {
                let keep = tail_n - rem;
                for h in 0..h_kv {
                    self.tail_k[h].truncate(keep * d);
                    self.tail_v[h].truncate(keep * d);
                }
                self.tail_pos.truncate(keep);
                return Ok(());
            }
            rem -= tail_n;
            for h in 0..h_kv {
                self.tail_k[h].clear();
                self.tail_v[h].clear();
            }
            self.tail_pos.clear();
        }

        // 2. Reopen closed blocks if rejection crossed block boundary
        while rem > 0 && !self.descriptors.is_empty() {
            let bid = self.descriptors.len() - 1;
            self.descriptors.pop();
            self.compressed_t2.pop();
            let raw_store = self.raw_backing.remove(&bid);
            let res = self.raw_resident.remove(&bid);
            self.raw_bids.remove(&bid);
            self.promoted_step.remove(&bid);
            self.high_attn_streak.remove(&bid);

            if rem >= c_b {
                rem -= c_b;
                continue;
            }
            let keep = c_b - rem;
            let (bk, bv, bp) = if let Some(r) = res {
                r
            } else if let Some(rs) = raw_store {
                let (k, v) = rs.materialize()?;
                (k, v, rs.positions)
            } else {
                return Err(KvError::InvalidParameter(
                    "cannot reopen rolled-back block without raw resident or backing store",
                ));
            };
            for h in 0..h_kv {
                let off = h * c_b * d;
                self.tail_k[h].extend_from_slice(&bk[off..off + keep * d]);
                self.tail_v[h].extend_from_slice(&bv[off..off + keep * d]);
            }
            self.tail_pos.extend_from_slice(&bp[..keep]);
            rem = 0;
        }

        // 3. Prune any Semigroup parents whose children were rolled back
        if self.cfg.compact_group > 1 {
            let valid_p = self.descriptors.len() / self.cfg.compact_group;
            self.parents.truncate(valid_p);
        }
        Ok(())
    }

    /// Promotes closed block `block_id` from CPU backing store to Tier-0 Raw resident.
    pub fn promote_to_raw(
        &mut self,
        block_id: usize,
        circuit_breaker: bool,
    ) -> Result<bool, KvError> {
        if block_id >= self.descriptors.len() {
            return Err(KvError::OutOfRange("block_id >= num_closed_blocks"));
        }
        if !self.raw_resident.contains_key(&block_id) {
            let Some(store) = self.raw_backing.get(&block_id) else {
                return Ok(false);
            };
            let (rk, rv) = store.materialize()?;
            self.raw_resident
                .insert(block_id, (rk, rv, store.positions.clone()));
        }
        let flags = if circuit_breaker {
            FLAG_CIRCUIT_PROMOTED
        } else {
            0
        };
        let word = pack_checked(
            block_id as u64,
            u64::from(TIER_RAW),
            self.cfg.block_size as u64,
            u64::from(flags),
        )
        .ok_or(KvError::Overflow)?;
        self.descriptors[block_id] = word;
        self.raw_bids.insert(block_id);
        self.promoted_step.insert(block_id, self.decode_step);
        Ok(true)
    }

    /// Demotes closed block `block_id` back to Tier-2 Compressed, respecting D8 hysteresis TTL
    /// unless `force == true`.
    pub fn demote_to_tier2(&mut self, block_id: usize, force: bool) -> Result<bool, KvError> {
        if block_id >= self.descriptors.len() {
            return Err(KvError::OutOfRange("block_id >= num_closed_blocks"));
        }
        if !force {
            if let Some(&pstep) = self.promoted_step.get(&block_id) {
                if self.decode_step.saturating_sub(pstep) < self.cfg.hysteresis_ttl {
                    return Ok(false);
                }
            }
        }
        self.raw_resident.remove(&block_id);
        self.raw_bids.remove(&block_id);
        let flags = if self.cfg.dual_slot { FLAG_DUAL_SLOT } else { 0 };
        let slots = if self.cfg.dual_slot { 2u64 } else { 1u64 };
        let word = pack_checked(
            block_id as u64,
            u64::from(TIER_COARSE_16),
            slots,
            u64::from(flags),
        )
        .ok_or(KvError::Overflow)?;
        self.descriptors[block_id] = word;
        Ok(true)
    }

    /// Steps the Circuit Breaker (advancing the D8 decode clock by 1) and auto-promotes
    /// compressed blocks whose attention exceeds `breaker_thresh` for `breaker_consecutive` steps.
    pub fn step_circuit_breaker(
        &mut self,
        comp_attn: &BTreeMap<usize, f64>,
    ) -> Result<Vec<usize>, KvError> {
        self.advance_decode_clock();
        let mut promoted = Vec::new();
        let existing: Vec<usize> = self.high_attn_streak.keys().copied().collect();
        for bid in existing {
            if !comp_attn.contains_key(&bid) {
                self.high_attn_streak.insert(bid, 0);
            }
        }
        for (&bid, &w) in comp_attn {
            if w > self.cfg.breaker_thresh {
                let streak = self.high_attn_streak.entry(bid).or_insert(0);
                *streak += 1;
                if *streak >= self.cfg.breaker_consecutive {
                    if self.promote_to_raw(bid, true)? {
                        promoted.push(bid);
                    }
                    self.high_attn_streak.insert(bid, 0);
                }
            } else {
                self.high_attn_streak.insert(bid, 0);
            }
        }
        Ok(promoted)
    }

    fn parent_raw_count(&self, parent_id: usize) -> usize {
        let g = self.cfg.compact_group;
        let c0 = parent_id * g;
        let c1 = c0 + g;
        (c0..c1).filter(|b| self.raw_bids.contains(b)).count()
    }

    /// Exact count of active resident KV slots (Sink + Tier-0 Raw + Semigroup Parents/Residuals + Tail).
    pub fn resident_slot_count(&self) -> usize {
        let n_sink = self.sink_pos.len();
        let n_tail = self.tail_pos.len();
        let n_raw = self.raw_bids.len() * self.cfg.block_size;
        let s_per = if self.cfg.dual_slot && self.cfg.block_size >= 2 {
            2
        } else {
            1
        };
        if self.cfg.compact_group <= 1 {
            let n_comp = self.descriptors.len().saturating_sub(self.raw_bids.len());
            return n_sink + n_tail + n_raw + n_comp * s_per;
        }
        let g = self.cfg.compact_group;
        let mut full_raw_parents = 0usize;
        for pid in 0..self.parents.len() {
            if self.parent_raw_count(pid) == g {
                full_raw_parents += 1;
            }
        }
        let n_active_parents = self.parents.len() - full_raw_parents;
        let n_trailing_cold = (self.parents.len() * g..self.descriptors.len())
            .filter(|b| !self.raw_bids.contains(b))
            .count();
        n_sink + n_tail + n_raw + (n_active_parents + n_trailing_cold) * s_per
    }

    /// Exact total Softmax token mass across Sink + Raw + Intact Parents + Residuals + Trailing + Tail.
    pub fn verify_total_token_mass(&self) -> Result<f64, KvError> {
        let mut mass =
            (self.sink_pos.len() + self.tail_pos.len() + self.raw_bids.len() * self.cfg.block_size)
                as f64;
        if self.cfg.compact_group <= 1 {
            for (bid, rec) in self.compressed_t2.iter().enumerate() {
                if !self.raw_bids.contains(&bid) {
                    mass += rec.m1[0] + rec.m2.as_ref().map_or(0.0, |v| v[0]);
                }
            }
            return Ok(mass);
        }
        let g = self.cfg.compact_group;
        for (pid, parent) in self.parents.iter().enumerate() {
            let rc = self.parent_raw_count(pid);
            if rc == 0 {
                mass += parent.m1[0] + parent.m2.as_ref().map_or(0.0, |v| v[0]);
            } else if rc < g {
                match SemigroupCompactor::recompose_residual_parent(
                    pid,
                    g,
                    &self.compressed_t2,
                    &self.raw_bids,
                    self.adapter.num_kv_heads,
                    &self.adapter.spec,
                    &self.adapter.omega,
                )? {
                    ResidualParent::Empty => {}
                    ResidualParent::SingleLeaf(leaf) => {
                        mass += leaf.m1[0] + leaf.m2.as_ref().map_or(0.0, |v| v[0]);
                    }
                    ResidualParent::Composed(res_p) => {
                        mass += res_p.m1[0] + res_p.m2.as_ref().map_or(0.0, |v| v[0]);
                    }
                }
            }
        }
        for bid in self.parents.len() * g..self.descriptors.len() {
            if !self.raw_bids.contains(&bid) {
                let rec = &self.compressed_t2[bid];
                mass += rec.m1[0] + rec.m2.as_ref().map_or(0.0, |v| v[0]);
            }
        }
        Ok(mass)
    }

    /// Exact FP64 online-softmax Ragged Attention forward (`B = 1`, D7/D9/D13).
    ///
    /// - `q_pre`: `[num_q_heads, q_len, head_dim]` pre-RoPE queries
    /// - `q_pos`: `[q_len]`
    /// - Uses D7 direct `e1_eff` / `e2_eff` effective post-RoPE keys and D9 separated
    ///   `compressed_bg_gate` applied uniformly to all compressed slots.
    pub fn attention_forward(
        &self,
        q_pre: &[f64],
        q_pos: &[u64],
        causal: bool,
        attn_sink_logits: Option<&[f64]>,
        rel_bias_fn: Option<RelBiasFn<'_>>,
    ) -> Result<(Vec<f64>, AttentionDiagnostics), KvError> {
        let q_len = q_pos.len();
        let h_q = self.adapter.num_q_heads;
        let h_kv = self.adapter.num_kv_heads;
        let d = self.adapter.spec.head_dim;
        if q_len == 0 {
            return Ok((
                Vec::new(),
                AttentionDiagnostics {
                    mean_entropy: 0.0,
                    compressed_block_max_attn: BTreeMap::new(),
                },
            ));
        }
        if q_pre.len() != h_q * q_len * d {
            return Err(KvError::ShapeMismatch("q_pre length != H_q * Q * D"));
        }
        if let Some(s) = attn_sink_logits {
            if s.len() != h_q && s.len() != h_q * q_len {
                return Err(KvError::ShapeMismatch(
                    "attn_sink_logits length must be H_q or H_q * Q",
                ));
            }
        }

        let group = h_q / h_kv;
        let spec = &self.adapter.spec;
        let omega = &self.adapter.omega;
        let inv_sqrt_d = 1.0f64 / (d as f64).sqrt();
        let tier_bias = self.adapter.get_full_tier_bias();

        // Pre-rotate queries in f64 (D6)
        let mut q_rot = Vec::with_capacity(h_q * q_len * d);
        for hq in 0..h_q {
            for (qi, &qp) in q_pos.iter().enumerate() {
                let off = (hq * q_len + qi) * d;
                q_rot.extend_from_slice(&apply_rope_partial(
                    &q_pre[off..off + d],
                    qp as f64,
                    spec,
                    Some(omega),
                )?);
            }
        }

        // Collect active compressed entries `(rep_bid, end_pos, p_bar, e1, v1, m1, opt(e2, v2, m2))`
        struct ActiveComp {
            rep_bid: usize,
            end_pos: u64,
            p_bar_round: u64,
            e1: Vec<f64>,
            v1: Vec<f64>,
            m1: Vec<f64>,
            e2: Option<Vec<f64>>,
            v2: Option<Vec<f64>>,
            m2: Option<Vec<f64>>,
        }
        let mut active_comps: Vec<ActiveComp> = Vec::new();
        if self.cfg.compact_group <= 1 {
            for (bid, rec) in self.compressed_t2.iter().enumerate() {
                if !self.raw_bids.contains(&bid) {
                    active_comps.push(ActiveComp {
                        rep_bid: bid,
                        end_pos: rec.end_pos,
                        p_bar_round: rec.p_bar.round().max(0.0) as u64,
                        e1: rec.e1_eff.clone(),
                        v1: rec.v1.clone(),
                        m1: rec.m1.clone(),
                        e2: rec.e2_eff.clone(),
                        v2: rec.v2.clone(),
                        m2: rec.m2.clone(),
                    });
                }
            }
        } else {
            let g = self.cfg.compact_group;
            for (pid, parent) in self.parents.iter().enumerate() {
                let rc = self.parent_raw_count(pid);
                if rc == 0 {
                    active_comps.push(ActiveComp {
                        rep_bid: parent.child_start_bid,
                        end_pos: parent.end_pos,
                        p_bar_round: parent.p_bar.round().max(0.0) as u64,
                        e1: parent.e1_eff.clone(),
                        v1: parent.v1.clone(),
                        m1: parent.m1.clone(),
                        e2: parent.e2_eff.clone(),
                        v2: parent.v2.clone(),
                        m2: parent.m2.clone(),
                    });
                } else if rc < g {
                    match SemigroupCompactor::recompose_residual_parent(
                        pid,
                        g,
                        &self.compressed_t2,
                        &self.raw_bids,
                        h_kv,
                        spec,
                        omega,
                    )? {
                        ResidualParent::Empty => {}
                        ResidualParent::SingleLeaf(leaf) => {
                            active_comps.push(ActiveComp {
                                rep_bid: leaf.block_id,
                                end_pos: leaf.end_pos,
                                p_bar_round: leaf.p_bar.round().max(0.0) as u64,
                                e1: leaf.e1_eff,
                                v1: leaf.v1,
                                m1: leaf.m1,
                                e2: leaf.e2_eff,
                                v2: leaf.v2,
                                m2: leaf.m2,
                            });
                        }
                        ResidualParent::Composed(rp) => {
                            active_comps.push(ActiveComp {
                                rep_bid: rp.child_start_bid,
                                end_pos: rp.end_pos,
                                p_bar_round: rp.p_bar.round().max(0.0) as u64,
                                e1: rp.e1_eff,
                                v1: rp.v1,
                                m1: rp.m1,
                                e2: rp.e2_eff,
                                v2: rp.v2,
                                m2: rp.m2,
                            });
                        }
                    }
                }
            }
            for bid in self.parents.len() * g..self.descriptors.len() {
                if !self.raw_bids.contains(&bid) {
                    let rec = &self.compressed_t2[bid];
                    active_comps.push(ActiveComp {
                        rep_bid: bid,
                        end_pos: rec.end_pos,
                        p_bar_round: rec.p_bar.round().max(0.0) as u64,
                        e1: rec.e1_eff.clone(),
                        v1: rec.v1.clone(),
                        m1: rec.m1.clone(),
                        e2: rec.e2_eff.clone(),
                        v2: rec.v2.clone(),
                        m2: rec.m2.clone(),
                    });
                }
            }
        }

        let mut out = vec![0.0f64; h_q * q_len * d];
        let mut ent_sum = 0.0f64;
        let mut comp_max_attn: BTreeMap<usize, f64> = BTreeMap::new();

        for hq in 0..h_q {
            let hkv = hq / group;
            let t2_bias = tier_bias[hq * 4 + (TIER_COARSE_16 as usize)];

            for (qi, &qp) in q_pos.iter().enumerate() {
                let q_idx = hq * q_len + qi;
                let q_r = &q_rot[q_idx * d..(q_idx + 1) * d];

                let mut logits: Vec<f64> = Vec::new();
                let mut vals: Vec<&[f64]> = Vec::new();
                let mut comp_ranges: Vec<(usize, usize, usize)> = Vec::new();

                // 1. Pinned Sink (Raw)
                for (ti, &sp) in self.sink_pos.iter().enumerate() {
                    if causal && sp > qp {
                        continue;
                    }
                    let kr = apply_rope_partial(
                        &self.sink_k[hkv][ti * d..(ti + 1) * d],
                        sp as f64,
                        spec,
                        Some(omega),
                    )?;
                    let dot: f64 = q_r.iter().zip(kr.iter()).map(|(a, b)| a * b).sum();
                    let mut l = dot * inv_sqrt_d;
                    if let Some(rb) = rel_bias_fn {
                        l += f64::from(rb(hq, qp, sp));
                    }
                    logits.push(l);
                    vals.push(&self.sink_v[hkv][ti * d..(ti + 1) * d]);
                }

                // 2a. Tier-0 Raw resident blocks (sorted by bid)
                for &bid in &self.raw_bids {
                    let (rk, rv, rpos) = self
                        .raw_resident
                        .get(&bid)
                        .ok_or(KvError::OutOfRange("missing raw_resident entry"))?;
                    let c_b = rpos.len();
                    for (ti, &rp) in rpos.iter().enumerate() {
                        if causal && rp > qp {
                            continue;
                        }
                        let off = (hkv * c_b + ti) * d;
                        let kr = apply_rope_partial(&rk[off..off + d], rp as f64, spec, Some(omega))?;
                        let dot: f64 = q_r.iter().zip(kr.iter()).map(|(a, b)| a * b).sum();
                        let mut l = dot * inv_sqrt_d;
                        if let Some(rb) = rel_bias_fn {
                            l += f64::from(rb(hq, qp, rp));
                        }
                        logits.push(l);
                        vals.push(&rv[off..off + d]);
                    }
                }

                // 2b. Compressed blocks / Semigroup parents / residuals using D7 direct `E` + D9 separated gate
                for ac in &active_comps {
                    if causal && ac.end_pos > qp {
                        continue;
                    }
                    let start_idx = logits.len();
                    let e1 = &ac.e1[hkv * d..(hkv + 1) * d];
                    let dot1: f64 = q_r.iter().zip(e1.iter()).map(|(a, b)| a * b).sum();
                    let mut l1 =
                        dot1 * inv_sqrt_d + ac.m1[hkv].max(1e-9).ln() + t2_bias + self.compressed_bg_gate;
                    if let Some(rb) = rel_bias_fn {
                        l1 += f64::from(rb(hq, qp, ac.p_bar_round));
                    }
                    logits.push(l1);
                    vals.push(&ac.v1[hkv * d..(hkv + 1) * d]);

                    if let (Some(e2_all), Some(v2_all), Some(m2_all)) =
                        (ac.e2.as_ref(), ac.v2.as_ref(), ac.m2.as_ref())
                    {
                        let e2 = &e2_all[hkv * d..(hkv + 1) * d];
                        let dot2: f64 = q_r.iter().zip(e2.iter()).map(|(a, b)| a * b).sum();
                        let mut l2 = dot2 * inv_sqrt_d
                            + m2_all[hkv].max(1e-9).ln()
                            + t2_bias
                            + self.compressed_bg_gate;
                        if let Some(rb) = rel_bias_fn {
                            l2 += f64::from(rb(hq, qp, ac.p_bar_round));
                        }
                        logits.push(l2);
                        vals.push(&v2_all[hkv * d..(hkv + 1) * d]);
                    }
                    comp_ranges.push((ac.rep_bid, start_idx, logits.len()));
                }

                // 3. Staging Tail (Raw)
                for (ti, &tp) in self.tail_pos.iter().enumerate() {
                    if causal && tp > qp {
                        continue;
                    }
                    let kr = apply_rope_partial(
                        &self.tail_k[hkv][ti * d..(ti + 1) * d],
                        tp as f64,
                        spec,
                        Some(omega),
                    )?;
                    let dot: f64 = q_r.iter().zip(kr.iter()).map(|(a, b)| a * b).sum();
                    let mut l = dot * inv_sqrt_d;
                    if let Some(rb) = rel_bias_fn {
                        l += f64::from(rb(hq, qp, tp));
                    }
                    logits.push(l);
                    vals.push(&self.tail_v[hkv][ti * d..(ti + 1) * d]);
                }

                let sink_l = attn_sink_logits.map(|s| {
                    if s.len() == h_q {
                        s[hq]
                    } else {
                        s[q_idx]
                    }
                });
                let mut max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if let Some(sl) = sink_l {
                    max_l = max_l.max(sl);
                }
                if !max_l.is_finite() {
                    continue;
                }
                let mut probs: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
                let mut denom: f64 = probs.iter().copied().sum();
                if let Some(sl) = sink_l {
                    denom += (sl - max_l).exp();
                }
                let denom = denom.max(1e-12);
                for p in &mut probs {
                    *p /= denom;
                }

                let out_sl = &mut out[q_idx * d..(q_idx + 1) * d];
                for (p, v_sl) in probs.iter().zip(vals.iter()) {
                    for j in 0..d {
                        out_sl[j] += p * v_sl[j];
                    }
                }

                if qi + 1 == q_len {
                    let ent: f64 = probs
                        .iter()
                        .map(|&p| if p > 0.0 { -p * p.max(1e-12).ln() } else { 0.0 })
                        .sum();
                    ent_sum += ent;
                    for (bid, i0, i1) in comp_ranges {
                        let mx = probs[i0..i1].iter().copied().fold(0.0f64, f64::max);
                        let e = comp_max_attn.entry(bid).or_insert(0.0);
                        if mx > *e {
                            *e = mx;
                        }
                    }
                }
            }
        }

        Ok((
            out,
            AttentionDiagnostics {
                mean_entropy: ent_sum / (h_q as f64),
                compressed_block_max_attn: comp_max_attn,
            },
        ))
    }
}

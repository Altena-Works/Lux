//! 2D Multi-Resolution Ragged KV Page Table (`engine/page_table.py`, `Lux.Exec.Descriptor`).
//!
//! Backed directly by `lux_verified_core::descriptor::PageDesc` (64-bit packed
//! `tier:2b | flags:6b | slots:8b | phys:48b`) with exact staging tail, CPU backing store,
//! hysteresis TTL, and Circuit Breaker promotion.

use std::collections::BTreeMap;

use lux_math::convex_guard::{assemble_effective_post_rope_key, compress_key_convex_post_rope};
use lux_math::dual_slot::{compute_dual_slot_weights, hard_one_peak_weights};
use lux_math::rope::{yarn_frequencies, RoPESpec};
use lux_verified_core::descriptor::{
    pack_checked, unpack, PageDesc, FLAG_CIRCUIT_PROMOTED, FLAG_DUAL_SLOT, TIER_COARSE_16,
    TIER_RAW,
};

use crate::KvError;

/// Exact Raw KV block stored in the CPU backing store (`page_table.py:85-92`).
#[derive(Clone, Debug, PartialEq)]
pub struct RawBlockRecord {
    pub block_id: usize,
    pub start_pos: u64,
    /// `[num_kv_heads, block_size, head_dim]` pre-RoPE keys in `f64`.
    pub keys_pre: Vec<f64>,
    /// `[num_kv_heads, block_size, head_dim]` values in `f64`.
    pub values: Vec<f64>,
    /// `[block_size]` token positions.
    pub positions: Vec<u64>,
}

/// Compressed Tier-2 block record (relative-phase + separated DC + D7 effective post-RoPE keys).
#[derive(Clone, Debug, PartialEq)]
pub struct CompressedBlockRecord {
    pub block_id: usize,
    pub start_pos: u64,
    pub block_size: usize,
    pub p_bar: f64,
    pub dual_slot: bool,
    /// `[num_kv_heads, head_dim]`
    pub k1_rel: Vec<f64>,
    /// `[num_kv_heads, head_dim]`
    pub v1: Vec<f64>,
    /// `[num_kv_heads, num_pairs]`
    pub psi1_cos: Vec<f64>,
    /// `[num_kv_heads, num_pairs]`
    pub psi1_sin: Vec<f64>,
    /// `[num_kv_heads]`
    pub m1: Vec<f64>,
    /// D7 direct effective post-RoPE key `E_1 = sum_i p1_i R(p_i) k_i` `[num_kv_heads, head_dim]`.
    pub e1_eff: Vec<f64>,
    pub k2_rel: Option<Vec<f64>>,
    pub v2: Option<Vec<f64>>,
    pub psi2_cos: Option<Vec<f64>>,
    pub psi2_sin: Option<Vec<f64>>,
    pub m2: Option<Vec<f64>>,
    pub e2_eff: Option<Vec<f64>>,
    pub peak_offset_u8: Option<Vec<u8>>,
}

/// Configuration for [`PageTable`].
#[derive(Clone, Debug)]
pub struct PageTableConfig {
    pub layer_id: usize,
    pub num_kv_heads: usize,
    pub spec: RoPESpec,
    pub block_size: usize,
    pub sink_tokens: usize,
    pub recent_window_tokens: usize,
    pub dual_slot: bool,
    pub hard_one_peak: bool,
    pub hysteresis_ttl: u64,
    pub breaker_attn_thresh: f64,
    pub breaker_consecutive: usize,
}

impl PageTableConfig {
    pub fn new(layer_id: usize, num_kv_heads: usize, spec: RoPESpec) -> Self {
        Self {
            layer_id,
            num_kv_heads,
            spec,
            block_size: 16,
            sink_tokens: 4,
            recent_window_tokens: 64,
            dual_slot: true,
            hard_one_peak: false,
            hysteresis_ttl: 16,
            breaker_attn_thresh: 0.45,
            breaker_consecutive: 3,
        }
    }
}

/// Single-layer 2D Ragged KV Page Table backed by verified 64-bit [`PageDesc`] words
/// (`engine/page_table.py:95-343`).
pub struct PageTable {
    cfg: PageTableConfig,
    /// `[num_kv_heads, head_dim]`
    mu_k: Vec<f64>,
    /// `[num_kv_heads, head_dim]`
    mu_v: Vec<f64>,
    omega: Vec<f64>,

    sink_k: Vec<Vec<f64>>,
    sink_v: Vec<Vec<f64>>,
    sink_pos: Vec<u64>,

    tail_k: Vec<Vec<f64>>,
    tail_v: Vec<Vec<f64>>,
    tail_pos: Vec<u64>,

    descriptors: Vec<u64>,
    raw_backing: BTreeMap<usize, RawBlockRecord>,
    compressed_tier2: BTreeMap<usize, CompressedBlockRecord>,
    promoted_step: BTreeMap<usize, u64>,
    high_attn_streak: BTreeMap<usize, usize>,
    step: u64,
    total_tokens: usize,
}

impl PageTable {
    pub fn new(cfg: PageTableConfig, mu_k: Vec<f64>, mu_v: Vec<f64>) -> Result<Self, KvError> {
        cfg.spec.validate()?;
        if cfg.num_kv_heads == 0 || cfg.block_size == 0 {
            return Err(KvError::InvalidParameter(
                "num_kv_heads and block_size must be > 0",
            ));
        }
        if cfg.block_size > 255 {
            return Err(KvError::InvalidParameter(
                "block_size must fit in 8-bit PageDesc slots field (<= 255)",
            ));
        }
        if cfg.dual_slot && cfg.block_size < 2 {
            return Err(KvError::InvalidParameter(
                "dual_slot requires block_size >= 2",
            ));
        }
        let expected_mu = cfg.num_kv_heads * cfg.spec.head_dim;
        if mu_k.len() != expected_mu || mu_v.len() != expected_mu {
            return Err(KvError::ShapeMismatch(
                "mu_k/mu_v length != num_kv_heads * head_dim",
            ));
        }
        let omega = yarn_frequencies(&cfg.spec)?;
        let h = cfg.num_kv_heads;
        Ok(Self {
            cfg,
            mu_k,
            mu_v,
            omega,
            sink_k: vec![Vec::new(); h],
            sink_v: vec![Vec::new(); h],
            sink_pos: Vec::new(),
            tail_k: vec![Vec::new(); h],
            tail_v: vec![Vec::new(); h],
            tail_pos: Vec::new(),
            descriptors: Vec::new(),
            raw_backing: BTreeMap::new(),
            compressed_tier2: BTreeMap::new(),
            promoted_step: BTreeMap::new(),
            high_attn_streak: BTreeMap::new(),
            step: 0,
            total_tokens: 0,
        })
    }

    pub fn config(&self) -> &PageTableConfig {
        &self.cfg
    }

    pub fn spec(&self) -> &RoPESpec {
        &self.cfg.spec
    }

    pub fn num_kv_heads(&self) -> usize {
        self.cfg.num_kv_heads
    }

    pub fn mu_k(&self) -> &[f64] {
        &self.mu_k
    }

    pub fn mu_v(&self) -> &[f64] {
        &self.mu_v
    }

    pub fn omega(&self) -> &[f64] {
        &self.omega
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn staging_tail_len(&self) -> usize {
        self.tail_pos.len()
    }

    pub fn num_closed_blocks(&self) -> usize {
        self.descriptors.len()
    }

    pub fn decode_step(&self) -> u64 {
        self.step
    }

    /// Explicitly advances the hysteresis clock by 1 decode step (D8).
    pub fn advance_step(&mut self) {
        self.step = self.step.saturating_add(1);
    }

    pub fn raw_descriptors(&self) -> &[u64] {
        &self.descriptors
    }

    pub fn descriptor(&self, block_id: usize) -> Result<PageDesc, KvError> {
        let word = *self
            .descriptors
            .get(block_id)
            .ok_or(KvError::OutOfRange("block_id >= num_closed_blocks"))?;
        Ok(unpack(word))
    }

    pub fn raw_block(&self, block_id: usize) -> Option<&RawBlockRecord> {
        self.raw_backing.get(&block_id)
    }

    pub fn compressed_block(&self, block_id: usize) -> Option<&CompressedBlockRecord> {
        self.compressed_tier2.get(&block_id)
    }

    /// Returns `(sink_k[H, S, D], sink_v[H, S, D], sink_pos[S])`.
    pub fn get_sink_raw(&self) -> (Vec<f64>, Vec<f64>, &[u64]) {
        let s = self.sink_pos.len();
        let d = self.cfg.spec.head_dim;
        let mut sk = Vec::with_capacity(self.cfg.num_kv_heads * s * d);
        let mut sv = Vec::with_capacity(self.cfg.num_kv_heads * s * d);
        for h in 0..self.cfg.num_kv_heads {
            sk.extend_from_slice(&self.sink_k[h]);
            sv.extend_from_slice(&self.sink_v[h]);
        }
        (sk, sv, &self.sink_pos)
    }

    /// Returns `(tail_k[H, T, D], tail_v[H, T, D], tail_pos[T])`.
    pub fn get_tail_raw(&self) -> (Vec<f64>, Vec<f64>, &[u64]) {
        let t = self.tail_pos.len();
        let d = self.cfg.spec.head_dim;
        let mut tk = Vec::with_capacity(self.cfg.num_kv_heads * t * d);
        let mut tv = Vec::with_capacity(self.cfg.num_kv_heads * t * d);
        for h in 0..self.cfg.num_kv_heads {
            tk.extend_from_slice(&self.tail_k[h]);
            tv.extend_from_slice(&self.tail_v[h]);
        }
        (tk, tv, &self.tail_pos)
    }

    /// Appends one token's pre-RoPE K and V of shape `[num_kv_heads, head_dim]`.
    pub fn append_token(
        &mut self,
        k_pre: &[f64],
        v: &[f64],
        position: u64,
    ) -> Result<(), KvError> {
        let h_kv = self.cfg.num_kv_heads;
        let d = self.cfg.spec.head_dim;
        if k_pre.len() != h_kv * d || v.len() != h_kv * d {
            return Err(KvError::ShapeMismatch(
                "k_pre/v length != num_kv_heads * head_dim",
            ));
        }
        self.total_tokens += 1;

        if self.sink_pos.len() < self.cfg.sink_tokens {
            for h in 0..h_kv {
                self.sink_k[h].extend_from_slice(&k_pre[h * d..(h + 1) * d]);
                self.sink_v[h].extend_from_slice(&v[h * d..(h + 1) * d]);
            }
            self.sink_pos.push(position);
            return Ok(());
        }

        for h in 0..h_kv {
            self.tail_k[h].extend_from_slice(&k_pre[h * d..(h + 1) * d]);
            self.tail_v[h].extend_from_slice(&v[h * d..(h + 1) * d]);
        }
        self.tail_pos.push(position);

        if self.tail_pos.len() == self.cfg.block_size {
            let bid = self.descriptors.len();
            let c_b = self.cfg.block_size;
            let mut keys_pre = Vec::with_capacity(h_kv * c_b * d);
            let mut values = Vec::with_capacity(h_kv * c_b * d);
            for h in 0..h_kv {
                keys_pre.extend_from_slice(&self.tail_k[h]);
                values.extend_from_slice(&self.tail_v[h]);
                self.tail_k[h].clear();
                self.tail_v[h].clear();
            }
            let positions = std::mem::take(&mut self.tail_pos);
            let raw = RawBlockRecord {
                block_id: bid,
                start_pos: positions[0],
                keys_pre,
                values,
                positions,
            };
            let comp = self.compress_block(&raw)?;
            let word = pack_checked(
                bid as u64,
                u64::from(TIER_RAW),
                c_b as u64,
                0,
            )
            .ok_or(KvError::Overflow)?;
            self.raw_backing.insert(bid, raw);
            self.compressed_tier2.insert(bid, comp);
            self.descriptors.push(word);
            self.demote_outside_recent_window()?;
        }
        Ok(())
    }

    fn compress_block(&self, raw: &RawBlockRecord) -> Result<CompressedBlockRecord, KvError> {
        let h_kv = self.cfg.num_kv_heads;
        let c_b = self.cfg.block_size;
        let d = self.cfg.spec.head_dim;
        let m_pairs = self.cfg.spec.num_pairs();
        let pos_f: Vec<f64> = raw.positions.iter().map(|&p| p as f64).collect();
        let center = pos_f.iter().copied().sum::<f64>() / (c_b as f64);

        let mut k1_rel = Vec::with_capacity(h_kv * d);
        let mut v1 = Vec::with_capacity(h_kv * d);
        let mut psi1_cos = Vec::with_capacity(h_kv * m_pairs);
        let mut psi1_sin = Vec::with_capacity(h_kv * m_pairs);
        let mut m1 = Vec::with_capacity(h_kv);
        let mut e1_eff = Vec::with_capacity(h_kv * d);

        let mut k2_rel = if self.cfg.dual_slot {
            Some(Vec::with_capacity(h_kv * d))
        } else {
            None
        };
        let mut v2 = if self.cfg.dual_slot {
            Some(Vec::with_capacity(h_kv * d))
        } else {
            None
        };
        let mut psi2_cos = if self.cfg.dual_slot {
            Some(Vec::with_capacity(h_kv * m_pairs))
        } else {
            None
        };
        let mut psi2_sin = if self.cfg.dual_slot {
            Some(Vec::with_capacity(h_kv * m_pairs))
        } else {
            None
        };
        let mut m2 = if self.cfg.dual_slot {
            Some(Vec::with_capacity(h_kv))
        } else {
            None
        };
        let mut e2_eff = if self.cfg.dual_slot {
            Some(Vec::with_capacity(h_kv * d))
        } else {
            None
        };
        let mut peak_u8 = if self.cfg.dual_slot && self.cfg.hard_one_peak {
            Some(Vec::with_capacity(h_kv))
        } else {
            None
        };

        for h in 0..h_kv {
            let k_h = &raw.keys_pre[h * c_b * d..(h + 1) * c_b * d];
            let v_h = &raw.values[h * c_b * d..(h + 1) * c_b * d];
            let mu_h = &self.mu_k[h * d..(h + 1) * d];

            // Salience: ||k_i - mu_k||_2
            let mut sal = Vec::with_capacity(c_b);
            for t in 0..c_b {
                let mut sq = 0.0f64;
                for j in 0..d {
                    let diff = k_h[t * d + j] - mu_h[j];
                    sq += diff * diff;
                }
                sal.push(sq.sqrt());
            }

            if !self.cfg.dual_slot {
                let w_u = vec![1.0 / (c_b as f64); c_b];
                let c1 = compress_key_convex_post_rope(
                    k_h,
                    &pos_f,
                    &w_u,
                    mu_h,
                    &self.cfg.spec,
                    Some(center),
                    Some(&self.omega),
                )?;
                let e1 = assemble_effective_post_rope_key(
                    &c1.k_rel,
                    &c1.psi_cos,
                    &c1.psi_sin,
                    mu_h,
                    center,
                    &self.cfg.spec,
                    Some(&self.omega),
                )?;
                k1_rel.extend_from_slice(&c1.k_rel);
                psi1_cos.extend_from_slice(&c1.psi_cos);
                psi1_sin.extend_from_slice(&c1.psi_sin);
                e1_eff.extend_from_slice(&e1);
                m1.push(c_b as f64);
                let mut vm = vec![0.0f64; d];
                for (t, &wt) in w_u.iter().enumerate() {
                    for j in 0..d {
                        vm[j] += wt * v_h[t * d + j];
                    }
                }
                v1.extend_from_slice(&vm);
            } else {
                let dsw = if self.cfg.hard_one_peak {
                    let (w, pk) = hard_one_peak_weights(&sal)?;
                    peak_u8.as_mut().expect("peak_u8").push(pk);
                    w
                } else {
                    compute_dual_slot_weights(&sal, 1.0)?
                };
                let c1 = compress_key_convex_post_rope(
                    k_h,
                    &pos_f,
                    &dsw.p1,
                    mu_h,
                    &self.cfg.spec,
                    Some(center),
                    Some(&self.omega),
                )?;
                let c2 = compress_key_convex_post_rope(
                    k_h,
                    &pos_f,
                    &dsw.p2,
                    mu_h,
                    &self.cfg.spec,
                    Some(center),
                    Some(&self.omega),
                )?;
                let e1 = assemble_effective_post_rope_key(
                    &c1.k_rel,
                    &c1.psi_cos,
                    &c1.psi_sin,
                    mu_h,
                    center,
                    &self.cfg.spec,
                    Some(&self.omega),
                )?;
                let e2 = assemble_effective_post_rope_key(
                    &c2.k_rel,
                    &c2.psi_cos,
                    &c2.psi_sin,
                    mu_h,
                    center,
                    &self.cfg.spec,
                    Some(&self.omega),
                )?;
                k1_rel.extend_from_slice(&c1.k_rel);
                psi1_cos.extend_from_slice(&c1.psi_cos);
                psi1_sin.extend_from_slice(&c1.psi_sin);
                e1_eff.extend_from_slice(&e1);
                m1.push(dsw.m1);

                k2_rel.as_mut().unwrap().extend_from_slice(&c2.k_rel);
                psi2_cos.as_mut().unwrap().extend_from_slice(&c2.psi_cos);
                psi2_sin.as_mut().unwrap().extend_from_slice(&c2.psi_sin);
                e2_eff.as_mut().unwrap().extend_from_slice(&e2);
                m2.as_mut().unwrap().push(dsw.m2);

                let mut vm1 = vec![0.0f64; d];
                let mut vm2 = vec![0.0f64; d];
                for t in 0..c_b {
                    let w1 = dsw.p1[t];
                    let w2 = dsw.p2[t];
                    for j in 0..d {
                        let vj = v_h[t * d + j];
                        vm1[j] += w1 * vj;
                        vm2[j] += w2 * vj;
                    }
                }
                v1.extend_from_slice(&vm1);
                v2.as_mut().unwrap().extend_from_slice(&vm2);
            }
        }

        Ok(CompressedBlockRecord {
            block_id: raw.block_id,
            start_pos: raw.start_pos,
            block_size: c_b,
            p_bar: center,
            dual_slot: self.cfg.dual_slot,
            k1_rel,
            v1,
            psi1_cos,
            psi1_sin,
            m1,
            e1_eff,
            k2_rel,
            v2,
            psi2_cos,
            psi2_sin,
            m2,
            e2_eff,
            peak_offset_u8: peak_u8,
        })
    }

    fn demote_outside_recent_window(&mut self) -> Result<(), KvError> {
        let recent_blocks = (self.cfg.recent_window_tokens / self.cfg.block_size).max(1);
        let cutoff = self.descriptors.len().saturating_sub(recent_blocks);
        for bid in 0..cutoff {
            let desc = unpack(self.descriptors[bid]);
            if desc.tier == TIER_RAW && (desc.flags & FLAG_CIRCUIT_PROMOTED) == 0 {
                if let Some(&pstep) = self.promoted_step.get(&bid) {
                    if self.step.saturating_sub(pstep) < self.cfg.hysteresis_ttl {
                        continue;
                    }
                }
                let _ = self.demote_to_compressed(bid, false)?;
            }
        }
        Ok(())
    }

    /// Atomically swaps block descriptor to Tier 0 (Raw).
    pub fn promote_to_raw(&mut self, block_id: usize, circuit_breaker: bool) -> Result<(), KvError> {
        if block_id >= self.descriptors.len() {
            return Err(KvError::OutOfRange("block_id >= num_closed_blocks"));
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
        self.promoted_step.insert(block_id, self.step);
        Ok(())
    }

    /// Atomically swaps block descriptor to Tier 2 (Compressed), respecting hysteresis TTL unless `force`.
    pub fn demote_to_compressed(&mut self, block_id: usize, force: bool) -> Result<bool, KvError> {
        if block_id >= self.descriptors.len() {
            return Err(KvError::OutOfRange("block_id >= num_closed_blocks"));
        }
        if !force {
            if let Some(&pstep) = self.promoted_step.get(&block_id) {
                if self.step.saturating_sub(pstep) < self.cfg.hysteresis_ttl {
                    return Ok(false);
                }
            }
        }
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

    /// Steps the Circuit Breaker monitor and auto-promotes suspicious compressed blocks to Tier 0.
    pub fn step_circuit_breaker(
        &mut self,
        compressed_block_attn_weights: &BTreeMap<usize, f64>,
    ) -> Result<Vec<usize>, KvError> {
        self.step = self.step.saturating_add(1);
        let mut promoted = Vec::new();
        let existing_keys: Vec<usize> = self.high_attn_streak.keys().copied().collect();
        for bid in existing_keys {
            if !compressed_block_attn_weights.contains_key(&bid) {
                self.high_attn_streak.insert(bid, 0);
            }
        }
        for (&bid, &weight) in compressed_block_attn_weights {
            if weight > self.cfg.breaker_attn_thresh {
                let streak = self.high_attn_streak.entry(bid).or_insert(0);
                *streak += 1;
                if *streak >= self.cfg.breaker_consecutive {
                    self.promote_to_raw(bid, true)?;
                    promoted.push(bid);
                    self.high_attn_streak.insert(bid, 0);
                }
            } else {
                self.high_attn_streak.insert(bid, 0);
            }
        }
        Ok(promoted)
    }

    /// Exact total effective Softmax token mass across Sink + all Closed Blocks + Staging Tail.
    pub fn total_effective_mass(&self) -> f64 {
        let mut total = (self.sink_pos.len() + self.tail_pos.len()) as f64;
        for (bid, &word) in self.descriptors.iter().enumerate() {
            let desc = unpack(word);
            if desc.tier == TIER_RAW {
                total += self.cfg.block_size as f64;
            } else if let Some(rec) = self.compressed_tier2.get(&bid) {
                let m = rec.m1[0] + rec.m2.as_ref().map_or(0.0, |v| v[0]);
                total += m;
            }
        }
        total
    }
}

//! v0.9 Primary Engine: `PhotonSemigroupPagedKVCache` (`torch_core/photon_semigroup_kv.py`,
//! `Lux.Exec.PhotonSemigroup`, `Lux.Spec.PhotonSemigroup`).
//!
//! Features:
//! - Sink + exact recent tail + FIFO flush into associative leaf [`PhotonBlockSummary`] (`C -> 1..2`
//!   slots) and Semigroup parent tree (`G` children -> 1 parent via Chan's parallel variance).
//! - 2-stage hierarchical AABB upper-bound routing with `valid_mask` deduplication (prevents
//!   duplicate selection of padded tail leaves on remainder parents).
//! - Unified zero-double-counting attention forward across:
//!   - Dense (`top_k_blocks = None` or `>= num_blocks`)
//!   - Sparse local expansion + 2nd-order Cumulant / Jensen merged background (`0 < top_k_blocks < num_blocks`)
//!   - Pure merged (`drop_raw_backing = true` or `top_k_blocks = Some(0)`)
//! - Strict chunked prefill causality: modifying any future token produces bit-exact `0.0` diff on
//!   all prefix outputs across dense, sparse, and pure-merged modes.

use lux_math::float_bits::round_to_bf16;
use lux_math::semigroup_v09::{
    build_photon_block_summary, cumulant_block_logit, merge_photon_summaries_semigroup,
    PhotonBlockSummary, SummaryPrecision,
};
use lux_math::turboquant::{QuantizedTqChunk, TurboQuantCodec};
use lux_math::upper_bound::{
    score_pages_upper_bound, DigestPrecision, ReduceMode, UpperBoundMode, UpperBoundPageDigest,
};
use lux_verified_core::state_machine::{
    is_non_decreasing, n_par_sel, ps_bg_mass, ps_flush_append, ps_flush_init, ps_is_dual,
    ps_parent_count, ps_slots_per_block, BgMode, PsFlushState,
};

use crate::{KvError, RelBiasFn};

/// Byte-footprint summary matching `PhotonSemigroupPagedKVCache.nbytes_summary()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SemigroupBytesSummary {
    pub summary_bytes: usize,
    pub raw_bytes: usize,
    pub sink_tail_bytes: usize,
    pub total_bytes: usize,
}

/// Configuration for [`PhotonSemigroupPagedKVCache`].
#[derive(Clone)]
pub struct PhotonSemigroupConfig {
    pub block_size: usize,
    pub parent_group: usize,
    pub sink_tokens: usize,
    pub recent_window: usize,
    pub dual_slot: bool,
    pub bg_mode: BgMode,
    pub cumulant_clip: f32,
    pub tau_bg: f32,
    pub parent_beam: usize,
    pub hier_min_blocks: usize,
    pub use_hierarchical_routing: bool,
    pub drop_raw_backing: bool,
    pub summary_precision: SummaryPrecision,
    pub codec: Option<TurboQuantCodec>,
}

impl Default for PhotonSemigroupConfig {
    fn default() -> Self {
        Self {
            block_size: 16,
            parent_group: 16,
            sink_tokens: 64,
            recent_window: 128,
            dual_slot: false,
            bg_mode: BgMode::Cumulant,
            cumulant_clip: 4.0,
            tau_bg: 0.0,
            parent_beam: 256,
            hier_min_blocks: 8192,
            use_hierarchical_routing: true,
            drop_raw_backing: false,
            summary_precision: SummaryPrecision::Bf16,
            codec: None,
        }
    }
}

/// Deterministic descending top-k selection on `f32` scores with lowest-index tie-breaking (D12).
pub(crate) fn topk_desc_f32(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idxs: Vec<usize> = (0..scores.len()).collect();
    idxs.sort_by(|&a, &b| {
        let sa = scores[a];
        let sb = scores[b];
        sb.total_cmp(&sa).then_with(|| a.cmp(&b))
    });
    idxs.truncate(k.min(scores.len()));
    idxs
}

/// Dual-accumulator online softmax in `f64` separating exact (`acc_ex`) and rotated (`acc_rt`) values
/// so un-rotation by `R` happens ONCE at finalization by linearity.
#[derive(Clone, Debug)]
pub(crate) struct DualOnlineSoftmax {
    pub m: f64,
    pub l: f64,
    pub acc_ex: Vec<f64>,
    pub acc_rt: Vec<f64>,
}

impl DualOnlineSoftmax {
    pub(crate) fn new(head_dim: usize, attn_sink: Option<f32>) -> Self {
        match attn_sink {
            Some(s) => Self {
                m: f64::from(s),
                l: 1.0,
                acc_ex: vec![0.0; head_dim],
                acc_rt: vec![0.0; head_dim],
            },
            None => Self {
                m: f64::NEG_INFINITY,
                l: 0.0,
                acc_ex: vec![0.0; head_dim],
                acc_rt: vec![0.0; head_dim],
            },
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, score: f64, val: &[f32], is_rot: bool) {
        if !score.is_finite() {
            return;
        }
        let m_new = self.m.max(score);
        let alpha = if self.m.is_finite() {
            (self.m - m_new).exp()
        } else {
            0.0
        };
        let p = (score - m_new).exp();
        self.l = self.l * alpha + p;
        for a in &mut self.acc_ex {
            *a *= alpha;
        }
        for a in &mut self.acc_rt {
            *a *= alpha;
        }
        let target = if is_rot {
            &mut self.acc_rt
        } else {
            &mut self.acc_ex
        };
        for (a, &v) in target.iter_mut().zip(val.iter()) {
            *a += p * f64::from(v);
        }
        self.m = m_new;
    }

    pub(crate) fn finalize(&self, codec: Option<&TurboQuantCodec>) -> Result<Vec<f32>, KvError> {
        let denom = self.l.max(1e-12);
        let d = self.acc_ex.len();
        let mut out = vec![0.0f32; d];
        if let Some(c) = codec {
            let rt_f32: Vec<f32> = self.acc_rt.iter().map(|&x| round_to_bf16(x as f32)).collect();
            let unrot = c.unrotate_vec(&rt_f32)?;
            for j in 0..d {
                out[j] = ((self.acc_ex[j] + f64::from(unrot[j])) / denom) as f32;
            }
        } else {
            for (o, &a) in out.iter_mut().zip(self.acc_ex.iter()) {
                *o = (a / denom) as f32;
            }
        }
        Ok(out)
    }
}

#[inline]
fn cast_val(x: f32, prec: SummaryPrecision) -> f32 {
    match prec {
        SummaryPrecision::F32 => x,
        SummaryPrecision::Bf16 => round_to_bf16(x),
    }
}

/// PHOTON v0.9 Hierarchical Semigroup Paged KV Cache (`photon_semigroup_kv.py:231-808`).
pub struct PhotonSemigroupPagedKVCache {
    cfg: PhotonSemigroupConfig,
    batch_size: usize,
    num_kv_heads: usize,
    head_dim: usize,
    initialized: bool,
    flush_state: PsFlushState,
    last_pos: Option<u64>,

    // Per `(b * H_kv + h)` exact sink and staging tail: each Vec holds `[T, D]`
    sink_k: Vec<Vec<f32>>,
    sink_v: Vec<Vec<f32>>,
    sink_pos: Vec<u64>,

    tail_k: Vec<Vec<f32>>,
    tail_v: Vec<Vec<f32>>,
    tail_pos: Vec<u64>,

    // Flushed leaf blocks
    leaf_chunks: Vec<PhotonBlockSummary>,
    block_pos: Vec<Vec<u64>>,
    // Raw backing when `codec.is_none()` and `!drop_raw_backing`: `[block_idx][bh]` -> `[C * D]`
    raw_k_blocks: Vec<Vec<Vec<f32>>>,
    raw_v_blocks: Vec<Vec<Vec<f32>>>,
    // TurboQuant backing when `codec.is_some()` and `!drop_raw_backing`: `[block_idx][bh]`
    tq_blocks: Vec<Vec<QuantizedTqChunk>>,

    // Consolidated views (rebuilt lazily on routing/attention)
    dirty: bool,
    leaf_all: Option<PhotonBlockSummary>,
    parent_all: Option<PhotonBlockSummary>,
}

impl PhotonSemigroupPagedKVCache {
    /// Creates a new validated `PhotonSemigroupPagedKVCache`.
    pub fn new(cfg: PhotonSemigroupConfig) -> Result<Self, KvError> {
        if cfg.block_size == 0 || cfg.parent_group == 0 {
            return Err(KvError::InvalidParameter(
                "block_size and parent_group must be >= 1",
            ));
        }
        if cfg.drop_raw_backing && cfg.bg_mode == BgMode::None {
            return Err(KvError::InvalidParameter(
                "drop_raw_backing=true requires bg_mode in (Jensen, Cumulant)",
            ));
        }
        if cfg.use_hierarchical_routing && cfg.parent_beam < 2 {
            return Err(KvError::InvalidParameter(
                "parent_beam must be >= 2 when hierarchical routing is enabled",
            ));
        }
        if !cfg.cumulant_clip.is_finite() || cfg.cumulant_clip < 0.0 || !cfg.tau_bg.is_finite() {
            return Err(KvError::InvalidParameter(
                "cumulant_clip must be finite >= 0 and tau_bg must be finite",
            ));
        }
        Ok(Self {
            cfg,
            batch_size: 0,
            num_kv_heads: 0,
            head_dim: 0,
            initialized: false,
            flush_state: ps_flush_init(),
            last_pos: None,
            sink_k: Vec::new(),
            sink_v: Vec::new(),
            sink_pos: Vec::new(),
            tail_k: Vec::new(),
            tail_v: Vec::new(),
            tail_pos: Vec::new(),
            leaf_chunks: Vec::new(),
            block_pos: Vec::new(),
            raw_k_blocks: Vec::new(),
            raw_v_blocks: Vec::new(),
            tq_blocks: Vec::new(),
            dirty: false,
            leaf_all: None,
            parent_all: None,
        })
    }

    pub fn config(&self) -> &PhotonSemigroupConfig {
        &self.cfg
    }

    pub fn total_tokens(&self) -> usize {
        self.flush_state.total as usize
    }

    pub fn num_blocks(&self) -> usize {
        self.flush_state.blocks as usize
    }

    pub fn sink_len(&self) -> usize {
        self.sink_pos.len()
    }

    pub fn tail_len(&self) -> usize {
        self.tail_pos.len()
    }

    pub fn flush_state(&self) -> PsFlushState {
        self.flush_state
    }

    pub fn effective_dual_slot(&self) -> bool {
        ps_is_dual(self.cfg.dual_slot, self.cfg.block_size as u64)
    }

    pub fn slots_per_block(&self) -> usize {
        ps_slots_per_block(self.cfg.dual_slot, self.cfg.block_size as u64) as usize
    }

    pub fn bg_mass_per_block(&self) -> usize {
        ps_bg_mass(self.cfg.dual_slot, self.cfg.block_size as u64) as usize
    }

    pub fn leaf_summary(&mut self) -> Result<Option<&PhotonBlockSummary>, KvError> {
        self.consolidate()?;
        Ok(self.leaf_all.as_ref())
    }

    pub fn parent_summary(&mut self) -> Result<Option<&PhotonBlockSummary>, KvError> {
        self.consolidate()?;
        Ok(self.parent_all.as_ref())
    }

    /// Appends post-RoPE `k_rot` and `v` of flat shape `[B, H_kv, T, D]` with positions `pos[T]`.
    pub fn append(
        &mut self,
        k_rot: &[f32],
        v: &[f32],
        pos: &[u64],
        batch_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<(), KvError> {
        let t_in = pos.len();
        if t_in == 0 {
            return Ok(());
        }
        if batch_size == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err(KvError::InvalidParameter(
                "batch_size, num_kv_heads, and head_dim must be > 0",
            ));
        }
        if !is_non_decreasing(pos) {
            return Err(KvError::NonMonotonicPositions);
        }
        if let Some(prev) = self.last_pos {
            if pos[0] < prev {
                return Err(KvError::NonMonotonicPositions);
            }
        }
        let expected = batch_size * num_kv_heads * t_in * head_dim;
        if k_rot.len() != expected || v.len() != expected {
            return Err(KvError::ShapeMismatch(
                "k_rot/v length != B * H_kv * T * D",
            ));
        }
        if let Some(codec) = &self.cfg.codec {
            if codec.dim != head_dim {
                return Err(KvError::ShapeMismatch("head_dim != codec.dim"));
            }
        }

        let bh = batch_size * num_kv_heads;
        if !self.initialized {
            self.batch_size = batch_size;
            self.num_kv_heads = num_kv_heads;
            self.head_dim = head_dim;
            self.sink_k = vec![Vec::new(); bh];
            self.sink_v = vec![Vec::new(); bh];
            self.tail_k = vec![Vec::new(); bh];
            self.tail_v = vec![Vec::new(); bh];
            self.initialized = true;
        } else if self.batch_size != batch_size
            || self.num_kv_heads != num_kv_heads
            || self.head_dim != head_dim
        {
            return Err(KvError::ShapeMismatch(
                "append shape does not match initialized cache dimensions",
            ));
        }

        let next_state = ps_flush_append(
            self.cfg.block_size as u64,
            self.cfg.sink_tokens as u64,
            self.cfg.recent_window as u64,
            self.flush_state,
            t_in as u64,
        )
        .ok_or(KvError::Overflow)?;

        let prec = self.cfg.summary_precision;
        let d = head_dim;

        // 1. Exact Sink
        let cur_sink = self.sink_pos.len();
        let take_sink = self.cfg.sink_tokens.saturating_sub(cur_sink).min(t_in);
        if take_sink > 0 {
            for h in 0..bh {
                let src_base = h * t_in * d;
                for t in 0..take_sink {
                    let tb = src_base + t * d;
                    for j in 0..d {
                        self.sink_k[h].push(cast_val(k_rot[tb + j], prec));
                        self.sink_v[h].push(cast_val(v[tb + j], prec));
                    }
                }
            }
            self.sink_pos.extend_from_slice(&pos[..take_sink]);
        }

        // 2. Exact Recent Tail
        let rem = t_in - take_sink;
        if rem > 0 {
            for h in 0..bh {
                let src_base = h * t_in * d;
                for t in take_sink..t_in {
                    let tb = src_base + t * d;
                    for j in 0..d {
                        self.tail_k[h].push(cast_val(k_rot[tb + j], prec));
                        self.tail_v[h].push(cast_val(v[tb + j], prec));
                    }
                }
            }
            self.tail_pos.extend_from_slice(&pos[take_sink..]);
        }

        // 3. FIFO Flush completed leaf blocks beyond `recent_window`
        let avail = self.tail_pos.len().saturating_sub(self.cfg.recent_window);
        let n_new = avail / self.cfg.block_size;
        if n_new > 0 {
            let c_sz = self.cfg.block_size;
            let n_tok = n_new * c_sz;

            // Assemble contiguous `[B, H_kv, n_new, C, D]` for summary construction
            let mut fk_flat = Vec::with_capacity(bh * n_tok * d);
            let mut fv_flat = Vec::with_capacity(bh * n_tok * d);
            for h in 0..bh {
                fk_flat.extend_from_slice(&self.tail_k[h][..n_tok * d]);
                fv_flat.extend_from_slice(&self.tail_v[h][..n_tok * d]);
            }

            let summ = build_photon_block_summary(
                &fk_flat,
                &fv_flat,
                batch_size,
                num_kv_heads,
                n_new,
                c_sz,
                d,
                self.cfg.dual_slot,
                prec,
            )?;
            self.leaf_chunks.push(summ);

            for b in 0..n_new {
                let p0 = b * c_sz;
                self.block_pos.push(self.tail_pos[p0..p0 + c_sz].to_vec());

                if !self.cfg.drop_raw_backing {
                    if let Some(codec) = &self.cfg.codec {
                        let mut per_h = Vec::with_capacity(bh);
                        for h in 0..bh {
                            let k_sl = &self.tail_k[h][p0 * d..(p0 + c_sz) * d];
                            let v_sl = &self.tail_v[h][p0 * d..(p0 + c_sz) * d];
                            per_h.push(codec.quantize_kv(k_sl, v_sl)?);
                        }
                        self.tq_blocks.push(per_h);
                    } else {
                        let mut kb = Vec::with_capacity(bh);
                        let mut vb = Vec::with_capacity(bh);
                        for h in 0..bh {
                            kb.push(self.tail_k[h][p0 * d..(p0 + c_sz) * d].to_vec());
                            vb.push(self.tail_v[h][p0 * d..(p0 + c_sz) * d].to_vec());
                        }
                        self.raw_k_blocks.push(kb);
                        self.raw_v_blocks.push(vb);
                    }
                }
            }

            for h in 0..bh {
                self.tail_k[h].drain(..n_tok * d);
                self.tail_v[h].drain(..n_tok * d);
            }
            self.tail_pos.drain(..n_tok);
            self.dirty = true;
        }

        self.flush_state = next_state;
        self.last_pos = Some(pos[t_in - 1]);
        debug_assert_eq!(self.sink_pos.len() as u64, self.flush_state.sink);
        debug_assert_eq!(self.tail_pos.len() as u64, self.flush_state.tail);
        debug_assert_eq!(self.block_pos.len() as u64, self.flush_state.blocks);
        Ok(())
    }

    /// Lazily consolidates chunked leaf summaries and builds the Semigroup parent tree (`>= 2G`).
    pub fn consolidate(&mut self) -> Result<(), KvError> {
        if !self.dirty {
            return Ok(());
        }
        let n_b = self.num_blocks();
        if n_b == 0 {
            self.leaf_all = None;
            self.parent_all = None;
            self.dirty = false;
            return Ok(());
        }

        let merged = if self.leaf_chunks.len() == 1 {
            self.leaf_chunks[0].clone()
        } else {
            concat_photon_summaries(&self.leaf_chunks)?
        };
        self.leaf_chunks = vec![merged.clone()];

        let expected_parents =
            ps_parent_count(n_b as u64, self.cfg.parent_group as u64).ok_or(KvError::Overflow)?;
        if expected_parents > 0 {
            let parent = merge_photon_summaries_semigroup(&merged, self.cfg.parent_group)?;
            debug_assert_eq!(parent.num_blocks as u64, expected_parents);
            self.parent_all = Some(parent);
        } else {
            self.parent_all = None;
        }
        self.leaf_all = Some(merged);
        self.dirty = false;
        Ok(())
    }

    /// Computes payload byte footprint across summaries, raw/TQ backing, and exact sink/tail.
    pub fn nbytes_summary(&mut self) -> Result<SemigroupBytesSummary, KvError> {
        self.consolidate()?;
        let elem = match self.cfg.summary_precision {
            SummaryPrecision::F32 => 4,
            SummaryPrecision::Bf16 => 2,
        };
        let mut summary_bytes = 0usize;
        if let Some(l) = &self.leaf_all {
            summary_bytes += l.nbytes();
        }
        if let Some(p) = &self.parent_all {
            summary_bytes += p.nbytes();
        }
        let mut raw_bytes = 0usize;
        for blk in &self.raw_k_blocks {
            for h in blk {
                raw_bytes += h.len() * elem;
            }
        }
        for blk in &self.raw_v_blocks {
            for h in blk {
                raw_bytes += h.len() * elem;
            }
        }
        for blk in &self.tq_blocks {
            for c in blk {
                raw_bytes += c.k_packed.len()
                    + c.k_qjl_packed.len()
                    + c.k_norm_f16.len() * 2
                    + c.k_gamma_f16.len() * 2
                    + c.v_packed.len()
                    + c.v_norm_f16.len() * 2;
            }
        }
        let mut sink_tail_bytes = (self.sink_pos.len() + self.tail_pos.len()) * 8;
        for v in self
            .sink_k
            .iter()
            .chain(&self.sink_v)
            .chain(&self.tail_k)
            .chain(&self.tail_v)
        {
            sink_tail_bytes += v.len() * elem;
        }
        Ok(SemigroupBytesSummary {
            summary_bytes,
            raw_bytes,
            sink_tail_bytes,
            total_bytes: summary_bytes + raw_bytes + sink_tail_bytes,
        })
    }

    /// 2-stage hierarchical Semigroup routing (Parent -> Leaf AABB with `valid_mask` dedup)
    /// returning per-`(batch, kv_head)` unique leaf block IDs of length `min(top_k_blocks, num_blocks)`.
    pub fn select_topk_blocks_hierarchical(
        &mut self,
        q_rot: &[f32],
        batch_size: usize,
        num_q_heads: usize,
        q_len: usize,
        top_k_blocks: usize,
        force_flat: bool,
    ) -> Result<Vec<Vec<usize>>, KvError> {
        self.consolidate()?;
        let n_b = self.num_blocks();
        if !self.initialized || n_b == 0 {
            return Ok(vec![Vec::new(); batch_size * self.num_kv_heads.max(1)]);
        }
        if batch_size != self.batch_size
            || !num_q_heads.is_multiple_of(self.num_kv_heads)
            || q_len == 0
        {
            return Err(KvError::InvalidParameter("invalid query dimensions for routing"));
        }
        if q_rot.len() != batch_size * num_q_heads * q_len * self.head_dim {
            return Err(KvError::ShapeMismatch("q_rot length != B * H_q * Q * D"));
        }
        let bh = batch_size * self.num_kv_heads;
        let k_eff = top_k_blocks.min(n_b);
        if k_eff == 0 {
            return Ok(vec![Vec::new(); bh]);
        }
        if k_eff >= n_b {
            return Ok(vec![(0..n_b).collect(); bh]);
        }

        let leaf_all = self.leaf_all.as_ref().expect("consolidated leaf summary");
        let use_two_stage = self.cfg.use_hierarchical_routing
            && !force_flat
            && n_b > self.cfg.hier_min_blocks
            && self.parent_all.as_ref().is_some_and(|p| p.num_blocks > self.cfg.parent_beam);

        if use_two_stage {
            let parent_all = self.parent_all.as_ref().expect("parent summary present");
            let p_dig = parent_all.as_aabb_digest();
            let p_scores = score_pages_upper_bound(
                q_rot,
                batch_size,
                num_q_heads,
                q_len,
                &p_dig,
                UpperBoundMode::Aabb,
                ReduceMode::Max,
                ReduceMode::Max,
            )?;
            let n_par = parent_all.num_blocks;
            let n_par_sel = n_par_sel(
                self.cfg.parent_group as u64,
                self.cfg.parent_beam as u64,
                n_par as u64,
                k_eff as u64,
            )
            .ok_or(KvError::Overflow)? as usize;

            let g = self.cfg.parent_group;
            let d = self.head_dim;
            let group_q = num_q_heads / self.num_kv_heads;
            let mut result = Vec::with_capacity(bh);

            for h in 0..bh {
                let p_row = &p_scores[h * n_par..(h + 1) * n_par];
                let top_pids = topk_desc_f32(p_row, n_par_sel);
                // Expand unique valid candidate leaf IDs (valid_mask dedup: never duplicate padded tail leaves!)
                let mut valid_cands: Vec<usize> = Vec::with_capacity(top_pids.len() * g);
                for pid in top_pids {
                    let start = pid * g;
                    let end = (start + g).min(n_b);
                    for leaf_id in start..end {
                        valid_cands.push(leaf_id);
                    }
                }

                // Build sub-digest for this `(b, h_kv)` and score candidate leaves
                let n_cand = valid_cands.len();
                let mut sub_kmin = Vec::with_capacity(n_cand * d);
                let mut sub_kmax = Vec::with_capacity(n_cand * d);
                for &lid in &valid_cands {
                    let off = (h * n_b + lid) * d;
                    sub_kmin.extend_from_slice(&leaf_all.k_min[off..off + d]);
                    sub_kmax.extend_from_slice(&leaf_all.k_max[off..off + d]);
                }
                let sub_dig = UpperBoundPageDigest {
                    batch_size: 1,
                    num_kv_heads: 1,
                    num_pages: n_cand,
                    head_dim: d,
                    precision: match leaf_all.precision {
                        SummaryPrecision::F32 => DigestPrecision::F32,
                        SummaryPrecision::Bf16 => DigestPrecision::Bf16,
                    },
                    k_min: sub_kmin,
                    k_max: sub_kmax,
                    center: None,
                    radius: None,
                };
                let b_idx = h / self.num_kv_heads;
                let kv_idx = h % self.num_kv_heads;
                let mut q_head_slice = Vec::with_capacity(group_q * q_len * d);
                for gq in 0..group_q {
                    let hq = kv_idx * group_q + gq;
                    let base = (b_idx * num_q_heads + hq) * q_len * d;
                    q_head_slice.extend_from_slice(&q_rot[base..base + q_len * d]);
                }
                let cand_scores = score_pages_upper_bound(
                    &q_head_slice,
                    1,
                    group_q,
                    q_len,
                    &sub_dig,
                    UpperBoundMode::Aabb,
                    ReduceMode::Max,
                    ReduceMode::Max,
                )?;
                let picked = topk_desc_f32(&cand_scores, k_eff.min(n_cand));
                result.push(picked.into_iter().map(|idx| valid_cands[idx]).collect());
            }
            return Ok(result);
        }

        // Flat leaf AABB scoring
        let l_dig = leaf_all.as_aabb_digest();
        let l_scores = score_pages_upper_bound(
            q_rot,
            batch_size,
            num_q_heads,
            q_len,
            &l_dig,
            UpperBoundMode::Aabb,
            ReduceMode::Max,
            ReduceMode::Max,
        )?;
        let mut result = Vec::with_capacity(bh);
        for h in 0..bh {
            let row = &l_scores[h * n_b..(h + 1) * n_b];
            result.push(topk_desc_f32(row, k_eff));
        }
        Ok(result)
    }

    /// Causally-eligible block routing for a single query position `qi` (`blk_max_pos <= q_pos[qi]`).
    /// Guarantees future tokens (in Q, K, or V) have bit-exact `0.0` influence on prefix outputs.
    #[allow(clippy::too_many_arguments)]
    fn select_topk_causal_prefix(
        &self,
        q_rot: &[f32],
        batch_size: usize,
        num_q_heads: usize,
        q_len: usize,
        qi: usize,
        eligible_blocks: usize,
        top_k_blocks: usize,
    ) -> Result<Vec<Vec<usize>>, KvError> {
        let bh = batch_size * self.num_kv_heads;
        let k_eff = top_k_blocks.min(eligible_blocks);
        if k_eff == 0 {
            return Ok(vec![Vec::new(); bh]);
        }
        if k_eff >= eligible_blocks {
            return Ok(vec![(0..eligible_blocks).collect(); bh]);
        }
        let leaf_all = self.leaf_all.as_ref().expect("consolidated leaf summary");
        let d = self.head_dim;
        let n_b = leaf_all.num_blocks;

        // Extract q[:, :, qi:qi+1, :]
        let mut q_one = Vec::with_capacity(batch_size * num_q_heads * d);
        for b in 0..batch_size {
            for hq in 0..num_q_heads {
                let off = ((b * num_q_heads + hq) * q_len + qi) * d;
                q_one.extend_from_slice(&q_rot[off..off + d]);
            }
        }

        // Prefix-only leaf digest `[0..eligible_blocks)` (never touches future blocks!)
        let mut p_kmin = Vec::with_capacity(bh * eligible_blocks * d);
        let mut p_kmax = Vec::with_capacity(bh * eligible_blocks * d);
        for h in 0..bh {
            let start = h * n_b * d;
            p_kmin.extend_from_slice(&leaf_all.k_min[start..start + eligible_blocks * d]);
            p_kmax.extend_from_slice(&leaf_all.k_max[start..start + eligible_blocks * d]);
        }
        let sub_dig = UpperBoundPageDigest {
            batch_size,
            num_kv_heads: self.num_kv_heads,
            num_pages: eligible_blocks,
            head_dim: d,
            precision: match leaf_all.precision {
                SummaryPrecision::F32 => DigestPrecision::F32,
                SummaryPrecision::Bf16 => DigestPrecision::Bf16,
            },
            k_min: p_kmin,
            k_max: p_kmax,
            center: None,
            radius: None,
        };
        let scores = score_pages_upper_bound(
            &q_one,
            batch_size,
            num_q_heads,
            1,
            &sub_dig,
            UpperBoundMode::Aabb,
            ReduceMode::Max,
            ReduceMode::Max,
        )?;
        let mut out = Vec::with_capacity(bh);
        for h in 0..bh {
            let row = &scores[h * eligible_blocks..(h + 1) * eligible_blocks];
            out.push(topk_desc_f32(row, k_eff));
        }
        Ok(out)
    }

    /// Unified online-softmax attention forward across Sink + Cold Context + Exact Recent Tail.
    ///
    /// - `top_k_blocks = None` or `>= num_blocks`: Dense raw/TQ scan.
    /// - `top_k_blocks = Some(0)` or `drop_raw_backing = true`: Pure merged summaries only.
    /// - `top_k_blocks = Some(k)` (`0 < k < num_blocks`): Local expansion + merged background with
    ///   exact zero double counting.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_forward(
        &mut self,
        q_rot: &[f32],
        q_pos: &[u64],
        batch_size: usize,
        num_q_heads: usize,
        top_k_blocks: Option<usize>,
        causal: bool,
        attn_sink: Option<&[f32]>,
        rel_bias_fn: Option<RelBiasFn<'_>>,
    ) -> Result<Vec<f32>, KvError> {
        let q_len = q_pos.len();
        if q_len == 0 {
            return Ok(Vec::new());
        }
        if !self.initialized {
            return Err(KvError::InvalidParameter(
                "cannot run attention_forward on an empty cache",
            ));
        }
        let h_kv = self.num_kv_heads;
        let d = self.head_dim;
        if batch_size != self.batch_size || !num_q_heads.is_multiple_of(h_kv) {
            return Err(KvError::InvalidParameter(
                "batch_size mismatch or num_q_heads not divisible by num_kv_heads",
            ));
        }
        if q_rot.len() != batch_size * num_q_heads * q_len * d {
            return Err(KvError::ShapeMismatch("q_rot length != B * H_q * Q * D"));
        }
        if causal && q_len > 1 && !is_non_decreasing(q_pos) {
            return Err(KvError::NonMonotonicPositions);
        }
        if let Some(sink) = attn_sink {
            let valid_len = sink.len() == num_q_heads || sink.len() == batch_size * num_q_heads * q_len;
            if !valid_len {
                return Err(KvError::ShapeMismatch(
                    "attn_sink length must be H_q or B * H_q * Q",
                ));
            }
        }

        let n_b = self.num_blocks();
        let pure_merged = self.cfg.drop_raw_backing || top_k_blocks == Some(0);
        if n_b > 0 && pure_merged && self.cfg.bg_mode == BgMode::None {
            return Err(KvError::InvalidParameter(
                "pure merged mode requires bg_mode != None",
            ));
        }

        let prec = self.cfg.summary_precision;
        let q_cast: Vec<f32> = q_rot.iter().map(|&x| cast_val(x, prec)).collect();
        let use_tq = self.cfg.codec.is_some() && !self.cfg.drop_raw_backing;
        let (q_r_all, q_s_all) = if let (true, Some(codec)) = (use_tq, &self.cfg.codec) {
            let (qr, qs) = codec.rotate_queries(&q_cast)?;
            (Some(qr), Some(qs))
        } else {
            (None, None)
        };

        let group = num_q_heads / h_kv;
        let inv_sqrt_d = 1.0f64 / (d as f64).sqrt();
        let prefill_causal = causal && q_len > 1;

        // Initialize per-(b, hq, qi) dual online-softmax accumulators
        let total_queries = batch_size * num_q_heads * q_len;
        let mut accs: Vec<DualOnlineSoftmax> = Vec::with_capacity(total_queries);
        for b in 0..batch_size {
            for hq in 0..num_q_heads {
                for qi in 0..q_len {
                    let s_val = attn_sink.map(|s| {
                        if s.len() == num_q_heads {
                            s[hq]
                        } else {
                            s[(b * num_q_heads + hq) * q_len + qi]
                        }
                    });
                    accs.push(DualOnlineSoftmax::new(d, s_val));
                }
            }
        }

        // Helper closure to accumulate one exact (unrotated) K/V segment for `(b, hq, qi)`
        let accum_exact_token = |acc: &mut DualOnlineSoftmax,
                                 q_vec: &[f32],
                                 k_vec: &[f32],
                                 v_vec: &[f32],
                                 hq: usize,
                                 qp: u64,
                                 kp: u64,
                                 rb: Option<RelBiasFn<'_>>| {
            let mut dot = 0.0f64;
            for j in 0..d {
                dot += f64::from(q_vec[j]) * f64::from(k_vec[j]);
            }
            let mut score = dot * inv_sqrt_d;
            if let Some(f) = rb {
                score += f64::from(f(hq, qp, kp));
            }
            acc.push(score, v_vec, false);
        };

        // 1. Exact Sink
        if !self.sink_pos.is_empty() {
            for b in 0..batch_size {
                for hq in 0..num_q_heads {
                    let kv = hq / group;
                    let bh_idx = b * h_kv + kv;
                    let sk = &self.sink_k[bh_idx];
                    let sv = &self.sink_v[bh_idx];
                    for (qi, &qp) in q_pos.iter().enumerate() {
                        let q_idx = (b * num_q_heads + hq) * q_len + qi;
                        let q_vec = &q_cast[q_idx * d..(q_idx + 1) * d];
                        let acc = &mut accs[q_idx];
                        for (ti, &kp) in self.sink_pos.iter().enumerate() {
                            if prefill_causal && kp > qp {
                                continue;
                            }
                            accum_exact_token(
                                acc,
                                q_vec,
                                &sk[ti * d..(ti + 1) * d],
                                &sv[ti * d..(ti + 1) * d],
                                hq,
                                qp,
                                kp,
                                rel_bias_fn,
                            );
                        }
                    }
                }
            }
        }

        // 2. Cold Context: Pure Merged | Sparse Local Expansion + Merged Bg | Dense Scan
        if n_b > 0 {
            self.consolidate()?;
            let c_sz = self.cfg.block_size;

            if pure_merged {
                let leaf = self.leaf_all.as_ref().expect("consolidated leaf");
                for b in 0..batch_size {
                    for hq in 0..num_q_heads {
                        let kv = hq / group;
                        let bh_idx = b * h_kv + kv;
                        for (qi, &qp) in q_pos.iter().enumerate() {
                            let q_idx = (b * num_q_heads + hq) * q_len + qi;
                            let q_vec = &q_cast[q_idx * d..(q_idx + 1) * d];
                            let acc = &mut accs[q_idx];
                            for blk_id in 0..n_b {
                                if prefill_causal && self.block_pos[blk_id][c_sz - 1] > qp {
                                    continue;
                                }
                                self.accum_summary_block(acc, leaf, bh_idx, blk_id, q_vec)?;
                            }
                        }
                    }
                }
            } else if let Some(k_req) = top_k_blocks.filter(|&k| k < n_b) {
                if prefill_causal {
                    // Strict causal chunked prefill sparse path: per-query routing strictly over
                    // causally-complete blocks (`blk_max_pos <= qp`) -> bit-exact 0.0 prefix diff!
                    for (qi, &qp) in q_pos.iter().enumerate() {
                        let eligible = self
                            .block_pos
                            .partition_point(|bp| bp[c_sz - 1] <= qp);
                        if eligible == 0 {
                            continue;
                        }
                        let sel_per_bh = self.select_topk_causal_prefix(
                            q_rot,
                            batch_size,
                            num_q_heads,
                            q_len,
                            qi,
                            eligible,
                            k_req,
                        )?;
                        let leaf = self.leaf_all.as_ref().expect("consolidated leaf");
                        for b in 0..batch_size {
                            for hq in 0..num_q_heads {
                                let kv = hq / group;
                                let bh_idx = b * h_kv + kv;
                                let q_idx = (b * num_q_heads + hq) * q_len + qi;
                                let q_vec = &q_cast[q_idx * d..(q_idx + 1) * d];
                                let acc = &mut accs[q_idx];
                                let sel = &sel_per_bh[bh_idx];

                                let mut is_excluded = vec![false; eligible];
                                for &blk_id in sel {
                                    is_excluded[blk_id] = true;
                                    self.accum_raw_or_tq_block(
                                        acc,
                                        bh_idx,
                                        blk_id,
                                        hq,
                                        qp,
                                        q_idx,
                                        q_vec,
                                        q_r_all.as_deref(),
                                        q_s_all.as_deref(),
                                        true,
                                        rel_bias_fn,
                                    )?;
                                }
                                if self.cfg.bg_mode != BgMode::None {
                                    for (blk_id, &excl) in is_excluded.iter().enumerate() {
                                        if !excl {
                                            self.accum_summary_block(
                                                acc, leaf, bh_idx, blk_id, q_vec,
                                            )?;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // Decode (q_len == 1) or non-causal: 2-stage hierarchical routing once for all Q
                    let sel_per_bh = self.select_topk_blocks_hierarchical(
                        q_rot,
                        batch_size,
                        num_q_heads,
                        q_len,
                        k_req,
                        false,
                    )?;
                    let leaf = self.leaf_all.as_ref().expect("consolidated leaf");
                    for b in 0..batch_size {
                        for hq in 0..num_q_heads {
                            let kv = hq / group;
                            let bh_idx = b * h_kv + kv;
                            let sel = &sel_per_bh[bh_idx];
                            let mut is_excluded = vec![false; n_b];
                            for &blk_id in sel {
                                is_excluded[blk_id] = true;
                            }
                            for (qi, &qp) in q_pos.iter().enumerate() {
                                let q_idx = (b * num_q_heads + hq) * q_len + qi;
                                let q_vec = &q_cast[q_idx * d..(q_idx + 1) * d];
                                let acc = &mut accs[q_idx];
                                for &blk_id in sel {
                                    self.accum_raw_or_tq_block(
                                        acc,
                                        bh_idx,
                                        blk_id,
                                        hq,
                                        qp,
                                        q_idx,
                                        q_vec,
                                        q_r_all.as_deref(),
                                        q_s_all.as_deref(),
                                        false,
                                        rel_bias_fn,
                                    )?;
                                }
                                if self.cfg.bg_mode != BgMode::None {
                                    for (blk_id, &excl) in is_excluded.iter().enumerate() {
                                        if !excl {
                                            self.accum_summary_block(
                                                acc, leaf, bh_idx, blk_id, q_vec,
                                            )?;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                // Dense raw/TQ scan over all flushed blocks
                for b in 0..batch_size {
                    for hq in 0..num_q_heads {
                        let kv = hq / group;
                        let bh_idx = b * h_kv + kv;
                        for (qi, &qp) in q_pos.iter().enumerate() {
                            let q_idx = (b * num_q_heads + hq) * q_len + qi;
                            let q_vec = &q_cast[q_idx * d..(q_idx + 1) * d];
                            let acc = &mut accs[q_idx];
                            for blk_id in 0..n_b {
                                if prefill_causal && self.block_pos[blk_id][0] > qp {
                                    continue;
                                }
                                let blk_causal = prefill_causal && self.block_pos[blk_id][c_sz - 1] > qp;
                                self.accum_raw_or_tq_block(
                                    acc,
                                    bh_idx,
                                    blk_id,
                                    hq,
                                    qp,
                                    q_idx,
                                    q_vec,
                                    q_r_all.as_deref(),
                                    q_s_all.as_deref(),
                                    blk_causal,
                                    rel_bias_fn,
                                )?;
                            }
                        }
                    }
                }
            }
        }

        // 3. Exact Recent Tail
        if !self.tail_pos.is_empty() {
            for b in 0..batch_size {
                for hq in 0..num_q_heads {
                    let kv = hq / group;
                    let bh_idx = b * h_kv + kv;
                    let tk = &self.tail_k[bh_idx];
                    let tv = &self.tail_v[bh_idx];
                    for (qi, &qp) in q_pos.iter().enumerate() {
                        let q_idx = (b * num_q_heads + hq) * q_len + qi;
                        let q_vec = &q_cast[q_idx * d..(q_idx + 1) * d];
                        let acc = &mut accs[q_idx];
                        for (ti, &kp) in self.tail_pos.iter().enumerate() {
                            if prefill_causal && kp > qp {
                                continue;
                            }
                            accum_exact_token(
                                acc,
                                q_vec,
                                &tk[ti * d..(ti + 1) * d],
                                &tv[ti * d..(ti + 1) * d],
                                hq,
                                qp,
                                kp,
                                rel_bias_fn,
                            );
                        }
                    }
                }
            }
        }

        // Finalize all query outputs
        let codec_ref = if use_tq {
            self.cfg.codec.as_ref()
        } else {
            None
        };
        let mut out = Vec::with_capacity(total_queries * d);
        for acc in &accs {
            out.extend_from_slice(&acc.finalize(codec_ref)?);
        }
        Ok(out)
    }

    fn accum_summary_block(
        &self,
        acc: &mut DualOnlineSoftmax,
        leaf: &PhotonBlockSummary,
        bh_idx: usize,
        blk_id: usize,
        q_vec: &[f32],
    ) -> Result<(), KvError> {
        let d = self.head_dim;
        let off = (bh_idx * leaf.num_blocks + blk_id) * d;
        let n_eff = if leaf.is_dual_slot() {
            (leaf.n[blk_id] - 1.0).max(1.0)
        } else {
            leaf.n[blk_id]
        };
        let clip = match self.cfg.bg_mode {
            BgMode::Cumulant => self.cfg.cumulant_clip,
            BgMode::Jensen | BgMode::None => 0.0,
        };
        let ell_bg = cumulant_block_logit(
            q_vec,
            &leaf.mu_k[off..off + d],
            &leaf.var_k[off..off + d],
            n_eff,
            clip,
            self.cfg.tau_bg,
        )?;
        acc.push(f64::from(ell_bg), &leaf.mean_v[off..off + d], false);

        if let (Some(kp), Some(vp)) = (&leaf.k_peak, &leaf.v_peak) {
            let inv_sqrt_d = 1.0f64 / (d as f64).sqrt();
            let mut dot = 0.0f64;
            for j in 0..d {
                dot += f64::from(q_vec[j]) * f64::from(kp[off + j]);
            }
            let ell_pk = dot * inv_sqrt_d + f64::from(self.cfg.tau_bg);
            acc.push(ell_pk, &vp[off..off + d], false);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn accum_raw_or_tq_block(
        &self,
        acc: &mut DualOnlineSoftmax,
        bh_idx: usize,
        blk_id: usize,
        hq: usize,
        qp: u64,
        q_idx: usize,
        q_vec: &[f32],
        q_r_all: Option<&[f32]>,
        q_s_all: Option<&[f32]>,
        needs_causal: bool,
        rel_bias_fn: Option<RelBiasFn<'_>>,
    ) -> Result<(), KvError> {
        let d = self.head_dim;
        let inv_sqrt_d = 1.0f64 / (d as f64).sqrt();
        let bpos = &self.block_pos[blk_id];

        if let (Some(codec), Some(qr_all), Some(qs_all)) =
            (&self.cfg.codec, q_r_all, q_s_all)
        {
            let chunk = &self.tq_blocks[blk_id][bh_idx];
            let qr = &qr_all[q_idx * d..(q_idx + 1) * d];
            let qs = &qs_all[q_idx * d..(q_idx + 1) * d];
            let (scores, v_rot) = codec.tile_scores_and_v(qr, qs, 1, chunk)?;
            for (ti, &kp) in bpos.iter().enumerate() {
                if needs_causal && kp > qp {
                    continue;
                }
                let mut sc = f64::from(scores[ti]) * inv_sqrt_d;
                if let Some(f) = rel_bias_fn {
                    sc += f64::from(f(hq, qp, kp));
                }
                acc.push(sc, &v_rot[ti * d..(ti + 1) * d], true);
            }
        } else {
            let kb = &self.raw_k_blocks[blk_id][bh_idx];
            let vb = &self.raw_v_blocks[blk_id][bh_idx];
            for (ti, &kp) in bpos.iter().enumerate() {
                if needs_causal && kp > qp {
                    continue;
                }
                let mut dot = 0.0f64;
                for j in 0..d {
                    dot += f64::from(q_vec[j]) * f64::from(kb[ti * d + j]);
                }
                let mut sc = dot * inv_sqrt_d;
                if let Some(f) = rel_bias_fn {
                    sc += f64::from(f(hq, qp, kp));
                }
                acc.push(sc, &vb[ti * d..(ti + 1) * d], false);
            }
        }
        Ok(())
    }
}

fn concat_photon_summaries(chunks: &[PhotonBlockSummary]) -> Result<PhotonBlockSummary, KvError> {
    let first = chunks
        .first()
        .ok_or(KvError::InvalidParameter("empty summary chunk list"))?;
    let bh = first.batch_size * first.num_kv_heads;
    let d = first.head_dim;
    let has_dual = first.is_dual_slot();
    let total_blocks: usize = chunks.iter().map(|c| c.num_blocks).sum();

    let mut n = Vec::with_capacity(total_blocks);
    for c in chunks {
        n.extend_from_slice(&c.n);
    }
    let out_len = bh * total_blocks * d;
    let mut mu_k = Vec::with_capacity(out_len);
    let mut var_k = Vec::with_capacity(out_len);
    let mut k_min = Vec::with_capacity(out_len);
    let mut k_max = Vec::with_capacity(out_len);
    let mut mean_v = Vec::with_capacity(out_len);
    let mut k_peak = if has_dual {
        Some(Vec::with_capacity(out_len))
    } else {
        None
    };
    let mut v_peak = if has_dual {
        Some(Vec::with_capacity(out_len))
    } else {
        None
    };

    for h in 0..bh {
        for c in chunks {
            let seg = c.num_blocks * d;
            let off = h * seg;
            mu_k.extend_from_slice(&c.mu_k[off..off + seg]);
            var_k.extend_from_slice(&c.var_k[off..off + seg]);
            k_min.extend_from_slice(&c.k_min[off..off + seg]);
            k_max.extend_from_slice(&c.k_max[off..off + seg]);
            mean_v.extend_from_slice(&c.mean_v[off..off + seg]);
            if let (Some(dst), Some(src)) = (k_peak.as_mut(), c.k_peak.as_ref()) {
                dst.extend_from_slice(&src[off..off + seg]);
            }
            if let (Some(dst), Some(src)) = (v_peak.as_mut(), c.v_peak.as_ref()) {
                dst.extend_from_slice(&src[off..off + seg]);
            }
        }
    }

    Ok(PhotonBlockSummary {
        batch_size: first.batch_size,
        num_kv_heads: first.num_kv_heads,
        num_blocks: total_blocks,
        head_dim: d,
        precision: first.precision,
        n,
        mu_k,
        var_k,
        k_min,
        k_max,
        mean_v,
        k_peak,
        v_peak,
    })
}

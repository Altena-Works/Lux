//! v0.9 Certified Upper-Bound Paged KV Cache (`torch_core/upper_bound_kv.py`,
//! `Lux.Exec.UpperBound`, `Lux.Spec.UpperBound`).
//!
//! Combines Quest AABB + ArkVale Ball digests with an associative Semigroup parent tree (`>= 4G`)
//! for 2-stage per-KV-head top-K page recall, `valid_mask` deduplication on remainder parents,
//! optional TurboQuant cold page backing, and strict causal chunked prefill masking.

use lux_math::float_bits::round_to_bf16;
use lux_math::turboquant::{QuantizedTqChunk, TurboQuantCodec};
use lux_math::upper_bound::{
    build_page_digest, merge_semigroup_digests, score_pages_upper_bound, DigestPrecision,
    ReduceMode, UpperBoundMode, UpperBoundPageDigest,
};
use lux_verified_core::state_machine::{
    is_non_decreasing, n_par_sel, ps_flush_append, ps_flush_init, PsFlushState,
};

use crate::photon_semigroup::{topk_desc_f32, DualOnlineSoftmax};
use crate::{KvError, RelBiasFn};

/// Byte-footprint summary matching `UpperBoundPagedKVCache.nbytes_summary()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UpperBoundBytesSummary {
    pub digest_bytes: usize,
    pub page_bytes: usize,
    pub sink_tail_bytes: usize,
    pub total_bytes: usize,
}

/// Configuration for [`UpperBoundPagedKVCache`].
#[derive(Clone)]
pub struct UpperBoundConfig {
    pub page_size: usize,
    pub sink_tokens: usize,
    pub recent_window: usize,
    pub digest_mode: UpperBoundMode,
    pub digest_precision: DigestPrecision,
    pub parent_group: usize,
    pub top_parents: usize,
    pub hier_min_pages: usize,
    pub codec: Option<TurboQuantCodec>,
}

impl Default for UpperBoundConfig {
    fn default() -> Self {
        Self {
            page_size: 32,
            sink_tokens: 16,
            recent_window: 128,
            digest_mode: UpperBoundMode::AabbCapBall,
            digest_precision: DigestPrecision::Bf16,
            parent_group: 16,
            top_parents: 32,
            hier_min_pages: 4096,
            codec: None,
        }
    }
}

#[inline]
fn cast_digest_val(x: f32, prec: DigestPrecision) -> f32 {
    match prec {
        DigestPrecision::F32 => x,
        DigestPrecision::Bf16 => round_to_bf16(x),
    }
}

/// Certified Upper-Bound Paged KV Cache (`upper_bound_kv.py:213-685`).
pub struct UpperBoundPagedKVCache {
    cfg: UpperBoundConfig,
    batch_size: usize,
    num_kv_heads: usize,
    head_dim: usize,
    initialized: bool,
    flush_state: PsFlushState,
    last_pos: Option<u64>,

    sink_k: Vec<Vec<f32>>,
    sink_v: Vec<Vec<f32>>,
    sink_pos: Vec<u64>,

    tail_k: Vec<Vec<f32>>,
    tail_v: Vec<Vec<f32>>,
    tail_pos: Vec<u64>,

    digest_chunks: Vec<UpperBoundPageDigest>,
    page_pos: Vec<Vec<u64>>,
    raw_k_pages: Vec<Vec<Vec<f32>>>,
    raw_v_pages: Vec<Vec<Vec<f32>>>,
    tq_pages: Vec<Vec<QuantizedTqChunk>>,

    dirty: bool,
    digest_all: Option<UpperBoundPageDigest>,
    parent_digest: Option<UpperBoundPageDigest>,
}

impl UpperBoundPagedKVCache {
    pub fn new(cfg: UpperBoundConfig) -> Result<Self, KvError> {
        if cfg.page_size == 0 || cfg.parent_group == 0 {
            return Err(KvError::InvalidParameter(
                "page_size and parent_group must be >= 1",
            ));
        }
        if cfg.top_parents < 2 {
            return Err(KvError::InvalidParameter("top_parents must be >= 2"));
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
            digest_chunks: Vec::new(),
            page_pos: Vec::new(),
            raw_k_pages: Vec::new(),
            raw_v_pages: Vec::new(),
            tq_pages: Vec::new(),
            dirty: false,
            digest_all: None,
            parent_digest: None,
        })
    }

    pub fn config(&self) -> &UpperBoundConfig {
        &self.cfg
    }

    pub fn total_tokens(&self) -> usize {
        self.flush_state.total as usize
    }

    pub fn num_pages(&self) -> usize {
        self.flush_state.blocks as usize
    }

    pub fn sink_len(&self) -> usize {
        self.sink_pos.len()
    }

    pub fn tail_len(&self) -> usize {
        self.tail_pos.len()
    }

    pub fn leaf_digest(&mut self) -> Result<Option<&UpperBoundPageDigest>, KvError> {
        self.consolidate()?;
        Ok(self.digest_all.as_ref())
    }

    pub fn parent_digest(&mut self) -> Result<Option<&UpperBoundPageDigest>, KvError> {
        self.consolidate()?;
        Ok(self.parent_digest.as_ref())
    }

    /// Appends post-RoPE `k_rot` and `v` of flat shape `[B, H_kv, T, D]` with monotonic `pos[T]`.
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
            self.cfg.page_size as u64,
            self.cfg.sink_tokens as u64,
            self.cfg.recent_window as u64,
            self.flush_state,
            t_in as u64,
        )
        .ok_or(KvError::Overflow)?;

        let prec = self.cfg.digest_precision;
        let d = head_dim;

        // 1. Exact Sink
        let take_sink = self.cfg.sink_tokens.saturating_sub(self.sink_pos.len()).min(t_in);
        if take_sink > 0 {
            for h in 0..bh {
                let src_base = h * t_in * d;
                for t in 0..take_sink {
                    let tb = src_base + t * d;
                    for j in 0..d {
                        self.sink_k[h].push(cast_digest_val(k_rot[tb + j], prec));
                        self.sink_v[h].push(cast_digest_val(v[tb + j], prec));
                    }
                }
            }
            self.sink_pos.extend_from_slice(&pos[..take_sink]);
        }

        // 2. Exact Tail
        if take_sink < t_in {
            for h in 0..bh {
                let src_base = h * t_in * d;
                for t in take_sink..t_in {
                    let tb = src_base + t * d;
                    for j in 0..d {
                        self.tail_k[h].push(cast_digest_val(k_rot[tb + j], prec));
                        self.tail_v[h].push(cast_digest_val(v[tb + j], prec));
                    }
                }
            }
            self.tail_pos.extend_from_slice(&pos[take_sink..]);
        }

        // 3. Flush completed pages beyond recent_window
        let avail = self.tail_pos.len().saturating_sub(self.cfg.recent_window);
        let n_new = avail / self.cfg.page_size;
        if n_new > 0 {
            let p_sz = self.cfg.page_size;
            let n_tok = n_new * p_sz;
            let mut fk_flat = Vec::with_capacity(bh * n_tok * d);
            for h in 0..bh {
                fk_flat.extend_from_slice(&self.tail_k[h][..n_tok * d]);
            }
            let include_ball = matches!(
                self.cfg.digest_mode,
                UpperBoundMode::Ball | UpperBoundMode::AabbCapBall
            );
            let dig = build_page_digest(
                &fk_flat,
                batch_size,
                num_kv_heads,
                n_new,
                p_sz,
                d,
                prec,
                include_ball,
            )?;
            self.digest_chunks.push(dig);

            for p in 0..n_new {
                let p0 = p * p_sz;
                self.page_pos.push(self.tail_pos[p0..p0 + p_sz].to_vec());
                if let Some(codec) = &self.cfg.codec {
                    let mut per_h = Vec::with_capacity(bh);
                    for h in 0..bh {
                        let k_sl = &self.tail_k[h][p0 * d..(p0 + p_sz) * d];
                        let v_sl = &self.tail_v[h][p0 * d..(p0 + p_sz) * d];
                        per_h.push(codec.quantize_kv(k_sl, v_sl)?);
                    }
                    self.tq_pages.push(per_h);
                } else {
                    let mut kp = Vec::with_capacity(bh);
                    let mut vp = Vec::with_capacity(bh);
                    for h in 0..bh {
                        kp.push(self.tail_k[h][p0 * d..(p0 + p_sz) * d].to_vec());
                        vp.push(self.tail_v[h][p0 * d..(p0 + p_sz) * d].to_vec());
                    }
                    self.raw_k_pages.push(kp);
                    self.raw_v_pages.push(vp);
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
        Ok(())
    }

    /// Lazily consolidates page digests and builds the parent digest when `num_pages >= 4 * parent_group`.
    pub fn consolidate(&mut self) -> Result<(), KvError> {
        if !self.dirty {
            return Ok(());
        }
        let n_p = self.num_pages();
        if n_p == 0 {
            self.digest_all = None;
            self.parent_digest = None;
            self.dirty = false;
            return Ok(());
        }
        let merged = if self.digest_chunks.len() == 1 {
            self.digest_chunks[0].clone()
        } else {
            concat_page_digests(&self.digest_chunks)?
        };
        self.digest_chunks = vec![merged.clone()];

        if n_p >= self.cfg.parent_group.saturating_mul(4) {
            self.parent_digest = Some(merge_semigroup_digests(&merged, self.cfg.parent_group)?);
        } else {
            self.parent_digest = None;
        }
        self.digest_all = Some(merged);
        self.dirty = false;
        Ok(())
    }

    pub fn nbytes_summary(&mut self) -> Result<UpperBoundBytesSummary, KvError> {
        self.consolidate()?;
        let elem = match self.cfg.digest_precision {
            DigestPrecision::F32 => 4,
            DigestPrecision::Bf16 => 2,
        };
        let mut digest_bytes = 0usize;
        if let Some(d) = &self.digest_all {
            digest_bytes += d.nbytes();
        }
        if let Some(p) = &self.parent_digest {
            digest_bytes += p.nbytes();
        }
        let mut page_bytes = 0usize;
        for blk in &self.raw_k_pages {
            for h in blk {
                page_bytes += h.len() * elem;
            }
        }
        for blk in &self.raw_v_pages {
            for h in blk {
                page_bytes += h.len() * elem;
            }
        }
        for blk in &self.tq_pages {
            for c in blk {
                page_bytes += c.k_packed.len()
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
        Ok(UpperBoundBytesSummary {
            digest_bytes,
            page_bytes,
            sink_tail_bytes,
            total_bytes: digest_bytes + page_bytes + sink_tail_bytes,
        })
    }

    /// Per-KV-head top-K page selection (`upper_bound_kv.py:429-469`, `V09-UB-6/7/8`).
    /// Rejects `top_k_pages == 0` with [`KvError::TopKInvalid`].
    pub fn select_topk_pages_per_head(
        &mut self,
        q_rot: &[f32],
        batch_size: usize,
        num_q_heads: usize,
        q_len: usize,
        top_k_pages: usize,
    ) -> Result<Vec<Vec<usize>>, KvError> {
        if top_k_pages == 0 {
            return Err(KvError::TopKInvalid);
        }
        self.consolidate()?;
        let n_p = self.num_pages();
        if !self.initialized || n_p == 0 {
            return Ok(vec![Vec::new(); batch_size * self.num_kv_heads.max(1)]);
        }
        if batch_size != self.batch_size
            || !num_q_heads.is_multiple_of(self.num_kv_heads)
            || q_len == 0
        {
            return Err(KvError::InvalidParameter("invalid query dimensions"));
        }
        if q_rot.len() != batch_size * num_q_heads * q_len * self.head_dim {
            return Err(KvError::ShapeMismatch("q_rot length != B * H_q * Q * D"));
        }
        let bh = batch_size * self.num_kv_heads;
        let k_eff = top_k_pages.min(n_p);
        if k_eff >= n_p {
            return Ok(vec![(0..n_p).collect(); bh]);
        }

        let digest_all = self.digest_all.as_ref().expect("consolidated digest");
        let use_two_stage = n_p > self.cfg.hier_min_pages
            && self
                .parent_digest
                .as_ref()
                .is_some_and(|p| p.num_pages > self.cfg.top_parents);

        if use_two_stage {
            let parent_dig = self.parent_digest.as_ref().expect("parent digest present");
            let p_scores = score_pages_upper_bound(
                q_rot,
                batch_size,
                num_q_heads,
                q_len,
                parent_dig,
                self.cfg.digest_mode,
                ReduceMode::Max,
                ReduceMode::Max,
            )?;
            let n_par = parent_dig.num_pages;
            let n_par_sel = n_par_sel(
                self.cfg.parent_group as u64,
                self.cfg.top_parents as u64,
                n_par as u64,
                k_eff as u64,
            )
            .ok_or(KvError::Overflow)? as usize;

            let g = self.cfg.parent_group;
            let d = self.head_dim;
            let group_q = num_q_heads / self.num_kv_heads;
            let has_ball = digest_all.has_ball();
            let mut result = Vec::with_capacity(bh);

            for h in 0..bh {
                let p_row = &p_scores[h * n_par..(h + 1) * n_par];
                let top_pids = topk_desc_f32(p_row, n_par_sel);
                let mut valid_cands: Vec<usize> = Vec::with_capacity(top_pids.len() * g);
                for pid in top_pids {
                    let start = pid * g;
                    let end = (start + g).min(n_p);
                    for lid in start..end {
                        valid_cands.push(lid);
                    }
                }
                let n_cand = valid_cands.len();
                let mut sub_kmin = Vec::with_capacity(n_cand * d);
                let mut sub_kmax = Vec::with_capacity(n_cand * d);
                let mut sub_cen = if has_ball {
                    Some(Vec::with_capacity(n_cand * d))
                } else {
                    None
                };
                let mut sub_rad = if has_ball {
                    Some(Vec::with_capacity(n_cand))
                } else {
                    None
                };
                for &lid in &valid_cands {
                    let off = (h * n_p + lid) * d;
                    sub_kmin.extend_from_slice(&digest_all.k_min[off..off + d]);
                    sub_kmax.extend_from_slice(&digest_all.k_max[off..off + d]);
                    if let (Some(dst), Some(src)) = (sub_cen.as_mut(), digest_all.center.as_ref()) {
                        dst.extend_from_slice(&src[off..off + d]);
                    }
                    if let (Some(dst), Some(src)) = (sub_rad.as_mut(), digest_all.radius.as_ref()) {
                        dst.push(src[h * n_p + lid]);
                    }
                }
                let sub_dig = UpperBoundPageDigest {
                    batch_size: 1,
                    num_kv_heads: 1,
                    num_pages: n_cand,
                    head_dim: d,
                    precision: digest_all.precision,
                    k_min: sub_kmin,
                    k_max: sub_kmax,
                    center: sub_cen,
                    radius: sub_rad,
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
                    self.cfg.digest_mode,
                    ReduceMode::Max,
                    ReduceMode::Max,
                )?;
                let picked = topk_desc_f32(&cand_scores, k_eff.min(n_cand));
                result.push(picked.into_iter().map(|idx| valid_cands[idx]).collect());
            }
            return Ok(result);
        }

        let scores = score_pages_upper_bound(
            q_rot,
            batch_size,
            num_q_heads,
            q_len,
            digest_all,
            self.cfg.digest_mode,
            ReduceMode::Max,
            ReduceMode::Max,
        )?;
        let mut result = Vec::with_capacity(bh);
        for h in 0..bh {
            let row = &scores[h * n_p..(h + 1) * n_p];
            result.push(topk_desc_f32(row, k_eff));
        }
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn select_topk_causal_prefix(
        &self,
        q_rot: &[f32],
        batch_size: usize,
        num_q_heads: usize,
        q_len: usize,
        qi: usize,
        eligible_pages: usize,
        top_k_pages: usize,
    ) -> Result<Vec<Vec<usize>>, KvError> {
        let bh = batch_size * self.num_kv_heads;
        let k_eff = top_k_pages.min(eligible_pages);
        if k_eff >= eligible_pages {
            return Ok(vec![(0..eligible_pages).collect(); bh]);
        }
        let digest_all = self.digest_all.as_ref().expect("consolidated digest");
        let d = self.head_dim;
        let n_p = digest_all.num_pages;
        let has_ball = digest_all.has_ball();

        let mut q_one = Vec::with_capacity(batch_size * num_q_heads * d);
        for b in 0..batch_size {
            for hq in 0..num_q_heads {
                let off = ((b * num_q_heads + hq) * q_len + qi) * d;
                q_one.extend_from_slice(&q_rot[off..off + d]);
            }
        }
        let mut p_kmin = Vec::with_capacity(bh * eligible_pages * d);
        let mut p_kmax = Vec::with_capacity(bh * eligible_pages * d);
        let mut p_cen = if has_ball {
            Some(Vec::with_capacity(bh * eligible_pages * d))
        } else {
            None
        };
        let mut p_rad = if has_ball {
            Some(Vec::with_capacity(bh * eligible_pages))
        } else {
            None
        };
        for h in 0..bh {
            let start = h * n_p * d;
            p_kmin.extend_from_slice(&digest_all.k_min[start..start + eligible_pages * d]);
            p_kmax.extend_from_slice(&digest_all.k_max[start..start + eligible_pages * d]);
            if let (Some(dst), Some(src)) = (p_cen.as_mut(), digest_all.center.as_ref()) {
                dst.extend_from_slice(&src[start..start + eligible_pages * d]);
            }
            if let (Some(dst), Some(src)) = (p_rad.as_mut(), digest_all.radius.as_ref()) {
                dst.extend_from_slice(&src[h * n_p..h * n_p + eligible_pages]);
            }
        }
        let sub_dig = UpperBoundPageDigest {
            batch_size,
            num_kv_heads: self.num_kv_heads,
            num_pages: eligible_pages,
            head_dim: d,
            precision: digest_all.precision,
            k_min: p_kmin,
            k_max: p_kmax,
            center: p_cen,
            radius: p_rad,
        };
        let scores = score_pages_upper_bound(
            &q_one,
            batch_size,
            num_q_heads,
            1,
            &sub_dig,
            self.cfg.digest_mode,
            ReduceMode::Max,
            ReduceMode::Max,
        )?;
        let mut out = Vec::with_capacity(bh);
        for h in 0..bh {
            let row = &scores[h * eligible_pages..(h + 1) * eligible_pages];
            out.push(topk_desc_f32(row, k_eff));
        }
        Ok(out)
    }

    /// Online-softmax attention over Sink + Recalled/Dense Pages + Exact Recent Tail.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_forward(
        &mut self,
        q_rot: &[f32],
        q_pos: &[u64],
        batch_size: usize,
        num_q_heads: usize,
        top_k_pages: Option<usize>,
        fixed_page_ids: Option<&[Vec<usize>]>,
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
        if top_k_pages == Some(0) && fixed_page_ids.is_none() && self.num_pages() > 0 {
            return Err(KvError::TopKInvalid);
        }
        if let Some(fids) = fixed_page_ids {
            if fids.len() != batch_size * h_kv {
                return Err(KvError::ShapeMismatch(
                    "fixed_page_ids outer length != B * H_kv",
                ));
            }
            for row in fids {
                for &pid in row {
                    if pid >= self.num_pages() {
                        return Err(KvError::OutOfRange("fixed_page_id >= num_pages"));
                    }
                }
            }
        }

        let prec = self.cfg.digest_precision;
        let q_cast: Vec<f32> = q_rot.iter().map(|&x| cast_digest_val(x, prec)).collect();
        let (q_r_all, q_s_all) = if let Some(codec) = &self.cfg.codec {
            let (qr, qs) = codec.rotate_queries(&q_cast)?;
            (Some(qr), Some(qs))
        } else {
            (None, None)
        };

        let group = num_q_heads / h_kv;
        let inv_sqrt_d = 1.0f64 / (d as f64).sqrt();
        let prefill_causal = causal && q_len > 1;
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

        // 1. Exact Sink
        if !self.sink_pos.is_empty() {
            for b in 0..batch_size {
                for hq in 0..num_q_heads {
                    let bh_idx = b * h_kv + (hq / group);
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
                            let mut dot = 0.0f64;
                            for j in 0..d {
                                dot += f64::from(q_vec[j]) * f64::from(sk[ti * d + j]);
                            }
                            let mut sc = dot * inv_sqrt_d;
                            if let Some(f) = rel_bias_fn {
                                sc += f64::from(f(hq, qp, kp));
                            }
                            acc.push(sc, &sv[ti * d..(ti + 1) * d], false);
                        }
                    }
                }
            }
        }

        // 2. Cold Paged Context
        let n_p = self.num_pages();
        if n_p > 0 {
            let p_sz = self.cfg.page_size;
            if let Some(fids) = fixed_page_ids {
                for b in 0..batch_size {
                    for hq in 0..num_q_heads {
                        let bh_idx = b * h_kv + (hq / group);
                        for (qi, &qp) in q_pos.iter().enumerate() {
                            let q_idx = (b * num_q_heads + hq) * q_len + qi;
                            let q_vec = &q_cast[q_idx * d..(q_idx + 1) * d];
                            let acc = &mut accs[q_idx];
                            for &pid in &fids[bh_idx] {
                                self.accum_page(
                                    acc,
                                    bh_idx,
                                    pid,
                                    hq,
                                    qp,
                                    q_idx,
                                    q_vec,
                                    q_r_all.as_deref(),
                                    q_s_all.as_deref(),
                                    prefill_causal,
                                    rel_bias_fn,
                                )?;
                            }
                        }
                    }
                }
            } else if let Some(k_req) = top_k_pages.filter(|&k| k < n_p) {
                self.consolidate()?;
                if prefill_causal {
                    for (qi, &qp) in q_pos.iter().enumerate() {
                        let eligible = self.page_pos.partition_point(|pp| pp[p_sz - 1] <= qp);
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
                        for b in 0..batch_size {
                            for hq in 0..num_q_heads {
                                let bh_idx = b * h_kv + (hq / group);
                                let q_idx = (b * num_q_heads + hq) * q_len + qi;
                                let q_vec = &q_cast[q_idx * d..(q_idx + 1) * d];
                                let acc = &mut accs[q_idx];
                                for &pid in &sel_per_bh[bh_idx] {
                                    self.accum_page(
                                        acc,
                                        bh_idx,
                                        pid,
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
                            }
                        }
                    }
                } else {
                    let sel_per_bh = self.select_topk_pages_per_head(
                        q_rot,
                        batch_size,
                        num_q_heads,
                        q_len,
                        k_req,
                    )?;
                    for b in 0..batch_size {
                        for hq in 0..num_q_heads {
                            let bh_idx = b * h_kv + (hq / group);
                            for (qi, &qp) in q_pos.iter().enumerate() {
                                let q_idx = (b * num_q_heads + hq) * q_len + qi;
                                let q_vec = &q_cast[q_idx * d..(q_idx + 1) * d];
                                let acc = &mut accs[q_idx];
                                for &pid in &sel_per_bh[bh_idx] {
                                    self.accum_page(
                                        acc,
                                        bh_idx,
                                        pid,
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
                            }
                        }
                    }
                }
            } else {
                // Full dense scan over all pages
                for b in 0..batch_size {
                    for hq in 0..num_q_heads {
                        let bh_idx = b * h_kv + (hq / group);
                        for (qi, &qp) in q_pos.iter().enumerate() {
                            let q_idx = (b * num_q_heads + hq) * q_len + qi;
                            let q_vec = &q_cast[q_idx * d..(q_idx + 1) * d];
                            let acc = &mut accs[q_idx];
                            for pid in 0..n_p {
                                if prefill_causal && self.page_pos[pid][0] > qp {
                                    continue;
                                }
                                let p_causal = prefill_causal && self.page_pos[pid][p_sz - 1] > qp;
                                self.accum_page(
                                    acc,
                                    bh_idx,
                                    pid,
                                    hq,
                                    qp,
                                    q_idx,
                                    q_vec,
                                    q_r_all.as_deref(),
                                    q_s_all.as_deref(),
                                    p_causal,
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
                    let bh_idx = b * h_kv + (hq / group);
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
                            let mut dot = 0.0f64;
                            for j in 0..d {
                                dot += f64::from(q_vec[j]) * f64::from(tk[ti * d + j]);
                            }
                            let mut sc = dot * inv_sqrt_d;
                            if let Some(f) = rel_bias_fn {
                                sc += f64::from(f(hq, qp, kp));
                            }
                            acc.push(sc, &tv[ti * d..(ti + 1) * d], false);
                        }
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(total_queries * d);
        for acc in &accs {
            out.extend_from_slice(&acc.finalize(self.cfg.codec.as_ref())?);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn accum_page(
        &self,
        acc: &mut DualOnlineSoftmax,
        bh_idx: usize,
        pid: usize,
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
        let ppos = &self.page_pos[pid];

        if let (Some(codec), Some(qr_all), Some(qs_all)) = (&self.cfg.codec, q_r_all, q_s_all) {
            let chunk = &self.tq_pages[pid][bh_idx];
            let qr = &qr_all[q_idx * d..(q_idx + 1) * d];
            let qs = &qs_all[q_idx * d..(q_idx + 1) * d];
            let (scores, v_rot) = codec.tile_scores_and_v(qr, qs, 1, chunk)?;
            for (ti, &kp) in ppos.iter().enumerate() {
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
            let kp_buf = &self.raw_k_pages[pid][bh_idx];
            let vp_buf = &self.raw_v_pages[pid][bh_idx];
            for (ti, &kp) in ppos.iter().enumerate() {
                if needs_causal && kp > qp {
                    continue;
                }
                let mut dot = 0.0f64;
                for j in 0..d {
                    dot += f64::from(q_vec[j]) * f64::from(kp_buf[ti * d + j]);
                }
                let mut sc = dot * inv_sqrt_d;
                if let Some(f) = rel_bias_fn {
                    sc += f64::from(f(hq, qp, kp));
                }
                acc.push(sc, &vp_buf[ti * d..(ti + 1) * d], false);
            }
        }
        Ok(())
    }
}

fn concat_page_digests(chunks: &[UpperBoundPageDigest]) -> Result<UpperBoundPageDigest, KvError> {
    let first = chunks
        .first()
        .ok_or(KvError::InvalidParameter("empty digest chunk list"))?;
    let bh = first.batch_size * first.num_kv_heads;
    let d = first.head_dim;
    let has_ball = first.has_ball();
    let total_pages: usize = chunks.iter().map(|c| c.num_pages).sum();

    let out_len = bh * total_pages * d;
    let mut k_min = Vec::with_capacity(out_len);
    let mut k_max = Vec::with_capacity(out_len);
    let mut center = if has_ball {
        Some(Vec::with_capacity(out_len))
    } else {
        None
    };
    let mut radius = if has_ball {
        Some(Vec::with_capacity(bh * total_pages))
    } else {
        None
    };

    for h in 0..bh {
        for c in chunks {
            let seg = c.num_pages * d;
            let off = h * seg;
            k_min.extend_from_slice(&c.k_min[off..off + seg]);
            k_max.extend_from_slice(&c.k_max[off..off + seg]);
            if let (Some(dst), Some(src)) = (center.as_mut(), c.center.as_ref()) {
                dst.extend_from_slice(&src[off..off + seg]);
            }
            if let (Some(dst), Some(src)) = (radius.as_mut(), c.radius.as_ref()) {
                let roff = h * c.num_pages;
                dst.extend_from_slice(&src[roff..roff + c.num_pages]);
            }
        }
    }

    Ok(UpperBoundPageDigest {
        batch_size: first.batch_size,
        num_kv_heads: first.num_kv_heads,
        num_pages: total_pages,
        head_dim: d,
        precision: first.precision,
        k_min,
        k_max,
        center,
        radius,
    })
}

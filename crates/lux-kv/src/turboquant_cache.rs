//! v0.9 `TurboQuantLayerCache` (`torch_core/turboquant_kv.py:311-569`, `Lux.Exec.TurboQuant`).
//!
//! Keeps exact sink (`sink_tokens`) and recent staging window (`recent_window`) in BF16,
//! flushing full tiles (`tile_size`) into rotated quantized cold storage via [`TurboQuantCodec`]
//! using the Lean-verified flush state machine (`lux_verified_core::quant_pack::tq_append`)
//! and middle-tile causal skip (`tq_tile_needs_causal`).

use lux_math::float_bits::round_to_bf16;
use lux_math::turboquant::{QuantizedTqChunk, TurboQuantCodec};
use lux_verified_core::quant_pack::{
    tq_append, tq_flush_init, tq_tile_needs_causal, TqFlushState,
};
use lux_verified_core::state_machine::is_non_decreasing;

use crate::photon_semigroup::DualOnlineSoftmax;
use crate::KvError;

/// Byte-footprint summary matching `TurboQuantLayerCache.nbytes_summary()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TurboQuantBytesSummary {
    pub sink_tail_bytes: usize,
    pub tile_bytes: usize,
    pub total_bytes: usize,
}

/// Per-layer TurboQuant + Exact Sink/Recent KV cache (`turboquant_kv.py:312-569`).
pub struct TurboQuantLayerCache {
    codec: TurboQuantCodec,
    sink_tokens: usize,
    recent_window: usize,
    tile_size: usize,

    batch_size: usize,
    num_kv_heads: usize,
    initialized: bool,
    flush_state: TqFlushState,
    last_pos: Option<u64>,

    sink_k: Vec<Vec<f32>>,
    sink_v: Vec<Vec<f32>>,
    sink_pos: Vec<u64>,

    tail_k: Vec<Vec<f32>>,
    tail_v: Vec<Vec<f32>>,
    tail_pos: Vec<u64>,

    /// Flushed quantized middle tiles: `(per_bh_chunks, tile_positions)`.
    tiles: Vec<(Vec<QuantizedTqChunk>, Vec<u64>)>,
}

impl TurboQuantLayerCache {
    pub fn new(
        codec: TurboQuantCodec,
        sink_tokens: usize,
        recent_window: usize,
        tile_size: usize,
    ) -> Result<Self, KvError> {
        if tile_size == 0 {
            return Err(KvError::InvalidParameter("tile_size must be >= 1"));
        }
        Ok(Self {
            codec,
            sink_tokens,
            recent_window,
            tile_size,
            batch_size: 0,
            num_kv_heads: 0,
            initialized: false,
            flush_state: tq_flush_init(),
            last_pos: None,
            sink_k: Vec::new(),
            sink_v: Vec::new(),
            sink_pos: Vec::new(),
            tail_k: Vec::new(),
            tail_v: Vec::new(),
            tail_pos: Vec::new(),
            tiles: Vec::new(),
        })
    }

    pub fn codec(&self) -> &TurboQuantCodec {
        &self.codec
    }

    pub fn total_tokens(&self) -> usize {
        self.flush_state.total as usize
    }

    pub fn num_tiles(&self) -> usize {
        self.tiles.len()
    }

    pub fn sink_len(&self) -> usize {
        self.sink_pos.len()
    }

    pub fn tail_len(&self) -> usize {
        self.tail_pos.len()
    }

    pub fn flush_state(&self) -> TqFlushState {
        self.flush_state
    }

    /// Appends post-RoPE `k_rot` and `v` of flat shape `[B, H_kv, T, D]` with monotonic `pos[T]`,
    /// flushing tiles whenever `tail >= recent_window + tile_size`.
    pub fn append(
        &mut self,
        k_rot: &[f32],
        v: &[f32],
        pos: &[u64],
        batch_size: usize,
        num_kv_heads: usize,
    ) -> Result<(), KvError> {
        let t_in = pos.len();
        if t_in == 0 {
            return Ok(());
        }
        if batch_size == 0 || num_kv_heads == 0 {
            return Err(KvError::InvalidParameter(
                "batch_size and num_kv_heads must be > 0",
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
        let d = self.codec.dim;
        let expected = batch_size * num_kv_heads * t_in * d;
        if k_rot.len() != expected || v.len() != expected {
            return Err(KvError::ShapeMismatch(
                "k_rot/v length != B * H_kv * T * codec.dim",
            ));
        }

        let bh = batch_size * num_kv_heads;
        if !self.initialized {
            self.batch_size = batch_size;
            self.num_kv_heads = num_kv_heads;
            self.sink_k = vec![Vec::new(); bh];
            self.sink_v = vec![Vec::new(); bh];
            self.tail_k = vec![Vec::new(); bh];
            self.tail_v = vec![Vec::new(); bh];
            self.initialized = true;
        } else if self.batch_size != batch_size || self.num_kv_heads != num_kv_heads {
            return Err(KvError::ShapeMismatch(
                "append shape does not match initialized cache dimensions",
            ));
        }

        let next_state = tq_append(
            self.tile_size as u64,
            self.sink_tokens as u64,
            self.recent_window as u64,
            self.flush_state,
            t_in as u64,
        )
        .ok_or(KvError::Overflow)?;

        // 1. Exact BF16 Sink
        let take_sink = self.sink_tokens.saturating_sub(self.sink_pos.len()).min(t_in);
        if take_sink > 0 {
            for h in 0..bh {
                let src_base = h * t_in * d;
                for t in 0..take_sink {
                    let tb = src_base + t * d;
                    for j in 0..d {
                        self.sink_k[h].push(round_to_bf16(k_rot[tb + j]));
                        self.sink_v[h].push(round_to_bf16(v[tb + j]));
                    }
                }
            }
            self.sink_pos.extend_from_slice(&pos[..take_sink]);
        }

        // 2. Append remainder to exact BF16 Tail
        if take_sink < t_in {
            for h in 0..bh {
                let src_base = h * t_in * d;
                for t in take_sink..t_in {
                    let tb = src_base + t * d;
                    for j in 0..d {
                        self.tail_k[h].push(round_to_bf16(k_rot[tb + j]));
                        self.tail_v[h].push(round_to_bf16(v[tb + j]));
                    }
                }
            }
            self.tail_pos.extend_from_slice(&pos[take_sink..]);
        }

        // 3. Flush complete tiles whenever `tail_len >= recent_window + tile_size`
        let threshold = self.recent_window.saturating_add(self.tile_size);
        while self.tail_pos.len() >= threshold {
            let n_flush = self.tile_size;
            let mut tile_chunks = Vec::with_capacity(bh);
            for h in 0..bh {
                let k_sl = &self.tail_k[h][..n_flush * d];
                let v_sl = &self.tail_v[h][..n_flush * d];
                tile_chunks.push(self.codec.quantize_kv(k_sl, v_sl)?);
            }
            let t_pos = self.tail_pos[..n_flush].to_vec();
            self.tiles.push((tile_chunks, t_pos));

            for h in 0..bh {
                self.tail_k[h].drain(..n_flush * d);
                self.tail_v[h].drain(..n_flush * d);
            }
            self.tail_pos.drain(..n_flush);
        }

        self.flush_state = next_state;
        self.last_pos = Some(pos[t_in - 1]);
        debug_assert_eq!(self.sink_pos.len() as u64, self.flush_state.sink);
        debug_assert_eq!(self.tail_pos.len() as u64, self.flush_state.tail);
        debug_assert_eq!(self.tiles.len() as u64, self.flush_state.tiles);
        Ok(())
    }

    pub fn nbytes_summary(&self) -> TurboQuantBytesSummary {
        let mut sink_tail_bytes = (self.sink_pos.len() + self.tail_pos.len()) * 8;
        for v in self
            .sink_k
            .iter()
            .chain(&self.sink_v)
            .chain(&self.tail_k)
            .chain(&self.tail_v)
        {
            sink_tail_bytes += v.len() * 2;
        }
        let mut tile_bytes = 0usize;
        for (chunks, pos) in &self.tiles {
            tile_bytes += pos.len() * 8;
            for c in chunks {
                tile_bytes += c.k_packed.len()
                    + c.k_qjl_packed.len()
                    + c.k_norm_f16.len() * 2
                    + c.k_gamma_f16.len() * 2
                    + c.v_packed.len()
                    + c.v_norm_f16.len() * 2;
            }
        }
        TurboQuantBytesSummary {
            sink_tail_bytes,
            tile_bytes,
            total_bytes: sink_tail_bytes + tile_bytes,
        }
    }

    /// Tiled online-softmax attention over exact Sink + rotated quantized Middle Tiles + exact Tail.
    ///
    /// Pre-rotates queries ONCE and un-rotates the rotated value accumulator ONCE by linearity.
    /// Uses `tq_tile_needs_causal` to skip per-token causal masking on completely past middle tiles.
    pub fn attention_forward(
        &self,
        q_rot: &[f32],
        q_pos: &[u64],
        batch_size: usize,
        num_q_heads: usize,
        causal: bool,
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
        let d = self.codec.dim;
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

        let q_bf: Vec<f32> = q_rot.iter().map(|&x| round_to_bf16(x)).collect();
        let (q_r_all, q_s_all) = self.codec.rotate_queries(&q_bf)?;

        let group = num_q_heads / h_kv;
        let inv_sqrt_d = 1.0f64 / (d as f64).sqrt();
        let prefill_causal = causal && q_len > 1;
        let total_queries = batch_size * num_q_heads * q_len;
        let mut accs: Vec<DualOnlineSoftmax> = (0..total_queries)
            .map(|_| DualOnlineSoftmax::new(d, None))
            .collect();

        // 1. Exact Sink
        if !self.sink_pos.is_empty() {
            for b in 0..batch_size {
                for hq in 0..num_q_heads {
                    let bh_idx = b * h_kv + (hq / group);
                    let sk = &self.sink_k[bh_idx];
                    let sv = &self.sink_v[bh_idx];
                    for (qi, &qp) in q_pos.iter().enumerate() {
                        let q_idx = (b * num_q_heads + hq) * q_len + qi;
                        let q_vec = &q_bf[q_idx * d..(q_idx + 1) * d];
                        let acc = &mut accs[q_idx];
                        for (ti, &kp) in self.sink_pos.iter().enumerate() {
                            if prefill_causal && kp > qp {
                                continue;
                            }
                            let mut dot = 0.0f64;
                            for j in 0..d {
                                dot += f64::from(q_vec[j]) * f64::from(sk[ti * d + j]);
                            }
                            acc.push(dot * inv_sqrt_d, &sv[ti * d..(ti + 1) * d], false);
                        }
                    }
                }
            }
        }

        // 2. Rotated Quantized Middle Tiles (with middle-tile causal skip!)
        let q_max_pos = q_pos.iter().copied().max().unwrap_or(0);
        for (chunks, tile_pos) in &self.tiles {
            if prefill_causal && !tile_pos.is_empty() && tile_pos[0] > q_max_pos {
                // Entire tile lies strictly in the future of every query token.
                continue;
            }
            let needs_causal = tq_tile_needs_causal(causal, q_pos, tile_pos);
            for b in 0..batch_size {
                for hq in 0..num_q_heads {
                    let bh_idx = b * h_kv + (hq / group);
                    let chunk = &chunks[bh_idx];
                    let q_base = (b * num_q_heads + hq) * q_len;
                    let qr_slice = &q_r_all[q_base * d..(q_base + q_len) * d];
                    let qs_slice = &q_s_all[q_base * d..(q_base + q_len) * d];
                    let (scores, v_rot) =
                        self.codec
                            .tile_scores_and_v(qr_slice, qs_slice, q_len, chunk)?;
                    let n_t = tile_pos.len();
                    for (qi, &qp) in q_pos.iter().enumerate() {
                        let acc = &mut accs[q_base + qi];
                        let s_row = &scores[qi * n_t..(qi + 1) * n_t];
                        for (ti, &kp) in tile_pos.iter().enumerate() {
                            if needs_causal && kp > qp {
                                continue;
                            }
                            acc.push(f64::from(s_row[ti]) * inv_sqrt_d, &v_rot[ti * d..(ti + 1) * d], true);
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
                        let q_vec = &q_bf[q_idx * d..(q_idx + 1) * d];
                        let acc = &mut accs[q_idx];
                        for (ti, &kp) in self.tail_pos.iter().enumerate() {
                            if prefill_causal && kp > qp {
                                continue;
                            }
                            let mut dot = 0.0f64;
                            for j in 0..d {
                                dot += f64::from(q_vec[j]) * f64::from(tk[ti * d + j]);
                            }
                            acc.push(dot * inv_sqrt_d, &tv[ti * d..(ti + 1) * d], false);
                        }
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(total_queries * d);
        for acc in &accs {
            out.extend_from_slice(&acc.finalize(Some(&self.codec))?);
        }
        Ok(out)
    }
}

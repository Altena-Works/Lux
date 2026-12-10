//! Pure-Rust CPU Transformer forward pass wired to `lux-kv` (`PhotonSemigroupPagedKVCache` and
//! `RaggedKVCache`) and `deltanet` (Batched-TRSM chunked prefill + `[k, q]` 1-GEMV recurrent step).
//!
//! Supports:
//! - Qwen2.5 Dense GQA (standard RMSNorm, full RoPE, optional Q/K/V bias, SwiGLU MLP)
//! - Qwen3.5 Hybrid GDN + Gated Full Attention (zero-centered `(1 + w)` RMSNorm, QK-Norm,
//!   Gated Q, Partial-RoPE, Gated DeltaNet with depthwise causal conv1d + FP32 state `S`)
//! - Bounded `lm_head` skip (`LogitsMode::Skip`) and `logits_to_keep = 1` (`LogitsMode::LastOnly`)

use std::collections::BTreeMap;

use lux_kv::adapter::PhotonLayerAdapter;
use lux_kv::photon_semigroup::{PhotonSemigroupConfig, PhotonSemigroupPagedKVCache};
use lux_kv::ragged::{RaggedConfig, RaggedKVCache};
use lux_math::rope::{apply_rope_partial_f32_batch, yarn_frequencies, RoPESpec};

use crate::deltanet::{fast_deltanet_prefill, DeltaNetDims, DeltaNetLayerState};
use crate::profile::{ArchKind, LayerKind, ModelProfile};
use crate::ModelError;

/// Row-major dense linear layer `y = x @ W^T (+ b)` with `W: [out_features, in_features]`.
#[derive(Clone, Debug)]
pub struct LinearWeight {
    pub out_features: usize,
    pub in_features: usize,
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

impl LinearWeight {
    pub fn new(
        out_features: usize,
        in_features: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self, ModelError> {
        if weight.len() != out_features * in_features {
            return Err(ModelError::ShapeMismatch(
                "LinearWeight weight.len() != out_features * in_features",
            ));
        }
        if let Some(ref b) = bias {
            if b.len() != out_features {
                return Err(ModelError::ShapeMismatch(
                    "LinearWeight bias.len() != out_features",
                ));
            }
        }
        Ok(Self {
            out_features,
            in_features,
            weight,
            bias,
        })
    }

    /// Computes `y[t, o] = sum_i x[t, i] * W[o, i] (+ b[o])` for `x: [rows, in_features]`.
    pub fn forward(&self, x: &[f32], rows: usize) -> Result<Vec<f32>, ModelError> {
        if x.len() != rows * self.in_features {
            return Err(ModelError::ShapeMismatch(
                "LinearWeight::forward input length != rows * in_features",
            ));
        }
        let mut out = vec![0.0f32; rows * self.out_features];
        for r in 0..rows {
            let x_row = &x[r * self.in_features..(r + 1) * self.in_features];
            let y_row = &mut out[r * self.out_features..(r + 1) * self.out_features];
            for o in 0..self.out_features {
                let w_row = &self.weight[o * self.in_features..(o + 1) * self.in_features];
                let mut acc = match &self.bias {
                    Some(b) => b[o],
                    None => 0.0f32,
                };
                for i in 0..self.in_features {
                    acc += x_row[i] * w_row[i];
                }
                y_row[o] = acc;
            }
        }
        Ok(out)
    }
}

/// SwiGLU feed-forward block weights (`down(silu(gate(x)) * up(x))`).
#[derive(Clone, Debug)]
pub struct MlpWeights {
    pub gate_proj: LinearWeight,
    pub up_proj: LinearWeight,
    pub down_proj: LinearWeight,
}

/// Full self-attention weights supporting both Qwen2.5 Dense GQA and Qwen3.5 Gated Q + QK-Norm.
#[derive(Clone, Debug)]
pub struct FullAttnWeights {
    /// `[H_q * D, H]` when `!gated_q`, or `[2 * H_q * D, H]` when `gated_q` (per-head `[q, gate]`).
    pub q_proj: LinearWeight,
    pub k_proj: LinearWeight,
    pub v_proj: LinearWeight,
    pub o_proj: LinearWeight,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub gated_q: bool,
}

/// Gated DeltaNet linear-attention layer weights (Qwen3.5 Hybrid / Qwen3.8-FN).
#[derive(Clone, Debug)]
pub struct DeltaNetLayerWeights {
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub q_proj: LinearWeight,
    pub k_proj: LinearWeight,
    pub v_proj: LinearWeight,
    pub g_proj: LinearWeight,
    pub beta_proj: LinearWeight,
    pub z_proj: Option<LinearWeight>,
    /// Optional depthwise causal conv1d weight `[conv_dim, conv_kernel_size]` over `[q, k, v]`.
    pub conv_weight: Option<Vec<f32>>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm_weight: Vec<f32>,
    pub o_proj: LinearWeight,
}

/// Attention variant per decoder block.
#[derive(Clone, Debug)]
pub enum LayerAttnWeights {
    Full(Box<FullAttnWeights>),
    DeltaNet(Box<DeltaNetLayerWeights>),
}

/// Single decoder block weights.
#[derive(Clone, Debug)]
pub struct LayerBlockWeights {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub attn: LayerAttnWeights,
    pub mlp: MlpWeights,
}

/// Complete Transformer model weights for CPU inference.
#[derive(Clone, Debug)]
pub struct TransformerWeights {
    pub profile: ModelProfile,
    /// `[vocab_size, hidden_size]`
    pub embed_tokens: Vec<f32>,
    pub layers: Vec<LayerBlockWeights>,
    pub final_norm: Vec<f32>,
    pub lm_head: LinearWeight,
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Deterministic RMSNorm over `[rows, dim]` in FP32.
///
/// When `zero_centered == true` (Qwen3.5/Qwen3.8), multiplies by `(1.0 + weight[j])`;
/// otherwise multiplies by `weight[j]`.
pub fn rmsnorm_rows(
    x: &[f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    eps: f32,
    zero_centered: bool,
) -> Result<Vec<f32>, ModelError> {
    if x.len() != rows * dim || weight.len() != dim {
        return Err(ModelError::ShapeMismatch("rmsnorm shape mismatch"));
    }
    let mut out = vec![0.0f32; rows * dim];
    let inv_dim = 1.0f32 / (dim as f32);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let yr = &mut out[r * dim..(r + 1) * dim];
        let mut sq = 0.0f32;
        for &v in xr {
            sq += v * v;
        }
        let inv_rms = 1.0f32 / (sq * inv_dim + eps).sqrt();
        for j in 0..dim {
            let scale = if zero_centered {
                1.0 + weight[j]
            } else {
                weight[j]
            };
            yr[j] = xr[j] * inv_rms * scale;
        }
    }
    Ok(out)
}

/// SwiGLU MLP forward pass over `[rows, hidden]`.
pub fn swiglu_mlp_forward(
    x: &[f32],
    rows: usize,
    mlp: &MlpWeights,
) -> Result<Vec<f32>, ModelError> {
    let gate = mlp.gate_proj.forward(x, rows)?;
    let up = mlp.up_proj.forward(x, rows)?;
    let inter = mlp.gate_proj.out_features;
    let mut act = vec![0.0f32; rows * inter];
    for i in 0..act.len() {
        act[i] = silu(gate[i]) * up[i];
    }
    mlp.down_proj.forward(&act, rows)
}

/// Controls how much of `lm_head` is evaluated during a forward pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogitsMode {
    /// Compute logits for all `seq_len` positions (`[seq_len, vocab_size]`).
    All,
    /// Compute logits for ONLY the final position (`logits_to_keep = 1`, `[1, vocab_size]`).
    LastOnly,
    /// Skip `lm_head` completely (`logits = None`, 0 bytes allocated) — intermediate prefill chunks.
    Skip,
}

/// KV-cache engine selection for Full-Attention layers.
#[derive(Clone)]
pub enum KvCacheMode {
    PhotonSemigroup(Box<PhotonSemigroupConfig>),
    Ragged(RaggedConfig),
}

impl std::fmt::Debug for KvCacheMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PhotonSemigroup(c) => f
                .debug_struct("PhotonSemigroup")
                .field("block_size", &c.block_size)
                .field("sink_tokens", &c.sink_tokens)
                .field("recent_window", &c.recent_window)
                .finish(),
            Self::Ragged(c) => f.debug_tuple("Ragged").field(c).finish(),
        }
    }
}

/// Per-layer wrapper around [`PhotonSemigroupPagedKVCache`] adding rollback support via committed
/// post-RoPE history replay (zero modifications to `lux-kv`).
pub struct PhotonSemigroupLayerCache {
    pub cfg: PhotonSemigroupConfig,
    pub cache: PhotonSemigroupPagedKVCache,
    pub top_k_blocks: Option<usize>,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    track_history: bool,
    hist_k: Vec<Vec<f32>>,
    hist_v: Vec<Vec<f32>>,
    hist_pos: Vec<u64>,
}

impl PhotonSemigroupLayerCache {
    pub fn new(
        cfg: PhotonSemigroupConfig,
        top_k_blocks: Option<usize>,
        num_kv_heads: usize,
        head_dim: usize,
        track_history: bool,
    ) -> Result<Self, ModelError> {
        let cache = PhotonSemigroupPagedKVCache::new(cfg.clone())?;
        Ok(Self {
            cfg,
            cache,
            top_k_blocks,
            num_kv_heads,
            head_dim,
            track_history,
            hist_k: vec![Vec::new(); num_kv_heads],
            hist_v: vec![Vec::new(); num_kv_heads],
            hist_pos: Vec::new(),
        })
    }

    /// Appends post-RoPE `[1, H_kv, L, D]` keys/values at `positions[L]`.
    pub fn append(&mut self, k_rot: &[f32], v: &[f32], positions: &[u64]) -> Result<(), ModelError> {
        let seq_len = positions.len();
        self.cache
            .append(k_rot, v, positions, 1, self.num_kv_heads, self.head_dim)?;
        if self.track_history && seq_len > 0 {
            let d = self.head_dim;
            for h in 0..self.num_kv_heads {
                let start = h * seq_len * d;
                let end = start + seq_len * d;
                self.hist_k[h].extend_from_slice(&k_rot[start..end]);
                self.hist_v[h].extend_from_slice(&v[start..end]);
            }
            self.hist_pos.extend_from_slice(positions);
        }
        Ok(())
    }

    pub fn attention_forward(
        &mut self,
        q_rot: &[f32],
        q_pos: &[u64],
        num_q_heads: usize,
        causal: bool,
    ) -> Result<Vec<f32>, ModelError> {
        let out = self.cache.attention_forward(
            q_rot,
            q_pos,
            1,
            num_q_heads,
            self.top_k_blocks,
            causal,
            None,
            None,
        )?;
        Ok(out)
    }

    /// Exact rollback of `n_rejected` speculative tokens by truncating committed history and
    /// replaying into a fresh [`PhotonSemigroupPagedKVCache`].
    pub fn rollback_tokens(&mut self, n_rejected: usize) -> Result<(), ModelError> {
        if n_rejected == 0 {
            return Ok(());
        }
        if !self.track_history {
            return Err(ModelError::InvalidConfig(
                "PhotonSemigroupLayerCache rollback requires track_history=true".into(),
            ));
        }
        let keep = self.hist_pos.len().saturating_sub(n_rejected);
        let d = self.head_dim;
        self.hist_pos.truncate(keep);
        for h in 0..self.num_kv_heads {
            self.hist_k[h].truncate(keep * d);
            self.hist_v[h].truncate(keep * d);
        }
        self.cache = PhotonSemigroupPagedKVCache::new(self.cfg.clone())?;
        if keep > 0 {
            let mut k_flat = Vec::with_capacity(self.num_kv_heads * keep * d);
            let mut v_flat = Vec::with_capacity(self.num_kv_heads * keep * d);
            for h in 0..self.num_kv_heads {
                k_flat.extend_from_slice(&self.hist_k[h]);
                v_flat.extend_from_slice(&self.hist_v[h]);
            }
            self.cache
                .append(&k_flat, &v_flat, &self.hist_pos, 1, self.num_kv_heads, d)?;
        }
        Ok(())
    }

    pub fn total_tokens(&self) -> usize {
        self.cache.total_tokens()
    }
}

/// Per-layer full-attention KV cache backend.
pub enum FullAttnLayerCache {
    PhotonSemigroup(Box<PhotonSemigroupLayerCache>),
    Ragged(Box<RaggedKVCache>),
}

/// Complete multi-layer cache for hybrid or dense Transformers.
pub struct ModelCache {
    pub full_attn: BTreeMap<usize, FullAttnLayerCache>,
    pub deltanet: BTreeMap<usize, DeltaNetLayerState>,
    pub spec: RoPESpec,
    pub omega: Vec<f64>,
    pub seq_len: usize,
}

impl ModelCache {
    pub fn new(
        weights: &TransformerWeights,
        mode: &KvCacheMode,
        top_k_blocks: Option<usize>,
        ring_slots: usize,
        track_semigroup_history: bool,
    ) -> Result<Self, ModelError> {
        let profile = &weights.profile;
        let spec = profile.rope_spec()?;
        let omega = yarn_frequencies(&spec)?;

        let mut full_attn = BTreeMap::new();
        let mut deltanet = BTreeMap::new();

        for (lid, layer) in weights.layers.iter().enumerate() {
            match &layer.attn {
                LayerAttnWeights::Full(_) => {
                    let layer_cache = match mode {
                        KvCacheMode::PhotonSemigroup(ps_cfg) => {
                            FullAttnLayerCache::PhotonSemigroup(Box::new(
                                PhotonSemigroupLayerCache::new(
                                    (**ps_cfg).clone(),
                                    top_k_blocks,
                                    profile.num_key_value_heads,
                                    profile.head_dim,
                                    track_semigroup_history,
                                )?,
                            ))
                        }
                        KvCacheMode::Ragged(rag_cfg) => {
                            let adapter = PhotonLayerAdapter::new(
                                lid,
                                profile.num_attention_heads,
                                profile.num_key_value_heads,
                                spec.clone(),
                                8,
                            )?;
                            FullAttnLayerCache::Ragged(Box::new(RaggedKVCache::new(
                                rag_cfg.clone(),
                                adapter,
                            )?))
                        }
                    };
                    full_attn.insert(lid, layer_cache);
                }
                LayerAttnWeights::DeltaNet(dn) => {
                    let dims = DeltaNetDims {
                        batch_size: 1,
                        num_k_heads: dn.num_k_heads,
                        num_v_heads: dn.num_v_heads,
                        k_head_dim: dn.k_head_dim,
                        v_head_dim: dn.v_head_dim,
                    };
                    let conv_dim = if dn.conv_weight.is_some() {
                        2 * dn.num_k_heads * dn.k_head_dim + dn.num_v_heads * dn.v_head_dim
                    } else {
                        0
                    };
                    let k_sz = if dn.conv_weight.is_some() {
                        dn.conv_kernel_size
                    } else {
                        0
                    };
                    deltanet.insert(lid, DeltaNetLayerState::new(dims, conv_dim, k_sz, ring_slots)?);
                }
            }
        }

        Ok(Self {
            full_attn,
            deltanet,
            spec,
            omega,
            seq_len: 0,
        })
    }

    /// Rolls back `n_rejected` tokens across all Full-Attention caches and restores all
    /// Gated DeltaNet layers from their O(1) ring buffer at `deltanet_ring_step`.
    pub fn rollback_tokens(
        &mut self,
        n_rejected: usize,
        deltanet_ring_step: Option<usize>,
    ) -> Result<(), ModelError> {
        if n_rejected > 0 {
            self.seq_len = self.seq_len.saturating_sub(n_rejected);
            for layer_cache in self.full_attn.values_mut() {
                match layer_cache {
                    FullAttnLayerCache::PhotonSemigroup(ps) => ps.rollback_tokens(n_rejected)?,
                    FullAttnLayerCache::Ragged(rag) => rag.rollback_tokens(n_rejected)?,
                }
            }
            if let Some(step_idx) = deltanet_ring_step {
                for dn in self.deltanet.values_mut() {
                    dn.restore_from_ring(step_idx)?;
                }
            }
        }
        self.finalize_demotions()?;
        Ok(())
    }

    pub fn finalize_demotions(&mut self) -> Result<(), ModelError> {
        for layer_cache in self.full_attn.values_mut() {
            if let FullAttnLayerCache::Ragged(rag) = layer_cache {
                rag.finalize_demotions()?;
            }
        }
        Ok(())
    }
}

/// Output of [`forward_transformer`].
#[derive(Clone, Debug)]
pub struct ForwardOutput {
    /// Logits `[logits_rows, vocab_size]` when `LogitsMode::All` or `LogitsMode::LastOnly`,
    /// or `None` when `LogitsMode::Skip`.
    pub logits: Option<Vec<f32>>,
    pub logits_rows: usize,
    /// Post-`final_norm` hidden state for the last token `[hidden_size]`.
    pub last_hidden: Vec<f32>,
    /// Optional post-`final_norm` hidden states for all positions `[seq_len * hidden_size]`.
    pub all_hidden: Option<Vec<f32>>,
}

/// Executes a deterministic CPU Transformer forward pass for `token_ids[L]` at `positions[L]`.
#[allow(clippy::too_many_arguments)]
pub fn forward_transformer(
    weights: &TransformerWeights,
    cache: &mut ModelCache,
    token_ids: &[u32],
    positions: &[u64],
    logits_mode: LogitsMode,
    return_all_hidden: bool,
    record_deltanet_ring: bool,
    defer_demote: bool,
) -> Result<ForwardOutput, ModelError> {
    let seq_len = token_ids.len();
    if seq_len == 0 || positions.len() != seq_len {
        return Err(ModelError::ShapeMismatch(
            "token_ids and positions must be non-empty and equal length",
        ));
    }

    let profile = &weights.profile;
    let hidden = profile.hidden_size;
    let vocab = profile.vocab_size;
    let eps = profile.rms_norm_eps;
    let zero_c = profile.zero_centered_rmsnorm;

    // 1. Token embedding lookup `[seq_len, hidden]`
    let mut x = vec![0.0f32; seq_len * hidden];
    for (t, &tok) in token_ids.iter().enumerate() {
        let tid = tok as usize;
        if tid >= vocab {
            return Err(ModelError::InvalidConfig(format!(
                "token_id {tid} >= vocab_size {vocab}"
            )));
        }
        x[t * hidden..(t + 1) * hidden]
            .copy_from_slice(&weights.embed_tokens[tid * hidden..(tid + 1) * hidden]);
    }

    let pos_f64: Vec<f64> = positions.iter().map(|&p| p as f64).collect();

    // 2. Decoder layers
    for (lid, layer) in weights.layers.iter().enumerate() {
        let xn = rmsnorm_rows(&x, seq_len, hidden, &layer.input_layernorm, eps, zero_c)?;

        let attn_out = match &layer.attn {
            LayerAttnWeights::Full(fa) => {
                let layer_cache = cache
                    .full_attn
                    .get_mut(&lid)
                    .ok_or_else(|| ModelError::InvalidConfig(format!("missing full-attn cache for layer {lid}")))?;
                forward_full_attn(
                    &xn,
                    seq_len,
                    positions,
                    &pos_f64,
                    fa,
                    layer_cache,
                    &cache.spec,
                    &cache.omega,
                    profile.num_attention_heads,
                    profile.num_key_value_heads,
                    profile.head_dim,
                    eps,
                    zero_c,
                    defer_demote,
                )?
            }
            LayerAttnWeights::DeltaNet(dn) => {
                let dn_state = cache
                    .deltanet
                    .get_mut(&lid)
                    .ok_or_else(|| ModelError::InvalidConfig(format!("missing deltanet state for layer {lid}")))?;
                forward_deltanet_layer(&xn, seq_len, dn, dn_state, eps, zero_c, record_deltanet_ring)?
            }
        };

        // Residual 1
        for i in 0..x.len() {
            x[i] += attn_out[i];
        }

        // MLP + Residual 2
        let xn2 = rmsnorm_rows(
            &x,
            seq_len,
            hidden,
            &layer.post_attention_layernorm,
            eps,
            zero_c,
        )?;
        let mlp_out = swiglu_mlp_forward(&xn2, seq_len, &layer.mlp)?;
        for i in 0..x.len() {
            x[i] += mlp_out[i];
        }
    }

    cache.seq_len += seq_len;

    // 3. Final norm
    let normed = rmsnorm_rows(&x, seq_len, hidden, &weights.final_norm, eps, zero_c)?;
    let last_hidden = normed[(seq_len - 1) * hidden..seq_len * hidden].to_vec();

    // 4. Bounded lm_head evaluation (`Skip` / `LastOnly` / `All`)
    let (logits, logits_rows) = match logits_mode {
        LogitsMode::Skip => (None, 0),
        LogitsMode::LastOnly => {
            let row = weights.lm_head.forward(&last_hidden, 1)?;
            (Some(row), 1)
        }
        LogitsMode::All => {
            let all = weights.lm_head.forward(&normed, seq_len)?;
            (Some(all), seq_len)
        }
    };

    let all_hidden = if return_all_hidden {
        Some(normed)
    } else {
        None
    };

    Ok(ForwardOutput {
        logits,
        logits_rows,
        last_hidden,
        all_hidden,
    })
}

#[allow(clippy::too_many_arguments)]
fn forward_full_attn(
    xn: &[f32],
    seq_len: usize,
    positions: &[u64],
    pos_f64: &[f64],
    fa: &FullAttnWeights,
    layer_cache: &mut FullAttnLayerCache,
    spec: &RoPESpec,
    omega: &[f64],
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f32,
    zero_centered: bool,
    defer_demote: bool,
) -> Result<Vec<f32>, ModelError> {
    let q_raw = fa.q_proj.forward(xn, seq_len)?;
    let k_raw = fa.k_proj.forward(xn, seq_len)?;
    let v_raw = fa.v_proj.forward(xn, seq_len)?;

    // Split optional Q gate (Qwen3.5: q_proj outputs [seq_len, H_q, 2 * D]) and arrange [H, L, D]
    let mut q_heads = vec![0.0f32; num_q_heads * seq_len * head_dim];
    let mut gate = if fa.gated_q {
        Some(vec![0.0f32; seq_len * num_q_heads * head_dim])
    } else {
        None
    };

    for t in 0..seq_len {
        for h in 0..num_q_heads {
            let dst = (h * seq_len + t) * head_dim;
            if fa.gated_q {
                let src = (t * num_q_heads + h) * (2 * head_dim);
                q_heads[dst..dst + head_dim].copy_from_slice(&q_raw[src..src + head_dim]);
                if let Some(ref mut g_buf) = gate {
                    let g_dst = (t * num_q_heads + h) * head_dim;
                    g_buf[g_dst..g_dst + head_dim]
                        .copy_from_slice(&q_raw[src + head_dim..src + 2 * head_dim]);
                }
            } else {
                let src = (t * num_q_heads + h) * head_dim;
                q_heads[dst..dst + head_dim].copy_from_slice(&q_raw[src..src + head_dim]);
            }
        }
    }

    let mut k_heads = vec![0.0f32; num_kv_heads * seq_len * head_dim];
    let mut v_heads = vec![0.0f32; num_kv_heads * seq_len * head_dim];
    for t in 0..seq_len {
        for h in 0..num_kv_heads {
            let dst = (h * seq_len + t) * head_dim;
            let src = (t * num_kv_heads + h) * head_dim;
            k_heads[dst..dst + head_dim].copy_from_slice(&k_raw[src..src + head_dim]);
            v_heads[dst..dst + head_dim].copy_from_slice(&v_raw[src..src + head_dim]);
        }
    }

    // Optional per-head QK-Norm
    if let Some(ref wq) = fa.q_norm {
        q_heads = rmsnorm_rows(
            &q_heads,
            num_q_heads * seq_len,
            head_dim,
            wq,
            eps,
            zero_centered,
        )?;
    }
    if let Some(ref wk) = fa.k_norm {
        k_heads = rmsnorm_rows(
            &k_heads,
            num_kv_heads * seq_len,
            head_dim,
            wk,
            eps,
            zero_centered,
        )?;
    }

    // Attention via wired `lux-kv` engine (`PhotonSemigroup` takes post-RoPE f32, `Ragged` takes pre-RoPE f64)
    let attn_hld: Vec<f32> = match layer_cache {
        FullAttnLayerCache::PhotonSemigroup(ps) => {
            let mut q_rot = Vec::with_capacity(q_heads.len());
            for h in 0..num_q_heads {
                let sl = &q_heads[h * seq_len * head_dim..(h + 1) * seq_len * head_dim];
                let rot = apply_rope_partial_f32_batch(sl, pos_f64, spec, Some(omega))?;
                q_rot.extend_from_slice(&rot);
            }
            let mut k_rot = Vec::with_capacity(k_heads.len());
            for h in 0..num_kv_heads {
                let sl = &k_heads[h * seq_len * head_dim..(h + 1) * seq_len * head_dim];
                let rot = apply_rope_partial_f32_batch(sl, pos_f64, spec, Some(omega))?;
                k_rot.extend_from_slice(&rot);
            }
            ps.append(&k_rot, &v_heads, positions)?;
            ps.attention_forward(&q_rot, positions, num_q_heads, true)?
        }
        FullAttnLayerCache::Ragged(rag) => {
            let q_f64: Vec<f64> = q_heads.iter().map(|&x| f64::from(x)).collect();
            let k_f64: Vec<f64> = k_heads.iter().map(|&x| f64::from(x)).collect();
            let v_f64: Vec<f64> = v_heads.iter().map(|&x| f64::from(x)).collect();
            rag.append_kv(&k_f64, &v_f64, positions, 1, defer_demote)?;
            let (out_f64, _diag) = rag.attention_forward(&q_f64, positions, true, None, None)?;
            out_f64.into_iter().map(|x| x as f32).collect()
        }
    };

    // Transpose `[H_q, seq_len, D]` -> `[seq_len, H_q * D]` and apply optional Q gate
    let mut merged = vec![0.0f32; seq_len * num_q_heads * head_dim];
    for t in 0..seq_len {
        for h in 0..num_q_heads {
            let src = (h * seq_len + t) * head_dim;
            let dst = (t * num_q_heads + h) * head_dim;
            if let Some(ref g_buf) = gate {
                for j in 0..head_dim {
                    merged[dst + j] = attn_hld[src + j] * sigmoid(g_buf[dst + j]);
                }
            } else {
                merged[dst..dst + head_dim].copy_from_slice(&attn_hld[src..src + head_dim]);
            }
        }
    }

    fa.o_proj.forward(&merged, seq_len)
}

#[allow(clippy::too_many_arguments)]
fn forward_deltanet_layer(
    xn: &[f32],
    seq_len: usize,
    dn: &DeltaNetLayerWeights,
    dn_state: &mut DeltaNetLayerState,
    eps: f32,
    zero_centered: bool,
    record_deltanet_ring: bool,
) -> Result<Vec<f32>, ModelError> {
    let q_dim = dn.num_k_heads * dn.k_head_dim;
    let v_dim_total = dn.num_v_heads * dn.v_head_dim;

    let mut q = dn.q_proj.forward(xn, seq_len)?;
    let mut k = dn.k_proj.forward(xn, seq_len)?;
    let mut v = dn.v_proj.forward(xn, seq_len)?;

    // Optional causal depthwise conv1d + SiLU over concatenated [q, k, v]
    if let Some(ref conv_w) = dn.conv_weight {
        let c_dim = 2 * q_dim + v_dim_total;
        let mut qkv = vec![0.0f32; seq_len * c_dim];
        for t in 0..seq_len {
            let base = t * c_dim;
            qkv[base..base + q_dim].copy_from_slice(&q[t * q_dim..(t + 1) * q_dim]);
            qkv[base + q_dim..base + 2 * q_dim].copy_from_slice(&k[t * q_dim..(t + 1) * q_dim]);
            qkv[base + 2 * q_dim..base + c_dim]
                .copy_from_slice(&v[t * v_dim_total..(t + 1) * v_dim_total]);
        }
        let conv_out = dn_state.apply_causal_conv1d_silu(&qkv, seq_len, conv_w, record_deltanet_ring)?;
        for t in 0..seq_len {
            let base = t * c_dim;
            q[t * q_dim..(t + 1) * q_dim].copy_from_slice(&conv_out[base..base + q_dim]);
            k[t * q_dim..(t + 1) * q_dim]
                .copy_from_slice(&conv_out[base + q_dim..base + 2 * q_dim]);
            v[t * v_dim_total..(t + 1) * v_dim_total]
                .copy_from_slice(&conv_out[base + 2 * q_dim..base + c_dim]);
        }
    }

    // Log-decay g = -exp(a_log) * softplus(g_raw + dt_bias) <= 0, and beta = sigmoid(beta_raw)
    let g_raw = dn.g_proj.forward(xn, seq_len)?;
    let beta_raw = dn.beta_proj.forward(xn, seq_len)?;
    let mut g = vec![0.0f32; seq_len * dn.num_v_heads];
    let mut beta = vec![0.0f32; seq_len * dn.num_v_heads];
    for t in 0..seq_len {
        for h in 0..dn.num_v_heads {
            let idx = t * dn.num_v_heads + h;
            let a = dn.a_log[h].exp();
            g[idx] = -a * softplus(g_raw[idx] + dn.dt_bias[h]);
            beta[idx] = sigmoid(beta_raw[idx]);
        }
    }

    // Dispatch Batched-TRSM prefill for multi-token chunks when ring recording is not requested;
    // otherwise run fused [k, q] 1-GEMV recurrent step (single-step decode or speculative verify).
    let y = if seq_len > 1 && !record_deltanet_ring {
        let (out, new_state) = fast_deltanet_prefill(
            &q,
            &k,
            &v,
            &g,
            &beta,
            dn_state.dims,
            seq_len,
            64,
            Some(&dn_state.recurrent_state),
            true,
        )?;
        dn_state.recurrent_state = new_state;
        out
    } else {
        dn_state.step_recurrent(&q, &k, &v, &g, &beta, seq_len, true, record_deltanet_ring)?
    };

    // Per-head RMSNorm over `[seq_len * num_v_heads, v_head_dim]` + optional SiLU(z) gate
    let mut y_norm = rmsnorm_rows(
        &y,
        seq_len * dn.num_v_heads,
        dn.v_head_dim,
        &dn.norm_weight,
        eps,
        zero_centered,
    )?;
    if let Some(ref z_proj) = dn.z_proj {
        let z = z_proj.forward(xn, seq_len)?;
        for i in 0..y_norm.len() {
            y_norm[i] *= silu(z[i]);
        }
    }

    dn.o_proj.forward(&y_norm, seq_len)
}

// ---- Deterministic miniature model constructors (zero external deps, 100% reproducible) ----

pub(crate) struct DetRng(u64);

impl DetRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub(crate) fn uniform(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    pub(crate) fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.uniform(scale)).collect()
    }

    pub(crate) fn linear(&mut self, out_f: usize, in_f: usize, with_bias: bool) -> LinearWeight {
        let scale = 0.5 / (in_f as f32).sqrt();
        let weight = self.vec(out_f * in_f, scale);
        let bias = with_bias.then(|| self.vec(out_f, 0.05));
        LinearWeight {
            out_features: out_f,
            in_features: in_f,
            weight,
            bias,
        }
    }
}

impl TransformerWeights {
    /// Builds a deterministic miniature Qwen2.5 Dense GQA Transformer for CPU verification.
    #[allow(clippy::too_many_arguments)]
    pub fn synthetic_qwen25_dense(
        vocab_size: usize,
        num_layers: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seed: u64,
    ) -> Self {
        let mut rng = DetRng::new(seed);
        let layer_types = vec![LayerKind::FullAttention; num_layers];
        let kv_source_layers = (0..num_layers).collect();
        let profile = ModelProfile {
            name: "synthetic-qwen25-dense".into(),
            arch: ArchKind::Qwen25Dense,
            vocab_size,
            num_hidden_layers: num_layers,
            hidden_size,
            intermediate_size,
            num_attention_heads: num_q_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            rotary_dim: head_dim,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 4096,
            layer_types,
            kv_source_layers,
            has_qk_norm: false,
            has_gated_q: false,
            zero_centered_rmsnorm: false,
            has_attn_sink: false,
            sliding_window: 128,
            yarn_factor: None,
            yarn_original_max_pos: None,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            sparse_index_topk: None,
            sparse_block_size: 8,
            hc_mult: 1,
            loop_schedule: None,
            moe: None,
            use_value_norm: false,
            qk_l2_clip: None,
            log_scaling_alpha: None,
            log_scaling_n_floor: None,
            linear_num_key_heads: num_kv_heads,
            linear_num_value_heads: num_q_heads,
            linear_key_head_dim: head_dim,
            linear_value_head_dim: head_dim,
            linear_conv_kernel_dim: 4,
        };

        let embed_tokens = rng.vec(vocab_size * hidden_size, 0.35);
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let attn = LayerAttnWeights::Full(Box::new(FullAttnWeights {
                q_proj: rng.linear(num_q_heads * head_dim, hidden_size, true),
                k_proj: rng.linear(num_kv_heads * head_dim, hidden_size, true),
                v_proj: rng.linear(num_kv_heads * head_dim, hidden_size, true),
                o_proj: rng.linear(hidden_size, num_q_heads * head_dim, false),
                q_norm: None,
                k_norm: None,
                gated_q: false,
            }));
            let mlp = MlpWeights {
                gate_proj: rng.linear(intermediate_size, hidden_size, false),
                up_proj: rng.linear(intermediate_size, hidden_size, false),
                down_proj: rng.linear(hidden_size, intermediate_size, false),
            };
            layers.push(LayerBlockWeights {
                input_layernorm: vec![1.0f32; hidden_size],
                post_attention_layernorm: vec![1.0f32; hidden_size],
                attn,
                mlp,
            });
        }

        Self {
            profile,
            embed_tokens,
            layers,
            final_norm: vec![1.0f32; hidden_size],
            lm_head: rng.linear(vocab_size, hidden_size, false),
        }
    }

    /// Builds a deterministic miniature Qwen3.5 Hybrid (3:1 Gated DeltaNet + Gated FullAttn + QK-Norm
    /// + Partial RoPE + zero-centered RMSNorm) Transformer for CPU verification.
    #[allow(clippy::too_many_arguments)]
    pub fn synthetic_qwen35_hybrid(
        vocab_size: usize,
        num_layers: usize,
        hidden_size: usize,
        intermediate_size: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        seed: u64,
    ) -> Self {
        let mut rng = DetRng::new(seed);
        let layer_types: Vec<LayerKind> = (0..num_layers)
            .map(|i| {
                if (i + 1) % 4 == 0 || i + 1 == num_layers {
                    LayerKind::FullAttention
                } else {
                    LayerKind::LinearAttention
                }
            })
            .collect();
        let kv_source_layers: Vec<usize> = layer_types
            .iter()
            .enumerate()
            .filter_map(|(i, k)| k.is_kv_source().then_some(i))
            .collect();

        let conv_k = 4usize;
        let profile = ModelProfile {
            name: "synthetic-qwen35-hybrid".into(),
            arch: ArchKind::Qwen35Hybrid,
            vocab_size,
            num_hidden_layers: num_layers,
            hidden_size,
            intermediate_size,
            num_attention_heads: num_q_heads,
            num_key_value_heads: num_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            max_position_embeddings: 4096,
            layer_types: layer_types.clone(),
            kv_source_layers,
            has_qk_norm: true,
            has_gated_q: true,
            zero_centered_rmsnorm: true,
            has_attn_sink: false,
            sliding_window: 128,
            yarn_factor: None,
            yarn_original_max_pos: None,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            sparse_index_topk: None,
            sparse_block_size: 8,
            hc_mult: 1,
            loop_schedule: None,
            moe: None,
            use_value_norm: false,
            qk_l2_clip: None,
            log_scaling_alpha: None,
            log_scaling_n_floor: None,
            linear_num_key_heads: num_kv_heads,
            linear_num_value_heads: num_q_heads,
            linear_key_head_dim: head_dim,
            linear_value_head_dim: head_dim,
            linear_conv_kernel_dim: conv_k,
        };

        let embed_tokens = rng.vec(vocab_size * hidden_size, 0.35);
        let mut layers = Vec::with_capacity(num_layers);
        for kind in layer_types {
            let attn = match kind {
                LayerKind::FullAttention => LayerAttnWeights::Full(Box::new(FullAttnWeights {
                    q_proj: rng.linear(2 * num_q_heads * head_dim, hidden_size, false),
                    k_proj: rng.linear(num_kv_heads * head_dim, hidden_size, false),
                    v_proj: rng.linear(num_kv_heads * head_dim, hidden_size, false),
                    o_proj: rng.linear(hidden_size, num_q_heads * head_dim, false),
                    q_norm: Some(rng.vec(head_dim, 0.05)),
                    k_norm: Some(rng.vec(head_dim, 0.05)),
                    gated_q: true,
                })),
                _ => {
                    let q_dim = num_kv_heads * head_dim;
                    let v_dim_tot = num_q_heads * head_dim;
                    let c_dim = 2 * q_dim + v_dim_tot;
                    LayerAttnWeights::DeltaNet(Box::new(DeltaNetLayerWeights {
                        num_k_heads: num_kv_heads,
                        num_v_heads: num_q_heads,
                        k_head_dim: head_dim,
                        v_head_dim: head_dim,
                        conv_kernel_size: conv_k,
                        q_proj: rng.linear(q_dim, hidden_size, false),
                        k_proj: rng.linear(q_dim, hidden_size, false),
                        v_proj: rng.linear(v_dim_tot, hidden_size, false),
                        g_proj: rng.linear(num_q_heads, hidden_size, false),
                        beta_proj: rng.linear(num_q_heads, hidden_size, false),
                        z_proj: Some(rng.linear(v_dim_tot, hidden_size, false)),
                        conv_weight: Some(rng.vec(c_dim * conv_k, 0.25)),
                        a_log: rng.vec(num_q_heads, 0.2),
                        dt_bias: vec![-1.0f32; num_q_heads],
                        norm_weight: rng.vec(head_dim, 0.05),
                        o_proj: rng.linear(hidden_size, v_dim_tot, false),
                    }))
                }
            };
            let mlp = MlpWeights {
                gate_proj: rng.linear(intermediate_size, hidden_size, false),
                up_proj: rng.linear(intermediate_size, hidden_size, false),
                down_proj: rng.linear(hidden_size, intermediate_size, false),
            };
            layers.push(LayerBlockWeights {
                input_layernorm: rng.vec(hidden_size, 0.05),
                post_attention_layernorm: rng.vec(hidden_size, 0.05),
                attn,
                mlp,
            });
        }

        Self {
            profile,
            embed_tokens,
            layers,
            final_norm: rng.vec(hidden_size, 0.05),
            lm_head: rng.linear(vocab_size, hidden_size, false),
        }
    }
}

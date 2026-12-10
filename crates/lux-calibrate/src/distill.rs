//! Pure-Rust Analytical Manual Backward & Stage-2 Distillation for [`PhotonLayerAdapter`]
//! (`src/photon_r/retrofit/trainer.py`).
//!
//! Guarantees:
//! - Base model weights (`FrozenBaseHead`, precomputed keys/values/queries, teacher logits) stay
//!   100% frozen (immutable borrows only).
//! - Top-K normalized Logit-KL + Cross-Entropy loss with exact reverse-mode analytical gradients.
//! - Separate `0.2x` output-head LR scaling (`salience_out`, `val_out`, `val_res_scale`,
//!   `delta_tier_123`, `tau_bg`) vs `1.0x` body LR (`salience_in`, `val_in`, `log_tau`,
//!   `val_res_sal_weight`, `key_contrast_sal_weight`).
//! - Strict Zero-Breaker projection (`tau_bg <= 0.0`, non-positive tier biases `<= 0.0`,
//!   finite `log_tau in [-2.0, 2.0]` -> `tau > 0`) enforced on every optimizer step.
//! - Explicit deterministic checkpoint save/load (`resume_from` vs `force_fresh=true`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use lux_giant::exstrata_gate::{evaluate_exstrata_gate, ExStrataGateConfig, ExStrataGateReport};
use lux_giant::sleep_guard::{
    apply_layer_adapter_weights, extract_layer_adapter_weights, AdapterWeights,
};
use lux_kv::adapter::{validate_non_positive_gate, validate_positive_tau, PhotonLayerAdapter};
use lux_math::dual_slot::{compute_dual_slot_weights, first_argmax_f64};
use lux_math::rope::apply_rope_partial;

use crate::wsd::{EmaWeights, PlateauDetector, WsdConfig};
use crate::CalibrateError;

const CKPT_MAGIC: &[u8; 8] = b"LUXCKP01";

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

#[inline]
fn silu_grad_f64(x: f64) -> f64 {
    let s = sigmoid_f64(x);
    s * (1.0 + x * (1.0 - s))
}

#[inline]
fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn logsumexp_f64(xs: &[f64]) -> f64 {
    let max_v = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = xs.iter().map(|&x| (x - max_v).exp()).sum();
    max_v + sum.ln()
}

fn softmax_f64(xs: &[f64]) -> Vec<f64> {
    let lse = logsumexp_f64(xs);
    xs.iter().map(|&x| (x - lse).exp()).collect()
}

/// Frozen base model readout (`o_proj + lm_head`) mapping `[num_q_heads * head_dim] -> [vocab_size]`.
/// Passed strictly by shared reference during distillation so base weights are 100% immutable.
#[derive(Clone, Debug, PartialEq)]
pub struct FrozenBaseHead {
    pub vocab_size: usize,
    pub in_dim: usize,
    /// Row-major `[vocab_size, in_dim]`.
    pub weight: Vec<f64>,
    /// `[vocab_size]`.
    pub bias: Vec<f64>,
}

impl FrozenBaseHead {
    pub fn new(
        vocab_size: usize,
        in_dim: usize,
        weight: Vec<f64>,
        bias: Vec<f64>,
    ) -> Result<Self, CalibrateError> {
        if vocab_size == 0 || in_dim == 0 {
            return Err(CalibrateError::InvalidParameter(
                "FrozenBaseHead vocab_size and in_dim must be > 0",
            ));
        }
        if weight.len() != vocab_size * in_dim || bias.len() != vocab_size {
            return Err(CalibrateError::ShapeMismatch(
                "FrozenBaseHead weight/bias shape mismatch",
            ));
        }
        Ok(Self {
            vocab_size,
            in_dim,
            weight,
            bias,
        })
    }

    /// Deterministic linear projection `logits = W @ x + b`.
    pub fn forward(&self, x: &[f64]) -> Result<Vec<f64>, CalibrateError> {
        if x.len() != self.in_dim {
            return Err(CalibrateError::ShapeMismatch(
                "FrozenBaseHead input length != in_dim",
            ));
        }
        let mut out = Vec::with_capacity(self.vocab_size);
        for v in 0..self.vocab_size {
            let row = &self.weight[v * self.in_dim..(v + 1) * self.in_dim];
            let mut acc = self.bias[v];
            for j in 0..self.in_dim {
                acc += row[j] * x[j];
            }
            out.push(acc);
        }
        Ok(out)
    }
}

/// Single frozen distillation example pairing a compressed block + exact Tier-0 KV tokens with
/// precomputed Full-KV teacher logits and ground-truth next token.
#[derive(Clone, Debug)]
pub struct DistillSample {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub num_exact: usize,
    /// Pre-RoPE block keys `[num_kv_heads, block_size, head_dim]`.
    pub keys_pre: Vec<f64>,
    /// Post-RoPE block keys `[num_kv_heads, block_size, head_dim]`.
    pub keys_rot: Vec<f64>,
    /// Block values `[num_kv_heads, block_size, head_dim]`.
    pub values: Vec<f64>,
    /// Exact Tier-0 post-RoPE keys `[num_kv_heads, num_exact, head_dim]`.
    pub exact_keys_rot: Vec<f64>,
    /// Exact Tier-0 values `[num_kv_heads, num_exact, head_dim]`.
    pub exact_values: Vec<f64>,
    /// Post-RoPE query `[num_q_heads, head_dim]`.
    pub query_rot: Vec<f64>,
    /// Full-KV teacher logits `[vocab_size]`.
    pub teacher_logits: Vec<f64>,
    /// Ground-truth target token in `0..vocab_size`.
    pub target_token: usize,
}

impl DistillSample {
    /// Builds a distillation sample from pre-RoPE keys, values, positions, and a frozen base head,
    /// automatically computing exact Full-KV teacher logits over the uncompressed block + exact tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_exact_teacher(
        adapter: &PhotonLayerAdapter,
        base_head: &FrozenBaseHead,
        keys_pre: Vec<f64>,
        values: Vec<f64>,
        block_positions: &[u64],
        exact_keys_pre: &[f64],
        exact_values: Vec<f64>,
        exact_positions: &[u64],
        query_pre: &[f64],
        query_pos: u64,
        target_token: Option<usize>,
    ) -> Result<Self, CalibrateError> {
        let h_q = adapter.num_q_heads;
        let h_kv = adapter.num_kv_heads;
        let d = adapter.spec.head_dim;
        let c_b = block_positions.len();
        let n_ex = exact_positions.len();

        if c_b < 2 {
            return Err(CalibrateError::InvalidParameter(
                "DistillSample requires block_size >= 2 for Dual-Slot compression",
            ));
        }
        if keys_pre.len() != h_kv * c_b * d || values.len() != h_kv * c_b * d {
            return Err(CalibrateError::ShapeMismatch(
                "block keys_pre/values length != H_kv * block_size * head_dim",
            ));
        }
        if exact_keys_pre.len() != h_kv * n_ex * d || exact_values.len() != h_kv * n_ex * d {
            return Err(CalibrateError::ShapeMismatch(
                "exact keys/values length != H_kv * num_exact * head_dim",
            ));
        }
        if query_pre.len() != h_q * d {
            return Err(CalibrateError::ShapeMismatch(
                "query_pre length != H_q * head_dim",
            ));
        }
        if base_head.in_dim != h_q * d {
            return Err(CalibrateError::ShapeMismatch(
                "base_head.in_dim != H_q * head_dim",
            ));
        }

        // Rotate block keys, exact keys, and query using the adapter's exact RoPE spec & omega.
        let mut keys_rot = Vec::with_capacity(keys_pre.len());
        for h in 0..h_kv {
            for (t, &pos) in block_positions.iter().enumerate() {
                let off = (h * c_b + t) * d;
                let rot = apply_rope_partial(
                    &keys_pre[off..off + d],
                    pos as f64,
                    &adapter.spec,
                    Some(&adapter.omega),
                )?;
                keys_rot.extend_from_slice(&rot);
            }
        }

        let mut exact_keys_rot = Vec::with_capacity(exact_keys_pre.len());
        for h in 0..h_kv {
            for (t, &pos) in exact_positions.iter().enumerate() {
                let off = (h * n_ex + t) * d;
                let rot = apply_rope_partial(
                    &exact_keys_pre[off..off + d],
                    pos as f64,
                    &adapter.spec,
                    Some(&adapter.omega),
                )?;
                exact_keys_rot.extend_from_slice(&rot);
            }
        }

        let mut query_rot = Vec::with_capacity(query_pre.len());
        for hq in 0..h_q {
            let off = hq * d;
            let rot = apply_rope_partial(
                &query_pre[off..off + d],
                query_pos as f64,
                &adapter.spec,
                Some(&adapter.omega),
            )?;
            query_rot.extend_from_slice(&rot);
        }

        // Exact Full-KV teacher attention over all `c_b + n_ex` uncompressed tokens.
        let group = h_q / h_kv;
        let inv_sqrt_d = 1.0 / (d as f64).sqrt();
        let mut o_teacher = vec![0.0f64; h_q * d];
        for hq in 0..h_q {
            let h = hq / group;
            let q = &query_rot[hq * d..(hq + 1) * d];
            let mut logits = Vec::with_capacity(c_b + n_ex);
            for t in 0..c_b {
                let k = &keys_rot[(h * c_b + t) * d..(h * c_b + t + 1) * d];
                let dot: f64 = q.iter().zip(k.iter()).map(|(&a, &b)| a * b).sum();
                logits.push(dot * inv_sqrt_d);
            }
            for t in 0..n_ex {
                let k = &exact_keys_rot[(h * n_ex + t) * d..(h * n_ex + t + 1) * d];
                let dot: f64 = q.iter().zip(k.iter()).map(|(&a, &b)| a * b).sum();
                logits.push(dot * inv_sqrt_d);
            }
            let probs = softmax_f64(&logits);
            let dst = &mut o_teacher[hq * d..(hq + 1) * d];
            for (t, &p) in probs[..c_b].iter().enumerate() {
                let v = &values[(h * c_b + t) * d..(h * c_b + t + 1) * d];
                for j in 0..d {
                    dst[j] += p * v[j];
                }
            }
            for (t, &p) in probs[c_b..].iter().enumerate() {
                let v = &exact_values[(h * n_ex + t) * d..(h * n_ex + t + 1) * d];
                for j in 0..d {
                    dst[j] += p * v[j];
                }
            }
        }

        let teacher_logits = base_head.forward(&o_teacher)?;
        let tgt = match target_token {
            Some(tok) if tok < base_head.vocab_size => tok,
            Some(_) => {
                return Err(CalibrateError::InvalidParameter(
                    "target_token out of vocab_size bounds",
                ));
            }
            None => first_argmax_f64(&teacher_logits).unwrap_or(0),
        };

        Ok(Self {
            num_q_heads: h_q,
            num_kv_heads: h_kv,
            head_dim: d,
            block_size: c_b,
            num_exact: n_ex,
            keys_pre,
            keys_rot,
            values,
            exact_keys_rot,
            exact_values,
            query_rot,
            teacher_logits,
            target_token: tgt,
        })
    }
}

/// Top-K normalized Logit-KL + Cross-Entropy scalar losses and exact gradient `dL/d(student_logits)`.
#[derive(Clone, Debug)]
pub struct LogitLossOutput {
    pub total_loss: f64,
    pub kl_loss: f64,
    pub ce_loss: f64,
    pub d_student_logits: Vec<f64>,
}

/// Computes `kl_weight * TopK_KL(teacher || student; T) + ce_weight * CE(student, target)` and
/// its exact analytical gradient w.r.t. `student_logits` (`trainer.py:846-864`).
pub fn topk_kl_and_ce_loss_with_grad(
    student_logits: &[f64],
    teacher_logits: &[f64],
    target_token: usize,
    temperature: f64,
    top_k: Option<usize>,
    kl_weight: f64,
    ce_weight: f64,
) -> Result<LogitLossOutput, CalibrateError> {
    let vocab = student_logits.len();
    if vocab == 0 || teacher_logits.len() != vocab {
        return Err(CalibrateError::ShapeMismatch(
            "student_logits and teacher_logits must be non-empty with equal length",
        ));
    }
    if target_token >= vocab {
        return Err(CalibrateError::InvalidParameter(
            "target_token >= vocab_size",
        ));
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(CalibrateError::InvalidParameter(
            "temperature must be finite and > 0.0",
        ));
    }
    if !kl_weight.is_finite() || kl_weight < 0.0 || !ce_weight.is_finite() || ce_weight < 0.0 {
        return Err(CalibrateError::InvalidParameter(
            "kl_weight and ce_weight must be finite and >= 0.0",
        ));
    }

    let mut d_logits = vec![0.0f64; vocab];

    // 1. Cross-Entropy on full vocabulary
    let lse_full = logsumexp_f64(student_logits);
    let ce_loss = (lse_full - student_logits[target_token]).max(0.0);
    if ce_weight > 0.0 {
        for (i, &s) in student_logits.iter().enumerate() {
            let p_s = (s - lse_full).exp();
            let y = if i == target_token { 1.0 } else { 0.0 };
            d_logits[i] += ce_weight * (p_s - y);
        }
    }

    // 2. Top-K normalized Logit-KL (or full-vocab KL when top_k is None or >= vocab)
    let t_eff = temperature.max(1e-4);
    let inv_t = 1.0 / t_eff;
    let support: Vec<usize> = match top_k {
        Some(k) if k > 0 && k < vocab => {
            let mut order: Vec<usize> = (0..vocab).collect();
            order.sort_by(|&a, &b| {
                teacher_logits[b]
                    .total_cmp(&teacher_logits[a])
                    .then_with(|| a.cmp(&b))
            });
            order.truncate(k);
            order
        }
        Some(0) => {
            return Err(CalibrateError::InvalidParameter(
                "top_k_kl must be > 0 when specified",
            ));
        }
        _ => (0..vocab).collect(),
    };

    let t_scaled: Vec<f64> = support
        .iter()
        .map(|&idx| teacher_logits[idx] * inv_t)
        .collect();
    let s_scaled: Vec<f64> = support
        .iter()
        .map(|&idx| student_logits[idx] * inv_t)
        .collect();

    let lse_t = logsumexp_f64(&t_scaled);
    let lse_s = logsumexp_f64(&s_scaled);
    let t_sq = t_eff * t_eff;

    let mut kl_raw = 0.0f64;
    for (m, &idx) in support.iter().enumerate() {
        let log_pt = t_scaled[m] - lse_t;
        let log_ps = s_scaled[m] - lse_s;
        let pt = log_pt.exp();
        let ps = log_ps.exp();
        kl_raw += pt * (log_pt - log_ps);
        if kl_weight > 0.0 {
            // d/ds_idx [ T^2 * KL(p_t || p_s) ] = T^2 * (1/T) * (p_s - p_t) = T * (p_s - p_t)
            d_logits[idx] += kl_weight * t_eff * (ps - pt);
        }
    }
    let kl_loss = (kl_raw * t_sq).max(0.0);
    let total_loss = kl_weight * kl_loss + ce_weight * ce_loss;

    Ok(LogitLossOutput {
        total_loss,
        kl_loss,
        ce_loss,
        d_student_logits: d_logits,
    })
}

/// Complete analytical gradient bundle matching every trainable parameter of [`PhotonLayerAdapter`].
#[derive(Clone, Debug)]
pub struct AdapterGrads {
    pub salience_in_w: Vec<f64>,
    pub salience_in_b: Vec<f64>,
    pub salience_out_w: Vec<f64>,
    pub salience_out_b: Vec<f64>,
    pub log_tau: Vec<f64>,
    pub val_res_sal_weight: Vec<f64>,
    pub key_contrast_sal_weight: Vec<f64>,
    pub val_in_w: Vec<f64>,
    pub val_in_b: Vec<f64>,
    pub val_out_w: Vec<f64>,
    pub val_out_b: Vec<f64>,
    pub val_res_scale: Vec<f64>,
    pub delta_tier_123: Vec<f64>,
    pub tau_bg: f64,
}

impl AdapterGrads {
    pub fn zeros_like(adapter: &PhotonLayerAdapter) -> Self {
        Self {
            salience_in_w: vec![0.0; adapter.salience_in.weight.len()],
            salience_in_b: vec![0.0; adapter.salience_in.bias.len()],
            salience_out_w: vec![0.0; adapter.salience_out.weight.len()],
            salience_out_b: vec![0.0; adapter.salience_out.bias.len()],
            log_tau: vec![0.0; adapter.log_tau.len()],
            val_res_sal_weight: vec![0.0; adapter.val_res_sal_weight.len()],
            key_contrast_sal_weight: vec![0.0; adapter.key_contrast_sal_weight.len()],
            val_in_w: vec![0.0; adapter.val_in.weight.len()],
            val_in_b: vec![0.0; adapter.val_in.bias.len()],
            val_out_w: vec![0.0; adapter.val_out.weight.len()],
            val_out_b: vec![0.0; adapter.val_out.bias.len()],
            val_res_scale: vec![0.0; adapter.val_res_scale.len()],
            delta_tier_123: vec![0.0; adapter.delta_tier_123.len()],
            tau_bg: 0.0,
        }
    }

    pub fn scale(&mut self, factor: f64) {
        let s = |v: &mut [f64]| {
            for x in v.iter_mut() {
                *x *= factor;
            }
        };
        s(&mut self.salience_in_w);
        s(&mut self.salience_in_b);
        s(&mut self.salience_out_w);
        s(&mut self.salience_out_b);
        s(&mut self.log_tau);
        s(&mut self.val_res_sal_weight);
        s(&mut self.key_contrast_sal_weight);
        s(&mut self.val_in_w);
        s(&mut self.val_in_b);
        s(&mut self.val_out_w);
        s(&mut self.val_out_b);
        s(&mut self.val_res_scale);
        s(&mut self.delta_tier_123);
        self.tau_bg *= factor;
    }

    pub fn l2_norm(&self) -> f64 {
        let sq = |v: &[f64]| -> f64 { v.iter().map(|&x| x * x).sum() };
        let sum = sq(&self.salience_in_w)
            + sq(&self.salience_in_b)
            + sq(&self.salience_out_w)
            + sq(&self.salience_out_b)
            + sq(&self.log_tau)
            + sq(&self.val_res_sal_weight)
            + sq(&self.key_contrast_sal_weight)
            + sq(&self.val_in_w)
            + sq(&self.val_in_b)
            + sq(&self.val_out_w)
            + sq(&self.val_out_b)
            + sq(&self.val_res_scale)
            + sq(&self.delta_tier_123)
            + self.tau_bg * self.tau_bg;
        sum.sqrt()
    }

    pub fn clip_norm(&mut self, max_norm: f64) -> f64 {
        let norm = self.l2_norm();
        if max_norm > 0.0 && norm > max_norm {
            self.scale(max_norm / norm);
        }
        norm
    }
}

/// Forward output for a single [`DistillSample`].
#[derive(Clone, Debug)]
pub struct SampleForwardOutput {
    pub student_logits: Vec<f64>,
    pub total_loss: f64,
    pub kl_loss: f64,
    pub ce_loss: f64,
}

/// Evaluates the forward pass for `sample` and optionally accumulates exact analytical reverse-mode
/// gradients into `grads` (with `base_head` strictly frozen).
#[allow(clippy::too_many_arguments)]
pub fn forward_backward_sample(
    adapter: &PhotonLayerAdapter,
    base_head: &FrozenBaseHead,
    sample: &DistillSample,
    temperature: f64,
    top_k_kl: Option<usize>,
    kl_weight: f64,
    ce_weight: f64,
    grads: Option<&mut AdapterGrads>,
) -> Result<SampleForwardOutput, CalibrateError> {
    adapter.validate_invariants()?;
    let h_q = adapter.num_q_heads;
    let h_kv = adapter.num_kv_heads;
    let d = adapter.spec.head_dim;
    let b_dim = adapter.salience_in.out_features;
    let v_b_dim = adapter.val_in.out_features;
    let c_b = sample.block_size;
    let n_ex = sample.num_exact;

    if sample.num_q_heads != h_q || sample.num_kv_heads != h_kv || sample.head_dim != d {
        return Err(CalibrateError::ShapeMismatch(
            "DistillSample dimensions do not match PhotonLayerAdapter",
        ));
    }
    if base_head.in_dim != h_q * d || base_head.vocab_size != sample.teacher_logits.len() {
        return Err(CalibrateError::ShapeMismatch(
            "FrozenBaseHead dimensions do not match adapter/sample",
        ));
    }

    let group = h_q / h_kv;
    let inv_sqrt_d = 1.0 / (d as f64).sqrt();

    // Per-head forward caches needed for exact manual backprop
    struct HeadCache {
        k_c: Vec<f64>,      // [c_b, d]
        v_c: Vec<f64>,      // [c_b, d]
        u_sal: Vec<f64>,    // [c_b, b_dim]
        a_sal: Vec<f64>,    // [c_b, b_dim]
        kc_norm: Vec<f64>,  // [c_b]
        vr_norm: Vec<f64>,  // [c_b]
        tau_h: f64,
        sal_logits: Vec<f64>, // [c_b]
        pi: Vec<f64>,         // [c_b]
        idx_max: usize,
        pi_max: f64,
        m2_raw: f64,
        p1: Vec<f64>,
        m1: f64,
        m2: f64,
        e1: Vec<f64>,       // [d]
        e2: Vec<f64>,       // [d]
        v1_c: Vec<f64>,     // [d]
        v2_c: Vec<f64>,     // [d]
        u_v1: Vec<f64>,     // [v_b_dim]
        a_v1: Vec<f64>,     // [v_b_dim]
        d_v1: Vec<f64>,     // [d]
        u_v2: Vec<f64>,     // [v_b_dim]
        a_v2: Vec<f64>,     // [v_b_dim]
        d_v2: Vec<f64>,     // [d]
        v1: Vec<f64>,       // [d]
        v2: Vec<f64>,       // [d]
    }

    let mut head_caches = Vec::with_capacity(h_kv);

    for h in 0..h_kv {
        let base_h = h * c_b * d;
        let mu_k_h = &adapter.mu_k[h * d..(h + 1) * d];
        let mu_v_h = &adapter.mu_v[h * d..(h + 1) * d];

        let mut k_c = vec![0.0f64; c_b * d];
        let mut v_c = vec![0.0f64; c_b * d];
        let mut k_mean = vec![0.0f64; d];
        let mut v_mean = vec![0.0f64; d];

        for t in 0..c_b {
            for j in 0..d {
                let kc = sample.keys_pre[base_h + t * d + j] - mu_k_h[j];
                let vc = sample.values[base_h + t * d + j] - mu_v_h[j];
                k_c[t * d + j] = kc;
                v_c[t * d + j] = vc;
                k_mean[j] += kc;
                v_mean[j] += vc;
            }
        }
        for j in 0..d {
            k_mean[j] /= c_b as f64;
            v_mean[j] /= c_b as f64;
        }

        // Key-contrast & value-residual normalized salience features
        let mut kc_raw = vec![0.0f64; c_b];
        let mut vr_raw = vec![0.0f64; c_b];
        let mut kc_sum = 0.0f64;
        let mut vr_sum = 0.0f64;
        for t in 0..c_b {
            let mut ksq = 0.0f64;
            let mut vsq = 0.0f64;
            for j in 0..d {
                let dk = k_c[t * d + j] - k_mean[j];
                let dv = v_c[t * d + j] - v_mean[j];
                ksq += dk * dk;
                vsq += dv * dv;
            }
            kc_raw[t] = ksq.sqrt();
            vr_raw[t] = vsq.sqrt();
            kc_sum += kc_raw[t];
            vr_sum += vr_raw[t];
        }
        let kc_denom = (kc_sum / (c_b as f64)).max(1e-6);
        let vr_denom = (vr_sum / (c_b as f64)).max(1e-6);
        let kc_norm: Vec<f64> = kc_raw.iter().map(|&x| x / kc_denom).collect();
        let vr_norm: Vec<f64> = vr_raw.iter().map(|&x| x / vr_denom).collect();

        let tau_h = f64::from(adapter.log_tau[h].clamp(-2.0, 2.0)).exp();
        validate_positive_tau(tau_h)?;
        let kw = f64::from(adapter.key_contrast_sal_weight[h]);
        let vw = f64::from(adapter.val_res_sal_weight[h]);

        let mut u_sal = vec![0.0f64; c_b * b_dim];
        let mut a_sal = vec![0.0f64; c_b * b_dim];
        let mut sal_logits = vec![0.0f64; c_b];

        for t in 0..c_b {
            let kt = &k_c[t * d..(t + 1) * d];
            let norm_sal = kt.iter().map(|&x| x * x).sum::<f64>().sqrt();
            let u_vec = adapter.salience_in.forward(kt)?;
            let mut a_vec = Vec::with_capacity(b_dim);
            for j in 0..b_dim {
                u_sal[t * b_dim + j] = u_vec[j];
                let av = silu_f64(u_vec[j]);
                a_sal[t * b_dim + j] = av;
                a_vec.push(av);
            }
            let learned = adapter.salience_out.forward(&a_vec)?[0];
            let raw = norm_sal + learned + kw * kc_norm[t] + vw * vr_norm[t];
            sal_logits[t] = raw / tau_h;
        }

        let dsw = compute_dual_slot_weights(&sal_logits, 1.0)?;
        let pi = dsw.p2.clone();
        let idx_max = first_argmax_f64(&pi).unwrap_or(0);
        let pi_max = pi[idx_max];
        let c_minus_1 = (c_b - 1) as f64;
        let m2_raw = (1.0 / pi_max.max(1e-15)).min(c_minus_1).clamp(1.0, c_minus_1);

        // Convex post-RoPE effective keys E_1, E_2 and centered values v1_c, v2_c
        let mut e1 = vec![0.0f64; d];
        let mut e2 = vec![0.0f64; d];
        let mut v1_c = vec![0.0f64; d];
        let mut v2_c = vec![0.0f64; d];
        for t in 0..c_b {
            let p1_t = dsw.p1[t];
            let p2_t = dsw.p2[t];
            let k_rot_t = &sample.keys_rot[base_h + t * d..base_h + (t + 1) * d];
            let vc_t = &v_c[t * d..(t + 1) * d];
            for j in 0..d {
                e1[j] += p1_t * k_rot_t[j];
                e2[j] += p2_t * k_rot_t[j];
                v1_c[j] += p1_t * vc_t[j];
                v2_c[j] += p2_t * vc_t[j];
            }
        }

        // Value refinement MLP for both slots
        let res_scale = f64::from(adapter.val_res_scale[h]);
        let u_v1 = adapter.val_in.forward(&v1_c)?;
        let a_v1: Vec<f64> = u_v1.iter().map(|&x| silu_f64(x)).collect();
        let d_v1 = adapter.val_out.forward(&a_v1)?;

        let u_v2 = adapter.val_in.forward(&v2_c)?;
        let a_v2: Vec<f64> = u_v2.iter().map(|&x| silu_f64(x)).collect();
        let d_v2 = adapter.val_out.forward(&a_v2)?;

        let mut v1 = vec![0.0f64; d];
        let mut v2 = vec![0.0f64; d];
        for j in 0..d {
            v1[j] = v1_c[j] + res_scale * d_v1[j] + mu_v_h[j];
            v2[j] = v2_c[j] + res_scale * d_v2[j] + mu_v_h[j];
        }

        head_caches.push(HeadCache {
            k_c,
            v_c,
            u_sal,
            a_sal,
            kc_norm,
            vr_norm,
            tau_h,
            sal_logits,
            pi,
            idx_max,
            pi_max,
            m2_raw,
            p1: dsw.p1,
            m1: dsw.m1,
            m2: dsw.m2,
            e1,
            e2,
            v1_c,
            v2_c,
            u_v1,
            a_v1,
            d_v1,
            u_v2,
            a_v2,
            d_v2,
            v1,
            v2,
        });
    }

    // Attention over `[slot_1, slot_2, exact_0..exact_{n_ex-1}]` per query head
    let mut o_concat = vec![0.0f64; h_q * d];
    let mut attn_probs_by_hq = Vec::with_capacity(h_q);

    for hq in 0..h_q {
        let h = hq / group;
        let hc = &head_caches[h];
        let q = &sample.query_rot[hq * d..(hq + 1) * d];

        let raw_t2 = f64::from(adapter.delta_tier_123[hq * 3 + 1]);
        let delta_t2 = if adapter.constrain_non_positive_tier_bias {
            -softplus_f64(raw_t2)
        } else {
            raw_t2
        };

        let mut logits = Vec::with_capacity(2 + n_ex);
        let dot1: f64 = q.iter().zip(hc.e1.iter()).map(|(&a, &b)| a * b).sum();
        let dot2: f64 = q.iter().zip(hc.e2.iter()).map(|(&a, &b)| a * b).sum();
        logits.push(dot1 * inv_sqrt_d + hc.m1.max(1e-12).ln() + delta_t2 + adapter.tau_bg);
        logits.push(dot2 * inv_sqrt_d + hc.m2.max(1e-12).ln() + delta_t2 + adapter.tau_bg);

        for t in 0..n_ex {
            let k_ex = &sample.exact_keys_rot[(h * n_ex + t) * d..(h * n_ex + t + 1) * d];
            let dot: f64 = q.iter().zip(k_ex.iter()).map(|(&a, &b)| a * b).sum();
            logits.push(dot * inv_sqrt_d);
        }

        let probs = softmax_f64(&logits);
        let dst = &mut o_concat[hq * d..(hq + 1) * d];
        for (j, slot) in dst.iter_mut().enumerate().take(d) {
            let mut acc = probs[0] * hc.v1[j] + probs[1] * hc.v2[j];
            for t in 0..n_ex {
                acc += probs[2 + t] * sample.exact_values[(h * n_ex + t) * d + j];
            }
            *slot = acc;
        }
        attn_probs_by_hq.push(probs);
    }

    let student_logits = base_head.forward(&o_concat)?;
    let loss_out = topk_kl_and_ce_loss_with_grad(
        &student_logits,
        &sample.teacher_logits,
        sample.target_token,
        temperature,
        top_k_kl,
        kl_weight,
        ce_weight,
    )?;

    // Reverse-mode analytical backward pass (when grads is Some)
    if let Some(g) = grads {
        // 1. Backprop through frozen readout head: d_o = W_head^T @ d_student_logits
        let mut d_o = vec![0.0f64; h_q * d];
        for v in 0..base_head.vocab_size {
            let ds = loss_out.d_student_logits[v];
            if ds == 0.0 {
                continue;
            }
            let row = &base_head.weight[v * base_head.in_dim..(v + 1) * base_head.in_dim];
            for j in 0..base_head.in_dim {
                d_o[j] += ds * row[j];
            }
        }

        // 2. Backprop through GQA attention into per-KV-head (d_e1, d_e2, d_v1, d_v2, d_m1, d_m2),
        //    plus per-Q-head `delta_tier_123[hq * 3 + 1]` and `tau_bg`.
        let mut d_e1 = vec![vec![0.0f64; d]; h_kv];
        let mut d_e2 = vec![vec![0.0f64; d]; h_kv];
        let mut d_v1 = vec![vec![0.0f64; d]; h_kv];
        let mut d_v2 = vec![vec![0.0f64; d]; h_kv];
        let mut d_m1 = vec![0.0f64; h_kv];
        let mut d_m2 = vec![0.0f64; h_kv];

        for hq in 0..h_q {
            let h = hq / group;
            let hc = &head_caches[h];
            let q = &sample.query_rot[hq * d..(hq + 1) * d];
            let do_hq = &d_o[hq * d..(hq + 1) * d];
            let probs = &attn_probs_by_hq[hq];

            for j in 0..d {
                d_v1[h][j] += probs[0] * do_hq[j];
                d_v2[h][j] += probs[1] * do_hq[j];
            }

            let mut d_probs: Vec<f64> = Vec::with_capacity(2 + n_ex);
            d_probs.push(do_hq.iter().zip(hc.v1.iter()).map(|(&a, &b)| a * b).sum());
            d_probs.push(do_hq.iter().zip(hc.v2.iter()).map(|(&a, &b)| a * b).sum());
            for t in 0..n_ex {
                let v_ex = &sample.exact_values[(h * n_ex + t) * d..(h * n_ex + t + 1) * d];
                d_probs.push(do_hq.iter().zip(v_ex.iter()).map(|(&a, &b)| a * b).sum());
            }
            let dot_p: f64 = probs
                .iter()
                .zip(d_probs.iter())
                .map(|(&p, &dp)| p * dp)
                .sum();
            let d_logit0 = probs[0] * (d_probs[0] - dot_p);
            let d_logit1 = probs[1] * (d_probs[1] - dot_p);

            for j in 0..d {
                d_e1[h][j] += d_logit0 * inv_sqrt_d * q[j];
                d_e2[h][j] += d_logit1 * inv_sqrt_d * q[j];
            }
            d_m1[h] += d_logit0 / hc.m1.max(1e-12);
            d_m2[h] += d_logit1 / hc.m2.max(1e-12);

            let d_bias_t2 = d_logit0 + d_logit1;
            let raw_t2 = f64::from(adapter.delta_tier_123[hq * 3 + 1]);
            let d_raw_t2 = if adapter.constrain_non_positive_tier_bias {
                d_bias_t2 * (-sigmoid_f64(raw_t2))
            } else {
                d_bias_t2
            };
            g.delta_tier_123[hq * 3 + 1] += d_raw_t2;
            g.tau_bg += d_bias_t2;
        }

        // 3. Per-KV-head backward through Value MLP -> Dual-Slot -> Salience MLP & gates
        for h in 0..h_kv {
            let hc = &head_caches[h];
            let base_h = h * c_b * d;
            let res_scale = f64::from(adapter.val_res_scale[h]);

            let mut d_p1 = vec![0.0f64; c_b];
            let mut d_p2 = vec![0.0f64; c_b];

            // Backprop Value MLP for slot 1 and slot 2
            let mut backprop_val_slot =
                |d_v_slot: &[f64],
                 v_c_slot: &[f64],
                 u_v: &[f64],
                 a_v: &[f64],
                 d_v_delta: &[f64],
                 d_p_slot: &mut [f64]| {
                    let dot_delta: f64 = d_v_slot
                        .iter()
                        .zip(d_v_delta.iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                    g.val_res_scale[h] += dot_delta;

                    let mut d_a = vec![0.0f64; v_b_dim];
                    for (o, &dv_o) in d_v_slot.iter().enumerate().take(d) {
                        let d_del_o = res_scale * dv_o;
                        g.val_out_b[o] += d_del_o;
                        let w_row = &adapter.val_out.weight[o * v_b_dim..(o + 1) * v_b_dim];
                        let gw_row = &mut g.val_out_w[o * v_b_dim..(o + 1) * v_b_dim];
                        for k in 0..v_b_dim {
                            gw_row[k] += d_del_o * a_v[k];
                            d_a[k] += d_del_o * f64::from(w_row[k]);
                        }
                    }

                    let mut d_vc_slot = d_v_slot.to_vec();
                    for k in 0..v_b_dim {
                        let d_u_k = d_a[k] * silu_grad_f64(u_v[k]);
                        g.val_in_b[k] += d_u_k;
                        let w_row = &adapter.val_in.weight[k * d..(k + 1) * d];
                        let gw_row = &mut g.val_in_w[k * d..(k + 1) * d];
                        for j in 0..d {
                            gw_row[j] += d_u_k * v_c_slot[j];
                            d_vc_slot[j] += d_u_k * f64::from(w_row[j]);
                        }
                    }

                    for (t, dp_t) in d_p_slot.iter_mut().enumerate().take(c_b) {
                        let vc_t = &hc.v_c[t * d..(t + 1) * d];
                        let dot_v: f64 = d_vc_slot
                            .iter()
                            .zip(vc_t.iter())
                            .map(|(&a, &b)| a * b)
                            .sum();
                        *dp_t += dot_v;
                    }
                };

            backprop_val_slot(&d_v1[h], &hc.v1_c, &hc.u_v1, &hc.a_v1, &hc.d_v1, &mut d_p1);
            backprop_val_slot(&d_v2[h], &hc.v2_c, &hc.u_v2, &hc.a_v2, &hc.d_v2, &mut d_p2);

            // Key convex combination contribution: E_s = sum_t p_s[t] * k_rot[t]
            for t in 0..c_b {
                let k_rot_t = &sample.keys_rot[base_h + t * d..base_h + (t + 1) * d];
                let dot_k1: f64 = d_e1[h]
                    .iter()
                    .zip(k_rot_t.iter())
                    .map(|(&a, &b)| a * b)
                    .sum();
                let dot_k2: f64 = d_e2[h]
                    .iter()
                    .zip(k_rot_t.iter())
                    .map(|(&a, &b)| a * b)
                    .sum();
                d_p1[t] += dot_k1;
                d_p2[t] += dot_k2;
            }

            // Backprop Dual-Slot weights (p1, p2, m1, m2) -> pi -> sal_logits
            let sum_p1_dp1: f64 = hc
                .p1
                .iter()
                .zip(d_p1.iter())
                .map(|(&p, &dp)| p * dp)
                .sum();
            let d_m1_tot = d_m1[h] - sum_p1_dp1 / hc.m1.max(1e-12);

            let mut d_pi = d_p2;
            let mut d_m2_raw = 0.0f64;
            for t in 0..c_b {
                let d_alpha_t = (-d_p1[t] / hc.m1.max(1e-12)) - d_m1_tot + d_m2[h];
                let raw_a = hc.m2_raw * hc.pi[t];
                // Clamped at 1.0 (e.g. idx_max when 1/pi_max <= C_b - 1) or <= 0.0 has 0 local slope
                if raw_a > 0.0 && raw_a < 1.0 - 1e-12 {
                    d_pi[t] += d_alpha_t * hc.m2_raw;
                    d_m2_raw += d_alpha_t * hc.pi[t];
                }
            }

            let inv_pi_max = 1.0 / hc.pi_max.max(1e-15);
            let c_minus_1 = (c_b - 1) as f64;
            if inv_pi_max > 1.0 + 1e-12 && inv_pi_max < c_minus_1 - 1e-12 {
                d_pi[hc.idx_max] += d_m2_raw * (-1.0 / (hc.pi_max * hc.pi_max));
            }

            // Softmax backward: pi = softmax(sal_logits)
            let dot_pi: f64 = hc
                .pi
                .iter()
                .zip(d_pi.iter())
                .map(|(&p, &dp)| p * dp)
                .sum();
            let mut d_sal_logits = vec![0.0f64; c_b];
            for t in 0..c_b {
                d_sal_logits[t] = hc.pi[t] * (d_pi[t] - dot_pi);
            }

            // Backprop sal_logits[t] = raw[t] / tau_h -> log_tau, gates, salience_out, salience_in
            let lt_raw = f64::from(adapter.log_tau[h]);
            let lt_unclamped = (-2.0..=2.0).contains(&lt_raw);
            for (t, &ds_t) in d_sal_logits.iter().enumerate().take(c_b) {
                if lt_unclamped {
                    // d(raw / exp(lt))/d(lt) = -sal_logits[t]
                    g.log_tau[h] += -ds_t * hc.sal_logits[t];
                }
                let d_raw = ds_t / hc.tau_h;
                g.key_contrast_sal_weight[h] += d_raw * hc.kc_norm[t];
                g.val_res_sal_weight[h] += d_raw * hc.vr_norm[t];

                // salience_out (b_dim -> 1)
                g.salience_out_b[0] += d_raw;
                let a_t = &hc.a_sal[t * b_dim..(t + 1) * b_dim];
                let u_t = &hc.u_sal[t * b_dim..(t + 1) * b_dim];
                let k_t = &hc.k_c[t * d..(t + 1) * d];

                for k in 0..b_dim {
                    g.salience_out_w[k] += d_raw * a_t[k];
                    let d_a_k = d_raw * f64::from(adapter.salience_out.weight[k]);
                    let d_u_k = d_a_k * silu_grad_f64(u_t[k]);
                    g.salience_in_b[k] += d_u_k;
                    let gw_row = &mut g.salience_in_w[k * d..(k + 1) * d];
                    for j in 0..d {
                        gw_row[j] += d_u_k * k_t[j];
                    }
                }
            }
        }
    }

    Ok(SampleForwardOutput {
        student_logits,
        total_loss: loss_out.total_loss,
        kl_loss: loss_out.kl_loss,
        ce_loss: loss_out.ce_loss,
    })
}

/// Pure-Rust AdamW state with decoupled weight decay and separate body vs `0.2x` output-head LR.
#[derive(Clone, Debug)]
struct AdamWState {
    step: usize,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    m: AdapterGrads,
    v: AdapterGrads,
}

impl AdamWState {
    fn new(adapter: &PhotonLayerAdapter, weight_decay: f64) -> Self {
        Self {
            step: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            m: AdapterGrads::zeros_like(adapter),
            v: AdapterGrads::zeros_like(adapter),
        }
    }

    fn step_adapter(
        &mut self,
        adapter: &mut PhotonLayerAdapter,
        grads: &AdapterGrads,
        body_lr: f64,
        output_head_lr: f64,
    ) -> Result<(), CalibrateError> {
        self.step += 1;
        let t = self.step as i32;
        let bc1 = 1.0 - self.beta1.powi(t);
        let bc2 = 1.0 - self.beta2.powi(t);
        let b1 = self.beta1;
        let b2 = self.beta2;
        let eps = self.eps;
        let wd = self.weight_decay;

        let update_f32 = |params: &mut [f32],
                          grad: &[f64],
                          m: &mut [f64],
                          v: &mut [f64],
                          lr: f64,
                          apply_wd: bool| {
            for i in 0..params.len() {
                let gi = grad[i];
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                let m_hat = m[i] / bc1;
                let v_hat = v[i] / bc2;
                let mut p = f64::from(params[i]);
                if apply_wd && wd > 0.0 {
                    p -= lr * wd * p;
                }
                p -= lr * m_hat / (v_hat.sqrt() + eps);
                params[i] = p as f32;
            }
        };

        // Body parameter group (1.0x LR)
        update_f32(
            &mut adapter.salience_in.weight,
            &grads.salience_in_w,
            &mut self.m.salience_in_w,
            &mut self.v.salience_in_w,
            body_lr,
            true,
        );
        update_f32(
            &mut adapter.salience_in.bias,
            &grads.salience_in_b,
            &mut self.m.salience_in_b,
            &mut self.v.salience_in_b,
            body_lr,
            false,
        );
        update_f32(
            &mut adapter.val_in.weight,
            &grads.val_in_w,
            &mut self.m.val_in_w,
            &mut self.v.val_in_w,
            body_lr,
            true,
        );
        update_f32(
            &mut adapter.val_in.bias,
            &grads.val_in_b,
            &mut self.m.val_in_b,
            &mut self.v.val_in_b,
            body_lr,
            false,
        );
        update_f32(
            &mut adapter.log_tau,
            &grads.log_tau,
            &mut self.m.log_tau,
            &mut self.v.log_tau,
            body_lr,
            false,
        );
        update_f32(
            &mut adapter.val_res_sal_weight,
            &grads.val_res_sal_weight,
            &mut self.m.val_res_sal_weight,
            &mut self.v.val_res_sal_weight,
            body_lr,
            false,
        );
        update_f32(
            &mut adapter.key_contrast_sal_weight,
            &grads.key_contrast_sal_weight,
            &mut self.m.key_contrast_sal_weight,
            &mut self.v.key_contrast_sal_weight,
            body_lr,
            false,
        );

        // Output-head parameter group (0.2x LR via `output_head_lr_scale`)
        update_f32(
            &mut adapter.salience_out.weight,
            &grads.salience_out_w,
            &mut self.m.salience_out_w,
            &mut self.v.salience_out_w,
            output_head_lr,
            true,
        );
        update_f32(
            &mut adapter.salience_out.bias,
            &grads.salience_out_b,
            &mut self.m.salience_out_b,
            &mut self.v.salience_out_b,
            output_head_lr,
            false,
        );
        update_f32(
            &mut adapter.val_out.weight,
            &grads.val_out_w,
            &mut self.m.val_out_w,
            &mut self.v.val_out_w,
            output_head_lr,
            true,
        );
        update_f32(
            &mut adapter.val_out.bias,
            &grads.val_out_b,
            &mut self.m.val_out_b,
            &mut self.v.val_out_b,
            output_head_lr,
            false,
        );
        update_f32(
            &mut adapter.val_res_scale,
            &grads.val_res_scale,
            &mut self.m.val_res_scale,
            &mut self.v.val_res_scale,
            output_head_lr,
            false,
        );
        update_f32(
            &mut adapter.delta_tier_123,
            &grads.delta_tier_123,
            &mut self.m.delta_tier_123,
            &mut self.v.delta_tier_123,
            output_head_lr,
            false,
        );

        // Scalar background gate `tau_bg` (output-head group, strictly projected <= 0.0!)
        self.m.tau_bg = b1 * self.m.tau_bg + (1.0 - b1) * grads.tau_bg;
        self.v.tau_bg = b2 * self.v.tau_bg + (1.0 - b2) * grads.tau_bg * grads.tau_bg;
        let m_hat = self.m.tau_bg / bc1;
        let v_hat = self.v.tau_bg / bc2;
        adapter.tau_bg -= output_head_lr * m_hat / (v_hat.sqrt() + eps);

        // Strict Zero-Breaker projection: tau_bg <= 0.0, log_tau in [-2.0, 2.0], non-positive tier bias.
        project_adapter_constraints(adapter)?;
        Ok(())
    }
}

/// Projects [`PhotonLayerAdapter`] parameters back onto the Zero-Breaker feasible set:
/// - `tau_bg <= 0.0` (strictly non-positive background gate projection)
/// - `log_tau in [-2.0, 2.0]` (ensuring finite strictly positive `tau_h > 0`)
/// - If `!constrain_non_positive_tier_bias`, projects `delta_tier_123 <= 0.0`.
pub fn project_adapter_constraints(adapter: &mut PhotonLayerAdapter) -> Result<(), CalibrateError> {
    if !adapter.tau_bg.is_finite() || adapter.tau_bg > 0.0 {
        adapter.tau_bg = 0.0;
    }
    validate_non_positive_gate(adapter.tau_bg)?;

    for lt in &mut adapter.log_tau {
        if !lt.is_finite() {
            *lt = 0.0;
        } else {
            *lt = lt.clamp(-2.0, 2.0);
        }
    }
    if !adapter.constrain_non_positive_tier_bias {
        for d in &mut adapter.delta_tier_123 {
            if !d.is_finite() || *d > 0.0 {
                *d = 0.0;
            }
        }
    }
    adapter.validate_invariants()?;
    Ok(())
}

/// Deterministic residual-identity initialization for distillation: small deterministic input weights
/// (`salience_in`, `val_in`) paired with zero output heads (`salience_out`, `val_out`) so step 0
/// preserves the exact identity adapter while giving non-zero gradients to output heads immediately.
pub fn init_adapter_for_distillation(adapter: &mut PhotonLayerAdapter, seed: u64) {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_f32 = |scale: f32| -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    let s_in_scale = 0.25 / (adapter.salience_in.in_features as f32).sqrt();
    for w in &mut adapter.salience_in.weight {
        *w = next_f32(s_in_scale);
    }
    adapter.salience_in.bias.fill(0.0);
    adapter.salience_out.weight.fill(0.0);
    adapter.salience_out.bias.fill(0.0);

    let v_in_scale = 0.25 / (adapter.val_in.in_features as f32).sqrt();
    for w in &mut adapter.val_in.weight {
        *w = next_f32(v_in_scale);
    }
    adapter.val_in.bias.fill(0.0);
    adapter.val_out.weight.fill(0.0);
    adapter.val_out.bias.fill(0.0);
    adapter.val_res_scale.fill(0.5);
    adapter.constrain_non_positive_tier_bias = true;
    adapter.delta_tier_123.fill(-4.0);
    adapter.tau_bg = 0.0;
}

/// Explicit resumable distillation checkpoint (`to_bytes` / `from_bytes` + file save/load).
#[derive(Clone, Debug, PartialEq)]
pub struct DistillCheckpoint {
    pub step: usize,
    pub tokens_seen: usize,
    pub best_ema_kl: f64,
    pub early_cooldown_step: Option<usize>,
    pub adapter_bytes: Vec<u8>,
    pub ema_weights: AdapterWeights,
}

impl DistillCheckpoint {
    /// Serializes checkpoint deterministically in little-endian binary format (`LUXCKP01`).
    pub fn to_bytes(&self) -> Result<Vec<u8>, CalibrateError> {
        let mut out = Vec::new();
        out.extend_from_slice(CKPT_MAGIC);
        out.extend_from_slice(&(self.step as u64).to_le_bytes());
        out.extend_from_slice(&(self.tokens_seen as u64).to_le_bytes());
        out.extend_from_slice(&self.best_ema_kl.to_le_bytes());
        match self.early_cooldown_step {
            Some(s) => {
                out.push(1);
                out.extend_from_slice(&(s as u64).to_le_bytes());
            }
            None => {
                out.push(0);
                out.extend_from_slice(&0u64.to_le_bytes());
            }
        }
        out.extend_from_slice(&(self.adapter_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.adapter_bytes);

        out.extend_from_slice(&(self.ema_weights.len() as u32).to_le_bytes());
        for (name, vals) in &self.ema_weights {
            let nb = name.as_bytes();
            out.extend_from_slice(&(nb.len() as u32).to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
            for &x in vals {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        Ok(out)
    }

    /// Deserializes and validates a [`DistillCheckpoint`] produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, CalibrateError> {
        if bytes.len() < 49 || &bytes[0..8] != CKPT_MAGIC {
            return Err(CalibrateError::CheckpointFormat(
                "invalid checkpoint magic or truncated header".into(),
            ));
        }
        let mut off = 8usize;
        let read_u64 = |b: &[u8], o: &mut usize| -> Result<u64, CalibrateError> {
            if *o + 8 > b.len() {
                return Err(CalibrateError::CheckpointFormat("unexpected EOF (u64)".into()));
            }
            let v = u64::from_le_bytes(b[*o..*o + 8].try_into().unwrap());
            *o += 8;
            Ok(v)
        };
        let read_u32 = |b: &[u8], o: &mut usize| -> Result<u32, CalibrateError> {
            if *o + 4 > b.len() {
                return Err(CalibrateError::CheckpointFormat("unexpected EOF (u32)".into()));
            }
            let v = u32::from_le_bytes(b[*o..*o + 4].try_into().unwrap());
            *o += 4;
            Ok(v)
        };
        let read_f64 = |b: &[u8], o: &mut usize| -> Result<f64, CalibrateError> {
            if *o + 8 > b.len() {
                return Err(CalibrateError::CheckpointFormat("unexpected EOF (f64)".into()));
            }
            let v = f64::from_le_bytes(b[*o..*o + 8].try_into().unwrap());
            *o += 8;
            Ok(v)
        };

        let step = read_u64(bytes, &mut off)? as usize;
        let tokens_seen = read_u64(bytes, &mut off)? as usize;
        let best_ema_kl = read_f64(bytes, &mut off)?;
        let has_cd = bytes[off];
        off += 1;
        let cd_val = read_u64(bytes, &mut off)? as usize;
        let early_cooldown_step = if has_cd != 0 { Some(cd_val) } else { None };

        let adp_len = read_u64(bytes, &mut off)? as usize;
        if off + adp_len > bytes.len() {
            return Err(CalibrateError::CheckpointFormat(
                "truncated adapter_bytes payload".into(),
            ));
        }
        let adapter_bytes = bytes[off..off + adp_len].to_vec();
        off += adp_len;

        // Validate adapter bytes parse cleanly
        let _ = PhotonLayerAdapter::from_bytes(&adapter_bytes)?;

        let num_ema = read_u32(bytes, &mut off)? as usize;
        let mut ema_weights: AdapterWeights = BTreeMap::new();
        for _ in 0..num_ema {
            let nlen = read_u32(bytes, &mut off)? as usize;
            if off + nlen > bytes.len() {
                return Err(CalibrateError::CheckpointFormat("truncated tensor name".into()));
            }
            let name = std::str::from_utf8(&bytes[off..off + nlen])
                .map_err(|_| CalibrateError::CheckpointFormat("non-UTF8 tensor name".into()))?
                .to_string();
            off += nlen;

            let vlen = read_u32(bytes, &mut off)? as usize;
            let byte_need = vlen
                .checked_mul(4)
                .ok_or_else(|| CalibrateError::CheckpointFormat("tensor length overflow".into()))?;
            if off + byte_need > bytes.len() {
                return Err(CalibrateError::CheckpointFormat("truncated tensor data".into()));
            }
            let mut vals = Vec::with_capacity(vlen);
            for _ in 0..vlen {
                vals.push(f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
                off += 4;
            }
            ema_weights.insert(name, vals);
        }

        if off != bytes.len() {
            return Err(CalibrateError::CheckpointFormat(
                "trailing bytes after checkpoint".into(),
            ));
        }

        Ok(Self {
            step,
            tokens_seen,
            best_ema_kl,
            early_cooldown_step,
            adapter_bytes,
            ema_weights,
        })
    }

    pub fn save_to_path(&self, path: impl AsRef<Path>) -> Result<PathBuf, CalibrateError> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(p, self.to_bytes()?)?;
        Ok(p.to_path_buf())
    }

    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, CalibrateError> {
        let raw = fs::read(path.as_ref())?;
        Self::from_bytes(&raw)
    }
}

/// Configuration for Stage-2 Logit-KL + CE distillation (`trainer.py:613-635`).
#[derive(Clone, Debug)]
pub struct DistillConfig {
    pub wsd: WsdConfig,
    pub kl_weight: f64,
    pub ce_weight: f64,
    pub temperature: f64,
    pub top_k_kl: Option<usize>,
    pub ema_decay: f64,
    pub weight_decay: f64,
    pub grad_clip_norm: f64,
    pub plateau_patience: usize,
    pub plateau_min_delta: f64,
    pub checkpoint_dir: Option<PathBuf>,
    pub save_every: usize,
    pub resume_from: Option<PathBuf>,
    pub force_fresh: bool,
    pub apply_best_ema: bool,
    pub gate_config: ExStrataGateConfig,
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            wsd: WsdConfig {
                total_steps: 20,
                peak_lr: 2e-2,
                min_lr: 1e-3,
                warmup_fraction: 0.10,
                cooldown_fraction: 0.15,
                output_head_lr_scale: 0.20,
            },
            kl_weight: 1.0,
            ce_weight: 0.25,
            temperature: 1.0,
            top_k_kl: Some(16),
            ema_decay: 0.90,
            weight_decay: 1e-4,
            grad_clip_norm: 1.0,
            plateau_patience: 0,
            plateau_min_delta: 1e-4,
            checkpoint_dir: None,
            save_every: 0,
            resume_from: None,
            force_fresh: false,
            apply_best_ema: true,
            gate_config: ExStrataGateConfig::default(),
        }
    }
}

/// Telemetry returned by [`distill_adapter`].
#[derive(Clone, Debug)]
pub struct DistillReport {
    pub steps_run: usize,
    pub final_step: usize,
    pub tokens_seen: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub initial_kl: f64,
    pub final_kl: f64,
    pub best_ema_kl: f64,
    pub initial_ce: f64,
    pub final_ce: f64,
    pub early_cooldown_step: Option<usize>,
    pub checkpoint_paths: Vec<PathBuf>,
    pub exstrata_gate: Option<ExStrataGateReport>,
    pub base_weights_frozen: bool,
}

/// Evaluates mean Top-K (or full) Logit-KL in nats across `samples` without mutating `adapter`.
pub fn evaluate_dataset_kl(
    adapter: &PhotonLayerAdapter,
    base_head: &FrozenBaseHead,
    samples: &[DistillSample],
    temperature: f64,
    top_k_kl: Option<usize>,
) -> Result<f64, CalibrateError> {
    if samples.is_empty() {
        return Ok(0.0);
    }
    let mut kl_sum = 0.0f64;
    for s in samples {
        let out = forward_backward_sample(
            adapter,
            base_head,
            s,
            temperature,
            top_k_kl,
            1.0,
            0.0,
            None,
        )?;
        kl_sum += out.kl_loss;
    }
    Ok(kl_sum / (samples.len() as f64))
}

/// Runs pure-Rust Stage-2 Logit-KL + CE distillation on `adapter` while keeping `base_head` 100% frozen.
pub fn distill_adapter(
    adapter: &mut PhotonLayerAdapter,
    base_head: &FrozenBaseHead,
    samples: &[DistillSample],
    cfg: &DistillConfig,
) -> Result<DistillReport, CalibrateError> {
    cfg.wsd.validate()?;
    if samples.is_empty() {
        return Err(CalibrateError::EmptyInput(
            "distill_adapter requires at least one DistillSample",
        ));
    }
    project_adapter_constraints(adapter)?;

    let mut start_step = 0usize;
    let mut tokens_seen = 0usize;
    let mut best_ema_kl = f64::INFINITY;
    let mut best_ema_weights: Option<AdapterWeights> = None;
    let mut best_tau_bg = adapter.tau_bg;

    let mut ema = EmaWeights::new(extract_layer_adapter_weights(adapter), cfg.ema_decay)?;

    // Explicit checkpoint resume (only when resume_from is Some AND !force_fresh)
    if let Some(ref ckpt_path) = cfg.resume_from {
        if !cfg.force_fresh {
            let ckpt = DistillCheckpoint::load_from_path(ckpt_path)?;
            *adapter = PhotonLayerAdapter::from_bytes(&ckpt.adapter_bytes)?;
            ema = EmaWeights::new(ckpt.ema_weights, cfg.ema_decay)?;
            start_step = ckpt.step;
            tokens_seen = ckpt.tokens_seen;
            best_ema_kl = ckpt.best_ema_kl;
            best_tau_bg = adapter.tau_bg;
        }
    }

    let mut adam = AdamWState::new(adapter, cfg.weight_decay);
    let mut plateau = PlateauDetector::new(cfg.plateau_patience, cfg.plateau_min_delta)?;
    let mut eff_total_steps = cfg.wsd.total_steps;
    let mut checkpoint_paths = Vec::new();

    let mut initial_loss = f64::INFINITY;
    let mut initial_kl = f64::INFINITY;
    let mut initial_ce = f64::INFINITY;

    let mut step = start_step;
    while step < eff_total_steps {
        let body_lr = plateau.effective_lr(step, &cfg.wsd, false);
        let head_lr = plateau.effective_lr(step, &cfg.wsd, true);

        let mut grads = AdapterGrads::zeros_like(adapter);
        let mut step_loss = 0.0f64;
        let mut step_kl = 0.0f64;
        let mut step_ce = 0.0f64;

        for s in samples {
            let out = forward_backward_sample(
                adapter,
                base_head,
                s,
                cfg.temperature,
                cfg.top_k_kl,
                cfg.kl_weight,
                cfg.ce_weight,
                Some(&mut grads),
            )?;
            step_loss += out.total_loss;
            step_kl += out.kl_loss;
            step_ce += out.ce_loss;
            tokens_seen += s.block_size + s.num_exact + 1;
        }

        let inv_n = 1.0 / (samples.len() as f64);
        grads.scale(inv_n);
        grads.clip_norm(cfg.grad_clip_norm);

        let mean_loss = step_loss * inv_n;
        let mean_kl = step_kl * inv_n;
        let mean_ce = step_ce * inv_n;

        if step == start_step {
            initial_loss = mean_loss;
            initial_kl = mean_kl;
            initial_ce = mean_ce;
        }

        adam.step_adapter(adapter, &grads, body_lr, head_lr)?;
        let cur_weights = extract_layer_adapter_weights(adapter);
        ema.update(&cur_weights)?;

        let _ = plateau.observe(step, mean_kl, &cfg.wsd, &mut eff_total_steps)?;

        if mean_kl < best_ema_kl {
            best_ema_kl = mean_kl;
            best_ema_weights = Some(ema.weights().clone());
            best_tau_bg = adapter.tau_bg;
        }

        step += 1;

        if let Some(ref cdir) = cfg.checkpoint_dir {
            if cfg.save_every > 0 && step.is_multiple_of(cfg.save_every) {
                let ckpt = DistillCheckpoint {
                    step,
                    tokens_seen,
                    best_ema_kl,
                    early_cooldown_step: plateau.early_cooldown_step(),
                    adapter_bytes: adapter.to_bytes()?,
                    ema_weights: ema.weights().clone(),
                };
                let path = cdir.join(format!("stage2_step_{step:05}.luxckpt"));
                checkpoint_paths.push(ckpt.save_to_path(path)?);
            }
        }
    }

    // Compare final live weights vs best EMA shadow weights and keep the lower-KL feasible set.
    let live_kl = evaluate_dataset_kl(adapter, base_head, samples, cfg.temperature, cfg.top_k_kl)?;
    let mut final_kl = live_kl;
    if cfg.apply_best_ema {
        if let Some(ref ema_best) = best_ema_weights {
            let mut candidate = adapter.clone();
            apply_layer_adapter_weights(&mut candidate, ema_best)?;
            candidate.tau_bg = best_tau_bg.min(0.0);
            project_adapter_constraints(&mut candidate)?;
            let ema_kl =
                evaluate_dataset_kl(&candidate, base_head, samples, cfg.temperature, cfg.top_k_kl)?;
            if ema_kl <= live_kl {
                *adapter = candidate;
                final_kl = ema_kl;
            }
        }
    }

    // Recompute final combined loss on the selected adapter state & evaluate ExStrata parity gate.
    let mut ref_flat = Vec::with_capacity(samples.len() * base_head.vocab_size);
    let mut cand_flat = Vec::with_capacity(samples.len() * base_head.vocab_size);
    let mut final_loss_acc = 0.0f64;
    let mut final_ce_acc = 0.0f64;
    for s in samples {
        let out = forward_backward_sample(
            adapter,
            base_head,
            s,
            cfg.temperature,
            cfg.top_k_kl,
            cfg.kl_weight,
            cfg.ce_weight,
            None,
        )?;
        final_loss_acc += out.total_loss;
        final_ce_acc += out.ce_loss;
        for &x in &s.teacher_logits {
            ref_flat.push(x as f32);
        }
        for &x in &out.student_logits {
            cand_flat.push(x as f32);
        }
    }
    let final_loss = final_loss_acc / (samples.len() as f64);
    let final_ce = final_ce_acc / (samples.len() as f64);

    let gate = evaluate_exstrata_gate(
        &ref_flat,
        &cand_flat,
        base_head.vocab_size,
        None,
        &cfg.gate_config,
    )?;

    Ok(DistillReport {
        steps_run: step.saturating_sub(start_step),
        final_step: step,
        tokens_seen,
        initial_loss,
        final_loss,
        initial_kl,
        final_kl,
        best_ema_kl,
        initial_ce,
        final_ce,
        early_cooldown_step: plateau.early_cooldown_step(),
        checkpoint_paths,
        exstrata_gate: Some(gate),
        base_weights_frozen: true,
    })
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use lux_math::rope::RoPESpec;

    use super::*;

    pub(crate) struct DetRng(u64);

    impl DetRng {
        pub(crate) fn new(seed: u64) -> Self {
            Self(seed ^ 0x9E37_79B9_7F4A_7C15)
        }

        pub(crate) fn next_f64(&mut self, scale: f64) -> f64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            let u = ((x >> 11) as f64) / ((1u64 << 53) as f64);
            (u * 2.0 - 1.0) * scale
        }

        pub(crate) fn vec(&mut self, n: usize, scale: f64) -> Vec<f64> {
            (0..n).map(|_| self.next_f64(scale)).collect()
        }
    }

    pub(crate) fn build_synthetic_fixture(
        seed: u64,
        n_samples: usize,
    ) -> (PhotonLayerAdapter, FrozenBaseHead, Vec<DistillSample>) {
        let mut rng = DetRng::new(seed);
        let spec = RoPESpec::new(8, 4, 10_000.0).unwrap();
        let h_q = 4;
        let h_kv = 2;
        let d = 8;
        let vocab = 16;
        let block_size = 6;
        let num_exact = 2;

        let mut adapter = PhotonLayerAdapter::new(0, h_q, h_kv, spec, 6).unwrap();
        init_adapter_for_distillation(&mut adapter, seed + 1);

        let base_head = FrozenBaseHead::new(
            vocab,
            h_q * d,
            rng.vec(vocab * h_q * d, 0.8),
            rng.vec(vocab, 0.1),
        )
        .unwrap();

        let mut samples = Vec::with_capacity(n_samples);
        for i in 0..n_samples {
            let mut keys_pre = rng.vec(h_kv * block_size * d, 0.8);
            let mut values = rng.vec(h_kv * block_size * d, 0.8);
            // Plant a strong salient needle token inside the block so compression has clear structure
            let needle_t = i % block_size;
            for h in 0..h_kv {
                let off = (h * block_size + needle_t) * d;
                for j in 0..d {
                    keys_pre[off + j] *= 2.4;
                    values[off + j] += if j % 2 == 0 { 1.8 } else { -1.5 };
                }
            }
            let exact_keys_pre = rng.vec(h_kv * num_exact * d, 0.5);
            let exact_values = rng.vec(h_kv * num_exact * d, 0.5);
            let query_pre = rng.vec(h_q * d, 0.9);
            let block_pos: Vec<u64> = (4..4 + block_size as u64).collect();
            let exact_pos: Vec<u64> = (32..32 + num_exact as u64).collect();

            let sample = DistillSample::build_with_exact_teacher(
                &adapter,
                &base_head,
                keys_pre,
                values,
                &block_pos,
                &exact_keys_pre,
                exact_values,
                &exact_pos,
                &query_pre,
                40,
                None,
            )
            .unwrap();
            samples.push(sample);
        }

        (adapter, base_head, samples)
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::build_synthetic_fixture;
    use super::*;

    #[test]
    fn manual_backward_matches_central_finite_differences() {
        let (mut adapter, base_head, samples) = build_synthetic_fixture(77, 1);
        let sample = &samples[0];

        // Give non-zero starting weights to output heads so every layer receives non-trivial gradients
        for (i, w) in adapter.salience_out.weight.iter_mut().enumerate() {
            *w = 0.15 * ((i as f32) - 2.5);
        }
        adapter.salience_out.bias[0] = 0.1;
        for (i, w) in adapter.val_out.weight.iter_mut().enumerate() {
            *w = 0.08 * (((i % 5) as f32) - 2.0);
        }
        adapter.log_tau = vec![0.2, -0.3];
        adapter.val_res_sal_weight = vec![0.15, -0.1];
        adapter.key_contrast_sal_weight = vec![-0.1, 0.2];
        adapter.val_res_scale = vec![0.4, 0.6];
        adapter.delta_tier_123[1] = -0.7;
        adapter.delta_tier_123[4] = -1.2;
        adapter.tau_bg = -0.35;

        let mut grads = AdapterGrads::zeros_like(&adapter);
        let _ = forward_backward_sample(
            &adapter,
            &base_head,
            sample,
            1.2,
            Some(8),
            1.0,
            0.25,
            Some(&mut grads),
        )
        .unwrap();

        let eps = 1e-4f64;
        let eval_loss = |adp: &PhotonLayerAdapter| -> f64 {
            forward_backward_sample(adp, &base_head, sample, 1.2, Some(8), 1.0, 0.25, None)
                .unwrap()
                .total_loss
        };

        let check_scalar = |name: &str, analytic: f64, plus: f64, minus: f64| {
            let numeric = (plus - minus) / (2.0 * eps);
            let tol = 2e-3 + 2e-2 * numeric.abs().max(analytic.abs());
            assert!(
                (analytic - numeric).abs() <= tol,
                "{name}: analytic={analytic:.6}, numeric={numeric:.6}, diff={:.6}",
                (analytic - numeric).abs()
            );
        };

        // Check tau_bg
        let mut p = adapter.clone();
        p.tau_bg += eps;
        let mut m = adapter.clone();
        m.tau_bg -= eps;
        check_scalar("tau_bg", grads.tau_bg, eval_loss(&p), eval_loss(&m));

        // Check delta_tier_123[1]
        let mut p = adapter.clone();
        p.delta_tier_123[1] = (f64::from(p.delta_tier_123[1]) + eps) as f32;
        let mut m = adapter.clone();
        m.delta_tier_123[1] = (f64::from(m.delta_tier_123[1]) - eps) as f32;
        check_scalar(
            "delta_tier_123[1]",
            grads.delta_tier_123[1],
            eval_loss(&p),
            eval_loss(&m),
        );

        // Check log_tau[0]
        let mut p = adapter.clone();
        p.log_tau[0] = (f64::from(p.log_tau[0]) + eps) as f32;
        let mut m = adapter.clone();
        m.log_tau[0] = (f64::from(m.log_tau[0]) - eps) as f32;
        check_scalar("log_tau[0]", grads.log_tau[0], eval_loss(&p), eval_loss(&m));

        // Check val_res_sal_weight[0] and key_contrast_sal_weight[1]
        let mut p = adapter.clone();
        p.val_res_sal_weight[0] = (f64::from(p.val_res_sal_weight[0]) + eps) as f32;
        let mut m = adapter.clone();
        m.val_res_sal_weight[0] = (f64::from(m.val_res_sal_weight[0]) - eps) as f32;
        check_scalar(
            "val_res_sal_weight[0]",
            grads.val_res_sal_weight[0],
            eval_loss(&p),
            eval_loss(&m),
        );

        let mut p = adapter.clone();
        p.key_contrast_sal_weight[1] = (f64::from(p.key_contrast_sal_weight[1]) + eps) as f32;
        let mut m = adapter.clone();
        m.key_contrast_sal_weight[1] = (f64::from(m.key_contrast_sal_weight[1]) - eps) as f32;
        check_scalar(
            "key_contrast_sal_weight[1]",
            grads.key_contrast_sal_weight[1],
            eval_loss(&p),
            eval_loss(&m),
        );

        // Check salience_out.weight[0], salience_in.weight[0], val_out.weight[0], val_in.weight[0], val_res_scale[0]
        let mut p = adapter.clone();
        p.salience_out.weight[0] = (f64::from(p.salience_out.weight[0]) + eps) as f32;
        let mut m = adapter.clone();
        m.salience_out.weight[0] = (f64::from(m.salience_out.weight[0]) - eps) as f32;
        check_scalar(
            "salience_out.weight[0]",
            grads.salience_out_w[0],
            eval_loss(&p),
            eval_loss(&m),
        );

        let mut p = adapter.clone();
        p.salience_in.weight[0] = (f64::from(p.salience_in.weight[0]) + eps) as f32;
        let mut m = adapter.clone();
        m.salience_in.weight[0] = (f64::from(m.salience_in.weight[0]) - eps) as f32;
        check_scalar(
            "salience_in.weight[0]",
            grads.salience_in_w[0],
            eval_loss(&p),
            eval_loss(&m),
        );

        let mut p = adapter.clone();
        p.val_out.weight[0] = (f64::from(p.val_out.weight[0]) + eps) as f32;
        let mut m = adapter.clone();
        m.val_out.weight[0] = (f64::from(m.val_out.weight[0]) - eps) as f32;
        check_scalar(
            "val_out.weight[0]",
            grads.val_out_w[0],
            eval_loss(&p),
            eval_loss(&m),
        );

        let mut p = adapter.clone();
        p.val_in.weight[0] = (f64::from(p.val_in.weight[0]) + eps) as f32;
        let mut m = adapter.clone();
        m.val_in.weight[0] = (f64::from(m.val_in.weight[0]) - eps) as f32;
        check_scalar(
            "val_in.weight[0]",
            grads.val_in_w[0],
            eval_loss(&p),
            eval_loss(&m),
        );

        let mut p = adapter.clone();
        p.val_res_scale[0] = (f64::from(p.val_res_scale[0]) + eps) as f32;
        let mut m = adapter.clone();
        m.val_res_scale[0] = (f64::from(m.val_res_scale[0]) - eps) as f32;
        check_scalar(
            "val_res_scale[0]",
            grads.val_res_scale[0],
            eval_loss(&p),
            eval_loss(&m),
        );
    }

    #[test]
    fn synthetic_distillation_decreases_loss_and_enforces_tau_non_positive() {
        let (mut adapter, base_head, samples) = build_synthetic_fixture(123, 4);
        let base_snapshot = base_head.clone();

        let cfg = DistillConfig {
            wsd: WsdConfig::new(40, 5e-2, 5e-3, 0.10, 0.15, 0.20).unwrap(),
            kl_weight: 1.0,
            ce_weight: 0.25,
            temperature: 1.0,
            top_k_kl: Some(8),
            ema_decay: 0.85,
            ..DistillConfig::default()
        };

        let rep = distill_adapter(&mut adapter, &base_head, &samples, &cfg).unwrap();

        assert_eq!(rep.steps_run, 40);
        assert!(rep.base_weights_frozen);
        assert_eq!(base_head, base_snapshot);
        assert!(
            rep.final_loss < rep.initial_loss,
            "expected loss to decrease: initial={:.6}, final={:.6}",
            rep.initial_loss,
            rep.final_loss
        );
        assert!(
            rep.final_kl < rep.initial_kl,
            "expected KL to decrease: initial={:.6}, final={:.6}",
            rep.initial_kl,
            rep.final_kl
        );
        // Zero-Breaker invariants: tau_bg <= 0.0 and every tier bias <= 0.0
        assert!(adapter.tau_bg <= 0.0);
        for &tb in &adapter.get_full_tier_bias() {
            assert!(tb <= 0.0, "tier bias must be <= 0.0, got {tb}");
        }
        assert!(adapter.validate_invariants().is_ok());
        assert!(rep.exstrata_gate.is_some());
    }

    #[test]
    fn checkpoint_save_load_roundtrip_and_explicit_resume_vs_force_fresh() {
        let (mut adapter, base_head, samples) = build_synthetic_fixture(909, 2);
        let tmp_dir = std::env::temp_dir().join(format!(
            "lux_calibrate_ckpt_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);

        // Run first 10 steps saving checkpoint at step 10
        let cfg1 = DistillConfig {
            wsd: WsdConfig::new(20, 3e-2, 3e-3, 0.10, 0.15, 0.20).unwrap(),
            checkpoint_dir: Some(tmp_dir.clone()),
            save_every: 10,
            ..DistillConfig::default()
        };
        let rep1 = distill_adapter(&mut adapter, &base_head, &samples, &cfg1).unwrap();
        assert_eq!(rep1.checkpoint_paths.len(), 2); // step 10 and step 20
        let ckpt10_path = &rep1.checkpoint_paths[0];
        let loaded = DistillCheckpoint::load_from_path(ckpt10_path).unwrap();
        assert_eq!(loaded.step, 10);
        assert_eq!(
            DistillCheckpoint::from_bytes(&loaded.to_bytes().unwrap()).unwrap(),
            loaded
        );

        // Explicit resume from step 10 -> runs remaining 10 steps (10..20)
        let mut adp_resume = PhotonLayerAdapter::new(
            0,
            adapter.num_q_heads,
            adapter.num_kv_heads,
            adapter.spec.clone(),
            6,
        )
        .unwrap();
        let cfg_resume = DistillConfig {
            wsd: WsdConfig::new(20, 3e-2, 3e-3, 0.10, 0.15, 0.20).unwrap(),
            resume_from: Some(ckpt10_path.clone()),
            force_fresh: false,
            ..DistillConfig::default()
        };
        let rep_resume = distill_adapter(&mut adp_resume, &base_head, &samples, &cfg_resume).unwrap();
        assert_eq!(rep_resume.steps_run, 10);
        assert_eq!(rep_resume.final_step, 20);

        // force_fresh=true ignores resume_from and executes all 20 steps from scratch
        let mut adp_fresh = adapter.clone();
        let cfg_fresh = DistillConfig {
            wsd: WsdConfig::new(20, 3e-2, 3e-3, 0.10, 0.15, 0.20).unwrap(),
            resume_from: Some(ckpt10_path.clone()),
            force_fresh: true,
            ..DistillConfig::default()
        };
        let rep_fresh = distill_adapter(&mut adp_fresh, &base_head, &samples, &cfg_fresh).unwrap();
        assert_eq!(rep_fresh.steps_run, 20);

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}

//! External FP32/FP64 PHOTON-R Layer Adapter with KV-Aware Salience Gates, Strict `tau` / Gate
//! Validation, and Deterministic Binary + Safetensors Loading (`torch_core/adapter.py`).
//!
//! Guarantees:
//! - Key compression lies strictly inside the exact Post-RoPE convex hull (Zero-Breaker 0.0000%).
//! - Stores BOTH relative-phase `(k_rel, psi_cos, psi_sin, p_bar)` AND D7 direct effective key
//!   `E = sum_i p_i R(p_i) k_i`.
//! - Enforces `tau > 0` (temperature) and non-positive background gate / tier bias `<= 0` checks.

use std::collections::BTreeMap;

use lux_math::convex_guard::{assemble_effective_post_rope_key, compress_key_convex_post_rope};
use lux_math::dual_slot::compute_dual_slot_weights;
use lux_math::rope::{yarn_frequencies, RoPESpec};

use crate::KvError;

const ADAPTER_MAGIC: &[u8; 8] = b"LUXADP01";

/// Validates that a Dual-Slot temperature `tau` is finite and strictly positive (`tau > 0`).
pub fn validate_positive_tau(tau: f64) -> Result<(), KvError> {
    if !tau.is_finite() || tau <= 0.0 {
        return Err(KvError::InvalidTau("temperature tau must be finite and > 0"));
    }
    Ok(())
}

/// Validates that a background damping gate `tau_bg` / `gate_bias` is finite and non-positive (`<= 0`).
pub fn validate_non_positive_gate(tau_gate: f64) -> Result<(), KvError> {
    if !tau_gate.is_finite() || tau_gate > 0.0 {
        return Err(KvError::InvalidTau(
            "compressed background gate tau must be finite and <= 0.0 (Zero-Breaker invariant)",
        ));
    }
    Ok(())
}

#[inline]
fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Simple linear layer `y = x @ W^T + b` stored in row-major `[out_features, in_features]`.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseLinear {
    pub in_features: usize,
    pub out_features: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl DenseLinear {
    pub fn zeros(in_features: usize, out_features: usize) -> Self {
        Self {
            in_features,
            out_features,
            weight: vec![0.0; out_features * in_features],
            bias: vec![0.0; out_features],
        }
    }

    pub fn forward(&self, x: &[f64]) -> Result<Vec<f64>, KvError> {
        if x.len() != self.in_features {
            return Err(KvError::ShapeMismatch("DenseLinear input length mismatch"));
        }
        let mut out = vec![0.0f64; self.out_features];
        for (o, slot) in out.iter_mut().enumerate() {
            let row = &self.weight[o * self.in_features..(o + 1) * self.in_features];
            let mut acc = f64::from(self.bias[o]);
            for j in 0..self.in_features {
                acc += x[j] * f64::from(row[j]);
            }
            *slot = acc;
        }
        Ok(out)
    }
}

/// Compressed block produced by [`PhotonLayerAdapter::compress_block`] (`adapter.py:30-49` + D7 `E`).
#[derive(Clone, Debug, PartialEq)]
pub struct CompressedBlock {
    pub block_id: usize,
    pub start_pos: u64,
    pub end_pos: u64,
    pub block_size: usize,
    pub p_bar: f64,
    pub dual_slot: bool,
    /// Relative-phase slot 1 `[num_kv_heads, head_dim]`
    pub k1_rel: Vec<f64>,
    /// Value slot 1 `[num_kv_heads, head_dim]`
    pub v1: Vec<f64>,
    /// DC filter slot 1 `[num_kv_heads, num_pairs]`
    pub psi1_cos: Vec<f64>,
    pub psi1_sin: Vec<f64>,
    /// Mass slot 1 `[num_kv_heads]`
    pub m1: Vec<f64>,
    /// D7 direct post-RoPE effective key `E_1 = sum_i p1_i R(p_i) k_i` `[num_kv_heads, head_dim]`.
    pub e1_eff: Vec<f64>,
    pub k2_rel: Option<Vec<f64>>,
    pub v2: Option<Vec<f64>>,
    pub psi2_cos: Option<Vec<f64>>,
    pub psi2_sin: Option<Vec<f64>>,
    pub m2: Option<Vec<f64>>,
    pub e2_eff: Option<Vec<f64>>,
}

/// Per-layer PHOTON-R adapter with KV-aware salience gates and strict `tau <= 0` gate enforcement.
#[derive(Clone, Debug)]
pub struct PhotonLayerAdapter {
    pub layer_id: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub spec: RoPESpec,
    pub omega: Vec<f64>,
    /// `[num_kv_heads, head_dim]`
    pub mu_k: Vec<f64>,
    /// `[num_kv_heads, head_dim]`
    pub mu_v: Vec<f64>,
    /// Salience MLP `head_dim -> bottleneck -> 1` (zero-initialized by default)
    pub salience_in: DenseLinear,
    pub salience_out: DenseLinear,
    /// Per-KV-head log-temperature (`exp(clamp(log_tau, -2, 2)) > 0`)
    pub log_tau: Vec<f32>,
    /// Lux v0.7 KV-aware salience gates (zero-initialized)
    pub val_res_sal_weight: Vec<f32>,
    pub key_contrast_sal_weight: Vec<f32>,
    /// Optional value residual MLP (zero-initialized -> exact convex value mean)
    pub val_in: DenseLinear,
    pub val_out: DenseLinear,
    pub val_res_scale: Vec<f32>,
    /// Per-query-head tier biases for tiers {1, 2, 3}: `[num_q_heads * 3]`. Tier 0 is pinned to `0.0`.
    pub delta_tier_123: Vec<f32>,
    /// When true, tier biases are mapped via `-softplus(delta) <= 0.0`.
    pub constrain_non_positive_tier_bias: bool,
    /// Explicit per-layer non-positive compressed background gate `tau_bg <= 0.0`.
    pub tau_bg: f64,
}

impl PhotonLayerAdapter {
    pub fn new(
        layer_id: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        spec: RoPESpec,
        bottleneck_dim: usize,
    ) -> Result<Self, KvError> {
        spec.validate()?;
        if num_q_heads == 0 || num_kv_heads == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
            return Err(KvError::InvalidParameter(
                "num_q_heads must be > 0 and divisible by num_kv_heads",
            ));
        }
        if bottleneck_dim == 0 {
            return Err(KvError::InvalidParameter("bottleneck_dim must be > 0"));
        }
        let omega = yarn_frequencies(&spec)?;
        let d = spec.head_dim;
        Ok(Self {
            layer_id,
            num_q_heads,
            num_kv_heads,
            spec,
            omega,
            mu_k: vec![0.0; num_kv_heads * d],
            mu_v: vec![0.0; num_kv_heads * d],
            salience_in: DenseLinear::zeros(d, bottleneck_dim),
            salience_out: DenseLinear::zeros(bottleneck_dim, 1),
            log_tau: vec![0.0; num_kv_heads],
            val_res_sal_weight: vec![0.0; num_kv_heads],
            key_contrast_sal_weight: vec![0.0; num_kv_heads],
            val_in: DenseLinear::zeros(d, bottleneck_dim),
            val_out: DenseLinear::zeros(bottleneck_dim, d),
            val_res_scale: vec![0.0; num_kv_heads],
            delta_tier_123: vec![0.0; num_q_heads * 3],
            constrain_non_positive_tier_bias: true,
            tau_bg: 0.0,
        })
    }

    /// Sets per-KV-head DC centroids `(mu_k, mu_v)` of shape `[num_kv_heads, head_dim]`.
    pub fn set_centroids(&mut self, mu_k: Vec<f64>, mu_v: Vec<f64>) -> Result<(), KvError> {
        let expected = self.num_kv_heads * self.spec.head_dim;
        if mu_k.len() != expected || mu_v.len() != expected {
            return Err(KvError::ShapeMismatch(
                "mu_k/mu_v length != num_kv_heads * head_dim",
            ));
        }
        self.mu_k = mu_k;
        self.mu_v = mu_v;
        Ok(())
    }

    /// Sets and validates the background gate (`tau_bg <= 0.0` invariant).
    pub fn set_tau_bg(&mut self, tau_bg: f64) -> Result<(), KvError> {
        validate_non_positive_gate(tau_bg)?;
        self.tau_bg = tau_bg;
        Ok(())
    }

    /// Validates all adapter invariants (`tau_bg <= 0.0`, finite `log_tau`, non-positive tier bias if constrained).
    pub fn validate_invariants(&self) -> Result<(), KvError> {
        validate_non_positive_gate(self.tau_bg)?;
        for &lt in &self.log_tau {
            if !lt.is_finite() {
                return Err(KvError::InvalidTau("log_tau must be finite"));
            }
            let tau = f64::from(lt.clamp(-2.0, 2.0)).exp();
            validate_positive_tau(tau)?;
        }
        let tb = self.get_full_tier_bias();
        for hq in 0..self.num_q_heads {
            if tb[hq * 4] != 0.0 {
                return Err(KvError::InvalidTau("Tier-0 bias must be pinned to 0.0"));
            }
            if self.constrain_non_positive_tier_bias {
                for tier in 1..4 {
                    if tb[hq * 4 + tier] > 0.0 {
                        return Err(KvError::InvalidTau(
                            "constrained tier bias must be <= 0.0",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Returns `[num_q_heads, 4]` tier biases with Tier 0 strictly pinned to `0.0`.
    pub fn get_full_tier_bias(&self) -> Vec<f64> {
        let mut out = vec![0.0f64; self.num_q_heads * 4];
        for hq in 0..self.num_q_heads {
            out[hq * 4] = 0.0;
            for t in 0..3 {
                let raw = f64::from(self.delta_tier_123[hq * 3 + t]);
                out[hq * 4 + 1 + t] = if self.constrain_non_positive_tier_bias {
                    -softplus(raw)
                } else {
                    raw
                };
            }
        }
        out
    }

    /// Computes KV-aware salience logits `[num_kv_heads, block_size]` (`adapter.py:169-202`).
    pub fn compute_salience_logits(
        &self,
        k_centered: &[f64],
        v_centered: Option<&[f64]>,
        block_size: usize,
    ) -> Result<Vec<f64>, KvError> {
        let h_kv = self.num_kv_heads;
        let d = self.spec.head_dim;
        if block_size == 0 {
            return Err(KvError::InvalidParameter("block_size must be > 0"));
        }
        if k_centered.len() != h_kv * block_size * d {
            return Err(KvError::ShapeMismatch(
                "k_centered length != num_kv_heads * block_size * head_dim",
            ));
        }
        if let Some(vc) = v_centered {
            if vc.len() != h_kv * block_size * d {
                return Err(KvError::ShapeMismatch(
                    "v_centered length != num_kv_heads * block_size * head_dim",
                ));
            }
        }

        let mut logits = vec![0.0f64; h_kv * block_size];
        for h in 0..h_kv {
            let tau_h = f64::from(self.log_tau[h].clamp(-2.0, 2.0)).exp();
            validate_positive_tau(tau_h)?;

            let kw = f64::from(self.key_contrast_sal_weight[h]);
            let vw = f64::from(self.val_res_sal_weight[h]);
            let base = h * block_size * d;

            let mut k_mean = vec![0.0f64; d];
            if kw != 0.0 {
                for t in 0..block_size {
                    for j in 0..d {
                        k_mean[j] += k_centered[base + t * d + j];
                    }
                }
                for m in &mut k_mean {
                    *m /= block_size as f64;
                }
            }
            let mut v_mean = vec![0.0f64; d];
            if vw != 0.0 {
                if let Some(vc) = v_centered {
                    for t in 0..block_size {
                        for j in 0..d {
                            v_mean[j] += vc[base + t * d + j];
                        }
                    }
                    for m in &mut v_mean {
                        *m /= block_size as f64;
                    }
                }
            }

            let mut k_contrast = vec![0.0f64; block_size];
            let mut v_res = vec![0.0f64; block_size];
            let mut kc_sum = 0.0f64;
            let mut vr_sum = 0.0f64;
            if kw != 0.0 {
                for t in 0..block_size {
                    let mut sq = 0.0f64;
                    for j in 0..d {
                        let diff = k_centered[base + t * d + j] - k_mean[j];
                        sq += diff * diff;
                    }
                    let nrm = sq.sqrt();
                    k_contrast[t] = nrm;
                    kc_sum += nrm;
                }
            }
            if vw != 0.0 {
                if let Some(vc) = v_centered {
                    for t in 0..block_size {
                        let mut sq = 0.0f64;
                        for j in 0..d {
                            let diff = vc[base + t * d + j] - v_mean[j];
                            sq += diff * diff;
                        }
                        let nrm = sq.sqrt();
                        v_res[t] = nrm;
                        vr_sum += nrm;
                    }
                }
            }
            let kc_denom = (kc_sum / (block_size as f64)).max(1e-6);
            let vr_denom = (vr_sum / (block_size as f64)).max(1e-6);

            for t in 0..block_size {
                let k_tok = &k_centered[base + t * d..base + (t + 1) * d];
                let norm_sal = k_tok.iter().map(|&x| x * x).sum::<f64>().sqrt();
                let hid: Vec<f64> = self
                    .salience_in
                    .forward(k_tok)?
                    .into_iter()
                    .map(silu)
                    .collect();
                let learned = self.salience_out.forward(&hid)?[0];
                let mut raw = norm_sal + learned;
                if kw != 0.0 {
                    raw += kw * (k_contrast[t] / kc_denom);
                }
                if vw != 0.0 && v_centered.is_some() {
                    raw += vw * (v_res[t] / vr_denom);
                }
                logits[h * block_size + t] = raw / tau_h;
            }
        }

        Ok(logits)
    }

    /// Compresses a single block `[num_kv_heads, block_size, head_dim]` (`B = 1`, D13) into
    /// exact Post-RoPE convex Dual-Slot or 1-slot representation (`adapter.py:204-288`) plus D7 `E`.
    pub fn compress_block(
        &self,
        keys_pre: &[f64],
        values: &[f64],
        positions: &[u64],
        block_id: usize,
        dual_slot: bool,
    ) -> Result<CompressedBlock, KvError> {
        self.validate_invariants()?;
        let c_b = positions.len();
        let h_kv = self.num_kv_heads;
        let d = self.spec.head_dim;
        let m_pairs = self.spec.num_pairs();
        if c_b == 0 {
            return Err(KvError::InvalidParameter("positions must be non-empty"));
        }
        if keys_pre.len() != h_kv * c_b * d || values.len() != h_kv * c_b * d {
            return Err(KvError::ShapeMismatch(
                "keys_pre/values length != num_kv_heads * block_size * head_dim",
            ));
        }

        let pos_f: Vec<f64> = positions.iter().map(|&p| p as f64).collect();
        let center = pos_f.iter().copied().sum::<f64>() / (c_b as f64);

        let mut k_centered = vec![0.0f64; h_kv * c_b * d];
        let mut v_centered = vec![0.0f64; h_kv * c_b * d];
        for h in 0..h_kv {
            for t in 0..c_b {
                let off = (h * c_b + t) * d;
                for j in 0..d {
                    k_centered[off + j] = keys_pre[off + j] - self.mu_k[h * d + j];
                    v_centered[off + j] = values[off + j] - self.mu_v[h * d + j];
                }
            }
        }

        let use_dual = dual_slot && c_b >= 2;
        let sal_logits = if use_dual {
            Some(self.compute_salience_logits(&k_centered, Some(&v_centered), c_b)?)
        } else {
            None
        };

        let mut k1_rel = Vec::with_capacity(h_kv * d);
        let mut v1 = Vec::with_capacity(h_kv * d);
        let mut psi1_cos = Vec::with_capacity(h_kv * m_pairs);
        let mut psi1_sin = Vec::with_capacity(h_kv * m_pairs);
        let mut m1 = Vec::with_capacity(h_kv);
        let mut e1_eff = Vec::with_capacity(h_kv * d);

        let mut k2_rel = if use_dual { Some(Vec::with_capacity(h_kv * d)) } else { None };
        let mut v2 = if use_dual { Some(Vec::with_capacity(h_kv * d)) } else { None };
        let mut psi2_cos = if use_dual { Some(Vec::with_capacity(h_kv * m_pairs)) } else { None };
        let mut psi2_sin = if use_dual { Some(Vec::with_capacity(h_kv * m_pairs)) } else { None };
        let mut m2 = if use_dual { Some(Vec::with_capacity(h_kv)) } else { None };
        let mut e2_eff = if use_dual { Some(Vec::with_capacity(h_kv * d)) } else { None };

        for h in 0..h_kv {
            let k_h = &keys_pre[h * c_b * d..(h + 1) * c_b * d];
            let vc_h = &v_centered[h * c_b * d..(h + 1) * c_b * d];
            let mu_k_h = &self.mu_k[h * d..(h + 1) * d];
            let mu_v_h = &self.mu_v[h * d..(h + 1) * d];
            let res_scale = f64::from(self.val_res_scale[h]);

            let refine_val = |w: &[f64]| -> Result<Vec<f64>, KvError> {
                let mut v_c = vec![0.0f64; d];
                for (t, &wt) in w.iter().enumerate() {
                    for j in 0..d {
                        v_c[j] += wt * vc_h[t * d + j];
                    }
                }
                let mut out_v = vec![0.0f64; d];
                if res_scale != 0.0 {
                    let hid: Vec<f64> = self
                        .val_in
                        .forward(&v_c)?
                        .into_iter()
                        .map(silu)
                        .collect();
                    let delta = self.val_out.forward(&hid)?;
                    for j in 0..d {
                        out_v[j] = v_c[j] + res_scale * delta[j] + mu_v_h[j];
                    }
                } else {
                    for j in 0..d {
                        out_v[j] = v_c[j] + mu_v_h[j];
                    }
                }
                Ok(out_v)
            };

            if !use_dual {
                let w_u = vec![1.0 / (c_b as f64); c_b];
                let c1 = compress_key_convex_post_rope(
                    k_h,
                    &pos_f,
                    &w_u,
                    mu_k_h,
                    &self.spec,
                    Some(center),
                    Some(&self.omega),
                )?;
                let e1 = assemble_effective_post_rope_key(
                    &c1.k_rel,
                    &c1.psi_cos,
                    &c1.psi_sin,
                    mu_k_h,
                    center,
                    &self.spec,
                    Some(&self.omega),
                )?;
                k1_rel.extend_from_slice(&c1.k_rel);
                psi1_cos.extend_from_slice(&c1.psi_cos);
                psi1_sin.extend_from_slice(&c1.psi_sin);
                e1_eff.extend_from_slice(&e1);
                m1.push(c_b as f64);
                v1.extend_from_slice(&refine_val(&w_u)?);
            } else {
                let sal_h = &sal_logits.as_ref().unwrap()[h * c_b..(h + 1) * c_b];
                let dsw = compute_dual_slot_weights(sal_h, 1.0)?;
                let c1 = compress_key_convex_post_rope(
                    k_h,
                    &pos_f,
                    &dsw.p1,
                    mu_k_h,
                    &self.spec,
                    Some(center),
                    Some(&self.omega),
                )?;
                let c2 = compress_key_convex_post_rope(
                    k_h,
                    &pos_f,
                    &dsw.p2,
                    mu_k_h,
                    &self.spec,
                    Some(center),
                    Some(&self.omega),
                )?;
                let e1 = assemble_effective_post_rope_key(
                    &c1.k_rel,
                    &c1.psi_cos,
                    &c1.psi_sin,
                    mu_k_h,
                    center,
                    &self.spec,
                    Some(&self.omega),
                )?;
                let e2 = assemble_effective_post_rope_key(
                    &c2.k_rel,
                    &c2.psi_cos,
                    &c2.psi_sin,
                    mu_k_h,
                    center,
                    &self.spec,
                    Some(&self.omega),
                )?;

                k1_rel.extend_from_slice(&c1.k_rel);
                psi1_cos.extend_from_slice(&c1.psi_cos);
                psi1_sin.extend_from_slice(&c1.psi_sin);
                e1_eff.extend_from_slice(&e1);
                m1.push(dsw.m1);
                v1.extend_from_slice(&refine_val(&dsw.p1)?);

                k2_rel.as_mut().unwrap().extend_from_slice(&c2.k_rel);
                psi2_cos.as_mut().unwrap().extend_from_slice(&c2.psi_cos);
                psi2_sin.as_mut().unwrap().extend_from_slice(&c2.psi_sin);
                e2_eff.as_mut().unwrap().extend_from_slice(&e2);
                m2.as_mut().unwrap().push(dsw.m2);
                v2.as_mut().unwrap().extend_from_slice(&refine_val(&dsw.p2)?);
            }
        }

        Ok(CompressedBlock {
            block_id,
            start_pos: positions[0],
            end_pos: positions[c_b - 1],
            block_size: c_b,
            p_bar: center,
            dual_slot: use_dual,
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
        })
    }

    /// Serializes this adapter into a deterministic little-endian binary payload.
    pub fn to_bytes(&self) -> Result<Vec<u8>, KvError> {
        self.validate_invariants()?;
        let mut out = Vec::new();
        out.extend_from_slice(ADAPTER_MAGIC);
        out.extend_from_slice(&(self.layer_id as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_q_heads as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_kv_heads as u32).to_le_bytes());
        out.extend_from_slice(&(self.spec.head_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.spec.rotary_dim as u32).to_le_bytes());
        out.extend_from_slice(&self.spec.rope_theta.to_le_bytes());
        out.extend_from_slice(&(self.salience_in.out_features as u32).to_le_bytes());
        out.push(u8::from(self.constrain_non_positive_tier_bias));
        out.extend_from_slice(&self.tau_bg.to_le_bytes());

        let write_f64_slice = |dst: &mut Vec<u8>, xs: &[f64]| {
            for &x in xs {
                dst.extend_from_slice(&x.to_le_bytes());
            }
        };
        let write_f32_slice = |dst: &mut Vec<u8>, xs: &[f32]| {
            for &x in xs {
                dst.extend_from_slice(&x.to_le_bytes());
            }
        };
        write_f64_slice(&mut out, &self.mu_k);
        write_f64_slice(&mut out, &self.mu_v);
        write_f32_slice(&mut out, &self.salience_in.weight);
        write_f32_slice(&mut out, &self.salience_in.bias);
        write_f32_slice(&mut out, &self.salience_out.weight);
        write_f32_slice(&mut out, &self.salience_out.bias);
        write_f32_slice(&mut out, &self.log_tau);
        write_f32_slice(&mut out, &self.val_res_sal_weight);
        write_f32_slice(&mut out, &self.key_contrast_sal_weight);
        write_f32_slice(&mut out, &self.val_in.weight);
        write_f32_slice(&mut out, &self.val_in.bias);
        write_f32_slice(&mut out, &self.val_out.weight);
        write_f32_slice(&mut out, &self.val_out.bias);
        write_f32_slice(&mut out, &self.val_res_scale);
        write_f32_slice(&mut out, &self.delta_tier_123);
        Ok(out)
    }

    /// Deserializes and validates a [`PhotonLayerAdapter`] from [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, KvError> {
        if bytes.len() < 49 || &bytes[0..8] != ADAPTER_MAGIC {
            return Err(KvError::InvalidAdapter(
                "bad adapter magic or truncated header",
            ));
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
        };
        let read_f64 = |off: usize| -> f64 {
            f64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
        };
        let layer_id = read_u32(8) as usize;
        let num_q_heads = read_u32(12) as usize;
        let num_kv_heads = read_u32(16) as usize;
        let head_dim = read_u32(20) as usize;
        let rotary_dim = read_u32(24) as usize;
        let rope_theta = read_f64(28);
        let bottleneck_dim = read_u32(36) as usize;
        let constrain = bytes[40] != 0;
        let tau_bg = read_f64(41);

        let spec = RoPESpec::new(head_dim, rotary_dim, rope_theta)?;
        let mut adp = Self::new(layer_id, num_q_heads, num_kv_heads, spec, bottleneck_dim)?;
        adp.constrain_non_positive_tier_bias = constrain;
        adp.set_tau_bg(tau_bg)?;

        let mut off = 49usize;
        let read_f64_vec = |off: &mut usize, n: usize| -> Result<Vec<f64>, KvError> {
            let need = n.checked_mul(8).ok_or(KvError::Overflow)?;
            if *off + need > bytes.len() {
                return Err(KvError::InvalidAdapter("truncated f64 tensor"));
            }
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(f64::from_le_bytes(bytes[*off..*off + 8].try_into().unwrap()));
                *off += 8;
            }
            Ok(v)
        };
        let read_f32_vec = |off: &mut usize, n: usize| -> Result<Vec<f32>, KvError> {
            let need = n.checked_mul(4).ok_or(KvError::Overflow)?;
            if *off + need > bytes.len() {
                return Err(KvError::InvalidAdapter("truncated f32 tensor"));
            }
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(f32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap()));
                *off += 4;
            }
            Ok(v)
        };

        let hd = num_kv_heads * head_dim;
        adp.mu_k = read_f64_vec(&mut off, hd)?;
        adp.mu_v = read_f64_vec(&mut off, hd)?;
        adp.salience_in.weight = read_f32_vec(&mut off, bottleneck_dim * head_dim)?;
        adp.salience_in.bias = read_f32_vec(&mut off, bottleneck_dim)?;
        adp.salience_out.weight = read_f32_vec(&mut off, bottleneck_dim)?;
        adp.salience_out.bias = read_f32_vec(&mut off, 1)?;
        adp.log_tau = read_f32_vec(&mut off, num_kv_heads)?;
        adp.val_res_sal_weight = read_f32_vec(&mut off, num_kv_heads)?;
        adp.key_contrast_sal_weight = read_f32_vec(&mut off, num_kv_heads)?;
        adp.val_in.weight = read_f32_vec(&mut off, bottleneck_dim * head_dim)?;
        adp.val_in.bias = read_f32_vec(&mut off, bottleneck_dim)?;
        adp.val_out.weight = read_f32_vec(&mut off, head_dim * bottleneck_dim)?;
        adp.val_out.bias = read_f32_vec(&mut off, head_dim)?;
        adp.val_res_scale = read_f32_vec(&mut off, num_kv_heads)?;
        adp.delta_tier_123 = read_f32_vec(&mut off, num_q_heads * 3)?;

        if off != bytes.len() {
            return Err(KvError::InvalidAdapter("trailing bytes in adapter binary"));
        }
        adp.validate_invariants()?;
        Ok(adp)
    }

    /// Loads named FP32 tensors from a raw Safetensors buffer (zero external crates).
    ///
    /// Supports loading `mu_k`, `mu_v`, `log_tau`, `delta_tier_123`, `val_res_scale`,
    /// `val_res_sal_weight`, and `key_contrast_sal_weight` keyed either directly or prefixed with
    /// `layers.<layer_id>.`.
    pub fn load_from_safetensors_bytes(&mut self, bytes: &[u8]) -> Result<usize, KvError> {
        let tensors = parse_safetensors_f32(bytes)?;
        let prefix = format!("layers.{}.", self.layer_id);
        let mut loaded = 0usize;

        let find = |name: &str| -> Option<&Vec<f32>> {
            tensors
                .get(&format!("{prefix}{name}"))
                .or_else(|| tensors.get(name))
        };

        if let Some(t) = find("mu_k") {
            if t.len() != self.mu_k.len() {
                return Err(KvError::ShapeMismatch("safetensors mu_k length mismatch"));
            }
            self.mu_k = t.iter().map(|&x| f64::from(x)).collect();
            loaded += 1;
        }
        if let Some(t) = find("mu_v") {
            if t.len() != self.mu_v.len() {
                return Err(KvError::ShapeMismatch("safetensors mu_v length mismatch"));
            }
            self.mu_v = t.iter().map(|&x| f64::from(x)).collect();
            loaded += 1;
        }
        if let Some(t) = find("log_tau") {
            if t.len() != self.log_tau.len() {
                return Err(KvError::ShapeMismatch("safetensors log_tau length mismatch"));
            }
            self.log_tau.clone_from(t);
            loaded += 1;
        }
        if let Some(t) = find("val_res_sal_weight") {
            if t.len() != self.val_res_sal_weight.len() {
                return Err(KvError::ShapeMismatch(
                    "safetensors val_res_sal_weight length mismatch",
                ));
            }
            self.val_res_sal_weight.clone_from(t);
            loaded += 1;
        }
        if let Some(t) = find("key_contrast_sal_weight") {
            if t.len() != self.key_contrast_sal_weight.len() {
                return Err(KvError::ShapeMismatch(
                    "safetensors key_contrast_sal_weight length mismatch",
                ));
            }
            self.key_contrast_sal_weight.clone_from(t);
            loaded += 1;
        }
        if let Some(t) = find("val_res_scale") {
            if t.len() != self.val_res_scale.len() {
                return Err(KvError::ShapeMismatch(
                    "safetensors val_res_scale length mismatch",
                ));
            }
            self.val_res_scale.clone_from(t);
            loaded += 1;
        }
        if let Some(t) = find("delta_tier_123") {
            if t.len() != self.delta_tier_123.len() {
                return Err(KvError::ShapeMismatch(
                    "safetensors delta_tier_123 length mismatch",
                ));
            }
            self.delta_tier_123.clone_from(t);
            loaded += 1;
        }

        self.validate_invariants()?;
        Ok(loaded)
    }
}

/// Minimal zero-dependency parser for Safetensors FP32 (`"dtype": "F32"`) payloads.
pub fn parse_safetensors_f32(bytes: &[u8]) -> Result<BTreeMap<String, Vec<f32>>, KvError> {
    if bytes.len() < 8 {
        return Err(KvError::InvalidAdapter("safetensors shorter than 8 bytes"));
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let data_start = 8usize
        .checked_add(header_len)
        .ok_or(KvError::InvalidAdapter("safetensors header length overflow"))?;
    if data_start > bytes.len() {
        return Err(KvError::InvalidAdapter("safetensors header exceeds buffer"));
    }
    let header = std::str::from_utf8(&bytes[8..data_start])
        .map_err(|_| KvError::InvalidAdapter("safetensors header is not valid UTF-8"))?;
    let data = &bytes[data_start..];

    let mut out = BTreeMap::new();
    let hb = header.as_bytes();
    let mut pos = 0usize;

    let skip_ws = |p: &mut usize| {
        while *p < hb.len() && matches!(hb[*p], b' ' | b'\t' | b'\r' | b'\n') {
            *p += 1;
        }
    };
    let parse_str = |p: &mut usize| -> Result<String, KvError> {
        skip_ws(p);
        if *p >= hb.len() || hb[*p] != b'"' {
            return Err(KvError::InvalidAdapter("expected string in safetensors header"));
        }
        *p += 1;
        let mut s = String::new();
        while *p < hb.len() {
            let c = hb[*p];
            *p += 1;
            if c == b'"' {
                return Ok(s);
            }
            if c == b'\\' && *p < hb.len() {
                let esc = hb[*p];
                *p += 1;
                s.push(esc as char);
            } else {
                s.push(c as char);
            }
        }
        Err(KvError::InvalidAdapter("unterminated string in safetensors header"))
    };

    skip_ws(&mut pos);
    if pos >= hb.len() || hb[pos] != b'{' {
        return Err(KvError::InvalidAdapter("safetensors header must start with '{'"));
    }
    pos += 1;

    loop {
        skip_ws(&mut pos);
        if pos >= hb.len() {
            return Err(KvError::InvalidAdapter("unexpected EOF in safetensors header"));
        }
        if hb[pos] == b'}' {
            break;
        }
        let name = parse_str(&mut pos)?;
        skip_ws(&mut pos);
        if pos >= hb.len() || hb[pos] != b':' {
            return Err(KvError::InvalidAdapter("expected ':' in safetensors header"));
        }
        pos += 1;
        skip_ws(&mut pos);
        if pos >= hb.len() || hb[pos] != b'{' {
            return Err(KvError::InvalidAdapter("expected tensor object in safetensors header"));
        }
        // Extract balanced `{...}` object body
        let obj_start = pos;
        let mut depth = 0usize;
        let mut in_str = false;
        while pos < hb.len() {
            let c = hb[pos];
            pos += 1;
            if in_str {
                if c == b'\\' && pos < hb.len() {
                    pos += 1;
                } else if c == b'"' {
                    in_str = false;
                }
            } else if c == b'"' {
                in_str = true;
            } else if c == b'{' {
                depth += 1;
            } else if c == b'}' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
        }
        let obj_str = &header[obj_start..pos];

        if name != "__metadata__" {
            let is_f32 = obj_str.contains("\"F32\"");
            if let Some(off_pos) = obj_str.find("\"data_offsets\"") {
                if let Some(lb) = obj_str[off_pos..].find('[') {
                    if let Some(rb) = obj_str[off_pos + lb..].find(']') {
                        let inner = &obj_str[off_pos + lb + 1..off_pos + lb + rb];
                        let parts: Vec<&str> = inner.split(',').collect();
                        if parts.len() == 2 && is_f32 {
                            let s0: usize = parts[0]
                                .trim()
                                .parse()
                                .map_err(|_| KvError::InvalidAdapter("bad start offset"))?;
                            let s1: usize = parts[1]
                                .trim()
                                .parse()
                                .map_err(|_| KvError::InvalidAdapter("bad end offset"))?;
                            if s1 < s0 || s1 > data.len() || !(s1 - s0).is_multiple_of(4) {
                                return Err(KvError::InvalidAdapter("invalid F32 data_offsets"));
                            }
                            let mut vals = Vec::with_capacity((s1 - s0) / 4);
                            for chunk in data[s0..s1].chunks_exact(4) {
                                vals.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                            }
                            out.insert(name, vals);
                        }
                    }
                }
            }
        }

        skip_ws(&mut pos);
        if pos < hb.len() && hb[pos] == b',' {
            pos += 1;
        }
    }

    Ok(out)
}

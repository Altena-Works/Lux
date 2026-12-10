//! PHOTON v0.9 Associative Semigroup Block Summaries (`Lux.Spec.PhotonSemigroup`,
//! `torch_core/photon_semigroup_kv.py`).
//!
//! Implements:
//! - Chan's parallel variance associative monoid (`V09-SG-13`): `build`, `merge` (with partial
//!   remainder parent `ceil(n_c / G)`).
//! - Dual-Slot (`C -> 2`) peak isolation + exact fold-back (`V09-SG-14`).
//! - 2nd-order Cumulant / Bessel-I0 attention logit (`V09-SG-15`):
//!   `ell_B(q) = (q · mu_B) / sqrt(d) + ln(n_eff) + clip((1/(2d)) sum_j q_j^2 var_{B,j}, 0, c_max) + tau_bg`.
//! - Tiled online softmax accumulator (`V09-SG-16`).

use crate::float_bits::round_to_bf16;
use crate::upper_bound::{DigestPrecision, UpperBoundPageDigest};
use crate::MathError;

/// Storage precision for `PhotonBlockSummary` moments and AABB bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SummaryPrecision {
    F32,
    Bf16,
}

#[inline]
fn cast_precision(x: f32, prec: SummaryPrecision) -> f32 {
    match prec {
        SummaryPrecision::F32 => x,
        SummaryPrecision::Bf16 => round_to_bf16(x),
    }
}

/// Single-block Chan parallel variance monoid element (`V09-SG-13`).
#[derive(Clone, Debug, PartialEq)]
pub struct BlockMoments {
    pub n: f64,
    pub mu_k: Vec<f64>,
    pub var_k: Vec<f64>,
    pub k_min: Vec<f64>,
    pub k_max: Vec<f64>,
    pub mean_v: Vec<f64>,
}

impl BlockMoments {
    /// Builds exact moments from a non-empty block of `(keys, values)` `[C, D]`.
    pub fn build(keys: &[f64], values: &[f64], block_size: usize, head_dim: usize) -> Result<Self, MathError> {
        if block_size == 0 || head_dim == 0 {
            return Err(MathError::InvalidParameter("block_size and head_dim must be > 0"));
        }
        if keys.len() != block_size * head_dim || values.len() != block_size * head_dim {
            return Err(MathError::ShapeMismatch("keys/values length != block_size * head_dim"));
        }
        let n = block_size as f64;
        let mut mu_k = vec![0.0f64; head_dim];
        let mut mean_v = vec![0.0f64; head_dim];
        let mut k_min = vec![f64::INFINITY; head_dim];
        let mut k_max = vec![f64::NEG_INFINITY; head_dim];

        for t in 0..block_size {
            let base = t * head_dim;
            for j in 0..head_dim {
                let kv = keys[base + j];
                mu_k[j] += kv;
                mean_v[j] += values[base + j];
                if kv < k_min[j] {
                    k_min[j] = kv;
                }
                if kv > k_max[j] {
                    k_max[j] = kv;
                }
            }
        }
        for j in 0..head_dim {
            mu_k[j] /= n;
            mean_v[j] /= n;
        }
        let mut var_k = vec![0.0f64; head_dim];
        for t in 0..block_size {
            let base = t * head_dim;
            for j in 0..head_dim {
                let diff = keys[base + j] - mu_k[j];
                var_k[j] += diff * diff;
            }
        }
        for v in &mut var_k {
            *v = (*v / n).max(0.0);
        }
        Ok(Self {
            n,
            mu_k,
            var_k,
            k_min,
            k_max,
            mean_v,
        })
    }

    /// Associative, commutative Chan parallel variance merge of two `BlockMoments` (`V09-SG-13`).
    pub fn merge(&self, other: &Self) -> Result<Self, MathError> {
        let d = self.mu_k.len();
        if other.mu_k.len() != d {
            return Err(MathError::ShapeMismatch("BlockMoments head_dim mismatch"));
        }
        let n_p = self.n + other.n;
        if !(n_p > 0.0 && n_p.is_finite()) {
            return Err(MathError::InvalidParameter("combined token count must be positive"));
        }
        let wa = self.n / n_p;
        let wb = other.n / n_p;
        let mut mu_k = vec![0.0f64; d];
        let mut var_k = vec![0.0f64; d];
        let mut mean_v = vec![0.0f64; d];
        let mut k_min = vec![0.0f64; d];
        let mut k_max = vec![0.0f64; d];
        for j in 0..d {
            let mu_p = wa * self.mu_k[j] + wb * other.mu_k[j];
            let da = self.mu_k[j] - mu_p;
            let db = other.mu_k[j] - mu_p;
            mu_k[j] = mu_p;
            var_k[j] = (wa * (self.var_k[j] + da * da) + wb * (other.var_k[j] + db * db)).max(0.0);
            mean_v[j] = wa * self.mean_v[j] + wb * other.mean_v[j];
            k_min[j] = self.k_min[j].min(other.k_min[j]);
            k_max[j] = self.k_max[j].max(other.k_max[j]);
        }
        Ok(Self {
            n: n_p,
            mu_k,
            var_k,
            k_min,
            k_max,
            mean_v,
        })
    }
}

/// Associative Semigroup summary of `N_b` blocks across `(B, H_kv, N_b, D)`
/// (`torch_core/photon_semigroup_kv.py:40-70`).
#[derive(Clone, Debug, PartialEq)]
pub struct PhotonBlockSummary {
    pub batch_size: usize,
    pub num_kv_heads: usize,
    pub num_blocks: usize,
    pub head_dim: usize,
    pub precision: SummaryPrecision,
    /// Per-block token counts `[N_b]`.
    pub n: Vec<f32>,
    /// Mean post-RoPE key (or residual mean when dual_slot) `[B, H_kv, N_b, D]`.
    pub mu_k: Vec<f32>,
    /// Diagonal variance (Chan parallel variance) `[B, H_kv, N_b, D]`.
    pub var_k: Vec<f32>,
    /// AABB lower bound over ALL tokens in block `[B, H_kv, N_b, D]`.
    pub k_min: Vec<f32>,
    /// AABB upper bound over ALL tokens in block `[B, H_kv, N_b, D]`.
    pub k_max: Vec<f32>,
    /// Mean value (or residual mean when dual_slot) `[B, H_kv, N_b, D]`.
    pub mean_v: Vec<f32>,
    /// Optional dual-slot peak key `[B, H_kv, N_b, D]`.
    pub k_peak: Option<Vec<f32>>,
    /// Optional dual-slot peak value `[B, H_kv, N_b, D]`.
    pub v_peak: Option<Vec<f32>>,
}

impl PhotonBlockSummary {
    #[inline]
    pub fn is_dual_slot(&self) -> bool {
        self.k_peak.is_some() && self.v_peak.is_some()
    }

    /// Exports the AABB bounds as an [`UpperBoundPageDigest`] (`photon_semigroup_kv.py:62-63`).
    pub fn as_aabb_digest(&self) -> UpperBoundPageDigest {
        UpperBoundPageDigest {
            batch_size: self.batch_size,
            num_kv_heads: self.num_kv_heads,
            num_pages: self.num_blocks,
            head_dim: self.head_dim,
            precision: match self.precision {
                SummaryPrecision::F32 => DigestPrecision::F32,
                SummaryPrecision::Bf16 => DigestPrecision::Bf16,
            },
            k_min: self.k_min.clone(),
            k_max: self.k_max.clone(),
            center: None,
            radius: None,
        }
    }

    /// Approximate serialized byte footprint matching `PhotonBlockSummary.nbytes()`.
    pub fn nbytes(&self) -> usize {
        let elem = match self.precision {
            SummaryPrecision::F32 => 4,
            SummaryPrecision::Bf16 => 2,
        };
        let mut tot = self.n.len() * 4
            + (self.mu_k.len()
                + self.var_k.len()
                + self.k_min.len()
                + self.k_max.len()
                + self.mean_v.len())
                * elem;
        if let Some(kp) = &self.k_peak {
            tot += kp.len() * elem;
        }
        if let Some(vp) = &self.v_peak {
            tot += vp.len() * elem;
        }
        tot
    }
}

/// Builds a [`PhotonBlockSummary`] from `k_blocks` and `v_blocks` of flat shape
/// `[B, H_kv, N_b, C, D]` (`torch_core/photon_semigroup_kv.py:74-144`).
#[allow(clippy::too_many_arguments)]
pub fn build_photon_block_summary(
    k_blocks: &[f32],
    v_blocks: &[f32],
    batch_size: usize,
    num_kv_heads: usize,
    num_blocks: usize,
    block_size: usize,
    head_dim: usize,
    dual_slot: bool,
    precision: SummaryPrecision,
) -> Result<PhotonBlockSummary, MathError> {
    if block_size == 0 || head_dim == 0 {
        return Err(MathError::InvalidParameter("block_size and head_dim must be > 0"));
    }
    let expected = batch_size * num_kv_heads * num_blocks * block_size * head_dim;
    if k_blocks.len() != expected || v_blocks.len() != expected {
        return Err(MathError::ShapeMismatch(
            "k_blocks/v_blocks length != B * H_kv * N_b * C * D",
        ));
    }

    let out_len = batch_size * num_kv_heads * num_blocks * head_dim;
    let use_dual = dual_slot && block_size >= 2;
    let n = vec![block_size as f32; num_blocks];
    let mut mu_k = vec![0.0f32; out_len];
    let mut var_k = vec![0.0f32; out_len];
    let mut k_min = vec![0.0f32; out_len];
    let mut k_max = vec![0.0f32; out_len];
    let mut mean_v = vec![0.0f32; out_len];
    let mut k_peak = if use_dual {
        Some(vec![0.0f32; out_len])
    } else {
        None
    };
    let mut v_peak = if use_dual {
        Some(vec![0.0f32; out_len])
    } else {
        None
    };

    let c_f = block_size as f32;
    let c_res_f = (block_size.saturating_sub(1)) as f32;
    let n_groups = batch_size * num_kv_heads * num_blocks;

    let mut sum_k = vec![0.0f32; head_dim];
    let mut sum_v = vec![0.0f32; head_dim];
    let mut mu_all = vec![0.0f32; head_dim];
    let mut mu_res = vec![0.0f32; head_dim];

    for g in 0..n_groups {
        let in_base = g * block_size * head_dim;
        let out_base = g * head_dim;

        // 1. AABB min/max and sums over all C tokens
        for j in 0..head_dim {
            sum_k[j] = 0.0;
            sum_v[j] = 0.0;
            let first = k_blocks[in_base + j];
            k_min[out_base + j] = first;
            k_max[out_base + j] = first;
        }
        for t in 0..block_size {
            let tb = in_base + t * head_dim;
            for j in 0..head_dim {
                let kv = k_blocks[tb + j];
                sum_k[j] += kv;
                sum_v[j] += v_blocks[tb + j];
                if kv < k_min[out_base + j] {
                    k_min[out_base + j] = kv;
                }
                if kv > k_max[out_base + j] {
                    k_max[out_base + j] = kv;
                }
            }
        }
        if precision == SummaryPrecision::Bf16 {
            for j in 0..head_dim {
                let km = k_min[out_base + j];
                let kx = k_max[out_base + j];
                let eps_cast = km.abs().max(kx.abs()) * (1.0f32 / 128.0) + 1e-4;
                k_min[out_base + j] = round_to_bf16(km - eps_cast);
                k_max[out_base + j] = round_to_bf16(kx + eps_cast);
            }
        }
        for j in 0..head_dim {
            mu_all[j] = sum_k[j] / c_f;
        }

        if !use_dual {
            for j in 0..head_dim {
                let mut sq = 0.0f32;
                for t in 0..block_size {
                    let diff = k_blocks[in_base + t * head_dim + j] - mu_all[j];
                    sq += diff * diff;
                }
                mu_k[out_base + j] = cast_precision(mu_all[j], precision);
                var_k[out_base + j] = cast_precision((sq / c_f).max(0.0), precision);
                mean_v[out_base + j] = cast_precision(sum_v[j] / c_f, precision);
            }
        } else {
            // Dual-slot peak = first argmax of ||k_t - mu_all||^2 (D12).
            let mut best_t = 0usize;
            let mut best_dev = f32::NEG_INFINITY;
            for t in 0..block_size {
                let tb = in_base + t * head_dim;
                let mut dev = 0.0f32;
                for j in 0..head_dim {
                    let diff = k_blocks[tb + j] - mu_all[j];
                    dev += diff * diff;
                }
                if dev > best_dev {
                    best_dev = dev;
                    best_t = t;
                }
            }
            let pk_base = in_base + best_t * head_dim;
            let kp_slice = k_peak.as_mut().expect("dual_slot k_peak allocated");
            let vp_slice = v_peak.as_mut().expect("dual_slot v_peak allocated");

            for j in 0..head_dim {
                let kpj = k_blocks[pk_base + j];
                let vpj = v_blocks[pk_base + j];
                kp_slice[out_base + j] = cast_precision(kpj, precision);
                vp_slice[out_base + j] = cast_precision(vpj, precision);
                mu_res[j] = (sum_k[j] - kpj) / c_res_f;
                mu_k[out_base + j] = cast_precision(mu_res[j], precision);
                mean_v[out_base + j] = cast_precision((sum_v[j] - vpj) / c_res_f, precision);
            }
            for j in 0..head_dim {
                let mut diff_sq_all = 0.0f32;
                for t in 0..block_size {
                    let diff = k_blocks[in_base + t * head_dim + j] - mu_res[j];
                    diff_sq_all += diff * diff;
                }
                let dp = k_blocks[pk_base + j] - mu_res[j];
                let vr = ((diff_sq_all - dp * dp) / c_res_f).max(0.0);
                var_k[out_base + j] = cast_precision(vr, precision);
            }
        }
    }

    Ok(PhotonBlockSummary {
        batch_size,
        num_kv_heads,
        num_blocks,
        head_dim,
        precision,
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

/// Full-block moments `(mu_full, var_full, v_full)` obtained by folding back a dual-slot summary.
pub type FoldedMoments = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Folds a dual-slot child summary `(1 peak + (C-1) residual)` back into full-block
/// `(mu_full, var_full, v_full)` moments (`V09-SG-14`, `photon_semigroup_kv.py:166-179`).
pub fn fold_back_dual_slot_moments(child: &PhotonBlockSummary) -> Result<FoldedMoments, MathError> {
    if !child.is_dual_slot() {
        return Ok((child.mu_k.clone(), child.var_k.clone(), child.mean_v.clone()));
    }
    let kp = child.k_peak.as_ref().expect("k_peak present");
    let vp = child.v_peak.as_ref().expect("v_peak present");
    let total = child.mu_k.len();
    let mut mu_full = vec![0.0f32; total];
    let mut var_full = vec![0.0f32; total];
    let mut v_full = vec![0.0f32; total];

    let d = child.head_dim;
    let n_c = child.num_blocks;
    let bh = child.batch_size * child.num_kv_heads;
    for h in 0..bh {
        for b in 0..n_c {
            let n_tot = child.n[b];
            let n_res = (n_tot - 1.0).max(1.0);
            let base = (h * n_c + b) * d;
            for j in 0..d {
                let idx = base + j;
                let mr = child.mu_k[idx];
                let vr = child.var_k[idx];
                let kpj = kp[idx];
                let vpj = vp[idx];
                let mv = child.mean_v[idx];
                let mf = (n_res * mr + kpj) / n_tot;
                let vf = (n_res * mv + vpj) / n_tot;
                let d_res = mr - mf;
                let d_pk = kpj - mf;
                let varf = ((n_res * (vr + d_res * d_res) + d_pk * d_pk) / n_tot).max(0.0);
                mu_full[idx] = mf;
                v_full[idx] = vf;
                var_full[idx] = varf;
            }
        }
    }
    Ok((mu_full, var_full, v_full))
}

/// Associative Semigroup parent merge of `group_size` child summaries into `ceil(N_c / group_size)`
/// parent summaries via Chan's parallel variance formula (`photon_semigroup_kv.py:148-228`).
///
/// If `child.num_blocks < group_size`, returns `child.clone()` unchanged (matching v0.9).
pub fn merge_photon_summaries_semigroup(
    child: &PhotonBlockSummary,
    group_size: usize,
) -> Result<PhotonBlockSummary, MathError> {
    if group_size == 0 {
        return Err(MathError::InvalidParameter("group_size must be >= 1"));
    }
    let n_c = child.num_blocks;
    if n_c < group_size {
        return Ok(child.clone());
    }

    let (mu_full, var_full, v_full) = fold_back_dual_slot_moments(child)?;
    let n_parents = n_c.div_ceil(group_size);
    let bh = child.batch_size * child.num_kv_heads;
    let d = child.head_dim;

    let mut p_n = vec![0.0f32; n_parents];
    let mut p_mu = vec![0.0f32; bh * n_parents * d];
    let mut p_var = vec![0.0f32; bh * n_parents * d];
    let mut p_v = vec![0.0f32; bh * n_parents * d];
    let mut p_kmin = vec![0.0f32; bh * n_parents * d];
    let mut p_kmax = vec![0.0f32; bh * n_parents * d];

    for (p, pn_slot) in p_n.iter_mut().enumerate() {
        let c0 = p * group_size;
        let c1 = (c0 + group_size).min(n_c);
        let mut tot_n = 0.0f32;
        for b in c0..c1 {
            tot_n += child.n[b];
        }
        *pn_slot = tot_n;
        let denom = tot_n.max(1e-9);

        for h in 0..bh {
            let p_base = (h * n_parents + p) * d;
            for j in 0..d {
                let mut mu_acc = 0.0f32;
                let mut v_acc = 0.0f32;
                let mut km = f32::INFINITY;
                let mut kx = f32::NEG_INFINITY;
                for b in c0..c1 {
                    let w = child.n[b] / denom;
                    let idx = (h * n_c + b) * d + j;
                    mu_acc += w * mu_full[idx];
                    v_acc += w * v_full[idx];
                    if child.k_min[idx] < km {
                        km = child.k_min[idx];
                    }
                    if child.k_max[idx] > kx {
                        kx = child.k_max[idx];
                    }
                }
                let mut var_acc = 0.0f32;
                for b in c0..c1 {
                    let w = child.n[b] / denom;
                    let idx = (h * n_c + b) * d + j;
                    let diff = mu_full[idx] - mu_acc;
                    var_acc += w * (var_full[idx] + diff * diff);
                }
                p_mu[p_base + j] = cast_precision(mu_acc, child.precision);
                p_var[p_base + j] = cast_precision(var_acc.max(0.0), child.precision);
                p_v[p_base + j] = cast_precision(v_acc, child.precision);
                p_kmin[p_base + j] = km;
                p_kmax[p_base + j] = kx;
            }
        }
    }

    Ok(PhotonBlockSummary {
        batch_size: child.batch_size,
        num_kv_heads: child.num_kv_heads,
        num_blocks: n_parents,
        head_dim: d,
        precision: child.precision,
        n: p_n,
        mu_k: p_mu,
        var_k: p_var,
        k_min: p_kmin,
        k_max: p_kmax,
        mean_v: p_v,
        k_peak: None,
        v_peak: None,
    })
}

/// 2nd-order Cumulant correction `(1 / (2d)) * sum_j q_j^2 * var_j` (`V09-SG-15`).
pub fn cumulant_correction(q: &[f32], var_k: &[f32]) -> Result<f32, MathError> {
    if q.is_empty() || q.len() != var_k.len() {
        return Err(MathError::ShapeMismatch("q and var_k must be non-empty and equal length"));
    }
    let inv_2d = 0.5f32 / (q.len() as f32);
    let mut sum = 0.0f32;
    for (&qj, &vj) in q.iter().zip(var_k.iter()) {
        sum += (qj * qj) * vj;
    }
    Ok(sum * inv_2d)
}

/// 2nd-order Cumulant block attention logit (`V09-SG-15`, `photon_semigroup_kv.py:678-684`):
/// `ell_B(q) = (q · mu_k) / sqrt(d) + clip(cum2(q, var_k), 0, cumulant_clip) + ln(max(n_eff, 1)) + tau_bg`.
pub fn cumulant_block_logit(
    q: &[f32],
    mu_k: &[f32],
    var_k: &[f32],
    n_eff: f32,
    cumulant_clip: f32,
    tau_bg: f32,
) -> Result<f32, MathError> {
    if q.is_empty() || q.len() != mu_k.len() || q.len() != var_k.len() {
        return Err(MathError::ShapeMismatch("q, mu_k, var_k length mismatch"));
    }
    let inv_sqrt_d = 1.0f32 / (q.len() as f32).sqrt();
    let mut dot = 0.0f32;
    for (&qj, &mj) in q.iter().zip(mu_k.iter()) {
        dot += qj * mj;
    }
    let ell_jensen = dot * inv_sqrt_d + n_eff.max(1.0).ln() + tau_bg;
    if cumulant_clip > 0.0 {
        let c2 = cumulant_correction(q, var_k)?.clamp(0.0, cumulant_clip);
        Ok(ell_jensen + c2)
    } else {
        Ok(ell_jensen)
    }
}

/// Deterministic tiled online softmax accumulator (`V09-SG-16`, `photon_semigroup_kv.py:580-604`).
#[derive(Clone, Debug)]
pub struct OnlineSoftmaxAccumulator {
    pub m: f64,
    pub l: f64,
    pub acc: Vec<f64>,
}

impl OnlineSoftmaxAccumulator {
    pub fn new(head_dim: usize) -> Self {
        Self {
            m: f64::NEG_INFINITY,
            l: 0.0,
            acc: vec![0.0; head_dim],
        }
    }

    /// Incorporates a segment of `(scores[K], values[K * D])` into the running online softmax.
    pub fn update_segment(&mut self, scores: &[f64], values: &[f64]) -> Result<(), MathError> {
        let k = scores.len();
        let d = self.acc.len();
        if values.len() != k * d {
            return Err(MathError::ShapeMismatch("values length != scores.len() * head_dim"));
        }
        if k == 0 {
            return Ok(());
        }
        let t_max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !t_max.is_finite() {
            return Ok(());
        }
        let m_new = self.m.max(t_max);
        let alpha = if self.m.is_finite() {
            (self.m - m_new).exp()
        } else {
            0.0
        };
        self.l *= alpha;
        for a in &mut self.acc {
            *a *= alpha;
        }
        for (i, &score) in scores.iter().enumerate() {
            let p = (score - m_new).exp();
            self.l += p;
            let base = i * d;
            for j in 0..d {
                self.acc[j] += p * values[base + j];
            }
        }
        self.m = m_new;
        Ok(())
    }

    /// Finalizes `acc / l` (returning zeros if `l == 0`).
    pub fn finalize(&self) -> Vec<f64> {
        if self.l == 0.0 {
            return vec![0.0; self.acc.len()];
        }
        self.acc.iter().map(|&a| a / self.l).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chan_parallel_variance_monoid_associativity_and_concat_exactness() {
        let d = 6;
        let k1: Vec<f64> = (0..4 * d).map(|i| (i as f64) * 0.2 - 1.5).collect();
        let v1: Vec<f64> = (0..4 * d).map(|i| (i as f64) * -0.1 + 0.4).collect();
        let k2: Vec<f64> = (0..3 * d).map(|i| (i as f64) * 0.35 + 0.2).collect();
        let v2: Vec<f64> = (0..3 * d).map(|i| (i as f64) * 0.15 - 0.3).collect();
        let k3: Vec<f64> = (0..5 * d).map(|i| ((i * 7 % 13) as f64 - 6.0) * 0.4).collect();
        let v3: Vec<f64> = (0..5 * d).map(|i| ((i * 3 % 11) as f64 - 5.0) * 0.2).collect();

        let s1 = BlockMoments::build(&k1, &v1, 4, d).unwrap();
        let s2 = BlockMoments::build(&k2, &v2, 3, d).unwrap();
        let s3 = BlockMoments::build(&k3, &v3, 5, d).unwrap();

        // Associativity: (s1 merge s2) merge s3 == s1 merge (s2 merge s3)
        let lhs = s1.merge(&s2).unwrap().merge(&s3).unwrap();
        let rhs = s1.merge(&s2.merge(&s3).unwrap()).unwrap();
        assert!((lhs.n - rhs.n).abs() < 1e-12);
        for j in 0..d {
            assert!((lhs.mu_k[j] - rhs.mu_k[j]).abs() < 1e-12);
            assert!((lhs.var_k[j] - rhs.var_k[j]).abs() < 1e-12);
            assert!((lhs.mean_v[j] - rhs.mean_v[j]).abs() < 1e-12);
            assert_eq!(lhs.k_min[j], rhs.k_min[j]);
            assert_eq!(lhs.k_max[j], rhs.k_max[j]);
        }

        // Exactness vs build(concat(1, 2, 3))
        let mut k_all = k1.clone();
        k_all.extend_from_slice(&k2);
        k_all.extend_from_slice(&k3);
        let mut v_all = v1.clone();
        v_all.extend_from_slice(&v2);
        v_all.extend_from_slice(&v3);
        let direct = BlockMoments::build(&k_all, &v_all, 12, d).unwrap();
        for j in 0..d {
            assert!((lhs.mu_k[j] - direct.mu_k[j]).abs() < 1e-12);
            assert!((lhs.var_k[j] - direct.var_k[j]).abs() < 1e-12);
            assert!((lhs.mean_v[j] - direct.mean_v[j]).abs() < 1e-12);
        }
    }

    #[test]
    fn dual_slot_fold_back_matches_single_slot_summary_and_parent_merge() {
        let (bsz, h_kv, n_b, c, d) = (1, 2, 5, 4, 8);
        let k: Vec<f32> = (0..bsz * h_kv * n_b * c * d)
            .map(|i| (((i * 17) % 29) as f32 - 14.0) * 0.25)
            .collect();
        let v: Vec<f32> = (0..bsz * h_kv * n_b * c * d)
            .map(|i| (((i * 11) % 23) as f32 - 11.0) * 0.2)
            .collect();

        let single = build_photon_block_summary(&k, &v, bsz, h_kv, n_b, c, d, false, SummaryPrecision::F32).unwrap();
        let dual = build_photon_block_summary(&k, &v, bsz, h_kv, n_b, c, d, true, SummaryPrecision::F32).unwrap();
        assert!(dual.is_dual_slot());

        // V09-SG-14: folding back dual_slot reproduces single-slot full moments
        let (mu_f, var_f, v_f) = fold_back_dual_slot_moments(&dual).unwrap();
        for i in 0..single.mu_k.len() {
            assert!((mu_f[i] - single.mu_k[i]).abs() < 1e-5);
            assert!((var_f[i] - single.var_k[i]).abs() < 1e-4);
            assert!((v_f[i] - single.mean_v[i]).abs() < 1e-5);
        }

        // Merging with group_size=2 yields ceil(5/2) = 3 parents and matches single-slot parent merge
        let p_single = merge_photon_summaries_semigroup(&single, 2).unwrap();
        let p_dual = merge_photon_summaries_semigroup(&dual, 2).unwrap();
        assert_eq!(p_dual.num_blocks, 3);
        assert_eq!(p_dual.n, vec![8.0, 8.0, 4.0]);
        for i in 0..p_single.mu_k.len() {
            assert!((p_dual.mu_k[i] - p_single.mu_k[i]).abs() < 1e-5);
            assert!((p_dual.var_k[i] - p_single.var_k[i]).abs() < 1e-4);
            assert!((p_dual.mean_v[i] - p_single.mean_v[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn cumulant_logit_bounds_and_online_softmax_exactness() {
        let q = [1.5f32, -0.5, 2.0, -1.0];
        let mu = [0.2f32, 0.3, -0.1, 0.4];
        let var = [0.5f32, 1.2, 0.8, 0.1];
        let c2 = cumulant_correction(&q, &var).unwrap();
        assert!(c2 >= 0.0);
        let ell_j = cumulant_block_logit(&q, &mu, &var, 16.0, 0.0, -0.25).unwrap();
        let ell_c = cumulant_block_logit(&q, &mu, &var, 16.0, 2.0, -0.25).unwrap();
        assert!(ell_c >= ell_j - 1e-6);
        assert!(ell_c <= ell_j + 2.0 + 1e-6);

        // V09-SG-16: OnlineSoftmaxAccumulator across split tiles == one-shot softmax
        let scores = [0.5f64, 2.3, -1.2, 3.1, 0.0, -0.7];
        let d = 3;
        let values: Vec<f64> = (0..scores.len() * d).map(|i| (i as f64) * 0.3 - 2.0).collect();

        let mut acc_one = OnlineSoftmaxAccumulator::new(d);
        acc_one.update_segment(&scores, &values).unwrap();
        let out_one = acc_one.finalize();

        let mut acc_tiled = OnlineSoftmaxAccumulator::new(d);
        acc_tiled.update_segment(&scores[0..2], &values[0..2 * d]).unwrap();
        acc_tiled.update_segment(&scores[2..5], &values[2 * d..5 * d]).unwrap();
        acc_tiled.update_segment(&scores[5..6], &values[5 * d..6 * d]).unwrap();
        let out_tiled = acc_tiled.finalize();

        for j in 0..d {
            assert!((out_one[j] - out_tiled[j]).abs() < 1e-13);
        }
    }
}

//! Decoupled Partial-RoPE, YaRN frequencies, Dirichlet kernel (with RD-DIR-1 sign fix),
//! relative-phase compression, and exact separated DC synthesis (`Lux.Spec.Rope`, map D6).
//!
//! All angle and frequency calculations run in `f64` (map D6) so positions up to `2^20` and beyond
//! preserve orthogonality and Zero-Breaker convex-hull precision.

use std::f64::consts::PI;

use crate::MathError;

/// RoPE and optional YaRN frequency specification (`core/rope_dc.py:23-47`).
#[derive(Clone, Debug, PartialEq)]
pub struct RoPESpec {
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub yarn_factor: Option<f64>,
    pub yarn_original_max_pos: Option<usize>,
    pub yarn_beta_fast: f64,
    pub yarn_beta_slow: f64,
}

impl RoPESpec {
    /// Creates a validated `RoPESpec` with standard defaults (`rope_theta = 1_000_000.0`,
    /// `yarn_beta_fast = 32.0`, `yarn_beta_slow = 1.0`, no YaRN scaling).
    pub fn new(head_dim: usize, rotary_dim: usize, rope_theta: f64) -> Result<Self, MathError> {
        let spec = Self {
            head_dim,
            rotary_dim,
            rope_theta,
            yarn_factor: None,
            yarn_original_max_pos: None,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Creates a validated YaRN-scaled `RoPESpec`.
    pub fn with_yarn(
        head_dim: usize,
        rotary_dim: usize,
        rope_theta: f64,
        yarn_factor: f64,
        yarn_original_max_pos: usize,
        yarn_beta_fast: f64,
        yarn_beta_slow: f64,
    ) -> Result<Self, MathError> {
        let spec = Self {
            head_dim,
            rotary_dim,
            rope_theta,
            yarn_factor: Some(yarn_factor),
            yarn_original_max_pos: Some(yarn_original_max_pos),
            yarn_beta_fast,
            yarn_beta_slow,
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<(), MathError> {
        if !self.rotary_dim.is_multiple_of(2) {
            return Err(MathError::InvalidParameter("rotary_dim must be even"));
        }
        if self.rotary_dim > self.head_dim {
            return Err(MathError::InvalidParameter("rotary_dim > head_dim"));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return Err(MathError::InvalidParameter("rope_theta must be positive and finite"));
        }
        if let Some(f) = self.yarn_factor {
            if !(f.is_finite() && f > 0.0) {
                return Err(MathError::InvalidParameter("yarn_factor must be positive and finite"));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn num_pairs(&self) -> usize {
        self.rotary_dim / 2
    }

    #[inline]
    pub fn nope_dim(&self) -> usize {
        self.head_dim - self.rotary_dim
    }
}

/// Computes angular frequencies `omega_m` of length `spec.num_pairs()` in `f64`
/// (`core/rope_dc.py:50-76`, `Lux.Spec.Rope.yarnFreq`).
pub fn yarn_frequencies(spec: &RoPESpec) -> Result<Vec<f64>, MathError> {
    spec.validate()?;
    let num_pairs = spec.num_pairs();
    if num_pairs == 0 {
        return Ok(Vec::new());
    }
    let r = spec.rotary_dim as f64;
    let base: Vec<f64> = (0..num_pairs)
        .map(|m| spec.rope_theta.powf(-2.0 * (m as f64) / r))
        .collect();

    let (Some(factor), Some(orig_max)) = (spec.yarn_factor, spec.yarn_original_max_pos) else {
        return Ok(base);
    };
    if factor <= 1.0 || orig_max == 0 {
        return Ok(base);
    }

    let corr_dim = |num_rotations: f64| -> f64 {
        r * ((orig_max as f64) / (num_rotations * 2.0 * PI)).ln() / (2.0 * spec.rope_theta.ln())
    };
    let low = corr_dim(spec.yarn_beta_fast).floor().max(0.0);
    let high = corr_dim(spec.yarn_beta_slow)
        .ceil()
        .min((num_pairs - 1) as f64);

    let out = base
        .into_iter()
        .enumerate()
        .map(|(m, w)| {
            let mf = m as f64;
            let ramp = if (low - high).abs() == 0.0 {
                if mf <= low {
                    0.0
                } else {
                    1.0
                }
            } else {
                ((mf - low) / (high - low)).clamp(0.0, 1.0)
            };
            w * (1.0 - ramp) + (w / factor) * ramp
        })
        .collect();
    Ok(out)
}

/// Exact Dirichlet kernel `D_C(stride * omega) = sin(C * w / 2) / (C * sin(w / 2))`
/// with the **RD-DIR-1** singularity sign fix.
///
/// At singularities `w = 2 * pi * k` (`|sin(w / 2)| < 1e-12`), the true limit is
/// `(-1)^(k * (C - 1))`: `-1.0` when `C` is even and `k` is odd (`cos(w / 2) < 0`), `+1.0`
/// otherwise. (Python v0.9 returned `+1.0` unconditionally, failing at `w = 2*pi, C = 4`.)
pub fn dirichlet_kernel(omega: &[f64], block_size: usize, stride: f64) -> Result<Vec<f64>, MathError> {
    if block_size == 0 {
        return Err(MathError::InvalidParameter("block_size must be >= 1"));
    }
    let c = block_size as f64;
    let is_even = block_size.is_multiple_of(2);
    let mut out = Vec::with_capacity(omega.len());
    for &om in omega {
        let w = om * stride;
        let half_w = 0.5 * w;
        let sin_half = half_w.sin();
        if sin_half.abs() < 1e-12 {
            let sign = if is_even && half_w.cos() < 0.0 {
                -1.0
            } else {
                1.0
            };
            out.push(sign);
        } else {
            out.push((0.5 * c * w).sin() / (c * sin_half));
        }
    }
    Ok(out)
}

/// Canonical block center position `p_bar = p0 + stride * (C_b - 1) / 2`.
#[inline]
pub fn block_center_position(p0: f64, block_size: usize, stride: f64) -> f64 {
    p0 + stride * 0.5 * (block_size.saturating_sub(1) as f64)
}

fn resolve_omega(spec: &RoPESpec, omega: Option<&[f64]>) -> Result<Vec<f64>, MathError> {
    spec.validate()?;
    match omega {
        Some(w) => {
            if w.len() != spec.num_pairs() {
                return Err(MathError::ShapeMismatch("omega length != rotary_dim / 2"));
            }
            Ok(w.to_vec())
        }
        None => yarn_frequencies(spec),
    }
}

/// Applies NeoX/HF half-split Partial RoPE to one vector `x` of length `spec.head_dim` in `f64`.
///
/// Leaves the NoPE tail `x[rotary_dim..head_dim]` untouched (`Lux.Spec.Rope.applyRopePartial`).
pub fn apply_rope_partial(
    x: &[f64],
    pos: f64,
    spec: &RoPESpec,
    omega: Option<&[f64]>,
) -> Result<Vec<f64>, MathError> {
    if x.len() != spec.head_dim {
        return Err(MathError::ShapeMismatch("x length != spec.head_dim"));
    }
    let w = resolve_omega(spec, omega)?;
    let m = spec.num_pairs();
    let mut out = vec![0.0f64; spec.head_dim];
    for j in 0..m {
        let angle = pos * w[j];
        let (s, c) = angle.sin_cos();
        let x1 = x[j];
        let x2 = x[j + m];
        out[j] = x1 * c - x2 * s;
        out[j + m] = x1 * s + x2 * c;
    }
    out[spec.rotary_dim..].copy_from_slice(&x[spec.rotary_dim..]);
    Ok(out)
}

/// Applies Partial RoPE in `f64` angle precision (D6) to a batch of `f32` vectors `[N, head_dim]`,
/// returning `f32`.
pub fn apply_rope_partial_f32_batch(
    xs: &[f32],
    positions: &[f64],
    spec: &RoPESpec,
    omega: Option<&[f64]>,
) -> Result<Vec<f32>, MathError> {
    let n = positions.len();
    if xs.len() != n * spec.head_dim {
        return Err(MathError::ShapeMismatch("xs.len() != positions.len() * head_dim"));
    }
    let w = resolve_omega(spec, omega)?;
    let m = spec.num_pairs();
    let d = spec.head_dim;
    let mut out = vec![0.0f32; xs.len()];
    for (i, &pos) in positions.iter().enumerate() {
        let base = i * d;
        for j in 0..m {
            let angle = pos * w[j];
            let (s, c) = angle.sin_cos();
            let x1 = f64::from(xs[base + j]);
            let x2 = f64::from(xs[base + j + m]);
            out[base + j] = (x1 * c - x2 * s) as f32;
            out[base + j + m] = (x1 * s + x2 * c) as f32;
        }
        out[base + spec.rotary_dim..base + d]
            .copy_from_slice(&xs[base + spec.rotary_dim..base + d]);
    }
    Ok(out)
}

/// Compresses centered pre-RoPE keys `[C_b, head_dim]` into relative-phase coordinates around `p_bar`.
///
/// Computes `k_rel = sum_i w_i * R(p_i - p_bar) * (k_i - mu_k)` (`core/rope_dc.py:134-170`).
pub fn compress_relative_phase_key(
    keys_pre: &[f64],
    positions: &[f64],
    weights: &[f64],
    mu_k: &[f64],
    spec: &RoPESpec,
    p_bar: Option<f64>,
    omega: Option<&[f64]>,
) -> Result<(Vec<f64>, f64), MathError> {
    let c_b = positions.len();
    if c_b == 0 {
        return Err(MathError::InvalidParameter("positions must be non-empty"));
    }
    let d = spec.head_dim;
    if keys_pre.len() != c_b * d || weights.len() != c_b || mu_k.len() != d {
        return Err(MathError::ShapeMismatch("keys_pre/positions/weights/mu_k shape mismatch"));
    }
    let w = resolve_omega(spec, omega)?;
    let center = match p_bar {
        Some(p) => p,
        None => positions.iter().copied().sum::<f64>() / (c_b as f64),
    };
    let mut k_rel = vec![0.0f64; d];
    let mut centered = vec![0.0f64; d];
    for i in 0..c_b {
        let base = i * d;
        for j in 0..d {
            centered[j] = keys_pre[base + j] - mu_k[j];
        }
        let rot = apply_rope_partial(&centered, positions[i] - center, spec, Some(&w))?;
        let wi = weights[i];
        for j in 0..d {
            k_rel[j] += wi * rot[j];
        }
    }
    Ok((k_rel, center))
}

/// Semigroup composition of `K` child relative-phase blocks `[K, head_dim]` into one parent block
/// centered at the mass-weighted center `P = (sum_c m_c * p_c) / (sum_c m_c)` (`RD-SEMI-1`).
pub fn compose_relative_blocks(
    child_k_rel: &[f64],
    child_centers: &[f64],
    child_masses: &[f64],
    spec: &RoPESpec,
    omega: Option<&[f64]>,
) -> Result<(Vec<f64>, f64), MathError> {
    let k = child_centers.len();
    let d = spec.head_dim;
    if k == 0 {
        return Err(MathError::InvalidParameter("child blocks must be non-empty"));
    }
    if child_k_rel.len() != k * d || child_masses.len() != k {
        return Err(MathError::ShapeMismatch("child_k_rel/centers/masses shape mismatch"));
    }
    let total_mass: f64 = child_masses.iter().copied().sum();
    if !(total_mass.is_finite() && total_mass > 0.0) {
        return Err(MathError::InvalidParameter("total_mass must be positive and finite"));
    }
    let w = resolve_omega(spec, omega)?;
    let mut weighted_center = 0.0f64;
    for c in 0..k {
        weighted_center += child_masses[c] * child_centers[c];
    }
    let parent_center = weighted_center / total_mass;

    let mut parent_k_rel = vec![0.0f64; d];
    for c in 0..k {
        let weight = child_masses[c] / total_mass;
        let shifted = apply_rope_partial(
            &child_k_rel[c * d..(c + 1) * d],
            child_centers[c] - parent_center,
            spec,
            Some(&w),
        )?;
        for j in 0..d {
            parent_k_rel[j] += weight * shifted[j];
        }
    }
    Ok((parent_k_rel, parent_center))
}

/// Computes the exact 2D per-pair DC rotation-average filter `Psi_b = sum_i w_i R(p_i - p_bar)`.
///
/// Returns `(psi_cos, psi_sin)`, each of length `spec.num_pairs()`.
pub fn dc_filter_matrix(
    positions: &[f64],
    weights: &[f64],
    p_bar: f64,
    spec: &RoPESpec,
    omega: Option<&[f64]>,
) -> Result<(Vec<f64>, Vec<f64>), MathError> {
    if positions.len() != weights.len() {
        return Err(MathError::ShapeMismatch("positions and weights length mismatch"));
    }
    let w = resolve_omega(spec, omega)?;
    let m = spec.num_pairs();
    let mut psi_cos = vec![0.0f64; m];
    let mut psi_sin = vec![0.0f64; m];
    for (&pos, &wt) in positions.iter().zip(weights.iter()) {
        let rel = pos - p_bar;
        for j in 0..m {
            let (s, c) = (rel * w[j]).sin_cos();
            psi_cos[j] += wt * c;
            psi_sin[j] += wt * s;
        }
    }
    Ok((psi_cos, psi_sin))
}

/// Applies the per-pair DC filter `(psi_cos, psi_sin)` to `mu_k` (identity on NoPE tail).
pub fn apply_dc_filter_to_mu(
    mu_k: &[f64],
    psi_cos: &[f64],
    psi_sin: &[f64],
    spec: &RoPESpec,
) -> Result<Vec<f64>, MathError> {
    spec.validate()?;
    let m = spec.num_pairs();
    if mu_k.len() != spec.head_dim || psi_cos.len() != m || psi_sin.len() != m {
        return Err(MathError::ShapeMismatch("mu_k / psi_cos / psi_sin length mismatch"));
    }
    let mut out = vec![0.0f64; spec.head_dim];
    for j in 0..m {
        let mu1 = mu_k[j];
        let mu2 = mu_k[j + m];
        out[j] = mu1 * psi_cos[j] - mu2 * psi_sin[j];
        out[j + m] = mu1 * psi_sin[j] + mu2 * psi_cos[j];
    }
    out[spec.rotary_dim..].copy_from_slice(&mu_k[spec.rotary_dim..]);
    Ok(out)
}

/// Exact separated-DC attention dot product:
/// `<R(t) q_pre, R(p_bar) k_rel> + <R(t - p_bar) q_pre, Psi_b mu_k>`
/// (`RD-DC-1`, `LX-ROPE-5`).
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_separated_dc_dot(
    q_pre: &[f64],
    t: f64,
    k_rel: &[f64],
    p_bar: f64,
    mu_k: &[f64],
    psi_cos: &[f64],
    psi_sin: &[f64],
    spec: &RoPESpec,
    omega: Option<&[f64]>,
) -> Result<f64, MathError> {
    let w = resolve_omega(spec, omega)?;
    let q_rot = apply_rope_partial(q_pre, t, spec, Some(&w))?;
    let k_rot = apply_rope_partial(k_rel, p_bar, spec, Some(&w))?;
    let dot_sem: f64 = q_rot.iter().zip(k_rot.iter()).map(|(a, b)| a * b).sum();

    let q_rel = apply_rope_partial(q_pre, t - p_bar, spec, Some(&w))?;
    let mu_filt = apply_dc_filter_to_mu(mu_k, psi_cos, psi_sin, spec)?;
    let dot_dc: f64 = q_rel.iter().zip(mu_filt.iter()).map(|(a, b)| a * b).sum();
    Ok(dot_sem + dot_dc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn dirichlet_rd_dir_1_singularity_sign_fix() {
        // RD-DIR-1 counterexample: w = 2*pi, C = 4 => exact limit is -1.0 (not +1.0!)
        let d_even_odd_k = dirichlet_kernel(&[2.0 * PI], 4, 1.0).unwrap();
        assert!((d_even_odd_k[0] - (-1.0)).abs() < 1e-15);

        // Compare against direct complex sum (1/C) sum_{j=0}^{C-1} cos((j - (C-1)/2) * w)
        for &c in &[2usize, 3, 4, 5, 16] {
            for &k in &[0i32, 1, 2, 3, -1, -2] {
                let w = 2.0 * PI * f64::from(k);
                let got = dirichlet_kernel(&[w], c, 1.0).unwrap()[0];
                let center = 0.5 * ((c - 1) as f64);
                let direct: f64 = (0..c)
                    .map(|j| (((j as f64) - center) * w).cos())
                    .sum::<f64>()
                    / (c as f64);
                assert!(
                    (got - direct).abs() < 1e-12,
                    "C={c}, k={k}: got={got}, direct={direct}"
                );
            }
        }
    }

    #[test]
    fn rope_group_law_orthogonality_and_separated_dc_at_1m_positions() {
        let spec = RoPESpec::with_yarn(16, 8, 1_000_000.0, 4.0, 32768, 32.0, 1.0).unwrap();
        let w = yarn_frequencies(&spec).unwrap();
        assert_eq!(w.len(), 4);

        let q: Vec<f64> = (0..16).map(|i| (i as f64 - 7.5) * 0.3).collect();
        let k: Vec<f64> = (0..16).map(|i| ((i * 5 % 11) as f64 - 5.0) * 0.25).collect();

        // RD-ROT-1: R(a)(R(b)x) == R(a+b)x and <R(p)q, R(p)k> == <q, k> even at p = 2^20 (D6)
        let p_big = (1u64 << 20) as f64;
        let q_rot = apply_rope_partial(&q, p_big, &spec, Some(&w)).unwrap();
        let k_rot = apply_rope_partial(&k, p_big, &spec, Some(&w)).unwrap();
        assert!((dot(&q_rot, &k_rot) - dot(&q, &k)).abs() < 1e-10);

        let r_ab = apply_rope_partial(
            &apply_rope_partial(&q, 123.5, &spec, Some(&w)).unwrap(),
            456.25,
            &spec,
            Some(&w),
        )
        .unwrap();
        let r_sum = apply_rope_partial(&q, 123.5 + 456.25, &spec, Some(&w)).unwrap();
        for j in 0..16 {
            assert!((r_ab[j] - r_sum[j]).abs() < 1e-13);
        }

        // RD-DC-1: separated DC reconstruction matches weighted sum of exact post-RoPE dots
        let positions = [p_big, p_big + 1.0, p_big + 2.0, p_big + 3.0];
        let weights = [0.1, 0.2, 0.3, 0.4];
        let mu_k: Vec<f64> = (0..16).map(|i| 0.5 - 0.05 * (i as f64)).collect();
        let mut keys_pre = Vec::with_capacity(4 * 16);
        for t in 0..4 {
            for (j, &kj) in k.iter().enumerate() {
                keys_pre.push(kj + 0.1 * (t as f64) * ((j % 3) as f64 - 1.0));
            }
        }
        let (k_rel, p_bar) = compress_relative_phase_key(
            &keys_pre,
            &positions,
            &weights,
            &mu_k,
            &spec,
            None,
            Some(&w),
        )
        .unwrap();
        let (psi_cos, psi_sin) =
            dc_filter_matrix(&positions, &weights, p_bar, &spec, Some(&w)).unwrap();
        let t_query = p_big + 50.0;
        let sep = reconstruct_separated_dc_dot(
            &q,
            t_query,
            &k_rel,
            p_bar,
            &mu_k,
            &psi_cos,
            &psi_sin,
            &spec,
            Some(&w),
        )
        .unwrap();

        let q_t = apply_rope_partial(&q, t_query, &spec, Some(&w)).unwrap();
        let mut exact = 0.0f64;
        for i in 0..4 {
            let ki = apply_rope_partial(&keys_pre[i * 16..(i + 1) * 16], positions[i], &spec, Some(&w))
                .unwrap();
            exact += weights[i] * dot(&q_t, &ki);
        }
        assert!((sep - exact).abs() < 1e-11, "sep={sep} exact={exact}");
    }

    #[test]
    fn semigroup_compose_relative_blocks_matches_direct_weighted_center() {
        let spec = RoPESpec::new(8, 4, 10000.0).unwrap();
        let w = yarn_frequencies(&spec).unwrap();
        let mu = vec![0.0; 8];
        let pos_a = [10.0, 11.0];
        let pos_b = [12.0, 13.0, 14.0];
        let w_a = [0.4, 0.6];
        let w_b = [0.2, 0.3, 0.5];
        let keys_a: Vec<f64> = (0..16).map(|i| (i as f64) * 0.1 - 0.5).collect();
        let keys_b: Vec<f64> = (0..24).map(|i| (i as f64) * -0.07 + 0.8).collect();

        let (ka_rel, pa) =
            compress_relative_phase_key(&keys_a, &pos_a, &w_a, &mu, &spec, None, Some(&w)).unwrap();
        let (kb_rel, pb) =
            compress_relative_phase_key(&keys_b, &pos_b, &w_b, &mu, &spec, None, Some(&w)).unwrap();

        let mut children = Vec::new();
        children.extend_from_slice(&ka_rel);
        children.extend_from_slice(&kb_rel);
        let (parent_rel, parent_p) =
            compose_relative_blocks(&children, &[pa, pb], &[2.0, 3.0], &spec, Some(&w)).unwrap();
        let parent_lifted = apply_rope_partial(&parent_rel, parent_p, &spec, Some(&w)).unwrap();

        // Direct over all 5 tokens with combined masses
        let mut all_keys = keys_a.clone();
        all_keys.extend_from_slice(&keys_b);
        let all_pos = [10.0, 11.0, 12.0, 13.0, 14.0];
        let all_w = [
            2.0 * w_a[0] / 5.0,
            2.0 * w_a[1] / 5.0,
            3.0 * w_b[0] / 5.0,
            3.0 * w_b[1] / 5.0,
            3.0 * w_b[2] / 5.0,
        ];
        let (direct_rel, _) = compress_relative_phase_key(
            &all_keys,
            &all_pos,
            &all_w,
            &mu,
            &spec,
            Some(parent_p),
            Some(&w),
        )
        .unwrap();
        let direct_lifted = apply_rope_partial(&direct_rel, parent_p, &spec, Some(&w)).unwrap();
        for j in 0..8 {
            assert!((parent_lifted[j] - direct_lifted[j]).abs() < 1e-13);
        }
    }
}

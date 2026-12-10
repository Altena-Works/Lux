//! Post-RoPE Convex Hull Zero-Breaker structural guard (`Lux.Spec.Compress`, `core/convex_guard.py`).
//!
//! Guarantees `q · k_eff <= max_i q · R(p_i) k_i` for every query `q` whenever `k_eff` is a convex
//! combination of post-RoPE keys (`CG-HULL-1`). Also provides the DeepSeek MLA joint convex
//! compression and worst-case breaker margin audit.

use crate::rope::{
    apply_dc_filter_to_mu, apply_rope_partial, compress_relative_phase_key, dc_filter_matrix,
    RoPESpec,
};
use crate::MathError;

/// Post-RoPE convex-compressed key in relative-phase coordinates with separated DC filter.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvexCompressedKey {
    pub k_rel: Vec<f64>,
    pub psi_cos: Vec<f64>,
    pub psi_sin: Vec<f64>,
    pub p_bar: f64,
}

/// DeepSeek MLA joint convex-compressed `(c_KV, k_R)` representation.
#[derive(Clone, Debug, PartialEq)]
pub struct MlaJointCompressedKey {
    pub c_rel: Vec<f64>,
    pub kr_rel: Vec<f64>,
    pub psi_cos: Vec<f64>,
    pub psi_sin: Vec<f64>,
    pub p_bar: f64,
}

/// Result of auditing worst-case breaker excess `s_comp - max_i s_raw` across a query batch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BreakerAudit {
    pub max_excess: f64,
    pub violation_rate: f64,
}

/// Validates that `weights` lies on the probability simplex within `tol` and normalizes it.
pub fn validate_simplex(weights: &[f64], tol: f64) -> Result<Vec<f64>, MathError> {
    if weights.is_empty() {
        return Err(MathError::ConvexGuardViolation("weights must be non-empty"));
    }
    let mut sum = 0.0f64;
    for &w in weights {
        if !w.is_finite() {
            return Err(MathError::ConvexGuardViolation("non-finite weight"));
        }
        if w < -tol {
            return Err(MathError::ConvexGuardViolation("negative weight"));
        }
        sum += w;
    }
    if (sum - 1.0).abs() > 1e-6 {
        return Err(MathError::ConvexGuardViolation("weights do not sum to 1"));
    }
    let mut clipped: Vec<f64> = weights.iter().map(|&w| w.max(0.0)).collect();
    let clipped_sum: f64 = clipped.iter().copied().sum();
    if clipped_sum <= 0.0 {
        return Err(MathError::ConvexGuardViolation("clipped weights sum to 0"));
    }
    for w in &mut clipped {
        *w /= clipped_sum;
    }
    Ok(clipped)
}

/// Compresses pre-RoPE keys inside the exact Post-RoPE convex hull with separated DC filter
/// (`core/convex_guard.py:42-62`).
pub fn compress_key_convex_post_rope(
    keys_pre: &[f64],
    positions: &[f64],
    weights: &[f64],
    mu_k: &[f64],
    spec: &RoPESpec,
    p_bar: Option<f64>,
    omega: Option<&[f64]>,
) -> Result<ConvexCompressedKey, MathError> {
    let w = validate_simplex(weights, 1e-9)?;
    let (k_rel, center) =
        compress_relative_phase_key(keys_pre, positions, &w, mu_k, spec, p_bar, omega)?;
    let (psi_cos, psi_sin) = dc_filter_matrix(positions, &w, center, spec, omega)?;
    Ok(ConvexCompressedKey {
        k_rel,
        psi_cos,
        psi_sin,
        p_bar: center,
    })
}

/// DeepSeek MLA joint convex compression applying identical simplex weights to shared `(c_KV, k_R)`
/// (`core/convex_guard.py:65-90`).
#[allow(clippy::too_many_arguments)]
pub fn compress_mla_joint_convex(
    c_kv: &[f64],
    c_dim: usize,
    k_rope_pre: &[f64],
    positions: &[f64],
    weights: &[f64],
    mu_c: &[f64],
    mu_kr: &[f64],
    rope_spec_kr: &RoPESpec,
    p_bar: Option<f64>,
    omega: Option<&[f64]>,
) -> Result<MlaJointCompressedKey, MathError> {
    let c_b = positions.len();
    if c_kv.len() != c_b * c_dim || mu_c.len() != c_dim {
        return Err(MathError::ShapeMismatch("c_kv or mu_c shape mismatch"));
    }
    let w = validate_simplex(weights, 1e-9)?;
    let mut c_rel = vec![0.0f64; c_dim];
    for (i, &wi) in w.iter().enumerate() {
        let base = i * c_dim;
        for j in 0..c_dim {
            c_rel[j] += wi * (c_kv[base + j] - mu_c[j]);
        }
    }
    let kr = compress_key_convex_post_rope(
        k_rope_pre,
        positions,
        &w,
        mu_kr,
        rope_spec_kr,
        p_bar,
        omega,
    )?;
    Ok(MlaJointCompressedKey {
        c_rel,
        kr_rel: kr.k_rel,
        psi_cos: kr.psi_cos,
        psi_sin: kr.psi_sin,
        p_bar: kr.p_bar,
    })
}

/// Assembles `k_eff = R(p_bar) @ (k_rel + Psi_b @ mu_k)` (`CG-HULL-1`, `core/convex_guard.py:123-134`).
pub fn assemble_effective_post_rope_key(
    k_rel: &[f64],
    psi_cos: &[f64],
    psi_sin: &[f64],
    mu_k: &[f64],
    p_bar: f64,
    spec: &RoPESpec,
    omega: Option<&[f64]>,
) -> Result<Vec<f64>, MathError> {
    let mu_filt = apply_dc_filter_to_mu(mu_k, psi_cos, psi_sin, spec)?;
    if k_rel.len() != mu_filt.len() {
        return Err(MathError::ShapeMismatch("k_rel length != spec.head_dim"));
    }
    let combined: Vec<f64> = k_rel.iter().zip(mu_filt.iter()).map(|(a, b)| a + b).collect();
    apply_rope_partial(&combined, p_bar, spec, omega)
}

/// Audits worst-case Breaker Spike excess `s_comp - max_i s_raw` over a batch of Post-RoPE queries
/// (`core/convex_guard.py:93-120`).
///
/// - `queries_post_rope`: `[n_queries, head_dim]`
/// - `keys_raw_post_rope`: `[block_size, head_dim]`
/// - `key_compressed_post_rope`: `[head_dim]`
/// - `scale`: optional logit scale (defaults to `1 / sqrt(head_dim)`)
pub fn audit_breaker_margin(
    queries_post_rope: &[f64],
    n_queries: usize,
    keys_raw_post_rope: &[f64],
    block_size: usize,
    key_compressed_post_rope: &[f64],
    head_dim: usize,
    scale: Option<f64>,
) -> Result<BreakerAudit, MathError> {
    if n_queries == 0 || block_size == 0 || head_dim == 0 {
        return Err(MathError::InvalidParameter(
            "n_queries, block_size, and head_dim must be > 0",
        ));
    }
    if queries_post_rope.len() != n_queries * head_dim
        || keys_raw_post_rope.len() != block_size * head_dim
        || key_compressed_post_rope.len() != head_dim
    {
        return Err(MathError::ShapeMismatch(
            "query / raw_keys / compressed_key shape mismatch",
        ));
    }
    let inv_sqrt_d = scale.unwrap_or_else(|| 1.0 / (head_dim as f64).sqrt());
    let mut max_excess = f64::NEG_INFINITY;
    let mut violations = 0usize;

    for qi in 0..n_queries {
        let q = &queries_post_rope[qi * head_dim..(qi + 1) * head_dim];
        let mut max_raw = f64::NEG_INFINITY;
        for bi in 0..block_size {
            let k = &keys_raw_post_rope[bi * head_dim..(bi + 1) * head_dim];
            let dot: f64 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
            let s = dot * inv_sqrt_d;
            if s > max_raw {
                max_raw = s;
            }
        }
        let comp_dot: f64 = q
            .iter()
            .zip(key_compressed_post_rope.iter())
            .map(|(a, b)| a * b)
            .sum();
        let excess = comp_dot * inv_sqrt_d - max_raw;
        if excess > max_excess {
            max_excess = excess;
        }
        if excess > 1e-9 {
            violations += 1;
        }
    }

    Ok(BreakerAudit {
        max_excess,
        violation_rate: (violations as f64) / (n_queries as f64),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rope::yarn_frequencies;

    #[test]
    fn zero_breaker_convex_hull_bound_holds_exactly() {
        let spec = RoPESpec::new(12, 8, 10000.0).unwrap();
        let omega = yarn_frequencies(&spec).unwrap();
        let positions = [100.0, 101.0, 102.0, 103.0];
        let weights = [0.15, 0.35, 0.20, 0.30];
        let mu_k: Vec<f64> = (0..12).map(|j| 0.3 * (j as f64) - 1.5).collect();

        let mut keys_pre = Vec::with_capacity(4 * 12);
        let mut keys_post = Vec::with_capacity(4 * 12);
        for (b, &pos) in positions.iter().enumerate() {
            let mut kb = Vec::with_capacity(12);
            for j in 0..12 {
                kb.push(((b * 7 + j * 3) % 13) as f64 * 0.25 - 1.5);
            }
            let kb_post = apply_rope_partial(&kb, pos, &spec, Some(&omega)).unwrap();
            keys_pre.extend_from_slice(&kb);
            keys_post.extend_from_slice(&kb_post);
        }

        let comp = compress_key_convex_post_rope(
            &keys_pre,
            &positions,
            &weights,
            &mu_k,
            &spec,
            None,
            Some(&omega),
        )
        .unwrap();
        let k_eff = assemble_effective_post_rope_key(
            &comp.k_rel,
            &comp.psi_cos,
            &comp.psi_sin,
            &mu_k,
            comp.p_bar,
            &spec,
            Some(&omega),
        )
        .unwrap();

        // CG-HULL-1: mu_k cancels identically and k_eff == sum_i w_i R(p_i) k_i
        for j in 0..12 {
            let expected: f64 = (0..4).map(|b| weights[b] * keys_post[b * 12 + j]).sum();
            assert!((k_eff[j] - expected).abs() < 1e-12);
        }

        // Audit across 32 diverse post-RoPE queries -> 0 violations!
        let mut queries = Vec::with_capacity(32 * 12);
        for qi in 0..32 {
            for j in 0..12 {
                queries.push((((qi * 11 + j * 5) % 19) as f64 - 9.0) * 0.4);
            }
        }
        let audit = audit_breaker_margin(&queries, 32, &keys_post, 4, &k_eff, 12, None).unwrap();
        assert!(audit.max_excess <= 1e-12, "max_excess={}", audit.max_excess);
        assert_eq!(audit.violation_rate, 0.0);

        // Non-convex key (scaled 2x) MUST trigger violation!
        let k_bad: Vec<f64> = k_eff.iter().map(|&v| v * 2.5).collect();
        let bad_audit = audit_breaker_margin(&queries, 32, &keys_post, 4, &k_bad, 12, None).unwrap();
        assert!(bad_audit.max_excess > 1e-3);
        assert!(bad_audit.violation_rate > 0.0);
    }

    #[test]
    fn simplex_validation_rejects_negative_and_unnormalized() {
        assert!(validate_simplex(&[-0.1, 1.1], 1e-9).is_err());
        assert!(validate_simplex(&[0.4, 0.4], 1e-9).is_err());
        let ok = validate_simplex(&[0.25, 0.75], 1e-9).unwrap();
        assert!((ok[0] - 0.25).abs() < 1e-15);
        assert!((ok[1] - 0.75).abs() < 1e-15);
    }
}

//! Certified Upper-Bound Page Digest & Semigroup Parent Merge (`Lux.Spec.UpperBound`,
//! `torch_core/upper_bound_kv.py`).
//!
//! Implements:
//! - Quest AABB upper bound: `UB_box(q, B) = q^+ · k_max + q^- · k_min >= max_{k in B} q · k`
//! - ArkVale ball upper bound: `UB_ball(q, B) = q · c_B + ||q||_2 * r_B >= max_{k in B} q · k`
//! - Combined certified intersection bound: `UB_cap(q, B) = min(UB_box, UB_ball)` (`V09-UB-11`)
//! - Exact Semigroup parent merge with remainder group `ceil(N_p / G)` (`V09-UB-12`)
//! - Magnitude-aware BF16 widening margin (`2^-7 + 1e-4`, `radius * 1.005 + 1e-4`, `V09-UB-13`).

use crate::float_bits::round_to_bf16;
use crate::MathError;

/// Storage precision for `UpperBoundPageDigest`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DigestPrecision {
    F32,
    Bf16,
}

/// Upper-bound scoring mode (`upper_bound_kv.py:154`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpperBoundMode {
    Aabb,
    Ball,
    AabbCapBall,
}

/// Reduction mode across observation window `Q` or GQA group `G`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceMode {
    Max,
    Mean,
}

/// Certified upper-bound geometric digest for `N_p` pages across `(B, H_kv, N_p, D)`.
#[derive(Clone, Debug, PartialEq)]
pub struct UpperBoundPageDigest {
    pub batch_size: usize,
    pub num_kv_heads: usize,
    pub num_pages: usize,
    pub head_dim: usize,
    pub precision: DigestPrecision,
    /// `[B, H_kv, N_p, D]`
    pub k_min: Vec<f32>,
    /// `[B, H_kv, N_p, D]`
    pub k_max: Vec<f32>,
    /// Optional `[B, H_kv, N_p, D]`
    pub center: Option<Vec<f32>>,
    /// Optional `[B, H_kv, N_p]` (stored in `f32`)
    pub radius: Option<Vec<f32>>,
}

impl UpperBoundPageDigest {
    #[inline]
    pub fn has_ball(&self) -> bool {
        self.center.is_some() && self.radius.is_some()
    }

    /// Approximate byte size matching `UpperBoundPageDigest.nbytes()`.
    pub fn nbytes(&self) -> usize {
        let elem = match self.precision {
            DigestPrecision::F32 => 4,
            DigestPrecision::Bf16 => 2,
        };
        let mut tot = (self.k_min.len() + self.k_max.len()) * elem;
        if let Some(c) = &self.center {
            tot += c.len() * elem;
        }
        if let Some(r) = &self.radius {
            tot += r.len() * 4;
        }
        tot
    }
}

/// Exact AABB upper bound `sum_j (max(q_j, 0) * k_max[j] + min(q_j, 0) * k_min[j])` in `f64`.
pub fn ub_box_f64(q: &[f64], k_min: &[f64], k_max: &[f64]) -> Result<f64, MathError> {
    if q.len() != k_min.len() || q.len() != k_max.len() {
        return Err(MathError::ShapeMismatch("q/k_min/k_max length mismatch"));
    }
    let mut acc = 0.0f64;
    for j in 0..q.len() {
        let qj = q[j];
        if qj >= 0.0 {
            acc += qj * k_max[j];
        } else {
            acc += qj * k_min[j];
        }
    }
    Ok(acc)
}

/// Exact ball upper bound `q · center + ||q||_2 * radius` in `f64`.
pub fn ub_ball_f64(q: &[f64], center: &[f64], radius: f64) -> Result<f64, MathError> {
    if q.len() != center.len() {
        return Err(MathError::ShapeMismatch("q/center length mismatch"));
    }
    let mut dot = 0.0f64;
    let mut norm_sq = 0.0f64;
    for j in 0..q.len() {
        dot += q[j] * center[j];
        norm_sq += q[j] * q[j];
    }
    Ok(dot + norm_sq.sqrt() * radius)
}

/// Exact capped upper bound `min(UB_box, UB_ball)` in `f64` (`V09-UB-11`).
pub fn ub_cap_f64(
    q: &[f64],
    k_min: &[f64],
    k_max: &[f64],
    center: &[f64],
    radius: f64,
) -> Result<f64, MathError> {
    let b = ub_box_f64(q, k_min, k_max)?;
    let s = ub_ball_f64(q, center, radius)?;
    Ok(b.min(s))
}

/// Builds per-page AABB `(k_min, k_max)` and optional enclosing sphere `(center, radius)` from
/// `k_pages` of flat shape `[B, H_kv, N_p, P, D]` (`upper_bound_kv.py:59-94`).
///
/// When `precision == DigestPrecision::Bf16`, applies the magnitude-aware cast widening
/// `eps_cast = max(|k_min|, |k_max|) * 2^-7 + 1e-4` and computes the enclosing ball radius around
/// the BF16-rounded `center` with safety factor `* 1.005 + 1e-4`.
#[allow(clippy::too_many_arguments)]
pub fn build_page_digest(
    k_pages: &[f32],
    batch_size: usize,
    num_kv_heads: usize,
    num_pages: usize,
    page_size: usize,
    head_dim: usize,
    precision: DigestPrecision,
    include_ball: bool,
) -> Result<UpperBoundPageDigest, MathError> {
    if page_size == 0 || head_dim == 0 {
        return Err(MathError::InvalidParameter("page_size and head_dim must be > 0"));
    }
    let expected = batch_size * num_kv_heads * num_pages * page_size * head_dim;
    if k_pages.len() != expected {
        return Err(MathError::ShapeMismatch(
            "k_pages length != B * H_kv * N_p * P * D",
        ));
    }

    let n_groups = batch_size * num_kv_heads * num_pages;
    let out_len = n_groups * head_dim;
    let mut k_min = vec![0.0f32; out_len];
    let mut k_max = vec![0.0f32; out_len];
    let mut center = if include_ball {
        Some(vec![0.0f32; out_len])
    } else {
        None
    };
    let mut radius = if include_ball {
        Some(vec![0.0f32; n_groups])
    } else {
        None
    };

    let p_f = page_size as f32;
    for g in 0..n_groups {
        let in_base = g * page_size * head_dim;
        let out_base = g * head_dim;

        for j in 0..head_dim {
            let first = k_pages[in_base + j];
            let mut mn = first;
            let mut mx = first;
            let mut sum = 0.0f32;
            for t in 0..page_size {
                let v = k_pages[in_base + t * head_dim + j];
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
                sum += v;
            }
            if precision == DigestPrecision::Bf16 {
                let eps_cast = mn.abs().max(mx.abs()) * (1.0f32 / 128.0) + 1e-4;
                k_min[out_base + j] = round_to_bf16(mn - eps_cast);
                k_max[out_base + j] = round_to_bf16(mx + eps_cast);
            } else {
                k_min[out_base + j] = mn;
                k_max[out_base + j] = mx;
            }
            if let Some(c_buf) = center.as_mut() {
                let mean = sum / p_f;
                c_buf[out_base + j] = match precision {
                    DigestPrecision::F32 => mean,
                    DigestPrecision::Bf16 => round_to_bf16(mean),
                };
            }
        }

        if let (Some(c_buf), Some(r_buf)) = (center.as_ref(), radius.as_mut()) {
            let mut max_dist = 0.0f32;
            for t in 0..page_size {
                let tb = in_base + t * head_dim;
                let mut sq = 0.0f32;
                for j in 0..head_dim {
                    let diff = k_pages[tb + j] - c_buf[out_base + j];
                    sq += diff * diff;
                }
                let dist = sq.sqrt();
                if dist > max_dist {
                    max_dist = dist;
                }
            }
            r_buf[g] = max_dist * 1.005 + 1e-4;
        }
    }

    Ok(UpperBoundPageDigest {
        batch_size,
        num_kv_heads,
        num_pages,
        head_dim,
        precision,
        k_min,
        k_max,
        center,
        radius,
    })
}

/// Semigroup parent reduction of `group_size` leaf pages into `ceil(N_p / group_size)` parent
/// digests (`V09-UB-12`, `upper_bound_kv.py:98-146`).
///
/// If `digest.num_pages < group_size`, returns `digest.clone()` unchanged (matching v0.9).
pub fn merge_semigroup_digests(
    digest: &UpperBoundPageDigest,
    group_size: usize,
) -> Result<UpperBoundPageDigest, MathError> {
    if group_size == 0 {
        return Err(MathError::InvalidParameter("group_size must be >= 1"));
    }
    let n_p = digest.num_pages;
    if n_p < group_size {
        return Ok(digest.clone());
    }

    let n_parents = n_p.div_ceil(group_size);
    let bh = digest.batch_size * digest.num_kv_heads;
    let d = digest.head_dim;
    let has_ball = digest.has_ball();

    let mut p_min = vec![0.0f32; bh * n_parents * d];
    let mut p_max = vec![0.0f32; bh * n_parents * d];
    let mut p_cen = if has_ball {
        Some(vec![0.0f32; bh * n_parents * d])
    } else {
        None
    };
    let mut p_rad = if has_ball {
        Some(vec![0.0f32; bh * n_parents])
    } else {
        None
    };

    for h in 0..bh {
        for p in 0..n_parents {
            let c0 = p * group_size;
            let c1 = (c0 + group_size).min(n_p);
            let cnt = (c1 - c0) as f32;
            let p_base = (h * n_parents + p) * d;

            for j in 0..d {
                let mut mn = f32::INFINITY;
                let mut mx = f32::NEG_INFINITY;
                for c in c0..c1 {
                    let idx = (h * n_p + c) * d + j;
                    if digest.k_min[idx] < mn {
                        mn = digest.k_min[idx];
                    }
                    if digest.k_max[idx] > mx {
                        mx = digest.k_max[idx];
                    }
                }
                p_min[p_base + j] = mn;
                p_max[p_base + j] = mx;
            }

            if has_ball {
                let c_src = digest.center.as_ref().expect("center present");
                let r_src = digest.radius.as_ref().expect("radius present");
                let c_dst = p_cen.as_mut().expect("p_cen allocated");
                let r_dst = p_rad.as_mut().expect("p_rad allocated");

                for j in 0..d {
                    let mut sum = 0.0f32;
                    for c in c0..c1 {
                        sum += c_src[(h * n_p + c) * d + j];
                    }
                    let mean = sum / cnt;
                    c_dst[p_base + j] = match digest.precision {
                        DigestPrecision::F32 => mean,
                        DigestPrecision::Bf16 => round_to_bf16(mean),
                    };
                }

                let mut max_r = 0.0f32;
                for c in c0..c1 {
                    let c_base = (h * n_p + c) * d;
                    let mut sq = 0.0f32;
                    for j in 0..d {
                        let diff = c_src[c_base + j] - c_dst[p_base + j];
                        sq += diff * diff;
                    }
                    let bound = sq.sqrt() + r_src[h * n_p + c];
                    if bound > max_r {
                        max_r = bound;
                    }
                }
                r_dst[h * n_parents + p] = max_r * 1.005 + 1e-4;
            }
        }
    }

    Ok(UpperBoundPageDigest {
        batch_size: digest.batch_size,
        num_kv_heads: digest.num_kv_heads,
        num_pages: n_parents,
        head_dim: d,
        precision: digest.precision,
        k_min: p_min,
        k_max: p_max,
        center: p_cen,
        radius: p_rad,
    })
}

/// Computes certified upper-bound page scores per KV head of flat shape `[B, H_kv, N_p]`
/// (`upper_bound_kv.py:150-210`).
///
/// - `q`: `[B, H_q, Q, D]` in the same basis as `digest` (post-RoPE or rotated).
#[allow(clippy::too_many_arguments)]
pub fn score_pages_upper_bound(
    q: &[f32],
    batch_size: usize,
    num_q_heads: usize,
    q_len: usize,
    digest: &UpperBoundPageDigest,
    mode: UpperBoundMode,
    gqa_reduce: ReduceMode,
    q_reduce: ReduceMode,
) -> Result<Vec<f32>, MathError> {
    let h_kv = digest.num_kv_heads;
    let d = digest.head_dim;
    let n_p = digest.num_pages;
    if batch_size != digest.batch_size
        || h_kv == 0
        || !num_q_heads.is_multiple_of(h_kv)
        || q_len == 0
    {
        return Err(MathError::InvalidParameter("invalid batch/head/q_len dimensions"));
    }
    if q.len() != batch_size * num_q_heads * q_len * d {
        return Err(MathError::ShapeMismatch("q length != B * H_q * Q * D"));
    }
    if matches!(mode, UpperBoundMode::Ball | UpperBoundMode::AabbCapBall) && !digest.has_ball() {
        return Err(MathError::InvalidParameter(
            "ball digest (center + radius) required for Ball / AabbCapBall mode",
        ));
    }

    let group = num_q_heads / h_kv;
    let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
    let mut scores = vec![0.0f32; batch_size * h_kv * n_p];

    let cast_q = |x: f32| -> f32 {
        match digest.precision {
            DigestPrecision::F32 => x,
            DigestPrecision::Bf16 => round_to_bf16(x),
        }
    };

    for b in 0..batch_size {
        for kv in 0..h_kv {
            let bh_idx = b * h_kv + kv;
            for p in 0..n_p {
                let p_vec_base = (bh_idx * n_p + p) * d;
                let r_p = digest.radius.as_ref().map(|r| r[bh_idx * n_p + p]);

                let mut gqa_vals = Vec::with_capacity(group);
                for g in 0..group {
                    let hq = kv * group + g;
                    let mut q_vals = Vec::with_capacity(q_len);
                    for qi in 0..q_len {
                        let q_base = ((b * num_q_heads + hq) * q_len + qi) * d;
                        let ub_box = if matches!(mode, UpperBoundMode::Aabb | UpperBoundMode::AabbCapBall) {
                            let mut pos_dot = 0.0f32;
                            let mut neg_dot = 0.0f32;
                            for j in 0..d {
                                let qj = cast_q(q[q_base + j]);
                                if qj > 0.0 {
                                    pos_dot += qj * digest.k_max[p_vec_base + j];
                                } else if qj < 0.0 {
                                    neg_dot += qj * digest.k_min[p_vec_base + j];
                                }
                            }
                            Some(pos_dot + neg_dot)
                        } else {
                            None
                        };

                        let ub_ball = if matches!(mode, UpperBoundMode::Ball | UpperBoundMode::AabbCapBall) {
                            let c_src = digest.center.as_ref().expect("center checked");
                            let mut dot_c = 0.0f32;
                            let mut q_norm_sq = 0.0f32;
                            for j in 0..d {
                                let qf = q[q_base + j];
                                let qdt = cast_q(qf);
                                dot_c += qdt * c_src[p_vec_base + j];
                                q_norm_sq += qf * qf;
                            }
                            Some(dot_c + q_norm_sq.sqrt() * r_p.expect("radius checked"))
                        } else {
                            None
                        };

                        let ub = match mode {
                            UpperBoundMode::Aabb => ub_box.unwrap(),
                            UpperBoundMode::Ball => ub_ball.unwrap(),
                            UpperBoundMode::AabbCapBall => ub_box.unwrap().min(ub_ball.unwrap()),
                        };
                        q_vals.push(ub);
                    }
                    let q_red = match q_reduce {
                        ReduceMode::Max => q_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                        ReduceMode::Mean => q_vals.iter().copied().sum::<f32>() / (q_len as f32),
                    };
                    gqa_vals.push(q_red);
                }
                let g_red = match gqa_reduce {
                    ReduceMode::Max => gqa_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                    ReduceMode::Mean => gqa_vals.iter().copied().sum::<f32>() / (group as f32),
                };
                scores[bh_idx * n_p + p] = g_red * inv_sqrt_d;
            }
        }
    }

    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upper_bound_dominates_exact_dots_in_f32_and_bf16_and_parent_merge_is_monotone() {
        let (bsz, h_kv, h_q, n_p, page_size, d) = (1, 2, 4, 5, 4, 16);
        let k_pages: Vec<f32> = (0..bsz * h_kv * n_p * page_size * d)
            .map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.35)
            .collect();
        let q: Vec<f32> = (0..bsz * h_q * 2 * d)
            .map(|i| (((i * 13 + 3) % 29) as f32 - 14.0) * 0.25)
            .collect();

        for prec in [DigestPrecision::F32, DigestPrecision::Bf16] {
            let leaf = build_page_digest(&k_pages, bsz, h_kv, n_p, page_size, d, prec, true).unwrap();
            let parent = merge_semigroup_digests(&leaf, 2).unwrap();
            assert_eq!(parent.num_pages, 3); // ceil(5 / 2)

            for mode in [
                UpperBoundMode::Aabb,
                UpperBoundMode::Ball,
                UpperBoundMode::AabbCapBall,
            ] {
                let leaf_scores = score_pages_upper_bound(
                    &q,
                    bsz,
                    h_q,
                    2,
                    &leaf,
                    mode,
                    ReduceMode::Max,
                    ReduceMode::Max,
                )
                .unwrap();
                let parent_scores = score_pages_upper_bound(
                    &q,
                    bsz,
                    h_q,
                    2,
                    &parent,
                    mode,
                    ReduceMode::Max,
                    ReduceMode::Max,
                )
                .unwrap();

                let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
                let group = h_q / h_kv;
                for kv in 0..h_kv {
                    for p in 0..n_p {
                        let ub = leaf_scores[kv * n_p + p];
                        // Must dominate every exact q · k / sqrt(d) across all tokens in page & GQA heads
                        for g in 0..group {
                            let hq = kv * group + g;
                            for qi in 0..2 {
                                let q_base = (hq * 2 + qi) * d;
                                for t in 0..page_size {
                                    let k_base = ((kv * n_p + p) * page_size + t) * d;
                                    let exact: f32 = (0..d)
                                        .map(|j| q[q_base + j] * k_pages[k_base + j])
                                        .sum::<f32>()
                                        * inv_sqrt_d;
                                    // Tolerance covers BF16 query rounding when prec == Bf16
                                    let tol = if prec == DigestPrecision::F32 { 1e-4 } else { 5e-2 };
                                    assert!(
                                        ub + tol >= exact,
                                        "prec={prec:?} mode={mode:?} kv={kv} p={p}: ub={ub} < exact={exact}"
                                    );
                                }
                            }
                        }
                        // Parent monotonicity (V09-UB-12)
                        let par_ub = parent_scores[kv * parent.num_pages + (p / 2)];
                        assert!(
                            par_ub + 1e-4 >= ub,
                            "parent monotonicity failed: par={par_ub} < leaf={ub}"
                        );
                    }
                }
            }
        }
    }
}

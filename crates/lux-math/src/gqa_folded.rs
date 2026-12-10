//! Deterministic CPU reference GQA-Folded attention (`retrofit/hf_proxy.py:_gqa_folded_attention`).
//!
//! Computes zero-copy Grouped-Query Attention by folding the `group = H_q / H_kv` query heads
//! belonging to each KV head into the sequence axis `(B, H_kv, group * Q, D)`, matching
//! `repeat_interleave` SDPA exactly in both `f32` and `f64` without SIMD reordering or parallelism.

use crate::MathError;

/// Deterministic GQA-Folded attention in `f32` (`retrofit/hf_proxy.py:87-121`).
///
/// Tensor layouts (flat row-major):
/// - `q`: `[B, H_q, Q, D]`
/// - `k`: `[B, H_kv, K, D]`
/// - `v`: `[B, H_kv, K, D]`
/// - `bias`: optional additive attention bias of shape `[B, H_q, Q, K]` or broadcast `[B, 1, Q, K]`
///   or `[1, 1, 1, K]` (pass `None` for zero bias).
/// - `slot_idx`: optional `[Q]` query positions when `Q > 1` (paired with `col_ids: [K]` for
///   causal masking `col_ids[j] > slot_idx[i] => -1e9`, matching `_gqa_folded_attention`).
///
/// Returns `[B, H_q, Q, D]`.
#[allow(clippy::too_many_arguments)]
pub fn gqa_folded_attention_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    bias: Option<&[f32]>,
    slot_idx: Option<&[i64]>,
    col_ids: Option<&[i64]>,
    batch_size: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    seq_len: usize,
    kv_len: usize,
    head_dim: usize,
) -> Result<Vec<f32>, MathError> {
    validate_gqa_shapes(
        q.len(),
        k.len(),
        v.len(),
        bias.map(|b| b.len()),
        slot_idx.map(|s| s.len()),
        col_ids.map(|c| c.len()),
        batch_size,
        num_q_heads,
        num_kv_heads,
        seq_len,
        kv_len,
        head_dim,
    )?;

    let group = num_q_heads / num_kv_heads;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; batch_size * num_q_heads * seq_len * head_dim];
    let mut scores = vec![0.0f32; kv_len];
    let mut probs = vec![0.0f32; kv_len];

    for b in 0..batch_size {
        for kv in 0..num_kv_heads {
            let k_head_base = (b * num_kv_heads + kv) * kv_len * head_dim;
            let v_head_base = k_head_base;

            // Fold (group, seq_len) into `group * seq_len` rows sharing this KV head
            for g in 0..group {
                let hq = kv * group + g;
                for qi in 0..seq_len {
                    let q_base = ((b * num_q_heads + hq) * seq_len + qi) * head_dim;
                    let mut max_s = f32::NEG_INFINITY;

                    for ki in 0..kv_len {
                        let k_base = k_head_base + ki * head_dim;
                        let mut dot = 0.0f32;
                        for j in 0..head_dim {
                            dot += q[q_base + j] * k[k_base + j];
                        }
                        let mut s = dot * inv_sqrt_d;
                        let masked = if seq_len > 1 {
                            match (slot_idx, col_ids) {
                                (Some(si), Some(ci)) => ci[ki] > si[qi],
                                _ => false,
                            }
                        } else {
                            false
                        };
                        if masked {
                            s += -1e9f32;
                        } else if let Some(b_slice) = bias {
                            s += lookup_bias_f32(
                                b_slice,
                                b,
                                hq,
                                qi,
                                ki,
                                batch_size,
                                num_q_heads,
                                seq_len,
                                kv_len,
                            );
                        }
                        scores[ki] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }

                    let mut sum_exp = 0.0f32;
                    for ki in 0..kv_len {
                        let e = (scores[ki] - max_s).exp();
                        probs[ki] = e;
                        sum_exp += e;
                    }
                    let inv_sum = 1.0f32 / sum_exp;
                    for p in &mut probs {
                        *p *= inv_sum;
                    }

                    let out_base = q_base;
                    for j in 0..head_dim {
                        let mut acc = 0.0f32;
                        for ki in 0..kv_len {
                            acc += probs[ki] * v[v_head_base + ki * head_dim + j];
                        }
                        out[out_base + j] = acc;
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Exact `f64` oracle GQA-Folded attention (`Lux.Spec.Attention`).
#[allow(clippy::too_many_arguments)]
pub fn gqa_folded_attention_f64(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    bias: Option<&[f64]>,
    slot_idx: Option<&[i64]>,
    col_ids: Option<&[i64]>,
    batch_size: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    seq_len: usize,
    kv_len: usize,
    head_dim: usize,
) -> Result<Vec<f64>, MathError> {
    validate_gqa_shapes(
        q.len(),
        k.len(),
        v.len(),
        bias.map(|b| b.len()),
        slot_idx.map(|s| s.len()),
        col_ids.map(|c| c.len()),
        batch_size,
        num_q_heads,
        num_kv_heads,
        seq_len,
        kv_len,
        head_dim,
    )?;

    let group = num_q_heads / num_kv_heads;
    let inv_sqrt_d = 1.0f64 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f64; batch_size * num_q_heads * seq_len * head_dim];
    let mut scores = vec![0.0f64; kv_len];
    let mut probs = vec![0.0f64; kv_len];

    for b in 0..batch_size {
        for kv in 0..num_kv_heads {
            let k_head_base = (b * num_kv_heads + kv) * kv_len * head_dim;
            let v_head_base = k_head_base;

            for g in 0..group {
                let hq = kv * group + g;
                for qi in 0..seq_len {
                    let q_base = ((b * num_q_heads + hq) * seq_len + qi) * head_dim;
                    let mut max_s = f64::NEG_INFINITY;

                    for ki in 0..kv_len {
                        let k_base = k_head_base + ki * head_dim;
                        let mut dot = 0.0f64;
                        for j in 0..head_dim {
                            dot += q[q_base + j] * k[k_base + j];
                        }
                        let mut s = dot * inv_sqrt_d;
                        let masked = if seq_len > 1 {
                            match (slot_idx, col_ids) {
                                (Some(si), Some(ci)) => ci[ki] > si[qi],
                                _ => false,
                            }
                        } else {
                            false
                        };
                        if masked {
                            s += -1e9f64;
                        } else if let Some(b_slice) = bias {
                            s += lookup_bias_f64(
                                b_slice,
                                b,
                                hq,
                                qi,
                                ki,
                                batch_size,
                                num_q_heads,
                                seq_len,
                                kv_len,
                            );
                        }
                        scores[ki] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }

                    let mut sum_exp = 0.0f64;
                    for ki in 0..kv_len {
                        let e = (scores[ki] - max_s).exp();
                        probs[ki] = e;
                        sum_exp += e;
                    }
                    let inv_sum = 1.0f64 / sum_exp;
                    for p in &mut probs {
                        *p *= inv_sum;
                    }

                    let out_base = q_base;
                    for j in 0..head_dim {
                        let mut acc = 0.0f64;
                        for ki in 0..kv_len {
                            acc += probs[ki] * v[v_head_base + ki * head_dim + j];
                        }
                        out[out_base + j] = acc;
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Reference `repeat_interleave` SDPA in `f32` (explicitly materializing repeated K/V heads) for
/// differential verification against [`gqa_folded_attention_f32`].
#[allow(clippy::too_many_arguments)]
pub fn repeat_interleave_sdpa_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    bias: Option<&[f32]>,
    slot_idx: Option<&[i64]>,
    col_ids: Option<&[i64]>,
    batch_size: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    seq_len: usize,
    kv_len: usize,
    head_dim: usize,
) -> Result<Vec<f32>, MathError> {
    if num_kv_heads == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(MathError::InvalidParameter("num_q_heads must be a multiple of num_kv_heads"));
    }
    let group = num_q_heads / num_kv_heads;
    let mut k_rep = Vec::with_capacity(batch_size * num_q_heads * kv_len * head_dim);
    let mut v_rep = Vec::with_capacity(batch_size * num_q_heads * kv_len * head_dim);
    for b in 0..batch_size {
        for kv in 0..num_kv_heads {
            let start = (b * num_kv_heads + kv) * kv_len * head_dim;
            let end = start + kv_len * head_dim;
            for _ in 0..group {
                k_rep.extend_from_slice(&k[start..end]);
                v_rep.extend_from_slice(&v[start..end]);
            }
        }
    }
    gqa_folded_attention_f32(
        q,
        &k_rep,
        &v_rep,
        bias,
        slot_idx,
        col_ids,
        batch_size,
        num_q_heads,
        num_q_heads,
        seq_len,
        kv_len,
        head_dim,
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_gqa_shapes(
    q_len_flat: usize,
    k_len_flat: usize,
    v_len_flat: usize,
    bias_len: Option<usize>,
    slot_len: Option<usize>,
    col_len: Option<usize>,
    batch_size: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    seq_len: usize,
    kv_len: usize,
    head_dim: usize,
) -> Result<(), MathError> {
    if batch_size == 0
        || num_q_heads == 0
        || num_kv_heads == 0
        || seq_len == 0
        || kv_len == 0
        || head_dim == 0
    {
        return Err(MathError::InvalidParameter("all GQA dimensions must be > 0"));
    }
    if !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(MathError::InvalidParameter(
            "num_q_heads must be divisible by num_kv_heads",
        ));
    }
    if q_len_flat != batch_size * num_q_heads * seq_len * head_dim {
        return Err(MathError::ShapeMismatch("q length != B * H_q * Q * D"));
    }
    if k_len_flat != batch_size * num_kv_heads * kv_len * head_dim
        || v_len_flat != batch_size * num_kv_heads * kv_len * head_dim
    {
        return Err(MathError::ShapeMismatch("k/v length != B * H_kv * K * D"));
    }
    if let Some(bl) = bias_len {
        let full = batch_size * num_q_heads * seq_len * kv_len;
        let b1qk = batch_size * seq_len * kv_len;
        let b11k = batch_size * kv_len;
        if bl != full && bl != b1qk && bl != b11k && bl != kv_len {
            return Err(MathError::ShapeMismatch(
                "bias must have length B*H_q*Q*K, B*Q*K, B*K, or K",
            ));
        }
    }
    if let Some(sl) = slot_len {
        if sl != seq_len {
            return Err(MathError::ShapeMismatch("slot_idx length != seq_len"));
        }
    }
    if let Some(cl) = col_len {
        if cl != kv_len {
            return Err(MathError::ShapeMismatch("col_ids length != kv_len"));
        }
    }
    if slot_len.is_some() != col_len.is_some() {
        return Err(MathError::InvalidParameter(
            "slot_idx and col_ids must both be Some or both None",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn lookup_bias_f32(
    bias: &[f32],
    b: usize,
    hq: usize,
    qi: usize,
    ki: usize,
    batch_size: usize,
    num_q_heads: usize,
    seq_len: usize,
    kv_len: usize,
) -> f32 {
    if bias.len() == batch_size * num_q_heads * seq_len * kv_len {
        bias[((b * num_q_heads + hq) * seq_len + qi) * kv_len + ki]
    } else if bias.len() == batch_size * seq_len * kv_len {
        bias[(b * seq_len + qi) * kv_len + ki]
    } else if bias.len() == batch_size * kv_len {
        bias[b * kv_len + ki]
    } else {
        bias[ki]
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn lookup_bias_f64(
    bias: &[f64],
    b: usize,
    hq: usize,
    qi: usize,
    ki: usize,
    batch_size: usize,
    num_q_heads: usize,
    seq_len: usize,
    kv_len: usize,
) -> f64 {
    if bias.len() == batch_size * num_q_heads * seq_len * kv_len {
        bias[((b * num_q_heads + hq) * seq_len + qi) * kv_len + ki]
    } else if bias.len() == batch_size * seq_len * kv_len {
        bias[(b * seq_len + qi) * kv_len + ki]
    } else if bias.len() == batch_size * kv_len {
        bias[b * kv_len + ki]
    } else {
        bias[ki]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gqa_folded_matches_repeat_interleave_sdpa_bit_for_bit() {
        let (bsz, h_q, h_kv, q_len, kv_len, d) = (2, 8, 2, 3, 7, 16);
        let q: Vec<f32> = (0..bsz * h_q * q_len * d)
            .map(|i| (((i * 11 + 3) % 23) as f32 - 11.0) * 0.12)
            .collect();
        let k: Vec<f32> = (0..bsz * h_kv * kv_len * d)
            .map(|i| (((i * 7 + 5) % 19) as f32 - 9.0) * 0.15)
            .collect();
        let v: Vec<f32> = (0..bsz * h_kv * kv_len * d)
            .map(|i| (((i * 13 + 1) % 29) as f32 - 14.0) * 0.1)
            .collect();
        let bias: Vec<f32> = (0..kv_len).map(|i| if i == 6 { -1e9 } else { 0.0 }).collect();
        let slot_idx = [4i64, 5, 6];
        let col_ids = [0i64, 1, 2, 3, 4, 5, 6];

        let folded = gqa_folded_attention_f32(
            &q,
            &k,
            &v,
            Some(&bias),
            Some(&slot_idx),
            Some(&col_ids),
            bsz,
            h_q,
            h_kv,
            q_len,
            kv_len,
            d,
        )
        .unwrap();
        let repeated = repeat_interleave_sdpa_f32(
            &q,
            &k,
            &v,
            Some(&bias),
            Some(&slot_idx),
            Some(&col_ids),
            bsz,
            h_q,
            h_kv,
            q_len,
            kv_len,
            d,
        )
        .unwrap();

        assert_eq!(folded.len(), repeated.len());
        for (a, b) in folded.iter().zip(repeated.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Also check f64 oracle agrees closely with f32 folded
        let q64: Vec<f64> = q.iter().map(|&x| f64::from(x)).collect();
        let k64: Vec<f64> = k.iter().map(|&x| f64::from(x)).collect();
        let v64: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
        let b64: Vec<f64> = bias.iter().map(|&x| f64::from(x)).collect();
        let out64 = gqa_folded_attention_f64(
            &q64,
            &k64,
            &v64,
            Some(&b64),
            Some(&slot_idx),
            Some(&col_ids),
            bsz,
            h_q,
            h_kv,
            q_len,
            kv_len,
            d,
        )
        .unwrap();
        for (a, b) in folded.iter().zip(out64.iter()) {
            assert!((f64::from(*a) - *b).abs() < 1e-5);
        }
    }
}

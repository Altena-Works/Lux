//! Exact FP64 masked causal SDPA reference oracle (`engine/attention_ref.py`).
//!
//! Provides:
//! - [`causal_sdpa_reference_f64`]: General `[B, H_q, Q, D]` x `[B, H_kv, K, D]` exact FP64
//!   causal masked SDPA reference oracle (for verifying v0.9 & v0.8 engines).
//! - [`full_kv_attention_reference`]: Single-step pre-RoPE exact FP64 GQA oracle.
//! - [`ragged_photon_attention_reference`]: Single-step exact FP64 mixed-tier Ragged Attention over
//!   [`PageTable`] (`TIER_RAW` + `TIER_COARSE_16` with separated DC dot product).

use std::collections::BTreeMap;

use lux_math::rope::{apply_rope_partial, reconstruct_separated_dc_dot};
use lux_verified_core::descriptor::{unpack, TIER_RAW};

use crate::page_table::PageTable;
use crate::{KvError, RelBiasFn};

/// Exact FP64 masked causal Scaled Dot-Product Attention reference oracle.
///
/// - `q_rot`: `[B, H_q, Q, D]` post-RoPE queries (`f64`)
/// - `k_rot`: `[B, H_kv, K, D]` post-RoPE keys (`f64`)
/// - `v`: `[B, H_kv, K, D]` values (`f64`)
/// - `q_pos`: `[Q]`, `k_pos`: `[K]`
/// - `causal`: if `true`, masks any key with `k_pos[j] > q_pos[i]`
/// - `attn_sink`: optional `[H_q]` or `[B * H_q * Q]` sink logits
/// - `rel_bias_fn`: optional `(hq, q_pos, k_pos) -> bias`
/// - `additive_bias`: optional `[B, H_q, Q, K]` additive bias
#[allow(clippy::too_many_arguments)]
pub fn causal_sdpa_reference_f64(
    q_rot: &[f64],
    k_rot: &[f64],
    v: &[f64],
    q_pos: &[u64],
    k_pos: &[u64],
    batch_size: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    causal: bool,
    attn_sink: Option<&[f64]>,
    rel_bias_fn: Option<RelBiasFn<'_>>,
    additive_bias: Option<&[f64]>,
) -> Result<Vec<f64>, KvError> {
    let q_len = q_pos.len();
    let k_len = k_pos.len();
    if batch_size == 0 || num_q_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
        return Err(KvError::InvalidParameter(
            "batch_size, heads, and head_dim must be > 0",
        ));
    }
    if !num_q_heads.is_multiple_of(num_kv_heads) {
        return Err(KvError::InvalidParameter(
            "num_q_heads must be divisible by num_kv_heads",
        ));
    }
    if q_rot.len() != batch_size * num_q_heads * q_len * head_dim {
        return Err(KvError::ShapeMismatch("q_rot length != B * H_q * Q * D"));
    }
    if k_rot.len() != batch_size * num_kv_heads * k_len * head_dim
        || v.len() != batch_size * num_kv_heads * k_len * head_dim
    {
        return Err(KvError::ShapeMismatch("k_rot/v length != B * H_kv * K * D"));
    }
    if let Some(s) = attn_sink {
        if s.len() != num_q_heads && s.len() != batch_size * num_q_heads * q_len {
            return Err(KvError::ShapeMismatch(
                "attn_sink length must be H_q or B * H_q * Q",
            ));
        }
    }
    if let Some(ab) = additive_bias {
        if ab.len() != batch_size * num_q_heads * q_len * k_len {
            return Err(KvError::ShapeMismatch(
                "additive_bias length != B * H_q * Q * K",
            ));
        }
    }

    let group = num_q_heads / num_kv_heads;
    let inv_sqrt_d = 1.0f64 / (head_dim as f64).sqrt();
    let mut out = vec![0.0f64; batch_size * num_q_heads * q_len * head_dim];

    for b in 0..batch_size {
        for hq in 0..num_q_heads {
            let hkv = hq / group;
            let k_head_base = (b * num_kv_heads + hkv) * k_len * head_dim;
            for (qi, &qp) in q_pos.iter().enumerate() {
                let q_row = (b * num_q_heads + hq) * q_len + qi;
                let q_sl = &q_rot[q_row * head_dim..(q_row + 1) * head_dim];

                let mut logits = Vec::with_capacity(k_len);
                let mut valid = Vec::with_capacity(k_len);
                let mut max_l = f64::NEG_INFINITY;

                for (ki, &kp) in k_pos.iter().enumerate() {
                    if causal && kp > qp {
                        logits.push(f64::NEG_INFINITY);
                        valid.push(false);
                        continue;
                    }
                    let k_sl = &k_rot[k_head_base + ki * head_dim..k_head_base + (ki + 1) * head_dim];
                    let mut dot = 0.0f64;
                    for j in 0..head_dim {
                        dot += q_sl[j] * k_sl[j];
                    }
                    let mut l = dot * inv_sqrt_d;
                    if let Some(rb) = rel_bias_fn {
                        l += f64::from(rb(hq, qp, kp));
                    }
                    if let Some(ab) = additive_bias {
                        l += ab[q_row * k_len + ki];
                    }
                    if l > max_l {
                        max_l = l;
                    }
                    logits.push(l);
                    valid.push(true);
                }

                let sink_l = attn_sink.map(|s| {
                    if s.len() == num_q_heads {
                        s[hq]
                    } else {
                        s[q_row]
                    }
                });
                if let Some(sl) = sink_l {
                    if sl > max_l {
                        max_l = sl;
                    }
                }
                if !max_l.is_finite() {
                    continue;
                }

                let mut weights = vec![0.0f64; k_len];
                let mut denom = 0.0f64;
                for ki in 0..k_len {
                    if valid[ki] {
                        let w = (logits[ki] - max_l).exp();
                        weights[ki] = w;
                        denom += w;
                    }
                }
                if let Some(sl) = sink_l {
                    denom += (sl - max_l).exp();
                }
                if denom <= 0.0 {
                    continue;
                }

                let out_sl = &mut out[q_row * head_dim..(q_row + 1) * head_dim];
                for ki in 0..k_len {
                    if valid[ki] {
                        let p = weights[ki] / denom;
                        let v_sl = &v[k_head_base + ki * head_dim..k_head_base + (ki + 1) * head_dim];
                        for j in 0..head_dim {
                            out_sl[j] += p * v_sl[j];
                        }
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Exact Full-KV FP64 GQA attention reference for single query step `t` (`attention_ref.py:12-60`).
///
/// - `q_pre`: `[n_q_heads, head_dim]`
/// - `all_keys_pre`: `[n_kv_heads, T, head_dim]`
/// - `all_values`: `[n_kv_heads, T, head_dim]`
/// - `positions`: `[T]`
#[allow(clippy::too_many_arguments)]
pub fn full_kv_attention_reference(
    q_pre: &[f64],
    num_q_heads: usize,
    t: u64,
    all_keys_pre: &[f64],
    all_values: &[f64],
    positions: &[u64],
    page_table: &PageTable,
    attn_sink_logits: Option<&[f64]>,
) -> Result<Vec<f64>, KvError> {
    let n_kv = page_table.num_kv_heads();
    let d = page_table.spec().head_dim;
    let seq_len = positions.len();
    if !num_q_heads.is_multiple_of(n_kv) {
        return Err(KvError::InvalidParameter(
            "num_q_heads must be divisible by num_kv_heads",
        ));
    }
    if q_pre.len() != num_q_heads * d
        || all_keys_pre.len() != n_kv * seq_len * d
        || all_values.len() != n_kv * seq_len * d
    {
        return Err(KvError::ShapeMismatch("input tensor shape mismatch"));
    }

    let spec = page_table.spec();
    let omega = page_table.omega();

    let mut q_rot = Vec::with_capacity(num_q_heads * d);
    for hq in 0..num_q_heads {
        q_rot.extend_from_slice(&apply_rope_partial(
            &q_pre[hq * d..(hq + 1) * d],
            t as f64,
            spec,
            Some(omega),
        )?);
    }

    let mut k_rot = Vec::with_capacity(n_kv * seq_len * d);
    for hkv in 0..n_kv {
        for (ti, &pos) in positions.iter().enumerate() {
            let off = (hkv * seq_len + ti) * d;
            k_rot.extend_from_slice(&apply_rope_partial(
                &all_keys_pre[off..off + d],
                pos as f64,
                spec,
                Some(omega),
            )?);
        }
    }

    causal_sdpa_reference_f64(
        &q_rot,
        &k_rot,
        all_values,
        &[t],
        positions,
        1,
        num_q_heads,
        n_kv,
        d,
        false,
        attn_sink_logits,
        None,
        None,
    )
}

/// Exact FP64 Ragged Attention over Sink + Mixed-Tier `PageTable` + Staging Tail
/// (`attention_ref.py:63-183`).
///
/// Returns `(out[n_q_heads * head_dim], comp_block_max_attn)`.
pub fn ragged_photon_attention_reference(
    q_pre: &[f64],
    num_q_heads: usize,
    t: u64,
    page_table: &PageTable,
    delta_tier_bias: Option<&[f64]>, // [n_q_heads * 4]
    attn_sink_logits: Option<&[f64]>,
) -> Result<(Vec<f64>, BTreeMap<usize, f64>), KvError> {
    let n_kv = page_table.num_kv_heads();
    let d = page_table.spec().head_dim;
    if !num_q_heads.is_multiple_of(n_kv) {
        return Err(KvError::InvalidParameter(
            "num_q_heads must be divisible by num_kv_heads",
        ));
    }
    if q_pre.len() != num_q_heads * d {
        return Err(KvError::ShapeMismatch("q_pre length != num_q_heads * head_dim"));
    }
    if let Some(dtb) = delta_tier_bias {
        if dtb.len() != num_q_heads * 4 {
            return Err(KvError::ShapeMismatch("delta_tier_bias length != num_q_heads * 4"));
        }
    }
    let group = num_q_heads / n_kv;
    let spec = page_table.spec();
    let omega = page_table.omega();
    let m_pairs = spec.num_pairs();
    let inv_sqrt_d = 1.0f64 / (d as f64).sqrt();

    let (sink_k, sink_v, sink_pos) = page_table.get_sink_raw();
    let (tail_k, tail_v, tail_pos) = page_table.get_tail_raw();
    let mut out = vec![0.0f64; num_q_heads * d];
    let mut comp_block_max_attn: BTreeMap<usize, f64> = BTreeMap::new();

    for hq in 0..num_q_heads {
        let hkv = hq / group;
        let q_h = &q_pre[hq * d..(hq + 1) * d];
        let q_rot_h = apply_rope_partial(q_h, t as f64, spec, Some(omega))?;

        let mut logits: Vec<f64> = Vec::new();
        let mut vals: Vec<&[f64]> = Vec::new();
        let mut comp_ranges: Vec<(usize, usize, usize)> = Vec::new();

        // 1. Pinned Sink (Raw)
        for (ti, &sp) in sink_pos.iter().enumerate() {
            let off = (hkv * sink_pos.len() + ti) * d;
            let kr = apply_rope_partial(&sink_k[off..off + d], sp as f64, spec, Some(omega))?;
            let dot: f64 = kr.iter().zip(q_rot_h.iter()).map(|(a, b)| a * b).sum();
            logits.push(dot * inv_sqrt_d);
            vals.push(&sink_v[off..off + d]);
        }

        // 2. Closed blocks via 64-bit PageDesc
        for (bid, &word) in page_table.raw_descriptors().iter().enumerate() {
            let desc = unpack(word);
            let phys_id = desc.phys as usize;
            if desc.tier == TIER_RAW {
                let raw = page_table
                    .raw_block(phys_id)
                    .ok_or(KvError::OutOfRange("missing raw backing for TIER_RAW block"))?;
                let c_b = raw.positions.len();
                for (ti, &rp) in raw.positions.iter().enumerate() {
                    let off = (hkv * c_b + ti) * d;
                    let kr = apply_rope_partial(
                        &raw.keys_pre[off..off + d],
                        rp as f64,
                        spec,
                        Some(omega),
                    )?;
                    let dot: f64 = kr.iter().zip(q_rot_h.iter()).map(|(a, b)| a * b).sum();
                    logits.push(dot * inv_sqrt_d);
                    vals.push(&raw.values[off..off + d]);
                }
            } else {
                let rec = page_table
                    .compressed_block(phys_id)
                    .ok_or(KvError::OutOfRange("missing compressed record for block"))?;
                let bias_t = delta_tier_bias.map_or(0.0, |dtb| dtb[hq * 4 + (desc.tier as usize)]);
                let mu_h = &page_table.mu_k()[hkv * d..(hkv + 1) * d];
                let start_idx = logits.len();

                let dot1 = reconstruct_separated_dc_dot(
                    q_h,
                    t as f64,
                    &rec.k1_rel[hkv * d..(hkv + 1) * d],
                    rec.p_bar,
                    mu_h,
                    &rec.psi1_cos[hkv * m_pairs..(hkv + 1) * m_pairs],
                    &rec.psi1_sin[hkv * m_pairs..(hkv + 1) * m_pairs],
                    spec,
                    Some(omega),
                )?;
                let l1 = dot1 * inv_sqrt_d + rec.m1[hkv].ln() + bias_t;
                logits.push(l1);
                vals.push(&rec.v1[hkv * d..(hkv + 1) * d]);

                if rec.dual_slot {
                    if let (Some(k2), Some(v2), Some(pc2), Some(ps2), Some(m2)) = (
                        rec.k2_rel.as_ref(),
                        rec.v2.as_ref(),
                        rec.psi2_cos.as_ref(),
                        rec.psi2_sin.as_ref(),
                        rec.m2.as_ref(),
                    ) {
                        let dot2 = reconstruct_separated_dc_dot(
                            q_h,
                            t as f64,
                            &k2[hkv * d..(hkv + 1) * d],
                            rec.p_bar,
                            mu_h,
                            &pc2[hkv * m_pairs..(hkv + 1) * m_pairs],
                            &ps2[hkv * m_pairs..(hkv + 1) * m_pairs],
                            spec,
                            Some(omega),
                        )?;
                        let l2 = dot2 * inv_sqrt_d + m2[hkv].ln() + bias_t;
                        logits.push(l2);
                        vals.push(&v2[hkv * d..(hkv + 1) * d]);
                    }
                }
                comp_ranges.push((bid, start_idx, logits.len()));
            }
        }

        // 3. Tier-0 Staging Tail (Raw)
        for (ti, &tp) in tail_pos.iter().enumerate() {
            let off = (hkv * tail_pos.len() + ti) * d;
            let kr = apply_rope_partial(&tail_k[off..off + d], tp as f64, spec, Some(omega))?;
            let dot: f64 = kr.iter().zip(q_rot_h.iter()).map(|(a, b)| a * b).sum();
            logits.push(dot * inv_sqrt_d);
            vals.push(&tail_v[off..off + d]);
        }

        let mut max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if let Some(s) = attn_sink_logits {
            max_l = max_l.max(s[hq]);
        }
        let mut exps: Vec<f64> = logits.iter().map(|&l| (l - max_l).exp()).collect();
        let mut denom: f64 = exps.iter().copied().sum();
        if let Some(s) = attn_sink_logits {
            denom += (s[hq] - max_l).exp();
        }
        for e in &mut exps {
            *e /= denom;
        }
        let out_sl = &mut out[hq * d..(hq + 1) * d];
        for (p, v_sl) in exps.iter().zip(vals.iter()) {
            for j in 0..d {
                out_sl[j] += p * v_sl[j];
            }
        }
        for (bid, i0, i1) in comp_ranges {
            let w_max = exps[i0..i1]
                .iter()
                .copied()
                .fold(0.0f64, f64::max);
            let entry = comp_block_max_attn.entry(bid).or_insert(0.0);
            if w_max > *entry {
                *entry = w_max;
            }
        }
    }

    Ok((out, comp_block_max_attn))
}

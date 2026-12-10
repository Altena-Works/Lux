//! Comprehensive unit & integration invariant tests for `lux-kv`:
//! - Strict chunked prefill causality (exact `0.0` diff on prefix when future tokens change across
//!   dense, sparse, and pure-merged modes)
//! - Exact zero double counting (`block_size = 1` and `dual_slot = true`)
//! - 2-stage hierarchical routing uniqueness & recall with remainder parent
//! - Chan parallel variance associativity & 2nd-order cumulant recovery
//! - v0.8 Ragged rollback, selective `k8v4`, D7 direct `E`, D8 decode clock, D9 separated gate,
//!   D13 `B=1`, Zero-Breaker convex hull check at 1M positions, and FP64 oracle parity
//! - SemigroupCompactor Sched A/B/C3 & residual parent recomposition
//! - EvidenceRefresh elastic budget, multilayer fusion, length-scaled gate, boundary snapping
//! - PhotonLayerAdapter `tau <= 0` validation & binary / safetensors roundtrip
//! - PageTable `PageDesc` & Circuit Breaker & mass conservation

use std::collections::{BTreeMap, BTreeSet};

use lux_kv::adapter::{
    validate_non_positive_gate, validate_positive_tau, PhotonLayerAdapter,
};
use lux_kv::attention_ref::{
    causal_sdpa_reference_f64, full_kv_attention_reference, ragged_photon_attention_reference,
};
use lux_kv::evidence_refresh::{
    build_cyclic_mcq_shifts, build_evidence_refresh_token_ids, calibrate_mcq_choice_logits_pmi,
    compute_elastic_refresh_budget, compute_length_scaled_bg_gate, fuse_multilayer_block_scores,
    group_contiguous_block_spans, snap_span_to_boundary, RefreshSpanConfig, TokenPieceInfo,
};
use lux_kv::page_table::{PageTable, PageTableConfig};
use lux_kv::photon_semigroup::{PhotonSemigroupConfig, PhotonSemigroupPagedKVCache};
use lux_kv::ragged::{BackingFormat, RaggedConfig, RaggedKVCache};
use lux_kv::semigroup_v08::{ResidualParent, SemigroupCompactor};
use lux_kv::turboquant_cache::TurboQuantLayerCache;
use lux_kv::upper_bound::{UpperBoundConfig, UpperBoundPagedKVCache};
use lux_kv::KvError;

use lux_math::convex_guard::audit_breaker_margin;
use lux_math::rope::{apply_rope_partial, yarn_frequencies, RoPESpec};
use lux_math::semigroup_v09::{
    build_photon_block_summary, cumulant_block_logit, merge_photon_summaries_semigroup,
    BlockMoments, SummaryPrecision,
};
use lux_math::turboquant::TurboQuantCodec;
use lux_math::upper_bound::{DigestPrecision, UpperBoundMode};
use lux_verified_core::descriptor::{FLAG_CIRCUIT_PROMOTED, TIER_COARSE_16, TIER_RAW};
use lux_verified_core::quant_pack::TqFmt;
use lux_verified_core::state_machine::{
    ps_bg_mass, ps_contributions, ps_is_dual, ps_slots_per_block, BgMode, LeafSrc, PsBranch,
};

fn det_vec_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / ((1u32 << 31) as f32) * 2.0 - 1.0;
        out.push(u * scale);
    }
    out
}

fn det_vec_f64(len: usize, seed: u64, scale: f64) -> Vec<f64> {
    det_vec_f32(len, seed, scale as f32)
        .into_iter()
        .map(f64::from)
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Strict chunked prefill causality (exact 0.0 diff across dense/sparse/pure-merged)
// ---------------------------------------------------------------------------

#[test]
fn strict_chunked_prefill_causality_exact_zero_diff_all_modes() {
    let (bsz, h_q, h_kv, seq_len, d) = (1, 4, 2, 48, 8);
    let cut = 20usize; // modify tokens [cut..seq_len) in Q, K, and V!
    let pos: Vec<u64> = (0..seq_len as u64).collect();

    let q_a = det_vec_f32(bsz * h_q * seq_len * d, 101, 0.8);
    let k_a = det_vec_f32(bsz * h_kv * seq_len * d, 202, 0.8);
    let v_a = det_vec_f32(bsz * h_kv * seq_len * d, 303, 0.8);

    let mut q_b = q_a.clone();
    let mut k_b = k_a.clone();
    let mut v_b = v_a.clone();
    // Perturb ALL future tokens t >= cut aggressively
    for h in 0..h_q {
        for t in cut..seq_len {
            for j in 0..d {
                q_b[(h * seq_len + t) * d + j] += 5.0;
            }
        }
    }
    for h in 0..h_kv {
        for t in cut..seq_len {
            for j in 0..d {
                k_b[(h * seq_len + t) * d + j] -= 7.5;
                v_b[(h * seq_len + t) * d + j] += 11.0;
            }
        }
    }

    let modes: &[(&str, Option<usize>, bool, bool)] = &[
        ("dense_single", None, false, false),
        ("dense_dual", None, true, false),
        ("sparse_single", Some(2), false, false),
        ("sparse_dual", Some(2), true, false),
        ("pure_merged_single", Some(0), false, false),
        ("pure_merged_dual", Some(0), true, true),
    ];

    for &(label, top_k, dual_slot, drop_raw) in modes {
        let cfg = PhotonSemigroupConfig {
            block_size: 4,
            parent_group: 2,
            sink_tokens: 4,
            recent_window: 8,
            dual_slot,
            bg_mode: BgMode::Cumulant,
            cumulant_clip: 4.0,
            tau_bg: -0.1,
            parent_beam: 2,
            hier_min_blocks: 4,
            use_hierarchical_routing: true,
            drop_raw_backing: drop_raw,
            summary_precision: SummaryPrecision::F32,
            codec: None,
        };
        let mut cache_a = PhotonSemigroupPagedKVCache::new(cfg.clone()).unwrap();
        let mut cache_b = PhotonSemigroupPagedKVCache::new(cfg).unwrap();

        cache_a.append(&k_a, &v_a, &pos, bsz, h_kv, d).unwrap();
        cache_b.append(&k_b, &v_b, &pos, bsz, h_kv, d).unwrap();

        let out_a = cache_a
            .attention_forward(&q_a, &pos, bsz, h_q, top_k, true, None, None)
            .unwrap();
        let out_b = cache_b
            .attention_forward(&q_b, &pos, bsz, h_q, top_k, true, None, None)
            .unwrap();

        let mut max_prefix_diff = 0.0f32;
        for h in 0..h_q {
            for t in 0..cut {
                for j in 0..d {
                    let idx = (h * seq_len + t) * d + j;
                    let diff = (out_a[idx] - out_b[idx]).abs();
                    if diff > max_prefix_diff {
                        max_prefix_diff = diff;
                    }
                }
            }
        }
        assert_eq!(
            max_prefix_diff, 0.0,
            "causality violation in mode {label}: max prefix diff = {max_prefix_diff}"
        );
    }

    // Also verify UpperBoundPagedKVCache (dense & sparse) and TurboQuantLayerCache causality
    for &top_k_pages in &[None, Some(2usize)] {
        let ub_cfg = UpperBoundConfig {
            page_size: 4,
            sink_tokens: 4,
            recent_window: 8,
            digest_mode: UpperBoundMode::AabbCapBall,
            digest_precision: DigestPrecision::F32,
            parent_group: 2,
            top_parents: 2,
            hier_min_pages: 4,
            codec: None,
        };
        let mut ub_a = UpperBoundPagedKVCache::new(ub_cfg.clone()).unwrap();
        let mut ub_b = UpperBoundPagedKVCache::new(ub_cfg).unwrap();
        ub_a.append(&k_a, &v_a, &pos, bsz, h_kv, d).unwrap();
        ub_b.append(&k_b, &v_b, &pos, bsz, h_kv, d).unwrap();
        let oa = ub_a
            .attention_forward(&q_a, &pos, bsz, h_q, top_k_pages, None, true, None, None)
            .unwrap();
        let ob = ub_b
            .attention_forward(&q_b, &pos, bsz, h_q, top_k_pages, None, true, None, None)
            .unwrap();
        for h in 0..h_q {
            for t in 0..cut {
                for j in 0..d {
                    let idx = (h * seq_len + t) * d + j;
                    assert_eq!(oa[idx], ob[idx], "UpperBound causality violation at t={t}");
                }
            }
        }
    }

    let codec = TurboQuantCodec::new_seeded(d, TqFmt::Tq4V4, 42).unwrap();
    let mut tq_a = TurboQuantLayerCache::new(codec.clone(), 4, 8, 8).unwrap();
    let mut tq_b = TurboQuantLayerCache::new(codec, 4, 8, 8).unwrap();
    tq_a.append(&k_a, &v_a, &pos, bsz, h_kv, ).unwrap();
    tq_b.append(&k_b, &v_b, &pos, bsz, h_kv, ).unwrap();
    let to_a = tq_a.attention_forward(&q_a, &pos, bsz, h_q, true).unwrap();
    let to_b = tq_b.attention_forward(&q_b, &pos, bsz, h_q, true).unwrap();
    for h in 0..h_q {
        for t in 0..cut {
            for j in 0..d {
                let idx = (h * seq_len + t) * d + j;
                assert_eq!(to_a[idx], to_b[idx], "TurboQuant causality violation at t={t}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Exact zero double counting (`block_size = 1` and `dual_slot = true`)
// ---------------------------------------------------------------------------

#[test]
fn zero_double_counting_block_size_1_and_dual_slot() {
    let (bsz, h_q, h_kv, seq_len, d) = (1, 2, 1, 24, 8);
    let pos: Vec<u64> = (0..seq_len as u64).collect();
    let k = det_vec_f32(bsz * h_kv * seq_len * d, 11, 0.7);
    let v = det_vec_f32(bsz * h_kv * seq_len * d, 22, 0.7);
    let q = det_vec_f32(bsz * h_q * d, 33, 0.7);

    // Case A: block_size = 1 with dual_slot = true -> must collapse to 1 slot, mass=1, variance=0!
    // Therefore dense, sparse (any top_k), and pure-merged MUST ALL produce identical exact SDPA output!
    assert!(!ps_is_dual(true, 1));
    assert_eq!(ps_slots_per_block(true, 1), 1);
    assert_eq!(ps_bg_mass(true, 1), 1);

    let cfg1 = PhotonSemigroupConfig {
        block_size: 1,
        parent_group: 4,
        sink_tokens: 2,
        recent_window: 4,
        dual_slot: true,
        bg_mode: BgMode::Cumulant,
        cumulant_clip: 4.0,
        tau_bg: 0.0,
        parent_beam: 2,
        hier_min_blocks: 100,
        use_hierarchical_routing: false,
        drop_raw_backing: false,
        summary_precision: SummaryPrecision::F32,
        codec: None,
    };
    let mut cache1 = PhotonSemigroupPagedKVCache::new(cfg1).unwrap();
    cache1.append(&k, &v, &pos, bsz, h_kv, d).unwrap();
    assert_eq!(cache1.num_blocks(), seq_len - 2 - 4);
    assert!(!cache1.leaf_summary().unwrap().unwrap().is_dual_slot());

    let out_dense = cache1
        .attention_forward(&q, &[seq_len as u64], bsz, h_q, None, true, None, None)
        .unwrap();
    let out_sparse = cache1
        .attention_forward(&q, &[seq_len as u64], bsz, h_q, Some(5), true, None, None)
        .unwrap();
    let out_merged = cache1
        .attention_forward(&q, &[seq_len as u64], bsz, h_q, Some(0), true, None, None)
        .unwrap();

    // Compare all three against exact FP64 SDPA oracle
    let q64: Vec<f64> = q.iter().map(|&x| f64::from(x)).collect();
    let k64: Vec<f64> = k.iter().map(|&x| f64::from(x)).collect();
    let v64: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
    let oracle = causal_sdpa_reference_f64(
        &q64,
        &k64,
        &v64,
        &[seq_len as u64],
        &pos,
        bsz,
        h_q,
        h_kv,
        d,
        true,
        None,
        None,
        None,
    )
    .unwrap();

    for i in 0..oracle.len() {
        assert!((f64::from(out_dense[i]) - oracle[i]).abs() < 1e-6);
        assert!(
            (f64::from(out_sparse[i]) - oracle[i]).abs() < 1e-6,
            "sparse block_size=1 mismatch (double counting?): {} vs {}",
            out_sparse[i],
            oracle[i]
        );
        assert!(
            (f64::from(out_merged[i]) - oracle[i]).abs() < 1e-6,
            "pure-merged block_size=1 mismatch: {} vs {}",
            out_merged[i],
            oracle[i]
        );
    }

    // Case B: block_size = 2 with dual_slot = true -> peak has mass 1, residual has mass 1, var=0!
    // Each 2-token block splits into the EXACT 2 original tokens (peak + the other 1 token)!
    // So pure-merged, sparse, and dense MUST ALSO match exact FP64 SDPA with zero double counting!
    assert!(ps_is_dual(true, 2));
    assert_eq!(ps_slots_per_block(true, 2), 2);
    assert_eq!(ps_bg_mass(true, 2), 1);

    let cfg2 = PhotonSemigroupConfig {
        block_size: 2,
        parent_group: 2,
        sink_tokens: 2,
        recent_window: 4,
        dual_slot: true,
        bg_mode: BgMode::Cumulant,
        cumulant_clip: 4.0,
        tau_bg: 0.0,
        parent_beam: 2,
        hier_min_blocks: 100,
        use_hierarchical_routing: false,
        drop_raw_backing: false,
        summary_precision: SummaryPrecision::F32,
        codec: None,
    };
    let mut cache2 = PhotonSemigroupPagedKVCache::new(cfg2).unwrap();
    cache2.append(&k, &v, &pos, bsz, h_kv, d).unwrap();
    assert!(cache2.leaf_summary().unwrap().unwrap().is_dual_slot());

    let o2_sparse = cache2
        .attention_forward(&q, &[seq_len as u64], bsz, h_q, Some(3), true, None, None)
        .unwrap();
    let o2_merged = cache2
        .attention_forward(&q, &[seq_len as u64], bsz, h_q, Some(0), true, None, None)
        .unwrap();
    for i in 0..oracle.len() {
        assert!(
            (f64::from(o2_sparse[i]) - oracle[i]).abs() < 1e-5,
            "dual_slot block_size=2 sparse mismatch: {} vs {}",
            o2_sparse[i],
            oracle[i]
        );
        assert!(
            (f64::from(o2_merged[i]) - oracle[i]).abs() < 1e-5,
            "dual_slot block_size=2 pure-merged mismatch: {} vs {}",
            o2_merged[i],
            oracle[i]
        );
    }

    // Verified partition check via lux_verified_core::state_machine::ps_contributions
    let contribs = ps_contributions(&PsBranch::Sparse(vec![1, 4, 7]), BgMode::Cumulant, 9);
    let mut seen_blocks = BTreeSet::new();
    let mut raw_count = 0usize;
    let mut summ_count = 0usize;
    for (bid, src) in contribs {
        assert!(seen_blocks.insert(bid), "block {bid} double-counted!");
        match src {
            LeafSrc::Raw => raw_count += 1,
            LeafSrc::Summary => summ_count += 1,
        }
    }
    assert_eq!(seen_blocks.len(), 9);
    assert_eq!(raw_count, 3);
    assert_eq!(summ_count, 6);
}

// ---------------------------------------------------------------------------
// 3. 2-stage hierarchical routing uniqueness & recall with remainder parent
// ---------------------------------------------------------------------------

#[test]
fn hierarchical_routing_uniqueness_and_remainder_parent_recall() {
    let (bsz, h_q, h_kv, d) = (1, 4, 2, 8);
    let block_size = 4usize;
    let num_blocks = 33usize; // G=4 -> 9 parents: 8 full [0..32) + 1 remainder parent [32..33)!
    let total_toks = num_blocks * block_size;
    let pos: Vec<u64> = (0..total_toks as u64).collect();

    let mut k = det_vec_f32(bsz * h_kv * total_toks * d, 505, 0.25);
    let v = det_vec_f32(bsz * h_kv * total_toks * d, 606, 0.5);
    let q = vec![1.0f32; bsz * h_q * d];

    // Plant a strong needle key inside the REMAINDER parent (block 32, token 32*4 + 1)
    // and another strong needle in block 7 (parent 1) for both KV heads
    for kv in 0..h_kv {
        for &needle_blk in &[32usize, 7usize] {
            let tok = needle_blk * block_size + 1;
            let base = (kv * total_toks + tok) * d;
            for j in 0..d {
                k[base + j] = 12.0;
            }
        }
    }

    let cfg = PhotonSemigroupConfig {
        block_size,
        parent_group: 4,
        sink_tokens: 0,
        recent_window: 0,
        dual_slot: false,
        bg_mode: BgMode::Cumulant,
        cumulant_clip: 4.0,
        tau_bg: 0.0,
        parent_beam: 2,
        hier_min_blocks: 8, // trigger 2-stage hierarchical routing!
        use_hierarchical_routing: true,
        drop_raw_backing: false,
        summary_precision: SummaryPrecision::Bf16,
        codec: None,
    };
    let mut cache = PhotonSemigroupPagedKVCache::new(cfg).unwrap();
    cache.append(&k, &v, &pos, bsz, h_kv, d).unwrap();
    assert_eq!(cache.num_blocks(), 33);
    assert_eq!(cache.parent_summary().unwrap().unwrap().num_blocks, 9);

    let sel = cache
        .select_topk_blocks_hierarchical(&q, bsz, h_q, 1, 4, false)
        .unwrap();
    assert_eq!(sel.len(), h_kv);
    for (kv, ids) in sel.iter().enumerate() {
        assert_eq!(ids.len(), 4);
        // Uniqueness: valid_mask dedup ensures ZERO duplicates even when remainder parent is picked!
        let uniq: BTreeSet<usize> = ids.iter().copied().collect();
        assert_eq!(uniq.len(), 4, "duplicate leaf IDs in head {kv}: {ids:?}");
        assert!(ids.contains(&32), "remainder parent needle (blk 32) missed in head {kv}: {ids:?}");
        assert!(ids.contains(&7), "regular parent needle (blk 7) missed in head {kv}: {ids:?}");
    }
}

// ---------------------------------------------------------------------------
// 4. Chan parallel variance associativity & 2nd-order cumulant recovery
// ---------------------------------------------------------------------------

#[test]
fn chan_variance_associativity_and_cumulant_recovery() {
    let d = 8;
    let k1 = det_vec_f64(5 * d, 1, 1.5);
    let v1 = det_vec_f64(5 * d, 2, 1.0);
    let k2 = det_vec_f64(7 * d, 3, 1.5);
    let v2 = det_vec_f64(7 * d, 4, 1.0);
    let k3 = det_vec_f64(4 * d, 5, 1.5);
    let v3 = det_vec_f64(4 * d, 6, 1.0);

    let m1 = BlockMoments::build(&k1, &v1, 5, d).unwrap();
    let m2 = BlockMoments::build(&k2, &v2, 7, d).unwrap();
    let m3 = BlockMoments::build(&k3, &v3, 4, d).unwrap();

    let lhs = m1.merge(&m2).unwrap().merge(&m3).unwrap();
    let rhs = m1.merge(&m2.merge(&m3).unwrap()).unwrap();
    let mut ka = Vec::new();
    ka.extend_from_slice(&k1);
    ka.extend_from_slice(&k2);
    ka.extend_from_slice(&k3);
    let mut va = Vec::new();
    va.extend_from_slice(&v1);
    va.extend_from_slice(&v2);
    va.extend_from_slice(&v3);
    let direct = BlockMoments::build(&ka, &va, 16, d).unwrap();

    for j in 0..d {
        assert!((lhs.mu_k[j] - rhs.mu_k[j]).abs() < 1e-12);
        assert!((lhs.var_k[j] - rhs.var_k[j]).abs() < 1e-12);
        assert!((lhs.mu_k[j] - direct.mu_k[j]).abs() < 1e-12);
        assert!((lhs.var_k[j] - direct.var_k[j]).abs() < 1e-12);
        assert!((lhs.mean_v[j] - direct.mean_v[j]).abs() < 1e-12);
    }

    // 2nd-order cumulant recovery: compare exact LSE of a high-variance block vs Jensen vs Cumulant
    let k_blk_f32: Vec<f32> = ka.iter().map(|&x| x as f32).collect();
    let v_blk_f32: Vec<f32> = va.iter().map(|&x| x as f32).collect();
    let summ = build_photon_block_summary(
        &k_blk_f32,
        &v_blk_f32,
        1,
        1,
        1,
        16,
        d,
        false,
        SummaryPrecision::F32,
    )
    .unwrap();
    let q = det_vec_f32(d, 99, 1.2);
    let inv_sqrt_d = 1.0f64 / (d as f64).sqrt();
    let exact_logits: Vec<f64> = (0..16)
        .map(|t| {
            let dot: f64 = (0..d)
                .map(|j| f64::from(q[j]) * ka[t * d + j])
                .sum();
            dot * inv_sqrt_d
        })
        .collect();
    let max_l = exact_logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exact_lse = max_l + exact_logits.iter().map(|&s| (s - max_l).exp()).sum::<f64>().ln();

    let ell_jensen = f64::from(
        cumulant_block_logit(&q, &summ.mu_k, &summ.var_k, 16.0, 0.0, 0.0).unwrap(),
    );
    let ell_cumulant = f64::from(
        cumulant_block_logit(&q, &summ.mu_k, &summ.var_k, 16.0, 4.0, 0.0).unwrap(),
    );
    assert!(ell_jensen <= exact_lse + 1e-5, "Jensen must lower-bound exact LSE");
    assert!(ell_cumulant > ell_jensen, "2nd-order cumulant must recover sag above Jensen");
    assert!(
        (ell_cumulant - exact_lse).abs() < (ell_jensen - exact_lse).abs(),
        "cumulant logit ({ell_cumulant}) should be closer to exact LSE ({exact_lse}) than Jensen ({ell_jensen})"
    );

    // Multi-chunk incremental merge == single-shot summary
    let s_4 = build_photon_block_summary(
        &k_blk_f32,
        &v_blk_f32,
        1,
        1,
        4,
        4,
        d,
        true,
        SummaryPrecision::F32,
    )
    .unwrap();
    let merged_1 = merge_photon_summaries_semigroup(&s_4, 4).unwrap();
    for j in 0..d {
        assert!((merged_1.mu_k[j] - summ.mu_k[j]).abs() < 1e-5);
        assert!((merged_1.var_k[j] - summ.var_k[j]).abs() < 1e-4);
    }
}

// ---------------------------------------------------------------------------
// 5. v0.8 RaggedKVCache: D7, D8, D9, D13, rollback, selective k8v4, Zero-Breaker, FP64 parity
// ---------------------------------------------------------------------------

#[test]
fn v08_ragged_rollback_k8v4_d7_d8_d9_d13_zero_breaker_and_oracle_parity() {
    let spec = RoPESpec::new(16, 8, 1_000_000.0).unwrap();
    let omega = yarn_frequencies(&spec).unwrap();
    let (h_q, h_kv, d) = (4, 2, 16);

    let mut adapter = PhotonLayerAdapter::new(3, h_q, h_kv, spec.clone(), 8).unwrap();
    let mu_k = det_vec_f64(h_kv * d, 10, 0.3);
    let mu_v = det_vec_f64(h_kv * d, 20, 0.3);
    adapter.set_centroids(mu_k.clone(), mu_v.clone()).unwrap();
    // Enforce non-positive gate check & positive tau check
    assert!(matches!(adapter.set_tau_bg(0.5), Err(KvError::InvalidTau(_))));
    assert!(matches!(validate_non_positive_gate(0.01), Err(KvError::InvalidTau(_))));
    assert!(matches!(validate_positive_tau(0.0), Err(KvError::InvalidTau(_))));
    assert!(matches!(validate_positive_tau(-1.0), Err(KvError::InvalidTau(_))));
    adapter.set_tau_bg(0.0).unwrap();

    // Binary roundtrip & Safetensors loader roundtrip
    let bin = adapter.to_bytes().unwrap();
    let adp2 = PhotonLayerAdapter::from_bytes(&bin).unwrap();
    assert_eq!(adp2.mu_k, adapter.mu_k);
    assert_eq!(adp2.layer_id, 3);

    // Build a minimal valid Safetensors payload with F32 mu_k
    let new_mu_k: Vec<f32> = (0..h_kv * d).map(|i| (i as f32) * 0.05).collect();
    let hdr = format!(
        "{{\"layers.3.mu_k\":{{\"dtype\":\"F32\",\"shape\":[{},{}],\"data_offsets\":[0,{}]}}}}\n",
        h_kv,
        d,
        new_mu_k.len() * 4
    );
    let mut st_bytes = Vec::new();
    st_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(hdr.as_bytes());
    for &x in &new_mu_k {
        st_bytes.extend_from_slice(&x.to_le_bytes());
    }
    let mut adp3 = adp2.clone();
    assert_eq!(adp3.load_from_safetensors_bytes(&st_bytes).unwrap(), 1);
    assert!((adp3.mu_k[1] - 0.05).abs() < 1e-7);

    // Build RaggedKVCache with k8v4 backing + Semigroup compact_group = 2
    let cfg = RaggedConfig {
        block_size: 4,
        sink_tokens: 2,
        recent_window_tokens: 4, // 1 recent raw block
        dual_slot: true,
        hysteresis_ttl: 3,
        breaker_thresh: 0.45,
        breaker_consecutive: 2,
        backing_format: BackingFormat::K8V4,
        backing_quant_group_size: 8,
        compact_group: 2,
    };
    let mut rkv = RaggedKVCache::new(cfg, adapter.clone()).unwrap();

    // D13: batch_size != 1 must be rejected!
    let k_dummy = vec![0.0; 2 * h_kv * 2 * d];
    assert!(matches!(
        rkv.append_kv(&k_dummy, &k_dummy, &[0, 1], 2, false),
        Err(KvError::InvalidParameter(_))
    ));

    // Append 18 tokens (sink=2 + 4 closed blocks of 4 = 16 -> 2 parents of G=2; recent block 3 raw, 0..3 demoted)
    let t_tot = 18usize;
    let k_all = det_vec_f64(h_kv * t_tot * d, 777, 0.8);
    let v_all = det_vec_f64(h_kv * t_tot * d, 888, 0.8);
    let pos_all: Vec<u64> = (0..t_tot as u64).collect();
    let closed = rkv.append_kv(&k_all, &v_all, &pos_all, 1, false).unwrap();
    assert_eq!(closed, vec![0, 1, 2, 3]);
    assert_eq!(rkv.num_closed_blocks(), 4);
    assert_eq!(rkv.num_parents(), 2);
    assert!(rkv.raw_backing_bytes() > 0);
    assert!((rkv.verify_total_token_mass().unwrap() - (t_tot as f64)).abs() < 1e-9);

    // Selective k8v4 promote-to-raw & D8 explicit decode clock hysteresis TTL check
    assert!(!rkv.is_raw_resident(0));
    assert!(rkv.promote_to_raw(0, false).unwrap());
    assert!(rkv.is_raw_resident(0));
    assert_eq!(rkv.descriptor(0).unwrap().tier, TIER_RAW);
    assert!((rkv.verify_total_token_mass().unwrap() - (t_tot as f64)).abs() < 1e-9);

    // Before TTL=3 decode clock ticks, non-forced demotion MUST be blocked!
    assert!(!rkv.demote_to_tier2(0, false).unwrap());
    rkv.advance_decode_clock();
    rkv.advance_decode_clock();
    assert!(!rkv.demote_to_tier2(0, false).unwrap());
    rkv.advance_decode_clock(); // step = 3 == TTL
    assert!(rkv.demote_to_tier2(0, false).unwrap());
    assert_eq!(rkv.descriptor(0).unwrap().tier, TIER_COARSE_16);

    // D9: Separated background gate is bit-exact reversible & rejects > 0
    assert!(matches!(
        rkv.set_compressed_background_gate(0.1),
        Err(KvError::InvalidTau(_))
    ));
    let q_test = det_vec_f64(h_q * d, 999, 0.7);
    let (out_g0, _) = rkv.attention_forward(&q_test, &[20], true, None, None).unwrap();
    rkv.set_compressed_background_gate(-6.0).unwrap();
    let (out_g6, _) = rkv.attention_forward(&q_test, &[20], true, None, None).unwrap();
    assert_ne!(out_g0, out_g6);
    rkv.set_compressed_background_gate(0.0).unwrap();
    let (out_g0_again, _) = rkv.attention_forward(&q_test, &[20], true, None, None).unwrap();
    assert_eq!(out_g0, out_g0_again, "D9 separated gate must be bit-exact reversible!");

    // Speculative rollback crossing block boundary (append 6 draft tokens -> closes block 4 + 2 tail, then rollback 5!)
    let k_draft = det_vec_f64(h_kv * 6 * d, 1111, 0.5);
    let v_draft = det_vec_f64(h_kv * 6 * d, 2222, 0.5);
    let p_draft: Vec<u64> = (18..24).collect();
    rkv.append_kv(&k_draft, &v_draft, &p_draft, 1, true).unwrap();
    assert_eq!(rkv.total_tokens(), 24);
    assert_eq!(rkv.num_closed_blocks(), 5);
    assert_eq!(rkv.tail_len(), 2);

    rkv.rollback_tokens(5).unwrap(); // trims 2 tail + reopens block 4 leaving 1 token in tail
    assert_eq!(rkv.total_tokens(), 19);
    assert_eq!(rkv.num_closed_blocks(), 4);
    assert_eq!(rkv.tail_len(), 1);
    assert!((rkv.verify_total_token_mass().unwrap() - 19.0).abs() < 1e-9);

    // Zero-Breaker convex hull audit at 1,000,000 position on D7 direct E + SemigroupParentBlock!
    let p_1m: Vec<u64> = (1_000_000..1_000_008).collect();
    let k_1m = det_vec_f64(h_kv * 8 * d, 31415, 1.0);
    let v_1m = det_vec_f64(h_kv * 8 * d, 27182, 1.0);
    let blk_a = adapter
        .compress_block(&k_1m[..h_kv * 4 * d], &v_1m[..h_kv * 4 * d], &p_1m[..4], 0, true)
        .unwrap();
    // Build slice properly for head-major layout:
    let mut ka_hm = Vec::new();
    let mut va_hm = Vec::new();
    let mut kb_hm = Vec::new();
    let mut vb_hm = Vec::new();
    for h in 0..h_kv {
        let base = h * 8 * d;
        ka_hm.extend_from_slice(&k_1m[base..base + 4 * d]);
        va_hm.extend_from_slice(&v_1m[base..base + 4 * d]);
        kb_hm.extend_from_slice(&k_1m[base + 4 * d..base + 8 * d]);
        vb_hm.extend_from_slice(&v_1m[base + 4 * d..base + 8 * d]);
    }
    let _ = blk_a;
    let c_a = adapter.compress_block(&ka_hm, &va_hm, &p_1m[..4], 0, true).unwrap();
    let c_b = adapter.compress_block(&kb_hm, &vb_hm, &p_1m[4..8], 1, true).unwrap();
    let parent_1m = SemigroupCompactor::compose_parent(&[&c_a, &c_b], 0, h_kv, &spec, &omega).unwrap();

    // Rotate raw keys at 1M position and audit parent's D7 e1_eff & e2_eff against 64 random queries
    let mut raw_post_h0 = Vec::with_capacity(8 * d);
    for (ti, &p) in p_1m.iter().enumerate() {
        raw_post_h0.extend_from_slice(
            &apply_rope_partial(&k_1m[ti * d..(ti + 1) * d], p as f64, &spec, Some(&omega)).unwrap(),
        );
    }
    let queries_post = det_vec_f64(64 * d, 9090, 1.5);
    let audit1 = audit_breaker_margin(
        &queries_post,
        64,
        &raw_post_h0,
        8,
        &parent_1m.e1_eff[0..d],
        d,
        None,
    )
    .unwrap();
    let audit2 = audit_breaker_margin(
        &queries_post,
        64,
        &raw_post_h0,
        8,
        &parent_1m.e2_eff.as_ref().unwrap()[0..d],
        d,
        None,
    )
    .unwrap();
    assert_eq!(audit1.violation_rate, 0.0, "Zero-Breaker violated on slot 1: {audit1:?}");
    assert_eq!(audit2.violation_rate, 0.0, "Zero-Breaker violated on slot 2: {audit2:?}");

    // FP64 Oracle parity: RaggedKVCache with ALL blocks in Tier-0 Raw == full_kv_attention_reference!
    let mut pt = PageTable::new(
        PageTableConfig {
            layer_id: 3,
            num_kv_heads: h_kv,
            spec: spec.clone(),
            block_size: 4,
            sink_tokens: 2,
            recent_window_tokens: 64, // keep all blocks in TIER_RAW
            dual_slot: true,
            hard_one_peak: false,
            hysteresis_ttl: 4,
            breaker_attn_thresh: 0.45,
            breaker_consecutive: 2,
        },
        mu_k,
        mu_v,
    )
    .unwrap();
    let cfg_raw = RaggedConfig {
        block_size: 4,
        sink_tokens: 2,
        recent_window_tokens: 64,
        dual_slot: true,
        hysteresis_ttl: 4,
        breaker_thresh: 0.45,
        breaker_consecutive: 2,
        backing_format: BackingFormat::F32,
        backing_quant_group_size: 8,
        compact_group: 1,
    };
    let mut rkv_raw = RaggedKVCache::new(cfg_raw, adapter).unwrap();
    rkv_raw.append_kv(&k_all, &v_all, &pos_all, 1, false).unwrap();

    for (ti, &pos_t) in pos_all.iter().enumerate().take(t_tot) {
        let mut kt = Vec::with_capacity(h_kv * d);
        let mut vt = Vec::with_capacity(h_kv * d);
        for h in 0..h_kv {
            let off = (h * t_tot + ti) * d;
            kt.extend_from_slice(&k_all[off..off + d]);
            vt.extend_from_slice(&v_all[off..off + d]);
        }
        pt.append_token(&kt, &vt, pos_t).unwrap();
    }
    assert!((pt.total_effective_mass() - t_tot as f64).abs() < 1e-12);

    let full_ref = full_kv_attention_reference(
        &q_test,
        h_q,
        25,
        &k_all,
        &v_all,
        &pos_all,
        &pt,
        None,
    )
    .unwrap();
    let (pt_ref, _) = ragged_photon_attention_reference(&q_test, h_q, 25, &pt, None, None).unwrap();
    let (rkv_out, _) = rkv_raw.attention_forward(&q_test, &[25], true, None, None).unwrap();

    for i in 0..full_ref.len() {
        assert!((full_ref[i] - pt_ref[i]).abs() < 1e-12);
        assert!((full_ref[i] - rkv_out[i]).abs() < 1e-12);
    }

    // Circuit Breaker auto-promotion on PageTable
    pt.demote_to_compressed(0, true).unwrap();
    assert_eq!(pt.descriptor(0).unwrap().tier, TIER_COARSE_16);
    let mut w_map = BTreeMap::new();
    w_map.insert(0usize, 0.8);
    assert!(pt.step_circuit_breaker(&w_map).unwrap().is_empty());
    assert_eq!(pt.step_circuit_breaker(&w_map).unwrap(), vec![0]);
    let d0 = pt.descriptor(0).unwrap();
    assert_eq!(d0.tier, TIER_RAW);
    assert_eq!(d0.flags & FLAG_CIRCUIT_PROMOTED, FLAG_CIRCUIT_PROMOTED);
}

// ---------------------------------------------------------------------------
// 6. SemigroupCompactor schedules + residual parent edge cases & EvidenceRefresh
// ---------------------------------------------------------------------------

#[test]
fn semigroup_v08_schedules_and_evidence_refresh() {
    let kv_layers = [3u64, 7, 11, 15, 19, 23, 27, 31];
    let sa = SemigroupCompactor::default_sched_a_groups(32, &kv_layers).unwrap();
    let sb = SemigroupCompactor::default_sched_b_groups(32, &kv_layers).unwrap();
    let sc = SemigroupCompactor::default_sched_c3_groups(32, &kv_layers).unwrap();
    assert_eq!(
        sa.iter().map(|&(_, g)| g).collect::<Vec<_>>(),
        vec![32, 32, 32, 32, 16, 16, 16, 32]
    );
    assert_eq!(
        sb.iter().map(|&(_, g)| g).collect::<Vec<_>>(),
        vec![64, 64, 64, 64, 32, 32, 32, 64]
    );
    assert_eq!(
        sc.iter().map(|&(_, g)| g).collect::<Vec<_>>(),
        vec![128, 128, 128, 128, 32, 32, 32, 32]
    );

    // Residual parent recomposition across all 4 edge cases (G = 4)
    let spec = RoPESpec::new(8, 4, 1_000_000.0).unwrap();
    let omega = yarn_frequencies(&spec).unwrap();
    let adp = PhotonLayerAdapter::new(0, 2, 1, spec.clone(), 4).unwrap();
    let leaves: Vec<_> = (0..4usize)
        .map(|bid| {
            let k = det_vec_f64(4 * 8, 100 + bid as u64, 0.5);
            let v = det_vec_f64(4 * 8, 200 + bid as u64, 0.5);
            let p: Vec<u64> = ((bid * 4) as u64..((bid + 1) * 4) as u64).collect();
            adp.compress_block(&k, &v, &p, bid, true).unwrap()
        })
        .collect();

    // k_p = 4 (all raw) -> Empty
    let raw_all: BTreeSet<usize> = [0, 1, 2, 3].into_iter().collect();
    assert!(matches!(
        SemigroupCompactor::recompose_residual_parent(0, 4, &leaves, &raw_all, 1, &spec, &omega).unwrap(),
        ResidualParent::Empty
    ));
    // k_p = 3 (1 cold left) -> SingleLeaf
    let raw_3: BTreeSet<usize> = [0, 1, 3].into_iter().collect();
    assert!(matches!(
        SemigroupCompactor::recompose_residual_parent(0, 4, &leaves, &raw_3, 1, &spec, &omega).unwrap(),
        ResidualParent::SingleLeaf(lf) if lf.block_id == 2
    ));
    // k_p = 1 (3 cold left) -> Composed with mass = 12.0
    let raw_1: BTreeSet<usize> = [1].into_iter().collect();
    match SemigroupCompactor::recompose_residual_parent(0, 4, &leaves, &raw_1, 1, &spec, &omega).unwrap() {
        ResidualParent::Composed(p) => {
            let mass = p.m1[0] + p.m2.as_ref().unwrap()[0];
            assert!((mass - 12.0).abs() < 1e-9);
        }
        other => panic!("expected ResidualParent::Composed, got {other:?}"),
    }

    // Evidence refresh helpers
    let budget_qa = compute_elastic_refresh_budget(&[10.0, 8.0, 5.0, 1.0, 0.5], 2816, 200, 256, 32, false);
    assert_eq!(budget_qa, 512);
    let gate_512k = compute_length_scaled_bg_gate(524_288, 768, -6.0, 0.002, Some(32_768));
    assert!(gate_512k <= -6.0 && gate_512k.is_finite());

    let (cands, consensus) = fuse_multilayer_block_scores(
        &[
            0.1, 0.2, 0.9, 0.3, // early layer (ignored when deep_layer_fraction=0.5)
            0.2, 0.8, 0.1, 0.4, // deep layer 1
            0.1, 0.9, 0.2, 0.3, // deep layer 2
            0.0, 1.0, 0.1, 0.5, // deep layer 3
        ],
        4,
        4,
        None,
        None,
        0.5,
        0.6,
        2,
    )
    .unwrap();
    assert_eq!(cands[0], 1);
    assert_eq!(consensus.len(), 4);

    let spans = group_contiguous_block_spans(&[2, 3, 6, 15], 2, 10);
    assert_eq!(spans, vec![(2, 7), (15, 16)]);

    // Boundary snapping + section header preservation
    let piece_strs = [
        "# ", "Section ", "Alpha\n", "First ", "fact.", " Second ", "target ", "fact.", " Trailing ", "text.\n",
    ];
    let pieces: Vec<TokenPieceInfo> = piece_strs.iter().map(|&s| TokenPieceInfo::new(s)).collect();
    let (s0, s1) = snap_span_to_boundary(&pieces, 6, 7, 0, pieces.len(), 4);
    assert_eq!((s0, s1), (5, 8)); // snaps to " Second target fact."

    let prompt_ids: Vec<u32> = (100..110).collect();
    let rcfg = RefreshSpanConfig {
        sink_tokens: 0,
        block_size: 1,
        doc_len: prompt_ids.len(),
        max_refresh_tokens: 32,
        bridge_gap_blocks: 0,
        max_span_blocks: 4,
        boundary_halo: 4,
        preserve_section_headers: true,
        header_lookback_tokens: 10,
    };
    let refreshed = build_evidence_refresh_token_ids(&prompt_ids, &[6], &rcfg, &[999], None, Some(&pieces));
    // Should include header tokens 100..103 ("# Section Alpha\n") and snapped span 105..108
    assert!(refreshed.contains(&100));
    assert!(refreshed.contains(&106));

    // MCQ calibration & cyclic shifts
    let shifts = build_cyclic_mcq_shifts(&["cat", "dog", "fox", "owl"], &['A', 'B', 'C', 'D']).unwrap();
    assert_eq!(shifts.len(), 4);
    let (best, _) = calibrate_mcq_choice_logits_pmi(
        &[1.0, 5.0, 2.0, 0.5],
        &[3.0, 1.0, 1.0, 1.0],
        &[('A', 0), ('B', 1), ('C', 2), ('D', 3)],
        0.85,
    )
    .unwrap();
    assert_eq!(best, 'B');
}

// ---------------------------------------------------------------------------
// 7. UpperBound 2-stage remainder routing, TurboQuant cache & codec backing
// ---------------------------------------------------------------------------

#[test]
fn upper_bound_two_stage_and_turboquant_codec_end_to_end() {
    let (bsz, h_q, h_kv, d) = (1, 4, 2, 16);
    let page_size = 4usize;
    let num_pages = 33usize; // G=4 -> 9 parents with remainder parent [32..33)
    let total_toks = num_pages * page_size;
    let pos: Vec<u64> = (0..total_toks as u64).collect();

    let mut k = det_vec_f32(bsz * h_kv * total_toks * d, 404, 0.3);
    let v = det_vec_f32(bsz * h_kv * total_toks * d, 505, 0.5);
    let q = vec![1.0f32; bsz * h_q * d];

    // Plant needle in remainder page 32
    for kv in 0..h_kv {
        let base = (kv * total_toks + 32 * page_size + 2) * d;
        for j in 0..d {
            k[base + j] = 10.0;
        }
    }

    let codec = TurboQuantCodec::new_seeded(d, TqFmt::Tq4V4, 123).unwrap();
    let ub_cfg = UpperBoundConfig {
        page_size,
        sink_tokens: 0,
        recent_window: 0,
        digest_mode: UpperBoundMode::AabbCapBall,
        digest_precision: DigestPrecision::Bf16,
        parent_group: 4,
        top_parents: 2,
        hier_min_pages: 8,
        codec: Some(codec.clone()),
    };
    let mut ub = UpperBoundPagedKVCache::new(ub_cfg).unwrap();
    ub.append(&k, &v, &pos, bsz, h_kv, d).unwrap();
    assert_eq!(ub.num_pages(), 33);
    assert_eq!(ub.parent_digest().unwrap().unwrap().num_pages, 9);
    assert!(ub.nbytes_summary().unwrap().total_bytes > 0);

    let sel = ub
        .select_topk_pages_per_head(&q, bsz, h_q, 1, 4)
        .unwrap();
    for (kv, ids) in sel.iter().enumerate() {
        let uniq: BTreeSet<usize> = ids.iter().copied().collect();
        assert_eq!(uniq.len(), 4, "duplicate page IDs in head {kv}: {ids:?}");
        assert!(ids.contains(&32), "remainder page needle missed in head {kv}: {ids:?}");
    }

    let out_ub = ub
        .attention_forward(&q, &[total_toks as u64], bsz, h_q, Some(4), None, true, None, None)
        .unwrap();
    assert_eq!(out_ub.len(), bsz * h_q * d);
    assert!(out_ub.iter().all(|x| x.is_finite()));

    // Non-monotonic position rejection (v09NonMonotonicPos)
    assert!(matches!(
        ub.append(&k[..bsz * h_kv * 2 * d], &v[..bsz * h_kv * 2 * d], &[10, 5], bsz, h_kv, d),
        Err(KvError::NonMonotonicPositions)
    ));

    // PhotonSemigroupPagedKVCache with TurboQuant codec backing + pure-merged vs sparse
    let sg_cfg = PhotonSemigroupConfig {
        block_size: 4,
        parent_group: 4,
        sink_tokens: 4,
        recent_window: 8,
        dual_slot: true,
        bg_mode: BgMode::Cumulant,
        cumulant_clip: 4.0,
        tau_bg: 0.0,
        parent_beam: 2,
        hier_min_blocks: 8,
        use_hierarchical_routing: true,
        drop_raw_backing: false,
        summary_precision: SummaryPrecision::Bf16,
        codec: Some(codec.clone()),
    };
    let mut sg = PhotonSemigroupPagedKVCache::new(sg_cfg).unwrap();
    sg.append(&k, &v, &pos, bsz, h_kv, d).unwrap();
    assert!(sg.nbytes_summary().unwrap().total_bytes > 0);
    let out_sg_tq = sg
        .attention_forward(&q, &[total_toks as u64], bsz, h_q, Some(4), true, None, None)
        .unwrap();
    assert!(out_sg_tq.iter().all(|x| x.is_finite()));

    // TurboQuantLayerCache accuracy vs FP64 oracle
    let mut tq = TurboQuantLayerCache::new(codec, 4, 8, 16).unwrap();
    tq.append(&k, &v, &pos, bsz, h_kv).unwrap();
    assert_eq!(tq.total_tokens(), total_toks);
    assert!(tq.num_tiles() >= 7);
    assert!(tq.nbytes_summary().total_bytes > 0);
    let out_tq = tq
        .attention_forward(&q, &[total_toks as u64], bsz, h_q, true)
        .unwrap();
    let q64: Vec<f64> = q.iter().map(|&x| f64::from(x)).collect();
    let k64: Vec<f64> = k.iter().map(|&x| f64::from(x)).collect();
    let v64: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
    let oracle = causal_sdpa_reference_f64(
        &q64,
        &k64,
        &v64,
        &[total_toks as u64],
        &pos,
        bsz,
        h_q,
        h_kv,
        d,
        true,
        None,
        None,
        None,
    )
    .unwrap();
    // Cosine similarity between 4-bit TurboQuant output and exact FP64 oracle should be high (> 0.90)
    let dot: f64 = out_tq.iter().zip(&oracle).map(|(&a, &b)| f64::from(a) * b).sum();
    let na: f64 = out_tq.iter().map(|&a| f64::from(a) * f64::from(a)).sum::<f64>().sqrt();
    let nb: f64 = oracle.iter().map(|&b| b * b).sum::<f64>().sqrt();
    let cos_sim = dot / (na * nb).max(1e-12);
    assert!(cos_sim > 0.90, "TurboQuant cosine similarity too low: {cos_sim}");
}

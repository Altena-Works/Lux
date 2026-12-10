//! v0.8 Hierarchical Semigroup Compactor (`torch_core/semigroup_compactor.py`,
//! `Lux.Exec.Schedule`, `Lux.Spec.Semigroup`, decision C4 / D7).
//!
//! Provides:
//! - Verified schedule helpers (`Sched A`, `Sched B`, `Sched C3`, and precedence selection)
//!   delegating to `lux_verified_core::schedule`.
//! - Exact parent block composition via BOTH:
//!   - **D7 Direct Effective Key `E` Additive Monoid**: `(m, m·E, m·v)` needs zero RoPE rotation
//!     during composition and preserves exact post-RoPE convex-hull Zero-Breaker even at 1M+ positions.
//!   - **Relative-Phase + Separated-DC Composition**: `(k_rel, psi_cos, psi_sin, p_bar)` matching
//!     Python `compose_semigroup_parent_batch` in `f64` (D6).
//! - Residual parent recomposition when `1 <= k_p < G` sibling leaves are promoted to Tier-0 Raw.

use std::collections::BTreeSet;

use lux_math::rope::{apply_rope_partial, RoPESpec};
use lux_verified_core::schedule::{groups_for, select_sched, Sched};

use crate::adapter::CompressedBlock;
use crate::KvError;

/// Hierarchical Dual-Slot parent block composed from `G` consecutive Tier-2 child blocks
/// (`semigroup_compactor.py:80-98` + D7 direct effective post-RoPE key `E`).
#[derive(Clone, Debug, PartialEq)]
pub struct SemigroupParentBlock {
    pub parent_id: usize,
    pub child_start_bid: usize,
    pub child_end_bid: usize, // exclusive
    pub start_pos: u64,
    pub end_pos: u64,
    pub p_bar: f64,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub dual_slot: bool,
    /// Relative-phase slot 1 `[num_kv_heads, head_dim]`
    pub k1_rel: Vec<f64>,
    pub v1: Vec<f64>,
    pub psi1_cos: Vec<f64>,
    pub psi1_sin: Vec<f64>,
    pub m1: Vec<f64>,
    /// D7 direct effective post-RoPE key `E_1 = (sum_c m1_c * E1_c) / sum_c m1_c` `[num_kv_heads, head_dim]`
    pub e1_eff: Vec<f64>,
    pub k2_rel: Option<Vec<f64>>,
    pub v2: Option<Vec<f64>>,
    pub psi2_cos: Option<Vec<f64>>,
    pub psi2_sin: Option<Vec<f64>>,
    pub m2: Option<Vec<f64>>,
    pub e2_eff: Option<Vec<f64>>,
}

/// Residual representation of a partially promoted parent group (`0`, `1`, or `>= 2` cold siblings).
#[derive(Clone, Debug, PartialEq)]
pub enum ResidualParent {
    /// All `G` children are promoted to Tier-0 Raw -> 0 compressed slots.
    Empty,
    /// Exactly 1 cold child leaf remains -> emit that leaf directly.
    SingleLeaf(CompressedBlock),
    /// `2 <= n_cold < G` cold children remain -> recomposed 1..2 slot residual parent.
    Composed(SemigroupParentBlock),
}

/// Stateless v0.8 Semigroup Compactor (`Sched A/B/C3` + parent/residual composition).
pub struct SemigroupCompactor;

impl SemigroupCompactor {
    /// Sched A group sizes per KV-source layer (`16` in peak `[0.55, 0.90]`, else `32`).
    pub fn default_sched_a_groups(
        logical_num_layers: u64,
        kv_source_layers: &[u64],
    ) -> Result<Vec<(u64, u64)>, KvError> {
        groups_for(Sched::A, logical_num_layers, kv_source_layers).ok_or(KvError::Overflow)
    }

    /// Sched B group sizes per KV-source layer (`32` in peak `[0.55, 0.90]`, else `64`).
    pub fn default_sched_b_groups(
        logical_num_layers: u64,
        kv_source_layers: &[u64],
    ) -> Result<Vec<(u64, u64)>, KvError> {
        groups_for(Sched::B, logical_num_layers, kv_source_layers).ok_or(KvError::Overflow)
    }

    /// Sched C3 group sizes per KV-source layer (`128` for `d_l < 0.50`, else `32`).
    pub fn default_sched_c3_groups(
        logical_num_layers: u64,
        kv_source_layers: &[u64],
    ) -> Result<Vec<(u64, u64)>, KvError> {
        groups_for(Sched::C3, logical_num_layers, kv_source_layers).ok_or(KvError::Overflow)
    }

    /// Verified schedule selection precedence: `explicit > C3 > B > A > leaf (1)`.
    pub fn select_schedule_groups(
        explicit: Option<&[(u64, u64)]>,
        use_c3: bool,
        use_b: bool,
        use_a: bool,
        cfg: Sched,
        logical_num_layers: u64,
        kv_source_layers: &[u64],
    ) -> Result<Vec<(u64, u64)>, KvError> {
        select_sched(
            explicit,
            use_c3,
            use_b,
            use_a,
            cfg,
            logical_num_layers,
            kv_source_layers,
        )
        .ok_or(KvError::Overflow)
    }

    /// Composes a non-empty slice of [`CompressedBlock`] leaves into one exact [`SemigroupParentBlock`].
    ///
    /// Computes both the D7 additive monoid `(M, M·E, M·v)` (rotation-free exact convex hull)
    /// and the relative-phase + separated-DC representation `(k_rel, psi_cos, psi_sin)` in `f64`.
    pub fn compose_parent(
        children: &[&CompressedBlock],
        parent_id: usize,
        num_kv_heads: usize,
        spec: &RoPESpec,
        omega: &[f64],
    ) -> Result<SemigroupParentBlock, KvError> {
        if children.is_empty() {
            return Err(KvError::InvalidParameter(
                "compose_parent requires at least 1 child block",
            ));
        }
        spec.validate()?;
        let d = spec.head_dim;
        let m_pairs = spec.num_pairs();
        if omega.len() != m_pairs {
            return Err(KvError::ShapeMismatch("omega length != spec.num_pairs()"));
        }

        let g = children.len();
        let parent_pbar = children.iter().map(|c| c.p_bar).sum::<f64>() / (g as f64);
        let child_start_bid = children[0].block_id;
        let child_end_bid = children[g - 1].block_id + 1;
        let start_pos = children[0].start_pos;
        let end_pos = children[g - 1].end_pos;
        let has_slot2 = children.iter().all(|c| {
            c.dual_slot
                && c.k2_rel.is_some()
                && c.v2.is_some()
                && c.psi2_cos.is_some()
                && c.psi2_sin.is_some()
                && c.m2.is_some()
                && c.e2_eff.is_some()
        });

        let (k1_rel, v1, psi1_cos, psi1_sin, m1, e1_eff) = compose_channel(
            children,
            false,
            parent_pbar,
            num_kv_heads,
            d,
            m_pairs,
            spec,
            omega,
        )?;

        let (k2_rel, v2, psi2_cos, psi2_sin, m2, e2_eff) = if has_slot2 {
            let (k2, v2, pc2, ps2, m2, e2) = compose_channel(
                children,
                true,
                parent_pbar,
                num_kv_heads,
                d,
                m_pairs,
                spec,
                omega,
            )?;
            (Some(k2), Some(v2), Some(pc2), Some(ps2), Some(m2), Some(e2))
        } else {
            (None, None, None, None, None, None)
        };

        Ok(SemigroupParentBlock {
            parent_id,
            child_start_bid,
            child_end_bid,
            start_pos,
            end_pos,
            p_bar: parent_pbar,
            num_kv_heads,
            head_dim: d,
            dual_slot: has_slot2,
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

    /// Residual parent recomposition for parent `parent_id` covering child leaves
    /// `[parent_id * group_size .. (parent_id + 1) * group_size)` when a subset of leaves
    /// `raw_bids` are promoted to Tier-0 Raw (`ragged_kv.py:892-968`).
    ///
    /// Handles all 4 cases:
    /// - `n_cold == 0` -> [`ResidualParent::Empty`]
    /// - `n_cold == 1` -> [`ResidualParent::SingleLeaf`]
    /// - `n_cold >= 2` -> [`ResidualParent::Composed`] with exact recomposed `p_bar_res` and D7 `E`.
    pub fn recompose_residual_parent(
        parent_id: usize,
        group_size: usize,
        all_leaves: &[CompressedBlock],
        raw_bids: &BTreeSet<usize>,
        num_kv_heads: usize,
        spec: &RoPESpec,
        omega: &[f64],
    ) -> Result<ResidualParent, KvError> {
        let c0 = parent_id
            .checked_mul(group_size)
            .ok_or(KvError::Overflow)?;
        let c1 = c0.checked_add(group_size).ok_or(KvError::Overflow)?;
        if c1 > all_leaves.len() {
            return Err(KvError::OutOfRange(
                "parent child range exceeds available leaf blocks",
            ));
        }

        let cold_children: Vec<&CompressedBlock> = (c0..c1)
            .filter(|bid| !raw_bids.contains(bid))
            .map(|bid| &all_leaves[bid])
            .collect();

        match cold_children.len() {
            0 => Ok(ResidualParent::Empty),
            1 => Ok(ResidualParent::SingleLeaf(cold_children[0].clone())),
            _ => {
                let p = Self::compose_parent(
                    &cold_children,
                    parent_id,
                    num_kv_heads,
                    spec,
                    omega,
                )?;
                Ok(ResidualParent::Composed(p))
            }
        }
    }
}

type ComposedChannel = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

#[allow(clippy::too_many_arguments)]
fn compose_channel(
    children: &[&CompressedBlock],
    slot2: bool,
    parent_pbar: f64,
    num_kv_heads: usize,
    head_dim: usize,
    num_pairs: usize,
    spec: &RoPESpec,
    omega: &[f64],
) -> Result<ComposedChannel, KvError> {
    let mut p_krel = vec![0.0f64; num_kv_heads * head_dim];
    let mut p_v = vec![0.0f64; num_kv_heads * head_dim];
    let mut p_pc = vec![0.0f64; num_kv_heads * num_pairs];
    let mut p_ps = vec![0.0f64; num_kv_heads * num_pairs];
    let mut p_m = vec![0.0f64; num_kv_heads];
    let mut p_e = vec![0.0f64; num_kv_heads * head_dim];

    for (h, pm_slot) in p_m.iter_mut().enumerate().take(num_kv_heads) {
        let mut tot_m = 0.0f64;
        for ch in children {
            let m_c = if slot2 {
                ch.m2.as_ref().unwrap()[h]
            } else {
                ch.m1[h]
            };
            tot_m += m_c;
        }
        let denom = tot_m.max(1e-9);
        *pm_slot = tot_m;

        for ch in children {
            let m_c = if slot2 {
                ch.m2.as_ref().unwrap()[h]
            } else {
                ch.m1[h]
            };
            let w = m_c / denom;
            let k_c = if slot2 {
                &ch.k2_rel.as_ref().unwrap()[h * head_dim..(h + 1) * head_dim]
            } else {
                &ch.k1_rel[h * head_dim..(h + 1) * head_dim]
            };
            let v_c = if slot2 {
                &ch.v2.as_ref().unwrap()[h * head_dim..(h + 1) * head_dim]
            } else {
                &ch.v1[h * head_dim..(h + 1) * head_dim]
            };
            let e_c = if slot2 {
                &ch.e2_eff.as_ref().unwrap()[h * head_dim..(h + 1) * head_dim]
            } else {
                &ch.e1_eff[h * head_dim..(h + 1) * head_dim]
            };
            let pc_c = if slot2 {
                &ch.psi2_cos.as_ref().unwrap()[h * num_pairs..(h + 1) * num_pairs]
            } else {
                &ch.psi1_cos[h * num_pairs..(h + 1) * num_pairs]
            };
            let ps_c = if slot2 {
                &ch.psi2_sin.as_ref().unwrap()[h * num_pairs..(h + 1) * num_pairs]
            } else {
                &ch.psi1_sin[h * num_pairs..(h + 1) * num_pairs]
            };

            let dp = ch.p_bar - parent_pbar;
            let shifted = apply_rope_partial(k_c, dp, spec, Some(omega))?;
            let out_base = h * head_dim;
            for j in 0..head_dim {
                p_krel[out_base + j] += w * shifted[j];
                p_v[out_base + j] += w * v_c[j];
                // D7 additive monoid: direct convex combination of post-RoPE keys E_c (zero rotation!)
                p_e[out_base + j] += w * e_c[j];
            }
            let p_base = h * num_pairs;
            for j in 0..num_pairs {
                let (s_rot, c_rot) = (dp * omega[j]).sin_cos();
                let rpc = c_rot * pc_c[j] - s_rot * ps_c[j];
                let rps = s_rot * pc_c[j] + c_rot * ps_c[j];
                p_pc[p_base + j] += w * rpc;
                p_ps[p_base + j] += w * rps;
            }
        }
    }

    Ok((p_krel, p_v, p_pc, p_ps, p_m, p_e))
}

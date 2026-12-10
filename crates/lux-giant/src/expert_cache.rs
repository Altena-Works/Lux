//! Adaptive Disjoint Hot-Expert Cache & Sync-Strata MoE Tail-Skip
//! (`src/photon_r/giant/expert_cache.py`).
//!
//! Designed for ultra-giant Sparse MoE models (DeepSeek-V4.1 384E/6A, Qwen3.8-FN 512E/10A,
//! Inkling-2-Mini 128E/8A) on 12-24 GB GPUs + Pinned System RAM:
//! - [`DisjointExpertOwnershipGuard`]: prevents primary VRAM cache from duplicating experts
//!   already resident on a helper GPU (`peer_holds` disjointness).
//! - [`AdaptiveExpertCache`]: conversation-adaptive EMA heat tracking with hysteresis eviction
//!   (`1.15x`) and deterministic tie-breaking (`BTreeSet` / `BTreeMap`).
//! - [`apply_moe_tail_skip`]: Sync-Strata `R4 / R7 / R10` fixed cap or adaptive cumulative
//!   probability mass cutoff with exact weight renormalization.

use std::collections::{BTreeMap, BTreeSet};

use crate::GiantError;

/// Canonical `(layer_id, expert_id)` key for routed MoE experts.
pub type ExpertKey = (usize, usize);

/// Default EMA multiplicative decay per step (`expert_cache.py:50`).
pub const DEFAULT_EMA_DECAY: f64 = 0.96;

/// Default minimum heat before evicting a resident expert (`expert_cache.py:51`).
pub const DEFAULT_PROMOTE_MIN_HEAT: f64 = 1.5;

/// Default hysteresis multiplier required for a candidate to evict the coldest resident expert.
pub const DEFAULT_HYSTERESIS_MARGIN: f64 = 1.15;

/// Prune threshold for cold non-resident heat entries during [`AdaptiveExpertCache::decay_step`].
const HEAT_PRUNE_EPS: f64 = 1e-4;

enum PeerPredicate {
    None,
    StaticSet(BTreeSet<ExpertKey>),
    Dynamic(Box<dyn Fn(usize, usize) -> bool>),
}

/// Live multi-GPU helper ownership guard preventing primary VRAM from duplicating peer-resident
/// routed experts.
pub struct DisjointExpertOwnershipGuard {
    predicate: PeerPredicate,
    skipped_duplicates: u64,
}

impl DisjointExpertOwnershipGuard {
    /// Creates a no-op guard (single-GPU configuration).
    pub fn none() -> Self {
        Self {
            predicate: PeerPredicate::None,
            skipped_duplicates: 0,
        }
    }

    /// Creates a guard backed by a deterministic set of helper-GPU-resident `(layer, expert)` keys.
    pub fn from_peer_set(peer_owned: BTreeSet<ExpertKey>) -> Self {
        Self {
            predicate: PeerPredicate::StaticSet(peer_owned),
            skipped_duplicates: 0,
        }
    }

    /// Creates a guard backed by a live residency callback `peer_holds(layer_id, expert_id)`.
    pub fn from_fn<F>(peer_holds: F) -> Self
    where
        F: Fn(usize, usize) -> bool + 'static,
    {
        Self {
            predicate: PeerPredicate::Dynamic(Box::new(peer_holds)),
            skipped_duplicates: 0,
        }
    }

    /// Checks whether a helper GPU holds `(layer_id, expert_id)` without mutating telemetry.
    pub fn peek_owned_by_peer(&self, layer_id: usize, expert_id: usize) -> bool {
        match &self.predicate {
            PeerPredicate::None => false,
            PeerPredicate::StaticSet(set) => set.contains(&(layer_id, expert_id)),
            PeerPredicate::Dynamic(f) => f(layer_id, expert_id),
        }
    }

    /// Checks whether a helper GPU holds `(layer_id, expert_id)` and increments
    /// `skipped_duplicates` whenever a duplicate promotion is rejected.
    pub fn is_owned_by_peer(&mut self, layer_id: usize, expert_id: usize) -> bool {
        let owned = self.peek_owned_by_peer(layer_id, expert_id);
        if owned {
            self.skipped_duplicates += 1;
        }
        owned
    }

    /// Number of primary-VRAM promotions rejected to preserve multi-GPU disjointness.
    pub fn skipped_duplicates(&self) -> u64 {
        self.skipped_duplicates
    }
}

/// Conversation-adaptive EMA Hot-Expert VRAM Cache with optional [`DisjointExpertOwnershipGuard`].
pub struct AdaptiveExpertCache {
    capacity_slots: usize,
    ema_decay: f64,
    promote_min_heat: f64,
    hysteresis_margin: f64,
    ownership_guard: Option<DisjointExpertOwnershipGuard>,
    resident: BTreeSet<ExpertKey>,
    heat: BTreeMap<ExpertKey, f64>,
    hits: u64,
    misses: u64,
    promotions: u64,
    evictions: u64,
}

impl AdaptiveExpertCache {
    /// Creates an adaptive expert cache with validated EMA & promotion hyperparameters.
    pub fn new(
        capacity_slots: usize,
        ema_decay: f64,
        promote_min_heat: f64,
        ownership_guard: Option<DisjointExpertOwnershipGuard>,
    ) -> Result<Self, GiantError> {
        if !ema_decay.is_finite() || ema_decay <= 0.0 || ema_decay > 1.0 {
            return Err(GiantError::InvalidParameter(
                "ema_decay must be finite and in (0.0, 1.0]",
            ));
        }
        if !promote_min_heat.is_finite() || promote_min_heat < 0.0 {
            return Err(GiantError::InvalidParameter(
                "promote_min_heat must be finite and >= 0.0",
            ));
        }
        Ok(Self {
            capacity_slots,
            ema_decay,
            promote_min_heat,
            hysteresis_margin: DEFAULT_HYSTERESIS_MARGIN,
            ownership_guard,
            resident: BTreeSet::new(),
            heat: BTreeMap::new(),
            hits: 0,
            misses: 0,
            promotions: 0,
            evictions: 0,
        })
    }

    /// Creates an adaptive expert cache with Strata's default hyperparameters
    /// (`ema_decay = 0.96`, `promote_min_heat = 1.5`, `hysteresis_margin = 1.15`).
    pub fn with_defaults(
        capacity_slots: usize,
        ownership_guard: Option<DisjointExpertOwnershipGuard>,
    ) -> Self {
        Self {
            capacity_slots,
            ema_decay: DEFAULT_EMA_DECAY,
            promote_min_heat: DEFAULT_PROMOTE_MIN_HEAT,
            hysteresis_margin: DEFAULT_HYSTERESIS_MARGIN,
            ownership_guard,
            resident: BTreeSet::new(),
            heat: BTreeMap::new(),
            hits: 0,
            misses: 0,
            promotions: 0,
            evictions: 0,
        }
    }

    /// Capacity in routed expert slots.
    pub fn capacity_slots(&self) -> usize {
        self.capacity_slots
    }

    /// Current number of VRAM-resident routed experts.
    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    /// Cumulative GPU hit rate in `[0.0, 1.0]`.
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn promotions(&self) -> u64 {
        self.promotions
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Returns `true` iff `(layer_id, expert_id)` is currently resident in primary VRAM.
    pub fn holds(&self, layer_id: usize, expert_id: usize) -> bool {
        self.resident.contains(&(layer_id, expert_id))
    }

    /// Current EMA heat score for `(layer_id, expert_id)`.
    pub fn heat_of(&self, layer_id: usize, expert_id: usize) -> f64 {
        self.heat.get(&(layer_id, expert_id)).copied().unwrap_or(0.0)
    }

    /// Read-only view of resident expert keys.
    pub fn resident_experts(&self) -> &BTreeSet<ExpertKey> {
        &self.resident
    }

    /// Read-only reference to the optional multi-GPU ownership guard.
    pub fn ownership_guard(&self) -> Option<&DisjointExpertOwnershipGuard> {
        self.ownership_guard.as_ref()
    }

    /// Applies multiplicative EMA decay across tracked experts and prunes cold non-resident keys.
    pub fn decay_step(&mut self) {
        let d = self.ema_decay;
        let resident = &self.resident;
        self.heat.retain(|k, v| {
            *v *= d;
            *v >= HEAT_PRUNE_EPS || resident.contains(k)
        });
    }

    /// Partitions selected `expert_ids` into `(gpu_resident, cpu_fallback)` and updates EMA heat
    /// and residency.
    pub fn record_routing(
        &mut self,
        layer_id: usize,
        expert_ids: &[usize],
        allow_promote: bool,
    ) -> (Vec<usize>, Vec<usize>) {
        let mut gpu_ids = Vec::new();
        let mut cpu_ids = Vec::new();
        for &eid in expert_ids {
            let key = (layer_id, eid);
            *self.heat.entry(key).or_insert(0.0) += 1.0;
            if self.resident.contains(&key) {
                self.hits += 1;
                gpu_ids.push(eid);
            } else {
                self.misses += 1;
                cpu_ids.push(eid);
                if allow_promote && self.capacity_slots > 0 {
                    self.maybe_promote(key);
                }
            }
        }
        (gpu_ids, cpu_ids)
    }

    fn maybe_promote(&mut self, key: ExpertKey) -> bool {
        let (lid, eid) = key;
        if let Some(guard) = self.ownership_guard.as_mut() {
            if guard.is_owned_by_peer(lid, eid) {
                return false;
            }
        }
        if self.resident.len() < self.capacity_slots {
            self.resident.insert(key);
            self.promotions += 1;
            return true;
        }
        let cand_heat = self.heat.get(&key).copied().unwrap_or(0.0);
        if cand_heat < self.promote_min_heat {
            return false;
        }
        // Deterministically find the coldest resident expert (lowest heat, then lowest ExpertKey).
        let coldest = self.resident.iter().copied().min_by(|a, b| {
            let ha = self.heat.get(a).copied().unwrap_or(0.0);
            let hb = self.heat.get(b).copied().unwrap_or(0.0);
            ha.total_cmp(&hb).then_with(|| a.cmp(b))
        });
        if let Some(cold_key) = coldest {
            let cold_heat = self.heat.get(&cold_key).copied().unwrap_or(0.0);
            if cand_heat > self.hysteresis_margin * cold_heat {
                self.resident.remove(&cold_key);
                self.resident.insert(key);
                self.evictions += 1;
                self.promotions += 1;
                return true;
            }
        }
        false
    }
}

/// Sync-Strata fixed active-expert cap presets (`R4 / R7 / R10`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeTailSkipPreset {
    /// Keep top-4 experts per token (aggressive speedup).
    R4,
    /// Keep top-7 experts per token (balanced quality/speed).
    R7,
    /// Keep top-10 experts per token (high-recall preset).
    R10,
    /// Custom fixed expert cap `k`.
    Custom(usize),
}

impl MoeTailSkipPreset {
    /// Returns the integer `keep_k` cap for this preset.
    pub fn keep_k(self) -> usize {
        match self {
            Self::R4 => 4,
            Self::R7 => 7,
            Self::R10 => 10,
            Self::Custom(k) => k,
        }
    }
}

/// Configuration for [`apply_moe_tail_skip`].
#[derive(Clone, Debug, PartialEq)]
pub struct TailSkipConfig {
    /// Fixed cap on active experts per token (e.g., `Some(4)` for R4, `Some(7)` for R7, `Some(10)` for R10).
    pub keep_k: Option<usize>,
    /// Optional adaptive cumulative normalized probability threshold in `(0.0, 1.0)`.
    pub min_cum_prob: Option<f64>,
    /// Minimum experts retained per token (clamped to `>= 1`).
    pub min_k: usize,
    /// Renormalize retained weights so each token preserves its original total router weight sum.
    pub renormalize: bool,
}

impl TailSkipConfig {
    /// Constructs a fixed-cap `R4 / R7 / R10` configuration with exact renormalization enabled.
    pub fn from_preset(preset: MoeTailSkipPreset) -> Self {
        Self {
            keep_k: Some(preset.keep_k()),
            min_cum_prob: None,
            min_k: 1,
            renormalize: true,
        }
    }

    /// Constructs an adaptive cumulative-probability tail-skip configuration.
    pub fn adaptive(min_cum_prob: f64, min_k: usize) -> Self {
        Self {
            keep_k: None,
            min_cum_prob: Some(min_cum_prob),
            min_k: min_k.max(1),
            renormalize: true,
        }
    }
}

impl Default for TailSkipConfig {
    fn default() -> Self {
        Self {
            keep_k: None,
            min_cum_prob: None,
            min_k: 1,
            renormalize: true,
        }
    }
}

/// Telemetry from Sync-Strata adaptive MoE tail-expert skipping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TailSkipStats {
    pub original_k: usize,
    pub mean_active_k: f64,
    pub skipped_fraction: f64,
    pub retained_prob_mass: f64,
}

/// Output of [`apply_moe_tail_skip`]: pruned weights, corresponding sorted indices, and telemetry.
#[derive(Clone, Debug, PartialEq)]
pub struct TailSkipResult {
    pub weights: Vec<Vec<f32>>,
    pub indices: Vec<Vec<usize>>,
    pub stats: TailSkipStats,
}

/// Applies Sync-Strata MoE Tail-Skip (`R4 / R7 / R10` or adaptive cumulative-mass cutoff) to
/// per-token top-K routing weights and indices.
///
/// Each token row is sorted descending by router weight (with deterministic lowest-original-index
/// tie-breaking), truncated to `cap_k`, optionally masked once prior cumulative normalized weight
/// reaches `min_cum_prob` (always keeping at least `min_k`), and optionally renormalized to
/// preserve the original per-token router weight sum.
pub fn apply_moe_tail_skip(
    topk_weights: &[Vec<f32>],
    topk_indices: &[Vec<usize>],
    cfg: &TailSkipConfig,
) -> Result<TailSkipResult, GiantError> {
    if topk_weights.len() != topk_indices.len() {
        return Err(GiantError::ShapeMismatch(
            "topk_weights and topk_indices must have the same number of token rows",
        ));
    }
    if let Some(p) = cfg.min_cum_prob {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(GiantError::InvalidParameter(
                "min_cum_prob must be finite and in (0.0, 1.0]",
            ));
        }
    }
    if topk_weights.is_empty() {
        return Ok(TailSkipResult {
            weights: Vec::new(),
            indices: Vec::new(),
            stats: TailSkipStats {
                original_k: 0,
                mean_active_k: 0.0,
                skipped_fraction: 0.0,
                retained_prob_mass: 1.0,
            },
        });
    }

    let orig_k = topk_weights[0].len();
    for (row_w, row_i) in topk_weights.iter().zip(topk_indices.iter()) {
        if row_w.len() != orig_k || row_i.len() != orig_k {
            return Err(GiantError::ShapeMismatch(
                "all topk_weights and topk_indices rows must have identical width K",
            ));
        }
        for &w in row_w {
            if !w.is_finite() || w < 0.0 {
                return Err(GiantError::InvalidParameter(
                    "router weights must be finite and non-negative",
                ));
            }
        }
    }

    if orig_k == 0 {
        return Ok(TailSkipResult {
            weights: topk_weights.to_vec(),
            indices: topk_indices.to_vec(),
            stats: TailSkipStats {
                original_k: 0,
                mean_active_k: 0.0,
                skipped_fraction: 0.0,
                retained_prob_mass: 1.0,
            },
        });
    }

    let eff_min_k = cfg.min_k.max(1).min(orig_k);
    let cap_k = match cfg.keep_k {
        None => orig_k,
        Some(k) => k.min(orig_k).max(eff_min_k),
    };
    let use_cum_cutoff = matches!(cfg.min_cum_prob, Some(p) if p > 0.0 && p < 1.0);
    let cum_thresh = cfg.min_cum_prob.unwrap_or(1.0);

    let mut out_weights = Vec::with_capacity(topk_weights.len());
    let mut out_indices = Vec::with_capacity(topk_indices.len());
    let mut active_k_sum = 0.0f64;
    let mut retained_mass_sum = 0.0f64;

    for (row_w, row_i) in topk_weights.iter().zip(topk_indices.iter()) {
        let mut pairs: Vec<(f32, usize, usize)> = row_w
            .iter()
            .copied()
            .zip(row_i.iter().copied())
            .enumerate()
            .map(|(pos, (w, idx))| (w, idx, pos))
            .collect();
        // Descending weight sort with deterministic tie-breaking by original slot position.
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2)));

        let orig_sum: f64 = pairs.iter().map(|(w, _, _)| f64::from(*w)).sum::<f64>().max(1e-12);
        let cut = &pairs[..cap_k];

        let mut w_eff = Vec::with_capacity(cap_k);
        let mut idx_cut = Vec::with_capacity(cap_k);
        let mut active_k = 0usize;
        let mut prev_cum = 0.0f64;

        for (j, &(w, idx, _)) in cut.iter().enumerate() {
            idx_cut.push(idx);
            let keep = if use_cum_cutoff {
                (prev_cum < cum_thresh) || (j < eff_min_k)
            } else {
                true
            };
            prev_cum += f64::from(w) / orig_sum;
            if keep {
                w_eff.push(f64::from(w));
                active_k += 1;
            } else {
                w_eff.push(0.0);
            }
        }

        let kept_sum: f64 = w_eff.iter().sum();
        retained_mass_sum += kept_sum / orig_sum;
        active_k_sum += active_k as f64;

        let scale = if cfg.renormalize {
            orig_sum / kept_sum.max(1e-12)
        } else {
            1.0
        };
        let row_out: Vec<f32> = w_eff.into_iter().map(|w| (w * scale) as f32).collect();
        out_weights.push(row_out);
        out_indices.push(idx_cut);
    }

    let n_tokens = topk_weights.len() as f64;
    let mean_active_k = active_k_sum / n_tokens;
    let retained_prob_mass = retained_mass_sum / n_tokens;
    let skipped_fraction = (1.0 - mean_active_k / orig_k as f64).max(0.0);

    Ok(TailSkipResult {
        weights: out_weights,
        indices: out_indices,
        stats: TailSkipStats {
            original_k: orig_k,
            mean_active_k,
            skipped_fraction,
            retained_prob_mass,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disjoint_multi_gpu_ownership_guard_rejects_peer_duplicates_and_ema_evicts() {
        let helper_owned: BTreeSet<ExpertKey> = [(0, 1), (0, 3), (5, 7)].into_iter().collect();
        let guard = DisjointExpertOwnershipGuard::from_peer_set(helper_owned.clone());
        let mut cache = AdaptiveExpertCache::new(2, 0.96, 1.5, Some(guard)).unwrap();

        // Helper-owned expert (0, 1) MUST NEVER be promoted to primary VRAM.
        let (gpu1, cpu1) = cache.record_routing(0, &[1, 2, 4], true);
        assert!(gpu1.is_empty());
        assert_eq!(cpu1, vec![1, 2, 4]);
        assert!(!cache.holds(0, 1));
        assert!(cache.holds(0, 2));
        assert!(cache.holds(0, 4));
        assert_eq!(cache.resident_count(), 2);
        assert_eq!(cache.ownership_guard().unwrap().skipped_duplicates(), 1);

        // Disjointness invariant: intersection(primary_resident, helper_owned) == empty.
        for key in cache.resident_experts() {
            assert!(!helper_owned.contains(key));
        }

        // Second routing hits cached (0, 2) and (0, 4); (0, 1) remains rejected by guard.
        let (gpu2, cpu2) = cache.record_routing(0, &[1, 2, 4], true);
        assert_eq!(gpu2, vec![2, 4]);
        assert_eq!(cpu2, vec![1]);
        assert_eq!(cache.ownership_guard().unwrap().skipped_duplicates(), 2);
        assert!(cache.hit_rate() > 0.3);

        // EMA decay cools (0, 2) and (0, 4); hotter (0, 9) evicts coldest once > 1.15x hysteresis.
        cache.decay_step();
        for _ in 0..5 {
            cache.record_routing(0, &[9], true);
        }
        assert!(cache.holds(0, 9));
        assert!(cache.evictions() >= 1);
        assert_eq!(cache.resident_count(), 2);

        // Live closure-based guard also enforces disjointness.
        let live_guard = DisjointExpertOwnershipGuard::from_fn(|lid, eid| lid == 3 && eid % 2 == 0);
        let mut live_cache = AdaptiveExpertCache::with_defaults(4, Some(live_guard));
        live_cache.record_routing(3, &[0, 1, 2, 3], true);
        assert!(!live_cache.holds(3, 0));
        assert!(!live_cache.holds(3, 2));
        assert!(live_cache.holds(3, 1));
        assert!(live_cache.holds(3, 3));
        assert_eq!(live_cache.ownership_guard().unwrap().skipped_duplicates(), 2);
    }

    #[test]
    fn moe_tail_skip_r4_r7_r10_and_adaptive_cum_prob_with_renormalization() {
        let w = vec![vec![0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.015, 0.005]];
        let idx = vec![vec![0, 1, 2, 3, 4, 5, 6, 7]];
        let orig_sum: f32 = w[0].iter().sum();

        // R4 fixed cap
        let r4 = apply_moe_tail_skip(&w, &idx, &TailSkipConfig::from_preset(MoeTailSkipPreset::R4))
            .unwrap();
        assert_eq!(r4.weights[0].len(), 4);
        assert_eq!(r4.indices[0], vec![0, 1, 2, 3]);
        let r4_sum: f32 = r4.weights[0].iter().sum();
        assert!((r4_sum - orig_sum).abs() < 1e-5);
        assert!((r4.stats.skipped_fraction - 0.5).abs() < 1e-6);
        assert!(r4.stats.retained_prob_mass >= 0.89);

        // R7 & R10 presets on 12-expert routing (unsorted input to verify descending sort)
        let w12 = vec![vec![
            0.01, 0.02, 0.30, 0.03, 0.20, 0.04, 0.15, 0.05, 0.10, 0.06, 0.025, 0.015,
        ]];
        let idx12 = vec![(0..12).collect::<Vec<_>>()];
        let r7 =
            apply_moe_tail_skip(&w12, &idx12, &TailSkipConfig::from_preset(MoeTailSkipPreset::R7))
                .unwrap();
        assert_eq!(r7.weights[0].len(), 7);
        assert_eq!(r7.indices[0][0], 2); // 0.30 first
        assert_eq!(r7.indices[0][1], 4); // 0.20 second
        assert_eq!(r7.indices[0][2], 6); // 0.15 third
        let sum12: f32 = w12[0].iter().sum();
        let sum_r7: f32 = r7.weights[0].iter().sum();
        assert!((sum_r7 - sum12).abs() < 1e-5);

        let r10 = apply_moe_tail_skip(
            &w12,
            &idx12,
            &TailSkipConfig::from_preset(MoeTailSkipPreset::R10),
        )
        .unwrap();
        assert_eq!(r10.weights[0].len(), 10);
        let sum_r10: f32 = r10.weights[0].iter().sum();
        assert!((sum_r10 - sum12).abs() < 1e-5);

        // Adaptive cumulative probability cutoff: 0.40 + 0.25 + 0.15 = 0.80 -> 3 active experts
        let ad = apply_moe_tail_skip(&w, &idx, &TailSkipConfig::adaptive(0.80, 2)).unwrap();
        assert!((ad.stats.mean_active_k - 3.0).abs() < 1e-12);
        let ad_sum: f32 = ad.weights[0].iter().sum();
        assert!((ad_sum - orig_sum).abs() < 1e-5);
        assert_eq!(ad.weights[0][3], 0.0);
        assert_eq!(ad.weights[0][7], 0.0);
    }

    #[test]
    fn adaptive_cache_hysteresis_and_zero_capacity_invariants() {
        // Capacity 0 never promotes anything
        let mut zero_cap = AdaptiveExpertCache::with_defaults(0, None);
        let (gpu, cpu) = zero_cap.record_routing(0, &[1, 2, 3], true);
        assert!(gpu.is_empty() && cpu == vec![1, 2, 3]);
        assert_eq!(zero_cap.resident_count(), 0);
        assert_eq!(zero_cap.promotions(), 0);

        // Hysteresis prevents thrashing: candidate with heat 2.0 cannot evict resident with heat 2.0
        // because 2.0 is NOT > 1.15 * 2.0 (2.30)
        let mut c = AdaptiveExpertCache::new(1, 0.96, 1.5, None).unwrap();
        c.record_routing(0, &[10], true); // resident (0,10), heat=1.0
        c.record_routing(0, &[10], true); // hit, heat=2.0
        c.record_routing(0, &[20], true); // miss, heat=1.0 (< 1.5)
        c.record_routing(0, &[20], true); // miss, heat=2.0 (<= 2.30) -> must NOT evict (0,10)
        assert!(c.holds(0, 10));
        assert!(!c.holds(0, 20));
        assert_eq!(c.evictions(), 0);

        // One more hit pushes (0,20) to 3.0 > 2.30 -> evicts (0,10)
        c.record_routing(0, &[20], true);
        assert!(c.holds(0, 20));
        assert!(!c.holds(0, 10));
        assert_eq!(c.evictions(), 1);
    }

    #[test]
    fn moe_tail_skip_rejects_invalid_inputs() {
        let cfg = TailSkipConfig::default();
        assert!(apply_moe_tail_skip(&[vec![0.5, 0.5]], &[], &cfg).is_err());
        assert!(apply_moe_tail_skip(&[vec![f32::NAN, 0.5]], &[vec![0, 1]], &cfg).is_err());
        assert!(apply_moe_tail_skip(&[vec![-0.1, 0.5]], &[vec![0, 1]], &cfg).is_err());
        assert!(apply_moe_tail_skip(
            &[vec![0.5, 0.5]],
            &[vec![0, 1]],
            &TailSkipConfig {
                min_cum_prob: Some(0.0),
                ..cfg
            }
        )
        .is_err());
    }
}

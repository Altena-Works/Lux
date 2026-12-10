//! Offline Idle-Time Continual Adapter Consolidation Guards & Episodic Replay
//! (`src/photon_r/giant/sleep_consolidator.py`).
//!
//! Architectural separation:
//! - **Awake / Online Serving**: Base model weights stay 100% frozen; high-surprise turns are
//!   recorded in [`EpisodicReplayBuffer`] with ZERO online weight mutation.
//! - **Surprise Gate**: [`compute_co_refresh_attention_shift_surprise`] computes far-mass gated
//!   Top-K KL `KL(p_refreshed || p_compressed) * 1[far_mass > far_mass_threshold]` in nats.
//! - **Offline Sleep Guard**: [`SleepForgettingGuard`] snapshots exact pre-sleep adapter weights
//!   before consolidation and automatically rolls back to an exact `0.0` weight diff whenever
//!   anchor KL regresses beyond `max_anchor_kl_regression` (or becomes non-finite), blocking save.

use std::collections::BTreeMap;

use lux_kv::adapter::PhotonLayerAdapter;

use crate::exstrata_gate::kl_nats_f64;
use crate::GiantError;

/// Named adapter tensor map used for deterministic pre-sleep weight snapshots and rollbacks.
pub type AdapterWeights = BTreeMap<String, Vec<f32>>;

/// Default minimum token length for an episodic trace (`sleep_consolidator.py:118`).
pub const MIN_EPISODIC_TRACE_LEN: usize = 16;

/// Default maximum anchor KL regression tolerated during sleep consolidation (`0.05` nats).
pub const DEFAULT_MAX_ANCHOR_KL_REGRESSION: f64 = 0.05;

/// Compact daytime episodic memory record captured during stateless online serving.
#[derive(Clone, Debug, PartialEq)]
pub struct EpisodicTrace {
    pub trace_id: String,
    pub token_ids: Vec<u32>,
    /// Higher = stronger entropy / circuit-breaker / Co-Refresh rescue signal.
    pub surprise_score: f64,
    pub rescued_blocks: usize,
    pub domain_tag: String,
}

/// Bounded priority buffer of high-surprise daytime episodic traces (zero online weight mutation).
#[derive(Clone, Debug)]
pub struct EpisodicReplayBuffer {
    max_traces: usize,
    min_surprise_threshold: f64,
    traces: Vec<EpisodicTrace>,
}

impl EpisodicReplayBuffer {
    /// Creates a bounded priority replay buffer (`max_traces >= 1`).
    pub fn new(max_traces: usize, min_surprise_threshold: f64) -> Self {
        Self {
            max_traces: max_traces.max(1),
            min_surprise_threshold,
            traces: Vec::new(),
        }
    }

    /// Creates a buffer with Lux v0.8 defaults (`max_traces = 128`, `min_surprise_threshold = 0.0`).
    pub fn with_defaults() -> Self {
        Self::new(128, 0.0)
    }

    pub fn len(&self) -> usize {
        self.traces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.traces.is_empty()
    }

    pub fn max_traces(&self) -> usize {
        self.max_traces
    }

    /// Records a daytime episodic trace if `surprise_score >= min_surprise_threshold`,
    /// `surprise_score` is finite, and `token_ids.len() >= 16`. Evicts lowest-surprise traces when
    /// capacity is exceeded. Never mutates model or adapter weights.
    pub fn record_trace(
        &mut self,
        trace_id: impl Into<String>,
        token_ids: Vec<u32>,
        surprise_score: f64,
        rescued_blocks: usize,
        domain_tag: impl Into<String>,
    ) -> bool {
        if !surprise_score.is_finite()
            || surprise_score < self.min_surprise_threshold
            || token_ids.len() < MIN_EPISODIC_TRACE_LEN
        {
            return false;
        }
        self.traces.push(EpisodicTrace {
            trace_id: trace_id.into(),
            token_ids,
            surprise_score,
            rescued_blocks,
            domain_tag: domain_tag.into(),
        });
        if self.traces.len() > self.max_traces {
            // Stable descending sort preserves insertion order on exact ties.
            self.traces
                .sort_by(|a, b| b.surprise_score.total_cmp(&a.surprise_score));
            self.traces.truncate(self.max_traces);
        }
        true
    }

    /// Returns the top `k.max(1)` highest-surprise daytime traces for offline sleep replay.
    pub fn sample_top_surprise(&self, k: usize) -> Vec<EpisodicTrace> {
        let mut ordered = self.traces.clone();
        ordered.sort_by(|a, b| b.surprise_score.total_cmp(&a.surprise_score));
        ordered.truncate(k.max(1));
        ordered
    }

    /// Builds fixed-length replay sequences from `traces` (truncating or cyclically repeating short
    /// traces, matching `SleepTimeConsolidator._build_fixed_len_batches`).
    pub fn build_fixed_len_batches(traces: &[EpisodicTrace], seq_len: usize) -> Vec<Vec<u32>> {
        if seq_len == 0 {
            return Vec::new();
        }
        let mut batches = Vec::with_capacity(traces.len());
        for tr in traces {
            if tr.token_ids.is_empty() {
                continue;
            }
            if tr.token_ids.len() >= seq_len {
                batches.push(tr.token_ids[..seq_len].to_vec());
            } else {
                let mut seq = Vec::with_capacity(seq_len);
                while seq.len() < seq_len {
                    let rem = seq_len - seq.len();
                    let take = rem.min(tr.token_ids.len());
                    seq.extend_from_slice(&tr.token_ids[..take]);
                }
                batches.push(seq);
            }
        }
        batches
    }

    pub fn clear(&mut self) {
        self.traces.clear();
    }
}

/// Computes the Carbon anchor repetition count for sleep-cycle replay mixing
/// (`sleep_consolidator.py:315-316`): `clamp(round((anchor_w / max(1e-6, ep_w)) * n_ep / n_anc), 1, 4)`.
pub fn compute_anchor_replay_repetitions(
    num_episodic: usize,
    num_anchors: usize,
    episodic_weight: f64,
    anchor_weight: f64,
) -> usize {
    if num_anchors == 0 {
        return 0;
    }
    let ratio = anchor_weight / episodic_weight.max(1e-6);
    let raw = (ratio * num_episodic as f64 / num_anchors as f64).round() as isize;
    raw.clamp(1, 4) as usize
}

/// Carbon-contract Surprise metric: Co-Refresh Attention-Shift KL gated by far-context mass
/// (`sleep_consolidator.py:60-95`).
///
/// Computes `KL(p_refreshed || p_compressed) * 1[far_mass > far_mass_threshold]` in nats over the
/// Top-`top_k` support of `logits_refreshed` (averaged across positions in `[num_positions, vocab_size]`).
pub fn compute_co_refresh_attention_shift_surprise(
    logits_compressed: &[f32],
    logits_refreshed: &[f32],
    vocab_size: usize,
    far_mass: f64,
    far_mass_threshold: f64,
    top_k: usize,
) -> Result<f64, GiantError> {
    if vocab_size == 0 || top_k == 0 {
        return Err(GiantError::InvalidParameter(
            "vocab_size and top_k must be > 0",
        ));
    }
    if !far_mass.is_finite() || !far_mass_threshold.is_finite() {
        return Err(GiantError::NonFiniteInput(
            "far_mass and far_mass_threshold must be finite",
        ));
    }
    if logits_compressed.is_empty() {
        return Err(GiantError::EmptyInput("logits must not be empty"));
    }
    if logits_compressed.len() != logits_refreshed.len() {
        return Err(GiantError::ShapeMismatch(
            "logits_compressed and logits_refreshed lengths must match",
        ));
    }
    if !logits_compressed.len().is_multiple_of(vocab_size) {
        return Err(GiantError::ShapeMismatch(
            "logit slice length must be a multiple of vocab_size",
        ));
    }
    if logits_compressed.iter().any(|x| !x.is_finite())
        || logits_refreshed.iter().any(|x| !x.is_finite())
    {
        return Err(GiantError::NonFiniteInput("logits must be finite"));
    }

    if far_mass <= far_mass_threshold {
        return Ok(0.0);
    }

    let n_pos = logits_refreshed.len() / vocab_size;
    let k = top_k.min(vocab_size);
    let mut kl_sum = 0.0f64;

    for pos in 0..n_pos {
        let off = pos * vocab_size;
        let r_row = &logits_refreshed[off..off + vocab_size];
        let c_row = &logits_compressed[off..off + vocab_size];

        let mut order: Vec<usize> = (0..vocab_size).collect();
        order.sort_by(|&a, &b| r_row[b].total_cmp(&r_row[a]).then_with(|| a.cmp(&b)));
        let rv: Vec<f64> = order[..k].iter().map(|&i| f64::from(r_row[i])).collect();
        let cv: Vec<f64> = order[..k].iter().map(|&i| f64::from(c_row[i])).collect();
        kl_sum += kl_nats_f64(&rv, &cv);
    }

    Ok((kl_sum / n_pos as f64).max(0.0))
}

/// Computes the maximum absolute elementwise difference between two [`AdapterWeights`] maps.
/// Returns `f64::INFINITY` if keys or tensor lengths differ.
pub fn max_abs_weight_diff(a: &AdapterWeights, b: &AdapterWeights) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let mut max_diff = 0.0f64;
    for (k, va) in a {
        let Some(vb) = b.get(k) else {
            return f64::INFINITY;
        };
        if va.len() != vb.len() {
            return f64::INFINITY;
        }
        for (&xa, &xb) in va.iter().zip(vb.iter()) {
            let d = (f64::from(xa) - f64::from(xb)).abs();
            if d.is_nan() || d > max_diff {
                max_diff = d;
            }
        }
    }
    max_diff
}

/// Extracts all trainable `f32` parameters from a [`PhotonLayerAdapter`] into an [`AdapterWeights`]
/// map suitable for [`SleepForgettingGuard`].
pub fn extract_layer_adapter_weights(adapter: &PhotonLayerAdapter) -> AdapterWeights {
    let pfx = format!("layer_{}", adapter.layer_id);
    let mut map = AdapterWeights::new();
    map.insert(format!("{pfx}.salience_in.weight"), adapter.salience_in.weight.clone());
    map.insert(format!("{pfx}.salience_in.bias"), adapter.salience_in.bias.clone());
    map.insert(format!("{pfx}.salience_out.weight"), adapter.salience_out.weight.clone());
    map.insert(format!("{pfx}.salience_out.bias"), adapter.salience_out.bias.clone());
    map.insert(format!("{pfx}.log_tau"), adapter.log_tau.clone());
    map.insert(
        format!("{pfx}.val_res_sal_weight"),
        adapter.val_res_sal_weight.clone(),
    );
    map.insert(
        format!("{pfx}.key_contrast_sal_weight"),
        adapter.key_contrast_sal_weight.clone(),
    );
    map.insert(format!("{pfx}.val_in.weight"), adapter.val_in.weight.clone());
    map.insert(format!("{pfx}.val_in.bias"), adapter.val_in.bias.clone());
    map.insert(format!("{pfx}.val_out.weight"), adapter.val_out.weight.clone());
    map.insert(format!("{pfx}.val_out.bias"), adapter.val_out.bias.clone());
    map.insert(format!("{pfx}.val_res_scale"), adapter.val_res_scale.clone());
    map.insert(format!("{pfx}.delta_tier_123"), adapter.delta_tier_123.clone());
    map
}

/// Restores all trainable `f32` parameters of a [`PhotonLayerAdapter`] from an [`AdapterWeights`]
/// snapshot, validating exact key and shape equality before mutating.
pub fn apply_layer_adapter_weights(
    adapter: &mut PhotonLayerAdapter,
    weights: &AdapterWeights,
) -> Result<(), GiantError> {
    let pfx = format!("layer_{}", adapter.layer_id);
    let fetch = |suffix: &str, expected_len: usize| -> Result<&Vec<f32>, GiantError> {
        let key = format!("{pfx}.{suffix}");
        let v = weights
            .get(&key)
            .ok_or(GiantError::ShapeMismatch("missing adapter tensor key in snapshot"))?;
        if v.len() != expected_len {
            return Err(GiantError::ShapeMismatch(
                "adapter tensor length mismatch in snapshot",
            ));
        }
        Ok(v)
    };

    let sal_in_w = fetch("salience_in.weight", adapter.salience_in.weight.len())?.clone();
    let sal_in_b = fetch("salience_in.bias", adapter.salience_in.bias.len())?.clone();
    let sal_out_w = fetch("salience_out.weight", adapter.salience_out.weight.len())?.clone();
    let sal_out_b = fetch("salience_out.bias", adapter.salience_out.bias.len())?.clone();
    let log_tau = fetch("log_tau", adapter.log_tau.len())?.clone();
    let val_res_sal = fetch("val_res_sal_weight", adapter.val_res_sal_weight.len())?.clone();
    let key_c_sal = fetch(
        "key_contrast_sal_weight",
        adapter.key_contrast_sal_weight.len(),
    )?
    .clone();
    let val_in_w = fetch("val_in.weight", adapter.val_in.weight.len())?.clone();
    let val_in_b = fetch("val_in.bias", adapter.val_in.bias.len())?.clone();
    let val_out_w = fetch("val_out.weight", adapter.val_out.weight.len())?.clone();
    let val_out_b = fetch("val_out.bias", adapter.val_out.bias.len())?.clone();
    let val_res_scale = fetch("val_res_scale", adapter.val_res_scale.len())?.clone();
    let delta_tier = fetch("delta_tier_123", adapter.delta_tier_123.len())?.clone();

    adapter.salience_in.weight = sal_in_w;
    adapter.salience_in.bias = sal_in_b;
    adapter.salience_out.weight = sal_out_w;
    adapter.salience_out.bias = sal_out_b;
    adapter.log_tau = log_tau;
    adapter.val_res_sal_weight = val_res_sal;
    adapter.key_contrast_sal_weight = key_c_sal;
    adapter.val_in.weight = val_in_w;
    adapter.val_in.bias = val_in_b;
    adapter.val_out.weight = val_out_w;
    adapter.val_out.bias = val_out_b;
    adapter.val_res_scale = val_res_scale;
    adapter.delta_tier_123 = delta_tier;
    Ok(())
}

/// Decision produced by [`SleepForgettingGuard`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepGuardOutcome {
    /// Anchor KL stayed within threshold; consolidated adapter weights are committed.
    Committed,
    /// Anchor KL regressed beyond threshold (or became non-finite); exact pre-sleep weights restored.
    RolledBack,
}

/// Audit report from a [`SleepForgettingGuard`] commit/rollback decision.
#[derive(Clone, Debug, PartialEq)]
pub struct SleepGuardReport {
    pub anchor_kl_before: f64,
    pub anchor_kl_after: f64,
    pub max_anchor_kl_regression: f64,
    pub forgetting_guard_passed: bool,
    pub rolled_back: bool,
    pub outcome: SleepGuardOutcome,
    /// Maximum absolute weight diff vs. pre-sleep snapshot AFTER commit/rollback (strictly `0.0`
    /// when `rolled_back == true`).
    pub post_guard_max_weight_diff: f64,
    /// Whether callers are permitted to persist the consolidated adapter to disk.
    pub allow_save: bool,
}

/// Transactional pre-sleep snapshot / commit / automatic rollback guard preventing catastrophic
/// forgetting during offline Sleep-Time Consolidation (`sleep_consolidator.py:320-359`).
#[derive(Clone, Debug)]
pub struct SleepForgettingGuard {
    max_anchor_kl_regression: f64,
    snapshot: Option<AdapterWeights>,
    anchor_kl_before: Option<f64>,
    commits: u64,
    rollbacks: u64,
}

impl SleepForgettingGuard {
    /// Creates a forgetting guard with the given `max_anchor_kl_regression` threshold in nats.
    /// Negative thresholds are permitted (e.g., `-100.0` to force rollback verification).
    pub fn new(max_anchor_kl_regression: f64) -> Result<Self, GiantError> {
        if !max_anchor_kl_regression.is_finite() {
            return Err(GiantError::NonFiniteInput(
                "max_anchor_kl_regression must be finite",
            ));
        }
        Ok(Self {
            max_anchor_kl_regression,
            snapshot: None,
            anchor_kl_before: None,
            commits: 0,
            rollbacks: 0,
        })
    }

    /// Creates a guard with the default `0.05` nat regression tolerance.
    pub fn with_default_threshold() -> Self {
        Self {
            max_anchor_kl_regression: DEFAULT_MAX_ANCHOR_KL_REGRESSION,
            snapshot: None,
            anchor_kl_before: None,
            commits: 0,
            rollbacks: 0,
        }
    }

    /// Snapshots exact pre-sleep adapter weights and records baseline `anchor_kl_before`.
    pub fn begin_sleep_cycle(
        &mut self,
        weights: &AdapterWeights,
        anchor_kl_before: f64,
    ) -> Result<(), GiantError> {
        if !anchor_kl_before.is_finite() {
            return Err(GiantError::NonFiniteInput(
                "anchor_kl_before must be finite",
            ));
        }
        for v in weights.values() {
            if v.iter().any(|x| !x.is_finite()) {
                return Err(GiantError::NonFiniteInput(
                    "pre-sleep adapter weights must be finite",
                ));
            }
        }
        self.snapshot = Some(weights.clone());
        self.anchor_kl_before = Some(anchor_kl_before);
        Ok(())
    }

    pub fn has_active_snapshot(&self) -> bool {
        self.snapshot.is_some()
    }

    pub fn commits(&self) -> u64 {
        self.commits
    }

    pub fn rollbacks(&self) -> u64 {
        self.rollbacks
    }

    /// Evaluates post-sleep `anchor_kl_after` and either commits `current_weights` or automatically
    /// restores the exact pre-sleep snapshot (`post_guard_max_weight_diff == 0.0`).
    pub fn evaluate_and_finalize(
        &mut self,
        current_weights: &mut AdapterWeights,
        anchor_kl_after: f64,
        has_anchors: bool,
    ) -> Result<SleepGuardReport, GiantError> {
        let Some(snap) = self.snapshot.take() else {
            return Err(GiantError::SnapshotMissing);
        };
        let kl_before = self.anchor_kl_before.take().unwrap_or(0.0);

        let weights_finite = current_weights
            .values()
            .all(|v| v.iter().all(|x| x.is_finite()));
        let kl_ok = !has_anchors
            || (anchor_kl_after.is_finite()
                && anchor_kl_after <= kl_before + self.max_anchor_kl_regression);
        let forgetting_guard_passed = weights_finite && kl_ok;

        if !forgetting_guard_passed {
            *current_weights = snap.clone();
            let diff = max_abs_weight_diff(&snap, current_weights);
            self.rollbacks += 1;
            Ok(SleepGuardReport {
                anchor_kl_before: kl_before,
                anchor_kl_after,
                max_anchor_kl_regression: self.max_anchor_kl_regression,
                forgetting_guard_passed: false,
                rolled_back: true,
                outcome: SleepGuardOutcome::RolledBack,
                post_guard_max_weight_diff: diff,
                allow_save: false,
            })
        } else {
            let diff = max_abs_weight_diff(&snap, current_weights);
            self.commits += 1;
            Ok(SleepGuardReport {
                anchor_kl_before: kl_before,
                anchor_kl_after,
                max_anchor_kl_regression: self.max_anchor_kl_regression,
                forgetting_guard_passed: true,
                rolled_back: false,
                outcome: SleepGuardOutcome::Committed,
                post_guard_max_weight_diff: diff,
                allow_save: true,
            })
        }
    }

    /// Runs a full transactional sleep update closure: snapshots `weights`, executes `update_fn`
    /// returning `anchor_kl_after`, and commits or auto-rolls back atomically.
    pub fn guard_sleep_update<F>(
        &mut self,
        weights: &mut AdapterWeights,
        anchor_kl_before: f64,
        has_anchors: bool,
        update_fn: F,
    ) -> Result<SleepGuardReport, GiantError>
    where
        F: FnOnce(&mut AdapterWeights) -> f64,
    {
        self.begin_sleep_cycle(weights, anchor_kl_before)?;
        let kl_after = update_fn(weights);
        self.evaluate_and_finalize(weights, kl_after, has_anchors)
    }
}

#[cfg(test)]
mod tests {
    use lux_math::rope::RoPESpec;

    use super::*;

    #[test]
    fn episodic_replay_buffer_priority_eviction_and_zero_weight_mutation() {
        let mut buf = EpisodicReplayBuffer::new(3, 0.5);
        // Reject below threshold, short (<16 tokens), and NaN surprise
        assert!(!buf.record_trace("low", (0..40).collect(), 0.2, 0, "general"));
        assert!(!buf.record_trace("short", (0..10).collect(), 5.0, 1, "code"));
        assert!(!buf.record_trace("nan", (0..40).collect(), f64::NAN, 1, "code"));
        assert!(buf.is_empty());

        assert!(buf.record_trace("user_ep_1", (0..40).collect(), 2.4, 3, "code"));
        assert!(buf.record_trace("user_ep_2", (0..40).collect(), 1.1, 1, "qa"));
        assert!(buf.record_trace("user_ep_3", (0..40).collect(), 3.8, 5, "legal"));
        assert!(buf.record_trace("user_ep_4", (0..40).collect(), 2.9, 4, "code"));

        // Evicted lowest surprise (1.1), retained top-3: (3.8, 2.9, 2.4)
        assert_eq!(buf.len(), 3);
        let top2 = buf.sample_top_surprise(2);
        let ids: Vec<&str> = top2.iter().map(|t| t.trace_id.as_str()).collect();
        assert_eq!(ids, vec!["user_ep_3", "user_ep_4"]);

        // Fixed-len batch builder truncates long traces and repeats short ones cleanly
        let short_trace = EpisodicTrace {
            trace_id: "t".to_string(),
            token_ids: vec![1, 2, 3],
            surprise_score: 2.0,
            rescued_blocks: 1,
            domain_tag: "qa".to_string(),
        };
        let batches = EpisodicReplayBuffer::build_fixed_len_batches(&[short_trace], 8);
        assert_eq!(batches, vec![vec![1, 2, 3, 1, 2, 3, 1, 2]]);

        // Anchor replay repetition schedule (1.5 / 0.25 = 6.0 -> clamped to 4)
        assert_eq!(compute_anchor_replay_repetitions(6, 2, 0.25, 1.5), 4);
        assert_eq!(compute_anchor_replay_repetitions(6, 0, 0.25, 1.5), 0);
    }

    #[test]
    fn co_refresh_attention_shift_surprise_far_mass_gate_and_topk_kl() {
        let lc = vec![1.0f32, 0.0, 0.0, 0.0];
        let lr = vec![0.0f32, 4.0, 0.0, 0.0];

        // Below far_mass threshold -> strictly gated to 0.0
        let gated =
            compute_co_refresh_attention_shift_surprise(&lc, &lr, 4, 0.01, 0.05, 256).unwrap();
        assert_eq!(gated, 0.0);

        // At exact threshold (<=) -> still 0.0
        let boundary =
            compute_co_refresh_attention_shift_surprise(&lc, &lr, 4, 0.05, 0.05, 256).unwrap();
        assert_eq!(boundary, 0.0);

        // Above far_mass threshold -> strong positive KL divergence (> 0.5 nats)
        let active =
            compute_co_refresh_attention_shift_surprise(&lc, &lr, 4, 0.40, 0.05, 256).unwrap();
        assert!(active > 0.5, "expected >0.5 nats surprise, got {active}");

        // Identical logits -> 0.0 even when gate is open
        let same =
            compute_co_refresh_attention_shift_surprise(&lr, &lr, 4, 0.80, 0.05, 2).unwrap();
        assert!(same < 1e-12);
    }

    #[test]
    fn sleep_forgetting_guard_commit_and_forced_rollback_exact_zero_weight_diff() {
        let spec = RoPESpec {
            head_dim: 16,
            rotary_dim: 8,
            rope_theta: 10_000.0,
            yarn_factor: None,
            yarn_original_max_pos: None,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
        };
        let mut adapter = PhotonLayerAdapter::new(0, 4, 2, spec, 8).unwrap();
        adapter.log_tau = vec![0.25, -0.15];
        adapter.delta_tier_123[0] = -0.5;
        let orig_weights = extract_layer_adapter_weights(&adapter);

        // 1. Forced rollback (`max_anchor_kl_regression = -100.0` mirrors Python test_v08_upgrades.py)
        let mut working = orig_weights.clone();
        let mut guard_fail = SleepForgettingGuard::new(-100.0).unwrap();
        let rep_rb = guard_fail
            .guard_sleep_update(&mut working, 0.10, true, |w| {
                // Aggressively corrupt every parameter during simulated consolidation
                for vals in w.values_mut() {
                    for x in vals.iter_mut() {
                        *x += 3.75;
                    }
                }
                0.12 // Still fails because 0.12 > 0.10 + (-100.0)
            })
            .unwrap();

        assert!(!rep_rb.forgetting_guard_passed);
        assert!(rep_rb.rolled_back);
        assert_eq!(rep_rb.outcome, SleepGuardOutcome::RolledBack);
        assert!(!rep_rb.allow_save);
        assert_eq!(rep_rb.post_guard_max_weight_diff, 0.0);
        assert_eq!(max_abs_weight_diff(&orig_weights, &working), 0.0);
        assert_eq!(working, orig_weights);
        assert_eq!(guard_fail.rollbacks(), 1);
        assert_eq!(guard_fail.commits(), 0);

        // Apply back to PhotonLayerAdapter and confirm bit-identical round-trip
        apply_layer_adapter_weights(&mut adapter, &working).unwrap();
        assert_eq!(extract_layer_adapter_weights(&adapter), orig_weights);

        // 2. Regression beyond normal 0.05 threshold also triggers exact 0.0 diff rollback
        let mut guard_std = SleepForgettingGuard::with_default_threshold();
        let rep_regress = guard_std
            .guard_sleep_update(&mut working, 0.10, true, |w| {
                w.get_mut("layer_0.log_tau").unwrap()[0] = 9.0;
                0.20 // +0.10 regression > 0.05 threshold -> rollback!
            })
            .unwrap();
        assert!(rep_regress.rolled_back);
        assert_eq!(rep_regress.post_guard_max_weight_diff, 0.0);
        assert_eq!(max_abs_weight_diff(&orig_weights, &working), 0.0);

        // 3. NaN weight corruption or NaN anchor_kl_after also triggers exact rollback
        let rep_nan = guard_std
            .guard_sleep_update(&mut working, 0.10, true, |w| {
                w.get_mut("layer_0.log_tau").unwrap()[0] = f32::NAN;
                0.09
            })
            .unwrap();
        assert!(rep_nan.rolled_back);
        assert_eq!(rep_nan.post_guard_max_weight_diff, 0.0);
        assert_eq!(working, orig_weights);

        // 4. Safe consolidation within 0.05 nat regression commits and allows saving
        let rep_ok = guard_std
            .guard_sleep_update(&mut working, 0.10, true, |w| {
                w.get_mut("layer_0.log_tau").unwrap()[0] = 0.30;
                0.12 // +0.02 <= 0.05 -> commit!
            })
            .unwrap();
        assert!(rep_ok.forgetting_guard_passed);
        assert!(!rep_ok.rolled_back);
        assert_eq!(rep_ok.outcome, SleepGuardOutcome::Committed);
        assert!(rep_ok.allow_save);
        assert!((rep_ok.post_guard_max_weight_diff - 0.05).abs() < 1e-6);
        assert_eq!(working["layer_0.log_tau"][0], 0.30);
        assert_eq!(guard_std.commits(), 1);
        assert_eq!(guard_std.rollbacks(), 2);

        // 5. Finalizing without an active snapshot errors cleanly
        assert_eq!(
            guard_std.evaluate_and_finalize(&mut working, 0.10, true),
            Err(GiantError::SnapshotMissing)
        );
    }
}

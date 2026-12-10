//! Offline Idle-Time Sleep-Time Consolidator (`src/photon_r/giant/sleep_consolidator.py`).
//!
//! Orchestrates:
//! 1. [`lux_giant::sleep_guard::EpisodicReplayBuffer`] (top-surprise daytime traces, zero online weight mutation).
//! 2. Carbon anchor-weighted replay mixing (`compute_anchor_replay_repetitions`).
//! 3. Pure-Rust [`crate::distill::distill_adapter`] on the tiny [`PhotonLayerAdapter`] (base weights 100% frozen).
//! 4. [`lux_giant::sleep_guard::SleepForgettingGuard`] enforcing automatic pre-sleep rollback with
//!    exact `0.0` weight diff whenever anchor KL regresses beyond `max_anchor_kl_regression` (and
//!    blocking disk persistence on rollback).

use std::fs;
use std::path::PathBuf;

use lux_giant::sleep_guard::{
    apply_layer_adapter_weights, compute_anchor_replay_repetitions, extract_layer_adapter_weights,
    max_abs_weight_diff, EpisodicReplayBuffer, EpisodicTrace, SleepForgettingGuard,
    SleepGuardReport, DEFAULT_MAX_ANCHOR_KL_REGRESSION,
};
use lux_kv::adapter::PhotonLayerAdapter;

use crate::distill::{
    distill_adapter, evaluate_dataset_kl, DistillConfig, DistillReport, DistillSample,
    FrozenBaseHead,
};
use crate::CalibrateError;

/// Configuration for an offline Sleep-Time Consolidation cycle (`sleep_consolidator.py:280-298`).
#[derive(Clone, Debug)]
pub struct SleepConsolidationConfig {
    /// Maximum number of top-surprise daytime traces sampled from [`EpisodicReplayBuffer`].
    pub top_k_traces: usize,
    /// Stage-2 distillation configuration (WSD, Top-K KL + CE, EMA, plateau detection).
    pub distill: DistillConfig,
    /// Maximum tolerated anchor KL regression in nats (`default = 0.05`).
    /// Negative values (e.g., `-100.0`) deterministically force rollback verification.
    pub max_anchor_kl_regression: f64,
    /// Relative weight of episodic traces in replay mix (`default = 0.25`).
    pub episodic_weight: f64,
    /// Relative weight of general-domain anchors in replay mix (`default = 1.5`).
    pub anchor_weight: f64,
    /// Optional path to persist the consolidated adapter binary ONLY if forgetting guard passes.
    pub save_path: Option<PathBuf>,
}

impl Default for SleepConsolidationConfig {
    fn default() -> Self {
        Self {
            top_k_traces: 6,
            distill: DistillConfig::default(),
            max_anchor_kl_regression: DEFAULT_MAX_ANCHOR_KL_REGRESSION,
            episodic_weight: 0.25,
            anchor_weight: 1.5,
            save_path: None,
        }
    }
}

/// Complete audit report returned by [`SleepTimeConsolidator::consolidate_sleep_cycle`].
#[derive(Clone, Debug)]
pub struct SleepConsolidationReport {
    pub traces_replayed: usize,
    pub anchor_samples_mixed: usize,
    pub anchor_repetitions: usize,
    pub mean_replay_surprise: f64,
    pub distill_report: DistillReport,
    pub guard_report: SleepGuardReport,
    pub saved_adapter_path: Option<PathBuf>,
}

/// Offline Sleep-Time Compute orchestrator uniting [`EpisodicReplayBuffer`], [`distill_adapter`],
/// and [`SleepForgettingGuard`].
#[derive(Clone, Debug)]
pub struct SleepTimeConsolidator {
    guard: SleepForgettingGuard,
}

impl SleepTimeConsolidator {
    /// Creates a consolidator with the given `max_anchor_kl_regression` threshold in nats.
    pub fn new(max_anchor_kl_regression: f64) -> Result<Self, CalibrateError> {
        Ok(Self {
            guard: SleepForgettingGuard::new(max_anchor_kl_regression)?,
        })
    }

    /// Creates a consolidator with the default `0.05` nat anchor regression threshold.
    pub fn with_default_guard() -> Self {
        Self {
            guard: SleepForgettingGuard::with_default_threshold(),
        }
    }

    pub fn commits(&self) -> u64 {
        self.guard.commits()
    }

    pub fn rollbacks(&self) -> u64 {
        self.guard.rollbacks()
    }

    /// Runs one offline Sleep-Time Consolidation cycle with Carbon forgetting-guard rollback.
    ///
    /// - Samples top-`k` surprise traces from `replay_buffer`.
    /// - Converts each sampled [`EpisodicTrace`] into a [`DistillSample`] via `trace_to_sample`.
    /// - Mixes episodic samples with `anchor_samples` using Carbon anchor repetition weighting.
    /// - Snapshots exact pre-sleep adapter parameters (including `tau_bg`) and measures `anchor_kl_before`.
    /// - Runs [`distill_adapter`] with 100% frozen `base_head`.
    /// - Measures `anchor_kl_after` and passes the decision to [`SleepForgettingGuard`]:
    ///   - On regression (`anchor_kl_after > anchor_kl_before + max_anchor_kl_regression` or non-finite),
    ///     restores the exact pre-sleep adapter weights (`post_guard_max_weight_diff == 0.0`) and
    ///     skips writing `cfg.save_path`.
    ///   - On pass, commits the consolidated adapter and optionally writes `cfg.save_path`.
    pub fn consolidate_sleep_cycle<F>(
        &mut self,
        adapter: &mut PhotonLayerAdapter,
        base_head: &FrozenBaseHead,
        replay_buffer: &EpisodicReplayBuffer,
        anchor_samples: &[DistillSample],
        cfg: &SleepConsolidationConfig,
        mut trace_to_sample: F,
    ) -> Result<SleepConsolidationReport, CalibrateError>
    where
        F: FnMut(&EpisodicTrace, &PhotonLayerAdapter, &FrozenBaseHead) -> Result<DistillSample, CalibrateError>,
    {
        if replay_buffer.is_empty() {
            return Err(CalibrateError::EmptyInput(
                "EpisodicReplayBuffer is empty; record daytime traces before sleep consolidation",
            ));
        }

        let traces = replay_buffer.sample_top_surprise(cfg.top_k_traces);
        let mean_replay_surprise =
            traces.iter().map(|t| t.surprise_score).sum::<f64>() / (traces.len() as f64);

        let mut mixed_samples = Vec::with_capacity(traces.len() + anchor_samples.len() * 4);
        for tr in &traces {
            mixed_samples.push(trace_to_sample(tr, adapter, base_head)?);
        }

        let anchor_repetitions = compute_anchor_replay_repetitions(
            traces.len(),
            anchor_samples.len(),
            cfg.episodic_weight,
            cfg.anchor_weight,
        );
        for _ in 0..anchor_repetitions {
            mixed_samples.extend_from_slice(anchor_samples);
        }

        let anchor_kl_before = evaluate_dataset_kl(
            adapter,
            base_head,
            anchor_samples,
            cfg.distill.temperature,
            cfg.distill.top_k_kl,
        )?;

        // Exact pre-sleep snapshot (all f32 adapter tensors + scalar tau_bg)
        let pre_weights = extract_layer_adapter_weights(adapter);
        let pre_tau_bg = adapter.tau_bg;
        self.guard.begin_sleep_cycle(&pre_weights, anchor_kl_before)?;

        let distill_report = distill_adapter(adapter, base_head, &mixed_samples, &cfg.distill)?;

        let anchor_kl_after = evaluate_dataset_kl(
            adapter,
            base_head,
            anchor_samples,
            cfg.distill.temperature,
            cfg.distill.top_k_kl,
        )?;

        let mut post_weights = extract_layer_adapter_weights(adapter);
        let guard_report = self.guard.evaluate_and_finalize(
            &mut post_weights,
            anchor_kl_after,
            !anchor_samples.is_empty(),
        )?;

        let mut saved_adapter_path = None;
        if guard_report.rolled_back {
            // Strict automatic rollback: restore exact bit-identical pre-sleep adapter weights.
            apply_layer_adapter_weights(adapter, &post_weights)?;
            adapter.tau_bg = pre_tau_bg;
            debug_assert_eq!(
                max_abs_weight_diff(&pre_weights, &extract_layer_adapter_weights(adapter)),
                0.0
            );
        } else if let Some(ref save_p) = cfg.save_path {
            if let Some(parent) = save_p.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(save_p, adapter.to_bytes()?)?;
            saved_adapter_path = Some(save_p.clone());
        }

        Ok(SleepConsolidationReport {
            traces_replayed: traces.len(),
            anchor_samples_mixed: anchor_samples.len(),
            anchor_repetitions,
            mean_replay_surprise,
            distill_report,
            guard_report,
            saved_adapter_path,
        })
    }
}

#[cfg(test)]
mod tests {
    use lux_giant::sleep_guard::SleepGuardOutcome;

    use crate::distill::test_helpers::build_synthetic_fixture;
    use crate::wsd::WsdConfig;

    use super::*;

    fn trace_mapper(
        tr: &EpisodicTrace,
        adapter: &PhotonLayerAdapter,
        base_head: &FrozenBaseHead,
    ) -> Result<DistillSample, CalibrateError> {
        // Deterministic token-derived synthetic block matching the trace's token stream
        let h_q = adapter.num_q_heads;
        let h_kv = adapter.num_kv_heads;
        let d = adapter.spec.head_dim;
        let c_b = 6;
        let n_ex = 2;

        let mut keys_pre = vec![0.0f64; h_kv * c_b * d];
        let mut values = vec![0.0f64; h_kv * c_b * d];
        for h in 0..h_kv {
            for t in 0..c_b {
                let tok = tr.token_ids[(h * c_b + t) % tr.token_ids.len()] as f64;
                for j in 0..d {
                    let phase = (tok * 0.37 + (j as f64) * 0.71 + (h as f64) * 1.13).sin();
                    keys_pre[(h * c_b + t) * d + j] = phase * if t == 2 { 2.2 } else { 0.7 };
                    values[(h * c_b + t) * d + j] = (phase + 0.4).cos() * 0.9;
                }
            }
        }
        let exact_keys_pre: Vec<f64> = (0..h_kv * n_ex * d)
            .map(|i| ((i as f64) * 0.53).sin() * 0.5)
            .collect();
        let exact_values: Vec<f64> = (0..h_kv * n_ex * d)
            .map(|i| ((i as f64) * 0.41).cos() * 0.5)
            .collect();
        let query_pre: Vec<f64> = (0..h_q * d)
            .map(|i| ((i as f64 + tr.surprise_score) * 0.61).sin() * 0.9)
            .collect();
        let block_pos: Vec<u64> = (4..4 + c_b as u64).collect();
        let exact_pos: Vec<u64> = (32..32 + n_ex as u64).collect();

        DistillSample::build_with_exact_teacher(
            adapter,
            base_head,
            keys_pre,
            values,
            &block_pos,
            &exact_keys_pre,
            exact_values,
            &exact_pos,
            &query_pre,
            40,
            None,
        )
    }

    #[test]
    fn sleep_consolidation_forced_rollback_restores_exact_zero_weight_diff() {
        let (mut adapter, base_head, anchor_samples) = build_synthetic_fixture(505, 2);
        let pre_weights = extract_layer_adapter_weights(&adapter);
        let pre_tau_bg = adapter.tau_bg;

        let mut buf = EpisodicReplayBuffer::new(16, 0.5);
        assert!(buf.record_trace("ep_high", (1..=24).collect(), 2.8, 3, "code"));
        assert!(buf.record_trace("ep_mid", (10..=33).collect(), 1.6, 1, "qa"));

        let tmp_save = std::env::temp_dir().join(format!(
            "lux_sleep_forced_rb_{}.luxadp",
            std::process::id()
        ));
        let _ = fs::remove_file(&tmp_save);

        // Negative regression tolerance (-100.0) deterministically forces rollback!
        let mut consolidator = SleepTimeConsolidator::new(-100.0).unwrap();
        let cfg = SleepConsolidationConfig {
            top_k_traces: 2,
            distill: DistillConfig {
                wsd: WsdConfig::new(15, 5e-2, 5e-3, 0.10, 0.15, 0.20).unwrap(),
                ..DistillConfig::default()
            },
            max_anchor_kl_regression: -100.0,
            save_path: Some(tmp_save.clone()),
            ..SleepConsolidationConfig::default()
        };

        let rep = consolidator
            .consolidate_sleep_cycle(
                &mut adapter,
                &base_head,
                &buf,
                &anchor_samples,
                &cfg,
                trace_mapper,
            )
            .unwrap();

        assert_eq!(rep.traces_replayed, 2);
        assert_eq!(rep.anchor_samples_mixed, 2);
        assert_eq!(rep.anchor_repetitions, 4);
        assert!(!rep.guard_report.forgetting_guard_passed);
        assert!(rep.guard_report.rolled_back);
        assert_eq!(rep.guard_report.outcome, SleepGuardOutcome::RolledBack);
        assert!(!rep.guard_report.allow_save);
        assert_eq!(rep.guard_report.post_guard_max_weight_diff, 0.0);
        assert!(rep.saved_adapter_path.is_none());
        assert!(!tmp_save.exists());

        // Verify bit-exact 0.0 weight diff on the live PhotonLayerAdapter
        let post_weights = extract_layer_adapter_weights(&adapter);
        assert_eq!(max_abs_weight_diff(&pre_weights, &post_weights), 0.0);
        assert_eq!(post_weights, pre_weights);
        assert_eq!(adapter.tau_bg, pre_tau_bg);
        assert_eq!(consolidator.rollbacks(), 1);
        assert_eq!(consolidator.commits(), 0);
    }

    #[test]
    fn sleep_consolidation_commits_and_saves_when_forgetting_guard_passes() {
        let (mut adapter, base_head, anchor_samples) = build_synthetic_fixture(606, 2);
        let pre_weights = extract_layer_adapter_weights(&adapter);

        let mut buf = EpisodicReplayBuffer::with_defaults();
        assert!(buf.record_trace("ep_1", (2..=25).collect(), 3.2, 2, "docs"));

        let tmp_save = std::env::temp_dir().join(format!(
            "lux_sleep_commit_{}.luxadp",
            std::process::id()
        ));
        let _ = fs::remove_file(&tmp_save);

        let mut consolidator = SleepTimeConsolidator::with_default_guard();
        let cfg = SleepConsolidationConfig {
            top_k_traces: 4,
            distill: DistillConfig {
                wsd: WsdConfig::new(20, 4e-2, 4e-3, 0.10, 0.15, 0.20).unwrap(),
                ..DistillConfig::default()
            },
            save_path: Some(tmp_save.clone()),
            ..SleepConsolidationConfig::default()
        };

        let rep = consolidator
            .consolidate_sleep_cycle(
                &mut adapter,
                &base_head,
                &buf,
                &anchor_samples,
                &cfg,
                trace_mapper,
            )
            .unwrap();

        assert!(rep.guard_report.forgetting_guard_passed);
        assert!(!rep.guard_report.rolled_back);
        assert_eq!(rep.guard_report.outcome, SleepGuardOutcome::Committed);
        assert!(rep.guard_report.allow_save);
        assert!(rep.guard_report.post_guard_max_weight_diff > 0.0);
        assert_eq!(rep.saved_adapter_path.as_deref(), Some(tmp_save.as_path()));
        assert!(tmp_save.exists());

        // Persisted file reloads cleanly and matches live adapter weights
        let reloaded = PhotonLayerAdapter::from_bytes(&fs::read(&tmp_save).unwrap()).unwrap();
        assert_eq!(
            max_abs_weight_diff(
                &extract_layer_adapter_weights(&reloaded),
                &extract_layer_adapter_weights(&adapter)
            ),
            0.0
        );
        assert!(
            max_abs_weight_diff(&pre_weights, &extract_layer_adapter_weights(&adapter)) > 0.0
        );
        assert_eq!(consolidator.commits(), 1);
        assert_eq!(consolidator.rollbacks(), 0);

        let _ = fs::remove_file(&tmp_save);
    }
}

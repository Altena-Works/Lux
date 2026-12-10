//! Strata KVA: Late-Layer State-Only / MoE-Skip Cold Prefill for Ultra-Giant Models
//! (`src/photon_r/giant/kva_prefill.py`).
//!
//! Architectural invariants:
//! - Early layers `[0 .. split_layer)` always run 100% exact.
//! - Late layers `[split_layer .. total_layers)` skip the MoE/MLP half over prefix positions
//!   `[0 .. prompt_tokens - exact_suffix)` while preserving Attention KV and GDN recurrent states.
//! - The final `exact_suffix` tokens (default `2048`) run 100% exact through every layer.
//! - Safe default 75% split ratio (`max(1, (total_layers * 3) / 4)`):
//!   - DeepSeek-V4.1 (`40L`): `30 / 40`
//!   - Qwen3.8-FN (`48L`): `36 / 48`
//!   - Qwen3.5-4B (`32L`): `24 / 32`
//! - Non-destructive reversible skip-mask tracking guarantees suffix & decode run 100% exact.

use std::ops::Range;

use crate::exstrata_gate::GiantModelProfile;

/// Default exact suffix token count preserved at full precision across all layers.
pub const DEFAULT_KVA_EXACT_SUFFIX: usize = 2048;

/// Default minimum prompt length required before KVA late-layer MoE-skip activates.
pub const DEFAULT_KVA_MIN_PROMPT: usize = 4096;

/// Minimum prefix token margin above `exact_suffix` required before KVA activates.
pub const KVA_MIN_PREFIX_MARGIN: usize = 64;

/// Execution mode for KVA prefill planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvaMode {
    /// Skip late-layer MoE/MLP over the approximated prefix while keeping Attention/GDN exact.
    MoeSkip,
    /// Run all layers 100% exact (no MoE skipping).
    Exact,
}

impl KvaMode {
    /// Canonical lowercase string identifier matching Python `kva_prefill.py`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MoeSkip => "moe-skip",
            Self::Exact => "exact",
        }
    }
}

/// Configuration parameters for [`plan_kva_prefill`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvaPrefillConfig {
    /// True only for cold prompts starting at position 0; warm continuations stay exact.
    pub is_cold_read: bool,
    /// Multimodal image prompts stay exact to preserve vision-token cross-layer mixing.
    pub has_images: bool,
    /// Optional explicit split layer; `None` selects the Strata 75% default `max(1, 3*L/4)`.
    pub split_layer: Option<usize>,
    /// Number of final prompt tokens always executed 100% exact across all layers (default `2048`).
    pub exact_suffix: usize,
    /// Minimum prompt length required to enable KVA (default `4096`).
    pub min_prompt: usize,
    /// Requested KVA mode (default `KvaMode::MoeSkip`).
    pub mode: KvaMode,
}

impl Default for KvaPrefillConfig {
    fn default() -> Self {
        Self {
            is_cold_read: true,
            has_images: false,
            split_layer: None,
            exact_suffix: DEFAULT_KVA_EXACT_SUFFIX,
            min_prompt: DEFAULT_KVA_MIN_PROMPT,
            mode: KvaMode::MoeSkip,
        }
    }
}

/// Explicit execution plan for Strata-style late-layer KVA cold prefill.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvaPrefillPlan {
    pub enabled: bool,
    pub reason: String,
    pub split_layer: usize,
    pub total_layers: usize,
    pub exact_suffix: usize,
    pub approx_prefix_tokens: usize,
    pub prompt_tokens: usize,
    pub mode: KvaMode,
}

impl KvaPrefillPlan {
    /// Fraction of total `(layer, token)` MoE/MLP evaluations skipped by this plan.
    pub fn approximated_fraction(&self) -> f64 {
        if !self.enabled
            || self.mode != KvaMode::MoeSkip
            || self.prompt_tokens == 0
            || self.total_layers == 0
        {
            return 0.0;
        }
        let layer_frac =
            self.total_layers.saturating_sub(self.split_layer) as f64 / self.total_layers as f64;
        let tok_frac = self.approx_prefix_tokens as f64 / self.prompt_tokens as f64;
        layer_frac * tok_frac
    }

    /// Human-readable single-line diagnostic summary matching Python `KVAPrefillPlan.summary_line`.
    pub fn summary_line(&self) -> String {
        if !self.enabled {
            return format!(
                "lux kva: NOT applied ({}; prompt={}, split={}/{}, suffix={})",
                self.reason,
                self.prompt_tokens,
                self.split_layer,
                self.total_layers,
                self.exact_suffix
            );
        }
        format!(
            "lux kva: ON mode={}, split={}/{}, suffix={}, approx_prefix={}/{} ({:.1}% late-layer MoE skipped)",
            self.mode.as_str(),
            self.split_layer,
            self.total_layers,
            self.exact_suffix,
            self.approx_prefix_tokens,
            self.prompt_tokens,
            100.0 * self.approximated_fraction()
        )
    }

    /// Returns a per-layer boolean skip mask of length `total_layers` for the approximated prefix
    /// phase. `mask[lid] == true` iff layer `lid` skips its MoE/MLP during prefix prefill.
    pub fn layer_skip_mask(&self) -> Vec<bool> {
        if !self.enabled || self.mode != KvaMode::MoeSkip {
            return vec![false; self.total_layers];
        }
        (0..self.total_layers)
            .map(|lid| lid >= self.split_layer)
            .collect()
    }

    /// Returns `true` iff `(layer_id, token_pos)` should skip late-layer MoE/MLP computation.
    pub fn should_skip_mlp(&self, layer_id: usize, token_pos: usize) -> bool {
        self.enabled
            && self.mode == KvaMode::MoeSkip
            && layer_id >= self.split_layer
            && layer_id < self.total_layers
            && token_pos < self.approx_prefix_tokens
    }

    /// Returns the per-layer skip mask for a prefill chunk `[chunk_start, chunk_start + chunk_len)`.
    ///
    /// Safety invariant: if the chunk overlaps the exact suffix (or is empty), ALL layers run exact
    /// (`false`) so the final `exact_suffix` tokens are never approximated.
    pub fn chunk_layer_skip_mask(&self, chunk_start: usize, chunk_len: usize) -> Vec<bool> {
        if !self.enabled
            || self.mode != KvaMode::MoeSkip
            || chunk_len == 0
            || chunk_start.saturating_add(chunk_len) > self.approx_prefix_tokens
        {
            return vec![false; self.total_layers];
        }
        self.layer_skip_mask()
    }

    /// Splits `[0 .. prompt_tokens)` into `(approx_prefix_range, exact_suffix_range)`.
    pub fn split_prefill_ranges(&self) -> (Range<usize>, Range<usize>) {
        if !self.enabled || self.mode != KvaMode::MoeSkip {
            return (0..0, 0..self.prompt_tokens);
        }
        (
            0..self.approx_prefix_tokens,
            self.approx_prefix_tokens..self.prompt_tokens,
        )
    }
}

/// Computes Strata's default 75% split layer (`max(1, (total_layers * 3) / 4)`).
#[inline]
pub fn default_kva_split_layer(total_layers: usize) -> usize {
    if total_layers == 0 {
        return 0;
    }
    ((total_layers * 3) / 4).max(1)
}

/// Determine whether KVA late-layer MoE-skip prefill should activate and compute its exact split.
pub fn plan_kva_prefill(
    total_layers: usize,
    prompt_tokens: usize,
    cfg: &KvaPrefillConfig,
) -> KvaPrefillPlan {
    if total_layers == 0 {
        return KvaPrefillPlan {
            enabled: false,
            reason: "total_layers == 0".to_string(),
            split_layer: 0,
            total_layers: 0,
            exact_suffix: cfg.exact_suffix,
            approx_prefix_tokens: 0,
            prompt_tokens,
            mode: KvaMode::Exact,
        };
    }

    let default_split = default_kva_split_layer(total_layers);
    let eff_split = match cfg.split_layer {
        None => default_split,
        Some(s) => s.clamp(1, total_layers),
    };
    let eff_suffix = cfg.exact_suffix;

    let disabled = |reason: String| KvaPrefillPlan {
        enabled: false,
        reason,
        split_layer: eff_split,
        total_layers,
        exact_suffix: eff_suffix,
        approx_prefix_tokens: 0,
        prompt_tokens,
        mode: KvaMode::Exact,
    };

    if !cfg.is_cold_read {
        return disabled("warm continuation (start_pos > 0)".to_string());
    }
    if cfg.has_images {
        return disabled("multimodal image prompt".to_string());
    }
    if eff_split >= total_layers {
        return disabled("split_layer >= num_layers".to_string());
    }
    if prompt_tokens < cfg.min_prompt {
        return disabled(format!("prompt < min_prompt ({})", cfg.min_prompt));
    }
    let min_with_margin = eff_suffix.saturating_add(KVA_MIN_PREFIX_MARGIN);
    if prompt_tokens <= min_with_margin {
        return disabled(format!(
            "prompt <= exact_suffix + {KVA_MIN_PREFIX_MARGIN} ({min_with_margin})"
        ));
    }

    let approx_prefix = prompt_tokens - eff_suffix;
    KvaPrefillPlan {
        enabled: true,
        reason: "ok".to_string(),
        split_layer: eff_split,
        total_layers,
        exact_suffix: eff_suffix,
        approx_prefix_tokens: approx_prefix,
        prompt_tokens,
        mode: cfg.mode,
    }
}

/// Convenience wrapper over [`plan_kva_prefill`] taking a [`GiantModelProfile`].
pub fn plan_kva_prefill_for_profile(
    profile: &GiantModelProfile,
    prompt_tokens: usize,
    cfg: &KvaPrefillConfig,
) -> KvaPrefillPlan {
    plan_kva_prefill(profile.num_hidden_layers, prompt_tokens, cfg)
}

/// Reversible layer skip-mask controller mirroring Python `_ZeroMLPProxy` / `kva_prefill_context`.
///
/// Tracks skipped vs. exact MLP calls per layer during the prefix phase and cleanly restores
/// 100% exact execution via [`Self::restore_exact`] before suffix & decode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvaLayerSkipTracker {
    active_skip: bool,
    layer_skip_mask: Vec<bool>,
    skipped_calls: Vec<u64>,
    exact_calls: Vec<u64>,
}

impl KvaLayerSkipTracker {
    /// Initializes a tracker from a [`KvaPrefillPlan`].
    pub fn new(plan: &KvaPrefillPlan) -> Self {
        let mask = plan.layer_skip_mask();
        let n = mask.len();
        Self {
            active_skip: plan.enabled && plan.mode == KvaMode::MoeSkip,
            layer_skip_mask: mask,
            skipped_calls: vec![0; n],
            exact_calls: vec![0; n],
        }
    }

    /// Returns whether layer `layer_id` currently skips its MoE/MLP module.
    pub fn should_skip_layer(&self, layer_id: usize) -> bool {
        self.active_skip && self.layer_skip_mask.get(layer_id).copied().unwrap_or(false)
    }

    /// Records one forward pass through `layer_id` and returns `true` if its MLP was skipped.
    pub fn record_layer_call(&mut self, layer_id: usize) -> bool {
        if layer_id >= self.layer_skip_mask.len() {
            return false;
        }
        if self.should_skip_layer(layer_id) {
            self.skipped_calls[layer_id] += 1;
            true
        } else {
            self.exact_calls[layer_id] += 1;
            false
        }
    }

    /// Permanently disables skipping for the suffix and decode phases (100% reversible).
    pub fn restore_exact(&mut self) {
        self.active_skip = false;
    }

    /// Whether late-layer skipping is currently active.
    pub fn is_skip_active(&self) -> bool {
        self.active_skip
    }

    /// Per-layer count of skipped MLP calls.
    pub fn skipped_calls(&self) -> &[u64] {
        &self.skipped_calls
    }

    /// Per-layer count of exact MLP calls.
    pub fn exact_calls(&self) -> &[u64] {
        &self.exact_calls
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kva_75_percent_split_ratios_for_target_models() {
        let cfg = KvaPrefillConfig::default();

        // DeepSeek-V4.1: 30 / 40 (75% exact, 25% late-layer MoE skipped)
        let ds = plan_kva_prefill_for_profile(&GiantModelProfile::deepseek_v41(), 32_768, &cfg);
        assert!(ds.enabled);
        assert_eq!(ds.split_layer, 30);
        assert_eq!(ds.total_layers, 40);
        assert_eq!(ds.exact_suffix, 2048);
        assert_eq!(ds.approx_prefix_tokens, 32_768 - 2048);
        assert_eq!(ds.mode, KvaMode::MoeSkip);
        assert!(ds.summary_line().contains("ON mode=moe-skip, split=30/40"));

        // Qwen3.8-FN: 36 / 48 (Strata verified split)
        let q38 = plan_kva_prefill_for_profile(&GiantModelProfile::qwen38_fn(), 32_768, &cfg);
        assert!(q38.enabled);
        assert_eq!(q38.split_layer, 36);
        assert_eq!(q38.total_layers, 48);
        assert_eq!(q38.exact_suffix, 2048);
        assert!(q38.summary_line().contains("ON mode=moe-skip, split=36/48"));

        // Qwen3.5-4B: 24 / 32
        let q35 = plan_kva_prefill_for_profile(&GiantModelProfile::qwen35_4b(), 32_768, &cfg);
        assert!(q35.enabled);
        assert_eq!(q35.split_layer, 24);
        assert_eq!(q35.total_layers, 32);
        assert_eq!(q35.exact_suffix, 2048);

        // Exact approximated fraction: 0.25 * (30720 / 32768) = 0.234375
        let expected_frac = 0.25 * (30_720.0 / 32_768.0);
        assert!((ds.approximated_fraction() - expected_frac).abs() < 1e-12);
        assert!((q38.approximated_fraction() - expected_frac).abs() < 1e-12);
        assert!((q35.approximated_fraction() - expected_frac).abs() < 1e-12);
    }

    #[test]
    fn kva_safety_turn_aways() {
        let base = KvaPrefillConfig::default();

        // Warm continuation (start_pos > 0)
        let warm = plan_kva_prefill(
            48,
            32_768,
            &KvaPrefillConfig {
                is_cold_read: false,
                ..base.clone()
            },
        );
        assert!(!warm.enabled);
        assert_eq!(warm.mode, KvaMode::Exact);
        assert_eq!(warm.approximated_fraction(), 0.0);
        assert!(warm.summary_line().contains("NOT applied"));

        // Multimodal image prompt
        let img = plan_kva_prefill(
            48,
            32_768,
            &KvaPrefillConfig {
                has_images: true,
                ..base.clone()
            },
        );
        assert!(!img.enabled);

        // Short prompt (< min_prompt)
        let short = plan_kva_prefill(48, 2_048, &base);
        assert!(!short.enabled);

        // Prompt <= exact_suffix + 64 even if min_prompt is lowered
        let tiny_prefix = plan_kva_prefill(
            48,
            2_112,
            &KvaPrefillConfig {
                min_prompt: 1024,
                ..base.clone()
            },
        );
        assert!(!tiny_prefix.enabled);

        // split_layer >= total_layers
        let full_split = plan_kva_prefill(
            48,
            32_768,
            &KvaPrefillConfig {
                split_layer: Some(48),
                ..base.clone()
            },
        );
        assert!(!full_split.enabled);

        // Zero layers edge case
        let zero_l = plan_kva_prefill(0, 32_768, &base);
        assert!(!zero_l.enabled);
        assert!(zero_l.layer_skip_mask().is_empty());
    }

    #[test]
    fn kva_layer_skip_mask_chunks_and_reversible_tracker() {
        let cfg = KvaPrefillConfig {
            split_layer: Some(6),
            exact_suffix: 32,
            min_prompt: 64,
            ..KvaPrefillConfig::default()
        };
        let plan = plan_kva_prefill(8, 160, &cfg);
        assert!(plan.enabled);
        assert_eq!(plan.approx_prefix_tokens, 128);
        assert_eq!(plan.split_prefill_ranges(), (0..128, 128..160));

        // Layers 0..6 exact, layers 6..8 skipped
        let mask = plan.layer_skip_mask();
        assert_eq!(
            mask,
            vec![false, false, false, false, false, false, true, true]
        );

        // Token-level check at exact boundary
        assert!(plan.should_skip_mlp(6, 127));
        assert!(!plan.should_skip_mlp(6, 128)); // First exact suffix token!
        assert!(!plan.should_skip_mlp(5, 127)); // Early layer stays exact!

        // Chunk mask: fully inside prefix -> skip late layers; straddling or suffix -> all exact!
        assert_eq!(plan.chunk_layer_skip_mask(0, 128), mask);
        assert_eq!(plan.chunk_layer_skip_mask(64, 64), mask);
        assert_eq!(plan.chunk_layer_skip_mask(100, 40), vec![false; 8]);
        assert_eq!(plan.chunk_layer_skip_mask(128, 32), vec![false; 8]);

        // Reversible tracker mirrors Python kva_prefill_context exit
        let mut tracker = KvaLayerSkipTracker::new(&plan);
        assert!(tracker.is_skip_active());
        for lid in 0..8 {
            let skipped = tracker.record_layer_call(lid);
            assert_eq!(skipped, lid >= 6);
        }
        assert_eq!(tracker.skipped_calls(), &[0, 0, 0, 0, 0, 0, 1, 1]);
        assert_eq!(tracker.exact_calls(), &[1, 1, 1, 1, 1, 1, 0, 0]);

        tracker.restore_exact();
        assert!(!tracker.is_skip_active());
        for lid in 0..8 {
            assert!(!tracker.record_layer_call(lid));
        }
        assert_eq!(tracker.skipped_calls(), &[0, 0, 0, 0, 0, 0, 1, 1]);
        assert_eq!(tracker.exact_calls(), &[2, 2, 2, 2, 2, 2, 1, 1]);
    }
}

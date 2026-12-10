//! Warmup-Stable-Decay (WSD) Learning-Rate Schedule, Plateau Early-Cooldown Detection,
//! and Exponential Moving Average (EMA) Adapter Weight Tracking
//! (`src/photon_r/retrofit/calibration.py` & `trainer.py`).

use lux_giant::sleep_guard::AdapterWeights;

use crate::CalibrateError;

/// Warmup-Stable-Decay (WSD) schedule configuration with 10% cooldown and 0.2x output-head LR scaling.
#[derive(Clone, Debug, PartialEq)]
pub struct WsdConfig {
    /// Total optimization steps (`>= 10`).
    pub total_steps: usize,
    /// Peak learning rate during the stable phase (`default = 2e-4`).
    pub peak_lr: f64,
    /// Terminal learning rate at the end of linear cooldown (`default = 1e-5`).
    pub min_lr: f64,
    /// Fraction of `total_steps` spent in linear warmup (`default = 0.05`).
    pub warmup_fraction: f64,
    /// Fraction of `total_steps` spent in linear cooldown (`default = 0.10`).
    pub cooldown_fraction: f64,
    /// Separate multiplier applied to output-head parameter groups (`default = 0.20`).
    pub output_head_lr_scale: f64,
}

impl Default for WsdConfig {
    fn default() -> Self {
        Self {
            total_steps: 20,
            peak_lr: 2e-4,
            min_lr: 1e-5,
            warmup_fraction: 0.05,
            cooldown_fraction: 0.10,
            output_head_lr_scale: 0.20,
        }
    }
}

impl WsdConfig {
    /// Creates and validates a WSD configuration.
    pub fn new(
        total_steps: usize,
        peak_lr: f64,
        min_lr: f64,
        warmup_fraction: f64,
        cooldown_fraction: f64,
        output_head_lr_scale: f64,
    ) -> Result<Self, CalibrateError> {
        let cfg = Self {
            total_steps,
            peak_lr,
            min_lr,
            warmup_fraction,
            cooldown_fraction,
            output_head_lr_scale,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates all WSD hyperparameters against `calibration.py:32-36` invariants.
    pub fn validate(&self) -> Result<(), CalibrateError> {
        if self.total_steps < 10 {
            return Err(CalibrateError::InvalidParameter("total_steps must be >= 10"));
        }
        if !self.peak_lr.is_finite() || self.peak_lr <= 0.0 {
            return Err(CalibrateError::InvalidParameter(
                "peak_lr must be finite and > 0.0",
            ));
        }
        if !self.min_lr.is_finite() || self.min_lr < 0.0 || self.min_lr > self.peak_lr {
            return Err(CalibrateError::InvalidParameter(
                "min_lr must be finite and in [0.0, peak_lr]",
            ));
        }
        if !self.warmup_fraction.is_finite()
            || !self.cooldown_fraction.is_finite()
            || self.warmup_fraction < 0.0
            || self.cooldown_fraction < 0.0
            || self.warmup_fraction + self.cooldown_fraction >= 1.0
        {
            return Err(CalibrateError::InvalidParameter(
                "warmup_fraction and cooldown_fraction must be >= 0 with sum < 1.0",
            ));
        }
        if !self.output_head_lr_scale.is_finite() || self.output_head_lr_scale <= 0.0 {
            return Err(CalibrateError::InvalidParameter(
                "output_head_lr_scale must be finite and > 0.0",
            ));
        }
        Ok(())
    }

    /// Number of warmup steps (`max(1, round(total_steps * warmup_fraction))`).
    pub fn warmup_steps(&self) -> usize {
        ((self.total_steps as f64) * self.warmup_fraction)
            .round()
            .max(1.0) as usize
    }

    /// Number of cooldown steps (`max(1, round(total_steps * cooldown_fraction))`).
    pub fn cooldown_steps(&self) -> usize {
        ((self.total_steps as f64) * self.cooldown_fraction)
            .round()
            .max(1.0) as usize
    }

    /// Step index at which the linear decay phase starts (`total_steps - cooldown_steps`).
    pub fn decay_start(&self) -> usize {
        self.total_steps.saturating_sub(self.cooldown_steps())
    }
}

/// Computes the Warmup-Stable-Decay learning rate at `step` in `[0, cfg.total_steps]`
/// (`calibration.py:39-59`).
pub fn wsd_learning_rate(step: usize, cfg: &WsdConfig, is_output_head: bool) -> f64 {
    let s = step.min(cfg.total_steps);
    let warmup_steps = cfg.warmup_steps();
    let cooldown_steps = cfg.cooldown_steps();
    let decay_start = cfg.decay_start();

    let base = if s < warmup_steps {
        cfg.peak_lr * ((s + 1) as f64 / warmup_steps as f64)
    } else if s <= decay_start {
        cfg.peak_lr
    } else {
        let progress = (s - decay_start) as f64 / (cooldown_steps.max(1) as f64);
        cfg.peak_lr + (cfg.min_lr - cfg.peak_lr) * progress
    };

    if is_output_head {
        base * cfg.output_head_lr_scale
    } else {
        base
    }
}

/// Rolling-metric plateau detector that triggers early WSD cooldown (`trainer.py:886-908`).
#[derive(Clone, Debug)]
pub struct PlateauDetector {
    patience: usize,
    min_delta: f64,
    smoothing_alpha: f64,
    rolling_metric: Option<f64>,
    best_rolling: f64,
    stall_steps: usize,
    early_cooldown_step: Option<usize>,
}

impl PlateauDetector {
    /// Creates a plateau detector with default smoothing factor `0.15` (`0.85 * old + 0.15 * new`).
    /// Setting `patience == 0` disables early cooldown triggering.
    pub fn new(patience: usize, min_delta: f64) -> Result<Self, CalibrateError> {
        Self::with_smoothing(patience, min_delta, 0.15)
    }

    /// Creates a plateau detector with explicit exponential smoothing `smoothing_alpha in (0, 1]`.
    pub fn with_smoothing(
        patience: usize,
        min_delta: f64,
        smoothing_alpha: f64,
    ) -> Result<Self, CalibrateError> {
        if !min_delta.is_finite() || min_delta < 0.0 {
            return Err(CalibrateError::InvalidParameter(
                "plateau min_delta must be finite and >= 0.0",
            ));
        }
        if !smoothing_alpha.is_finite() || smoothing_alpha <= 0.0 || smoothing_alpha > 1.0 {
            return Err(CalibrateError::InvalidParameter(
                "smoothing_alpha must be finite and in (0.0, 1.0]",
            ));
        }
        Ok(Self {
            patience,
            min_delta,
            smoothing_alpha,
            rolling_metric: None,
            best_rolling: f64::INFINITY,
            stall_steps: 0,
            early_cooldown_step: None,
        })
    }

    /// Records the scalar objective `metric` (lower is better) observed at `step`.
    ///
    /// If rolling improvement stalls for `patience` consecutive steps during the stable phase and
    /// early cooldown would end before `*eff_total_steps`, triggers early cooldown at `step + 1`,
    /// updates `*eff_total_steps = (step + 1) + cfg.cooldown_steps()`, and returns `true`.
    pub fn observe(
        &mut self,
        step: usize,
        metric: f64,
        cfg: &WsdConfig,
        eff_total_steps: &mut usize,
    ) -> Result<bool, CalibrateError> {
        if !metric.is_finite() {
            return Err(CalibrateError::NonFinite(
                "plateau detector observed non-finite metric",
            ));
        }
        let next_rolling = match self.rolling_metric {
            None => metric,
            Some(prev) => (1.0 - self.smoothing_alpha) * prev + self.smoothing_alpha * metric,
        };
        self.rolling_metric = Some(next_rolling);

        if next_rolling < self.best_rolling - self.min_delta {
            self.best_rolling = next_rolling;
            self.stall_steps = 0;
        } else {
            self.stall_steps += 1;
        }

        let warmup_end = cfg.warmup_steps();
        let cooldown_steps = cfg.cooldown_steps();
        if self.patience > 0
            && self.early_cooldown_step.is_none()
            && step >= warmup_end
            && self.stall_steps >= self.patience
            && (step + cooldown_steps) < *eff_total_steps
        {
            let trigger = step + 1;
            self.early_cooldown_step = Some(trigger);
            *eff_total_steps = trigger + cooldown_steps;
            return Ok(true);
        }
        Ok(false)
    }

    /// Computes the effective WSD learning rate at `step`, honoring early cooldown if triggered.
    pub fn effective_lr(&self, step: usize, cfg: &WsdConfig, is_output_head: bool) -> f64 {
        if let Some(cooldown_start) = self.early_cooldown_step {
            let cooldown_steps = cfg.cooldown_steps().max(1);
            let prog = if step <= cooldown_start {
                0.0
            } else {
                ((step - cooldown_start) as f64 / cooldown_steps as f64).clamp(0.0, 1.0)
            };
            let base = cfg.peak_lr + (cfg.min_lr - cfg.peak_lr) * prog;
            if is_output_head {
                base * cfg.output_head_lr_scale
            } else {
                base
            }
        } else {
            wsd_learning_rate(step, cfg, is_output_head)
        }
    }

    pub fn rolling_metric(&self) -> Option<f64> {
        self.rolling_metric
    }

    pub fn best_rolling(&self) -> f64 {
        self.best_rolling
    }

    pub fn stall_steps(&self) -> usize {
        self.stall_steps
    }

    pub fn early_cooldown_step(&self) -> Option<usize> {
        self.early_cooldown_step
    }
}

/// Exponential Moving Average (EMA) accumulator over named [`AdapterWeights`] tensors
/// (`trainer.py:692-694, 879-885`).
#[derive(Clone, Debug)]
pub struct EmaWeights {
    decay: f64,
    weights: AdapterWeights,
    updates: usize,
}

impl EmaWeights {
    /// Initializes EMA weights from an exact snapshot of starting adapter weights.
    pub fn new(initial: AdapterWeights, decay: f64) -> Result<Self, CalibrateError> {
        if !decay.is_finite() || !(0.0..1.0).contains(&decay) {
            return Err(CalibrateError::InvalidParameter(
                "ema_decay must be finite and in [0.0, 1.0)",
            ));
        }
        for vals in initial.values() {
            if vals.iter().any(|x| !x.is_finite()) {
                return Err(CalibrateError::NonFinite(
                    "initial EMA weights must be finite",
                ));
            }
        }
        Ok(Self {
            decay,
            weights: initial,
            updates: 0,
        })
    }

    /// Updates EMA shadow weights in FP64: `ema = decay * ema + (1 - decay) * current`.
    pub fn update(&mut self, current: &AdapterWeights) -> Result<(), CalibrateError> {
        if current.len() != self.weights.len() {
            return Err(CalibrateError::ShapeMismatch(
                "EMA update tensor count mismatch",
            ));
        }
        let one_minus = 1.0 - self.decay;
        for (name, dst) in &mut self.weights {
            let Some(src) = current.get(name) else {
                return Err(CalibrateError::ShapeMismatch(
                    "EMA update missing expected tensor key",
                ));
            };
            if dst.len() != src.len() {
                return Err(CalibrateError::ShapeMismatch(
                    "EMA update tensor length mismatch",
                ));
            }
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                if !s.is_finite() {
                    return Err(CalibrateError::NonFinite(
                        "EMA update received non-finite weight",
                    ));
                }
                let blended = self.decay * f64::from(*d) + one_minus * f64::from(s);
                *d = blended as f32;
            }
        }
        self.updates += 1;
        Ok(())
    }

    pub fn decay(&self) -> f64 {
        self.decay
    }

    pub fn updates(&self) -> usize {
        self.updates
    }

    pub fn weights(&self) -> &AdapterWeights {
        &self.weights
    }

    pub fn into_weights(self) -> AdapterWeights {
        self.weights
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wsd_schedule_warmup_stable_decay_and_output_head_factor() {
        let cfg = WsdConfig::new(100, 1e-3, 1e-4, 0.10, 0.20, 0.20).unwrap();
        assert_eq!(cfg.warmup_steps(), 10);
        assert_eq!(cfg.cooldown_steps(), 20);
        assert_eq!(cfg.decay_start(), 80);

        // Warmup ramps linearly from peak_lr / warmup_steps -> peak_lr
        let lr0 = wsd_learning_rate(0, &cfg, false);
        assert!((lr0 - 1e-4).abs() < 1e-12);
        let lr4 = wsd_learning_rate(4, &cfg, false);
        assert!((lr4 - 5e-4).abs() < 1e-12);
        let lr9 = wsd_learning_rate(9, &cfg, false);
        assert!((lr9 - 1e-3).abs() < 1e-12);

        // Stable plateau
        for s in 10..=80 {
            let lr = wsd_learning_rate(s, &cfg, false);
            assert!((lr - 1e-3).abs() < 1e-12, "step {s}: {lr}");
        }

        // Linear cooldown to min_lr
        let lr90 = wsd_learning_rate(90, &cfg, false);
        assert!((lr90 - 5.5e-4).abs() < 1e-12);
        let lr100 = wsd_learning_rate(100, &cfg, false);
        assert!((lr100 - 1e-4).abs() < 1e-12);

        // Separate 0.2x output-head LR multiplier across every phase
        for s in [0usize, 5, 40, 90, 100] {
            let body = wsd_learning_rate(s, &cfg, false);
            let head = wsd_learning_rate(s, &cfg, true);
            assert!((head - 0.20 * body).abs() < 1e-12);
        }

        // Validation rejects invalid configurations
        assert!(WsdConfig::new(5, 1e-3, 1e-4, 0.1, 0.1, 0.2).is_err());
        assert!(WsdConfig::new(20, 1e-3, 1e-4, 0.6, 0.5, 0.2).is_err());
        assert!(WsdConfig::new(20, 1e-3, 2e-3, 0.1, 0.1, 0.2).is_err());
    }

    #[test]
    fn plateau_detector_triggers_early_cooldown_and_smooth_lr_decay() {
        let cfg = WsdConfig::new(40, 2e-3, 2e-4, 0.05, 0.10, 0.20).unwrap();
        assert_eq!(cfg.warmup_steps(), 2);
        assert_eq!(cfg.cooldown_steps(), 4);

        let mut det = PlateauDetector::new(3, 1e-3).unwrap();
        let mut eff_total = cfg.total_steps;

        // Step 0, 1: initial drop during warmup
        assert!(!det.observe(0, 1.0, &cfg, &mut eff_total).unwrap());
        assert!(!det.observe(1, 0.8, &cfg, &mut eff_total).unwrap());
        // Step 2: improves
        assert!(!det.observe(2, 0.5, &cfg, &mut eff_total).unwrap());
        assert_eq!(det.stall_steps(), 0);
        // Steps 3, 4, 5: flat / regressed -> 3 consecutive stalls -> triggers early cooldown at step 6!
        assert!(!det.observe(3, 0.9, &cfg, &mut eff_total).unwrap());
        assert!(!det.observe(4, 0.9, &cfg, &mut eff_total).unwrap());
        assert!(det.observe(5, 0.9, &cfg, &mut eff_total).unwrap());

        assert_eq!(det.early_cooldown_step(), Some(6));
        assert_eq!(eff_total, 10); // 6 + 4 cooldown steps

        // Verify smooth early cooldown LR curve from peak_lr to min_lr
        assert!((det.effective_lr(6, &cfg, false) - 2e-3).abs() < 1e-12);
        assert!((det.effective_lr(8, &cfg, false) - 1.1e-3).abs() < 1e-12);
        assert!((det.effective_lr(10, &cfg, false) - 2e-4).abs() < 1e-12);
        assert!((det.effective_lr(10, &cfg, true) - 0.20 * 2e-4).abs() < 1e-12);
    }

    #[test]
    fn ema_weights_tracks_exponential_moving_average_accurately() {
        let mut init = AdapterWeights::new();
        init.insert("layer_0.log_tau".to_string(), vec![0.0f32, 1.0f32]);

        let mut ema = EmaWeights::new(init, 0.9).unwrap();
        let mut step1 = AdapterWeights::new();
        step1.insert("layer_0.log_tau".to_string(), vec![1.0f32, 3.0f32]);

        ema.update(&step1).unwrap();
        assert_eq!(ema.updates(), 1);
        let w = &ema.weights()["layer_0.log_tau"];
        assert!((w[0] - 0.1).abs() < 1e-6);
        assert!((w[1] - 1.2).abs() < 1e-6);

        // Second update with same target approaches target monotonically
        ema.update(&step1).unwrap();
        let w2 = &ema.weights()["layer_0.log_tau"];
        assert!((w2[0] - 0.19).abs() < 1e-6);
        assert!((w2[1] - 1.38).abs() < 1e-6);

        // Reject mismatched keys or non-finite values
        let mut bad = AdapterWeights::new();
        bad.insert("layer_0.log_tau".to_string(), vec![f32::NAN, 1.0]);
        assert!(ema.update(&bad).is_err());
    }
}

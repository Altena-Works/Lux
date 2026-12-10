//! Lux v1.0 Adapter Calibration, Distillation, and Offline Sleep-Time Consolidation (`lux-calibrate`).
//!
//! Pure deterministic Rust (`#![forbid(unsafe_code)]`, ZERO external crates beyond stdlib and the
//! local `lux-verified-core`, `lux-math`, `lux-kv`, `lux-giant`, and `lux-model` crates):
//! - [`wsd`]: Warmup-Stable-Decay (WSD) learning-rate schedule with separate `0.2x` output-head LR
//!   scaling, rolling-metric plateau detection triggering early cooldown, and EMA weight averaging.
//! - [`distill`]: Pure-Rust analytical reverse-mode backward pass for [`lux_kv::adapter::PhotonLayerAdapter`]
//!   with 100% frozen base weights, Top-K normalized Logit-KL + Cross-Entropy loss, `0.2x` output-head
//!   LR multiplier, strict `tau <= 0` Zero-Breaker projection, explicit resumable checkpoint save/load,
//!   and live ExStrata `epsilon_A` parity gate evaluation.
//! - [`sleep`]: [`sleep::SleepTimeConsolidator`] orchestrating [`lux_giant::sleep_guard::EpisodicReplayBuffer`],
//!   anchor-mixed distillation, and [`lux_giant::sleep_guard::SleepForgettingGuard`] with exact `0.0`
//!   weight-diff automatic pre-sleep rollback on anchor KL regression.
#![forbid(unsafe_code)]

use std::fmt;

use lux_giant::GiantError;
use lux_kv::KvError;
use lux_math::MathError;
use lux_model::ModelError;

pub mod distill;
pub mod sleep;
pub mod wsd;

/// Structured error type for `lux-calibrate` operations.
#[derive(Debug)]
pub enum CalibrateError {
    Io(std::io::Error),
    Math(MathError),
    Kv(KvError),
    Giant(GiantError),
    Model(ModelError),
    InvalidParameter(&'static str),
    ShapeMismatch(&'static str),
    EmptyInput(&'static str),
    NonFinite(&'static str),
    CheckpointFormat(String),
}

impl From<std::io::Error> for CalibrateError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<MathError> for CalibrateError {
    fn from(err: MathError) -> Self {
        Self::Math(err)
    }
}

impl From<KvError> for CalibrateError {
    fn from(err: KvError) -> Self {
        Self::Kv(err)
    }
}

impl From<GiantError> for CalibrateError {
    fn from(err: GiantError) -> Self {
        Self::Giant(err)
    }
}

impl From<ModelError> for CalibrateError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

impl fmt::Display for CalibrateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Math(e) => write!(f, "math error: {e}"),
            Self::Kv(e) => write!(f, "KV error: {e}"),
            Self::Giant(e) => write!(f, "giant guard error: {e}"),
            Self::Model(e) => write!(f, "model error: {e}"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::ShapeMismatch(msg) => write!(f, "shape mismatch: {msg}"),
            Self::EmptyInput(msg) => write!(f, "empty input: {msg}"),
            Self::NonFinite(msg) => write!(f, "non-finite value: {msg}"),
            Self::CheckpointFormat(msg) => write!(f, "checkpoint format error: {msg}"),
        }
    }
}

impl std::error::Error for CalibrateError {}

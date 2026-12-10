//! Lux v1.0 Ultra-Giant Model & Continual Consolidation Suite (`lux-giant`, Milestone R6-B).
//!
//! Pure deterministic Rust (`#![forbid(unsafe_code)]`, zero external crates beyond stdlib and the
//! local `lux-verified-core`, `lux-math`, and `lux-kv` crates) implementing the five Strata /
//! Sync-Strata / ExStrata / Carbon v0.9.0 runtime primitives:
//! - [`kva_prefill`]: Strata 75%-split late-layer MoE-skip cold prefill planner and layer skip-mask tracker.
//! - [`expert_cache`]: Adaptive EMA hot-expert VRAM cache, disjoint multi-GPU ownership guard, and
//!   Sync-Strata `R4 / R7 / R10` + cumulative-mass MoE tail-skip with exact weight renormalization.
//! - [`kv_stream`]: Deterministic 128-bit BLAKE2b turn-boundary LRU checkpoint cache
//!   ([`kv_stream::MessageBoundaryCache`]), double-buffered CPU prefetch simulator
//!   ([`kv_stream::DoubleBufferedKvPrefetcher`]), and `k8v4` chunk stream wrapper over `lux_math::k8v4`.
//! - [`exstrata_gate`]: ExStrata `epsilon_A` distributional parity gate (Top-K/full KL in nats,
//!   Top-1, Confident Top-1, 4-gram repetition rate) and auto VRAM/RAM/NVMe hardware budget planner.
//! - [`sleep_guard`]: Daytime stateless [`sleep_guard::EpisodicReplayBuffer`], far-mass gated
//!   Co-Refresh attention-shift surprise, and [`sleep_guard::SleepForgettingGuard`] with exact
//!   pre-sleep snapshot and automatic zero-diff rollback on anchor KL regression.
#![forbid(unsafe_code)]

use std::fmt;

use lux_kv::KvError;
use lux_math::MathError;

pub mod expert_cache;
pub mod exstrata_gate;
pub mod kv_stream;
pub mod kva_prefill;
pub mod sleep_guard;

/// Structured error type for `lux-giant` operations.
#[derive(Clone, Debug, PartialEq)]
pub enum GiantError {
    /// Underlying math or quantization error from `lux-math`.
    Math(MathError),
    /// Underlying KV engine or adapter error from `lux-kv`.
    Kv(KvError),
    /// Dimension or slice length mismatch.
    ShapeMismatch(&'static str),
    /// Parameter outside its valid domain.
    InvalidParameter(&'static str),
    /// Empty input where at least one element is required.
    EmptyInput(&'static str),
    /// Non-finite (`NaN` or `Inf`) floating-point input encountered.
    NonFiniteInput(&'static str),
    /// Attempted to finalize a sleep cycle without an active pre-sleep weight snapshot.
    SnapshotMissing,
    /// Double-buffered prefetch staging slots are saturated (consumer must release a slot first).
    PrefetchSlotsFull,
}

impl From<MathError> for GiantError {
    fn from(err: MathError) -> Self {
        Self::Math(err)
    }
}

impl From<KvError> for GiantError {
    fn from(err: KvError) -> Self {
        Self::Kv(err)
    }
}

impl fmt::Display for GiantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Math(e) => write!(f, "math error: {e}"),
            Self::Kv(e) => write!(f, "kv error: {e}"),
            Self::ShapeMismatch(msg) => write!(f, "shape mismatch: {msg}"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::EmptyInput(msg) => write!(f, "empty input: {msg}"),
            Self::NonFiniteInput(msg) => write!(f, "non-finite input: {msg}"),
            Self::SnapshotMissing => {
                write!(f, "no active pre-sleep weight snapshot in SleepForgettingGuard")
            }
            Self::PrefetchSlotsFull => {
                write!(f, "double-buffered prefetch staging slots are all in flight")
            }
        }
    }
}

impl std::error::Error for GiantError {}

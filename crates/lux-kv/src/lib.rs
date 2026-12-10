//! Lux v1.0 deterministic KV-cache engines, adapters, page table, and reference attention (`lux-kv`).
//!
//! Design invariants:
//! - Pure Rust, `#![forbid(unsafe_code)]`, ZERO external crates beyond `lux-verified-core` and `lux-math`.
//! - v0.9 primary engines:
//!   - [`photon_semigroup::PhotonSemigroupPagedKVCache`] (associative Chan variance semigroup + 2-stage
//!     hierarchical AABB routing + zero-double-counting local expansion + 2nd-order cumulant background)
//!   - [`upper_bound::UpperBoundPagedKVCache`] (Quest AABB + ArkVale Ball + 2-stage parent routing)
//!   - [`turboquant_cache::TurboQuantLayerCache`] (tile flush state machine + rotated quantized cold storage)
//! - v0.8 compatibility & support modules:
//!   - [`ragged::RaggedKVCache`] (D7 direct `E` additive monoid, D8 explicit decode clock, D9 separated gate,
//!     D13 `B=1`, selective `k8v4` CPU backing, rollback, promote-to-raw)
//!   - [`semigroup_v08::SemigroupCompactor`] (`Sched A/B/C3`, residual parent recomposition)
//!   - [`evidence_refresh`] (elastic refresh budget, multilayer score fusion, length-scaled gate, boundary-snapped spans)
//!   - [`adapter::PhotonLayerAdapter`] (salience gates, strict `tau > 0` / non-positive gate checks)
//!   - [`page_table::PageTable`] (backed by `lux_verified_core::descriptor::PageDesc`)
//!   - [`attention_ref`] (exact FP64 masked causal SDPA reference oracle)
#![forbid(unsafe_code)]

use std::fmt;

use lux_math::MathError;

pub mod adapter;
pub mod attention_ref;
pub mod evidence_refresh;
pub mod page_table;
pub mod photon_semigroup;
pub mod ragged;
pub mod semigroup_v08;
pub mod turboquant_cache;
pub mod upper_bound;

/// Structured error type for `lux-kv` cache engines and routing operations.
#[derive(Clone, Debug, PartialEq)]
pub enum KvError {
    /// Underlying math or quantization error from `lux-math`.
    Math(MathError),
    /// Dimension or slice length mismatch.
    ShapeMismatch(&'static str),
    /// Invalid configuration or runtime argument.
    InvalidParameter(&'static str),
    /// Non-monotonic token positions supplied where causal ordering is required (`v09NonMonotonicPos`).
    NonMonotonicPositions,
    /// Invalid `top_k` selection parameter (`v09TopKInvalid`).
    TopKInvalid,
    /// Invalid temperature `tau` (must be finite and strictly positive, or non-positive gate violated).
    InvalidTau(&'static str),
    /// Block or page ID out of bounds.
    OutOfRange(&'static str),
    /// Internal integer overflow detected via verified checked arithmetic.
    Overflow,
    /// Incompatible serialized adapter binary/safetensors payload.
    InvalidAdapter(&'static str),
}

impl From<MathError> for KvError {
    fn from(err: MathError) -> Self {
        Self::Math(err)
    }
}

impl fmt::Display for KvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Math(e) => write!(f, "math error: {e}"),
            Self::ShapeMismatch(msg) => write!(f, "shape mismatch: {msg}"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::NonMonotonicPositions => write!(f, "non-monotonic token positions in causal path"),
            Self::TopKInvalid => write!(f, "invalid top_k routing parameter"),
            Self::InvalidTau(msg) => write!(f, "invalid tau/gate parameter: {msg}"),
            Self::OutOfRange(msg) => write!(f, "index out of range: {msg}"),
            Self::Overflow => write!(f, "integer overflow"),
            Self::InvalidAdapter(msg) => write!(f, "invalid adapter payload: {msg}"),
        }
    }
}

impl std::error::Error for KvError {}

/// Relative position bias callback `(q_head_idx, q_pos, k_pos) -> additive_bias`.
pub type RelBiasFn<'a> = &'a dyn Fn(usize, u64, u64) -> f32;

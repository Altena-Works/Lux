//! Lux v1.0 deterministic floating-point, quantization, and reference attention kernels (`lux-math`).
//!
//! Design invariants (spec `2026-12-08-lux-v10-rust-and-lean-verification.md` §2.1, §4 R4, C6, D20):
//! - Pure deterministic Rust: NO `unsafe`, NO SIMD reordering, NO `rayon` parallel non-determinism.
//! - Zero external runtime dependencies beyond stdlib and `lux-verified-core`.
//! - Bit-exact IEEE-754 RNE `f16`/`bf16` conversions (`V-F16`) and `k8v4` quantization (`V-K8V4`).
//! - `f64` RoPE/YaRN angle math (D6) with RD-DIR-1 Dirichlet sign fix.
//! - Canonical fp40-ascending Byte-Engram scoring (D4) and first-argmax / RNE tie rules (D12).
#![forbid(unsafe_code)]

use std::fmt;

pub mod convex_guard;
pub mod dual_slot;
pub mod engram_score;
pub mod float_bits;
pub mod gqa_folded;
pub mod k8v4;
pub mod rope;
pub mod semigroup_v09;
pub mod turboquant;
pub mod upper_bound;
pub mod water_filling;

/// Structured error type for `lux-math` operations.
#[derive(Clone, Debug, PartialEq)]
pub enum MathError {
    /// Dimension or slice length mismatch.
    ShapeMismatch(&'static str),
    /// Parameter out of valid domain (e.g. non-positive `tau`, invalid group size, odd `rotary_dim`).
    InvalidParameter(&'static str),
    /// Non-finite (`NaN`/`Inf`) input or scale overflow (e.g. `k8v4` D11 `InvalidOrInfScale`).
    InvalidOrInfScale,
    /// Simplex / convex-hull guard violation.
    ConvexGuardViolation(&'static str),
    /// Greedy water-filling marginal cost monotonicity violated (`Δc_32 <= Δc_21 <= Δc_10`, D10).
    NonMonotoneDeltaCost,
    /// Continuous water-filling (`eps > 0`) could not meet `budget_vram` within bracket `lam_max` (D10).
    InfeasibleBudget { total_cost: f64, budget: f64 },
    /// Malformed or incompatible serialized `TurboQuantContract`.
    InvalidContract(&'static str),
}

impl fmt::Display for MathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch(msg) => write!(f, "shape mismatch: {msg}"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::InvalidOrInfScale => write!(f, "non-finite input or infinite scale"),
            Self::ConvexGuardViolation(msg) => write!(f, "convex guard violation: {msg}"),
            Self::NonMonotoneDeltaCost => {
                write!(f, "marginal tier costs must be monotone: (c2-c3) <= (c1-c2) <= (c0-c1)")
            }
            Self::InfeasibleBudget { total_cost, budget } => {
                write!(
                    f,
                    "infeasible soft water-filling budget: total_cost={total_cost} > budget={budget}"
                )
            }
            Self::InvalidContract(msg) => write!(f, "invalid TurboQuant contract: {msg}"),
        }
    }
}

impl std::error::Error for MathError {}

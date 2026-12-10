//! Lux v1.0 Benchmark Schema, Pure-Rust SVG Plotter, and Deterministic CPU Micro-Benchmark Suite
//! (`lux-bench`).
//!
//! Pure deterministic Rust (`#![forbid(unsafe_code)]`, ZERO external crates beyond stdlib and the
//! local `lux-verified-core`, `lux-math`, `lux-kv`, `lux-giant`, and `lux-model` crates):
//! - [`compare_schema`]: [`compare_schema::ComparePayload`], [`compare_schema::CompareRow`], and
//!   [`compare_schema::EfficiencyRow`] with deterministic RFC 8259 JSON serialization/deserialization.
//! - [`svg_plot`]: Pure-Rust SVG 1.1 horizontal comparison bar chart renderer (white-base, sharp
//!   `rx="0"` corners, monochrome-first with muted accents, light-weight main title) with strict
//!   XML well-formedness verification.
//! - [`cpu_bench`]: Deterministic CPU micro-benchmark runner [`cpu_bench::run_cpu_benchmark`]
//!   exercising `lux-kv` (`PhotonSemigroupPagedKVCache`, `RaggedKVCache`) and `lux-model`
//!   (`TransformerWeights`, `LuxRuntime`, greedy + speculative PLD parity) and emitting structured JSON.
#![forbid(unsafe_code)]

use std::fmt;

use lux_giant::GiantError;
use lux_kv::KvError;
use lux_math::MathError;
use lux_model::ModelError;

pub mod compare_schema;
pub mod cpu_bench;
pub mod svg_plot;

/// Structured error type for `lux-bench` operations.
#[derive(Debug)]
pub enum BenchError {
    Io(std::io::Error),
    Math(MathError),
    Kv(KvError),
    Giant(GiantError),
    Model(ModelError),
    JsonParse(String),
    InvalidParameter(&'static str),
    EmptyInput(&'static str),
    InvalidXml(String),
}

impl From<std::io::Error> for BenchError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<MathError> for BenchError {
    fn from(err: MathError) -> Self {
        Self::Math(err)
    }
}

impl From<KvError> for BenchError {
    fn from(err: KvError) -> Self {
        Self::Kv(err)
    }
}

impl From<GiantError> for BenchError {
    fn from(err: GiantError) -> Self {
        Self::Giant(err)
    }
}

impl From<ModelError> for BenchError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

impl fmt::Display for BenchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Math(e) => write!(f, "math error: {e}"),
            Self::Kv(e) => write!(f, "KV error: {e}"),
            Self::Giant(e) => write!(f, "giant error: {e}"),
            Self::Model(e) => write!(f, "model error: {e}"),
            Self::JsonParse(msg) => write!(f, "JSON parse error: {msg}"),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::EmptyInput(msg) => write!(f, "empty input: {msg}"),
            Self::InvalidXml(msg) => write!(f, "invalid SVG/XML: {msg}"),
        }
    }
}

impl std::error::Error for BenchError {}

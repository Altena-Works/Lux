//! Lux v1.0 pure-Rust CPU model loader, GGUF/Safetensors codecs, Gated DeltaNet kernels,
//! Transformer forward pass, Native MTP & Prompt Lookup speculative drafters, and runtime
//! orchestrator (`lux-model`).
//!
//! Design invariants:
//! - `#![forbid(unsafe_code)]`, ZERO external crates beyond stdlib + `lux-verified-core`,
//!   `lux-math`, and `lux-kv`.
//! - Deterministic single-threaded FP32/FP64 reference execution.
#![forbid(unsafe_code)]

use std::fmt;
use std::path::PathBuf;

use lux_kv::KvError;
use lux_math::MathError;
use lux_verified_core::state_machine::MtpErr;

pub mod deltanet;
pub mod forward;
pub mod gguf_codec;
pub mod mtp_drafter;
pub mod profile;
pub mod runtime;
pub mod safetensors;
pub mod spec_decode;

/// Structured error type for `lux-model` operations.
pub enum ModelError {
    Io(std::io::Error),
    Math(MathError),
    Kv(KvError),
    Mtp(MtpErr),
    JsonParse(String),
    InvalidConfig(String),
    GgufFormat(String),
    SafetensorsFormat(String),
    TensorNotFound(String),
    ShapeMismatch(&'static str),
    MissingShard {
        split_count: usize,
        missing_indices: Vec<usize>,
    },
    ExistingSidecar(PathBuf),
}

impl fmt::Debug for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ModelError({self})")
    }
}

impl From<std::io::Error> for ModelError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<MathError> for ModelError {
    fn from(err: MathError) -> Self {
        Self::Math(err)
    }
}

impl From<KvError> for ModelError {
    fn from(err: KvError) -> Self {
        Self::Kv(err)
    }
}

impl From<MtpErr> for ModelError {
    fn from(err: MtpErr) -> Self {
        Self::Mtp(err)
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Math(e) => write!(f, "math error: {e}"),
            Self::Kv(e) => write!(f, "KV cache error: {e}"),
            Self::Mtp(e) => {
                let msg = match e {
                    MtpErr::ValueError => "MTP capacity exceeded",
                    MtpErr::ZeroK => "MTP propose called with k == 0",
                    MtpErr::Overflow => "MTP integer overflow",
                };
                write!(f, "MTP state error: {msg}")
            }
            Self::JsonParse(msg) => write!(f, "JSON parse error: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            Self::GgufFormat(msg) => write!(f, "GGUF format error: {msg}"),
            Self::SafetensorsFormat(msg) => write!(f, "Safetensors format error: {msg}"),
            Self::TensorNotFound(name) => write!(f, "tensor not found: {name}"),
            Self::ShapeMismatch(msg) => write!(f, "shape mismatch: {msg}"),
            Self::MissingShard {
                split_count,
                missing_indices,
            } => write!(
                f,
                "incomplete sharded GGUF (split_count={split_count}, missing={missing_indices:?})"
            ),
            Self::ExistingSidecar(p) => write!(
                f,
                "refusing to overwrite existing sidecar {} without force_fresh=true",
                p.display()
            ),
        }
    }
}

impl std::error::Error for ModelError {}

//! Lux v1.0 pure-Rust CLI (`lux`) — Milestone R7-B.
//!
//! Design invariants:
//! - `#![forbid(unsafe_code)]`, zero external crates (pure Rust stdlib + workspace crates only).
//! - Default device is **CPU**; passing `--device cuda` without `--confirm-gpu` exits non-zero
//!   with an explicit GPU safety guard error.
//! - Clean, deterministic JSON output across all subcommands.
#![forbid(unsafe_code)]

pub mod json;

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use lux_giant::exstrata_gate::{
    plan_giant_hardware_budget, GiantModelProfile, HardwareBudgetConfig,
};
use lux_kv::photon_semigroup::PhotonSemigroupConfig;
use lux_kv::ragged::{BackingFormat, RaggedConfig};
use lux_kv::semigroup_v08::SemigroupCompactor;
use lux_math::float_bits::f32_bits_to_f16_bits;
use lux_model::forward::TransformerWeights;
use lux_model::gguf_codec::{
    read_photon_sidecar_tensors, read_sharded_gguf_index, write_photon_sidecar_gguf, F32TensorMap,
    GgufValue, GGUF_DEFAULT_ALIGNMENT,
};
use lux_model::runtime::{LuxRuntime, RuntimeConfig};
use lux_verified_core::quant_pack::{bf16_bytes, k8v4_bytes};
use lux_verified_core::schedule::{groups_for, sched_of_config, Sched};
use lux_verified_core::state_machine::fixes_fixed;

use crate::json::Json;

/// Canonical Lux v1.0 release candidate version string reported by `lux info`.
pub const LUX_VERSION: &str = "v1.0.0";

/// Exact GPU safety guard error message matching `src/photon_r/cli.py`.
pub const GPU_SAFETY_GUARD_MSG: &str =
    "GPU execution blocked by safety guard (RTX 5070 Ti may be occupied). \
     Pass --confirm-gpu explicitly only after confirming GPU availability.";

/// Structured error type for `lux-cli`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliError {
    Usage(String),
    GpuSafetyGuard(String),
    Runtime(String),
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(msg) => write!(f, "usage error: {msg}"),
            Self::GpuSafetyGuard(msg) => write!(f, "safety guard: {msg}"),
            Self::Runtime(msg) => write!(f, "error: {msg}"),
        }
    }
}

impl std::error::Error for CliError {}

/// Outcome of executing a CLI invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CliOutput {
    pub stdout: String,
}

/// Strict CPU-default device guard matching `photon_r.cli._guard_device`.
pub fn guard_device(device: &str, confirm_gpu: bool) -> Result<String, CliError> {
    let normalized = device.trim().to_ascii_lowercase();
    if normalized.starts_with("cuda") {
        if !confirm_gpu {
            return Err(CliError::GpuSafetyGuard(GPU_SAFETY_GUARD_MSG.to_string()));
        }
        return Err(CliError::Runtime(
            "CUDA device was confirmed with --confirm-gpu, but this pure-Rust `lux` binary \
             executes on CPU only (no CUDA backend is linked). Use --device cpu."
                .to_string(),
        ));
    }
    if normalized != "cpu" {
        return Err(CliError::Usage(format!(
            "unsupported --device '{device}'; expected 'cpu' or 'cuda'"
        )));
    }
    Ok(normalized)
}

/// Top-level CLI entrypoint operating on argument slices (excluding argv[0]).
pub fn run_from_args(args: &[String]) -> Result<CliOutput, CliError> {
    if args.is_empty() {
        return Err(CliError::Usage(format!(
            "missing subcommand\n\n{}",
            main_help()
        )));
    }

    match args[0].as_str() {
        "-h" | "--help" | "help" => Ok(CliOutput {
            stdout: main_help(),
        }),
        "-V" | "--version" => Ok(CliOutput {
            stdout: format!("lux {LUX_VERSION}"),
        }),
        "info" => cmd_info(&args[1..]),
        "benchmark-cpu" => cmd_benchmark_cpu(&args[1..]),
        "gguf-view" => cmd_gguf_view(&args[1..]),
        "gguf-convert" => cmd_gguf_convert(&args[1..]),
        "giant-plan" => cmd_giant_plan(&args[1..]),
        "gguf-run" => cmd_gguf_run(&args[1..]),
        other => Err(CliError::Usage(format!(
            "unknown subcommand '{other}'\n\n{}",
            main_help()
        ))),
    }
}

fn main_help() -> String {
    format!(
        "lux {LUX_VERSION} — Pure-Rust Lux CLI (CPU-safe default; --confirm-gpu required for CUDA)\n\
         \n\
         USAGE:\n\
         \x20 lux <SUBCOMMAND> [OPTIONS]\n\
         \n\
         SUBCOMMANDS:\n\
         \x20 info           Print version, engine capabilities, verified-core summary, and GPU guard\n\
         \x20 benchmark-cpu  Run deterministic CPU prefill+decode micro-benchmark (PhotonSemigroup & Ragged)\n\
         \x20 gguf-view      Resolve single/multi-shard GGUF index and optionally export manifest JSON\n\
         \x20 gguf-convert   Write .photon-r.gguf sidecar honoring --force-fresh overwrite guard\n\
         \x20 giant-plan     Compute Strata/ExStrata hardware tiering plan for ultra-giant models\n\
         \x20 gguf-run       Run CPU-safe inference via LuxRuntime with schedule & backing format options\n"
    )
}

// ---------------------------------------------------------------------------
// Minimal stdlib flag parser (supports `--flag val` and `--flag=val`)
// ---------------------------------------------------------------------------

fn take_opt_value<'a>(
    args: &'a [String],
    idx: &mut usize,
    flag_name: &str,
    inline_val: Option<&'a str>,
) -> Result<&'a str, CliError> {
    if let Some(v) = inline_val {
        return Ok(v);
    }
    if *idx + 1 >= args.len() {
        return Err(CliError::Usage(format!(
            "flag '{flag_name}' requires a value"
        )));
    }
    *idx += 1;
    Ok(args[*idx].as_str())
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    if let Some(eq) = arg.find('=') {
        (&arg[..eq], Some(&arg[eq + 1..]))
    } else {
        (arg, None)
    }
}

fn parse_usize_arg(val: &str, flag: &str) -> Result<usize, CliError> {
    val.parse::<usize>()
        .map_err(|_| CliError::Usage(format!("invalid integer for {flag}: '{val}'")))
}

fn parse_f64_arg(val: &str, flag: &str) -> Result<f64, CliError> {
    let parsed = val
        .parse::<f64>()
        .map_err(|_| CliError::Usage(format!("invalid float for {flag}: '{val}'")))?;
    if !parsed.is_finite() {
        return Err(CliError::Usage(format!(
            "{flag} must be a finite number, got '{val}'"
        )));
    }
    Ok(parsed)
}

fn round_f64(x: f64, decimals: u32) -> f64 {
    let factor = 10f64.powi(decimals as i32);
    (x * factor).round() / factor
}

// ---------------------------------------------------------------------------
// 1. `lux info`
// ---------------------------------------------------------------------------

fn cmd_info(args: &[String]) -> Result<CliOutput, CliError> {
    if let Some(arg) = args.first() {
        return match arg.as_str() {
            "-h" | "--help" => Ok(CliOutput {
                stdout: "USAGE: lux info\n\nPrint version, engine capabilities, verified-core summary, default device, and GPU safety guard.".to_string(),
            }),
            other => Err(CliError::Usage(format!(
                "unexpected argument for `lux info`: '{other}'"
            ))),
        };
    }

    let fixes = fixes_fixed();
    let sample_kv_layers: [u64; 8] = [3, 7, 11, 15, 19, 23, 27, 31];
    let sched_c3 = groups_for(Sched::C3, 32, &sample_kv_layers).unwrap_or_default();
    let bf16_b = bf16_bytes(128).unwrap_or(512);
    let k8v4_b = k8v4_bytes(128, 32).unwrap_or(208);
    let k8v4_ratio = if k8v4_b > 0 {
        round_f64(bf16_b as f64 / k8v4_b as f64, 3)
    } else {
        0.0
    };
    let fp16_one_bits = f32_bits_to_f16_bits(1.0f32.to_bits());

    let giant_profiles = [
        ("deepseek-v41", GiantModelProfile::deepseek_v41()),
        ("qwen38-fn", GiantModelProfile::qwen38_fn()),
        ("inkling2-mini", GiantModelProfile::inkling_2_mini()),
        ("qwen35-4b", GiantModelProfile::qwen35_4b()),
    ];

    let doc = Json::object([
        ("binary", Json::str("lux")),
        ("version", Json::str(LUX_VERSION)),
        ("implementation", Json::str("pure-rust-stdlib")),
        ("unsafe_code", Json::str("forbidden")),
        ("external_crates", Json::Uint(0)),
        ("default_device", Json::str("cpu")),
        (
            "gpu_safety_guard",
            Json::object([
                ("active", Json::Bool(true)),
                ("default_device", Json::str("cpu")),
                ("requires_flag", Json::str("--confirm-gpu")),
                ("block_message", Json::str(GPU_SAFETY_GUARD_MSG)),
            ]),
        ),
        (
            "engine_capabilities",
            Json::array([
                Json::str("photon_semigroup_kv_v09"),
                Json::str("ragged_kv_v08"),
                Json::str("k8v4_asymmetric_quantization"),
                Json::str("gated_deltanet_hybrid"),
                Json::str("gguf_v2_v3_sharded_codec"),
                Json::str("photon_sidecar_force_fresh_guard"),
                Json::str("speculative_decode_pld_mtp"),
                Json::str("exstrata_giant_hardware_planner"),
            ]),
        ),
        (
            "verified_core",
            Json::object([
                ("crate", Json::str("lux-verified-core")),
                ("no_std", Json::Bool(true)),
                ("float_free", Json::Bool(true)),
                ("lean_extraction", Json::str("Charon+Aeneas")),
                (
                    "modules",
                    Json::array([
                        Json::str("descriptor"),
                        Json::str("engram_core"),
                        Json::str("hier"),
                        Json::str("quant_pack"),
                        Json::str("schedule"),
                        Json::str("state_machine"),
                    ]),
                ),
                (
                    "fixes_enabled",
                    Json::object([
                        ("v09_parent_beam_dup", Json::Bool(fixes.v09_parent_beam_dup)),
                        ("v09_mtp_zero_commit", Json::Bool(fixes.v09_mtp_zero_commit)),
                        ("v09_top_k_invalid", Json::Bool(fixes.v09_top_k_invalid)),
                        (
                            "v09_non_monotonic_pos",
                            Json::Bool(fixes.v09_non_monotonic_pos),
                        ),
                        ("eos_in_accepted", Json::Bool(fixes.eos_in_accepted)),
                        ("refresh_overrun", Json::Bool(fixes.refresh_overrun)),
                        ("budget_floor", Json::Bool(fixes.budget_floor)),
                    ]),
                ),
                (
                    "sched_c3_32l_sample",
                    Json::array(
                        sched_c3
                            .into_iter()
                            .map(|(lid, g)| Json::array([Json::Uint(lid), Json::Uint(g)])),
                    ),
                ),
                ("bf16_bytes_d128", Json::Uint(bf16_b)),
                ("k8v4_bytes_d128_g32", Json::Uint(k8v4_b)),
                ("k8v4_compression_ratio", Json::Float(k8v4_ratio)),
                ("ieee754_f16_one_bits", Json::Uint(u64::from(fp16_one_bits))),
            ]),
        ),
        (
            "giant_model_profiles",
            Json::array(giant_profiles.into_iter().map(|(cli_id, p)| {
                Json::object([
                    ("cli_id", Json::str(cli_id)),
                    ("name", Json::str(p.name.clone())),
                    ("num_hidden_layers", Json::Uint(p.num_hidden_layers as u64)),
                    ("hidden_size", Json::Uint(p.hidden_size as u64)),
                    ("num_kv_planes", Json::Uint(p.num_kv_planes as u64)),
                    (
                        "max_position_embeddings",
                        Json::Uint(p.max_position_embeddings as u64),
                    ),
                    ("is_moe", Json::Bool(p.is_moe())),
                ])
            })),
        ),
    ]);

    Ok(CliOutput {
        stdout: doc.to_pretty_string(),
    })
}

// ---------------------------------------------------------------------------
// 2. `lux benchmark-cpu [--steps N]`
// ---------------------------------------------------------------------------

fn cmd_benchmark_cpu(args: &[String]) -> Result<CliOutput, CliError> {
    let mut steps: usize = 12;
    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "-h" | "--help" => {
                return Ok(CliOutput {
                    stdout: "USAGE: lux benchmark-cpu [--steps N]\n\nRun deterministic CPU prefill+decode micro-benchmark using PhotonSemigroup and Ragged KV caches.".to_string(),
                });
            }
            "--steps" => {
                let raw = take_opt_value(args, &mut i, "--steps", inline)?;
                steps = parse_usize_arg(raw, "--steps")?;
            }
            other => {
                return Err(CliError::Usage(format!(
                    "unexpected argument for `lux benchmark-cpu`: '{other}'"
                )));
            }
        }
        i += 1;
    }

    if steps == 0 {
        return Err(CliError::Usage("--steps must be >= 1".to_string()));
    }
    let dev = guard_device("cpu", false)?;

    // Deterministic miniature Qwen3.5 Hybrid model (3 DeltaNet + 1 FullAttention layer)
    let vocab_size = 128usize;
    let weights = TransformerWeights::synthetic_qwen35_hybrid(
        vocab_size, 4, 32, 64, 4, 2, 8, 8, 2026,
    );
    let model_name = weights.profile.name.clone();
    let num_layers = weights.profile.num_hidden_layers;
    let prompt: Vec<u32> = (0..24usize).map(|t| ((t * 7 + 3) % vocab_size) as u32).collect();

    // Benchmark 1: PhotonSemigroup v0.9 KV cache
    let ps_cfg = PhotonSemigroupConfig {
        block_size: 8,
        parent_group: 2,
        sink_tokens: 4,
        recent_window: 8,
        ..PhotonSemigroupConfig::default()
    };
    let mut ps_rt_cfg = RuntimeConfig::photon_semigroup(ps_cfg);
    ps_rt_cfg.prefill_chunk_size = 12;
    let ps_rt = LuxRuntime::new(weights.clone(), ps_rt_cfg);
    let ps_t0 = Instant::now();
    let ps_res = ps_rt
        .generate_greedy(&prompt, steps)
        .map_err(|e| CliError::Runtime(format!("PhotonSemigroup benchmark failed: {e}")))?;
    let ps_elapsed_s = ps_t0.elapsed().as_secs_f64();
    let ps_tok_s = if ps_elapsed_s > 0.0 {
        ps_res.generated_tokens.len() as f64 / ps_elapsed_s
    } else {
        0.0
    };

    // Benchmark 2: Ragged v0.8 KV cache with k8v4 backing + semigroup compaction
    let rag_cfg = RaggedConfig {
        block_size: 8,
        sink_tokens: 4,
        recent_window_tokens: 8,
        backing_format: BackingFormat::K8V4,
        backing_quant_group_size: 8,
        compact_group: 2,
        ..RaggedConfig::default()
    };
    let mut rag_rt_cfg = RuntimeConfig::ragged(rag_cfg);
    rag_rt_cfg.prefill_chunk_size = 12;
    let rag_rt = LuxRuntime::new(weights, rag_rt_cfg);
    let rag_t0 = Instant::now();
    let rag_res = rag_rt
        .generate_greedy(&prompt, steps)
        .map_err(|e| CliError::Runtime(format!("Ragged benchmark failed: {e}")))?;
    let rag_elapsed_s = rag_t0.elapsed().as_secs_f64();
    let rag_tok_s = if rag_elapsed_s > 0.0 {
        rag_res.generated_tokens.len() as f64 / rag_elapsed_s
    } else {
        0.0
    };

    let doc = Json::object([
        ("version", Json::str(LUX_VERSION)),
        ("device", Json::str(dev)),
        ("model", Json::str(model_name)),
        ("num_layers", Json::Uint(num_layers as u64)),
        ("prompt_tokens", Json::Uint(prompt.len() as u64)),
        ("steps", Json::Uint(steps as u64)),
        (
            "photon_semigroup",
            Json::object([
                ("cache_engine", Json::str("PhotonSemigroup")),
                ("prompt_tokens", Json::Uint(ps_res.prompt_len as u64)),
                (
                    "generated_tokens",
                    Json::Uint(ps_res.generated_tokens.len() as u64),
                ),
                ("forward_passes", Json::Uint(ps_res.forward_passes as u64)),
                ("prefill_chunks", Json::Uint(ps_res.prefill_chunks as u64)),
                ("elapsed_ms", Json::Float(round_f64(ps_elapsed_s * 1000.0, 3))),
                (
                    "decode_tokens_per_sec",
                    Json::Float(round_f64(ps_tok_s, 2)),
                ),
                (
                    "generated_ids",
                    Json::array(
                        ps_res
                            .generated_tokens
                            .iter()
                            .map(|&t| Json::Uint(u64::from(t))),
                    ),
                ),
            ]),
        ),
        (
            "ragged",
            Json::object([
                ("cache_engine", Json::str("Ragged")),
                ("backing_format", Json::str("k8v4")),
                ("compact_group", Json::Uint(2)),
                ("prompt_tokens", Json::Uint(rag_res.prompt_len as u64)),
                (
                    "generated_tokens",
                    Json::Uint(rag_res.generated_tokens.len() as u64),
                ),
                ("forward_passes", Json::Uint(rag_res.forward_passes as u64)),
                ("prefill_chunks", Json::Uint(rag_res.prefill_chunks as u64)),
                (
                    "elapsed_ms",
                    Json::Float(round_f64(rag_elapsed_s * 1000.0, 3)),
                ),
                (
                    "decode_tokens_per_sec",
                    Json::Float(round_f64(rag_tok_s, 2)),
                ),
                (
                    "generated_ids",
                    Json::array(
                        rag_res
                            .generated_tokens
                            .iter()
                            .map(|&t| Json::Uint(u64::from(t))),
                    ),
                ),
            ]),
        ),
    ]);

    Ok(CliOutput {
        stdout: doc.to_pretty_string(),
    })
}

// ---------------------------------------------------------------------------
// 3. `lux gguf-view --gguf <path> [--sidecar <path>] [--manifest-out <path>]`
// ---------------------------------------------------------------------------

fn cmd_gguf_view(args: &[String]) -> Result<CliOutput, CliError> {
    let mut gguf: Option<PathBuf> = None;
    let mut sidecar: Option<PathBuf> = None;
    let mut manifest_out: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "-h" | "--help" => {
                return Ok(CliOutput {
                    stdout: "USAGE: lux gguf-view --gguf <path> [--sidecar <path>] [--manifest-out <path>]".to_string(),
                });
            }
            "--gguf" => {
                gguf = Some(PathBuf::from(take_opt_value(
                    args, &mut i, "--gguf", inline,
                )?));
            }
            "--sidecar" => {
                sidecar = Some(PathBuf::from(take_opt_value(
                    args,
                    &mut i,
                    "--sidecar",
                    inline,
                )?));
            }
            "--manifest-out" => {
                manifest_out = Some(PathBuf::from(take_opt_value(
                    args,
                    &mut i,
                    "--manifest-out",
                    inline,
                )?));
            }
            other => {
                return Err(CliError::Usage(format!(
                    "unexpected argument for `lux gguf-view`: '{other}'"
                )));
            }
        }
        i += 1;
    }

    let gguf_path = gguf.ok_or_else(|| {
        CliError::Usage("`lux gguf-view` requires --gguf <path>".to_string())
    })?;

    let index = read_sharded_gguf_index(&gguf_path, true, false)
        .map_err(|e| CliError::Runtime(format!("failed to read GGUF index: {e}")))?;

    let sidecar_tensor_count = if let Some(sc_path) = &sidecar {
        let (_hdr, tensors) = read_photon_sidecar_tensors(sc_path)
            .map_err(|e| CliError::Runtime(format!("failed to read sidecar GGUF: {e}")))?;
        Some(tensors.len() as u64)
    } else {
        None
    };

    let shards_json = Json::array(index.shards.iter().map(|s| {
        Json::object([
            ("index", Json::Uint(s.index as u64)),
            ("path", Json::str(s.path.display().to_string())),
            ("file_size", Json::Uint(s.file_size)),
            ("tensor_count", Json::Uint(s.tensor_count)),
            ("data_offset", Json::Uint(s.data_offset)),
            ("alignment", Json::Uint(s.alignment)),
        ])
    }));

    if let Some(m_path) = &manifest_out {
        if let Some(parent) = m_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    CliError::Runtime(format!(
                        "failed to create manifest directory '{}': {e}",
                        parent.display()
                    ))
                })?;
            }
        }
        let manifest_doc = Json::object([
            ("lux_version", Json::str(LUX_VERSION)),
            (
                "primary_path",
                Json::str(index.primary_path.display().to_string()),
            ),
            ("gguf_version", Json::Uint(u64::from(index.primary_header.version))),
            (
                "architecture",
                Json::str(index.primary_header.architecture()),
            ),
            (
                "has_embedded_photon",
                Json::Bool(index.primary_header.has_embedded_photon()),
            ),
            ("split_count", Json::Uint(index.split_count as u64)),
            ("shard_count", Json::Uint(index.shards.len() as u64)),
            ("shards_complete", Json::Bool(index.complete())),
            ("tensor_count", Json::Uint(index.total_tensors)),
            ("total_bytes", Json::Uint(index.total_bytes)),
            ("shards", shards_json.clone()),
            (
                "tensors",
                Json::array(index.tensor_map.values().map(|loc| {
                    Json::object([
                        ("name", Json::str(loc.info.name.clone())),
                        ("shard_index", Json::Uint(loc.shard_index as u64)),
                        ("ggml_type", Json::Uint(u64::from(loc.info.ggml_type))),
                        (
                            "dims",
                            Json::array(loc.info.dims.iter().map(|&d| Json::Uint(d))),
                        ),
                        ("absolute_offset", Json::Uint(loc.absolute_offset)),
                    ])
                })),
            ),
        ]);
        fs::write(m_path, format!("{}\n", manifest_doc.to_pretty_string())).map_err(|e| {
            CliError::Runtime(format!(
                "failed to write manifest '{}': {e}",
                m_path.display()
            ))
        })?;
    }

    let summary = Json::object([
        ("gguf_path", Json::str(gguf_path.display().to_string())),
        (
            "primary_path",
            Json::str(index.primary_path.display().to_string()),
        ),
        (
            "sidecar_path",
            match &sidecar {
                Some(p) => Json::str(p.display().to_string()),
                None => Json::Null,
            },
        ),
        (
            "sidecar_photon_tensors",
            match sidecar_tensor_count {
                Some(n) => Json::Uint(n),
                None => Json::Null,
            },
        ),
        (
            "manifest_out",
            match &manifest_out {
                Some(p) => Json::str(p.display().to_string()),
                None => Json::Null,
            },
        ),
        ("gguf_version", Json::Uint(u64::from(index.primary_header.version))),
        (
            "architecture",
            Json::str(index.primary_header.architecture()),
        ),
        (
            "has_embedded_photon",
            Json::Bool(index.primary_header.has_embedded_photon()),
        ),
        ("is_sharded", Json::Bool(index.is_sharded())),
        ("split_count", Json::Uint(index.split_count as u64)),
        ("shard_count", Json::Uint(index.shards.len() as u64)),
        ("shards_complete", Json::Bool(index.complete())),
        (
            "missing_shards",
            Json::array(
                index
                    .missing_indices
                    .iter()
                    .map(|&idx_num| Json::Uint(idx_num as u64)),
            ),
        ),
        ("tensor_count", Json::Uint(index.total_tensors)),
        ("total_bytes", Json::Uint(index.total_bytes)),
        ("shards", shards_json),
    ]);

    Ok(CliOutput {
        stdout: summary.to_pretty_string(),
    })
}

// ---------------------------------------------------------------------------
// 4. `lux gguf-convert --gguf <path> --mode sidecar --out <path> [--force-fresh]`
// ---------------------------------------------------------------------------

fn cmd_gguf_convert(args: &[String]) -> Result<CliOutput, CliError> {
    let mut gguf: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut mode = String::from("sidecar");
    let mut force_fresh = false;

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "-h" | "--help" => {
                return Ok(CliOutput {
                    stdout: "USAGE: lux gguf-convert --gguf <path> --mode sidecar --out <path> [--force-fresh]".to_string(),
                });
            }
            "--gguf" => {
                gguf = Some(PathBuf::from(take_opt_value(
                    args, &mut i, "--gguf", inline,
                )?));
            }
            "--out" => {
                out = Some(PathBuf::from(take_opt_value(args, &mut i, "--out", inline)?));
            }
            "--mode" => {
                mode = take_opt_value(args, &mut i, "--mode", inline)?.to_string();
            }
            "--force-fresh" => {
                if inline.is_some() {
                    return Err(CliError::Usage(
                        "--force-fresh does not accept a value".to_string(),
                    ));
                }
                force_fresh = true;
            }
            other => {
                return Err(CliError::Usage(format!(
                    "unexpected argument for `lux gguf-convert`: '{other}'"
                )));
            }
        }
        i += 1;
    }

    let gguf_path = gguf.ok_or_else(|| {
        CliError::Usage("`lux gguf-convert` requires --gguf <path>".to_string())
    })?;
    let out_path = out.ok_or_else(|| {
        CliError::Usage("`lux gguf-convert` requires --out <path>".to_string())
    })?;
    if mode != "sidecar" {
        return Err(CliError::Usage(format!(
            "unsupported --mode '{mode}'; pure-Rust `lux gguf-convert` supports --mode sidecar"
        )));
    }

    let index = read_sharded_gguf_index(&gguf_path, true, false)
        .map_err(|e| CliError::Runtime(format!("failed to read input GGUF: {e}")))?;
    let existed_before = out_path.exists();

    let (tensors, adapter_source): (F32TensorMap, &str) =
        if !force_fresh && index.primary_header.has_embedded_photon() {
            let (_hdr, embedded) = read_photon_sidecar_tensors(&index.primary_path)
                .map_err(|e| CliError::Runtime(format!("failed to read embedded photon tensors: {e}")))?;
            if embedded.is_empty() {
                (default_fresh_sidecar_tensors(), "fresh_identity")
            } else {
                (embedded, "embedded_gguf")
            }
        } else {
            (default_fresh_sidecar_tensors(), "fresh_identity")
        };

    let mut meta = BTreeMap::new();
    meta.insert(
        "photon_r.source_architecture".to_string(),
        GgufValue::String(index.primary_header.architecture().to_string()),
    );
    meta.insert(
        "photon_r.source_split_count".to_string(),
        GgufValue::Uint64(index.split_count as u64),
    );
    meta.insert(
        "photon_r.source_total_tensors".to_string(),
        GgufValue::Uint64(index.total_tensors),
    );
    meta.insert(
        "photon_r.cli_version".to_string(),
        GgufValue::String(LUX_VERSION.to_string()),
    );

    let written_path = write_photon_sidecar_gguf(
        &out_path,
        &meta,
        &tensors,
        GGUF_DEFAULT_ALIGNMENT,
        force_fresh,
    )
    .map_err(|e| CliError::Runtime(e.to_string()))?;

    let out_bytes = fs::metadata(&written_path)
        .map_err(|e| CliError::Runtime(format!("failed to stat output sidecar: {e}")))?
        .len();

    let doc = Json::object([
        ("mode", Json::str(mode)),
        (
            "primary_shard",
            Json::str(index.primary_path.display().to_string()),
        ),
        (
            "architecture",
            Json::str(index.primary_header.architecture()),
        ),
        ("split_count", Json::Uint(index.split_count as u64)),
        ("shards_complete", Json::Bool(index.complete())),
        ("output", Json::str(written_path.display().to_string())),
        ("bytes", Json::Uint(out_bytes)),
        ("tensor_count", Json::Uint(tensors.len() as u64)),
        ("adapter_source", Json::str(adapter_source)),
        ("force_fresh", Json::Bool(force_fresh)),
        ("overwrote_existing", Json::Bool(existed_before)),
    ]);

    Ok(CliOutput {
        stdout: doc.to_pretty_string(),
    })
}

fn default_fresh_sidecar_tensors() -> F32TensorMap {
    let mut map = BTreeMap::new();
    map.insert(
        "photon.layer0.salience_weight".to_string(),
        (vec![2, 8], vec![1.0f32; 16]),
    );
    map.insert(
        "photon.layer0.salience_bias".to_string(),
        (vec![2], vec![0.0f32; 2]),
    );
    map
}

// ---------------------------------------------------------------------------
// 5. `lux giant-plan --model <deepseek-v41|qwen38-fn|inkling2-mini> --vram-gb <f64> --ram-gb <f64>`
// ---------------------------------------------------------------------------

fn cmd_giant_plan(args: &[String]) -> Result<CliOutput, CliError> {
    let mut model = String::from("deepseek-v41");
    let mut vram_gb: f64 = 16.0;
    let mut ram_gb: f64 = 64.0;
    let mut reserve_vram_gb: f64 = 1.5;

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "-h" | "--help" => {
                return Ok(CliOutput {
                    stdout: "USAGE: lux giant-plan --model <deepseek-v41|qwen38-fn|inkling2-mini> --vram-gb <f64> --ram-gb <f64> [--reserve-vram-gb <f64>]".to_string(),
                });
            }
            "--model" => {
                model = take_opt_value(args, &mut i, "--model", inline)?.to_string();
            }
            "--vram-gb" => {
                let raw = take_opt_value(args, &mut i, "--vram-gb", inline)?;
                vram_gb = parse_f64_arg(raw, "--vram-gb")?;
            }
            "--ram-gb" => {
                let raw = take_opt_value(args, &mut i, "--ram-gb", inline)?;
                ram_gb = parse_f64_arg(raw, "--ram-gb")?;
            }
            "--reserve-vram-gb" => {
                let raw = take_opt_value(args, &mut i, "--reserve-vram-gb", inline)?;
                reserve_vram_gb = parse_f64_arg(raw, "--reserve-vram-gb")?;
            }
            other => {
                return Err(CliError::Usage(format!(
                    "unexpected argument for `lux giant-plan`: '{other}'"
                )));
            }
        }
        i += 1;
    }

    let profile = match model.to_ascii_lowercase().as_str() {
        "deepseek-v41" => GiantModelProfile::deepseek_v41(),
        "qwen38-fn" => GiantModelProfile::qwen38_fn(),
        "inkling2-mini" | "inkling-2-mini" => GiantModelProfile::inkling_2_mini(),
        "qwen35-4b" => GiantModelProfile::qwen35_4b(),
        other => {
            return Err(CliError::Usage(format!(
                "unsupported --model '{other}'; expected one of: deepseek-v41, qwen38-fn, inkling2-mini, qwen35-4b"
            )));
        }
    };

    let hw = HardwareBudgetConfig {
        vram_gb,
        ram_gb,
        reserve_vram_gb,
    };
    let plan = plan_giant_hardware_budget(&profile, &hw)
        .map_err(|e| CliError::Runtime(format!("giant hardware planner failed: {e}")))?;

    let doc = Json::object([
        ("model_name", Json::str(plan.model_name)),
        ("vram_gb", Json::Float(plan.vram_gb)),
        ("ram_gb", Json::Float(plan.ram_gb)),
        ("kv_format", Json::str(plan.kv_format.as_str())),
        (
            "recommended_max_context",
            Json::Uint(plan.recommended_max_context as u64),
        ),
        ("lux_semigroup_ratio", Json::Float(plan.lux_semigroup_ratio)),
        ("kva_split_layer", Json::Uint(plan.kva_split_layer as u64)),
        ("kva_exact_suffix", Json::Uint(plan.kva_exact_suffix as u64)),
        (
            "moe_tail_skip_k",
            match plan.moe_tail_skip_k {
                Some(k) => Json::Uint(k as u64),
                None => Json::Null,
            },
        ),
        (
            "vram_hot_expert_slots",
            Json::Uint(plan.vram_hot_expert_slots as u64),
        ),
        (
            "total_routed_experts",
            Json::Uint(plan.total_routed_experts as u64),
        ),
        (
            "estimated_expert_ram_gb",
            Json::Float(round_f64(plan.estimated_expert_ram_gb, 3)),
        ),
        (
            "enable_async_kv_prefetch",
            Json::Bool(plan.enable_async_kv_prefetch),
        ),
        (
            "enable_boundary_cache",
            Json::Bool(plan.enable_boundary_cache),
        ),
        ("ssd_cold_table_note", Json::str(plan.ssd_cold_table_note)),
    ]);

    Ok(CliOutput {
        stdout: doc.to_pretty_string(),
    })
}

// ---------------------------------------------------------------------------
// 6. `lux gguf-run`
// ---------------------------------------------------------------------------

fn parse_sched_arg(raw: &str) -> Result<(Sched, &'static str), CliError> {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "none" => Ok((Sched::None, "none")),
        "a" | "sched_a" => Ok((sched_of_config(b"a"), "a")),
        "b" | "sched_b" => Ok((sched_of_config(b"b"), "b")),
        "c3" | "sched_c3" => Ok((sched_of_config(b"c3"), "c3")),
        _ => Err(CliError::Usage(format!(
            "unsupported --sched '{raw}'; expected one of: none, a, b, c3"
        ))),
    }
}

fn encode_prompt_bytes(prompt: &str, vocab_size: usize) -> Vec<u32> {
    let vs = vocab_size.max(2) as u32;
    let mut ids: Vec<u32> = prompt.bytes().map(|b| (u32::from(b) % (vs - 1)) + 1).collect();
    if ids.is_empty() {
        ids.push(1);
    }
    ids
}

fn cmd_gguf_run(args: &[String]) -> Result<CliOutput, CliError> {
    let mut gguf: Option<PathBuf> = None;
    let mut device = String::from("cpu");
    let mut confirm_gpu = false;
    let mut sched_raw = String::from("none");
    let mut backing_raw = String::from("k8v4");
    let mut cache_mode = String::from("ragged");
    let mut prompt: Option<String> = None;
    let mut prompt_file: Option<PathBuf> = None;
    let mut max_new_tokens: usize = 8;
    let mut block_size: usize = 8;
    let mut recent_window: usize = 16;

    let mut i = 0;
    while i < args.len() {
        let (flag, inline) = split_flag(&args[i]);
        match flag {
            "-h" | "--help" => {
                return Ok(CliOutput {
                    stdout: "USAGE: lux gguf-run [--gguf <path>] [--device cpu|cuda] [--confirm-gpu] \
                             [--sched none|a|b|c3] [--backing-format k8v4|bf16|k8|k4|f32|none] \
                             [--cache-mode ragged|photon] [--prompt <str>] [--prompt-file <path>] \
                             [--max-new-tokens N] [--block-size N] [--recent-window N]"
                        .to_string(),
                });
            }
            "--gguf" => {
                gguf = Some(PathBuf::from(take_opt_value(
                    args, &mut i, "--gguf", inline,
                )?));
            }
            "--device" => {
                device = take_opt_value(args, &mut i, "--device", inline)?.to_string();
            }
            "--confirm-gpu" => {
                if inline.is_some() {
                    return Err(CliError::Usage(
                        "--confirm-gpu does not accept a value".to_string(),
                    ));
                }
                confirm_gpu = true;
            }
            "--sched" => {
                sched_raw = take_opt_value(args, &mut i, "--sched", inline)?.to_string();
            }
            "--backing-format" => {
                backing_raw =
                    take_opt_value(args, &mut i, "--backing-format", inline)?.to_string();
            }
            "--cache-mode" => {
                cache_mode = take_opt_value(args, &mut i, "--cache-mode", inline)?.to_string();
            }
            "--prompt" => {
                prompt = Some(take_opt_value(args, &mut i, "--prompt", inline)?.to_string());
            }
            "--prompt-file" => {
                prompt_file = Some(PathBuf::from(take_opt_value(
                    args,
                    &mut i,
                    "--prompt-file",
                    inline,
                )?));
            }
            "--max-new-tokens" => {
                let raw = take_opt_value(args, &mut i, "--max-new-tokens", inline)?;
                max_new_tokens = parse_usize_arg(raw, "--max-new-tokens")?;
            }
            "--block-size" => {
                let raw = take_opt_value(args, &mut i, "--block-size", inline)?;
                block_size = parse_usize_arg(raw, "--block-size")?;
            }
            "--recent-window" => {
                let raw = take_opt_value(args, &mut i, "--recent-window", inline)?;
                recent_window = parse_usize_arg(raw, "--recent-window")?;
            }
            other => {
                return Err(CliError::Usage(format!(
                    "unexpected argument for `lux gguf-run`: '{other}'"
                )));
            }
        }
        i += 1;
    }

    // Safety guard MUST execute before any model/GGUF loading.
    let dev = guard_device(&device, confirm_gpu)?;

    let (sched, sched_name) = parse_sched_arg(&sched_raw)?;
    let backing_lower = backing_raw.trim().to_ascii_lowercase();
    let backing_fmt = BackingFormat::parse(&backing_lower).map_err(|_| {
        CliError::Usage(format!(
            "unsupported --backing-format '{backing_raw}'; expected one of: k8v4, bf16, k8, k4, f32, none"
        ))
    })?;

    if block_size == 0 {
        return Err(CliError::Usage("--block-size must be >= 1".to_string()));
    }

    let prompt_text = if let Some(pf) = &prompt_file {
        fs::read_to_string(pf).map_err(|e| {
            CliError::Runtime(format!("failed to read --prompt-file '{}': {e}", pf.display()))
        })?
    } else {
        prompt.unwrap_or_else(|| "Hello Lux v1.0".to_string())
    };
    if prompt_text.is_empty() {
        return Err(CliError::Usage("prompt text must be non-empty".to_string()));
    }

    let gguf_meta = if let Some(gp) = &gguf {
        let idx = read_sharded_gguf_index(Path::new(gp), true, false)
            .map_err(|e| CliError::Runtime(format!("failed to open --gguf '{}': {e}", gp.display())))?;
        Some((
            idx.primary_path.display().to_string(),
            idx.primary_header.architecture().to_string(),
            idx.total_tensors,
            idx.shards.len(),
        ))
    } else {
        None
    };

    // Deterministic pure-Rust CPU Transformer (Qwen3.5 Hybrid 3:1 GDN + FullAttn)
    let vocab_size = 256usize;
    let head_dim = 8usize;
    let weights = TransformerWeights::synthetic_qwen35_hybrid(
        vocab_size, 4, 32, 64, 4, 2, head_dim, head_dim, 1337,
    );
    let model_name = weights.profile.name.clone();
    let kv_layers_u64: Vec<u64> = weights
        .profile
        .kv_source_layers
        .iter()
        .map(|&lid| lid as u64)
        .collect();

    let sched_groups = SemigroupCompactor::select_schedule_groups(
        None,
        matches!(sched, Sched::C3),
        matches!(sched, Sched::B),
        matches!(sched, Sched::A),
        sched,
        weights.profile.num_hidden_layers as u64,
        &kv_layers_u64,
    )
    .map_err(|e| CliError::Runtime(format!("schedule selection failed: {e}")))?;

    let compact_group = sched_groups
        .first()
        .map(|&(_, g)| g as usize)
        .unwrap_or(1)
        .max(1);

    let cache_mode_lower = cache_mode.trim().to_ascii_lowercase();
    let (runtime_cfg, canonical_cache_mode) = match cache_mode_lower.as_str() {
        "ragged" => {
            let rag = RaggedConfig {
                block_size,
                sink_tokens: 4,
                recent_window_tokens: recent_window,
                backing_format: backing_fmt,
                backing_quant_group_size: head_dim,
                compact_group,
                ..RaggedConfig::default()
            };
            let mut cfg = RuntimeConfig::ragged(rag);
            cfg.prefill_chunk_size = 16;
            (cfg, "ragged")
        }
        "photon" | "photon-semigroup" | "photon_semigroup" => {
            let ps = PhotonSemigroupConfig {
                block_size,
                parent_group: compact_group.max(2),
                sink_tokens: 4,
                recent_window,
                ..PhotonSemigroupConfig::default()
            };
            let mut cfg = RuntimeConfig::photon_semigroup(ps);
            cfg.prefill_chunk_size = 16;
            (cfg, "photon_semigroup")
        }
        other => {
            return Err(CliError::Usage(format!(
                "unsupported --cache-mode '{other}'; expected 'ragged' or 'photon'"
            )));
        }
    };

    let prompt_ids = encode_prompt_bytes(&prompt_text, vocab_size);
    let runtime = LuxRuntime::new(weights, runtime_cfg);
    let t0 = Instant::now();
    let res = runtime
        .generate_greedy(&prompt_ids, max_new_tokens)
        .map_err(|e| CliError::Runtime(format!("inference failed: {e}")))?;
    let elapsed_ms = round_f64(t0.elapsed().as_secs_f64() * 1000.0, 3);

    let doc = Json::object([
        ("version", Json::str(LUX_VERSION)),
        ("device", Json::str(dev)),
        ("model", Json::str(model_name)),
        (
            "gguf",
            match &gguf_meta {
                Some((p, _, _, _)) => Json::str(p.clone()),
                None => Json::Null,
            },
        ),
        (
            "gguf_architecture",
            match &gguf_meta {
                Some((_, arch, _, _)) => Json::str(arch.clone()),
                None => Json::Null,
            },
        ),
        (
            "gguf_tensor_count",
            match &gguf_meta {
                Some((_, _, tc, _)) => Json::Uint(*tc),
                None => Json::Null,
            },
        ),
        (
            "gguf_shard_count",
            match &gguf_meta {
                Some((_, _, _, sc)) => Json::Uint(*sc as u64),
                None => Json::Null,
            },
        ),
        ("cache_mode", Json::str(canonical_cache_mode)),
        ("sched", Json::str(sched_name)),
        (
            "sched_groups",
            Json::array(
                sched_groups
                    .into_iter()
                    .map(|(lid, g)| Json::array([Json::Uint(lid), Json::Uint(g)])),
            ),
        ),
        ("backing_format", Json::str(backing_lower)),
        ("prompt", Json::str(prompt_text)),
        ("prompt_tokens", Json::Uint(res.prompt_len as u64)),
        ("max_new_tokens", Json::Uint(max_new_tokens as u64)),
        (
            "generated_tokens",
            Json::Uint(res.generated_tokens.len() as u64),
        ),
        (
            "generated_ids",
            Json::array(
                res.generated_tokens
                    .iter()
                    .map(|&t| Json::Uint(u64::from(t))),
            ),
        ),
        ("forward_passes", Json::Uint(res.forward_passes as u64)),
        ("prefill_chunks", Json::Uint(res.prefill_chunks as u64)),
        ("elapsed_ms", Json::Float(elapsed_ms)),
    ]);

    Ok(CliOutput {
        stdout: doc.to_pretty_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_guard_blocks_cuda_without_confirm() {
        let err = guard_device("cuda", false).expect_err("cuda without confirm must fail");
        assert!(matches!(err, CliError::GpuSafetyGuard(_)));
        assert!(err.to_string().contains("--confirm-gpu"));

        let err_idx = guard_device("CUDA:1", false).expect_err("CUDA:1 without confirm must fail");
        assert!(matches!(err_idx, CliError::GpuSafetyGuard(_)));
    }

    #[test]
    fn gpu_guard_allows_cpu_default() {
        assert_eq!(guard_device("cpu", false).unwrap(), "cpu");
        assert_eq!(guard_device("CPU", false).unwrap(), "cpu");
    }
}

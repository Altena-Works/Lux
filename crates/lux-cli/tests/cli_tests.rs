//! End-to-end integration tests invoking the compiled `lux` CLI binary via `std::process::Command`.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use lux_model::gguf_codec::{
    read_photon_sidecar_tensors, write_gguf_v3, GgufValue, GgufWriteTensor, GGML_TYPE_F32,
    GGUF_DEFAULT_ALIGNMENT,
};
use lux_model::profile::{parse_json, JsonValue};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("lux_cli_test_{label}_{pid}_{id}"));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn lux_bin() -> &'static str {
    env!("CARGO_BIN_EXE_lux")
}

fn run_lux(args: &[&str]) -> Output {
    Command::new(lux_bin())
        .args(args)
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .output()
        .expect("failed to execute lux binary")
}

fn parse_stdout_json(out: &Output) -> JsonValue {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "expected exit 0, got {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        out.status.code()
    );
    parse_json(&stdout).unwrap_or_else(|e| {
        panic!("stdout is not valid JSON ({e}):\n{stdout}");
    })
}

fn write_sample_gguf(path: &Path, arch: &str, extra_meta: &[(String, GgufValue)], tensor_names: &[&str]) {
    let mut meta = BTreeMap::new();
    meta.insert(
        "general.architecture".to_string(),
        GgufValue::String(arch.to_string()),
    );
    meta.insert(
        "general.alignment".to_string(),
        GgufValue::Uint64(GGUF_DEFAULT_ALIGNMENT),
    );
    for (k, v) in extra_meta {
        meta.insert(k.clone(), v.clone());
    }

    let raw_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let dims = [4u64];
    let tensors: Vec<GgufWriteTensor<'_>> = tensor_names
        .iter()
        .map(|&name| GgufWriteTensor {
            name,
            ggml_dims: &dims,
            ggml_type: GGML_TYPE_F32,
            raw_bytes: &raw_bytes,
        })
        .collect();

    write_gguf_v3(path, &meta, &tensors, GGUF_DEFAULT_ALIGNMENT)
        .expect("write sample GGUF v3 fixture");
}

#[test]
fn cli_info_reports_version_capabilities_verified_core_and_gpu_guard() {
    let out = run_lux(&["info"]);
    let json = parse_stdout_json(&out);

    assert_eq!(json.get("binary").and_then(JsonValue::as_str), Some("lux"));
    assert_eq!(
        json.get("version").and_then(JsonValue::as_str),
        Some("v1.0.0")
    );
    assert_eq!(
        json.get("default_device").and_then(JsonValue::as_str),
        Some("cpu")
    );
    assert_eq!(
        json.get("gpu_safety_guard")
            .and_then(|g| g.get("active"))
            .and_then(JsonValue::as_bool),
        Some(true)
    );
    assert_eq!(
        json.get("gpu_safety_guard")
            .and_then(|g| g.get("requires_flag"))
            .and_then(JsonValue::as_str),
        Some("--confirm-gpu")
    );
    let caps = json
        .get("engine_capabilities")
        .and_then(JsonValue::as_array)
        .expect("engine_capabilities array");
    assert!(caps.len() >= 6);

    let vc = json.get("verified_core").expect("verified_core object");
    assert_eq!(
        vc.get("crate").and_then(JsonValue::as_str),
        Some("lux-verified-core")
    );
    assert_eq!(vc.get("no_std").and_then(JsonValue::as_bool), Some(true));
    assert_eq!(vc.get("bf16_bytes_d128").and_then(JsonValue::as_u64), Some(512));
    assert_eq!(
        vc.get("k8v4_bytes_d128_g32").and_then(JsonValue::as_u64),
        Some(208)
    );
}

#[test]
fn cli_benchmark_cpu_runs_both_photon_semigroup_and_ragged_deterministically() {
    let out1 = run_lux(&["benchmark-cpu", "--steps", "4"]);
    let j1 = parse_stdout_json(&out1);

    assert_eq!(j1.get("device").and_then(JsonValue::as_str), Some("cpu"));
    assert_eq!(j1.get("steps").and_then(JsonValue::as_u64), Some(4));

    let ps1 = j1.get("photon_semigroup").expect("photon_semigroup section");
    assert_eq!(
        ps1.get("cache_engine").and_then(JsonValue::as_str),
        Some("PhotonSemigroup")
    );
    assert_eq!(
        ps1.get("generated_tokens").and_then(JsonValue::as_u64),
        Some(4)
    );
    let ps_ids1 = ps1
        .get("generated_ids")
        .and_then(JsonValue::as_array)
        .expect("ps generated_ids");
    assert_eq!(ps_ids1.len(), 4);

    let rag1 = j1.get("ragged").expect("ragged section");
    assert_eq!(
        rag1.get("cache_engine").and_then(JsonValue::as_str),
        Some("Ragged")
    );
    assert_eq!(
        rag1.get("backing_format").and_then(JsonValue::as_str),
        Some("k8v4")
    );
    assert_eq!(
        rag1.get("generated_tokens").and_then(JsonValue::as_u64),
        Some(4)
    );
    let rag_ids1 = rag1
        .get("generated_ids")
        .and_then(JsonValue::as_array)
        .expect("ragged generated_ids");
    assert_eq!(rag_ids1.len(), 4);

    // Determinism check: second invocation yields bit-identical token IDs.
    let out2 = run_lux(&["benchmark-cpu", "--steps=4"]);
    let j2 = parse_stdout_json(&out2);
    assert_eq!(
        j2.get("photon_semigroup").and_then(|p| p.get("generated_ids")),
        Some(&JsonValue::Array(ps_ids1.to_vec()))
    );
    assert_eq!(
        j2.get("ragged").and_then(|r| r.get("generated_ids")),
        Some(&JsonValue::Array(rag_ids1.to_vec()))
    );
}

#[test]
fn cli_gguf_view_resolves_single_and_sharded_gguf_and_writes_manifest() {
    let tmp = TempDirGuard::new("gguf_view");
    let shard1 = tmp.path().join("mini-00001-of-00002.gguf");
    let shard2 = tmp.path().join("mini-00002-of-00002.gguf");
    let manifest_path = tmp.path().join("out/manifest.json");

    write_sample_gguf(
        &shard1,
        "qwen35",
        &[
            ("split.no".to_string(), GgufValue::Uint16(0)),
            ("split.count".to_string(), GgufValue::Uint16(2)),
            ("split.tensors.count".to_string(), GgufValue::Uint64(3)),
        ],
        &["blk.0.attn_q.weight", "blk.0.attn_k.weight"],
    );
    write_sample_gguf(
        &shard2,
        "qwen35",
        &[
            ("split.no".to_string(), GgufValue::Uint16(1)),
            ("split.count".to_string(), GgufValue::Uint16(2)),
            ("split.tensors.count".to_string(), GgufValue::Uint64(3)),
        ],
        &["blk.0.attn_v.weight"],
    );

    let expected_bytes = fs::metadata(&shard1).unwrap().len() + fs::metadata(&shard2).unwrap().len();

    let shard2_str = shard2.to_str().unwrap();
    let manifest_str = manifest_path.to_str().unwrap();
    let out = run_lux(&[
        "gguf-view",
        "--gguf",
        shard2_str,
        "--manifest-out",
        manifest_str,
    ]);
    let json = parse_stdout_json(&out);

    assert_eq!(
        json.get("architecture").and_then(JsonValue::as_str),
        Some("qwen35")
    );
    assert_eq!(json.get("is_sharded").and_then(JsonValue::as_bool), Some(true));
    assert_eq!(json.get("split_count").and_then(JsonValue::as_u64), Some(2));
    assert_eq!(json.get("shard_count").and_then(JsonValue::as_u64), Some(2));
    assert_eq!(
        json.get("shards_complete").and_then(JsonValue::as_bool),
        Some(true)
    );
    assert_eq!(json.get("tensor_count").and_then(JsonValue::as_u64), Some(3));
    assert_eq!(
        json.get("total_bytes").and_then(JsonValue::as_u64),
        Some(expected_bytes)
    );

    assert!(manifest_path.exists(), "manifest JSON file must be written");
    let manifest_raw = fs::read_to_string(&manifest_path).expect("read manifest");
    let manifest_json = parse_json(&manifest_raw).expect("manifest must be valid JSON");
    assert_eq!(
        manifest_json.get("tensor_count").and_then(JsonValue::as_u64),
        Some(3)
    );
    let tensors = manifest_json
        .get("tensors")
        .and_then(JsonValue::as_array)
        .expect("manifest tensors array");
    assert_eq!(tensors.len(), 3);
}

#[test]
fn cli_gguf_convert_writes_sidecar_and_enforces_force_fresh_guard() {
    let tmp = TempDirGuard::new("gguf_convert");
    let base_gguf = tmp.path().join("base.gguf");
    let sidecar_out = tmp.path().join("base.photon-r.gguf");

    write_sample_gguf(&base_gguf, "qwen2", &[], &["token_embd.weight"]);

    let base_str = base_gguf.to_str().unwrap();
    let out_str = sidecar_out.to_str().unwrap();

    // 1. Fresh write succeeds.
    let first = run_lux(&[
        "gguf-convert",
        "--gguf",
        base_str,
        "--mode",
        "sidecar",
        "--out",
        out_str,
    ]);
    let j1 = parse_stdout_json(&first);
    assert_eq!(j1.get("mode").and_then(JsonValue::as_str), Some("sidecar"));
    assert_eq!(
        j1.get("overwrote_existing").and_then(JsonValue::as_bool),
        Some(false)
    );
    assert_eq!(
        j1.get("force_fresh").and_then(JsonValue::as_bool),
        Some(false)
    );
    assert!(sidecar_out.exists());

    let (hdr, tensors) = read_photon_sidecar_tensors(&sidecar_out)
        .expect("written sidecar must decode cleanly");
    assert!(hdr.has_embedded_photon());
    assert_eq!(tensors.len(), 2);

    // 2. Second write WITHOUT --force-fresh MUST fail and not silently overwrite.
    let blocked = run_lux(&[
        "gguf-convert",
        "--gguf",
        base_str,
        "--mode",
        "sidecar",
        "--out",
        out_str,
    ]);
    assert!(
        !blocked.status.success(),
        "second convert without --force-fresh must exit non-zero"
    );
    let err_txt = String::from_utf8_lossy(&blocked.stderr);
    assert!(
        err_txt.contains("force_fresh") || err_txt.contains("overwrite"),
        "expected force_fresh overwrite guard error, got: {err_txt}"
    );

    // 3. Third write WITH --force-fresh MUST succeed.
    let forced = run_lux(&[
        "gguf-convert",
        "--gguf",
        base_str,
        "--mode",
        "sidecar",
        "--out",
        out_str,
        "--force-fresh",
    ]);
    let j3 = parse_stdout_json(&forced);
    assert_eq!(
        j3.get("overwrote_existing").and_then(JsonValue::as_bool),
        Some(true)
    );
    assert_eq!(
        j3.get("force_fresh").and_then(JsonValue::as_bool),
        Some(true)
    );
    let (_hdr2, tensors2) = read_photon_sidecar_tensors(&sidecar_out)
        .expect("overwritten sidecar must decode cleanly");
    assert_eq!(tensors2.len(), 2);
}

#[test]
fn cli_giant_plan_supports_deepseek_qwen38_and_inkling2() {
    let out_ds = run_lux(&[
        "giant-plan",
        "--model",
        "deepseek-v41",
        "--vram-gb",
        "16",
        "--ram-gb",
        "64",
    ]);
    let j_ds = parse_stdout_json(&out_ds);
    assert_eq!(
        j_ds.get("model_name").and_then(JsonValue::as_str),
        Some("DeepSeek-V4.1-Flash-1017")
    );
    assert_eq!(
        j_ds.get("kv_format").and_then(JsonValue::as_str),
        Some("k8v4")
    );
    assert_eq!(
        j_ds.get("recommended_max_context").and_then(JsonValue::as_u64),
        Some(1_048_576)
    );
    assert_eq!(
        j_ds.get("total_routed_experts").and_then(JsonValue::as_u64),
        Some(40 * 384)
    );
    assert!(
        j_ds.get("vram_hot_expert_slots")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0)
            > 0
    );

    let out_q38 = run_lux(&[
        "giant-plan",
        "--model",
        "qwen38-fn",
        "--vram-gb",
        "16",
        "--ram-gb",
        "64",
    ]);
    let j_q38 = parse_stdout_json(&out_q38);
    assert_eq!(
        j_q38.get("model_name").and_then(JsonValue::as_str),
        Some("Qwen/Qwen3.8-Flash-Next")
    );

    let out_ink = run_lux(&[
        "giant-plan",
        "--model",
        "inkling2-mini",
        "--vram-gb",
        "16",
        "--ram-gb",
        "64",
    ]);
    let j_ink = parse_stdout_json(&out_ink);
    assert_eq!(
        j_ink.get("model_name").and_then(JsonValue::as_str),
        Some("thinkingmachines/Inkling-2-Mini")
    );
}

#[test]
fn cli_gguf_run_cpu_mode_and_cuda_safety_guard() {
    // 1. CPU mode with --sched c3 --backing-format k8v4
    let out_cpu = run_lux(&[
        "gguf-run",
        "--device",
        "cpu",
        "--sched",
        "c3",
        "--backing-format",
        "k8v4",
        "--prompt",
        "Lux v1.0 deterministic inference test",
        "--max-new-tokens",
        "5",
    ]);
    let j_cpu = parse_stdout_json(&out_cpu);
    assert_eq!(j_cpu.get("device").and_then(JsonValue::as_str), Some("cpu"));
    assert_eq!(j_cpu.get("sched").and_then(JsonValue::as_str), Some("c3"));
    assert_eq!(
        j_cpu.get("backing_format").and_then(JsonValue::as_str),
        Some("k8v4")
    );
    assert_eq!(
        j_cpu.get("generated_tokens").and_then(JsonValue::as_u64),
        Some(5)
    );
    let ids = j_cpu
        .get("generated_ids")
        .and_then(JsonValue::as_array)
        .expect("generated_ids array");
    assert_eq!(ids.len(), 5);

    // 2. Default device (CPU) with --sched a --backing-format bf16 and an optional GGUF file
    let tmp = TempDirGuard::new("gguf_run");
    let gguf_file = tmp.path().join("dummy.gguf");
    write_sample_gguf(&gguf_file, "qwen35", &[], &["blk.0.attn_q.weight"]);
    let out_bf16 = run_lux(&[
        "gguf-run",
        "--gguf",
        gguf_file.to_str().unwrap(),
        "--sched",
        "a",
        "--backing-format",
        "bf16",
        "--prompt",
        "hello",
        "--max-new-tokens",
        "3",
    ]);
    let j_bf16 = parse_stdout_json(&out_bf16);
    assert_eq!(
        j_bf16.get("device").and_then(JsonValue::as_str),
        Some("cpu")
    );
    assert_eq!(
        j_bf16.get("gguf_architecture").and_then(JsonValue::as_str),
        Some("qwen35")
    );
    assert_eq!(
        j_bf16.get("generated_tokens").and_then(JsonValue::as_u64),
        Some(3)
    );

    // 3. Passing --device cuda WITHOUT --confirm-gpu MUST exit non-zero with safety error!
    let blocked_cuda = run_lux(&[
        "gguf-run",
        "--device",
        "cuda",
        "--prompt",
        "should be blocked",
        "--max-new-tokens",
        "2",
    ]);
    assert!(
        !blocked_cuda.status.success(),
        "gguf-run --device cuda without --confirm-gpu MUST exit non-zero"
    );
    let stderr_cuda = String::from_utf8_lossy(&blocked_cuda.stderr);
    assert!(
        stderr_cuda.contains("safety guard") && stderr_cuda.contains("--confirm-gpu"),
        "expected clear GPU safety guard message on stderr, got: {stderr_cuda}"
    );

    // 4. Passing --device cuda:0 WITHOUT --confirm-gpu MUST also exit non-zero!
    let blocked_cuda0 = run_lux(&["gguf-run", "--device", "cuda:0", "--max-new-tokens", "2"]);
    assert!(
        !blocked_cuda0.status.success(),
        "gguf-run --device cuda:0 without --confirm-gpu MUST exit non-zero"
    );

    // 5. Sched B + photon cache mode on CPU succeeds cleanly.
    let out_b = run_lux(&[
        "gguf-run",
        "--sched",
        "b",
        "--backing-format",
        "k8v4",
        "--cache-mode",
        "photon",
        "--prompt",
        "sched b check",
        "--max-new-tokens",
        "4",
    ]);
    let j_b = parse_stdout_json(&out_b);
    assert_eq!(j_b.get("sched").and_then(JsonValue::as_str), Some("b"));
    assert_eq!(
        j_b.get("cache_mode").and_then(JsonValue::as_str),
        Some("photon_semigroup")
    );
    assert_eq!(
        j_b.get("generated_tokens").and_then(JsonValue::as_u64),
        Some(4)
    );
}

#[test]
fn cli_gguf_view_single_file_and_sidecar() {
    let tmp = TempDirGuard::new("gguf_view_single");
    let single = tmp.path().join("single.gguf");
    let sidecar = tmp.path().join("single.photon-r.gguf");
    write_sample_gguf(&single, "llama", &[], &["tok.weight", "out.weight"]);

    let conv = run_lux(&[
        "gguf-convert",
        "--gguf",
        single.to_str().unwrap(),
        "--mode",
        "sidecar",
        "--out",
        sidecar.to_str().unwrap(),
    ]);
    let _ = parse_stdout_json(&conv);

    let view = run_lux(&[
        "gguf-view",
        "--gguf",
        single.to_str().unwrap(),
        "--sidecar",
        sidecar.to_str().unwrap(),
    ]);
    let j = parse_stdout_json(&view);
    assert_eq!(j.get("is_sharded").and_then(JsonValue::as_bool), Some(false));
    assert_eq!(j.get("shard_count").and_then(JsonValue::as_u64), Some(1));
    assert_eq!(j.get("tensor_count").and_then(JsonValue::as_u64), Some(2));
    assert_eq!(
        j.get("sidecar_photon_tensors").and_then(JsonValue::as_u64),
        Some(2)
    );
}

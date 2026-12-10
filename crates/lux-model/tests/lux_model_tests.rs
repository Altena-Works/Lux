use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use lux_kv::photon_semigroup::PhotonSemigroupConfig;
use lux_kv::ragged::{BackingFormat, RaggedConfig};
use lux_math::float_bits::{round_to_bf16, round_to_f16};
use lux_math::semigroup_v09::SummaryPrecision;
use lux_verified_core::state_machine::MtpErr;

use lux_model::deltanet::{
    deltanet_recurrent_step_inplace, fast_deltanet_prefill, DeltaNetDims, DeltaNetLayerState,
};
use lux_model::forward::{
    forward_transformer, KvCacheMode, LogitsMode, ModelCache, TransformerWeights,
};
use lux_model::gguf_codec::{
    parse_split_gguf_filename, read_gguf_header, read_photon_sidecar_tensors,
    read_sharded_gguf_index, resolve_gguf_shards, write_gguf_v3, write_photon_sidecar_gguf,
    GgufValue, GgufWriteTensor, GGML_TYPE_F32, GGUF_DEFAULT_ALIGNMENT,
};
use lux_model::mtp_drafter::{MtpWeights, NativeMtpDrafter};
use lux_model::profile::{
    detect_has_qk_norm_from_tensors, parse_json, profile_from_hf_config_json, ArchKind, LayerKind,
};
use lux_model::runtime::{LuxRuntime, RuntimeConfig};
use lux_model::safetensors::{
    write_safetensors, SafeDType, SafeTensorsFile, SafeWriteTensor, ShardedSafeTensorsIndex,
};
use lux_model::spec_decode::{
    argmax_first_f32, verify_greedy_draft_logits_v10, PromptLookupDrafter,
};
use lux_model::ModelError;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(tag: &str) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("lux_model_test_{tag}_{pid}_{id}"));
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

// =========================================================================
// 1. HF config.json parsing across all 5 architectures + has_qk_norm
// =========================================================================

#[test]
fn hf_config_qwen35_hybrid_nested_text_config() {
    let json = r#"{
        "_name_or_path": "Qwen/Qwen3.5-4B",
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 248320,
            "num_hidden_layers": 32,
            "hidden_size": 2560,
            "intermediate_size": 9216,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "full_attention_interval": 4,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25
            }
        }
    }"#;
    let prof = profile_from_hf_config_json(json).expect("parse Qwen3.5");
    assert_eq!(prof.arch, ArchKind::Qwen35Hybrid);
    assert_eq!(prof.num_hidden_layers, 32);
    assert_eq!(prof.head_dim, 256);
    assert_eq!(prof.rotary_dim, 64);
    assert_eq!(prof.nope_dim(), 192);
    assert_eq!(prof.gqa_group_size(), 4);
    assert!(prof.has_qk_norm);
    assert!(prof.has_gated_q);
    assert!(prof.zero_centered_rmsnorm);
    assert_eq!(prof.kv_source_layers, vec![3, 7, 11, 15, 19, 23, 27, 31]);
    assert_eq!(prof.layer_types[0], LayerKind::LinearAttention);
    assert_eq!(prof.layer_types[3], LayerKind::FullAttention);
}

#[test]
fn hf_config_qwen25_dense_and_qk_norm_detection() {
    let json_q25 = r#"{
        "_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
        "model_type": "qwen2",
        "vocab_size": 152064,
        "num_hidden_layers": 28,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 32768
    }"#;
    let prof = profile_from_hf_config_json(json_q25).expect("parse Qwen2.5");
    assert_eq!(prof.arch, ArchKind::Qwen25Dense);
    assert_eq!(prof.head_dim, 128);
    assert_eq!(prof.rotary_dim, 128);
    assert!(!prof.has_qk_norm);
    assert!(!prof.has_gated_q);
    assert!(!prof.zero_centered_rmsnorm);
    assert_eq!(prof.kv_source_layers.len(), 28);

    // Qwen3 dense detects has_qk_norm = true automatically
    let json_q3 = r#"{
        "model_type": "qwen3",
        "num_hidden_layers": 36,
        "hidden_size": 2560,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128
    }"#;
    let prof_q3 = profile_from_hf_config_json(json_q3).expect("parse Qwen3");
    assert_eq!(prof_q3.arch, ArchKind::Qwen25Dense);
    assert!(prof_q3.has_qk_norm);

    // Tensor-name based QK-norm detection
    assert!(detect_has_qk_norm_from_tensors([
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_norm.weight",
    ]));
    assert!(!detect_has_qk_norm_from_tensors([
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
    ]));
}

#[test]
fn hf_config_inkling2_loop_moe() {
    let json = r#"{
        "_name_or_path": "thinkingmachines/Inkling-2-Mini",
        "model_type": "inkling2",
        "num_hidden_layers": 24,
        "hidden_size": 2304,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "model_max_length": 1048576,
        "sliding_window_size": 1024,
        "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
        "loop_config": {
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 64,
            "is_varloop": false
        },
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1152,
        "route_scale": 8.0,
        "use_value_norm_no_gamma": true,
        "qk_l2_clip_threshold": 22.627416997969522
    }"#;
    let prof = profile_from_hf_config_json(json).expect("parse Inkling-2-Mini");
    assert_eq!(prof.arch, ArchKind::Inkling2LoopMoE);
    assert!(prof.is_looped());
    assert!(prof.is_moe());
    assert_eq!(prof.logical_num_layers(), 48);
    assert_eq!(prof.rotary_dim, 0);
    assert!(prof.has_qk_norm);
    assert!(prof.use_value_norm);
    assert_eq!(prof.kv_source_layers, vec![5, 11, 17, 23, 29, 35, 41, 47]);
    assert_eq!(prof.moe.as_ref().unwrap().num_experts, 128);
}

#[test]
fn hf_config_qwen38_flash_next() {
    let json = r#"{
        "_name_or_path": "Qwen/Qwen3.8-Flash-Next",
        "model_type": "qwen3_8_next",
        "num_hidden_layers": 48,
        "hidden_size": 2560,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000.0,
        "full_attention_interval": 4,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "hc_count": 4,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "shared_expert_intermediate_size": 640,
        "moe_intermediate_size": 640
    }"#;
    let prof = profile_from_hf_config_json(json).expect("parse Qwen3.8-FN");
    assert_eq!(prof.arch, ArchKind::Qwen38FlashNext);
    assert!(prof.has_qk_norm);
    assert_eq!(prof.rotary_dim, 64);
    assert_eq!(prof.sparse_index_topk, Some(2048));
    assert_eq!(prof.sparse_block_size, 4);
    assert_eq!(prof.hc_mult, 4);
    assert_eq!(prof.kv_source_layers.len(), 12);
    assert_eq!(prof.layer_types[3], LayerKind::QsaSparse);
    assert_eq!(prof.layer_types[0], LayerKind::LinearAttention);
    assert_eq!(prof.moe.as_ref().unwrap().num_experts, 512);
    assert_eq!(prof.moe.as_ref().unwrap().num_shared_experts, 1);
}

#[test]
fn hf_config_deepseek_mla() {
    let json = r#"{
        "_name_or_path": "deepseek-ai/DeepSeek-V3",
        "model_type": "deepseek_v3",
        "num_hidden_layers": 40,
        "hidden_size": 5120,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "factor": 16.0,
            "original_max_position_embeddings": 65536,
            "beta_fast": 32.0,
            "beta_slow": 1.0
        },
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "n_shared_experts": 1
    }"#;
    let prof = profile_from_hf_config_json(json).expect("parse DeepSeek MLA");
    assert_eq!(prof.arch, ArchKind::DeepSeekMLA);
    assert!(!prof.has_qk_norm);
    assert_eq!(prof.head_dim, 192);
    assert_eq!(prof.rotary_dim, 64);
    assert_eq!(prof.nope_dim(), 128);
    assert_eq!(prof.yarn_factor, Some(16.0));
    assert_eq!(prof.yarn_original_max_pos, Some(65536));
    assert_eq!(prof.layer_types[0], LayerKind::MlaSparse);
    assert!(prof.rope_spec().is_ok());
}

#[test]
fn json_parser_escapes_unicode_and_errors() {
    let v = parse_json(r#"{"s": "a\"b\\c\n\u0041\uD83D\uDE00", "n": -1.25e-2, "ok": true, "z": null}"#)
        .expect("valid json");
    assert_eq!(v.get("s").unwrap().as_str().unwrap(), "a\"b\\c\nA😀");
    assert!((v.get("n").unwrap().as_f64().unwrap() - (-0.0125)).abs() < 1e-12);
    assert_eq!(v.get("ok").unwrap().as_bool(), Some(true));
    assert!(parse_json("{bad}").is_err());
    assert!(parse_json("123 trailing").is_err());
}

// =========================================================================
// 2. GGUF v3 single-file, 3-shard roundtrip, missing shard, sidecar guard
// =========================================================================

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn gguf_v3_single_file_roundtrip_and_skipped_array() {
    let dir = fresh_temp_dir("gguf_single");
    let path = dir.join("tiny.gguf");

    let mut meta = BTreeMap::new();
    meta.insert("general.architecture".into(), GgufValue::String("qwen2".into()));
    meta.insert("general.alignment".into(), GgufValue::Uint64(32));
    meta.insert("qwen2.block_count".into(), GgufValue::Uint32(4));
    meta.insert("qwen2.rope.freq_base".into(), GgufValue::Float32(1_000_000.0));
    meta.insert("flag.bool".into(), GgufValue::Bool(true));
    meta.insert("neg.i64".into(), GgufValue::Int64(-42));
    meta.insert(
        "small.arr".into(),
        GgufValue::Array(vec![GgufValue::Int32(1), GgufValue::Int32(2), GgufValue::Int32(3)]),
    );
    // Large array (> 2048) tests fast header skip path
    let big_arr: Vec<GgufValue> = (0..2100).map(GgufValue::Uint32).collect();
    meta.insert("tokenizer.ggml.token_type".into(), GgufValue::Array(big_arr));

    let t0_vals = vec![1.0f32, -2.5, 3.25, 0.125, 4.0, -0.5];
    let t1_vals = vec![7.5f32, 8.25, -9.0];
    let b0 = f32_slice_to_le_bytes(&t0_vals);
    let b1 = f32_slice_to_le_bytes(&t1_vals);
    let tensors = [
        GgufWriteTensor {
            name: "blk.0.attn_q.weight",
            ggml_dims: &[3, 2],
            ggml_type: GGML_TYPE_F32,
            raw_bytes: &b0,
        },
        GgufWriteTensor {
            name: "output_norm.weight",
            ggml_dims: &[3],
            ggml_type: GGML_TYPE_F32,
            raw_bytes: &b1,
        },
    ];

    write_gguf_v3(&path, &meta, &tensors, GGUF_DEFAULT_ALIGNMENT).expect("write gguf");
    let hdr = read_gguf_header(&path, true).expect("read gguf header");
    assert_eq!(hdr.version, 3);
    assert_eq!(hdr.architecture(), "qwen2");
    assert_eq!(hdr.tensor_count, 2);
    assert_eq!(hdr.data_offset % 32, 0);
    assert!(matches!(
        hdr.metadata.get("tokenizer.ggml.token_type"),
        Some(GgufValue::SkippedArray { count: 2100, .. })
    ));

    let raw0 = hdr.read_tensor_raw("blk.0.attn_q.weight", b0.len()).unwrap();
    let raw1 = hdr.read_tensor_raw("output_norm.weight", b1.len()).unwrap();
    assert_eq!(raw0, b0);
    assert_eq!(raw1, b1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn gguf_v3_three_shard_roundtrip_and_missing_shard_detection() {
    let dir = fresh_temp_dir("gguf_3shard");
    assert_eq!(
        parse_split_gguf_filename("DeepSeek-V4-00002-of-00003.gguf"),
        Some(("DeepSeek-V4".into(), 2, 3))
    );

    let shard_paths = [
        dir.join("mini-00001-of-00003.gguf"),
        dir.join("mini-00002-of-00003.gguf"),
        dir.join("mini-00003-of-00003.gguf"),
    ];
    let payloads = [
        f32_slice_to_le_bytes(&[1.0, 2.0, 3.0, 4.0]),
        f32_slice_to_le_bytes(&[5.0, 6.0, 7.0, 8.0]),
        f32_slice_to_le_bytes(&[9.0, 10.0, 11.0, 12.0]),
    ];
    let tnames = ["blk.0.w", "blk.1.w", "blk.2.w"];

    for i in 0..3 {
        let mut meta = BTreeMap::new();
        meta.insert("general.architecture".into(), GgufValue::String("qwen35".into()));
        meta.insert("split.no".into(), GgufValue::Uint32(i as u32));
        meta.insert("split.count".into(), GgufValue::Uint32(3));
        meta.insert("split.tensors.count".into(), GgufValue::Uint32(3));
        let t = [GgufWriteTensor {
            name: tnames[i],
            ggml_dims: &[4],
            ggml_type: GGML_TYPE_F32,
            raw_bytes: &payloads[i],
        }];
        write_gguf_v3(&shard_paths[i], &meta, &t, 32).expect("write shard");
    }

    // Passing shard 3 or directory both normalize primary to shard 1
    let idx_from_s3 = read_sharded_gguf_index(&shard_paths[2], true, true).expect("index from s3");
    assert!(idx_from_s3.is_sharded());
    assert!(idx_from_s3.complete());
    assert_eq!(idx_from_s3.primary_path, shard_paths[0]);
    assert_eq!(idx_from_s3.total_tensors, 3);
    for i in 0..3 {
        let got = idx_from_s3.read_tensor_raw(tnames[i], 16).expect("read shard tensor");
        assert_eq!(got, payloads[i]);
    }

    let idx_from_dir = read_sharded_gguf_index(&dir, true, true).expect("index from dir");
    assert_eq!(idx_from_dir.primary_path, shard_paths[0]);
    assert!(idx_from_dir.complete());

    // Delete shard 2 -> missing-shard detection
    fs::remove_file(&shard_paths[1]).expect("remove shard 2");
    let resolved_partial = resolve_gguf_shards(&shard_paths[0], false).expect("partial resolve");
    assert_eq!(resolved_partial.missing_indices, vec![1]);
    assert_eq!(resolved_partial.shards.len(), 2);

    let err = resolve_gguf_shards(&shard_paths[0], true).unwrap_err();
    assert!(matches!(
        err,
        ModelError::MissingShard {
            split_count: 3,
            ref missing_indices
        } if missing_indices == &[1]
    ));
    let idx_partial = read_sharded_gguf_index(&shard_paths[0], true, false).unwrap();
    assert!(!idx_partial.complete());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn gguf_sidecar_write_and_force_fresh_guard() {
    let dir = fresh_temp_dir("gguf_sidecar");
    let sidecar = dir.join("model.photon-r.gguf");

    let mut meta = BTreeMap::new();
    meta.insert("photon_r.base_arch".into(), GgufValue::String("qwen35".into()));
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "photon.layer.3.mu_k".to_string(),
        (vec![2, 4], vec![0.1, 0.2, 0.3, 0.4, -0.5, -0.6, -0.7, -0.8]),
    );

    // First write succeeds with force_fresh = false
    write_photon_sidecar_gguf(&sidecar, &meta, &tensors, 32, false).expect("initial sidecar write");
    let (hdr, loaded) = read_photon_sidecar_tensors(&sidecar).expect("read sidecar");
    assert!(hdr.has_embedded_photon());
    assert_eq!(hdr.architecture(), "photon_r_adapter");
    assert_eq!(loaded, tensors);

    // Second write with force_fresh = false is blocked
    let err = write_photon_sidecar_gguf(&sidecar, &meta, &tensors, 32, false).unwrap_err();
    assert!(matches!(err, ModelError::ExistingSidecar(_)));

    // Overwrite with force_fresh = true succeeds with updated values
    tensors.insert(
        "photon.layer.3.mu_k".to_string(),
        (vec![2, 4], vec![9.0; 8]),
    );
    write_photon_sidecar_gguf(&sidecar, &meta, &tensors, 32, true).expect("force_fresh overwrite");
    let (_, reloaded) = read_photon_sidecar_tensors(&sidecar).unwrap();
    assert_eq!(reloaded["photon.layer.3.mu_k"].1, vec![9.0; 8]);

    let _ = fs::remove_dir_all(&dir);
}

// =========================================================================
// 3. Safetensors BF16/F16/F32 roundtrip + sharded index.json
// =========================================================================

#[test]
fn safetensors_bf16_f16_f32_and_sharded_index_roundtrip() {
    let dir = fresh_temp_dir("safetensors");
    let s1 = dir.join("model-00001-of-00002.safetensors");
    let s2 = dir.join("model-00002-of-00002.safetensors");

    let f32_data = vec![1.25f32, -3.5, 0.0, 42.125, -0.0625, 17.75];
    let bf16_data = vec![0.333_333_34f32, -1.75, 128.5, 0.003_906_25];
    let f16_data = vec![0.5f32, -2.25, 2.75, 0.000_122_070_31];

    let mut meta = BTreeMap::new();
    meta.insert("format".into(), "pt".into());
    write_safetensors(
        &s1,
        &[
            SafeWriteTensor {
                name: "w_f32",
                dtype: SafeDType::F32,
                shape: &[2, 3],
                data_f32: &f32_data,
            },
            SafeWriteTensor {
                name: "w_bf16",
                dtype: SafeDType::BF16,
                shape: &[4],
                data_f32: &bf16_data,
            },
        ],
        Some(&meta),
    )
    .expect("write shard 1");
    write_safetensors(
        &s2,
        &[SafeWriteTensor {
            name: "w_f16",
            dtype: SafeDType::F16,
            shape: &[2, 2],
            data_f32: &f16_data,
        }],
        None,
    )
    .expect("write shard 2");

    // Direct single-file check
    let sf1 = SafeTensorsFile::open(&s1).expect("open s1");
    assert_eq!(sf1.metadata.get("format").map(String::as_str), Some("pt"));
    let (sh_f32, got_f32) = sf1.read_tensor_f32("w_f32").unwrap();
    assert_eq!(sh_f32, vec![2, 3]);
    assert_eq!(got_f32, f32_data);

    let (sh_bf16, got_bf16) = sf1.read_tensor_f32("w_bf16").unwrap();
    assert_eq!(sh_bf16, vec![4]);
    for (g, &orig) in got_bf16.iter().zip(bf16_data.iter()) {
        assert_eq!(g.to_bits(), round_to_bf16(orig).to_bits());
    }

    // Sharded index.json check
    let index_json = r#"{
        "metadata": {"total_size": 100},
        "weight_map": {
            "w_f32": "model-00001-of-00002.safetensors",
            "w_bf16": "model-00001-of-00002.safetensors",
            "w_f16": "model-00002-of-00002.safetensors"
        }
    }"#;
    fs::write(dir.join("model.safetensors.index.json"), index_json).unwrap();
    let idx = ShardedSafeTensorsIndex::open_dir(&dir).expect("open sharded safetensors");
    assert!(idx.contains_tensor("w_f32"));
    assert!(idx.contains_tensor("w_bf16"));
    assert!(idx.contains_tensor("w_f16"));
    let (sh_f16, got_f16) = idx.read_tensor_f32("w_f16").unwrap();
    assert_eq!(sh_f16, vec![2, 2]);
    for (g, &orig) in got_f16.iter().zip(f16_data.iter()) {
        assert_eq!(g.to_bits(), round_to_f16(orig).to_bits());
    }

    let _ = fs::remove_dir_all(&dir);
}

// =========================================================================
// 4. DeltaNet Batched-TRSM prefill vs recurrent parity & O(1) ring rollback
// =========================================================================

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed ^ 0xA5A5_5A5A_1234_5678;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

#[test]
fn fast_deltanet_prefill_matches_recurrent_step_by_step_below_1e5() {
    // Non-multiple of chunk_size (seq_len=19, chunk_size=8), GQA rep (H_k=2, H_v=4), non-zero init state
    let dims = DeltaNetDims {
        batch_size: 2,
        num_k_heads: 2,
        num_v_heads: 4,
        k_head_dim: 8,
        v_head_dim: 6,
    };
    let seq_len = 19usize;
    let q = det_vec(dims.batch_size * seq_len * dims.num_k_heads * dims.k_head_dim, 11, 0.8);
    let k = det_vec(dims.batch_size * seq_len * dims.num_k_heads * dims.k_head_dim, 22, 0.8);
    let v = det_vec(dims.batch_size * seq_len * dims.num_v_heads * dims.v_head_dim, 33, 0.8);
    // Negative log-decay g in [-0.6, -0.05] and beta in [0.1, 0.9]
    let g: Vec<f32> = det_vec(dims.batch_size * seq_len * dims.num_v_heads, 44, 0.25)
        .into_iter()
        .map(|x| -0.3 - x.abs())
        .collect();
    let beta: Vec<f32> = det_vec(dims.batch_size * seq_len * dims.num_v_heads, 55, 0.4)
        .into_iter()
        .map(|x| 0.5 + x)
        .collect();
    let init_s = det_vec(dims.state_len(), 66, 0.2);

    for &use_l2 in &[false, true] {
        let (out_chunk, state_chunk) = fast_deltanet_prefill(
            &q,
            &k,
            &v,
            &g,
            &beta,
            dims,
            seq_len,
            8,
            Some(&init_s),
            use_l2,
        )
        .expect("chunk prefill");

        let mut state_rec = init_s.clone();
        let out_rec = deltanet_recurrent_step_inplace(
            &q,
            &k,
            &v,
            &g,
            &beta,
            dims,
            seq_len,
            &mut state_rec,
            use_l2,
            None,
        )
        .expect("recurrent step");

        let max_out_diff = out_chunk
            .iter()
            .zip(out_rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_state_diff = state_chunk
            .iter()
            .zip(state_rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(
            max_out_diff < 1e-5,
            "use_l2={use_l2}: max_out_diff={max_out_diff}"
        );
        assert!(
            max_state_diff < 1e-5,
            "use_l2={use_l2}: max_state_diff={max_state_diff}"
        );
    }
}

#[test]
fn deltanet_ring_buffer_rollback_is_exact_zero_diff() {
    let dims = DeltaNetDims {
        batch_size: 1,
        num_k_heads: 2,
        num_v_heads: 4,
        k_head_dim: 8,
        v_head_dim: 8,
    };
    let conv_dim = 12;
    let conv_k = 4;
    let k_steps = 5usize; // verify 5 tokens -> ring saves steps 0, 1, 2, 3

    let q = det_vec(k_steps * dims.num_k_heads * dims.k_head_dim, 101, 0.7);
    let k = det_vec(k_steps * dims.num_k_heads * dims.k_head_dim, 102, 0.7);
    let v = det_vec(k_steps * dims.num_v_heads * dims.v_head_dim, 103, 0.7);
    let g: Vec<f32> = det_vec(k_steps * dims.num_v_heads, 104, 0.2)
        .into_iter()
        .map(|x| -0.2 - x.abs())
        .collect();
    let beta: Vec<f32> = det_vec(k_steps * dims.num_v_heads, 105, 0.3)
        .into_iter()
        .map(|x| 0.5 + x)
        .collect();
    let conv_in = det_vec(k_steps * conv_dim, 106, 0.6);
    let conv_w = det_vec(conv_dim * conv_k, 107, 0.3);

    let mut base = DeltaNetLayerState::new(dims, conv_dim, conv_k, k_steps - 1).unwrap();
    base.recurrent_state = det_vec(dims.state_len(), 108, 0.25);
    base.conv_state = det_vec(conv_dim * conv_k, 109, 0.25);
    let init_snap = base.snapshot();

    // Run full 5-step verify with ring recording
    let _ = base
        .apply_causal_conv1d_silu(&conv_in, k_steps, &conv_w, true)
        .unwrap();
    let _ = base
        .step_recurrent(&q, &k, &v, &g, &beta, k_steps, true, true)
        .unwrap();

    // Verify rollback to every intermediate step `0..k_steps-1` matches exact prefix run to 0.0
    for target_step in 0..(k_steps - 1) {
        let mut rolled = base.clone();
        rolled.restore_from_ring(target_step).unwrap();

        let prefix_len = target_step + 1;
        let mut ref_st = DeltaNetLayerState::new(dims, conv_dim, conv_k, 0).unwrap();
        ref_st.restore_snapshot(&init_snap).unwrap();
        let _ = ref_st
            .apply_causal_conv1d_silu(&conv_in[..prefix_len * conv_dim], prefix_len, &conv_w, false)
            .unwrap();
        let _ = ref_st
            .step_recurrent(
                &q[..prefix_len * dims.num_k_heads * dims.k_head_dim],
                &k[..prefix_len * dims.num_k_heads * dims.k_head_dim],
                &v[..prefix_len * dims.num_v_heads * dims.v_head_dim],
                &g[..prefix_len * dims.num_v_heads],
                &beta[..prefix_len * dims.num_v_heads],
                prefix_len,
                true,
                false,
            )
            .unwrap();

        let rec_diff = rolled
            .recurrent_state
            .iter()
            .zip(ref_st.recurrent_state.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let conv_diff = rolled
            .conv_state
            .iter()
            .zip(ref_st.conv_state.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(rec_diff, 0.0, "step {target_step} recurrent rollback drift");
        assert_eq!(conv_diff, 0.0, "step {target_step} conv rollback drift");
    }
}

// =========================================================================
// 5. NativeMtpDrafter + PromptLookupDrafter + greedy verify
// =========================================================================

#[test]
fn mtp_drafter_state_machine_commit_step0_and_exact_rollback() {
    let model = TransformerWeights::synthetic_qwen35_hybrid(32, 4, 16, 32, 4, 2, 8, 4, 707);
    let mtp_w = MtpWeights::synthetic(&model.profile, 808);
    let mut drafter = NativeMtpDrafter::new_v10(mtp_w, &model.profile, 12).unwrap();
    assert!(drafter.check_invariant());
    assert_eq!(drafter.kv_len(), 0);

    // k == 0 must be rejected under fixes_fixed() (`v09_mtp_zero_commit`)
    let h0 = vec![0.1f32; model.profile.hidden_size];
    let zero_err = drafter
        .propose_k_tokens(1, &h0, 0, 0, true, &model.embed_tokens, &model.lm_head)
        .unwrap_err();
    assert!(matches!(zero_err, ModelError::Mtp(MtpErr::ZeroK)));
    assert_eq!(drafter.kv_len(), 0);
    assert!(drafter.check_invariant());

    // Ingest 3 accepted tokens
    let h3 = det_vec(3 * model.profile.hidden_size, 909, 0.3);
    let out3 = drafter
        .ingest_accepted(&[1, 2, 3], &h3, 0, &model.embed_tokens)
        .unwrap();
    assert_eq!(out3.len(), 3 * model.profile.hidden_size);
    assert_eq!(drafter.kv_len(), 3);
    assert!(drafter.check_invariant());

    // Propose k=4 with commit_step0=false -> kv_len stays 3 and speculative slots 3..7 are masked
    let d_no_commit = drafter
        .propose_k_tokens(4, &h0, 3, 4, false, &model.embed_tokens, &model.lm_head)
        .unwrap();
    assert_eq!(d_no_commit.len(), 4);
    assert_eq!(drafter.kv_len(), 3);
    assert!(drafter.check_invariant());

    // Repeating same call with commit_step0=true produces IDENTICAL drafts and advances kv_len to 4
    let d_commit = drafter
        .propose_k_tokens(4, &h0, 3, 4, true, &model.embed_tokens, &model.lm_head)
        .unwrap();
    assert_eq!(d_commit, d_no_commit);
    assert_eq!(drafter.kv_len(), 4);
    assert!(drafter.check_invariant());

    // Exceeding kv_cap (4 + 9 > 12) returns MtpErr::ValueError without mutating state
    let cap_err = drafter
        .propose_k_tokens(5, &h0, 4, 9, false, &model.embed_tokens, &model.lm_head)
        .unwrap_err();
    assert!(matches!(cap_err, ModelError::Mtp(MtpErr::ValueError)));
    assert_eq!(drafter.kv_len(), 4);
    assert!(drafter.check_invariant());

    drafter.reset();
    assert_eq!(drafter.kv_len(), 0);
    assert!(drafter.check_invariant());
}

#[test]
fn pld_and_greedy_verify_with_eos_truncation() {
    // Corpus contains two occurrences of [10, 20]; PLD must prefer the most recent occurrence
    let corpus = [10, 20, 30, 31, 99, 10, 20, 40, 41, 42];
    let pld = PromptLookupDrafter::new(&corpus, 5, 1, 3).unwrap();
    let (draft, matched_n) = pld.propose_with_confidence(&[7, 10, 20], None);
    assert_eq!(matched_n, 2);
    assert_eq!(draft, vec![40, 41, 42]);

    // Verify greedy: 2 accepted + mismatch -> emits [d0, d1, corrected]
    let vocab = 8usize;
    let mut logits = vec![-1.0f32; 4 * vocab];
    logits[2] = 5.0; // pred[0] = 2 == draft[0]
    logits[vocab + 5] = 5.0; // pred[1] = 5 == draft[1]
    logits[2 * vocab + 7] = 5.0; // pred[2] = 7 != draft[2]=6
    logits[3 * vocab + 1] = 5.0;
    let (emitted, acc) = verify_greedy_draft_logits_v10(&[2, 5, 6], &logits, vocab, None).unwrap();
    assert_eq!(acc, 2);
    assert_eq!(emitted, vec![2, 5, 7]);

    // EOS at pred[1] truncates immediately and sets accepted = 1 under fixes_fixed()
    let (emitted_eos, acc_eos) =
        verify_greedy_draft_logits_v10(&[2, 5, 6], &logits, vocab, Some(5)).unwrap();
    assert_eq!(acc_eos, 1);
    assert_eq!(emitted_eos, vec![2, 5]);
}

// =========================================================================
// 6. End-to-end miniature Transformer tests (Qwen2.5 Dense & Qwen3.5 Hybrid)
// =========================================================================

fn assert_bounded_lm_head_and_causality(weights: &TransformerWeights, mode: KvCacheMode) {
    let prompt = [1u32, 5, 9, 2, 7, 3, 8, 4, 6];
    let positions: Vec<u64> = (0..prompt.len() as u64).collect();
    let vocab = weights.profile.vocab_size;

    // A. Full logits (`LogitsMode::All`) vs bounded prefill (`Skip` + `LastOnly`)
    let mut cache_full = ModelCache::new(weights, &mode, None, 0, false).unwrap();
    let out_full = forward_transformer(
        weights,
        &mut cache_full,
        &prompt,
        &positions,
        LogitsMode::All,
        false,
        false,
        false,
    )
    .unwrap();
    let full_logits = out_full.logits.as_ref().unwrap();
    let last_full = &full_logits[(prompt.len() - 1) * vocab..prompt.len() * vocab];

    let mut cache_chunked = ModelCache::new(weights, &mode, None, 0, false).unwrap();
    let out_c1 = forward_transformer(
        weights,
        &mut cache_chunked,
        &prompt[..5],
        &positions[..5],
        LogitsMode::Skip,
        false,
        false,
        false,
    )
    .unwrap();
    assert!(out_c1.logits.is_none());
    assert_eq!(out_c1.logits_rows, 0);

    let out_c2 = forward_transformer(
        weights,
        &mut cache_chunked,
        &prompt[5..],
        &positions[5..],
        LogitsMode::LastOnly,
        false,
        false,
        false,
    )
    .unwrap();
    assert_eq!(out_c2.logits_rows, 1);
    let last_bounded = out_c2.logits.as_ref().unwrap();
    assert_eq!(last_bounded.len(), vocab);

    assert_eq!(
        argmax_first_f32(last_full),
        argmax_first_f32(last_bounded),
        "bounded lm_head top-1 must match full logits top-1"
    );
    let max_logit_diff = last_full
        .iter()
        .zip(last_bounded.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_logit_diff < 1e-4,
        "chunked bounded prefill max_logit_diff={max_logit_diff}"
    );

    // B. Strict causality: mutating future token at index 6 produces EXACT 0.0 diff on prefix 0..6
    let mut mutated = prompt;
    mutated[6] = (mutated[6] + 13) % (vocab as u32);
    let mut cache_mut = ModelCache::new(weights, &mode, None, 0, false).unwrap();
    let out_mut = forward_transformer(
        weights,
        &mut cache_mut,
        &mutated,
        &positions,
        LogitsMode::All,
        false,
        false,
        false,
    )
    .unwrap();
    let mut_logits = out_mut.logits.as_ref().unwrap();
    let prefix_diff = full_logits[..6 * vocab]
        .iter()
        .zip(mut_logits[..6 * vocab].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        prefix_diff, 0.0,
        "future token mutation leaked into prefix logits (diff={prefix_diff})"
    );
}

#[test]
fn qwen25_dense_bounded_lm_head_and_causality_both_caches() {
    let weights = TransformerWeights::synthetic_qwen25_dense(24, 2, 16, 32, 4, 2, 8, 1234);

    let ps_cfg = PhotonSemigroupConfig {
        block_size: 4,
        sink_tokens: 2,
        recent_window: 4,
        summary_precision: SummaryPrecision::F32,
        ..PhotonSemigroupConfig::default()
    };
    assert_bounded_lm_head_and_causality(&weights, KvCacheMode::PhotonSemigroup(Box::new(ps_cfg)));

    let rag_cfg = RaggedConfig {
        block_size: 4,
        sink_tokens: 2,
        recent_window_tokens: 4,
        backing_format: BackingFormat::Bf16,
        ..RaggedConfig::default()
    };
    assert_bounded_lm_head_and_causality(&weights, KvCacheMode::Ragged(rag_cfg));
}

#[test]
fn qwen35_hybrid_bounded_lm_head_and_causality_both_caches() {
    let weights = TransformerWeights::synthetic_qwen35_hybrid(24, 4, 16, 32, 4, 2, 8, 4, 5678);

    let ps_cfg = PhotonSemigroupConfig {
        block_size: 4,
        sink_tokens: 2,
        recent_window: 4,
        summary_precision: SummaryPrecision::F32,
        ..PhotonSemigroupConfig::default()
    };
    assert_bounded_lm_head_and_causality(&weights, KvCacheMode::PhotonSemigroup(Box::new(ps_cfg)));

    let rag_cfg = RaggedConfig {
        block_size: 4,
        sink_tokens: 2,
        recent_window_tokens: 4,
        backing_format: BackingFormat::Bf16,
        ..RaggedConfig::default()
    };
    assert_bounded_lm_head_and_causality(&weights, KvCacheMode::Ragged(rag_cfg));
}

#[test]
fn qwen25_dense_greedy_vs_speculative_pld_exact_match_both_caches() {
    let weights = TransformerWeights::synthetic_qwen25_dense(20, 2, 16, 32, 4, 2, 8, 2025);
    // Repeated prompt motifs so PLD proposes multi-token drafts (triggering both accepts & rollbacks)
    let prompt = [1u32, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2];

    // 1. PhotonSemigroup cache mode
    let mut ps_rt_cfg = RuntimeConfig::photon_semigroup(PhotonSemigroupConfig {
        block_size: 4,
        sink_tokens: 2,
        recent_window: 8,
        summary_precision: SummaryPrecision::F32,
        ..PhotonSemigroupConfig::default()
    });
    ps_rt_cfg.prefill_chunk_size = 5;
    ps_rt_cfg.speculative_draft_k = 3;
    let rt_ps = LuxRuntime::new(weights.clone(), ps_rt_cfg);
    let greedy_ps = rt_ps.generate_greedy(&prompt, 10).unwrap();
    let spec_ps = rt_ps.generate_speculative_pld(&prompt, 10).unwrap();
    assert_eq!(greedy_ps.prefill_chunks, 3);
    assert_eq!(
        greedy_ps.generated_tokens, spec_ps.generated_tokens,
        "Qwen2.5 Dense PhotonSemigroup greedy vs speculative PLD mismatch"
    );
    assert_eq!(greedy_ps.full_sequence, spec_ps.full_sequence);

    // 2. Ragged cache mode
    let mut rag_rt_cfg = RuntimeConfig::ragged(RaggedConfig {
        block_size: 4,
        sink_tokens: 2,
        recent_window_tokens: 8,
        backing_format: BackingFormat::Bf16,
        ..RaggedConfig::default()
    });
    rag_rt_cfg.prefill_chunk_size = 5;
    rag_rt_cfg.speculative_draft_k = 3;
    let rt_rag = LuxRuntime::new(weights, rag_rt_cfg);
    let greedy_rag = rt_rag.generate_greedy(&prompt, 10).unwrap();
    let spec_rag = rt_rag.generate_speculative_pld(&prompt, 10).unwrap();
    assert_eq!(
        greedy_rag.generated_tokens, spec_rag.generated_tokens,
        "Qwen2.5 Dense Ragged greedy vs speculative PLD mismatch"
    );
}

#[test]
fn qwen35_hybrid_greedy_vs_speculative_pld_and_mtp_exact_match() {
    let weights = TransformerWeights::synthetic_qwen35_hybrid(20, 4, 16, 32, 4, 2, 8, 4, 3035);
    let prompt = [2u32, 4, 6, 8, 2, 4, 6, 8, 2, 4];

    // 1. PhotonSemigroup mode: Greedy vs PLD Speculative vs Native MTP Speculative
    let mut ps_rt_cfg = RuntimeConfig::photon_semigroup(PhotonSemigroupConfig {
        block_size: 4,
        sink_tokens: 2,
        recent_window: 8,
        summary_precision: SummaryPrecision::F32,
        ..PhotonSemigroupConfig::default()
    });
    ps_rt_cfg.prefill_chunk_size = 4;
    ps_rt_cfg.speculative_draft_k = 3;

    let mtp_w = MtpWeights::synthetic(&weights.profile, 4045);
    let mtp_drafter = NativeMtpDrafter::new_v10(mtp_w, &weights.profile, 64).unwrap();
    let mut rt_ps = LuxRuntime::new(weights.clone(), ps_rt_cfg).with_mtp_drafter(mtp_drafter);

    let greedy_ps = rt_ps.generate_greedy(&prompt, 10).unwrap();
    let spec_pld_ps = rt_ps.generate_speculative_pld(&prompt, 10).unwrap();
    let spec_mtp_ps = rt_ps.generate_speculative_mtp(&prompt, 10).unwrap();

    assert_eq!(greedy_ps.generated_tokens.len(), 10);
    assert_eq!(
        greedy_ps.generated_tokens, spec_pld_ps.generated_tokens,
        "Qwen3.5 Hybrid PhotonSemigroup greedy vs PLD mismatch"
    );
    assert_eq!(
        greedy_ps.generated_tokens, spec_mtp_ps.generated_tokens,
        "Qwen3.5 Hybrid PhotonSemigroup greedy vs MTP mismatch"
    );
    assert!(spec_mtp_ps.spec_stats.as_ref().unwrap().total_verify_passes > 0);

    // 2. Ragged mode: Greedy vs PLD Speculative
    let mut rag_rt_cfg = RuntimeConfig::ragged(RaggedConfig {
        block_size: 4,
        sink_tokens: 2,
        recent_window_tokens: 8,
        backing_format: BackingFormat::Bf16,
        ..RaggedConfig::default()
    });
    rag_rt_cfg.prefill_chunk_size = 4;
    rag_rt_cfg.speculative_draft_k = 3;
    let rt_rag = LuxRuntime::new(weights, rag_rt_cfg);
    let greedy_rag = rt_rag.generate_greedy(&prompt, 10).unwrap();
    let spec_rag = rt_rag.generate_speculative_pld(&prompt, 10).unwrap();
    assert_eq!(
        greedy_rag.generated_tokens, spec_rag.generated_tokens,
        "Qwen3.5 Hybrid Ragged greedy vs PLD mismatch"
    );
}

#[test]
fn gguf_v2_header_roundtrip() {
    use std::io::Write;

    let dir = fresh_temp_dir("gguf_v2");
    let path = dir.join("legacy_v2.gguf");
    let mut f = fs::File::create(&path).unwrap();
    f.write_all(b"GGUF").unwrap();
    f.write_all(&2u32.to_le_bytes()).unwrap(); // version = 2
    f.write_all(&0u64.to_le_bytes()).unwrap(); // tensor_count = 0
    f.write_all(&1u64.to_le_bytes()).unwrap(); // kv_count = 1
    let key = b"general.architecture";
    f.write_all(&(key.len() as u64).to_le_bytes()).unwrap();
    f.write_all(key).unwrap();
    f.write_all(&8u32.to_le_bytes()).unwrap(); // GGUF_TYPE_STRING
    let val = b"llama";
    f.write_all(&(val.len() as u64).to_le_bytes()).unwrap();
    f.write_all(val).unwrap();
    f.flush().unwrap();

    let hdr = read_gguf_header(&path, true).expect("read gguf v2");
    assert_eq!(hdr.version, 2);
    assert_eq!(hdr.architecture(), "llama");
    assert_eq!(hdr.tensor_count, 0);
    assert_eq!(hdr.data_offset % 32, 0);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mtp_weights_load_from_sharded_safetensors_and_draft() {
    let dir = fresh_temp_dir("mtp_safetensors");
    let model = TransformerWeights::synthetic_qwen35_hybrid(16, 4, 8, 16, 2, 1, 4, 2, 7777);
    let mtp_w = MtpWeights::synthetic(&model.profile, 8888);

    let p = &model.profile;
    let h = p.hidden_size;
    let inter = p.intermediate_size;
    let d = p.head_dim;
    let nq = p.num_attention_heads;
    let nkv = p.num_key_value_heads;

    let tensors = [
        SafeWriteTensor {
            name: "mtp.pre_fc_norm_embedding.weight",
            dtype: SafeDType::F32,
            shape: &[h],
            data_f32: &mtp_w.w_pre_emb,
        },
        SafeWriteTensor {
            name: "mtp.pre_fc_norm_hidden.weight",
            dtype: SafeDType::F32,
            shape: &[h],
            data_f32: &mtp_w.w_pre_hid,
        },
        SafeWriteTensor {
            name: "mtp.fc.weight",
            dtype: SafeDType::F32,
            shape: &[h, 2 * h],
            data_f32: &mtp_w.w_fc.weight,
        },
        SafeWriteTensor {
            name: "mtp.layers.0.input_layernorm.weight",
            dtype: SafeDType::F32,
            shape: &[h],
            data_f32: &mtp_w.w_in_ln,
        },
        SafeWriteTensor {
            name: "mtp.layers.0.post_attention_layernorm.weight",
            dtype: SafeDType::F32,
            shape: &[h],
            data_f32: &mtp_w.w_post_ln,
        },
        SafeWriteTensor {
            name: "mtp.layers.0.self_attn.q_proj.weight",
            dtype: SafeDType::F32,
            shape: &[2 * nq * d, h],
            data_f32: &mtp_w.attn.q_proj.weight,
        },
        SafeWriteTensor {
            name: "mtp.layers.0.self_attn.k_proj.weight",
            dtype: SafeDType::F32,
            shape: &[nkv * d, h],
            data_f32: &mtp_w.attn.k_proj.weight,
        },
        SafeWriteTensor {
            name: "mtp.layers.0.self_attn.v_proj.weight",
            dtype: SafeDType::F32,
            shape: &[nkv * d, h],
            data_f32: &mtp_w.attn.v_proj.weight,
        },
        SafeWriteTensor {
            name: "mtp.layers.0.self_attn.o_proj.weight",
            dtype: SafeDType::F32,
            shape: &[h, nq * d],
            data_f32: &mtp_w.attn.o_proj.weight,
        },
        SafeWriteTensor {
            name: "mtp.layers.0.self_attn.q_norm.weight",
            dtype: SafeDType::F32,
            shape: &[d],
            data_f32: mtp_w.attn.q_norm.as_deref().unwrap(),
        },
        SafeWriteTensor {
            name: "mtp.layers.0.self_attn.k_norm.weight",
            dtype: SafeDType::F32,
            shape: &[d],
            data_f32: mtp_w.attn.k_norm.as_deref().unwrap(),
        },
        SafeWriteTensor {
            name: "mtp.layers.0.mlp.gate_proj.weight",
            dtype: SafeDType::F32,
            shape: &[inter, h],
            data_f32: &mtp_w.mlp.gate_proj.weight,
        },
        SafeWriteTensor {
            name: "mtp.layers.0.mlp.up_proj.weight",
            dtype: SafeDType::F32,
            shape: &[inter, h],
            data_f32: &mtp_w.mlp.up_proj.weight,
        },
        SafeWriteTensor {
            name: "mtp.layers.0.mlp.down_proj.weight",
            dtype: SafeDType::F32,
            shape: &[h, inter],
            data_f32: &mtp_w.mlp.down_proj.weight,
        },
        SafeWriteTensor {
            name: "mtp.norm.weight",
            dtype: SafeDType::F32,
            shape: &[h],
            data_f32: &mtp_w.w_norm,
        },
    ];

    write_safetensors(&dir.join("model.safetensors"), &tensors, None).unwrap();
    let idx = ShardedSafeTensorsIndex::open_dir(&dir).unwrap();
    let loaded = MtpWeights::from_safetensors(&idx, p).unwrap();

    let mut d_orig = NativeMtpDrafter::new_v10(mtp_w, p, 16).unwrap();
    let mut d_loaded = NativeMtpDrafter::new_v10(loaded, p, 16).unwrap();
    let hidden = det_vec(h, 9999, 0.25);
    let out_orig = d_orig
        .propose_k_tokens(3, &hidden, 0, 3, true, &model.embed_tokens, &model.lm_head)
        .unwrap();
    let out_loaded = d_loaded
        .propose_k_tokens(3, &hidden, 0, 3, true, &model.embed_tokens, &model.lm_head)
        .unwrap();
    assert_eq!(out_orig, out_loaded);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn runtime_eos_early_stop_matches_between_greedy_and_speculative() {
    let weights = TransformerWeights::synthetic_qwen35_hybrid(20, 4, 16, 32, 4, 2, 8, 4, 3035);
    let prompt = [2u32, 4, 6, 8, 2, 4, 6, 8, 2, 4];

    let mut cfg = RuntimeConfig::photon_semigroup(PhotonSemigroupConfig {
        block_size: 4,
        sink_tokens: 2,
        recent_window: 8,
        summary_precision: SummaryPrecision::F32,
        ..PhotonSemigroupConfig::default()
    });
    cfg.prefill_chunk_size = 4;
    cfg.speculative_draft_k = 3;

    // Discover the 4th generated token, then set it as EOS
    let probe = LuxRuntime::new(weights.clone(), cfg.clone())
        .generate_greedy(&prompt, 8)
        .unwrap();
    let eos_tok = probe.generated_tokens[3];
    let expected_prefix: Vec<u32> = probe
        .generated_tokens
        .iter()
        .copied()
        .take_while(|&t| t != eos_tok)
        .chain(std::iter::once(eos_tok))
        .collect();

    cfg.eos_token_id = Some(eos_tok);
    let rt = LuxRuntime::new(weights, cfg);
    let g_res = rt.generate_greedy(&prompt, 12).unwrap();
    let s_res = rt.generate_speculative_pld(&prompt, 12).unwrap();
    assert_eq!(g_res.generated_tokens, expected_prefix);
    assert_eq!(s_res.generated_tokens, expected_prefix);
}

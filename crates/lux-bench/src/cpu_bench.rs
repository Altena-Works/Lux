//! Deterministic CPU Micro-Benchmark Runner (`run_cpu_benchmark(steps)`) exercising `lux-kv`
//! (`PhotonSemigroupPagedKVCache`, `RaggedKVCache`) and `lux-model` (`TransformerWeights`,
//! `LuxRuntime` greedy + lossless speculative PLD) and emitting structured JSON metrics.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Instant;

use lux_kv::photon_semigroup::{PhotonSemigroupConfig, PhotonSemigroupPagedKVCache};
use lux_kv::ragged::RaggedConfig;
use lux_math::semigroup_v09::SummaryPrecision;
use lux_model::forward::TransformerWeights;
use lux_model::profile::{parse_json, JsonValue};
use lux_model::runtime::{LuxRuntime, RuntimeConfig};
use lux_verified_core::state_machine::BgMode;

use crate::compare_schema::{
    push_json_f64, ComparePayload, CompareRow, EfficiencyRow,
};
use crate::BenchError;

/// Structured metrics emitted by [`run_cpu_benchmark`].
#[derive(Clone, Debug, PartialEq)]
pub struct CpuBenchMetrics {
    pub steps: usize,
    pub prompt_len: usize,
    pub generated_tokens: usize,
    pub dense_forward_passes: usize,
    pub hybrid_forward_passes: usize,
    pub speculative_parity_exact: bool,
    pub kv_total_tokens: usize,
    pub kv_num_blocks: usize,
    pub kv_summary_bytes: usize,
    pub kv_raw_bytes: usize,
    pub kv_sink_tail_bytes: usize,
    pub kv_total_bytes: usize,
    pub kv_compression_ratio: f64,
    pub elapsed_ms: f64,
    pub tokens_per_sec: f64,
    /// Deterministic FNV-1a 64-bit checksum over generated token IDs and KV outputs.
    pub checksum_u64: u64,
    /// Ready-to-plot comparison payload built from the measured CPU run.
    pub compare_payload: ComparePayload,
}

impl CpuBenchMetrics {
    /// Serializes metrics into deterministic, pretty-printed RFC 8259 JSON.
    pub fn to_json_string(&self) -> Result<String, BenchError> {
        let mut out = String::with_capacity(2048);
        out.push_str("{\n");
        let _ = writeln!(out, "  \"steps\": {},", self.steps);
        let _ = writeln!(out, "  \"prompt_len\": {},", self.prompt_len);
        let _ = writeln!(out, "  \"generated_tokens\": {},", self.generated_tokens);
        let _ = writeln!(
            out,
            "  \"dense_forward_passes\": {},",
            self.dense_forward_passes
        );
        let _ = writeln!(
            out,
            "  \"hybrid_forward_passes\": {},",
            self.hybrid_forward_passes
        );
        let _ = writeln!(
            out,
            "  \"speculative_parity_exact\": {},",
            self.speculative_parity_exact
        );
        let _ = writeln!(out, "  \"kv_total_tokens\": {},", self.kv_total_tokens);
        let _ = writeln!(out, "  \"kv_num_blocks\": {},", self.kv_num_blocks);
        let _ = writeln!(out, "  \"kv_summary_bytes\": {},", self.kv_summary_bytes);
        let _ = writeln!(out, "  \"kv_raw_bytes\": {},", self.kv_raw_bytes);
        let _ = writeln!(
            out,
            "  \"kv_sink_tail_bytes\": {},",
            self.kv_sink_tail_bytes
        );
        let _ = writeln!(out, "  \"kv_total_bytes\": {},", self.kv_total_bytes);

        out.push_str("  \"kv_compression_ratio\": ");
        push_json_f64(&mut out, self.kv_compression_ratio)?;
        out.push_str(",\n");

        out.push_str("  \"elapsed_ms\": ");
        push_json_f64(&mut out, self.elapsed_ms)?;
        out.push_str(",\n");

        out.push_str("  \"tokens_per_sec\": ");
        push_json_f64(&mut out, self.tokens_per_sec)?;
        out.push_str(",\n");

        let _ = writeln!(out, "  \"checksum_u64\": \"{:016x}\",", self.checksum_u64);

        out.push_str("  \"compare_payload\": ");
        self.compare_payload.write_json(&mut out, 1)?;
        out.push_str("\n}\n");
        Ok(out)
    }

    /// Parses [`CpuBenchMetrics`] from JSON produced by [`Self::to_json_string`].
    pub fn from_json_str(input: &str) -> Result<Self, BenchError> {
        let val = parse_json(input)?;
        let req_usize = |k: &str| -> Result<usize, BenchError> {
            val.get(k)
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| BenchError::JsonParse(format!("missing usize field '{k}'")))
        };
        let req_f64 = |k: &str| -> Result<f64, BenchError> {
            val.get(k)
                .and_then(JsonValue::as_f64)
                .ok_or_else(|| BenchError::JsonParse(format!("missing numeric field '{k}'")))
        };
        let req_bool = |k: &str| -> Result<bool, BenchError> {
            val.get(k)
                .and_then(JsonValue::as_bool)
                .ok_or_else(|| BenchError::JsonParse(format!("missing bool field '{k}'")))
        };
        let checksum_hex = val
            .get("checksum_u64")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| BenchError::JsonParse("missing string field 'checksum_u64'".into()))?;
        let checksum_u64 = u64::from_str_radix(checksum_hex, 16)
            .map_err(|_| BenchError::JsonParse("invalid hex in 'checksum_u64'".into()))?;

        let cp_val = val
            .get("compare_payload")
            .ok_or_else(|| BenchError::JsonParse("missing object 'compare_payload'".into()))?;
        let compare_payload = ComparePayload::from_json_value(cp_val)?;

        Ok(Self {
            steps: req_usize("steps")?,
            prompt_len: req_usize("prompt_len")?,
            generated_tokens: req_usize("generated_tokens")?,
            dense_forward_passes: req_usize("dense_forward_passes")?,
            hybrid_forward_passes: req_usize("hybrid_forward_passes")?,
            speculative_parity_exact: req_bool("speculative_parity_exact")?,
            kv_total_tokens: req_usize("kv_total_tokens")?,
            kv_num_blocks: req_usize("kv_num_blocks")?,
            kv_summary_bytes: req_usize("kv_summary_bytes")?,
            kv_raw_bytes: req_usize("kv_raw_bytes")?,
            kv_sink_tail_bytes: req_usize("kv_sink_tail_bytes")?,
            kv_total_bytes: req_usize("kv_total_bytes")?,
            kv_compression_ratio: req_f64("kv_compression_ratio")?,
            elapsed_ms: req_f64("elapsed_ms")?,
            tokens_per_sec: req_f64("tokens_per_sec")?,
            checksum_u64,
            compare_payload,
        })
    }
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Runs a deterministic pure-Rust CPU micro-benchmark for `steps` decode steps exercising:
/// 1. `lux-kv::photon_semigroup::PhotonSemigroupPagedKVCache` (append, block flush, sparse +
///    cumulant background attention, byte footprint audit).
/// 2. `lux-model::forward::TransformerWeights::synthetic_qwen25_dense` + `LuxRuntime` (greedy vs
///    lossless Prompt-Lookup speculative decode parity on `PhotonSemigroup` KV cache).
/// 3. `lux-model::forward::TransformerWeights::synthetic_qwen35_hybrid` + `LuxRuntime` on
///    `RaggedKVCache` (DeltaNet + Gated Full Attention).
pub fn run_cpu_benchmark(steps: usize) -> Result<CpuBenchMetrics, BenchError> {
    if steps == 0 {
        return Err(BenchError::InvalidParameter(
            "run_cpu_benchmark requires steps >= 1",
        ));
    }

    let t0 = Instant::now();
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;

    // 1. Standalone `lux-kv` PhotonSemigroupPagedKVCache stress & compression audit
    let h_kv = 2usize;
    let h_q = 4usize;
    let d = 8usize;
    let kv_seq_len = 24 + steps * 4;
    let ps_cfg = PhotonSemigroupConfig {
        block_size: 4,
        parent_group: 2,
        sink_tokens: 4,
        recent_window: 4,
        dual_slot: true,
        bg_mode: BgMode::Cumulant,
        cumulant_clip: 4.0,
        tau_bg: 0.0,
        parent_beam: 2,
        hier_min_blocks: 4,
        use_hierarchical_routing: true,
        drop_raw_backing: false,
        summary_precision: SummaryPrecision::Bf16,
        codec: None,
    };
    let mut kv_cache = PhotonSemigroupPagedKVCache::new(ps_cfg.clone())?;

    let mut k_rot = Vec::with_capacity(h_kv * kv_seq_len * d);
    let mut v_buf = Vec::with_capacity(h_kv * kv_seq_len * d);
    for h in 0..h_kv {
        for t in 0..kv_seq_len {
            for j in 0..d {
                let x = ((h * 31 + t * 17 + j * 7) as f32 * 0.13).sin();
                let y = ((h * 19 + t * 11 + j * 5) as f32 * 0.17).cos();
                k_rot.push(x);
                v_buf.push(y);
            }
        }
    }
    let pos_kv: Vec<u64> = (0..kv_seq_len as u64).collect();
    kv_cache.append(&k_rot, &v_buf, &pos_kv, 1, h_kv, d)?;

    let q_rot: Vec<f32> = (0..h_q * d)
        .map(|i| ((i as f32) * 0.29).sin() * 0.8)
        .collect();
    let q_pos = [kv_seq_len as u64];
    let attn_out = kv_cache.attention_forward(
        &q_rot,
        &q_pos,
        1,
        h_q,
        Some(2),
        true,
        None,
        None,
    )?;
    for &x in &attn_out {
        hash = fnv1a_update(hash, &x.to_bits().to_le_bytes());
    }
    let nbytes = kv_cache.nbytes_summary()?;
    let full_raw_equiv = kv_seq_len * h_kv * d * 2 * 2; // K+V in BF16 (2 bytes)
    let active_resident_bytes = (nbytes.summary_bytes + nbytes.sink_tail_bytes).max(1);
    let kv_compression_ratio = (full_raw_equiv as f64) / (active_resident_bytes as f64);

    // 2. `lux-model` Qwen2.5 Dense GQA with PhotonSemigroup KV cache (Greedy vs Speculative PLD)
    let vocab_size = 64usize;
    let prompt_len = 16usize;
    let prompt: Vec<u32> = (0..prompt_len)
        .map(|i| ((i * 5 + 3) % vocab_size) as u32)
        .collect();

    let dense_weights =
        TransformerWeights::synthetic_qwen25_dense(vocab_size, 2, 32, 64, h_q, h_kv, d, 101);
    let mut dense_rcfg = RuntimeConfig::photon_semigroup(PhotonSemigroupConfig {
        block_size: 4,
        parent_group: 2,
        sink_tokens: 4,
        recent_window: 4,
        dual_slot: false,
        bg_mode: BgMode::Cumulant,
        ..PhotonSemigroupConfig::default()
    });
    dense_rcfg.prefill_chunk_size = 8;
    dense_rcfg.top_k_blocks = Some(2);
    dense_rcfg.speculative_draft_k = 3;

    let dense_rt = LuxRuntime::new(dense_weights, dense_rcfg);
    let dense_greedy = dense_rt.generate_greedy(&prompt, steps)?;
    let dense_pld = dense_rt.generate_speculative_pld(&prompt, steps)?;
    let speculative_parity_exact = dense_greedy.generated_tokens == dense_pld.generated_tokens;

    for &tok in &dense_greedy.generated_tokens {
        hash = fnv1a_update(hash, &tok.to_le_bytes());
    }

    // 3. `lux-model` Qwen3.5 Hybrid (3:1 DeltaNet + Gated Full Attention) with RaggedKVCache
    let hybrid_weights =
        TransformerWeights::synthetic_qwen35_hybrid(vocab_size, 4, 32, 64, h_q, h_kv, d, 4, 202);
    let mut hybrid_rcfg = RuntimeConfig::ragged(RaggedConfig {
        sink_tokens: 4,
        recent_window_tokens: 4,
        block_size: 4,
        dual_slot: true,
        ..RaggedConfig::default()
    });
    hybrid_rcfg.prefill_chunk_size = 8;
    let hybrid_rt = LuxRuntime::new(hybrid_weights, hybrid_rcfg);
    let hybrid_res = hybrid_rt.generate_greedy(&prompt, steps)?;
    for &tok in &hybrid_res.generated_tokens {
        hash = fnv1a_update(hash, &tok.to_le_bytes());
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let elapsed_ms = (elapsed_s * 1000.0).max(1e-6);
    let total_generated = dense_greedy.generated_tokens.len() + hybrid_res.generated_tokens.len();
    let tokens_per_sec = (total_generated as f64) / elapsed_s.max(1e-9);

    // Build structured ComparePayload summarizing the measured CPU benchmark
    let parity_pct = if speculative_parity_exact { 100.0 } else { 0.0 };
    let mut metric_display = BTreeMap::new();
    metric_display.insert("parity".into(), "Spec Parity".into());
    metric_display.insert("compression_score".into(), "KV Efficiency".into());

    let comp_score = ((1.0 - 1.0 / kv_compression_ratio.max(1.0)) * 100.0).clamp(0.0, 100.0);
    let mut lux_m = BTreeMap::new();
    lux_m.insert("parity".into(), parity_pct);
    lux_m.insert("compression_score".into(), comp_score);

    let mut base_m = BTreeMap::new();
    base_m.insert("parity".into(), 100.0);
    base_m.insert("compression_score".into(), 0.0);

    let compare_payload = ComparePayload {
        title: format!("Lux v1.0 CPU Micro-Benchmark ({steps} decode steps)"),
        subtitle: "Deterministic lux-kv + lux-model verification run.".into(),
        panel_a_title: "01 CPU Runtime Parity & KV Efficiency".into(),
        panel_a_xlabel: "Composite Score (%)".into(),
        panel_b_title: "02 Metric Breakdown".into(),
        panel_b_ylabel: "Score (%)".into(),
        metric_order: vec!["parity".into(), "compression_score".into()],
        metric_display_names: metric_display,
        quality_rows: vec![
            CompareRow {
                name: "Lux Semigroup + Speculative PLD".into(),
                subtitle: format!("{kv_compression_ratio:.2}x active KV ratio"),
                short_label: "Lux Semigroup".into(),
                metrics: lux_m,
                color: Some("#4A7FD4".into()),
                is_oom: false,
            },
            CompareRow {
                name: "Uncompressed Full-KV Reference".into(),
                subtitle: "1.00x baseline footprint".into(),
                short_label: "Full-KV".into(),
                metrics: base_m,
                color: Some("#9E9E9E".into()),
                is_oom: false,
            },
        ],
        efficiency_title: "03 Active KV Byte Footprint".into(),
        efficiency_subtitle: "Summary + Sink/Tail vs. Full Raw BF16 KV.".into(),
        efficiency_xlabel: "Bytes per Layer (linear)".into(),
        efficiency_log_scale: false,
        efficiency_rows: vec![
            EfficiencyRow {
                name: "Lux Semigroup Active".into(),
                detail: format!("{} blocks flushed", kv_cache.num_blocks()),
                value: active_resident_bytes as f64,
                value_label: format!("{active_resident_bytes} B"),
                color: Some("#4A7FD4".into()),
            },
            EfficiencyRow {
                name: "Full Raw BF16 KV".into(),
                detail: format!("{kv_seq_len} tokens"),
                value: full_raw_equiv as f64,
                value_label: format!("{full_raw_equiv} B"),
                color: Some("#BDBDBD".into()),
            },
        ],
        is_template_preview: false,
    };

    Ok(CpuBenchMetrics {
        steps,
        prompt_len,
        generated_tokens: dense_greedy.generated_tokens.len(),
        dense_forward_passes: dense_greedy.forward_passes,
        hybrid_forward_passes: hybrid_res.forward_passes,
        speculative_parity_exact,
        kv_total_tokens: kv_cache.total_tokens(),
        kv_num_blocks: kv_cache.num_blocks(),
        kv_summary_bytes: nbytes.summary_bytes,
        kv_raw_bytes: nbytes.raw_bytes,
        kv_sink_tail_bytes: nbytes.sink_tail_bytes,
        kv_total_bytes: nbytes.total_bytes,
        kv_compression_ratio,
        elapsed_ms,
        tokens_per_sec,
        checksum_u64: hash,
        compare_payload,
    })
}

/// Convenience wrapper executing [`run_cpu_benchmark`] and returning structured JSON directly.
pub fn run_cpu_benchmark_json(steps: usize) -> Result<String, BenchError> {
    let metrics = run_cpu_benchmark(steps)?;
    metrics.to_json_string()
}

#[cfg(test)]
mod tests {
    use crate::svg_plot::{render_compare_efficiency_svg, render_compare_quality_svg, validate_svg_xml};

    use super::*;

    #[test]
    fn cpu_benchmark_is_deterministic_exercises_kv_and_model_and_roundtrips_json() {
        let m1 = run_cpu_benchmark(6).unwrap();
        let m2 = run_cpu_benchmark(6).unwrap();

        assert_eq!(m1.steps, 6);
        assert_eq!(m1.generated_tokens, 6);
        assert!(m1.speculative_parity_exact);
        assert!(m1.kv_num_blocks >= 8);
        assert_eq!(m1.kv_total_tokens, 24 + 6 * 4);
        assert!(m1.kv_summary_bytes > 0);
        assert!(m1.elapsed_ms > 0.0);
        assert!(m1.tokens_per_sec > 0.0);
        // Bit-identical numerical determinism across independent runs
        assert_eq!(m1.checksum_u64, m2.checksum_u64);
        assert_eq!(m1.kv_total_bytes, m2.kv_total_bytes);

        // Structured JSON roundtrip
        let json = m1.to_json_string().unwrap();
        let parsed = CpuBenchMetrics::from_json_str(&json).unwrap();
        assert_eq!(parsed, m1);

        // Convenience JSON entry point produces valid JSON
        let json2 = run_cpu_benchmark_json(4).unwrap();
        let parsed2 = CpuBenchMetrics::from_json_str(&json2).unwrap();
        assert_eq!(parsed2.steps, 4);
        assert!(parsed2.speculative_parity_exact);

        // Embedded ComparePayload renders cleanly to valid SVG XML
        let q_svg = render_compare_quality_svg(&m1.compare_payload).unwrap();
        let e_svg = render_compare_efficiency_svg(&m1.compare_payload).unwrap();
        assert!(validate_svg_xml(&q_svg).is_ok());
        assert!(validate_svg_xml(&e_svg).is_ok());

        // Rejects zero steps
        assert!(run_cpu_benchmark(0).is_err());
    }
}

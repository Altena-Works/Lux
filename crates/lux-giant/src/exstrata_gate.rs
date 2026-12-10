//! ExStrata `epsilon_A` Logit Parity Gate & Auto Hardware Tier Planner
//! (`src/photon_r/giant/exstrata_gate.py`).
//!
//! Provides:
//! 1. [`evaluate_exstrata_gate`]: ExStrata's quantitative quality-parity gate (`KL` in nats over
//!    full vocab or Top-K support, `Top-1` match, `Confident Top-1` match, and `4-gram repetition`
//!    rate) so approximate/quantized modes (`KVA`, `k8v4`, `tail_skip`) are never shipped blind.
//! 2. [`plan_giant_hardware_budget`]: Auto VRAM/RAM/NVMe tiering planner for DeepSeek-V4.1 (40L,
//!    384E/6A), Qwen3.8-Flash-Next (48L, 512E/10A), Inkling-2-Mini (24L physical / 48L logical,
//!    128E/8A), and Dense/Hybrid models such as Qwen3.5-4B.

use std::collections::BTreeSet;

use lux_math::k8v4::KvQuantFmt;

use crate::kva_prefill::{default_kva_split_layer, DEFAULT_KVA_EXACT_SUFFIX};
use crate::GiantError;

/// Threshold configuration for [`evaluate_exstrata_gate`].
#[derive(Clone, Debug, PartialEq)]
pub struct ExStrataGateConfig {
    /// Maximum tolerated mean KL divergence in nats (`default = 0.05`).
    pub kl_max: f64,
    /// Minimum required Top-1 argmax agreement rate in `[0, 1]` (`default = 0.90`).
    pub top1_min: f64,
    /// Minimum required Top-1 agreement on confident reference positions (`default = 0.95`).
    pub conf_top1_min: f64,
    /// Reference max-probability threshold defining a confident position (`default = 0.50`).
    pub conf_threshold: f64,
    /// Maximum tolerated 4-gram repetition ratio in `[0, 1]` (`default = 0.10`).
    pub max_repeat_4gram: f64,
    /// Optional Top-K support truncation for KL computation (`None` = full-vocabulary exact KL;
    /// `Some(k)` = Top-K KL over the reference distribution's top `k` logits).
    pub top_k: Option<usize>,
}

impl Default for ExStrataGateConfig {
    fn default() -> Self {
        Self {
            kl_max: 0.05,
            top1_min: 0.90,
            conf_top1_min: 0.95,
            conf_threshold: 0.50,
            max_repeat_4gram: 0.10,
            top_k: None,
        }
    }
}

/// Quantitative quality-parity report modeled on ExStrata's `epsilon_A` gate.
#[derive(Clone, Debug, PartialEq)]
pub struct ExStrataGateReport {
    pub passed: bool,
    pub mean_kl_nats: f64,
    pub top1_agreement: f64,
    pub confident_top1_agreement: f64,
    pub confident_count: usize,
    pub total_positions: usize,
    pub repeat_4gram_ratio: f64,
    pub failed_checks: Vec<String>,
}

/// Fraction of `n`-gram windows in `token_ids` that repeat an earlier `n`-gram (`0.0` = no loops).
pub fn compute_ngram_repetition(token_ids: &[u32], n: usize) -> f64 {
    if n == 0 || token_ids.len() < n + 1 {
        return 0.0;
    }
    let total = token_ids.len() - n + 1;
    let mut seen: BTreeSet<&[u32]> = BTreeSet::new();
    let mut repeats = 0usize;
    for i in 0..total {
        let gram = &token_ids[i..i + n];
        if !seen.insert(gram) {
            repeats += 1;
        }
    }
    repeats as f64 / total as f64
}

/// Deterministic first-argmax (lowest index wins ties, matching `lux-math` D12) and max value.
fn first_argmax_f32(row: &[f32]) -> (usize, f64) {
    let mut best_idx = 0usize;
    let mut best_val = f64::from(row[0]);
    for (i, &x) in row.iter().enumerate().skip(1) {
        let v = f64::from(x);
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    (best_idx, best_val)
}

/// Numerically stable `logsumexp` over an iterator of `f64` values.
fn logsumexp_f64(vals: &[f64]) -> f64 {
    let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = vals.iter().map(|&v| (v - max_v).exp()).sum();
    max_v + sum_exp.ln()
}

/// Computes `KL(softmax(p_logits) || softmax(q_logits))` in nats (FP64, clamped `>= 0.0`).
pub(crate) fn kl_nats_f64(p_logits: &[f64], q_logits: &[f64]) -> f64 {
    let lse_p = logsumexp_f64(p_logits);
    let lse_q = logsumexp_f64(q_logits);
    let mut kl = 0.0f64;
    for (&pl, &ql) in p_logits.iter().zip(q_logits.iter()) {
        let log_p = pl - lse_p;
        let log_q = ql - lse_q;
        let p = log_p.exp();
        kl += p * (log_p - log_q);
    }
    kl.max(0.0)
}

/// Evaluates ExStrata `epsilon_A` distributional parity between flattened `[num_positions, vocab_size]`
/// reference (exact) and candidate (approximate/quantized) logits.
pub fn evaluate_exstrata_gate(
    ref_logits: &[f32],
    cand_logits: &[f32],
    vocab_size: usize,
    generated_ids: Option<&[u32]>,
    cfg: &ExStrataGateConfig,
) -> Result<ExStrataGateReport, GiantError> {
    if vocab_size == 0 {
        return Err(GiantError::InvalidParameter("vocab_size must be > 0"));
    }
    if ref_logits.is_empty() {
        return Err(GiantError::EmptyInput("ref_logits must not be empty"));
    }
    if ref_logits.len() != cand_logits.len() {
        return Err(GiantError::ShapeMismatch(
            "ref_logits and cand_logits lengths must match",
        ));
    }
    if !ref_logits.len().is_multiple_of(vocab_size) {
        return Err(GiantError::ShapeMismatch(
            "logit slice length must be a multiple of vocab_size",
        ));
    }
    if let Some(k) = cfg.top_k {
        if k == 0 {
            return Err(GiantError::InvalidParameter(
                "top_k must be > 0 when specified",
            ));
        }
    }
    if ref_logits.iter().any(|x| !x.is_finite()) || cand_logits.iter().any(|x| !x.is_finite()) {
        return Err(GiantError::NonFiniteInput(
            "ref_logits and cand_logits must be finite",
        ));
    }

    let n_pos = ref_logits.len() / vocab_size;
    let eff_top_k = cfg.top_k.map(|k| k.min(vocab_size));

    let mut kl_sum = 0.0f64;
    let mut agree_count = 0usize;
    let mut conf_count = 0usize;
    let mut conf_agree_count = 0usize;

    let mut ref_buf = vec![0.0f64; vocab_size];
    let mut cand_buf = vec![0.0f64; vocab_size];

    for pos in 0..n_pos {
        let off = pos * vocab_size;
        let r_row = &ref_logits[off..off + vocab_size];
        let c_row = &cand_logits[off..off + vocab_size];

        let (r_top1, r_max) = first_argmax_f32(r_row);
        let (c_top1, _) = first_argmax_f32(c_row);
        let is_agree = r_top1 == c_top1;
        if is_agree {
            agree_count += 1;
        }

        for i in 0..vocab_size {
            ref_buf[i] = f64::from(r_row[i]);
            cand_buf[i] = f64::from(c_row[i]);
        }

        let full_lse_ref = logsumexp_f64(&ref_buf);
        let ref_max_p = (r_max - full_lse_ref).exp();
        if ref_max_p >= cfg.conf_threshold {
            conf_count += 1;
            if is_agree {
                conf_agree_count += 1;
            }
        }

        let kl_pos = match eff_top_k {
            Some(k) if k < vocab_size => {
                let mut order: Vec<usize> = (0..vocab_size).collect();
                order.sort_by(|&a, &b| ref_buf[b].total_cmp(&ref_buf[a]).then_with(|| a.cmp(&b)));
                let p_top: Vec<f64> = order[..k].iter().map(|&i| ref_buf[i]).collect();
                let q_top: Vec<f64> = order[..k].iter().map(|&i| cand_buf[i]).collect();
                kl_nats_f64(&p_top, &q_top)
            }
            _ => kl_nats_f64(&ref_buf, &cand_buf),
        };
        kl_sum += kl_pos;
    }

    let mean_kl_nats = kl_sum / n_pos as f64;
    let top1_agreement = agree_count as f64 / n_pos as f64;
    let confident_top1_agreement = if conf_count > 0 {
        conf_agree_count as f64 / conf_count as f64
    } else {
        1.0
    };
    let repeat_4gram_ratio = generated_ids
        .map(|ids| compute_ngram_repetition(ids, 4))
        .unwrap_or(0.0);

    let mut failed = Vec::new();
    if mean_kl_nats > cfg.kl_max {
        failed.push(format!("kl({mean_kl_nats:.4}>{})", cfg.kl_max));
    }
    if top1_agreement < cfg.top1_min {
        failed.push(format!("top1({top1_agreement:.3}<{})", cfg.top1_min));
    }
    if conf_count > 0 && confident_top1_agreement < cfg.conf_top1_min {
        failed.push(format!(
            "conf_top1({confident_top1_agreement:.3}<{})",
            cfg.conf_top1_min
        ));
    }
    if repeat_4gram_ratio > cfg.max_repeat_4gram {
        failed.push(format!(
            "repeat_4gram({repeat_4gram_ratio:.3}>{})",
            cfg.max_repeat_4gram
        ));
    }

    Ok(ExStrataGateReport {
        passed: failed.is_empty(),
        mean_kl_nats,
        top1_agreement,
        confident_top1_agreement,
        confident_count: conf_count,
        total_positions: n_pos,
        repeat_4gram_ratio,
        failed_checks: failed,
    })
}

// ---------------------------------------------------------------------------
// 2. Giant Model Profiles & Auto VRAM/RAM/NVMe Hardware Budget Planner
// ---------------------------------------------------------------------------

/// Sparse Mixture-of-Experts architectural metadata matching `photon_r.retrofit.config.MoEProfile`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeSpec {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub num_shared_experts: usize,
    pub moe_intermediate_size: usize,
}

/// Architectural profile needed by KVA and the Giant Hardware Budget Planner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GiantModelProfile {
    pub name: String,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_kv_planes: usize,
    pub max_position_embeddings: usize,
    pub moe: Option<MoeSpec>,
}

impl GiantModelProfile {
    /// Returns `true` iff this profile uses routed Sparse MoE (`num_experts > 1`).
    pub fn is_moe(&self) -> bool {
        self.moe.as_ref().is_some_and(|m| m.num_experts > 1)
    }

    /// DeepSeek-V4.1-Flash-1017 (40L, 384E/6A, 4 MLA KV source planes, 1M context).
    pub fn deepseek_v41() -> Self {
        Self {
            name: "DeepSeek-V4.1-Flash-1017".to_string(),
            num_hidden_layers: 40,
            hidden_size: 5120,
            num_kv_planes: 4,
            max_position_embeddings: 1_048_576,
            moe: Some(MoeSpec {
                num_experts: 384,
                num_experts_per_tok: 6,
                num_shared_experts: 1,
                moe_intermediate_size: 2304,
            }),
        }
    }

    /// Qwen3.8-Flash-Next (48L 3:1 GDN+QSA, 512E/10A, 12 QSA KV planes, 256K context).
    pub fn qwen38_fn() -> Self {
        Self {
            name: "Qwen/Qwen3.8-Flash-Next".to_string(),
            num_hidden_layers: 48,
            hidden_size: 2560,
            num_kv_planes: 12,
            max_position_embeddings: 262_144,
            moe: Some(MoeSpec {
                num_experts: 512,
                num_experts_per_tok: 10,
                num_shared_experts: 1,
                moe_intermediate_size: 640,
            }),
        }
    }

    /// Thinking Machines Lab Inkling-2-Mini (24 physical / 48 logical looped layers, 128E/8A,
    /// 8 global KV planes, 1M context).
    pub fn inkling_2_mini() -> Self {
        Self {
            name: "thinkingmachines/Inkling-2-Mini".to_string(),
            num_hidden_layers: 24,
            hidden_size: 2304,
            num_kv_planes: 8,
            max_position_embeddings: 1_048_576,
            moe: Some(MoeSpec {
                num_experts: 128,
                num_experts_per_tok: 8,
                num_shared_experts: 0,
                moe_intermediate_size: 1152,
            }),
        }
    }

    /// Qwen3.5-4B (32L 3:1 GDN+Full-Attn hybrid, dense MLP, 8 KV planes, 256K context).
    pub fn qwen35_4b() -> Self {
        Self {
            name: "Qwen/Qwen3.5-4B".to_string(),
            num_hidden_layers: 32,
            hidden_size: 2560,
            num_kv_planes: 8,
            max_position_embeddings: 262_144,
            moe: None,
        }
    }
}

/// Host hardware budget inputs for [`plan_giant_hardware_budget`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HardwareBudgetConfig {
    pub vram_gb: f64,
    pub ram_gb: f64,
    pub reserve_vram_gb: f64,
}

impl Default for HardwareBudgetConfig {
    fn default() -> Self {
        Self {
            vram_gb: 16.0,
            ram_gb: 64.0,
            reserve_vram_gb: 1.5,
        }
    }
}

/// Auto-tuned VRAM / RAM / NVMe tiering plan for ultra-giant models.
#[derive(Clone, Debug, PartialEq)]
pub struct GiantHardwarePlan {
    pub model_name: String,
    pub vram_gb: f64,
    pub ram_gb: f64,
    pub kv_format: KvQuantFmt,
    pub recommended_max_context: usize,
    pub lux_semigroup_ratio: f64,
    pub kva_split_layer: usize,
    pub kva_exact_suffix: usize,
    pub moe_tail_skip_k: Option<usize>,
    pub vram_hot_expert_slots: usize,
    pub total_routed_experts: usize,
    pub estimated_expert_ram_gb: f64,
    pub enable_async_kv_prefetch: bool,
    pub enable_boundary_cache: bool,
    pub ssd_cold_table_note: String,
}

/// Computes a hardware-aware Strata + Lux execution plan for Dense, Hybrid, Looped, or Giant MoE
/// models (`exstrata_gate.py:135-199`).
pub fn plan_giant_hardware_budget(
    profile: &GiantModelProfile,
    hw: &HardwareBudgetConfig,
) -> Result<GiantHardwarePlan, GiantError> {
    if !hw.vram_gb.is_finite()
        || !hw.ram_gb.is_finite()
        || !hw.reserve_vram_gb.is_finite()
        || hw.vram_gb <= 0.0
        || hw.ram_gb <= 0.0
        || hw.reserve_vram_gb < 0.0
    {
        return Err(GiantError::InvalidParameter(
            "vram_gb and ram_gb must be finite and > 0; reserve_vram_gb must be finite and >= 0",
        ));
    }

    let usable_vram = (hw.vram_gb - hw.reserve_vram_gb).max(2.0);
    let (kv_format, recommended_max_context) = if hw.vram_gb >= 12.0 {
        (KvQuantFmt::K8V4, profile.max_position_embeddings.min(1_048_576))
    } else if hw.vram_gb >= 10.0 {
        (KvQuantFmt::K8V4, profile.max_position_embeddings.min(262_144))
    } else {
        (KvQuantFmt::K4, profile.max_position_embeddings.min(131_072))
    };

    let kva_split_layer = default_kva_split_layer(profile.num_hidden_layers);
    let kva_exact_suffix = DEFAULT_KVA_EXACT_SUFFIX;
    let n_kv_planes = profile.num_kv_planes.max(1);
    let lux_semigroup_ratio = if recommended_max_context >= 512_000 {
        280.0
    } else if recommended_max_context >= 128_000 {
        108.0
    } else {
        40.0
    };

    let (
        total_routed_experts,
        vram_hot_expert_slots,
        moe_tail_skip_k,
        estimated_expert_ram_gb,
        ssd_cold_table_note,
    ) = if let Some(moe) = &profile.moe {
        if moe.num_experts > 1 {
            let total_exp = profile.num_hidden_layers.saturating_mul(moe.num_experts);
            let inter = if moe.moe_intermediate_size > 0 {
                moe.moe_intermediate_size
            } else {
                profile.hidden_size / 2
            }
            .max(256);
            let bytes_per_expert =
                ((3.0 * profile.hidden_size as f64 * inter as f64 * 0.42) as u64).max(256 * 1024);
            let trunk_gb = (2.2
                + 0.08 * profile.num_hidden_layers as f64
                + 0.06 * n_kv_planes as f64)
                .min(usable_vram * 0.55);
            let free_for_exp_bytes =
                ((usable_vram - trunk_gb) * (1024.0 * 1024.0 * 1024.0)).max(0.0);
            let hot_slots =
                total_exp.min((free_for_exp_bytes / bytes_per_expert as f64).floor() as usize);
            let top_k = moe.num_experts_per_tok;
            let tail_k = if hot_slots < total_exp {
                ((top_k as f64 * 0.70).round() as usize).max(2)
            } else {
                top_k
            };
            let est_ram_gb =
                (total_exp as f64 * bytes_per_expert as f64) / (1024.0 * 1024.0 * 1024.0);
            (
                total_exp,
                hot_slots,
                Some(tail_k),
                est_ram_gb,
                "Keep large N-gram/PLE tables (e.g. 28.8 GB) memory-mapped on NVMe SSD; \
                 pin routed experts in RAM with concurrent CPU+GPU execution."
                    .to_string(),
            )
        } else {
            (
                0,
                0,
                None,
                0.0,
                "Dense/Hybrid model fits directly in VRAM with Lux Semigroup KV Arena + BF16/k8v4 CPU Raw Backing."
                    .to_string(),
            )
        }
    } else {
        (
            0,
            0,
            None,
            0.0,
            "Dense/Hybrid model fits directly in VRAM with Lux Semigroup KV Arena + BF16/k8v4 CPU Raw Backing."
                .to_string(),
        )
    };

    Ok(GiantHardwarePlan {
        model_name: profile.name.clone(),
        vram_gb: hw.vram_gb,
        ram_gb: hw.ram_gb,
        kv_format,
        recommended_max_context,
        lux_semigroup_ratio,
        kva_split_layer,
        kva_exact_suffix,
        moe_tail_skip_k,
        vram_hot_expert_slots,
        total_routed_experts,
        estimated_expert_ram_gb,
        enable_async_kv_prefetch: true,
        enable_boundary_cache: hw.ram_gb >= 16.0,
        ssd_cold_table_note,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_logits(n_pos: usize, vocab: usize, seed: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n_pos * vocab);
        for p in 0..n_pos {
            for v in 0..vocab {
                let raw = (((p * 37 + v * 17 + seed * 53) % 97) as f32 - 48.0) * 0.08;
                // Add a clear peak so confident positions exist
                let boost = if v == (p * 7 + seed) % vocab { 4.5 } else { 0.0 };
                out.push(raw + boost);
            }
        }
        out
    }

    #[test]
    fn exstrata_gate_pass_and_fail_boundaries() {
        let n_pos = 32;
        let vocab = 64;
        let ref_l = synthetic_logits(n_pos, vocab, 1);

        // 1. Tiny perturbation passes both full-vocab and Top-K KL gates
        let good: Vec<f32> = ref_l
            .iter()
            .enumerate()
            .map(|(i, &x)| x + if i % 2 == 0 { 0.015 } else { -0.015 })
            .collect();
        let non_repeating: Vec<u32> = (0..30).collect();

        let rep_full = evaluate_exstrata_gate(
            &ref_l,
            &good,
            vocab,
            Some(&non_repeating),
            &ExStrataGateConfig::default(),
        )
        .unwrap();
        assert!(rep_full.passed, "failed: {:?}", rep_full.failed_checks);
        assert!(rep_full.mean_kl_nats < 0.05);
        assert_eq!(rep_full.top1_agreement, 1.0);
        assert!(rep_full.confident_count > 0);
        assert_eq!(rep_full.confident_top1_agreement, 1.0);
        assert_eq!(rep_full.repeat_4gram_ratio, 0.0);

        let rep_topk = evaluate_exstrata_gate(
            &ref_l,
            &good,
            vocab,
            Some(&non_repeating),
            &ExStrataGateConfig {
                top_k: Some(16),
                ..ExStrataGateConfig::default()
            },
        )
        .unwrap();
        assert!(rep_topk.passed);
        assert!(rep_topk.mean_kl_nats < 0.05);

        // 2. Degraded candidate logits + 4-gram degeneration loop fail ALL 4 checks
        let bad = synthetic_logits(n_pos, vocab, 9);
        let loop_ids: Vec<u32> = [1, 2, 3, 4].repeat(10);
        let rep_bad = evaluate_exstrata_gate(
            &ref_l,
            &bad,
            vocab,
            Some(&loop_ids),
            &ExStrataGateConfig::default(),
        )
        .unwrap();
        assert!(!rep_bad.passed);
        assert!(rep_bad.mean_kl_nats > 0.05);
        assert!(rep_bad.top1_agreement < 0.90);
        assert!(rep_bad.confident_top1_agreement < 0.95);
        assert!(rep_bad.repeat_4gram_ratio > 0.5);
        assert_eq!(rep_bad.failed_checks.len(), 4);

        // 3. Single-check boundary failure: identical logits (KL=0, top1=1.0), but 4-gram loop fails!
        let rep_loop_only = evaluate_exstrata_gate(
            &ref_l,
            &ref_l,
            vocab,
            Some(&loop_ids),
            &ExStrataGateConfig::default(),
        )
        .unwrap();
        assert!(!rep_loop_only.passed);
        assert_eq!(rep_loop_only.mean_kl_nats, 0.0);
        assert_eq!(rep_loop_only.failed_checks.len(), 1);
        assert!(rep_loop_only.failed_checks[0].starts_with("repeat_4gram("));

        // 4. Exact KL boundary check: tight kl_max fails even when top1 == 1.0
        let shifted: Vec<f32> = ref_l
            .iter()
            .enumerate()
            .map(|(i, &x)| if i % vocab == 0 { x + 1.0 } else { x })
            .collect();
        let rep_kl_strict = evaluate_exstrata_gate(
            &ref_l,
            &shifted,
            vocab,
            None,
            &ExStrataGateConfig {
                kl_max: 0.001,
                top1_min: 0.0,
                conf_top1_min: 0.0,
                ..ExStrataGateConfig::default()
            },
        )
        .unwrap();
        assert!(!rep_kl_strict.passed);
        assert!(rep_kl_strict.failed_checks.iter().any(|s| s.starts_with("kl(")));
    }

    #[test]
    fn giant_hardware_budget_planner_for_deepseek_qwen38_inkling_and_low_vram() {
        let hw16 = HardwareBudgetConfig {
            vram_gb: 16.0,
            ram_gb: 64.0,
            reserve_vram_gb: 1.5,
        };

        // DeepSeek-V4.1 (40L, 384E/6A)
        let ds = plan_giant_hardware_budget(&GiantModelProfile::deepseek_v41(), &hw16).unwrap();
        assert_eq!(ds.kv_format, KvQuantFmt::K8V4);
        assert_eq!(ds.kva_split_layer, 30);
        assert_eq!(ds.kva_exact_suffix, 2048);
        assert_eq!(ds.total_routed_experts, 40 * 384);
        assert!(ds.vram_hot_expert_slots > 0 && ds.vram_hot_expert_slots < ds.total_routed_experts);
        assert_eq!(ds.moe_tail_skip_k, Some(4));
        assert_eq!(ds.recommended_max_context, 1_048_576);
        assert_eq!(ds.lux_semigroup_ratio, 280.0);
        assert!(ds.enable_async_kv_prefetch && ds.enable_boundary_cache);

        // Qwen3.8-FN (48L, 512E/10A)
        let q38 = plan_giant_hardware_budget(&GiantModelProfile::qwen38_fn(), &hw16).unwrap();
        assert_eq!(q38.kv_format, KvQuantFmt::K8V4);
        assert_eq!(q38.kva_split_layer, 36);
        assert_eq!(q38.total_routed_experts, 48 * 512);
        assert_eq!(q38.moe_tail_skip_k, Some(7));
        assert!(q38.vram_hot_expert_slots > 0);
        assert_eq!(q38.recommended_max_context, 262_144);
        assert_eq!(q38.lux_semigroup_ratio, 108.0);

        // Inkling-2-Mini (24L physical, 128E/8A): all 3072 experts fit on 16 GB -> keeps top_k=8;
        // on 12 GB experts spill to RAM -> Sync-Strata tail-skip activates (round(8 * 0.70) = 6).
        let ink = plan_giant_hardware_budget(&GiantModelProfile::inkling_2_mini(), &hw16).unwrap();
        assert_eq!(ink.kv_format, KvQuantFmt::K8V4);
        assert_eq!(ink.kva_split_layer, 18);
        assert_eq!(ink.total_routed_experts, 24 * 128);
        assert_eq!(ink.vram_hot_expert_slots, ink.total_routed_experts);
        assert_eq!(ink.moe_tail_skip_k, Some(8));
        assert_eq!(ink.recommended_max_context, 1_048_576);

        let hw12 = HardwareBudgetConfig {
            vram_gb: 12.0,
            ram_gb: 64.0,
            reserve_vram_gb: 1.5,
        };
        let ink12 = plan_giant_hardware_budget(&GiantModelProfile::inkling_2_mini(), &hw12).unwrap();
        assert!(ink12.vram_hot_expert_slots < ink12.total_routed_experts);
        assert_eq!(ink12.moe_tail_skip_k, Some(6));

        // Low-VRAM tiering (8 GB VRAM, 12 GB RAM -> k4, 128K cap, boundary cache disabled)
        let hw8 = HardwareBudgetConfig {
            vram_gb: 8.0,
            ram_gb: 12.0,
            reserve_vram_gb: 1.5,
        };
        let ds8 = plan_giant_hardware_budget(&GiantModelProfile::deepseek_v41(), &hw8).unwrap();
        assert_eq!(ds8.kv_format, KvQuantFmt::K4);
        assert_eq!(ds8.recommended_max_context, 131_072);
        assert!(!ds8.enable_boundary_cache);

        // Dense/Hybrid Qwen3.5-4B has no MoE tail skip
        let q35 = plan_giant_hardware_budget(&GiantModelProfile::qwen35_4b(), &hw16).unwrap();
        assert_eq!(q35.kva_split_layer, 24);
        assert_eq!(q35.moe_tail_skip_k, None);
        assert_eq!(q35.total_routed_experts, 0);
    }

    #[test]
    fn exstrata_gate_rejects_malformed_inputs_and_handles_zero_confident_positions() {
        let cfg = ExStrataGateConfig::default();
        assert!(evaluate_exstrata_gate(&[], &[], 4, None, &cfg).is_err());
        assert!(evaluate_exstrata_gate(&[1.0, 2.0], &[1.0], 2, None, &cfg).is_err());
        assert!(evaluate_exstrata_gate(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0], 2, None, &cfg).is_err());
        assert!(evaluate_exstrata_gate(&[f32::NAN, 0.0], &[0.0, 0.0], 2, None, &cfg).is_err());

        // Uniform logits over 4 classes -> max_p = 0.25 < 0.50 -> confident_count = 0, conf_top1 = 1.0
        let unif = vec![0.0f32; 4];
        let rep = evaluate_exstrata_gate(&unif, &unif, 4, None, &cfg).unwrap();
        assert!(rep.passed);
        assert_eq!(rep.confident_count, 0);
        assert_eq!(rep.confident_top1_agreement, 1.0);
        assert_eq!(rep.mean_kl_nats, 0.0);
    }
}

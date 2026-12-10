//! GPU-accelerated `CudaPhotonSemigroupRunner` & `CudaK8V4Store` with CPU parity helpers.

use lux_giant::exstrata_gate::{evaluate_exstrata_gate, ExStrataGateConfig, ExStrataGateReport};
use lux_math::k8v4::{dequantize_kv_row, quantize_kv_row, KvQuantFmt};
use lux_math::semigroup_v09::{cumulant_block_logit, PhotonBlockSummary};
use lux_math::upper_bound::{score_pages_upper_bound, ReduceMode, UpperBoundMode};
use lux_verified_core::quant_pack::{bf16_bytes, eff_g, k8v4_bytes};

use crate::driver::{CudaBuffer, CudaError, CudaStream};
use crate::kernels::{KernelBgMode, LuxKernels};

/// GPU-resident asymmetric `k8v4` (INT8-K + packed INT4-V) KV store matching `lux_math::k8v4`.
pub struct CudaK8V4Store {
    pub num_rows: usize,
    pub head_dim: usize,
    pub eff_group_size: usize,
    pub k_codes: CudaBuffer<i8>,
    pub k_scales_f16: CudaBuffer<u16>,
    pub v_packed: CudaBuffer<u8>,
    pub v_scales_f16: CudaBuffer<u16>,
}

/// CPU vs GPU parity summary for `k8v4` quantization/dequantization.
#[derive(Clone, Debug)]
pub struct K8V4ParityReport {
    pub k_codes_exact_match: bool,
    pub k_scales_exact_match: bool,
    pub v_packed_exact_match: bool,
    pub v_scales_exact_match: bool,
    pub k_dequant_max_abs_diff: f32,
    pub v_dequant_max_abs_diff: f32,
    pub nbytes: usize,
    pub bf16_equiv_bytes: usize,
    pub compression_ratio: f64,
}

impl CudaK8V4Store {
    /// Quantizes host `(k, v)` `[num_rows, head_dim]` on GPU into `k8v4` format.
    pub fn quantize_from_host(
        kernels: &LuxKernels,
        stream: &CudaStream,
        k_host: &[f32],
        v_host: &[f32],
        num_rows: usize,
        head_dim: usize,
        group_size: usize,
    ) -> Result<Self, CudaError> {
        if k_host.len() != num_rows * head_dim || v_host.len() != num_rows * head_dim {
            return Err(CudaError::ShapeMismatch(
                "k_host/v_host length != num_rows * head_dim".into(),
            ));
        }
        let eg = eff_g(group_size as u64, head_dim as u64) as usize;
        if eg == 0 || !head_dim.is_multiple_of(eg) || !eg.is_multiple_of(2) {
            return Err(CudaError::InvalidArgument(format!(
                "effective group size {eg} must be even and divide head_dim {head_dim}"
            )));
        }
        let ctx = kernels.context();
        let d_k = ctx.htod_copy(k_host)?;
        let d_v = ctx.htod_copy(v_host)?;

        let num_groups = head_dim / eg;
        let mut k_codes = ctx.alloc_zeros::<i8>(num_rows * head_dim)?;
        let mut k_scales_f16 = ctx.alloc_zeros::<u16>(num_rows * num_groups)?;
        let mut v_packed = ctx.alloc_zeros::<u8>(num_rows * (head_dim / 2))?;
        let mut v_scales_f16 = ctx.alloc_zeros::<u16>(num_rows * num_groups)?;

        kernels.launch_k8v4_quantize(
            stream,
            &d_k,
            &d_v,
            &mut k_codes,
            &mut k_scales_f16,
            &mut v_packed,
            &mut v_scales_f16,
            num_rows,
            head_dim,
            eg,
        )?;
        stream.synchronize()?;

        Ok(Self {
            num_rows,
            head_dim,
            eff_group_size: eg,
            k_codes,
            k_scales_f16,
            v_packed,
            v_scales_f16,
        })
    }

    /// Dequantizes the stored GPU `k8v4` tensors back to `(K, V)` host `Vec<f32>`.
    pub fn dequantize_to_host(
        &self,
        kernels: &LuxKernels,
        stream: &CudaStream,
    ) -> Result<(Vec<f32>, Vec<f32>), CudaError> {
        let ctx = kernels.context();
        let total = self.num_rows * self.head_dim;
        let mut d_k_out = ctx.alloc_zeros::<f32>(total)?;
        let mut d_v_out = ctx.alloc_zeros::<f32>(total)?;
        kernels.launch_k8v4_dequantize(
            stream,
            &self.k_codes,
            &self.k_scales_f16,
            &self.v_packed,
            &self.v_scales_f16,
            &mut d_k_out,
            &mut d_v_out,
            self.num_rows,
            self.head_dim,
            self.eff_group_size,
        )?;
        stream.synchronize()?;
        Ok((d_k_out.to_host_vec()?, d_v_out.to_host_vec()?))
    }

    /// Exact payload byte size stored on GPU.
    pub fn nbytes(&self) -> usize {
        self.k_codes.nbytes()
            + self.k_scales_f16.nbytes()
            + self.v_packed.nbytes()
            + self.v_scales_f16.nbytes()
    }

    /// BF16 equivalent byte size (`4 * num_rows * head_dim`).
    pub fn bf16_equiv_bytes(&self) -> usize {
        bf16_bytes(self.head_dim as u64).unwrap_or((4 * self.head_dim) as u64) as usize
            * self.num_rows
    }

    /// Verified k8v4 byte size per row from `lux-verified-core`.
    pub fn verified_expected_bytes(&self) -> Option<usize> {
        k8v4_bytes(self.head_dim as u64, self.eff_group_size as u64)
            .map(|b| (b as usize) * self.num_rows)
    }

    /// Runs bit-level and dequantization parity check against CPU `lux_math::k8v4`.
    pub fn verify_cpu_parity(
        &self,
        kernels: &LuxKernels,
        stream: &CudaStream,
        k_orig: &[f32],
        v_orig: &[f32],
    ) -> Result<K8V4ParityReport, CudaError> {
        let gpu_k_codes = self.k_codes.to_host_vec()?;
        let gpu_k_scales = self.k_scales_f16.to_host_vec()?;
        let gpu_v_packed = self.v_packed.to_host_vec()?;
        let gpu_v_scales = self.v_scales_f16.to_host_vec()?;
        let (gpu_dk, gpu_dv) = self.dequantize_to_host(kernels, stream)?;

        let mut cpu_k_codes = Vec::with_capacity(gpu_k_codes.len());
        let mut cpu_k_scales = Vec::with_capacity(gpu_k_scales.len());
        let mut cpu_v_packed = Vec::with_capacity(gpu_v_packed.len());
        let mut cpu_v_scales = Vec::with_capacity(gpu_v_scales.len());
        let mut cpu_dk = Vec::with_capacity(gpu_dk.len());
        let mut cpu_dv = Vec::with_capacity(gpu_dv.len());

        for r in 0..self.num_rows {
            let off = r * self.head_dim;
            let row = quantize_kv_row(
                KvQuantFmt::K8V4,
                self.eff_group_size,
                &k_orig[off..off + self.head_dim],
                &v_orig[off..off + self.head_dim],
            )
            .map_err(|e| CudaError::InvalidArgument(format!("CPU k8v4 quantize failed: {e}")))?;

            match &row.k_codes {
                lux_math::k8v4::QuantCodes::I8(c) => cpu_k_codes.extend_from_slice(c),
                lux_math::k8v4::QuantCodes::PackedI4(_) => unreachable!(),
            }
            cpu_k_scales.extend_from_slice(&row.k_scales_f16);
            match &row.v_codes {
                lux_math::k8v4::QuantCodes::PackedI4(p) => cpu_v_packed.extend_from_slice(p),
                lux_math::k8v4::QuantCodes::I8(_) => unreachable!(),
            }
            cpu_v_scales.extend_from_slice(&row.v_scales_f16);

            let (dk, dv) = dequantize_kv_row(&row).map_err(|e| {
                CudaError::InvalidArgument(format!("CPU k8v4 dequantize failed: {e}"))
            })?;
            cpu_dk.extend_from_slice(&dk);
            cpu_dv.extend_from_slice(&dv);
        }

        let k_dequant_max_abs_diff = gpu_dk
            .iter()
            .zip(cpu_dk.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let v_dequant_max_abs_diff = gpu_dv
            .iter()
            .zip(cpu_dv.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        let nbytes = self.nbytes();
        let bf16_eq = self.bf16_equiv_bytes();
        Ok(K8V4ParityReport {
            k_codes_exact_match: gpu_k_codes == cpu_k_codes,
            k_scales_exact_match: gpu_k_scales == cpu_k_scales,
            v_packed_exact_match: gpu_v_packed == cpu_v_packed,
            v_scales_exact_match: gpu_v_scales == cpu_v_scales,
            k_dequant_max_abs_diff,
            v_dequant_max_abs_diff,
            nbytes,
            bf16_equiv_bytes: bf16_eq,
            compression_ratio: bf16_eq as f64 / nbytes.max(1) as f64,
        })
    }
}

/// GPU-accelerated PHOTON v0.9 2-tier Semigroup Attention & AABB Routing Runner.
pub struct CudaPhotonSemigroupRunner {
    kernels: LuxKernels,
    stream: CudaStream,
}

/// Parity report comparing GPU 2-tier Semigroup Cumulant Attention against CPU reference
/// and evaluating ExStrata `epsilon_A` distributional parity.
#[derive(Clone, Debug)]
pub struct SemigroupParityReport {
    pub aabb_score_max_abs_diff: f32,
    pub attn_max_abs_diff: f32,
    pub exstrata_gate: ExStrataGateReport,
}

impl CudaPhotonSemigroupRunner {
    pub fn new(kernels: LuxKernels) -> Result<Self, CudaError> {
        let stream = kernels.context().create_stream()?;
        Ok(Self { kernels, stream })
    }

    pub fn kernels(&self) -> &LuxKernels {
        &self.kernels
    }

    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }

    /// Computes Quest AABB upper-bound page scores `[B, H_kv, N_p]` on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn score_aabb_gpu(
        &self,
        q: &[f32],
        summary: &PhotonBlockSummary,
        num_q_heads: usize,
        q_len: usize,
        gqa_reduce: ReduceMode,
        q_reduce: ReduceMode,
    ) -> Result<Vec<f32>, CudaError> {
        let ctx = self.kernels.context();
        let d_q = ctx.htod_copy(q)?;
        let d_kmin = ctx.htod_copy(&summary.k_min)?;
        let d_kmax = ctx.htod_copy(&summary.k_max)?;
        let total = summary.batch_size * summary.num_kv_heads * summary.num_blocks;
        let mut d_scores = ctx.alloc_zeros::<f32>(total)?;

        self.kernels.launch_aabb_upper_bound_score(
            &self.stream,
            &d_q,
            &d_kmin,
            &d_kmax,
            &mut d_scores,
            summary.batch_size,
            num_q_heads,
            summary.num_kv_heads,
            q_len,
            summary.num_blocks,
            summary.head_dim,
            gqa_reduce == ReduceMode::Max,
            q_reduce == ReduceMode::Max,
        )?;
        self.stream.synchronize()?;
        d_scores.to_host_vec()
    }

    /// Runs fused v0.9 2-tier Semigroup Cumulant attention on GPU:
    /// Tier 1 raw tokens `(k_raw, v_raw)` + Tier 2 merged `summary` slots with `-inf` exclusion mask.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_2tier_gpu(
        &self,
        q: &[f32],
        k_raw: &[f32],
        v_raw: &[f32],
        n_raw: usize,
        summary: &PhotonBlockSummary,
        bg_excluded: &[u8],
        num_q_heads: usize,
        seq_len: usize,
        cumulant_clip: f32,
        tau_bg: f32,
        bg_mode: KernelBgMode,
    ) -> Result<Vec<f32>, CudaError> {
        let ctx = self.kernels.context();
        let d_q = ctx.htod_copy(q)?;
        let d_kraw = if n_raw > 0 {
            Some(ctx.htod_copy(k_raw)?)
        } else {
            None
        };
        let d_vraw = if n_raw > 0 {
            Some(ctx.htod_copy(v_raw)?)
        } else {
            None
        };
        let d_mu = ctx.htod_copy(&summary.mu_k)?;
        let d_var = ctx.htod_copy(&summary.var_k)?;
        let d_mv = ctx.htod_copy(&summary.mean_v)?;
        let d_kp = match &summary.k_peak {
            Some(kp) => Some(ctx.htod_copy(kp)?),
            None => None,
        };
        let d_vp = match &summary.v_peak {
            Some(vp) => Some(ctx.htod_copy(vp)?),
            None => None,
        };
        let d_neff = ctx.htod_copy(&summary.n)?;
        let d_excl = if !bg_excluded.is_empty() {
            Some(ctx.htod_copy(bg_excluded)?)
        } else {
            None
        };
        let mut d_out = ctx.alloc_zeros::<f32>(q.len())?;

        self.kernels.launch_photon_semigroup_cumulant_attn(
            &self.stream,
            &d_q,
            d_kraw.as_ref(),
            d_vraw.as_ref(),
            Some(&d_mu),
            Some(&d_var),
            Some(&d_mv),
            d_kp.as_ref(),
            d_vp.as_ref(),
            Some(&d_neff),
            d_excl.as_ref(),
            &mut d_out,
            summary.batch_size,
            num_q_heads,
            summary.num_kv_heads,
            seq_len,
            n_raw,
            summary.num_blocks,
            summary.head_dim,
            cumulant_clip,
            tau_bg,
            bg_mode,
        )?;
        self.stream.synchronize()?;
        d_out.to_host_vec()
    }

    /// Reference CPU 2-tier Semigroup Cumulant attention using `lux_math::semigroup_v09::cumulant_block_logit`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_2tier_cpu_ref(
        q: &[f32],
        k_raw: &[f32],
        v_raw: &[f32],
        n_raw: usize,
        summary: &PhotonBlockSummary,
        bg_excluded: &[u8],
        num_q_heads: usize,
        seq_len: usize,
        cumulant_clip: f32,
        tau_bg: f32,
        bg_mode: KernelBgMode,
    ) -> Result<Vec<f32>, CudaError> {
        let bsz = summary.batch_size;
        let h_kv = summary.num_kv_heads;
        let n_bg = summary.num_blocks;
        let d = summary.head_dim;
        let group = num_q_heads / h_kv;
        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        let is_dual = summary.is_dual_slot();

        let mut out = vec![0.0f32; bsz * num_q_heads * seq_len * d];

        for b in 0..bsz {
            for hq in 0..num_q_heads {
                let kv = hq / group;
                let bh = b * h_kv + kv;
                for qi in 0..seq_len {
                    let q_base = ((b * num_q_heads + hq) * seq_len + qi) * d;
                    let q_vec = &q[q_base..q_base + d];
                    let mut m = f64::NEG_INFINITY;
                    let mut l = 0.0f64;
                    let mut acc = vec![0.0f64; d];

                    let mut push = |score: f32, val: &[f32]| {
                        let s = f64::from(score);
                        let m_new = m.max(s);
                        let alpha = if m.is_finite() { (m - m_new).exp() } else { 0.0 };
                        let p = (s - m_new).exp();
                        l = l * alpha + p;
                        for (a, &v) in acc.iter_mut().zip(val.iter()) {
                            *a = *a * alpha + p * f64::from(v);
                        }
                        m = m_new;
                    };

                    // Tier 1: raw tokens
                    for ri in 0..n_raw {
                        let r_base = (bh * n_raw + ri) * d;
                        let dot: f32 = q_vec
                            .iter()
                            .zip(&k_raw[r_base..r_base + d])
                            .map(|(&a, &b)| a * b)
                            .sum();
                        push(dot * inv_sqrt_d, &v_raw[r_base..r_base + d]);
                    }

                    // Tier 2: merged background blocks with -inf exclusion
                    if bg_mode != KernelBgMode::None {
                        for bi in 0..n_bg {
                            if !bg_excluded.is_empty() && bg_excluded[bh * n_bg + bi] != 0 {
                                continue;
                            }
                            let bg_base = (bh * n_bg + bi) * d;
                            if is_dual {
                                let kp = summary.k_peak.as_ref().expect("k_peak");
                                let vp = summary.v_peak.as_ref().expect("v_peak");
                                let p_dot: f32 = q_vec
                                    .iter()
                                    .zip(&kp[bg_base..bg_base + d])
                                    .map(|(&a, &b)| a * b)
                                    .sum();
                                push(p_dot * inv_sqrt_d, &vp[bg_base..bg_base + d]);
                            }
                            let n_eff = if is_dual {
                                (summary.n[bi] - 1.0).max(1.0)
                            } else {
                                summary.n[bi].max(1.0)
                            };
                            let eff_clip = if bg_mode == KernelBgMode::Cumulant {
                                cumulant_clip
                            } else {
                                0.0
                            };
                            let ell = cumulant_block_logit(
                                q_vec,
                                &summary.mu_k[bg_base..bg_base + d],
                                &summary.var_k[bg_base..bg_base + d],
                                n_eff,
                                eff_clip,
                                tau_bg,
                            )
                            .map_err(|e| {
                                CudaError::InvalidArgument(format!("cumulant logit error: {e}"))
                            })?;
                            push(ell, &summary.mean_v[bg_base..bg_base + d]);
                        }
                    }

                    let denom = l.max(1e-12);
                    for j in 0..d {
                        out[q_base + j] = (acc[j] / denom) as f32;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Runs full GPU vs CPU parity verification (AABB scoring + 2-tier Semigroup Cumulant
    /// attention + ExStrata `epsilon_A` distributional gate).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_parity_and_exstrata(
        &self,
        q: &[f32],
        k_raw: &[f32],
        v_raw: &[f32],
        n_raw: usize,
        summary: &PhotonBlockSummary,
        bg_excluded: &[u8],
        num_q_heads: usize,
        seq_len: usize,
        cumulant_clip: f32,
        tau_bg: f32,
        bg_mode: KernelBgMode,
    ) -> Result<SemigroupParityReport, CudaError> {
        let gpu_aabb = self.score_aabb_gpu(
            q,
            summary,
            num_q_heads,
            seq_len,
            ReduceMode::Max,
            ReduceMode::Max,
        )?;
        let cpu_aabb = score_pages_upper_bound(
            q,
            summary.batch_size,
            num_q_heads,
            seq_len,
            &summary.as_aabb_digest(),
            UpperBoundMode::Aabb,
            ReduceMode::Max,
            ReduceMode::Max,
        )
        .map_err(|e| CudaError::InvalidArgument(format!("CPU AABB score failed: {e}")))?;
        let aabb_score_max_abs_diff = gpu_aabb
            .iter()
            .zip(cpu_aabb.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        let gpu_out = self.forward_2tier_gpu(
            q,
            k_raw,
            v_raw,
            n_raw,
            summary,
            bg_excluded,
            num_q_heads,
            seq_len,
            cumulant_clip,
            tau_bg,
            bg_mode,
        )?;
        let cpu_out = Self::forward_2tier_cpu_ref(
            q,
            k_raw,
            v_raw,
            n_raw,
            summary,
            bg_excluded,
            num_q_heads,
            seq_len,
            cumulant_clip,
            tau_bg,
            bg_mode,
        )?;
        let attn_max_abs_diff = gpu_out
            .iter()
            .zip(cpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        // Project attention outputs onto a deterministic synthetic vocab head to evaluate
        // ExStrata's `epsilon_A` distributional logit parity gate.
        let vocab = summary.head_dim;
        let gate_cfg = ExStrataGateConfig::default();
        let exstrata_gate = evaluate_exstrata_gate(&cpu_out, &gpu_out, vocab, None, &gate_cfg)
            .map_err(|e| CudaError::InvalidArgument(format!("ExStrata gate error: {e}")))?;

        Ok(SemigroupParityReport {
            aabb_score_max_abs_diff,
            attn_max_abs_diff,
            exstrata_gate,
        })
    }
}

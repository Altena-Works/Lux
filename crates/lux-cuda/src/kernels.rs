//! Safe typed launchers for every CUDA PTX kernel in `kernels/lux_kernels.cu`.
//!
//! Zero `unsafe` code here — all Driver API FFI is encapsulated in [`crate::driver`].

use crate::driver::{
    CudaBuffer, CudaContext, CudaError, CudaFunction, CudaModule, CudaStream, KernelArg,
};

/// Embedded PTX compiled from `kernels/lux_kernels.cu` at build time (`-arch=compute_80 -O3`).
pub const LUX_KERNELS_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/lux_kernels.ptx"));

/// Bias layout mode for [`LuxKernels::launch_gqa_folded_attention`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiasMode {
    None = 0,
    BatchHeadQueryKey = 1,
    BatchQueryKey = 2,
    BatchKey = 3,
    KeyOnly = 4,
}

impl BiasMode {
    pub fn infer(
        bias_len: usize,
        batch_size: usize,
        num_q_heads: usize,
        seq_len: usize,
        kv_len: usize,
    ) -> Result<Self, CudaError> {
        if bias_len == batch_size * num_q_heads * seq_len * kv_len {
            Ok(Self::BatchHeadQueryKey)
        } else if bias_len == batch_size * seq_len * kv_len {
            Ok(Self::BatchQueryKey)
        } else if bias_len == batch_size * kv_len {
            Ok(Self::BatchKey)
        } else if bias_len == kv_len {
            Ok(Self::KeyOnly)
        } else {
            Err(CudaError::ShapeMismatch(format!(
                "bias len {bias_len} does not match B*H_q*Q*K, B*Q*K, B*K, or K"
            )))
        }
    }
}

/// Background mode for `photon_semigroup_cumulant_attn_f32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelBgMode {
    None = 0,
    Jensen = 1,
    Cumulant = 2,
}

/// Loaded handle to all compiled Lux CUDA kernels on a [`CudaContext`].
#[derive(Clone)]
pub struct LuxKernels {
    ctx: CudaContext,
    _module: CudaModule,
    f_gqa_folded: CudaFunction,
    f_semigroup_cumulant: CudaFunction,
    f_aabb_score: CudaFunction,
    f_k8v4_quant: CudaFunction,
    f_k8v4_dequant: CudaFunction,
    f_deltanet_step: CudaFunction,
    f_rmsnorm: CudaFunction,
    f_swiglu: CudaFunction,
    f_rope_partial: CudaFunction,
    f_gemv: CudaFunction,
    f_residual_add: CudaFunction,
}

impl LuxKernels {
    /// Returns true if non-empty PTX was compiled into this binary.
    pub fn ptx_available() -> bool {
        !LUX_KERNELS_PTX.trim().is_empty()
    }

    /// Returns the byte length of the embedded PTX payload.
    pub fn ptx_bytes() -> usize {
        LUX_KERNELS_PTX.len()
    }

    /// Loads `lux_kernels.ptx` into the given [`CudaContext`] and resolves every kernel symbol.
    pub fn load(ctx: &CudaContext) -> Result<Self, CudaError> {
        let module = ctx.load_ptx(LUX_KERNELS_PTX)?;
        Ok(Self {
            ctx: ctx.clone(),
            f_gqa_folded: module.function("gqa_folded_attention_f32")?,
            f_semigroup_cumulant: module.function("photon_semigroup_cumulant_attn_f32")?,
            f_aabb_score: module.function("aabb_upper_bound_score_f32")?,
            f_k8v4_quant: module.function("k8v4_quantize_f32")?,
            f_k8v4_dequant: module.function("k8v4_dequantize_f32")?,
            f_deltanet_step: module.function("deltanet_fused_kq_step_f32")?,
            f_rmsnorm: module.function("rmsnorm_f32")?,
            f_swiglu: module.function("swiglu_f32")?,
            f_rope_partial: module.function("rope_partial_f32")?,
            f_gemv: module.function("gemv_f32")?,
            f_residual_add: module.function("residual_add_f32")?,
            _module: module,
        })
    }

    pub fn context(&self) -> &CudaContext {
        &self.ctx
    }

    // -----------------------------------------------------------------------
    // 1. P3 GQA-Folded Zero-Copy Online-Softmax Attention
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_folded_attention(
        &self,
        stream: &CudaStream,
        q: &CudaBuffer<f32>,
        k: &CudaBuffer<f32>,
        v: &CudaBuffer<f32>,
        bias: Option<&CudaBuffer<f32>>,
        bias_mode: BiasMode,
        slot_idx: Option<&CudaBuffer<i64>>,
        col_ids: Option<&CudaBuffer<i64>>,
        out: &mut CudaBuffer<f32>,
        batch_size: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        seq_len: usize,
        kv_len: usize,
        head_dim: usize,
    ) -> Result<(), CudaError> {
        if batch_size == 0
            || num_q_heads == 0
            || num_kv_heads == 0
            || seq_len == 0
            || kv_len == 0
            || head_dim == 0
        {
            return Err(CudaError::InvalidArgument(
                "all GQA dimensions must be > 0".into(),
            ));
        }
        if !num_q_heads.is_multiple_of(num_kv_heads) {
            return Err(CudaError::InvalidArgument(
                "num_q_heads must be divisible by num_kv_heads".into(),
            ));
        }
        if head_dim > 1024 {
            return Err(CudaError::InvalidArgument(
                "head_dim > 1024 is not supported by gqa_folded_attention_f32".into(),
            ));
        }
        let q_expected = batch_size * num_q_heads * seq_len * head_dim;
        let kv_expected = batch_size * num_kv_heads * kv_len * head_dim;
        if q.len() != q_expected || out.len() != q_expected {
            return Err(CudaError::ShapeMismatch(
                "q/out length != B * H_q * Q * D".into(),
            ));
        }
        if k.len() != kv_expected || v.len() != kv_expected {
            return Err(CudaError::ShapeMismatch(
                "k/v length != B * H_kv * K * D".into(),
            ));
        }
        let total_rows = (batch_size * num_q_heads * seq_len) as u32;
        let args = [
            KernelArg::buffer(q),
            KernelArg::buffer(k),
            KernelArg::buffer(v),
            KernelArg::opt_buffer(bias),
            KernelArg::opt_buffer(slot_idx),
            KernelArg::opt_buffer(col_ids),
            KernelArg::buffer(out),
            KernelArg::I32(batch_size as i32),
            KernelArg::I32(num_q_heads as i32),
            KernelArg::I32(num_kv_heads as i32),
            KernelArg::I32(seq_len as i32),
            KernelArg::I32(kv_len as i32),
            KernelArg::I32(head_dim as i32),
            KernelArg::I32(bias_mode as i32),
        ];
        self.f_gqa_folded
            .launch([total_rows, 1, 1], [128, 1, 1], 0, stream, &args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_folded_attention_host(
        &self,
        stream: &CudaStream,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        bias: Option<&[f32]>,
        slot_idx: Option<&[i64]>,
        col_ids: Option<&[i64]>,
        batch_size: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        seq_len: usize,
        kv_len: usize,
        head_dim: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let d_q = self.ctx.htod_copy(q)?;
        let d_k = self.ctx.htod_copy(k)?;
        let d_v = self.ctx.htod_copy(v)?;
        let (d_bias, b_mode) = match bias {
            Some(b) => (
                Some(self.ctx.htod_copy(b)?),
                BiasMode::infer(b.len(), batch_size, num_q_heads, seq_len, kv_len)?,
            ),
            None => (None, BiasMode::None),
        };
        let d_slot = match slot_idx {
            Some(s) => Some(self.ctx.htod_copy(s)?),
            None => None,
        };
        let d_col = match col_ids {
            Some(c) => Some(self.ctx.htod_copy(c)?),
            None => None,
        };
        let mut d_out = self.ctx.alloc_zeros::<f32>(q.len())?;
        self.launch_gqa_folded_attention(
            stream,
            &d_q,
            &d_k,
            &d_v,
            d_bias.as_ref(),
            b_mode,
            d_slot.as_ref(),
            d_col.as_ref(),
            &mut d_out,
            batch_size,
            num_q_heads,
            num_kv_heads,
            seq_len,
            kv_len,
            head_dim,
        )?;
        stream.synchronize()?;
        d_out.to_host_vec()
    }

    // -----------------------------------------------------------------------
    // 2. PHOTON v0.9 2-Tier Semigroup Cumulant Attention
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn launch_photon_semigroup_cumulant_attn(
        &self,
        stream: &CudaStream,
        q: &CudaBuffer<f32>,
        k_raw: Option<&CudaBuffer<f32>>,
        v_raw: Option<&CudaBuffer<f32>>,
        mu_k: Option<&CudaBuffer<f32>>,
        var_k: Option<&CudaBuffer<f32>>,
        mean_v: Option<&CudaBuffer<f32>>,
        k_peak: Option<&CudaBuffer<f32>>,
        v_peak: Option<&CudaBuffer<f32>>,
        bg_n_eff: Option<&CudaBuffer<f32>>,
        bg_excluded: Option<&CudaBuffer<u8>>,
        out: &mut CudaBuffer<f32>,
        batch_size: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        seq_len: usize,
        n_raw: usize,
        n_bg: usize,
        head_dim: usize,
        cumulant_clip: f32,
        tau_bg: f32,
        bg_mode: KernelBgMode,
    ) -> Result<(), CudaError> {
        if batch_size == 0
            || num_q_heads == 0
            || num_kv_heads == 0
            || seq_len == 0
            || head_dim == 0
            || !num_q_heads.is_multiple_of(num_kv_heads)
        {
            return Err(CudaError::InvalidArgument(
                "invalid semigroup attention dimensions".into(),
            ));
        }
        if head_dim > 1024 {
            return Err(CudaError::InvalidArgument(
                "head_dim > 1024 not supported".into(),
            ));
        }
        let total_rows = (batch_size * num_q_heads * seq_len) as u32;
        let args = [
            KernelArg::buffer(q),
            KernelArg::opt_buffer(k_raw),
            KernelArg::opt_buffer(v_raw),
            KernelArg::opt_buffer(mu_k),
            KernelArg::opt_buffer(var_k),
            KernelArg::opt_buffer(mean_v),
            KernelArg::opt_buffer(k_peak),
            KernelArg::opt_buffer(v_peak),
            KernelArg::opt_buffer(bg_n_eff),
            KernelArg::opt_buffer(bg_excluded),
            KernelArg::buffer(out),
            KernelArg::I32(batch_size as i32),
            KernelArg::I32(num_q_heads as i32),
            KernelArg::I32(num_kv_heads as i32),
            KernelArg::I32(seq_len as i32),
            KernelArg::I32(n_raw as i32),
            KernelArg::I32(n_bg as i32),
            KernelArg::I32(head_dim as i32),
            KernelArg::F32(cumulant_clip),
            KernelArg::F32(tau_bg),
            KernelArg::I32(bg_mode as i32),
        ];
        self.f_semigroup_cumulant
            .launch([total_rows, 1, 1], [128, 1, 1], 0, stream, &args)
    }

    // -----------------------------------------------------------------------
    // 3. Quest AABB Upper-Bound Page Scoring
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn launch_aabb_upper_bound_score(
        &self,
        stream: &CudaStream,
        q: &CudaBuffer<f32>,
        k_min: &CudaBuffer<f32>,
        k_max: &CudaBuffer<f32>,
        scores: &mut CudaBuffer<f32>,
        batch_size: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        q_len: usize,
        num_pages: usize,
        head_dim: usize,
        gqa_reduce_max: bool,
        q_reduce_max: bool,
    ) -> Result<(), CudaError> {
        let total = batch_size * num_kv_heads * num_pages;
        if total == 0 || head_dim == 0 || q_len == 0 || !num_q_heads.is_multiple_of(num_kv_heads) {
            return Err(CudaError::InvalidArgument(
                "invalid AABB upper-bound dimensions".into(),
            ));
        }
        if scores.len() != total {
            return Err(CudaError::ShapeMismatch(
                "scores length != B * H_kv * N_p".into(),
            ));
        }
        let block = 256u32;
        let grid = (total as u32).div_ceil(block);
        let args = [
            KernelArg::buffer(q),
            KernelArg::buffer(k_min),
            KernelArg::buffer(k_max),
            KernelArg::buffer(scores),
            KernelArg::I32(batch_size as i32),
            KernelArg::I32(num_q_heads as i32),
            KernelArg::I32(num_kv_heads as i32),
            KernelArg::I32(q_len as i32),
            KernelArg::I32(num_pages as i32),
            KernelArg::I32(head_dim as i32),
            KernelArg::I32(i32::from(gqa_reduce_max)),
            KernelArg::I32(i32::from(q_reduce_max)),
        ];
        self.f_aabb_score
            .launch([grid, 1, 1], [block, 1, 1], 0, stream, &args)
    }

    // -----------------------------------------------------------------------
    // 4. Asymmetric k8v4 Quantize & Dequantize
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn launch_k8v4_quantize(
        &self,
        stream: &CudaStream,
        k_in: &CudaBuffer<f32>,
        v_in: &CudaBuffer<f32>,
        k_codes: &mut CudaBuffer<i8>,
        k_scales: &mut CudaBuffer<u16>,
        v_packed: &mut CudaBuffer<u8>,
        v_scales: &mut CudaBuffer<u16>,
        num_rows: usize,
        head_dim: usize,
        group_size: usize,
    ) -> Result<(), CudaError> {
        if num_rows == 0
            || head_dim == 0
            || group_size == 0
            || !head_dim.is_multiple_of(group_size)
            || !group_size.is_multiple_of(2)
        {
            return Err(CudaError::InvalidArgument(
                "k8v4 requires num_rows>0, group_size even and dividing head_dim".into(),
            ));
        }
        let num_groups = head_dim / group_size;
        let total_groups = num_rows * num_groups;
        if k_in.len() != num_rows * head_dim
            || v_in.len() != num_rows * head_dim
            || k_codes.len() != num_rows * head_dim
            || k_scales.len() != total_groups
            || v_packed.len() != num_rows * (head_dim / 2)
            || v_scales.len() != total_groups
        {
            return Err(CudaError::ShapeMismatch(
                "k8v4_quantize buffer shape mismatch".into(),
            ));
        }
        let block = 128u32;
        let grid = (total_groups as u32).div_ceil(block);
        let args = [
            KernelArg::buffer(k_in),
            KernelArg::buffer(v_in),
            KernelArg::buffer(k_codes),
            KernelArg::buffer(k_scales),
            KernelArg::buffer(v_packed),
            KernelArg::buffer(v_scales),
            KernelArg::I32(num_rows as i32),
            KernelArg::I32(head_dim as i32),
            KernelArg::I32(group_size as i32),
        ];
        self.f_k8v4_quant
            .launch([grid, 1, 1], [block, 1, 1], 0, stream, &args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_k8v4_dequantize(
        &self,
        stream: &CudaStream,
        k_codes: &CudaBuffer<i8>,
        k_scales: &CudaBuffer<u16>,
        v_packed: &CudaBuffer<u8>,
        v_scales: &CudaBuffer<u16>,
        k_out: &mut CudaBuffer<f32>,
        v_out: &mut CudaBuffer<f32>,
        num_rows: usize,
        head_dim: usize,
        group_size: usize,
    ) -> Result<(), CudaError> {
        let total = num_rows * head_dim;
        if total == 0 || group_size == 0 || !head_dim.is_multiple_of(group_size) {
            return Err(CudaError::InvalidArgument(
                "invalid k8v4_dequantize dimensions".into(),
            ));
        }
        let block = 256u32;
        let grid = (total as u32).div_ceil(block);
        let args = [
            KernelArg::buffer(k_codes),
            KernelArg::buffer(k_scales),
            KernelArg::buffer(v_packed),
            KernelArg::buffer(v_scales),
            KernelArg::buffer(k_out),
            KernelArg::buffer(v_out),
            KernelArg::I32(num_rows as i32),
            KernelArg::I32(head_dim as i32),
            KernelArg::I32(group_size as i32),
        ];
        self.f_k8v4_dequant
            .launch([grid, 1, 1], [block, 1, 1], 0, stream, &args)
    }

    // -----------------------------------------------------------------------
    // 5. Fused [k, q] 1-GEMV Gated DeltaNet Recurrent Step
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn launch_deltanet_fused_kq_step(
        &self,
        stream: &CudaStream,
        query: &CudaBuffer<f32>,
        key: &CudaBuffer<f32>,
        value: &CudaBuffer<f32>,
        g: &CudaBuffer<f32>,
        beta: &CudaBuffer<f32>,
        state: &mut CudaBuffer<f32>,
        out: &mut CudaBuffer<f32>,
        ring_rec_buf: Option<&mut CudaBuffer<f32>>,
        batch_size: usize,
        seq_len: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        k_head_dim: usize,
        v_head_dim: usize,
        use_qk_l2norm: bool,
        ring_slots: usize,
    ) -> Result<(), CudaError> {
        if batch_size == 0
            || seq_len == 0
            || num_k_heads == 0
            || num_v_heads == 0
            || k_head_dim == 0
            || v_head_dim == 0
            || !num_v_heads.is_multiple_of(num_k_heads)
        {
            return Err(CudaError::InvalidArgument(
                "invalid DeltaNet kernel dimensions".into(),
            ));
        }
        let state_len = batch_size * num_v_heads * k_head_dim * v_head_dim;
        if state.len() != state_len {
            return Err(CudaError::ShapeMismatch(
                "DeltaNet state length != B * H_v * D_k * D_v".into(),
            ));
        }
        let ring_ptr = match ring_rec_buf {
            Some(buf) => {
                if buf.len() < ring_slots * state_len {
                    return Err(CudaError::ShapeMismatch(
                        "DeltaNet ring buffer smaller than ring_slots * state_len".into(),
                    ));
                }
                KernelArg::Ptr(buf.device_ptr())
            }
            None => KernelArg::null_ptr(),
        };
        let smem_bytes = ((256 + 2 * k_head_dim) * std::mem::size_of::<f32>()) as u32;
        let total_bh = (batch_size * num_v_heads) as u32;
        let args = [
            KernelArg::buffer(query),
            KernelArg::buffer(key),
            KernelArg::buffer(value),
            KernelArg::buffer(g),
            KernelArg::buffer(beta),
            KernelArg::buffer(state),
            KernelArg::buffer(out),
            ring_ptr,
            KernelArg::I32(batch_size as i32),
            KernelArg::I32(seq_len as i32),
            KernelArg::I32(num_k_heads as i32),
            KernelArg::I32(num_v_heads as i32),
            KernelArg::I32(k_head_dim as i32),
            KernelArg::I32(v_head_dim as i32),
            KernelArg::I32(i32::from(use_qk_l2norm)),
            KernelArg::I32(ring_slots as i32),
        ];
        self.f_deltanet_step
            .launch([total_bh, 1, 1], [128, 1, 1], smem_bytes, stream, &args)
    }

    // -----------------------------------------------------------------------
    // 6. Core Static-Graph Decode Kernels
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rmsnorm(
        &self,
        stream: &CudaStream,
        x: &CudaBuffer<f32>,
        weight: &CudaBuffer<f32>,
        out: &mut CudaBuffer<f32>,
        rows: usize,
        dim: usize,
        eps: f32,
        zero_centered: bool,
    ) -> Result<(), CudaError> {
        if rows == 0 || dim == 0 || x.len() != rows * dim || weight.len() != dim || out.len() != rows * dim {
            return Err(CudaError::ShapeMismatch("rmsnorm shape mismatch".into()));
        }
        let args = [
            KernelArg::buffer(x),
            KernelArg::buffer(weight),
            KernelArg::buffer(out),
            KernelArg::I32(rows as i32),
            KernelArg::I32(dim as i32),
            KernelArg::F32(eps),
            KernelArg::I32(i32::from(zero_centered)),
        ];
        self.f_rmsnorm
            .launch([rows as u32, 1, 1], [128, 1, 1], 0, stream, &args)
    }

    pub fn launch_swiglu(
        &self,
        stream: &CudaStream,
        gate: &CudaBuffer<f32>,
        up: &CudaBuffer<f32>,
        out: &mut CudaBuffer<f32>,
    ) -> Result<(), CudaError> {
        let n = gate.len();
        if n == 0 || up.len() != n || out.len() != n {
            return Err(CudaError::ShapeMismatch("swiglu buffer length mismatch".into()));
        }
        let block = 256u32;
        let grid = (n as u32).div_ceil(block);
        let args = [
            KernelArg::buffer(gate),
            KernelArg::buffer(up),
            KernelArg::buffer(out),
            KernelArg::I32(n as i32),
        ];
        self.f_swiglu
            .launch([grid, 1, 1], [block, 1, 1], 0, stream, &args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_rope_partial(
        &self,
        stream: &CudaStream,
        x: &CudaBuffer<f32>,
        positions: &CudaBuffer<f64>,
        omega: &CudaBuffer<f64>,
        out: &mut CudaBuffer<f32>,
        num_vecs: usize,
        head_dim: usize,
        rotary_dim: usize,
    ) -> Result<(), CudaError> {
        if num_vecs == 0
            || head_dim == 0
            || rotary_dim > head_dim
            || !rotary_dim.is_multiple_of(2)
            || x.len() != num_vecs * head_dim
            || out.len() != num_vecs * head_dim
            || positions.len() != num_vecs
            || omega.len() != rotary_dim / 2
        {
            return Err(CudaError::ShapeMismatch("rope_partial shape mismatch".into()));
        }
        let total = num_vecs * head_dim;
        let block = 256u32;
        let grid = (total as u32).div_ceil(block);
        let args = [
            KernelArg::buffer(x),
            KernelArg::buffer(positions),
            KernelArg::buffer(omega),
            KernelArg::buffer(out),
            KernelArg::I32(num_vecs as i32),
            KernelArg::I32(head_dim as i32),
            KernelArg::I32(rotary_dim as i32),
        ];
        self.f_rope_partial
            .launch([grid, 1, 1], [block, 1, 1], 0, stream, &args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_gemv(
        &self,
        stream: &CudaStream,
        x: &CudaBuffer<f32>,
        weight: &CudaBuffer<f32>,
        bias: Option<&CudaBuffer<f32>>,
        out: &mut CudaBuffer<f32>,
        rows: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<(), CudaError> {
        if rows == 0
            || out_features == 0
            || in_features == 0
            || x.len() != rows * in_features
            || weight.len() != out_features * in_features
            || out.len() != rows * out_features
        {
            return Err(CudaError::ShapeMismatch("gemv shape mismatch".into()));
        }
        if let Some(b) = bias {
            if b.len() != out_features {
                return Err(CudaError::ShapeMismatch("gemv bias length mismatch".into()));
            }
        }
        let args = [
            KernelArg::buffer(x),
            KernelArg::buffer(weight),
            KernelArg::opt_buffer(bias),
            KernelArg::buffer(out),
            KernelArg::I32(rows as i32),
            KernelArg::I32(out_features as i32),
            KernelArg::I32(in_features as i32),
        ];
        self.f_gemv.launch(
            [out_features as u32, rows as u32, 1],
            [128, 1, 1],
            0,
            stream,
            &args,
        )
    }

    pub fn launch_residual_add(
        &self,
        stream: &CudaStream,
        a: &CudaBuffer<f32>,
        b: &CudaBuffer<f32>,
        out: &mut CudaBuffer<f32>,
    ) -> Result<(), CudaError> {
        let n = a.len();
        if n == 0 || b.len() != n || out.len() != n {
            return Err(CudaError::ShapeMismatch(
                "residual_add buffer length mismatch".into(),
            ));
        }
        let block = 256u32;
        let grid = (n as u32).div_ceil(block);
        let args = [
            KernelArg::buffer(a),
            KernelArg::buffer(b),
            KernelArg::buffer(out),
            KernelArg::I32(n as i32),
        ];
        self.f_residual_add
            .launch([grid, 1, 1], [block, 1, 1], 0, stream, &args)
    }
}

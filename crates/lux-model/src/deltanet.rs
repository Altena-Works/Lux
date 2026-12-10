//! Pure-Rust CPU Gated DeltaNet kernels:
//! - [`fast_deltanet_prefill`]: Batched-TRSM chunked prefill (`src/photon_r/torch_core/fast_deltanet.py`).
//! - [`deltanet_recurrent_step_inplace`]: Single-step / small-K `[k, q]` 1-GEMV recurrent update
//!   with FP32 state `S` + O(1) ring-buffer rollback (`src/photon_r/torch_core/cuda_graph_decode.py`).

use crate::ModelError;

/// Shape descriptor for Gated DeltaNet attention tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaNetDims {
    pub batch_size: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
}

impl DeltaNetDims {
    pub fn validate(&self) -> Result<(), ModelError> {
        if self.batch_size == 0
            || self.num_k_heads == 0
            || self.num_v_heads == 0
            || self.k_head_dim == 0
            || self.v_head_dim == 0
        {
            return Err(ModelError::InvalidConfig(
                "all DeltaNet dimensions must be > 0".into(),
            ));
        }
        if !self.num_v_heads.is_multiple_of(self.num_k_heads) {
            return Err(ModelError::InvalidConfig(
                "num_v_heads must be divisible by num_k_heads".into(),
            ));
        }
        Ok(())
    }

    pub fn state_len(&self) -> usize {
        self.batch_size * self.num_v_heads * self.k_head_dim * self.v_head_dim
    }
}

/// Persistent FP32 state + O(1) ring-buffer rollback cache for one Gated DeltaNet layer.
#[derive(Clone, Debug)]
pub struct DeltaNetLayerState {
    pub dims: DeltaNetDims,
    pub conv_dim: usize,
    pub conv_kernel_size: usize,
    /// Recurrent state `S` of flat shape `[B, H_v, D_k, D_v]` in FP32.
    pub recurrent_state: Vec<f32>,
    /// Depthwise causal conv1d rolling window `[conv_dim, conv_kernel_size]` in FP32.
    pub conv_state: Vec<f32>,
    ring_rec_buf: Vec<Vec<f32>>,
    ring_conv_buf: Vec<Vec<f32>>,
    ring_recorded_steps: usize,
}

impl DeltaNetLayerState {
    pub fn new(
        dims: DeltaNetDims,
        conv_dim: usize,
        conv_kernel_size: usize,
        ring_slots: usize,
    ) -> Result<Self, ModelError> {
        dims.validate()?;
        let rec_len = dims.state_len();
        let conv_len = conv_dim * conv_kernel_size;
        let mut ring_rec_buf = Vec::with_capacity(ring_slots);
        let mut ring_conv_buf = Vec::with_capacity(ring_slots);
        for _ in 0..ring_slots {
            ring_rec_buf.push(vec![0.0f32; rec_len]);
            ring_conv_buf.push(vec![0.0f32; conv_len]);
        }
        Ok(Self {
            dims,
            conv_dim,
            conv_kernel_size,
            recurrent_state: vec![0.0f32; rec_len],
            conv_state: vec![0.0f32; conv_len],
            ring_rec_buf,
            ring_conv_buf,
            ring_recorded_steps: 0,
        })
    }

    pub fn reset(&mut self) {
        self.recurrent_state.fill(0.0);
        self.conv_state.fill(0.0);
        for r in &mut self.ring_rec_buf {
            r.fill(0.0);
        }
        for c in &mut self.ring_conv_buf {
            c.fill(0.0);
        }
        self.ring_recorded_steps = 0;
    }

    pub fn ring_slots(&self) -> usize {
        self.ring_rec_buf.len()
    }

    pub fn ring_recorded_steps(&self) -> usize {
        self.ring_recorded_steps
    }

    pub fn snapshot(&self) -> (Vec<f32>, Vec<f32>) {
        (self.recurrent_state.clone(), self.conv_state.clone())
    }

    pub fn restore_snapshot(&mut self, snap: &(Vec<f32>, Vec<f32>)) -> Result<(), ModelError> {
        if snap.0.len() != self.recurrent_state.len() || snap.1.len() != self.conv_state.len() {
            return Err(ModelError::ShapeMismatch(
                "DeltaNet snapshot buffer length mismatch",
            ));
        }
        self.recurrent_state.copy_from_slice(&snap.0);
        self.conv_state.copy_from_slice(&snap.1);
        Ok(())
    }

    /// O(1) zero-replay rollback of both `conv_state` and `recurrent_state` to intermediate step
    /// `step_idx` saved during the preceding speculative verify pass.
    pub fn restore_from_ring(&mut self, step_idx: usize) -> Result<(), ModelError> {
        if step_idx >= self.ring_rec_buf.len() || step_idx >= self.ring_recorded_steps {
            return Err(ModelError::InvalidConfig(format!(
                "DeltaNet ring rollback step {step_idx} out of range (recorded={}, cap={})",
                self.ring_recorded_steps,
                self.ring_rec_buf.len()
            )));
        }
        self.recurrent_state
            .copy_from_slice(&self.ring_rec_buf[step_idx]);
        if !self.conv_state.is_empty() {
            self.conv_state
                .copy_from_slice(&self.ring_conv_buf[step_idx]);
        }
        Ok(())
    }

    /// Runs strictly causal depthwise 1D convolution + SiLU over `x: [seq_len, conv_dim]` with
    /// `weight: [conv_dim, conv_kernel_size]`, updating `conv_state` in place and optionally
    /// saving intermediate `conv_state` snapshots into `ring_conv_buf[0..seq_len-1]`.
    pub fn apply_causal_conv1d_silu(
        &mut self,
        x: &[f32],
        seq_len: usize,
        weight: &[f32],
        record_ring: bool,
    ) -> Result<Vec<f32>, ModelError> {
        let c_dim = self.conv_dim;
        let k_sz = self.conv_kernel_size;
        if c_dim == 0 || k_sz == 0 {
            return Ok(x.to_vec());
        }
        if x.len() != seq_len * c_dim || weight.len() != c_dim * k_sz {
            return Err(ModelError::ShapeMismatch(
                "causal conv1d input or weight shape mismatch",
            ));
        }
        let mut out = vec![0.0f32; seq_len * c_dim];
        let ring_cap = self.ring_conv_buf.len();
        for t in 0..seq_len {
            let x_row = &x[t * c_dim..(t + 1) * c_dim];
            let out_row = &mut out[t * c_dim..(t + 1) * c_dim];
            for c in 0..c_dim {
                let st = &mut self.conv_state[c * k_sz..(c + 1) * k_sz];
                // Shift rolling causal window left by 1 and push x[t, c] at newest slot
                for j in 0..k_sz - 1 {
                    st[j] = st[j + 1];
                }
                st[k_sz - 1] = x_row[c];
                let w = &weight[c * k_sz..(c + 1) * k_sz];
                let mut acc = 0.0f32;
                for j in 0..k_sz {
                    acc += st[j] * w[j];
                }
                // SiLU activation
                out_row[c] = acc / (1.0 + (-acc).exp());
            }
            if record_ring && seq_len > 1 && t + 1 < seq_len && t < ring_cap {
                self.ring_conv_buf[t].copy_from_slice(&self.conv_state);
            }
        }
        Ok(out)
    }

    /// Executes the `[k, q]` 1-GEMV recurrent update in-place on `self.recurrent_state` and records
    /// intermediate ring snapshots when `record_ring && seq_len > 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_recurrent(
        &mut self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        g: &[f32],
        beta: &[f32],
        seq_len: usize,
        use_qk_l2norm_in_kernel: bool,
        record_ring: bool,
    ) -> Result<Vec<f32>, ModelError> {
        let ring_opt = if record_ring && !self.ring_rec_buf.is_empty() {
            self.ring_recorded_steps = seq_len.saturating_sub(1).min(self.ring_rec_buf.len());
            Some(self.ring_rec_buf.as_mut_slice())
        } else {
            self.ring_recorded_steps = 0;
            None
        };
        deltanet_recurrent_step_inplace(
            query,
            key,
            value,
            g,
            beta,
            self.dims,
            seq_len,
            &mut self.recurrent_state,
            use_qk_l2norm_in_kernel,
            ring_opt,
        )
    }
}

fn validate_io_shapes(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    g: &[f32],
    beta: &[f32],
    dims: DeltaNetDims,
    seq_len: usize,
) -> Result<(), ModelError> {
    dims.validate()?;
    let qk_len = dims.batch_size * seq_len * dims.num_k_heads * dims.k_head_dim;
    let v_len = dims.batch_size * seq_len * dims.num_v_heads * dims.v_head_dim;
    let gb_len = dims.batch_size * seq_len * dims.num_v_heads;
    if query.len() != qk_len || key.len() != qk_len {
        return Err(ModelError::ShapeMismatch(
            "DeltaNet query/key length != B * S * H_k * D_k",
        ));
    }
    if value.len() != v_len {
        return Err(ModelError::ShapeMismatch(
            "DeltaNet value length != B * S * H_v * D_v",
        ));
    }
    if g.len() != gb_len || beta.len() != gb_len {
        return Err(ModelError::ShapeMismatch(
            "DeltaNet g/beta length != B * S * H_v",
        ));
    }
    Ok(())
}

#[inline]
fn l2_normalize_inplace(vec: &mut [f32]) {
    let mut sq = 0.0f32;
    for &x in vec.iter() {
        sq += x * x;
    }
    let inv = 1.0f32 / (sq + 1e-6f32).sqrt();
    for x in vec.iter_mut() {
        *x *= inv;
    }
}

/// Pure-Rust CPU Batched-TRSM Chunked Gated DeltaNet Prefill (`fast_deltanet.py:_fast_gdn_chunk_body`).
///
/// Tensor layouts (flat row-major):
/// - `query`, `key`: `[B, S, H_k, D_k]`
/// - `value`: `[B, S, H_v, D_v]`
/// - `g`, `beta`: `[B, S, H_v]`
/// - `initial_state`: optional `[B, H_v, D_k, D_v]` in FP32 (zeros when `None`)
///
/// Returns `(output: [B, S, H_v, D_v], final_state: [B, H_v, D_k, D_v])`.
#[allow(clippy::too_many_arguments)]
pub fn fast_deltanet_prefill(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    g: &[f32],
    beta: &[f32],
    dims: DeltaNetDims,
    seq_len: usize,
    chunk_size: usize,
    initial_state: Option<&[f32]>,
    use_qk_l2norm_in_kernel: bool,
) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
    if chunk_size == 0 {
        return Err(ModelError::InvalidConfig(
            "DeltaNet chunk_size must be >= 1".into(),
        ));
    }
    validate_io_shapes(query, key, value, g, beta, dims, seq_len)?;

    let st_len = dims.state_len();
    let mut state = match initial_state {
        Some(s) => {
            if s.len() != st_len {
                return Err(ModelError::ShapeMismatch(
                    "DeltaNet initial_state length != B * H_v * D_k * D_v",
                ));
            }
            s.to_vec()
        }
        None => vec![0.0f32; st_len],
    };

    if seq_len == 0 {
        return Ok((Vec::new(), state));
    }

    let bsz = dims.batch_size;
    let h_k = dims.num_k_heads;
    let h_v = dims.num_v_heads;
    let d_k = dims.k_head_dim;
    let d_v = dims.v_head_dim;
    let rep = h_v / h_k;
    let scale_q = (d_k as f32).powf(-0.5);

    let pad = (chunk_size - (seq_len % chunk_size)) % chunk_size;
    let padded_len = seq_len + pad;
    let n_c = padded_len / chunk_size;
    let c = chunk_size;

    let mut out = vec![0.0f32; bsz * seq_len * h_v * d_v];

    // Reusable chunk scratch buffers (allocated once, zero per-chunk heap churn)
    let mut q_c = vec![0.0f32; c * d_k];
    let mut k_c = vec![0.0f32; c * d_k];
    let mut v_c = vec![0.0f32; c * d_v];
    let mut b_c = vec![0.0f32; c];
    let mut d_c = vec![0.0f32; c];
    let mut cum = vec![0.0f32; c];
    let mut ec = vec![0.0f32; c];
    let mut kb = vec![0.0f32; c * d_k];
    let mut vb = vec![0.0f32; c * d_v];
    let mut dkb = vec![0.0f32; c * d_k];
    let mut l_mat = vec![0.0f32; c * c];
    let mut intra = vec![0.0f32; c * c];
    let mut nv = vec![0.0f32; c * d_v];
    let mut kc = vec![0.0f32; c * d_k];
    let mut vn = vec![0.0f32; c * d_v];

    for b in 0..bsz {
        for hv in 0..h_v {
            let hk = hv / rep;
            let s_off = (b * h_v + hv) * d_k * d_v;
            let s_slice = &mut state[s_off..s_off + d_k * d_v];

            for chunk_idx in 0..n_c {
                let t0 = chunk_idx * c;

                // 1. Gather & preprocess chunk (zero-padded for tail positions >= seq_len)
                q_c.fill(0.0);
                k_c.fill(0.0);
                v_c.fill(0.0);
                b_c.fill(0.0);
                d_c.fill(0.0);

                for i in 0..c {
                    let t = t0 + i;
                    if t < seq_len {
                        let qk_base = ((b * seq_len + t) * h_k + hk) * d_k;
                        let v_base = ((b * seq_len + t) * h_v + hv) * d_v;
                        let gb_idx = (b * seq_len + t) * h_v + hv;

                        let qi = &mut q_c[i * d_k..(i + 1) * d_k];
                        let ki = &mut k_c[i * d_k..(i + 1) * d_k];
                        qi.copy_from_slice(&query[qk_base..qk_base + d_k]);
                        ki.copy_from_slice(&key[qk_base..qk_base + d_k]);
                        if use_qk_l2norm_in_kernel {
                            l2_normalize_inplace(qi);
                            l2_normalize_inplace(ki);
                        }
                        for x in qi.iter_mut() {
                            *x *= scale_q;
                        }
                        v_c[i * d_v..(i + 1) * d_v]
                            .copy_from_slice(&value[v_base..v_base + d_v]);
                        b_c[i] = beta[gb_idx];
                        d_c[i] = g[gb_idx];
                    }
                }

                // 2. Cumulative log-decay and exp(cum)
                let mut run = 0.0f32;
                for i in 0..c {
                    run += d_c[i];
                    cum[i] = run;
                    ec[i] = run.exp();
                }

                // 3. Build kb = k * beta, vb = v * beta, dkb = kb * exp(cum)
                for i in 0..c {
                    let bi = b_c[i];
                    let eci = ec[i];
                    for m in 0..d_k {
                        let kbm = k_c[i * d_k + m] * bi;
                        kb[i * d_k + m] = kbm;
                        dkb[i * d_k + m] = kbm * eci;
                    }
                    for j in 0..d_v {
                        vb[i * d_v + j] = v_c[i * d_v + j] * bi;
                    }
                }

                // 4. Build strictly lower triangular L = strictly_lower((kb @ k^T) * pw)
                //    and lower triangular intra = lower((q @ k^T) * pw)
                l_mat.fill(0.0);
                intra.fill(0.0);
                for i in 0..c {
                    let kb_row = &kb[i * d_k..(i + 1) * d_k];
                    let q_row = &q_c[i * d_k..(i + 1) * d_k];
                    for j in 0..=i {
                        let pw = (cum[i] - cum[j]).exp();
                        let k_row = &k_c[j * d_k..(j + 1) * d_k];
                        let mut dot_q = 0.0f32;
                        for m in 0..d_k {
                            dot_q += q_row[m] * k_row[m];
                        }
                        intra[i * c + j] = dot_q * pw;

                        if j < i {
                            let mut dot_kb = 0.0f32;
                            for m in 0..d_k {
                                dot_kb += kb_row[m] * k_row[m];
                            }
                            l_mat[i * c + j] = dot_kb * pw;
                        }
                    }
                }

                // 5. Batched unit-lower-triangular TRSM: solve (I + L) [nv, kc] = [vb, dkb]
                nv.copy_from_slice(&vb);
                kc.copy_from_slice(&dkb);
                for i in 0..c {
                    for j in 0..i {
                        let lij = l_mat[i * c + j];
                        if lij == 0.0 {
                            continue;
                        }
                        for col in 0..d_v {
                            nv[i * d_v + col] -= lij * nv[j * d_v + col];
                        }
                        for col in 0..d_k {
                            kc[i * d_k + col] -= lij * kc[j * d_k + col];
                        }
                    }
                }

                // 6. vn = nv - kc @ state  ([C, D_v])
                for i in 0..c {
                    let kc_row = &kc[i * d_k..(i + 1) * d_k];
                    let nv_row = &nv[i * d_v..(i + 1) * d_v];
                    let vn_row = &mut vn[i * d_v..(i + 1) * d_v];
                    vn_row.copy_from_slice(nv_row);
                    for m in 0..d_k {
                        let kcm = kc_row[m];
                        let s_row = &s_slice[m * d_v..(m + 1) * d_v];
                        for col in 0..d_v {
                            vn_row[col] -= kcm * s_row[col];
                        }
                    }
                }

                // 7. Output: out[i] = (q[i] * exp(cum[i]))^T state + sum_{j<=i} intra[i, j] * vn[j]
                for i in 0..c {
                    let t = t0 + i;
                    if t >= seq_len {
                        break;
                    }
                    let out_base = ((b * seq_len + t) * h_v + hv) * d_v;
                    let out_row = &mut out[out_base..out_base + d_v];
                    out_row.fill(0.0);

                    let q_row = &q_c[i * d_k..(i + 1) * d_k];
                    let eci = ec[i];
                    for m in 0..d_k {
                        let qm = q_row[m] * eci;
                        let s_row = &s_slice[m * d_v..(m + 1) * d_v];
                        for col in 0..d_v {
                            out_row[col] += qm * s_row[col];
                        }
                    }
                    for j in 0..=i {
                        let w = intra[i * c + j];
                        if w == 0.0 {
                            continue;
                        }
                        let vn_row = &vn[j * d_v..(j + 1) * d_v];
                        for col in 0..d_v {
                            out_row[col] += w * vn_row[col];
                        }
                    }
                }

                // 8. State update: state = state * exp(cum[C-1]) + sum_j (k[j] * exp(cum[C-1]-cum[j])) vn[j]^T
                let cum_last = cum[c - 1];
                let cd = cum_last.exp();
                for sv in s_slice.iter_mut() {
                    *sv *= cd;
                }
                for j in 0..c {
                    let decay_j = (cum_last - cum[j]).exp();
                    let k_row = &k_c[j * d_k..(j + 1) * d_k];
                    let vn_row = &vn[j * d_v..(j + 1) * d_v];
                    for m in 0..d_k {
                        let km = k_row[m] * decay_j;
                        let s_row = &mut s_slice[m * d_v..(m + 1) * d_v];
                        for col in 0..d_v {
                            s_row[col] += km * vn_row[col];
                        }
                    }
                }
            }
        }
    }

    Ok((out, state))
}

/// Pure-Rust CPU single-step / small-K `[k, q]` 1-GEMV Gated DeltaNet recurrent update with
/// in-place FP32 state `S` and optional O(1) ring-buffer snapshot recording (`t = 0 .. seq_len - 2`).
///
/// Reads `S` once per step to compute both `k^T S` and `q^T S`, matching
/// `cuda_graph_decode.py:_fast_inplace_deltanet_step`.
#[allow(clippy::too_many_arguments)]
pub fn deltanet_recurrent_step_inplace(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    g: &[f32],
    beta: &[f32],
    dims: DeltaNetDims,
    seq_len: usize,
    state: &mut [f32],
    use_qk_l2norm_in_kernel: bool,
    mut ring_rec_buf: Option<&mut [Vec<f32>]>,
) -> Result<Vec<f32>, ModelError> {
    validate_io_shapes(query, key, value, g, beta, dims, seq_len)?;
    if state.len() != dims.state_len() {
        return Err(ModelError::ShapeMismatch(
            "DeltaNet state length != B * H_v * D_k * D_v",
        ));
    }
    if seq_len == 0 {
        return Ok(Vec::new());
    }

    let bsz = dims.batch_size;
    let h_k = dims.num_k_heads;
    let h_v = dims.num_v_heads;
    let d_k = dims.k_head_dim;
    let d_v = dims.v_head_dim;
    let rep = h_v / h_k;
    let scale_q = (d_k as f32).powf(-0.5);

    let mut out = vec![0.0f32; bsz * seq_len * h_v * d_v];
    let mut qt = vec![0.0f32; d_k];
    let mut kt = vec![0.0f32; d_k];
    let mut res_k = vec![0.0f32; d_v];
    let mut res_q = vec![0.0f32; d_v];
    let mut delta = vec![0.0f32; d_v];

    for t in 0..seq_len {
        for b in 0..bsz {
            for hv in 0..h_v {
                let hk = hv / rep;
                let qk_base = ((b * seq_len + t) * h_k + hk) * d_k;
                let v_base = ((b * seq_len + t) * h_v + hv) * d_v;
                let gb_idx = (b * seq_len + t) * h_v + hv;

                qt.copy_from_slice(&query[qk_base..qk_base + d_k]);
                kt.copy_from_slice(&key[qk_base..qk_base + d_k]);
                if use_qk_l2norm_in_kernel {
                    l2_normalize_inplace(&mut qt);
                    l2_normalize_inplace(&mut kt);
                }
                for x in &mut qt {
                    *x *= scale_q;
                }

                let vt = &value[v_base..v_base + d_v];
                let decay = g[gb_idx].exp();
                let bt = beta[gb_idx];

                let s_off = (b * h_v + hv) * d_k * d_v;
                let s_slice = &mut state[s_off..s_off + d_k * d_v];

                // Single fused [k, q] GEMV read of S_prev
                res_k.fill(0.0);
                res_q.fill(0.0);
                for i in 0..d_k {
                    let ki = kt[i];
                    let qi = qt[i];
                    let s_row = &s_slice[i * d_v..(i + 1) * d_v];
                    for j in 0..d_v {
                        let sv = s_row[j];
                        res_k[j] += ki * sv;
                        res_q[j] += qi * sv;
                    }
                }

                let mut qk = 0.0f32;
                for i in 0..d_k {
                    qk += qt[i] * kt[i];
                }

                let out_base = ((b * seq_len + t) * h_v + hv) * d_v;
                let out_row = &mut out[out_base..out_base + d_v];
                for j in 0..d_v {
                    let kv_mem = decay * res_k[j];
                    let dj = (vt[j] - kv_mem) * bt;
                    delta[j] = dj;
                    out_row[j] = decay * res_q[j] + qk * dj;
                }

                // Strictly in-place FP32 state update: S <- decay * S + k @ delta^T
                for i in 0..d_k {
                    let ki = kt[i];
                    let s_row = &mut s_slice[i * d_v..(i + 1) * d_v];
                    for j in 0..d_v {
                        s_row[j] = s_row[j] * decay + ki * delta[j];
                    }
                }
            }
        }

        if let Some(ring) = ring_rec_buf.as_deref_mut() {
            if seq_len > 1 && t + 1 < seq_len && t < ring.len() {
                if ring[t].len() != state.len() {
                    return Err(ModelError::ShapeMismatch(
                        "DeltaNet ring buffer slot length mismatch",
                    ));
                }
                ring[t].copy_from_slice(state);
            }
        }
    }

    Ok(out)
}

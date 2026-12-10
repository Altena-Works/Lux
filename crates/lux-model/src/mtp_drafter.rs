//! Native 1-Layer Multi-Token Prediction (MTP) speculative drafter wired directly to
//! `lux_verified_core::state_machine::MtpState`.
//!
//! Mirrors `src/photon_r/torch_core/mtp_drafter.py` (Qwen3.5 frozen `mtp.*` 1-layer head):
//!   1. `e = rmsnorm(embed(tok), w_pre_emb)` (zero-centered `(1 + w)`)
//!   2. `h = rmsnorm(prev_hidden, w_pre_hid)`
//!   3. `x = fc(cat([e, h]))`
//!   4. `x = mtp_layer_0(x, pos)` (Gated Q + QK-Norm + Partial-RoPE + static ring KV + SwiGLU MLP)
//!   5. `out_h = rmsnorm(x, w_norm)`
//!   6. `next_draft = argmax_first_f32(lm_head(out_h))`
//!
//! All KV capacity checks, `k == 0` guard (`MtpErr::ZeroK`), `commit_step0`, causal visibility,
//! and exact speculative slot rollback are driven by `lux_verified_core::state_machine`.

use lux_math::rope::{apply_rope_partial_f32_batch, yarn_frequencies, RoPESpec};
use lux_verified_core::state_machine::{
    fixes_fixed, mtp_check_inv, mtp_ingest, mtp_ingest_visible, mtp_propose, mtp_reset,
    mtp_step_visible, Fixes, MtpState,
};

use crate::forward::{
    rmsnorm_rows, sigmoid, swiglu_mlp_forward, DetRng, FullAttnWeights, LinearWeight, MlpWeights,
};
use crate::profile::ModelProfile;
use crate::safetensors::ShardedSafeTensorsIndex;
use crate::spec_decode::argmax_first_f32;
use crate::ModelError;

/// Frozen 1-layer Qwen3.5 Native MTP weights (`mtp.*`).
#[derive(Clone, Debug)]
pub struct MtpWeights {
    pub w_pre_emb: Vec<f32>,
    pub w_pre_hid: Vec<f32>,
    pub w_fc: LinearWeight,
    pub w_in_ln: Vec<f32>,
    pub w_post_ln: Vec<f32>,
    pub attn: FullAttnWeights,
    pub mlp: MlpWeights,
    pub w_norm: Vec<f32>,
}

impl MtpWeights {
    /// Loads `mtp.*` tensors directly from a [`ShardedSafeTensorsIndex`].
    pub fn from_safetensors(
        index: &ShardedSafeTensorsIndex,
        profile: &ModelProfile,
    ) -> Result<Self, ModelError> {
        let load_vec = |name: &str| -> Result<Vec<f32>, ModelError> {
            let (_, data) = index.read_tensor_f32(name)?;
            Ok(data)
        };
        let load_lin = |name: &str| -> Result<LinearWeight, ModelError> {
            let (shape, data) = index.read_tensor_f32(name)?;
            if shape.len() != 2 {
                return Err(ModelError::ShapeMismatch("expected 2D linear weight tensor"));
            }
            LinearWeight::new(shape[0], shape[1], data, None)
        };

        let attn = FullAttnWeights {
            q_proj: load_lin("mtp.layers.0.self_attn.q_proj.weight")?,
            k_proj: load_lin("mtp.layers.0.self_attn.k_proj.weight")?,
            v_proj: load_lin("mtp.layers.0.self_attn.v_proj.weight")?,
            o_proj: load_lin("mtp.layers.0.self_attn.o_proj.weight")?,
            q_norm: Some(load_vec("mtp.layers.0.self_attn.q_norm.weight")?),
            k_norm: Some(load_vec("mtp.layers.0.self_attn.k_norm.weight")?),
            gated_q: profile.has_gated_q,
        };
        let mlp = MlpWeights {
            gate_proj: load_lin("mtp.layers.0.mlp.gate_proj.weight")?,
            up_proj: load_lin("mtp.layers.0.mlp.up_proj.weight")?,
            down_proj: load_lin("mtp.layers.0.mlp.down_proj.weight")?,
        };
        Ok(Self {
            w_pre_emb: load_vec("mtp.pre_fc_norm_embedding.weight")?,
            w_pre_hid: load_vec("mtp.pre_fc_norm_hidden.weight")?,
            w_fc: load_lin("mtp.fc.weight")?,
            w_in_ln: load_vec("mtp.layers.0.input_layernorm.weight")?,
            w_post_ln: load_vec("mtp.layers.0.post_attention_layernorm.weight")?,
            attn,
            mlp,
            w_norm: load_vec("mtp.norm.weight")?,
        })
    }

    /// Deterministic synthetic MTP weights matching a [`ModelProfile`] for CPU verification.
    pub fn synthetic(profile: &ModelProfile, seed: u64) -> Self {
        let mut rng = DetRng::new(seed);
        let h = profile.hidden_size;
        let inter = profile.intermediate_size;
        let nq = profile.num_attention_heads;
        let nkv = profile.num_key_value_heads;
        let d = profile.head_dim;
        let q_out = if profile.has_gated_q {
            2 * nq * d
        } else {
            nq * d
        };
        let attn = FullAttnWeights {
            q_proj: rng.linear(q_out, h, false),
            k_proj: rng.linear(nkv * d, h, false),
            v_proj: rng.linear(nkv * d, h, false),
            o_proj: rng.linear(h, nq * d, false),
            q_norm: profile.has_qk_norm.then(|| rng.vec(d, 0.05)),
            k_norm: profile.has_qk_norm.then(|| rng.vec(d, 0.05)),
            gated_q: profile.has_gated_q,
        };
        let mlp = MlpWeights {
            gate_proj: rng.linear(inter, h, false),
            up_proj: rng.linear(inter, h, false),
            down_proj: rng.linear(h, inter, false),
        };
        let ln_init = |rng: &mut DetRng, len: usize| {
            if profile.zero_centered_rmsnorm {
                rng.vec(len, 0.05)
            } else {
                vec![1.0f32; len]
            }
        };
        Self {
            w_pre_emb: ln_init(&mut rng, h),
            w_pre_hid: ln_init(&mut rng, h),
            w_fc: rng.linear(h, 2 * h, false),
            w_in_ln: ln_init(&mut rng, h),
            w_post_ln: ln_init(&mut rng, h),
            attn,
            mlp,
            w_norm: ln_init(&mut rng, h),
        }
    }
}

/// Frozen 1-layer Native MTP Drafter backed by verified [`MtpState`].
pub struct NativeMtpDrafter {
    weights: MtpWeights,
    spec: RoPESpec,
    omega: Vec<f64>,
    hidden_size: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    zero_centered_rmsnorm: bool,
    state: MtpState,
    fixes: Fixes,
    /// `[num_kv_heads, kv_cap, head_dim]`
    k_buf: Vec<f32>,
    /// `[num_kv_heads, kv_cap, head_dim]`
    v_buf: Vec<f32>,
    /// `[kv_cap]`, `0.0` iff `state.valid[c] == true`, else `-1e9`.
    valid_bias: Vec<f32>,
}

impl NativeMtpDrafter {
    pub fn new(
        weights: MtpWeights,
        profile: &ModelProfile,
        kv_cap: usize,
        fixes: Fixes,
    ) -> Result<Self, ModelError> {
        if kv_cap == 0 {
            return Err(ModelError::InvalidConfig("MTP kv_cap must be >= 1".into()));
        }
        let spec = profile.rope_spec()?;
        let omega = yarn_frequencies(&spec)?;
        let nkv = profile.num_key_value_heads;
        let d = profile.head_dim;
        let state = mtp_reset(kv_cap);
        Ok(Self {
            weights,
            spec,
            omega,
            hidden_size: profile.hidden_size,
            num_q_heads: profile.num_attention_heads,
            num_kv_heads: nkv,
            head_dim: d,
            rms_norm_eps: profile.rms_norm_eps,
            zero_centered_rmsnorm: profile.zero_centered_rmsnorm,
            state,
            fixes,
            k_buf: vec![0.0f32; nkv * kv_cap * d],
            v_buf: vec![0.0f32; nkv * kv_cap * d],
            valid_bias: vec![-1e9f32; kv_cap],
        })
    }

    pub fn new_v10(
        weights: MtpWeights,
        profile: &ModelProfile,
        kv_cap: usize,
    ) -> Result<Self, ModelError> {
        Self::new(weights, profile, kv_cap, fixes_fixed())
    }

    pub fn state(&self) -> &MtpState {
        &self.state
    }

    pub fn kv_len(&self) -> usize {
        self.state.kv_len
    }

    pub fn kv_cap(&self) -> usize {
        self.state.cap
    }

    pub fn valid_bias(&self) -> &[f32] {
        &self.valid_bias
    }

    /// Verifies both `lux_verified_core::state_machine::mtp_check_inv` and buffer mask sync.
    pub fn check_invariant(&self) -> bool {
        if !mtp_check_inv(&self.state) || self.valid_bias.len() != self.state.cap {
            return false;
        }
        for c in 0..self.state.cap {
            let is_open = self.valid_bias[c] == 0.0;
            if is_open != self.state.valid[c] {
                return false;
            }
        }
        true
    }

    fn sync_valid_bias_from_state(&mut self) {
        for (slot, &valid) in self.valid_bias.iter_mut().zip(self.state.valid.iter()) {
            *slot = if valid { 0.0 } else { -1e9 };
        }
    }

    /// Resets the MTP KV cache and `MtpState` via `mtp_reset`.
    pub fn reset(&mut self) {
        self.state = mtp_reset(self.state.cap);
        self.k_buf.fill(0.0);
        self.v_buf.fill(0.0);
        self.sync_valid_bias_from_state();
    }

    #[allow(clippy::too_many_arguments)]
    fn layer0_forward_step(
        &mut self,
        tok_ids: &[u32],
        prev_hidden: &[f32],
        pos_ids: &[u64],
        slot_ids: &[usize],
        embed_tokens: &[f32],
        vis_fn: impl Fn(usize, usize) -> bool,
    ) -> Result<Vec<f32>, ModelError> {
        let seq_len = tok_ids.len();
        let h = self.hidden_size;
        if prev_hidden.len() != seq_len * h || pos_ids.len() != seq_len || slot_ids.len() != seq_len
        {
            return Err(ModelError::ShapeMismatch(
                "MTP layer0_forward_step input length mismatch",
            ));
        }

        // 1. Gather embeddings `[seq_len, H]`
        let vocab = embed_tokens.len() / h;
        let mut emb = vec![0.0f32; seq_len * h];
        for (t, &tok) in tok_ids.iter().enumerate() {
            let tid = tok as usize;
            if tid >= vocab {
                return Err(ModelError::InvalidConfig(format!(
                    "MTP token_id {tid} >= vocab_size {vocab}"
                )));
            }
            emb[t * h..(t + 1) * h].copy_from_slice(&embed_tokens[tid * h..(tid + 1) * h]);
        }

        let eps = self.rms_norm_eps;
        let zc = self.zero_centered_rmsnorm;
        let e_n = rmsnorm_rows(&emb, seq_len, h, &self.weights.w_pre_emb, eps, zc)?;
        let h_n = rmsnorm_rows(prev_hidden, seq_len, h, &self.weights.w_pre_hid, eps, zc)?;

        // Concatenate [e_n, h_n] along last dim -> `[seq_len, 2H]`
        let mut cat = vec![0.0f32; seq_len * 2 * h];
        for t in 0..seq_len {
            cat[t * 2 * h..t * 2 * h + h].copy_from_slice(&e_n[t * h..(t + 1) * h]);
            cat[t * 2 * h + h..(t + 1) * 2 * h].copy_from_slice(&h_n[t * h..(t + 1) * h]);
        }
        let mut x = self.weights.w_fc.forward(&cat, seq_len)?;

        // 2. Self-attention
        let xn = rmsnorm_rows(&x, seq_len, h, &self.weights.w_in_ln, eps, zc)?;
        let fa = &self.weights.attn;
        let q_raw = fa.q_proj.forward(&xn, seq_len)?;
        let k_raw = fa.k_proj.forward(&xn, seq_len)?;
        let v_raw = fa.v_proj.forward(&xn, seq_len)?;

        let nq = self.num_q_heads;
        let nkv = self.num_kv_heads;
        let d = self.head_dim;
        let group = nq / nkv;
        let cap = self.state.cap;

        let mut q_heads = vec![0.0f32; nq * seq_len * d];
        let mut gate = fa.gated_q.then(|| vec![0.0f32; seq_len * nq * d]);
        for t in 0..seq_len {
            for head in 0..nq {
                let dst = (head * seq_len + t) * d;
                if fa.gated_q {
                    let src = (t * nq + head) * (2 * d);
                    q_heads[dst..dst + d].copy_from_slice(&q_raw[src..src + d]);
                    if let Some(ref mut g_buf) = gate {
                        let g_dst = (t * nq + head) * d;
                        g_buf[g_dst..g_dst + d].copy_from_slice(&q_raw[src + d..src + 2 * d]);
                    }
                } else {
                    let src = (t * nq + head) * d;
                    q_heads[dst..dst + d].copy_from_slice(&q_raw[src..src + d]);
                }
            }
        }

        let mut k_heads = vec![0.0f32; nkv * seq_len * d];
        let mut v_heads = vec![0.0f32; nkv * seq_len * d];
        for t in 0..seq_len {
            for head in 0..nkv {
                let dst = (head * seq_len + t) * d;
                let src = (t * nkv + head) * d;
                k_heads[dst..dst + d].copy_from_slice(&k_raw[src..src + d]);
                v_heads[dst..dst + d].copy_from_slice(&v_raw[src..src + d]);
            }
        }

        if let Some(ref wq) = fa.q_norm {
            q_heads = rmsnorm_rows(&q_heads, nq * seq_len, d, wq, eps, zc)?;
        }
        if let Some(ref wk) = fa.k_norm {
            k_heads = rmsnorm_rows(&k_heads, nkv * seq_len, d, wk, eps, zc)?;
        }

        let pos_f64: Vec<f64> = pos_ids.iter().map(|&p| p as f64).collect();
        let mut q_rot = Vec::with_capacity(q_heads.len());
        for head in 0..nq {
            let sl = &q_heads[head * seq_len * d..(head + 1) * seq_len * d];
            let r = apply_rope_partial_f32_batch(sl, &pos_f64, &self.spec, Some(&self.omega))?;
            q_rot.extend_from_slice(&r);
        }
        let mut k_rot = Vec::with_capacity(k_heads.len());
        for head in 0..nkv {
            let sl = &k_heads[head * seq_len * d..(head + 1) * seq_len * d];
            let r = apply_rope_partial_f32_batch(sl, &pos_f64, &self.spec, Some(&self.omega))?;
            k_rot.extend_from_slice(&r);
        }

        // Write K/V into static ring buffer slots
        for (t, &raw_slot) in slot_ids.iter().enumerate() {
            let slot = raw_slot % cap;
            for kv in 0..nkv {
                let src = (kv * seq_len + t) * d;
                let dst = (kv * cap + slot) * d;
                self.k_buf[dst..dst + d].copy_from_slice(&k_rot[src..src + d]);
                self.v_buf[dst..dst + d].copy_from_slice(&v_heads[src..src + d]);
            }
        }

        // GQA attention masked by the verified `vis_fn(row, col)` predicate
        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        let mut attn_hld = vec![0.0f32; nq * seq_len * d];
        let mut scores = vec![0.0f32; cap];
        let mut probs = vec![0.0f32; cap];

        for kv in 0..nkv {
            let kv_base = kv * cap * d;
            for g in 0..group {
                let hq = kv * group + g;
                for row in 0..seq_len {
                    let q_base = (hq * seq_len + row) * d;
                    let mut max_s = f32::NEG_INFINITY;
                    for (col, score_slot) in scores.iter_mut().enumerate() {
                        if !vis_fn(row, col) {
                            *score_slot = f32::NEG_INFINITY;
                            continue;
                        }
                        let k_base = kv_base + col * d;
                        let mut dot = 0.0f32;
                        for j in 0..d {
                            dot += q_rot[q_base + j] * self.k_buf[k_base + j];
                        }
                        let s = dot * inv_sqrt_d;
                        *score_slot = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for (prob_slot, &s) in probs.iter_mut().zip(scores.iter()) {
                        let e = if s.is_finite() {
                            (s - max_s).exp()
                        } else {
                            0.0
                        };
                        *prob_slot = e;
                        sum_exp += e;
                    }
                    let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                    for p in &mut probs {
                        *p *= inv_sum;
                    }
                    let out_base = q_base;
                    for j in 0..d {
                        let mut acc = 0.0f32;
                        for (col, &p) in probs.iter().enumerate() {
                            if p != 0.0 {
                                acc += p * self.v_buf[kv_base + col * d + j];
                            }
                        }
                        attn_hld[out_base + j] = acc;
                    }
                }
            }
        }

        let mut merged = vec![0.0f32; seq_len * nq * d];
        for t in 0..seq_len {
            for head in 0..nq {
                let src = (head * seq_len + t) * d;
                let dst = (t * nq + head) * d;
                if let Some(ref g_buf) = gate {
                    for j in 0..d {
                        merged[dst + j] = attn_hld[src + j] * sigmoid(g_buf[dst + j]);
                    }
                } else {
                    merged[dst..dst + d].copy_from_slice(&attn_hld[src..src + d]);
                }
            }
        }

        let attn_out = fa.o_proj.forward(&merged, seq_len)?;
        for i in 0..x.len() {
            x[i] += attn_out[i];
        }

        // 3. SwiGLU MLP + final MTP norm
        let xn2 = rmsnorm_rows(&x, seq_len, h, &self.weights.w_post_ln, eps, zc)?;
        let mlp_out = swiglu_mlp_forward(&xn2, seq_len, &self.weights.mlp)?;
        for i in 0..x.len() {
            x[i] += mlp_out[i];
        }
        rmsnorm_rows(&x, seq_len, h, &self.weights.w_norm, eps, zc)
    }

    /// Advances the MTP KV cache with verified target tokens & hidden states (`mtp_ingest`).
    pub fn ingest_accepted(
        &mut self,
        tok_ids: &[u32],
        prev_hidden: &[f32],
        start_pos: u64,
        embed_tokens: &[f32],
    ) -> Result<Vec<f32>, ModelError> {
        let len = tok_ids.len();
        let next_state = mtp_ingest(&self.state, len)?;
        if len == 0 {
            return Ok(prev_hidden.to_vec());
        }
        let pre_state = self.state.clone();
        let pos_ids: Vec<u64> = (0..len).map(|i| start_pos + (i as u64)).collect();
        let slot_ids: Vec<usize> = (0..len).map(|i| pre_state.kv_len + i).collect();

        let out_h = self.layer0_forward_step(
            tok_ids,
            prev_hidden,
            &pos_ids,
            &slot_ids,
            embed_tokens,
            |row, col| mtp_ingest_visible(&pre_state, len, row, col).unwrap_or(false),
        )?;

        self.state = next_state;
        self.sync_valid_bias_from_state();
        debug_assert!(self.check_invariant());
        Ok(out_h)
    }

    /// Autoregressively proposes `k` draft tokens without corrupting committed MTP KV slots.
    ///
    /// Uses `lux_verified_core::state_machine::mtp_propose`:
    /// - Rejects `k == 0` under `fixes_fixed()` with `ModelError::Mtp(MtpErr::ZeroK)`.
    /// - Rejects `kv_len + k > kv_cap` with `ModelError::Mtp(MtpErr::ValueError)`.
    /// - When `commit_step0 == true`, commits step 0 (`kv_len += 1`) and rolls back temporary
    ///   speculative slots `1..k`. When `commit_step0 == false`, rolls back all `0..k`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_k_tokens(
        &mut self,
        last_verified_tok: u32,
        last_verified_hidden: &[f32],
        cur_pos: u64,
        k: usize,
        commit_step0: bool,
        embed_tokens: &[f32],
        lm_head: &LinearWeight,
    ) -> Result<Vec<u32>, ModelError> {
        if last_verified_hidden.len() != self.hidden_size {
            return Err(ModelError::ShapeMismatch(
                "last_verified_hidden length != hidden_size",
            ));
        }
        // Validate transition upfront via verified state machine (no partial mutation on error!)
        let final_state = mtp_propose(self.fixes, &self.state, k, commit_step0)?;
        let pre_state = self.state.clone();
        let committed_len = pre_state.kv_len;

        let mut drafts = Vec::with_capacity(k);
        let mut tok_in = last_verified_tok;
        let mut hid_in = last_verified_hidden.to_vec();

        for step in 0..k {
            let pos = cur_pos + (step as u64);
            let slot = committed_len + step;
            let out_h = self.layer0_forward_step(
                &[tok_in],
                &hid_in,
                &[pos],
                &[slot],
                embed_tokens,
                |_row, col| mtp_step_visible(&pre_state, step, col).unwrap_or(false),
            )?;
            let logits = lm_head.forward(&out_h, 1)?;
            let nxt = argmax_first_f32(&logits);
            drafts.push(nxt);
            tok_in = nxt;
            hid_in = out_h;
        }

        // Exact rollback of temporary speculative slots governed by `final_state`
        self.state = final_state;
        self.sync_valid_bias_from_state();
        debug_assert!(self.check_invariant());
        Ok(drafts)
    }
}

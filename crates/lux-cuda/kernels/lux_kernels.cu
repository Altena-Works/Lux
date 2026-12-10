// Lux v1.0 CUDA PTX Kernels (`crates/lux-cuda/kernels/lux_kernels.cu`).
// Compiled with `nvcc --ptx -arch=compute_80 -O3` for clean driver JIT to sm_80/sm_89/sm_120.
// Zero external CUDA headers required so PTX builds cleanly across Windows/Linux toolchains.

#include <stdint.h>

// ---------------------------------------------------------------------------
// Device math & IEEE-754 half-precision (f16) exact RNE helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint16_t lux_f32_to_f16_rn(float x) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float lux_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (uint32_t)((h >> 10) & 0x1Fu);
    const uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ float lux_block_reduce_sum(float val, float* smem) {
    const int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float lux_lookup_bias(
    const float* __restrict__ bias,
    int bias_mode,
    int b,
    int hq,
    int qi,
    int ki,
    int num_q_heads,
    int seq_len,
    int kv_len
) {
    if (bias == nullptr || bias_mode == 0) {
        return 0.0f;
    }
    if (bias_mode == 1) {
        // [B, H_q, Q, K]
        return bias[(((b * num_q_heads + hq) * seq_len + qi) * kv_len) + ki];
    }
    if (bias_mode == 2) {
        // [B, Q, K]
        return bias[((b * seq_len + qi) * kv_len) + ki];
    }
    if (bias_mode == 3) {
        // [B, K]
        return bias[b * kv_len + ki];
    }
    // bias_mode == 4: [K]
    return bias[ki];
}

// ---------------------------------------------------------------------------
// 1. P3 GQA-Folded Zero-Copy Online-Softmax Attention (f32)
// ---------------------------------------------------------------------------
// Shapes:
//   q:        [B, H_q, Q, D]
//   k, v:     [B, H_kv, K, D]  (zero repeat_interleave!)
//   bias:     optional additive bias (mode 0=none, 1=BHQK, 2=BQK, 3=BK, 4=K)
//   slot_idx: optional [Q] int64 query positions (causal/verify mask when Q > 1)
//   col_ids:  optional [K] int64 key positions
//   out:      [B, H_q, Q, D]
// Launch: grid = (B * H_q * Q, 1, 1), block = (128, 1, 1)
extern "C" __global__ void gqa_folded_attention_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ bias,
    const long long* __restrict__ slot_idx,
    const long long* __restrict__ col_ids,
    float* __restrict__ out,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int kv_len,
    int head_dim,
    int bias_mode
) {
    const int row_id = blockIdx.x;
    const int total_rows = batch_size * num_q_heads * seq_len;
    if (row_id >= total_rows) {
        return;
    }

    const int qi = row_id % seq_len;
    const int tmp = row_id / seq_len;
    const int hq = tmp % num_q_heads;
    const int b = tmp / num_q_heads;
    const int group = num_q_heads / num_kv_heads;
    const int kv = hq / group;

    const int tid = threadIdx.x;
    const int q_base = row_id * head_dim;
    const int kv_head_base = (b * num_kv_heads + kv) * kv_len * head_dim;
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    __shared__ float s_red[256];
    __shared__ float s_alpha;
    __shared__ float s_prob;
    __shared__ float s_l;

    // Support up to head_dim <= 1024 per block of 128 threads (8 regs/thread)
    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] = 0.0f;
    }

    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;
    int has_any = 0;

    const int use_causal = (seq_len > 1 && slot_idx != nullptr && col_ids != nullptr) ? 1 : 0;
    const long long q_pos = use_causal ? slot_idx[qi] : 0LL;

    for (int ki = 0; ki < kv_len; ++ki) {
        const int k_base = kv_head_base + ki * head_dim;
        float partial = 0.0f;
        for (int j = tid; j < head_dim; j += blockDim.x) {
            partial += q[q_base + j] * k[k_base + j];
        }
        const float dot = lux_block_reduce_sum(partial, s_red);

        if (tid == 0) {
            float s = dot * inv_sqrt_d;
            if (use_causal && col_ids[ki] > q_pos) {
                s += -1e9f;
            } else {
                s += lux_lookup_bias(bias, bias_mode, b, hq, qi, ki, num_q_heads, seq_len, kv_len);
            }
            float m_new = has_any ? fmaxf(m_run, s) : s;
            float alpha = has_any ? expf(m_run - m_new) : 0.0f;
            float p = expf(s - m_new);
            l_run = l_run * alpha + p;
            m_run = m_new;
            has_any = 1;
            s_alpha = alpha;
            s_prob = p;
        }
        __syncthreads();

        const float alpha = s_alpha;
        const float prob = s_prob;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int j = tid + r * blockDim.x;
            if (j < head_dim) {
                acc[r] = acc[r] * alpha + prob * v[k_base + j];
            }
        }
    }

    if (tid == 0) {
        s_l = l_run;
    }
    __syncthreads();

    const float inv_l = (s_l > 0.0f) ? (1.0f / s_l) : 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int j = tid + r * blockDim.x;
        if (j < head_dim) {
            out[q_base + j] = acc[r] * inv_l;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. PHOTON v0.9 2-Tier Semigroup Cumulant Attention (f32)
// ---------------------------------------------------------------------------
// Combines Tier-1 raw tokens (sink + tail + selected expanded blocks) and
// Tier-2 2nd-order cumulant merged background slots (with optional dual-slot
// peak isolation and `-inf` zero-double-counting exclusion mask) in ONE fused
// online softmax pass.
//
// Shapes:
//   q:            [B, H_q, Q, D]
//   k_raw, v_raw: [B, H_kv, N_raw, D]  (nullable when N_raw == 0)
//   mu_k, var_k, mean_v: [B, H_kv, N_bg, D]  (nullable when N_bg == 0)
//   k_peak, v_peak:      optional dual-slot [B, H_kv, N_bg, D] (nullable)
//   bg_n_eff:     [N_bg] per-block token counts (nullable when N_bg == 0)
//   bg_excluded:  [B, H_kv, N_bg] uint8 flag (non-zero => -inf excluded, nullable)
//   out:          [B, H_q, Q, D]
// Launch: grid = (B * H_q * Q, 1, 1), block = (128, 1, 1)
extern "C" __global__ void photon_semigroup_cumulant_attn_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ mu_k,
    const float* __restrict__ var_k,
    const float* __restrict__ mean_v,
    const float* __restrict__ k_peak,
    const float* __restrict__ v_peak,
    const float* __restrict__ bg_n_eff,
    const uint8_t* __restrict__ bg_excluded,
    float* __restrict__ out,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int n_raw,
    int n_bg,
    int head_dim,
    float cumulant_clip,
    float tau_bg,
    int bg_mode // 0 = None, 1 = Jensen, 2 = Cumulant
) {
    const int row_id = blockIdx.x;
    const int total_rows = batch_size * num_q_heads * seq_len;
    if (row_id >= total_rows) {
        return;
    }

    const int tmp = row_id / seq_len;
    const int hq = tmp % num_q_heads;
    const int b = tmp / num_q_heads;
    const int group = num_q_heads / num_kv_heads;
    const int kv = hq / group;
    const int bh = b * num_kv_heads + kv;

    const int tid = threadIdx.x;
    const int q_base = row_id * head_dim;
    const float inv_sqrt_d = rsqrtf((float)head_dim);
    const float inv_2d = 0.5f / (float)head_dim;

    __shared__ float s_red1[256];
    __shared__ float s_red2[256];
    __shared__ float s_alpha;
    __shared__ float s_prob;
    __shared__ float s_l;

    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] = 0.0f;
    }

    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;
    int has_any = 0;

    // Tier 1: Exact raw tokens (sink + tail + selected raw blocks)
    if (n_raw > 0 && k_raw != nullptr && v_raw != nullptr) {
        const int raw_head_base = bh * n_raw * head_dim;
        for (int ri = 0; ri < n_raw; ++ri) {
            const int r_base = raw_head_base + ri * head_dim;
            float partial = 0.0f;
            for (int j = tid; j < head_dim; j += blockDim.x) {
                partial += q[q_base + j] * k_raw[r_base + j];
            }
            const float dot = lux_block_reduce_sum(partial, s_red1);

            if (tid == 0) {
                const float s = dot * inv_sqrt_d;
                const float m_new = has_any ? fmaxf(m_run, s) : s;
                const float alpha = has_any ? expf(m_run - m_new) : 0.0f;
                const float p = expf(s - m_new);
                l_run = l_run * alpha + p;
                m_run = m_new;
                has_any = 1;
                s_alpha = alpha;
                s_prob = p;
            }
            __syncthreads();

            const float alpha = s_alpha;
            const float prob = s_prob;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int j = tid + r * blockDim.x;
                if (j < head_dim) {
                    acc[r] = acc[r] * alpha + prob * v_raw[r_base + j];
                }
            }
        }
    }

    // Tier 2: Merged semigroup background slots (with -inf exclusion mask)
    const int is_dual = (k_peak != nullptr && v_peak != nullptr) ? 1 : 0;
    if (bg_mode != 0 && n_bg > 0 && mu_k != nullptr && var_k != nullptr && mean_v != nullptr && bg_n_eff != nullptr) {
        const int bg_head_base = bh * n_bg * head_dim;
        const int excl_head_base = bh * n_bg;

        for (int bi = 0; bi < n_bg; ++bi) {
            // Zero-double-counting exclusion mask: excluded => -inf (zero weight)
            if (bg_excluded != nullptr && bg_excluded[excl_head_base + bi] != 0) {
                continue;
            }
            const int bg_base = bg_head_base + bi * head_dim;

            // Optional dual-slot peak token first
            if (is_dual) {
                float p_dot_part = 0.0f;
                for (int j = tid; j < head_dim; j += blockDim.x) {
                    p_dot_part += q[q_base + j] * k_peak[bg_base + j];
                }
                const float p_dot = lux_block_reduce_sum(p_dot_part, s_red1);
                if (tid == 0) {
                    const float s = p_dot * inv_sqrt_d;
                    const float m_new = has_any ? fmaxf(m_run, s) : s;
                    const float alpha = has_any ? expf(m_run - m_new) : 0.0f;
                    const float p = expf(s - m_new);
                    l_run = l_run * alpha + p;
                    m_run = m_new;
                    has_any = 1;
                    s_alpha = alpha;
                    s_prob = p;
                }
                __syncthreads();

                const float alpha = s_alpha;
                const float prob = s_prob;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int j = tid + r * blockDim.x;
                    if (j < head_dim) {
                        acc[r] = acc[r] * alpha + prob * v_peak[bg_base + j];
                    }
                }
            }

            // Residual (or full-block) cumulant / Jensen slot
            float dot_part = 0.0f;
            float var_part = 0.0f;
            for (int j = tid; j < head_dim; j += blockDim.x) {
                const float qj = q[q_base + j];
                dot_part += qj * mu_k[bg_base + j];
                var_part += (qj * qj) * var_k[bg_base + j];
            }
            const float dot = lux_block_reduce_sum(dot_part, s_red1);
            const float q2var = lux_block_reduce_sum(var_part, s_red2);

            if (tid == 0) {
                float n_eff = bg_n_eff[bi];
                if (is_dual) {
                    n_eff = fmaxf(n_eff - 1.0f, 1.0f);
                } else {
                    n_eff = fmaxf(n_eff, 1.0f);
                }
                float ell = dot * inv_sqrt_d + logf(n_eff) + tau_bg;
                if (bg_mode == 2 && cumulant_clip > 0.0f) {
                    float c2 = q2var * inv_2d;
                    c2 = fminf(fmaxf(c2, 0.0f), cumulant_clip);
                    ell += c2;
                }
                const float m_new = has_any ? fmaxf(m_run, ell) : ell;
                const float alpha = has_any ? expf(m_run - m_new) : 0.0f;
                const float p = expf(ell - m_new);
                l_run = l_run * alpha + p;
                m_run = m_new;
                has_any = 1;
                s_alpha = alpha;
                s_prob = p;
            }
            __syncthreads();

            const float alpha = s_alpha;
            const float prob = s_prob;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int j = tid + r * blockDim.x;
                if (j < head_dim) {
                    acc[r] = acc[r] * alpha + prob * mean_v[bg_base + j];
                }
            }
        }
    }

    if (tid == 0) {
        s_l = l_run;
    }
    __syncthreads();

    const float denom = fmaxf(s_l, 1e-12f);
    const float inv_l = (s_l > 0.0f) ? (1.0f / denom) : 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int j = tid + r * blockDim.x;
        if (j < head_dim) {
            out[q_base + j] = acc[r] * inv_l;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Quest AABB Upper-Bound Page Scoring per KV Head (f32)
// ---------------------------------------------------------------------------
// Matches `lux_math::upper_bound::score_pages_upper_bound(..., UpperBoundMode::Aabb, ...)`.
// Shapes:
//   q:      [B, H_q, Q, D]
//   k_min:  [B, H_kv, N_p, D]
//   k_max:  [B, H_kv, N_p, D]
//   scores: [B, H_kv, N_p]
// Launch: grid = (ceil(B * H_kv * N_p / 256), 1, 1), block = (256, 1, 1)
extern "C" __global__ void aabb_upper_bound_score_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_min,
    const float* __restrict__ k_max,
    float* __restrict__ scores,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int q_len,
    int num_pages,
    int head_dim,
    int gqa_reduce_max, // 1 = Max, 0 = Mean
    int q_reduce_max    // 1 = Max, 0 = Mean
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = batch_size * num_kv_heads * num_pages;
    if (idx >= total) {
        return;
    }

    const int p = idx % num_pages;
    const int bh = idx / num_pages;
    const int kv = bh % num_kv_heads;
    const int b = bh / num_kv_heads;
    const int group = num_q_heads / num_kv_heads;
    const float inv_sqrt_d = rsqrtf((float)head_dim);
    const int p_vec_base = idx * head_dim;

    float g_acc = gqa_reduce_max ? -3.402823466e+38f : 0.0f;
    for (int g = 0; g < group; ++g) {
        const int hq = kv * group + g;
        float q_acc = q_reduce_max ? -3.402823466e+38f : 0.0f;
        for (int qi = 0; qi < q_len; ++qi) {
            const int q_base = ((b * num_q_heads + hq) * q_len + qi) * head_dim;
            float pos_dot = 0.0f;
            float neg_dot = 0.0f;
            for (int j = 0; j < head_dim; ++j) {
                const float qj = q[q_base + j];
                if (qj > 0.0f) {
                    pos_dot += qj * k_max[p_vec_base + j];
                } else if (qj < 0.0f) {
                    neg_dot += qj * k_min[p_vec_base + j];
                }
            }
            const float ub = pos_dot + neg_dot;
            if (q_reduce_max) {
                q_acc = fmaxf(q_acc, ub);
            } else {
                q_acc += ub;
            }
        }
        const float q_red = q_reduce_max ? q_acc : (q_acc / (float)q_len);
        if (gqa_reduce_max) {
            g_acc = fmaxf(g_acc, q_red);
        } else {
            g_acc += q_red;
        }
    }
    const float g_red = gqa_reduce_max ? g_acc : (g_acc / (float)group);
    scores[idx] = g_red * inv_sqrt_d;
}

// ---------------------------------------------------------------------------
// 4. Asymmetric k8v4 Quantize & Dequantize (INT8-K + packed INT4-V)
// ---------------------------------------------------------------------------
// Matches `lux_math::k8v4` bit-for-bit (D11 underflow/clamp rules, RNE f16 scale,
// +8 nibble offset, even element in low nibble).
// Shapes:
//   k_in, v_in:       [num_rows, head_dim]
//   k_codes:          [num_rows, head_dim] int8
//   k_scales_f16:     [num_rows, num_groups] uint16
//   v_packed:         [num_rows, head_dim / 2] uint8
//   v_scales_f16:     [num_rows, num_groups] uint16
// Launch: grid = (ceil(num_rows * num_groups / 128), 1, 1), block = (128, 1, 1)
// Precondition: head_dim % group_size == 0, group_size % 2 == 0
extern "C" __global__ void k8v4_quantize_f32(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    int8_t* __restrict__ k_codes,
    uint16_t* __restrict__ k_scales_f16,
    uint8_t* __restrict__ v_packed,
    uint16_t* __restrict__ v_scales_f16,
    int num_rows,
    int head_dim,
    int group_size
) {
    const int num_groups = head_dim / group_size;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_groups = num_rows * num_groups;
    if (gid >= total_groups) {
        return;
    }

    const int row = gid / num_groups;
    const int g = gid % num_groups;
    const int base = row * head_dim + g * group_size;
    const float clamp_min = __uint_as_float(0x322BCC77u); // exact 1e-8f

    // --- Keys: symmetric INT8 (qmax = 127) ---
    float k_amax = 0.0f;
    for (int j = 0; j < group_size; ++j) {
        const float av = fabsf(k_in[base + j]);
        if (av > k_amax) {
            k_amax = av;
        }
    }
    const float ka = (k_amax < clamp_min) ? clamp_min : k_amax;
    const uint16_t ks_bits = lux_f32_to_f16_rn(ka / 127.0f);
    if ((ks_bits & 0x7FFFu) == 0u) {
        k_scales_f16[gid] = 0u;
        for (int j = 0; j < group_size; ++j) {
            k_codes[base + j] = 0;
        }
    } else {
        k_scales_f16[gid] = ks_bits;
        const float sv = lux_f16_to_f32(ks_bits);
        for (int j = 0; j < group_size; ++j) {
            const float qf = fminf(fmaxf(rintf(k_in[base + j] / sv), -127.0f), 127.0f);
            k_codes[base + j] = (int8_t)((int)qf);
        }
    }

    // --- Values: symmetric packed INT4 (qmax = 7, +8 offset, 2 values/byte) ---
    float v_amax = 0.0f;
    for (int j = 0; j < group_size; ++j) {
        const float av = fabsf(v_in[base + j]);
        if (av > v_amax) {
            v_amax = av;
        }
    }
    const float va = (v_amax < clamp_min) ? clamp_min : v_amax;
    const uint16_t vs_bits = lux_f32_to_f16_rn(va / 7.0f);
    const int pack_base = row * (head_dim / 2) + g * (group_size / 2);
    if ((vs_bits & 0x7FFFu) == 0u) {
        v_scales_f16[gid] = 0u;
        for (int p = 0; p < group_size / 2; ++p) {
            v_packed[pack_base + p] = 0x88u; // (0 + 8) | ((0 + 8) << 4)
        }
    } else {
        v_scales_f16[gid] = vs_bits;
        const float sv = lux_f16_to_f32(vs_bits);
        for (int p = 0; p < group_size / 2; ++p) {
            const int q0 = (int)fminf(fmaxf(rintf(v_in[base + 2 * p] / sv), -7.0f), 7.0f);
            const int q1 = (int)fminf(fmaxf(rintf(v_in[base + 2 * p + 1] / sv), -7.0f), 7.0f);
            const uint8_t lo = (uint8_t)((q0 + 8) & 0x0F);
            const uint8_t hi = (uint8_t)((q1 + 8) & 0x0F);
            v_packed[pack_base + p] = (uint8_t)(lo | (hi << 4));
        }
    }
}

// Launch: grid = (ceil(num_rows * head_dim / 256), 1, 1), block = (256, 1, 1)
extern "C" __global__ void k8v4_dequantize_f32(
    const int8_t* __restrict__ k_codes,
    const uint16_t* __restrict__ k_scales_f16,
    const uint8_t* __restrict__ v_packed,
    const uint16_t* __restrict__ v_scales_f16,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int num_rows,
    int head_dim,
    int group_size
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_rows * head_dim;
    if (idx >= total) {
        return;
    }
    const int row = idx / head_dim;
    const int col = idx % head_dim;
    const int num_groups = head_dim / group_size;
    const int gid = row * num_groups + (col / group_size);

    const float ks = lux_f16_to_f32(k_scales_f16[gid]);
    k_out[idx] = (float)k_codes[idx] * ks;

    const uint8_t byte = v_packed[row * (head_dim / 2) + (col >> 1)];
    const int nibble = (col & 1) == 0 ? (int)(byte & 0x0Fu) : (int)((byte >> 4) & 0x0Fu);
    const float vs = lux_f16_to_f32(v_scales_f16[gid]);
    v_out[idx] = (float)(nibble - 8) * vs;
}

// ---------------------------------------------------------------------------
// 5. Fused [k, q] 1-GEMV Gated DeltaNet Recurrent Step (in-place FP32 S + GPU ring)
// ---------------------------------------------------------------------------
// Matches `lux_model::deltanet::deltanet_recurrent_step_inplace` and
// `cuda_graph_decode.py:_fast_inplace_deltanet_step`.
//
// Shapes:
//   query, key:   [B, S, H_k, D_k]
//   value:        [B, S, H_v, D_v]
//   g, beta:      [B, S, H_v]
//   state:        [B, H_v, D_k, D_v] (updated strictly IN-PLACE!)
//   out:          [B, S, H_v, D_v]
//   ring_rec_buf: optional [ring_slots, B, H_v, D_k, D_v] (nullable)
// Launch: grid = (B * H_v, 1, 1), block = (128, 1, 1),
//         sharedMemBytes = (2 * D_k + 256) * sizeof(float)
extern "C" __global__ void deltanet_fused_kq_step_f32(
    const float* __restrict__ query,
    const float* __restrict__ key,
    const float* __restrict__ value,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ state,
    float* __restrict__ out,
    float* __restrict__ ring_rec_buf,
    int batch_size,
    int seq_len,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    int use_qk_l2norm,
    int ring_slots
) {
    const int bh = blockIdx.x;
    const int total_bh = batch_size * num_v_heads;
    if (bh >= total_bh) {
        return;
    }

    const int hv = bh % num_v_heads;
    const int b = bh / num_v_heads;
    const int rep = num_v_heads / num_k_heads;
    const int hk = hv / rep;
    const int tid = threadIdx.x;

    extern __shared__ float dyn_smem[];
    float* s_red = dyn_smem;                 // [256]
    float* s_qt = dyn_smem + 256;            // [D_k]
    float* s_kt = dyn_smem + 256 + k_head_dim; // [D_k]

    const int state_mat_elems = k_head_dim * v_head_dim;
    const int total_state_elems = total_bh * state_mat_elems;
    float* s_mat = state + bh * state_mat_elems;
    const float scale_q = rsqrtf((float)k_head_dim);

    for (int t = 0; t < seq_len; ++t) {
        const int qk_base = ((b * seq_len + t) * num_k_heads + hk) * k_head_dim;
        const int v_base = ((b * seq_len + t) * num_v_heads + hv) * v_head_dim;
        const int gb_idx = (b * seq_len + t) * num_v_heads + hv;

        // 1. Load q and k into shared memory
        float q_sq_part = 0.0f;
        float k_sq_part = 0.0f;
        for (int i = tid; i < k_head_dim; i += blockDim.x) {
            const float qv = query[qk_base + i];
            const float kv = key[qk_base + i];
            s_qt[i] = qv;
            s_kt[i] = kv;
            q_sq_part += qv * qv;
            k_sq_part += kv * kv;
        }
        __syncthreads();

        // 2. Optional QK L2-norm + query 1/sqrt(D_k) scaling
        if (use_qk_l2norm != 0) {
            const float q_inv = rsqrtf(lux_block_reduce_sum(q_sq_part, s_red) + 1e-6f);
            const float k_inv = rsqrtf(lux_block_reduce_sum(k_sq_part, s_red) + 1e-6f);
            for (int i = tid; i < k_head_dim; i += blockDim.x) {
                s_qt[i] = s_qt[i] * q_inv * scale_q;
                s_kt[i] = s_kt[i] * k_inv;
            }
        } else {
            for (int i = tid; i < k_head_dim; i += blockDim.x) {
                s_qt[i] = s_qt[i] * scale_q;
            }
        }
        __syncthreads();

        // 3. q · k dot product
        float qk_part = 0.0f;
        for (int i = tid; i < k_head_dim; i += blockDim.x) {
            qk_part += s_qt[i] * s_kt[i];
        }
        const float qk = lux_block_reduce_sum(qk_part, s_red);
        const float decay = expf(g[gb_idx]);
        const float bt = beta[gb_idx];

        const int save_ring = (ring_rec_buf != nullptr && seq_len > 1 && (t + 1) < seq_len && t < ring_slots) ? 1 : 0;
        float* ring_mat = save_ring ? (ring_rec_buf + t * total_state_elems + bh * state_mat_elems) : nullptr;

        // 4. Single coalesced [k, q] 1-GEMV pass over S columns + strictly in-place S update
        for (int j = tid; j < v_head_dim; j += blockDim.x) {
            float rk = 0.0f;
            float rq = 0.0f;
            for (int i = 0; i < k_head_dim; ++i) {
                const float sv = s_mat[i * v_head_dim + j];
                rk += s_kt[i] * sv;
                rq += s_qt[i] * sv;
            }
            const float kv_mem = decay * rk;
            const float dj = (value[v_base + j] - kv_mem) * bt;
            out[v_base + j] = decay * rq + qk * dj;

            for (int i = 0; i < k_head_dim; ++i) {
                const float updated = s_mat[i * v_head_dim + j] * decay + s_kt[i] * dj;
                s_mat[i * v_head_dim + j] = updated;
                if (save_ring) {
                    ring_mat[i * v_head_dim + j] = updated;
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 6. Core Static-Graph Decode Kernels: RMSNorm, SwiGLU, Partial RoPE, GEMV, Add
// ---------------------------------------------------------------------------

// Launch: grid = (rows, 1, 1), block = (128, 1, 1)
extern "C" __global__ void rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int rows,
    int dim,
    float eps,
    int zero_centered
) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const int tid = threadIdx.x;
    const int base = row * dim;
    __shared__ float s_red[256];

    float sq_part = 0.0f;
    for (int j = tid; j < dim; j += blockDim.x) {
        const float v = x[base + j];
        sq_part += v * v;
    }
    const float sq = lux_block_reduce_sum(sq_part, s_red);
    const float inv_rms = rsqrtf(sq / (float)dim + eps);

    for (int j = tid; j < dim; j += blockDim.x) {
        const float scale = zero_centered ? (1.0f + weight[j]) : weight[j];
        out[base + j] = x[base + j] * inv_rms * scale;
    }
}

// Launch: grid = (ceil(n / 256), 1, 1), block = (256, 1, 1)
extern "C" __global__ void swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const float g = gate[idx];
    const float silu = g / (1.0f + expf(-g));
    out[idx] = silu * up[idx];
}

// Decoupled Partial RoPE in f64 angle precision (D6 invariant).
// x, out: [num_vecs, head_dim], positions: [num_vecs] f64, omega: [rotary_dim / 2] f64
// Launch: grid = (ceil(num_vecs * head_dim / 256), 1, 1), block = (256, 1, 1)
extern "C" __global__ void rope_partial_f32(
    const float* __restrict__ x,
    const double* __restrict__ positions,
    const double* __restrict__ omega,
    float* __restrict__ out,
    int num_vecs,
    int head_dim,
    int rotary_dim
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_vecs * head_dim;
    if (idx >= total) {
        return;
    }
    const int vec = idx / head_dim;
    const int col = idx % head_dim;
    const int base = vec * head_dim;
    const int half = rotary_dim >> 1;

    if (col >= rotary_dim) {
        out[idx] = x[idx];
        return;
    }
    const int pair = (col < half) ? col : (col - half);
    const double angle = positions[vec] * omega[pair];
    const double s = sin(angle);
    const double c = cos(angle);
    const double x1 = (double)x[base + pair];
    const double x2 = (double)x[base + pair + half];
    if (col < half) {
        out[idx] = (float)(x1 * c - x2 * s);
    } else {
        out[idx] = (float)(x1 * s + x2 * c);
    }
}

// Row-major GEMV / small-batch GEMM: out[r, o] = sum_i x[r, i] * weight[o, i] (+ bias[o])
// Launch: grid = (out_features, rows, 1), block = (128, 1, 1)
extern "C" __global__ void gemv_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int rows,
    int out_features,
    int in_features
) {
    const int o = blockIdx.x;
    const int r = blockIdx.y;
    if (o >= out_features || r >= rows) {
        return;
    }
    const int tid = threadIdx.x;
    const float* x_row = x + r * in_features;
    const float* w_row = weight + o * in_features;
    __shared__ float s_red[256];

    float partial = 0.0f;
    for (int i = tid; i < in_features; i += blockDim.x) {
        partial += x_row[i] * w_row[i];
    }
    const float sum = lux_block_reduce_sum(partial, s_red);
    if (tid == 0) {
        out[r * out_features + o] = sum + ((bias != nullptr) ? bias[o] : 0.0f);
    }
}

// Elementwise residual add: out[i] = a[i] + b[i]
// Launch: grid = (ceil(n / 256), 1, 1), block = (256, 1, 1)
extern "C" __global__ void residual_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

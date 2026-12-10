//! TurboQuant + 1-Bit QJL Unbiased Online Vector Quantization (`Lux.Spec.TurboQuant`,
//! `torch_core/turboquant_kv.py`, spec C6).
//!
//! Features:
//! - Exact 1D Lloyd-Max Beta codebook solver (`compute_lloyd_max_beta_codebook`) with enforced
//!   centroid antisymmetry (`V09-TQ-9`).
//! - Deterministic pure-Rust **ChaCha20 (RFC 8439) + Box-Muller + Householder QR** default
//!   generator for Haar-uniform orthogonal rotation `R` (`R R^T = I`) and i.i.d. Gaussian `S` (C6).
//! - Explicit `R`/`S`/codebook serialization contract [`TurboQuantContract`] (`V09-TQ-10` / C6)
//!   with binary `to_bytes` / `from_bytes` and `WellFormed` validation.
//! - Bit-packing / unpacking delegated directly to `lux_verified_core::quant_pack`.

use std::f64::consts::PI;

use lux_verified_core::quant_pack::{
    pack_qjl, pack_tq2, pack_tq3, pack_tq4, qjl_sign, tq_k_mse_bits, tq_use_qjl, tq_v_mse_bits,
    TqFmt,
};

use crate::float_bits::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits,
};
use crate::MathError;

const CONTRACT_MAGIC: &[u8; 8] = b"LUXTQ001";

// ---- Deterministic ChaCha20 (RFC 8439) PRNG for C6 default R/S generation ----

struct ChaCha20Rng {
    key: [u32; 8],
    nonce: [u32; 3],
    counter: u32,
    buf: [u32; 16],
    pos: usize,
}

impl ChaCha20Rng {
    fn from_seed(seed: u64, dim: usize) -> Self {
        let mixed = seed.wrapping_add((dim as u64).wrapping_mul(131));
        let mut key = [0u32; 8];
        // SplitMix64 key expansion into 256-bit ChaCha20 key (purely deterministic).
        let mut z = mixed;
        for chunk in key.chunks_exact_mut(2) {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            chunk[0] = x as u32;
            chunk[1] = (x >> 32) as u32;
        }
        let nonce = [0x4C55_5854, 0x5131_3030, dim as u32];
        Self {
            key,
            nonce,
            counter: 0,
            buf: [0u32; 16],
            pos: 16,
        }
    }

    #[inline]
    fn quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        s[a] = s[a].wrapping_add(s[b]);
        s[d] ^= s[a];
        s[d] = s[d].rotate_left(16);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] ^= s[c];
        s[b] = s[b].rotate_left(12);
        s[a] = s[a].wrapping_add(s[b]);
        s[d] ^= s[a];
        s[d] = s[d].rotate_left(8);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] ^= s[c];
        s[b] = s[b].rotate_left(7);
    }

    fn refill(&mut self) {
        let init: [u32; 16] = [
            0x6170_7865,
            0x3320_646E,
            0x7962_2D32,
            0x6B20_6574,
            self.key[0],
            self.key[1],
            self.key[2],
            self.key[3],
            self.key[4],
            self.key[5],
            self.key[6],
            self.key[7],
            self.counter,
            self.nonce[0],
            self.nonce[1],
            self.nonce[2],
        ];
        let mut s = init;
        for _ in 0..10 {
            // Column rounds
            Self::quarter_round(&mut s, 0, 4, 8, 12);
            Self::quarter_round(&mut s, 1, 5, 9, 13);
            Self::quarter_round(&mut s, 2, 6, 10, 14);
            Self::quarter_round(&mut s, 3, 7, 11, 15);
            // Diagonal rounds
            Self::quarter_round(&mut s, 0, 5, 10, 15);
            Self::quarter_round(&mut s, 1, 6, 11, 12);
            Self::quarter_round(&mut s, 2, 7, 8, 13);
            Self::quarter_round(&mut s, 3, 4, 9, 14);
        }
        for i in 0..16 {
            self.buf[i] = s[i].wrapping_add(init[i]);
        }
        self.counter = self.counter.wrapping_add(1);
        self.pos = 0;
    }

    fn next_u32(&mut self) -> u32 {
        if self.pos >= 16 {
            self.refill();
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        v
    }

    fn next_u64(&mut self) -> u64 {
        let lo = u64::from(self.next_u32());
        let hi = u64::from(self.next_u32());
        lo | (hi << 32)
    }

    /// Uniform in `(0, 1]` using 53-bit dyadic granularity so `ln(u)` never hits `-inf`.
    fn next_open01(&mut self) -> f64 {
        let u53 = (self.next_u64() >> 11) + 1;
        (u53 as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Generates `n` i.i.d. `N(0, 1)` samples in `f64` via deterministic Box-Muller transform.
    fn fill_standard_normal(&mut self, out: &mut [f64]) {
        let mut i = 0;
        while i < out.len() {
            let u1 = self.next_open01();
            let u2 = self.next_open01();
            let mag = (-2.0 * u1.ln()).sqrt();
            let angle = 2.0 * PI * u2;
            let (s, c) = angle.sin_cos();
            out[i] = mag * c;
            if i + 1 < out.len() {
                out[i + 1] = mag * s;
            }
            i += 2;
        }
    }
}

/// Deterministic Householder QR factorization of a square `d x d` matrix (row-major `f64`),
/// returning the Haar-uniform orthogonal factor `Q * diag(sign(diag(R)))` (Mezzadri 2007).
fn householder_haar_orthogonal(mat: &[f64], d: usize) -> Vec<f64> {
    let mut r = mat.to_vec();
    let mut q = vec![0.0f64; d * d];
    for i in 0..d {
        q[i * d + i] = 1.0;
    }

    let mut v = vec![0.0f64; d];
    for k in 0..d {
        let mut norm_sq = 0.0f64;
        for i in k..d {
            let x = r[i * d + k];
            norm_sq += x * x;
        }
        let norm = norm_sq.sqrt();
        if norm == 0.0 {
            continue;
        }
        let x0 = r[k * d + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        v[k] = v0;
        let mut v_norm_sq = v0 * v0;
        for i in (k + 1)..d {
            let xi = r[i * d + k];
            v[i] = xi;
            v_norm_sq += xi * xi;
        }
        if v_norm_sq == 0.0 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Apply H = I - beta * v * v^T to R from the left on columns k..d
        for col in k..d {
            let mut dot = 0.0f64;
            for i in k..d {
                dot += v[i] * r[i * d + col];
            }
            let scale = beta * dot;
            for i in k..d {
                r[i * d + col] -= scale * v[i];
            }
        }
        // Accumulate Q <- Q * H (apply H from the right to all rows of Q)
        for row in 0..d {
            let mut dot = 0.0f64;
            for i in k..d {
                dot += q[row * d + i] * v[i];
            }
            let scale = beta * dot;
            for i in k..d {
                q[row * d + i] -= scale * v[i];
            }
        }
    }

    // Mezzadri sign fix: multiply column j of Q by sign(R[j, j]) (with 0 -> +1.0)
    for j in 0..d {
        let sgn = if r[j * d + j] < 0.0 { -1.0 } else { 1.0 };
        for i in 0..d {
            q[i * d + j] *= sgn;
        }
    }
    q
}

/// Computes exact 1D Lloyd-Max optimal centroids and midpoint thresholds for a coordinate on the
/// unit sphere `S^{dim - 1}` with Beta PDF `f_D(z) propto (1 - z^2)^((dim - 3) / 2)`
/// (`turboquant_kv.py:32-77`, `V09-TQ-9`).
///
/// Enforces exact centroid antisymmetry `c_k = -c_{n - 1 - k}` and threshold antisymmetry.
pub fn compute_lloyd_max_beta_codebook(
    dim: usize,
    bits: u8,
    n_grid: usize,
    n_iters: usize,
) -> Result<(Vec<f64>, Vec<f64>), MathError> {
    if dim < 4 {
        return Err(MathError::InvalidParameter("dim must be >= 4 for Beta codebook"));
    }
    if bits == 0 || bits > 8 {
        return Err(MathError::InvalidParameter("bits must be in 1..=8"));
    }
    if n_grid < 16 {
        return Err(MathError::InvalidParameter("n_grid must be >= 16"));
    }

    let n_levels = 1usize << bits;
    let sigma = 1.0 / (dim as f64).sqrt();
    let lim = (6.5 * sigma).min(0.999_999);
    let step = (2.0 * lim) / ((n_grid - 1) as f64);

    let mut xs = Vec::with_capacity(n_grid);
    let mut log_w = Vec::with_capacity(n_grid);
    let exp_pow = 0.5 * ((dim - 3) as f64);
    let mut max_lw = f64::NEG_INFINITY;
    for i in 0..n_grid {
        let x = -lim + (i as f64) * step;
        xs.push(x);
        let lw = exp_pow * (1.0 - x * x).clamp(1e-30, 1.0).ln();
        log_w.push(lw);
        if lw > max_lw {
            max_lw = lw;
        }
    }

    let mut pdf = Vec::with_capacity(n_grid);
    let mut pdf_sum = 0.0f64;
    for lw in log_w {
        let p = (lw - max_lw).exp();
        pdf.push(p);
        pdf_sum += p;
    }
    let mut cdf = Vec::with_capacity(n_grid);
    let mut run = 0.0f64;
    for p in &mut pdf {
        *p /= pdf_sum;
        run += *p;
        cdf.push(run);
    }

    // Quantile initialization (linear interpolation on cdf -> xs)
    let mut centroids = Vec::with_capacity(n_levels);
    for k in 0..n_levels {
        let q = ((k as f64) + 0.5) / (n_levels as f64);
        let idx = cdf.partition_point(|&c| c < q);
        let c0 = if idx == 0 {
            xs[0]
        } else if idx >= n_grid {
            xs[n_grid - 1]
        } else {
            let c_lo = cdf[idx - 1];
            let c_hi = cdf[idx];
            let t = if (c_hi - c_lo).abs() > 1e-30 {
                (q - c_lo) / (c_hi - c_lo)
            } else {
                0.0
            };
            xs[idx - 1] + t * (xs[idx] - xs[idx - 1])
        };
        centroids.push(c0);
    }

    let mut thresholds = vec![0.0f64; n_levels - 1];
    let mut new_c = vec![0.0f64; n_levels];
    for _ in 0..n_iters {
        for k in 0..(n_levels - 1) {
            thresholds[k] = 0.5 * (centroids[k] + centroids[k + 1]);
        }
        new_c.copy_from_slice(&centroids);

        let mut lo_i = 0usize;
        for k in 0..n_levels {
            let hi_edge = if k + 1 < n_levels {
                thresholds[k]
            } else {
                1.0
            };
            let mut w_sum = 0.0f64;
            let mut xw_sum = 0.0f64;
            while lo_i < n_grid && xs[lo_i] < hi_edge {
                let w = pdf[lo_i];
                w_sum += w;
                xw_sum += xs[lo_i] * w;
                lo_i += 1;
            }
            if w_sum > 1e-18 {
                new_c[k] = xw_sum / w_sum;
            }
        }
        let max_diff = new_c
            .iter()
            .zip(centroids.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        centroids.copy_from_slice(&new_c);
        if max_diff < 1e-12 {
            break;
        }
    }

    // Enforce exact odd symmetry around 0 (V09-TQ-9)
    let mut sym = vec![0.0f64; n_levels];
    for k in 0..n_levels {
        sym[k] = 0.5 * (centroids[k] - centroids[n_levels - 1 - k]);
    }
    for k in 0..(n_levels - 1) {
        thresholds[k] = 0.5 * (sym[k] + sym[k + 1]);
    }
    Ok((sym, thresholds))
}

/// Deterministic ChaCha20 + Householder QR default generator for Haar-uniform orthogonal rotation
/// `R (D, D)` and i.i.d. Gaussian QJL projection `S (D, D)` (stored row-major in `f32`, spec C6).
pub fn build_seeded_rotation_and_qjl(dim: usize, seed: u64) -> Result<(Vec<f32>, Vec<f32>), MathError> {
    if dim == 0 || !dim.is_multiple_of(8) {
        return Err(MathError::InvalidParameter(
            "dim must be > 0 and divisible by 8",
        ));
    }
    let mut rng = ChaCha20Rng::from_seed(seed, dim);
    let mut g_r = vec![0.0f64; dim * dim];
    rng.fill_standard_normal(&mut g_r);
    let r_orth_f64 = householder_haar_orthogonal(&g_r, dim);

    let mut s_f64 = vec![0.0f64; dim * dim];
    rng.fill_standard_normal(&mut s_f64);

    let r_orth: Vec<f32> = r_orth_f64.into_iter().map(|v| v as f32).collect();
    let s_gauss: Vec<f32> = s_f64.into_iter().map(|v| v as f32).collect();
    Ok((r_orth, s_gauss))
}

/// Explicit serialization contract for TurboQuant rotation/projection matrices (`R`, `S` as
/// row-major BF16 bit patterns) and Lloyd-Max K/V codebooks & thresholds (`f64` bit patterns)
/// (`Lux.Spec.TurboQuant.TQContract`, `V09-TQ-10`, spec C6).
#[derive(Clone, PartialEq, Eq)]
pub struct TurboQuantContract {
    pub dim: usize,
    pub fmt: TqFmt,
    pub seed: u64,
    pub r_bf16: Vec<u16>,
    pub s_bf16: Vec<u16>,
    pub c_k_f64_bits: Vec<u64>,
    pub t_k_f64_bits: Vec<u64>,
    pub c_v_f64_bits: Vec<u64>,
    pub t_v_f64_bits: Vec<u64>,
}

/// Canonical string name of a [`TqFmt`] preset.
pub fn tq_fmt_name(fmt: TqFmt) -> &'static str {
    match fmt {
        TqFmt::Tq4MseV4 => "tq4_mse_v4",
        TqFmt::Tq4V4 => "tq4_v4",
        TqFmt::Tq4V4Noqjl => "tq4_v4_noqjl",
        TqFmt::Tq3V4 => "tq3_v4",
        TqFmt::Tq3V2 => "tq3_v2",
    }
}

impl std::fmt::Debug for TurboQuantContract {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TurboQuantContract")
            .field("dim", &self.dim)
            .field("fmt", &tq_fmt_name(self.fmt))
            .field("seed", &self.seed)
            .field("r_bf16_len", &self.r_bf16.len())
            .field("s_bf16_len", &self.s_bf16.len())
            .field("c_k_len", &self.c_k_f64_bits.len())
            .field("c_v_len", &self.c_v_f64_bits.len())
            .finish()
    }
}

fn fmt_to_u8(fmt: TqFmt) -> u8 {
    match fmt {
        TqFmt::Tq4MseV4 => 0,
        TqFmt::Tq4V4 => 1,
        TqFmt::Tq4V4Noqjl => 2,
        TqFmt::Tq3V4 => 3,
        TqFmt::Tq3V2 => 4,
    }
}

fn u8_to_fmt(v: u8) -> Result<TqFmt, MathError> {
    match v {
        0 => Ok(TqFmt::Tq4MseV4),
        1 => Ok(TqFmt::Tq4V4),
        2 => Ok(TqFmt::Tq4V4Noqjl),
        3 => Ok(TqFmt::Tq3V4),
        4 => Ok(TqFmt::Tq3V2),
        _ => Err(MathError::InvalidContract("unknown TqFmt tag")),
    }
}

impl TurboQuantContract {
    /// Checks `TQContract.WellFormed` (`Lux.Spec.TurboQuant`).
    pub fn validate(&self) -> Result<(), MathError> {
        if self.dim == 0 || !self.dim.is_multiple_of(8) {
            return Err(MathError::InvalidContract("dim must be > 0 and divisible by 8"));
        }
        let dd = self
            .dim
            .checked_mul(self.dim)
            .ok_or(MathError::InvalidContract("dim * dim overflow"))?;
        if self.r_bf16.len() != dd || self.s_bf16.len() != dd {
            return Err(MathError::InvalidContract("R/S length != dim * dim"));
        }
        let k_levels = 1usize << tq_k_mse_bits(self.fmt);
        let v_levels = 1usize << tq_v_mse_bits(self.fmt);
        if self.c_k_f64_bits.len() != k_levels || self.t_k_f64_bits.len() + 1 != k_levels {
            return Err(MathError::InvalidContract("K codebook/threshold length mismatch"));
        }
        if self.c_v_f64_bits.len() != v_levels || self.t_v_f64_bits.len() + 1 != v_levels {
            return Err(MathError::InvalidContract("V codebook/threshold length mismatch"));
        }
        Ok(())
    }

    /// Serializes the contract into a deterministic little-endian byte stream.
    pub fn to_bytes(&self) -> Result<Vec<u8>, MathError> {
        self.validate()?;
        let mut out = Vec::new();
        out.extend_from_slice(CONTRACT_MAGIC);
        out.extend_from_slice(&(self.dim as u32).to_le_bytes());
        out.push(fmt_to_u8(self.fmt));
        out.extend_from_slice(&[0u8; 3]); // reserved padding
        out.extend_from_slice(&self.seed.to_le_bytes());
        for &b in &self.r_bf16 {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for &b in &self.s_bf16 {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for &w in &self.c_k_f64_bits {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &self.t_k_f64_bits {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &self.c_v_f64_bits {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &self.t_v_f64_bits {
            out.extend_from_slice(&w.to_le_bytes());
        }
        Ok(out)
    }

    /// Deserializes and validates a contract produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, MathError> {
        if bytes.len() < 24 || &bytes[0..8] != CONTRACT_MAGIC {
            return Err(MathError::InvalidContract("bad header magic or truncated buffer"));
        }
        let dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let fmt = u8_to_fmt(bytes[12])?;
        let seed = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        if dim == 0 || !dim.is_multiple_of(8) {
            return Err(MathError::InvalidContract("invalid dim in contract"));
        }
        let dd = dim
            .checked_mul(dim)
            .ok_or(MathError::InvalidContract("dim * dim overflow"))?;
        let k_levels = 1usize << tq_k_mse_bits(fmt);
        let v_levels = 1usize << tq_v_mse_bits(fmt);
        let expected_len = 24
            + dd * 2 * 2
            + (k_levels + (k_levels - 1) + v_levels + (v_levels - 1)) * 8;
        if bytes.len() != expected_len {
            return Err(MathError::InvalidContract("contract byte length mismatch"));
        }
        let mut off = 24usize;
        let read_u16_vec = |off: &mut usize, n: usize| -> Vec<u16> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(u16::from_le_bytes([bytes[*off], bytes[*off + 1]]));
                *off += 2;
            }
            v
        };
        let read_u64_vec = |off: &mut usize, n: usize| -> Vec<u64> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(u64::from_le_bytes(bytes[*off..*off + 8].try_into().unwrap()));
                *off += 8;
            }
            v
        };
        let r_bf16 = read_u16_vec(&mut off, dd);
        let s_bf16 = read_u16_vec(&mut off, dd);
        let c_k_f64_bits = read_u64_vec(&mut off, k_levels);
        let t_k_f64_bits = read_u64_vec(&mut off, k_levels - 1);
        let c_v_f64_bits = read_u64_vec(&mut off, v_levels);
        let t_v_f64_bits = read_u64_vec(&mut off, v_levels - 1);
        let contract = Self {
            dim,
            fmt,
            seed,
            r_bf16,
            s_bf16,
            c_k_f64_bits,
            t_k_f64_bits,
            c_v_f64_bits,
            t_v_f64_bits,
        };
        contract.validate()?;
        Ok(contract)
    }
}

/// Quantized TurboQuant chunk for `num_vectors` `(K, V)` vectors of dimension `dim`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantizedTqChunk {
    pub num_vectors: usize,
    pub dim: usize,
    pub k_packed: Vec<u8>,
    pub k_qjl_packed: Vec<u8>,
    pub k_norm_f16: Vec<u16>,
    pub k_gamma_f16: Vec<u16>,
    pub v_packed: Vec<u8>,
    pub v_norm_f16: Vec<u16>,
}

/// Deterministic CPU TurboQuant + 1-bit QJL codec (`torch_core/turboquant_kv.py:98-308`).
#[derive(Clone)]
pub struct TurboQuantCodec {
    pub dim: usize,
    pub fmt: TqFmt,
    pub seed: u64,
    pub use_qjl: bool,
    pub k_mse_bits: u8,
    pub v_mse_bits: u8,
    pub qjl_const: f32,
    /// Orthogonal rotation `R` `[D, D]` row-major (BF16-rounded values stored as `f32`).
    pub r_mat: Vec<f32>,
    /// Gaussian QJL projection `S` `[D, D]` row-major (BF16-rounded values stored as `f32`).
    pub s_mat: Vec<f32>,
    /// K Lloyd-Max centroids (`f64`, plus BF16-rounded `f32` copy for quant/dequant).
    c_k_f64: Vec<f64>,
    t_k_f64: Vec<f64>,
    c_k_f32: Vec<f32>,
    t_k_f32: Vec<f32>,
    /// V Lloyd-Max centroids.
    c_v_f64: Vec<f64>,
    t_v_f64: Vec<f64>,
    t_v_f32: Vec<f32>,
    /// 256-entry L1 byte-unpack LUTs.
    lut_k_mse_2: Vec<[f32; 2]>,
    lut_k_mse_4: Vec<[f32; 4]>,
    lut_k_qjl_2: Vec<[f32; 2]>,
    lut_qjl_8: Vec<[f32; 8]>,
    lut_v_mse_2: Vec<[f32; 2]>,
    lut_v_mse_4: Vec<[f32; 4]>,
}

/// `torch.bucketize(z, thresholds, right=False)`: count of thresholds strictly `< z`.
#[inline]
fn bucketize_f32(thresholds: &[f32], z: f32) -> u8 {
    let mut count = 0u8;
    for &t in thresholds {
        if t < z {
            count += 1;
        }
    }
    count
}

impl TurboQuantCodec {
    /// Builds a codec using the deterministic ChaCha20 + Householder QR default generator (C6)
    /// and the Beta Lloyd-Max solver.
    pub fn new_seeded(dim: usize, fmt: TqFmt, seed: u64) -> Result<Self, MathError> {
        let (r_f32, s_f32) = build_seeded_rotation_and_qjl(dim, seed)?;
        let r_bf16: Vec<u16> = r_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let s_bf16: Vec<u16> = s_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let k_bits = tq_k_mse_bits(fmt);
        let v_bits = tq_v_mse_bits(fmt);
        let (c_k, t_k) = compute_lloyd_max_beta_codebook(dim, k_bits, 16384, 250)?;
        let (c_v, t_v) = compute_lloyd_max_beta_codebook(dim, v_bits, 16384, 250)?;
        let contract = TurboQuantContract {
            dim,
            fmt,
            seed,
            r_bf16,
            s_bf16,
            c_k_f64_bits: c_k.iter().map(|&v| v.to_bits()).collect(),
            t_k_f64_bits: t_k.iter().map(|&v| v.to_bits()).collect(),
            c_v_f64_bits: c_v.iter().map(|&v| v.to_bits()).collect(),
            t_v_f64_bits: t_v.iter().map(|&v| v.to_bits()).collect(),
        };
        Self::from_contract(&contract)
    }

    /// Constructs a codec from an explicit serialized [`TurboQuantContract`] (`V09-TQ-10`, C6).
    pub fn from_contract(contract: &TurboQuantContract) -> Result<Self, MathError> {
        contract.validate()?;
        let dim = contract.dim;
        let fmt = contract.fmt;
        let use_qjl = tq_use_qjl(fmt);
        let k_mse_bits = tq_k_mse_bits(fmt);
        let v_mse_bits = tq_v_mse_bits(fmt);

        let r_mat: Vec<f32> = contract.r_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let s_mat: Vec<f32> = contract.s_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let c_k_f64: Vec<f64> = contract.c_k_f64_bits.iter().copied().map(f64::from_bits).collect();
        let t_k_f64: Vec<f64> = contract.t_k_f64_bits.iter().copied().map(f64::from_bits).collect();
        let c_v_f64: Vec<f64> = contract.c_v_f64_bits.iter().copied().map(f64::from_bits).collect();
        let t_v_f64: Vec<f64> = contract.t_v_f64_bits.iter().copied().map(f64::from_bits).collect();

        // Store centroids rounded to BF16 as in Python (`dtype=bfloat16`), thresholds in f32
        let c_k_f32: Vec<f32> = c_k_f64
            .iter()
            .map(|&v| bf16_bits_to_f32(f32_to_bf16_bits(v as f32)))
            .collect();
        let t_k_f32: Vec<f32> = t_k_f64.iter().map(|&v| v as f32).collect();
        let c_v_f32: Vec<f32> = c_v_f64
            .iter()
            .map(|&v| bf16_bits_to_f32(f32_to_bf16_bits(v as f32)))
            .collect();
        let t_v_f32: Vec<f32> = t_v_f64.iter().map(|&v| v as f32).collect();

        // Build 256-entry L1 decode LUTs
        let mut lut_qjl_8 = vec![[0.0f32; 8]; 256];
        let mut lut_k_mse_2 = vec![[0.0f32; 2]; 256];
        let mut lut_k_mse_4 = vec![[0.0f32; 4]; 256];
        let mut lut_k_qjl_2 = vec![[0.0f32; 2]; 256];
        let mut lut_v_mse_2 = vec![[0.0f32; 2]; 256];
        let mut lut_v_mse_4 = vec![[0.0f32; 4]; 256];

        for byte in 0usize..256 {
            let b = byte as u8;
            for (j, slot) in lut_qjl_8[byte].iter_mut().enumerate() {
                *slot = f32::from(qjl_sign((b >> j) & 1));
            }
            let lo = (b & 0x0F) as usize;
            let hi = ((b >> 4) & 0x0F) as usize;
            if k_mse_bits == 4 {
                lut_k_mse_2[byte] = [c_k_f32[lo], c_k_f32[hi]];
            } else if k_mse_bits == 3 {
                lut_k_mse_2[byte] = [c_k_f32[lo >> 1], c_k_f32[hi >> 1]];
                lut_k_qjl_2[byte] = [
                    f32::from(qjl_sign((lo & 1) as u8)),
                    f32::from(qjl_sign((hi & 1) as u8)),
                ];
            } else {
                for j in 0..4 {
                    lut_k_mse_4[byte][j] = c_k_f32[((b >> (2 * j)) & 0x03) as usize];
                }
            }
            if v_mse_bits == 4 {
                lut_v_mse_2[byte] = [c_v_f32[lo], c_v_f32[hi]];
            } else {
                for j in 0..4 {
                    lut_v_mse_4[byte][j] = c_v_f32[((b >> (2 * j)) & 0x03) as usize];
                }
            }
        }

        let qjl_const = ((PI / 2.0).sqrt() / (dim as f64)) as f32;
        Ok(Self {
            dim,
            fmt,
            seed: contract.seed,
            use_qjl,
            k_mse_bits,
            v_mse_bits,
            qjl_const,
            r_mat,
            s_mat,
            c_k_f64,
            t_k_f64,
            c_k_f32,
            t_k_f32,
            c_v_f64,
            t_v_f64,
            t_v_f32,
            lut_k_mse_2,
            lut_k_mse_4,
            lut_k_qjl_2,
            lut_qjl_8,
            lut_v_mse_2,
            lut_v_mse_4,
        })
    }

    /// Exports the codec's exact `R`, `S`, and codebooks as a [`TurboQuantContract`].
    pub fn to_contract(&self) -> TurboQuantContract {
        TurboQuantContract {
            dim: self.dim,
            fmt: self.fmt,
            seed: self.seed,
            r_bf16: self.r_mat.iter().map(|&v| f32_to_bf16_bits(v)).collect(),
            s_bf16: self.s_mat.iter().map(|&v| f32_to_bf16_bits(v)).collect(),
            c_k_f64_bits: self.c_k_f64.iter().map(|&v| v.to_bits()).collect(),
            t_k_f64_bits: self.t_k_f64.iter().map(|&v| v.to_bits()).collect(),
            c_v_f64_bits: self.c_v_f64.iter().map(|&v| v.to_bits()).collect(),
            t_v_f64_bits: self.t_v_f64.iter().map(|&v| v.to_bits()).collect(),
        }
    }

    /// Computes `u @ M^T` for a single vector `u` of length `D` and row-major `M [D, D]`.
    fn matvec_row_major(&self, u: &[f32], mat: &[f32], out: &mut [f32]) {
        let d = self.dim;
        for (row, out_slot) in out.iter_mut().enumerate().take(d) {
            let r_base = row * d;
            let mut acc = 0.0f32;
            for col in 0..d {
                acc += u[col] * mat[r_base + col];
            }
            *out_slot = acc;
        }
    }

    /// Computes `y @ R` (un-rotates a vector `y` from rotated basis back to original basis).
    pub fn unrotate_vec(&self, y: &[f32]) -> Result<Vec<f32>, MathError> {
        let d = self.dim;
        if y.len() != d {
            return Err(MathError::ShapeMismatch("vector length != codec.dim"));
        }
        let mut out = vec![0.0f32; d];
        for (col, out_slot) in out.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (row, &yr) in y.iter().enumerate() {
                acc += yr * self.r_mat[row * d + col];
            }
            *out_slot = acc;
        }
        Ok(out)
    }

    /// Rotates a batch of query vectors `[N, D]` by `R^T` (and optionally `S^T` for QJL).
    pub fn rotate_queries(&self, q: &[f32]) -> Result<(Vec<f32>, Vec<f32>), MathError> {
        let d = self.dim;
        if !q.len().is_multiple_of(d) {
            return Err(MathError::ShapeMismatch("q length not divisible by dim"));
        }
        let n = q.len() / d;
        let mut q_r = vec![0.0f32; q.len()];
        let mut q_s = vec![0.0f32; q.len()];
        for i in 0..n {
            let sl = &q[i * d..(i + 1) * d];
            self.matvec_row_major(sl, &self.r_mat, &mut q_r[i * d..(i + 1) * d]);
            self.matvec_row_major(sl, &self.s_mat, &mut q_s[i * d..(i + 1) * d]);
        }
        Ok((q_r, q_s))
    }

    /// Quantizes `N` post-RoPE keys `[N, D]` and values `[N, D]` (`turboquant_kv.py:178-255`).
    pub fn quantize_kv(&self, k_rot: &[f32], v: &[f32]) -> Result<QuantizedTqChunk, MathError> {
        let d = self.dim;
        if k_rot.len() != v.len() || !k_rot.len().is_multiple_of(d) {
            return Err(MathError::ShapeMismatch(
                "k_rot and v must have equal lengths divisible by dim",
            ));
        }
        let n = k_rot.len() / d;
        let mut k_packed = Vec::new();
        let mut k_qjl_packed = Vec::new();
        let mut k_norm_f16 = Vec::with_capacity(n);
        let mut k_gamma_f16 = if self.use_qjl {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        let mut v_packed = Vec::new();
        let mut v_norm_f16 = Vec::with_capacity(n);

        let mut u_buf = vec![0.0f32; d];
        let mut z_buf = vec![0.0f32; d];
        let mut r_buf = vec![0.0f32; d];
        let mut proj_buf = vec![0.0f32; d];
        let mut k_idx = vec![0u8; d];
        let mut qjl_bits = vec![0u8; d];
        let mut v_idx = vec![0u8; d];

        for i in 0..n {
            let k_sl = &k_rot[i * d..(i + 1) * d];
            let k_norm = k_sl
                .iter()
                .map(|&x| x * x)
                .sum::<f32>()
                .sqrt()
                .max(1e-8);
            for j in 0..d {
                u_buf[j] = bf16_bits_to_f32(f32_to_bf16_bits(k_sl[j] / k_norm));
            }
            self.matvec_row_major(&u_buf, &self.r_mat, &mut z_buf);
            for j in 0..d {
                k_idx[j] = bucketize_f32(&self.t_k_f32, z_buf[j]);
            }
            k_norm_f16.push(f32_to_f16_bits(k_norm));

            if self.use_qjl {
                let mut r_norm_sq = 0.0f32;
                for j in 0..d {
                    let rz = z_buf[j] - self.c_k_f32[k_idx[j] as usize];
                    r_buf[j] = rz;
                    r_norm_sq += rz * rz;
                }
                let gamma = k_norm * r_norm_sq.sqrt();
                k_gamma_f16.push(f32_to_f16_bits(gamma));
                self.matvec_row_major(&r_buf, &self.s_mat, &mut proj_buf);
                for j in 0..d {
                    qjl_bits[j] = u8::from(proj_buf[j] >= 0.0);
                }
            } else {
                qjl_bits.fill(0);
            }

            if self.k_mse_bits == 4 {
                let packed = pack_tq4(&k_idx).ok_or(MathError::InvalidParameter("pack_tq4 failed"))?;
                k_packed.extend_from_slice(&packed);
            } else if self.k_mse_bits == 3 {
                let packed =
                    pack_tq3(&k_idx, &qjl_bits).ok_or(MathError::InvalidParameter("pack_tq3 failed"))?;
                k_packed.extend_from_slice(&packed);
            } else {
                let packed = pack_tq2(&k_idx).ok_or(MathError::InvalidParameter("pack_tq2 failed"))?;
                k_packed.extend_from_slice(&packed);
                let qpacked =
                    pack_qjl(&qjl_bits).ok_or(MathError::InvalidParameter("pack_qjl failed"))?;
                k_qjl_packed.extend_from_slice(&qpacked);
            }

            // Values
            let v_sl = &v[i * d..(i + 1) * d];
            let v_norm = v_sl
                .iter()
                .map(|&x| x * x)
                .sum::<f32>()
                .sqrt()
                .max(1e-8);
            for j in 0..d {
                u_buf[j] = bf16_bits_to_f32(f32_to_bf16_bits(v_sl[j] / v_norm));
            }
            self.matvec_row_major(&u_buf, &self.r_mat, &mut z_buf);
            for j in 0..d {
                v_idx[j] = bucketize_f32(&self.t_v_f32, z_buf[j]);
            }
            v_norm_f16.push(f32_to_f16_bits(v_norm));

            if self.v_mse_bits == 4 {
                let packed = pack_tq4(&v_idx).ok_or(MathError::InvalidParameter("pack_tq4 failed"))?;
                v_packed.extend_from_slice(&packed);
            } else {
                let packed = pack_tq2(&v_idx).ok_or(MathError::InvalidParameter("pack_tq2 failed"))?;
                v_packed.extend_from_slice(&packed);
            }
        }

        Ok(QuantizedTqChunk {
            num_vectors: n,
            dim: d,
            k_packed,
            k_qjl_packed,
            k_norm_f16,
            k_gamma_f16,
            v_packed,
            v_norm_f16,
        })
    }

    /// Unpacks rotated `K_hat` (already scaled by `k_norm`) and optional QJL sign matrix `h_k`.
    pub fn unpack_k_rotated(
        &self,
        chunk: &QuantizedTqChunk,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), MathError> {
        if chunk.dim != self.dim {
            return Err(MathError::ShapeMismatch("chunk.dim != codec.dim"));
        }
        let n = chunk.num_vectors;
        let d = self.dim;
        let mut k_hat_rot = Vec::with_capacity(n * d);
        let mut h_k = if self.use_qjl {
            Some(Vec::with_capacity(n * d))
        } else {
            None
        };

        let k_bytes_per_vec = if self.k_mse_bits == 2 { d / 4 } else { d / 2 };
        let qjl_bytes_per_vec = d / 8;

        for i in 0..n {
            let norm = f16_bits_to_f32(chunk.k_norm_f16[i]);
            let kb = &chunk.k_packed[i * k_bytes_per_vec..(i + 1) * k_bytes_per_vec];
            if self.k_mse_bits == 4 {
                for &byte in kb {
                    let pair = self.lut_k_mse_2[byte as usize];
                    k_hat_rot.push(pair[0] * norm);
                    k_hat_rot.push(pair[1] * norm);
                }
            } else if self.k_mse_bits == 3 {
                for &byte in kb {
                    let pair = self.lut_k_mse_2[byte as usize];
                    k_hat_rot.push(pair[0] * norm);
                    k_hat_rot.push(pair[1] * norm);
                    if let Some(hk) = h_k.as_mut() {
                        let sp = self.lut_k_qjl_2[byte as usize];
                        hk.push(sp[0]);
                        hk.push(sp[1]);
                    }
                }
            } else {
                for &byte in kb {
                    let quad = self.lut_k_mse_4[byte as usize];
                    for val in quad {
                        k_hat_rot.push(val * norm);
                    }
                }
                if let Some(hk) = h_k.as_mut() {
                    let qb = &chunk.k_qjl_packed[i * qjl_bytes_per_vec..(i + 1) * qjl_bytes_per_vec];
                    for &byte in qb {
                        hk.extend_from_slice(&self.lut_qjl_8[byte as usize]);
                    }
                }
            }
        }
        Ok((k_hat_rot, h_k))
    }

    /// Unpacks rotated `V_hat` (already scaled by `v_norm`).
    pub fn unpack_v_rotated(&self, chunk: &QuantizedTqChunk) -> Result<Vec<f32>, MathError> {
        if chunk.dim != self.dim {
            return Err(MathError::ShapeMismatch("chunk.dim != codec.dim"));
        }
        let n = chunk.num_vectors;
        let d = self.dim;
        let mut v_hat_rot = Vec::with_capacity(n * d);
        let v_bytes_per_vec = if self.v_mse_bits == 2 { d / 4 } else { d / 2 };

        for i in 0..n {
            let norm = f16_bits_to_f32(chunk.v_norm_f16[i]);
            let vb = &chunk.v_packed[i * v_bytes_per_vec..(i + 1) * v_bytes_per_vec];
            if self.v_mse_bits == 4 {
                for &byte in vb {
                    let pair = self.lut_v_mse_2[byte as usize];
                    v_hat_rot.push(pair[0] * norm);
                    v_hat_rot.push(pair[1] * norm);
                }
            } else {
                for &byte in vb {
                    let quad = self.lut_v_mse_4[byte as usize];
                    for val in quad {
                        v_hat_rot.push(val * norm);
                    }
                }
            }
        }
        Ok(v_hat_rot)
    }

    /// Unpacks and un-rotates `(K_hat, V_hat)` back to the original basis.
    pub fn dequantize_kv(&self, chunk: &QuantizedTqChunk) -> Result<(Vec<f32>, Vec<f32>), MathError> {
        let (k_rot, _) = self.unpack_k_rotated(chunk)?;
        let v_rot = self.unpack_v_rotated(chunk)?;
        let d = self.dim;
        let mut k_out = Vec::with_capacity(k_rot.len());
        let mut v_out = Vec::with_capacity(v_rot.len());
        for i in 0..chunk.num_vectors {
            k_out.extend_from_slice(&self.unrotate_vec(&k_rot[i * d..(i + 1) * d])?);
            v_out.extend_from_slice(&self.unrotate_vec(&v_rot[i * d..(i + 1) * d])?);
        }
        Ok((k_out, v_out))
    }

    /// Computes unscaled unbiased attention logits `[num_q, num_vectors]` and rotated `V_hat`
    /// for one quantized tile (`turboquant_kv.py:296-308`).
    pub fn tile_scores_and_v(
        &self,
        q_r: &[f32],
        q_s: &[f32],
        num_q: usize,
        chunk: &QuantizedTqChunk,
    ) -> Result<(Vec<f32>, Vec<f32>), MathError> {
        let d = self.dim;
        if q_r.len() != num_q * d || q_s.len() != num_q * d {
            return Err(MathError::ShapeMismatch("q_r/q_s length != num_q * dim"));
        }
        let (k_hat_rot, h_k) = self.unpack_k_rotated(chunk)?;
        let v_hat_rot = self.unpack_v_rotated(chunk)?;
        let t = chunk.num_vectors;
        let mut scores = vec![0.0f32; num_q * t];

        for qi in 0..num_q {
            let qr = &q_r[qi * d..(qi + 1) * d];
            let qs = &q_s[qi * d..(qi + 1) * d];
            for ti in 0..t {
                let kr = &k_hat_rot[ti * d..(ti + 1) * d];
                let mut dot = 0.0f32;
                for j in 0..d {
                    dot += qr[j] * kr[j];
                }
                if let Some(hk) = h_k.as_ref() {
                    let hk_sl = &hk[ti * d..(ti + 1) * d];
                    let mut qjl_dot = 0.0f32;
                    for j in 0..d {
                        qjl_dot += qs[j] * hk_sl[j];
                    }
                    let scale = f16_bits_to_f32(chunk.k_gamma_f16[ti]) * self.qjl_const;
                    dot += qjl_dot * scale;
                }
                scores[qi * t + ti] = dot;
            }
        }
        Ok((scores, v_hat_rot))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chacha20_householder_rotation_is_orthogonal_and_deterministic() {
        let (r1, s1) = build_seeded_rotation_and_qjl(32, 20260419).unwrap();
        let (r2, s2) = build_seeded_rotation_and_qjl(32, 20260419).unwrap();
        assert_eq!(r1, r2);
        assert_eq!(s1, s2);

        // Verify R @ R^T == I
        for i in 0..32 {
            for j in 0..32 {
                let dot: f64 = (0..32)
                    .map(|k| f64::from(r1[i * 32 + k]) * f64::from(r1[j * 32 + k]))
                    .sum();
                let target = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - target).abs() < 1e-5,
                    "R*R^T[{i},{j}] = {dot} != {target}"
                );
            }
        }
    }

    #[test]
    fn lloyd_max_beta_codebook_antisymmetry_v09_tq_9() {
        let (c, t) = compute_lloyd_max_beta_codebook(64, 4, 4096, 150).unwrap();
        assert_eq!(c.len(), 16);
        assert_eq!(t.len(), 15);
        for k in 0..16 {
            assert!((c[k] + c[15 - k]).abs() < 1e-15);
        }
        for k in 0..15 {
            assert!((t[k] + t[14 - k]).abs() < 1e-15);
            assert!(c[k] < c[k + 1]);
        }
    }

    #[test]
    fn contract_serialization_and_all_presets_quantize_dequantize() {
        let d = 32;
        let k: Vec<f32> = (0..4 * d)
            .map(|i| (((i * 13 + 5) % 37) as f32 - 18.0) * 0.15)
            .collect();
        let v: Vec<f32> = (0..4 * d)
            .map(|i| (((i * 7 + 11) % 31) as f32 - 15.0) * 0.12)
            .collect();

        for fmt in [
            TqFmt::Tq4MseV4,
            TqFmt::Tq4V4,
            TqFmt::Tq4V4Noqjl,
            TqFmt::Tq3V4,
            TqFmt::Tq3V2,
        ] {
            let codec = TurboQuantCodec::new_seeded(d, fmt, 20260419).unwrap();
            let contract = codec.to_contract();
            let raw = contract.to_bytes().unwrap();
            let parsed = TurboQuantContract::from_bytes(&raw).unwrap();
            assert_eq!(contract, parsed);
            let codec2 = TurboQuantCodec::from_contract(&parsed).unwrap();

            let chunk = codec2.quantize_kv(&k, &v).unwrap();
            let (dk, dv) = codec2.dequantize_kv(&chunk).unwrap();
            assert_eq!(dk.len(), k.len());
            assert_eq!(dv.len(), v.len());

            // Cosine similarity of reconstructed vectors should be high
            let dot_k: f64 = k.iter().zip(dk.iter()).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
            let nk: f64 = k.iter().map(|&a| f64::from(a) * f64::from(a)).sum::<f64>().sqrt();
            let ndk: f64 = dk.iter().map(|&a| f64::from(a) * f64::from(a)).sum::<f64>().sqrt();
            let cos_k = dot_k / (nk * ndk);
            assert!(cos_k > 0.85, "fmt={} cos_k={cos_k}", tq_fmt_name(fmt));

            // Unbiased inner product tile scores
            let (q_r, q_s) = codec2.rotate_queries(&k[0..d]).unwrap();
            let (scores, v_rot) = codec2.tile_scores_and_v(&q_r, &q_s, 1, &chunk).unwrap();
            assert_eq!(scores.len(), 4);
            assert_eq!(v_rot.len(), 4 * d);
            // Self-dot score should be the highest among the 4 distinct keys
            assert!(scores[0] > scores[1] && scores[0] > scores[2] && scores[0] > scores[3]);
        }
    }
}

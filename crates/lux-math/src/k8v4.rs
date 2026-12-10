//! Asymmetric `k8v4` (INT8 keys + packed INT4 values) KV quantization (`Lux.Exec.Quant`, map D11).
//!
//! Bit-exact match with `D:/works/lux-formal/Lux/Exec/Quant.lean` and the `V-K8V4` vector contract:
//! - Group scale `s = fp16(f32(max(amax, 1e-8) / qmax))` (`qmax = 127` for int8, `7` for int4).
//! - D11 underflow rule: if `s == 0x0000` (or `-0.0`), codes are all `0` and scale is `0x0000`.
//! - D11 overflow / non-finite rule: non-finite inputs or infinite `f16` scale (`0x7C00`) return
//!   `Err(MathError::InvalidOrInfScale)`.
//! - Quantization uses RNE (`round_ties_even`) on `f32(x / f32(s))`, clamped to `[-qmax, qmax]`.
//! - Int4 nibble packing (`+8` offset, even element in low nibble) delegates to
//!   `lux_verified_core::quant_pack::{pack_i4, unpack_i4}`.

use lux_verified_core::quant_pack::{bf16_bytes, eff_g, k8v4_bytes, pack_i4, unpack_i4};

use crate::float_bits::{f16_bits_to_f32, f32_bits_to_f16_bits};
use crate::MathError;

/// Exact IEEE-754 `f32` value of `1e-8` (`0x322BCC77`, `Lux.Exec.Quant.clampMin_bits`).
pub const CLAMP_MIN_F32: f32 = f32::from_bits(0x322B_CC77);

/// Supported asymmetric KV quantization presets (`kv_quant_stream.py:134`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvQuantFmt {
    /// INT8 keys + packed INT4 values.
    K8V4,
    /// INT8 keys + INT8 values.
    K8,
    /// Packed INT4 keys + packed INT4 values.
    K4,
}

impl KvQuantFmt {
    pub fn parse(name: &str) -> Result<Self, MathError> {
        match name {
            "k8v4" => Ok(Self::K8V4),
            "k8" => Ok(Self::K8),
            "k4" => Ok(Self::K4),
            _ => Err(MathError::InvalidParameter("unsupported kv quant format")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::K8V4 => "k8v4",
            Self::K8 => "k8",
            Self::K4 => "k4",
        }
    }
}

/// Quantized payload of one tensor row (INT8 codes or packed INT4 bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QuantCodes {
    I8(Vec<i8>),
    PackedI4(Vec<u8>),
}

/// Quantized KV row pair with per-group `f16` scales (stored as raw `u16` bits).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantizedKvRow {
    pub fmt: KvQuantFmt,
    pub eff_group_size: usize,
    pub head_dim: usize,
    pub k_codes: QuantCodes,
    pub k_scales_f16: Vec<u16>,
    pub v_codes: QuantCodes,
    pub v_scales_f16: Vec<u16>,
}

impl QuantizedKvRow {
    /// Exact payload byte size of this quantized row.
    pub fn nbytes(&self) -> usize {
        let kc = match &self.k_codes {
            QuantCodes::I8(v) => v.len(),
            QuantCodes::PackedI4(v) => v.len(),
        };
        let vc = match &self.v_codes {
            QuantCodes::I8(v) => v.len(),
            QuantCodes::PackedI4(v) => v.len(),
        };
        kc + self.k_scales_f16.len() * 2 + vc + self.v_scales_f16.len() * 2
    }

    /// BF16 equivalent byte size for one K+V row (`4 * head_dim`).
    pub fn bf16_equiv_bytes(&self) -> Option<u64> {
        bf16_bytes(self.head_dim as u64)
    }

    /// Verified `k8v4` byte size formula from `lux-verified-core`.
    pub fn verified_k8v4_bytes(head_dim: usize, group_size: usize) -> Option<u64> {
        k8v4_bytes(head_dim as u64, group_size as u64)
    }
}

/// Quantizes a single group of `f32` bit patterns with symmetric `qmax` (`127` or `7`).
///
/// Matches `Lux.Exec.Quant.quantGroup` bit-for-bit (D11).
pub fn quant_group_bits(qmax: i8, xs_bits: &[u32]) -> Result<(Vec<i8>, u16), MathError> {
    if qmax <= 0 {
        return Err(MathError::InvalidParameter("qmax must be positive"));
    }
    let mut amax = 0.0f32;
    for &bits in xs_bits {
        // Reject NaN or Inf (exponent == 0xFF).
        if (bits & 0x7F80_0000) == 0x7F80_0000 {
            return Err(MathError::InvalidOrInfScale);
        }
        let v = f32::from_bits(bits).abs();
        if v > amax {
            amax = v;
        }
    }
    let a = if amax < CLAMP_MIN_F32 {
        CLAMP_MIN_F32
    } else {
        amax
    };
    let qmax_f = f32::from(qmax);
    let scale_f32 = a / qmax_f;
    let scale_f16 = f32_bits_to_f16_bits(scale_f32.to_bits());

    // D11: reject infinite / NaN f16 scale.
    if (scale_f16 & 0x7C00) == 0x7C00 {
        return Err(MathError::InvalidOrInfScale);
    }
    // D11: zero scale yields all-zero codes and canonical +0 scale bits.
    if (scale_f16 & 0x7FFF) == 0 {
        return Ok((vec![0i8; xs_bits.len()], 0x0000));
    }

    let sv = f16_bits_to_f32(scale_f16);
    let mut codes = Vec::with_capacity(xs_bits.len());
    for &bits in xs_bits {
        let v = f32::from_bits(bits);
        let q = (v / sv).round_ties_even().clamp(-qmax_f, qmax_f) as i8;
        codes.push(q);
    }
    Ok((codes, scale_f16))
}

/// Quantizes one row of `f32` bit patterns to per-group symmetric INT8 (`qmax = 127`).
pub fn quant_row_i8_bits(
    row_bits: &[u32],
    group_size: usize,
) -> Result<(Vec<i8>, Vec<u16>), MathError> {
    if group_size == 0 || !row_bits.len().is_multiple_of(group_size) {
        return Err(MathError::InvalidParameter(
            "group_size must be > 0 and divide row length",
        ));
    }
    let n_groups = row_bits.len() / group_size;
    let mut codes = Vec::with_capacity(row_bits.len());
    let mut scales = Vec::with_capacity(n_groups);
    for chunk in row_bits.chunks_exact(group_size) {
        let (g_codes, g_scale) = quant_group_bits(127, chunk)?;
        codes.extend_from_slice(&g_codes);
        scales.push(g_scale);
    }
    Ok((codes, scales))
}

/// Quantizes one row of `f32` values to per-group symmetric INT8 (`qmax = 127`).
pub fn quant_row_i8(row: &[f32], group_size: usize) -> Result<(Vec<i8>, Vec<u16>), MathError> {
    let bits: Vec<u32> = row.iter().map(|&x| x.to_bits()).collect();
    quant_row_i8_bits(&bits, group_size)
}

/// Dequantizes an INT8 row with per-group `f16` scales back to `f32`.
pub fn dequant_row_i8(
    codes: &[i8],
    scales_f16: &[u16],
    group_size: usize,
) -> Result<Vec<f32>, MathError> {
    if group_size == 0 || !codes.len().is_multiple_of(group_size) {
        return Err(MathError::InvalidParameter(
            "group_size must be > 0 and divide codes length",
        ));
    }
    let n_groups = codes.len() / group_size;
    if scales_f16.len() != n_groups {
        return Err(MathError::ShapeMismatch("scales length != num_groups"));
    }
    let mut out = Vec::with_capacity(codes.len());
    for (g, chunk) in codes.chunks_exact(group_size).enumerate() {
        let s = f16_bits_to_f32(scales_f16[g]);
        for &c in chunk {
            out.push(f32::from(c) * s);
        }
    }
    Ok(out)
}

/// Quantizes one row of `f32` bit patterns to packed symmetric INT4 (`qmax = 7`, 2 values/byte).
pub fn quant_row_i4_bits(
    row_bits: &[u32],
    group_size: usize,
) -> Result<(Vec<u8>, Vec<u16>), MathError> {
    if group_size == 0
        || !row_bits.len().is_multiple_of(group_size)
        || !row_bits.len().is_multiple_of(2)
    {
        return Err(MathError::InvalidParameter(
            "group_size must be > 0, divide row length, and row length must be even",
        ));
    }
    let n_groups = row_bits.len() / group_size;
    let mut raw_codes = Vec::with_capacity(row_bits.len());
    let mut scales = Vec::with_capacity(n_groups);
    for chunk in row_bits.chunks_exact(group_size) {
        let (g_codes, g_scale) = quant_group_bits(7, chunk)?;
        raw_codes.extend_from_slice(&g_codes);
        scales.push(g_scale);
    }
    let packed = pack_i4(&raw_codes)
        .ok_or(MathError::InvalidParameter("int4 packing failed"))?;
    Ok((packed, scales))
}

/// Quantizes one row of `f32` values to packed symmetric INT4 (`qmax = 7`, 2 values/byte).
pub fn quant_row_i4(row: &[f32], group_size: usize) -> Result<(Vec<u8>, Vec<u16>), MathError> {
    let bits: Vec<u32> = row.iter().map(|&x| x.to_bits()).collect();
    quant_row_i4_bits(&bits, group_size)
}

/// Dequantizes a packed INT4 row with per-group `f16` scales back to `f32`.
pub fn dequant_row_i4(
    packed: &[u8],
    scales_f16: &[u16],
    group_size: usize,
) -> Result<Vec<f32>, MathError> {
    let codes = unpack_i4(packed).ok_or(MathError::InvalidParameter("int4 unpack overflow"))?;
    dequant_row_i8(&codes, scales_f16, group_size)
}

/// Quantizes one `(K, V)` row pair from raw `f32` bit slices (`Lux.Exec.Quant.quantizeKV`).
pub fn quantize_kv_row_bits(
    fmt: KvQuantFmt,
    group_size: usize,
    k_bits: &[u32],
    v_bits: &[u32],
) -> Result<QuantizedKvRow, MathError> {
    if k_bits.len() != v_bits.len() {
        return Err(MathError::ShapeMismatch("K and V lengths must match"));
    }
    let d = k_bits.len();
    let eg = eff_g(group_size as u64, d as u64) as usize;
    let (k_codes, k_scales_f16) = match fmt {
        KvQuantFmt::K8V4 | KvQuantFmt::K8 => {
            let (c, s) = quant_row_i8_bits(k_bits, eg)?;
            (QuantCodes::I8(c), s)
        }
        KvQuantFmt::K4 => {
            let (b, s) = quant_row_i4_bits(k_bits, eg)?;
            (QuantCodes::PackedI4(b), s)
        }
    };
    let (v_codes, v_scales_f16) = match fmt {
        KvQuantFmt::K8 => {
            let (c, s) = quant_row_i8_bits(v_bits, eg)?;
            (QuantCodes::I8(c), s)
        }
        KvQuantFmt::K8V4 | KvQuantFmt::K4 => {
            let (b, s) = quant_row_i4_bits(v_bits, eg)?;
            (QuantCodes::PackedI4(b), s)
        }
    };
    Ok(QuantizedKvRow {
        fmt,
        eff_group_size: eg,
        head_dim: d,
        k_codes,
        k_scales_f16,
        v_codes,
        v_scales_f16,
    })
}

/// Quantizes one `(K, V)` row pair from `f32` slices.
pub fn quantize_kv_row(
    fmt: KvQuantFmt,
    group_size: usize,
    k: &[f32],
    v: &[f32],
) -> Result<QuantizedKvRow, MathError> {
    let kb: Vec<u32> = k.iter().map(|&x| x.to_bits()).collect();
    let vb: Vec<u32> = v.iter().map(|&x| x.to_bits()).collect();
    quantize_kv_row_bits(fmt, group_size, &kb, &vb)
}

/// Dequantizes a [`QuantizedKvRow`] back to `(K, V)` in `f32`.
pub fn dequantize_kv_row(row: &QuantizedKvRow) -> Result<(Vec<f32>, Vec<f32>), MathError> {
    let k = match &row.k_codes {
        QuantCodes::I8(c) => dequant_row_i8(c, &row.k_scales_f16, row.eff_group_size)?,
        QuantCodes::PackedI4(b) => dequant_row_i4(b, &row.k_scales_f16, row.eff_group_size)?,
    };
    let v = match &row.v_codes {
        QuantCodes::I8(c) => dequant_row_i8(c, &row.v_scales_f16, row.eff_group_size)?,
        QuantCodes::PackedI4(b) => dequant_row_i4(b, &row.v_scales_f16, row.eff_group_size)?,
    };
    Ok((k, v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lean_quant_group_vectors() {
        // Lux.Exec.Quant.quantGroup_vector
        let (cs, sc) =
            quant_group_bits(127, &[0x3F80_0000, 0xC020_0000, 0x3F00_0000, 0x4040_0000]).unwrap();
        assert_eq!(cs, vec![42, -106, 21, 127]);
        assert_eq!(sc, 0x260C);

        // D11 underflow: amax = 2^-30 -> scale = 0, codes = 0
        let (cs, sc) = quant_group_bits(127, &[0x3080_0000, 0xB080_0000]).unwrap();
        assert_eq!(cs, vec![0, 0]);
        assert_eq!(sc, 0x0000);

        // D11 overflow: amax = 2^23 -> 2^23/127 > 65504 -> Inf scale rejected
        assert_eq!(
            quant_group_bits(127, &[0x4B00_0000]),
            Err(MathError::InvalidOrInfScale)
        );
        // NaN input rejected
        assert_eq!(
            quant_group_bits(127, &[0x7FC0_0000, 0x3F80_0000]),
            Err(MathError::InvalidOrInfScale)
        );
    }

    #[test]
    fn k8v4_roundtrip_and_byte_accounting() {
        let k: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.125).collect();
        let v: Vec<f32> = (0..128).map(|i| ((i % 15) as f32 - 7.0) * 0.25).collect();
        let qrow = quantize_kv_row(KvQuantFmt::K8V4, 32, &k, &v).unwrap();
        assert_eq!(qrow.eff_group_size, 32);
        assert_eq!(
            qrow.nbytes() as u64,
            QuantizedKvRow::verified_k8v4_bytes(128, 32).unwrap()
        );
        let (dk, dv) = dequantize_kv_row(&qrow).unwrap();
        assert_eq!(dk.len(), 128);
        assert_eq!(dv.len(), 128);
        for i in 0..128 {
            assert!((dk[i] - k[i]).abs() < 0.08, "k[{i}]: {} vs {}", dk[i], k[i]);
            assert!((dv[i] - v[i]).abs() < 0.35, "v[{i}]: {} vs {}", dv[i], v[i]);
        }
    }
}

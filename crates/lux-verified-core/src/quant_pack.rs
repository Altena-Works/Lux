//! KV quantization bit packing and TurboQuant discrete invariants
//! (`Lux.Exec.Quant` + `Lux.Exec.TurboQuant`):
//! - `k8v4` signed int4 (`[-8, 7]` with `+8` nibble offset) pack/unpack.
//! - TurboQuant 4-bit (2/byte), 3-bit MSE + 1-bit QJL joint nibble (2/byte), 2-bit (4/byte),
//!   and 1-bit QJL (8/byte) pack/unpack + discrete LUT dequantization.
//! - TurboQuant presets (`TqFmt`), `tq_codec_fmt`, `tq_bytes_per_token`, `eff_g`, `k8v4_bytes`.
//! - `bucketize` (`right = False`), `qjl_bit`, `qjl_sign` (`V09-TQ-5`).
//! - `TqFlushState` / `tq_append` / `tq_run` / `tq_tile_span` (`V09-TQ-6`).
//! - `tq_tile_needs_causal` / `tq_tile_visible` (`V09-TQ-7`).
#![allow(
    clippy::manual_checked_ops,
    clippy::implicit_saturating_sub,
    clippy::manual_map,
    clippy::question_mark,
    clippy::manual_is_multiple_of,
    clippy::manual_range_contains,
    reason = "explicit branches, matches, and primitive ops keep the extracted Lean first-order \
              without `?` or newer std methods unsupported by Aeneas"
)]

use alloc::vec::Vec;

fn add_u64(a: u64, b: u64) -> Option<u64> {
    if a > u64::MAX - b {
        None
    } else {
        Some(a + b)
    }
}

fn mul_u64(a: u64, b: u64) -> Option<u64> {
    if b != 0 && a > u64::MAX / b {
        None
    } else {
        Some(a * b)
    }
}

fn eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

// ---- Bit-field & byte-level packing (Lux.Exec.Quant) ----

/// Extracts lane `lane` of bit-width `width` (`1..=8`): `(byte >> (width * lane)) & (2^width - 1)`.
/// Returns `0` when `width == 0`, `width > 8`, or `width * lane >= 8`.
pub fn field(width: u8, byte: u8, lane: u8) -> u8 {
    if width == 0 || width > 8 {
        return 0;
    }
    let shift: u16 = (width as u16) * (lane as u16);
    if shift >= 8 {
        return 0;
    }
    let mask: u8 = if width == 8 {
        0xFF
    } else {
        (1u8 << width) - 1
    };
    (byte >> (shift as u8)) & mask
}

/// `(u0 & 0x0F) | ((u1 & 0x0F) << 4)` (`kv_quant_stream.py:111`).
pub fn k8v4_byte(u0: u8, u1: u8) -> u8 {
    (u0 & 0x0F) | ((u1 & 0x0F) << 4)
}

/// `x0 | (x1 << 4)` for 4-bit codes (`turboquant_kv.py:206, 241`).
pub fn tq4_byte(x0: u8, x1: u8) -> u8 {
    (x0 & 0x0F) | ((x1 & 0x0F) << 4)
}

/// `x0 | (x1 << 2) | (x2 << 4) | (x3 << 6)` for 2-bit codes (`turboquant_kv.py:218, 245`).
pub fn tq2_byte(x0: u8, x1: u8, x2: u8, x3: u8) -> u8 {
    (x0 & 0x03) | ((x1 & 0x03) << 2) | ((x2 & 0x03) << 4) | ((x3 & 0x03) << 6)
}

/// Packs 8 1-bit QJL signs (`b[j] & 1`) into one byte (`turboquant_kv.py:221-230`).
pub fn qjl_byte(b: [u8; 8]) -> u8 {
    (b[0] & 1)
        | ((b[1] & 1) << 1)
        | ((b[2] & 1) << 2)
        | ((b[3] & 1) << 3)
        | ((b[4] & 1) << 4)
        | ((b[5] & 1) << 5)
        | ((b[6] & 1) << 6)
        | ((b[7] & 1) << 7)
}

/// Joint 3-bit MSE + 1-bit QJL nibble: `((m & 7) << 1) | (s & 1)` (`turboquant_kv.py:210`).
pub fn nib3(m: u8, s: u8) -> u8 {
    ((m & 0x07) << 1) | (s & 0x01)
}

/// Splits a 4-bit joint nibble into `(mse_3bit, qjl_1bit) = ((n >> 1) & 7, n & 1)`.
pub fn nib3_split(n: u8) -> (u8, u8) {
    ((n >> 1) & 0x07, n & 0x01)
}

// ---- Slice-level pack / unpack ----

/// Packs signed int4 codes (`q in [-8, 7]`) with `+8` nibble offset, even element in low nibble
/// (`Lux.Exec.Quant.packI4`). Returns `None` if `qs.len()` is odd or any code is outside `[-8, 7]`.
pub fn pack_i4(qs: &[i8]) -> Option<Vec<u8>> {
    if qs.len() % 2 != 0 {
        return None;
    }
    let mut out: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < qs.len() {
        let q0 = qs[i];
        let q1 = qs[i + 1];
        if q0 < -8 || q0 > 7 || q1 < -8 || q1 > 7 {
            return None;
        }
        let u0 = (q0 + 8) as u8;
        let u1 = (q1 + 8) as u8;
        out.push(k8v4_byte(u0, u1));
        i += 2;
    }
    Some(out)
}

/// Unpacks `k8v4` int4 bytes into signed codes in `[-8, 7]` (`Lux.Exec.Quant.unpackI4`).
/// Returns `None` if `bs.len() * 2` would exceed `usize::MAX`.
pub fn unpack_i4(bs: &[u8]) -> Option<Vec<i8>> {
    if bs.len() > usize::MAX / 2 {
        return None;
    }
    let mut out: Vec<i8> = Vec::new();
    let mut i: usize = 0;
    while i < bs.len() {
        let b = bs[i];
        let lo = (field(4, b, 0) as i8) - 8;
        let hi = (field(4, b, 1) as i8) - 8;
        out.push(lo);
        out.push(hi);
        i += 1;
    }
    Some(out)
}

/// Packs 4-bit TurboQuant codes (`x < 16`), 2 per byte (`Lux.Exec.Quant.packTq4`).
/// Returns `None` if `xs.len()` is odd or any code `>= 16`.
pub fn pack_tq4(xs: &[u8]) -> Option<Vec<u8>> {
    if xs.len() % 2 != 0 {
        return None;
    }
    let mut out: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < xs.len() {
        let x0 = xs[i];
        let x1 = xs[i + 1];
        if x0 >= 16 || x1 >= 16 {
            return None;
        }
        out.push(tq4_byte(x0, x1));
        i += 2;
    }
    Some(out)
}

/// Unpacks 4-bit TurboQuant bytes into nibbles in `0..16` (`Lux.Exec.Quant.unpackTq4`).
pub fn unpack_tq4(bs: &[u8]) -> Option<Vec<u8>> {
    if bs.len() > usize::MAX / 2 {
        return None;
    }
    let mut out: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < bs.len() {
        let b = bs[i];
        out.push(field(4, b, 0));
        out.push(field(4, b, 1));
        i += 1;
    }
    Some(out)
}

/// Packs paired 3-bit MSE (`m < 8`) and 1-bit QJL (`s < 2`) codes into joint nibbles, 2 per byte
/// (`Lux.Exec.Quant.packTq3`).
pub fn pack_tq3(ms: &[u8], ss: &[u8]) -> Option<Vec<u8>> {
    if ms.len() != ss.len() || ms.len() % 2 != 0 {
        return None;
    }
    let mut out: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < ms.len() {
        let m0 = ms[i];
        let s0 = ss[i];
        let m1 = ms[i + 1];
        let s1 = ss[i + 1];
        if m0 >= 8 || s0 >= 2 || m1 >= 8 || s1 >= 2 {
            return None;
        }
        out.push(tq4_byte(nib3(m0, s0), nib3(m1, s1)));
        i += 2;
    }
    Some(out)
}

/// Unpacks joint-nibble bytes into `(mse_3bit, qjl_1bit)` (`Lux.Exec.Quant.unpackTq3`).
pub fn unpack_tq3(bs: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if bs.len() > usize::MAX / 2 {
        return None;
    }
    let mut ms: Vec<u8> = Vec::new();
    let mut ss: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < bs.len() {
        let b = bs[i];
        let (m0, s0) = nib3_split(field(4, b, 0));
        let (m1, s1) = nib3_split(field(4, b, 1));
        ms.push(m0);
        ss.push(s0);
        ms.push(m1);
        ss.push(s1);
        i += 1;
    }
    Some((ms, ss))
}

/// Packs 2-bit TurboQuant codes (`x < 4`), 4 per byte (`Lux.Exec.Quant.packTq2`).
pub fn pack_tq2(xs: &[u8]) -> Option<Vec<u8>> {
    if xs.len() % 4 != 0 {
        return None;
    }
    let mut out: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < xs.len() {
        let x0 = xs[i];
        let x1 = xs[i + 1];
        let x2 = xs[i + 2];
        let x3 = xs[i + 3];
        if x0 >= 4 || x1 >= 4 || x2 >= 4 || x3 >= 4 {
            return None;
        }
        out.push(tq2_byte(x0, x1, x2, x3));
        i += 4;
    }
    Some(out)
}

/// Unpacks 2-bit TurboQuant bytes into codes in `0..4` (`Lux.Exec.Quant.unpackTq2`).
pub fn unpack_tq2(bs: &[u8]) -> Option<Vec<u8>> {
    if bs.len() > usize::MAX / 4 {
        return None;
    }
    let mut out: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < bs.len() {
        let b = bs[i];
        out.push(field(2, b, 0));
        out.push(field(2, b, 1));
        out.push(field(2, b, 2));
        out.push(field(2, b, 3));
        i += 1;
    }
    Some(out)
}

/// Packs 1-bit QJL codes (`x < 2`), 8 per byte (`Lux.Exec.Quant.packQjl`).
pub fn pack_qjl(xs: &[u8]) -> Option<Vec<u8>> {
    if xs.len() % 8 != 0 {
        return None;
    }
    let mut out: Vec<u8> = Vec::new();
    let mut ok = true;
    let mut i: usize = 0;
    while ok && i < xs.len() {
        let mut lane: [u8; 8] = [0u8; 8];
        let mut t: usize = 0;
        while ok && t < 8 {
            let v = xs[i + t];
            if v >= 2 {
                ok = false;
            } else {
                lane[t] = v;
            }
            t += 1;
        }
        if ok {
            out.push(qjl_byte(lane));
        }
        i += 8;
    }
    if ok {
        Some(out)
    } else {
        None
    }
}

/// Unpacks 1-bit QJL bytes into bits in `0..2` (`Lux.Exec.Quant.unpackQjl`).
pub fn unpack_qjl(bs: &[u8]) -> Option<Vec<u8>> {
    if bs.len() > usize::MAX / 8 {
        return None;
    }
    let mut out: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < bs.len() {
        let b = bs[i];
        let mut t: u8 = 0;
        while t < 8 {
            out.push(field(1, b, t));
            t += 1;
        }
        i += 1;
    }
    Some(out)
}

// ---- TurboQuant presets & sizes (V09-TQ-1, Quant.lean) ----

/// TurboQuant codec format preset (`Lux.Exec.Quant.Fmt`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub enum TqFmt {
    Tq4MseV4,
    Tq4V4,
    Tq4V4Noqjl,
    Tq3V4,
    Tq3V2,
}

/// Parses a TurboQuant format name (`Lux.Exec.Quant.Fmt.ofString?`).
pub fn tq_fmt_of_bytes(name: &[u8]) -> Option<TqFmt> {
    if eq_bytes(name, b"tq4_mse_v4") {
        Some(TqFmt::Tq4MseV4)
    } else if eq_bytes(name, b"tq4_v4") {
        Some(TqFmt::Tq4V4)
    } else if eq_bytes(name, b"tq4_v4_noqjl") {
        Some(TqFmt::Tq4V4Noqjl)
    } else if eq_bytes(name, b"tq3_v4") {
        Some(TqFmt::Tq3V4)
    } else if eq_bytes(name, b"tq3_v2") {
        Some(TqFmt::Tq3V2)
    } else {
        None
    }
}

/// Validates codec format and head dimension (`dim > 0 && dim % 8 == 0`, `Lux.Exec.Quant.codecFmt?`).
pub fn tq_codec_fmt(name: &[u8], dim: i64) -> Option<TqFmt> {
    if dim <= 0 || dim % 8 != 0 {
        None
    } else {
        tq_fmt_of_bytes(name)
    }
}

pub fn tq_use_qjl(f: TqFmt) -> bool {
    match f {
        TqFmt::Tq4MseV4 | TqFmt::Tq4V4Noqjl => false,
        TqFmt::Tq4V4 | TqFmt::Tq3V4 | TqFmt::Tq3V2 => true,
    }
}

pub fn tq_k_mse_bits(f: TqFmt) -> u8 {
    match f {
        TqFmt::Tq4MseV4 => 4,
        TqFmt::Tq4V4 | TqFmt::Tq4V4Noqjl => 3,
        TqFmt::Tq3V4 | TqFmt::Tq3V2 => 2,
    }
}

pub fn tq_v_mse_bits(f: TqFmt) -> u8 {
    match f {
        TqFmt::Tq3V2 => 2,
        TqFmt::Tq4MseV4 | TqFmt::Tq4V4 | TqFmt::Tq4V4Noqjl | TqFmt::Tq3V4 => 4,
    }
}

/// Per-token packed byte counts `(k_packed, k_qjl_packed, v_packed, num_fp16_scalars)`
/// (`Lux.Exec.Quant.bytesPerToken`).
pub fn tq_bytes_per_token(f: TqFmt, dim: u64) -> (u64, u64, u64, u64) {
    let k_bits = tq_k_mse_bits(f);
    let v_bits = tq_v_mse_bits(f);
    let k_packed = if k_bits == 2 { dim / 4 } else { dim / 2 };
    let k_qjl = if k_bits == 2 { dim / 8 } else { 0 };
    let v_packed = if v_bits == 2 { dim / 4 } else { dim / 2 };
    let scalars = if tq_use_qjl(f) { 3 } else { 2 };
    (k_packed, k_qjl, v_packed, scalars)
}

/// Effective group size `eff_g` (`kv_quant_stream.py:137-139`, `Lux.Exec.Quant.effG`):
/// starts at `min(g, dim)` and halves while `dim % e != 0 && e > 2`.
pub fn eff_g(g: u64, dim: u64) -> u64 {
    let mut e = if g < dim { g } else { dim };
    if e == 0 {
        return 0;
    }
    while dim % e != 0 && e > 2 {
        e /= 2;
    }
    e
}

/// Packed bytes of one `k8v4` row of width `dim` with group size `g`:
/// `dim + 2*(dim/g) + dim/2 + 2*(dim/g)` (`Lux.Exec.Quant.k8v4Bytes`).
pub fn k8v4_bytes(dim: u64, g: u64) -> Option<u64> {
    if g == 0 {
        return None;
    }
    let groups = dim / g;
    match mul_u64(4, groups) {
        None => None,
        Some(scales) => match add_u64(dim, dim / 2) {
            None => None,
            Some(codes) => add_u64(codes, scales),
        },
    }
}

/// BF16 equivalent bytes of one K+V row: `4 * dim` (`Lux.Exec.Quant.bf16Bytes`).
pub fn bf16_bytes(dim: u64) -> Option<u64> {
    mul_u64(4, dim)
}

// ---- V09-TQ-5: bucketize, QJL sign bit, and LUT dequantization ----

/// `torch.bucketize(z, thresholds, right=False)` (`Lux.Exec.TurboQuant.bucketize`):
/// the count of thresholds strictly less than `z`.
pub fn bucketize(thresholds: &[i64], z: i64) -> usize {
    let mut count: usize = 0;
    let mut i: usize = 0;
    while i < thresholds.len() {
        if thresholds[i] < z {
            count += 1;
        }
        i += 1;
    }
    count
}

/// `qjl_bits = (proj >= 0).to(uint8)` (`Lux.Exec.TurboQuant.qjlBit`).
pub fn qjl_bit(proj: i64) -> u8 {
    if proj >= 0 {
        1
    } else {
        0
    }
}

/// 1-bit QJL sign LUT value `2 * b - 1` in `{-1, +1}` (`Lux.Exec.TurboQuant.qjlSign`).
pub fn qjl_sign(bit: u8) -> i8 {
    if (bit & 1) == 0 {
        -1
    } else {
        1
    }
}

/// 4-bit LUT dequantization over a discrete `codebook` of length `>= 16`.
pub fn lut_dequant4(codebook: &[i64], bs: &[u8]) -> Option<Vec<i64>> {
    if codebook.len() < 16 || bs.len() > usize::MAX / 2 {
        return None;
    }
    let mut out: Vec<i64> = Vec::new();
    let mut i: usize = 0;
    while i < bs.len() {
        let b = bs[i];
        out.push(codebook[field(4, b, 0) as usize]);
        out.push(codebook[field(4, b, 1) as usize]);
        i += 1;
    }
    Some(out)
}

/// 2-bit LUT dequantization over a discrete `codebook` of length `>= 4`.
pub fn lut_dequant2(codebook: &[i64], bs: &[u8]) -> Option<Vec<i64>> {
    if codebook.len() < 4 || bs.len() > usize::MAX / 4 {
        return None;
    }
    let mut out: Vec<i64> = Vec::new();
    let mut i: usize = 0;
    while i < bs.len() {
        let b = bs[i];
        out.push(codebook[field(2, b, 0) as usize]);
        out.push(codebook[field(2, b, 1) as usize]);
        out.push(codebook[field(2, b, 2) as usize]);
        out.push(codebook[field(2, b, 3) as usize]);
        i += 1;
    }
    Some(out)
}

/// 3-bit joint-nibble MSE LUT dequantization over a `codebook` of length `>= 8`.
pub fn lut_dequant3_mse(codebook: &[i64], bs: &[u8]) -> Option<Vec<i64>> {
    if codebook.len() < 8 || bs.len() > usize::MAX / 2 {
        return None;
    }
    let mut out: Vec<i64> = Vec::new();
    let mut i: usize = 0;
    while i < bs.len() {
        let b = bs[i];
        let (m0, _) = nib3_split(field(4, b, 0));
        let (m1, _) = nib3_split(field(4, b, 1));
        out.push(codebook[m0 as usize]);
        out.push(codebook[m1 as usize]);
        i += 1;
    }
    Some(out)
}

/// 3-bit joint-nibble QJL sign LUT dequantization (`{-1, +1}`).
pub fn lut_dequant3_qjl(bs: &[u8]) -> Option<Vec<i8>> {
    if bs.len() > usize::MAX / 2 {
        return None;
    }
    let mut out: Vec<i8> = Vec::new();
    let mut i: usize = 0;
    while i < bs.len() {
        let b = bs[i];
        let (_, s0) = nib3_split(field(4, b, 0));
        let (_, s1) = nib3_split(field(4, b, 1));
        out.push(qjl_sign(s0));
        out.push(qjl_sign(s1));
        i += 1;
    }
    Some(out)
}

/// 1-bit QJL sign LUT dequantization (`{-1, +1}`).
pub fn lut_dequant_qjl(bs: &[u8]) -> Option<Vec<i8>> {
    if bs.len() > usize::MAX / 8 {
        return None;
    }
    let mut out: Vec<i8> = Vec::new();
    let mut i: usize = 0;
    while i < bs.len() {
        let b = bs[i];
        let mut t: u8 = 0;
        while t < 8 {
            out.push(qjl_sign(field(1, b, t)));
            t += 1;
        }
        i += 1;
    }
    Some(out)
}

// ---- V09-TQ-6: TurboQuantLayerCache.append flush state machine ----

/// Counts of `TurboQuantLayerCache` (`Lux.Exec.TurboQuant.TqFlushSt`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub struct TqFlushState {
    pub total: u64,
    pub sink: u64,
    pub tiles: u64,
    pub tail: u64,
}

/// Empty initial flush state.
pub fn tq_flush_init() -> TqFlushState {
    TqFlushState {
        total: 0,
        sink: 0,
        tiles: 0,
        tail: 0,
    }
}

/// `TurboQuantLayerCache.append` on token counts (`Lux.Exec.TurboQuant.tqAppend` +
/// `flushWhile_eq`). Returns `None` if `tile_size == 0` or any counter overflows `u64`.
pub fn tq_append(
    tile_size: u64,
    sink_cap: u64,
    recent_window: u64,
    s: TqFlushState,
    t: u64,
) -> Option<TqFlushState> {
    if tile_size == 0 {
        return None;
    }
    if t == 0 {
        return Some(s);
    }
    let total_new = match add_u64(s.total, t) {
        None => return None,
        Some(v) => v,
    };
    let sink_room = if sink_cap > s.sink {
        sink_cap - s.sink
    } else {
        0
    };
    let take = if sink_room < t { sink_room } else { t };
    let sink_new = match add_u64(s.sink, take) {
        None => return None,
        Some(v) => v,
    };
    let rem = t - take;
    if rem == 0 {
        return Some(TqFlushState {
            total: total_new,
            sink: sink_new,
            tiles: s.tiles,
            tail: s.tail,
        });
    }
    let tail_tmp = match add_u64(s.tail, rem) {
        None => return None,
        Some(v) => v,
    };
    let excess = if tail_tmp > recent_window {
        tail_tmp - recent_window
    } else {
        0
    };
    let n_new = excess / tile_size;
    let tiles_new = match add_u64(s.tiles, n_new) {
        None => return None,
        Some(v) => v,
    };
    // `n_new * tile_size <= excess <= tail_tmp <= u64::MAX`, so multiplication cannot overflow.
    let flushed = n_new * tile_size;
    let tail_new = tail_tmp - flushed;
    Some(TqFlushState {
        total: total_new,
        sink: sink_new,
        tiles: tiles_new,
        tail: tail_new,
    })
}

/// Runs a sequence of chunk appends starting from [`tq_flush_init`] (`Lux.Exec.TurboQuant.tqRun`).
pub fn tq_run(
    tile_size: u64,
    sink_cap: u64,
    recent_window: u64,
    chunks: &[u64],
) -> Option<TqFlushState> {
    if tile_size == 0 {
        return None;
    }
    let mut st = tq_flush_init();
    let mut i: usize = 0;
    while i < chunks.len() {
        match tq_append(tile_size, sink_cap, recent_window, st, chunks[i]) {
            None => return None,
            Some(next) => st = next,
        }
        i += 1;
    }
    Some(st)
}

/// Post-sink half-open span `[i * tile_size, (i + 1) * tile_size)` (`Lux.Exec.TurboQuant.tileSpan`).
pub fn tq_tile_span(tile_size: u64, tile_idx: u64) -> Option<(u64, u64)> {
    if tile_size == 0 {
        return None;
    }
    match mul_u64(tile_idx, tile_size) {
        None => None,
        Some(start) => match add_u64(tile_idx, 1) {
            None => None,
            Some(next_idx) => match mul_u64(next_idx, tile_size) {
                None => None,
                Some(end) => Some((start, end)),
            },
        },
    }
}

// ---- V09-TQ-7: Middle-tile causal mask skip predicate ----

/// Maximum of `xs`, or `0` when empty (`Lux.Exec.TurboQuant.listMax`).
pub fn tq_list_max(xs: &[u64]) -> u64 {
    let mut m: u64 = 0;
    let mut i: usize = 0;
    while i < xs.len() {
        if xs[i] > m {
            m = xs[i];
        }
        i += 1;
    }
    m
}

/// Minimum of `xs`, or `0` when empty (`Lux.Exec.TurboQuant.listMin`).
pub fn tq_list_min(xs: &[u64]) -> u64 {
    if xs.is_empty() {
        return 0;
    }
    let mut m = xs[0];
    let mut i: usize = 1;
    while i < xs.len() {
        if xs[i] < m {
            m = xs[i];
        }
        i += 1;
    }
    m
}

/// `tile_needs_causal = causal && q_pos.len() > 1 && min(q_pos) <= max(tile_pos)`
/// (`Lux.Exec.TurboQuant.tileNeedsCausal`).
pub fn tq_tile_needs_causal(causal: bool, q_pos: &[u64], tile_pos: &[u64]) -> bool {
    causal && q_pos.len() > 1 && tq_list_min(q_pos) <= tq_list_max(tile_pos)
}

/// Visibility of key position `p` to query position `q` after the middle-tile mask decision
/// (`Lux.Exec.TurboQuant.tileVisible`).
pub fn tq_tile_visible(causal: bool, q_pos: &[u64], tile_pos: &[u64], q: u64, p: u64) -> bool {
    if tq_tile_needs_causal(causal, q_pos, tile_pos) {
        p <= q
    } else {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k8v4_nibble_pack_unpack_and_vectors() {
        // Lean packI4_vector: [-7, 7, 1, -1] -> [0xF1, 0x79]
        assert_eq!(pack_i4(&[-7, 7, 1, -1]), Some(vec![0xF1, 0x79]));
        assert_eq!(unpack_i4(&[0xF1, 0x79]), Some(vec![-7, 7, 1, -1]));

        // Full byte bijection over 0..=255
        let all_bytes: Vec<u8> = (0..=255u8).collect();
        let unpacked = unpack_i4(&all_bytes).unwrap();
        assert_eq!(unpacked.len(), 512);
        assert_eq!(pack_i4(&unpacked), Some(all_bytes));

        // Reject odd length and out-of-range int4 codes
        assert_eq!(pack_i4(&[0]), None);
        assert_eq!(pack_i4(&[-9, 0]), None);
        assert_eq!(pack_i4(&[0, 8]), None);
        // -8 is valid in [-8, 7]
        assert_eq!(pack_i4(&[-8, 7]), Some(vec![0xF0]));
        assert_eq!(unpack_i4(&[0xF0]), Some(vec![-8, 7]));
    }

    #[test]
    fn tq_all_bitwidths_roundtrip_and_noqjl_dead_bits() {
        let all_bytes: Vec<u8> = (0..=255u8).collect();

        // 4-bit
        let u4 = unpack_tq4(&all_bytes).unwrap();
        assert_eq!(pack_tq4(&u4), Some(all_bytes.clone()));
        assert_eq!(pack_tq4(&[0]), None);
        assert_eq!(pack_tq4(&[16, 0]), None);

        // 3-bit + 1-bit QJL joint nibble
        let (ms, ss) = unpack_tq3(&all_bytes).unwrap();
        assert_eq!(pack_tq3(&ms, &ss), Some(all_bytes.clone()));
        assert_eq!(pack_tq3(&[0, 1], &[0]), None);
        assert_eq!(pack_tq3(&[8, 0], &[0, 0]), None);
        assert_eq!(pack_tq3(&[0, 0], &[2, 0]), None);

        // noqjl_dead_bits: s = 0 keeps bits 0 and 4 clear (b & 0x11 == 0)
        let ms_all: Vec<u8> = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let ss_zero: Vec<u8> = vec![0; 8];
        let packed_noqjl = pack_tq3(&ms_all, &ss_zero).unwrap();
        for &b in &packed_noqjl {
            assert_eq!(b & 0x11, 0);
        }
        assert_eq!(unpack_tq3(&packed_noqjl), Some((ms_all, ss_zero)));

        // 2-bit
        let u2 = unpack_tq2(&all_bytes).unwrap();
        assert_eq!(pack_tq2(&u2), Some(all_bytes.clone()));
        assert_eq!(pack_tq2(&[0, 1, 2]), None);
        assert_eq!(pack_tq2(&[0, 1, 2, 4]), None);

        // 1-bit QJL
        let u1 = unpack_qjl(&all_bytes).unwrap();
        assert_eq!(pack_qjl(&u1), Some(all_bytes));
        assert_eq!(pack_qjl(&[0; 7]), None);
        assert_eq!(pack_qjl(&[0, 0, 0, 0, 0, 0, 0, 2]), None);
    }

    #[test]
    fn tq_presets_eff_g_and_sizes() {
        // bytesPerToken_128
        assert_eq!(tq_bytes_per_token(TqFmt::Tq4MseV4, 128), (64, 0, 64, 2));
        assert_eq!(tq_bytes_per_token(TqFmt::Tq4V4, 128), (64, 0, 64, 3));
        assert_eq!(tq_bytes_per_token(TqFmt::Tq4V4Noqjl, 128), (64, 0, 64, 2));
        assert_eq!(tq_bytes_per_token(TqFmt::Tq3V4, 128), (32, 16, 64, 3));
        assert_eq!(tq_bytes_per_token(TqFmt::Tq3V2, 128), (32, 16, 32, 3));

        // codecFmt_checks
        assert_eq!(tq_codec_fmt(b"tq3_v2", 64), Some(TqFmt::Tq3V2));
        assert_eq!(tq_codec_fmt(b"tq3_v2", 12), None);
        assert_eq!(tq_codec_fmt(b"tq3_v2", 0), None);
        assert_eq!(tq_codec_fmt(b"tq3_v2", -8), None);
        assert_eq!(tq_codec_fmt(b"tq2", 64), None);

        // effG_vectors
        assert_eq!(eff_g(32, 256), 32);
        assert_eq!(eff_g(32, 80), 16);
        assert_eq!(eff_g(32, 7), 7);
        assert_eq!(eff_g(4, 6), 2);
        assert_eq!(eff_g(4, 5), 2);
        assert_eq!(eff_g(32, 1), 1);
        assert_eq!(eff_g(0, 128), 0);

        // ratio_vectors
        assert_eq!(bf16_bytes(128).unwrap() * 13, k8v4_bytes(128, 32).unwrap() * 32);
        assert_eq!(bf16_bytes(128).unwrap() * 7, k8v4_bytes(128, 16).unwrap() * 16);
        assert_eq!(bf16_bytes(128).unwrap(), k8v4_bytes(128, 8).unwrap() * 2);
        assert_eq!(k8v4_bytes(128, 0), None);
        assert_eq!(bf16_bytes(u64::MAX), None);
    }

    #[test]
    fn bucketize_and_lut_dequant_roundtrip() {
        let t3 = [-10i64, 0, 10];
        assert_eq!(bucketize(&t3, -11), 0);
        assert_eq!(bucketize(&t3, -10), 0); // right=False: strictly <
        assert_eq!(bucketize(&t3, -9), 1);
        assert_eq!(bucketize(&t3, 0), 1);
        assert_eq!(bucketize(&t3, 1), 2);
        assert_eq!(bucketize(&t3, 10), 2);
        assert_eq!(bucketize(&t3, 11), 3);

        let cb4: Vec<i64> = (0..16).map(|i| i * 10 - 75).collect();
        let t15: Vec<i64> = (0..15).map(|i| i * 10 - 70).collect();
        let zs = [-100i64, -70, -69, 0, 5, 70, 71, 200];
        let idxs: Vec<u8> = zs.iter().map(|&z| bucketize(&t15, z) as u8).collect();
        let packed = pack_tq4(&idxs).unwrap();
        let expected: Vec<i64> = idxs.iter().map(|&idx| cb4[idx as usize]).collect();
        assert_eq!(lut_dequant4(&cb4, &packed), Some(expected));

        // 3-bit + QJL LUT
        let cb3: Vec<i64> = (0..8).map(|i| i * 100).collect();
        let ms = [0u8, 3, 5, 7];
        let projs = [-5i64, 0, 1, -1];
        let ss: Vec<u8> = projs.iter().map(|&p| qjl_bit(p)).collect();
        let p3 = pack_tq3(&ms, &ss).unwrap();
        assert_eq!(lut_dequant3_mse(&cb3, &p3), Some(vec![0, 300, 500, 700]));
        assert_eq!(lut_dequant3_qjl(&p3), Some(vec![-1, 1, 1, -1]));

        // 1-bit QJL LUT
        let p_qjl = pack_qjl(&[0, 1, 0, 1, 1, 1, 0, 0]).unwrap();
        assert_eq!(
            lut_dequant_qjl(&p_qjl),
            Some(vec![-1, 1, -1, 1, 1, 1, -1, -1])
        );

        // 2-bit LUT
        let cb2 = [-3i64, -1, 1, 3];
        let p2 = pack_tq2(&[0, 1, 2, 3]).unwrap();
        assert_eq!(lut_dequant2(&cb2, &p2), Some(vec![-3, -1, 1, 3]));
    }

    #[test]
    fn tq_flush_chunking_independence_and_causal_predicate() {
        // Chunking independence for default (tile_size=2048, S=16, W=128)
        let chunks_a = [5u64, 11, 100, 2000, 1, 3000, 500];
        let total: u64 = chunks_a.iter().sum();
        let st_a = tq_run(2048, 16, 128, &chunks_a).unwrap();
        let st_one_shot = tq_run(2048, 16, 128, &[total]).unwrap();
        assert_eq!(st_a, st_one_shot);
        assert_eq!(st_a.total, total);
        assert_eq!(st_a.sink, 16);
        assert_eq!(st_a.tiles, (total - 16 - 128) / 2048);
        assert_eq!(st_a.sink + st_a.tail + 2048 * st_a.tiles, total);
        assert!(st_a.tail < 128 + 2048);

        // Zero tile_size and overflow checks
        assert_eq!(tq_append(0, 16, 128, tq_flush_init(), 1), None);
        assert_eq!(tq_run(0, 16, 128, &[]), None);
        let near_max = TqFlushState {
            total: u64::MAX,
            sink: 16,
            tiles: 0,
            tail: 0,
        };
        assert_eq!(tq_append(2048, 16, 128, near_max, 1), None);

        // Tile spans
        assert_eq!(tq_tile_span(2048, 0), Some((0, 2048)));
        assert_eq!(tq_tile_span(2048, 1), Some((2048, 4096)));
        assert_eq!(tq_tile_span(0, 0), None);
        assert_eq!(tq_tile_span(2, u64::MAX / 2), None);

        // V09-TQ-7 causal predicate (sound even on non-monotonic tile_pos!)
        assert!(tq_tile_needs_causal(true, &[10, 11], &[12, 5])); // max=12 >= min=10
        assert!(!tq_tile_needs_causal(true, &[10, 11], &[9, 5])); // max=9 < min=10
        assert!(!tq_tile_needs_causal(true, &[10], &[20, 30])); // decode q_len=1 bypasses
        assert!(!tq_tile_needs_causal(false, &[10, 11], &[20, 30])); // non-causal bypasses
        assert!(tq_tile_visible(true, &[10, 11], &[12, 5], 10, 5));
        assert!(!tq_tile_visible(true, &[10, 11], &[12, 5], 10, 12));
    }
}

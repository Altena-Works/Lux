//! Deterministic IEEE-754 `f16` / `bf16` bit conversions and RNE rounding (`Lux.Exec.Float`).
//!
//! Bit-exact match with `D:/works/lux-formal/Lux/Exec/Float.lean` and the `V-F16` vector contract:
//! - Finite conversions use Round-to-Nearest, Ties-to-Even (RNE).
//! - Overflow rounds to signed infinity; underflow flows through binary16 subnormals to signed zero.
//! - NaN preserves sign and top payload bits with the quiet bit forced (`0x7E00` / `0x0040`).
//! - Widenings `f16 -> f32` and `bf16 -> f32` are exact (quietening signalling NaN).

/// RNE shift-right of `m / 2^s` for `1 <= s <= 31`.
#[inline]
fn shr_rne(m: u32, s: u32) -> u32 {
    let q = m >> s;
    let rem = m & ((1u32 << s) - 1);
    let half = 1u32 << (s - 1);
    if rem > half || (rem == half && (q & 1) == 1) {
        q + 1
    } else {
        q
    }
}

/// IEEE-754 `binary32` bit pattern -> `binary16` bit pattern (RNE).
#[inline]
pub fn f32_bits_to_f16_bits(x: u32) -> u16 {
    let sign = (x >> 16) & 0x8000;
    let e = (x >> 23) & 0xFF;
    let m = x & 0x7F_FFFF;
    let r = if e == 0xFF {
        if m == 0 {
            0x7C00
        } else {
            0x7E00 | (m >> 13)
        }
    } else if e >= 143 {
        0x7C00
    } else if e >= 113 {
        shr_rne(((e - 112) << 23) | m, 13)
    } else if e >= 102 {
        shr_rne(0x80_0000 | m, 126 - e)
    } else {
        0
    };
    (sign | r) as u16
}

/// Converts an `f32` value to IEEE-754 `binary16` bits using deterministic RNE.
#[inline]
pub fn f32_to_f16_bits(x: f32) -> u16 {
    f32_bits_to_f16_bits(x.to_bits())
}

/// Shift a nonzero 10-bit binary16 subnormal mantissa left until bit 10 is set.
#[inline]
fn normalize_sub(mut m: u32) -> (u32, u32) {
    let mut k = 0u32;
    while (m & 0x400) == 0 {
        m <<= 1;
        k += 1;
    }
    (m, k)
}

/// IEEE-754 `binary16` bit pattern -> `binary32` bit pattern (exact).
#[inline]
pub fn f16_bits_to_f32_bits(h: u16) -> u32 {
    let h = u32::from(h);
    let sign = (h & 0x8000) << 16;
    let e = (h >> 10) & 0x1F;
    let m = h & 0x3FF;
    if e == 0x1F {
        if m == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (m << 13)
        }
    } else if e != 0 {
        sign | ((e + 112) << 23) | (m << 13)
    } else if m == 0 {
        sign
    } else {
        let (m_norm, k) = normalize_sub(m);
        sign | ((113 - k) << 23) | ((m_norm & 0x3FF) << 13)
    }
}

/// Converts IEEE-754 `binary16` bits to `f32` (exact).
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    f32::from_bits(f16_bits_to_f32_bits(h))
}

/// IEEE-754 `binary32` bit pattern -> `bfloat16` bit pattern (RNE).
#[inline]
pub fn f32_bits_to_bf16_bits(x: u32) -> u16 {
    if (x & 0x7FFF_FFFF) > 0x7F80_0000 {
        ((x >> 16) | 0x0040) as u16
    } else {
        let lsb = (x >> 16) & 1;
        ((x + 0x7FFF + lsb) >> 16) as u16
    }
}

/// Converts an `f32` value to `bfloat16` bits using deterministic RNE.
#[inline]
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    f32_bits_to_bf16_bits(x.to_bits())
}

/// `bfloat16` bit pattern -> `binary32` bit pattern (exact; NaN gets the quiet bit).
#[inline]
pub fn bf16_bits_to_f32_bits(b: u16) -> u32 {
    let x = u32::from(b) << 16;
    if (b & 0x7FFF) > 0x7F80 {
        x | 0x0040_0000
    } else {
        x
    }
}

/// Converts `bfloat16` bits to `f32` (exact).
#[inline]
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits(bf16_bits_to_f32_bits(b))
}

/// Rounds `f32` through `binary16` (RNE) and widens back to `f32`.
#[inline]
pub fn round_to_f16(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

/// Rounds `f32` through `bfloat16` (RNE) and widens back to `f32`.
#[inline]
pub fn round_to_bf16(x: f32) -> f32 {
    bf16_bits_to_f32(f32_to_bf16_bits(x))
}

/// Rounds an exact rational `num / den` (`den > 0`) to the nearest integer, ties to even
/// (`Lux.Exec.Float.roundTiesEvenInt`, map D12).
#[inline]
pub fn round_ties_even_rat(num: i64, den: u64) -> Option<i64> {
    if den == 0 {
        return None;
    }
    let n = i128::from(num);
    let d = i128::from(den);
    let fl = n.div_euclid(d);
    let rem = n.rem_euclid(d);
    let twice_rem = rem * 2;
    let res = if twice_rem < d {
        fl
    } else if twice_rem > d {
        fl + 1
    } else if fl.rem_euclid(2) == 0 {
        fl
    } else {
        fl + 1
    };
    i64::try_from(res).ok()
}

/// IEEE-754 RNE rounding of `f32` to integral `f32` (map D12).
#[inline]
pub fn round_ties_even_f32(x: f32) -> f32 {
    x.round_ties_even()
}

/// IEEE-754 RNE rounding of `f64` to integral `f64` (map D12).
#[inline]
pub fn round_ties_even_f64(x: f64) -> f64 {
    x.round_ties_even()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_to_f16_lean_kernel_edges() {
        assert_eq!(f32_bits_to_f16_bits(0x0000_0000), 0x0000);
        assert_eq!(f32_bits_to_f16_bits(0x8000_0000), 0x8000);
        assert_eq!(f32_bits_to_f16_bits(0x3380_0000), 0x0001);
        assert_eq!(f32_bits_to_f16_bits(0x3300_0000), 0x0000);
        assert_eq!(f32_bits_to_f16_bits(0x3300_0001), 0x0001);
        assert_eq!(f32_bits_to_f16_bits(0x33C0_0000), 0x0002);
        assert_eq!(f32_bits_to_f16_bits(0x387F_C000), 0x03FF);
        assert_eq!(f32_bits_to_f16_bits(0x3880_0000), 0x0400);
        assert_eq!(f32_bits_to_f16_bits(0x387F_FFFF), 0x0400);
        assert_eq!(f32_bits_to_f16_bits(0x3F80_0000), 0x3C00);
        assert_eq!(f32_bits_to_f16_bits(0xC000_0000), 0xC000);
        assert_eq!(f32_bits_to_f16_bits(0x3F80_1000), 0x3C00);
        assert_eq!(f32_bits_to_f16_bits(0x3F80_3000), 0x3C02);
        assert_eq!(f32_bits_to_f16_bits(0x477F_E000), 0x7BFF);
        assert_eq!(f32_bits_to_f16_bits(0x477F_EF00), 0x7BFF);
        assert_eq!(f32_bits_to_f16_bits(0x477F_F000), 0x7C00);
        assert_eq!(f32_bits_to_f16_bits(0xC77F_F000), 0xFC00);
        assert_eq!(f32_bits_to_f16_bits(0x7F7F_FFFF), 0x7C00);
        assert_eq!(f32_bits_to_f16_bits(0x7F80_0000), 0x7C00);
        assert_eq!(f32_bits_to_f16_bits(0xFF80_0000), 0xFC00);
        assert_eq!(f32_bits_to_f16_bits(0x7FC0_0000), 0x7E00);
        assert_eq!(f32_bits_to_f16_bits(0xFF80_0001), 0xFE00);
        assert_eq!(f32_bits_to_f16_bits(0x807F_FFFF), 0x8000);
    }

    #[test]
    fn f16_and_bf16_roundtrip_all_finite_values() {
        // Every finite f16 bit pattern widens to f32 and narrows back identically.
        for h in 0u16..=u16::MAX {
            let e = (h >> 10) & 0x1F;
            let m = h & 0x3FF;
            let f = f16_bits_to_f32_bits(h);
            let back = f32_bits_to_f16_bits(f);
            if e == 0x1F && m != 0 {
                // NaN gets quiet bit set (0x0200).
                assert_eq!(back, h | 0x0200, "f16 NaN h={h:#06x}");
            } else {
                assert_eq!(back, h, "f16 roundtrip h={h:#06x}");
            }
        }

        // Every finite bf16 bit pattern widens to f32 and narrows back identically.
        for b in 0u16..=u16::MAX {
            let f = bf16_bits_to_f32_bits(b);
            let back = f32_bits_to_bf16_bits(f);
            if (b & 0x7FFF) > 0x7F80 {
                assert_eq!(back, b | 0x0040, "bf16 NaN b={b:#06x}");
            } else {
                assert_eq!(back, b, "bf16 roundtrip b={b:#06x}");
            }
        }
    }

    #[test]
    fn bf16_and_rne_int_lean_edges() {
        assert_eq!(f32_bits_to_bf16_bits(0x3F80_0000), 0x3F80);
        assert_eq!(f32_bits_to_bf16_bits(0x8000_0000), 0x8000);
        assert_eq!(f32_bits_to_bf16_bits(0x3F80_8000), 0x3F80);
        assert_eq!(f32_bits_to_bf16_bits(0x3F81_8000), 0x3F82);
        assert_eq!(f32_bits_to_bf16_bits(0x3F80_8001), 0x3F81);
        assert_eq!(f32_bits_to_bf16_bits(0x7F7F_FFFF), 0x7F80);
        assert_eq!(f32_bits_to_bf16_bits(0xFF80_0000), 0xFF80);
        assert_eq!(f32_bits_to_bf16_bits(0x7F80_0001), 0x7FC0);
        assert_eq!(bf16_bits_to_f32_bits(0xC049), 0xC049_0000);
        assert_eq!(bf16_bits_to_f32_bits(0xFF81), 0xFFC1_0000);

        assert_eq!(round_ties_even_rat(1, 2), Some(0));
        assert_eq!(round_ties_even_rat(3, 2), Some(2));
        assert_eq!(round_ties_even_rat(5, 2), Some(2));
        assert_eq!(round_ties_even_rat(-1, 2), Some(0));
        assert_eq!(round_ties_even_rat(-3, 2), Some(-2));
        assert_eq!(round_ties_even_rat(-5, 2), Some(-2));
        assert_eq!(round_ties_even_rat(49, 100), Some(0));
        assert_eq!(round_ties_even_rat(51, 100), Some(1));
        assert_eq!(round_ties_even_rat(-251, 100), Some(-3));
        assert_eq!(round_ties_even_rat(-7, 1), Some(-7));
        assert_eq!(round_ties_even_rat(1, 0), None);
    }
}

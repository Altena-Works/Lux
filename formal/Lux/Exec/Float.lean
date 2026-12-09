/-!
# `binary16` / `bfloat16` bit conversions and RNE integer rounding (`Lux.Exec.Float`)

Core only (no Mathlib, Aeneas or `Lux.Rust`; `Lux.Check` (e) enforces it). Lean core keeps
`Float32 → f16`, `round` and friends opaque, so the conversions here are pure bit manipulation on
`UInt32` / `UInt16`, written the way the Rust reference path (`lux-math`) does them.

Contract (spec 2026-12-08-lux-v10 §3.2, parent spec §4.2 2, map D12 / D18 / D20):
- Finite values round to nearest, ties to even (RNE). Overflow goes to the signed infinity.
- `f32 → f16` underflows to a signed zero, through the binary16 subnormals.
- NaN keeps its sign and the top payload bits and gets the quiet bit (the `half` crate does the
  same). Vectors compare NaN by class only (`Lux.Contract.Encoding`), because torch and numpy pick
  other NaN payloads.
- The widenings `f16 → f32` and `bf16 → f32` are exact.

`decide +kernel` checks the edge values at the end of this file. The CPU cross-check against
`numpy.float16`, `struct` and `torch.bfloat16` is recorded in the R2-A report.
-/

namespace Lux.Exec.Float

/-- RNE of `m / 2^s` for `1 ≤ s ≤ 31`: shift right, then round on the dropped bits. -/
def shrRne (m s : UInt32) : UInt32 :=
  let q : UInt32 := m >>> s
  let rem : UInt32 := m &&& ((1 <<< s) - 1)
  let half : UInt32 := 1 <<< (s - 1)
  if rem > half || (rem == half && q &&& 1 == 1) then q + 1 else q

/-- IEEE-754 binary32 → binary16 bits, RNE. -/
def f32BitsToF16Bits (x : UInt32) : UInt16 :=
  let sign : UInt32 := (x >>> 16) &&& 0x8000
  let e : UInt32 := (x >>> 23) &&& 0xFF
  let m : UInt32 := x &&& 0x7FFFFF
  let r : UInt32 :=
    if e == 0xFF then
      if m == 0 then 0x7C00 else (0x7E00 : UInt32) ||| (m >>> 13)
    -- e ≥ 143: |x| ≥ 2^16 > 65520, so it rounds to infinity.
    else if e ≥ 143 then 0x7C00
    -- Normal binary16 exponent (unbiased ≥ -14). A carry out of the mantissa bumps the exponent;
    -- from 0x7BFF it lands exactly on 0x7C00 (infinity), which is the RNE overflow.
    else if e ≥ 113 then shrRne (((e - 112) <<< 23) ||| m) 13
    -- Subnormal binary16 (unit 2^-24): the value is (2^23 + m) · 2^(e - 150), i.e. that significand
    -- shifted right by 126 - e ∈ [14, 24]. A carry into bit 10 gives the smallest normal, correctly.
    else if e ≥ 102 then shrRne (0x800000 ||| m) (126 - e)
    -- |x| < 2^-25: below half the smallest subnormal (f32 zeros and subnormals included).
    else 0
  (sign ||| r).toUInt16

/-- Shift a nonzero 10-bit subnormal mantissa left until bit 10 is set; returns it and the shift.
Ten steps always suffice; once bit 10 is set the step is the identity. (`Nat.repeat` rather than own
recursion, whose compiler-generated `_unsafe_rec` is partial and rejected by `Lux.Check` (e).) -/
def normalizeSub (m : UInt32) : UInt32 × UInt32 :=
  Nat.repeat (fun p => if p.1 &&& 0x400 != 0 then p else (p.1 <<< 1, p.2 + 1)) 10 (m, 0)

/-- IEEE-754 binary16 → binary32 bits (exact). -/
def f16BitsToF32Bits (h : UInt16) : UInt32 :=
  let h : UInt32 := h.toUInt32
  let sign : UInt32 := (h &&& 0x8000) <<< 16
  let e : UInt32 := (h >>> 10) &&& 0x1F
  let m : UInt32 := h &&& 0x3FF
  if e == 0x1F then
    if m == 0 then sign ||| 0x7F800000 else sign ||| (0x7FC00000 : UInt32) ||| (m <<< 13)
  else if e != 0 then sign ||| ((e + 112) <<< 23) ||| (m <<< 13)
  else if m == 0 then sign
  else
    -- value = m · 2^-24 = 1.f · 2^(-14 - k)
    let (m', k) := normalizeSub m
    sign ||| ((113 - k) <<< 23) ||| ((m' &&& 0x3FF) <<< 13)

/-- IEEE-754 binary32 → bfloat16 bits, RNE (the upper half of the f32, rounded). -/
def f32BitsToBf16Bits (x : UInt32) : UInt16 :=
  if x &&& 0x7FFFFFFF > 0x7F800000 then ((x >>> 16) ||| 0x0040).toUInt16
  -- Non-NaN: x + 0x7FFF + lsb ≤ 0xFF808000 cannot wrap; 0x7F7FFFFF rounds to 0x7F80 (infinity).
  else
    let lsb : UInt32 := (x >>> 16) &&& 1
    ((x + 0x7FFF + lsb) >>> 16).toUInt16

/-- bfloat16 → binary32 bits (exact; NaN gets the quiet bit). -/
def bf16BitsToF32Bits (b : UInt16) : UInt32 :=
  let x : UInt32 := b.toUInt32 <<< 16
  if b &&& 0x7FFF > 0x7F80 then x ||| 0x00400000 else x

/-- Round a rational to the nearest integer, ties to even (map D12; Rust `round_ties_even`). -/
def roundTiesEvenInt (q : Rat) : Int :=
  let fl := q.num / q.den  -- `Int./` is floor division for a positive divisor
  let twiceRem := 2 * (q.num % q.den)
  if twiceRem < q.den then fl
  else if twiceRem > q.den then fl + 1
  else if fl % 2 == 0 then fl else fl + 1

/-! ## Edge values, checked by the kernel -/

-- f32 → f16: zeros, subnormals, the smallest normal, 1.0, the largest finite, overflow, Inf, NaN.
theorem f16_pos_zero : f32BitsToF16Bits 0x00000000 = 0x0000 := by decide +kernel
theorem f16_neg_zero : f32BitsToF16Bits 0x80000000 = 0x8000 := by decide +kernel
/-- 2^-24, the smallest binary16 subnormal. -/
theorem f16_min_sub : f32BitsToF16Bits 0x33800000 = 0x0001 := by decide +kernel
/-- 2^-25 is a tie between 0 and 2^-24: RNE picks the even 0. -/
theorem f16_half_min_sub_tie : f32BitsToF16Bits 0x33000000 = 0x0000 := by decide +kernel
/-- Just above 2^-25 rounds up to 2^-24. -/
theorem f16_above_half_min_sub : f32BitsToF16Bits 0x33000001 = 0x0001 := by decide +kernel
/-- 3·2^-25 is a tie between 2^-24 (odd) and 2^-23 (even): RNE picks 2^-23. -/
theorem f16_sub_tie_up : f32BitsToF16Bits 0x33C00000 = 0x0002 := by decide +kernel
/-- The largest subnormal, 1023 · 2^-24. -/
theorem f16_max_sub : f32BitsToF16Bits 0x387FC000 = 0x03FF := by decide +kernel
/-- 2^-14, the smallest normal. -/
theorem f16_min_normal : f32BitsToF16Bits 0x38800000 = 0x0400 := by decide +kernel
/-- The f32 just below 2^-14 rounds up across the subnormal/normal boundary. -/
theorem f16_round_to_min_normal : f32BitsToF16Bits 0x387FFFFF = 0x0400 := by decide +kernel
theorem f16_one : f32BitsToF16Bits 0x3F800000 = 0x3C00 := by decide +kernel
theorem f16_neg_two : f32BitsToF16Bits 0xC0000000 = 0xC000 := by decide +kernel
/-- 1 + 2^-11 is a tie between 1 (even) and 1 + 2^-10: RNE stays at 1. -/
theorem f16_tie_even_down : f32BitsToF16Bits 0x3F801000 = 0x3C00 := by decide +kernel
/-- 1 + 3·2^-11 is a tie between 1 + 2^-10 (odd) and 1 + 2^-9: RNE goes up. -/
theorem f16_tie_even_up : f32BitsToF16Bits 0x3F803000 = 0x3C02 := by decide +kernel
/-- 65504, the largest finite binary16. -/
theorem f16_max : f32BitsToF16Bits 0x477FE000 = 0x7BFF := by decide +kernel
/-- 65519 (just below the midpoint 65520) still rounds to 65504. -/
theorem f16_below_overflow : f32BitsToF16Bits 0x477FEF00 = 0x7BFF := by decide +kernel
/-- 65520 is the midpoint between 65504 (odd mantissa) and 2^16: RNE overflows to +Inf. -/
theorem f16_overflow_65520 : f32BitsToF16Bits 0x477FF000 = 0x7C00 := by decide +kernel
theorem f16_overflow_neg : f32BitsToF16Bits 0xC77FF000 = 0xFC00 := by decide +kernel
/-- The largest finite f32 overflows. -/
theorem f16_overflow_f32_max : f32BitsToF16Bits 0x7F7FFFFF = 0x7C00 := by decide +kernel
theorem f16_pos_inf : f32BitsToF16Bits 0x7F800000 = 0x7C00 := by decide +kernel
theorem f16_neg_inf : f32BitsToF16Bits 0xFF800000 = 0xFC00 := by decide +kernel
theorem f16_qnan : f32BitsToF16Bits 0x7FC00000 = 0x7E00 := by decide +kernel
/-- A signalling NaN whose payload sits below bit 13 stays a NaN (quiet bit set). -/
theorem f16_snan_low_payload : f32BitsToF16Bits 0xFF800001 = 0xFE00 := by decide +kernel
/-- f32 subnormals flush to a signed zero. -/
theorem f16_f32_sub : f32BitsToF16Bits 0x807FFFFF = 0x8000 := by decide +kernel

-- f16 → f32 (exact).
theorem f16_to_f32_zero : f16BitsToF32Bits 0x8000 = 0x80000000 := by decide +kernel
theorem f16_to_f32_min_sub : f16BitsToF32Bits 0x0001 = 0x33800000 := by decide +kernel
theorem f16_to_f32_max_sub : f16BitsToF32Bits 0x03FF = 0x387FC000 := by decide +kernel
theorem f16_to_f32_min_normal : f16BitsToF32Bits 0x0400 = 0x38800000 := by decide +kernel
theorem f16_to_f32_one : f16BitsToF32Bits 0x3C00 = 0x3F800000 := by decide +kernel
theorem f16_to_f32_max : f16BitsToF32Bits 0x7BFF = 0x477FE000 := by decide +kernel
theorem f16_to_f32_neg_inf : f16BitsToF32Bits 0xFC00 = 0xFF800000 := by decide +kernel
theorem f16_to_f32_nan : f16BitsToF32Bits 0x7E00 = 0x7FC00000 := by decide +kernel

-- f32 → bf16 → f32.
theorem bf16_one : f32BitsToBf16Bits 0x3F800000 = 0x3F80 := by decide +kernel
theorem bf16_neg_zero : f32BitsToBf16Bits 0x80000000 = 0x8000 := by decide +kernel
/-- Tie with an even upper half: stays. -/
theorem bf16_tie_even_down : f32BitsToBf16Bits 0x3F808000 = 0x3F80 := by decide +kernel
/-- Tie with an odd upper half: rounds up to even. -/
theorem bf16_tie_even_up : f32BitsToBf16Bits 0x3F818000 = 0x3F82 := by decide +kernel
theorem bf16_above_tie : f32BitsToBf16Bits 0x3F808001 = 0x3F81 := by decide +kernel
/-- The largest finite f32 overflows to +Inf. -/
theorem bf16_overflow : f32BitsToBf16Bits 0x7F7FFFFF = 0x7F80 := by decide +kernel
theorem bf16_neg_inf : f32BitsToBf16Bits 0xFF800000 = 0xFF80 := by decide +kernel
theorem bf16_snan_low_payload : f32BitsToBf16Bits 0x7F800001 = 0x7FC0 := by decide +kernel
theorem bf16_to_f32 : bf16BitsToF32Bits 0xC049 = 0xC0490000 := by decide +kernel
theorem bf16_to_f32_nan : bf16BitsToF32Bits 0xFF81 = 0xFFC10000 := by decide +kernel

-- RNE integer rounding: ties go to the even neighbour.
theorem rne_half : roundTiesEvenInt (1 / 2) = 0 := by decide +kernel
theorem rne_one_half : roundTiesEvenInt (3 / 2) = 2 := by decide +kernel
theorem rne_two_half : roundTiesEvenInt (5 / 2) = 2 := by decide +kernel
theorem rne_neg_half : roundTiesEvenInt (-1 / 2) = 0 := by decide +kernel
theorem rne_neg_one_half : roundTiesEvenInt (-3 / 2) = -2 := by decide +kernel
theorem rne_neg_two_half : roundTiesEvenInt (-5 / 2) = -2 := by decide +kernel
theorem rne_below_half : roundTiesEvenInt (49 / 100) = 0 := by decide +kernel
theorem rne_above_half : roundTiesEvenInt (51 / 100) = 1 := by decide +kernel
theorem rne_neg_above_half : roundTiesEvenInt (-251 / 100) = -3 := by decide +kernel
theorem rne_int : roundTiesEvenInt (-7) = -7 := by decide +kernel

end Lux.Exec.Float

import Lean.Data.Json

/-!
# Vector encoding (`Lux.Contract.Encoding`)

Core only (no Mathlib, Aeneas or `Lux.Rust`; `Lux.Check` (e) enforces it). Map §3.3, decision D18:

- Float bit patterns are `"0x"` plus exactly 4 (f16 / bf16), 8 (f32) or 16 (f64) hex digits. Output
  is lowercase; input accepts either case but not another width. Decimal JSON numbers are never
  used for floats: Lean's `ToJson Float` goes through a 6-digit `toString` (`0.1 + 0.2` ↦ `"0.3"`,
  `1e-20` ↦ `0`), and core has no `ToJson Float32`.
- `u64` values (and every integer that may exceed 2^53) are canonical decimal strings: digits only,
  no sign, no leading zero except `"0"`.
- NaN compares by class only (`bitsMatch`): Lean emits the canonical +qNaN, Rust on x86 −qNaN, and
  torch / numpy / `half` each pick their own payload.
-/

namespace Lux.Contract.Encoding

open Lean (Json)

/-! ## Hex bit strings -/

/-- `"0x"` and exactly `w` lowercase hex digits of `n mod 16^w`. -/
def hexOfNat (w n : Nat) : String :=
  let d := Nat.toDigits 16 (n % 16 ^ w)
  "0x" ++ String.ofList (List.replicate (w - d.length) '0' ++ d)

def hexDigit? (c : Char) : Option Nat :=
  if '0' ≤ c ∧ c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c ∧ c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
  else if 'A' ≤ c ∧ c ≤ 'F' then some (c.toNat - 'A'.toNat + 10)
  else none

/-- Inverse of `hexOfNat w`: `"0x"` (or `"0X"`), then exactly `w` hex digits. -/
def natOfHex? (w : Nat) (s : String) : Option Nat :=
  match s.toList with
  | '0' :: x :: ds =>
    if (x == 'x' || x == 'X') && ds.length == w then
      ds.foldlM (fun n c => (n * 16 + ·) <$> hexDigit? c) 0
    else none
  | _ => none

def encU16 (x : UInt16) : String := hexOfNat 4 x.toNat
def encU32 (x : UInt32) : String := hexOfNat 8 x.toNat
def encU64 (x : UInt64) : String := hexOfNat 16 x.toNat
def decU16? (s : String) : Option UInt16 := (natOfHex? 4 s).map Nat.toUInt16
def decU32? (s : String) : Option UInt32 := (natOfHex? 8 s).map Nat.toUInt32
def decU64? (s : String) : Option UInt64 := (natOfHex? 16 s).map Nat.toUInt64

/-! ## `u64` as a decimal string -/

def encU64Dec (x : UInt64) : String := toString x.toNat

/-- Canonical decimal `u64`: digits only, no leading zero (except `"0"`), below 2^64. -/
def decU64Dec? (s : String) : Option UInt64 :=
  let cs := s.toList
  if cs.isEmpty || !cs.all Char.isDigit || (cs.length > 1 && cs.head? == some '0') then none
  else
    let n := cs.foldl (fun n c => n * 10 + (c.toNat - '0'.toNat)) 0
    if n < 2 ^ 64 then some n.toUInt64 else none

/-! ## JSON -/

def jsonU16 (x : UInt16) : Json := .str (encU16 x)
def jsonU32 (x : UInt32) : Json := .str (encU32 x)
def jsonU64 (x : UInt64) : Json := .str (encU64 x)
def jsonU64Dec (x : UInt64) : Json := .str (encU64Dec x)

def fromJsonWith {α} (what : String) (dec : String → Option α) (j : Json) : Except String α := do
  let s ← j.getStr?
  match dec s with
  | some v => pure v
  | none => throw s!"expected {what}, got {s.quote}"

def fromJsonU16 : Json → Except String UInt16 := fromJsonWith "4-digit hex" decU16?
def fromJsonU32 : Json → Except String UInt32 := fromJsonWith "8-digit hex" decU32?
def fromJsonU64 : Json → Except String UInt64 := fromJsonWith "16-digit hex" decU64?
def fromJsonU64Dec : Json → Except String UInt64 := fromJsonWith "decimal u64" decU64Dec?

/-! ## Float classes -/

/-- IEEE-754 class of a bit pattern. -/
inductive FloatClass where
  | nan | inf | zero | subnormal | normal
  deriving DecidableEq, Repr, Inhabited

/-- Class of an interchange format with `eBits` exponent and `mBits` mantissa bits. -/
def classify (eBits mBits bits : Nat) : FloatClass :=
  let m := bits % 2 ^ mBits
  let e := bits / 2 ^ mBits % 2 ^ eBits
  if e == 2 ^ eBits - 1 then (if m == 0 then .inf else .nan)
  else if e == 0 then (if m == 0 then .zero else .subnormal)
  else .normal

def classF16 (x : UInt16) : FloatClass := classify 5 10 x.toNat
def classBf16 (x : UInt16) : FloatClass := classify 8 7 x.toNat
def classF32 (x : UInt32) : FloatClass := classify 8 23 x.toNat
def classF64 (x : UInt64) : FloatClass := classify 11 52 x.toNat

/-- Contract equality of float bits: a NaN matches any NaN, everything else needs equal bits. -/
def bitsMatch (cls : Nat → FloatClass) (got want : Nat) : Bool :=
  if cls want == .nan then cls got == .nan else got == want

def matchF16 (got want : UInt16) : Bool := bitsMatch (classify 5 10) got.toNat want.toNat
def matchBf16 (got want : UInt16) : Bool := bitsMatch (classify 8 7) got.toNat want.toNat
def matchF32 (got want : UInt32) : Bool := bitsMatch (classify 8 23) got.toNat want.toNat
def matchF64 (got want : UInt64) : Bool := bitsMatch (classify 11 52) got.toNat want.toNat

/-! ## Checks -/

theorem class_f16_qnan : classF16 0x7E00 = .nan := by decide +kernel
theorem class_f16_inf : classF16 0xFC00 = .inf := by decide +kernel
theorem class_f16_sub : classF16 0x0001 = .subnormal := by decide +kernel
theorem class_bf16_nan : classBf16 0xFFC1 = .nan := by decide +kernel
theorem class_f32_neg_zero : classF32 0x80000000 = .zero := by decide +kernel
theorem class_f32_normal : classF32 0x3F800000 = .normal := by decide +kernel
theorem class_f64_nan : classF64 0xFFF8000000000000 = .nan := by decide +kernel
/-- Lean's +qNaN and x86's −qNaN match; distinct non-NaN bits (e.g. ±0) do not. -/
theorem match_f32_nan_payloads : matchF32 0x7FC00000 0xFFC00000 = true := by decide +kernel
theorem match_f32_signed_zero : matchF32 0x00000000 0x80000000 = false := by decide +kernel
theorem match_f32_nan_vs_inf : matchF32 0x7F800000 0x7FC00000 = false := by decide +kernel

#guard encU32 0x3e99999a == "0x3e99999a"
#guard encU16 1 == "0x0001"
#guard encU64 0 == "0x0000000000000000"
#guard decU32? "0x3E99999A" == some 0x3e99999a
#guard decU32? "0x3e99999" == none                -- wrong width
#guard decU16? "0x3c00" == some 0x3c00
#guard decU16? "3c00" == none
#guard decU64? (encU64 0xFFF8000000000001) == some 0xFFF8000000000001
#guard encU64Dec 18446744073709551615 == "18446744073709551615"
#guard decU64Dec? "18446744073709551615" == some 18446744073709551615
#guard decU64Dec? "18446744073709551616" == none  -- 2^64
#guard decU64Dec? "007" == none
#guard decU64Dec? "-1" == none
#guard decU64Dec? "0" == some 0
#guard (fromJsonU32 (jsonU32 0xdeadbeef)).toOption == some 0xdeadbeef
#guard (fromJsonU64Dec (jsonU64Dec 9007199254740993)).toOption == some 9007199254740993

end Lux.Contract.Encoding

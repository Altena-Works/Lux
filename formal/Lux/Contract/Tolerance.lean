/-!
# Tolerance classes T0–T6 (`Lux.Contract.Tolerance`)

Core only. Map §3.4 (sources LX-NUM-1, TEST-MATH-1/4/5, DS-DEF-1, TEST-E2E-1, LX-RKV-ATTN-1,
LX-GATE-44). Decision D21: none of these bounds is proved; they are the empirical comparison policy
for FV families. Each vector file names its class in `tolerance_class` (`TolClass.tag`).

## T5 measurement (R2-A, 2026-12-09)

CPU only (`CUDA_VISIBLE_DEVICES=-1`), Windows 11, numpy 2.5.5, torch 2.11.0+cu128, Lean v4.36.0.
Reference: Lean `Float.exp` / `log` / `cos` / `sin` (libm, f64) run through `lake env lean --run`;
for f32 paths the f64 reference is rounded to f32, as a Lean-generated expected value would be.
20,000 uniform points per row, inputs drawn as f32 (exactly widened for the f64 paths). Distance is
`ulpDist` below. Maximum over the domains exp [-87, 88] and [-30, 0]; log 2^[-126, 127] and
[0.5, 2]; cos / sin [-π, π], [-1e3, 1e3] and [-1e6, 1e6]:

| path | exp | log | cos | sin |
|---|---|---|---|---|
| Python `math` (f64) | 0 | 0 | 0 | 0 |
| numpy f64 | 0 | 0 | 0 | 0 |
| torch f64 (CPU) | 1 | 1 | 1 | 1 |
| numpy f32 | 2 | 3 | 1 | 1 |
| torch f32 (CPU) | 1 | 1 | 1 | 1 |

The largest f32 distance is 3 ulp (numpy f32 `log` on [0.5, 2]; 32% of those points differ by at
least 1 ulp); the largest f64 distance is 1 ulp (torch). T5 is set to the measured maximum plus one
ulp of margin for inputs the sample did not hit: **4 ulp in f32, 2 ulp in f64**. This confirms the
provisional "4 ulp in f32" of map §3.4. Outside these domains (overflow, `log` of x ≤ 0, |x| > 1e6
for cos / sin) T5 makes no claim; such cases compare by class (`Lux.Contract.Encoding.bitsMatch`).
-/

namespace Lux.Contract.Tolerance

/-- The seven tolerance classes of map §3.4. -/
inductive TolClass where
  | t0 | t1 | t2 | t3 | t4 | t5 | t6
  deriving DecidableEq, Repr, Inhabited

def TolClass.all : List TolClass := [.t0, .t1, .t2, .t3, .t4, .t5, .t6]

/-- The `tolerance_class` value of a vector file. -/
def TolClass.tag : TolClass → String
  | .t0 => "T0" | .t1 => "T1" | .t2 => "T2" | .t3 => "T3" | .t4 => "T4" | .t5 => "T5" | .t6 => "T6"

def TolClass.ofTag? (s : String) : Option TolClass := TolClass.all.find? (·.tag == s)

/-- Order-preserving integer of a `w`-bit float pattern: neighbouring floats differ by 1 and both
zeros map to 0. -/
def ordinal (w bits : Nat) : Int :=
  let s := 2 ^ (w - 1)
  if bits ≥ s then -((bits - s : Nat) : Int) else (bits : Int)

/-- Distance in units in the last place between two `w`-bit float patterns (finite, non-NaN). -/
def ulpDist (w a b : Nat) : Nat := (ordinal w a - ordinal w b).natAbs

/-- A comparison rule; numbers are exact rationals. -/
inductive Bound where
  /-- Equal integers, bits, tokens, booleans; float NaN compares by class. -/
  | exact
  /-- `|got - want| ≤ r · |want|`. -/
  | rel (r : Rat)
  /-- `|got - want| ≤ a`. -/
  | abs (a : Rat)
  /-- `ulpDist` at most `f32` (32-bit values) or `f64` (64-bit values). -/
  | ulp (f32 f64 : Nat)
  /-- ExStrata ε_A logit-parity gate (`giant/exstrata_gate.py:55-61`, LX-GATE-44): mean KL (nats)
  ≤ `klMax`, top-1 agreement ≥ `top1Min`, top-1 agreement on positions whose reference max
  probability is ≥ `confThreshold` at least `confTop1Min`, repeated 4-gram fraction ≤
  `maxRepeat4gram`. -/
  | gate (klMax top1Min confTop1Min confThreshold maxRepeat4gram : Rat)
  deriving Repr

structure Tolerance where
  cls : TolClass
  /-- What the class is for. -/
  use : String
  bound : Bound
  /-- Looser bound for composed results (only T2). -/
  composite? : Option Bound := none
  deriving Repr

def tolerance : TolClass → Tolerance
  | .t0 => { cls := .t0, use := "integers, bits, token sequences, booleans", bound := .exact }
  | .t1 => { cls := .t1, use := "numpy fp64 reference", bound := .rel (mkRat 1 (10 ^ 12)) }
  | .t2 => { cls := .t2, use := "fp32 arithmetic (attention, compression)",
             bound := .rel (mkRat 1 (10 ^ 5)), composite? := some (.rel (mkRat 1 (10 ^ 4))) }
  | .t3 => { cls := .t3, use := "bf16 storage", bound := .rel (mkRat 1 (2 ^ 8)) }
  | .t4 => { cls := .t4, use := "RoPE at large positions (around 1M)",
             bound := .abs (mkRat 1 (10 ^ 3)) }
  | .t5 => { cls := .t5, use := "transcendentals (libm differences); measured, see module doc",
             bound := .ulp 4 2 }
  | .t6 => { cls := .t6, use := "logits",
             bound := .gate (mkRat 5 100) (mkRat 90 100) (mkRat 95 100) (mkRat 50 100)
               (mkRat 10 100) }

theorem tolerance_cls (c : TolClass) : (tolerance c).cls = c := by cases c <;> rfl

theorem tag_roundtrip (c : TolClass) : TolClass.ofTag? c.tag = some c := by
  cases c <;> decide

/-- Neighbouring f32 values across zero: the smallest negative subnormal is 1 ulp from +0 and 2 from
the smallest positive subnormal; ±0 are 0 apart. -/
theorem ulp_across_zero : ulpDist 32 0x80000001 0x00000000 = 1 ∧ ulpDist 32 0x80000001 0x00000001 = 2
    ∧ ulpDist 32 0x80000000 0x00000000 = 0 := by decide +kernel

theorem ulp_one_next : ulpDist 32 0x3F800000 0x3F800001 = 1 := by decide +kernel

end Lux.Contract.Tolerance

import Lux.Spec.Basic
import Lux.Exec.Quant

/-!
# Error bounds and size ratios of `k8v4` (`Lux.ExecProofs.Quant`)

The prove rows of `Lux.Exec.Quant` that need ordered-field reasoning. They use Mathlib, so they live
outside `Lux.Exec` (`Lux.Check` (e) keeps Mathlib out of its import closure).

- `clamp_err`: on exact rationals, `clampI qmax (roundTiesEvenInt (x / s))` misses `x` by at most
  `s / 2` once `|x| ≤ qmax · s` (the clamp is then the identity).
- `no_clamp`: if `s` is within relative error `2^-11` of `a / qmax` (a normal binary16 rounding)
  and `qmax ≤ 1023`, then `|x / s| < qmax + 1/2` for every `|x| ≤ a`, so rounding never reaches the
  clamp. The relative error is a hypothesis, not a model of `f32BitsToF16Bits`.
- `bytes_ratio`: bf16 bytes over k8v4 bytes is exactly `4g / (3g/2 + 4)` when `g ∣ D` and `D` is
  even; `ratio_lt`: it stays below `8/3`.
-/

namespace Lux.ExecProofs.Quant

open Lux.Exec.Quant (clampI u4 packI4 unpackI4 effG k8v4Bytes bf16Bytes clampI_range u4_range
  unpackI4_packI4 effG_vectors ratio_lt_8_3)
open Lux.Exec.Float (roundTiesEvenInt)
open Lux.Spec (abs_sub_rne_le roundTiesEvenInt_eq_rne)

/-- The clamp does nothing when `|x| ≤ qmax · s`, and the rounding error is at most `s / 2`. -/
theorem clamp_err (qmax : Nat) (s x : ℚ) (hs : 0 < s) (hx : |x| ≤ qmax * s) :
    |x - (clampI qmax (roundTiesEvenInt (x / s)) : ℚ) * s| ≤ s / 2 := by
  have hr := abs_sub_rne_le (x / s)
  rw [← roundTiesEvenInt_eq_rne] at hr
  set r := roundTiesEvenInt (x / s)
  have hxs : |x / s| ≤ qmax := by rw [abs_div, abs_of_pos hs, div_le_iff₀ hs]; exact hx
  have h1 : (r : ℚ) < ((qmax : ℤ) : ℚ) + 1 := by
    push_cast; linarith [(abs_le.mp hr).1, (abs_le.mp hxs).2]
  have h2 : -((qmax : ℤ) : ℚ) - 1 < r := by
    push_cast; linarith [(abs_le.mp hr).2, (abs_le.mp hxs).1]
  have h1' : r < (qmax : ℤ) + 1 := by exact_mod_cast h1
  have h2' : -(qmax : ℤ) - 1 < r := by exact_mod_cast h2
  have hc : clampI qmax r = r := by unfold clampI; omega
  rw [hc, show x - (r : ℚ) * s = (x / s - r) * s by field_simp, abs_mul, abs_of_pos hs]
  calc |x / s - r| * s ≤ 1 / 2 * s := mul_le_mul_of_nonneg_right hr hs.le
    _ = s / 2 := by ring

/-- A scale within relative error `2^-11` of `a / qmax` keeps every `|x / s|` below `qmax + 1/2`. -/
theorem no_clamp (qmax : Nat) (hq : 0 < qmax) (hq' : qmax ≤ 1023) (a s x : ℚ) (ha : 0 < a)
    (hs : |s - a / qmax| ≤ a / qmax / 2048) (hx : |x| ≤ a) : |x / s| < qmax + 1 / 2 := by
  have hq0 : (0 : ℚ) < qmax := by exact_mod_cast hq
  have hq1 : (qmax : ℚ) ≤ 1023 := by exact_mod_cast hq'
  set m := a / qmax with hm
  have hm0 : 0 < m := div_pos ha hq0
  have ham : a = qmax * m := by rw [hm]; field_simp
  have hsl : m * 2047 / 2048 ≤ s := by linarith [(abs_le.mp hs).1]
  have hs0 : 0 < s := by linarith
  rw [abs_div, abs_of_pos hs0, div_lt_iff₀ hs0]
  calc |x| ≤ a := hx
    _ = qmax * m := ham
    _ < (qmax + 1 / 2) * (m * 2047 / 2048) := by
        nlinarith [mul_pos hm0 (show (0 : ℚ) < 2047 / 2 - qmax by linarith)]
    _ ≤ (qmax + 1 / 2) * s := mul_le_mul_of_nonneg_left hsl (by positivity)

/-- bf16 K+V bytes over k8v4 bytes, for `eff_g = g` dividing an even `D`. -/
theorem bytes_ratio (D g : Nat) (hg : 0 < g) (hgD : g ∣ D) (he : D % 2 = 0) (hD : 0 < D) :
    (bf16Bytes D : ℚ) / k8v4Bytes D g = 4 * g / (3 * g / 2 + 4) := by
  obtain ⟨k, rfl⟩ := hgD
  have hk : 0 < k := Nat.pos_of_mul_pos_left hD
  have h2 : (((g * k) / 2 : ℕ) : ℚ) = (g * k : ℚ) / 2 := by
    rw [Nat.cast_div (Nat.dvd_of_mod_eq_zero he) (by norm_num)]; push_cast; ring
  have hgk : (g * k) / g = k := Nat.mul_div_cancel_left k hg
  have hg0 : (0 : ℚ) < g := by exact_mod_cast hg
  have hk0 : (0 : ℚ) < k := by exact_mod_cast hk
  unfold bf16Bytes k8v4Bytes
  rw [hgk]
  push_cast [h2]
  field_simp
  ring

theorem ratio_lt (g : Nat) (hg : 0 < g) : (4 : ℚ) / (3 / 2 + 4 / g) < 8 / 3 := by
  have : (0 : ℚ) < 4 / g := by positivity
  rw [div_lt_iff₀ (by positivity)]
  linarith

theorem ratio_eq (g : Nat) (hg : 0 < g) : (4 : ℚ) / (3 / 2 + 4 / g) = 4 * g / (3 * g / 2 + 4) := by
  have : (0 : ℚ) < g := by exact_mod_cast hg
  field_simp

/-! ## Registry -/

def LX_KV_Q8_35_stmt : Prop :=
  (∀ s x : ℚ, 0 < s → |x| ≤ 127 * s → |x - (clampI 127 (roundTiesEvenInt (x / s)) : ℚ) * s| ≤ s / 2) ∧
    ∀ a s x : ℚ, 0 < a → |s - a / 127| ≤ a / 127 / 2048 → |x| ≤ a → |x / s| < 127 + 1 / 2

theorem LX_KV_Q8_35 : LX_KV_Q8_35_stmt :=
  ⟨fun s x hs hx => by exact_mod_cast clamp_err 127 s x hs (by exact_mod_cast hx),
    fun a s x ha hs hx => by
      have := no_clamp 127 (by norm_num) (by norm_num) a s x ha (by exact_mod_cast hs) hx
      exact_mod_cast this⟩

def LX_KV_Q4_36_stmt : Prop :=
  (∀ qs : List Int, (∀ q ∈ qs, -8 ≤ q ∧ q ≤ 7) → qs.length % 2 = 0 → unpackI4 (packI4 qs) = qs) ∧
    (∀ r : Int, 1 ≤ u4 (clampI 7 r) ∧ u4 (clampI 7 r) ≤ 15) ∧
    (∀ s x : ℚ, 0 < s → |x| ≤ 7 * s → |x - (clampI 7 (roundTiesEvenInt (x / s)) : ℚ) * s| ≤ s / 2) ∧
    ∀ a s x : ℚ, 0 < a → |s - a / 7| ≤ a / 7 / 2048 → |x| ≤ a → |x / s| < 7 + 1 / 2

theorem LX_KV_Q4_36 : LX_KV_Q4_36_stmt :=
  ⟨unpackI4_packI4, fun r => u4_range _ (clampI_range 7 r),
    fun s x hs hx => by exact_mod_cast clamp_err 7 s x hs (by exact_mod_cast hx),
    fun a s x ha hs hx => by
      have := no_clamp 7 (by norm_num) (by norm_num) a s x ha (by exact_mod_cast hs) hx
      exact_mod_cast this⟩

def LX_KV_FMT_37_stmt : Prop :=
  (effG 32 256 = 32 ∧ effG 32 80 = 16) ∧ (∀ g : Nat, 0 < g → (4 : ℚ) / (3 / 2 + 4 / g) < 8 / 3) ∧
    ∀ D g : Nat, 0 < g → g ∣ D → 0 < D → D % 2 = 0 → 3 * bf16Bytes D < 8 * k8v4Bytes D g

theorem LX_KV_FMT_37 : LX_KV_FMT_37_stmt :=
  ⟨⟨effG_vectors.1, effG_vectors.2.1⟩, ratio_lt, ratio_lt_8_3⟩

def UNT_K8V4_RATIO_stmt : Prop :=
  (∀ g : Nat, 0 < g → (4 : ℚ) / (3 / 2 + 4 / g) = 4 * g / (3 * g / 2 + 4)) ∧
    ∀ D g : Nat, 0 < g → g ∣ D → D % 2 = 0 → 0 < D →
      (bf16Bytes D : ℚ) / k8v4Bytes D g = 4 * g / (3 * g / 2 + 4)

theorem UNT_K8V4_RATIO : UNT_K8V4_RATIO_stmt := ⟨ratio_eq, bytes_ratio⟩

open Lux.Registry in
def registry : List Entry := [
  { id := "LX-KV-Q8-35", decl := ``LX_KV_Q8_35, stmt? := ``LX_KV_Q8_35_stmt, status := .proved,
    source := "giant/kv_quant_stream.py:83-98",
    note := "q8_err on exact rationals with the exec rounding (roundTiesEvenInt, clampI 127); \
      no_clamp takes the binary16 relative error 2^-11 of a normal scale as a hypothesis. The f32 \
      rounding of x / s and subnormal / zero scales are outside this bound (D11)." },
  { id := "LX-KV-Q4-36", decl := ``LX_KV_Q4_36, stmt? := ``LX_KV_Q4_36_stmt, status := .proved,
    source := "giant/kv_quant_stream.py:101-123",
    note := "unpack_pack4 on packI4 / unpackI4, code_range u4 (clampI 7 r) in [1, 15], q4_err and \
      no_clamp as for LX-KV-Q8-35 with qmax 7." },
  { id := "LX-KV-FMT-37", decl := ``LX_KV_FMT_37, stmt? := ``LX_KV_FMT_37_stmt, status := .proved,
    source := "giant/kv_quant_stream.py:22-80, 126-185",
    note := "eff_g vectors (32 at D = 256, 16 at D = 80), 4 / (3/2 + 4/g) < 8/3, and the byte-count \
      form 3 · bf16 < 8 · k8v4 (the docstring's ~2.5-3.0x is unreachable)." },
  { id := "UNT-K8V4-RATIO", decl := ``UNT_K8V4_RATIO, stmt? := ``UNT_K8V4_RATIO_stmt,
    status := .proved, source := "docs/architecture_and_internals.md:57, 62; giant/kv_quant_stream.py:56",
    note := "k8v4_ratio, and bf16Bytes D / k8v4Bytes D g = 4g / (3g/2 + 4) for g ∣ D, D even (only \
      eff_g = g; head_dim not divisible by g changes eff_g)." }
]

end Lux.ExecProofs.Quant

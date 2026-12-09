import Mathlib.NumberTheory.LucasLehmer
import Mathlib.Data.ZMod.Basic
import Mathlib.Data.Nat.Digits.Defs
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Lux.Exec.Engram.Hash

/-!
# Byte-Engram hashing in `ZMod P` (`Lux.ExecProofs.Engram`)

The prove rows of `Lux.Exec.Engram.Hash` that need Mathlib (`Lux.Check` (e) keeps Mathlib out of
`Lux.Exec`):

- `P_prime`: `2^61 - 1` is prime (Lucas–Lehmer, `lucas_lehmer_sufficiency` with `norm_num`).
- `polyHashZ`: `poly_hash_utf8` in `ZMod P`; `polyHashN_eq`: the `Nat` exec hash is its value.
- `hashP` over any commutative semiring, the concatenation law `hashP_append` and the token form
  `paper_eq7_eq4` (arXiv 2607.29065 Eq.4 = Eq.7/8: cached token hashes `C(t)` combined with
  `B(k) = b^k`), hence Eq.2 (`paper_eq2`: two tokenizations of the same bytes hash alike). The code
  uses the exponent `n-1-i` and the shift `s + 1`; the paper's Eq.3 uses `|S| - i`, a factor `b`
  apart (inventory LIT-2607-1). `polyVal_ofDigits` is the closed form via `Nat.ofDigits`.
- `fp40_inj`: `h ↦ (h / 2^40, fp40 h)` is injective (bit `k` of `fp40` is `h_k xor h_{k+21}`), so
  every fibre of `fp40` on `[0, 2^61)` has exactly `2^21` elements (`fp40_fiber`).
-/

namespace Lux.ExecProofs.Engram

open Lux.Exec.Engram.Hash

theorem P_prime : Nat.Prime P :=
  show (mersenne 61).Prime from lucas_lehmer_sufficiency _ (by norm_num) (by norm_num)

instance : Fact (Nat.Prime P) := ⟨P_prime⟩

theorem BASE_props : BASE % 2 = 1 ∧ 256 < BASE ∧ BASE < P - 1 := by decide

/-! ## The hash over a commutative semiring -/

section Semiring

variable {R : Type} [CommSemiring R] (b : R) (h : UInt8 → R)

/-- Horner hash `Σ h(s_i) · b^(n-1-i)` (Eq.4 with the code's exponent). -/
def hashP (s : List UInt8) : R := s.foldl (fun a x => a * b + h x) 0

theorem hashP_foldl (s : List UInt8) (a : R) :
    s.foldl (fun a x => a * b + h x) a = a * b ^ s.length + hashP b h s := by
  induction s generalizing a with
  | nil => simp [hashP]
  | cons x s ih =>
    simp only [List.foldl_cons, List.length_cons, hashP] at *
    rw [ih, ih (0 * b + h x)]
    ring

theorem hashP_append (u v : List UInt8) :
    hashP b h (u ++ v) = hashP b h u * b ^ v.length + hashP b h v := by
  unfold hashP; rw [List.foldl_append]; exact hashP_foldl b h v _

/-- Eq.7/8 = Eq.4: combining cached token hashes `C(t)` with `B(k) = b^k` gives the hash of the
concatenated bytes. -/
theorem paper_eq7_eq4 (ts : List (List UInt8)) :
    hashP b h ts.flatten = ts.foldl (fun a t => a * b ^ t.length + hashP b h t) 0 := by
  suffices ∀ (ts : List (List UInt8)) (u : List UInt8),
      hashP b h (u ++ ts.flatten) = ts.foldl (fun a t => a * b ^ t.length + hashP b h t) (hashP b h u) by
    simpa [hashP] using this ts []
  intro ts
  induction ts with
  | nil => simp
  | cons t ts ih =>
    intro u
    rw [List.flatten_cons, ← List.append_assoc, ih, List.foldl_cons, hashP_append]

/-- Eq.2: byte-equivalent tokenizations have equal (token-form) hashes. -/
theorem paper_eq2 (ts ts' : List (List UInt8)) (heq : ts.flatten = ts'.flatten) :
    ts.foldl (fun a t => a * b ^ t.length + hashP b h t) 0 =
      ts'.foldl (fun a t => a * b ^ t.length + hashP b h t) 0 := by
  rw [← paper_eq7_eq4, ← paper_eq7_eq4, heq]

end Semiring

/-! ## `poly_hash_utf8` in `ZMod P` -/

/-- `poly_hash_utf8` in `ZMod P`: `h(x) = x + 1`, base `BASE`. -/
def polyHashZ (s : List UInt8) : ZMod P := hashP (BASE : ZMod P) (fun x => ((x.toNat + 1 : ℕ) : ZMod P)) s

theorem foldl_step_cast (s : List UInt8) (a : ℕ) :
    ((s.foldl step a : ℕ) : ZMod P) =
      s.foldl (fun acc x => acc * (BASE : ZMod P) + ((x.toNat + 1 : ℕ) : ZMod P)) (a : ZMod P) := by
  induction s generalizing a with
  | nil => rfl
  | cons x s ih =>
    simp only [List.foldl_cons]
    rw [ih]; congr 1
    simp only [step, ZMod.natCast_mod]; push_cast; ring

/-- The `Nat` exec hash is the `ZMod P` hash. -/
theorem polyHashN_eq (s : List UInt8) : (polyHashN s : ZMod P) = polyHashZ s := by
  unfold polyHashN polyHashZ hashP; rw [foldl_step_cast]; simp

theorem polyHashZ_val (s : List UInt8) : (polyHashZ s).val = polyHashN s := by
  rw [← polyHashN_eq, ZMod.val_natCast, Nat.mod_eq_of_lt (polyHashN_lt s)]

theorem polyHashZ_append (u v : List UInt8) :
    polyHashZ (u ++ v) = polyHashZ u * (BASE : ZMod P) ^ v.length + polyHashZ v :=
  hashP_append _ _ u v

theorem hash_tokens (ts : List (List UInt8)) :
    polyHashZ ts.flatten = ts.foldl (fun a t => a * (BASE : ZMod P) ^ t.length + polyHashZ t) 0 :=
  paper_eq7_eq4 _ _ ts

/-- The rolling step (`rolling_hashes_utf8` L103-104) in `ZMod P`. -/
theorem polyHashZ_slide (x y : UInt8) (m : List UInt8) :
    polyHashZ (m ++ [y]) =
      (polyHashZ (x :: m) - ((x.toNat + 1 : ℕ) : ZMod P) * (BASE : ZMod P) ^ m.length) * BASE +
        ((y.toNat + 1 : ℕ) : ZMod P) := by
  have h1 := polyHashZ_append [x] m
  have h2 := polyHashZ_append m [y]
  simp only [List.singleton_append] at h1
  rw [h1, h2]
  simp [polyHashZ, hashP]

/-- Closed form: `polyVal s = Nat.ofDigits BASE (reverse (s + 1))`. -/
theorem polyVal_ofDigits (s : List UInt8) :
    polyVal s = Nat.ofDigits BASE (s.reverse.map fun x => x.toNat + 1) := by
  induction s using List.reverseRecOn with
  | nil => rfl
  | append_singleton s x ih =>
    rw [polyVal_append, List.reverse_append, List.reverse_singleton, List.singleton_append,
      List.map_cons, Nat.ofDigits_cons, ← ih]
    simp [polyVal, raw]; ring

/-! ## The fp40 fold -/

theorem testBit_fp40 (h j : ℕ) :
    (fp40 h).testBit j = ((h.testBit j ^^ h.testBit (21 + j)) && decide (j < 40)) := by
  unfold fp40
  rw [Nat.testBit_and, Nat.testBit_xor, Nat.testBit_shiftRight, Nat.testBit_two_pow_sub_one]

/-- `fp40` and the top `21` bits (of a 61-bit hash, all bits from 40 on) determine the hash. -/
theorem fp40_inj {h h' : ℕ} (hf : fp40 h = fp40 h') (hi : h / 2 ^ 40 = h' / 2 ^ 40) : h = h' := by
  have hi' : ∀ k, h.testBit (k + 40) = h'.testBit (k + 40) := fun k => by
    rw [← Nat.testBit_div_two_pow, ← Nat.testBit_div_two_pow, hi]
  have hf' : ∀ j, j < 40 → (h.testBit j ^^ h.testBit (21 + j)) = (h'.testBit j ^^ h'.testBit (21 + j)) :=
    fun j hj => by
      have := congrArg (fun x => x.testBit j) hf
      simpa [testBit_fp40, hj] using this
  have high : ∀ j, 19 ≤ j → h.testBit j = h'.testBit j := by
    intro j hj
    by_cases h40 : 40 ≤ j
    · have := hi' (j - 40); rwa [Nat.sub_add_cancel h40] at this
    · have e := hf' j (by omega)
      have e2 := hi' (j - 19)
      rw [show j - 19 + 40 = 21 + j by omega] at e2
      rw [e2] at e
      revert e; cases h.testBit j <;> cases h'.testBit j <;> simp
  apply Nat.eq_of_testBit_eq
  intro j
  by_cases hj : 19 ≤ j
  · exact high j hj
  · have e := hf' j (by omega)
    rw [high (21 + j) (by omega)] at e
    revert e; cases h.testBit j <;> cases h'.testBit j <;> simp

/-- Each fibre of `fp40` on `[0, 2^61)` has at most `2^21` elements. -/
theorem fp40_fiber_le (f : ℕ) : ((Finset.range (2 ^ 61)).filter fun h => fp40 h = f).card ≤ 2 ^ 21 := by
  calc ((Finset.range (2 ^ 61)).filter fun h => fp40 h = f).card ≤ (Finset.range (2 ^ 21)).card := by
        apply Finset.card_le_card_of_injOn (fun h => h / 2 ^ 40)
        · intro h hh
          simp only [Finset.coe_filter, Finset.mem_range, Set.mem_ofPred_eq] at hh
          simp only [Finset.coe_range, Set.mem_Iio]
          exact Nat.div_lt_of_lt_mul (by rw [← Nat.pow_add]; exact hh.1)
        · intro x hx y hy hxy
          simp only [Finset.coe_filter, Finset.mem_range, Set.mem_ofPred_eq] at hx hy
          exact fp40_inj (hx.2.trans hy.2.symm) hxy
    _ = 2 ^ 21 := Finset.card_range _

/-- Each fibre of `fp40` on `[0, 2^61)` has exactly `2^21` elements. -/
theorem fp40_fiber (f : ℕ) (hf : f < 2 ^ 40) :
    ((Finset.range (2 ^ 61)).filter fun h => fp40 h = f).card = 2 ^ 21 := by
  have hsum : ∑ g ∈ Finset.range (2 ^ 40), ((Finset.range (2 ^ 61)).filter fun h => fp40 h = g).card =
      ∑ _g ∈ Finset.range (2 ^ 40), 2 ^ 21 := by
    rw [← Finset.card_eq_sum_card_fiberwise (fun h _ => Finset.mem_range.mpr (fp40_lt h))]
    simp only [Finset.card_range, Finset.sum_const, smul_eq_mul]
    norm_num
  exact (Finset.sum_eq_sum_iff_of_le (fun g _ => fp40_fiber_le g)).mp hsum f (Finset.mem_range.mpr hf)

/-! ## Registry -/

def BE_CONST_1_stmt : Prop :=
  Nat.Prime P ∧ P = 2 ^ 61 - 1 ∧ BASE = 1315423911 ∧ BASE % 2 = 1 ∧ 256 < BASE ∧ BASE < P - 1

theorem BE_CONST_1 : BE_CONST_1_stmt := ⟨P_prime, rfl, rfl, BASE_props⟩

def BE_HASH_1_stmt : Prop :=
  ∀ s : List UInt8, (polyHashN s : ZMod P) = polyHashZ s ∧ polyHashN s < P ∧ (polyHashZ s).val = polyHashN s

theorem BE_HASH_1 : BE_HASH_1_stmt := fun s => ⟨polyHashN_eq s, polyHashN_lt s, polyHashZ_val s⟩

def BE_HASH_3_stmt : Prop :=
  (∀ u v : List UInt8, polyHashZ (u ++ v) = polyHashZ u * (BASE : ZMod P) ^ v.length + polyHashZ v) ∧
    (∀ ts : List (List UInt8),
      polyHashZ ts.flatten = ts.foldl (fun a t => a * (BASE : ZMod P) ^ t.length + polyHashZ t) 0) ∧
    ∀ (x y : UInt8) (m : List UInt8), polyHashZ (m ++ [y]) =
      (polyHashZ (x :: m) - ((x.toNat + 1 : ℕ) : ZMod P) * (BASE : ZMod P) ^ m.length) * BASE +
        ((y.toNat + 1 : ℕ) : ZMod P)

theorem BE_HASH_3 : BE_HASH_3_stmt := ⟨polyHashZ_append, hash_tokens, polyHashZ_slide⟩

def LIT_2607_1_stmt : Prop :=
  (∀ (R : Type) [CommSemiring R] (b : R) (h : UInt8 → R) (ts : List (List UInt8)),
    hashP b h ts.flatten = ts.foldl (fun a t => a * b ^ t.length + hashP b h t) 0) ∧
  (∀ (R : Type) [CommSemiring R] (b : R) (h : UInt8 → R) (ts ts' : List (List UInt8)),
    ts.flatten = ts'.flatten →
      ts.foldl (fun a t => a * b ^ t.length + hashP b h t) 0 =
        ts'.foldl (fun a t => a * b ^ t.length + hashP b h t) 0) ∧
  ∀ s : List UInt8, polyHashN s = Nat.ofDigits BASE (s.reverse.map fun x => x.toNat + 1) % P

theorem LIT_2607_1 : LIT_2607_1_stmt :=
  ⟨fun _ _ b h ts => paper_eq7_eq4 b h ts, fun _ _ b h ts ts' heq => paper_eq2 b h ts ts' heq,
    fun s => by rw [polyHashN_eq_polyVal, polyVal_ofDigits]⟩

def BE_FP_1_stmt : Prop :=
  (∀ h : ℕ, fp40 h < 2 ^ 40) ∧
    (∀ h h' : ℕ, fp40 h = fp40 h' → h / 2 ^ 40 = h' / 2 ^ 40 → h = h') ∧
    ∀ f : ℕ, f < 2 ^ 40 → ((Finset.range (2 ^ 61)).filter fun h => fp40 h = f).card = 2 ^ 21

theorem BE_FP_1 : BE_FP_1_stmt := ⟨fp40_lt, fun _ _ => fp40_inj, fp40_fiber⟩

open Lux.Registry in
def registry : List Entry := [
  { id := "BE-CONST-1", decl := ``BE_CONST_1, stmt? := ``BE_CONST_1_stmt, status := .proved,
    source := "core/byte_engram.py:72-75",
    note := "P_prime by lucas_lehmer_sufficiency 61 and norm_num (kernel-reduced sModNatTR, no \
      native_decide); BASE odd with 256 < BASE < P - 1." },
  { id := "BE-HASH-1", role := "prove", decl := ``BE_HASH_1, stmt? := ``BE_HASH_1_stmt,
    status := .proved, source := "core/byte_engram.py:78-83",
    note := "polyHashN (Exec, foldl of % P) equals polyHashZ in ZMod P and is its value (< P)." },
  { id := "BE-HASH-3", decl := ``BE_HASH_3, stmt? := ``BE_HASH_3_stmt, status := .proved,
    source := "core/byte_engram.py:78-106",
    note := "polyHashZ_append (concatenation law), hash_tokens (token form), polyHashZ_slide (the \
      rolling update in ZMod P)." },
  { id := "LIT-2607-1", decl := ``LIT_2607_1, stmt? := ``LIT_2607_1_stmt, status := .proved,
    source := "arXiv 2607.29065 Eq.2-9 (inventory LIT-2607-1); core/byte_engram.py:3, 78-106",
    note := "Over any commutative semiring: Eq.7/8 (cached token hashes C(t), B(k) = b^k) equals Eq.4 \
      on the concatenated bytes, so byte-equivalent tokenizations hash alike (Eq.2). The code's \
      exponent n-1-i is the paper's |S|-i divided by b; polyHashN is Nat.ofDigits BASE of the \
      reversed shifted bytes mod P. Collision claims are BE-HASH-4 / BE-FPR-1." },
  { id := "BE-FP-1", decl := ``BE_FP_1, stmt? := ``BE_FP_1_stmt, status := .proved,
    source := "core/byte_engram.py:135, 188, 202, 209, 263, 269, 342, 475, 599, 709",
    note := "fp40_lt; fp40_inj (bit k of fp40 is h_k xor h_(k+21); proved with Nat.testBit, no \
      bv_decide); fp40_fiber: every fibre on [0, 2^61) has exactly 2^21 elements (counting)." }
]

end Lux.ExecProofs.Engram

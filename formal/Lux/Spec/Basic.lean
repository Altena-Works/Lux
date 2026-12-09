import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Rat.Floor
import Lux.Exec.Float

/-!
# Common real-valued foundations (`Lux.Spec.Basic`)

Parent spec 2026-12-08-lean-formalization §5 M0, map §1.3 (`ML-GAP-LSE`, `ML-GAP-RNE`, `ML-ARGMAX`,
`ML-SIMPLEX`). Mathlib has no log-sum-exp, softmax, round-half-to-even or index argmax, and its
`stdSimplex` is deprecated, so they are defined here.

- `IsProb`: nonnegative entries summing to 1.
- `lse`, `softmax`: shift invariance, `softmax` is a probability vector, monotonicity, the bounds
  `x i ≤ lse x ≤ max x + log n`, and convexity of `lse`.
- `rne`: round half to even on any floor field. Error at most 1/2, ties go to the even neighbour,
  agreement with `ℚ` under the cast, and with `Lux.Exec.Float.roundTiesEvenInt` (its ℚ twin).
- `argmaxFin`: first maximal index on `Fin (n + 1)` (torch / numpy `argmax` without NaN, map D12).
-/

namespace Lux.Spec

open Finset

/-! ## Probability vectors, log-sum-exp and softmax -/

section Softmax

variable {ι : Type*} [Fintype ι]

/-- Probability vector: nonnegative entries summing to 1 (replaces the deprecated `stdSimplex`). -/
def IsProb (p : ι → ℝ) : Prop := (∀ i, 0 ≤ p i) ∧ ∑ i, p i = 1

/-- log-sum-exp. -/
noncomputable def lse (x : ι → ℝ) : ℝ := Real.log (∑ i, Real.exp (x i))

/-- softmax. -/
noncomputable def softmax (x : ι → ℝ) (i : ι) : ℝ := Real.exp (x i) / ∑ j, Real.exp (x j)

variable [Nonempty ι] (x : ι → ℝ)

theorem sum_exp_pos : 0 < ∑ i, Real.exp (x i) :=
  Finset.sum_pos (fun i _ => Real.exp_pos (x i)) Finset.univ_nonempty

theorem exp_lse : Real.exp (lse x) = ∑ i, Real.exp (x i) := Real.exp_log (sum_exp_pos x)

theorem softmax_eq_exp_sub_lse (i : ι) : softmax x i = Real.exp (x i - lse x) := by
  rw [Real.exp_sub, exp_lse, softmax]

theorem softmax_pos (i : ι) : 0 < softmax x i := div_pos (Real.exp_pos _) (sum_exp_pos x)

theorem sum_softmax : ∑ i, softmax x i = 1 := by
  simp only [softmax, ← Finset.sum_div]
  exact div_self (sum_exp_pos x).ne'

theorem softmax_isProb : IsProb (softmax x) := ⟨fun i => (softmax_pos x i).le, sum_softmax x⟩

/-- Adding a constant shifts `lse` by it. -/
theorem lse_add_const (c : ℝ) : lse (fun i => x i + c) = lse x + c := by
  have h : ∑ i, Real.exp (x i + c) = (∑ i, Real.exp (x i)) * Real.exp c := by
    simp only [Real.exp_add, Finset.sum_mul]
  rw [lse, h, Real.log_mul (sum_exp_pos x).ne' (Real.exp_pos c).ne', Real.log_exp, lse]

/-- softmax is invariant under adding a constant (the max-subtraction of every implementation). -/
theorem softmax_add_const (c : ℝ) : softmax (fun i => x i + c) = softmax x := by
  funext i
  rw [softmax_eq_exp_sub_lse, softmax_eq_exp_sub_lse, lse_add_const]
  ring_nf

/-- softmax preserves the order of the logits. -/
theorem softmax_le_softmax_iff (i j : ι) : softmax x i ≤ softmax x j ↔ x i ≤ x j := by
  rw [softmax, softmax, div_le_div_iff_of_pos_right (sum_exp_pos x), Real.exp_le_exp]

theorem le_lse (i : ι) : x i ≤ lse x := by
  rw [lse, Real.le_log_iff_exp_le (sum_exp_pos x)]
  exact Finset.single_le_sum (fun j _ => (Real.exp_pos (x j)).le) (Finset.mem_univ i)

theorem lse_le_sup_add_log_card :
    lse x ≤ Finset.univ.sup' Finset.univ_nonempty x + Real.log (Fintype.card ι) := by
  set M := Finset.univ.sup' Finset.univ_nonempty x
  have hcard : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hsum : ∑ i, Real.exp (x i) ≤ Fintype.card ι * Real.exp M := by
    have := Finset.sum_le_card_nsmul Finset.univ (fun i => Real.exp (x i)) (Real.exp M)
      fun i _ => Real.exp_le_exp.2 (Finset.le_sup' x (Finset.mem_univ i))
    simpa [nsmul_eq_mul] using this
  rw [lse, add_comm]
  calc Real.log (∑ i, Real.exp (x i)) ≤ Real.log (Fintype.card ι * Real.exp M) :=
        Real.log_le_log (sum_exp_pos x) hsum
    _ = Real.log (Fintype.card ι) + M := by
        rw [Real.log_mul hcard.ne' (Real.exp_pos M).ne', Real.log_exp]

theorem lse_mono {x y : ι → ℝ} (h : ∀ i, x i ≤ y i) : lse x ≤ lse y :=
  Real.log_le_log (sum_exp_pos x)
    (Finset.sum_le_sum fun i _ => Real.exp_le_exp.2 (h i))

omit [Nonempty ι] in
/-- `lse` is convex (weighted AM-GM on the two softmax vectors). -/
theorem lse_convexOn [Nonempty ι] : ConvexOn ℝ Set.univ (lse : (ι → ℝ) → ℝ) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  set c := a * lse x + b * lse y
  have key : ∀ i, Real.exp ((a • x + b • y) i - c) ≤ a * softmax x i + b * softmax y i := by
    intro i
    have h1 : (a • x + b • y) i - c = (x i - lse x) * a + (y i - lse y) * b := by
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, c]; ring
    rw [h1, Real.exp_add, Real.exp_mul, Real.exp_mul, softmax_eq_exp_sub_lse,
      softmax_eq_exp_sub_lse]
    exact Real.geom_mean_le_arith_mean2_weighted ha hb (Real.exp_pos _).le (Real.exp_pos _).le hab
  have hsum : ∑ i, Real.exp ((a • x + b • y) i - c) ≤ 1 := by
    calc ∑ i, Real.exp ((a • x + b • y) i - c)
        ≤ ∑ i, (a * softmax x i + b * softmax y i) := Finset.sum_le_sum fun i _ => key i
      _ = a * ∑ i, softmax x i + b * ∑ i, softmax y i := by
        rw [Finset.sum_add_distrib, Finset.mul_sum, Finset.mul_sum]
      _ = 1 := by rw [sum_softmax, sum_softmax, mul_one, mul_one, hab]
  have hexp : Real.exp (lse (a • x + b • y) - c) ≤ 1 := by
    rw [Real.exp_sub, exp_lse, Finset.sum_div]
    simpa only [Real.exp_sub] using hsum
  have := Real.exp_le_one_iff.1 hexp
  simp only [smul_eq_mul]
  linarith

end Softmax

/-! ## Round half to even -/

section Rne

variable {α : Type*} [Field α] [LinearOrder α] [IsStrictOrderedRing α] [FloorRing α]

/-- Round to the nearest integer, ties to the even one (map D12; torch.round, Rust
`round_ties_even`). -/
def rne (x : α) : ℤ :=
  if Int.fract x < 1 / 2 then ⌊x⌋
  else if 1 / 2 < Int.fract x then ⌊x⌋ + 1
  else if Even ⌊x⌋ then ⌊x⌋ else ⌊x⌋ + 1

theorem abs_sub_rne_le (x : α) : |x - rne x| ≤ 1 / 2 := by
  have hx : x = ⌊x⌋ + Int.fract x := (Int.floor_add_fract x).symm
  have h0 := Int.fract_nonneg x
  have h1 := Int.fract_lt_one x
  unfold rne
  split_ifs with ha hb hc <;> push_cast <;> rw [abs_le] <;> constructor <;> linarith

omit [IsStrictOrderedRing α] in
/-- On a tie, `rne` picks the even neighbour. -/
theorem even_rne_of_tie {x : α} (h : Int.fract x = 1 / 2) : Even (rne x) := by
  unfold rne
  rw [ite_eq_right (by rw [h]; exact lt_irrefl _), ite_eq_right (by rw [h]; exact lt_irrefl _)]
  split_ifs with he
  · exact he
  · exact Int.even_add_one.2 he

/-- `rne` returns the unique integer within less than 1/2. -/
theorem rne_eq_of_abs_sub_lt {x : α} {n : ℤ} (h : |x - n| < 1 / 2) : rne x = n := by
  have h1 := abs_sub_rne_le x
  have h2 : |((rne x - n : ℤ) : α)| < 1 := by
    push_cast
    calc |(rne x : α) - n| = |(x - n) - (x - rne x)| := by ring_nf
      _ ≤ |x - n| + |x - rne x| := abs_sub _ _
      _ < 1 := by linarith
  have : rne x - n = 0 := by
    rw [← Int.cast_abs, ← Int.cast_one, Int.cast_lt] at h2
    exact Int.abs_lt_one_iff.1 h2
  omega

@[simp] theorem rne_intCast (n : ℤ) : rne (n : α) = n :=
  rne_eq_of_abs_sub_lt (by simp)

/-- The value of `rne` does not depend on the field: casting a rational to `α` keeps it. -/
theorem rne_ratCast (q : ℚ) : rne (q : α) = rne q := by
  have hf : Int.fract (q : α) = ((Int.fract q : ℚ) : α) := by
    simp only [Int.fract, Rat.floor_cast]; push_cast; rfl
  have hh : (1 / 2 : α) = ((1 / 2 : ℚ) : α) := by push_cast; ring
  have h1 : Int.fract (q : α) < 1 / 2 ↔ Int.fract q < 1 / 2 := by rw [hf, hh, Rat.cast_lt]
  have h2 : 1 / 2 < Int.fract (q : α) ↔ 1 / 2 < Int.fract q := by rw [hf, hh, Rat.cast_lt]
  unfold rne
  simp only [Rat.floor_cast, h1, h2]

end Rne

/-- `Lux.Exec.Float.roundTiesEvenInt` computes `rne` on `ℚ` (its ℚ twin). -/
theorem roundTiesEvenInt_eq_rne (q : ℚ) : Lux.Exec.Float.roundTiesEvenInt q = rne q := by
  have hd : (0 : ℤ) < q.den := by exact_mod_cast q.den_pos
  have hfl : ⌊q⌋ = q.num / q.den := Rat.floor_def' (q := q)
  -- fract q = (num % den) / den
  have hfr : Int.fract q = ((q.num % q.den : ℤ) : ℚ) / q.den := by
    have hd' : (q.den : ℚ) ≠ 0 := by exact_mod_cast q.den_pos.ne'
    rw [Int.fract, hfl, eq_div_iff hd', sub_mul, Rat.mul_den_eq_num]
    have h2 : ((q.num % q.den : ℤ) : ℚ) + (q.den : ℚ) * ((q.num / q.den : ℤ) : ℚ) = q.num := by
      exact_mod_cast Int.emod_add_mul_ediv q.num q.den
    linarith
  have hdq : (0 : ℚ) < q.den := by exact_mod_cast q.den_pos
  have lt_iff : Int.fract q < 1 / 2 ↔ 2 * (q.num % q.den) < q.den := by
    rw [hfr, div_lt_iff₀ hdq]
    constructor <;> intro h
    · have : ((2 * (q.num % q.den) : ℤ) : ℚ) < ((q.den : ℤ) : ℚ) := by push_cast; linarith
      exact_mod_cast this
    · have : ((2 * (q.num % q.den) : ℤ) : ℚ) < ((q.den : ℤ) : ℚ) := by exact_mod_cast h
      push_cast at this; linarith
  have gt_iff : 1 / 2 < Int.fract q ↔ (q.den : ℤ) < 2 * (q.num % q.den) := by
    rw [hfr, lt_div_iff₀ hdq]
    constructor <;> intro h
    · have : ((q.den : ℤ) : ℚ) < ((2 * (q.num % q.den) : ℤ) : ℚ) := by push_cast; linarith
      exact_mod_cast this
    · have : ((q.den : ℤ) : ℚ) < ((2 * (q.num % q.den) : ℤ) : ℚ) := by exact_mod_cast h
      push_cast at this; linarith
  unfold Lux.Exec.Float.roundTiesEvenInt rne
  simp only [hfl]
  by_cases h1 : 2 * (q.num % q.den) < q.den
  · simp only [h1, lt_iff.2 h1, ite_true]
  · simp only [h1, mt lt_iff.1 h1, ite_false]
    by_cases h2 : (q.den : ℤ) < 2 * (q.num % q.den)
    · simp only [gt_iff_lt, h2, gt_iff.2 h2, ite_true]
    · simp only [gt_iff_lt, h2, mt gt_iff.1 h2, ite_false, beq_iff_eq, Int.even_iff]

/-! ## First argmax on `Fin (n + 1)` -/

section Argmax

variable {β : Type*} [LinearOrder β]

/-- The first index of a maximal value: the best of the first `n + 1` entries, replaced by the
last entry only when that is strictly larger. `noncomputable` so that no compiled `_unsafe_rec`
(partial, rejected by `Lux.Check` (e)) is generated; the kernel still evaluates it (`decide`). -/
noncomputable def argmaxFin : {n : ℕ} → (Fin (n + 1) → β) → Fin (n + 1)
  | 0, _ => 0
  | n + 1, f =>
    let j := argmaxFin fun i : Fin (n + 1) => f i.castSucc
    if f j.castSucc < f (Fin.last (n + 1)) then Fin.last (n + 1) else j.castSucc

theorem le_argmaxFin : ∀ {n : ℕ} (f : Fin (n + 1) → β) (i : Fin (n + 1)), f i ≤ f (argmaxFin f)
  | 0, f, i => by rw [Fin.fin_one_eq_zero i]; rfl
  | n + 1, f, i => by
    have ih := le_argmaxFin (fun i : Fin (n + 1) => f i.castSucc)
    simp only [argmaxFin]
    split_ifs with h
    · induction i using Fin.lastCases with
      | last => exact le_rfl
      | cast i => exact (ih i).trans h.le
    · induction i using Fin.lastCases with
      | last => exact not_lt.1 h
      | cast i => exact ih i

/-- Ties go to the first maximal index: every index holding the maximum is at or after it. -/
theorem argmaxFin_le_of_eq : ∀ {n : ℕ} (f : Fin (n + 1) → β) (i : Fin (n + 1)),
    f i = f (argmaxFin f) → argmaxFin f ≤ i
  | 0, f, i, _ => by rw [Fin.fin_one_eq_zero i]; rfl
  | n + 1, f, i, hi => by
    have ih := argmaxFin_le_of_eq (fun i : Fin (n + 1) => f i.castSucc)
    have hle := le_argmaxFin (fun i : Fin (n + 1) => f i.castSucc)
    simp only [argmaxFin] at hi ⊢
    split_ifs at hi ⊢ with h
    · induction i using Fin.lastCases with
      | last => exact le_rfl
      | cast i => exact absurd hi ((hle i).trans_lt h).ne
    · induction i using Fin.lastCases with
      | last => exact (Fin.castSucc_lt_last _).le
      | cast i => exact Fin.castSucc_le_castSucc_iff.2 (ih i hi)

/-- Equivalently, every index before `argmaxFin f` holds a strictly smaller value. -/
theorem lt_argmaxFin_of_lt {n : ℕ} (f : Fin (n + 1) → β) {i : Fin (n + 1)}
    (hi : i < argmaxFin f) : f i < f (argmaxFin f) :=
  lt_of_le_of_ne (le_argmaxFin f i) fun h => absurd (argmaxFin_le_of_eq f i h) (not_le.2 hi)

example : argmaxFin (![1, 3, 3, 2] : Fin 4 → ℚ) = 1 := by decide

end Argmax

end Lux.Spec

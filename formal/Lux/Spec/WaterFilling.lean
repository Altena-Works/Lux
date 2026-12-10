import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Lux.Spec.Basic
import Lux.Exec.Select
import Lux.Registry.Types

/-!
# Water-Filling Tier Allocation (`Lux.Spec.WaterFilling`)

Formalizes `src/photon_r/core/water_filling.py`:
- `WF-DEF-1`: `ValidTierTable` predicate and validation of the default costs/utilities.
- `WF-SOFT-1`: Gibbs variational principle (`softmax(a / ε)` uniquely minimizes `-⟨p, a⟩ + ε KL(p‖u)`)
  and antitonicity of soft cost `C(λ)` in `λ`.
- `WF-SOFT-2`: refutation of `total_cost ≤ B` for `ε > 0` at `λ_max` (softmax never becomes one-hot).
- `WF-GREEDY-2`: refutation of discrete KKT optimality of `greedy` (`scores=[1, 0.5], B=17/64`).
- `UNT-WF-KKT`: refutation of default-table optimality of `greedy`.
- `WF-GREEDY-3` (`main` + `refute`): feasibility of `greedy` under monotone `Δc` (`Δc32 ≤ Δc21 ≤ Δc10`),
  and counterexample when `Δc` is not monotone (`costs=(1, 0.5, 0.45, 0.1), B=0.2`).

Note: `WF-GREEDY-1`, `WF-DQ-1`, `WF-DQ-2` are already registered in `Lux.Exec.Select` and are NOT
re-registered here.
-/

namespace Lux.Spec.WaterFilling

open Finset Lux.Spec

/-! ## Tier table definition (`WF-DEF-1`) -/

/-- Marginal utility-to-cost ratios `(r32, r21, r10)` for a 4-tier table. -/
noncomputable def r32 (c g : Fin 4 → ℝ) : ℝ := (g 2 - g 3) / (c 2 - c 3)
noncomputable def r21 (c g : Fin 4 → ℝ) : ℝ := (g 1 - g 2) / (c 1 - c 2)
noncomputable def r10 (c g : Fin 4 → ℝ) : ℝ := (g 0 - g 1) / (c 0 - c 1)

/-- Preconditions checked by `_tier_marginal_ratios` (`core/water_filling.py:18-48`). -/
def ValidTierTable (c g : Fin 4 → ℝ) : Prop :=
  c 1 < c 0 ∧ c 2 < c 1 ∧ c 3 < c 2 ∧ 0 < c 3 ∧
    g 1 < g 0 ∧ g 2 < g 1 ∧ g 3 < g 2 ∧ 0 ≤ g 3 ∧
    r21 c g < r32 c g ∧ r10 c g < r21 c g ∧ 0 < r10 c g

/-- Default costs `(1, 1/4, 1/16, 1/64)` and utilities `(1, 0.85, 0.5, 0.2)`. -/
noncomputable def defaultC : Fin 4 → ℝ := ![1, 1 / 4, 1 / 16, 1 / 64]
noncomputable def defaultG : Fin 4 → ℝ := ![1, 17 / 20, 1 / 2, 1 / 5]

/-- WF-DEF-1: The default tier table satisfies all preconditions of `ValidTierTable`,
with monotone marginal costs `Δc32 ≤ Δc21 ≤ Δc10` and exact ratios `(32/5, 28/15, 1/5)`. -/
def WF_DEF_1_stmt : Prop :=
  ValidTierTable defaultC defaultG ∧
    defaultC 2 - defaultC 3 ≤ defaultC 1 - defaultC 2 ∧
    defaultC 1 - defaultC 2 ≤ defaultC 0 - defaultC 1 ∧
    r32 defaultC defaultG = 32 / 5 ∧
    r21 defaultC defaultG = 28 / 15 ∧
    r10 defaultC defaultG = 1 / 5

theorem WF_DEF_1 : WF_DEF_1_stmt := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold ValidTierTable r32 r21 r10 defaultC defaultG
    norm_num
  · unfold defaultC; norm_num
  · unfold defaultC; norm_num
  · unfold r32 defaultC defaultG; norm_num
  · unfold r21 defaultC defaultG; norm_num
  · unfold r10 defaultC defaultG; norm_num

/-! ## Entropic water-filling (`WF-SOFT-1`, `WF-SOFT-2`) -/

/-- KL divergence `∑ p_i log(p_i / q_i)` on `Fin 4` (with `0 * log 0 = 0`). -/
noncomputable def klDiv (p q : Fin 4 → ℝ) : ℝ :=
  ∑ i : Fin 4, p i * Real.log (p i / q i)

/-- Uniform distribution on `Fin 4`. -/
noncomputable def unif4 : Fin 4 → ℝ := fun _ => (1 : ℝ) / 4

/-- Gibbs free-energy objective `-⟨p, a⟩ + ε KL(p ‖ u)`. -/
noncomputable def gibbsObj (a : Fin 4 → ℝ) (ε : ℝ) (p : Fin 4 → ℝ) : ℝ :=
  -(∑ i : Fin 4, p i * a i) + ε * klDiv p unif4

/-- Expected cost `C(λ) = ∑_e ⟨softmax((S_e g - λ c + ψ) / ε), c⟩`. -/
noncomputable def softCost {n : ℕ} (S : Fin n → ℝ) (c g ψ : Fin 4 → ℝ) (ε lam : ℝ) : ℝ :=
  ∑ e : Fin n, ∑ r : Fin 4, softmax (fun j => (S e * g j - lam * c j + ψ j) / ε) r * c r

private theorem kl_nonneg (p q : Fin 4 → ℝ) (hp : IsProb p) (hq : IsProb q)
    (hqpos : ∀ i, 0 < q i) : 0 ≤ klDiv p q := by
  have hterm : ∀ i : Fin 4, p i - q i ≤ p i * Real.log (p i / q i) := by
    intro i
    rcases eq_or_lt_of_le (hp.1 i) with h0 | hpos
    · rw [← h0, zero_mul, zero_sub]
      linarith [hqpos i]
    · have hdiv : 0 < q i / p i := div_pos (hqpos i) hpos
      have hlog := Real.log_le_sub_one_of_pos hdiv
      have hmul : p i * Real.log (q i / p i) ≤ p i * (q i / p i - 1) :=
        mul_le_mul_of_nonneg_left hlog hpos.le
      have hsimp : p i * (q i / p i - 1) = q i - p i := by
        rw [mul_sub, mul_div_cancel₀ _ hpos.ne', mul_one]
      have hinv : Real.log (q i / p i) = -Real.log (p i / q i) := by
        rw [Real.log_div (hqpos i).ne' hpos.ne', Real.log_div hpos.ne' (hqpos i).ne']
        ring
      rw [hinv, mul_neg, hsimp] at hmul
      linarith
  have hsum : ∑ i : Fin 4, (p i - q i) ≤ ∑ i : Fin 4, p i * Real.log (p i / q i) :=
    Finset.sum_le_sum fun i _ => hterm i
  rw [Finset.sum_sub_distrib, hp.2, hq.2, sub_self] at hsum
  exact hsum

private theorem gibbsObj_eq_kl (a : Fin 4 → ℝ) (ε : ℝ) (hε : 0 < ε) (p : Fin 4 → ℝ)
    (hp : IsProb p) :
    let q := softmax (fun i => a i / ε)
    gibbsObj a ε p = ε * klDiv p q - ε * lse (fun i => a i / ε) - ε * Real.log (1 / 4) := by
  intro q
  unfold gibbsObj klDiv unif4
  have hterm : ∀ i : Fin 4,
      p i * Real.log (p i / (1 / 4)) =
        p i * Real.log (p i / q i) + p i * (a i / ε) -
          p i * lse (fun j => a j / ε) - p i * Real.log (1 / 4) := by
    intro i
    rcases eq_or_lt_of_le (hp.1 i) with h0 | hpos
    · rw [← h0]; ring
    · have hqpos : 0 < q i := softmax_pos (fun j => a j / ε) i
      have hlogq : Real.log (q i) = a i / ε - lse (fun j => a j / ε) := by
        change Real.log (softmax (fun j => a j / ε) i) = _
        rw [softmax_eq_exp_sub_lse, Real.log_exp]
      rw [Real.log_div hpos.ne' (by norm_num : (1 / 4 : ℝ) ≠ 0),
        Real.log_div hpos.ne' hqpos.ne', hlogq]
      ring
  have hsum :
      ∑ i : Fin 4, p i * Real.log (p i / (1 / 4)) =
        (∑ i : Fin 4, p i * Real.log (p i / q i)) +
          (∑ i : Fin 4, p i * (a i / ε)) -
          (∑ i : Fin 4, p i * lse (fun j => a j / ε)) -
          ∑ i : Fin 4, p i * Real.log (1 / 4) := by
    simp_rw [hterm]
    simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib]
  rw [hsum]
  have h1 : ∑ i : Fin 4, p i * lse (fun j => a j / ε) = lse (fun j => a j / ε) := by
    rw [← Finset.sum_mul, hp.2, one_mul]
  have h2 : ∑ i : Fin 4, p i * Real.log (1 / 4) = Real.log (1 / 4) := by
    rw [← Finset.sum_mul, hp.2, one_mul]
  have h3 : ε * ∑ i : Fin 4, p i * (a i / ε) = ∑ i : Fin 4, p i * a i := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    field_simp [hε.ne']
  rw [h1, h2]
  linarith

theorem gibbs_min (a : Fin 4 → ℝ) (ε : ℝ) (hε : 0 < ε) (p : Fin 4 → ℝ) (hp : IsProb p) :
    gibbsObj a ε (softmax (fun i => a i / ε)) ≤ gibbsObj a ε p := by
  set q := softmax (fun i => a i / ε)
  have hq : IsProb q := softmax_isProb _
  rw [gibbsObj_eq_kl a ε hε q hq, gibbsObj_eq_kl a ε hε p hp]
  have hkl0 : klDiv q q = 0 := by
    unfold klDiv
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [div_self (softmax_pos _ i).ne', Real.log_one, mul_zero]
  have hkl : 0 ≤ klDiv p q := kl_nonneg p q hp hq (fun i => softmax_pos _ i)
  rw [hkl0, mul_zero]
  linarith [mul_nonneg hε.le hkl]

private theorem single_softCost_antitone (b c : Fin 4 → ℝ) (ε : ℝ) (hε : 0 < ε)
    {lam1 lam2 : ℝ} (hlam : lam1 ≤ lam2) :
    ∑ r : Fin 4, softmax (fun j => (b j - lam2 * c j) / ε) r * c r ≤
      ∑ r : Fin 4, softmax (fun j => (b j - lam1 * c j) / ε) r * c r := by
  rcases eq_or_lt_of_le hlam with rfl | hlt
  · exact le_rfl
  · set p1 := softmax (fun j => (b j - lam1 * c j) / ε)
    set p2 := softmax (fun j => (b j - lam2 * c j) / ε)
    have h1 := gibbs_min (fun j => b j - lam1 * c j) ε hε p2 (softmax_isProb _)
    have h2 := gibbs_min (fun j => b j - lam2 * c j) ε hε p1 (softmax_isProb _)
    unfold gibbsObj at h1 h2
    have hsum1 : ∀ (p : Fin 4 → ℝ) (lam : ℝ),
        ∑ j : Fin 4, p j * (b j - lam * c j) =
          (∑ j : Fin 4, p j * b j) - lam * ∑ j : Fin 4, p j * c j := by
      intro p lam
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      ring
    rw [hsum1 p1 lam1, hsum1 p2 lam1] at h1
    rw [hsum1 p2 lam2, hsum1 p1 lam2] at h2
    have hadd : (lam2 - lam1) * ∑ j : Fin 4, p2 j * c j ≤
        (lam2 - lam1) * ∑ j : Fin 4, p1 j * c j := by
      linarith
    exact le_of_mul_le_mul_left hadd (sub_pos.2 hlt)

/-- WF-SOFT-1: Gibbs variational principle (`softmax(a / ε)` minimizes `-⟨p, a⟩ + ε KL(p ‖ u)`
over the simplex) and antitonicity of the soft cost `C(λ)` in `λ`. -/
def WF_SOFT_1_stmt : Prop :=
  ∀ (n : ℕ) (S : Fin n → ℝ) (a c g ψ : Fin 4 → ℝ) (ε lam1 lam2 : ℝ) (p : Fin 4 → ℝ),
    0 < ε → IsProb p → lam1 ≤ lam2 →
    gibbsObj a ε (softmax (fun i => a i / ε)) ≤ gibbsObj a ε p ∧
      softCost S c g ψ ε lam2 ≤ softCost S c g ψ ε lam1

theorem WF_SOFT_1 : WF_SOFT_1_stmt := by
  intro n S a c g ψ ε lam1 lam2 p hε hp hlam
  refine ⟨gibbs_min a ε hε p hp, ?_⟩
  unfold softCost
  refine Finset.sum_le_sum fun e _ => ?_
  have h := single_softCost_antitone (fun j => S e * g j + ψ j) c ε hε hlam
  have hfn : ∀ lam : ℝ,
      (fun j => (S e * g j - lam * c j + ψ j) / ε) =
        (fun j => (S e * g j + ψ j - lam * c j) / ε) := by
    intro lam; funext j; ring
  rw [hfn lam2, hfn lam1]
  exact h

theorem WF_SOFT_1_nonvacuous :
    ∃ (n : ℕ) (_ : Fin n → ℝ) (_ _ _ _ : Fin 4 → ℝ) (ε lam1 lam2 : ℝ) (p : Fin 4 → ℝ),
      0 < ε ∧ IsProb p ∧ lam1 ≤ lam2 :=
  ⟨0, Fin.elim0, 0, defaultC, defaultG, 0, 1, 0, 1, unif4, zero_lt_one,
    ⟨fun _ => by unfold unif4; norm_num, by unfold unif4; simp⟩,
    zero_le_one⟩

/-- Upper bracket `λ_max = 2 * max(S) * r32 + 10 * ε + 1` (`core/water_filling.py:140-170`). -/
noncomputable def lamMax {n : ℕ} (S : Fin (n + 1) → ℝ) (c g : Fin 4 → ℝ) (ε : ℝ) : ℝ :=
  2 * Finset.univ.sup' Finset.univ_nonempty S * r32 c g + 10 * ε + 1

/-- WF-SOFT-2 (refuted): Claim that for `ε > 0` and any feasible budget `B > (n + 1) * c_3`,
evaluating `softCost` at `λ_max` satisfies `total_cost ≤ B`. -/
def WF_SOFT_2_stmt : Prop :=
  ∀ (n : ℕ) (S : Fin (n + 1) → ℝ) (c g : Fin 4 → ℝ) (ε B : ℝ),
    ValidTierTable c g → 0 < ε → ((n + 1 : ℕ) : ℝ) * c 3 < B →
    softCost S c g (fun _ => 0) ε (lamMax S c g ε) ≤ B

theorem WF_SOFT_2 : ¬ WF_SOFT_2_stmt := by
  intro h
  set S : Fin 1 → ℝ := fun _ => 1
  set ε : ℝ := 1 / 20
  set L : ℝ := lamMax S defaultC defaultG ε
  set Cval : ℝ := softCost S defaultC defaultG (fun _ => 0) ε L
  have hgt : defaultC 3 < Cval := by
    have hCeq : Cval = ∑ r : Fin 4, softmax (fun j => (1 * defaultG j - L * defaultC j + 0) / ε) r * defaultC r := by
      simp [Cval, softCost, S]
    rw [hCeq]
    set p := softmax (fun j => (1 * defaultG j - L * defaultC j + 0) / ε)
    have hsum1 : defaultC 3 = ∑ r : Fin 4, p r * defaultC 3 := by
      rw [← Finset.sum_mul, sum_softmax, one_mul]
    rw [hsum1]
    refine Finset.sum_lt_sum (fun r _ => ?_) ⟨0, Finset.mem_univ _, ?_⟩
    · have hle : defaultC 3 ≤ defaultC r := by
        fin_cases r <;> unfold defaultC <;> norm_num
      exact mul_le_mul_of_nonneg_left hle (softmax_pos _ r).le
    · have hlt0 : defaultC 3 < defaultC 0 := by unfold defaultC; norm_num
      exact mul_lt_mul_of_pos_left hlt0 (softmax_pos _ 0)
  set B : ℝ := (defaultC 3 + Cval) / 2
  have hB_gt : ((0 + 1 : ℕ) : ℝ) * defaultC 3 < B := by
    simp only [B]; linarith
  have hle := h 0 S defaultC defaultG ε B WF_DEF_1.1 (by norm_num [ε]) hB_gt
  have : Cval ≤ B := hle
  simp only [B] at this
  linarith

/-! ## Greedy water-filling refutations (`WF-GREEDY-2`, `UNT-WF-KKT`, `WF-GREEDY-3` refute) -/

/-- Default tier costs and utilities over `Rat` (for `Lux.Exec.Select.greedy`). -/
def defaultCRat : List Rat := [1, 1 / 4, 1 / 16, 1 / 64]
def defaultGRat : List Rat := [1, 17 / 20, 1 / 2, 1 / 5]

/-- Cost of a discrete tier assignment. -/
def discCost (c : List Rat) (ts : List Nat) : Rat :=
  (ts.map fun t => c.getD t 0).sum

/-- Utility of a discrete tier assignment (clamping negative scores to 0). -/
def discUtil (scores g : List Rat) (ts : List Nat) : Rat :=
  let flat := scores.map fun x => if x < 0 then 0 else x
  ((flat.zip ts).map fun (s, t) => s * g.getD t 0).sum

/-- WF-GREEDY-2 (refuted): Claim that `greedy` (`eps = 0`) returns a globally optimal discrete
tier assignment maximizing `discUtil` subject to `discCost ≤ B`. -/
def WF_GREEDY_2_stmt : Prop :=
  ∀ (scores : List Rat) (B : Rat) (c g : List Rat) (alloc : Lux.Exec.Select.Alloc) (ts : List Nat),
    Lux.Exec.Select.greedy scores B c g true = some alloc →
    ts.length = scores.length →
    (∀ t ∈ ts, t < 4) →
    discCost c ts ≤ B →
    discUtil scores g ts ≤ alloc.util

theorem WF_GREEDY_2 : ¬ WF_GREEDY_2_stmt := by
  intro h
  have hsub := h [1, 1 / 2] (17 / 64) defaultCRat defaultGRat
    (match Lux.Exec.Select.greedy [1, 1 / 2] (17 / 64) defaultCRat defaultGRat true with
      | some a => a
      | none => ⟨[], none, 0, 0⟩)
    [1, 3]
    (by decide +kernel)
    (by decide)
    (by decide)
    (by decide +kernel)
  exact absurd hsub (by decide +kernel)

/-- UNT-WF-KKT (refuted): Claim that on the default tier table, `greedy` achieves the exact KKT /
discrete optimum over all feasible tier assignments. -/
def UNT_WF_KKT_stmt : Prop :=
  ∀ (scores : List Rat) (B : Rat) (alloc : Lux.Exec.Select.Alloc) (ts : List Nat),
    Lux.Exec.Select.greedy scores B defaultCRat defaultGRat true = some alloc →
    ts.length = scores.length →
    (∀ t ∈ ts, t < 4) →
    discCost defaultCRat ts ≤ B →
    discUtil scores defaultGRat ts ≤ alloc.util

theorem UNT_WF_KKT : ¬ UNT_WF_KKT_stmt := by
  intro h
  have hsub := h [1, 1 / 2] (17 / 64)
    (match Lux.Exec.Select.greedy [1, 1 / 2] (17 / 64) defaultCRat defaultGRat true with
      | some a => a
      | none => ⟨[], none, 0, 0⟩)
    [1, 3]
    (by decide +kernel)
    (by decide)
    (by decide)
    (by decide +kernel)
  exact absurd hsub (by decide +kernel)

/-- WF-GREEDY-3 (refute): Claim that `greedy` always satisfies `alloc.cost ≤ B + 3n · 1e-12`
without assuming monotone marginal costs `Δc32 ≤ Δc21 ≤ Δc10`. -/
def WF_GREEDY_3_refute_stmt : Prop :=
  ∀ (scores : List Rat) (B : Rat) (c g : List Rat) (alloc : Lux.Exec.Select.Alloc),
    (scores.length : Rat) * c.getD 3 0 ≤ B →
    Lux.Exec.Select.greedy scores B c g true = some alloc →
    alloc.cost ≤ B + (3 * scores.length : Rat) * Lux.Exec.Select.tol12

theorem WF_GREEDY_3_refute : ¬ WF_GREEDY_3_refute_stmt := by
  intro h
  have hsub := h [1] (1 / 5) [1, 1 / 2, 9 / 20, 1 / 10] [1, 19 / 20, 9 / 10, 0]
    (match Lux.Exec.Select.greedy [1] (1 / 5) [1, 1 / 2, 9 / 20, 1 / 10] [1, 19 / 20, 9 / 10, 0] true with
      | some a => a
      | none => ⟨[], none, 0, 0⟩)
    (by decide +kernel)
    (by decide +kernel)
  exact absurd hsub (by decide +kernel)

/-! ## Greedy feasibility under monotone `Δc` (`WF-GREEDY-3` main) -/

section GreedyFeasible

open Lux.Exec.Select

private theorem foldl_pick_ne_of_not_beats {α : Type} (lt : α → α → Bool) (hs : StrictWeak lt)
    (l : List α) (b z : α) (hne : z ≠ b) (hnb : lt b z = false) :
    l.foldl (pickStep lt) (some z) ≠ some b := by
  induction l generalizing z with
  | nil => simp [hne]
  | cons x xs ih =>
    rw [List.foldl_cons]
    unfold pickStep
    dsimp only
    by_cases hxz : lt x z = true
    · simp only [hxz, ↓reduceIte]
      apply ih x
      · intro hxb; subst hxb; rw [hnb] at hxz; cases hxz
      · cases hbx : lt b x with
        | false => rfl
        | true => rw [hs.2.1 b x z hbx hxz] at hnb; cases hnb
    · simp only [hxz]
      exact ih z hne hnb

private theorem pickMin_ne_of_before {α : Type} (lt : α → α → Bool) (hs : StrictWeak lt)
    (l : List α) (a b : α) (hnd : l.Nodup) (ha : a ∈ l) (hb : b ∈ l) (hab : a ≠ b)
    (hord : l.Pairwise (fun x y => x = b → y ≠ a)) (hnb : lt b a = false) :
    pickMin lt l ≠ some b := by
  obtain ⟨l1, l2, rfl⟩ := List.append_of_mem ha
  have hnd' := hnd
  rw [List.nodup_append] at hnd'
  have hb_not_l1 : b ∉ l1 := by
    intro hbl1
    rw [List.pairwise_append] at hord
    exact hord.2.2 b hbl1 a (List.mem_cons_self ..) rfl rfl
  have hb2 : b ∈ l2 := by
    rcases List.mem_append.mp hb with h | h
    · exact absurd h hb_not_l1
    · rcases List.mem_cons.mp h with rfl | h
      · exact absurd rfl hab
      · exact h
  unfold pickMin
  rw [List.foldl_append, List.foldl_cons]
  cases h1 : l1.foldl (pickStep lt) none with
  | none =>
    simp only [pickStep]
    exact foldl_pick_ne_of_not_beats lt hs l2 b a hab hnb
  | some y =>
    have hy1 : y ∈ l1 := (foldl_pick_mem lt l1 none y h1).resolve_left (by simp)
    have hyne : y ≠ b := fun h => hb_not_l1 (h ▸ hy1)
    unfold pickStep
    dsimp only
    by_cases hay : lt a y = true
    · simp only [hay, ↓reduceIte]
      exact foldl_pick_ne_of_not_beats lt hs l2 b a hab hnb
    · simp only [hay]
      have hby : lt b y = false := by
        cases h : lt b y with
        | false => rfl
        | true =>
          rcases hs.2.2 b a y h with hba | hay'
          · rw [hnb] at hba; cases hba
          · exact absurd hay' hay
      exact foldl_pick_ne_of_not_beats lt hs l2 b y hyne hby

private theorem selSort_preserves_pair {α : Type} [DecidableEq α] (lt : α → α → Bool)
    (hs : StrictWeak lt) (l : List α) (a b : α) (hnd : l.Nodup) (hab : a ≠ b)
    (hord : l.Pairwise (fun x y => x = b → y ≠ a)) (hnb : lt b a = false) :
    (selSort lt l).Pairwise (fun x y => x = b → y ≠ a) := by
  let P (st : List α × List α) : Prop :=
    (st.1 ++ st.2).Nodup ∧
      st.1.Pairwise (fun x y => x = b → y ≠ a) ∧
      st.2.Pairwise (fun x y => x = b → y ≠ a) ∧
      (∀ x ∈ st.1, x = b → a ∉ st.2)
  have hstep : ∀ st, P st → P (selStep lt st) := by
    intro st ⟨hnd_i, hp1, hp2, hcross⟩
    unfold selStep
    split
    · rename_i m hm
      have hmem := pickMin_mem lt st.2 m hm
      have hperm : ((st.1 ++ [m]) ++ st.2.erase m).Perm (st.1 ++ st.2) := by
        rw [List.append_assoc]
        exact List.Perm.append_left _ (List.perm_cons_erase hmem).symm
      have hnd_next : ((st.1 ++ [m]) ++ st.2.erase m).Nodup := hperm.nodup_iff.mpr hnd_i
      have hnd2 : st.2.Nodup := (List.nodup_append.mp hnd_i).2.1
      have hp2_next : (st.2.erase m).Pairwise (fun x y => x = b → y ≠ a) :=
        hp2.sublist List.erase_sublist
      have hmb_no_a : m = b → a ∉ st.2 := by
        intro hmb ha2
        subst hmb
        exact pickMin_ne_of_before lt hs st.2 a m hnd2 ha2 hmem hab hp2 hnb hm
      refine ⟨hnd_next, ?_, hp2_next, ?_⟩
      · rw [List.pairwise_append]
        refine ⟨hp1, by simp, fun x hx y hy hxb hya => ?_⟩
        simp only [List.mem_singleton] at hy; subst hy; subst hya
        exact hcross x hx hxb hmem
      · intro x hx hxb ha_er
        have ha2 := List.mem_of_mem_erase ha_er
        rcases List.mem_append.mp hx with hx1 | hx2
        · exact hcross x hx1 hxb ha2
        · simp only [List.mem_singleton] at hx2; subst hx2
          exact hmb_no_a hxb ha2
    · exact ⟨hnd_i, hp1, hp2, hcross⟩
  have hinv : ∀ i, P (Nat.repeat (selStep lt) i ([], l)) := by
    intro i
    induction i with
    | zero => exact ⟨by simpa [Nat.repeat], by simp [Nat.repeat], by simpa [Nat.repeat], by simp [Nat.repeat]⟩
    | succ i ih => exact hstep _ ih
  exact (hinv l.length).2.1

private theorem list_sum_set (l : List Nat) (c : List Rat) (i v : Nat) (hi : i < l.length) :
    ((l.set i v).map fun t => c.getD t 0).sum + c.getD (l.getD i 0) 0 =
      (l.map fun t => c.getD t 0).sum + c.getD v 0 := by
  induction l generalizing i with
  | nil => simp at hi
  | cons x xs ih =>
    cases i with
    | zero =>
      simp only [List.set_cons_zero, List.map_cons, List.sum_cons, List.getD_cons_zero]
      have : c.getD v 0 + (xs.map fun t => c.getD t 0).sum + c.getD x 0 =
          c.getD x 0 + (xs.map fun t => c.getD t 0).sum + c.getD v 0 := by
        have h1 : ∀ a b d : Rat, a + b + d = d + b + a := fun a b d => by
          rw [Rat.add_assoc, Rat.add_comm b d, ← Rat.add_assoc, Rat.add_comm a d, Rat.add_assoc, Rat.add_comm a b, ← Rat.add_assoc]
        exact h1 _ _ _
      exact this
    | succ i =>
      simp only [List.set_cons_succ, List.map_cons, List.sum_cons, List.getD_cons_succ]
      have hih := ih i (by simpa using hi)
      rw [Rat.add_assoc, hih, ← Rat.add_assoc]

private theorem rat_le_add_of_sub {a b d : Rat} (h : a ≤ b + d) : -d ≤ b - a := by
  have h1 : (a : ℝ) ≤ (b : ℝ) + (d : ℝ) := by exact_mod_cast h
  have h2 : -(d : ℝ) ≤ (b : ℝ) - (a : ℝ) := by linarith
  exact_mod_cast h2

private theorem rat_add_sub_cancel {a b : Rat} : a + b - b = a := by
  have : ((a + b - b : Rat) : ℝ) = (a : ℝ) := by push_cast; ring
  exact_mod_cast this

private theorem rat_le_trans' {a b c : Rat} (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c :=
  Rat.le_trans h1 h2

private theorem rat_sub_le_sub_left {a b c : Rat} (h : a ≤ b) : c - b ≤ c - a := by
  have h1 : (a : ℝ) ≤ (b : ℝ) := by exact_mod_cast h
  have h2 : (c : ℝ) - (b : ℝ) ≤ (c : ℝ) - (a : ℝ) := by linarith
  exact_mod_cast h2

/-- WF-GREEDY-3 (main): When marginal costs are monotone (`Δc32 ≤ Δc21 ≤ Δc10`) and `n * c_3 ≤ B`,
`greedy` satisfies `alloc.cost ≤ B + 3n · 1e-12` (in fact `alloc.cost ≤ B + 1e-12`). -/
def WF_GREEDY_3_stmt : Prop :=
  ∀ (scores : List Rat) (B : Rat) (c g : List Rat) (alloc : Lux.Exec.Select.Alloc),
    c.getD 2 0 - c.getD 3 0 ≤ c.getD 1 0 - c.getD 2 0 →
    c.getD 1 0 - c.getD 2 0 ≤ c.getD 0 0 - c.getD 1 0 →
    (scores.length : Rat) * c.getD 3 0 ≤ B →
    Lux.Exec.Select.greedy scores B c g true = some alloc →
    alloc.cost ≤ B + (3 * scores.length : Rat) * Lux.Exec.Select.tol12

theorem WF_GREEDY_3 : WF_GREEDY_3_stmt := by
  intro scores B c g alloc hΔ1 hΔ2 hB hgr
  have htol_pos : (0 : Rat) ≤ tol12 := by decide +kernel
  unfold greedy at hgr
  cases htr : tierRatios c g with
  | none => rw [htr] at hgr; cases hgr
  | some ratios =>
    rcases ratios with ⟨rr32, rr21, rr10⟩
    rw [htr] at hgr
    dsimp only at hgr
    -- Extract inequalities from `tierRatios`
    unfold tierRatios at htr
    dsimp only at htr
    split_ifs at htr with hcg hr
    · cases htr
      obtain ⟨hc10, hc21, hc32, hc3pos, hg10, hg21, hg32, hg3nn⟩ := hcg
      obtain ⟨hr21_32, hr10_21, hr10_pos⟩ := hr
      set flat := scores.map fun x => if x < 0 then 0 else x
      set n := flat.length
      have hn_eq : n = scores.length := List.length_map _
      have hflat_nn : ∀ i, (0 : Rat) ≤ flat.getD i 0 := by
        intro i
        by_cases hi : i < flat.length
        · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
          simp only [flat, List.getElem_map]
          split_ifs with hlt
          · exact Rat.le_refl
          · exact Rat.not_lt.mp hlt
        · simp [List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.le_of_not_lt hi)]
      by_cases hn0 : n = 0
      · rw [ite_eq_left hn0] at hgr
        cases hgr
        have hs0 : scores.length = 0 := hn_eq ▸ hn0
        rw [hs0] at hB ⊢
        have hB' : (0 : Rat) ≤ B := by simpa using hB
        have hB'' : (0 : ℝ) ≤ (B : ℝ) := by exact_mod_cast hB'
        have : (0 : ℝ) ≤ (B : ℝ) + ((3 * (0 : Nat) : Rat) : ℝ) * (tol12 : ℝ) := by
          push_cast; linarith
        exact_mod_cast this
      · rw [ite_eq_right hn0] at hgr
        have hn_pos : 0 < n := Nat.pos_of_ne_zero hn0
        have h3n_ge1 : (1 : ℝ) ≤ (3 * (scores.length : ℝ)) := by
          have : (1 : Nat) ≤ scores.length := by omega
          have : (1 : ℝ) ≤ (scores.length : ℝ) := by exact_mod_cast this
          linarith
        by_cases hlow : B ≤ (n : Rat) * c.getD 3 0 + tol12
        · rw [ite_eq_left hlow] at hgr
          cases hgr
          have hcost : ((List.replicate n 3).map fun t => c.getD t 0).sum = (n : Rat) * c.getD 3 0 := by
            rw [List.map_replicate, List.sum_replicate, nsmul_eq_mul]
          change ((List.replicate n 3).map fun t => c.getD t 0).sum ≤ _
          rw [hcost, hn_eq]
          have h1 : ((scores.length : Rat) * c.getD 3 0 : ℝ) ≤ (B : ℝ) := by exact_mod_cast hB
          have h2 : (0 : ℝ) ≤ (tol12 : ℝ) := by exact_mod_cast htol_pos
          have h3 : ((scores.length : Rat) * c.getD 3 0 : ℝ) ≤
              (B : ℝ) + (3 * (scores.length : ℝ)) * (tol12 : ℝ) := by nlinarith
          exact_mod_cast h3
        · rw [ite_eq_right hlow] at hgr
          by_cases hhigh : (n : Rat) * c.getD 0 0 - tol12 ≤ B ∧ true = true
          · rw [ite_eq_left hhigh] at hgr
            cases hgr
            have hcost : ((List.replicate n 0).map fun t => c.getD t 0).sum = (n : Rat) * c.getD 0 0 := by
              rw [List.map_replicate, List.sum_replicate, nsmul_eq_mul]
            change ((List.replicate n 0).map fun t => c.getD t 0).sum ≤ _
            rw [hcost, hn_eq]
            have h1 : ((scores.length : Rat) * c.getD 0 0 : ℝ) - (tol12 : ℝ) ≤ (B : ℝ) := by
              have := hhigh.1; rw [hn_eq] at this; exact_mod_cast this
            have h2 : (0 : ℝ) ≤ (tol12 : ℝ) := by exact_mod_cast htol_pos
            have h3 : ((scores.length : Rat) * c.getD 0 0 : ℝ) ≤
                (B : ℝ) + (3 * (scores.length : ℝ)) * (tol12 : ℝ) := by nlinarith
            exact_mod_cast h3
          · rw [ite_eq_right hhigh] at hgr
            cases hgr
            set rr32v : Rat := (g.getD 2 0 - g.getD 3 0) / (c.getD 2 0 - c.getD 3 0)
            set rr21v : Rat := (g.getD 1 0 - g.getD 2 0) / (c.getD 1 0 - c.getD 2 0)
            set rr10v : Rat := (g.getD 0 0 - g.getD 1 0) / (c.getD 0 0 - c.getD 1 0)
            set rs : List Rat := [rr32v, rr21v, rr10v]
            set dcs : List Rat := [c.getD 2 0 - c.getD 3 0, c.getD 1 0 - c.getD 2 0, c.getD 0 0 - c.getD 1 0]
            set ratio : Nat → Rat := fun p => flat.getD (p % n) 0 * rs.getD (p / n) 0
            set order := selSort (descBy ratio) (List.range (3 * n))
            set step := fun (st : List Nat × Rat × Rat) (p : Nat) =>
              let dc := dcs.getD (p / n) 0
              if dc ≤ st.2.1 + tol12 then (st.1.set (p % n) (2 - p / n), st.2.1 - dc, ratio p)
              else (st.1, st.2.1, if st.2.2 = 0 then ratio p else st.2.2)
            -- Helper: `order` is Nodup, elements < 3*n, and preserves k=0 < k=1 < k=2 for each item i
            have hord_nd : order.Nodup :=
              (selSort_perm _ (descBy_sw _) _).nodup_iff.mpr List.nodup_range
            have hord_mem : ∀ p, p ∈ order ↔ p < 3 * n := fun p => by
              rw [selSort_mem _ (descBy_sw _), List.mem_range]
            have hord_pair : ∀ (i k1 k2 : Nat), i < n → k1 < k2 → k2 < 3 →
                order.Pairwise (fun x y => x = k2 * n + i → y ≠ k1 * n + i) := by
              intro i k1 k2 hi hk12 hk2
              apply selSort_preserves_pair (descBy ratio) (descBy_sw ratio) (List.range (3 * n))
                (k1 * n + i) (k2 * n + i) List.nodup_range (by nlinarith)
              · exact (List.pairwise_lt_range).imp fun {x y} hxy h1 h2 => by
                  subst h1; subst h2; nlinarith
              · simp only [descBy, decide_eq_false_iff_not]
                have hm1 : (k1 * n + i) % n = i := by
                  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
                have hd1 : (k1 * n + i) / n = k1 := by
                  rw [Nat.mul_comm, Nat.mul_add_div hn_pos, Nat.div_eq_of_lt hi, Nat.add_zero]
                have hm2 : (k2 * n + i) % n = i := by
                  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hi]
                have hd2 : (k2 * n + i) / n = k2 := by
                  rw [Nat.mul_comm, Nat.mul_add_div hn_pos, Nat.div_eq_of_lt hi, Nat.add_zero]
                simp only [ratio, hm1, hd1, hm2, hd2]
                have hrs_le : rs.getD k2 0 ≤ rs.getD k1 0 := by
                  have h1 : (rr21v : ℝ) < (rr32v : ℝ) := by exact_mod_cast hr21_32
                  have h2 : (rr10v : ℝ) < (rr21v : ℝ) := by exact_mod_cast hr10_21
                  have : (rs.getD k2 0 : ℝ) ≤ (rs.getD k1 0 : ℝ) := by
                    rcases (by omega : k1 = 0 ∨ k1 = 1) with rfl | rfl <;>
                      rcases (by omega : k2 = 1 ∨ k2 = 2) with rfl | rfl <;>
                      simp [rs] <;> linarith
                  exact_mod_cast this
                have hmul : flat.getD i 0 * rs.getD k2 0 ≤ flat.getD i 0 * rs.getD k1 0 := by
                  have ha : (0 : ℝ) ≤ (flat.getD i 0 : ℝ) := by exact_mod_cast hflat_nn i
                  have hb : (rs.getD k2 0 : ℝ) ≤ (rs.getD k1 0 : ℝ) := by exact_mod_cast hrs_le
                  have : (flat.getD i 0 : ℝ) * (rs.getD k2 0 : ℝ) ≤
                      (flat.getD i 0 : ℝ) * (rs.getD k1 0 : ℝ) := mul_le_mul_of_nonneg_left hb ha
                  exact_mod_cast this
                exact Rat.not_lt.mpr hmul
            -- State invariant along suffix `rest` of `order`
            let Inv (rest : List Nat) (st : List Nat × Rat × Rat) : Prop :=
              st.1.length = n ∧
              (st.1.map fun t => c.getD t 0).sum + st.2.1 = B ∧
              -tol12 ≤ st.2.1 ∧
              ∀ i < n, ∀ k < 3, k * n + i ∈ rest →
                3 - k = st.1.getD i 0 ∨ (∃ j < k, j * n + i ∈ rest) ∨ st.2.1 + tol12 < dcs.getD k 0
            -- Prove `Inv [] (order.foldl step init)` by induction on `rest`
            have hfold : ∀ (rest : List Nat) (st : List Nat × Rat × Rat),
                rest.Nodup →
                (∀ p ∈ rest, p < 3 * n) →
                (∀ i < n, ∀ k1 < 3, ∀ k2 < 3, k1 < k2 →
                  rest.Pairwise (fun x y => x = k2 * n + i → y ≠ k1 * n + i)) →
                (∀ i < n, 0 * n + i ∈ rest → 1 * n + i ∈ rest) →
                (∀ i < n, 1 * n + i ∈ rest → 2 * n + i ∈ rest) →
                Inv rest st →
                Inv [] (rest.foldl step st) := by
              intro rest
              induction rest with
              | nil => intro st _ _ _ _ _ h; exact h
              | cons p rest' ih =>
                intro st hnd_r hlt_r hpw_r h01 h12 hInv
                rw [List.foldl_cons]
                have hp_lt : p < 3 * n := hlt_r p (List.mem_cons_self ..)
                set i := p % n
                obtain ⟨k, hk_def⟩ : ∃ k, p / n = k := ⟨p / n, rfl⟩
                have hi : i < n := Nat.mod_lt p hn_pos
                have hk : k < 3 := hk_def ▸ Nat.div_lt_of_lt_mul (by linarith)
                have hp_eq : k * n + i = p := by
                  rw [← hk_def, Nat.mul_comm]; exact Nat.div_add_mod p n
                have hnd_r' : rest'.Nodup := (List.nodup_cons.mp hnd_r).2
                have hp_notin : p ∉ rest' := (List.nodup_cons.mp hnd_r).1
                have hlt_r' : ∀ q ∈ rest', q < 3 * n := fun q hq => hlt_r q (List.mem_cons_of_mem _ hq)
                have hpw_r' : ∀ i' < n, ∀ k1 < 3, ∀ k2 < 3, k1 < k2 →
                    rest'.Pairwise (fun x y => x = k2 * n + i' → y ≠ k1 * n + i') :=
                  fun i' hi' k1 hk1 k2 hk2 hk12 => (List.pairwise_cons.mp (hpw_r i' hi' k1 hk1 k2 hk2 hk12)).2
                have h01' : ∀ i' < n, 0 * n + i' ∈ rest' → 1 * n + i' ∈ rest' := by
                  intro i' hi' h0m
                  have h1m := h01 i' hi' (List.mem_cons_of_mem _ h0m)
                  rcases List.mem_cons.mp h1m with h1p | h1r
                  · exfalso
                    have hpw := (List.pairwise_cons.mp (hpw_r i' hi' 0 (by omega) 1 (by omega) (by omega))).1
                    exact hpw (0 * n + i') h0m h1p.symm rfl
                  · exact h1r
                have h12' : ∀ i' < n, 1 * n + i' ∈ rest' → 2 * n + i' ∈ rest' := by
                  intro i' hi' h1m
                  have h2m := h12 i' hi' (List.mem_cons_of_mem _ h1m)
                  rcases List.mem_cons.mp h2m with h2p | h2r
                  · exfalso
                    have hpw := (List.pairwise_cons.mp (hpw_r i' hi' 1 (by omega) 2 (by omega) (by omega))).1
                    exact hpw (1 * n + i') h1m h2p.symm rfl
                  · exact h2r
                apply ih (step st p) hnd_r' hlt_r' hpw_r' h01' h12'
                obtain ⟨hlen, hsum, hrem, hcond⟩ := hInv
                -- No `j < k` has `j * n + i ∈ p :: rest'`
                have hno_prev : ∀ j < k, j * n + i ∉ p :: rest' := by
                  intro j hj hjm
                  rcases List.mem_cons.mp hjm with hjp | hjr
                  · have hd := congr_arg (· / n) hjp
                    rw [Nat.mul_comm, Nat.mul_add_div hn_pos, Nat.div_eq_of_lt hi, Nat.add_zero] at hd
                    omega
                  · have hpw := (List.pairwise_cons.mp (hpw_r i hi j (by omega) k hk hj)).1
                    exact hpw (j * n + i) hjr hp_eq.symm rfl
                have hp_cond := hcond i hi k hk (hp_eq ▸ List.mem_cons_self ..)
                have hdc_pos : (0 : Rat) < dcs.getD k 0 := by
                  have : (0 : ℝ) < (dcs.getD k 0 : ℝ) := by
                    have h1 : (c.getD 1 0 : ℝ) < (c.getD 0 0 : ℝ) := by exact_mod_cast hc10
                    have h2 : (c.getD 2 0 : ℝ) < (c.getD 1 0 : ℝ) := by exact_mod_cast hc21
                    have h3 : (c.getD 3 0 : ℝ) < (c.getD 2 0 : ℝ) := by exact_mod_cast hc32
                    rcases (by omega : k = 0 ∨ k = 1 ∨ k = 2) with rfl | rfl | rfl <;>
                      (simp only [dcs, List.getD_cons_zero, List.getD_cons_succ]; push_cast; linarith)
                  exact_mod_cast this
                have hdc_mono : ∀ k' < 3, k < k' → dcs.getD k 0 ≤ dcs.getD k' 0 := by
                  intro k' hk' hkk'
                  have d1 : (c.getD 2 0 - c.getD 3 0 : ℝ) ≤ (c.getD 1 0 - c.getD 2 0 : ℝ) := by
                    exact_mod_cast hΔ1
                  have d2 : (c.getD 1 0 - c.getD 2 0 : ℝ) ≤ (c.getD 0 0 - c.getD 1 0 : ℝ) := by
                    exact_mod_cast hΔ2
                  have : (dcs.getD k 0 : ℝ) ≤ (dcs.getD k' 0 : ℝ) := by
                    rcases (by omega : k = 0 ∨ k = 1) with rfl | rfl <;>
                      rcases (by omega : k' = 1 ∨ k' = 2) with rfl | rfl
                    · simp only [dcs, List.getD_cons_zero, List.getD_cons_succ]; push_cast; linarith
                    · simp only [dcs, List.getD_cons_zero, List.getD_cons_succ]; push_cast; linarith
                    · omega
                    · simp only [dcs, List.getD_cons_zero, List.getD_cons_succ]; push_cast; linarith
                  exact_mod_cast this
                dsimp only [step]
                rw [hk_def]
                by_cases hacc : dcs.getD k 0 ≤ st.2.1 + tol12
                · rw [ite_eq_left hacc]
                  have hti : 3 - k = st.1.getD i 0 := by
                    rcases hp_cond with h1 | ⟨j, hj, hjm⟩ | h3
                    · exact h1
                    · exact absurd hjm (hno_prev j hj)
                    · exact absurd h3 (Rat.not_lt.mpr hacc)
                  refine ⟨by simpa [List.length_set] using hlen, ?_, rat_le_add_of_sub hacc, ?_⟩
                  · have hset := list_sum_set st.1 c i (2 - k) (by omega)
                    rw [← hti] at hset
                    have hdc_eq : c.getD (2 - k) 0 - c.getD (3 - k) 0 = dcs.getD k 0 := by
                      rcases (by omega : k = 0 ∨ k = 1 ∨ k = 2) with rfl | rfl | rfl <;> rfl
                    have hsetR : (((st.1.set i (2 - k)).map fun t => c.getD t 0).sum : ℝ) +
                        (c.getD (3 - k) 0 : ℝ) =
                        ((st.1.map fun t => c.getD t 0).sum : ℝ) + (c.getD (2 - k) 0 : ℝ) := by
                      exact_mod_cast hset
                    have hsumR : ((st.1.map fun t => c.getD t 0).sum : ℝ) + (st.2.1 : ℝ) = (B : ℝ) := by
                      exact_mod_cast hsum
                    have hdcR : (c.getD (2 - k) 0 : ℝ) - (c.getD (3 - k) 0 : ℝ) = (dcs.getD k 0 : ℝ) := by
                      exact_mod_cast hdc_eq
                    have hgoal : (((st.1.set i (2 - k)).map fun t => c.getD t 0).sum : ℝ) +
                        ((st.2.1 : ℝ) - (dcs.getD k 0 : ℝ)) = (B : ℝ) := by linarith
                    exact_mod_cast hgoal
                  · intro i' hi' k' hk' hmem'
                    by_cases hii' : i' = i
                    · subst hii'
                      have hkk' : k < k' := by
                        by_contra hle
                        have hle' : k' ≤ k := Nat.le_of_not_lt hle
                        rcases eq_or_lt_of_le hle' with rfl | hlt'
                        · exact hp_notin (hp_eq ▸ hmem')
                        · exact hno_prev k' hlt' (List.mem_cons_of_mem _ hmem')
                      by_cases hsucc : k' = k + 1
                      · left
                        subst hsucc
                        have hget : (st.1.set i (2 - k)).getD i 0 = 2 - k := by
                          rw [List.getD_eq_getElem?_getD,
                            List.getElem?_eq_getElem (by simp [List.length_set]; omega),
                            Option.getD_some, List.getElem_set_self]
                        rw [hget]; omega
                      · right; left
                        have hk0 : k = 0 := by omega
                        have h1in : 1 * n + i ∈ rest' := by
                          have h1m := h01 i hi (by rw [← hk0, hp_eq]; exact List.mem_cons_self ..)
                          rcases List.mem_cons.mp h1m with h1p | h1r
                          · exfalso
                            have hd := congr_arg (· / n) h1p
                            rw [Nat.mul_comm, Nat.mul_add_div hn_pos, Nat.div_eq_of_lt hi, Nat.add_zero] at hd
                            omega
                          · exact h1r
                        exact ⟨1, by omega, h1in⟩
                    · have hget : (st.1.set i (2 - k)).getD i' 0 = st.1.getD i' 0 := by
                        rw [List.getD_eq_getElem?_getD,
                          List.getElem?_eq_getElem (by simp [List.length_set]; omega),
                          Option.getD_some,
                          List.getD_eq_getElem?_getD,
                          List.getElem?_eq_getElem (by omega),
                          Option.getD_some,
                          List.getElem_set_ne (by omega)]
                      rw [hget]
                      rcases hcond i' hi' k' hk' (List.mem_cons_of_mem _ hmem') with h1 | ⟨j, hj, hjm⟩ | h3
                      · exact Or.inl h1
                      · rcases List.mem_cons.mp hjm with hjp | hjr
                        · exfalso
                          have : (j * n + i') % n = p % n := congr_arg (· % n) hjp
                          rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hi'] at this
                          exact hii' this
                        · exact Or.inr (Or.inl ⟨j, hj, hjr⟩)
                      · right; right
                        have h3R : (st.2.1 : ℝ) + (tol12 : ℝ) < (dcs.getD k' 0 : ℝ) := by exact_mod_cast h3
                        have hdpR : (0 : ℝ) < (dcs.getD k 0 : ℝ) := by exact_mod_cast hdc_pos
                        have : ((st.2.1 : ℝ) - (dcs.getD k 0 : ℝ)) + (tol12 : ℝ) < (dcs.getD k' 0 : ℝ) := by
                          linarith
                        exact_mod_cast this
                · rw [ite_eq_right hacc]
                  have hrej : st.2.1 + tol12 < dcs.getD k 0 := Rat.not_le.mp hacc
                  refine ⟨hlen, hsum, hrem, ?_⟩
                  intro i' hi' k' hk' hmem'
                  by_cases hii' : i' = i
                  · subst hii'
                    have hkk' : k < k' := by
                      by_contra hle
                      have hle' : k' ≤ k := Nat.le_of_not_lt hle
                      rcases eq_or_lt_of_le hle' with rfl | hlt'
                      · exact hp_notin (hp_eq ▸ hmem')
                      · exact hno_prev k' hlt' (List.mem_cons_of_mem _ hmem')
                    right; right
                    have h1 : (st.2.1 : ℝ) + (tol12 : ℝ) < (dcs.getD k 0 : ℝ) := by exact_mod_cast hrej
                    have h2 : (dcs.getD k 0 : ℝ) ≤ (dcs.getD k' 0 : ℝ) := by
                      exact_mod_cast hdc_mono k' hk' hkk'
                    have : (st.2.1 : ℝ) + (tol12 : ℝ) < (dcs.getD k' 0 : ℝ) := lt_of_lt_of_le h1 h2
                    exact_mod_cast this
                  · rcases hcond i' hi' k' hk' (List.mem_cons_of_mem _ hmem') with h1 | ⟨j, hj, hjm⟩ | h3
                    · exact Or.inl h1
                    · rcases List.mem_cons.mp hjm with hjp | hjr
                      · exfalso
                        have : (j * n + i') % n = p % n := congr_arg (· % n) hjp
                        rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hi'] at this
                        exact hii' this
                      · exact Or.inr (Or.inl ⟨j, hj, hjr⟩)
                    · exact Or.inr (Or.inr h3)
            -- Instantiate `hfold` on `order` and initial state
            have hinit : Inv order (List.replicate n 3, B - (n : Rat) * c.getD 3 0, 0) := by
              refine ⟨List.length_replicate, ?_, ?_, ?_⟩
              · rw [List.map_replicate, List.sum_replicate, nsmul_eq_mul]
                have : ((n : Rat) * c.getD 3 0 : ℝ) + ((B : ℝ) - ((n : Rat) * c.getD 3 0 : ℝ)) = (B : ℝ) := by ring
                exact_mod_cast this
              · have h1 : ((n : Rat) * c.getD 3 0 : ℝ) ≤ (B : ℝ) := by rw [hn_eq]; exact_mod_cast hB
                have h2 : (0 : ℝ) ≤ (tol12 : ℝ) := by exact_mod_cast htol_pos
                have : -(tol12 : ℝ) ≤ (B : ℝ) - ((n : Rat) * c.getD 3 0 : ℝ) := by linarith
                exact_mod_cast this
              · intro i hi k hk _
                by_cases hk0 : k = 0
                · left
                  subst hk0
                  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by simp; omega),
                    Option.getD_some, List.getElem_replicate]
                · right; left
                  exact ⟨0, Nat.pos_of_ne_zero hk0, (hord_mem (0 * n + i)).mpr (by omega)⟩
            have hfinal := hfold order (List.replicate n 3, B - (n : Rat) * c.getD 3 0, 0)
              hord_nd (fun p hp => (hord_mem p).mp hp)
              (fun i hi k1 _ k2 hk2 hk12 => hord_pair i k1 k2 hi hk12 hk2)
              (fun i hi _ => (hord_mem (1 * n + i)).mpr (by omega))
              (fun i hi _ => (hord_mem (2 * n + i)).mpr (by omega))
              hinit
            obtain ⟨_, hsum_f, hrem_f, _⟩ := hfinal
            have hsumR : (((order.foldl step (List.replicate n 3, B - (n : Rat) * c.getD 3 0, 0)).1.map
                fun t => c.getD t 0).sum : ℝ) +
                ((order.foldl step (List.replicate n 3, B - (n : Rat) * c.getD 3 0, 0)).2.1 : ℝ) = (B : ℝ) := by
              exact_mod_cast hsum_f
            have hremR : -(tol12 : ℝ) ≤
                ((order.foldl step (List.replicate n 3, B - (n : Rat) * c.getD 3 0, 0)).2.1 : ℝ) := by
              exact_mod_cast hrem_f
            have htolR : (0 : ℝ) ≤ (tol12 : ℝ) := by exact_mod_cast htol_pos
            have hgoalR : (((order.foldl step (List.replicate n 3, B - (n : Rat) * c.getD 3 0, 0)).1.map
                fun t => c.getD t 0).sum : ℝ) ≤ (B : ℝ) + (3 * (scores.length : ℝ)) * (tol12 : ℝ) := by
              nlinarith
            exact_mod_cast hgoalR

theorem WF_GREEDY_3_nonvacuous :
    ∃ (scores : List Rat) (B : Rat) (c g : List Rat) (alloc : Lux.Exec.Select.Alloc),
      c.getD 2 0 - c.getD 3 0 ≤ c.getD 1 0 - c.getD 2 0 ∧
      c.getD 1 0 - c.getD 2 0 ≤ c.getD 0 0 - c.getD 1 0 ∧
      (scores.length : Rat) * c.getD 3 0 ≤ B ∧
      Lux.Exec.Select.greedy scores B c g true = some alloc :=
  ⟨[1], 1 / 4, defaultCRat, defaultGRat,
    match Lux.Exec.Select.greedy [1] (1 / 4) defaultCRat defaultGRat true with
    | some a => a
    | none => ⟨[], none, 0, 0⟩,
    by decide +kernel⟩

end GreedyFeasible

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "WF-DEF-1", decl := ``WF_DEF_1, stmt? := ``WF_DEF_1_stmt, status := .proved,
    source := "core/water_filling.py:1-10, 18-48",
    note := "ValidTierTable predicate and proof that the default tier table satisfies all preconditions and monotone delta-c." },
  { id := "WF-SOFT-1", decl := ``WF_SOFT_1, stmt? := ``WF_SOFT_1_stmt,
    nonvacuous? := ``WF_SOFT_1_nonvacuous, status := .proved,
    source := "core/water_filling.py:51-65, 129-170",
    note := "Gibbs variational principle (softmax minimizes -<p,a> + eps KL(p||u)) and antitonicity of softCost in lambda." },
  { id := "WF-SOFT-2", decl := ``WF_SOFT_2, stmt? := ``WF_SOFT_2_stmt, status := .refuted,
    source := "core/water_filling.py:24-25, 140-170",
    note := "Softmax never becomes one-hot, so softCost(lam_max) > n*c3 and budgets B in (n*c3, softCost(lam_max)) are violated." },
  { id := "WF-GREEDY-2", decl := ``WF_GREEDY_2, stmt? := ``WF_GREEDY_2_stmt, status := .refuted,
    source := "core/water_filling.py:3, 20, 85",
    note := "Counterexample scores=[1, 0.5], B=17/64: greedy gives [2,2] (util 0.75) while [1,3] is feasible with util 0.95." },
  { id := "UNT-WF-KKT", decl := ``UNT_WF_KKT, stmt? := ``UNT_WF_KKT_stmt, status := .refuted,
    source := "core/water_filling.py:78, 85, 172-221",
    note := "Refutes exact KKT optimality on the default tier table using scores=[1, 0.5], B=17/64." },
  { id := "WF-GREEDY-3", decl := ``WF_GREEDY_3, stmt? := ``WF_GREEDY_3_stmt,
    nonvacuous? := ``WF_GREEDY_3_nonvacuous, status := .proved,
    source := "core/water_filling.py:25, 105-115, 198-209",
    note := "Under monotone delta-c (c2-c3 <= c1-c2 <= c0-c1) and n*c3 <= B, greedy satisfies alloc.cost <= B + 3n*tol12." },
  { id := "WF-GREEDY-3", role := "refute", decl := ``WF_GREEDY_3_refute,
    stmt? := ``WF_GREEDY_3_refute_stmt, status := .refuted,
    source := "core/water_filling.py:25, 105-115, 198-209",
    note := "Counterexample without monotone delta-c: c=(1, 0.5, 0.45, 0.1), g=(1, 0.95, 0.9, 0), scores=[1], B=0.2 gives cost 0.5 > 0.2." }
]

end Lux.Spec.WaterFilling

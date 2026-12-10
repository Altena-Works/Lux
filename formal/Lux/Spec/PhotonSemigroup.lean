import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Lux.Spec.Basic
import Lux.Registry.Types

/-!
# PhotonSemigroup Tier-3 real-number specifications (`Lux.Spec.PhotonSemigroup`)

Real-number theorems (Tier 3) and non-claim boundary for `torch_core/photon_semigroup_kv.py` (v0.9):
- `V09-SG-13`: Chan's parallel variance monoid associativity, commutativity, variance nonnegativity,
  and `build (xs ++ ys) = (build xs).merge (build ys)`.
- `V09-SG-14`: `dual_slot` fold-back mean, variance, and value mass conservation `(C - 1) + 1 = C`.
- `V09-SG-15`: 2nd-order cumulant `cum2 ≥ 0` and clipped logit bounds
  `ell_jensen ≤ ell_cumulant ≤ ell_jensen + c_max`.
- `V09-SG-16` (gate-named `causal_noninterference`): exact masked attention depends only on visible
  entries, and tiled online softmax equals one-shot masked softmax.
- `V09-SG-17`: non-claim boundary for Bessel-I0 / 2nd-order cumulant approximation accuracy.
-/

namespace Lux.Spec.PhotonSemigroup

open Finset

/-! ## V09-SG-13: Chan parallel variance monoid -/

/-- Real-valued block summary `S = (n, μ, σ², v̄, k_min, k_max)`. -/
structure Summ (d : ℕ) where
  n : ℝ
  μ : Fin d → ℝ
  σ2 : Fin d → ℝ
  v : Fin d → ℝ
  kmin : Fin d → ℝ
  kmax : Fin d → ℝ

/-- Chan's parallel composition of two block summaries. -/
noncomputable def Summ.merge {d : ℕ} (a b : Summ d) : Summ d :=
  let nP := a.n + b.n
  let wa := a.n / nP
  let wb := b.n / nP
  let μP := fun j => wa * a.μ j + wb * b.μ j
  { n := nP
    μ := μP
    σ2 := fun j => wa * (a.σ2 j + (a.μ j - μP j) ^ 2) + wb * (b.σ2 j + (b.μ j - μP j) ^ 2)
    v := fun j => wa * a.v j + wb * b.v j
    kmin := fun j => min (a.kmin j) (b.kmin j)
    kmax := fun j => max (a.kmax j) (b.kmax j) }

theorem merge_comm {d : ℕ} (a b : Summ d) : a.merge b = b.merge a := by
  simp only [Summ.merge]
  have hn : a.n + b.n = b.n + a.n := add_comm a.n b.n
  have hμ : (fun j => a.n / (a.n + b.n) * a.μ j + b.n / (a.n + b.n) * b.μ j) =
      (fun j => b.n / (b.n + a.n) * b.μ j + a.n / (b.n + a.n) * a.μ j) := by
    funext j; rw [hn]; ring
  have hσ : (fun j =>
      a.n / (a.n + b.n) * (a.σ2 j + (a.μ j - (a.n / (a.n + b.n) * a.μ j + b.n / (a.n + b.n) * b.μ j)) ^ 2) +
      b.n / (a.n + b.n) * (b.σ2 j + (b.μ j - (a.n / (a.n + b.n) * a.μ j + b.n / (a.n + b.n) * b.μ j)) ^ 2)) =
    (fun j =>
      b.n / (b.n + a.n) * (b.σ2 j + (b.μ j - (b.n / (b.n + a.n) * b.μ j + a.n / (b.n + a.n) * a.μ j)) ^ 2) +
      a.n / (b.n + a.n) * (a.σ2 j + (a.μ j - (b.n / (b.n + a.n) * b.μ j + a.n / (b.n + a.n) * a.μ j)) ^ 2)) := by
    funext j; rw [hn]; ring
  have hv : (fun j => a.n / (a.n + b.n) * a.v j + b.n / (a.n + b.n) * b.v j) =
      (fun j => b.n / (b.n + a.n) * b.v j + a.n / (b.n + a.n) * a.v j) := by
    funext j; rw [hn]; ring
  have hkmin : (fun j => min (a.kmin j) (b.kmin j)) = (fun j => min (b.kmin j) (a.kmin j)) := by
    funext j; exact min_comm _ _
  have hkmax : (fun j => max (a.kmax j) (b.kmax j)) = (fun j => max (b.kmax j) (a.kmax j)) := by
    funext j; exact max_comm _ _
  exact congrArg₂ (fun n' μ' => Summ.mk n' μ' _ _ _ _) hn hμ |>.trans (by
    simp only [hσ, hv, hkmin, hkmax])

theorem merge_assoc {d : ℕ} (a b c : Summ d) (ha : 0 < a.n) (hb : 0 < b.n) (hc : 0 < c.n) :
    (a.merge b).merge c = a.merge (b.merge c) := by
  have hab : a.n + b.n ≠ 0 := by linarith
  have hbc : b.n + c.n ≠ 0 := by linarith
  have habc1 : a.n + b.n + c.n ≠ 0 := by linarith
  have habc2 : a.n + (b.n + c.n) ≠ 0 := by linarith
  cases a; cases b; cases c
  simp only [Summ.merge, Summ.mk.injEq]
  refine ⟨add_assoc _ _ _, ?_, ?_, ?_, ?_, ?_⟩
  · funext j; field_simp; ring
  · funext j; field_simp; ring
  · funext j; field_simp; ring
  · funext j; exact min_assoc _ _ _
  · funext j; exact max_assoc _ _ _

theorem merge_σ2_nonneg {d : ℕ} (a b : Summ d) (ha : 0 < a.n) (hb : 0 < b.n)
    (hσa : ∀ j, 0 ≤ a.σ2 j) (hσb : ∀ j, 0 ≤ b.σ2 j) (j : Fin d) :
    0 ≤ (a.merge b).σ2 j := by
  simp only [Summ.merge]
  have hab : 0 < a.n + b.n := by linarith
  apply add_nonneg
  · exact mul_nonneg (div_nonneg ha.le hab.le) (add_nonneg (hσa j) (sq_nonneg _))
  · exact mul_nonneg (div_nonneg hb.le hab.le) (add_nonneg (hσb j) (sq_nonneg _))

/-- Minimum of a list of reals (`0` on empty list). -/
noncomputable def listMin : List ℝ → ℝ
  | [] => 0
  | [x] => x
  | x :: y :: rest => min x (listMin (y :: rest))

/-- Maximum of a list of reals (`0` on empty list). -/
noncomputable def listMax : List ℝ → ℝ
  | [] => 0
  | [x] => x
  | x :: y :: rest => max x (listMax (y :: rest))

theorem listMin_append (xs ys : List ℝ) (hx : xs ≠ []) (hy : ys ≠ []) :
    listMin (xs ++ ys) = min (listMin xs) (listMin ys) := by
  induction xs with
  | nil => exact absurd rfl hx
  | cons x rest ih =>
    cases rest with
    | nil =>
      cases ys with
      | nil => exact absurd rfl hy
      | cons y ys' => simp [listMin]
    | cons x' rest' =>
      have hne : x' :: rest' ≠ [] := List.cons_ne_nil _ _
      have hih := ih hne
      simp only [List.cons_append] at hih ⊢
      simp only [listMin]
      rw [hih, min_assoc]

theorem listMax_append (xs ys : List ℝ) (hx : xs ≠ []) (hy : ys ≠ []) :
    listMax (xs ++ ys) = max (listMax xs) (listMax ys) := by
  induction xs with
  | nil => exact absurd rfl hx
  | cons x rest ih =>
    cases rest with
    | nil =>
      cases ys with
      | nil => exact absurd rfl hy
      | cons y ys' => simp [listMax]
    | cons x' rest' =>
      have hne : x' :: rest' ≠ [] := List.cons_ne_nil _ _
      have hih := ih hne
      simp only [List.cons_append] at hih ⊢
      simp only [listMax]
      rw [hih, max_assoc]

/-- Build a summary from a list of `(key, value)` token pairs. -/
noncomputable def build {d : ℕ} (xs : List ((Fin d → ℝ) × (Fin d → ℝ))) : Summ d :=
  let n : ℝ := xs.length
  let μ : Fin d → ℝ := fun j => (xs.map (fun p => p.1 j)).sum / n
  { n := n
    μ := μ
    σ2 := fun j => (xs.map (fun p => (p.1 j - μ j) ^ 2)).sum / n
    v := fun j => (xs.map (fun p => p.2 j)).sum / n
    kmin := fun j => listMin (xs.map (fun p => p.1 j))
    kmax := fun j => listMax (xs.map (fun p => p.1 j)) }

private theorem sum_sq_shift (xs : List ℝ) (μ μP : ℝ)
    (hμ : xs.sum = (xs.length : ℝ) * μ) :
    (xs.map (fun x => (x - μP) ^ 2)).sum =
      (xs.map (fun x => (x - μ) ^ 2)).sum + (xs.length : ℝ) * (μ - μP) ^ 2 := by
  have hlin : ∀ (l : List ℝ),
      (l.map (fun x => (x - μP) ^ 2)).sum =
        (l.map (fun x => (x - μ) ^ 2)).sum +
          2 * (μ - μP) * (l.sum - (l.length : ℝ) * μ) +
          (l.length : ℝ) * (μ - μP) ^ 2 := by
    intro l
    induction l with
    | nil => simp
    | cons x rest ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
      rw [ih]; ring
  rw [hlin xs, hμ]; ring

theorem build_append {d : ℕ} (xs ys : List ((Fin d → ℝ) × (Fin d → ℝ)))
    (hx : xs ≠ []) (hy : ys ≠ []) :
    build (xs ++ ys) = (build xs).merge (build ys) := by
  have hnx : (0 : ℝ) < xs.length := Nat.cast_pos.mpr (List.length_pos_of_ne_nil hx)
  have hny : (0 : ℝ) < ys.length := Nat.cast_pos.mpr (List.length_pos_of_ne_nil hy)
  have hnx0 : (xs.length : ℝ) ≠ 0 := hnx.ne'
  have hny0 : (ys.length : ℝ) ≠ 0 := hny.ne'
  have hnxy0 : (xs.length : ℝ) + (ys.length : ℝ) ≠ 0 := by linarith
  simp only [build, Summ.merge, List.length_append, Nat.cast_add, Summ.mk.injEq, true_and]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · funext j
    simp only [List.map_append, List.sum_append]
    field_simp
  · funext j
    set μx := (xs.map (fun p => p.1 j)).sum / (xs.length : ℝ)
    set μy := (ys.map (fun p => p.1 j)).sum / (ys.length : ℝ)
    set μP := ((xs ++ ys).map (fun p => p.1 j)).sum / ((xs.length : ℝ) + (ys.length : ℝ))
    have hμP : μP = (xs.length : ℝ) / ((xs.length : ℝ) + (ys.length : ℝ)) * μx +
        (ys.length : ℝ) / ((xs.length : ℝ) + (ys.length : ℝ)) * μy := by
      simp only [μP, μx, μy, List.map_append, List.sum_append]
      field_simp
    have hsumx : (xs.map (fun p => p.1 j)).sum = ((xs.map (fun p => p.1 j)).length : ℝ) * μx := by
      simp only [List.length_map, μx]; field_simp
    have hsumy : (ys.map (fun p => p.1 j)).sum = ((ys.map (fun p => p.1 j)).length : ℝ) * μy := by
      simp only [List.length_map, μy]; field_simp
    have hxs_sq := sum_sq_shift (xs.map (fun p => p.1 j)) μx μP hsumx
    have hys_sq := sum_sq_shift (ys.map (fun p => p.1 j)) μy μP hsumy
    simp only [List.map_map, Function.comp_def, List.length_map] at hxs_sq hys_sq
    rw [List.map_append, List.sum_append, hxs_sq, hys_sq, ← hμP]
    field_simp
  · funext j
    simp only [List.map_append, List.sum_append]
    field_simp
  · funext j
    rw [List.map_append]
    exact listMin_append _ _ (by simp [hx]) (by simp [hy])
  · funext j
    rw [List.map_append]
    exact listMax_append _ _ (by simp [hx]) (by simp [hy])

def V09_SG_13_stmt : Prop :=
  (∀ (d : ℕ) (a b : Summ d), a.merge b = b.merge a) ∧
  (∀ (d : ℕ) (a b c : Summ d), 0 < a.n → 0 < b.n → 0 < c.n →
    (a.merge b).merge c = a.merge (b.merge c)) ∧
  (∀ (d : ℕ) (a b : Summ d), 0 < a.n → 0 < b.n → (∀ j, 0 ≤ a.σ2 j) → (∀ j, 0 ≤ b.σ2 j) →
    ∀ j, 0 ≤ (a.merge b).σ2 j) ∧
  (∀ (d : ℕ) (xs ys : List ((Fin d → ℝ) × (Fin d → ℝ))), xs ≠ [] → ys ≠ [] →
    build (xs ++ ys) = (build xs).merge (build ys))

theorem V09_SG_13 : V09_SG_13_stmt :=
  ⟨fun _ a b => merge_comm a b,
   fun _ a b c ha hb hc => merge_assoc a b c ha hb hc,
   fun _ a b ha hb hσa hσb j => merge_σ2_nonneg a b ha hb hσa hσb j,
   fun _ xs ys hx hy => build_append xs ys hx hy⟩

/-! ## V09-SG-14: dual_slot fold-back mean / variance mass conservation -/

/-- Full-block mean over `C` tokens (per coordinate). -/
noncomputable def fullMean {C : ℕ} (k : Fin C → ℝ) : ℝ :=
  (∑ i : Fin C, k i) / (C : ℝ)

/-- Full-block population variance over `C` tokens (per coordinate). -/
noncomputable def fullVar {C : ℕ} (k : Fin C → ℝ) : ℝ :=
  (∑ i : Fin C, (k i - fullMean k) ^ 2) / (C : ℝ)

/-- Residual mean over the `C - 1` non-peak tokens. -/
noncomputable def resMean {C : ℕ} (k : Fin C → ℝ) (p : Fin C) : ℝ :=
  ((∑ i : Fin C, k i) - k p) / ((C : ℝ) - 1)

/-- Residual variance over the `C - 1` non-peak tokens. -/
noncomputable def resVar {C : ℕ} (k : Fin C → ℝ) (p : Fin C) : ℝ :=
  ((∑ i : Fin C, (k i - resMean k p) ^ 2) - (k p - resMean k p) ^ 2) / ((C : ℝ) - 1)

theorem foldback_mean {C : ℕ} (k : Fin C → ℝ) (p : Fin C) (hC : 2 ≤ C) :
    (((C : ℝ) - 1) * resMean k p + k p) / (C : ℝ) = fullMean k := by
  have hC1 : (C : ℝ) - 1 ≠ 0 := by
    have : (2 : ℝ) ≤ (C : ℝ) := by exact_mod_cast hC
    linarith
  have hC0 : (C : ℝ) ≠ 0 := by
    have : (2 : ℝ) ≤ (C : ℝ) := by exact_mod_cast hC
    linarith
  simp only [resMean, fullMean]
  field_simp
  ring

theorem foldback_var {C : ℕ} (k : Fin C → ℝ) (p : Fin C) (hC : 2 ≤ C) :
    (((C : ℝ) - 1) * (resVar k p + (resMean k p - fullMean k) ^ 2) + (k p - fullMean k) ^ 2) /
      (C : ℝ) = fullVar k := by
  have hC_ge : (2 : ℝ) ≤ (C : ℝ) := by exact_mod_cast hC
  have hC1 : (C : ℝ) - 1 ≠ 0 := by linarith
  have hC0 : (C : ℝ) ≠ 0 := by linarith
  set μ := fullMean k
  set μr := resMean k p
  have hsum_k : ∑ i : Fin C, k i = (C : ℝ) * μ := by
    simp only [μ, fullMean]; field_simp
  have hkp : k p = (C : ℝ) * μ - ((C : ℝ) - 1) * μr := by
    have h1 : ((C : ℝ) - 1) * μr = (∑ i : Fin C, k i) - k p := by
      simp only [μr, resMean]; field_simp
    linarith
  have hexpand : ∑ i : Fin C, (k i - μr) ^ 2 =
      (∑ i : Fin C, (k i - μ) ^ 2) + (C : ℝ) * (μ - μr) ^ 2 := by
    have hpt : ∀ i : Fin C, (k i - μr) ^ 2 =
        (k i - μ) ^ 2 + 2 * (μ - μr) * (k i - μ) + (μ - μr) ^ 2 := fun i => by ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hsum_k]
    ring
  simp only [fullVar, resVar]
  change (((C : ℝ) - 1) * (((∑ i : Fin C, (k i - μr) ^ 2) - (k p - μr) ^ 2) / ((C : ℝ) - 1) +
      (μr - μ) ^ 2) + (k p - μ) ^ 2) / (C : ℝ) = (∑ i : Fin C, (k i - μ) ^ 2) / (C : ℝ)
  rw [hexpand, hkp]
  field_simp
  ring

def V09_SG_14_stmt : Prop :=
  (∀ (C : ℕ) (k : Fin C → ℝ) (p : Fin C), 2 ≤ C →
    (((C : ℝ) - 1) * resMean k p + k p) / (C : ℝ) = fullMean k) ∧
  (∀ (C : ℕ) (k : Fin C → ℝ) (p : Fin C), 2 ≤ C →
    (((C : ℝ) - 1) * (resVar k p + (resMean k p - fullMean k) ^ 2) + (k p - fullMean k) ^ 2) /
      (C : ℝ) = fullVar k)

theorem V09_SG_14 : V09_SG_14_stmt :=
  ⟨fun _ k p hC => foldback_mean k p hC,
   fun _ k p hC => foldback_var k p hC⟩

/-! ## V09-SG-15: 2nd-order cumulant nonnegativity and clipped logit bounds -/

/-- Second-order cumulant correction `(1 / (2d)) * ∑_j q_j² σ²_j`. -/
noncomputable def cum2 {d : ℕ} (q σ2 : Fin d → ℝ) : ℝ :=
  (1 / (2 * (d : ℝ))) * ∑ j : Fin d, q j ^ 2 * σ2 j

/-- Clipped cumulant logit `ℓ_jensen + clip(cum2, 0, c_max)`. -/
noncomputable def ellCumulant (ellJ cum2Val cmax : ℝ) : ℝ :=
  ellJ + max 0 (min cum2Val cmax)

theorem cum2_nonneg {d : ℕ} (q σ2 : Fin d → ℝ) (h : ∀ j : Fin d, 0 ≤ σ2 j) :
    0 ≤ cum2 q σ2 := by
  unfold cum2
  apply mul_nonneg
  · apply div_nonneg zero_le_one
    exact mul_nonneg (by norm_num) (Nat.cast_nonneg d)
  · exact Finset.sum_nonneg fun j _ => mul_nonneg (sq_nonneg (q j)) (h j)

theorem ell_bounds (ellJ cum2Val cmax : ℝ) (hc : 0 ≤ cmax) :
    ellJ ≤ ellCumulant ellJ cum2Val cmax ∧ ellCumulant ellJ cum2Val cmax ≤ ellJ + cmax := by
  unfold ellCumulant
  constructor
  · linarith [le_max_left (0 : ℝ) (min cum2Val cmax)]
  · have hle : max (0 : ℝ) (min cum2Val cmax) ≤ cmax := max_le hc (min_le_right cum2Val cmax)
    linarith

def V09_SG_15_stmt : Prop :=
  (∀ (d : ℕ) (q σ2 : Fin d → ℝ), (∀ j : Fin d, 0 ≤ σ2 j) → 0 ≤ cum2 q σ2) ∧
  (∀ (ellJ cum2Val cmax : ℝ), 0 ≤ cmax →
    ellJ ≤ ellCumulant ellJ cum2Val cmax ∧ ellCumulant ellJ cum2Val cmax ≤ ellJ + cmax)

theorem V09_SG_15 : V09_SG_15_stmt :=
  ⟨fun _ q σ2 h => cum2_nonneg q σ2 h, ell_bounds⟩

/-! ## V09-SG-16: causal_noninterference (gate-named) and tiled online softmax equivalence -/

/-- Exact masked attention over `n` entries in `ℝ`: hidden entries (`vis j = false`) get weight 0. -/
noncomputable def maskedAttn {n d : ℕ} (vis : Fin n → Bool) (s : Fin n → ℝ)
    (V : Fin n → Fin d → ℝ) : Fin d → ℝ :=
  let Z := ∑ j : Fin n, if vis j then Real.exp (s j) else 0
  fun k => (∑ j : Fin n, if vis j then Real.exp (s j) * V j k else 0) / Z

/-- Gate-named theorem `causal_noninterference`: changing scores or values of hidden entries
leaves the exact masked attention output unchanged. -/
theorem causal_noninterference {n d : ℕ} (vis : Fin n → Bool)
    (s s' : Fin n → ℝ) (V V' : Fin n → Fin d → ℝ)
    (h : ∀ j : Fin n, vis j = true → s j = s' j ∧ V j = V' j) :
    maskedAttn vis s V = maskedAttn vis s' V' := by
  funext k
  simp only [maskedAttn]
  have hZ : (∑ j : Fin n, if vis j = true then Real.exp (s j) else 0) =
      ∑ j : Fin n, if vis j = true then Real.exp (s' j) else 0 := by
    apply Finset.sum_congr rfl
    intro j _
    split_ifs with hv
    · rw [(h j hv).1]
    · rfl
  have hN : (∑ j : Fin n, if vis j = true then Real.exp (s j) * V j k else 0) =
      ∑ j : Fin n, if vis j = true then Real.exp (s' j) * V' j k else 0 := by
    apply Finset.sum_congr rfl
    intro j _
    split_ifs with hv
    · rw [(h j hv).1, (h j hv).2]
    · rfl
  rw [hZ, hN]

/-- A segment of `(visible, score, value)` entries for tiled online softmax. -/
abbrev Seg (d : ℕ) := List (Bool × ℝ × (Fin d → ℝ))

/-- One-shot masked attention over a list of `(visible, score, value)` entries. -/
noncomputable def maskedAttnList {d : ℕ} (entries : Seg d) : Fin d → ℝ :=
  let vis := entries.filter (·.1)
  let Z := (vis.map (fun e => Real.exp e.2.1)).sum
  fun k => ((vis.map (fun e => Real.exp e.2.1 * e.2.2 k)).sum) / Z

/-- Running state of tiled online softmax. -/
inductive OnlineState (d : ℕ) where
  | empty
  | active (m l : ℝ) (acc : Fin d → ℝ)

/-- Output extracted from an `OnlineState`. -/
noncomputable def OnlineState.out {d : ℕ} : OnlineState d → (Fin d → ℝ)
  | .empty => fun _ => 0
  | .active _ l acc => fun k => acc k / l

/-- Tiled online softmax update for one segment, using `α = exp(m_prev - m_new)` and
`β = exp(m_seg - m_new)`. -/
noncomputable def onlineStep {d : ℕ} (st : OnlineState d) (seg : Seg d) : OnlineState d :=
  let vis := seg.filter (·.1)
  match vis with
  | [] => st
  | _ :: _ =>
    let mSeg := listMax (vis.map (fun e => e.2.1))
    let lSeg := (vis.map (fun e => Real.exp (e.2.1 - mSeg))).sum
    let accSeg := fun k => (vis.map (fun e => Real.exp (e.2.1 - mSeg) * e.2.2 k)).sum
    match st with
    | .empty => .active mSeg lSeg accSeg
    | .active m l acc =>
      let mNew := max m mSeg
      let α := Real.exp (m - mNew)
      let β := Real.exp (mSeg - mNew)
      .active mNew (α * l + β * lSeg) (fun k => α * acc k + β * accSeg k)

private def OnlineInv {d : ℕ} (entries : Seg d) : OnlineState d → Prop
  | .empty => entries.filter (·.1) = []
  | .active m l acc =>
      entries.filter (·.1) ≠ [] ∧
      l * Real.exp m = ((entries.filter (·.1)).map (fun e => Real.exp e.2.1)).sum ∧
      ∀ k : Fin d, acc k * Real.exp m =
        ((entries.filter (·.1)).map (fun e => Real.exp e.2.1 * e.2.2 k)).sum

private theorem sum_exp_sub_mul_exp {d : ℕ} (l : Seg d) (m : ℝ) :
    (l.map (fun e => Real.exp (e.2.1 - m))).sum * Real.exp m =
      (l.map (fun e => Real.exp e.2.1)).sum := by
  induction l with
  | nil => simp
  | cons e rest ih =>
    simp only [List.map_cons, List.sum_cons, add_mul, ← Real.exp_add, sub_add_cancel]
    rw [ih]

private theorem sum_exp_sub_val_mul_exp {d : ℕ} (l : Seg d) (m : ℝ) (k : Fin d) :
    (l.map (fun e => Real.exp (e.2.1 - m) * e.2.2 k)).sum * Real.exp m =
      (l.map (fun e => Real.exp e.2.1 * e.2.2 k)).sum := by
  induction l with
  | nil => simp
  | cons e rest ih =>
    simp only [List.map_cons, List.sum_cons, add_mul]
    have h1 : Real.exp (e.2.1 - m) * e.2.2 k * Real.exp m = Real.exp e.2.1 * e.2.2 k := by
      rw [mul_right_comm, ← Real.exp_add, sub_add_cancel]
    rw [h1, ih]

private theorem onlineStep_inv {d : ℕ} (entries seg : Seg d) (st : OnlineState d)
    (h : OnlineInv entries st) :
    OnlineInv (entries ++ seg) (onlineStep st seg) := by
  unfold onlineStep
  cases hvis : seg.filter (·.1) with
  | nil =>
    cases st with
    | empty =>
      simp only [OnlineInv] at h ⊢
      simp only [List.filter_append, h, hvis, List.append_nil]
    | active m l acc =>
      obtain ⟨hne, hl, hacc⟩ := h
      refine ⟨?_, ?_, ?_⟩
      · simp [List.filter_append, hvis, hne]
      · simp [List.filter_append, hvis, hl]
      · intro k; simp [List.filter_append, hvis, hacc k]
  | cons e rest =>
    set vis := e :: rest
    set mSeg := listMax (vis.map (fun e => e.2.1))
    set lSeg := (vis.map (fun e => Real.exp (e.2.1 - mSeg))).sum
    set accSeg := fun k => (vis.map (fun e => Real.exp (e.2.1 - mSeg) * e.2.2 k)).sum
    have hlSeg : lSeg * Real.exp mSeg = (vis.map (fun e => Real.exp e.2.1)).sum :=
      sum_exp_sub_mul_exp vis mSeg
    have haccSeg : ∀ k, accSeg k * Real.exp mSeg =
        (vis.map (fun e => Real.exp e.2.1 * e.2.2 k)).sum :=
      fun k => sum_exp_sub_val_mul_exp vis mSeg k
    cases st with
    | empty =>
      simp only [OnlineInv] at h
      refine ⟨?_, ?_, ?_⟩
      · simp [List.filter_append, h, hvis]
      · simp only [List.filter_append, h, hvis, List.nil_append]
        exact hlSeg
      · intro k
        simp only [List.filter_append, h, hvis, List.nil_append]
        exact haccSeg k
    | active m l acc =>
      obtain ⟨hne, hl, hacc⟩ := h
      set mNew := max m mSeg
      refine ⟨?_, ?_, ?_⟩
      · simp [List.filter_append, hvis]
      · simp only [List.filter_append, hvis, List.map_append, List.sum_append]
        have h1 : Real.exp (m - mNew) * l * Real.exp mNew = l * Real.exp m := by
          rw [mul_right_comm, ← Real.exp_add, sub_add_cancel, mul_comm]
        have h2 : Real.exp (mSeg - mNew) * lSeg * Real.exp mNew = lSeg * Real.exp mSeg := by
          rw [mul_right_comm, ← Real.exp_add, sub_add_cancel, mul_comm]
        rw [add_mul, h1, h2, hl, hlSeg]
      · intro k
        simp only [List.filter_append, hvis, List.map_append, List.sum_append]
        have h1 : Real.exp (m - mNew) * acc k * Real.exp mNew = acc k * Real.exp m := by
          rw [mul_right_comm, ← Real.exp_add, sub_add_cancel, mul_comm]
        have h2 : Real.exp (mSeg - mNew) * accSeg k * Real.exp mNew = accSeg k * Real.exp mSeg := by
          rw [mul_right_comm, ← Real.exp_add, sub_add_cancel, mul_comm]
        rw [add_mul, h1, h2, hacc k, haccSeg k]

private theorem foldl_onlineStep_inv {d : ℕ} (segs : List (Seg d)) (entries : Seg d)
    (st : OnlineState d) (h : OnlineInv entries st) :
    OnlineInv (entries ++ segs.flatten) (segs.foldl onlineStep st) := by
  induction segs generalizing entries st with
  | nil => simpa using h
  | cons seg rest ih =>
    simp only [List.foldl_cons, List.flatten_cons, ← List.append_assoc]
    exact ih (entries ++ seg) (onlineStep st seg) (onlineStep_inv entries seg st h)

/-- Tiled online softmax equals one-shot masked softmax over the concatenated segments. -/
theorem online_eq_oneshot {d : ℕ} (segs : List (Seg d)) :
    (segs.foldl onlineStep .empty).out = maskedAttnList segs.flatten := by
  have hinv := foldl_onlineStep_inv segs [] .empty rfl
  simp only [List.nil_append] at hinv
  cases hst : segs.foldl onlineStep .empty with
  | empty =>
    rw [hst] at hinv
    simp only [OnlineInv] at hinv
    funext k
    simp [OnlineState.out, maskedAttnList, hinv]
  | active m l acc =>
    rw [hst] at hinv
    obtain ⟨_, hl, hacc⟩ := hinv
    funext k
    simp only [OnlineState.out, maskedAttnList]
    have hexp : Real.exp m ≠ 0 := (Real.exp_pos m).ne'
    rw [← hl, ← hacc k, mul_div_mul_right _ _ hexp]

def V09_SG_16_stmt : Prop :=
  (∀ (n d : ℕ) (vis : Fin n → Bool) (s s' : Fin n → ℝ) (V V' : Fin n → Fin d → ℝ),
    (∀ j : Fin n, vis j = true → s j = s' j ∧ V j = V' j) →
    maskedAttn vis s V = maskedAttn vis s' V') ∧
  (∀ (d : ℕ) (segs : List (Seg d)),
    (segs.foldl onlineStep .empty).out = maskedAttnList segs.flatten)

theorem V09_SG_16 : V09_SG_16_stmt :=
  ⟨fun _ _ vis s s' V V' h => causal_noninterference vis s s' V V' h,
   fun _ segs => online_eq_oneshot segs⟩

/-! ## V09-SG-17: empirical non-claim boundary -/

/-- Non-claim boundary (spec §1.2): accuracy of the 2nd-order cumulant / Bessel-I0
approximation `log I_0(r) ≈ r²/4` and Jensen-sag removal is empirical, not proved in Lean. -/
def V09_SG_17_boundary : String :=
  "Non-claim (spec §1.2): Lean does not prove the approximation quality of the 2nd-order \
   cumulant / Bessel-I0 correction log I_0(r) ≈ r²/4 to log Σ exp(q·k_j/√d). Covered \
   empirically by Tier 3 vectors and differential tests."

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "V09-SG-13", decl := ``V09_SG_13, stmt? := ``V09_SG_13_stmt, status := .proved,
    source := "torch_core/photon_semigroup_kv.py:5-13, 99-101, 147-228",
    note := "Chan parallel variance monoid: commutativity, associativity, variance nonnegativity, \
      and build (xs ++ ys) = (build xs).merge (build ys) in ℝ." },
  { id := "V09-SG-14", decl := ``V09_SG_14, stmt? := ``V09_SG_14_stmt, status := .proved,
    source := "torch_core/photon_semigroup_kv.py:113-144, 165-183",
    note := "dual_slot fold-back mean and variance mass conservation ((C - 1) + 1 = C) in ℝ." },
  { id := "V09-SG-15", decl := ``V09_SG_15, stmt? := ``V09_SG_15_stmt, status := .proved,
    source := "torch_core/photon_semigroup_kv.py:15-18, 252-254, 678-684",
    note := "2nd-order cumulant cum2 ≥ 0 for σ² ≥ 0 and ell_jensen ≤ ell_cumulant ≤ ell_jensen + c_max." },
  { id := "V09-SG-16", decl := ``V09_SG_16, stmt? := ``V09_SG_16_stmt, status := .proved,
    source := "torch_core/photon_semigroup_kv.py:567-603, 605-702",
    note := "Gate-named causal_noninterference: exact masked attention depends only on visible \
      entries, and tiled online softmax equals one-shot masked softmax in ℝ." },
  { id := "V09-SG-17", decl := ``V09_SG_17_boundary, status := .recorded,
    source := "torch_core/photon_semigroup_kv.py:15-18, 232-239, 678-684",
    note := "Non-claim (spec §1.2): Bessel-I0 / 2nd-order cumulant approximation accuracy is \
      empirical (Tier 3 vectors and differential tests)." }
]

end Lux.Spec.PhotonSemigroup

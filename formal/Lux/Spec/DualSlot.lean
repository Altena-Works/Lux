import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Lux.Spec.Basic
import Lux.Registry.Types

/-!
# Dual-Slot Convex Split (`Lux.Spec.DualSlot`)

Formalizes `src/photon_r/core/dual_slot.py`:
- `DS-DEF-1`: `dualSlot` definition and proof that all clips are inactive over `ℝ`.
- `DS-INV-1`: exact arithmetic invariants (`α_i ∈ [0, 1]`, `m1 + m2 = C`, `m1, m2 ∈ [1, C - 1]`,
  `IsProb p1`, `IsProb p2`, `p2 = α / m2`).
- `DS-HARD-1`: `hardPeakWeights` using first-max `argmaxFin` (exact exec-spec on `ℚ`).
- `DS-JENSEN-1`: Zero-Breaker as Jensen's inequality (`m1 exp(s1) + m2 exp(s2) ≤ ∑ exp(s_i)`).
-/

namespace Lux.Spec.DualSlot

open Finset Lux.Spec

/-! ## Dual-Slot weights (`DS-DEF-1`, `DS-INV-1`) -/

/-- Dual-slot weights for a block of `C` tokens. -/
structure DualSlotWeights (C : ℕ) where
  p1 : Fin C → ℝ
  p2 : Fin C → ℝ
  α : Fin C → ℝ
  m1 : ℝ
  m2 : ℝ

/-- `compute_dual_slot_weights(x, τ)` for `C = n + 2 ≥ 2` over `ℝ`.
The `1e-15` denominator floor in fp64 is redundant over `ℝ` since `π_max ≥ 1 / C > 0`. -/
noncomputable def dualSlot {n : ℕ} (x : Fin (n + 2) → ℝ) (τ : ℝ) : DualSlotWeights (n + 2) :=
  let π := softmax (fun i => x i / τ)
  let πMax := Finset.univ.sup' Finset.univ_nonempty π
  let m2Raw := max 1 (min ((n + 1 : ℕ) : ℝ) (1 / πMax))
  let α := fun i => max 0 (min 1 (m2Raw * π i))
  let m2' := ∑ i, α i
  let m1' := ∑ i, (1 - α i)
  { p1 := fun i => (1 - α i) / m1'
    p2 := π
    α := α
    m1 := m1'
    m2 := m2' }

private theorem softmax_sup_bounds {n : ℕ} (z : Fin (n + 2) → ℝ) :
    (0 : ℝ) < Finset.univ.sup' Finset.univ_nonempty (softmax z) ∧
      Finset.univ.sup' Finset.univ_nonempty (softmax z) ≤ 1 := by
  set π := softmax z
  set πMax := Finset.univ.sup' Finset.univ_nonempty π
  constructor
  · exact lt_of_lt_of_le (softmax_pos z 0) (Finset.le_sup' π (Finset.mem_univ (0 : Fin (n + 2))))
  · rw [Finset.sup'_le_iff]
    intro i _
    have hle : π i ≤ ∑ j, π j :=
      Finset.single_le_sum (fun j _ => (softmax_pos z j).le) (Finset.mem_univ i)
    rwa [sum_softmax] at hle

private theorem m2Raw_eq_min {n : ℕ} (z : Fin (n + 2) → ℝ) :
    let π := softmax z
    let πMax := Finset.univ.sup' Finset.univ_nonempty π
    max (1 : ℝ) (min ((n + 1 : ℕ) : ℝ) (1 / πMax)) = min ((n + 1 : ℕ) : ℝ) (1 / πMax) := by
  intro π πMax
  obtain ⟨hpos, hle1⟩ := softmax_sup_bounds z
  have h1 : (1 : ℝ) ≤ 1 / πMax := (one_le_div hpos).2 hle1
  have hn : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_le_succ (Nat.zero_le n)
  exact max_eq_right (le_min hn h1)

private theorem m2Raw_mul_mem {n : ℕ} (z : Fin (n + 2) → ℝ) (i : Fin (n + 2)) :
    let π := softmax z
    let πMax := Finset.univ.sup' Finset.univ_nonempty π
    let m2Raw := max (1 : ℝ) (min ((n + 1 : ℕ) : ℝ) (1 / πMax))
    0 ≤ m2Raw * π i ∧ m2Raw * π i ≤ 1 := by
  intro π πMax m2Raw
  obtain ⟨hpos, _⟩ := softmax_sup_bounds z
  have hm2_eq : m2Raw = min ((n + 1 : ℕ) : ℝ) (1 / πMax) := m2Raw_eq_min z
  have hm2_pos : 0 ≤ m2Raw := le_trans zero_le_one (le_max_left _ _)
  have hpi_pos : 0 ≤ π i := (softmax_pos z i).le
  refine ⟨mul_nonneg hm2_pos hpi_pos, ?_⟩
  have hm2_le : m2Raw ≤ 1 / πMax := by rw [hm2_eq]; exact min_le_right _ _
  have hpi_le : π i ≤ πMax := Finset.le_sup' π (Finset.mem_univ i)
  calc m2Raw * π i ≤ (1 / πMax) * πMax := mul_le_mul hm2_le hpi_le hpi_pos (div_nonneg zero_le_one hpos.le)
    _ = 1 := one_div_mul_cancel hpos.ne'

private theorem dualSlot_alpha_eq {n : ℕ} (x : Fin (n + 2) → ℝ) (τ : ℝ) (i : Fin (n + 2)) :
    (dualSlot x τ).α i =
      min ((n + 1 : ℕ) : ℝ) (1 / Finset.univ.sup' Finset.univ_nonempty (softmax fun j => x j / τ)) *
        softmax (fun j => x j / τ) i := by
  set z := fun j : Fin (n + 2) => x j / τ
  have hmem := m2Raw_mul_mem z i
  have hraw := m2Raw_eq_min z
  dsimp only [dualSlot]
  rw [min_eq_right hmem.2, max_eq_right hmem.1, hraw]

private theorem dualSlot_m2_eq {n : ℕ} (x : Fin (n + 2) → ℝ) (τ : ℝ) :
    (dualSlot x τ).m2 =
      min ((n + 1 : ℕ) : ℝ) (1 / Finset.univ.sup' Finset.univ_nonempty (softmax fun j => x j / τ)) := by
  change ∑ i, (dualSlot x τ).α i = _
  simp_rw [dualSlot_alpha_eq]
  rw [← Finset.mul_sum, sum_softmax, mul_one]

private theorem dualSlot_m1_eq {n : ℕ} (x : Fin (n + 2) → ℝ) (τ : ℝ) :
    (dualSlot x τ).m1 = ((n + 2 : ℕ) : ℝ) - (dualSlot x τ).m2 := by
  change ∑ i : Fin (n + 2), (1 - (dualSlot x τ).α i) = ((n + 2 : ℕ) : ℝ) - ∑ i, (dualSlot x τ).α i
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]

/-- DS-DEF-1: Over `ℝ`, the clamps in `dualSlot` are inactive: `m2 = min(C - 1, 1 / π_max)`,
`α_i = m2 * π_i`, and `m1 = C - m2`. -/
def DS_DEF_1_stmt : Prop :=
  ∀ (n : ℕ) (x : Fin (n + 2) → ℝ) (τ : ℝ), 0 < τ →
    let w := dualSlot x τ
    let π := softmax (fun j => x j / τ)
    w.m2 = min ((n + 1 : ℕ) : ℝ) (1 / Finset.univ.sup' Finset.univ_nonempty π) ∧
      (∀ i, w.α i = w.m2 * π i) ∧
      w.m1 = ((n + 2 : ℕ) : ℝ) - w.m2

theorem DS_DEF_1 : DS_DEF_1_stmt := by
  intro n x τ _
  refine ⟨dualSlot_m2_eq x τ, fun i => ?_, dualSlot_m1_eq x τ⟩
  rw [dualSlot_alpha_eq, dualSlot_m2_eq]

theorem DS_DEF_1_nonvacuous :
    ∃ (n : ℕ) (_ : Fin (n + 2) → ℝ) (τ : ℝ), 0 < τ :=
  ⟨0, fun _ => 0, 1, zero_lt_one⟩

/-- DS-INV-1: Exact arithmetic invariants of `dualSlot`:
`α_i ∈ [0, 1]`, `m1 + m2 = C`, `m1, m2 ∈ [1, C - 1]`, `p1` and `p2` are probability vectors,
and `p2 i = α i / m2`. -/
def DS_INV_1_stmt : Prop :=
  ∀ (n : ℕ) (x : Fin (n + 2) → ℝ) (τ : ℝ), 0 < τ →
    let w := dualSlot x τ
    (∀ i, 0 ≤ w.α i ∧ w.α i ≤ 1) ∧
      w.m1 + w.m2 = ((n + 2 : ℕ) : ℝ) ∧
      (1 ≤ w.m2 ∧ w.m2 ≤ ((n + 1 : ℕ) : ℝ)) ∧
      (1 ≤ w.m1 ∧ w.m1 ≤ ((n + 1 : ℕ) : ℝ)) ∧
      IsProb w.p1 ∧ IsProb w.p2 ∧
      (∀ i, w.p2 i = w.α i / w.m2)

theorem DS_INV_1 : DS_INV_1_stmt := by
  intro n x τ _
  set z := fun j : Fin (n + 2) => x j / τ
  set π := softmax z
  set w := dualSlot x τ
  have hm2_eq : w.m2 = min ((n + 1 : ℕ) : ℝ) (1 / Finset.univ.sup' Finset.univ_nonempty π) :=
    dualSlot_m2_eq x τ
  have hm1_eq : w.m1 = ((n + 2 : ℕ) : ℝ) - w.m2 := dualSlot_m1_eq x τ
  have hα_mem : ∀ i, 0 ≤ w.α i ∧ w.α i ≤ 1 := fun i => by
    have h := m2Raw_mul_mem z i
    dsimp only at h
    rw [m2Raw_eq_min] at h
    rw [dualSlot_alpha_eq]
    exact h
  obtain ⟨hpos, hle1⟩ := softmax_sup_bounds z
  have hm2_ge1 : 1 ≤ w.m2 := by
    rw [hm2_eq]
    have hn : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_le_succ (Nat.zero_le n)
    exact le_min hn ((one_le_div hpos).2 hle1)
  have hm2_le : w.m2 ≤ ((n + 1 : ℕ) : ℝ) := by rw [hm2_eq]; exact min_le_left _ _
  have hm1_pos : (0 : ℝ) < w.m1 := by
    rw [hm1_eq]
    have : ((n + 1 : ℕ) : ℝ) + 1 = ((n + 2 : ℕ) : ℝ) := by push_cast; ring
    linarith
  have hm1_bounds : 1 ≤ w.m1 ∧ w.m1 ≤ ((n + 1 : ℕ) : ℝ) := by
    rw [hm1_eq]
    have : ((n + 1 : ℕ) : ℝ) + 1 = ((n + 2 : ℕ) : ℝ) := by push_cast; ring
    constructor <;> linarith
  have hp1 : IsProb w.p1 := by
    refine ⟨fun i => div_nonneg (sub_nonneg.2 (hα_mem i).2) hm1_pos.le, ?_⟩
    change ∑ i, (1 - w.α i) / w.m1 = 1
    rw [← Finset.sum_div]
    exact div_self hm1_pos.ne'
  have hp2 : IsProb w.p2 := softmax_isProb z
  refine ⟨hα_mem, by linarith, ⟨hm2_ge1, hm2_le⟩, hm1_bounds, hp1, hp2, fun i => ?_⟩
  have hm2_ne : w.m2 ≠ 0 := (lt_of_lt_of_le zero_lt_one hm2_ge1).ne'
  change π i = w.α i / w.m2
  rw [dualSlot_alpha_eq, ← hm2_eq, mul_div_cancel_left₀ _ hm2_ne]

theorem DS_INV_1_nonvacuous :
    ∃ (n : ℕ) (_ : Fin (n + 2) → ℝ) (τ : ℝ), 0 < τ :=
  ⟨0, fun _ => 0, 1, zero_lt_one⟩

/-! ## Hard one-peak weights (`DS-HARD-1`) -/

/-- Output of `hard_one_peak_weights` over `ℚ` (`core/dual_slot.py:88-115`). -/
structure HardPeakWeights (C : ℕ) where
  peak : Fin C
  p1 : Fin C → ℚ
  p2 : Fin C → ℚ
  α : Fin C → ℚ
  m1 : ℚ
  m2 : ℚ

/-- `hard_one_peak_weights(s)` for `C = n + 2 ≥ 2`: first maximal index via `argmaxFin`,
one-hot `α`, `m2 = 1`, `m1 = C - 1`, `p1 = (1 - α) / (C - 1)`, `p2 = α`. -/
noncomputable def hardPeakWeights {n : ℕ} (s : Fin (n + 2) → ℚ) : HardPeakWeights (n + 2) :=
  let peak := argmaxFin s
  let α : Fin (n + 2) → ℚ := fun i => if i = peak then 1 else 0
  let m1 : ℚ := (n + 1 : ℕ)
  { peak := peak
    p1 := fun i => (1 - α i) / m1
    p2 := α
    α := α
    m1 := m1
    m2 := 1 }

theorem hardPeakWeights_lt_256 {n : ℕ} (hn : n + 2 ≤ 256) (s : Fin (n + 2) → ℚ) :
    (hardPeakWeights s).peak.val < 256 :=
  lt_of_lt_of_le (hardPeakWeights s).peak.isLt hn

/-! ## Zero-Breaker as Jensen (`DS-JENSEN-1`) -/

/-- DS-JENSEN-1: For any probability vectors `P1, P2` and nonnegative masses `m1, m2` partitioning
unit token mass (`m1 * P1 i + m2 * P2 i = 1`), the dual-slot partition function never exceeds
the exact partition function `∑ exp(s_i)`. -/
def DS_JENSEN_1_stmt : Prop :=
  ∀ (n : ℕ) (s P1 P2 : Fin (n + 1) → ℝ) (m1 m2 : ℝ),
    0 ≤ m1 → 0 ≤ m2 → IsProb P1 → IsProb P2 →
    (∀ i, m1 * P1 i + m2 * P2 i = 1) →
    m1 * Real.exp (∑ i, P1 i * s i) + m2 * Real.exp (∑ i, P2 i * s i) ≤ ∑ i, Real.exp (s i)

theorem DS_JENSEN_1 : DS_JENSEN_1_stmt := by
  intro n s P1 P2 m1 m2 hm1 hm2 hP1 hP2 hpart
  have hj1 : Real.exp (∑ i, P1 i * s i) ≤ ∑ i, P1 i * Real.exp (s i) := by
    simpa [smul_eq_mul] using
      convexOn_exp.map_sum_le (t := Finset.univ) (w := P1) (p := s)
        (fun i _ => hP1.1 i) hP1.2 (fun _ _ => Set.mem_univ _)
  have hj2 : Real.exp (∑ i, P2 i * s i) ≤ ∑ i, P2 i * Real.exp (s i) := by
    simpa [smul_eq_mul] using
      convexOn_exp.map_sum_le (t := Finset.univ) (w := P2) (p := s)
        (fun i _ => hP2.1 i) hP2.2 (fun _ _ => Set.mem_univ _)
  calc m1 * Real.exp (∑ i, P1 i * s i) + m2 * Real.exp (∑ i, P2 i * s i)
      ≤ m1 * (∑ i, P1 i * Real.exp (s i)) + m2 * (∑ i, P2 i * Real.exp (s i)) :=
        add_le_add (mul_le_mul_of_nonneg_left hj1 hm1) (mul_le_mul_of_nonneg_left hj2 hm2)
    _ = ∑ i, (m1 * P1 i + m2 * P2 i) * Real.exp (s i) := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        ring
    _ = ∑ i, Real.exp (s i) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [hpart i, one_mul]

theorem DS_JENSEN_1_nonvacuous :
    ∃ (n : ℕ) (_ : Fin (n + 1) → ℝ) (P1 P2 : Fin (n + 1) → ℝ) (m1 m2 : ℝ),
      0 ≤ m1 ∧ 0 ≤ m2 ∧ IsProb P1 ∧ IsProb P2 ∧ (∀ i, m1 * P1 i + m2 * P2 i = 1) := by
  refine ⟨1, fun _ => 0, ![1, 0], ![0, 1], 1, 1, zero_le_one, zero_le_one, ?_, ?_, ?_⟩
  · refine ⟨fun i => by fin_cases i <;> norm_num, by simp [Fin.sum_univ_two]⟩
  · refine ⟨fun i => by fin_cases i <;> norm_num, by simp [Fin.sum_univ_two]⟩
  · intro i; fin_cases i <;> norm_num

/-- Corollary: `dualSlot` satisfies the Jensen mass bound directly. -/
theorem dualSlot_jensen {n : ℕ} (x s : Fin (n + 2) → ℝ) (τ : ℝ) (hτ : 0 < τ) :
    let w := dualSlot x τ
    w.m1 * Real.exp (∑ i, w.p1 i * s i) + w.m2 * Real.exp (∑ i, w.p2 i * s i) ≤
      ∑ i, Real.exp (s i) := by
  have hinv := DS_INV_1 n x τ hτ
  obtain ⟨hα, _, ⟨hm2_ge1, _⟩, ⟨hm1_ge1, _⟩, hp1, hp2, hp2_eq⟩ := hinv
  have hm1_ne : (dualSlot x τ).m1 ≠ 0 := (lt_of_lt_of_le zero_lt_one hm1_ge1).ne'
  have hm2_ne : (dualSlot x τ).m2 ≠ 0 := (lt_of_lt_of_le zero_lt_one hm2_ge1).ne'
  refine DS_JENSEN_1 (n + 1) s (dualSlot x τ).p1 (dualSlot x τ).p2
    (dualSlot x τ).m1 (dualSlot x τ).m2 (le_trans zero_le_one hm1_ge1)
    (le_trans zero_le_one hm2_ge1) hp1 hp2 (fun i => ?_)
  rw [hp2_eq i, mul_div_cancel₀ _ hm2_ne]
  change (dualSlot x τ).m1 * ((1 - (dualSlot x τ).α i) / (dualSlot x τ).m1) +
    (dualSlot x τ).α i = 1
  rw [mul_div_cancel₀ _ hm1_ne]
  ring

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "DS-DEF-1", decl := ``DS_DEF_1, stmt? := ``DS_DEF_1_stmt,
    nonvacuous? := ``DS_DEF_1_nonvacuous, status := .proved,
    source := "core/dual_slot.py:35-85",
    note := "Defines dualSlot over R (C = n + 2 >= 2) and proves all clamps are inactive." },
  { id := "DS-INV-1", decl := ``DS_INV_1, stmt? := ``DS_INV_1_stmt,
    nonvacuous? := ``DS_INV_1_nonvacuous, status := .proved,
    source := "core/dual_slot.py:3-14, 27-31, 53",
    note := "Proves alpha in [0,1], m1 + m2 = C, m1, m2 in [1, C-1], IsProb p1, IsProb p2, p2 = alpha / m2." },
  { id := "DS-HARD-1", decl := ``hardPeakWeights, status := .exec,
    source := "core/dual_slot.py:88-115",
    note := "First-max argmax via argmaxFin over Rat; hardPeakWeights_lt_256 proves peak < 256 for C <= 256." },
  { id := "DS-JENSEN-1", decl := ``DS_JENSEN_1, stmt? := ``DS_JENSEN_1_stmt,
    nonvacuous? := ``DS_JENSEN_1_nonvacuous, status := .proved,
    source := "core/dual_slot.py:118-134",
    note := "Zero-Breaker partition-function bound via convexOn_exp.map_sum_le; dualSlot_jensen instantiates it." }
]

end Lux.Spec.DualSlot

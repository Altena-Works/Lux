import Lux.Spec.Rope
import Lux.Registry.Types

/-!
# Convex-Hull Key Compression / Zero-Breaker (`Lux.Spec.Compress`)

Formalizes `src/photon_r/core/convex_guard.py`:
- `CG-HULL-1`: `assembleKey` equals the convex combination `∑ w_i R(pos_i) k_i` (so `μ` cancels
  identically and `k_eff ∈ conv {R(pos_i) k_i}`), and the Zero-Breaker inequality
  `⟨q, k_eff⟩ ≤ max_i ⟨q, R(pos_i) k_i⟩` holds for every query `q`.
-/

namespace Lux.Spec.Compress

open Finset Lux.Spec Lux.Spec.Rope

/-- Assembled effective post-RoPE key `R(p̄)(k_rel + Ψ ⊙ μ)` (`core/convex_guard.py:29-62`). -/
noncomputable def assembleKey {M N : ℕ} (ω : Fin M → ℝ) (krel : RopeVec M N)
    (Ψ : Fin M → ℂ) (pbar : ℝ) (μ : RopeVec M N) : RopeVec M N :=
  rope ω pbar (krel + dcApply Ψ μ)

theorem assembleKey_eq {M N C : ℕ} (ω : Fin M → ℝ) (w : Fin C → ℝ) (pos : Fin C → ℝ)
    (k : Fin C → RopeVec M N) (μ : RopeVec M N) (pbar : ℝ) (hw : ∑ i, w i = 1) :
    assembleKey ω (kRel ω w pos k μ pbar) (psi ω w pos pbar) pbar μ =
      ∑ i : Fin C, w i • rope ω (pos i) (k i) := by
  unfold assembleKey
  rw [rope_add_vec, rope_kRel, dc_shift_eq ω w pos μ pbar hw, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← smul_add, ← rope_add_vec, sub_add_cancel]

/-- CG-HULL-1: For any simplex weights `w`, the assembled key `R(p̄)(k_rel + Ψ ⊙ μ)` equals
`∑ w_i R(pos_i) k_i` (exact cancellation of `μ`) and satisfies the Zero-Breaker bound
`⟨q, k_eff⟩ ≤ max_i ⟨q, R(pos_i) k_i⟩`. -/
def CG_HULL_1_stmt : Prop :=
  ∀ (M N C : ℕ) (ω : Fin M → ℝ) (w : Fin (C + 1) → ℝ) (pos : Fin (C + 1) → ℝ)
    (k : Fin (C + 1) → RopeVec M N) (μ q : RopeVec M N) (pbar : ℝ),
    IsProb w →
    let keff := assembleKey ω (kRel ω w pos k μ pbar) (psi ω w pos pbar) pbar μ
    keff = ∑ i : Fin (C + 1), w i • rope ω (pos i) (k i) ∧
      ropeInner q keff ≤
        Finset.univ.sup' Finset.univ_nonempty (fun i => ropeInner q (rope ω (pos i) (k i)))

theorem CG_HULL_1 : CG_HULL_1_stmt := by
  intro M N C ω w pos k μ q pbar hw
  have hkeff :
      assembleKey ω (kRel ω w pos k μ pbar) (psi ω w pos pbar) pbar μ =
        ∑ i : Fin (C + 1), w i • rope ω (pos i) (k i) :=
    assembleKey_eq ω w pos k μ pbar hw.2
  refine ⟨hkeff, ?_⟩
  rw [hkeff, ropeInner_sum_right]
  set supVal := Finset.univ.sup' Finset.univ_nonempty (fun i => ropeInner q (rope ω (pos i) (k i)))
  calc ∑ i : Fin (C + 1), ropeInner q (w i • rope ω (pos i) (k i))
      = ∑ i : Fin (C + 1), w i * ropeInner q (rope ω (pos i) (k i)) := by
        refine Finset.sum_congr rfl fun i _ => ropeInner_smul_right _ _ _
    _ ≤ ∑ i : Fin (C + 1), w i * supVal := by
        refine Finset.sum_le_sum fun i _ => ?_
        exact mul_le_mul_of_nonneg_left
          (Finset.le_sup' (fun j => ropeInner q (rope ω (pos j) (k j))) (Finset.mem_univ i))
          (hw.1 i)
    _ = (∑ i : Fin (C + 1), w i) * supVal := (Finset.sum_mul _ _ _).symm
    _ = supVal := by rw [hw.2, one_mul]

theorem CG_HULL_1_nonvacuous :
    ∃ (M N C : ℕ) (_ : Fin M → ℝ) (w : Fin (C + 1) → ℝ) (_ : Fin (C + 1) → ℝ)
      (_ : Fin (C + 1) → RopeVec M N) (_ _ : RopeVec M N) (_ : ℝ), IsProb w :=
  ⟨0, 0, 0, Fin.elim0, fun _ => 1, fun _ => 0, fun _ => (Fin.elim0, Fin.elim0),
    (Fin.elim0, Fin.elim0), (Fin.elim0, Fin.elim0), 0, ⟨fun _ => zero_le_one, by simp⟩⟩

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "CG-HULL-1", decl := ``CG_HULL_1, stmt? := ``CG_HULL_1_stmt,
    nonvacuous? := ``CG_HULL_1_nonvacuous, status := .proved,
    source := "core/convex_guard.py:29-62, 123-134",
    note := "Proves assembleKey = sum w_i R(pos_i) k_i (mu cancels) and Zero-Breaker <= max_i <q, R(pos_i) k_i>." }
]

end Lux.Spec.Compress

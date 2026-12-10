import Mathlib.Analysis.InnerProductSpace.PiL2
import Lux.Registry.Types

/-!
# UpperBound Tier-3 real-number specifications (`Lux.Spec.UpperBound`)

Real-number theorems (Tier 3) and non-claim boundary for `torch_core/upper_bound_kv.py` (v0.9):
- `V09-UB-11`: exact ℝ AABB upper bound `q·k ≤ q⁺·k_max + q⁻·k_min`, ball upper bound
  `q·k ≤ q·c + ‖q‖·r`, cap `min(UB_box, UB_ball)`, and max-over-queries/GQA-heads with `1/√d`.
- `V09-UB-12`: parent merge containment and monotonicity for AABB, ball, and cap upper bounds.
- `V09-UB-13`: non-claim boundary for BF16 widening margins and query rounding.
-/

namespace Lux.Spec.UpperBound

open Finset

/-! ## V09-UB-11: exact ℝ AABB / ball / cap upper bounds -/

/-- AABB upper bound `q⁺ · k_max + q⁻ · k_min`. -/
noncomputable def ubBox {d : ℕ} (q kmin kmax : Fin d → ℝ) : ℝ :=
  ∑ j : Fin d, (max (q j) 0 * kmax j + min (q j) 0 * kmin j)

/-- Ball upper bound `⟨q, c⟩ + ‖q‖ * r` in Euclidean space `ℝ^d`. -/
noncomputable def ubBall {d : ℕ} (q c : EuclideanSpace ℝ (Fin d)) (r : ℝ) : ℝ :=
  inner ℝ q c + ‖q‖ * r

/-- Capped upper bound `min(UB_box, UB_ball)`. -/
noncomputable def ubCap {d : ℕ} (q c : EuclideanSpace ℝ (Fin d))
    (kmin kmax : Fin d → ℝ) (r : ℝ) : ℝ :=
  min (ubBox (WithLp.ofLp q) kmin kmax) (ubBall q c r)

theorem aabb_ub {d : ℕ} (q kmin kmax k : Fin d → ℝ)
    (h : ∀ j : Fin d, kmin j ≤ k j ∧ k j ≤ kmax j) :
    ∑ j : Fin d, q j * k j ≤ ubBox q kmin kmax := by
  unfold ubBox
  apply Finset.sum_le_sum
  intro j _
  by_cases hq : 0 ≤ q j
  · rw [max_eq_left hq, min_eq_right hq, zero_mul, add_zero]
    exact mul_le_mul_of_nonneg_left (h j).2 hq
  · have hq' : q j ≤ 0 := le_of_not_ge hq
    rw [max_eq_right hq', min_eq_left hq', zero_mul, zero_add]
    exact mul_le_mul_of_nonpos_left (h j).1 hq'

theorem ball_ub {d : ℕ} (q c k : EuclideanSpace ℝ (Fin d)) (r : ℝ) (h : ‖k - c‖ ≤ r) :
    inner ℝ q k ≤ ubBall q c r := by
  unfold ubBall
  have hdecomp : inner ℝ q k = inner ℝ q c + inner ℝ q (k - c) := by
    rw [inner_sub_right]; ring
  rw [hdecomp]
  have hcs : inner ℝ q (k - c) ≤ ‖q‖ * ‖k - c‖ := real_inner_le_norm q (k - c)
  have hmul : ‖q‖ * ‖k - c‖ ≤ ‖q‖ * r := mul_le_mul_of_nonneg_left h (norm_nonneg q)
  linarith

theorem cap_ub {d : ℕ} (q c k : EuclideanSpace ℝ (Fin d))
    (kmin kmax : Fin d → ℝ) (r : ℝ)
    (hbox : ∀ j : Fin d, kmin j ≤ WithLp.ofLp k j ∧ WithLp.ofLp k j ≤ kmax j)
    (hball : ‖k - c‖ ≤ r) :
    inner ℝ q k ≤ ubCap q c kmin kmax r := by
  unfold ubCap
  apply le_min
  · have hinner : inner ℝ q k = ∑ j : Fin d, WithLp.ofLp q j * WithLp.ofLp k j := by
      rw [PiLp.inner_apply]
      apply Finset.sum_congr rfl
      intro j _
      simp [mul_comm]
    rw [hinner]
    exact aabb_ub (WithLp.ofLp q) kmin kmax (WithLp.ofLp k) hbox
  · exact ball_ub q c k r hball

/-- Page score reduced by `max` over a nonempty finite set of `(query, q-head)` pairs and scaled
by `1 / √d` dominates every `(q, k)` scaled inner product. -/
theorem score_max_ge {d : ℕ} {ι : Type*} [Fintype ι] [Nonempty ι]
    (qs : ι → EuclideanSpace ℝ (Fin d)) (c k : EuclideanSpace ℝ (Fin d))
    (kmin kmax : Fin d → ℝ) (r : ℝ)
    (hbox : ∀ j : Fin d, kmin j ≤ WithLp.ofLp k j ∧ WithLp.ofLp k j ≤ kmax j)
    (hball : ‖k - c‖ ≤ r) (i : ι) :
    inner ℝ (qs i) k / Real.sqrt d ≤
      (Finset.univ.sup' Finset.univ_nonempty (fun idx => ubCap (qs idx) c kmin kmax r)) /
        Real.sqrt d := by
  apply div_le_div_of_nonneg_right _ (Real.sqrt_nonneg d)
  exact (cap_ub (qs i) c k kmin kmax r hbox hball).trans
    (Finset.le_sup' (fun idx => ubCap (qs idx) c kmin kmax r) (Finset.mem_univ i))

def V09_UB_11_stmt : Prop :=
  (∀ (d : ℕ) (q kmin kmax k : Fin d → ℝ),
    (∀ j : Fin d, kmin j ≤ k j ∧ k j ≤ kmax j) →
    ∑ j : Fin d, q j * k j ≤ ubBox q kmin kmax) ∧
  (∀ (d : ℕ) (q c k : EuclideanSpace ℝ (Fin d)) (r : ℝ),
    ‖k - c‖ ≤ r → inner ℝ q k ≤ ubBall q c r) ∧
  (∀ (d : ℕ) (q c k : EuclideanSpace ℝ (Fin d)) (kmin kmax : Fin d → ℝ) (r : ℝ),
    (∀ j : Fin d, kmin j ≤ WithLp.ofLp k j ∧ WithLp.ofLp k j ≤ kmax j) →
    ‖k - c‖ ≤ r → inner ℝ q k ≤ ubCap q c kmin kmax r)

theorem V09_UB_11 : V09_UB_11_stmt :=
  ⟨fun _ q kmin kmax k h => aabb_ub q kmin kmax k h,
   fun _ q c k r h => ball_ub q c k r h,
   fun _ q c k kmin kmax r hbox hball => cap_ub q c k kmin kmax r hbox hball⟩

/-! ## V09-UB-12: parent merge containment and monotonicity -/

/-- AABB upper bound is monotone under box containment. -/
theorem aabb_ub_mono {d : ℕ} (q kmin kmax kminP kmaxP : Fin d → ℝ)
    (h : ∀ j : Fin d, kminP j ≤ kmin j ∧ kmax j ≤ kmaxP j) :
    ubBox q kmin kmax ≤ ubBox q kminP kmaxP := by
  unfold ubBox
  apply Finset.sum_le_sum
  intro j _
  have h1 : max (q j) 0 * kmax j ≤ max (q j) 0 * kmaxP j :=
    mul_le_mul_of_nonneg_left (h j).2 (le_max_right _ _)
  have h2 : min (q j) 0 * kmin j ≤ min (q j) 0 * kminP j :=
    mul_le_mul_of_nonpos_left (h j).1 (min_le_right _ _)
  linarith

/-- Triangle inequality containment for closed balls: if `‖c_i - c_P‖ + r_i ≤ r_P`, then
`closedBall c_i r_i ⊆ closedBall c_P r_P`. -/
theorem ball_subset {d : ℕ} (cP ci : EuclideanSpace ℝ (Fin d)) (ri rP : ℝ)
    (h : ‖ci - cP‖ + ri ≤ rP) :
    Metric.closedBall ci ri ⊆ Metric.closedBall cP rP := by
  intro k hk
  rw [Metric.mem_closedBall, dist_eq_norm] at hk ⊢
  calc ‖k - cP‖ = ‖(k - ci) + (ci - cP)‖ := by abel_nf
    _ ≤ ‖k - ci‖ + ‖ci - cP‖ := norm_add_le _ _
    _ ≤ ri + ‖ci - cP‖ := by linarith
    _ ≤ rP := by linarith

/-- Ball upper bound is monotone under the parent-merge radius rule `‖c_i - c_P‖ + r_i ≤ r_P`. -/
theorem ball_ub_mono {d : ℕ} (q cP ci : EuclideanSpace ℝ (Fin d)) (ri rP : ℝ)
    (h : ‖ci - cP‖ + ri ≤ rP) :
    ubBall q ci ri ≤ ubBall q cP rP := by
  unfold ubBall
  have hdecomp : inner ℝ q ci = inner ℝ q cP + inner ℝ q (ci - cP) := by
    rw [inner_sub_right]; ring
  have hcs : inner ℝ q (ci - cP) ≤ ‖q‖ * ‖ci - cP‖ := real_inner_le_norm q (ci - cP)
  have hmul : ‖q‖ * (‖ci - cP‖ + ri) ≤ ‖q‖ * rP :=
    mul_le_mul_of_nonneg_left h (norm_nonneg q)
  linarith

/-- Capped upper bound is monotone under parent merge. -/
theorem cap_ub_mono {d : ℕ} (q cP ci : EuclideanSpace ℝ (Fin d))
    (kmin kmax kminP kmaxP : Fin d → ℝ) (ri rP : ℝ)
    (hbox : ∀ j : Fin d, kminP j ≤ kmin j ∧ kmax j ≤ kmaxP j)
    (hball : ‖ci - cP‖ + ri ≤ rP) :
    ubCap q ci kmin kmax ri ≤ ubCap q cP kminP kmaxP rP :=
  min_le_min (aabb_ub_mono (WithLp.ofLp q) kmin kmax kminP kmaxP hbox)
    (ball_ub_mono q cP ci ri rP hball)

/-- A page digest (AABB + ball) for parent-merge over a nonempty group of leaves. -/
structure PageDigest (d : ℕ) where
  kmin : Fin d → ℝ
  kmax : Fin d → ℝ
  center : EuclideanSpace ℝ (Fin d)
  radius : ℝ

/-- Merge a nonempty finite family of leaf digests using an arbitrary parent center `cP`
(e.g. the mean of child centers) and `r_P = max_i (‖c_i - c_P‖ + r_i)`. -/
noncomputable def mergeDigests {d m : ℕ} (leaves : Fin (m + 1) → PageDigest d)
    (cP : EuclideanSpace ℝ (Fin d)) : PageDigest d where
  kmin := fun j => Finset.univ.inf' Finset.univ_nonempty (fun i => (leaves i).kmin j)
  kmax := fun j => Finset.univ.sup' Finset.univ_nonempty (fun i => (leaves i).kmax j)
  center := cP
  radius := Finset.univ.sup' Finset.univ_nonempty
    (fun i => ‖(leaves i).center - cP‖ + (leaves i).radius)

theorem parent_ubCap_mono {d m : ℕ} (q : EuclideanSpace ℝ (Fin d))
    (leaves : Fin (m + 1) → PageDigest d) (cP : EuclideanSpace ℝ (Fin d)) (i : Fin (m + 1)) :
    let leaf := leaves i
    let par := mergeDigests leaves cP
    ubCap q leaf.center leaf.kmin leaf.kmax leaf.radius ≤
      ubCap q par.center par.kmin par.kmax par.radius := by
  apply cap_ub_mono
  · intro j
    exact ⟨Finset.inf'_le (fun idx => (leaves idx).kmin j) (Finset.mem_univ i),
           Finset.le_sup' (fun idx => (leaves idx).kmax j) (Finset.mem_univ i)⟩
  · exact Finset.le_sup' (fun idx => ‖(leaves idx).center - cP‖ + (leaves idx).radius)
      (Finset.mem_univ i)

def V09_UB_12_stmt : Prop :=
  (∀ (d : ℕ) (cP ci : EuclideanSpace ℝ (Fin d)) (ri rP : ℝ),
    ‖ci - cP‖ + ri ≤ rP → Metric.closedBall ci ri ⊆ Metric.closedBall cP rP) ∧
  (∀ (d m : ℕ) (q : EuclideanSpace ℝ (Fin d))
    (leaves : Fin (m + 1) → PageDigest d) (cP : EuclideanSpace ℝ (Fin d)) (i : Fin (m + 1)),
    let leaf := leaves i
    let par := mergeDigests leaves cP
    ubCap q leaf.center leaf.kmin leaf.kmax leaf.radius ≤
      ubCap q par.center par.kmin par.kmax par.radius)

theorem V09_UB_12 : V09_UB_12_stmt :=
  ⟨fun _ cP ci ri rP h => ball_subset cP ci ri rP h,
   fun _ _ q leaves cP i => parent_ubCap_mono q leaves cP i⟩

/-! ## V09-UB-13: empirical non-claim boundary -/

/-- Non-claim boundary (spec §1.2): BF16 widening margins (`eps = max(|k_min|, |k_max|)·2^-7 + 1e-4`,
`radius·1.005 + 1e-4`) and BF16 query rounding are empirical, not proved in Lean. -/
def V09_UB_13_boundary : String :=
  "Non-claim (spec §1.2): Lean does not prove that bf16-stored widened AABB/ball bounds \
   dominate fp32/bf16 attention logits under 16-bit casts. Covered empirically by Tier 3 \
   gen-vectors and property tests."

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "V09-UB-11", decl := ``V09_UB_11, stmt? := ``V09_UB_11_stmt, status := .proved,
    source := "torch_core/upper_bound_kv.py:3-15, 158-210",
    note := "Exact ℝ AABB, ball (Cauchy-Schwarz), and capped upper bounds q·k ≤ UB." },
  { id := "V09-UB-12", decl := ``V09_UB_12, stmt? := ``V09_UB_12_stmt, status := .proved,
    source := "torch_core/upper_bound_kv.py:12-15, 104, 112-139",
    note := "Parent merge ball containment and monotonicity of AABB/ball/cap upper bounds in ℝ." },
  { id := "V09-UB-13", decl := ``V09_UB_13_boundary, status := .recorded,
    source := "torch_core/upper_bound_kv.py:69-76, 86-88, 123-125, 136-137, 168-175, 185",
    note := "Non-claim (spec §1.2): BF16 widening margins and query rounding are empirical." }
]

end Lux.Spec.UpperBound

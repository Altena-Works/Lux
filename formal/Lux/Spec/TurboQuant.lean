import Mathlib.Basic.Real.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Lux.Registry.Types

/-!
# TurboQuant Tier-3 real-number specifications and contract (`Lux.Spec.TurboQuant`)

Real-number theorems (Tier 3), serialization interface, and non-claim boundary for
`torch_core/turboquant_kv.py` (v0.9):
- `V09-TQ-8`: orthogonal rotation inner-product invariance `⟨q Rᵀ, k Rᵀ⟩ = ⟨q, k⟩` and
  exact post-accumulation un-rotation `R (∑ p_j Rᵀ v_j) = ∑ p_j v_j`.
- `V09-TQ-9`: Lloyd-Max centroid symmetrization `c_k = -c_{n-1-k}` and threshold anti-symmetry
  `t_k = -t_{n-2-k}`.
- `V09-TQ-10` (interfaceOnly): explicit serialization contract for `R`, `S`, and K/V codebooks.
- `V09-TQ-11`: non-claim boundary for QJL unbiasedness, numerical Lloyd-Max optimality, and
  ascending thresholds.
-/

namespace Lux.Spec.TurboQuant

open Matrix Finset

/-! ## V09-TQ-8: orthogonal rotation inner-product invariance and output un-rotation -/

theorem rot_inner {d : ℕ} (R : Matrix (Fin d) (Fin d) ℝ) (hR : Rᵀ * R = 1)
    (q k : Fin d → ℝ) :
    (Rᵀ.mulVec q) ⬝ᵥ (Rᵀ.mulVec k) = q ⬝ᵥ k := by
  have hRR : R * Rᵀ = 1 := mul_eq_one_comm.mp hR
  calc (Rᵀ.mulVec q) ⬝ᵥ (Rᵀ.mulVec k)
      = ((Rᵀ.mulVec q) ᵥ* Rᵀ) ⬝ᵥ k := Matrix.dotProduct_mulVec _ _ _
    _ = (R.mulVec (Rᵀ.mulVec q)) ⬝ᵥ k := by rw [Matrix.vecMul_transpose]
    _ = ((R * Rᵀ).mulVec q) ⬝ᵥ k := by rw [Matrix.mulVec_mulVec]
    _ = q ⬝ᵥ k := by rw [hRR, Matrix.one_mulVec]

theorem unrotate_sum {d m : ℕ} (R : Matrix (Fin d) (Fin d) ℝ) (hR : Rᵀ * R = 1)
    (p : Fin m → ℝ) (v : Fin m → Fin d → ℝ) :
    R.mulVec (∑ j : Fin m, p j • Rᵀ.mulVec (v j)) = ∑ j : Fin m, p j • v j := by
  have hRR : R * Rᵀ = 1 := mul_eq_one_comm.mp hR
  rw [Matrix.mulVec_sum]
  apply Finset.sum_congr rfl
  intro j _
  rw [Matrix.mulVec_smul, Matrix.mulVec_mulVec, hRR, Matrix.one_mulVec]

def V09_TQ_8_stmt : Prop :=
  (∀ (d : ℕ) (R : Matrix (Fin d) (Fin d) ℝ), Rᵀ * R = 1 →
    ∀ (q k : Fin d → ℝ), (Rᵀ.mulVec q) ⬝ᵥ (Rᵀ.mulVec k) = q ⬝ᵥ k) ∧
  (∀ (d m : ℕ) (R : Matrix (Fin d) (Fin d) ℝ), Rᵀ * R = 1 →
    ∀ (p : Fin m → ℝ) (v : Fin m → Fin d → ℝ),
      R.mulVec (∑ j : Fin m, p j • Rᵀ.mulVec (v j)) = ∑ j : Fin m, p j • v j)

theorem V09_TQ_8 : V09_TQ_8_stmt :=
  ⟨fun _ R hR q k => rot_inner R hR q k,
   fun _ _ R hR p v => unrotate_sum R hR p v⟩

/-! ## V09-TQ-9: Lloyd-Max codebook symmetrization and threshold anti-symmetry -/

/-- Centroid symmetrization step `c_k ← (c_k - c_{n-1-k}) / 2`. -/
noncomputable def symm {n : ℕ} (c : Fin n → ℝ) : Fin n → ℝ :=
  fun k => (c k - c (Fin.rev k)) / 2

/-- Midpoint thresholds `t_k = (c_k + c_{k+1}) / 2` for a codebook of size `m + 2`. -/
noncomputable def thresholds {m : ℕ} (c : Fin (m + 2) → ℝ) : Fin (m + 1) → ℝ :=
  fun k => (c k.castSucc + c k.succ) / 2

theorem symm_odd {n : ℕ} (c : Fin n → ℝ) (k : Fin n) :
    symm c (Fin.rev k) = - symm c k := by
  simp only [symm, Fin.rev_rev]
  ring

theorem thresholds_odd {m : ℕ} (c : Fin (m + 2) → ℝ) (k : Fin (m + 1)) :
    thresholds (symm c) (Fin.rev k) = - thresholds (symm c) k := by
  unfold thresholds
  have h1 : (Fin.rev k).castSucc = Fin.rev k.succ := by
    ext; simp [Fin.rev]
  have h2 : (Fin.rev k).succ = Fin.rev k.castSucc := by
    ext; simp [Fin.rev]; omega
  rw [h1, h2, symm_odd, symm_odd]
  ring

def V09_TQ_9_stmt : Prop :=
  (∀ (n : ℕ) (c : Fin n → ℝ) (k : Fin n), symm c (Fin.rev k) = - symm c k) ∧
  (∀ (m : ℕ) (c : Fin (m + 2) → ℝ) (k : Fin (m + 1)),
    thresholds (symm c) (Fin.rev k) = - thresholds (symm c) k)

theorem V09_TQ_9 : V09_TQ_9_stmt :=
  ⟨fun _ c k => symm_odd c k,
   fun _ c k => thresholds_odd c k⟩

/-! ## V09-TQ-10: R / S / codebook serialization contract (interfaceOnly) -/

/-- Supported TurboQuant quantization presets. -/
inductive TQFmt where
  | tq4_mse_v4
  | tq4_v4
  | tq4_v4_noqjl
  | tq3_v4
  | tq3_v2
  deriving DecidableEq, Repr

/-- Number of K and V MSE bits for each preset. -/
def TQFmt.mseBits : TQFmt → Nat × Nat
  | .tq4_mse_v4 => (4, 4)
  | .tq4_v4 => (3, 4)
  | .tq4_v4_noqjl => (3, 4)
  | .tq3_v4 => (2, 4)
  | .tq3_v2 => (2, 2)

/-- Explicit serialization contract for TurboQuant rotation/projection matrices (`R`, `S` as
row-major bf16 bit patterns) and Lloyd-Max K/V codebooks & thresholds (`ck`, `tk`, `cv`, `tv` as
IEEE binary64 bit patterns). -/
structure TQContract where
  dim : Nat
  fmt : TQFmt
  seed : Nat
  dtype : String
  R : List UInt16
  S : List UInt16
  ck : List UInt64
  tk : List UInt64
  cv : List UInt64
  tv : List UInt64
  deriving DecidableEq, Repr

/-- Structural well-formedness predicate for a serialized `TQContract`. -/
def TQContract.WellFormed (c : TQContract) : Prop :=
  0 < c.dim ∧ c.dim % 8 = 0 ∧
  c.R.length = c.dim * c.dim ∧
  c.S.length = c.dim * c.dim ∧
  c.ck.length = 2 ^ c.fmt.mseBits.1 ∧
  c.tk.length + 1 = c.ck.length ∧
  c.cv.length = 2 ^ c.fmt.mseBits.2 ∧
  c.tv.length + 1 = c.cv.length

/-! ## V09-TQ-11: empirical non-claim boundary -/

/-- Non-claim boundary (spec §1.2): QJL estimator unbiasedness (expectation over random Gaussian
`S`), numerical Lloyd-Max optimality, and ascending thresholds are empirical, not proved in Lean. -/
def V09_TQ_11_boundary : String :=
  "Non-claim (spec §1.2): Lean does not prove QJL unbiasedness over Gaussian S, numerical \
   Lloyd-Max codebook optimality, or ascending threshold order of the iterated codebook. \
   Covered empirically by Tier 3 vectors and property tests."

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "V09-TQ-8", decl := ``V09_TQ_8, stmt? := ``V09_TQ_8_stmt, status := .proved,
    source := "torch_core/turboquant_kv.py:80-95, 187-190, 232-235, 442-446, 566-568",
    note := "Orthogonal rotation inner-product invariance and exact linear un-rotation of \
      accumulated attention outputs in ℝ." },
  { id := "V09-TQ-9", decl := ``V09_TQ_9, stmt? := ``V09_TQ_9_stmt, status := .proved,
    source := "torch_core/turboquant_kv.py:32-77",
    note := "Lloyd-Max centroid symmetrization c_k = -c_{n-1-k} and midpoint threshold \
      anti-symmetry t_k = -t_{n-2-k} in ℝ." },
  { id := "V09-TQ-10", decl := ``TQContract, status := .interface,
    source := "torch_core/turboquant_kv.py:32-95, 116, 130-142",
    note := "Explicit serialization contract for R, S (bf16 bits) and K/V codebooks & thresholds \
      (f64 bits); G4 vectors supply these bytes directly." },
  { id := "V09-TQ-11", decl := ``V09_TQ_11_boundary, status := .recorded,
    source := "torch_core/turboquant_kv.py:7-10, 32-77, 288-292, 303-307",
    note := "Non-claim (spec §1.2): QJL unbiasedness, numerical Lloyd-Max optimality, and \
      ascending thresholds are empirical." }
]

end Lux.Spec.TurboQuant

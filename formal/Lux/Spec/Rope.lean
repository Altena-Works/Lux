import Mathlib.Analysis.SpecialFunctions.Complex.Log
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Lux.Spec.Basic
import Lux.Registry.Types

/-!
# Rotary Position Embeddings, Separated DC, and Semigroup Composition (`Lux.Spec.Rope`)

Formalizes `src/photon_r/core/rope_dc.py` and `src/photon_r/torch_core/rope_ops.py`:
- `RD-DEF-1`: `RoPESpec` and `yarnFreq` (YaRN frequency ramp).
- `RD-ROT-1`: half-split NeoX/HF rotation `rope`: identity at 0, additive group law, orthogonality.
- `RD-REL-1`: relative-phase key `kRel` and center invariance `R(p) kRel(p) = R(q) kRel(q)`.
- `RD-DC-1`: DC filter `psi`, `‖psi‖ ≤ 1` for simplex weights, and separated DC dot-product exactness.
- `RD-SEMI-1` (`main` + `refute`): `Moment` additive commutative monoid, `composeRel` exactness at
  the mass-weighted center `P`, and refutation of the docstring's unconditional equality with default
  unweighted mean center `p̄`.
- `LX-ROPE-1`: runtime `OmegaTable` (loaded `Float32` table).
- `LX-ROPE-2` (`main` + `exec-spec`): `rope` group law & relative-phase inner product, plus real-pair
  `applyRopePartial`.
- `LX-ROPE-3`: `dc_shift` (`R(p̄)(Ψ ⊙ μ) = ∑ w_i R(p_i) μ` when `∑ w_i = 1`).
- `LX-ROPE-5`: `sep_dc_eq` (bilinearity of separated DC inner product).
-/

namespace Lux.Spec.Rope

open Finset Complex Lux.Spec

/-! ## RoPE frequency specification (`RD-DEF-1`, `LX-ROPE-1`) -/

/-- Specification of RoPE / YaRN frequencies (`core/rope_dc.py:23-76`). -/
structure RoPESpec where
  headDim : ℕ
  rotaryDim : ℕ
  θ : ℝ
  yarnFactor : ℝ := 1
  origMax : Option ℕ := none
  βFast : ℝ := 32
  βSlow : ℝ := 1

/-- Base RoPE inverse frequency `θ^(-2m/r)`. -/
noncomputable def baseFreq (spec : RoPESpec) (m : Fin (spec.rotaryDim / 2)) : ℝ :=
  spec.θ ^ (-(2 * (m.val : ℝ)) / (spec.rotaryDim : ℝ))

/-- YaRN correction dimension `r · ln(L / (2πn)) / (2 ln θ)`. -/
noncomputable def yarnCorrDim (spec : RoPESpec) (L : ℕ) (n : ℝ) : ℝ :=
  (spec.rotaryDim : ℝ) * Real.log ((L : ℝ) / (2 * Real.pi * n)) / (2 * Real.log spec.θ)

/-- `yarn_frequencies` (`core/rope_dc.py:23-76`). -/
noncomputable def yarnFreq (spec : RoPESpec) (m : Fin (spec.rotaryDim / 2)) : ℝ :=
  let ω := baseFreq spec m
  match spec.origMax with
  | none => ω
  | some L =>
    if 1 < spec.yarnFactor then
      let M := spec.rotaryDim / 2
      let low : ℝ := max (⌊yarnCorrDim spec L spec.βFast⌋ : ℝ) 0
      let high : ℝ := min (⌈yarnCorrDim spec L spec.βSlow⌉ : ℝ) ((M - 1 : ℕ) : ℝ)
      let ramp : ℝ :=
        if low = high then if low < (m.val : ℝ) then 1 else 0
        else max 0 (min 1 (((m.val : ℝ) - low) / (high - low)))
      ω * (1 - ramp) + (ω / spec.yarnFactor) * ramp
    else ω

/-- Runtime ω table loaded verbatim from safetensors (`LX-ROPE-1`, `torch_core/rope_ops.py:11-39`). -/
def loadOmegaTable {M : ℕ} (ω : Fin M → Float32) : Fin M → Float32 := ω

/-! ## Half-split RoPE vectors and inner product (`RD-ROT-1`, `LX-ROPE-2`) -/

/-- A head vector split into `M` rotary complex pairs (`x[m] + i x[m+M]`) and `N` NoPE coordinates. -/
abbrev RopeVec (M N : ℕ) := (Fin M → ℂ) × (Fin N → ℝ)

/-- Real inner product on `RopeVec M N`: `∑ Re(z_m · conj w_m) + ∑ u_j · v_j`. -/
def ropeInner {M N : ℕ} (x y : RopeVec M N) : ℝ :=
  (∑ m : Fin M, (x.1 m * starRingEnd ℂ (y.1 m)).re) + ∑ j : Fin N, x.2 j * y.2 j

/-- Complex phase rotation on the `M` rotary pairs. -/
noncomputable def rotC {M : ℕ} (ω : Fin M → ℝ) (p : ℝ) (z : Fin M → ℂ) : Fin M → ℂ :=
  fun m => Complex.exp (Complex.I * ((p * ω m : ℝ) : ℂ)) * z m

/-- Partial RoPE: rotates the `M` complex pairs by `p · ω_m`, leaves the `N` NoPE dims untouched. -/
noncomputable def rope {M N : ℕ} (ω : Fin M → ℝ) (p : ℝ) (v : RopeVec M N) : RopeVec M N :=
  (rotC ω p v.1, v.2)

/-- Explicit real half-split pair formulation of `apply_rope_partial_torch` (`rope_ops.py:59-92`). -/
noncomputable def applyRopePartial {M N : ℕ} (ω : Fin M → ℝ) (p : ℝ)
    (v : (Fin M → ℝ × ℝ) × (Fin N → ℝ)) : (Fin M → ℝ × ℝ) × (Fin N → ℝ) :=
  (fun m =>
      let a := (v.1 m).1
      let b := (v.1 m).2
      let θ := p * ω m
      (a * Real.cos θ - b * Real.sin θ, a * Real.sin θ + b * Real.cos θ),
    v.2)

private theorem exp_I_mul_conj_exp_I (θ : ℝ) :
    Complex.exp (Complex.I * (θ : ℂ)) * starRingEnd ℂ (Complex.exp (Complex.I * (θ : ℂ))) = 1 := by
  rw [← Complex.exp_conj]
  simp only [map_mul, Complex.conj_I, Complex.conj_ofReal, neg_mul]
  rw [← Complex.exp_add, add_neg_cancel, Complex.exp_zero]

theorem rope_zero {M N : ℕ} (ω : Fin M → ℝ) (v : RopeVec M N) : rope ω 0 v = v := by
  cases v with
  | mk z u =>
    ext m <;> simp [rope, rotC]

theorem rope_add {M N : ℕ} (ω : Fin M → ℝ) (a b : ℝ) (v : RopeVec M N) :
    rope ω a (rope ω b v) = rope ω (a + b) v := by
  cases v with
  | mk z u =>
    apply Prod.ext
    · funext m
      simp only [rope, rotC, ← mul_assoc, ← Complex.exp_add]
      congr 2
      push_cast
      ring
    · rfl

theorem rope_smul {M N : ℕ} (ω : Fin M → ℝ) (p c : ℝ) (v : RopeVec M N) :
    rope ω p (c • v) = c • rope ω p v := by
  cases v with
  | mk z u =>
    apply Prod.ext
    · funext m
      simp only [rope, rotC, Prod.smul_fst, Pi.smul_apply, Complex.real_smul]
      ring
    · rfl

theorem rope_add_vec {M N : ℕ} (ω : Fin M → ℝ) (p : ℝ) (x y : RopeVec M N) :
    rope ω p (x + y) = rope ω p x + rope ω p y := by
  apply Prod.ext
  · funext m
    simp only [rope, rotC, Prod.fst_add, Pi.add_apply, mul_add]
  · rfl

theorem rope_sub_vec {M N : ℕ} (ω : Fin M → ℝ) (p : ℝ) (x y : RopeVec M N) :
    rope ω p (x - y) = rope ω p x - rope ω p y := by
  apply Prod.ext
  · funext m
    simp only [rope, rotC, Prod.fst_sub, Pi.sub_apply, mul_sub]
  · rfl

theorem rope_sum {ι : Type*} {M N : ℕ} (s : Finset ι) (ω : Fin M → ℝ) (p : ℝ)
    (f : ι → RopeVec M N) :
    rope ω p (∑ i ∈ s, f i) = ∑ i ∈ s, rope ω p (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    apply Prod.ext
    · funext m; simp [rope, rotC]
    · rfl
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha, rope_add_vec, ih]

theorem ropeInner_rope_rel {M N : ℕ} (ω : Fin M → ℝ) (a b : ℝ) (x y : RopeVec M N) :
    ropeInner (rope ω a x) (rope ω b y) = ropeInner x (rope ω (b - a) y) := by
  dsimp only [ropeInner, rope, rotC]
  have hsum :
      ∑ m : Fin M,
          (Complex.exp (Complex.I * ((a * ω m : ℝ) : ℂ)) * x.1 m *
            starRingEnd ℂ (Complex.exp (Complex.I * ((b * ω m : ℝ) : ℂ)) * y.1 m)).re =
        ∑ m : Fin M,
          (x.1 m *
            starRingEnd ℂ (Complex.exp (Complex.I * (((b - a) * ω m : ℝ) : ℂ)) * y.1 m)).re := by
    refine Finset.sum_congr rfl fun m _ => ?_
    refine congr_arg Complex.re ?_
    simp only [map_mul, ← Complex.exp_conj, Complex.conj_I, Complex.conj_ofReal, neg_mul]
    have hexp :
        Complex.exp (Complex.I * ((a * ω m : ℝ) : ℂ)) *
            Complex.exp (-(Complex.I * ((b * ω m : ℝ) : ℂ))) =
          Complex.exp (-(Complex.I * (((b - a) * ω m : ℝ) : ℂ))) := by
      rw [← Complex.exp_add]
      congr 1
      push_cast
      ring
    calc Complex.exp (Complex.I * ((a * ω m : ℝ) : ℂ)) * x.1 m *
            (Complex.exp (-(Complex.I * ((b * ω m : ℝ) : ℂ))) * starRingEnd ℂ (y.1 m))
        = (Complex.exp (Complex.I * ((a * ω m : ℝ) : ℂ)) *
            Complex.exp (-(Complex.I * ((b * ω m : ℝ) : ℂ)))) *
            (x.1 m * starRingEnd ℂ (y.1 m)) := by ring
      _ = Complex.exp (-(Complex.I * (((b - a) * ω m : ℝ) : ℂ))) *
            (x.1 m * starRingEnd ℂ (y.1 m)) := by rw [hexp]
      _ = x.1 m * (Complex.exp (-(Complex.I * (((b - a) * ω m : ℝ) : ℂ))) *
            starRingEnd ℂ (y.1 m)) := by ring
  rw [hsum]

theorem ropeInner_rope_same {M N : ℕ} (ω : Fin M → ℝ) (p : ℝ) (x y : RopeVec M N) :
    ropeInner (rope ω p x) (rope ω p y) = ropeInner x y := by
  rw [ropeInner_rope_rel, sub_self, rope_zero]

theorem ropeInner_add_right {M N : ℕ} (x y z : RopeVec M N) :
    ropeInner x (y + z) = ropeInner x y + ropeInner x z := by
  unfold ropeInner
  have h1 :
      ∑ m : Fin M, (x.1 m * starRingEnd ℂ ((y + z).1 m)).re =
        (∑ m : Fin M, (x.1 m * starRingEnd ℂ (y.1 m)).re) +
          ∑ m : Fin M, (x.1 m * starRingEnd ℂ (z.1 m)).re := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun m _ => ?_
    simp [map_add, mul_add]
  have h2 :
      ∑ j : Fin N, x.2 j * (y + z).2 j =
        (∑ j : Fin N, x.2 j * y.2 j) + ∑ j : Fin N, x.2 j * z.2 j := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp [mul_add]
  linarith

theorem ropeInner_smul_right {M N : ℕ} (c : ℝ) (x y : RopeVec M N) :
    ropeInner x (c • y) = c * ropeInner x y := by
  unfold ropeInner
  have h1 :
      ∑ m : Fin M, (x.1 m * starRingEnd ℂ ((c • y).1 m)).re =
        c * ∑ m : Fin M, (x.1 m * starRingEnd ℂ (y.1 m)).re := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun m _ => ?_
    simp only [Prod.smul_fst, Pi.smul_apply, Complex.real_smul, map_mul, Complex.conj_ofReal]
    have : x.1 m * ((c : ℂ) * starRingEnd ℂ (y.1 m)) = (c : ℂ) * (x.1 m * starRingEnd ℂ (y.1 m)) := by
      ring
    rw [this, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, zero_mul, sub_zero]
  have h2 : ∑ j : Fin N, x.2 j * (c • y).2 j = c * ∑ j : Fin N, x.2 j * y.2 j := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [Prod.smul_snd, Pi.smul_apply, smul_eq_mul]
    ring
  rw [h1, h2, mul_add]

theorem ropeInner_sum_right {ι : Type*} {M N : ℕ} (s : Finset ι) (x : RopeVec M N)
    (f : ι → RopeVec M N) :
    ropeInner x (∑ i ∈ s, f i) = ∑ i ∈ s, ropeInner x (f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [ropeInner]
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha, ropeInner_add_right, ih]

/-- RD-ROT-1: `rope` is an orthogonal representation of `(ℝ, +)`: `R(0) = I`,
`R(a) ∘ R(b) = R(a + b)`, and `⟨R(p) x, R(p) y⟩ = ⟨x, y⟩`. -/
def RD_ROT_1_stmt : Prop :=
  ∀ (M N : ℕ) (ω : Fin M → ℝ) (a b p : ℝ) (x y : RopeVec M N),
    rope ω 0 x = x ∧
      rope ω a (rope ω b x) = rope ω (a + b) x ∧
      ropeInner (rope ω p x) (rope ω p y) = ropeInner x y

theorem RD_ROT_1 : RD_ROT_1_stmt :=
  fun _ _ ω a b p x y => ⟨rope_zero ω x, rope_add ω a b x, ropeInner_rope_same ω p x y⟩

/-- LX-ROPE-2: Group law `R(a)(R(b) v) = R(a + b) v` and relative-phase inner product
`⟨R(a) x, R(b) y⟩ = ⟨x, R(b - a) y⟩`. -/
def LX_ROPE_2_stmt : Prop :=
  ∀ (M N : ℕ) (ω : Fin M → ℝ) (a b : ℝ) (x y : RopeVec M N),
    rope ω a (rope ω b x) = rope ω (a + b) x ∧
      ropeInner (rope ω a x) (rope ω b y) = ropeInner x (rope ω (b - a) y)

theorem LX_ROPE_2 : LX_ROPE_2_stmt :=
  fun _ _ ω a b x y => ⟨rope_add ω a b x, ropeInner_rope_rel ω a b x y⟩

/-! ## Relative-phase keys (`RD-REL-1`) -/

/-- `compress_relative_phase_key`: `∑_i w_i R(pos_i - pbar)(k_i - μ)`. -/
noncomputable def kRel {M N C : ℕ} (ω : Fin M → ℝ) (w : Fin C → ℝ) (pos : Fin C → ℝ)
    (k : Fin C → RopeVec M N) (μ : RopeVec M N) (pbar : ℝ) : RopeVec M N :=
  ∑ i : Fin C, w i • rope ω (pos i - pbar) (k i - μ)

theorem rope_kRel {M N C : ℕ} (ω : Fin M → ℝ) (w : Fin C → ℝ) (pos : Fin C → ℝ)
    (k : Fin C → RopeVec M N) (μ : RopeVec M N) (pbar : ℝ) :
    rope ω pbar (kRel ω w pos k μ pbar) = ∑ i : Fin C, w i • rope ω (pos i) (k i - μ) := by
  unfold kRel
  rw [rope_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [rope_smul, rope_add, add_sub_cancel]

/-- RD-REL-1: Center invariance of `kRel`: `R(p) kRel(p) = R(q) kRel(q)` for all centers `p, q`. -/
def RD_REL_1_stmt : Prop :=
  ∀ (M N C : ℕ) (ω : Fin M → ℝ) (w : Fin C → ℝ) (pos : Fin C → ℝ)
    (k : Fin C → RopeVec M N) (μ : RopeVec M N) (p q : ℝ),
    rope ω p (kRel ω w pos k μ p) = rope ω q (kRel ω w pos k μ q)

theorem RD_REL_1 : RD_REL_1_stmt := by
  intro M N C ω w pos k μ p q
  rw [rope_kRel, rope_kRel]

/-! ## Separated DC filter (`LX-ROPE-3`, `LX-ROPE-5`, `RD-DC-1`) -/

/-- `dc_filter_matrix`: `ψ_m = ∑_i w_i e^{i (pos_i - pbar) ω_m}`. -/
noncomputable def psi {M C : ℕ} (ω : Fin M → ℝ) (w : Fin C → ℝ) (pos : Fin C → ℝ) (pbar : ℝ) :
    Fin M → ℂ :=
  fun m => ∑ i : Fin C, (w i : ℂ) * Complex.exp (Complex.I * (((pos i - pbar) * ω m : ℝ) : ℂ))

/-- `apply_dc_filter`: complex multiplication on rotary pairs, identity on NoPE dims. -/
def dcApply {M N : ℕ} (Ψ : Fin M → ℂ) (μ : RopeVec M N) : RopeVec M N :=
  (fun m => Ψ m * μ.1 m, μ.2)

theorem dc_shift_eq {M N C : ℕ} (ω : Fin M → ℝ) (w : Fin C → ℝ) (pos : Fin C → ℝ)
    (μ : RopeVec M N) (pbar : ℝ) (hw : ∑ i, w i = 1) :
    rope ω pbar (dcApply (psi ω w pos pbar) μ) = ∑ i : Fin C, w i • rope ω (pos i) μ := by
  apply Prod.ext
  · funext m
    simp only [rope, rotC, dcApply, psi, Prod.fst_sum, Finset.sum_apply, Prod.smul_fst,
      Pi.smul_apply, Complex.real_smul, Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hexp :
        Complex.exp (Complex.I * ((pbar * ω m : ℝ) : ℂ)) *
            ((w i : ℂ) * Complex.exp (Complex.I * (((pos i - pbar) * ω m : ℝ) : ℂ)) * μ.1 m) =
          (w i : ℂ) *
            (Complex.exp (Complex.I * ((pbar * ω m : ℝ) : ℂ) +
              Complex.I * (((pos i - pbar) * ω m : ℝ) : ℂ)) * μ.1 m) := by
      rw [Complex.exp_add]; ring
    rw [hexp]
    congr 3
    push_cast
    ring
  · funext j
    simp only [rope, dcApply, Prod.snd_sum, Finset.sum_apply, Prod.smul_snd, Pi.smul_apply,
      smul_eq_mul, ← Finset.sum_mul, hw, one_mul]

/-- LX-ROPE-3: `dc_shift`: for weights summing to 1, `R(p̄)(Ψ ⊙ μ) = ∑ w_i R(p_i) μ`. -/
def LX_ROPE_3_stmt : Prop :=
  ∀ (M N C : ℕ) (ω : Fin M → ℝ) (w : Fin C → ℝ) (pos : Fin C → ℝ)
    (μ : RopeVec M N) (pbar : ℝ),
    ∑ i, w i = 1 →
    rope ω pbar (dcApply (psi ω w pos pbar) μ) = ∑ i : Fin C, w i • rope ω (pos i) μ

theorem LX_ROPE_3 : LX_ROPE_3_stmt :=
  fun _ _ _ ω w pos μ pbar hw => dc_shift_eq ω w pos μ pbar hw

theorem LX_ROPE_3_nonvacuous :
    ∃ (M N C : ℕ) (_ : Fin M → ℝ) (w : Fin C → ℝ) (_ : Fin C → ℝ)
      (_ : RopeVec M N) (_ : ℝ), ∑ i, w i = 1 :=
  ⟨0, 0, 1, Fin.elim0, fun _ => 1, fun _ => 0, (Fin.elim0, Fin.elim0), 0, by simp⟩

/-- LX-ROPE-5: `reconstruct_separated_dc_dot` equals the inner product with `R(p̄)(k_rel + Ψ ⊙ μ)`. -/
def LX_ROPE_5_stmt : Prop :=
  ∀ (M N : ℕ) (ω : Fin M → ℝ) (t pbar : ℝ) (q krel μ : RopeVec M N) (Ψ : Fin M → ℂ),
    ropeInner (rope ω t q) (rope ω pbar krel) +
        ropeInner (rope ω t q) (rope ω pbar (dcApply Ψ μ)) =
      ropeInner (rope ω t q) (rope ω pbar (krel + dcApply Ψ μ))

theorem LX_ROPE_5 : LX_ROPE_5_stmt := by
  intro M N ω t pbar q krel μ Ψ
  rw [rope_add_vec, ropeInner_add_right]

theorem norm_psi_le_one {M C : ℕ} (ω : Fin M → ℝ) (w : Fin C → ℝ) (pos : Fin C → ℝ) (pbar : ℝ)
    (hw : IsProb w) (m : Fin M) : ‖psi ω w pos pbar m‖ ≤ 1 := by
  unfold psi
  calc ‖∑ i : Fin C, (w i : ℂ) * Complex.exp (Complex.I * (((pos i - pbar) * ω m : ℝ) : ℂ))‖
      ≤ ∑ i : Fin C, ‖(w i : ℂ) * Complex.exp (Complex.I * (((pos i - pbar) * ω m : ℝ) : ℂ))‖ :=
        norm_sum_le _ _
    _ = ∑ i : Fin C, w i := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg (hw.1 i)]
        have hunit : ‖Complex.exp (Complex.I * (((pos i - pbar) * ω m : ℝ) : ℂ))‖ = 1 := by
          rw [mul_comm]
          exact Complex.norm_exp_ofReal_mul_I _
        rw [hunit, mul_one]
    _ = 1 := hw.2

/-- RD-DC-1: For simplex weights `w`, `‖ψ_m‖ ≤ 1` and separated DC reconstruction is exact:
`⟨R(t) q, R(p̄) k_rel⟩ + ⟨R(t - p̄) q, Ψ ⊙ μ⟩ = ∑ w_i ⟨R(t) q, R(p_i) k_i⟩`. -/
def RD_DC_1_stmt : Prop :=
  ∀ (M N C : ℕ) (ω : Fin M → ℝ) (w : Fin C → ℝ) (pos : Fin C → ℝ)
    (k : Fin C → RopeVec M N) (μ q : RopeVec M N) (t pbar : ℝ),
    IsProb w →
    (∀ m, ‖psi ω w pos pbar m‖ ≤ 1) ∧
      ropeInner (rope ω t q) (rope ω pbar (kRel ω w pos k μ pbar)) +
          ropeInner (rope ω (t - pbar) q) (dcApply (psi ω w pos pbar) μ) =
        ∑ i : Fin C, w i * ropeInner (rope ω t q) (rope ω (pos i) (k i))

theorem RD_DC_1 : RD_DC_1_stmt := by
  intro M N C ω w pos k μ q t pbar hw
  refine ⟨norm_psi_le_one ω w pos pbar hw, ?_⟩
  have hrel' :
      ropeInner (rope ω (t - pbar) q) (dcApply (psi ω w pos pbar) μ) =
        ropeInner (rope ω t q) (rope ω pbar (dcApply (psi ω w pos pbar) μ)) := by
    have h1 := ropeInner_rope_same ω pbar (rope ω (t - pbar) q) (dcApply (psi ω w pos pbar) μ)
    rw [rope_add, add_sub_cancel] at h1
    exact h1.symm
  rw [hrel', rope_kRel, dc_shift_eq ω w pos μ pbar hw.2, ← ropeInner_add_right,
    ← Finset.sum_add_distrib]
  have hsum :
      (∑ i : Fin C, (w i • rope ω (pos i) (k i - μ) + w i • rope ω (pos i) μ)) =
        ∑ i : Fin C, w i • rope ω (pos i) (k i) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← smul_add, ← rope_add_vec, sub_add_cancel]
  rw [hsum, ropeInner_sum_right]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [ropeInner_smul_right]

theorem RD_DC_1_nonvacuous :
    ∃ (M N C : ℕ) (_ : Fin M → ℝ) (w : Fin C → ℝ) (_ : Fin C → ℝ)
      (_ : Fin C → RopeVec M N) (_ _ : RopeVec M N) (_ _ : ℝ), IsProb w :=
  ⟨0, 0, 1, Fin.elim0, fun _ => 1, fun _ => 0, fun _ => (Fin.elim0, Fin.elim0),
    (Fin.elim0, Fin.elim0), (Fin.elim0, Fin.elim0), 0, 0,
    ⟨fun _ => zero_le_one, by simp⟩⟩

/-! ## Semigroup composition (`RD-SEMI-1` main + refute) -/

/-- Absolute moment `(M, Z)` where `Z = M · R(p̄) · k_rel`. Forms an `AddCommMonoid`. -/
structure Moment (M N : ℕ) where
  mass : ℝ
  vec : RopeVec M N

instance {M N : ℕ} : Zero (Moment M N) := ⟨⟨0, 0⟩⟩
instance {M N : ℕ} : Add (Moment M N) := ⟨fun a b => ⟨a.mass + b.mass, a.vec + b.vec⟩⟩

@[ext]
theorem Moment.ext {M N : ℕ} {a b : Moment M N} (hm : a.mass = b.mass) (hv : a.vec = b.vec) :
    a = b := by
  cases a; cases b; simp_all

instance {M N : ℕ} : AddCommMonoid (Moment M N) where
  add_assoc a b c := Moment.ext (add_assoc _ _ _) (add_assoc _ _ _)
  zero_add a := Moment.ext (zero_add _) (zero_add _)
  add_zero a := Moment.ext (add_zero _) (add_zero _)
  add_comm a b := Moment.ext (add_comm _ _) (add_comm _ _)
  nsmul := nsmulRec

/-- `compose_relative_blocks` (`core/rope_dc.py:173-195`): returns `(P, parent_k_rel)`. -/
noncomputable def composeRel {M N K : ℕ} (ω : Fin M → ℝ) (ks : Fin K → RopeVec M N)
    (cs ms : Fin K → ℝ) : ℝ × RopeVec M N :=
  let Mtot := ∑ c : Fin K, ms c
  let P := (∑ c : Fin K, ms c * cs c) / Mtot
  (P, (1 / Mtot) • ∑ c : Fin K, ms c • rope ω (cs c - P) (ks c))

/-- RD-SEMI-1 (main): Lifting the composed block by its mass-weighted center `P` equals the
mass-weighted average of lifted child keys (hence composition in absolute moment space is
an `AddCommMonoid` and associative). -/
def RD_SEMI_1_stmt : Prop :=
  ∀ (M N K : ℕ) (ω : Fin M → ℝ) (ks : Fin K → RopeVec M N) (cs ms : Fin K → ℝ),
    ∑ c : Fin K, ms c ≠ 0 →
    let res := composeRel ω ks cs ms
    rope ω res.1 res.2 = (1 / ∑ c : Fin K, ms c) • ∑ c : Fin K, ms c • rope ω (cs c) (ks c)

theorem RD_SEMI_1 : RD_SEMI_1_stmt := by
  intro M N K ω ks cs ms _
  dsimp only [composeRel]
  rw [rope_smul, rope_sum]
  congr 1
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [rope_smul, rope_add, add_sub_cancel]

theorem RD_SEMI_1_nonvacuous :
    ∃ (M N K : ℕ) (_ : Fin M → ℝ) (_ : Fin K → RopeVec M N) (_ : Fin K → ℝ) (ms : Fin K → ℝ),
      ∑ c : Fin K, ms c ≠ 0 :=
  ⟨0, 0, 1, Fin.elim0, fun _ => (Fin.elim0, Fin.elim0), fun _ => 0, fun _ => 1, by simp⟩

/-- RD-SEMI-1 (refute): The docstring (`core/rope_dc.py:182-184`) claims `compose_relative_blocks`
unconditionally equals `compress_relative_phase_key(all_raw_tokens)` with default unweighted mean
center `p̄ = (∑ pos_i) / C`. -/
def RD_SEMI_1_refute_stmt : Prop :=
  ∀ (M N K : ℕ) (ω : Fin M → ℝ) (ks : Fin (K + 1) → RopeVec M N) (pos ms : Fin (K + 1) → ℝ),
    ∑ c : Fin (K + 1), ms c ≠ 0 →
    let Mtot := ∑ c : Fin (K + 1), ms c
    let pbar := (∑ c : Fin (K + 1), pos c) / ((K + 1 : ℕ) : ℝ)
    (composeRel ω ks pos ms).2 =
      kRel ω (fun c => ms c / Mtot) pos ks (0 : RopeVec M N) pbar

theorem RD_SEMI_1_refute : ¬ RD_SEMI_1_refute_stmt := by
  intro h
  let ω : Fin 1 → ℝ := fun _ => 2 * Real.pi
  let k0 : RopeVec 1 0 := (fun _ => (1 : ℂ), Fin.elim0)
  let ks : Fin 2 → RopeVec 1 0 := fun _ => k0
  let pos : Fin 2 → ℝ := ![0, 1]
  let ms : Fin 2 → ℝ := ![3, 1]
  have hM : ∑ c : Fin 2, ms c ≠ 0 := by
    simp [ms, Fin.sum_univ_two]; norm_num
  have heq := h 1 0 1 ω ks pos ms hM
  have h0 := congr_arg (fun v : RopeVec 1 0 => v.1 0) heq
  simp only [composeRel, kRel, ω, ks, k0, pos, ms, sub_zero, rope, rotC,
    Prod.fst_sum, Finset.sum_apply, Prod.smul_fst, Pi.smul_apply,
    Complex.real_smul, mul_one] at h0
  rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two,
    Fin.sum_univ_two] at h0
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at h0
  have hLHS :
      ((1 / (3 + 1 : ℝ) : ℝ) : ℂ) *
          (((3 : ℝ) : ℂ) * Complex.exp (Complex.I * (((0 - (3 * 0 + 1 * 1) / (3 + 1)) * (2 * Real.pi) : ℝ) : ℂ)) +
            ((1 : ℝ) : ℂ) * Complex.exp (Complex.I * (((1 - (3 * 0 + 1 * 1) / (3 + 1)) * (2 * Real.pi) : ℝ) : ℂ))) =
        -Complex.I := by
    have e1 : Complex.I * (((0 - (3 * 0 + 1 * 1) / (3 + 1)) * (2 * Real.pi) : ℝ) : ℂ) =
        -((Real.pi : ℂ) / 2 * Complex.I) := by push_cast; ring
    have e2 : Complex.I * (((1 - (3 * 0 + 1 * 1) / (3 + 1)) * (2 * Real.pi) : ℝ) : ℂ) =
        3 * ((Real.pi : ℂ) / 2 * Complex.I) := by push_cast; ring
    rw [e1, e2, Complex.exp_neg, Complex.exp_pi_div_two_mul_I]
    have e3 : Complex.exp (3 * ((Real.pi : ℂ) / 2 * Complex.I)) = -Complex.I := by
      have : 3 * ((Real.pi : ℂ) / 2 * Complex.I) =
          (Real.pi : ℂ) * Complex.I + (Real.pi : ℂ) / 2 * Complex.I := by ring
      rw [this, Complex.exp_add, Complex.exp_pi_mul_I, Complex.exp_pi_div_two_mul_I]
      ring
    rw [e3, Complex.inv_I]
    push_cast
    ring
  have hRHS :
      ((3 / (3 + 1 : ℝ) : ℝ) : ℂ) *
          Complex.exp (Complex.I * (((0 - (0 + 1) / ((1 + 1 : ℕ) : ℝ)) * (2 * Real.pi) : ℝ) : ℂ)) +
        ((1 / (3 + 1 : ℝ) : ℝ) : ℂ) *
          Complex.exp (Complex.I * (((1 - (0 + 1) / ((1 + 1 : ℕ) : ℝ)) * (2 * Real.pi) : ℝ) : ℂ)) =
        -1 := by
    have e1 : Complex.I * (((0 - (0 + 1) / ((1 + 1 : ℕ) : ℝ)) * (2 * Real.pi) : ℝ) : ℂ) =
        -((Real.pi : ℂ) * Complex.I) := by push_cast; ring
    have e2 : Complex.I * (((1 - (0 + 1) / ((1 + 1 : ℕ) : ℝ)) * (2 * Real.pi) : ℝ) : ℂ) =
        (Real.pi : ℂ) * Complex.I := by push_cast; ring
    rw [e1, e2, Complex.exp_neg, Complex.exp_pi_mul_I]
    push_cast
    ring
  rw [hLHS, hRHS] at h0
  have him := congr_arg Complex.im h0
  norm_num at him

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "RD-DEF-1", decl := ``yarnFreq, status := .exec,
    source := "core/rope_dc.py:23-76",
    note := "RoPESpec and YaRN frequency ramp formula over R." },
  { id := "RD-ROT-1", decl := ``RD_ROT_1, stmt? := ``RD_ROT_1_stmt, status := .proved,
    source := "core/rope_dc.py:96-131",
    note := "R(0) = I, R(a) o R(b) = R(a + b), and orthogonality <R(p) x, R(p) y> = <x, y>." },
  { id := "RD-REL-1", decl := ``RD_REL_1, stmt? := ``RD_REL_1_stmt, status := .proved,
    source := "core/rope_dc.py:134-170",
    note := "Center invariance R(p) kRel(p) = R(q) kRel(q)." },
  { id := "RD-DC-1", decl := ``RD_DC_1, stmt? := ``RD_DC_1_stmt,
    nonvacuous? := ``RD_DC_1_nonvacuous, status := .proved,
    source := "core/rope_dc.py:12-13, 198-260",
    note := "||psi_m|| <= 1 and separated DC inner-product exactness for simplex weights." },
  { id := "RD-SEMI-1", decl := ``RD_SEMI_1, stmt? := ``RD_SEMI_1_stmt,
    nonvacuous? := ``RD_SEMI_1_nonvacuous, status := .proved,
    source := "core/rope_dc.py:9-11, 173-195",
    note := "Moment AddCommMonoid and composeRel exactness at the mass-weighted center P." },
  { id := "RD-SEMI-1", role := "refute", decl := ``RD_SEMI_1_refute,
    stmt? := ``RD_SEMI_1_refute_stmt, status := .refuted,
    source := "core/rope_dc.py:182-184",
    note := "Counterexample with pos=[0,1], ms=[3,1], omega=2*pi: P=1/4 gives -i while default pbar=1/2 gives -1." },
  { id := "LX-ROPE-1", decl := ``loadOmegaTable, status := .exec,
    source := "torch_core/rope_ops.py:11-39",
    note := "Runtime omega table loaded verbatim from safetensors as Fin M -> Float32." },
  { id := "LX-ROPE-2", decl := ``LX_ROPE_2, stmt? := ``LX_ROPE_2_stmt, status := .proved,
    source := "torch_core/rope_ops.py:59-92",
    note := "Group law R(a)(R(b) x) = R(a + b) x and relative-phase inner product <R(a) x, R(b) y> = <x, R(b - a) y>." },
  { id := "LX-ROPE-2", role := "exec-spec", decl := ``applyRopePartial, status := .exec,
    source := "torch_core/rope_ops.py:59-92",
    note := "Explicit real half-split pair rotation with NoPE tail untouched." },
  { id := "LX-ROPE-3", decl := ``LX_ROPE_3, stmt? := ``LX_ROPE_3_stmt,
    nonvacuous? := ``LX_ROPE_3_nonvacuous, status := .proved,
    source := "torch_core/rope_ops.py:147-188",
    note := "dc_shift: R(pbar)(psi * mu) = sum w_i R(pos_i) mu whenever sum w_i = 1." },
  { id := "LX-ROPE-5", decl := ``LX_ROPE_5, stmt? := ``LX_ROPE_5_stmt, status := .proved,
    source := "torch_core/rope_ops.py:191-226",
    note := "Separated DC dot-product bilinearity." }
]

end Lux.Spec.Rope

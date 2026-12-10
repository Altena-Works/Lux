import Mathlib.Analysis.Convex.Hull
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Matrix.Mul
import Lux.Spec.Basic
import Lux.Spec.Rope
import Lux.Spec.DualSlot
import Lux.Spec.Compress
import Lux.Registry.Types

/-!
# Runtime Adapter Specifications (`Lux.Spec.Adapter`)

Formalizes `src/photon_r/torch_core/adapter.py` and the adapter-side compression/translation
invariants in `src/photon_r/torch_core/ragged_kv.py`:

- `LX-ADP-1` (`interface`): `RelaxedLoRA` shared-base + low-rank `(1/r) B(Ax)` interface.
- `LX-ADP-IO-1` (`interface`): `AdapterFile` safetensors key/alias contract.
- `LX-ADP-2` (`exec`): `salience` logit formula over the block axis.
- `LX-ADP-3` (`proved`): `min_entropy_dual_slot` exact real invariants (inactive clamps,
  `m1 + m2 = C`, `m1, m2 ∈ [1, C - 1]`, `IsProb p1`, `IsProb p2`, `p2 = α / m2`).
- `LX-ADP-4` (`proved`): Zero-Breaker theorem (`effKey` cancels `μ`, inner product `≤ max`,
  single-slot and dual-slot Jensen partition-mass bounds).
- `LX-ADP-5` (`proved`): translation invariance of `(kRel, psi)` and the contiguity precondition
  for canonical `0..C-1` block compression.
- `LX-ADP-6` (`exec` + `prove`): `valueSlot` residual value path and convex-hull membership when
  `r = 0`.
- `LX-ADP-7` (`interface`): `TierBias` table with `τ[:, 0] = 0` and load-time precondition
  `τ ≤ 0`.
-/

namespace Lux.Spec.Adapter

open Finset Lux.Spec Lux.Spec.Rope Lux.Spec.DualSlot Lux.Spec.Compress

/-! ## LX-ADP-1: RelaxedLoRALinear interface -/

/-- `RelaxedLoRALinear` (`torch_core/adapter.py:78-95, 291-333`): shared linear base `W, b`
plus per-layer low-rank branch `(1 / r) * B (A x)` (default `r = 8`, `B` zero-initialized). -/
structure RelaxedLoRA (i o r : ℕ) where
  W : Matrix (Fin o) (Fin i) ℝ
  b : Fin o → ℝ
  A : Matrix (Fin r) (Fin i) ℝ
  B : Matrix (Fin o) (Fin r) ℝ

/-- Forward pass `W x + b + (1 / r) • B (A x)` of `RelaxedLoRA`. -/
noncomputable def RelaxedLoRA.apply {i o r : ℕ} (L : RelaxedLoRA i o r) (x : Fin i → ℝ) :
    Fin o → ℝ :=
  L.W.mulVec x + L.b + ((1 : ℝ) / (r : ℝ)) • L.B.mulVec (L.A.mulVec x)

theorem RelaxedLoRA.apply_zero_B {i o r : ℕ} (W : Matrix (Fin o) (Fin i) ℝ) (b : Fin o → ℝ)
    (A : Matrix (Fin r) (Fin i) ℝ) (x : Fin i → ℝ) :
    (RelaxedLoRA.mk W b A 0).apply x = W.mulVec x + b := by
  simp [RelaxedLoRA.apply]

/-! ## LX-ADP-IO-1: Adapter safetensors file contract -/

/-- Metadata for one stored safetensors tensor (`dtype` tag and shape). -/
structure TensorMeta where
  dtype : String
  shape : List ℕ
  deriving DecidableEq, Repr

/-- Safetensors adapter file contract (`torch_core/adapter.py:362-379`): deduplicated tensors,
explicit `__metadata__` alias map for shared weights, and active KV-source layer list. -/
structure AdapterFile where
  format : String
  layers : List ℕ
  tensors : String → Option TensorMeta
  aliases : String → Option String

/-- Resolve a tensor key either directly or through the `__metadata__` alias table. -/
def AdapterFile.resolve (f : AdapterFile) (key : String) : Option TensorMeta :=
  match f.tensors key with
  | some t => some t
  | none => (f.aliases key).bind f.tensors

/-- Optional per-layer keys allowed to be absent (defaulting to zero on load). -/
def AdapterFile.optionalPerLayerKeys : List String :=
  ["key_contrast_sal_weight", "val_res_sal_weight"]

/-- Required per-layer keys (either stored directly or resolved via `alias`). -/
def AdapterFile.requiredPerLayerKeys : List String :=
  [ "mu_k", "mu_v", "omega", "log_tau", "val_res_scale", "delta_tier_123",
    "salience_out.weight", "salience_out.bias",
    "salience_proj.lora_a", "salience_proj.lora_b",
    "salience_proj.shared_linear.weight", "salience_proj.shared_linear.bias",
    "val_in.lora_a", "val_in.lora_b",
    "val_in.shared_linear.weight", "val_in.shared_linear.bias",
    "val_out.lora_a", "val_out.lora_b",
    "val_out.shared_linear.weight", "val_out.shared_linear.bias" ]

/-- Structural well-formedness: every required per-layer tensor resolves in `f`. -/
def AdapterFile.WellFormed (f : AdapterFile) : Prop :=
  ∀ l ∈ f.layers, ∀ k ∈ AdapterFile.requiredPerLayerKeys,
    (f.resolve s!"layers.{l}.{k}").isSome = true

/-! ## LX-ADP-2: Salience logits (`adapter.py:169-202`) -/

/-- SiLU activation `x / (1 + exp(-x))`. -/
noncomputable def silu (x : ℝ) : ℝ := x / (1 + Real.exp (-x))

/-- Euclidean `L2` norm `√(∑ v_j²)`. -/
noncomputable def l2Norm {D : ℕ} (v : Fin D → ℝ) : ℝ :=
  Real.sqrt (∑ j : Fin D, (v j) ^ 2)

/-- Block-relative normalized contrast `‖X_i - mean(X)‖₂ / max(mean_t ‖X_t - mean(X)‖₂, 1e-6)`. -/
noncomputable def blockContrast {C D : ℕ} (X : Fin (C + 1) → Fin D → ℝ) (i : Fin (C + 1)) : ℝ :=
  let meanVec : Fin D → ℝ := fun j => (∑ t : Fin (C + 1), X t j) / ((C + 1 : ℕ) : ℝ)
  let dev : Fin (C + 1) → ℝ := fun t => l2Norm (fun j => X t j - meanVec j)
  let meanDev : ℝ := (∑ t : Fin (C + 1), dev t) / ((C + 1 : ℕ) : ℝ)
  dev i / max meanDev ((1 : ℝ) / 1000000)

/-- Per-layer parameters of the salience network (`torch_core/adapter.py:169-202`). -/
structure SalienceParams (H D : ℕ) where
  muK : Fin H → Fin D → ℝ
  muV : Fin H → Fin D → ℝ
  salProj : RelaxedLoRA D 64 8
  salOutW : Fin 64 → ℝ
  salOutB : ℝ
  keyContrastW : Fin H → ℝ
  valResSalW : Fin H → ℝ
  logTau : Fin H → ℝ

/-- Salience logits `s_i` over the block axis for KV head `h` (`torch_core/adapter.py:169-202`). -/
noncomputable def salience {H D C : ℕ} (P : SalienceParams H D) (h : Fin H)
    (K V : Fin (C + 1) → Fin D → ℝ) (i : Fin (C + 1)) : ℝ :=
  let kTilde : Fin (C + 1) → Fin D → ℝ := fun t j => K t j - P.muK h j
  let vTilde : Fin (C + 1) → Fin D → ℝ := fun t j => V t j - P.muV h j
  let hid : Fin 64 → ℝ := fun u => silu (P.salProj.apply (kTilde i) u)
  let learned : ℝ := (∑ u : Fin 64, P.salOutW u * hid u) + P.salOutB
  let raw : ℝ := l2Norm (kTilde i) + learned +
    P.keyContrastW h * blockContrast kTilde i + P.valResSalW h * blockContrast vTilde i
  raw / Real.exp (max (-2) (min 2 (P.logTau h)))

/-! ## LX-ADP-3: `min_entropy_dual_slot` exact real invariants (`adapter.py:52-75`) -/

/-- Closed-form dual-slot split from any probability distribution `π` on `C = n + 2 ≥ 2` tokens
(`torch_core/adapter.py:52-75`). -/
noncomputable def minEntropyDualSlot {n : ℕ} (π : Fin (n + 2) → ℝ) : DualSlotWeights (n + 2) :=
  let πMax := Finset.univ.sup' Finset.univ_nonempty π
  let m2Raw := max 1 (min ((n + 1 : ℕ) : ℝ) (1 / πMax))
  let α := fun i => max 0 (min 1 (m2Raw * π i))
  let m2' := ∑ i : Fin (n + 2), α i
  let m1' := ∑ i : Fin (n + 2), (1 - α i)
  { p1 := fun i => (1 - α i) / m1'
    p2 := π
    α := α
    m1 := m1'
    m2 := m2' }

private theorem isProb_sup_bounds {n : ℕ} {π : Fin (n + 2) → ℝ} (hπ : IsProb π) :
    (0 : ℝ) < Finset.univ.sup' Finset.univ_nonempty π ∧
      Finset.univ.sup' Finset.univ_nonempty π ≤ 1 := by
  set πMax := Finset.univ.sup' Finset.univ_nonempty π
  constructor
  · by_contra hle
    push Not at hle
    have hsum : ∑ i : Fin (n + 2), π i ≤ 0 :=
      Finset.sum_nonpos fun i _ => le_trans (Finset.le_sup' π (Finset.mem_univ i)) hle
    linarith [hπ.2]
  · rw [Finset.sup'_le_iff]
    intro i _
    have hle : π i ≤ ∑ j : Fin (n + 2), π j :=
      Finset.single_le_sum (fun j _ => hπ.1 j) (Finset.mem_univ i)
    rwa [hπ.2] at hle

/-- LX-ADP-3: For any probability vector `π` on `C = n + 2 ≥ 2` tokens, `minEntropyDualSlot` has
inactive clamps (`α_i = m2 * π_i`), exact complementary mass `m1 + m2 = C`, `m1, m2 ∈ [1, C - 1]`,
simplex slot weights `p1, p2`, per-token mass `(1 - α_i) + α_i = 1`, and `p2 = α / m2`. -/
def LX_ADP_3_stmt : Prop :=
  ∀ (n : ℕ) (π : Fin (n + 2) → ℝ),
    IsProb π →
    let w := minEntropyDualSlot π
    let πMax := Finset.univ.sup' Finset.univ_nonempty π
    let m2Raw := max (1 : ℝ) (min ((n + 1 : ℕ) : ℝ) (1 / πMax))
    (∀ i, w.α i = m2Raw * π i ∧ 0 ≤ w.α i ∧ w.α i ≤ 1) ∧
      w.m2 = m2Raw ∧
      (1 ≤ w.m2 ∧ w.m2 ≤ ((n + 1 : ℕ) : ℝ)) ∧
      (w.m1 = ((n + 2 : ℕ) : ℝ) - w.m2 ∧ 1 ≤ w.m1) ∧
      IsProb w.p1 ∧ IsProb w.p2 ∧
      (∀ i, (1 - w.α i) + w.α i = 1) ∧
      w.m1 + w.m2 = ((n + 2 : ℕ) : ℝ) ∧
      (∀ i, w.p2 i = w.α i / w.m2)

theorem LX_ADP_3 : LX_ADP_3_stmt := by
  intro n π hπ
  obtain ⟨hpos, hle1⟩ := isProb_sup_bounds hπ
  set πMax := Finset.univ.sup' Finset.univ_nonempty π
  set m2Raw := max (1 : ℝ) (min ((n + 1 : ℕ) : ℝ) (1 / πMax))
  set w := minEntropyDualSlot π
  have hn1 : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_le_succ (Nat.zero_le n)
  have h1_le_inv : (1 : ℝ) ≤ 1 / πMax := (one_le_div hpos).2 hle1
  have hm2Raw_eq : m2Raw = min ((n + 1 : ℕ) : ℝ) (1 / πMax) :=
    max_eq_right (le_min hn1 h1_le_inv)
  have hm2Raw_ge1 : 1 ≤ m2Raw := le_max_left _ _
  have hm2Raw_le : m2Raw ≤ ((n + 1 : ℕ) : ℝ) := by rw [hm2Raw_eq]; exact min_le_left _ _
  have hmul_bounds : ∀ i : Fin (n + 2), 0 ≤ m2Raw * π i ∧ m2Raw * π i ≤ 1 := by
    intro i
    have hm2_le_inv : m2Raw ≤ 1 / πMax := by rw [hm2Raw_eq]; exact min_le_right _ _
    have hpi_le : π i ≤ πMax := Finset.le_sup' π (Finset.mem_univ i)
    refine ⟨mul_nonneg (le_trans zero_le_one hm2Raw_ge1) (hπ.1 i), ?_⟩
    calc m2Raw * π i ≤ (1 / πMax) * πMax :=
          mul_le_mul hm2_le_inv hpi_le (hπ.1 i) (div_nonneg zero_le_one hpos.le)
      _ = 1 := one_div_mul_cancel hpos.ne'
  have hα_eq : ∀ i : Fin (n + 2), w.α i = m2Raw * π i := fun i => by
    have hb := hmul_bounds i
    dsimp only [w, minEntropyDualSlot]
    rw [min_eq_right hb.2, max_eq_right hb.1]
  have hm2_eq : w.m2 = m2Raw := by
    change ∑ i : Fin (n + 2), w.α i = m2Raw
    simp_rw [hα_eq]
    rw [← Finset.mul_sum, hπ.2, mul_one]
  have hm1_eq : w.m1 = ((n + 2 : ℕ) : ℝ) - w.m2 := by
    change ∑ i : Fin (n + 2), (1 - w.α i) = ((n + 2 : ℕ) : ℝ) - ∑ i : Fin (n + 2), w.α i
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_one]
  have hC : ((n + 1 : ℕ) : ℝ) + 1 = ((n + 2 : ℕ) : ℝ) := by push_cast; ring
  have hm1_ge1 : 1 ≤ w.m1 := by linarith
  have hm1_pos : (0 : ℝ) < w.m1 := lt_of_lt_of_le zero_lt_one hm1_ge1
  have hm2_ne : w.m2 ≠ 0 := (lt_of_lt_of_le zero_lt_one (hm2_eq ▸ hm2Raw_ge1)).ne'
  have hα_le1 : ∀ i : Fin (n + 2), w.α i ≤ 1 := fun i => by
    rw [hα_eq i]
    exact (hmul_bounds i).2
  have hp1 : IsProb w.p1 := by
    refine ⟨fun i => div_nonneg (sub_nonneg.2 (hα_le1 i)) hm1_pos.le, ?_⟩
    change ∑ i : Fin (n + 2), (1 - w.α i) / w.m1 = 1
    rw [← Finset.sum_div]
    exact div_self hm1_pos.ne'
  refine ⟨fun i => ⟨hα_eq i, hα_eq i ▸ (hmul_bounds i).1, hα_eq i ▸ (hmul_bounds i).2⟩,
    hm2_eq, ⟨hm2_eq ▸ hm2Raw_ge1, hm2_eq ▸ hm2Raw_le⟩, ⟨hm1_eq, hm1_ge1⟩,
    hp1, hπ, fun i => by ring, by linarith, fun i => ?_⟩
  change π i = w.α i / w.m2
  rw [hα_eq i, hm2_eq, mul_div_cancel_left₀ _ (hm2_eq ▸ hm2_ne)]

theorem LX_ADP_3_nonvacuous :
    ∃ (n : ℕ) (π : Fin (n + 2) → ℝ), IsProb π := by
  refine ⟨0, ![1, 0], ⟨fun i => by fin_cases i <;> norm_num, by simp [Fin.sum_univ_two]⟩⟩

/-! ## LX-ADP-4: Zero-Breaker theorem (`adapter.py:204-288`, `rope_ops.py:95-124`) -/

/-- Single-slot Jensen mass inequality for arbitrary positive total mass `m = ∑ w_i`. -/
theorem single_slot_jensen_mass {M N C : ℕ} (w : Fin (C + 1) → ℝ) (q : RopeVec M N)
    (x : Fin (C + 1) → RopeVec M N) (scale : ℝ)
    (hw : ∀ i, 0 ≤ w i) (hm : 0 < ∑ i : Fin (C + 1), w i) :
    let m := ∑ i : Fin (C + 1), w i
    m * Real.exp (ropeInner q (∑ i : Fin (C + 1), (w i / m) • x i) * scale) ≤
      ∑ i : Fin (C + 1), w i * Real.exp (ropeInner q (x i) * scale) := by
  set m := ∑ i : Fin (C + 1), w i
  have hm0 : m ≠ 0 := hm.ne'
  have hinner :
      ropeInner q (∑ i : Fin (C + 1), (w i / m) • x i) * scale =
        ∑ i : Fin (C + 1), (w i / m) * (ropeInner q (x i) * scale) := by
    rw [ropeInner_sum_right, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [ropeInner_smul_right]; ring
  dsimp only
  rw [hinner]
  have hsum1 : ∑ i : Fin (C + 1), w i / m = 1 := by
    rw [← Finset.sum_div, div_self hm0]
  have hj :
      Real.exp (∑ i : Fin (C + 1), (w i / m) * (ropeInner q (x i) * scale)) ≤
        ∑ i : Fin (C + 1), (w i / m) * Real.exp (ropeInner q (x i) * scale) := by
    simpa [smul_eq_mul] using
      convexOn_exp.map_sum_le (t := Finset.univ) (w := fun i => w i / m)
        (p := fun i => ropeInner q (x i) * scale)
        (fun i _ => div_nonneg (hw i) hm.le) hsum1 (fun _ _ => Set.mem_univ _)
  calc m * Real.exp (∑ i : Fin (C + 1), (w i / m) * (ropeInner q (x i) * scale))
      ≤ m * ∑ i : Fin (C + 1), (w i / m) * Real.exp (ropeInner q (x i) * scale) :=
        mul_le_mul_of_nonneg_left hj hm.le
    _ = ∑ i : Fin (C + 1), w i * Real.exp (ropeInner q (x i) * scale) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [← mul_assoc, mul_div_cancel₀ _ hm0]

/-- LX-ADP-4: Zero-Breaker theorem for the adapter's arena effective keys `E_s`:
1. `E_1, E_2` equal the convex combinations `∑ p_{s,i} R(pos_i) k_i` (independent of `μ`).
2. `⟨q, E_1⟩ ≤ max_i ⟨q, R(pos_i) k_i⟩` and `⟨q, E_2⟩ ≤ max_i ⟨q, R(pos_i) k_i⟩`.
3. Dual-slot partition mass never exceeds the raw partition mass:
   `m1 * exp(⟨q, E_1⟩ * scale) + m2 * exp(⟨q, E_2⟩ * scale) ≤ ∑ exp(⟨q, R(pos_i) k_i⟩ * scale)`. -/
def LX_ADP_4_stmt : Prop :=
  ∀ (M N C : ℕ) (ω : Fin M → ℝ) (p1 p2 : Fin (C + 1) → ℝ) (m1 m2 : ℝ)
    (pos : Fin (C + 1) → ℝ) (k : Fin (C + 1) → RopeVec M N) (μ q : RopeVec M N)
    (pbar scale : ℝ),
    0 ≤ m1 → 0 ≤ m2 → IsProb p1 → IsProb p2 → (∀ i, m1 * p1 i + m2 * p2 i = 1) →
    let E1 := assembleKey ω (kRel ω p1 pos k μ pbar) (psi ω p1 pos pbar) pbar μ
    let E2 := assembleKey ω (kRel ω p2 pos k μ pbar) (psi ω p2 pos pbar) pbar μ
    E1 = ∑ i : Fin (C + 1), p1 i • rope ω (pos i) (k i) ∧
      E2 = ∑ i : Fin (C + 1), p2 i • rope ω (pos i) (k i) ∧
      ropeInner q E1 ≤
        Finset.univ.sup' Finset.univ_nonempty (fun i => ropeInner q (rope ω (pos i) (k i))) ∧
      ropeInner q E2 ≤
        Finset.univ.sup' Finset.univ_nonempty (fun i => ropeInner q (rope ω (pos i) (k i))) ∧
      m1 * Real.exp (ropeInner q E1 * scale) + m2 * Real.exp (ropeInner q E2 * scale) ≤
        ∑ i : Fin (C + 1), Real.exp (ropeInner q (rope ω (pos i) (k i)) * scale)

theorem LX_ADP_4 : LX_ADP_4_stmt := by
  intro M N C ω p1 p2 m1 m2 pos k μ q pbar scale hm1 hm2 hp1 hp2 hpart
  have h1 := CG_HULL_1 M N C ω p1 pos k μ q pbar hp1
  have h2 := CG_HULL_1 M N C ω p2 pos k μ q pbar hp2
  refine ⟨h1.1, h2.1, h1.2, h2.2, ?_⟩
  set s : Fin (C + 1) → ℝ := fun i => ropeInner q (rope ω (pos i) (k i)) * scale
  have he1 :
      ropeInner q (assembleKey ω (kRel ω p1 pos k μ pbar) (psi ω p1 pos pbar) pbar μ) * scale =
        ∑ i : Fin (C + 1), p1 i * s i := by
    rw [h1.1, ropeInner_sum_right, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [ropeInner_smul_right]; dsimp only [s]; ring
  have he2 :
      ropeInner q (assembleKey ω (kRel ω p2 pos k μ pbar) (psi ω p2 pos pbar) pbar μ) * scale =
        ∑ i : Fin (C + 1), p2 i * s i := by
    rw [h2.1, ropeInner_sum_right, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [ropeInner_smul_right]; dsimp only [s]; ring
  rw [he1, he2]
  exact DS_JENSEN_1 C s p1 p2 m1 m2 hm1 hm2 hp1 hp2 hpart

theorem LX_ADP_4_nonvacuous :
    ∃ (M N C : ℕ) (_ : Fin M → ℝ) (p1 p2 : Fin (C + 1) → ℝ) (m1 m2 : ℝ)
      (_ : Fin (C + 1) → ℝ) (_ : Fin (C + 1) → RopeVec M N) (_ _ : RopeVec M N)
      (_ _ : ℝ),
      0 ≤ m1 ∧ 0 ≤ m2 ∧ IsProb p1 ∧ IsProb p2 ∧ (∀ i, m1 * p1 i + m2 * p2 i = 1) := by
  refine ⟨0, 0, 1, Fin.elim0, ![1, 0], ![0, 1], 1, 1, fun _ => 0,
    fun _ => (Fin.elim0, Fin.elim0), (Fin.elim0, Fin.elim0), (Fin.elim0, Fin.elim0), 0, 1,
    zero_le_one, zero_le_one, ?_, ?_, ?_⟩
  · refine ⟨fun i => by fin_cases i <;> norm_num, by simp [Fin.sum_univ_two]⟩
  · refine ⟨fun i => by fin_cases i <;> norm_num, by simp [Fin.sum_univ_two]⟩
  · intro i; fin_cases i <;> norm_num

/-! ## LX-ADP-5: Translation invariance and contiguity precondition (`ragged_kv.py:437-599`) -/

/-- Canonical block positions `0, 1, …, C - 1`. -/
def canonPos {C : ℕ} (i : Fin C) : ℝ := (i.val : ℝ)

/-- Canonical block center `(C - 1) / 2`. -/
noncomputable def canonCenter (C : ℕ) : ℝ := ((C : ℝ) - 1) / 2

theorem kRel_shift {M N C : ℕ} (ω : Fin M → ℝ) (w : Fin C → ℝ) (pos : Fin C → ℝ)
    (k : Fin C → RopeVec M N) (μ : RopeVec M N) (pbar c : ℝ) :
    kRel ω w (fun i => pos i + c) k μ (pbar + c) = kRel ω w pos k μ pbar := by
  unfold kRel
  refine Finset.sum_congr rfl fun i _ => ?_
  have hsub : pos i + c - (pbar + c) = pos i - pbar := by ring
  rw [hsub]

theorem psi_shift {M C : ℕ} (ω : Fin M → ℝ) (w : Fin C → ℝ) (pos : Fin C → ℝ) (pbar c : ℝ) :
    psi ω w (fun i => pos i + c) (pbar + c) = psi ω w pos pbar := by
  funext m
  unfold psi
  refine Finset.sum_congr rfl fun i _ => ?_
  have hsub : pos i + c - (pbar + c) = pos i - pbar := by ring
  rw [hsub]

/-- LX-ADP-5: Under contiguity `∀ i, pos i = start + i`, compressing with canonical positions
`0..C-1` around `(C - 1)/2` produces the exact same `(kRel, psi)` as compressing at `pos` around
`pbar_abs = start + (C - 1)/2`, and assembling at `pbar_abs` recovers `∑ w_i R(pos_i) k_i`. -/
def LX_ADP_5_stmt : Prop :=
  ∀ (M N C : ℕ) (ω : Fin M → ℝ) (w : Fin C → ℝ) (pos : Fin C → ℝ)
    (k : Fin C → RopeVec M N) (μ : RopeVec M N) (start : ℝ),
    ∑ i : Fin C, w i = 1 →
    (∀ i : Fin C, pos i = start + (i.val : ℝ)) →
    let pbarAbs := start + canonCenter C
    kRel ω w pos k μ pbarAbs = kRel ω w canonPos k μ (canonCenter C) ∧
      psi ω w pos pbarAbs = psi ω w canonPos (canonCenter C) ∧
      assembleKey ω (kRel ω w canonPos k μ (canonCenter C))
          (psi ω w canonPos (canonCenter C)) pbarAbs μ =
        ∑ i : Fin C, w i • rope ω (pos i) (k i)

theorem LX_ADP_5 : LX_ADP_5_stmt := by
  intro M N C ω w pos k μ start hw hcontig
  have hpos_eq : pos = fun i => canonPos i + start := by
    funext i
    rw [hcontig i, canonPos, add_comm]
  have hpbar_eq : start + canonCenter C = canonCenter C + start := add_comm _ _
  have hk : kRel ω w pos k μ (start + canonCenter C) =
      kRel ω w canonPos k μ (canonCenter C) := by
    rw [hpos_eq, hpbar_eq, kRel_shift]
  have hpsi : psi ω w pos (start + canonCenter C) =
      psi ω w canonPos (canonCenter C) := by
    rw [hpos_eq, hpbar_eq, psi_shift]
  refine ⟨hk, hpsi, ?_⟩
  rw [← hk, ← hpsi]
  exact assembleKey_eq ω w pos k μ (start + canonCenter C) hw

theorem LX_ADP_5_nonvacuous :
    ∃ (M N C : ℕ) (_ : Fin M → ℝ) (w : Fin C → ℝ) (pos : Fin C → ℝ)
      (_ : Fin C → RopeVec M N) (_ : RopeVec M N) (start : ℝ),
      ∑ i : Fin C, w i = 1 ∧ (∀ i : Fin C, pos i = start + (i.val : ℝ)) :=
  ⟨0, 0, 1, Fin.elim0, fun _ => 1, fun i => (i.val : ℝ), fun _ => (Fin.elim0, Fin.elim0),
    (Fin.elim0, Fin.elim0), 0, by simp, fun i => by simp⟩

/-! ## LX-ADP-6: Value path (`exec` + `prove`, `adapter.py:136-140, 225-234, 265-270`) -/

/-- Value compression path per slot:
`v̄_s = ∑ p_i (v_i - μ_v)`, `v_s = v̄_s + r * mlp(v̄_s) + μ_v`. -/
noncomputable def valueSlot {C D : ℕ} (p : Fin C → ℝ) (V : Fin C → Fin D → ℝ)
    (μv : Fin D → ℝ) (r : ℝ) (mlp : (Fin D → ℝ) → (Fin D → ℝ)) : Fin D → ℝ :=
  let vbar : Fin D → ℝ := fun j => ∑ i : Fin C, p i * (V i j - μv j)
  fun j => vbar j + r * mlp vbar j + μv j

theorem valueSlot_eq_weighted_sum {C D : ℕ} (p : Fin C → ℝ) (V : Fin C → Fin D → ℝ)
    (μv : Fin D → ℝ) (r : ℝ) (mlp : (Fin D → ℝ) → (Fin D → ℝ)) (hp : ∑ i : Fin C, p i = 1) :
    valueSlot p V μv r mlp =
      (∑ i : Fin C, p i • V i) + r • mlp (∑ i : Fin C, p i • (V i - μv)) := by
  funext j
  have hvbar : (fun k => ∑ i : Fin C, p i * (V i k - μv k)) = ∑ i : Fin C, p i • (V i - μv) := by
    funext k
    simp [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.sub_apply]
  simp only [valueSlot, Pi.add_apply, Pi.smul_apply, Finset.sum_apply, smul_eq_mul, hvbar]
  have h1 : (∑ i : Fin C, p i * (V i j - μv j)) + μv j = ∑ i : Fin C, p i * V i j := by
    have hsplit : ∑ i : Fin C, p i * (V i j - μv j) =
        (∑ i : Fin C, p i * V i j) - (∑ i : Fin C, p i) * μv j := by
      simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
    rw [hsplit, hp, one_mul]
    ring
  linarith

/-- LX-ADP-6 (prove): When `IsProb p` and `r = 0` (as in both shipped v0.8 artifacts),
`valueSlot` equals the plain convex mean `∑ p_i • V_i` and lies in `convexHull ℝ (Set.range V)`. -/
def LX_ADP_6_prove_stmt : Prop :=
  ∀ (C D : ℕ) (p : Fin C → ℝ) (V : Fin C → Fin D → ℝ) (μv : Fin D → ℝ)
    (mlp : (Fin D → ℝ) → (Fin D → ℝ)),
    IsProb p →
    valueSlot p V μv 0 mlp = ∑ i : Fin C, p i • V i ∧
      valueSlot p V μv 0 mlp ∈ convexHull ℝ (Set.range V)

theorem LX_ADP_6_prove : LX_ADP_6_prove_stmt := by
  intro C D p V μv mlp hp
  have heq : valueSlot p V μv 0 mlp = ∑ i : Fin C, p i • V i := by
    rw [valueSlot_eq_weighted_sum p V μv 0 mlp hp.2, zero_smul, add_zero]
  refine ⟨heq, ?_⟩
  rw [heq]
  exact (convex_convexHull ℝ (Set.range V)).sum_mem
    (fun i _ => hp.1 i) hp.2 (fun i _ => subset_convexHull ℝ (Set.range V) ⟨i, rfl⟩)

theorem LX_ADP_6_prove_nonvacuous :
    ∃ (C D : ℕ) (p : Fin C → ℝ) (_ : Fin C → Fin D → ℝ) (_ : Fin D → ℝ)
      (_ : (Fin D → ℝ) → (Fin D → ℝ)), IsProb p :=
  ⟨1, 0, fun _ => 1, fun _ => Fin.elim0, Fin.elim0, id, ⟨fun _ => zero_le_one, by simp⟩⟩

/-! ## LX-ADP-7: Tier bias interface (`adapter.py:142-150`, `trainer.py:387-392`) -/

/-- Tier bias table `τ ∈ ℝ^{Hq × 4}` with `τ[:, 0] = 0` and load-time precondition `τ ≤ 0`. -/
structure TierBias (Hq : ℕ) where
  τ : Fin Hq → Fin 4 → ℝ
  h0 : ∀ h : Fin Hq, τ h 0 = 0
  hneg : ∀ (h : Fin Hq) (t : Fin 4), τ h t ≤ 0

/-- Trainer non-positivity transform `-softplus(δ) = -log(1 + exp(δ))`. -/
noncomputable def negSoftplus (δ : ℝ) : ℝ := -Real.log (1 + Real.exp δ)

theorem negSoftplus_le_zero (δ : ℝ) : negSoftplus δ ≤ 0 := by
  unfold negSoftplus
  have h1 : (1 : ℝ) ≤ 1 + Real.exp δ := by linarith [Real.exp_pos δ]
  linarith [Real.log_nonneg h1]

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "LX-ADP-1", decl := ``RelaxedLoRA.apply, status := .interface,
    source := "torch_core/adapter.py:78-95, 291-333",
    note := "RelaxedLoRA shared-base + low-rank (1/r)*B(A x) interface; apply_zero_B checks B=0 init." },
  { id := "LX-ADP-IO-1", decl := ``AdapterFile, status := .interface,
    source := "torch_core/adapter.py:362-379",
    note := "Safetensors adapter contract: required/optional per-layer keys and __metadata__ alias resolution." },
  { id := "LX-ADP-2", decl := ``salience, status := .exec,
    source := "torch_core/adapter.py:169-202",
    note := "Salience logit specification over the block axis with SiLU MLP and key/value contrast terms." },
  { id := "LX-ADP-3", decl := ``LX_ADP_3, stmt? := ``LX_ADP_3_stmt,
    nonvacuous? := ``LX_ADP_3_nonvacuous, status := .proved,
    source := "torch_core/adapter.py:52-75",
    note := "minEntropyDualSlot invariants over R: inactive clamps, m1+m2=C, m1,m2 in [1,C-1], IsProb p1/p2, p2=alpha/m2." },
  { id := "LX-ADP-4", decl := ``LX_ADP_4, stmt? := ``LX_ADP_4_stmt,
    nonvacuous? := ``LX_ADP_4_nonvacuous, status := .proved,
    source := "torch_core/adapter.py:204-288; torch_core/rope_ops.py:95-124; torch_core/ragged_kv.py:538-541, 586",
    note := "Zero-Breaker theorem: exact mu cancellation, inner-product bound <= max, and dual-slot Jensen mass bound." },
  { id := "LX-ADP-5", decl := ``LX_ADP_5, stmt? := ``LX_ADP_5_stmt,
    nonvacuous? := ``LX_ADP_5_nonvacuous, status := .proved,
    source := "torch_core/ragged_kv.py:437-458, 518-519, 586, 591-599",
    note := "Translation invariance of (kRel, psi) and canonical 0..C-1 compression equivalence under contiguity." },
  { id := "LX-ADP-6", decl := ``valueSlot, status := .exec,
    source := "torch_core/adapter.py:136-140, 225-234, 265-270",
    note := "Per-slot value compression path with residual scale r_h and centered MLP." },
  { id := "LX-ADP-6", role := "prove", decl := ``LX_ADP_6_prove,
    stmt? := ``LX_ADP_6_prove_stmt, nonvacuous? := ``LX_ADP_6_prove_nonvacuous, status := .proved,
    source := "torch_core/adapter.py:136-140, 225-234, 265-270",
    note := "Proves valueSlot equals sum p_i V_i and lies in convexHull (range V) when r = 0 and IsProb p." },
  { id := "LX-ADP-7", decl := ``TierBias, status := .interface,
    source := "torch_core/adapter.py:142-150; retrofit/trainer.py:387-392",
    note := "Tier bias table interface with tau[:,0]=0 and load-time precondition tau<=0 (negSoftplus_le_zero checks trainer transform)." }
]

end Lux.Spec.Adapter

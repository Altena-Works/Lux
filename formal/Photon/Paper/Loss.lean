import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Photon.Paper.Hier

/-!
# PHOTON learning objective (PH-LOSS-1 … PH-LOSS-5)

PHOTON (arXiv:2512.20687v2), §2.2 "Learning Objective" (p.3-4, photon.txt:147-197):

* `L_PHOTON(θ; D) = L_token + α·L_rec`, `α ∈ ℝ_+` (`Lphoton`, PH-LOSS-1).
* `L_token = −∑_{i=1}^{T−1} log p_θ(t_{i+1} | t_{1:i})` (`Ltoken`, PH-LOSS-2).
* Eq.(1): `L_rec = ∑_{l=1}^{L} ∑_{g=1}^{M_l} D(X̂^(l−1)_{I_g^(l)}, X^(l−1)_{I_g^(l)})` with `D` the
  cosine distance `1 − CosineSimilarity`, "computed for each position and averaged"
  (`cosDist`, `chunkDist`, `Lrec` over abstract index sets, `LrecHier` over the paper's
  `I_g^(l)`, PH-LOSS-3).
* Range and zero set of the cosine distance, hence `L_rec ≥ 0` (`cosDist_spec`, PH-LOSS-4).
* Refutation: `L_rec = 0` does not give the bottleneck consistency `X̂^(L−1) = X^(L−1)` that
  §2.3.3 (p.5) says Eq.(1) encourages (`Lrec_zero_imp_consistent`, PH-LOSS-5).

Vectors live in `EuclideanSpace ℝ (Fin d)`; the paper's real-valued losses are `noncomputable`
over `ℝ`.
-/

namespace Photon.Paper.Loss

open Finset Photon.Paper.Hier

/-! ## Total objective (PH-LOSS-1) -/

/-- PH-LOSS-1, §2.2 p.3 (photon.txt:147-157): `L_PHOTON(θ; D) = L_token + α·L_rec` with
`α ∈ ℝ_+` (an `NNReal`). All main results (Tables 1-3) use `α = 0.0` (§3.1 p.6,
photon.txt:383-386; App. C.1 p.14, photon.txt:835-836), see `Lphoton_alpha_zero`.
Scale (inferred from Fig. 5, p.13): the reported α values (Fig. 4: 0.1-0.4; Fig. 5: 0.3, 0.1)
refer to the paper's mean-normalised losses, see `chunkDist`. Relative to `L_token`, the same
α weights `L_rec` in the sum forms `Ltoken`, `LrecHier` about `(∑_l M_l)/(T−1)` times as
heavily as in an objective that averages `L_token` over the `T−1` tokens and `L_rec` over the
`∑_l M_l` chunk terms: ≈ 640/2047 ≈ 0.31 at `T = 2048`, `C = (4,4)`. -/
def Lphoton (Ltok Lrec : ℝ) (α : NNReal) : ℝ := Ltok + (α : ℝ) * Lrec

/-- With the paper's main-result setting `α = 0`, `L_PHOTON = L_token`: `L_rec` has no
effect on the reported models (§3.1 p.6; App. C.1 p.14). -/
theorem Lphoton_alpha_zero (Ltok Lrec : ℝ) : Lphoton Ltok Lrec 0 = Ltok := by simp [Lphoton]

/-! ## Next-token loss (PH-LOSS-2) -/

/-- The prefix `t_{1:i} = [t_1, …, t_i]` of a 1-indexed token sequence `t`. -/
def tokPrefix {V : Type*} (t : ℕ → V) (i : ℕ) : List V := (List.range' 1 i).map t

/-- PH-LOSS-2, §2.2 "Next-Token Loss", p.3 (photon.txt:159-171):
`L_token = −∑_{i=1}^{T−1} log p_θ(t_{i+1} | t_{1:i})`, a sum (not a mean); `t_1` is not scored.
`p prefix v` is the model probability `p_θ(v | prefix)` (in the paper obtained from logits
computed from `X̂^(0)`; abstract here). Tokens are 1-indexed as in the paper. -/
noncomputable def Ltoken {V : Type*} (p : List V → V → ℝ) (t : ℕ → V) (T : ℕ) : ℝ :=
  -∑ i ∈ Icc 1 (T - 1), Real.log (p (tokPrefix t i) (t (i + 1)))

/-- `t_1` is not scored: a one-token sequence has zero loss. -/
example {V : Type*} (p : List V → V → ℝ) (t : ℕ → V) : Ltoken p t 1 = 0 := by simp [Ltoken]

/-- A sum, not a mean: with `p ≡ 1/2` and `T = 3`, `L_token = 2 log 2` (not `log 2`). -/
example {V : Type*} (t : ℕ → V) : Ltoken (fun _ _ => 1 / 2) t 3 = 2 * Real.log 2 := by
  simp only [Ltoken, one_div, Real.log_inv]
  norm_num [sum_Icc_succ_top]

/-! ## Reconstruction loss (PH-LOSS-3) -/

/-- Cosine similarity `⟨x, y⟩ / (‖x‖‖y‖)`. For a zero vector Lean's `a / 0 = 0` gives `0`
(inferred: the paper does not specify the epsilon for zero vectors; PyTorch's
`CosineSimilarity` also returns `0` there). -/
noncomputable def cosSim {d : ℕ} (x y : EuclideanSpace ℝ (Fin d)) : ℝ :=
  inner ℝ x y / (‖x‖ * ‖y‖)

/-- Cosine distance `D = 1 − CosineSimilarity` at one position (§2.2, p.4, photon.txt:187-190). -/
noncomputable def cosDist {d : ℕ} (x y : EuclideanSpace ℝ (Fin d)) : ℝ := 1 - cosSim x y

/-- The dissimilarity `D(Y_I, Z_I)` of Eq.(1) on an index set `I`: cosine distance "computed for
each position and averaged" (§2.2, p.4). Inferred: the average is taken per chunk, i.e. over
the `|I| = C_l` positions of the two subtensors (the paper leaves open whether it is per chunk
or over all positions and levels). The paper's Eq.(1) sums over chunks and levels, but Fig. 5
(p.13) plots a recursive loss of about 0.8 at initialisation and about 0.13 at the end, so the
logged quantity is a mean, not this sum: with `T = 2048` and `C = (4,4)`, `LrecHier` sums 640
chunk means and is about 640 when reconstructions are unrelated to the encoder states (cosine
distance ≈ 1), as at initialisation. Fig. 5 does not say which mean is used: global, per level,
or bottleneck only. -/
noncomputable def chunkDist {d : ℕ} (I : Finset ℕ) (Y Z : ℕ → EuclideanSpace ℝ (Fin d)) : ℝ :=
  (∑ j ∈ I, cosDist (Y j) (Z j)) / I.card

/-- Eq.(1) over abstract index sets: `L_rec = ∑_{l=1}^{L} ∑_{g=1}^{M l} D(X̂^(l−1)_{I l g},
X^(l−1)_{I l g})`. `Xh k` / `X k` are the decoder-side reconstruction `X̂^(k)` and the encoder
stream `X^(k)` (positions `ℕ → ℝ^{d k}`). Inferred: both streams of level `k` share the width
`d k` ("tensors of the same shape", p.4), although in the reported configurations the `l = 1`
decoder width (1664) differs from `D_0 = 416` (inventory PH-LOSS-3). -/
noncomputable def Lrec (L : ℕ) (M : ℕ → ℕ) (I : ℕ → ℕ → Finset ℕ) {d : ℕ → ℕ}
    (Xh X : (k : ℕ) → ℕ → EuclideanSpace ℝ (Fin (d k))) : ℝ :=
  ∑ l ∈ Icc 1 L, ∑ g ∈ Icc 1 (M l), chunkDist (I l g) (Xh (l - 1)) (X (l - 1))

/-- PH-LOSS-3, Eq.(1), §2.2 p.4 (photon.txt:174-197): `L_rec` on a PHOTON hierarchy, with
`M_l` and the 1-indexed chunk index sets `I_g^(l)` of `Photon.Paper.Hier`. -/
noncomputable def LrecHier (H : PhotonHier) {d : ℕ → ℕ}
    (Xh X : (k : ℕ) → ℕ → EuclideanSpace ℝ (Fin (d k))) : ℝ :=
  Lrec H.L H.M (fun l g => chunkIdx (H.C l) g) Xh X

/-! ## Properties of the cosine distance (PH-LOSS-4) -/

section CosDist

variable {d : ℕ}

theorem cosDist_nonneg (x y : EuclideanSpace ℝ (Fin d)) : 0 ≤ cosDist x y := by
  have := (abs_le.1 (abs_real_inner_div_norm_mul_norm_le_one x y)).2
  rw [cosDist, cosSim]
  linarith

theorem cosDist_le_two (x y : EuclideanSpace ℝ (Fin d)) : cosDist x y ≤ 2 := by
  have := (abs_le.1 (abs_real_inner_div_norm_mul_norm_le_one x y)).1
  rw [cosDist, cosSim]
  linarith

/-- `D(x, y) = 0` iff `y ≠ 0` and `x` is a positive multiple of `y` (holds for all `x`, `y`). -/
theorem cosDist_eq_zero_iff (x y : EuclideanSpace ℝ (Fin d)) :
    cosDist x y = 0 ↔ y ≠ 0 ∧ ∃ c : ℝ, 0 < c ∧ x = c • y := by
  rw [cosDist, sub_eq_zero, eq_comm, cosSim, ← real_inner_comm x y, mul_comm]
  exact real_inner_div_norm_mul_norm_eq_one_iff y x

theorem chunkDist_nonneg (I : Finset ℕ) (Y Z : ℕ → EuclideanSpace ℝ (Fin d)) :
    0 ≤ chunkDist I Y Z :=
  div_nonneg (sum_nonneg fun _ _ => cosDist_nonneg _ _) (Nat.cast_nonneg _)

theorem chunkDist_eq_zero_iff (I : Finset ℕ) (Y Z : ℕ → EuclideanSpace ℝ (Fin d)) :
    chunkDist I Y Z = 0 ↔ ∀ j ∈ I, cosDist (Y j) (Z j) = 0 := by
  rw [chunkDist, div_eq_zero_iff, Nat.cast_eq_zero, card_eq_zero,
    ← sum_eq_zero_iff_of_nonneg fun _ _ => cosDist_nonneg _ _]
  constructor
  · rintro (h | rfl)
    · exact h
    · exact sum_empty
  · exact Or.inl

end CosDist

theorem Lrec_nonneg (L : ℕ) (M : ℕ → ℕ) (I : ℕ → ℕ → Finset ℕ) {d : ℕ → ℕ}
    (Xh X : (k : ℕ) → ℕ → EuclideanSpace ℝ (Fin (d k))) : 0 ≤ Lrec L M I Xh X :=
  sum_nonneg fun _ _ => sum_nonneg fun _ _ => chunkDist_nonneg _ _ _

/-- `L_rec = 0` iff every scored position has cosine distance `0`. -/
theorem Lrec_eq_zero_iff_cosDist (L : ℕ) (M : ℕ → ℕ) (I : ℕ → ℕ → Finset ℕ) {d : ℕ → ℕ}
    (Xh X : (k : ℕ) → ℕ → EuclideanSpace ℝ (Fin (d k))) :
    Lrec L M I Xh X = 0 ↔
      ∀ l ∈ Icc 1 L, ∀ g ∈ Icc 1 (M l), ∀ j ∈ I l g,
        cosDist (Xh (l - 1) j) (X (l - 1) j) = 0 := by
  rw [Lrec, sum_eq_zero_iff_of_nonneg fun _ _ => sum_nonneg fun _ _ => chunkDist_nonneg _ _ _]
  refine forall₂_congr fun l _ => ?_
  rw [sum_eq_zero_iff_of_nonneg fun _ _ => chunkDist_nonneg _ _ _]
  exact forall₂_congr fun g _ => chunkDist_eq_zero_iff _ _ _

/-- PH-LOSS-4 (derived from the cosine distance of §2.2, p.4; inventory PH-LOSS-4): for nonzero
`x`, `y`, `D(x, y) ∈ [0, 2]` and `D(x, y) = 0 ↔ x = c·y` for some `c > 0`; hence `L_rec ≥ 0`,
and, when the encoder states at the scored positions are nonzero, `L_rec = 0` iff every
scored reconstruction is a positive multiple of its encoder state. -/
def cosDist_spec_stmt : Prop :=
  (∀ (d : ℕ) (x y : EuclideanSpace ℝ (Fin d)), x ≠ 0 → y ≠ 0 →
      0 ≤ cosDist x y ∧ cosDist x y ≤ 2 ∧ (cosDist x y = 0 ↔ ∃ c : ℝ, 0 < c ∧ x = c • y)) ∧
  (∀ (L : ℕ) (M : ℕ → ℕ) (I : ℕ → ℕ → Finset ℕ) (d : ℕ → ℕ)
      (Xh X : (k : ℕ) → ℕ → EuclideanSpace ℝ (Fin (d k))), 0 ≤ Lrec L M I Xh X) ∧
  (∀ (L : ℕ) (M : ℕ → ℕ) (I : ℕ → ℕ → Finset ℕ) (d : ℕ → ℕ)
      (Xh X : (k : ℕ) → ℕ → EuclideanSpace ℝ (Fin (d k))),
      (∀ l ∈ Icc 1 L, ∀ g ∈ Icc 1 (M l), ∀ j ∈ I l g, X (l - 1) j ≠ 0) →
      (Lrec L M I Xh X = 0 ↔
        ∀ l ∈ Icc 1 L, ∀ g ∈ Icc 1 (M l), ∀ j ∈ I l g,
          ∃ c : ℝ, 0 < c ∧ Xh (l - 1) j = c • X (l - 1) j))

theorem cosDist_spec : cosDist_spec_stmt :=
  ⟨fun _ x y _ hy => ⟨cosDist_nonneg x y, cosDist_le_two x y,
      (cosDist_eq_zero_iff x y).trans (and_iff_right hy)⟩,
    fun L M I _ Xh X => Lrec_nonneg L M I Xh X,
    fun L M I _ Xh X hX => (Lrec_eq_zero_iff_cosDist L M I Xh X).trans <|
      forall₂_congr fun l hl => forall₂_congr fun g hg => forall₂_congr fun j hj =>
        (cosDist_eq_zero_iff _ _).trans (and_iff_right (hX l hl g hg j hj))⟩

/-- The nested premises of `cosDist_spec_stmt`, which rule (d) of `Photon.Check` does not see
(the statement is a conjunction), are satisfiable: nonzero `x`, `y` exist, and a stream that is
nonzero everywhere (`X ≡ e₀`, width 1) is nonzero at the scored positions of every `L`, `M`,
`I`. -/
theorem cosDist_spec_premises :
    (∃ (d : ℕ) (x y : EuclideanSpace ℝ (Fin d)), x ≠ 0 ∧ y ≠ 0) ∧
    ∃ (d : ℕ → ℕ) (X : (k : ℕ) → ℕ → EuclideanSpace ℝ (Fin (d k))), ∀ k j, X k j ≠ 0 := by
  have hv : (EuclideanSpace.single 0 1 : EuclideanSpace ℝ (Fin 1)) ≠ 0 := by simp
  exact ⟨⟨1, _, _, hv, hv⟩, fun _ => 1, fun _ _ => _, fun _ _ => hv⟩

/-! ## `L_rec = 0` does not give exact reconstruction (PH-LOSS-5) -/

/-- The claim refuted by PH-LOSS-5, an inferred formal reading of §2.3.3, p.5
(photon.txt:302-311: a sufficient condition is bottleneck recursive consistency
`X̂^(L−1) = X^(L−1)`, and "Equation (1) explicitly encourages this consistency",
photon.txt:309-311; Def A.4): the optimum `L_rec = 0` of Eq.(1) yields Def A.4, i.e. on a
PHOTON hierarchy with `L ≥ 1` and nonzero streams, `L_rec = 0` forces `X̂^(L−1)_j = X^(L−1)_j`
at every bottleneck position `j ∈ [M_{L−1}]`. The paper does not state this implication. B.3,
p.13 (photon.txt:777-780) relies on its quantitative form: "the diminishing recursive term
suggests that the top-down pathway can closely approximate the encoder-side bottleneck state".
Cosine distance is scale-invariant, so `X̂ = c·X` with any `c > 0` gives `L_rec = 0` while
`‖X̂ − X‖ = |c − 1|·‖X‖` can be arbitrarily large. -/
def Lrec_zero_imp_consistent_stmt : Prop :=
  ∀ (H : PhotonHier) (d : ℕ → ℕ) (Xh X : (k : ℕ) → ℕ → EuclideanSpace ℝ (Fin (d k))),
    1 ≤ H.L → (∀ k j, Xh k j ≠ 0) → (∀ k j, X k j ≠ 0) → LrecHier H Xh X = 0 →
    ∀ j ∈ Icc 1 (H.M (H.L - 1)), Xh (H.L - 1) j = X (H.L - 1) j

/-- PH-LOSS-5 (refuted): cosine distance is scale-invariant, so `X̂ = 2·X` with `X ≠ 0` gives
`L_rec = 0` while `X̂ ≠ X` at every position. Witness: `toyHier` (`L = 3`, `C = (4,4,4)`),
width 1, `X ≡ e₀`, `X̂ ≡ 2·e₀`. -/
theorem Lrec_zero_imp_consistent : ¬ Lrec_zero_imp_consistent_stmt := by
  intro h
  set v : EuclideanSpace ℝ (Fin 1) := EuclideanSpace.single 0 1
  have hv : v ≠ 0 := by simp [v]
  have h2v : (2 : ℝ) • v ≠ 0 := smul_ne_zero two_ne_zero hv
  have hrec : LrecHier toyHier (d := fun _ => 1) (fun _ _ => (2 : ℝ) • v) (fun _ _ => v) = 0 :=
    (Lrec_eq_zero_iff_cosDist _ _ _ _ _).2 fun _ _ _ _ _ _ =>
      (cosDist_eq_zero_iff _ _).2 ⟨hv, 2, two_pos, rfl⟩
  have heq := h toyHier (fun _ => 1) (fun _ _ => (2 : ℝ) • v) (fun _ _ => v) (by decide)
    (fun _ _ => h2v) (fun _ _ => hv) hrec 1 (by decide)
  exact hv (by simpa [two_smul] using heq)

/-! ## Registry -/

open Photon.Registry in
/-- Registry rows of this module. -/
def registry : List Entry :=
  [ { id := "PH-LOSS-1", decl := ``Lphoton, status := .exec,
      source := "§2.2 p.3 (photon.txt:147-157); §3.1 p.6 (photon.txt:383-386); " ++
        "App. C.1 p.14 (photon.txt:835-836)",
      note := "α ∈ ℝ_+ is NNReal. All main results use α = 0, where L_PHOTON = L_token " ++
        "(Lphoton_alpha_zero)." },
    { id := "PH-LOSS-2", decl := ``Ltoken, status := .exec,
      source := "§2.2 Next-Token Loss, p.3 (photon.txt:159-171)",
      note := "Sum over i ∈ [T-1], not a mean; t_1 is not scored. p_θ(· | t_{1:i}) is an " ++
        "abstract conditional probability (the paper derives it from logits of X̂^(0)). " ++
        "Fig. 5a plots the per-token mean, not this sum." },
    { id := "PH-LOSS-3", decl := ``LrecHier, status := .exec,
      source := "§2.2 Recursive Loss, Eq.(1), p.4 (photon.txt:174-197); Table 10",
      note := "Defined via Lrec over abstract index sets. Inferred: the cosine distance is " ++
        "averaged per chunk (over the C_l positions); x/0 = 0 for zero vectors (epsilon " ++
        "unspecified); X̂^(l-1) and X^(l-1) share one width, although the reported l = 1 " ++
        "decoder width 1664 differs from D_0 = 416. Fig. 5 (p.13) logs a mean (≈ 0.8 → 0.13), " ++
        "not this sum (≈ 640 at initialisation for T = 2048, C = (4,4)); which mean is " ++
        "unspecified (see chunkDist)." },
    { id := "PH-LOSS-4", decl := ``cosDist_spec, stmt? := some ``cosDist_spec_stmt,
      status := .proved,
      source := "Derived from §2.2 p.4 (cosine distance definition)",
      note := "Statement is a conjunction (no top-level premises): cosDist range and zero " ++
        "set for nonzero x, y; L_rec ≥ 0; L_rec = 0 iff positive multiples, given nonzero " ++
        "encoder states at scored positions. The nested premises x ≠ 0, y ≠ 0 and X ≠ 0 at " ++
        "scored positions are not checked by (d); witness cosDist_spec_premises." },
    { id := "PH-LOSS-5", decl := ``Lrec_zero_imp_consistent,
      stmt? := some ``Lrec_zero_imp_consistent_stmt, status := .refuted,
      source := "§2.3.3 p.5 (photon.txt:302-311); App. A Def A.4; B.3 p.13 (photon.txt:777-780)",
      note := "Inferred reading of 'Eq.(1) encourages this consistency' (§2.3.3 p.5; relied " ++
        "on in B.3 p.13): L_rec = 0 implies bottleneck consistency X̂^(L-1) = X^(L-1). " ++
        "Witness X̂ = 2·X on toyHier. The chunker/Lemma A.5 consequence is not modelled here." } ]

end Photon.Paper.Loss

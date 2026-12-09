import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.GroupWithZero.Finset
import Mathlib.Algebra.Order.Interval.Finset.Basic
import Mathlib.Algebra.Order.Ring.Nat
import Mathlib.Order.Interval.Finset.Nat
import Photon.Registry.Types

/-!
# PHOTON hierarchy notation (PH-NOT-1, PH-IDX-1, PH-IDX-2)

Discrete part of the notation of PHOTON (arXiv:2512.20687v2), §2.1 "Notation" (p.2,
photon.txt:62-98) and Appendix A.1 "Preliminaries" (p.10, photon.txt:583-596):

* `[N] := {1, …, N}` is `Finset.Icc 1 N`.
* An `L`-level hierarchy with chunk lengths `C_l` (`l ∈ [L]`), `C_{≤l} := ∏_{k=1}^{l} C_k`,
  `B := C_{≤L}` and `T = G·B` (`PhotonHier`, `Cle`, `PhotonHier.B`).
* `M_0 := T`, `M_l := M_{l-1} / C_l`; here `M_l := T / C_{≤l}` and the recursion is proved
  (`PhotonHier.M_rec`, `PhotonHier.M_mul`).
* `I_g^(l) := {(g-1)C_l + i | i ∈ [C_l]}` (`chunkIdx`), 1-indexed as in the paper, and its
  0-indexed counterpart (`chunk0`, `offset0`, `chunkIdx0`).
* Token span of a level-`l` unit (`tokSpan`) and meta-context
  `J_g := {(g-1)B + 1, …, gB}` (`metaCtx`).

Everything is computable over `ℕ` / `Finset ℕ`. The real-valued notation of §2.1 (vocabulary
`V`, embeddings `X^(0)`, widths `D_l`, converter widths `R_l`, parameters `θ`) is not part of
this module.
-/

namespace Photon.Paper.Hier

open Finset

/-! ## Chunk index sets (PH-IDX-1) -/

/-- Paper §2.1, p.2 (photon.txt:84-90): the index set of the `g`-th level-`l` chunk,
`I_g^(l) := {(g-1)C_l + i | i ∈ [C_l]}`, written for a chunk length `C`. 1-indexed as in the
paper; meaningful for `g ≥ 1` (for `g = 0` natural subtraction makes it equal to `I_1`). -/
def chunkIdx (C g : ℕ) : Finset ℕ :=
  (Icc 1 C).image (fun i => (g - 1) * C + i)

/-- 0-indexed chunk of 0-indexed position `b` (inferred: the paper is 1-indexed;
PH-IDX-1 records "unit `b` belongs to chunk `⌊b / C_l⌋`" in 0-based form). -/
def chunk0 (C b : ℕ) : ℕ := b / C

/-- 0-indexed offset of position `b` inside its chunk (inferred, see `chunk0`). -/
def offset0 (C b : ℕ) : ℕ := b % C

/-- 0-indexed chunk `g` as a set of 0-indexed positions: `{g·C, …, (g+1)·C - 1}`
(inferred, see `chunk0`). -/
def chunkIdx0 (C g : ℕ) : Finset ℕ := Ico (g * C) ((g + 1) * C)

/-- Contiguity: `I_g = {(g-1)C + 1, …, gC}` for `g ≥ 1` (paper §2.1, p.2: "contiguous
blocks", and the subtensor `X_{I_g} = [X_{(g-1)C_l+1}, …, X_{gC_l}]`). -/
theorem chunkIdx_eq {C g : ℕ} (hg : 1 ≤ g) : chunkIdx C g = Icc ((g - 1) * C + 1) (g * C) := by
  obtain ⟨k, rfl⟩ : ∃ k, g = k + 1 := ⟨g - 1, by omega⟩
  rw [chunkIdx, image_add_left_Icc]
  simp [add_mul]

/-- Each chunk has exactly `C` members. -/
theorem card_chunkIdx (C g : ℕ) : (chunkIdx C g).card = C := by
  rw [chunkIdx, card_image_of_injective _ (add_right_injective _)]
  simp

/-- The 0-indexed decomposition `b = chunk0·C + offset0` with `offset0 < C`. -/
theorem chunk0_mul_add_offset0 (C b : ℕ) : chunk0 C b * C + offset0 C b = b :=
  Nat.div_add_mod' b C

theorem offset0_lt {C : ℕ} (hC : 0 < C) (b : ℕ) : offset0 C b < C := Nat.mod_lt b hC

/-- The 0-indexed chunk `g` is exactly the positions whose chunk is `g`. -/
theorem mem_chunkIdx0 {C : ℕ} (hC : 0 < C) (b g : ℕ) : b ∈ chunkIdx0 C g ↔ chunk0 C b = g := by
  have h1 := Nat.le_div_iff_mul_le (x := g) (y := b) hC
  have h2 := Nat.div_lt_iff_lt_mul (x := b) (y := g + 1) hC
  simp only [chunkIdx0, chunk0, mem_Ico]
  omega

/-- 1-indexed ↔ 0-indexed (inferred conversion): `x ∈ I_{g+1}` iff `x ≥ 1` and the
0-indexed position `x - 1` lies in 0-indexed chunk `g`. -/
theorem mem_chunkIdx_succ {C : ℕ} (hC : 0 < C) (g x : ℕ) :
    x ∈ chunkIdx C (g + 1) ↔ 1 ≤ x ∧ chunk0 C (x - 1) = g := by
  rw [chunkIdx_eq (by omega), mem_Icc, ← mem_chunkIdx0 hC, chunkIdx0, mem_Ico]
  simp only [Nat.add_sub_cancel, add_mul, one_mul]
  omega

/-- 1-indexed chunk `g + 1` is the 0-indexed chunk `g` shifted by one (inferred conversion). -/
theorem chunkIdx_succ_eq_image (C g : ℕ) : chunkIdx C (g + 1) = (chunkIdx0 C g).image (· + 1) := by
  ext x
  rw [chunkIdx_eq (by omega), mem_Icc, mem_image]
  simp only [chunkIdx0, mem_Ico, Nat.add_sub_cancel]
  constructor
  · rintro ⟨h1, h2⟩
    exact ⟨x - 1, ⟨by omega, by omega⟩, by omega⟩
  · rintro ⟨b, ⟨h1, h2⟩, rfl⟩
    omega

/-- The chunks `I_1, …, I_M` cover `[M·C]`. -/
theorem biUnion_chunkIdx (M C : ℕ) : (Icc 1 M).biUnion (chunkIdx C) = Icc 1 (M * C) := by
  rcases Nat.eq_zero_or_pos C with rfl | hC
  · ext x; simp [chunkIdx]
  ext x
  simp only [mem_biUnion, mem_Icc]
  constructor
  · rintro ⟨g, ⟨hg1, hgM⟩, hx⟩
    obtain ⟨k, rfl⟩ : ∃ k, g = k + 1 := ⟨g - 1, by omega⟩
    rw [mem_chunkIdx_succ hC] at hx
    have := (Nat.div_lt_iff_lt_mul (x := x - 1) (y := M) hC).1 (by simp only [chunk0] at hx; omega)
    omega
  · rintro ⟨h1, h2⟩
    have := (Nat.div_lt_iff_lt_mul (x := x - 1) (y := M) hC).2 (by omega)
    exact ⟨chunk0 C (x - 1) + 1, ⟨by omega, by simp only [chunk0]; omega⟩,
      (mem_chunkIdx_succ hC _ _).2 ⟨h1, rfl⟩⟩

/-- Distinct chunks `I_g`, `I_{g'}` with `g, g' ≥ 1` are disjoint. -/
theorem chunkIdx_pairwiseDisjoint (M C : ℕ) :
    Set.PairwiseDisjoint (↑(Icc 1 M) : Set ℕ) (chunkIdx C) := by
  intro g hg g' hg' hne
  rcases Nat.eq_zero_or_pos C with rfl | hC
  · simp [Function.onFun, chunkIdx]
  simp only [coe_Icc, Set.mem_Icc] at hg hg'
  obtain ⟨k, rfl⟩ : ∃ k, g = k + 1 := ⟨g - 1, by omega⟩
  obtain ⟨k', rfl⟩ : ∃ k', g' = k' + 1 := ⟨g' - 1, by omega⟩
  refine disjoint_left.2 fun x hx hx' => hne ?_
  rw [mem_chunkIdx_succ hC] at hx hx'
  omega

/-- Splitting a block of size `P·c` into `c` blocks of size `P` (1-indexed). -/
theorem chunkIdx_mul {P c : ℕ} (hP : 0 < P) (hc : 0 < c) (g : ℕ) :
    chunkIdx (P * c) (g + 1) = (chunkIdx c (g + 1)).biUnion (chunkIdx P) := by
  ext x
  simp only [mem_biUnion]
  rw [mem_chunkIdx_succ (Nat.mul_pos hP hc)]
  constructor
  · rintro ⟨hx, hdiv⟩
    refine ⟨chunk0 P (x - 1) + 1, (mem_chunkIdx_succ hc _ _).2 ⟨by omega, ?_⟩,
      (mem_chunkIdx_succ hP _ _).2 ⟨hx, rfl⟩⟩
    simpa only [chunk0, Nat.add_sub_cancel, Nat.div_div_eq_div_mul] using hdiv
  · rintro ⟨j, hj, hxj⟩
    obtain ⟨j', rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by have := ((mem_chunkIdx_succ hc _ _).1 hj).1; omega⟩
    rw [mem_chunkIdx_succ hc] at hj
    rw [mem_chunkIdx_succ hP] at hxj
    refine ⟨hxj.1, ?_⟩
    simp only [chunk0, Nat.add_sub_cancel] at hj hxj ⊢
    rw [← Nat.div_div_eq_div_mul, hxj.2, hj.2]

/-! ## The hierarchy (PH-NOT-1) -/

/-- Paper §2.1, p.2: `C_{≤l} := ∏_{k=1}^{l} C_k` (`C_{≤0} = 1`). -/
def Cle (C : ℕ → ℕ) (l : ℕ) : ℕ := ∏ k ∈ Icc 1 l, C k

/-- An `L`-level PHOTON hierarchy (paper §2.1 Notation, p.2; App. A.1, p.10).
`C l` is the chunk length `C_l`, used for `l ∈ [L]` (`C_l ∈ ℕ`, `C_l ≥ 1`); values outside
`[L]` are irrelevant. `T` is the sequence length and the paper assumes `T = G·B` with
`B = C_{≤L}` (A.1: "T = GB for an integer G"; §2.1: "T is divisible by C_{≤L}"). -/
structure PhotonHier where
  /-- Number of levels `L`. -/
  L : ℕ
  /-- Chunk length `C_l` of level `l ∈ [L]`. -/
  C : ℕ → ℕ
  /-- `C_l ≥ 1` for `l ∈ [L]` (§2.1: "Since C_l ≥ 1"). -/
  hC : ∀ l, 1 ≤ l → l ≤ L → 0 < C l
  /-- Number of meta-contexts `G`. -/
  G : ℕ
  /-- Sequence length `T`. -/
  T : ℕ
  /-- `T = G·B`, `B = C_{≤L}` (App. A.1, p.10). -/
  hT : T = G * Cle C L

namespace PhotonHier

variable (H : PhotonHier)

/-- Meta-context length `B := C_{≤L}` (App. A.1, p.10). -/
def B : ℕ := Cle H.C H.L

/-- Number of level-`l` units `M_l = T / C_{≤l}` (§2.1, p.2; p.4 writes `M_l ≈ T/C_{≤l}`).
The paper's recursive definition `M_0 := T`, `M_l := M_{l-1} / C_l` is `M_zero` / `M_rec`. -/
def M (l : ℕ) : ℕ := H.T / Cle H.C l

theorem Cle_zero : Cle H.C 0 = 1 := by simp [Cle]

theorem Cle_succ (l : ℕ) : Cle H.C (l + 1) = Cle H.C l * H.C (l + 1) :=
  prod_Icc_succ_top (by omega) _

theorem Cle_pos {l : ℕ} (hl : l ≤ H.L) : 0 < Cle H.C l :=
  prod_pos fun k hk => H.hC k (mem_Icc.1 hk).1 (by have := (mem_Icc.1 hk).2; omega)

theorem Cle_dvd {l l' : ℕ} (hl : l ≤ l') : Cle H.C l ∣ Cle H.C l' :=
  prod_dvd_prod_of_subset _ _ _ (Icc_subset_Icc le_rfl hl)

/-- Every `M_l` is an integer: `M_l · C_{≤l} = T` for `l ≤ L` (§2.1, p.2: "ensuring all
`M_l` are integers"). -/
theorem M_mul_Cle {l : ℕ} (hl : l ≤ H.L) : H.M l * Cle H.C l = H.T :=
  Nat.div_mul_cancel (H.hT ▸ Dvd.dvd.mul_left (H.Cle_dvd hl) _)

theorem M_zero : H.M 0 = H.T := by simp [M, Cle_zero]

theorem M_top : H.M H.L = H.G := by
  rw [M, H.hT, Nat.mul_div_cancel _ (H.Cle_pos le_rfl)]

/-- `M_{l-1} = M_l · C_l` for `l ∈ [L]`. -/
theorem M_mul {l : ℕ} (h1 : 1 ≤ l) (h2 : l ≤ H.L) : H.M (l - 1) = H.M l * H.C l := by
  obtain ⟨k, rfl⟩ : ∃ k, l = k + 1 := ⟨l - 1, by omega⟩
  have hk := H.Cle_pos (l := k) (by omega)
  have hc := H.hC (k + 1) h1 h2
  apply Nat.eq_of_mul_eq_mul_right hk
  rw [Nat.add_sub_cancel, H.M_mul_Cle (by omega), Nat.mul_assoc, Nat.mul_comm (H.C _),
    ← Cle_succ, H.M_mul_Cle h2]

/-- The paper's recursive definition `M_l = M_{l-1} / C_l` for `l ∈ [L]`. -/
theorem M_rec {l : ℕ} (h1 : 1 ≤ l) (h2 : l ≤ H.L) : H.M l = H.M (l - 1) / H.C l := by
  rw [H.M_mul h1 h2, Nat.mul_div_cancel _ (H.hC l h1 h2)]

/-- `M_0 ≥ M_1 ≥ … ≥ M_L` (§2.1, p.2). -/
theorem M_antitone {l l' : ℕ} (hll' : l ≤ l') (hl' : l' ≤ H.L) : H.M l' ≤ H.M l :=
  Nat.div_le_div_left (Nat.le_of_dvd (H.Cle_pos hl') (H.Cle_dvd hll')) (H.Cle_pos (by omega))

end PhotonHier

/-- PH-NOT-1 (§2.1 Notation, p.2; App. A.1, p.10): `M_0 = T`, `M_L = G`, every `M_l` is an
integer with `M_l · C_{≤l} = T`, the recursion `M_{l-1} = M_l · C_l` / `M_l = M_{l-1} / C_l`
on `l ∈ [L]`, and `M_0 ≥ M_1 ≥ … ≥ M_L`. -/
def hier_notation_stmt : Prop :=
  ∀ H : PhotonHier,
    H.M 0 = H.T ∧ H.M H.L = H.G ∧
    (∀ l, l ≤ H.L → H.M l * Cle H.C l = H.T) ∧
    (∀ l, 1 ≤ l → l ≤ H.L → H.M (l - 1) = H.M l * H.C l ∧ H.M l = H.M (l - 1) / H.C l) ∧
    (∀ l l', l ≤ l' → l' ≤ H.L → H.M l' ≤ H.M l)

theorem hier_notation : hier_notation_stmt := fun H =>
  ⟨H.M_zero, H.M_top, fun _ hl => H.M_mul_Cle hl,
    fun _ h1 h2 => ⟨H.M_mul h1 h2, H.M_rec h1 h2⟩, fun _ _ h hl' => H.M_antitone h hl'⟩

/-- PH-IDX-1 (§2.1, p.2, photon.txt:84-97), gate theorem: for a level `l ∈ [L]`, the chunk
index sets `I_g^(l)`, `g ∈ [M_l]`, are pairwise disjoint, their union is
`[M_l C_l] = [M_{l-1}]`, and each is the contiguous block `{(g-1)C_l + 1, …, gC_l}` of size
`C_l`. -/
def chunkIdx_partition_stmt : Prop :=
  ∀ H : PhotonHier, ∀ l, 1 ≤ l → l ≤ H.L →
    Set.PairwiseDisjoint (↑(Icc 1 (H.M l)) : Set ℕ) (chunkIdx (H.C l)) ∧
    (Icc 1 (H.M l)).biUnion (chunkIdx (H.C l)) = Icc 1 (H.M (l - 1)) ∧
    ∀ g ∈ Icc 1 (H.M l),
      chunkIdx (H.C l) g = Icc ((g - 1) * H.C l + 1) (g * H.C l) ∧
      (chunkIdx (H.C l) g).card = H.C l

theorem chunkIdx_partition : chunkIdx_partition_stmt := fun H l h1 h2 =>
  ⟨chunkIdx_pairwiseDisjoint _ _, by rw [biUnion_chunkIdx, H.M_mul h1 h2],
    fun _ hg => ⟨chunkIdx_eq (mem_Icc.1 hg).1, card_chunkIdx _ _⟩⟩

/-- A concrete 3-level hierarchy, `C = (4, 4, 4)`, `G = 2`, `T = 128`. -/
def toyHier : PhotonHier where
  L := 3
  C := fun _ => 4
  hC := fun _ _ _ => by decide
  G := 2
  T := 128
  hT := by decide

example : (List.range 4).map toyHier.M = [128, 32, 8, 2] := by decide
example : chunkIdx 4 2 = {5, 6, 7, 8} ∧ chunkIdx0 4 1 = {4, 5, 6, 7} := by decide

theorem chunkIdx_partition_nonvacuous : ∃ H : PhotonHier, ∃ l : ℕ, 1 ≤ l ∧ l ≤ H.L :=
  ⟨toyHier, 1, le_rfl, by decide⟩

/-! ## Token spans and meta-contexts (PH-IDX-2) -/

/-- Tokens covered by level-`l` unit `g`: `{(g-1)C_{≤l} + 1, …, gC_{≤l}}` (inferred: derived
from §2.1 / App. A.1 in the inventory, not written in the paper). Level 0 units are tokens. -/
def tokSpan (H : PhotonHier) (l g : ℕ) : Finset ℕ :=
  Icc ((g - 1) * Cle H.C l + 1) (g * Cle H.C l)

/-- Meta-context `J_g := {(g-1)B + 1, …, gB}` (App. A.1, p.10, photon.txt:585-591). -/
def metaCtx (H : PhotonHier) (g : ℕ) : Finset ℕ :=
  Icc ((g - 1) * H.B + 1) (g * H.B)

theorem tokSpan_eq_chunkIdx (H : PhotonHier) (l : ℕ) {g : ℕ} (hg : 1 ≤ g) :
    tokSpan H l g = chunkIdx (Cle H.C l) g :=
  (chunkIdx_eq hg).symm

/-- The span of level-`l` unit `g` is the union of the spans of its `C_l` children
`j ∈ I_g^(l)` at level `l - 1` (inferred, see `tokSpan`). -/
theorem tokSpan_succ (H : PhotonHier) {l g : ℕ} (h1 : 1 ≤ l) (h2 : l ≤ H.L) (hg : 1 ≤ g) :
    tokSpan H l g = (chunkIdx (H.C l) g).biUnion (tokSpan H (l - 1)) := by
  obtain ⟨k, rfl⟩ : ∃ k, l = k + 1 := ⟨l - 1, by omega⟩
  obtain ⟨m, rfl⟩ : ∃ m, g = m + 1 := ⟨g - 1, by omega⟩
  have hc := H.hC (k + 1) h1 h2
  rw [Nat.add_sub_cancel, tokSpan_eq_chunkIdx H _ hg, H.Cle_succ,
    chunkIdx_mul (H.Cle_pos (by omega)) hc]
  exact biUnion_congr rfl fun j hj =>
    (tokSpan_eq_chunkIdx H k ((mem_chunkIdx_succ hc m j).1 hj).1).symm

/-- `J_g` is the span of top-level unit `g`. -/
theorem metaCtx_eq_tokSpan (H : PhotonHier) (g : ℕ) : metaCtx H g = tokSpan H H.L g := rfl

/-- `{J_g}_{g ∈ [G]}` partitions `[T]` (App. A.1, p.10; inventory PH-IDX-2). -/
theorem metaCtx_partition (H : PhotonHier) :
    Set.PairwiseDisjoint (↑(Icc 1 H.G) : Set ℕ) (metaCtx H) ∧
    (Icc 1 H.G).biUnion (metaCtx H) = Icc 1 H.T := by
  have hJ : ∀ g ∈ Icc 1 H.G, metaCtx H g = chunkIdx H.B g := fun g hg =>
    tokSpan_eq_chunkIdx H _ (mem_Icc.1 hg).1
  refine ⟨fun g hg g' hg' hne => ?_, ?_⟩
  · have := chunkIdx_pairwiseDisjoint H.G H.B hg hg' hne
    simpa only [Function.onFun, hJ g (mem_coe.1 hg), hJ g' (mem_coe.1 hg')] using this
  · rw [biUnion_congr rfl hJ, biUnion_chunkIdx, H.hT, PhotonHier.B]

/-- PH-IDX-2 (App. A.1, p.10; inventory PH-IDX-2): level-`l` token spans refine into the
spans of their children, `J_g` is the span of top-level unit `g`, has `B` tokens, and
`{J_g}_{g ∈ [G]}` partitions `[T]`. -/
def metaCtx_spec_stmt : Prop :=
  ∀ H : PhotonHier,
    (∀ l g, 1 ≤ l → l ≤ H.L → 1 ≤ g →
      tokSpan H l g = (chunkIdx (H.C l) g).biUnion (tokSpan H (l - 1))) ∧
    (∀ g, metaCtx H g = tokSpan H H.L g ∧ (1 ≤ g → (metaCtx H g).card = H.B)) ∧
    Set.PairwiseDisjoint (↑(Icc 1 H.G) : Set ℕ) (metaCtx H) ∧
    (Icc 1 H.G).biUnion (metaCtx H) = Icc 1 H.T

theorem metaCtx_spec : metaCtx_spec_stmt := fun H =>
  ⟨fun _ _ h1 h2 hg => tokSpan_succ H h1 h2 hg,
    fun g => ⟨rfl, fun hg => by rw [metaCtx_eq_tokSpan, tokSpan_eq_chunkIdx H _ hg,
      card_chunkIdx, PhotonHier.B]⟩,
    metaCtx_partition H⟩

/-! ## Registry -/

open Photon.Registry in
/-- Registry rows of this module. -/
def registry : List Entry :=
  [ { id := "PH-NOT-1", decl := ``hier_notation, stmt? := some ``hier_notation_stmt,
      status := .proved,
      source := "§2.1 Notation, p.2 (photon.txt:62-98); App. A.1, p.10 (photon.txt:583-596)",
      note := "Discrete part only (L, C_l, C_{≤l}, B, T = G·B, M_l); V, X^(0), D_l, R_l, θ are " ++
        "real-valued and belong to Photon.Paper.Model. M_l is defined as T / C_{≤l}; the " ++
        "paper's recursion M_l := M_{l-1}/C_l is proved. C_l > 0 is assumed only on [L]." },
    { id := "PH-IDX-1", decl := ``chunkIdx_partition, stmt? := some ``chunkIdx_partition_stmt,
      nonvacuous? := some ``chunkIdx_partition_nonvacuous,
      status := .proved,
      source := "§2.1, p.2 (photon.txt:84-97)",
      note := "1-indexed as in the paper; 0-indexed form (chunk0 = b / C, offset0 = b % C) " ++
        "and the conversion mem_chunkIdx_succ / chunkIdx_succ_eq_image are inferred." },
    { id := "PH-IDX-2", decl := ``metaCtx_spec, stmt? := some ``metaCtx_spec_stmt,
      status := .proved,
      source := "App. A.1, p.10 (photon.txt:585-595); derived from PH-IDX-1",
      note := "J_g is as stated in the paper; per-level token spans tokSpan and tokSpan_succ " ++
        "are inferred (derived in the inventory, not written in the paper)." } ]

end Photon.Paper.Hier

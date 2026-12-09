import Photon.Paper.Cost

/-!
# Bridge: the discrete surfaces shared by PHOTON and Lux

Lux (`D:/works/photon-r`, Python; later ported to Rust) implements none of PHOTON's learned
components (no context encoder `F`, no decoders `G`/`U`, no `L_rec`, no HierGen/RecGen; inventory
key `paper-photon`, items LX-PH-1..17). The paper formalization (arXiv:2512.20687v2) meets Lux
and the Rust port only on three discrete surfaces (spec §1):

1. **Index partition.** The 0-indexed level-`l` unit of token `b` is `b / C_{≤l}`, and the parent
   of unit `j` is `j / C_l`. Lux's parent index `b // G` is this map (`luxParent`).
2. **Token spans.** Unit `g` of level `l` covers tokens `[g·C_{≤l}, (g+1)·C_{≤l})` (`span0`).
3. **KV-entry accounting.** After `n` tokens, `n / C_{≤l}` level-`l` units are complete
   (`unitsDone`). At `n = T` the stacked and top-level totals are `Cost.kvHier` and `Cost.kvRec`.

Everything here is computable over `ℕ`, with no recursion and no `noncomputable`. The paper is
1-indexed (§2.1, p.2: `I_g^(l) := {(g-1)C_l + i | i ∈ [C_l]}`); the 0-indexed form and the
conversion `b ↦ b + 1`, `g ↦ g + 1` to `Photon.Paper.Hier` (`chunkIdx`, `tokSpan`, `metaCtx`) are
inferred, and the conversion is proved exactly. The test vectors (`tv_*`) are kernel-checked by
`decide`, except `tv_kv_H44`, which follows from the `rfl` lemmas `kvStacked_T` and `kvTop_T`.
They are meant to be replayed by the Rust port. The file:line map to the Lux Python is in
`COMPARISON.md`.

Conventions: `C : ℕ → ℕ` gives the chunk length `C_l` of level `l ≥ 1`. Its value at `0` is
unused. `Cle C l = C_{≤l}` (`Photon.Paper.Hier.Cle`, `C_{≤0} = 1`). Level-0 units are tokens.
Positions are 0-indexed over the stream that the hierarchy chunks. For Lux this is the token
stream after the attention sink (`COMPARISON.md`).
-/

namespace Photon.Bridge

open Finset Photon.Paper.Hier Photon.Paper.Cost

/-! ## Surface 1: unit and parent indices -/

/-- 0-indexed level-`l` unit containing 0-indexed token `b`: `b / C_{≤l}` (inferred 0-indexed
form of the paper's `I_g^(l)`, §2.1 p.2). Level 0 is the token itself (`unitOf_zero`).
`unitOf C l b = chunk0 (Cle C l) b` by definition. -/
def unitOf (C : ℕ → ℕ) (l b : ℕ) : ℕ := b / Cle C l

/-- 0-indexed parent (at level `l`) of the 0-indexed level-`(l-1)` unit `j`: `j / C_l`. Paper
form: `j + 1 ∈ I_{g+1}^(l)` iff `parent C l j = g` (`succ_mem_chunkIdx_iff`). -/
def parent (C : ℕ → ℕ) (l j : ℕ) : ℕ := j / C l

/-- Position of level-`(l-1)` unit `j` inside its parent: `j % C_l`. -/
def childOffset (C : ℕ → ℕ) (l j : ℕ) : ℕ := j % C l

/-- Position of token `b` inside its level-`l` unit: `b % C_{≤l}`. -/
def tokOffset (C : ℕ → ℕ) (l b : ℕ) : ℕ := b % Cle C l

theorem Cle_zero (C : ℕ → ℕ) : Cle C 0 = 1 := by simp [Cle]

theorem Cle_succ (C : ℕ → ℕ) (l : ℕ) : Cle C (l + 1) = Cle C l * C (l + 1) :=
  prod_Icc_succ_top (by omega) _

theorem unitOf_zero (C : ℕ → ℕ) (b : ℕ) : unitOf C 0 b = b := by simp [unitOf, Cle_zero]

/-- One level up: `b / C_{≤l+1} = (b / C_{≤l}) / C_{l+1}`. No positivity is needed: ℕ division
by `0` gives `0` on both sides. -/
theorem unitOf_succ (C : ℕ → ℕ) (l b : ℕ) :
    unitOf C (l + 1) b = parent C (l + 1) (unitOf C l b) := by
  simp only [unitOf, parent, Cle_succ, Nat.div_div_eq_div_mul]

/-- `(b / C_{≤(l-1)}) / C_l = b / C_{≤l}` for `l ≥ 1`. -/
theorem parent_unitOf (C : ℕ → ℕ) {l : ℕ} (hl : 1 ≤ l) (b : ℕ) :
    parent C l (unitOf C (l - 1) b) = unitOf C l b := by
  obtain ⟨k, rfl⟩ : ∃ k, l = k + 1 := ⟨l - 1, by omega⟩
  rw [Nat.add_sub_cancel, unitOf_succ]

/-- Multi-level composition: the level-`l` unit is the parent chain `j ↦ j / C_k`,
`k = 1, …, l`, applied to the token. A port computes it this way. -/
theorem unitOf_eq_foldl (C : ℕ → ℕ) (l b : ℕ) :
    unitOf C l b = (List.range l).foldl (fun j k => parent C (k + 1) j) b := by
  induction l with
  | zero => exact unitOf_zero C b
  | succ l ih =>
    rw [List.range_succ, List.foldl_append, ← ih]
    exact unitOf_succ C l b

theorem unitOf_mul_add_tokOffset (C : ℕ → ℕ) (l b : ℕ) :
    unitOf C l b * Cle C l + tokOffset C l b = b :=
  Nat.div_add_mod' b _

theorem tokOffset_lt {C : ℕ → ℕ} {l : ℕ} (h : 0 < Cle C l) (b : ℕ) : tokOffset C l b < Cle C l :=
  Nat.mod_lt b h

theorem parent_mul_add_childOffset (C : ℕ → ℕ) (l j : ℕ) :
    parent C l j * C l + childOffset C l j = j :=
  Nat.div_add_mod' j _

theorem childOffset_lt {C : ℕ → ℕ} {l : ℕ} (h : 0 < C l) (j : ℕ) : childOffset C l j < C l :=
  Nat.mod_lt j h

/-! ## Lux's parent map `b // G` -/

/-- Lux's parent index `b // G` of leaf block `b` for group size `G` (`compact_group`; file:line in
`COMPARISON.md`). -/
def luxParent (G b : ℕ) : ℕ := b / G

/-- Constant chunk length `G` at every level. -/
def flatC (G : ℕ) : ℕ → ℕ := fun _ => G

theorem Cle_flatC (G k : ℕ) : Cle (flatC G) k = G ^ k := by simp [Cle, flatC]

/-- `b // G` is the paper's 0-indexed `I_g` at level `l = 1` with `C_1 = G`, with Lux's leaf
blocks as the level-0 units. -/
theorem luxParent_eq_unitOf (G b : ℕ) : luxParent G b = unitOf (flatC G) 1 b := by
  simp [luxParent, unitOf, Cle_flatC]

theorem luxParent_eq_parent (G b : ℕ) : luxParent G b = parent (flatC G) 1 b := rfl

/-- Iterating `b // G` `k` times gives the level-`k` unit of the flat hierarchy, `b / G^k`. -/
theorem iterate_luxParent (G k b : ℕ) : (luxParent G)^[k] b = unitOf (flatC G) k b := by
  induction k with
  | zero => simp [unitOf_zero]
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, unitOf_succ]
    rfl

/-- Lux's two levels over the post-sink token stream: leaf blocks of `Cb` tokens
(`tier2_block_size`), then parents of `G` leaf blocks (`compact_group`). -/
def luxC (Cb G : ℕ) : ℕ → ℕ := fun l => if l = 1 then Cb else G

/-- Token `t` lies in leaf block `t / Cb` (level 1), and its parent `(t / Cb) // G` is the
level-2 unit `t / (Cb·G)`. -/
theorem unitOf_luxC (Cb G t : ℕ) :
    unitOf (luxC Cb G) 1 t = t / Cb ∧ unitOf (luxC Cb G) 2 t = luxParent G (t / Cb) := by
  have h1 : unitOf (luxC Cb G) 1 t = t / Cb := by
    rw [unitOf_succ, unitOf_zero]
    rfl
  refine ⟨h1, ?_⟩
  rw [unitOf_succ, h1]
  rfl

/-! ## Surface 2: token spans -/

/-- 0-indexed token span of level-`l` unit `g`: `[g·C_{≤l}, (g+1)·C_{≤l})` (inferred 0-indexed
form of `Hier.tokSpan`; see `tokSpan_succ_eq_image`). `span0 C l g = chunkIdx0 (Cle C l) g` by
definition. -/
def span0 (C : ℕ → ℕ) (l g : ℕ) : Finset ℕ := Ico (g * Cle C l) ((g + 1) * Cle C l)

theorem mem_span0 {C : ℕ → ℕ} {l : ℕ} (h : 0 < Cle C l) (b g : ℕ) :
    b ∈ span0 C l g ↔ unitOf C l b = g :=
  mem_chunkIdx0 h b g

theorem card_span0 (C : ℕ → ℕ) (l g : ℕ) : (span0 C l g).card = Cle C l := by
  simp [span0, add_mul]

/-- The same span with an inclusive end, `[g·C_{≤l}, (g+1)·C_{≤l} − 1]`. Lux stores the end
this way (`end_pos = start + size − 1`). -/
theorem span0_eq_Icc {C : ℕ → ℕ} {l : ℕ} (h : 0 < Cle C l) (g : ℕ) :
    span0 C l g = Icc (g * Cle C l) ((g + 1) * Cle C l - 1) := by
  ext b
  simp only [span0, mem_Ico, mem_Icc, add_mul, one_mul]
  omega

theorem disjoint_span0 {C : ℕ → ℕ} {l : ℕ} (h : 0 < Cle C l) {g g' : ℕ} (hne : g ≠ g') :
    Disjoint (span0 C l g) (span0 C l g') :=
  disjoint_left.2 fun _ hb hb' =>
    hne (((mem_span0 h _ _).1 hb).symm.trans ((mem_span0 h _ _).1 hb'))

/-- A contiguous range of units `[g₀, g₁)` covers exactly the tokens `[g₀·C_{≤l}, g₁·C_{≤l})`.
With `g₀ = 0` the spans of the first `M` units partition `[0, M·C_{≤l})`. -/
theorem biUnion_span0 {C : ℕ → ℕ} {l : ℕ} (h : 0 < Cle C l) (g₀ g₁ : ℕ) :
    (Ico g₀ g₁).biUnion (span0 C l) = Ico (g₀ * Cle C l) (g₁ * Cle C l) := by
  ext b
  simp only [mem_biUnion, mem_Ico, mem_span0 h]
  constructor
  · rintro ⟨g, ⟨h0, h1⟩, rfl⟩
    exact ⟨(Nat.le_div_iff_mul_le h).1 h0, (Nat.div_lt_iff_lt_mul h).1 h1⟩
  · rintro ⟨h0, h1⟩
    exact ⟨unitOf C l b, ⟨(Nat.le_div_iff_mul_le h).2 h0, (Nat.div_lt_iff_lt_mul h).2 h1⟩, rfl⟩

/-- The span of unit `g` at level `l + 1` is the union of the spans of its children
`chunkIdx0 C_{l+1} g = [g·C_{l+1}, (g+1)·C_{l+1})` at level `l`. -/
theorem span0_succ {C : ℕ → ℕ} {l : ℕ} (h : 0 < Cle C l) (g : ℕ) :
    span0 C (l + 1) g = (chunkIdx0 (C (l + 1)) g).biUnion (span0 C l) := by
  rw [chunkIdx0, biUnion_span0 h, span0, Cle_succ]
  congr 1 <;> ring

/-! ## Exact conversion to the paper's 1-indexed notation (inferred: `b ↦ b + 1`, `g ↦ g + 1`) -/

/-- Unit `j + 1` (1-indexed) lies in the paper's chunk `I_{g+1}^(l)` iff `parent C l j = g`. -/
theorem succ_mem_chunkIdx_iff {C : ℕ → ℕ} {l : ℕ} (hC : 0 < C l) (j g : ℕ) :
    j + 1 ∈ chunkIdx (C l) (g + 1) ↔ parent C l j = g := by
  rw [mem_chunkIdx_succ hC]
  simp [chunk0, parent]

/-- The paper's 1-indexed span of unit `g + 1` is the 0-indexed `span0` shifted by one. -/
theorem tokSpan_succ_eq_image (H : PhotonHier) (l g : ℕ) :
    tokSpan H l (g + 1) = (span0 H.C l g).image (· + 1) := by
  rw [tokSpan_eq_chunkIdx H l (by omega), chunkIdx_succ_eq_image]
  rfl

/-- Paper token `b + 1` lies in the paper's level-`l` unit `g + 1` iff `unitOf H.C l b = g`. -/
theorem succ_mem_tokSpan_iff (H : PhotonHier) {l : ℕ} (hl : l ≤ H.L) (b g : ℕ) :
    b + 1 ∈ tokSpan H l (g + 1) ↔ unitOf H.C l b = g := by
  rw [tokSpan_eq_chunkIdx H l (by omega), mem_chunkIdx_succ (H.Cle_pos hl)]
  simp [chunk0, unitOf]

/-- Paper token `b + 1` lies in the meta-context `J_{g+1}` (App. A.1, p.10) iff its top-level
0-indexed unit is `g`. -/
theorem succ_mem_metaCtx_iff (H : PhotonHier) (b g : ℕ) :
    b + 1 ∈ metaCtx H (g + 1) ↔ unitOf H.C H.L b = g :=
  succ_mem_tokSpan_iff H le_rfl b g

/-! ## Surface 3: KV-entry accounting -/

/-- Completed level-`l` units after the first `n` tokens: `n / C_{≤l}`. One global KV entry is
kept per completed unit (per layer; `Photon.Paper.Cost` counting model, §2.3.2 p.4). The value
is `unitOf C l n`, and `lt_unitsDone_iff` shows that it counts the units whose span is
complete. -/
def unitsDone (C : ℕ → ℕ) (l n : ℕ) : ℕ := n / Cle C l

/-- HierGen-shaped total: KV entries at every level `1..L`, stacked (§2.3.2 "KV Cache Size",
p.4). -/
def kvStacked (C : ℕ → ℕ) (L n : ℕ) : ℕ := ∑ l ∈ Icc 1 L, unitsDone C l n

/-- RecGen-shaped total: KV entries at the top level `L` only (§2.3.3, p.5). -/
def kvTop (C : ℕ → ℕ) (L n : ℕ) : ℕ := unitsDone C L n

/-- Unit `g` is complete after `n` tokens (its whole span lies in `[0, n)`) iff
`g < unitsDone C l n`. -/
theorem lt_unitsDone_iff {C : ℕ → ℕ} {l : ℕ} (h : 0 < Cle C l) (n g : ℕ) :
    g < unitsDone C l n ↔ span0 C l g ⊆ range n := by
  rw [range_eq_Ico, span0, Ico_subset_Ico_iff (by rw [add_mul, one_mul]; omega), unitsDone,
    Nat.lt_iff_add_one_le, Nat.le_div_iff_mul_le h]
  simp

/-- Complete level-`(l+1)` units are complete level-`l` units grouped by `C_{l+1}`. -/
theorem unitsDone_succ (C : ℕ → ℕ) (l n : ℕ) :
    unitsDone C (l + 1) n = unitsDone C l n / C (l + 1) :=
  unitOf_succ C l n

/-- The complete level-`l` units are `C_{l+1}` per complete parent, plus a trailing remainder
of fewer than `C_{l+1}` (when `C_{l+1} > 0`) that no complete parent covers yet. -/
theorem unitsDone_split (C : ℕ → ℕ) (l n : ℕ) :
    unitsDone C l n = unitsDone C (l + 1) n * C (l + 1) + unitsDone C l n % C (l + 1) := by
  rw [unitsDone_succ]
  exact (Nat.div_add_mod' _ _).symm

/-- At `n = T`, the completed units of level `l` are the paper's `M_l` (§2.1, p.2). -/
theorem unitsDone_T (H : PhotonHier) (l : ℕ) : unitsDone H.C l H.T = H.M l := rfl

/-- At `n = T`, the stacked total is `Cost.kvHier = ∑_{l=1}^{L} M_l`. -/
theorem kvStacked_T (H : PhotonHier) : kvStacked H.C H.L H.T = kvHier H := rfl

/-- At `n = T`, the top-level total is `Cost.kvRec = M_L`. -/
theorem kvTop_T (H : PhotonHier) : kvTop H.C H.L H.T = kvRec H := rfl

/-! ## Test vectors (a port must reproduce them)

All are kernel-checked by `decide`, except `tv_kv_H44`, which follows from the `rfl` lemmas
`kvStacked_T` and `kvTop_T`. The `C = (4, 4)` vectors have `C_1 = C_2`, so they cannot catch a
port that swaps `C_1` and `C_2`. The `C = (2, 3)` and `C = (32, 16)` vectors can. -/

/-- `C = (4, 4)`: the paper's `C_1 = C_2 = 4` (§3.1, p.6; Table 3, p.12; `Cost.H44`). -/
def C44 : ℕ → ℕ := flatC 4

/-- Level-1 units of tokens `0..40` for `C = (4, 4)`. -/
theorem tv_unit1_44 : (List.range 41).map (unitOf C44 1) =
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6,
      7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10] := by decide

/-- Level-2 units of tokens `0..40` for `C = (4, 4)`. -/
theorem tv_unit2_44 : (List.range 41).map (unitOf C44 2) =
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
      1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2] := by decide

/-- Parents (level 2) of level-1 units `0..11`, and offsets inside the parent. -/
theorem tv_parent2_44 : (List.range 12).map (parent C44 2) = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2] ∧
    (List.range 12).map (childOffset C44 2) = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3] := by decide

/-- Token offsets inside the level-2 unit for tokens `0..19`. -/
theorem tv_tokOffset2_44 : (List.range 20).map (tokOffset C44 2) =
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3] := by decide

/-- 0-indexed spans and the matching 1-indexed paper spans (`tokSpan H44`). -/
theorem tv_span_44 : span0 C44 1 0 = {0, 1, 2, 3} ∧ span0 C44 1 9 = {36, 37, 38, 39} ∧
    span0 C44 2 1 = Ico 16 32 ∧ span0 C44 2 2 = Ico 32 48 ∧
    tokSpan H44 1 10 = {37, 38, 39, 40} ∧ tokSpan H44 2 2 = Icc 17 32 := by decide

/-- KV counts after `n` tokens for `C = (4, 4)`, as
`(level-1 units, level-2 units, stacked total, top total, trailing level-1 units)`. The last
row is `T = 2048`: `640 = kvHier H44`, `128 = kvRec H44`. -/
theorem tv_kv_44 :
    [0, 3, 4, 15, 16, 17, 40, 2048].map (fun n =>
      (unitsDone C44 1 n, unitsDone C44 2 n, kvStacked C44 2 n, kvTop C44 2 n,
        unitsDone C44 1 n % C44 2)) =
    [(0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (1, 0, 1, 0, 1), (3, 0, 3, 0, 3), (4, 1, 5, 1, 0),
      (4, 1, 5, 1, 0), (10, 2, 12, 2, 2), (512, 128, 640, 128, 0)] := by decide

theorem tv_kv_H44 : kvStacked C44 2 2048 = kvHier H44 ∧ kvTop C44 2 2048 = kvRec H44 :=
  ⟨kvStacked_T H44, kvTop_T H44⟩

/-- Lux's `b // G` for `G = 16` (Sched A) and `G = 128` (Sched C3). -/
theorem tv_luxParent : [0, 15, 16, 31, 32, 127, 128].map (luxParent 16) = [0, 0, 1, 1, 2, 7, 8] ∧
    [0, 127, 128, 255, 256].map (luxParent 128) = [0, 0, 1, 1, 2] := by decide

/-- Lux-shaped two levels, `C_b = 32` (`tier2_block_size`) and `G = 16`: post-sink token `t`
gives `(leaf block, parent)`. -/
theorem tv_luxC : [0, 31, 32, 511, 512, 1000, 4095, 4096].map (fun t =>
      (unitOf (luxC 32 16) 1 t, unitOf (luxC 32 16) 2 t)) =
    [(0, 0), (0, 0), (1, 0), (15, 0), (16, 1), (31, 1), (127, 7), (128, 8)] := by decide

/-- `C = (2, 3)` (`luxC 2 3`, `C_1 ≠ C_2`). Tokens `0..13`: level-1 and level-2 units and the
offsets inside them. Level-1 units `0..8`: parent and offset inside the parent. Spans:
`[2g, 2g + 2)` at level 1, `[6g, 6g + 6)` at level 2. -/
theorem tv_23 :
    (List.range 14).map (unitOf (luxC 2 3) 1) = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6] ∧
    (List.range 14).map (unitOf (luxC 2 3) 2) = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2] ∧
    (List.range 14).map (tokOffset (luxC 2 3) 1) = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1] ∧
    (List.range 14).map (tokOffset (luxC 2 3) 2) = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1] ∧
    (List.range 9).map (parent (luxC 2 3) 2) = [0, 0, 0, 1, 1, 1, 2, 2, 2] ∧
    (List.range 9).map (childOffset (luxC 2 3) 2) = [0, 1, 2, 0, 1, 2, 0, 1, 2] ∧
    span0 (luxC 2 3) 1 0 = {0, 1} ∧ span0 (luxC 2 3) 1 4 = {8, 9} ∧
    span0 (luxC 2 3) 2 1 = Ico 6 12 ∧ span0 (luxC 2 3) 2 2 = {12, 13, 14, 15, 16, 17} := by
  decide

/-- KV counts after `n` tokens for `C = (2, 3)`, as
`(level-1 units, level-2 units, stacked total, top total, trailing level-1 units)`. -/
theorem tv_kv_23 :
    [0, 1, 2, 5, 6, 11, 12, 14, 20].map (fun n =>
      (unitsDone (luxC 2 3) 1 n, unitsDone (luxC 2 3) 2 n, kvStacked (luxC 2 3) 2 n,
        kvTop (luxC 2 3) 2 n, unitsDone (luxC 2 3) 1 n % luxC 2 3 2)) =
    [(0, 0, 0, 0, 0), (0, 0, 0, 0, 0), (1, 0, 1, 0, 1), (2, 0, 2, 0, 2), (3, 1, 4, 1, 0),
      (5, 1, 6, 1, 2), (6, 2, 8, 2, 0), (7, 2, 9, 2, 1), (10, 3, 13, 3, 1)] := by decide

/-- Lux-sized `C = (32, 16)` (`C_b = 32`, `G = 16`). After `n` post-sink tokens:
`(closed leaf blocks, complete parents, stacked total, trailing leaves)`. Leaf blocks
`b ∈ {0, 15, 16, 31, 32, 127, 128}`: parent `b // 16` and offset `b % 16`. Post-sink tokens `t`:
offset inside the leaf block and inside the parent's span. -/
theorem tv_kv_lux :
    [0, 31, 32, 511, 512, 543, 1000].map (fun n =>
      (unitsDone (luxC 32 16) 1 n, unitsDone (luxC 32 16) 2 n, kvStacked (luxC 32 16) 2 n,
        unitsDone (luxC 32 16) 1 n % luxC 32 16 2)) =
    [(0, 0, 0, 0), (0, 0, 0, 0), (1, 0, 1, 1), (15, 0, 15, 15), (16, 1, 17, 0), (16, 1, 17, 0),
      (31, 1, 32, 15)] ∧
    [0, 15, 16, 31, 32, 127, 128].map (fun b =>
      (parent (luxC 32 16) 2 b, childOffset (luxC 32 16) 2 b)) =
    [(0, 0), (0, 15), (1, 0), (1, 15), (2, 0), (7, 15), (8, 0)] ∧
    [0, 31, 32, 511, 512, 1000, 4095, 4096].map (fun t =>
      (tokOffset (luxC 32 16) 1 t, tokOffset (luxC 32 16) 2 t)) =
    [(0, 0), (31, 31), (0, 32), (31, 511), (0, 0), (8, 488), (31, 511), (0, 0)] := by decide

end Photon.Bridge

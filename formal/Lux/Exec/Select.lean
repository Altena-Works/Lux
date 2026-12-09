import Lux.Contract.Divergence
import Lux.Exec.Float
import Lux.Registry.Types

/-!
# Selection logic (`Lux.Exec.Select`)

Core only (no Mathlib, Aeneas or `Lux.Rust`; `Lux.Check` (e) enforces it). No function here
recurses (Lean compiles even structural recursion through a partial `_unsafe_rec`, which
`Lux.Check` (e) rejects): `foldl`, `foldr`, `filter` and `Nat.repeat` carry the loops. Scores are
`Rat` (a Python float is an exact rational); float rounding of products and sums is Tier 3.

- Sorting: `selSort lt` is a stable selection sort (it takes the first minimal element each round,
  so equal keys keep their input order, like Python's `sorted`, `list.sort` and numpy's
  `kind="mergesort"`). `topk beats n k` is the first `k` of `[0, n)` sorted by `beats`: the
  discrete model of `torch.topk(…, sorted=True)` with ties broken by the lower index (torch leaves
  tie order unspecified). `Lux.Exec.UpperBound` and `Lux.Exec.PhotonSemigroup` route with it.
- Water-filling (`core/water_filling.py`): `greedy` (L172-221, `eps = 0`) and `dispersedQuota`
  (L224-318). The `eps > 0` bisection is floating point and stays in `Spec`.
- Evidence refresh (`torch_core/evidence_refresh.py`): `groupSpans` (L73-102), `buildRefresh`
  (L141-242, the tokenizer abstracted as a boundary table, map D24), `elasticBudget` (L278-304) and
  `fuse` (L406-452). `buildRefresh` and `elasticBudget` take `fixes` for the `refreshOverrun` and
  `budgetFloor` divergences.
- `engramBlocks` (`engine/runtime.py:177-181`, map D5): the Byte-Engram block windows, with the
  overlap as an argument (`0` in the runtime, `4` in the benchmark script).
-/

namespace Lux.Exec.Select

open Lux.Contract.Divergence (Fixes DivId)

/-! ## Stable selection sort and top-k -/

/-- `lt` is a strict weak order: irreflexive, transitive and negatively transitive. -/
def StrictWeak {α : Type} (lt : α → α → Bool) : Prop :=
  (∀ a, lt a a = false) ∧ (∀ a b c, lt a b = true → lt b c = true → lt a c = true) ∧
    (∀ a b c, lt a c = true → lt a b = true ∨ lt b c = true)

/-- One step of "first minimal element": replace only on a strict improvement. -/
def pickStep {α : Type} (lt : α → α → Bool) (b : Option α) (x : α) : Option α :=
  match b with
  | none => some x
  | some y => if lt x y then some x else some y

/-- The first minimal element of `l` under `lt`. -/
def pickMin {α : Type} (lt : α → α → Bool) (l : List α) : Option α := l.foldl (pickStep lt) none

/-- Move the first minimal element of the rest to the output. -/
def selStep {α : Type} [DecidableEq α] (lt : α → α → Bool) (st : List α × List α) : List α × List α :=
  match pickMin lt st.2 with
  | some m => (st.1 ++ [m], st.2.erase m)
  | none => st

/-- Stable selection sort: ascending under `lt`, equal keys in input order. -/
def selSort {α : Type} [DecidableEq α] (lt : α → α → Bool) (l : List α) : List α :=
  (Nat.repeat (selStep lt) l.length ([], l)).1

/-- The first `k` indices of `[0, n)` in `beats` order (`beats i j`: `i` ranks before `j`). -/
def topk (beats : Nat → Nat → Bool) (n k : Nat) : List Nat := (selSort beats (List.range n)).take k

/-- Descending by a `Rat` score. -/
def descBy {α : Type} (f : α → Rat) (i j : α) : Bool := decide (f j < f i)

/-- Ascending by a `Rat` key. -/
def ascBy {α : Type} (f : α → Rat) (a b : α) : Bool := decide (f a < f b)

/-- Descending by an optional score, `none` (a `-1e30` mask) below every `some`. -/
def descOpt (f : Nat → Option Rat) (i j : Nat) : Bool :=
  match f i, f j with
  | some x, some y => decide (y < x)
  | some _, none => true
  | none, _ => false

theorem pickStep_some {α : Type} (lt : α → α → Bool) (b : Option α) (x : α) :
    ∃ y, pickStep lt b x = some y := by
  unfold pickStep; split
  · exact ⟨_, rfl⟩
  · split <;> exact ⟨_, rfl⟩

theorem foldl_pick_some {α : Type} (lt : α → α → Bool) (l : List α) (y : α) :
    ∃ m, l.foldl (pickStep lt) (some y) = some m := by
  induction l generalizing y with
  | nil => exact ⟨y, rfl⟩
  | cons x xs ih =>
    obtain ⟨z, hz⟩ := pickStep_some lt (some y) x
    rw [List.foldl_cons, hz]; exact ih z

theorem pickMin_ne_none {α : Type} (lt : α → α → Bool) (l : List α) (h : l ≠ []) :
    ∃ m, pickMin lt l = some m := by
  cases l with
  | nil => exact absurd rfl h
  | cons x xs => exact foldl_pick_some lt xs x

theorem foldl_pick_mem {α : Type} (lt : α → α → Bool) (l : List α) (b : Option α) (m : α)
    (h : l.foldl (pickStep lt) b = some m) : b = some m ∨ m ∈ l := by
  induction l generalizing b with
  | nil => exact Or.inl h
  | cons x xs ih =>
    rw [List.foldl_cons] at h
    rcases ih _ h with hm | hm
    · unfold pickStep at hm; split at hm
      · cases hm; exact Or.inr (List.mem_cons_self ..)
      · split at hm
        · cases hm; exact Or.inr (List.mem_cons_self ..)
        · cases hm; exact Or.inl rfl
    · exact Or.inr (List.mem_cons_of_mem _ hm)

theorem pickMin_mem {α : Type} (lt : α → α → Bool) (l : List α) (m : α) (h : pickMin lt l = some m) :
    m ∈ l := (foldl_pick_mem lt l none m h).resolve_left (by simp)

/-- Nothing seen by the fold beats its result. -/
theorem foldl_pick_min {α : Type} (lt : α → α → Bool) (hs : StrictWeak lt) (l : List α)
    (b : Option α) (m : α) (h : l.foldl (pickStep lt) b = some m) :
    (∀ y, b = some y → lt y m = false) ∧ ∀ x ∈ l, lt x m = false := by
  induction l generalizing b with
  | nil =>
    simp only [List.foldl_nil] at h; subst h
    exact ⟨fun y hy => by cases hy; exact hs.1 m, by simp⟩
  | cons x xs ih =>
    rw [List.foldl_cons] at h
    obtain ⟨hb, hx⟩ := ih _ h
    refine ⟨?_, ?_⟩
    · intro y hy; subst hy
      unfold pickStep at hb
      simp only at hb
      by_cases hxy : lt x y = true
      · simp only [hxy, ↓reduceIte] at hb
        have hxm := hb x rfl
        cases hym : lt y m with
        | false => rfl
        | true => rw [hs.2.1 x y m hxy hym] at hxm; cases hxm
      · simp only [hxy, Bool.false_eq_true, ↓reduceIte] at hb; exact hb y rfl
    · intro z hz
      rcases List.mem_cons.mp hz with hz | hz
      · subst hz
        unfold pickStep at hb
        cases b with
        | none => exact hb z rfl
        | some y =>
          simp only at hb
          by_cases hzy : lt z y = true
          · simp only [hzy, ↓reduceIte] at hb; exact hb z rfl
          · simp only [hzy, Bool.false_eq_true, ↓reduceIte] at hb
            have hym := hb y rfl
            cases hzm : lt z m with
            | false => rfl
            | true =>
              rcases hs.2.2 z y m hzm with h1 | h1
              · exact absurd h1 hzy
              · rw [h1] at hym; cases hym
      · exact hx z hz

theorem pickMin_min {α : Type} (lt : α → α → Bool) (hs : StrictWeak lt) (l : List α) (m : α)
    (h : pickMin lt l = some m) : ∀ x ∈ l, lt x m = false :=
  (foldl_pick_min lt hs l none m h).2

/-- State invariant of `selSort`. -/
def SelInv {α : Type} (lt : α → α → Bool) (l : List α) (st : List α × List α) : Prop :=
  (st.1 ++ st.2).Perm l ∧ st.1.Pairwise (fun a b => lt b a = false) ∧
    ∀ a ∈ st.1, ∀ x ∈ st.2, lt x a = false

theorem selStep_inv {α : Type} [DecidableEq α] (lt : α → α → Bool) (hs : StrictWeak lt) (l : List α)
    (st : List α × List α) (h : SelInv lt l st) : SelInv lt l (selStep lt st) := by
  obtain ⟨hp, hpw, hdom⟩ := h
  unfold selStep
  split
  · rename_i m hm
    have hmem := pickMin_mem lt _ m hm
    have hmin := pickMin_min lt hs _ m hm
    refine ⟨?_, ?_, ?_⟩
    · refine List.Perm.trans ?_ hp
      rw [List.append_assoc]
      exact List.Perm.append_left _ (List.perm_cons_erase hmem).symm
    · rw [List.pairwise_append]
      exact ⟨hpw, by simp, fun a ha b hb => by simp at hb; subst hb; exact hdom a ha b hmem⟩
    · intro a ha x hx
      have hx' := List.mem_of_mem_erase hx
      rcases List.mem_append.mp ha with ha | ha
      · exact hdom a ha x hx'
      · simp at ha; subst ha; exact hmin x hx'
  · exact ⟨hp, hpw, hdom⟩

theorem selStep_len {α : Type} [DecidableEq α] (lt : α → α → Bool) (st : List α × List α) :
    (selStep lt st).2.length = st.2.length - 1 := by
  unfold selStep
  split
  · rename_i m hm
    simp [List.length_erase_of_mem (pickMin_mem lt _ m hm)]
  · rename_i hn
    cases h2 : st.2 with
    | nil => simp
    | cons x xs =>
      obtain ⟨m, hm⟩ := pickMin_ne_none lt st.2 (by simp [h2])
      rw [hm] at hn; cases hn

theorem repeat_inv {α : Type} [DecidableEq α] (lt : α → α → Bool) (hs : StrictWeak lt) (l : List α)
    (i : Nat) : SelInv lt l (Nat.repeat (selStep lt) i ([], l)) ∧
      (Nat.repeat (selStep lt) i ([], l)).2.length = l.length - i := by
  induction i with
  | zero => exact ⟨⟨by simp [Nat.repeat], by simp [Nat.repeat], by simp [Nat.repeat]⟩, rfl⟩
  | succ i ih =>
    refine ⟨selStep_inv lt hs l _ ih.1, ?_⟩
    show (selStep lt _).2.length = _
    rw [selStep_len, ih.2]; omega

theorem selSort_perm {α : Type} [DecidableEq α] (lt : α → α → Bool) (hs : StrictWeak lt) (l : List α) :
    (selSort lt l).Perm l := by
  obtain ⟨⟨hp, _, _⟩, hlen⟩ := repeat_inv lt hs l l.length
  rw [Nat.sub_self, List.length_eq_zero_iff] at hlen
  unfold selSort; rw [hlen, List.append_nil] at hp; exact hp

/-- Sorted: no later element beats an earlier one. -/
theorem selSort_pairwise {α : Type} [DecidableEq α] (lt : α → α → Bool) (hs : StrictWeak lt)
    (l : List α) : (selSort lt l).Pairwise (fun a b => lt b a = false) :=
  (repeat_inv lt hs l l.length).1.2.1

theorem selSort_mem {α : Type} [DecidableEq α] (lt : α → α → Bool) (hs : StrictWeak lt) (l : List α)
    (x : α) : x ∈ selSort lt l ↔ x ∈ l := (selSort_perm lt hs l).mem_iff

theorem selSort_length {α : Type} [DecidableEq α] (lt : α → α → Bool) (hs : StrictWeak lt)
    (l : List α) : (selSort lt l).length = l.length := (selSort_perm lt hs l).length_eq

theorem topk_nodup (beats : Nat → Nat → Bool) (hs : StrictWeak beats) (n k : Nat) :
    (topk beats n k).Nodup :=
  ((selSort_perm beats hs _).nodup_iff.mpr List.nodup_range).sublist (List.take_sublist _ _)

theorem topk_lt (beats : Nat → Nat → Bool) (hs : StrictWeak beats) (n k i : Nat)
    (h : i ∈ topk beats n k) : i < n := by
  have := List.mem_of_mem_take h
  rw [selSort_mem beats hs] at this; simpa using this

theorem topk_length (beats : Nat → Nat → Bool) (hs : StrictWeak beats) (n k : Nat) :
    (topk beats n k).length = min k n := by
  simp [topk, selSort_length beats hs]

/-- A selected index is not beaten by any index left out. -/
theorem topk_dom (beats : Nat → Nat → Bool) (hs : StrictWeak beats) (n k i j : Nat)
    (hi : i ∈ topk beats n k) (hj : j < n) (hjn : j ∉ topk beats n k) : beats j i = false := by
  have hpw := selSort_pairwise beats hs (List.range n)
  rw [← List.take_append_drop k (selSort beats (List.range n)), List.pairwise_append] at hpw
  have hjd : j ∈ (selSort beats (List.range n)).drop k := by
    have : j ∈ selSort beats (List.range n) := by rw [selSort_mem beats hs]; simpa using hj
    rw [← List.take_append_drop k (selSort beats (List.range n))] at this
    rcases List.mem_append.mp this with h | h
    · exact absurd h hjn
    · exact h
  exact hpw.2.2 i hi j hjd

/-! ### The three orders used here are strict weak orders -/

theorem rat_lt_trans {a b c : Rat} (h1 : a < b) (h2 : b < c) : a < c :=
  Rat.not_le.mp fun h => (Rat.not_le.mpr h1) (Rat.le_trans (Rat.le_of_lt h2) h)

theorem rat_lt_or_lt {a b c : Rat} (h : a < c) : a < b ∨ b < c := by
  by_cases hb : b ≤ a
  · exact Or.inr (Rat.not_le.mp fun h2 => (Rat.not_le.mpr h) (Rat.le_trans h2 hb))
  · exact Or.inl (Rat.not_le.mp hb)

theorem descBy_sw {α : Type} (f : α → Rat) : StrictWeak (descBy f) := by
  refine ⟨fun a => by simp [descBy, Rat.lt_irrefl], fun a b c h1 h2 => ?_, fun a b c h => ?_⟩
  · simp only [descBy, decide_eq_true_eq] at *; exact rat_lt_trans h2 h1
  · simp only [descBy, decide_eq_true_eq] at *
    rcases rat_lt_or_lt (b := f b) h with h' | h'
    · exact Or.inr h'
    · exact Or.inl h'

theorem ascBy_sw {α : Type} (f : α → Rat) : StrictWeak (ascBy f) := by
  refine ⟨fun a => by simp [ascBy, Rat.lt_irrefl], fun a b c h1 h2 => ?_, fun a b c h => ?_⟩
  · simp only [ascBy, decide_eq_true_eq] at *; exact rat_lt_trans h1 h2
  · simp only [ascBy, decide_eq_true_eq] at *; exact rat_lt_or_lt h

theorem descOpt_sw (f : Nat → Option Rat) : StrictWeak (descOpt f) := by
  refine ⟨fun a => ?_, fun a b c h1 h2 => ?_, fun a b c h => ?_⟩
  · unfold descOpt; split <;> simp_all [Rat.lt_irrefl]
  · unfold descOpt at *
    cases ha : f a <;> cases hb : f b <;> cases hc : f c <;> simp_all
    exact rat_lt_trans h2 h1
  · unfold descOpt at *
    cases ha : f a with
    | none => simp [ha] at h
    | some x =>
      cases hb : f b with
      | none => simp
      | some y =>
        cases hc : f c with
        | none => simp
        | some z =>
          simp only [ha, hc, decide_eq_true_eq] at h
          rcases rat_lt_or_lt (b := y) h with h' | h' <;> simp [h']

/-- Ascending on `Nat`. -/
def natLt (a b : Nat) : Bool := decide (a < b)

theorem natLt_sw : StrictWeak natLt := by
  refine ⟨fun a => by simp [natLt], fun a b c h1 h2 => ?_, fun a b c h => ?_⟩ <;>
    simp only [natLt, decide_eq_true_eq] at * <;> omega

/-- `max` of a list of `Rat` (`none` when empty). -/
def ratMax? (l : List Rat) : Option Rat :=
  l.foldl (fun b x => match b with | none => some x | some y => some (if y < x then x else y)) none

/-! ## Water-filling: greedy tiers (`core/water_filling.py:29-48, 89-127, 172-221`) -/

/-- Python `1e-12` as the binary64 value. -/
def tol12 : Rat := mkRat 4951760157141521 4951760157141521099596496896

/-- `_tier_marginal_ratios`: `none` is its `ValueError` (costs or utilities not strictly
decreasing, or ratios not diminishing). -/
def tierRatios (c g : List Rat) : Option (Rat × Rat × Rat) :=
  let c0 := c.getD 0 0; let c1 := c.getD 1 0; let c2 := c.getD 2 0; let c3 := c.getD 3 0
  let g0 := g.getD 0 0; let g1 := g.getD 1 0; let g2 := g.getD 2 0; let g3 := g.getD 3 0
  if c1 < c0 ∧ c2 < c1 ∧ c3 < c2 ∧ 0 < c3 ∧ g1 < g0 ∧ g2 < g1 ∧ g3 < g2 ∧ 0 ≤ g3 then
    let r32 := (g2 - g3) / (c2 - c3); let r21 := (g1 - g2) / (c1 - c2)
    let r10 := (g0 - g1) / (c0 - c1)
    if r21 < r32 ∧ r10 < r21 ∧ 0 < r10 then some (r32, r21, r10) else none
  else none

/-- A water-filling result: tiers, `λ*` (`none` is `inf`), total cost and utility. -/
structure Alloc where
  tiers : List Nat
  lam : Option Rat
  cost : Rat
  util : Rat
  deriving DecidableEq, Repr

/-- `solve_water_filling` with `eps = 0`. `beta0`: `beta_prior == 0`. `none` is the `ValueError`. -/
def greedy (scores : List Rat) (B : Rat) (c g : List Rat) (beta0 : Bool := true) : Option Alloc :=
  match tierRatios c g with
  | none => none
  | some (r32, r21, r10) =>
    let flat := scores.map fun x => if x < 0 then 0 else x
    let n := flat.length
    let cost := fun (ts : List Nat) => (ts.map fun t => c.getD t 0).sum
    let util := fun (ts : List Nat) => ((flat.zip ts).map fun (s, t) => s * g.getD t 0).sum
    let all := fun (t : Nat) => List.replicate n t
    if n = 0 then some ⟨[], some 0, 0, 0⟩
    else if B ≤ (n : Rat) * c.getD 3 0 + tol12 then some ⟨all 3, none, cost (all 3), util (all 3)⟩
    else if (n : Rat) * c.getD 0 0 - tol12 ≤ B ∧ beta0 then
      some ⟨all 0, some 0, cost (all 0), util (all 0)⟩
    else
      let rs := [r32, r21, r10]
      let dcs := [c.getD 2 0 - c.getD 3 0, c.getD 1 0 - c.getD 2 0, c.getD 0 0 - c.getD 1 0]
      let ratio := fun (p : Nat) => flat.getD (p % n) 0 * rs.getD (p / n) 0
      let order := selSort (descBy ratio) (List.range (3 * n))
      let st := order.foldl (fun (st : List Nat × Rat × Rat) p =>
        let dc := dcs.getD (p / n) 0
        if dc ≤ st.2.1 + tol12 then (st.1.set (p % n) (2 - p / n), st.2.1 - dc, ratio p)
        else (st.1, st.2.1, if st.2.2 = 0 then ratio p else st.2.2))
        (all 3, B - (n : Rat) * c.getD 3 0, 0)
      some ⟨st.1, some st.2.2, cost st.1, util st.1⟩

/-! ## Water-filling: dispersed quota (`core/water_filling.py:224-318`) -/

/-- Arguments of `select_dispersed_quota_blocks` (the `λ` and `min_score` defaults are written as
decimals here; a binary64 caller passes the exact values). -/
structure DqCfg where
  k : Int
  recentStart : Option Int := none
  delta : Int := 4
  l1 : Rat := 1 / 5
  l1o : Rat := 2 / 25
  l2 : Rat := 1 / 20
  l3 : Rat := 1 / 40
  minScore : Rat := 1 / 1000000
  maxCores : Option Int := none
  deriving Repr

/-- `limit = |s|` or `min(|s|, max(0, recent_start))`. -/
def dqLimit (n : Nat) (rs : Option Int) : Nat :=
  match rs with
  | none => n
  | some r => min n (max 0 r).toNat

/-- `core_cap`. -/
def coreCap (k : Int) (mc : Option Int) : Int :=
  match mc with
  | some m => m
  | none => if 12 ≤ k then max 4 (min 8 (k / 3)) else max 4 (k / 2)

/-- One NMS step: accept `b` when it is `≥ δ` from every core; stop once `|cores| ≥ core_cap`. -/
def nmsStep (delta cap : Int) (st : List Nat × Bool) (b : Nat) : List Nat × Bool :=
  if st.2 then st
  else if st.1.all (fun c => decide (delta ≤ (((b : Int) - c).natAbs : Int))) then
    (st.1 ++ [b], decide (cap ≤ ((st.1.length + 1 : Nat) : Int)))
  else st

/-- Candidates `s_i > min_score` below `limit`, by descending score (stable). -/
def dqOrder (s : List Rat) (limit : Nat) (minScore : Rat) : List Nat :=
  selSort (descBy fun i => s.getD i 0) ((List.range limit).filter fun i => decide (minScore < s.getD i 0))

/-- The NMS span cores. -/
def nmsCores (s : List Rat) (cfg : DqCfg) : List Nat :=
  ((dqOrder s (dqLimit s.length cfg.recentStart) cfg.minScore).foldl
    (nmsStep cfg.delta (coreCap cfg.k cfg.maxCores)) ([], false)).1

/-- A proposal `(priority, ring, bid)`. -/
abbrev Prop3 := Rat × Nat × Nat

/-- `[(p, r, b)]` when `0 <= b < limit`, else `[]`. -/
def optProp (limit : Nat) (p : Rat) (r : Nat) (b : Int) : List Prop3 :=
  if 0 ≤ b ∧ b < (limit : Int) then [(p, r, b.toNat)] else []

/-- The neighbour score, `-1.0` out of range. -/
def sideScore (s : List Rat) (limit : Nat) (b : Int) : Rat :=
  if 0 ≤ b ∧ b < (limit : Int) then s.getD b.toNat 0 else -1

/-- Ring 1: the higher-scoring side gets `λ1`, the other side `λ1o` (L285-298). -/
def ring1Props (s : List Rat) (limit : Nat) (cfg : DqCfg) (c : Nat) : List Prop3 :=
  let u := s.getD c 0
  if sideScore s limit ((c : Int) - 1) ≤ sideScore s limit ((c : Int) + 1) then
    optProp limit (cfg.l1 * u) 1 ((c : Int) + 1) ++ optProp limit (cfg.l1o * u) 1 ((c : Int) - 1)
  else optProp limit (cfg.l1 * u) 1 ((c : Int) - 1) ++ optProp limit (cfg.l1o * u) 1 ((c : Int) + 1)

/-- The proposals of one core `c` (L281-305). -/
def ringProposals (s : List Rat) (limit : Nat) (cfg : DqCfg) (c : Nat) : List Prop3 :=
  let u := s.getD c 0
  [(u, 0, c)] ++ (ring1Props s limit cfg c ++
    optProp limit (cfg.l2 * u) 2 ((c : Int) - 2) ++ optProp limit (cfg.l2 * u) 2 ((c : Int) + 2) ++
    optProp limit (cfg.l3 * u) 3 ((c : Int) - 3) ++ optProp limit (cfg.l3 * u) 3 ((c : Int) + 3))

/-- Sort key `(-priority, ring, bid)`. -/
def propLt (a b : Prop3) : Bool :=
  decide (b.1 < a.1 ∨ (a.1 = b.1 ∧ (a.2.1 < b.2.1 ∨ (a.2.1 = b.2.1 ∧ a.2.2 < b.2.2))))

/-- Take distinct bids in order until `k` are selected. -/
def pickBid (k : Int) (sel : List Nat) (p : Prop3) : List Nat :=
  if k ≤ (sel.length : Int) then sel else if p.2.2 ∈ sel then sel else sel ++ [p.2.2]

/-- `select_dispersed_quota_blocks`: the selected bids, ascending. -/
def dispersedQuota (s : List Rat) (cfg : DqCfg) : List Nat :=
  let limit := dqLimit s.length cfg.recentStart
  if limit = 0 ∨ cfg.k ≤ 0 then []
  else
    let props := (nmsCores s cfg).flatMap (ringProposals s limit cfg)
    selSort natLt ((selSort propLt props).foldl (pickBid cfg.k) [])

/-! ## Evidence refresh (`torch_core/evidence_refresh.py`) -/

/-- `group_contiguous_block_spans` (L73-102): half-open block spans of the sorted unique ids. -/
def groupSpans (bids : List Nat) (bridge maxSpan : Int) : List (Nat × Nat) :=
  match selSort natLt bids.eraseDups with
  | [] => []
  | u0 :: rest =>
    let gapLim := max 0 bridge
    let spanLim := max 1 maxSpan
    let st := rest.foldl (fun (st : List (Nat × Nat) × Nat × Nat) (b : Nat) =>
      let gap : Int := (b : Int) - st.2.2 - 1
      if gap = 0 ∨ (gap ≤ gapLim ∧ (b : Int) + 1 - st.2.1 ≤ spanLim) then (st.1, st.2.1, b)
      else (st.1 ++ [(st.2.1, st.2.2 + 1)], b, b)) ([], u0, u0)
    st.1 ++ [(st.2.1, st.2.2 + 1)]

/-- The tokenizer as a boundary table (map D24). `brk i`: the decoded piece of prompt token `i`
contains a newline or ends with `.`, `?`, `!`, `。` or `．`. `hdr s0`: what
`find_enclosing_section_header` returns for a span that starts at `s0`. -/
structure Tok where
  brk : Nat → Bool
  hdr : Nat → Option (Nat × Nat)

/-- Arguments of `build_evidence_refresh_token_ids`. -/
structure RefreshCfg where
  sink : Nat
  blockSize : Nat
  docLen : Nat
  sep : List Nat := []
  maxTok : Nat := 768
  bridge : Int := 5
  maxSpan : Int := 14
  halo : Int := 36
  headers : Bool := false
  deriving Repr

/-- `snap_span_to_boundary` (L105-138) with `halo > 0` and a tokenizer. -/
def snap (brk : Nat → Bool) (minT maxT halo t0 t1 : Nat) : Nat × Nat :=
  let lo := max minT (t0 - halo)
  let hi := min maxT (t1 + halo)
  let n0 := (((List.range (t0 - lo)).map fun j => t0 - j).find? fun p => brk (p - 1)).getD lo
  let n1 := (((List.range (hi - t1)).map fun j => t1 + j).find? fun p => brk p).map (· + 1) |>.getD hi
  (n0, n1)

/-- Sort intervals by start (stable). -/
def byStart (ivs : List (Nat × Nat)) : List (Nat × Nat) := selSort (ascBy fun iv => (iv.1 : Rat)) ivs

/-- Merge sorted intervals whose start is within `gap` of the previous end. -/
def mergeGap (gap : Nat) (ivs : List (Nat × Nat)) : List (Nat × Nat) :=
  ivs.foldl (fun m iv => match m.getLast? with
    | some last => if iv.1 ≤ last.2 + gap then m.dropLast ++ [(last.1, max last.2 iv.2)] else m ++ [iv]
    | none => [iv]) []

/-- The tokens the merged intervals emit, at most: lengths plus one separator between neighbours. -/
def bound (sepLen : Nat) (ivs : List (Nat × Nat)) : Nat :=
  (ivs.map fun iv => iv.2 - iv.1).sum + sepLen * (ivs.length - 1)

/-- The output assembly (L237-242): `prompt[s0:s1]`, with the separator before every interval
after the first once something has been emitted. -/
def emit (prompt sep : List Nat) (ivs : List (Nat × Nat)) : List Nat :=
  (ivs.foldl (fun (st : List Nat × Bool) iv =>
    (st.1 ++ (if st.2 && !st.1.isEmpty then sep else []) ++ (prompt.drop iv.1).take (iv.2 - iv.1), true))
    ([], false)).1

/-- The block spans in visiting order: by max block score, descending and stable, when scores are
given (L174-182). -/
def scoredSpans (spans : List (Nat × Nat)) (scores : Option (List Rat)) : List (Nat × Nat) :=
  match scores with
  | none => spans
  | some sc =>
    if sc.isEmpty then spans
    else selSort (descBy fun sp =>
      (ratMax? (((List.range (min sp.2 sc.length - sp.1)).map (· + sp.1)).map fun b => sc.getD b 0)).getD 0)
      spans

/-- The token interval of each span (block span → `[t0, t1)`, snapped), dropping empty ones. -/
def candIvs (cfg : RefreshCfg) (tok : Option Tok) (spans : List (Nat × Nat)) : List (Nat × Nat) :=
  spans.filterMap fun sp =>
    let t0 := cfg.sink + sp.1 * cfg.blockSize
    let t1 := min cfg.docLen (cfg.sink + sp.2 * cfg.blockSize)
    if t1 ≤ t0 then none
    else match tok with
      | some tk => if 0 < cfg.halo then some (snap tk.brk cfg.sink cfg.docLen cfg.halo.toNat t0 t1) else some (t0, t1)
      | none => some (t0, t1)

/-- The fixed spec's final intervals for chosen spans and accepted headers. -/
def assemble (headersOn : Bool) (chosen hdrs : List (Nat × Nat)) : List (Nat × Nat) :=
  let m := mergeGap 4 (byStart chosen)
  if headersOn then mergeGap 2 (byStart (hdrs ++ m)) else m

/-- `build_evidence_refresh_token_ids` (L141-242). `.python` replays the Python budget checks
(`used + |sep| + len ≤ max` before the merges, `h_len ≤ rem` for headers), which the merges can
overrun. Fixed (`refreshOverrun`): a span or header is accepted only when the whole output it
leads to (merged, with separators) fits in `max_refresh_tokens`. -/
def buildRefresh (fixes : Fixes) (cfg : RefreshCfg) (tok : Option Tok) (prompt bids : List Nat)
    (scores : Option (List Rat)) : List Nat :=
  let spans := groupSpans bids cfg.bridge cfg.maxSpan
  let cands := candIvs cfg tok (scoredSpans spans scores)
  let headersOn := cfg.headers && tok.isSome
  let hdrOf := fun (s0 : Nat) => match tok with | some tk => tk.hdr s0 | none => none
  if fixes .refreshOverrun then
    let chosen := cands.foldl (fun ch iv =>
      if bound cfg.sep.length (assemble headersOn (ch ++ [iv]) []) ≤ cfg.maxTok then ch ++ [iv] else ch) []
    let hdrs := if headersOn then (mergeGap 4 (byStart chosen)).foldl (fun hs sp =>
      match hdrOf sp.1 with
      | some h =>
        if h ∉ hs ∧ h.2 ≤ sp.1 ∧ bound cfg.sep.length (assemble headersOn chosen (hs ++ [h])) ≤ cfg.maxTok
        then hs ++ [h] else hs
      | none => hs) [] else []
    emit prompt cfg.sep (assemble headersOn chosen hdrs)
  else
    let st := cands.foldl (fun (st : List (Nat × Nat) × Nat) iv =>
      let extra := (if st.1.isEmpty then 0 else cfg.sep.length) + (iv.2 - iv.1)
      if st.2 + extra ≤ cfg.maxTok then (st.1 ++ [iv], st.2 + extra) else st) ([], 0)
    let merged := mergeGap 4 (byStart st.1)
    let final := if headersOn && !merged.isEmpty then
      let rem0 := cfg.maxTok - (merged.map fun iv => iv.2 - iv.1).sum
      let wh := merged.foldl (fun (acc : List (Nat × Nat) × List (Nat × Nat) × Nat) sp =>
        let acc' := match hdrOf sp.1 with
          | some h =>
            if h ∉ acc.2.1 ∧ h.2 ≤ sp.1 ∧ h.2 - h.1 ≤ acc.2.2 then
              (acc.1 ++ [h], acc.2.1 ++ [h], acc.2.2 - (h.2 - h.1))
            else acc
          | none => acc
        (acc'.1 ++ [sp], acc'.2)) ([], [], rem0)
      mergeGap 2 (byStart wh.1)
    else merged
    emit prompt cfg.sep final

/-- Python `1e-9` and `0.12` as binary64 values. -/
def eps9 : Rat := mkRat 4835703278458517 4835703278458516698824704
def tau12 : Rat := mkRat 1080863910568919 9007199254740992

/-- `compute_elastic_refresh_budget` (L278-304). `.python` floors `S_free` at 256, so the result can
exceed `S_max - N_cold - W` (`s_max = 100` gives 256). Fixed (`budgetFloor`): `S_free` is
`S_max - N_cold - W` clipped at 0. -/
def elasticBudget (fixes : Fixes) (scores : List Rat) (sMax nCold W C : Int) (mcq : Bool) : Int :=
  let raw := sMax - nCold - W
  let sFree := if fixes .budgetFloor then max 0 raw else max 256 raw
  let mUp : Int := if mcq then 2560 else 1408
  let tau : Rat := if mcq then tau12 else 1 / 4
  let ranked := scores.filter fun x => decide (0 < x)
  match ratMax? ranked with
  | none => min sFree mUp
  | some top =>
    let r1 := if eps9 < top then top else eps9
    let nAbove := (ranked.filter fun r => decide (tau ≤ r / r1)).length
    min sFree (min mUp (max 512 ((nAbove : Int) * C)))

/-- Python's `l[:k]` for an `int` `k`. -/
def pyTake {α : Type} (l : List α) (k : Int) : List α :=
  if 0 ≤ k then l.take k.toNat else l.take (l.length - (-k).toNat)

/-- `fuse_multilayer_block_scores` (L406-452) on an `L × N` score matrix (rows of equal length).
`promoted`: `(layer id, bids)` pairs of the dict. numpy's default `argsort` is not stable; this
spec breaks consensus ties by the lower block id. `L * (1 - f)` is exact here (dyadic `f` agrees
with binary64). -/
def fuse (mat : List (List Rat)) (promoted : List (Int × List Int)) (layerIds : List Int)
    (f w : Rat) (topK : Int) : List Nat × List Rat :=
  let L := mat.length
  let N := (mat.headD []).length
  if L = 0 ∨ N = 0 then ([], [])
  else
    let sr := max 0 (Lux.Exec.Float.roundTiesEvenInt ((L : Rat) * (1 - f)))
    let start := if (L : Int) ≤ sr then L - 1 else sr.toNat
    let sub := (mat.drop start).map fun row => row.map fun x => if x < 0 then 0 else x
    let norm := sub.map fun row =>
      let m := (ratMax? row).getD 0
      let rm := if eps9 < m then m else eps9
      row.map (· / rm)
    let wm : Rat := if w < 0 then 0 else if 1 < w then 1 else w
    let col := fun (b : Nat) => norm.map fun row => row.getD b 0
    let cons := (List.range N).map fun b =>
      wm * ((col b).sum / (norm.length : Rat)) + (1 - wm) * (ratMax? (col b)).getD 0
    let cv := fun (b : Nat) => cons.getD b 0
    let promotedOn := !promoted.isEmpty && !layerIds.isEmpty
    let cand0 := if promotedOn then
      ((List.range (min L layerIds.length - start)).map (· + start)).flatMap fun r =>
        ((promoted.lookup (layerIds.getD r 0)).getD []).filterMap fun (b : Int) =>
          if 0 ≤ b ∧ b < (N : Int) then some b.toNat else none
      else []
    let cand1 := selSort natLt cand0.eraseDups
    let cand := if (cand1.length : Int) < topK then
        let ranked := topk (descBy cv) N (min N topK.toNat)
        selSort natLt (cand1 ++ (ranked.filter fun b => decide (0 < cv b) && b ∉ cand1))
      else cand1
    (pyTake (selSort (descBy cv) cand) topK, cons)

/-! ## Byte-Engram block windows (`engine/runtime.py:177-181`, LX-RT-PREFILL-10) -/

/-- The text window of prompt block `b`: `[max(S, S + b·C_b - ov), min(T, S + (b+1)·C_b + ov))`
for `b < max(0, T - S) / C_b`. The runtime uses `ov = 0`; the benchmark script
(`run_qwen35_mainstream_bench_5070ti.py:227-230`) uses `ov = 4` (map D5). Python divides by
`C_b` (`C_b = 0` raises). -/
def engramBlocks (T S Cb ov : Nat) : List (Nat × Nat) :=
  (List.range ((T - S) / Cb)).map fun b => (max S (S + b * Cb - ov), min T (S + (b + 1) * Cb + ov))

/-! ## Dispersed quota: cores are separated, at most `k` bids (WF-DQ-1) -/

/-- The NMS separation relation between an earlier core `a` and a later core `b`. -/
def Sep (delta : Int) (a b : Nat) : Prop := delta ≤ ((((b : Int) - a).natAbs : Nat) : Int)

theorem nms_foldl_sep (delta cap : Int) (l : List Nat) (st : List Nat × Bool)
    (h : st.1.Pairwise (Sep delta)) : (l.foldl (nmsStep delta cap) st).1.Pairwise (Sep delta) := by
  induction l generalizing st with
  | nil => exact h
  | cons b l ih =>
    rw [List.foldl_cons]; apply ih
    unfold nmsStep
    split
    · exact h
    · split
      · rename_i hall
        rw [List.pairwise_append]
        refine ⟨h, by simp, fun a ha x hx => ?_⟩
        simp only [List.mem_singleton] at hx; subst hx
        have := List.all_eq_true.mp hall a ha
        simpa [Sep] using this
      · exact h

theorem nms_foldl_sublist (delta cap : Int) (l : List Nat) (st : List Nat × Bool) :
    (l.foldl (nmsStep delta cap) st).1.Sublist (st.1 ++ l) := by
  induction l generalizing st with
  | nil => simp
  | cons b l ih =>
    rw [List.foldl_cons]
    refine (ih _).trans ?_
    unfold nmsStep
    split
    · exact List.Sublist.append_left (List.sublist_cons_self b l) _
    · split
      · simp
      · exact List.Sublist.append_left (List.sublist_cons_self b l) _

theorem dqOrder_mem (s : List Rat) (limit : Nat) (minScore : Rat) (i : Nat) :
    i ∈ dqOrder s limit minScore ↔ i < limit ∧ minScore < s.getD i 0 := by
  unfold dqOrder; rw [selSort_mem _ (descBy_sw _)]; simp

theorem dqOrder_nodup (s : List Rat) (limit : Nat) (minScore : Rat) : (dqOrder s limit minScore).Nodup :=
  (selSort_perm _ (descBy_sw _) _).nodup_iff.mpr (List.nodup_range.sublist (List.filter_sublist))

theorem nmsCores_mem (s : List Rat) (cfg : DqCfg) (m : Nat) (h : m ∈ nmsCores s cfg) :
    m < dqLimit s.length cfg.recentStart ∧ cfg.minScore < s.getD m 0 := by
  have := (nms_foldl_sublist cfg.delta (coreCap cfg.k cfg.maxCores) _ ([], false)).subset h
  simp only [List.nil_append] at this
  exact (dqOrder_mem _ _ _ m).mp this

theorem nmsCores_sep (s : List Rat) (cfg : DqCfg) : (nmsCores s cfg).Pairwise (Sep cfg.delta) :=
  nms_foldl_sep _ _ _ _ List.Pairwise.nil

theorem nmsCores_nodup (s : List Rat) (cfg : DqCfg) : (nmsCores s cfg).Nodup :=
  (nms_foldl_sublist _ _ _ ([], false)).nodup (by simpa using dqOrder_nodup _ _ _)

theorem pick_foldl (k : Int) (l : List Prop3) (sel : List Nat) :
    (sel.Nodup → (l.foldl (pickBid k) sel).Nodup) ∧
      ((sel.length : Int) ≤ max k 0 → ((l.foldl (pickBid k) sel).length : Int) ≤ max k 0) ∧
      (∀ b ∈ sel, b ∈ l.foldl (pickBid k) sel) ∧
      (∀ b ∈ l.foldl (pickBid k) sel, b ∈ sel ∨ ∃ p ∈ l, p.2.2 = b) := by
  induction l generalizing sel with
  | nil => simp
  | cons p l ih =>
    rw [List.foldl_cons]
    obtain ⟨h1, h2, h3, h4⟩ := ih (pickBid k sel p)
    unfold pickBid at *
    refine ⟨fun hn => h1 ?_, fun hl => h2 ?_, fun b hb => h3 b ?_, fun b hb => ?_⟩
    · split
      · exact hn
      · split
        · exact hn
        · rename_i hm; exact List.nodup_append.mpr ⟨hn, by simp, fun a ha x hx => by
            simp at hx; subst hx; exact fun he => hm (he ▸ ha)⟩
    · split
      · exact hl
      · split
        · exact hl
        · rename_i hk _; simp at hk ⊢; omega
    · split
      · exact hb
      · split
        · exact hb
        · exact List.mem_append_left _ hb
    · rcases h4 b hb with h | ⟨q, hq, hqb⟩
      · split at h
        · exact Or.inl h
        · split at h
          · exact Or.inl h
          · rcases List.mem_append.mp h with h | h
            · exact Or.inl h
            · simp at h; exact Or.inr ⟨p, List.mem_cons_self .., h.symm⟩
      · exact Or.inr ⟨q, List.mem_cons_of_mem _ hq, hqb⟩

/-- WF-DQ-1: the cores are pairwise `≥ δ` apart; the result is sorted, duplicate-free, below
`limit`, and has at most `k` bids. -/
theorem dispersedQuota_spec (s : List Rat) (cfg : DqCfg) :
    (nmsCores s cfg).Pairwise (Sep cfg.delta) ∧ (dispersedQuota s cfg).Nodup ∧
      ((dispersedQuota s cfg).length : Int) ≤ max cfg.k 0 ∧
      (dispersedQuota s cfg).Pairwise (fun a b => a ≤ b) := by
  refine ⟨nmsCores_sep s cfg, ?_, ?_, ?_⟩
  · unfold dispersedQuota; dsimp only; split
    · exact List.nodup_nil
    · exact (selSort_perm _ natLt_sw _).nodup_iff.mpr ((pick_foldl _ _ []).1 List.nodup_nil)
  · unfold dispersedQuota; dsimp only; split
    · simp; omega
    · rw [selSort_length _ natLt_sw]; exact (pick_foldl _ _ []).2.1 (by simp; omega)
  · unfold dispersedQuota; dsimp only; split
    · exact List.Pairwise.nil
    · refine (selSort_pairwise _ natLt_sw _).imp fun h => ?_
      simp only [natLt, decide_eq_false_iff_not] at h; omega

/-! ## Dispersed quota: strong cores are selected first (WF-DQ-2) -/

theorem rat_trich (x y : Rat) : x < y ∨ x = y ∨ y < x := by
  rcases Rat.le_total (a := x) (b := y) with h | h
  · rcases Rat.le_iff_lt_or_eq.mp h with h | h
    · exact Or.inl h
    · exact Or.inr (Or.inl h)
  · rcases Rat.le_iff_lt_or_eq.mp h with h | h
    · exact Or.inr (Or.inr h)
    · exact Or.inr (Or.inl h.symm)

theorem propLt_sw : StrictWeak propLt := by
  refine ⟨fun a => ?_, fun a b c h1 h2 => ?_, fun a b c h => ?_⟩
  · simp [propLt, Rat.lt_irrefl]
  · simp only [propLt, decide_eq_true_eq] at *
    rcases h1 with h1 | ⟨e1, h1⟩ <;> rcases h2 with h2 | ⟨e2, h2⟩
    · exact Or.inl (rat_lt_trans h2 h1)
    · exact Or.inl (e2 ▸ h1)
    · exact Or.inl (e1 ▸ h2)
    · exact Or.inr ⟨e1.trans e2, by omega⟩
  · simp only [propLt, decide_eq_true_eq] at *
    rcases h with h | ⟨e, h⟩
    · rcases rat_lt_or_lt (b := b.1) h with h' | h'
      · exact Or.inr (Or.inl h')
      · exact Or.inl (Or.inl h')
    · rcases rat_trich b.1 a.1 with h' | h' | h'
      · exact Or.inl (Or.inl h')
      · by_cases hab : a.2.1 < b.2.1 ∨ (a.2.1 = b.2.1 ∧ a.2.2 < b.2.2)
        · exact Or.inl (Or.inr ⟨h'.symm, hab⟩)
        · exact Or.inr (Or.inr ⟨h'.trans e, by omega⟩)
      · exact Or.inr (Or.inl (e ▸ h'))

theorem mem_optProp {limit : Nat} {p : Rat} {r : Nat} {b : Int} {y : Prop3}
    (h : y ∈ optProp limit p r b) : y.2.1 = r ∧ y.1 = p := by
  unfold optProp at h; split at h
  · simp at h; subst h; exact ⟨rfl, rfl⟩
  · simp at h

/-- A proposal of core `c` is its ring-0 core entry or a flank of ring `≥ 1` whose priority is one of
the `λ` times `s_c`. -/
theorem mem_ringProposals (s : List Rat) (limit : Nat) (cfg : DqCfg) (c : Nat) (y : Prop3)
    (h : y ∈ ringProposals s limit cfg c) :
    y = (s.getD c 0, 0, c) ∨ (1 ≤ y.2.1 ∧ ∃ lam, (lam = cfg.l1 ∨ lam = cfg.l1o ∨ lam = cfg.l2 ∨
      lam = cfg.l3) ∧ y.1 = lam * s.getD c 0) := by
  unfold ringProposals at h
  simp only [List.mem_append, List.mem_singleton] at h
  rcases h with h | h
  · exact Or.inl h
  · right
    have key : ∀ lam r b, (lam = cfg.l1 ∨ lam = cfg.l1o ∨ lam = cfg.l2 ∨ lam = cfg.l3) → 1 ≤ r →
        y ∈ optProp limit (lam * s.getD c 0) r b → 1 ≤ y.2.1 ∧ ∃ lam', (lam' = cfg.l1 ∨
          lam' = cfg.l1o ∨ lam' = cfg.l2 ∨ lam' = cfg.l3) ∧ y.1 = lam' * s.getD c 0 :=
      fun lam r b hl hr hy => by
        obtain ⟨h1, h2⟩ := mem_optProp hy; exact ⟨h1 ▸ hr, lam, hl, h2⟩
    rcases h with (((h | h) | h) | h) | h
    · unfold ring1Props at h
      by_cases hq : sideScore s limit ((c : Int) - 1) ≤ sideScore s limit ((c : Int) + 1)
      · rw [ite_eq_left hq, List.mem_append] at h
        rcases h with h | h
        · exact key _ _ _ (Or.inl rfl) (by decide) h
        · exact key _ _ _ (Or.inr (Or.inl rfl)) (by decide) h
      · rw [ite_eq_right hq, List.mem_append] at h
        rcases h with h | h
        · exact key _ _ _ (Or.inl rfl) (by decide) h
        · exact key _ _ _ (Or.inr (Or.inl rfl)) (by decide) h
    · exact key _ _ _ (Or.inr (Or.inr (Or.inl rfl))) (by decide) h
    · exact key _ _ _ (Or.inr (Or.inr (Or.inl rfl))) (by decide) h
    · exact key _ _ _ (Or.inr (Or.inr (Or.inr rfl))) (by decide) h
    · exact key _ _ _ (Or.inr (Or.inr (Or.inr rfl))) (by decide) h

/-- WF-DQ-2 (the proved form of "guarantee 1"): if `λ1 ≥ λ1o, λ2, λ3`, `min_score ≥ 0`, and core
`c` scores at least `λ1` times every core, then `c`'s ring-0 proposal precedes every flank, so
`c` is selected whenever `k ≥ #cores`. -/
theorem cores_first (s : List Rat) (cfg : DqCfg) (h1o : cfg.l1o ≤ cfg.l1)
    (h2 : cfg.l2 ≤ cfg.l1) (h3 : cfg.l3 ≤ cfg.l1) (hmin : 0 ≤ cfg.minScore) (c : Nat)
    (hc : c ∈ nmsCores s cfg) (hu : ∀ m ∈ nmsCores s cfg, cfg.l1 * s.getD m 0 ≤ s.getD c 0)
    (hk : ((nmsCores s cfg).length : Int) ≤ cfg.k) : c ∈ dispersedQuota s cfg := by
  have hcl := (nmsCores_mem s cfg c hc).1
  have hpos := List.length_pos_of_mem hc
  unfold dispersedQuota; dsimp only
  rw [ite_eq_right (by omega), selSort_mem _ natLt_sw]
  have hx : (s.getD c 0, 0, c) ∈ selSort propLt
      ((nmsCores s cfg).flatMap (ringProposals s (dqLimit s.length cfg.recentStart) cfg)) := by
    rw [selSort_mem _ propLt_sw]
    exact List.mem_flatMap.mpr ⟨c, hc, by
      unfold ringProposals; exact List.mem_append_left _ (List.mem_singleton_self _)⟩
  obtain ⟨pre, post, hsplit⟩ := List.append_of_mem hx
  have hpw := selSort_pairwise propLt propLt_sw
    ((nmsCores s cfg).flatMap (ringProposals s (dqLimit s.length cfg.recentStart) cfg))
  rw [hsplit, List.pairwise_append] at hpw
  have hpre_core : ∀ y ∈ pre, y.2.2 ∈ nmsCores s cfg := by
    intro y hy
    have hyP := (selSort_mem _ propLt_sw _ y).mp (hsplit ▸ List.mem_append_left _ hy)
    obtain ⟨m, hm, hym⟩ := List.mem_flatMap.mp hyP
    rcases mem_ringProposals _ _ _ _ _ hym with h0 | ⟨hr, lam, hlam, hp⟩
    · subst h0; exact hm
    · exfalso
      have hsm : 0 ≤ s.getD m 0 :=
        Rat.le_of_lt (Rat.not_le.mp fun h => (Rat.not_le.mpr (nmsCores_mem s cfg m hm).2)
          (Rat.le_trans h hmin))
      have hlam' : lam ≤ cfg.l1 := by
        rcases hlam with e | e | e | e <;> subst e
        · exact Rat.le_refl
        · exact h1o
        · exact h2
        · exact h3
      have hle : y.1 ≤ s.getD c 0 := by
        rw [hp]; exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right hlam' hsm) (hu m hm)
      have hlt : propLt (s.getD c 0, 0, c) y = true := by
        unfold propLt; simp only [decide_eq_true_eq]
        rcases Rat.le_iff_lt_or_eq.mp hle with h | h
        · exact Or.inl h
        · exact Or.inr ⟨h.symm, Or.inl (by omega)⟩
      rw [hpw.2.2 y hy _ (List.mem_cons_self ..)] at hlt; cases hlt
  rw [hsplit, List.foldl_append, List.foldl_cons]
  apply (pick_foldl _ _ _).2.2.1
  have hS_sub : ∀ b ∈ pre.foldl (pickBid cfg.k) [], b ∈ nmsCores s cfg := fun b hb => by
    rcases (pick_foldl cfg.k pre []).2.2.2 b hb with h | ⟨q, hq, hqb⟩
    · simp at h
    · rw [← hqb]; exact hpre_core q hq
  have hS_nd := (pick_foldl cfg.k pre []).1 List.nodup_nil
  generalize pre.foldl (pickBid cfg.k) [] = S at hS_sub hS_nd
  unfold pickBid
  by_cases hcS : c ∈ S
  · by_cases hk' : cfg.k ≤ (S.length : Int) <;> simp [hk', hcS]
  · have hlen : S.length ≤ (nmsCores s cfg).length - 1 := by
      rw [← List.length_erase_of_mem hc]
      exact hS_nd.length_le_of_subset fun b hb =>
        (List.mem_erase_of_ne (fun h : b = c => hcS (h ▸ hb))).mpr (hS_sub b hb)
    rw [ite_eq_right (by omega), ite_eq_right hcS]; simp

/-! ## Evidence refresh and budget bounds (LX-ER-REFRESH-1, LX-ER-BUDGET-1) -/

theorem emit_foldl_le (prompt sep : List Nat) (ivs : List (Nat × Nat)) (st : List Nat × Bool) :
    (ivs.foldl (fun (st : List Nat × Bool) iv =>
      (st.1 ++ (if st.2 && !st.1.isEmpty then sep else []) ++ (prompt.drop iv.1).take (iv.2 - iv.1),
        true)) st).1.length ≤
      st.1.length + (ivs.map fun iv => iv.2 - iv.1).sum +
        sep.length * (if st.2 then ivs.length else ivs.length - 1) := by
  induction ivs generalizing st with
  | nil => simp
  | cons iv rest ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, List.length_cons]
    refine Nat.le_trans (ih _) ?_
    simp only [List.length_append, List.length_take, ite_true]
    have hx : (if st.2 && !st.1.isEmpty then sep else []).length ≤ (if st.2 then sep.length else 0) := by
      cases st.2 <;> simp; split <;> simp
    have ht : min (iv.2 - iv.1) (prompt.drop iv.1).length ≤ iv.2 - iv.1 := Nat.min_le_left ..
    cases h2 : st.2 <;> simp only [h2] at hx ⊢ <;> simp [Nat.mul_succ] at hx ⊢ <;> omega

theorem emit_le (prompt sep : List Nat) (ivs : List (Nat × Nat)) :
    (emit prompt sep ivs).length ≤ bound sep.length ivs := by
  have := emit_foldl_le prompt sep ivs ([], false)
  simpa [emit, bound] using this


theorem foldl_guard {α β : Type} (P : List β → Prop) (g : List β → α → List β)
    (hg : ∀ acc a, P acc → P (g acc a)) (l : List α) (init : List β) (h : P init) :
    P (l.foldl g init) := by
  induction l generalizing init with
  | nil => exact h
  | cons a l ih => exact ih _ (hg _ _ h)

theorem bound_assemble_nil (s : Nat) (h : Bool) : bound s (assemble h [] []) = 0 := by
  cases h <;> rfl

/-- LX-ER-REFRESH-1, fixed branch (`refreshOverrun`): the output never exceeds
`max_refresh_tokens`. -/
theorem buildRefresh_fixed_le (fixes : Fixes) (hf : fixes .refreshOverrun = true) (cfg : RefreshCfg)
    (tok : Option Tok) (prompt bids : List Nat) (scores : Option (List Rat)) :
    (buildRefresh fixes cfg tok prompt bids scores).length ≤ cfg.maxTok := by
  unfold buildRefresh; dsimp only; rw [ite_eq_left hf]
  refine Nat.le_trans (emit_le _ _ _) ?_
  generalize hch : List.foldl _ [] _ = chosen
  have hc : bound cfg.sep.length (assemble (cfg.headers && tok.isSome) chosen []) ≤ cfg.maxTok := by
    rw [← hch]
    refine foldl_guard (fun ch => bound cfg.sep.length (assemble _ ch []) ≤ cfg.maxTok) _ ?_ _ _
      (by rw [bound_assemble_nil]; exact Nat.zero_le _)
    intro acc a ha; split
    · assumption
    · exact ha
  split
  · refine foldl_guard (fun hs => bound cfg.sep.length (assemble _ chosen hs) ≤ cfg.maxTok) _ ?_ _ _ hc
    intro acc a ha; split
    · split
      · next h => exact h.2.2
      · exact ha
    · exact ha
  · exact hc

/-- The `max_refresh_tokens` claim for the Python branch (refuted). -/
def LX_ER_REFRESH_1_stmt : Prop :=
  ∀ (cfg : RefreshCfg) (tok : Option Tok) (prompt bids : List Nat) (scores : Option (List Rat)),
    (buildRefresh Lux.Contract.Divergence.python cfg tok prompt bids scores).length ≤ cfg.maxTok

/-- LX-ER-REFRESH-1: `C = 2, S = 0`, bids `[0, 2]`, bridge 0, budget 4 accepts `(0,2), (4,6)` and
the gap-4 merge emits `(0, 6)`: 6 tokens. -/
theorem LX_ER_REFRESH_1 : ¬ LX_ER_REFRESH_1_stmt := fun h =>
  absurd (h { sink := 0, blockSize := 2, docLen := 40, maxTok := 4, bridge := 0 } none
    (List.range' 100 40) [0, 2] none) (by decide +kernel)

/-- LX-ER-BUDGET-1, fixed branch (`budgetFloor`): `0 ≤ budget ≤ max 0 (S_max - N_cold - W)`. -/
theorem elasticBudget_fixed_le (fixes : Fixes) (hf : fixes .budgetFloor = true) (scores : List Rat)
    (sMax nCold W C : Int) (mcq : Bool) :
    0 ≤ elasticBudget fixes scores sMax nCold W C mcq ∧
      elasticBudget fixes scores sMax nCold W C mcq ≤ max 0 (sMax - nCold - W) := by
  unfold elasticBudget; dsimp only; rw [ite_eq_left hf]
  split <;> (constructor <;> (try split) <;> omega)

/-- The `S_max - N_cold - W` bound for the Python branch (refuted). -/
def LX_ER_BUDGET_1_stmt : Prop :=
  ∀ (scores : List Rat) (sMax nCold W C : Int) (mcq : Bool),
    elasticBudget Lux.Contract.Divergence.python scores sMax nCold W C mcq ≤ max 0 (sMax - nCold - W)

/-- LX-ER-BUDGET-1 (refute): `s_max = 100, n_cold = 0, W = 256` and no scores give 256, above both
`s_max` and `max 0 (s_max - n_cold - W) = 0`. -/
theorem LX_ER_BUDGET_1_refute : ¬ LX_ER_BUDGET_1_stmt := fun h =>
  absurd (h [] 100 0 256 32 false) (by decide +kernel)

/-- With `ov = 0` (the runtime) the windows are `[S + b·C_b, S + (b+1)·C_b)`, the inventory form. -/
theorem engramBlocks_zero (T S Cb : Nat) :
    engramBlocks T S Cb 0 =
      (List.range ((T - S) / Cb)).map fun b => (S + b * Cb, S + (b + 1) * Cb) := by
  unfold engramBlocks
  apply List.map_congr_left
  intro b hb
  have hb' := List.mem_range.mp hb
  have h1 : (b + 1) * Cb ≤ T - S :=
    Nat.le_trans (Nat.mul_le_mul_right Cb hb') (Nat.div_mul_le_self _ _)
  simp only [Nat.sub_zero, Nat.add_zero, Prod.mk.injEq]
  have hTS : S ≤ T := by
    refine Nat.le_of_not_lt fun hc => ?_
    rw [Nat.sub_eq_zero_of_le (Nat.le_of_lt hc), Nat.zero_div] at hb'
    exact Nat.not_lt_zero _ hb'
  generalize (b + 1) * Cb = x at h1 ⊢
  generalize b * Cb = y
  constructor <;> omega

/-! ## Kernel vectors and registry -/

/-- The probe example of WF-DQ-1 (`water_filling.py` docstring). -/
theorem dispersedQuota_probe :
    dispersedQuota [0, 5, 0, 0, 0, 0, 4, 0, 0, 0, 1] { k := 4 } = [1, 2, 6, 10] := by decide +kernel

def WF_DQ_1_stmt : Prop :=
  ∀ (s : List Rat) (cfg : DqCfg),
    (nmsCores s cfg).Pairwise (Sep cfg.delta) ∧ (dispersedQuota s cfg).Nodup ∧
      ((dispersedQuota s cfg).length : Int) ≤ max cfg.k 0 ∧
      (dispersedQuota s cfg).Pairwise (fun a b => a ≤ b)

theorem WF_DQ_1 : WF_DQ_1_stmt := dispersedQuota_spec

def WF_DQ_2_stmt : Prop :=
  ∀ (s : List Rat) (cfg : DqCfg), cfg.l1o ≤ cfg.l1 → cfg.l2 ≤ cfg.l1 → cfg.l3 ≤ cfg.l1 →
    0 ≤ cfg.minScore → ∀ (c : Nat), c ∈ nmsCores s cfg →
    (∀ m ∈ nmsCores s cfg, cfg.l1 * s.getD m 0 ≤ s.getD c 0) →
    ((nmsCores s cfg).length : Int) ≤ cfg.k → c ∈ dispersedQuota s cfg

theorem WF_DQ_2 : WF_DQ_2_stmt := cores_first

theorem WF_DQ_2_nonvacuous :
    ∃ (s : List Rat) (cfg : DqCfg) (c : Nat), cfg.l1o ≤ cfg.l1 ∧ cfg.l2 ≤ cfg.l1 ∧
      cfg.l3 ≤ cfg.l1 ∧ 0 ≤ cfg.minScore ∧ c ∈ nmsCores s cfg ∧
      (∀ m ∈ nmsCores s cfg, cfg.l1 * s.getD m 0 ≤ s.getD c 0) ∧
      ((nmsCores s cfg).length : Int) ≤ cfg.k :=
  ⟨[0, 5, 0, 0, 0, 0, 4, 0, 0, 0, 1], { k := 4 }, 1, by decide +kernel⟩

open Lux.Registry in
def registry : List Entry := [
  { id := "WF-GREEDY-1", decl := ``greedy, status := .exec,
    source := "core/water_filling.py:172-221",
    note := "eps = 0 path over Rat; the stable argsort is selSort. The 1e-12 slack is the binary64 \
      value. eps > 0 (bisection) stays in Spec." },
  { id := "WF-DQ-1", decl := ``dispersedQuota, status := .exec,
    source := "core/water_filling.py:224-318",
    note := "dispersedQuota_probe is the docstring example ([1, 2, 6, 10])." },
  { id := "WF-DQ-1", role := "prove", decl := ``WF_DQ_1, stmt? := ``WF_DQ_1_stmt, status := .proved,
    source := "core/water_filling.py:224-318",
    note := "Cores pairwise >= delta apart (Sep), result Nodup, at most max k 0 bids, sorted." },
  { id := "WF-DQ-2", decl := ``WF_DQ_2, stmt? := ``WF_DQ_2_stmt,
    nonvacuous? := ``WF_DQ_2_nonvacuous, status := .proved,
    source := "core/water_filling.py:270-318",
    note := "cores_first. Needs min_score >= 0 (so cores score >= 0) besides the lambda order; \
      u_c >= l1 * u_m is taken over every core." },
  { id := "LX-ER-FUSE-1", decl := ``fuse, status := .exec,
    source := "torch_core/evidence_refresh.py:406-452",
    note := "Rat; round half-even via Exec.Float.roundTiesEvenInt. Consensus ties break by the \
      lower block id (numpy's default argsort is not stable)." },
  { id := "LX-ER-BUDGET-1", decl := ``elasticBudget, status := .exec,
    source := "torch_core/evidence_refresh.py:278-304",
    note := "budgetFloor: elasticBudget_fixed_le proves 0 <= budget <= max 0 (s_max - n_cold - W) \
      for the fixed branch." },
  { id := "LX-ER-BUDGET-1", role := "refute", decl := ``LX_ER_BUDGET_1_refute,
    stmt? := ``LX_ER_BUDGET_1_stmt, status := .refuted,
    source := "torch_core/evidence_refresh.py:278-304",
    note := "Python floors s_free at 256: s_max = 100, n_cold = 0, W = 256 gives 256." },
  { id := "LX-ER-REFRESH-1", decl := ``LX_ER_REFRESH_1, stmt? := ``LX_ER_REFRESH_1_stmt,
    status := .refuted, source := "torch_core/evidence_refresh.py:141-242",
    note := "Budget 4 gives 6 tokens on the Python branch. refreshOverrun: buildRefresh_fixed_le \
      proves the fixed branch never exceeds max_refresh_tokens (emit_le bounds the output by the \
      merged lengths plus separators)." },
  { id := "LX-RT-PREFILL-10", decl := ``engramBlocks, status := .exec,
    source := "engine/runtime.py:177-181",
    note := "Only the Byte-Engram block windows (map D5); engramBlocks_zero gives the runtime form \
      (ov = 0). Cache binding and the prefill chunk loop are runtime plumbing." }
]

end Lux.Exec.Select

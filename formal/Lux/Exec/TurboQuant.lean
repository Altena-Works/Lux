import Lux.Exec.Quant
import Lux.Registry.Types

/-!
# TurboQuant discrete invariants (`Lux.Exec.TurboQuant`)

Core only (no Mathlib, Aeneas or `Lux.Rust`; `Lux.Check` (e) enforces it). No function here
recurses (Lean compiles even structural recursion through a partial `_unsafe_rec`, which
`Lux.Check` (e) rejects).

Covers the discrete Tier-2 TurboQuant obligations from `torch_core/turboquant_kv.py` (v0.9)
not already in `Lux.Exec.Quant` (V09-TQ-1..4):

- V09-TQ-5: `bucketize` (`right = False`) range, monotonicity, sorted-index characterization,
  QJL sign bit (`proj >= 0`), and LUT dequantization round-trip for all four packing layouts
  (4-bit, 3-bit MSE + 1-bit QJL joint nibble, 2-bit, and 1-bit QJL).
- V09-TQ-6: `TurboQuantLayerCache.append` flush state machine (sink, quantized middle tiles,
  recent tail), equivalence of the `while` flush loop to a single division step, chunking
  independence `num_tiles = max(0, T - S - W) / tile_size`, `tail_len < W + tile_size`, and
  tile post-sink offset spans `[i * tile_size, (i + 1) * tile_size)`.
- V09-TQ-7: middle-tile causal mask skip predicate (`¬causal ∨ q_len ≤ 1 ∨ max(tile_pos) < min(q_pos)`),
  soundness of skipping without any monotonicity assumption on positions, and decode (`q_len = 1`)
  bypass.
-/

namespace Lux.Exec.TurboQuant

open Lux.Exec.Quant (field packTq4 unpackTq4 packTq3 unpackTq3 packTq2 unpackTq2 packQjl unpackQjl
  unpackTq4_packTq4 unpackTq3_packTq3 unpackTq2_packTq2 unpackQjl_packQjl lutDequant4 lutDequant4_eq)

/-! ## V09-TQ-5: `bucketize`, QJL sign bit, and LUT dequantization -/

/-- `torch.bucketize(z, t, right=False)` (L191, L236) on integer/scaled-rational thresholds:
the count of thresholds strictly below `z`. -/
def bucketize (t : List Int) (z : Int) : Nat :=
  (t.filter fun x => decide (x < z)).length

/-- `qjl_bits = (proj_r >= 0).to(uint8)` (L198). -/
def qjlBit (proj : Int) : Nat := if 0 ≤ proj then 1 else 0

/-- 1-bit QJL sign LUT value `2 * b - 1 ∈ {-1, +1}` (L153, L166). -/
def qjlSign (b : Nat) : Int := 2 * (b : Int) - 1

theorem bucketize_lt (t : List Int) (z : Int) : bucketize t z < t.length + 1 := by
  unfold bucketize
  have h := List.length_filter_le (fun x => decide (x < z)) t
  omega

theorem bucketize_lt_pow (b : Nat) (t : List Int) (z : Int) (ht : t.length = 2 ^ b - 1) :
    bucketize t z < 2 ^ b := by
  have h1 := bucketize_lt t z
  have h2 : 0 < 2 ^ b := Nat.two_pow_pos b
  omega

theorem length_filter_le_of_imp {α : Type} (p q : α → Bool) (hpq : ∀ x, p x = true → q x = true)
    (l : List α) : (l.filter p).length ≤ (l.filter q).length := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.filter_cons]
    cases hp : p a
    · cases hq : q a <;> simp <;> omega
    · rw [hpq a hp]; simp; omega

/-- `bucketize` is monotone in `z`. -/
theorem bucketize_mono (t : List Int) (z z' : Int) (h : z ≤ z') :
    bucketize t z ≤ bucketize t z' := by
  apply length_filter_le_of_imp
  intro x hx
  simp only [decide_eq_true_eq] at hx ⊢
  omega

theorem bucketize_nil (z : Int) : bucketize [] z = 0 := rfl

theorem bucketize_cons (a : Int) (t : List Int) (z : Int) :
    bucketize (a :: t) z = (if a < z then 1 else 0) + bucketize t z := by
  unfold bucketize
  by_cases h : a < z <;> simp [h] <;> omega

/-- When `t` is ascending (`Pairwise (· ≤ ·)`), `bucketize t z` is the exact `right = False`
split point: `t[j] < z ↔ j < bucketize t z`. -/
theorem bucketize_sorted_iff (t : List Int) (ht : t.Pairwise (· ≤ ·)) (z : Int) :
    ∀ j (hj : j < t.length), t[j] < z ↔ j < bucketize t z := by
  induction ht with
  | nil => intro j hj; cases hj
  | @cons a l ha hl ih =>
    intro j hj
    rw [bucketize_cons]
    cases j with
    | zero =>
      simp only [List.getElem_cons_zero]
      by_cases haz : a < z
      · simp [haz]; omega
      · have h0 : bucketize l z = 0 := by
          unfold bucketize
          have hf : l.filter (fun x => decide (x < z)) = [] := by
            rw [List.filter_eq_nil_iff]
            intro x hx
            have hax := ha x hx
            simp only [decide_eq_true_eq]
            omega
          rw [hf]; rfl
        simp [haz, h0]
    | succ j =>
      simp only [List.getElem_cons_succ]
      have hj' : j < l.length := by simpa using hj
      have hih := ih j hj'
      by_cases haz : a < z
      · simp only [haz, ↓reduceIte]; omega
      · have h0 : bucketize l z = 0 := by
          unfold bucketize
          have hf : l.filter (fun x => decide (x < z)) = [] := by
            rw [List.filter_eq_nil_iff]
            intro x hx
            have hax := ha x hx
            simp only [decide_eq_true_eq]
            omega
          rw [hf]; rfl
        have hlj : ¬ l[j] < z := by
          have hax := ha l[j] (List.getElem_mem hj')
          omega
        simp [haz, h0, hlj]

theorem qjlBit_lt (proj : Int) : qjlBit proj < 2 := by
  unfold qjlBit
  split <;> omega

/-- 2-bit LUT dequantization: `lut[byte].reshape(...)` with `lut = c[idx2]` (L148, L169, L175). -/
def lutDequant2 {α : Type} (c : Nat → α) (bs : List UInt8) : List α :=
  (List.range (4 * bs.length)).map fun i => c (field 2 (bs.getD (i / 4) 0) (i % 4))

/-- 3-bit joint-nibble MSE LUT dequantization: `c[nibble >> 1]` (L161-165). -/
def lutDequant3Mse {α : Type} (c : Nat → α) (bs : List UInt8) : List α :=
  (List.range (2 * bs.length)).map fun i => c (field 4 (bs.getD (i / 2) 0) (i % 2) >>> 1)

/-- 3-bit joint-nibble QJL sign LUT dequantization: `2 * (nibble & 1) - 1` (L164, L166). -/
def lutDequant3Qjl (bs : List UInt8) : List Int :=
  (List.range (2 * bs.length)).map fun i => qjlSign (field 4 (bs.getD (i / 2) 0) (i % 2) &&& 1)

/-- 1-bit QJL sign LUT dequantization: `2 * bit - 1` (L152-153, L170). -/
def lutDequantQjl (bs : List UInt8) : List Int :=
  (List.range (8 * bs.length)).map fun i => qjlSign (field 1 (bs.getD (i / 8) 0) (i % 8))

theorem lutDequant2_eq {α : Type} (c : Nat → α) (bs : List UInt8) :
    lutDequant2 c bs = (unpackTq2 bs).map c := by
  simp [lutDequant2, unpackTq2, Lux.Exec.Quant.unpackList, List.map_map, Function.comp_def]

theorem lutDequant3Mse_eq {α : Type} (c : Nat → α) (bs : List UInt8) :
    lutDequant3Mse c bs = (unpackTq3 bs).1.map c := by
  simp [lutDequant3Mse, unpackTq3, unpackTq4, Lux.Exec.Quant.unpackList, List.map_map,
    Function.comp_def]

theorem lutDequant3Qjl_eq (bs : List UInt8) :
    lutDequant3Qjl bs = (unpackTq3 bs).2.map qjlSign := by
  simp [lutDequant3Qjl, unpackTq3, unpackTq4, Lux.Exec.Quant.unpackList, List.map_map,
    Function.comp_def]

theorem lutDequantQjl_eq (bs : List UInt8) :
    lutDequantQjl bs = (unpackQjl bs).map qjlSign := by
  simp [lutDequantQjl, unpackQjl, Lux.Exec.Quant.unpackList, List.map_map, Function.comp_def]

theorem dequant4_bucketize {α : Type} (c : Nat → α) (t zs : List Int)
    (ht : t.length = 15) (he : zs.length % 2 = 0) :
    lutDequant4 c (packTq4 (zs.map (bucketize t))) = zs.map (fun z => c (bucketize t z)) := by
  rw [lutDequant4_eq, unpackTq4_packTq4]
  · simp [List.map_map, Function.comp_def]
  · intro x hx
    obtain ⟨z, _, rfl⟩ := List.mem_map.mp hx
    exact bucketize_lt_pow 4 t z (by omega)
  · simpa using he

theorem dequant2_bucketize {α : Type} (c : Nat → α) (t zs : List Int)
    (ht : t.length = 3) (he : zs.length % 4 = 0) :
    lutDequant2 c (packTq2 (zs.map (bucketize t))) = zs.map (fun z => c (bucketize t z)) := by
  rw [lutDequant2_eq, unpackTq2_packTq2]
  · simp [List.map_map, Function.comp_def]
  · intro x hx
    obtain ⟨z, _, rfl⟩ := List.mem_map.mp hx
    exact bucketize_lt_pow 2 t z (by omega)
  · simpa using he

theorem dequant3_bucketize {α : Type} (c : Nat → α) (t zs ps : List Int)
    (ht : t.length = 7) (hl : zs.length = ps.length) (he : zs.length % 2 = 0) :
    lutDequant3Mse c (packTq3 (zs.map (bucketize t)) (ps.map qjlBit)) =
      zs.map (fun z => c (bucketize t z)) ∧
    lutDequant3Qjl (packTq3 (zs.map (bucketize t)) (ps.map qjlBit)) =
      ps.map (fun p => qjlSign (qjlBit p)) := by
  have hunp : unpackTq3 (packTq3 (zs.map (bucketize t)) (ps.map qjlBit)) =
      (zs.map (bucketize t), ps.map qjlBit) := by
    apply unpackTq3_packTq3
    · intro x hx
      obtain ⟨z, _, rfl⟩ := List.mem_map.mp hx
      exact bucketize_lt_pow 3 t z (by omega)
    · intro x hx
      obtain ⟨p, _, rfl⟩ := List.mem_map.mp hx
      exact qjlBit_lt p
    · simpa using hl
    · simpa using he
  constructor
  · rw [lutDequant3Mse_eq, hunp]; simp [List.map_map, Function.comp_def]
  · rw [lutDequant3Qjl_eq, hunp]; simp [List.map_map, Function.comp_def]

theorem dequantQjl_pack (ps : List Int) (he : ps.length % 8 = 0) :
    lutDequantQjl (packQjl (ps.map qjlBit)) = ps.map (fun p => qjlSign (qjlBit p)) := by
  rw [lutDequantQjl_eq, unpackQjl_packQjl]
  · simp [List.map_map, Function.comp_def]
  · intro x hx
    obtain ⟨p, _, rfl⟩ := List.mem_map.mp hx
    exact qjlBit_lt p
  · simpa using he

/-! ## V09-TQ-6: `TurboQuantLayerCache.append` flush state machine -/

/-- Counts of `TurboQuantLayerCache` (L326-336): total tokens seen, sink length, quantized
middle tile count, and exact recent tail length. -/
structure TqFlushSt where
  total : Nat
  sink : Nat
  tiles : Nat
  tail : Nat
  deriving DecidableEq, Repr

/-- One iteration of the Python `while tail >= recent_window + tile_size` loop (L401-413). -/
def flushStep (tileSize W : Nat) (st : Nat × Nat) : Nat × Nat :=
  if W + tileSize ≤ st.2 then (st.1 + 1, st.2 - tileSize) else st

/-- The `while` loop bounded by `tail` iterations (each active step drops `tail` by `tileSize ≥ 1`). -/
def flushWhile (tileSize W : Nat) (tiles tail : Nat) : Nat × Nat :=
  Nat.repeat (flushStep tileSize W) tail (tiles, tail)

theorem repeat_succ_apply {α : Type} (f : α → α) (k : Nat) (x : α) :
    Nat.repeat f (k + 1) x = Nat.repeat f k (f x) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    show f (Nat.repeat f (k + 1) x) = f (Nat.repeat f k (f x))
    rw [ih]

theorem repeat_flushStep_eq (C W : Nat) (hC : 0 < C) :
    ∀ (k tiles tail : Nat), (tail - W) / C ≤ k →
      Nat.repeat (flushStep C W) k (tiles, tail) =
        (tiles + (tail - W) / C, tail - ((tail - W) / C) * C) := by
  intro k
  induction k with
  | zero =>
    intro tiles tail hk
    have h0 : (tail - W) / C = 0 := Nat.eq_zero_of_le_zero hk
    simp [Nat.repeat, h0]
  | succ k ih =>
    intro tiles tail hk
    rw [repeat_succ_apply]
    by_cases h : W + C ≤ tail
    · have hstep : flushStep C W (tiles, tail) = (tiles + 1, tail - C) := by
        simp [flushStep, h]
      rw [hstep]
      have hdiv : (tail - C - W) / C + 1 = (tail - W) / C := by
        have h1 : tail - W = (tail - C - W) + C := by omega
        rw [h1, Nat.add_div_right _ hC]
      have hk' : (tail - C - W) / C ≤ k := by omega
      rw [ih (tiles + 1) (tail - C) hk']
      refine Prod.ext (by omega) ?_
      have hmul : ((tail - W) / C) * C = ((tail - C - W) / C) * C + C := by
        rw [← hdiv, Nat.add_mul, Nat.one_mul]
      omega
    · have hstep : flushStep C W (tiles, tail) = (tiles, tail) := by
        simp [flushStep, h]
      rw [hstep]
      have h0 : (tail - W) / C = 0 := Nat.div_eq_of_lt (by omega)
      have hk' : (tail - W) / C ≤ k := by omega
      rw [ih tiles tail hk', h0]

/-- The `while` flush loop of `turboquant_kv.py:401-413` equals one division step. -/
theorem flushWhile_eq (C W : Nat) (hC : 0 < C) (tiles tail : Nat) :
    flushWhile C W tiles tail = (tiles + (tail - W) / C, tail - ((tail - W) / C) * C) := by
  apply repeat_flushStep_eq C W hC tail tiles tail
  have h1 : (tail - W) / C ≤ tail - W := Nat.div_le_self _ _
  omega

/-- `TurboQuantLayerCache.append` (L361-413) on token counts. -/
def tqAppend (tileSize S W : Nat) (s : TqFlushSt) (t : Nat) : TqFlushSt :=
  if t = 0 then s
  else if t - min (S - s.sink) t = 0 then
    { s with total := s.total + t, sink := s.sink + min (S - s.sink) t }
  else
    let take := min (S - s.sink) t
    let tail := s.tail + (t - take)
    let (tiles', tail') := flushWhile tileSize W s.tiles tail
    { total := s.total + t, sink := s.sink + take, tiles := tiles', tail := tail' }

/-- Run a sequence of appends `ts` starting from an empty `TurboQuantLayerCache`. -/
def tqRun (tileSize S W : Nat) (ts : List Nat) : TqFlushSt :=
  ts.foldl (tqAppend tileSize S W) ⟨0, 0, 0, 0⟩

/-- Flush invariant: sink fills first, `sink + tail + tileSize * tiles = total`,
`tail < W + tileSize`, and once any tile has flushed `W ≤ tail`. -/
def TqFlushInv (tileSize S W : Nat) (s : TqFlushSt) : Prop :=
  s.sink = min s.total S ∧ s.sink + s.tail + tileSize * s.tiles = s.total ∧
    s.tail < W + tileSize ∧ (s.sink < S → s.tail + tileSize * s.tiles = 0) ∧
    (0 < tileSize * s.tiles → W ≤ s.tail)

theorem tqAppend_total (C S W : Nat) (s : TqFlushSt) (t : Nat) :
    (tqAppend C S W s t).total = s.total + t := by
  unfold tqAppend
  by_cases h0 : t = 0
  · simp [h0]
  · by_cases hr : t - min (S - s.sink) t = 0
    · simp [h0, hr]
    · simp [h0, hr]

theorem foldl_tqAppend_total (C S W : Nat) (ts : List Nat) (s : TqFlushSt) :
    (ts.foldl (tqAppend C S W) s).total = s.total + ts.sum := by
  induction ts generalizing s with
  | nil => simp
  | cons t ts ih => rw [List.foldl_cons, ih, tqAppend_total, List.sum_cons]; omega

theorem tqFlushInv_append {C S W : Nat} (hC : 0 < C) {s : TqFlushSt} (hs : TqFlushInv C S W s)
    (t : Nat) : TqFlushInv C S W (tqAppend C S W s t) := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := hs
  unfold tqAppend
  by_cases h0 : t = 0
  · simp [h0]; exact ⟨h1, h2, h3, h4, h5⟩
  · simp only [h0, ↓reduceIte]
    by_cases hr : t - min (S - s.sink) t = 0
    · simp only [hr, ↓reduceIte, TqFlushInv]
      by_cases hS : s.sink < S
      · have := h4 hS
        refine ⟨by omega, by omega, by omega, fun _ => by omega, fun h => h5 h⟩
      · omega
    · simp only [hr, ↓reduceIte, flushWhile_eq C W hC, TqFlushInv]
      generalize hm : s.tail + (t - min (S - s.sink) t) - W = m
      have hdm := Nat.div_add_mod m C
      have hml := Nat.mod_lt m hC
      rw [Nat.mul_comm (m / C) C, Nat.mul_add]
      generalize C * (m / C) = q at hdm ⊢
      by_cases hS : s.sink < S
      · have := h4 hS
        refine ⟨by omega, by omega, by omega, fun _ => by omega, fun _ => by omega⟩
      · refine ⟨by omega, by omega, by omega, fun _ => by omega, fun h => ?_⟩
        by_cases hq : q = 0
        · have := h5 (by omega); omega
        · omega

theorem tqFlushInv_run {C S W : Nat} (hC : 0 < C) (ts : List Nat) :
    TqFlushInv C S W (tqRun C S W ts) := by
  have h0 : TqFlushInv C S W ⟨0, 0, 0, 0⟩ := by simp only [TqFlushInv]; omega
  unfold tqRun
  generalize (⟨0, 0, 0, 0⟩ : TqFlushSt) = s at h0
  induction ts generalizing s with
  | nil => exact h0
  | cons t ts ih => exact ih _ (tqFlushInv_append hC h0 t)

theorem tiles_of_tqFlushInv {C S W : Nat} (hC : 0 < C) {s : TqFlushSt} (hs : TqFlushInv C S W s) :
    s.tiles = (s.total - S - W) / C := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := hs
  have hcomm : s.tiles * C = C * s.tiles := Nat.mul_comm _ _
  refine (Nat.div_eq_of_lt_le ?_ ?_).symm
  · rw [hcomm]
    by_cases hS : s.sink < S
    · have := h4 hS; omega
    · by_cases hq : 0 < C * s.tiles
      · have := h5 hq; omega
      · omega
  · rw [Nat.succ_mul, hcomm]
    by_cases hS : s.sink < S
    · have := h4 hS; omega
    · by_cases hq : 0 < C * s.tiles
      · have := h5 hq; omega
      · omega

/-- Post-sink offset half-open span `[i * tileSize, (i + 1) * tileSize)` of tile `i`. -/
def tileSpan (tileSize i : Nat) : Nat × Nat := (i * tileSize, (i + 1) * tileSize)

theorem tileSpan_props (tileSize i : Nat) :
    (tileSpan tileSize i).2 - (tileSpan tileSize i).1 = tileSize ∧
    (tileSpan tileSize (i + 1)).1 = (tileSpan tileSize i).2 := by
  unfold tileSpan
  constructor <;> rw [Nat.add_mul, Nat.one_mul] <;> omega

/-- V09-TQ-6 main theorem: chunking independence of `tqRun` for any `tileSize > 0`. -/
theorem tq_flush_chunk_indep (tileSize S W : Nat) (hC : 0 < tileSize) (ts : List Nat) :
    let st := tqRun tileSize S W ts
    st.total = ts.sum ∧
    st.sink = min ts.sum S ∧
    st.tiles = (ts.sum - S - W) / tileSize ∧
    st.tail = ts.sum - st.sink - tileSize * st.tiles ∧
    st.tail < W + tileSize := by
  have hinv := tqFlushInv_run (S := S) (W := W) hC ts
  have htot : (tqRun tileSize S W ts).total = ts.sum := by
    simpa [tqRun] using foldl_tqAppend_total tileSize S W ts ⟨0, 0, 0, 0⟩
  have htiles := tiles_of_tqFlushInv hC hinv
  obtain ⟨h1, h2, h3, _, _⟩ := hinv
  rw [htot] at h1 h2 htiles
  refine ⟨htot, h1, htiles, by omega, h3⟩

/-- Concrete default parameters from `TurboQuantLayerCache` (`tile_size = 2048, S = 16, W = 128`). -/
theorem tq_tiles_default (ts : List Nat) :
    (tqRun 2048 16 128 ts).tiles = (ts.sum - 16 - 128) / 2048 ∧
    (tqRun 2048 16 128 ts).tail < 128 + 2048 := by
  have h := tq_flush_chunk_indep 2048 16 128 (by decide) ts
  exact ⟨h.2.2.1, h.2.2.2.2⟩

/-! ## V09-TQ-7: Middle-tile causal mask skip soundness -/

/-- True maximum of a position list (`tile_pos.max()`, L542). -/
def listMax (l : List Nat) : Nat := l.foldl max 0

/-- True minimum of a non-empty position list (`q_pos_l.min()`, L510). -/
def listMin (l : List Nat) : Nat := l.foldl min (l.headD 0)

theorem foldl_max_ge_init (l : List Nat) (a : Nat) : a ≤ l.foldl max a := by
  induction l generalizing a with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    rw [List.foldl_cons]
    exact Nat.le_trans (Nat.le_max_left a x) (ih (max a x))

theorem le_foldl_max (l : List Nat) (a p : Nat) (hp : p ∈ l) : p ≤ l.foldl max a := by
  induction l generalizing a with
  | nil => cases hp
  | cons x xs ih =>
    rw [List.foldl_cons]
    cases hp with
    | head => exact Nat.le_trans (Nat.le_max_right a p) (foldl_max_ge_init xs (max a p))
    | tail _ h => exact ih (max a x) h

theorem le_listMax (l : List Nat) (p : Nat) (hp : p ∈ l) : p ≤ listMax l :=
  le_foldl_max l 0 p hp

theorem foldl_min_le_init (l : List Nat) (a : Nat) : l.foldl min a ≤ a := by
  induction l generalizing a with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    rw [List.foldl_cons]
    exact Nat.le_trans (ih (min a x)) (Nat.min_le_left a x)

theorem foldl_min_le (l : List Nat) (a q : Nat) (hq : q ∈ l) : l.foldl min a ≤ q := by
  induction l generalizing a with
  | nil => cases hq
  | cons x xs ih =>
    rw [List.foldl_cons]
    cases hq with
    | head => exact Nat.le_trans (foldl_min_le_init xs (min a q)) (Nat.min_le_right a q)
    | tail _ h => exact ih (min a x) h

theorem listMin_le (l : List Nat) (q : Nat) (hq : q ∈ l) : listMin l ≤ q :=
  foldl_min_le l (l.headD 0) q hq

/-- `tile_needs_causal = causal and q_len > 1 and tile_pos.max() >= q_pos_min` (L542). -/
def tileNeedsCausal (causal : Bool) (qpos tilePos : List Nat) : Bool :=
  causal && decide (1 < qpos.length) && decide (listMin qpos ≤ listMax tilePos)

/-- Whether key position `p` in `tilePos` is visible to query position `q` in `qpos`
after the middle-tile mask decision (L478-480, L542-551). -/
def tileVisible (causal : Bool) (qpos tilePos : List Nat) (q p : Nat) : Bool :=
  if tileNeedsCausal causal qpos tilePos then decide (p ≤ q) else true

/-- Characterization of when the middle-tile causal mask is skipped. -/
theorem tileNeedsCausal_false_iff (causal : Bool) (qpos tilePos : List Nat) :
    tileNeedsCausal causal qpos tilePos = false ↔
      causal = false ∨ qpos.length ≤ 1 ∨ listMax tilePos < listMin qpos := by
  unfold tileNeedsCausal
  cases causal <;> simp <;> omega

/-- Soundness of skipping without any monotonicity hypothesis: `max(tilePos) < min(qpos)`
implies every key position in the tile is strictly below every query position. -/
theorem tq_tileSkip_sound (tilePos qpos : List Nat) (h : listMax tilePos < listMin qpos) :
    ∀ p ∈ tilePos, ∀ q ∈ qpos, p < q := by
  intro p hp q hq
  have h1 := le_listMax tilePos p hp
  have h2 := listMin_le qpos q hq
  omega

/-- In causal prefill (`causal = true`, `q_len > 1`), `tileVisible` agrees identically with the
exact causal predicate `p ≤ q` on every `(q, p) ∈ qpos × tilePos`, whether or not the mask
was skipped. -/
theorem tileVisible_prefill_exact (qpos tilePos : List Nat) (hqlen : 1 < qpos.length)
    (q p : Nat) (hq : q ∈ qpos) (hp : p ∈ tilePos) :
    tileVisible true qpos tilePos q p = decide (p ≤ q) := by
  unfold tileVisible
  cases h : tileNeedsCausal true qpos tilePos
  · have hskip := (tileNeedsCausal_false_iff true qpos tilePos).mp h
    rcases hskip with h1 | h2 | h3
    · cases h1
    · omega
    · have hlt := tq_tileSkip_sound tilePos qpos h3 p hp q hq
      simp [Nat.le_of_lt hlt]
  · rfl

/-- Decode (`q_len = 1`) and non-causal calls skip the middle-tile mask. -/
theorem tileVisible_decode (causal : Bool) (qpos tilePos : List Nat) (q p : Nat)
    (h : causal = false ∨ qpos.length ≤ 1) :
    tileNeedsCausal causal qpos tilePos = false ∧ tileVisible causal qpos tilePos q p = true := by
  have hf : tileNeedsCausal causal qpos tilePos = false :=
    (tileNeedsCausal_false_iff causal qpos tilePos).mpr (by rcases h with h | h <;> simp [h])
  exact ⟨hf, by simp [tileVisible, hf]⟩

/-! ## Registry -/

def V09_TQ_5_stmt : Prop :=
  (∀ (b : Nat) (t : List Int) (z : Int), t.length = 2 ^ b - 1 → bucketize t z < 2 ^ b) ∧
  (∀ (t : List Int) (z z' : Int), z ≤ z' → bucketize t z ≤ bucketize t z') ∧
  (∀ (t : List Int), t.Pairwise (· ≤ ·) → ∀ (z : Int) (j : Nat) (hj : j < t.length),
    t[j] < z ↔ j < bucketize t z) ∧
  (∀ (c : Nat → Rat) (t zs : List Int), t.length = 15 → zs.length % 2 = 0 →
    lutDequant4 c (packTq4 (zs.map (bucketize t))) = zs.map (fun z => c (bucketize t z))) ∧
  (∀ (c : Nat → Rat) (t zs : List Int), t.length = 3 → zs.length % 4 = 0 →
    lutDequant2 c (packTq2 (zs.map (bucketize t))) = zs.map (fun z => c (bucketize t z))) ∧
  (∀ (c : Nat → Rat) (t zs ps : List Int), t.length = 7 → zs.length = ps.length → zs.length % 2 = 0 →
    lutDequant3Mse c (packTq3 (zs.map (bucketize t)) (ps.map qjlBit)) =
      zs.map (fun z => c (bucketize t z)) ∧
    lutDequant3Qjl (packTq3 (zs.map (bucketize t)) (ps.map qjlBit)) =
      ps.map (fun p => qjlSign (qjlBit p))) ∧
  (∀ (ps : List Int), ps.length % 8 = 0 →
    lutDequantQjl (packQjl (ps.map qjlBit)) = ps.map (fun p => qjlSign (qjlBit p)))

theorem V09_TQ_5 : V09_TQ_5_stmt :=
  ⟨bucketize_lt_pow, bucketize_mono, bucketize_sorted_iff, dequant4_bucketize, dequant2_bucketize,
   dequant3_bucketize, dequantQjl_pack⟩

def V09_TQ_6_stmt : Prop :=
  (∀ (tileSize S W : Nat), 0 < tileSize → ∀ (ts : List Nat),
    (tqRun tileSize S W ts).total = ts.sum ∧
    (tqRun tileSize S W ts).sink = min ts.sum S ∧
    (tqRun tileSize S W ts).tiles = (ts.sum - S - W) / tileSize ∧
    (tqRun tileSize S W ts).tail =
      ts.sum - (tqRun tileSize S W ts).sink - tileSize * (tqRun tileSize S W ts).tiles ∧
    (tqRun tileSize S W ts).tail < W + tileSize) ∧
  (∀ (tileSize i : Nat),
    (tileSpan tileSize i).2 - (tileSpan tileSize i).1 = tileSize ∧
    (tileSpan tileSize (i + 1)).1 = (tileSpan tileSize i).2)

theorem V09_TQ_6 : V09_TQ_6_stmt :=
  ⟨tq_flush_chunk_indep, tileSpan_props⟩

def V09_TQ_7_stmt : Prop :=
  (∀ (causal : Bool) (qpos tilePos : List Nat),
    tileNeedsCausal causal qpos tilePos = false ↔
      causal = false ∨ qpos.length ≤ 1 ∨ listMax tilePos < listMin qpos) ∧
  (∀ (tilePos qpos : List Nat), listMax tilePos < listMin qpos →
    ∀ p ∈ tilePos, ∀ q ∈ qpos, p < q) ∧
  (∀ (qpos tilePos : List Nat), 1 < qpos.length →
    ∀ q ∈ qpos, ∀ p ∈ tilePos, tileVisible true qpos tilePos q p = decide (p ≤ q)) ∧
  (∀ (causal : Bool) (qpos tilePos : List Nat) (q p : Nat),
    (causal = false ∨ qpos.length ≤ 1) →
    tileNeedsCausal causal qpos tilePos = false ∧ tileVisible causal qpos tilePos q p = true)

theorem V09_TQ_7 : V09_TQ_7_stmt :=
  ⟨tileNeedsCausal_false_iff, tq_tileSkip_sound,
   fun qpos tilePos hqlen q hq p hp => tileVisible_prefill_exact qpos tilePos hqlen q p hq hp,
   tileVisible_decode⟩

open Lux.Registry in
def registry : List Entry := [
  { id := "V09-TQ-5", decl := ``V09_TQ_5, stmt? := ``V09_TQ_5_stmt, status := .proved,
    source := "torch_core/turboquant_kv.py:59, 75, 144-175, 191, 198, 236",
    note := "bucketize (right = False) range [0, 2^b), monotonicity, sorted-index split point, \
      QJL sign bit (proj >= 0), and LUT dequantization round-trip for 4-bit, 3-bit+QJL, 2-bit \
      and 1-bit QJL layouts." },
  { id := "V09-TQ-6", decl := ``V09_TQ_6, stmt? := ``V09_TQ_6_stmt, status := .proved,
    source := "torch_core/turboquant_kv.py:320-324, 360-413",
    note := "TurboQuantLayerCache.append flush state machine: while-loop equals division \
      (flushWhile_eq), chunking independence num_tiles = max(0, T - S - W) / tile_size, \
      tail < W + tile_size, and consecutive post-sink tile spans [i*C, (i+1)*C)." },
  { id := "V09-TQ-7", decl := ``V09_TQ_7, stmt? := ``V09_TQ_7_stmt, status := .proved,
    source := "torch_core/turboquant_kv.py:478-480, 497-505, 507-564",
    note := "Middle-tile causal mask skip predicate using true tile_pos.max(): sound without \
      monotonicity (max < min implies all p < q), exact in causal prefill, bypassed in decode." }
]

end Lux.Exec.TurboQuant

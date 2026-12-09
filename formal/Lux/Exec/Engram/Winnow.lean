import Lux.Registry.Types

/-!
# Winnowing (`Lux.Exec.Engram.Winnow`)

Core only. Mirrors `winnow_hashes(hashes, stride)` (`photon_r/core/byte_engram.py:109-128`):

- `stride ≤ 1` or `len(hashes) ≤ stride`: every hash is kept (L111-112).
- Otherwise, for each window start `s = 0 … len - stride`, the minimum of `hashes[s : s + stride]`
  is found scanning left to right with `v <= min_val`, so ties go to the rightmost index (L117-124;
  the tie rule the map records under D12). The value is appended when its index differs from the
  previously appended index (L125-127).

`winnowIdx` returns the selected indices and `winnow` their values. `winnow_cover`: when the
selection runs, every window of `stride` consecutive hashes contains a selected index, which is why
a shared run of `w + stride - 1` bytes keeps a common fingerprint (`detect`, map BE-WIN-1). The
indexing callers use `stride = 4` (rf/config.py:215-216) or 2 (the benchmark scripts).
-/

namespace Lux.Exec.Engram.Winnow

/-- Rightmost minimum of `a[s : s + k]` (byte_engram.py:117-124). -/
def argminR (a : Array Nat) (s k : Nat) : Nat :=
  ((List.range' (s + 1) (k - 1)).foldl
    (fun (acc : Nat × Nat) i => if a.getD i 0 ≤ acc.2 then (i, a.getD i 0) else acc)
    (s, a.getD s 0)).1

/-- One window: append the argmin unless it is the index appended last (byte_engram.py:125-127).
The accumulator holds the selected indices in reverse. -/
def pick (a : Array Nat) (k : Nat) (acc : List Nat × Option Nat) (s : Nat) : List Nat × Option Nat :=
  let m := argminR a s k
  if acc.2 = some m then acc else (m :: acc.1, some m)

/-- Indices kept by `winnow_hashes(hs, k)`, in order. -/
def winnowIdx (hs : List Nat) (k : Nat) : List Nat :=
  if k ≤ 1 ∨ hs.length ≤ k then List.range hs.length else
    ((List.range (hs.length - k + 1)).foldl (pick hs.toArray k) ([], none)).1.reverse

/-- `winnow_hashes(hs, k)`. -/
def winnow (hs : List Nat) (k : Nat) : List Nat :=
  let a := hs.toArray
  (winnowIdx hs k).map (a.getD · 0)

/-! ## The argmin stays in its window -/

theorem argminR_mem (a : Array Nat) (s k : Nat) (hk : 0 < k) : s ≤ argminR a s k ∧ argminR a s k < s + k := by
  unfold argminR
  suffices h : ∀ (l : List Nat) (acc : Nat × Nat), (∀ i ∈ l, s ≤ i ∧ i < s + k) →
      s ≤ acc.1 ∧ acc.1 < s + k →
      s ≤ (l.foldl (fun (acc : Nat × Nat) i => if a.getD i 0 ≤ acc.2 then (i, a.getD i 0) else acc) acc).1 ∧
        (l.foldl (fun (acc : Nat × Nat) i => if a.getD i 0 ≤ acc.2 then (i, a.getD i 0) else acc) acc).1 < s + k by
    apply h
    · intro i hi; simp [List.mem_range'] at hi; omega
    · simp; omega
  intro l
  induction l with
  | nil => intro acc _ h; exact h
  | cons i is ih =>
    intro acc hl hacc
    simp only [List.foldl_cons]
    apply ih _ (fun j hj => hl j (List.mem_cons_of_mem _ hj))
    split
    · exact hl i List.mem_cons_self
    · exact hacc

/-! ## Every window's argmin is selected -/

theorem pick_inv (a : Array Nat) (k : Nat) (n : Nat) :
    let st := (List.range n).foldl (pick a k) ([], none)
    (∀ s < n, argminR a s k ∈ st.1) ∧ ∀ m, st.2 = some m → m ∈ st.1 := by
  induction n with
  | zero => simp
  | succ n ih =>
    simp only [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    obtain ⟨h1, h2⟩ := ih
    generalize (List.range n).foldl (pick a k) ([], none) = st at h1 h2
    dsimp only [pick]
    split
    · rename_i heq
      refine ⟨fun s hs => ?_, h2⟩
      rcases Nat.lt_succ_iff_lt_or_eq.mp hs with hs | rfl
      · exact h1 s hs
      · exact h2 _ heq
    · refine ⟨fun s hs => ?_, fun m hm => ?_⟩
      · rcases Nat.lt_succ_iff_lt_or_eq.mp hs with hs | rfl
        · exact List.mem_cons_of_mem _ (h1 s hs)
        · exact List.mem_cons_self
      · simp only [Option.some.injEq] at hm; subst hm; exact List.mem_cons_self

/-- Every window of `k ≥ 1` consecutive hashes contains a selected index. -/
theorem winnow_cover (hs : List Nat) (k s : Nat) (hk : 0 < k) (hs' : s + k ≤ hs.length) :
    ∃ i ∈ winnowIdx hs k, s ≤ i ∧ i < s + k := by
  unfold winnowIdx
  split
  · exact ⟨s, List.mem_range.mpr (by omega), Nat.le_refl s, by omega⟩
  · refine ⟨argminR hs.toArray s k, ?_, argminR_mem _ s k hk⟩
    rw [List.mem_reverse]
    exact (pick_inv hs.toArray k _).1 s (by omega)

/-- The value form: every full window's minimum value is in `winnow hs k`. -/
theorem winnow_min_mem (hs : List Nat) (k s : Nat) (hk : 1 < k) (hn : k < hs.length)
    (hs' : s + k ≤ hs.length) : hs.toArray.getD (argminR hs.toArray s k) 0 ∈ winnow hs k := by
  unfold winnow winnowIdx
  rw [ite_eq_right (by omega)]
  apply List.mem_map_of_mem
  rw [List.mem_reverse]
  exact (pick_inv hs.toArray k _).1 s (by omega)

/-! ## Vectors (kernel-checked) -/

/-- Ties go right: on `[1, 1, 1]` with stride 2 both windows pick their right end (indices 1, 2);
the leftmost rule would give 0, 1. -/
theorem tv_ties : winnowIdx [1, 1, 1] 2 = [1, 2] ∧ winnowIdx [3, 1, 1, 2] 2 = [1, 2] := by decide
theorem tv_short : winnow [5, 4, 3] 3 = [5, 4, 3] ∧ winnow [5, 4, 3] 1 = [5, 4, 3] := by decide
theorem tv_classic : winnow [77, 74, 42, 17, 98, 50, 17, 98, 8, 88, 67, 39, 77, 74, 42, 17, 98] 4 =
    [17, 17, 8, 39, 17] := by decide

/-! ## Registry -/

def BE_WIN_1_stmt : Prop :=
  ∀ (hs : List Nat) (k s : Nat), 0 < k → s + k ≤ hs.length → ∃ i ∈ winnowIdx hs k, s ≤ i ∧ i < s + k

theorem BE_WIN_1 : BE_WIN_1_stmt := winnow_cover

theorem BE_WIN_1_nonvacuous : ∃ (_hs : List Nat) (k s : Nat), 0 < k ∧ s + k ≤ _hs.length :=
  ⟨[1, 2, 3], 2, 0, by decide, by decide⟩

open Lux.Registry in
def registry : List Entry := [
  { id := "BE-WIN-1", decl := ``BE_WIN_1, stmt? := ``BE_WIN_1_stmt,
    nonvacuous? := ``BE_WIN_1_nonvacuous, status := .proved,
    source := "core/byte_engram.py:109-128, 181-190, 256; retrofit/config.py:215-216",
    note := "winnowIdx is winnow_hashes on indices (rightmost minimum, consecutive duplicates dropped, \
      everything kept when stride <= 1 or len <= stride). winnow_cover: every window of k >= 1 \
      consecutive hashes holds a selected index; winnow_min_mem: each full window's minimum value is \
      kept, so a shared run of w + stride - 1 bytes (11 and 19 for w = 8, 16, stride 4) keeps a \
      common fingerprint." }
]

end Lux.Exec.Engram.Winnow

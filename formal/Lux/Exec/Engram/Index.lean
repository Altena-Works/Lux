import Lux.Exec.Engram.Hash
import Lux.Exec.Engram.Winnow
import Lux.Exec.Engram.Tokens

/-!
# Byte-Engram index (`Lux.Exec.Engram.Index`)

Core only. Mirrors `ByteEngramIndex` (`photon_r/core/byte_engram.py:144-229`):

- `__init__` (L147-165): window sizes (default `(8, 16)`; the runtime passes `(8, 16)` with stride
  4, rf/config.py:215-216), winnow stride, the fixed base (D3) and `max_df_fraction = 0.25`.
- `add_block(bid, raw)` (L192-213): the fp40 of every (winnowed) rolling hash, of
  `H(0x01 ‖ lower(tok))` for every word token that is not a stopword, and of `H(ident)` for every
  def-site identifier of length ≥ 4 that is not a stopword, go into `_postings[fp]`; the def-site
  ones also into `_def_postings[fp]`; `_num_blocks = max(_num_blocks, bid + 1)`. `_block_bytes`
  (only read by the 2-hop expansion) is not modelled.
- `seal()` (L215-229): `df_cap = max(2, ceil(N · 0.25))`; an fp with more than `df_cap` blocks is
  dropped when `N ≥ 16`; the rest is packed as `(fp << 24) | bid` and sorted ascending.

`Index` keeps the postings as an append-only list of `(fp, bid)` pairs; `canon` sorts and removes
duplicates, which gives Python's sets (`_postings[fp]` = the bids paired with `fp` in `canon`).
`ceil(N · 0.25) = (N + 3) / 4` (the float product is exact). `seal` packs with `Hash.pack`, so
`.fixed` rejects a block id `≥ 2^24` and `.python` reproduces Python's aliasing (D2).
-/

namespace Lux.Exec.Engram.Index

open Lux.Contract.Divergence (Fixes DivId fixed python)
open Hash (fp40 polyHashN rolling packRaw pack)
open Winnow (winnow)
open Tokens (wordTokens defSites lowerBytes isStop)

structure Config where
  windowSizes : List Nat := [8, 16]
  winnowStride : Nat := 1
  deriving Repr

structure Index where
  cfg : Config := {}
  /-- `(fp, bid)` for `_postings`, in insertion order, possibly repeated. -/
  pairs : List (Nat × Nat) := []
  /-- `(fp, bid)` for `_def_postings`. -/
  defPairs : List (Nat × Nat) := []
  numBlocks : Nat := 0
  deriving Repr

/-- `_extract_fp40s(raw, apply_winnow=True)` (byte_engram.py:181-190). -/
def windowFps (cfg : Config) (raw : List UInt8) : List Nat :=
  cfg.windowSizes.flatMap fun w => (winnow (rolling w raw) cfg.winnowStride).map fp40

/-- Word-token fingerprints `fp40(H(0x01 ‖ lower(tok)))` (byte_engram.py:198-202). -/
def wordFps (raw : List UInt8) : List Nat :=
  (wordTokens raw).filterMap fun (_, t) =>
    let l := lowerBytes t
    if isStop l then none else some (fp40 (polyHashN (1 :: l)))

/-- Def-site fingerprints `fp40(H(ident))` (byte_engram.py:205-211). -/
def defFps (raw : List UInt8) : List Nat :=
  (defSites raw).filterMap fun t =>
    if 4 ≤ t.length && !isStop (lowerBytes t) then some (fp40 (polyHashN t)) else none

/-- `add_block(bid, raw)` (byte_engram.py:192-213). -/
def addBlock (idx : Index) (bid : Nat) (raw : List UInt8) : Index :=
  let d := defFps raw
  { idx with
    pairs := idx.pairs ++ (windowFps idx.cfg raw ++ wordFps raw ++ d).map (·, bid)
    defPairs := idx.defPairs ++ d.map (·, bid)
    numBlocks := max idx.numBlocks (bid + 1) }

/-! ## Canonical postings -/

/-- Lexicographic order on `(fp, bid)`. -/
def lexLe (a b : Nat × Nat) : Bool := a.1 < b.1 || (a.1 == b.1 && a.2 ≤ b.2)

/-- Drops adjacent repeats (a `foldr`: recursion would compile to a partial `_unsafe_rec`). -/
def dedupAdj (l : List (Nat × Nat)) : List (Nat × Nat) :=
  l.foldr (fun a r => match r with
    | b :: _ => if a = b then r else a :: r
    | [] => [a]) []

/-- The postings as a sorted set of `(fp, bid)`. -/
def canon (pairs : List (Nat × Nat)) : List (Nat × Nat) := dedupAdj (pairs.mergeSort lexLe)

/-- `len(_postings[fp])` in a canonical list. -/
def dfIn (c : List (Nat × Nat)) (fp : Nat) : Nat := (c.filter (·.1 == fp)).length

def df (idx : Index) (fp : Nat) : Nat := dfIn (canon idx.pairs) fp

/-- `max(2, ceil(N · 0.25))`. -/
def dfCap (n : Nat) : Nat := max 2 ((n + 3) / 4)

/-- Stop-gram pruning: `N ≥ 16 and len(blocks) > df_cap` (byte_engram.py:221). -/
def prunedIn (c : List (Nat × Nat)) (n fp : Nat) : Bool := 16 ≤ n && dfCap n < dfIn c fp

def pruned (idx : Index) (fp : Nat) : Bool := prunedIn (canon idx.pairs) idx.numBlocks fp

/-- The `(fp, bid)` pairs `seal` packs. -/
def keptIn (c : List (Nat × Nat)) (n : Nat) : List (Nat × Nat) := c.filter fun e => !prunedIn c n e.1

def kept (idx : Index) : List (Nat × Nat) := keptIn (canon idx.pairs) idx.numBlocks

def u64Le (a b : UInt64) : Bool := a.toNat ≤ b.toNat

/-- `seal()` (byte_engram.py:215-229; `seal` alone is a Lean keyword). `none` when a packing fails
(`.fixed`: a bid `≥ 2^24`). -/
def Index.seal (fixes : Fixes) (idx : Index) : Option (List UInt64) :=
  let k := kept idx
  if k.all fun e => (pack fixes e.1 e.2).isSome then
    some ((k.map fun e => packRaw e.1 e.2).mergeSort u64Le)
  else none

/-- Every fingerprint fits in 40 bits (true of everything `addBlock` inserts). -/
def Index.WF (idx : Index) : Prop := ∀ e ∈ idx.pairs, e.1 < 2 ^ 40

/-! ## `addBlock` only adds -/

theorem addBlock_mono (idx : Index) (bid : Nat) (raw : List UInt8) :
    idx.pairs <+: (addBlock idx bid raw).pairs ∧ idx.defPairs <+: (addBlock idx bid raw).defPairs ∧
      idx.numBlocks ≤ (addBlock idx bid raw).numBlocks ∧ bid < (addBlock idx bid raw).numBlocks :=
  ⟨List.prefix_append _ _, List.prefix_append _ _, Nat.le_max_left _ _,
    Nat.lt_of_lt_of_le (Nat.lt_succ_self bid) (Nat.le_max_right _ _)⟩

/-- `_postings[fp] ⊆` the postings after `add_block`, and the new block is in the postings of each
of its fingerprints. -/
theorem addBlock_postings (idx : Index) (bid : Nat) (raw : List UInt8) :
    (∀ e ∈ idx.pairs, e ∈ (addBlock idx bid raw).pairs) ∧
      ∀ fp ∈ windowFps idx.cfg raw ++ wordFps raw ++ defFps raw, (fp, bid) ∈ (addBlock idx bid raw).pairs := by
  refine ⟨fun e he => List.mem_append_left _ he, fun fp hfp => ?_⟩
  exact List.mem_append_right _ (List.mem_map.mpr ⟨fp, hfp, rfl⟩)

theorem windowFps_lt (cfg : Config) (raw : List UInt8) : ∀ fp ∈ windowFps cfg raw, fp < 2 ^ 40 := by
  intro fp h
  simp only [windowFps, List.mem_flatMap, List.mem_map] at h
  obtain ⟨_, _, _, _, rfl⟩ := h
  exact Hash.fp40_lt _

theorem wordFps_lt (raw : List UInt8) : ∀ fp ∈ wordFps raw, fp < 2 ^ 40 := by
  intro fp h
  simp only [wordFps, List.mem_filterMap] at h
  obtain ⟨_, _, h⟩ := h
  split at h
  · cases h
  · cases h; exact Hash.fp40_lt _

theorem defFps_lt (raw : List UInt8) : ∀ fp ∈ defFps raw, fp < 2 ^ 40 := by
  intro fp h
  simp only [defFps, List.mem_filterMap] at h
  obtain ⟨_, _, h⟩ := h
  split at h
  · cases h; exact Hash.fp40_lt _
  · cases h

theorem empty_wf : ({} : Index).WF := fun _ h => nomatch h

theorem addBlock_wf (idx : Index) (bid : Nat) (raw : List UInt8) (h : idx.WF) :
    (addBlock idx bid raw).WF := by
  intro e he
  simp only [addBlock, List.mem_append, List.mem_map] at he
  rcases he with he | ⟨fp, hfp, rfl⟩
  · exact h e he
  · rcases hfp with (hfp | hfp) | hfp
    · exact windowFps_lt _ _ fp hfp
    · exact wordFps_lt _ fp hfp
    · exact defFps_lt _ fp hfp

/-! ## `canon` is a sorted set of the pairs -/

theorem dedupAdj_cons (a : Nat × Nat) (l : List (Nat × Nat)) :
    dedupAdj (a :: l) = match dedupAdj l with
      | b :: _ => if a = b then dedupAdj l else a :: dedupAdj l
      | [] => [a] := rfl

theorem dedupAdj_sublist : ∀ l : List (Nat × Nat), (dedupAdj l).Sublist l
  | [] => List.Sublist.slnil
  | a :: l => by
    rw [dedupAdj_cons]
    have ih := dedupAdj_sublist l
    split
    · split
      · exact ih.cons a
      · rename_i heq _; rw [heq] at ih ⊢; exact ih.cons_cons a
    · exact List.Sublist.cons_cons a (List.nil_sublist l)

/-- The first element survives. -/
theorem dedupAdj_head (a : Nat × Nat) (l : List (Nat × Nat)) : (dedupAdj (a :: l)).head? = some a := by
  rw [dedupAdj_cons]
  split
  · split
    · rename_i heq h; rw [heq, h]; rfl
    · rfl
  · rfl

theorem lexLe_antisymm (a b : Nat × Nat) (h1 : lexLe a b = true) (h2 : lexLe b a = true) : a = b := by
  obtain ⟨a1, a2⟩ := a; obtain ⟨b1, b2⟩ := b
  simp only [lexLe, Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq] at h1 h2
  simp only [Prod.mk.injEq]; omega

theorem dedupAdj_nodup : ∀ l : List (Nat × Nat), l.Pairwise (fun a b => lexLe a b = true) →
    (dedupAdj l).Nodup
  | [], _ => List.nodup_nil
  | a :: l, h => by
    have ih := dedupAdj_nodup l (List.pairwise_cons.mp h).2
    rw [dedupAdj_cons]
    split
    · rename_i b r heq
      split
      · exact heq ▸ ih
      · rename_i hab
        refine List.nodup_cons.mpr ⟨fun hm => ?_, ih⟩
        -- `b` heads `dedupAdj l`, so `l = b :: l'` and every element of `l` is `≥ b`.
        cases l with
        | nil => simp [dedupAdj] at heq
        | cons c l' =>
          have hc := dedupAdj_head c l'
          rw [heq] at hc; simp only [List.head?_cons, Option.some.injEq] at hc; subst hc
          have hm' := (dedupAdj_sublist (b :: l')).subset hm
          have hab' := (List.pairwise_cons.mp h).1 b List.mem_cons_self
          rcases List.mem_cons.mp hm' with he | hl
          · exact hab he
          · have hba := (List.pairwise_cons.mp (List.pairwise_cons.mp h).2).1 a hl
            exact hab (lexLe_antisymm a b hab' hba)
    · exact List.nodup_cons.mpr ⟨List.not_mem_nil, List.nodup_nil⟩

theorem lexLe_trans (a b c : Nat × Nat) (h1 : lexLe a b = true) (h2 : lexLe b c = true) :
    lexLe a c = true := by
  simp only [lexLe, Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq] at *; omega

theorem lexLe_total (a b : Nat × Nat) : (lexLe a b || lexLe b a) = true := by
  simp only [lexLe, Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true, beq_iff_eq]; omega

theorem canon_nodup (pairs : List (Nat × Nat)) : (canon pairs).Nodup :=
  dedupAdj_nodup _ (List.pairwise_mergeSort lexLe_trans lexLe_total pairs)

theorem mem_canon {pairs : List (Nat × Nat)} {e : Nat × Nat} (h : e ∈ canon pairs) : e ∈ pairs :=
  (List.mergeSort_perm pairs lexLe).mem_iff.mp ((dedupAdj_sublist _).subset h)

/-! ## `seal` is sorted and counts `df` -/

theorem u64Le_trans (a b c : UInt64) (h1 : u64Le a b = true) (h2 : u64Le b c = true) : u64Le a c = true := by
  simp only [u64Le, decide_eq_true_eq] at *; omega

theorem u64Le_total (a b : UInt64) : (u64Le a b || u64Le b a) = true := by
  simp only [u64Le, Bool.or_eq_true, decide_eq_true_eq]; omega

theorem seal_some {fixes : Fixes} {idx : Index} {arr : List UInt64} (h : idx.seal fixes = some arr) :
    (∀ e ∈ kept idx, (pack fixes e.1 e.2).isSome) ∧
      arr = ((kept idx).map fun e => packRaw e.1 e.2).mergeSort u64Le := by
  simp only [Index.seal] at h
  split at h
  · rename_i hall; cases h; exact ⟨fun e he => List.all_eq_true.mp hall e he, rfl⟩
  · cases h

theorem pack_fixed_isSome {fp bid : Nat} (h : (pack fixed fp bid).isSome) : bid < 2 ^ 24 := by
  rw [Hash.pack_fixed] at h; split at h
  · assumption
  · cases h

theorem kept_wf {idx : Index} (hwf : idx.WF) : ∀ e ∈ kept idx, e.1 < 2 ^ 40 :=
  fun e he => hwf e (mem_canon (List.mem_filter.mp he).1)

/-- The sealed array is sorted, and strictly increasing for `.fixed` on a well-formed index. -/
theorem kept_nodup (idx : Index) : (kept idx).Nodup :=
  (canon_nodup idx.pairs).sublist List.filter_sublist

/-- Distinct in-range pairs pack to distinct words. -/
theorem packed_nodup (idx : Index) (hwf : idx.WF) (hb : ∀ e ∈ kept idx, e.2 < 2 ^ 24) :
    ((kept idx).map fun e => packRaw e.1 e.2).Nodup := by
  apply List.pairwise_map.mpr
  refine (kept_nodup idx).imp_of_mem fun {x y} hx hy hxy heq => hxy ?_
  have h1 := Hash.unpack_pack (kept_wf hwf x hx) (hb x hx)
  have h2 := Hash.unpack_pack (kept_wf hwf y hy) (hb y hy)
  rw [heq, h2] at h1
  obtain ⟨x1, x2⟩ := x; obtain ⟨y1, y2⟩ := y
  simp only [Prod.mk.injEq] at h1 ⊢; exact ⟨h1.1.symm, h1.2.symm⟩

theorem pairwise_lt (l : List UInt64) (hle : l.Pairwise (fun a b => a.toNat ≤ b.toNat)) (hnd : l.Nodup) :
    l.Pairwise (fun a b => a.toNat < b.toNat) :=
  (hle.and hnd).imp fun h => Nat.lt_of_le_of_ne h.1 fun heq => h.2 (UInt64.toNat_inj.mp heq)

/-- The sealed array is sorted, and strictly increasing for `.fixed` on a well-formed index. -/
theorem seal_sorted (fixes : Fixes) (idx : Index) (arr : List UInt64) (h : idx.seal fixes = some arr) :
    arr.Pairwise (fun a b => a.toNat ≤ b.toNat) ∧
      (fixes = fixed → idx.WF → arr.Pairwise (fun a b => a.toNat < b.toNat)) := by
  obtain ⟨hall, rfl⟩ := seal_some h
  have hle : (((kept idx).map fun e => packRaw e.1 e.2).mergeSort u64Le).Pairwise
      (fun a b => a.toNat ≤ b.toNat) :=
    (List.pairwise_mergeSort u64Le_trans u64Le_total _).imp fun hab => by
      simp only [u64Le, decide_eq_true_eq] at hab; exact hab
  refine ⟨hle, fun hfix hwf => pairwise_lt _ hle ?_⟩
  have hb : ∀ e ∈ kept idx, e.2 < 2 ^ 24 := fun e he => by
    have := hall e he; rw [hfix] at this; exact pack_fixed_isSome this
  exact (List.mergeSort_perm _ u64Le).nodup_iff.mpr (packed_nodup idx hwf hb)

/-- The query's `df = i1 - i0` (the entries in `[fp << 24, fp << 24 | 0xFFFFFF]`) is the number of
blocks of `fp`, or 0 when `fp` was pruned. -/
theorem df_eq (idx : Index) (arr : List UInt64) (h : idx.seal fixed = some arr) (hwf : idx.WF)
    (fp : Nat) :
    (arr.filter fun v => v.toNat / 2 ^ 24 == fp).length = if pruned idx fp then 0 else df idx fp := by
  obtain ⟨hall, rfl⟩ := seal_some h
  rw [((List.mergeSort_perm _ u64Le).filter _).length_eq, List.filter_map, List.length_map]
  have hk : ((kept idx).filter ((fun v : UInt64 => v.toNat / 2 ^ 24 == fp) ∘ fun e => packRaw e.1 e.2)) =
      (kept idx).filter fun e => e.1 == fp := by
    apply List.filter_congr
    intro e he
    simp only [Function.comp_apply, Hash.packRaw_toNat (kept_wf hwf e he) (pack_fixed_isSome (hall e he))]
    have : (e.1 * 2 ^ 24 + e.2) / 2 ^ 24 = e.1 := by
      have := pack_fixed_isSome (hall e he); omega
    rw [this]
  rw [hk]
  unfold kept keptIn pruned df dfIn
  rw [List.filter_filter]
  split
  · rename_i hp
    rw [List.filter_eq_nil_iff.mpr]
    · rfl
    intro e _
    simp only [Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq, not_and]
    intro he; rw [he]; simpa using hp
  · rename_i hp
    congr 1
    apply List.filter_congr
    intro e _
    by_cases he : e.1 = fp
    · simp [he, hp]
    · simp [he]

/-! ## Vectors -/

theorem tv_dfCap : dfCap 0 = 2 ∧ dfCap 16 = 4 ∧ dfCap 17 = 5 ∧ dfCap 100 = 25 := by decide

/-! ## Registry -/

def BE_IDX_1_stmt : Prop :=
  ∀ (idx : Index) (bid : Nat) (raw : List UInt8),
    (idx.pairs <+: (addBlock idx bid raw).pairs ∧ idx.defPairs <+: (addBlock idx bid raw).defPairs ∧
      idx.numBlocks ≤ (addBlock idx bid raw).numBlocks ∧ bid < (addBlock idx bid raw).numBlocks) ∧
    (∀ fp ∈ windowFps idx.cfg raw ++ wordFps raw ++ defFps raw, (fp, bid) ∈ (addBlock idx bid raw).pairs) ∧
    (idx.WF → (addBlock idx bid raw).WF)

theorem BE_IDX_1 : BE_IDX_1_stmt := fun idx bid raw =>
  ⟨addBlock_mono idx bid raw, (addBlock_postings idx bid raw).2, addBlock_wf idx bid raw⟩

def BE_IDX_2_stmt : Prop :=
  (∀ (fixes : Fixes) (idx : Index) (arr : List UInt64), idx.seal fixes = some arr →
    arr.Pairwise (fun a b => a.toNat ≤ b.toNat)) ∧
  (∀ (idx : Index) (arr : List UInt64), idx.seal fixed = some arr → idx.WF →
    arr.Pairwise (fun a b => a.toNat < b.toNat)) ∧
  ∀ (idx : Index) (arr : List UInt64), idx.seal fixed = some arr → idx.WF → ∀ fp : Nat,
    (arr.filter fun v => v.toNat / 2 ^ 24 == fp).length = if pruned idx fp then 0 else df idx fp

theorem BE_IDX_2 : BE_IDX_2_stmt :=
  ⟨fun fixes idx arr h => (seal_sorted fixes idx arr h).1,
    fun idx arr h hwf => (seal_sorted fixed idx arr h).2 rfl hwf,
    fun idx arr h hwf fp => df_eq idx arr h hwf fp⟩

/-- One posting `(1, 5)`: seals to `[1 << 24 | 5]` in both variants. -/
def oneIdx : Index := { pairs := [(1, 5)], numBlocks := 6 }

theorem oneIdx_seal (fixes : Fixes) : oneIdx.seal fixes = some [packRaw 1 5] := by
  have hk : kept oneIdx = [(1, 5)] := by
    simp [kept, keptIn, oneIdx, canon, dedupAdj, prunedIn]
  simp only [Index.seal, hk, List.all_cons, List.all_nil, List.map_cons, List.map_nil,
    List.mergeSort_singleton]
  have h5 : 5 < (if fixes .sealBidRange then 2 ^ 24 else 2 ^ 64) := by split <;> decide
  simp [pack, h5]

theorem oneIdx_wf : oneIdx.WF := by
  intro e he; simp [oneIdx] at he; subst he; decide

theorem BE_IDX_2_nonvacuous :
    (∃ (_fixes : Fixes) (idx : Index) (arr : List UInt64), idx.seal _fixes = some arr) ∧
    (∃ (idx : Index) (arr : List UInt64), idx.seal fixed = some arr ∧ idx.WF) ∧
    (∃ (idx : Index) (arr : List UInt64), idx.seal fixed = some arr ∧ idx.WF) :=
  ⟨⟨python, oneIdx, _, oneIdx_seal python⟩, ⟨oneIdx, _, oneIdx_seal fixed, oneIdx_wf⟩,
    ⟨oneIdx, _, oneIdx_seal fixed, oneIdx_wf⟩⟩

open Lux.Registry in
def registry : List Entry := [
  { id := "BE-IDX-1", decl := ``addBlock, status := .exec,
    source := "core/byte_engram.py:147-213",
    note := "Index = config + append-only (fp, bid) pairs for _postings / _def_postings + num_blocks; \
      _block_bytes (2-hop only) is not modelled. Compared with Python postings as sorted sets." },
  { id := "BE-IDX-1", role := "prove", decl := ``BE_IDX_1, stmt? := ``BE_IDX_1_stmt,
    status := .proved, source := "core/byte_engram.py:192-213",
    note := "addBlock_mono: pairs / defPairs only grow (prefix), num_blocks grows past bid; every \
      fingerprint of the block is posted with bid; fingerprints stay below 2^40 (Index.WF)." },
  { id := "BE-IDX-2", decl := ``BE_IDX_2, stmt? := ``BE_IDX_2_stmt,
    nonvacuous? := ``BE_IDX_2_nonvacuous, status := .proved,
    source := "core/byte_engram.py:167-179, 215-229",
    note := "seal: canonical (sorted, deduplicated) postings, df_cap = max(2, (N + 3) / 4) pruning only \
      when N >= 16, Hash.pack, ascending sort. seal_sorted (any Fixes; strictly increasing for .fixed \
      on a WF index) and df_eq (the searchsorted range count equals the block count, 0 if pruned)." }
]

end Lux.Exec.Engram.Index

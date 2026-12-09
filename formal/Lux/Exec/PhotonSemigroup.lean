import Lux.Exec.UpperBound

/-!
# PhotonSemigroup paged KV: routing, dispatch, double counting and slots (`Lux.Exec.PhotonSemigroup`)

Core only (no Mathlib, Aeneas or `Lux.Rust`). The discrete half of
`torch_core/photon_semigroup_kv.py` (v0.9), per batch row and KV head; scores are inputs. The
parent groups, the stage-1 expansion and the causal predicates come from `Lux.Exec.UpperBound`
(the Python module imports `upper_bound_kv` the same way).

- `validate` (V09-SG-9): the constructor guards on `bg_mode`, `drop_raw_backing` and the codec.
- `route` (V09-SG-6): `select_topk_blocks_hierarchical`; `route_sound` (V09-SG-7); `route_dup`
  (V09-SG-8).
- `dispatch` (V09-SG-9): pure merged / sparse / dense, with the error classes.
- `contributions`, `zero_double_counting` (V09-SG-10): each leaf is attended through exactly one
  source.
- `psSegs` (V09-SG-11): the segments `causalMask` sees; soundness is `UpperBound.causal_sound`.
- `slotsPerBlock`, `bgMass` (V09-SG-12).

The ℝ statements (V09-SG-13..16) and the non-claim V09-SG-17 are outside `Exec`.
-/

namespace Lux.Exec.PhotonSemigroup

open Lux.Contract.Divergence (Fixes DivId)
open Lux.Exec.Select (topk descBy descBy_sw topk_nodup topk_lt topk_length)
open Lux.Exec.UpperBound (Err parentGroups numParents parentGroups_cover parentGroups_length nParSel
  stage1 stage1_lt stage1_nodup valid_ge Seg SegKind causalMask causal_sound segVisible listMin tiles)

/-! ## Configuration (V09-SG-9 constructor guards) -/

inductive BgMode
  | none | jensen | cumulant
  deriving DecidableEq, Repr

/-- The routing knobs of the cache (defaults `G = 16`, `parent_beam = 256`,
`hier_min_blocks = 8192`, hierarchical routing on). -/
structure Cfg where
  G : Nat := 16
  beam : Nat := 256
  hierMin : Nat := 8192
  useHier : Bool := true
  dropRaw : Bool := false
  bg : BgMode := .cumulant
  deriving Repr

/-- `__init__` (L260-265): `bg_mode` must be one of the three modes, `drop_raw_backing` needs a
background, and a codec must be bf16 (`codecBf16` is `codec is None or codec.dtype == bf16`). -/
def validate (bg : String) (dropRaw codecBf16 : Bool) : Except Err BgMode :=
  let mode := if bg = "none" then some BgMode.none else if bg = "jensen" then some .jensen
    else if bg = "cumulant" then some .cumulant else none
  match mode with
  | none => .error .valueError
  | some m =>
    if dropRaw = true ∧ m = .none then .error .valueError
    else if codecBf16 = false then .error .valueError
    else .ok m

/-! ## Routing (V09-SG-6, V09-SG-7, V09-SG-8) -/

/-- `select_topk_blocks_hierarchical` (L473-528) for one head (`ps` / `ls`: parent and leaf
scores). `k_eff ≤ 0` returns no block, `k_eff ≥ n_b` every block; stage 1 runs iff hierarchical
routing is on, `force_flat` is off, `n_b > hier_min_blocks`, parents exist (`n_b ≥ 2G`) and
`#parents > parent_beam`; otherwise a flat top-k. Fixed: `parent_beam < 2`
(`v09ParentBeamDup`) and `top_k_blocks < 0` (`v09TopKInvalid`) are typed errors. -/
def route (fixes : Fixes) (c : Cfg) (forceFlat : Bool) (nb : Nat) (topK : Int)
    (ps ls : Nat → Rat) : Except Err (List Nat) :=
  if fixes .v09ParentBeamDup = true ∧ c.beam < 2 then .error .parentBeam
  else if fixes .v09TopKInvalid = true ∧ topK < 0 then .error .topKInvalid
  else
    let kEff : Int := min topK nb
    if kEff ≤ 0 then .ok []
    else if (nb : Int) ≤ kEff then .ok (List.range nb)
    else if c.useHier = true ∧ forceFlat = false ∧ c.hierMin < nb ∧ 2 * c.G ≤ nb ∧
        c.beam < numParents nb c.G then
      .ok (stage1 nb c.G kEff.toNat
        (topk (descBy ps) (numParents nb c.G) (nParSel c.G c.beam (numParents nb c.G) kEff.toNat)) ls)
    else .ok (topk (descBy ls) nb kEff.toNat)

/-- V09-SG-7: every routed id is a block `< n_b` and no block repeats, once `parent_beam ≥ 2`
(which the fixed branch enforces). -/
theorem route_sound (fixes : Fixes) (c : Cfg) (forceFlat : Bool) (nb : Nat) (topK : Int)
    (ps ls : Nat → Rat) (ids : List Nat) (hG : 0 < c.G)
    (hb : fixes .v09ParentBeamDup = true ∨ 2 ≤ c.beam)
    (h : route fixes c forceFlat nb topK ps ls = .ok ids) : (∀ x ∈ ids, x < nb) ∧ ids.Nodup := by
  unfold route at h; dsimp only at h
  split at h; · cases h
  next hbeam =>
  have hb2 : 2 ≤ c.beam := by
    rcases hb with hb | hb
    · exact Nat.le_of_not_lt fun hl => hbeam ⟨hb, hl⟩
    · exact hb
  split at h; · cases h
  split at h
  · cases h; exact ⟨by simp, List.nodup_nil⟩
  split at h
  · cases h; exact ⟨fun x hx => List.mem_range.mp hx, List.nodup_range⟩
  split at h
  · next hk1 hk2 hst =>
    cases h
    have hk : (min topK (nb : Int)).toNat < nb := by omega
    have hpar := topk_length (descBy ps) (descBy_sw ps) (numParents nb c.G)
      (nParSel c.G c.beam (numParents nb c.G) (min topK (nb : Int)).toNat)
    refine ⟨stage1_lt _ _ _ _ _ (by omega), (stage1_nodup _ _ _ _ _
      (topk_nodup _ (descBy_sw ps) _ _) (valid_ge nb c.G _ c.beam _ hG (by omega) hk hb2
        (topk_nodup _ (descBy_sw ps) _ _) (fun p hp => topk_lt _ (descBy_sw ps) _ _ _ hp)
        (by rw [hpar]; unfold nParSel; omega))).1⟩
  · cases h
    exact ⟨fun x hx => topk_lt _ (descBy_sw ls) _ _ _ hx, topk_nodup _ (descBy_sw ls) _ _⟩

/-- The R0-A CPU counterexample of V09-SG-8: `block_size = 1`, 33 blocks, `G = 16`,
`parent_beam = 1`, `hier_min_blocks = 0`, block 32 (the remainder parent 2) dominates,
`top_k_blocks = 2`. -/
theorem route_dup :
    route Lux.Contract.Divergence.python { beam := 1, hierMin := 0 } false 33 2
      (fun p => if p = 2 then 1 else 0) (fun i => if i = 32 then 1 else 0) = .ok [32, 32] := by
  decide +kernel

theorem route_dup_fixed :
    route Lux.Contract.Divergence.fixed { beam := 1, hierMin := 0 } false 33 2
      (fun p => if p = 2 then 1 else 0) (fun i => if i = 32 then 1 else 0) = .error .parentBeam := by
  decide +kernel

/-! ## Dispatch (V09-SG-9) -/

/-- The cold-context branch of `attention_forward`. -/
inductive Branch
  /-- every leaf through its summary slots (L710-716) -/
  | pureMerged
  /-- the selected leaves raw, the rest through summaries when `bg_mode ≠ none` (L717-756) -/
  | sparse (sel : List Nat)
  /-- every leaf raw, tiled (L757-788) -/
  | dense
  deriving DecidableEq, Repr

/-- `attention_forward` (L536-801) up to the cold-context branch, for one head; `none` when
`q_len = 0`. Pure merged iff `drop_raw_backing ∨ top_k_blocks = 0`, and it needs
`bg_mode ≠ none` (`ValueError`); sparse iff `top_k_blocks < n_b`; dense otherwise. An empty
selection raises `IndexError` in `_accum`; `rel_bias_fn` with `bsz ≠ 1` on the sparse gather
raises `ValueError`. Sink and tail are always raw. -/
def dispatch (fixes : Fixes) (c : Cfg) (nb hq hkv qLen bsz : Nat) (relBias : Bool)
    (topK : Option Int) (ps ls : Nat → Rat) : Except Err (Option Branch) :=
  if qLen = 0 then .ok none
  else if hq % hkv ≠ 0 then .error .valueError
  else if nb = 0 then .ok (some .dense)
  else if c.dropRaw = true ∨ topK = some 0 then
    if c.bg = .none then .error .valueError else .ok (some .pureMerged)
  else match topK with
    | some k =>
      if k < nb then
        match route fixes c false nb k ps ls with
        | .error e => .error e
        | .ok sel =>
          if relBias = true ∧ bsz ≠ 1 then .error .valueError
          else if sel = [] then .error .indexError
          else .ok (some (.sparse sel))
      else .ok (some .dense)
    | none => .ok (some .dense)

/-! ## Zero double counting (V09-SG-10) -/

/-- How a leaf reaches the attention. -/
inductive Src
  | raw | summary
  deriving DecidableEq, Repr

/-- The `(leaf, source)` contributions of the cold context. Parents are never attended. -/
def contributions (br : Branch) (bg : BgMode) (nb : Nat) : List (Nat × Src) :=
  match br with
  | .pureMerged => (List.range nb).map fun b => (b, .summary)
  | .dense => (List.range nb).map fun b => (b, .raw)
  | .sparse sel => sel.map (fun b => (b, Src.raw)) ++
      (if bg = .none then [] else ((List.range nb).filter fun b => decide (b ∉ sel)).map fun b => (b, .summary))

/-- Leaf `b` is left out: sparse, no background, not selected. -/
def excluded (br : Branch) (bg : BgMode) (b : Nat) : Bool :=
  match br with
  | .sparse sel => decide (bg = .none) && decide (b ∉ sel)
  | _ => false

theorem count_map_pair (l : List Nat) (s : Src) (b : Nat) (hl : l.Nodup) :
    ((l.map fun x => (x, s)).filter fun c => c.1 == b).length = if b ∈ l then 1 else 0 := by
  rw [List.filter_map, List.length_map]
  have : (l.filter ((fun c : Nat × Src => c.1 == b) ∘ fun x => (x, s))).length = l.count b := by
    rw [List.count_eq_length_filter]; congr 1
  rw [this, hl.count]

/-- The contribution count of each leaf, for a duplicate-free selection. -/
theorem contributions_count (br : Branch) (bg : BgMode) (nb : Nat)
    (hsel : ∀ sel, br = .sparse sel → sel.Nodup) (b : Nat) (hb : b < nb) :
    ((contributions br bg nb).filter fun c => c.1 == b).length = if excluded br bg b then 0 else 1 := by
  cases br with
  | pureMerged =>
    simp only [contributions, excluded]
    rw [count_map_pair _ _ _ List.nodup_range]; simp [hb]
  | dense =>
    simp only [contributions, excluded]
    rw [count_map_pair _ _ _ List.nodup_range]; simp [hb]
  | sparse sel =>
    have hnd := hsel sel rfl
    simp only [contributions, excluded, List.filter_append, List.length_append]
    rw [count_map_pair _ _ _ hnd]
    by_cases hbg : bg = .none
    · rw [ite_eq_left hbg]; by_cases hm : b ∈ sel <;> simp [hm, hbg]
    · rw [ite_eq_right hbg, count_map_pair _ _ _ (List.nodup_range.sublist List.filter_sublist)]
      by_cases hm : b ∈ sel <;> simp [hm, hbg, hb]

/-- V09-SG-10 (`zero_double_counting`): whatever `dispatch` accepts attends each leaf `b < n_b`
exactly once (raw or through its summary), except a sparse unselected leaf without background
(never), once `parent_beam ≥ 2` or the fixed branch is in force. -/
def zero_double_counting_stmt : Prop :=
  ∀ (fixes : Fixes) (c : Cfg) (nb hq hkv qLen bsz : Nat) (relBias : Bool) (topK : Option Int)
    (ps ls : Nat → Rat) (br : Branch),
    0 < c.G → (fixes .v09ParentBeamDup = true ∨ 2 ≤ c.beam) →
    dispatch fixes c nb hq hkv qLen bsz relBias topK ps ls = .ok (some br) →
    ∀ b, b < nb →
      ((contributions br c.bg nb).filter fun x => x.1 == b).length = if excluded br c.bg b then 0 else 1

theorem zero_double_counting : zero_double_counting_stmt := by
  intro fixes c nb hq hkv qLen bsz relBias topK ps ls br hG hb h b hbn
  apply contributions_count br c.bg nb _ b hbn
  intro sel hbr
  subst hbr
  unfold dispatch at h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  split at h
  · split at h <;> cases h
  split at h
  · split at h
    · split at h
      · cases h
      · next hr =>
        split at h; · cases h
        split at h; · cases h
        cases h
        exact (route_sound fixes c false nb _ ps ls sel hG hb hr).2
    · cases h
  · cases h

theorem zero_double_counting_nonvacuous :
    ∃ (fixes : Fixes) (c : Cfg) (nb hq hkv qLen bsz : Nat) (relBias : Bool) (topK : Option Int)
      (ps ls : Nat → Rat) (br : Branch) (b : Nat),
      0 < c.G ∧ (fixes .v09ParentBeamDup = true ∨ 2 ≤ c.beam) ∧
      dispatch fixes c nb hq hkv qLen bsz relBias topK ps ls = .ok (some br) ∧ b < nb :=
  ⟨Lux.Contract.Divergence.python, {}, 4, 1, 1, 1, 1, false, some 2, fun _ => 0, fun _ => 0,
    .sparse [0, 1], 0, ⟨by decide, Or.inr (by decide), by decide +kernel, by decide⟩⟩

/-! ## Causal segments (V09-SG-11) -/

/-- `tile_blocks = max(64, 4096 // C)` (L759). -/
def tileBlocks (C : Nat) : Nat := max 64 (4096 / C)

/-- The segments one head attends, in order: the sink, then the cold context, then the tail.
`chunks` are the flush chunks of block positions (`_page_pos_chunks`), `blocks` their
concatenation. Sparse: the selected blocks raw (token mask), then the unselected leaves' summary
slots when `bg_mode ≠ none`. -/
def psSegs (C : Nat) (bg : BgMode) (sinkPos : List Nat) (chunks : List (List (List Nat)))
    (tailPos : List Nat) (br : Branch) : List Seg :=
  let blocks := chunks.flatten
  let cold : List Seg := match br with
    | .dense => chunks.flatMap (tiles (tileBlocks C))
    | .pureMerged => blocks.map fun bp => ⟨.summ, bp⟩
    | .sparse sel =>
      [⟨.tok, sel.flatMap fun b => blocks.getD b []⟩] ++
        (if bg = .none then []
         else ((List.range blocks.length).filter fun b => decide (b ∉ sel)).map fun b => ⟨.summ, blocks.getD b []⟩)
  [⟨.tok, sinkPos⟩] ++ cold ++ [⟨.tok, tailPos⟩]

/-! ## Slots (V09-SG-12) -/

/-- Two slots (background + peak) iff `dual_slot ∧ C ≥ 2` (L97). -/
def isDual (dual : Bool) (C : Nat) : Bool := dual && decide (2 ≤ C)

def slotsPerBlock (dual : Bool) (C : Nat) : Nat := if isDual dual C then 2 else 1

/-- The background mass `n_eff = max(n - 1, 1)` when dual, else `n = C` (L656). -/
def bgMass (dual : Bool) (C : Nat) : Nat := if isDual dual C then max (C - 1) 1 else C

/-- V09-SG-12: background plus peak mass is `C`, and the attended summary slots of `n_b` leaves
number `n_b · slots` (one entry per leaf in `contributions .pureMerged`). -/
theorem slots_spec (dual : Bool) (C nb : Nat) :
    bgMass dual C + (if isDual dual C then 1 else 0) = C ∧
      (((contributions .pureMerged .jensen nb).map fun _ => slotsPerBlock dual C).sum =
        nb * slotsPerBlock dual C) := by
  constructor
  · unfold bgMass isDual
    cases dual <;> simp <;> split <;> omega
  · simp only [contributions, List.map_map]
    induction nb with
    | zero => simp
    | succ n ih => simp [List.range_succ, Nat.succ_mul] at ih ⊢; omega

/-! ## Registry -/

def V09_SG_5_stmt : Prop :=
  ∀ n G : Nat,
    (parentGroups n G).flatMap (fun g => List.range' g.1 (g.2 - g.1)) = List.range n ∧
      (0 < G → G ≤ n → numParents n G = (n + G - 1) / G) ∧ (0 < G → 2 * G ≤ n → 2 ≤ n / G)

theorem V09_SG_5 : V09_SG_5_stmt := fun n G =>
  ⟨parentGroups_cover n G, parentGroups_length n G,
    fun hG h => (Nat.le_div_iff_mul_le hG).mpr (by omega)⟩

def V09_SG_7_stmt : Prop :=
  ∀ (fixes : Fixes) (c : Cfg) (forceFlat : Bool) (nb : Nat) (topK : Int) (ps ls : Nat → Rat)
    (ids : List Nat), 0 < c.G → (fixes .v09ParentBeamDup = true ∨ 2 ≤ c.beam) →
    route fixes c forceFlat nb topK ps ls = .ok ids → (∀ x ∈ ids, x < nb) ∧ ids.Nodup

theorem V09_SG_7 : V09_SG_7_stmt := route_sound

/-- Stage 1 with `parent_beam = 2` on the V09-SG-8 cache: parents 2 and 0, blocks 32 and 0. -/
theorem V09_SG_7_nonvacuous :
    ∃ (fixes : Fixes) (c : Cfg) (forceFlat : Bool) (nb : Nat) (topK : Int) (ps ls : Nat → Rat)
      (ids : List Nat), 0 < c.G ∧ (fixes .v09ParentBeamDup = true ∨ 2 ≤ c.beam) ∧
      route fixes c forceFlat nb topK ps ls = .ok ids :=
  ⟨Lux.Contract.Divergence.python, { beam := 2, hierMin := 0 }, false, 33, 2,
    fun p => if p = 2 then 1 else 0, fun i => if i = 32 then 1 else 0, [32, 0],
    ⟨by decide, Or.inr (by decide), by decide +kernel⟩⟩

def V09_SG_8_stmt : Prop :=
  ∀ (c : Cfg) (forceFlat : Bool) (nb : Nat) (topK : Int) (ps ls : Nat → Rat) (ids : List Nat),
    route Lux.Contract.Divergence.python c forceFlat nb topK ps ls = .ok ids → ids.Nodup

theorem V09_SG_8 : ¬ V09_SG_8_stmt := fun h =>
  absurd (h _ _ _ _ _ _ _ route_dup) (by decide)

def V09_SG_11_stmt : Prop :=
  ∀ (fixes : Fixes) (causal : Bool) (qpos : List Nat) (C : Nat) (bg : BgMode) (sinkPos : List Nat)
    (chunks : List (List (List Nat))) (tailPos : List Nat) (br : Branch) (out : List (List Bool)),
    causalMask fixes causal qpos (psSegs C bg sinkPos chunks tailPos br) = .ok out →
    (fixes .v09NonMonotonicPos = true ∨
      ∀ s ∈ psSegs C bg sinkPos chunks tailPos br, s.kind ≠ .tok → s.pos.Pairwise (· ≤ ·)) →
    out = qpos.map (fun qp => (psSegs C bg sinkPos chunks tailPos br).flatMap fun s =>
        s.pos.map (segVisible (causal && decide (1 < qpos.length)) (listMin qpos) qp s)) ∧
      ∀ qp ∈ qpos, ∀ s ∈ psSegs C bg sinkPos chunks tailPos br, ∀ p ∈ s.pos, causal = true →
        1 < qpos.length → segVisible true (listMin qpos) qp s p = true → p ≤ qp

theorem V09_SG_11 : V09_SG_11_stmt := fun fixes causal qpos C bg sp ch tp br out =>
  causal_sound fixes causal qpos (psSegs C bg sp ch tp br) out

/-- Pure merged prefill: the block `[1, 2]` is hidden from the query at 1 (its last position is 2)
and visible to the query at 2. -/
theorem V09_SG_11_nonvacuous :
    ∃ (fixes : Fixes) (causal : Bool) (qpos : List Nat) (C : Nat) (bg : BgMode) (sinkPos : List Nat)
      (chunks : List (List (List Nat))) (tailPos : List Nat) (br : Branch) (out : List (List Bool)),
      causalMask fixes causal qpos (psSegs C bg sinkPos chunks tailPos br) = .ok out ∧
      (fixes .v09NonMonotonicPos = true ∨
        ∀ s ∈ psSegs C bg sinkPos chunks tailPos br, s.kind ≠ .tok → s.pos.Pairwise (· ≤ ·)) :=
  ⟨Lux.Contract.Divergence.fixed, true, [1, 2], 2, .jensen, [0], [[[1, 2]]], [3], .pureMerged,
    [[true, false, false, false], [true, true, true, false]], by decide +kernel, Or.inl rfl⟩

def V09_SG_12_stmt : Prop :=
  ∀ (dual : Bool) (C nb : Nat),
    bgMass dual C + (if isDual dual C then 1 else 0) = C ∧
      (((contributions .pureMerged .jensen nb).map fun _ => slotsPerBlock dual C).sum =
        nb * slotsPerBlock dual C)

theorem V09_SG_12 : V09_SG_12_stmt := slots_spec

open Lux.Registry in
def registry : List Entry := [
  { id := "V09-SG-5", decl := ``V09_SG_5, stmt? := ``V09_SG_5_stmt, status := .proved,
    source := "torch_core/photon_semigroup_kv.py:147-228, 325-328",
    note := "UpperBound.parentGroups: covers [0, n_c) in order, ⌈n_c/G⌉ groups once G ≤ n_c; parents \
      exist iff n_b ≥ 2G, so n_b / G ≥ 2 and the n_c < G branch is unreachable from the cache." },
  { id := "V09-SG-6", decl := ``route, status := .exec,
    source := "torch_core/photon_semigroup_kv.py:255-257, 325-328, 473-528",
    note := "One head; scores are inputs. torch.topk ties are broken by the lower index. Fixed: \
      parent_beam < 2 and top_k_blocks < 0 are typed errors." },
  { id := "V09-SG-7", decl := ``V09_SG_7, stmt? := ``V09_SG_7_stmt,
    nonvacuous? := ``V09_SG_7_nonvacuous, status := .proved,
    source := "torch_core/photon_semigroup_kv.py:506-524",
    note := "route_sound via UpperBound.stage1_nodup and valid_ge; parent_beam ≥ 2 or the \
      v09ParentBeamDup fix. Invalid candidates rank below every real score." },
  { id := "V09-SG-8", decl := ``V09_SG_8, stmt? := ``V09_SG_8_stmt, status := .refuted,
    source := "torch_core/photon_semigroup_kv.py:255, 276, 502-524",
    note := "route_dup: 33 blocks, G = 16, parent_beam = 1, top_k = 2 gives [32, 32]; \
      route_dup_fixed rejects it." },
  { id := "V09-SG-9", decl := ``dispatch, status := .exec,
    source := "torch_core/photon_semigroup_kv.py:260-265, 547-554, 704-801",
    note := "validate holds the constructor guards (bg_mode, drop_raw_backing with none, bf16 \
      codec). Error classes: pure merged with bg none, h_q % h_kv, rel_bias with bsz != 1 → \
      ValueError; empty selection → IndexError." },
  { id := "V09-SG-10", decl := ``zero_double_counting, stmt? := ``zero_double_counting_stmt,
    nonvacuous? := ``zero_double_counting_nonvacuous, status := .proved,
    source := "torch_core/photon_semigroup_kv.py:646-702, 710-788",
    note := "Gate-named. End to end over dispatch: each leaf once (raw or summary), or never when \
      sparse, bg none and unselected. Parents are never attended." },
  { id := "V09-SG-11", decl := ``V09_SG_11, stmt? := ``V09_SG_11_stmt,
    nonvacuous? := ``V09_SG_11_nonvacuous, status := .proved,
    source := "torch_core/photon_semigroup_kv.py:636-643, 667-701, 704-706, 723-728, 759-801",
    note := "UpperBound.causal_sound on psSegs (sink, tiles of max(64, 4096 // C) blocks per \
      flush chunk or gathered blocks plus summaries, tail). A visible summary implies every token \
      of the block is ≤ q_pos. UpperBound.causal_python_leak: the leak without Mono." },
  { id := "V09-SG-12", decl := ``V09_SG_12, stmt? := ``V09_SG_12_stmt, status := .proved,
    source := "torch_core/photon_semigroup_kv.py:97-144, 219-228, 656-657, 692-702",
    note := "Holds for every C (C < 2 is never dual). The peak index (torch argmax) is Tier 3." }
]

end Lux.Exec.PhotonSemigroup

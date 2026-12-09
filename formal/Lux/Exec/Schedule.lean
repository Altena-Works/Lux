import Lux.Registry.Types

/-!
# Layer schedules and model geometry (`Lux.Exec.Schedule`)

Core only (no Mathlib, Aeneas or `Lux.Rust`; `Lux.Check` (e) enforces it). No function here
recurses: Lean compiles even structural recursion through a partial `_unsafe_rec`, which
`Lux.Check` (e) rejects, so lists are built with `List.range`, `map`, `filter` and `foldl`.

- `schedA`, `schedB`, `schedC3`, `selectSched`: `torch_core/semigroup_compactor.py:30-76` and the
  precedence in `torch_core/ragged_kv.py:2026-2036` (explicit `compact_groups` > C3 > B > A > leaf
  mode `G = 1`).
- `LoopedLayerSchedule`: `retrofit/config.py:11-59`.
- `Profile` (the geometry fields only), `zonePartition`, `physicalKvSourceLayers`,
  `physicalToLogicalKvMap`: `retrofit/config.py:74-180`; the Qwen3.5-4B and Inkling-2-Mini profiles:
  `retrofit/config.py:223-243, 266-310`.
- `RetrofitConfig`, `EngineBudget`: the defaults of `retrofit/config.py:183-220`.

Depth `d_l = lid / max(1, L - 1)` is compared with `0.55`, `0.90`, `0.50` in Python `float` (f64).
Here the comparisons are exact on integers (`11·den ≤ 20·lid`, `10·lid ≤ 9·den`, `2·lid < den`).
They agree with the f64 ones whenever `den < 2^40`: `lid / den` is then either equal to the bound
(and its f64 quotient equals the f64 literal of the bound) or at least `1 / (20·den)` away from it,
far more than the f64 rounding error. The R2-B1 CPU check compares both for every `L ≤ 1024`.

Python ints may be negative; the Lean fields are `Nat` (Rust `usize`). Cases where Python raises
(an execution order that visits a physical id `≥ physical_layers`, an index outside the layer-type
list) return `none`.
-/

namespace Lux.Exec.Schedule

/-! ## Sched A / B / C3 -/

/-- `max(1, L - 1)`, the depth denominator (`L - 1 < 1` also for `L = 0`, as in Python). -/
def depthDen (L : Nat) : Nat := max 1 (L - 1)

/-- `0.55 ≤ lid / den ≤ 0.90`. -/
def inPeak (L lid : Nat) : Bool := 11 * depthDen L ≤ 20 * lid && 10 * lid ≤ 9 * depthDen L

/-- Sched A (semigroup_compactor.py:30-44): `16` in the peak, else `32`. -/
def schedA (L lid : Nat) : Nat := if inPeak L lid then 16 else 32

/-- Sched B (semigroup_compactor.py:47-61): `32` in the peak, else `64`. -/
def schedB (L lid : Nat) : Nat := if inPeak L lid then 32 else 64

/-- Sched C3 (semigroup_compactor.py:64-76): `128` when `d_l < 0.50`, else `32`. -/
def schedC3 (L lid : Nat) : Nat := if 2 * lid < depthDen L then 128 else 32

/-- `EngineBudget.semigroup_schedule` after `.lower()`; anything else is the leaf mode. -/
inductive Sched where
  | none | a | b | c3
  deriving DecidableEq, Repr

/-- ragged_kv.py:2026: `"c3"`/`"sched_c3"`, `"b"`/`"sched_b"`, `"a"`/`"sched_a"` (ASCII lower case). -/
def Sched.ofConfig (s : String) : Sched :=
  let s := s.toLower
  if s == "c3" || s == "sched_c3" then .c3
  else if s == "b" || s == "sched_b" then .b
  else if s == "a" || s == "sched_a" then .a
  else .none

/-- Group size per KV-source layer, in `kv_source_layers` order (the Python dict's order). -/
def groupsFor (f : Nat → Nat → Nat) (L : Nat) (kv : List Nat) : List (Nat × Nat) :=
  kv.map fun lid => (lid, f L lid)

/-- ragged_kv.py:2026-2036. `L = profile.logical_num_layers`, `kv = profile.kv_source_layers`. -/
def selectSched (explicit : Option (List (Nat × Nat))) (useC3 useB useA : Bool) (cfg : Sched)
    (L : Nat) (kv : List Nat) : List (Nat × Nat) :=
  match explicit with
  | some m => m
  | none =>
    if useC3 || cfg == .c3 then groupsFor schedC3 L kv
    else if useB || cfg == .b then groupsFor schedB L kv
    else if useA || cfg == .a then groupsFor schedA L kv
    else kv.map fun lid => (lid, 1)

/-! ## Looped layer schedule (config.py:11-59) -/

structure LoopedLayerSchedule where
  physicalLayers : Nat
  coreStart : Nat
  /-- Exclusive. -/
  coreEnd : Nat
  numPasses : Nat := 1
  deriving DecidableEq, Repr

namespace LoopedLayerSchedule

/-- `max(0, core_end - core_start)`. -/
def coreLength (s : LoopedLayerSchedule) : Nat := s.coreEnd - s.coreStart

/-- `num_passes <= 1 or core_length <= 0`: no loop. -/
def flat (s : LoopedLayerSchedule) : Prop := s.numPasses ≤ 1 ∨ s.coreLength = 0

instance (s : LoopedLayerSchedule) : Decidable s.flat := inferInstanceAs (Decidable (_ ∨ _))

def logicalLayerCount (s : LoopedLayerSchedule) : Nat :=
  if s.flat then s.physicalLayers
  else s.coreStart + s.numPasses * s.coreLength + (s.physicalLayers - s.coreEnd)

/-- Physical layer visited at each logical step: prelude, `num_passes` copies of the core, coda. -/
def executionOrder (s : LoopedLayerSchedule) : List Nat :=
  if s.flat then List.range s.physicalLayers
  else List.range s.coreStart ++ (List.replicate s.numPasses (List.range' s.coreStart s.coreLength)).flatten
    ++ List.range' s.coreEnd (s.physicalLayers - s.coreEnd)

/-- `unroll_layer_types`; `none` is Python's `IndexError`. -/
def unrollLayerTypes {α : Type} (s : LoopedLayerSchedule) (phys : List α) : Option (List α) :=
  s.executionOrder.mapM (phys[·]?)

/-- Ascending positions of `p` in `l`. -/
def indicesOf (l : List Nat) (p : Nat) : List Nat :=
  (List.range l.length).filter fun i => l[i]? == some p

/-- `physical_to_logical_map` as the list over `p = 0 .. physical_layers - 1`; `none` is the
`KeyError` raised when the order visits an id `≥ physical_layers` (only if `core_end >
physical_layers`). -/
def physicalToLogicalMap (s : LoopedLayerSchedule) : Option (List (List Nat)) :=
  if s.executionOrder.all (· < s.physicalLayers) then
    some ((List.range s.physicalLayers).map (indicesOf s.executionOrder))
  else none

end LoopedLayerSchedule

/-! ## Model geometry (config.py:74-180) -/

inductive LayerKind where
  | fullAttention | linearAttention | slidingAttention | mlaSparse | qsaSparse
  deriving DecidableEq, Repr

/-- The integer fields of `ModelProfile` that the schedules read. `layerTypes` are logical. -/
structure Profile where
  numHiddenLayers : Nat
  numAttentionHeads : Nat
  numKeyValueHeads : Nat
  headDim : Nat
  rotaryDim : Nat
  layerTypes : List LayerKind
  kvSourceLayers : List Nat
  loopSchedule : Option LoopedLayerSchedule := none
  deriving Repr

namespace Profile

/-- `head_dim - rotary_dim` (Python can go negative; `Nat` truncates). -/
def nopeDim (p : Profile) : Nat := p.headDim - p.rotaryDim

/-- `H_q // H_kv` (Python raises on `H_kv = 0`; `Nat` gives `0`). -/
def gqaGroupSize (p : Profile) : Nat := p.numAttentionHeads / p.numKeyValueHeads

def logicalNumLayers (p : Profile) : Nat :=
  match p.loopSchedule with
  | some s => s.logicalLayerCount
  | none => p.numHiddenLayers

/-- Physical ids of the logical KV sources, in first-seen order. -/
def physicalKvSourceLayers (p : Profile) : List Nat :=
  match p.loopSchedule with
  | none => p.kvSourceLayers
  | some s =>
    let o := s.executionOrder
    ((List.range o.length).filter (p.kvSourceLayers.contains ·)).foldl
      (fun seen i => let ph := o.getD i 0; if seen.contains ph then seen else seen ++ [ph]) []

/-- `physical_to_logical_kv_map`: each wrapped physical id with its logical KV ids, in physical
order; `none` when `physical_to_logical_map` raises. -/
def physicalToLogicalKvMap (p : Profile) : Option (List (Nat × List Nat)) :=
  match p.loopSchedule with
  | none => some (p.kvSourceLayers.map fun l => (l, [l]))
  | some s => s.physicalToLogicalMap.map fun m =>
    (m.zipIdx.map fun (ls, ph) => (ph, ls.filter (p.kvSourceLayers.contains ·))).filter
      (!·.2.isEmpty)

def isFullAttention : LayerKind → Bool
  | .fullAttention | .mlaSparse | .qsaSparse => true
  | _ => false

def fullAttentionLayers (p : Profile) : List Nat :=
  (List.range p.layerTypes.length).filter fun i => (p.layerTypes[i]?.map isFullAttention).getD false

end Profile

/-- `zone_partition` of the KV-source layers: (early, reasoning core, retrieval). -/
def zonePartition (t : List Nat) : List Nat × List Nat × List Nat :=
  let n := t.length
  if n ≤ 4 then (t.take 1, (t.drop 1).take 2, t.drop 3)
  else
    let e := max 1 (n / 4)
    let c := max (e + 1) (n * 55 / 100)
    (t.take e, (t.drop e).take (c - e), t.drop c)

/-- Indices whose kind is exactly `full_attention` (how both profiles below pick KV sources). -/
def fullIdx (ts : List LayerKind) : List Nat :=
  (List.range ts.length).filter fun i => ts[i]? == some .fullAttention

/-- Qwen/Qwen3.5-4B (config.py:223-243): every fourth of 32 layers is full attention. -/
def qwen35_4b : Profile :=
  let lt : List LayerKind :=
    (List.range 32).map fun i => if (i + 1) % 4 == 0 then .fullAttention else .linearAttention
  { numHiddenLayers := 32, numAttentionHeads := 16, numKeyValueHeads := 4, headDim := 256,
    rotaryDim := 64, layerTypes := lt, kvSourceLayers := fullIdx lt }

def inklingLocalIds : List Nat := [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22]

/-- 24 physical layers, core `[6, 18)` run 3 times: 6 + 3·12 + 6 = 48 logical passes. -/
def inklingSchedule : LoopedLayerSchedule :=
  { physicalLayers := 24, coreStart := 6, coreEnd := 18, numPasses := 3 }

def inklingPhysTypes : List LayerKind :=
  (List.range 24).map fun i => if inklingLocalIds.contains i then .slidingAttention else .fullAttention

/-- thinkingmachines/Inkling-2-Mini (config.py:266-310). -/
def inkling2Mini : Profile :=
  let lt := (inklingSchedule.unrollLayerTypes inklingPhysTypes).getD []
  { numHiddenLayers := 24, numAttentionHeads := 24, numKeyValueHeads := 8, headDim := 128,
    rotaryDim := 0, layerTypes := lt, kvSourceLayers := fullIdx lt,
    loopSchedule := some inklingSchedule }

/-! ## Defaults (config.py:183-220) -/

/-- `RetrofitConfig`. `Rat` fields hold the exact value of the Python float literal. -/
structure RetrofitConfig where
  bypassBelowTokens : Nat := 2048
  tier1BlockSize : Nat := 4
  tier2BlockSize : Nat := 32
  tier3BlockSize : Nat := 128
  tier2DualSlot : Bool := true
  tier3DualSlot : Bool := true
  sinkTokens : Nat := 4
  recentWindowTokens : Nat := 128
  enableT2mlrBridge : Bool := true
  t2mlrStreams : Nat := 4
  t2mlrHMin : Rat := 8
  t2mlrHMax : Rat := 4096
  t2mlrChunkUpdate : Nat := 16
  enablePhraseSpeculative : Bool := false
  phraseTreeMaxNodes : Nat := 16
  deriving Repr

/-- `EngineBudget`. Decimal `Rat` fields (`17/20` = `0.85` …) stand for the f64 nearest to them;
the CPU check compares `float(rat)` with the Python value. -/
structure EngineBudget where
  /-- `int(2.5 * 1024**3)`. -/
  maxKvVramBytes : Nat := 2684354560
  tierCosts : List Rat := [1, 1 / 4, 1 / 16, 1 / 64]
  tierUtilities : List Rat := [1, 17 / 20, 1 / 2, 1 / 5]
  hysteresisTtlSteps : Nat := 16
  hysteresisMargin : Rat := 3 / 20
  breakerAttentionThreshold : Rat := 9 / 20
  breakerConsecutiveSteps : Nat := 3
  engramWindowSizes : List Nat := [8, 16]
  engramWinnowStride : Nat := 4
  rawBackingFormat : String := "bf16"
  rawBackingMinDepth : Rat := 0
  semigroupSchedule : String := "none"
  enableAsyncKvPrefetch : Bool := false
  deriving Repr

/-! ## Theorems and vectors -/

open LoopedLayerSchedule

theorem length_executionOrder (s : LoopedLayerSchedule) :
    s.executionOrder.length = s.logicalLayerCount := by
  unfold executionOrder logicalLayerCount
  split
  · simp
  · simp [List.length_flatten, coreLength]
    omega

theorem executionOrder_lt (s : LoopedLayerSchedule) (h : s.coreEnd ≤ s.physicalLayers) :
    ∀ x ∈ s.executionOrder, x < s.physicalLayers := by
  intro x hx
  unfold executionOrder at hx
  split at hx
  · simpa using hx
  · rename_i hf
    simp only [flat, coreLength, not_or] at hf
    simp only [coreLength, List.mem_append, List.mem_range, List.mem_flatten, List.mem_replicate,
      List.mem_range'_1] at hx
    rcases hx with (hx | ⟨l, ⟨-, rfl⟩, hx⟩) | hx
    · omega
    · rw [List.mem_range'_1] at hx; omega
    · omega

theorem inkling_order :
    inklingSchedule.executionOrder =
      List.range 6 ++ List.range' 6 12 ++ List.range' 6 12 ++ List.range' 6 12 ++
        List.range' 18 6 := by decide +kernel

theorem inkling_logical_count : inklingSchedule.logicalLayerCount = 48 := by decide +kernel

/-- The 8 logical global-attention KV planes of Inkling-2-Mini. -/
theorem inkling_kv_sources : inkling2Mini.kvSourceLayers = [5, 11, 17, 23, 29, 35, 41, 47] := by
  decide +kernel

theorem inkling_physical_kv_sources : inkling2Mini.physicalKvSourceLayers = [5, 11, 17, 23] := by
  decide +kernel

theorem inkling_kv_map :
    inkling2Mini.physicalToLogicalKvMap =
      some [(5, [5]), (11, [11, 23, 35]), (17, [17, 29, 41]), (23, [47])] := by decide +kernel

theorem inkling_zones :
    zonePartition inkling2Mini.kvSourceLayers = ([5, 11], [17, 23], [29, 35, 41, 47]) := by
  decide +kernel

theorem qwen35_kv_sources : qwen35_4b.kvSourceLayers = [3, 7, 11, 15, 19, 23, 27, 31] := by
  decide +kernel

/-- Inventory LX-CFG-PROFILE-24: early (3, 7), core (11, 15), retrieval (19, 23, 27, 31). -/
theorem qwen35_zones :
    zonePartition qwen35_4b.kvSourceLayers = ([3, 7], [11, 15], [19, 23, 27, 31]) := by
  decide +kernel

theorem qwen35_geometry :
    qwen35_4b.nopeDim = 192 ∧ qwen35_4b.gqaGroupSize = 4 ∧
      qwen35_4b.fullAttentionLayers = qwen35_4b.kvSourceLayers := by decide +kernel

theorem zones_small : zonePartition [9, 8, 7] = ([9], [8, 7], []) := by decide +kernel

/-- semigroup_compactor.py:36-37 docstring: Qwen3.5-4B under Sched A. -/
theorem qwen35_schedA :
    (groupsFor schedA 32 qwen35_4b.kvSourceLayers).map (·.2) = [32, 32, 32, 32, 16, 16, 16, 32] := by
  decide +kernel

/-- semigroup_compactor.py:53-54 docstring: Qwen3.5-4B under Sched B. -/
theorem qwen35_schedB :
    (groupsFor schedB 32 qwen35_4b.kvSourceLayers).map (·.2) = [64, 64, 64, 64, 32, 32, 32, 64] := by
  decide +kernel

theorem qwen35_schedC3 :
    (groupsFor schedC3 32 qwen35_4b.kvSourceLayers).map (·.2) =
      [128, 128, 128, 128, 32, 32, 32, 32] := by decide +kernel

/-- The boundaries are inclusive: `11/20 = 0.55` and `9/10 = 0.90` are in the peak. -/
theorem sched_boundaries :
    schedA 21 11 = 16 ∧ schedA 21 10 = 32 ∧ schedA 11 9 = 16 ∧ schedA 21 19 = 32 ∧
      schedC3 21 10 = 32 ∧ schedC3 21 9 = 128 := by decide +kernel

theorem select_precedence :
    selectSched (some [(3, 7)]) true true true .c3 32 [3] = [(3, 7)] ∧
      selectSched none false true true .a 32 [19] = [(19, 32)] ∧
      selectSched none false false false (Sched.ofConfig "SCHED_A") 32 [19] = [(19, 16)] ∧
      selectSched none false false false .none 32 [3, 19] = [(3, 1), (19, 1)] := by decide +kernel

/-! ## Registry -/

def LX_CFG_LOOP_23_stmt : Prop :=
  (∀ s : LoopedLayerSchedule, s.executionOrder.length = s.logicalLayerCount) ∧
    (∀ s : LoopedLayerSchedule, s.coreEnd ≤ s.physicalLayers →
      ∀ x ∈ s.executionOrder, x < s.physicalLayers) ∧
    inklingSchedule.logicalLayerCount = 48 ∧
    inkling2Mini.kvSourceLayers = [5, 11, 17, 23, 29, 35, 41, 47] ∧
    inkling2Mini.physicalToLogicalKvMap =
      some [(5, [5]), (11, [11, 23, 35]), (17, [17, 29, 41]), (23, [47])]

theorem LX_CFG_LOOP_23 : LX_CFG_LOOP_23_stmt :=
  ⟨length_executionOrder, executionOrder_lt, inkling_logical_count, inkling_kv_sources,
    inkling_kv_map⟩

open Lux.Registry in
def registry : List Entry := [
  { id := "LX-SG-3", decl := ``selectSched, status := .exec,
    source := "torch_core/semigroup_compactor.py:30-76; torch_core/ragged_kv.py:2026-2036",
    note := "Depth bounds compared exactly on integers; equal to the Python f64 comparison for \
      max(1, L-1) < 2^40 (module doc), checked on CPU for all L <= 1024. Vectors: qwen35_schedA, \
      qwen35_schedB, qwen35_schedC3, sched_boundaries, select_precedence." },
  { id := "LX-CFG-LOOP-23", decl := ``LX_CFG_LOOP_23, stmt? := ``LX_CFG_LOOP_23_stmt,
    status := .proved, source := "retrofit/config.py:11-59, 266-310",
    note := "Order length = logical_layer_count for every schedule (with Nat fields); ids stay \
      below physical_layers when core_end <= physical_layers (otherwise Python's \
      physical_to_logical_map raises KeyError: physicalToLogicalMap = none)." },
  { id := "LX-CFG-PROFILE-24", decl := ``zonePartition, status := .exec,
    source := "retrofit/config.py:74-180, 223-243",
    note := "Profile keeps the geometry fields only (nopeDim, gqaGroupSize, logicalNumLayers, \
      physicalKvSourceLayers, physicalToLogicalKvMap, fullAttentionLayers). Vectors: qwen35_zones, \
      inkling_zones, zones_small, qwen35_geometry, inkling_physical_kv_sources. \
      LX-CFG-HFINTRO-26 (HF config introspection) is not covered." },
  { id := "LX-CFG-DEFAULTS-25", decl := ``EngineBudget, status := .exec,
    source := "retrofit/config.py:183-220",
    note := "RetrofitConfig and EngineBudget defaults; decimal floats as the Rat they denote. The \
      numpy page_table (C_b 16, recent 64) and GGUF manifest defaults in the inventory row are \
      not modelled here." }
]

end Lux.Exec.Schedule

import Lux.Spec.Basic
import Lux.Exec.Schedule
import Lux.Exec.SpecDecode
import Lux.Exec.Engram.Hash
import Lux.Registry.Types

/-!
# Proxy Dispatch, Runtime Loop, HF Introspection, and ExStrata Gate (`Lux.Spec.Runtime`)

Formalizes the 10 remaining `LX-HP-*`, `LX-RT-*`, `LX-CFG-*`, and `LX-GATE-*` obligation rows:
- `LX-HP-DISPATCH-16` (`main`, proved): logical layer ID resolution (`|L|=1`, explicit kwarg,
  `cache_offset` + loop schedule, round-robin cursor), round-robin full-cycle invariant, membership
  invariant, and Inkling cache-offset mapping.
- `LX-HP-BYPASS-17` (`main`, exec): HF proxy bypass predicate (`shouldBypass`) and counter update.
- `LX-HP-QKV-18` (`main`, exec): pre-RoPE Q/K/V split specification, RMS value norm, L2 clipping
  (`l2Clip`), and sigmoid gating.
- `LX-HP-MLA-19` (`main`, exec): DeepSeek MLA `[pe, nope]` reorder, zero-padding of `v` to
  `head_dim`, and output slicing to `[:d_v]`.
- `LX-HP-PATH-20` (`main`, exec): ordered PHOTON proxy layer step (`probe_only` vs active update,
  DC tracker burn-in, `append_kv`, causal ragged attention, demotions, circuit breaker).
- `LX-RT-HFCACHE-11` (`main`, refuted): refutes PHOTON activation under default `runtime.generate()`
  settings (`force_photon = false`, `chunk = 512 ≤ bypass_below_tokens = 2048`) when no HF cache is
  threaded across chunks.
- `LX-RT-DECODE-12` (`main`, exec): runtime decode step with 16-token UTF-8 polynomial hash loop
  detection and `-3.0` repetition penalty.
- `LX-RT-SPEC-13` (`main`, refuted): refutes lossless greedy equivalence for `runtime.py`'s
  speculative decode loop (EOS inside accepted draft prefix is not checked).
- `LX-CFG-HFINTRO-26` (`main`, exec): `profile_from_hf_config` heuristic introspection.
- `LX-GATE-44` (`main`, exec): ExStrata logits/generation verification gate (`gatePass`) plus
  nonnegativity of KL divergence over `ℝ` (`klDiv_nonneg`).

No computable function here uses direct recursion (avoiding partial `_unsafe_rec` banned by
`Lux.Check` (e)).
-/

namespace Lux.Spec.Runtime

open Finset Lux.Spec Lux.Exec.Schedule

/-! ## LX-HP-DISPATCH-16: Logical layer ID dispatch and round-robin cycle -/

/-- One round-robin cursor step on logical layer list `L` (`retrofit/hf_proxy.py:204-211`). -/
def rrStep (L : List Nat) (cursor : Nat) : Nat × Nat :=
  let idx := cursor % L.length
  (L.getD idx 0, (idx + 1) % L.length)

/-- Run `n` round-robin visits starting from `cursor`, collecting visited IDs and final cursor. -/
def rrRun (L : List Nat) (n cursor : Nat) : List Nat × Nat :=
  (List.range n).foldl
    (fun (acc : List Nat × Nat) _ =>
      let p := rrStep L acc.2
      (acc.1 ++ [p.1], p.2))
    ([], cursor)

/-- Pass index computed from `cache_offset` and a `LoopedLayerSchedule` (`hf_proxy.py:185-202`). -/
def cacheOffsetPass (s : LoopedLayerSchedule) (off : Nat) : Nat :=
  if off = 0 then 0
  else 1 + (off - (s.physicalLayers - s.coreStart)) / max 1 s.coreLength

/-- Full logical-layer resolution (`hf_proxy.py:169-211`), returning `(logicalId, nextCursor)`. -/
def resolveLayerId (L : List Nat) (kwLayerIdx cacheOffset : Option Nat)
    (sched : Option LoopedLayerSchedule) (cursor : Nat) : Nat × Nat :=
  if L.length == 1 then
    (L.headD 0, cursor)
  else
    match kwLayerIdx with
    | some lid =>
      if L.contains lid then (lid, cursor)
      else rrStep L cursor
    | none =>
      match cacheOffset, sched with
      | some off, some s =>
        let pass := cacheOffsetPass s off
        if pass < L.length then (L.getD pass 0, cursor)
        else rrStep L cursor
      | _, _ => rrStep L cursor

private theorem rrRun_prefix (L : List Nat) :
    ∀ k, k ≤ L.length → rrRun L k 0 = (L.take k, k % L.length) := by
  intro k hk
  induction k with
  | zero => simp [rrRun]
  | succ k ih =>
    have hprev := ih (by omega)
    have hstep : rrRun L (k + 1) 0 =
        let prev := rrRun L k 0
        let p := rrStep L prev.2
        (prev.1 ++ [p.1], p.2) := by
      simp [rrRun, List.range_succ, List.foldl_append]
    rw [hstep, hprev]
    have hmod : k % L.length = k := Nat.mod_eq_of_lt (by omega)
    have hget : L.getD k 0 = L[k]'(by omega) := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega)]; rfl
    have htake : L.take (k + 1) = L.take k ++ [L[k]'(by omega)] := by
      rw [List.take_add_one, List.getElem?_eq_getElem (by omega)]; rfl
    simp only [rrStep, hmod, hget, ← htake]

theorem rrRun_cycle (L : List Nat) (_hL : 0 < L.length) :
    (rrRun L L.length 0).1 = L ∧ (rrRun L L.length 0).2 = 0 := by
  have h := rrRun_prefix L L.length (Nat.le_refl _)
  simp [h]

private theorem getD_mem_of_lt (L : List Nat) (i : Nat) (hi : i < L.length) :
    L.getD i 0 ∈ L := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]
  exact List.getElem_mem hi

private theorem rrStep_mem (L : List Nat) (hL : 0 < L.length) (cursor : Nat) :
    (rrStep L cursor).1 ∈ L :=
  getD_mem_of_lt L (cursor % L.length) (Nat.mod_lt cursor hL)

theorem resolveLayerId_mem (L : List Nat) (hL : 0 < L.length)
    (kwLayerIdx cacheOffset : Option Nat) (sched : Option LoopedLayerSchedule) (cursor : Nat) :
    (resolveLayerId L kwLayerIdx cacheOffset sched cursor).1 ∈ L := by
  unfold resolveLayerId
  by_cases h1 : (L.length == 1) = true
  · simp only [h1, ↓reduceIte]
    cases L with
    | nil => simp at hL
    | cons x xs => simp
  · simp only [h1]
    cases kwLayerIdx with
    | some lid =>
      by_cases hcont : L.contains lid = true
      · simp only [hcont, ↓reduceIte]
        exact List.contains_iff_mem.mp hcont
      · simp only [hcont]
        exact rrStep_mem L hL cursor
    | none =>
      cases cacheOffset with
      | none => exact rrStep_mem L hL cursor
      | some off =>
        cases sched with
        | none => exact rrStep_mem L hL cursor
        | some s =>
          dsimp only
          by_cases hlt : cacheOffsetPass s off < L.length
          · simp only [hlt, ↓reduceIte]
            exact getD_mem_of_lt L _ hlt
          · simp only [hlt, ↓reduceIte]
            exact rrStep_mem L hL cursor

theorem inkling_cache_offset :
    cacheOffsetPass inklingSchedule 0 = 0 ∧
    cacheOffsetPass inklingSchedule 18 = 1 ∧
    cacheOffsetPass inklingSchedule 30 = 2 := by
  decide +kernel

def LX_HP_DISPATCH_16_stmt : Prop :=
  (∀ L : List Nat, 0 < L.length → (rrRun L L.length 0).1 = L ∧ (rrRun L L.length 0).2 = 0) ∧
  (∀ (L : List Nat) (kw off : Option Nat) (sched : Option LoopedLayerSchedule) (cursor : Nat),
    0 < L.length → (resolveLayerId L kw off sched cursor).1 ∈ L) ∧
  (cacheOffsetPass inklingSchedule 0 = 0 ∧
   cacheOffsetPass inklingSchedule 18 = 1 ∧
   cacheOffsetPass inklingSchedule 30 = 2)

theorem LX_HP_DISPATCH_16 : LX_HP_DISPATCH_16_stmt :=
  ⟨rrRun_cycle, fun L kw off sched cursor hL => resolveLayerId_mem L hL kw off sched cursor,
   inkling_cache_offset⟩

/-! ## LX-HP-BYPASS-17: Bypass predicate and counter semantics -/

/-- `total_len` inspected by the proxy bypass guard (`hf_proxy.py:288-301, 490-518`). -/
def proxyTotalLen (bound hasLid : Bool) (layerTotal pastSeqLen seqLen : Nat) : Nat :=
  (if bound && hasLid then layerTotal else pastSeqLen) + seqLen

/-- Bypass predicate (`hf_proxy.py:490-518`). -/
def shouldBypass (forcePhoton : Bool) (bypassBelow total : Nat)
    (bound hasLid isTensor hasProj : Bool) : Bool :=
  (!forcePhoton && decide (total ≤ bypassBelow)) || !bound || !hasLid || !isTensor || !hasProj

/-- Proxy invocation counters. Note actual behavior: only threshold-triggered bypass increments
`bypassCount`; an unbound cache with `total > bypassBelow` falls back to original attention while
incrementing `photonCount` (`hf_proxy.py:490-518`). -/
structure BypassCounters where
  bypassCount : Nat := 0
  photonCount : Nat := 0
  deriving DecidableEq, Repr

def stepBypassCounters (forcePhoton : Bool) (bypassBelow total : Nat)
    (c : BypassCounters) : BypassCounters :=
  if !forcePhoton && decide (total ≤ bypassBelow) then
    { c with bypassCount := c.bypassCount + 1 }
  else
    { c with photonCount := c.photonCount + 1 }

/-! ## LX-HP-QKV-18: Pre-RoPE Q/K/V split, RMS value norm, L2 clip, and sigmoid gate -/

/-- Supported Q/K/V projection split layouts (`hf_proxy.py:353-424`). -/
inductive QkvSplitKind where
  | separateUngated
  | separateGated
  | fusedUngated
  | fusedGated
  | invalid
  deriving DecidableEq, Repr

/-- Classify a projection width against `(qd, kvd)` (`hf_proxy.py:353-400`). -/
def classifyQkvWidth (separate : Bool) (width qd kvd : Nat) : QkvSplitKind :=
  if separate then
    if width == 2 * qd then .separateGated
    else if width == qd then .separateUngated
    else .invalid
  else
    if width == 2 * qd + 2 * kvd then .fusedGated
    else if width == qd + 2 * kvd then .fusedUngated
    else .invalid

/-- RMS value normalization (`v * rsqrt(mean(v²) + 1e-6)` over `ℝ`, `hf_proxy.py:410-415`). -/
noncomputable def rmsNormV {n : ℕ} (v : Fin (n + 1) → ℝ) : Fin (n + 1) → ℝ :=
  let meanSq : ℝ := (∑ i : Fin (n + 1), (v i) ^ 2) / ((n + 1 : ℕ) : ℝ)
  let scale : ℝ := 1 / Real.sqrt (meanSq + (1e-6 : ℝ))
  fun i => v i * scale

/-- Head-wise L2 clipping (`x * min(1, c / max(‖x‖₂, 1e-6))`, `hf_proxy.py:417-424`). -/
noncomputable def l2Clip {D : ℕ} (c : ℝ) (x : Fin D → ℝ) : Fin D → ℝ :=
  let norm := Real.sqrt (∑ i : Fin D, (x i) ^ 2)
  let factor := min 1 (c / max norm (1e-6 : ℝ))
  fun i => factor * x i

/-- Output sigmoid gate (`merged * sigmoid(gate)`, `hf_proxy.py:606-609`). -/
noncomputable def applySigmoidGate {D : ℕ} (merged gate : Fin D → ℝ) : Fin D → ℝ :=
  fun i => merged i * (1 / (1 + Real.exp (-gate i)))

/-- L2 norm bound for `l2Clip`: whenever `0 ≤ c`, the clipped norm never exceeds `c` if `norm ≥ 1e-6`
and never exceeds `max c 1e-6` in general. -/
theorem l2Clip_norm_le {D : ℕ} (c : ℝ) (hc : 0 ≤ c) (x : Fin D → ℝ) :
    Real.sqrt (∑ i : Fin D, (l2Clip c x i) ^ 2) ≤ max c (1e-6 : ℝ) := by
  set norm := Real.sqrt (∑ i : Fin D, (x i) ^ 2)
  set denom := max norm (1e-6 : ℝ)
  set factor := min 1 (c / denom)
  have hden_pos : (0 : ℝ) < denom := lt_of_lt_of_le (by norm_num) (le_max_right norm _)
  have hnorm_nn : 0 ≤ norm := Real.sqrt_nonneg _
  have hfac_nn : 0 ≤ factor := le_min zero_le_one (div_nonneg hc hden_pos.le)
  have hsum_eq : ∑ i : Fin D, (l2Clip c x i) ^ 2 = factor ^ 2 * ∑ i : Fin D, (x i) ^ 2 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [l2Clip]
    ring
  rw [hsum_eq, Real.sqrt_mul (sq_nonneg factor), Real.sqrt_sq hfac_nn]
  by_cases hle : norm ≤ (1e-6 : ℝ)
  · have hf1 : factor ≤ 1 := min_le_left _ _
    calc factor * norm ≤ 1 * norm := mul_le_mul_of_nonneg_right hf1 hnorm_nn
      _ = norm := one_mul norm
      _ ≤ 1e-6 := hle
      _ ≤ max c (1e-6 : ℝ) := le_max_right _ _
  · have hlt : (1e-6 : ℝ) < norm := lt_of_not_ge hle
    have hden_eq : denom = norm := max_eq_left hlt.le
    have hf2 : factor ≤ c / norm := by rw [← hden_eq]; exact min_le_right _ _
    have hnorm_pos : 0 < norm := lt_trans (by norm_num) hlt
    calc factor * norm ≤ (c / norm) * norm := mul_le_mul_of_nonneg_right hf2 hnorm_nn
      _ = c := div_mul_cancel₀ c hnorm_pos.ne'
      _ ≤ max c (1e-6 : ℝ) := le_max_left _ _

/-! ## LX-HP-MLA-19: DeepSeek MLA reorder, V zero-padding, and output slicing -/

/-- Reorder `[nope, pe]` into `[pe, nope]` so RoPE acts on the leading `rotary_dim` coordinates
(`hf_proxy.py:303-351`). -/
def mlaReorder (nope pe : List ℝ) : List ℝ := pe ++ nope

/-- Zero-pad value vector from `d_v` to `head_dim`. -/
def mlaPadV (headDim : Nat) (v : List ℝ) : List ℝ :=
  v ++ List.replicate (headDim - v.length) 0

/-- Slice attention output back to `[:d_v]` (`hf_proxy.py:603-605`). -/
def mlaSliceOut (dv : Nat) (out : List ℝ) : List ℝ := out.take dv

theorem mlaSliceOut_padV (headDim dv : Nat) (v : List ℝ) (hv : v.length = dv) :
    mlaSliceOut dv (mlaPadV headDim v) = v := by
  simp [mlaSliceOut, mlaPadV, hv]

/-! ## LX-HP-PATH-20: Ordered PHOTON proxy layer execution pipeline -/

/-- Position resolution (`hf_proxy.py:520-540`): explicit `position_ids` (M-RoPE slice `[0,0,:S]`),
else `cache_position`, else `arange(total_tokens, total_tokens + S)`. -/
def resolvePositions (posIds cachePos : Option (List Int)) (totalTokens seqLen : Nat) : List Int :=
  match posIds with
  | some ps => ps.take seqLen
  | none =>
    match cachePos with
    | some cs => cs.take seqLen
    | none => (List.range seqLen).map fun i => (totalTokens + i : Int)

/-- Observable stage tags emitted by one execution of the PHOTON proxy path. -/
inductive PathStage where
  | probeNonCausalAttn
  | trackerObserve
  | appendKvDeferDemote
  | causalRaggedAttn
  | recordDiagAndLastQuery
  | finalizeDemotions
  | stepCircuitBreaker
  | mlaSlice
  | sigmoidGate
  | outProj
  deriving DecidableEq, Repr

/-- Discrete layer state updated by `photonLayerStep` (`hf_proxy.py:520-610`). -/
structure LayerExecState where
  totalTokens : Nat
  trackerObservations : Nat
  demotionsFinalized : Nat
  breakerSteps : Nat
  deriving DecidableEq, Repr

/-- Ordered PHOTON proxy path transition (`hf_proxy.py:520-610`). -/
def photonLayerStep (probeOnly hasTracker cacheDeferDemote hasCompMaxAttn isMla isGated : Bool)
    (seqLen : Nat) (st : LayerExecState) : LayerExecState × List PathStage :=
  let post : List PathStage :=
    (if isMla then [.mlaSlice] else []) ++
    (if isGated then [.sigmoidGate] else []) ++
    [.outProj]
  if probeOnly then
    (st, [.probeNonCausalAttn] ++ post)
  else
    let doTrack := hasTracker && decide (1 < seqLen)
    let doFinalize := !cacheDeferDemote
    let doBreaker := decide (seqLen = 1) && hasCompMaxAttn
    let st' : LayerExecState := {
      totalTokens := st.totalTokens + seqLen
      trackerObservations := st.trackerObservations + (if doTrack then 1 else 0)
      demotionsFinalized := st.demotionsFinalized + (if doFinalize then 1 else 0)
      breakerSteps := st.breakerSteps + (if doBreaker then 1 else 0)
    }
    let body : List PathStage :=
      (if doTrack then [.trackerObserve] else []) ++
      [.appendKvDeferDemote, .causalRaggedAttn, .recordDiagAndLastQuery] ++
      (if doFinalize then [.finalizeDemotions] else []) ++
      (if doBreaker then [.stepCircuitBreaker] else [])
    (st', body ++ post)

theorem probeOnly_preserves_state (hasTracker cacheDeferDemote hasCompMaxAttn isMla isGated : Bool)
    (seqLen : Nat) (st : LayerExecState) :
    (photonLayerStep true hasTracker cacheDeferDemote hasCompMaxAttn isMla isGated seqLen st).1 = st := by
  simp [photonLayerStep]

/-! ## LX-RT-HFCACHE-11: Refutation of PHOTON activation under default chunked prefill -/

/-- State across chunked prefill calls when `runtime.generate()` passes no HF cache
(`engine/runtime.py:188-199; retrofit/hf_proxy.py:288-301, 507-518`). -/
structure ChunkBypassState where
  layerTotalTokens : Nat
  photonCalls : Nat
  bypassCalls : Nat
  deriving DecidableEq, Repr

/-- One chunk forward call with `pastSeqLen = 0` (no HF cache passed by `runtime.generate()`). -/
def chunkStep (forcePhoton : Bool) (bypassBelow chunk : Nat) (st : ChunkBypassState) :
    ChunkBypassState :=
  let total := st.layerTotalTokens + chunk
  if !forcePhoton && decide (total ≤ bypassBelow) then
    { st with bypassCalls := st.bypassCalls + 1 }
  else
    { st with
      layerTotalTokens := st.layerTotalTokens + chunk
      photonCalls := st.photonCalls + 1 }

/-- Run `k` consecutive chunks starting from an empty layer state. -/
def runChunks (forcePhoton : Bool) (bypassBelow chunk k : Nat) : ChunkBypassState :=
  Nat.repeat (chunkStep forcePhoton bypassBelow chunk) k ⟨0, 0, 0⟩

/-- Fixed-point theorem: whenever `forcePhoton = false` and `chunk ≤ bypassBelow`,
`layerTotalTokens` stays `0` and `photonCalls` stays `0` for every number of chunks `k`. -/
theorem bypass_fixpoint (bypassBelow chunk k : Nat) (h : chunk ≤ bypassBelow) :
    runChunks false bypassBelow chunk k = ⟨0, 0, k⟩ := by
  induction k with
  | zero => rfl
  | succ k ih =>
    change chunkStep false bypassBelow chunk (runChunks false bypassBelow chunk k) = ⟨0, 0, k + 1⟩
    rw [ih]
    simp [chunkStep, h]

/-- Claimed property (refuted): with default `force_photon = false`, `bypass_below_tokens = 2048`,
and `chunk_size = 512`, some number of prefill chunks activates the PHOTON path (`photonCalls > 0`). -/
def LX_RT_HFCACHE_11_stmt : Prop :=
  ∃ k : Nat, 0 < (runChunks false 2048 512 k).photonCalls

theorem LX_RT_HFCACHE_11 : ¬ LX_RT_HFCACHE_11_stmt := by
  rintro ⟨k, hk⟩
  rw [bypass_fixpoint 2048 512 k (by decide)] at hk
  simp at hk

/-! ## LX-RT-DECODE-12: Runtime decode step with 16-token UTF-8 hash loop detector -/

/-- Runtime decode loop state (`engine/runtime.py:220-301`). -/
structure DecState where
  gen : List Nat
  recentHashes : List Nat
  curPos : Nat
  nextTok : Nat
  stopped : Bool
  deriving DecidableEq, Repr

/-- Loop detection predicate: `|gen| ≥ 16` and current hash matches one of the last 8 hashes. -/
def isLooping (recentHashes : List Nat) (genLen h : Nat) : Bool :=
  decide (16 ≤ genLen) && (recentHashes.drop (recentHashes.length - 8)).contains h

/-- Additive `-3.0` penalty applied to logits of tokens in `gen[-8:]` when `looping = true`. -/
noncomputable def applyLoopPenalty {V : ℕ} (looping : Bool) (recentToks : List Nat)
    (logits : Fin (V + 1) → ℝ) : Fin (V + 1) → ℝ :=
  fun t => if looping && recentToks.contains t.val then logits t - 3 else logits t

/-- One non-speculative runtime decode step (`engine/runtime.py:220-301`):
appends `nextTok`, checks EOS, hashes UTF-8 bytes of the last 16 tokens via `polyHashN`,
detects repetition against `recentHashes[-8:]`, applies `-3.0` penalty on `gen[-8:]` if looping,
and selects `argmaxFin`. -/
noncomputable def decodeStep {V : ℕ} (eos : Option Nat)
    (tailBytes : List Nat → List UInt8)
    (forwardLogits : List Nat → Nat → Fin (V + 1) → ℝ)
    (st : DecState) : DecState :=
  if st.stopped then st
  else
    let gen' := st.gen ++ [st.nextTok]
    if eos == some st.nextTok then
      { st with gen := gen', stopped := true }
    else
      let h := Lux.Exec.Engram.Hash.polyHashN (tailBytes (gen'.drop (gen'.length - 16)))
      let looping := isLooping st.recentHashes gen'.length h
      let hashes' := st.recentHashes ++ [h]
      let logits := forwardLogits gen' st.curPos
      let recent8 := gen'.drop (gen'.length - 8)
      let penalized := applyLoopPenalty looping recent8 logits
      let nextTok' := (argmaxFin penalized).val
      { gen := gen'
        recentHashes := hashes'
        curPos := st.curPos + 1
        nextTok := nextTok'
        stopped := false }

theorem applyLoopPenalty_false {V : ℕ} (recentToks : List Nat) (logits : Fin (V + 1) → ℝ) :
    applyLoopPenalty false recentToks logits = logits := by
  funext t
  simp [applyLoopPenalty]

/-! ## LX-RT-SPEC-13: Refutation of exact lossless greedy verification in `runtime.py` -/

/-- Claimed property (refuted): `runtime.py`'s speculative decode loop (which omits EOS checks on
accepted draft tokens, modelled by `Lux.Contract.Divergence.python`) always matches greedy
decoding (`engine/runtime.py:240-282`). -/
def LX_RT_SPEC_13_stmt : Prop :=
  ∀ (f : List Nat → Nat) (draft : List Nat → List Nat) (eos : Option Nat) (n : Nat) (ctx : List Nat),
    Lux.Exec.SpecDecode.specDecode f draft Lux.Contract.Divergence.python eos n ctx =
      Lux.Exec.SpecDecode.greedy f eos n ctx

theorem LX_RT_SPEC_13 : ¬ LX_RT_SPEC_13_stmt := by
  intro h
  have hce := Lux.Exec.SpecDecode.spec_python_eos_counterexample
  have heq := h (fun c => c.length) (fun c => [c.length, c.length + 1, c.length + 2]) (some 1) 4 []
  rw [hce.1, hce.2.1] at heq
  exact absurd heq (by decide)

/-! ## LX-CFG-HFINTRO-26: Heuristic HF config introspection -/

/-- Subset of HuggingFace `PretrainedConfig` fields inspected by `profile_from_hf_config`
(`retrofit/config.py:392-563`). -/
structure HFConfig where
  numHiddenLayers : Nat
  hiddenSize : Nat
  numAttentionHeads : Nat
  numKeyValueHeads : Option Nat := none
  headDim : Option Nat := none
  qkRopeHeadDim : Option Nat := none
  partialRotaryFactor : Option Rat := none
  ropeTheta : Option Rat := none
  maxPositionEmbeddings : Option Nat := none
  indexerBudget : Nat := 0
  indexTopk : Nat := 0
  layerTypes : Option (List String) := none
  localLayerIds : Option (List Nat) := none
  fullAttentionInterval : Option Nat := none
  loopSchedule : Option LoopedLayerSchedule := none
  numExperts : Nat := 0
  isInkling : Bool := false
  isInklingNope : Bool := false
  deriving Repr

/-- Output of `profile_from_hf_config` extending `Lux.Exec.Schedule.Profile` with RoPE/MoE/sink
metadata (`retrofit/config.py:392-563`). -/
structure HFIntroResult where
  profile : Profile
  ropeTheta : Rat
  maxPos : Nat
  isMoe : Bool
  hasAttnSink : Bool
  deriving Repr

/-- Parse a layer-type string (`"hybrid_sliding"` maps to `slidingAttention`). -/
def parseLayerKind (globalKind : LayerKind) (s : String) : LayerKind :=
  if s == "full_attention" then globalKind
  else if s == "linear_attention" then .linearAttention
  else if s == "sliding_attention" || s == "hybrid_sliding" then .slidingAttention
  else if s == "mla_sparse" then .mlaSparse
  else if s == "qsa_sparse" then .qsaSparse
  else globalKind

/-- Heuristic `profile_from_hf_config` (`retrofit/config.py:392-563`).
Note actual behavior: `partialRotaryFactor = some 0` falls back to `1` via Python's `or` chain. -/
def profileFromHFConfig (cfg : HFConfig) : HFIntroResult :=
  let headDim := cfg.headDim.getD (cfg.hiddenSize / max 1 cfg.numAttentionHeads)
  let nKv :=
    if cfg.qkRopeHeadDim.isSome then cfg.numAttentionHeads
    else cfg.numKeyValueHeads.getD cfg.numAttentionHeads
  let partialEff : Rat :=
    match cfg.partialRotaryFactor with
    | some p => if p == 0 then 1 else p
    | none => 1
  let rotaryDim : Nat :=
    match cfg.qkRopeHeadDim with
    | some r => r
    | none =>
      if cfg.isInklingNope then 0
      else ((headDim : Rat) * partialEff + (1 / 2 : Rat)).floor.toNat
  let globalKind : LayerKind :=
    if 0 < cfg.indexerBudget || 0 < cfg.indexTopk then .qsaSparse
    else if cfg.qkRopeHeadDim.isSome then .mlaSparse
    else .fullAttention
  let physTypes : List LayerKind :=
    match cfg.layerTypes with
    | some ts => ts.map (parseLayerKind globalKind)
    | none =>
      match cfg.localLayerIds with
      | some locals =>
        (List.range cfg.numHiddenLayers).map fun i =>
          if locals.contains i then .slidingAttention else globalKind
      | none =>
        match cfg.fullAttentionInterval with
        | some iv =>
          let iv' := max 1 iv
          (List.range cfg.numHiddenLayers).map fun i =>
            if (i + 1) % iv' == 0 then globalKind else .linearAttention
        | none => List.replicate cfg.numHiddenLayers globalKind
  let logicalTypes : List LayerKind :=
    match cfg.loopSchedule with
    | some s => (s.unrollLayerTypes physTypes).getD physTypes
    | none => physTypes
  let kvSources : List Nat :=
    (List.range logicalTypes.length).filter fun i =>
      (logicalTypes[i]?.map Profile.isFullAttention).getD false
  { profile := {
      numHiddenLayers := cfg.numHiddenLayers
      numAttentionHeads := cfg.numAttentionHeads
      numKeyValueHeads := nKv
      headDim := headDim
      rotaryDim := rotaryDim
      layerTypes := logicalTypes
      kvSourceLayers := kvSources
      loopSchedule := cfg.loopSchedule
    }
    ropeTheta := cfg.ropeTheta.getD 10000000
    maxPos := cfg.maxPositionEmbeddings.getD 32768
    isMoe := 1 < cfg.numExperts
    hasAttnSink := cfg.isInkling }

/-! ## LX-GATE-44: ExStrata verification gate and KL nonnegativity over ℝ -/

/-- Discrete KL divergence `∑_v p_v (log p_v - log q_v)` over `Fin (V + 1)`. -/
noncomputable def klDiv {V : ℕ} (p q : Fin (V + 1) → ℝ) : ℝ :=
  ∑ v : Fin (V + 1), p v * (Real.log (p v) - Real.log (q v))

/-- Gibbs' inequality: `KL(p ‖ q) ≥ 0` for positive probability distributions `p, q`.
Over `ℝ`, the `clamp(·, ≥ 0)` in `exstrata_gate.py:21-112` is therefore a no-op. -/
theorem klDiv_nonneg {V : ℕ} (p q : Fin (V + 1) → ℝ)
    (hp : IsProb p) (hq : IsProb q)
    (hpPos : ∀ v, 0 < p v) (hqPos : ∀ v, 0 < q v) :
    0 ≤ klDiv p q := by
  have hterm : ∀ v : Fin (V + 1), p v - q v ≤ p v * (Real.log (p v) - Real.log (q v)) := by
    intro v
    have hdiv : 0 < q v / p v := div_pos (hqPos v) (hpPos v)
    have hlog := Real.log_le_sub_one_of_pos hdiv
    rw [Real.log_div (hqPos v).ne' (hpPos v).ne'] at hlog
    have hmul := mul_le_mul_of_nonneg_left hlog (hpPos v).le
    have hcancel : p v * (q v / p v - 1) = q v - p v := by
      rw [mul_sub, mul_div_cancel₀ _ (hpPos v).ne', mul_one]
    rw [hcancel] at hmul
    linarith
  have hsum : ∑ v : Fin (V + 1), (p v - q v) ≤ klDiv p q :=
    Finset.sum_le_sum fun v _ => hterm v
  rw [Finset.sum_sub_distrib, hp.2, hq.2, sub_self] at hsum
  exact hsum

/-- Clamped KL between softmax distributions of `ref` and `cand` logits (`exstrata_gate.py:35-45`). -/
noncomputable def klLogits {V : ℕ} (ref cand : Fin (V + 1) → ℝ) : ℝ :=
  max 0 (klDiv (softmax ref) (softmax cand))

theorem klLogits_eq_klDiv {V : ℕ} (ref cand : Fin (V + 1) → ℝ) :
    klLogits ref cand = klDiv (softmax ref) (softmax cand) :=
  max_eq_right (klDiv_nonneg _ _ (softmax_isProb ref) (softmax_isProb cand)
    (softmax_pos ref) (softmax_pos cand))

/-- Mean clamped KL across `N + 1` rows. -/
noncomputable def meanKl {N V : ℕ} (ref cand : Fin (N + 1) → Fin (V + 1) → ℝ) : ℝ :=
  (∑ n : Fin (N + 1), klLogits (ref n) (cand n)) / ((N + 1 : ℕ) : ℝ)

/-- Top-1 argmax match rate across `N + 1` rows. -/
noncomputable def top1MatchRate {N V : ℕ} (ref cand : Fin (N + 1) → Fin (V + 1) → ℝ) : ℝ :=
  (∑ n : Fin (N + 1), if argmaxFin (ref n) = argmaxFin (cand n) then (1 : ℝ) else 0) /
    ((N + 1 : ℕ) : ℝ)

/-- Confident top-1 match rate over rows with `max_v softmax(ref)_v ≥ 0.5`; defaults to `1` when
no row is confident (`exstrata_gate.py:55-68`). -/
noncomputable def confidentMatchRate {N V : ℕ} (ref cand : Fin (N + 1) → Fin (V + 1) → ℝ) : ℝ := by
  classical
  let isConf (n : Fin (N + 1)) : Prop :=
    (1 / 2 : ℝ) ≤ Finset.univ.sup' Finset.univ_nonempty (softmax (ref n))
  let cnt : ℝ := ∑ n : Fin (N + 1), if isConf n then (1 : ℝ) else 0
  let hits : ℝ := ∑ n : Fin (N + 1),
    if isConf n ∧ argmaxFin (ref n) = argmaxFin (cand n) then (1 : ℝ) else 0
  exact if cnt = 0 then 1 else hits / cnt

/-- 4-gram repetition rate: `|{i : gram_i ∈ {gram_j : j < i}}| / (len - 3)`, or `0` if `len < 5`
(`exstrata_gate.py:70-85`). -/
noncomputable def rep4Rate (gen : List Nat) : ℝ :=
  if gen.length < 5 then 0
  else
    let nGrams := gen.length - 3
    let gramAt (i : Nat) : List Nat := (gen.drop i).take 4
    let repeated := (List.range nGrams).countP fun i =>
      (List.range i).any fun j => gramAt j == gramAt i
    (repeated : ℝ) / (nGrams : ℝ)

/-- ExStrata verification gate (`exstrata_gate.py:21-112`):
`mean_kl ≤ 0.05 ∧ top1 ≥ 0.90 ∧ conf ≥ 0.95 ∧ rep4 ≤ 0.10`. -/
noncomputable def gatePass {N V : ℕ} (ref cand : Fin (N + 1) → Fin (V + 1) → ℝ)
    (gen : Option (List Nat)) : Bool := by
  classical
  let r4 : ℝ := match gen with | none => 0 | some g => rep4Rate g
  exact decide (meanKl ref cand ≤ (1 / 20 : ℝ) ∧
    (9 / 10 : ℝ) ≤ top1MatchRate ref cand ∧
    (19 / 20 : ℝ) ≤ confidentMatchRate ref cand ∧
    r4 ≤ (1 / 10 : ℝ))

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "LX-HP-DISPATCH-16", decl := ``LX_HP_DISPATCH_16, stmt? := ``LX_HP_DISPATCH_16_stmt,
    status := .proved,
    source := "retrofit/hf_proxy.py:169-211",
    note := "Proves round-robin cursor visits L in exact order and resets to 0 after |L| calls, \
      resolveLayerId always returns a member of L for nonempty L, and Inkling cache_offset \
      maps 0 -> pass 0, 18 -> pass 1, 30 -> pass 2." },
  { id := "LX-HP-BYPASS-17", decl := ``shouldBypass, status := .exec,
    source := "retrofit/hf_proxy.py:288-301, 490-518",
    note := "Truth-table exec-spec for proxy bypass guard (shouldBypass, proxyTotalLen, and \
      stepBypassCounters including the unbound-cache photonCount increment behavior)." },
  { id := "LX-HP-QKV-18", decl := ``l2Clip, status := .exec,
    source := "retrofit/hf_proxy.py:353-424, 606-609",
    note := "Pre-RoPE Q/K/V split classifier, RMS value norm, L2 clipping (with l2Clip_norm_le), \
      and sigmoid output gating over ℝ." },
  { id := "LX-HP-MLA-19", decl := ``mlaReorder, status := .exec,
    source := "retrofit/hf_proxy.py:303-351, 564-566, 603-605; retrofit/config.py:402-411",
    note := "DeepSeek MLA [pe, nope] coordinate reorder, zero-padding of v to head_dim, and \
      output slice [:d_v] (mlaSliceOut_padV)." },
  { id := "LX-HP-PATH-20", decl := ``photonLayerStep, status := .exec,
    source := "retrofit/hf_proxy.py:520-610",
    note := "Ordered PHOTON proxy execution pipeline (position resolution, probe_only non-causal \
      path preserving state, DC tracker burn-in, append_kv, causal attention, demotions, breaker)." },
  { id := "LX-RT-HFCACHE-11", decl := ``LX_RT_HFCACHE_11, stmt? := ``LX_RT_HFCACHE_11_stmt,
    status := .refuted,
    source := "engine/runtime.py:188-199, 258, 286-290; retrofit/hf_proxy.py:288-301, 507-518",
    note := "Refutes PHOTON activation under default runtime.generate() (force_photon = false, \
      chunk = 512 <= bypass_below_tokens = 2048, no HF cache threaded): bypass_fixpoint proves \
      layerTotalTokens and photonCalls stay 0 for all k." },
  { id := "LX-RT-DECODE-12", decl := ``decodeStep, status := .exec,
    source := "engine/runtime.py:220-301; core/byte_engram.py:73-83",
    note := "Runtime decode step with 16-token UTF-8 polyHashN loop detector, -3.0 additive \
      penalty on gen[-8:], and argmaxFin (equals plain greedy when not looping)." },
  { id := "LX-RT-SPEC-13", decl := ``LX_RT_SPEC_13, stmt? := ``LX_RT_SPEC_13_stmt,
    status := .refuted,
    source := "engine/runtime.py:240-282; torch_core/phrase_drafter.py:63-111",
    note := "Refutes 'exact lossless greedy verification' in runtime.py via \
      Lux.Exec.SpecDecode.spec_python_eos_counterexample: accepted draft tokens are not checked \
      for EOS (so generation continues past EOS)." },
  { id := "LX-CFG-HFINTRO-26", decl := ``profileFromHFConfig, status := .exec,
    source := "retrofit/config.py:392-563",
    note := "Heuristic HF config introspection producing Schedule.Profile, ropeTheta, maxPos, \
      isMoe, and hasAttnSink (preserving the partial_rotary_factor = 0 fallback)." },
  { id := "LX-GATE-44", decl := ``gatePass, status := .exec,
    source := "giant/exstrata_gate.py:21-112",
    note := "ExStrata logits/generation verification gate (meanKl <= 0.05, top1 >= 0.90, \
      confident >= 0.95, rep4 <= 0.10) with klDiv_nonneg proving clamp >= 0 is a no-op over ℝ." }
]

end Lux.Spec.Runtime

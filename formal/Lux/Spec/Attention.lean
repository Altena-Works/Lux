import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Lux.Spec.Basic
import Lux.Spec.Rope
import Lux.Spec.Compress
import Lux.Exec.Float
import Lux.Registry.Types

/-!
# Attention Reference, Ragged Equivalence, Masks, Gates, and Semantic Scoring (`Lux.Spec.Attention`)

Formalizes `src/photon_r/engine/attention_ref.py`, the attention / mask / gate / semantic-score
semantics of `src/photon_r/torch_core/ragged_kv.py`, and the length-scaled background gate of
`src/photon_r/torch_core/evidence_refresh.py`.

Covers 11 obligation rows:
- `LX-AR-FULL-7` (`execSpec`): `fullAttn` (FP64/ℝ reference with GQA and optional attention sink)
  and `softmaxWithSink_shift_invariant`.
- `LX-AR-RAGGED-8` (`prove`): `slot_mass` (`exp(ℓ + log m) = m · exp ℓ`) and
  `ragged_eq_full_of_all_raw` (when every closed block is Tier 0, ragged attention equals full
  attention in `ℝ`).
- `LX-RKV-ATTN-1` (`execSpec`): `refAttention` (exact FP32/ℝ reference over raw + compressed slots).
- `LX-RKV-ATTN-2` (`empirical` -> `.recorded`): GPU CUDA fast-arena boundary (plus exact `ℝ`
  equivalence `fast_eq_ref_real`).
- `UNT-ARENA-GPU` (`empirical` -> `.recorded`): GPU-only arena fast-path mask & gate verification
  boundary.
- `LX-RKV-ATTN-3` (`refute`): `drift_shift` identity and refutation of Zero-Breaker under
  post-compression `μ` drift (`μ_new ≠ μ_old`).
- `LX-RKV-MASK-1` (`prove`): Equivalence between CUDA-graph slot-index mask and causal position
  mask under the three arena preconditions.
- `LX-RKV-GATE-1` (`prove` + `refute`): `setGate g = min 0 g ≤ 0` (only lowers compressed logits),
  refutation of bf16 round-trip reversibility, and proof of ungated newly-appended slot divergence.
- `LX-RKV-SEM-1` (`refute`): Refutation of conjugate rotation `R(t - p̄)` in semantic scoring, plus
  proof of the sign-fixed identity `⟨q, R(p̄ - t) k⟩ = ⟨R(t) q, R(p̄) k⟩`.
- `LX-ER-GATE-1` (`prove`): `compute_length_scaled_bg_gate` satisfies `gate ≤ min_gate`,
  `min_gate ≤ 0 → gate ≤ 0`, and `N · exp(gate) ≤ max(1, frac · max(64, R))`.
-/

namespace Lux.Spec.Attention

open Finset Lux.Spec Lux.Spec.Rope Lux.Spec.Compress

/-! ## Section 1: Full Reference Attention & Ragged Equivalence (`LX-AR-FULL-7`, `LX-AR-RAGGED-8`) -/

/-- Softmax weights over `Fin T` with an optional attention sink logit `s` (equivalent to an extra
slot of logit `s` and value `0`; `engine/attention_ref.py:12-60`). -/
noncomputable def softmaxWithSink {T : ℕ} (ℓ : Fin T → ℝ) (sink : Option ℝ) (j : Fin T) : ℝ :=
  Real.exp (ℓ j) / ((∑ i : Fin T, Real.exp (ℓ i)) + sink.elim 0 Real.exp)

/-- Shift invariance of `softmaxWithSink`: adding a constant `c` to every logit and to the sink
leaves all attention weights unchanged (`LX-AR-FULL-7`). -/
theorem softmaxWithSink_shift_invariant {T : ℕ} (ℓ : Fin T → ℝ) (sink : Option ℝ) (c : ℝ) :
    softmaxWithSink (fun j => ℓ j + c) (sink.map (· + c)) = softmaxWithSink ℓ sink := by
  funext j
  unfold softmaxWithSink
  have hsum : (∑ i : Fin T, Real.exp (ℓ i + c)) = (∑ i : Fin T, Real.exp (ℓ i)) * Real.exp c := by
    simp only [Real.exp_add, Finset.sum_mul]
  have hsink : (sink.map (· + c)).elim 0 Real.exp = sink.elim 0 Real.exp * Real.exp c := by
    cases sink with
    | none => simp
    | some s => simp [Real.exp_add]
  have hexp : Real.exp c ≠ 0 := (Real.exp_pos c).ne'
  rw [Real.exp_add, hsum, hsink, ← add_mul, mul_div_mul_right _ _ hexp]

/-- `full_attention_reference` over `ℝ` (`LX-AR-FULL-7`, `engine/attention_ref.py:12-60`). -/
noncomputable def fullAttn {M N Dv nq nkv T : ℕ} (hkv : 0 < nkv)
    (ω : Fin M → ℝ) (q : Fin nq → RopeVec M N) (t : ℝ)
    (k : Fin nkv → Fin T → RopeVec M N) (v : Fin nkv → Fin T → Fin Dv → ℝ)
    (p : Fin T → ℝ) (sink : Option (Fin nq → ℝ)) : Fin nq → Fin Dv → ℝ :=
  let headDim : ℝ := (2 * M + N : ℕ)
  let scale : ℝ := Real.sqrt headDim
  let groupSize := max 1 (nq / nkv)
  fun hq =>
    let g : Fin nkv := ⟨(hq.val / groupSize) % nkv, Nat.mod_lt _ hkv⟩
    let ℓ : Fin T → ℝ := fun j =>
      ropeInner (rope ω t (q hq)) (rope ω (p j) (k g j)) / scale
    let sOpt : Option ℝ := sink.map (fun s => s hq)
    let w := softmaxWithSink ℓ sOpt
    fun d => ∑ j : Fin T, w j * v g j d

/-- Attention output computed from a list of `(logit, value)` pairs and an optional sink logit. -/
noncomputable def attnFromPairs {Dv : ℕ} (pairs : List (ℝ × (Fin Dv → ℝ))) (sink : Option ℝ) :
    Fin Dv → ℝ :=
  let Z := (pairs.map (fun p => Real.exp p.1)).sum + sink.elim 0 Real.exp
  fun d => ((pairs.map (fun p => Real.exp p.1 * p.2 d)).sum) / Z

/-- Raw token entry `(pos, k_pre, v)` for list-based attention reference. -/
structure RawTok (M N Dv : ℕ) where
  pos : ℝ
  kPre : RopeVec M N
  v : Fin Dv → ℝ

/-- Compressed slot entry in the page-table reference (`engine/attention_ref.py:63-183`). -/
structure PTCompSlot (M N Dv : ℕ) where
  kRel : RopeVec M N
  psi : Fin M → ℂ
  pbar : ℝ
  mass : ℝ
  tierDelta : ℝ
  v : Fin Dv → ℝ

/-- A closed page-table block: either Tier 0 (RAW tokens) or Tier 2 (compressed slots). -/
inductive PTBlock (M N Dv : ℕ) where
  | raw (toks : List (RawTok M N Dv))
  | compressed (slots : List (PTCompSlot M N Dv))

/-- Predicate checking whether a page-table block is Tier 0 (RAW). -/
def PTBlock.isRaw {M N Dv : ℕ} : PTBlock M N Dv → Bool
  | .raw _ => true
  | .compressed _ => false

/-- Page table state for one head: `sink ++ blocks ++ tail`. -/
structure RaggedPT (M N Dv : ℕ) where
  sink : List (RawTok M N Dv)
  blocks : List (PTBlock M N Dv)
  tail : List (RawTok M N Dv)

/-- Extract the underlying raw tokens in insertion order (when every block is Tier 0). -/
def RaggedPT.allRawTokens {M N Dv : ℕ} (pt : RaggedPT M N Dv) : List (RawTok M N Dv) :=
  let blockToks := (pt.blocks.map fun b =>
    match b with
    | .raw toks => toks
    | .compressed _ => []).flatten
  pt.sink ++ blockToks ++ pt.tail

/-- Full attention over a list of raw tokens (`engine/attention_ref.py:12-60`). -/
noncomputable def fullAttnList {M N Dv : ℕ} (ω : Fin M → ℝ) (q : RopeVec M N) (t : ℝ)
    (toks : List (RawTok M N Dv)) (sink : Option ℝ) : Fin Dv → ℝ :=
  let scale : ℝ := Real.sqrt ((2 * M + N : ℕ) : ℝ)
  let qRot := rope ω t q
  let pairs := toks.map fun tok =>
    (ropeInner qRot (rope ω tok.pos tok.kPre) / scale, tok.v)
  attnFromPairs pairs sink

/-- Ragged page-table reference attention (`LX-AR-RAGGED-8`, `engine/attention_ref.py:63-183`). -/
noncomputable def raggedAttnList {M N Dv : ℕ} (ω : Fin M → ℝ) (q : RopeVec M N) (t : ℝ)
    (μ : RopeVec M N) (pt : RaggedPT M N Dv) (sink : Option ℝ) : Fin Dv → ℝ :=
  let scale : ℝ := Real.sqrt ((2 * M + N : ℕ) : ℝ)
  let qRot := rope ω t q
  let rawPair (tok : RawTok M N Dv) : ℝ × (Fin Dv → ℝ) :=
    (ropeInner qRot (rope ω tok.pos tok.kPre) / scale, tok.v)
  let compPair (slot : PTCompSlot M N Dv) : ℝ × (Fin Dv → ℝ) :=
    (ropeInner qRot (assembleKey ω slot.kRel slot.psi slot.pbar μ) / scale +
      Real.log slot.mass + slot.tierDelta, slot.v)
  let sinkPairs := pt.sink.map rawPair
  let blockPairs := (pt.blocks.map fun b =>
    match b with
    | .raw toks => toks.map rawPair
    | .compressed slots => slots.map compPair).flatten
  let tailPairs := pt.tail.map rawPair
  attnFromPairs (sinkPairs ++ blockPairs ++ tailPairs) sink

/-- Log-mass identity: 1 compressed slot with logit `ℓ + log m` and value `v` contributes identically
to `m` raw tokens of logit `ℓ` and value `v` (`LX-AR-RAGGED-8`). -/
theorem slot_mass (l m : ℝ) (hm : 0 < m) : Real.exp (l + Real.log m) = m * Real.exp l := by
  rw [Real.exp_add, Real.exp_log hm, mul_comm]

theorem ragged_eq_full_of_all_raw {M N Dv : ℕ} (ω : Fin M → ℝ) (q : RopeVec M N) (t : ℝ)
    (μ : RopeVec M N) (pt : RaggedPT M N Dv) (sink : Option ℝ)
    (hall : ∀ b ∈ pt.blocks, b.isRaw = true) :
    raggedAttnList ω q t μ pt sink = fullAttnList ω q t pt.allRawTokens sink := by
  unfold raggedAttnList fullAttnList RaggedPT.allRawTokens
  simp only [List.map_append, List.map_flatten, List.map_map]
  congr 2
  apply congrArg₂ (· ++ ·)
  · rfl
  · apply congr_arg List.flatten
    refine List.map_congr_left fun b hb => ?_
    have hraw := hall b hb
    cases b with
    | raw toks => rfl
    | compressed _ => cases hraw

/-- LX-AR-RAGGED-8: Log-mass identity `exp(ℓ + log m) = m · exp ℓ` and exact equivalence of ragged
and full reference attention in `ℝ` whenever every closed block is Tier 0 (RAW). -/
def LX_AR_RAGGED_8_stmt : Prop :=
  (∀ (l m : ℝ), 0 < m → Real.exp (l + Real.log m) = m * Real.exp l) ∧
  (∀ (M N Dv : ℕ) (ω : Fin M → ℝ) (q : RopeVec M N) (t : ℝ) (μ : RopeVec M N)
      (pt : RaggedPT M N Dv) (sink : Option ℝ),
    (∀ b ∈ pt.blocks, b.isRaw = true) →
    raggedAttnList ω q t μ pt sink = fullAttnList ω q t pt.allRawTokens sink)

theorem LX_AR_RAGGED_8 : LX_AR_RAGGED_8_stmt :=
  ⟨slot_mass, fun _ _ _ ω q t μ pt sink hall => ragged_eq_full_of_all_raw ω q t μ pt sink hall⟩

/-! ## Section 2: Exact Torch CPU Attention Reference & GPU Boundaries
(`LX-RKV-ATTN-1`, `LX-RKV-ATTN-2`, `UNT-ARENA-GPU`) -/

/-- Raw segment entry with integer position (`torch_core/ragged_kv.py:1609-1646, 1810-1956`). -/
structure TorchRawSlot (M N Dv : ℕ) where
  pos : ℤ
  kPre : RopeVec M N
  v : Fin Dv → ℝ

/-- Compressed slot entry for `refAttention` (`LX-RKV-ATTN-1`). -/
structure TorchCompSlot (M N Dv : ℕ) where
  kRel : RopeVec M N
  psi : Fin M → ℂ
  pbar : ℝ
  mass : ℝ
  tierBias : ℝ
  gate : ℝ
  endPos : ℤ
  v : Fin Dv → ℝ

/-- Exact ℝ/FP32 reference attention (`LX-RKV-ATTN-1`, `torch_core/ragged_kv.py:1609-1646, 1810-1956`):
causal raw entries (`pos ≤ t`) concatenated with causal compressed slots (`endPos ≤ t`), using
`⟨R(t) q, R(p̄)(k_rel + Ψ ⊙ μ)⟩ / √D + log(max(m, 1e-9)) + τ + gate` and optional sink. -/
noncomputable def refAttention {M N Dv : ℕ} (ω : Fin M → ℝ) (q : RopeVec M N) (t : ℤ)
    (μ : RopeVec M N) (raw : List (TorchRawSlot M N Dv)) (comp : List (TorchCompSlot M N Dv))
    (sink : Option ℝ) : Fin Dv → ℝ :=
  let scale : ℝ := Real.sqrt ((2 * M + N : ℕ) : ℝ)
  let qRot := rope ω (t : ℝ) q
  let rawPairs := (raw.filter fun r => decide (r.pos ≤ t)).map fun r =>
    (ropeInner qRot (rope ω (r.pos : ℝ) r.kPre) / scale, r.v)
  let compPairs := (comp.filter fun c => decide (c.endPos ≤ t)).map fun c =>
    (ropeInner qRot (assembleKey ω c.kRel c.psi c.pbar μ) / scale +
      Real.log (max c.mass (1e-9 : ℝ)) + c.tierBias + c.gate, c.v)
  attnFromPairs (rawPairs ++ compPairs) sink

/-- Pre-rotated arena slot for the fast path (`torch_core/ragged_kv.py:1648-1731`).
`bias = none` denotes masked / padded slots (`MASK = -1e9`, zero weight in `ℝ`). -/
structure ArenaAttnSlot (M N Dv : ℕ) where
  kRot : RopeVec M N
  v : Fin Dv → ℝ
  bias : Option ℝ
  pos : ℤ

/-- Real-valued abstraction of the fast arena attention path (bf16 rounding abstracted as identity;
masked/padded slots carry `bias = none` and contribute 0 weight). -/
noncomputable def fastArenaAttnReal {M N Dv : ℕ} (ω : Fin M → ℝ) (q : RopeVec M N) (t : ℤ)
    (slots : List (ArenaAttnSlot M N Dv)) (sink : Option ℝ) : Fin Dv → ℝ :=
  let scale : ℝ := Real.sqrt ((2 * M + N : ℕ) : ℝ)
  let qRot := rope ω (t : ℝ) q
  let visPairs := slots.filterMap fun s =>
    match s.bias with
    | none => none
    | some b => if s.pos ≤ t then some (ropeInner qRot s.kRot / scale + b, s.v) else none
  attnFromPairs visPairs sink

/-- Exact `ℝ` equivalence helper: when `μ` is unchanged, `gate` is folded into arena bias, and
trailing 512-aligned padding slots have `bias = none`, `fastArenaAttnReal` equals `refAttention`. -/
theorem fast_eq_ref_real {M N Dv : ℕ} (ω : Fin M → ℝ) (q : RopeVec M N) (t : ℤ)
    (μ : RopeVec M N) (raw : List (TorchRawSlot M N Dv)) (comp : List (TorchCompSlot M N Dv))
    (pad : List (ArenaAttnSlot M N Dv)) (sink : Option ℝ)
    (hpad : ∀ s ∈ pad, s.bias = none) :
    let rawSlots : List (ArenaAttnSlot M N Dv) := raw.map fun r =>
      { kRot := rope ω (r.pos : ℝ) r.kPre, v := r.v, bias := some 0, pos := r.pos }
    let compSlots : List (ArenaAttnSlot M N Dv) := comp.map fun c =>
      { kRot := assembleKey ω c.kRel c.psi c.pbar μ
        v := c.v
        bias := some (Real.log (max c.mass (1e-9 : ℝ)) + c.tierBias + c.gate)
        pos := c.endPos }
    fastArenaAttnReal ω q t (rawSlots ++ compSlots ++ pad) sink =
      refAttention ω q t μ raw comp sink := by
  intro rawSlots compSlots
  unfold fastArenaAttnReal refAttention
  simp only [List.filterMap_append]
  have hpadNil :
      pad.filterMap (fun s =>
        match s.bias with
        | none => none
        | some b =>
          if s.pos ≤ t then
            some (ropeInner (rope ω (t : ℝ) q) s.kRot / Real.sqrt ((2 * M + N : ℕ) : ℝ) + b, s.v)
          else none) = [] := by
    rw [List.filterMap_eq_nil_iff]
    intro s hs
    simp [hpad s hs]
  rw [hpadNil, List.append_nil]
  apply congr_arg (fun ps => attnFromPairs ps sink)
  apply congrArg₂ (· ++ ·)
  · dsimp only [rawSlots]
    induction raw with
    | nil => rfl
    | cons r rest ih =>
      simp only [List.map_cons, List.filterMap_cons, List.filter_cons, decide_eq_true_eq]
      split_ifs with h
      · exact congrArg₂ List.cons (by simp) ih
      · exact ih
  · dsimp only [compSlots]
    induction comp with
    | nil => rfl
    | cons c rest ih =>
      simp only [List.map_cons, List.filterMap_cons, List.filter_cons, decide_eq_true_eq]
      split_ifs with h
      · exact congrArg₂ List.cons (by simp [add_assoc]) ih
      · exact ih

/-- Empirical boundary (`LX-RKV-ATTN-2`): CUDA fast-arena bf16 SDPA, 512-slot padding, and Q-tiling
vs `refAttention` (`LX-RKV-ATTN-1`). Exact `ℝ` equivalence under unchanged `μ` and uniform gate is
proved in `fast_eq_ref_real`; finite-precision bf16 agreement (~3 significant digits, tolerance
class T3) is empirical / GPU-only. -/
def LX_RKV_ATTN_2_boundary : String :=
  "Empirical (GPU-only, LX-RKV-ATTN-2): fast_eq_ref_real proves exact R equivalence of the arena \
   path under unchanged mu, uniform gate, and masked padding; actual CUDA bf16 SDPA / Q-tiling \
   accuracy against LX-RKV-ATTN-1 is verified empirically at tolerance class T3."

/-- Empirical boundary (`UNT-ARENA-GPU`): CUDA fast-arena ephemeral causal mask, `q_len == 1`
decode, and compressed background gate `≤ 0` are GPU-only paths verified empirically via differential
boolean mask and fp32 tolerance tests against the CPU slow path. -/
def UNT_ARENA_GPU_boundary : String :=
  "Empirical (GPU-only, UNT-ARENA-GPU): CUDA fast-arena ephemeral causal mask, q_len == 1 decode, \
   and compressed background gate <= 0 are not exercised by CPU tests; validated empirically via \
   GPU differential mask (T0) and slow-path output tolerance (T2, 1e-5) checks."

/-! ## Section 3: Post-Compression `μ` Drift Refutation (`LX-RKV-ATTN-3`) -/

/-- Exact `μ`-drift identity (`LX-RKV-ATTN-3`, `ragged_kv.py:1195-1198, 1345-1496, 1870-1883`):
rebuilding `R(p̄)(k_rel(μ_old) + Ψ ⊙ μ_new)` shifts the convex combination by
`∑_i w_i R(pos_i)(μ_new - μ_old)`. -/
theorem drift_shift {M N C : ℕ} (ω : Fin M → ℝ) (w : Fin C → ℝ) (pos : Fin C → ℝ)
    (k : Fin C → RopeVec M N) (μOld μNew : RopeVec M N) (pbar : ℝ) (hw : ∑ i, w i = 1) :
    assembleKey ω (kRel ω w pos k μOld pbar) (psi ω w pos pbar) pbar μNew =
      (∑ i : Fin C, w i • rope ω (pos i) (k i)) +
        (∑ i : Fin C, w i • rope ω (pos i) (μNew - μOld)) := by
  unfold assembleKey
  rw [rope_add_vec, rope_kRel, dc_shift_eq ω w pos μNew pbar hw, ← Finset.sum_add_distrib,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← smul_add, ← smul_add, ← rope_add_vec, ← rope_add_vec]
  congr 2
  abel

/-- LX-RKV-ATTN-3 (refuted claim): Reconstructing `E' = R(p̄)(k_rel(μ_old) + Ψ ⊙ μ_new)` after an
`OnlineDCTracker` centroid update `μ_old ↦ μ_new` still satisfies the Zero-Breaker bound
`⟨q, E'⟩ ≤ max_i ⟨q, R(pos_i) k_i⟩`. -/
def LX_RKV_ATTN_3_stmt : Prop :=
  ∀ (M N C : ℕ) (ω : Fin M → ℝ) (w : Fin (C + 1) → ℝ) (pos : Fin (C + 1) → ℝ)
    (k : Fin (C + 1) → RopeVec M N) (μOld μNew q : RopeVec M N) (pbar : ℝ),
    IsProb w →
    ropeInner q (assembleKey ω (kRel ω w pos k μOld pbar) (psi ω w pos pbar) pbar μNew) ≤
      Finset.univ.sup' Finset.univ_nonempty (fun i => ropeInner q (rope ω (pos i) (k i)))

theorem LX_RKV_ATTN_3 : ¬ LX_RKV_ATTN_3_stmt := by
  intro h
  let w : Fin 1 → ℝ := fun _ => 1
  let pos : Fin 1 → ℝ := fun _ => 0
  let k : Fin 1 → RopeVec 0 1 := fun _ => (Fin.elim0, fun _ => 0)
  let μOld : RopeVec 0 1 := (Fin.elim0, fun _ => 0)
  let μNew : RopeVec 0 1 := (Fin.elim0, fun _ => 1)
  let q : RopeVec 0 1 := (Fin.elim0, fun _ => 1)
  have hw : IsProb w := ⟨fun _ => zero_le_one, by simp [w]⟩
  have hle := h 0 1 0 Fin.elim0 w pos k μOld μNew q 0 hw
  rw [drift_shift Fin.elim0 w pos k μOld μNew 0 hw.2] at hle
  simp [w, pos, k, μOld, μNew, q, ropeInner, rope] at hle
  linarith

/-! ## Section 4: CUDA-Graph Slot Mask vs Causal Position Mask (`LX-RKV-MASK-1`) -/

/-- Position-based causal visibility mask: slot `j` is visible iff unmasked (`bias j ≠ MASK`) and
`pos j ≤ t` (`ragged_kv.py:586, 811, 1279, 1707, 1721, 1890`). -/
def posMask (bias : ℕ → Option ℝ) (pos : ℕ → ℤ) (t : ℤ) (j : ℕ) : Bool :=
  (bias j).isSome && decide (pos j ≤ t)

/-- CUDA-graph static decode visibility mask: slot `j` is visible iff unmasked and `j ≤ qSlot`
(`hf_proxy.py:468-483`). -/
def graphMask (bias : ℕ → Option ℝ) (qSlot : ℕ) (j : ℕ) : Bool :=
  (bias j).isSome && decide (j ≤ qSlot)

/-- LX-RKV-MASK-1: Under the three arena preconditions — (h1) all pre-existing slots `[0, activeEnd)`
have `pos ≤ t`, (h2) scratch slots `j ≥ activeEnd + decodeLen` are masked (`bias j = none`), and
(h3/h4) decoded slots `[activeEnd, activeEnd + decodeLen)` contain `qSlot` in strictly increasing
position order with `pos qSlot = t` — the CUDA-graph index mask equals the causal position mask. -/
def LX_RKV_MASK_1_stmt : Prop :=
  ∀ (activeEnd decodeLen qSlot j : ℕ) (t : ℤ) (bias : ℕ → Option ℝ) (pos : ℕ → ℤ),
    (∀ i < activeEnd, pos i ≤ t) →
    (∀ i, activeEnd + decodeLen ≤ i → bias i = none) →
    activeEnd ≤ qSlot →
    qSlot < activeEnd + decodeLen →
    (∀ i, activeEnd ≤ i → i < activeEnd + decodeLen → (pos i ≤ t ↔ i ≤ qSlot)) →
    graphMask bias qSlot j = posMask bias pos t j

theorem LX_RKV_MASK_1 : LX_RKV_MASK_1_stmt := by
  intro activeEnd decodeLen qSlot j t bias pos h1 h2 hlo hhi hord
  unfold graphMask posMask
  by_cases hpre : j < activeEnd
  · have hp : pos j ≤ t := h1 j hpre
    have hj : j ≤ qSlot := by omega
    simp [hp, hj]
  · by_cases hdec : j < activeEnd + decodeLen
    · have hiff := hord j (by omega) hdec
      simp [hiff]
    · have hnone : bias j = none := h2 j (by omega)
      simp [hnone]

theorem LX_RKV_MASK_1_nonvacuous :
    ∃ (activeEnd decodeLen qSlot _ : ℕ) (t : ℤ) (bias : ℕ → Option ℝ) (pos : ℕ → ℤ),
      (∀ i < activeEnd, pos i ≤ t) ∧
      (∀ i, activeEnd + decodeLen ≤ i → bias i = none) ∧
      activeEnd ≤ qSlot ∧
      qSlot < activeEnd + decodeLen ∧
      (∀ i, activeEnd ≤ i → i < activeEnd + decodeLen → (pos i ≤ t ↔ i ≤ qSlot)) := by
  refine ⟨0, 1, 0, 0, 0, (fun i => if i = 0 then some 0 else none), (fun i => (i : ℤ)),
    fun _ h => by omega, fun i hi => ?_, le_rfl, Nat.zero_lt_one, fun i _ hlt => ?_⟩
  · have hne : i ≠ 0 := by omega
    simp [hne]
  · have hi0 : i = 0 := by omega
    subst hi0
    simp

/-! ## Section 5: Compressed Background Gate (`LX-RKV-GATE-1` main + refute) -/

/-- Clamped background gate `g' = min(0, g)` (`ragged_kv.py:1136-1155`). -/
def setGate (g : ℝ) : ℝ := min 0 g

/-- LX-RKV-GATE-1 (main): `setGate g ≤ 0`, so compressed background gating never raises logits. -/
def LX_RKV_GATE_1_stmt : Prop :=
  ∀ (g ℓ : ℝ), setGate g ≤ 0 ∧ ℓ + setGate g ≤ ℓ

theorem LX_RKV_GATE_1 : LX_RKV_GATE_1_stmt := fun g ℓ => by
  have hle : setGate g ≤ 0 := min_le_left 0 g
  exact ⟨hle, by linarith⟩

/-- In-place bf16 bias update `bf16(f32(b) + δ)` performed by `set_compressed_background_gate`
(`ragged_kv.py:1145-1150`). -/
def bf16GateAdd (b : UInt16) (δ : Float32) : UInt16 :=
  Lux.Exec.Float.f32BitsToBf16Bits
    ((Float32.ofBits (Lux.Exec.Float.bf16BitsToF32Bits b) + δ).toBits)

/-- Concrete bf16 non-reversibility witness: `b = 0x3F81` (`1 + 2^-7`), `δ = +16.0` (`0x41800000`),
`-δ = -16.0` (`0xC1800000`): `bf16(bf16(b + 16) - 16) = 0x3F80` (`1.0`) `≠ 0x3F81`. -/
theorem bf16GateAdd_not_reversible_witness :
    bf16GateAdd (bf16GateAdd 0x3F81 (Float32.ofBits 0x41800000)) (Float32.ofBits 0xC1800000) =
      0x3F80 := by
  decide +kernel

/-- Secondary defect (`ragged_kv.py:584-587, 873-876, 1884-1885`): slots appended to the arena
after `set_compressed_background_gate(g)` carry `logM + τ2` (ungated) whereas the exact path adds
`setGate g`, so the two paths diverge whenever `g < 0`. -/
theorem ungated_new_slot_div (logM τ2 g : ℝ) (hg : g < 0) :
    logM + τ2 ≠ logM + τ2 + setGate g := by
  unfold setGate
  rw [min_eq_right hg.le]
  linarith

/-- LX-RKV-GATE-1 (refuted claim): In-place bf16 gate updates are reversible: adding `δ` and then
adding `-δ` in bf16 always recovers the original bf16 bias bit pattern. -/
def LX_RKV_GATE_1_refute_stmt : Prop :=
  ∀ (b : UInt16) (δ : Float32), bf16GateAdd (bf16GateAdd b δ) (-δ) = b

theorem LX_RKV_GATE_1_refute : ¬ LX_RKV_GATE_1_refute_stmt := by
  intro h
  have h1 := h 0x3F81 (Float32.ofBits 0x41800000)
  have hneg : -(Float32.ofBits 0x41800000) = Float32.ofBits 0xC1800000 := by decide +kernel
  rw [hneg, bf16GateAdd_not_reversible_witness] at h1
  exact absurd h1 (by decide)

/-! ## Section 6: Path-A Semantic Score Sign Defect (`LX-RKV-SEM-1`) -/

/-- Sign-fixed semantic rotation identity (`LX-RKV-SEM-1`, map D2):
`⟨q, R(p̄ - t) k⟩ = ⟨R(t) q, R(p̄) k⟩`. -/
theorem LX_RKV_SEM_1_fixed {M N : ℕ} (ω : Fin M → ℝ) (q k : RopeVec M N) (t pbar : ℝ) :
    ropeInner q (rope ω (pbar - t) k) = ropeInner (rope ω t q) (rope ω pbar k) :=
  (ropeInner_rope_rel ω t pbar q k).symm

/-- LX-RKV-SEM-1 (refuted claim): The code's conjugate rotation `⟨q, R(t - p̄) k⟩`
(`ragged_kv.py:1498-1584`) equals the attention-consistent rotated dot product
`⟨R(t) q, R(p̄) k⟩`. -/
def LX_RKV_SEM_1_stmt : Prop :=
  ∀ (M N : ℕ) (ω : Fin M → ℝ) (q k : RopeVec M N) (t pbar : ℝ),
    ropeInner q (rope ω (t - pbar) k) = ropeInner (rope ω t q) (rope ω pbar k)

theorem LX_RKV_SEM_1 : ¬ LX_RKV_SEM_1_stmt := by
  intro h
  let ω : Fin 1 → ℝ := fun _ => 1
  let q : RopeVec 1 0 := (fun _ => (1 : ℂ), Fin.elim0)
  let k : RopeVec 1 0 := (fun _ => Complex.I, Fin.elim0)
  have heq := h 1 0 ω q k (Real.pi / 2) 0
  have hpi : Complex.exp (Complex.I * ((Real.pi / 2 : ℝ) : ℂ)) = Complex.I := by
    rw [mul_comm]
    simpa [div_eq_mul_inv] using Complex.exp_pi_div_two_mul_I
  simp only [ropeInner, rope, rotC, ω, q, k, Finset.univ_unique, Fin.default_eq_zero,
    Finset.sum_singleton, Finset.univ_eq_empty, Finset.sum_empty, add_zero, sub_zero,
    mul_one, Complex.ofReal_zero, one_mul, hpi] at heq
  simp [Complex.I_mul_I] at heq
  norm_num at heq

/-! ## Section 7: Length-Scaled Background Gate (`LX-ER-GATE-1`) -/

/-- Target background mass `T = max(1, frac · max(64, R))` (`evidence_refresh.py:379-403`). -/
def bgGateTarget (R : ℕ) (frac : ℝ) : ℝ :=
  max 1 (frac * max 64 (R : ℝ))

/-- `compute_length_scaled_bg_gate(N, R; min_gate, frac, mpe)` (`LX-ER-GATE-1`,
`torch_core/evidence_refresh.py:379-403`). -/
noncomputable def bgGate (N R : ℕ) (minGate frac : ℝ) (mpe : Option ℝ) : ℝ :=
  let T := bgGateTarget R frac
  let needed0 := -Real.log (max 1 ((max 1 (N : ℝ)) / T))
  let extra := match mpe with
    | none => 0
    | some m =>
      if 0 < m ∧ m < (N : ℝ) then
        min 30 (10 * Real.logb 2 (max 1 ((N : ℝ) / m)) + 8)
      else 0
  min minGate (needed0 - extra)

/-- LX-ER-GATE-1: `bgGate` is always `≤ minGate` (hence `≤ 0` whenever `minGate ≤ 0`), and for
every `N ≥ 1` satisfies the token-mass bound `N · exp(bgGate) ≤ max(1, frac · max(64, R))`. -/
def LX_ER_GATE_1_stmt : Prop :=
  ∀ (N R : ℕ) (minGate frac : ℝ) (mpe : Option ℝ),
    1 ≤ N →
    bgGate N R minGate frac mpe ≤ minGate ∧
      (minGate ≤ 0 → bgGate N R minGate frac mpe ≤ 0) ∧
      (N : ℝ) * Real.exp (bgGate N R minGate frac mpe) ≤ bgGateTarget R frac

theorem LX_ER_GATE_1 : LX_ER_GATE_1_stmt := by
  intro N R minGate frac mpe hN
  have hle_mg : bgGate N R minGate frac mpe ≤ minGate := min_le_left _ _
  refine ⟨hle_mg, fun hmg => le_trans hle_mg hmg, ?_⟩
  set T := bgGateTarget R frac
  have hT_ge1 : (1 : ℝ) ≤ T := le_max_left 1 _
  have hT_pos : (0 : ℝ) < T := lt_of_lt_of_le zero_lt_one hT_ge1
  have hN_ge1 : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  have hN_pos : (0 : ℝ) < (N : ℝ) := lt_of_lt_of_le zero_lt_one hN_ge1
  set needed0 := -Real.log (max 1 ((max 1 (N : ℝ)) / T))
  have hgate_le : bgGate N R minGate frac mpe ≤ needed0 := by
    unfold bgGate
    refine le_trans (min_le_right _ _) ?_
    cases mpe with
    | none => simp [needed0, T]
    | some m =>
      dsimp only
      split_ifs with h
      · have hlog_nn : 0 ≤ Real.logb 2 (max 1 ((N : ℝ) / m)) :=
          Real.logb_nonneg (by norm_num) (le_max_left 1 _)
        have hmin_nn : (0 : ℝ) ≤ min 30 (10 * Real.logb 2 (max 1 ((N : ℝ) / m)) + 8) :=
          le_min (by norm_num) (by linarith)
        change needed0 - min 30 (10 * Real.logb 2 (max 1 ((N : ℝ) / m)) + 8) ≤ needed0
        linarith
      · simp [needed0, T]
  have harg_pos : (0 : ℝ) < max 1 ((max 1 (N : ℝ)) / T) :=
    lt_of_lt_of_le zero_lt_one (le_max_left 1 _)
  have hdiv_le : (N : ℝ) / T ≤ max 1 ((max 1 (N : ℝ)) / T) := by
    rw [max_eq_right hN_ge1]
    exact le_max_right 1 _
  have hexp_le : Real.exp (bgGate N R minGate frac mpe) ≤ T / (N : ℝ) := by
    calc Real.exp (bgGate N R minGate frac mpe)
        ≤ Real.exp needed0 := Real.exp_le_exp.2 hgate_le
      _ = (max 1 ((max 1 (N : ℝ)) / T))⁻¹ := by
          simp only [needed0, Real.exp_neg, Real.exp_log harg_pos]
      _ ≤ ((N : ℝ) / T)⁻¹ := inv_anti₀ (div_pos hN_pos hT_pos) hdiv_le
      _ = T / (N : ℝ) := inv_div (N : ℝ) T
  calc (N : ℝ) * Real.exp (bgGate N R minGate frac mpe)
      ≤ (N : ℝ) * (T / (N : ℝ)) := mul_le_mul_of_nonneg_left hexp_le hN_pos.le
    _ = T := mul_div_cancel₀ T hN_pos.ne'

theorem LX_ER_GATE_1_nonvacuous :
    ∃ (N _ : ℕ) (_ _ : ℝ) (_ : Option ℝ), 1 ≤ N :=
  ⟨1, 768, -6, 0.002, none, le_rfl⟩

/-! ## Registry (11 obligation rows) -/

open Lux.Registry in
def registry : List Entry := [
  { id := "LX-AR-FULL-7", decl := ``fullAttn, status := .exec,
    source := "engine/attention_ref.py:12-60",
    note := "Full FP64/R attention reference with GQA and optional sink; softmaxWithSink_shift_invariant proves shift invariance." },
  { id := "LX-AR-RAGGED-8", decl := ``LX_AR_RAGGED_8, stmt? := ``LX_AR_RAGGED_8_stmt,
    status := .proved,
    source := "engine/attention_ref.py:63-183",
    note := "Proves exp(l + log m) = m * exp(l) and raggedAttnList = fullAttnList whenever all closed blocks are Tier 0 (RAW)." },
  { id := "LX-RKV-ATTN-1", decl := ``refAttention, status := .exec,
    source := "torch_core/ragged_kv.py:1609-1646, 1810-1956",
    note := "Exact FP32/R reference attention over causal raw segments, causal compressed slots, and optional sink." },
  { id := "LX-RKV-ATTN-2", decl := ``LX_RKV_ATTN_2_boundary, status := .recorded,
    source := "torch_core/ragged_kv.py:1648-1731, 1185-1343",
    note := "Empirical GPU-only bf16 SDPA / Q-tiling path (fast_eq_ref_real proves exact R equivalence under unchanged mu and uniform gate)." },
  { id := "UNT-ARENA-GPU", decl := ``UNT_ARENA_GPU_boundary, status := .recorded,
    source := "torch_core/ragged_kv.py:1649-1808",
    note := "Empirical GPU-only arena fast-path ephemeral mask, q_len == 1 decode, and background gate validation boundary." },
  { id := "LX-RKV-ATTN-3", decl := ``LX_RKV_ATTN_3, stmt? := ``LX_RKV_ATTN_3_stmt,
    status := .refuted,
    source := "torch_core/ragged_kv.py:1195-1198, 1345-1496, 1733-1808, 1870-1883; retrofit/hf_proxy.py:572-578",
    note := "Proves drift_shift and refutes Zero-Breaker after mu update with concrete counterexample mu_old = 0, mu_new = 1, k = 0, q = 1." },
  { id := "LX-RKV-MASK-1", decl := ``LX_RKV_MASK_1, stmt? := ``LX_RKV_MASK_1_stmt,
    nonvacuous? := ``LX_RKV_MASK_1_nonvacuous, status := .proved,
    source := "torch_core/ragged_kv.py:586, 811, 1279, 1707, 1721, 1890; retrofit/hf_proxy.py:468-483",
    note := "Proves CUDA-graph slot-index mask equals causal position mask under the three arena preconditions." },
  { id := "LX-RKV-GATE-1", decl := ``LX_RKV_GATE_1, stmt? := ``LX_RKV_GATE_1_stmt,
    status := .proved,
    source := "torch_core/ragged_kv.py:1136-1155, 2105-2108",
    note := "Proves setGate g = min(0, g) <= 0, so compressed background gating only lowers logits." },
  { id := "LX-RKV-GATE-1", role := "refute", decl := ``LX_RKV_GATE_1_refute,
    stmt? := ``LX_RKV_GATE_1_refute_stmt, status := .refuted,
    source := "torch_core/ragged_kv.py:584-587, 873-876, 1136-1155, 1884-1885",
    note := "Refutes bf16 reversibility via witness b = 0x3F81, delta = +16.0 -> 0x3F80 != 0x3F81; ungated_new_slot_div proves new-slot divergence for g < 0." },
  { id := "LX-RKV-SEM-1", decl := ``LX_RKV_SEM_1, stmt? := ``LX_RKV_SEM_1_stmt,
    status := .refuted,
    source := "torch_core/ragged_kv.py:1498-1584; retrofit/hf_proxy.py:593",
    note := "Refutes conjugate rotation R(t - pbar) with t = pi/2, pbar = 0, q = 1, k = i (-1 != 1); LX_RKV_SEM_1_fixed proves R(pbar - t)." },
  { id := "LX-ER-GATE-1", decl := ``LX_ER_GATE_1, stmt? := ``LX_ER_GATE_1_stmt,
    nonvacuous? := ``LX_ER_GATE_1_nonvacuous, status := .proved,
    source := "torch_core/evidence_refresh.py:379-403",
    note := "Proves bgGate <= minGate, minGate <= 0 -> bgGate <= 0, and N * exp(bgGate) <= max(1, frac * max(64, R)) for all N >= 1." }
]

end Lux.Spec.Attention

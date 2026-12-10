import Mathlib.Analysis.Convex.Hull
import Photon.Bridge
import Lux.Spec.Basic
import Lux.Spec.Rope
import Lux.Spec.DualSlot
import Lux.Exec.SpecDecode
import Lux.Registry.Types

/-!
# PHOTON–Lux Bridge Claims (`Lux.Spec.PhotonBridgeClaims`)

Covers all 10 `LX-PH-*` obligation rows comparing Lux (`D:/works/photon-r`) against the PHOTON
paper (`Photon.Bridge`):

- `LX-PH-3` (`proved`): Semigroup parent convex average, parent index partition `b // G`
  (`Photon.Bridge.luxParent`), and center-independent RoPE parent lifting.
- `LX-PH-4` (`exec`): Disjoint-tier Lux slot accounting (`luxSlots`) vs PHOTON HierGen stacked
  accounting (`photonStacked3`).
- `LX-PH-5` (`proved`): Dual-slot complementary mass conservation `m1 + m2 = C_b`.
- `LX-PH-6` (`exec`): Dynamic Raw restoration (`promoteToRaw`) and demotion (`demoteOld`) state
  machine.
- `LX-PH-7` (`exec`): Bottom-up decode/prefill KV update from actual tokens (`luxDecodeUpdate`).
- `LX-PH-12` (`exec`): Chunked prefill over input token chunks (`luxPrefill`).
- `LX-PH-14` (`exec`): Lux GPU-resident compression ratio definition (`luxRatio`).
- `LX-PH-15` (`proved`): Speculative decoding losslessness w.r.t. Lux greedy `K = 1`
  (`Lux.Exec.SpecDecode.spec_eq_greedy`).
- `LX-PH-16` (`proved`): Zero-Breaker identity as a convex-combination attention-score upper bound.
- `LX-PH-17` (`interface`): Explicit shared discrete bridge surface (`SharedBridgeSurface`) linking
  Lux / Rust v1.0 to `Photon.Bridge`.
-/

namespace Lux.Spec.PhotonBridgeClaims

open Finset Lux.Spec Lux.Spec.Rope Lux.Spec.DualSlot Photon.Bridge

/-! ## LX-PH-3: Semigroup parent compaction & index partition -/

/-- Mass-weighted convex parent average over `G` child vectors in `ℝ^D`
(`torch_core/semigroup_compactor.py:140-189`). -/
noncomputable def luxParentAvg {G D : ℕ} (m : Fin G → ℝ) (k : Fin G → Fin D → ℝ) : Fin D → ℝ :=
  ∑ c : Fin G, (m c / ∑ c' : Fin G, m c') • k c

/-- Mass-weighted relative-phase parent key `∑ (m_c / Σm) • R(p̄_c - p̄_P) k_c`. -/
noncomputable def luxParentRope {M N G : ℕ} (ω : Fin M → ℝ) (m : Fin G → ℝ)
    (pbar : Fin G → ℝ) (k : Fin G → RopeVec M N) (pbarP : ℝ) : RopeVec M N :=
  ∑ c : Fin G, (m c / ∑ c' : Fin G, m c') • rope ω (pbar c - pbarP) (k c)

/-- LX-PH-3: For positive child masses `m` on `G + 1` leaves,
1. `luxParentAvg m k ∈ convexHull ℝ (Set.range k)`;
2. every leaf block `b` lies in its parent's contiguous block range
   `[luxParent (G + 1) b * (G + 1), (luxParent (G + 1) b + 1) * (G + 1))`;
3. lifting the composed parent key by `R(p̄_P)` equals `∑ (m_c / Σm) • R(p̄_c) k_c` (independent of
   how `p̄_P` is chosen). -/
def LX_PH_3_stmt : Prop :=
  ∀ (G D M N b : ℕ) (m : Fin (G + 1) → ℝ) (k : Fin (G + 1) → Fin D → ℝ)
    (ω : Fin M → ℝ) (pbar : Fin (G + 1) → ℝ) (kr : Fin (G + 1) → RopeVec M N) (pbarP : ℝ),
    (∀ c : Fin (G + 1), 0 < m c) →
    luxParentAvg m k ∈ convexHull ℝ (Set.range k) ∧
      b ∈ Finset.Ico (luxParent (G + 1) b * (G + 1)) ((luxParent (G + 1) b + 1) * (G + 1)) ∧
      rope ω pbarP (luxParentRope ω m pbar kr pbarP) =
        ∑ c : Fin (G + 1), (m c / ∑ c' : Fin (G + 1), m c') • rope ω (pbar c) (kr c)

theorem LX_PH_3 : LX_PH_3_stmt := by
  intro G D M N b m k ω pbar kr pbarP hm
  have hsumPos : 0 < ∑ c' : Fin (G + 1), m c' :=
    Finset.sum_pos (fun c _ => hm c) Finset.univ_nonempty
  have hmem : luxParentAvg m k ∈ convexHull ℝ (Set.range k) := by
    unfold luxParentAvg
    refine (convex_convexHull ℝ (Set.range k)).sum_mem
      (fun c _ => div_nonneg (hm c).le hsumPos.le) ?_
      (fun c _ => subset_convexHull ℝ (Set.range k) ⟨c, rfl⟩)
    rw [← Finset.sum_div, div_self hsumPos.ne']
  have hidx : b ∈ Finset.Ico (luxParent (G + 1) b * (G + 1))
      ((luxParent (G + 1) b + 1) * (G + 1)) := by
    rw [Finset.mem_Ico]
    unfold luxParent
    have hmod : b % (G + 1) < G + 1 := Nat.mod_lt b (Nat.succ_pos G)
    have hdiv : b / (G + 1) * (G + 1) + b % (G + 1) = b := Nat.div_add_mod' b (G + 1)
    rw [add_mul, one_mul]
    omega
  have hlift : rope ω pbarP (luxParentRope ω m pbar kr pbarP) =
      ∑ c : Fin (G + 1), (m c / ∑ c' : Fin (G + 1), m c') • rope ω (pbar c) (kr c) := by
    unfold luxParentRope
    rw [rope_sum]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [rope_smul, rope_add, add_sub_cancel]
  exact ⟨hmem, hidx, hlift⟩

theorem LX_PH_3_nonvacuous :
    ∃ (G D M N _b : ℕ) (m : Fin (G + 1) → ℝ) (_ : Fin (G + 1) → Fin D → ℝ)
      (_ : Fin M → ℝ) (_ : Fin (G + 1) → ℝ) (_ : Fin (G + 1) → RopeVec M N) (_ : ℝ),
      ∀ c : Fin (G + 1), 0 < m c :=
  ⟨0, 0, 0, 0, 0, fun _ => 1, fun _ => Fin.elim0, Fin.elim0, fun _ => 0,
    fun _ => (Fin.elim0, Fin.elim0), 0, fun _ => zero_lt_one⟩

/-! ## LX-PH-4: Disjoint-tier Lux KV slot accounting vs PHOTON HierGen stacked accounting -/

/-- Lux resident KV slots under `EngineBudget.tier_costs = (1, 1/4, 1/16, 1/64)`
(`retrofit/config.py:188-194, 205-219`): each token sits in a single tier. -/
def luxSlots (sink recent n1 n2 n3 : ℕ) : ℚ :=
  (sink : ℚ) + (recent : ℚ) + (n1 : ℚ) / 4 + (n2 : ℚ) / 16 + (n3 : ℚ) / 64

/-- PHOTON HierGen 3-level stacked count `T/4 + T/16 + T/64` for `C = (4, 4, 4)`. -/
def photonStacked3 (T : ℕ) : ℚ :=
  (T : ℚ) / 4 + (T : ℚ) / 16 + (T : ℚ) / 64

theorem luxSlots_example : luxSlots 4 128 0 0 4096 = 196 := by
  norm_num [luxSlots]

theorem luxSlots_tier3_vs_stacked (T : ℕ) :
    luxSlots 0 0 0 0 T = (T : ℚ) / 64 ∧ photonStacked3 T = 21 * (T : ℚ) / 64 := by
  unfold luxSlots photonStacked3
  constructor <;> ring

/-! ## LX-PH-5: Dual-Slot complementary mass conservation -/

/-- LX-PH-5: Complementary mass conservation `m1 + m2 = C_b` holds identically for any `α` and for
`Lux.Spec.DualSlot.dualSlot` over `ℝ`. -/
def LX_PH_5_stmt : Prop :=
  ∀ (n : ℕ) (x α : Fin (n + 2) → ℝ) (τ : ℝ),
    0 < τ →
    (∑ j : Fin (n + 2), (1 - α j)) + (∑ j : Fin (n + 2), α j) = ((n + 2 : ℕ) : ℝ) ∧
      (dualSlot x τ).m1 + (dualSlot x τ).m2 = ((n + 2 : ℕ) : ℝ)

theorem LX_PH_5 : LX_PH_5_stmt := by
  intro n x α τ hτ
  constructor
  · rw [← Finset.sum_add_distrib]
    simp
  · exact (DS_INV_1 n x τ hτ).2.1

theorem LX_PH_5_nonvacuous :
    ∃ (n : ℕ) (_ _ : Fin (n + 2) → ℝ) (τ : ℝ), 0 < τ :=
  ⟨0, fun _ => 0, fun _ => 0, 1, zero_lt_one⟩

/-! ## LX-PH-6: Dynamic Raw restoration and demotion state machine -/

/-- Block residence tier in Lux's active runtime (`ragged_kv.py:1038-1085`). -/
inductive Tier where
  | raw
  | t2
  deriving DecidableEq, Repr

/-- Abstract tier/backing/parent-mask state for `promote_to_raw` and `demote_old`. -/
structure TierState where
  nBlocks : ℕ
  groupSize : ℕ
  tier : ℕ → Tier
  backing : ℕ → Bool
  parentMasked : ℕ → Bool

/-- `promote_to_raw(b)`: succeeds iff `b < nBlocks` and CPU backing is present, setting block `b`
to `.raw` and masking parent `b // G` in the arena. -/
def promoteToRaw (s : TierState) (b : ℕ) : Option TierState :=
  if b < s.nBlocks && s.backing b then
    some { s with
      tier := fun i => if i = b then .raw else s.tier i
      parentMasked := fun p => if p = luxParent s.groupSize b then true else s.parentMasked p }
  else none

/-- Demote blocks older than `recentBlocks` from raw to tier 2. -/
def demoteOld (s : TierState) (recentBlocks : ℕ) : TierState :=
  { s with tier := fun i => if i + recentBlocks < s.nBlocks then .t2 else s.tier i }

theorem promoteToRaw_none_of_no_backing (s : TierState) (b : ℕ) (h : s.backing b = false) :
    promoteToRaw s b = none := by
  simp [promoteToRaw, h]

theorem promoteToRaw_some_spec (s s' : TierState) (b : ℕ)
    (h : promoteToRaw s b = some s') :
    b < s.nBlocks ∧ s.backing b = true ∧ s'.tier b = .raw ∧
      s'.parentMasked (luxParent s.groupSize b) = true := by
  unfold promoteToRaw at h
  split_ifs at h with cond
  cases h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at cond
  exact ⟨cond.1, cond.2, by simp, by simp⟩

/-! ## LX-PH-7 & LX-PH-12: Bottom-up actual-KV update and chunked prefill -/

/-- Minimal KV stream bookkeeping for `append_kv` + `finalize_demotions` (`hf_proxy.py:572-581`,
`ragged_kv.py:387, 1038-1053`, `engine/runtime.py:133-154`). -/
structure KVStreamState (Tok : Type) where
  recentWindow : ℕ
  blockSize : ℕ
  rawTokens : List Tok
  closedBlocks : ℕ
  compressedBlocks : ℕ
  deriving DecidableEq, Repr

/-- Append actual model KV tokens (`append_kv` with `defer_demote=True`). -/
def appendActualKV {Tok : Type} (st : KVStreamState Tok) (toks : List Tok) : KVStreamState Tok :=
  let all := st.rawTokens ++ toks
  let closed := if st.blockSize = 0 then 0 else all.length / st.blockSize
  { st with rawTokens := all, closedBlocks := closed }

/-- Demote closed blocks outside `max(1, recentWindow / blockSize)` (`finalize_demotions`). -/
def finalizeDemotions {Tok : Type} (st : KVStreamState Tok) : KVStreamState Tok :=
  let keep := if st.blockSize = 0 then 0 else max 1 (st.recentWindow / st.blockSize)
  { st with compressedBlocks := st.closedBlocks - keep }

/-- Bottom-up decode/prefill update from actual model KV (`LX-PH-7`): append then demote old
blocks. Unlike PHOTON RecGen, no decoder-side reconstruction is used. -/
def luxDecodeUpdate {Tok : Type} (st : KVStreamState Tok) (toks : List Tok) : KVStreamState Tok :=
  finalizeDemotions (appendActualKV st toks)

/-- Partition `xs` into contiguous chunks of size `chunkSize` (non-recursive). -/
def splitChunks {α : Type} (chunkSize : ℕ) (xs : List α) : List (List α) :=
  if chunkSize = 0 then []
  else
    let nChunks := (xs.length + chunkSize - 1) / chunkSize
    (List.range nChunks).map fun i => (xs.drop (i * chunkSize)).take chunkSize

/-- Lux chunked prefill (`LX-PH-12`, default `chunkSize = 512`): fold `luxDecodeUpdate` across
fixed-size token chunks of `prompt`. -/
def luxPrefill {Tok : Type} (chunkSize : ℕ) (init : KVStreamState Tok) (prompt : List Tok) :
    KVStreamState Tok :=
  (splitChunks chunkSize prompt).foldl luxDecodeUpdate init

/-! ## LX-PH-14: Lux GPU-resident compression ratio metric -/

/-- Lux compression ratio metric (`README.md:25, 167`): total tokens divided by GPU-resident slots
(CPU backing and leaf records excluded; not directly comparable to PHOTON's stacked KV GiB). -/
def luxRatio (nTokens residentSlots : ℕ) : ℚ :=
  (nTokens : ℚ) / (residentSlots : ℚ)

theorem luxRatio_v08_example :
    |luxRatio 1052708 1786 - (5894 : ℚ) / 10| < 1 / 10 := by
  norm_num [luxRatio]

/-! ## LX-PH-15: Speculative decoding losslessness w.r.t. Lux greedy `K = 1` -/

/-- LX-PH-15: Under the pure deterministic target model with the EOS fix (or no EOS), Lux
draft-and-verify speculative decoding emits the exact same token sequence as greedy `K = 1`
decoding, for every drafter. -/
def LX_PH_15_stmt : Prop :=
  ∀ (f : List Nat → Nat) (draft : List Nat → List Nat)
    (fixes : Lux.Contract.Divergence.Fixes) (eos : Option Nat) (n : Nat) (ctx : List Nat),
    (fixes .eosInAccepted = true ∨ eos = none) →
    Lux.Exec.SpecDecode.specDecode f draft fixes eos n ctx =
      Lux.Exec.SpecDecode.greedy f eos n ctx

theorem LX_PH_15 : LX_PH_15_stmt :=
  fun f draft fixes eos n ctx hfix =>
    Lux.Exec.SpecDecode.spec_eq_greedy f draft fixes eos hfix n ctx

theorem LX_PH_15_nonvacuous :
    ∃ (_ : List Nat → Nat) (_ : List Nat → List Nat)
      (fixes : Lux.Contract.Divergence.Fixes) (eos : Option Nat) (_ : Nat) (_ : List Nat),
      fixes .eosInAccepted = true ∨ eos = none :=
  ⟨fun _ => 0, fun _ => [], Lux.Contract.Divergence.fixed, none, 1, [], Or.inr rfl⟩

/-! ## LX-PH-16: Zero-Breaker as a convex-combination attention-score identity -/

/-- Dot product on `Fin D → ℝ`. -/
def dotR {D : ℕ} (x y : Fin D → ℝ) : ℝ :=
  ∑ j : Fin D, x j * y j

/-- LX-PH-16: For any simplex weights `w` on `n + 1` keys in `ℝ^D`, the query inner product with
the convex combination `∑ w_i • k_i` never exceeds `max_i ⟨q, k_i⟩`. This holds by construction
of any convex combination and is unrelated to PHOTON. -/
def LX_PH_16_stmt : Prop :=
  ∀ (n D : ℕ) (w : Fin (n + 1) → ℝ) (q : Fin D → ℝ) (k : Fin (n + 1) → Fin D → ℝ),
    IsProb w →
    dotR q (∑ i : Fin (n + 1), w i • k i) ≤
      Finset.univ.sup' Finset.univ_nonempty (fun i => dotR q (k i))

theorem LX_PH_16 : LX_PH_16_stmt := by
  intro n D w q k hw
  set M := Finset.univ.sup' Finset.univ_nonempty (fun i => dotR q (k i))
  have hlin : dotR q (∑ i : Fin (n + 1), w i • k i) =
      ∑ i : Fin (n + 1), w i * dotR q (k i) := by
    unfold dotR
    calc ∑ j : Fin D, q j * (∑ i : Fin (n + 1), w i • k i) j
        = ∑ j : Fin D, ∑ i : Fin (n + 1), w i * (q j * k i j) := by
          refine Finset.sum_congr rfl fun j _ => ?_
          simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => by ring
      _ = ∑ i : Fin (n + 1), ∑ j : Fin D, w i * (q j * k i j) := Finset.sum_comm
      _ = ∑ i : Fin (n + 1), w i * ∑ j : Fin D, q j * k i j := by
          refine Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
  rw [hlin]
  calc ∑ i : Fin (n + 1), w i * dotR q (k i)
      ≤ ∑ i : Fin (n + 1), w i * M :=
        Finset.sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_left (Finset.le_sup' (fun t => dotR q (k t)) (Finset.mem_univ i))
            (hw.1 i)
    _ = (∑ i : Fin (n + 1), w i) * M := (Finset.sum_mul _ _ _).symm
    _ = M := by rw [hw.2, one_mul]

theorem LX_PH_16_nonvacuous :
    ∃ (n D : ℕ) (w : Fin (n + 1) → ℝ) (_ : Fin D → ℝ) (_ : Fin (n + 1) → Fin D → ℝ),
      IsProb w :=
  ⟨0, 0, fun _ => 1, Fin.elim0, fun _ => Fin.elim0, ⟨fun _ => zero_le_one, by simp⟩⟩

/-! ## LX-PH-17: Shared discrete bridge surface between PHOTON and Lux / Rust v1.0 -/

/-- Explicit interface enumerating the three discrete surfaces where PHOTON (`Photon.Bridge`)
overlaps Lux and the Rust v1.0 port:
1. index partition (`unitOf`, `luxParent`),
2. contiguous token spans (`span0`),
3. completed-unit KV accounting (`unitsDone`, `kvStacked`, `kvTop`, with the disjoint-vs-stacked
   caveat of `LX-PH-4`).
Learned encoders/decoders, `L_rec`, HierGen, and RecGen are outside this surface. -/
structure SharedBridgeSurface where
  chunkLengths : ℕ → ℕ
  levels : ℕ
  tokens : ℕ

/-- Level-`l` unit index of token `b` on `SharedBridgeSurface`. -/
def SharedBridgeSurface.unit (s : SharedBridgeSurface) (l b : ℕ) : ℕ :=
  Photon.Bridge.unitOf s.chunkLengths l b

/-- Contiguous token span of level-`l` unit `g` on `SharedBridgeSurface`. -/
def SharedBridgeSurface.span (s : SharedBridgeSurface) (l g : ℕ) : Finset ℕ :=
  Photon.Bridge.span0 s.chunkLengths l g

/-- Completed level-`l` units after `s.tokens` tokens. -/
def SharedBridgeSurface.completedUnits (s : SharedBridgeSurface) (l : ℕ) : ℕ :=
  Photon.Bridge.unitsDone s.chunkLengths l s.tokens

/-- Stacked (HierGen) vs top-level (RecGen) completed-unit counts on `SharedBridgeSurface`. -/
def SharedBridgeSurface.kvCounts (s : SharedBridgeSurface) : ℕ × ℕ :=
  (Photon.Bridge.kvStacked s.chunkLengths s.levels s.tokens,
   Photon.Bridge.kvTop s.chunkLengths s.levels s.tokens)

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "LX-PH-3", decl := ``LX_PH_3, stmt? := ``LX_PH_3_stmt,
    nonvacuous? := ``LX_PH_3_nonvacuous, status := .proved,
    source := "docs/architecture_and_internals.md:36-38, 102; torch_core/semigroup_compactor.py:1-18, 30-76, 101-189; torch_core/ragged_kv.py:1077-1080",
    note := "Proves luxParentAvg in convexHull, leaf index membership in parent Ico via Photon.Bridge.luxParent, and center-independent RoPE parent lifting." },
  { id := "LX-PH-4", decl := ``luxSlots, status := .exec,
    source := "retrofit/config.py:188-194, 205-219",
    note := "Exact rational disjoint-tier slot accounting vs PHOTON 3-level stacked count (luxSlots_example, luxSlots_tier3_vs_stacked)." },
  { id := "LX-PH-5", decl := ``LX_PH_5, stmt? := ``LX_PH_5_stmt,
    nonvacuous? := ``LX_PH_5_nonvacuous, status := .proved,
    source := "docs/architecture_and_internals.md:39; core/dual_slot.py:4-10, 42-84; torch_core/adapter.py:52-75",
    note := "Complementary dual-slot mass conservation m1 + m2 = C_b over R." },
  { id := "LX-PH-6", decl := ``promoteToRaw, status := .exec,
    source := "README.md:23; docs/architecture_and_internals.md:27; torch_core/ragged_kv.py:1038-1053, 1058-1085",
    note := "Dynamic Raw restoration and old-block demotion state machine with CPU backing check and parent masking." },
  { id := "LX-PH-7", decl := ``luxDecodeUpdate, status := .exec,
    source := "retrofit/hf_proxy.py:572-581; torch_core/ragged_kv.py:387, 1038-1053",
    note := "Bottom-up KV update from actual model tokens (append then demote), distinct from PHOTON RecGen." },
  { id := "LX-PH-12", decl := ``luxPrefill, status := .exec,
    source := "README.md:117; docs/architecture_and_internals.md:20, 46; engine/runtime.py:133-154",
    note := "Chunked prefill folding luxDecodeUpdate over fixed-size input token chunks." },
  { id := "LX-PH-14", decl := ``luxRatio, status := .exec,
    source := "README.md:25, 167; docs/architecture_and_internals.md:38",
    note := "Exact rational definition nTokens / residentSlots (luxRatio_v08_example checks 1052708/1786 ~ 589.4)." },
  { id := "LX-PH-15", decl := ``LX_PH_15, stmt? := ``LX_PH_15_stmt,
    nonvacuous? := ``LX_PH_15_nonvacuous, status := .proved,
    source := "README.md:25; docs/architecture_and_internals.md:49; torch_core/cuda_graph_decode.py:314, 395-397",
    note := "Losslessness of Lux speculative decoding w.r.t. greedy K=1 via Lux.Exec.SpecDecode.spec_eq_greedy." },
  { id := "LX-PH-16", decl := ``LX_PH_16, stmt? := ``LX_PH_16_stmt,
    nonvacuous? := ``LX_PH_16_nonvacuous, status := .proved,
    source := "docs/architecture_and_internals.md:36, 40, 102; torch_core/semigroup_compactor.py:8-11",
    note := "Zero-Breaker convex-combination attention-score upper bound by construction (unrelated to PHOTON)." },
  { id := "LX-PH-17", decl := ``SharedBridgeSurface, status := .interface,
    source := "docs/architecture_and_internals.md:76, 112; README.md:20",
    note := "Enumerates the shared discrete Photon.Bridge surface (index partition, token spans, KV-unit counts) for Lux / Rust v1.0." }
]

end Lux.Spec.PhotonBridgeClaims

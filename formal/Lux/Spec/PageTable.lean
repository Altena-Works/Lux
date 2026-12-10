import Lux.Spec.Basic
import Lux.Spec.DualSlot
import Lux.Exec.Descriptor
import Lux.Registry.Types

/-!
# Numpy Page Table Specifications (`Lux.Spec.PageTable`)

Formalizes the 6 remaining `LX-PT-*` obligation rows from `engine/page_table.py` (note:
`LX-PT-DESC-1` `main` is already registered in `Lux.Exec.Descriptor` and is NOT re-registered):
- `LX-PT-DESC-1` (`refute`, refuted): refutes the docstring claim that a single 64-bit write
  simultaneously packs `(tier, flags, slot_count, phys)` and an independent `res_tag` (all 64 bits
  `2 + 6 + 8 + 48 = 64` are already exhausted by `PageDesc`).
- `LX-PT-APPEND-2` (`main`, proved): sink/block/tail count invariants, descriptor physical IDs and
  slot counts, block lengths, and exact token-order preservation after `N` appends.
- `LX-PT-COMPRESS-3` (`main`, proved): exact mass conservation (`m1 + m2 = C_b`, per-token mass
  partition `m1 * p1_i + m2 * p2_i = 1`, simplex invariants) across 1-slot, dual-slot (`τ = 1`),
  and hard-one-peak block compression.
- `LX-PT-DEMOTE-4` (`main`, proved): demotion scan only produces tiers `{0, 2}`, breaker-promoted
  blocks (`FLAG_CIRCUIT_PROMOTED = 4`) are sticky against auto-demotion, and TTL blocks non-forced
  demotion.
- `LX-PT-BREAKER-5` (`main`, proved): circuit-breaker step semantics (strict `w > θ`, absent/≤θ
  reset, promotion iff `w > θ` and `streak + 1 ≥ K`, post-promotion reset, and `K`-consecutive
  promotion characterization).
- `LX-PT-MASS-6` (`main`, proved): exact effective-mass conservation `totalEffMass = total` over
  `ℝ` under well-formedness.

No computable function here uses direct recursion (avoiding partial `_unsafe_rec` banned by
`Lux.Check` (e)).
-/

namespace Lux.Spec.PageTable

open Finset Lux.Spec Lux.Spec.DualSlot

/-! ## LX-PT-DESC-1 (refute): 64-bit descriptor has 0 spare bits for `res_tag` -/

/-- Claimed property (refuted): a single 64-bit word can injectively encode `PageDesc` together
with even a 1-bit independent `res_tag` (`engine/page_table.py` docstring claims a single 64-bit
atomic write swaps `page_table` and `res_tag` simultaneously). -/
def LX_PT_DESC_1_refute_stmt : Prop :=
  ∃ f : Lux.Exec.Descriptor.PageDesc × Bool → Fin (2 ^ 64), Function.Injective f

private theorem not_injective_fin_prod_bool (N : Nat) (hN : 0 < N) :
    ¬ ∃ g : Fin N × Bool → Fin N, Function.Injective g := by
  rintro ⟨g, hg⟩
  have hcard := Fintype.card_le_of_injective g hg
  simp only [Fintype.card_prod, Fintype.card_fin, Fintype.card_bool] at hcard
  omega

theorem LX_PT_DESC_1_refute : ¬ LX_PT_DESC_1_refute_stmt := by
  rintro ⟨f, hf⟩
  apply not_injective_fin_prod_bool (2 ^ 64) (Nat.two_pow_pos 64)
  refine ⟨fun p => f (Lux.Exec.Descriptor.unpack (UInt64.ofNat p.1.val), p.2), ?_⟩
  intro p q hpq
  have hpair := hf hpq
  simp only [Prod.mk.injEq] at hpair
  obtain ⟨hu, hb⟩ := hpair
  have hpack : UInt64.ofNat p.1.val = UInt64.ofNat q.1.val := by
    have := congrArg Lux.Exec.Descriptor.pack hu
    rwa [Lux.Exec.Descriptor.pack_unpack, Lux.Exec.Descriptor.pack_unpack] at this
  have hval : p.1.val = q.1.val := by
    have htn := congrArg UInt64.toNat hpack
    rw [UInt64.toNat_ofNat', UInt64.toNat_ofNat'] at htn
    rw [Nat.mod_eq_of_lt p.1.isLt, Nat.mod_eq_of_lt q.1.isLt] at htn
    exact htn
  exact Prod.ext (Fin.ext hval) hb

/-! ## LX-PT-APPEND-2: Sink / block / tail state machine and count invariants -/

/-- Plain descriptor record mirroring `(phys, tier, slot_count, flags)` in `page_table.py`. -/
structure DescRec where
  phys : Nat
  tier : Nat
  slots : Nat
  flags : Nat
  deriving DecidableEq, Repr

/-- Closed raw block record (`page_table.py:130-158`). -/
structure RawBlock (K V : Type) where
  bid : Nat
  startPos : Int
  tokens : List (K × V × Int)
  deriving DecidableEq, Repr

/-- Page table append state (`page_table.py:95-158, 218-252`). -/
structure PTState (K V : Type) where
  sink : List (K × V × Int)
  tail : List (K × V × Int)
  blocks : List (RawBlock K V)
  descs : List DescRec
  total : Nat
  deriving DecidableEq, Repr

def PTState.empty {K V : Type} : PTState K V :=
  { sink := [], tail := [], blocks := [], descs := [], total := 0 }

/-- Single token append (`page_table.py:218-252`, without demotion scan). -/
def appendOne {K V : Type} (S Cb : Nat) (st : PTState K V) (tok : K × V × Int) : PTState K V :=
  let total' := st.total + 1
  if st.sink.length < S then
    { st with sink := st.sink ++ [tok], total := total' }
  else
    let t' := st.tail ++ [tok]
    if t'.length = Cb then
      let bid := st.descs.length
      let startPos := (t'.headD tok).2.2
      let blk : RawBlock K V := { bid := bid, startPos := startPos, tokens := t' }
      let desc : DescRec := { phys := bid, tier := 0, slots := Cb, flags := 0 }
      { st with
        tail := []
        blocks := st.blocks ++ [blk]
        descs := st.descs ++ [desc]
        total := total' }
    else
      { st with tail := t', total := total' }

/-- Fold `appendOne` over a token stream `xs`. -/
def appendAll {K V : Type} (S Cb : Nat) (xs : List (K × V × Int)) : PTState K V :=
  xs.foldl (appendOne S Cb) PTState.empty

/-- Invariant holding after appending `xs`. -/
def AppendInv {K V : Type} (S Cb : Nat) (xs : List (K × V × Int)) (st : PTState K V) : Prop :=
  st.total = xs.length ∧
  st.sink.length = min xs.length S ∧
  st.blocks.length = (xs.length - S) / Cb ∧
  st.tail.length = (xs.length - S) % Cb ∧
  st.descs.length = st.blocks.length ∧
  (∀ i, (hi : i < st.descs.length) →
    st.descs[i].phys = i ∧ st.descs[i].tier = 0 ∧ st.descs[i].slots = Cb ∧ st.descs[i].flags = 0) ∧
  (∀ b ∈ st.blocks, b.tokens.length = Cb) ∧
  st.sink ++ (st.blocks.map (·.tokens)).flatten ++ st.tail = xs

private theorem appendOne_inv {K V : Type} (S Cb : Nat) (hCb : 0 < Cb)
    (xs : List (K × V × Int)) (st : PTState K V) (tok : K × V × Int)
    (hi : AppendInv S Cb xs st) :
    AppendInv S Cb (xs ++ [tok]) (appendOne S Cb st tok) := by
  obtain ⟨htot, hsink, hblk, htail, hdesc, hdescSpec, hblkLen, htoks⟩ := hi
  unfold appendOne
  dsimp only
  by_cases hs : st.sink.length < S
  · simp only [hs, ↓reduceIte]
    have hlt : xs.length < S := by omega
    have hsub : xs.length - S = 0 := by omega
    have hsub' : xs.length + 1 - S = 0 := by omega
    have hblk0 : st.blocks = [] := List.eq_nil_of_length_eq_zero (by rw [hblk, hsub]; simp)
    have htail0 : st.tail = [] := List.eq_nil_of_length_eq_zero (by rw [htail, hsub]; simp)
    refine ⟨by simp [htot], by simp [hsink]; omega,
            by simp [hblk, hsub, hsub'], by simp [htail, hsub, hsub'],
            hdesc, hdescSpec, hblkLen, ?_⟩
    rw [hblk0, htail0] at htoks ⊢
    simpa using congrArg (· ++ [tok]) htoks
  · simp only [hs, ↓reduceIte]
    have hge : S ≤ xs.length := by omega
    have hrem_lt : st.tail.length < Cb := by rw [htail]; exact Nat.mod_lt _ hCb
    have hlen_t' : (st.tail ++ [tok]).length = st.tail.length + 1 := by simp
    have hsub_eq : xs.length + 1 - S = (xs.length - S) + 1 := by omega
    by_cases hfull : (st.tail ++ [tok]).length = Cb
    · simp only [hfull, ↓reduceIte]
      have hmod_eq : (xs.length - S) % Cb = Cb - 1 := by omega
      have hdm := Nat.div_add_mod (xs.length - S) Cb
      have h1 : (xs.length - S) + 1 = ((xs.length - S) / Cb + 1) * Cb := by
        rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm ((xs.length - S) / Cb) Cb]
        omega
      have hdiv_step : ((xs.length - S) + 1) / Cb = (xs.length - S) / Cb + 1 := by
        rw [h1, Nat.mul_div_cancel _ hCb]
      have hmod_step : ((xs.length - S) + 1) % Cb = 0 := by
        rw [h1, Nat.mul_mod_left]
      refine ⟨by simp [htot], by simp [hsink]; omega,
              by simp only [List.length_append, List.length_singleton, hsub_eq, hblk, hdiv_step],
              by simp only [List.length_nil, List.length_append, List.length_singleton, hsub_eq, hmod_step],
              by simp [hdesc], ?_, ?_, ?_⟩
      · intro i hi'
        simp only [List.length_append, List.length_singleton] at hi'
        by_cases hlt : i < st.descs.length
        · rw [List.getElem_append_left hlt]
          exact hdescSpec i hlt
        · have heq : i = st.descs.length := by omega
          subst heq
          rw [List.getElem_append_right (Nat.le_refl _)]
          simp
      · intro b hb
        simp only [List.mem_append, List.mem_singleton] at hb
        rcases hb with hb | rfl
        · exact hblkLen b hb
        · exact hfull
      · simp only [List.map_append, List.map_singleton, List.flatten_append, List.flatten_singleton,
          List.append_nil]
        rw [← List.append_assoc, ← List.append_assoc, htoks]
    · simp only [hfull, ↓reduceIte]
      have hlt_cb : (xs.length - S) % Cb + 1 < Cb := by omega
      have hdiv_same : ((xs.length - S) + 1) / Cb = (xs.length - S) / Cb := by
        have hdm := Nat.div_add_mod (xs.length - S) Cb
        have h1 : (xs.length - S) + 1 = Cb * ((xs.length - S) / Cb) + ((xs.length - S) % Cb + 1) := by
          omega
        rw [h1, Nat.mul_add_div hCb, Nat.div_eq_of_lt hlt_cb, Nat.add_zero]
      have hmod_same : ((xs.length - S) + 1) % Cb = (xs.length - S) % Cb + 1 := by
        have hdm := Nat.div_add_mod (xs.length - S) Cb
        have h1 : (xs.length - S) + 1 = Cb * ((xs.length - S) / Cb) + ((xs.length - S) % Cb + 1) := by
          omega
        rw [h1, Nat.mul_add_mod, Nat.mod_eq_of_lt hlt_cb]
      refine ⟨by simp [htot], by simp [hsink]; omega,
              by simp only [List.length_append, List.length_singleton, hsub_eq, hblk, hdiv_same],
              by simp only [List.length_append, List.length_singleton, hsub_eq, htail, hmod_same],
              hdesc, hdescSpec, hblkLen, ?_⟩
      rw [← List.append_assoc, htoks]

theorem appendAll_inv {K V : Type} (S Cb : Nat) (hCb : 0 < Cb) (xs : List (K × V × Int)) :
    AppendInv S Cb xs (appendAll S Cb xs) := by
  induction xs using List.reverseRecOn with
  | nil =>
    refine ⟨rfl, by simp [appendAll, PTState.empty], by simp [appendAll, PTState.empty],
            by simp [appendAll, PTState.empty], rfl,
            fun i hi => by simp [appendAll, PTState.empty] at hi,
            fun b hb => by simp [appendAll, PTState.empty] at hb, rfl⟩
  | append_singleton ys y ih =>
    have hfold : appendAll S Cb (ys ++ [y]) = appendOne S Cb (appendAll S Cb ys) y := by
      simp [appendAll, List.foldl_append]
    rw [hfold]
    exact appendOne_inv S Cb hCb ys (appendAll S Cb ys) y ih

def LX_PT_APPEND_2_stmt : Prop :=
  ∀ (K V : Type) (S Cb : Nat) (xs : List (K × V × Int)), 0 < Cb →
    AppendInv S Cb xs (appendAll S Cb xs)

theorem LX_PT_APPEND_2 : LX_PT_APPEND_2_stmt :=
  fun _ _ S Cb xs hCb => appendAll_inv S Cb hCb xs

theorem LX_PT_APPEND_2_nonvacuous :
    ∃ (K V : Type) (_S Cb : Nat) (_xs : List (K × V × Int)), 0 < Cb :=
  ⟨Nat, Nat, 4, 16, [], by decide⟩

/-! ## LX-PT-COMPRESS-3: 1-slot, dual-slot (`τ = 1`), and hard-one-peak compression -/

/-- 1-slot uniform block weights (`page_table.py:160-175`). -/
noncomputable def oneSlotWeights (n : ℕ) : (Fin (n + 2) → ℝ) × ℝ :=
  (fun _ => 1 / ((n + 2 : ℕ) : ℝ), ((n + 2 : ℕ) : ℝ))

/-- Hard-one-peak weights over `ℝ` (`page_table.py:195-216; core/dual_slot.py:88-115`). -/
noncomputable def hardPeakReal {n : ℕ} (sal : Fin (n + 2) → ℝ) : DualSlotWeights (n + 2) :=
  let peak := argmaxFin sal
  let α : Fin (n + 2) → ℝ := fun i => if i = peak then 1 else 0
  let m1 : ℝ := (n + 1 : ℕ)
  { p1 := fun i => (1 - α i) / m1
    p2 := α
    α := α
    m1 := m1
    m2 := 1 }

private theorem oneSlot_invariants (n : ℕ) :
    let w := oneSlotWeights n
    IsProb w.1 ∧ w.2 = ((n + 2 : ℕ) : ℝ) ∧ ∀ i, w.2 * w.1 i = 1 := by
  have hpos : (0 : ℝ) < ((n + 2 : ℕ) : ℝ) := by positivity
  refine ⟨⟨fun _ => div_nonneg zero_le_one hpos.le, ?_⟩, rfl, fun _ => ?_⟩
  · change ∑ _ : Fin (n + 2), (1 : ℝ) / ((n + 2 : ℕ) : ℝ) = 1
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_one_div_cancel hpos.ne'
  · exact mul_one_div_cancel hpos.ne'

private theorem hardPeakReal_invariants {n : ℕ} (sal : Fin (n + 2) → ℝ) :
    let h := hardPeakReal sal
    h.m1 + h.m2 = ((n + 2 : ℕ) : ℝ) ∧ IsProb h.p1 ∧ IsProb h.p2 ∧
      ∀ i, h.m1 * h.p1 i + h.m2 * h.p2 i = 1 := by
  set peak := argmaxFin sal
  have hm1_pos : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by positivity
  have hsum_alpha : ∑ i : Fin (n + 2), (if i = peak then (1 : ℝ) else 0) = 1 := by
    simp
  have hsum_one_sub : ∑ i : Fin (n + 2), (1 - if i = peak then (1 : ℝ) else 0) = ((n + 1 : ℕ) : ℝ) := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_one, hsum_alpha]
    push_cast; ring
  refine ⟨by dsimp only [hardPeakReal]; push_cast; ring, ⟨fun i => ?_, ?_⟩, ⟨fun i => ?_, hsum_alpha⟩, fun i => ?_⟩
  · change 0 ≤ (1 - if i = peak then (1 : ℝ) else 0) / ((n + 1 : ℕ) : ℝ)
    by_cases h : i = peak
    · simp [h]
    · simp only [h, ↓reduceIte, sub_zero]
      exact div_nonneg zero_le_one hm1_pos.le
  · change ∑ i : Fin (n + 2), (1 - if i = peak then (1 : ℝ) else 0) / ((n + 1 : ℕ) : ℝ) = 1
    rw [← Finset.sum_div, hsum_one_sub, div_self hm1_pos.ne']
  · change 0 ≤ if i = peak then (1 : ℝ) else 0
    by_cases h : i = peak <;> simp [h]
  · change ((n + 1 : ℕ) : ℝ) * ((1 - if i = peak then (1 : ℝ) else 0) / ((n + 1 : ℕ) : ℝ)) +
      1 * (if i = peak then (1 : ℝ) else 0) = 1
    rw [mul_div_cancel₀ _ hm1_pos.ne']
    ring

def LX_PT_COMPRESS_3_stmt : Prop :=
  ∀ (n : ℕ) (sal : Fin (n + 2) → ℝ),
    (let w := oneSlotWeights n
     IsProb w.1 ∧ w.2 = ((n + 2 : ℕ) : ℝ) ∧ ∀ i, w.2 * w.1 i = 1) ∧
    (let d := dualSlot sal 1
     d.m1 + d.m2 = ((n + 2 : ℕ) : ℝ) ∧ IsProb d.p1 ∧ IsProb d.p2 ∧
       (∀ i, d.m1 * d.p1 i + d.m2 * d.p2 i = 1) ∧
       (∀ i, d.α i = d.m2 * softmax sal i)) ∧
    (let h := hardPeakReal sal
     h.m1 + h.m2 = ((n + 2 : ℕ) : ℝ) ∧ IsProb h.p1 ∧ IsProb h.p2 ∧
       ∀ i, h.m1 * h.p1 i + h.m2 * h.p2 i = 1)

theorem LX_PT_COMPRESS_3 : LX_PT_COMPRESS_3_stmt := by
  intro n sal
  have hdef := DS_DEF_1 n sal 1 zero_lt_one
  have hinv := DS_INV_1 n sal 1 zero_lt_one
  obtain ⟨_, hmass, ⟨hm2_ge1, _⟩, ⟨hm1_ge1, _⟩, hp1, hp2, hp2_eq⟩ := hinv
  have hm1_ne : (dualSlot sal 1).m1 ≠ 0 := (lt_of_lt_of_le zero_lt_one hm1_ge1).ne'
  have hm2_ne : (dualSlot sal 1).m2 ≠ 0 := (lt_of_lt_of_le zero_lt_one hm2_ge1).ne'
  refine ⟨oneSlot_invariants n, ⟨hmass, hp1, hp2, fun i => ?_, fun i => ?_⟩, hardPeakReal_invariants sal⟩
  · rw [hp2_eq i, mul_div_cancel₀ _ hm2_ne]
    change (dualSlot sal 1).m1 * ((1 - (dualSlot sal 1).α i) / (dualSlot sal 1).m1) +
      (dualSlot sal 1).α i = 1
    rw [mul_div_cancel₀ _ hm1_ne]; ring
  · have ha := hdef.2.1 i
    simpa [div_one] using ha

/-! ## LX-PT-DEMOTE-4: Tier invariant, circuit-breaker stickiness, and TTL guard -/

/-- State relevant to demotion and promotion (`page_table.py:254-289`). -/
structure DemoteState where
  descs : List DescRec
  promotedStep : Nat → Option Nat
  step : Nat

/-- `recent_blocks = max(1, R // C_b)` (`page_table.py:257`). -/
def recentBlocks (R Cb : Nat) : Nat := max 1 (R / Cb)

/-- Whether block `bid` is within hysteresis TTL at `step`. -/
def withinTtl (ttl step : Nat) (ps : Option Nat) : Bool :=
  match ps with
  | none => false
  | some s => decide (step - s < ttl)

/-- Compressed Tier-2 descriptor written on demotion (`page_table.py:268-272`). -/
def compressedDesc (dual : Bool) (phys : Nat) : DescRec :=
  { phys := phys, tier := 2, slots := if dual then 2 else 1, flags := if dual then 1 else 0 }

/-- Auto-demotion scan run when a block closes (`page_table.py:254-273`). -/
def demoteScan (R Cb ttl : Nat) (dual : Bool) (st : DemoteState) : DemoteState :=
  let cutoff := st.descs.length - recentBlocks R Cb
  let descs' := st.descs.zipIdx.map fun (d, bid) =>
    if bid < cutoff && d.tier == 0 && (d.flags &&& 4) == 0 &&
        !withinTtl ttl st.step (st.promotedStep bid) then
      compressedDesc dual d.phys
    else d
  { st with descs := descs' }

/-- `promote_to_raw(bid, breaker)` (`page_table.py:275-282`). -/
def promoteToRaw (Cb : Nat) (breaker : Bool) (bid : Nat) (st : DemoteState) : DemoteState :=
  let descs' := st.descs.zipIdx.map fun (d, i) =>
    if i == bid then
      { phys := d.phys, tier := 0, slots := Cb, flags := if breaker then 4 else 0 }
    else d
  { st with
    descs := descs'
    promotedStep := fun i => if i = bid then some st.step else st.promotedStep i }

/-- `demote_to_compressed(bid, force)` (`page_table.py:284-289`). -/
def demoteToCompressed (ttl : Nat) (dual force : Bool) (bid : Nat) (st : DemoteState) :
    Bool × DemoteState :=
  if !force && withinTtl ttl st.step (st.promotedStep bid) then
    (false, st)
  else
    let descs' := st.descs.zipIdx.map fun (d, i) =>
      if i == bid then compressedDesc dual d.phys else d
    (true, { st with descs := descs' })

/-- Every descriptor has tier `0` (`TIER_RAW`) or `2` (`TIER_COARSE_16`). -/
def TiersIn02 (st : DemoteState) : Prop :=
  ∀ d ∈ st.descs, d.tier = 0 ∨ d.tier = 2

private theorem mem_of_mem_zipIdx_zero {α : Type} {l : List α} {x : α} {i : Nat}
    (h : (x, i) ∈ l.zipIdx) : x ∈ l := by
  have hm := List.mem_zipIdx h
  simp only [Nat.zero_le, Nat.zero_add, Nat.sub_zero, true_and] at hm
  rw [hm.2]
  exact List.getElem_mem hm.1

theorem demoteScan_tiers (R Cb ttl : Nat) (dual : Bool) (st : DemoteState) (h : TiersIn02 st) :
    TiersIn02 (demoteScan R Cb ttl dual st) := by
  intro d hd
  simp only [demoteScan, List.mem_map] at hd
  obtain ⟨⟨d0, bid⟩, hmem, rfl⟩ := hd
  have hd0 : d0 ∈ st.descs := mem_of_mem_zipIdx_zero hmem
  split_ifs
  · exact Or.inr rfl
  · exact h d0 hd0

theorem promoteToRaw_tiers (Cb : Nat) (breaker : Bool) (bid : Nat) (st : DemoteState)
    (h : TiersIn02 st) :
    TiersIn02 (promoteToRaw Cb breaker bid st) := by
  intro d hd
  simp only [promoteToRaw, List.mem_map] at hd
  obtain ⟨⟨d0, i⟩, hmem, rfl⟩ := hd
  have hd0 : d0 ∈ st.descs := mem_of_mem_zipIdx_zero hmem
  by_cases hbi : (i == bid) = true
  · simp [hbi]
  · simp only [hbi]
    exact h d0 hd0

theorem demoteToCompressed_tiers (ttl : Nat) (dual force : Bool) (bid : Nat) (st : DemoteState)
    (h : TiersIn02 st) :
    TiersIn02 (demoteToCompressed ttl dual force bid st).2 := by
  unfold demoteToCompressed
  split_ifs
  · exact h
  · intro d hd
    simp only [List.mem_map] at hd
    obtain ⟨⟨d0, i⟩, hmem, rfl⟩ := hd
    have hd0 : d0 ∈ st.descs := mem_of_mem_zipIdx_zero hmem
    by_cases hbi : (i == bid) = true
    · simp [hbi, compressedDesc]
    · simp only [hbi]
      exact h d0 hd0

/-- A breaker-promoted block (`flags &&& 4 ≠ 0`) is never auto-demoted by `demoteScan`. -/
theorem circuit_sticky (R Cb ttl : Nat) (dual : Bool) (st : DemoteState) (bid : Nat)
    (hbid : bid < st.descs.length) (hflag : (st.descs[bid].flags &&& 4) ≠ 0) :
    (demoteScan R Cb ttl dual st).descs[bid]? = some st.descs[bid] := by
  simp only [demoteScan, List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hbid,
    Option.map_some]
  have hbeq : ((st.descs[bid].flags &&& 4) == 0) = false := beq_false_of_ne hflag
  simp [hbeq]

/-- A block within TTL is neither auto-demoted by `demoteScan` nor demoted by non-forced
`demoteToCompressed`. -/
theorem ttl_blocks_demote (R Cb ttl : Nat) (dual : Bool) (st : DemoteState) (bid ps : Nat)
    (hbid : bid < st.descs.length) (hps : st.promotedStep bid = some ps)
    (httl : st.step - ps < ttl) :
    (demoteScan R Cb ttl dual st).descs[bid]? = some st.descs[bid] ∧
      demoteToCompressed ttl dual false bid st = (false, st) := by
  have hw : withinTtl ttl st.step (st.promotedStep bid) = true := by
    simp [withinTtl, hps, httl]
  constructor
  · simp only [demoteScan, List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hbid,
      Option.map_some, Nat.zero_add, hw, Bool.not_true, Bool.and_false, Bool.false_eq_true,
      ↓reduceIte]
  · simp [demoteToCompressed, hw]

def LX_PT_DEMOTE_4_stmt : Prop :=
  (∀ (R Cb ttl : Nat) (dual : Bool) (st : DemoteState),
    TiersIn02 st → TiersIn02 (demoteScan R Cb ttl dual st)) ∧
  (∀ (Cb : Nat) (breaker : Bool) (bid : Nat) (st : DemoteState),
    TiersIn02 st → TiersIn02 (promoteToRaw Cb breaker bid st)) ∧
  (∀ (ttl : Nat) (dual force : Bool) (bid : Nat) (st : DemoteState),
    TiersIn02 st → TiersIn02 (demoteToCompressed ttl dual force bid st).2) ∧
  (∀ (R Cb ttl : Nat) (dual : Bool) (st : DemoteState) (bid : Nat)
    (hbid : bid < st.descs.length), (st.descs[bid].flags &&& 4) ≠ 0 →
    (demoteScan R Cb ttl dual st).descs[bid]? = some st.descs[bid]) ∧
  (∀ (R Cb ttl : Nat) (dual : Bool) (st : DemoteState) (bid ps : Nat)
    (hbid : bid < st.descs.length), st.promotedStep bid = some ps → st.step - ps < ttl →
    (demoteScan R Cb ttl dual st).descs[bid]? = some st.descs[bid] ∧
      demoteToCompressed ttl dual false bid st = (false, st))

theorem LX_PT_DEMOTE_4 : LX_PT_DEMOTE_4_stmt :=
  ⟨demoteScan_tiers, promoteToRaw_tiers, demoteToCompressed_tiers,
   circuit_sticky, ttl_blocks_demote⟩

/-! ## LX-PT-BREAKER-5: Circuit-breaker streak and promotion semantics -/

/-- Circuit-breaker state (`page_table.py:291-309`): monotonic step counter and per-block streak. -/
structure BreakerState where
  step : Nat
  streak : Nat → Nat

/-- One `step_circuit_breaker(W)` call with strict threshold `θ` and consecutive-step target `K`.
Uses `Classical.dec` to compare `ℝ` weights. -/
noncomputable def breakerStep (θ : ℝ) (K : Nat) (st : BreakerState) (W : Nat → Option ℝ) :
    BreakerState × (Nat → Bool) := by
  classical
  let promotes : Nat → Bool := fun b =>
    match W b with
    | some w => decide (θ < w ∧ K ≤ st.streak b + 1)
    | none => false
  let nextStreak : Nat → Nat := fun b =>
    match W b with
    | some w =>
      if θ < w then
        if K ≤ st.streak b + 1 then 0 else st.streak b + 1
      else 0
    | none => 0
  exact ({ step := st.step + 1, streak := nextStreak }, promotes)

/-- Run `n` steps of the circuit breaker on weight stream `ws`, returning the state after `n` steps. -/
noncomputable def breakerRun (θ : ℝ) (K : Nat) (ws : Nat → Nat → Option ℝ)
    (st0 : BreakerState) (n : Nat) : BreakerState :=
  (List.range n).foldl (fun st t => (breakerStep θ K st (ws t)).1) st0

theorem breakerStep_spec (θ : ℝ) (K : Nat) (st : BreakerState) (W : Nat → Option ℝ) (b : Nat) :
    (breakerStep θ K st W).1.step = st.step + 1 ∧
    ((breakerStep θ K st W).2 b = true ↔ ∃ w, W b = some w ∧ θ < w ∧ K ≤ st.streak b + 1) ∧
    ((breakerStep θ K st W).2 b = true → (breakerStep θ K st W).1.streak b = 0) ∧
    ((W b = none ∨ ∃ w, W b = some w ∧ w ≤ θ) →
      (breakerStep θ K st W).2 b = false ∧ (breakerStep θ K st W).1.streak b = 0) := by
  classical
  refine ⟨rfl, ?_, ?_, ?_⟩
  · unfold breakerStep
    dsimp only
    cases hW : W b with
    | none => simp
    | some w => simp
  · unfold breakerStep
    dsimp only
    cases hW : W b with
    | none => simp
    | some w =>
      simp only [decide_eq_true_eq]
      rintro ⟨hgt, hK⟩
      simp [hgt, hK]
  · unfold breakerStep
    dsimp only
    rintro (hnone | ⟨w, hsome, hle⟩)
    · simp [hnone]
    · have hnot : ¬ (θ < w) := not_lt.2 hle
      simp [hsome, hnot]

private theorem breakerRun_succ (θ : ℝ) (K : Nat) (ws : Nat → Nat → Option ℝ)
    (st0 : BreakerState) (n : Nat) :
    breakerRun θ K ws st0 (n + 1) = (breakerStep θ K (breakerRun θ K ws st0 n) (ws n)).1 := by
  simp [breakerRun, List.range_succ, List.foldl_append]

private theorem breakerRun_streak_lt (θ : ℝ) (K : Nat) (ws : Nat → Nat → Option ℝ)
    (st0 : BreakerState) (b : Nat) (h0 : st0.streak b = 0)
    (hgt : ∀ t, t < K → ∃ w, ws t b = some w ∧ θ < w) :
    ∀ t, t < K → (breakerRun θ K ws st0 t).streak b = t := by
  intro t ht
  induction t with
  | zero => simpa [breakerRun] using h0
  | succ t ih =>
    rw [breakerRun_succ]
    obtain ⟨w, hW, hw⟩ := hgt t (by omega)
    have hst : (breakerRun θ K ws st0 t).streak b = t := ih (by omega)
    classical
    unfold breakerStep
    simp only [hW, hw, ↓reduceIte, hst]
    have hnot : ¬ (K ≤ t + 1) := by omega
    simp [hnot]

/-- From zero streak, `K ≥ 1` consecutive steps strictly above `θ` promote `b` at step `K - 1`
(and at no earlier step) and reset its streak to `0`. -/
theorem breaker_k_consecutive (θ : ℝ) (K : Nat) (hK : 1 ≤ K) (ws : Nat → Nat → Option ℝ)
    (st0 : BreakerState) (b : Nat) (h0 : st0.streak b = 0)
    (hgt : ∀ t, t < K → ∃ w, ws t b = some w ∧ θ < w) :
    (∀ t, t + 1 < K → (breakerStep θ K (breakerRun θ K ws st0 t) (ws t)).2 b = false) ∧
    (breakerStep θ K (breakerRun θ K ws st0 (K - 1)) (ws (K - 1))).2 b = true ∧
    (breakerRun θ K ws st0 K).streak b = 0 := by
  have hstr := breakerRun_streak_lt θ K ws st0 b h0 hgt
  refine ⟨?_, ?_, ?_⟩
  · intro t ht
    have hs := (breakerStep_spec θ K (breakerRun θ K ws st0 t) (ws t) b).2.1
    cases hres : (breakerStep θ K (breakerRun θ K ws st0 t) (ws t)).2 b with
    | false => rfl
    | true =>
      obtain ⟨_, _, _, hge⟩ := hs.1 hres
      rw [hstr t (by omega)] at hge
      omega
  · have hs := (breakerStep_spec θ K (breakerRun θ K ws st0 (K - 1)) (ws (K - 1)) b).2.1
    obtain ⟨w, hW, hw⟩ := hgt (K - 1) (by omega)
    exact hs.2 ⟨w, hW, hw, by rw [hstr (K - 1) (by omega)]; omega⟩
  · have hstep : breakerRun θ K ws st0 K =
        (breakerStep θ K (breakerRun θ K ws st0 (K - 1)) (ws (K - 1))).1 := by
      have h1 := breakerRun_succ θ K ws st0 (K - 1)
      rwa [show (K - 1) + 1 = K by omega] at h1
    rw [hstep]
    have hprom : (breakerStep θ K (breakerRun θ K ws st0 (K - 1)) (ws (K - 1))).2 b = true := by
      have hs := (breakerStep_spec θ K (breakerRun θ K ws st0 (K - 1)) (ws (K - 1)) b).2.1
      obtain ⟨w, hW, hw⟩ := hgt (K - 1) (by omega)
      exact hs.2 ⟨w, hW, hw, by rw [hstr (K - 1) (by omega)]; omega⟩
    exact (breakerStep_spec θ K (breakerRun θ K ws st0 (K - 1)) (ws (K - 1)) b).2.2.1 hprom

def LX_PT_BREAKER_5_stmt : Prop :=
  (∀ (θ : ℝ) (K : Nat) (st : BreakerState) (W : Nat → Option ℝ) (b : Nat),
    (breakerStep θ K st W).1.step = st.step + 1 ∧
    ((breakerStep θ K st W).2 b = true ↔ ∃ w, W b = some w ∧ θ < w ∧ K ≤ st.streak b + 1) ∧
    ((breakerStep θ K st W).2 b = true → (breakerStep θ K st W).1.streak b = 0) ∧
    ((W b = none ∨ ∃ w, W b = some w ∧ w ≤ θ) →
      (breakerStep θ K st W).2 b = false ∧ (breakerStep θ K st W).1.streak b = 0)) ∧
  (∀ (θ : ℝ) (K : Nat) (ws : Nat → Nat → Option ℝ) (st0 : BreakerState) (b : Nat),
    1 ≤ K → st0.streak b = 0 → (∀ t, t < K → ∃ w, ws t b = some w ∧ θ < w) →
    (∀ t, t + 1 < K → (breakerStep θ K (breakerRun θ K ws st0 t) (ws t)).2 b = false) ∧
    (breakerStep θ K (breakerRun θ K ws st0 (K - 1)) (ws (K - 1))).2 b = true ∧
    (breakerRun θ K ws st0 K).streak b = 0)

theorem LX_PT_BREAKER_5 : LX_PT_BREAKER_5_stmt :=
  ⟨breakerStep_spec, fun θ K ws st0 b hK h0 hgt => breaker_k_consecutive θ K hK ws st0 b h0 hgt⟩

/-! ## LX-PT-MASS-6: Exact effective-mass conservation over ℝ -/

/-- Per-block mass summary read by `total_effective_mass` (`page_table.py:311-323`). -/
structure MassBlock where
  tier : Nat
  dual : Bool
  m1 : ℝ
  m2 : ℝ

/-- Effective mass of one closed block: `C_b` if `TIER_RAW`, else `m1 + m2` (dual) or `m1` (1-slot). -/
def blockEffMass (Cb : Nat) (b : MassBlock) : ℝ :=
  if b.tier = 0 then (Cb : ℝ)
  else if b.dual then b.m1 + b.m2
  else b.m1

/-- `total_effective_mass = |sink| + |tail| + ∑_blocks blockEffMass` (`page_table.py:311-323`). -/
def totalEffMass (Cb sinkLen tailLen : Nat) (blocks : List MassBlock) : ℝ :=
  (sinkLen : ℝ) + (tailLen : ℝ) + (blocks.map (blockEffMass Cb)).sum

/-- Well-formedness linking append counts (`LX-PT-APPEND-2`) and compression mass invariants
(`LX-PT-COMPRESS-3`). -/
def MassWF (Cb sinkLen tailLen total : Nat) (blocks : List MassBlock) : Prop :=
  sinkLen + blocks.length * Cb + tailLen = total ∧
  ∀ b ∈ blocks, b.tier ≠ 0 → if b.dual then b.m1 + b.m2 = (Cb : ℝ) else b.m1 = (Cb : ℝ)

private theorem sum_blockEffMass_eq (Cb : Nat) (blocks : List MassBlock)
    (h : ∀ b ∈ blocks, b.tier ≠ 0 → if b.dual then b.m1 + b.m2 = (Cb : ℝ) else b.m1 = (Cb : ℝ)) :
    (blocks.map (blockEffMass Cb)).sum = ((blocks.length * Cb : Nat) : ℝ) := by
  induction blocks with
  | nil => simp
  | cons b bs ih =>
    have hb : blockEffMass Cb b = (Cb : ℝ) := by
      unfold blockEffMass
      by_cases ht : b.tier = 0
      · simp [ht]
      · simp only [ht, ↓reduceIte]
        have h' := h b List.mem_cons_self ht
        cases hd : b.dual <;> simp [hd] at h' ⊢ <;> exact h'
    have hbs := ih (fun x hx => h x (List.mem_cons_of_mem b hx))
    simp only [List.map_cons, List.sum_cons, List.length_cons, hb, hbs]
    push_cast; ring

theorem effMass_eq_total (Cb sinkLen tailLen total : Nat) (blocks : List MassBlock)
    (hwf : MassWF Cb sinkLen tailLen total blocks) :
    totalEffMass Cb sinkLen tailLen blocks = (total : ℝ) := by
  obtain ⟨hcnt, hblks⟩ := hwf
  unfold totalEffMass
  rw [sum_blockEffMass_eq Cb blocks hblks]
  have hcast : ((sinkLen + blocks.length * Cb + tailLen : Nat) : ℝ) = (total : ℝ) := by
    exact_mod_cast hcnt
  push_cast at hcast ⊢
  linarith

def LX_PT_MASS_6_stmt : Prop :=
  ∀ (Cb sinkLen tailLen total : Nat) (blocks : List MassBlock),
    MassWF Cb sinkLen tailLen total blocks →
    totalEffMass Cb sinkLen tailLen blocks = (total : ℝ)

theorem LX_PT_MASS_6 : LX_PT_MASS_6_stmt := effMass_eq_total

theorem LX_PT_MASS_6_nonvacuous :
    ∃ (Cb sinkLen tailLen total : Nat) (blocks : List MassBlock),
      MassWF Cb sinkLen tailLen total blocks :=
  ⟨16, 4, 3, 23, [{ tier := 2, dual := true, m1 := 12, m2 := 4 }],
   ⟨by decide, fun b hb _ => by simp at hb; subst hb; norm_num⟩⟩

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "LX-PT-DESC-1", role := "refute", decl := ``LX_PT_DESC_1_refute,
    stmt? := ``LX_PT_DESC_1_refute_stmt, status := .refuted,
    source := "engine/page_table.py:22-58",
    note := "Refutes the docstring claim that a single 64-bit atomic write simultaneously packs \
      (tier, flags, slot_count, phys) and a res_tag: 2 + 6 + 8 + 48 = 64 bits leave 0 bits for \
      even a 1-bit res_tag (pigeonhole via Lux.Exec.Descriptor bijection), and the Python code \
      uses plain list assignment with no res_tag field." },
  { id := "LX-PT-APPEND-2", decl := ``LX_PT_APPEND_2, stmt? := ``LX_PT_APPEND_2_stmt,
    nonvacuous? := ``LX_PT_APPEND_2_nonvacuous, status := .proved,
    source := "engine/page_table.py:95-158, 218-252",
    note := "Proves total = N, |sink| = min(N, S), |blocks| = (N - S) / Cb, |tail| = (N - S) % Cb, \
      phys(desc[i]) = i, tier = 0, slots = Cb, and exact token-order preservation." },
  { id := "LX-PT-COMPRESS-3", decl := ``LX_PT_COMPRESS_3, stmt? := ``LX_PT_COMPRESS_3_stmt,
    status := .proved,
    source := "engine/page_table.py:160-216; core/dual_slot.py:42-115",
    note := "Proves mass conservation (m1 + m2 = Cb), simplex invariants, and per-token partition \
      (m1 * p1_i + m2 * p2_i = 1) over ℝ for 1-slot, dual-slot (τ = 1), and hard-one-peak." },
  { id := "LX-PT-DEMOTE-4", decl := ``LX_PT_DEMOTE_4, stmt? := ``LX_PT_DEMOTE_4_stmt,
    status := .proved,
    source := "engine/page_table.py:254-289",
    note := "Proves reachable tiers stay in {0, 2}, FLAG_CIRCUIT_PROMOTED (4) prevents auto-demotion \
      in demoteScan, and hysteresis TTL blocks both demoteScan and non-forced demoteToCompressed." },
  { id := "LX-PT-BREAKER-5", decl := ``LX_PT_BREAKER_5, stmt? := ``LX_PT_BREAKER_5_stmt,
    status := .proved,
    source := "engine/page_table.py:291-309; engine/attention_ref.py:178-181",
    note := "Proves strict-inequality (w > θ) breaker step semantics, absent/<=θ streak reset, \
      promotion iff w > θ ∧ streak + 1 >= K with post-promotion reset, and K-consecutive trigger." },
  { id := "LX-PT-MASS-6", decl := ``LX_PT_MASS_6, stmt? := ``LX_PT_MASS_6_stmt,
    nonvacuous? := ``LX_PT_MASS_6_nonvacuous, status := .proved,
    source := "engine/page_table.py:311-323",
    note := "Proves exact effective-mass conservation totalEffMass = total over ℝ under MassWF." }
]

end Lux.Spec.PageTable

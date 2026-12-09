import Lux.Contract.Divergence
import Lux.Registry.Types

/-!
# MTP drafter KV cache (`Lux.Exec.Mtp`)

Core only (no Mathlib, Aeneas or `Lux.Rust`). The discrete state of
`torch_core/mtp_drafter.py` (v0.9): `kv_len`, `kv_cap` and the valid mask (`valid_bias == 0`),
under `reset_cache`, `ingest_accepted` and `propose_k_tokens`. Token values, hidden states and the
`-1e4` bias magnitude (V09-MTP-5) are outside the model. `k` is a natural number (Python's
`range(k)` with `k < 0` is not modelled). Slot indices go through `% kv_cap` as in Python
(`slots % self.kv_cap`, L207, L347).

- `reset`, `ingest`, `propose`: the transitions; `propose` takes `fixes` for `v09MtpZeroCommit`.
- V09-MTP-1: `kv_len ≤ kv_cap` and every written slot is `< kv_cap`.
- V09-MTP-2: `propose (k = 0, commit_step0)` leaves `kv_len = kv_cap + 1` (refuted claim).
- V09-MTP-3: `Inv` (valid = `[0, kv_len)`) and the exact rollback.
- V09-MTP-4: the visible columns of ingest rows and draft steps.
-/

namespace Lux.Exec.Mtp

open Lux.Contract.Divergence (Fixes DivId)

/-- `kv_cap`, `kv_len` and `valid[c] ⇔ valid_bias[..., c] == 0`. -/
structure MtpSt where
  cap : Nat
  kvLen : Nat
  valid : List Bool
  deriving DecidableEq, Repr

/-- Python's `ValueError` and the typed error of the `v09MtpZeroCommit` fix. -/
inductive Err
  | valueError | zeroK
  deriving DecidableEq, Repr

/-- Decidable equality of outcomes, for kernel-checked vectors. -/
instance instDecEqExcept {α : Type} [DecidableEq α] : DecidableEq (Except Err α) := fun a b =>
  match a, b with
  | .ok x, .ok y => if h : x = y then isTrue (h ▸ rfl) else isFalse fun e => h (by cases e; rfl)
  | .error x, .error y => if h : x = y then isTrue (h ▸ rfl) else isFalse fun e => h (by cases e; rfl)
  | .ok _, .error _ => isFalse fun e => by cases e
  | .error _, .ok _ => isFalse fun e => by cases e

/-- `index_fill_(3, slots % kv_cap, b)` on a mask of length `cap`. -/
def setSlots (cap : Nat) (v : List Bool) (slots : List Nat) (b : Bool) : List Bool :=
  (List.range cap).map fun c => if slots.any (fun s => s % cap == c) then b else v.getD c false

/-- `reset_cache` (L166-171), also the state after `__init__` (L141-145). -/
def reset (cap : Nat) : MtpSt := ⟨cap, 0, List.replicate cap false⟩

/-- The slots `ingest_accepted` writes: `[kv_len, kv_len + L)` (L290). -/
def ingestSlots (st : MtpSt) (L : Nat) : List Nat := (List.range L).map (st.kvLen + ·)

/-- `ingest_accepted` (L274-293): `L = 0` is a no-op; `kv_len + L > kv_cap` raises. -/
def ingest (st : MtpSt) (L : Nat) : Except Err MtpSt :=
  if L = 0 then .ok st
  else if st.cap < st.kvLen + L then .error .valueError
  else .ok { st with kvLen := st.kvLen + L, valid := setSlots st.cap st.valid (ingestSlots st L) true }

/-- The slots `propose_k_tokens` writes while drafting: `committed_len + step` (L321). -/
def draftSlots (st : MtpSt) (k : Nat) : List Nat := (List.range k).map (st.kvLen + ·)

/-- `propose_k_tokens` (L295-350) on the cache state: draft steps write
`[kv_len, kv_len + k)`; then `[kv_len + start, kv_len + k)` is re-masked, `start = 1` iff
`commit_step0`, and `commit_step0` sets `kv_len := committed_len + 1`. `kv_len + k > kv_cap`
raises. Fixed (`v09MtpZeroCommit`): `k = 0` is a typed error. -/
def propose (fixes : Fixes) (st : MtpSt) (k : Nat) (commit : Bool) : Except Err MtpSt :=
  if fixes .v09MtpZeroCommit = true ∧ k = 0 then .error .zeroK
  else if st.cap < st.kvLen + k then .error .valueError
  else
    let start := if commit then 1 else 0
    let v1 := setSlots st.cap st.valid (draftSlots st k) true
    let v2 := if start < k then
      setSlots st.cap v1 ((List.range (k - start)).map (st.kvLen + start + ·)) false else v1
    .ok { st with kvLen := if commit then st.kvLen + 1 else st.kvLen, valid := v2 }

/-! ## V09-MTP-1: bounds -/

theorem ingest_le (st st' : MtpSt) (L : Nat) (h : st.kvLen ≤ st.cap) (hs : ingest st L = .ok st') :
    st'.kvLen ≤ st'.cap ∧ ∀ s ∈ ingestSlots st L, s < st.cap := by
  unfold ingest at hs
  split at hs
  · cases hs; subst_vars; exact ⟨h, by simp [ingestSlots]⟩
  split at hs; · cases hs
  cases hs
  refine ⟨by simp; omega, fun s hs => ?_⟩
  obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hs
  have := List.mem_range.mp hj; omega

theorem propose_le (fixes : Fixes) (st st' : MtpSt) (k : Nat) (commit : Bool) (h : st.kvLen ≤ st.cap)
    (hk : 1 ≤ k ∨ commit = false) (hs : propose fixes st k commit = .ok st') :
    st'.kvLen ≤ st'.cap ∧ ∀ s ∈ draftSlots st k, s < st.cap := by
  unfold propose at hs
  split at hs; · cases hs
  split at hs; · cases hs
  cases hs
  refine ⟨?_, fun s hs => ?_⟩
  · cases commit <;> simp at hk ⊢ <;> omega
  · obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hs
    have := List.mem_range.mp hj; omega

/-! ## V09-MTP-3: the valid mask is `[0, kv_len)` -/

/-- `valid = [0, kv_len)` and `kv_len ≤ kv_cap`. -/
def Inv (st : MtpSt) : Prop :=
  st.kvLen ≤ st.cap ∧ st.valid = (List.range st.cap).map fun c => decide (c < st.kvLen)

theorem any_range_mod (a k cap c : Nat) (h : a + k ≤ cap) :
    ((List.range k).map (a + ·)).any (fun s => s % cap == c) = decide (a ≤ c ∧ c < a + k) := by
  apply Bool.eq_iff_iff.mpr
  simp only [List.any_map, List.any_eq_true, List.mem_range, Function.comp, beq_iff_eq,
    decide_eq_true_eq]
  constructor
  · rintro ⟨j, hj, e⟩
    rw [Nat.mod_eq_of_lt (by omega)] at e; omega
  · rintro ⟨h1, h2⟩
    exact ⟨c - a, by omega, by rw [Nat.mod_eq_of_lt (by omega)]; omega⟩

theorem getD_inv (st : MtpSt) (hi : Inv st) (c : Nat) (hc : c < st.cap) :
    st.valid.getD c false = decide (c < st.kvLen) := by
  rw [hi.2, List.getD_eq_getElem?_getD]; simp [hc]

/-- Writing a slot range `[a, a + k)` inside the capacity. -/
theorem setSlots_range (cap a k : Nat) (v : List Bool) (b : Bool) (h : a + k ≤ cap) :
    setSlots cap v ((List.range k).map (a + ·)) b =
      (List.range cap).map fun c => if a ≤ c ∧ c < a + k then b else v.getD c false := by
  unfold setSlots
  apply List.map_congr_left
  intro c _
  simp only [any_range_mod a k cap c h, decide_eq_true_eq]

/-- The mask `[0, n)`, written over `[0, cap)`, keeps its prefix form. -/
theorem prefix_getD (cap n c : Nat) (hc : c < cap) :
    ((List.range cap).map fun c => decide (c < n)).getD c false = decide (c < n) := by
  rw [List.getD_eq_getElem?_getD]; simp [hc]

theorem reset_inv (cap : Nat) : Inv (reset cap) := by
  refine ⟨Nat.zero_le _, ?_⟩
  apply List.ext_getElem (by simp [reset])
  intro i h1 h2; simp [reset]

theorem ingest_inv (st st' : MtpSt) (L : Nat) (hi : Inv st) (hs : ingest st L = .ok st') : Inv st' := by
  unfold ingest at hs
  split at hs
  · cases hs; exact hi
  split at hs; · cases hs
  next h0 hcap =>
  cases hs
  refine ⟨by simp; omega, ?_⟩
  show setSlots st.cap st.valid ((List.range L).map (st.kvLen + ·)) true = _
  rw [setSlots_range _ _ _ _ _ (by omega)]
  apply List.map_congr_left
  intro c hc
  have hc := List.mem_range.mp hc
  rw [getD_inv st hi c hc]
  by_cases h1 : st.kvLen ≤ c ∧ c < st.kvLen + L <;> simp [h1] <;> omega

/-- V09-MTP-3: under `Inv`, `propose` with `¬commit_step0` restores the state exactly, and with
`commit_step0 ∧ k ≥ 1` keeps `Inv` with `kv_len + 1`. -/
theorem propose_inv (fixes : Fixes) (st st' : MtpSt) (k : Nat) (commit : Bool) (hi : Inv st)
    (hk : 1 ≤ k ∨ commit = false) (hs : propose fixes st k commit = .ok st') :
    Inv st' ∧ (commit = false → st' = st) ∧ (commit = true → st'.kvLen = st.kvLen + 1) := by
  unfold propose at hs
  split at hs; · cases hs
  split at hs; · cases hs
  next h0 hcap =>
  cases hs
  have hcap' : st.kvLen + k ≤ st.cap := by omega
  have hsk : (if commit = true then 1 else 0) ≤ k := by cases commit <;> simp at hk ⊢ <;> omega
  have hlen : (if commit = true then st.kvLen + 1 else st.kvLen) =
      st.kvLen + (if commit = true then 1 else 0) := by cases commit <;> simp
  generalize hs0 : (if commit = true then 1 else 0) = s0 at hsk hlen
  have hv1 : setSlots st.cap st.valid (draftSlots st k) true =
      (List.range st.cap).map (fun c => decide (c < st.kvLen + k)) := by
    unfold draftSlots; rw [setSlots_range _ _ _ _ _ hcap']
    apply List.map_congr_left; intro c hc
    rw [getD_inv st hi c (List.mem_range.mp hc)]
    by_cases h1 : st.kvLen ≤ c ∧ c < st.kvLen + k <;> simp [h1] <;> omega
  have hval : (if s0 < k then
      setSlots st.cap (setSlots st.cap st.valid (draftSlots st k) true)
        ((List.range (k - s0)).map (st.kvLen + s0 + ·)) false
      else setSlots st.cap st.valid (draftSlots st k) true) =
      (List.range st.cap).map fun c => decide (c < st.kvLen + s0) := by
    rw [hv1]
    by_cases hlt : s0 < k
    · rw [ite_eq_left hlt, setSlots_range _ _ _ _ _ (by omega)]
      apply List.map_congr_left; intro c hc
      rw [prefix_getD _ _ _ (List.mem_range.mp hc)]
      by_cases h1 : st.kvLen + s0 ≤ c ∧ c < st.kvLen + s0 + (k - s0) <;> simp [h1] <;> omega
    · rw [ite_eq_right hlt]
      have : s0 = k := by omega
      subst this; rfl
  rw [hlen, hval]
  refine ⟨⟨by simp; omega, rfl⟩, ?_, ?_⟩
  · intro hc; subst hc
    simp at hs0; subst hs0
    cases st with
    | mk cap kvLen valid =>
      simp only [MtpSt.mk.injEq, true_and, Nat.add_zero]
      exact hi.2.symm
  · intro hc; subst hc; simp at hs0; subst hs0; rfl

/-! ## V09-MTP-2: `k = 0` with `commit_step0` -/

/-- The refuted invariant: `kv_len ≤ kv_cap` after every successful `propose_k_tokens`. -/
def V09_MTP_2_stmt : Prop :=
  ∀ (st st' : MtpSt) (k : Nat) (commit : Bool), st.kvLen ≤ st.cap →
    propose Lux.Contract.Divergence.python st k commit = .ok st' → st'.kvLen ≤ st'.cap

/-- The R0-A CPU counterexample: `kv_cap = 4`, 4 tokens ingested, `propose(k = 0,
commit_step0 = True)` gives `kv_len = 5`. -/
theorem propose_zero_commit :
    propose Lux.Contract.Divergence.python ⟨4, 4, [true, true, true, true]⟩ 0 true =
      .ok ⟨4, 5, [true, true, true, true]⟩ ∧
    propose Lux.Contract.Divergence.fixed ⟨4, 4, [true, true, true, true]⟩ 0 true = .error .zeroK := by
  decide +kernel

/-- Below capacity the same call counts slot `kv_len` while leaving it masked (`¬ Inv`). -/
theorem propose_zero_commit_inv :
    propose Lux.Contract.Divergence.python ⟨4, 2, [true, true, false, false]⟩ 0 true =
      .ok ⟨4, 3, [true, true, false, false]⟩ ∧
    ¬ Inv ⟨4, 3, [true, true, false, false]⟩ := by
  refine ⟨by decide +kernel, fun h => absurd h.2 (by decide)⟩

theorem V09_MTP_2 : ¬ V09_MTP_2_stmt := fun h =>
  absurd (h _ _ 0 true (by decide) propose_zero_commit.1) (by decide)

/-! ## V09-MTP-4: visible columns -/

/-- Columns visible to query row `i` of an ingest batch of `L` tokens: the valid mask after the
batch's writes, and for `L > 1` also `c ≤ slot_i` (L212-225). -/
def ingestVisible (st : MtpSt) (L i c : Nat) : Bool :=
  (setSlots st.cap st.valid (ingestSlots st L) true).getD c false &&
    (!(decide (1 < L)) || decide (c ≤ (st.kvLen + i) % st.cap))

/-- Columns visible at draft step `s` (single-token step, valid mask only): slots written so far. -/
def stepVisible (st : MtpSt) (s c : Nat) : Bool :=
  (setSlots st.cap st.valid (draftSlots st (s + 1)) true).getD c false

theorem visible_ingest (st : MtpSt) (L i c : Nat) (hi : Inv st) (hL : st.kvLen + L ≤ st.cap)
    (hiL : i < L) : ingestVisible st L i c = decide (c ≤ st.kvLen + i) := by
  unfold ingestVisible
  rw [Nat.mod_eq_of_lt (by omega)]
  by_cases hc : c < st.cap
  · rw [List.getD_eq_getElem?_getD]
    simp only [setSlots, ingestSlots, List.getElem?_map, List.getElem?_range hc, Option.map_some,
      Option.getD_some, any_range_mod _ _ _ c hL, getD_inv st hi c hc]
    by_cases h1 : 1 < L
    · by_cases h2 : c ≤ st.kvLen + i <;> simp [h1, h2] <;> omega
    · have : L = 1 := by omega
      subst this
      have : i = 0 := by omega
      subst this
      by_cases h2 : c ≤ st.kvLen <;> simp [h1, h2] <;> omega
  · rw [List.getD_eq_getElem?_getD]
    simp only [setSlots, List.getElem?_map]
    simp [hc]; omega

theorem visible_step (st : MtpSt) (k s c : Nat) (hi : Inv st) (hk : st.kvLen + k ≤ st.cap)
    (hs : s < k) : stepVisible st s c = decide (c ≤ st.kvLen + s) := by
  unfold stepVisible
  by_cases hc : c < st.cap
  · rw [List.getD_eq_getElem?_getD]
    have hk' : st.kvLen + (s + 1) ≤ st.cap := by omega
    simp only [setSlots, draftSlots, List.getElem?_map, List.getElem?_range hc, Option.map_some,
      Option.getD_some, any_range_mod _ _ _ c hk', getD_inv st hi c hc]
    by_cases h2 : c ≤ st.kvLen + s <;> simp [h2] <;> omega
  · rw [List.getD_eq_getElem?_getD]
    simp only [setSlots, List.getElem?_map]
    simp [hc]; omega

/-! ## Registry -/

def V09_MTP_1_stmt : Prop :=
  (∀ cap : Nat, (reset cap).kvLen ≤ (reset cap).cap) ∧
  (∀ (st st' : MtpSt) (L : Nat), st.kvLen ≤ st.cap → ingest st L = .ok st' →
    st'.kvLen ≤ st'.cap ∧ ∀ s ∈ ingestSlots st L, s < st.cap) ∧
  (∀ (fixes : Fixes) (st st' : MtpSt) (k : Nat) (commit : Bool), st.kvLen ≤ st.cap →
    (1 ≤ k ∨ commit = false) → propose fixes st k commit = .ok st' →
    st'.kvLen ≤ st'.cap ∧ ∀ s ∈ draftSlots st k, s < st.cap)

theorem V09_MTP_1 : V09_MTP_1_stmt :=
  ⟨fun _ => Nat.zero_le _, ingest_le, propose_le⟩

def V09_MTP_3_stmt : Prop :=
  (∀ cap : Nat, Inv (reset cap)) ∧
  (∀ (st st' : MtpSt) (L : Nat), Inv st → ingest st L = .ok st' → Inv st') ∧
  (∀ (fixes : Fixes) (st st' : MtpSt) (k : Nat) (commit : Bool), Inv st →
    (1 ≤ k ∨ commit = false) → propose fixes st k commit = .ok st' →
    Inv st' ∧ (commit = false → st' = st) ∧ (commit = true → st'.kvLen = st.kvLen + 1))

theorem V09_MTP_3 : V09_MTP_3_stmt := ⟨reset_inv, ingest_inv, propose_inv⟩

def V09_MTP_4_stmt : Prop :=
  (∀ (st : MtpSt) (L i c : Nat), Inv st → st.kvLen + L ≤ st.cap → i < L →
    ingestVisible st L i c = decide (c ≤ st.kvLen + i)) ∧
  (∀ (st : MtpSt) (k s c : Nat), Inv st → st.kvLen + k ≤ st.cap → s < k →
    stepVisible st s c = decide (c ≤ st.kvLen + s))

theorem V09_MTP_4 : V09_MTP_4_stmt := ⟨visible_ingest, visible_step⟩

open Lux.Registry in
def registry : List Entry := [
  { id := "V09-MTP-1", decl := ``V09_MTP_1, stmt? := ``V09_MTP_1_stmt, status := .proved,
    source := "torch_core/mtp_drafter.py:105, 122, 146, 166-171, 206-210, 274-350",
    note := "reset, ingest and propose (k ≥ 1 or ¬commit_step0) keep kv_len ≤ kv_cap; written \
      slots are < kv_cap, so % kv_cap is the identity (the ring never wraps)." },
  { id := "V09-MTP-2", decl := ``V09_MTP_2, stmt? := ``V09_MTP_2_stmt, status := .refuted,
    source := "torch_core/mtp_drafter.py:311-315, 320, 342-349",
    note := "propose_zero_commit: kv_cap 4, kv_len 4, k = 0, commit_step0 gives kv_len 5; the \
      fixed branch (v09MtpZeroCommit) rejects k = 0. propose_zero_commit_inv: below capacity the \
      call breaks Inv." },
  { id := "V09-MTP-3", decl := ``V09_MTP_3, stmt? := ``V09_MTP_3_stmt, status := .proved,
    source := "torch_core/mtp_drafter.py:144, 166-171, 210, 289-292, 341-349",
    note := "Inv: valid = [0, kv_len) and kv_len ≤ kv_cap. K/V contents of re-masked slots are \
      stale but masked (not modelled). CUDA graph capture is GPU only." },
  { id := "V09-MTP-4", decl := ``V09_MTP_4, stmt? := ``V09_MTP_4_stmt, status := .proved,
    source := "torch_core/mtp_drafter.py:212-226, 291",
    note := "Per KV head; the bias is broadcast over the G query heads (row g·L + i)." }
]

end Lux.Exec.Mtp

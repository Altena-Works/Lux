import Lux.Contract.Divergence
import Lux.Registry.Types

/-!
# Greedy speculative decoding (`Lux.Exec.SpecDecode`)

Core only (no Mathlib, Aeneas or `Lux.Rust`; `Lux.Check` (e) enforces it). No function here
recurses (Lean compiles even structural recursion through a partial `_unsafe_rec`, which
`Lux.Check` (e) rejects): `foldr`, `find?` and `Nat.repeat` carry the loops.

- `verifyGreedy` is `verify_greedy_draft_tokens` (`torch_core/speculative_decode.py:103-137`) on
  the argmax rows `preds` (`argmaxFirst`: torch CPU picks the first maximal index).
- `acceptGreedy fixes eos` adds the `eosInAccepted` divergence (`Lux.Contract.Divergence`, map D2 /
  D14): `.python` returns the Python result unchanged, because `engine/runtime.py:247-282` never
  looks for EOS among the accepted tokens; the fixed spec stops the emitted tokens at the first EOS.
- `propose` is `PromptLookupDrafter.propose_with_confidence` (L49-100): longest suffix n-gram
  first, most recent occurrence first, the occurrence that ends at the corpus end excluded.
- The pure decoding model: the target is a function `f` from the context to its argmax token;
  `greedy` cuts the greedy stream after EOS; `specDecode` runs drafter, verifier and
  `acceptGreedy` until `n` tokens or EOS. `spec_eq_greedy`: with the EOS fix the two are equal
  for every drafter. Floating-point ties and the CUDA verifier kernels are Tier 3 (LX-CG-SPEC-1).
-/

namespace Lux.Exec.SpecDecode

open Lux.Contract.Divergence (Fixes DivId)

/-! ## Verification -/

/-- `torch.argmax` on CPU: the first index of a maximal entry (`0` for an empty row). -/
def argmaxFirst (row : List Int) : Nat :=
  ((row.zipIdx.foldl (fun (b : Option (Int × Nat)) (xi : Int × Nat) => match b with
    | none => some xi
    | some (m, j) => if m < xi.1 then some xi else some (m, j)) none).map (·.2)).getD 0

/-- `verify_greedy_draft_tokens`: `preds[i]` is the argmax after `[cur, d_0, …, d_{i-1}]`.
Emits `preds[i]` while it equals `d[i]` and stops after the first mismatch; when all `K` drafts
match it also emits the bonus `preds[K]`. Returns `(emitted, accepted)`. Python asserts
`len(preds) ≥ K + 1`; the theorems assume it. -/
def verifyGreedy (d preds : List Nat) : List Nat × Nat :=
  (d.zip preds).foldr (fun (xp : Nat × Nat) r => if xp.2 = xp.1 then (xp.2 :: r.1, r.2 + 1) else ([xp.2], 0))
    ([preds.getD d.length 0], 0)

/-- Cut after the first `eos` (inclusive). -/
def cutEos (eos : Option Nat) (l : List Nat) : List Nat :=
  match eos with
  | none => l
  | some e => l.foldr (fun x r => if x = e then [x] else x :: r) []

/-- `.python` (`fixes .eosInAccepted = false`): the Python result. Fixed: the emitted tokens stop
at the first EOS and `accepted` shrinks with them (`|emitted| = accepted + 1` still holds). -/
def acceptGreedy (fixes : Fixes) (eos : Option Nat) (d preds : List Nat) : List Nat × Nat :=
  let r := verifyGreedy d preds
  if fixes .eosInAccepted then
    let em := cutEos eos r.1
    (em, em.length - 1)
  else r

/-! ## Prompt lookup drafter -/

/-- `PromptLookupDrafter` after its `__init__` normalization (`Pld.ofArgs`). -/
structure Pld where
  corpus : List Nat
  maxNgram : Nat := 5
  minNgram : Nat := 1
  draftK : Nat := 4
  deriving Repr

/-- `max_ngram = max(1, ·)`, `min_ngram = max(1, min(·, max_ngram))`, `draft_k = max(1, ·)`. -/
def Pld.ofArgs (corpus : List Nat) (maxNgram minNgram draftK : Int) : Pld :=
  let mx := max 1 maxNgram
  { corpus, maxNgram := mx.toNat, minNgram := (max 1 (min minNgram mx)).toNat,
    draftK := (max 1 draftK).toNat }

/-- `want = draft_k if k is None else max(1, k)`. -/
def Pld.want (p : Pld) (k : Option Int) : Nat :=
  match k with
  | none => p.draftK
  | some k => (max 1 k).toNat

/-- The `(n, i)` pairs in Python's search order: `n` from `max_n` down to `min_ngram`, `i` from
`|corpus| - n - 1` down to `0`. -/
def Pld.order (p : Pld) (maxN : Nat) : List (Nat × Nat) :=
  (List.range (maxN + 1 - p.minNgram)).flatMap fun j =>
    let n := maxN - j
    (List.range (p.corpus.length - n)).map fun t => (n, p.corpus.length - n - 1 - t)

/-- `corpus[i : i+n] == recent[-n:]` and the continuation `corpus[i+n : i+n+want]` is nonempty. -/
def Pld.hit (p : Pld) (recent : List Nat) (want : Nat) (ni : Nat × Nat) : Bool :=
  (p.corpus.drop ni.2).take ni.1 == recent.drop (recent.length - ni.1) &&
    !((p.corpus.drop (ni.2 + ni.1)).take want).isEmpty

/-- `propose_with_confidence(recent, k)`: `(draft, matched n)`, `([], 0)` when nothing matches. -/
def propose (p : Pld) (recent : List Nat) (k : Option Int) : List Nat × Nat :=
  let want := p.want k
  if recent.isEmpty || p.corpus.length < 2 then ([], 0)
  else
    let maxN := min p.maxNgram (min recent.length (p.corpus.length - 1))
    match (p.order maxN).find? (p.hit recent want) with
    | some (n, i) => ((p.corpus.drop (i + n)).take want, n)
    | none => ([], 0)

/-! ## The pure decoding model -/

/-- The next `k` greedy tokens after `ctx` (no EOS). -/
def greedyToks (f : List Nat → Nat) (ctx : List Nat) (k : Nat) : List Nat :=
  Nat.repeat (fun acc => acc ++ [f (ctx ++ acc)]) k []

/-- Greedy decoding of at most `n` tokens that stops after EOS (runtime.py:228-232). -/
def greedy (f : List Nat → Nat) (eos : Option Nat) (n : Nat) (ctx : List Nat) : List Nat :=
  cutEos eos (greedyToks f ctx n)

/-- The verifier's argmax rows in the pure model: row `i` is `f` after `ctx ++ d.take i`. -/
def verifyPreds (f : List Nat → Nat) (ctx d : List Nat) : List Nat :=
  (List.range (d.length + 1)).map fun i => f (ctx ++ d.take i)

/-- One speculative round from `ctx` with `r` tokens left. -/
def specEmit (f : List Nat → Nat) (draft : List Nat → List Nat) (fixes : Fixes) (eos : Option Nat)
    (ctx : List Nat) (r : Nat) : List Nat :=
  let d := draft ctx
  ((acceptGreedy fixes eos d (verifyPreds f ctx d)).1).take r

/-- The round's last emitted token is EOS (the Python loop checks only that token). -/
def stops (eos : Option Nat) (em : List Nat) : Bool :=
  match eos with
  | none => false
  | some e => em.getLast? == some e

/-- `fuel` rounds; every round emits at least one token, so `fuel = n` suffices. -/
def specRun (f : List Nat → Nat) (draft : List Nat → List Nat) (fixes : Fixes) (eos : Option Nat)
    (fuel : Nat) : List Nat → Nat → List Nat :=
  Nat.repeat (fun (k : List Nat → Nat → List Nat) ctx r =>
    if r = 0 then []
    else
      let em := specEmit f draft fixes eos ctx r
      if stops eos em then em else em ++ k (ctx ++ em) (r - em.length)) fuel (fun _ _ => [])

/-- Speculative decoding of at most `n` tokens. -/
def specDecode (f : List Nat → Nat) (draft : List Nat → List Nat) (fixes : Fixes)
    (eos : Option Nat) (n : Nat) (ctx : List Nat) : List Nat :=
  specRun f draft fixes eos n ctx n

/-! ## `verifyGreedy` -/

theorem verifyGreedy_nil (preds : List Nat) : verifyGreedy [] preds = ([preds.getD 0 0], 0) := by
  simp [verifyGreedy]

theorem verifyGreedy_cons (x : Nat) (xs : List Nat) (p : Nat) (ps : List Nat) :
    verifyGreedy (x :: xs) (p :: ps) =
      if p = x then (p :: (verifyGreedy xs ps).1, (verifyGreedy xs ps).2 + 1) else ([p], 0) := by
  simp [verifyGreedy]

/-- `emitted = d[:acc] ++ [preds[acc]]`, the first `acc` drafts agree with `preds`, and the next
one (if any) does not. -/
theorem verifyGreedy_spec (d preds : List Nat) (h : d.length < preds.length) :
    (verifyGreedy d preds).2 ≤ d.length ∧
      (verifyGreedy d preds).1 = d.take (verifyGreedy d preds).2 ++ [preds.getD (verifyGreedy d preds).2 0] ∧
      (∀ i, i < (verifyGreedy d preds).2 → preds.getD i 0 = d.getD i 0) ∧
      ((verifyGreedy d preds).2 < d.length →
        preds.getD (verifyGreedy d preds).2 0 ≠ d.getD (verifyGreedy d preds).2 0) := by
  induction d generalizing preds with
  | nil => simp [verifyGreedy_nil]
  | cons x xs ih =>
    cases preds with
    | nil => simp at h
    | cons p ps =>
      simp only [List.length_cons] at h
      have ih := ih ps (by omega)
      rw [verifyGreedy_cons]
      by_cases hpx : p = x
      · simp only [hpx, ↓reduceIte, List.length_cons, List.take_succ_cons, List.getD_cons_succ,
          List.cons_append]
        refine ⟨by omega, by rw [ih.2.1], ?_, ?_⟩
        · intro i hi
          cases i with
          | zero => simp
          | succ i => simpa using ih.2.2.1 i (by omega)
        · intro hlt; simpa using ih.2.2.2 (by omega)
      · simp only [hpx, ↓reduceIte]
        refine ⟨by simp, by simp, by simp, fun _ => by simpa using hpx⟩

theorem verifyGreedy_length (d preds : List Nat) (h : d.length < preds.length) :
    (verifyGreedy d preds).1.length = (verifyGreedy d preds).2 + 1 := by
  have ⟨h1, h2, _⟩ := verifyGreedy_spec d preds h
  rw [h2]; simp; omega

/-! ## `cutEos` -/

theorem cutEos_cons (e x : Nat) (l : List Nat) :
    cutEos (some e) (x :: l) = if x = e then [x] else x :: cutEos (some e) l := rfl

theorem cutEos_append (e : Nat) (A B : List Nat) :
    cutEos (some e) (A ++ B) = if e ∈ A then cutEos (some e) A else A ++ cutEos (some e) B := by
  induction A with
  | nil => simp [cutEos]
  | cons x xs ih =>
    simp only [List.cons_append, cutEos_cons, List.mem_cons, ih]
    by_cases hx : x = e
    · simp [hx]
    · by_cases hm : e ∈ xs <;> simp [hx, hm, Ne.symm hx]

theorem cutEos_of_not_mem (e : Nat) (A : List Nat) (h : e ∉ A) : cutEos (some e) A = A := by
  have := cutEos_append e A []
  simp [h, cutEos] at this
  exact this

theorem cutEos_getLast (e : Nat) (L : List Nat) (h : e ∈ L) : (cutEos (some e) L).getLast? = some e := by
  induction L with
  | nil => simp at h
  | cons x xs ih =>
    rw [cutEos_cons]
    by_cases hx : x = e
    · simp [hx]
    · have hm : e ∈ xs := by simp at h; rcases h with h | h; exact absurd h.symm hx; exact h
      simp only [hx, ↓reduceIte]
      rw [List.getLast?_cons, ih hm]; rfl

theorem take_cutEos (eos : Option Nat) (L : List Nat) (r : Nat) :
    (cutEos eos L).take r = cutEos eos (L.take r) := by
  cases eos with
  | none => rfl
  | some e =>
    induction L generalizing r with
    | nil => simp [cutEos]
    | cons x xs ih =>
      cases r with
      | zero => simp [cutEos]
      | succ r =>
        rw [cutEos_cons, List.take_succ_cons, cutEos_cons]
        split <;> simp [ih]

theorem cutEos_prefix (eos : Option Nat) (L : List Nat) : ∃ k, cutEos eos L = L.take k := by
  cases eos with
  | none => exact ⟨L.length, by simp [cutEos]⟩
  | some e =>
    induction L with
    | nil => exact ⟨0, rfl⟩
    | cons x xs ih =>
      obtain ⟨k, hk⟩ := ih
      rw [cutEos_cons]
      split
      · exact ⟨1, rfl⟩
      · exact ⟨k + 1, by simp [hk]⟩

theorem cutEos_ne_nil (eos : Option Nat) (L : List Nat) (h : L ≠ []) : cutEos eos L ≠ [] := by
  cases eos with
  | none => exact h
  | some e =>
    cases L with
    | nil => exact absurd rfl h
    | cons x xs => rw [cutEos_cons]; split <;> simp

/-! ## `acceptGreedy` -/

theorem acceptGreedy_fst (fixes : Fixes) (eos : Option Nat) (d preds : List Nat)
    (h : fixes .eosInAccepted = true ∨ eos = none) :
    (acceptGreedy fixes eos d preds).1 = cutEos eos (verifyGreedy d preds).1 := by
  unfold acceptGreedy
  rcases h with h | h
  · simp [h]
  · subst h; split <;> rfl

/-- `|emitted| = accepted + 1`, the accepted tokens are the draft prefix and each agrees with the
argmax row, for both `.python` and the fix. -/
theorem accept_prefix (fixes : Fixes) (eos : Option Nat) (d preds : List Nat)
    (h : d.length < preds.length) :
    (acceptGreedy fixes eos d preds).1.length = (acceptGreedy fixes eos d preds).2 + 1 ∧
      (acceptGreedy fixes eos d preds).1.take (acceptGreedy fixes eos d preds).2 =
        d.take (acceptGreedy fixes eos d preds).2 ∧
      ∀ i, i < (acceptGreedy fixes eos d preds).2 → preds.getD i 0 = d.getD i 0 := by
  have ⟨hle, hem, hagree, _⟩ := verifyGreedy_spec d preds h
  have hlen := verifyGreedy_length d preds h
  have hdl : (d.take (verifyGreedy d preds).2).length = (verifyGreedy d preds).2 := by
    simp; omega
  unfold acceptGreedy
  split
  · simp only
    obtain ⟨k, hk⟩ := cutEos_prefix eos (verifyGreedy d preds).1
    have hne := cutEos_ne_nil eos (verifyGreedy d preds).1 (by
      intro h0; rw [h0] at hlen; simp at hlen)
    generalize cutEos eos (verifyGreedy d preds).1 = em at hk hne
    have hpos : 0 < em.length := by
      cases em with
      | nil => exact absurd rfl hne
      | cons _ _ => simp
    have hkl : em.length ≤ (verifyGreedy d preds).2 + 1 := by
      rw [hk, List.length_take, hlen]; exact Nat.min_le_right _ _
    have hkk : em.length ≤ k := by rw [hk, List.length_take]; exact Nat.min_le_left _ _
    refine ⟨by omega, ?_, fun i hi => hagree i (by omega)⟩
    rw [show em.take (em.length - 1) = ((verifyGreedy d preds).1.take k).take (em.length - 1)
      from by rw [← hk], List.take_take, Nat.min_eq_left (by omega), hem,
      List.take_append_of_le_length (by omega), List.take_take, Nat.min_eq_left (by omega)]
  · simp only
    refine ⟨hlen, ?_, hagree⟩
    rw [hem, List.take_append_of_le_length (by omega), List.take_take, Nat.min_self]

/-! ## Greedy tokens -/

theorem greedyToks_succ (f : List Nat → Nat) (ctx : List Nat) (k : Nat) :
    greedyToks f ctx (k + 1) = greedyToks f ctx k ++ [f (ctx ++ greedyToks f ctx k)] := rfl

theorem greedyToks_length (f : List Nat → Nat) (ctx : List Nat) (k : Nat) :
    (greedyToks f ctx k).length = k := by
  induction k with
  | zero => rfl
  | succ k ih => rw [greedyToks_succ]; simp [ih]

theorem greedyToks_add (f : List Nat → Nat) (ctx : List Nat) (a b : Nat) :
    greedyToks f ctx (a + b) = greedyToks f ctx a ++ greedyToks f (ctx ++ greedyToks f ctx a) b := by
  induction b with
  | zero => simp [greedyToks, Nat.repeat]
  | succ b ih => rw [← Nat.add_assoc, greedyToks_succ, ih, greedyToks_succ]; simp

theorem greedyToks_take (f : List Nat → Nat) (ctx : List Nat) (k m : Nat) :
    (greedyToks f ctx k).take m = greedyToks f ctx (min k m) := by
  by_cases h : m ≤ k
  · obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le h
    rw [greedyToks_add, List.take_append_of_le_length (by rw [greedyToks_length]; exact Nat.le_refl _),
      List.take_of_length_le (by rw [greedyToks_length]; exact Nat.le_refl _), Nat.min_eq_right h]
  · rw [List.take_of_length_le (by rw [greedyToks_length]; omega), Nat.min_eq_left (by omega)]

/-- In the pure model the verifier emits exactly the next `accepted + 1` greedy tokens. -/
theorem verify_eq_greedy (f : List Nat → Nat) (ctx d : List Nat) :
    (verifyGreedy d (verifyPreds f ctx d)).1 =
      greedyToks f ctx ((verifyGreedy d (verifyPreds f ctx d)).2 + 1) := by
  have hl : d.length < (verifyPreds f ctx d).length := by simp [verifyPreds]
  have ⟨hle, hem, hagree, _⟩ := verifyGreedy_spec d _ hl
  generalize hacc : (verifyGreedy d (verifyPreds f ctx d)).2 = acc at hle hem hagree
  have hp : ∀ i, i ≤ d.length → (verifyPreds f ctx d).getD i 0 = f (ctx ++ d.take i) := by
    intro i hi
    simp [verifyPreds, List.getD_eq_getElem?_getD, Nat.lt_succ_of_le hi]
  have htake : ∀ i, i ≤ acc → d.take i = greedyToks f ctx i := by
    intro i hi
    induction i with
    | zero => rfl
    | succ i ih =>
      rw [greedyToks_succ, ← ih (by omega), List.take_add_one, List.getElem?_eq_getElem (by omega)]
      have := hagree i (by omega)
      rw [hp i (by omega), List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega)] at this
      simp [this]
  rw [hem, greedyToks_succ, htake acc (Nat.le_refl _), hp acc hle, htake acc (Nat.le_refl _)]

/-! ## `spec_eq_greedy` -/

theorem specRun_succ (f : List Nat → Nat) (draft : List Nat → List Nat) (fixes : Fixes)
    (eos : Option Nat) (fuel : Nat) (ctx : List Nat) (r : Nat) :
    specRun f draft fixes eos (fuel + 1) ctx r =
      if r = 0 then []
      else if stops eos (specEmit f draft fixes eos ctx r) then specEmit f draft fixes eos ctx r
      else specEmit f draft fixes eos ctx r ++ specRun f draft fixes eos fuel
        (ctx ++ specEmit f draft fixes eos ctx r) (r - (specEmit f draft fixes eos ctx r).length) := rfl

theorem specRun_eq (f : List Nat → Nat) (draft : List Nat → List Nat) (fixes : Fixes)
    (eos : Option Nat) (hfix : fixes .eosInAccepted = true ∨ eos = none) :
    ∀ fuel ctx r, r ≤ fuel → specRun f draft fixes eos fuel ctx r = cutEos eos (greedyToks f ctx r) := by
  intro fuel
  induction fuel with
  | zero =>
    intro ctx r hr
    have : r = 0 := by omega
    subst this
    cases eos <;> rfl
  | succ fuel ih =>
    intro ctx r hr
    rw [specRun_succ]
    split
    · rename_i h0; subst h0; cases eos <;> rfl
    · rename_i h0
      -- the emitted tokens are a cut greedy prefix of length `t`
      have hem : specEmit f draft fixes eos ctx r =
          cutEos eos (greedyToks f ctx (min ((verifyGreedy (draft ctx)
            (verifyPreds f ctx (draft ctx))).2 + 1) r)) := by
        unfold specEmit
        simp only
        rw [acceptGreedy_fst fixes eos _ _ hfix, verify_eq_greedy, take_cutEos, greedyToks_take]
      generalize (verifyGreedy (draft ctx) (verifyPreds f ctx (draft ctx))).2 = acc at hem
      have ht1 : 1 ≤ min (acc + 1) r := by omega
      generalize ht : min (acc + 1) r = t at hem ht1
      have htr : t ≤ r := by omega
      have hsplit := greedyToks_add f ctx t (r - t)
      rw [Nat.add_sub_cancel' htr] at hsplit
      rw [hem, hsplit]
      cases eos with
      | none =>
        simp only [stops, cutEos, Bool.false_eq_true, ↓reduceIte]
        rw [greedyToks_length, ih _ _ (by omega)]; rfl
      | some e =>
        by_cases hin : e ∈ greedyToks f ctx t
        · have hst : stops (some e) (cutEos (some e) (greedyToks f ctx t)) = true := by
            simp [stops, cutEos_getLast e _ hin]
          rw [cutEos_append]
          simp only [hst, hin, ↓reduceIte]
        · have hst : stops (some e) (cutEos (some e) (greedyToks f ctx t)) = false := by
            rw [cutEos_of_not_mem e _ hin]
            cases hl : (greedyToks f ctx t).getLast? with
            | none => simp [stops, hl]
            | some y =>
              have hy : y ≠ e := fun hy => hin (hy ▸ List.mem_of_getLast? hl)
              simp [stops, hl, hy]
          rw [cutEos_append]
          simp only [hst, hin, Bool.false_eq_true, ↓reduceIte]
          rw [cutEos_of_not_mem e _ hin, greedyToks_length, ih _ _ (by omega)]

/-- With the EOS fix (or without an EOS id), speculative decoding emits exactly the greedy tokens,
for every drafter. -/
theorem spec_eq_greedy (f : List Nat → Nat) (draft : List Nat → List Nat) (fixes : Fixes)
    (eos : Option Nat) (hfix : fixes .eosInAccepted = true ∨ eos = none) (n : Nat) (ctx : List Nat) :
    specDecode f draft fixes eos n ctx = greedy f eos n ctx :=
  specRun_eq f draft fixes eos hfix n ctx n (Nat.le_refl n)

/-! ## `propose` -/

/-- A proposal is a real occurrence: the `n` corpus tokens at `i` equal the last `n` recent
tokens, the occurrence ends before the corpus end, and the draft is what follows it. -/
theorem pld_sound (p : Pld) (recent : List Nat) (k : Option Int) (cand : List Nat) (n : Nat)
    (h : propose p recent k = (cand, n)) (hc : cand ≠ []) :
    ∃ i, i + n < p.corpus.length ∧ (p.corpus.drop i).take n = recent.drop (recent.length - n) ∧
      cand = (p.corpus.drop (i + n)).take (p.want k) ∧ n ≤ recent.length ∧ p.minNgram ≤ n ∧
      n ≤ p.maxNgram := by
  unfold propose at h
  simp only at h
  split at h
  · simp at h; exact absurd h.1 hc
  · rename_i hne
    split at h
    · rename_i n' i hfind
      simp only [Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      have hmem := List.mem_of_find?_eq_some hfind
      have hhit := List.find?_some hfind
      simp only [Pld.order, List.mem_flatMap, List.mem_range, List.mem_map, Prod.mk.injEq] at hmem
      obtain ⟨j, hj, t, ht, rfl, rfl⟩ := hmem
      simp only [Pld.hit, Bool.and_eq_true, beq_iff_eq] at hhit
      simp only [Bool.or_eq_true, decide_eq_true_eq, List.isEmpty_iff, not_or] at hne
      refine ⟨_, by omega, hhit.1, rfl, by omega, by omega, by omega⟩
    · simp at h; exact absurd h.1 hc

/-! ## Vectors -/

/-- torch picks the first of tied maxima. -/
theorem argmax_ties : argmaxFirst [3, 7, 7, -1] = 1 ∧ argmaxFirst [] = 0 ∧ argmaxFirst [-5] = 0 := by
  decide +kernel

/-- All 3 drafts accepted: 4 tokens; a mismatch at 1: `[preds 0, preds 1]`, accepted 1. -/
theorem verify_vectors :
    verifyGreedy [5, 6, 7] [5, 6, 7, 8] = ([5, 6, 7, 8], 3) ∧
      verifyGreedy [5, 6, 7] [5, 9, 7, 8] = ([5, 9], 1) ∧ verifyGreedy [] [4] = ([4], 0) := by
  decide +kernel

/-- `eosInAccepted`: EOS (`6`) accepted mid-draft. Python keeps the tokens after it; the fix
stops there. -/
theorem accept_eos_divergence :
    acceptGreedy Lux.Contract.Divergence.python (some 6) [5, 6, 7] [5, 6, 7, 8] = ([5, 6, 7, 8], 3) ∧
      acceptGreedy Lux.Contract.Divergence.fixed (some 6) [5, 6, 7] [5, 6, 7, 8] = ([5, 6], 1) := by
  decide +kernel

/-- In the pure model the Python loop runs past an accepted EOS: target `f ctx = |ctx|`, perfect
drafts, EOS `1`. Greedy stops at `[0, 1]`; `.python` emits `[0, 1, 2, 3]`. -/
theorem spec_python_eos_counterexample :
    greedy (fun c => c.length) (some 1) 4 [] = [0, 1] ∧
      specDecode (fun c => c.length) (fun c => [c.length, c.length + 1, c.length + 2])
        Lux.Contract.Divergence.python (some 1) 4 [] = [0, 1, 2, 3] ∧
      specDecode (fun c => c.length) (fun c => [c.length, c.length + 1, c.length + 2])
        Lux.Contract.Divergence.fixed (some 1) 4 [] = [0, 1] := by decide +kernel

/-- Longest n-gram first (`[1, 2]` at 3, not `[2]` at 4), then the most recent occurrence. -/
theorem pld_vectors :
    propose { corpus := [1, 2, 3, 1, 2, 4, 2] } [1, 2] none = ([4, 2], 2) ∧
      propose { corpus := [1, 2, 3, 1, 2, 4, 2] } [9, 2] none = ([4, 2], 1) ∧
      propose { corpus := [7, 8] } [8] none = ([], 0) ∧
      propose { corpus := [1, 2, 3, 1, 2, 4, 2] } [] none = ([], 0) := by decide +kernel

/-! ## Registry -/

def LX_SPEC_ACC_1_stmt : Prop :=
  ∀ (fixes : Fixes) (eos : Option Nat) (d preds : List Nat), d.length < preds.length →
    (acceptGreedy fixes eos d preds).1.length = (acceptGreedy fixes eos d preds).2 + 1 ∧
      (acceptGreedy fixes eos d preds).1.take (acceptGreedy fixes eos d preds).2 =
        d.take (acceptGreedy fixes eos d preds).2 ∧
      ∀ i, i < (acceptGreedy fixes eos d preds).2 → preds.getD i 0 = d.getD i 0

theorem LX_SPEC_ACC_1 : LX_SPEC_ACC_1_stmt := fun fixes eos d preds h => accept_prefix fixes eos d preds h

theorem LX_SPEC_ACC_1_nonvacuous :
    ∃ (_fixes : Fixes) (_eos : Option Nat) (d preds : List Nat), d.length < preds.length :=
  ⟨Lux.Contract.Divergence.fixed, some 6, [5, 6, 7], [5, 6, 7, 8], by decide⟩

def LX_SPEC_PLD_1_stmt : Prop :=
  ∀ (p : Pld) (recent : List Nat) (k : Option Int) (cand : List Nat) (n : Nat),
    propose p recent k = (cand, n) → cand ≠ [] →
      ∃ i, i + n < p.corpus.length ∧ (p.corpus.drop i).take n = recent.drop (recent.length - n) ∧
        cand = (p.corpus.drop (i + n)).take (p.want k) ∧ n ≤ recent.length ∧ p.minNgram ≤ n ∧
        n ≤ p.maxNgram

theorem LX_SPEC_PLD_1 : LX_SPEC_PLD_1_stmt := pld_sound

theorem LX_SPEC_PLD_1_nonvacuous :
    ∃ (p : Pld) (recent : List Nat) (k : Option Int) (cand : List Nat) (n : Nat),
      propose p recent k = (cand, n) ∧ cand ≠ [] :=
  ⟨{ corpus := [1, 2, 3, 1, 2, 4, 2] }, [1, 2], none, [4, 2], 2, pld_vectors.1, by decide⟩

def LIT_2611_1_stmt : Prop :=
  ∀ (f : List Nat → Nat) (draft : List Nat → List Nat) (eos : Option Nat) (n : Nat) (ctx : List Nat),
    specDecode f draft Lux.Contract.Divergence.fixed eos n ctx = greedy f eos n ctx

theorem LIT_2611_1 : LIT_2611_1_stmt := fun f draft eos n ctx =>
  spec_eq_greedy f draft _ eos (Or.inl rfl) n ctx

open Lux.Registry in
def registry : List Entry := [
  { id := "LX-SPEC-ACC-1", decl := ``LX_SPEC_ACC_1, stmt? := ``LX_SPEC_ACC_1_stmt,
    nonvacuous? := ``LX_SPEC_ACC_1_nonvacuous, status := .proved,
    source := "torch_core/speculative_decode.py:103-137",
    note := "accept_len and accept_prefix for .python and the eosInAccepted fix; the accepted \
      drafts agree with the argmax rows (argmaxFirst = first maximal index). \
      accept_eos_divergence is the eosInAccepted divergence case." },
  { id := "LX-SPEC-PLD-1", decl := ``LX_SPEC_PLD_1, stmt? := ``LX_SPEC_PLD_1_stmt,
    nonvacuous? := ``LX_SPEC_PLD_1_nonvacuous, status := .proved,
    source := "torch_core/speculative_decode.py:49-100",
    note := "pld_sound. The search order (longest n first, most recent occurrence first) is the \
      definition (Pld.order + find?); its maximality is not stated. Pld fields are taken \
      normalized (Pld.ofArgs)." },
  { id := "LIT-2611-1", decl := ``LIT_2611_1, stmt? := ``LIT_2611_1_stmt, status := .proved,
    source := "paper 2611.12464 abstract; torch_core/phrase_drafter.py:1",
    note := "spec_eq_greedy on the pure model (target = deterministic argmax function, any \
      drafter), shared with Exec.Decode. Holds for any Fixes with eosInAccepted fixed or no EOS \
      id; spec_python_eos_counterexample shows .python with an EOS id differs." }
]

end Lux.Exec.SpecDecode

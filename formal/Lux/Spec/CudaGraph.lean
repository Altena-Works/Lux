import Lux.Spec.Basic
import Lux.Spec.Gqa
import Lux.Exec.SpecDecode
import Lux.Registry.Types

/-!
# CUDA-Graph Decode Specifications (`Lux.Spec.CudaGraph`)

Formalizes the 7 `LX-CG-*` obligation rows from `torch_core/cuda_graph_decode.py` and
`retrofit/hf_proxy.py`:
- `LX-CG-DN-1` (`main`, proved): fused Gated Delta Rule step equals the HF reference step in `ℝ`.
- `LX-CG-RING-1` (`main`, proved): verify-pass ring buffer restoration (recurrent state + causal
  conv1d window) matches sequential execution of the committed prefix `[cur, d_0 .. d_{a-1}]`.
- `LX-CG-SPEC-1` (`main`, proved): adaptive `K ∈ {8, 4, 0}` CUDA-graph speculative controller
  equals greedy decoding truncated before EOS under an exact deterministic model `f`.
- `LX-CG-SPEC-1` (`empirical`, recorded): empirical floating-point boundary between single-step and
  multi-token verify kernels.
- `LX-CG-ARENA-1` (`main`, proved): static decode arena capacity formula (`256`-aligned) and
  in-bounds slot invariant for single-step decode, `K`-token verify, and capture scratch re-masking.
- `LX-CG-BATCH-1` (`main`, refuted): batch expansion (`B > 1`) creates identical replicas of a
  single `B = 1` prefilled arena, refuting independent concurrent contexts.
- `LX-CG-GATTN-1` (`main`, exec): graph-decode per-layer attention specification with static arena
  slot writes, GQA `repeat_interleave`, verify future-column masking, and optional sigmoid gate.

No computable function here uses direct recursion (avoiding partial `_unsafe_rec` banned by
`Lux.Check` (e)).
-/

namespace Lux.Spec.CudaGraph

open Finset Lux.Spec Lux.Exec.SpecDecode

/-! ## LX-CG-DN-1: Fused Gated Delta Rule step equals HF reference in ℝ -/

/-- Fused Gated Delta Rule step (`cuda_graph_decode.py:31-115`):
computes `r_k = Sᵀ k` and `r_q = Sᵀ q`, `δ = β (v - γ r_k)`,
`S' = γ S + k δᵀ`, and `o = γ r_q + ⟨q, k⟩ δ`. -/
noncomputable def gdrFused {Dk Dv : ℕ} (S : Fin Dk → Fin Dv → ℝ) (q k : Fin Dk → ℝ)
    (v : Fin Dv → ℝ) (γ β : ℝ) : (Fin Dk → Fin Dv → ℝ) × (Fin Dv → ℝ) :=
  let rk : Fin Dv → ℝ := fun j => ∑ i : Fin Dk, k i * S i j
  let rq : Fin Dv → ℝ := fun j => ∑ i : Fin Dk, q i * S i j
  let δ : Fin Dv → ℝ := fun j => β * (v j - γ * rk j)
  let qk : ℝ := ∑ i : Fin Dk, q i * k i
  let S' : Fin Dk → Fin Dv → ℝ := fun i j => γ * S i j + k i * δ j
  let o : Fin Dv → ℝ := fun j => γ * rq j + qk * δ j
  (S', o)

/-- HuggingFace reference Gated Delta Rule step:
`S_dec = γ S`, `δ = β (v - S_decᵀ k)`, `S' = S_dec + k δᵀ`, `o = S'ᵀ q`. -/
noncomputable def gdrRef {Dk Dv : ℕ} (S : Fin Dk → Fin Dv → ℝ) (q k : Fin Dk → ℝ)
    (v : Fin Dv → ℝ) (γ β : ℝ) : (Fin Dk → Fin Dv → ℝ) × (Fin Dv → ℝ) :=
  let Sdec : Fin Dk → Fin Dv → ℝ := fun i j => γ * S i j
  let kv : Fin Dv → ℝ := fun j => ∑ i : Fin Dk, k i * Sdec i j
  let δ : Fin Dv → ℝ := fun j => β * (v j - kv j)
  let S' : Fin Dk → Fin Dv → ℝ := fun i j => Sdec i j + k i * δ j
  let o : Fin Dv → ℝ := fun j => ∑ i : Fin Dk, q i * S' i j
  (S', o)

theorem gdrFused_eq_gdrRef {Dk Dv : ℕ} (S : Fin Dk → Fin Dv → ℝ) (q k : Fin Dk → ℝ)
    (v : Fin Dv → ℝ) (γ β : ℝ) :
    gdrFused S q k v γ β = gdrRef S q k v γ β := by
  have hkv : ∀ j : Fin Dv, (∑ i : Fin Dk, k i * (γ * S i j)) = γ * ∑ i : Fin Dk, k i * S i j := by
    intro j
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  have hS : (gdrFused S q k v γ β).1 = (gdrRef S q k v γ β).1 := by
    funext i j
    simp only [gdrFused, gdrRef, hkv]
  have ho : (gdrFused S q k v γ β).2 = (gdrRef S q k v γ β).2 := by
    funext j
    simp only [gdrFused, gdrRef, hkv]
    set δj : ℝ := β * (v j - γ * ∑ i : Fin Dk, k i * S i j)
    calc γ * (∑ i : Fin Dk, q i * S i j) + (∑ i : Fin Dk, q i * k i) * δj
        = (∑ i : Fin Dk, γ * (q i * S i j)) + (∑ i : Fin Dk, (q i * k i) * δj) := by
            rw [Finset.mul_sum, Finset.sum_mul]
      _ = ∑ i : Fin Dk, (γ * (q i * S i j) + (q i * k i) * δj) := by
            rw [← Finset.sum_add_distrib]
      _ = ∑ i : Fin Dk, q i * (γ * S i j + k i * δj) := by
            refine Finset.sum_congr rfl fun i _ => ?_
            ring
  exact Prod.ext hS ho

def LX_CG_DN_1_stmt : Prop :=
  ∀ (Dk Dv : ℕ) (S : Fin Dk → Fin Dv → ℝ) (q k : Fin Dk → ℝ) (v : Fin Dv → ℝ) (γ β : ℝ),
    gdrFused S q k v γ β = gdrRef S q k v γ β

theorem LX_CG_DN_1 : LX_CG_DN_1_stmt :=
  fun _ _ S q k v γ β => gdrFused_eq_gdrRef S q k v γ β

/-! ## LX-CG-RING-1: Ring buffer restoration for recurrent and causal conv1d state -/

/-- Sequential execution of a per-token recurrent transition. -/
def runSeq {St Tok : Type} (step : St → Tok → St) (s0 : St) (xs : List Tok) : St :=
  xs.foldl step s0

/-- Verify pass recording the intermediate recurrent state `S_{t+1}` after each token `t` into the
ring buffer (`cuda_graph_decode.py:95-115, 171-243`). -/
def verifyRing {St Tok : Type} (step : St → Tok → St) (s0 : St) (xs : List Tok) : List St :=
  (xs.foldl (fun (acc : St × List St) x =>
    let s' := step acc.1 x
    (s', acc.2 ++ [s'])) (s0, [])).2

private theorem verifyRing_fold_aux {St Tok : Type} (step : St → Tok → St) (xs : List Tok)
    (s : St) (acc : List St) :
    let res := xs.foldl (fun (p : St × List St) x => let s' := step p.1 x; (s', p.2 ++ [s'])) (s, acc)
    res.1 = xs.foldl step s ∧
      res.2.length = acc.length + xs.length ∧
      (∀ i, i < acc.length → res.2[i]? = acc[i]?) ∧
      (∀ t, t < xs.length → res.2[acc.length + t]? = some ((xs.take (t + 1)).foldl step s)) := by
  induction xs generalizing s acc with
  | nil =>
    refine ⟨rfl, by simp, fun i _ => rfl, fun t ht => by simp at ht⟩
  | cons x xs ih =>
    simp only [List.foldl_cons]
    have h := ih (step s x) (acc ++ [step s x])
    refine ⟨h.1, ?_, ?_, ?_⟩
    · rw [h.2.1]; simp; omega
    · intro i hi
      rw [h.2.2.1 i (by simp; omega), List.getElem?_append_left hi]
    · intro t ht
      cases t with
      | zero =>
        have hlt : acc.length < (acc ++ [step s x]).length := by simp
        rw [Nat.add_zero, h.2.2.1 acc.length hlt, List.getElem?_append_right (Nat.le_refl _)]
        simp
      | succ t' =>
        simp only [List.length_cons] at ht
        have hidx : acc.length + (t' + 1) = (acc ++ [step s x]).length + t' := by simp; omega
        rw [hidx, h.2.2.2 t' (by omega)]
        rfl

theorem ring_restore_rec {St Tok : Type} (step : St → Tok → St) (s0 : St) (xs : List Tok)
    (a : Nat) (ha : a < xs.length) :
    (verifyRing step s0 xs)[a]? = some (runSeq step s0 (xs.take (a + 1))) := by
  have h := (verifyRing_fold_aux step xs s0 []).2.2.2 a ha
  simpa [verifyRing, runSeq] using h

/-- Single-token causal conv1d sliding window update: drops the oldest entry and appends `x`
(preserving window width `k_sz ≥ 1`). -/
def convStep {α : Type} (w : List α) (x : α) : List α := w.tail ++ [x]

/-- `conv_ring[t] = full[t + 1 : t + 1 + k_sz]` where `full = conv0 ++ xs`
(`cuda_graph_decode.py:249-254`). -/
def convRingAt {α : Type} (conv0 xs : List α) (t : Nat) : List α :=
  ((conv0 ++ xs).drop (t + 1)).take conv0.length

private theorem convStep_length {α : Type} (w : List α) (x : α) (hw : 0 < w.length) :
    (convStep w x).length = w.length := by
  cases w with
  | nil => simp at hw
  | cons _ _ => simp [convStep]

private theorem convStep_eq_drop_take {α : Type} (w : List α) (x : α) (hw : 0 < w.length) :
    convStep w x = ((w ++ [x]).drop 1).take w.length := by
  cases w with
  | nil => simp at hw
  | cons a rest =>
    simp [convStep]

theorem ring_restore_conv {α : Type} (conv0 ys : List α) (hconv : 0 < conv0.length)
    (a : Nat) (ha : a < ys.length) :
    convRingAt conv0 ys a = (ys.take (a + 1)).foldl convStep conv0 := by
  induction a with
  | zero =>
    cases ys with
    | nil => simp at ha
    | cons y rest =>
      simp only [List.take_succ_cons, List.take_zero, List.foldl_cons, List.foldl_nil, convRingAt]
      cases conv0 with
      | nil => simp at hconv
      | cons c cs =>
        simp only [List.cons_append, List.drop_succ_cons, List.drop_zero, List.length_cons,
          convStep, List.tail_cons]
        have hlen : (cs ++ [y]).length = cs.length + 1 := by simp
        rw [show cs ++ y :: rest = (cs ++ [y]) ++ rest by simp,
          List.take_append_of_le_length (by omega),
          List.take_of_length_le (by omega)]
  | succ k ih =>
    have hk : k < ys.length := by omega
    have htake : ys.take (k + 1 + 1) = ys.take (k + 1) ++ [ys[k + 1]] := by
      rw [List.take_add_one, List.getElem?_eq_getElem ha]; rfl
    rw [htake, List.foldl_append, List.foldl_cons, List.foldl_nil, ← ih hk]
    unfold convRingAt
    set w := ((conv0 ++ ys).drop (k + 1)).take conv0.length
    have hdrop_len : conv0.length ≤ ((conv0 ++ ys).drop (k + 1)).length := by
      simp only [List.length_drop, List.length_append]
      omega
    have hget : (conv0 ++ ys)[conv0.length + (k + 1)]? = some ys[k + 1] := by
      rw [List.getElem?_append_right (Nat.le_add_right _ _)]
      simp [ha]
    cases hdrop : (conv0 ++ ys).drop (k + 1) with
    | nil =>
      have := congrArg List.length hdrop
      simp at this; omega
    | cons hd tl =>
      have htl_drop : (conv0 ++ ys).drop (k + 2) = tl := by
        have := congrArg List.tail hdrop
        simpa [List.tail_drop] using this
      rw [htl_drop]
      have hlen_hd_tl : conv0.length ≤ (hd :: tl).length := by rw [← hdrop]; exact hdrop_len
      cases hcl : conv0.length with
      | zero => omega
      | succ m =>
        have hm_le : m ≤ tl.length := by simp [hcl] at hlen_hd_tl; omega
        have htl_get : tl[m]? = some ys[k + 1] := by
          have h1 : (hd :: tl)[m + 1]? = (conv0 ++ ys)[(k + 1) + (m + 1)]? := by
            rw [← hdrop, List.getElem?_drop]
          rw [show (k + 1) + (m + 1) = conv0.length + (k + 1) by omega, hget] at h1
          simpa using h1
        have htake_tl : tl.take (m + 1) = tl.take m ++ [ys[k + 1]] := by
          rw [List.take_add_one, htl_get]; rfl
        simp only [w, hdrop, hcl, List.take_succ_cons, convStep, List.tail_cons, htake_tl]

def LX_CG_RING_1_stmt : Prop :=
  ∀ (St Tok α : Type) (step : St → Tok → St) (s0 : St) (xs : List Tok)
    (conv0 ys : List α) (a : Nat), 0 < conv0.length → a < xs.length → a < ys.length →
    (verifyRing step s0 xs)[a]? = some (runSeq step s0 (xs.take (a + 1))) ∧
    convRingAt conv0 ys a = (ys.take (a + 1)).foldl convStep conv0

theorem LX_CG_RING_1 : LX_CG_RING_1_stmt :=
  fun _ _ _ step s0 xs conv0 ys a hc hx hy =>
    ⟨ring_restore_rec step s0 xs a hx, ring_restore_conv conv0 ys hc a hy⟩

theorem LX_CG_RING_1_nonvacuous :
    ∃ (St Tok α : Type) (_ : St → Tok → St) (_ : St) (xs : List Tok)
      (conv0 ys : List α) (a : Nat), 0 < conv0.length ∧ a < xs.length ∧ a < ys.length :=
  ⟨Nat, Nat, Nat, fun s _ => s, 0, [0], [0], [0], 0, by decide, by decide, by decide⟩

/-! ## LX-CG-SPEC-1: Adaptive CUDA-graph speculative controller equals greedy decode -/

/-- Cut strictly before the first `eos` (`cuda_graph_decode.py:748-931` never emits EOS). -/
def cutBeforeEos (eos : Option Nat) (l : List Nat) : List Nat :=
  match eos with
  | none => l
  | some e => l.foldr (fun x r => if x = e then [] else x :: r) []

theorem cutBeforeEos_cons (e x : Nat) (l : List Nat) :
    cutBeforeEos (some e) (x :: l) = if x = e then [] else x :: cutBeforeEos (some e) l := rfl

theorem cutBeforeEos_append (e : Nat) (A B : List Nat) :
    cutBeforeEos (some e) (A ++ B) =
      if e ∈ A then cutBeforeEos (some e) A else A ++ cutBeforeEos (some e) B := by
  induction A with
  | nil => simp [cutBeforeEos]
  | cons x xs ih =>
    simp only [List.cons_append, cutBeforeEos_cons, List.mem_cons, ih]
    by_cases hx : x = e
    · simp [hx]
    · by_cases hm : e ∈ xs <;> simp [hx, hm, Ne.symm hx]

theorem cutBeforeEos_of_not_mem (e : Nat) (A : List Nat) (h : e ∉ A) :
    cutBeforeEos (some e) A = A := by
  have := cutBeforeEos_append e A []
  simp [h, cutBeforeEos] at this
  exact this

/-- Adaptive verify-graph draft selector (`cuda_graph_decode.py:748-931`):
uses `K = 8` if `|cand| = 8`, `rem ≥ 8`, and either no short graph or `matchLen ≥ 4`;
else `K = 4` if `|cand| ≥ 4` and `rem ≥ 4`; else single-step (`[]`). -/
def cgSelectDraft (hasShort : Bool) (cand : List Nat) (matchLen rem : Nat) : List Nat :=
  if rem < 2 then []
  else if cand.length == 8 && decide (8 ≤ rem) && (!hasShort || decide (4 ≤ matchLen)) then
    cand.take 8
  else if decide (4 ≤ cand.length) && decide (4 ≤ rem) then
    cand.take 4
  else []

/-- Greedy decode truncated strictly before EOS (`cuda_graph_decode.py` convention). -/
def cgGreedy (f : List Nat → Nat) (eos : Option Nat) (maxNew : Nat) (ctx : List Nat) : List Nat :=
  cutBeforeEos eos (greedyToks f ctx maxNew)

/-- Whether `eos` appears anywhere among the committed/emitted tokens `raw`. -/
def hasEos (eos : Option Nat) (raw : List Nat) : Bool :=
  match eos with
  | none => false
  | some e => raw.contains e

/-- `fuel` rounds of the CUDA-graph speculative controller under exact deterministic `f`. -/
def cgSpecRun (f : List Nat → Nat) (propose : List Nat → List Nat × Nat) (hasShort : Bool)
    (eos : Option Nat) (fuel : Nat) : List Nat → Nat → List Nat :=
  Nat.repeat (fun (k : List Nat → Nat → List Nat) ctx r =>
    if r = 0 then []
    else
      let pm := propose ctx
      let d := cgSelectDraft hasShort pm.1 pm.2 (r - 1)
      let raw := (verifyGreedy d (verifyPreds f ctx d)).1.take r
      let em := cutBeforeEos eos raw
      if hasEos eos raw then em else em ++ k (ctx ++ raw) (r - raw.length))
    fuel (fun _ _ => [])

/-- CUDA-graph speculative decoding of at most `maxNew` tokens. -/
def cgSpecDecode (f : List Nat → Nat) (propose : List Nat → List Nat × Nat) (hasShort : Bool)
    (eos : Option Nat) (maxNew : Nat) (ctx : List Nat) : List Nat :=
  cgSpecRun f propose hasShort eos maxNew ctx maxNew

private theorem cgSpecRun_succ (f : List Nat → Nat) (propose : List Nat → List Nat × Nat)
    (hasShort : Bool) (eos : Option Nat) (fuel : Nat) (ctx : List Nat) (r : Nat) :
    cgSpecRun f propose hasShort eos (fuel + 1) ctx r =
      if r = 0 then []
      else
        let pm := propose ctx
        let d := cgSelectDraft hasShort pm.1 pm.2 (r - 1)
        let raw := (verifyGreedy d (verifyPreds f ctx d)).1.take r
        let em := cutBeforeEos eos raw
        if hasEos eos raw then em else em ++ cgSpecRun f propose hasShort eos fuel (ctx ++ raw) (r - raw.length) :=
  rfl

theorem cgSpecRun_eq_greedy (f : List Nat → Nat) (propose : List Nat → List Nat × Nat)
    (hasShort : Bool) (eos : Option Nat) :
    ∀ fuel ctx r, r ≤ fuel →
      cgSpecRun f propose hasShort eos fuel ctx r = cutBeforeEos eos (greedyToks f ctx r) := by
  intro fuel
  induction fuel with
  | zero =>
    intro ctx r hr
    have : r = 0 := by omega
    subst this
    cases eos <;> rfl
  | succ fuel ih =>
    intro ctx r hr
    rw [cgSpecRun_succ]
    split
    · rename_i h0; subst h0; cases eos <;> rfl
    · rename_i h0
      dsimp only
      set pm := propose ctx
      set d := cgSelectDraft hasShort pm.1 pm.2 (r - 1)
      have hraw : (verifyGreedy d (verifyPreds f ctx d)).1.take r =
          greedyToks f ctx (min ((verifyGreedy d (verifyPreds f ctx d)).2 + 1) r) := by
        rw [verify_eq_greedy, greedyToks_take]
      set t := min ((verifyGreedy d (verifyPreds f ctx d)).2 + 1) r
      have ht1 : 1 ≤ t := by omega
      have htr : t ≤ r := Nat.min_le_right _ _
      have hsplit := greedyToks_add f ctx t (r - t)
      rw [Nat.add_sub_cancel' htr] at hsplit
      rw [hraw, hsplit]
      cases eos with
      | none =>
        simp only [hasEos, cutBeforeEos, Bool.false_eq_true, ↓reduceIte]
        rw [greedyToks_length, ih _ _ (by omega)]; rfl
      | some e =>
        by_cases hin : e ∈ greedyToks f ctx t
        · have hcont : hasEos (some e) (greedyToks f ctx t) = true := by
            simp [hasEos, hin]
          rw [cutBeforeEos_append]
          simp [hcont, hin]
        · have hcont : hasEos (some e) (greedyToks f ctx t) = false := by
            simp [hasEos, hin]
          rw [cutBeforeEos_append]
          simp only [hcont, hin, Bool.false_eq_true, ↓reduceIte]
          rw [cutBeforeEos_of_not_mem e _ hin, greedyToks_length, ih _ _ (by omega)]

def LX_CG_SPEC_1_stmt : Prop :=
  ∀ (f : List Nat → Nat) (propose : List Nat → List Nat × Nat) (hasShort : Bool)
    (eos : Option Nat) (maxNew : Nat) (ctx : List Nat),
    cgSpecDecode f propose hasShort eos maxNew ctx = cgGreedy f eos maxNew ctx

theorem LX_CG_SPEC_1 : LX_CG_SPEC_1_stmt :=
  fun f propose hasShort eos maxNew ctx =>
    cgSpecRun_eq_greedy f propose hasShort eos maxNew ctx maxNew (Nat.le_refl maxNew)

/-- Empirical boundary for `LX-CG-SPEC-1`: floating-point verify kernels (`M = K + 1` GEMMs,
multi-query SDPA, chunk-dispatch DeltaNet) differ in rounding from single-token decode kernels,
so argmax equivalence in BF16/FP32 is empirical rather than guaranteed bit-identical. -/
def LX_CG_SPEC_1_empirical : String :=
  "Empirical boundary (LX-CG-SPEC-1): docstrings claim '100% bit-identical / exact token-for-token \
   equivalence', but in floating point the verify graph uses different kernels (M = K + 1 GEMMs, \
   multi-query SDPA, chunk-dispatch DeltaNet) than single-step decode, so argmax can diverge at \
   near-ties. Lean proves exact equivalence for a deterministic pure model f; floating-point \
   agreement is empirical only."

/-! ## LX-CG-ARENA-1: Static decode arena capacity and slot bounds -/

/-- `256 * ⌈x / 256⌉`: rounds `x` up to the next multiple of `256`. -/
def ceilAlign256 (x : Nat) : Nat := ((x + 255) / 256) * 256

/-- Static decode arena capacity (`cuda_graph_decode.py:368-406`):
`max(minCap, 256 * ⌈(activeEnd + maxDecode + max(8, K + 5)) / 256⌉)`. -/
def staticArenaCap (minCap activeEnd maxDecode K : Nat) : Nat :=
  max minCap (ceilAlign256 (activeEnd + maxDecode + max 8 (K + 5)))

theorem le_ceilAlign256 (x : Nat) : x ≤ ceilAlign256 x := by
  unfold ceilAlign256; omega

theorem dvd_ceilAlign256 (x : Nat) : 256 ∣ ceilAlign256 x :=
  ⟨(x + 255) / 256, by unfold ceilAlign256; omega⟩

theorem staticArenaCap_ge (minCap activeEnd maxDecode K : Nat) :
    activeEnd + maxDecode + max 8 (K + 5) ≤ staticArenaCap minCap activeEnd maxDecode K :=
  Nat.le_trans (le_ceilAlign256 _) (Nat.le_max_right _ _)

theorem slot_bound_single (minCap activeEnd maxDecode K n : Nat) (hn : n ≤ maxDecode) :
    ∀ i, i < n → activeEnd + i < staticArenaCap minCap activeEnd maxDecode K := by
  intro i hi
  have hcap := staticArenaCap_ge minCap activeEnd maxDecode K
  omega

theorem slot_bound_verify (minCap activeEnd maxDecode K i j : Nat)
    (hi : i < maxDecode) (hj : j ≤ K) :
    activeEnd + i + j < staticArenaCap minCap activeEnd maxDecode K := by
  have hcap := staticArenaCap_ge minCap activeEnd maxDecode K
  omega

theorem capture_scratch_in_bounds (minCap activeEnd maxDecode K s : Nat)
    (hs : s < max 8 (K + 5)) :
    activeEnd + s < staticArenaCap minCap activeEnd maxDecode K := by
  have hcap := staticArenaCap_ge minCap activeEnd maxDecode K
  omega

def LX_CG_ARENA_1_stmt : Prop :=
  ∀ (minCap activeEnd maxDecode K n : Nat), n ≤ maxDecode →
    256 ∣ ceilAlign256 (activeEnd + maxDecode + max 8 (K + 5)) ∧
    activeEnd + maxDecode + max 8 (K + 5) ≤ staticArenaCap minCap activeEnd maxDecode K ∧
    (∀ i, i < n → activeEnd + i < staticArenaCap minCap activeEnd maxDecode K) ∧
    (∀ i j, i < n → j ≤ K → activeEnd + i + j < staticArenaCap minCap activeEnd maxDecode K) ∧
    (∀ s, s < max 8 (K + 5) → activeEnd + s < staticArenaCap minCap activeEnd maxDecode K)

theorem LX_CG_ARENA_1 : LX_CG_ARENA_1_stmt :=
  fun minCap activeEnd maxDecode K n hn =>
    ⟨dvd_ceilAlign256 _, staticArenaCap_ge _ _ _ _,
     slot_bound_single minCap activeEnd maxDecode K n hn,
     fun i j hi hj => slot_bound_verify minCap activeEnd maxDecode K i j (Nat.lt_of_lt_of_le hi hn) hj,
     capture_scratch_in_bounds minCap activeEnd maxDecode K⟩

theorem LX_CG_ARENA_1_nonvacuous :
    ∃ (_minCap _activeEnd maxDecode _K n : Nat), n ≤ maxDecode :=
  ⟨0, 1024, 128, 8, 64, by decide⟩

/-! ## LX-CG-BATCH-1: Refutation of independent concurrent contexts in batch expand -/

/-- Expanded batch arena (`cuda_graph_decode.py:180-204, 384-403, 672-680`):
for `B > 1`, every stream `b : Fin B` is a broadcast replica of the single `B = 1` prefilled arena,
all streams share one position counter, and verify graphs are disabled (`verifyK = 0`). -/
structure BatchArena (B : Nat) where
  streamCtx : Fin B → List Nat
  sharedPos : Nat
  verifyK : Nat

/-- Broadcast-expanding a single `B = 1` prefilled context to `B` streams. -/
def expandBatch (baseCtx : List Nat) (basePos : Nat) (B : Nat) : BatchArena B where
  streamCtx := fun _ => baseCtx
  sharedPos := basePos
  verifyK := if 1 < B then 0 else 8

theorem batch_is_replica (baseCtx : List Nat) (basePos B : Nat) (b b' : Fin B) :
    (expandBatch baseCtx basePos B).streamCtx b =
      (expandBatch baseCtx basePos B).streamCtx b' := rfl

/-- Claimed property (refuted): for `B ≥ 2` and distinct contexts `ctx0 ≠ ctx1`, `expandBatch` can
produce a batch arena whose first two streams hold `ctx0` and `ctx1`. -/
def LX_CG_BATCH_1_stmt : Prop :=
  ∀ (B : Nat) (ctx0 ctx1 : List Nat) (hB : 2 ≤ B), ctx0 ≠ ctx1 →
    ∃ (baseCtx : List Nat) (basePos : Nat),
      (expandBatch baseCtx basePos B).streamCtx ⟨0, by omega⟩ = ctx0 ∧
      (expandBatch baseCtx basePos B).streamCtx ⟨1, by omega⟩ = ctx1

theorem LX_CG_BATCH_1 : ¬ LX_CG_BATCH_1_stmt := by
  intro h
  obtain ⟨baseCtx, basePos, h0, h1⟩ := h 2 [1] [2] (by decide) (by decide)
  have heq := batch_is_replica baseCtx basePos 2 ⟨0, by decide⟩ ⟨1, by decide⟩
  rw [h0, h1] at heq
  exact absurd heq (by decide)

/-! ## LX-CG-GATTN-1: Graph-decode per-layer attention exec-spec -/

/-- Write `K` rotated key/value tokens into static arena slots `slots` with additive bias `0`
(`retrofit/hf_proxy.py:436-488`). -/
noncomputable def writeDecodeSlots {Hkv cap K d : ℕ}
    (Kbuf Vbuf : Fin Hkv → Fin cap → Fin d → ℝ)
    (bias : Fin Hkv → Fin cap → ℝ)
    (slots : Fin K → Fin cap)
    (kNew vNew : Fin Hkv → Fin K → Fin d → ℝ) :
    (Fin Hkv → Fin cap → Fin d → ℝ) × (Fin Hkv → Fin cap → Fin d → ℝ) × (Fin Hkv → Fin cap → ℝ) :=
  let findSlot (c : Fin cap) : Option (Fin K) :=
    (List.finRange K).find? fun i => slots i == c
  let K' : Fin Hkv → Fin cap → Fin d → ℝ := fun kv c =>
    match findSlot c with | some i => kNew kv i | none => Kbuf kv c
  let V' : Fin Hkv → Fin cap → Fin d → ℝ := fun kv c =>
    match findSlot c with | some i => vNew kv i | none => Vbuf kv c
  let b' : Fin Hkv → Fin cap → ℝ := fun kv c =>
    match findSlot c with | some _ => 0 | none => bias kv c
  (K', V', b')

/-- Additive verify future-column mask (`retrofit/hf_proxy.py:468-483`):
for `K = 1`, no future mask is added; for `K > 1`, columns `c > slot` receive `-1e9`. -/
noncomputable def verifyColBias (K : ℕ) (slot col : ℕ) : ℝ :=
  if 1 < K ∧ slot < col then (-1e9 : ℝ) else 0

/-- Sigmoid gate applied elementwise when `gated = true`. -/
noncomputable def sigmoidGate {d : ℕ} (gate : Option (Fin d → ℝ)) (x : Fin d → ℝ) : Fin d → ℝ :=
  match gate with
  | none => x
  | some g => fun j => x j * (1 / (1 + Real.exp (-g j)))

/-- Graph-decode attention per layer (`retrofit/hf_proxy.py:436-488`):
writes `K` tokens into `slots` with bias `0`, expands KV heads via GQA `repeat_interleave`,
applies `verifyColBias` when `K > 1`, runs SDPA over all `cap` arena slots, and applies optional
sigmoid gating. -/
noncomputable def graphAttn {Hq Hkv G cap K d : ℕ} (hG : 0 < G) (hH : Hq = Hkv * G)
    (Kbuf Vbuf : Fin Hkv → Fin cap → Fin d → ℝ)
    (bias : Fin Hkv → Fin cap → ℝ)
    (slots : Fin K → Fin cap)
    (qRot : Fin Hq → Fin K → Fin d → ℝ)
    (kNew vNew : Fin Hkv → Fin K → Fin d → ℝ)
    (gate : Option (Fin Hq → Fin K → Fin d → ℝ))
    (h : Fin Hq) (i : Fin K) : Fin d → ℝ :=
  let st := writeDecodeSlots Kbuf Vbuf bias slots kNew vNew
  let Krep := Lux.Spec.Gqa.repeatInterleave hG hH st.1 h
  let Vrep := Lux.Spec.Gqa.repeatInterleave hG hH st.2.1 h
  let brep : Fin cap → ℝ := fun c =>
    st.2.2 (Lux.Spec.Gqa.kvOf hG hH h) c + verifyColBias K (slots i).val c.val
  let raw := Lux.Spec.Gqa.sdpa (qRot h i) Krep Vrep brep
  sigmoidGate (gate.map fun g => g h i) raw

/-- When `K = 1`, `verifyColBias` is identically zero (arena bias only). -/
theorem verifyColBias_single (slot col : ℕ) : verifyColBias 1 slot col = 0 := by
  simp [verifyColBias]

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "LX-CG-DN-1", decl := ``LX_CG_DN_1, stmt? := ``LX_CG_DN_1_stmt, status := .proved,
    source := "torch_core/cuda_graph_decode.py:31-115",
    note := "Fused Gated Delta Rule step (single bmm on [k; q]ᵀ S) equals the HF reference step \
      for both updated state S' and output vector o over ℝ." },
  { id := "LX-CG-RING-1", decl := ``LX_CG_RING_1, stmt? := ``LX_CG_RING_1_stmt,
    nonvacuous? := ``LX_CG_RING_1_nonvacuous, status := .proved,
    source := "torch_core/cuda_graph_decode.py:95-115, 171-243, 249-254, 871-880",
    note := "Verify-pass ring buffer restoration (both recurrent state rec_ring[a] and causal \
      conv1d window conv_ring[a]) equals sequential replay on xs.take (a + 1)." },
  { id := "LX-CG-SPEC-1", decl := ``LX_CG_SPEC_1, stmt? := ``LX_CG_SPEC_1_stmt, status := .proved,
    source := "torch_core/cuda_graph_decode.py:640-650, 748-931; torch_core/speculative_decode.py:1-12",
    note := "Adaptive K ∈ {8, 4, 0} CUDA-graph speculative controller equals greedy decoding \
      truncated strictly before EOS for any exact deterministic next-token function f." },
  { id := "LX-CG-SPEC-1", role := "empirical", decl := ``LX_CG_SPEC_1_empirical, status := .recorded,
    source := "torch_core/cuda_graph_decode.py:640-650, 748-931; torch_core/speculative_decode.py:1-12",
    note := "Empirical boundary: floating-point verify kernels differ in rounding from single-step \
      decode kernels, so bit-identical token agreement is empirical only." },
  { id := "LX-CG-ARENA-1", decl := ``LX_CG_ARENA_1, stmt? := ``LX_CG_ARENA_1_stmt,
    nonvacuous? := ``LX_CG_ARENA_1_nonvacuous, status := .proved,
    source := "torch_core/cuda_graph_decode.py:368-406, 408-414, 507-513, 623-650, 662-705, 933-943",
    note := "Static arena capacity is 256-aligned and bounds single-step decode slots, K-token \
      verify slots, and capture scratch slots whenever n <= max_decode_tokens." },
  { id := "LX-CG-BATCH-1", decl := ``LX_CG_BATCH_1, stmt? := ``LX_CG_BATCH_1_stmt, status := .refuted,
    source := "torch_core/cuda_graph_decode.py:180-204, 314-322, 384-403, 409-410, 672-680, 707-746",
    note := "Refutes independent concurrent B > 1 streams: expandBatch broadcasts a single B = 1 \
      arena across all B streams with a shared position counter and verify_k = 0." },
  { id := "LX-CG-GATTN-1", decl := ``graphAttn, status := .exec,
    source := "retrofit/hf_proxy.py:436-488",
    note := "Graph-decode attention spec: static slot writes with bias 0, GQA repeat_interleave, \
      verify future-column mask (-1e9 for col > slot when K > 1), SDPA, and optional sigmoid gate." }
]

end Lux.Spec.CudaGraph

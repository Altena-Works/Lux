import Mathlib.Probability.ProbabilityMassFunction.Constructions
import Photon.Paper.Model
import Photon.Registry.Types

/-!
# HierGen, RecGen and exactness of recursive generation (PH-GEN-1, PH-GEN-2, PH-CONS-1,
PH-LEM-A5, PH-THM-A6, PH-RECGEN-DET, PH-FULL-1 "assembly")

PHOTON (arXiv:2512.20687v2) §2.3.2 (p.4, photon.txt:240-251), §2.3.3 (p.5, photon.txt:253-311)
and App. A (pp.10-12, photon.txt:583-735): Assumption A.1, Def A.2 (HierGen), Def A.3 (RecGen),
Def A.4 (recursive consistency, Eq.(3)), Lemma A.5 (Eq.(4)), Theorem A.6 (Eq.(5)) and the p.12
remark.

## Model

A `GenModel Tok A X KV Bn Low` keeps only what the two procedures need:

* `F : StreamEnc A X KV`: the top-level context encoder `F^(L)` with `STEP_{F^(L)}` (Eq.(2)).
  Assumption A.1 (STEP deterministic) holds by typing: `F.step` is a function, not a `PMF`.
* `dec : X → PMF (List Tok × Bn)`: the top-down decoder stack `D^(1) ∘ ⋯ ∘ D^(L)` run on the
  top-level state `X_g^(L)`; it samples the meta-context tokens `t_{J_{g+1}}` and returns, with
  them, the decoder-side bottleneck reconstruction `X̂^(L-1)_{I_{g+1}}` (type `Bn`).
* `chunkL : Bn → A`: the top-level chunker `C^(L)`.
* `reenc : Low → List Tok → Bn × Low`: bottom-up re-encoding of new tokens through levels
  `1..L-1`, whose encoder states/caches are `Low`; returns the encoder-side bottleneck block
  `X^(L-1)_{I_{g+1}}` and the updated lower-level state.

HierGen states are `(X_g, KV_{≤g}, Low_g)`, RecGen states are `(X_g, KV_{≤g})` (RecGen discards
the lower encoder caches). The one-time hierarchical prefill on the prompt is abstracted to the
initial (post-prefill) state `s0`; both procedures share it (proof of Theorem A.6: "they coincide
at g = 0 after the shared prompt prefill").

Only the `L → L-1` bottleneck `Bn` enters consistency; the levels below are hidden inside `dec`
and `reenc`, matching the p.12 remark ("exactness requires equality only at the bottleneck
interface L → L-1. No assumptions are needed about lower-level reconstructions").

## Def A.4 relative to reachable states (spec §4.3)

`Reachable m s0` is the inductive set of HierGen states reachable from `s0` by
positive-probability steps; `ConsistentFrom m s0` asks Eq.(3) only at those states, for every
sampled `(t_{J_{g+1}}, X̂^(L-1)_{I_{g+1}})`. `Consistent m` is the all-states version
(`consistentFrom_of_consistent`). PH-CONS-1 (`consistentFrom_iff_paths`) shows that
`ConsistentFrom` is exactly the paper's `g`-indexed Def A.4 along sampled HierGen paths: for every
`n` and every `n`-step positive-probability path `s0 = s_0 → ⋯ → s_n`, Eq.(3) holds for the next
meta-context (the paper's `g = n + 1`). `ConsistentFrom` quantifies over paths of every length, i.e.
Def A.4 for every horizon `G` at once (the paper fixes `T = G·B`); Theorem A.6 at horizon `G` only
uses paths of length `< G`.

## API

* `GenModel`, `hierStep`, `runHier` (PH-GEN-1), `recStep`, `runRec` (PH-GEN-2);
  `mem_support_hierStep`, `mem_support_recStep`, `bind_congr_support`.
* `Reachable`, `ConsistentFrom`, `Consistent`, `consistentFrom_of_consistent`,
  `reachable_iff_path`; PH-CONS-1 `consistentFrom_iff_paths`.
* PH-LEM-A5 `lemA5`; PH-THM-A6 `thmA6` (main, under `ConsistentFrom`) and `thmA6_allStates`
  (corollary under `Consistent`); `runRec_eq_runHier_of_reachable`.
* PH-RECGEN-DET: `BottleneckDet`, `topTraj`, `recStep_support_next`, `recPath_topTraj`,
  `consistency_forces_invariance`, `recgenDet`.
* Witnesses: `toyModel`, `exModel` (consistent on reachable states only: `exModel_consistentFrom`,
  `exModel_not_consistent`, `exModel_dec_two_outcomes`, `exModel_reenc_reads_low`,
  `exModel_bottleneckDet`, `exModel_unreachable_differs`), `alignedModel`.
* PH-FULL-1 assembly: `photon2Gen` (any `Photon2` plus embedding and LM head),
  `photon2Assembly` (concrete components), `photon2Gen_bottleneckDet`, `recgenDet_photon2`.
-/

namespace Photon.Paper.Generation

open Photon.Paper.Model

/-! ## Generation model (PH-GEN-1, PH-GEN-2) -/

/-- The components shared by HierGen and RecGen (App. A.2, p.10: "two inference procedures that
use the same top-down decoder stack and differ only in their construction of the subsequent
top-level input"). See the module docstring for the meaning of each field. -/
structure GenModel (Tok A X KV Bn Low : Type) where
  /-- Top-level context encoder `F^(L)` presented by `STEP_{F^(L)}` (Eq.(2)). -/
  F : StreamEnc A X KV
  /-- Top-down decoder stack on `X_g^(L)`: meta-context tokens and `X̂^(L-1)_{I_{g+1}}`. -/
  dec : X → PMF (List Tok × Bn)
  /-- Top-level chunker `C^(L)`. -/
  chunkL : Bn → A
  /-- Bottom-up re-encoding through levels `1..L-1`: `X^(L-1)_{I_{g+1}}` and new lower state. -/
  reenc : Low → List Tok → Bn × Low

variable {Tok A X KV Bn Low : Type}

/-- One HierGen step `g → g+1` (Def A.2, pp.10-11; §2.3.2 p.4): (1) sample `t_{J_{g+1}}` from the
decoder stack on `X_g`; (2) re-encode them bottom-up to the encoder-side bottleneck
`X^(L-1)_{I_{g+1}}` and `A_{g+1} := C^(L)(X^(L-1)_{I_{g+1}})`; (3) advance by Eq.(2). The
decoder-side reconstruction `tb.2` is not used. Returns the emitted block and the next state. -/
noncomputable def hierStep (m : GenModel Tok A X KV Bn Low) (s : X × KV × Low) :
    PMF (List Tok × (X × KV × Low)) :=
  (m.dec s.1).bind fun tb =>
    let r := m.reenc s.2.2 tb.1
    let xk := m.F.step (m.chunkL r.1) s.2.1
    PMF.pure (tb.1, (xk.1, xk.2, r.2))

/-- `p^Hier`: the distribution of the `G` token blocks (meta-contexts) emitted by `G` HierGen
steps from the post-prefill state `s`, first block first. -/
noncomputable def runHier (m : GenModel Tok A X KV Bn Low) :
    ℕ → X × KV × Low → PMF (List (List Tok))
  | 0, _ => PMF.pure []
  | n + 1, s => (hierStep m s).bind fun r => (runHier m n r.2).map (r.1 :: ·)

/-- One RecGen step `g → g+1` (Def A.3, p.11; §2.3.3 p.5): (1) sample `t_{J_{g+1}}` and obtain
the decoder-side `X̂^(L-1)_{I_{g+1}}` from the same decoder stack; (2) `Â_{g+1} := C^(L)(X̂)`;
(3) advance by Eq.(2). No lower-level state is kept. -/
noncomputable def recStep (m : GenModel Tok A X KV Bn Low) (s : X × KV) :
    PMF (List Tok × (X × KV)) :=
  (m.dec s.1).bind fun tb => PMF.pure (tb.1, m.F.step (m.chunkL tb.2) s.2)

/-- `p^Rec`: the distribution of the `G` token blocks emitted by `G` RecGen steps from `s`. -/
noncomputable def runRec (m : GenModel Tok A X KV Bn Low) :
    ℕ → X × KV → PMF (List (List Tok))
  | 0, _ => PMF.pure []
  | n + 1, s => (recStep m s).bind fun r => (runRec m n r.2).map (r.1 :: ·)

theorem mem_support_hierStep {m : GenModel Tok A X KV Bn Low} {s s' : X × KV × Low}
    {t : List Tok} :
    (t, s') ∈ (hierStep m s).support ↔ ∃ b, (t, b) ∈ (m.dec s.1).support ∧
      s' = ((m.F.step (m.chunkL (m.reenc s.2.2 t).1) s.2.1).1,
        (m.F.step (m.chunkL (m.reenc s.2.2 t).1) s.2.1).2, (m.reenc s.2.2 t).2) := by
  simp only [hierStep, PMF.mem_support_bind_iff, PMF.mem_support_pure_iff, Prod.mk.injEq]
  constructor
  · rintro ⟨⟨t', b⟩, hb, rfl, rfl⟩
    exact ⟨b, hb, rfl⟩
  · rintro ⟨b, hb, rfl⟩
    exact ⟨(t, b), hb, rfl, rfl⟩

theorem mem_support_recStep {m : GenModel Tok A X KV Bn Low} {s s' : X × KV} {t : List Tok} :
    (t, s') ∈ (recStep m s).support ↔
      ∃ b, (t, b) ∈ (m.dec s.1).support ∧ s' = m.F.step (m.chunkL b) s.2 := by
  simp only [recStep, PMF.mem_support_bind_iff, PMF.mem_support_pure_iff, Prod.mk.injEq]
  constructor
  · rintro ⟨⟨t', b⟩, hb, rfl, rfl⟩
    exact ⟨b, hb, rfl⟩
  · rintro ⟨b, hb, rfl⟩
    exact ⟨(t, b), hb, rfl, rfl⟩

/-- `PMF.bind` only reads the continuation on the support (the coupling step of Theorem A.6). -/
theorem bind_congr_support {α β : Type} (p : PMF α) {f g : α → PMF β}
    (h : ∀ a ∈ p.support, f a = g a) : p.bind f = p.bind g := by
  ext b
  simp only [PMF.bind_apply]
  refine tsum_congr fun a => ?_
  by_cases ha : a ∈ p.support
  · rw [h a ha]
  · rw [(PMF.apply_eq_zero_iff p a).2 ha, zero_mul, zero_mul]

/-! ## Recursive consistency (PH-CONS-1) -/

/-- HierGen states reachable from the post-prefill state `s0` by positive-probability steps. -/
inductive Reachable (m : GenModel Tok A X KV Bn Low) (s0 : X × KV × Low) :
    X × KV × Low → Prop
  | refl : Reachable m s0 s0
  | step {s s' : X × KV × Low} {t : List Tok} :
      Reachable m s0 s → (t, s') ∈ (hierStep m s).support → Reachable m s0 s'

/-- Def A.4 (Eq.(3), p.11) relative to reachable states (spec §4.3): at every HierGen state
reachable from `s0`, every sampled pair `(t_{J_{g+1}}, X̂^(L-1)_{I_{g+1}})` of the decoder stack
has decoder-side bottleneck equal to the encoder-side bottleneck `X^(L-1)_{I_{g+1}}` obtained by
re-encoding `t_{J_{g+1}}` from the current lower-level state. -/
def ConsistentFrom (m : GenModel Tok A X KV Bn Low) (s0 : X × KV × Low) : Prop :=
  ∀ s, Reachable m s0 s → ∀ (t : List Tok) (b : Bn), (t, b) ∈ (m.dec s.1).support →
    (m.reenc s.2.2 t).1 = b

/-- Def A.4 at every state (top-level state `x`, lower-level state `low`), reachable or not:
the literal "for every meta context" reading. -/
def Consistent (m : GenModel Tok A X KV Bn Low) : Prop :=
  ∀ (x : X) (low : Low) (t : List Tok) (b : Bn), (t, b) ∈ (m.dec x).support →
    (m.reenc low t).1 = b

theorem consistentFrom_of_consistent {m : GenModel Tok A X KV Bn Low} (hc : Consistent m)
    (s0 : X × KV × Low) : ConsistentFrom m s0 :=
  fun s _ t b hb => hc s.1 s.2.2 t b hb

/-- `Reachable` is reachability along a `g`-indexed sampled path `path 0 = s0, …, path n = s`
whose step `i` emits `toks i` with positive probability. -/
theorem reachable_iff_path (m : GenModel Tok A X KV Bn Low) (s0 s : X × KV × Low) :
    Reachable m s0 s ↔ ∃ (n : ℕ) (path : ℕ → X × KV × Low) (toks : ℕ → List Tok),
      path 0 = s0 ∧ (∀ i < n, (toks i, path (i + 1)) ∈ (hierStep m (path i)).support) ∧
        path n = s := by
  constructor
  · intro h
    induction h with
    | refl =>
      exact ⟨0, fun _ => s0, fun _ => [], rfl, fun i hi => absurd hi (Nat.not_lt_zero i), rfl⟩
    | @step s s' t _ hmem ih =>
      obtain ⟨n, path, toks, h0, hst, hn⟩ := ih
      refine ⟨n + 1, fun i => if i ≤ n then path i else s',
        fun i => if i < n then toks i else t, by simpa using h0, fun i hi => ?_, by simp⟩
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with hi | rfl
      · simpa [Nat.le_of_lt hi, hi, Nat.succ_le_of_lt hi] using hst i hi
      · simpa [hn] using hmem
  · rintro ⟨n, path, toks, h0, hst, rfl⟩
    have key : ∀ k ≤ n, Reachable m s0 (path k) := by
      intro k
      induction k with
      | zero => intro _; rw [h0]; exact .refl
      | succ k ih => intro hk; exact .step (ih (Nat.le_of_succ_le hk)) (hst k hk)
    exact key n le_rfl

/-- PH-CONS-1 (Def A.4, Eq.(3), p.11; §2.3.3 p.5): `ConsistentFrom m s0` is exactly the paper's
`g`-indexed Def A.4 along sampled paths: for every `n` and every sequence of `n`
positive-probability HierGen steps from `s0`, the decoder-side and encoder-side bottlenecks of the
next meta-context (the paper's `g = n + 1`) agree for every sampled continuation. -/
def consistentFrom_iff_paths_stmt : Prop :=
  ∀ (Tok A X KV Bn Low : Type) (m : GenModel Tok A X KV Bn Low) (s0 : X × KV × Low),
    ConsistentFrom m s0 ↔
      ∀ (n : ℕ) (path : ℕ → X × KV × Low) (toks : ℕ → List Tok), path 0 = s0 →
        (∀ i < n, (toks i, path (i + 1)) ∈ (hierStep m (path i)).support) →
        ∀ (t : List Tok) (b : Bn), (t, b) ∈ (m.dec (path n).1).support →
          (m.reenc (path n).2.2 t).1 = b

theorem consistentFrom_iff_paths : consistentFrom_iff_paths_stmt := by
  intro Tok A X KV Bn Low m s0
  constructor
  · intro hc n path toks h0 hst t b hb
    exact hc _ ((reachable_iff_path m s0 _).2 ⟨n, path, toks, h0, hst, rfl⟩) t b hb
  · intro H s hs t b hb
    obtain ⟨n, path, toks, h0, hst, rfl⟩ := (reachable_iff_path m s0 s).1 hs
    exact H n path toks h0 hst t b hb

/-! ## Lemma A.5 and Theorem A.6 (PH-LEM-A5, PH-THM-A6) -/

/-- PH-LEM-A5 (Lemma A.5, Eq.(4), p.11): under Def A.4 (on reachable states), at a reachable state
the top-level input from re-encoding, `A_{g+1} = C^(L)(X^(L-1)_{I_{g+1}})`, equals the recursive
one, `Â_{g+1} = C^(L)(X̂^(L-1)_{I_{g+1}})`, for every sampled continuation. -/
def lemA5_stmt : Prop :=
  ∀ (Tok A X KV Bn Low : Type) (m : GenModel Tok A X KV Bn Low) (s0 s : X × KV × Low)
    (t : List Tok) (b : Bn),
    ConsistentFrom m s0 → Reachable m s0 s → (t, b) ∈ (m.dec s.1).support →
      m.chunkL (m.reenc s.2.2 t).1 = m.chunkL b

theorem lemA5 : lemA5_stmt := fun _ _ _ _ _ _ m _ s t b hc hs hb => by
  rw [hc s hs t b hb]

/-- Induction of the proof of Theorem A.6 (Eq.(5)): from every reachable HierGen state, RecGen
started at the same top-level state and cache emits the same block distribution. -/
theorem runRec_eq_runHier_of_reachable (m : GenModel Tok A X KV Bn Low) {s0 : X × KV × Low}
    (hc : ConsistentFrom m s0) (G : ℕ) :
    ∀ s : X × KV × Low, Reachable m s0 s → runRec m G (s.1, s.2.1) = runHier m G s := by
  induction G with
  | zero => intro s _; rfl
  | succ n ih =>
    intro s hs
    simp only [runRec, runHier, recStep, hierStep, PMF.bind_bind, PMF.pure_bind]
    refine bind_congr_support _ fun tb htb => ?_
    have hb : (m.reenc s.2.2 tb.1).1 = tb.2 := hc s hs tb.1 tb.2 htb
    have hs' := Reachable.step hs (mem_support_hierStep.2 ⟨tb.2, htb, rfl⟩)
    congr 1
    rw [← hb]
    exact ih _ hs'

/-- PH-THM-A6 main (Theorem A.6, p.11), gate: under Assumption A.1 (by typing) and Def A.4 on the
states reachable from the post-prefill state `s0` (`ConsistentFrom`), RecGen started from `s0`'s
top-level state and cache and HierGen started from `s0` induce the same distribution over the
`G` emitted token blocks: `p^Rec = p^Hier`. -/
def thmA6_stmt : Prop :=
  ∀ (Tok A X KV Bn Low : Type) (m : GenModel Tok A X KV Bn Low) (s0 : X × KV × Low) (G : ℕ),
    ConsistentFrom m s0 → runRec m G (s0.1, s0.2.1) = runHier m G s0

theorem thmA6 : thmA6_stmt := fun _ _ _ _ _ _ m s0 G hc =>
  runRec_eq_runHier_of_reachable m hc G s0 .refl

/-- PH-THM-A6 all-states corollary (decisions D3): with Def A.4 at every state, `p^Rec = p^Hier`
from every top-level state, cache and lower-level state. -/
def thmA6_allStates_stmt : Prop :=
  ∀ (Tok A X KV Bn Low : Type) (m : GenModel Tok A X KV Bn Low), Consistent m →
    ∀ (G : ℕ) (x : X) (kv : KV) (low : Low), runRec m G (x, kv) = runHier m G (x, kv, low)

theorem thmA6_allStates : thmA6_allStates_stmt := fun Tok A X KV Bn Low m hc G x kv low =>
  thmA6 Tok A X KV Bn Low m (x, kv, low) G (consistentFrom_of_consistent hc _)

/-! ## Deterministic bottleneck (PH-RECGEN-DET) -/

/-- The decoder-side bottleneck is a deterministic function `h` of the top-level state: the
level-`L` decoder has no token input (§2.1.2 p.3: `G^(L)` reads `[U^(L)(X_g); X̂^(L-1)_{<j}]`;
Tables 10-12: the level-2 decoder has a converter and a context decoder but no embedder). -/
def BottleneckDet (m : GenModel Tok A X KV Bn Low) (h : X → Bn) : Prop :=
  ∀ (x : X) (t : List Tok) (b : Bn), (t, b) ∈ (m.dec x).support → b = h x

/-- The top-level RecGen trajectory determined by `h` alone: `n` iterations of
`s ↦ STEP(C^(L)(h s.1), s.2)`. -/
def topTraj (m : GenModel Tok A X KV Bn Low) (h : X → Bn) (n : ℕ) (s : X × KV) : X × KV :=
  (fun s : X × KV => m.F.step (m.chunkL (h s.1)) s.2)^[n] s

/-- Every positive-probability RecGen step goes to the deterministic next top-level state. -/
theorem recStep_support_next {m : GenModel Tok A X KV Bn Low} {h : X → Bn}
    (hd : BottleneckDet m h) {s s' : X × KV} {t : List Tok}
    (hm : (t, s') ∈ (recStep m s).support) : s' = m.F.step (m.chunkL (h s.1)) s.2 := by
  obtain ⟨b, hb, rfl⟩ := mem_support_recStep.1 hm
  rw [hd _ _ _ hb]

/-- Along any sampled RecGen path the top-level states follow `topTraj`: sampled tokens never
feed back into the global state. -/
theorem recPath_topTraj {m : GenModel Tok A X KV Bn Low} {h : X → Bn} (hd : BottleneckDet m h)
    (path : ℕ → X × KV) (toks : ℕ → List Tok) :
    ∀ n, (∀ i < n, (toks i, path (i + 1)) ∈ (recStep m (path i)).support) →
      path n = topTraj m h n (path 0)
  | 0, _ => rfl
  | n + 1, hst => by
    rw [recStep_support_next hd (hst n (Nat.lt_succ_self n)),
      recPath_topTraj hd path toks n fun i hi => hst i (Nat.lt_succ_of_lt hi), topTraj,
      topTraj, Function.iterate_succ_apply']

/-- With Def A.4 on reachable states and a deterministic bottleneck, every sampled continuation
of a reachable state re-encodes to the same encoder-side bottleneck. -/
theorem consistency_forces_invariance {m : GenModel Tok A X KV Bn Low} {h : X → Bn}
    {s0 s : X × KV × Low} (hd : BottleneckDet m h) (hc : ConsistentFrom m s0)
    (hs : Reachable m s0 s) {t t' : List Tok} {b b' : Bn} (h1 : (t, b) ∈ (m.dec s.1).support)
    (h2 : (t', b') ∈ (m.dec s.1).support) : (m.reenc s.2.2 t).1 = (m.reenc s.2.2 t').1 := by
  rw [hc s hs t b h1, hc s hs t' b' h2, hd _ _ _ h1, hd _ _ _ h2]

/-- PH-RECGEN-DET (derived from §2.1.2 p.3 and Tables 10-12), with all premises at the top:
if the decoder-side bottleneck is `h(X_g)` then (1) every sampled RecGen path of length `n`
follows the prompt-determined top-level trajectory `topTraj`, and (2) under Def A.4 on reachable
states, any two sampled continuations of a reachable state re-encode to the same encoder-side
bottleneck. (Part (1) holds without consistency: `recPath_topTraj`; part (2) is
`consistency_forces_invariance`.) -/
def recgenDet_stmt : Prop :=
  ∀ (Tok A X KV Bn Low : Type) (m : GenModel Tok A X KV Bn Low) (h : X → Bn)
    (s0 : X × KV × Low) (n : ℕ) (path : ℕ → X × KV) (toks : ℕ → List Tok) (s : X × KV × Low)
    (t t' : List Tok) (b b' : Bn),
    BottleneckDet m h → ConsistentFrom m s0 →
    (∀ i < n, (toks i, path (i + 1)) ∈ (recStep m (path i)).support) →
    Reachable m s0 s → (t, b) ∈ (m.dec s.1).support → (t', b') ∈ (m.dec s.1).support →
    path n = topTraj m h n (path 0) ∧ (m.reenc s.2.2 t).1 = (m.reenc s.2.2 t').1

theorem recgenDet : recgenDet_stmt :=
  fun _ _ _ _ _ _ _ _ _ n path toks _ _ _ _ _ hd hc hst hs h1 h2 =>
    ⟨recPath_topTraj hd path toks n hst, consistency_forces_invariance hd hc hs h1 h2⟩

/-! ## Witnesses -/

/-- A fair coin. -/
noncomputable def coin : PMF Bool :=
  PMF.ofFintype (fun _ => 2⁻¹) (by rw [Fintype.sum_bool]; exact ENNReal.inv_two_add_inv_two)

theorem mem_support_coin (c : Bool) : c ∈ coin.support :=
  (PMF.mem_support_ofFintype_iff _ c).2 (by simp)

/-- Toy model with 2-token meta-contexts. Top level: `X_{g+1} = A_{g+1}`, the cache `KV` stores
all top-level inputs. Decoder stack on `x`: a fair coin `c` and the block `[c, x]`, with
decoder-side bottleneck `x` (no token input at the top, so `BottleneckDet` with `h = id`).
Re-encoding reads the token at in-block position 1; the lower-level state `low` is the number
of tokens already re-encoded, and when it is misaligned with the meta-context boundary
(`mis low`) the re-encoded bottleneck is flipped. -/
noncomputable def toyModel (mis : ℕ → Bool) : GenModel Bool Bool Bool (List Bool) Bool ℕ where
  F := { init := [], step := fun a kv => (a, a :: kv) }
  dec x := coin.map fun c => ([c, x], x)
  chunkL := id
  reenc low t := (if mis low then !t.getD 1 false else t.getD 1 false, low + t.length)

theorem toyModel_mem_dec {mis : ℕ → Bool} {x : Bool} {t : List Bool} {b : Bool} :
    (t, b) ∈ ((toyModel mis).dec x).support ↔ ∃ c, t = [c, x] ∧ b = x := by
  simp only [toyModel, PMF.mem_support_map_iff, Prod.mk.injEq]
  constructor
  · rintro ⟨c, _, h1, h2⟩
    exact ⟨c, h1.symm, h2.symm⟩
  · rintro ⟨c, rfl, rfl⟩
    exact ⟨c, mem_support_coin c, rfl, rfl⟩

/-- The meaningful witness: misaligned iff the lower-level token count is odd. -/
noncomputable def exModel : GenModel Bool Bool Bool (List Bool) Bool ℕ :=
  toyModel fun low => low % 2 == 1

/-- Post-prefill state of `exModel`: `X_0 = false`, empty top cache, lower level aligned. -/
def exS0 : Bool × List Bool × ℕ := (false, [], 0)

theorem exModel_reachable_even {s : Bool × List Bool × ℕ} (h : Reachable exModel exS0 s) :
    s.2.2 % 2 = 0 := by
  induction h with
  | refl => rfl
  | @step s s' t _ hmem ih =>
    obtain ⟨b, hb, rfl⟩ := mem_support_hierStep.1 hmem
    obtain ⟨c, rfl, -⟩ := toyModel_mem_dec.1 hb
    show (s.2.2 + 2) % 2 = 0
    omega

/-- `exModel` satisfies Def A.4 on every state reachable from `exS0`. -/
theorem exModel_consistentFrom : ConsistentFrom exModel exS0 := by
  intro s hs t b hb
  obtain ⟨c, rfl, rfl⟩ := toyModel_mem_dec.1 hb
  have he := exModel_reachable_even hs
  simp [exModel, toyModel, he]

/-- `exModel` violates the all-states Def A.4 (misaligned lower-level state `low = 1`). -/
theorem exModel_not_consistent : ¬ Consistent exModel := by
  intro h
  have := h false 1 [true, false] false (toyModel_mem_dec.2 ⟨true, rfl, rfl⟩)
  simp [exModel, toyModel] at this

/-- The decoder distribution of `exModel` at `X_0 = false` has two distinct outcomes. -/
theorem exModel_dec_two_outcomes :
    ([true, false], false) ∈ (exModel.dec false).support ∧
      ([false, false], false) ∈ (exModel.dec false).support ∧
      ([true, false], false) ≠ ([false, false], false) :=
  ⟨toyModel_mem_dec.2 ⟨true, rfl, rfl⟩, toyModel_mem_dec.2 ⟨false, rfl, rfl⟩, by decide⟩

/-- The re-encoding of `exModel` genuinely reads the lower-level state. -/
theorem exModel_reenc_reads_low :
    (exModel.reenc 0 [true, true]).1 ≠ (exModel.reenc 1 [true, true]).1 := by
  simp [exModel, toyModel]

theorem exModel_bottleneckDet : BottleneckDet exModel id := fun _ _ _ hb => by
  obtain ⟨_, -, rfl⟩ := toyModel_mem_dec.1 hb
  rfl

theorem mem_support_runRec_succ {m : GenModel Tok A X KV Bn Low} {n : ℕ} {s : X × KV}
    {l : List (List Tok)} :
    l ∈ (runRec m (n + 1) s).support ↔
      ∃ r ∈ (recStep m s).support, ∃ l' ∈ (runRec m n r.2).support, r.1 :: l' = l := by
  simp only [runRec, PMF.mem_support_bind_iff, PMF.mem_support_map_iff]

theorem mem_support_runHier_succ {m : GenModel Tok A X KV Bn Low} {n : ℕ} {s : X × KV × Low}
    {l : List (List Tok)} :
    l ∈ (runHier m (n + 1) s).support ↔
      ∃ r ∈ (hierStep m s).support, ∃ l' ∈ (runHier m n r.2).support, r.1 :: l' = l := by
  simp only [runHier, PMF.mem_support_bind_iff, PMF.mem_support_map_iff]

/-- Consistency is not idle for `exModel`: from the unreachable misaligned state `low = 1`,
RecGen and HierGen emit different 2-block distributions. -/
theorem exModel_unreachable_differs :
    runRec exModel 2 (false, []) ≠ runHier exModel 2 (false, [], 1) := by
  intro h
  have hrec : [[true, false], [true, false]] ∈ (runRec exModel 2 (false, [])).support :=
    mem_support_runRec_succ.2 ⟨([true, false], (false, [false])),
      mem_support_recStep.2 ⟨false, toyModel_mem_dec.2 ⟨true, rfl, rfl⟩, rfl⟩,
      [[true, false]], mem_support_runRec_succ.2 ⟨([true, false], (false, [false, false])),
        mem_support_recStep.2 ⟨false, toyModel_mem_dec.2 ⟨true, rfl, rfl⟩, rfl⟩, [],
        by simp [runRec], rfl⟩, rfl⟩
  rw [h] at hrec
  obtain ⟨⟨t1, s1⟩, h1, l', h2, he⟩ := mem_support_runHier_succ.1 hrec
  obtain ⟨b1, hb1, rfl⟩ := mem_support_hierStep.1 h1
  obtain ⟨c1, rfl, -⟩ := toyModel_mem_dec.1 hb1
  obtain ⟨⟨t2, s2⟩, h3, l'', -, he2⟩ := mem_support_runHier_succ.1 h2
  obtain ⟨b2, hb2, rfl⟩ := mem_support_hierStep.1 h3
  obtain ⟨c2, rfl, -⟩ := toyModel_mem_dec.1 hb2
  simp [exModel, toyModel] at he he2
  obtain ⟨-, rfl⟩ := he
  simp at he2

/-- All-states witness: never misaligned, so `Consistent` holds. -/
noncomputable def alignedModel : GenModel Bool Bool Bool (List Bool) Bool ℕ :=
  toyModel fun _ => false

theorem alignedModel_consistent : Consistent alignedModel := by
  intro x low t b hb
  obtain ⟨c, rfl, rfl⟩ := toyModel_mem_dec.1 hb
  simp [alignedModel, toyModel]

/-! ### Non-vacuity of the premises -/

theorem lemA5_nonvacuous :
    ∃ (Tok A X KV Bn Low : Type) (m : GenModel Tok A X KV Bn Low) (s0 s : X × KV × Low)
      (t : List Tok) (b : Bn),
      ConsistentFrom m s0 ∧ Reachable m s0 s ∧ (t, b) ∈ (m.dec s.1).support :=
  ⟨Bool, Bool, Bool, List Bool, Bool, ℕ, exModel, exS0, exS0, [true, false], false,
    exModel_consistentFrom, .refl, toyModel_mem_dec.2 ⟨true, rfl, rfl⟩⟩

/-- Witness `exModel` (see `exModel_not_consistent`, `exModel_dec_two_outcomes`,
`exModel_reenc_reads_low`, `exModel_unreachable_differs`). -/
theorem thmA6_nonvacuous :
    ∃ (Tok A X KV Bn Low : Type) (m : GenModel Tok A X KV Bn Low) (s0 : X × KV × Low) (_ : ℕ),
      ConsistentFrom m s0 :=
  ⟨Bool, Bool, Bool, List Bool, Bool, ℕ, exModel, exS0, 2, exModel_consistentFrom⟩

theorem thmA6_allStates_nonvacuous :
    ∃ (Tok A X KV Bn Low : Type) (m : GenModel Tok A X KV Bn Low) (_ : ℕ) (_ : X) (_ : KV)
      (_ : Low), Consistent m :=
  ⟨Bool, Bool, Bool, List Bool, Bool, ℕ, alignedModel, 2, false, [], 0, alignedModel_consistent⟩

theorem recgenDet_nonvacuous :
    ∃ (Tok A X KV Bn Low : Type) (m : GenModel Tok A X KV Bn Low) (h : X → Bn)
      (s0 : X × KV × Low) (n : ℕ) (path : ℕ → X × KV) (toks : ℕ → List Tok) (s : X × KV × Low)
      (t t' : List Tok) (b b' : Bn),
      BottleneckDet m h ∧ ConsistentFrom m s0 ∧
      (∀ i < n, (toks i, path (i + 1)) ∈ (recStep m (path i)).support) ∧
      Reachable m s0 s ∧ (t, b) ∈ (m.dec s.1).support ∧ (t', b') ∈ (m.dec s.1).support :=
  ⟨Bool, Bool, Bool, List Bool, Bool, ℕ, exModel, id, exS0, 1,
    fun i => if i = 0 then (false, []) else (false, [false]), fun _ => [true, false], exS0,
    [true, false], [false, false], false, false, exModel_bottleneckDet, exModel_consistentFrom,
    fun i hi => by
      obtain rfl : i = 0 := by omega
      exact mem_support_recStep.2 ⟨false, toyModel_mem_dec.2 ⟨true, rfl, rfl⟩, rfl⟩,
    .refl, toyModel_mem_dec.2 ⟨true, rfl, rfl⟩, toyModel_mem_dec.2 ⟨false, rfl, rfl⟩⟩

/-! ## Two-level assembly (PH-FULL-1 "assembly") -/

/-- A `Photon2` (Model, PH-FULL-1) with a token embedding `embed` and an LM head `head` as a
`GenModel` with `L = 2` (inferred choices):

* top level: `F = F^(2)` (`enc2.F`), `C^(L) = C^(2)` (`enc2.chunker`), states `X_g ∈ ℝ^{D_2}`,
  cache `KV2`; lower state `Low = KV1` (the level-1 encoder cache); `Bn = Fin C2 → Vec D1`
  (the bottleneck block of `C_2` level-1 vectors).
* decoder stack on `X_g`: `X̂^(1)_{I_{g+1}} = decodeChunk G^(2) (U^(2)(X_g)) C_2` (§2.1.2: the
  level-2 chunk is conditioned on the previous level-2 latent `X_g`); then level-0 chunk `j` of
  `J_{g+1}` is `decodeChunk G^(1) (U^(1)(X̂^(1)_{I_{g+1},j})) C_1` (inferred: conditioned on the
  `j`-th new level-1 latent, so the stack depends on `X_g` only, as Def A.2/A.3 state; the
  literal §2.1.2 shift at level 1 would condition the first chunk on the previous
  meta-context's last level-1 latent, which is not part of the RecGen state). The learned
  start latents `x0` are only used for the first chunk of a sequence, i.e. in the prefill.
  This differs from `Photon.Paper.Model.Photon2.forward` and PH-DEP-1
  (`Photon.Paper.Dependency.Photon2Model`), which apply the shift at level 1 too; so
  `Photon.Paper.Dependency.depSet2` does not describe this model (both readings and the
  dependency sets they give are compared in the `Photon.Paper.Dependency` module docstring).
* tokens: each level-0 latent is sampled independently through `head : Vec D0 → PMF Tok`
  (`List.mapM`); greedy decoding is `head = PMF.pure ∘ argmax`. `G^(1)` feeds back latents, not
  sampled tokens (the Dec. (l = 1) Embedder of Tables 10-12 is not modelled, as in PH-LDEC-1;
  PH-DEP-1 models it teacher-forced, `Photon.Paper.Dependency.Photon2Model.decEmb`). The tokens
  of one meta-context are therefore conditionally independent given `X_g`: there is no
  token-level autoregression, even within a level-1 chunk.
* re-encoding: embed the `C_1·C_2` new tokens, chunk them by `C^(1)` into `C_2` level-1 inputs
  (`chunkOf`, zero padding past the end, inferred) and run `F^(1)` from the cached `KV1`.

Width mismatch (reported by the Model owner): the LM head reads `Vec D0`, the text's `D_0`
(`U^(1)` maps to `ℝ^{R_1 × D_0}`), whereas Tables 10-12 run the level-1 decoder and LM head at
width 1664 = `D_1`, not `D_0` = 416. -/
noncomputable def photon2Gen {Tok : Type} (P : Photon2) (embed : Tok → Vec P.D0)
    (head : Vec P.D0 → PMF Tok) :
    GenModel Tok (Vec P.D2) (Vec P.D2) P.KV2 (Fin P.C2 → Vec P.D1) P.KV1 where
  F := P.enc2.F
  dec x :=
    let ys := decodeChunk P.dec2.G (P.dec2.U x) P.C2
    let zs := ys.flatMap fun y => decodeChunk P.dec1.G (P.dec1.U y) P.C1
    (zs.mapM head).map fun t => (t, chunkOf P.C2 ys 0)
  chunkL := P.enc2.chunker
  reenc low t :=
    let r := P.enc1.F.runFrom low ((List.range P.C2).map fun j =>
      P.enc1.chunker (chunkOf P.C1 (t.map embed) j))
    (chunkOf P.C2 r.1 0, r.2)

/-- PH-FULL-1 assembly: a concrete 2-level PHOTON in the module pattern of Tables 10-12
(inferred; no Dec. (l = 1) Embedder, LM head at width `D_0`; see `photon2Gen`):
level 1 chunks by `concatChunk` (`D_1 = C_1·D_0`), level 2 by `linChunk W b` (`D_2 = D_1`),
both converters are `linConverter R`, local decoders `G1`, `G2` run through `decodeChunk`,
`F^(1)`, `F^(2)` are `StreamEnc`s; plus token embedding and LM head. -/
noncomputable def photon2Assembly {Tok : Type} (C1 C2 D0 R : ℕ) (KV1 KV2 : Type)
    (F1 : StreamEnc (Vec (C1 * D0)) (Vec (C1 * D0)) KV1)
    (F2 : StreamEnc (Vec (C1 * D0)) (Vec (C1 * D0)) KV2)
    (W : Matrix (Fin (C1 * D0)) (Fin (C2 * (C1 * D0))) ℝ) (b : Vec (C1 * D0))
    (W1 : Matrix (Fin (R * D0)) (Fin (C1 * D0)) ℝ) (b1 : Vec (R * D0))
    (W2 : Matrix (Fin (R * (C1 * D0))) (Fin (C1 * D0)) ℝ) (b2 : Vec (R * (C1 * D0)))
    (x01 x02 : Vec (C1 * D0)) (G1 : (Fin R → Vec D0) → List (Vec D0) → Vec D0)
    (G2 : (Fin R → Vec (C1 * D0)) → List (Vec (C1 * D0)) → Vec (C1 * D0))
    (embed : Tok → Vec D0) (head : Vec D0 → PMF Tok) :
    GenModel Tok (Vec (C1 * D0)) (Vec (C1 * D0)) KV2 (Fin C2 → Vec (C1 * D0)) KV1 :=
  photon2Gen
    { C1, C2, D0, D1 := C1 * D0, D2 := C1 * D0, R1 := R, R2 := R, KV1, KV2,
      enc1 := ⟨concatChunk, F1⟩, enc2 := ⟨linChunk W b, F2⟩,
      dec2 := ⟨x02, linConverter R W2 b2, G2⟩, dec1 := ⟨x01, linConverter R W1 b1, G1⟩ }
    embed head

/-- The assembled PHOTON has a deterministic bottleneck (the premise of PH-RECGEN-DET):
`X̂^(1)_{I_{g+1}}` depends on `X_g` only. -/
theorem photon2Gen_bottleneckDet {Tok : Type} (P : Photon2) (embed : Tok → Vec P.D0)
    (head : Vec P.D0 → PMF Tok) :
    BottleneckDet (photon2Gen P embed head)
      (fun x => chunkOf P.C2 (decodeChunk P.dec2.G (P.dec2.U x) P.C2) 0) := by
  intro x t b hb
  simp only [photon2Gen, PMF.mem_support_map_iff, Prod.mk.injEq] at hb
  obtain ⟨_, _, _, rfl⟩ := hb
  rfl

/-- PH-RECGEN-DET for the assembled PHOTON (unregistered corollary): `recgenDet` at `photon2Gen`,
with `BottleneckDet` derived by `photon2Gen_bottleneckDet` instead of assumed. -/
theorem recgenDet_photon2 {Tok : Type} (P : Photon2) (embed : Tok → Vec P.D0)
    (head : Vec P.D0 → PMF Tok) {s0 s : Vec P.D2 × P.KV2 × P.KV1} {n : ℕ}
    {path : ℕ → Vec P.D2 × P.KV2} {toks : ℕ → List Tok} {t t' : List Tok}
    {b b' : Fin P.C2 → Vec P.D1} (hc : ConsistentFrom (photon2Gen P embed head) s0)
    (hst : ∀ i < n, (toks i, path (i + 1)) ∈ (recStep (photon2Gen P embed head) (path i)).support)
    (hs : Reachable (photon2Gen P embed head) s0 s)
    (h1 : (t, b) ∈ ((photon2Gen P embed head).dec s.1).support)
    (h2 : (t', b') ∈ ((photon2Gen P embed head).dec s.1).support) :
    path n = topTraj (photon2Gen P embed head)
        (fun x => chunkOf P.C2 (decodeChunk P.dec2.G (P.dec2.U x) P.C2) 0) n (path 0) ∧
      ((photon2Gen P embed head).reenc s.2.2 t).1 =
        ((photon2Gen P embed head).reenc s.2.2 t').1 :=
  recgenDet _ _ _ _ _ _ _ _ s0 n path toks s t t' b b' (photon2Gen_bottleneckDet P embed head)
    hc hst hs h1 h2

/-! ## Registry -/

open Photon.Registry in
/-- Registry rows of this module. -/
def registry : List Entry :=
  [ { id := "PH-GEN-1", decl := ``runHier, status := .exec,
      source := "§2.3.2 p.4 (photon.txt:240-251); App. A.2 Def A.2, pp.10-11 " ++
        "(photon.txt:630-653)",
      note := "hierStep = one meta-context step (decoder stack on X_g, bottom-up reenc of " ++
        "the sampled tokens through the lower-level state Low, A_{g+1} := C^(L)(X^(L-1)), " ++
        "Eq.(2)); runHier G s0 = p^Hier over the G emitted token blocks. The one-time " ++
        "prefill is abstracted to the post-prefill state s0. Noncomputable (Mathlib PMF)." },
    { id := "PH-GEN-2", decl := ``runRec, status := .exec,
      source := "§2.3.3 p.5 (photon.txt:253-298); App. A.2 Def A.3, p.11 " ++
        "(photon.txt:656-677); Fig. 2 p.4",
      note := "recStep = one RecGen step on (X_g, KV_{≤g}) only: same decoder stack, " ++
        "Â_{g+1} := C^(L)(X̂^(L-1)), Eq.(2); runRec G = p^Rec. Noncomputable (Mathlib PMF)." },
    { id := "PH-CONS-1", decl := ``consistentFrom_iff_paths,
      stmt? := some ``consistentFrom_iff_paths_stmt, status := .proved,
      source := "§2.3.3 p.5 (photon.txt:299-311); App. A.3 Def A.4 Eq.(3), p.11 " ++
        "(photon.txt:682-695)",
      note := "Def A.4 is ConsistentFrom m s0 (spec §4.3): Eq.(3) for every sampled " ++
        "continuation at every HierGen state reachable from s0 (inductive Reachable). The " ++
        "theorem is the iff with the g-indexed path form (every n-step positive-probability " ++
        "path, next meta-context g = n+1); no top-level premise. Horizon-free: all G at " ++
        "once. All-states version Consistent, consistentFrom_of_consistent." },
    { id := "PH-LEM-A5", decl := ``lemA5, stmt? := some ``lemA5_stmt,
      nonvacuous? := some ``lemA5_nonvacuous, status := .proved,
      source := "App. A.3 Lemma A.5 Eq.(4), p.11 (photon.txt:641-652)",
      note := "C^(L) applied to Eq.(3) at a reachable state. Witness exModel (consistent " ++
        "on reachable states only)." },
    { id := "PH-THM-A6", decl := ``thmA6, stmt? := some ``thmA6_stmt,
      nonvacuous? := some ``thmA6_nonvacuous, status := .proved,
      source := "App. A.3 Theorem A.6 and proof, Eq.(5), p.11 (photon.txt:664-706); " ++
        "p.12 remark (photon.txt:730-735)",
      note := "runRec m G (X_0, KV_0) = runHier m G s0 as PMFs over block lists, under " ++
        "ConsistentFrom m s0; Assumption A.1 by typing (STEP is a function). Proof: " ++
        "induction over reachable states, PMF.bind congruence on the decoder support " ++
        "(coupling), Lemma A.5, deterministic STEP. Witness exModel: 2-token blocks, " ++
        "re-encoding reads the lower-level token count (exModel_reenc_reads_low), decoder " ++
        "has two outcomes (exModel_dec_two_outcomes), ConsistentFrom holds " ++
        "(exModel_consistentFrom) but Consistent fails (exModel_not_consistent), and " ++
        "from the unreachable misaligned state p^Rec ≠ p^Hier (exModel_unreachable_differs)." },
    { id := "PH-THM-A6", role := "all-states-corollary", decl := ``thmA6_allStates,
      stmt? := some ``thmA6_allStates_stmt, nonvacuous? := some ``thmA6_allStates_nonvacuous,
      status := .proved,
      source := "App. A.3 Theorem A.6, p.11 (photon.txt:664-706); decisions D3",
      note := "Derived from thmA6 via consistentFrom_of_consistent. Witness alignedModel " ++
        "(two decoder outcomes, Consistent)." },
    { id := "PH-RECGEN-DET", decl := ``recgenDet, stmt? := some ``recgenDet_stmt,
      nonvacuous? := some ``recgenDet_nonvacuous, status := .proved,
      source := "Derived from §2.1.2 p.3 (photon.txt:136-168: G^(L) reads " ++
        "[U^(L)(X_g); X̂^(L-1)_{<j}]) and Tables 10-12 pp.16-17 (level-2 decoder has no " ++
        "embedder)",
      note := "Under BottleneckDet m h: (1) every sampled RecGen path of length n follows " ++
        "topTraj (no ConsistentFrom needed: recPath_topTraj, recStep_support_next); (2) with " ++
        "ConsistentFrom, all sampled continuations of a reachable state re-encode to the same " ++
        "bottleneck (consistency_forces_invariance). The registered statement conjoins both " ++
        "under all premises. photon2Gen_bottleneckDet: the assembled PHOTON satisfies " ++
        "BottleneckDet, so recgenDet_photon2 (unregistered) gives both parts for photon2Gen " ++
        "without that premise. Witness exModel with h = id and two distinct token blocks. " ++
        "Not formalized: the inventory consequence that, given the prompt, level-1 chunks " ++
        "are generated independently (only support-level determinism of the top-level " ++
        "trajectory is proved, not a factorization of the distribution runRec). In " ++
        "photon2Gen even the tokens within a chunk are sampled independently via " ++
        "List.mapM head (no Dec. (l = 1) Embedder), so 'autoregressive only within each " ++
        "chunk' does not hold literally there either." },
    { id := "PH-FULL-1", role := "assembly", decl := ``photon2Assembly, status := .exec,
      source := "p.3 (photon.txt:129-135); §2.1.1-§2.1.2 pp.2-3; App. A.2 Def A.2/A.3; " ++
        "Tables 10-12 pp.16-17",
      note := "GenModel from concatChunk, linChunk, StreamEnc, linConverter, decodeChunk " ++
        "(via photon2Gen on a Photon2) plus token embedding and LM head (inferred; sampling " ++
        "head via List.mapM, greedy = PMF.pure ∘ argmax). Inferred: level-1 chunk j of a " ++
        "meta-context is conditioned on the j-th new level-1 latent (no shift below the " ++
        "top level, forced by Def A.2/A.3), unlike Photon2.forward and PH-DEP-1, which " ++
        "shift at level 1; see the photon2Gen docstring and Photon.Paper.Dependency. Tokens " ++
        "are sampled independently given X_g (no token feedback; the Dec. (l = 1) Embedder " ++
        "of Tables 10-12 is not modelled, cf. PH-LDEC-1; PH-DEP-1 models it teacher-forced " ++
        "via decEmb). Width mismatch: head reads D_0 (text) while Tables 10-12 use " ++
        "1664 = D_1. Noncomputable (PMF)." } ]

end Photon.Paper.Generation

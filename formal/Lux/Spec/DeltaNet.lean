import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Lux.Spec.Basic
import Lux.Contract.Tolerance
import Lux.Registry.Types

/-!
# Chunked Gated DeltaNet, OnlineDCTracker, and Numeric Rounding Boundary (`Lux.Spec.DeltaNet`)

Covers the remaining three obligation rows:
- `LX-FDN-1` (`proved`): Chunked gated delta rule (`torch_core/fast_deltanet.py:21-91, 139-153,
  226-239`) equals token-by-token recurrent gated delta rule over `ℝ` for every chunk size `c > 0`,
  and zero-padding leaves both real-token outputs and the final state unchanged.
- `LX-GG-DC-32` (`proved`): `OnlineDCTracker` (`gguf/engine.py:169-224`) running batch-mean fold
  equals the bulk arithmetic mean over `ℚ`, and once locked (`c ≥ burn_in`) the centroid is
  immutable (`Δ_DC = 0`).
- `LX-NUM-1` (`recorded`): Empirical numeric rounding points and per-stage tolerance classes
  (`Lux.Contract.Tolerance`).
-/

namespace Lux.Spec.DeltaNet

open Finset

/-! ## LX-FDN-1: Chunked Gated Delta Rule = Recurrent Gated Delta Rule (`fast_deltanet.py`) -/

/-- One token step input `(q, k, v, g, β)` for a single head with dimensions `(dk, dv)`.
`q` is assumed already scaled by `1 / √dk`. -/
structure StepIn (dk dv : ℕ) where
  q : Fin dk → ℝ
  k : Fin dk → ℝ
  v : Fin dv → ℝ
  g : ℝ
  β : ℝ

/-- Zero-padding token (`q = 0, k = 0, v = 0, g = 0, β = 0`, `fast_deltanet.py:145-151`). -/
def StepIn.zero (dk dv : ℕ) : StepIn dk dv :=
  { q := fun _ => 0, k := fun _ => 0, v := fun _ => 0, g := 0, β := 0 }

/-- Recurrent associative memory state `S ∈ ℝ^{dk × dv}`. -/
abbrev State (dk dv : ℕ) := Fin dk → Fin dv → ℝ

/-- Vector-matrix product `x ᵥ* S` (`(x ᵥ* S)_b = ∑_a x_a S_{a,b}`). -/
def vecMatMul {dk dv : ℕ} (x : Fin dk → ℝ) (S : State dk dv) : Fin dv → ℝ :=
  fun b => ∑ a : Fin dk, x a * S a b

/-- Dot product `x · y` on `Fin dk → ℝ`. -/
def dotV {dk : ℕ} (x y : Fin dk → ℝ) : ℝ :=
  ∑ a : Fin dk, x a * y a

/-- Outer product `(k ⊗ u)_{a,b} = k_a * u_b`. -/
def outerProd {dk dv : ℕ} (k : Fin dk → ℝ) (u : Fin dv → ℝ) : State dk dv :=
  fun a b => k a * u b

/-- Scalar scaling of a state matrix. -/
def scaleState {dk dv : ℕ} (c : ℝ) (S : State dk dv) : State dk dv :=
  fun a b => c * S a b

/-- Elementwise addition of state matrices. -/
def addState {dk dv : ℕ} (S₁ S₂ : State dk dv) : State dk dv :=
  fun a b => S₁ a b + S₂ a b

/-- One token-by-token step of the recurrent Gated Delta Rule. -/
noncomputable def gdrStep {dk dv : ℕ} (S : State dk dv) (x : StepIn dk dv) :
    State dk dv × (Fin dv → ℝ) :=
  let Sdec := scaleState (Real.exp x.g) S
  let vPred := vecMatMul x.k Sdec
  let vNew : Fin dv → ℝ := fun b => x.β * (x.v b - vPred b)
  let S' := addState Sdec (outerProd x.k vNew)
  let out := vecMatMul x.q S'
  (S', out)

/-- Token-by-token recurrent Gated Delta Rule over a sequence `xs`. -/
noncomputable def recurrentGDR {dk dv : ℕ} (S0 : State dk dv) (xs : List (StepIn dk dv)) :
    State dk dv × List (Fin dv → ℝ) :=
  xs.foldl
    (fun (acc : State dk dv × List (Fin dv → ℝ)) x =>
      let res := gdrStep acc.1 x
      (res.1, acc.2 ++ [res.2]))
    (S0, [])

private theorem recurrentGDR_fold_prefix {dk dv : ℕ} (S0 : State dk dv)
    (pref : List (Fin dv → ℝ)) (xs : List (StepIn dk dv)) :
    xs.foldl
      (fun (acc : State dk dv × List (Fin dv → ℝ)) x =>
        let res := gdrStep acc.1 x
        (res.1, acc.2 ++ [res.2]))
      (S0, pref) =
    ((recurrentGDR S0 xs).1, pref ++ (recurrentGDR S0 xs).2) := by
  induction xs generalizing S0 pref with
  | nil => simp [recurrentGDR]
  | cons x rest ih =>
    simp only [recurrentGDR, List.foldl_cons, List.nil_append] at ih ⊢
    rw [ih (gdrStep S0 x).1 (pref ++ [(gdrStep S0 x).2]),
      ih (gdrStep S0 x).1 [(gdrStep S0 x).2], List.append_assoc]

theorem recurrentGDR_nil {dk dv : ℕ} (S0 : State dk dv) :
    recurrentGDR S0 [] = (S0, []) := rfl

theorem recurrentGDR_cons {dk dv : ℕ} (S0 : State dk dv) (x : StepIn dk dv)
    (xs : List (StepIn dk dv)) :
    recurrentGDR S0 (x :: xs) =
      let res := gdrStep S0 x
      let r := recurrentGDR res.1 xs
      (r.1, res.2 :: r.2) := by
  unfold recurrentGDR
  simp only [List.foldl_cons, List.nil_append]
  rw [recurrentGDR_fold_prefix]
  rfl

theorem recurrentGDR_append {dk dv : ℕ} (S0 : State dk dv)
    (xs ys : List (StepIn dk dv)) :
    recurrentGDR S0 (xs ++ ys) =
      let r1 := recurrentGDR S0 xs
      let r2 := recurrentGDR r1.1 ys
      (r2.1, r1.2 ++ r2.2) := by
  unfold recurrentGDR
  rw [List.foldl_append]
  exact recurrentGDR_fold_prefix _ _ ys

theorem recurrentGDR_outputs_length {dk dv : ℕ} (S0 : State dk dv)
    (xs : List (StepIn dk dv)) :
    (recurrentGDR S0 xs).2.length = xs.length := by
  induction xs generalizing S0 with
  | nil => simp [recurrentGDR]
  | cons x rest ih =>
    rw [recurrentGDR_cons]
    simp [ih]

theorem gdrStep_zero {dk dv : ℕ} (S : State dk dv) :
    gdrStep S (StepIn.zero dk dv) = (S, fun _ => 0) := by
  unfold gdrStep StepIn.zero
  apply Prod.ext
  · funext a b
    simp [scaleState, addState, outerProd]
  · funext b
    simp [vecMatMul]

theorem recurrentGDR_replicate_zero {dk dv : ℕ} (S0 : State dk dv) (p : ℕ) :
    recurrentGDR S0 (List.replicate p (StepIn.zero dk dv)) =
      (S0, List.replicate p (fun _ => 0)) := by
  induction p with
  | zero => simp [recurrentGDR]
  | succ p ih =>
    rw [List.replicate_succ, recurrentGDR_cons, gdrStep_zero]
    dsimp only
    rw [ih]
    rfl

theorem recurrentGDR_append_zeros {dk dv : ℕ} (S0 : State dk dv)
    (xs : List (StepIn dk dv)) (p : ℕ) :
    recurrentGDR S0 (xs ++ List.replicate p (StepIn.zero dk dv)) =
      ((recurrentGDR S0 xs).1, (recurrentGDR S0 xs).2 ++ List.replicate p (fun _ => 0)) := by
  rw [recurrentGDR_append]
  dsimp only
  rw [recurrentGDR_replicate_zero]

/-! ### Unit-lower-triangular forward substitution `(I + strictLower(L))^{-1} rhs` -/

/-- Structural recursion computing the prefix `[0, n)` of `(I + strictLower(L))^{-1} rhs`. -/
noncomputable def solveUnitLower {d : ℕ} (L : ℕ → ℕ → ℝ) (rhs : ℕ → Fin d → ℝ) :
    ℕ → ℕ → Fin d → ℝ
  | 0 => fun _ _ => 0
  | n + 1 =>
    let prev := solveUnitLower L rhs n
    fun i b =>
      if i < n then prev i b
      else if i = n then rhs n b - ∑ j ∈ Finset.range n, L n j * prev j b
      else 0

private theorem solveUnitLower_of_lt {d : ℕ} (L : ℕ → ℕ → ℝ) (rhs : ℕ → Fin d → ℝ)
    (m n i : ℕ) (hi : i < n) (hnm : n ≤ m) :
    solveUnitLower L rhs m i = solveUnitLower L rhs n i := by
  induction hnm with
  | refl => rfl
  | step hle ih =>
    rename_i k
    funext b
    have hik : i < k := lt_of_lt_of_le hi hle
    simp only [solveUnitLower, hik, ↓reduceIte]
    exact congrFun ih b

/-- Exact forward-substitution solution `X` of `(I + strictLower(L)) X = rhs`. -/
noncomputable def fwdSub {d : ℕ} (L : ℕ → ℕ → ℝ) (rhs : ℕ → Fin d → ℝ) (i : ℕ) : Fin d → ℝ :=
  solveUnitLower L rhs (i + 1) i

/-- `fwdSub L rhs` satisfies the unit-lower-triangular linear system `(I + strictLower(L)) X = rhs`. -/
theorem fwdSub_eq {d : ℕ} (L : ℕ → ℕ → ℝ) (rhs : ℕ → Fin d → ℝ) (i : ℕ) (b : Fin d) :
    fwdSub L rhs i b = rhs i b - ∑ j ∈ Finset.range i, L i j * fwdSub L rhs j b := by
  change solveUnitLower L rhs (i + 1) i b = _
  simp only [solveUnitLower, lt_irrefl, ↓reduceIte]
  congr 1
  refine Finset.sum_congr rfl fun j hj => ?_
  have hji : j < i := Finset.mem_range.mp hj
  congr 1
  exact congrFun (solveUnitLower_of_lt L rhs i (j + 1) j (Nat.lt_succ_self j) (Nat.succ_le_of_lt hji)) b

/-- Uniqueness of the solution to `(I + strictLower(L)) Y = rhs`. -/
theorem fwdSub_unique {d : ℕ} (L : ℕ → ℕ → ℝ) (rhs Y : ℕ → Fin d → ℝ)
    (hY : ∀ i b, Y i b + ∑ j ∈ Finset.range i, L i j * Y j b = rhs i b) (i : ℕ) :
    Y i = fwdSub L rhs i := by
  induction i using Nat.strong_induction_on with
  | ind i ih =>
    funext b
    rw [fwdSub_eq]
    have hsum :
        ∑ j ∈ Finset.range i, L i j * Y j b =
          ∑ j ∈ Finset.range i, L i j * fwdSub L rhs j b := by
      refine Finset.sum_congr rfl fun j hj => ?_
      rw [ih j (Finset.mem_range.mp hj)]
    linarith [hY i b]

/-! ### Single-chunk Gated Delta Rule (`fast_deltanet.py:62-88`) -/

/-- Cumulative decay `Γ_i = ∑_{j ≤ i} g_j` inside a chunk `ch : Fin c → StepIn dk dv`. -/
def cumG {dk dv c : ℕ} (ch : Fin c → StepIn dk dv) (i : ℕ) : ℝ :=
  ∑ j ∈ Finset.range (i + 1), if h : j < c then (ch ⟨j, h⟩).g else 0

private theorem cumG_zero {dk dv c : ℕ} (ch : Fin c → StepIn dk dv) (h0 : 0 < c) :
    cumG ch 0 = (ch ⟨0, h0⟩).g := by
  simp [cumG, h0]

private theorem cumG_succ {dk dv c : ℕ} (ch : Fin c → StepIn dk dv) {i : ℕ} (hi : i + 1 < c) :
    cumG ch (i + 1) = cumG ch i + (ch ⟨i + 1, hi⟩).g := by
  unfold cumG
  rw [Finset.sum_range_succ]
  simp [hi]

/-- Strictly lower triangular entries `U_{i,j} = (β_i (k_i · k_j)) exp(Γ_i - Γ_j)` of the
chunk TRSM matrix `ut` (`fast_deltanet.py:67`). -/
noncomputable def chunkStrictU {dk dv c : ℕ} (ch : Fin c → StepIn dk dv) (i j : ℕ) : ℝ :=
  if hi : i < c then
    if hj : j < c then
      ((ch ⟨i, hi⟩).β * dotV (ch ⟨i, hi⟩).k (ch ⟨j, hj⟩).k) * Real.exp (cumG ch i - cumG ch j)
    else 0
  else 0

/-- RHS block `v_β` (`fast_deltanet.py:56`). -/
def chunkRhsV {dk dv c : ℕ} (ch : Fin c → StepIn dk dv) (i : ℕ) : Fin dv → ℝ :=
  if hi : i < c then fun b => (ch ⟨i, hi⟩).β * (ch ⟨i, hi⟩).v b else fun _ => 0

/-- RHS block `k_β ⊙ exp(Γ)` (`fast_deltanet.py:57, 71`). -/
noncomputable def chunkRhsK {dk dv c : ℕ} (ch : Fin c → StepIn dk dv) (i : ℕ) : Fin dk → ℝ :=
  if hi : i < c then
    fun a => (ch ⟨i, hi⟩).β * Real.exp (cumG ch i) * (ch ⟨i, hi⟩).k a
  else fun _ => 0

/-- Single-chunk WY update `v_n = ṽ - κ S_0`, outputs `o = (q ⊙ e^Γ) S_0 + ((q kᵀ) ⊙ P) v_n`,
and next state `S' = e^{Γ_{c-1}} S_0 + (k ⊙ e^{Γ_{c-1} - Γ})ᵀ v_n` (`fast_deltanet.py:73-88`). -/
noncomputable def chunkStep {dk dv c : ℕ} (ch : Fin c → StepIn dk dv) (S0 : State dk dv) :
    State dk dv × List (Fin dv → ℝ) :=
  let L := chunkStrictU ch
  let vTilde := fwdSub L (chunkRhsV ch)
  let kCorr := fwdSub L (chunkRhsK ch)
  let vN : ℕ → Fin dv → ℝ := fun i b => vTilde i b - vecMatMul (kCorr i) S0 b
  let outs : List (Fin dv → ℝ) :=
    (List.finRange c).map fun i =>
      fun b =>
        Real.exp (cumG ch i.val) * vecMatMul (ch i).q S0 b +
          ∑ j ∈ Finset.range (i.val + 1),
            if hj : j < c then
              dotV (ch i).q (ch ⟨j, hj⟩).k * Real.exp (cumG ch i.val - cumG ch j) * vN j b
            else 0
  let Snext : State dk dv :=
    if c = 0 then S0
    else fun a b =>
      Real.exp (cumG ch (c - 1)) * S0 a b +
        ∑ j ∈ Finset.range c,
          if hj : j < c then
            (ch ⟨j, hj⟩).k a * Real.exp (cumG ch (c - 1) - cumG ch j) * vN j b
          else 0
  (Snext, outs)

/-- Closed-form recurrent state after processing the first `t` tokens (`0 ≤ t ≤ c`) of chunk `ch`. -/
private noncomputable def closedState {dk dv c : ℕ} (ch : Fin c → StepIn dk dv)
    (S0 : State dk dv) (vN : ℕ → Fin dv → ℝ) (t : ℕ) : State dk dv :=
  if t = 0 then S0
  else fun a b =>
    Real.exp (cumG ch (t - 1)) * S0 a b +
      ∑ j ∈ Finset.range t,
        if hj : j < c then
          (ch ⟨j, hj⟩).k a * Real.exp (cumG ch (t - 1) - cumG ch j) * vN j b
        else 0

private theorem vecMatMul_closedState_decayed {dk dv c : ℕ} (ch : Fin c → StepIn dk dv)
    (S0 : State dk dv) (vN : ℕ → Fin dv → ℝ) {t : ℕ} (ht : t < c) (x : Fin dk → ℝ) (b : Fin dv) :
    vecMatMul x (scaleState (Real.exp (ch ⟨t, ht⟩).g) (closedState ch S0 vN t)) b =
      Real.exp (cumG ch t) * vecMatMul x S0 b +
        ∑ j ∈ Finset.range t,
          if hj : j < c then
            dotV x (ch ⟨j, hj⟩).k * Real.exp (cumG ch t - cumG ch j) * vN j b
          else 0 := by
  cases t with
  | zero =>
    simp only [closedState, ↓reduceIte, scaleState, vecMatMul, Finset.range_zero, Finset.sum_empty,
      add_zero, cumG_zero ch ht, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => by ring
  | succ m =>
    have hcum : cumG ch (m + 1) = cumG ch m + (ch ⟨m + 1, ht⟩).g := cumG_succ ch ht
    simp only [closedState, Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel, scaleState,
      vecMatMul]
    have hsplit :
        ∑ a : Fin dk, x a * (Real.exp (ch ⟨m + 1, ht⟩).g *
            (Real.exp (cumG ch m) * S0 a b +
              ∑ j ∈ Finset.range (m + 1),
                if hj : j < c then
                  (ch ⟨j, hj⟩).k a * Real.exp (cumG ch m - cumG ch j) * vN j b
                else 0)) =
          (∑ a : Fin dk, Real.exp (cumG ch (m + 1)) * (x a * S0 a b)) +
          ∑ a : Fin dk, ∑ j ∈ Finset.range (m + 1),
            if hj : j < c then
              (x a * (ch ⟨j, hj⟩).k a) * Real.exp (cumG ch (m + 1) - cumG ch j) * vN j b
            else 0 := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [mul_add, mul_add, Finset.mul_sum, Finset.mul_sum]
      congr 1
      · have hexp : Real.exp (ch ⟨m + 1, ht⟩).g * Real.exp (cumG ch m) =
            Real.exp (cumG ch (m + 1)) := by
          rw [← Real.exp_add, add_comm, ← hcum]
        calc x a * (Real.exp (ch ⟨m + 1, ht⟩).g * (Real.exp (cumG ch m) * S0 a b))
            = (Real.exp (ch ⟨m + 1, ht⟩).g * Real.exp (cumG ch m)) * (x a * S0 a b) := by ring
          _ = Real.exp (cumG ch (m + 1)) * (x a * S0 a b) := by rw [hexp]
      · refine Finset.sum_congr rfl fun j _ => ?_
        split_ifs with hj
        · have hexp : Real.exp (ch ⟨m + 1, ht⟩).g * Real.exp (cumG ch m - cumG ch j) =
              Real.exp (cumG ch (m + 1) - cumG ch j) := by
            rw [← Real.exp_add]
            congr 1
            rw [hcum]; ring
          calc x a * (Real.exp (ch ⟨m + 1, ht⟩).g *
                ((ch ⟨j, hj⟩).k a * Real.exp (cumG ch m - cumG ch j) * vN j b))
              = (x a * (ch ⟨j, hj⟩).k a) *
                  (Real.exp (ch ⟨m + 1, ht⟩).g * Real.exp (cumG ch m - cumG ch j)) * vN j b := by
                ring
            _ = (x a * (ch ⟨j, hj⟩).k a) * Real.exp (cumG ch (m + 1) - cumG ch j) * vN j b := by
                rw [hexp]
        · ring
    rw [hsplit, ← Finset.mul_sum, Finset.sum_comm]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    split_ifs with hj
    · simp only [dotV, Finset.sum_mul]
    · simp

private theorem vN_eq_recurrent_delta {dk dv c : ℕ} (ch : Fin c → StepIn dk dv)
    (S0 : State dk dv) {t : ℕ} (ht : t < c) (b : Fin dv) :
    let L := chunkStrictU ch
    let vN : ℕ → Fin dv → ℝ := fun i b => fwdSub L (chunkRhsV ch) i b -
      vecMatMul (fwdSub L (chunkRhsK ch) i) S0 b
    vN t b = (ch ⟨t, ht⟩).β * ((ch ⟨t, ht⟩).v b -
      vecMatMul (ch ⟨t, ht⟩).k (scaleState (Real.exp (ch ⟨t, ht⟩).g) (closedState ch S0 vN t)) b) := by
  intro L vN
  rw [vecMatMul_closedState_decayed ch S0 vN ht]
  have hv := fwdSub_eq L (chunkRhsV ch) t b
  have hk : vecMatMul (fwdSub L (chunkRhsK ch) t) S0 b =
      vecMatMul (chunkRhsK ch t) S0 b -
        ∑ j ∈ Finset.range t, L t j * vecMatMul (fwdSub L (chunkRhsK ch) j) S0 b := by
    unfold vecMatMul
    simp_rw [fwdSub_eq L (chunkRhsK ch) t]
    have hsplit :
        ∑ a : Fin dk,
            (chunkRhsK ch t a - ∑ j ∈ Finset.range t, L t j * fwdSub L (chunkRhsK ch) j a) *
              S0 a b =
          (∑ a : Fin dk, chunkRhsK ch t a * S0 a b) -
            ∑ a : Fin dk, ∑ j ∈ Finset.range t, L t j * (fwdSub L (chunkRhsK ch) j a * S0 a b) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [sub_mul, Finset.sum_mul]
      congr 1
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hsplit, Finset.sum_comm]
    congr 1
    refine Finset.sum_congr rfl fun j _ => (Finset.mul_sum _ _ _).symm
  have hrhsV : chunkRhsV ch t b = (ch ⟨t, ht⟩).β * (ch ⟨t, ht⟩).v b := by
    simp [chunkRhsV, ht]
  have hrhsK : vecMatMul (chunkRhsK ch t) S0 b =
      (ch ⟨t, ht⟩).β * (Real.exp (cumG ch t) * vecMatMul (ch ⟨t, ht⟩).k S0 b) := by
    simp only [vecMatMul, chunkRhsK, ht, ↓reduceDIte, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => by ring
  have hsumL :
      ∑ j ∈ Finset.range t, L t j * vN j b =
        (ch ⟨t, ht⟩).β *
          ∑ j ∈ Finset.range t,
            if hj : j < c then
              dotV (ch ⟨t, ht⟩).k (ch ⟨j, hj⟩).k * Real.exp (cumG ch t - cumG ch j) * vN j b
            else 0 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hjc : j < c := lt_trans (Finset.mem_range.mp hj) ht
    simp only [L, chunkStrictU, ht, hjc, ↓reduceDIte]
    ring
  have hsubSum :
      (∑ j ∈ Finset.range t, L t j * fwdSub L (chunkRhsV ch) j b) -
          (∑ j ∈ Finset.range t, L t j * vecMatMul (fwdSub L (chunkRhsK ch) j) S0 b) =
        ∑ j ∈ Finset.range t, L t j * vN j b := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => by dsimp only [vN]; ring
  dsimp only [vN]
  rw [hv, hk, hrhsV, hrhsK]
  linarith [hsubSum, hsumL]

private theorem closedState_step {dk dv c : ℕ} (ch : Fin c → StepIn dk dv)
    (S0 : State dk dv) {t : ℕ} (ht : t < c) :
    let L := chunkStrictU ch
    let vN : ℕ → Fin dv → ℝ := fun i b => fwdSub L (chunkRhsV ch) i b -
      vecMatMul (fwdSub L (chunkRhsK ch) i) S0 b
    gdrStep (closedState ch S0 vN t) (ch ⟨t, ht⟩) =
      (closedState ch S0 vN (t + 1),
       fun b =>
         Real.exp (cumG ch t) * vecMatMul (ch ⟨t, ht⟩).q S0 b +
           ∑ j ∈ Finset.range (t + 1),
             if hj : j < c then
               dotV (ch ⟨t, ht⟩).q (ch ⟨j, hj⟩).k * Real.exp (cumG ch t - cumG ch j) * vN j b
             else 0) := by
  intro L vN
  have hS :
      (gdrStep (closedState ch S0 vN t) (ch ⟨t, ht⟩)).1 = closedState ch S0 vN (t + 1) := by
    funext a b
    dsimp only [gdrStep, addState, outerProd]
    have hv : (ch ⟨t, ht⟩).β * ((ch ⟨t, ht⟩).v b -
        vecMatMul (ch ⟨t, ht⟩).k (scaleState (Real.exp (ch ⟨t, ht⟩).g) (closedState ch S0 vN t)) b) =
        vN t b := (vN_eq_recurrent_delta ch S0 ht b).symm
    rw [hv]
    cases t with
    | zero =>
      simp only [closedState, ↓reduceIte, Nat.succ_ne_zero, scaleState,
        Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add, ht, ↓reduceDIte,
        cumG_zero ch ht, sub_self, Real.exp_zero, mul_one]
    | succ m =>
      have hcum : cumG ch (m + 1) = cumG ch m + (ch ⟨m + 1, ht⟩).g := cumG_succ ch ht
      simp only [closedState, Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel, scaleState]
      conv_rhs => rw [Finset.sum_range_succ]
      simp only [ht, ↓reduceDIte, sub_self, Real.exp_zero, mul_one]
      rw [mul_add, Finset.mul_sum]
      have h1 : Real.exp (ch ⟨m + 1, ht⟩).g * (Real.exp (cumG ch m) * S0 a b) =
          Real.exp (cumG ch (m + 1)) * S0 a b := by
        rw [← mul_assoc, ← Real.exp_add, add_comm, ← hcum]
      have h2 :
          ∑ j ∈ Finset.range (m + 1),
              Real.exp (ch ⟨m + 1, ht⟩).g *
                (if hj : j < c then
                  (ch ⟨j, hj⟩).k a * Real.exp (cumG ch m - cumG ch j) * vN j b
                else 0) =
            ∑ j ∈ Finset.range (m + 1),
              if hj : j < c then
                (ch ⟨j, hj⟩).k a * Real.exp (cumG ch (m + 1) - cumG ch j) * vN j b
              else 0 := by
        refine Finset.sum_congr rfl fun j _ => ?_
        split_ifs with hj
        · have hexp : Real.exp (ch ⟨m + 1, ht⟩).g * Real.exp (cumG ch m - cumG ch j) =
              Real.exp (cumG ch (m + 1) - cumG ch j) := by
            rw [← Real.exp_add]; congr 1; rw [hcum]; ring
          calc Real.exp (ch ⟨m + 1, ht⟩).g *
                ((ch ⟨j, hj⟩).k a * Real.exp (cumG ch m - cumG ch j) * vN j b)
              = (ch ⟨j, hj⟩).k a *
                  (Real.exp (ch ⟨m + 1, ht⟩).g * Real.exp (cumG ch m - cumG ch j)) * vN j b := by
                ring
            _ = (ch ⟨j, hj⟩).k a * Real.exp (cumG ch (m + 1) - cumG ch j) * vN j b := by rw [hexp]
        · ring
      rw [h1, h2, add_assoc]
  refine Prod.ext hS ?_
  funext b
  change vecMatMul (ch ⟨t, ht⟩).q (gdrStep (closedState ch S0 vN t) (ch ⟨t, ht⟩)).1 b = _
  rw [hS]
  simp only [closedState, Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel, vecMatMul]
  have hsplit :
      ∑ a : Fin dk, (ch ⟨t, ht⟩).q a *
          (Real.exp (cumG ch t) * S0 a b +
            ∑ j ∈ Finset.range (t + 1),
              if hj : j < c then
                (ch ⟨j, hj⟩).k a * Real.exp (cumG ch t - cumG ch j) * vN j b
              else 0) =
        (∑ a : Fin dk, Real.exp (cumG ch t) * ((ch ⟨t, ht⟩).q a * S0 a b)) +
          ∑ a : Fin dk, ∑ j ∈ Finset.range (t + 1),
            if hj : j < c then
              ((ch ⟨t, ht⟩).q a * (ch ⟨j, hj⟩).k a) * Real.exp (cumG ch t - cumG ch j) * vN j b
            else 0 := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [mul_add, Finset.mul_sum]
    congr 1
    · ring
    · refine Finset.sum_congr rfl fun j _ => ?_
      split_ifs with hj
      · ring
      · ring
  rw [hsplit, ← Finset.mul_sum, Finset.sum_comm]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs with hj
  · simp only [dotV, Finset.sum_mul]
  · simp

/-- Exact single-chunk equivalence: `chunkStep ch S0 = recurrentGDR S0 ((List.finRange c).map ch)`. -/
theorem chunkStep_eq_recurrent {dk dv c : ℕ} (ch : Fin c → StepIn dk dv) (S0 : State dk dv) :
    chunkStep ch S0 = recurrentGDR S0 ((List.finRange c).map ch) := by
  set L := chunkStrictU ch
  set vN : ℕ → Fin dv → ℝ := fun i b => fwdSub L (chunkRhsV ch) i b -
    vecMatMul (fwdSub L (chunkRhsK ch) i) S0 b
  set outAt : (i : ℕ) → (i < c) → (Fin dv → ℝ) := fun i hi b =>
    Real.exp (cumG ch i) * vecMatMul (ch ⟨i, hi⟩).q S0 b +
      ∑ j ∈ Finset.range (i + 1),
        if hj : j < c then
          dotV (ch ⟨i, hi⟩).q (ch ⟨j, hj⟩).k * Real.exp (cumG ch i - cumG ch j) * vN j b
        else 0
  have hprefix : ∀ (t : ℕ) (ht : t ≤ c),
      recurrentGDR S0 ((List.range t).attach.map fun ⟨i, hi⟩ =>
          ch ⟨i, lt_of_lt_of_le (List.mem_range.mp hi) ht⟩) =
        (closedState ch S0 vN t,
         (List.range t).attach.map fun ⟨i, hi⟩ =>
           outAt i (lt_of_lt_of_le (List.mem_range.mp hi) ht)) := by
    intro t
    induction t with
    | zero =>
      intro _
      simp [recurrentGDR, closedState]
    | succ t ih =>
      intro ht
      have hlist :
          (List.range (t + 1)).attach.map
              (fun ⟨i, hi⟩ => ch ⟨i, lt_of_lt_of_le (List.mem_range.mp hi) ht⟩) =
            ((List.range t).attach.map
              (fun ⟨i, hi⟩ => ch ⟨i, lt_of_lt_of_le (List.mem_range.mp hi) (Nat.le_of_succ_le ht)⟩)) ++
              [ch ⟨t, ht⟩] := by
        apply List.ext_getElem
        · simp
        · intro k h1 h2
          simp only [List.length_map, List.length_attach, List.length_range] at h1
          by_cases hkt : k < t
          · simp [List.getElem_append_left, hkt]
          · have hkeq : k = t := by omega
            subst hkeq
            simp [List.getElem_append_right]
      have houtlist :
          (List.range (t + 1)).attach.map
              (fun ⟨i, hi⟩ => outAt i (lt_of_lt_of_le (List.mem_range.mp hi) ht)) =
            ((List.range t).attach.map
              (fun ⟨i, hi⟩ => outAt i (lt_of_lt_of_le (List.mem_range.mp hi) (Nat.le_of_succ_le ht)))) ++
              [outAt t ht] := by
        apply List.ext_getElem
        · simp
        · intro k h1 h2
          simp only [List.length_map, List.length_attach, List.length_range] at h1
          by_cases hkt : k < t
          · simp only [List.getElem_append_left, List.length_map, List.length_attach,
              List.length_range, hkt, List.getElem_map]
            congr 1
            simp
          · have hkeq : k = t := by omega
            subst hkeq
            simp only [List.getElem_append_right, List.length_map, List.length_attach,
              List.length_range, le_refl, Nat.sub_self, List.getElem_singleton, List.getElem_map]
            congr 1
            simp
      rw [hlist, houtlist, recurrentGDR_append, ih (Nat.le_of_succ_le ht)]
      dsimp only
      rw [recurrentGDR_cons]
      dsimp only
      rw [recurrentGDR_nil]
      dsimp only
      rw [closedState_step ch S0 ht]
  have hfinEq :
      (List.finRange c).map ch =
        (List.range c).attach.map fun ⟨i, hi⟩ => ch ⟨i, List.mem_range.mp hi⟩ := by
    apply List.ext_getElem
    · simp
    · intro k h1 h2
      simp
  have houtFinEq :
      (List.finRange c).map (fun i => outAt i.val i.isLt) =
        (List.range c).attach.map fun ⟨i, hi⟩ => outAt i (List.mem_range.mp hi) := by
    apply List.ext_getElem
    · simp
    · intro k h1 h2
      simp only [List.getElem_map]
      congr 1
      simp
  rw [hfinEq, hprefix c le_rfl, ← houtFinEq]
  rfl

/-- Full chunked Gated Delta Rule (`FastDeltaNetPrefillEngine.__call__`, `fast_deltanet.py:144-160`):
zero-pads `xs` to a multiple of `c`, processes each `c`-token chunk via `chunkStep`, and slices the
outputs back to `xs.length`. -/
noncomputable def chunkGDR {dk dv : ℕ} (c : ℕ) (S0 : State dk dv) (xs : List (StepIn dk dv)) :
    State dk dv × List (Fin dv → ℝ) :=
  if c = 0 then recurrentGDR S0 xs
  else
    let pad := (c - xs.length % c) % c
    let xsPad := xs ++ List.replicate pad (StepIn.zero dk dv)
    let nChunks := xsPad.length / c
    let res := (List.range nChunks).foldl
      (fun (acc : State dk dv × List (Fin dv → ℝ)) t =>
        let ch : Fin c → StepIn dk dv :=
          fun i => xsPad.getD (t * c + i.val) (StepIn.zero dk dv)
        let r := chunkStep ch acc.1
        (r.1, acc.2 ++ r.2))
      (S0, [])
    (res.1, res.2.take xs.length)

private theorem chunkFold_eq_recurrent {dk dv : ℕ} (c : ℕ)
    (xsPad : List (StepIn dk dv)) (S0 : State dk dv) :
    ∀ (k : ℕ), k * c ≤ xsPad.length →
      (List.range k).foldl
        (fun (acc : State dk dv × List (Fin dv → ℝ)) t =>
          let ch : Fin c → StepIn dk dv :=
            fun i => xsPad.getD (t * c + i.val) (StepIn.zero dk dv)
          let r := chunkStep ch acc.1
          (r.1, acc.2 ++ r.2))
        (S0, []) =
      recurrentGDR S0 (xsPad.take (k * c)) := by
  intro k
  induction k with
  | zero =>
    intro _
    simp [recurrentGDR]
  | succ k ih =>
    intro hk
    have hkle : k * c ≤ xsPad.length := by
      have : k * c ≤ (k + 1) * c := Nat.mul_le_mul_right c (Nat.le_succ k)
      omega
    rw [List.range_succ, List.foldl_append, ih hkle, List.foldl_cons, List.foldl_nil]
    set ch : Fin c → StepIn dk dv :=
      fun i => xsPad.getD (k * c + i.val) (StepIn.zero dk dv)
    have htake : xsPad.take ((k + 1) * c) = xsPad.take (k * c) ++ (List.finRange c).map ch := by
      apply List.ext_getElem
      · rw [List.length_take, List.length_append, List.length_take, List.length_map,
          List.length_finRange, Nat.min_eq_left hk, Nat.min_eq_left hkle, add_mul, one_mul]
      · intro j h1 h2
        rw [List.getElem_take]
        by_cases hjk : j < k * c
        · have hlen : (xsPad.take (k * c)).length = k * c := by
            rw [List.length_take, Nat.min_eq_left hkle]
          rw [List.getElem_append_left (by omega), List.getElem_take]
        · have hlen : (xsPad.take (k * c)).length = k * c := by
            rw [List.length_take, Nat.min_eq_left hkle]
          have hge : (xsPad.take (k * c)).length ≤ j := by omega
          rw [List.getElem_append_right hge]
          simp only [hlen, List.getElem_map, List.getElem_finRange, ch, Fin.val_cast]
          have hidx : k * c + (j - k * c) = j := by omega
          have hjlt : j < xsPad.length := by
            rw [List.length_take, Nat.min_eq_left hk] at h1
            omega
          rw [hidx, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hjlt]
          rfl
    rw [htake, recurrentGDR_append]
    dsimp only
    rw [← chunkStep_eq_recurrent ch]

/-- Chunked Gated Delta Rule equals recurrent Gated Delta Rule for all `c > 0`. -/
theorem chunkGDR_eq_recurrent {dk dv : ℕ} (c : ℕ) (hc : 0 < c) (S0 : State dk dv)
    (xs : List (StepIn dk dv)) :
    chunkGDR c S0 xs = recurrentGDR S0 xs := by
  have hc0 : c ≠ 0 := Nat.ne_of_gt hc
  unfold chunkGDR
  simp only [hc0, ↓reduceIte]
  set pad := (c - xs.length % c) % c
  set xsPad := xs ++ List.replicate pad (StepIn.zero dk dv)
  have hdvd : c ∣ xsPad.length := by
    have hlen : xsPad.length = xs.length + pad := by simp [xsPad]
    rw [hlen]
    have hrem : xs.length % c < c := Nat.mod_lt _ hc
    by_cases h0 : xs.length % c = 0
    · have hpad0 : pad = 0 := by simp [pad, h0]
      rw [hpad0, add_zero]
      exact Nat.dvd_of_mod_eq_zero h0
    · have hpad : pad = c - xs.length % c := by
        dsimp only [pad]
        exact Nat.mod_eq_of_lt (by omega)
      rw [hpad]
      have hdiv : xs.length / c * c + xs.length % c = xs.length := Nat.div_add_mod' xs.length c
      refine ⟨xs.length / c + 1, ?_⟩
      rw [mul_add, mul_one, mul_comm c (xs.length / c)]
      omega
  have hmul : xsPad.length / c * c = xsPad.length := Nat.div_mul_cancel hdvd
  rw [chunkFold_eq_recurrent c xsPad S0 (xsPad.length / c) (le_of_eq hmul), hmul,
    List.take_length]
  rw [recurrentGDR_append_zeros]
  have hlen : (recurrentGDR S0 xs).2.length = xs.length := recurrentGDR_outputs_length S0 xs
  rw [List.take_append_of_le_length (le_of_eq hlen.symm), ← hlen, List.take_length]

/-- Zero-padding leaves both real-token outputs and the final state unchanged. -/
theorem chunkGDR_pad_invariant {dk dv : ℕ} (c : ℕ) (hc : 0 < c) (S0 : State dk dv)
    (xs : List (StepIn dk dv)) (p : ℕ) :
    chunkGDR c S0 (xs ++ List.replicate p (StepIn.zero dk dv)) =
      ((chunkGDR c S0 xs).1, (chunkGDR c S0 xs).2 ++ List.replicate p (fun _ => 0)) := by
  rw [chunkGDR_eq_recurrent c hc, chunkGDR_eq_recurrent c hc, recurrentGDR_append_zeros]

/-- LX-FDN-1: Over `ℝ`, for every chunk size `c > 0`, `chunkGDR` equals token-by-token
`recurrentGDR`, and appending `p` zero-padding steps preserves the final state and pads outputs
with `p` zeros. -/
def LX_FDN_1_stmt : Prop :=
  ∀ (dk dv c p : ℕ) (S0 : State dk dv) (xs : List (StepIn dk dv)),
    0 < c →
    chunkGDR c S0 xs = recurrentGDR S0 xs ∧
      chunkGDR c S0 (xs ++ List.replicate p (StepIn.zero dk dv)) =
        ((chunkGDR c S0 xs).1, (chunkGDR c S0 xs).2 ++ List.replicate p (fun _ => 0))

theorem LX_FDN_1 : LX_FDN_1_stmt :=
  fun _ _ c p S0 xs hc => ⟨chunkGDR_eq_recurrent c hc S0 xs, chunkGDR_pad_invariant c hc S0 xs p⟩

theorem LX_FDN_1_nonvacuous :
    ∃ (dk dv c _p : ℕ) (_ : State dk dv) (_ : List (StepIn dk dv)), 0 < c :=
  ⟨1, 1, 64, 0, fun _ _ => 0, [], by omega⟩

/-! ## LX-GG-DC-32: `OnlineDCTracker` batch-mean exactness and lock immutability -/

/-- Exact arithmetic mean of a list of rationals (`0` on the empty list). -/
def batchMean (b : List ℚ) : ℚ :=
  b.sum / (b.length : ℚ)

/-- One online batch-mean update `(μ, c) ↦ (μ(1 - α) + mean(b) α, c + |b|)` with `α = |b|/(c+|b|)`
(`gguf/engine.py:215-221`). -/
def dcUpdate (st : ℚ × ℕ) (batch : List ℚ) : ℚ × ℕ :=
  if batch.isEmpty then st
  else
    let m := batch.length
    let tot := st.2 + m
    let α : ℚ := (m : ℚ) / (tot : ℚ)
    (st.1 * (1 - α) + batchMean batch * α, tot)

private theorem dcUpdate_step_inv (st : ℚ × ℕ) (seen batch : List ℚ)
    (hlen : st.2 = seen.length)
    (h0 : seen = [] → st.1 = 0)
    (hsum : st.1 * (st.2 : ℚ) = seen.sum) :
    let st' := dcUpdate st batch
    st'.2 = (seen ++ batch).length ∧
      (seen ++ batch = [] → st'.1 = 0) ∧
      st'.1 * (st'.2 : ℚ) = (seen ++ batch).sum := by
  unfold dcUpdate
  cases batch with
  | nil =>
    simp only [List.isEmpty_nil, ↓reduceIte, List.append_nil]
    exact ⟨hlen, h0, hsum⟩
  | cons x rest =>
    simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, List.length_append,
      List.sum_append, Nat.cast_add]
    set m := (x :: rest).length
    have hm_pos : (0 : ℚ) < (m : ℚ) := by
      dsimp only [m]; simp only [List.length_cons, Nat.cast_add, Nat.cast_one]; positivity
    have htot_pos : (0 : ℚ) < (st.2 : ℚ) + (m : ℚ) := by
      have hc0 : (0 : ℚ) ≤ (st.2 : ℚ) := Nat.cast_nonneg st.2
      linarith
    have hm_ne : (m : ℚ) ≠ 0 := hm_pos.ne'
    have htot_ne : (st.2 : ℚ) + (m : ℚ) ≠ 0 := htot_pos.ne'
    refine ⟨by omega, fun hz => by simp at hz, ?_⟩
    unfold batchMean
    change (st.1 * (1 - (m : ℚ) / ((st.2 : ℚ) + (m : ℚ))) +
        ((x :: rest).sum / (m : ℚ)) * ((m : ℚ) / ((st.2 : ℚ) + (m : ℚ)))) *
        ((st.2 : ℚ) + (m : ℚ)) = seen.sum + (x :: rest).sum
    have halg :
        (st.1 * (1 - (m : ℚ) / ((st.2 : ℚ) + (m : ℚ))) +
          ((x :: rest).sum / (m : ℚ)) * ((m : ℚ) / ((st.2 : ℚ) + (m : ℚ)))) *
          ((st.2 : ℚ) + (m : ℚ)) =
        st.1 * (st.2 : ℚ) + (x :: rest).sum := by
      field_simp
      ring
    rw [halg, hsum]

private theorem dcUpdate_foldl_inv (bs : List (List ℚ)) (st : ℚ × ℕ) (seen : List ℚ)
    (hlen : st.2 = seen.length)
    (h0 : seen = [] → st.1 = 0)
    (hsum : st.1 * (st.2 : ℚ) = seen.sum) :
    let res := bs.foldl dcUpdate st
    res.2 = (seen ++ bs.flatten).length ∧
      (seen ++ bs.flatten = [] → res.1 = 0) ∧
      res.1 * (res.2 : ℚ) = (seen ++ bs.flatten).sum := by
  induction bs generalizing st seen with
  | nil => simpa using ⟨hlen, h0, hsum⟩
  | cons b rest ih =>
    simp only [List.foldl_cons, List.flatten_cons, ← List.append_assoc]
    obtain ⟨h1, h2, h3⟩ := dcUpdate_step_inv st seen b hlen h0 hsum
    exact ih (dcUpdate st b) (seen ++ b) h1 h2 h3

/-- Folding `dcUpdate` over any sequence of batches equals the bulk arithmetic mean of `bs.flatten`. -/
theorem dcUpdate_fold_eq_mean (bs : List (List ℚ)) :
    (bs.foldl dcUpdate (0, 0)).1 = batchMean bs.flatten ∧
      (bs.foldl dcUpdate (0, 0)).2 = bs.flatten.length := by
  have h := dcUpdate_foldl_inv bs (0, 0) [] rfl (fun _ => rfl) (by simp)
  simp only [List.nil_append] at h
  obtain ⟨hlen, h0, hsum⟩ := h
  refine ⟨?_, hlen⟩
  unfold batchMean
  by_cases hz : bs.flatten = []
  · rw [h0 hz, hz]
    simp
  · have hne : (bs.flatten.length : ℚ) ≠ 0 :=
      Nat.cast_ne_zero.mpr (fun hl => hz (List.eq_nil_of_length_eq_zero hl))
    rw [hlen] at hsum
    exact (eq_div_iff hne).mpr hsum

/-- Full state of `OnlineDCTracker` (`gguf/engine.py:169-224`) for one coordinate over `ℚ`. -/
structure OnlineDCTracker where
  count : ℕ
  totalSeen : ℕ
  skipBos : ℕ
  burnIn : ℕ
  locked : Bool
  mu : ℚ
  deriving DecidableEq, Repr

/-- `OnlineDCTracker.observe` (`gguf/engine.py:195-224`) for a 1D chunk. -/
def OnlineDCTracker.observe (tr : OnlineDCTracker) (batch : List ℚ) : OnlineDCTracker :=
  if tr.locked || batch.isEmpty then
    { tr with totalSeen := tr.totalSeen + batch.length }
  else
    let start := if tr.totalSeen < tr.skipBos then min batch.length (tr.skipBos - tr.totalSeen) else 0
    let totalSeen' := tr.totalSeen + batch.length
    let kept := batch.drop start
    if kept.isEmpty then
      { tr with totalSeen := totalSeen' }
    else
      let upd := dcUpdate (tr.mu, tr.count) kept
      { tr with
        mu := upd.1
        count := upd.2
        totalSeen := totalSeen'
        locked := decide (tr.burnIn ≤ upd.2) }

theorem OnlineDCTracker.observe_locked_const (tr : OnlineDCTracker) (batch : List ℚ)
    (h : tr.locked = true) :
    (tr.observe batch).mu = tr.mu ∧
      (tr.observe batch).count = tr.count ∧
      (tr.observe batch).locked = true := by
  simp [OnlineDCTracker.observe, h]

/-- LX-GG-DC-32: Over `ℚ`, folding `OnlineDCTracker`'s batch update over any sequence of batches
equals the bulk arithmetic mean of the flattened tokens, and once locked (`locked = true`) the
centroid `mu`, count, and lock flag are immutable (`Δ_DC = 0`). -/
def LX_GG_DC_32_stmt : Prop :=
  ∀ (bs : List (List ℚ)) (tr : OnlineDCTracker) (batch : List ℚ),
    tr.locked = true →
    (bs.foldl dcUpdate (0, 0)).1 = batchMean bs.flatten ∧
      (bs.foldl dcUpdate (0, 0)).2 = bs.flatten.length ∧
      (tr.observe batch).mu = tr.mu ∧
      (tr.observe batch).count = tr.count ∧
      (tr.observe batch).locked = true

theorem LX_GG_DC_32 : LX_GG_DC_32_stmt := by
  intro bs tr batch hlock
  obtain ⟨hmean, hlen⟩ := dcUpdate_fold_eq_mean bs
  obtain ⟨hmu, hc, hl⟩ := OnlineDCTracker.observe_locked_const tr batch hlock
  exact ⟨hmean, hlen, hmu, hc, hl⟩

theorem LX_GG_DC_32_nonvacuous :
    ∃ (_ : List (List ℚ)) (tr : OnlineDCTracker) (_ : List ℚ), tr.locked = true :=
  ⟨[], { count := 2048, totalSeen := 2056, skipBos := 8, burnIn := 2048, locked := true, mu := 0 },
    [], rfl⟩

/-! ## LX-NUM-1: Empirical rounding points and tolerance boundary -/

/-- One documented numeric rounding boundary in Lux's runtime pipeline (`LX-NUM-1`). -/
structure RoundingSite where
  stage : String
  storage : String
  tolClass : Lux.Contract.Tolerance.TolClass
  note : String
  deriving Repr

/-- Empirical inventory of floating-point rounding points in Lux (`LX-NUM-1`), linked to the
tolerance policy in `Lux.Contract.Tolerance` (decision D21: bounds are empirical, not proved in
Lean). -/
def LX_NUM_1_boundary : List RoundingSite := [
  { stage := "leaf k_rel, v; arena k, v, bias",
    storage := "bf16 (CUDA no-grad)",
    tolClass := .t3,
    note := "bias computed in fp32 as ln(m) + tau then rounded once to bf16 (ragged_kv.py:459-487, 540, 585, 870-874)" },
  { stage := "leaf/parent psi, mass m, parent pbar",
    storage := "fp32",
    tolClass := .t2,
    note := "pbar_abs exact for half-integers < 2^23; parent pbar fp32 mean inexact for sums > 2^24 (semigroup_compactor.py:162, 225-228)" },
  { stage := "RoPE angles fl32(fl32(p) * omega_f32)",
    storage := "fp32",
    tolClass := .t4,
    note := "at |p| ~ 1e6 angle error ~ 0.06*omega rad; composed parents differ ~3.2e-4 rel from direct rotation (rope_ops.py:84-89)" },
  { stage := "transcendentals exp/log/cos/sin",
    storage := "fp32/fp64 libm",
    tolClass := .t5,
    note := "measured <= 3 ulp f32, <= 1 ulp f64 across Python/numpy/torch/Lean; T5 cap 4 ulp f32 / 2 ulp f64" },
  { stage := "arena MASK vs exact/packed MASK; descriptors & positions",
    storage := "bf16(-1e9) / -inf / u64 / i64 / f64",
    tolClass := .t0,
    note := "MASK = bf16(-1e9) finite on arena path, -inf on exact/packed paths; descriptors u64 and positions i64 exact" }
]

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "LX-FDN-1", decl := ``LX_FDN_1, stmt? := ``LX_FDN_1_stmt,
    nonvacuous? := ``LX_FDN_1_nonvacuous, status := .proved,
    source := "torch_core/fast_deltanet.py:21-91, 139-153, 226-239",
    note := "Proves chunkGDR equals token-by-token recurrentGDR over R for every chunk size c > 0 (with unit-lower-triangular forward substitution uniqueness), and zero-padding leaves real outputs and final state unchanged." },
  { id := "LX-GG-DC-32", decl := ``LX_GG_DC_32, stmt? := ``LX_GG_DC_32_stmt,
    nonvacuous? := ``LX_GG_DC_32_nonvacuous, status := .proved,
    source := "gguf/engine.py:169-224; retrofit/hf_proxy.py:572-578",
    note := "Proves OnlineDCTracker batch-mean fold equals bulk arithmetic mean over Q and locked centroids are immutable." },
  { id := "LX-NUM-1", decl := ``LX_NUM_1_boundary, status := .recorded,
    source := "torch_core/ragged_kv.py:459-487, 540, 585, 870-874; torch_core/semigroup_compactor.py:162, 225-228; torch_core/rope_ops.py:84-89",
    note := "Empirical rounding-site inventory linked to Lux.Contract.Tolerance classes T0-T6 (decision D21)." }
]

end Lux.Spec.DeltaNet

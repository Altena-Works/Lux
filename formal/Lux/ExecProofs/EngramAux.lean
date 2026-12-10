import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Data.Fintype.Pigeonhole
import Mathlib.Data.Finset.Max
import Lux.Exec.Engram.Hash
import Lux.Exec.Engram.Tokens
import Lux.Exec.Engram.Index
import Lux.ExecProofs.Engram

/-!
# Byte-Engram scoring, audit refutations, and auxiliary passes (`Lux.ExecProofs.EngramAux`)

Covers the 13 remaining `BE-*` obligation rows from `v08_inventory.json` / `v08_map.md`
(complementing `Lux.Exec.Engram.{Hash,Winnow,Tokens,Index}` and `Lux.ExecProofs.Engram`):

- `BE-PACK-1` (`refute`): Python `seal()` does not check `bid < 2^24`, so `bid = 2^24 + 5`
  aliases into the fingerprint bits (`unpack` returns `(5, 5)` instead of `(4, 2^24 + 5)`).
- `BE-TOK-1` (`refute`): prefixing word tokens with `0x01` is not a domain separator; an 8-byte
  raw window `0x01 ‖ lower(tok)` produces the identical `polyHashN` and `fp40`.
- `BE-SCORE-1` (`exec`): IDF-weighted scoring (`idf`, `spec`, `queryWeights`, `engramScore`)
  mirroring `byte_engram.py:231-296` over `ℝ`.
- `BE-SCORE-2` (`prove`): `1 ≤ idf`, `1 ≤ spec`, strict antitonicity in `df`, `0 ≤ score`,
  `0 < score ↔ ∃ f ∈ qFps, b ∈ post f`, monotonicity in `qW`, and non-byte-exactness of `fp40`.
- `BE-HASH-4` (`prove` + `refute`): `toPoly` is injective on byte strings (`shift_injective`) and
  yields the Schwartz–Zippel bound `#{b ∈ ZMod P | H_b(s) = H_b(t)} ≤ w - 1` for a uniformly
  random base; for any fixed base (in particular `BASE`), pigeonhole yields deterministic 8-byte
  collisions.
- `BE-FPR-1` (`refute`): `fprBound` reproduces `theoretical_step_fpr_upper_bound` (and its
  `2.9104e-4` value at `N = 10^7, w = 16, Q = 32, B = 40`), while the deterministic fixed-base
  `fp40` check has colliding 8-byte pairs whose indicator `1` exceeds `fprBound 1 8 1 40`.
- `BE-AUX-2HOP` (`prove`): `expand2HopMerge` satisfies `h1 b ≤ merged b`, `merged b ≤ discount * maxH1`
  on new hop-2 blocks, and `sup merged = sup h1` when `discount ≤ 1`.
- `BE-AUX-SYN` (`prove` + `refute`): single-term `synRaw [v] = 0` and `sup synOut = synergyWeight * maxEx`;
  refutes the docstring claim that adding synergy cannot outrank a `0.35 * M` 2-hop block.
- `BE-AUX-RESCUE` (`exec`): `rescueScores` mirroring `query_uncovered_term_rescue` (`byte_engram.py:416-521`),
  plus `rescue_le` (`rescued b ≤ 0.72 * rankScore3`).
- `BE-AUX-FREQ` (`exec`): `freqScore` mirroring `prompt_frequency_boost_scores` (`byte_engram.py:523-539`),
  plus `freqScore_nonneg`.
- `BE-AUX-MCQ` (`refute`): `parseMcqOptions` mirroring `parse_mcq_options` (`byte_engram.py:638-667`)
  misclassifies `"Who met A. Lincoln, B. Franklin and C. Darwin?"` as a 3-option MCQ.
-/

namespace Lux.ExecProofs.EngramAux

open Lux.Contract.Divergence (python)
open Lux.Exec.Engram.Hash (P BASE P_pos polyHashN polyHashN_lt fp40 fp40_lt packRaw pack unpack)
open Lux.Exec.Engram.Tokens (wordTokens codeIdents isEntity lowerBytes isStop isSpace)
open Lux.Exec.Engram.Index (Config)
open Lux.ExecProofs.Engram (P_prime hashP polyHashZ polyHashN_eq polyHashZ_val)

/-! ## 1. `BE-PACK-1` (refute): Python `seal()` aliases `bid ≥ 2^24` into `fp40` -/

/-- The claim that Python's unchecked `seal()` packing round-trips every `(fp, bid)` with
`fp < 2^40` that succeeds under `pack python`. -/
def BE_PACK_1_refute_stmt : Prop :=
  ∀ (fp bid : Nat) (v : UInt64),
    fp < 2 ^ 40 → pack python fp bid = some v → unpack v = (fp, bid)

theorem BE_PACK_1_refute : ¬ BE_PACK_1_refute_stmt := by
  intro h
  have h1 : unpack (packRaw 4 (2 ^ 24 + 5)) = (4, 2 ^ 24 + 5) :=
    h 4 (2 ^ 24 + 5) (packRaw 4 (2 ^ 24 + 5)) (by decide) (by decide)
  have h2 : unpack (packRaw 4 (2 ^ 24 + 5)) = (5, 5) := by decide
  rw [h2] at h1
  exact absurd h1 (by decide)

/-! ## 2. `BE-TOK-1` (refute): `0x01` prefix is not a domain separator -/

/-- The claim that prefixing a word token with `0x01` separates its hash from all 8-byte raw
windows. -/
def BE_TOK_1_refute_stmt : Prop :=
  ∀ (win tok : List UInt8),
    win.length = 8 →
    (0, tok) ∈ wordTokens tok →
    isStop (lowerBytes tok) = false →
    polyHashN win ≠ polyHashN (1 :: lowerBytes tok)

theorem BE_TOK_1_refute : ¬ BE_TOK_1_refute_stmt := by
  intro h
  let tok : List UInt8 := "abcdefg".toUTF8.toList
  have hlen : (1 :: tok).length = 8 := by decide +kernel
  have htok : (0, tok) ∈ wordTokens tok := by decide +kernel
  have hstop : isStop (lowerBytes tok) = false := by decide +kernel
  have hlow : lowerBytes tok = tok := by decide +kernel
  have hneq := h (1 :: tok) tok hlen htok hstop
  rw [hlow] at hneq
  exact hneq rfl

/-! ## 3. `BE-SCORE-1` (exec) & `BE-SCORE-2` (prove): IDF-weighted scoring -/

/-- `idf(N, df) = ln((N + 1) / (df + 1)) + 1` (`byte_engram.py:282`). -/
noncomputable def idf (N df : ℝ) : ℝ := Real.log ((N + 1) / (df + 1)) + 1

/-- Specificity multiplier: `idf^2` when `q_w ≥ 2`, else `idf` (`byte_engram.py:286`). -/
noncomputable def spec (N df qw : ℝ) : ℝ :=
  if 2 ≤ qw then (idf N df) ^ 2 else idf N df

/-- Max-merge a list of `(fp40, weight)` pairs into a weight function `ℕ → ℝ`
(`byte_engram.py:255-270`). -/
def maxMergeWeights (ws : List (Nat × ℝ)) (fp : Nat) : ℝ :=
  ws.foldl (fun acc p => if p.1 = fp then max acc p.2 else acc) 0

/-- All `(fp40, weight)` query pairs from rolling windows (unwinnowed, `0.25`), standalone word
tokens (`4.0` entity / `2.5` normal), and trailing-512B code identifiers (`4.0`). -/
def queryWeightPairs (cfg : Config) (raw : List UInt8) : List (Nat × ℝ) :=
  let winPairs := (cfg.windowSizes.flatMap fun w =>
    (Lux.Exec.Engram.Hash.rolling w raw).map fp40).map (·, (0.25 : ℝ))
  let wordPairs := (wordTokens raw).filterMap fun (start, tok) =>
    let l := lowerBytes tok
    if isStop l then none
    else some (fp40 (polyHashN (1 :: l)), if isEntity raw start tok then (4.0 : ℝ) else 2.5)
  let identPairs := (codeIdents raw 512).map fun id => (fp40 (polyHashN id), (4.0 : ℝ))
  winPairs ++ wordPairs ++ identPairs

/-- Canonical query weight per `fp40` (max-merged across all query channels). -/
def queryWeight (cfg : Config) (raw : List UInt8) (fp : Nat) : ℝ :=
  maxMergeWeights (queryWeightPairs cfg raw) fp

/-- IDF-weighted score of block `b` over a finite set `qFps` of queried fingerprints
(`byte_engram.py:274-291`). -/
noncomputable def engramScore (N : ℕ) (post defPost : ℕ → Finset ℕ) (qFps : Finset ℕ)
    (qW : ℕ → ℝ) (b : ℕ) : ℝ :=
  ∑ f ∈ qFps,
    if b ∈ post f then
      spec (N : ℝ) ((post f).card : ℝ) (qW f) * qW f * (if b ∈ defPost f then 2 else 1)
    else 0

theorem idf_ge_one {N df : ℝ} (hdf : 0 ≤ df) (hle : df ≤ N) : 1 ≤ idf N df := by
  unfold idf
  have hpos : (0 : ℝ) < df + 1 := by linarith
  have h1 : (1 : ℝ) ≤ (N + 1) / (df + 1) := by
    rw [one_le_div hpos]; linarith
  linarith [Real.log_nonneg h1]

theorem spec_ge_one {N df qw : ℝ} (hdf : 0 ≤ df) (hle : df ≤ N) : 1 ≤ spec N df qw := by
  have hi : 1 ≤ idf N df := idf_ge_one hdf hle
  unfold spec
  split_ifs
  · nlinarith
  · exact hi

theorem idf_strictAnti {N df₁ df₂ : ℝ} (hN : 0 ≤ N) (h1 : 0 ≤ df₁) (hlt : df₁ < df₂) :
    idf N df₂ < idf N df₁ := by
  unfold idf
  have hd1 : 0 < df₁ + 1 := by linarith
  have hd2 : 0 < df₂ + 1 := by linarith
  have hnum : 0 < N + 1 := by linarith
  have hfrac : (N + 1) / (df₂ + 1) < (N + 1) / (df₁ + 1) :=
    div_lt_div_of_pos_left hnum hd1 (by linarith)
  have hlog := Real.log_lt_log (div_pos hnum hd2) hfrac
  linarith

theorem spec_strictAnti {N df₁ df₂ qw : ℝ} (h1 : 0 ≤ df₁) (hlt : df₁ < df₂) (hle : df₂ ≤ N) :
    spec N df₂ qw < spec N df₁ qw := by
  have hN : 0 ≤ N := by linarith
  have hi := idf_strictAnti hN h1 hlt
  have hge2 : 1 ≤ idf N df₂ := idf_ge_one (by linarith) hle
  unfold spec
  split_ifs
  · nlinarith
  · exact hi

theorem score_nonneg (N : ℕ) (post defPost : ℕ → Finset ℕ) (qFps : Finset ℕ) (qW : ℕ → ℝ)
    (b : ℕ) (hqw : ∀ f ∈ qFps, 0 ≤ qW f) (hdf : ∀ f ∈ qFps, (post f).card ≤ N) :
    0 ≤ engramScore N post defPost qFps qW b := by
  unfold engramScore
  apply Finset.sum_nonneg
  intro f hf
  split_ifs
  · have hsp : 1 ≤ spec (N : ℝ) ((post f).card : ℝ) (qW f) :=
      spec_ge_one (Nat.cast_nonneg _) (Nat.cast_le.mpr (hdf f hf))
    have hq : 0 ≤ qW f := hqw f hf
    nlinarith
  · have hsp : 1 ≤ spec (N : ℝ) ((post f).card : ℝ) (qW f) :=
      spec_ge_one (Nat.cast_nonneg _) (Nat.cast_le.mpr (hdf f hf))
    have hq : 0 ≤ qW f := hqw f hf
    nlinarith
  · exact le_refl 0

theorem score_pos_iff (N : ℕ) (post defPost : ℕ → Finset ℕ) (qFps : Finset ℕ) (qW : ℕ → ℝ)
    (b : ℕ) (hqw : ∀ f ∈ qFps, 0 < qW f) (hdf : ∀ f ∈ qFps, (post f).card ≤ N) :
    0 < engramScore N post defPost qFps qW b ↔ ∃ f ∈ qFps, b ∈ post f := by
  constructor
  · intro hpos
    by_contra hnone
    push Not at hnone
    have hzero : engramScore N post defPost qFps qW b = 0 := by
      unfold engramScore
      apply Finset.sum_eq_zero
      intro f hf
      simp [hnone f hf]
    linarith
  · rintro ⟨f₀, hf₀, hb₀⟩
    unfold engramScore
    have hterm_pos :
        0 < (if b ∈ post f₀ then
              spec (N : ℝ) ((post f₀).card : ℝ) (qW f₀) * qW f₀ * (if b ∈ defPost f₀ then 2 else 1)
            else 0) := by
      rw [ite_eq_left hb₀]
      have hsp : 1 ≤ spec (N : ℝ) ((post f₀).card : ℝ) (qW f₀) :=
        spec_ge_one (Nat.cast_nonneg _) (Nat.cast_le.mpr (hdf f₀ hf₀))
      have hq : 0 < qW f₀ := hqw f₀ hf₀
      split_ifs <;> nlinarith
    have hnonneg : ∀ f ∈ qFps,
        0 ≤ (if b ∈ post f then
              spec (N : ℝ) ((post f).card : ℝ) (qW f) * qW f * (if b ∈ defPost f then 2 else 1)
            else 0) := by
      intro f hf
      split_ifs
      · have hsp : 1 ≤ spec (N : ℝ) ((post f).card : ℝ) (qW f) :=
          spec_ge_one (Nat.cast_nonneg _) (Nat.cast_le.mpr (hdf f hf))
        have hq : 0 < qW f := hqw f hf
        nlinarith
      · have hsp : 1 ≤ spec (N : ℝ) ((post f).card : ℝ) (qW f) :=
          spec_ge_one (Nat.cast_nonneg _) (Nat.cast_le.mpr (hdf f hf))
        have hq : 0 < qW f := hqw f hf
        nlinarith
      · exact le_refl 0
    exact lt_of_lt_of_le hterm_pos (Finset.single_le_sum hnonneg hf₀)

theorem score_mono_qw (N : ℕ) (post defPost : ℕ → Finset ℕ) (qFps : Finset ℕ)
    (qW₁ qW₂ : ℕ → ℝ) (b : ℕ)
    (hqw : ∀ f ∈ qFps, 0 ≤ qW₁ f ∧ qW₁ f ≤ qW₂ f)
    (hdf : ∀ f ∈ qFps, (post f).card ≤ N) :
    engramScore N post defPost qFps qW₁ b ≤ engramScore N post defPost qFps qW₂ b := by
  unfold engramScore
  apply Finset.sum_le_sum
  intro f hf
  by_cases hb : b ∈ post f
  · rw [ite_eq_left hb, ite_eq_left hb]
    have hi : 1 ≤ idf (N : ℝ) ((post f).card : ℝ) :=
      idf_ge_one (Nat.cast_nonneg _) (Nat.cast_le.mpr (hdf f hf))
    have ⟨hq1, hq12⟩ := hqw f hf
    have hsp_le : spec (N : ℝ) ((post f).card : ℝ) (qW₁ f) ≤
        spec (N : ℝ) ((post f).card : ℝ) (qW₂ f) := by
      unfold spec
      split_ifs with h1 h2 h2
      · exact le_refl _
      · linarith
      · nlinarith
      · exact le_refl _
    have hsp1 : 0 ≤ spec (N : ℝ) ((post f).card : ℝ) (qW₁ f) := by
      have := spec_ge_one (qw := qW₁ f) (Nat.cast_nonneg _) (Nat.cast_le.mpr (hdf f hf))
      linarith
    have hmul : spec (N : ℝ) ((post f).card : ℝ) (qW₁ f) * qW₁ f ≤
        spec (N : ℝ) ((post f).card : ℝ) (qW₂ f) * qW₂ f :=
      mul_le_mul hsp_le hq12 hq1 (le_trans hsp1 hsp_le)
    split_ifs <;> linarith
  · rw [ite_eq_right hb, ite_eq_right hb]

/-- Distinct 61-bit hashes can share the same 40-bit fingerprint, so `fp40` matching is not
byte-exact. -/
theorem fp40_not_inj : ∃ h₁ h₂ : ℕ, h₁ < P ∧ h₂ < P ∧ h₁ ≠ h₂ ∧ fp40 h₁ = fp40 h₂ :=
  ⟨0, 2 ^ 40 + 2 ^ 19, by decide, by decide, by decide, by decide⟩

def BE_SCORE_2_stmt : Prop :=
  (∀ N df : ℝ, 0 ≤ df → df ≤ N → 1 ≤ idf N df) ∧
  (∀ N df qw : ℝ, 0 ≤ df → df ≤ N → 1 ≤ spec N df qw) ∧
  (∀ N df₁ df₂ : ℝ, 0 ≤ N → 0 ≤ df₁ → df₁ < df₂ → idf N df₂ < idf N df₁) ∧
  (∀ (N : ℕ) (post defPost : ℕ → Finset ℕ) (qFps : Finset ℕ) (qW : ℕ → ℝ) (b : ℕ),
    (∀ f ∈ qFps, 0 < qW f) → (∀ f ∈ qFps, (post f).card ≤ N) →
    (0 ≤ engramScore N post defPost qFps qW b ∧
      (0 < engramScore N post defPost qFps qW b ↔ ∃ f ∈ qFps, b ∈ post f))) ∧
  (∀ (N : ℕ) (post defPost : ℕ → Finset ℕ) (qFps : Finset ℕ) (qW₁ qW₂ : ℕ → ℝ) (b : ℕ),
    (∀ f ∈ qFps, 0 ≤ qW₁ f ∧ qW₁ f ≤ qW₂ f) → (∀ f ∈ qFps, (post f).card ≤ N) →
    engramScore N post defPost qFps qW₁ b ≤ engramScore N post defPost qFps qW₂ b) ∧
  (∃ h₁ h₂ : ℕ, h₁ < P ∧ h₂ < P ∧ h₁ ≠ h₂ ∧ fp40 h₁ = fp40 h₂)

theorem BE_SCORE_2 : BE_SCORE_2_stmt :=
  ⟨fun _ _ hdf hle => idf_ge_one hdf hle,
   fun _ _ _ hdf hle => spec_ge_one hdf hle,
   fun _ _ _ hN h1 hlt => idf_strictAnti hN h1 hlt,
   fun N post defPost qFps qW b hqw hdf =>
     ⟨score_nonneg N post defPost qFps qW b (fun f hf => le_of_lt (hqw f hf)) hdf,
      score_pos_iff N post defPost qFps qW b hqw hdf⟩,
   score_mono_qw,
   fp40_not_inj⟩

/-! ## 4. `BE-HASH-4` (prove + refute): Schwartz–Zippel for random base, collisions for fixed base -/

/-- `poly_hash_utf8` with an arbitrary base `b : ZMod P`. -/
def polyHashB (b : ZMod P) (s : List UInt8) : ZMod P :=
  hashP b (fun x => ((x.toNat + 1 : ℕ) : ZMod P)) s

/-- The univariate polynomial `f_s(X) = ∑ (s_i + 1) · X^(|s| - 1 - i) ∈ (ZMod P)[X]`. -/
noncomputable def toPoly (s : List UInt8) : Polynomial (ZMod P) :=
  s.foldl (fun acc x => acc * Polynomial.X + Polynomial.C ((x.toNat + 1 : ℕ) : ZMod P)) 0

theorem toPoly_nil : toPoly [] = 0 := rfl

theorem toPoly_append_singleton (s : List UInt8) (x : UInt8) :
    toPoly (s ++ [x]) = toPoly s * Polynomial.X + Polynomial.C ((x.toNat + 1 : ℕ) : ZMod P) := by
  simp [toPoly]

theorem eval_toPoly (b : ZMod P) (s : List UInt8) : (toPoly s).eval b = polyHashB b s := by
  induction s using List.reverseRecOn with
  | nil => simp [toPoly, polyHashB, hashP]
  | append_singleton s x ih =>
    rw [toPoly_append_singleton, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X,
      Polynomial.eval_C, ih]
    simp [polyHashB, hashP]

theorem byte_shift_ne_zero (x : UInt8) : (((x.toNat + 1 : ℕ) : ZMod P)) ≠ 0 := by
  intro h
  have h1 : (x.toNat + 1) % P = 0 := by
    have hval := congrArg ZMod.val h
    simp only [ZMod.val_natCast, ZMod.val_zero] at hval
    exact hval
  have hlt : x.toNat + 1 < P := by
    have : x.toNat < 256 := x.toNat_lt
    have : P = 2 ^ 61 - 1 := rfl
    omega
  rw [Nat.mod_eq_of_lt hlt] at h1
  omega

theorem byte_shift_inj {x y : UInt8}
    (h : ((x.toNat + 1 : ℕ) : ZMod P) = ((y.toNat + 1 : ℕ) : ZMod P)) : x = y := by
  have hval := congrArg ZMod.val h
  simp only [ZMod.val_natCast] at hval
  have hx : x.toNat + 1 < P := by
    have := x.toNat_lt; have : P = 2 ^ 61 - 1 := rfl; omega
  have hy : y.toNat + 1 < P := by
    have := y.toNat_lt; have : P = 2 ^ 61 - 1 := rfl; omega
  rw [Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy] at hval
  exact UInt8.toNat_inj.mp (by omega)

/-- The non-zero byte shift `s_i + 1 ∈ [1, 256]` makes `toPoly` injective (no leading-`0x00`
collisions). -/
theorem shift_injective {s t : List UInt8} (h : toPoly s = toPoly t) : s = t := by
  induction s using List.reverseRecOn generalizing t with
  | nil =>
    cases t using List.reverseRecOn with
    | nil => rfl
    | append_singleton t' y =>
      have hc := congrArg (fun p => p.coeff 0) h
      simp only [toPoly_nil, toPoly_append_singleton, Polynomial.coeff_zero, Polynomial.coeff_add,
        Polynomial.coeff_mul_X_zero, zero_add, Polynomial.coeff_C_zero] at hc
      exact absurd hc.symm (byte_shift_ne_zero y)
  | append_singleton s' x ih =>
    cases t using List.reverseRecOn with
    | nil =>
      have hc := congrArg (fun p => p.coeff 0) h
      simp only [toPoly_nil, toPoly_append_singleton, Polynomial.coeff_zero, Polynomial.coeff_add,
        Polynomial.coeff_mul_X_zero, zero_add, Polynomial.coeff_C_zero] at hc
      exact absurd hc (byte_shift_ne_zero x)
    | append_singleton t' y =>
      have hc0 := congrArg (fun p => p.coeff 0) h
      simp only [toPoly_append_singleton, Polynomial.coeff_add, Polynomial.coeff_mul_X_zero,
        zero_add, Polynomial.coeff_C_zero] at hc0
      have hxy : x = y := byte_shift_inj hc0
      subst hxy
      have hp : toPoly s' = toPoly t' := by
        ext k
        have hck := congrArg (fun p => p.coeff (k + 1)) h
        simp only [toPoly_append_singleton, Polynomial.coeff_add, Polynomial.coeff_mul_X,
          Polynomial.coeff_C_succ, add_zero] at hck
        exact hck
      rw [ih hp]

theorem natDegree_toPoly_le (s : List UInt8) : (toPoly s).natDegree ≤ s.length - 1 := by
  induction s using List.reverseRecOn with
  | nil => simp [toPoly_nil]
  | append_singleton s x ih =>
    rw [toPoly_append_singleton, List.length_append, List.length_singleton]
    cases s with
    | nil =>
      simp [toPoly_nil]
    | cons a s' =>
      have h1 : (toPoly (a :: s') * Polynomial.X + Polynomial.C ((x.toNat + 1 : ℕ) : ZMod P)).natDegree
          ≤ max (toPoly (a :: s') * Polynomial.X).natDegree
              (Polynomial.C ((x.toNat + 1 : ℕ) : ZMod P)).natDegree :=
        Polynomial.natDegree_add_le _ _
      have h2 : (toPoly (a :: s') * Polynomial.X).natDegree ≤ (toPoly (a :: s')).natDegree + 1 :=
        (Polynomial.natDegree_mul_le).trans (by simp)
      simp only [Polynomial.natDegree_C, Nat.max_zero] at h1
      simp only [List.length_cons] at ih ⊢
      omega

/-- Univariate Schwartz–Zippel bound: distinct byte strings of length `≤ w` collide on at most
`w - 1` bases in `ZMod P`. -/
theorem sz_collision {s t : List UInt8} {w : ℕ}
    (hst : s ≠ t) (hs : s.length ≤ w) (ht : t.length ≤ w) :
    (Finset.univ.filter fun b : ZMod P => polyHashB b s = polyHashB b t).card ≤ w - 1 := by
  let p : Polynomial (ZMod P) := toPoly s - toPoly t
  have hp0 : p ≠ 0 := sub_ne_zero.mpr fun h => hst (shift_injective h)
  have hdeg : p.natDegree ≤ w - 1 := by
    refine (Polynomial.natDegree_sub_le _ _).trans ?_
    exact max_le ((natDegree_toPoly_le s).trans (by omega))
      ((natDegree_toPoly_le t).trans (by omega))
  have hsub : (Finset.univ.filter fun b : ZMod P => polyHashB b s = polyHashB b t).val ⊆ p.roots := by
    intro b hb
    simp only [Finset.mem_val, Finset.mem_filter, Finset.mem_univ, true_and] at hb
    rw [Polynomial.mem_roots hp0, Polynomial.IsRoot.def, Polynomial.eval_sub,
      eval_toPoly, eval_toPoly, hb, sub_self]
  exact (Polynomial.card_le_degree_of_subset_roots hsub).trans hdeg

/-- For any fixed base `b : ZMod P`, pigeonhole yields distinct 8-byte strings with equal hash. -/
theorem fixed_base_collision (b : ZMod P) :
    ∃ s t : List UInt8, s.length = 8 ∧ t.length = 8 ∧ s ≠ t ∧ polyHashB b s = polyHashB b t := by
  let toBytes : (Fin 8 → Fin 256) → List UInt8 :=
    fun v => (List.ofFn v).map fun i => UInt8.ofNat i.val
  let f : (Fin 8 → Fin 256) → ZMod P := fun v => polyHashB b (toBytes v)
  have hcard : Fintype.card (ZMod P) < Fintype.card (Fin 8 → Fin 256) := by
    rw [ZMod.card, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin]
    have hP : P = 2 ^ 61 - 1 := rfl
    rw [hP]
    norm_num
  obtain ⟨u, v, huv, hfv⟩ := Fintype.exists_ne_map_eq_of_card_lt f hcard
  refine ⟨toBytes u, toBytes v, by simp [toBytes], by simp [toBytes], fun heq => huv ?_, hfv⟩
  funext i
  have hget := congrArg (fun l => l[i.val]?) heq
  simp only [toBytes, List.getElem?_map, List.getElem?_ofFn, i.isLt, ↓reduceDIte,
    Option.map_some, Option.some.injEq] at hget
  have hnat := congrArg UInt8.toNat hget
  simp only [UInt8.toNat_ofNat', Nat.mod_eq_of_lt (u i).isLt, Nat.mod_eq_of_lt (v i).isLt] at hnat
  exact Fin.ext hnat

def BE_HASH_4_stmt : Prop :=
  (∀ s t : List UInt8, toPoly s = toPoly t → s = t) ∧
  ∀ (s t : List UInt8) (w : ℕ), s ≠ t → s.length ≤ w → t.length ≤ w →
    (Finset.univ.filter fun b : ZMod P => polyHashB b s = polyHashB b t).card ≤ w - 1

theorem BE_HASH_4 : BE_HASH_4_stmt :=
  ⟨fun _ _ h => shift_injective h, fun _ _ _ hst hs ht => sz_collision hst hs ht⟩

/-- Refuted fixed-base claim: that the fixed constant `BASE` avoids collisions on 8-byte windows. -/
def BE_HASH_4_refute_stmt : Prop :=
  ∀ s t : List UInt8, s.length = 8 → t.length = 8 → s ≠ t → polyHashN s ≠ polyHashN t

theorem BE_HASH_4_refute : ¬ BE_HASH_4_refute_stmt := by
  intro h
  obtain ⟨s, t, hs, ht, hne, heq⟩ := fixed_base_collision (BASE : ZMod P)
  have hns : polyHashN s = polyHashN t := by
    rw [← polyHashZ_val s, ← polyHashZ_val t]
    exact congrArg ZMod.val heq
  exact h s t hs ht hne hns

/-! ## 5. `BE-FPR-1` (refute): union-bound formula vs deterministic fixed-base `fp40` -/

/-- `theoretical_step_fpr_upper_bound(N, w, Q, B)` (`byte_engram.py:787-796`). -/
noncomputable def fprBound (N w Q B : ℕ) : ℝ :=
  min 1 ((Q : ℝ) * (N : ℝ) * (((w - 1 : ℕ) : ℝ) / (P : ℝ) + (2 : ℝ) ^ (-(B : ℤ))))

/-- Docstring arithmetic check: `fprBound (10^7) 16 32 40 ≈ 2.9104e-4`. -/
theorem fprBound_docstring_val :
    (291 : ℝ) / 1000000 < fprBound (10 ^ 7) 16 32 40 ∧
      fprBound (10 ^ 7) 16 32 40 < (292 : ℝ) / 1000000 := by
  unfold fprBound
  have hP : (P : ℝ) = (2305843009213693951 : ℝ) := by norm_num [P]
  rw [hP]
  constructor
  · apply lt_min (by norm_num)
    norm_num
  · exact min_lt_of_right_lt (by norm_num)

theorem fprBound_single_lt_one : fprBound 1 8 1 40 < 1 := by
  unfold fprBound
  have hP : (P : ℝ) = (2305843009213693951 : ℝ) := by norm_num [P]
  rw [hP]
  exact min_lt_of_right_lt (by norm_num)

/-- The claim that the deterministic fixed-base `fp40` check has false-positive indicator at most
`fprBound 1 8 1 40` on all distinct 8-byte windows. -/
def BE_FPR_1_stmt : Prop :=
  ∀ s t : List UInt8, s.length = 8 → t.length = 8 → s ≠ t →
    (if fp40 (polyHashN s) = fp40 (polyHashN t) then (1 : ℝ) else 0) ≤ fprBound 1 8 1 40

theorem BE_FPR_1 : ¬ BE_FPR_1_stmt := by
  intro h
  obtain ⟨s, t, hs, ht, hne, heq⟩ := fixed_base_collision (BASE : ZMod P)
  have hns : polyHashN s = polyHashN t := by
    rw [← polyHashZ_val s, ← polyHashZ_val t]
    exact congrArg ZMod.val heq
  have hle := h s t hs ht hne
  rw [ite_eq_left (congrArg fp40 hns)] at hle
  linarith [fprBound_single_lt_one]

/-! ## 6. `BE-AUX-2HOP` (prove): 2-hop bridge expansion merge invariants -/

/-- `merged[b] = max(h1(b), hop2(b) * (discount * maxH1 / max(1e-6, maxH2)))`
(`byte_engram.py:626-635`). -/
noncomputable def expand2HopMerge (h1 hop2 : ℕ → ℝ) (discount maxH1 maxH2 : ℝ) (b : ℕ) : ℝ :=
  max (h1 b) (hop2 b * ((discount * maxH1) / max (1 / 1000000) maxH2))

theorem merged_ge (h1 hop2 : ℕ → ℝ) (discount maxH1 maxH2 : ℝ) (b : ℕ) :
    h1 b ≤ expand2HopMerge h1 hop2 discount maxH1 maxH2 b :=
  le_max_left _ _

theorem hop2_scaled_le {x discount maxH1 maxH2 : ℝ}
    (hd : 0 ≤ discount) (h1 : 0 ≤ maxH1) (h2 : (1 / 1000000 : ℝ) ≤ maxH2) (hx : x ≤ maxH2) :
    x * ((discount * maxH1) / max (1 / 1000000) maxH2) ≤ discount * maxH1 := by
  rw [max_eq_right h2]
  have hpos : 0 < maxH2 := lt_of_lt_of_le (by norm_num) h2
  have hmul : x * (discount * maxH1) ≤ maxH2 * (discount * maxH1) :=
    mul_le_mul_of_nonneg_right hx (mul_nonneg hd h1)
  calc x * ((discount * maxH1) / maxH2)
      = (x * (discount * maxH1)) / maxH2 := by ring
    _ ≤ (maxH2 * (discount * maxH1)) / maxH2 := div_le_div_of_nonneg_right hmul hpos.le
    _ = discount * maxH1 := mul_div_cancel_left₀ _ hpos.ne'

theorem hop2_le {h1 hop2 : ℕ → ℝ} {discount maxH1 maxH2 : ℝ} {b : ℕ}
    (hd : 0 ≤ discount) (h1nn : 0 ≤ maxH1) (h2 : (1 / 1000000 : ℝ) ≤ maxH2)
    (hb : hop2 b ≤ maxH2) (hh1 : h1 b = 0) :
    expand2HopMerge h1 hop2 discount maxH1 maxH2 b ≤ discount * maxH1 := by
  unfold expand2HopMerge
  rw [hh1]
  exact max_le (mul_nonneg hd h1nn) (hop2_scaled_le hd h1nn h2 hb)

theorem max_preserved {S : Finset ℕ} (hS : S.Nonempty) {h1 hop2 : ℕ → ℝ}
    {discount maxH2 : ℝ}
    (hd0 : 0 ≤ discount) (hd1 : discount ≤ 1)
    (h1nn : 0 ≤ S.sup' hS h1) (h2 : (1 / 1000000 : ℝ) ≤ maxH2)
    (hb : ∀ b ∈ S, hop2 b ≤ maxH2) :
    S.sup' hS (expand2HopMerge h1 hop2 discount (S.sup' hS h1) maxH2) = S.sup' hS h1 := by
  apply le_antisymm
  · rw [Finset.sup'_le_iff]
    intro b hbm
    unfold expand2HopMerge
    apply max_le (Finset.le_sup' h1 hbm)
    calc hop2 b * ((discount * S.sup' hS h1) / max (1 / 1000000) maxH2)
        ≤ discount * S.sup' hS h1 := hop2_scaled_le hd0 h1nn h2 (hb b hbm)
      _ ≤ 1 * S.sup' hS h1 := mul_le_mul_of_nonneg_right hd1 h1nn
      _ = S.sup' hS h1 := one_mul _
  · rw [Finset.sup'_le_iff]
    intro b hbm
    exact le_trans (merged_ge h1 hop2 discount (S.sup' hS h1) maxH2 b)
      (Finset.le_sup' (expand2HopMerge h1 hop2 discount (S.sup' hS h1) maxH2) hbm)

def BE_AUX_2HOP_stmt : Prop :=
  (∀ (h1 hop2 : ℕ → ℝ) (discount maxH1 maxH2 : ℝ) (b : ℕ),
    h1 b ≤ expand2HopMerge h1 hop2 discount maxH1 maxH2 b) ∧
  (∀ (h1 hop2 : ℕ → ℝ) (discount maxH1 maxH2 : ℝ) (b : ℕ),
    0 ≤ discount → 0 ≤ maxH1 → (1 / 1000000 : ℝ) ≤ maxH2 → hop2 b ≤ maxH2 → h1 b = 0 →
    expand2HopMerge h1 hop2 discount maxH1 maxH2 b ≤ discount * maxH1) ∧
  (∀ (S : Finset ℕ) (hS : S.Nonempty) (h1 hop2 : ℕ → ℝ) (discount maxH2 : ℝ),
    0 ≤ discount → discount ≤ 1 → 0 ≤ S.sup' hS h1 → (1 / 1000000 : ℝ) ≤ maxH2 →
    (∀ b ∈ S, hop2 b ≤ maxH2) →
    S.sup' hS (expand2HopMerge h1 hop2 discount (S.sup' hS h1) maxH2) = S.sup' hS h1)

theorem BE_AUX_2HOP : BE_AUX_2HOP_stmt :=
  ⟨merged_ge,
   fun _ _ _ _ _ _ hd h1nn h2 hb hh1 => hop2_le hd h1nn h2 hb hh1,
   fun _ hS _ _ _ _ hd0 hd1 h1nn h2 hb => max_preserved hS hd0 hd1 h1nn h2 hb⟩

/-! ## 7. `BE-AUX-SYN` (prove + refute): proximity synergy excess and 2-hop outranking -/

/-- Raw co-occurrence excess `∑ v_t - max_t v_t` (`byte_engram.py:403`). -/
def synRaw (vs : List ℝ) : ℝ := vs.sum - vs.foldl max 0

theorem single_term_zero (v : ℝ) (hv : 0 ≤ v) : synRaw [v] = 0 := by
  simp [synRaw, max_eq_right hv]

/-- Normalized synergy output `raw(nb) * (synergyWeight * maxEx / maxSyn)` (`byte_engram.py:413-414`). -/
noncomputable def synOut (raw : ℕ → ℝ) (synergyWeight maxEx maxSyn : ℝ) (nb : ℕ) : ℝ :=
  raw nb * ((synergyWeight * maxEx) / maxSyn)

theorem syn_max {S : Finset ℕ} (hS : S.Nonempty) {raw : ℕ → ℝ} {synergyWeight maxEx : ℝ}
    (hsyn : 0 < S.sup' hS raw) (hw : 0 ≤ synergyWeight) (hex : 0 ≤ maxEx) :
    S.sup' hS (synOut raw synergyWeight maxEx (S.sup' hS raw)) = synergyWeight * maxEx := by
  set M := S.sup' hS raw with hM
  apply le_antisymm
  · rw [Finset.sup'_le_iff]
    intro b hbm
    unfold synOut
    have hle : raw b ≤ M := Finset.le_sup' raw hbm
    have hmul : raw b * (synergyWeight * maxEx) ≤ M * (synergyWeight * maxEx) :=
      mul_le_mul_of_nonneg_right hle (mul_nonneg hw hex)
    calc raw b * ((synergyWeight * maxEx) / M)
        = (raw b * (synergyWeight * maxEx)) / M := by ring
      _ ≤ (M * (synergyWeight * maxEx)) / M := div_le_div_of_nonneg_right hmul hsyn.le
      _ = synergyWeight * maxEx := mul_div_cancel_left₀ _ hsyn.ne'
  · obtain ⟨b₀, hb₀, hmax⟩ := Finset.exists_mem_eq_sup' hS raw
    have heq : synOut raw synergyWeight maxEx M b₀ = synergyWeight * maxEx := by
      unfold synOut
      rw [← hmax, ← hM]
      field_simp [hsyn.ne']
    rw [← heq]
    exact Finset.le_sup' (synOut raw synergyWeight maxEx M) hb₀

def BE_AUX_SYN_stmt : Prop :=
  (∀ v : ℝ, 0 ≤ v → synRaw [v] = 0) ∧
  (∀ (S : Finset ℕ) (hS : S.Nonempty) (raw : ℕ → ℝ) (synergyWeight maxEx : ℝ),
    0 < S.sup' hS raw → 0 ≤ synergyWeight → 0 ≤ maxEx →
    S.sup' hS (synOut raw synergyWeight maxEx (S.sup' hS raw)) = synergyWeight * maxEx)

theorem BE_AUX_SYN : BE_AUX_SYN_stmt :=
  ⟨single_term_zero, fun _ hS _ _ _ hsyn hw hex => syn_max hS hsyn hw hex⟩

/-- Refuted docstring claim (`byte_engram.py:319-320`): that because `synergy_weight < 0.35`,
adding synergy to an existing block below `0.35 * M` cannot outrank a `0.35 * M` 2-hop block. -/
def BE_AUX_SYN_refute_stmt : Prop :=
  ∀ (M ex_a syn_a : ℝ),
    0 < M → 0 ≤ ex_a → ex_a < (35 / 100 : ℝ) * M →
    0 ≤ syn_a → syn_a ≤ (18 / 100 : ℝ) * M →
    ex_a + syn_a ≤ (35 / 100 : ℝ) * M

theorem BE_AUX_SYN_refute : ¬ BE_AUX_SYN_refute_stmt := by
  intro h
  have := h 1 (20 / 100) (18 / 100) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)
  norm_num at this

/-! ## 8. `BE-AUX-RESCUE` (exec): uncovered-term proximity rescue -/

/-- Proximity score of candidate block `b` to `topCores` (`byte_engram.py:510-515`). -/
noncomputable def rescueProxScore (existing : ℕ → ℝ) (topCores : List ℕ) (sigma : ℝ) (b : ℕ) : ℝ :=
  (topCores.map fun (c : ℕ) =>
    Real.exp (-((Int.natAbs ((b : ℤ) - (c : ℤ)) : ℝ) / max 1 sigma)) * existing c).sum +
    (5 / 100 : ℝ) * existing b

/-- Best block over a sorted candidate list `bids` by strict `>` (ties go to the earliest/smallest
`b`, `byte_engram.py:506-518`). -/
noncomputable def bestRescueBlock (existing : ℕ → ℝ) (topCores : List ℕ) (sigma : ℝ)
    (bids : List ℕ) : Option ℕ :=
  (bids.foldl (fun (acc : Option (ℕ × ℝ)) b =>
    let sc := rescueProxScore existing topCores sigma b
    match acc with
    | none => some (b, sc)
    | some (_, bestSc) => if bestSc < sc then some (b, sc) else acc) none).map Prod.fst

/-- `query_uncovered_term_rescue` score table (`byte_engram.py:501-521`), given the anchor floor
`0.72 * rankScore3`, `topCores`, `sigma`, `maxRescueBlocks`, and the sorted candidate block lists
for each uncovered term in descending term-weight order. -/
noncomputable def rescueScores (existing : ℕ → ℝ) (topCores : List ℕ) (sigma : ℝ)
    (rankScore3 : ℝ) (maxRescueBlocks : ℕ) (uncoveredBids : List (List ℕ)) :
    List (ℕ × ℝ) :=
  let anchorFloor := (72 / 100 : ℝ) * rankScore3
  (uncoveredBids.zipIdx.foldl (fun (acc : List (ℕ × ℝ)) (p : List ℕ × ℕ) =>
    if acc.length ≥ maxRescueBlocks then acc
    else match bestRescueBlock existing topCores sigma p.1 with
      | none => acc
      | some bestB =>
        let val := anchorFloor * ((98 / 100 : ℝ) ^ p.2)
        if acc.any (fun e => e.1 == bestB) then
          acc.map fun e => if e.1 == bestB then (e.1, max e.2 val) else e
        else acc ++ [(bestB, val)]) [])

/-- Every rescued score is at most `0.72 * rankScore3` (when `0 ≤ rankScore3`). -/
theorem rescue_le (existing : ℕ → ℝ) (topCores : List ℕ) (sigma rankScore3 : ℝ)
    (maxRescueBlocks : ℕ) (uncoveredBids : List (List ℕ))
    (hr : 0 ≤ rankScore3) :
    ∀ e ∈ rescueScores existing topCores sigma rankScore3 maxRescueBlocks uncoveredBids,
      e.2 ≤ (72 / 100 : ℝ) * rankScore3 := by
  unfold rescueScores
  set anchorFloor := (72 / 100 : ℝ) * rankScore3
  have ha : 0 ≤ anchorFloor := by positivity
  suffices ∀ (xs : List (List ℕ × ℕ)) (acc : List (ℕ × ℝ)),
      (∀ e ∈ acc, e.2 ≤ anchorFloor) →
      ∀ e ∈ xs.foldl (fun (acc : List (ℕ × ℝ)) (p : List ℕ × ℕ) =>
        if acc.length ≥ maxRescueBlocks then acc
        else match bestRescueBlock existing topCores sigma p.1 with
          | none => acc
          | some bestB =>
            let val := anchorFloor * ((98 / 100 : ℝ) ^ p.2)
            if acc.any (fun e => e.1 == bestB) then
              acc.map fun e => if e.1 == bestB then (e.1, max e.2 val) else e
            else acc ++ [(bestB, val)]) acc,
        e.2 ≤ anchorFloor from
    this uncoveredBids.zipIdx [] (fun _ h => nomatch h)
  intro xs
  induction xs with
  | nil => intro acc hacc; exact hacc
  | cons p xs ih =>
    intro acc hacc
    simp only [List.foldl_cons]
    apply ih
    split_ifs with hcap
    · exact hacc
    · cases bestRescueBlock existing topCores sigma p.1 with
      | none => exact hacc
      | some bestB =>
        dsimp only
        have hpow : (98 / 100 : ℝ) ^ p.2 ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
        have hval : anchorFloor * ((98 / 100 : ℝ) ^ p.2) ≤ anchorFloor := by
          calc anchorFloor * ((98 / 100 : ℝ) ^ p.2) ≤ anchorFloor * 1 :=
                mul_le_mul_of_nonneg_left hpow ha
            _ = anchorFloor := mul_one _
        split_ifs with hany
        · intro e he
          simp only [List.mem_map] at he
          obtain ⟨e', he', rfl⟩ := he
          split_ifs
          · exact max_le (hacc e' he') hval
          · exact hacc e' he'
        · intro e he
          simp only [List.mem_append, List.mem_singleton] at he
          rcases he with he | rfl
          · exact hacc e he
          · exact hval

/-! ## 9. `BE-AUX-FREQ` (exec): prompt-wide frequency boost -/

/-- `max(min_blocks, ceil(N * 0.20))` (`byte_engram.py:531`); `ceil(N / 5) = (N + 4) / 5`. -/
def freqDfHi (N minBlocks : ℕ) : ℕ := max minBlocks ((N + 4) / 5)

/-- `prompt_frequency_boost_scores` (`byte_engram.py:523-539`) at block `b`. -/
noncomputable def freqScore (N minBlocks : ℕ) (dom : Finset ℕ) (post : ℕ → Finset ℕ)
    (b : ℕ) : ℝ :=
  if N < minBlocks then 0
  else ∑ f ∈ dom,
    if b ∈ post f ∧ minBlocks ≤ (post f).card ∧ (post f).card ≤ freqDfHi N minBlocks then
      Real.log (1 + ((post f).card : ℝ))
    else 0

theorem freqScore_nonneg (N minBlocks : ℕ) (dom : Finset ℕ) (post : ℕ → Finset ℕ) (b : ℕ) :
    0 ≤ freqScore N minBlocks dom post b := by
  unfold freqScore
  split_ifs
  · exact le_refl 0
  · apply Finset.sum_nonneg
    intro f _
    split_ifs
    · exact Real.log_nonneg (by linarith [Nat.cast_nonneg (α := ℝ) (post f).card])
    · exact le_refl 0

/-! ## 10. `BE-AUX-MCQ` (refute): `parse_mcq_options` misclassifies non-MCQ initials -/

/-- A matched choice marker `(start, end, letter)` from `parse_mcq_options` (`byte_engram.py:644`). -/
structure McqMatch where
  start : Nat
  stop : Nat
  letter : UInt8
  deriving Repr, DecidableEq

def isChoiceLetter (b : UInt8) : Bool := 65 ≤ b && b ≤ 68  -- 'A'..'D'

/-- Try matching `(?:\(([A-D])\)|([A-D])[\.\)])\s+` at the front of `l`, returning
`(letter, consumedBytes)`. -/
def matchMarker (l : List UInt8) : Option (UInt8 × Nat) :=
  match l with
  | 40 :: c :: 41 :: rest =>  -- '(' c ')'
    if isChoiceLetter c && (rest.head?.map isSpace).getD false then
      let ws := (rest.takeWhile isSpace).length
      some (c, 3 + ws)
    else none
  | c :: sep :: rest =>       -- c '.' or c ')'
    if isChoiceLetter c && (sep == 46 || sep == 41) && (rest.head?.map isSpace).getD false then
      let ws := (rest.takeWhile isSpace).length
      some (c, 2 + ws)
    else none
  | _ => none

/-- Try matching `(?:^|\n|\s)(?:\(([A-D])\)|([A-D])[\.\)])\s+` at position `pos` (`first`: `pos == 0`). -/
def matchMcqAt (first : Bool) (pos : Nat) (l : List UInt8) : Option (McqMatch × List UInt8) :=
  let tryDirect :=
    if first then
      match matchMarker l with
      | some (c, len) => some (⟨pos, pos + len, c⟩, l.drop len)
      | none => none
    else none
  let tryAfterSpace :=
    match l with
    | b :: rest =>
      if isSpace b then
        match matchMarker rest with
        | some (c, len) => some (⟨pos, pos + 1 + len, c⟩, rest.drop len)
        | none => none
      else none
    | [] => none
  tryDirect <|> tryAfterSpace

/-- One `finditer` step on `(first, pos, rest, matchesRev)`. -/
def mcqStep (st : Bool × Nat × List UInt8 × List McqMatch) :
    Bool × Nat × List UInt8 × List McqMatch :=
  let (first, pos, l, acc) := st
  if l.isEmpty then st
  else match matchMcqAt first pos l with
    | some (m, rest) => (false, m.stop, rest, m :: acc)
    | none => (false, pos + 1, l.drop 1, acc)

/-- All non-overlapping matches of `pat.finditer(query_text)` (`byte_engram.py:644-645`). -/
def mcqMatches (raw : List UInt8) : List McqMatch :=
  (Nat.repeat mcqStep (raw.length + 1) (true, 0, raw, [])).2.2.2.reverse

/-- Strip leading and trailing ASCII whitespace. -/
def stripBytes (l : List UInt8) : List UInt8 :=
  ((l.dropWhile isSpace).reverse.dropWhile isSpace).reverse

/-- Greedy in-order subsequence `A, B, C[, D]` (`byte_engram.py:649-656`). -/
def pickABCD (ms : List McqMatch) : List McqMatch :=
  let expected : List UInt8 := [65, 66, 67, 68]
  (ms.foldl (fun (acc : List McqMatch) m =>
    match expected[acc.length]? with
    | some want => if m.letter == want then acc ++ [m] else acc
    | none => acc) [])

/-- Slice `raw[lo:hi]` as a trimmed ASCII byte list. -/
def sliceStrip (raw : List UInt8) (lo hi : Nat) : List UInt8 :=
  stripBytes ((raw.drop lo).take (hi - lo))

/-- `parse_mcq_options(query_text)` (`byte_engram.py:638-667`) over UTF-8 bytes (returning
`(stemBytes, optionBytesList)`). -/
def parseMcqOptions (queryText : String) : Option (List UInt8 × List (List UInt8)) :=
  let raw := queryText.toUTF8.toList
  let ms := mcqMatches raw
  if ms.length < 3 then none
  else
    let chosen := pickABCD ms
    if chosen.length < 3 then none
    else
      let stem := sliceStrip raw 0 (chosen.headD ⟨0, 0, 0⟩).start
      let pairs := chosen.zip ((chosen.drop 1).map (·.start) ++ [raw.length])
      let opts := pairs.filterMap fun (m, endPos) =>
        let opt := sliceStrip raw m.stop endPos
        if opt.isEmpty then none else some opt
      if opts.length ≥ 3 then some (stem, opts) else none

/-- Non-MCQ sentence with initials `A.`, `B.`, `C.` (`v08_inventory.json`, `BE-AUX-MCQ`). -/
def nonMcqSample : String := "Who met A. Lincoln, B. Franklin and C. Darwin?"

theorem tv_parseMcq_counterexample :
    parseMcqOptions nonMcqSample =
      some ("Who met".toUTF8.toList,
        ["Lincoln,".toUTF8.toList, "Franklin and".toUTF8.toList, "Darwin?".toUTF8.toList]) := by
  decide +kernel

/-- The docstring claim (`byte_engram.py:641-642`) that `parse_mcq_options` returns `none` on the
non-MCQ sentence `"Who met A. Lincoln, B. Franklin and C. Darwin?"`. -/
def BE_AUX_MCQ_stmt : Prop := parseMcqOptions nonMcqSample = none

theorem BE_AUX_MCQ : ¬ BE_AUX_MCQ_stmt := by
  unfold BE_AUX_MCQ_stmt
  rw [tv_parseMcq_counterexample]
  decide

/-! ## Registry (all 13 remaining `BE-*` obligation rows) -/

open Lux.Registry in
def registry : List Entry := [
  { id := "BE-PACK-1", role := "refute", decl := ``BE_PACK_1_refute,
    stmt? := ``BE_PACK_1_refute_stmt, status := .refuted,
    source := "core/byte_engram.py:131-141, 215-229",
    note := "Python seal() packs (fp << 24) | bid without checking bid < 2^24: fp = 4, bid = 2^24 + 5 \
      unpacks as (5, 5) instead of (4, 2^24 + 5)." },
  { id := "BE-TOK-1", role := "refute", decl := ``BE_TOK_1_refute,
    stmt? := ``BE_TOK_1_refute_stmt, status := .refuted,
    source := "core/byte_engram.py:22, 198-202, 258-266",
    note := "0x01 prefix is not a domain separator: the 8-byte raw window 0x01 ++ \"abcdefg\" has \
      the exact same polyHashN (and fp40) as the word token \"abcdefg\"." },
  { id := "BE-SCORE-1", decl := ``engramScore, status := .exec,
    source := "core/byte_engram.py:231-296",
    note := "IDF-weighted score over R (idf, spec, queryWeight, engramScore); Finset sum gives \
      order-independent canonical summation (map D4)." },
  { id := "BE-SCORE-2", decl := ``BE_SCORE_2, stmt? := ``BE_SCORE_2_stmt, status := .proved,
    source := "core/byte_engram.py:145, 282-291",
    note := "1 <= idf, 1 <= spec, idf strictly decreasing in df, score >= 0, score > 0 iff some \
      queried fp hits b, score monotone in qW; fp40_not_inj shows matching is 40-bit fp equality, \
      not byte equality." },
  { id := "BE-HASH-4", decl := ``BE_HASH_4, stmt? := ``BE_HASH_4_stmt, status := .proved,
    source := "core/byte_engram.py:4-6, 73",
    note := "shift_injective (non-zero byte shift prevents leading-0x00 collisions) and sz_collision \
      (univariate Schwartz-Zippel via Polynomial.card_le_degree_of_subset_roots: <= w - 1 colliding \
      bases in ZMod P for a uniformly random base)." },
  { id := "BE-HASH-4", role := "refute", decl := ``BE_HASH_4_refute,
    stmt? := ``BE_HASH_4_refute_stmt, status := .refuted,
    source := "core/byte_engram.py:4-6, 73",
    note := "With fixed BASE = 1315423911 there is no random variable; pigeonhole on 256^8 > P \
      yields distinct 8-byte windows with equal polyHashN." },
  { id := "BE-FPR-1", decl := ``BE_FPR_1, stmt? := ``BE_FPR_1_stmt, status := .refuted,
    source := "core/byte_engram.py:7-8, 787-796",
    note := "fprBound reproduces theoretical_step_fpr_upper_bound (fprBound_docstring_val confirms \
      ~2.91e-4 at N=1e7, w=16, Q=32, B=40), but for deterministic fixed-base fp40, colliding 8-byte \
      windows have indicator 1 > fprBound 1 8 1 40." },
  { id := "BE-AUX-2HOP", decl := ``BE_AUX_2HOP, stmt? := ``BE_AUX_2HOP_stmt, status := .proved,
    source := "core/byte_engram.py:541-635",
    note := "expand2HopMerge: h1 b <= merged b, new hop-2 blocks <= discount * maxH1, and \
      sup merged = sup h1 for discount <= 1 (value-sense invariant; hop-2 can still outrank weaker \
      hop-1 blocks)." },
  { id := "BE-AUX-SYN", decl := ``BE_AUX_SYN, stmt? := ``BE_AUX_SYN_stmt, status := .proved,
    source := "core/byte_engram.py:298-414",
    note := "single_term_zero (synRaw [v] = 0 for v >= 0) and syn_max (sup synOut = synergyWeight * \
      maxEx)." },
  { id := "BE-AUX-SYN", role := "refute", decl := ``BE_AUX_SYN_refute,
    stmt? := ``BE_AUX_SYN_refute_stmt, status := .refuted,
    source := "core/byte_engram.py:316-320; torch_core/ragged_kv.py:2178-2183",
    note := "Caller adds synergy to existing score: 0.2*M + 0.18*M = 0.38*M > 0.35*M (and a fortiori \
      at runtime weight 0.24), refuting the claim that synergy cannot outrank a 2-hop block." },
  { id := "BE-AUX-RESCUE", decl := ``rescueScores, status := .exec,
    source := "core/byte_engram.py:416-521",
    note := "query_uncovered_term_rescue over R (rescueProxScore, bestRescueBlock, rescueScores), \
      plus rescue_le showing every rescued score is <= 0.72 * rankScore3." },
  { id := "BE-AUX-FREQ", decl := ``freqScore, status := .exec,
    source := "core/byte_engram.py:523-539",
    note := "prompt_frequency_boost_scores over R with freqDfHi N m = max m ((N + 4) / 5) and \
      freqScore_nonneg." },
  { id := "BE-AUX-MCQ", decl := ``BE_AUX_MCQ, stmt? := ``BE_AUX_MCQ_stmt, status := .refuted,
    source := "core/byte_engram.py:637-784",
    note := "parseMcqOptions misclassifies \"Who met A. Lincoln, B. Franklin and C. Darwin?\" as \
      some (\"Who met\", [\"Lincoln,\", \"Franklin and\", \"Darwin?\"]) (tv_parseMcq_counterexample)." }
]

end Lux.ExecProofs.EngramAux

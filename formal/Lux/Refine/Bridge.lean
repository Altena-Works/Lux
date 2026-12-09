import Photon.Bridge
import Lux.Rust.LuxVerifiedCore
import Lux.Registry.Types

/-!
# `Lux.Refine.Bridge`: Rust `lux-verified-core::hier` = frozen `Photon.Bridge` (R1, Tier 1)

Spec 2026-12-08-lux-v10 §1.1 Tier 1 and §4 R1. `Lux.Rust.LuxVerifiedCore` is the Charon + Aeneas
extraction of `crates/lux-verified-core` (pinned by `Lux/Rust/MANIFEST.sha256`). This file proves
that every `hier` function returns `ok (some v)` with `v` equal to the `Photon.Bridge` value, under
`C_l ≥ 1` and no `u64` overflow, and returns `ok none` (never a panic) when a chunk length is `0`
or a value overflows. `Photon/` is not modified.

- Surface 1, index partition: `unit_of_l1_refines` … `child_offset_refines`.
- Surface 2, token spans: `span0_l1_refines` … `span0_inclusive_l2_refines`.
- Surface 3, KV counts: `units_done_l1_refines` … `kv_top_2_refines`, and at `n = H.T` the
  paper's `Cost.kvHier` / `Cost.kvRec` (`kv_stacked_2_kvHier`, `kv_top_2_kvRec`).
- Lux v0.9 counts only the flushed stream `n_flushed = max(0, total - sink - recent_window)`
  (`flushed_tokens_refines`, `lux_v09_complete_counts_refines`).
- `tv_v09_16_16`: the `C = (16, 16)` vector of V09-SG-4, kernel-checked by `decide`.
- Registry: V09-SG-1..4 and V09-UB-1..4 (the flush state machine, then the index, span and count
  faces, for `PhotonSemigroup` and `UpperBound`; both use the same Rust `hier`).

How the extracted code is read (as in `Lux.Refine.Spike`): a Rust `fn(..) -> T` is
`.. → Result T`; `ok` is success, `fail` a panic. `u64` is `Std.U64`, `x.val : ℕ` its value,
`Std.U64.max = 2^64 - 1`. `x ⦃ r => P r ⦄` says "`x` is `ok r` and `P r`"; `step*` discharges
it with the `@[step]` specs of the Aeneas library, and `eq_ok_of_spec` turns it into `x = ok r`.

The general theorems take any `C : ℕ → ℕ` with `C 1 = c1.val` and `C 2 = c2.val`, so they cover
`luxC Cb G`, `flatC G` and the `C` of a `PhotonHier`.
-/

open Aeneas Aeneas.Std Result
open Photon.Bridge Photon.Paper.Hier Photon.Paper.Cost
open Lux.Rust

namespace Lux.Refine.Bridge

/-! ## Return shapes -/

/-- `x` returns `some r` with `r.val = v`. -/
def RetU64 (x : Result (Option Std.U64)) (v : ℕ) : Prop :=
  ∃ r : Std.U64, x = ok (some r) ∧ r.val = v

/-- `x` returns the half-open pair `(s, e)` with `s < e` and `[s, e) = A`. Because `s < e`, the
pair is determined by `A`. -/
def RetIco (x : Result (Option (Std.U64 × Std.U64))) (A : Finset ℕ) : Prop :=
  ∃ s e : Std.U64, x = ok (some (s, e)) ∧ s.val < e.val ∧ Finset.Ico s.val e.val = A

/-- `x` returns the closed pair `(s, e)` with `s ≤ e` and `[s, e] = A` (Lux's
`end_pos = start + size - 1`). -/
def RetIcc (x : Result (Option (Std.U64 × Std.U64))) (A : Finset ℕ) : Prop :=
  ∃ s e : Std.U64, x = ok (some (s, e)) ∧ s.val ≤ e.val ∧ Finset.Icc s.val e.val = A

/-! ## The private arithmetic helpers `add`, `mul`, `div`, `rem` -/

theorem eq_ok_of_spec {α : Type} {x : Result α} {P : α → Prop} (h : x ⦃ r => P r ⦄) :
    ∃ r, x = ok r ∧ P r := by
  cases x <;> simp_all

theorem rMax_div_lt_iff {a b : ℕ} (hb : 0 < b) : U64.rMax / b < a ↔ Std.U64.max < a * b := by
  rw [Nat.div_lt_iff_lt_mul hb, U64.max_eq, U64.rMax]

theorem add_ok (a b : Std.U64) (h : a.val + b.val ≤ Std.U64.max) :
    RetU64 (hier.add a b) (a.val + b.val) := by
  have hs : hier.add a b ⦃ o => ∃ r : Std.U64, o = some r ∧ r.val = a.val + b.val ⦄ := by
    unfold hier.add
    step* <;> simp_all only [U64.rMax, UScalar.ofNatCore_val_eq] <;> scalar_tac
  obtain ⟨_, hx, r, rfl, hr⟩ := eq_ok_of_spec hs
  exact ⟨r, hx, hr⟩

theorem add_none (a b : Std.U64) (h : Std.U64.max < a.val + b.val) : hier.add a b = ok none := by
  have hs : hier.add a b ⦃ o => o = none ⦄ := by
    unfold hier.add
    step* <;> simp_all only [U64.rMax, UScalar.ofNatCore_val_eq] <;> scalar_tac
  obtain ⟨_, hx, rfl⟩ := eq_ok_of_spec hs
  exact hx

theorem mul_ok (a b : Std.U64) (h : a.val * b.val ≤ Std.U64.max) :
    RetU64 (hier.mul a b) (a.val * b.val) := by
  have hs : hier.mul a b ⦃ o => ∃ r : Std.U64, o = some r ∧ r.val = a.val * b.val ⦄ := by
    unfold hier.mul
    step*
    have hb : 0 < b.val := by scalar_tac
    have : i.val < a.val := by scalar_tac
    rw [i_post, rMax_div_lt_iff hb] at this
    omega
  obtain ⟨_, hx, r, rfl, hr⟩ := eq_ok_of_spec hs
  exact ⟨r, hx, hr⟩

theorem mul_none (a b : Std.U64) (h : Std.U64.max < a.val * b.val) : hier.mul a b = ok none := by
  have hs : hier.mul a b ⦃ o => o = none ⦄ := by
    unfold hier.mul
    step*
    have hb : 0 < b.val := by scalar_tac
    have : ¬ i.val < a.val := by scalar_tac
    rw [i_post, rMax_div_lt_iff hb] at this
    omega
  obtain ⟨_, hx, rfl⟩ := eq_ok_of_spec hs
  exact hx

theorem div_ok (n d : Std.U64) (h : d.val ≠ 0) : RetU64 (hier.div n d) (n.val / d.val) := by
  have hs : hier.div n d ⦃ o => ∃ r : Std.U64, o = some r ∧ r.val = n.val / d.val ⦄ := by
    unfold hier.div
    step*
  obtain ⟨_, hx, r, rfl, hr⟩ := eq_ok_of_spec hs
  exact ⟨r, hx, hr⟩

theorem div_zero (n d : Std.U64) (h : d.val = 0) : hier.div n d = ok none := by
  unfold hier.div
  step*

theorem rem_ok (n d : Std.U64) (h : d.val ≠ 0) : RetU64 (hier.rem n d) (n.val % d.val) := by
  have hs : hier.rem n d ⦃ o => ∃ r : Std.U64, o = some r ∧ r.val = n.val % d.val ⦄ := by
    unfold hier.rem
    step*
  obtain ⟨_, hx, r, rfl, hr⟩ := eq_ok_of_spec hs
  exact ⟨r, hx, hr⟩

theorem rem_zero (n d : Std.U64) (h : d.val = 0) : hier.rem n d = ok none := by
  unfold hier.rem
  step*

theorem cle2_ok (c1 c2 : Std.U64) (h1 : 0 < c1.val) (h2 : 0 < c2.val)
    (h : c1.val * c2.val ≤ Std.U64.max) : RetU64 (hier.cle2 c1 c2) (c1.val * c2.val) := by
  unfold hier.cle2
  rw [ite_eq_right (by scalar_tac), ite_eq_right (by scalar_tac)]
  exact mul_ok c1 c2 h

theorem cle2_none (c1 c2 : Std.U64)
    (h : c1.val = 0 ∨ c2.val = 0 ∨ Std.U64.max < c1.val * c2.val) : hier.cle2 c1 c2 = ok none := by
  unfold hier.cle2
  by_cases h1 : c1 = 0#u64
  · rw [ite_eq_left h1]
  by_cases h2 : c2 = 0#u64
  · rw [ite_eq_right h1, ite_eq_left h2]
  rw [ite_eq_right h1, ite_eq_right h2]
  have : c1.val ≠ 0 := by scalar_tac
  have : c2.val ≠ 0 := by scalar_tac
  exact mul_none c1 c2 (by omega)

/-! ## `C_{≤1}` and `C_{≤2}` -/

theorem Cle_one (C : ℕ → ℕ) : Cle C 1 = C 1 := by simpa [Cle_zero] using Cle_succ C 0

theorem Cle_two (C : ℕ → ℕ) : Cle C 2 = C 1 * C 2 := by
  rw [show (2 : ℕ) = 1 + 1 from rfl, Cle_succ, Cle_one]

theorem kvStacked_two (C : ℕ → ℕ) (n : ℕ) :
    kvStacked C 2 n = unitsDone C 1 n + unitsDone C 2 n := by
  simp [kvStacked, Finset.sum_Icc_succ_top]


/-! ## Surface 1: index partition -/

section Refines

variable (C : ℕ → ℕ)

theorem unit_of_l1_refines (c1 b : Std.U64) (hC1 : C 1 = c1.val) (h1 : 0 < c1.val) :
    RetU64 (hier.unit_of_l1 c1 b) (unitOf C 1 b.val) := by
  rw [unitOf, Cle_one, hC1]
  exact div_ok b c1 (by omega)

theorem unit_of_l2_refines (c1 c2 b : Std.U64) (hC1 : C 1 = c1.val) (hC2 : C 2 = c2.val)
    (h1 : 0 < c1.val) (h2 : 0 < c2.val) (hmax : c1.val * c2.val ≤ Std.U64.max) :
    RetU64 (hier.unit_of_l2 c1 c2 b) (unitOf C 2 b.val) := by
  obtain ⟨c, hc, hcv⟩ := cle2_ok c1 c2 h1 h2 hmax
  have hpos := Nat.mul_pos h1 h2
  obtain ⟨r, hr, hrv⟩ := div_ok b c (by omega)
  refine ⟨r, by simp only [hier.unit_of_l2, hc, hr, bind_ok], ?_⟩
  rw [hrv, hcv, unitOf, Cle_two, hC1, hC2]

theorem parent_refines (l : ℕ) (c j : Std.U64) (hC : C l = c.val) (h : 0 < c.val) :
    RetU64 (hier.parent c j) (parent C l j.val) := by
  rw [parent, hC]
  exact div_ok j c (by omega)

theorem lux_parent_refines (g b : Std.U64) (h : 0 < g.val) :
    RetU64 (hier.lux_parent g b) (luxParent g.val b.val) :=
  div_ok b g (by omega)

theorem child_offset_refines (l : ℕ) (c j : Std.U64) (hC : C l = c.val) (h : 0 < c.val) :
    RetU64 (hier.child_offset c j) (childOffset C l j.val) := by
  rw [childOffset, hC]
  exact rem_ok j c (by omega)

theorem tok_offset_l1_refines (c1 b : Std.U64) (hC1 : C 1 = c1.val) (h1 : 0 < c1.val) :
    RetU64 (hier.tok_offset_l1 c1 b) (tokOffset C 1 b.val) := by
  rw [tokOffset, Cle_one, hC1]
  exact rem_ok b c1 (by omega)

theorem tok_offset_l2_refines (c1 c2 b : Std.U64) (hC1 : C 1 = c1.val) (hC2 : C 2 = c2.val)
    (h1 : 0 < c1.val) (h2 : 0 < c2.val) (hmax : c1.val * c2.val ≤ Std.U64.max) :
    RetU64 (hier.tok_offset_l2 c1 c2 b) (tokOffset C 2 b.val) := by
  obtain ⟨c, hc, hcv⟩ := cle2_ok c1 c2 h1 h2 hmax
  have hpos := Nat.mul_pos h1 h2
  obtain ⟨r, hr, hrv⟩ := rem_ok b c (by omega)
  refine ⟨r, by simp only [hier.tok_offset_l2, hc, hr, bind_ok], ?_⟩
  rw [hrv, hcv, tokOffset, Cle_two, hC1, hC2]

/-- `Cle C 2` as computed by Rust (`cle2`). -/
theorem cle2_refines (c1 c2 : Std.U64) (hC1 : C 1 = c1.val) (hC2 : C 2 = c2.val)
    (h1 : 0 < c1.val) (h2 : 0 < c2.val) (hmax : c1.val * c2.val ≤ Std.U64.max) :
    RetU64 (hier.cle2 c1 c2) (Cle C 2) := by
  rw [Cle_two, hC1, hC2]
  exact cle2_ok c1 c2 h1 h2 hmax

/-! ## Surface 2: token spans -/

theorem span_half_open_ok (c g : Std.U64) (hc : 0 < c.val)
    (h : (g.val + 1) * c.val ≤ Std.U64.max) :
    ∃ s e : Std.U64, hier.span_half_open c g = ok (some (s, e)) ∧
      s.val = g.val * c.val ∧ e.val = (g.val + 1) * c.val := by
  have hgc : g.val * c.val ≤ Std.U64.max :=
    le_trans (Nat.mul_le_mul_right _ (Nat.le_succ _)) h
  have hg1 : g.val + 1 ≤ Std.U64.max := le_trans (Nat.le_mul_of_pos_right _ hc) h
  obtain ⟨s, hs, hsv⟩ := mul_ok g c hgc
  obtain ⟨g1, hg, hgv⟩ := add_ok g 1#u64 (by simpa using hg1)
  have hgv' : g1.val = g.val + 1 := by simpa using hgv
  obtain ⟨e, he, hev⟩ := mul_ok g1 c (by rw [hgv']; exact h)
  refine ⟨s, e, ?_, hsv, by rw [hev, hgv']⟩
  have hc0 : ¬ c = 0#u64 := by scalar_tac
  simp only [hier.span_half_open, hc0, ite_false, hs, hg, he, bind_ok]

theorem span_inclusive_ok (c g : Std.U64) (hc : 0 < c.val)
    (h : (g.val + 1) * c.val ≤ Std.U64.max + 1) :
    ∃ s e : Std.U64, hier.span_inclusive c g = ok (some (s, e)) ∧
      s.val = g.val * c.val ∧ e.val = g.val * c.val + (c.val - 1) := by
  have hsplit : (g.val + 1) * c.val = g.val * c.val + c.val := Nat.succ_mul _ _
  obtain ⟨s, hs, hsv⟩ := mul_ok g c (by omega)
  obtain ⟨i, hi, hiv⟩ := eq_ok_of_spec (U64.sub_spec (x := c) (y := 1#u64) (by simp; omega))
  have hiv' : i.val = c.val - 1 := by simp at hiv; omega
  obtain ⟨e, he, hev⟩ := add_ok s i (by omega)
  refine ⟨s, e, ?_, hsv, by omega⟩
  have hc0 : ¬ c = 0#u64 := by scalar_tac
  simp only [hier.span_inclusive, hc0, ite_false, hs, hi, he, bind_ok]

theorem span0_l1_refines (c1 g : Std.U64) (hC1 : C 1 = c1.val) (h1 : 0 < c1.val)
    (hmax : (g.val + 1) * c1.val ≤ Std.U64.max) :
    RetIco (hier.span0_l1 c1 g) (span0 C 1 g.val) := by
  obtain ⟨s, e, he, hs, hev⟩ := span_half_open_ok c1 g h1 hmax
  refine ⟨s, e, he, ?_, ?_⟩
  · rw [hs, hev, Nat.succ_mul]; omega
  · rw [span0, Cle_one, hC1, hs, hev]

theorem span0_l2_refines (c1 c2 g : Std.U64) (hC1 : C 1 = c1.val) (hC2 : C 2 = c2.val)
    (h1 : 0 < c1.val) (h2 : 0 < c2.val)
    (hmax : (g.val + 1) * (c1.val * c2.val) ≤ Std.U64.max) :
    RetIco (hier.span0_l2 c1 c2 g) (span0 C 2 g.val) := by
  have hpos := Nat.mul_pos h1 h2
  obtain ⟨c, hc, hcv⟩ := cle2_ok c1 c2 h1 h2 (le_trans (Nat.le_mul_of_pos_left _ (Nat.succ_pos _)) hmax)
  obtain ⟨s, e, he, hs, hev⟩ := span_half_open_ok c g (by omega) (by rw [hcv]; exact hmax)
  refine ⟨s, e, by simp only [hier.span0_l2, hc, he, bind_ok], ?_, ?_⟩
  · rw [hs, hev, Nat.succ_mul]; omega
  · rw [span0, Cle_two, hC1, hC2, hs, hev, hcv]

theorem span0_inclusive_l1_refines (c1 g : Std.U64) (hC1 : C 1 = c1.val) (h1 : 0 < c1.val)
    (hmax : (g.val + 1) * c1.val ≤ Std.U64.max + 1) :
    RetIcc (hier.span0_inclusive_l1 c1 g) (span0 C 1 g.val) := by
  obtain ⟨s, e, he, hs, hev⟩ := span_inclusive_ok c1 g h1 hmax
  refine ⟨s, e, he, by omega, ?_⟩
  rw [span0_eq_Icc (by rw [Cle_one, hC1]; exact h1), Cle_one, hC1, hs, hev, Nat.succ_mul]
  congr 1
  omega

theorem span0_inclusive_l2_refines (c1 c2 g : Std.U64) (hC1 : C 1 = c1.val) (hC2 : C 2 = c2.val)
    (h1 : 0 < c1.val) (h2 : 0 < c2.val) (hmax2 : c1.val * c2.val ≤ Std.U64.max)
    (hmax : (g.val + 1) * (c1.val * c2.val) ≤ Std.U64.max + 1) :
    RetIcc (hier.span0_inclusive_l2 c1 c2 g) (span0 C 2 g.val) := by
  have hpos := Nat.mul_pos h1 h2
  obtain ⟨c, hc, hcv⟩ := cle2_ok c1 c2 h1 h2 hmax2
  obtain ⟨s, e, he, hs, hev⟩ := span_inclusive_ok c g (by omega) (by rw [hcv]; exact hmax)
  refine ⟨s, e, by simp only [hier.span0_inclusive_l2, hc, he, bind_ok], by omega, ?_⟩
  rw [span0_eq_Icc (by rw [Cle_two, hC1, hC2]; exact hpos), Cle_two, hC1, hC2, hs, hev, hcv,
    Nat.succ_mul]
  congr 1
  omega

/-! ## Surface 3: KV counts -/

theorem units_done_l1_refines (c1 n : Std.U64) (hC1 : C 1 = c1.val) (h1 : 0 < c1.val) :
    RetU64 (hier.units_done_l1 c1 n) (unitsDone C 1 n.val) :=
  unit_of_l1_refines C c1 n hC1 h1

theorem units_done_l2_refines (c1 c2 n : Std.U64) (hC1 : C 1 = c1.val) (hC2 : C 2 = c2.val)
    (h1 : 0 < c1.val) (h2 : 0 < c2.val) (hmax : c1.val * c2.val ≤ Std.U64.max) :
    RetU64 (hier.units_done_l2 c1 c2 n) (unitsDone C 2 n.val) :=
  unit_of_l2_refines C c1 c2 n hC1 hC2 h1 h2 hmax

/-- The closed leaves that no complete parent covers yet (`unitsDone_split`). -/
theorem trailing_l1_refines (c1 c2 n : Std.U64) (hC1 : C 1 = c1.val) (hC2 : C 2 = c2.val)
    (h1 : 0 < c1.val) (h2 : 0 < c2.val) :
    RetU64 (hier.trailing_l1 c1 c2 n) (unitsDone C 1 n.val % C 2) := by
  obtain ⟨u, hu, huv⟩ := units_done_l1_refines C c1 n hC1 h1
  obtain ⟨r, hr, hrv⟩ := rem_ok u c2 (by omega)
  refine ⟨r, by simp only [hier.trailing_l1, hu, hr, bind_ok], ?_⟩
  rw [hrv, huv, hC2]

theorem kv_stacked_2_refines (c1 c2 n : Std.U64) (hC1 : C 1 = c1.val) (hC2 : C 2 = c2.val)
    (h1 : 0 < c1.val) (h2 : 0 < c2.val) (hmax2 : c1.val * c2.val ≤ Std.U64.max)
    (hmax : kvStacked C 2 n.val ≤ Std.U64.max) :
    RetU64 (hier.kv_stacked_2 c1 c2 n) (kvStacked C 2 n.val) := by
  obtain ⟨a, ha, hav⟩ := units_done_l1_refines C c1 n hC1 h1
  obtain ⟨b, hb, hbv⟩ := units_done_l2_refines C c1 c2 n hC1 hC2 h1 h2 hmax2
  rw [kvStacked_two] at hmax ⊢
  obtain ⟨r, hr, hrv⟩ := add_ok a b (by rw [hav, hbv]; exact hmax)
  refine ⟨r, by simp only [hier.kv_stacked_2, ha, hb, hr, bind_ok], ?_⟩
  rw [hrv, hav, hbv]

theorem kv_top_2_refines (c1 c2 n : Std.U64) (hC1 : C 1 = c1.val) (hC2 : C 2 = c2.val)
    (h1 : 0 < c1.val) (h2 : 0 < c2.val) (hmax : c1.val * c2.val ≤ Std.U64.max) :
    RetU64 (hier.kv_top_2 c1 c2 n) (kvTop C 2 n.val) :=
  units_done_l2_refines C c1 c2 n hC1 hC2 h1 h2 hmax

end Refines

/-- `max(0, total - sink - recent_window)` is ℕ's truncated `total - sink - recent_window`. -/
theorem flushed_tokens_refines (T S W : Std.U64) :
    ∃ r : Std.U64, hier.flushed_tokens T S W = ok r ∧ r.val = T.val - S.val - W.val := by
  have tsub (x y : Std.U64) :
      ∃ r : Std.U64, (if x > y then x - y else ok 0#u64) = ok r ∧ r.val = x.val - y.val := by
    split
    · obtain ⟨r, hr, hrv, -⟩ := eq_ok_of_spec (U64.sub_spec (x := x) (y := y) (by scalar_tac))
      exact ⟨r, hr, hrv⟩
    · exact ⟨0#u64, rfl, by simp; scalar_tac⟩
  obtain ⟨a, ha, hav⟩ := tsub T S
  obtain ⟨r, hr, hrv⟩ := tsub a W
  refine ⟨r, by simp only [hier.flushed_tokens, ha, hr, bind_ok], by omega⟩

/-- Lux v0.9 Tier 1 counts over the flushed stream `n = max(0, total - sink - recent_window)`:
`(closed leaves, complete parents, trailing leaves) = (unitsDone C 1 n, unitsDone C 2 n,
unitsDone C 1 n % C 2)`. -/
theorem lux_v09_complete_counts_refines (C : ℕ → ℕ) (T S W cb g : Std.U64) (hC1 : C 1 = cb.val)
    (hC2 : C 2 = g.val) (h1 : 0 < cb.val) (h2 : 0 < g.val) (hmax : cb.val * g.val ≤ Std.U64.max) :
    ∃ leaves parents trailing : Std.U64,
      hier.lux_v09_complete_counts T S W cb g = ok (some (leaves, parents, trailing)) ∧
      leaves.val = unitsDone C 1 (T.val - S.val - W.val) ∧
      parents.val = unitsDone C 2 (T.val - S.val - W.val) ∧
      trailing.val = unitsDone C 1 (T.val - S.val - W.val) % C 2 := by
  obtain ⟨nf, hn, hnv⟩ := flushed_tokens_refines T S W
  obtain ⟨a, ha, hav⟩ := units_done_l1_refines C cb nf hC1 h1
  obtain ⟨b, hb, hbv⟩ := units_done_l2_refines C cb g nf hC1 hC2 h1 h2 hmax
  obtain ⟨c, hc, hcv⟩ := trailing_l1_refines C cb g nf hC1 hC2 h1 h2
  refine ⟨a, b, c, by simp only [hier.lux_v09_complete_counts, hn, ha, hb, hc, bind_ok], ?_, ?_, ?_⟩
  · rw [hav, hnv]
  · rw [hbv, hnv]
  · rw [hcv, hnv]

/-! ## At `n = T`: the paper's `Cost.kvHier` and `Cost.kvRec` -/

/-- For a two-level `PhotonHier` `H`, Rust's stacked count at `n = H.T` is `kvHier H`. -/
theorem kv_stacked_2_kvHier (H : PhotonHier) (hL : H.L = 2) (c1 c2 n : Std.U64)
    (hC1 : H.C 1 = c1.val) (hC2 : H.C 2 = c2.val) (hn : n.val = H.T)
    (hmax2 : c1.val * c2.val ≤ Std.U64.max) (hmax : kvHier H ≤ Std.U64.max) :
    RetU64 (hier.kv_stacked_2 c1 c2 n) (kvHier H) := by
  have h1 : 0 < c1.val := hC1 ▸ H.hC 1 le_rfl (by omega)
  have h2 : 0 < c2.val := hC2 ▸ H.hC 2 (by omega) (by omega)
  rw [← kvStacked_T, hL, ← hn] at hmax ⊢
  exact kv_stacked_2_refines H.C c1 c2 n hC1 hC2 h1 h2 hmax2 hmax

/-- For a two-level `PhotonHier` `H`, Rust's top-level count at `n = H.T` is `kvRec H`. -/
theorem kv_top_2_kvRec (H : PhotonHier) (hL : H.L = 2) (c1 c2 n : Std.U64)
    (hC1 : H.C 1 = c1.val) (hC2 : H.C 2 = c2.val) (hn : n.val = H.T)
    (hmax : c1.val * c2.val ≤ Std.U64.max) :
    RetU64 (hier.kv_top_2 c1 c2 n) (kvRec H) := by
  have h1 : 0 < c1.val := hC1 ▸ H.hC 1 le_rfl (by omega)
  have h2 : 0 < c2.val := hC2 ▸ H.hC 2 (by omega) (by omega)
  rw [← kvTop_T, hL, ← hn]
  exact kv_top_2_refines H.C c1 c2 n hC1 hC2 h1 h2 hmax

/-! ## Boundaries: a zero chunk length or an overflow gives `ok none`, never a panic -/

section Boundaries

theorem unit_of_l1_zero (c1 b : Std.U64) (h : c1.val = 0) : hier.unit_of_l1 c1 b = ok none :=
  div_zero b c1 h

theorem parent_zero (c j : Std.U64) (h : c.val = 0) : hier.parent c j = ok none :=
  div_zero j c h

theorem lux_parent_zero (g b : Std.U64) (h : g.val = 0) : hier.lux_parent g b = ok none :=
  div_zero b g h

theorem child_offset_zero (c j : Std.U64) (h : c.val = 0) : hier.child_offset c j = ok none :=
  rem_zero j c h

theorem tok_offset_l1_zero (c1 b : Std.U64) (h : c1.val = 0) :
    hier.tok_offset_l1 c1 b = ok none :=
  rem_zero b c1 h

theorem units_done_l1_zero (c1 n : Std.U64) (h : c1.val = 0) :
    hier.units_done_l1 c1 n = ok none :=
  div_zero n c1 h

variable (c1 c2 : Std.U64) (hc : c1.val = 0 ∨ c2.val = 0 ∨ Std.U64.max < c1.val * c2.val)
include hc

theorem unit_of_l2_none (b : Std.U64) : hier.unit_of_l2 c1 c2 b = ok none := by
  simp only [hier.unit_of_l2, cle2_none c1 c2 hc, bind_ok]

theorem tok_offset_l2_none (b : Std.U64) : hier.tok_offset_l2 c1 c2 b = ok none := by
  simp only [hier.tok_offset_l2, cle2_none c1 c2 hc, bind_ok]

theorem units_done_l2_none (n : Std.U64) : hier.units_done_l2 c1 c2 n = ok none := by
  simp only [hier.units_done_l2, cle2_none c1 c2 hc, bind_ok]

theorem kv_top_2_none (n : Std.U64) : hier.kv_top_2 c1 c2 n = ok none :=
  units_done_l2_none c1 c2 hc n

end Boundaries

theorem trailing_l1_none (c1 c2 n : Std.U64) (h : c1.val = 0 ∨ c2.val = 0) :
    hier.trailing_l1 c1 c2 n = ok none := by
  by_cases h1 : c1.val = 0
  · simp only [hier.trailing_l1, units_done_l1_zero c1 n h1, bind_ok]
  obtain ⟨u, hu, -⟩ := div_ok n c1 h1
  have hu' : hier.units_done_l1 c1 n = ok (some u) := hu
  simp only [hier.trailing_l1, hu', bind_ok, rem_zero u c2 (by omega)]

theorem span_half_open_none (c g : Std.U64) (h : c.val = 0 ∨ Std.U64.max < (g.val + 1) * c.val) :
    hier.span_half_open c g = ok none := by
  by_cases hc : c = 0#u64
  · simp only [hier.span_half_open, hc, ite_true]
  have hc' : 0 < c.val := by scalar_tac
  have hh : Std.U64.max < (g.val + 1) * c.val := by omega
  by_cases hgc : g.val * c.val ≤ Std.U64.max
  · obtain ⟨s, hs, -⟩ := mul_ok g c hgc
    by_cases hg1 : g.val + 1 ≤ Std.U64.max
    · obtain ⟨g1, hg, hgv⟩ := add_ok g 1#u64 (by simpa using hg1)
      have hgv' : g1.val = g.val + 1 := by simpa using hgv
      simp only [hier.span_half_open, hc, ite_false, hs, hg, bind_ok,
        mul_none g1 c (by rw [hgv']; exact hh)]
    · simp only [hier.span_half_open, hc, ite_false, hs, bind_ok,
        add_none g 1#u64 (by simp; omega)]
  · simp only [hier.span_half_open, hc, ite_false, bind_ok, mul_none g c (by omega)]

theorem span_inclusive_none (c g : Std.U64)
    (h : c.val = 0 ∨ Std.U64.max + 1 < (g.val + 1) * c.val) :
    hier.span_inclusive c g = ok none := by
  by_cases hc : c = 0#u64
  · simp only [hier.span_inclusive, hc, ite_true]
  have hc' : 0 < c.val := by scalar_tac
  have hsplit : (g.val + 1) * c.val = g.val * c.val + c.val := Nat.succ_mul _ _
  by_cases hgc : g.val * c.val ≤ Std.U64.max
  · obtain ⟨s, hs, hsv⟩ := mul_ok g c hgc
    obtain ⟨i, hi, hiv⟩ := eq_ok_of_spec (U64.sub_spec (x := c) (y := 1#u64) (by simp; omega))
    have hiv' : i.val = c.val - 1 := by simp at hiv; omega
    simp only [hier.span_inclusive, hc, ite_false, hs, hi, bind_ok,
      add_none s i (by omega)]
  · simp only [hier.span_inclusive, hc, ite_false, bind_ok, mul_none g c (by omega)]

theorem span0_l1_none (c1 g : Std.U64) (h : c1.val = 0 ∨ Std.U64.max < (g.val + 1) * c1.val) :
    hier.span0_l1 c1 g = ok none :=
  span_half_open_none c1 g h

theorem span0_inclusive_l1_none (c1 g : Std.U64)
    (h : c1.val = 0 ∨ Std.U64.max + 1 < (g.val + 1) * c1.val) :
    hier.span0_inclusive_l1 c1 g = ok none :=
  span_inclusive_none c1 g h

theorem span0_l2_none (c1 c2 g : Std.U64)
    (h : c1.val = 0 ∨ c2.val = 0 ∨ Std.U64.max < c1.val * c2.val ∨
      Std.U64.max < (g.val + 1) * (c1.val * c2.val)) :
    hier.span0_l2 c1 c2 g = ok none := by
  by_cases hc : c1.val = 0 ∨ c2.val = 0 ∨ Std.U64.max < c1.val * c2.val
  · simp only [hier.span0_l2, cle2_none c1 c2 hc, bind_ok]
  obtain ⟨c, hcr, hcv⟩ := cle2_ok c1 c2 (by omega) (by omega) (by omega)
  simp only [hier.span0_l2, hcr, bind_ok,
    span_half_open_none c g (Or.inr (by rw [hcv]; omega))]

theorem span0_inclusive_l2_none (c1 c2 g : Std.U64)
    (h : c1.val = 0 ∨ c2.val = 0 ∨ Std.U64.max < c1.val * c2.val ∨
      Std.U64.max + 1 < (g.val + 1) * (c1.val * c2.val)) :
    hier.span0_inclusive_l2 c1 c2 g = ok none := by
  by_cases hc : c1.val = 0 ∨ c2.val = 0 ∨ Std.U64.max < c1.val * c2.val
  · simp only [hier.span0_inclusive_l2, cle2_none c1 c2 hc, bind_ok]
  obtain ⟨c, hcr, hcv⟩ := cle2_ok c1 c2 (by omega) (by omega) (by omega)
  simp only [hier.span0_inclusive_l2, hcr, bind_ok,
    span_inclusive_none c g (Or.inr (by rw [hcv]; omega))]

theorem kv_stacked_2_none (c1 c2 n : Std.U64)
    (h : c1.val = 0 ∨ c2.val = 0 ∨ Std.U64.max < c1.val * c2.val ∨
      Std.U64.max < n.val / c1.val + n.val / (c1.val * c2.val)) :
    hier.kv_stacked_2 c1 c2 n = ok none := by
  by_cases h1 : c1.val = 0
  · simp only [hier.kv_stacked_2, units_done_l1_zero c1 n h1, bind_ok]
  obtain ⟨a, ha, hav⟩ := div_ok n c1 h1
  have ha' : hier.units_done_l1 c1 n = ok (some a) := ha
  by_cases hc : c1.val = 0 ∨ c2.val = 0 ∨ Std.U64.max < c1.val * c2.val
  · simp only [hier.kv_stacked_2, ha', bind_ok, units_done_l2_none c1 c2 hc n]
  obtain ⟨c, hcr, hcv⟩ := cle2_ok c1 c2 (by omega) (by omega) (by omega)
  have hpos : 0 < c1.val * c2.val := Nat.mul_pos (by omega) (by omega)
  obtain ⟨b, hb, hbv⟩ := div_ok n c (by omega)
  have hb' : hier.units_done_l2 c1 c2 n = ok (some b) := by
    simp only [hier.units_done_l2, hcr, hb, bind_ok]
  simp only [hier.kv_stacked_2, ha', hb', bind_ok, add_none a b (by rw [hav, hbv, hcv]; omega)]

theorem lux_v09_complete_counts_none (T S W cb g : Std.U64)
    (h : cb.val = 0 ∨ g.val = 0 ∨ Std.U64.max < cb.val * g.val) :
    hier.lux_v09_complete_counts T S W cb g = ok none := by
  obtain ⟨nf, hn, -⟩ := flushed_tokens_refines T S W
  by_cases h1 : cb.val = 0
  · simp only [hier.lux_v09_complete_counts, hn, units_done_l1_zero cb nf h1, bind_ok]
  obtain ⟨a, ha, -⟩ := div_ok nf cb h1
  have ha' : hier.units_done_l1 cb nf = ok (some a) := ha
  simp only [hier.lux_v09_complete_counts, hn, ha', bind_ok, units_done_l2_none cb g h nf]

/-! ## `tv_v09_16_16` (V09-SG-4) -/

/-- PhotonSemigroup default `C = (16, 16)` (`block_size = parent_group = 16`). After `n` flushed
post-sink tokens: `(closed leaves, complete parents, stacked total)`. The same vector is
`tv_v09_16_16` in `crates/lux-verified-core/src/hier.rs`. -/
theorem tv_v09_16_16 :
    [0, 15, 16, 255, 256, 511, 512, 4096].map (fun n =>
      (unitsDone (luxC 16 16) 1 n, unitsDone (luxC 16 16) 2 n, kvStacked (luxC 16 16) 2 n)) =
    [(0, 0, 0), (0, 0, 0), (1, 0, 1), (15, 0, 15), (16, 1, 17), (31, 1, 32), (32, 2, 34),
      (256, 16, 272)] := by decide

/-! ## The flush state machine (V09-SG-1, V09-UB-1)

`PhotonSemigroupPagedKVCache.append` (`photon_semigroup_kv.py:400-471`) and
`UpperBoundPagedKVCache.append` (`upper_bound_kv.py:351-426`) run the same counting machine with
`C = block_size` / `page_size`, `S = sink_tokens`, `W = recent_window`. `flushAppend` follows the
Python control flow, including its early returns (`t = 0`; nothing left after the sink); a
negative `avail` flushes nothing, as ℕ's truncated `tail - W` does. Only the counts are modelled;
the stored K/V/positions are not. Rust has no state machine yet (`semigroup_sm` is R3); its link
here is `flushed_tokens` / `units_done_l1`. -/

/-- Counts of the cache after some appends: tokens seen, sink length, flushed leaves, tail length. -/
structure FlushSt where
  total : ℕ
  sink : ℕ
  blocks : ℕ
  tail : ℕ

/-- One `append` of `t` tokens. -/
def flushAppend (C S W : ℕ) (s : FlushSt) (t : ℕ) : FlushSt :=
  if t = 0 then s
  else if t - min (S - s.sink) t = 0 then
    { s with total := s.total + t, sink := s.sink + min (S - s.sink) t }
  else
    let take := min (S - s.sink) t
    let tail := s.tail + (t - take)
    let n := (tail - W) / C
    { total := s.total + t, sink := s.sink + take, blocks := s.blocks + n, tail := tail - n * C }

/-- The state after appending the chunks `ts` to an empty cache. -/
def flushRun (C S W : ℕ) (ts : List ℕ) : FlushSt := ts.foldl (flushAppend C S W) ⟨0, 0, 0, 0⟩

/-- Invariant of `flushAppend` (with `C * blocks`, the flushed token count, as the unit). -/
def FlushInv (C S W : ℕ) (s : FlushSt) : Prop :=
  s.sink = min s.total S ∧ s.sink + s.tail + C * s.blocks = s.total ∧ s.tail < W + C ∧
    (s.sink < S → s.tail + C * s.blocks = 0) ∧ (0 < C * s.blocks → W ≤ s.tail)

theorem flushAppend_total (C S W : ℕ) (s : FlushSt) (t : ℕ) :
    (flushAppend C S W s t).total = s.total + t := by
  unfold flushAppend
  split_ifs with h0 <;> simp [h0]

theorem foldl_flushAppend_total (C S W : ℕ) (ts : List ℕ) (s : FlushSt) :
    (ts.foldl (flushAppend C S W) s).total = s.total + ts.sum := by
  induction ts generalizing s with
  | nil => simp
  | cons t ts ih => rw [List.foldl_cons, ih, flushAppend_total, List.sum_cons]; omega

theorem flushInv_append {C S W : ℕ} (hC : 0 < C) {s : FlushSt} (hs : FlushInv C S W s) (t : ℕ) :
    FlushInv C S W (flushAppend C S W s t) := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := hs
  unfold flushAppend
  split_ifs with h0 hr
  · exact ⟨h1, h2, h3, h4, h5⟩
  · simp only [FlushInv]
    by_cases hS : s.sink < S
    · have := h4 hS
      refine ⟨by omega, by omega, by omega, fun _ => by omega, fun h => h5 h⟩
    · omega
  · simp only [FlushInv]
    generalize hm : s.tail + (t - min (S - s.sink) t) - W = m
    have hdm := Nat.div_add_mod m C
    have hml := Nat.mod_lt m hC
    rw [Nat.mul_comm (m / C) C, Nat.mul_add]
    generalize C * (m / C) = q at hdm ⊢
    by_cases hS : s.sink < S
    · have := h4 hS
      refine ⟨by omega, by omega, by omega, fun _ => by omega, fun _ => by omega⟩
    · refine ⟨by omega, by omega, by omega, fun _ => by omega, fun h => ?_⟩
      by_cases hq : q = 0
      · have := h5 (by omega); omega
      · omega

theorem flushInv_run {C S W : ℕ} (hC : 0 < C) (ts : List ℕ) : FlushInv C S W (flushRun C S W ts) := by
  have h0 : FlushInv C S W ⟨0, 0, 0, 0⟩ := by simp only [FlushInv]; omega
  unfold flushRun
  generalize (⟨0, 0, 0, 0⟩ : FlushSt) = s at h0
  induction ts generalizing s with
  | nil => exact h0
  | cons t ts ih => exact ih _ (flushInv_append hC h0 t)

/-- The flushed leaf count depends only on the total: `blocks = max(0, total - S - W) / C`. -/
theorem blocks_of_flushInv {C S W : ℕ} (hC : 0 < C) {s : FlushSt} (hs : FlushInv C S W s) :
    s.blocks = (s.total - S - W) / C := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := hs
  have hcomm : s.blocks * C = C * s.blocks := Nat.mul_comm _ _
  refine (Nat.div_eq_of_lt_le ?_ ?_).symm
  · rw [hcomm]
    by_cases hS : s.sink < S
    · have := h4 hS; omega
    · by_cases hq : 0 < C * s.blocks
      · have := h5 hq; omega
      · omega
  · rw [Nat.succ_mul, hcomm]
    by_cases hS : s.sink < S
    · have := h4 hS; omega
    · by_cases hq : 0 < C * s.blocks
      · have := h5 hq; omega
      · omega

/-! ## Obligation statements

Each face is stated once (`FlushFace`, `IndexFace`, `SpanFace`, `CountFace`) and used by both
engines: `PhotonSemigroup` with `C = (block_size, parent_group)`, default `(16, 16)`, and
`UpperBound` with `C = (page_size, parent_group)`, default `(32, 16)`. Both call the same Rust
`hier`, so the V09-UB statements are the V09-SG statements with the binder renamed; their
`_nonvacuous` witnesses use each engine's defaults. -/

/-- V09-SG-1 / V09-UB-1 conclusion: after appending chunks `ts` of total `T`, the sink holds
`min T S`, the flushed leaf count is `max(0, T - S - W) / C` (so it does not depend on how `T` was
chunked), the tail holds the rest and is shorter than `W + C`, and Rust's
`units_done_l1 C (flushed_tokens T S W)` returns that leaf count. -/
def FlushFace (C S W T : Std.U64) (ts : List ℕ) : Prop :=
  (flushRun C.val S.val W.val ts).total = T.val ∧
  (flushRun C.val S.val W.val ts).sink = min T.val S.val ∧
  (flushRun C.val S.val W.val ts).blocks = (T.val - S.val - W.val) / C.val ∧
  (flushRun C.val S.val W.val ts).tail =
    T.val - (flushRun C.val S.val W.val ts).sink - C.val * (flushRun C.val S.val W.val ts).blocks ∧
  (flushRun C.val S.val W.val ts).tail < W.val + C.val ∧
  ∃ nf leaves : Std.U64, hier.flushed_tokens T S W = ok nf ∧
    hier.units_done_l1 C nf = ok (some leaves) ∧ leaves.val = (flushRun C.val S.val W.val ts).blocks

theorem flushFace (C S W T : Std.U64) (ts : List ℕ) (hC : 0 < C.val) (hT : ts.sum = T.val) :
    FlushFace C S W T ts := by
  have hinv := flushInv_run (S := S.val) (W := W.val) hC ts
  have htot : (flushRun C.val S.val W.val ts).total = T.val := by
    rw [flushRun, foldl_flushAppend_total, ← hT]; simp
  have hblk := blocks_of_flushInv hC hinv
  obtain ⟨h1, h2, h3, -, -⟩ := hinv
  rw [htot] at h1 h2 hblk
  obtain ⟨nf, hn, hnv⟩ := flushed_tokens_refines T S W
  obtain ⟨leaves, hl, hlv⟩ := div_ok nf C (by omega)
  exact ⟨htot, h1, hblk, by omega, h3, nf, leaves, hn, hl, by rw [hlv, hnv, hblk]⟩

/-- V09-SG-2 / V09-UB-2 conclusion: the Rust index functions return the `Photon.Bridge` values for
the Lux hierarchy `luxC Cb G` at every token `t` and leaf `b`, and the Rust parent of the Rust leaf
of `t` is the Rust level-2 unit of `t` (`unitOf_luxC`). The obligation restricts `t` to the
flushed stream and `b` to the full-parent prefix; the statement holds for every `u64`. -/
def IndexFace (Cb G : Std.U64) : Prop :=
  ∀ t b : Std.U64,
    RetU64 (hier.unit_of_l1 Cb t) (unitOf (luxC Cb.val G.val) 1 t.val) ∧
    RetU64 (hier.tok_offset_l1 Cb t) (tokOffset (luxC Cb.val G.val) 1 t.val) ∧
    RetU64 (hier.unit_of_l2 Cb G t) (unitOf (luxC Cb.val G.val) 2 t.val) ∧
    RetU64 (hier.tok_offset_l2 Cb G t) (tokOffset (luxC Cb.val G.val) 2 t.val) ∧
    RetU64 (hier.parent G b) (parent (luxC Cb.val G.val) 2 b.val) ∧
    RetU64 (hier.lux_parent G b) (luxParent G.val b.val) ∧
    RetU64 (hier.child_offset G b) (childOffset (luxC Cb.val G.val) 2 b.val) ∧
    ∀ u : Std.U64, hier.unit_of_l1 Cb t = ok (some u) →
      hier.lux_parent G u = hier.unit_of_l2 Cb G t

theorem luxC_one (Cb G : ℕ) : luxC Cb G 1 = Cb := rfl

theorem luxC_two (Cb G : ℕ) : luxC Cb G 2 = G := rfl

theorem indexFace (Cb G : Std.U64) (h1 : 0 < Cb.val) (h2 : 0 < G.val)
    (hmax : Cb.val * G.val ≤ Std.U64.max) : IndexFace Cb G := by
  intro t b
  have hC1 := luxC_one Cb.val G.val
  have hC2 := luxC_two Cb.val G.val
  refine ⟨unit_of_l1_refines _ Cb t hC1 h1, tok_offset_l1_refines _ Cb t hC1 h1,
    unit_of_l2_refines _ Cb G t hC1 hC2 h1 h2 hmax,
    tok_offset_l2_refines _ Cb G t hC1 hC2 h1 h2 hmax, parent_refines _ 2 G b hC2 h2,
    lux_parent_refines G b h2, child_offset_refines _ 2 G b hC2 h2, fun u hu => ?_⟩
  obtain ⟨u', hu', hu'v⟩ := unit_of_l1_refines _ Cb t hC1 h1
  obtain rfl : u = u' := by rw [hu] at hu'; simpa using hu'
  obtain ⟨p, hp, hpv⟩ := lux_parent_refines G u h2
  obtain ⟨q, hq, hqv⟩ := unit_of_l2_refines _ Cb G t hC1 hC2 h1 h2 hmax
  rw [hp, hq, UScalar.eq_of_val_eq (i := p) (j := q)]
  rw [hpv, hqv, hu'v, (unitOf_luxC Cb.val G.val t.val).2, (unitOf_luxC Cb.val G.val t.val).1]

/-- V09-SG-3 / V09-UB-3 conclusion: Rust returns `span0` of leaf `g` and of parent `p` for
`luxC Cb G` (half-open and closed); a parent's span is the disjoint union of its `G` leaves'
spans (`span0_succ`, `disjoint_span0`); and the spans of the complete parents that
`lux_v09_complete_counts` reports cover exactly `[0, Cb·G·parents) ⊆ [0, n_flushed)`
(`biUnion_span0`). -/
def SpanFace (Cb G g p T S W : Std.U64) : Prop :=
  RetIco (hier.span0_l1 Cb g) (span0 (luxC Cb.val G.val) 1 g.val) ∧
  RetIcc (hier.span0_inclusive_l1 Cb g) (span0 (luxC Cb.val G.val) 1 g.val) ∧
  RetIco (hier.span0_l2 Cb G p) (span0 (luxC Cb.val G.val) 2 p.val) ∧
  RetIcc (hier.span0_inclusive_l2 Cb G p) (span0 (luxC Cb.val G.val) 2 p.val) ∧
  span0 (luxC Cb.val G.val) 2 p.val =
    (Finset.Ico (p.val * G.val) ((p.val + 1) * G.val)).biUnion (span0 (luxC Cb.val G.val) 1) ∧
  (∀ i j : ℕ, i ≠ j →
    Disjoint (span0 (luxC Cb.val G.val) 1 i) (span0 (luxC Cb.val G.val) 1 j)) ∧
  ∃ leaves parents trailing : Std.U64,
    hier.lux_v09_complete_counts T S W Cb G = ok (some (leaves, parents, trailing)) ∧
    (Finset.Ico 0 parents.val).biUnion (span0 (luxC Cb.val G.val) 2) =
      Finset.Ico 0 (parents.val * (Cb.val * G.val)) ∧
    parents.val * (Cb.val * G.val) ≤ T.val - S.val - W.val

theorem spanFace (Cb G g p T S W : Std.U64) (h1 : 0 < Cb.val) (h2 : 0 < G.val)
    (hg : (g.val + 1) * Cb.val ≤ Std.U64.max)
    (hp : (p.val + 1) * (Cb.val * G.val) ≤ Std.U64.max) : SpanFace Cb G g p T S W := by
  have hC1 := luxC_one Cb.val G.val
  have hC2 := luxC_two Cb.val G.val
  have hpos := Nat.mul_pos h1 h2
  have hmax2 : Cb.val * G.val ≤ Std.U64.max :=
    le_trans (Nat.le_mul_of_pos_left _ (Nat.succ_pos _)) hp
  have hle1 : 0 < Cle (luxC Cb.val G.val) 1 := by rw [Cle_one]; exact h1
  have hle2 : 0 < Cle (luxC Cb.val G.val) 2 := by rw [Cle_two]; exact hpos
  obtain ⟨leaves, parents, trailing, hc, -, hpv, -⟩ :=
    lux_v09_complete_counts_refines (luxC Cb.val G.val) T S W Cb G hC1 hC2 h1 h2 hmax2
  refine ⟨span0_l1_refines _ Cb g hC1 h1 hg,
    span0_inclusive_l1_refines _ Cb g hC1 h1 (by omega),
    span0_l2_refines _ Cb G p hC1 hC2 h1 h2 hp,
    span0_inclusive_l2_refines _ Cb G p hC1 hC2 h1 h2 hmax2 (by omega),
    span0_succ hle1 p.val, fun i j hij => disjoint_span0 hle1 hij,
    leaves, parents, trailing, hc, ?_, ?_⟩
  · rw [biUnion_span0 hle2, Cle_two, hC1, hC2, Nat.zero_mul]
  · rw [hpv, unitsDone, Cle_two]
    exact Nat.div_mul_le_self _ _

/-- V09-SG-4 / V09-UB-4 conclusion: over the flushed stream `n = max(0, T - S - W)`, Rust's
closed leaves, complete parents and trailing leaves are `unitsDone (luxC Cb G) 1 n`,
`unitsDone (luxC Cb G) 2 n` and `unitsDone (luxC Cb G) 1 n % G`; its `kv_top_2` is `kvTop` and its
`kv_stacked_2` is `kvStacked = leaves + parents`. -/
def CountFace (Cb G T S W : Std.U64) : Prop :=
  ∃ nf leaves parents trailing : Std.U64,
    hier.flushed_tokens T S W = ok nf ∧ nf.val = T.val - S.val - W.val ∧
    hier.lux_v09_complete_counts T S W Cb G = ok (some (leaves, parents, trailing)) ∧
    hier.units_done_l1 Cb nf = ok (some leaves) ∧
    leaves.val = unitsDone (luxC Cb.val G.val) 1 nf.val ∧
    hier.units_done_l2 Cb G nf = ok (some parents) ∧
    parents.val = unitsDone (luxC Cb.val G.val) 2 nf.val ∧
    hier.trailing_l1 Cb G nf = ok (some trailing) ∧
    trailing.val = unitsDone (luxC Cb.val G.val) 1 nf.val % luxC Cb.val G.val 2 ∧
    hier.kv_top_2 Cb G nf = ok (some parents) ∧
    parents.val = kvTop (luxC Cb.val G.val) 2 nf.val ∧
    RetU64 (hier.kv_stacked_2 Cb G nf) (kvStacked (luxC Cb.val G.val) 2 nf.val) ∧
    leaves.val + parents.val = kvStacked (luxC Cb.val G.val) 2 nf.val

theorem countFace (Cb G T S W : Std.U64) (h1 : 0 < Cb.val) (h2 : 0 < G.val)
    (hmax2 : Cb.val * G.val ≤ Std.U64.max)
    (hmax : kvStacked (luxC Cb.val G.val) 2 (T.val - S.val - W.val) ≤ Std.U64.max) :
    CountFace Cb G T S W := by
  have hC1 := luxC_one Cb.val G.val
  have hC2 := luxC_two Cb.val G.val
  obtain ⟨nf, hn, hnv⟩ := flushed_tokens_refines T S W
  obtain ⟨a, ha, hav⟩ := units_done_l1_refines _ Cb nf hC1 h1
  obtain ⟨b, hb, hbv⟩ := units_done_l2_refines _ Cb G nf hC1 hC2 h1 h2 hmax2
  obtain ⟨c, hc, hcv⟩ := trailing_l1_refines _ Cb G nf hC1 hC2 h1 h2
  rw [← hnv] at hmax
  refine ⟨nf, a, b, c, hn, hnv,
    by simp only [hier.lux_v09_complete_counts, hn, ha, hb, hc, bind_ok], ha, hav, hb, hbv, hc,
    hcv, hb, hbv, kv_stacked_2_refines _ Cb G nf hC1 hC2 h1 h2 hmax2 hmax, ?_⟩
  rw [kvStacked_two, hav, hbv]

/-! ### V09-SG-1..4 (PhotonSemigroup, default `C = (16, 16)`, `S = 64`, `W = 128`) -/

def V09_SG_1_stmt : Prop :=
  ∀ (C S W T : Std.U64) (ts : List ℕ), 0 < C.val → ts.sum = T.val → FlushFace C S W T ts

theorem V09_SG_1 : V09_SG_1_stmt := fun C S W T ts hC hT => flushFace C S W T ts hC hT

theorem V09_SG_1_nonvacuous :
    ∃ (C _S _W T : Std.U64) (ts : List ℕ), 0 < C.val ∧ ts.sum = T.val :=
  ⟨16#u64, 64#u64, 128#u64, 1192#u64, [100, 1092], by simp, by simp⟩

def V09_SG_2_stmt : Prop :=
  ∀ Cb G : Std.U64, 0 < Cb.val → 0 < G.val → Cb.val * G.val ≤ Std.U64.max → IndexFace Cb G

theorem V09_SG_2 : V09_SG_2_stmt := indexFace

theorem V09_SG_2_nonvacuous :
    ∃ Cb G : Std.U64, 0 < Cb.val ∧ 0 < G.val ∧ Cb.val * G.val ≤ Std.U64.max :=
  ⟨16#u64, 16#u64, by simp, by simp, by simp [U64.max_eq]⟩

def V09_SG_3_stmt : Prop :=
  ∀ Cb G g p T S W : Std.U64, 0 < Cb.val → 0 < G.val → (g.val + 1) * Cb.val ≤ Std.U64.max →
    (p.val + 1) * (Cb.val * G.val) ≤ Std.U64.max → SpanFace Cb G g p T S W

theorem V09_SG_3 : V09_SG_3_stmt := spanFace

theorem V09_SG_3_nonvacuous :
    ∃ Cb G g p _T _S _W : Std.U64, 0 < Cb.val ∧ 0 < G.val ∧ (g.val + 1) * Cb.val ≤ Std.U64.max ∧
      (p.val + 1) * (Cb.val * G.val) ≤ Std.U64.max :=
  ⟨16#u64, 16#u64, 255#u64, 15#u64, 4288#u64, 64#u64, 128#u64, by simp, by simp,
    by simp [U64.max_eq], by simp [U64.max_eq]⟩

def V09_SG_4_stmt : Prop :=
  ∀ Cb G T S W : Std.U64, 0 < Cb.val → 0 < G.val → Cb.val * G.val ≤ Std.U64.max →
    kvStacked (luxC Cb.val G.val) 2 (T.val - S.val - W.val) ≤ Std.U64.max → CountFace Cb G T S W

theorem V09_SG_4 : V09_SG_4_stmt := countFace

theorem V09_SG_4_nonvacuous :
    ∃ Cb G T S W : Std.U64, 0 < Cb.val ∧ 0 < G.val ∧ Cb.val * G.val ≤ Std.U64.max ∧
      kvStacked (luxC Cb.val G.val) 2 (T.val - S.val - W.val) ≤ Std.U64.max :=
  ⟨16#u64, 16#u64, 4288#u64, 64#u64, 128#u64, by simp, by simp, by simp [U64.max_eq], by
    rw [kvStacked_two]; simp [unitsDone, Cle_one, Cle_two, luxC, U64.max_eq]⟩

/-! ### V09-UB-1..4 (UpperBound, default `C = (32, 16)`, `S = 16`, `W = 128`) -/

def V09_UB_1_stmt : Prop :=
  ∀ (P S W T : Std.U64) (ts : List ℕ), 0 < P.val → ts.sum = T.val → FlushFace P S W T ts

theorem V09_UB_1 : V09_UB_1_stmt := V09_SG_1

theorem V09_UB_1_nonvacuous :
    ∃ (P _S _W T : Std.U64) (ts : List ℕ), 0 < P.val ∧ ts.sum = T.val :=
  ⟨32#u64, 16#u64, 128#u64, 687#u64, [100, 587], by simp, by simp⟩

def V09_UB_2_stmt : Prop :=
  ∀ P G : Std.U64, 0 < P.val → 0 < G.val → P.val * G.val ≤ Std.U64.max → IndexFace P G

theorem V09_UB_2 : V09_UB_2_stmt := V09_SG_2

theorem V09_UB_2_nonvacuous :
    ∃ P G : Std.U64, 0 < P.val ∧ 0 < G.val ∧ P.val * G.val ≤ Std.U64.max :=
  ⟨32#u64, 16#u64, by simp, by simp, by simp [U64.max_eq]⟩

def V09_UB_3_stmt : Prop :=
  ∀ P G g p T S W : Std.U64, 0 < P.val → 0 < G.val → (g.val + 1) * P.val ≤ Std.U64.max →
    (p.val + 1) * (P.val * G.val) ≤ Std.U64.max → SpanFace P G g p T S W

theorem V09_UB_3 : V09_UB_3_stmt := V09_SG_3

theorem V09_UB_3_nonvacuous :
    ∃ P G g p _T _S _W : Std.U64, 0 < P.val ∧ 0 < G.val ∧ (g.val + 1) * P.val ≤ Std.U64.max ∧
      (p.val + 1) * (P.val * G.val) ≤ Std.U64.max :=
  ⟨32#u64, 16#u64, 15#u64, 1#u64, 1144#u64, 16#u64, 128#u64, by simp, by simp,
    by simp [U64.max_eq], by simp [U64.max_eq]⟩

def V09_UB_4_stmt : Prop :=
  ∀ P G T S W : Std.U64, 0 < P.val → 0 < G.val → P.val * G.val ≤ Std.U64.max →
    kvStacked (luxC P.val G.val) 2 (T.val - S.val - W.val) ≤ Std.U64.max → CountFace P G T S W

theorem V09_UB_4 : V09_UB_4_stmt := V09_SG_4

theorem V09_UB_4_nonvacuous :
    ∃ P G T S W : Std.U64, 0 < P.val ∧ 0 < G.val ∧ P.val * G.val ≤ Std.U64.max ∧
      kvStacked (luxC P.val G.val) 2 (T.val - S.val - W.val) ≤ Std.U64.max :=
  ⟨32#u64, 16#u64, 1144#u64, 16#u64, 128#u64, by simp, by simp, by simp [U64.max_eq], by
    rw [kvStacked_two]; simp [unitsDone, Cle_one, Cle_two, luxC, U64.max_eq]⟩

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "V09-SG-1", decl := ``V09_SG_1, stmt? := ``V09_SG_1_stmt,
    nonvacuous? := ``V09_SG_1_nonvacuous, status := .proved,
    source := "photon_semigroup_kv.py:400-471 (append), 242-248 (defaults)",
    note := "Counting model of append (flushAppend, with its early returns); stored K/V and \
      positions are not modelled. Rust link: flushed_tokens + units_done_l1. The Rust state \
      machine (semigroup_sm, R3) is not extracted yet." },
  { id := "V09-SG-2", decl := ``V09_SG_2, stmt? := ``V09_SG_2_stmt,
    nonvacuous? := ``V09_SG_2_nonvacuous, status := .proved,
    source := "photon_semigroup_kv.py:438-471, 185-200; Photon/Bridge.lean unitOf, parent, luxParent",
    note := "Holds for every u64 t and b, not only t < n_flushed / the full-parent prefix." },
  { id := "V09-SG-3", decl := ``V09_SG_3, stmt? := ``V09_SG_3_stmt,
    nonvacuous? := ``V09_SG_3_nonvacuous, status := .proved,
    source := "photon_semigroup_kv.py:438-471, 185-200; Photon/Bridge.lean span0, span0_succ, \
      biUnion_span0" },
  { id := "V09-SG-4", decl := ``V09_SG_4, stmt? := ``V09_SG_4_stmt,
    nonvacuous? := ``V09_SG_4_nonvacuous, status := .proved,
    source := "photon_semigroup_kv.py:438-471, 185-200, 325-328; Photon/Bridge.lean unitsDone, \
      kvStacked, kvTop",
    note := "Counts only; whether parents are materialized (num_blocks >= 2G) and the remainder \
      parent are Tier 2 (V09-SG-5). Vector: tv_v09_16_16." },
  { id := "V09-UB-1", decl := ``V09_UB_1, stmt? := ``V09_UB_1_stmt,
    nonvacuous? := ``V09_UB_1_nonvacuous, status := .proved,
    source := "upper_bound_kv.py:351-426 (append), 226-232 (defaults)",
    note := "Same counting model as V09-SG-1 with C := page_size." },
  { id := "V09-UB-2", decl := ``V09_UB_2, stmt? := ``V09_UB_2_stmt,
    nonvacuous? := ``V09_UB_2_nonvacuous, status := .proved,
    source := "upper_bound_kv.py:390-426, 112-115; Photon/Bridge.lean tv_luxC, tv_kv_lux",
    note := "V09-SG-2 statement for C = (page_size, parent_group)." },
  { id := "V09-UB-3", decl := ``V09_UB_3, stmt? := ``V09_UB_3_stmt,
    nonvacuous? := ``V09_UB_3_nonvacuous, status := .proved,
    source := "upper_bound_kv.py:390-426, 112-115; Photon/Bridge.lean span0_succ, biUnion_span0",
    note := "V09-SG-3 statement for C = (page_size, parent_group)." },
  { id := "V09-UB-4", decl := ``V09_UB_4, stmt? := ``V09_UB_4_stmt,
    nonvacuous? := ``V09_UB_4_nonvacuous, status := .proved,
    source := "upper_bound_kv.py:390-426, 112-115, 285-288; Photon/Bridge.lean tv_kv_lux",
    note := "Counts only; parent materialization (num_pages >= 4G) and the remainder parent are \
      Tier 2 (V09-UB-5)." }
]

end Lux.Refine.Bridge

import Lux.Rust.LuxVerifiedCore
import Lux.Refine.Bridge
import Lux.Exec.PhotonSemigroup
import Lux.Exec.UpperBound
import Lux.Exec.Mtp
import Lux.Exec.Gqa
import Lux.Exec.SpecDecode

/-!
# `Lux.Refine.V09`: Rust `lux-verified-core::state_machine` ↔ `Lux.Exec.*` (R3-Refine-B)

Refinement proofs connecting the Charon + Aeneas extraction of
`crates/lux-verified-core/src/state_machine.rs` (`Lux.Rust.state_machine.*`) to the executable
specifications in `Lux.Refine.Bridge` and `Lux.Exec.{PhotonSemigroup,UpperBound,Mtp,Gqa,SpecDecode}`:

1. **Common arithmetic & conversion bridges**: `add_u64`, `mul_u64`, `add_usize`, `mul_usize`,
   `min_u64`, `max_u64`, `min_i64`, `ceil_div_u64`, `Fixes` (`fixes_fixed`, `fixes_python`).
2. **PhotonSemigroup**: flush state machine (`ps_flush_init`, `ps_flush_append` ↔ `Bridge.FlushSt`
   / `Bridge.flushAppend` + `FlushInv`), remainder parent count (`ps_parent_count`), dual-slot mass
   conservation (`ps_is_dual`, `ps_slots_per_block`, `ps_bg_mass`, `ps_peak_mass`, `ps_tile_blocks`),
   routing/dispatch branch selectors (`ps_cfg_default`, `ps_dispatch`, `ps_route` guards & early
   branches), and causal visibility predicates (`seg_visible`, `is_non_decreasing`,
   `seg_monotonic_ok`).
3. **UpperBound**: parent count (`num_parents`, `n_par_sel`, `parent_groups`), routing/dispatch
   branch selectors & threshold predicates (`ub_dispatch`, `ub_route` guards & early branches).
4. **MTP**: `mtp_reset`, `mtp_set_range`, `mtp_ingest` (`kv_len ≤ kv_cap` and `Inv`),
   `mtp_propose` (`v09MtpZeroCommit` guard, exact rollback, and `Inv`), `mtp_check_inv`,
   `mtp_ingest_visible`, `mtp_step_visible`.
5. **GQA**: `gqa_fold`, `gqa_unfold`, round-trip bijection, and `gqa_verify_visible`.
6. **SpecDecode**: `verify_greedy`, `cut_eos`, and `accept_greedy` step refinement.
-/

open Aeneas Aeneas.Std Result
open Lux.Rust
open Lux.Refine.Bridge (RetU64 eq_ok_of_spec rMax_div_lt_iff FlushSt flushAppend FlushInv
  flushInv_append)

namespace Lux.Refine.V09

/-! ## 1. Common arithmetic helpers and type bridges -/

@[simp]
private theorem vec_deref_val {α : Type} (v : alloc.vec.Vec α) :
    (alloc.vec.Vec.deref v).val = v.val := by
  simp [alloc.vec.Vec.deref]

private theorem cast_usize_u64_val (x : Std.Usize) : (UScalar.cast .U64 x).val = x.val := by
  have hx : x.val ≤ UScalar.max .U64 := by
    have hb := x.hBounds
    rw [UScalar.max]
    rcases System.Platform.numBits_eq with h | h <;>
      simp only [UScalarTy.numBits, h] at hb ⊢ <;> omega
  have hs := UScalar.cast_inBounds_spec .U64 x hx
  simp only [lift, WP.spec_ok] at hs
  exact hs

private theorem hcast_usize_i64_val (x : Std.Usize) (h : (x.val : ℤ) ≤ Std.I64.max) :
    (UScalar.hcast .I64 x).val = (x.val : ℤ) := by
  have hx : (x.val : ℤ) ≤ IScalar.max .I64 := by
    rw [IScalar.max]; rw [I64.max_eq] at h; simpa [IScalarTy.numBits] using h
  have hs := UScalar.hcast_inBounds_spec .I64 x hx
  simp only [lift, WP.spec_ok] at hs
  exact hs

private theorem hcast_i64_max_u64_val :
    ((IScalar.hcast .U64 core.num.I64.MAX).val : ℤ) = Std.I64.max := by
  have h1 : core.num.I64.MAX.val = Std.I64.max := by
    simp [core.num.I64.MAX, I64.max_eq, I64.rMax]
  have h2 : 0 ≤ core.num.I64.MAX.val ∧ core.num.I64.MAX.val ≤ (UScalar.max .U64 : ℤ) := by
    rw [h1, I64.max_eq, UScalar.max]
    simp only [UScalarTy.numBits]
    omega
  have hs := IScalar.hcast_inBounds_spec .U64 core.num.I64.MAX h2
  simp only [lift, WP.spec_ok, h1] at hs
  exact hs

private theorem usize_le_iff (a b : Std.Usize) : a ≤ b ↔ a.val ≤ b.val := by
  constructor <;> intro h <;> scalar_tac

theorem add_u64_ok (a b : Std.U64) (h : a.val + b.val ≤ Std.U64.max) :
    RetU64 (state_machine.add_u64 a b) (a.val + b.val) := by
  have hs : state_machine.add_u64 a b ⦃ o => ∃ r : Std.U64, o = some r ∧ r.val = a.val + b.val ⦄ := by
    unfold state_machine.add_u64
    step* <;> simp_all only [U64.rMax, UScalar.ofNatCore_val_eq] <;> scalar_tac
  obtain ⟨_, hx, r, rfl, hr⟩ := eq_ok_of_spec hs
  exact ⟨r, hx, hr⟩

theorem add_u64_none (a b : Std.U64) (h : Std.U64.max < a.val + b.val) :
    state_machine.add_u64 a b = ok none := by
  have hs : state_machine.add_u64 a b ⦃ o => o = none ⦄ := by
    unfold state_machine.add_u64
    step* <;> simp_all only [U64.rMax, UScalar.ofNatCore_val_eq] <;> scalar_tac
  obtain ⟨_, hx, rfl⟩ := eq_ok_of_spec hs
  exact hx

theorem mul_u64_ok (a b : Std.U64) (h : a.val * b.val ≤ Std.U64.max) :
    RetU64 (state_machine.mul_u64 a b) (a.val * b.val) := by
  have hs : state_machine.mul_u64 a b ⦃ o => ∃ r : Std.U64, o = some r ∧ r.val = a.val * b.val ⦄ := by
    unfold state_machine.mul_u64
    step*
    have hb : 0 < b.val := by scalar_tac
    have : i.val < a.val := by scalar_tac
    rw [i_post, rMax_div_lt_iff hb] at this
    omega
  obtain ⟨_, hx, r, rfl, hr⟩ := eq_ok_of_spec hs
  exact ⟨r, hx, hr⟩

theorem mul_u64_none (a b : Std.U64) (h : Std.U64.max < a.val * b.val) :
    state_machine.mul_u64 a b = ok none := by
  have hs : state_machine.mul_u64 a b ⦃ o => o = none ⦄ := by
    unfold state_machine.mul_u64
    step*
    have hb : 0 < b.val := by scalar_tac
    have : ¬ i.val < a.val := by scalar_tac
    rw [i_post, rMax_div_lt_iff hb] at this
    omega
  obtain ⟨_, hx, rfl⟩ := eq_ok_of_spec hs
  exact hx

theorem add_usize_ok (a b : Std.Usize) (h : a.val + b.val ≤ Std.Usize.max) :
    ∃ r : Std.Usize, state_machine.add_usize a b = ok (some r) ∧ r.val = a.val + b.val := by
  have hs : state_machine.add_usize a b
      ⦃ o => ∃ r : Std.Usize, o = some r ∧ r.val = a.val + b.val ⦄ := by
    unfold state_machine.add_usize
    step*
  obtain ⟨_, hx, r, rfl, hr⟩ := eq_ok_of_spec hs
  exact ⟨r, hx, hr⟩

theorem add_usize_none (a b : Std.Usize) (h : Std.Usize.max < a.val + b.val) :
    state_machine.add_usize a b = ok none := by
  have hs : state_machine.add_usize a b ⦃ o => o = none ⦄ := by
    unfold state_machine.add_usize
    step*
  obtain ⟨_, hx, rfl⟩ := eq_ok_of_spec hs
  exact hx

theorem mul_usize_ok (a b : Std.Usize) (h : a.val * b.val ≤ Std.Usize.max) :
    ∃ r : Std.Usize, state_machine.mul_usize a b = ok (some r) ∧ r.val = a.val * b.val := by
  have hs : state_machine.mul_usize a b
      ⦃ o => ∃ r : Std.Usize, o = some r ∧ r.val = a.val * b.val ⦄ := by
    unfold state_machine.mul_usize
    step*
    have hb : 0 < b.val := by scalar_tac
    have : i.val < a.val := by scalar_tac
    rw [i_post, Nat.div_lt_iff_lt_mul hb] at this
    omega
  obtain ⟨_, hx, r, rfl, hr⟩ := eq_ok_of_spec hs
  exact ⟨r, hx, hr⟩

theorem min_u64_refines (a b : Std.U64) :
    ∃ r : Std.U64, state_machine.min_u64 a b = ok r ∧ r.val = min a.val b.val := by
  unfold state_machine.min_u64
  by_cases h : a < b
  · rw [ite_eq_left h]; refine ⟨a, rfl, ?_⟩; scalar_tac
  · rw [ite_eq_right h]; refine ⟨b, rfl, ?_⟩; scalar_tac

theorem max_u64_refines (a b : Std.U64) :
    ∃ r : Std.U64, state_machine.max_u64 a b = ok r ∧ r.val = max a.val b.val := by
  unfold state_machine.max_u64
  by_cases h : a > b
  · rw [ite_eq_left h]; refine ⟨a, rfl, ?_⟩; scalar_tac
  · rw [ite_eq_right h]; refine ⟨b, rfl, ?_⟩; scalar_tac

theorem min_i64_refines (a b : Std.I64) :
    ∃ r : Std.I64, state_machine.min_i64 a b = ok r ∧ r.val = min a.val b.val := by
  unfold state_machine.min_i64
  by_cases h : a < b
  · rw [ite_eq_left h]; refine ⟨a, rfl, ?_⟩; scalar_tac
  · rw [ite_eq_right h]; refine ⟨b, rfl, ?_⟩; scalar_tac

theorem ceil_div_nat_eq (n d : ℕ) (hd : 0 < d) :
    (if n % d = 0 then n / d else n / d + 1) = (n + d - 1) / d := by
  have hdm := Nat.div_add_mod n d
  have hml := Nat.mod_lt n hd
  have he : n + d - 1 = (n % d + d - 1) + d * (n / d) := by omega
  rw [he, Nat.add_mul_div_left _ _ hd]
  split
  · next h0 =>
    have h1 : (n % d + d - 1) / d = 0 := Nat.div_eq_of_lt (by omega)
    omega
  · next h0 =>
    have h1 : (n % d + d - 1) / d = 1 := by
      apply Nat.le_antisymm
      · exact Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul hd).mpr (by omega))
      · exact (Nat.le_div_iff_mul_le hd).mpr (by omega)
    omega

theorem ceil_div_u64_zero (n d : Std.U64) (h : d.val = 0) :
    state_machine.ceil_div_u64 n d = ok none := by
  unfold state_machine.ceil_div_u64
  rw [ite_eq_left (by scalar_tac)]

/-- `ceil_div_u64` never overflows for any `d > 0`: if `d = 1` the remainder is `0` so `+ 1` is
skipped; if `d ≥ 2` then `n / d ≤ U64.max / 2`, so `n / d + 1 ≤ U64.max`. -/
theorem ceil_div_u64_ok (n d : Std.U64) (hd : 0 < d.val) :
    RetU64 (state_machine.ceil_div_u64 n d) ((n.val + d.val - 1) / d.val) := by
  unfold state_machine.ceil_div_u64
  rw [ite_eq_right (by scalar_tac)]
  have hq : ∃ q : Std.U64, n / d = ok q ∧ q.val = n.val / d.val := by
    have hs : n / d ⦃ q => q.val = n.val / d.val ⦄ := by step*
    exact eq_ok_of_spec hs
  obtain ⟨q, hq, hqv⟩ := hq
  have hr : ∃ r : Std.U64, n % d = ok r ∧ r.val = n.val % d.val := by
    have hs : n % d ⦃ r => r.val = n.val % d.val ⦄ := by step*
    exact eq_ok_of_spec hs
  obtain ⟨r, hr, hrv⟩ := hr
  simp only [hq, hr, bind_ok]
  rw [← ceil_div_nat_eq n.val d.val hd]
  by_cases h0 : r = 0#u64
  · rw [ite_eq_left h0]
    have hmod0 : n.val % d.val = 0 := by scalar_tac
    rw [ite_eq_left hmod0]
    exact ⟨q, rfl, hqv⟩
  · rw [ite_eq_right h0]
    have hmodne : n.val % d.val ≠ 0 := by scalar_tac
    rw [ite_eq_right hmodne]
    have hd2 : 2 ≤ d.val := by
      by_contra hlt
      have hd1 : d.val = 1 := by omega
      rw [hd1, Nat.mod_one] at hmodne
      exact hmodne rfl
    have hle : q.val + (1#u64).val ≤ Std.U64.max := by
      have hn : n.val ≤ Std.U64.max := by scalar_tac
      have hdiv : n.val / d.val ≤ Std.U64.max / 2 :=
        Nat.le_trans (Nat.div_le_div_right hn) (Nat.div_le_div_left hd2 (by decide))
      have hmax : Std.U64.max = 18446744073709551615 := U64.max_eq
      rw [hqv]; simp only [UScalar.ofNatCore_val_eq]; omega
    obtain ⟨res, hres, hresv⟩ := add_u64_ok q 1#u64 hle
    exact ⟨res, hres, by rw [hresv, hqv]; simp⟩

/-- Bridge from Rust `state_machine.Fixes` to `Lux.Contract.Divergence.Fixes`. -/
def toExecFixes (f : state_machine.Fixes) : Lux.Contract.Divergence.Fixes
  | .v09ParentBeamDup => f.v09_parent_beam_dup
  | .v09MtpZeroCommit => f.v09_mtp_zero_commit
  | .v09TopKInvalid => f.v09_top_k_invalid
  | .v09NonMonotonicPos => f.v09_non_monotonic_pos
  | .eosInAccepted => f.eos_in_accepted
  | .refreshOverrun => f.refresh_overrun
  | .budgetFloor => f.budget_floor
  | _ => false

theorem fixes_fixed_refines :
    ∃ f, state_machine.fixes_fixed = ok f ∧
      (∀ d : Lux.Contract.Divergence.DivId,
        d = .v09ParentBeamDup ∨ d = .v09MtpZeroCommit ∨ d = .v09TopKInvalid ∨
        d = .v09NonMonotonicPos ∨ d = .eosInAccepted ∨ d = .refreshOverrun ∨
        d = .budgetFloor → toExecFixes f d = Lux.Contract.Divergence.fixed d) := by
  refine ⟨_, rfl, ?_⟩
  intro d hd
  rcases hd with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl

theorem fixes_python_refines :
    ∃ f, state_machine.fixes_python = ok f ∧
      toExecFixes f = Lux.Contract.Divergence.python := by
  refine ⟨_, rfl, ?_⟩
  funext d
  cases d <;> rfl

/-- Bridge from Rust `state_machine.BgMode` to `Lux.Exec.PhotonSemigroup.BgMode`. -/
def toExecBgMode : state_machine.BgMode → Lux.Exec.PhotonSemigroup.BgMode
  | .None => .none
  | .Jensen => .jensen
  | .Cumulant => .cumulant

/-- Bridge from Rust `state_machine.PsCfg` to `Lux.Exec.PhotonSemigroup.Cfg`. -/
def toExecPsCfg (c : state_machine.PsCfg) : Lux.Exec.PhotonSemigroup.Cfg :=
  { G := c.g.val
    beam := c.beam.val
    hierMin := c.hier_min.val
    useHier := c.use_hier
    dropRaw := c.drop_raw
    bg := toExecBgMode c.bg }

/-- Bridge from Rust `state_machine.SegKind` to `Lux.Exec.UpperBound.SegKind`. -/
def toExecSegKind : state_machine.SegKind → Lux.Exec.UpperBound.SegKind
  | .Tok => .tok
  | .Tile => .tile
  | .Summ => .summ

/-- Bridge from Rust `state_machine.Seg` to `Lux.Exec.UpperBound.Seg`. -/
def toExecSeg (s : state_machine.Seg) : Lux.Exec.UpperBound.Seg :=
  { kind := toExecSegKind s.kind, pos := s.pos.val.map (·.val) }

/-- Bridge from Rust `state_machine.PsFlushState` to `Lux.Refine.Bridge.FlushSt`. -/
def toFlushSt (s : state_machine.PsFlushState) : FlushSt :=
  { total := s.total.val, sink := s.sink.val, blocks := s.blocks.val, tail := s.tail.val }

/-- Bridge from Rust `state_machine.MtpState` to `Lux.Exec.Mtp.MtpSt`. -/
def toExecMtpSt (s : state_machine.MtpState) : Lux.Exec.Mtp.MtpSt :=
  { cap := s.cap.val, kvLen := s.kv_len.val, valid := s.valid.val }

/-- Bridge from Rust `state_machine.MtpErr` (non-overflow) to `Lux.Exec.Mtp.Err`. -/
def toExecMtpErr : state_machine.MtpErr → Option Lux.Exec.Mtp.Err
  | .ValueError => some .valueError
  | .ZeroK => some .zeroK
  | .Overflow => none

/-- Bridge from Rust `state_machine.RouteErr` (non-overflow) to `Lux.Exec.UpperBound.Err`. -/
def toExecRouteErr : state_machine.RouteErr → Option Lux.Exec.UpperBound.Err
  | .ValueError => some .valueError
  | .IndexError => some .indexError
  | .RuntimeError => some .runtimeError
  | .ParentBeam => some .parentBeam
  | .TopKInvalid => some .topKInvalid
  | .NonMonotonic => some .nonMonotonic
  | .Overflow => none

/-! ## 2. PhotonSemigroup Refinement -/

/-! ### 2a. Flush state machine (`ps_flush_init`, `ps_flush_append` ↔ `FlushSt` / `flushAppend`) -/

theorem ps_flush_init_refines (C S W : ℕ) :
    ∃ s, state_machine.ps_flush_init = ok s ∧
      toFlushSt s = ⟨0, 0, 0, 0⟩ ∧
      (0 < C → FlushInv C S W (toFlushSt s)) := by
  refine ⟨_, rfl, rfl, fun hC => ?_⟩
  simp only [toFlushSt, FlushInv, UScalar.ofNatCore_val_eq]
  omega

theorem ps_flush_append_zero_block (sink_cap recent_window : Std.U64)
    (s : state_machine.PsFlushState) (t : Std.U64) :
    state_machine.ps_flush_append 0#u64 sink_cap recent_window s t = ok none := by
  unfold state_machine.ps_flush_append
  simp

theorem ps_flush_append_refines
    (block_size sink_cap recent_window : Std.U64)
    (s : state_machine.PsFlushState) (t : Std.U64)
    (hC : 0 < block_size.val)
    (hTot : s.total.val + t.val ≤ Std.U64.max)
    (hSink : s.sink.val + min (sink_cap.val - s.sink.val) t.val ≤ Std.U64.max)
    (hTail : s.tail.val + (t.val - min (sink_cap.val - s.sink.val) t.val) ≤ Std.U64.max)
    (hBlk : s.blocks.val +
      (s.tail.val + (t.val - min (sink_cap.val - s.sink.val) t.val) - recent_window.val) /
        block_size.val ≤ Std.U64.max) :
    ∃ s' : state_machine.PsFlushState,
      state_machine.ps_flush_append block_size sink_cap recent_window s t = ok (some s') ∧
      toFlushSt s' = flushAppend block_size.val sink_cap.val recent_window.val (toFlushSt s) t.val := by
  unfold state_machine.ps_flush_append
  rw [ite_eq_right (by scalar_tac)]
  by_cases ht0 : t = 0#u64
  · rw [ite_eq_left ht0]
    refine ⟨s, rfl, ?_⟩
    have htv : t.val = 0 := by scalar_tac
    simp [flushAppend, htv]
  · rw [ite_eq_right ht0]
    have htv : t.val ≠ 0 := by scalar_tac
    obtain ⟨v, hv, hvv⟩ := add_u64_ok s.total t hTot
    simp only [hv, bind_ok]
    have hsr : ∃ sr : Std.U64,
        (if sink_cap > s.sink then sink_cap - s.sink else ok 0#u64) = ok sr ∧
        sr.val = sink_cap.val - s.sink.val := by
      by_cases hgt : sink_cap > s.sink
      · rw [ite_eq_left hgt]
        have hs : sink_cap - s.sink ⦃ sr => sr.val = sink_cap.val - s.sink.val ⦄ := by step*
        exact eq_ok_of_spec hs
      · rw [ite_eq_right hgt]
        refine ⟨0#u64, rfl, ?_⟩; scalar_tac
    obtain ⟨sr, hsr, hsrv⟩ := hsr
    simp only [hsr, bind_ok]
    have htk : ∃ tk : Std.U64,
        (if sr < t then ok sr else ok t) = ok tk ∧
        tk.val = min (sink_cap.val - s.sink.val) t.val := by
      by_cases hlt : sr < t
      · rw [ite_eq_left hlt]; refine ⟨sr, rfl, ?_⟩; scalar_tac
      · rw [ite_eq_right hlt]; refine ⟨t, rfl, ?_⟩; scalar_tac
    obtain ⟨tk, htk, htkv⟩ := htk
    simp only [htk, bind_ok]
    obtain ⟨v1, hv1, hv1v⟩ := add_u64_ok s.sink tk (by rw [htkv]; exact hSink)
    simp only [hv1, bind_ok]
    have hrem : ∃ rem : Std.U64, t - tk = ok rem ∧ rem.val = t.val - tk.val := by
      have hs : t - tk ⦃ rem => rem.val = t.val - tk.val ⦄ := by step*
      exact eq_ok_of_spec hs
    obtain ⟨rem, hrem, hremv⟩ := hrem
    simp only [hrem, bind_ok]
    by_cases hrem0 : rem = 0#u64
    · rw [ite_eq_left hrem0]
      refine ⟨{ s with total := v, sink := v1 }, rfl, ?_⟩
      have hre0 : t.val - min (sink_cap.val - s.sink.val) t.val = 0 := by scalar_tac
      simp only [toFlushSt, flushAppend, htv, ↓reduceIte, hre0, hvv, hv1v, htkv]
    · rw [ite_eq_right hrem0]
      have hrene : t.val - min (sink_cap.val - s.sink.val) t.val ≠ 0 := by scalar_tac
      obtain ⟨v2, hv2, hv2v⟩ := add_u64_ok s.tail rem (by rw [hremv, htkv]; exact hTail)
      simp only [hv2, bind_ok]
      have hav : ∃ avail : Std.U64,
          (if v2 > recent_window then v2 - recent_window else ok 0#u64) = ok avail ∧
          avail.val = v2.val - recent_window.val := by
        by_cases hgt : v2 > recent_window
        · rw [ite_eq_left hgt]
          have hs : v2 - recent_window ⦃ av => av.val = v2.val - recent_window.val ⦄ := by step*
          exact eq_ok_of_spec hs
        · rw [ite_eq_right hgt]
          refine ⟨0#u64, rfl, ?_⟩; scalar_tac
      obtain ⟨avail, hav, havv⟩ := hav
      simp only [hav, bind_ok]
      have hnn : ∃ n_new : Std.U64,
          avail / block_size = ok n_new ∧ n_new.val = avail.val / block_size.val := by
        have hs : avail / block_size ⦃ nn => nn.val = avail.val / block_size.val ⦄ := by step*
        exact eq_ok_of_spec hs
      obtain ⟨n_new, hnn, hnnv⟩ := hnn
      simp only [hnn, bind_ok]
      obtain ⟨v3, hv3, hv3v⟩ := add_u64_ok s.blocks n_new (by
        rw [hnnv, havv, hv2v, hremv, htkv]; exact hBlk)
      simp only [hv3, bind_ok]
      have hfl_le : n_new.val * block_size.val ≤ v2.val := by
        rw [hnnv]
        exact le_trans (Nat.div_mul_le_self avail.val block_size.val) (by omega)
      have hfl : ∃ flushed : Std.U64,
          n_new * block_size = ok flushed ∧ flushed.val = n_new.val * block_size.val := by
        have hs : n_new * block_size ⦃ fl => fl.val = n_new.val * block_size.val ⦄ := by step*
        exact eq_ok_of_spec hs
      obtain ⟨flushed, hfl, hflv⟩ := hfl
      simp only [hfl, bind_ok]
      have htn : ∃ tail_new : Std.U64,
          v2 - flushed = ok tail_new ∧ tail_new.val = v2.val - flushed.val := by
        have hs : v2 - flushed ⦃ tn => tn.val = v2.val - flushed.val ⦄ := by step*
        exact eq_ok_of_spec hs
      obtain ⟨tail_new, htn, htnv⟩ := htn
      simp only [htn, bind_ok]
      refine ⟨{ total := v, sink := v1, blocks := v3, tail := tail_new }, rfl, ?_⟩
      simp only [toFlushSt, flushAppend, htv, hrene, ↓reduceIte, hvv, hv1v, hv3v, htnv,
        hflv, hnnv, havv, hv2v, hremv, htkv]

theorem ps_flush_append_preserves_inv
    (block_size sink_cap recent_window : Std.U64)
    (s s' : state_machine.PsFlushState) (t : Std.U64)
    (hC : 0 < block_size.val)
    (hInv : FlushInv block_size.val sink_cap.val recent_window.val (toFlushSt s))
    (hTot : s.total.val + t.val ≤ Std.U64.max)
    (hSink : s.sink.val + min (sink_cap.val - s.sink.val) t.val ≤ Std.U64.max)
    (hTail : s.tail.val + (t.val - min (sink_cap.val - s.sink.val) t.val) ≤ Std.U64.max)
    (hBlk : s.blocks.val +
      (s.tail.val + (t.val - min (sink_cap.val - s.sink.val) t.val) - recent_window.val) /
        block_size.val ≤ Std.U64.max)
    (hStep : state_machine.ps_flush_append block_size sink_cap recent_window s t = ok (some s')) :
    FlushInv block_size.val sink_cap.val recent_window.val (toFlushSt s') := by
  obtain ⟨s'', hs'', heq⟩ := ps_flush_append_refines block_size sink_cap recent_window s t
    hC hTot hSink hTail hBlk
  rw [hStep] at hs''
  simp only [ok.injEq, Option.some.injEq] at hs''
  subst hs''
  rw [heq]
  exact flushInv_append hC hInv t.val

/-! ### 2b. Remainder parent count (`ps_parent_count`) -/

theorem ps_parent_count_zero (num_blocks : Std.U64) :
    state_machine.ps_parent_count num_blocks 0#u64 = ok none := by
  unfold state_machine.ps_parent_count
  simp

theorem ps_parent_count_active_refines (num_blocks parent_group : Std.U64)
    (hG : 0 < parent_group.val)
    (h2G : 2 * parent_group.val ≤ Std.U64.max)
    (hActive : 2 * parent_group.val ≤ num_blocks.val) :
    RetU64 (state_machine.ps_parent_count num_blocks parent_group)
      (Lux.Exec.UpperBound.numParents num_blocks.val parent_group.val) := by
  unfold state_machine.ps_parent_count
  rw [ite_eq_right (by scalar_tac)]
  obtain ⟨mb, hmb, hmbv⟩ := mul_u64_ok 2#u64 parent_group (by simpa using h2G)
  simp only [hmb, bind_ok]
  rw [ite_eq_left (by simp only [UScalar.ofNatCore_val_eq] at hmbv; scalar_tac)]
  rw [Lux.Exec.UpperBound.parentGroups_length num_blocks.val parent_group.val hG (by omega)]
  exact ceil_div_u64_ok num_blocks parent_group hG

theorem ps_parent_count_below_threshold (num_blocks parent_group : Std.U64)
    (hG : 0 < parent_group.val)
    (h2G : 2 * parent_group.val ≤ Std.U64.max)
    (hBelow : num_blocks.val < 2 * parent_group.val) :
    RetU64 (state_machine.ps_parent_count num_blocks parent_group) 0 := by
  unfold state_machine.ps_parent_count
  rw [ite_eq_right (by scalar_tac)]
  obtain ⟨mb, hmb, hmbv⟩ := mul_u64_ok 2#u64 parent_group (by simpa using h2G)
  simp only [hmb, bind_ok]
  rw [ite_eq_right (by simp only [UScalar.ofNatCore_val_eq] at hmbv; scalar_tac)]
  exact ⟨0#u64, rfl, rfl⟩

/-! ### 2c. Dual-slot mass conservation and tile blocks -/

theorem ps_is_dual_refines (dual : Bool) (C : Std.U64) :
    state_machine.ps_is_dual dual C = ok (Lux.Exec.PhotonSemigroup.isDual dual C.val) := by
  unfold state_machine.ps_is_dual Lux.Exec.PhotonSemigroup.isDual
  cases dual
  · simp
  · simp only [↓reduceIte, Bool.true_and, ok.injEq]
    apply Bool.eq_iff_iff.mpr
    simp only [decide_eq_true_eq]
    constructor <;> intro h <;> scalar_tac

theorem ps_slots_per_block_refines (dual : Bool) (C : Std.U64) :
    ∃ r : Std.U64, state_machine.ps_slots_per_block dual C = ok r ∧
      r.val = Lux.Exec.PhotonSemigroup.slotsPerBlock dual C.val := by
  unfold state_machine.ps_slots_per_block Lux.Exec.PhotonSemigroup.slotsPerBlock
  rw [ps_is_dual_refines, bind_ok]
  cases Lux.Exec.PhotonSemigroup.isDual dual C.val <;> simp

theorem ps_bg_mass_refines (dual : Bool) (C : Std.U64) :
    ∃ r : Std.U64, state_machine.ps_bg_mass dual C = ok r ∧
      r.val = Lux.Exec.PhotonSemigroup.bgMass dual C.val := by
  unfold state_machine.ps_bg_mass Lux.Exec.PhotonSemigroup.bgMass
  rw [ps_is_dual_refines, bind_ok]
  cases hd : Lux.Exec.PhotonSemigroup.isDual dual C.val
  · simp
  · simp only [↓reduceIte]
    have hC2 : 2 ≤ C.val := by
      unfold Lux.Exec.PhotonSemigroup.isDual at hd
      cases dual <;> simp at hd; exact hd
    rw [ite_eq_left (by scalar_tac)]
    have hs : C - 1#u64 ⦃ r => r.val = C.val - 1 ⦄ := by step*
    obtain ⟨r, hr, hrv⟩ := eq_ok_of_spec hs
    exact ⟨r, hr, by omega⟩

theorem ps_peak_mass_refines (dual : Bool) (C : Std.U64) :
    ∃ r : Std.U64, state_machine.ps_peak_mass dual C = ok r ∧
      r.val = if Lux.Exec.PhotonSemigroup.isDual dual C.val then 1 else 0 := by
  unfold state_machine.ps_peak_mass
  rw [ps_is_dual_refines, bind_ok]
  cases Lux.Exec.PhotonSemigroup.isDual dual C.val <;> simp

/-- Dual-slot mass conservation directly on the extracted Rust functions (`ps_bg_mass` +
`ps_peak_mass` = `C`), matching `Lux.Exec.PhotonSemigroup.slots_spec`. -/
theorem ps_dual_slot_mass_conservation (dual : Bool) (C : Std.U64) :
    ∃ bg pk : Std.U64,
      state_machine.ps_bg_mass dual C = ok bg ∧
      state_machine.ps_peak_mass dual C = ok pk ∧
      bg.val + pk.val = C.val := by
  obtain ⟨bg, hbg, hbgv⟩ := ps_bg_mass_refines dual C
  obtain ⟨pk, hpk, hpkv⟩ := ps_peak_mass_refines dual C
  refine ⟨bg, pk, hbg, hpk, ?_⟩
  rw [hbgv, hpkv]
  exact (Lux.Exec.PhotonSemigroup.slots_spec dual C.val 0).1

theorem ps_tile_blocks_zero : state_machine.ps_tile_blocks 0#u64 = ok none := by
  unfold state_machine.ps_tile_blocks; simp

theorem ps_tile_blocks_refines (C : Std.U64) (hC : 0 < C.val) :
    RetU64 (state_machine.ps_tile_blocks C) (Lux.Exec.PhotonSemigroup.tileBlocks C.val) := by
  unfold state_machine.ps_tile_blocks Lux.Exec.PhotonSemigroup.tileBlocks
  rw [ite_eq_right (by scalar_tac)]
  have hd : ∃ q : Std.U64, 4096#u64 / C = ok q ∧ q.val = 4096 / C.val := by
    have hs : 4096#u64 / C ⦃ q => q.val = 4096 / C.val ⦄ := by step*
    exact eq_ok_of_spec hs
  obtain ⟨q, hq, hqv⟩ := hd
  simp only [hq, bind_ok]
  obtain ⟨m, hm, hmv⟩ := max_u64_refines 64#u64 q
  simp only [hm, bind_ok]
  exact ⟨m, rfl, by rw [hmv, hqv]; rfl⟩

/-! ### 2d. PhotonSemigroup config, routing & dispatch branch selectors -/

theorem ps_cfg_default_refines :
    ∃ c, state_machine.ps_cfg_default = ok c ∧
      toExecPsCfg c = ({} : Lux.Exec.PhotonSemigroup.Cfg) := by
  refine ⟨_, rfl, rfl⟩

private theorem bgMode_eq_none_refines (bg : state_machine.BgMode) :
    state_machine.BgMode.Insts.CoreCmpPartialEqBgMode.eq bg state_machine.BgMode.None =
      ok (decide (toExecBgMode bg = .none)) := by
  unfold state_machine.BgMode.Insts.CoreCmpPartialEqBgMode.eq
  cases bg <;> simp only [ok.injEq, toExecBgMode]
  · change decide (1#isize = 0#isize) = false
    rw [decide_eq_false_iff_not]
    intro h
    have hv := congrArg IScalar.val h
    simp at hv
  · change decide (2#isize = 0#isize) = false
    rw [decide_eq_false_iff_not]
    intro h
    have hv := congrArg IScalar.val h
    simp at hv

theorem ps_dispatch_zero_qlen (fixes : state_machine.Fixes) (cfg : state_machine.PsCfg)
    (nb : Std.Usize) (shape : state_machine.AttnShape) (top_k : Option Std.I64)
    (ps ls : Slice Std.I64) (hq : shape.q_len.val = 0) :
    state_machine.ps_dispatch fixes cfg nb shape top_k ps ls = ok (core.result.Result.Ok none) ∧
    ∀ psE lsE, Lux.Exec.PhotonSemigroup.dispatch (toExecFixes fixes) (toExecPsCfg cfg)
      nb.val shape.hq.val shape.hkv.val shape.q_len.val shape.bsz.val shape.rel_bias
      (top_k.map (·.val)) psE lsE = .ok none := by
  constructor
  · unfold state_machine.ps_dispatch; rw [ite_eq_left (by scalar_tac)]
  · intro psE lsE; unfold Lux.Exec.PhotonSemigroup.dispatch; rw [ite_eq_left hq]

theorem ps_dispatch_bad_heads (fixes : state_machine.Fixes) (cfg : state_machine.PsCfg)
    (nb : Std.Usize) (shape : state_machine.AttnShape) (top_k : Option Std.I64)
    (ps ls : Slice Std.I64) (hq : 0 < shape.q_len.val) (hhkv : 0 < shape.hkv.val)
    (hmod : shape.hq.val % shape.hkv.val ≠ 0) :
    state_machine.ps_dispatch fixes cfg nb shape top_k ps ls =
      ok (core.result.Result.Err state_machine.RouteErr.ValueError) ∧
    ∀ psE lsE, Lux.Exec.PhotonSemigroup.dispatch (toExecFixes fixes) (toExecPsCfg cfg)
      nb.val shape.hq.val shape.hkv.val shape.q_len.val shape.bsz.val shape.rel_bias
      (top_k.map (·.val)) psE lsE = .error .valueError := by
  constructor
  · unfold state_machine.ps_dispatch
    rw [ite_eq_right (by scalar_tac), ite_eq_right (by scalar_tac)]
    have hm : ∃ r : Std.U64, shape.hq % shape.hkv = ok r ∧ r.val = shape.hq.val % shape.hkv.val := by
      have hs : shape.hq % shape.hkv ⦃ r => r.val = shape.hq.val % shape.hkv.val ⦄ := by step*
      exact eq_ok_of_spec hs
    obtain ⟨r, hr, hrv⟩ := hm
    simp only [hr, bind_ok]
    rw [ite_eq_left (by scalar_tac)]
  · intro psE lsE
    unfold Lux.Exec.PhotonSemigroup.dispatch
    rw [ite_eq_right (by omega), ite_eq_left hmod]

theorem ps_dispatch_zero_nb (fixes : state_machine.Fixes) (cfg : state_machine.PsCfg)
    (shape : state_machine.AttnShape) (top_k : Option Std.I64) (ps ls : Slice Std.I64)
    (hq : 0 < shape.q_len.val) (hhkv : 0 < shape.hkv.val)
    (hmod : shape.hq.val % shape.hkv.val = 0) :
    state_machine.ps_dispatch fixes cfg 0#usize shape top_k ps ls =
      ok (core.result.Result.Ok (some state_machine.PsBranch.Dense)) ∧
    ∀ psE lsE, Lux.Exec.PhotonSemigroup.dispatch (toExecFixes fixes) (toExecPsCfg cfg)
      0 shape.hq.val shape.hkv.val shape.q_len.val shape.bsz.val shape.rel_bias
      (top_k.map (·.val)) psE lsE = .ok (some .dense) := by
  constructor
  · unfold state_machine.ps_dispatch
    rw [ite_eq_right (by scalar_tac), ite_eq_right (by scalar_tac)]
    have hm : ∃ r : Std.U64, shape.hq % shape.hkv = ok r ∧ r.val = shape.hq.val % shape.hkv.val := by
      have hs : shape.hq % shape.hkv ⦃ r => r.val = shape.hq.val % shape.hkv.val ⦄ := by step*
      exact eq_ok_of_spec hs
    obtain ⟨r, hr, hrv⟩ := hm
    simp only [hr, bind_ok]
    rw [ite_eq_right (by scalar_tac)]
    simp
  · intro psE lsE
    unfold Lux.Exec.PhotonSemigroup.dispatch
    rw [ite_eq_right (by omega), ite_eq_right (by omega)]
    simp

/-- Pure-merged branch selector of `ps_dispatch`: when `drop_raw ∨ top_k = some 0`, returns
`Err ValueError` iff `bg = None` and `Ok (some PureMerged)` otherwise, matching
`Lux.Exec.PhotonSemigroup.dispatch`. -/
theorem ps_dispatch_pure_merged_selector (fixes : state_machine.Fixes) (cfg : state_machine.PsCfg)
    (nb : Std.Usize) (shape : state_machine.AttnShape) (top_k : Option Std.I64)
    (ps ls : Slice Std.I64)
    (hq : 0 < shape.q_len.val) (hhkv : 0 < shape.hkv.val)
    (hmod : shape.hq.val % shape.hkv.val = 0) (hnb : 0 < nb.val)
    (hpm : cfg.drop_raw = true ∨ top_k = some 0#i64) :
    state_machine.ps_dispatch fixes cfg nb shape top_k ps ls =
      ok (if toExecBgMode cfg.bg = .none
          then core.result.Result.Err state_machine.RouteErr.ValueError
          else core.result.Result.Ok (some state_machine.PsBranch.PureMerged)) ∧
    ∀ psE lsE, Lux.Exec.PhotonSemigroup.dispatch (toExecFixes fixes) (toExecPsCfg cfg)
      nb.val shape.hq.val shape.hkv.val shape.q_len.val shape.bsz.val shape.rel_bias
      (top_k.map (·.val)) psE lsE =
      if toExecBgMode cfg.bg = .none then .error .valueError else .ok (some .pureMerged) := by
  have hmod_ok : ∃ r : Std.U64, shape.hq % shape.hkv = ok r ∧ r.val = 0 := by
    have hs : shape.hq % shape.hkv ⦃ r => r.val = shape.hq.val % shape.hkv.val ⦄ := by step*
    obtain ⟨r, hr, hrv⟩ := eq_ok_of_spec hs
    exact ⟨r, hr, by rw [hrv, hmod]⟩
  obtain ⟨r, hr, hrv⟩ := hmod_ok
  constructor
  · unfold state_machine.ps_dispatch
    rw [ite_eq_right (by scalar_tac), ite_eq_right (by scalar_tac)]
    simp only [hr, bind_ok]
    rw [ite_eq_right (by scalar_tac), ite_eq_right (by scalar_tac)]
    rcases hpm with hdrop | hk0
    · cases top_k with
      | none =>
        simp only [bind_ok, hdrop, ↓reduceIte, bgMode_eq_none_refines]
        cases cfg.bg <;> rfl
      | some k =>
        dsimp only
        split <;>
          simp only [bind_ok, hdrop, ↓reduceIte, bgMode_eq_none_refines] <;>
          cases cfg.bg <;> rfl
    · subst hk0
      dsimp only
      split
      · simp only [bind_ok]
        cases cfg.drop_raw <;>
          simp only [Bool.false_eq_true, ↓reduceIte, bgMode_eq_none_refines, bind_ok] <;>
          cases cfg.bg <;> rfl
      · next hne =>
        exfalso
        exact hne (IScalar.eq_of_val_eq (by decide))
  · intro psE lsE
    unfold Lux.Exec.PhotonSemigroup.dispatch
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]
    have hcond : (toExecPsCfg cfg).dropRaw = true ∨ top_k.map (·.val) = some 0 := by
      rcases hpm with h | h
      · exact Or.inl h
      · right; subst h; rfl
    rw [ite_eq_left hcond]
    rfl

/-- Dense branch selector of `ps_dispatch`: when `¬drop_raw` and either `top_k = none` or
`top_k = some k` with `nb ≤ k` (and `nb ≤ I64.max`), returns `Ok (some Dense)`, matching
`Lux.Exec.PhotonSemigroup.dispatch`. -/
theorem ps_dispatch_dense_selector (fixes : state_machine.Fixes) (cfg : state_machine.PsCfg)
    (nb : Std.Usize) (shape : state_machine.AttnShape) (top_k : Option Std.I64)
    (ps ls : Slice Std.I64)
    (hq : 0 < shape.q_len.val) (hhkv : 0 < shape.hkv.val)
    (hmod : shape.hq.val % shape.hkv.val = 0) (hnb : 0 < nb.val)
    (hdrop : cfg.drop_raw = false)
    (hnb_i64 : (nb.val : ℤ) ≤ Std.I64.max)
    (hdense : top_k = none ∨ ∃ k, top_k = some k ∧ (nb.val : ℤ) ≤ k.val) :
    state_machine.ps_dispatch fixes cfg nb shape top_k ps ls =
      ok (core.result.Result.Ok (some state_machine.PsBranch.Dense)) ∧
    ∀ psE lsE, Lux.Exec.PhotonSemigroup.dispatch (toExecFixes fixes) (toExecPsCfg cfg)
      nb.val shape.hq.val shape.hkv.val shape.q_len.val shape.bsz.val shape.rel_bias
      (top_k.map (·.val)) psE lsE = .ok (some .dense) := by
  have hmod_ok : ∃ r : Std.U64, shape.hq % shape.hkv = ok r ∧ r.val = 0 := by
    have hs : shape.hq % shape.hkv ⦃ r => r.val = shape.hq.val % shape.hkv.val ⦄ := by step*
    obtain ⟨r, hr, hrv⟩ := eq_ok_of_spec hs
    exact ⟨r, hr, by rw [hrv, hmod]⟩
  obtain ⟨r, hr, hrv⟩ := hmod_ok
  constructor
  · unfold state_machine.ps_dispatch
    rw [ite_eq_right (by scalar_tac), ite_eq_right (by scalar_tac)]
    simp only [hr, bind_ok]
    rw [ite_eq_right (by scalar_tac), ite_eq_right (by scalar_tac)]
    rcases hdense with rfl | ⟨k, rfl, hge⟩
    · simp [hdrop]
    · dsimp only
      split
      · have h0 : (0#64#iscalar : Std.I64).val = 0 := by decide
        omega
      · simp only [bind_ok, hdrop, Bool.false_eq_true, ↓reduceIte, lift]
        have hnot_gt : ¬ (UScalar.cast .U64 nb > IScalar.hcast .U64 core.num.I64.MAX) := by
          have h1 := cast_usize_u64_val nb
          have h2 := hcast_i64_max_u64_val
          intro hgt
          have hlt : (IScalar.hcast .U64 core.num.I64.MAX).val < (UScalar.cast .U64 nb).val := by
            scalar_tac
          omega
        rw [ite_eq_right hnot_gt]
        have hnot_lt : ¬ (k < UScalar.hcast .I64 nb) := by
          have h1 := hcast_usize_i64_val nb hnb_i64
          intro hlt
          have : k.val < (UScalar.hcast .I64 nb).val := by scalar_tac
          omega
        rw [ite_eq_right hnot_lt]
  · intro psE lsE
    unfold Lux.Exec.PhotonSemigroup.dispatch
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]
    rcases hdense with rfl | ⟨k, rfl, hge⟩
    · simp [toExecPsCfg, hdrop]
    · have hk0 : k.val ≠ 0 := by omega
      simp only [toExecPsCfg, hdrop, Option.map_some, Option.some.injEq, hk0, or_self,
        Bool.false_eq_true, ↓reduceIte]
      rw [ite_eq_right (by omega)]

/-- `ps_route` guards: `v09ParentBeamDup` rejects `beam < 2` with `ParentBeam`. -/
theorem ps_route_parent_beam_guard (fixes : state_machine.Fixes) (cfg : state_machine.PsCfg)
    (force_flat : Bool) (nb : Std.Usize) (top_k : Std.I64) (ps ls : Slice Std.I64)
    (hf : fixes.v09_parent_beam_dup = true) (hb : cfg.beam.val < 2) :
    state_machine.ps_route fixes cfg force_flat nb top_k ps ls =
      ok (core.result.Result.Err state_machine.RouteErr.ParentBeam) ∧
    ∀ psE lsE, Lux.Exec.PhotonSemigroup.route (toExecFixes fixes) (toExecPsCfg cfg)
      force_flat nb.val top_k.val psE lsE = .error .parentBeam := by
  constructor
  · unfold state_machine.ps_route
    rw [ite_eq_left hf, ite_eq_left (by scalar_tac)]
  · intro psE lsE
    unfold Lux.Exec.PhotonSemigroup.route
    rw [ite_eq_left ⟨hf, hb⟩]

/-- `ps_route` guards: `v09TopKInvalid` rejects `top_k < 0` with `TopKInvalid`. -/
theorem ps_route_top_k_invalid_guard (fixes : state_machine.Fixes) (cfg : state_machine.PsCfg)
    (force_flat : Bool) (nb : Std.Usize) (top_k : Std.I64) (ps ls : Slice Std.I64)
    (hnb : fixes.v09_parent_beam_dup = false ∨ 2 ≤ cfg.beam.val)
    (hf : fixes.v09_top_k_invalid = true) (hk : top_k.val < 0) :
    state_machine.ps_route fixes cfg force_flat nb top_k ps ls =
      ok (core.result.Result.Err state_machine.RouteErr.TopKInvalid) ∧
    ∀ psE lsE, Lux.Exec.PhotonSemigroup.route (toExecFixes fixes) (toExecPsCfg cfg)
      force_flat nb.val top_k.val psE lsE = .error .topKInvalid := by
  constructor
  · unfold state_machine.ps_route
    cases hfd : fixes.v09_parent_beam_dup
    · simp only [Bool.false_eq_true, ↓reduceIte, hf]
      rw [ite_eq_left (by scalar_tac)]
    · have hb2 : 2 ≤ cfg.beam.val := hnb.resolve_left (by simp [hfd])
      simp only [↓reduceIte, hf]
      rw [ite_eq_right (by scalar_tac), ite_eq_left (by scalar_tac)]
  · intro psE lsE
    unfold Lux.Exec.PhotonSemigroup.route
    have hnot : ¬ (toExecFixes fixes .v09ParentBeamDup = true ∧ (toExecPsCfg cfg).beam < 2) := by
      rintro ⟨h1, h2⟩
      rcases hnb with h | h <;> simp_all [toExecFixes, toExecPsCfg]; omega
    rw [ite_eq_right hnot, ite_eq_left ⟨hf, hk⟩]

/-- Helper loop spec for filling `[0, n)` in `ps_route_loop0`. -/
theorem ps_route_loop0_refines (nb : Std.Usize) (all : alloc.vec.Vec Std.Usize) (i : Std.Usize)
    (hi : i.val ≤ nb.val)
    (hall : all.val.map (·.val) = List.range i.val) :
    state_machine.ps_route_loop0 nb all i ⦃ res => res.val.map (·.val) = List.range nb.val ⦄ := by
  unfold state_machine.ps_route_loop0
  apply loop.spec_decr_nat
    (measure := fun st => nb.val - st.2.val)
    (inv := fun st => st.2.val ≤ nb.val ∧ st.1.val.map (·.val) = List.range st.2.val)
  · rintro ⟨a, j⟩ ⟨hj, ha⟩
    dsimp only at hj ha ⊢
    unfold state_machine.ps_route_loop0.body
    by_cases hlt : j < nb
    · rw [ite_eq_left hlt]
      have hlen : a.val.length < Std.Usize.max := by
        have h1 : a.val.length = j.val := by
          have := congrArg List.length ha; simp at this; exact this
        scalar_tac
      have hpush : a.push j ⦃ a1 => a1.val = a.val ++ [j] ⦄ := alloc.vec.Vec.push_spec a j hlen
      apply WP.spec_bind hpush
      intro a1 ha1
      have hinc : j + 1#usize ⦃ j1 => j1.val = j.val + 1 ⦄ := by step*
      apply WP.spec_bind hinc
      intro j1 hj1
      simp only [WP.spec_ok]
      refine ⟨⟨by scalar_tac, ?_⟩, by scalar_tac⟩
      rw [ha1, List.map_append, ha, hj1, List.range_succ]; rfl
    · rw [ite_eq_right hlt]
      simp only [WP.spec_ok]
      have heq : j.val = nb.val := by scalar_tac
      rw [ha, heq]
  · exact ⟨hi, hall⟩

/-! ### 2e. Causal visibility predicates (`seg_visible`, `is_non_decreasing`, `seg_monotonic_ok`) -/

theorem seg_visible_refines (prefill : Bool) (min_q qp : Std.U64)
    (seg : state_machine.Seg) (p : Std.U64) :
    state_machine.seg_visible prefill min_q qp seg p =
      ok (Lux.Exec.UpperBound.segVisible prefill min_q.val qp.val (toExecSeg seg) p.val) := by
  unfold state_machine.seg_visible Lux.Exec.UpperBound.segVisible
  cases prefill
  · simp
  · simp only [↓reduceIte, Bool.not_true, Bool.false_or, alloc.vec.Vec.is_empty, bind_ok]
    have hlast : ∃ last : Std.U64,
        (if decide (seg.pos.length = 0) = true then ok 0#u64
         else do
           let i := alloc.vec.Vec.len seg.pos
           let i1 ← i - 1#usize
           alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.U64) seg.pos i1) = ok last ∧
        last.val = (toExecSeg seg).pos.getLastD 0 := by
      by_cases hemp : seg.pos.length = 0
      · rw [ite_eq_left (by simp [hemp])]
        refine ⟨0#u64, rfl, ?_⟩
        have hnil : seg.pos.val = [] := List.eq_nil_of_length_eq_zero hemp
        simp [toExecSeg, hnil]
      · rw [ite_eq_right (by simp [hemp])]
        have hpos : 0 < seg.pos.val.length := Nat.pos_of_ne_zero hemp
        have hs :
            (do
              let i := alloc.vec.Vec.len seg.pos
              let i1 ← i - 1#usize
              alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Std.U64) seg.pos i1)
            ⦃ last => last = seg.pos.val[seg.pos.val.length - 1] ⦄ := by
          step*
        obtain ⟨last, hres, hval⟩ := eq_ok_of_spec hs
        refine ⟨last, hres, ?_⟩
        rw [hval]
        simp only [toExecSeg, List.getLastD_eq_getLast?]
        have hne : (seg.pos.val.map (·.val)) ≠ [] := by
          intro h; apply hemp; have := congrArg List.length h; simpa using this
        rw [List.getLast?_eq_getLast_of_ne_nil hne, Option.getD_some,
          List.getLast_eq_getElem]
        simp
    obtain ⟨last, hlast, hlastv⟩ := hlast
    rw [hlast, bind_ok]
    cases hk : seg.kind <;> simp only [toExecSeg, toExecSegKind, hk] at hlastv ⊢
    · simp only [ok.injEq]
      apply Bool.eq_iff_iff.mpr; simp only [decide_eq_true_eq]
      constructor <;> intro h <;> scalar_tac
    · by_cases hlt : last < min_q
      · rw [ite_eq_left hlt]
        have : last.val < min_q.val := by scalar_tac
        rw [← hlastv]; simp [this]
      · rw [ite_eq_right hlt]
        have hnot : ¬ (last.val < min_q.val) := by scalar_tac
        rw [← hlastv]; simp only [hnot, decide_false, Bool.false_or, ok.injEq]
        apply Bool.eq_iff_iff.mpr; simp only [decide_eq_true_eq]
        constructor <;> intro h <;> scalar_tac
    · simp only [ok.injEq]
      apply Bool.eq_iff_iff.mpr; simp only [decide_eq_true_eq, ← hlastv]
      constructor <;> intro h <;> scalar_tac

theorem seg_visible_tok_refines (prefill : Bool) (min_q qp : Std.U64)
    (pos : alloc.vec.Vec Std.U64) (p : Std.U64) :
    state_machine.seg_visible prefill min_q qp ⟨.Tok, pos⟩ p =
      ok (!prefill || decide (p.val ≤ qp.val)) :=
  seg_visible_refines prefill min_q qp ⟨.Tok, pos⟩ p

theorem seg_visible_summary_refines (prefill : Bool) (min_q qp : Std.U64)
    (pos : alloc.vec.Vec Std.U64) (p : Std.U64) :
    state_machine.seg_visible prefill min_q qp ⟨.Summ, pos⟩ p =
      ok (!prefill || decide ((pos.val.map (·.val)).getLastD 0 ≤ qp.val)) :=
  seg_visible_refines prefill min_q qp ⟨.Summ, pos⟩ p

private theorem monoB_iff_forall (l : List ℕ) :
    Lux.Exec.UpperBound.monoB l = true ↔
      ∀ k : ℕ, (h1 : k + 1 < l.length) → l[k]'(by omega) ≤ l[k + 1]'h1 := by
  induction l with
  | nil => simp [Lux.Exec.UpperBound.monoB]
  | cons a t ih =>
    cases t with
    | nil =>
      simp only [Lux.Exec.UpperBound.monoB, List.tail_cons, List.zip_nil_right, List.all_nil,
        List.length_singleton, true_iff]
      intro k hk; omega
    | cons b t' =>
      simp only [Lux.Exec.UpperBound.monoB, List.tail_cons, List.zip_cons_cons, List.all_cons,
        Bool.and_eq_true, decide_eq_true_eq] at ih ⊢
      rw [ih]
      constructor
      · rintro ⟨hab, hrest⟩ k hk
        cases k with
        | zero => exact hab
        | succ k' => exact hrest k' (by simpa using hk)
      · intro h
        refine ⟨h 0 (by simp), fun k hk => h (k + 1) (by simpa using hk)⟩

private theorem is_non_decreasing_loop_spec (xs : Slice Std.U64) (i : Std.Usize)
    (hi1 : 1 ≤ i.val) (hile : i.val ≤ xs.val.length)
    (hpre : ∀ k : ℕ, (hk : k + 1 < i.val) →
      (xs.val[k]'(by omega)).val ≤ (xs.val[k + 1]'(by omega)).val) :
    state_machine.is_non_decreasing_loop xs i ⦃ b =>
      b = true ↔ ∀ k : ℕ, (hk : k + 1 < xs.val.length) →
        (xs.val[k]'(by omega)).val ≤ (xs.val[k + 1]'hk).val ⦄ := by
  unfold state_machine.is_non_decreasing_loop
  apply loop.spec_decr_nat
    (measure := fun j => xs.val.length - j.val)
    (inv := fun j => 1 ≤ j.val ∧ j.val ≤ xs.val.length ∧
      ∀ (hj : j.val ≤ xs.val.length) (k : ℕ), (hk : k + 1 < j.val) →
        (xs.val[k]'(by omega)).val ≤ (xs.val[k + 1]'(by omega)).val)
  · intro j ⟨hj1, hjle, hjpre⟩
    unfold state_machine.is_non_decreasing_loop.body
    by_cases hlt : j < Slice.len xs
    · rw [ite_eq_left hlt]
      have hjlt : j.val < xs.val.length := by scalar_tac
      have hsub : j - 1#usize ⦃ i2 => i2.val = j.val - 1 ⦄ := by step*
      apply WP.spec_bind hsub
      intro i2 hi2
      have hg1 : Slice.index_usize xs i2 ⦃ i3 => i3 = xs.val[i2.val]'(by scalar_tac) ⦄ := by
        step*
      apply WP.spec_bind hg1
      intro i3 hi3
      have hg2 : Slice.index_usize xs j ⦃ i4 => i4 = xs.val[j.val]'hjlt ⦄ := by
        step*
      apply WP.spec_bind hg2
      intro i4 hi4
      by_cases hgt : i3 > i4
      · rw [ite_eq_left hgt]
        simp only [WP.spec_ok]
        constructor
        · intro hc; cases hc
        · intro hall
          have h1 := hall (j.val - 1) (by omega)
          have hjeq : j.val - 1 + 1 = j.val := by omega
          have hi3' : i3 = xs.val[j.val - 1]'(by omega) := by
            simp only [hi3, hi2]
          have hi4' : i4 = xs.val[j.val - 1 + 1]'(by omega) := by
            simp only [hi4, hjeq]
          rw [← hi3', ← hi4'] at h1
          scalar_tac
      · rw [ite_eq_right hgt]
        have hinc : j + 1#usize ⦃ i5 => i5.val = j.val + 1 ⦄ := by step*
        apply WP.spec_bind hinc
        intro i5 hi5
        simp only [WP.spec_ok]
        refine ⟨⟨by scalar_tac, by scalar_tac, fun _ k hk => ?_⟩, by scalar_tac⟩
        by_cases hkj : k + 1 < j.val
        · exact hjpre hjle k hkj
        · have hkeq : k = j.val - 1 := by scalar_tac
          have hk1eq : k + 1 = j.val := by omega
          have hle : i3.val ≤ i4.val := by scalar_tac
          have hi3' : i3 = xs.val[k]'(by omega) := by simp only [hi3, hi2, hkeq]
          have hi4' : i4 = xs.val[k + 1]'(by omega) := by simp only [hi4, hk1eq]
          rw [← hi3', ← hi4']
          exact hle
    · rw [ite_eq_right hlt]
      simp only [WP.spec_ok]
      have hjeq : j.val = xs.val.length := by scalar_tac
      exact ⟨fun _ k hk => hjpre hjle k (by omega), fun _ => trivial⟩
  · exact ⟨hi1, hile, fun _ => hpre⟩

theorem is_non_decreasing_refines (xs : Slice Std.U64) :
    state_machine.is_non_decreasing xs =
      ok (Lux.Exec.UpperBound.monoB (xs.val.map (·.val))) := by
  have hiff : ∀ b : Bool,
      (b = true ↔ ∀ k : ℕ, (hk : k + 1 < xs.val.length) →
        (xs.val[k]'(by omega)).val ≤ (xs.val[k + 1]'hk).val) →
      b = Lux.Exec.UpperBound.monoB (xs.val.map (·.val)) := by
    intro b hb
    apply Bool.eq_iff_iff.mpr
    rw [hb, monoB_iff_forall]
    simp only [List.length_map, List.getElem_map]
  unfold state_machine.is_non_decreasing
  by_cases hle : Slice.len xs <= 1#usize
  · rw [ite_eq_left hle]
    congr 1
    apply hiff
    simp only [true_iff]
    intro k hk
    have : xs.val.length ≤ 1 := by scalar_tac
    omega
  · rw [ite_eq_right hle]
    have hgt : 1 < xs.val.length := by scalar_tac
    have hs := is_non_decreasing_loop_spec xs 1#usize (by simp)
      (by simp only [UScalar.ofNatCore_val_eq]; omega)
      (fun k hk => by simp at hk)
    obtain ⟨b, hb, hbi⟩ := eq_ok_of_spec hs
    rw [hb, hiff b hbi]

theorem seg_monotonic_ok_refines (seg : state_machine.Seg) :
    state_machine.seg_monotonic_ok seg =
      ok ((toExecSeg seg).kind == .tok || Lux.Exec.UpperBound.monoB (toExecSeg seg).pos) := by
  unfold state_machine.seg_monotonic_ok
  cases hk : seg.kind <;> simp only [toExecSeg, toExecSegKind, hk]
  · rfl
  · change state_machine.is_non_decreasing (alloc.vec.Vec.deref seg.pos) =
      ok (Lux.Exec.UpperBound.monoB (seg.pos.val.map (·.val)))
    rw [is_non_decreasing_refines, vec_deref_val]
  · change state_machine.is_non_decreasing (alloc.vec.Vec.deref seg.pos) =
      ok (Lux.Exec.UpperBound.monoB (seg.pos.val.map (·.val)))
    rw [is_non_decreasing_refines, vec_deref_val]

/-! ## 3. UpperBound Refinement -/

theorem num_parents_zero (n_c : Std.U64) :
    state_machine.num_parents n_c 0#u64 = ok none := by
  unfold state_machine.num_parents; simp

theorem num_parents_refines (n_c g : Std.U64) (hG : 0 < g.val) :
    RetU64 (state_machine.num_parents n_c g) (Lux.Exec.UpperBound.numParents n_c.val g.val) := by
  unfold state_machine.num_parents
  rw [ite_eq_right (by scalar_tac)]
  by_cases hlt : n_c < g
  · rw [ite_eq_left hlt]
    refine ⟨n_c, rfl, ?_⟩
    have hdiv0 : n_c.val / g.val = 0 := Nat.div_eq_of_lt (by scalar_tac)
    simp [Lux.Exec.UpperBound.numParents, Lux.Exec.UpperBound.parentGroups, hdiv0]
  · rw [ite_eq_right hlt]
    rw [Lux.Exec.UpperBound.parentGroups_length n_c.val g.val hG (by scalar_tac)]
    exact ceil_div_u64_ok n_c g hG

theorem n_par_sel_zero (beam n_par k : Std.U64) :
    state_machine.n_par_sel 0#u64 beam n_par k = ok none := by
  unfold state_machine.n_par_sel; simp

theorem n_par_sel_refines (g beam n_par k : Std.U64)
    (hG : 0 < g.val) (h2k : 2 * k.val ≤ Std.U64.max) :
    RetU64 (state_machine.n_par_sel g beam n_par k)
      (Lux.Exec.UpperBound.nParSel g.val beam.val n_par.val k.val) := by
  unfold state_machine.n_par_sel Lux.Exec.UpperBound.nParSel
  rw [ite_eq_right (by scalar_tac)]
  obtain ⟨two_k, htk, htkv⟩ := mul_u64_ok 2#u64 k (by simpa using h2k)
  simp only [htk, bind_ok]
  obtain ⟨need, hneed, hneedv⟩ := ceil_div_u64_ok two_k g hG
  simp only [hneed, bind_ok]
  obtain ⟨mx, hmx, hmxv⟩ := max_u64_refines beam need
  simp only [hmx, bind_ok]
  obtain ⟨mn, hmn, hmnv⟩ := min_u64_refines n_par mx
  simp only [hmn, bind_ok]
  refine ⟨mn, rfl, ?_⟩
  rw [hmnv, hmxv, hneedv, htkv]
  rfl

private theorem parent_groups_loop0_spec (n_c : Std.Usize)
    (out : alloc.vec.Vec (Std.Usize × Std.Usize)) (i : Std.Usize)
    (hi : i.val ≤ n_c.val)
    (hout : out.val.map (fun p => (p.1.val, p.2.val)) = (List.range i.val).map fun k => (k, k + 1)) :
    state_machine.parent_groups_loop0 n_c out i ⦃ res =>
      res.val.map (fun p => (p.1.val, p.2.val)) = (List.range n_c.val).map fun k => (k, k + 1) ⦄ := by
  unfold state_machine.parent_groups_loop0
  apply loop.spec_decr_nat
    (measure := fun st => n_c.val - st.2.val)
    (inv := fun st => st.2.val ≤ n_c.val ∧
      st.1.val.map (fun p => (p.1.val, p.2.val)) = (List.range st.2.val).map fun k => (k, k + 1))
  · rintro ⟨a, j⟩ ⟨hj, ha⟩
    dsimp only at hj ha ⊢
    unfold state_machine.parent_groups_loop0.body
    by_cases hlt : j < n_c
    · rw [ite_eq_left hlt]
      have hlen : a.val.length < Std.Usize.max := by
        have := congrArg List.length ha; simp at this; scalar_tac
      have hinc : j + 1#usize ⦃ j1 => j1.val = j.val + 1 ⦄ := by step*
      apply WP.spec_bind hinc
      intro j1 hj1
      have hpush : a.push (j, j1) ⦃ a1 => a1.val = a.val ++ [(j, j1)] ⦄ :=
        alloc.vec.Vec.push_spec a (j, j1) hlen
      apply WP.spec_bind hpush
      intro a1 ha1
      simp only [WP.spec_ok]
      refine ⟨⟨by scalar_tac, ?_⟩, by scalar_tac⟩
      rw [ha1, List.map_append, ha, hj1, List.range_succ, List.map_append]
      simp only [List.map_cons, List.map_nil, hj1]
    · rw [ite_eq_right hlt]
      simp only [WP.spec_ok]
      have heq : j.val = n_c.val := by scalar_tac
      rw [ha, heq]
  · exact ⟨hi, hout⟩

private theorem parent_groups_loop1_spec (g full : Std.Usize)
    (out : alloc.vec.Vec (Std.Usize × Std.Usize)) (p : Std.Usize)
    (hfg : full.val * g.val ≤ Std.Usize.max)
    (hp : p.val ≤ full.val)
    (hout : out.val.map (fun pr => (pr.1.val, pr.2.val)) =
      (List.range p.val).map fun q => (q * g.val, (q + 1) * g.val)) :
    state_machine.parent_groups_loop1 g out full p ⦃ res =>
      res.val.map (fun pr => (pr.1.val, pr.2.val)) =
        (List.range full.val).map fun q => (q * g.val, (q + 1) * g.val) ⦄ := by
  unfold state_machine.parent_groups_loop1
  apply loop.spec_decr_nat
    (measure := fun st => full.val - st.2.val)
    (inv := fun st => st.2.val ≤ full.val ∧
      st.1.val.map (fun pr => (pr.1.val, pr.2.val)) =
        (List.range st.2.val).map fun q => (q * g.val, (q + 1) * g.val))
  · rintro ⟨a, q⟩ ⟨hq, ha⟩
    dsimp only at hq ha ⊢
    unfold state_machine.parent_groups_loop1.body
    by_cases hlt : q < full
    · rw [ite_eq_left hlt]
      have hlen : a.val.length < Std.Usize.max := by
        have := congrArg List.length ha; simp at this; scalar_tac
      have hq1_le : (q.val + 1) * g.val ≤ full.val * g.val :=
        Nat.mul_le_mul_right g.val (by scalar_tac)
      have hlo_le : q.val * g.val ≤ Std.Usize.max :=
        le_trans (Nat.mul_le_mul_right g.val (by scalar_tac)) hfg
      have hhi_le : q.val * g.val + g.val ≤ Std.Usize.max := by
        rw [← Nat.succ_mul]; exact le_trans hq1_le hfg
      have hmul : q * g ⦃ lo => lo.val = q.val * g.val ⦄ := by step*
      apply WP.spec_bind hmul
      intro lo hlo
      have hadd : lo + g ⦃ hi => hi.val = lo.val + g.val ⦄ := by step*
      apply WP.spec_bind hadd
      intro hi hhi
      have hpush : a.push (lo, hi) ⦃ a1 => a1.val = a.val ++ [(lo, hi)] ⦄ :=
        alloc.vec.Vec.push_spec a (lo, hi) hlen
      apply WP.spec_bind hpush
      intro a1 ha1
      have hinc : q + 1#usize ⦃ q1 => q1.val = q.val + 1 ⦄ := by step*
      apply WP.spec_bind hinc
      intro q1 hq1
      simp only [WP.spec_ok]
      refine ⟨⟨by scalar_tac, ?_⟩, by scalar_tac⟩
      rw [ha1, List.map_append, ha, hq1, List.range_succ, List.map_append]
      simp only [List.map_cons, List.map_nil, hlo, hhi]
      congr 2; rw [Nat.succ_mul]
    · rw [ite_eq_right hlt]
      simp only [WP.spec_ok]
      have heq : q.val = full.val := by scalar_tac
      rw [ha, heq]
  · exact ⟨hp, hout⟩

theorem parent_groups_zero (n_c : Std.Usize) :
    state_machine.parent_groups n_c 0#usize = ok none := by
  unfold state_machine.parent_groups; simp

theorem parent_groups_refines (n_c g : Std.Usize) (hG : 0 < g.val) :
    ∃ v : alloc.vec.Vec (Std.Usize × Std.Usize),
      state_machine.parent_groups n_c g = ok (some v) ∧
      v.val.map (fun pr => (pr.1.val, pr.2.val)) = Lux.Exec.UpperBound.parentGroups n_c.val g.val := by
  unfold state_machine.parent_groups Lux.Exec.UpperBound.parentGroups
  rw [ite_eq_right (by scalar_tac)]
  have hfull : ∃ full : Std.Usize, n_c / g = ok full ∧ full.val = n_c.val / g.val := by
    have hs : n_c / g ⦃ f => f.val = n_c.val / g.val ⦄ := by step*
    exact eq_ok_of_spec hs
  obtain ⟨full, hfull, hfullv⟩ := hfull
  simp only [hfull, bind_ok]
  by_cases hf0 : full = 0#usize
  · rw [ite_eq_left hf0]
    have hdiv0 : n_c.val / g.val = 0 := by scalar_tac
    rw [ite_eq_left hdiv0]
    have hs := parent_groups_loop0_spec n_c (alloc.vec.Vec.new _) 0#usize (by simp) (by simp)
    obtain ⟨out, hout, houtv⟩ := eq_ok_of_spec hs
    simp only [hout, bind_ok]
    exact ⟨out, rfl, houtv⟩
  · rw [ite_eq_right hf0]
    have hdivne : n_c.val / g.val ≠ 0 := by scalar_tac
    rw [ite_eq_right hdivne]
    have hfg : full.val * g.val ≤ Std.Usize.max := by
      rw [hfullv]
      exact le_trans (Nat.div_mul_le_self n_c.val g.val) (by scalar_tac)
    have hs := parent_groups_loop1_spec g full (alloc.vec.Vec.new _) 0#usize hfg (by simp) (by simp)
    obtain ⟨out, hout, houtv⟩ := eq_ok_of_spec hs
    simp only [hout, bind_ok]
    have hrem : ∃ r : Std.Usize, n_c % g = ok r ∧ r.val = n_c.val % g.val := by
      have hsr : n_c % g ⦃ r => r.val = n_c.val % g.val ⦄ := by step*
      exact eq_ok_of_spec hsr
    obtain ⟨r, hr, hrv⟩ := hrem
    simp only [hr, bind_ok]
    by_cases hr0 : r != 0#usize
    · rw [ite_eq_left hr0]
      have hmodne : n_c.val % g.val ≠ 0 := by scalar_tac
      rw [ite_eq_right hmodne]
      have hmul : ∃ i1 : Std.Usize, full * g = ok i1 ∧ i1.val = full.val * g.val := by
        have hsm : full * g ⦃ i1 => i1.val = full.val * g.val ⦄ := by step*
        exact eq_ok_of_spec hsm
      obtain ⟨i1, hi1, hi1v⟩ := hmul
      simp only [hi1, bind_ok]
      have hlen : out.val.length < Std.Usize.max := by
        have h1 : out.val.length = full.val := by
          have := congrArg List.length houtv; simp at this; exact this
        have hg2 : 2 ≤ g.val := by
          by_contra hlt
          have hg1 : g.val = 1 := by omega
          rw [hg1, Nat.mod_one] at hmodne; exact hmodne rfl
        have hlt_nc : full.val < n_c.val := by
          rw [hfullv]
          have hpos : 0 < n_c.val := by
            by_contra h0; have : n_c.val = 0 := by omega
            rw [this, Nat.zero_div] at hdivne; exact hdivne rfl
          exact Nat.div_lt_self hpos hg2
        scalar_tac
      have hpush : out.push (i1, n_c) ⦃ out1 => out1.val = out.val ++ [(i1, n_c)] ⦄ :=
        alloc.vec.Vec.push_spec out (i1, n_c) hlen
      obtain ⟨out1, hout1, hout1v⟩ := eq_ok_of_spec hpush
      simp only [hout1, bind_ok]
      refine ⟨out1, rfl, ?_⟩
      rw [hout1v, List.map_append, houtv, hfullv]
      simp only [List.map_cons, List.map_nil, hi1v, hfullv, Nat.mul_comm (n_c.val / g.val) g.val]
    · rw [ite_eq_right hr0]
      have hmod0 : n_c.val % g.val = 0 := by scalar_tac
      rw [ite_eq_left hmod0, List.append_nil]
      exact ⟨out, rfl, by rw [houtv, hfullv]⟩

/-- UpperBound hierarchical-routing threshold predicate: Rust's `np > 4096 ∧ 4 * g ≤ np ∧
top_parents < num_parents np g` matches `Lux.Exec.UpperBound.route`'s stage-1 condition. -/
theorem ub_hier_threshold_refines (g top_parents np : Std.Usize)
    (hG : 0 < g.val) (h4g : 4 * g.val ≤ Std.Usize.max) :
    ∃ v : Std.Usize, ∃ n_par_u64 : Std.U64,
      state_machine.mul_usize 4#usize g = ok (some v) ∧
      state_machine.num_parents (UScalar.cast .U64 np) (UScalar.cast .U64 g) = ok (some n_par_u64) ∧
      ((np > 4096#usize ∧ v <= np ∧ top_parents.val < n_par_u64.val) ↔
        (4096 < np.val ∧ 4 * g.val ≤ np.val ∧
          top_parents.val < Lux.Exec.UpperBound.numParents np.val g.val)) := by
  obtain ⟨v, hv, hvv⟩ := mul_usize_ok 4#usize g (by simpa using h4g)
  have hnp64v := cast_usize_u64_val np
  have hg64v := cast_usize_u64_val g
  obtain ⟨npar, hnpar, hnparv⟩ :=
    num_parents_refines (UScalar.cast .U64 np) (UScalar.cast .U64 g) (by rw [hg64v]; exact hG)
  refine ⟨v, npar, hv, hnpar, ?_⟩
  rw [hnparv, hnp64v, hg64v]
  simp only [UScalar.ofNatCore_val_eq] at hvv
  constructor
  · rintro ⟨h1, h2, h3⟩; exact ⟨by scalar_tac, by scalar_tac, h3⟩
  · rintro ⟨h1, h2, h3⟩; exact ⟨by scalar_tac, by scalar_tac, h3⟩

theorem ub_route_parent_beam_guard (fixes : state_machine.Fixes) (g top_parents np : Std.Usize)
    (top_k : Std.I64) (ps ls : Slice Std.I64)
    (hf : fixes.v09_parent_beam_dup = true) (hb : top_parents.val < 2) :
    state_machine.ub_route fixes g top_parents np top_k ps ls =
      ok (core.result.Result.Err state_machine.RouteErr.ParentBeam) ∧
    ∀ psE lsE, Lux.Exec.UpperBound.route (toExecFixes fixes) g.val top_parents.val np.val
      top_k.val psE lsE = .error .parentBeam := by
  constructor
  · unfold state_machine.ub_route
    rw [ite_eq_left hf, ite_eq_left (by scalar_tac)]
  · intro psE lsE
    unfold Lux.Exec.UpperBound.route
    rw [ite_eq_left ⟨hf, hb⟩]

theorem ub_route_top_k_invalid_guard (fixes : state_machine.Fixes) (g top_parents np : Std.Usize)
    (top_k : Std.I64) (ps ls : Slice Std.I64)
    (hnb : fixes.v09_parent_beam_dup = false ∨ 2 ≤ top_parents.val)
    (hf : fixes.v09_top_k_invalid = true) (hk : top_k.val ≤ 0) :
    state_machine.ub_route fixes g top_parents np top_k ps ls =
      ok (core.result.Result.Err state_machine.RouteErr.TopKInvalid) ∧
    ∀ psE lsE, Lux.Exec.UpperBound.route (toExecFixes fixes) g.val top_parents.val np.val
      top_k.val psE lsE = .error .topKInvalid := by
  constructor
  · unfold state_machine.ub_route
    cases hfd : fixes.v09_parent_beam_dup
    · simp only [Bool.false_eq_true, ↓reduceIte, hf]
      rw [ite_eq_left (by scalar_tac)]
    · have hb2 : 2 ≤ top_parents.val := hnb.resolve_left (by simp [hfd])
      simp only [↓reduceIte, hf]
      rw [ite_eq_right (by scalar_tac), ite_eq_left (by scalar_tac)]
  · intro psE lsE
    unfold Lux.Exec.UpperBound.route
    have hnot : ¬ (toExecFixes fixes .v09ParentBeamDup = true ∧ top_parents.val < 2) := by
      rintro ⟨h1, h2⟩
      rcases hnb with h | h <;> simp_all [toExecFixes]; omega
    rw [ite_eq_right hnot, ite_eq_left ⟨hf, hk⟩]

theorem ub_dispatch_zero_qlen (fixes : state_machine.Fixes) (g np : Std.Usize)
    (shape : state_machine.AttnShape) (top_k : Option Std.I64)
    (fixed_ids : Option (Slice Std.Usize)) (ps ls : Slice Std.I64) (hq : shape.q_len.val = 0) :
    state_machine.ub_dispatch fixes g np shape top_k fixed_ids ps ls =
      ok (core.result.Result.Ok none) ∧
    ∀ psE lsE, Lux.Exec.UpperBound.dispatch (toExecFixes fixes) g.val np.val
      shape.hq.val shape.hkv.val shape.q_len.val shape.bsz.val shape.rel_bias
      (top_k.map (·.val)) (fixed_ids.map fun s => s.val.map (·.val)) psE lsE = .ok none := by
  constructor
  · unfold state_machine.ub_dispatch; rw [ite_eq_left (by scalar_tac)]
  · intro psE lsE; unfold Lux.Exec.UpperBound.dispatch; rw [ite_eq_left hq]

theorem ub_dispatch_bad_heads (fixes : state_machine.Fixes) (g np : Std.Usize)
    (shape : state_machine.AttnShape) (top_k : Option Std.I64)
    (fixed_ids : Option (Slice Std.Usize)) (ps ls : Slice Std.I64)
    (hq : 0 < shape.q_len.val) (hhkv : 0 < shape.hkv.val)
    (hmod : shape.hq.val % shape.hkv.val ≠ 0) :
    state_machine.ub_dispatch fixes g np shape top_k fixed_ids ps ls =
      ok (core.result.Result.Err state_machine.RouteErr.ValueError) ∧
    ∀ psE lsE, Lux.Exec.UpperBound.dispatch (toExecFixes fixes) g.val np.val
      shape.hq.val shape.hkv.val shape.q_len.val shape.bsz.val shape.rel_bias
      (top_k.map (·.val)) (fixed_ids.map fun s => s.val.map (·.val)) psE lsE =
      .error .valueError := by
  constructor
  · unfold state_machine.ub_dispatch
    rw [ite_eq_right (by scalar_tac), ite_eq_right (by scalar_tac)]
    have hm : ∃ r : Std.U64, shape.hq % shape.hkv = ok r ∧ r.val = shape.hq.val % shape.hkv.val := by
      have hs : shape.hq % shape.hkv ⦃ r => r.val = shape.hq.val % shape.hkv.val ⦄ := by step*
      exact eq_ok_of_spec hs
    obtain ⟨r, hr, hrv⟩ := hm
    simp only [hr, bind_ok]
    rw [ite_eq_left (by scalar_tac)]
  · intro psE lsE
    unfold Lux.Exec.UpperBound.dispatch
    rw [ite_eq_right (by omega), ite_eq_left hmod]

theorem ub_dispatch_dense_selector (fixes : state_machine.Fixes) (g np : Std.Usize)
    (shape : state_machine.AttnShape) (top_k : Option Std.I64)
    (ps ls : Slice Std.I64)
    (hq : 0 < shape.q_len.val) (hhkv : 0 < shape.hkv.val)
    (hmod : shape.hq.val % shape.hkv.val = 0)
    (hnp_i64 : (np.val : ℤ) ≤ Std.I64.max)
    (hdense : np.val = 0 ∨ top_k = none ∨ ∃ k, top_k = some k ∧ (np.val : ℤ) ≤ k.val) :
    state_machine.ub_dispatch fixes g np shape top_k none ps ls =
      ok (core.result.Result.Ok (some state_machine.UbPages.Dense)) ∧
    ∀ psE lsE, Lux.Exec.UpperBound.dispatch (toExecFixes fixes) g.val np.val
      shape.hq.val shape.hkv.val shape.q_len.val shape.bsz.val shape.rel_bias
      (top_k.map (·.val)) none psE lsE = .ok (some .dense) := by
  have hmod_ok : ∃ r : Std.U64, shape.hq % shape.hkv = ok r ∧ r.val = 0 := by
    have hs : shape.hq % shape.hkv ⦃ r => r.val = shape.hq.val % shape.hkv.val ⦄ := by step*
    obtain ⟨r, hr, hrv⟩ := eq_ok_of_spec hs
    exact ⟨r, hr, by rw [hrv, hmod]⟩
  obtain ⟨r, hr, hrv⟩ := hmod_ok
  constructor
  · unfold state_machine.ub_dispatch
    rw [ite_eq_right (by scalar_tac), ite_eq_right (by scalar_tac)]
    simp only [hr, bind_ok]
    rw [ite_eq_right (by scalar_tac)]
    rcases hdense with hnp0 | rfl | ⟨k, rfl, hge⟩
    · rw [ite_eq_left (by scalar_tac)]
    · by_cases hnp0 : np = 0#usize
      · rw [ite_eq_left hnp0]
      · rw [ite_eq_right hnp0]
    · by_cases hnp0 : np = 0#usize
      · rw [ite_eq_left hnp0]
      · rw [ite_eq_right hnp0]
        simp only [lift, bind_ok]
        have hnot_gt : ¬ (UScalar.cast .U64 np > IScalar.hcast .U64 core.num.I64.MAX) := by
          have h1 := cast_usize_u64_val np
          have h2 := hcast_i64_max_u64_val
          intro hgt
          have hlt : (IScalar.hcast .U64 core.num.I64.MAX).val < (UScalar.cast .U64 np).val := by
            scalar_tac
          omega
        rw [ite_eq_right hnot_gt]
        have hnot_lt : ¬ (k < UScalar.hcast .I64 np) := by
          have h1 := hcast_usize_i64_val np hnp_i64
          intro hlt
          have : k.val < (UScalar.hcast .I64 np).val := by scalar_tac
          omega
        rw [ite_eq_right hnot_lt]
  · intro psE lsE
    unfold Lux.Exec.UpperBound.dispatch Lux.Exec.UpperBound.selIds
    rw [ite_eq_right (by omega), ite_eq_right (by omega)]
    rcases hdense with hnp0 | rfl | ⟨k, rfl, hge⟩
    · rw [ite_eq_left hnp0]
    · by_cases hnp0 : np.val = 0
      · rw [ite_eq_left hnp0]
      · rw [ite_eq_right hnp0]; rfl
    · by_cases hnp0 : np.val = 0
      · rw [ite_eq_left hnp0]
      · rw [ite_eq_right hnp0]
        simp only [Option.map_some]
        rw [ite_eq_right (show ¬ (k.val < (np.val : ℤ)) by omega)]

/-! ## 4. MTP Drafter KV Cache Refinement -/

private theorem mtp_reset_loop_spec (cap : Std.Usize) (valid : alloc.vec.Vec Bool) (i : Std.Usize)
    (hi : i.val ≤ cap.val) (hv : valid.val = List.replicate i.val false) :
    state_machine.mtp_reset_loop cap valid i ⦃ res =>
      res.val = List.replicate cap.val false ⦄ := by
  unfold state_machine.mtp_reset_loop
  apply loop.spec_decr_nat
    (measure := fun st => cap.val - st.2.val)
    (inv := fun st => st.2.val ≤ cap.val ∧ st.1.val = List.replicate st.2.val false)
  · rintro ⟨v, j⟩ ⟨hj, hvj⟩
    dsimp only at hj hvj ⊢
    unfold state_machine.mtp_reset_loop.body
    by_cases hlt : j < cap
    · rw [ite_eq_left hlt]
      have hlen : v.val.length < Std.Usize.max := by rw [hvj, List.length_replicate]; scalar_tac
      have hpush : v.push false ⦃ v1 => v1.val = v.val ++ [false] ⦄ :=
        alloc.vec.Vec.push_spec v false hlen
      apply WP.spec_bind hpush
      intro v1 hv1
      have hinc : j + 1#usize ⦃ j1 => j1.val = j.val + 1 ⦄ := by step*
      apply WP.spec_bind hinc
      intro j1 hj1
      simp only [WP.spec_ok]
      refine ⟨⟨by scalar_tac, ?_⟩, by scalar_tac⟩
      rw [hv1, hvj, hj1, List.replicate_succ']
    · rw [ite_eq_right hlt]
      simp only [WP.spec_ok]
      have heq : j.val = cap.val := by scalar_tac
      rw [hvj, heq]
  · exact ⟨hi, hv⟩

theorem mtp_reset_refines (cap : Std.Usize) :
    ∃ st : state_machine.MtpState,
      state_machine.mtp_reset cap = ok st ∧
      toExecMtpSt st = Lux.Exec.Mtp.reset cap.val := by
  unfold state_machine.mtp_reset Lux.Exec.Mtp.reset
  have hs := mtp_reset_loop_spec cap (alloc.vec.Vec.new Bool) 0#usize (by simp) (by simp)
  obtain ⟨valid, hval, hvalv⟩ := eq_ok_of_spec hs
  simp only [hval, bind_ok]
  refine ⟨{ cap := cap, kv_len := 0#usize, valid := valid }, rfl, ?_⟩
  simp [toExecMtpSt, hvalv]

theorem mtp_reset_inv (cap : Std.Usize) :
    ∃ st : state_machine.MtpState,
      state_machine.mtp_reset cap = ok st ∧
      st.kv_len.val ≤ st.cap.val ∧
      Lux.Exec.Mtp.Inv (toExecMtpSt st) := by
  obtain ⟨st, hst, heq⟩ := mtp_reset_refines cap
  have hinv := Lux.Exec.Mtp.reset_inv cap.val
  rw [← heq] at hinv
  exact ⟨st, hst, hinv.1, hinv⟩

private theorem mtp_set_range_loop0_spec (cap : Std.Usize) (valid : Slice Bool)
    (out : alloc.vec.Vec Bool) (c : Std.Usize)
    (hc : c.val ≤ cap.val)
    (hout : out.val = (List.range c.val).map fun k => valid.val.getD k false) :
    state_machine.mtp_set_range_loop0 cap valid out c ⦃ res =>
      res.val = (List.range cap.val).map fun k => valid.val.getD k false ⦄ := by
  unfold state_machine.mtp_set_range_loop0
  apply loop.spec_decr_nat
    (measure := fun st => cap.val - st.2.val)
    (inv := fun st => st.2.val ≤ cap.val ∧
      st.1.val = (List.range st.2.val).map fun k => valid.val.getD k false)
  · rintro ⟨a, j⟩ ⟨hj, ha⟩
    dsimp only at hj ha ⊢
    unfold state_machine.mtp_set_range_loop0.body
    by_cases hlt : j < cap
    · rw [ite_eq_left hlt]
      have hlen : a.val.length < Std.Usize.max := by rw [ha]; simp; scalar_tac
      have hcur :
          (if j < Slice.len valid then Slice.index_usize valid j else ok false)
          ⦃ cur => cur = valid.val.getD j.val false ⦄ := by
        by_cases hjb : j < Slice.len valid
        · rw [ite_eq_left hjb]
          have hget : Slice.index_usize valid j ⦃ cur => cur = valid.val[j.val]'(by scalar_tac) ⦄ := by
            step*
          apply WP.spec_mono hget
          intro cur hcur
          rw [hcur, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by scalar_tac),
            Option.getD_some]
        · rw [ite_eq_right hjb]
          simp only [WP.spec_ok]
          rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by scalar_tac), Option.getD_none]
      apply WP.spec_bind hcur
      intro cur hcurv
      have hpush : a.push cur ⦃ a1 => a1.val = a.val ++ [cur] ⦄ :=
        alloc.vec.Vec.push_spec a cur hlen
      apply WP.spec_bind hpush
      intro a1 ha1
      have hinc : j + 1#usize ⦃ j1 => j1.val = j.val + 1 ⦄ := by step*
      apply WP.spec_bind hinc
      intro j1 hj1
      simp only [WP.spec_ok]
      refine ⟨⟨by scalar_tac, ?_⟩, by scalar_tac⟩
      rw [ha1, ha, hcurv, hj1, List.range_succ, List.map_append]; rfl
    · rw [ite_eq_right hlt]
      simp only [WP.spec_ok]
      have heq : j.val = cap.val := by scalar_tac
      rw [ha, heq]
  · exact ⟨hc, hout⟩

private theorem mtp_set_range_loop1_spec (cap start count : Std.Usize) (value : Bool)
    (valid : Slice Bool) (out : alloc.vec.Vec Bool) (j : Std.Usize)
    (hcap : 0 < cap.val)
    (hsum : start.val + count.val ≤ Std.Usize.max)
    (hj : j.val ≤ count.val)
    (hout : out.val = (List.range cap.val).map fun c =>
      if ((List.range j.val).map (start.val + ·)).any (fun s => s % cap.val == c)
      then value else valid.val.getD c false) :
    state_machine.mtp_set_range_loop1 cap start count value out j ⦃ res =>
      res.val = Lux.Exec.Mtp.setSlots cap.val valid.val
        ((List.range count.val).map (start.val + ·)) value ⦄ := by
  unfold state_machine.mtp_set_range_loop1
  apply loop.spec_decr_nat
    (measure := fun st => count.val - st.2.val)
    (inv := fun st => st.2.val ≤ count.val ∧
      st.1.val = (List.range cap.val).map fun c =>
        if ((List.range st.2.val).map (start.val + ·)).any (fun s => s % cap.val == c)
        then value else valid.val.getD c false)
  · rintro ⟨a, k⟩ ⟨hk, ha⟩
    dsimp only at hk ha ⊢
    unfold state_machine.mtp_set_range_loop1.body
    by_cases hlt : k < count
    · rw [ite_eq_left hlt]
      have ha_len : a.val.length = cap.val := by rw [ha, List.length_map, List.length_range]
      have hadd : start + k ⦃ i => i.val = start.val + k.val ⦄ := by step*
      apply WP.spec_bind hadd
      intro i hi
      have hmod : i % cap ⦃ slot => slot.val = i.val % cap.val ⦄ := by step*
      apply WP.spec_bind hmod
      intro slot hslot
      have hslot_lt : slot.val < a.length := by
        rw [alloc.vec.Vec.length, ha_len, hslot]; exact Nat.mod_lt _ hcap
      have himut :
          alloc.vec.Vec.index_mut (core.slice.index.SliceIndexUsizeSlice Bool) a slot
          ⦃ x back => x = a.val[slot.val]'hslot_lt ∧ back = a.set slot ⦄ := by
        rw [alloc.vec.Vec.index_mut_slice_index]
        exact alloc.vec.Vec.index_mut_usize_spec a slot hslot_lt
      apply WP.spec_bind himut
      rintro ⟨_, back⟩ ⟨_, hback⟩
      have hinc : k + 1#usize ⦃ k1 => k1.val = k.val + 1 ⦄ := by step*
      apply WP.spec_bind hinc
      intro k1 hk1
      simp only [WP.spec_ok]
      refine ⟨⟨by scalar_tac, ?_⟩, by scalar_tac⟩
      rw [hback, alloc.vec.Vec.set_val_eq]
      apply List.ext_getElem
      · simp [ha_len]
      · intro c hc1 hc2
        simp only [List.length_map, List.length_range] at hc2
        rw [List.getElem_set]
        simp only [List.getElem_map, List.getElem_range]
        rw [hk1, List.range_succ, List.map_append, List.any_append]
        simp only [List.map_cons, List.map_nil, List.any_cons, List.any_nil, Bool.or_false]
        by_cases hsc : slot.val = c
        · rw [ite_eq_left hsc]
          have hbeq : ((start.val + k.val) % cap.val == c) = true := by
            rw [beq_iff_eq, ← hi, ← hslot, hsc]
          simp [hbeq]
        · rw [ite_eq_right hsc]
          have hbeq : ((start.val + k.val) % cap.val == c) = false := by
            rw [beq_eq_false_iff_ne, ← hi, ← hslot]; exact hsc
          simp only [hbeq, Bool.or_false]
          have hget : a.val[c]'(by rw [ha_len]; exact hc2) =
              (if ((List.range k.val).map (start.val + ·)).any (fun s => s % cap.val == c)
               then value else valid.val.getD c false) := by
            simp only [ha, List.getElem_map, List.getElem_range]
          exact hget
    · rw [ite_eq_right hlt]
      simp only [WP.spec_ok]
      have heq : k.val = count.val := by scalar_tac
      rw [ha, heq]; rfl
  · exact ⟨hj, hout⟩

theorem mtp_set_range_refines (cap start count : Std.Usize) (valid : Slice Bool) (value : Bool)
    (hsum : cap.val = 0 ∨ start.val + count.val ≤ Std.Usize.max) :
    ∃ v : alloc.vec.Vec Bool,
      state_machine.mtp_set_range cap valid start count value = ok v ∧
      v.val = Lux.Exec.Mtp.setSlots cap.val valid.val
        ((List.range count.val).map (start.val + ·)) value := by
  unfold state_machine.mtp_set_range
  have hs0 := mtp_set_range_loop0_spec cap valid (alloc.vec.Vec.new Bool) 0#usize (by simp) (by simp)
  obtain ⟨out, hout, houtv⟩ := eq_ok_of_spec hs0
  simp only [hout, bind_ok]
  by_cases hcap0 : cap = 0#usize
  · rw [ite_eq_left hcap0]
    have hc0 : cap.val = 0 := by scalar_tac
    refine ⟨out, rfl, ?_⟩
    simp [houtv, Lux.Exec.Mtp.setSlots, hc0]
  · rw [ite_eq_right hcap0]
    have hcap_pos : 0 < cap.val := by scalar_tac
    have hsum' : start.val + count.val ≤ Std.Usize.max := hsum.resolve_left (by omega)
    have hs1 := mtp_set_range_loop1_spec cap start count value valid out 0#usize
      hcap_pos hsum' (by simp) (by simp [houtv])
    obtain ⟨res, hres, hresv⟩ := eq_ok_of_spec hs1
    exact ⟨res, hres, hresv⟩

private theorem mtp_state_clone_eq (st : state_machine.MtpState) :
    state_machine.MtpState.Insts.CoreCloneClone.clone st = ok st := by
  unfold state_machine.MtpState.Insts.CoreCloneClone.clone
  have hclone : alloc.vec.CloneVec.clone core.clone.CloneBool st.valid = ok st.valid := by
    unfold alloc.vec.CloneVec.clone
    have hs : Slice.clone core.clone.CloneBool.clone st.valid.slice ⦃ s' => st.valid.slice = s' ⦄ :=
      Slice.clone_spec (fun _ _ => rfl)
    obtain ⟨s', hs', heq⟩ := eq_ok_of_spec hs
    cases hv : st.valid
    simp only [hv] at hs' heq
    simp [hs', ← heq]
  simp only [core.clone.impls.CloneUsize.clone, lift, bind_ok, hclone]

/-- Relation matching Rust `core.result.Result MtpState MtpErr` against `Except Mtp.Err MtpSt`. -/
def MtpResRefines (r : core.result.Result state_machine.MtpState state_machine.MtpErr)
    (e : Except Lux.Exec.Mtp.Err Lux.Exec.Mtp.MtpSt) : Prop :=
  match r, e with
  | .Ok st, .ok stE => toExecMtpSt st = stE
  | .Err err, .error errE => toExecMtpErr err = some errE
  | _, _ => False

theorem mtp_ingest_refines (st : state_machine.MtpState) (len : Std.Usize)
    (hsum : st.kv_len.val + len.val ≤ Std.Usize.max) :
    ∃ r, state_machine.mtp_ingest st len = ok r ∧
      MtpResRefines r (Lux.Exec.Mtp.ingest (toExecMtpSt st) len.val) := by
  unfold state_machine.mtp_ingest Lux.Exec.Mtp.ingest
  by_cases h0 : len = 0#usize
  · rw [ite_eq_left h0, mtp_state_clone_eq, bind_ok]
    have hlv : len.val = 0 := by scalar_tac
    rw [ite_eq_left hlv]
    exact ⟨_, rfl, rfl⟩
  · rw [ite_eq_right h0]
    have hlv : len.val ≠ 0 := by scalar_tac
    rw [ite_eq_right hlv]
    obtain ⟨v, hv, hvv⟩ := add_usize_ok st.kv_len len hsum
    simp only [hv, bind_ok]
    by_cases hgt : v > st.cap
    · rw [ite_eq_left hgt, ite_eq_left (by simp only [toExecMtpSt]; scalar_tac)]
      exact ⟨_, rfl, rfl⟩
    · rw [ite_eq_right hgt, ite_eq_right (by simp only [toExecMtpSt]; scalar_tac)]
      obtain ⟨nv, hnv, hnvv⟩ := mtp_set_range_refines st.cap st.kv_len len
        (alloc.vec.Vec.deref st.valid) true (Or.inr hsum)
      simp only [hnv, bind_ok]
      refine ⟨_, rfl, ?_⟩
      simp only [MtpResRefines, toExecMtpSt, hvv, hnvv, vec_deref_val, Lux.Exec.Mtp.ingestSlots]

theorem mtp_ingest_preserves_le (st st' : state_machine.MtpState) (len : Std.Usize)
    (hle : st.kv_len.val ≤ st.cap.val)
    (hsum : st.kv_len.val + len.val ≤ Std.Usize.max)
    (hok : state_machine.mtp_ingest st len = ok (core.result.Result.Ok st')) :
    st'.kv_len.val ≤ st'.cap.val := by
  obtain ⟨r, hr, href⟩ := mtp_ingest_refines st len hsum
  rw [hok] at hr; simp only [ok.injEq] at hr; subst hr
  cases he : Lux.Exec.Mtp.ingest (toExecMtpSt st) len.val with
  | error e => rw [he] at href; exact False.elim href
  | ok stE =>
    rw [he] at href
    have h1 := (Lux.Exec.Mtp.ingest_le (toExecMtpSt st) stE len.val hle he).1
    rw [← href] at h1
    exact h1

theorem mtp_ingest_preserves_inv (st st' : state_machine.MtpState) (len : Std.Usize)
    (hinv : Lux.Exec.Mtp.Inv (toExecMtpSt st))
    (hsum : st.kv_len.val + len.val ≤ Std.Usize.max)
    (hok : state_machine.mtp_ingest st len = ok (core.result.Result.Ok st')) :
    Lux.Exec.Mtp.Inv (toExecMtpSt st') := by
  obtain ⟨r, hr, href⟩ := mtp_ingest_refines st len hsum
  rw [hok] at hr; simp only [ok.injEq] at hr; subst hr
  cases he : Lux.Exec.Mtp.ingest (toExecMtpSt st) len.val with
  | error e => rw [he] at href; exact False.elim href
  | ok stE =>
    rw [he] at href
    have h1 := Lux.Exec.Mtp.ingest_inv (toExecMtpSt st) stE len.val hinv he
    rw [← href] at h1
    exact h1

/-- `v09MtpZeroCommit` guard: `mtp_propose` rejects `k = 0` with `ZeroK` when fixed. -/
theorem mtp_propose_zero_k_guard (fixes : state_machine.Fixes) (st : state_machine.MtpState)
    (commit_step0 : Bool) (hf : fixes.v09_mtp_zero_commit = true) :
    state_machine.mtp_propose fixes st 0#usize commit_step0 =
      ok (core.result.Result.Err state_machine.MtpErr.ZeroK) ∧
    Lux.Exec.Mtp.propose (toExecFixes fixes) (toExecMtpSt st) 0 commit_step0 = .error .zeroK := by
  constructor
  · unfold state_machine.mtp_propose
    rw [ite_eq_left hf, ite_eq_left rfl]
  · unfold Lux.Exec.Mtp.propose
    rw [ite_eq_left ⟨hf, rfl⟩]

private theorem mtp_propose_core_refines (st : state_machine.MtpState) (k : Std.Usize)
    (commit_step0 : Bool)
    (hsum : st.kv_len.val + k.val ≤ Std.Usize.max)
    (hinc : commit_step0 = false ∨ st.kv_len.val + 1 ≤ Std.Usize.max) :
    ∃ r,
      (do
        let o ← state_machine.add_usize st.kv_len k
        match o with
        | none => ok (core.result.Result.Err state_machine.MtpErr.Overflow)
        | some v =>
          if v > st.cap
          then ok (core.result.Result.Err state_machine.MtpErr.ValueError)
          else
            let start ← if commit_step0 then ok 1#usize else ok 0#usize
            let s := alloc.vec.Vec.deref st.valid
            let v1 ← state_machine.mtp_set_range st.cap s st.kv_len k true
            let v2 ←
              if start < k
              then do
                let s1 := alloc.vec.Vec.deref v1
                let i ← st.kv_len + start
                let i1 ← k - start
                state_machine.mtp_set_range st.cap s1 i i1 false
              else ok v1
            if commit_step0
            then
              let o1 ← state_machine.add_usize st.kv_len 1#usize
              match o1 with
              | none => ok (core.result.Result.Err state_machine.MtpErr.Overflow)
              | some v3 => ok (core.result.Result.Ok { st with kv_len := v3, valid := v2 })
            else ok (core.result.Result.Ok { st with valid := v2 })) = ok r ∧
      MtpResRefines r
        (if (toExecMtpSt st).cap < (toExecMtpSt st).kvLen + k.val then .error .valueError
         else
           let start := if commit_step0 then 1 else 0
           let v1 := Lux.Exec.Mtp.setSlots (toExecMtpSt st).cap (toExecMtpSt st).valid
             (Lux.Exec.Mtp.draftSlots (toExecMtpSt st) k.val) true
           let v2 := if start < k.val then
             Lux.Exec.Mtp.setSlots (toExecMtpSt st).cap v1
               ((List.range (k.val - start)).map ((toExecMtpSt st).kvLen + start + ·)) false
             else v1
           .ok { toExecMtpSt st with
             kvLen := if commit_step0 then (toExecMtpSt st).kvLen + 1 else (toExecMtpSt st).kvLen,
             valid := v2 }) := by
  obtain ⟨v, hv, hvv⟩ := add_usize_ok st.kv_len k hsum
  simp only [hv, bind_ok]
  by_cases hgt : v > st.cap
  · have hcap_lt : (toExecMtpSt st).cap < (toExecMtpSt st).kvLen + k.val := by
      dsimp only [toExecMtpSt]; scalar_tac
    rw [ite_eq_left hgt, ite_eq_left hcap_lt]
    exact ⟨_, rfl, rfl⟩
  · have hcap_nlt : ¬ ((toExecMtpSt st).cap < (toExecMtpSt st).kvLen + k.val) := by
      dsimp only [toExecMtpSt]; scalar_tac
    rw [ite_eq_right hgt, ite_eq_right hcap_nlt]
    have hstart : ∃ s0 : Std.Usize,
        (if commit_step0 then ok 1#usize else ok 0#usize) = ok s0 ∧
        s0.val = if commit_step0 then 1 else 0 := by
      cases commit_step0
      · exact ⟨0#usize, rfl, rfl⟩
      · exact ⟨1#usize, rfl, rfl⟩
    obtain ⟨s0, hs0, hs0v⟩ := hstart
    simp only [hs0, bind_ok]
    obtain ⟨v1, hv1, hv1v⟩ := mtp_set_range_refines st.cap st.kv_len k
      (alloc.vec.Vec.deref st.valid) true (Or.inr hsum)
    simp only [hv1, bind_ok]
    have hv2 : ∃ v2 : alloc.vec.Vec Bool,
        (if s0 < k then do
          let s1 := alloc.vec.Vec.deref v1
          let i ← st.kv_len + s0
          let i1 ← k - s0
          state_machine.mtp_set_range st.cap s1 i i1 false
         else ok v1) = ok v2 ∧
        v2.val =
          (if (if commit_step0 then 1 else 0) < k.val then
            Lux.Exec.Mtp.setSlots st.cap.val v1.val
              ((List.range (k.val - (if commit_step0 then 1 else 0))).map
                (st.kv_len.val + (if commit_step0 then 1 else 0) + ·)) false
           else v1.val) := by
      by_cases hlt : s0 < k
      · rw [ite_eq_left hlt, ite_eq_left (by rw [← hs0v]; scalar_tac)]
        have hi : ∃ i : Std.Usize, st.kv_len + s0 = ok i ∧ i.val = st.kv_len.val + s0.val := by
          have hs : st.kv_len + s0 ⦃ i => i.val = st.kv_len.val + s0.val ⦄ := by step*
          exact eq_ok_of_spec hs
        obtain ⟨i, hi, hiv⟩ := hi
        have hi1 : ∃ i1 : Std.Usize, k - s0 = ok i1 ∧ i1.val = k.val - s0.val := by
          have hs : k - s0 ⦃ i1 => i1.val = k.val - s0.val ⦄ := by step*
          exact eq_ok_of_spec hs
        obtain ⟨i1, hi1, hi1v⟩ := hi1
        simp only [hi, hi1, bind_ok]
        obtain ⟨v2, hv2, hv2v⟩ := mtp_set_range_refines st.cap i i1
          (alloc.vec.Vec.deref v1) false (Or.inr (by rw [hiv, hi1v]; scalar_tac))
        refine ⟨v2, hv2, ?_⟩
        rw [hv2v, vec_deref_val, hiv, hi1v, hs0v]
      · rw [ite_eq_right hlt, ite_eq_right (by rw [← hs0v]; scalar_tac)]
        exact ⟨v1, rfl, rfl⟩
    obtain ⟨v2, hv2, hv2v⟩ := hv2
    simp only [hv2, bind_ok]
    cases commit_step0
    · simp only [Bool.false_eq_true, ↓reduceIte]
      refine ⟨_, rfl, ?_⟩
      simp only [MtpResRefines, toExecMtpSt, hv2v, hv1v, vec_deref_val, Lux.Exec.Mtp.draftSlots,
        Bool.false_eq_true, ↓reduceIte]
    · simp only [↓reduceIte]
      have hinc' : st.kv_len.val + (1#usize).val ≤ Std.Usize.max := by
        rcases hinc with h | h
        · cases h
        · simpa using h
      obtain ⟨v3, hv3, hv3v⟩ := add_usize_ok st.kv_len 1#usize hinc'
      simp only [hv3, bind_ok]
      refine ⟨_, rfl, ?_⟩
      simp only [MtpResRefines, toExecMtpSt, hv3v, hv2v, hv1v, vec_deref_val, Lux.Exec.Mtp.draftSlots]
      rfl

theorem mtp_propose_refines (fixes : state_machine.Fixes) (st : state_machine.MtpState)
    (k : Std.Usize) (commit_step0 : Bool)
    (hsum : st.kv_len.val + k.val ≤ Std.Usize.max)
    (hinc : commit_step0 = false ∨ st.kv_len.val + 1 ≤ Std.Usize.max) :
    ∃ r, state_machine.mtp_propose fixes st k commit_step0 = ok r ∧
      MtpResRefines r (Lux.Exec.Mtp.propose (toExecFixes fixes) (toExecMtpSt st) k.val commit_step0) := by
  unfold state_machine.mtp_propose Lux.Exec.Mtp.propose
  cases hf : fixes.v09_mtp_zero_commit
  · simp only [Bool.false_eq_true, ↓reduceIte, toExecFixes, hf, false_and]
    exact mtp_propose_core_refines st k commit_step0 hsum hinc
  · simp only [↓reduceIte, toExecFixes, hf, true_and]
    by_cases hk0 : k = 0#usize
    · rw [ite_eq_left hk0, ite_eq_left (by scalar_tac)]
      exact ⟨_, rfl, rfl⟩
    · have hkne : k.val ≠ 0 := by scalar_tac
      rw [ite_eq_right hk0, ite_eq_right hkne]
      exact mtp_propose_core_refines st k commit_step0 hsum hinc

/-- `mtp_propose` rollback and invariant preservation: with `Inv st` and `k ≥ 1 ∨ ¬commit`,
`¬commit` restores the exact state (`toExecMtpSt st' = toExecMtpSt st`), while `commit`
advances `kv_len` by `1` while maintaining `Inv` and `kv_len ≤ cap`. -/
theorem mtp_propose_rollback_and_inv (fixes : state_machine.Fixes)
    (st st' : state_machine.MtpState) (k : Std.Usize) (commit_step0 : Bool)
    (hinv : Lux.Exec.Mtp.Inv (toExecMtpSt st))
    (hk : 1 ≤ k.val ∨ commit_step0 = false)
    (hsum : st.kv_len.val + k.val ≤ Std.Usize.max)
    (hok : state_machine.mtp_propose fixes st k commit_step0 = ok (core.result.Result.Ok st')) :
    Lux.Exec.Mtp.Inv (toExecMtpSt st') ∧
    st'.kv_len.val ≤ st'.cap.val ∧
    (commit_step0 = false → toExecMtpSt st' = toExecMtpSt st) ∧
    (commit_step0 = true → st'.kv_len.val = st.kv_len.val + 1) := by
  have hinc : commit_step0 = false ∨ st.kv_len.val + 1 ≤ Std.Usize.max := by
    rcases hk with h1 | h2
    · exact Or.inr (by omega)
    · exact Or.inl h2
  obtain ⟨r, hr, href⟩ := mtp_propose_refines fixes st k commit_step0 hsum hinc
  rw [hok] at hr; simp only [ok.injEq] at hr; subst hr
  cases he : Lux.Exec.Mtp.propose (toExecFixes fixes) (toExecMtpSt st) k.val commit_step0 with
  | error e => rw [he] at href; exact False.elim href
  | ok stE =>
    rw [he] at href
    have hp := Lux.Exec.Mtp.propose_inv (toExecFixes fixes) (toExecMtpSt st) stE k.val commit_step0
      hinv hk he
    rw [← href] at hp
    exact ⟨hp.1, hp.1.1, hp.2.1, hp.2.2⟩

private theorem mtp_check_inv_loop_spec (cap kv_len : Std.Usize) (v : alloc.vec.Vec Bool)
    (c : Std.Usize)
    (hlen : v.val.length = cap.val)
    (hc : c.val ≤ cap.val)
    (hpre : ∀ k : ℕ, (hk : k < c.val) → v.val[k]'(by omega) = decide (k < kv_len.val)) :
    state_machine.mtp_check_inv_loop cap kv_len v c ⦃ b =>
      b = true ↔ ∀ k : ℕ, (hk : k < cap.val) → v.val[k]'(by omega) = decide (k < kv_len.val) ⦄ := by
  unfold state_machine.mtp_check_inv_loop
  apply loop.spec_decr_nat
    (measure := fun j => cap.val - j.val)
    (inv := fun j => j.val ≤ cap.val ∧
      ∀ (hj : j.val ≤ cap.val) (k : ℕ), (hk : k < j.val) → v.val[k]'(by omega) = decide (k < kv_len.val))
  · intro j ⟨hj, hjpre⟩
    unfold state_machine.mtp_check_inv_loop.body
    by_cases hlt : j < cap
    · rw [ite_eq_left hlt]
      have hjlt : j.val < v.val.length := by rw [hlen]; scalar_tac
      have hget : alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Bool) v j
          ⦃ b => b = v.val[j.val]'hjlt ⦄ := by
        rw [alloc.vec.Vec.index_slice_index]
        exact alloc.vec.Vec.index_usize_spec v j hjlt
      apply WP.spec_bind hget
      intro b hb
      have hcmp : decide (j < kv_len) = decide (j.val < kv_len.val) := by
        apply Bool.eq_iff_iff.mpr; simp only [decide_eq_true_eq]
        constructor <;> intro h <;> scalar_tac
      by_cases hne : (b != decide (j < kv_len)) = true
      · rw [ite_eq_left hne]
        simp only [WP.spec_ok]
        refine ⟨(fun hc => by cases hc), fun hall => ?_⟩
        have h1 := hall j.val (by scalar_tac)
        rw [hb, hcmp, h1] at hne
        simp at hne
      · rw [ite_eq_right hne]
        have hinc : j + 1#usize ⦃ j1 => j1.val = j.val + 1 ⦄ := by step*
        apply WP.spec_bind hinc
        intro j1 hj1
        simp only [WP.spec_ok]
        refine ⟨⟨by scalar_tac, fun _ k hk => ?_⟩, by scalar_tac⟩
        by_cases hkj : k < j.val
        · exact hjpre hj k hkj
        · have hkeq : k = j.val := by scalar_tac
          subst hkeq
          rw [hb, hcmp] at hne
          simpa using hne
    · rw [ite_eq_right hlt]
      simp only [WP.spec_ok]
      have heq : j.val = cap.val := by scalar_tac
      exact ⟨fun _ k hk => hjpre hj k (by omega), fun _ => trivial⟩
  · exact ⟨hc, fun _ => hpre⟩

theorem mtp_check_inv_refines (st : state_machine.MtpState) :
    ∃ b : Bool, state_machine.mtp_check_inv st = ok b ∧
      (b = true ↔ Lux.Exec.Mtp.Inv (toExecMtpSt st)) := by
  unfold state_machine.mtp_check_inv Lux.Exec.Mtp.Inv
  by_cases hgt : st.kv_len > st.cap
  · rw [ite_eq_left hgt]
    refine ⟨false, rfl, ?_⟩
    simp only [Bool.false_eq_true, false_iff, toExecMtpSt]
    rintro ⟨h1, _⟩; scalar_tac
  · rw [ite_eq_right hgt]
    by_cases hlen : alloc.vec.Vec.len st.valid != st.cap
    · rw [ite_eq_left hlen]
      refine ⟨false, rfl, ?_⟩
      simp only [Bool.false_eq_true, false_iff, toExecMtpSt]
      rintro ⟨_, h2⟩
      have hl : st.valid.val.length = st.cap.val := by
        have := congrArg List.length h2; simpa using this
      scalar_tac
    · rw [ite_eq_right hlen]
      have hlv : st.valid.val.length = st.cap.val := by scalar_tac
      have hs := mtp_check_inv_loop_spec st.cap st.kv_len st.valid 0#usize hlv (by simp)
        (fun _ hk => by simp at hk)
      obtain ⟨b, hb, hbi⟩ := eq_ok_of_spec hs
      refine ⟨b, hb, ?_⟩
      rw [hbi]
      simp only [toExecMtpSt]
      constructor
      · intro hall
        refine ⟨by scalar_tac, ?_⟩
        apply List.ext_getElem (by simpa using hlv)
        intro k hk1 hk2
        simp only [List.getElem_map, List.getElem_range]
        exact hall k (by simpa using hk2)
      · rintro ⟨_, hlist⟩ k hk
        simp only [hlist, List.getElem_map, List.getElem_range]

theorem mtp_ingest_visible_refines (st : state_machine.MtpState) (len row col : Std.Usize)
    (hsum : st.kv_len.val + len.val ≤ st.cap.val)
    (hrow : row.val < len.val) (hcap : 0 < st.cap.val) :
    state_machine.mtp_ingest_visible st len row col =
      ok (some (Lux.Exec.Mtp.ingestVisible (toExecMtpSt st) len.val row.val col.val)) := by
  unfold state_machine.mtp_ingest_visible Lux.Exec.Mtp.ingestVisible
  have hsum_u : st.kv_len.val + len.val ≤ Std.Usize.max := le_trans hsum (by scalar_tac)
  obtain ⟨v, hv, hvv⟩ := add_usize_ok st.kv_len len hsum_u
  simp only [hv, bind_ok]
  rw [ite_eq_right (by scalar_tac), ite_eq_right (by scalar_tac), ite_eq_right (by scalar_tac)]
  obtain ⟨aft, haft, haftv⟩ := mtp_set_range_refines st.cap st.kv_len len
    (alloc.vec.Vec.deref st.valid) true (Or.inr hsum_u)
  simp only [vec_deref_val] at haftv
  simp only [haft, bind_ok]
  have hcol : ∃ col_ok : Bool,
      (if col < alloc.vec.Vec.len aft
       then alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Bool) aft col
       else ok false) = ok col_ok ∧
      col_ok = (Lux.Exec.Mtp.setSlots st.cap.val st.valid.val
        (Lux.Exec.Mtp.ingestSlots (toExecMtpSt st) len.val) true).getD col.val false := by
    by_cases hlt : col < alloc.vec.Vec.len aft
    · rw [ite_eq_left hlt]
      have hget : alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Bool) aft col
          ⦃ b => b = aft.val[col.val]'(by scalar_tac) ⦄ := by
        rw [alloc.vec.Vec.index_slice_index]
        exact alloc.vec.Vec.index_usize_spec aft col (by scalar_tac)
      obtain ⟨b, hb, hbv⟩ := eq_ok_of_spec hget
      refine ⟨b, hb, ?_⟩
      rw [hbv, List.getD_eq_getElem?_getD]
      change aft.val[col.val]'(by scalar_tac) =
        (Lux.Exec.Mtp.setSlots st.cap.val st.valid.val
          ((List.range len.val).map (st.kv_len.val + ·)) true)[col.val]?.getD false
      rw [← haftv, List.getElem?_eq_getElem (by scalar_tac), Option.getD_some]
    · rw [ite_eq_right hlt]
      refine ⟨false, rfl, ?_⟩
      rw [List.getD_eq_getElem?_getD]
      change false =
        (Lux.Exec.Mtp.setSlots st.cap.val st.valid.val
          ((List.range len.val).map (st.kv_len.val + ·)) true)[col.val]?.getD false
      rw [← haftv, List.getElem?_eq_none (by scalar_tac), Option.getD_none]
  obtain ⟨col_ok, hcol, hcolv⟩ := hcol
  simp only [hcol, bind_ok]
  have hi1 : ∃ i1 : Std.Usize, st.kv_len + row = ok i1 ∧ i1.val = st.kv_len.val + row.val := by
    have hs : st.kv_len + row ⦃ i1 => i1.val = st.kv_len.val + row.val ⦄ := by step*
    exact eq_ok_of_spec hs
  obtain ⟨i1, hi1, hi1v⟩ := hi1
  have hslot : ∃ sl : Std.Usize, i1 % st.cap = ok sl ∧ sl.val = i1.val % st.cap.val := by
    have hs : i1 % st.cap ⦃ sl => sl.val = i1.val % st.cap.val ⦄ := by step*
    exact eq_ok_of_spec hs
  obtain ⟨sl, hslot, hslotv⟩ := hslot
  simp only [hi1, hslot, bind_ok]
  cases col_ok
  · simp only [Bool.false_eq_true, ↓reduceIte]
    change ok (some false) = ok (some ((Lux.Exec.Mtp.setSlots st.cap.val st.valid.val
      (Lux.Exec.Mtp.ingestSlots (toExecMtpSt st) len.val) true).getD col.val false && _))
    rw [← hcolv]; rfl
  · simp only [↓reduceIte]
    change (if len ≤ 1#usize then ok (some true) else ok (some (decide (col ≤ sl)))) =
      ok (some ((Lux.Exec.Mtp.setSlots st.cap.val st.valid.val
        (Lux.Exec.Mtp.ingestSlots (toExecMtpSt st) len.val) true).getD col.val false &&
        (!(decide (1 < len.val)) || decide (col.val ≤ (st.kv_len.val + row.val) % st.cap.val))))
    rw [← hcolv, Bool.true_and]
    by_cases hl1 : len <= 1#usize
    · rw [ite_eq_left hl1]
      have hle1 : len.val ≤ 1 := (usize_le_iff len 1#usize).mp hl1
      have hnot : ¬ (1 < len.val) := by omega
      simp only [hnot, decide_false, Bool.not_false, Bool.true_or]
    · rw [ite_eq_right hl1]
      have hnotle1 : ¬ (len.val ≤ 1) := fun h => hl1 ((usize_le_iff len 1#usize).mpr h)
      have hgt : 1 < len.val := by omega
      simp only [hgt, decide_true, Bool.not_true, Bool.false_or, ok.injEq, Option.some.injEq]
      apply Bool.eq_iff_iff.mpr
      simp only [decide_eq_true_eq, ← hi1v, ← hslotv]
      exact usize_le_iff col sl

theorem mtp_step_visible_refines (st : state_machine.MtpState) (step col : Std.Usize)
    (hsum : st.kv_len.val + (step.val + 1) ≤ st.cap.val) :
    state_machine.mtp_step_visible st step col =
      ok (some (Lux.Exec.Mtp.stepVisible (toExecMtpSt st) step.val col.val)) := by
  unfold state_machine.mtp_step_visible Lux.Exec.Mtp.stepVisible
  have hstep1 : step.val + (1#usize).val ≤ Std.Usize.max := by
    simp only [UScalar.ofNatCore_val_eq]; scalar_tac
  obtain ⟨v, hv, hvv⟩ := add_usize_ok step 1#usize hstep1
  simp only [hv, bind_ok]
  have hv_eq : v.val = step.val + 1 := by rw [hvv]; rfl
  have hsum_u : st.kv_len.val + v.val ≤ Std.Usize.max := by
    rw [hv_eq]; scalar_tac
  obtain ⟨v1, hv1, hv1v⟩ := add_usize_ok st.kv_len v hsum_u
  simp only [hv1, bind_ok]
  rw [ite_eq_right (by scalar_tac)]
  obtain ⟨aft, haft, haftv⟩ := mtp_set_range_refines st.cap st.kv_len v
    (alloc.vec.Vec.deref st.valid) true (Or.inr hsum_u)
  simp only [vec_deref_val] at haftv
  simp only [haft, bind_ok]
  by_cases hlt : col < alloc.vec.Vec.len aft
  · rw [ite_eq_left hlt]
    have hget : alloc.vec.Vec.index (core.slice.index.SliceIndexUsizeSlice Bool) aft col
        ⦃ b => b = aft.val[col.val]'(by scalar_tac) ⦄ := by
      rw [alloc.vec.Vec.index_slice_index]
      exact alloc.vec.Vec.index_usize_spec aft col (by scalar_tac)
    obtain ⟨b, hb, hbv⟩ := eq_ok_of_spec hget
    simp only [hb, bind_ok, ok.injEq, Option.some.injEq]
    rw [hbv, List.getD_eq_getElem?_getD]
    change aft.val[col.val]'(by scalar_tac) =
      (Lux.Exec.Mtp.setSlots st.cap.val st.valid.val
        ((List.range (step.val + 1)).map (st.kv_len.val + ·)) true)[col.val]?.getD false
    rw [← hv_eq, ← haftv, List.getElem?_eq_getElem (by scalar_tac), Option.getD_some]
  · rw [ite_eq_right hlt]
    simp only [ok.injEq, Option.some.injEq]
    rw [List.getD_eq_getElem?_getD]
    change false =
      (Lux.Exec.Mtp.setSlots st.cap.val st.valid.val
        ((List.range (step.val + 1)).map (st.kv_len.val + ·)) true)[col.val]?.getD false
    rw [← hv_eq, ← haftv, List.getElem?_eq_none (by scalar_tac), Option.getD_none]

/-! ## 5. GQA-Folded Attention Refinement -/

theorem gqa_fold_zero (l h i : Std.U64) :
    state_machine.gqa_fold 0#u64 l h i = ok none := by
  unfold state_machine.gqa_fold; simp

theorem gqa_fold_refines (g l h i : Std.U64)
    (hG : 0 < g.val)
    (hmax : (h.val % g.val) * l.val + i.val ≤ Std.U64.max) :
    ∃ kv r : Std.U64,
      state_machine.gqa_fold g l h i = ok (some (kv, r)) ∧
      (kv.val, r.val) = Lux.Exec.Gqa.fold g.val l.val h.val i.val := by
  unfold state_machine.gqa_fold Lux.Exec.Gqa.fold
  rw [ite_eq_right (by scalar_tac)]
  have hkv : ∃ kv : Std.U64, h / g = ok kv ∧ kv.val = h.val / g.val := by
    have hs : h / g ⦃ kv => kv.val = h.val / g.val ⦄ := by step*
    exact eq_ok_of_spec hs
  have hrem : ∃ rem : Std.U64, h % g = ok rem ∧ rem.val = h.val % g.val := by
    have hs : h % g ⦃ rem => rem.val = h.val % g.val ⦄ := by step*
    exact eq_ok_of_spec hs
  obtain ⟨kv, hkv, hkvv⟩ := hkv
  obtain ⟨rem, hrem, hremv⟩ := hrem
  simp only [hkv, hrem, bind_ok]
  obtain ⟨base, hbase, hbasev⟩ := mul_u64_ok rem l (by rw [hremv]; omega)
  simp only [hbase, bind_ok]
  obtain ⟨r, hr, hrv⟩ := add_u64_ok base i (by rw [hbasev, hremv]; exact hmax)
  simp only [hr, bind_ok]
  exact ⟨kv, r, rfl, by rw [hkvv, hrv, hbasev, hremv]⟩

theorem gqa_unfold_zero (g kv r : Std.U64) :
    state_machine.gqa_unfold g 0#u64 kv r = ok none := by
  unfold state_machine.gqa_unfold; simp

theorem gqa_unfold_refines (g l kv r : Std.U64)
    (hL : 0 < l.val)
    (hmax : kv.val * g.val + r.val / l.val ≤ Std.U64.max) :
    ∃ h tok_i : Std.U64,
      state_machine.gqa_unfold g l kv r = ok (some (h, tok_i)) ∧
      (h.val, tok_i.val) = Lux.Exec.Gqa.unfold g.val l.val kv.val r.val := by
  unfold state_machine.gqa_unfold Lux.Exec.Gqa.unfold
  rw [ite_eq_right (by scalar_tac)]
  have hho : ∃ ho : Std.U64, r / l = ok ho ∧ ho.val = r.val / l.val := by
    have hs : r / l ⦃ ho => ho.val = r.val / l.val ⦄ := by step*
    exact eq_ok_of_spec hs
  have hti : ∃ ti : Std.U64, r % l = ok ti ∧ ti.val = r.val % l.val := by
    have hs : r % l ⦃ ti => ti.val = r.val % l.val ⦄ := by step*
    exact eq_ok_of_spec hs
  obtain ⟨ho, hho, hhov⟩ := hho
  obtain ⟨ti, hti, htiv⟩ := hti
  simp only [hho, hti, bind_ok]
  obtain ⟨base, hbase, hbasev⟩ := mul_u64_ok kv g (by omega)
  simp only [hbase, bind_ok]
  obtain ⟨h, hh, hhv⟩ := add_u64_ok base ho (by rw [hbasev, hhov]; exact hmax)
  simp only [hh, bind_ok]
  exact ⟨h, ti, rfl, by rw [hhv, htiv, hbasev, hhov]⟩

/-- Left-inverse bijection directly on Rust `gqa_fold` / `gqa_unfold`. -/
theorem gqa_unfold_fold_bijection (g l h i : Std.U64)
    (hG : 0 < g.val) (hi : i.val < l.val)
    (hmax : (h.val % g.val) * l.val + i.val ≤ Std.U64.max) :
    ∃ kv r : Std.U64,
      state_machine.gqa_fold g l h i = ok (some (kv, r)) ∧
      state_machine.gqa_unfold g l kv r = ok (some (h, i)) := by
  have hL : 0 < l.val := Nat.lt_of_le_of_lt (Nat.zero_le _) hi
  obtain ⟨kv, r, hfold, hfval⟩ := gqa_fold_refines g l h i hG hmax
  have hkv_eq : kv.val = (Lux.Exec.Gqa.fold g.val l.val h.val i.val).1 := congrArg Prod.fst hfval
  have hr_eq : r.val = (Lux.Exec.Gqa.fold g.val l.val h.val i.val).2 := congrArg Prod.snd hfval
  have hinv := Lux.Exec.Gqa.unfold_fold g.val l.val h.val i.val hi
  have hunf_max : kv.val * g.val + r.val / l.val ≤ Std.U64.max := by
    have h1 : kv.val * g.val + r.val / l.val = h.val := by
      rw [hkv_eq, hr_eq]; exact congrArg Prod.fst hinv
    rw [h1]; scalar_tac
  obtain ⟨h', i', hunf, huval⟩ := gqa_unfold_refines g l kv r hL hunf_max
  rw [hkv_eq, hr_eq, hinv] at huval
  have hh' : h' = h := UScalar.eq_of_val_eq (congrArg Prod.fst huval)
  have hi' : i' = i := UScalar.eq_of_val_eq (congrArg Prod.snd huval)
  subst hh'; subst hi'
  exact ⟨kv, r, hfold, hunf⟩

/-- Right-inverse bijection directly on Rust `gqa_unfold` / `gqa_fold`. -/
theorem gqa_fold_unfold_bijection (g l kv r : Std.U64)
    (hG : 0 < g.val) (hL : 0 < l.val) (hr : r.val < g.val * l.val)
    (hmax : kv.val * g.val + r.val / l.val ≤ Std.U64.max) :
    ∃ h tok_i : Std.U64,
      state_machine.gqa_unfold g l kv r = ok (some (h, tok_i)) ∧
      state_machine.gqa_fold g l h tok_i = ok (some (kv, r)) := by
  obtain ⟨h, ti, hunf, huval⟩ := gqa_unfold_refines g l kv r hL hmax
  have hh_eq : h.val = (Lux.Exec.Gqa.unfold g.val l.val kv.val r.val).1 := congrArg Prod.fst huval
  have hti_eq : ti.val = (Lux.Exec.Gqa.unfold g.val l.val kv.val r.val).2 := congrArg Prod.snd huval
  have hinv := Lux.Exec.Gqa.fold_unfold g.val l.val kv.val r.val hG hr
  have hfold_max : (h.val % g.val) * l.val + ti.val ≤ Std.U64.max := by
    have h1 : (h.val % g.val) * l.val + ti.val = r.val := by
      rw [hh_eq, hti_eq]; exact congrArg Prod.snd hinv
    rw [h1]; scalar_tac
  obtain ⟨kv', r', hfold, hfval⟩ := gqa_fold_refines g l h ti hG hfold_max
  rw [hh_eq, hti_eq, hinv] at hfval
  have hkv' : kv' = kv := UScalar.eq_of_val_eq (congrArg Prod.fst hfval)
  have hr' : r' = r := UScalar.eq_of_val_eq (congrArg Prod.snd hfval)
  subst hkv'; subst hr'
  exact ⟨h, ti, hunf, hfold⟩

theorem gqa_verify_visible_oob (bias_ok : Slice Bool) (slot : Slice Std.U64)
    (l i c : Std.Usize) (hc : bias_ok.length ≤ c.val) :
    state_machine.gqa_verify_visible bias_ok slot l i c = ok none := by
  unfold state_machine.gqa_verify_visible
  rw [ite_eq_left (by scalar_tac)]

theorem gqa_verify_visible_refines (bias_ok : Slice Bool) (slot : Slice Std.U64)
    (l i c : Std.Usize)
    (hc : c.val < bias_ok.length)
    (hi : l.val ≤ 1 ∨ i.val < slot.length) :
    state_machine.gqa_verify_visible bias_ok slot l i c =
      ok (some (Lux.Exec.Gqa.verifyVisible
        (fun c' => bias_ok.val.getD c' false)
        (fun i' => (slot.val.getD i' 0#u64).val)
        l.val i.val c.val)) := by
  unfold state_machine.gqa_verify_visible Lux.Exec.Gqa.verifyVisible
  rw [ite_eq_right (by scalar_tac)]
  have hbget : Slice.index_usize bias_ok c ⦃ b => b = bias_ok.val.getD c.val false ⦄ := by
    have hs : Slice.index_usize bias_ok c ⦃ b => b = bias_ok.val[c.val]'hc ⦄ := by step*
    apply WP.spec_mono hs
    intro b hb
    rw [hb, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hc, Option.getD_some]
  obtain ⟨b, hb, hbv⟩ := eq_ok_of_spec hbget
  by_cases hl : l <= 1#usize
  · rw [ite_eq_left hl]
    simp only [hb, bind_ok]
    have hnot : ¬ (1 < l.val) := by scalar_tac
    simp [hbv, hnot]
  · rw [ite_eq_right hl]
    have hlgt : 1 < l.val := by scalar_tac
    have hilt : i.val < slot.length := hi.resolve_left (by omega)
    rw [ite_eq_right (by scalar_tac)]
    simp only [hb, bind_ok]
    cases b
    · simp only [Bool.false_eq_true, ↓reduceIte, ← hbv, Bool.false_and]
    · simp only [↓reduceIte, lift, bind_ok]
      have hc64v := cast_usize_u64_val c
      have hsget : Slice.index_usize slot i ⦃ s => s.val = (slot.val.getD i.val 0#u64).val ⦄ := by
        have hs : Slice.index_usize slot i ⦃ s => s = slot.val[i.val]'hilt ⦄ := by step*
        apply WP.spec_mono hs
        intro s hs
        rw [hs, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hilt, Option.getD_some]
      obtain ⟨s, hs, hsv⟩ := eq_ok_of_spec hsget
      simp only [hs, bind_ok, ← hbv, hlgt, decide_true, Bool.true_and, Bool.not_true,
        Bool.false_or, ok.injEq, Option.some.injEq]
      apply Bool.eq_iff_iff.mpr
      simp only [decide_eq_true_eq, ← hc64v, ← hsv]
      constructor <;> intro h <;> scalar_tac

/-! ## 6. SpecDecode (`verify_greedy`, `cut_eos`, `accept_greedy`) Refinement -/

private theorem verifyGreedy_drop_step (d preds : List ℕ) (i : ℕ)
    (hi : i < d.length) (hp : d.length < preds.length) :
    Lux.Exec.SpecDecode.verifyGreedy (d.drop i) (preds.drop i) =
      if preds[i]'(by omega) = d[i]'hi then
        ((preds[i]'(by omega)) :: (Lux.Exec.SpecDecode.verifyGreedy (d.drop (i + 1)) (preds.drop (i + 1))).1,
         (Lux.Exec.SpecDecode.verifyGreedy (d.drop (i + 1)) (preds.drop (i + 1))).2 + 1)
      else ([preds[i]'(by omega)], 0) := by
  rw [List.drop_eq_getElem_cons hi, List.drop_eq_getElem_cons (by omega : i < preds.length)]
  exact Lux.Exec.SpecDecode.verifyGreedy_cons _ _ _ _

private theorem verify_greedy_loop_spec (draft preds : Slice Std.U32)
    (emitted : alloc.vec.Vec Std.U32) (i : Std.Usize)
    (hp : draft.length < preds.length)
    (hi : i.val ≤ draft.length)
    (hem_len : emitted.length = i.val) :
    state_machine.verify_greedy_loop draft preds emitted i ⦃ res =>
      res.1.val.map (·.val) = emitted.val.map (·.val) ++
        (Lux.Exec.SpecDecode.verifyGreedy ((draft.val.map (·.val)).drop i.val)
          ((preds.val.map (·.val)).drop i.val)).1 ∧
      res.2.val = i.val +
        (Lux.Exec.SpecDecode.verifyGreedy ((draft.val.map (·.val)).drop i.val)
          ((preds.val.map (·.val)).drop i.val)).2 ⦄ := by
  unfold state_machine.verify_greedy_loop
  apply loop.spec_decr_nat
    (measure := fun st => draft.length - st.2.val)
    (inv := fun st => st.2.val ≤ draft.length ∧ st.1.length = st.2.val ∧
      st.1.val.map (·.val) ++
        (Lux.Exec.SpecDecode.verifyGreedy ((draft.val.map (·.val)).drop st.2.val)
          ((preds.val.map (·.val)).drop st.2.val)).1 =
      emitted.val.map (·.val) ++
        (Lux.Exec.SpecDecode.verifyGreedy ((draft.val.map (·.val)).drop i.val)
          ((preds.val.map (·.val)).drop i.val)).1 ∧
      st.2.val +
        (Lux.Exec.SpecDecode.verifyGreedy ((draft.val.map (·.val)).drop st.2.val)
          ((preds.val.map (·.val)).drop st.2.val)).2 =
      i.val +
        (Lux.Exec.SpecDecode.verifyGreedy ((draft.val.map (·.val)).drop i.val)
          ((preds.val.map (·.val)).drop i.val)).2)
  · rintro ⟨em, j⟩ ⟨hj, hlen, hacc1, hacc2⟩
    dsimp only at hj hlen hacc1 hacc2 ⊢
    unfold state_machine.verify_greedy_loop.body
    by_cases hlt : j < Slice.len draft
    · rw [ite_eq_left hlt]
      have hjlt : j.val < draft.length := by scalar_tac
      have hplt : j.val < preds.length := by omega
      have hpush_lt : em.val.length < Std.Usize.max := by
        have hpm : preds.val.length ≤ Std.Usize.max := preds.property
        dsimp only [alloc.vec.Vec.length, Slice.length] at *
        omega
      have hpget : Slice.index_usize preds j ⦃ p => p = preds.val[j.val]'hplt ⦄ := by step*
      apply WP.spec_bind hpget
      intro p hpv
      have hpush : em.push p ⦃ em1 => em1.val = em.val ++ [p] ⦄ :=
        alloc.vec.Vec.push_spec em p hpush_lt
      apply WP.spec_bind hpush
      intro em1 hem1
      have hdget : Slice.index_usize draft j ⦃ d => d = draft.val[j.val]'hjlt ⦄ := by step*
      apply WP.spec_bind hdget
      intro d hdv
      have hstep := verifyGreedy_drop_step (draft.val.map (·.val)) (preds.val.map (·.val)) j.val
        (by simpa using hjlt) (by simpa using hp)
      simp only [List.getElem_map] at hstep
      by_cases hne : (p != d) = true
      · rw [ite_eq_left hne]
        simp only [WP.spec_ok]
        have hne_pd : p ≠ d := by simpa using hne
        have hne_val : (preds.val[j.val]'hplt).val ≠ (draft.val[j.val]'hjlt).val := by
          rw [← hpv, ← hdv]; intro heq; exact hne_pd (UScalar.eq_of_val_eq heq)
        rw [ite_eq_right hne_val] at hstep
        rw [← hacc1, ← hacc2, hstep]
        simp [hem1, hpv]
      · rw [ite_eq_right hne]
        have hinc : j + 1#usize ⦃ j1 => j1.val = j.val + 1 ⦄ := by step*
        apply WP.spec_bind hinc
        intro j1 hj1
        simp only [WP.spec_ok]
        have heq_val : (preds.val[j.val]'hplt).val = (draft.val[j.val]'hjlt).val := by
          rw [← hpv, ← hdv]; simpa using hne
        rw [ite_eq_left heq_val] at hstep
        refine ⟨⟨by scalar_tac, by simp [hem1, hlen, hj1], ?_, ?_⟩, by scalar_tac⟩
        · rw [← hacc1, hstep, hem1, List.map_append, hj1]
          simp [hpv]
        · rw [← hacc2, hstep, hj1]; omega
    · rw [ite_eq_right hlt]
      have hjeq : j.val = draft.length := by scalar_tac
      have hpush_lt : em.val.length < Std.Usize.max := by
        have hpm : preds.val.length ≤ Std.Usize.max := preds.property
        dsimp only [alloc.vec.Vec.length, Slice.length] at *
        omega
      have hpget : Slice.index_usize preds (Slice.len draft)
          ⦃ p => p = preds.val[draft.length]'hp ⦄ := by step*
      apply WP.spec_bind hpget
      intro p hpv
      have hpush : em.push p ⦃ em1 => em1.val = em.val ++ [p] ⦄ :=
        alloc.vec.Vec.push_spec em p hpush_lt
      apply WP.spec_bind hpush
      intro em1 hem1
      simp only [WP.spec_ok]
      have hdrop_nil : (draft.val.map (·.val)).drop j.val = [] := by
        rw [List.drop_eq_nil_iff]; simp [hjeq]
      have hvg : Lux.Exec.SpecDecode.verifyGreedy ((draft.val.map (·.val)).drop j.val)
          ((preds.val.map (·.val)).drop j.val) = ([p.val], 0) := by
        rw [hdrop_nil, Lux.Exec.SpecDecode.verifyGreedy_nil]
        simp only [List.getD_eq_getElem?_getD, List.getElem?_drop, Nat.add_zero, hjeq,
          List.getElem?_map, List.getElem?_eq_getElem hp, Option.map_some, Option.getD_some, hpv]
      rw [← hacc1, ← hacc2, hvg]
      simp [hem1, hjeq]
  · exact ⟨hi, hem_len, rfl, rfl⟩

theorem verify_greedy_short (draft preds : Slice Std.U32) (h : preds.length ≤ draft.length) :
    state_machine.verify_greedy draft preds = ok none := by
  unfold state_machine.verify_greedy
  rw [ite_eq_left (by scalar_tac)]

theorem verify_greedy_refines (draft preds : Slice Std.U32) (h : draft.length < preds.length) :
    ∃ em acc, state_machine.verify_greedy draft preds = ok (some (em, acc)) ∧
      (em.val.map (·.val), acc.val) =
        Lux.Exec.SpecDecode.verifyGreedy (draft.val.map (·.val)) (preds.val.map (·.val)) := by
  unfold state_machine.verify_greedy
  rw [ite_eq_right (by scalar_tac)]
  have hs := verify_greedy_loop_spec draft preds (alloc.vec.Vec.new Std.U32) 0#usize h (by simp) (by simp)
  obtain ⟨⟨em, acc⟩, hres, h1, h2⟩ := eq_ok_of_spec hs
  simp only [hres, bind_ok]
  refine ⟨em, acc, rfl, ?_⟩
  simp only [alloc.vec.Vec.new, alloc.vec.Vec.from_val, List.map_nil, List.nil_append,
    UScalar.ofNatCore_val_eq, List.drop_zero, Nat.zero_add] at h1 h2
  exact Prod.ext h1 h2

private theorem cutEos_drop_step (eos : Option ℕ) (l : List ℕ) (i : ℕ) (hi : i < l.length) :
    Lux.Exec.SpecDecode.cutEos eos (l.drop i) =
      match eos with
      | none => l[i]'hi :: Lux.Exec.SpecDecode.cutEos none (l.drop (i + 1))
      | some e =>
        if l[i]'hi = e then [l[i]'hi]
        else l[i]'hi :: Lux.Exec.SpecDecode.cutEos (some e) (l.drop (i + 1)) := by
  rw [List.drop_eq_getElem_cons hi]
  cases eos with
  | none => rfl
  | some e => exact Lux.Exec.SpecDecode.cutEos_cons e _ _

private theorem cut_eos_loop_spec (eos : Option Std.U32) (tokens : Slice Std.U32)
    (out : alloc.vec.Vec Std.U32) (i : Std.Usize)
    (hi : i.val ≤ tokens.length)
    (hlen : out.length = i.val) :
    state_machine.cut_eos_loop eos tokens out i ⦃ res =>
      res.val.map (·.val) = out.val.map (·.val) ++
        Lux.Exec.SpecDecode.cutEos (eos.map (·.val)) ((tokens.val.map (·.val)).drop i.val) ⦄ := by
  unfold state_machine.cut_eos_loop
  apply loop.spec_decr_nat
    (measure := fun st => tokens.length - st.2.2.val)
    (inv := fun st => st.1 = eos ∧ st.2.2.val ≤ tokens.length ∧ st.2.1.length = st.2.2.val ∧
      st.2.1.val.map (·.val) ++
        Lux.Exec.SpecDecode.cutEos (eos.map (·.val)) ((tokens.val.map (·.val)).drop st.2.2.val) =
      out.val.map (·.val) ++
        Lux.Exec.SpecDecode.cutEos (eos.map (·.val)) ((tokens.val.map (·.val)).drop i.val))
  · rintro ⟨eCur, em, j⟩ ⟨heq_e, hj, hlem, hacc⟩
    dsimp only at heq_e hj hlem hacc ⊢
    rcases heq_e.symm with rfl
    unfold state_machine.cut_eos_loop.body
    by_cases hlt : j < Slice.len tokens
    · rw [ite_eq_left hlt]
      have hjlt : j.val < tokens.length := by scalar_tac
      have hpush_lt : em.val.length < Std.Usize.max := by
        have htm : tokens.val.length ≤ Std.Usize.max := tokens.property
        dsimp only [alloc.vec.Vec.length, Slice.length] at *
        omega
      have htget : Slice.index_usize tokens j ⦃ tok => tok = tokens.val[j.val]'hjlt ⦄ := by step*
      apply WP.spec_bind htget
      intro tok htok
      have hpush : em.push tok ⦃ em1 => em1.val = em.val ++ [tok] ⦄ :=
        alloc.vec.Vec.push_spec em tok hpush_lt
      apply WP.spec_bind hpush
      intro em1 hem1
      have hstep := cutEos_drop_step (eos.map (·.val)) (tokens.val.map (·.val)) j.val
        (by simpa using hjlt)
      simp only [List.getElem_map] at hstep
      cases eos with
      | none =>
        simp only [Option.map_none] at hstep hacc ⊢
        have hinc : j + 1#usize ⦃ j1 => j1.val = j.val + 1 ⦄ := by step*
        apply WP.spec_bind hinc
        intro j1 hj1
        simp only [WP.spec_ok]
        refine ⟨⟨trivial, by scalar_tac, by simp [hem1, hlem, hj1], ?_⟩, by scalar_tac⟩
        rw [← hacc, hstep, hem1, List.map_append, hj1]; simp [htok]
      | some e =>
        simp only [Option.map_some] at hstep hacc ⊢
        by_cases hte : tok = e
        · rw [ite_eq_left hte]
          simp only [WP.spec_ok]
          have hveq : (tokens.val[j.val]'hjlt).val = e.val := by rw [← htok, hte]
          rw [ite_eq_left hveq] at hstep
          rw [← hacc, hstep, hem1, List.map_append]; simp [htok]
        · rw [ite_eq_right hte]
          have hinc : j + 1#usize ⦃ j1 => j1.val = j.val + 1 ⦄ := by step*
          apply WP.spec_bind hinc
          intro j1 hj1
          simp only [WP.spec_ok]
          have hvne : (tokens.val[j.val]'hjlt).val ≠ e.val := by
            rw [← htok]; intro heq; exact hte (UScalar.eq_of_val_eq heq)
          rw [ite_eq_right hvne] at hstep
          refine ⟨⟨trivial, by scalar_tac, by simp [hem1, hlem, hj1], ?_⟩, by scalar_tac⟩
          rw [← hacc, hstep, hem1, List.map_append, hj1]; simp [htok]
    · rw [ite_eq_right hlt]
      simp only [WP.spec_ok]
      have hjeq : j.val = tokens.length := by scalar_tac
      have hdrop_nil : (tokens.val.map (·.val)).drop j.val = [] := by
        rw [List.drop_eq_nil_iff]; simp [hjeq]
      have hcut_nil : Lux.Exec.SpecDecode.cutEos (eos.map (·.val)) [] = [] := by
        cases eos <;> rfl
      rw [← hacc, hdrop_nil, hcut_nil, List.append_nil]
  · exact ⟨rfl, hi, hlen, rfl⟩

theorem cut_eos_refines (eos : Option Std.U32) (tokens : Slice Std.U32) :
    ∃ out : alloc.vec.Vec Std.U32,
      state_machine.cut_eos eos tokens = ok out ∧
      out.val.map (·.val) = Lux.Exec.SpecDecode.cutEos (eos.map (·.val)) (tokens.val.map (·.val)) := by
  unfold state_machine.cut_eos
  have hs := cut_eos_loop_spec eos tokens (alloc.vec.Vec.new Std.U32) 0#usize (by simp) (by simp)
  obtain ⟨out, hout, houtv⟩ := eq_ok_of_spec hs
  refine ⟨out, hout, ?_⟩
  simp only [alloc.vec.Vec.new, alloc.vec.Vec.from_val, List.map_nil, List.nil_append,
    UScalar.ofNatCore_val_eq, List.drop_zero] at houtv
  exact houtv

theorem accept_greedy_short (fixes : state_machine.Fixes) (eos : Option Std.U32)
    (draft preds : Slice Std.U32) (h : preds.length ≤ draft.length) :
    state_machine.accept_greedy fixes eos draft preds = ok none := by
  unfold state_machine.accept_greedy
  rw [verify_greedy_short draft preds h, bind_ok]

theorem accept_greedy_refines (fixes : state_machine.Fixes) (eos : Option Std.U32)
    (draft preds : Slice Std.U32) (h : draft.length < preds.length) :
    ∃ em acc, state_machine.accept_greedy fixes eos draft preds = ok (some (em, acc)) ∧
      (em.val.map (·.val), acc.val) =
        Lux.Exec.SpecDecode.acceptGreedy (toExecFixes fixes) (eos.map (·.val))
          (draft.val.map (·.val)) (preds.val.map (·.val)) := by
  unfold state_machine.accept_greedy Lux.Exec.SpecDecode.acceptGreedy
  obtain ⟨em0, acc0, hv, hvv⟩ := verify_greedy_refines draft preds h
  simp only [hv, bind_ok]
  cases hf : fixes.eos_in_accepted
  · simp only [Bool.false_eq_true, ↓reduceIte, toExecFixes, hf]
    exact ⟨em0, acc0, rfl, hvv⟩
  · simp only [↓reduceIte, toExecFixes, hf]
    obtain ⟨cut, hcut, hcutv⟩ := cut_eos_refines eos (alloc.vec.Vec.deref em0)
    simp only [vec_deref_val] at hcutv
    have hfst : em0.val.map (·.val) =
        (Lux.Exec.SpecDecode.verifyGreedy (draft.val.map (·.val)) (preds.val.map (·.val))).1 :=
      congrArg Prod.fst hvv
    rw [hfst] at hcutv
    by_cases hemp : cut.length = 0
    · refine ⟨cut, 0#usize, ?_, ?_⟩
      · show (do
          let cut ← state_machine.cut_eos eos em0.deref
          let b ← alloc.vec.Vec.is_empty cut
          if b then ok (some (cut, 0#usize))
          else
            let acc ← alloc.vec.Vec.len cut - 1#usize
            ok (some (cut, acc))) = ok (some (cut, 0#usize))
        simp only [hcut, bind_ok, alloc.vec.Vec.is_empty, hemp, decide_true, ↓reduceIte]
      · have hlen0 : (cut.val.map (·.val)).length = 0 := by simpa using hemp
        rw [hcutv] at hlen0
        exact Prod.ext hcutv (by simp [hlen0])
    · have hsub : ∃ acc : Std.Usize,
          alloc.vec.Vec.len cut - 1#usize = ok acc ∧ acc.val = cut.length - 1 := by
        have hs : alloc.vec.Vec.len cut - 1#usize ⦃ acc => acc.val = cut.length - 1 ⦄ := by step*
        exact eq_ok_of_spec hs
      obtain ⟨acc, hacc, haccv⟩ := hsub
      refine ⟨cut, acc, ?_, ?_⟩
      · show (do
          let cut ← state_machine.cut_eos eos em0.deref
          let b ← alloc.vec.Vec.is_empty cut
          if b then ok (some (cut, 0#usize))
          else
            let acc ← alloc.vec.Vec.len cut - 1#usize
            ok (some (cut, acc))) = ok (some (cut, acc))
        simp only [hcut, bind_ok, alloc.vec.Vec.is_empty, hemp, decide_false, Bool.false_eq_true,
          ↓reduceIte, hacc]
      · have hlen_eq : (Lux.Exec.SpecDecode.cutEos (eos.map (·.val))
          (Lux.Exec.SpecDecode.verifyGreedy (draft.val.map (·.val))
            (preds.val.map (·.val))).1).length = cut.length := by
          rw [← hcutv, List.length_map]
        exact Prod.ext hcutv (by rw [haccv, hlen_eq])

end Lux.Refine.V09

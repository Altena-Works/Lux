import Lux.Exec.Schedule
import Lux.Rust.LuxVerifiedCore

/-!
# `Lux.Refine.Schedule`: Rust `lux_verified_core::schedule` refines `Lux.Exec.Schedule`

Proves that the Aeneas-extracted Rust schedule and looped-layer geometry functions (`depth_den`,
`in_peak`, `sched_a`, `sched_b`, `sched_c3`, `sched_group_size`, `groups_for`, `select_sched`,
`core_length`, `is_flat`, `logical_layer_count`, `execution_order`, `physical_to_logical_map`,
`unroll_layer_types`, `is_full_attention`, `nope_dim`, `gqa_group_size`, `zone_partition`,
`full_attention_indices`, `inkling_schedule`, `logical_num_layers`, `max_layer_depth_den`)
return `Result.ok` matching `Lux.Exec.Schedule` under no-overflow preconditions.
-/

open Aeneas Aeneas.Std Result
open Lux.Rust

namespace Lux.Refine.Schedule

open Lux.Exec.Schedule (depthDen inPeak schedA schedB schedC3 Sched groupsFor selectSched
  LoopedLayerSchedule LayerKind Profile zonePartition fullIdx inklingSchedule)

/-! ## Conversion helpers -/

theorem eq_ok_of_spec {α : Type} {x : Result α} {P : α → Prop} (h : x ⦃ r => P r ⦄) :
    ∃ r, x = ok r ∧ P r := by
  cases x <;> simp_all

theorem rMax_div_lt_iff {a b : ℕ} (hb : 0 < b) : U64.rMax / b < a ↔ Std.U64.max < a * b := by
  rw [Nat.div_lt_iff_lt_mul hb, U64.max_eq, U64.rMax]

theorem ucast_val {src tgt : UScalarTy} (x : UScalar src) (h : x.val ≤ UScalar.max tgt) :
    (UScalar.cast tgt x).val = x.val := by
  have hs := UScalar.cast_inBounds_spec tgt x h
  simpa [lift] using hs

theorem ucast_usize_u64 (x : Std.Usize) : (UScalar.cast .U64 x).val = x.val :=
  ucast_val x (by
    have h1 := x.hBounds
    have h2 : 2 ^ UScalarTy.Usize.numBits ≤ 2 ^ 64 := by
      simp only [UScalarTy.numBits]
      rcases System.Platform.numBits_eq with h | h <;> simp [h]
    simp only [UScalar.max, UScalarTy.numBits]
    omega)

theorem ucast_u64_usize (x : Std.U64) (h : x.val ≤ Usize.max) : (UScalar.cast .Usize x).val = x.val :=
  ucast_val x (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac)

def toExecSched : schedule.Sched → Sched
  | .None => .none
  | .A => .a
  | .B => .b
  | .C3 => .c3

def toExecLoop (s : schedule.LoopedLayerSchedule) : LoopedLayerSchedule where
  physicalLayers := s.physical_layers.val
  coreStart := s.core_start.val
  coreEnd := s.core_end.val
  numPasses := s.num_passes.val

def toExecKind : schedule.LayerKind → LayerKind
  | .FullAttention => .fullAttention
  | .LinearAttention => .linearAttention
  | .SlidingAttention => .slidingAttention
  | .MlaSparse => .mlaSparse
  | .QsaSparse => .qsaSparse

def schedFn : Sched → Nat → Nat → Nat
  | .none => fun _ _ => 1
  | .a => schedA
  | .b => schedB
  | .c3 => schedC3

/-! ## Arithmetic helpers -/

theorem add_u64_ok (a b : Std.U64) (h : a.val + b.val ≤ Std.U64.max) :
    ∃ r : Std.U64, schedule.add_u64 a b = ok (some r) ∧ r.val = a.val + b.val := by
  have hs : schedule.add_u64 a b ⦃ o => ∃ r : Std.U64, o = some r ∧ r.val = a.val + b.val ⦄ := by
    unfold schedule.add_u64
    step* <;> simp_all only [U64.rMax, UScalar.ofNatCore_val_eq] <;> scalar_tac
  obtain ⟨_, hx, r, rfl, hr⟩ := eq_ok_of_spec hs
  exact ⟨r, hx, hr⟩

theorem add_u64_none (a b : Std.U64) (h : Std.U64.max < a.val + b.val) :
    schedule.add_u64 a b = ok none := by
  have hs : schedule.add_u64 a b ⦃ o => o = none ⦄ := by
    unfold schedule.add_u64
    step* <;> simp_all only [U64.rMax, UScalar.ofNatCore_val_eq] <;> scalar_tac
  obtain ⟨_, hx, rfl⟩ := eq_ok_of_spec hs
  exact hx

theorem mul_u64_ok (a b : Std.U64) (h : a.val * b.val ≤ Std.U64.max) :
    ∃ r : Std.U64, schedule.mul_u64 a b = ok (some r) ∧ r.val = a.val * b.val := by
  have hs : schedule.mul_u64 a b ⦃ o => ∃ r : Std.U64, o = some r ∧ r.val = a.val * b.val ⦄ := by
    unfold schedule.mul_u64
    step*
    have hb : 0 < b.val := by scalar_tac
    have : i.val < a.val := by scalar_tac
    rw [i_post, rMax_div_lt_iff hb] at this
    omega
  obtain ⟨_, hx, r, rfl, hr⟩ := eq_ok_of_spec hs
  exact ⟨r, hx, hr⟩

theorem mul_u64_none (a b : Std.U64) (h : Std.U64.max < a.val * b.val) :
    schedule.mul_u64 a b = ok none := by
  have hs : schedule.mul_u64 a b ⦃ o => o = none ⦄ := by
    unfold schedule.mul_u64
    step*
    have hb : 0 < b.val := by scalar_tac
    have : ¬ i.val < a.val := by scalar_tac
    rw [i_post, rMax_div_lt_iff hb] at this
    omega
  obtain ⟨_, hx, rfl⟩ := eq_ok_of_spec hs
  exact hx

theorem max_u64_ok (a b : Std.U64) :
    ∃ r : Std.U64, schedule.max_u64 a b = ok r ∧ r.val = max a.val b.val := by
  have hs : schedule.max_u64 a b ⦃ r => r.val = max a.val b.val ⦄ := by
    unfold schedule.max_u64
    step* <;> scalar_tac
  exact eq_ok_of_spec hs

theorem max_usize_ok (a b : Std.Usize) :
    ∃ r : Std.Usize, schedule.max_usize a b = ok r ∧ r.val = max a.val b.val := by
  have hs : schedule.max_usize a b ⦃ r => r.val = max a.val b.val ⦄ := by
    unfold schedule.max_usize
    step* <;> scalar_tac
  exact eq_ok_of_spec hs

/-! ## Sched A / B / C3 -/

theorem depth_den_refines (num_layers : Std.U64) :
    ∃ r : Std.U64, schedule.depth_den num_layers = ok r ∧ r.val = depthDen num_layers.val := by
  have hs : schedule.depth_den num_layers ⦃ r => r.val = depthDen num_layers.val ⦄ := by
    unfold schedule.depth_den depthDen
    step* <;> scalar_tac
  exact eq_ok_of_spec hs

theorem in_peak_refines_ok (num_layers lid : Std.U64)
    (hden : 11 * depthDen num_layers.val ≤ Std.U64.max)
    (hlid : 20 * lid.val ≤ Std.U64.max) :
    schedule.in_peak num_layers lid = ok (some (inPeak num_layers.val lid.val)) := by
  obtain ⟨den, hden_eq, hden_v⟩ := depth_den_refines num_layers
  obtain ⟨lhs1, h1, h1v⟩ := mul_u64_ok 11#u64 den (by simpa [hden_v] using hden)
  obtain ⟨rhs1, h2, h2v⟩ := mul_u64_ok 20#u64 lid (by simpa using hlid)
  obtain ⟨lhs2, h3, h3v⟩ := mul_u64_ok 10#u64 lid (by simp; omega)
  obtain ⟨rhs2, h4, h4v⟩ := mul_u64_ok 9#u64 den (by simp [hden_v]; omega)
  have hs : schedule.in_peak num_layers lid ⦃ o => o = some (inPeak num_layers.val lid.val) ⦄ := by
    unfold schedule.in_peak
    simp only [hden_eq, h1, h2, h3, h4, bind_ok]
    step* <;> simp only [inPeak] <;>
    · simp only [UScalar.ofNatCore_val_eq] at h1v h2v h3v h4v
      by_cases c1 : 11 * depthDen num_layers.val ≤ 20 * lid.val <;>
      by_cases c2 : 10 * lid.val ≤ 9 * depthDen num_layers.val <;>
      simp [c1, c2] <;> scalar_tac
  obtain ⟨_, ho, rfl⟩ := eq_ok_of_spec hs
  exact ho

theorem sched_a_refines_ok (num_layers lid : Std.U64)
    (hden : 11 * depthDen num_layers.val ≤ Std.U64.max)
    (hlid : 20 * lid.val ≤ Std.U64.max) :
    ∃ r : Std.U64, schedule.sched_a num_layers lid = ok (some r) ∧
      r.val = schedA num_layers.val lid.val := by
  have hp := in_peak_refines_ok num_layers lid hden hlid
  unfold schedule.sched_a schedA
  rw [hp, bind_ok]
  cases inPeak num_layers.val lid.val <;> simp

theorem sched_b_refines_ok (num_layers lid : Std.U64)
    (hden : 11 * depthDen num_layers.val ≤ Std.U64.max)
    (hlid : 20 * lid.val ≤ Std.U64.max) :
    ∃ r : Std.U64, schedule.sched_b num_layers lid = ok (some r) ∧
      r.val = schedB num_layers.val lid.val := by
  have hp := in_peak_refines_ok num_layers lid hden hlid
  unfold schedule.sched_b schedB
  rw [hp, bind_ok]
  cases inPeak num_layers.val lid.val <;> simp

theorem sched_c3_refines_ok (num_layers lid : Std.U64)
    (hlid : 2 * lid.val ≤ Std.U64.max) :
    ∃ r : Std.U64, schedule.sched_c3 num_layers lid = ok (some r) ∧
      r.val = schedC3 num_layers.val lid.val := by
  obtain ⟨den, hden_eq, hden_v⟩ := depth_den_refines num_layers
  obtain ⟨two_lid, hmul, hmulv⟩ := mul_u64_ok 2#u64 lid (by simpa using hlid)
  simp only [UScalar.ofNatCore_val_eq] at hmulv
  unfold schedule.sched_c3 schedC3
  simp only [hden_eq, hmul, bind_ok]
  by_cases hlt : two_lid < den
  · refine ⟨128#u64, by simp [hlt], ?_⟩
    simp only [UScalar.ofNatCore_val_eq]
    rw [ite_eq_left (by scalar_tac)]
  · refine ⟨32#u64, by simp [hlt], ?_⟩
    simp only [UScalar.ofNatCore_val_eq]
    rw [ite_eq_right (by scalar_tac)]

theorem sched_group_size_refines_ok (s : schedule.Sched) (num_layers lid : Std.U64)
    (hden : 11 * depthDen num_layers.val ≤ Std.U64.max)
    (hlid : 20 * lid.val ≤ Std.U64.max) :
    ∃ r : Std.U64, schedule.sched_group_size s num_layers lid = ok (some r) ∧
      r.val = schedFn (toExecSched s) num_layers.val lid.val := by
  cases s with
  | None => exact ⟨1#u64, rfl, rfl⟩
  | A => exact sched_a_refines_ok num_layers lid hden hlid
  | B => exact sched_b_refines_ok num_layers lid hden hlid
  | C3 => exact sched_c3_refines_ok num_layers lid (by omega)

/-! ## `groups_for` and `select_sched` -/

private theorem groups_for_loop_spec (s : schedule.Sched) (num_layers : Std.U64)
    (kv_layers : Slice Std.U64)
    (hden : 11 * depthDen num_layers.val ≤ Std.U64.max)
    (hkv : ∀ x ∈ kv_layers.val, 20 * x.val ≤ Std.U64.max)
    (out0 : alloc.vec.Vec (Std.U64 × Std.U64)) (i0 : Std.Usize)
    (hInv : i0.val ≤ kv_layers.val.length ∧
      out0.val.map (fun p => (p.1.val, p.2.val)) =
        groupsFor (schedFn (toExecSched s)) num_layers.val
          ((kv_layers.val.take i0.val).map UScalar.val)) :
    schedule.groups_for_loop s num_layers kv_layers out0 i0 ⦃ o =>
      ∃ out : alloc.vec.Vec (Std.U64 × Std.U64), o = some out ∧
        out.val.map (fun p => (p.1.val, p.2.val)) =
          groupsFor (schedFn (toExecSched s)) num_layers.val (kv_layers.val.map UScalar.val) ⦄ := by
  unfold schedule.groups_for_loop
  apply loop.spec_decr_nat
    (measure := fun st => kv_layers.val.length - st.2.val)
    (inv := fun st => st.2.val ≤ kv_layers.val.length ∧
      st.1.val.map (fun p => (p.1.val, p.2.val)) =
        groupsFor (schedFn (toExecSched s)) num_layers.val
          ((kv_layers.val.take st.2.val).map UScalar.val))
  · intro ⟨out, i⟩ ⟨hi, hout⟩
    dsimp only at hi hout
    unfold schedule.groups_for_loop.body
    by_cases hlt : i < Slice.len kv_layers
    · have hlt' : i.val < kv_layers.val.length := by scalar_tac
      have hlen_out : out.val.length = i.val := by
        have h1 := congrArg List.length hout
        simp only [List.length_map, groupsFor, List.length_take] at h1
        omega
      have hpush_lt : out.val.length < Usize.max := by
        have := kv_layers.length_ineq; omega
      have hmem : kv_layers.val[i.val]'hlt' ∈ kv_layers.val := List.getElem_mem hlt'
      obtain ⟨g, hg, hgv⟩ := sched_group_size_refines_ok s num_layers (kv_layers.val[i.val]'hlt') hden
        (hkv _ hmem)
      simp only [hlt, ↓reduceIte]
      step as ⟨lid, hlid⟩
      rw [hlid] at *
      simp only [hg, bind_ok]
      step*
      refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [out1_post, List.map_append, hout, List.map_singleton, hgv]
      have htake : kv_layers.val.take (i.val + 1) =
          kv_layers.val.take i.val ++ [kv_layers.val[i.val]'hlt'] :=
        List.take_succ_eq_append_getElem hlt'
      have hi2' : i2.val = i.val + 1 := by scalar_tac
      rw [hi2', htake, List.map_append, List.map_singleton]
      simp [groupsFor]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = kv_layers.val.length := by scalar_tac
      refine ⟨out, rfl, ?_⟩
      rw [hout, heq, List.take_length]
  · exact hInv

theorem groups_for_refines_ok (s : schedule.Sched) (num_layers : Std.U64)
    (kv_layers : Slice Std.U64)
    (hden : 11 * depthDen num_layers.val ≤ Std.U64.max)
    (hkv : ∀ x ∈ kv_layers.val, 20 * x.val ≤ Std.U64.max) :
    ∃ out : alloc.vec.Vec (Std.U64 × Std.U64),
      schedule.groups_for s num_layers kv_layers = ok (some out) ∧
      out.val.map (fun p => (p.1.val, p.2.val)) =
        groupsFor (schedFn (toExecSched s)) num_layers.val (kv_layers.val.map UScalar.val) := by
  have hs := groups_for_loop_spec s num_layers kv_layers hden hkv
    (alloc.vec.Vec.new (Std.U64 × Std.U64)) 0#usize (by simp [groupsFor])
  obtain ⟨_, ho, out, rfl, hout⟩ := eq_ok_of_spec hs
  exact ⟨out, ho, hout⟩

private theorem select_sched_loop_spec (m : Slice (Std.U64 × Std.U64))
    (out0 : alloc.vec.Vec (Std.U64 × Std.U64)) (i0 : Std.Usize)
    (hInv : i0.val ≤ m.val.length ∧ out0.val = m.val.take i0.val) :
    schedule.select_sched_loop m out0 i0 ⦃ out => out.val = m.val ⦄ := by
  unfold schedule.select_sched_loop
  apply loop.spec_decr_nat
    (measure := fun st => m.val.length - st.2.val)
    (inv := fun st => st.2.val ≤ m.val.length ∧ st.1.val = m.val.take st.2.val)
  · intro ⟨out, i⟩ ⟨hi, hout⟩
    dsimp only at hi hout
    unfold schedule.select_sched_loop.body
    by_cases hlt : i < Slice.len m
    · have hlt' : i.val < m.val.length := by scalar_tac
      have hpush_lt : out.val.length < Usize.max := by
        rw [hout, List.length_take]; have := m.length_ineq; omega
      simp only [hlt, ↓reduceIte]
      step*
      refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [out1_post, hout, p_post]
      have hi2' : i2.val = i.val + 1 := by scalar_tac
      rw [hi2', List.take_succ_eq_append_getElem hlt']
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = m.val.length := by scalar_tac
      rw [hout, heq, List.take_length]
  · exact hInv

private theorem sched_eq_refines (a b : schedule.Sched) :
    schedule.Sched.Insts.CoreCmpPartialEqSched.eq a b =
      ok (toExecSched a == toExecSched b) := by
  cases a <;> cases b <;>
    simp [schedule.Sched.Insts.CoreCmpPartialEqSched.eq, toExecSched,
      schedule.Sched.read_discriminant]

theorem select_sched_refines_ok (explicit : Option (Slice (Std.U64 × Std.U64)))
    (use_c3 use_b use_a : Bool) (cfg : schedule.Sched) (num_layers : Std.U64)
    (kv_layers : Slice Std.U64)
    (hden : 11 * depthDen num_layers.val ≤ Std.U64.max)
    (hkv : ∀ x ∈ kv_layers.val, 20 * x.val ≤ Std.U64.max) :
    ∃ out : alloc.vec.Vec (Std.U64 × Std.U64),
      schedule.select_sched explicit use_c3 use_b use_a cfg num_layers kv_layers = ok (some out) ∧
      out.val.map (fun p => (p.1.val, p.2.val)) =
        selectSched (explicit.map fun m => m.val.map fun p => (p.1.val, p.2.val))
          use_c3 use_b use_a (toExecSched cfg) num_layers.val (kv_layers.val.map UScalar.val) := by
  cases explicit with
  | some m =>
    have hs := select_sched_loop_spec m (alloc.vec.Vec.new _) 0#usize (by simp)
    obtain ⟨out, hout, houtv⟩ := eq_ok_of_spec hs
    refine ⟨out, ?_, ?_⟩
    · simp only [schedule.select_sched, hout, bind_ok]
    · simp only [selectSched, Option.map_some, houtv]
  | none =>
    unfold schedule.select_sched selectSched
    simp only [Option.map_none, sched_eq_refines, bind_ok]
    cases use_c3
    · cases cfg <;> simp only [toExecSched, Bool.false_eq_true, ↓reduceIte, Bool.false_or,
        beq_self_eq_true]
      · cases use_b
        · cases use_a
          · obtain ⟨out, ho, hv⟩ := groups_for_refines_ok .None num_layers kv_layers hden hkv
            exact ⟨out, by simpa [toExecSched] using ho, by simpa [groupsFor, schedFn, toExecSched] using hv⟩
          · obtain ⟨out, ho, hv⟩ := groups_for_refines_ok .A num_layers kv_layers hden hkv
            exact ⟨out, by simpa [toExecSched] using ho, by simpa [schedFn, toExecSched] using hv⟩
        · obtain ⟨out, ho, hv⟩ := groups_for_refines_ok .B num_layers kv_layers hden hkv
          exact ⟨out, by simpa [toExecSched] using ho, by simpa [schedFn, toExecSched] using hv⟩
      · cases use_b
        · obtain ⟨out, ho, hv⟩ := groups_for_refines_ok .A num_layers kv_layers hden hkv
          cases use_a <;>
            exact ⟨out, by simpa [toExecSched] using ho, by simpa [schedFn, toExecSched] using hv⟩
        · obtain ⟨out, ho, hv⟩ := groups_for_refines_ok .B num_layers kv_layers hden hkv
          exact ⟨out, by simpa [toExecSched] using ho, by simpa [schedFn, toExecSched] using hv⟩
      · obtain ⟨out, ho, hv⟩ := groups_for_refines_ok .B num_layers kv_layers hden hkv
        cases use_b <;>
          exact ⟨out, by simpa [toExecSched] using ho, by simpa [schedFn, toExecSched] using hv⟩
      · obtain ⟨out, ho, hv⟩ := groups_for_refines_ok .C3 num_layers kv_layers hden hkv
        exact ⟨out, by simpa [toExecSched] using ho, by simpa [schedFn, toExecSched] using hv⟩
    · simp only [↓reduceIte, Bool.true_or]
      obtain ⟨out, ho, hv⟩ := groups_for_refines_ok .C3 num_layers kv_layers hden hkv
      exact ⟨out, ho, by simpa [schedFn, toExecSched] using hv⟩

/-! ## Looped layer schedule -/

theorem core_length_refines (s : schedule.LoopedLayerSchedule) :
    ∃ r : Std.U64, schedule.core_length s = ok r ∧ r.val = (toExecLoop s).coreLength := by
  have hs : schedule.core_length s ⦃ r => r.val = (toExecLoop s).coreLength ⦄ := by
    unfold schedule.core_length LoopedLayerSchedule.coreLength toExecLoop
    step*; scalar_tac
  exact eq_ok_of_spec hs

theorem is_flat_refines (s : schedule.LoopedLayerSchedule) :
    schedule.is_flat s = ok (decide (toExecLoop s).flat) := by
  obtain ⟨cl, hcl, hclv⟩ := core_length_refines s
  have hs : schedule.is_flat s ⦃ b => b = decide (toExecLoop s).flat ⦄ := by
    unfold schedule.is_flat
    simp only [hcl, bind_ok]
    step*
    · symm; apply decide_eq_true
      unfold LoopedLayerSchedule.flat toExecLoop
      left; scalar_tac
    · by_cases h0 : cl = 0#u64
      · simp only [h0, decide_true]
        symm; apply decide_eq_true
        unfold LoopedLayerSchedule.flat
        right; rw [← hclv, h0]; rfl
      · simp only [h0, decide_false]
        symm; apply decide_eq_false
        unfold LoopedLayerSchedule.flat
        rw [← hclv]
        intro h; rcases h with h | h
        · unfold toExecLoop at h; scalar_tac
        · scalar_tac
  obtain ⟨b, hb, rfl⟩ := eq_ok_of_spec hs
  exact hb

theorem logical_layer_count_refines_ok (s : schedule.LoopedLayerSchedule)
    (h : (toExecLoop s).logicalLayerCount ≤ Std.U64.max) :
    ∃ r : Std.U64, schedule.logical_layer_count s = ok (some r) ∧
      r.val = (toExecLoop s).logicalLayerCount := by
  have hflat := is_flat_refines s
  unfold schedule.logical_layer_count LoopedLayerSchedule.logicalLayerCount at *
  rw [hflat, bind_ok]
  by_cases hf : (toExecLoop s).flat
  · simp only [hf, decide_true, ↓reduceIte]
    exact ⟨s.physical_layers, rfl, rfl⟩
  · simp only [hf, decide_false, Bool.false_eq_true, ↓reduceIte] at h ⊢
    obtain ⟨cl, hcl, hclv⟩ := core_length_refines s
    rw [hcl, bind_ok]
    have hcs_eq : (toExecLoop s).coreStart = s.core_start.val := rfl
    have hnp_eq : (toExecLoop s).numPasses = s.num_passes.val := rfl
    have hpl_eq : (toExecLoop s).physicalLayers = s.physical_layers.val := rfl
    have hce_eq : (toExecLoop s).coreEnd = s.core_end.val := rfl
    rw [hcs_eq, hnp_eq, hpl_eq, hce_eq] at h ⊢
    have hloop_le : s.num_passes.val * cl.val ≤ Std.U64.max := by rw [hclv]; omega
    obtain ⟨looped, hmul, hmulv⟩ := mul_u64_ok s.num_passes cl hloop_le
    have hpre_le : s.core_start.val + looped.val ≤ Std.U64.max := by rw [hmulv, hclv]; omega
    obtain ⟨pre, hadd1, hadd1v⟩ := add_u64_ok s.core_start looped hpre_le
    have hcoda_spec : (if s.physical_layers > s.core_end then s.physical_layers - s.core_end else ok 0#u64)
        ⦃ coda => coda.val = s.physical_layers.val - s.core_end.val ⦄ := by
      by_cases hgt : s.physical_layers > s.core_end
      · simp only [hgt, ↓reduceIte]; step*
      · simp only [hgt, ↓reduceIte, WP.spec_ok]; scalar_tac
    obtain ⟨coda, hcoda, hcodav⟩ := eq_ok_of_spec hcoda_spec
    obtain ⟨r, hr, hrv⟩ := add_u64_ok pre coda (by rw [hadd1v, hmulv, hclv, hcodav]; omega)
    refine ⟨r, ?_, ?_⟩
    · simp only [hcoda, hmul, hadd1, hr, bind_ok]
    · rw [hrv, hadd1v, hmulv, hclv, hcodav]

/-! ## `execution_order` -/

private theorem exec_order_loop0_spec (s : schedule.LoopedLayerSchedule)
    (hmax : s.physical_layers.val ≤ U32.max)
    (out0 : alloc.vec.Vec Std.U64) (i0 : Std.U64)
    (hInv : i0.val ≤ s.physical_layers.val ∧ out0.val.map UScalar.val = List.range i0.val) :
    schedule.execution_order_loop0 s out0 i0 ⦃ out =>
      out.val.map UScalar.val = List.range s.physical_layers.val ⦄ := by
  unfold schedule.execution_order_loop0
  apply loop.spec_decr_nat
    (measure := fun st => s.physical_layers.val - st.2.val)
    (inv := fun st => st.2.val ≤ s.physical_layers.val ∧
      st.1.val.map UScalar.val = List.range st.2.val)
  · intro ⟨out, i⟩ ⟨hi, hout⟩
    dsimp only at hi hout
    unfold schedule.execution_order_loop0.body
    by_cases hlt : i < s.physical_layers
    · have hlen : out.val.length = i.val := by
        have := congrArg List.length hout; simp at this; exact this
      have hpush_lt : out.val.length < Usize.max := by scalar_tac
      simp only [hlt, ↓reduceIte]
      step*
      refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [out1_post, List.map_append, hout, List.map_singleton]
      have hi1' : i1.val = i.val + 1 := by scalar_tac
      rw [hi1', List.range_succ]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = s.physical_layers.val := by scalar_tac
      rw [hout, heq]
  · exact hInv

private theorem exec_order_loop1_spec (s : schedule.LoopedLayerSchedule)
    (hmax : s.core_start.val ≤ U32.max)
    (out0 : alloc.vec.Vec Std.U64) (i0 : Std.U64)
    (hInv : i0.val ≤ s.core_start.val ∧ out0.val.map UScalar.val = List.range i0.val) :
    schedule.execution_order_loop1 s out0 i0 ⦃ res =>
      res.1 = s.physical_layers ∧ res.2.1 = s.core_start ∧ res.2.2.1 = s.core_end ∧
      res.2.2.2.1 = s.num_passes ∧
      res.2.2.2.2.val.map UScalar.val = List.range s.core_start.val ⦄ := by
  unfold schedule.execution_order_loop1
  apply loop.spec_decr_nat
    (measure := fun st => s.core_start.val - st.2.val)
    (inv := fun st => st.2.val ≤ s.core_start.val ∧
      st.1.val.map UScalar.val = List.range st.2.val)
  · intro ⟨out, i⟩ ⟨hi, hout⟩
    dsimp only at hi hout
    unfold schedule.execution_order_loop1.body
    by_cases hlt : i < s.core_start
    · have hlen : out.val.length = i.val := by
        have := congrArg List.length hout; simp at this; exact this
      have hpush_lt : out.val.length < Usize.max := by scalar_tac
      simp only [hlt, ↓reduceIte]
      step*
      refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [out1_post, List.map_append, hout, List.map_singleton]
      have hi1' : i1.val = i.val + 1 := by scalar_tac
      rw [hi1', List.range_succ]
    · simp only [hlt, ↓reduceIte, WP.spec_ok, true_and]
      have heq : i.val = s.core_start.val := by scalar_tac
      rw [hout, heq]
  · exact hInv

private theorem exec_order_loop2_loop0_spec (base cl : Std.U64)
    (hbase : base.val + cl.val ≤ Std.U64.max)
    (out0 : alloc.vec.Vec Std.U64) (pref : List Nat) (off0 : Std.U64)
    (hcap : pref.length + cl.val ≤ U32.max)
    (hInv : off0.val ≤ cl.val ∧ out0.val.map UScalar.val = pref ++ List.range' base.val off0.val) :
    schedule.execution_order_loop2_loop0 base out0 cl off0 ⦃ out =>
      out.val.map UScalar.val = pref ++ List.range' base.val cl.val ⦄ := by
  unfold schedule.execution_order_loop2_loop0
  apply loop.spec_decr_nat
    (measure := fun st => cl.val - st.2.val)
    (inv := fun st => st.2.val ≤ cl.val ∧
      st.1.val.map UScalar.val = pref ++ List.range' base.val st.2.val)
  · intro ⟨out, off⟩ ⟨ho, hout⟩
    dsimp only at ho hout
    unfold schedule.execution_order_loop2_loop0.body
    by_cases hlt : off < cl
    · have hlen : out.val.length = pref.length + off.val := by
        have := congrArg List.length hout; simp at this; exact this
      have hpush_lt : out.val.length < Usize.max := by scalar_tac
      simp only [hlt, ↓reduceIte]
      step*
      refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [out1_post, List.map_append, hout, List.map_singleton, List.append_assoc]
      have hi1' : i1.val = base.val + off.val := by scalar_tac
      have ho1' : offset1.val = off.val + 1 := by scalar_tac
      rw [hi1', ho1', List.range'_concat, Nat.one_mul]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : off.val = cl.val := by scalar_tac
      rw [hout, heq]
  · exact hInv

private theorem exec_order_loop2_spec (base num_passes cl : Std.U64)
    (hbase : base.val + cl.val ≤ Std.U64.max)
    (out0 : alloc.vec.Vec Std.U64) (pref : List Nat) (pass0 : Std.U64)
    (hcap : pref.length + num_passes.val * cl.val ≤ U32.max)
    (hInv : pass0.val ≤ num_passes.val ∧
      out0.val.map UScalar.val =
        pref ++ (List.replicate pass0.val (List.range' base.val cl.val)).flatten) :
    schedule.execution_order_loop2 base num_passes out0 cl pass0 ⦃ out =>
      out.val.map UScalar.val =
        pref ++ (List.replicate num_passes.val (List.range' base.val cl.val)).flatten ⦄ := by
  unfold schedule.execution_order_loop2
  apply loop.spec_decr_nat
    (measure := fun st => num_passes.val - st.2.val)
    (inv := fun st => st.2.val ≤ num_passes.val ∧
      st.1.val.map UScalar.val =
        pref ++ (List.replicate st.2.val (List.range' base.val cl.val)).flatten)
  · intro ⟨out, pass⟩ ⟨hp, hout⟩
    dsimp only at hp hout
    unfold schedule.execution_order_loop2.body
    by_cases hlt : pass < num_passes
    · simp only [hlt, ↓reduceIte]
      have hsub_cap : (pref ++ (List.replicate pass.val (List.range' base.val cl.val)).flatten).length
          + cl.val ≤ U32.max := by
        simp only [List.length_append, List.length_flatten, List.map_replicate, List.sum_replicate,
          List.length_range', smul_eq_mul]
        have hlt' : pass.val + 1 ≤ num_passes.val := by scalar_tac
        have hm := Nat.mul_le_mul_right cl.val hlt'
        rw [Nat.add_mul, Nat.one_mul] at hm
        omega
      have hinner := exec_order_loop2_loop0_spec base cl hbase out
        (pref ++ (List.replicate pass.val (List.range' base.val cl.val)).flatten) 0#u64
        hsub_cap ⟨by simp, by simpa using hout⟩
      apply WP.spec_bind hinner
      intro out1 hout1
      step*
      refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [hout1, List.append_assoc]
      have hp1 : pass1.val = pass.val + 1 := by scalar_tac
      rw [hp1, List.replicate_succ', List.flatten_append, List.flatten_singleton]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : pass.val = num_passes.val := by scalar_tac
      rw [hout, heq]
  · exact hInv

private theorem exec_order_loop3_spec (base coda : Std.U64)
    (hbase : base.val + coda.val ≤ Std.U64.max)
    (out0 : alloc.vec.Vec Std.U64) (pref : List Nat) (c0 : Std.U64)
    (hcap : pref.length + coda.val ≤ U32.max)
    (hInv : c0.val ≤ coda.val ∧ out0.val.map UScalar.val = pref ++ List.range' base.val c0.val) :
    schedule.execution_order_loop3 base out0 coda c0 ⦃ out =>
      out.val.map UScalar.val = pref ++ List.range' base.val coda.val ⦄ := by
  unfold schedule.execution_order_loop3
  apply loop.spec_decr_nat
    (measure := fun st => coda.val - st.2.val)
    (inv := fun st => st.2.val ≤ coda.val ∧
      st.1.val.map UScalar.val = pref ++ List.range' base.val st.2.val)
  · intro ⟨out, c⟩ ⟨hc, hout⟩
    dsimp only at hc hout
    unfold schedule.execution_order_loop3.body
    by_cases hlt : c < coda
    · have hlen : out.val.length = pref.length + c.val := by
        have := congrArg List.length hout; simp at this; exact this
      have hpush_lt : out.val.length < Usize.max := by scalar_tac
      simp only [hlt, ↓reduceIte]
      step*
      refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [out1_post, List.map_append, hout, List.map_singleton, List.append_assoc]
      have hi1' : i1.val = base.val + c.val := by scalar_tac
      have hc1' : c1.val = c.val + 1 := by scalar_tac
      rw [hi1', hc1', List.range'_concat, Nat.one_mul]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : c.val = coda.val := by scalar_tac
      rw [hout, heq]
  · exact hInv

theorem execution_order_refines_ok (s : schedule.LoopedLayerSchedule)
    (h : (toExecLoop s).logicalLayerCount ≤ U32.max) :
    ∃ out : alloc.vec.Vec Std.U64,
      schedule.execution_order s = ok (some out) ∧
      out.val.map UScalar.val = (toExecLoop s).executionOrder := by
  have hle64 : (toExecLoop s).logicalLayerCount ≤ Std.U64.max := by scalar_tac
  obtain ⟨total, htot, htotv⟩ := logical_layer_count_refines_ok s hle64
  have hflat := is_flat_refines s
  have hcast32 : (UScalar.cast .U64 core.num.U32.MAX).val = U32.max := by
    rw [ucast_val core.num.U32.MAX (by simp [U32.rMax, U64.max_eq])]
    simp [U32.rMax, U32.max_eq]
  have hle_u32 : ¬ total > UScalar.cast .U64 core.num.U32.MAX := by
    have : total.val ≤ U32.max := by rw [htotv]; exact h
    scalar_tac
  unfold schedule.execution_order
  simp only [htot, lift, bind_ok, hle_u32, ↓reduceIte, hflat]
  unfold LoopedLayerSchedule.executionOrder
  by_cases hf : (toExecLoop s).flat
  · simp only [hf, decide_true, ↓reduceIte]
    have hphys_le : s.physical_layers.val ≤ U32.max := by
      unfold LoopedLayerSchedule.logicalLayerCount at h
      rw [ite_eq_left hf] at h
      exact h
    obtain ⟨out, hout, houtv⟩ := eq_ok_of_spec
      (exec_order_loop0_spec s hphys_le (alloc.vec.Vec.new Std.U64) 0#u64 (by simp))
    exact ⟨out, by simp [hout], houtv⟩
  · simp only [hf, decide_false, Bool.false_eq_true, ↓reduceIte]
    have hlog_eq : (toExecLoop s).logicalLayerCount =
        s.core_start.val + s.num_passes.val * (s.core_end.val - s.core_start.val) +
          (s.physical_layers.val - s.core_end.val) := by
      unfold LoopedLayerSchedule.logicalLayerCount LoopedLayerSchedule.coreLength
      rw [ite_eq_right hf]; rfl
    rw [hlog_eq] at h
    have hcs_le : s.core_start.val ≤ U32.max := by omega
    obtain ⟨res, hres, hr1, hr2, hr3, hr4, hr5⟩ := eq_ok_of_spec
      (exec_order_loop1_spec s hcs_le (alloc.vec.Vec.new Std.U64) 0#u64 (by simp))
    rcases res with ⟨i1, i2, i3, i4, out⟩
    simp only at hr1 hr2 hr3 hr4 hr5
    subst hr1 hr2 hr3 hr4
    obtain ⟨cl, hcl, hclv⟩ := core_length_refines s
    have hcl_eq : cl.val = s.core_end.val - s.core_start.val := hclv
    have hbase2 : s.core_start.val + cl.val ≤ Std.U64.max := by
      have : s.core_end.val ≤ Std.U64.max := by scalar_tac
      omega
    have hcap2 : (List.range s.core_start.val).length + s.num_passes.val * cl.val ≤ U32.max := by
      simp only [List.length_range]; rw [hcl_eq]; omega
    obtain ⟨out1, hout1, hout1v⟩ := eq_ok_of_spec
      (exec_order_loop2_spec s.core_start s.num_passes cl hbase2 out (List.range s.core_start.val)
        0#u64 hcap2 ⟨by simp, by simpa using hr5⟩)
    have hcoda_spec : (if s.physical_layers > s.core_end then s.physical_layers - s.core_end else ok 0#u64)
        ⦃ coda => coda.val = s.physical_layers.val - s.core_end.val ⦄ := by
      by_cases hgt : s.physical_layers > s.core_end
      · simp only [hgt, ↓reduceIte]; step*
      · simp only [hgt, ↓reduceIte, WP.spec_ok]; scalar_tac
    obtain ⟨coda, hcoda, hcodav⟩ := eq_ok_of_spec hcoda_spec
    have hbase3 : s.core_end.val + coda.val ≤ Std.U64.max := by
      have : s.physical_layers.val ≤ Std.U64.max := by scalar_tac
      have : s.core_end.val ≤ Std.U64.max := by scalar_tac
      omega
    let pref3 := List.range s.core_start.val ++
      (List.replicate s.num_passes.val (List.range' s.core_start.val cl.val)).flatten
    have hcap3 : pref3.length + coda.val ≤ U32.max := by
      simp only [pref3, List.length_append, List.length_range, List.length_flatten,
        List.map_replicate, List.sum_replicate, List.length_range', smul_eq_mul]
      rw [hcl_eq, hcodav]; omega
    obtain ⟨out2, hout2, hout2v⟩ := eq_ok_of_spec
      (exec_order_loop3_spec s.core_end coda hbase3 out1 pref3 0#u64 hcap3
        ⟨by simp, by simpa [pref3] using hout1v⟩)
    refine ⟨out2, ?_, ?_⟩
    · rw [hres, bind_ok]
      change (do
        let cl ← schedule.core_length s
        let out1 ← schedule.execution_order_loop2 s.core_start s.num_passes out cl 0#u64
        let coda ← if s.physical_layers > s.core_end then s.physical_layers - s.core_end else ok 0#u64
        let out2 ← schedule.execution_order_loop3 s.core_end out1 coda 0#u64
        ok (some out2)) = ok (some out2)
      simp only [hcl, hout1, hcoda, hout2, bind_ok]
    · rw [hout2v]
      simp only [pref3, hcl_eq, hcodav, LoopedLayerSchedule.coreLength, toExecLoop]

/-! ## `physical_to_logical_map` -/

private theorem phys_to_log_loop0_spec (phys_layers : Std.U64) (order : alloc.vec.Vec Std.U64)
    (ok0 : Bool) (k0 : Std.Usize)
    (hInv : k0.val ≤ order.val.length ∧
      ok0 = (order.val.take k0.val).all (fun x => decide (x.val < phys_layers.val))) :
    schedule.physical_to_logical_map_loop0 phys_layers order ok0 k0 ⦃ okf =>
      okf = order.val.all (fun x => decide (x.val < phys_layers.val)) ⦄ := by
  unfold schedule.physical_to_logical_map_loop0
  apply loop.spec_decr_nat
    (measure := fun st => if st.1 then order.val.length - st.2.val + 1 else 0)
    (inv := fun st => st.2.val ≤ order.val.length ∧
      (st.1 = true → (order.val.take st.2.val).all (fun x => decide (x.val < phys_layers.val)) = true) ∧
      (st.1 = false → order.val.all (fun x => decide (x.val < phys_layers.val)) = false))
  · intro ⟨ok1, k⟩ ⟨hk, ht, hfa⟩
    dsimp only at hk ht hfa
    unfold schedule.physical_to_logical_map_loop0.body
    cases ok1
    · simp only [Bool.false_eq_true, ↓reduceIte, WP.spec_ok]
      exact (hfa rfl).symm
    · simp only [↓reduceIte]
      by_cases hlt : k < alloc.vec.Vec.len order
      · have hlt' : k.val < order.val.length := by scalar_tac
        simp only [hlt, ↓reduceIte]
        step as ⟨x, hx⟩
        by_cases hge : x ≥ phys_layers
        · simp only [hge, ↓reduceIte, bind_ok]
          step*
          refine ⟨by scalar_tac, (fun h => nomatch h), (fun _ => ?_), by simp⟩
          rw [List.all_eq_false]
          refine ⟨x, ?_, by simp; scalar_tac⟩
          rw [hx]; exact List.getElem_mem hlt'
        · simp only [hge, ↓reduceIte, bind_ok]
          step*
          refine ⟨by scalar_tac, (fun _ => ?_), (fun h => nomatch h), by simp; scalar_tac⟩
          have hk1 : k1.val = k.val + 1 := by scalar_tac
          rw [hk1, List.take_succ_eq_append_getElem hlt', List.all_append, ht rfl, List.all_cons,
            List.all_nil, Bool.and_true, Bool.true_and, decide_eq_true_iff]
          rw [← hx]; scalar_tac
      · simp only [hlt, ↓reduceIte, WP.spec_ok]
        have heq : k.val = order.val.length := by scalar_tac
        have := ht rfl
        rw [heq, List.take_length] at this
        exact this.symm
  · refine ⟨hInv.1, fun h => ?_, fun h => ?_⟩
    · dsimp only at h; rw [← hInv.2, h]
    · dsimp only at h
      rw [h] at hInv
      have hall := hInv.2.symm
      rw [List.all_eq_false] at hall ⊢
      obtain ⟨x, hx, hxp⟩ := hall
      exact ⟨x, List.mem_of_mem_take hx, hxp⟩

private theorem phys_to_log_loop1_loop0_spec (order : alloc.vec.Vec Std.U64) (p : Std.U64)
    (idx0 : alloc.vec.Vec Std.U64) (i0 : Std.Usize)
    (hInv : i0.val ≤ order.val.length ∧
      idx0.val.map UScalar.val =
        (List.range i0.val).filter fun j => (order.val.map UScalar.val)[j]? == some p.val) :
    schedule.physical_to_logical_map_loop1_loop0 order p idx0 i0 ⦃ idxs =>
      idxs.val.map UScalar.val =
        LoopedLayerSchedule.indicesOf (order.val.map UScalar.val) p.val ⦄ := by
  unfold schedule.physical_to_logical_map_loop1_loop0
  apply loop.spec_decr_nat
    (measure := fun st => order.val.length - st.2.val)
    (inv := fun st => st.2.val ≤ order.val.length ∧
      st.1.val.map UScalar.val =
        (List.range st.2.val).filter fun j => (order.val.map UScalar.val)[j]? == some p.val)
  · intro ⟨idxs, i⟩ ⟨hi, hidxs⟩
    dsimp only at hi hidxs
    unfold schedule.physical_to_logical_map_loop1_loop0.body
    by_cases hlt : i < alloc.vec.Vec.len order
    · have hlt' : i.val < order.val.length := by scalar_tac
      have hlen_le : idxs.val.length ≤ i.val := by
        have h1 := congrArg List.length hidxs
        rw [List.length_map] at h1
        have h2 := List.length_filter_le
          (fun j => (order.val.map UScalar.val)[j]? == some p.val) (List.range i.val)
        simp only [List.length_range] at h2
        omega
      have hpush_lt : idxs.val.length < Usize.max := by
        have := order.len_ineq; omega
      simp only [hlt, ↓reduceIte]
      step as ⟨x, hx⟩
      have hget : (order.val.map UScalar.val)[i.val]? = some x.val := by
        rw [List.getElem?_map, List.getElem?_eq_getElem hlt', Option.map_some, hx]
      by_cases heq : x = p
      · simp only [heq, ↓reduceIte]
        step as ⟨i3, hi3⟩
        step as ⟨idxs1, hidxs1⟩
        step as ⟨i31, hi31⟩
        refine ⟨by scalar_tac, ?_, by scalar_tac⟩
        rw [hidxs1, List.map_append, hidxs, List.map_singleton]
        have hi3' : i3.val = i.val := by
          rw [hi3]; exact ucast_usize_u64 i
        have hi3_1 : i31.val = i.val + 1 := by scalar_tac
        rw [hi3', hi3_1, List.range_succ, List.filter_append, List.filter_cons, List.filter_nil,
          hget, heq, beq_self_eq_true]
        rfl
      · simp only [heq, ↓reduceIte, bind_ok]
        step as ⟨i3, hi3⟩
        refine ⟨by scalar_tac, ?_, by scalar_tac⟩
        have hi3' : i3.val = i.val + 1 := by scalar_tac
        have hne : (some x.val == some p.val) = false := by
          simp only [beq_eq_false_iff_ne, ne_eq, Option.some.injEq]
          intro h; exact heq (UScalar.eq_of_val_eq h)
        rw [hi3', List.range_succ, List.filter_append, List.filter_cons, List.filter_nil,
          hget, hne]
        simp [hidxs]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = order.val.length := by scalar_tac
      rw [hidxs, heq]
      simp [LoopedLayerSchedule.indicesOf]
  · exact hInv

private theorem phys_to_log_loop1_spec (phys_layers : Std.U64) (order : alloc.vec.Vec Std.U64)
    (hmax : phys_layers.val ≤ U32.max)
    (map0 : alloc.vec.Vec (alloc.vec.Vec Std.U64)) (p0 : Std.U64)
    (hInv : p0.val ≤ phys_layers.val ∧
      map0.val.map (fun v => v.val.map UScalar.val) =
        (List.range p0.val).map (LoopedLayerSchedule.indicesOf (order.val.map UScalar.val))) :
    schedule.physical_to_logical_map_loop1 phys_layers order map0 p0 ⦃ m =>
      m.val.map (fun v => v.val.map UScalar.val) =
        (List.range phys_layers.val).map (LoopedLayerSchedule.indicesOf (order.val.map UScalar.val)) ⦄ := by
  unfold schedule.physical_to_logical_map_loop1
  apply loop.spec_decr_nat
    (measure := fun st => phys_layers.val - st.2.val)
    (inv := fun st => st.2.val ≤ phys_layers.val ∧
      st.1.val.map (fun v => v.val.map UScalar.val) =
        (List.range st.2.val).map (LoopedLayerSchedule.indicesOf (order.val.map UScalar.val)))
  · intro ⟨m, p⟩ ⟨hp, hm⟩
    dsimp only at hp hm
    unfold schedule.physical_to_logical_map_loop1.body
    by_cases hlt : p < phys_layers
    · have hlen : m.val.length = p.val := by
        have := congrArg List.length hm; simp at this; exact this
      have hpush_lt : m.val.length < Usize.max := by scalar_tac
      simp only [hlt, ↓reduceIte]
      have hinner := phys_to_log_loop1_loop0_spec order p (alloc.vec.Vec.new Std.U64) 0#usize
        (by simp)
      apply WP.spec_bind hinner
      intro idxs hidxs
      step*
      refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [map1_post, List.map_append, hm, List.map_singleton, hidxs]
      have hp1' : p1.val = p.val + 1 := by scalar_tac
      rw [hp1', List.range_succ, List.map_append, List.map_singleton]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : p.val = phys_layers.val := by scalar_tac
      rw [hm, heq]
  · exact hInv

theorem physical_to_logical_map_refines (s : schedule.LoopedLayerSchedule)
    (hphys : s.physical_layers.val ≤ U32.max)
    (hlog : (toExecLoop s).logicalLayerCount ≤ U32.max) :
    ∃ o : Option (alloc.vec.Vec (alloc.vec.Vec Std.U64)),
      schedule.physical_to_logical_map s = ok o ∧
      o.map (fun m => m.val.map fun v => v.val.map UScalar.val) =
        (toExecLoop s).physicalToLogicalMap := by
  have hcast32 : (UScalar.cast .U64 core.num.U32.MAX).val = U32.max := by
    rw [ucast_val core.num.U32.MAX (by simp [U32.rMax, U64.max_eq])]
    simp [U32.rMax, U32.max_eq]
  have hle_u32 : ¬ s.physical_layers > UScalar.cast .U64 core.num.U32.MAX := by scalar_tac
  obtain ⟨order, hord, hordv⟩ := execution_order_refines_ok s hlog
  obtain ⟨ok1, hok1, hok1v⟩ := eq_ok_of_spec
    (phys_to_log_loop0_spec s.physical_layers order true 0#usize (by simp))
  have hall_eq : order.val.all (fun x => decide (x.val < s.physical_layers.val)) =
      (toExecLoop s).executionOrder.all (· < (toExecLoop s).physicalLayers) := by
    rw [← hordv, List.all_map]
    rfl
  unfold schedule.physical_to_logical_map LoopedLayerSchedule.physicalToLogicalMap
  simp only [lift, bind_ok, hle_u32, ↓reduceIte, hord, hok1]
  rw [hok1v, hall_eq]
  cases h : (toExecLoop s).executionOrder.all (· < (toExecLoop s).physicalLayers)
  · simp
  · simp only [↓reduceIte]
    obtain ⟨m, hm, hmv⟩ := eq_ok_of_spec
      (phys_to_log_loop1_spec s.physical_layers order hphys (alloc.vec.Vec.new _) 0#u64 (by simp))
    refine ⟨some m, by simp [hm], ?_⟩
    simp only [Option.map_some, hmv, hordv]
    rfl

/-! ## Geometry & profile helpers -/

theorem is_full_attention_refines (k : schedule.LayerKind) :
    schedule.is_full_attention k = ok (Profile.isFullAttention (toExecKind k)) := by
  cases k <;> rfl

theorem nope_dim_refines (head_dim rotary_dim : Std.U64) :
    ∃ r : Std.U64, schedule.nope_dim head_dim rotary_dim = ok r ∧
      r.val = head_dim.val - rotary_dim.val := by
  have hs : schedule.nope_dim head_dim rotary_dim ⦃ r => r.val = head_dim.val - rotary_dim.val ⦄ := by
    unfold schedule.nope_dim
    step*; scalar_tac
  exact eq_ok_of_spec hs

theorem gqa_group_size_refines_ok (hq hkv : Std.U64) (h : hkv.val ≠ 0) :
    ∃ r : Std.U64, schedule.gqa_group_size hq hkv = ok (some r) ∧ r.val = hq.val / hkv.val := by
  have hs : schedule.gqa_group_size hq hkv ⦃ o => ∃ r : Std.U64, o = some r ∧ r.val = hq.val / hkv.val ⦄ := by
    unfold schedule.gqa_group_size
    step*
  obtain ⟨_, ho, r, rfl, hr⟩ := eq_ok_of_spec hs
  exact ⟨r, ho, hr⟩

theorem gqa_group_size_refines_none (hq hkv : Std.U64) (h : hkv.val = 0) :
    schedule.gqa_group_size hq hkv = ok none := by
  unfold schedule.gqa_group_size
  step*

theorem inkling_schedule_refines :
    ∃ s : schedule.LoopedLayerSchedule,
      schedule.inkling_schedule = ok s ∧ toExecLoop s = inklingSchedule := by
  refine ⟨{ physical_layers := 24#u64, core_start := 6#u64, core_end := 18#u64, num_passes := 3#u64 },
    rfl, rfl⟩

theorem logical_num_layers_refines_ok (num_hidden_layers : Std.U64)
    (loop_schedule : Option schedule.LoopedLayerSchedule)
    (h : ∀ s, loop_schedule = some s → (toExecLoop s).logicalLayerCount ≤ Std.U64.max) :
    ∃ r : Std.U64, schedule.logical_num_layers num_hidden_layers loop_schedule = ok (some r) ∧
      r.val = match loop_schedule with
        | some s => (toExecLoop s).logicalLayerCount
        | none => num_hidden_layers.val := by
  cases loop_schedule with
  | none => exact ⟨num_hidden_layers, rfl, rfl⟩
  | some s => exact logical_layer_count_refines_ok s (h s rfl)

theorem max_layer_depth_den_refines (l1 l2 : Std.U64) :
    ∃ r : Std.U64, schedule.max_layer_depth_den l1 l2 = ok r ∧
      r.val = max (depthDen l1.val) (depthDen l2.val) := by
  obtain ⟨d1, hd1, hd1v⟩ := depth_den_refines l1
  obtain ⟨d2, hd2, hd2v⟩ := depth_den_refines l2
  obtain ⟨m, hm, hmv⟩ := max_u64_ok d1 d2
  refine ⟨m, ?_, ?_⟩
  · simp only [schedule.max_layer_depth_den, hd1, hd2, hm, bind_ok]
  · rw [hmv, hd1v, hd2v]

/-! ## `zone_partition` and `full_attention_indices` -/

private theorem zone_partition_loop_spec (kv : Slice Std.U64) (e c : Std.Usize)
    (hec : e.val ≤ c.val) (hcn : c.val ≤ kv.val.length)
    (early0 core0 ret0 : alloc.vec.Vec Std.U64) (i0 : Std.Usize)
    (hInv : i0.val ≤ kv.val.length ∧
      early0.val = (kv.val.take i0.val).take e.val ∧
      core0.val = ((kv.val.take i0.val).drop e.val).take (c.val - e.val) ∧
      ret0.val = (kv.val.take i0.val).drop c.val) :
    schedule.zone_partition_loop kv (Slice.len kv) e c early0 core0 ret0 i0 ⦃ res =>
      res.1.val = kv.val.take e.val ∧
      res.2.1.val = (kv.val.drop e.val).take (c.val - e.val) ∧
      res.2.2.val = kv.val.drop c.val ⦄ := by
  unfold schedule.zone_partition_loop
  apply loop.spec_decr_nat
    (measure := fun st => kv.val.length - st.2.2.2.val)
    (inv := fun st => st.2.2.2.val ≤ kv.val.length ∧
      st.1.val = (kv.val.take st.2.2.2.val).take e.val ∧
      st.2.1.val = ((kv.val.take st.2.2.2.val).drop e.val).take (c.val - e.val) ∧
      st.2.2.1.val = (kv.val.take st.2.2.2.val).drop c.val)
  · intro ⟨early, core, ret, i⟩ ⟨hi, he_eq, hc_eq, hr_eq⟩
    dsimp only at hi he_eq hc_eq hr_eq
    unfold schedule.zone_partition_loop.body
    by_cases hlt : i < Slice.len kv
    · have hlt' : i.val < kv.val.length := by scalar_tac
      have hlen_e : early.val.length < Usize.max := by
        rw [he_eq, List.length_take, List.length_take]; have := kv.length_ineq; omega
      have hlen_c : core.val.length < Usize.max := by
        rw [hc_eq, List.length_take, List.length_drop, List.length_take]; have := kv.length_ineq; omega
      have hlen_r : ret.val.length < Usize.max := by
        rw [hr_eq, List.length_drop, List.length_take]; have := kv.length_ineq; omega
      have htake_step : kv.val.take (i.val + 1) = kv.val.take i.val ++ [kv.val[i.val]'hlt'] :=
        List.take_succ_eq_append_getElem hlt'
      simp only [hlt, ↓reduceIte]
      by_cases hie : i < e
      · simp only [hie, ↓reduceIte]
        step as ⟨x, hx⟩
        step as ⟨early2, hearly2⟩
        step as ⟨i1, hi1⟩
        have hi1_v : i1.val = i.val + 1 := by scalar_tac
        have hie' : i.val < e.val := by scalar_tac
        refine ⟨by scalar_tac, ?_, ?_, ?_, by scalar_tac⟩
        · rw [hearly2, he_eq, hx, hi1_v, htake_step, List.take_append]
          have hlen_ti : (kv.val.take i.val).length = i.val := by simp; omega
          rw [hlen_ti, show e.val - i.val = (e.val - i.val - 1) + 1 by omega, List.take_succ_cons,
            List.take_nil]
        · rw [hc_eq, hi1_v, htake_step, List.drop_append]
          have hlen_ti : (kv.val.take i.val).length = i.val := by simp; omega
          rw [hlen_ti, show e.val - i.val = (e.val - i.val - 1) + 1 by omega, List.drop_succ_cons,
            List.drop_nil, List.append_nil]
        · rw [hr_eq, hi1_v, htake_step, List.drop_append]
          have hlen_ti : (kv.val.take i.val).length = i.val := by simp; omega
          rw [hlen_ti, show c.val - i.val = (c.val - i.val - 1) + 1 by omega, List.drop_succ_cons,
            List.drop_nil, List.append_nil]
      · simp only [hie, ↓reduceIte]
        by_cases hic : i < c
        · simp only [hic, ↓reduceIte]
          step as ⟨x, hx⟩
          step as ⟨core2, hcore2⟩
          step as ⟨i1, hi1⟩
          have hi1_v : i1.val = i.val + 1 := by scalar_tac
          have hie' : e.val ≤ i.val := by scalar_tac
          have hic' : i.val < c.val := by scalar_tac
          refine ⟨by scalar_tac, ?_, ?_, ?_, by scalar_tac⟩
          · rw [he_eq, hi1_v, htake_step, List.take_append]
            have hlen_ti : (kv.val.take i.val).length = i.val := by simp; omega
            rw [hlen_ti, Nat.sub_eq_zero_of_le hie', List.take_zero, List.append_nil]
          · rw [hcore2, hc_eq, hx, hi1_v, htake_step, List.drop_append]
            have hlen_ti : (kv.val.take i.val).length = i.val := by simp; omega
            rw [hlen_ti, Nat.sub_eq_zero_of_le hie', List.drop_zero, List.take_append]
            have hlen_d : ((kv.val.take i.val).drop e.val).length = i.val - e.val := by simp; omega
            rw [hlen_d, show c.val - e.val - (i.val - e.val) = (c.val - i.val - 1) + 1 by omega,
              List.take_succ_cons, List.take_nil]
          · rw [hr_eq, hi1_v, htake_step, List.drop_append]
            have hlen_ti : (kv.val.take i.val).length = i.val := by simp; omega
            rw [hlen_ti, show c.val - i.val = (c.val - i.val - 1) + 1 by omega, List.drop_succ_cons,
              List.drop_nil, List.append_nil]
        · simp only [hic, ↓reduceIte]
          step as ⟨x, hx⟩
          step as ⟨ret2, hret2⟩
          step as ⟨i1, hi1⟩
          have hi1_v : i1.val = i.val + 1 := by scalar_tac
          have hie' : e.val ≤ i.val := by scalar_tac
          have hic' : c.val ≤ i.val := by scalar_tac
          refine ⟨by scalar_tac, ?_, ?_, ?_, by scalar_tac⟩
          · rw [he_eq, hi1_v, htake_step, List.take_append]
            have hlen_ti : (kv.val.take i.val).length = i.val := by simp; omega
            rw [hlen_ti, Nat.sub_eq_zero_of_le hie', List.take_zero, List.append_nil]
          · rw [hc_eq, hi1_v, htake_step, List.drop_append]
            have hlen_ti : (kv.val.take i.val).length = i.val := by simp; omega
            rw [hlen_ti, Nat.sub_eq_zero_of_le hie', List.drop_zero, List.take_append]
            have hlen_d : ((kv.val.take i.val).drop e.val).length = i.val - e.val := by
              simp only [List.length_drop, List.length_take]; omega
            rw [hlen_d, show c.val - e.val - (i.val - e.val) = 0 by omega,
              List.take_zero, List.append_nil]
          · rw [hret2, hr_eq, hx, hi1_v, htake_step, List.drop_append]
            have hlen_ti : (kv.val.take i.val).length = i.val := by simp; omega
            rw [hlen_ti, Nat.sub_eq_zero_of_le hic', List.drop_zero]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = kv.val.length := by scalar_tac
      rw [he_eq, hc_eq, hr_eq, heq, List.take_length]
      exact ⟨rfl, rfl, rfl⟩
  · exact hInv

theorem zone_partition_refines (kv : Slice Std.U64) :
    ∃ early core ret : alloc.vec.Vec Std.U64,
      schedule.zone_partition kv = ok (early, core, ret) ∧
      (early.val.map UScalar.val, core.val.map UScalar.val, ret.val.map UScalar.val) =
        zonePartition (kv.val.map UScalar.val) := by
  have hspec : schedule.zone_partition kv ⦃ res =>
      (res.1.val.map UScalar.val, res.2.1.val.map UScalar.val, res.2.2.val.map UScalar.val) =
        zonePartition (kv.val.map UScalar.val) ⦄ := by
    unfold schedule.zone_partition zonePartition
    simp only [List.length_map]
    by_cases hle4 : Slice.len kv ≤ 4#usize
    · have hle4' : kv.val.length ≤ 4 := by scalar_tac
      simp only [hle4, hle4', ↓reduceIte]
      have hpair : (do
          let e1 ← if Slice.len kv < 1#usize then ok (Slice.len kv) else ok 1#usize
          let i ← if Slice.len kv < 3#usize then ok (Slice.len kv) else ok 3#usize
          ok (e1, i))
          ⦃ ec => ec.1.val = min kv.val.length 1 ∧ ec.2.val = min kv.val.length 3 ⦄ := by
        by_cases h1 : Slice.len kv < 1#usize <;>
        by_cases h3 : Slice.len kv < 3#usize <;>
        simp [h1, h3] <;> scalar_tac
      apply WP.spec_bind hpair
      intro ⟨e, c⟩ ⟨he, hc⟩
      dsimp only at he hc
      have hloop := zone_partition_loop_spec kv e c (by omega) (by omega)
        (alloc.vec.Vec.new _) (alloc.vec.Vec.new _) (alloc.vec.Vec.new _) 0#usize (by simp)
      apply WP.spec_mono hloop
      intro ⟨early, core, ret⟩ ⟨he1, hc1, hr1⟩
      dsimp only at he1 hc1 hr1
      simp only [he1, hc1, hr1, List.map_take, List.map_drop, Prod.mk.injEq]
      refine ⟨?_, ?_, ?_⟩
      · rw [he]
        by_cases h0 : kv.val.length = 0
        · rw [List.length_eq_zero_iff.mp h0]; simp
        · have hmin1 : min kv.val.length 1 = 1 := by omega
          rw [hmin1]
      · rw [he, hc]
        by_cases h0 : kv.val.length = 0
        · rw [List.length_eq_zero_iff.mp h0]; simp
        · by_cases h3 : kv.val.length < 3
          · have hmin1 : min kv.val.length 1 = 1 := by omega
            have hmin3 : min kv.val.length 3 = kv.val.length := by omega
            rw [hmin1, hmin3, List.take_of_length_le (by simp), List.take_of_length_le (by simp; omega)]
          · have hmin1 : min kv.val.length 1 = 1 := by omega
            have hmin3 : min kv.val.length 3 = 3 := by omega
            rw [hmin1, hmin3]
      · rw [hc]
        by_cases h3 : kv.val.length < 3
        · have hmin3 : min kv.val.length 3 = kv.val.length := by omega
          rw [hmin3, List.drop_of_length_le (by simp), List.drop_of_length_le (by simp; omega)]
        · have hmin3 : min kv.val.length 3 = 3 := by omega
          rw [hmin3]
    · have hgt4 : ¬ kv.val.length ≤ 4 := by scalar_tac
      simp only [hle4, hgt4, ↓reduceIte]
      have hdiv4 : (Slice.len kv / 4#usize) ⦃ q => q.val = kv.val.length / 4 ⦄ := by step*
      obtain ⟨q4, hq4, hq4v⟩ := eq_ok_of_spec hdiv4
      obtain ⟨e0, he0, he0v⟩ := max_usize_ok 1#usize q4
      have he0_eq : e0.val = max 1 (kv.val.length / 4) := by rw [he0v, hq4v]; simp
      have hdiv100 : (Slice.len kv / 100#usize) ⦃ q => q.val = kv.val.length / 100 ⦄ := by step*
      obtain ⟨q100, hq100, hq100v⟩ := eq_ok_of_spec hdiv100
      have hrem100 : (Slice.len kv % 100#usize) ⦃ r => r.val = kv.val.length % 100 ⦄ := by step*
      obtain ⟨r100, hr100, hr100v⟩ := eq_ok_of_spec hrem100
      have hmul_q : (q100 * 55#usize) ⦃ x => x.val = (kv.val.length / 100) * 55 ⦄ := by
        step*
      obtain ⟨i1, hi1, hi1v⟩ := eq_ok_of_spec hmul_q
      have hmul_r : (r100 * 55#usize) ⦃ x => x.val = (kv.val.length % 100) * 55 ⦄ := by
        step*
      obtain ⟨i2, hi2, hi2v⟩ := eq_ok_of_spec hmul_r
      have hdiv_r : (i2 / 100#usize) ⦃ x => x.val = ((kv.val.length % 100) * 55) / 100 ⦄ := by
        step*
      obtain ⟨i3, hi3, hi3v⟩ := eq_ok_of_spec hdiv_r
      have hc55_val : (kv.val.length / 100) * 55 + ((kv.val.length % 100) * 55) / 100 =
          kv.val.length * 55 / 100 := by
        omega
      have hadd_c55 : (i1 + i3) ⦃ c55 => c55.val = kv.val.length * 55 / 100 ⦄ := by
        step*
      obtain ⟨c55, hc55, hc55v⟩ := eq_ok_of_spec hadd_c55
      have hadd_e : (e0 + 1#usize) ⦃ i4 => i4.val = max 1 (kv.val.length / 4) + 1 ⦄ := by
        step*
        have := kv.length_ineq; simp only [UScalar.ofNatCore_val_eq]; omega
      obtain ⟨i4, hi4, hi4v⟩ := eq_ok_of_spec hadd_e
      obtain ⟨c0, hc0, hc0v⟩ := max_usize_ok i4 c55
      have hc0_eq : c0.val = max (max 1 (kv.val.length / 4) + 1) (kv.val.length * 55 / 100) := by
        rw [hc0v, hi4v, hc55v]
      have hc0_le : c0.val ≤ kv.val.length := by omega
      have hnot_gt : ¬ c0 > Slice.len kv := by scalar_tac
      simp only [hq4, he0, hq100, hr100, hi1, hi2, hi3, hc55, hi4, hc0, hnot_gt, ↓reduceIte, bind_ok]
      have hloop := zone_partition_loop_spec kv e0 c0 (by omega) hc0_le
        (alloc.vec.Vec.new _) (alloc.vec.Vec.new _) (alloc.vec.Vec.new _) 0#usize (by simp)
      apply WP.spec_mono hloop
      intro ⟨early, core, ret⟩ ⟨he1, hc1, hr1⟩
      dsimp only at he1 hc1 hr1
      simp only [he1, hc1, hr1, List.map_take, List.map_drop, he0_eq, hc0_eq]
  obtain ⟨⟨early, core, ret⟩, hres, hv⟩ := eq_ok_of_spec hspec
  exact ⟨early, core, ret, hres, hv⟩

private theorem layer_kind_eq_refines (a b : schedule.LayerKind) :
    schedule.LayerKind.Insts.CoreCmpPartialEqLayerKind.eq a b =
      ok (toExecKind a == toExecKind b) := by
  cases a <;> cases b <;>
    simp [schedule.LayerKind.Insts.CoreCmpPartialEqLayerKind.eq, toExecKind,
      schedule.LayerKind.read_discriminant]

private theorem full_attn_loop_spec (lt : Slice schedule.LayerKind)
    (out0 : alloc.vec.Vec Std.U64) (i0 : Std.Usize)
    (hInv : i0.val ≤ lt.val.length ∧
      out0.val.map UScalar.val =
        (List.range i0.val).filter fun j => (lt.val.map toExecKind)[j]? == some .fullAttention) :
    schedule.full_attention_indices_loop lt out0 i0 ⦃ out =>
      out.val.map UScalar.val = fullIdx (lt.val.map toExecKind) ⦄ := by
  unfold schedule.full_attention_indices_loop
  apply loop.spec_decr_nat
    (measure := fun st => lt.val.length - st.2.val)
    (inv := fun st => st.2.val ≤ lt.val.length ∧
      st.1.val.map UScalar.val =
        (List.range st.2.val).filter fun j => (lt.val.map toExecKind)[j]? == some .fullAttention)
  · intro ⟨out, i⟩ ⟨hi, hout⟩
    dsimp only at hi hout
    unfold schedule.full_attention_indices_loop.body
    by_cases hlt : i < Slice.len lt
    · have hlt' : i.val < lt.val.length := by scalar_tac
      have hlen_le : out.val.length ≤ i.val := by
        have h1 := congrArg List.length hout
        rw [List.length_map] at h1
        have h2 := List.length_filter_le
          (fun j => (lt.val.map toExecKind)[j]? == some .fullAttention) (List.range i.val)
        simp only [List.length_range] at h2
        omega
      have hpush_lt : out.val.length < Usize.max := by
        have := lt.length_ineq; omega
      simp only [hlt, ↓reduceIte]
      step as ⟨lk, hlk⟩
      rw [layer_kind_eq_refines, bind_ok]
      have hget : (lt.val.map toExecKind)[i.val]? = some (toExecKind lk) := by
        rw [List.getElem?_map, List.getElem?_eq_getElem hlt', Option.map_some, hlk]
      change (do
        let out1 ← if (toExecKind lk == LayerKind.fullAttention) = true then
          do let i2 ← lift (UScalar.cast .U64 i); out.push i2 else ok out
        let i2 ← i + 1#usize
        ok (ControlFlow.cont (out1, i2))) ⦃ _ ⦄
      cases hfa : (toExecKind lk == LayerKind.fullAttention)
      · simp only [Bool.false_eq_true, ↓reduceIte, bind_ok]
        step as ⟨i2, hi2⟩
        refine ⟨by scalar_tac, ?_, by scalar_tac⟩
        have hi2' : i2.val = i.val + 1 := by scalar_tac
        have hne : (some (toExecKind lk) == some LayerKind.fullAttention) = false := by
          simpa using hfa
        rw [hi2', List.range_succ, List.filter_append, List.filter_cons, List.filter_nil,
          hget, hne]
        simp [hout]
      · simp only [↓reduceIte]
        step as ⟨i2, hi2⟩
        step as ⟨out1, hout1⟩
        step as ⟨i21, hi21⟩
        refine ⟨by scalar_tac, ?_, by scalar_tac⟩
        rw [hout1, List.map_append, hout, List.map_singleton]
        have hi2_v : i2.val = i.val := by
          rw [hi2]; exact ucast_usize_u64 i
        have hi21_v : i21.val = i.val + 1 := by scalar_tac
        have hte : (some (toExecKind lk) == some LayerKind.fullAttention) = true := by
          simpa using hfa
        rw [hi2_v, hi21_v, List.range_succ, List.filter_append, List.filter_cons, List.filter_nil,
          hget, hte]
        rfl
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = lt.val.length := by scalar_tac
      rw [hout, heq]
      simp [fullIdx]
  · exact hInv

theorem full_attention_indices_refines (lt : Slice schedule.LayerKind) :
    ∃ out : alloc.vec.Vec Std.U64,
      schedule.full_attention_indices lt = ok out ∧
      out.val.map UScalar.val = fullIdx (lt.val.map toExecKind) := by
  exact eq_ok_of_spec (full_attn_loop_spec lt (alloc.vec.Vec.new Std.U64) 0#usize (by simp))

/-! ## `unroll_layer_types` -/

private theorem mapM_length_eq {α β : Type} (f : α → Option β) (l : List α) (r : List β)
    (h : l.mapM f = some r) : r.length = l.length := by
  induction l generalizing r with
  | nil => simp at h; subst h; rfl
  | cons a l ih =>
    simp only [List.mapM_cons] at h
    cases ha : f a with
    | none => simp [ha] at h
    | some v =>
      cases hm : l.mapM f with
      | none => simp [ha, hm] at h
      | some vs =>
        simp [ha, hm] at h
        subst h
        simp [ih vs hm]

private theorem unroll_loop_spec (phys : Slice schedule.LayerKind) (order : alloc.vec.Vec Std.U64)
    (hAll : ∀ x ∈ order.val, x.val < phys.val.length)
    (phys_len : Std.U64) (hplen : phys_len.val = phys.val.length)
    (out0 : alloc.vec.Vec schedule.LayerKind) (i0 : Std.Usize)
    (hInv : i0.val ≤ order.val.length ∧
      some (out0.val.map toExecKind) =
        ((order.val.take i0.val).map UScalar.val).mapM ((phys.val.map toExecKind)[·]?)) :
    schedule.unroll_layer_types_loop phys order phys_len out0 true i0 ⦃ res =>
      res.2 = true ∧
      some (res.1.val.map toExecKind) =
        (order.val.map UScalar.val).mapM ((phys.val.map toExecKind)[·]?) ⦄ := by
  unfold schedule.unroll_layer_types_loop
  apply loop.spec_decr_nat
    (measure := fun st => order.val.length - st.2.2.val)
    (inv := fun st => st.2.1 = true ∧ st.2.2.val ≤ order.val.length ∧
      some (st.1.val.map toExecKind) =
        ((order.val.take st.2.2.val).map UScalar.val).mapM ((phys.val.map toExecKind)[·]?))
  · intro ⟨out, ok1, i⟩ ⟨hok, hi, hout⟩
    dsimp only at hok hi hout
    subst hok
    unfold schedule.unroll_layer_types_loop.body
    simp only [↓reduceIte]
    by_cases hlt : i < alloc.vec.Vec.len order
    · have hlt' : i.val < order.val.length := by scalar_tac
      have hlen_out : out.val.length = i.val := by
        have h2 := mapM_length_eq _ _ _ hout.symm
        simp only [List.length_map, List.length_take] at h2
        omega
      have hpush_lt : out.val.length < Usize.max := by
        have := order.len_ineq; omega
      simp only [hlt, ↓reduceIte]
      step as ⟨pid, hpid⟩
      have hpid_lt : pid.val < phys.val.length := by
        rw [hpid]; exact hAll _ (List.getElem_mem hlt')
      have hnotge : ¬ pid ≥ phys_len := by scalar_tac
      simp only [hnotge, ↓reduceIte]
      have hcast_pid : (UScalar.cast .Usize pid).val = pid.val :=
        ucast_u64_usize pid (by have := phys.length_ineq; omega)
      step as ⟨idx_u, hidx_u⟩
      have hidx_v : idx_u.val = pid.val := by rw [hidx_u, hcast_pid]
      step as ⟨lk, hlk⟩
      step as ⟨out2, hout2⟩
      step as ⟨i2, hi2⟩
      have hi2' : i2.val = i.val + 1 := by scalar_tac
      refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [hout2, List.map_append, List.map_singleton, hi2',
        List.take_succ_eq_append_getElem hlt', List.map_append, List.map_singleton,
        List.mapM_append, ← hout]
      simp only [List.mapM_cons, List.mapM_nil, List.getElem?_map, ← hpid,
        List.getElem?_eq_getElem hpid_lt, Option.map_some, Option.bind_eq_bind,
        Option.bind_some, pure]
      have hlk_eq : lk = phys.val[pid.val]'hpid_lt := by
        rw [hlk]; congr 1
      rw [hlk_eq]
    · simp only [hlt, ↓reduceIte, WP.spec_ok, true_and]
      have heq : i.val = order.val.length := by scalar_tac
      rw [heq, List.take_length] at hout
      exact hout
  · exact ⟨rfl, hInv⟩

theorem unroll_layer_types_refines_ok (s : schedule.LoopedLayerSchedule)
    (phys : Slice schedule.LayerKind)
    (hlog : (toExecLoop s).logicalLayerCount ≤ U32.max)
    (hAll : ∀ x ∈ (toExecLoop s).executionOrder, x < phys.val.length) :
    ∃ out : alloc.vec.Vec schedule.LayerKind,
      schedule.unroll_layer_types s phys = ok (some out) ∧
      some (out.val.map toExecKind) =
        (toExecLoop s).unrollLayerTypes (phys.val.map toExecKind) := by
  obtain ⟨order, hord, hordv⟩ := execution_order_refines_ok s hlog
  have hAll_ord : ∀ x ∈ order.val, x.val < phys.val.length := by
    intro x hx
    apply hAll x.val
    rw [← hordv]
    exact List.mem_map_of_mem hx
  have hplen : (UScalar.cast .U64 (Slice.len phys)).val = phys.val.length := by
    rw [ucast_usize_u64 (Slice.len phys)]
    rfl
  have hloop := unroll_loop_spec phys order hAll_ord (UScalar.cast .U64 (Slice.len phys)) hplen
    (alloc.vec.Vec.new _) 0#usize (by simp)
  obtain ⟨⟨out, ok1⟩, hres, hok1, hout⟩ := eq_ok_of_spec hloop
  dsimp only at hok1 hout
  subst hok1
  refine ⟨out, ?_, ?_⟩
  · unfold schedule.unroll_layer_types
    simp only [hord, lift, bind_ok, hres]
    rfl
  · unfold LoopedLayerSchedule.unrollLayerTypes
    rw [← hordv, hout]

end Lux.Refine.Schedule

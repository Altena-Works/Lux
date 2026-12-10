import Lux.Exec.Quant
import Lux.Exec.TurboQuant
import Lux.Rust.LuxVerifiedCore

/-!
# `Lux.Refine.QuantPack`: Rust `lux_verified_core::quant_pack` refines `Lux.Exec.Quant` & `Lux.Exec.TurboQuant`

Proves that the Aeneas-extracted Rust quantization packing, format helpers, TurboQuant flush
state machine, and middle-tile causal mask skip functions (`field`, `k8v4_byte`, `tq4_byte`,
`tq2_byte`, `nib3`, `nib3_split`, `pack_i4`, `unpack_i4`, `pack_tq4`, `unpack_tq4`, `pack_tq3`,
`unpack_tq3`, `pack_tq2`, `unpack_tq2`, `tq_use_qjl`, `tq_k_mse_bits`, `tq_v_mse_bits`,
`tq_bytes_per_token`, `qjl_bit`, `qjl_sign`, `bucketize`, `tq_flush_init`, `tq_append`,
`tq_run`, `tq_tile_span`, `tq_list_max`, `tq_list_min`, `tq_tile_needs_causal`, `tq_tile_visible`)
return `Result.ok` matching `Lux.Exec.Quant` and `Lux.Exec.TurboQuant`.
-/

open Aeneas Aeneas.Std Result
open Lux.Rust

namespace Lux.Refine.QuantPack

open Lux.Exec.Quant (packList unpackList field k8v4Byte tq4Byte tq2Byte nib3
  k8v4Enc tq4Enc tq2Enc u4 packI4 unpackI4 packTq4 unpackTq4 packTq3 unpackTq3
  packTq2 unpackTq2 Fmt bytesPerToken field_lt)
open Lux.Exec.TurboQuant (bucketize qjlBit qjlSign TqFlushSt flushWhile flushWhile_eq
  tqAppend tqRun tileSpan listMax listMin tileNeedsCausal tileVisible)

/-! ## Conversion & arithmetic helpers -/

theorem eq_ok_of_spec {α : Type} {x : Result α} {P : α → Prop} (h : x ⦃ r => P r ⦄) :
    ∃ r, x = ok r ∧ P r := by
  cases x <;> simp_all

theorem rMax_div_lt_iff {a b : ℕ} (hb : 0 < b) : U64.rMax / b < a ↔ Std.U64.max < a * b := by
  rw [Nat.div_lt_iff_lt_mul hb, U64.max_eq, U64.rMax]

def u8ToCore (b : Std.U8) : UInt8 := b.val.toUInt8

theorem u8ToCore_toNat (b : Std.U8) : (u8ToCore b).toNat = b.val := by
  unfold u8ToCore
  simp only [Nat.toUInt8, UInt8.toNat_ofNat']
  have := b.hBounds
  exact Nat.mod_eq_of_lt (by scalar_tac)

theorem toUInt8_toNat_u8 (b : Std.U8) : b.val.toUInt8.toNat = b.val := u8ToCore_toNat b

theorem usize_rMax_eq : Usize.rMax = Usize.max := by
  simp only [Usize.rMax, Usize.max, Usize.numBits]
  rcases System.Platform.numBits_eq with h | h <;> simp [h]

theorem ucast_val {src tgt : UScalarTy} (x : UScalar src) (h : x.val ≤ UScalar.max tgt) :
    (UScalar.cast tgt x).val = x.val := by
  have hs := UScalar.cast_inBounds_spec tgt x h
  simpa [lift] using hs

theorem ihcast_u8_val (x : Std.I8) (h0 : 0 ≤ x.val) :
    (IScalar.hcast .U8 x).val = x.val.toNat := by
  have hs := IScalar.hcast_inBounds_spec .U8 x (by
    refine ⟨h0, ?_⟩
    simp only [UScalar.max, UScalarTy.numBits]
    have := x.hBounds
    scalar_tac)
  simp only [lift, WP.spec_ok] at hs
  omega

theorem uhcast_i8_val (x : Std.U8) (h : x.val ≤ 127) :
    (UScalar.hcast .I8 x).val = (x.val : Int) := by
  have hs := UScalar.hcast_inBounds_spec .I8 x (by
    simp only [IScalar.max, IScalarTy.numBits]
    omega)
  simpa [lift] using hs

def toExecFmt : quant_pack.TqFmt → Fmt
  | .Tq4MseV4 => .tq4MseV4
  | .Tq4V4 => .tq4V4
  | .Tq4V4Noqjl => .tq4V4Noqjl
  | .Tq3V4 => .tq3V4
  | .Tq3V2 => .tq3V2

def toExecFlush (s : quant_pack.TqFlushState) : TqFlushSt where
  total := s.total.val
  sink := s.sink.val
  tiles := s.tiles.val
  tail := s.tail.val

theorem add_u64_ok (a b : Std.U64) (h : a.val + b.val ≤ Std.U64.max) :
    ∃ r : Std.U64, quant_pack.add_u64 a b = ok (some r) ∧ r.val = a.val + b.val := by
  have hs : quant_pack.add_u64 a b ⦃ o => ∃ r : Std.U64, o = some r ∧ r.val = a.val + b.val ⦄ := by
    unfold quant_pack.add_u64
    step* <;> simp_all only [U64.rMax, UScalar.ofNatCore_val_eq] <;> scalar_tac
  obtain ⟨_, hx, r, rfl, hr⟩ := eq_ok_of_spec hs
  exact ⟨r, hx, hr⟩

theorem mul_u64_ok (a b : Std.U64) (h : a.val * b.val ≤ Std.U64.max) :
    ∃ r : Std.U64, quant_pack.mul_u64 a b = ok (some r) ∧ r.val = a.val * b.val := by
  have hs : quant_pack.mul_u64 a b ⦃ o => ∃ r : Std.U64, o = some r ∧ r.val = a.val * b.val ⦄ := by
    unfold quant_pack.mul_u64
    step*
    have hb : 0 < b.val := by scalar_tac
    have : i.val < a.val := by scalar_tac
    rw [i_post, rMax_div_lt_iff hb] at this
    omega
  obtain ⟨_, hx, r, rfl, hr⟩ := eq_ok_of_spec hs
  exact ⟨r, hx, hr⟩

/-! ## Byte-level bit packing primitives -/

theorem field_refines (w b t : Std.U8) (hw1 : 1 ≤ w.val) (hw8 : w.val ≤ 8)
    (hshift : w.val * t.val < 8) :
    ∃ r : Std.U8, quant_pack.field w b t = ok r ∧ r.val = field w.val (u8ToCore b) t.val := by
  have hw0 : ¬ w = 0#u8 := by scalar_tac
  have hwgt : ¬ w > 8#u8 := by scalar_tac
  have hcast_w : (UScalar.cast .U16 w).val = w.val :=
    ucast_val w (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac)
  have hcast_t : (UScalar.cast .U16 t).val = t.val :=
    ucast_val t (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac)
  have hspec : quant_pack.field w b t ⦃ r => r.val = field w.val (u8ToCore b) t.val ⦄ := by
    unfold quant_pack.field
    simp only [hw0, hwgt, ↓reduceIte]
    step as ⟨cw, hcw⟩
    step as ⟨ct, hct⟩
    have hcwv : cw.val = w.val := by rw [hcw, hcast_w]
    have hctv : ct.val = t.val := by rw [hct, hcast_t]
    step as ⟨sh, hsh⟩
    have hshv : sh.val = w.val * t.val := by rw [hsh, hcwv, hctv]
    have hsh_lt : ¬ sh ≥ 8#u16 := by scalar_tac
    simp only [hsh_lt, ↓reduceIte]
    have hmask : (if w = 8#u8 then ok 255#u8 else do let i2 ← 1#u8 <<< w; i2 - 1#u8)
        ⦃ mask => mask.val = 2 ^ w.val - 1 ⦄ := by
      by_cases h8 : w = 8#u8
      · simp only [h8, ↓reduceIte, WP.spec_ok]; decide
      · simp only [h8, ↓reduceIte]
        have hwlt : w.val < 8 := by scalar_tac
        step as ⟨i2, hi2, _⟩
        have hp : 1 <<< w.val = 2 ^ w.val := by rw [Nat.shiftLeft_eq, Nat.one_mul]
        have hlt256 : 2 ^ w.val < 256 := by
          have : w.val ≤ 7 := by omega
          calc 2 ^ w.val ≤ 2 ^ 7 := Nat.pow_le_pow_right (by decide) this
            _ < 256 := by decide
        have hpos : 0 < 2 ^ w.val := Nat.two_pow_pos w.val
        have hi2v : i2.val = 2 ^ w.val := by
          rw [hi2, show U8.size = 256 by simp [U8.size, U8.numBits], hp]
          exact Nat.mod_eq_of_lt hlt256
        step as ⟨m, hm⟩
        omega
    apply WP.spec_bind hmask
    intro mask hmaskv
    step as ⟨sh8, hsh8⟩
    have hsh8v : sh8.val = w.val * t.val := by
      rw [hsh8, ucast_val sh (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac), hshv]
    step as ⟨shr, hshr, _⟩
    simp only [UScalar.val_and, hshr, hsh8v, hmaskv]
    unfold field
    rw [UInt8.toNat_and, UInt8.toNat_shiftRight, u8ToCore_toNat]
    have hsh_mod : (w.val * t.val).toUInt8.toNat % 8 = w.val * t.val := by
      simp only [Nat.toUInt8, UInt8.toNat_ofNat']
      have h1 : (w.val * t.val) % 2 ^ 8 = w.val * t.val := Nat.mod_eq_of_lt (by omega)
      rw [h1, Nat.mod_eq_of_lt hshift]
    have hmask_core : (2 ^ w.val - 1).toUInt8.toNat = 2 ^ w.val - 1 := by
      simp only [Nat.toUInt8, UInt8.toNat_ofNat']
      have : 2 ^ w.val ≤ 256 := Nat.pow_le_pow_right (by decide) hw8
      have : 0 < 2 ^ w.val := Nat.two_pow_pos w.val
      exact Nat.mod_eq_of_lt (by omega)
    rw [hsh_mod, hmask_core]
  exact eq_ok_of_spec hspec

theorem field4_refines (b : Std.U8) (t : Std.U8) (ht : t.val < 2) :
    ∃ r : Std.U8, quant_pack.field 4#u8 b t = ok r ∧
      r.val = field 4 (u8ToCore b) t.val ∧ r.val < 16 := by
  obtain ⟨r, hr, hrv⟩ := field_refines 4#u8 b t (by decide) (by decide) (by simp; omega)
  exact ⟨r, hr, hrv, by rw [hrv]; exact field_lt 4 (by decide) (u8ToCore b) t.val⟩

theorem field2_refines (b : Std.U8) (t : Std.U8) (ht : t.val < 4) :
    ∃ r : Std.U8, quant_pack.field 2#u8 b t = ok r ∧
      r.val = field 2 (u8ToCore b) t.val ∧ r.val < 4 := by
  obtain ⟨r, hr, hrv⟩ := field_refines 2#u8 b t (by decide) (by decide) (by simp; omega)
  exact ⟨r, hr, hrv, by rw [hrv]; exact field_lt 2 (by decide) (u8ToCore b) t.val⟩

theorem k8v4_byte_refines (u0 u1 : Std.U8) :
    ∃ r : Std.U8, quant_pack.k8v4_byte u0 u1 = ok r ∧
      u8ToCore r = k8v4Byte u0.val u1.val := by
  have hspec : quant_pack.k8v4_byte u0 u1 ⦃ r => u8ToCore r = k8v4Byte u0.val u1.val ⦄ := by
    unfold quant_pack.k8v4_byte
    step*
    apply UInt8.toNat.inj
    rw [u8ToCore_toNat, UScalar.val_or, i_post, i2_post, i1_post, UScalar.val_and, UScalar.val_and,
      show U8.size = 256 by simp [U8.size, U8.numBits]]
    unfold k8v4Byte
    rw [UInt8.toNat_or, UInt8.toNat_shiftLeft, UInt8.toNat_and, UInt8.toNat_and]
    have h0 : u0.val.toUInt8.toNat = u0.val := u8ToCore_toNat u0
    have h1 : u1.val.toUInt8.toNat = u1.val := u8ToCore_toNat u1
    rw [h0, h1]
    rfl
  exact eq_ok_of_spec hspec

theorem tq4_byte_refines (x0 x1 : Std.U8) (h0 : x0.val < 16) (h1 : x1.val < 16) :
    ∃ r : Std.U8, quant_pack.tq4_byte x0 x1 = ok r ∧
      u8ToCore r = tq4Byte x0.val x1.val := by
  have hspec : quant_pack.tq4_byte x0 x1 ⦃ r => u8ToCore r = tq4Byte x0.val x1.val ⦄ := by
    unfold quant_pack.tq4_byte
    step*
    apply UInt8.toNat.inj
    rw [u8ToCore_toNat, UScalar.val_or, i_post, i2_post, i1_post, UScalar.val_and, UScalar.val_and,
      show U8.size = 256 by simp [U8.size, U8.numBits]]
    have hm0 : x0.val &&& (15#u8).val = x0.val := by
      simp only [UScalar.ofNatCore_val_eq, show (15 : Nat) = 2 ^ 4 - 1 by decide,
        Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt h0]
    have hm1 : x1.val &&& (15#u8).val = x1.val := by
      simp only [UScalar.ofNatCore_val_eq, show (15 : Nat) = 2 ^ 4 - 1 by decide,
        Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt h1]
    rw [hm0, hm1]
    unfold tq4Byte
    rw [UInt8.toNat_or, UInt8.toNat_shiftLeft, toUInt8_toNat_u8 x0, toUInt8_toNat_u8 x1]
    rfl
  exact eq_ok_of_spec hspec

theorem tq2_byte_refines (x0 x1 x2 x3 : Std.U8)
    (h0 : x0.val < 4) (h1 : x1.val < 4) (h2 : x2.val < 4) (h3 : x3.val < 4) :
    ∃ r : Std.U8, quant_pack.tq2_byte x0 x1 x2 x3 = ok r ∧
      u8ToCore r = tq2Byte x0.val x1.val x2.val x3.val := by
  have hmask : ∀ x : Std.U8, x.val < 4 → x.val &&& (3#u8).val = x.val := by
    intro x hx
    simp only [UScalar.ofNatCore_val_eq, show (3 : Nat) = 2 ^ 2 - 1 by decide,
      Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hx]
  have hspec : quant_pack.tq2_byte x0 x1 x2 x3 ⦃ r =>
      u8ToCore r = tq2Byte x0.val x1.val x2.val x3.val ⦄ := by
    unfold quant_pack.tq2_byte
    step*
    apply UInt8.toNat.inj
    rw [u8ToCore_toNat, UScalar.val_or, i6_post, UScalar.val_or, i3_post, UScalar.val_or,
      i_post, i2_post, i1_post, i5_post, i4_post, i8_post, i7_post,
      UScalar.val_and, UScalar.val_and, UScalar.val_and, UScalar.val_and,
      hmask x0 h0, hmask x1 h1, hmask x2 h2, hmask x3 h3,
      show U8.size = 256 by simp [U8.size, U8.numBits]]
    unfold tq2Byte
    rw [UInt8.toNat_or, UInt8.toNat_or, UInt8.toNat_or,
      UInt8.toNat_shiftLeft, UInt8.toNat_shiftLeft, UInt8.toNat_shiftLeft,
      toUInt8_toNat_u8 x0, toUInt8_toNat_u8 x1, toUInt8_toNat_u8 x2, toUInt8_toNat_u8 x3]
    rfl
  exact eq_ok_of_spec hspec

theorem nib3_refines (m s : Std.U8) :
    ∃ r : Std.U8, quant_pack.nib3 m s = ok r ∧ r.val = nib3 m.val s.val ∧ r.val < 16 := by
  have hspec : quant_pack.nib3 m s ⦃ r => r.val = nib3 m.val s.val ∧ r.val < 16 ⦄ := by
    unfold quant_pack.nib3
    step*
    have hv : (i1 ||| i2).val = nib3 m.val s.val := by
      rw [UScalar.val_or, i1_post, i_post, i2_post, UScalar.val_and, UScalar.val_and,
        show U8.size = 256 by simp [U8.size, U8.numBits]]
      unfold nib3
      rw [UInt8.toNat_or, UInt8.toNat_shiftLeft, UInt8.toNat_and, UInt8.toNat_and,
        toUInt8_toNat_u8 m, toUInt8_toNat_u8 s]
      rfl
    refine ⟨hv, ?_⟩
    rw [hv]
    have hm : (m.val &&& 7) < 8 := by
      rw [show (7 : Nat) = 2 ^ 3 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]
      exact Nat.mod_lt _ (by decide)
    have hs : (s.val &&& 1) < 2 := by
      rw [show (1 : Nat) = 2 ^ 1 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]
      exact Nat.mod_lt _ (by decide)
    unfold nib3
    rw [UInt8.toNat_or, UInt8.toNat_shiftLeft, UInt8.toNat_and, UInt8.toNat_and,
      toUInt8_toNat_u8 m, toUInt8_toNat_u8 s]
    simp only [Nat.shiftLeft_eq]
    have hmul : (m.val &&& 7) * 2 ^ 1 < 16 := by omega
    have hmod : (m.val &&& 7) * 2 ^ 1 % 256 = (m.val &&& 7) * 2 ^ 1 := Nat.mod_eq_of_lt (by omega)
    rw [show (7 : UInt8).toNat = 7 from rfl, show (1 : UInt8).toNat = 1 from rfl, hmod]
    rw [← Nat.shiftLeft_eq, ← Nat.shiftLeft_add_eq_or_of_lt (i := 1) (by omega), Nat.shiftLeft_eq]
    omega
  exact eq_ok_of_spec hspec

theorem nib3_split_refines (n : Std.U8) (hn : n.val < 16) :
    ∃ m s : Std.U8, quant_pack.nib3_split n = ok (m, s) ∧
      m.val = n.val >>> 1 ∧ s.val = n.val &&& 1 := by
  have hspec : quant_pack.nib3_split n ⦃ p => p.1.val = n.val >>> 1 ∧ p.2.val = n.val &&& 1 ⦄ := by
    unfold quant_pack.nib3_split
    step*
  obtain ⟨⟨m, s⟩, h, hm, hs⟩ := eq_ok_of_spec hspec
  exact ⟨m, s, h, hm, hs⟩

/-! ## Slice packing & unpacking (`pack_i4`, `unpack_i4`, `pack_tq4/3/2`, `unpack_tq4/3/2`) -/

private theorem pack_i4_loop_spec (qs : Slice Std.I8)
    (heven : qs.val.length % 2 = 0)
    (hbounds : ∀ q ∈ qs.val, -8 ≤ q.val ∧ q.val ≤ 7)
    (out0 : alloc.vec.Vec Std.U8) (i0 : Std.Usize)
    (hInv : i0.val ≤ qs.val.length ∧ i0.val % 2 = 0 ∧
      out0.val.map u8ToCore =
        (List.range (i0.val / 2)).map fun j =>
          k8v4Enc fun t => (qs.val.map (fun q => u4 q.val)).getD (2 * j + t) 0) :
    quant_pack.pack_i4_loop qs out0 i0 ⦃ o =>
      ∃ out : alloc.vec.Vec Std.U8, o = some out ∧
        out.val.map u8ToCore = packI4 (qs.val.map IScalar.val) ⦄ := by
  unfold quant_pack.pack_i4_loop
  apply loop.spec_decr_nat
    (measure := fun st => qs.val.length - st.2.val)
    (inv := fun st => st.2.val ≤ qs.val.length ∧ st.2.val % 2 = 0 ∧
      st.1.val.map u8ToCore =
        (List.range (st.2.val / 2)).map fun j =>
          k8v4Enc fun t => (qs.val.map (fun q => u4 q.val)).getD (2 * j + t) 0)
  · intro ⟨out, i⟩ ⟨hi, hieven, hout⟩
    dsimp only at hi hieven hout
    unfold quant_pack.pack_i4_loop.body
    by_cases hlt : i < Slice.len qs
    · have hlt0 : i.val < qs.val.length := by scalar_tac
      have hlt1 : i.val + 1 < qs.val.length := by omega
      have hlen_out : out.val.length = i.val / 2 := by
        have := congrArg List.length hout; simp at this; exact this
      have hpush_lt : out.val.length < Usize.max := by
        have := qs.length_ineq; omega
      simp only [hlt, ↓reduceIte]
      step as ⟨q0, hq0⟩
      step as ⟨i2, hi2⟩
      have hi2v : i2.val = i.val + 1 := by scalar_tac
      step as ⟨q1, hq1⟩
      have hq0_b := hbounds q0 (by rw [hq0]; exact List.getElem_mem hlt0)
      have hq1_b := hbounds q1 (by rw [hq1]; exact List.getElem_mem (by omega))
      have hn1 : ¬ q0 < (-8)#i8 := by scalar_tac
      have hn2 : ¬ q0 > 7#i8 := by scalar_tac
      have hn3 : ¬ q1 < (-8)#i8 := by scalar_tac
      have hn4 : ¬ q1 > 7#i8 := by scalar_tac
      simp only [hn1, hn2, hn3, hn4, ↓reduceIte]
      step as ⟨s0, hs0⟩
      step as ⟨u0, hu0⟩
      step as ⟨s1, hs1⟩
      step as ⟨u1, hu1⟩
      obtain ⟨byte, hbyte, hbytev⟩ := k8v4_byte_refines u0 u1
      rw [hbyte, bind_ok]
      step as ⟨out1, hout1⟩
      step as ⟨i6, hi6⟩
      refine ⟨by scalar_tac, by scalar_tac, ?_, by scalar_tac⟩
      rw [hout1, List.map_append, hout, List.map_singleton, hbytev]
      have hi6div : i6.val / 2 = i.val / 2 + 1 := by scalar_tac
      rw [hi6div, List.range_succ, List.map_append, List.map_singleton]
      congr 2
      have hu0v : u0.val = u4 q0.val := by
        rw [hu0, ihcast_u8_val s0 (by scalar_tac)]; unfold u4; omega
      have hu1v : u1.val = u4 q1.val := by
        rw [hu1, ihcast_u8_val s1 (by scalar_tac)]; unfold u4; omega
      have hg0 : (qs.val.map (fun q => u4 q.val)).getD (2 * (i.val / 2) + 0) 0 = u4 q0.val := by
        have hidx : 2 * (i.val / 2) + 0 = i.val := by omega
        rw [hidx, List.getD_eq_getElem?_getD, List.getElem?_map,
          List.getElem?_eq_getElem hlt0, Option.map_some, Option.getD_some, hq0]
      have hg1 : (qs.val.map (fun q => u4 q.val)).getD (2 * (i.val / 2) + 1) 0 = u4 q1.val := by
        have hidx : 2 * (i.val / 2) + 1 = i2.val := by omega
        rw [hidx, List.getD_eq_getElem?_getD, List.getElem?_map,
          List.getElem?_eq_getElem (by omega), Option.map_some, Option.getD_some, hq1]
      simp only [k8v4Enc, hg0, hg1, hu0v, hu1v]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = qs.val.length := by scalar_tac
      refine ⟨out, rfl, ?_⟩
      rw [hout, heq]
      simp only [packI4, packList, List.map_map, List.length_map, Function.comp_def]
  · exact hInv

theorem pack_i4_refines_ok (qs : Slice Std.I8)
    (heven : qs.val.length % 2 = 0)
    (hbounds : ∀ q ∈ qs.val, -8 ≤ q.val ∧ q.val ≤ 7) :
    ∃ out : alloc.vec.Vec Std.U8,
      quant_pack.pack_i4 qs = ok (some out) ∧
      out.val.map u8ToCore = packI4 (qs.val.map IScalar.val) := by
  have hspec : quant_pack.pack_i4 qs ⦃ o =>
      ∃ out : alloc.vec.Vec Std.U8, o = some out ∧
        out.val.map u8ToCore = packI4 (qs.val.map IScalar.val) ⦄ := by
    unfold quant_pack.pack_i4
    step as ⟨rem, hrem⟩
    rw [ite_eq_right (by scalar_tac)]
    exact pack_i4_loop_spec qs heven hbounds (alloc.vec.Vec.new Std.U8) 0#usize (by simp)
  obtain ⟨_, ho, out, rfl, hout⟩ := eq_ok_of_spec hspec
  exact ⟨out, ho, hout⟩

theorem pack_i4_odd_none (qs : Slice Std.I8) (hodd : qs.val.length % 2 ≠ 0) :
    quant_pack.pack_i4 qs = ok none := by
  have hspec : quant_pack.pack_i4 qs ⦃ o => o = none ⦄ := by
    unfold quant_pack.pack_i4
    step as ⟨rem, hrem⟩
    have hrem1 : rem != 0#usize := by scalar_tac
    simp only [hrem1, ↓reduceIte, WP.spec_ok]
  obtain ⟨_, ho, rfl⟩ := eq_ok_of_spec hspec
  exact ho

private theorem unpack_i4_loop_spec (bs : Slice Std.U8)
    (hcap : 2 * bs.val.length ≤ Usize.max)
    (out0 : alloc.vec.Vec Std.I8) (i0 : Std.Usize)
    (hInv : i0.val ≤ bs.val.length ∧
      out0.val.map IScalar.val =
        (List.range (2 * i0.val)).map fun k =>
          (field 4 ((bs.val.map u8ToCore).getD (k / 2) 0) (k % 2) : Int) - 8) :
    quant_pack.unpack_i4_loop bs out0 i0 ⦃ out =>
      out.val.map IScalar.val = unpackI4 (bs.val.map u8ToCore) ⦄ := by
  unfold quant_pack.unpack_i4_loop
  apply loop.spec_decr_nat
    (measure := fun st => bs.val.length - st.2.val)
    (inv := fun st => st.2.val ≤ bs.val.length ∧
      st.1.val.map IScalar.val =
        (List.range (2 * st.2.val)).map fun k =>
          (field 4 ((bs.val.map u8ToCore).getD (k / 2) 0) (k % 2) : Int) - 8)
  · intro ⟨out, i⟩ ⟨hi, hout⟩
    dsimp only at hi hout
    unfold quant_pack.unpack_i4_loop.body
    by_cases hlt : i < Slice.len bs
    · have hlt' : i.val < bs.val.length := by scalar_tac
      have hlen_out : out.val.length = 2 * i.val := by
        have := congrArg List.length hout; simp at this; exact this
      simp only [hlt, ↓reduceIte]
      step as ⟨b, hb⟩
      obtain ⟨f0, hf0, hf0v, hf0lt⟩ := field4_refines b 0#u8 (by decide)
      obtain ⟨f1, hf1, hf1v, hf1lt⟩ := field4_refines b 1#u8 (by decide)
      rw [hf0, bind_ok]
      step as ⟨i3, hi3⟩
      have hi3v : i3.val = (f0.val : Int) := by rw [hi3]; exact uhcast_i8_val f0 (by omega)
      step as ⟨lo, hlo⟩
      rw [hf1, bind_ok]
      step as ⟨i5, hi5⟩
      have hi5v : i5.val = (f1.val : Int) := by rw [hi5]; exact uhcast_i8_val f1 (by omega)
      step as ⟨hi_v, hhi⟩
      have hpush1 : out.val.length < Usize.max := by omega
      step as ⟨out1, hout1⟩
      have hpush2 : out1.val.length < Usize.max := by rw [hout1]; simp; omega
      step as ⟨out2, hout2⟩
      step as ⟨i6, hi6⟩
      refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [hout2, hout1, List.map_append, List.map_append, hout, List.map_singleton,
        List.map_singleton]
      have h2i6 : 2 * i6.val = (2 * i.val + 1) + 1 := by scalar_tac
      rw [h2i6, List.range_succ, List.range_succ, List.map_append, List.map_append,
        List.map_singleton, List.map_singleton]
      have hgetb : (bs.val.map u8ToCore).getD i.val 0 = u8ToCore b := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_map,
          List.getElem?_eq_getElem hlt', Option.map_some, Option.getD_some, hb]
      have hd0 : (2 * i.val) / 2 = i.val := by omega
      have hm0 : (2 * i.val) % 2 = 0 := by omega
      have hd1 : (2 * i.val + 1) / 2 = i.val := by omega
      have hm1 : (2 * i.val + 1) % 2 = 1 := by omega
      have hlo_eq : lo.val = (field 4 (u8ToCore b) 0 : Int) - 8 := by
        rw [hlo, hi3v, hf0v]; rfl
      have hhi_eq : hi_v.val = (field 4 (u8ToCore b) 1 : Int) - 8 := by
        rw [hhi, hi5v, hf1v]; rfl
      rw [hd0, hm0, hd1, hm1, hgetb, hlo_eq, hhi_eq]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = bs.val.length := by scalar_tac
      rw [hout, heq]
      simp only [unpackI4, unpackList, List.map_map, List.length_map, Function.comp_def]
  · exact hInv

theorem unpack_i4_refines_ok (bs : Slice Std.U8) (hcap : bs.val.length ≤ Usize.max / 2) :
    ∃ out : alloc.vec.Vec Std.I8,
      quant_pack.unpack_i4 bs = ok (some out) ∧
      out.val.map IScalar.val = unpackI4 (bs.val.map u8ToCore) := by
  have hspec : quant_pack.unpack_i4 bs ⦃ o =>
      ∃ out : alloc.vec.Vec Std.I8, o = some out ∧
        out.val.map IScalar.val = unpackI4 (bs.val.map u8ToCore) ⦄ := by
    unfold quant_pack.unpack_i4
    step as ⟨lim, hlim⟩
    have hnotgt : ¬ Slice.len bs > lim := by
      have : lim.val = Usize.max / 2 := by rw [hlim, ← usize_rMax_eq]
      scalar_tac
    simp only [hnotgt, ↓reduceIte]
    have hloop := unpack_i4_loop_spec bs (by omega) (alloc.vec.Vec.new Std.I8) 0#usize (by simp)
    apply WP.spec_bind hloop
    intro out hout
    simp only [WP.spec_ok]
    exact ⟨out, rfl, hout⟩
  obtain ⟨_, ho, out, rfl, hout⟩ := eq_ok_of_spec hspec
  exact ⟨out, ho, hout⟩

private theorem pack_tq4_loop_spec (xs : Slice Std.U8)
    (heven : xs.val.length % 2 = 0)
    (hbounds : ∀ x ∈ xs.val, x.val < 16)
    (out0 : alloc.vec.Vec Std.U8) (i0 : Std.Usize)
    (hInv : i0.val ≤ xs.val.length ∧ i0.val % 2 = 0 ∧
      out0.val.map u8ToCore =
        (List.range (i0.val / 2)).map fun j =>
          tq4Enc fun t => (xs.val.map UScalar.val).getD (2 * j + t) 0) :
    quant_pack.pack_tq4_loop xs out0 i0 ⦃ o =>
      ∃ out : alloc.vec.Vec Std.U8, o = some out ∧
        out.val.map u8ToCore = packTq4 (xs.val.map UScalar.val) ⦄ := by
  unfold quant_pack.pack_tq4_loop
  apply loop.spec_decr_nat
    (measure := fun st => xs.val.length - st.2.val)
    (inv := fun st => st.2.val ≤ xs.val.length ∧ st.2.val % 2 = 0 ∧
      st.1.val.map u8ToCore =
        (List.range (st.2.val / 2)).map fun j =>
          tq4Enc fun t => (xs.val.map UScalar.val).getD (2 * j + t) 0)
  · intro ⟨out, i⟩ ⟨hi, hieven, hout⟩
    dsimp only at hi hieven hout
    unfold quant_pack.pack_tq4_loop.body
    by_cases hlt : i < Slice.len xs
    · have hlt0 : i.val < xs.val.length := by scalar_tac
      have hlt1 : i.val + 1 < xs.val.length := by omega
      have hlen_out : out.val.length = i.val / 2 := by
        have := congrArg List.length hout; simp at this; exact this
      have hpush_lt : out.val.length < Usize.max := by
        have := xs.length_ineq; omega
      simp only [hlt, ↓reduceIte]
      step as ⟨x0, hx0⟩
      step as ⟨i2, hi2⟩
      have hi2v : i2.val = i.val + 1 := by scalar_tac
      step as ⟨x1, hx1⟩
      have hx0_b := hbounds x0 (by rw [hx0]; exact List.getElem_mem hlt0)
      have hx1_b := hbounds x1 (by rw [hx1]; exact List.getElem_mem (by omega))
      have hn0 : ¬ x0 ≥ 16#u8 := by scalar_tac
      have hn1 : ¬ x1 ≥ 16#u8 := by scalar_tac
      simp only [hn0, hn1, ↓reduceIte]
      obtain ⟨byte, hbyte, hbytev⟩ := tq4_byte_refines x0 x1 hx0_b hx1_b
      rw [hbyte, bind_ok]
      step as ⟨out1, hout1⟩
      step as ⟨i4, hi4⟩
      refine ⟨by scalar_tac, by scalar_tac, ?_, by scalar_tac⟩
      rw [hout1, List.map_append, hout, List.map_singleton, hbytev]
      have hi4div : i4.val / 2 = i.val / 2 + 1 := by scalar_tac
      rw [hi4div, List.range_succ, List.map_append, List.map_singleton]
      congr 2
      have hg0 : (xs.val.map UScalar.val).getD (2 * (i.val / 2) + 0) 0 = x0.val := by
        have hidx : 2 * (i.val / 2) + 0 = i.val := by omega
        rw [hidx, List.getD_eq_getElem?_getD, List.getElem?_map,
          List.getElem?_eq_getElem hlt0, Option.map_some, Option.getD_some, hx0]
      have hg1 : (xs.val.map UScalar.val).getD (2 * (i.val / 2) + 1) 0 = x1.val := by
        have hidx : 2 * (i.val / 2) + 1 = i2.val := by omega
        rw [hidx, List.getD_eq_getElem?_getD, List.getElem?_map,
          List.getElem?_eq_getElem (by omega), Option.map_some, Option.getD_some, hx1]
      simp only [tq4Enc, hg0, hg1]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = xs.val.length := by scalar_tac
      refine ⟨out, rfl, ?_⟩
      rw [hout, heq]
      simp only [packTq4, packList, List.length_map]
  · exact hInv

theorem pack_tq4_refines_ok (xs : Slice Std.U8)
    (heven : xs.val.length % 2 = 0)
    (hbounds : ∀ x ∈ xs.val, x.val < 16) :
    ∃ out : alloc.vec.Vec Std.U8,
      quant_pack.pack_tq4 xs = ok (some out) ∧
      out.val.map u8ToCore = packTq4 (xs.val.map UScalar.val) := by
  have hspec : quant_pack.pack_tq4 xs ⦃ o =>
      ∃ out : alloc.vec.Vec Std.U8, o = some out ∧
        out.val.map u8ToCore = packTq4 (xs.val.map UScalar.val) ⦄ := by
    unfold quant_pack.pack_tq4
    step as ⟨rem, hrem⟩
    rw [ite_eq_right (by scalar_tac)]
    exact pack_tq4_loop_spec xs heven hbounds (alloc.vec.Vec.new Std.U8) 0#usize (by simp)
  obtain ⟨_, ho, out, rfl, hout⟩ := eq_ok_of_spec hspec
  exact ⟨out, ho, hout⟩

private theorem unpack_tq4_loop_spec (bs : Slice Std.U8)
    (hcap : 2 * bs.val.length ≤ Usize.max)
    (out0 : alloc.vec.Vec Std.U8) (i0 : Std.Usize)
    (hInv : i0.val ≤ bs.val.length ∧
      out0.val.map UScalar.val =
        (List.range (2 * i0.val)).map fun k =>
          field 4 ((bs.val.map u8ToCore).getD (k / 2) 0) (k % 2)) :
    quant_pack.unpack_tq4_loop bs out0 i0 ⦃ out =>
      out.val.map UScalar.val = unpackTq4 (bs.val.map u8ToCore) ⦄ := by
  unfold quant_pack.unpack_tq4_loop
  apply loop.spec_decr_nat
    (measure := fun st => bs.val.length - st.2.val)
    (inv := fun st => st.2.val ≤ bs.val.length ∧
      st.1.val.map UScalar.val =
        (List.range (2 * st.2.val)).map fun k =>
          field 4 ((bs.val.map u8ToCore).getD (k / 2) 0) (k % 2))
  · intro ⟨out, i⟩ ⟨hi, hout⟩
    dsimp only at hi hout
    unfold quant_pack.unpack_tq4_loop.body
    by_cases hlt : i < Slice.len bs
    · have hlt' : i.val < bs.val.length := by scalar_tac
      have hlen_out : out.val.length = 2 * i.val := by
        have := congrArg List.length hout; simp at this; exact this
      simp only [hlt, ↓reduceIte]
      step as ⟨b, hb⟩
      obtain ⟨f0, hf0, hf0v, _⟩ := field4_refines b 0#u8 (by decide)
      obtain ⟨f1, hf1, hf1v, _⟩ := field4_refines b 1#u8 (by decide)
      rw [hf0, bind_ok]
      have hpush1 : out.val.length < Usize.max := by omega
      step as ⟨out1, hout1⟩
      rw [hf1, bind_ok]
      have hpush2 : out1.val.length < Usize.max := by rw [hout1]; simp; omega
      step as ⟨out2, hout2⟩
      step as ⟨i4, hi4⟩
      refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [hout2, hout1, List.map_append, List.map_append, hout, List.map_singleton,
        List.map_singleton]
      have h2i4 : 2 * i4.val = (2 * i.val + 1) + 1 := by scalar_tac
      rw [h2i4, List.range_succ, List.range_succ, List.map_append, List.map_append,
        List.map_singleton, List.map_singleton]
      have hgetb : (bs.val.map u8ToCore).getD i.val 0 = u8ToCore b := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_map,
          List.getElem?_eq_getElem hlt', Option.map_some, Option.getD_some, hb]
      have hd0 : (2 * i.val) / 2 = i.val := by omega
      have hm0 : (2 * i.val) % 2 = 0 := by omega
      have hd1 : (2 * i.val + 1) / 2 = i.val := by omega
      have hm1 : (2 * i.val + 1) % 2 = 1 := by omega
      rw [hd0, hm0, hd1, hm1, hgetb, hf0v, hf1v]
      rfl
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = bs.val.length := by scalar_tac
      rw [hout, heq]
      simp only [unpackTq4, unpackList, List.length_map]
  · exact hInv

theorem unpack_tq4_refines_ok (bs : Slice Std.U8) (hcap : bs.val.length ≤ Usize.max / 2) :
    ∃ out : alloc.vec.Vec Std.U8,
      quant_pack.unpack_tq4 bs = ok (some out) ∧
      out.val.map UScalar.val = unpackTq4 (bs.val.map u8ToCore) := by
  have hspec : quant_pack.unpack_tq4 bs ⦃ o =>
      ∃ out : alloc.vec.Vec Std.U8, o = some out ∧
        out.val.map UScalar.val = unpackTq4 (bs.val.map u8ToCore) ⦄ := by
    unfold quant_pack.unpack_tq4
    step as ⟨lim, hlim⟩
    have hnotgt : ¬ Slice.len bs > lim := by
      have : lim.val = Usize.max / 2 := by rw [hlim, ← usize_rMax_eq]
      scalar_tac
    simp only [hnotgt, ↓reduceIte]
    have hloop := unpack_tq4_loop_spec bs (by omega) (alloc.vec.Vec.new Std.U8) 0#usize (by simp)
    apply WP.spec_bind hloop
    intro out hout
    simp only [WP.spec_ok]
    exact ⟨out, rfl, hout⟩
  obtain ⟨_, ho, out, rfl, hout⟩ := eq_ok_of_spec hspec
  exact ⟨out, ho, hout⟩

private theorem pack_tq3_loop_spec (ms ss : Slice Std.U8)
    (hlen : ms.val.length = ss.val.length)
    (heven : ms.val.length % 2 = 0)
    (hm : ∀ m ∈ ms.val, m.val < 8)
    (hs : ∀ s ∈ ss.val, s.val < 2)
    (out0 : alloc.vec.Vec Std.U8) (i0 : Std.Usize)
    (hInv : i0.val ≤ ms.val.length ∧ i0.val % 2 = 0 ∧
      out0.val.map u8ToCore =
        (List.range (i0.val / 2)).map fun j =>
          tq4Enc fun t =>
            (List.zipWith nib3 (ms.val.map UScalar.val) (ss.val.map UScalar.val)).getD (2 * j + t) 0) :
    quant_pack.pack_tq3_loop ms ss out0 i0 ⦃ o =>
      ∃ out : alloc.vec.Vec Std.U8, o = some out ∧
        out.val.map u8ToCore = packTq3 (ms.val.map UScalar.val) (ss.val.map UScalar.val) ⦄ := by
  unfold quant_pack.pack_tq3_loop
  apply loop.spec_decr_nat
    (measure := fun st => ms.val.length - st.2.val)
    (inv := fun st => st.2.val ≤ ms.val.length ∧ st.2.val % 2 = 0 ∧
      st.1.val.map u8ToCore =
        (List.range (st.2.val / 2)).map fun j =>
          tq4Enc fun t =>
            (List.zipWith nib3 (ms.val.map UScalar.val) (ss.val.map UScalar.val)).getD (2 * j + t) 0)
  · intro ⟨out, i⟩ ⟨hi, hieven, hout⟩
    dsimp only at hi hieven hout
    unfold quant_pack.pack_tq3_loop.body
    by_cases hlt : i < Slice.len ms
    · have hlt0 : i.val < ms.val.length := by scalar_tac
      have hlt1 : i.val + 1 < ms.val.length := by omega
      have hlen_out : out.val.length = i.val / 2 := by
        have := congrArg List.length hout; simp at this; exact this
      have hpush_lt : out.val.length < Usize.max := by
        have := ms.length_ineq; omega
      simp only [hlt, ↓reduceIte]
      step as ⟨m0, hm0⟩
      step as ⟨s0, hs0⟩
      step as ⟨i2, hi2⟩
      have hi2v : i2.val = i.val + 1 := by scalar_tac
      step as ⟨m1, hm1⟩
      step as ⟨s1, hs1⟩
      have hm0_b := hm m0 (by rw [hm0]; exact List.getElem_mem hlt0)
      have hs0_b := hs s0 (by rw [hs0]; exact List.getElem_mem (by omega))
      have hm1_b := hm m1 (by rw [hm1]; exact List.getElem_mem (by omega))
      have hs1_b := hs s1 (by rw [hs1]; exact List.getElem_mem (by omega))
      have hn1 : ¬ m0 ≥ 8#u8 := by scalar_tac
      have hn2 : ¬ s0 ≥ 2#u8 := by scalar_tac
      have hn3 : ¬ m1 ≥ 8#u8 := by scalar_tac
      have hn4 : ¬ s1 ≥ 2#u8 := by scalar_tac
      simp only [hn1, hn2, hn3, hn4, ↓reduceIte]
      obtain ⟨n0, hn0, hn0v, hn0lt⟩ := nib3_refines m0 s0
      obtain ⟨n1, hn1', hn1v, hn1lt⟩ := nib3_refines m1 s1
      obtain ⟨byte, hbyte, hbytev⟩ := tq4_byte_refines n0 n1 hn0lt hn1lt
      rw [hn0, bind_ok, hn1', bind_ok, hbyte, bind_ok]
      step as ⟨out1, hout1⟩
      step as ⟨i6, hi6⟩
      refine ⟨by scalar_tac, by scalar_tac, ?_, by scalar_tac⟩
      rw [hout1, List.map_append, hout, List.map_singleton, hbytev, hn0v, hn1v]
      have hi6div : i6.val / 2 = i.val / 2 + 1 := by scalar_tac
      rw [hi6div, List.range_succ, List.map_append, List.map_singleton]
      congr 2
      have hzw_len : (List.zipWith nib3 (ms.val.map UScalar.val) (ss.val.map UScalar.val)).length =
          ms.val.length := by simp [hlen]
      have hg0 : (List.zipWith nib3 (ms.val.map UScalar.val) (ss.val.map UScalar.val)).getD
          (2 * (i.val / 2) + 0) 0 = nib3 m0.val s0.val := by
        have hidx : 2 * (i.val / 2) + 0 = i.val := by omega
        rw [hidx, List.getD_eq_getElem?_getD,
          List.getElem?_eq_getElem (by omega), Option.getD_some,
          List.getElem_zipWith, List.getElem_map, List.getElem_map, hm0, hs0]
      have hg1 : (List.zipWith nib3 (ms.val.map UScalar.val) (ss.val.map UScalar.val)).getD
          (2 * (i.val / 2) + 1) 0 = nib3 m1.val s1.val := by
        have hidx : 2 * (i.val / 2) + 1 = i2.val := by omega
        rw [hidx, List.getD_eq_getElem?_getD,
          List.getElem?_eq_getElem (by omega), Option.getD_some,
          List.getElem_zipWith, List.getElem_map, List.getElem_map, hm1, hs1]
      simp only [tq4Enc, hg0, hg1]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = ms.val.length := by scalar_tac
      refine ⟨out, rfl, ?_⟩
      rw [hout, heq]
      simp only [packTq3, packTq4, packList, List.length_zipWith, List.length_map, ← hlen,
        Nat.min_self]
  · exact hInv

theorem pack_tq3_refines_ok (ms ss : Slice Std.U8)
    (hlen : ms.val.length = ss.val.length)
    (heven : ms.val.length % 2 = 0)
    (hm : ∀ m ∈ ms.val, m.val < 8)
    (hs : ∀ s ∈ ss.val, s.val < 2) :
    ∃ out : alloc.vec.Vec Std.U8,
      quant_pack.pack_tq3 ms ss = ok (some out) ∧
      out.val.map u8ToCore = packTq3 (ms.val.map UScalar.val) (ss.val.map UScalar.val) := by
  have hspec : quant_pack.pack_tq3 ms ss ⦃ o =>
      ∃ out : alloc.vec.Vec Std.U8, o = some out ∧
        out.val.map u8ToCore = packTq3 (ms.val.map UScalar.val) (ss.val.map UScalar.val) ⦄ := by
    unfold quant_pack.pack_tq3
    rw [ite_eq_right (by scalar_tac)]
    step as ⟨rem, hrem⟩
    rw [ite_eq_right (by scalar_tac)]
    exact pack_tq3_loop_spec ms ss hlen heven hm hs (alloc.vec.Vec.new Std.U8) 0#usize (by simp)
  obtain ⟨_, ho, out, rfl, hout⟩ := eq_ok_of_spec hspec
  exact ⟨out, ho, hout⟩

private theorem unpack_tq3_loop_spec (bs : Slice Std.U8)
    (hcap : 2 * bs.val.length ≤ Usize.max)
    (ms0 ss0 : alloc.vec.Vec Std.U8) (i0 : Std.Usize)
    (hInv : i0.val ≤ bs.val.length ∧
      ms0.val.map UScalar.val =
        ((List.range (2 * i0.val)).map fun k =>
          field 4 ((bs.val.map u8ToCore).getD (k / 2) 0) (k % 2)).map (· >>> 1) ∧
      ss0.val.map UScalar.val =
        ((List.range (2 * i0.val)).map fun k =>
          field 4 ((bs.val.map u8ToCore).getD (k / 2) 0) (k % 2)).map (· &&& 1)) :
    quant_pack.unpack_tq3_loop bs ms0 ss0 i0 ⦃ res =>
      (res.1.val.map UScalar.val, res.2.val.map UScalar.val) =
        unpackTq3 (bs.val.map u8ToCore) ⦄ := by
  unfold quant_pack.unpack_tq3_loop
  apply loop.spec_decr_nat
    (measure := fun st => bs.val.length - st.2.2.val)
    (inv := fun st => st.2.2.val ≤ bs.val.length ∧
      st.1.val.map UScalar.val =
        ((List.range (2 * st.2.2.val)).map fun k =>
          field 4 ((bs.val.map u8ToCore).getD (k / 2) 0) (k % 2)).map (· >>> 1) ∧
      st.2.1.val.map UScalar.val =
        ((List.range (2 * st.2.2.val)).map fun k =>
          field 4 ((bs.val.map u8ToCore).getD (k / 2) 0) (k % 2)).map (· &&& 1))
  · intro ⟨ms, ss, i⟩ ⟨hi, hms, hss⟩
    dsimp only at hi hms hss
    unfold quant_pack.unpack_tq3_loop.body
    by_cases hlt : i < Slice.len bs
    · have hlt' : i.val < bs.val.length := by scalar_tac
      have hlen_m : ms.val.length = 2 * i.val := by
        have := congrArg List.length hms; simp at this; exact this
      have hlen_s : ss.val.length = 2 * i.val := by
        have := congrArg List.length hss; simp at this; exact this
      simp only [hlt, ↓reduceIte]
      step as ⟨b, hb⟩
      obtain ⟨f0, hf0, hf0v, hf0lt⟩ := field4_refines b 0#u8 (by decide)
      obtain ⟨m0, s0, hsp0, hm0v, hs0v⟩ := nib3_split_refines f0 hf0lt
      obtain ⟨f1, hf1, hf1v, hf1lt⟩ := field4_refines b 1#u8 (by decide)
      obtain ⟨m1, s1, hsp1, hm1v, hs1v⟩ := nib3_split_refines f1 hf1lt
      rw [hf0, bind_ok, hsp0, bind_ok]
      change (do
        let i3 ← quant_pack.field 4#u8 b 1#u8
        let (m1, s1) ← quant_pack.nib3_split i3
        let ms1 ← ms.push m0
        let ss1 ← ss.push s0
        let ms2 ← ms1.push m1
        let ss2 ← ss1.push s1
        let i4 ← i + 1#usize
        ok (ControlFlow.cont (ms2, ss2, i4))) ⦃ _ ⦄
      rw [hf1, bind_ok, hsp1, bind_ok]
      change (do
        let ms1 ← ms.push m0
        let ss1 ← ss.push s0
        let ms2 ← ms1.push m1
        let ss2 ← ss1.push s1
        let i4 ← i + 1#usize
        ok (ControlFlow.cont (ms2, ss2, i4))) ⦃ _ ⦄
      have hpm1 : ms.val.length < Usize.max := by omega
      have hps1 : ss.val.length < Usize.max := by omega
      step as ⟨ms1, hms1⟩
      step as ⟨ss1, hss1⟩
      have hpm2 : ms1.val.length < Usize.max := by rw [hms1]; simp; omega
      have hps2 : ss1.val.length < Usize.max := by rw [hss1]; simp; omega
      step as ⟨ms2, hms2⟩
      step as ⟨ss2, hss2⟩
      step as ⟨i4, hi4⟩
      have h2i4 : 2 * i4.val = (2 * i.val + 1) + 1 := by scalar_tac
      have hgetb : (bs.val.map u8ToCore).getD i.val 0 = u8ToCore b := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_map,
          List.getElem?_eq_getElem hlt', Option.map_some, Option.getD_some, hb]
      have hd0 : (2 * i.val) / 2 = i.val := by omega
      have hm0' : (2 * i.val) % 2 = 0 := by omega
      have hd1 : (2 * i.val + 1) / 2 = i.val := by omega
      have hm1' : (2 * i.val + 1) % 2 = 1 := by omega
      refine ⟨by scalar_tac, ?_, ?_, by scalar_tac⟩
      · rw [hms2, hms1, List.map_append, List.map_append, hms, List.map_singleton,
          List.map_singleton, h2i4, List.range_succ, List.range_succ,
          List.map_append, List.map_append, List.map_append, List.map_append,
          List.map_singleton, List.map_singleton, List.map_singleton, List.map_singleton,
          hd0, hm0', hd1, hm1', hgetb, hm0v, hm1v, hf0v, hf1v]
        rfl
      · rw [hss2, hss1, List.map_append, List.map_append, hss, List.map_singleton,
          List.map_singleton, h2i4, List.range_succ, List.range_succ,
          List.map_append, List.map_append, List.map_append, List.map_append,
          List.map_singleton, List.map_singleton, List.map_singleton, List.map_singleton,
          hd0, hm0', hd1, hm1', hgetb, hs0v, hs1v, hf0v, hf1v]
        rfl
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = bs.val.length := by scalar_tac
      rw [hms, hss, heq]
      simp only [unpackTq3, unpackTq4, unpackList, List.length_map]
  · exact hInv

theorem unpack_tq3_refines_ok (bs : Slice Std.U8) (hcap : bs.val.length ≤ Usize.max / 2) :
    ∃ ms ss : alloc.vec.Vec Std.U8,
      quant_pack.unpack_tq3 bs = ok (some (ms, ss)) ∧
      (ms.val.map UScalar.val, ss.val.map UScalar.val) = unpackTq3 (bs.val.map u8ToCore) := by
  have hspec : quant_pack.unpack_tq3 bs ⦃ o =>
      ∃ ms ss : alloc.vec.Vec Std.U8, o = some (ms, ss) ∧
        (ms.val.map UScalar.val, ss.val.map UScalar.val) = unpackTq3 (bs.val.map u8ToCore) ⦄ := by
    unfold quant_pack.unpack_tq3
    step as ⟨lim, hlim⟩
    have hnotgt : ¬ Slice.len bs > lim := by
      have : lim.val = Usize.max / 2 := by rw [hlim, ← usize_rMax_eq]
      scalar_tac
    simp only [hnotgt, ↓reduceIte]
    have hloop := unpack_tq3_loop_spec bs (by omega) (alloc.vec.Vec.new Std.U8)
      (alloc.vec.Vec.new Std.U8) 0#usize (by simp)
    apply WP.spec_bind hloop
    intro ⟨ms, ss⟩ hres
    change ok (some (ms, ss)) ⦃ _ ⦄
    simp only [WP.spec_ok]
    exact ⟨ms, ss, rfl, hres⟩
  obtain ⟨_, ho, ms, ss, rfl, hres⟩ := eq_ok_of_spec hspec
  exact ⟨ms, ss, ho, hres⟩

private theorem pack_tq2_loop_spec (xs : Slice Std.U8)
    (hdiv4 : xs.val.length % 4 = 0)
    (hbounds : ∀ x ∈ xs.val, x.val < 4)
    (out0 : alloc.vec.Vec Std.U8) (i0 : Std.Usize)
    (hInv : i0.val ≤ xs.val.length ∧ i0.val % 4 = 0 ∧
      out0.val.map u8ToCore =
        (List.range (i0.val / 4)).map fun j =>
          tq2Enc fun t => (xs.val.map UScalar.val).getD (4 * j + t) 0) :
    quant_pack.pack_tq2_loop xs out0 i0 ⦃ o =>
      ∃ out : alloc.vec.Vec Std.U8, o = some out ∧
        out.val.map u8ToCore = packTq2 (xs.val.map UScalar.val) ⦄ := by
  unfold quant_pack.pack_tq2_loop
  apply loop.spec_decr_nat
    (measure := fun st => xs.val.length - st.2.val)
    (inv := fun st => st.2.val ≤ xs.val.length ∧ st.2.val % 4 = 0 ∧
      st.1.val.map u8ToCore =
        (List.range (st.2.val / 4)).map fun j =>
          tq2Enc fun t => (xs.val.map UScalar.val).getD (4 * j + t) 0)
  · intro ⟨out, i⟩ ⟨hi, hidiv, hout⟩
    dsimp only at hi hidiv hout
    unfold quant_pack.pack_tq2_loop.body
    by_cases hlt : i < Slice.len xs
    · have hlt0 : i.val < xs.val.length := by scalar_tac
      have hlt3 : i.val + 3 < xs.val.length := by omega
      have hlen_out : out.val.length = i.val / 4 := by
        have := congrArg List.length hout; simp at this; exact this
      have hpush_lt : out.val.length < Usize.max := by
        have := xs.length_ineq; omega
      simp only [hlt, ↓reduceIte]
      step as ⟨x0, hx0⟩
      step as ⟨i2, hi2⟩
      have hi2v : i2.val = i.val + 1 := by scalar_tac
      step as ⟨x1, hx1⟩
      step as ⟨i3, hi3⟩
      have hi3v : i3.val = i.val + 2 := by scalar_tac
      step as ⟨x2, hx2⟩
      step as ⟨i4, hi4⟩
      have hi4v : i4.val = i.val + 3 := by scalar_tac
      step as ⟨x3, hx3⟩
      have hx0_b := hbounds x0 (by rw [hx0]; exact List.getElem_mem hlt0)
      have hx1_b := hbounds x1 (by rw [hx1]; exact List.getElem_mem (by omega))
      have hx2_b := hbounds x2 (by rw [hx2]; exact List.getElem_mem (by omega))
      have hx3_b := hbounds x3 (by rw [hx3]; exact List.getElem_mem (by omega))
      have hn0 : ¬ x0 ≥ 4#u8 := by scalar_tac
      have hn1 : ¬ x1 ≥ 4#u8 := by scalar_tac
      have hn2 : ¬ x2 ≥ 4#u8 := by scalar_tac
      have hn3 : ¬ x3 ≥ 4#u8 := by scalar_tac
      simp only [hn0, hn1, hn2, hn3, ↓reduceIte]
      obtain ⟨byte, hbyte, hbytev⟩ := tq2_byte_refines x0 x1 x2 x3 hx0_b hx1_b hx2_b hx3_b
      rw [hbyte, bind_ok]
      step as ⟨out1, hout1⟩
      step as ⟨i6, hi6⟩
      refine ⟨by scalar_tac, by scalar_tac, ?_, by scalar_tac⟩
      rw [hout1, List.map_append, hout, List.map_singleton, hbytev]
      have hi6div : i6.val / 4 = i.val / 4 + 1 := by scalar_tac
      rw [hi6div, List.range_succ, List.map_append, List.map_singleton]
      congr 2
      have hg0 : (xs.val.map UScalar.val).getD (4 * (i.val / 4) + 0) 0 = x0.val := by
        have hidx : 4 * (i.val / 4) + 0 = i.val := by omega
        rw [hidx, List.getD_eq_getElem?_getD, List.getElem?_map,
          List.getElem?_eq_getElem hlt0, Option.map_some, Option.getD_some, hx0]
      have hg1 : (xs.val.map UScalar.val).getD (4 * (i.val / 4) + 1) 0 = x1.val := by
        have hidx : 4 * (i.val / 4) + 1 = i2.val := by omega
        rw [hidx, List.getD_eq_getElem?_getD, List.getElem?_map,
          List.getElem?_eq_getElem (by omega), Option.map_some, Option.getD_some, hx1]
      have hg2 : (xs.val.map UScalar.val).getD (4 * (i.val / 4) + 2) 0 = x2.val := by
        have hidx : 4 * (i.val / 4) + 2 = i3.val := by omega
        rw [hidx, List.getD_eq_getElem?_getD, List.getElem?_map,
          List.getElem?_eq_getElem (by omega), Option.map_some, Option.getD_some, hx2]
      have hg3 : (xs.val.map UScalar.val).getD (4 * (i.val / 4) + 3) 0 = x3.val := by
        have hidx : 4 * (i.val / 4) + 3 = i4.val := by omega
        rw [hidx, List.getD_eq_getElem?_getD, List.getElem?_map,
          List.getElem?_eq_getElem (by omega), Option.map_some, Option.getD_some, hx3]
      simp only [tq2Enc, hg0, hg1, hg2, hg3]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = xs.val.length := by scalar_tac
      refine ⟨out, rfl, ?_⟩
      rw [hout, heq]
      simp only [packTq2, packList, List.length_map]
  · exact hInv

theorem pack_tq2_refines_ok (xs : Slice Std.U8)
    (hdiv4 : xs.val.length % 4 = 0)
    (hbounds : ∀ x ∈ xs.val, x.val < 4) :
    ∃ out : alloc.vec.Vec Std.U8,
      quant_pack.pack_tq2 xs = ok (some out) ∧
      out.val.map u8ToCore = packTq2 (xs.val.map UScalar.val) := by
  have hspec : quant_pack.pack_tq2 xs ⦃ o =>
      ∃ out : alloc.vec.Vec Std.U8, o = some out ∧
        out.val.map u8ToCore = packTq2 (xs.val.map UScalar.val) ⦄ := by
    unfold quant_pack.pack_tq2
    step as ⟨rem, hrem⟩
    rw [ite_eq_right (by scalar_tac)]
    exact pack_tq2_loop_spec xs hdiv4 hbounds (alloc.vec.Vec.new Std.U8) 0#usize (by simp)
  obtain ⟨_, ho, out, rfl, hout⟩ := eq_ok_of_spec hspec
  exact ⟨out, ho, hout⟩

private theorem unpack_tq2_loop_spec (bs : Slice Std.U8)
    (hcap : 4 * bs.val.length ≤ Usize.max)
    (out0 : alloc.vec.Vec Std.U8) (i0 : Std.Usize)
    (hInv : i0.val ≤ bs.val.length ∧
      out0.val.map UScalar.val =
        (List.range (4 * i0.val)).map fun k =>
          field 2 ((bs.val.map u8ToCore).getD (k / 4) 0) (k % 4)) :
    quant_pack.unpack_tq2_loop bs out0 i0 ⦃ out =>
      out.val.map UScalar.val = unpackTq2 (bs.val.map u8ToCore) ⦄ := by
  unfold quant_pack.unpack_tq2_loop
  apply loop.spec_decr_nat
    (measure := fun st => bs.val.length - st.2.val)
    (inv := fun st => st.2.val ≤ bs.val.length ∧
      st.1.val.map UScalar.val =
        (List.range (4 * st.2.val)).map fun k =>
          field 2 ((bs.val.map u8ToCore).getD (k / 4) 0) (k % 4))
  · intro ⟨out, i⟩ ⟨hi, hout⟩
    dsimp only at hi hout
    unfold quant_pack.unpack_tq2_loop.body
    by_cases hlt : i < Slice.len bs
    · have hlt' : i.val < bs.val.length := by scalar_tac
      have hlen_out : out.val.length = 4 * i.val := by
        have := congrArg List.length hout; simp at this; exact this
      simp only [hlt, ↓reduceIte]
      step as ⟨b, hb⟩
      obtain ⟨f0, hf0, hf0v, _⟩ := field2_refines b 0#u8 (by decide)
      obtain ⟨f1, hf1, hf1v, _⟩ := field2_refines b 1#u8 (by decide)
      obtain ⟨f2, hf2, hf2v, _⟩ := field2_refines b 2#u8 (by decide)
      obtain ⟨f3, hf3, hf3v, _⟩ := field2_refines b 3#u8 (by decide)
      rw [hf0, bind_ok]
      have hpush1 : out.val.length < Usize.max := by omega
      step as ⟨out1, hout1⟩
      rw [hf1, bind_ok]
      have hpush2 : out1.val.length < Usize.max := by rw [hout1]; simp; omega
      step as ⟨out2, hout2⟩
      rw [hf2, bind_ok]
      have hpush3 : out2.val.length < Usize.max := by rw [hout2, hout1]; simp; omega
      step as ⟨out3, hout3⟩
      rw [hf3, bind_ok]
      have hpush4 : out3.val.length < Usize.max := by rw [hout3, hout2, hout1]; simp; omega
      step as ⟨out4, hout4⟩
      step as ⟨i6, hi6⟩
      refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      rw [hout4, hout3, hout2, hout1, List.map_append, List.map_append, List.map_append,
        List.map_append, hout, List.map_singleton, List.map_singleton, List.map_singleton,
        List.map_singleton]
      have h4i6 : 4 * i6.val = (((4 * i.val + 1) + 1) + 1) + 1 := by scalar_tac
      rw [h4i6, List.range_succ, List.range_succ, List.range_succ, List.range_succ,
        List.map_append, List.map_append, List.map_append, List.map_append,
        List.map_singleton, List.map_singleton, List.map_singleton, List.map_singleton]
      have hgetb : (bs.val.map u8ToCore).getD i.val 0 = u8ToCore b := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_map,
          List.getElem?_eq_getElem hlt', Option.map_some, Option.getD_some, hb]
      have hd0 : (4 * i.val) / 4 = i.val := by omega
      have hm0 : (4 * i.val) % 4 = 0 := by omega
      have hd1 : (4 * i.val + 1) / 4 = i.val := by omega
      have hm1 : (4 * i.val + 1) % 4 = 1 := by omega
      have hd2 : (4 * i.val + 1 + 1) / 4 = i.val := by omega
      have hm2 : (4 * i.val + 1 + 1) % 4 = 2 := by omega
      have hd3 : (4 * i.val + 1 + 1 + 1) / 4 = i.val := by omega
      have hm3 : (4 * i.val + 1 + 1 + 1) % 4 = 3 := by omega
      rw [hd0, hm0, hd1, hm1, hd2, hm2, hd3, hm3, hgetb, hf0v, hf1v, hf2v, hf3v]
      rfl
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = bs.val.length := by scalar_tac
      rw [hout, heq]
      simp only [unpackTq2, unpackList, List.length_map]
  · exact hInv

theorem unpack_tq2_refines_ok (bs : Slice Std.U8) (hcap : bs.val.length ≤ Usize.max / 4) :
    ∃ out : alloc.vec.Vec Std.U8,
      quant_pack.unpack_tq2 bs = ok (some out) ∧
      out.val.map UScalar.val = unpackTq2 (bs.val.map u8ToCore) := by
  have hspec : quant_pack.unpack_tq2 bs ⦃ o =>
      ∃ out : alloc.vec.Vec Std.U8, o = some out ∧
        out.val.map UScalar.val = unpackTq2 (bs.val.map u8ToCore) ⦄ := by
    unfold quant_pack.unpack_tq2
    step as ⟨lim, hlim⟩
    have hnotgt : ¬ Slice.len bs > lim := by
      have : lim.val = Usize.max / 4 := by rw [hlim, ← usize_rMax_eq]
      scalar_tac
    simp only [hnotgt, ↓reduceIte]
    have hloop := unpack_tq2_loop_spec bs (by omega) (alloc.vec.Vec.new Std.U8) 0#usize (by simp)
    apply WP.spec_bind hloop
    intro out hout
    simp only [WP.spec_ok]
    exact ⟨out, rfl, hout⟩
  obtain ⟨_, ho, out, rfl, hout⟩ := eq_ok_of_spec hspec
  exact ⟨out, ho, hout⟩

/-! ## TurboQuant format helpers & `bucketize` / `qjl_bit` / `qjl_sign` -/

theorem tq_use_qjl_refines (f : quant_pack.TqFmt) :
    quant_pack.tq_use_qjl f = ok (toExecFmt f).useQjl := by
  cases f <;> rfl

theorem tq_k_mse_bits_refines (f : quant_pack.TqFmt) :
    ∃ r : Std.U8, quant_pack.tq_k_mse_bits f = ok r ∧ r.val = (toExecFmt f).kMseBits := by
  cases f <;> exact ⟨_, rfl, rfl⟩

theorem tq_v_mse_bits_refines (f : quant_pack.TqFmt) :
    ∃ r : Std.U8, quant_pack.tq_v_mse_bits f = ok r ∧ r.val = (toExecFmt f).vMseBits := by
  cases f <;> exact ⟨_, rfl, rfl⟩

theorem tq_bytes_per_token_refines (f : quant_pack.TqFmt) (dim : Std.U64) :
    ∃ kp kq vp ns : Std.U64,
      quant_pack.tq_bytes_per_token f dim = ok (kp, kq, vp, ns) ∧
      (kp.val, kq.val, vp.val, ns.val) = bytesPerToken (toExecFmt f) dim.val := by
  have h42 : ¬ (4#u8 = 2#u8) := by decide
  have h32 : ¬ (3#u8 = 2#u8) := by decide
  have hspec : quant_pack.tq_bytes_per_token f dim ⦃ r =>
      (r.1.val, r.2.1.val, r.2.2.1.val, r.2.2.2.val) = bytesPerToken (toExecFmt f) dim.val ⦄ := by
    cases f <;>
    · simp only [quant_pack.tq_bytes_per_token, quant_pack.tq_k_mse_bits, quant_pack.tq_v_mse_bits,
        quant_pack.tq_use_qjl, bytesPerToken, toExecFmt, Fmt.kMseBits, Fmt.vMseBits, Fmt.useQjl,
        bind_ok, h42, h32, ↓reduceIte, Bool.false_eq_true]
      step*
  obtain ⟨⟨kp, kq, vp, ns⟩, h, hv⟩ := eq_ok_of_spec hspec
  exact ⟨kp, kq, vp, ns, h, hv⟩

theorem qjl_bit_refines (proj : Std.I64) :
    ∃ r : Std.U8, quant_pack.qjl_bit proj = ok r ∧ r.val = qjlBit proj.val := by
  have hspec : quant_pack.qjl_bit proj ⦃ r => r.val = qjlBit proj.val ⦄ := by
    unfold quant_pack.qjl_bit qjlBit
    by_cases h : proj ≥ 0#i64
    · simp only [h, ↓reduceIte, WP.spec_ok]
      rw [ite_eq_left (by scalar_tac)]; rfl
    · simp only [h, ↓reduceIte, WP.spec_ok]
      rw [ite_eq_right (by scalar_tac)]; rfl
  exact eq_ok_of_spec hspec

theorem qjl_sign_refines (bit : Std.U8) (hb : bit.val < 2) :
    ∃ r : Std.I8, quant_pack.qjl_sign bit = ok r ∧ r.val = qjlSign bit.val := by
  have hspec : quant_pack.qjl_sign bit ⦃ r => r.val = qjlSign bit.val ⦄ := by
    unfold quant_pack.qjl_sign qjlSign
    have hbit : (bit &&& 1#u8).val = bit.val := by
      rw [UScalar.val_and, show (1#u8).val = 2 ^ 1 - 1 by decide,
        Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hb]
    by_cases h0 : (bit &&& 1#u8) = 0#u8
    · simp only [lift, bind_ok, h0, ↓reduceIte, WP.spec_ok]
      have : bit.val = 0 := by rw [← hbit, h0]; rfl
      rw [this]; rfl
    · simp only [lift, bind_ok, h0, ↓reduceIte, WP.spec_ok]
      have : bit.val = 1 := by
        have : (bit &&& 1#u8).val ≠ 0 := by scalar_tac
        omega
      rw [this]; rfl
  exact eq_ok_of_spec hspec

private theorem bucketize_loop_spec (t : Slice Std.I64) (z : Std.I64)
    (cnt0 i0 : Std.Usize)
    (hInv : i0.val ≤ t.val.length ∧
      cnt0.val = bucketize ((t.val.take i0.val).map IScalar.val) z.val) :
    quant_pack.bucketize_loop t z cnt0 i0 ⦃ cnt =>
      cnt.val = bucketize (t.val.map IScalar.val) z.val ⦄ := by
  unfold quant_pack.bucketize_loop
  apply loop.spec_decr_nat
    (measure := fun st => t.val.length - st.2.val)
    (inv := fun st => st.2.val ≤ t.val.length ∧
      st.1.val = bucketize ((t.val.take st.2.val).map IScalar.val) z.val)
  · intro ⟨cnt, i⟩ ⟨hi, hcnt⟩
    dsimp only at hi hcnt
    unfold quant_pack.bucketize_loop.body
    by_cases hlt : i < Slice.len t
    · have hlt' : i.val < t.val.length := by scalar_tac
      have hcnt_le : cnt.val ≤ i.val := by
        rw [hcnt]; unfold bucketize
        have := List.length_filter_le (fun x => decide (x < z.val)) ((t.val.take i.val).map IScalar.val)
        simp only [List.length_map, List.length_take] at this
        omega
      have hcnt_lt : cnt.val < Usize.max := by have := t.length_ineq; omega
      simp only [hlt, ↓reduceIte]
      step as ⟨x, hx⟩
      by_cases hxz : x < z
      · simp only [hxz, ↓reduceIte]
        step as ⟨cnt1, hcnt1⟩
        step as ⟨i3, hi3⟩
        refine ⟨by scalar_tac, ?_, by scalar_tac⟩
        have hi3v : i3.val = i.val + 1 := by scalar_tac
        rw [hi3v, List.take_succ_eq_append_getElem hlt', List.map_append, List.map_singleton]
        unfold bucketize at hcnt ⊢
        rw [List.filter_append, List.length_append, ← hcnt, hcnt1, List.filter_cons,
          List.filter_nil, ← hx]
        have hltz : x.val < z.val := by scalar_tac
        simp [hltz]
      · simp only [hxz, ↓reduceIte, bind_ok]
        step as ⟨i3, hi3⟩
        refine ⟨by scalar_tac, ?_, by scalar_tac⟩
        have hi3v : i3.val = i.val + 1 := by scalar_tac
        rw [hi3v, List.take_succ_eq_append_getElem hlt', List.map_append, List.map_singleton]
        unfold bucketize at hcnt ⊢
        rw [List.filter_append, List.length_append, ← hcnt, List.filter_cons,
          List.filter_nil, ← hx]
        have hgez : ¬ x.val < z.val := by scalar_tac
        simp [hgez]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = t.val.length := by scalar_tac
      rw [hcnt, heq, List.take_length]
  · exact hInv

theorem bucketize_refines (t : Slice Std.I64) (z : Std.I64) :
    ∃ cnt : Std.Usize, quant_pack.bucketize t z = ok cnt ∧
      cnt.val = bucketize (t.val.map IScalar.val) z.val := by
  exact eq_ok_of_spec (bucketize_loop_spec t z 0#usize 0#usize (by simp [bucketize]))

/-! ## TurboQuant flush state machine (`V09-TQ-6`) -/

theorem tq_flush_init_refines :
    ∃ st : quant_pack.TqFlushState,
      quant_pack.tq_flush_init = ok st ∧ toExecFlush st = ⟨0, 0, 0, 0⟩ :=
  ⟨{ total := 0#u64, sink := 0#u64, tiles := 0#u64, tail := 0#u64 }, rfl, rfl⟩

theorem tq_append_zero_tile_none (S W : Std.U64) (s : quant_pack.TqFlushState) (t : Std.U64) :
    quant_pack.tq_append 0#u64 S W s t = ok none := rfl

theorem tq_append_refines_ok (C S W : Std.U64) (s : quant_pack.TqFlushState) (t : Std.U64)
    (hC : 0 < C.val)
    (htot : s.total.val + t.val ≤ Std.U64.max)
    (hsink : s.sink.val + t.val ≤ Std.U64.max)
    (htail : s.tail.val + t.val ≤ Std.U64.max)
    (htiles : s.tiles.val + (s.tail.val + t.val - W.val) / C.val ≤ Std.U64.max) :
    ∃ s' : quant_pack.TqFlushState,
      quant_pack.tq_append C S W s t = ok (some s') ∧
      toExecFlush s' = tqAppend C.val S.val W.val (toExecFlush s) t.val := by
  have hC0 : ¬ C = 0#u64 := by scalar_tac
  unfold quant_pack.tq_append
  simp only [hC0, ↓reduceIte]
  by_cases ht0 : t = 0#u64
  · refine ⟨s, by simp [ht0], ?_⟩
    unfold tqAppend
    have : t.val = 0 := by rw [ht0]; rfl
    simp [this]
  · simp only [ht0, ↓reduceIte]
    have htpos : t.val ≠ 0 := by scalar_tac
    obtain ⟨v, hv, hvv⟩ := add_u64_ok s.total t htot
    simp only [hv, bind_ok]
    have hsroom_spec : (if S > s.sink then S - s.sink else ok 0#u64)
        ⦃ sr => sr.val = S.val - s.sink.val ⦄ := by
      by_cases hgt : S > s.sink
      · simp only [hgt, ↓reduceIte]; step*
      · simp only [hgt, ↓reduceIte, WP.spec_ok]; scalar_tac
    obtain ⟨sroom, hsroom, hsroomv⟩ := eq_ok_of_spec hsroom_spec
    simp only [hsroom, bind_ok]
    have htake_spec : (if sroom < t then ok sroom else ok t)
        ⦃ tk => tk.val = min (S.val - s.sink.val) t.val ⦄ := by
      by_cases hlt : sroom < t
      · simp only [hlt, ↓reduceIte, WP.spec_ok]; scalar_tac
      · simp only [hlt, ↓reduceIte, WP.spec_ok]; scalar_tac
    obtain ⟨take, htake, htakev⟩ := eq_ok_of_spec htake_spec
    simp only [htake, bind_ok]
    obtain ⟨v1, hv1, hv1v⟩ := add_u64_ok s.sink take (by omega)
    simp only [hv1, bind_ok]
    have hrem_spec : (t - take) ⦃ rem => rem.val = t.val - min (S.val - s.sink.val) t.val ⦄ := by
      step*
    obtain ⟨rem, hrem, hremv⟩ := eq_ok_of_spec hrem_spec
    simp only [hrem, bind_ok]
    by_cases hrem0 : rem = 0#u64
    · simp only [hrem0, ↓reduceIte]
      have hrem0' : t.val - min (S.val - s.sink.val) t.val = 0 := by
        rw [← hremv, hrem0]; rfl
      refine ⟨{ s with total := v, sink := v1 }, rfl, ?_⟩
      unfold tqAppend toExecFlush
      simp only [htpos, ↓reduceIte, hrem0', hvv, hv1v, htakev]
    · simp only [hrem0, ↓reduceIte]
      have hrem_nz : t.val - min (S.val - s.sink.val) t.val ≠ 0 := by scalar_tac
      obtain ⟨v2, hv2, hv2v⟩ := add_u64_ok s.tail rem (by omega)
      simp only [hv2, bind_ok]
      have hex_spec : (if v2 > W then v2 - W else ok 0#u64)
          ⦃ ex => ex.val = v2.val - W.val ⦄ := by
        by_cases hgt : v2 > W
        · simp only [hgt, ↓reduceIte]; step*
        · simp only [hgt, ↓reduceIte, WP.spec_ok]; scalar_tac
      obtain ⟨ex, hex, hexv⟩ := eq_ok_of_spec hex_spec
      simp only [hex, bind_ok]
      have hdiv_spec : (ex / C) ⦃ q => q.val = (v2.val - W.val) / C.val ⦄ := by
        step*
      obtain ⟨n_new, hnnew, hnnewv⟩ := eq_ok_of_spec hdiv_spec
      simp only [hnnew, bind_ok]
      have hdiv_mono : (v2.val - W.val) / C.val ≤ (s.tail.val + t.val - W.val) / C.val := by
        apply Nat.div_le_div_right; omega
      obtain ⟨v3, hv3, hv3v⟩ := add_u64_ok s.tiles n_new (by omega)
      simp only [hv3, bind_ok]
      have hfl_le : n_new.val * C.val ≤ v2.val := by
        rw [hnnewv]
        exact le_trans (Nat.div_mul_le_self _ _) (by omega)
      have hfl_spec : (n_new * C) ⦃ fl => fl.val = ((v2.val - W.val) / C.val) * C.val ⦄ := by
        step*
      obtain ⟨fl, hfl, hflv⟩ := eq_ok_of_spec hfl_spec
      simp only [hfl, bind_ok]
      have htn_spec : (v2 - fl) ⦃ tn => tn.val = v2.val - ((v2.val - W.val) / C.val) * C.val ⦄ := by
        step*
      obtain ⟨tn, htn, htnv⟩ := eq_ok_of_spec htn_spec
      simp only [htn, bind_ok]
      refine ⟨{ total := v, sink := v1, tiles := v3, tail := tn }, rfl, ?_⟩
      unfold tqAppend toExecFlush
      simp only [htpos, ↓reduceIte, hrem_nz, flushWhile_eq C.val W.val hC,
        hvv, hv1v, htakev, hv3v, hnnewv, htnv, hv2v, hremv]

theorem tq_tile_span_refines_ok (C i : Std.U64) (hC : 0 < C.val)
    (hmax : (i.val + 1) * C.val ≤ Std.U64.max) :
    ∃ s e : Std.U64,
      quant_pack.tq_tile_span C i = ok (some (s, e)) ∧
      (s.val, e.val) = tileSpan C.val i.val := by
  have hC0 : ¬ C = 0#u64 := by scalar_tac
  have hiC : i.val * C.val ≤ Std.U64.max :=
    le_trans (Nat.mul_le_mul_right _ (Nat.le_succ _)) hmax
  have hi1 : i.val + 1 ≤ Std.U64.max := le_trans (Nat.le_mul_of_pos_right _ hC) hmax
  obtain ⟨s, hs, hsv⟩ := mul_u64_ok i C hiC
  obtain ⟨ni, hni, hniv⟩ := add_u64_ok i 1#u64 (by simpa using hi1)
  have hniv' : ni.val = i.val + 1 := by simpa using hniv
  obtain ⟨e, he, hev⟩ := mul_u64_ok ni C (by rw [hniv']; exact hmax)
  refine ⟨s, e, ?_, ?_⟩
  · simp only [quant_pack.tq_tile_span, hC0, ↓reduceIte, hs, hni, he, bind_ok]
  · simp only [tileSpan, hsv, hev, hniv']

/-! ## TurboQuant middle-tile causal mask skip (`V09-TQ-7`) -/

private theorem tq_list_max_loop_spec (xs : Slice Std.U64) (m0 : Std.U64) (i0 : Std.Usize)
    (hInv : i0.val ≤ xs.val.length ∧
      m0.val = ((xs.val.take i0.val).map UScalar.val).foldl max 0) :
    quant_pack.tq_list_max_loop xs m0 i0 ⦃ m =>
      m.val = listMax (xs.val.map UScalar.val) ⦄ := by
  unfold quant_pack.tq_list_max_loop
  apply loop.spec_decr_nat
    (measure := fun st => xs.val.length - st.2.val)
    (inv := fun st => st.2.val ≤ xs.val.length ∧
      st.1.val = ((xs.val.take st.2.val).map UScalar.val).foldl max 0)
  · intro ⟨m, i⟩ ⟨hi, hm⟩
    dsimp only at hi hm
    unfold quant_pack.tq_list_max_loop.body
    by_cases hlt : i < Slice.len xs
    · have hlt' : i.val < xs.val.length := by scalar_tac
      simp only [hlt, ↓reduceIte]
      step as ⟨x, hx⟩
      by_cases hgt : x > m
      · simp only [hgt, ↓reduceIte, bind_ok]
        step as ⟨i3, hi3⟩
        refine ⟨by scalar_tac, ?_, by scalar_tac⟩
        have hi3v : i3.val = i.val + 1 := by scalar_tac
        rw [hi3v, List.take_succ_eq_append_getElem hlt', List.map_append, List.map_singleton,
          List.foldl_append, List.foldl_cons, List.foldl_nil, ← hm, ← hx]
        scalar_tac
      · simp only [hgt, ↓reduceIte, bind_ok]
        step as ⟨i3, hi3⟩
        refine ⟨by scalar_tac, ?_, by scalar_tac⟩
        have hi3v : i3.val = i.val + 1 := by scalar_tac
        rw [hi3v, List.take_succ_eq_append_getElem hlt', List.map_append, List.map_singleton,
          List.foldl_append, List.foldl_cons, List.foldl_nil, ← hm, ← hx]
        scalar_tac
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = xs.val.length := by scalar_tac
      rw [hm, heq, List.take_length]; rfl
  · exact hInv

theorem tq_list_max_refines (xs : Slice Std.U64) :
    ∃ m : Std.U64, quant_pack.tq_list_max xs = ok m ∧
      m.val = listMax (xs.val.map UScalar.val) :=
  eq_ok_of_spec (tq_list_max_loop_spec xs 0#u64 0#usize (by simp))

private theorem tq_list_min_loop_spec (xs : Slice Std.U64)
    (m0 : Std.U64) (i0 : Std.Usize)
    (hInv : 1 ≤ i0.val ∧ i0.val ≤ xs.val.length ∧
      m0.val = ((xs.val.take i0.val).map UScalar.val).foldl min ((xs.val.map UScalar.val).headD 0)) :
    quant_pack.tq_list_min_loop xs m0 i0 ⦃ m =>
      m.val = listMin (xs.val.map UScalar.val) ⦄ := by
  unfold quant_pack.tq_list_min_loop
  apply loop.spec_decr_nat
    (measure := fun st => xs.val.length - st.2.val)
    (inv := fun st => 1 ≤ st.2.val ∧ st.2.val ≤ xs.val.length ∧
      st.1.val = ((xs.val.take st.2.val).map UScalar.val).foldl min ((xs.val.map UScalar.val).headD 0))
  · intro ⟨m, i⟩ ⟨h1, hi, hm⟩
    dsimp only at h1 hi hm
    unfold quant_pack.tq_list_min_loop.body
    by_cases hlt : i < Slice.len xs
    · have hlt' : i.val < xs.val.length := by scalar_tac
      simp only [hlt, ↓reduceIte]
      step as ⟨x, hx⟩
      by_cases hltm : x < m
      · simp only [hltm, ↓reduceIte, bind_ok]
        step as ⟨i3, hi3⟩
        refine ⟨by scalar_tac, by scalar_tac, ?_, by scalar_tac⟩
        have hi3v : i3.val = i.val + 1 := by scalar_tac
        rw [hi3v, List.take_succ_eq_append_getElem hlt', List.map_append, List.map_singleton,
          List.foldl_append, List.foldl_cons, List.foldl_nil, ← hm, ← hx]
        scalar_tac
      · simp only [hltm, ↓reduceIte, bind_ok]
        step as ⟨i3, hi3⟩
        refine ⟨by scalar_tac, by scalar_tac, ?_, by scalar_tac⟩
        have hi3v : i3.val = i.val + 1 := by scalar_tac
        rw [hi3v, List.take_succ_eq_append_getElem hlt', List.map_append, List.map_singleton,
          List.foldl_append, List.foldl_cons, List.foldl_nil, ← hm, ← hx]
        scalar_tac
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = xs.val.length := by scalar_tac
      rw [hm, heq, List.take_length]; rfl
  · exact hInv

theorem tq_list_min_refines (xs : Slice Std.U64) :
    ∃ m : Std.U64, quant_pack.tq_list_min xs = ok m ∧
      m.val = listMin (xs.val.map UScalar.val) := by
  have hspec : quant_pack.tq_list_min xs ⦃ m => m.val = listMin (xs.val.map UScalar.val) ⦄ := by
    unfold quant_pack.tq_list_min
    step as ⟨b, hb⟩
    by_cases hemp : xs.val = []
    · have hbt : b = true := by simp [hb, hemp]
      simp only [hbt, ↓reduceIte, WP.spec_ok, hemp, listMin, List.map_nil, List.headD_nil,
        List.foldl_nil]; rfl
    · have hbf : b = false := by
        have hlen : xs.val.length ≠ 0 := by intro h; exact hemp (List.length_eq_zero_iff.mp h)
        have : ¬ (b = true) := by simp [hb, hlen]
        cases b <;> simp_all
      simp only [hbf, Bool.false_eq_true, ↓reduceIte]
      have hpos : 0 < xs.val.length := Nat.pos_of_ne_zero (fun h => hemp (List.length_eq_zero_iff.mp h))
      step as ⟨m0, hm0⟩
      apply tq_list_min_loop_spec xs m0 1#usize
      refine ⟨by decide, by scalar_tac, ?_⟩
      cases hxs : xs.val with
      | nil => exact absurd hxs hemp
      | cons a l =>
        rw [hm0]
        simp [hxs]
  exact eq_ok_of_spec hspec

theorem tq_tile_needs_causal_refines (causal : Bool) (q_pos tile_pos : Slice Std.U64) :
    quant_pack.tq_tile_needs_causal causal q_pos tile_pos =
      ok (tileNeedsCausal causal (q_pos.val.map UScalar.val) (tile_pos.val.map UScalar.val)) := by
  unfold quant_pack.tq_tile_needs_causal tileNeedsCausal
  cases causal
  · simp
  · simp only [↓reduceIte, Bool.true_and, List.length_map]
    by_cases hgt : Slice.len q_pos > 1#usize
    · have hgt' : 1 < q_pos.val.length := by scalar_tac
      simp only [hgt, hgt', decide_true, Bool.true_and, ↓reduceIte]
      obtain ⟨qmin, hqmin, hqminv⟩ := tq_list_min_refines q_pos
      obtain ⟨tmax, htmax, htmaxv⟩ := tq_list_max_refines tile_pos
      simp only [hqmin, htmax, bind_ok, ok.injEq]
      rw [← hqminv, ← htmaxv]
      exact decide_eq_decide.mpr (by constructor <;> (intro h; scalar_tac))
    · have hle' : ¬ 1 < q_pos.val.length := by scalar_tac
      simp [hgt, hle']

theorem tq_tile_visible_refines (causal : Bool) (q_pos tile_pos : Slice Std.U64) (q p : Std.U64) :
    quant_pack.tq_tile_visible causal q_pos tile_pos q p =
      ok (tileVisible causal (q_pos.val.map UScalar.val) (tile_pos.val.map UScalar.val) q.val p.val) := by
  unfold quant_pack.tq_tile_visible tileVisible
  rw [tq_tile_needs_causal_refines, bind_ok]
  cases tileNeedsCausal causal (q_pos.val.map UScalar.val) (tile_pos.val.map UScalar.val)
  · simp
  · simp only [↓reduceIte, ok.injEq]
    exact decide_eq_decide.mpr (by constructor <;> (intro h; scalar_tac))

end Lux.Refine.QuantPack

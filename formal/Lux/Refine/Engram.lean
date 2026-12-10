import Lux.Exec.Engram.Hash
import Lux.Exec.Engram.Winnow
import Lux.Exec.Engram.Tokens
import Lux.Exec.Engram.Index
import Lux.Rust.LuxVerifiedCore

/-!
# `Lux.Refine.Engram`: Rust `lux_verified_core::engram_core` refines `Lux.Exec.Engram.*`

Proves that the Aeneas-extracted Rust Byte-Engram core functions (`mersenne_mul_mod`,
`mersenne_pow`, `hash_step`, `poly_hash_utf8`, `rolling_slide`, `prefix_hashes_utf8`,
`rolling_get`, `fp40`, `pack_entry_fp`, `pack_entry`, `unpack_entry`, `argmin_right`,
`winnow_indices`, `winnow`, ASCII character classifiers, `df_cap`, `is_pruned`) return
`Result.ok` matching `Lux.Exec.Engram.{Hash, Winnow, Tokens, Index}`, including the `bid < 2^24`
guard (`DivId.sealBidRange`).
-/

open Aeneas Aeneas.Std Result
open Lux.Rust

namespace Lux.Refine.Engram

open Lux.Contract.Divergence (fixed)
open Lux.Exec.Engram.Hash (P BASE step polyHashN slide prefixAux prefixHashes rollingGet
  fp40 packRaw pack packEntry unpack P_eq P_pos fp40_lt packRaw_toNat unpack_toNat unpack_pack
  prefixAux_getD)
open Lux.Exec.Engram.Winnow (argminR pick winnowIdx winnow argminR_mem)
open Lux.Exec.Engram.Tokens (isDigit isUpper isLowerAlpha isWord isSpTab)
open Lux.Exec.Engram.Index (dfCap)

/-! ## Conversion helpers -/

theorem eq_ok_of_spec {α : Type} {x : Result α} {P : α → Prop} (h : x ⦃ r => P r ⦄) :
    ∃ r, x = ok r ∧ P r := by
  cases x <;> simp_all

def u64ToCore (v : Std.U64) : UInt64 := v.val.toUInt64

theorem u64ToCore_toNat (v : Std.U64) : (u64ToCore v).toNat = v.val :=
  Lux.Exec.Descriptor.toNat_toUInt64 (by have := v.hBounds; scalar_tac)

def u8ToCore (b : Std.U8) : UInt8 := b.val.toUInt8

theorem u8ToCore_toNat (b : Std.U8) : (u8ToCore b).toNat = b.val := by
  unfold u8ToCore
  simp only [Nat.toUInt8, UInt8.toNat_ofNat']
  have := b.hBounds
  exact Nat.mod_eq_of_lt (by scalar_tac)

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

/-! ## Constants -/

theorem mersenne61_ok : ∃ p : Std.U64, engram_core.MERSENNE_61 = ok p ∧ p.val = P := by
  have hs : engram_core.MERSENNE_61 ⦃ p => p.val = P ⦄ := by
    unfold engram_core.MERSENNE_61 P
    step*
  exact eq_ok_of_spec hs

theorem default_hash_base_eq : engram_core.DEFAULT_HASH_BASE.val = BASE := by
  simp [engram_core.DEFAULT_HASH_BASE, BASE]

theorem fp40_mask_ok : ∃ m : Std.U64, engram_core.FP40_MASK = ok m ∧ m.val = 2 ^ 40 - 1 := by
  have hs : engram_core.FP40_MASK ⦃ m => m.val = 2 ^ 40 - 1 ⦄ := by
    unfold engram_core.FP40_MASK
    step*
  exact eq_ok_of_spec hs

theorem fp40_limit_ok : ∃ l : Std.U64, engram_core.FP40_LIMIT = ok l ∧ l.val = 2 ^ 40 := by
  have hs : engram_core.FP40_LIMIT ⦃ l => l.val = 2 ^ 40 ⦄ := by
    unfold engram_core.FP40_LIMIT
    step*
  exact eq_ok_of_spec hs

theorem bid24_mask_ok : ∃ m : Std.U64, engram_core.BID24_MASK = ok m ∧ m.val = 2 ^ 24 - 1 := by
  have hs : engram_core.BID24_MASK ⦃ m => m.val = 2 ^ 24 - 1 ⦄ := by
    unfold engram_core.BID24_MASK
    step*
  exact eq_ok_of_spec hs

theorem bid24_limit_ok : ∃ l : Std.U64, engram_core.BID24_LIMIT = ok l ∧ l.val = 2 ^ 24 := by
  have hs : engram_core.BID24_LIMIT ⦃ l => l.val = 2 ^ 24 ⦄ := by
    unfold engram_core.BID24_LIMIT
    step*
  exact eq_ok_of_spec hs

/-! ## Mersenne arithmetic & polynomial / rolling hashes (`BE-HASH-1`, `BE-HASH-2`) -/

theorem mersenne_mul_mod_refines (a b : Std.U64) :
    ∃ r : Std.U64, engram_core.mersenne_mul_mod a b = ok r ∧
      r.val = a.val * b.val % P := by
  obtain ⟨m61, hm61, hm61v⟩ := mersenne61_ok
  have hspec : engram_core.mersenne_mul_mod a b ⦃ r => r.val = a.val * b.val % P ⦄ := by
    unfold engram_core.mersenne_mul_mod
    simp only [hm61, bind_ok]
    step as ⟨p, hp⟩
    step as ⟨a128, ha128⟩
    step as ⟨b128, hb128⟩
    have hpv : p.val = P := by
      rw [hp, ucast_val m61 (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac), hm61v]
    have ha128v : a128.val = a.val := by
      rw [ha128, ucast_val a (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac)]
    have hb128v : b128.val = b.val := by
      rw [hb128, ucast_val b (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac)]
    have hmul_le : a128.val * b128.val ≤ U128.max := by
      rw [ha128v, hb128v]
      have ha_le : a.val ≤ 2 ^ 64 - 1 := by scalar_tac
      have hb_le : b.val ≤ 2 ^ 64 - 1 := by scalar_tac
      have h1 : a.val * b.val ≤ (2 ^ 64 - 1) * (2 ^ 64 - 1) := Nat.mul_le_mul ha_le hb_le
      have h2 : (2 ^ 64 - 1) * (2 ^ 64 - 1) ≤ U128.max := by simp [U128.max_eq]
      exact le_trans h1 h2
    step as ⟨prod, hprod⟩
    have hp_nz : p.val ≠ 0 := by rw [hpv, P_eq]; omega
    step as ⟨rem, hrem⟩
    have hremv : rem.val = a.val * b.val % P := by rw [hrem, hprod, ha128v, hb128v, hpv]
    have hrem_le : rem.val ≤ UScalar.max .U64 := by
      rw [hremv]
      have : a.val * b.val % P < P := Nat.mod_lt _ P_pos
      simp only [UScalar.max, UScalarTy.numBits, P_eq] at this ⊢; omega
    simp only [ucast_val rem hrem_le, hremv]
  exact eq_ok_of_spec hspec

private theorem mersenne_pow_loop_spec (res0 b0 e0 : Std.U64) (hres0 : res0.val < P) :
    engram_core.mersenne_pow_loop res0 b0 e0 ⦃ r =>
      r.val = res0.val * b0.val ^ e0.val % P ⦄ := by
  unfold engram_core.mersenne_pow_loop
  apply loop.spec_decr_nat
    (measure := fun st => st.2.2.val)
    (inv := fun st => st.1.val < P ∧
      st.1.val * st.2.1.val ^ st.2.2.val % P = res0.val * b0.val ^ e0.val % P)
  · intro ⟨res, b, e⟩ ⟨hres_lt, hinv⟩
    dsimp only at hres_lt hinv
    unfold engram_core.mersenne_pow_loop.body
    by_cases hgt : e > 0#u64
    · simp only [hgt, ↓reduceIte]
      step as ⟨bit, hbit, _⟩
      have hbitv : bit.val = e.val % 2 := by
        rw [hbit, UScalar.val_and, show (1#u64).val = 2 ^ 1 - 1 by decide,
          Nat.and_two_pow_sub_one_eq_mod]
      by_cases hb1 : bit = 1#u64
      · simp only [hb1, ↓reduceIte]
        have he1 : e.val % 2 = 1 := by rw [← hbitv, hb1]; rfl
        have he_pos : 0 < e.val := by scalar_tac
        obtain ⟨res1, hres1, hres1v⟩ := mersenne_mul_mod_refines res b
        obtain ⟨b1, hb1', hb1v⟩ := mersenne_mul_mod_refines b b
        simp only [hres1, hb1', bind_ok]
        step as ⟨e1, he1', _⟩
        have he1v : e1.val = e.val / 2 := by rw [he1', Nat.shiftRight_eq_div_pow]
        have hdecomp : e.val = 2 * e1.val + 1 := by omega
        refine ⟨by rw [hres1v]; exact Nat.mod_lt _ P_pos, ?_, by omega⟩
        rw [hres1v, hb1v, ← hinv, hdecomp]
        have hpow : (b.val * b.val % P) ^ e1.val % P = (b.val * b.val) ^ e1.val % P :=
          (Nat.pow_mod (b.val * b.val) e1.val P).symm
        calc (res.val * b.val % P) * (b.val * b.val % P) ^ e1.val % P
            = ((res.val * b.val % P) % P * ((b.val * b.val % P) ^ e1.val % P)) % P := by
                rw [Nat.mul_mod]
          _ = (res.val * b.val % P * ((b.val * b.val) ^ e1.val % P)) % P := by
                rw [Nat.mod_mod, hpow]
          _ = (res.val * b.val * (b.val * b.val) ^ e1.val) % P := by
                rw [← Nat.mul_mod]
          _ = res.val * b.val ^ (2 * e1.val + 1) % P := by
                congr 1
                rw [Nat.pow_succ, ← Nat.pow_two, ← Nat.pow_mul, Nat.mul_comm 2 e1.val]
                ring
      · simp only [hb1, ↓reduceIte, bind_ok]
        have he0' : e.val % 2 = 0 := by
          have : bit.val ≠ 1 := by scalar_tac
          omega
        have he_pos : 0 < e.val := by scalar_tac
        obtain ⟨b1, hb1', hb1v⟩ := mersenne_mul_mod_refines b b
        simp only [hb1', bind_ok]
        step as ⟨e1, he1', _⟩
        have he1v : e1.val = e.val / 2 := by rw [he1', Nat.shiftRight_eq_div_pow]
        have hdecomp : e.val = 2 * e1.val := by omega
        refine ⟨hres_lt, ?_, by omega⟩
        rw [hb1v, ← hinv, hdecomp]
        have hpow : (b.val * b.val % P) ^ e1.val % P = (b.val * b.val) ^ e1.val % P :=
          (Nat.pow_mod (b.val * b.val) e1.val P).symm
        calc res.val * (b.val * b.val % P) ^ e1.val % P
            = (res.val % P * ((b.val * b.val % P) ^ e1.val % P)) % P := by rw [Nat.mul_mod]
          _ = (res.val % P * ((b.val * b.val) ^ e1.val % P)) % P := by rw [hpow]
          _ = (res.val * (b.val * b.val) ^ e1.val) % P := by rw [← Nat.mul_mod]
          _ = res.val * b.val ^ (2 * e1.val) % P := by
                congr 1
                rw [← Nat.pow_two, ← Nat.pow_mul]
    · simp only [hgt, ↓reduceIte, WP.spec_ok]
      have he0' : e.val = 0 := by scalar_tac
      rw [he0', Nat.pow_zero, Nat.mul_one, Nat.mod_eq_of_lt hres_lt] at hinv
      exact hinv
  · exact ⟨hres0, rfl⟩

theorem mersenne_pow_refines (base exp : Std.U64) :
    ∃ r : Std.U64, engram_core.mersenne_pow base exp = ok r ∧
      r.val = base.val ^ exp.val % P := by
  obtain ⟨m61, hm61, hm61v⟩ := mersenne61_ok
  have hspec : engram_core.mersenne_pow base exp ⦃ r => r.val = base.val ^ exp.val % P ⦄ := by
    unfold engram_core.mersenne_pow
    simp only [hm61, bind_ok]
    have hm_nz : m61.val ≠ 0 := by rw [hm61v, P_eq]; omega
    step as ⟨b, hb⟩
    have hloop := mersenne_pow_loop_spec 1#u64 b exp (by rw [P_eq]; decide)
    apply WP.spec_mono hloop
    intro r hr
    rw [hr, hb, hm61v]
    simp only [UScalar.ofNatCore_val_eq, Nat.one_mul]
    exact (Nat.pow_mod base.val exp.val P).symm
  exact eq_ok_of_spec hspec

theorem hash_step_refines (acc : Std.U64) (b : Std.U8) :
    ∃ r : Std.U64, engram_core.hash_step acc b = ok r ∧
      r.val = step acc.val (u8ToCore b) := by
  obtain ⟨m61, hm61, hm61v⟩ := mersenne61_ok
  have hspec : engram_core.hash_step acc b ⦃ r => r.val = step acc.val (u8ToCore b) ⦄ := by
    unfold engram_core.hash_step
    simp only [hm61, bind_ok]
    step as ⟨p, hp⟩
    have hm_nz : m61.val ≠ 0 := by rw [hm61v, P_eq]; omega
    step as ⟨i1, hi1⟩
    step as ⟨a, ha⟩
    step as ⟨i2, hi2⟩
    have hpv : p.val = P := by
      rw [hp, ucast_val m61 (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac), hm61v]
    have hav : a.val = acc.val % P := by
      rw [ha, ucast_val i1 (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac), hi1, hm61v]
    have hi2v : i2.val = BASE := by
      rw [hi2, ucast_val engram_core.DEFAULT_HASH_BASE
        (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac), default_hash_base_eq]
    have ha_lt : a.val < P := by rw [hav]; exact Nat.mod_lt _ P_pos
    have hmul_le : a.val * i2.val ≤ U128.max := by
      rw [hi2v]
      have h1 : a.val * BASE ≤ P * BASE := Nat.mul_le_mul_right BASE (Nat.le_of_lt ha_lt)
      have h2 : P * BASE ≤ U128.max := by simp [P_eq, BASE, U128.max_eq]
      exact le_trans h1 h2
    step as ⟨prod, hprod⟩
    step as ⟨i3, hi3⟩
    have hi3v : i3.val = b.val := by
      rw [hi3, ucast_val b (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac)]
    have hi3_le : i3.val + 1 ≤ U128.max := by
      rw [hi3v]; have := b.hBounds; simp [U128.max_eq]; scalar_tac
    step as ⟨i4, hi4⟩
    have hsum_le : prod.val + i4.val ≤ U128.max := by
      rw [hprod, hi4, hi2v, hi3v]
      have h1 : a.val * BASE ≤ P * BASE := Nat.mul_le_mul_right BASE (Nat.le_of_lt ha_lt)
      have hb_le : b.val ≤ 255 := by scalar_tac
      have h2 : P * BASE + (255 + 1) ≤ U128.max := by simp [P_eq, BASE, U128.max_eq]
      omega
    step as ⟨sum, hsum⟩
    have hp_nz : p.val ≠ 0 := by rw [hpv, P_eq]; omega
    step as ⟨rem, hrem⟩
    have hremv : rem.val = ((acc.val % P) * BASE + (b.val + 1)) % P := by
      rw [hrem, hsum, hprod, hi4, hav, hi2v, hi3v, hpv]
    have hrem_le : rem.val ≤ UScalar.max .U64 := by
      rw [hremv]
      have : ((acc.val % P) * BASE + (b.val + 1)) % P < P := Nat.mod_lt _ P_pos
      simp only [UScalar.max, UScalarTy.numBits, P_eq] at this ⊢; omega
    simp only [ucast_val rem hrem_le, hremv]
    unfold step
    rw [u8ToCore_toNat, Nat.add_mod, Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, ← Nat.add_mod]
  exact eq_ok_of_spec hspec

private theorem poly_hash_loop_spec (data : Slice Std.U8) (acc0 : Std.U64) (i0 : Std.Usize)
    (hInv : i0.val ≤ data.val.length ∧
      acc0.val = ((data.val.take i0.val).map u8ToCore).foldl step 0) :
    engram_core.poly_hash_utf8_loop data acc0 i0 ⦃ r =>
      r.val = polyHashN (data.val.map u8ToCore) ⦄ := by
  unfold engram_core.poly_hash_utf8_loop
  apply loop.spec_decr_nat
    (measure := fun st => data.val.length - st.2.val)
    (inv := fun st => st.2.val ≤ data.val.length ∧
      st.1.val = ((data.val.take st.2.val).map u8ToCore).foldl step 0)
  · intro ⟨acc, i⟩ ⟨hi, hacc⟩
    dsimp only at hi hacc
    unfold engram_core.poly_hash_utf8_loop.body
    by_cases hlt : i < Slice.len data
    · have hlt' : i.val < data.val.length := by scalar_tac
      simp only [hlt, ↓reduceIte]
      step as ⟨b, hb⟩
      obtain ⟨acc1, hacc1, hacc1v⟩ := hash_step_refines acc b
      rw [hacc1, bind_ok]
      step as ⟨i3, hi3⟩
      refine ⟨by scalar_tac, ?_, by scalar_tac⟩
      have hi3v : i3.val = i.val + 1 := by scalar_tac
      rw [hi3v, List.take_succ_eq_append_getElem hlt', List.map_append, List.map_singleton,
        List.foldl_append, List.foldl_cons, List.foldl_nil, ← hacc, hacc1v, hb]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = data.val.length := by scalar_tac
      rw [hacc, heq, List.take_length]; rfl
  · exact hInv

theorem poly_hash_utf8_refines (data : Slice Std.U8) :
    ∃ r : Std.U64, engram_core.poly_hash_utf8 data = ok r ∧
      r.val = polyHashN (data.val.map u8ToCore) :=
  eq_ok_of_spec (poly_hash_loop_spec data 0#u64 0#usize (by simp))

theorem rolling_slide_refines (bp h : Std.U64) (out_b in_b : Std.U8) :
    ∃ r : Std.U64, engram_core.rolling_slide bp h out_b in_b = ok r ∧
      r.val = slide (bp.val % P) (h.val % P) (u8ToCore out_b) (u8ToCore in_b) := by
  obtain ⟨m61, hm61, hm61v⟩ := mersenne61_ok
  have hspec : engram_core.rolling_slide bp h out_b in_b ⦃ r =>
      r.val = slide (bp.val % P) (h.val % P) (u8ToCore out_b) (u8ToCore in_b) ⦄ := by
    unfold engram_core.rolling_slide
    simp only [hm61, bind_ok]
    have hm_nz : m61.val ≠ 0 := by rw [hm61v, P_eq]; omega
    step as ⟨p, hp⟩
    step as ⟨i1, hi1⟩
    step as ⟨bp_mod, hbpm⟩
    step as ⟨i2, hi2⟩
    have hpv : p.val = P := by
      rw [hp, ucast_val m61 (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac), hm61v]
    have hbpmv : bp_mod.val = bp.val % P := by
      rw [hbpm, ucast_val i1 (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac), hi1, hm61v]
    have hi2v : i2.val = out_b.val := by
      rw [hi2, ucast_val out_b (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac)]
    have hi2_le : i2.val + 1 ≤ U128.max := by
      rw [hi2v]; have := out_b.hBounds; simp [U128.max_eq]; scalar_tac
    step as ⟨i3, hi3⟩
    have hi3v : i3.val = out_b.val + 1 := by rw [hi3, hi2v]
    have hmul_le : i3.val * bp_mod.val ≤ U128.max := by
      rw [hi3v, hbpmv]
      have h1 : bp.val % P < P := Nat.mod_lt _ P_pos
      have hb_le : out_b.val ≤ 255 := by scalar_tac
      have h2 : (out_b.val + 1) * (bp.val % P) ≤ 256 * P :=
        Nat.mul_le_mul (by omega) (Nat.le_of_lt h1)
      have h3 : 256 * P ≤ U128.max := by simp [P_eq, U128.max_eq]
      exact le_trans h2 h3
    step as ⟨i4, hi4⟩
    have hp_nz : p.val ≠ 0 := by rw [hpv, P_eq]; omega
    step as ⟨i5, hi5⟩
    have hi5v : i5.val = (out_b.val + 1) * (bp.val % P) % P := by
      rw [hi5, hi4, hi3v, hbpmv, hpv]
    have hi5_lt : i5.val < P := by rw [hi5v]; exact Nat.mod_lt _ P_pos
    step as ⟨t, ht⟩
    have htv : t.val = (out_b.val + 1) * (bp.val % P) % P := by
      rw [ht, ucast_val i5 (by
        simp only [UScalar.max, UScalarTy.numBits, P_eq] at hi5_lt ⊢; omega), hi5v]
    step as ⟨h_mod, hhm⟩
    step as ⟨i6, hi6⟩
    have hsub_le : t.val ≤ m61.val := by rw [hm61v, htv]; exact Nat.le_of_lt (Nat.mod_lt _ P_pos)
    step as ⟨i7, hi7⟩
    step as ⟨i8, hi8⟩
    have hi6v : i6.val = h.val % P := by
      rw [hi6, ucast_val h_mod (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac), hhm, hm61v]
    have hi8v : i8.val = P - (out_b.val + 1) * (bp.val % P) % P := by
      rw [hi8, ucast_val i7 (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac), hi7, hm61v, htv]
    have hadd_le : i6.val + i8.val ≤ U128.max := by
      rw [hi6v, hi8v]
      have : h.val % P < P := Nat.mod_lt _ P_pos
      simp only [U128.max_eq, P_eq] at this ⊢; omega
    step as ⟨i9, hi9⟩
    step as ⟨i10, hi10⟩
    have hi10v : i10.val = (h.val % P + (P - (out_b.val + 1) * (bp.val % P) % P)) % P := by
      rw [hi10, hi9, hi6v, hi8v, hpv]
    have hi10_lt : i10.val < P := by rw [hi10v]; exact Nat.mod_lt _ P_pos
    step as ⟨rem, hrem⟩
    have hremv : rem.val = (h.val % P + (P - (out_b.val + 1) * (bp.val % P) % P)) % P := by
      rw [hrem, ucast_val i10 (by
        simp only [UScalar.max, UScalarTy.numBits, P_eq] at hi10_lt ⊢; omega), hi10v]
    obtain ⟨r, hr, hrv⟩ := hash_step_refines rem in_b
    rw [hr, WP.spec_ok, hrv]
    unfold step slide
    rw [hremv, u8ToCore_toNat out_b]
  exact eq_ok_of_spec hspec

theorem rolling_slide_inrange (bp h : Std.U64) (out_b in_b : Std.U8)
    (hbp : bp.val < P) (hh : h.val < P) :
    ∃ r : Std.U64, engram_core.rolling_slide bp h out_b in_b = ok r ∧
      r.val = slide bp.val h.val (u8ToCore out_b) (u8ToCore in_b) := by
  obtain ⟨r, hr, hrv⟩ := rolling_slide_refines bp h out_b in_b
  rw [Nat.mod_eq_of_lt hbp, Nat.mod_eq_of_lt hh] at hrv
  exact ⟨r, hr, hrv⟩

private theorem prefix_hashes_loop_spec (data : Slice Std.U8)
    (hcap : data.val.length < Usize.max)
    (pre0 : alloc.vec.Vec Std.U64) (h0 : Std.U64) (i0 : Std.Usize)
    (hInv : i0.val ≤ data.val.length ∧
      h0.val = ((data.val.take i0.val).map u8ToCore).foldl step 0 ∧
      pre0.val.map UScalar.val =
        (List.range (i0.val + 1)).map fun k => polyHashN ((data.val.map u8ToCore).take k)) :
    engram_core.prefix_hashes_utf8_loop data pre0 h0 i0 ⦃ pre =>
      pre.val.map UScalar.val = prefixHashes (data.val.map u8ToCore) ⦄ := by
  unfold engram_core.prefix_hashes_utf8_loop
  apply loop.spec_decr_nat
    (measure := fun st => data.val.length - st.2.2.val)
    (inv := fun st => st.2.2.val ≤ data.val.length ∧
      st.2.1.val = ((data.val.take st.2.2.val).map u8ToCore).foldl step 0 ∧
      st.1.val.map UScalar.val =
        (List.range (st.2.2.val + 1)).map fun k => polyHashN ((data.val.map u8ToCore).take k))
  · intro ⟨pre, h, i⟩ ⟨hi, hh, hpre⟩
    dsimp only at hi hh hpre
    unfold engram_core.prefix_hashes_utf8_loop.body
    by_cases hlt : i < Slice.len data
    · have hlt' : i.val < data.val.length := by scalar_tac
      have hlen_pre : pre.val.length = i.val + 1 := by
        have := congrArg List.length hpre; simp at this; exact this
      have hpush_lt : pre.val.length < Usize.max := by omega
      simp only [hlt, ↓reduceIte]
      step as ⟨b, hb⟩
      obtain ⟨h1, hh1, hh1v⟩ := hash_step_refines h b
      rw [hh1, bind_ok]
      step as ⟨pre1, hpre1⟩
      step as ⟨i3, hi3⟩
      have hi3v : i3.val = i.val + 1 := by scalar_tac
      have hh1_eq : h1.val = ((data.val.take (i.val + 1)).map u8ToCore).foldl step 0 := by
        rw [List.take_succ_eq_append_getElem hlt', List.map_append, List.map_singleton,
          List.foldl_append, List.foldl_cons, List.foldl_nil, ← hh, hh1v, hb]
      refine ⟨by scalar_tac, by rw [hi3v]; exact hh1_eq, ?_, by scalar_tac⟩
      rw [hpre1, List.map_append, hpre, List.map_singleton, hi3v]
      conv => rhs; rw [List.range_succ, List.map_append, List.map_singleton]
      congr 2
      rw [hh1_eq]
      simp only [polyHashN, List.map_take]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : i.val = data.val.length := by scalar_tac
      rw [hpre, heq]
      apply List.ext_getElem
      · have hlen_aux : ∀ (l : List UInt8) (a : Nat), (prefixAux l a).length = l.length + 1 := by
          intro l
          induction l with
          | nil => intro _; rfl
          | cons b bs ih => intro a; exact congrArg Nat.succ (ih (step a b))
        simp [prefixHashes, hlen_aux]
      · intro k h1 h2
        simp only [List.getElem_map, List.getElem_range]
        have hk : k ≤ (data.val.map u8ToCore).length := by
          simp only [List.length_map, List.length_range] at h1 ⊢; omega
        have hget := prefixAux_getD (data.val.map u8ToCore) 0 k hk
        unfold prefixHashes at h2 ⊢
        rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h2, Option.getD_some] at hget
        exact hget.symm
  · exact hInv

theorem prefix_hashes_utf8_refines (data : Slice Std.U8) (hcap : data.val.length < Usize.max) :
    ∃ pre : alloc.vec.Vec Std.U64,
      engram_core.prefix_hashes_utf8 data = ok pre ∧
      pre.val.map UScalar.val = prefixHashes (data.val.map u8ToCore) := by
  have hspec : engram_core.prefix_hashes_utf8 data ⦃ pre =>
      pre.val.map UScalar.val = prefixHashes (data.val.map u8ToCore) ⦄ := by
    unfold engram_core.prefix_hashes_utf8
    have hpush0 : (alloc.vec.Vec.new Std.U64).val.length < Usize.max := by
      simp only [alloc.vec.Vec.new, alloc.vec.Vec.from_val, List.length_nil]
      omega
    step as ⟨pre0, hpre0⟩
    apply prefix_hashes_loop_spec data hcap pre0 0#u64 0#usize
    refine ⟨by simp, by simp, ?_⟩
    rw [hpre0]; simp [polyHashN]
  exact eq_ok_of_spec hspec

theorem rolling_get_refines_ok (pre : Slice Std.U64) (i j : Std.Usize)
    (hij : i.val ≤ j.val) (hj : j.val < pre.val.length) :
    ∃ r : Std.U64, engram_core.rolling_get pre i j = ok (some r) ∧
      r.val = rollingGet (pre.val.map UScalar.val) i.val j.val := by
  obtain ⟨m61, hm61, hm61v⟩ := mersenne61_ok
  have hspec : engram_core.rolling_get pre i j ⦃ o =>
      ∃ r : Std.U64, o = some r ∧ r.val = rollingGet (pre.val.map UScalar.val) i.val j.val ⦄ := by
    unfold engram_core.rolling_get
    have h1 : ¬ i > j := by scalar_tac
    have h2 : ¬ j ≥ Slice.len pre := by scalar_tac
    simp only [h1, h2, ↓reduceIte]
    step as ⟨i2, hi2⟩
    step as ⟨len, hlen⟩
    have hlenv : len.val = j.val - i.val := by rw [hlen, ucast_usize_u64, hi2]
    obtain ⟨bp, hbp, hbpv⟩ := mersenne_pow_refines engram_core.DEFAULT_HASH_BASE len
    rw [hbp, bind_ok]
    have hi_lt : i.val < pre.val.length := by omega
    step as ⟨pi, hpi⟩
    obtain ⟨t, ht, htv⟩ := mersenne_mul_mod_refines pi bp
    rw [ht, bind_ok]
    step as ⟨pj0, hpj0⟩
    simp only [hm61, bind_ok]
    have hm_nz : m61.val ≠ 0 := by rw [hm61v, P_eq]; omega
    step as ⟨pj, hpj⟩
    step as ⟨p, hp⟩
    step as ⟨i6, hi6⟩
    have ht_lt : t.val < P := by rw [htv]; exact Nat.mod_lt _ P_pos
    have hsub_le : t.val ≤ m61.val := by rw [hm61v]; exact Nat.le_of_lt ht_lt
    step as ⟨i7, hi7⟩
    step as ⟨i8, hi8⟩
    have hpv : p.val = P := by
      rw [hp, ucast_val m61 (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac), hm61v]
    have hi6v : i6.val = pj0.val % P := by
      rw [hi6, ucast_val pj (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac), hpj, hm61v]
    have hi8v : i8.val = P - t.val := by
      rw [hi8, ucast_val i7 (by simp only [UScalar.max, UScalarTy.numBits]; scalar_tac), hi7, hm61v]
    have hadd_le : i6.val + i8.val ≤ U128.max := by
      rw [hi6v, hi8v]
      have : pj0.val % P < P := Nat.mod_lt _ P_pos
      simp only [U128.max_eq, P_eq] at this ⊢; omega
    step as ⟨i9, hi9⟩
    have hp_nz : p.val ≠ 0 := by rw [hpv, P_eq]; omega
    step as ⟨i10, hi10⟩
    have hi10v : i10.val = (pj0.val % P + (P - t.val)) % P := by rw [hi10, hi9, hi6v, hi8v, hpv]
    have hi10_lt : i10.val < P := by rw [hi10v]; exact Nat.mod_lt _ P_pos
    step as ⟨i11, hi11⟩
    refine ⟨i11, rfl, ?_⟩
    have hi11v : i11.val = (pj0.val % P + (P - t.val)) % P := by
      rw [hi11, ucast_val i10 (by
        simp only [UScalar.max, UScalarTy.numBits, P_eq] at hi10_lt ⊢; omega), hi10v]
    rw [hi11v]
    unfold rollingGet
    have hgj : (pre.val.map UScalar.val).getD j.val 0 = pj0.val := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_map,
        List.getElem?_eq_getElem hj, Option.map_some, Option.getD_some, hpj0]
    have hgi : (pre.val.map UScalar.val).getD i.val 0 = pi.val := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_map,
        List.getElem?_eq_getElem hi_lt, Option.map_some, Option.getD_some, hpi]
    rw [hgj, hgi, htv, hbpv, default_hash_base_eq, hlenv, Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  obtain ⟨_, ho, r, rfl, hr⟩ := eq_ok_of_spec hspec
  exact ⟨r, ho, hr⟩

/-! ## Fingerprint & 64-bit entry packing + `bid < 2^24` guard (`BE-PACK-1`) -/

theorem fp40_refines (h : Std.U64) :
    ∃ r : Std.U64, engram_core.fp40 h = ok r ∧ r.val = fp40 h.val := by
  obtain ⟨mask, hmask, hmaskv⟩ := fp40_mask_ok
  have hspec : engram_core.fp40 h ⦃ r => r.val = fp40 h.val ⦄ := by
    unfold engram_core.fp40
    step as ⟨sh, hsh, _⟩
    step as ⟨xr, hxr, _⟩
    simp only [hmask, bind_ok, WP.spec_ok, UScalar.val_and, hxr, UScalar.val_xor, hsh, hmaskv]
    rfl
  exact eq_ok_of_spec hspec

theorem pack_entry_fp_refines_ok (fp bid : Std.U64) (hfp : fp.val < 2 ^ 40) (hbid : bid.val < 2 ^ 24) :
    ∃ r : Std.U64, engram_core.pack_entry_fp fp bid = ok (some r) ∧
      u64ToCore r = packRaw fp.val bid.val ∧
      some (u64ToCore r) = pack fixed fp.val bid.val := by
  obtain ⟨flim, hflim, hflimv⟩ := fp40_limit_ok
  obtain ⟨blim, hblim, hblimv⟩ := bid24_limit_ok
  have hspec : engram_core.pack_entry_fp fp bid ⦃ o =>
      ∃ r : Std.U64, o = some r ∧ r.val = (packRaw fp.val bid.val).toNat ⦄ := by
    unfold engram_core.pack_entry_fp
    simp only [hflim, hblim, bind_ok]
    have hf : fp < flim := by scalar_tac
    have hb : bid < blim := by scalar_tac
    simp only [hf, hb, ↓reduceIte]
    step as ⟨sh, hsh, _⟩
    step as ⟨res, hres, _⟩
    refine ⟨res, rfl, ?_⟩
    rw [packRaw_toNat hfp hbid, hres, UScalar.val_or, hsh,
      show U64.size = 2 ^ 64 by simp [U64.size, U64.numBits]]
    have hshift : (fp.val <<< 24) % 2 ^ 64 = fp.val * 2 ^ 24 := by
      rw [Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
    rw [hshift]
    exact Lux.Exec.Descriptor.mul_pow_or hbid
  obtain ⟨_, ho, r, rfl, hrv⟩ := eq_ok_of_spec hspec
  have hcore : u64ToCore r = packRaw fp.val bid.val := by
    apply UInt64.toNat.inj
    rw [u64ToCore_toNat, hrv]
  refine ⟨r, ho, hcore, ?_⟩
  rw [hcore, Lux.Exec.Engram.Hash.pack_fixed, ite_eq_left hbid]

/-- `bid < 2^24` guard (`DivId.sealBidRange`, D2): `pack_entry_fp` returns `ok none` whenever
`bid ≥ 2^24` (or `fp ≥ 2^40`). -/
theorem pack_entry_fp_guard_none (fp bid : Std.U64) (h : ¬ (fp.val < 2 ^ 40 ∧ bid.val < 2 ^ 24)) :
    engram_core.pack_entry_fp fp bid = ok none := by
  obtain ⟨flim, hflim, hflimv⟩ := fp40_limit_ok
  obtain ⟨blim, hblim, hblimv⟩ := bid24_limit_ok
  unfold engram_core.pack_entry_fp
  simp only [hflim, bind_ok]
  by_cases hf : fp < flim
  · simp only [hf, ↓reduceIte, hblim, bind_ok]
    have hb : ¬ bid < blim := by scalar_tac
    simp [hb]
  · simp [hf]

/-- Full refinement of `engram_core.pack_entry` against `Lux.Exec.Engram.Hash.packEntry`,
covering both `bid < 2^24` (`some`) and the `bid ≥ 2^24` guard (`none`). -/
theorem pack_entry_refines (h bid : Std.U64) :
    ∃ o : Option Std.U64, engram_core.pack_entry h bid = ok o ∧
      o.map u64ToCore = packEntry h.val bid.val := by
  obtain ⟨blim, hblim, hblimv⟩ := bid24_limit_ok
  unfold engram_core.pack_entry packEntry
  rw [Lux.Exec.Engram.Hash.pack_fixed]
  simp only [hblim, bind_ok]
  by_cases hb : bid < blim
  · have hb' : bid.val < 2 ^ 24 := by scalar_tac
    simp only [hb, hb', ↓reduceIte]
    obtain ⟨f, hf, hfv⟩ := fp40_refines h
    have hf_lt : f.val < 2 ^ 40 := by rw [hfv]; exact fp40_lt h.val
    have hspec : (do
        let i1 ← engram_core.fp40 h
        let i2 ← i1 <<< 24#i32
        let i3 ← lift (i2 ||| bid)
        ok (some i3))
        ⦃ o => ∃ r : Std.U64, o = some r ∧ r.val = (packRaw (fp40 h.val) bid.val).toNat ⦄ := by
      simp only [hf, bind_ok]
      step as ⟨sh, hsh, _⟩
      step as ⟨res, hres, _⟩
      refine ⟨res, rfl, ?_⟩
      rw [packRaw_toNat (fp40_lt h.val) hb', hres, UScalar.val_or, hsh, hfv,
        show U64.size = 2 ^ 64 by simp [U64.size, U64.numBits]]
      have hshift : (fp40 h.val <<< 24) % 2 ^ 64 = fp40 h.val * 2 ^ 24 := by
        rw [Nat.shiftLeft_eq]; have := fp40_lt h.val; exact Nat.mod_eq_of_lt (by omega)
      rw [hshift]
      exact Lux.Exec.Descriptor.mul_pow_or hb'
    obtain ⟨_, ho, r, rfl, hrv⟩ := eq_ok_of_spec hspec
    refine ⟨some r, ho, ?_⟩
    simp only [Option.map_some, Option.some.injEq]
    apply UInt64.toNat.inj
    rw [u64ToCore_toNat, hrv]
  · have hb' : ¬ bid.val < 2 ^ 24 := by scalar_tac
    simp only [hb, hb', ↓reduceIte]
    exact ⟨none, rfl, rfl⟩

theorem unpack_entry_refines (v : Std.U64) :
    ∃ fp bid : Std.U64, engram_core.unpack_entry v = ok (fp, bid) ∧
      (fp.val, bid.val) = unpack (u64ToCore v) := by
  obtain ⟨fm, hfm, hfmv⟩ := fp40_mask_ok
  obtain ⟨bm, hbm, hbmv⟩ := bid24_mask_ok
  have hspec : engram_core.unpack_entry v ⦃ p => (p.1.val, p.2.val) = unpack (u64ToCore v) ⦄ := by
    unfold engram_core.unpack_entry
    step as ⟨sh, hsh, _⟩
    simp only [hfm, hbm, bind_ok]
    step as ⟨fp, hfp, _⟩
    step as ⟨bid, hbid, _⟩
    rw [unpack_toNat, u64ToCore_toNat, Prod.mk.injEq]
    refine ⟨?_, ?_⟩
    · rw [hfp, UScalar.val_and, hsh, hfmv, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]
    · rw [hbid, UScalar.val_and, hbmv, Nat.and_two_pow_sub_one_eq_mod]
  obtain ⟨⟨fp, bid⟩, h, hv⟩ := eq_ok_of_spec hspec
  exact ⟨fp, bid, h, hv⟩

theorem unpack_pack_entry_refines (h bid : Std.U64) (hbid : bid.val < 2 ^ 24) :
    ∃ v fp' bid' : Std.U64,
      engram_core.pack_entry h bid = ok (some v) ∧
      engram_core.unpack_entry v = ok (fp', bid') ∧
      fp'.val = fp40 h.val ∧ bid'.val = bid.val := by
  obtain ⟨o, ho, hov⟩ := pack_entry_refines h bid
  have hpe : packEntry h.val bid.val = some (packRaw (fp40 h.val) bid.val) := by
    unfold packEntry; rw [Lux.Exec.Engram.Hash.pack_fixed, ite_eq_left hbid]
  rw [hpe] at hov
  cases o with
  | none => simp at hov
  | some v =>
    simp only [Option.map_some, Option.some.injEq] at hov
    obtain ⟨fp', bid', hu, huv⟩ := unpack_entry_refines v
    rw [hov, unpack_pack (fp40_lt h.val) hbid, Prod.mk.injEq] at huv
    exact ⟨v, fp', bid', ho, hu, huv.1, huv.2⟩

/-! ## Winnowing (`BE-WIN-1`) -/

private theorem argmin_right_loop_spec (hashes : Slice Std.U64) (start stride : Std.Usize)
    (hbnd : start.val + stride.val ≤ hashes.val.length)
    (bi0 : Std.Usize) (bv0 : Std.U64) (off0 : Std.Usize)
    (hInv : 1 ≤ off0.val ∧ off0.val ≤ stride.val ∧
      (bi0.val, bv0.val) =
        (List.range' (start.val + 1) (off0.val - 1)).foldl
          (fun (acc : Nat × Nat) i =>
            if (hashes.val.map UScalar.val).toArray.getD i 0 ≤ acc.2 then
              (i, (hashes.val.map UScalar.val).toArray.getD i 0)
            else acc)
          (start.val, (hashes.val.map UScalar.val).toArray.getD start.val 0)) :
    engram_core.argmin_right_loop hashes start stride bi0 bv0 off0 ⦃ bi =>
      bi.val = argminR (hashes.val.map UScalar.val).toArray start.val stride.val ⦄ := by
  unfold engram_core.argmin_right_loop
  apply loop.spec_decr_nat
    (measure := fun st => stride.val - st.2.2.val)
    (inv := fun st => 1 ≤ st.2.2.val ∧ st.2.2.val ≤ stride.val ∧
      (st.1.val, st.2.1.val) =
        (List.range' (start.val + 1) (st.2.2.val - 1)).foldl
          (fun (acc : Nat × Nat) i =>
            if (hashes.val.map UScalar.val).toArray.getD i 0 ≤ acc.2 then
              (i, (hashes.val.map UScalar.val).toArray.getD i 0)
            else acc)
          (start.val, (hashes.val.map UScalar.val).toArray.getD start.val 0))
  · intro ⟨bi, bv, off⟩ ⟨h1, hle, hacc⟩
    dsimp only at h1 hle hacc
    unfold engram_core.argmin_right_loop.body
    by_cases hlt : off < stride
    · have hlt' : off.val < stride.val := by scalar_tac
      have hidx_le : start.val + off.val < hashes.val.length := by omega
      have hadd_le : start.val + off.val ≤ Usize.max := by have := hashes.length_ineq; omega
      simp only [hlt, ↓reduceIte]
      step as ⟨idx, hidx⟩
      have hidx_lt : idx.val < hashes.val.length := by omega
      step as ⟨val, hval⟩
      have hget : (hashes.val.map UScalar.val).toArray.getD idx.val 0 = val.val := by
        rw [Array.getD_eq_getD_getElem?, List.getElem?_toArray, List.getElem?_map,
          List.getElem?_eq_getElem hidx_lt, Option.map_some, Option.getD_some, hval]
      have hrange : List.range' (start.val + 1) ((off.val + 1) - 1) =
          List.range' (start.val + 1) (off.val - 1) ++ [idx.val] := by
        have hsub : (off.val + 1) - 1 = (off.val - 1) + 1 := by omega
        rw [hsub, List.range'_concat, Nat.one_mul]
        congr 2; omega
      by_cases hle_v : val ≤ bv
      · simp only [hle_v, ↓reduceIte, bind_ok]
        step as ⟨off1, hoff1⟩
        refine ⟨by scalar_tac, by scalar_tac, ?_, by scalar_tac⟩
        have hoff1v : off1.val = off.val + 1 := by scalar_tac
        rw [hoff1v, hrange, List.foldl_append, List.foldl_cons, List.foldl_nil, ← hacc, hget]
        rw [ite_eq_left (by scalar_tac)]
      · simp only [hle_v, ↓reduceIte, bind_ok]
        step as ⟨off1, hoff1⟩
        refine ⟨by scalar_tac, by scalar_tac, ?_, by scalar_tac⟩
        have hoff1v : off1.val = off.val + 1 := by scalar_tac
        rw [hoff1v, hrange, List.foldl_append, List.foldl_cons, List.foldl_nil, ← hacc, hget]
        rw [ite_eq_right (by scalar_tac)]
    · simp only [hlt, ↓reduceIte, WP.spec_ok]
      have heq : off.val = stride.val := by scalar_tac
      rw [heq] at hacc
      unfold argminR
      rw [← hacc]
  · exact hInv

theorem argmin_right_refines_ok (hashes : Slice Std.U64) (start stride : Std.Usize)
    (hstr : 0 < stride.val) (hbnd : start.val + stride.val ≤ hashes.val.length) :
    ∃ idx : Std.Usize, engram_core.argmin_right hashes start stride = ok (some idx) ∧
      idx.val = argminR (hashes.val.map UScalar.val).toArray start.val stride.val := by
  have hspec : engram_core.argmin_right hashes start stride ⦃ o =>
      ∃ idx : Std.Usize, o = some idx ∧
        idx.val = argminR (hashes.val.map UScalar.val).toArray start.val stride.val ⦄ := by
    unfold engram_core.argmin_right
    have h1 : ¬ stride = 0#usize := by scalar_tac
    have h2 : ¬ start > Slice.len hashes := by scalar_tac
    simp only [h1, h2, ↓reduceIte]
    step as ⟨rem, hrem⟩
    have h3 : ¬ stride > rem := by scalar_tac
    simp only [h3, ↓reduceIte]
    have hst_lt : start.val < hashes.val.length := by omega
    step as ⟨bv0, hbv0⟩
    have hloop := argmin_right_loop_spec hashes start stride hbnd start bv0 1#usize (by
      refine ⟨by decide, by scalar_tac, ?_⟩
      simp only [show (1#usize).val - 1 = 0 from rfl, List.range'_zero, List.foldl_nil, Prod.mk.injEq,
        true_and]
      rw [Array.getD_eq_getD_getElem?, List.getElem?_toArray, List.getElem?_map,
        List.getElem?_eq_getElem hst_lt, Option.map_some, Option.getD_some, hbv0])
    apply WP.spec_bind hloop
    intro bi hbi
    simp only [WP.spec_ok]
    exact ⟨bi, rfl, hbi⟩
  obtain ⟨_, ho, idx, rfl, hidx⟩ := eq_ok_of_spec hspec
  exact ⟨idx, ho, hidx⟩

/-! ## ASCII character classifiers (`BE-TOK-1`, `BE-TOK-4`) -/

theorem is_ascii_digit_refines (b : Std.U8) :
    engram_core.is_ascii_digit b = ok (isDigit (u8ToCore b)) := by
  unfold engram_core.is_ascii_digit isDigit
  by_cases h1 : b ≥ 48#u8
  · simp only [h1, ↓reduceIte, ok.injEq]
    have hc1 : (48 : UInt8) ≤ u8ToCore b := by
      rw [UInt8.le_iff_toNat_le, u8ToCore_toNat]; change 48 ≤ b.val; scalar_tac
    simp only [hc1, decide_true, Bool.true_and]
    exact decide_eq_decide.mpr (by
      rw [UInt8.le_iff_toNat_le, u8ToCore_toNat]
      change b ≤ 57#u8 ↔ b.val ≤ 57
      constructor <;> (intro h; scalar_tac))
  · simp only [h1, ↓reduceIte, ok.injEq]
    have hc1 : ¬ (48 : UInt8) ≤ u8ToCore b := by
      rw [UInt8.le_iff_toNat_le, u8ToCore_toNat]; change ¬ 48 ≤ b.val; scalar_tac
    simp [hc1]

theorem is_ascii_upper_refines (b : Std.U8) :
    engram_core.is_ascii_upper b = ok (isUpper (u8ToCore b)) := by
  unfold engram_core.is_ascii_upper isUpper
  by_cases h1 : b ≥ 65#u8
  · simp only [h1, ↓reduceIte, ok.injEq]
    have hc1 : (65 : UInt8) ≤ u8ToCore b := by
      rw [UInt8.le_iff_toNat_le, u8ToCore_toNat]; change 65 ≤ b.val; scalar_tac
    simp only [hc1, decide_true, Bool.true_and]
    exact decide_eq_decide.mpr (by
      rw [UInt8.le_iff_toNat_le, u8ToCore_toNat]
      change b ≤ 90#u8 ↔ b.val ≤ 90
      constructor <;> (intro h; scalar_tac))
  · simp only [h1, ↓reduceIte, ok.injEq]
    have hc1 : ¬ (65 : UInt8) ≤ u8ToCore b := by
      rw [UInt8.le_iff_toNat_le, u8ToCore_toNat]; change ¬ 65 ≤ b.val; scalar_tac
    simp [hc1]

theorem is_ascii_lower_refines (b : Std.U8) :
    engram_core.is_ascii_lower b = ok (isLowerAlpha (u8ToCore b)) := by
  unfold engram_core.is_ascii_lower isLowerAlpha
  by_cases h1 : b ≥ 97#u8
  · simp only [h1, ↓reduceIte, ok.injEq]
    have hc1 : (97 : UInt8) ≤ u8ToCore b := by
      rw [UInt8.le_iff_toNat_le, u8ToCore_toNat]; change 97 ≤ b.val; scalar_tac
    simp only [hc1, decide_true, Bool.true_and]
    exact decide_eq_decide.mpr (by
      rw [UInt8.le_iff_toNat_le, u8ToCore_toNat]
      change b ≤ 122#u8 ↔ b.val ≤ 122
      constructor <;> (intro h; scalar_tac))
  · simp only [h1, ↓reduceIte, ok.injEq]
    have hc1 : ¬ (97 : UInt8) ≤ u8ToCore b := by
      rw [UInt8.le_iff_toNat_le, u8ToCore_toNat]; change ¬ 97 ≤ b.val; scalar_tac
    simp [hc1]

theorem is_ascii_word_refines (b : Std.U8) :
    engram_core.is_ascii_word b = ok (isWord (u8ToCore b)) := by
  unfold engram_core.is_ascii_word isWord
  rw [is_ascii_digit_refines, bind_ok]
  cases isDigit (u8ToCore b)
  · simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_or, is_ascii_upper_refines, bind_ok]
    cases isUpper (u8ToCore b)
    · simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_or, is_ascii_lower_refines, bind_ok]
      cases isLowerAlpha (u8ToCore b)
      · simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_or, ok.injEq]
        by_cases h95 : b = 95#u8
        · have hc : u8ToCore b = 95 := by
            apply UInt8.toNat.inj; rw [u8ToCore_toNat, h95]; rfl
          rw [hc]; simp [h95]
        · have hc : u8ToCore b ≠ 95 := by
            intro h; apply h95; apply UScalar.eq_of_val_eq
            have := congrArg UInt8.toNat h
            rw [u8ToCore_toNat] at this; exact this
          simp [h95, hc]
      · simp
    · simp
  · simp

theorem is_sp_tab_refines (b : Std.U8) :
    engram_core.is_sp_tab b = ok (isSpTab (u8ToCore b)) := by
  unfold engram_core.is_sp_tab isSpTab
  by_cases h32 : b = 32#u8
  · have hc : u8ToCore b = 32 := by
      apply UInt8.toNat.inj; rw [u8ToCore_toNat, h32]; rfl
    rw [hc]; simp [h32]
  · have hc32 : u8ToCore b ≠ 32 := by
      intro h; apply h32; apply UScalar.eq_of_val_eq
      have := congrArg UInt8.toNat h; rw [u8ToCore_toNat] at this; exact this
    simp only [h32, ↓reduceIte, ok.injEq]
    by_cases h9 : b = 9#u8
    · have hc : u8ToCore b = 9 := by
        apply UInt8.toNat.inj; rw [u8ToCore_toNat, h9]; rfl
      rw [hc]; simp [h9]
    · have hc9 : u8ToCore b ≠ 9 := by
        intro h; apply h9; apply UScalar.eq_of_val_eq
        have := congrArg UInt8.toNat h; rw [u8ToCore_toNat] at this; exact this
      simp [h9, hc32, hc9]

/-! ## Index pruning helpers (`BE-IDX-2`: `df_cap`, `is_pruned`) -/

theorem df_cap_refines_ok (n : Std.U64) (h : n.val + 3 ≤ Std.U64.max) :
    ∃ r : Std.U64, engram_core.df_cap n = ok (some r) ∧ r.val = dfCap n.val := by
  have hspec : engram_core.df_cap n ⦃ o => ∃ r : Std.U64, o = some r ∧ r.val = dfCap n.val ⦄ := by
    unfold engram_core.df_cap dfCap
    step*
    · decide
    · simp_all only [U64.rMax]; scalar_tac
    · exact ⟨2#u64, rfl, by simp only [UScalar.ofNatCore_val_eq]; scalar_tac⟩
    · exact ⟨q, rfl, by scalar_tac⟩
  obtain ⟨_, ho, r, rfl, hr⟩ := eq_ok_of_spec hspec
  exact ⟨r, ho, hr⟩

theorem df_cap_overflow_none (n : Std.U64) (h : Std.U64.max < n.val + 3) :
    engram_core.df_cap n = ok none := by
  have hspec : engram_core.df_cap n ⦃ o => o = none ⦄ := by
    unfold engram_core.df_cap
    step* <;> simp_all only [U64.rMax, UScalar.ofNatCore_val_eq] <;> scalar_tac
  obtain ⟨_, ho, rfl⟩ := eq_ok_of_spec hspec
  exact ho

theorem is_pruned_refines_ok (n df : Std.U64) (h : n.val + 3 ≤ Std.U64.max) :
    engram_core.is_pruned n df = ok (some (decide (16 ≤ n.val ∧ dfCap n.val < df.val))) := by
  obtain ⟨cap, hcap, hcapv⟩ := df_cap_refines_ok n h
  unfold engram_core.is_pruned
  simp only [hcap, bind_ok]
  by_cases h16 : n ≥ 16#u64
  · simp only [h16, ↓reduceIte, ok.injEq, Option.some.injEq]
    exact decide_eq_decide.mpr (by
      rw [← hcapv]; constructor <;> (intro h; scalar_tac))
  · simp only [h16, ↓reduceIte, ok.injEq, Option.some.injEq]
    symm; apply decide_eq_false
    intro hc; scalar_tac

end Lux.Refine.Engram

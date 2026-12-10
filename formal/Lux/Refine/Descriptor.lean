import Lux.Exec.Descriptor
import Lux.Rust.LuxVerifiedCore

/-!
# `Lux.Refine.Descriptor`: Rust `lux_verified_core::descriptor` refines `Lux.Exec.Descriptor`

Proves that the Aeneas-extracted Rust descriptor functions (`page_desc_is_valid`, `page_desc_new`,
`pack`, `pack_checked`, `desc_phys`, `desc_tier`, `desc_slots`, `desc_flags`, `desc_has_flag`,
`unpack`, `unpack_tuple`) return `Result.ok` matching `Lux.Exec.Descriptor` with no panics.
-/

open Aeneas Aeneas.Std Result
open Lux.Rust

namespace Lux.Refine.Descriptor

open Lux.Exec.Descriptor (PageDesc pack unpack packChecked unpackTuple
  pack_toNat unpack_tier unpack_flags unpack_slots unpack_phys unpack_pack pack_unpack
  mul_pow_or toNat_toUInt64)

/-! ## Conversion helpers between `Std.U64` and core `UInt64` -/

/-- Lift an Aeneas `Std.U64` to core `UInt64` preserving its natural-number value. -/
def u64ToCore (v : Std.U64) : UInt64 := v.val.toUInt64

theorem u64ToCore_toNat (v : Std.U64) : (u64ToCore v).toNat = v.val :=
  toNat_toUInt64 (by have := v.hBounds; scalar_tac)

theorem eq_ok_of_spec {α : Type} {x : Result α} {P : α → Prop} (h : x ⦃ r => P r ⦄) :
    ∃ r, x = ok r ∧ P r := by
  cases x <;> simp_all

theorem ucast_val {src tgt : UScalarTy} (x : UScalar src) (h : x.val ≤ UScalar.max tgt) :
    (UScalar.cast tgt x).val = x.val := by
  have hs := UScalar.cast_inBounds_spec tgt x h
  simpa [lift] using hs

/-- Correspondence between a Rust `descriptor.PageDesc` and an executable `PageDesc`. -/
def DescRefines (rd : descriptor.PageDesc) (ed : PageDesc) : Prop :=
  rd.tier.val = ed.tier.val ∧ rd.flags.val = ed.flags.val ∧
    rd.slots.val = ed.slots.val ∧ rd.phys.val = ed.phys.val

/-- Convert an executable `PageDesc` into its Rust representation. -/
def ofExecDesc (d : PageDesc) : descriptor.PageDesc where
  tier := UScalar.ofNatCore d.tier.val (by have := d.tier.isLt; scalar_tac)
  flags := UScalar.ofNatCore d.flags.val (by have := d.flags.isLt; scalar_tac)
  slots := UScalar.ofNatCore d.slots.val (by have := d.slots.isLt; scalar_tac)
  phys := UScalar.ofNatCore d.phys.val (by have := d.phys.isLt; scalar_tac)

theorem descRefines_ofExecDesc (d : PageDesc) : DescRefines (ofExecDesc d) d := by
  simp [DescRefines, ofExecDesc]

/-! ## Constants -/

theorem phys_limit_ok : ∃ r : Std.U64, descriptor.PHYS_LIMIT = ok r ∧ r.val = 2 ^ 48 := by
  have hs : descriptor.PHYS_LIMIT ⦃ r => r.val = 2 ^ 48 ⦄ := by
    unfold descriptor.PHYS_LIMIT
    step*
  exact eq_ok_of_spec hs

theorem tier_constants_refine :
    descriptor.TIER_RAW.val = Lux.Exec.Descriptor.TIER_RAW ∧
    descriptor.TIER_MID_4.val = Lux.Exec.Descriptor.TIER_MID_4 ∧
    descriptor.TIER_COARSE_16.val = Lux.Exec.Descriptor.TIER_COARSE_16 ∧
    descriptor.TIER_ULTRA_64.val = Lux.Exec.Descriptor.TIER_ULTRA_64 ∧
    descriptor.FLAG_DUAL_SLOT.val = Lux.Exec.Descriptor.FLAG_DUAL_SLOT ∧
    descriptor.FLAG_PINNED_SINK.val = Lux.Exec.Descriptor.FLAG_PINNED_SINK ∧
    descriptor.FLAG_CIRCUIT_PROMOTED.val = Lux.Exec.Descriptor.FLAG_CIRCUIT_PROMOTED := by
  simp [descriptor.TIER_RAW, descriptor.TIER_MID_4, descriptor.TIER_COARSE_16,
    descriptor.TIER_ULTRA_64, descriptor.FLAG_DUAL_SLOT, descriptor.FLAG_PINNED_SINK,
    descriptor.FLAG_CIRCUIT_PROMOTED, Lux.Exec.Descriptor.TIER_RAW, Lux.Exec.Descriptor.TIER_MID_4,
    Lux.Exec.Descriptor.TIER_COARSE_16, Lux.Exec.Descriptor.TIER_ULTRA_64,
    Lux.Exec.Descriptor.FLAG_DUAL_SLOT, Lux.Exec.Descriptor.FLAG_PINNED_SINK,
    Lux.Exec.Descriptor.FLAG_CIRCUIT_PROMOTED]

/-! ## Validation & construction -/

theorem page_desc_is_valid_refines (d : descriptor.PageDesc) :
    descriptor.page_desc_is_valid d =
      ok (decide (d.tier.val < 4 ∧ d.flags.val < 64 ∧ d.phys.val < 2 ^ 48)) := by
  obtain ⟨pl, hpl, hplv⟩ := phys_limit_ok
  have ht_cast : (UScalar.cast .U64 d.tier).val = d.tier.val :=
    ucast_val d.tier (by have := d.tier.hBounds; scalar_tac)
  have hf_cast : (UScalar.cast .U64 d.flags).val = d.flags.val :=
    ucast_val d.flags (by have := d.flags.hBounds; scalar_tac)
  have hs : descriptor.page_desc_is_valid d ⦃ b =>
      b = decide (d.tier.val < 4 ∧ d.flags.val < 64 ∧ d.phys.val < 2 ^ 48) ⦄ := by
    unfold descriptor.page_desc_is_valid
    simp only [hpl, bind_ok]
    step* <;> simp_all [descriptor.TIER_LIMIT, descriptor.FLAGS_LIMIT]
  obtain ⟨b, hb, hbeq⟩ := eq_ok_of_spec hs
  rw [hb, hbeq]

theorem page_desc_new_ok (phys tier slots flags : Std.U64)
    (ht : tier.val < 4) (hf : flags.val < 64) (hs : slots.val < 256) (hp : phys.val < 2 ^ 48) :
    ∃ d : descriptor.PageDesc, descriptor.page_desc_new phys tier slots flags = ok (some d) ∧
      DescRefines d ⟨⟨tier.val, ht⟩, ⟨flags.val, hf⟩, ⟨slots.val, hs⟩, ⟨phys.val, hp⟩⟩ := by
  obtain ⟨pl, hpl, hplv⟩ := phys_limit_ok
  have hspec : descriptor.page_desc_new phys tier slots flags ⦃ o =>
      ∃ d : descriptor.PageDesc, o = some d ∧
        DescRefines d ⟨⟨tier.val, ht⟩, ⟨flags.val, hf⟩, ⟨slots.val, hs⟩, ⟨phys.val, hp⟩⟩ ⦄ := by
    unfold descriptor.page_desc_new
    simp only [hpl, bind_ok]
    step*
    · refine ⟨_, rfl, ?_, ?_, ?_, rfl⟩
      · rw [i1_post]; exact ucast_val tier (by scalar_tac)
      · rw [i2_post]; exact ucast_val flags (by scalar_tac)
      · rw [i3_post]; exact ucast_val slots (by scalar_tac)
    · simp only [descriptor.SLOTS_LIMIT] at *; scalar_tac
    · simp only [descriptor.FLAGS_LIMIT] at *; scalar_tac
    · simp only [descriptor.TIER_LIMIT] at *; scalar_tac
  obtain ⟨_, ho, d, rfl, hd⟩ := eq_ok_of_spec hspec
  exact ⟨d, ho, hd⟩

theorem page_desc_new_none (phys tier slots flags : Std.U64)
    (h : ¬ (tier.val < 4 ∧ flags.val < 64 ∧ slots.val < 256 ∧ phys.val < 2 ^ 48)) :
    descriptor.page_desc_new phys tier slots flags = ok none := by
  obtain ⟨pl, hpl, hplv⟩ := phys_limit_ok
  have hspec : descriptor.page_desc_new phys tier slots flags ⦃ o => o = none ⦄ := by
    unfold descriptor.page_desc_new
    simp only [hpl, bind_ok]
    step*
    · simp only [descriptor.TIER_LIMIT, descriptor.FLAGS_LIMIT, descriptor.SLOTS_LIMIT] at *
      scalar_tac
  obtain ⟨_, ho, rfl⟩ := eq_ok_of_spec hspec
  exact ho

/-! ## Bitwise helper for packing -/

private theorem pack_bits_val (t f s p : Nat) (ht : t < 4) (hf : f < 64) (hs : s < 256)
    (hp : p < 2 ^ 48) :
    ((t <<< 62) % 2 ^ 64 ||| (f <<< 56) % 2 ^ 64 ||| (s <<< 48) % 2 ^ 64 ||| p) =
      t * 2 ^ 62 + f * 2 ^ 56 + s * 2 ^ 48 + p := by
  have h1 : (t <<< 62) % 2 ^ 64 = t * 2 ^ 62 := by
    rw [Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
  have h2 : (f <<< 56) % 2 ^ 64 = f * 2 ^ 56 := by
    rw [Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
  have h3 : (s <<< 48) % 2 ^ 64 = s * 2 ^ 48 := by
    rw [Nat.shiftLeft_eq]; exact Nat.mod_eq_of_lt (by omega)
  rw [h1, h2, h3, Nat.or_assoc, Nat.or_assoc, mul_pow_or hp,
    mul_pow_or (a := f) (b := s * 2 ^ 48 + p) (by omega),
    mul_pow_or (a := t) (b := f * 2 ^ 56 + (s * 2 ^ 48 + p)) (by omega)]
  omega

/-! ## `pack` and `pack_checked` -/

theorem pack_refines_ok (rd : descriptor.PageDesc) (ed : PageDesc) (h : DescRefines rd ed) :
    ∃ r : Std.U64, descriptor.pack rd = ok (some r) ∧ u64ToCore r = pack ed := by
  obtain ⟨ht, hf, hs, hp⟩ := h
  have hval : descriptor.page_desc_is_valid rd = ok true := by
    rw [page_desc_is_valid_refines, ht, hf, hp]
    simp [ed.tier.isLt, ed.flags.isLt, ed.phys.isLt]
  have hspec : descriptor.pack rd ⦃ o =>
      ∃ r : Std.U64, o = some r ∧ r.val = (pack ed).toNat ⦄ := by
    unfold descriptor.pack
    rw [hval, bind_ok]
    simp only [↓reduceIte]
    step*
    refine ⟨_, rfl, ?_⟩
    have hti : i.val = ed.tier.val := by
      rw [i_post, ucast_val rd.tier (by have := rd.tier.hBounds; scalar_tac), ht]
    have hfi : i1.val = ed.flags.val := by
      rw [i1_post, ucast_val rd.flags (by have := rd.flags.hBounds; scalar_tac), hf]
    have hsi : i2.val = ed.slots.val := by
      rw [i2_post, ucast_val rd.slots (by have := rd.slots.hBounds; scalar_tac), hs]
    rw [pack_toNat, i5_post, UScalar.val_or, i4_post, UScalar.val_or, i3_post, UScalar.val_or,
      t_post, f_post, s_post, hti, hfi, hsi, hp,
      show U64.size = 2 ^ 64 by simp [U64.size, U64.numBits]]
    exact pack_bits_val _ _ _ _ ed.tier.isLt ed.flags.isLt ed.slots.isLt ed.phys.isLt
  obtain ⟨_, hr, r, rfl, hrv⟩ := eq_ok_of_spec hspec
  refine ⟨r, hr, ?_⟩
  apply UInt64.toNat.inj
  rw [u64ToCore_toNat, hrv]

theorem pack_refines_none (rd : descriptor.PageDesc)
    (h : ¬ (rd.tier.val < 4 ∧ rd.flags.val < 64 ∧ rd.phys.val < 2 ^ 48)) :
    descriptor.pack rd = ok none := by
  have hval : descriptor.page_desc_is_valid rd = ok false := by
    rw [page_desc_is_valid_refines, decide_eq_false h]
  unfold descriptor.pack
  rw [hval, bind_ok]
  rfl

theorem pack_checked_refines (phys tier slots flags : Std.U64) :
    ∃ o : Option Std.U64, descriptor.pack_checked phys tier slots flags = ok o ∧
      o.map u64ToCore = packChecked phys.val tier.val slots.val flags.val := by
  obtain ⟨pl, hpl, hplv⟩ := phys_limit_ok
  by_cases h : tier.val < 4 ∧ flags.val < 64 ∧ slots.val < 256 ∧ phys.val < 2 ^ 48
  · obtain ⟨ht, hf, hs, hp⟩ := h
    have hspec : descriptor.pack_checked phys tier slots flags ⦃ o =>
        ∃ r : Std.U64, o = some r ∧
          r.val = (pack ⟨⟨tier.val, ht⟩, ⟨flags.val, hf⟩, ⟨slots.val, hs⟩, ⟨phys.val, hp⟩⟩).toNat ⦄ := by
      unfold descriptor.pack_checked
      simp only [hpl, bind_ok]
      step*
      · refine ⟨_, rfl, ?_⟩
        rw [pack_toNat, i6_post, UScalar.val_or, i5_post, UScalar.val_or, i3_post, UScalar.val_or,
          i1_post, i2_post, i4_post, show U64.size = 2 ^ 64 by simp [U64.size, U64.numBits]]
        exact pack_bits_val _ _ _ _ ht hf hs hp
      · simp only [descriptor.SLOTS_LIMIT] at *; scalar_tac
      · simp only [descriptor.FLAGS_LIMIT] at *; scalar_tac
      · simp only [descriptor.TIER_LIMIT] at *; scalar_tac
    obtain ⟨_, ho, r, rfl, hrv⟩ := eq_ok_of_spec hspec
    refine ⟨some r, ho, ?_⟩
    simp only [Option.map_some, packChecked, ht, hf, hs, hp, and_self, ↓reduceDIte,
      Option.some.injEq]
    apply UInt64.toNat.inj
    rw [u64ToCore_toNat, hrv]
  · have hspec : descriptor.pack_checked phys tier slots flags ⦃ o => o = none ⦄ := by
      unfold descriptor.pack_checked
      simp only [hpl, bind_ok]
      step*
      · simp only [descriptor.TIER_LIMIT, descriptor.FLAGS_LIMIT, descriptor.SLOTS_LIMIT] at *
        scalar_tac
    obtain ⟨_, ho, rfl⟩ := eq_ok_of_spec hspec
    refine ⟨none, ho, ?_⟩
    unfold packChecked
    rw [dite_eq_right h]
    rfl

/-! ## Field extractors & `unpack` -/

theorem desc_phys_refines (v : Std.U64) :
    ∃ r : Std.U64, descriptor.desc_phys v = ok r ∧ r.val = (unpack (u64ToCore v)).phys.val := by
  refine ⟨v &&& descriptor.PHYS_MASK, rfl, ?_⟩
  rw [unpack_phys, u64ToCore_toNat, UScalar.val_and]
  have hm : descriptor.PHYS_MASK.val = 2 ^ 48 - 1 := by
    simp [descriptor.PHYS_MASK]
  rw [hm, Nat.and_two_pow_sub_one_eq_mod]

theorem desc_tier_refines (v : Std.U64) :
    ∃ r : Std.U8, descriptor.desc_tier v = ok r ∧ r.val = (unpack (u64ToCore v)).tier.val := by
  have hspec : descriptor.desc_tier v ⦃ r => r.val = (unpack (u64ToCore v)).tier.val ⦄ := by
    unfold descriptor.desc_tier
    step*
    rw [unpack_tier, u64ToCore_toNat]
    have hi1 : i1.val = v.val / 2 ^ 62 % 4 := by
      rw [i1_post, UScalar.val_and, i_post]
      have hm : descriptor.TIER_MASK.val = 2 ^ 2 - 1 := by simp [descriptor.TIER_MASK]
      rw [hm, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]
    rw [ucast_val i1 (by rw [hi1]; scalar_tac), hi1]
  exact eq_ok_of_spec hspec

theorem desc_slots_refines (v : Std.U64) :
    ∃ r : Std.U8, descriptor.desc_slots v = ok r ∧ r.val = (unpack (u64ToCore v)).slots.val := by
  have hspec : descriptor.desc_slots v ⦃ r => r.val = (unpack (u64ToCore v)).slots.val ⦄ := by
    unfold descriptor.desc_slots
    step*
    rw [unpack_slots, u64ToCore_toNat]
    have hi1 : i1.val = v.val / 2 ^ 48 % 256 := by
      rw [i1_post, UScalar.val_and, i_post]
      have hm : descriptor.SLOTS_MASK.val = 2 ^ 8 - 1 := by simp [descriptor.SLOTS_MASK]
      rw [hm, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]
    rw [ucast_val i1 (by rw [hi1]; scalar_tac), hi1]
  exact eq_ok_of_spec hspec

theorem desc_flags_refines (v : Std.U64) :
    ∃ r : Std.U8, descriptor.desc_flags v = ok r ∧ r.val = (unpack (u64ToCore v)).flags.val := by
  have hspec : descriptor.desc_flags v ⦃ r => r.val = (unpack (u64ToCore v)).flags.val ⦄ := by
    unfold descriptor.desc_flags
    step*
    rw [unpack_flags, u64ToCore_toNat]
    have hi1 : i1.val = v.val / 2 ^ 56 % 64 := by
      rw [i1_post, UScalar.val_and, i_post]
      have hm : descriptor.FLAGS_MASK.val = 2 ^ 6 - 1 := by simp [descriptor.FLAGS_MASK]
      rw [hm, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]
    rw [ucast_val i1 (by rw [hi1]; scalar_tac), hi1]
  exact eq_ok_of_spec hspec

theorem desc_has_flag_refines (v : Std.U64) (flag_mask : Std.U8) :
    descriptor.desc_has_flag v flag_mask =
      ok (decide (((unpack (u64ToCore v)).flags.val &&& flag_mask.val) = flag_mask.val)) := by
  obtain ⟨f, hf, hfv⟩ := desc_flags_refines v
  unfold descriptor.desc_has_flag
  rw [hf, bind_ok]
  simp only [lift, bind_ok, ok.injEq]
  have heq : ((f &&& flag_mask) = flag_mask) ↔ ((f &&& flag_mask).val = flag_mask.val) :=
    ⟨fun h => congrArg UScalar.val h, fun h => UScalar.eq_of_val_eq h⟩
  simp only [UScalar.val_and, hfv] at heq
  exact decide_eq_decide.mpr heq

theorem unpack_refines (v : Std.U64) :
    ∃ d : descriptor.PageDesc, descriptor.unpack v = ok d ∧ DescRefines d (unpack (u64ToCore v)) := by
  obtain ⟨t, ht, htv⟩ := desc_tier_refines v
  obtain ⟨f, hf, hfv⟩ := desc_flags_refines v
  obtain ⟨s, hs, hsv⟩ := desc_slots_refines v
  obtain ⟨p, hp, hpv⟩ := desc_phys_refines v
  refine ⟨{ tier := t, flags := f, slots := s, phys := p }, ?_, htv, hfv, hsv, hpv⟩
  simp only [descriptor.unpack, ht, hf, hs, hp, bind_ok]

theorem unpack_tuple_refines (v : Std.U64) :
    ∃ p : Std.U64, ∃ t s f : Std.U8,
      descriptor.unpack_tuple v = ok (p, t, s, f) ∧
        (p.val, t.val, s.val, f.val) = unpackTuple (u64ToCore v) := by
  obtain ⟨d, hd, ht, hf, hs, hp⟩ := unpack_refines v
  refine ⟨d.phys, d.tier, d.slots, d.flags, ?_, ?_⟩
  · simp only [descriptor.unpack_tuple, hd, bind_ok]
  · simp only [unpackTuple, hp, ht, hs, hf]

/-! ## Rust round-trip corollaries -/

theorem unpack_pack_refines (d : PageDesc) :
    ∃ v : Std.U64, ∃ d' : descriptor.PageDesc,
      descriptor.pack (ofExecDesc d) = ok (some v) ∧
      descriptor.unpack v = ok d' ∧
      DescRefines d' d := by
  obtain ⟨v, hv, hvc⟩ := pack_refines_ok (ofExecDesc d) d (descRefines_ofExecDesc d)
  obtain ⟨d', hd', hd'r⟩ := unpack_refines v
  rw [hvc, unpack_pack] at hd'r
  exact ⟨v, d', hv, hd', hd'r⟩

theorem pack_unpack_refines (v : Std.U64) :
    ∃ d : descriptor.PageDesc,
      descriptor.unpack v = ok d ∧ descriptor.pack d = ok (some v) := by
  obtain ⟨d, hd, hdr⟩ := unpack_refines v
  obtain ⟨v', hv', hv'c⟩ := pack_refines_ok d (unpack (u64ToCore v)) hdr
  rw [pack_unpack] at hv'c
  have heq : v' = v := by
    apply UScalar.eq_of_val_eq
    have := congrArg UInt64.toNat hv'c
    simpa [u64ToCore_toNat] using this
  subst heq
  exact ⟨d, hd, hv'⟩

end Lux.Refine.Descriptor

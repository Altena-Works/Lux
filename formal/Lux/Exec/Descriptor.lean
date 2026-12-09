import Lux.Registry.Types

/-!
# 64-bit page descriptor (`Lux.Exec.Descriptor`)

Core only (no Mathlib, Aeneas or `Lux.Rust`; `Lux.Check` (e) enforces it). Mirrors
`photon_r/engine/page_table.py:22-58`:

- `pack_page_descriptor(phys, tier, slot_count, flags)` (L32-48) checks `tier ∈ [0, 3]`,
  `flags ∈ [0, 0x3F]`, `slot_count ∈ [0, 0xFF]`, `phys < 2^48` (else `ValueError`) and returns
  `tier << 62 | flags << 56 | slot_count << 48 | phys`. `2 + 6 + 8 + 48 = 64`: every bit is a field.
- `unpack_page_descriptor(v)` (L51-58) returns `(phys, tier, slot_count, flags)`, an order that
  differs from the argument order of `pack`.
- The flag and tier constants are L22-29. Lux stores `phys = bid` and `slot_count = C_b` for a RAW
  block (`torch_core/ragged_kv.py:667-669, 1071-1073, 1097-1099`), so `C_b ≤ 255` is required.

`pack` / `unpack` use the same shifts and masks as the Python (and the Rust `u64` port). The proofs
turn them into `Nat` arithmetic (`pack_toNat`, `unpack_*_val`) and close with `omega`; no
bit-blasting.
-/

namespace Lux.Exec.Descriptor

def TIER_RAW : Nat := 0
def TIER_MID_4 : Nat := 1
def TIER_COARSE_16 : Nat := 2
def TIER_ULTRA_64 : Nat := 3
def FLAG_DUAL_SLOT : Nat := 1
def FLAG_PINNED_SINK : Nat := 2
def FLAG_CIRCUIT_PROMOTED : Nat := 4

/-- The four fields, each in range by construction. -/
structure PageDesc where
  tier : Fin 4
  flags : Fin 64
  slots : Fin 256
  phys : Fin (2 ^ 48)
  deriving DecidableEq, Repr

/-- `tier << 62 | flags << 56 | slot_count << 48 | phys` (page_table.py:47). -/
def pack (d : PageDesc) : UInt64 :=
  (d.tier.val.toUInt64 <<< 62) ||| (d.flags.val.toUInt64 <<< 56) |||
    (d.slots.val.toUInt64 <<< 48) ||| d.phys.val.toUInt64

theorem and_lt {x : UInt64} {m : UInt64} {n : Nat} (h : m.toNat < 2 ^ n) :
    (x &&& m).toNat < 2 ^ n := by
  rw [UInt64.toNat_and]; exact Nat.and_lt_two_pow _ h

/-- page_table.py:53-57: `phys = v & (2^48 - 1)`, `slot = (v >> 48) & 0xFF`,
`flags = (v >> 56) & 0x3F`, `tier = (v >> 62) & 3`. -/
def unpack (v : UInt64) : PageDesc where
  tier := ⟨((v >>> 62) &&& 3).toNat, and_lt (n := 2) (by decide)⟩
  flags := ⟨((v >>> 56) &&& 0x3F).toNat, and_lt (n := 6) (by decide)⟩
  slots := ⟨((v >>> 48) &&& 0xFF).toNat, and_lt (n := 8) (by decide)⟩
  phys := ⟨(v &&& 0xFFFFFFFFFFFF).toNat, and_lt (n := 48) (by decide)⟩

/-- `pack_page_descriptor` with its range checks: `none` is the `ValueError`. -/
def packChecked (phys tier slots flags : Nat) : Option UInt64 :=
  if h : tier < 4 ∧ flags < 64 ∧ slots < 256 ∧ phys < 2 ^ 48 then
    some (pack ⟨⟨tier, h.1⟩, ⟨flags, h.2.1⟩, ⟨slots, h.2.2.1⟩, ⟨phys, h.2.2.2⟩⟩)
  else none

/-- `unpack_page_descriptor`, in the Python return order `(phys, tier, slot_count, flags)`. -/
def unpackTuple (v : UInt64) : Nat × Nat × Nat × Nat :=
  let d := unpack v
  (d.phys.val, d.tier.val, d.slots.val, d.flags.val)

/-! ## From bits to `Nat` arithmetic -/

/-- `a * 2^i ||| b = a * 2^i + b` when `b < 2^i` (disjoint bits). -/
theorem mul_pow_or {a b i : Nat} (hb : b < 2 ^ i) : a * 2 ^ i ||| b = a * 2 ^ i + b := by
  rw [← Nat.shiftLeft_eq, Nat.shiftLeft_add_eq_or_of_lt hb]

theorem toNat_toUInt64 {n : Nat} (h : n < 2 ^ 64) : n.toUInt64.toNat = n := by
  simp only [Nat.toUInt64, UInt64.toNat_ofNat', Nat.mod_eq_of_lt h]

theorem toNat_shl {n : Nat} (s : UInt64) (hs : s.toNat < 64) (h : n * 2 ^ s.toNat < 2 ^ 64) :
    (n.toUInt64 <<< s).toNat = n * 2 ^ s.toNat := by
  have hn : n < 2 ^ 64 := Nat.lt_of_le_of_lt (Nat.le_mul_of_pos_right n (Nat.two_pow_pos _)) h
  rw [UInt64.toNat_shiftLeft, toNat_toUInt64 hn, Nat.mod_eq_of_lt hs, Nat.shiftLeft_eq,
    Nat.mod_eq_of_lt h]

theorem pack_toNat (d : PageDesc) :
    (pack d).toNat = d.tier.val * 2 ^ 62 + d.flags.val * 2 ^ 56 + d.slots.val * 2 ^ 48 + d.phys.val := by
  obtain ⟨⟨t, ht⟩, ⟨f, hf⟩, ⟨s, hs⟩, ⟨p, hp⟩⟩ := d
  simp only [pack, UInt64.toNat_or]
  rw [toNat_shl 62 (by decide) (by simp; omega), toNat_shl 56 (by decide) (by simp; omega),
    toNat_shl 48 (by decide) (by simp; omega), toNat_toUInt64 (by omega)]
  simp only [show (62 : UInt64).toNat = 62 from rfl, show (56 : UInt64).toNat = 56 from rfl,
    show (48 : UInt64).toNat = 48 from rfl]
  rw [Nat.or_assoc, Nat.or_assoc, mul_pow_or hp, mul_pow_or (a := f) (b := s * 2 ^ 48 + p) (by omega),
    mul_pow_or (a := t) (b := f * 2 ^ 56 + (s * 2 ^ 48 + p)) (by omega)]
  omega

theorem and_mask (x : UInt64) (n : Nat) (m : UInt64) (hm : m.toNat = 2 ^ n - 1) :
    (x &&& m).toNat = x.toNat % 2 ^ n := by
  rw [UInt64.toNat_and, hm, Nat.and_two_pow_sub_one_eq_mod]

theorem shr_mask (v : UInt64) (s : UInt64) (n : Nat) (m : UInt64) (hs : s.toNat < 64)
    (hm : m.toNat = 2 ^ n - 1) : ((v >>> s) &&& m).toNat = v.toNat / 2 ^ s.toNat % 2 ^ n := by
  rw [and_mask _ n m hm, UInt64.toNat_shiftRight, Nat.mod_eq_of_lt hs, Nat.shiftRight_eq_div_pow]

theorem unpack_tier (v : UInt64) : (unpack v).tier.val = v.toNat / 2 ^ 62 % 4 :=
  shr_mask v 62 2 3 (by decide) (by decide)

theorem unpack_flags (v : UInt64) : (unpack v).flags.val = v.toNat / 2 ^ 56 % 64 :=
  shr_mask v 56 6 0x3F (by decide) (by decide)

theorem unpack_slots (v : UInt64) : (unpack v).slots.val = v.toNat / 2 ^ 48 % 256 :=
  shr_mask v 48 8 0xFF (by decide) (by decide)

theorem unpack_phys (v : UInt64) : (unpack v).phys.val = v.toNat % 2 ^ 48 :=
  and_mask v 48 0xFFFFFFFFFFFF (by decide)

/-! ## Round trips -/

theorem unpack_pack (d : PageDesc) : unpack (pack d) = d := by
  have h := pack_toNat d
  obtain ⟨⟨t, ht⟩, ⟨f, hf⟩, ⟨s, hs⟩, ⟨p, hp⟩⟩ := d
  simp only at h
  have e1 := unpack_tier (pack ⟨⟨t, ht⟩, ⟨f, hf⟩, ⟨s, hs⟩, ⟨p, hp⟩⟩)
  have e2 := unpack_flags (pack ⟨⟨t, ht⟩, ⟨f, hf⟩, ⟨s, hs⟩, ⟨p, hp⟩⟩)
  have e3 := unpack_slots (pack ⟨⟨t, ht⟩, ⟨f, hf⟩, ⟨s, hs⟩, ⟨p, hp⟩⟩)
  have e4 := unpack_phys (pack ⟨⟨t, ht⟩, ⟨f, hf⟩, ⟨s, hs⟩, ⟨p, hp⟩⟩)
  rw [h] at e1 e2 e3 e4
  generalize unpack _ = u at e1 e2 e3 e4
  obtain ⟨⟨t', _⟩, ⟨f', _⟩, ⟨s', _⟩, ⟨p', _⟩⟩ := u
  simp only at e1 e2 e3 e4
  simp only [PageDesc.mk.injEq, Fin.mk.injEq]
  omega

theorem pack_unpack (v : UInt64) : pack (unpack v) = v := by
  apply UInt64.toNat.inj
  rw [pack_toNat, unpack_tier, unpack_flags, unpack_slots, unpack_phys]
  have := v.toNat_lt_size
  simp only [UInt64.size] at this
  omega

/-- The Python-facing pair: `pack_page_descriptor` succeeds exactly on in-range fields and
`unpack_page_descriptor` returns them in the order `(phys, tier, slot_count, flags)`. -/
theorem packChecked_spec (phys tier slots flags : Nat) :
    (tier < 4 ∧ flags < 64 ∧ slots < 256 ∧ phys < 2 ^ 48 →
      ∃ v, packChecked phys tier slots flags = some v ∧
        unpackTuple v = (phys, tier, slots, flags)) ∧
    (¬ (tier < 4 ∧ flags < 64 ∧ slots < 256 ∧ phys < 2 ^ 48) →
      packChecked phys tier slots flags = none) := by
  refine ⟨fun h => ⟨_, dite_eq_left h, ?_⟩, fun h => dite_eq_right h⟩
  simp only [unpackTuple, unpack_pack]

/-! ## Vectors (kernel-checked) -/

/-- page_table.py CPU check: `pack(5, 2, 2, 1) = 0x8102000000000005`. -/
theorem tv_pack_5_2_2_1 : packChecked 5 2 2 1 = some 0x8102000000000005 := by decide +kernel
/-- Map vector `0x85020123456789AB` = tier 2, flags 5, slot_count 2, phys `0x0123456789AB`. -/
theorem tv_unpack_85020123456789AB :
    unpackTuple 0x85020123456789AB = (0x0123456789AB, 2, 2, 5) := by decide +kernel
theorem tv_all_ones : unpackTuple 0xFFFFFFFFFFFFFFFF = (2 ^ 48 - 1, 3, 255, 63) := by decide +kernel
/-- A RAW block of 256 tokens does not fit (`LX-RKV-DESC-1`: `C_b ≤ 255`). -/
theorem tv_slots_256 : packChecked 0 TIER_RAW 256 0 = none := by decide +kernel
theorem tv_phys_2_48 : packChecked (2 ^ 48) 0 1 0 = none := by decide +kernel

/-! ## Registry -/

def LX_PT_DESC_1_stmt : Prop :=
  (∀ d : PageDesc, unpack (pack d) = d) ∧ ∀ v : UInt64, pack (unpack v) = v

theorem LX_PT_DESC_1 : LX_PT_DESC_1_stmt := ⟨unpack_pack, pack_unpack⟩

def LX_RKV_DESC_1_stmt : Prop :=
  ∀ phys tier slots flags : Nat, tier < 4 → flags < 64 → slots < 256 → phys < 2 ^ 48 →
    ∃ v, packChecked phys tier slots flags = some v ∧ unpackTuple v = (phys, tier, slots, flags)

theorem LX_RKV_DESC_1 : LX_RKV_DESC_1_stmt := fun p t s f ht hf hs hp =>
  (packChecked_spec p t s f).1 ⟨ht, hf, hs, hp⟩

theorem LX_RKV_DESC_1_nonvacuous :
    ∃ phys tier slots flags : Nat, tier < 4 ∧ flags < 64 ∧ slots < 256 ∧ phys < 2 ^ 48 :=
  ⟨5, TIER_COARSE_16, 32, FLAG_DUAL_SLOT, by decide, by decide, by decide, by decide⟩

open Lux.Registry in
def registry : List Entry := [
  { id := "LX-PT-DESC-1", decl := ``LX_PT_DESC_1, stmt? := ``LX_PT_DESC_1_stmt, status := .proved,
    source := "engine/page_table.py:22-58",
    note := "pack / unpack are the Python shifts and masks on UInt64; proved via Nat arithmetic \
      and omega (no bit-blasting). The refute role (docstring: atomic 64-bit write that also swaps a \
      res_tag) is left to Audit.Misc." },
  { id := "LX-RKV-DESC-1", decl := ``LX_RKV_DESC_1, stmt? := ``LX_RKV_DESC_1_stmt,
    nonvacuous? := ``LX_RKV_DESC_1_nonvacuous, status := .proved,
    source := "engine/page_table.py:32-58; torch_core/ragged_kv.py:667-669, 1071-1073, 1097-1099",
    note := "packChecked is pack_page_descriptor with its ValueError as none (packChecked_spec \
      also proves the none side); unpackTuple returns (phys, tier, slot_count, flags). \
      tv_slots_256: a RAW block needs C_b <= 255." }
]

end Lux.Exec.Descriptor

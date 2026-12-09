import Lux.Contract.Divergence
import Lux.Exec.Descriptor
import Lux.Registry.Types

/-!
# Byte-Engram hashing (`Lux.Exec.Engram.Hash`)

Core only (no Mathlib, Aeneas or `Lux.Rust`; `Lux.Check` (e) enforces it). Mirrors
`photon_r/core/byte_engram.py`:

- L72-75: `MERSENNE_61 = 2^61 - 1`, `DEFAULT_HASH_BASE = 1315423911` (fixed base, map D3), and the
  40-bit / 24-bit masks.
- L78-83 `poly_hash_utf8`: `acc = (acc * base + (byte + 1)) % P` over the bytes (`polyHashN`).
- L86-106 `rolling_hashes_utf8`: the first window by `polyHashN`, then
  `h = (h - out * base_pow) % P; h = (h * base + in) % P` with `base_pow = pow(base, w - 1, P)`
  (`rolling`). Python's `%` is non-negative; `slide` writes the subtraction as `h + (P - t)` with
  `t < P`, the form the Rust port uses (map BE-HASH-2).
- L135, 188, 202, 209, …: `fp40 = (h ^ (h >> 21)) & (2^40 - 1)`.
- L131-141 and L223-225: the 64-bit entry `(fp40 << 24) | bid` and its unpacking. `pack_entry_u64`
  rejects `bid ≥ 2^24`, but `seal` packs `shifted | bid` with no check, so a large `bid` spills into
  the fingerprint bits. `pack` carries that divergence (`DivId.sealBidRange`, map D2): `.fixed`
  rejects `bid ≥ 2^24`; `.python` packs every `bid < 2^64` (numpy's `uint64` conversion raises
  above that).

`prefixHashes` / `rollingGet` are the prefix-hash form of the same window hashes (O(1) per query).
Proofs work on the unreduced value `polyVal` and close the modular steps with `omega`.
-/

namespace Lux.Exec.Engram.Hash

open Lux.Contract.Divergence (Fixes DivId fixed python)

/-- `MERSENNE_61` (byte_engram.py:72). Its primality is `Lux.ExecProofs.Engram.P_prime`. -/
def P : Nat := 2 ^ 61 - 1

/-- `DEFAULT_HASH_BASE` (byte_engram.py:73). Fixed in v1.0 (map D3). -/
def BASE : Nat := 1315423911

theorem P_eq : P = 2305843009213693951 := rfl

theorem P_pos : 0 < P := by decide

/-- One step of `poly_hash_utf8`: `(acc * base + (byte + 1)) % P`. -/
def step (acc : Nat) (b : UInt8) : Nat := (acc * BASE + (b.toNat + 1)) % P

/-- `poly_hash_utf8(data)` with the default base (byte_engram.py:78-83). -/
def polyHashN (data : List UInt8) : Nat := data.foldl step 0

/-- `pow(base, window - 1, P)` with the subtraction of the leaving byte, then the entering byte
(byte_engram.py:101-104). `bp` is `BASE ^ (w - 1) % P`. -/
def slide (bp h : Nat) (out inn : UInt8) : Nat :=
  ((h + (P - (out.toNat + 1) * bp % P)) % P * BASE + (inn.toNat + 1)) % P

/-- Walks the (leaving, entering) byte pairs: emits the current hash, then slides. A `foldr` rather
than recursion (Lean compiles even structural recursion through a partial `_unsafe_rec`, which
`Lux.Check` (e) rejects). -/
def rollAux (bp : Nat) (ps : List (UInt8 × UInt8)) : Nat → List Nat :=
  ps.foldr (fun p k h => h :: k (slide bp h p.1 p.2)) fun h => [h]

/-- `rolling_hashes_utf8(data, w)` (byte_engram.py:86-106): `[]` when `w = 0` or the data is
shorter than `w`, else one hash per `w`-byte window. -/
def rolling (w : Nat) (data : List UInt8) : List Nat :=
  if w = 0 ∨ data.length < w then [] else
    rollAux (BASE ^ (w - 1) % P) (data.zip (data.drop w)) (polyHashN (data.take w))

/-- Prefix hashes `pre[i] = polyHashN (data.take i)`, `i = 0 … len`. -/
def prefixAux (data : List UInt8) : Nat → List Nat :=
  data.foldr (fun b k h => h :: k (step h b)) fun h => [h]

def prefixHashes (data : List UInt8) : List Nat := prefixAux data 0

/-- Hash of `data[i:j]` from the prefix hashes: `pre[j] - pre[i] · BASE^(j-i)` mod `P`. -/
def rollingGet (pre : List Nat) (i j : Nat) : Nat :=
  (pre.getD j 0 + (P - pre.getD i 0 * (BASE ^ (j - i) % P) % P)) % P

/-- `(h ^ (h >> 21)) & FINGERPRINT_MASK_40` (byte_engram.py:135). -/
def fp40 (h : Nat) : Nat := (h ^^^ (h >>> 21)) &&& (2 ^ 40 - 1)

/-- `(fp << 24) | bid` on `u64` (byte_engram.py:136, 223-225). -/
def packRaw (fp bid : Nat) : UInt64 := (fp.toUInt64 <<< 24) ||| bid.toUInt64

/-- The packing in `seal`. `.fixed` rejects `bid ≥ 2^24` (`none`, map D2); `.python` packs any
`bid < 2^64` and lets it spill into the fingerprint bits. -/
def pack (fixes : Fixes) (fp bid : Nat) : Option UInt64 :=
  if bid < (if fixes .sealBidRange then 2 ^ 24 else 2 ^ 64) then some (packRaw fp bid) else none

/-- `pack_entry_u64(fingerprint_61, block_id)` (byte_engram.py:131-136): the range check is already
there in Python, so it is the fixed packing in both variants. -/
def packEntry (h bid : Nat) : Option UInt64 := pack fixed (fp40 h) bid

/-- `unpack_entry_u64(packed) = ((packed >> 24) & MASK40, packed & MASK24)` (byte_engram.py:139-141). -/
def unpack (v : UInt64) : Nat × Nat :=
  (((v >>> 24) &&& 0xFFFFFFFFFF).toNat, (v &&& 0xFFFFFF).toNat)

/-! ## The unreduced value -/

/-- `Σ (b_i + 1) · BASE^(n-1-i)` without the modulus. -/
def raw (acc : Nat) (b : UInt8) : Nat := acc * BASE + (b.toNat + 1)

def polyVal (data : List UInt8) : Nat := data.foldl raw 0

theorem step_mod (a : Nat) (b : UInt8) : step (a % P) b = raw a b % P := by
  simp only [step, raw]
  rw [Nat.add_mod, Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, ← Nat.add_mod]

theorem foldl_step_mod (data : List UInt8) (a : Nat) :
    data.foldl step (a % P) = data.foldl raw a % P := by
  induction data generalizing a with
  | nil => rfl
  | cons b bs ih => simp only [List.foldl_cons]; rw [step_mod, ih]

theorem polyHashN_eq_polyVal (data : List UInt8) : polyHashN data = polyVal data % P := by
  unfold polyHashN polyVal; simpa using foldl_step_mod data 0

theorem foldl_raw (ys : List UInt8) (a : Nat) :
    ys.foldl raw a = a * BASE ^ ys.length + ys.foldl raw 0 := by
  induction ys generalizing a with
  | nil => simp
  | cons y ys ih =>
    simp only [List.foldl_cons, List.length_cons]
    rw [ih, ih (raw 0 y)]
    simp only [raw, Nat.pow_succ, Nat.zero_mul, Nat.zero_add, Nat.add_mul, Nat.mul_assoc,
      Nat.add_assoc, Nat.mul_comm BASE]

theorem polyVal_append (xs ys : List UInt8) :
    polyVal (xs ++ ys) = polyVal xs * BASE ^ ys.length + polyVal ys := by
  simp only [polyVal, List.foldl_append]
  exact foldl_raw ys _

theorem polyVal_cons (x : UInt8) (m : List UInt8) :
    polyVal (x :: m) = (x.toNat + 1) * BASE ^ m.length + polyVal m := by
  have := polyVal_append [x] m
  simpa [polyVal, raw] using this

/-- Removing the leading term: `(a + v) mod P` minus `a mod P` is `v mod P`. -/
theorem sub_mod_P (a v t : Nat) (ht : t = a % P) :
    ((a + v) % P + (P - t)) % P = v % P := by
  rw [P_eq] at *; omega

theorem polyHashN_lt (data : List UInt8) : polyHashN data < P := by
  rw [polyHashN_eq_polyVal]; exact Nat.mod_lt _ P_pos

/-! ## Rolling hashes -/

/-- One slide: dropping `x` and appending `y` to a window of `m.length + 1` bytes. -/
theorem slide_cons (x y : UInt8) (m : List UInt8) (bp : Nat) (hbp : bp = BASE ^ m.length % P) :
    slide bp (polyHashN (x :: m)) x y = polyHashN (m ++ [y]) := by
  subst hbp
  rw [polyHashN_eq_polyVal, polyHashN_eq_polyVal, polyVal_cons, polyVal_append]
  unfold slide
  rw [sub_mod_P _ _ _ (by rw [Nat.mul_mod_mod])]
  simp [polyVal, raw, Nat.add_mod, Nat.mul_mod]

theorem rollAux_eq (w : Nat) (hw : 0 < w) :
    ∀ d : List UInt8, w ≤ d.length →
      rollAux (BASE ^ (w - 1) % P) (d.zip (d.drop w)) (polyHashN (d.take w)) =
        (List.range (d.length - w + 1)).map fun k => polyHashN ((d.drop k).take w)
  | [], h => by simp at h; omega
  | x :: d, h => by
    obtain ⟨w', rfl⟩ : ∃ w', w = w' + 1 := ⟨w - 1, by omega⟩
    simp only [List.length_cons, Nat.add_sub_cancel] at h ⊢
    simp only [List.drop_succ_cons, List.take_succ_cons]
    by_cases hd : w' + 1 ≤ d.length
    · obtain ⟨y, ys, hy⟩ : ∃ y ys, d.drop w' = y :: ys := by
        cases hc : d.drop w' with
        | nil => simp at hc; omega
        | cons y ys => exact ⟨y, ys, rfl⟩
      have hys : ys = d.drop (w' + 1) := by
        have := congrArg List.tail hy
        simp only [List.tail_drop, List.tail_cons] at this
        exact this.symm
      have hnext : d.take (w' + 1) = d.take w' ++ [y] := by
        rw [List.take_add, hy]; rfl
      have hs : slide (BASE ^ w' % P) (polyHashN (x :: d.take w')) x y = polyHashN (d.take (w' + 1)) := by
        rw [slide_cons x y _ _ (by rw [List.length_take, Nat.min_eq_left (by omega)]), hnext]
      rw [hy, List.zip_cons_cons]
      show _ :: rollAux _ _ _ = _
      have ih := rollAux_eq (w' + 1) hw d hd
      simp only [Nat.add_sub_cancel] at ih
      rw [hs, hys, ih, show d.length + 1 - (w' + 1) + 1 = (d.length - (w' + 1) + 1) + 1 by omega]
      conv => rhs; rw [List.range_succ_eq_map, List.map_cons, List.map_map]
      rfl
    · have hdrop : d.drop w' = [] := by simp; omega
      rw [hdrop, List.zip_nil_right]
      show [_] = _
      rw [show d.length + 1 - (w' + 1) + 1 = 1 by omega]
      simp

/-- `rolling_hashes_utf8` returns `polyHashN` of every `w`-byte window, in order. -/
theorem rolling_eq (w : Nat) (data : List UInt8) (hw : 0 < w) (hn : w ≤ data.length) :
    rolling w data = (List.range (data.length - w + 1)).map fun k => polyHashN ((data.drop k).take w) := by
  unfold rolling
  rw [ite_eq_right (by omega)]
  exact rollAux_eq w hw data hn

theorem rolling_length (w : Nat) (data : List UInt8) :
    (rolling w data).length = if 0 < w ∧ w ≤ data.length then data.length - w + 1 else 0 := by
  by_cases h : 0 < w ∧ w ≤ data.length
  · rw [ite_eq_left h, rolling_eq w data h.1 h.2]; simp
  · rw [ite_eq_right h]; unfold rolling; rw [ite_eq_left (by omega)]; rfl

theorem rolling_get (w : Nat) (data : List UInt8) (k : Nat) (hw : 0 < w)
    (hk : k + w ≤ data.length) : (rolling w data)[k]? = some (polyHashN ((data.drop k).take w)) := by
  rw [rolling_eq w data hw (by omega)]
  simp [List.getElem?_map, List.getElem?_range (show k < data.length - w + 1 by omega)]

/-! ## Prefix hashes -/

theorem prefixAux_getD (data : List UInt8) (h i : Nat) (hi : i ≤ data.length) :
    (prefixAux data h).getD i 0 = (data.take i).foldl step h := by
  induction data generalizing h i with
  | nil => simp at hi; subst hi; rfl
  | cons b bs ih =>
    cases i with
    | zero => rfl
    | succ i =>
      simp only [List.length_cons] at hi
      show (h :: prefixAux bs (step h b)).getD (i + 1) 0 = _
      simp only [List.getD_cons_succ, List.take_succ_cons, List.foldl_cons]
      exact ih _ i (by omega)

theorem prefixHashes_getD (data : List UInt8) (i : Nat) (hi : i ≤ data.length) :
    (prefixHashes data).getD i 0 = polyHashN (data.take i) :=
  prefixAux_getD data 0 i hi

/-- `rollingGet` on the prefix hashes is the hash of `data[i:j]`. -/
theorem rollingGet_eq (data : List UInt8) (i j : Nat) (hij : i ≤ j) (hj : j ≤ data.length) :
    rollingGet (prefixHashes data) i j = polyHashN ((data.drop i).take (j - i)) := by
  unfold rollingGet
  rw [prefixHashes_getD data j hj, prefixHashes_getD data i (by omega)]
  have hsplit : data.take j = data.take i ++ (data.drop i).take (j - i) := by
    rw [← List.take_add]; congr 1; omega
  have hlen : ((data.drop i).take (j - i)).length = j - i := by simp; omega
  rw [polyHashN_eq_polyVal (data.take j), hsplit, polyVal_append, hlen, polyHashN_eq_polyVal,
    polyHashN_eq_polyVal]
  exact sub_mod_P _ _ _ (by rw [Nat.mod_mul_mod, Nat.mul_mod_mod])

/-! ## Fingerprints and packing -/

theorem fp40_lt (h : Nat) : fp40 h < 2 ^ 40 := by
  unfold fp40; rw [Nat.and_two_pow_sub_one_eq_mod]; exact Nat.mod_lt _ (Nat.two_pow_pos _)

open Lux.Exec.Descriptor (mul_pow_or toNat_toUInt64 toNat_shl and_mask shr_mask) in
theorem packRaw_toNat {fp bid : Nat} (hfp : fp < 2 ^ 40) (hb : bid < 2 ^ 24) :
    (packRaw fp bid).toNat = fp * 2 ^ 24 + bid := by
  simp only [packRaw, UInt64.toNat_or]
  rw [toNat_shl 24 (by decide) (by simp; omega), toNat_toUInt64 (by omega)]
  simp only [show (24 : UInt64).toNat = 24 from rfl]
  rw [mul_pow_or hb]

open Lux.Exec.Descriptor (and_mask shr_mask) in
theorem unpack_toNat (v : UInt64) : unpack v = (v.toNat / 2 ^ 24 % 2 ^ 40, v.toNat % 2 ^ 24) := by
  simp only [unpack, Prod.mk.injEq]
  exact ⟨shr_mask v 24 40 0xFFFFFFFFFF (by decide) (by decide), and_mask v 24 0xFFFFFF (by decide)⟩

theorem unpack_pack {fp bid : Nat} (hfp : fp < 2 ^ 40) (hb : bid < 2 ^ 24) :
    unpack (packRaw fp bid) = (fp, bid) := by
  rw [unpack_toNat, packRaw_toNat hfp hb, Prod.mk.injEq]; omega

/-- The fixed packing succeeds exactly below `2^24` and then round-trips. -/
theorem pack_fixed (fp bid : Nat) :
    pack fixed fp bid = if bid < 2 ^ 24 then some (packRaw fp bid) else none := rfl

theorem pack_python (fp bid : Nat) :
    pack python fp bid = if bid < 2 ^ 64 then some (packRaw fp bid) else none := rfl

theorem pack_fixed_spec (fp bid : Nat) (hfp : fp < 2 ^ 40) :
    (bid < 2 ^ 24 → ∃ v, pack fixed fp bid = some v ∧ unpack v = (fp, bid)) ∧
      (2 ^ 24 ≤ bid → pack fixed fp bid = none) := by
  rw [pack_fixed]
  refine ⟨fun hb => ⟨_, ite_eq_left hb, unpack_pack hfp hb⟩, fun hb => ite_eq_right (by omega)⟩

/-! ## Vectors (kernel-checked) -/

theorem tv_polyHash_empty : polyHashN [] = 0 := rfl
/-- `poly_hash_utf8(b"\x00") = 1` and `poly_hash_utf8(b"a") = 98`. -/
theorem tv_polyHash_1 : polyHashN [0] = 1 ∧ polyHashN [97] = 98 := by decide
/-- `poly_hash_utf8(b"ab") = 98 · 1315423911 + 99`. -/
theorem tv_polyHash_ab : polyHashN [97, 98] = 128911543377 := by decide
theorem tv_fp40 : fp40 (2 ^ 61 - 2) = 1 := by decide
theorem tv_pack : packRaw 1 5 = 0x1000005 ∧ unpack 0x1000005 = (1, 5) := by decide
/-- The divergence: `bid = 2^24 + 5` is rejected by `.fixed` and aliases `fp + 1` under `.python`. -/
theorem tv_pack_alias :
    pack fixed 4 (2 ^ 24 + 5) = none ∧ (pack python 4 (2 ^ 24 + 5)).map unpack = some (5, 5) := by
  decide

/-! ## Registry -/

def BE_HASH_2_stmt : Prop :=
  (∀ (w : Nat) (data : List UInt8), 0 < w → w ≤ data.length →
      rolling w data = (List.range (data.length - w + 1)).map fun k => polyHashN ((data.drop k).take w)) ∧
    (∀ (w : Nat) (data : List UInt8),
      (rolling w data).length = if 0 < w ∧ w ≤ data.length then data.length - w + 1 else 0) ∧
    ∀ (data : List UInt8) (i j : Nat), i ≤ j → j ≤ data.length →
      rollingGet (prefixHashes data) i j = polyHashN ((data.drop i).take (j - i))

theorem BE_HASH_2 : BE_HASH_2_stmt := ⟨rolling_eq, rolling_length, rollingGet_eq⟩

theorem BE_HASH_2_nonvacuous :
    ∃ (w : Nat) (data : List UInt8), 0 < w ∧ w ≤ data.length := ⟨1, [0], by decide, by decide⟩

def BE_PACK_1_stmt : Prop :=
  (∀ fp bid : Nat, fp < 2 ^ 40 → bid < 2 ^ 24 → unpack (packRaw fp bid) = (fp, bid)) ∧
    ∀ fp bid : Nat, fp < 2 ^ 40 →
      (bid < 2 ^ 24 → ∃ v, pack fixed fp bid = some v ∧ unpack v = (fp, bid)) ∧
        (2 ^ 24 ≤ bid → pack fixed fp bid = none)

theorem BE_PACK_1 : BE_PACK_1_stmt :=
  ⟨fun _ _ hfp hb => unpack_pack hfp hb, fun fp bid hfp => pack_fixed_spec fp bid hfp⟩

theorem BE_PACK_1_nonvacuous : ∃ fp bid : Nat, fp < 2 ^ 40 ∧ bid < 2 ^ 24 :=
  ⟨1, 5, by decide, by decide⟩

open Lux.Registry in
def registry : List Entry := [
  { id := "BE-HASH-1", decl := ``polyHashN, status := .exec,
    source := "core/byte_engram.py:78-83",
    note := "poly_hash_utf8 with the default base: foldl of (acc * BASE + (b + 1)) % P over the bytes. \
      The ZMod P statement (prove role) is Lux.ExecProofs.Engram." },
  { id := "BE-HASH-2", decl := ``BE_HASH_2, stmt? := ``BE_HASH_2_stmt,
    nonvacuous? := ``BE_HASH_2_nonvacuous, status := .proved,
    source := "core/byte_engram.py:86-106",
    note := "rolling is the Python recurrence with the subtraction written h + (P - t), t < P (the Rust \
      form); rolling_eq / rolling_get: every entry is polyHashN of its window; rolling_length; \
      rollingGet_eq: the prefix-hash query gives the same window hash. Core arithmetic and omega only." },
  { id := "BE-PACK-1", decl := ``BE_PACK_1, stmt? := ``BE_PACK_1_stmt,
    nonvacuous? := ``BE_PACK_1_nonvacuous, status := .proved,
    source := "core/byte_engram.py:131-141, 215-229",
    note := "unpack_pack for fp < 2^40, bid < 2^24 (Nat arithmetic, no bit-blasting), and the fixed \
      packing rejects bid >= 2^24 (DivId.sealBidRange, D2). The refute role (Python seal aliases \
      bid = 2^24 + 5, see tv_pack_alias) is left to Audit.Engram." }
]

end Lux.Exec.Engram.Hash

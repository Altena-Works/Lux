import Lux.Exec.Float
import Lux.Registry.Types

/-!
# KV quantization: `k8v4` and TurboQuant bit packing (`Lux.Exec.Quant`)

Core only (no Mathlib, Aeneas or `Lux.Rust`; `Lux.Check` (e) enforces it). No function here
recurses (Lean compiles even structural recursion through a partial `_unsafe_rec`, which
`Lux.Check` (e) rejects).

**Bit packing.** `packList k enc` puts `k` codes in each byte and `unpackList k dec` reads them
back; `unpackList_packList` / `packList_unpackList` reduce a round trip to one byte, which
`decide +kernel` checks over every byte value. The byte functions copy the Python expressions:

| layout | codes per byte | Python |
|---|---|---|
| `k8v4` int4 | 2, `u = q + 8`, masked | `giant/kv_quant_stream.py:109-111` (pack), `118-119` (unpack) |
| TQ 4-bit | 2 | `torch_core/turboquant_kv.py:204-206, 239-241` (pack), `150` (`idx4`) |
| TQ 3-bit + QJL | 2 nibbles `(m & 7) << 1 \| (s & 1)` | `208-212` (pack), `161-164` (LUT) |
| TQ 2-bit | 4 | `216-219, 243-246` (pack), `148` (`idx2`) |
| TQ QJL 1-bit | 8 | `220-230` (pack), `152` (`bits1`) |

Element `t` of a byte is bits `[w·t, w·t + w)`: the even element is the low nibble.

**k8v4 quantization** (`kv_quant_stream.py:83-123`, map D11). `quantGroup` follows the torch CPU
ops exactly: `amax = max |x|` (exact), `clamp(min = 1e-8)` against the f32 value of `1e-8`, the
f32 quotient `amax / 127` (or `/ 7`), its f16 rounding (`Lux.Exec.Float.f32BitsToF16Bits`), then
`round_half_even(f32(x / scale))` clamped to `[-127, 127]` (or `[-7, 7]`). `ratToF32Bits` is RNE
to binary32 on exact rationals (subnormals and overflow included). D11: a group whose scale rounds
to `0` gets codes `0` and scale `0` (torch gives `±127` / NaN codes there, but `q·0 = 0`, so the
vectors compare dequantized values for those groups); an infinite scale is rejected (`none`), and
so is a non-finite input (torch propagates a NaN into the scale).
-/

namespace Lux.Exec.Quant

open Lux.Exec.Float (f32BitsToF16Bits roundTiesEvenInt)

/-! ## Generic packing -/

/-- Byte `j` is `enc` of the codes `k·j, …, k·j + k - 1` (a trailing partial byte is dropped;
the callers require `k ∣ length`). -/
def packList (k : Nat) (enc : (Nat → Nat) → UInt8) (xs : List Nat) : List UInt8 :=
  (List.range (xs.length / k)).map fun j => enc fun t => xs.getD (k * j + t) 0

/-- Code `i` is element `i % k` of byte `i / k`. -/
def unpackList (k : Nat) (dec : UInt8 → Nat → Nat) (bs : List UInt8) : List Nat :=
  (List.range (k * bs.length)).map fun i => dec (bs.getD (i / k) 0) (i % k)

/-- Element `t` of width `w`: `(b >> (w·t)) & (2^w - 1)`. -/
def field (w : Nat) (b : UInt8) (t : Nat) : Nat :=
  ((b >>> (w * t).toUInt8) &&& (2 ^ w - 1).toUInt8).toNat

theorem getD_map_range {α : Type} (n : Nat) (f : Nat → α) (i : Nat) (d : α) (h : i < n) :
    ((List.range n).map f).getD i d = f i := by
  simp [List.getD_eq_getElem?_getD, h]

theorem unpackList_packList {k B : Nat} {enc : (Nat → Nat) → UInt8} {dec : UInt8 → Nat → Nat}
    (hk : 0 < k) (hB : 0 < B)
    (hed : ∀ g : Nat → Nat, (∀ t, t < k → g t < B) → ∀ t, t < k → dec (enc g) t = g t)
    (xs : List Nat) (hx : ∀ x ∈ xs, x < B) (hlen : xs.length % k = 0) :
    unpackList k dec (packList k enc xs) = xs := by
  have hkl : k * (xs.length / k) = xs.length := Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hlen)
  apply List.ext_getElem
  · simp [unpackList, packList, hkl]
  · intro i h1 h2
    simp only [unpackList, packList, List.getElem_map, List.getElem_range, List.length_map,
      List.length_range]
    have hj : i / k < xs.length / k := by
      apply Nat.div_lt_of_lt_mul; rw [hkl]; exact h2
    rw [getD_map_range _ _ _ _ hj]
    rw [hed _ ?_ (i % k) (Nat.mod_lt _ hk)]
    · rw [Nat.div_add_mod]; simp [List.getD_eq_getElem?_getD, h2]
    · intro t _
      rw [List.getD_eq_getElem?_getD]
      cases h : xs[k * (i / k) + t]? with
      | none => exact hB
      | some v => exact hx v (List.mem_of_getElem? h)

theorem packList_unpackList {k : Nat} {enc : (Nat → Nat) → UInt8} {dec : UInt8 → Nat → Nat}
    (hk : 0 < k) (hde : ∀ (b : UInt8) (g : Nat → Nat), (∀ t, t < k → g t = dec b t) → enc g = b)
    (bs : List UInt8) : packList k enc (unpackList k dec bs) = bs := by
  apply List.ext_getElem
  · simp [packList, unpackList, Nat.mul_div_cancel_left _ hk]
  · intro j h1 h2
    simp only [packList, List.getElem_map, List.getElem_range]
    apply hde
    intro t ht
    simp only [unpackList]
    rw [getD_map_range _ _ _ _ (by
      have : j + 1 ≤ bs.length := h2
      have := Nat.mul_le_mul_left k this
      rw [Nat.mul_add, Nat.mul_one] at this; omega)]
    have e1 : (k * j + t) / k = j := by
      rw [Nat.add_comm, Nat.add_mul_div_left _ _ hk, Nat.div_eq_of_lt ht, Nat.zero_add]
    have e2 : (k * j + t) % k = t := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ht]
    rw [e1, e2]
    simp [List.getD_eq_getElem?_getD, h2]

/-- A byte from its value. -/
theorem uint8_cases (P : UInt8 → Prop) (h : ∀ n : Fin 256, P (UInt8.ofNat n)) (b : UInt8) : P b := by
  have := h ⟨b.toNat, b.toNat_lt_size⟩
  simpa using this

/-! ## Byte layouts -/

/-- `(u0 & 0x0F) | ((u1 & 0x0F) << 4)` (kv_quant_stream.py:111). -/
def k8v4Byte (u0 u1 : Nat) : UInt8 :=
  (u0.toUInt8 &&& (0x0F : UInt8)) ||| ((u1.toUInt8 &&& (0x0F : UInt8)) <<< (4 : UInt8))

/-- `x0 | (x1 << 4)` (turboquant_kv.py:206, 241). -/
def tq4Byte (x0 x1 : Nat) : UInt8 := x0.toUInt8 ||| (x1.toUInt8 <<< 4)

/-- `x0 | (x1 << 2) | (x2 << 4) | (x3 << 6)` (turboquant_kv.py:218, 245). -/
def tq2Byte (x0 x1 x2 x3 : Nat) : UInt8 :=
  x0.toUInt8 ||| (x1.toUInt8 <<< 2) ||| (x2.toUInt8 <<< 4) ||| (x3.toUInt8 <<< 6)

/-- `Σ_j b_j << j` (turboquant_kv.py:221-230). -/
def qjlByte (b0 b1 b2 b3 b4 b5 b6 b7 : Nat) : UInt8 :=
  b0.toUInt8 ||| (b1.toUInt8 <<< 1) ||| (b2.toUInt8 <<< 2) ||| (b3.toUInt8 <<< 3) |||
    (b4.toUInt8 <<< 4) ||| (b5.toUInt8 <<< 5) ||| (b6.toUInt8 <<< 6) ||| (b7.toUInt8 <<< 7)

/-- The joint nibble `((m & 7) << 1) | (s & 1)` (turboquant_kv.py:210). -/
def nib3 (m s : Nat) : Nat := (((m.toUInt8 &&& 7) <<< 1) ||| (s.toUInt8 &&& 1)).toNat

theorem k8v4Byte_field : ∀ a b : Fin 16,
    field 4 (k8v4Byte a b) 0 = a ∧ field 4 (k8v4Byte a b) 1 = b := by decide +kernel
theorem k8v4Byte_of_field : ∀ n : Fin 256,
    k8v4Byte (field 4 (UInt8.ofNat n) 0) (field 4 (UInt8.ofNat n) 1) = UInt8.ofNat n := by
  decide +kernel
theorem tq4Byte_field : ∀ a b : Fin 16,
    field 4 (tq4Byte a b) 0 = a ∧ field 4 (tq4Byte a b) 1 = b := by decide +kernel
theorem tq4Byte_of_field : ∀ n : Fin 256,
    tq4Byte (field 4 (UInt8.ofNat n) 0) (field 4 (UInt8.ofNat n) 1) = UInt8.ofNat n := by
  decide +kernel
theorem tq2Byte_field : ∀ a b c d : Fin 4,
    field 2 (tq2Byte a b c d) 0 = a ∧ field 2 (tq2Byte a b c d) 1 = b ∧
      field 2 (tq2Byte a b c d) 2 = c ∧ field 2 (tq2Byte a b c d) 3 = d := by decide +kernel
theorem tq2Byte_of_field : ∀ n : Fin 256,
    tq2Byte (field 2 (UInt8.ofNat n) 0) (field 2 (UInt8.ofNat n) 1) (field 2 (UInt8.ofNat n) 2)
      (field 2 (UInt8.ofNat n) 3) = UInt8.ofNat n := by decide +kernel
theorem qjlByte_field : ∀ a0 a1 a2 a3 a4 a5 a6 a7 : Fin 2,
    field 1 (qjlByte a0 a1 a2 a3 a4 a5 a6 a7) 0 = a0 ∧ field 1 (qjlByte a0 a1 a2 a3 a4 a5 a6 a7) 1 = a1 ∧
    field 1 (qjlByte a0 a1 a2 a3 a4 a5 a6 a7) 2 = a2 ∧ field 1 (qjlByte a0 a1 a2 a3 a4 a5 a6 a7) 3 = a3 ∧
    field 1 (qjlByte a0 a1 a2 a3 a4 a5 a6 a7) 4 = a4 ∧ field 1 (qjlByte a0 a1 a2 a3 a4 a5 a6 a7) 5 = a5 ∧
    field 1 (qjlByte a0 a1 a2 a3 a4 a5 a6 a7) 6 = a6 ∧ field 1 (qjlByte a0 a1 a2 a3 a4 a5 a6 a7) 7 = a7 := by
  decide +kernel
theorem qjlByte_of_field : ∀ n : Fin 256,
    qjlByte (field 1 (UInt8.ofNat n) 0) (field 1 (UInt8.ofNat n) 1) (field 1 (UInt8.ofNat n) 2)
      (field 1 (UInt8.ofNat n) 3) (field 1 (UInt8.ofNat n) 4) (field 1 (UInt8.ofNat n) 5)
      (field 1 (UInt8.ofNat n) 6) (field 1 (UInt8.ofNat n) 7) = UInt8.ofNat n := by decide +kernel
/-- The joint nibble is a bijection `[0, 8) × [0, 2) → [0, 16)`; LUT: `m = n >> 1`, `s = n & 1`. -/
theorem nib3_split : ∀ (m : Fin 8) (s : Fin 2), nib3 m s < 16 ∧ nib3 m s >>> 1 = m ∧ nib3 m s &&& 1 = s := by
  decide +kernel
theorem nib3_of_split : ∀ n : Fin 16, nib3 (n.val >>> 1) (n.val &&& 1) = n.val := by decide +kernel

/-! ## Layout round trips -/

def k8v4Enc (g : Nat → Nat) : UInt8 := k8v4Byte (g 0) (g 1)
def tq4Enc (g : Nat → Nat) : UInt8 := tq4Byte (g 0) (g 1)
def tq2Enc (g : Nat → Nat) : UInt8 := tq2Byte (g 0) (g 1) (g 2) (g 3)
def qjlEnc (g : Nat → Nat) : UInt8 := qjlByte (g 0) (g 1) (g 2) (g 3) (g 4) (g 5) (g 6) (g 7)

theorem k8v4_hed (g : Nat → Nat) (hg : ∀ t, t < 2 → g t < 16) :
    ∀ t, t < 2 → field 4 (k8v4Enc g) t = g t := by
  have h := k8v4Byte_field ⟨g 0, hg 0 (by decide)⟩ ⟨g 1, hg 1 (by decide)⟩
  intro t ht
  match t, ht with
  | 0, _ => exact h.1
  | 1, _ => exact h.2

theorem k8v4_hde (b : UInt8) (g : Nat → Nat) (hg : ∀ t, t < 2 → g t = field 4 b t) :
    k8v4Enc g = b := by
  simp only [k8v4Enc, hg 0 (by decide), hg 1 (by decide)]
  exact uint8_cases (fun b => k8v4Byte (field 4 b 0) (field 4 b 1) = b) k8v4Byte_of_field b

theorem tq4_hed (g : Nat → Nat) (hg : ∀ t, t < 2 → g t < 16) :
    ∀ t, t < 2 → field 4 (tq4Enc g) t = g t := by
  have h := tq4Byte_field ⟨g 0, hg 0 (by decide)⟩ ⟨g 1, hg 1 (by decide)⟩
  intro t ht
  match t, ht with
  | 0, _ => exact h.1
  | 1, _ => exact h.2

theorem tq4_hde (b : UInt8) (g : Nat → Nat) (hg : ∀ t, t < 2 → g t = field 4 b t) :
    tq4Enc g = b := by
  simp only [tq4Enc, hg 0 (by decide), hg 1 (by decide)]
  exact uint8_cases (fun b => tq4Byte (field 4 b 0) (field 4 b 1) = b) tq4Byte_of_field b

theorem tq2_hed (g : Nat → Nat) (hg : ∀ t, t < 4 → g t < 4) :
    ∀ t, t < 4 → field 2 (tq2Enc g) t = g t := by
  have h := tq2Byte_field ⟨g 0, hg 0 (by decide)⟩ ⟨g 1, hg 1 (by decide)⟩ ⟨g 2, hg 2 (by decide)⟩
    ⟨g 3, hg 3 (by decide)⟩
  intro t ht
  match t, ht with
  | 0, _ => exact h.1
  | 1, _ => exact h.2.1
  | 2, _ => exact h.2.2.1
  | 3, _ => exact h.2.2.2

theorem tq2_hde (b : UInt8) (g : Nat → Nat) (hg : ∀ t, t < 4 → g t = field 2 b t) :
    tq2Enc g = b := by
  simp only [tq2Enc, hg 0 (by decide), hg 1 (by decide), hg 2 (by decide), hg 3 (by decide)]
  exact uint8_cases (fun b => tq2Byte (field 2 b 0) (field 2 b 1) (field 2 b 2) (field 2 b 3) = b)
    tq2Byte_of_field b

theorem qjl_hed (g : Nat → Nat) (hg : ∀ t, t < 8 → g t < 2) :
    ∀ t, t < 8 → field 1 (qjlEnc g) t = g t := by
  have h := qjlByte_field ⟨g 0, hg 0 (by decide)⟩ ⟨g 1, hg 1 (by decide)⟩ ⟨g 2, hg 2 (by decide)⟩
    ⟨g 3, hg 3 (by decide)⟩ ⟨g 4, hg 4 (by decide)⟩ ⟨g 5, hg 5 (by decide)⟩
    ⟨g 6, hg 6 (by decide)⟩ ⟨g 7, hg 7 (by decide)⟩
  intro t ht
  match t, ht with
  | 0, _ => exact h.1
  | 1, _ => exact h.2.1
  | 2, _ => exact h.2.2.1
  | 3, _ => exact h.2.2.2.1
  | 4, _ => exact h.2.2.2.2.1
  | 5, _ => exact h.2.2.2.2.2.1
  | 6, _ => exact h.2.2.2.2.2.2.1
  | 7, _ => exact h.2.2.2.2.2.2.2

theorem qjl_hde (b : UInt8) (g : Nat → Nat) (hg : ∀ t, t < 8 → g t = field 1 b t) :
    qjlEnc g = b := by
  simp only [qjlEnc, hg 0 (by decide), hg 1 (by decide), hg 2 (by decide), hg 3 (by decide),
    hg 4 (by decide), hg 5 (by decide), hg 6 (by decide), hg 7 (by decide)]
  exact uint8_cases (fun b => qjlByte (field 1 b 0) (field 1 b 1) (field 1 b 2) (field 1 b 3)
    (field 1 b 4) (field 1 b 5) (field 1 b 6) (field 1 b 7) = b) qjlByte_of_field b

theorem field_lt (w : Nat) (hw : w ≤ 8) (b : UInt8) (t : Nat) : field w b t < 2 ^ w := by
  unfold field
  rw [UInt8.toNat_and]
  apply Nat.and_lt_two_pow
  have h1 : 2 ^ w ≤ 2 ^ 8 := Nat.pow_le_pow_right (by decide) hw
  have h2 : 0 < 2 ^ w := Nat.two_pow_pos w
  simp only [Nat.toUInt8, UInt8.toNat_ofNat']
  omega

/-! ### k8v4 int4 (`+8` offset, even element in the low nibble) -/

/-- The stored nibble `q + 8` of an int4 code. -/
def u4 (q : Int) : Nat := (q + 8).toNat

/-- `_quant_sym_int4_packed`'s packing of the codes of a row (flattened last dim). -/
def packI4 (qs : List Int) : List UInt8 := packList 2 k8v4Enc (qs.map u4)

/-- `_dequant_sym_int4_packed`'s unpacking: `lo = (p & 0xF) - 8`, `hi = ((p >> 4) & 0xF) - 8`. -/
def unpackI4 (bs : List UInt8) : List Int :=
  (unpackList 2 (field 4) bs).map fun (u : Nat) => (u : Int) - 8

theorem unpackI4_packI4 (qs : List Int) (hq : ∀ q ∈ qs, -8 ≤ q ∧ q ≤ 7)
    (he : qs.length % 2 = 0) : unpackI4 (packI4 qs) = qs := by
  unfold unpackI4 packI4
  rw [unpackList_packList (B := 16) (by decide) (by decide) k8v4_hed _ ?_ (by simpa using he)]
  · rw [List.map_map]
    conv => rhs; rw [← List.map_id qs]
    apply List.map_congr_left
    intro q hq'
    have := hq q hq'
    simp only [Function.comp, u4, id]
    omega
  · intro x hx
    simp only [List.mem_map] at hx
    obtain ⟨q, hq', rfl⟩ := hx
    have := hq q hq'
    simp only [u4]
    omega

theorem packI4_unpackI4 (bs : List UInt8) : packI4 (unpackI4 bs) = bs := by
  unfold unpackI4 packI4
  rw [List.map_map]
  have : (u4 ∘ fun u : Nat => (u : Int) - 8) = id := by
    funext u; simp only [Function.comp, u4, id]; omega
  rw [this, List.map_id]
  exact packList_unpackList (by decide) k8v4_hde bs

/-! ### TurboQuant -/

def packTq4 (xs : List Nat) : List UInt8 := packList 2 tq4Enc xs
def unpackTq4 (bs : List UInt8) : List Nat := unpackList 2 (field 4) bs
def packTq2 (xs : List Nat) : List UInt8 := packList 4 tq2Enc xs
def unpackTq2 (bs : List UInt8) : List Nat := unpackList 4 (field 2) bs
def packQjl (xs : List Nat) : List UInt8 := packList 8 qjlEnc xs
def unpackQjl (bs : List UInt8) : List Nat := unpackList 8 (field 1) bs

/-- 3-bit MSE index `m` and QJL bit `s` per element, joint nibbles packed 2 per byte. -/
def packTq3 (ms ss : List Nat) : List UInt8 := packTq4 (List.zipWith nib3 ms ss)

/-- The 3-bit LUT (turboquant_kv.py:161-164): `m = nibble >> 1`, `s = nibble & 1`. -/
def unpackTq3 (bs : List UInt8) : List Nat × List Nat :=
  let ns := unpackTq4 bs
  (ns.map (· >>> 1), ns.map (· &&& 1))

theorem unpackTq4_packTq4 (xs : List Nat) (hx : ∀ x ∈ xs, x < 16) (he : xs.length % 2 = 0) :
    unpackTq4 (packTq4 xs) = xs :=
  unpackList_packList (by decide) (by decide) tq4_hed xs hx he

theorem packTq4_unpackTq4 (bs : List UInt8) : packTq4 (unpackTq4 bs) = bs :=
  packList_unpackList (by decide) tq4_hde bs

theorem unpackTq2_packTq2 (xs : List Nat) (hx : ∀ x ∈ xs, x < 4) (he : xs.length % 4 = 0) :
    unpackTq2 (packTq2 xs) = xs :=
  unpackList_packList (by decide) (by decide) tq2_hed xs hx he

theorem packTq2_unpackTq2 (bs : List UInt8) : packTq2 (unpackTq2 bs) = bs :=
  packList_unpackList (by decide) tq2_hde bs

theorem unpackQjl_packQjl (xs : List Nat) (hx : ∀ x ∈ xs, x < 2) (he : xs.length % 8 = 0) :
    unpackQjl (packQjl xs) = xs :=
  unpackList_packList (by decide) (by decide) qjl_hed xs hx he

theorem packQjl_unpackQjl (bs : List UInt8) : packQjl (unpackQjl bs) = bs :=
  packList_unpackList (by decide) qjl_hde bs

theorem unpackTq3_packTq3 (ms ss : List Nat) (hm : ∀ m ∈ ms, m < 8) (hs : ∀ s ∈ ss, s < 2)
    (hl : ms.length = ss.length) (he : ms.length % 2 = 0) :
    unpackTq3 (packTq3 ms ss) = (ms, ss) := by
  have hn : ∀ i (h1 : i < ms.length) (h2 : i < ss.length),
      nib3 ms[i] ss[i] < 16 ∧ nib3 ms[i] ss[i] >>> 1 = ms[i] ∧ nib3 ms[i] ss[i] &&& 1 = ss[i] :=
    fun i h1 h2 => nib3_split ⟨ms[i], hm _ (List.getElem_mem h1)⟩ ⟨ss[i], hs _ (List.getElem_mem h2)⟩
  unfold unpackTq3 packTq3
  rw [unpackTq4_packTq4]
  · simp only [List.map_zipWith, Prod.mk.injEq]
    constructor
    · apply List.ext_getElem
      · simp [hl]
      · intro i h1 h2
        simp only [List.getElem_zipWith]
        exact (hn i h2 (hl ▸ h2)).2.1
    · apply List.ext_getElem
      · simp [hl]
      · intro i h1 h2
        simp only [List.getElem_zipWith]
        exact (hn i (hl ▸ h2) h2).2.2
  · intro x hx
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hx
    simp only [List.getElem_zipWith]
    simp only [List.length_zipWith] at hi
    exact (hn i (by omega) (by omega)).1
  · simp only [List.length_zipWith, ← hl, Nat.min_self]; exact he

theorem packTq3_unpackTq3 (bs : List UInt8) :
    packTq3 (unpackTq3 bs).1 (unpackTq3 bs).2 = bs := by
  unfold packTq3 unpackTq3
  simp only
  have : List.zipWith nib3 ((unpackTq4 bs).map (· >>> 1)) ((unpackTq4 bs).map (· &&& 1)) =
      unpackTq4 bs := by
    apply List.ext_getElem
    · simp
    · intro i h1 h2
      simp only [List.getElem_zipWith, List.getElem_map]
      have hlt : (unpackTq4 bs)[i] < 16 := by
        simp only [unpackTq4, unpackList, List.getElem_map, List.getElem_range]
        exact field_lt 4 (by decide) _ _
      exact nib3_of_split ⟨_, hlt⟩
  rw [this]
  exact packTq4_unpackTq4 bs

/-- `tq4_v4_noqjl` stores QJL bit `0` (turboquant_kv.py:201): the dead bits 0 and 4 of every
byte stay clear, and unpacking returns the zero signs. -/
theorem noqjl_dead_bits (ms : List Nat) (hm : ∀ m ∈ ms, m < 8) :
    ∀ b ∈ packTq3 ms (ms.map fun _ => 0), b &&& 0x11 = 0 := by
  have key : ∀ a b : Fin 8, tq4Byte (nib3 a 0) (nib3 b 0) &&& 0x11 = 0 := by decide +kernel
  have hg : ∀ i, ∃ a : Fin 8, (List.zipWith nib3 ms (ms.map fun _ => 0)).getD i 0 = nib3 a 0 := by
    intro i
    rw [List.getD_eq_getElem?_getD]
    by_cases h : i < ms.length
    · refine ⟨⟨ms[i], hm _ (List.getElem_mem h)⟩, ?_⟩
      rw [List.getElem?_eq_getElem (by simpa using h)]
      simp
    · refine ⟨0, ?_⟩
      rw [List.getElem?_eq_none (by simpa using h)]
      decide
  intro b hb
  simp only [packTq3, packTq4, packList, List.mem_map] at hb
  obtain ⟨j, -, rfl⟩ := hb
  obtain ⟨a0, h0⟩ := hg (2 * j + 0)
  obtain ⟨a1, h1⟩ := hg (2 * j + 1)
  simp only [tq4Enc, h0, h1]
  exact key a0 a1

/-! ### TurboQuant presets (turboquant_kv.py:101-128, 196-255) -/

inductive Fmt where
  | tq4MseV4 | tq4V4 | tq4V4Noqjl | tq3V4 | tq3V2
  deriving DecidableEq, Repr

def Fmt.ofString? (s : String) : Option Fmt :=
  if s == "tq4_mse_v4" then some .tq4MseV4 else if s == "tq4_v4" then some .tq4V4
  else if s == "tq4_v4_noqjl" then some .tq4V4Noqjl else if s == "tq3_v4" then some .tq3V4
  else if s == "tq3_v2" then some .tq3V2 else none

/-- `use_qjl` (L126). -/
def Fmt.useQjl : Fmt → Bool
  | .tq4MseV4 | .tq4V4Noqjl => false
  | _ => true

/-- `k_mse_bits` (L127). -/
def Fmt.kMseBits : Fmt → Nat
  | .tq4MseV4 => 4
  | .tq4V4 | .tq4V4Noqjl => 3
  | _ => 2

/-- `v_mse_bits` (L128). -/
def Fmt.vMseBits : Fmt → Nat
  | .tq3V2 => 2
  | _ => 4

/-- `TurboQuantCodec.__init__` (L118-121): `none` is the `ValueError`. -/
def codecFmt? (fmt : String) (dim : Int) : Option Fmt :=
  if dim ≤ 0 ∨ dim % 8 ≠ 0 then none else Fmt.ofString? fmt

/-- Per token: bytes of `k_packed`, `k_qjl_packed`, `v_packed`, and the number of fp16 scalars
(`k_norm`, `v_norm`, plus `k_gamma` iff `use_qjl`). 3-bit keys use the joint nibble (`D/2`). -/
def bytesPerToken (f : Fmt) (D : Nat) : Nat × Nat × Nat × Nat :=
  (if f.kMseBits == 2 then D / 4 else D / 2, if f.kMseBits == 2 then D / 8 else 0,
    if f.vMseBits == 2 then D / 4 else D / 2, if f.useQjl then 3 else 2)

/-- The inventory table (V09-TQ-1) at `D = 128`. -/
theorem bytesPerToken_128 :
    bytesPerToken .tq4MseV4 128 = (64, 0, 64, 2) ∧ bytesPerToken .tq4V4 128 = (64, 0, 64, 3) ∧
      bytesPerToken .tq4V4Noqjl 128 = (64, 0, 64, 2) ∧ bytesPerToken .tq3V4 128 = (32, 16, 64, 3) ∧
      bytesPerToken .tq3V2 128 = (32, 16, 32, 3) := by decide +kernel

theorem codecFmt_checks :
    codecFmt? "tq3_v2" 64 = some .tq3V2 ∧ codecFmt? "tq3_v2" 12 = none ∧ codecFmt? "tq3_v2" 0 = none ∧
      codecFmt? "tq2" 64 = none := by decide +kernel

theorem length_packList (k : Nat) (enc : (Nat → Nat) → UInt8) (xs : List Nat) :
    (packList k enc xs).length = xs.length / k := by simp [packList]

/-! ## k8v4 quantization model -/

/-- `2^e` for an integer exponent. -/
def pow2 (e : Int) : Rat := if 0 ≤ e then ((2 ^ e.toNat : Nat) : Rat) else mkRat 1 (2 ^ (-e).toNat)

/-- The value of finite binary32 bits (`none` for an infinity or NaN). -/
def f32Val? (x : UInt32) : Option Rat :=
  let e := ((x >>> 23) &&& (0xFF : UInt32)).toNat
  let m := (x &&& (0x7FFFFF : UInt32)).toNat
  if e == 0xFF then none
  else
    let mag : Rat := if e == 0 then (m : Rat) * pow2 (-149) else ((0x800000 + m : Nat) : Rat) * pow2 ((e : Int) - 150)
    some (if x >>> 31 == 1 then -mag else mag)

/-- The value of finite binary16 bits (`none` for an infinity or NaN). -/
def f16Val? (h : UInt16) : Option Rat :=
  let e := ((h >>> 10) &&& (0x1F : UInt16)).toNat
  let m := (h &&& (0x3FF : UInt16)).toNat
  if e == 0x1F then none
  else
    let mag : Rat := if e == 0 then (m : Rat) * pow2 (-24) else ((0x400 + m : Nat) : Rat) * pow2 ((e : Int) - 25)
    some (if h >>> 15 == 1 then -mag else mag)

/-- RNE of a rational to binary32 bits; overflow gives the signed infinity. With `2^e ≤ |q| <
2^(e+1)` and `eu = max e (-126)`, the significand `m = rne(|q| · 2^(23 - eu))` lies in
`[2^23, 2^24]` (normal) or `[0, 2^23]` (subnormal), and the bits are `(eu + 126)·2^23 + m`, resp.
`m`: a carry to `2^24` moves to the next binade, `m = 2^23` from below is the smallest normal. -/
def ratToF32Bits (q : Rat) : UInt32 :=
  let sign : Nat := if q < 0 then 0x80000000 else 0
  let a : Rat := if q < 0 then -q else q
  if a == 0 then sign.toUInt32
  else
    let e0 : Int := (Nat.log2 a.num.natAbs : Int) - (Nat.log2 a.den : Int)
    let e : Int := if pow2 e0 ≤ a then e0 else e0 - 1
    let eu : Int := if e < -126 then -126 else e
    let m : Int := roundTiesEvenInt (a * pow2 (23 - eu))
    let bits : Nat := if e < -126 then m.toNat else ((eu + 126) * 2 ^ 23 + m).toNat
    (sign + min bits 0x7F800000).toUInt32

/-- The f32 rounding of `q` as a value; an overflow becomes `±2^128` (the callers only clamp it,
like torch clamps `±inf`). -/
def f32Round (q : Rat) : Rat :=
  (f32Val? (ratToF32Bits q)).getD (if q < 0 then -pow2 128 else pow2 128)

/-- The f32 value of `1e-8`, the `clamp(min = 1e-8)` floor of `amax`. -/
def clampMin : Rat := f32Round (mkRat 1 100000000)

def absQ (v : Rat) : Rat := if v < 0 then -v else v

/-- `amax` of a group (exact: `max` and `abs` do not round). -/
def amax (vs : List Rat) : Rat := vs.foldl (fun m v => if m < absQ v then absQ v else m) 0

/-- f16 scale bits of a group: `fp16(f32(max(amax, 1e-8) / qmax))`. -/
def scaleBits (qmax : Nat) (vs : List Rat) : UInt16 :=
  let a := if amax vs < clampMin then clampMin else amax vs
  f32BitsToF16Bits (ratToF32Bits (a / (qmax : Rat)))

def clampI (qmax : Nat) (r : Int) : Int := max (-(qmax : Int)) (min (qmax : Int) r)

/-- One group of `x.float()` bits; `qmax = 127` (int8) or `7` (int4). `none`: a non-finite input
or an infinite scale (D11). A zero scale gives zero codes (D11). -/
def quantGroup (qmax : Nat) (xs : List UInt32) : Option (List Int × UInt16) :=
  match xs.mapM f32Val? with
  | none => none
  | some vs =>
    let s := scaleBits qmax vs
    if s == 0x7C00 then none
    else if s == 0 then some (vs.map fun _ => 0, 0)
    else match f16Val? s with
      | none => none
      | some sv => some (vs.map fun v => clampI qmax (roundTiesEvenInt (f32Round (v / sv))), s)

/-- Consecutive groups of `g` (the reshape to `(..., D/g, g)`). -/
def chunks {α : Type} (g : Nat) (xs : List α) : List (List α) :=
  (List.range (xs.length / g)).map fun j => (xs.drop (g * j)).take g

/-- `eff_g` (kv_quant_stream.py:137-139): start at `min(g, D)`, halve while `D % eff_g ≠ 0` and
`eff_g > 2`. A halving step at least halves, so `min g D` steps reach the fixed point. -/
def effG (g D : Nat) : Nat :=
  Nat.repeat (fun e => if D % e != 0 && 2 < e then e / 2 else e) (min g D) (min g D)

/-- `_quant_sym_int8` on one row (`D` = last dim, groups of `g`). `none` also for `g ∤ D` (the
Python `assert`). -/
def quantRowI8 (g : Nat) (row : List UInt32) : Option (List Int × List UInt16) :=
  if g == 0 || row.length % g != 0 then none
  else match (chunks g row).mapM (quantGroup 127) with
    | none => none
    | some rs => some ((rs.map (·.1)).flatten, rs.map (·.2))

/-- `_quant_sym_int4_packed` on one row: packed bytes and one f16 scale per group. -/
def quantRowI4 (g : Nat) (row : List UInt32) : Option (List UInt8 × List UInt16) :=
  if g == 0 || row.length % g != 0 || row.length % 2 != 0 then none
  else match (chunks g row).mapM (quantGroup 7) with
    | none => none
    | some rs => some (packI4 (rs.map (·.1)).flatten, rs.map (·.2))

/-- Dequantization `q · f32(scale)` per element (exact in f32: an 8-bit code times an 11-bit
significand; the final cast to the output dtype is not modelled). -/
def dequantRow (g : Nat) (codes : List Int) (scales : List UInt16) : List Rat :=
  (List.range codes.length).map fun i =>
    (codes.getD i 0 : Rat) * (f16Val? (scales.getD (i / g) 0)).getD 0

inductive KvFmt where
  | k8v4 | k8 | k4
  deriving DecidableEq, Repr

/-- Packed codes of one row: int8 codes or int4 bytes. -/
inductive Codes where
  | i8 (q : List Int)
  | u4 (b : List UInt8)
  deriving DecidableEq, Repr

def quantRow (g : Nat) (int4 : Bool) (row : List UInt32) : Option (Codes × List UInt16) :=
  if int4 then (quantRowI4 g row).map fun (b, s) => (.u4 b, s)
  else (quantRowI8 g row).map fun (q, s) => (.i8 q, s)

/-- `quantize_k8v4` (L126-160) on one row of K and one of V: `k8v4` = int8 K + int4 V, `k8` and
`k4` both int8 / int4. -/
def quantizeKV (fmt : KvFmt) (groupSize : Nat) (k v : List UInt32) :
    Option ((Codes × List UInt16) × (Codes × List UInt16)) :=
  if k.length != v.length then none
  else
    let g := effG groupSize k.length
    let (ki4, vi4) := match fmt with
      | .k8v4 => (false, true)
      | .k8 => (false, false)
      | .k4 => (true, true)
    match quantRow g ki4 k, quantRow g vi4 v with
    | some a, some b => some (a, b)
    | _, _ => none

/-! ### Facts and vectors -/

theorem clampI_range (qmax : Nat) (r : Int) : -(qmax : Int) ≤ clampI qmax r ∧ clampI qmax r ≤ qmax := by
  unfold clampI; omega

/-- Every code is in `[-qmax, qmax]`; a zero scale comes with zero codes (D11). -/
theorem quantGroup_codes (qmax : Nat) (xs : List UInt32) (cs : List Int) (s : UInt16)
    (h : quantGroup qmax xs = some (cs, s)) :
    (∀ c ∈ cs, -(qmax : Int) ≤ c ∧ c ≤ qmax) ∧ (s = 0 → ∀ c ∈ cs, c = 0) := by
  unfold quantGroup at h
  split at h
  · cases h
  · rename_i vs _
    simp only at h
    split at h
    · cases h
    · split at h
      · simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        refine ⟨fun c hc => ?_, fun _ c hc => ?_⟩ <;>
        · simp only [List.mem_map] at hc
          obtain ⟨_, _, rfl⟩ := hc
          omega
      · rename_i hs0
        split at h
        · cases h
        · simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          refine ⟨fun c hc => ?_, fun h0 => absurd (by rw [h0]; rfl) hs0⟩
          simp only [List.mem_map] at hc
          obtain ⟨_, _, rfl⟩ := hc
          exact clampI_range _ _

/-- An infinite f16 scale is rejected (D11). -/
theorem quantGroup_inf (qmax : Nat) (xs : List UInt32) (vs : List Rat)
    (hv : xs.mapM f32Val? = some vs) (hs : scaleBits qmax vs = 0x7C00) :
    quantGroup qmax xs = none := by
  simp [quantGroup, hv, hs]

/-- int4 codes are stored as nibbles in `[1, 15]`. -/
theorem u4_range (q : Int) (h : -7 ≤ q ∧ q ≤ 7) : 1 ≤ u4 q ∧ u4 q ≤ 15 := by
  unfold u4; omega

theorem clampMin_bits : ratToF32Bits (mkRat 1 100000000) = 0x322BCC77 := by decide +kernel

/-- `ratToF32Bits` edge values: 1, the smallest subnormal and normal, ties to even, the largest
finite value, overflow, the binade carry. -/
theorem ratToF32Bits_edges :
    ratToF32Bits 1 = 0x3F800000 ∧ ratToF32Bits (-2) = 0xC0000000 ∧
      ratToF32Bits (pow2 (-149)) = 0x00000001 ∧ ratToF32Bits (pow2 (-150)) = 0 ∧
      ratToF32Bits (3 * pow2 (-150)) = 0x00000002 ∧ ratToF32Bits (pow2 (-126)) = 0x00800000 ∧
      ratToF32Bits (1 + pow2 (-24)) = 0x3F800000 ∧ ratToF32Bits (1 + 3 * pow2 (-24)) = 0x3F800002 ∧
      ratToF32Bits ((2 - pow2 (-23)) * pow2 127) = 0x7F7FFFFF ∧
      ratToF32Bits ((2 - pow2 (-24)) * pow2 127) = 0x7F800000 ∧
      ratToF32Bits (2 - pow2 (-25)) = 0x40000000 ∧ ratToF32Bits (mkRat 1 3) = 0x3EAAAAAB := by
  decide +kernel

/-- kv_quant_stream inventory: `eff_g` with `g = 32` is 32 at `D = 256` and 16 at `D = 80`. -/
theorem effG_vectors : effG 32 256 = 32 ∧ effG 32 80 = 16 ∧ effG 32 7 = 7 ∧ effG 4 6 = 2 ∧
    effG 4 5 = 2 ∧ effG 32 1 = 1 := by decide +kernel

/-- Inventory LX-KV-Q4-36: `[-7, 7, 1, -1]` packs to `[0xF1, 0x79]`. -/
theorem packI4_vector : packI4 [-7, 7, 1, -1] = [0xF1, 0x79] := by decide +kernel

/-- A group of `[1, -2.5, 0.5, 3]` (all exact in f32 and f16) with `amax = 3`: scale `fp16(f32(3/127))`,
codes from `x / scale` rounded half to even. -/
theorem quantGroup_vector :
    quantGroup 127 [0x3F800000, 0xC0200000, 0x3F000000, 0x40400000] =
      some ([42, -106, 21, 127], 0x260C) := by decide +kernel

/-- D11: `amax = 2^-30` underflows the f16 scale to `0`; codes and scale are `0`. -/
theorem quantGroup_underflow : quantGroup 127 [0x30800000, 0xB0800000] = some ([0, 0], 0) := by
  decide +kernel

/-- D11: `amax = 2^23` gives `2^23 / 127 > 65504`, an infinite f16 scale: rejected. -/
theorem quantGroup_overflow : quantGroup 127 [0x4B000000] = none := by decide +kernel

/-! ### Sizes (kv_quant_stream.py:35-53) -/

/-- Bytes of one `k8v4` row of `D` with groups of `g`: int8 K, f16 K scales, int4 V, f16 V scales. -/
def k8v4Bytes (D g : Nat) : Nat := D + 2 * (D / g) + D / 2 + 2 * (D / g)

/-- `bf16_equiv_bytes` of one row: K and V in bf16. -/
def bf16Bytes (D : Nat) : Nat := 2 * D + 2 * D

/-- The k8v4 compression ratio stays below `8/3` (the docstring's "~2.5-3.0x" is unreachable). -/
theorem ratio_lt_8_3 (D g : Nat) (hg : 0 < g) (hgD : g ∣ D) (hD : 0 < D) (he : D % 2 = 0) :
    3 * bf16Bytes D < 8 * k8v4Bytes D g := by
  have : 0 < D / g := Nat.div_pos (Nat.le_of_dvd hD hgD) hg
  unfold bf16Bytes k8v4Bytes
  omega

/-- `4g / (1.5g + 4)` at `g = 32, 16, 8`: `32/13 ≈ 2.4615`, `16/7 ≈ 2.2857`, `2`. -/
theorem ratio_vectors :
    bf16Bytes 128 * 13 = k8v4Bytes 128 32 * 32 ∧ bf16Bytes 128 * 7 = k8v4Bytes 128 16 * 16 ∧
      bf16Bytes 128 = k8v4Bytes 128 8 * 2 := by decide +kernel

/-! ## LUT dequantization (V09-TQ-2) -/

/-- `lut[byte].reshape(...)` with `lut = codebook[idx4]` (turboquant_kv.py:150, 157, 173, 263). -/
def lutDequant4 {α : Type} (c : Nat → α) (bs : List UInt8) : List α :=
  (List.range (2 * bs.length)).map fun i => c (field 4 (bs.getD (i / 2) 0) (i % 2))

theorem lutDequant4_eq {α : Type} (c : Nat → α) (bs : List UInt8) :
    lutDequant4 c bs = (unpackTq4 bs).map c := by
  simp [lutDequant4, unpackTq4, unpackList, List.map_map, Function.comp_def]

/-! ## Registry -/

def TOOL_EX_K8V4_QUANT_stmt : Prop :=
  ∀ (qmax : Nat) (xs : List UInt32) (cs : List Int) (s : UInt16), quantGroup qmax xs = some (cs, s) →
    (∀ c ∈ cs, -(qmax : Int) ≤ c ∧ c ≤ qmax) ∧ (s = 0 → ∀ c ∈ cs, c = 0)

theorem TOOL_EX_K8V4_QUANT : TOOL_EX_K8V4_QUANT_stmt := quantGroup_codes

theorem TOOL_EX_K8V4_QUANT_nonvacuous :
    ∃ (qmax : Nat) (xs : List UInt32) (cs : List Int) (s : UInt16), quantGroup qmax xs = some (cs, s) :=
  ⟨127, _, _, _, quantGroup_vector⟩

def V09_TQ_2_stmt : Prop :=
  (∀ xs : List Nat, (∀ x ∈ xs, x < 16) → xs.length % 2 = 0 → unpackTq4 (packTq4 xs) = xs) ∧
    (∀ bs : List UInt8, packTq4 (unpackTq4 bs) = bs) ∧
    (∀ (c : Nat → Rat) (bs : List UInt8), lutDequant4 c bs = (unpackTq4 bs).map c)

theorem V09_TQ_2 : V09_TQ_2_stmt :=
  ⟨unpackTq4_packTq4, packTq4_unpackTq4, lutDequant4_eq⟩

def V09_TQ_3_stmt : Prop :=
  (∀ ms ss : List Nat, (∀ m ∈ ms, m < 8) → (∀ s ∈ ss, s < 2) → ms.length = ss.length →
      ms.length % 2 = 0 → unpackTq3 (packTq3 ms ss) = (ms, ss)) ∧
    (∀ bs : List UInt8, packTq3 (unpackTq3 bs).1 (unpackTq3 bs).2 = bs) ∧
    (∀ ms : List Nat, (∀ m ∈ ms, m < 8) → ∀ b ∈ packTq3 ms (ms.map fun _ => 0), b &&& 0x11 = 0)

theorem V09_TQ_3 : V09_TQ_3_stmt :=
  ⟨unpackTq3_packTq3, packTq3_unpackTq3, noqjl_dead_bits⟩

def V09_TQ_4_stmt : Prop :=
  (∀ xs : List Nat, (∀ x ∈ xs, x < 4) → xs.length % 4 = 0 → unpackTq2 (packTq2 xs) = xs) ∧
    (∀ bs : List UInt8, packTq2 (unpackTq2 bs) = bs) ∧
    (∀ xs : List Nat, (∀ x ∈ xs, x < 2) → xs.length % 8 = 0 → unpackQjl (packQjl xs) = xs) ∧
    (∀ bs : List UInt8, packQjl (unpackQjl bs) = bs)

theorem V09_TQ_4 : V09_TQ_4_stmt :=
  ⟨unpackTq2_packTq2, packTq2_unpackTq2, unpackQjl_packQjl, packQjl_unpackQjl⟩

open Lux.Registry in
def registry : List Entry := [
  { id := "LX-QUANT-1", decl := ``quantizeKV, status := .exec,
    source := "giant/kv_quant_stream.py:22-80, 83-123, 126-185",
    note := "One row of K and V; eff_g, int8 / int4 group quantization with f32 division and f16 \
      RNE (ratToF32Bits, Lux.Exec.Float.f32BitsToF16Bits), D11 for zero / infinite scales. \
      Vectors: quantGroup_vector, quantGroup_underflow, quantGroup_overflow, effG_vectors." },
  { id := "LX-KV-Q8-35", role := "exec-spec", decl := ``quantRowI8, status := .exec,
    source := "giant/kv_quant_stream.py:83-98",
    note := "Codes are bit-exact with torch CPU except in groups whose scale underflows to 0 \
      (torch: ±127 / NaN-cast codes, model: 0); dequantized values agree there (D11)." },
  { id := "TOOL-EX-K8V4-QUANT", decl := ``TOOL_EX_K8V4_QUANT, stmt? := ``TOOL_EX_K8V4_QUANT_stmt,
    nonvacuous? := ``TOOL_EX_K8V4_QUANT_nonvacuous, status := .proved,
    source := "giant/kv_quant_stream.py:83-123",
    note := "quantI8_range of the inventory sketch for both widths (qmax 127 / 7), plus D11: a \
      zero scale has zero codes. The decomposition into IEEE ops is the quantGroup model itself." },
  { id := "V09-TQ-1", decl := ``bytesPerToken, status := .exec,
    source := "torch_core/turboquant_kv.py:101-128, 196-202, 237, 248-255",
    note := "Fmt table (useQjl, kMseBits, vMseBits), codecFmt? (ValueError = none), \
      bytesPerToken. Vectors: bytesPerToken_128, codecFmt_checks." },
  { id := "V09-TQ-2", decl := ``V09_TQ_2, stmt? := ``V09_TQ_2_stmt, status := .proved,
    source := "torch_core/turboquant_kv.py:150, 157, 173, 204-207, 239-241, 260-264, 276-279",
    note := "4-bit: element 2i in the low nibble; both round trips; the LUT dequantization is \
      the codebook applied to the unpacked indices." },
  { id := "V09-TQ-3", decl := ``V09_TQ_3, stmt? := ``V09_TQ_3_stmt, status := .proved,
    source := "torch_core/turboquant_kv.py:159-166, 201, 208-213, 263-268",
    note := "Joint nibble (m & 7) << 1 | (s & 1): both round trips; tq4_v4_noqjl (s = 0) keeps \
      bits 0 and 4 of every byte clear. The ±1 sign LUT (2s - 1) is not modelled." },
  { id := "V09-TQ-4", decl := ``V09_TQ_4, stmt? := ``V09_TQ_4_stmt, status := .proved,
    source := "torch_core/turboquant_kv.py:148, 152, 214-230, 243-246",
    note := "2-bit (4 per byte) and 1-bit QJL (8 per byte), both round trips (bijections onto \
      bytes)." }
]

end Lux.Exec.Quant

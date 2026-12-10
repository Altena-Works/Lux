import Lux.Spec.Basic
import Lux.Registry.Types

/-!
# GQA-Folded attention Tier-3 specification and non-claim boundaries (`Lux.Spec.Gqa`)

Real-number theorem (Tier 3) and non-claim boundaries for `retrofit/hf_proxy.py` and
`torch_core/mtp_drafter.py` (v0.9):
- `V09-GQA-3`: GQA-Folded attention equals `repeat_interleave` scaled dot-product attention in `ℝ`,
  row by row.
- `V09-GQA-4`: non-claim boundary for the finite `-1e9` BF16 verify/arena mask.
- `V09-MTP-5`: non-claim boundary for the finite `-1e4` additive MTP mask bias.
-/

namespace Lux.Spec.Gqa

open Finset

/-! ## V09-GQA-3: GQA-Folded attention equivalence to repeat_interleave SDPA in ℝ -/

/-- Scaled dot-product attention for one query vector `q` against keys `K`, values `V`, and
additive bias `b` in `ℝ`. -/
noncomputable def sdpa {S d : ℕ} (q : Fin d → ℝ) (K V : Fin S → Fin d → ℝ)
    (b : Fin S → ℝ) : Fin d → ℝ :=
  let logits : Fin S → ℝ := fun s => (∑ j : Fin d, q j * K s j) / Real.sqrt d + b s
  let w := Lux.Spec.softmax logits
  fun j => ∑ s : Fin S, w s * V s j

/-- Map a query head `h < H_kv * G` to its KV head `h / G`. -/
def kvOf {Hq Hkv G : ℕ} (hG : 0 < G) (hH : Hq = Hkv * G) (h : Fin Hq) : Fin Hkv :=
  ⟨h.val / G, by
    have hlt : h.val < Hkv * G := hH ▸ h.isLt
    exact (Nat.div_lt_iff_lt_mul hG).mpr hlt⟩

/-- Folded query row `(h % G) * L + i` inside `[0, G * L)`. -/
def foldRow {Hq G L : ℕ} (hG : 0 < G) (h : Fin Hq) (i : Fin L) : Fin (G * L) :=
  ⟨(h.val % G) * L + i.val, by
    have hmod : h.val % G < G := Nat.mod_lt _ hG
    have hi : i.val < L := i.isLt
    have h1 : (h.val % G + 1) * L ≤ G * L := Nat.mul_le_mul_right L hmod
    calc (h.val % G) * L + i.val < (h.val % G) * L + L := Nat.add_lt_add_left hi _
      _ = (h.val % G + 1) * L := by ring
      _ ≤ G * L := h1⟩

/-- Inverse head map `kv * G + r / L` from `(kv, r) ∈ [0, H_kv) × [0, G * L)` to `[0, H_q)`. -/
def unfoldHead {Hq Hkv G L : ℕ} (hL : 0 < L) (hH : Hq = Hkv * G)
    (kv : Fin Hkv) (r : Fin (G * L)) : Fin Hq :=
  ⟨kv.val * G + r.val / L, by
    have hdiv : r.val / L < G := (Nat.div_lt_iff_lt_mul hL).mpr r.isLt
    have hkv : kv.val + 1 ≤ Hkv := kv.isLt
    have h1 : (kv.val + 1) * G ≤ Hkv * G := Nat.mul_le_mul_right G hkv
    rw [hH]
    calc kv.val * G + r.val / L < kv.val * G + G := Nat.add_lt_add_left hdiv _
      _ = (kv.val + 1) * G := by ring
      _ ≤ Hkv * G := h1⟩

/-- Inverse sequence position `r % L` from `r ∈ [0, G * L)` to `[0, L)`. -/
def unfoldPos {G L : ℕ} (hL : 0 < L) (r : Fin (G * L)) : Fin L :=
  ⟨r.val % L, Nat.mod_lt _ hL⟩

theorem unfoldHead_fold {Hq Hkv G L : ℕ} (hG : 0 < G) (hL : 0 < L) (hH : Hq = Hkv * G)
    (h : Fin Hq) (i : Fin L) :
    unfoldHead hL hH (kvOf hG hH h) (foldRow hG h i) = h := by
  ext
  simp only [unfoldHead, kvOf, foldRow]
  have hdiv : ((h.val % G) * L + i.val) / L = h.val % G := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hL, Nat.div_eq_of_lt i.isLt, Nat.zero_add]
  rw [hdiv, Nat.mul_comm, Nat.div_add_mod]

theorem unfoldPos_fold {Hq G L : ℕ} (hG : 0 < G) (hL : 0 < L)
    (h : Fin Hq) (i : Fin L) :
    unfoldPos hL (foldRow hG h i) = i := by
  ext
  simp only [unfoldPos, foldRow]
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt i.isLt]

/-- `repeat_interleave(G, dim = 1)` on K/V tensors: query head `h` reads KV head `h / G`. -/
def repeatInterleave {Hq Hkv G : ℕ} {α : Type*} (hG : 0 < G) (hH : Hq = Hkv * G)
    (X : Fin Hkv → α) (h : Fin Hq) : α :=
  X (kvOf hG hH h)

/-- Folded query tensor `(H_kv, G * L, d)` reshaped from `(H_q, L, d)`. -/
def foldQ {Hq Hkv G L d : ℕ} (hL : 0 < L) (hH : Hq = Hkv * G)
    (q : Fin Hq → Fin L → Fin d → ℝ) : Fin Hkv → Fin (G * L) → Fin d → ℝ :=
  fun kv r => q (unfoldHead hL hH kv r) (unfoldPos hL r)

/-- Folded bias tensor `(H_kv, G * L, S)` reshaped from `(H_q, L, S)`. -/
def foldBias {Hq Hkv G L S : ℕ} (hL : 0 < L) (hH : Hq = Hkv * G)
    (b : Fin Hq → Fin L → Fin S → ℝ) : Fin Hkv → Fin (G * L) → Fin S → ℝ :=
  fun kv r => b (unfoldHead hL hH kv r) (unfoldPos hL r)

/-- GQA-Folded attention: fold `q` and `b` into `(H_kv, G * L, ·)`, run SDPA per KV head without
expanding `K`/`V`, and unfold the result back to `(H_q, L, d)`. -/
noncomputable def foldedAttn {Hq Hkv G L S d : ℕ} (hG : 0 < G) (hL : 0 < L) (hH : Hq = Hkv * G)
    (q : Fin Hq → Fin L → Fin d → ℝ) (K V : Fin Hkv → Fin S → Fin d → ℝ)
    (b : Fin Hq → Fin L → Fin S → ℝ) (h : Fin Hq) (i : Fin L) : Fin d → ℝ :=
  let kv := kvOf hG hH h
  let r := foldRow hG h i
  sdpa (foldQ hL hH q kv r) (K kv) (V kv) (foldBias hL hH b kv r)

/-- GQA-Folded attention equals `repeat_interleave` SDPA row by row in `ℝ`. -/
theorem gqa_folded_eq {Hq Hkv G L S d : ℕ} (hG : 0 < G) (hL : 0 < L) (hH : Hq = Hkv * G)
    (q : Fin Hq → Fin L → Fin d → ℝ) (K V : Fin Hkv → Fin S → Fin d → ℝ)
    (b : Fin Hq → Fin L → Fin S → ℝ) (h : Fin Hq) (i : Fin L) :
    foldedAttn hG hL hH q K V b h i =
      sdpa (q h i) (repeatInterleave hG hH K h) (repeatInterleave hG hH V h) (b h i) := by
  simp only [foldedAttn, foldQ, foldBias, repeatInterleave, unfoldHead_fold, unfoldPos_fold]

def V09_GQA_3_stmt : Prop :=
  ∀ (Hq Hkv G L S d : ℕ) (hG : 0 < G) (hL : 0 < L) (hH : Hq = Hkv * G)
    (q : Fin Hq → Fin L → Fin d → ℝ) (K V : Fin Hkv → Fin S → Fin d → ℝ)
    (b : Fin Hq → Fin L → Fin S → ℝ) (h : Fin Hq) (i : Fin L),
    foldedAttn hG hL hH q K V b h i =
      sdpa (q h i) (repeatInterleave hG hH K h) (repeatInterleave hG hH V h) (b h i)

theorem V09_GQA_3_nonvacuous :
    ∃ (Hq Hkv G L S d : ℕ) (_ : Fin Hq → Fin L → Fin d → ℝ)
      (_ : Fin Hkv → Fin S → Fin d → ℝ) (_ : Fin Hkv → Fin S → Fin d → ℝ)
      (_ : Fin Hq → Fin L → Fin S → ℝ) (_ : Fin Hq) (_ : Fin L),
      0 < G ∧ 0 < L ∧ Hq = Hkv * G :=
  ⟨1, 1, 1, 1, 1, 1, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0,
   ⟨0, by omega⟩, ⟨0, by omega⟩, by omega, by omega, by omega⟩

theorem V09_GQA_3 : V09_GQA_3_stmt :=
  fun _ _ _ _ _ _ hG hL hH q K V b h i => gqa_folded_eq hG hL hH q K V b h i

/-! ## V09-GQA-4 and V09-MTP-5: empirical non-claim boundaries -/

/-- Non-claim boundary (spec §1.2): the finite `-1e9` BF16 verify/arena mask standing in for `-∞`
is outside Lean proofs; Lean proves only the discrete visible set (`V09-GQA-2`). -/
def V09_GQA_4_boundary : String :=
  "Non-claim (spec §1.2): the finite -1e9 mask stored in bf16 stands in for -∞. Lean proves \
   only the discrete visible set (V09-GQA-2); float mask behavior is checked by Tier 3 \
   differential tests."

/-- Non-claim boundary (spec §1.2): the finite `-1e4` additive MTP mask bias (bf16 rounds to
`-9984`) standing in for `-∞` is outside Lean proofs; Lean proves only the discrete valid set
(`V09-MTP-1..4`). -/
def V09_MTP_5_boundary : String :=
  "Non-claim (spec §1.2): masked MTP slots receive an additive -1e4 bias in the model dtype \
   (bf16 rounds to -9984) instead of -∞. Lean proves only the discrete valid set (V09-MTP-1..4); \
   float logit behavior is checked by Tier 3 differential tests."

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "V09-GQA-3", decl := ``V09_GQA_3, stmt? := ``V09_GQA_3_stmt,
    nonvacuous? := ``V09_GQA_3_nonvacuous, status := .proved,
    source := "retrofit/hf_proxy.py:105-121",
    note := "GQA-Folded attention equals repeat_interleave SDPA row by row in ℝ." },
  { id := "V09-GQA-4", decl := ``V09_GQA_4_boundary, status := .recorded,
    source := "retrofit/hf_proxy.py:101; torch_core/ragged_kv.py:48, 130-132",
    note := "Non-claim (spec §1.2): finite -1e9 bf16 mask is empirical." },
  { id := "V09-MTP-5", decl := ``V09_MTP_5_boundary, status := .recorded,
    source := "torch_core/mtp_drafter.py:144, 170, 214-227, 349",
    note := "Non-claim (spec §1.2): finite -1e4 additive MTP bias is empirical." }
]

end Lux.Spec.Gqa

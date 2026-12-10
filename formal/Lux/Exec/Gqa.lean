import Lux.Registry.Types

/-!
# GQA-Folded attention indexing and verify causal mask (`Lux.Exec.Gqa`)

Core only (no Mathlib, Aeneas or `Lux.Rust`; `Lux.Check` (e) enforces it). No function here
recurses (Lean compiles even structural recursion through a partial `_unsafe_rec`, which
`Lux.Check` (e) rejects).

Covers the discrete Tier-2 GQA-Folded attention obligations from `retrofit/hf_proxy.py` (v0.9):

- V09-GQA-1: contiguous reshape bijection `[0, H_kv * G) × [0, L) ≃ [0, H_kv) × [0, G * L)`
  via `fold` / `unfold`, row-major linear index preservation, KV-head assignment `h / G`
  matching `repeat_interleave(G, dim = 1)`, and bias reshape index consistency.
- V09-GQA-2: `_gqa_folded_attention` speculative-verify (`L > 1`) and single-token decode (`L = 1`)
  visibility predicate, and within-batch causality when `slot_idx` is strictly increasing.
-/

namespace Lux.Exec.Gqa

/-! ## V09-GQA-1: GQA fold / unfold index bijection -/

/-- Reshaping a contiguous `(B, H_kv * G, L, ·)` tensor to `(B, H_kv, G * L, ·)` maps
`(h, i)` to `(h / G, (h % G) * L + i)` (`hf_proxy.py:108, 110`). -/
def fold (G L h i : Nat) : Nat × Nat := (h / G, (h % G) * L + i)

/-- Reshaping `(B, H_kv, G * L, ·)` back to `(B, H_kv * G, L, ·)` maps `(kv, r)` to
`(kv * G + r / L, r % L)` (`hf_proxy.py:112`). -/
def unfold (G L kv r : Nat) : Nat × Nat := (kv * G + r / L, r % L)

/-- `fold` preserves the row-major linear index inside the `(H_q, L)` slice. -/
theorem fold_linear (G L h i : Nat) :
    (fold G L h i).1 * (G * L) + (fold G L h i).2 = h * L + i := by
  unfold fold
  have hdm : G * (h / G) + h % G = h := Nat.div_add_mod h G
  calc
    (h / G) * (G * L) + ((h % G) * L + i)
        = (G * (h / G) + h % G) * L + i := by
          rw [Nat.add_mul, Nat.mul_comm G (h / G), Nat.mul_assoc, Nat.add_assoc]
    _ = h * L + i := by rw [hdm]

/-- `unfold` preserves the row-major linear index inside the `(H_kv, G * L)` slice. -/
theorem unfold_linear (G L kv r : Nat) :
    (unfold G L kv r).1 * L + (unfold G L kv r).2 = kv * (G * L) + r := by
  unfold unfold
  have hdm : L * (r / L) + r % L = r := Nat.div_add_mod r L
  calc
    (kv * G + r / L) * L + r % L
        = kv * (G * L) + (L * (r / L) + r % L) := by
          rw [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm (r / L) L, Nat.add_assoc]
    _ = kv * (G * L) + r := by rw [hdm]

/-- `fold` maps `[0, H_kv * G) × [0, L)` into `[0, H_kv) × [0, G * L)`. -/
theorem fold_bounds (Hkv G L h i : Nat) (hG : 0 < G) (hh : h < Hkv * G) (hi : i < L) :
    (fold G L h i).1 < Hkv ∧ (fold G L h i).2 < G * L := by
  unfold fold
  refine ⟨?_, ?_⟩
  · exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hh)
  · have hmod : h % G < G := Nat.mod_lt h hG
    have h1 : (h % G + 1) * L ≤ G * L := Nat.mul_le_mul_right L hmod
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega

/-- `unfold` maps `[0, H_kv) × [0, G * L)` into `[0, H_kv * G) × [0, L)`. -/
theorem unfold_bounds (Hkv G L kv r : Nat) (hL : 0 < L) (hkv : kv < Hkv) (hr : r < G * L) :
    (unfold G L kv r).1 < Hkv * G ∧ (unfold G L kv r).2 < L := by
  unfold unfold
  refine ⟨?_, Nat.mod_lt r hL⟩
  have hdiv : r / L < G := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hr)
  have h1 : (kv + 1) * G ≤ Hkv * G := Nat.mul_le_mul_right G hkv
  rw [Nat.add_mul, Nat.one_mul] at h1
  omega

/-- Left inverse: `unfold ∘ fold = id` on `[0, H_q) × [0, L)`. -/
theorem unfold_fold (G L h i : Nat) (hi : i < L) :
    unfold G L (fold G L h i).1 (fold G L h i).2 = (h, i) := by
  have hL : 0 < L := Nat.lt_of_le_of_lt (Nat.zero_le i) hi
  unfold unfold fold
  have hdiv : ((h % G) * L + i) / L = h % G := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hL, Nat.div_eq_of_lt hi, Nat.zero_add]
  have hmod : ((h % G) * L + i) % L = i := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hi]
  rw [hdiv, hmod, Nat.mul_comm (h / G) G, Nat.div_add_mod]

/-- Right inverse: `fold ∘ unfold = id` on `[0, H_kv) × [0, G * L)`. -/
theorem fold_unfold (G L kv r : Nat) (hG : 0 < G) (hr : r < G * L) :
    fold G L (unfold G L kv r).1 (unfold G L kv r).2 = (kv, r) := by
  have hq : r / L < G := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hr)
  unfold fold unfold
  have hdiv : (kv * G + r / L) / G = kv := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_div_left _ _ hG, Nat.div_eq_of_lt hq, Nat.zero_add]
  have hmod : (kv * G + r / L) % G = r / L := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hq]
  rw [hdiv, hmod, Nat.mul_comm (r / L) L, Nat.div_add_mod]

/-- Query head `h` reads KV head `h / G`, matching `repeat_interleave(G, dim = 1)`. -/
theorem fold_kv (G L h i : Nat) : (fold G L h i).1 = h / G := rfl

/-! ## V09-GQA-2: Speculative verify and decode visibility -/

/-- Visibility of column `c` to query row `i` in `_gqa_folded_attention` (`hf_proxy.py:97-103`):
for `seq_len = L > 1`, `bias` must be unmasked and `c ≤ slot_idx[i]`; for `L = 1`, only `bias`
decides. -/
def verifyVisible (biasOk : Nat → Bool) (slot : Nat → Nat) (L i c : Nat) : Bool :=
  biasOk c && (!(decide (1 < L)) || decide (c ≤ slot i))

/-- In speculative verify (`L > 1`), row `i` sees column `c` iff `biasOk c` and `c ≤ slot i`. -/
theorem verifyVisible_verify (biasOk : Nat → Bool) (slot : Nat → Nat) (L i c : Nat) (hL : 1 < L) :
    verifyVisible biasOk slot L i c = true ↔ biasOk c = true ∧ c ≤ slot i := by
  unfold verifyVisible
  simp [hL]

/-- In single-token decode (`L = 1`), only the bias decides visibility. -/
theorem verifyVisible_decode (biasOk : Nat → Bool) (slot : Nat → Nat) (i c : Nat) :
    verifyVisible biasOk slot 1 i c = biasOk c := by
  unfold verifyVisible
  simp

/-- Within-batch causality: if `L > 1` and `slot` is strictly increasing, query row `i` never
sees the slot `slot j` of any later verify token `j > i`. -/
theorem verify_causal (biasOk : Nat → Bool) (slot : Nat → Nat) (L i j : Nat)
    (hL : 1 < L) (hs : ∀ a b, a < b → slot a < slot b) (hij : i < j) :
    verifyVisible biasOk slot L i (slot j) = false := by
  unfold verifyVisible
  have hlt : slot i < slot j := hs i j hij
  have hnot : ¬ slot j ≤ slot i := by omega
  simp [hL, hnot]

/-! ## Registry -/

def V09_GQA_1_stmt : Prop :=
  (∀ (G L h i : Nat), (fold G L h i).1 * (G * L) + (fold G L h i).2 = h * L + i) ∧
  (∀ (G L kv r : Nat), (unfold G L kv r).1 * L + (unfold G L kv r).2 = kv * (G * L) + r) ∧
  (∀ (Hkv G L h i : Nat), 0 < G → h < Hkv * G → i < L →
    (fold G L h i).1 < Hkv ∧ (fold G L h i).2 < G * L) ∧
  (∀ (Hkv G L kv r : Nat), 0 < L → kv < Hkv → r < G * L →
    (unfold G L kv r).1 < Hkv * G ∧ (unfold G L kv r).2 < L) ∧
  (∀ (G L h i : Nat), i < L →
    unfold G L (fold G L h i).1 (fold G L h i).2 = (h, i)) ∧
  (∀ (G L kv r : Nat), 0 < G → r < G * L →
    fold G L (unfold G L kv r).1 (unfold G L kv r).2 = (kv, r)) ∧
  (∀ (G L h i : Nat), (fold G L h i).1 = h / G)

theorem V09_GQA_1 : V09_GQA_1_stmt :=
  ⟨fold_linear, unfold_linear, fold_bounds, unfold_bounds, unfold_fold, fold_unfold, fold_kv⟩

def V09_GQA_2_stmt : Prop :=
  (∀ (biasOk : Nat → Bool) (slot : Nat → Nat) (L i c : Nat), 1 < L →
    (verifyVisible biasOk slot L i c = true ↔ biasOk c = true ∧ c ≤ slot i)) ∧
  (∀ (biasOk : Nat → Bool) (slot : Nat → Nat) (i c : Nat),
    verifyVisible biasOk slot 1 i c = biasOk c) ∧
  (∀ (biasOk : Nat → Bool) (slot : Nat → Nat) (L i j : Nat),
    1 < L → (∀ a b, a < b → slot a < slot b) → i < j →
    verifyVisible biasOk slot L i (slot j) = false)

theorem V09_GQA_2 : V09_GQA_2_stmt :=
  ⟨verifyVisible_verify, verifyVisible_decode, verify_causal⟩

open Lux.Registry in
def registry : List Entry := [
  { id := "V09-GQA-1", decl := ``V09_GQA_1, stmt? := ``V09_GQA_1_stmt, status := .proved,
    source := "retrofit/hf_proxy.py:87-112, 504-513; torch_core/ragged_kv.py:130-132; \
      torch_core/cuda_graph_decode.py:421",
    note := "Contiguous GQA fold/unfold bijection [0, H_kv * G) × [0, L) ≃ [0, H_kv) × [0, G * L), \
      row-major linear index preservation, and KV-head map h / G matching repeat_interleave(G)." },
  { id := "V09-GQA-2", decl := ``V09_GQA_2, stmt? := ``V09_GQA_2_stmt, status := .proved,
    source := "retrofit/hf_proxy.py:97-103, 480-489",
    note := "Speculative verify (L > 1) visibility biasOk c ∧ c ≤ slot i, single-token decode \
      (L = 1) bias-only visibility, and within-batch causality for strictly increasing slot." }
]

end Lux.Exec.Gqa

import Mathlib.Basic.Real.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Logic.Function.Iterate
import Photon.Paper.Hier
import Photon.Registry.Types

/-!
# PHOTON architecture (PH-ENC-1, PH-CHUNK-1, PH-CENC-1, PH-STEP-1, PH-DEC-1, PH-CONV-1,
PH-LDEC-1, PH-FULL-1)

Real-valued architecture of PHOTON (arXiv:2512.20687v2): §2.1.1 Hierarchical Encoder (pp.2-3,
photon.txt:100-134), §2.1.2 Hierarchical Decoder (p.3, photon.txt:136-168), the overall map
(p.3, photon.txt:129-135), and the streaming step Eq.(2) (p.5 photon.txt:275-291; App. A.1 p.10,
photon.txt:596-621).

Streams of level-`l` states are lists, read 0-indexed: list position `k` is the paper's
1-indexed position `k + 1`, and 0-indexed chunk `g` is the paper's chunk `I_{g+1}` (inferred
conversion, as in `Photon.Paper.Hier.chunkIdx0`). Transformers (`F^(l)`, `G^(l)`) are abstract
functions; only their information flow is fixed.

## API

* `Vec d := Fin d → ℝ`.
* Chunker `C^(l)` (PH-CHUNK-1):
  `concatChunk : (Fin C → Vec d) → Vec (C * d)` (row-major, `concatChunk_apply`,
  `concatChunk_injective`);
  `linChunk (W : Matrix (Fin d') (Fin (C * d)) ℝ) (b : Vec d') : (Fin C → Vec d) → Vec d'`;
  `chunkOf (C : ℕ) (xs : List (Vec d)) (g : ℕ) : Fin C → Vec d` (0-indexed chunk `g`).
* Context encoder / STEP (PH-CENC-1, PH-STEP-1):
  `structure StreamEnc (A X KV)` with `init : KV`, `step : A → KV → X × KV` (Eq.(2) argument
  order: `(X_g, KV_{≤g}) = STEP(A_g, KV_{≤g-1})`);
  `StreamEnc.runFrom : KV → List A → List X × KV`, `StreamEnc.run : List A → List X × KV`;
  `StreamEnc.runFrom_nil`, `StreamEnc.runFrom_cons` (simp), `StreamEnc.runFrom_length`,
  `StreamEnc.runFrom_append`, `StreamEnc.run_snoc` (Eq.(2));
  gate `StreamEnc.run_prefix : StreamEnc.run_prefix_stmt`.
* Encoder level (PH-ENC-1): `structure EncLevel (C dLo d : ℕ) (KV : Type)` with
  `chunker : (Fin C → Vec dLo) → Vec d`, `F : StreamEnc (Vec d) (Vec d) KV`;
  `EncLevel.apply : List (Vec dLo) → List (Vec d)` (`E^(l) = F^(l) ∘ C^(l)`).
* Converter (PH-CONV-1):
  `linConverter (R : ℕ) (W : Matrix (Fin (R * d')) (Fin d) ℝ) (b : Vec (R * d')) :
  Vec d → Fin R → Vec d'`.
* Local decoder (PH-LDEC-1):
  `decodeChunk (G : Cond → List V → V) (c : Cond) : ℕ → List V`
  (`decodeChunk_zero` (simp), `decodeChunk_succ`, `decodeChunk_length`, `decodeChunk_take`,
  `decodeChunk_getElem`); `take_drop_flatMap`;
  `decodeLevel (U : Hi → Cond) (G : Cond → List V → V) (x0 : Hi) (C : ℕ) : List Hi → List V`
  (`decodeLevel_length`); gate `decodeLevel_chunk : decodeLevel_chunk_stmt`.
* Decoder level (PH-DEC-1): `structure DecLevel (C d dLo R : ℕ)` with `x0 : Vec d`,
  `U : Vec d → Fin R → Vec dLo`, `G : (Fin R → Vec dLo) → List (Vec dLo) → Vec dLo`;
  `DecLevel.apply : List (Vec d) → List (Vec dLo)` (`D^(l) = G^(l) ∘ U^(l)`).
* Two-level model (PH-FULL-1): `structure Photon2` (fields `C1 C2 D0 D1 D2 R1 R2 : ℕ`,
  `KV1 KV2 : Type`, `enc1 enc2 dec2 dec1`);
  `Photon2.forward : List (Vec P.D0) → List (Vec P.D0)` is `D^(1) ∘ D^(2) ∘ E^(2) ∘ E^(1)`.
-/

namespace Photon.Paper.Model

open Matrix

universe u v w

/-- A `d`-dimensional real vector (an element of `ℝ^d`, paper §2.1). -/
abbrev Vec (d : ℕ) := Fin d → ℝ

/-! ## Context chunker (PH-CHUNK-1) -/

/-- Concatenation of the `C` vectors of a chunk (§2.1.1 Context Chunker, p.3: "concatenating the
representations within a chunk"). Order inferred row-major: coordinate `j` of element `i` goes
to index `i * d + j` (`finProdFinEquiv_apply_val`); the paper does not specify the order. -/
def concatChunk {C d : ℕ} (x : Fin C → Vec d) : Vec (C * d) :=
  fun k => x (finProdFinEquiv.symm k).1 (finProdFinEquiv.symm k).2

theorem concatChunk_apply {C d : ℕ} (x : Fin C → Vec d) (i : Fin C) (j : Fin d) :
    concatChunk x (finProdFinEquiv (i, j)) = x i j := by
  simp only [concatChunk, Equiv.symm_apply_apply]

theorem concatChunk_injective {C d : ℕ} : Function.Injective (concatChunk (C := C) (d := d)) :=
  fun x y h => funext fun i => funext fun j => by
    simpa only [concatChunk_apply] using congrFun h (finProdFinEquiv (i, j))

/-- Chunker `C^(l)`: concatenation followed by a linear projection (§2.1.1 Context Chunker,
p.3, photon.txt:113-122). The bias `b` is inferred from Tables 10-12 (level-2 "Ctx Chunker
(block=4, linear)"). Level 1 of Tables 10-12 is pure concatenation, i.e. `concatChunk` itself
with `D_1 = C_1·D_0`. -/
def linChunk {C d d' : ℕ} (W : Matrix (Fin d') (Fin (C * d)) ℝ) (b : Vec d')
    (x : Fin C → Vec d) : Vec d' :=
  W *ᵥ concatChunk x + b

/-- Tables 10-12 level-2 chunker parameter counts equal `(C_2D_1)·D_1 + C_2D_1 + D_1` with
`C_2 = 4` (inferred reading: `Linear(C_2D_1 → D_1, bias)` plus a `C_2D_1`-wide norm weight). -/
example : 4 * 1664 * 1664 + 4 * 1664 + 1664 = 11083904 ∧
    4 * 1792 * 1792 + 4 * 1792 + 1792 = 12854016 ∧
    4 * 1920 * 1920 + 4 * 1920 + 1920 = 14755200 := by norm_num

/-- The 0-indexed chunk `g` of a stream, `X_{I_{g+1}}` in the paper's 1-indexed notation:
positions `g·C, …, g·C + C - 1`. Positions past the end read as `0`; when `C` divides the
length (the paper's divisibility assumption, §2.1) this never happens (padding is inferred). -/
def chunkOf {d : ℕ} (C : ℕ) (xs : List (Vec d)) (g : ℕ) : Fin C → Vec d :=
  fun i => xs.getD (g * C + i) 0

/-- `chunkOf C xs g` reads exactly the positions `Hier.chunkIdx0 C g`. -/
theorem chunkOf_index_mem {C : ℕ} (g : ℕ) (i : Fin C) :
    g * C + (i : ℕ) ∈ Photon.Paper.Hier.chunkIdx0 C g :=
  Finset.mem_Ico.2 ⟨Nat.le_add_right _ _, by rw [Nat.succ_mul]; exact Nat.add_lt_add_left i.2 _⟩

/-! ## Context encoder and its streaming step (PH-CENC-1, PH-STEP-1) -/

/-- A causal (autoregressive) context encoder `F^(l)` presented by its streaming update,
Eq.(2) (p.5, photon.txt:275-280; App. A.1 p.10, photon.txt:596-605):
`(X_g, KV_{≤g}) = STEP_F(A_g, KV_{≤g-1})`, with `init = KV_{≤0}` (the empty cache).
Assumption A.1 (STEP deterministic) holds by typing: `step` is a function. A causal Transformer
with KV caching has this form; the paper's stochastic relaxation (future work) and
non-deterministic GPU reductions are out of scope. -/
structure StreamEnc (A : Type u) (X : Type v) (KV : Type w) where
  /-- The empty cache `KV_{≤0}`. -/
  init : KV
  /-- `STEP_F : (A_g, KV_{≤g-1}) ↦ (X_g, KV_{≤g})`. -/
  step : A → KV → X × KV

namespace StreamEnc

variable {A : Type u} {X : Type v} {KV : Type w}

/-- Run `F` from cache `kv` over the inputs; returns the outputs and the final cache. Equations:
`runFrom_nil`, `runFrom_cons`. (Written with `List.foldr` rather than own recursion, whose
compiler-generated `_unsafe_rec` constant is partial and rejected by `Photon.Check` (e).) -/
def runFrom (F : StreamEnc A X KV) (kv : KV) (as : List A) : List X × KV :=
  as.foldr (fun a k kv => let r := F.step a kv; let s := k r.2; (r.1 :: s.1, s.2))
    (fun kv => ([], kv)) kv

@[simp] theorem runFrom_nil (F : StreamEnc A X KV) (kv : KV) : F.runFrom kv [] = ([], kv) := rfl

@[simp] theorem runFrom_cons (F : StreamEnc A X KV) (kv : KV) (a : A) (as : List A) :
    F.runFrom kv (a :: as) =
      ((F.step a kv).1 :: (F.runFrom (F.step a kv).2 as).1, (F.runFrom (F.step a kv).2 as).2) :=
  rfl

/-- `X^(l) = F^(l)(A^(l))` (p.3) together with the final cache `KV_{≤M}`. -/
def run (F : StreamEnc A X KV) (as : List A) : List X × KV := F.runFrom F.init as

theorem runFrom_length (F : StreamEnc A X KV) (kv : KV) (as : List A) :
    (F.runFrom kv as).1.length = as.length := by
  induction as generalizing kv with
  | nil => rfl
  | cons a as ih => simp [ih]

theorem runFrom_append (F : StreamEnc A X KV) (kv : KV) (as bs : List A) :
    F.runFrom kv (as ++ bs) =
      ((F.runFrom kv as).1 ++ (F.runFrom (F.runFrom kv as).2 bs).1,
        (F.runFrom (F.runFrom kv as).2 bs).2) := by
  induction as generalizing kv with
  | nil => rfl
  | cons a as ih => simp [ih]

/-- Eq.(2) as a property of `run`: one more input appends `X_g` and replaces the cache by
`KV_{≤g}`, both computed by `STEP(A_g, KV_{≤g-1})`. -/
theorem run_snoc (F : StreamEnc A X KV) (as : List A) (a : A) :
    F.run (as ++ [a]) =
      ((F.run as).1 ++ [(F.step a (F.run as).2).1], (F.step a (F.run as).2).2) := by
  simp [run, runFrom_append]

/-- PH-CENC-1 (§2.1.1 Context Encoder, p.3, photon.txt:124-134), gate theorem: `F^(l)` is
causal, i.e. `X_g` depends only on `A_1, …, A_g`. Stated for every encoder and input: the
outputs on `as ++ bs` restricted to the first `|as|` positions are the outputs on `as`. -/
def run_prefix_stmt : Prop :=
  ∀ (A : Type u) (X : Type v) (KV : Type w) (F : StreamEnc A X KV) (as bs : List A),
    (F.run (as ++ bs)).1.take as.length = (F.run as).1

theorem run_prefix : run_prefix_stmt := fun _ _ _ F as bs => by
  rw [run, runFrom_append]
  exact List.take_left' (runFrom_length F _ as)

end StreamEnc

/-! ## Encoder level (PH-ENC-1) -/

/-- Level-`l` encoder (§2.1.1, p.2-3): chunker `C^(l)` mapping a chunk of `C = C_l`
level-`(l-1)` vectors (width `dLo = D_{l-1}`) to `A_g ∈ ℝ^{D_l}`, and the context encoder
`F^(l)` producing `X_g ∈ ℝ^{D_l}` (`A^(l), X^(l) ∈ ℝ^{M_l × D_l}`). -/
structure EncLevel (C dLo d : ℕ) (KV : Type) where
  /-- Chunker `C^(l)`. -/
  chunker : (Fin C → Vec dLo) → Vec d
  /-- Context encoder `F^(l)`. -/
  F : StreamEnc (Vec d) (Vec d) KV

/-- `X^(l) = E^(l)(X^(l-1)) := F^(l) ∘ C^(l)(X^(l-1))` (§2.1.1, p.2, photon.txt:100-111):
`A_g := C^(l)(X_{I_g})` for each of the `M_l = M_{l-1} / C_l` chunks, then `F^(l)` over
`A^(l)`. -/
def EncLevel.apply {C dLo d : ℕ} {KV : Type} (E : EncLevel C dLo d KV) (xs : List (Vec dLo)) :
    List (Vec d) :=
  (E.F.run ((List.range (xs.length / C)).map fun g => E.chunker (chunkOf C xs g))).1

/-! ## Context converter (PH-CONV-1) -/

/-- Converter `U^(l) : ℝ^{D_l} → ℝ^{R_l × D_{l-1}}` (§2.1.2 Context Converter, p.3,
photon.txt:149-156: "a one-dimensional convolution that expands a single vector into `R_l`
conditioning vectors"), modelled as `Linear(d → R·d', bias)` (a kernel-1 convolution) with
row-major reshape. The linear form and `R_l = 2` are inferred from the parameter counts of
Tables 10-12; `R` stays a parameter. -/
def linConverter {d d' : ℕ} (R : ℕ) (W : Matrix (Fin (R * d')) (Fin d) ℝ) (b : Vec (R * d'))
    (x : Vec d) : Fin R → Vec d' :=
  fun r j => (W *ᵥ x + b) (finProdFinEquiv (r, j))

/-- Tables 10-12 converter counts are `d·(2d) + 2d` (`Linear(d → 2d, bias)`), and the count
determines `R = 2` (inferred `R_l = 2`). -/
example : 1664 * (2 * 1664) + 2 * 1664 = 5541120 ∧ 1792 * (2 * 1792) + 2 * 1792 = 6426112 ∧
    1920 * (2 * 1920) + 2 * 1920 = 7376640 := by norm_num

example (R : ℕ) (h : 1664 * (R * 1664) + R * 1664 = 5541120) : R = 2 := by omega

/-! ## Local decoder (PH-LDEC-1) -/

/-- The `n` outputs of one chunk of the local decoder `G^(l)` (§2.1.2 Context Decoder, p.3,
photon.txt:158-168): `X̂_{I_g,j} = G(U_{g-1}, X̂_{I_g,<j})` with `X̂_{I_g,<j} = [X̂_{I_g,i}]_{i<j}`.
`c` is `U_{g-1}`; the causal mask `M_{R_l,j}` is the signature of `G`: output `j` (0-indexed)
sees `c` (`R_l` vectors) and the `j` earlier outputs only (`decodeChunk_getElem`), a span of
at most `R_l + C_l - 1`, independent of `T`. Iterates `p ↦ p ++ [G c p]` `n` times from `[]`
(`decodeChunk_zero`, `decodeChunk_succ`). -/
def decodeChunk {Cond : Type u} {V : Type v} (G : Cond → List V → V) (c : Cond) (n : ℕ) :
    List V :=
  (fun p => p ++ [G c p])^[n] []

@[simp] theorem decodeChunk_zero {Cond : Type u} {V : Type v} (G : Cond → List V → V)
    (c : Cond) : decodeChunk G c 0 = [] := rfl

theorem decodeChunk_succ {Cond : Type u} {V : Type v} (G : Cond → List V → V) (c : Cond)
    (n : ℕ) : decodeChunk G c (n + 1) = decodeChunk G c n ++ [G c (decodeChunk G c n)] :=
  Function.iterate_succ_apply' _ _ _

theorem decodeChunk_length {Cond : Type u} {V : Type v} (G : Cond → List V → V) (c : Cond)
    (n : ℕ) : (decodeChunk G c n).length = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [decodeChunk_succ, ih]

theorem decodeChunk_take {Cond : Type u} {V : Type v} (G : Cond → List V → V) (c : Cond)
    {j n : ℕ} (h : j ≤ n) : (decodeChunk G c n).take j = decodeChunk G c j := by
  induction n with
  | zero => simp [Nat.le_zero.1 h]
  | succ n ih =>
    rcases Nat.lt_or_eq_of_le h with h | rfl
    · rw [decodeChunk_succ, List.take_append_of_le_length (by rw [decodeChunk_length]; omega),
        ih (by omega)]
    · exact List.take_of_length_le (by rw [decodeChunk_length])

/-- The paper's equation for PH-LDEC-1, 0-indexed: output `j` of a chunk is `G` applied to the
conditioning `c` and the `j` earlier outputs of the same chunk. -/
theorem decodeChunk_getElem {Cond : Type u} {V : Type v} (G : Cond → List V → V) (c : Cond)
    {j n : ℕ} (h : j < n) :
    (decodeChunk G c n)[j]'(by rw [decodeChunk_length]; exact h) = G c (decodeChunk G c j) := by
  have e := decodeChunk_take G c (Nat.succ_le_of_lt h)
  have : (decodeChunk G c n)[j]'(by rw [decodeChunk_length]; exact h)
      = ((decodeChunk G c n).take (j + 1))[j]'(by simp [decodeChunk_length]; omega) := by
    rw [List.getElem_take]
  rw [this]
  simp only [e, decodeChunk_succ]
  rw [List.getElem_append_right (by rw [decodeChunk_length])]
  simp [decodeChunk_length]

/-- Level decoder: the 0-indexed chunk `g` (the paper's chunk `g + 1 ∈ [M_l]`) is decoded from
`U(X̂_g)` alone, where `X̂_0 = x0` is the learned start latent and `xhat = [X̂_1, …, X̂_{M_l}]`
(§2.1.2 Context Converter, p.3: "conditioned on the previous level-`l` latent"). The last
latent `X̂_{M_l}` conditions no chunk of this level. -/
def decodeLevel {Hi : Type u} {Cond : Type v} {V : Type w} (U : Hi → Cond)
    (G : Cond → List V → V) (x0 : Hi) (C : ℕ) (xhat : List Hi) : List V :=
  (x0 :: xhat).dropLast.flatMap fun x => decodeChunk G (U x) C

theorem take_drop_flatMap {α : Type u} {β : Type v} (f : α → List β) {C : ℕ}
    (hf : ∀ a, (f a).length = C) :
    ∀ (L : List α) (g : ℕ) (hg : g < L.length), ((L.flatMap f).drop (g * C)).take C = f L[g]
  | a :: _, 0, _ => by simp [List.take_left' (hf a)]
  | a :: L, g + 1, hg => by
    rw [List.flatMap_cons, List.drop_append,
      List.drop_eq_nil_of_le (by rw [hf a, Nat.succ_mul]; exact Nat.le_add_left _ _),
      List.nil_append, hf a, Nat.succ_mul, Nat.add_sub_cancel]
    exact take_drop_flatMap f hf L g (Nat.lt_of_succ_lt_succ hg)

/-- `X̂^(l-1)` has `M_l · C_l` entries. -/
theorem decodeLevel_length {Hi : Type u} {Cond : Type v} {V : Type w} (U : Hi → Cond)
    (G : Cond → List V → V) (x0 : Hi) (C : ℕ) (xhat : List Hi) :
    (decodeLevel U G x0 C xhat).length = xhat.length * C := by
  simp [decodeLevel, List.length_flatMap, decodeChunk_length]

/-- PH-LDEC-1 (§2.1.2 Context Decoder, p.3, photon.txt:158-168), gate theorem: for every
converter `U`, local decoder `G`, start latent `x0`, chunk length `C` and latents
`xhat = [X̂_1, …, X̂_M]`, the 0-indexed output chunk `g < M` (positions `g·C, …, g·C + C - 1`)
equals `decodeChunk G (U X̂_g) C`: it depends on the single latent `X̂_g` (the paper's
`X̂_{g'-1}` for chunk `g' = g + 1`) and on no other latent or chunk, so chunks can be decoded
in parallel across `g`. -/
def decodeLevel_chunk_stmt : Prop :=
  ∀ (Hi : Type u) (Cond : Type v) (V : Type w) (U : Hi → Cond) (G : Cond → List V → V)
    (x0 : Hi) (C : ℕ) (xhat : List Hi) (g : ℕ) (hg : g < xhat.length),
    ((decodeLevel U G x0 C xhat).drop (g * C)).take C =
      decodeChunk G (U ((x0 :: xhat)[g]'(Nat.lt_succ_of_lt hg))) C

theorem decodeLevel_chunk : decodeLevel_chunk_stmt := by
  intro Hi Cond V U G x0 C xhat g hg
  rw [decodeLevel, take_drop_flatMap _ (fun x => decodeChunk_length G (U x) C) _ g
    (by simpa using hg), List.getElem_dropLast]

theorem decodeLevel_chunk_nonvacuous :
    ∃ (Hi : Type u) (Cond : Type v) (V : Type w) (_ : Hi → Cond) (_ : Cond → List V → V)
      (_ : Hi) (_ : ℕ) (xhat : List Hi) (g : ℕ), g < xhat.length :=
  ⟨PUnit, PUnit, PUnit, fun _ => PUnit.unit, fun _ _ => PUnit.unit, PUnit.unit, 2,
    [PUnit.unit], 0, Nat.zero_lt_one⟩

/-! ## Decoder level (PH-DEC-1) -/

/-- Level-`l` decoder (§2.1.2, p.3): learned start latent `X̂_0^(l) ∈ ℝ^{D_l}` (`d = D_l`),
converter `U^(l) : ℝ^{D_l} → ℝ^{R_l × D_{l-1}}` (`dLo = D_{l-1}`, `R = R_l`) and local
decoder `G^(l)`, with chunk length `C = C_l`. -/
structure DecLevel (C d dLo R : ℕ) where
  /-- Learned start latent `X̂_0^(l)`. -/
  x0 : Vec d
  /-- Converter `U^(l)`. -/
  U : Vec d → Fin R → Vec dLo
  /-- Local decoder `G^(l)`: next level-`(l-1)` latent from `U_{g-1}` and the chunk's prefix. -/
  G : (Fin R → Vec dLo) → List (Vec dLo) → Vec dLo

/-- `X̂^(l-1) = D^(l)(X̂^(l)) := G^(l) ∘ U^(l)(X̂^(l))` (§2.1.2, p.3, photon.txt:136-147). -/
def DecLevel.apply {C d dLo R : ℕ} (D : DecLevel C d dLo R) (xhat : List (Vec d)) :
    List (Vec dLo) :=
  decodeLevel D.U D.G D.x0 C xhat

/-! ## Two-level PHOTON (PH-FULL-1) -/

/-- A 2-level PHOTON: chunk lengths `(C1, C2)`, widths `D0, D1, D2`, converter widths
`R1, R2`, encoder caches `KV1, KV2`, and the four components. The decoder output width is the
text's `D_0` (`U^(1) ∈ ℝ^{R_1 × D_0}`); Tables 10-12 instead run the level-1 decoder and the
LM head at width 1664. Embedding and LM head are not part of this record. -/
structure Photon2 where
  C1 : ℕ
  C2 : ℕ
  D0 : ℕ
  D1 : ℕ
  D2 : ℕ
  R1 : ℕ
  R2 : ℕ
  KV1 : Type
  KV2 : Type
  enc1 : EncLevel C1 D0 D1 KV1
  enc2 : EncLevel C2 D1 D2 KV2
  dec2 : DecLevel C2 D2 D1 R2
  dec1 : DecLevel C1 D1 D0 R1

/-- PH-FULL-1 (p.3, photon.txt:129-135):
`X̂^(0) = D^(1) ∘ D^(2) ∘ E^(2) ∘ E^(1)(X^(0))` for `L = 2`. The decoder reads the encoder only
at the top (`X̂^(2) = X^(2)`); `D^(1)` consumes the decoder-side `X̂^(1)`. `forward` applies the
§2.1.2 shift at level 1 too (`decodeLevel`: chunk `g` from `X̂^(1)_{g-1}`), as PH-DEP-1 does; the
PH-FULL-1 assembly `Photon.Paper.Generation.photon2Gen` does not (see its docstring and the
`Photon.Paper.Dependency` module docstring). -/
def Photon2.forward (P : Photon2) (x : List (Vec P.D0)) : List (Vec P.D0) :=
  P.dec1.apply (P.dec2.apply (P.enc2.apply (P.enc1.apply x)))

/-- The paper's components plug into `Photon2` (Tables 10-12 pattern, inferred): level 1
chunks by pure concatenation (`D_1 = C_1·D_0`), level 2 by `linChunk` with `D_2 = D_1`, both
converters are `linConverter` with `R` outputs; `F^(l)` and `G^(l)` stay abstract. -/
example (C1 C2 D0 R : ℕ) (KV1 KV2 : Type)
    (F1 : StreamEnc (Vec (C1 * D0)) (Vec (C1 * D0)) KV1)
    (F2 : StreamEnc (Vec (C1 * D0)) (Vec (C1 * D0)) KV2)
    (W : Matrix (Fin (C1 * D0)) (Fin (C2 * (C1 * D0))) ℝ) (b : Vec (C1 * D0))
    (W1 : Matrix (Fin (R * D0)) (Fin (C1 * D0)) ℝ) (b1 : Vec (R * D0))
    (W2 : Matrix (Fin (R * (C1 * D0))) (Fin (C1 * D0)) ℝ) (b2 : Vec (R * (C1 * D0)))
    (x01 x02 : Vec (C1 * D0)) (G1 : (Fin R → Vec D0) → List (Vec D0) → Vec D0)
    (G2 : (Fin R → Vec (C1 * D0)) → List (Vec (C1 * D0)) → Vec (C1 * D0)) : Photon2 :=
  { C1, C2, D0, D1 := C1 * D0, D2 := C1 * D0, R1 := R, R2 := R, KV1, KV2,
    enc1 := ⟨concatChunk, F1⟩, enc2 := ⟨linChunk W b, F2⟩,
    dec2 := ⟨x02, linConverter R W2 b2, G2⟩, dec1 := ⟨x01, linConverter R W1 b1, G1⟩ }

/-! ## Registry -/

open Photon.Registry in
/-- Registry rows of this module (PH-FULL-1 "assembly" belongs to `Photon.Paper.Generation`). -/
def registry : List Entry :=
  [ { id := "PH-ENC-1", decl := ``EncLevel.apply, status := .interface,
      source := "§2.1.1, p.2 (photon.txt:100-111)",
      note := "E^(l) = F^(l) ∘ C^(l) on 0-indexed lists; M_l = |X^(l-1)| / C_l chunks read " ++
        "by chunkOf (positions Hier.chunkIdx0); zero padding past the end is inferred and " ++
        "unused when C_l divides the length." },
    { id := "PH-CHUNK-1", decl := ``linChunk, status := .exec,
      source := "§2.1.1 Context Chunker, p.3 (photon.txt:113-122); Tables 10-12, pp.16-17",
      note := "Concatenation (concatChunk, injective) then affine projection. Row-major " ++
        "concatenation order and the bias are inferred; Tables 10-12 level 1 is pure " ++
        "concatenation (concatChunk), level 2 is linear; the extra C_2D_1 norm weight in " ++
        "the level-2 parameter count is inferred and not modelled." },
    { id := "PH-CENC-1", decl := ``StreamEnc.run_prefix, stmt? := some ``StreamEnc.run_prefix_stmt,
      status := .proved,
      source := "§2.1.1 Context Encoder, p.3 (photon.txt:124-134); Eq.(2) p.5/p.10",
      note := "F^(l) is modelled by its streaming STEP (StreamEnc), so causality holds for " ++
        "every encoder; the theorem states it for all encoders and inputs. LLaMA block " ++
        "sizes (Tables 10-12) are not modelled." },
    { id := "PH-STEP-1", decl := ``StreamEnc, status := .interface,
      source := "§2.3.3 Recursive Decoding, p.5 (photon.txt:275-291); App. A.1 Eq.(2) and " ++
        "Assumption A.1, p.10 (photon.txt:596-621)",
      note := "STEP_F = StreamEnc.step : A → KV → X × KV, deterministic by typing " ++
        "(Assumption A.1); run_snoc is Eq.(2) over a stream. Stochastic STEP (future work) " ++
        "and GPU non-determinism are out of scope." },
    { id := "PH-DEC-1", decl := ``DecLevel.apply, status := .interface,
      source := "§2.1.2, p.3 (photon.txt:136-147)",
      note := "D^(l) = G^(l) ∘ U^(l) via decodeLevel with learned start latent x0." },
    { id := "PH-CONV-1", decl := ``linConverter, status := .exec,
      source := "§2.1.2 Context Converter, p.3 (photon.txt:149-156); Tables 10-12",
      note := "U^(l) as Linear(d → R·d', bias) = kernel-1 convolution, row-major reshape " ++
        "(inferred). R_l is a parameter; R_l = 2 is inferred from parameter counts " ++
        "(5,541,120 = 1664·2·1664 + 2·1664). Table 12's 'in d=9728/2432' labels contradict " ++
        "its parameter counts." },
    { id := "PH-LDEC-1", decl := ``decodeLevel_chunk, stmt? := some ``decodeLevel_chunk_stmt,
      nonvacuous? := some ``decodeLevel_chunk_nonvacuous, status := .proved,
      source := "§2.1.2 Context Decoder, p.3 (photon.txt:158-168)",
      note := "0-indexed chunk g ↔ paper chunk g+1 conditioned on X̂_g (inferred " ++
        "conversion). decodeChunk_getElem gives the paper's per-position equation; " ++
        "G consumes its own outputs as written (level-1 teacher forcing / Dec. (l = 1) " ++
        "Embedder of Tables 10-12 is not modelled in this row; PH-DEP-1 models it via " ++
        "Photon.Paper.Dependency.Photon2Model.decEmb and Photon.Paper.Dependency.decodeLevelTF)." },
    { id := "PH-FULL-1", decl := ``Photon2.forward, status := .interface,
      source := "§2.1.2, p.3 (photon.txt:129-135)",
      note := "L = 2 instance. Decoder output width is the text's D_0; Tables 10-12 run the " ++
        "level-1 decoder/LM head at 1664. Vocabulary projection is not included. forward " ++
        "applies the shift at level 1 (as PH-DEP-1); the assembly photon2Gen does not (see " ++
        "Photon.Paper.Generation.photon2Gen)." } ]

end Photon.Paper.Model

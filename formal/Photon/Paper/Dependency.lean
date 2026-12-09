import Photon.Paper.Model

/-!
# Dependency lag of a 2-level PHOTON (PH-DEP-1)

PH-DEP-1 is **derived**, not stated in the paper: it follows from the decoder equations of
§2.1.2 (p.3, photon.txt:149-168) together with the overall map PH-FULL-1 (p.3), under the
**interpretive assumption that the shifted conditioning `U(X̂_{g-1})` applies at every level**,
as the equations are written (inventory open question: only official code could settle whether
the shift is used below the top level; none is available).

**Two readings of the level-1 shift.** `Photon.Paper.Model.Photon2.forward` (PH-FULL-1 main)
applies the shift at level 1 as this module does. Below the top level this reading does not fit
Def A.2/A.3 (App. A.2, pp.10-11, photon.txt:630-677: the top-down decoders run "conditioned on
the current top-level state `X_g^(L)`"): under the shift, the first level-0 chunk of
meta-context `g + 1` (level-1 chunk `h = g·C_2 + 1`) is conditioned on `X̂^(1)_{g·C_2}`, which
is decoded from `X^(2)_{g-1}`, not from `X_g`. The PH-FULL-1 assembly
`Photon.Paper.Generation.photon2Gen`, the model HierGen/RecGen and Theorem A.6 are instantiated
with, therefore uses the other reading, with no shift below the top level: level-0 chunk `h` is
conditioned on `X̂^(1)_h`. `Dep(i)` below does not describe that model. Under the no-shift
reading with the same teacher forcing, the set is
`{1, …, (⌈h/C_2⌉-1)·C_1C_2} ∪ {(h-1)C_1 + 1, …, i - 1}`; with `C = (4, 4)`, token 17 then
depends on tokens 1-16 (here: none) and token 33 on tokens 1-32 (here: 1-16). `photon2Gen` has
no token feedback either, so there the own-chunk part is absent.

For `L = 2`, token `i` (1-indexed), `h = ⌈i/C_1⌉` and `g' = ⌈(h-1)/C_2⌉`, the logits at
position `i` depend only on
`Dep(i) = {1, …, (g'-1)·C_1C_2} ∪ {(h-1)C_1 + 1, …, i - 1}` (`depSet2`): the earlier tokens of
the own level-1 chunk, and the tokens summarized by the top-level state `X^(2)_{g'-1}` that
decodes `X̂^(1)_{h-1}`; learned start latents stand in when `h = 1` or `g' ≤ 1`. With
`C = (4, 4)`, tokens 17-20 depend on no token outside their own chunk, and token 33 depends on
tokens 1-16 but not on 17-32.

## Model (`Photon2Model`)

Built from the components of `Photon.Paper.Model`:
* token embedding `emb : Tok → ℝ^{D_0}` (`X^(0)`, §2.1 p.2);
* level-1 encoder `enc1 : EncLevel C_1 D_0 D_1` and level-2 encoder `enc2 : EncLevel C_2 D_1 D_2`
  (`E^(l) = F^(l) ∘ C^(l)`, chunker via `chunkOf`, causal `F^(l)` as a `StreamEnc`);
* level-2 decoder `dec2 : DecLevel C_2 D_2 D_1 R_2`, run by `DecLevel.apply` = `decodeLevel`:
  chunk `g` of `X̂^(1)` is `decodeChunk G^(2) (U^(2)(X̂^(2)_{g-1})) C_2`, with `X̂^(2) = X^(2)`
  (the decoder reads the encoder only at the top, PH-FULL-1) and the learned start latent for
  `g = 1`; `G^(2)` consumes its own outputs, as written;
* level-1 decoder `dec1 : DecLevel C_1 D_1 D'_0 R_1`, **teacher-forced** (inferred: during
  training the in-chunk inputs of the token-level decoder are the true tokens, embedded by the
  separate Dec. (l = 1) Embedder of Tables 10-12, `decEmb`): `decodeLevelTF`;
* vocabulary head `head : ℝ^{D'_0} → Out` ("`X̂^(0)` is projected onto the vocabulary logits",
  p.3). `D'_0` is the text's `D_0` (`U^(1) ∈ ℝ^{R_1 × D_0}`); Tables 10-12 run the level-1
  decoder at `D_1`, so it is a separate width `Dd`.

`Photon2Model.logits t i` runs this pipeline on the token prefix `t_1, …, t_N` with
`N = i·C_1C_2` (a multiple of `C_1C_2`, the paper's divisibility assumption, covering position
`i`) and reads position `i`. The dependency structure is not built into `logits`; it comes out
of the architecture: encoder causality (`StreamEnc.run_prefix`, via `run_take`,
`EncLevel_apply_take_congr`), the chunk shift of `decodeLevel` (`decodeLevel_chunk`, via
`decodeLevel_getD_congr`) and the per-chunk teacher forcing (`decodeLevelTF_getElem?`).

Gate: `photon2_noninterference : photon2_noninterference_stmt`.
-/

namespace Photon.Paper.Dependency

open Finset Photon.Paper.Model

universe u v w

/-! ## The dependency set -/

/-- `Dep(i)` of PH-DEP-1 for `L = 2` (1-indexed tokens): `h = ⌈i/C_1⌉` (the level-1 chunk of
`i`), `g' = ⌈(h-1)/C_2⌉` (the level-2 chunk holding `X̂^(1)_{h-1}`), and
`Dep(i) = {1, …, (g'-1)·C_1C_2} ∪ {(h-1)C_1 + 1, …, i - 1}`. -/
def depSet2 (C1 C2 i : ℕ) : Finset ℕ :=
  let h := (i + C1 - 1) / C1
  let g' := (h - 1 + C2 - 1) / C2
  Icc 1 ((g' - 1) * (C1 * C2)) ∪ Ico ((h - 1) * C1 + 1) i

/-- Tokens 17-20 (`C = (4, 4)`) see no token outside their own chunk. -/
example : depSet2 4 4 17 = ∅ := by decide

example : depSet2 4 4 21 = Icc 1 16 := by decide

/-- Token 33 depends on tokens 1-16 but not on 17-32. -/
example : depSet2 4 4 33 = Icc 1 16 := by decide

/-! ## List helpers -/

theorem getD_take_congr {α : Type u} {l l' : List α} {m k : ℕ} (d : α)
    (h : l.take m = l'.take m) (hk : k < m) : l.getD k d = l'.getD k d := by
  have e := congrArg (·[k]?) h
  simp only [List.getElem?_take, hk, ite_true] at e
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, e]

theorem getD_drop_take {α : Type u} (l : List α) {a b c : ℕ} (d : α) (h : b < c) :
    ((l.drop a).take c).getD b d = l.getD (a + b) d := by
  simp [List.getD_eq_getElem?_getD, h, List.getElem?_drop]

/-! ## Encoder causality over prefixes -/

/-- Causality of `F^(l)` (PH-CENC-1) in prefix form: the first `m` outputs are the outputs on
the first `m` inputs. Derived from the gate `StreamEnc.run_prefix`. -/
theorem run_take {A : Type u} {X : Type v} {KV : Type w} (F : StreamEnc A X KV) (L : List A)
    (m : ℕ) : (F.run L).1.take m = (F.run (L.take m)).1 := by
  rcases le_or_gt m L.length with h | h
  · have e := StreamEnc.run_prefix A X KV F (L.take m) (L.drop m)
    rwa [List.take_append_drop, List.length_take_of_le h] at e
  · rw [List.take_of_length_le h.le, List.take_of_length_le]
    rw [StreamEnc.run, StreamEnc.runFrom_length]
    exact h.le

theorem EncLevel_apply_length {C dLo d : ℕ} {KV : Type} (E : EncLevel C dLo d KV)
    (xs : List (Vec dLo)) : (E.apply xs).length = xs.length / C := by
  simp [EncLevel.apply, StreamEnc.run, StreamEnc.runFrom_length]

/-- `E^(l) = F^(l) ∘ C^(l)` is causal at chunk granularity: the first `m` level-`l` states depend
only on the first `m·C_l` level-`(l-1)` states (for inputs of equal length). -/
theorem EncLevel_apply_take_congr {C dLo d : ℕ} {KV : Type} (E : EncLevel C dLo d KV)
    {xs ys : List (Vec dLo)} (m : ℕ) (hl : xs.length = ys.length)
    (h : xs.take (m * C) = ys.take (m * C)) : (E.apply xs).take m = (E.apply ys).take m := by
  simp only [EncLevel.apply, run_take, hl, ← List.map_take, List.take_range]
  congr 2
  apply List.map_congr_left
  intro g hg
  have hg : g < m := lt_of_lt_of_le (List.mem_range.1 hg) (min_le_left _ _)
  congr 1
  funext i
  refine getD_take_congr 0 h (lt_of_lt_of_le ?_ (Nat.mul_le_mul_right C hg))
  rw [Nat.succ_mul]
  exact Nat.add_lt_add_left i.2 _

/-! ## Decoder chunk shift -/

/-- PH-LDEC-1 pointwise: position `q` of `decodeLevel` depends on the latent list only through
the conditioning latent `(x0 :: xhat)[q / C]` (the paper's `X̂_{g-1}` of its chunk `g`). -/
theorem decodeLevel_getD_congr {Hi : Type u} {Cond : Type v} {V : Type w} (U : Hi → Cond)
    (G : Cond → List V → V) (x0 : Hi) (C : ℕ) {xhat xhat' : List Hi} (q : ℕ) (d : V)
    (hl : xhat.length = xhat'.length)
    (h : (x0 :: xhat).getD (q / C) x0 = (x0 :: xhat').getD (q / C) x0) :
    (decodeLevel U G x0 C xhat).getD q d = (decodeLevel U G x0 C xhat').getD q d := by
  by_cases hq : q < xhat.length * C
  · have hC : 0 < C := Nat.pos_of_ne_zero fun h0 => by simp [h0] at hq
    have key : ∀ l : List Hi, q / C < l.length →
        (decodeLevel U G x0 C l).getD q d =
          (decodeChunk G (U ((x0 :: l).getD (q / C) x0)) C).getD (q % C) d := by
      intro l hg
      have e := decodeLevel_chunk Hi Cond V U G x0 C l (q / C) hg
      have e2 : (x0 :: l).getD (q / C) x0 = (x0 :: l)[q / C]'(Nat.lt_succ_of_lt hg) := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem]; rfl
      rw [e2, ← e, getD_drop_take _ d (Nat.mod_lt q hC), Nat.div_add_mod']
    rw [key xhat ((Nat.div_lt_iff_lt_mul hC).2 hq),
      key xhat' ((Nat.div_lt_iff_lt_mul hC).2 (hl ▸ hq)), h]
  · have h1 : (decodeLevel U G x0 C xhat).length ≤ q := by rw [decodeLevel_length]; omega
    have h2 : (decodeLevel U G x0 C xhat').length ≤ q := by
      rw [decodeLevel_length, ← hl]; omega
    rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_eq_none h1,
      List.getElem?_eq_none h2]

/-! ## Teacher-forced level-1 decoder -/

/-- Teacher-forced level decoder (inferred training mode of the level-1 decoder, Tables 10-12
Dec. (l = 1) Embedder): the 0-indexed output `p`, i.e. position `j = p % C` of 0-indexed chunk
`g = p / C` (the paper's `X̂_{I_{g+1}, j+1}`), is
`G(U(X̂_g), [x_{g·C}, …, x_{g·C + j - 1}])` with `X̂_0 = x0` the learned start latent: the
paper's `X̂_{I_g,j} = G(U_{g-1}, X̂_{I_g,<j})` (p.3) with the in-chunk prefix taken from the true
inputs `xs` instead of the decoder's own outputs. One chunk per latent of `xhat`. -/
def decodeLevelTF {Hi : Type u} {Cond : Type v} {V : Type w} (U : Hi → Cond)
    (G : Cond → List V → V) (x0 : Hi) (C : ℕ) (xhat : List Hi) (xs : List V) : List V :=
  (List.range (xhat.length * C)).map fun p =>
    G (U ((x0 :: xhat).getD (p / C) x0)) ((xs.drop (p / C * C)).take (p % C))

theorem decodeLevelTF_getElem? {Hi : Type u} {Cond : Type v} {V : Type w} (U : Hi → Cond)
    (G : Cond → List V → V) (x0 : Hi) (C : ℕ) (xhat : List Hi) (xs : List V) (p : ℕ) :
    (decodeLevelTF U G x0 C xhat xs)[p]? =
      if p < xhat.length * C then
        some (G (U ((x0 :: xhat).getD (p / C) x0)) ((xs.drop (p / C * C)).take (p % C)))
      else none := by
  split_ifs with hp <;> simp [decodeLevelTF, hp]

/-! ## Two-level token model -/

/-- A 2-level PHOTON language model over tokens `Tok` with logits in `Out` (see the module
docstring). `Dd` is the decoder-side token width `D'_0` (text: `D_0`; Tables 10-12: `D_1`). -/
structure Photon2Model (Tok Out : Type) where
  C1 : ℕ
  C2 : ℕ
  D0 : ℕ
  D1 : ℕ
  D2 : ℕ
  Dd : ℕ
  R1 : ℕ
  R2 : ℕ
  KV1 : Type
  KV2 : Type
  /-- Enc. (l = 1) Embedder: `X^(0)_i = emb t_i`. -/
  emb : Tok → Vec D0
  /-- `E^(1) = F^(1) ∘ C^(1)`. -/
  enc1 : EncLevel C1 D0 D1 KV1
  /-- `E^(2) = F^(2) ∘ C^(2)`. -/
  enc2 : EncLevel C2 D1 D2 KV2
  /-- `D^(2) = G^(2) ∘ U^(2)` with start latent `X̂^(2)_0`. -/
  dec2 : DecLevel C2 D2 D1 R2
  /-- `D^(1) = G^(1) ∘ U^(1)` with start latent `X̂^(1)_0`, run teacher-forced. -/
  dec1 : DecLevel C1 D1 Dd R1
  /-- Dec. (l = 1) Embedder: teacher-forced in-chunk inputs of `G^(1)`. -/
  decEmb : Tok → Vec Dd
  /-- LM head: `X̂^(0)_i ↦` logits of token `i`. -/
  head : Vec Dd → Out

namespace Photon2Model

variable {Tok Out : Type}

/-- The pipeline on a token list `t_1, …, t_T`: `X^(1) = E^(1)(emb t)`, `X^(2) = E^(2)(X^(1))`,
`X̂^(1) = D^(2)(X^(2))`, then the teacher-forced `D^(1)` and the LM head. Output position `k`
(0-indexed) is the logits of token `k + 1`. -/
def forward (P : Photon2Model Tok Out) (ts : List Tok) : List Out :=
  (decodeLevelTF P.dec1.U P.dec1.G P.dec1.x0 P.C1
      (P.dec2.apply (P.enc2.apply (P.enc1.apply (ts.map P.emb)))) (ts.map P.decEmb)).map P.head

/-- Logits of token `i` (1-indexed) for the token stream `t` (`t k` is the paper's `t_k`):
`forward` on the prefix `t_1, …, t_N`, `N = i·C_1C_2`, read at position `i`. -/
def logits (P : Photon2Model Tok Out) (t : ℕ → Tok) (i : ℕ) : Out :=
  (P.forward ((List.range (i * (P.C1 * P.C2))).map fun k => t (k + 1))).getD (i - 1) (P.head 0)

/-- Architecture-level dependency lag: for token lists of equal length, output `p` (0-indexed)
of `forward` depends only on
* the global prefix of `K = ((p / C_1 - 1) / C_2)·C_1C_2` tokens, which the encoders summarize
  into the top-level state `X^(2)` that conditions the level-2 chunk holding `X̂^(1)` of the
  previous level-1 chunk (nothing when `p / C_1 = 0`, i.e. the start latent `X̂^(1)_0`); and
* the earlier tokens `p / C_1 · C_1, …, p - 1` of the own level-1 chunk (teacher forcing). -/
theorem forward_getD_congr (P : Photon2Model Tok Out) {ts ts' : List Tok} (p : ℕ) (d : Out)
    (hl : ts.length = ts'.length)
    (hglob : ts.take ((p / P.C1 - 1) / P.C2 * (P.C1 * P.C2)) =
      ts'.take ((p / P.C1 - 1) / P.C2 * (P.C1 * P.C2)))
    (hloc : (ts.drop (p / P.C1 * P.C1)).take (p % P.C1) =
      (ts'.drop (p / P.C1 * P.C1)).take (p % P.C1)) :
    (P.forward ts).getD p d = (P.forward ts').getD p d := by
  unfold forward
  set x1 := P.enc1.apply (ts.map P.emb)
  set x1' := P.enc1.apply (ts'.map P.emb)
  set x2 := P.enc2.apply x1
  set x2' := P.enc2.apply x1'
  have hx1 : x1.length = x1'.length := by simp [x1, x1', EncLevel_apply_length, hl]
  have hx2 : x2.length = x2'.length := by simp only [x2, x2', EncLevel_apply_length, hx1]
  have hxh : (P.dec2.apply x2).length = (P.dec2.apply x2').length := by
    simp only [DecLevel.apply, decodeLevel_length, hx2]
  have hcond : (P.dec1.x0 :: P.dec2.apply x2).getD (p / P.C1) P.dec1.x0 =
      (P.dec1.x0 :: P.dec2.apply x2').getD (p / P.C1) P.dec1.x0 := by
    rcases hq : p / P.C1 with _ | q
    · rfl
    simp only [List.getD_cons_succ, DecLevel.apply]
    apply decodeLevel_getD_congr _ _ _ _ _ _ hx2
    rcases hr : q / P.C2 with _ | r
    · rfl
    simp only [List.getD_cons_succ]
    refine getD_take_congr _ (m := r + 1) ?_ (Nat.lt_succ_self r)
    apply EncLevel_apply_take_congr _ _ hx1
    apply EncLevel_apply_take_congr _ _ (by simp [hl])
    rw [hq, Nat.add_sub_cancel, hr] at hglob
    rw [← List.map_take, ← List.map_take, Nat.mul_assoc, Nat.mul_comm P.C2 P.C1, hglob]
  have hlocal : ((ts.map P.decEmb).drop (p / P.C1 * P.C1)).take (p % P.C1) =
      ((ts'.map P.decEmb).drop (p / P.C1 * P.C1)).take (p % P.C1) := by
    rw [← List.map_drop, ← List.map_take, hloc, List.map_take, List.map_drop]
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD]
  simp only [List.getElem?_map, decodeLevelTF_getElem?, hxh, hcond, hlocal]

end Photon2Model

/-! ## PH-DEP-1 -/

/-- PH-DEP-1 (derived from §2.1.2 Context Converter / Context Decoder, p.3, photon.txt:149-168,
and PH-FULL-1, p.3; not stated in the paper), under the interpretive assumption that the shifted
conditioning `U(X̂_{g-1})` applies at every level (built into `Photon2Model`): for every 2-level
PHOTON language model and all token streams `t, t'`, if `t` and `t'` agree on `Dep(i)`, the
logits of token `i` coincide. -/
def photon2_noninterference_stmt : Prop :=
  ∀ (Tok Out : Type) (P : Photon2Model Tok Out) (t t' : ℕ → Tok) (i : ℕ),
    (∀ k ∈ depSet2 P.C1 P.C2 i, t k = t' k) → P.logits t i = P.logits t' i

theorem photon2_noninterference : photon2_noninterference_stmt := by
  intro Tok Out P t t' i hdep
  rcases Nat.eq_zero_or_pos P.C1 with h1 | h1
  · simp [Photon2Model.logits, h1]
  rcases Nat.eq_zero_or_pos P.C2 with h2 | h2
  · simp [Photon2Model.logits, h2]
  rcases Nat.eq_zero_or_pos i with hi | hi
  · simp [Photon2Model.logits, hi]
  -- `h = (i-1)/C1 + 1` and `g' - 1 = ((i-1)/C1 - 1)/C2`
  have hh : (i + P.C1 - 1) / P.C1 = (i - 1) / P.C1 + 1 := by
    rw [show i + P.C1 - 1 = i - 1 + P.C1 by omega, Nat.add_div_right _ h1]
  have hg : ((i - 1) / P.C1 + P.C2 - 1) / P.C2 - 1 = ((i - 1) / P.C1 - 1) / P.C2 := by
    generalize (i - 1) / P.C1 = a
    cases a with
    | zero => simp [Nat.div_eq_of_lt (Nat.sub_lt h2 Nat.one_pos)]
    | succ a => rw [show a + 1 + P.C2 - 1 = a + P.C2 by omega, Nat.add_div_right _ h2]; simp
  have mem : ∀ k, k ∈ depSet2 P.C1 P.C2 i ↔
      (1 ≤ k ∧ k ≤ ((i - 1) / P.C1 - 1) / P.C2 * (P.C1 * P.C2)) ∨
        ((i - 1) / P.C1 * P.C1 + 1 ≤ k ∧ k < i) := by
    intro k
    simp only [depSet2, Finset.mem_union, Finset.mem_Icc, Finset.mem_Ico, hh, Nat.add_sub_cancel,
      hg]
  unfold Photon2Model.logits
  apply Photon2Model.forward_getD_congr
  · simp
  · apply List.ext_getElem (by simp)
    intro n hn _
    simp only [List.getElem_take, List.getElem_map, List.getElem_range]
    apply hdep
    rw [mem]
    left
    simp only [List.length_take, List.length_map, List.length_range] at hn
    omega
  · apply List.ext_getElem (by simp)
    intro n hn _
    simp only [List.getElem_take, List.getElem_drop, List.getElem_map, List.getElem_range]
    apply hdep
    rw [mem]
    right
    simp only [List.length_take, List.length_drop, List.length_map, List.length_range] at hn
    have := Nat.div_add_mod' (i - 1) P.C1
    omega

/-- A concrete 2-level model with the paper's chunk lengths `C = (4, 4)` (Tables 10-12), built
from the `Photon.Paper.Model` components: concatenation chunker at level 1 (`D_1 = C_1·D_0`),
linear chunker at level 2 (`linChunk`), running-sum causal encoders (`X_g = Σ_{g'' ≤ g} A_{g''}`),
linear converters (`linConverter`, `R = 1`), local decoders `G(c, prefix) = c_1 + Σ prefix`, and
embeddings / head on `ℝ^1`. Every component reads its inputs. -/
noncomputable def demoModel : Photon2Model ℕ ℝ where
  C1 := 4
  C2 := 4
  D0 := 1
  D1 := 4 * 1
  D2 := 4 * 1
  Dd := 1
  R1 := 1
  R2 := 1
  KV1 := Vec (4 * 1)
  KV2 := Vec (4 * 1)
  emb n := fun _ => n
  enc1 := ⟨concatChunk, ⟨0, fun a kv => (a + kv, a + kv)⟩⟩
  enc2 := ⟨linChunk (fun _ _ => 1) 0, ⟨0, fun a kv => (a + kv, a + kv)⟩⟩
  dec2 := ⟨0, linConverter 1 (fun _ _ => 1) 0, fun c prev => c 0 + prev.sum⟩
  dec1 := ⟨0, linConverter 1 (fun _ _ => 1) 0, fun c prev => c 0 + prev.sum⟩
  decEmb n := fun _ => n
  head v := v 0

/-- The premise is satisfiable with streams that differ on tokens 17-32 and beyond: for token
`i = 33` of `demoModel`, `t k = k` and `t' k = if k ≤ 16 then k else 0` agree on
`Dep(33) = {1, …, 16}`. -/
theorem photon2_noninterference_nonvacuous :
    ∃ (Tok Out : Type) (P : Photon2Model Tok Out) (t t' : ℕ → Tok) (i : ℕ),
      ∀ k ∈ depSet2 P.C1 P.C2 i, t k = t' k :=
  ⟨ℕ, ℝ, demoModel, fun k => k, fun k => if k ≤ 16 then k else 0, 33, by
    intro k hk
    change k ∈ depSet2 4 4 33 at hk
    rw [show depSet2 4 4 33 = Icc 1 16 by decide, Finset.mem_Icc] at hk
    simp [hk.2]⟩

/-! ## Registry -/

open Photon.Registry in
/-- Registry row of this module. -/
def registry : List Entry :=
  [ { id := "PH-DEP-1", decl := ``photon2_noninterference,
      stmt? := some ``photon2_noninterference_stmt,
      nonvacuous? := some ``photon2_noninterference_nonvacuous, status := .proved,
      source := "Derived from §2.1.2 Context Converter / Context Decoder, p.3 " ++
        "(photon.txt:149-168) with PH-FULL-1 (p.3); not stated in the paper",
      note := "Derived, under the interpretive assumption that the shifted conditioning " ++
        "U(X̂_{g-1}) applies at every level (built into Photon2Model, as in Photon2.forward). " ++
        "§2.1.2 writes the shift at every level, but below the top level it conflicts with " ++
        "Def A.2/A.3 (decoders conditioned on X_g): the first level-0 chunk of meta-context " ++
        "g+1 would need X̂^(1)_{g·C2}, which is decoded from X_{g-1}. The PH-FULL-1 assembly " ++
        "photon2Gen (HierGen/RecGen, Thm A.6) therefore uses no shift below the top level, " ++
        "and Dep(i) does not describe it. Under that reading the set is " ++
        "{1..(⌈h/C2⌉-1)·C1C2} ∪ own-chunk prefix (photon2Gen, without token feedback, drops " ++
        "the prefix); for C = (4, 4), token 17 then depends on tokens 1-16 (module " ++
        "docstring). Inferred modelling choices: the " ++
        "level-1 decoder is teacher-forced on the true tokens through a separate Dec. (l = 1) " ++
        "Embedder (Tables 10-12), the level-2 decoder consumes its own outputs as written, " ++
        "logits t i runs the pipeline on the prefix t_1..t_N with N = i*C1*C2, and tokens " ++
        "are 1-indexed. Dep(i) = depSet2 C1 C2 i; e.g. depSet2 4 4 17 = ∅ and " ++
        "depSet2 4 4 33 = Icc 1 16 (decide). The statement has no positivity premise: " ++
        "C1 = 0, C2 = 0 or i = 0 give the empty prefix." } ]

end Photon.Paper.Dependency

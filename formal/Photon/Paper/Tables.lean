import Mathlib.Tactic.NormNum
import Photon.Registry.Types

/-!
# PHOTON tables, setup and parameter counts

Rows PH-KV-4, PH-TPM-1, PH-T1, PH-T2, PH-T3, PH-ALPHA, PH-FIG5, PH-EXP-1, PH-EXP-2, PH-PARAM-1,
PH-PARAM-2 of PHOTON (arXiv:2512.20687v2).

* Tables 1–3 (pp.6, 7, 12) are recorded as exact rationals (the printed decimals). Their
  measured values are empirical; only their arithmetic is checked here (spec §2).
* PH-TPM-1: `TPM := Throughput / Memory` (p.6); every printed TPM of Tables 1–3 is the printed
  throughput over the printed memory, rounded to two decimals (`tpm_reproduces`).
* Tables 4–12 (pp.15–17): parameter counts as `ℕ`. The LLaMA block formula reproduces every
  stack row and every table total sums (`param_rows`, PH-PARAM-1); the per-level widths
  `D_0`, `D_1 = C_1·D_0`, `D_2 = D_1` reproduce the width-dependent rows (`level_widths`,
  PH-PARAM-2).
* Setup (PH-EXP-1, PH-EXP-2), the α sweep (PH-ALPHA, Fig. 4) and the training curves (PH-FIG5,
  Fig. 5) are recorded as data.
* PH-KV-4: per-token KV bytes predicted by an inferred cost model, against the measured memory.
-/

namespace Photon.Paper.Tables

/-! ## Index types -/

/-- Model sizes of Tables 1 and 4–12: 600M, 900M, 1.2B. -/
inductive Size where
  | m600 | m900 | b1_2

/-- Architectures compared in Table 1 (p.6). -/
inductive Arch where
  | vanilla | block | photon

/-- Generation schedules of Table 2 (p.7): HierGen and RecGen. -/
inductive Gen where
  | hierGen | recGen

/-- Chunk lengths `(C_1, C_2)` of Table 3 (p.12): `(2, 2)` and `(4, 4)`. -/
inductive Chunks where
  | c22 | c44

/-! ## Tables 1–3 (PH-T1, PH-T2, PH-T3) -/

/-- The efficiency columns of Tables 1–3 (p.6 Evaluation; Table 1 caption): TPM in
K tokens/s/GiB, Memory in GiB per sample (KV cache), Throughput in K tokens/s, each under the
prefill-heavy (PF) and decode-heavy (DE) regimes. Printed decimals as exact rationals. -/
structure Eff where
  tpmPF : ℚ
  tpmDE : ℚ
  memPF : ℚ
  memDE : ℚ
  thrPF : ℚ
  thrDE : ℚ

/-- A row of Table 1: efficiency, WikiText perplexity and zero-shot accuracy (%) on HellaSwag,
SciQ and ARC-Easy. -/
structure T1Row where
  eff : Eff
  wikiPPL : ℚ
  hs : ℚ
  sciq : ℚ
  arce : ℚ

/-- PH-T1: Table 1 (p.6), "Inference efficiency and language modeling quality for PHOTON and
Vanilla/Block Transformer baselines at matched model sizes". Read from the PDF page. -/
def table1 : Arch → Size → T1Row
  | .vanilla, .m600 => ⟨⟨3.24, 7.35, 0.275, 0.230, 0.89, 1.69⟩, 22.3793, 41.24, 72.30, 43.94⟩
  | .vanilla, .m900 => ⟨⟨3.99, 6.61, 0.298, 0.354, 1.19, 2.34⟩, 20.4102, 44.72, 76.10, 47.73⟩
  | .vanilla, .b1_2 => ⟨⟨1.21, 2.56, 0.439, 0.390, 0.53, 1.00⟩, 19.6831, 45.65, 81.50, 49.33⟩
  | .block, .m600 => ⟨⟨562.73, 1528.71, 0.044, 0.031, 24.76, 47.39⟩, 27.2478, 37.01, 70.30, 42.63⟩
  | .block, .m900 => ⟨⟨485.74, 1386.05, 0.054, 0.038, 26.23, 52.67⟩, 26.3706, 37.06, 71.20, 43.43⟩
  | .block, .b1_2 => ⟨⟨205.00, 540.20, 0.070, 0.051, 14.35, 27.55⟩, 22.8429, 41.74, 74.90, 45.83⟩
  | .photon, .m600 => ⟨⟨1262.58, 3062.17, 0.031, 0.023, 39.14, 70.43⟩, 29.9055, 35.49, 67.70, 42.97⟩
  | .photon, .m900 => ⟨⟨1141.62, 2797.04, 0.037, 0.027, 42.24, 75.52⟩, 26.2325, 38.24, 69.00, 44.32⟩
  | .photon, .b1_2 => ⟨⟨543.86, 1216.67, 0.044, 0.036, 23.93, 43.80⟩, 23.7863, 40.70, 69.30, 46.25⟩

/-- PH-T2: Table 2 (p.7), "Inference efficiency gains from RecGen over standard HierGen for
600M PHOTON model". -/
def table2 : Gen → Eff
  | .hierGen => ⟨1262.58, 3062.17, 0.031, 0.023, 39.14, 70.43⟩
  | .recGen => ⟨2828.06, 13642.50, 0.031, 0.012, 87.67, 163.71⟩

/-- A column of Table 3: efficiency, WikiText PPL and average zero-shot accuracy (%). -/
structure T3Col where
  eff : Eff
  ppl : ℚ
  acc : ℚ

/-- PH-T3: Table 3 (p.12, App. B.2), "Ablation study of chunk length" (600M PHOTON, `L = 2`,
one run per configuration, no error bars). -/
def table3 : Chunks → T3Col
  | .c22 => ⟨⟨175.45, 418.30, 0.066, 0.053, 11.58, 22.17⟩, 24.28, 52.01⟩
  | .c44 => ⟨⟨1262.58, 3062.17, 0.031, 0.023, 39.14, 70.43⟩, 29.91, 48.72⟩

/-- Table 2's HierGen column and Table 3's `(4, 4)` column repeat Table 1's PHOTON 600M row;
Table 3's accuracy is the mean of Table 1's three zero-shot scores and its PPL is Table 1's
WikiText PPL rounded to two decimals. -/
theorem tables_consistent :
    table2 .hierGen = (table1 .photon .m600).eff ∧ (table3 .c44).eff = (table1 .photon .m600).eff ∧
    (table3 .c44).acc =
      ((table1 .photon .m600).hs + (table1 .photon .m600).sciq + (table1 .photon .m600).arce) / 3 ∧
    |(table3 .c44).ppl - (table1 .photon .m600).wikiPPL| ≤ 1 / 200 := by
  refine ⟨rfl, rfl, ?_, ?_⟩ <;> norm_num [table1, table3]

/-- §3.1 text (p.6) restates Table 1 per size to one decimal, as PHOTON over Vanilla:
PF memory reduction, PF throughput gain, DE memory reduction, DE throughput gain. -/
def table1Text : Size → ℚ × ℚ × ℚ × ℚ
  | .m600 => (8.9, 44.0, 10.0, 41.7)
  | .m900 => (8.1, 35.5, 13.1, 32.3)
  | .b1_2 => (10.0, 45.2, 10.8, 43.8)

/-- The §3.1 ratios (p.6) agree with Table 1 to the text's one decimal. -/
theorem table1_text_ratios (s : Size) :
    |(table1 .vanilla s).eff.memPF / (table1 .photon s).eff.memPF - (table1Text s).1| ≤ 1 / 20 ∧
    |(table1 .photon s).eff.thrPF / (table1 .vanilla s).eff.thrPF - (table1Text s).2.1| ≤ 1 / 20 ∧
    |(table1 .vanilla s).eff.memDE / (table1 .photon s).eff.memDE - (table1Text s).2.2.1| ≤ 1 / 20 ∧
    |(table1 .photon s).eff.thrDE / (table1 .vanilla s).eff.thrDE - (table1Text s).2.2.2| ≤
      1 / 20 := by
  cases s <;> norm_num [table1, table1Text]

/-- The §3.2 text (p.7) restates Table 2: PF throughput and TPM "≈2.2×", DE throughput "≈2.3×",
DE memory "≈1.9×", DE TPM "4.5×". -/
theorem table2_text_ratios :
    |(table2 .recGen).thrPF / (table2 .hierGen).thrPF - 2.2| ≤ 1 / 20 ∧
    |(table2 .recGen).tpmPF / (table2 .hierGen).tpmPF - 2.2| ≤ 1 / 20 ∧
    |(table2 .recGen).thrDE / (table2 .hierGen).thrDE - 2.3| ≤ 1 / 20 ∧
    |(table2 .hierGen).memDE / (table2 .recGen).memDE - 1.9| ≤ 1 / 20 ∧
    |(table2 .recGen).tpmDE / (table2 .hierGen).tpmDE - 4.5| ≤ 1 / 20 := by
  norm_num [table2]

/-! ## TPM (PH-TPM-1) -/

/-- PH-TPM-1 (p.6 Evaluation): "TPM = Throughput/Memory in K tokens/s/GiB". -/
def tpm (thr mem : ℚ) : ℚ := thr / mem

/-- The printed TPM of a column is the printed throughput over the printed memory, rounded to
the table's two decimals (`|Δ| ≤ 0.005`), in both regimes. -/
def Eff.TpmRounded (e : Eff) : Prop :=
  |tpm e.thrPF e.memPF - e.tpmPF| ≤ 1 / 200 ∧ |tpm e.thrDE e.memDE - e.tpmDE| ≤ 1 / 200

/-- PH-TPM-1 (p.6; Tables 1–3): every TPM entry of Tables 1, 2 and 3 reproduces from the
same column's Throughput / Memory within the tables' rounding. The match is to the printed
(already rounded) memory, so TPM was computed from the rounded memory (inferred). -/
def tpm_reproduces_stmt : Prop :=
  (∀ a s, (table1 a s).eff.TpmRounded) ∧ (∀ g, (table2 g).TpmRounded) ∧
    ∀ c, (table3 c).eff.TpmRounded

theorem tpm_reproduces : tpm_reproduces_stmt := by
  refine ⟨fun a s => ?_, fun g => ?_, fun c => ?_⟩
  · cases a <;> cases s <;> norm_num [Eff.TpmRounded, tpm, table1]
  · cases g <;> norm_num [Eff.TpmRounded, tpm, table2]
  · cases c <;> norm_num [Eff.TpmRounded, tpm, table3]

/-! ## Setup and figures (PH-EXP-1, PH-EXP-2, PH-ALPHA, PH-FIG5) -/

/-- Training and model setup (PH-EXP-1). -/
structure Setup where
  /-- Number of levels `L` (§3.1, p.6). -/
  L : ℕ
  /-- Chunk lengths `C_1`, `C_2` (§3.1, p.6). -/
  C1 : ℕ
  C2 : ℕ
  /-- Recursive-loss weight `α` in the main results (§3.1, p.6; C.1, p.14). -/
  alpha : ℚ
  /-- Vocabulary size `#(V)` of the LLaMA tokenizer (C.1, p.14). -/
  vocab : ℕ
  /-- Pile-uncopyrighted documents and tokens (C.1, p.13). -/
  documents : ℕ
  tokens : ℕ
  /-- Total batch size, context window, epochs (C.1, p.14; context 2048 also §3, p.5). -/
  batch : ℕ
  context : ℕ
  epochs : ℕ
  /-- Adam learning rate `3 × 10^-4` and warm-up steps (C.1, p.14). -/
  lr : ℚ
  warmup : ℕ

/-- PH-EXP-1 (§3, p.5; §3.1, p.6; C.1, pp.13–14). Other setup facts not encoded as numbers:
LLaMA architecture, DGX H200, baselines matched approximately in parameter count and in total
training FLOPs. -/
def setup : Setup :=
  { L := 2, C1 := 4, C2 := 4, alpha := 0, vocab := 32000, documents := 177008913,
    tokens := 134217728000, batch := 256, context := 2048, epochs := 1, lr := 3 / 10000,
    warmup := 3000 }

/-- Derived (inferred: one epoch, batch counted in 2048-token sequences): the run has exactly
`134,217,728,000 / (256·2048) = 256,000` steps, consistent with Fig. 5's x-axis (≈250k). -/
theorem setup_steps :
    setup.tokens % (setup.batch * setup.context) = 0 ∧
    setup.tokens / (setup.batch * setup.context) = 256000 := by
  decide

/-- PH-EXP-2 (p.6): serving regimes as (name, input tokens, output tokens) per sample:
prefill-heavy 2048 / 128 and decode-heavy 128 / 2048. Memory and throughput are per sample. -/
def servingRegimes : List (String × ℕ × ℕ) := [("PF", 2048, 128), ("DE", 128, 2048)]

/-- Derived: in both regimes the prompt and the 2176-token total are multiples of
`B = C_1·C_2 = 16` (136 meta-contexts), so the divisibility assumption of §2.1 holds. -/
theorem servingRegimes_divisible :
    ∀ r ∈ servingRegimes, (setup.C1 * setup.C2) ∣ r.2.1 ∧
      r.2.1 + r.2.2 = 2176 ∧ r.2.1 + r.2.2 = 136 * (setup.C1 * setup.C2) := by
  decide

/-- PH-ALPHA (Fig. 4 and B.1, p.12): `(α, WikiText PPL, average zero-shot accuracy)` read off
the plots of Fig. 4 (approximate). The α = 0 point matches Table 1's PHOTON 600M row
(29.9055, 48.72 %). The curve is not monotone (peak accuracy at α = 0.3; B.1 says so), which
contradicts C.1 (p.14) "increasing α generally improves downstream zero-shot performance".
Single runs, no error bars. -/
def alphaSweep : List (ℚ × ℚ × ℚ) :=
  [(0, 29.905, 0.4872), (0.1, 29.80, 0.4824), (0.2, 29.87, 0.4796), (0.3, 29.87, 0.4888),
    (0.4, 30.02, 0.4815)]

/-- Values read off Fig. 5 (p.13), 600M PHOTON with `(C_1, C_2) = (4, 4)` (approximate). The
plotted values are per-position means. They are not values of `Photon.Paper.Loss.Ltoken` or
`Photon.Paper.Loss.LrecHier`, which are sums. -/
structure Fig5 where
  /-- End of the x-axis; 256,000 is `setup_steps` (inferred), the axis shows about 250k+. -/
  iterations : ℕ
  /-- Fig. 5a, α = 0.3: next-token loss at the end of training. -/
  nextTokenLossEnd : ℚ
  /-- Fig. 5a/5b: recursive (cosine-distance) loss at the start. -/
  recLossStart : ℚ
  /-- Fig. 5b: recursive loss at the end for α = 0.3 and α = 0.1. -/
  recLossEndAlpha03 : ℚ
  recLossEndAlpha01 : ℚ

/-- PH-FIG5 (Fig. 5 and B.3, p.13). At α = 0.3 the recursive loss falls from about 0.8 to
about 0.13 and is still falling at the end of training (B.3: it "continues to decrease until
the end of optimization", photon.txt:810). Eq.(1) sums the cosine distance over levels
`0..L-1`, while Def A.4 constrains only the bottleneck level `L-1`. So a positive `L_rec` shows
a reconstruction mismatch at some level, which the paper reads as a bottleneck mismatch (Fig. 5a
caption); it does not by itself prove that Def A.4 fails (the frozen inventory's PH-FIG5
statement draws that conclusion directly; this docstring supersedes it). Nothing in the paper
shows that Def A.4 holds exactly, so Theorem A.6 is not shown to apply literally. B.3 leaves
the long-horizon drift to future work. B.3 also says the recursive loss decreases at α = 0
(the main-result setting of §3.1 and Tables 1-3), with no figure. The plotted values are means,
not values of the sums `Photon.Paper.Loss.Ltoken` / `Photon.Paper.Loss.LrecHier` (see `Fig5`). -/
def fig5 : Fig5 :=
  { iterations := 256000, nextTokenLossEnd := 2.0, recLossStart := 0.8,
    recLossEndAlpha03 := 0.13, recLossEndAlpha01 := 0.12 }

/-! ## Parameter tables (PH-PARAM-1, PH-PARAM-2) -/

/-- `#(V) = 32,000` (C.1, p.14; every embedder and LM head of Tables 4–12). -/
def vocab : ℕ := 32000

/-- "Hidden" column of Tables 4–12 (all stacks of one size share it). -/
def hidden : Size → ℕ
  | .m600 => 1664 | .m900 => 1792 | .b1_2 => 1920

/-- "Int." (SwiGLU intermediate) column of Tables 4–12. -/
def inter : Size → ℕ
  | .m600 => 4096 | .m900 => 4608 | .b1_2 => 5120

/-- "Layers" of the Vanilla Transformer Blocks (Tables 4–6). -/
def vanillaLayers : Size → ℕ
  | .m600 => 16 | .m900 => 20 | .b1_2 => 24

/-- "Layers" of each Block Transformer decoder (Tables 7–9). -/
def blockLayers : Size → ℕ
  | .m600 => 8 | .m900 => 10 | .b1_2 => 12

/-- "Layers" of each PHOTON context encoder / decoder (Tables 10–12). -/
def photonLayers : Size → ℕ
  | .m600 => 4 | .m900 => 5 | .b1_2 => 6

/-- `D_0`: width of the first Embedder, "d=416 / 448 / 480" (Tables 7–12). -/
def D0 : Size → ℕ
  | .m600 => 416 | .m900 => 448 | .b1_2 => 480

/-- Params column of Tables 4–6 (p.15), Vanilla Transformer. -/
structure VanillaParams where
  tokEmb : ℕ
  blocks : ℕ
  finalNorm : ℕ
  lmHead : ℕ
  total : ℕ

def vanillaParams : Size → VanillaParams
  | .m600 => ⟨53248000, 504418304, 1664, 53248000, 610915968⟩
  | .m900 => ⟨57344000, 752424960, 1792, 57344000, 867114752⟩
  | .b1_2 => ⟨61440000, 1061775360, 1920, 61440000, 1184657280⟩

/-- Params column of Tables 7–9 (pp.15–16), Block Transformer, in table order. -/
structure BlockParams where
  emb0 : ℕ
  blockDec : ℕ
  conv : ℕ
  tokEmb : ℕ
  tokenDec : ℕ
  lmHead : ℕ
  total : ℕ

def blockParams : Size → BlockParams
  | .m600 => ⟨13312000, 252210816, 5541120, 53248000, 252210816, 53248000, 629770752⟩
  | .m900 => ⟨14336000, 376214272, 6426112, 57344000, 376214272, 57344000, 887878656⟩
  | .b1_2 => ⟨15360000, 530889600, 7376640, 61440000, 530889600, 61440000, 1207395840⟩

/-- Params column of Tables 10–12 (pp.16–17), PHOTON, in table order. The Enc. (l = 1)
"Ctx Chunker (block=4, concatenate)" row has no parameters (printed "–") and is omitted. -/
structure PhotonParams where
  /-- Enc. (l = 1) Embedder (vocab = 32000, d = `D_0`). -/
  emb0 : ℕ
  /-- Enc. (l = 1) Ctx Encoder. -/
  enc1 : ℕ
  /-- Enc. (l = 2) Ctx Chunker (block=4, linear): the top chunker `C^(L)`. -/
  chunk2 : ℕ
  /-- Enc. (l = 2) Ctx Encoder: the top context encoder `F^(L)`. -/
  enc2 : ℕ
  /-- Dec. (l = 2) Ctx Converter and Ctx Decoder. -/
  conv2 : ℕ
  dec2 : ℕ
  /-- Dec. (l = 1) Ctx Converter, Embedder, Ctx Decoder, LM Head. -/
  conv1 : ℕ
  tokEmb : ℕ
  dec1 : ℕ
  lmHead : ℕ
  /-- The printed Total. -/
  total : ℕ

def photonParams : Size → PhotonParams
  | .m600 => ⟨13312000, 126106240, 11083904, 126106240, 5541120, 126106240, 5541120, 53248000,
      126106240, 53248000, 646399104⟩
  | .m900 => ⟨14336000, 188108032, 12854016, 188108032, 6426112, 188108032, 6426112, 57344000,
      188108032, 57344000, 907162368⟩
  | .b1_2 => ⟨15360000, 265445760, 14755200, 265445760, 7376640, 265445760, 7376640, 61440000,
      265445760, 61440000, 1229531520⟩

/-- PH-PARAM-1: parameters of `n` LLaMA layers of width `d` and SwiGLU width `ff`:
attention `4d²` (Q, K, V, O; KV heads = heads and heads·head_d = d, Tables 4–12), SwiGLU
`3d·ff`, two RMSNorms `2d`, no biases. Inferred from the counts; the paper gives no formula. -/
def llamaBlocks (d ff n : ℕ) : ℕ := n * (4 * d * d + 3 * d * ff + 2 * d)

/-- PH-PARAM-1 (Tables 4–12, pp.15–17): for every size, `llamaBlocks` reproduces each stack
row from the table's Hidden / Int. / Layers column (Vanilla blocks exactly; Block Transformer
decoders and PHOTON context encoders/decoders with one more final norm `+ d`, inferred), every
Vanilla and Block Transformer embedder and LM head is `32000·d` (PHOTON's are in
`level_widths_stmt`, PH-PARAM-2), and each printed Total is the sum of its rows. The Block
Transformer "Ctx Converter" rows enter only through the totals (the 1.2B one is matched to the
converter form in `table9_12_labels_conflict`). -/
def param_rows_stmt : Prop :=
  ∀ s : Size,
    (vanillaParams s).tokEmb = vocab * hidden s ∧
    (vanillaParams s).blocks = llamaBlocks (hidden s) (inter s) (vanillaLayers s) ∧
    (vanillaParams s).finalNorm = hidden s ∧
    (vanillaParams s).lmHead = hidden s * vocab ∧
    (vanillaParams s).total = (vanillaParams s).tokEmb + (vanillaParams s).blocks +
      (vanillaParams s).finalNorm + (vanillaParams s).lmHead ∧
    (blockParams s).emb0 = vocab * D0 s ∧
    (blockParams s).blockDec = llamaBlocks (hidden s) (inter s) (blockLayers s) + hidden s ∧
    (blockParams s).tokEmb = vocab * hidden s ∧
    (blockParams s).tokenDec = llamaBlocks (hidden s) (inter s) (blockLayers s) + hidden s ∧
    (blockParams s).lmHead = hidden s * vocab ∧
    (blockParams s).total = (blockParams s).emb0 + (blockParams s).blockDec +
      (blockParams s).conv + (blockParams s).tokEmb + (blockParams s).tokenDec +
      (blockParams s).lmHead ∧
    (photonParams s).enc1 = llamaBlocks (hidden s) (inter s) (photonLayers s) + hidden s ∧
    (photonParams s).enc2 = llamaBlocks (hidden s) (inter s) (photonLayers s) + hidden s ∧
    (photonParams s).dec2 = llamaBlocks (hidden s) (inter s) (photonLayers s) + hidden s ∧
    (photonParams s).dec1 = llamaBlocks (hidden s) (inter s) (photonLayers s) + hidden s ∧
    (photonParams s).total = (photonParams s).emb0 + (photonParams s).enc1 +
      (photonParams s).chunk2 + (photonParams s).enc2 + (photonParams s).conv2 +
      (photonParams s).dec2 + (photonParams s).conv1 + (photonParams s).tokEmb +
      (photonParams s).dec1 + (photonParams s).lmHead

theorem param_rows : param_rows_stmt := by
  intro s
  cases s <;> decide

/-- Chunk lengths `C_1 = C_2 = 4` (§3.1, p.6; "block=4" in Tables 10–12). -/
def C1 : ℕ := 4
def C2 : ℕ := 4

/-- Converter expansion `R_l = 2` for both levels (inferred: the paper fixes no value; the
converter counts below match `R = 2`). -/
def R : ℕ := 2

/-- `D_1 = C_1·D_0`: the level-1 chunker concatenates `C_1` embeddings (§2.1.1, p.3; Tables
10–12 "block=4, concatenate"). -/
def D1 (s : Size) : ℕ := C1 * D0 s

/-- `D_2 = D_1`: the level-2 chunker is linear and keeps the width (Tables 10–12: the Enc.
(l = 2) encoder has the same hidden size; inferred). -/
def D2 (s : Size) : ℕ := D1 s

/-- PH-PARAM-2 (§2.1, pp.3–4; Tables 10–12, pp.16–17): the per-level widths reproduce the
tables. `D_0` is the Embedder width, the Enc. (l = 1) hidden size is `D_1 = C_1·D_0`, the
Enc. (l = 2) linear chunker maps `C_2·D_1 → D_2` (count `C_2·D_1·D_2 + C_2·D_1 + D_2`; that
split into weight, bias and norm is inferred), the converter `U^(l)` maps `D_l` to
`R_l × D'_{l-1}` (weights and bias, §2.1.2 p.3), and the decoder side runs at width `D_1`: its
level-0 width `D'_0` (converter output, token Embedder, LM Head `D_1 → 32000`) is `D_1`, not
`D_0`. -/
def level_widths_stmt : Prop :=
  ∀ s : Size,
    (photonParams s).emb0 = vocab * D0 s ∧
    hidden s = D1 s ∧
    (photonParams s).chunk2 = C2 * D1 s * D2 s + C2 * D1 s + D2 s ∧
    (photonParams s).conv2 = D2 s * (R * D1 s) + R * D1 s ∧
    (photonParams s).conv1 = D1 s * (R * D1 s) + R * D1 s ∧
    (photonParams s).tokEmb = vocab * D1 s ∧
    (photonParams s).lmHead = D1 s * vocab ∧
    D0 s < D1 s

theorem level_widths : level_widths_stmt := by
  intro s
  cases s <;> decide

/-- Label errors (inventory PH-PARAM-2): Table 9's "Ctx Converter (in d = 2048, out d = 2048)"
and "Embedder (vocab=32000, d=1664)", and Table 12's "Ctx Converter (in d=9728, out d=2432)"
and "(in d = 2432, out d = 2432)", conflict with their parameter counts, which match `d = 1920`
under the same formulas. Every converter label is read as `in · (R · out) + R · out` with "out d"
the width before the factor `R`, as Tables 10–11 fix it (Table 10: "(in d=1664, out d=1664)",
5,541,120 = 1664·(2·1664) + 2·1664); the plain linear reading `9728·2432 + 2432` of Table 12's
"(in d=9728, out d=2432)" also fails. -/
theorem table9_12_labels_conflict :
    2048 * (R * 2048) + R * 2048 ≠ (blockParams .b1_2).conv ∧
    hidden .b1_2 * (R * hidden .b1_2) + R * hidden .b1_2 = (blockParams .b1_2).conv ∧
    vocab * 1664 ≠ (blockParams .b1_2).tokEmb ∧
    vocab * hidden .b1_2 = (blockParams .b1_2).tokEmb ∧
    9728 * (R * 2432) + R * 2432 ≠ (photonParams .b1_2).conv2 ∧
    9728 * 2432 + 2432 ≠ (photonParams .b1_2).conv2 ∧
    2432 * (R * 2432) + R * 2432 ≠ (photonParams .b1_2).conv1 := by
  decide

/-! ## KV-cache predictions (PH-KV-4) -/

/-- Bytes of K and V per cached unit for `n` layers of width `d`: both K and V, bf16 (2 bytes),
KV heads = heads. Inferred cost model (the paper gives only `O(·)`, §2.3.2 p.4, Takeaway p.5);
activations and local decoder caches are ignored. -/
def kvBytesPerUnit (n d : ℕ) : ℕ := 2 * n * d * 2

/-- PH-KV-4: predicted per-token KV bytes for size `s` as (Vanilla, PHOTON HierGen, PHOTON
RecGen). HierGen keeps global caches at level 1 (`T/C_1` units) and level 2 (`T/(C_1C_2)`
units), RecGen only at level 2 (Takeaway, p.5). Inferred model, see `kvBytesPerUnit`. -/
def kvPredicted (s : Size) : ℚ × ℚ × ℚ :=
  (kvBytesPerUnit (vanillaLayers s) (hidden s),
    kvBytesPerUnit (photonLayers s) (hidden s) * (1 / C1 + 1 / (C1 * C2)),
    kvBytesPerUnit (photonLayers s) (hidden s) * (1 / (C1 * C2)))

/-- The model predicts 106,496 / 143,360 / 184,320 B per token for Vanilla, a Vanilla/HierGen
ratio of 12.8× for every size and a HierGen/RecGen ratio of 5×; the predicted Vanilla memory
for 2176 cached tokens is 0.216 / 0.291 / 0.374 GiB. The global-unit fractions give Table 3's
`(2,2)/(4,4)` ratio `(1/2 + 1/(2·2))/(1/C_1 + 1/(C_1C_2)) = 2.4×`, assuming the (2,2) model keeps
the 600M encoder layers (4) and width (1664), i.e. the same `kvBytesPerUnit`. Under
`D_1 = C_1·D_0` (`D1`) this means `D_0 = 832`; B.2 (p.12) says only "keeping all hyperparameters
fixed (600M model, …)" and gives no (2,2) parameter table, and with `D_0 = 416` kept instead
(`D_1 = 832`) the ratio would be 1.2×. Inventory PH-KV-4 states 2.4× without this assumption;
it is recorded here instead. The measured memory ratios differ: Table 2 gives
HierGen/RecGen 1× (PF) and 23/12 ≈ 1.92× (DE), Table 3 gives 66/31 ≈ 2.13× (PF) and
53/23 ≈ 2.30× (DE). -/
theorem kv4_arith :
    kvPredicted .m600 = (106496, 8320, 1664) ∧ kvPredicted .m900 = (143360, 11200, 2240) ∧
    kvPredicted .b1_2 = (184320, 14400, 2880) ∧
    (∀ s, (kvPredicted s).1 / (kvPredicted s).2.1 = 64 / 5 ∧
      (kvPredicted s).2.1 / (kvPredicted s).2.2 = 5) ∧
    ((1 : ℚ) / 2 + 1 / (2 * 2)) / (1 / C1 + 1 / (C1 * C2)) = 12 / 5 ∧
    |(kvPredicted .m600).1 * 2176 / 2 ^ 30 - 0.216| ≤ 1 / 2000 ∧
    |(kvPredicted .m900).1 * 2176 / 2 ^ 30 - 0.291| ≤ 1 / 2000 ∧
    |(kvPredicted .b1_2).1 * 2176 / 2 ^ 30 - 0.374| ≤ 1 / 2000 ∧
    (table2 .hierGen).memPF / (table2 .recGen).memPF = 1 ∧
    (table2 .hierGen).memDE / (table2 .recGen).memDE = 23 / 12 ∧
    (table3 .c22).eff.memPF / (table3 .c44).eff.memPF = 66 / 31 ∧
    (table3 .c22).eff.memDE / (table3 .c44).eff.memDE = 53 / 23 := by
  refine ⟨?_, ?_, ?_, fun s => ?_, ?_⟩
  · norm_num [kvPredicted, kvBytesPerUnit, vanillaLayers, photonLayers, hidden, C1, C2]
  · norm_num [kvPredicted, kvBytesPerUnit, vanillaLayers, photonLayers, hidden, C1, C2]
  · norm_num [kvPredicted, kvBytesPerUnit, vanillaLayers, photonLayers, hidden, C1, C2]
  · cases s <;> norm_num [kvPredicted, kvBytesPerUnit, vanillaLayers, photonLayers, hidden, C1, C2]
  · norm_num [kvPredicted, kvBytesPerUnit, vanillaLayers, hidden, table2, table3, C1, C2]

/-! ## Registry -/

open Photon.Registry in
/-- Registry rows of this module. -/
def registry : List Entry :=
  [ { id := "PH-KV-4", decl := ``kvPredicted, status := .recorded,
      source := "Tables 1–3 (pp.6, 7, 12), Tables 4–12 (pp.15–17); §2.3.2 p.4; Takeaway p.5",
      note := "Predictions use an inferred cost model (bf16, K and V, KV heads = heads, " ++
        "global caches only); kv4_arith checks the predicted numbers and the measured ratios, " ++
        "which the O(·) forms do not predict (HierGen/RecGen 1× PF, 1.92× DE vs 5×). " ++
        "Table 3's predicted 2.4× assumes the (2,2) model keeps 4 encoder layers and width " ++
        "1664 (D_0 = 832 under D_1 = C_1·D_0); B.2 does not state this." },
    { id := "PH-TPM-1", decl := ``tpm_reproduces, stmt? := some ``tpm_reproduces_stmt,
      status := .proved, source := "p.6 Evaluation; Tables 1–3 (pp.6, 7, 12)",
      note := "tpm := thr / mem; all 26 printed TPM values equal printed Throughput / printed " ++
        "Memory to within 0.005 (two decimals), so TPM was computed from the rounded memory " ++
        "(inferred)." },
    { id := "PH-T1", decl := ``table1, status := .recorded, source := "Table 1, p.6; §3.1 p.6",
      note := "table1_text_ratios checks the §3.1 ratios; tables_consistent links Tables 1–3." },
    { id := "PH-T2", decl := ``table2, status := .recorded, source := "Table 2, p.7; §3.2 pp.7–8",
      note := "table2_text_ratios checks the §3.2 ratios. Quality under RecGen is not measured " ++
        "(B.3, p.13: PPL and zero-shot only under teacher-forced HierGen)." },
    { id := "PH-T3", decl := ``table3, status := .recorded,
      source := "Table 3 and B.2, p.12",
      note := "One run per configuration, no error bars." },
    { id := "PH-ALPHA", decl := ``alphaSweep, status := .recorded,
      source := "Fig. 4 and B.1, p.12; §3.1 p.6; C.1 p.14",
      note := "Values read off the plot (approximate). Non-monotone; contradicts C.1." },
    { id := "PH-FIG5", decl := ``fig5, status := .recorded, source := "Fig. 5 and B.3, p.13",
      note := "Values read off the plot (approximate). Per-position means, not values of the " ++
        "sums Ltoken / LrecHier (Photon.Paper.Loss)." },
    { id := "PH-EXP-1", decl := ``setup, status := .recorded,
      source := "§3 p.5; §3.1 p.6; C.1 pp.13–14",
      note := "setup_steps: 256,000 steps (inferred: one epoch of 2048-token sequences)." },
    { id := "PH-EXP-2", decl := ``servingRegimes, status := .recorded, source := "p.6 Evaluation",
      note := "servingRegimes_divisible: prompts and the 2176 total are multiples of B = 16." },
    { id := "PH-PARAM-1", decl := ``param_rows, stmt? := some ``param_rows_stmt,
      status := .proved, source := "Tables 4–12, pp.15–17",
      note := "llamaBlocks d ff n = n·(4d² + 3d·ff + 2d) is inferred from the counts; Block " ++
        "Transformer decoders and PHOTON context encoders/decoders add a final norm (+d)." },
    { id := "PH-PARAM-2", decl := ``level_widths, stmt? := some ``level_widths_stmt,
      status := .proved, source := "§2.1.1–2.1.2 pp.3–4; Tables 10–12, pp.16–17",
      note := "D_1 = C_1·D_0, D_2 = D_1 (inferred), R = 2 (inferred); the chunker count's " ++
        "split into weight/bias/norm is inferred. Decoder-side level-0 width is D_1, not D_0. " ++
        "Label errors in Tables 9 and 12: table9_12_labels_conflict." } ]

end Photon.Paper.Tables

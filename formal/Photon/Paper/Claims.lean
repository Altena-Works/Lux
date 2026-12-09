import Photon.Paper.Tables

/-!
# Headline claims checked against the paper's own tables (PH-CLAIM-HALF, PH-ABS-1)

* PH-CLAIM-HALF: the Takeaway (p.5) says RecGen halves "the GPU-resident model footprint" and
  the Intro (p.2) says RecGen "retains only the hierarchical decoder on the GPU during
  decoding". RecGen as the paper defines it (§2.3 p.5, Def A.3 p.11) also calls the top chunker
  `C^(L)` and the top context encoder `F^(L)` at every step. With them, Tables 10–12 put the
  resident share at 78.4 / 77.7 / 77.2 % of all parameters, not 50 % (`recgen_halves_footprint`,
  refuted; `resident_share`).
* PH-ABS-1: "up to 10^3× higher throughput per unit memory" (Abstract p.1, Intro p.2,
  Conclusion p.8). Within Table 1 at matched sizes the largest PHOTON/baseline TPM ratio is
  1216.67/2.56 ≈ 475.3 < 10^3 (`abs1_table1_max`); 10^3 is passed by 13642.50/7.35 ≈ 1856.1,
  Table 2's RecGen over Table 1's Vanilla (`abs1_cross_table`).
-/

namespace Photon.Paper.Claims

open Photon.Paper.Tables

/-! ## PH-CLAIM-HALF -/

/-- Decoder parameters: the Dec. (l = 2) and Dec. (l = 1) rows of Tables 10–12 (converters,
context decoders, token Embedder, LM Head), the part the Intro (p.2) says stays on the GPU. -/
def decoderParams (p : PhotonParams) : ℕ :=
  p.conv2 + p.dec2 + p.conv1 + p.tokEmb + p.dec1 + p.lmHead

/-- Parameters RecGen calls at every meta-context step (§2.3 "Recursive Decoding", p.5;
Def A.3, p.11): step 1 runs the top-down decoders, step 2 applies the top chunker `C^(L)`
(Enc. (l = 2) Ctx Chunker) to the reconstruction, step 3 advances the top-level stream with
`STEP_{F^(L)}` (Eq. (2), p.10), the top context encoder (Enc. (l = 2) Ctx Encoder). Only the
Enc. (l = 1) Embedder and Ctx Encoder are used by the prefill alone. -/
def recGenResident (p : PhotonParams) : ℕ := decoderParams p + p.chunk2 + p.enc2

/-- PH-CLAIM-HALF, the claim (Takeaway, p.5): RecGen, "keeping global KV only at the top level
and skipping bottom-up re-encoding", is "halving the GPU-resident model footprint" relative to
HierGen. Formalized (inferred reading: footprint = parameter count of the modules used during
decoding): for every model size, the parameters RecGen keeps resident are at most half of
HierGen's. HierGen re-encodes bottom-up through every level (Def A.2, p.10), so it uses every
module, i.e. the printed Total (which `param_rows` shows is the sum of the rows). -/
def recgen_halves_footprint_stmt : Prop :=
  ∀ s : Size, 2 * recGenResident (photonParams s) ≤ (photonParams s).total

/-- PH-CLAIM-HALF is refuted by the paper's own Table 10 (600M), and likewise for every size
(`resident_share`). -/
theorem recgen_halves_footprint : ¬ recgen_halves_footprint_stmt := fun h =>
  absurd (h .m600) (by decide)

/-- The RecGen-resident share is between 3/4 and 4/5 for every size (506,980,864 / 646,399,104
= 78.4 %, 704,718,336 / 907,162,368 = 77.7 %, 948,725,760 / 1,229,531,520 = 77.2 %): a
reduction of less than 4/3×, not 2×. Even the Intro's "only the hierarchical decoder" reading
keeps more than half (57.2 / 55.5 / 54.4 %). -/
theorem resident_share (s : Size) :
    3 * (photonParams s).total < 4 * recGenResident (photonParams s) ∧
    5 * recGenResident (photonParams s) < 4 * (photonParams s).total ∧
    (photonParams s).total < 2 * decoderParams (photonParams s) ∧
    5 * decoderParams (photonParams s) < 3 * (photonParams s).total := by
  cases s <;> decide

/-! ## PH-ABS-1 -/

/-- PHOTON over baseline `b`, TPM ratio at matched size `s` in Table 1, PF regime. -/
def tpmRatioPF (b : Arch) (s : Size) : ℚ :=
  (table1 .photon s).eff.tpmPF / (table1 b s).eff.tpmPF

/-- PHOTON over baseline `b`, TPM ratio at matched size `s` in Table 1, DE regime. -/
def tpmRatioDE (b : Arch) (s : Size) : ℚ :=
  (table1 .photon s).eff.tpmDE / (table1 b s).eff.tpmDE

/-- PH-ABS-1 `table1-max` (Abstract p.1, Intro p.2, Conclusion p.8: "up to 10^3×"; §3.1
p.6: "1216.67 K tok/s/GiB, corresponding to a 475× improvement"): over every matched-size
comparison of Table 1 (PHOTON against Vanilla and against Block Transformer, PF and DE) the
largest TPM ratio is the 1.2B DE PHOTON/Vanilla ratio 1216.67/2.56 ≈ 475.26, and it is below
10^3. -/
def abs1_table1_max_stmt : Prop :=
  (∀ s : Size,
    tpmRatioPF .vanilla s ≤ tpmRatioDE .vanilla .b1_2 ∧
    tpmRatioDE .vanilla s ≤ tpmRatioDE .vanilla .b1_2 ∧
    tpmRatioPF .block s ≤ tpmRatioDE .vanilla .b1_2 ∧
    tpmRatioDE .block s ≤ tpmRatioDE .vanilla .b1_2) ∧
  |tpmRatioDE .vanilla .b1_2 - 475.3| < 1 / 20 ∧ tpmRatioDE .vanilla .b1_2 < 10 ^ 3

theorem abs1_table1_max : abs1_table1_max_stmt := by
  refine ⟨fun s => ?_, ?_⟩
  · cases s <;> norm_num [tpmRatioPF, tpmRatioDE, table1]
  · norm_num [tpmRatioDE, table1]

/-- PH-ABS-1 `cross-table` (§3.2, pp.7–8: "since 600M model already achieves roughly 7.35 TPM in
Table 1, this implies that RecGen can attain a maximum TPM advantage of up to 1,856×"): 10^3 is
passed by Table 2's RecGen DE TPM 13642.50 over Table 1's Vanilla 600M DE TPM 7.35
(≈ 1856.12). The PF counterpart 2828.06/3.24 ≈ 872.9 stays below 10^3, and Table 2's own
RecGen/HierGen DE ratio is ≈ 4.46. -/
def abs1_cross_table_stmt : Prop :=
  10 ^ 3 < (table2 .recGen).tpmDE / (table1 .vanilla .m600).eff.tpmDE ∧
  1856 < (table2 .recGen).tpmDE / (table1 .vanilla .m600).eff.tpmDE ∧
  (table2 .recGen).tpmDE / (table1 .vanilla .m600).eff.tpmDE < 1857 ∧
  (table2 .recGen).tpmPF / (table1 .vanilla .m600).eff.tpmPF < 10 ^ 3 ∧
  (table2 .recGen).tpmDE / (table2 .hierGen).tpmDE < 5

theorem abs1_cross_table : abs1_cross_table_stmt := by
  norm_num [abs1_cross_table_stmt, table1, table2]

/-- Caveat to "only by mixing tables": Table 1 pairs of different sizes do pass 10^3 (PHOTON
600M over Vanilla 1.2B: 3062.17/2.56 ≈ 1196.2 in DE, 1262.58/1.21 ≈ 1043.5 in PF). Table 1
compares at matched sizes (its caption), so `abs1_table1_max_stmt` ranges over matched sizes. -/
theorem table1_mismatched_sizes :
    10 ^ 3 < (table1 .photon .m600).eff.tpmDE / (table1 .vanilla .b1_2).eff.tpmDE ∧
    10 ^ 3 < (table1 .photon .m600).eff.tpmPF / (table1 .vanilla .b1_2).eff.tpmPF := by
  norm_num [table1]

/-! ## Registry -/

open Photon.Registry in
/-- Registry rows of this module. -/
def registry : List Entry :=
  [ { id := "PH-CLAIM-HALF", decl := ``recgen_halves_footprint,
      stmt? := some ``recgen_halves_footprint_stmt, status := .refuted,
      source := "Takeaway p.5; Intro p.2; §2.3 Recursive Decoding p.5; Def A.2 p.10, " ++
        "Def A.3 p.11; Tables 10–12, pp.16–17",
      note := "Inferred reading: footprint = parameters of the modules used while decoding; " ++
        "RecGen needs the decoders plus C^(L) and F^(L) (Def A.3 steps 2–3), HierGen all " ++
        "modules. Share 78.4/77.7/77.2 %; decoder alone 57.2/55.5/54.4 % (resident_share)." },
    { id := "PH-ABS-1", role := "table1-max", decl := ``abs1_table1_max,
      stmt? := some ``abs1_table1_max_stmt, status := .proved,
      source := "Abstract p.1; Intro p.2; Conclusion p.8; Table 1 and §3.1, p.6",
      note := "Matched sizes only (Table 1 caption); mismatched pairs exceed 10^3, see " ++
        "table1_mismatched_sizes." },
    { id := "PH-ABS-1", role := "cross-table", decl := ``abs1_cross_table,
      stmt? := some ``abs1_cross_table_stmt, status := .proved,
      source := "§3.2 pp.7–8 ('1,856×'); Table 2 p.7; Table 1 p.6" } ]

end Photon.Paper.Claims

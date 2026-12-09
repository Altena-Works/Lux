import Lux.Contract.Tolerance

/-!
# Vector families, case floors and required edge tags (`Lux.Contract.Schema`)

Core only. Parent spec 2026-12-08-lean-formalization §4.2 4 and §6 3 (v0.8 families), spec
2026-12-08-lux-v10 §2.2 / §4 R2 and `obligations/source/v09_inventory.json` (v0.9 families).

Rules the harness (`conformance/check_python.py`) and the Rust tests apply to every vector file:
- `family` is a `Family.tag`, `tolerance_class` the family's `TolClass.tag`.
- At least `minRandom` random cases (500 for integer / bit families, 100 otherwise) from the family's
  fixed seed, plus at least one case tagged with each name in `edges` (`edge` field of the case).
- A tag outside the table, a missing edge tag or too few cases fails the check.
- For each `DivId` of the family that is not excluded (`Lux.Contract.Divergence`), at least one case
  whose `out_fixed` and `out_python` differ.
- FV families with `libm = true` take their transcendental values as inputs computed with Lean
  `Float` (libm) and mark them `provenance: libm`; the expected value is computed from them exactly.

Edge tags name the boundary, not the outcome. Where Python and the fixed spec disagree (e.g.
`bid_2^24`), the same case carries both outputs.
-/

namespace Lux.Contract.Schema

open Lux.Contract.Tolerance (TolClass)

/-- The vector families: 20 for v0.8 (parent spec §6 3), 5 for v0.9. -/
inductive Family where
  | engram | desc | sched | spec | f16 | k8v4
  | dual | rope | semi | gate | attn | gdn
  | wf | dq | fuse | refresh | budget
  | rkv | ring | decode
  | v09Sg | v09Ub | v09Tq | v09Mtp | v09Gqa
  deriving DecidableEq, Repr, Inhabited

def Family.all : List Family :=
  [.engram, .desc, .sched, .spec, .f16, .k8v4, .dual, .rope, .semi, .gate, .attn, .gdn,
   .wf, .dq, .fuse, .refresh, .budget, .rkv, .ring, .decode,
   .v09Sg, .v09Ub, .v09Tq, .v09Mtp, .v09Gqa]

/-- The `family` value of a vector file. -/
def Family.tag : Family → String
  | .engram => "V-ENGRAM" | .desc => "V-DESC" | .sched => "V-SCHED" | .spec => "V-SPEC"
  | .f16 => "V-F16" | .k8v4 => "V-K8V4" | .dual => "V-DUAL" | .rope => "V-ROPE"
  | .semi => "V-SEMI" | .gate => "V-GATE" | .attn => "V-ATTN" | .gdn => "V-GDN"
  | .wf => "V-WF" | .dq => "V-DQ" | .fuse => "V-FUSE" | .refresh => "V-REFRESH"
  | .budget => "V-BUDGET" | .rkv => "V-RKV" | .ring => "V-RING" | .decode => "V-DECODE"
  | .v09Sg => "V-V09-SG" | .v09Ub => "V-V09-UB" | .v09Tq => "V-V09-TQ"
  | .v09Mtp => "V-V09-MTP" | .v09Gqa => "V-V09-GQA"

def Family.ofTag? (s : String) : Option Family := Family.all.find? (·.tag == s)

/-- The contract of one family. -/
structure FamilySpec where
  family : Family
  /-- Comparison class of the family's outputs. -/
  tolerance : TolClass
  /-- Output fields compared with another class (e.g. V-ENGRAM scores are FV while hit sets are EX). -/
  fieldTolerance : List (String × TolClass) := []
  /-- Integer / bit family (map §3.2 layer L1 or L5): 500 random cases instead of 100. -/
  intBit : Bool
  /-- Transcendental inputs are generated with Lean `Float` (libm) and marked `provenance: libm`. -/
  libm : Bool := false
  /-- Named boundary cases that must each appear at least once. -/
  edges : List String
  /-- Python side of the comparison (parent spec §5 M2–M6, spec lux-v10 §4 R2). -/
  pythonRef : String
  deriving Repr

def FamilySpec.minRandom (s : FamilySpec) : Nat := if s.intBit then 500 else 100

/-- The closed family table. -/
def spec : Family → FamilySpec
  | .engram =>
    { family := .engram, tolerance := .t0, fieldTolerance := [("score", .t1)],
      intBit := true, libm := true,
      edges := ["bid_2^24-1", "bid_2^24", "overlap_0", "overlap_4", "empty_text",
        "byte_0x01_collision", "score_tie_bid_order", "winnow_rightmost_min_tie"],
      pythonRef := "core/byte_engram.py (BE-*; D3 fixed base, D4 fp40 order, D5 overlap)" }
  | .desc =>
    { family := .desc, tolerance := .t0, intBit := true,
      edges := ["all_zero", "all_fields_max", "tier_out_of_range", "flags_out_of_range",
        "slot_count_256", "page_id_2^48"],
      pythonRef := "torch_core/ragged_kv.py descriptor pack (LX-RKV-DESC-1)" }
  | .sched =>
    { family := .sched, tolerance := .t0, intBit := true,
      edges := ["sched_a", "sched_b", "sched_c3", "explicit_groups", "leaf_mode", "single_layer",
        "d_0.55", "d_0.90", "d_0.50"],
      pythonRef := "torch_core/semigroup_compactor.py, retrofit/config.py (LX-SG-3)" }
  | .spec =>
    { family := .spec, tolerance := .t0, intBit := true,
      edges := ["all_accepted_bonus", "reject_first", "argmax_tie_first", "pld_empty_recent", "pld_short_corpus", "pld_no_match"],
      pythonRef := "torch_core/speculative_decode.py (LX-SPEC-ACC-1, LX-SPEC-PLD-1)" }
  | .f16 =>
    { family := .f16, tolerance := .t0, intBit := true,
      edges := ["pos_zero", "neg_zero", "min_subnormal", "half_min_subnormal_tie", "max_subnormal",
        "round_to_min_normal", "min_normal", "one", "tie_even_down", "tie_even_up", "max_finite",
        "65520_overflow", "f32_max_overflow", "pos_inf", "neg_inf", "qnan", "snan", "f32_subnormal",
        "bf16_tie_even_down", "bf16_tie_even_up", "bf16_overflow", "rne_half", "rne_neg_half"],
      pythonRef := "numpy.float16, struct 'e', torch.bfloat16 (Lux.Exec.Float)" }
  | .k8v4 =>
    { family := .k8v4, tolerance := .t0, intBit := true,
      edges := ["scale_zero_group", "amax_below_1e-8", "q_tie_half_even", "q_clamp_127",
        "scale_f16_subnormal", "scale_inf_rejected", "group_32", "int4_nibble_pack"],
      pythonRef := "giant/kv_quant_stream.py (LX-KV-Q8-35, LX-KV-Q4-36; D11)" }
  | .dual =>
    { family := .dual, tolerance := .t1, intBit := false, libm := true,
      edges := ["c_2", "uniform_logits", "one_hot", "pi_max_clip", "tau_small"],
      pythonRef := "core/dual_slot.py numpy fp64 (DS-DEF-1)" }
  | .rope =>
    { family := .rope, tolerance := .t2, fieldTolerance := [("large_pos", .t4)],
      intBit := false, libm := true,
      edges := ["pos_0", "pos_2^20", "partial_rotary_r_0", "partial_rotary_tail",
        "sem_score_sign"],
      pythonRef := "torch_core/rope_ops.py, ragged_kv.py semantic score (LX-ROPE-2, LX-RKV-SEM-1; D6)" }
  | .semi =>
    { family := .semi, tolerance := .t1, intBit := false, libm := true,
      edges := ["single_child", "zero_mass_clamp_1e-9", "equal_means", "group_boundary"],
      pythonRef := "core semigroup numpy fp64 (RD-SEMI-1, LX-SG-1, LX-SG-2)" }
  | .gate =>
    { family := .gate, tolerance := .t2, intBit := false, libm := true,
      edges := ["n_0", "n_1", "n_above_mpe", "min_gate_binds", "frac_r_below_64"],
      pythonRef := "torch_core/evidence_refresh.py gate (LX-ER-GATE-1, LX-ADP-7)" }
  | .attn =>
    { family := .attn, tolerance := .t2, intBit := false, libm := true,
      edges := ["causal_mask_future", "compressed_slot_end_pos", "mass_clamp_1e-9",
        "all_raw", "empty_compressed"],
      pythonRef := "engine/attention_ref.py, torch_core/ragged_kv.py fp32 reference (LX-RKV-ATTN-1)" }
  | .gdn =>
    { family := .gdn, tolerance := .t2, intBit := false, libm := true,
      edges := ["l2norm_on", "l2norm_off", "beta_0", "gamma_1", "single_token"],
      pythonRef := "torch_core/fast_deltanet.py vs HF reference (LX-CG-DN-1)" }
  | .wf =>
    { family := .wf, tolerance := .t0, intBit := true,
      edges := ["eps_0", "eps_positive", "budget_exact", "ratio_tie_stable", "infeasible"],
      pythonRef := "core/water_filling.py (WF-GREEDY-1; D10)" }
  | .dq =>
    { family := .dq, tolerance := .t0, intBit := true,
      edges := ["k_0", "recent_start_none", "recent_start_0", "scores_below_1e-6", "max_cores"],
      pythonRef := "core/water_filling.py dispersed quota (WF-DQ-1, WF-DQ-2)" }
  | .fuse =>
    { family := .fuse, tolerance := .t0, intBit := true,
      edges := ["start_row_half_even", "single_layer", "w_clip", "all_nonpositive"],
      pythonRef := "torch_core/evidence_refresh.py fuse (LX-ER-FUSE-1)" }
  | .refresh =>
    { family := .refresh, tolerance := .t0, intBit := true,
      edges := ["budget_overrun", "adjacent_past_max_span", "gap_bridge", "doc_end_clip",
        "empty_bids"],
      pythonRef := "torch_core/evidence_refresh.py build_refresh, mock tokenizer (LX-ER-REFRESH-1; D24)" }
  | .budget =>
    { family := .budget, tolerance := .t2, intBit := false,
      edges := ["s_free_floor_256", "no_positive_scores", "mcq", "knee_512"],
      pythonRef := "torch_core/evidence_refresh.py elastic budget (LX-ER-BUDGET-1)" }
  | .rkv =>
    { family := .rkv, tolerance := .t0, fieldTolerance := [("bf16_payload", .t3)],
      intBit := true,
      edges := ["batch_2", "rollback_to_raw", "breaker_promote", "flush_parent_boundary",
        "noncontiguous", "gate_late_append", "arena_ensure_cap"],
      pythonRef := "torch_core/ragged_kv.py _LayerRaggedState event trace (LX-RKV-*; D7–D9, D13, D15)" }
  | .ring =>
    { family := .ring, tolerance := .t0, fieldTolerance := [("state", .t2)],
      intBit := true,
      edges := ["accept_0", "accept_k", "restore_last_slot"],
      pythonRef := "torch_core/cuda_graph_decode.py CPU ring buffer (LX-CG-RING-1)" }
  | .decode =>
    { family := .decode, tolerance := .t0, intBit := true,
      edges := ["eos_in_accepted", "eos_first_token", "loop_hash_repeat", "max_new_1"],
      pythonRef := "benchmark manual loop with mock model (LX-RT-DECODE-12, LX-RT-SPEC-13; D14)" }
  | .v09Sg =>
    { family := .v09Sg, tolerance := .t0, fieldTolerance := [("background", .t2)],
      intBit := true,
      edges := ["n_c_below_2G", "remainder_parent", "parent_beam_1_dup", "top_k_negative",
        "top_k_0", "k_eff_ge_n_b", "hier_min_blocks_boundary", "non_monotonic_pos",
        "first_segment_masked", "recent_window_unflushed"],
      pythonRef := "torch_core/photon_semigroup_kv.py (V09-SG-*)" }
  | .v09Ub =>
    { family := .v09Ub, tolerance := .t0, fieldTolerance := [("bound", .t3)],
      intBit := true,
      edges := ["n_c_below_4G", "remainder_parent", "top_parents_1_dup", "top_k_pages_0",
        "fixed_page_ids", "hier_min_blocks_boundary", "non_monotonic_pos"],
      pythonRef := "torch_core/upper_bound_kv.py (V09-UB-*)" }
  | .v09Tq =>
    { family := .v09Tq, tolerance := .t0, fieldTolerance := [("dequant", .t2)],
      intBit := true,
      edges := ["bits_2", "bits_3", "bits_4", "tq4_v4_noqjl_dead_bit", "tile_boundary",
        "explicit_rs_input"],
      pythonRef := "torch_core/turboquant_kv.py (V09-TQ-*; R/S as explicit inputs)" }
  | .v09Mtp =>
    { family := .v09Mtp, tolerance := .t0, intBit := true,
      edges := ["kv_len_eq_kv_cap", "slot_wraparound", "k_0_commit_step0", "rollback_restore",
        "reset_cache"],
      pythonRef := "torch_core/mtp_drafter.py (V09-MTP-*)" }
  | .v09Gqa =>
    { family := .v09Gqa, tolerance := .t2, intBit := false, libm := true,
      edges := ["group_1", "group_gt_1", "seq_len_1", "future_mask_slot"],
      pythonRef := "retrofit/hf_proxy.py _gqa_folded_attention (V09-GQA-*)" }

theorem spec_family (f : Family) : (spec f).family = f := by cases f <;> rfl

theorem tag_roundtrip (f : Family) : Family.ofTag? f.tag = some f := by cases f <;> decide

theorem all_complete (f : Family) : f ∈ Family.all := by cases f <;> decide

theorem all_length : Family.all.length = 25 := rfl

theorem edges_nonempty (f : Family) : (spec f).edges ≠ [] := by cases f <;> decide

end Lux.Contract.Schema

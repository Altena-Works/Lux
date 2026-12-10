import Lux.Contract.Eval

/-!
# Deterministic Contract Vector Generator (`Lux.Contract.GenVectors`)

Core only (no Mathlib, Aeneas, AeneasMeta or `Lux.Rust`).
Generates deterministic JSON vector files under `vectors/` for all 13 discrete / exec families
(`V-DESC`, `V-SCHED`, `V-SPEC`, `V-F16`, `V-K8V4`, `V-ENGRAM`, `V-WF`, `V-DQ`, `V-V09-SG`,
`V-V09-UB`, `V-V09-TQ`, `V-V09-MTP`, `V-V09-GQA`) with full `Lux.Contract.Schema` edge-tag
coverage, `minRandom` random cases, and mechanically computed `out_fixed`, `out_python`, and
`divergence` fields.
-/

namespace Lux.Contract.GenVectors

open Lean (Json)
open Lux.Contract.Encoding
open Lux.Contract.Tolerance
open Lux.Contract.Schema
open Lux.Contract.Divergence
open Lux.Contract.Eval

/-! ## Deterministic SplitMix64 PRNG -/

structure Rng where
  state : UInt64

def Rng.next (r : Rng) : UInt64 × Rng :=
  let s := r.state + 0x9E3779B97F4A7C15
  let z := (s ^^^ (s >>> 30)) * 0xBF58476D1CE4E5B9
  let z := (z ^^^ (z >>> 27)) * 0x94D049BB133111EB
  (z ^^^ (z >>> 31), ⟨s⟩)

def Rng.nat (r : Rng) (bound : Nat) : Nat × Rng :=
  let (x, r') := r.next
  if bound == 0 then (0, r') else (x.toNat % bound, r')

def Rng.range (r : Rng) (lo hi : Nat) : Nat × Rng :=
  if hi ≤ lo then (lo, r)
  else
    let (v, r') := r.nat (hi - lo)
    (lo + v, r')

def Rng.bool (r : Rng) : Bool × Rng :=
  let (x, r') := r.next
  ((x &&& 1) == 1, r')

def Rng.natList (r : Rng) (len bound : Nat) : List Nat × Rng :=
  (List.range len).foldl (fun (st : List Nat × Rng) _ =>
    let (v, rng') := st.2.nat bound
    (st.1 ++ [v], rng')) ([], r)

/-- Generate a deterministic permutation of `[1, ..., n]` by sorting `(hash_i, i)`. -/
def Rng.distinctScores (r : Rng) (n : Nat) : List Int × Rng :=
  let (pairs, r') := (List.range n).foldl (fun (st : List (Nat × Nat) × Rng) i =>
    let (k, rng') := st.2.next
    (st.1 ++ [(k.toNat, i)], rng')) ([], r)
  let sorted := pairs.mergeSort fun a b => a.1 ≤ b.1
  let ranks := sorted.zipIdx.map fun ((_, origIdx), rank) => (origIdx, (rank + 1 : Int))
  let ordered := ranks.mergeSort fun a b => a.1 ≤ b.1
  (ordered.map (·.2), r')

/-- Generate a finite normal f32 bit pattern from a clean dyadic rational `±m * 2^e` (`m ∈ 1..63`, `e ∈ -5..4`). -/
def Rng.cleanF32 (r : Rng) : UInt32 × Rng :=
  let (neg, r1) := r.bool
  let (m, r2) := r1.range 1 64
  let (eIdx, r3) := r2.nat 10
  let e : Int := (eIdx : Int) - 5
  let q : Rat := (if neg then -(m : Rat) else (m : Rat)) * Lux.Exec.Quant.pow2 e
  (Lux.Exec.Quant.ratToF32Bits q, r3)

/-- Generate `len` clean finite normal f32 bit patterns. -/
def Rng.cleanF32List (r : Rng) (len : Nat) : List UInt32 × Rng :=
  (List.range len).foldl (fun (st : List UInt32 × Rng) _ =>
    let (x, rng') := st.2.cleanF32
    (st.1 ++ [x], rng')) ([], r)

/-- Generate an ASCII byte list of length `len` from letters, digits, underscores, spaces, hyphens, newlines. -/
def alphabet : Array UInt8 :=
  "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_ -.\n".toUTF8.data

def Rng.asciiBytes (r : Rng) (len : Nat) : List UInt8 × Rng :=
  (List.range len).foldl (fun (st : List UInt8 × Rng) _ =>
    let (idx, rng') := st.2.nat alphabet.size
    (st.1 ++ [alphabet.getD idx 97], rng')) ([], r)

/-! ## Case & File Builders -/

abbrev RawCase := String × Option String × Json  -- (op, edge?, input)

def pad3 (n : Nat) : String :=
  if n < 10 then s!"00{n}" else if n < 100 then s!"0{n}" else toString n

def buildVectorFile (fam : Family) (seed : Nat) (edges randoms : List RawCase) : Except String Json := do
  let sp := Schema.spec fam
  let edgeCases ← edges.zipIdx.mapM fun ((op, ed, inp), i) =>
    buildCase fam s!"edge_{pad3 i}" op ed inp
  let randCases ← randoms.zipIdx.mapM fun ((op, ed, inp), i) =>
    buildCase fam s!"rand_{pad3 i}" op ed inp
  let ftObj := Json.mkObj (sp.fieldTolerance.map fun (k, tc) => (k, Json.str tc.tag))
  pure <| Json.mkObj [
    ("family", fam.tag),
    ("tolerance_class", sp.tolerance.tag),
    ("field_tolerance", ftObj),
    ("seed", seed),
    ("min_random", sp.minRandom),
    ("required_edges", Json.arr (sp.edges.map Json.str).toArray),
    ("python_ref", sp.pythonRef),
    ("cases", Json.arr (edgeCases ++ randCases).toArray)
  ]

/-! ## 1. V-DESC -/

def genDesc : Except String Json :=
  let edges : List RawCase := [
    ("pack", some "all_zero", Json.mkObj [("phys", jsonNatDec 0), ("tier", 0), ("slot_count", 0), ("flags", 0)]),
    ("unpack", some "all_zero", Json.mkObj [("packed", jsonU64Dec 0)]),
    ("pack", some "all_fields_max", Json.mkObj [("phys", jsonNatDec (2 ^ 48 - 1)), ("tier", 3), ("slot_count", 255), ("flags", 63)]),
    ("unpack", some "all_fields_max", Json.mkObj [("packed", jsonU64Dec 0xFFFFFFFFFFFFFFFF)]),
    ("pack", some "tier_out_of_range", Json.mkObj [("phys", jsonNatDec 5), ("tier", 4), ("slot_count", 1), ("flags", 0)]),
    ("pack", some "flags_out_of_range", Json.mkObj [("phys", jsonNatDec 5), ("tier", 0), ("slot_count", 1), ("flags", 64)]),
    ("pack", some "slot_count_256", Json.mkObj [("phys", jsonNatDec 0), ("tier", 0), ("slot_count", 256), ("flags", 0)]),
    ("pack", some "page_id_2^48", Json.mkObj [("phys", jsonNatDec (2 ^ 48)), ("tier", 0), ("slot_count", 1), ("flags", 0)])
  ]
  let (rands, _) := (List.range 500).foldl (fun ((acc, rng) : List RawCase × Rng) i =>
    if i % 2 == 0 then
      let (w, r1) := rng.next
      let (tier, r2) := r1.nat (if i % 20 == 0 then 6 else 4)
      let (flags, r3) := r2.nat (if i % 24 == 0 then 80 else 64)
      let (slots, r4) := r3.nat (if i % 26 == 0 then 280 else 256)
      let phys := (w &&& 0xFFFFFFFFFFFF).toNat
      let inp := Json.mkObj [("phys", jsonNatDec phys), ("tier", tier), ("slot_count", slots), ("flags", flags)]
      (acc ++ [("pack", none, inp)], r4)
    else
      let (w, r1) := rng.next
      (acc ++ [("unpack", none, Json.mkObj [("packed", jsonU64Dec w)])], r1)) ([], ⟨2026120901⟩)
  buildVectorFile .desc 2026120901 edges rands

/-! ## 2. V-SCHED -/

def genSched : Except String Json :=
  let qwenKv := [3, 7, 11, 15, 19, 23, 27, 31]
  let edges : List RawCase := [
    ("select_sched", some "sched_a", Json.mkObj [
      ("explicit", Json.null), ("use_c3", false), ("use_b", false), ("use_a", true),
      ("cfg", "none"), ("num_layers", 32), ("kv_layers", jsonNatList qwenKv)]),
    ("select_sched", some "sched_b", Json.mkObj [
      ("explicit", Json.null), ("use_c3", false), ("use_b", true), ("use_a", false),
      ("cfg", "none"), ("num_layers", 32), ("kv_layers", jsonNatList qwenKv)]),
    ("select_sched", some "sched_c3", Json.mkObj [
      ("explicit", Json.null), ("use_c3", true), ("use_b", false), ("use_a", false),
      ("cfg", "none"), ("num_layers", 32), ("kv_layers", jsonNatList qwenKv)]),
    ("select_sched", some "explicit_groups", Json.mkObj [
      ("explicit", jsonPairNatList [(3, 7), (7, 13)]), ("use_c3", true), ("use_b", true), ("use_a", true),
      ("cfg", "c3"), ("num_layers", 32), ("kv_layers", jsonNatList qwenKv)]),
    ("select_sched", some "leaf_mode", Json.mkObj [
      ("explicit", Json.null), ("use_c3", false), ("use_b", false), ("use_a", false),
      ("cfg", "none"), ("num_layers", 32), ("kv_layers", jsonNatList qwenKv)]),
    ("select_sched", some "single_layer", Json.mkObj [
      ("explicit", Json.null), ("use_c3", false), ("use_b", false), ("use_a", true),
      ("cfg", "none"), ("num_layers", 1), ("kv_layers", jsonNatList [0])]),
    ("select_sched", some "d_0.55", Json.mkObj [
      ("explicit", Json.null), ("use_c3", false), ("use_b", false), ("use_a", true),
      ("cfg", "none"), ("num_layers", 21), ("kv_layers", jsonNatList [10, 11])]),
    ("select_sched", some "d_0.90", Json.mkObj [
      ("explicit", Json.null), ("use_c3", false), ("use_b", true), ("use_a", false),
      ("cfg", "none"), ("num_layers", 21), ("kv_layers", jsonNatList [18, 19])]),
    ("select_sched", some "d_0.50", Json.mkObj [
      ("explicit", Json.null), ("use_c3", true), ("use_b", false), ("use_a", false),
      ("cfg", "none"), ("num_layers", 21), ("kv_layers", jsonNatList [9, 10])]),
    ("loop_schedule", none, Json.mkObj [
      ("physical_layers", 24), ("core_start", 6), ("core_end", 18), ("num_passes", 3)]),
    ("zone_partition", none, Json.mkObj [("kv_layers", jsonNatList qwenKv)])
  ]
  let cfgs : Array String := #["none", "a", "sched_a", "b", "sched_b", "c3", "sched_c3", "SCHED_A"]
  let (rands, _) := (List.range 500).foldl (fun ((acc, rng) : List RawCase × Rng) i =>
    let kind := i % 3
    if kind == 0 then
      let (numL, r1) := rng.range 1 65
      let (kLen, r2) := r1.range 1 (min 12 numL + 1)
      let (kvRaw, r3) := r2.natList kLen numL
      let kv := kvRaw.eraseDups
      let (uc3, r4) := r3.bool
      let (ub, r5) := r4.bool
      let (ua, r6) := r5.bool
      let (cIdx, r7) := r6.nat cfgs.size
      let inp := Json.mkObj [
        ("explicit", Json.null), ("use_c3", uc3), ("use_b", ub), ("use_a", ua),
        ("cfg", cfgs.getD cIdx "none"), ("num_layers", numL), ("kv_layers", jsonNatList kv)]
      (acc ++ [("select_sched", none, inp)], r7)
    else if kind == 1 then
      let (phys, r1) := rng.range 2 32
      let (cs, r2) := r1.nat phys
      let (ce, r3) := r2.range cs (phys + 1)
      let (np, r4) := r3.range 1 5
      let inp := Json.mkObj [
        ("physical_layers", phys), ("core_start", cs), ("core_end", ce), ("num_passes", np)]
      (acc ++ [("loop_schedule", none, inp)], r4)
    else
      let (kLen, r1) := rng.range 1 18
      let (kv, r2) := r1.natList kLen 64
      (acc ++ [("zone_partition", none, Json.mkObj [("kv_layers", jsonNatList kv)])], r2)) ([], ⟨2026120902⟩)
  buildVectorFile .sched 2026120902 edges rands

/-! ## 3. V-SPEC -/

def genSpec : Except String Json :=
  let mkLogits (rows : List (List Int)) : Json :=
    Json.arr (rows.map jsonIntList).toArray
  let edges : List RawCase := [
    ("verify_greedy", some "all_accepted_bonus", Json.mkObj [
      ("draft", jsonNatList [1, 2, 0]),
      ("logits", mkLogits [[0, 5, 1, 2], [0, 1, 9, 2], [7, 1, 2, 3], [0, 1, 2, 8]])]),
    ("verify_greedy", some "reject_first", Json.mkObj [
      ("draft", jsonNatList [2, 1]),
      ("logits", mkLogits [[9, 1, 2], [0, 8, 1], [1, 2, 3]])]),
    ("verify_greedy", some "argmax_tie_first", Json.mkObj [
      ("draft", jsonNatList [1, 2]),
      ("logits", mkLogits [[3, 7, 7, -1], [5, 5, 5, 0], [0, 4, 4, 4]])]),
    ("pld_propose", some "pld_empty_recent", Json.mkObj [
      ("corpus", jsonNatList [1, 2, 3, 1, 2, 4]), ("recent", jsonNatList []),
      ("max_ngram", 5), ("min_ngram", 1), ("draft_k", 4), ("k", Json.null)]),
    ("pld_propose", some "pld_short_corpus", Json.mkObj [
      ("corpus", jsonNatList [42]), ("recent", jsonNatList [42]),
      ("max_ngram", 5), ("min_ngram", 1), ("draft_k", 4), ("k", Json.null)]),
    ("pld_propose", some "pld_no_match", Json.mkObj [
      ("corpus", jsonNatList [1, 2, 3, 4, 5]), ("recent", jsonNatList [8, 9]),
      ("max_ngram", 5), ("min_ngram", 1), ("draft_k", 4), ("k", Json.null)])
  ]
  let (rands, _) := (List.range 500).foldl (fun ((acc, rng) : List RawCase × Rng) i =>
    if i % 2 == 0 then
      let (k, r1) := rng.range 1 6
      let (v, r2) := r1.range 3 9
      let (draft, r3) := r2.natList k v
      let (rows, r4) := (List.range (k + 1)).foldl (fun ((rs, rg) : List (List Int) × Rng) _ =>
        let (rowN, rg') := rg.natList v 20
        (rs ++ [rowN.map fun (x : Nat) => Int.ofNat x - 10], rg')) ([], r3)
      let inp := Json.mkObj [("draft", jsonNatList draft), ("logits", mkLogits rows)]
      (acc ++ [("verify_greedy", none, inp)], r4)
    else
      let (cLen, r1) := rng.range 2 25
      let (rLen, r2) := r1.range 1 6
      let (corpus, r3) := r2.natList cLen 6
      let (recent, r4) := r3.natList rLen 6
      let (mx, r5) := r4.range 1 6
      let (mn, r6) := r5.range 1 (mx + 1)
      let (dk, r7) := r6.range 1 6
      let inp := Json.mkObj [
        ("corpus", jsonNatList corpus), ("recent", jsonNatList recent),
        ("max_ngram", mx), ("min_ngram", mn), ("draft_k", dk), ("k", Json.null)]
      (acc ++ [("pld_propose", none, inp)], r7)) ([], ⟨2026120903⟩)
  buildVectorFile .spec 2026120903 edges rands

/-! ## 4. V-F16 -/

def genF16 : Except String Json :=
  let edges : List RawCase := [
    ("f32_to_f16", some "pos_zero", Json.mkObj [("f32_bits", jsonU32 0x00000000)]),
    ("f32_to_f16", some "neg_zero", Json.mkObj [("f32_bits", jsonU32 0x80000000)]),
    ("f32_to_f16", some "min_subnormal", Json.mkObj [("f32_bits", jsonU32 0x33800000)]),
    ("f32_to_f16", some "half_min_subnormal_tie", Json.mkObj [("f32_bits", jsonU32 0x33000000)]),
    ("f32_to_f16", some "max_subnormal", Json.mkObj [("f32_bits", jsonU32 0x387FC000)]),
    ("f32_to_f16", some "round_to_min_normal", Json.mkObj [("f32_bits", jsonU32 0x387FFFFF)]),
    ("f32_to_f16", some "min_normal", Json.mkObj [("f32_bits", jsonU32 0x38800000)]),
    ("f32_to_f16", some "one", Json.mkObj [("f32_bits", jsonU32 0x3F800000)]),
    ("f32_to_f16", some "tie_even_down", Json.mkObj [("f32_bits", jsonU32 0x3F801000)]),
    ("f32_to_f16", some "tie_even_up", Json.mkObj [("f32_bits", jsonU32 0x3F803000)]),
    ("f32_to_f16", some "max_finite", Json.mkObj [("f32_bits", jsonU32 0x477FE000)]),
    ("f32_to_f16", some "65520_overflow", Json.mkObj [("f32_bits", jsonU32 0x477FF000)]),
    ("f32_to_f16", some "f32_max_overflow", Json.mkObj [("f32_bits", jsonU32 0x7F7FFFFF)]),
    ("f32_to_f16", some "pos_inf", Json.mkObj [("f32_bits", jsonU32 0x7F800000)]),
    ("f32_to_f16", some "neg_inf", Json.mkObj [("f32_bits", jsonU32 0xFF800000)]),
    ("f32_to_f16", some "qnan", Json.mkObj [("f32_bits", jsonU32 0x7FC00000)]),
    ("f32_to_f16", some "snan", Json.mkObj [("f32_bits", jsonU32 0xFF800001)]),
    ("f32_to_f16", some "f32_subnormal", Json.mkObj [("f32_bits", jsonU32 0x807FFFFF)]),
    ("f32_to_bf16", some "bf16_tie_even_down", Json.mkObj [("f32_bits", jsonU32 0x3F808000)]),
    ("f32_to_bf16", some "bf16_tie_even_up", Json.mkObj [("f32_bits", jsonU32 0x3F818000)]),
    ("f32_to_bf16", some "bf16_overflow", Json.mkObj [("f32_bits", jsonU32 0x7F7FFFFF)]),
    ("rne_int", some "rne_half", Json.mkObj [("num", 1), ("den", 2)]),
    ("rne_int", some "rne_neg_half", Json.mkObj [("num", (-1 : Int)), ("den", 2)])
  ]
  let (rands, _) := (List.range 500).foldl (fun ((acc, rng) : List RawCase × Rng) i =>
    let k := i % 5
    let (w, r1) := rng.next
    if k == 0 then
      (acc ++ [("f32_to_f16", none, Json.mkObj [("f32_bits", jsonU32 w.toUInt32)])], r1)
    else if k == 1 then
      (acc ++ [("f16_to_f32", none, Json.mkObj [("f16_bits", jsonU16 w.toUInt16)])], r1)
    else if k == 2 then
      (acc ++ [("f32_to_bf16", none, Json.mkObj [("f32_bits", jsonU32 w.toUInt32)])], r1)
    else if k == 3 then
      (acc ++ [("bf16_to_f32", none, Json.mkObj [("bf16_bits", jsonU16 w.toUInt16)])], r1)
    else
      let (neg, r2) := r1.bool
      let (numN, r3) := r2.nat 500
      let (den, r4) := r3.range 1 32
      let num : Int := if neg then -(numN : Int) else (numN : Int)
      (acc ++ [("rne_int", none, Json.mkObj [("num", num), ("den", den)])], r4)) ([], ⟨2026120904⟩)
  buildVectorFile .f16 2026120904 edges rands

/-! ## 5. V-K8V4 -/

def genK8V4 : Except String Json :=
  -- `q_clamp_127`: scale rounds down to smallest subnormal 2^-24 (0x0001) while max is 189 * 2^-24,
  -- so `x / scale = 189` clamps to `127`.
  let clampVal := Lux.Exec.Quant.ratToF32Bits (189 * Lux.Exec.Quant.pow2 (-24))
  let subVal := Lux.Exec.Quant.ratToF32Bits (100 * Lux.Exec.Quant.pow2 (-22))
  let g32K : List UInt32 := (List.range 32).map fun (i : Nat) =>
    let q : Rat := (Int.ofNat i - 16) * Lux.Exec.Quant.pow2 (-2)
    Lux.Exec.Quant.ratToF32Bits q
  let g32V : List UInt32 := (List.range 32).map fun (i : Nat) =>
    let q : Rat := (Int.ofNat i - 15) * Lux.Exec.Quant.pow2 (-3)
    Lux.Exec.Quant.ratToF32Bits q
  let edges : List RawCase := [
    ("quant_i8", some "scale_zero_group", Json.mkObj [
      ("group_size", 2), ("row", jsonU32List [0x30800000, 0xB0800000])]),
    ("quant_i8", some "amax_below_1e-8", Json.mkObj [
      ("group_size", 2), ("row", jsonU32List [0x00000000, 0x2F000000])]),
    ("quant_i8", some "q_tie_half_even", Json.mkObj [
      ("group_size", 8),
      ("row", jsonU32List [0x3F000000, 0x3FC00000, 0x40200000, 0xBF000000,
                           0xBFC00000, 0xC0200000, 0x42FE0000, 0x00000000])]),
    ("quant_i8", some "q_clamp_127", Json.mkObj [
      ("group_size", 2), ("row", jsonU32List [clampVal, 0x00000000])]),
    ("quant_i8", some "scale_f16_subnormal", Json.mkObj [
      ("group_size", 2), ("row", jsonU32List [subVal, 0x00000000])]),
    ("quant_i8", some "scale_inf_rejected", Json.mkObj [
      ("group_size", 1), ("row", jsonU32List [0x4B000000])]),
    ("quantize_kv", some "group_32", Json.mkObj [
      ("fmt", "k8v4"), ("group_size", 32), ("k", jsonU32List g32K), ("v", jsonU32List g32V)]),
    ("pack_i4", some "int4_nibble_pack", Json.mkObj [
      ("codes", jsonIntList [-7, 7, 1, -1])])
  ]
  let fmts : Array String := #["k8v4", "k8", "k4"]
  let (rands, _) := (List.range 500).foldl (fun ((acc, rng) : List RawCase × Rng) i =>
    let k := i % 4
    if k == 0 then
      let (g, r1) := rng.range 1 5
      let gs := g * 2
      let (nGrp, r2) := r1.range 1 4
      let (row, r3) := r2.cleanF32List (gs * nGrp)
      (acc ++ [("quant_i8", none, Json.mkObj [("group_size", gs), ("row", jsonU32List row)])], r3)
    else if k == 1 then
      let (g, r1) := rng.range 1 5
      let gs := g * 2
      let (nGrp, r2) := r1.range 1 4
      let (row, r3) := r2.cleanF32List (gs * nGrp)
      (acc ++ [("quant_i4", none, Json.mkObj [("group_size", gs), ("row", jsonU32List row)])], r3)
    else if k == 2 then
      let (halfLen, r1) := rng.range 1 12
      let (raw, r2) := r1.natList (halfLen * 2) 15
      let qs := raw.map fun (x : Nat) => Int.ofNat x - 7
      (acc ++ [("pack_i4", none, Json.mkObj [("codes", jsonIntList qs)])], r2)
    else
      let (fIdx, r1) := rng.nat fmts.size
      let (dMult, r2) := r1.range 1 4
      let d := dMult * 8
      let (kRow, r3) := r2.cleanF32List d
      let (vRow, r4) := r3.cleanF32List d
      let inp := Json.mkObj [
        ("fmt", fmts.getD fIdx "k8v4"), ("group_size", 8),
        ("k", jsonU32List kRow), ("v", jsonU32List vRow)]
      (acc ++ [("quantize_kv", none, inp)], r4)) ([], ⟨2026120905⟩)
  buildVectorFile .k8v4 2026120905 edges rands

/-! ## 6. V-ENGRAM -/

def strBytes (s : String) : List UInt8 := s.toUTF8.toList

def genEngram : Except String Json :=
  let mkBlk (bid : Nat) (bs : List UInt8) : Json :=
    Json.mkObj [("bid", jsonNatDec bid), ("bytes", jsonU8List bs)]
  let edges : List RawCase := [
    ("pack_entry", some "bid_2^24-1", Json.mkObj [
      ("fp40", jsonNatDec 123456), ("bid", jsonNatDec (2 ^ 24 - 1))]),
    ("pack_entry", some "bid_2^24", Json.mkObj [
      ("fp40", jsonNatDec 4), ("bid", jsonNatDec (2 ^ 24 + 5))]),
    ("index_seal", some "bid_2^24", Json.mkObj [
      ("window_sizes", jsonNatList [8]), ("winnow_stride", 2),
      ("blocks", Json.arr #[mkBlk (2 ^ 24) (strBytes "quantum_flux_1234")])]),
    ("engram_blocks", some "overlap_0", Json.mkObj [
      ("T", 100), ("S", 4), ("Cb", 32), ("ov", 0)]),
    ("engram_blocks", some "overlap_4", Json.mkObj [
      ("T", 100), ("S", 4), ("Cb", 32), ("ov", 4)]),
    ("index_seal", some "empty_text", Json.mkObj [
      ("window_sizes", jsonNatList [8, 16]), ("winnow_stride", 4),
      ("blocks", Json.arr #[mkBlk 0 []])]),
    ("index_seal", some "byte_0x01_collision", Json.mkObj [
      ("window_sizes", jsonNatList [8]), ("winnow_stride", 1),
      ("blocks", Json.arr #[
        mkBlk 0 ((1 : UInt8) :: strBytes "abcdefg"),
        mkBlk 1 (strBytes "abcdefg")])]),
    ("query_scores", some "score_tie_bid_order", Json.mkObj [
      ("window_sizes", jsonNatList [8]), ("winnow_stride", 1),
      ("blocks", Json.arr #[
        mkBlk 0 (strBytes "alpha_token beta_token"),
        mkBlk 1 (strBytes "alpha_token beta_token")]),
      ("query", jsonU8List (strBytes "alpha_token")),
      ("top_k", 2)]),
    ("winnow", some "winnow_rightmost_min_tie", Json.mkObj [
      ("stride", 2), ("hashes", jsonNatDecList [10, 5, 5, 20])])
  ]
  let (rands, _) := (List.range 500).foldl (fun ((acc, rng) : List RawCase × Rng) i =>
    let k := i % 7
    if k == 0 then
      let (len, r1) := rng.range 0 24
      let (bs, r2) := r1.asciiBytes len
      (acc ++ [("poly_hash", none, Json.mkObj [("bytes", jsonU8List bs)])], r2)
    else if k == 1 then
      let (len, r1) := rng.range 4 32
      let (w, r2) := r1.range 1 12
      let (bs, r3) := r2.asciiBytes len
      (acc ++ [("rolling_hash", none, Json.mkObj [("window", w), ("bytes", jsonU8List bs)])], r3)
    else if k == 2 then
      let (len, r1) := rng.range 1 20
      let (stride, r2) := r1.range 1 6
      let (hs, r3) := r2.natList len 12
      (acc ++ [("winnow", none, Json.mkObj [("stride", stride), ("hashes", jsonNatDecList hs)])], r3)
    else if k == 3 then
      let (w, r1) := rng.next
      let fp := (w &&& 0xFFFFFFFFFF).toNat
      let (b, r2) := r1.nat (2 ^ 24)
      (acc ++ [("pack_entry", none, Json.mkObj [("fp40", jsonNatDec fp), ("bid", jsonNatDec b)])], r2)
    else if k == 4 then
      let (len, r1) := rng.range 8 40
      let (bs, r2) := r1.asciiBytes len
      (acc ++ [("tokens", none, Json.mkObj [("bytes", jsonU8List bs), ("trailing", 32)])], r2)
    else if k == 5 then
      let (nBlk, r1) := rng.range 1 5
      let (blks, r2) := (List.range nBlk).foldl (fun ((bsAcc, rg) : List Json × Rng) bIdx =>
        let (len, rg1) := rg.range 8 24
        let (raw, rg2) := rg1.asciiBytes len
        (bsAcc ++ [mkBlk bIdx raw], rg2)) ([], r1)
      let inp := Json.mkObj [
        ("window_sizes", jsonNatList [8]), ("winnow_stride", 2), ("blocks", Json.arr blks.toArray)]
      (acc ++ [("index_seal", none, inp)], r2)
    else
      let (cb, r1) := rng.range 4 33
      let (s, r2) := r1.range 0 16
      let (t, r3) := r2.range s (s + cb * 6 + 5)
      let (ov, r4) := r3.nat 8
      let inp := Json.mkObj [("T", t), ("S", s), ("Cb", cb), ("ov", ov)]
      (acc ++ [("engram_blocks", none, inp)], r4)) ([], ⟨2026120906⟩)
  buildVectorFile .engram 2026120906 edges rands

/-! ## 7. V-WF -/

def genWf : Except String Json :=
  let defCosts : List Rat := [1, mkRat 1 4, mkRat 1 16, mkRat 1 64]
  let dyadUtils : List Rat := [1, mkRat 13 16, mkRat 1 2, mkRat 3 16]
  let defUtils : List Rat := [1, mkRat 17 20, mkRat 1 2, mkRat 1 5]
  let jRats (xs : List Rat) : Json := Json.arr (xs.map jsonRatPair).toArray
  let edges : List RawCase := [
    ("greedy", some "eps_0", Json.mkObj [
      ("scores", jRats [4, 2, 1, mkRat 1 4]),
      ("budget", jsonRatPair (mkRat 3 2)),
      ("costs", jRats defCosts), ("utilities", jRats defUtils), ("beta0", true)]),
    ("smooth", some "eps_positive", Json.mkObj [
      ("scores", jRats [4, 2, 1, mkRat 1 4]),
      ("budget", jsonRatPair (mkRat 3 2)),
      ("costs", jRats defCosts), ("utilities", jRats dyadUtils),
      ("eps", jsonRatPair (mkRat 1 16)), ("bisect_iters", 40)]),
    ("greedy", some "budget_exact", Json.mkObj [
      ("scores", jRats [8, 4, 2, 1]),
      ("budget", jsonRatPair (mkRat 85 64)), -- 1 + 1/4 + 1/16 + 1/64
      ("costs", jRats defCosts), ("utilities", jRats dyadUtils), ("beta0", true)]),
    ("greedy", some "ratio_tie_stable", Json.mkObj [
      ("scores", jRats [2, 2, 0]),
      ("budget", jsonRatPair (mkRat 6 64)), -- min is 3/64; +3/64 fits 1 upgrade -> index 0 wins!
      ("costs", jRats defCosts), ("utilities", jRats dyadUtils), ("beta0", true)]),
    ("greedy", some "infeasible", Json.mkObj [
      ("scores", jRats [1, 2]),
      ("budget", jsonRatPair 1),
      ("costs", jRats [1, 1, mkRat 1 4, mkRat 1 16]), ("utilities", jRats dyadUtils), ("beta0", true)]),
    ("greedy", some "infeasible", Json.mkObj [
      ("scores", jRats [5, 3, 1]),
      ("budget", jsonRatPair 0),
      ("costs", jRats defCosts), ("utilities", jRats dyadUtils), ("beta0", true)])
  ]
  let (rands, _) := (List.range 500).foldl (fun ((acc, rng) : List RawCase × Rng) _ =>
    let (n, r1) := rng.range 1 10
    let (sNats, r2) := r1.natList n 64
    let scores := sNats.map fun (m : Nat) => mkRat (Int.ofNat m) 16
    let (bNum, r3) := r2.nat (n * 64 + 16)
    let budget := mkRat bNum 64
    let inp := Json.mkObj [
      ("scores", jRats scores), ("budget", jsonRatPair budget),
      ("costs", jRats defCosts), ("utilities", jRats dyadUtils), ("beta0", true)]
    (acc ++ [("greedy", none, inp)], r3)) ([], ⟨2026120907⟩)
  buildVectorFile .wf 2026120907 edges rands

/-! ## 8. V-DQ -/

def genDq : Except String Json :=
  let jRats (xs : List Rat) : Json := Json.arr (xs.map jsonRatPair).toArray
  let mkDq (scores : List Rat) (k : Int) (rs : Option Int) (delta : Int)
      (l1 l1o l2 l3 ms : Rat) (mc : Option Int) : Json :=
    Json.mkObj [
      ("scores", jRats scores), ("k", k),
      ("recent_start", match rs with | none => Json.null | some x => Json.num x),
      ("delta", delta),
      ("l1", jsonRatPair l1), ("l1o", jsonRatPair l1o),
      ("l2", jsonRatPair l2), ("l3", jsonRatPair l3),
      ("min_score", jsonRatPair ms),
      ("max_cores", match mc with | none => Json.null | some x => Json.num x)
    ]
  let edges : List RawCase := [
    ("dispersed_quota", some "k_0",
      mkDq [5, 4, 3, 2, 1] 0 none 4 (mkRat 1 5) (mkRat 2 25) (mkRat 1 20) (mkRat 1 40) (mkRat 1 1000000) none),
    ("dispersed_quota", some "recent_start_none",
      mkDq [1, 9, 2, 1, 1, 8, 3, 1, 1, 7] 5 none 4 (mkRat 1 4) (mkRat 1 8) (mkRat 1 16) (mkRat 1 32) (mkRat 1 1048576) none),
    ("dispersed_quota", some "recent_start_0",
      mkDq [5, 4, 3, 2, 1] 3 (some 0) 4 (mkRat 1 4) (mkRat 1 8) (mkRat 1 16) (mkRat 1 32) (mkRat 1 1048576) none),
    ("dispersed_quota", some "scores_below_1e-6",
      mkDq [0, mkRat 1 2000000, mkRat 1 1000000] 4 none 4 (mkRat 1 5) (mkRat 2 25) (mkRat 1 20) (mkRat 1 40) (mkRat 1 1000000) none),
    ("dispersed_quota", some "max_cores",
      mkDq [10, 0, 0, 0, 9, 0, 0, 0, 8, 0, 0, 0, 7] 6 none 4 (mkRat 1 4) (mkRat 1 8) (mkRat 1 16) (mkRat 1 32) (mkRat 1 1048576) (some 2))
  ]
  let (rands, _) := (List.range 500).foldl (fun ((acc, rng) : List RawCase × Rng) _ =>
    let (n, r1) := rng.range 1 24
    let (sNats, r2) := r1.natList n 64
    let scores := sNats.map fun (m : Nat) => mkRat (Int.ofNat m) 16
    let (k, r3) := r2.range 0 (n + 2)
    let (hasRs, r4) := r3.bool
    let (rsVal, r5) := r4.nat (n + 2)
    let rs := if hasRs then some (rsVal : Int) else none
    let (delta, r6) := r5.range 1 6
    let (hasMc, r7) := r6.bool
    let (mcVal, r8) := r7.range 1 6
    let mc := if hasMc then some (mcVal : Int) else none
    let inp := mkDq scores (k : Int) rs (delta : Int)
      (mkRat 1 4) (mkRat 1 8) (mkRat 1 16) (mkRat 1 32) (mkRat 1 1048576) mc
    (acc ++ [("dispersed_quota", none, inp)], r8)) ([], ⟨2026120908⟩)
  buildVectorFile .dq 2026120908 edges rands

/-! ## 9. V-V09-SG -/

def genV09Sg : Except String Json :=
  let jsonChunks (cs : List (List (List Nat))) : Json :=
    Json.arr (cs.map fun ch => Json.arr (ch.map jsonNatList).toArray).toArray
  let edges : List RawCase := [
    ("route", some "n_c_below_2G", Json.mkObj [
      ("G", 4), ("beam", 2), ("hier_min", 0), ("use_hier", true), ("force_flat", false),
      ("nb", 7), ("top_k", 3), ("leaf_scores", jsonIntList [3, 7, 1, 6, 2, 5, 4])]),
    ("parent_groups", some "remainder_parent", Json.mkObj [("n", 17), ("G", 4)]),
    ("route", some "parent_beam_1_dup", Json.mkObj [
      ("G", 16), ("beam", 1), ("hier_min", 0), ("use_hier", true), ("force_flat", false),
      ("nb", 33), ("top_k", 2), ("hot_idx", 32), ("hot_val", 1)]),
    ("dispatch", some "top_k_negative", Json.mkObj [
      ("G", 2), ("beam", 2), ("hier_min", 100), ("use_hier", false), ("drop_raw", false),
      ("bg", "none"), ("nb", 4), ("hq", 2), ("hkv", 1), ("q_len", 1), ("bsz", 1),
      ("rel_bias", false), ("top_k", (-1 : Int)), ("leaf_scores", jsonIntList [1, 2, 3, 4])]),
    ("dispatch", some "top_k_0", Json.mkObj [
      ("G", 2), ("beam", 2), ("hier_min", 100), ("use_hier", false), ("drop_raw", false),
      ("bg", "jensen"), ("nb", 4), ("hq", 2), ("hkv", 1), ("q_len", 1), ("bsz", 1),
      ("rel_bias", false), ("top_k", 0), ("leaf_scores", jsonIntList [1, 2, 3, 4])]),
    ("route", some "k_eff_ge_n_b", Json.mkObj [
      ("G", 2), ("beam", 2), ("hier_min", 0), ("use_hier", true), ("force_flat", false),
      ("nb", 6), ("top_k", 10), ("leaf_scores", jsonIntList [6, 1, 5, 2, 4, 3])]),
    ("route", some "hier_min_blocks_boundary", Json.mkObj [
      ("G", 2), ("beam", 2), ("hier_min", 8), ("use_hier", true), ("force_flat", false),
      ("nb", 8), ("top_k", 2), ("leaf_scores", jsonIntList [1, 8, 2, 7, 3, 6, 4, 5])]),
    ("route", some "hier_min_blocks_boundary", Json.mkObj [
      ("G", 2), ("beam", 2), ("hier_min", 8), ("use_hier", true), ("force_flat", false),
      ("nb", 9), ("top_k", 2), ("leaf_scores", jsonIntList [1, 8, 2, 7, 3, 6, 4, 5, 9])]),
    ("causal_mask", some "non_monotonic_pos", Json.mkObj [
      ("causal", true), ("qpos", jsonNatList [1, 2]), ("C", 2), ("bg", "jensen"),
      ("sink_pos", jsonNatList [0]), ("chunks", jsonChunks [[[5, 0]]]),
      ("tail_pos", jsonNatList [6]), ("branch", "pureMerged"), ("sel", jsonNatList [])]),
    ("causal_mask", some "first_segment_masked", Json.mkObj [
      ("causal", true), ("qpos", jsonNatList [0, 3]), ("C", 2), ("bg", "jensen"),
      ("sink_pos", jsonNatList [5]), ("chunks", jsonChunks [[[1, 2]]]),
      ("tail_pos", jsonNatList [0]), ("branch", "pureMerged"), ("sel", jsonNatList [])]),
    ("flush_counts", some "recent_window_unflushed", Json.mkObj [
      ("block_size", 4), ("sink_tokens", 2), ("recent_window", 8), ("appends", jsonNatList [3, 4, 3])]),
    ("validate", none, Json.mkObj [("bg", "none"), ("drop_raw", true), ("codec_bf16", true)]),
    ("slots", none, Json.mkObj [("dual", true), ("C", 16), ("nb", 10)])
  ]
  let bgs : Array String := #["none", "jensen", "cumulant"]
  let (rands, _) := (List.range 500).foldl (fun ((acc, rng) : List RawCase × Rng) i =>
    let k := i % 5
    if k == 0 then
      let (g, r1) := rng.range 2 6
      let (n, r2) := r1.range 1 40
      (acc ++ [("parent_groups", none, Json.mkObj [("n", n), ("G", g)])], r2)
    else if k == 1 then
      let (g, r1) := rng.range 2 5
      let (nb, r2) := r1.range 2 24
      let (beam, r3) := r2.range 2 6
      let (hmin, r4) := r3.nat 10
      let (uH, r5) := r4.bool
      let (fF, r6) := r5.bool
      let (tk, r7) := r6.range 1 (nb + 3)
      let (ls, r8) := r7.distinctScores nb
      let inp := Json.mkObj [
        ("G", g), ("beam", beam), ("hier_min", hmin), ("use_hier", uH), ("force_flat", fF),
        ("nb", nb), ("top_k", tk), ("leaf_scores", jsonIntList ls)]
      (acc ++ [("route", none, inp)], r8)
    else if k == 2 then
      let (g, r1) := rng.range 2 5
      let (nb, r2) := r1.range 2 14
      let (bgIdx, r3) := r2.nat 3
      let (dr, r4) := r3.bool
      let (tk, r5) := r4.range 1 (nb + 2)
      let (ls, r6) := r5.distinctScores nb
      let inp := Json.mkObj [
        ("G", g), ("beam", 2), ("hier_min", 4), ("use_hier", true), ("drop_raw", dr),
        ("bg", bgs.getD bgIdx "cumulant"), ("nb", nb), ("hq", 4), ("hkv", 2),
        ("q_len", 1), ("bsz", 1), ("rel_bias", false), ("top_k", tk), ("leaf_scores", jsonIntList ls)]
      (acc ++ [("dispatch", none, inp)], r6)
    else if k == 3 then
      let (causal, r1) := rng.bool
      let (nBlk, r2) := r1.range 1 4
      let (c, r3) := r2.range 2 4
      let blks := (List.range nBlk).map fun b => (List.range c).map fun j => 1 + b * c + j
      let qStart := 1 + nBlk * c
      let (qLen, r4) := r3.range 1 4
      let qpos := (List.range qLen).map (qStart + ·)
      let inp := Json.mkObj [
        ("causal", causal), ("qpos", jsonNatList qpos), ("C", c), ("bg", "jensen"),
        ("sink_pos", jsonNatList [0]), ("chunks", jsonChunks [blks]),
        ("tail_pos", jsonNatList [qStart]), ("branch", if i % 2 == 0 then "pureMerged" else "dense"),
        ("sel", jsonNatList [])]
      (acc ++ [("causal_mask", none, inp)], r4)
    else
      let (c, r1) := rng.range 2 8
      let (s, r2) := r1.range 0 6
      let (w, r3) := r2.range 0 10
      let (nA, r4) := r3.range 1 6
      let (apps, r5) := r4.natList nA 12
      let inp := Json.mkObj [("block_size", c), ("sink_tokens", s), ("recent_window", w), ("appends", jsonNatList apps)]
      (acc ++ [("flush_counts", none, inp)], r5)) ([], ⟨2026120909⟩)
  buildVectorFile .v09Sg 2026120909 edges rands

/-! ## 10. V-V09-UB -/

def genV09Ub : Except String Json :=
  let mkSeg (k : String) (pos : List Nat) : Json :=
    Json.mkObj [("kind", k), ("pos", jsonNatList pos)]
  let edges : List RawCase := [
    ("route", some "n_c_below_4G", Json.mkObj [
      ("G", 4), ("top_parents", 2), ("np", 10), ("top_k", 3),
      ("leaf_scores", jsonIntList [5, 1, 9, 2, 8, 3, 7, 4, 6, 10])]),
    ("parent_groups", some "remainder_parent", Json.mkObj [("n", 17), ("G", 4)]),
    ("route", some "top_parents_1_dup", Json.mkObj [
      ("G", 16), ("top_parents", 1), ("np", 4097), ("top_k", 2),
      ("hot_idx", 4096), ("hot_val", 1)]),
    ("dispatch", some "top_k_pages_0", Json.mkObj [
      ("G", 4), ("np", 4), ("hq", 2), ("hkv", 1), ("q_len", 1), ("bsz", 1),
      ("rel_bias", false), ("top_k", 0), ("fixed_ids", Json.null),
      ("leaf_scores", jsonIntList [1, 2, 3, 4])]),
    ("dispatch", some "fixed_page_ids", Json.mkObj [
      ("G", 4), ("np", 6), ("hq", 2), ("hkv", 1), ("q_len", 1), ("bsz", 1),
      ("rel_bias", false), ("top_k", 2), ("fixed_ids", jsonNatList [4, 1]),
      ("leaf_scores", jsonIntList [1, 2, 3, 4, 5, 6])]),
    ("route", some "hier_min_blocks_boundary", Json.mkObj [
      ("G", 16), ("top_parents", 2), ("np", 4096), ("top_k", 2),
      ("hot_idx", 4095), ("hot_val", 5)]),
    ("route", some "hier_min_blocks_boundary", Json.mkObj [
      ("G", 16), ("top_parents", 2), ("np", 4097), ("top_k", 2),
      ("hot_idx", 4096), ("hot_val", 5)]),
    ("causal_mask", some "non_monotonic_pos", Json.mkObj [
      ("causal", true), ("qpos", jsonNatList [1, 2]),
      ("segs", Json.arr #[mkSeg "tile" [5, 0]])])
  ]
  let (rands, _) := (List.range 500).foldl (fun ((acc, rng) : List RawCase × Rng) i =>
    let k := i % 4
    if k == 0 then
      let (g, r1) := rng.range 2 6
      let (n, r2) := r1.range 1 40
      (acc ++ [("parent_groups", none, Json.mkObj [("n", n), ("G", g)])], r2)
    else if k == 1 then
      let (g, r1) := rng.range 2 6
      let (np, r2) := r1.range 2 24
      let (tp, r3) := r2.range 2 8
      let (tk, r4) := r3.range 1 (np + 3)
      let (ls, r5) := r4.distinctScores np
      let inp := Json.mkObj [
        ("G", g), ("top_parents", tp), ("np", np), ("top_k", tk), ("leaf_scores", jsonIntList ls)]
      (acc ++ [("route", none, inp)], r5)
    else if k == 2 then
      let (g, r1) := rng.range 2 5
      let (np, r2) := r1.range 2 14
      let (tk, r3) := r2.range 1 (np + 2)
      let (useFixed, r4) := r3.bool
      let (f1, r5) := r4.nat np
      let (f2, r6) := r5.nat np
      let fids := if useFixed then jsonNatList ([f1, f2].eraseDups) else Json.null
      let (ls, r7) := r6.distinctScores np
      let inp := Json.mkObj [
        ("G", g), ("np", np), ("hq", 4), ("hkv", 2), ("q_len", 1), ("bsz", 1),
        ("rel_bias", false), ("top_k", tk), ("fixed_ids", fids), ("leaf_scores", jsonIntList ls)]
      (acc ++ [("dispatch", none, inp)], r7)
    else
      let (causal, r1) := rng.bool
      let (tLen, r2) := r1.range 2 6
      let (qLen, r3) := r2.range 1 4
      let tilePos := (List.range tLen).map (1 + ·)
      let qpos := (List.range qLen).map (tLen + ·)
      let inp := Json.mkObj [
        ("causal", causal), ("qpos", jsonNatList qpos),
        ("segs", Json.arr #[mkSeg "tok" [0], mkSeg "tile" tilePos, mkSeg "tok" [tLen + qLen]])]
      (acc ++ [("causal_mask", none, inp)], r3)) ([], ⟨2026120910⟩)
  buildVectorFile .v09Ub 2026120910 edges rands

/-! ## 11. V-V09-TQ -/

def genV09Tq : Except String Json :=
  let edges : List RawCase := [
    ("codec_meta", some "bits_2", Json.mkObj [("fmt", "tq3_v2"), ("dim", 128)]),
    ("pack_tq2", some "bits_2", Json.mkObj [("vals", jsonNatList [0, 1, 2, 3, 3, 2, 1, 0])]),
    ("codec_meta", some "bits_3", Json.mkObj [("fmt", "tq4_v4"), ("dim", 128)]),
    ("pack_tq3", some "bits_3", Json.mkObj [
      ("mse", jsonNatList [0, 1, 2, 3, 4, 5, 6, 7]),
      ("qjl", jsonNatList [1, 0, 1, 0, 1, 1, 0, 0])]),
    ("codec_meta", some "bits_4", Json.mkObj [("fmt", "tq4_mse_v4"), ("dim", 128)]),
    ("pack_tq4", some "bits_4", Json.mkObj [("vals", jsonNatList [0, 15, 7, 8, 3, 12, 1, 14])]),
    ("pack_tq3", some "tq4_v4_noqjl_dead_bit", Json.mkObj [
      ("mse", jsonNatList [0, 3, 5, 7, 2, 4, 6, 1]),
      ("qjl", jsonNatList [0, 0, 0, 0, 0, 0, 0, 0])]),
    ("tq_flush", some "tile_boundary", Json.mkObj [
      ("tile_size", 8), ("sink", 2), ("recent", 4), ("appends", jsonNatList [2, 11, 1, 8])]),
    ("tile_causal", some "tile_boundary", Json.mkObj [
      ("causal", true), ("qpos", jsonNatList [10, 11]), ("tile_pos", jsonNatList [2, 3, 9, 10])]),
    ("explicit_rs", some "explicit_rs_input", Json.mkObj [
      ("fmt", "tq4_v4"), ("dim", 8),
      ("thresholds", jsonIntList [-6, -4, -2, 0, 2, 4, 6]),
      ("codebook", jsonIntList [-7, -5, -3, -1, 1, 3, 5, 7]),
      ("z_k", jsonIntList [-8, -5, -2, 0, 1, 3, 6, 9]),
      ("proj_r", jsonIntList [-3, 0, 2, -1, 5, 0, -7, 4])])
  ]
  let fmts : Array String := #["tq4_mse_v4", "tq4_v4", "tq4_v4_noqjl", "tq3_v4", "tq3_v2", "bad_fmt"]
  let (rands, _) := (List.range 500).foldl (fun ((acc, rng) : List RawCase × Rng) i =>
    let k := i % 8
    if k == 0 then
      let (fIdx, r1) := rng.nat fmts.size
      let (dMult, r2) := r1.nat 18
      let d := if i % 16 == 0 then dMult * 8 + 3 else dMult * 8
      (acc ++ [("codec_meta", none, Json.mkObj [("fmt", fmts.getD fIdx "tq4_v4"), ("dim", d)])], r2)
    else if k == 1 then
      let (m, r1) := rng.range 1 9
      let (xs, r2) := r1.natList (m * 2) 16
      (acc ++ [("pack_tq4", none, Json.mkObj [("vals", jsonNatList xs)])], r2)
    else if k == 2 then
      let (m, r1) := rng.range 1 9
      let (ms, r2) := r1.natList (m * 2) 8
      let (ss, r3) := r2.natList (m * 2) 2
      (acc ++ [("pack_tq3", none, Json.mkObj [("mse", jsonNatList ms), ("qjl", jsonNatList ss)])], r3)
    else if k == 3 then
      let (m, r1) := rng.range 1 6
      let (xs, r2) := r1.natList (m * 4) 4
      (acc ++ [("pack_tq2", none, Json.mkObj [("vals", jsonNatList xs)])], r2)
    else if k == 4 then
      let (m, r1) := rng.range 1 4
      let (xs, r2) := r1.natList (m * 8) 2
      (acc ++ [("pack_qjl", none, Json.mkObj [("bits", jsonNatList xs)])], r2)
    else if k == 5 then
      let (nV, r1) := rng.range 2 10
      let (vsN, r2) := r1.natList nV 20
      let vs := vsN.map fun (x : Nat) => Int.ofNat x - 10
      let inp := Json.mkObj [("thresholds", jsonIntList [-6, -4, -2, 0, 2, 4, 6]), ("vals", jsonIntList vs)]
      (acc ++ [("bucketize", none, inp)], r2)
    else if k == 6 then
      let (ts, r1) := rng.range 2 10
      let (s, r2) := r1.range 0 6
      let (w, r3) := r2.range 0 8
      let (nA, r4) := r3.range 1 6
      let (apps, r5) := r4.natList nA 14
      let inp := Json.mkObj [("tile_size", ts), ("sink", s), ("recent", w), ("appends", jsonNatList apps)]
      (acc ++ [("tq_flush", none, inp)], r5)
    else
      let (causal, r1) := rng.bool
      let (qL, r2) := r1.range 1 5
      let (tL, r3) := r2.range 1 6
      let (qpos, r4) := r3.natList qL 16
      let (tpos, r5) := r4.natList tL 16
      let inp := Json.mkObj [("causal", causal), ("qpos", jsonNatList qpos), ("tile_pos", jsonNatList tpos)]
      (acc ++ [("tile_causal", none, inp)], r5)) ([], ⟨2026120911⟩)
  buildVectorFile .v09Tq 2026120911 edges rands

/-! ## 12. V-V09-MTP -/

def genV09Mtp : Except String Json :=
  let sReset : Json := Json.mkObj [("op", "reset")]
  let sIngest (l : Nat) : Json := Json.mkObj [("op", "ingest"), ("L", l)]
  let sPropose (k : Nat) (c : Bool) : Json := Json.mkObj [("op", "propose"), ("k", k), ("commit", c)]
  let edges : List RawCase := [
    ("trace", some "kv_len_eq_kv_cap", Json.mkObj [
      ("cap", 4), ("steps", Json.arr #[sIngest 4, sIngest 1])]),
    ("trace", some "slot_wraparound", Json.mkObj [
      ("cap", 4), ("steps", Json.arr #[sIngest 4, sPropose 0 true])]),
    ("trace", some "k_0_commit_step0", Json.mkObj [
      ("cap", 4), ("steps", Json.arr #[sIngest 2, sPropose 0 true])]),
    ("trace", some "rollback_restore", Json.mkObj [
      ("cap", 8), ("steps", Json.arr #[sIngest 3, sPropose 3 false])]),
    ("trace", some "reset_cache", Json.mkObj [
      ("cap", 6), ("steps", Json.arr #[sIngest 4, sReset])]),
    ("visible", none, Json.mkObj [("cap", 8), ("kv_len", 2), ("L", 3), ("i", 1)])
  ]
  let (rands, _) := (List.range 500).foldl (fun ((acc, rng) : List RawCase × Rng) i =>
    if i % 10 == 9 then
      let (cap, r1) := rng.range 4 12
      let (kvLen, r2) := r1.nat (cap - 1)
      let (l, r3) := r2.range 1 (cap - kvLen + 1)
      let (idx, r4) := r3.nat l
      let inp := Json.mkObj [("cap", cap), ("kv_len", kvLen), ("L", l), ("i", idx)]
      (acc ++ [("visible", none, inp)], r4)
    else
      let (cap, r1) := rng.range 3 10
      let (nSteps, r2) := r1.range 2 5
      let (steps, r3) := (List.range nSteps).foldl (fun ((stAcc, rg) : List Json × Rng) _ =>
        let (kind, rg1) := rg.nat 5
        if kind == 0 then (stAcc ++ [sReset], rg1)
        else if kind <= 2 then
          let (l, rg2) := rg1.range 0 5
          (stAcc ++ [sIngest l], rg2)
        else
          let (k, rg2) := rg1.range 1 4
          let (cm, rg3) := rg2.bool
          (stAcc ++ [sPropose k cm], rg3)) ([], r2)
      (acc ++ [("trace", none, Json.mkObj [("cap", cap), ("steps", Json.arr steps.toArray)])], r3)) ([], ⟨2026120912⟩)
  buildVectorFile .v09Mtp 2026120912 edges rands

/-! ## 13. V-V09-GQA -/

def genV09Gqa : Except String Json :=
  let mkAttn (hKv grp seqLen dH kvLen : Nat) (q k v : List UInt32) (bOk : List Bool) (slots : List Nat) : Json :=
    Json.mkObj [
      ("h_kv", hKv), ("group", grp), ("seq_len", seqLen), ("d_h", dH), ("kv_len", kvLen),
      ("q", jsonU32List q), ("k", jsonU32List k), ("v", jsonU32List v),
      ("bias_ok", jsonBoolList bOk), ("slot_idx", jsonNatList slots)
    ]
  let one := Lux.Exec.Quant.ratToF32Bits 1
  let half := Lux.Exec.Quant.ratToF32Bits (mkRat 1 2)
  let negHalf := Lux.Exec.Quant.ratToF32Bits (mkRat (-1) 2)
  let edges : List RawCase := [
    ("gqa_attn", some "group_1",
      mkAttn 2 1 2 4 4
        (List.replicate (2 * 2 * 4) half)
        (List.replicate (2 * 4 * 4) one)
        ([one, half, negHalf, one, half, one, one, negHalf,
          negHalf, one, half, one, one, negHalf, one, half] ++
         [half, one, negHalf, half, one, negHalf, half, one,
          one, half, one, negHalf, negHalf, half, one, one])
        [true, true, true, false] [1, 2]),
    ("gqa_attn", some "group_gt_1",
      mkAttn 2 3 2 4 4
        (List.replicate (6 * 2 * 4) half)
        (List.replicate (2 * 4 * 4) half)
        (List.replicate (2 * 4 * 4) one)
        [true, true, true, true] [1, 2]),
    ("gqa_attn", some "seq_len_1",
      mkAttn 2 2 1 4 4
        (List.replicate (4 * 1 * 4) one)
        (List.replicate (2 * 4 * 4) half)
        (List.replicate (2 * 4 * 4) half)
        [true, true, false, true] [0]),
    ("gqa_attn", some "future_mask_slot",
      mkAttn 1 2 3 4 5
        (List.replicate (2 * 3 * 4) half)
        (List.replicate (1 * 5 * 4) half)
        [one, 0, 0, 0, 0, one, 0, 0, 0, 0, one, 0, 0, 0, 0, one, one, one, one, one]
        [true, true, true, true, true] [1, 2, 3]),
    ("fold_unfold", some "group_gt_1", Json.mkObj [("h_kv", 4), ("G", 4), ("L", 3), ("h", 11), ("i", 2)]),
    ("verify_visible", some "future_mask_slot", Json.mkObj [
      ("bias_ok", jsonBoolList [true, true, true, false, true]),
      ("slot", jsonNatList [1, 2, 4]), ("L", 3)])
  ]
  let (rands, _) := (List.range 100).foldl (fun ((acc, rng) : List RawCase × Rng) i =>
    let kind := i % 3
    if kind == 0 then
      let (hKv, r1) := rng.range 1 5
      let (g, r2) := r1.range 1 5
      let (l, r3) := r2.range 1 6
      let (h, r4) := r3.nat (hKv * g)
      let (idx, r5) := r4.nat l
      let inp := Json.mkObj [("h_kv", hKv), ("G", g), ("L", l), ("h", h), ("i", idx)]
      (acc ++ [("fold_unfold", none, inp)], r5)
    else if kind == 1 then
      let (kvLen, r1) := rng.range 2 9
      let (l, r2) := r1.range 1 5
      let (bOk, r3) := (List.range kvLen).foldl (fun ((bs, rg) : List Bool × Rng) j =>
        if j == 0 then (bs ++ [true], rg)
        else let (b, rg') := rg.bool; (bs ++ [b], rg')) ([], r2)
      let (slots, r4) := r3.natList l kvLen
      let inp := Json.mkObj [("bias_ok", jsonBoolList bOk), ("slot", jsonNatList slots), ("L", l)]
      (acc ++ [("verify_visible", none, inp)], r4)
    else
      let (hKv, r1) := rng.range 1 3
      let (grp, r2) := r1.range 1 4
      let (seqLen, r3) := r2.range 1 4
      let dH := 4
      let (kvLen, r4) := r3.range (seqLen + 1) 7
      let (q, r5) := r4.cleanF32List (hKv * grp * seqLen * dH)
      let (k, r6) := r5.cleanF32List (hKv * kvLen * dH)
      let (v, r7) := r6.cleanF32List (hKv * kvLen * dH)
      let (bOk, r8) := (List.range kvLen).foldl (fun ((bs, rg) : List Bool × Rng) j =>
        if j == 0 then (bs ++ [true], rg)
        else let (b, rg') := rg.bool; (bs ++ [b], rg')) ([], r7)
      let slots := (List.range seqLen).map (1 + ·)
      let inp := mkAttn hKv grp seqLen dH kvLen q k v bOk slots
      (acc ++ [("gqa_attn", none, inp)], r8)) ([], ⟨2026120913⟩)
  buildVectorFile .v09Gqa 2026120913 edges rands

/-! ## Driver -/

def allGenerators : List (String × Except String Json) := [
  ("v_desc.json", genDesc),
  ("v_sched.json", genSched),
  ("v_spec.json", genSpec),
  ("v_f16.json", genF16),
  ("v_k8v4.json", genK8V4),
  ("v_engram.json", genEngram),
  ("v_wf.json", genWf),
  ("v_dq.json", genDq),
  ("v_v09_sg.json", genV09Sg),
  ("v_v09_ub.json", genV09Ub),
  ("v_v09_tq.json", genV09Tq),
  ("v_v09_mtp.json", genV09Mtp),
  ("v_v09_gqa.json", genV09Gqa)
]

def runGen (outDir : System.FilePath) : IO Unit := do
  IO.FS.createDirAll outDir
  let mut totalCases : Nat := 0
  for (fname, res) in allGenerators do
    match res with
    | .error e => throw (IO.userError s!"{fname}: {e}")
    | .ok j =>
      let nCases := match j.getObjVal? "cases" with
        | .ok (.arr a) => a.size
        | _ => 0
      totalCases := totalCases + nCases
      let path := outDir / fname
      IO.FS.writeFile path (j.compress ++ "\n")
      IO.println s!"wrote {path} ({nCases} cases)"
  IO.println s!"generated {allGenerators.length} files, {totalCases} total cases"

end Lux.Contract.GenVectors

import Lean.Data.Json
import Lux.Contract.Encoding
import Lux.Contract.Tolerance
import Lux.Contract.Schema
import Lux.Contract.Divergence
import Lux.Exec.Descriptor
import Lux.Exec.Float
import Lux.Exec.Schedule
import Lux.Exec.Quant
import Lux.Exec.SpecDecode
import Lux.Exec.Engram.Hash
import Lux.Exec.Engram.Winnow
import Lux.Exec.Engram.Tokens
import Lux.Exec.Engram.Index
import Lux.Exec.Select
import Lux.Exec.UpperBound
import Lux.Exec.PhotonSemigroup
import Lux.Exec.TurboQuant
import Lux.Exec.Mtp
import Lux.Exec.Gqa

/-!
# Shared Contract Evaluator & JSON Codec (`Lux.Contract.Eval`)

Core only (no Mathlib, Aeneas, AeneasMeta or `Lux.Rust`; `Lux.Check` (e) enforces it).
Pure, total evaluation and JSON serialization for the 13 discrete / exec vector families and
the `lux-oracle` JSONL protocol. Both `Lux.Contract.GenVectors` and `Lux.Contract.Oracle` call
this module so generated vectors and live oracle queries always agree identically.
-/

namespace Lux.Contract.Eval

open Lean (Json)
open Lux.Contract.Encoding
open Lux.Contract.Tolerance
open Lux.Contract.Schema
open Lux.Contract.Divergence

/-! ## JSON helpers -/

def getField (j : Json) (k : String) : Except String Json :=
  j.getObjVal? k

def getOptField (j : Json) (k : String) : Option Json :=
  match j.getObjVal? k with
  | .ok .null => none
  | .ok v => some v
  | .error _ => none

def getNatF (j : Json) (k : String) : Except String Nat := do
  (← getField j k).getNat?

def getIntF (j : Json) (k : String) : Except String Int := do
  (← getField j k).getInt?

def getBoolF (j : Json) (k : String) : Except String Bool := do
  (← getField j k).getBool?

def getStrF (j : Json) (k : String) : Except String String := do
  (← getField j k).getStr?

def getArrF (j : Json) (k : String) : Except String (List Json) := do
  let a ← (← getField j k).getArr?
  pure a.toList

def getNatListF (j : Json) (k : String) : Except String (List Nat) := do
  (← getArrF j k).mapM Json.getNat?

def getIntListF (j : Json) (k : String) : Except String (List Int) := do
  (← getArrF j k).mapM Json.getInt?

def getBoolListF (j : Json) (k : String) : Except String (List Bool) := do
  (← getArrF j k).mapM Json.getBool?

def getU8ListF (j : Json) (k : String) : Except String (List UInt8) := do
  let ns ← getNatListF j k
  pure (ns.map Nat.toUInt8)

def getU32ListF (j : Json) (k : String) : Except String (List UInt32) := do
  (← getArrF j k).mapM fromJsonU32

def getU64DecF (j : Json) (k : String) : Except String UInt64 := do
  fromJsonU64Dec (← getField j k)

def decNatDec? (s : String) : Option Nat :=
  let cs := s.toList
  if cs.isEmpty || !cs.all Char.isDigit || (cs.length > 1 && cs.head? == some '0') then none
  else some (cs.foldl (fun n c => n * 10 + (c.toNat - '0'.toNat)) 0)

def fromJsonNatDec (j : Json) : Except String Nat :=
  match j with
  | .str s =>
    match decNatDec? s with
    | some n => .ok n
    | none => .error s!"expected decimal nat, got {s.quote}"
  | .num _ => j.getNat?
  | _ => .error "expected decimal nat string or number"

def getNatDecF (j : Json) (k : String) : Except String Nat := do
  fromJsonNatDec (← getField j k)

def jsonNatDec (n : Nat) : Json := .str (toString n)

def fromJsonRatPair (j : Json) : Except String Rat := do
  let a ← j.getArr?
  if h : a.size = 2 then
    let num ← a[0].getInt?
    let den ← a[1].getNat?
    if den == 0 then throw "zero denominator in rational"
    else pure (mkRat num den)
  else throw "expected [num, den] rational pair"

def getRatF (j : Json) (k : String) : Except String Rat := do
  fromJsonRatPair (← getField j k)

def getRatListF (j : Json) (k : String) : Except String (List Rat) := do
  (← getArrF j k).mapM fromJsonRatPair

def jsonNatList (xs : List Nat) : Json := Json.arr (xs.map Lean.toJson).toArray
def jsonIntList (xs : List Int) : Json := Json.arr (xs.map Lean.toJson).toArray
def jsonBoolList (xs : List Bool) : Json := Json.arr (xs.map Json.bool).toArray
def jsonU8List (xs : List UInt8) : Json := Json.arr (xs.map fun b => Json.num b.toNat).toArray
def jsonU16List (xs : List UInt16) : Json := Json.arr (xs.map jsonU16).toArray
def jsonU32List (xs : List UInt32) : Json := Json.arr (xs.map jsonU32).toArray
def jsonU64DecList (xs : List UInt64) : Json := Json.arr (xs.map jsonU64Dec).toArray
def jsonNatDecList (xs : List Nat) : Json := Json.arr (xs.map jsonNatDec).toArray
def jsonPairNatList (xs : List (Nat × Nat)) : Json :=
  Json.arr (xs.map fun (a, b) => Json.arr #[Json.num a, Json.num b]).toArray
def jsonRatPair (r : Rat) : Json := Json.arr #[Json.num r.num, Json.num r.den]

def ratToFloat (r : Rat) : Float :=
  let n : Float := if r.num < 0 then -Float.ofNat r.num.natAbs else Float.ofNat r.num.natAbs
  n / Float.ofNat r.den

/-- Float32 bits to Lean `Float` (f64 exact widening for finite values). -/
def f32BitsToFloat (x : UInt32) : Float :=
  let sign : Float := if (x >>> 31) == 1 then -1.0 else 1.0
  let e : Nat := ((x >>> 23) &&& 0xFF).toNat
  let m : Nat := (x &&& 0x7FFFFF).toNat
  if e == 0xFF then
    if m == 0 then sign * (1.0 / 0.0) else (0.0 / 0.0)
  else if e == 0 then
    sign * Float.ofNat m * (Float.pow 2.0 (-149.0))
  else
    sign * Float.ofNat (0x800000 + m) * Float.pow 2.0 (Float.ofInt ((e : Int) - 150))

/-- Lean `Float` (f64) to f32 bits (via f64 IEEE-754 bit pattern). -/
def floatToF32Bits (f : Float) : UInt32 :=
  let b : UInt64 := f.toBits
  let sign : UInt32 := ((b >>> 32) &&& 0x80000000).toUInt32
  let e64 : Int := (((b >>> 52) &&& 0x7FF).toNat : Int)
  let m64 : UInt64 := b &&& 0xFFFFFFFFFFFFF
  if e64 == 0x7FF then
    if m64 == 0 then sign ||| (0x7F800000 : UInt32)
    else sign ||| (0x7FC00000 : UInt32) ||| ((m64 >>> 29).toUInt32 &&& (0x3FFFFF : UInt32))
  else if e64 == 0 then
    sign
  else
    let eu : Int := e64 - 1023
    if eu > 127 then sign ||| (0x7F800000 : UInt32)
    else if eu ≥ -126 then
      let full : UInt64 := ((1 : UInt64) <<< 52) ||| m64
      let q : UInt64 := full >>> 29
      let rem : UInt64 := full &&& (((1 : UInt64) <<< 29) - 1)
      let half : UInt64 := (1 : UInt64) <<< 28
      let q' := if rem > half || (rem == half && (q &&& 1) == 1) then q + 1 else q
      let e32 : UInt32 := ((eu + 127).toNat).toUInt32
      if q' >= ((1 : UInt64) <<< 24) then
        if e32 + 1 ≥ 255 then sign ||| (0x7F800000 : UInt32)
        else sign ||| ((e32 + 1) <<< 23)
      else
        sign ||| (e32 <<< 23) ||| (q'.toUInt32 &&& (0x7FFFFF : UInt32))
    else if eu ≥ -150 then
      let sh : UInt64 := (-126 - eu + 29).toNat.toUInt64
      let full : UInt64 := ((1 : UInt64) <<< 52) ||| m64
      let q : UInt64 := full >>> sh
      let rem : UInt64 := full &&& (((1 : UInt64) <<< sh) - 1)
      let half : UInt64 := (1 : UInt64) <<< (sh - 1)
      let q' := if rem > half || (rem == half && (q &&& 1) == 1) then q + 1 else q
      sign ||| q'.toUInt32
    else sign

/-! ## 1. V-DESC (`Lux.Exec.Descriptor`) -/

def evalDesc (op : String) (inp : Json) : Except String Json := do
  match op with
  | "pack" =>
    let phys ← getNatDecF inp "phys"
    let tier ← getNatF inp "tier"
    let slots ← getNatF inp "slot_count"
    let flags ← getNatF inp "flags"
    match Lux.Exec.Descriptor.packChecked phys tier slots flags with
    | some v =>
      pure <| Json.mkObj [("ok", true), ("packed", jsonU64Dec v), ("hex", jsonU64 v)]
    | none =>
      pure <| Json.mkObj [("ok", false), ("error", "ValueError")]
  | "unpack" =>
    let v ← getU64DecF inp "packed"
    let (phys, tier, slots, flags) := Lux.Exec.Descriptor.unpackTuple v
    pure <| Json.mkObj [
      ("phys", jsonNatDec phys), ("tier", tier), ("slot_count", slots), ("flags", flags)
    ]
  | _ => throw s!"V-DESC: unknown op {op}"

/-! ## 2. V-SCHED (`Lux.Exec.Schedule`) -/

def evalSched (op : String) (inp : Json) : Except String Json := do
  match op with
  | "select_sched" =>
    let explicit ← match getOptField inp "explicit" with
      | none => pure none
      | some j =>
        let arr ← j.getArr?
        let ps ← arr.toList.mapM fun pair => do
          let a ← pair.getArr?
          if h : a.size = 2 then pure (← a[0].getNat?, ← a[1].getNat?)
          else throw "expected [lid, g]"
        pure (some ps)
    let useC3 ← getBoolF inp "use_c3"
    let useB ← getBoolF inp "use_b"
    let useA ← getBoolF inp "use_a"
    let cfgStr ← getStrF inp "cfg"
    let numLayers ← getNatF inp "num_layers"
    let kvLayers ← getNatListF inp "kv_layers"
    let res := Lux.Exec.Schedule.selectSched explicit useC3 useB useA
      (Lux.Exec.Schedule.Sched.ofConfig cfgStr) numLayers kvLayers
    pure <| Json.mkObj [("groups", jsonPairNatList res)]
  | "loop_schedule" =>
    let s : Lux.Exec.Schedule.LoopedLayerSchedule := {
      physicalLayers := ← getNatF inp "physical_layers"
      coreStart := ← getNatF inp "core_start"
      coreEnd := ← getNatF inp "core_end"
      numPasses := ← getNatF inp "num_passes"
    }
    let p2l := match s.physicalToLogicalMap with
      | none => Json.null
      | some m => Json.arr (m.map jsonNatList).toArray
    pure <| Json.mkObj [
      ("logical_layer_count", s.logicalLayerCount),
      ("execution_order", jsonNatList s.executionOrder),
      ("phys_to_log", p2l)
    ]
  | "zone_partition" =>
    let kv ← getNatListF inp "kv_layers"
    let (e, c, r) := Lux.Exec.Schedule.zonePartition kv
    pure <| Json.mkObj [
      ("early", jsonNatList e),
      ("reasoning_core", jsonNatList c),
      ("retrieval", jsonNatList r)
    ]
  | _ => throw s!"V-SCHED: unknown op {op}"

/-! ## 3. V-SPEC (`Lux.Exec.SpecDecode`) -/

def evalSpec (op : String) (inp : Json) : Except String Json := do
  match op with
  | "verify_greedy" =>
    let draft ← getNatListF inp "draft"
    let rowsJ ← getArrF inp "logits"
    let rows ← rowsJ.mapM fun r => do (← r.getArr?).toList.mapM Json.getInt?
    let preds := rows.map Lux.Exec.SpecDecode.argmaxFirst
    let (em, acc) := Lux.Exec.SpecDecode.verifyGreedy draft preds
    pure <| Json.mkObj [("emitted", jsonNatList em), ("accepted", acc)]
  | "pld_propose" =>
    let corpus ← getNatListF inp "corpus"
    let recent ← getNatListF inp "recent"
    let maxN ← getIntF inp "max_ngram"
    let minN ← getIntF inp "min_ngram"
    let draftK ← getIntF inp "draft_k"
    let kOpt ← match getOptField inp "k" with
      | none => pure none
      | some j => pure (some (← j.getInt?))
    let p := Lux.Exec.SpecDecode.Pld.ofArgs corpus maxN minN draftK
    let (cand, matched) := Lux.Exec.SpecDecode.propose p recent kOpt
    pure <| Json.mkObj [("draft", jsonNatList cand), ("matched_ngram", matched)]
  | _ => throw s!"V-SPEC: unknown op {op}"

/-! ## 4. V-F16 (`Lux.Exec.Float`) -/

def evalF16 (op : String) (inp : Json) : Except String Json := do
  match op with
  | "f32_to_f16" =>
    let x ← fromJsonU32 (← getField inp "f32_bits")
    pure <| Json.mkObj [("f16_bits", jsonU16 (Lux.Exec.Float.f32BitsToF16Bits x))]
  | "f16_to_f32" =>
    let h ← fromJsonU16 (← getField inp "f16_bits")
    pure <| Json.mkObj [("f32_bits", jsonU32 (Lux.Exec.Float.f16BitsToF32Bits h))]
  | "f32_to_bf16" =>
    let x ← fromJsonU32 (← getField inp "f32_bits")
    pure <| Json.mkObj [("bf16_bits", jsonU16 (Lux.Exec.Float.f32BitsToBf16Bits x))]
  | "bf16_to_f32" =>
    let b ← fromJsonU16 (← getField inp "bf16_bits")
    pure <| Json.mkObj [("f32_bits", jsonU32 (Lux.Exec.Float.bf16BitsToF32Bits b))]
  | "rne_int" =>
    let num ← getIntF inp "num"
    let den ← getNatF inp "den"
    if den == 0 then throw "zero denominator"
    let r := Lux.Exec.Float.roundTiesEvenInt (mkRat num den)
    pure <| Json.mkObj [("rounded", r)]
  | _ => throw s!"V-F16: unknown op {op}"

/-! ## 5. V-K8V4 (`Lux.Exec.Quant`) -/

def jsonCodes : Lux.Exec.Quant.Codes → Json
  | .i8 qs => jsonIntList qs
  | .u4 bs => jsonU8List bs

def evalK8V4 (op : String) (inp : Json) : Except String Json := do
  match op with
  | "quant_i8" =>
    let g ← getNatF inp "group_size"
    let row ← getU32ListF inp "row"
    match Lux.Exec.Quant.quantRowI8 g row with
    | some (qs, sc) =>
      pure <| Json.mkObj [("ok", true), ("codes", jsonIntList qs), ("scales", jsonU16List sc)]
    | none =>
      pure <| Json.mkObj [("ok", false), ("error", "InvalidOrInfScale")]
  | "quant_i4" =>
    let g ← getNatF inp "group_size"
    let row ← getU32ListF inp "row"
    match Lux.Exec.Quant.quantRowI4 g row with
    | some (bs, sc) =>
      pure <| Json.mkObj [("ok", true), ("packed", jsonU8List bs), ("scales", jsonU16List sc)]
    | none =>
      pure <| Json.mkObj [("ok", false), ("error", "InvalidOrInfScale")]
  | "pack_i4" =>
    let qs ← getIntListF inp "codes"
    let bs := Lux.Exec.Quant.packI4 qs
    let un := Lux.Exec.Quant.unpackI4 bs
    pure <| Json.mkObj [("packed", jsonU8List bs), ("unpacked", jsonIntList un)]
  | "quantize_kv" =>
    let fmtStr ← getStrF inp "fmt"
    let fmt ← match fmtStr with
      | "k8v4" => pure Lux.Exec.Quant.KvFmt.k8v4
      | "k8" => pure Lux.Exec.Quant.KvFmt.k8
      | "k4" => pure Lux.Exec.Quant.KvFmt.k4
      | _ => throw s!"unknown k8v4 fmt {fmtStr}"
    let g ← getNatF inp "group_size"
    let k ← getU32ListF inp "k"
    let v ← getU32ListF inp "v"
    let eg := Lux.Exec.Quant.effG g k.length
    match Lux.Exec.Quant.quantizeKV fmt g k v with
    | some ((kc, ks), (vc, vs)) =>
      pure <| Json.mkObj [
        ("ok", true), ("eff_g", eg),
        ("k_codes", jsonCodes kc), ("k_scales", jsonU16List ks),
        ("v_codes", jsonCodes vc), ("v_scales", jsonU16List vs)
      ]
    | none =>
      pure <| Json.mkObj [("ok", false), ("error", "InvalidOrInfScale")]
  | _ => throw s!"V-K8V4: unknown op {op}"

/-! ## 6. V-ENGRAM (`Lux.Exec.Engram.*`, `Lux.Exec.Select.engramBlocks`) -/

def upsertMax (m : List (Nat × Float)) (k : Nat) (v : Float) : List (Nat × Float) :=
  if m.any (·.1 == k) then
    m.map fun (k', v') => if k' == k then (k', if v' < v then v else v') else (k', v')
  else m ++ [(k, v)]

def addScore (m : List (Nat × Float)) (k : Nat) (dv : Float) : List (Nat × Float) :=
  if m.any (·.1 == k) then
    m.map fun (k', v') => if k' == k then (k', v' + dv) else (k', v')
  else m ++ [(k, dv)]

/-- Exact mirror of `ByteEngramIndex.query_scores` (`byte_engram.py:231-296`). -/
def engramQueryScores (fixes : Fixes) (idx : Lux.Exec.Engram.Index.Index) (raw : List UInt8)
    (topK : Option Nat) : Option (List (Nat × Float)) :=
  if idx.numBlocks == 0 then some []
  else match idx.seal fixes with
  | none => none
  | some arr =>
    if arr.isEmpty then some []
    else
      let winFps := idx.cfg.windowSizes.flatMap fun w =>
        (Lux.Exec.Engram.Hash.rolling w raw).map Lux.Exec.Engram.Hash.fp40
      let qw0 : List (Nat × Float) := winFps.foldl (fun acc fp => upsertMax acc fp 0.25) []
      let qw1 := (Lux.Exec.Engram.Tokens.wordTokens raw).foldl (fun acc (st, tok) =>
        let low := Lux.Exec.Engram.Tokens.lowerBytes tok
        if Lux.Exec.Engram.Tokens.isStop low then acc
        else
          let fp := Lux.Exec.Engram.Hash.fp40 (Lux.Exec.Engram.Hash.polyHashN (1 :: low))
          let w := if Lux.Exec.Engram.Tokens.isEntity raw st tok then 4.0 else 2.5
          upsertMax acc fp w) qw0
      let qw2 := (Lux.Exec.Engram.Tokens.codeIdents raw 512).foldl (fun acc id =>
        let fp := Lux.Exec.Engram.Hash.fp40 (Lux.Exec.Engram.Hash.polyHashN id)
        upsertMax acc fp 4.0) qw1
      let nBlocksF := Float.ofNat idx.numBlocks
      let defCanon := Lux.Exec.Engram.Index.canon idx.defPairs
      let scores := qw2.foldl (fun acc (fp, qw) =>
        let hits := arr.filter fun v => ((v >>> 24) &&& (0xFFFFFFFFFF : UInt64)).toNat == fp
        let df := hits.length
        if df == 0 then acc
        else
          let idf := Float.log ((nBlocksF + 1.0) / (Float.ofNat df + 1.0)) + 1.0
          let spec := if qw >= 2.0 then idf * idf else idf
          hits.foldl (fun acc2 v =>
            let bid := (v &&& (0xFFFFFF : UInt64)).toNat
            let isDef := defCanon.any fun p => p.1 == fp && p.2 == bid
            let mult := if isDef then 2.0 else 1.0
            addScore acc2 bid (spec * qw * mult)) acc) []
      let sorted := scores.mergeSort fun a b => a.2 >= b.2
      let final := match topK with
        | some k => sorted.take k
        | none => sorted
      some final

def evalEngram (fixes : Fixes) (op : String) (inp : Json) : Except String Json := do
  match op with
  | "poly_hash" =>
    let bs ← getU8ListF inp "bytes"
    let h := Lux.Exec.Engram.Hash.polyHashN bs
    let fp := Lux.Exec.Engram.Hash.fp40 h
    pure <| Json.mkObj [("hash", jsonNatDec h), ("fp40", jsonNatDec fp)]
  | "rolling_hash" =>
    let w ← getNatF inp "window"
    let bs ← getU8ListF inp "bytes"
    let hs := Lux.Exec.Engram.Hash.rolling w bs
    pure <| Json.mkObj [("hashes", jsonNatDecList hs)]
  | "winnow" =>
    let stride ← getNatF inp "stride"
    let hs ← (← getArrF inp "hashes").mapM fromJsonNatDec
    let sel := Lux.Exec.Engram.Winnow.winnow hs stride
    pure <| Json.mkObj [("selected", jsonNatDecList sel)]
  | "pack_entry" =>
    let fp ← getNatDecF inp "fp40"
    let bid ← getNatDecF inp "bid"
    match Lux.Exec.Engram.Hash.pack fixes fp bid with
    | some v =>
      let (ufp, ubid) := Lux.Exec.Engram.Hash.unpack v
      pure <| Json.mkObj [
        ("ok", true), ("packed", jsonU64Dec v),
        ("unpacked_fp40", jsonNatDec ufp), ("unpacked_bid", jsonNatDec ubid)
      ]
    | none =>
      pure <| Json.mkObj [("ok", false), ("error", "BidOutOfRange")]
  | "tokens" =>
    let bs ← getU8ListF inp "bytes"
    let trailing ← getNatF inp "trailing"
    let wt := Lux.Exec.Engram.Tokens.wordTokens bs
    let ci := Lux.Exec.Engram.Tokens.codeIdents bs trailing
    let ds := Lux.Exec.Engram.Tokens.defSites bs
    pure <| Json.mkObj [
      ("word_starts", jsonNatList (wt.map (·.1))),
      ("word_tokens", Json.arr (wt.map (fun p => jsonU8List p.2)).toArray),
      ("code_idents", Json.arr (ci.map jsonU8List).toArray),
      ("def_sites", Json.arr (ds.map jsonU8List).toArray)
    ]
  | "is_entity" =>
    let bs ← getU8ListF inp "bytes"
    let st ← getNatF inp "start"
    let tok ← getU8ListF inp "tok"
    pure <| Json.mkObj [("is_entity", Lux.Exec.Engram.Tokens.isEntity bs st tok)]
  | "index_seal" =>
    let ws ← getNatListF inp "window_sizes"
    let stride ← getNatF inp "winnow_stride"
    let blksJ ← getArrF inp "blocks"
    let mut idx : Lux.Exec.Engram.Index.Index := { cfg := { windowSizes := ws, winnowStride := stride } }
    for bj in blksJ do
      let bid ← getNatDecF bj "bid"
      let bs ← getU8ListF bj "bytes"
      idx := Lux.Exec.Engram.Index.addBlock idx bid bs
    match idx.seal fixes with
    | some arr =>
      pure <| Json.mkObj [("ok", true), ("num_blocks", idx.numBlocks), ("entries", jsonU64DecList arr)]
    | none =>
      pure <| Json.mkObj [("ok", false), ("error", "BidOutOfRange")]
  | "query_scores" =>
    let ws ← getNatListF inp "window_sizes"
    let stride ← getNatF inp "winnow_stride"
    let blksJ ← getArrF inp "blocks"
    let mut idx : Lux.Exec.Engram.Index.Index := { cfg := { windowSizes := ws, winnowStride := stride } }
    for bj in blksJ do
      let bid ← getNatDecF bj "bid"
      let bs ← getU8ListF bj "bytes"
      idx := Lux.Exec.Engram.Index.addBlock idx bid bs
    let qbs ← getU8ListF inp "query"
    let topK ← match getOptField inp "top_k" with
      | none => pure none
      | some j => pure (some (← j.getNat?))
    match engramQueryScores fixes idx qbs topK with
    | some scs =>
      let scJson := scs.map fun (bid, sc) =>
        Json.mkObj [("bid", bid), ("score_bits", jsonU64 sc.toBits)]
      pure <| Json.mkObj [
        ("ok", true),
        ("provenance", "libm"),
        ("ranked_bids", jsonNatList (scs.map (·.1))),
        ("scores", Json.arr scJson.toArray)
      ]
    | none =>
      pure <| Json.mkObj [("ok", false), ("error", "BidOutOfRange")]
  | "engram_blocks" =>
    let t ← getNatF inp "T"
    let s ← getNatF inp "S"
    let cb ← getNatF inp "Cb"
    let ov ← getNatF inp "ov"
    pure <| Json.mkObj [("spans", jsonPairNatList (Lux.Exec.Select.engramBlocks t s cb ov))]
  | _ => throw s!"V-ENGRAM: unknown op {op}"

/-! ## 7. V-WF (`Lux.Exec.Select.greedy` + smooth bisection for `eps_positive`) -/

def softProbs (scores costs utils : List Float) (lam eps : Float) : List (List Float) :=
  scores.map fun s =>
    let logits := (List.range 4).map fun r =>
      (s * utils.getD r 0.0 - lam * costs.getD r 0.0) / eps
    let mx := logits.foldl (fun a b => if a < b then b else a) (-1.0e300)
    let exps := logits.map fun l => Float.exp (l - mx)
    let sm := exps.foldl (· + ·) 0.0
    exps.map (· / sm)

def argmaxF (xs : List Float) : Nat :=
  ((xs.zipIdx.foldl (fun (b : Option (Float × Nat)) (xi : Float × Nat) =>
    match b with
    | none => some xi
    | some (m, j) => if m < xi.1 then some xi else some (m, j)) none).map (·.2)).getD 0

def evalWf (op : String) (inp : Json) : Except String Json := do
  match op with
  | "greedy" =>
    let scores ← getRatListF inp "scores"
    let budget ← getRatF inp "budget"
    let costs ← getRatListF inp "costs"
    let utils ← getRatListF inp "utilities"
    let beta0 ← getBoolF inp "beta0"
    match Lux.Exec.Select.greedy scores budget costs utils beta0 with
    | some alloc =>
      pure <| Json.mkObj [
        ("ok", true),
        ("tiers", jsonNatList alloc.tiers),
        ("lam_inf", alloc.lam.isNone),
        ("total_cost", jsonRatPair alloc.cost),
        ("total_utility", jsonRatPair alloc.util)
      ]
    | none =>
      pure <| Json.mkObj [("ok", false), ("error", "ValueError")]
  | "smooth" =>
    let scoresR ← getRatListF inp "scores"
    let budgetR ← getRatF inp "budget"
    let costsR ← getRatListF inp "costs"
    let utilsR ← getRatListF inp "utilities"
    let epsR ← getRatF inp "eps"
    let iters ← getNatF inp "bisect_iters"
    match Lux.Exec.Select.tierRatios costsR utilsR with
    | none => pure <| Json.mkObj [("ok", false), ("error", "ValueError")]
    | some (r32, _, _) =>
      let scores := scoresR.map fun x => let f := ratToFloat x; if f < 0.0 then 0.0 else f
      let costs := costsR.map ratToFloat
      let utils := utilsR.map ratToFloat
      let budget := ratToFloat budgetR
      let eps := ratToFloat epsR
      let n := scores.length
      if n == 0 then pure <| Json.mkObj [("ok", true), ("tiers", Json.arr #[])]
      else
        let minC := Float.ofNat n * costs.getD 3 0.0
        let maxC := Float.ofNat n * costs.getD 0 0.0
        if budget <= minC + 1.0e-12 then
          pure <| Json.mkObj [("ok", true), ("tiers", jsonNatList (List.replicate n 3))]
        else if budget >= maxC - 1.0e-12 then
          pure <| Json.mkObj [("ok", true), ("tiers", jsonNatList (List.replicate n 0))]
        else
          let maxS := scores.foldl (fun a b => if a < b then b else a) 0.0
          let maxLam := maxS * ratToFloat r32 * 2.0 + 10.0 * eps + 1.0
          let (_, hi) := Nat.repeat (fun (lh : Float × Float) =>
            let mid := 0.5 * (lh.1 + lh.2)
            let ps := softProbs scores costs utils mid eps
            let cost := ps.foldl (fun acc row =>
              acc + ((List.range 4).foldl (fun a r => a + row.getD r 0.0 * costs.getD r 0.0) 0.0)) 0.0
            if cost > budget then (mid, lh.2) else (lh.1, mid)) iters (0.0, maxLam)
          let ps := softProbs scores costs utils hi eps
          let tiers := ps.map argmaxF
          pure <| Json.mkObj [("ok", true), ("tiers", jsonNatList tiers)]
  | _ => throw s!"V-WF: unknown op {op}"

/-! ## 8. V-DQ (`Lux.Exec.Select.dispersedQuota`) -/

def evalDq (op : String) (inp : Json) : Except String Json := do
  match op with
  | "dispersed_quota" =>
    let scores ← getRatListF inp "scores"
    let rsOpt ← match getOptField inp "recent_start" with
      | none => pure none
      | some j => pure (some (← j.getInt?))
    let mcOpt ← match getOptField inp "max_cores" with
      | none => pure none
      | some j => pure (some (← j.getInt?))
    let cfg : Lux.Exec.Select.DqCfg := {
      k := ← getIntF inp "k"
      recentStart := rsOpt
      delta := ← getIntF inp "delta"
      l1 := ← getRatF inp "l1"
      l1o := ← getRatF inp "l1o"
      l2 := ← getRatF inp "l2"
      l3 := ← getRatF inp "l3"
      minScore := ← getRatF inp "min_score"
      maxCores := mcOpt
    }
    let sel := Lux.Exec.Select.dispersedQuota scores cfg
    pure <| Json.mkObj [("selected", jsonNatList sel)]
  | _ => throw s!"V-DQ: unknown op {op}"

/-! ## 9 & 10. V-V09-SG & V-V09-UB (`Lux.Exec.PhotonSemigroup`, `Lux.Exec.UpperBound`) -/

def errTag : Lux.Exec.UpperBound.Err → String
  | .valueError => "valueError"
  | .indexError => "indexError"
  | .runtimeError => "runtimeError"
  | .parentBeam => "parentBeam"
  | .topKInvalid => "topKInvalid"
  | .nonMonotonic => "nonMonotonic"

def bgOfStr? : String → Option Lux.Exec.PhotonSemigroup.BgMode
  | "none" => some .none
  | "jensen" => some .jensen
  | "cumulant" => some .cumulant
  | _ => none

def bgTag : Lux.Exec.PhotonSemigroup.BgMode → String
  | .none => "none"
  | .jensen => "jensen"
  | .cumulant => "cumulant"

/-- Build `(ps, ls)` from either explicit `leaf_scores` list or compact `{hot_idx, hot_val}` spec.
Parent score `ps p` is `max_{i in parent group p} ls i` (matches AABB semigroup merge). -/
def parseLeafAndParentScores (inp : Json) (n G : Nat) : Except String ((Nat → Rat) × (Nat → Rat)) := do
  match getOptField inp "hot_idx" with
  | some hiJ =>
    let hotIdx ← hiJ.getNat?
    let hotVal ← getIntF inp "hot_val"
    let ls : Nat → Rat := fun i => if i == hotIdx then (hotVal : Rat) else 0
    let hotPar := if G == 0 then hotIdx else hotIdx / G
    let ps : Nat → Rat := fun p => if p == hotPar then (hotVal : Rat) else 0
    pure (ps, ls)
  | none =>
    let lsList ← getIntListF inp "leaf_scores"
    let arr := lsList.toArray
    let ls : Nat → Rat := fun i => (arr.getD i 0 : Rat)
    let groups := Lux.Exec.UpperBound.parentGroups n G
    let pArr : Array Rat := (groups.map fun (lo, hi) =>
      let vals := (List.range' lo (hi - lo)).map ls
      (Lux.Exec.Select.ratMax? vals).getD 0).toArray
    let ps : Nat → Rat := fun p => pArr.getD p 0
    pure (ps, ls)

def evalV09Sg (fixes : Fixes) (op : String) (inp : Json) : Except String Json := do
  match op with
  | "parent_groups" =>
    let n ← getNatF inp "n"
    let g ← getNatF inp "G"
    let gs := Lux.Exec.UpperBound.parentGroups n g
    pure <| Json.mkObj [("groups", jsonPairNatList gs), ("num_parents", gs.length)]
  | "validate" =>
    let bg ← getStrF inp "bg"
    let dropRaw ← getBoolF inp "drop_raw"
    let codecBf16 ← getBoolF inp "codec_bf16"
    match Lux.Exec.PhotonSemigroup.validate bg dropRaw codecBf16 with
    | .ok m => pure <| Json.mkObj [("ok", true), ("bg", bgTag m)]
    | .error e => pure <| Json.mkObj [("ok", false), ("error", errTag e)]
  | "route" =>
    let g ← getNatF inp "G"
    let beam ← getNatF inp "beam"
    let hierMin ← getNatF inp "hier_min"
    let useHier ← getBoolF inp "use_hier"
    let forceFlat ← getBoolF inp "force_flat"
    let nb ← getNatF inp "nb"
    let topK ← getIntF inp "top_k"
    let (ps, ls) ← parseLeafAndParentScores inp nb g
    let cfg : Lux.Exec.PhotonSemigroup.Cfg := {
      G := g, beam := beam, hierMin := hierMin, useHier := useHier
    }
    match Lux.Exec.PhotonSemigroup.route fixes cfg forceFlat nb topK ps ls with
    | .ok ids => pure <| Json.mkObj [("ok", true), ("ids", jsonNatList ids)]
    | .error e => pure <| Json.mkObj [("ok", false), ("error", errTag e)]
  | "dispatch" =>
    let g ← getNatF inp "G"
    let beam ← getNatF inp "beam"
    let hierMin ← getNatF inp "hier_min"
    let useHier ← getBoolF inp "use_hier"
    let dropRaw ← getBoolF inp "drop_raw"
    let bgStr ← getStrF inp "bg"
    let some bg := bgOfStr? bgStr | throw s!"invalid bg {bgStr}"
    let nb ← getNatF inp "nb"
    let hq ← getNatF inp "hq"
    let hkv ← getNatF inp "hkv"
    let qLen ← getNatF inp "q_len"
    let bsz ← getNatF inp "bsz"
    let relBias ← getBoolF inp "rel_bias"
    let topK ← match getOptField inp "top_k" with
      | none => pure none
      | some j => pure (some (← j.getInt?))
    let (ps, ls) ← parseLeafAndParentScores inp nb g
    let cfg : Lux.Exec.PhotonSemigroup.Cfg := {
      G := g, beam := beam, hierMin := hierMin, useHier := useHier, dropRaw := dropRaw, bg := bg
    }
    match Lux.Exec.PhotonSemigroup.dispatch fixes cfg nb hq hkv qLen bsz relBias topK ps ls with
    | .ok none => pure <| Json.mkObj [("ok", true), ("branch", "none"), ("ids", Json.arr #[])]
    | .ok (some .pureMerged) => pure <| Json.mkObj [("ok", true), ("branch", "pureMerged"), ("ids", Json.arr #[])]
    | .ok (some .dense) => pure <| Json.mkObj [("ok", true), ("branch", "dense"), ("ids", Json.arr #[])]
    | .ok (some (.sparse ids)) => pure <| Json.mkObj [("ok", true), ("branch", "sparse"), ("ids", jsonNatList ids)]
    | .error e => pure <| Json.mkObj [("ok", false), ("error", errTag e)]
  | "causal_mask" =>
    let causal ← getBoolF inp "causal"
    let qpos ← getNatListF inp "qpos"
    let c ← getNatF inp "C"
    let bgStr ← getStrF inp "bg"
    let some bg := bgOfStr? bgStr | throw s!"invalid bg {bgStr}"
    let sinkPos ← getNatListF inp "sink_pos"
    let chunksJ ← getArrF inp "chunks"
    let chunks ← chunksJ.mapM fun cj => do
      (← cj.getArr?).toList.mapM fun bj => do (← bj.getArr?).toList.mapM Json.getNat?
    let tailPos ← getNatListF inp "tail_pos"
    let brStr ← getStrF inp "branch"
    let sel ← getNatListF inp "sel"
    let br ← match brStr with
      | "pureMerged" => pure Lux.Exec.PhotonSemigroup.Branch.pureMerged
      | "dense" => pure Lux.Exec.PhotonSemigroup.Branch.dense
      | "sparse" => pure (Lux.Exec.PhotonSemigroup.Branch.sparse sel)
      | _ => throw s!"invalid branch {brStr}"
    let segs := Lux.Exec.PhotonSemigroup.psSegs c bg sinkPos chunks tailPos br
    match Lux.Exec.UpperBound.causalMask fixes causal qpos segs with
    | .ok m => pure <| Json.mkObj [("ok", true), ("mask", Json.arr (m.map jsonBoolList).toArray)]
    | .error e => pure <| Json.mkObj [("ok", false), ("error", errTag e)]
  | "slots" =>
    let dual ← getBoolF inp "dual"
    let c ← getNatF inp "C"
    let nb ← getNatF inp "nb"
    let spb := Lux.Exec.PhotonSemigroup.slotsPerBlock dual c
    let bgm := Lux.Exec.PhotonSemigroup.bgMass dual c
    pure <| Json.mkObj [("slots_per_block", spb), ("bg_mass", bgm), ("total_slots", nb * spb)]
  | "flush_counts" =>
    let c ← getNatF inp "block_size"
    let s ← getNatF inp "sink_tokens"
    let w ← getNatF inp "recent_window"
    let appends ← getNatListF inp "appends"
    let st := Lux.Exec.TurboQuant.tqRun c s w appends
    pure <| Json.mkObj [
      ("total", st.total), ("sink", st.sink), ("num_blocks", st.tiles), ("tail", st.tail)
    ]
  | _ => throw s!"V-V09-SG: unknown op {op}"

def parseSegKind (s : String) : Except String Lux.Exec.UpperBound.SegKind :=
  match s with
  | "tok" => pure .tok
  | "tile" => pure .tile
  | "summ" => pure .summ
  | _ => throw s!"invalid seg kind {s}"

def evalV09Ub (fixes : Fixes) (op : String) (inp : Json) : Except String Json := do
  match op with
  | "parent_groups" =>
    let n ← getNatF inp "n"
    let g ← getNatF inp "G"
    let gs := Lux.Exec.UpperBound.parentGroups n g
    pure <| Json.mkObj [("groups", jsonPairNatList gs), ("num_parents", gs.length)]
  | "route" =>
    let g ← getNatF inp "G"
    let tp ← getNatF inp "top_parents"
    let np ← getNatF inp "np"
    let topK ← getIntF inp "top_k"
    let (ps, ls) ← parseLeafAndParentScores inp np g
    match Lux.Exec.UpperBound.route fixes g tp np topK ps ls with
    | .ok ids => pure <| Json.mkObj [("ok", true), ("ids", jsonNatList ids)]
    | .error e => pure <| Json.mkObj [("ok", false), ("error", errTag e)]
  | "dispatch" =>
    let g ← getNatF inp "G"
    let np ← getNatF inp "np"
    let hq ← getNatF inp "hq"
    let hkv ← getNatF inp "hkv"
    let qLen ← getNatF inp "q_len"
    let bsz ← getNatF inp "bsz"
    let relBias ← getBoolF inp "rel_bias"
    let topK ← match getOptField inp "top_k" with
      | none => pure none
      | some j => pure (some (← j.getInt?))
    let fixedIds ← match getOptField inp "fixed_ids" with
      | none => pure none
      | some j => pure (some (← (← j.getArr?).toList.mapM Json.getNat?))
    let (ps, ls) ← parseLeafAndParentScores inp np g
    match Lux.Exec.UpperBound.dispatch fixes g np hq hkv qLen bsz relBias topK fixedIds ps ls with
    | .ok none => pure <| Json.mkObj [("ok", true), ("branch", "none"), ("ids", Json.arr #[])]
    | .ok (some .dense) => pure <| Json.mkObj [("ok", true), ("branch", "dense"), ("ids", Json.arr #[])]
    | .ok (some (.sparse ids)) => pure <| Json.mkObj [("ok", true), ("branch", "sparse"), ("ids", jsonNatList ids)]
    | .error e => pure <| Json.mkObj [("ok", false), ("error", errTag e)]
  | "causal_mask" =>
    let causal ← getBoolF inp "causal"
    let qpos ← getNatListF inp "qpos"
    let segsJ ← getArrF inp "segs"
    let segs ← segsJ.mapM fun sj => do
      let k ← parseSegKind (← getStrF sj "kind")
      let pos ← getNatListF sj "pos"
      pure (⟨k, pos⟩ : Lux.Exec.UpperBound.Seg)
    match Lux.Exec.UpperBound.causalMask fixes causal qpos segs with
    | .ok m => pure <| Json.mkObj [("ok", true), ("mask", Json.arr (m.map jsonBoolList).toArray)]
    | .error e => pure <| Json.mkObj [("ok", false), ("error", errTag e)]
  | _ => throw s!"V-V09-UB: unknown op {op}"

/-! ## 11. V-V09-TQ (`Lux.Exec.Quant`, `Lux.Exec.TurboQuant`) -/

def evalV09Tq (op : String) (inp : Json) : Except String Json := do
  match op with
  | "codec_meta" =>
    let fmt ← getStrF inp "fmt"
    let dim ← getIntF inp "dim"
    match Lux.Exec.Quant.codecFmt? fmt dim with
    | some f =>
      let (kp, kq, vp, sc) := Lux.Exec.Quant.bytesPerToken f dim.toNat
      pure <| Json.mkObj [
        ("ok", true),
        ("use_qjl", f.useQjl),
        ("k_mse_bits", f.kMseBits),
        ("v_mse_bits", f.vMseBits),
        ("bytes_per_token", Json.arr #[kp, kq, vp, sc])
      ]
    | none => pure <| Json.mkObj [("ok", false), ("error", "ValueError")]
  | "pack_tq4" =>
    let xs ← getNatListF inp "vals"
    let bs := Lux.Exec.Quant.packTq4 xs
    let un := Lux.Exec.Quant.unpackTq4 bs
    pure <| Json.mkObj [("packed", jsonU8List bs), ("unpacked", jsonNatList un)]
  | "pack_tq3" =>
    let ms ← getNatListF inp "mse"
    let ss ← getNatListF inp "qjl"
    let bs := Lux.Exec.Quant.packTq3 ms ss
    let (um, us) := Lux.Exec.Quant.unpackTq3 bs
    let deadClear := bs.all fun b => (b &&& 0x11) == 0
    pure <| Json.mkObj [
      ("packed", jsonU8List bs),
      ("unpacked_mse", jsonNatList um),
      ("unpacked_qjl", jsonNatList us),
      ("dead_bits_clear", deadClear)
    ]
  | "pack_tq2" =>
    let xs ← getNatListF inp "vals"
    let bs := Lux.Exec.Quant.packTq2 xs
    let un := Lux.Exec.Quant.unpackTq2 bs
    pure <| Json.mkObj [("packed", jsonU8List bs), ("unpacked", jsonNatList un)]
  | "pack_qjl" =>
    let xs ← getNatListF inp "bits"
    let bs := Lux.Exec.Quant.packQjl xs
    let un := Lux.Exec.Quant.unpackQjl bs
    let sg := Lux.Exec.TurboQuant.lutDequantQjl bs
    pure <| Json.mkObj [("packed", jsonU8List bs), ("unpacked", jsonNatList un), ("signs", jsonIntList sg)]
  | "bucketize" =>
    let th ← getIntListF inp "thresholds"
    let vs ← getIntListF inp "vals"
    let idx := vs.map (Lux.Exec.TurboQuant.bucketize th)
    pure <| Json.mkObj [("indices", jsonNatList idx)]
  | "tq_flush" =>
    let c ← getNatF inp "tile_size"
    let s ← getNatF inp "sink"
    let w ← getNatF inp "recent"
    let appends ← getNatListF inp "appends"
    let st := Lux.Exec.TurboQuant.tqRun c s w appends
    pure <| Json.mkObj [("total", st.total), ("sink", st.sink), ("tiles", st.tiles), ("tail", st.tail)]
  | "tile_causal" =>
    let causal ← getBoolF inp "causal"
    let qpos ← getNatListF inp "qpos"
    let tpos ← getNatListF inp "tile_pos"
    let needs := Lux.Exec.TurboQuant.tileNeedsCausal causal qpos tpos
    let mask := qpos.map fun q => tpos.map fun p => Lux.Exec.TurboQuant.tileVisible causal qpos tpos q p
    pure <| Json.mkObj [("needs_causal", needs), ("mask", Json.arr (mask.map jsonBoolList).toArray)]
  | "explicit_rs" =>
    let fmtStr ← getStrF inp "fmt"
    let dim ← getNatF inp "dim"
    let some f := Lux.Exec.Quant.codecFmt? fmtStr dim | throw s!"invalid fmt/dim {fmtStr}/{dim}"
    let th ← getIntListF inp "thresholds"
    let cb ← getIntListF inp "codebook"
    let zk ← getIntListF inp "z_k"
    let pr ← getIntListF inp "proj_r"
    let kIdx := zk.map (Lux.Exec.TurboQuant.bucketize th)
    let qjlBits := if f.useQjl then pr.map Lux.Exec.TurboQuant.qjlBit else kIdx.map fun _ => 0
    let cArr := cb.toArray
    let cFn : Nat → Int := fun i => cArr.getD i 0
    match f.kMseBits with
    | 4 =>
      let kp := Lux.Exec.Quant.packTq4 kIdx
      let dq := Lux.Exec.Quant.lutDequant4 cFn kp
      pure <| Json.mkObj [
        ("k_idx", jsonNatList kIdx), ("qjl_bits", jsonNatList qjlBits),
        ("k_packed", jsonU8List kp), ("k_qjl_packed", Json.arr #[]),
        ("dequant_mse", jsonIntList dq), ("dequant_qjl", Json.arr #[])
      ]
    | 3 =>
      let kp := Lux.Exec.Quant.packTq3 kIdx qjlBits
      let dqM := Lux.Exec.TurboQuant.lutDequant3Mse cFn kp
      let dqQ := Lux.Exec.TurboQuant.lutDequant3Qjl kp
      pure <| Json.mkObj [
        ("k_idx", jsonNatList kIdx), ("qjl_bits", jsonNatList qjlBits),
        ("k_packed", jsonU8List kp), ("k_qjl_packed", Json.arr #[]),
        ("dequant_mse", jsonIntList dqM), ("dequant_qjl", jsonIntList dqQ)
      ]
    | _ =>
      let kp := Lux.Exec.Quant.packTq2 kIdx
      let kq := Lux.Exec.Quant.packQjl qjlBits
      let dqM := Lux.Exec.TurboQuant.lutDequant2 cFn kp
      let dqQ := Lux.Exec.TurboQuant.lutDequantQjl kq
      pure <| Json.mkObj [
        ("k_idx", jsonNatList kIdx), ("qjl_bits", jsonNatList qjlBits),
        ("k_packed", jsonU8List kp), ("k_qjl_packed", jsonU8List kq),
        ("dequant_mse", jsonIntList dqM), ("dequant_qjl", jsonIntList dqQ)
      ]
  | _ => throw s!"V-V09-TQ: unknown op {op}"

/-! ## 12. V-V09-MTP (`Lux.Exec.Mtp`) -/

def mtpErrTag : Lux.Exec.Mtp.Err → String
  | .valueError => "valueError"
  | .zeroK => "zeroK"

def evalV09Mtp (fixes : Fixes) (op : String) (inp : Json) : Except String Json := do
  match op with
  | "trace" =>
    let cap ← getNatF inp "cap"
    let stepsJ ← getArrF inp "steps"
    let mut cur : Except Lux.Exec.Mtp.Err Lux.Exec.Mtp.MtpSt := .ok (Lux.Exec.Mtp.reset cap)
    for sj in stepsJ do
      match cur with
      | .error _ => pure ()
      | .ok st =>
        let sop ← getStrF sj "op"
        match sop with
        | "reset" => cur := .ok (Lux.Exec.Mtp.reset cap)
        | "ingest" =>
          let l ← getNatF sj "L"
          cur := Lux.Exec.Mtp.ingest st l
        | "propose" =>
          let k ← getNatF sj "k"
          let commit ← getBoolF sj "commit"
          cur := Lux.Exec.Mtp.propose fixes st k commit
        | _ => throw s!"V-V09-MTP: unknown step op {sop}"
    match cur with
    | .ok st => pure <| Json.mkObj [("ok", true), ("kv_len", st.kvLen), ("valid", jsonBoolList st.valid)]
    | .error e => pure <| Json.mkObj [("ok", false), ("error", mtpErrTag e)]
  | "visible" =>
    let cap ← getNatF inp "cap"
    let kvLen ← getNatF inp "kv_len"
    let l ← getNatF inp "L"
    let i ← getNatF inp "i"
    let st : Lux.Exec.Mtp.MtpSt := ⟨cap, kvLen, (List.range cap).map fun c => decide (c < kvLen)⟩
    let vis := (List.range cap).map fun c => Lux.Exec.Mtp.ingestVisible st l i c
    pure <| Json.mkObj [("ingest_visible", jsonBoolList vis)]
  | _ => throw s!"V-V09-MTP: unknown op {op}"

/-! ## 13. V-V09-GQA (`Lux.Exec.Gqa` + `_gqa_folded_attention` reference) -/

def evalV09Gqa (op : String) (inp : Json) : Except String Json := do
  match op with
  | "fold_unfold" =>
    let g ← getNatF inp "G"
    let l ← getNatF inp "L"
    let h ← getNatF inp "h"
    let i ← getNatF inp "i"
    let (kv, r) := Lux.Exec.Gqa.fold g l h i
    let (h', i') := Lux.Exec.Gqa.unfold g l kv r
    pure <| Json.mkObj [("kv", kv), ("r", r), ("roundtrip_h", h'), ("roundtrip_i", i')]
  | "verify_visible" =>
    let biasOk ← getBoolListF inp "bias_ok"
    let slot ← getNatListF inp "slot"
    let l ← getNatF inp "L"
    let bArr := biasOk.toArray
    let sArr := slot.toArray
    let mask := (List.range l).map fun i =>
      (List.range biasOk.length).map fun c =>
        Lux.Exec.Gqa.verifyVisible (fun c => bArr.getD c false) (fun i => sArr.getD i 0) l i c
    pure <| Json.mkObj [("mask", Json.arr (mask.map jsonBoolList).toArray)]
  | "gqa_attn" =>
    let hKv ← getNatF inp "h_kv"
    let grp ← getNatF inp "group"
    let seqLen ← getNatF inp "seq_len"
    let dH ← getNatF inp "d_h"
    let kvLen ← getNatF inp "kv_len"
    let qU ← getU32ListF inp "q"
    let kU ← getU32ListF inp "k"
    let vU ← getU32ListF inp "v"
    let biasOk ← getBoolListF inp "bias_ok"
    let slotIdx ← getNatListF inp "slot_idx"
    let qArr := (qU.map f32BitsToFloat).toArray
    let kArr := (kU.map f32BitsToFloat).toArray
    let vArr := (vU.map f32BitsToFloat).toArray
    let bArr := biasOk.toArray
    let sArr := slotIdx.toArray
    let hQ := hKv * grp
    let invSqrtD := 1.0 / Float.sqrt (Float.ofNat dH)
    let outFloats := (List.range hQ).flatMap fun h =>
      let kv := h / grp
      (List.range seqLen).flatMap fun i =>
        let scores := (List.range kvLen).map fun c =>
          let dot := (List.range dH).foldl (fun acc d =>
            let qv := qArr.getD ((h * seqLen + i) * dH + d) 0.0
            let kvVal := kArr.getD ((kv * kvLen + c) * dH + d) 0.0
            acc + qv * kvVal) 0.0
          let vis := Lux.Exec.Gqa.verifyVisible (fun x => bArr.getD x false) (fun x => sArr.getD x 0) seqLen i c
          dot * invSqrtD + (if vis then 0.0 else -1.0e9)
        let mx := scores.foldl (fun a b => if a < b then b else a) (-1.0e300)
        let exps := scores.map fun sc => Float.exp (sc - mx)
        let sm := exps.foldl (· + ·) 0.0
        let probs := exps.map (· / sm)
        (List.range dH).map fun d =>
          (List.range kvLen).foldl (fun acc c =>
            acc + probs.getD c 0.0 * vArr.getD ((kv * kvLen + c) * dH + d) 0.0) 0.0
    pure <| Json.mkObj [
      ("provenance", "libm"),
      ("out", jsonU32List (outFloats.map floatToF32Bits))
    ]
  | _ => throw s!"V-V09-GQA: unknown op {op}"

/-! ## Unified Family Dispatch & Mechanical Divergence Computation -/

def familyOfOracleName? (s : String) : Option Family :=
  match s.toLower with
  | "desc" | "v-desc" => some .desc
  | "sched" | "v-sched" => some .sched
  | "spec" | "v-spec" => some .spec
  | "f16" | "v-f16" => some .f16
  | "k8v4" | "v-k8v4" => some .k8v4
  | "engram" | "v-engram" => some .engram
  | "wf" | "v-wf" => some .wf
  | "dq" | "v-dq" => some .dq
  | "v09_sg" | "v-v09-sg" => some .v09Sg
  | "v09_ub" | "v-v09-ub" => some .v09Ub
  | "v09_tq" | "v-v09-tq" => some .v09Tq
  | "v09_mtp" | "v-v09-mtp" => some .v09Mtp
  | "v09_gqa" | "v-v09-gqa" => some .v09Gqa
  | _ => Family.ofTag? s

def evalWithFixes (fam : Family) (op : String) (fixes : Fixes) (inp : Json) : Except String Json :=
  match fam with
  | .desc => evalDesc op inp
  | .sched => evalSched op inp
  | .spec => evalSpec op inp
  | .f16 => evalF16 op inp
  | .k8v4 => evalK8V4 op inp
  | .engram => evalEngram fixes op inp
  | .wf => evalWf op inp
  | .dq => evalDq op inp
  | .v09Sg => evalV09Sg fixes op inp
  | .v09Ub => evalV09Ub fixes op inp
  | .v09Tq => evalV09Tq op inp
  | .v09Mtp => evalV09Mtp fixes op inp
  | .v09Gqa => evalV09Gqa op inp
  | _ => throw s!"family {fam.tag} is not a discrete exec family"

/-- Divergences belonging to `fam` (from `Lux.Contract.Divergence.info`). -/
def familyDivs (fam : Family) : List DivId :=
  DivId.all.filter fun d => (Divergence.info d).families.contains fam

/-- Mechanically compute the `divergence` tag list by evaluating `onlyPython d` for every
`d ∈ familyDivs fam` and keeping those whose output differs from `outFixed`. -/
def computeDivergences (fam : Family) (op : String) (inp : Json) (outFixed : Json) : List String :=
  (familyDivs fam).filterMap fun d =>
    match evalWithFixes fam op (onlyPython d) inp with
    | .ok outD => if outD.compress != outFixed.compress then some d.tag else none
    | .error _ => none

/-- Build one canonical vector case JSON object with `out_fixed`, `out_python`, and mechanical
`divergence` tags. -/
def buildCase (fam : Family) (cid op : String) (edge? : Option String) (inp : Json) :
    Except String Json := do
  let outFixed ← evalWithFixes fam op fixed inp
  let outPython ← evalWithFixes fam op python inp
  let divs := computeDivergences fam op inp outFixed
  let base : List (String × Json) := [
    ("id", Json.str cid),
    ("op", Json.str op)
  ] ++ (match edge? with | some e => [("edge", Json.str e)] | none => []) ++ [
    ("input", inp),
    ("out_fixed", outFixed),
    ("out_python", outPython),
    ("divergence", Json.arr (divs.map Json.str).toArray)
  ]
  pure (Json.mkObj base)

/-- Handle one JSONL request line for `lux-oracle`. -/
def handleOracleLine (line : String) : String :=
  let resp : Json :=
    match Json.parse line with
    | .error e => Json.mkObj [("ok", false), ("error", s!"json parse error: {e}")]
    | .ok req =>
      let idField : List (String × Json) := match getOptField req "id" with
        | some v => [("id", v)]
        | none => []
      match do
        let famStr ← getStrF req "family"
        let some fam := familyOfOracleName? famStr | throw s!"unknown family: {famStr}"
        let op ← getStrF req "op"
        let inp ← getField req "input"
        let mode := match getOptField req "mode" with
          | some (.str m) => m
          | _ => "fixed"
        if mode == "both" then
          let outF ← evalWithFixes fam op fixed inp
          let outP ← evalWithFixes fam op python inp
          let divs := computeDivergences fam op inp outF
          pure <| Json.mkObj (idField ++ [
            ("ok", Json.bool true), ("family", Json.str fam.tag), ("op", Json.str op),
            ("out_fixed", outF), ("out_python", outP),
            ("divergence", Json.arr (divs.map Json.str).toArray)
          ])
        else if mode == "python" then
          let outP ← evalWithFixes fam op python inp
          pure <| Json.mkObj (idField ++ [("ok", Json.bool true), ("family", Json.str fam.tag), ("op", Json.str op), ("out", outP)])
        else if mode == "fixed" then
          let outF ← evalWithFixes fam op fixed inp
          pure <| Json.mkObj (idField ++ [("ok", Json.bool true), ("family", Json.str fam.tag), ("op", Json.str op), ("out", outF)])
        else
          throw s!"unknown mode: {mode}"
      with
      | .ok j => j
      | .error e => Json.mkObj (idField ++ [("ok", Json.bool false), ("error", Json.str e)])
  resp.compress

end Lux.Contract.Eval

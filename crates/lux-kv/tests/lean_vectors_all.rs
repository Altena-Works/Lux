//! Comprehensive Lean Contract Vector Conformance Suite (`D:/works/lux-formal/vectors/`).
//!
//! Verifies ZERO mismatches against `out_fixed` across all 11 contract vector families:
//! 1. `V-DESC`    (`v_desc.json`)    - 64-bit PageDesc pack/unpack
//! 2. `V-SCHED`   (`v_sched.json`)   - Sched A/B/C3, LoopedLayerSchedule, zone partition
//! 3. `V-SPEC`    (`v_spec.json`)    - Greedy verify & Prompt-Lookup Decoding (PLD)
//! 4. `V-V09-SG`  (`v_v09_sg.json`)  - PhotonSemigroup routing, dispatch, causal mask, flush, slots
//! 5. `V-V09-UB`  (`v_v09_ub.json`)  - UpperBound routing, dispatch, parent groups, causal mask
//! 6. `V-V09-TQ`  (`v_v09_tq.json`)  - TurboQuant meta, bit-packing, flush, tile causal, explicit R/S
//! 7. `V-V09-MTP` (`v_v09_mtp.json`) - MTP speculative state machine & ingest visibility
//! 8. `V-V09-GQA` (`v_v09_gqa.json`) - GQA folded attention, fold/unfold, verify visibility
//! 9. `V-WF`      (`v_wf.json`)      - Greedy & smooth water-filling allocation
//! 10. `V-DQ`     (`v_dq.json`)      - Dispersed-Quota NMS + multi-layer expansion
//! 11. `V-ENGRAM` (`v_engram.json`)  - Byte-Engram hash, rolling, winnow, tokens, seal, canonical scoring
//!
//! Zero external crates (pure stdlib minimal JSON parser).

use std::collections::BTreeMap;
use std::path::Path;

use lux_kv::photon_semigroup::{PhotonSemigroupConfig, PhotonSemigroupPagedKVCache};
use lux_kv::semigroup_v08::SemigroupCompactor;
use lux_kv::turboquant_cache::TurboQuantLayerCache;
use lux_kv::upper_bound::{UpperBoundConfig, UpperBoundPagedKVCache};

use lux_math::engram_score::{
    extract_code_identifiers, is_code_stopword, lower_ascii_bytes, query_sealed_postings_canonical,
};
use lux_math::gqa_folded::gqa_folded_attention_f32;
use lux_math::turboquant::TurboQuantCodec;
use lux_math::water_filling::{
    select_dispersed_quota_blocks, solve_water_filling_continuous, DispersedQuotaConfig,
};

use lux_verified_core::descriptor::{pack_checked, unpack_tuple};
use lux_verified_core::engram_core::{
    fp40, is_ascii_digit, is_ascii_word, pack_entry_fp, poly_hash_utf8, rolling_hashes_utf8,
    seal_postings, unpack_entry, winnow, word_token_spans,
};
use lux_verified_core::quant_pack::{
    bucketize, lut_dequant2, lut_dequant3_mse, lut_dequant3_qjl, lut_dequant4, lut_dequant_qjl,
    pack_qjl, pack_tq2, pack_tq3, pack_tq4, qjl_bit, qjl_sign, tq_bytes_per_token, tq_codec_fmt,
    tq_k_mse_bits, tq_run, tq_tile_needs_causal, tq_tile_visible, tq_use_qjl, tq_v_mse_bits,
    unpack_qjl, unpack_tq2, unpack_tq3, unpack_tq4, TqFmt,
};
use lux_verified_core::schedule::{
    execution_order, logical_layer_count, physical_to_logical_map, sched_of_config,
    zone_partition, LoopedLayerSchedule,
};
use lux_verified_core::state_machine::{
    argmax_first, causal_mask, dispersed_quota, engram_block_windows, fixes_fixed, gqa_fold,
    gqa_unfold, gqa_verify_visible, greedy_water_filling, mtp_ingest, mtp_ingest_visible,
    mtp_propose, mtp_reset, parent_groups, pld_config_from_args, prompt_lookup_propose,
    ps_bg_mass, ps_dispatch, ps_flush_append, ps_flush_init, ps_route, ps_slots_per_block,
    ps_validate, ub_dispatch, ub_route, verify_greedy, AttnShape, BgMode, DqCfg, MtpErr, PsBranch,
    PsCfg, RouteErr, Seg, SegKind, UbPages,
};

// ---------------------------------------------------------------------------
// Minimal zero-dependency RFC 8259 JSON parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum JsonVal {
    Null,
    Bool(bool),
    Int(i64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_obj(&self) -> &BTreeMap<String, JsonVal> {
        match self {
            Self::Obj(m) => m,
            other => panic!("expected JSON object, got {other:?}"),
        }
    }

    fn as_arr(&self) -> &[JsonVal] {
        match self {
            Self::Arr(v) => v,
            other => panic!("expected JSON array, got {other:?}"),
        }
    }

    fn as_str(&self) -> &str {
        match self {
            Self::Str(s) => s,
            other => panic!("expected JSON string, got {other:?}"),
        }
    }

    fn as_i64(&self) -> i64 {
        match self {
            Self::Int(n) => *n,
            Self::Str(s) => s.parse::<i64>().expect("i64 string"),
            other => panic!("expected JSON int, got {other:?}"),
        }
    }

    fn as_u64(&self) -> u64 {
        match self {
            Self::Int(n) => *n as u64,
            Self::Str(s) => s.parse::<u64>().expect("u64 string"),
            other => panic!("expected JSON u64, got {other:?}"),
        }
    }

    fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            other => panic!("expected JSON bool, got {other:?}"),
        }
    }

    fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    fn get(&self, key: &str) -> &JsonVal {
        self.as_obj()
            .get(key)
            .unwrap_or_else(|| panic!("missing JSON key {key:?}"))
    }

    fn get_opt(&self, key: &str) -> Option<&JsonVal> {
        self.as_obj().get(key)
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, ch: u8) {
        self.skip_ws();
        assert_eq!(self.bytes.get(self.pos).copied(), Some(ch));
        self.pos += 1;
    }

    fn parse_val(&mut self) -> JsonVal {
        match self.peek().expect("unexpected EOF") {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => JsonVal::Str(self.parse_str()),
            b't' => {
                self.pos += 4;
                JsonVal::Bool(true)
            }
            b'f' => {
                self.pos += 5;
                JsonVal::Bool(false)
            }
            b'n' => {
                self.pos += 4;
                JsonVal::Null
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            other => panic!("unexpected byte {} at {}", other as char, self.pos),
        }
    }

    fn parse_str(&mut self) -> String {
        self.expect(b'"');
        let mut s = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return s,
                b'\\' => {
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b'/' => s.push('/'),
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'u' => {
                            let hex =
                                std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).unwrap();
                            let code = u32::from_str_radix(hex, 16).unwrap();
                            self.pos += 4;
                            s.push(char::from_u32(code).unwrap());
                        }
                        other => panic!("unsupported escape \\{}", other as char),
                    }
                }
                _ => s.push(b as char),
            }
        }
        panic!("unterminated string");
    }

    fn parse_num(&mut self) -> JsonVal {
        self.skip_ws();
        let start = self.pos;
        if self.bytes[self.pos] == b'-' {
            self.pos += 1;
        }
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
        {
            self.pos += 1;
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
        if let Ok(n) = slice.parse::<i64>() {
            JsonVal::Int(n)
        } else {
            JsonVal::Str(slice.to_string())
        }
    }

    fn parse_arr(&mut self) -> JsonVal {
        self.expect(b'[');
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return JsonVal::Arr(arr);
        }
        loop {
            arr.push(self.parse_val());
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return JsonVal::Arr(arr);
                }
                other => panic!("expected ',' or ']', got {other:?}"),
            }
        }
    }

    fn parse_obj(&mut self) -> JsonVal {
        self.expect(b'{');
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return JsonVal::Obj(map);
        }
        loop {
            let k = self.parse_str();
            self.expect(b':');
            let v = self.parse_val();
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return JsonVal::Obj(map);
                }
                other => panic!("expected ',' or '}}', got {other:?}"),
            }
        }
    }
}

fn load_cases(filename: &str) -> Option<Vec<JsonVal>> {
    let path = Path::new("D:/works/lux-formal/vectors").join(filename);
    if !path.exists() {
        return None;
    }
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let root = JsonParser::new(&raw).parse_val();
    Some(root.get("cases").as_arr().to_vec())
}

fn parse_i64_vec(v: &JsonVal) -> Vec<i64> {
    v.as_arr().iter().map(JsonVal::as_i64).collect()
}

fn parse_u64_vec(v: &JsonVal) -> Vec<u64> {
    v.as_arr().iter().map(JsonVal::as_u64).collect()
}

fn parse_usize_vec(v: &JsonVal) -> Vec<usize> {
    v.as_arr().iter().map(|e| e.as_u64() as usize).collect()
}

fn parse_u8_vec(v: &JsonVal) -> Vec<u8> {
    v.as_arr().iter().map(|e| e.as_u64() as u8).collect()
}

fn parse_bool_vec(v: &JsonVal) -> Vec<bool> {
    v.as_arr().iter().map(JsonVal::as_bool).collect()
}

fn parse_bool_mat(v: &JsonVal) -> Vec<Vec<bool>> {
    v.as_arr().iter().map(parse_bool_vec).collect()
}

fn parse_rat(v: &JsonVal) -> (i64, i64) {
    let a = v.as_arr();
    (a[0].as_i64(), a[1].as_i64())
}

fn parse_hex_f32(s: &str) -> f32 {
    let hex = s.strip_prefix("0x").expect("0x prefix");
    f32::from_bits(u32::from_str_radix(hex, 16).expect("u32 hex"))
}

fn parse_hex_f64(s: &str) -> f64 {
    let hex = s.strip_prefix("0x").expect("0x prefix");
    f64::from_bits(u64::from_str_radix(hex, 16).expect("u64 hex"))
}

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn lcm_i128(a: i128, b: i128) -> i128 {
    (a / gcd_i128(a, b)) * b
}

fn route_err_tag(e: RouteErr) -> &'static str {
    match e {
        RouteErr::ParentBeam => "parentBeam",
        RouteErr::TopKInvalid => "topKInvalid",
        RouteErr::ValueError => "valueError",
        RouteErr::RuntimeError => "runtimeError",
        RouteErr::IndexError => "indexError",
        RouteErr::NonMonotonic => "nonMonotonic",
        RouteErr::Overflow => "overflow",
    }
}

fn parse_bg_mode(s: &str) -> BgMode {
    match s {
        "none" => BgMode::None,
        "jensen" => BgMode::Jensen,
        "cumulant" => BgMode::Cumulant,
        other => panic!("unknown bg mode {other:?}"),
    }
}

fn expand_leaf_scores(inp: &JsonVal, n: usize) -> Vec<i64> {
    if let Some(ls) = inp.get_opt("leaf_scores") {
        parse_i64_vec(ls)
    } else {
        let mut v = vec![0i64; n];
        let hi = inp.get("hot_idx").as_u64() as usize;
        let hv = inp.get("hot_val").as_i64();
        if hi < n {
            v[hi] = hv;
        }
        v
    }
}

fn build_parent_scores_max(leaf_scores: &[i64], g: usize) -> Vec<i64> {
    if g == 0 || leaf_scores.is_empty() {
        return Vec::new();
    }
    let groups = parent_groups(leaf_scores.len(), g).unwrap();
    groups
        .into_iter()
        .map(|(s, e)| leaf_scores[s..e].iter().copied().fold(i64::MIN, i64::max))
        .collect()
}

// ---------------------------------------------------------------------------
// 1. V-DESC (508 cases)
// ---------------------------------------------------------------------------

#[test]
fn conform_v_desc_all_lean_vectors() {
    let Some(cases) = load_cases("v_desc.json") else {
        return;
    };
    assert_eq!(cases.len(), 508);
    for c in &cases {
        let id = c.get("id").as_str();
        let inp = c.get("input");
        let exp = c.get("out_fixed");
        match c.get("op").as_str() {
            "pack" => {
                let phys_i = inp.get("phys").as_i64();
                let tier_i = inp.get("tier").as_i64();
                let slots_i = inp.get("slot_count").as_i64();
                let flags_i = inp.get("flags").as_i64();
                let res = if phys_i < 0 || tier_i < 0 || slots_i < 0 || flags_i < 0 {
                    None
                } else {
                    pack_checked(
                        phys_i as u64,
                        tier_i as u64,
                        slots_i as u64,
                        flags_i as u64,
                    )
                };
                if exp.get("ok").as_bool() {
                    let got = res.unwrap_or_else(|| panic!("V-DESC {id} expected ok"));
                    assert_eq!(got, exp.get("packed").as_u64(), "V-DESC {id}");
                    assert_eq!(
                        format!("0x{got:016x}"),
                        exp.get("hex").as_str(),
                        "V-DESC {id} hex"
                    );
                } else {
                    assert!(res.is_none(), "V-DESC {id} expected error, got {res:?}");
                }
            }
            "unpack" => {
                let packed = inp.get("packed").as_u64();
                let (phys, tier, slots, flags) = unpack_tuple(packed);
                assert_eq!(phys, exp.get("phys").as_u64(), "V-DESC {id} phys");
                assert_eq!(u64::from(tier), exp.get("tier").as_u64(), "V-DESC {id} tier");
                assert_eq!(
                    u64::from(slots),
                    exp.get("slot_count").as_u64(),
                    "V-DESC {id} slots"
                );
                assert_eq!(
                    u64::from(flags),
                    exp.get("flags").as_u64(),
                    "V-DESC {id} flags"
                );
            }
            other => panic!("unexpected V-DESC op {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 2. V-SCHED (511 cases)
// ---------------------------------------------------------------------------

#[test]
fn conform_v_sched_all_lean_vectors() {
    let Some(cases) = load_cases("v_sched.json") else {
        return;
    };
    assert_eq!(cases.len(), 511);
    for c in &cases {
        let id = c.get("id").as_str();
        let inp = c.get("input");
        let exp = c.get("out_fixed");
        match c.get("op").as_str() {
            "select_sched" => {
                let explicit: Option<Vec<(u64, u64)>> = if inp.get("explicit").is_null() {
                    None
                } else {
                    Some(
                        inp.get("explicit")
                            .as_arr()
                            .iter()
                            .map(|pair| {
                                let a = pair.as_arr();
                                (a[0].as_u64(), a[1].as_u64())
                            })
                            .collect(),
                    )
                };
                let kv_layers = parse_u64_vec(inp.get("kv_layers"));
                let num_layers = inp.get("num_layers").as_u64();
                let cfg = sched_of_config(inp.get("cfg").as_str().as_bytes());
                let got = SemigroupCompactor::select_schedule_groups(
                    explicit.as_deref(),
                    inp.get("use_c3").as_bool(),
                    inp.get("use_b").as_bool(),
                    inp.get("use_a").as_bool(),
                    cfg,
                    num_layers,
                    &kv_layers,
                )
                .unwrap();
                let want: Vec<(u64, u64)> = exp
                    .get("groups")
                    .as_arr()
                    .iter()
                    .map(|p| {
                        let a = p.as_arr();
                        (a[0].as_u64(), a[1].as_u64())
                    })
                    .collect();
                assert_eq!(got, want, "V-SCHED {id} select_sched");
            }
            "loop_schedule" => {
                let s = LoopedLayerSchedule {
                    physical_layers: inp.get("physical_layers").as_u64(),
                    core_start: inp.get("core_start").as_u64(),
                    core_end: inp.get("core_end").as_u64(),
                    num_passes: inp.get("num_passes").as_u64(),
                };
                assert_eq!(
                    logical_layer_count(s).unwrap(),
                    exp.get("logical_layer_count").as_u64(),
                    "V-SCHED {id} logical_layer_count"
                );
                assert_eq!(
                    execution_order(s).unwrap(),
                    parse_u64_vec(exp.get("execution_order")),
                    "V-SCHED {id} execution_order"
                );
                let want_map: Vec<Vec<u64>> = exp
                    .get("phys_to_log")
                    .as_arr()
                    .iter()
                    .map(parse_u64_vec)
                    .collect();
                assert_eq!(
                    physical_to_logical_map(s).unwrap(),
                    want_map,
                    "V-SCHED {id} phys_to_log"
                );
            }
            "zone_partition" => {
                let kv = parse_u64_vec(inp.get("kv_layers"));
                let (e, rc, ret) = zone_partition(&kv);
                assert_eq!(e, parse_u64_vec(exp.get("early")), "V-SCHED {id} early");
                assert_eq!(
                    rc,
                    parse_u64_vec(exp.get("reasoning_core")),
                    "V-SCHED {id} reasoning_core"
                );
                assert_eq!(
                    ret,
                    parse_u64_vec(exp.get("retrieval")),
                    "V-SCHED {id} retrieval"
                );
            }
            other => panic!("unexpected V-SCHED op {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 3. V-SPEC (506 cases)
// ---------------------------------------------------------------------------

#[test]
fn conform_v_spec_all_lean_vectors() {
    let Some(cases) = load_cases("v_spec.json") else {
        return;
    };
    assert_eq!(cases.len(), 506);
    for c in &cases {
        let id = c.get("id").as_str();
        let inp = c.get("input");
        let exp = c.get("out_fixed");
        match c.get("op").as_str() {
            "verify_greedy" => {
                let draft: Vec<u32> = inp
                    .get("draft")
                    .as_arr()
                    .iter()
                    .map(|e| e.as_u64() as u32)
                    .collect();
                let preds: Vec<u32> = inp
                    .get("logits")
                    .as_arr()
                    .iter()
                    .map(|row| argmax_first(&parse_i64_vec(row)) as u32)
                    .collect();
                let (emitted, accepted) = verify_greedy(&draft, &preds).unwrap();
                let want_emitted: Vec<u32> = exp
                    .get("emitted")
                    .as_arr()
                    .iter()
                    .map(|e| e.as_u64() as u32)
                    .collect();
                assert_eq!(
                    accepted,
                    exp.get("accepted").as_u64() as usize,
                    "V-SPEC {id} accepted"
                );
                assert_eq!(emitted, want_emitted, "V-SPEC {id} emitted");
            }
            "pld_propose" => {
                let corpus: Vec<u32> = inp
                    .get("corpus")
                    .as_arr()
                    .iter()
                    .map(|e| e.as_u64() as u32)
                    .collect();
                let recent: Vec<u32> = inp
                    .get("recent")
                    .as_arr()
                    .iter()
                    .map(|e| e.as_u64() as u32)
                    .collect();
                let cfg = pld_config_from_args(
                    inp.get("max_ngram").as_i64(),
                    inp.get("min_ngram").as_i64(),
                    inp.get("draft_k").as_i64(),
                )
                .unwrap();
                let k_override = if inp.get("k").is_null() {
                    None
                } else {
                    Some(inp.get("k").as_i64())
                };
                let (draft, matched) = prompt_lookup_propose(cfg, &corpus, &recent, k_override);
                let want_draft: Vec<u32> = exp
                    .get("draft")
                    .as_arr()
                    .iter()
                    .map(|e| e.as_u64() as u32)
                    .collect();
                assert_eq!(draft, want_draft, "V-SPEC {id} draft");
                assert_eq!(
                    matched,
                    exp.get("matched_ngram").as_u64() as usize,
                    "V-SPEC {id} matched_ngram"
                );
            }
            other => panic!("unexpected V-SPEC op {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 4. V-V09-SG (513 cases)
// ---------------------------------------------------------------------------

#[test]
fn conform_v_v09_sg_all_lean_vectors() {
    let Some(cases) = load_cases("v_v09_sg.json") else {
        return;
    };
    assert_eq!(cases.len(), 513);
    let fx = fixes_fixed();
    for c in &cases {
        let id = c.get("id").as_str();
        let inp = c.get("input");
        let exp = c.get("out_fixed");
        match c.get("op").as_str() {
            "route" => {
                let g = inp.get("G").as_u64() as usize;
                let nb = inp.get("nb").as_u64() as usize;
                let cfg = PsCfg {
                    g,
                    beam: inp.get("beam").as_u64() as usize,
                    hier_min: inp.get("hier_min").as_u64() as usize,
                    use_hier: inp.get("use_hier").as_bool(),
                    drop_raw: false,
                    bg: BgMode::Cumulant,
                };
                let leaf_scores = expand_leaf_scores(inp, nb);
                let parent_scores = build_parent_scores_max(&leaf_scores, g);
                let res = ps_route(
                    fx,
                    cfg,
                    inp.get("force_flat").as_bool(),
                    nb,
                    inp.get("top_k").as_i64(),
                    &parent_scores,
                    &leaf_scores,
                );
                if exp.get("ok").as_bool() {
                    let got = match res {
                        Ok(v) => v,
                        Err(e) => panic!("V-V09-SG {id} unexpected err {}", route_err_tag(e)),
                    };
                    assert_eq!(got, parse_usize_vec(exp.get("ids")), "V-V09-SG {id} route");
                } else {
                    match res {
                        Ok(v) => panic!("V-V09-SG {id} expected error, got {v:?}"),
                        Err(err) => {
                            assert_eq!(route_err_tag(err), exp.get("error").as_str(), "V-V09-SG {id}")
                        }
                    }
                }
            }
            "parent_groups" => {
                let g = inp.get("G").as_u64() as usize;
                let n = inp.get("n").as_u64() as usize;
                let groups = parent_groups(n, g).unwrap();
                let want: Vec<(usize, usize)> = exp
                    .get("groups")
                    .as_arr()
                    .iter()
                    .map(|p| {
                        let a = p.as_arr();
                        (a[0].as_u64() as usize, a[1].as_u64() as usize)
                    })
                    .collect();
                assert_eq!(
                    groups.len(),
                    exp.get("num_parents").as_u64() as usize,
                    "V-V09-SG {id}"
                );
                assert_eq!(groups, want, "V-V09-SG {id} parent_groups");
            }
            "dispatch" => {
                let g = inp.get("G").as_u64() as usize;
                let nb = inp.get("nb").as_u64() as usize;
                let cfg = PsCfg {
                    g,
                    beam: inp.get("beam").as_u64() as usize,
                    hier_min: inp.get("hier_min").as_u64() as usize,
                    use_hier: inp.get("use_hier").as_bool(),
                    drop_raw: inp.get("drop_raw").as_bool(),
                    bg: parse_bg_mode(inp.get("bg").as_str()),
                };
                let shape = AttnShape {
                    bsz: inp.get("bsz").as_u64() as usize,
                    hq: inp.get("hq").as_u64(),
                    hkv: inp.get("hkv").as_u64(),
                    q_len: inp.get("q_len").as_u64() as usize,
                    rel_bias: inp.get("rel_bias").as_bool(),
                };
                let top_k = if inp.get("top_k").is_null() {
                    None
                } else {
                    Some(inp.get("top_k").as_i64())
                };
                let leaf_scores = expand_leaf_scores(inp, nb);
                let parent_scores = build_parent_scores_max(&leaf_scores, g);
                let res = ps_dispatch(fx, cfg, nb, shape, top_k, &parent_scores, &leaf_scores);
                if exp.get("ok").as_bool() {
                    let br = match res {
                        Ok(v) => v,
                        Err(e) => panic!("V-V09-SG {id} unexpected err {}", route_err_tag(e)),
                    };
                    let want_br = exp.get("branch").as_str();
                    let want_ids = parse_usize_vec(exp.get("ids"));
                    match br {
                        None => assert_eq!(want_br, "empty", "V-V09-SG {id}"),
                        Some(PsBranch::PureMerged) => {
                            assert_eq!(want_br, "pureMerged", "V-V09-SG {id}");
                            assert!(want_ids.is_empty());
                        }
                        Some(PsBranch::Dense) => {
                            assert_eq!(want_br, "dense", "V-V09-SG {id}");
                            assert!(want_ids.is_empty());
                        }
                        Some(PsBranch::Sparse(ids)) => {
                            assert_eq!(want_br, "sparse", "V-V09-SG {id}");
                            assert_eq!(ids, want_ids, "V-V09-SG {id} sparse ids");
                        }
                    }
                } else {
                    match res {
                        Ok(_) => panic!("V-V09-SG {id} expected error"),
                        Err(err) => {
                            assert_eq!(route_err_tag(err), exp.get("error").as_str(), "V-V09-SG {id}")
                        }
                    }
                }
            }
            "causal_mask" => {
                let causal = inp.get("causal").as_bool();
                let qpos = parse_u64_vec(inp.get("qpos"));
                let sink_pos = parse_u64_vec(inp.get("sink_pos"));
                let tail_pos = parse_u64_vec(inp.get("tail_pos"));
                let chunks: Vec<Vec<Vec<u64>>> = inp
                    .get("chunks")
                    .as_arr()
                    .iter()
                    .map(|ch| ch.as_arr().iter().map(parse_u64_vec).collect())
                    .collect();
                let flat_blocks: Vec<Vec<u64>> = chunks.iter().flatten().cloned().collect();
                let branch = inp.get("branch").as_str();
                let bg = parse_bg_mode(inp.get("bg").as_str());
                let sel = parse_usize_vec(inp.get("sel"));

                let mut segs: Vec<Seg> = Vec::new();
                if !sink_pos.is_empty() {
                    segs.push(Seg {
                        kind: SegKind::Tok,
                        pos: sink_pos,
                    });
                }
                match branch {
                    "pureMerged" => {
                        for bp in &flat_blocks {
                            segs.push(Seg {
                                kind: SegKind::Summ,
                                pos: bp.clone(),
                            });
                        }
                    }
                    "sparse" => {
                        let mut sel_pos = Vec::new();
                        for &b in &sel {
                            if b < flat_blocks.len() {
                                sel_pos.extend_from_slice(&flat_blocks[b]);
                            }
                        }
                        if !sel_pos.is_empty() {
                            segs.push(Seg {
                                kind: SegKind::Tok,
                                pos: sel_pos,
                            });
                        }
                        if bg != BgMode::None {
                            for (b, bp) in flat_blocks.iter().enumerate() {
                                if !sel.contains(&b) {
                                    segs.push(Seg {
                                        kind: SegKind::Summ,
                                        pos: bp.clone(),
                                    });
                                }
                            }
                        }
                    }
                    "dense" => {
                        for ch in &chunks {
                            let flat: Vec<u64> = ch.iter().flatten().copied().collect();
                            if !flat.is_empty() {
                                segs.push(Seg {
                                    kind: SegKind::Tile,
                                    pos: flat,
                                });
                            }
                        }
                    }
                    other => panic!("unexpected branch {other:?}"),
                }
                if !tail_pos.is_empty() {
                    segs.push(Seg {
                        kind: SegKind::Tok,
                        pos: tail_pos,
                    });
                }

                let res = causal_mask(fx, causal, &qpos, &segs);
                if exp.get("ok").as_bool() {
                    let got = match res {
                        Ok(v) => v,
                        Err(e) => panic!("V-V09-SG {id} unexpected err {}", route_err_tag(e)),
                    };
                    assert_eq!(got, parse_bool_mat(exp.get("mask")), "V-V09-SG {id} causal_mask");
                } else {
                    match res {
                        Ok(_) => panic!("V-V09-SG {id} expected error"),
                        Err(err) => {
                            assert_eq!(route_err_tag(err), exp.get("error").as_str(), "V-V09-SG {id}")
                        }
                    }
                }
            }
            "flush_counts" => {
                let bs = inp.get("block_size").as_u64();
                let sk = inp.get("sink_tokens").as_u64();
                let rw = inp.get("recent_window").as_u64();
                let appends = parse_u64_vec(inp.get("appends"));
                let mut st = ps_flush_init();
                let mut cache = if bs > 0 && appends.iter().sum::<u64>() <= 512 {
                    let cfg = PhotonSemigroupConfig {
                        block_size: bs as usize,
                        parent_group: 2,
                        sink_tokens: sk as usize,
                        recent_window: rw as usize,
                        use_hierarchical_routing: false,
                        ..Default::default()
                    };
                    Some(PhotonSemigroupPagedKVCache::new(cfg).unwrap())
                } else {
                    None
                };
                let mut cur_p = 0u64;
                for t in appends {
                    st = ps_flush_append(bs, sk, rw, st, t).unwrap();
                    if let Some(c) = cache.as_mut() {
                        let k = vec![0.0f32; (t as usize) * 4];
                        let p: Vec<u64> = (cur_p..cur_p + t).collect();
                        c.append(&k, &k, &p, 1, 1, 4).unwrap();
                        cur_p += t;
                    }
                }
                assert_eq!(st.total, exp.get("total").as_u64(), "V-V09-SG {id} total");
                assert_eq!(st.sink, exp.get("sink").as_u64(), "V-V09-SG {id} sink");
                assert_eq!(
                    st.blocks,
                    exp.get("num_blocks").as_u64(),
                    "V-V09-SG {id} num_blocks"
                );
                assert_eq!(st.tail, exp.get("tail").as_u64(), "V-V09-SG {id} tail");
                if let Some(c) = cache {
                    assert_eq!(c.total_tokens() as u64, st.total);
                    assert_eq!(c.sink_len() as u64, st.sink);
                    assert_eq!(c.num_blocks() as u64, st.blocks);
                    assert_eq!(c.tail_len() as u64, st.tail);
                }
            }
            "validate" => {
                let res = ps_validate(
                    inp.get("bg").as_str().as_bytes(),
                    inp.get("drop_raw").as_bool(),
                    inp.get("codec_bf16").as_bool(),
                );
                if exp.get("ok").as_bool() {
                    assert!(res.is_ok(), "V-V09-SG {id} expected ok");
                } else {
                    match res {
                        Ok(_) => panic!("V-V09-SG {id} expected err"),
                        Err(err) => {
                            assert_eq!(route_err_tag(err), exp.get("error").as_str(), "V-V09-SG {id}")
                        }
                    }
                }
            }
            "slots" => {
                let c_sz = inp.get("C").as_u64();
                let dual = inp.get("dual").as_bool();
                let nb = inp.get("nb").as_u64();
                let spb = ps_slots_per_block(dual, c_sz);
                let bm = ps_bg_mass(dual, c_sz);
                assert_eq!(
                    spb,
                    exp.get("slots_per_block").as_u64(),
                    "V-V09-SG {id} spb"
                );
                assert_eq!(bm, exp.get("bg_mass").as_u64(), "V-V09-SG {id} bg_mass");
                assert_eq!(
                    spb * nb,
                    exp.get("total_slots").as_u64(),
                    "V-V09-SG {id} total_slots"
                );
            }
            other => panic!("unexpected V-V09-SG op {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 5. V-V09-UB (508 cases)
// ---------------------------------------------------------------------------

#[test]
fn conform_v_v09_ub_all_lean_vectors() {
    let Some(cases) = load_cases("v_v09_ub.json") else {
        return;
    };
    assert_eq!(cases.len(), 508);
    let fx = fixes_fixed();
    for c in &cases {
        let id = c.get("id").as_str();
        let inp = c.get("input");
        let exp = c.get("out_fixed");
        match c.get("op").as_str() {
            "route" => {
                let g = inp.get("G").as_u64() as usize;
                let np = inp.get("np").as_u64() as usize;
                let tp = inp.get("top_parents").as_u64() as usize;
                let leaf_scores = expand_leaf_scores(inp, np);
                let parent_scores = build_parent_scores_max(&leaf_scores, g);
                let res = ub_route(
                    fx,
                    g,
                    tp,
                    np,
                    inp.get("top_k").as_i64(),
                    &parent_scores,
                    &leaf_scores,
                );
                if exp.get("ok").as_bool() {
                    let got = match res {
                        Ok(v) => v,
                        Err(e) => panic!("V-V09-UB {id} unexpected err {}", route_err_tag(e)),
                    };
                    assert_eq!(got, parse_usize_vec(exp.get("ids")), "V-V09-UB {id} route");
                } else {
                    match res {
                        Ok(_) => panic!("V-V09-UB {id} expected error"),
                        Err(err) => {
                            assert_eq!(route_err_tag(err), exp.get("error").as_str(), "V-V09-UB {id}")
                        }
                    }
                }
            }
            "parent_groups" => {
                let g = inp.get("G").as_u64() as usize;
                let n = inp.get("n").as_u64() as usize;
                let groups = parent_groups(n, g).unwrap();
                let want: Vec<(usize, usize)> = exp
                    .get("groups")
                    .as_arr()
                    .iter()
                    .map(|p| {
                        let a = p.as_arr();
                        (a[0].as_u64() as usize, a[1].as_u64() as usize)
                    })
                    .collect();
                assert_eq!(
                    groups.len(),
                    exp.get("num_parents").as_u64() as usize,
                    "V-V09-UB {id}"
                );
                assert_eq!(groups, want, "V-V09-UB {id} parent_groups");
            }
            "dispatch" => {
                let g = inp.get("G").as_u64() as usize;
                let np = inp.get("np").as_u64() as usize;
                let shape = AttnShape {
                    bsz: inp.get("bsz").as_u64() as usize,
                    hq: inp.get("hq").as_u64(),
                    hkv: inp.get("hkv").as_u64(),
                    q_len: inp.get("q_len").as_u64() as usize,
                    rel_bias: inp.get("rel_bias").as_bool(),
                };
                let top_k = if inp.get("top_k").is_null() {
                    None
                } else {
                    Some(inp.get("top_k").as_i64())
                };
                let fixed_ids = if inp.get("fixed_ids").is_null() {
                    None
                } else {
                    Some(parse_usize_vec(inp.get("fixed_ids")))
                };
                let leaf_scores = expand_leaf_scores(inp, np);
                let parent_scores = build_parent_scores_max(&leaf_scores, g);
                let res = ub_dispatch(
                    fx,
                    g,
                    np,
                    shape,
                    top_k,
                    fixed_ids.as_deref(),
                    &parent_scores,
                    &leaf_scores,
                );
                if exp.get("ok").as_bool() {
                    let pg = match res {
                        Ok(v) => v,
                        Err(e) => panic!("V-V09-UB {id} unexpected err {}", route_err_tag(e)),
                    };
                    let want_br = exp.get("branch").as_str();
                    let want_ids = parse_usize_vec(exp.get("ids"));
                    match pg {
                        None => assert_eq!(want_br, "empty", "V-V09-UB {id}"),
                        Some(UbPages::Dense) => {
                            assert_eq!(want_br, "dense", "V-V09-UB {id}");
                            assert!(want_ids.is_empty());
                        }
                        Some(UbPages::Sparse(ids)) => {
                            assert_eq!(want_br, "sparse", "V-V09-UB {id}");
                            assert_eq!(ids, want_ids, "V-V09-UB {id}");
                        }
                    }
                } else {
                    match res {
                        Ok(_) => panic!("V-V09-UB {id} expected error"),
                        Err(err) => {
                            assert_eq!(route_err_tag(err), exp.get("error").as_str(), "V-V09-UB {id}")
                        }
                    }
                }
            }
            "causal_mask" => {
                let causal = inp.get("causal").as_bool();
                let qpos = parse_u64_vec(inp.get("qpos"));
                let segs: Vec<Seg> = inp
                    .get("segs")
                    .as_arr()
                    .iter()
                    .map(|s| {
                        let kind = match s.get("kind").as_str() {
                            "tok" => SegKind::Tok,
                            "tile" => SegKind::Tile,
                            "summ" => SegKind::Summ,
                            other => panic!("unknown seg kind {other:?}"),
                        };
                        Seg {
                            kind,
                            pos: parse_u64_vec(s.get("pos")),
                        }
                    })
                    .collect();
                let res = causal_mask(fx, causal, &qpos, &segs);
                if exp.get("ok").as_bool() {
                    let got = match res {
                        Ok(v) => v,
                        Err(e) => panic!("V-V09-UB {id} unexpected err {}", route_err_tag(e)),
                    };
                    assert_eq!(got, parse_bool_mat(exp.get("mask")), "V-V09-UB {id}");
                } else {
                    match res {
                        Ok(_) => panic!("V-V09-UB {id} expected error"),
                        Err(err) => {
                            assert_eq!(route_err_tag(err), exp.get("error").as_str(), "V-V09-UB {id}")
                        }
                    }
                }
            }
            other => panic!("unexpected V-V09-UB op {other:?}"),
        }
    }

    let mut ub = UpperBoundPagedKVCache::new(UpperBoundConfig::default()).unwrap();
    let k = vec![0.1f32; 40 * 8];
    let pos: Vec<u64> = (0..40).collect();
    ub.append(&k, &k, &pos, 1, 1, 8).unwrap();
    assert!(ub.select_topk_pages_per_head(&[0.1; 8], 1, 1, 1, 0).is_err());
}

// ---------------------------------------------------------------------------
// 6. V-V09-TQ (510 cases)
// ---------------------------------------------------------------------------

#[test]
fn conform_v_v09_tq_all_lean_vectors() {
    let Some(cases) = load_cases("v_v09_tq.json") else {
        return;
    };
    assert_eq!(cases.len(), 510);
    for c in &cases {
        let id = c.get("id").as_str();
        let inp = c.get("input");
        let exp = c.get("out_fixed");
        match c.get("op").as_str() {
            "codec_meta" => {
                let dim = inp.get("dim").as_i64();
                let fmt_s = inp.get("fmt").as_str();
                let res = tq_codec_fmt(fmt_s.as_bytes(), dim);
                if exp.get("ok").as_bool() {
                    let f = res.unwrap_or_else(|| panic!("V-V09-TQ {id} expected ok"));
                    assert_eq!(
                        tq_k_mse_bits(f),
                        exp.get("k_mse_bits").as_u64() as u8,
                        "V-V09-TQ {id}"
                    );
                    assert_eq!(
                        tq_v_mse_bits(f),
                        exp.get("v_mse_bits").as_u64() as u8,
                        "V-V09-TQ {id}"
                    );
                    assert_eq!(tq_use_qjl(f), exp.get("use_qjl").as_bool(), "V-V09-TQ {id}");
                    let (a, b, cv, d) = tq_bytes_per_token(f, dim as u64);
                    let want = parse_u64_vec(exp.get("bytes_per_token"));
                    assert_eq!(vec![a, b, cv, d], want, "V-V09-TQ {id} bytes_per_token");
                } else {
                    assert!(res.is_none(), "V-V09-TQ {id} expected error");
                }
            }
            "pack_tq2" => {
                let vals = parse_u8_vec(inp.get("vals"));
                let packed = pack_tq2(&vals).unwrap();
                let unpacked = unpack_tq2(&packed).unwrap();
                assert_eq!(packed, parse_u8_vec(exp.get("packed")), "V-V09-TQ {id} pack_tq2");
                assert_eq!(
                    unpacked,
                    parse_u8_vec(exp.get("unpacked")),
                    "V-V09-TQ {id} unpack_tq2"
                );
            }
            "pack_tq3" => {
                let mse = parse_u8_vec(inp.get("mse"));
                let qjl = parse_u8_vec(inp.get("qjl"));
                let packed = pack_tq3(&mse, &qjl).unwrap();
                let (um, uq) = unpack_tq3(&packed).unwrap();
                assert_eq!(packed, parse_u8_vec(exp.get("packed")), "V-V09-TQ {id} pack_tq3");
                assert_eq!(um, parse_u8_vec(exp.get("unpacked_mse")), "V-V09-TQ {id} um");
                assert_eq!(uq, parse_u8_vec(exp.get("unpacked_qjl")), "V-V09-TQ {id} uq");
                let dead_clear = packed.iter().all(|&b| (b & 0x11) == 0);
                assert_eq!(
                    dead_clear,
                    exp.get("dead_bits_clear").as_bool(),
                    "V-V09-TQ {id} dead_bits_clear"
                );
            }
            "pack_tq4" => {
                let vals = parse_u8_vec(inp.get("vals"));
                let packed = pack_tq4(&vals).unwrap();
                let unpacked = unpack_tq4(&packed).unwrap();
                assert_eq!(packed, parse_u8_vec(exp.get("packed")), "V-V09-TQ {id} pack_tq4");
                assert_eq!(
                    unpacked,
                    parse_u8_vec(exp.get("unpacked")),
                    "V-V09-TQ {id} unpack_tq4"
                );
            }
            "pack_qjl" => {
                let bits = parse_u8_vec(inp.get("bits"));
                let packed = pack_qjl(&bits).unwrap();
                let unpacked = unpack_qjl(&packed).unwrap();
                let signs: Vec<i64> = unpacked.iter().map(|&b| i64::from(qjl_sign(b))).collect();
                assert_eq!(packed, parse_u8_vec(exp.get("packed")), "V-V09-TQ {id} pack_qjl");
                assert_eq!(
                    unpacked,
                    parse_u8_vec(exp.get("unpacked")),
                    "V-V09-TQ {id} unpack_qjl"
                );
                assert_eq!(signs, parse_i64_vec(exp.get("signs")), "V-V09-TQ {id} signs");
            }
            "bucketize" => {
                let th = parse_i64_vec(inp.get("thresholds"));
                let vals = parse_i64_vec(inp.get("vals"));
                let got: Vec<usize> = vals.iter().map(|&v| bucketize(&th, v)).collect();
                assert_eq!(got, parse_usize_vec(exp.get("indices")), "V-V09-TQ {id} bucketize");
            }
            "tq_flush" => {
                let sink = inp.get("sink").as_u64();
                let recent = inp.get("recent").as_u64();
                let tile_size = inp.get("tile_size").as_u64();
                let appends = parse_u64_vec(inp.get("appends"));
                let st = tq_run(tile_size, sink, recent, &appends).unwrap();
                assert_eq!(st.total, exp.get("total").as_u64(), "V-V09-TQ {id} total");
                assert_eq!(st.sink, exp.get("sink").as_u64(), "V-V09-TQ {id} sink");
                assert_eq!(st.tail, exp.get("tail").as_u64(), "V-V09-TQ {id} tail");
                assert_eq!(st.tiles, exp.get("tiles").as_u64(), "V-V09-TQ {id} tiles");
                if tile_size > 0 && appends.iter().sum::<u64>() <= 128 {
                    let codec = TurboQuantCodec::new_seeded(8, TqFmt::Tq4V4, 7).unwrap();
                    let mut cache = TurboQuantLayerCache::new(
                        codec,
                        sink as usize,
                        recent as usize,
                        tile_size as usize,
                    )
                    .unwrap();
                    let mut cur = 0u64;
                    for t in appends {
                        let buf = vec![0.1f32; (t as usize) * 8];
                        let p: Vec<u64> = (cur..cur + t).collect();
                        cache.append(&buf, &buf, &p, 1, 1).unwrap();
                        cur += t;
                    }
                    assert_eq!(cache.total_tokens() as u64, st.total);
                    assert_eq!(cache.sink_len() as u64, st.sink);
                    assert_eq!(cache.tail_len() as u64, st.tail);
                    assert_eq!(cache.num_tiles() as u64, st.tiles);
                }
            }
            "tile_causal" => {
                let causal = inp.get("causal").as_bool();
                let qpos = parse_u64_vec(inp.get("qpos"));
                let tile_pos = parse_u64_vec(inp.get("tile_pos"));
                let nc = tq_tile_needs_causal(causal, &qpos, &tile_pos);
                assert_eq!(
                    nc,
                    exp.get("needs_causal").as_bool(),
                    "V-V09-TQ {id} needs_causal"
                );
                let got_mask: Vec<Vec<bool>> = qpos
                    .iter()
                    .map(|&q| {
                        tile_pos
                            .iter()
                            .map(|&p| tq_tile_visible(causal, &qpos, &tile_pos, q, p))
                            .collect()
                    })
                    .collect();
                assert_eq!(got_mask, parse_bool_mat(exp.get("mask")), "V-V09-TQ {id} mask");
            }
            "explicit_rs" => {
                let dim = inp.get("dim").as_i64();
                let f = tq_codec_fmt(inp.get("fmt").as_str().as_bytes(), dim).unwrap();
                let codebook = parse_i64_vec(inp.get("codebook"));
                let thresholds = parse_i64_vec(inp.get("thresholds"));
                let z_k = parse_i64_vec(inp.get("z_k"));
                let proj_r = parse_i64_vec(inp.get("proj_r"));
                let k_idx: Vec<u8> = z_k.iter().map(|&z| bucketize(&thresholds, z) as u8).collect();
                let qjl_bits: Vec<u8> = proj_r.iter().map(|&p| qjl_bit(p)).collect();
                let k_bits = tq_k_mse_bits(f);
                let (k_packed, k_qjl_packed, deq_mse, deq_qjl) = match k_bits {
                    4 => {
                        let kp = pack_tq4(&k_idx).unwrap();
                        let dm = lut_dequant4(&codebook, &kp).unwrap();
                        (kp, Vec::new(), dm, Vec::new())
                    }
                    3 => {
                        let kp = pack_tq3(&k_idx, &qjl_bits).unwrap();
                        let dm = lut_dequant3_mse(&codebook, &kp).unwrap();
                        let dq: Vec<i64> =
                            lut_dequant3_qjl(&kp).unwrap().into_iter().map(i64::from).collect();
                        (kp, Vec::new(), dm, dq)
                    }
                    _ => {
                        let kp = pack_tq2(&k_idx).unwrap();
                        let qp = pack_qjl(&qjl_bits).unwrap();
                        let dm = lut_dequant2(&codebook, &kp).unwrap();
                        let dq: Vec<i64> =
                            lut_dequant_qjl(&qp).unwrap().into_iter().map(i64::from).collect();
                        (kp, qp, dm, dq)
                    }
                };
                assert_eq!(k_idx, parse_u8_vec(exp.get("k_idx")), "V-V09-TQ {id} k_idx");
                assert_eq!(
                    qjl_bits,
                    parse_u8_vec(exp.get("qjl_bits")),
                    "V-V09-TQ {id} qjl_bits"
                );
                assert_eq!(
                    k_packed,
                    parse_u8_vec(exp.get("k_packed")),
                    "V-V09-TQ {id} k_packed"
                );
                assert_eq!(
                    k_qjl_packed,
                    parse_u8_vec(exp.get("k_qjl_packed")),
                    "V-V09-TQ {id} k_qjl_packed"
                );
                assert_eq!(
                    deq_mse,
                    parse_i64_vec(exp.get("dequant_mse")),
                    "V-V09-TQ {id} deq_mse"
                );
                assert_eq!(
                    deq_qjl,
                    parse_i64_vec(exp.get("dequant_qjl")),
                    "V-V09-TQ {id} deq_qjl"
                );
            }
            other => panic!("unexpected V-V09-TQ op {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 7. V-V09-MTP (506 cases)
// ---------------------------------------------------------------------------

#[test]
fn conform_v_v09_mtp_all_lean_vectors() {
    let Some(cases) = load_cases("v_v09_mtp.json") else {
        return;
    };
    assert_eq!(cases.len(), 506);
    let fx = fixes_fixed();
    for c in &cases {
        let id = c.get("id").as_str();
        let inp = c.get("input");
        let exp = c.get("out_fixed");
        match c.get("op").as_str() {
            "trace" => {
                let cap = inp.get("cap").as_u64() as usize;
                let mut st = mtp_reset(cap);
                let mut err_opt: Option<MtpErr> = None;
                for step in inp.get("steps").as_arr() {
                    match step.get("op").as_str() {
                        "reset" => {
                            st = mtp_reset(cap);
                        }
                        "ingest" => {
                            let l = step.get("L").as_u64() as usize;
                            match mtp_ingest(&st, l) {
                                Ok(next) => st = next,
                                Err(e) => {
                                    err_opt = Some(e);
                                    break;
                                }
                            }
                        }
                        "propose" => {
                            let k = step.get("k").as_u64() as usize;
                            let commit = step.get("commit").as_bool();
                            match mtp_propose(fx, &st, k, commit) {
                                Ok(next) => st = next,
                                Err(e) => {
                                    err_opt = Some(e);
                                    break;
                                }
                            }
                        }
                        other => panic!("unexpected MTP step op {other:?}"),
                    }
                }
                if exp.get("ok").as_bool() {
                    assert!(err_opt.is_none(), "V-V09-MTP {id} unexpected err");
                    assert_eq!(
                        st.kv_len,
                        exp.get("kv_len").as_u64() as usize,
                        "V-V09-MTP {id} kv_len"
                    );
                    assert_eq!(st.valid, parse_bool_vec(exp.get("valid")), "V-V09-MTP {id} valid");
                } else {
                    let e = err_opt.unwrap_or_else(|| panic!("V-V09-MTP {id} expected error"));
                    let tag = match e {
                        MtpErr::ValueError => "valueError",
                        MtpErr::ZeroK => "zeroK",
                        MtpErr::Overflow => "overflow",
                    };
                    assert_eq!(tag, exp.get("error").as_str(), "V-V09-MTP {id}");
                }
            }
            "visible" => {
                let cap = inp.get("cap").as_u64() as usize;
                let kv_len = inp.get("kv_len").as_u64() as usize;
                let l = inp.get("L").as_u64() as usize;
                let row = inp.get("i").as_u64() as usize;
                let mut st = mtp_reset(cap);
                for j in 0..kv_len.min(cap) {
                    st.valid[j] = true;
                }
                st.kv_len = kv_len;
                let got: Vec<bool> = (0..cap)
                    .map(|col| mtp_ingest_visible(&st, l, row, col).unwrap())
                    .collect();
                assert_eq!(
                    got,
                    parse_bool_vec(exp.get("ingest_visible")),
                    "V-V09-MTP {id} visible"
                );
            }
            other => panic!("unexpected V-V09-MTP op {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 8. V-V09-GQA (106 cases)
// ---------------------------------------------------------------------------

#[test]
fn conform_v_v09_gqa_all_lean_vectors() {
    let Some(cases) = load_cases("v_v09_gqa.json") else {
        return;
    };
    assert_eq!(cases.len(), 106);
    for c in &cases {
        let id = c.get("id").as_str();
        let inp = c.get("input");
        let exp = c.get("out_fixed");
        match c.get("op").as_str() {
            "fold_unfold" => {
                let g = inp.get("G").as_u64();
                let l = inp.get("L").as_u64();
                let h = inp.get("h").as_u64();
                let i = inp.get("i").as_u64();
                let (kv, r) = gqa_fold(g, l, h, i).unwrap();
                let (rh, ri) = gqa_unfold(g, l, kv, r).unwrap();
                assert_eq!(kv, exp.get("kv").as_u64(), "V-V09-GQA {id} kv");
                assert_eq!(r, exp.get("r").as_u64(), "V-V09-GQA {id} r");
                assert_eq!(rh, exp.get("roundtrip_h").as_u64(), "V-V09-GQA {id} rh");
                assert_eq!(ri, exp.get("roundtrip_i").as_u64(), "V-V09-GQA {id} ri");
            }
            "verify_visible" => {
                let l = inp.get("L").as_u64() as usize;
                let bias_ok = parse_bool_vec(inp.get("bias_ok"));
                let slot = parse_u64_vec(inp.get("slot"));
                let got: Vec<Vec<bool>> = (0..l)
                    .map(|row| {
                        (0..bias_ok.len())
                            .map(|col| gqa_verify_visible(&bias_ok, &slot, l, row, col).unwrap())
                            .collect()
                    })
                    .collect();
                assert_eq!(
                    got,
                    parse_bool_mat(exp.get("mask")),
                    "V-V09-GQA {id} verify_visible"
                );
            }
            "gqa_attn" => {
                let h_kv = inp.get("h_kv").as_u64() as usize;
                let group = inp.get("group").as_u64() as usize;
                let seq_len = inp.get("seq_len").as_u64() as usize;
                let kv_len = inp.get("kv_len").as_u64() as usize;
                let d_h = inp.get("d_h").as_u64() as usize;
                let q: Vec<f32> = inp
                    .get("q")
                    .as_arr()
                    .iter()
                    .map(|e| parse_hex_f32(e.as_str()))
                    .collect();
                let k: Vec<f32> = inp
                    .get("k")
                    .as_arr()
                    .iter()
                    .map(|e| parse_hex_f32(e.as_str()))
                    .collect();
                let v: Vec<f32> = inp
                    .get("v")
                    .as_arr()
                    .iter()
                    .map(|e| parse_hex_f32(e.as_str()))
                    .collect();
                let bias_ok = parse_bool_vec(inp.get("bias_ok"));
                let slot_idx = if inp.get("slot_idx").is_null() {
                    None
                } else {
                    Some(parse_i64_vec(inp.get("slot_idx")))
                };
                let col_ids_v: Option<Vec<i64>> = slot_idx
                    .as_ref()
                    .map(|_| (0..kv_len as i64).collect());
                let bias_1d: Vec<f32> = bias_ok
                    .iter()
                    .map(|&ok| if ok { 0.0 } else { f32::NEG_INFINITY })
                    .collect();
                let got = gqa_folded_attention_f32(
                    &q,
                    &k,
                    &v,
                    Some(&bias_1d),
                    slot_idx.as_deref(),
                    col_ids_v.as_deref(),
                    1,
                    h_kv * group,
                    h_kv,
                    seq_len,
                    kv_len,
                    d_h,
                )
                .unwrap();
                let want: Vec<f32> = exp
                    .get("out")
                    .as_arr()
                    .iter()
                    .map(|e| parse_hex_f32(e.as_str()))
                    .collect();
                assert_eq!(got.len(), want.len(), "V-V09-GQA {id} len");
                for (i, (&g_val, &w_val)) in got.iter().zip(want.iter()).enumerate() {
                    let diff = (g_val - w_val).abs();
                    let tol = 1e-5 * w_val.abs().max(1.0);
                    assert!(
                        diff <= tol,
                        "V-V09-GQA {id}[{i}]: got={g_val} want={w_val} diff={diff} tol={tol}"
                    );
                }
            }
            other => panic!("unexpected V-V09-GQA op {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 9. V-WF (506 cases)
// ---------------------------------------------------------------------------

#[test]
fn conform_v_wf_all_lean_vectors() {
    let Some(cases) = load_cases("v_wf.json") else {
        return;
    };
    assert_eq!(cases.len(), 506);
    for c in &cases {
        let id = c.get("id").as_str();
        let inp = c.get("input");
        let exp = c.get("out_fixed");
        match c.get("op").as_str() {
            "greedy" => {
                let scores_r: Vec<(i64, i64)> =
                    inp.get("scores").as_arr().iter().map(parse_rat).collect();
                let costs_r: Vec<(i64, i64)> =
                    inp.get("costs").as_arr().iter().map(parse_rat).collect();
                let utils_r: Vec<(i64, i64)> =
                    inp.get("utilities").as_arr().iter().map(parse_rat).collect();
                let budget_r = parse_rat(inp.get("budget"));

                let mut score_lcm = 1i128;
                for &(_, d) in &scores_r {
                    score_lcm = lcm_i128(score_lcm, i128::from(d));
                }
                let mut cost_lcm = i128::from(budget_r.1);
                for &(_, d) in &costs_r {
                    cost_lcm = lcm_i128(cost_lcm, i128::from(d));
                }
                let mut util_lcm = 1i128;
                for &(_, d) in &utils_r {
                    util_lcm = lcm_i128(util_lcm, i128::from(d));
                }

                let scores_u: Option<Vec<u64>> = scores_r
                    .iter()
                    .map(|&(n, d)| {
                        let v = i128::from(n) * (score_lcm / i128::from(d));
                        u64::try_from(v).ok()
                    })
                    .collect();
                let costs_u: Option<[u64; 4]> = (|| {
                    let mut arr = [0u64; 4];
                    for i in 0..4 {
                        let v = i128::from(costs_r[i].0) * (cost_lcm / i128::from(costs_r[i].1));
                        arr[i] = u64::try_from(v).ok()?;
                    }
                    Some(arr)
                })();
                let utils_u: Option<[u64; 4]> = (|| {
                    let mut arr = [0u64; 4];
                    for i in 0..4 {
                        let v = i128::from(utils_r[i].0) * (util_lcm / i128::from(utils_r[i].1));
                        arr[i] = u64::try_from(v).ok()?;
                    }
                    Some(arr)
                })();
                let budget_u =
                    u64::try_from(i128::from(budget_r.0) * (cost_lcm / i128::from(budget_r.1)))
                        .ok();
                let beta0 = inp.get("beta0").as_bool();

                let res = match (scores_u.as_deref(), budget_u, costs_u, utils_u) {
                    (Some(sc), Some(bg), Some(co), Some(ut)) => {
                        greedy_water_filling(sc, bg, co, ut, beta0)
                    }
                    _ => None,
                };
                if exp.get("ok").as_bool() {
                    let alloc = res.unwrap_or_else(|| panic!("V-WF {id} expected ok"));
                    let want_tiers: Vec<u8> = parse_u8_vec(exp.get("tiers"));
                    assert_eq!(alloc.tiers, want_tiers, "V-WF {id} tiers");

                    let (wc_n, wc_d) = parse_rat(exp.get("total_cost"));
                    assert_eq!(
                        i128::from(alloc.total_cost) * i128::from(wc_d),
                        i128::from(wc_n) * cost_lcm,
                        "V-WF {id} total_cost"
                    );
                    let (wu_n, wu_d) = parse_rat(exp.get("total_utility"));
                    let sc = scores_u.as_ref().unwrap();
                    let ut = utils_u.unwrap();
                    let got_u = alloc.tiers.iter().enumerate().fold(0i128, |acc, (idx, &t)| {
                        acc + i128::from(sc[idx]) * i128::from(ut[t as usize])
                    });
                    assert_eq!(
                        got_u * i128::from(wu_d),
                        i128::from(wu_n) * score_lcm * util_lcm,
                        "V-WF {id} total_utility"
                    );
                } else {
                    assert!(res.is_none(), "V-WF {id} expected error");
                }
            }
            "smooth" => {
                let to_f64 = |v: &JsonVal| {
                    let (n, d) = parse_rat(v);
                    (n as f64) / (d as f64)
                };
                let scores: Vec<f64> = inp.get("scores").as_arr().iter().map(to_f64).collect();
                let costs_v: Vec<f64> = inp.get("costs").as_arr().iter().map(to_f64).collect();
                let utils_v: Vec<f64> = inp.get("utilities").as_arr().iter().map(to_f64).collect();
                let costs = [costs_v[0], costs_v[1], costs_v[2], costs_v[3]];
                let utils = [utils_v[0], utils_v[1], utils_v[2], utils_v[3]];
                let budget = to_f64(inp.get("budget"));
                let eps = to_f64(inp.get("eps"));
                let iters = inp.get("bisect_iters").as_u64() as usize;
                let alloc =
                    solve_water_filling_continuous(&scores, budget, costs, utils, eps, None, 0.0, iters)
                        .unwrap();
                assert_eq!(
                    alloc.tiers,
                    parse_u8_vec(exp.get("tiers")),
                    "V-WF {id} smooth tiers"
                );
            }
            other => panic!("unexpected V-WF op {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 10. V-DQ (505 cases)
// ---------------------------------------------------------------------------

#[test]
fn conform_v_dq_all_lean_vectors() {
    let Some(cases) = load_cases("v_dq.json") else {
        return;
    };
    assert_eq!(cases.len(), 505);
    for c in &cases {
        let id = c.get("id").as_str();
        let inp = c.get("input");
        let exp = c.get("out_fixed");
        assert_eq!(c.get("op").as_str(), "dispersed_quota");

        let scores_r: Vec<(i64, i64)> = inp.get("scores").as_arr().iter().map(parse_rat).collect();
        let min_score_r = parse_rat(inp.get("min_score"));
        let l1 = parse_rat(inp.get("l1"));
        let l1o = parse_rat(inp.get("l1o"));
        let l2 = parse_rat(inp.get("l2"));
        let l3 = parse_rat(inp.get("l3"));

        let mut score_lcm = i128::from(min_score_r.1);
        for &(_, d) in &scores_r {
            score_lcm = lcm_i128(score_lcm, i128::from(d));
        }
        let scores_i: Vec<i64> = scores_r
            .iter()
            .map(|&(n, d)| (i128::from(n) * (score_lcm / i128::from(d))) as i64)
            .collect();
        let min_score_i =
            (i128::from(min_score_r.0) * (score_lcm / i128::from(min_score_r.1))) as i64;

        let lam_den = lcm_i128(
            lcm_i128(i128::from(l1.1), i128::from(l1o.1)),
            lcm_i128(i128::from(l2.1), i128::from(l3.1)),
        );
        let scale_lam = |(n, d): (i64, i64)| (i128::from(n) * (lam_den / i128::from(d))) as i64;

        let recent_start = if inp.get("recent_start").is_null() {
            None
        } else {
            Some(inp.get("recent_start").as_i64())
        };
        let max_cores = if inp.get("max_cores").is_null() {
            None
        } else {
            Some(inp.get("max_cores").as_i64())
        };

        let cfg = DqCfg {
            k: inp.get("k").as_i64(),
            recent_start,
            delta: inp.get("delta").as_i64(),
            l1_num: scale_lam(l1),
            l1o_num: scale_lam(l1o),
            l2_num: scale_lam(l2),
            l3_num: scale_lam(l3),
            lam_den: lam_den as i64,
            min_score: min_score_i,
            max_cores,
        };
        let got = dispersed_quota(&scores_i, cfg).unwrap();
        let want = parse_usize_vec(exp.get("selected"));
        assert_eq!(got, want, "V-DQ {id} dispersed_quota");

        if cfg.k >= 0 && cfg.delta >= 0 && recent_start.is_none_or(|r| r >= 0) {
            let scores_f: Vec<f64> = scores_r
                .iter()
                .map(|&(n, d)| (n as f64) / (d as f64))
                .collect();
            let fcfg = DispersedQuotaConfig {
                k_raw: cfg.k as usize,
                recent_start: recent_start.map(|r| r as usize),
                delta_sep: cfg.delta as usize,
                max_cores: max_cores.map(|m| m.max(0) as usize),
                min_score: (min_score_r.0 as f64) / (min_score_r.1 as f64),
                lambda_1: (l1.0 as f64) / (l1.1 as f64),
                lambda_1_opp: (l1o.0 as f64) / (l1o.1 as f64),
                lambda_2: (l2.0 as f64) / (l2.1 as f64),
                lambda_3: (l3.0 as f64) / (l3.1 as f64),
            };
            let _ = select_dispersed_quota_blocks(&scores_f, &fcfg);
        }
    }
}

// ---------------------------------------------------------------------------
// 11. V-ENGRAM (509 cases)
// ---------------------------------------------------------------------------

fn is_ws_byte(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
}

/// Scanner matching `_DEF_SITE_RE` in `byte_engram.py:23-26` / `Lux.Exec.Engram.Tokens.defSites`.
fn extract_def_sites(data: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let n = data.len();
    let mut line_start = 0usize;
    while line_start <= n {
        let mut p = line_start;
        while p < n && (data[p] == b' ' || data[p] == b'\t') {
            p += 1;
        }
        let rest = &data[p..];

        let mut matched_ident: Option<Vec<u8>> = None;

        // Branch 1: `(?:(?:async[ \t]+)?def|class|import|fn|pub[ \t]+fn|struct|interface|type)\s+([A-Za-z_][A-Za-z0-9_]{2,})`
        let after_kw: Option<usize> = if let Some(r) = rest.strip_prefix(b"async") {
            let mut k = 0usize;
            while k < r.len() && (r[k] == b' ' || r[k] == b'\t') {
                k += 1;
            }
            if k > 0 && r[k..].starts_with(b"def") {
                Some(5 + k + 3)
            } else {
                None
            }
        } else if let Some(r) = rest.strip_prefix(b"pub") {
            let mut k = 0usize;
            while k < r.len() && (r[k] == b' ' || r[k] == b'\t') {
                k += 1;
            }
            if k > 0 && r[k..].starts_with(b"fn") {
                Some(3 + k + 2)
            } else {
                None
            }
        } else {
            let mut found = None;
            for kw in [
                &b"def"[..],
                &b"class"[..],
                &b"import"[..],
                &b"fn"[..],
                &b"struct"[..],
                &b"interface"[..],
                &b"type"[..],
            ] {
                if rest.starts_with(kw) {
                    found = Some(kw.len());
                    break;
                }
            }
            found
        };

        if let Some(kw_len) = after_kw {
            let mut q = p + kw_len;
            let ws_start = q;
            while q < n && is_ws_byte(data[q]) {
                q += 1;
            }
            if q > ws_start && q < n && is_ascii_word(data[q]) && !is_ascii_digit(data[q]) {
                let id_start = q;
                while q < n && is_ascii_word(data[q]) {
                    q += 1;
                }
                if q - id_start >= 3 {
                    matched_ident = Some(data[id_start..q].to_vec());
                }
            }
        } else if rest.starts_with(b"from") {
            // Branch 2: `from\s+([A-Za-z_][A-Za-z0-9_]{2,})\s+import\b`
            let mut q = p + 4;
            let ws1 = q;
            while q < n && is_ws_byte(data[q]) {
                q += 1;
            }
            if q > ws1 && q < n && is_ascii_word(data[q]) && !is_ascii_digit(data[q]) {
                let id_start = q;
                while q < n && is_ascii_word(data[q]) {
                    q += 1;
                }
                let id_end = q;
                let ws2 = q;
                while q < n && is_ws_byte(data[q]) {
                    q += 1;
                }
                if id_end - id_start >= 3
                    && q > ws2
                    && data[q..].starts_with(b"import")
                    && (q + 6 == n || !is_ascii_word(data[q + 6]))
                {
                    matched_ident = Some(data[id_start..id_end].to_vec());
                }
            }
        }

        if let Some(ident) = matched_ident {
            out.push(ident);
        }

        // Advance past next `\n`
        match data[line_start..].iter().position(|&b| b == b'\n') {
            Some(off) => line_start += off + 1,
            None => break,
        }
    }
    out
}

fn index_block_postings(
    data: &[u8],
    bid: u64,
    window_sizes: &[usize],
    winnow_stride: usize,
    pairs: &mut Vec<(u64, u64)>,
    def_postings: &mut Vec<(u64, u64)>,
) {
    // 1. Rolling byte windows with optional winnowing
    for &w in window_sizes {
        let mut hs = rolling_hashes_utf8(w, data);
        if winnow_stride > 1 {
            hs = winnow(&hs, winnow_stride);
        }
        for h in hs {
            pairs.push((fp40(h), bid));
        }
    }
    // 2. Word tokens (`0x01 || lower(tok)`) excluding code stopwords
    for (start, len) in word_token_spans(data) {
        let low = lower_ascii_bytes(&data[start..start + len]);
        if !is_code_stopword(&low) {
            let mut tagged = Vec::with_capacity(1 + low.len());
            tagged.push(0x01);
            tagged.extend_from_slice(&low);
            pairs.push((fp40(poly_hash_utf8(&tagged)), bid));
        }
    }
    // 3. Def sites (`len >= 4`, non-stopword, unprefixed)
    for ident in extract_def_sites(data) {
        if ident.len() >= 4 && !is_code_stopword(&lower_ascii_bytes(&ident)) {
            let fp = fp40(poly_hash_utf8(&ident));
            pairs.push((fp, bid));
            def_postings.push((fp, bid));
        }
    }
}

#[test]
fn conform_v_engram_all_lean_vectors() {
    let Some(cases) = load_cases("v_engram.json") else {
        return;
    };
    assert_eq!(cases.len(), 509);
    for c in &cases {
        let id = c.get("id").as_str();
        let inp = c.get("input");
        let exp = c.get("out_fixed");
        match c.get("op").as_str() {
            "pack_entry" => {
                let fp = inp.get("fp40").as_u64();
                let bid = inp.get("bid").as_u64();
                let res = pack_entry_fp(fp, bid);
                if exp.get("ok").as_bool() {
                    let packed = res.unwrap_or_else(|| panic!("V-ENGRAM {id} expected ok"));
                    let (ufp, ubid) = unpack_entry(packed);
                    assert_eq!(packed, exp.get("packed").as_u64(), "V-ENGRAM {id} packed");
                    assert_eq!(ufp, exp.get("unpacked_fp40").as_u64(), "V-ENGRAM {id} fp40");
                    assert_eq!(ubid, exp.get("unpacked_bid").as_u64(), "V-ENGRAM {id} bid");
                } else {
                    assert!(res.is_none(), "V-ENGRAM {id} expected BidOutOfRange");
                }
            }
            "poly_hash" => {
                let bytes = parse_u8_vec(inp.get("bytes"));
                let h = poly_hash_utf8(&bytes);
                assert_eq!(h, exp.get("hash").as_u64(), "V-ENGRAM {id} hash");
                assert_eq!(fp40(h), exp.get("fp40").as_u64(), "V-ENGRAM {id} fp40");
            }
            "rolling_hash" => {
                let bytes = parse_u8_vec(inp.get("bytes"));
                let w = inp.get("window").as_u64() as usize;
                let hashes = rolling_hashes_utf8(w, &bytes);
                assert_eq!(
                    hashes,
                    parse_u64_vec(exp.get("hashes")),
                    "V-ENGRAM {id} rolling"
                );
            }
            "winnow" => {
                let hashes = parse_u64_vec(inp.get("hashes"));
                let stride = inp.get("stride").as_u64() as usize;
                let sel = winnow(&hashes, stride);
                assert_eq!(
                    sel,
                    parse_u64_vec(exp.get("selected")),
                    "V-ENGRAM {id} winnow"
                );
            }
            "engram_blocks" => {
                let spans = engram_block_windows(
                    inp.get("T").as_u64(),
                    inp.get("S").as_u64(),
                    inp.get("Cb").as_u64(),
                    inp.get("ov").as_u64(),
                )
                .unwrap();
                let want: Vec<(u64, u64)> = exp
                    .get("spans")
                    .as_arr()
                    .iter()
                    .map(|p| {
                        let a = p.as_arr();
                        (a[0].as_u64(), a[1].as_u64())
                    })
                    .collect();
                assert_eq!(spans, want, "V-ENGRAM {id} engram_blocks");
            }
            "tokens" => {
                let bytes = parse_u8_vec(inp.get("bytes"));
                let trailing = inp.get("trailing").as_u64() as usize;
                let spans = word_token_spans(&bytes);
                let got_starts: Vec<usize> = spans.iter().map(|&(s, _)| s).collect();
                let got_words: Vec<Vec<u8>> = spans
                    .iter()
                    .map(|&(s, len)| bytes[s..s + len].to_vec())
                    .collect();
                let got_idents = extract_code_identifiers(&bytes, trailing);
                let got_defs = extract_def_sites(&bytes);

                let want_starts = parse_usize_vec(exp.get("word_starts"));
                let want_words: Vec<Vec<u8>> = exp
                    .get("word_tokens")
                    .as_arr()
                    .iter()
                    .map(parse_u8_vec)
                    .collect();
                let want_idents: Vec<Vec<u8>> = exp
                    .get("code_idents")
                    .as_arr()
                    .iter()
                    .map(parse_u8_vec)
                    .collect();
                let want_defs: Vec<Vec<u8>> = exp
                    .get("def_sites")
                    .as_arr()
                    .iter()
                    .map(parse_u8_vec)
                    .collect();

                assert_eq!(got_starts, want_starts, "V-ENGRAM {id} word_starts");
                assert_eq!(got_words, want_words, "V-ENGRAM {id} word_tokens");
                assert_eq!(got_idents, want_idents, "V-ENGRAM {id} code_idents");
                assert_eq!(got_defs, want_defs, "V-ENGRAM {id} def_sites");
            }
            "index_seal" => {
                let ws = parse_usize_vec(inp.get("window_sizes"));
                let stride = inp.get("winnow_stride").as_u64() as usize;
                let mut pairs: Vec<(u64, u64)> = Vec::new();
                let mut defs: Vec<(u64, u64)> = Vec::new();
                let mut max_bid_plus_1 = 0u64;
                let mut bid_oob = false;
                for blk in inp.get("blocks").as_arr() {
                    let bid = blk.get("bid").as_u64();
                    if bid >= (1u64 << 24) {
                        bid_oob = true;
                    }
                    if bid + 1 > max_bid_plus_1 {
                        max_bid_plus_1 = bid + 1;
                    }
                    let data = parse_u8_vec(blk.get("bytes"));
                    index_block_postings(&data, bid, &ws, stride, &mut pairs, &mut defs);
                }
                let sealed = if bid_oob {
                    None
                } else {
                    seal_postings(&pairs, max_bid_plus_1)
                };
                if exp.get("ok").as_bool() {
                    let entries = sealed.unwrap_or_else(|| panic!("V-ENGRAM {id} expected ok"));
                    assert_eq!(
                        entries,
                        parse_u64_vec(exp.get("entries")),
                        "V-ENGRAM {id} entries"
                    );
                    assert_eq!(
                        max_bid_plus_1,
                        exp.get("num_blocks").as_u64(),
                        "V-ENGRAM {id} num_blocks"
                    );
                } else {
                    assert!(sealed.is_none(), "V-ENGRAM {id} expected BidOutOfRange");
                }
            }
            "query_scores" => {
                let ws = parse_usize_vec(inp.get("window_sizes"));
                let stride = inp.get("winnow_stride").as_u64() as usize;
                let query = parse_u8_vec(inp.get("query"));
                let top_k = inp.get("top_k").as_u64() as usize;
                let mut pairs: Vec<(u64, u64)> = Vec::new();
                let mut defs: Vec<(u64, u64)> = Vec::new();
                let mut num_blocks = 0u64;
                for blk in inp.get("blocks").as_arr() {
                    let bid = blk.get("bid").as_u64();
                    num_blocks = num_blocks.max(bid + 1);
                    let data = parse_u8_vec(blk.get("bytes"));
                    index_block_postings(&data, bid, &ws, stride, &mut pairs, &mut defs);
                }
                let sealed = seal_postings(&pairs, num_blocks).unwrap();
                let ranked = query_sealed_postings_canonical(
                    &sealed,
                    num_blocks as usize,
                    &query,
                    &ws,
                    &defs,
                    Some(top_k),
                );
                let got_bids: Vec<u64> = ranked.iter().map(|&(b, _)| b).collect();
                assert_eq!(
                    got_bids,
                    parse_u64_vec(exp.get("ranked_bids")),
                    "V-ENGRAM {id} bids"
                );
                let want_scores = exp.get("scores").as_arr();
                assert_eq!(ranked.len(), want_scores.len(), "V-ENGRAM {id} scores len");
                for ((gb, gs), ws_obj) in ranked.iter().zip(want_scores.iter()) {
                    assert_eq!(*gb, ws_obj.get("bid").as_u64(), "V-ENGRAM {id} score bid");
                    let want_f = parse_hex_f64(ws_obj.get("score_bits").as_str());
                    assert!(
                        (*gs - want_f).abs() <= 1e-12,
                        "V-ENGRAM {id} score mismatch: {gs} vs {want_f}"
                    );
                }
            }
            other => panic!("unexpected V-ENGRAM op {other:?}"),
        }
    }
}

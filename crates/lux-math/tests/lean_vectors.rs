//! Conformance test suite verifying bit-for-bit equality with the Lean-generated vector JSONs:
//! - `D:/works/lux-formal/vectors/v_f16.json` (`V-F16`: 523 cases)
//! - `D:/works/lux-formal/vectors/v_k8v4.json` (`V-K8V4`: 508 cases)
//!
//! Zero external crates (pure stdlib minimal JSON parser).

use std::collections::BTreeMap;
use std::path::Path;

use lux_math::float_bits::{
    bf16_bits_to_f32_bits, f16_bits_to_f32_bits, f32_bits_to_bf16_bits, f32_bits_to_f16_bits,
    round_ties_even_rat,
};
use lux_math::k8v4::{
    quant_row_i4_bits, quant_row_i8_bits, quantize_kv_row_bits, KvQuantFmt, QuantCodes,
};
use lux_verified_core::quant_pack::{pack_i4, unpack_i4};

// ---- Minimal zero-dependency RFC 8259 JSON parser for test vectors ----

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
            other => panic!("expected JSON integer, got {other:?}"),
        }
    }

    fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            other => panic!("expected JSON bool, got {other:?}"),
        }
    }

    fn get(&self, key: &str) -> &JsonVal {
        self.as_obj()
            .get(key)
            .unwrap_or_else(|| panic!("missing JSON key {key:?}"))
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
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, ch: u8) {
        self.skip_ws();
        assert_eq!(
            self.bytes.get(self.pos).copied(),
            Some(ch),
            "expected '{}' at pos {}",
            ch as char,
            self.pos
        );
        self.pos += 1;
    }

    fn parse_val(&mut self) -> JsonVal {
        match self.peek().expect("unexpected EOF") {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => JsonVal::Str(self.parse_str()),
            b't' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 4], b"true");
                self.pos += 4;
                JsonVal::Bool(true)
            }
            b'f' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 5], b"false");
                self.pos += 5;
                JsonVal::Bool(false)
            }
            b'n' => {
                assert_eq!(&self.bytes[self.pos..self.pos + 4], b"null");
                self.pos += 4;
                JsonVal::Null
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            other => panic!("unexpected byte {} at pos {}", other as char, self.pos),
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
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .expect("utf8 hex");
                            let code = u32::from_str_radix(hex, 16).expect("valid hex");
                            self.pos += 4;
                            s.push(char::from_u32(code).expect("valid char"));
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
        let slice = std::str::from_utf8(&self.bytes[start..self.pos]).expect("utf8 num");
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

fn parse_hex_u16(s: &str) -> u16 {
    let hex = s.strip_prefix("0x").expect("0x prefix");
    u16::from_str_radix(hex, 16).expect("valid u16 hex")
}

fn parse_hex_u32(s: &str) -> u32 {
    let hex = s.strip_prefix("0x").expect("0x prefix");
    u32::from_str_radix(hex, 16).expect("valid u32 hex")
}

fn parse_u32_vec(v: &JsonVal) -> Vec<u32> {
    v.as_arr().iter().map(|e| parse_hex_u32(e.as_str())).collect()
}

fn parse_u16_vec(v: &JsonVal) -> Vec<u16> {
    v.as_arr().iter().map(|e| parse_hex_u16(e.as_str())).collect()
}

fn parse_i8_vec(v: &JsonVal) -> Vec<i8> {
    v.as_arr().iter().map(|e| e.as_i64() as i8).collect()
}

fn parse_u8_vec(v: &JsonVal) -> Vec<u8> {
    v.as_arr().iter().map(|e| e.as_i64() as u8).collect()
}

#[test]
fn conform_v_f16_all_lean_vectors() {
    let path = Path::new("D:/works/lux-formal/vectors/v_f16.json");
    if !path.exists() {
        // Fallback embedded edge checks when lux-formal is not mounted.
        assert_eq!(f32_bits_to_f16_bits(0x3F80_1000), 0x3C00);
        assert_eq!(f32_bits_to_f16_bits(0x3F80_3000), 0x3C02);
        assert_eq!(f32_bits_to_f16_bits(0x477F_F000), 0x7C00);
        assert_eq!(f32_bits_to_bf16_bits(0x3F80_8000), 0x3F80);
        assert_eq!(f32_bits_to_bf16_bits(0x3F81_8000), 0x3F82);
        return;
    }

    let raw = std::fs::read_to_string(path).expect("read v_f16.json");
    let root = JsonParser::new(&raw).parse_val();
    let cases = root.get("cases").as_arr();
    assert_eq!(cases.len(), 523, "expected 523 V-F16 cases");

    let mut checked = 0usize;
    for case in cases {
        let id = case.get("id").as_str();
        let op = case.get("op").as_str();
        let inp = case.get("input");
        let exp = case.get("out_fixed");
        match op {
            "f32_to_f16" => {
                let x = parse_hex_u32(inp.get("f32_bits").as_str());
                let want = parse_hex_u16(exp.get("f16_bits").as_str());
                let got = f32_bits_to_f16_bits(x);
                assert_eq!(got, want, "V-F16 {id} f32_to_f16({x:#010x})");
            }
            "f16_to_f32" => {
                let h = parse_hex_u16(inp.get("f16_bits").as_str());
                let want = parse_hex_u32(exp.get("f32_bits").as_str());
                let got = f16_bits_to_f32_bits(h);
                assert_eq!(got, want, "V-F16 {id} f16_to_f32({h:#06x})");
            }
            "f32_to_bf16" => {
                let x = parse_hex_u32(inp.get("f32_bits").as_str());
                let want = parse_hex_u16(exp.get("bf16_bits").as_str());
                let got = f32_bits_to_bf16_bits(x);
                assert_eq!(got, want, "V-F16 {id} f32_to_bf16({x:#010x})");
            }
            "bf16_to_f32" => {
                let b = parse_hex_u16(inp.get("bf16_bits").as_str());
                let want = parse_hex_u32(exp.get("f32_bits").as_str());
                let got = bf16_bits_to_f32_bits(b);
                assert_eq!(got, want, "V-F16 {id} bf16_to_f32({b:#06x})");
            }
            "rne_int" => {
                let num = inp.get("num").as_i64();
                let den = inp.get("den").as_i64() as u64;
                let want = exp.get("rounded").as_i64();
                let got = round_ties_even_rat(num, den).expect("valid den");
                assert_eq!(got, want, "V-F16 {id} rne_int({num}/{den})");
            }
            other => panic!("unexpected V-F16 op {other:?}"),
        }
        checked += 1;
    }
    assert_eq!(checked, 523);
}

#[test]
fn conform_v_k8v4_all_lean_vectors() {
    let path = Path::new("D:/works/lux-formal/vectors/v_k8v4.json");
    if !path.exists() {
        // Fallback embedded edge checks when lux-formal is not mounted.
        assert_eq!(pack_i4(&[-7, 7, 1, -1]), Some(vec![241, 121]));
        let (c, s) = quant_row_i8_bits(&[0x3080_0000, 0xB080_0000], 2).unwrap();
        assert_eq!(c, vec![0, 0]);
        assert_eq!(s, vec![0x0000]);
        return;
    }

    let raw = std::fs::read_to_string(path).expect("read v_k8v4.json");
    let root = JsonParser::new(&raw).parse_val();
    let cases = root.get("cases").as_arr();
    assert_eq!(cases.len(), 508, "expected 508 V-K8V4 cases");

    let mut checked = 0usize;
    for case in cases {
        let id = case.get("id").as_str();
        let op = case.get("op").as_str();
        let inp = case.get("input");
        let exp = case.get("out_fixed");
        match op {
            "quant_i8" => {
                let g = inp.get("group_size").as_i64() as usize;
                let row = parse_u32_vec(inp.get("row"));
                let want_ok = exp.get("ok").as_bool();
                let res = quant_row_i8_bits(&row, g);
                if want_ok {
                    let (codes, scales) = res.unwrap_or_else(|e| panic!("V-K8V4 {id} err: {e}"));
                    assert_eq!(codes, parse_i8_vec(exp.get("codes")), "V-K8V4 {id} codes");
                    assert_eq!(scales, parse_u16_vec(exp.get("scales")), "V-K8V4 {id} scales");
                } else {
                    assert!(res.is_err(), "V-K8V4 {id} expected error, got {res:?}");
                }
            }
            "quant_i4" => {
                let g = inp.get("group_size").as_i64() as usize;
                let row = parse_u32_vec(inp.get("row"));
                let want_ok = exp.get("ok").as_bool();
                let res = quant_row_i4_bits(&row, g);
                if want_ok {
                    let (packed, scales) = res.unwrap_or_else(|e| panic!("V-K8V4 {id} err: {e}"));
                    assert_eq!(packed, parse_u8_vec(exp.get("packed")), "V-K8V4 {id} packed");
                    assert_eq!(scales, parse_u16_vec(exp.get("scales")), "V-K8V4 {id} scales");
                } else {
                    assert!(res.is_err(), "V-K8V4 {id} expected error, got {res:?}");
                }
            }
            "pack_i4" => {
                let codes = parse_i8_vec(inp.get("codes"));
                let packed = pack_i4(&codes).expect("valid pack_i4");
                let unpacked = unpack_i4(&packed).expect("valid unpack_i4");
                assert_eq!(packed, parse_u8_vec(exp.get("packed")), "V-K8V4 {id} pack_i4");
                assert_eq!(
                    unpacked,
                    parse_i8_vec(exp.get("unpacked")),
                    "V-K8V4 {id} unpack_i4"
                );
            }
            "quantize_kv" => {
                let fmt = KvQuantFmt::parse(inp.get("fmt").as_str()).expect("valid fmt");
                let g = inp.get("group_size").as_i64() as usize;
                let k = parse_u32_vec(inp.get("k"));
                let v = parse_u32_vec(inp.get("v"));
                let want_ok = exp.get("ok").as_bool();
                let res = quantize_kv_row_bits(fmt, g, &k, &v);
                if want_ok {
                    let qrow = res.unwrap_or_else(|e| panic!("V-K8V4 {id} err: {e}"));
                    assert_eq!(
                        qrow.eff_group_size,
                        exp.get("eff_g").as_i64() as usize,
                        "V-K8V4 {id} eff_g"
                    );
                    assert_eq!(
                        qrow.k_scales_f16,
                        parse_u16_vec(exp.get("k_scales")),
                        "V-K8V4 {id} k_scales"
                    );
                    assert_eq!(
                        qrow.v_scales_f16,
                        parse_u16_vec(exp.get("v_scales")),
                        "V-K8V4 {id} v_scales"
                    );
                    match &qrow.k_codes {
                        QuantCodes::I8(c) => {
                            assert_eq!(c, &parse_i8_vec(exp.get("k_codes")), "V-K8V4 {id} k_codes");
                        }
                        QuantCodes::PackedI4(b) => {
                            assert_eq!(b, &parse_u8_vec(exp.get("k_codes")), "V-K8V4 {id} k_codes");
                        }
                    }
                    match &qrow.v_codes {
                        QuantCodes::I8(c) => {
                            assert_eq!(c, &parse_i8_vec(exp.get("v_codes")), "V-K8V4 {id} v_codes");
                        }
                        QuantCodes::PackedI4(b) => {
                            assert_eq!(b, &parse_u8_vec(exp.get("v_codes")), "V-K8V4 {id} v_codes");
                        }
                    }
                } else {
                    assert!(res.is_err(), "V-K8V4 {id} expected error, got {res:?}");
                }
            }
            other => panic!("unexpected V-K8V4 op {other:?}"),
        }
        checked += 1;
    }
    assert_eq!(checked, 508);
}

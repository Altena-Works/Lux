//! Model profiles, architectural classification, and zero-dependency HF `config.json` parser.
//!
//! Mirrors `src/photon_r/retrofit/config.py` and adds explicit `ArchKind` classification and
//! `has_qk_norm` detection across all 5 supported Lux model families:
//! - `Qwen35Hybrid` (Qwen3.5 3:1 Gated DeltaNet + Gated Full Attention, QK-Norm, zero-centered RMSNorm)
//! - `Qwen25Dense` (Qwen2.5 / Llama standard dense GQA, no QK-Norm by default)
//! - `Inkling2LoopMoE` (Looped hybrid SWA/Global Sparse MoE, NoPE + value norm)
//! - `Qwen38FlashNext` (Qwen3.8-FN 3:1 GDN + QSA Sparse Indexer + MoE + 4x HC)
//! - `DeepSeekMLA` (DeepSeek Multi-Head Latent Attention + YaRN + Sparse MoE)

use std::collections::{BTreeMap, BTreeSet};

use lux_math::rope::RoPESpec;

use crate::ModelError;

/// Minimal zero-dependency JSON AST used for HF `config.json` and Safetensors headers.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        self.as_f64().and_then(|n| {
            if n.is_finite() && n >= (i64::MIN as f64) && n <= (i64::MAX as f64) {
                Some(n as i64)
            } else {
                None
            }
        })
    }

    pub fn as_u64(&self) -> Option<u64> {
        self.as_f64().and_then(|n| {
            if n.is_finite() && n >= 0.0 && n <= (u64::MAX as f64) {
                Some(n as u64)
            } else {
                None
            }
        })
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()?.get(key)
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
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

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn expect(&mut self, expected: u8) -> Result<(), ModelError> {
        match self.bump() {
            Some(b) if b == expected => Ok(()),
            _ => Err(ModelError::JsonParse(format!(
                "expected '{}' at byte offset {}",
                expected as char, self.pos
            ))),
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, ModelError> {
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(ModelError::JsonParse("unexpected end of JSON input".into()));
        };
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(ModelError::JsonParse(format!(
                "unexpected byte '{}' at offset {}",
                b as char, self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, ModelError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(ModelError::JsonParse(format!(
                "invalid literal at offset {}",
                self.pos
            )))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ModelError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(ModelError::JsonParse("truncated \\uXXXX escape".into()));
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| ModelError::JsonParse("invalid UTF-8 in \\u escape".into()))?;
        let val = u16::from_str_radix(s, 16)
            .map_err(|_| ModelError::JsonParse(format!("invalid hex escape '\\u{s}'")))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, ModelError> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(esc) = self.bump() else {
                    return Err(ModelError::JsonParse("unterminated string escape".into()));
                };
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate: must be followed by \uXXXX low surrogate
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err(ModelError::JsonParse(
                                    "unpaired UTF-16 high surrogate".into(),
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(ModelError::JsonParse(
                                    "invalid UTF-16 low surrogate".into(),
                                ));
                            }
                            let cp = 0x10000
                                + ((u32::from(code) - 0xD800) << 10)
                                + (u32::from(low) - 0xDC00);
                            let ch = char::from_u32(cp).ok_or_else(|| {
                                ModelError::JsonParse("invalid Unicode code point".into())
                            })?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                                ModelError::JsonParse("invalid Unicode scalar value".into())
                            })?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(ModelError::JsonParse(format!(
                            "unknown escape '\\{}' at offset {}",
                            esc as char, self.pos
                        )));
                    }
                }
            } else if b < 0x20 {
                return Err(ModelError::JsonParse(format!(
                    "unescaped control character 0x{b:02x} at offset {}",
                    self.pos
                )));
            } else {
                // Fast scan until next quote, backslash, or control byte
                let start = self.pos;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c == b'"' || c == b'\\' || c < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| ModelError::JsonParse("invalid UTF-8 inside JSON string".into()))?;
                out.push_str(slice);
            }
        }
        Err(ModelError::JsonParse("unterminated JSON string".into()))
    }

    fn parse_number(&mut self) -> Result<JsonValue, ModelError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(ModelError::JsonParse(format!(
                    "invalid number at offset {start}"
                )));
            }
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(ModelError::JsonParse(format!(
                    "missing fractional digits at offset {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(ModelError::JsonParse(format!(
                    "missing exponent digits at offset {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| ModelError::JsonParse("invalid UTF-8 in number".into()))?;
        let n: f64 = s
            .parse()
            .map_err(|_| ModelError::JsonParse(format!("failed to parse number '{s}'")))?;
        if !n.is_finite() {
            return Err(ModelError::JsonParse(format!("non-finite number '{s}'")));
        }
        Ok(JsonValue::Number(n))
    }

    fn parse_array(&mut self) -> Result<JsonValue, ModelError> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(ModelError::JsonParse(format!(
                        "expected ',' or ']' in array at offset {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, ModelError> {
        self.expect(b'{')?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect(b':')?;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(ModelError::JsonParse(format!(
                        "expected ',' or '}}' in object at offset {}",
                        self.pos
                    )));
                }
            }
        }
    }
}

/// Parses a JSON string into [`JsonValue`] with zero external dependencies.
pub fn parse_json(input: &str) -> Result<JsonValue, ModelError> {
    let mut parser = JsonParser::new(input);
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(ModelError::JsonParse(format!(
            "trailing characters at byte offset {}",
            parser.pos
        )));
    }
    Ok(val)
}

/// Architectural family classification for Lux v1.0 models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchKind {
    Qwen35Hybrid,
    Qwen25Dense,
    Inkling2LoopMoE,
    Qwen38FlashNext,
    DeepSeekMLA,
}

/// Per-layer attention mechanism kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    FullAttention,
    LinearAttention,
    SlidingAttention,
    MlaSparse,
    QsaSparse,
}

impl LayerKind {
    pub fn is_kv_source(self) -> bool {
        matches!(
            self,
            Self::FullAttention | Self::MlaSparse | Self::QsaSparse
        )
    }
}

/// Looped Transformer virtual-depth schedule (e.g. Inkling-2-Mini: 6 + 3x12 + 6 = 48 logical layers).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopedLayerSchedule {
    pub physical_layers: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
}

impl LoopedLayerSchedule {
    pub fn core_length(&self) -> usize {
        self.core_end.saturating_sub(self.core_start)
    }

    pub fn logical_layer_count(&self) -> usize {
        let core_len = self.core_length();
        if self.num_passes <= 1 || core_len == 0 {
            return self.physical_layers;
        }
        let prelude = self.core_start;
        let coda = self.physical_layers.saturating_sub(self.core_end);
        prelude + self.num_passes * core_len + coda
    }

    pub fn execution_order(&self) -> Vec<usize> {
        let core_len = self.core_length();
        if self.num_passes <= 1 || core_len == 0 {
            return (0..self.physical_layers).collect();
        }
        let mut order = Vec::with_capacity(self.logical_layer_count());
        order.extend(0..self.core_start);
        for _ in 0..self.num_passes {
            order.extend(self.core_start..self.core_end);
        }
        order.extend(self.core_end..self.physical_layers);
        order
    }

    pub fn unroll_layer_types(&self, physical_layer_types: &[LayerKind]) -> Vec<LayerKind> {
        self.execution_order()
            .into_iter()
            .map(|p| physical_layer_types[p])
            .collect()
    }
}

/// Sparse Mixture-of-Experts architectural metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct MoEProfile {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub num_shared_experts: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub route_scale: f64,
}

/// Complete architectural geometry for Lux v1.0 inference & KV engines.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelProfile {
    pub name: String,
    pub arch: ArchKind,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub layer_types: Vec<LayerKind>,
    pub kv_source_layers: Vec<usize>,
    pub has_qk_norm: bool,
    pub has_gated_q: bool,
    pub zero_centered_rmsnorm: bool,
    pub has_attn_sink: bool,
    pub sliding_window: usize,
    pub yarn_factor: Option<f64>,
    pub yarn_original_max_pos: Option<usize>,
    pub yarn_beta_fast: f64,
    pub yarn_beta_slow: f64,
    pub sparse_index_topk: Option<usize>,
    pub sparse_block_size: usize,
    pub hc_mult: usize,
    pub loop_schedule: Option<LoopedLayerSchedule>,
    pub moe: Option<MoEProfile>,
    pub use_value_norm: bool,
    pub qk_l2_clip: Option<f64>,
    pub log_scaling_alpha: Option<f64>,
    pub log_scaling_n_floor: Option<usize>,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
}

impl ModelProfile {
    pub fn nope_dim(&self) -> usize {
        self.head_dim.saturating_sub(self.rotary_dim)
    }

    pub fn gqa_group_size(&self) -> usize {
        self.num_attention_heads
            .checked_div(self.num_key_value_heads)
            .unwrap_or(0)
    }

    pub fn is_looped(&self) -> bool {
        self.loop_schedule
            .as_ref()
            .is_some_and(|s| s.num_passes > 1)
    }

    pub fn is_moe(&self) -> bool {
        self.moe.as_ref().is_some_and(|m| m.num_experts > 1)
    }

    pub fn logical_num_layers(&self) -> usize {
        self.loop_schedule
            .as_ref()
            .map_or(self.num_hidden_layers, LoopedLayerSchedule::logical_layer_count)
    }

    pub fn full_attention_layers(&self) -> Vec<usize> {
        self.layer_types
            .iter()
            .enumerate()
            .filter_map(|(i, k)| k.is_kv_source().then_some(i))
            .collect()
    }

    pub fn rope_spec(&self) -> Result<RoPESpec, ModelError> {
        let spec = match (self.yarn_factor, self.yarn_original_max_pos) {
            (Some(factor), Some(orig_max)) => RoPESpec::with_yarn(
                self.head_dim,
                self.rotary_dim,
                self.rope_theta,
                factor,
                orig_max,
                self.yarn_beta_fast,
                self.yarn_beta_slow,
            )?,
            _ => RoPESpec::new(self.head_dim, self.rotary_dim, self.rope_theta)?,
        };
        Ok(spec)
    }
}

/// Detects whether the model uses per-head QK-Norm (`q_norm` / `k_norm`) from HF `config.json`.
pub fn detect_has_qk_norm(cfg: &JsonValue, arch: ArchKind, model_type: &str) -> bool {
    for key in ["qk_norm", "use_qk_norm", "has_qk_norm"] {
        if let Some(b) = cfg.get(key).and_then(JsonValue::as_bool) {
            return b;
        }
    }
    match arch {
        ArchKind::Qwen35Hybrid | ArchKind::Qwen38FlashNext | ArchKind::Inkling2LoopMoE => true,
        ArchKind::DeepSeekMLA => false,
        ArchKind::Qwen25Dense => {
            // Qwen3 dense models have QK-Norm, whereas Qwen2 / Qwen2.5 / Llama do not.
            model_type.contains("qwen3")
        }
    }
}

/// Detects `has_qk_norm` directly from a checkpoint's tensor name list (e.g., Safetensors/GGUF).
pub fn detect_has_qk_norm_from_tensors<'a>(
    tensor_names: impl IntoIterator<Item = &'a str>,
) -> bool {
    tensor_names
        .into_iter()
        .any(|n| n.contains(".q_norm.") || n.contains(".attn_q_norm."))
}

/// Auto-introspects a HuggingFace `config.json` string into a [`ModelProfile`].
pub fn profile_from_hf_config_json(json_str: &str) -> Result<ModelProfile, ModelError> {
    let root = parse_json(json_str)?;
    let cfg = root.get("text_config").unwrap_or(&root);

    let n_layers = cfg
        .get("num_hidden_layers")
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| ModelError::InvalidConfig("missing 'num_hidden_layers'".into()))?;
    let hidden = cfg
        .get("hidden_size")
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| ModelError::InvalidConfig("missing 'hidden_size'".into()))?;
    let n_q = cfg
        .get("num_attention_heads")
        .and_then(JsonValue::as_usize)
        .ok_or_else(|| ModelError::InvalidConfig("missing 'num_attention_heads'".into()))?;
    if n_layers == 0 || hidden == 0 || n_q == 0 {
        return Err(ModelError::InvalidConfig(
            "num_hidden_layers, hidden_size, and num_attention_heads must be > 0".into(),
        ));
    }

    let vocab_size = cfg
        .get("vocab_size")
        .and_then(JsonValue::as_usize)
        .unwrap_or(151_936);
    let intermediate_size = cfg
        .get("intermediate_size")
        .and_then(JsonValue::as_usize)
        .unwrap_or(hidden * 4);
    let mut n_kv = cfg
        .get("num_key_value_heads")
        .and_then(JsonValue::as_usize)
        .unwrap_or(n_q);
    let mut head_dim = cfg
        .get("head_dim")
        .and_then(JsonValue::as_usize)
        .unwrap_or(hidden / n_q);

    let model_type = cfg
        .get("model_type")
        .and_then(JsonValue::as_str)
        .or_else(|| root.get("model_type").and_then(JsonValue::as_str))
        .unwrap_or("")
        .to_ascii_lowercase();

    let is_deepseek_mla = (cfg.get("kv_lora_rank").is_some()
        && cfg.get("qk_nope_head_dim").is_some()
        && cfg.get("qk_rope_head_dim").is_some())
        || model_type.contains("deepseek");
    if is_deepseek_mla {
        if let (Some(d_nope), Some(d_rope)) = (
            cfg.get("qk_nope_head_dim").and_then(JsonValue::as_usize),
            cfg.get("qk_rope_head_dim").and_then(JsonValue::as_usize),
        ) {
            head_dim = d_nope + d_rope;
            n_kv = n_q;
        }
    }

    let is_inkling_nope = model_type.contains("inkling")
        || (cfg.get("d_rel").is_some()
            && cfg.get("rope_parameters").is_none()
            && cfg.get("rope_theta").is_none());

    let rope_params = cfg
        .get("rope_parameters")
        .or_else(|| cfg.get("rope_scaling"));

    let partial = rope_params
        .and_then(|rp| rp.get("partial_rotary_factor"))
        .and_then(JsonValue::as_f64)
        .or_else(|| {
            cfg.get("partial_rotary_factor")
                .and_then(JsonValue::as_f64)
        })
        .unwrap_or(if is_inkling_nope { 0.0 } else { 1.0 });

    let rotary_dim = if is_deepseek_mla {
        cfg.get("qk_rope_head_dim")
            .and_then(JsonValue::as_usize)
            .unwrap_or(64)
    } else if is_inkling_nope {
        0
    } else {
        ((head_dim as f64) * partial).round() as usize
    };

    let rope_theta = cfg
        .get("rope_theta")
        .and_then(JsonValue::as_f64)
        .or_else(|| {
            rope_params
                .and_then(|rp| rp.get("rope_theta"))
                .and_then(JsonValue::as_f64)
        })
        .unwrap_or(10_000_000.0);

    let rms_norm_eps = cfg
        .get("rms_norm_eps")
        .and_then(JsonValue::as_f64)
        .unwrap_or(1e-6) as f32;

    let max_pos = cfg
        .get("max_position_embeddings")
        .and_then(JsonValue::as_usize)
        .or_else(|| cfg.get("model_max_length").and_then(JsonValue::as_usize))
        .unwrap_or(32_768);

    // YaRN scaling metadata
    let yarn_factor = rope_params
        .and_then(|rp| rp.get("factor"))
        .and_then(JsonValue::as_f64);
    let yarn_original_max_pos = rope_params
        .and_then(|rp| {
            rp.get("original_max_position_embeddings")
                .or_else(|| rp.get("original_max_pos"))
        })
        .and_then(JsonValue::as_usize);
    let yarn_beta_fast = rope_params
        .and_then(|rp| rp.get("beta_fast"))
        .and_then(JsonValue::as_f64)
        .unwrap_or(32.0);
    let yarn_beta_slow = rope_params
        .and_then(|rp| rp.get("beta_slow"))
        .and_then(JsonValue::as_f64)
        .unwrap_or(1.0);

    // 1. Detect QSA / Sparse Indexer
    let idx_budget = cfg
        .get("indexer_budget")
        .and_then(JsonValue::as_usize)
        .or_else(|| cfg.get("index_topk").and_then(JsonValue::as_usize));
    let idx_blk = cfg
        .get("indexer_compress_ratio")
        .and_then(JsonValue::as_usize)
        .or_else(|| cfg.get("sparse_block_size").and_then(JsonValue::as_usize))
        .unwrap_or(8);

    let global_kind = if is_deepseek_mla {
        LayerKind::MlaSparse
    } else if idx_budget.is_some_and(|b| b > 0) {
        LayerKind::QsaSparse
    } else {
        LayerKind::FullAttention
    };

    // 2. Physical layer types
    let raw_types = cfg.get("layer_types").and_then(JsonValue::as_array);
    let local_layer_ids = cfg.get("local_layer_ids").and_then(JsonValue::as_array);
    let phys_types: Vec<LayerKind> = if let Some(arr) = raw_types.filter(|a| a.len() == n_layers) {
        arr.iter()
            .map(|v| match v.as_str().unwrap_or("") {
                "full_attention" => global_kind,
                "sliding_attention" | "hybrid_sliding" => LayerKind::SlidingAttention,
                "linear_attention" => LayerKind::LinearAttention,
                "mla_sparse" => LayerKind::MlaSparse,
                "qsa_sparse" => LayerKind::QsaSparse,
                _ => global_kind,
            })
            .collect()
    } else if let Some(loc_arr) = local_layer_ids {
        let loc_set: BTreeSet<usize> = loc_arr.iter().filter_map(JsonValue::as_usize).collect();
        (0..n_layers)
            .map(|i| {
                if loc_set.contains(&i) {
                    LayerKind::SlidingAttention
                } else {
                    global_kind
                }
            })
            .collect()
    } else if let Some(iv) = cfg
        .get("full_attention_interval")
        .and_then(JsonValue::as_usize)
        .filter(|&iv| iv > 1)
    {
        (0..n_layers)
            .map(|i| {
                if (i + 1) % iv == 0 {
                    global_kind
                } else {
                    LayerKind::LinearAttention
                }
            })
            .collect()
    } else {
        vec![global_kind; n_layers]
    };

    // 3. Looped Transformer schedule
    let loop_schedule = if let Some(lc) = cfg.get("loop_config").filter(|v| v.as_object().is_some())
    {
        let num_passes = lc
            .get("num_passes")
            .and_then(JsonValue::as_usize)
            .unwrap_or(1);
        if num_passes > 1 {
            Some(LoopedLayerSchedule {
                physical_layers: n_layers,
                core_start: lc
                    .get("core_start")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(0),
                core_end: lc
                    .get("core_end")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(n_layers),
                num_passes,
                gate_rank: lc
                    .get("gate_rank")
                    .and_then(JsonValue::as_usize)
                    .unwrap_or(0),
                is_varloop: lc
                    .get("is_varloop")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false),
            })
        } else {
            None
        }
    } else {
        let num_loops = cfg
            .get("loop_num_passes")
            .or_else(|| cfg.get("num_loops"))
            .or_else(|| cfg.get("recurrent_depth"))
            .and_then(JsonValue::as_usize);
        if let Some(np) = num_loops.filter(|&np| np > 1) {
            let core_start = cfg
                .get("loop_layer_index_start")
                .or_else(|| cfg.get("loop_start_layer"))
                .or_else(|| cfg.get("prelude_layers"))
                .and_then(JsonValue::as_usize)
                .unwrap_or(0);
            let core_end = cfg
                .get("loop_layer_index_end")
                .or_else(|| cfg.get("loop_end_layer"))
                .and_then(JsonValue::as_usize)
                .unwrap_or(n_layers);
            let gate_rank = cfg
                .get("loop_gate_rank")
                .and_then(JsonValue::as_usize)
                .unwrap_or(0);
            Some(LoopedLayerSchedule {
                physical_layers: n_layers,
                core_start,
                core_end,
                num_passes: np,
                gate_rank,
                is_varloop: false,
            })
        } else {
            None
        }
    };

    let layer_types = match &loop_schedule {
        Some(sched) => sched.unroll_layer_types(&phys_types),
        None => phys_types,
    };
    let kv_source_layers: Vec<usize> = layer_types
        .iter()
        .enumerate()
        .filter_map(|(i, k)| k.is_kv_source().then_some(i))
        .collect();

    // 4. Sparse MoE metadata
    let n_exp = cfg
        .get("num_experts")
        .or_else(|| cfg.get("n_routed_experts"))
        .or_else(|| cfg.get("num_local_experts"))
        .and_then(JsonValue::as_usize);
    let moe = if let Some(num_experts) = n_exp.filter(|&e| e > 1) {
        let shared_sz = cfg
            .get("shared_expert_intermediate_size")
            .and_then(JsonValue::as_usize)
            .unwrap_or(0);
        let n_shared = cfg
            .get("n_shared_experts")
            .and_then(JsonValue::as_usize)
            .unwrap_or(if shared_sz > 0 { 1 } else { 0 });
        Some(MoEProfile {
            num_experts,
            num_experts_per_tok: cfg
                .get("num_experts_per_tok")
                .and_then(JsonValue::as_usize)
                .unwrap_or(2),
            num_shared_experts: n_shared,
            moe_intermediate_size: cfg
                .get("moe_intermediate_size")
                .or_else(|| cfg.get("intermediate_size"))
                .and_then(JsonValue::as_usize)
                .unwrap_or(0),
            shared_expert_intermediate_size: shared_sz,
            route_scale: cfg
                .get("route_scale")
                .and_then(JsonValue::as_f64)
                .unwrap_or(1.0),
        })
    } else {
        None
    };

    // 5. Classify ArchKind
    let has_linear = layer_types.contains(&LayerKind::LinearAttention);
    let arch = if is_deepseek_mla {
        ArchKind::DeepSeekMLA
    } else if is_inkling_nope || loop_schedule.is_some() {
        ArchKind::Inkling2LoopMoE
    } else if idx_budget.is_some_and(|b| b > 0)
        || model_type.contains("qwen3_8")
        || model_type.contains("qwen38")
    {
        ArchKind::Qwen38FlashNext
    } else if model_type.contains("qwen3_5")
        || model_type.contains("qwen35")
        || has_linear
    {
        ArchKind::Qwen35Hybrid
    } else {
        ArchKind::Qwen25Dense
    };

    let has_qk_norm = detect_has_qk_norm(cfg, arch, &model_type);
    let has_gated_q = matches!(arch, ArchKind::Qwen35Hybrid | ArchKind::Qwen38FlashNext);
    let zero_centered_rmsnorm = matches!(arch, ArchKind::Qwen35Hybrid | ArchKind::Qwen38FlashNext);

    let hc_mult = cfg
        .get("hc_count")
        .or_else(|| cfg.get("hc_mult"))
        .and_then(JsonValue::as_usize)
        .unwrap_or(1);
    let sliding_window = cfg
        .get("sliding_window_size")
        .or_else(|| cfg.get("sliding_window"))
        .and_then(JsonValue::as_usize)
        .unwrap_or(128);
    let name = root
        .get("_name_or_path")
        .and_then(JsonValue::as_str)
        .or_else(|| cfg.get("model_type").and_then(JsonValue::as_str))
        .unwrap_or("unknown")
        .to_string();

    let linear_num_key_heads = cfg
        .get("linear_num_key_heads")
        .and_then(JsonValue::as_usize)
        .unwrap_or(n_kv);
    let linear_num_value_heads = cfg
        .get("linear_num_value_heads")
        .and_then(JsonValue::as_usize)
        .unwrap_or(n_q);
    let linear_key_head_dim = cfg
        .get("linear_key_head_dim")
        .and_then(JsonValue::as_usize)
        .unwrap_or(head_dim);
    let linear_value_head_dim = cfg
        .get("linear_value_head_dim")
        .and_then(JsonValue::as_usize)
        .unwrap_or(head_dim);
    let linear_conv_kernel_dim = cfg
        .get("linear_conv_kernel_dim")
        .and_then(JsonValue::as_usize)
        .unwrap_or(4);

    Ok(ModelProfile {
        name,
        arch,
        vocab_size,
        num_hidden_layers: n_layers,
        hidden_size: hidden,
        intermediate_size,
        num_attention_heads: n_q,
        num_key_value_heads: n_kv,
        head_dim,
        rotary_dim,
        rope_theta,
        rms_norm_eps,
        max_position_embeddings: max_pos,
        layer_types,
        kv_source_layers,
        has_qk_norm,
        has_gated_q,
        zero_centered_rmsnorm,
        has_attn_sink: is_inkling_nope || is_deepseek_mla,
        sliding_window,
        yarn_factor,
        yarn_original_max_pos,
        yarn_beta_fast,
        yarn_beta_slow,
        sparse_index_topk: idx_budget,
        sparse_block_size: idx_blk,
        hc_mult,
        loop_schedule,
        moe,
        use_value_norm: cfg
            .get("use_value_norm_no_gamma")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false),
        qk_l2_clip: cfg.get("qk_l2_clip_threshold").and_then(JsonValue::as_f64),
        log_scaling_alpha: cfg.get("log_scaling_alpha").and_then(JsonValue::as_f64),
        log_scaling_n_floor: cfg
            .get("log_scaling_n_floor")
            .and_then(JsonValue::as_usize),
        linear_num_key_heads,
        linear_num_value_heads,
        linear_key_head_dim,
        linear_value_head_dim,
        linear_conv_kernel_dim,
    })
}

//! Minimal zero-dependency deterministic JSON serializer for `lux-cli`.
#![forbid(unsafe_code)]

use std::fmt::Write as _;

/// Minimal JSON AST for deterministic pretty-printed CLI output.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Float(f64),
    Str(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    pub fn object<I, K>(entries: I) -> Self
    where
        I: IntoIterator<Item = (K, Json)>,
        K: Into<String>,
    {
        Self::Object(entries.into_iter().map(|(k, v)| (k.into(), v)).collect())
    }

    pub fn array<I>(items: I) -> Self
    where
        I: IntoIterator<Item = Json>,
    {
        Self::Array(items.into_iter().collect())
    }

    pub fn str(s: impl Into<String>) -> Self {
        Self::Str(s.into())
    }

    /// Formats the JSON value with 2-space indentation and deterministic key order.
    pub fn to_pretty_string(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(n) => {
                let _ = write!(out, "{n}");
            }
            Self::Uint(n) => {
                let _ = write!(out, "{n}");
            }
            Self::Float(x) => {
                if !x.is_finite() {
                    out.push_str("null");
                } else if x.fract() == 0.0 && x.abs() < 1e15 {
                    let _ = write!(out, "{x:.1}");
                } else {
                    let _ = write!(out, "{x}");
                }
            }
            Self::Str(s) => write_escaped_str(out, s),
            Self::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                let all_scalars = items.iter().all(Self::is_scalar);
                if all_scalars && items.len() <= 16 {
                    out.push('[');
                    for (idx, item) in items.iter().enumerate() {
                        if idx > 0 {
                            out.push_str(", ");
                        }
                        item.write_pretty(out, indent);
                    }
                    out.push(']');
                    return;
                }
                out.push_str("[\n");
                let child_indent = indent + 2;
                for (idx, item) in items.iter().enumerate() {
                    push_spaces(out, child_indent);
                    item.write_pretty(out, child_indent);
                    if idx + 1 < items.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_spaces(out, indent);
                out.push(']');
            }
            Self::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                let child_indent = indent + 2;
                for (idx, (k, v)) in entries.iter().enumerate() {
                    push_spaces(out, child_indent);
                    write_escaped_str(out, k);
                    out.push_str(": ");
                    v.write_pretty(out, child_indent);
                    if idx + 1 < entries.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_spaces(out, indent);
                out.push('}');
            }
        }
    }

    fn is_scalar(&self) -> bool {
        matches!(
            self,
            Self::Null | Self::Bool(_) | Self::Int(_) | Self::Uint(_) | Self::Float(_) | Self::Str(_)
        )
    }
}

fn push_spaces(out: &mut String, count: usize) {
    for _ in 0..count {
        out.push(' ');
    }
}

fn write_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use lux_model::profile::parse_json;

    #[test]
    fn roundtrips_through_lux_model_json_parser() {
        let doc = Json::object([
            ("str", Json::str("line1\n\"quoted\"\\path")),
            ("num", Json::Uint(42)),
            ("neg", Json::Int(-7)),
            ("flt", Json::Float(3.25)),
            ("nan_guard", Json::Float(f64::NAN)),
            ("flag", Json::Bool(true)),
            ("none", Json::Null),
            ("arr", Json::array([Json::Uint(1), Json::Uint(2)])),
        ]);
        let rendered = doc.to_pretty_string();
        let parsed = parse_json(&rendered).expect("rendered JSON must parse cleanly");
        assert_eq!(parsed.get("num").and_then(|v| v.as_u64()), Some(42));
        assert_eq!(parsed.get("neg").and_then(|v| v.as_i64()), Some(-7));
        assert_eq!(parsed.get("flag").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(
            parsed.get("str").and_then(|v| v.as_str()),
            Some("line1\n\"quoted\"\\path")
        );
    }
}

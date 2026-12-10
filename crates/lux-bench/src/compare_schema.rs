//! Typed Benchmark Comparison Schema (`ComparePayload`, `CompareRow`, `EfficiencyRow`)
//! with deterministic zero-dependency JSON serialization and deserialization
//! (`src/photon_r/benchmarks/compare_schema.py`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use lux_model::profile::{parse_json, JsonValue};

use crate::BenchError;

/// One quality comparison row (overall mean score + per-metric breakdown).
#[derive(Clone, Debug, PartialEq)]
pub struct CompareRow {
    pub name: String,
    pub subtitle: String,
    pub short_label: String,
    /// Ordered metric map (`BTreeMap` guarantees deterministic JSON key order).
    pub metrics: BTreeMap<String, f64>,
    pub color: Option<String>,
    pub is_oom: bool,
}

impl CompareRow {
    /// Unweighted arithmetic mean across `metrics` (returns `0.0` if empty).
    pub fn overall_mean(&self) -> f64 {
        if self.metrics.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.metrics.values().copied().sum();
        sum / (self.metrics.len() as f64)
    }
}

/// One horizontal efficiency bar row (e.g., KV footprint, resident slots, or throughput).
#[derive(Clone, Debug, PartialEq)]
pub struct EfficiencyRow {
    pub name: String,
    pub detail: String,
    pub value: f64,
    pub value_label: String,
    pub color: Option<String>,
}

/// Complete serializable benchmark comparison payload consumed by SVG renderers and dashboards.
#[derive(Clone, Debug, PartialEq)]
pub struct ComparePayload {
    pub title: String,
    pub subtitle: String,
    pub panel_a_title: String,
    pub panel_a_xlabel: String,
    pub panel_b_title: String,
    pub panel_b_ylabel: String,
    pub metric_order: Vec<String>,
    pub metric_display_names: BTreeMap<String, String>,
    pub quality_rows: Vec<CompareRow>,
    pub efficiency_title: String,
    pub efficiency_subtitle: String,
    pub efficiency_xlabel: String,
    pub efficiency_log_scale: bool,
    pub efficiency_rows: Vec<EfficiencyRow>,
    pub is_template_preview: bool,
}

pub(crate) fn push_json_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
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

pub(crate) fn push_json_f64(out: &mut String, val: f64) -> Result<(), BenchError> {
    if !val.is_finite() {
        return Err(BenchError::InvalidParameter(
            "cannot serialize non-finite float to JSON",
        ));
    }
    let clean = if val == 0.0 { 0.0 } else { val };
    let s = format!("{clean}");
    out.push_str(&s);
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        out.push_str(".0");
    }
    Ok(())
}

fn push_indent(out: &mut String, depth: usize) {
    for _ in 0..depth {
        out.push_str("  ");
    }
}

fn push_opt_str(out: &mut String, val: Option<&str>) {
    match val {
        Some(s) => push_json_escaped_str(out, s),
        None => out.push_str("null"),
    }
}

impl ComparePayload {
    /// Serializes `self` into deterministic, pretty-printed RFC 8259 JSON.
    pub fn to_json_string(&self) -> Result<String, BenchError> {
        let mut out = String::with_capacity(1024);
        self.write_json(&mut out, 0)?;
        Ok(out)
    }

    pub(crate) fn write_json(&self, out: &mut String, base_indent: usize) -> Result<(), BenchError> {
        let d1 = base_indent + 1;
        let d2 = base_indent + 2;
        let d3 = base_indent + 3;
        out.push_str("{\n");

        push_indent(out, d1);
        out.push_str("\"title\": ");
        push_json_escaped_str(out, &self.title);
        out.push_str(",\n");

        push_indent(out, d1);
        out.push_str("\"subtitle\": ");
        push_json_escaped_str(out, &self.subtitle);
        out.push_str(",\n");

        push_indent(out, d1);
        out.push_str("\"panel_a_title\": ");
        push_json_escaped_str(out, &self.panel_a_title);
        out.push_str(",\n");

        push_indent(out, d1);
        out.push_str("\"panel_a_xlabel\": ");
        push_json_escaped_str(out, &self.panel_a_xlabel);
        out.push_str(",\n");

        push_indent(out, d1);
        out.push_str("\"panel_b_title\": ");
        push_json_escaped_str(out, &self.panel_b_title);
        out.push_str(",\n");

        push_indent(out, d1);
        out.push_str("\"panel_b_ylabel\": ");
        push_json_escaped_str(out, &self.panel_b_ylabel);
        out.push_str(",\n");

        // metric_order
        push_indent(out, d1);
        out.push_str("\"metric_order\": [");
        for (i, m) in self.metric_order.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            push_json_escaped_str(out, m);
        }
        out.push_str("],\n");

        // metric_display_names
        push_indent(out, d1);
        if self.metric_display_names.is_empty() {
            out.push_str("\"metric_display_names\": {},\n");
        } else {
            out.push_str("\"metric_display_names\": {\n");
            let total = self.metric_display_names.len();
            for (i, (k, v)) in self.metric_display_names.iter().enumerate() {
                push_indent(out, d2);
                push_json_escaped_str(out, k);
                out.push_str(": ");
                push_json_escaped_str(out, v);
                if i + 1 < total {
                    out.push(',');
                }
                out.push('\n');
            }
            push_indent(out, d1);
            out.push_str("},\n");
        }

        // quality_rows
        push_indent(out, d1);
        if self.quality_rows.is_empty() {
            out.push_str("\"quality_rows\": [],\n");
        } else {
            out.push_str("\"quality_rows\": [\n");
            let total_rows = self.quality_rows.len();
            for (ri, r) in self.quality_rows.iter().enumerate() {
                push_indent(out, d2);
                out.push_str("{\n");

                push_indent(out, d3);
                out.push_str("\"name\": ");
                push_json_escaped_str(out, &r.name);
                out.push_str(",\n");

                push_indent(out, d3);
                out.push_str("\"subtitle\": ");
                push_json_escaped_str(out, &r.subtitle);
                out.push_str(",\n");

                push_indent(out, d3);
                out.push_str("\"short_label\": ");
                push_json_escaped_str(out, &r.short_label);
                out.push_str(",\n");

                push_indent(out, d3);
                out.push_str("\"metrics\": {");
                for (mi, (mk, &mv)) in r.metrics.iter().enumerate() {
                    if mi > 0 {
                        out.push_str(", ");
                    }
                    push_json_escaped_str(out, mk);
                    out.push_str(": ");
                    push_json_f64(out, mv)?;
                }
                out.push_str("},\n");

                push_indent(out, d3);
                out.push_str("\"color\": ");
                push_opt_str(out, r.color.as_deref());
                out.push_str(",\n");

                push_indent(out, d3);
                let _ = writeln!(out, "\"is_oom\": {}", r.is_oom);

                push_indent(out, d2);
                out.push('}');
                if ri + 1 < total_rows {
                    out.push(',');
                }
                out.push('\n');
            }
            push_indent(out, d1);
            out.push_str("],\n");
        }

        push_indent(out, d1);
        out.push_str("\"efficiency_title\": ");
        push_json_escaped_str(out, &self.efficiency_title);
        out.push_str(",\n");

        push_indent(out, d1);
        out.push_str("\"efficiency_subtitle\": ");
        push_json_escaped_str(out, &self.efficiency_subtitle);
        out.push_str(",\n");

        push_indent(out, d1);
        out.push_str("\"efficiency_xlabel\": ");
        push_json_escaped_str(out, &self.efficiency_xlabel);
        out.push_str(",\n");

        push_indent(out, d1);
        let _ = writeln!(out, "\"efficiency_log_scale\": {},", self.efficiency_log_scale);

        // efficiency_rows
        push_indent(out, d1);
        if self.efficiency_rows.is_empty() {
            out.push_str("\"efficiency_rows\": [],\n");
        } else {
            out.push_str("\"efficiency_rows\": [\n");
            let total_rows = self.efficiency_rows.len();
            for (ri, r) in self.efficiency_rows.iter().enumerate() {
                push_indent(out, d2);
                out.push_str("{\n");

                push_indent(out, d3);
                out.push_str("\"name\": ");
                push_json_escaped_str(out, &r.name);
                out.push_str(",\n");

                push_indent(out, d3);
                out.push_str("\"detail\": ");
                push_json_escaped_str(out, &r.detail);
                out.push_str(",\n");

                push_indent(out, d3);
                out.push_str("\"value\": ");
                push_json_f64(out, r.value)?;
                out.push_str(",\n");

                push_indent(out, d3);
                out.push_str("\"value_label\": ");
                push_json_escaped_str(out, &r.value_label);
                out.push_str(",\n");

                push_indent(out, d3);
                out.push_str("\"color\": ");
                push_opt_str(out, r.color.as_deref());
                out.push('\n');

                push_indent(out, d2);
                out.push('}');
                if ri + 1 < total_rows {
                    out.push(',');
                }
                out.push('\n');
            }
            push_indent(out, d1);
            out.push_str("],\n");
        }

        push_indent(out, d1);
        let _ = writeln!(out, "\"is_template_preview\": {}", self.is_template_preview);

        push_indent(out, base_indent);
        out.push('}');
        Ok(())
    }

    /// Writes deterministic JSON to `path`, creating parent directories if needed.
    pub fn to_json_file(&self, path: impl AsRef<Path>) -> Result<PathBuf, BenchError> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(p, self.to_json_string()?)?;
        Ok(p.to_path_buf())
    }

    /// Parses a [`ComparePayload`] from a JSON string using `lux_model::profile::parse_json`.
    pub fn from_json_str(input: &str) -> Result<Self, BenchError> {
        let val = parse_json(input)?;
        Self::from_json_value(&val)
    }

    /// Parses a [`ComparePayload`] from a parsed [`JsonValue`].
    pub fn from_json_value(val: &JsonValue) -> Result<Self, BenchError> {
        let req_str = |obj: &JsonValue, key: &str| -> Result<String, BenchError> {
            obj.get(key)
                .and_then(JsonValue::as_str)
                .map(str::to_string)
                .ok_or_else(|| BenchError::JsonParse(format!("missing string field '{key}'")))
        };
        let opt_str = |obj: &JsonValue, key: &str| -> Result<Option<String>, BenchError> {
            match obj.get(key) {
                None | Some(JsonValue::Null) => Ok(None),
                Some(JsonValue::String(s)) => Ok(Some(s.clone())),
                _ => Err(BenchError::JsonParse(format!(
                    "expected string or null for field '{key}'"
                ))),
            }
        };

        let title = req_str(val, "title")?;
        let subtitle = req_str(val, "subtitle")?;
        let panel_a_title = req_str(val, "panel_a_title")?;
        let panel_a_xlabel = req_str(val, "panel_a_xlabel")?;
        let panel_b_title = req_str(val, "panel_b_title")?;
        let panel_b_ylabel = req_str(val, "panel_b_ylabel")?;

        let metric_order_arr = val
            .get("metric_order")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| BenchError::JsonParse("missing array 'metric_order'".into()))?;
        let mut metric_order = Vec::with_capacity(metric_order_arr.len());
        for item in metric_order_arr {
            let s = item
                .as_str()
                .ok_or_else(|| BenchError::JsonParse("non-string in 'metric_order'".into()))?;
            metric_order.push(s.to_string());
        }

        let display_obj = val
            .get("metric_display_names")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| BenchError::JsonParse("missing object 'metric_display_names'".into()))?;
        let mut metric_display_names = BTreeMap::new();
        for (k, v) in display_obj {
            let s = v.as_str().ok_or_else(|| {
                BenchError::JsonParse(format!("non-string metric_display_names['{k}']"))
            })?;
            metric_display_names.insert(k.clone(), s.to_string());
        }

        let q_arr = val
            .get("quality_rows")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| BenchError::JsonParse("missing array 'quality_rows'".into()))?;
        let mut quality_rows = Vec::with_capacity(q_arr.len());
        for row_v in q_arr {
            let m_obj = row_v
                .get("metrics")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| BenchError::JsonParse("missing object 'metrics' in quality_row".into()))?;
            let mut metrics = BTreeMap::new();
            for (mk, mv) in m_obj {
                let n = mv.as_f64().ok_or_else(|| {
                    BenchError::JsonParse(format!("non-numeric metric '{mk}'"))
                })?;
                metrics.insert(mk.clone(), n);
            }
            quality_rows.push(CompareRow {
                name: req_str(row_v, "name")?,
                subtitle: req_str(row_v, "subtitle")?,
                short_label: req_str(row_v, "short_label")?,
                metrics,
                color: opt_str(row_v, "color")?,
                is_oom: row_v
                    .get("is_oom")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false),
            });
        }

        let efficiency_title = req_str(val, "efficiency_title")?;
        let efficiency_subtitle = req_str(val, "efficiency_subtitle")?;
        let efficiency_xlabel = req_str(val, "efficiency_xlabel")?;
        let efficiency_log_scale = val
            .get("efficiency_log_scale")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);

        let mut efficiency_rows = Vec::new();
        if let Some(e_arr) = val.get("efficiency_rows").and_then(JsonValue::as_array) {
            for row_v in e_arr {
                let value = row_v
                    .get("value")
                    .and_then(JsonValue::as_f64)
                    .ok_or_else(|| {
                        BenchError::JsonParse("missing numeric 'value' in efficiency_row".into())
                    })?;
                efficiency_rows.push(EfficiencyRow {
                    name: req_str(row_v, "name")?,
                    detail: req_str(row_v, "detail")?,
                    value,
                    value_label: req_str(row_v, "value_label")?,
                    color: opt_str(row_v, "color")?,
                });
            }
        }

        let is_template_preview = val
            .get("is_template_preview")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);

        Ok(Self {
            title,
            subtitle,
            panel_a_title,
            panel_a_xlabel,
            panel_b_title,
            panel_b_ylabel,
            metric_order,
            metric_display_names,
            quality_rows,
            efficiency_title,
            efficiency_subtitle,
            efficiency_xlabel,
            efficiency_log_scale,
            efficiency_rows,
            is_template_preview,
        })
    }

    /// Reads and parses a [`ComparePayload`] JSON file from disk.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, BenchError> {
        let text = fs::read_to_string(path.as_ref())?;
        Self::from_json_str(&text)
    }
}

/// Builds a clearly marked dry-run layout template matching `compare_schema.py:87-181`.
pub fn build_placeholder_template() -> ComparePayload {
    let mut display_names = BTreeMap::new();
    display_names.insert("single_needle".into(), "Single\nNeedle".into());
    display_names.insert("multi_needle".into(), "Multi-\nNeedle".into());
    display_names.insert("multi_hop".into(), "Multi-Hop\nState".into());
    display_names.insert("global_summary".into(), "Global\nSummary".into());

    let mk_metrics = |a: f64, b: f64, c: f64, d: f64| -> BTreeMap<String, f64> {
        let mut m = BTreeMap::new();
        m.insert("single_needle".into(), a);
        m.insert("multi_needle".into(), b);
        m.insert("multi_hop".into(), c);
        m.insert("global_summary".into(), d);
        m
    };

    ComparePayload {
        title: "Qwen3.5-4B Long-Context (128K): Lux vs. Original Full-KV [TEMPLATE]".into(),
        subtitle: "DRY-RUN LAYOUT TEMPLATE (unmeasured placeholder values).".into(),
        panel_a_title: "01 Overall Long-Context Retention".into(),
        panel_a_xlabel: "Overall Mean Score (%)".into(),
        panel_b_title: "02 Metric Breakdown".into(),
        panel_b_ylabel: "Accuracy / Coverage (%)".into(),
        metric_order: vec![
            "single_needle".into(),
            "multi_needle".into(),
            "multi_hop".into(),
            "global_summary".into(),
        ],
        metric_display_names: display_names,
        quality_rows: vec![
            CompareRow {
                name: "Lux + Qwen3.5-4B".into(),
                subtitle: "Dual-Slot + Engram, 1.8 GB KV".into(),
                short_label: "Lux (Full)".into(),
                metrics: mk_metrics(98.0, 94.0, 91.0, 90.0),
                color: Some("#4A7FD4".into()),
                is_oom: false,
            },
            CompareRow {
                name: "Naive 1/16 KV Compression".into(),
                subtitle: "No DC-Strip / No Engram".into(),
                short_label: "Naive 1/16 KV".into(),
                metrics: mk_metrics(74.0, 52.0, 46.0, 61.0),
                color: Some("#E58343".into()),
                is_oom: false,
            },
            CompareRow {
                name: "Original Qwen3.5-4B (Full-KV)".into(),
                subtitle: "Baseline, OOM @ 128K".into(),
                short_label: "Original Full-KV".into(),
                metrics: mk_metrics(99.0, 96.0, 93.0, 92.0),
                color: Some("#9E9E9E".into()),
                is_oom: true,
            },
        ],
        efficiency_title: "Active GPU KV Footprint (128K Context) [TEMPLATE]".into(),
        efficiency_subtitle: "DRY-RUN LAYOUT TEMPLATE (placeholder numbers).".into(),
        efficiency_xlabel: "Effective Resident KV Slots per Layer (log scale)".into(),
        efficiency_log_scale: true,
        efficiency_rows: vec![
            EfficiencyRow {
                name: "Lux (Tier-2 1/16 + Ragged Promote)".into(),
                detail: "[0.0% Breaker | Placeholder]".into(),
                value: 8_192.0,
                value_label: "8,192 slots".into(),
                color: Some("#4A7FD4".into()),
            },
            EfficiencyRow {
                name: "Sliding Window (32K Truncated)".into(),
                detail: "[Drops 75% of Prompt | Placeholder]".into(),
                value: 32_768.0,
                value_label: "32,768 slots".into(),
                color: Some("#757575".into()),
            },
            EfficiencyRow {
                name: "Original Qwen3.5-4B (Full-KV 128K)".into(),
                detail: "[8 Full-Attn Layers | Placeholder]".into(),
                value: 131_072.0,
                value_label: "131,072 slots".into(),
                color: Some("#BDBDBD".into()),
            },
        ],
        is_template_preview: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_payload_deterministic_json_roundtrip_and_escaping() {
        let mut payload = build_placeholder_template();
        // Exercise tricky JSON characters (quotes, backslash, newline, Unicode)
        payload.quality_rows[0].subtitle = "Dual-Slot \"Zero-Breaker\"\npath\\v1.0 — 検証".into();

        let json1 = payload.to_json_string().unwrap();
        let json2 = payload.to_json_string().unwrap();
        assert_eq!(json1, json2, "serialization must be 100% deterministic");

        let parsed = ComparePayload::from_json_str(&json1).unwrap();
        assert_eq!(parsed, payload);
        assert!((parsed.quality_rows[0].overall_mean() - 93.25).abs() < 1e-12);

        // File roundtrip
        let tmp = std::env::temp_dir().join(format!(
            "lux_bench_schema_rt_{}.json",
            std::process::id()
        ));
        let _ = fs::remove_file(&tmp);
        payload.to_json_file(&tmp).unwrap();
        let from_file = ComparePayload::from_json_file(&tmp).unwrap();
        assert_eq!(from_file, payload);
        let _ = fs::remove_file(&tmp);

        // Non-finite values are cleanly rejected
        let mut bad = payload;
        bad.efficiency_rows[0].value = f64::NAN;
        assert!(bad.to_json_string().is_err());
    }
}

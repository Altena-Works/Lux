//! Pure-Rust Zero-Dependency SVG 1.1 Horizontal Comparison Bar Chart Renderer
//! (`src/photon_r/benchmarks/tbcr_plots.py`).
//!
//! Visual design system:
//! - Pure white background (`#FFFFFF`) with crisp `rx="0"` 90-degree corners everywhere.
//! - Monochrome-first (`#1A1A1A` / `#636363` ink, `#DCDCDC` 1px borders/gridlines) with surgical
//!   low-saturation accents (`#4A7FD4`, `#E58343`, `#7E6BC4`, `#4C9675`, `#9E9E9E`, `#BDBDBD`).
//! - Light-weight primary titles (`font-weight="300"`) and minimal chrome.
//! - Strict XML escaping and built-in well-formedness verification ([`validate_svg_xml`]).

use std::fmt::Write as _;

use crate::compare_schema::ComparePayload;
use crate::BenchError;

/// Default muted low-saturation technical palette (hero blue + muted comparators + neutral grays).
pub const LUX_MUTED_PALETTE: [&str; 6] = [
    "#4A7FD4", // Muted blue (Lux / proposed)
    "#4C9675", // Muted sage (secondary variant)
    "#E58343", // Muted orange (reference comparator)
    "#7E6BC4", // Muted violet (alternate comparator)
    "#9E9E9E", // Neutral mid-gray (baseline)
    "#BDBDBD", // Neutral light-gray (uncompressed ceiling)
];

const BG_WHITE: &str = "#FFFFFF";
const INK_PRIMARY: &str = "#1A1A1A";
const INK_MUTED: &str = "#636363";
const RULE_HAIRLINE: &str = "#DCDCDC";
const OOM_ACCENT: &str = "#C65A4B";

/// Layout configuration for [`render_horizontal_bar_svg`].
#[derive(Clone, Debug, PartialEq)]
pub struct SvgChartConfig {
    pub width: f64,
    pub left_margin: f64,
    pub right_margin: f64,
    pub top_margin: f64,
    pub bottom_margin: f64,
    pub bar_height: f64,
    pub row_gap: f64,
    pub show_grid: bool,
    pub log_scale: bool,
    /// Optional fixed upper bound on the linear x-axis (e.g., `Some(100.0)` for percentage charts).
    pub fixed_max: Option<f64>,
}

impl Default for SvgChartConfig {
    fn default() -> Self {
        Self {
            width: 920.0,
            left_margin: 270.0,
            right_margin: 130.0,
            top_margin: 68.0,
            bottom_margin: 56.0,
            bar_height: 26.0,
            row_gap: 24.0,
            show_grid: true,
            log_scale: false,
            fixed_max: None,
        }
    }
}

/// Single horizontal bar entry for [`render_horizontal_bar_svg`].
#[derive(Clone, Debug, PartialEq)]
pub struct HorizontalBarItem {
    pub label: String,
    pub sublabel: String,
    pub value: f64,
    pub value_label: String,
    pub color: Option<String>,
    pub is_oom: bool,
}

/// Escapes XML special characters so every SVG text node and attribute is strictly well-formed.
pub fn escape_xml(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\r' | '\n' | '\t' => out.push(' '),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

/// Validates a color token (only safe CSS hex `#RRGGBB` / `#RGB` or alphanumeric names).
fn sanitize_color(c: Option<&str>, fallback: &str) -> String {
    let Some(raw) = c else {
        return fallback.to_string();
    };
    let trimmed = raw.trim();
    let valid_hex = trimmed.starts_with('#')
        && (trimmed.len() == 4 || trimmed.len() == 7)
        && trimmed[1..].bytes().all(|b| b.is_ascii_hexdigit());
    if valid_hex {
        trimmed.to_string()
    } else {
        fallback.to_string()
    }
}

/// Renders a crisp, publication-grade pure-Rust SVG 1.1 horizontal comparison bar chart.
pub fn render_horizontal_bar_svg(
    title: &str,
    xlabel: &str,
    items: &[HorizontalBarItem],
    cfg: &SvgChartConfig,
) -> Result<String, BenchError> {
    if items.is_empty() {
        return Err(BenchError::EmptyInput(
            "horizontal bar chart requires at least one item",
        ));
    }
    for item in items {
        if !item.value.is_finite() || item.value < 0.0 {
            return Err(BenchError::InvalidParameter(
                "bar values must be finite and >= 0.0",
            ));
        }
    }
    let plot_w = cfg.width - cfg.left_margin - cfg.right_margin;
    if !plot_w.is_finite() || plot_w < 80.0 {
        return Err(BenchError::InvalidParameter(
            "chart width too narrow for configured margins",
        ));
    }

    let n = items.len();
    let row_pitch = cfg.bar_height + cfg.row_gap;
    let plot_h = (n as f64) * row_pitch;
    let height = (cfg.top_margin + plot_h + cfg.bottom_margin).ceil();

    let min_pos = items
        .iter()
        .map(|it| it.value)
        .filter(|&v| v > 0.0)
        .fold(f64::INFINITY, f64::min);
    let max_val = items.iter().map(|it| it.value).fold(0.0f64, f64::max);
    let use_log = cfg.log_scale && min_pos.is_finite() && min_pos > 0.0 && max_val > min_pos;

    let (x_min, x_max, ticks): (f64, f64, Vec<(f64, String)>) = if use_log {
        let lo_exp = (min_pos * 0.5).log10().floor() as i32;
        let hi_exp = (max_val * 1.35).log10().ceil() as i32;
        let lo = lo_exp as f64;
        let hi = (hi_exp.max(lo_exp + 1)) as f64;
        let mut tks = Vec::new();
        for e in lo_exp..=hi_exp.max(lo_exp + 1) {
            let v = 10.0f64.powi(e);
            let lbl = if v >= 1_000_000.0 {
                format!("{:.0}M", v / 1_000_000.0)
            } else if v >= 1_000.0 {
                format!("{:.0}K", v / 1_000.0)
            } else if e >= 0 {
                format!("{v:.0}")
            } else {
                format!("1e{e}")
            };
            tks.push((e as f64, lbl));
        }
        (lo, hi, tks)
    } else {
        let default_ceil = if max_val > 0.0 { max_val * 1.15 } else { 1.0 };
        let ceiling = cfg.fixed_max.unwrap_or(default_ceil).max(1e-6);
        let steps = 4usize;
        let mut tks = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let v = ceiling * (i as f64) / (steps as f64);
            let lbl = if ceiling >= 10.0 {
                format!("{v:.0}")
            } else {
                format!("{v:.2}")
            };
            tks.push((v, lbl));
        }
        (0.0, ceiling, tks)
    };

    let map_x = |val: f64| -> f64 {
        let frac = if use_log {
            let lv = val.max(10.0f64.powf(x_min)).log10();
            ((lv - x_min) / (x_max - x_min)).clamp(0.0, 1.0)
        } else {
            (val / x_max).clamp(0.0, 1.0)
        };
        cfg.left_margin + frac * plot_w
    };

    let mut svg = String::with_capacity(2048);
    svg.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {:.0} {:.0}\" width=\"{:.0}\" height=\"{:.0}\" role=\"img\" aria-label=\"{}\">",
        cfg.width,
        height,
        cfg.width,
        height,
        escape_xml(title)
    );

    // Pure white canvas with crisp 0px corners
    let _ = writeln!(
        svg,
        "  <rect x=\"0\" y=\"0\" width=\"{:.0}\" height=\"{:.0}\" rx=\"0\" fill=\"{BG_WHITE}\"/>",
        cfg.width, height
    );

    // Light-weight primary title (font-weight="300")
    let _ = writeln!(
        svg,
        "  <text x=\"24\" y=\"36\" font-family=\"'Segoe UI', 'Helvetica Neue', Arial, sans-serif\" font-size=\"18\" font-weight=\"300\" fill=\"{INK_PRIMARY}\">{}</text>",
        escape_xml(title)
    );
    let _ = writeln!(
        svg,
        "  <line x1=\"24\" y1=\"50\" x2=\"{:.1}\" y2=\"50\" stroke=\"{RULE_HAIRLINE}\" stroke-width=\"1\"/>",
        cfg.width - 24.0
    );

    let plot_top = cfg.top_margin;
    let plot_bottom = cfg.top_margin + plot_h;

    // Vertical gridlines & x-axis ticks
    svg.push_str("  <g class=\"grid-and-axis\">\n");
    for (tv, lbl) in &ticks {
        let tx = if use_log {
            cfg.left_margin + ((*tv - x_min) / (x_max - x_min)).clamp(0.0, 1.0) * plot_w
        } else {
            cfg.left_margin + (*tv / x_max).clamp(0.0, 1.0) * plot_w
        };
        if cfg.show_grid {
            let _ = writeln!(
                svg,
                "    <line x1=\"{tx:.1}\" y1=\"{plot_top:.1}\" x2=\"{tx:.1}\" y2=\"{plot_bottom:.1}\" stroke=\"{RULE_HAIRLINE}\" stroke-width=\"1\" stroke-dasharray=\"3,3\"/>"
            );
        }
        let _ = writeln!(
            svg,
            "    <text x=\"{tx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"'Segoe UI', 'Helvetica Neue', Arial, sans-serif\" font-size=\"11\" fill=\"{INK_MUTED}\">{}</text>",
            plot_bottom + 18.0,
            escape_xml(lbl)
        );
    }

    // Crisp left & bottom axes (top and right hidden)
    let _ = writeln!(
        svg,
        "    <line x1=\"{:.1}\" y1=\"{plot_top:.1}\" x2=\"{:.1}\" y2=\"{plot_bottom:.1}\" stroke=\"{INK_MUTED}\" stroke-width=\"1\"/>",
        cfg.left_margin, cfg.left_margin
    );
    let _ = writeln!(
        svg,
        "    <line x1=\"{:.1}\" y1=\"{plot_bottom:.1}\" x2=\"{:.1}\" y2=\"{plot_bottom:.1}\" stroke=\"{INK_MUTED}\" stroke-width=\"1\"/>",
        cfg.left_margin,
        cfg.left_margin + plot_w
    );
    let _ = writeln!(
        svg,
        "    <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"'Segoe UI', 'Helvetica Neue', Arial, sans-serif\" font-size=\"11.5\" fill=\"{INK_MUTED}\">{}</text>",
        cfg.left_margin + plot_w * 0.5,
        plot_bottom + 40.0,
        escape_xml(xlabel)
    );
    svg.push_str("  </g>\n");

    // Bars & row labels
    svg.push_str("  <g class=\"bars\">\n");
    for (idx, item) in items.iter().enumerate() {
        let y_bar = plot_top + (idx as f64) * row_pitch + cfg.row_gap * 0.35;
        let y_mid = y_bar + cfg.bar_height * 0.5;
        let bar_end = map_x(item.value);
        let bar_w = (bar_end - cfg.left_margin).max(1.0);
        let fill = sanitize_color(
            item.color.as_deref(),
            LUX_MUTED_PALETTE[idx % LUX_MUTED_PALETTE.len()],
        );

        // Left category label (+ optional muted sublabel)
        let lbl_x = cfg.left_margin - 12.0;
        if item.sublabel.is_empty() {
            let _ = writeln!(
                svg,
                "    <text x=\"{lbl_x:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"'Segoe UI', 'Helvetica Neue', Arial, sans-serif\" font-size=\"12\" font-weight=\"500\" fill=\"{INK_PRIMARY}\">{}</text>",
                y_mid + 4.0,
                escape_xml(&item.label)
            );
        } else {
            let _ = writeln!(
                svg,
                "    <text x=\"{lbl_x:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"'Segoe UI', 'Helvetica Neue', Arial, sans-serif\" font-size=\"12\" font-weight=\"500\" fill=\"{INK_PRIMARY}\">{}</text>",
                y_mid - 1.5,
                escape_xml(&item.label)
            );
            let _ = writeln!(
                svg,
                "    <text x=\"{lbl_x:.1}\" y=\"{:.1}\" text-anchor=\"end\" font-family=\"'Segoe UI', 'Helvetica Neue', Arial, sans-serif\" font-size=\"10\" fill=\"{INK_MUTED}\">{}</text>",
                y_mid + 12.0,
                escape_xml(&item.sublabel)
            );
        }

        // Sharp-cornered horizontal bar (rx="0")
        let _ = writeln!(
            svg,
            "    <rect x=\"{:.1}\" y=\"{y_bar:.1}\" width=\"{bar_w:.1}\" height=\"{:.1}\" rx=\"0\" fill=\"{fill}\"/>",
            cfg.left_margin, cfg.bar_height
        );

        // Bar-tip value label
        let val_fill = if item.is_oom { OOM_ACCENT } else { INK_PRIMARY };
        let _ = writeln!(
            svg,
            "    <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"start\" font-family=\"'Segoe UI', 'Helvetica Neue', Arial, sans-serif\" font-size=\"11.5\" font-weight=\"600\" fill=\"{val_fill}\">{}</text>",
            cfg.left_margin + bar_w + 8.0,
            y_mid + 4.0,
            escape_xml(&item.value_label)
        );
    }
    svg.push_str("  </g>\n");
    svg.push_str("</svg>\n");

    validate_svg_xml(&svg)?;
    Ok(svg)
}

/// Renders `payload.quality_rows` (overall mean scores) as a horizontal comparison bar chart SVG.
pub fn render_compare_quality_svg(payload: &ComparePayload) -> Result<String, BenchError> {
    if payload.quality_rows.is_empty() {
        return Err(BenchError::EmptyInput("payload.quality_rows is empty"));
    }
    let items: Vec<HorizontalBarItem> = payload
        .quality_rows
        .iter()
        .map(|r| {
            let mean = r.overall_mean();
            let value_label = if r.is_oom {
                format!("{mean:.1}% (OOM)")
            } else {
                format!("{mean:.1}%")
            };
            HorizontalBarItem {
                label: r.name.clone(),
                sublabel: r.subtitle.clone(),
                value: mean.max(0.0),
                value_label,
                color: r.color.clone(),
                is_oom: r.is_oom,
            }
        })
        .collect();

    let cfg = SvgChartConfig {
        log_scale: false,
        fixed_max: Some(100.0),
        ..SvgChartConfig::default()
    };
    render_horizontal_bar_svg(&payload.panel_a_title, &payload.panel_a_xlabel, &items, &cfg)
}

/// Renders `payload.efficiency_rows` as a horizontal efficiency bar chart SVG (linear or log scale).
pub fn render_compare_efficiency_svg(payload: &ComparePayload) -> Result<String, BenchError> {
    if payload.efficiency_rows.is_empty() {
        return Err(BenchError::EmptyInput("payload.efficiency_rows is empty"));
    }
    let items: Vec<HorizontalBarItem> = payload
        .efficiency_rows
        .iter()
        .map(|r| HorizontalBarItem {
            label: r.name.clone(),
            sublabel: r.detail.clone(),
            value: r.value,
            value_label: r.value_label.clone(),
            color: r.color.clone(),
            is_oom: r.value_label.contains("OOM"),
        })
        .collect();

    let cfg = SvgChartConfig {
        log_scale: payload.efficiency_log_scale,
        fixed_max: None,
        ..SvgChartConfig::default()
    };
    render_horizontal_bar_svg(
        &payload.efficiency_title,
        &payload.efficiency_xlabel,
        &items,
        &cfg,
    )
}

/// Strict zero-dependency XML well-formedness validator for SVG documents:
/// verifies XML declaration, single root `<svg ...>...</svg>`, balanced open/close/self-closing
/// tags, properly quoted attributes, and absence of unescaped `&` or `<` inside text nodes.
pub fn validate_svg_xml(svg: &str) -> Result<(), BenchError> {
    let trimmed = svg.trim();
    if !trimmed.starts_with("<?xml ") {
        return Err(BenchError::InvalidXml(
            "SVG must start with an <?xml ...?> declaration".into(),
        ));
    }
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    let mut stack: Vec<String> = Vec::new();
    let mut root_seen = false;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            if trimmed[i..].starts_with("<?") {
                let end = trimmed[i..]
                    .find("?>")
                    .ok_or_else(|| BenchError::InvalidXml("unterminated XML PI".into()))?;
                i += end + 2;
                continue;
            }
            if trimmed[i..].starts_with("<!--") {
                let end = trimmed[i..]
                    .find("-->")
                    .ok_or_else(|| BenchError::InvalidXml("unterminated XML comment".into()))?;
                i += end + 3;
                continue;
            }
            // Scan tag until unquoted '>'
            let tag_start = i + 1;
            let mut j = tag_start;
            let mut in_quote: Option<u8> = None;
            while j < bytes.len() {
                let b = bytes[j];
                if let Some(q) = in_quote {
                    if b == q {
                        in_quote = None;
                    }
                } else if b == b'"' || b == b'\'' {
                    in_quote = Some(b);
                } else if b == b'>' {
                    break;
                } else if b == b'<' {
                    return Err(BenchError::InvalidXml(
                        "unexpected '<' inside XML tag".into(),
                    ));
                }
                j += 1;
            }
            if in_quote.is_some() || j >= bytes.len() {
                return Err(BenchError::InvalidXml(
                    "unterminated XML tag or attribute quote".into(),
                ));
            }
            let inner = trimmed[tag_start..j].trim();
            if inner.is_empty() {
                return Err(BenchError::InvalidXml("empty XML tag <>".into()));
            }
            if let Some(close_name) = inner.strip_prefix('/') {
                let name = close_name.trim();
                let Some(top) = stack.pop() else {
                    return Err(BenchError::InvalidXml(format!(
                        "unexpected closing tag </{name}>"
                    )));
                };
                if top != name {
                    return Err(BenchError::InvalidXml(format!(
                        "mismatched closing tag </{name}> for <{top}>"
                    )));
                }
            } else {
                let self_closing = inner.ends_with('/');
                let body = inner.strip_suffix('/').unwrap_or(inner).trim();
                let name = body
                    .split(|c: char| c.is_ascii_whitespace())
                    .next()
                    .unwrap_or("");
                if name.is_empty() {
                    return Err(BenchError::InvalidXml("missing XML tag name".into()));
                }
                if stack.is_empty() {
                    if root_seen {
                        return Err(BenchError::InvalidXml(
                            "multiple root elements in SVG".into(),
                        ));
                    }
                    if name != "svg" {
                        return Err(BenchError::InvalidXml(format!(
                            "root element must be <svg>, found <{name}>"
                        )));
                    }
                    root_seen = true;
                }
                if !self_closing {
                    stack.push(name.to_string());
                }
            }
            i = j + 1;
        } else {
            // Text node: check that every '&' introduces a valid XML entity reference
            if bytes[i] == b'&' {
                let rest = &trimmed[i..];
                let ok_ent = rest.starts_with("&amp;")
                    || rest.starts_with("&lt;")
                    || rest.starts_with("&gt;")
                    || rest.starts_with("&quot;")
                    || rest.starts_with("&apos;")
                    || rest.starts_with("&#");
                if !ok_ent {
                    return Err(BenchError::InvalidXml(
                        "unescaped '&' in SVG text node".into(),
                    ));
                }
            }
            i += 1;
        }
    }

    if !root_seen {
        return Err(BenchError::InvalidXml("no <svg> root element found".into()));
    }
    if !stack.is_empty() {
        return Err(BenchError::InvalidXml(format!(
            "unclosed XML tags: {stack:?}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::compare_schema::build_placeholder_template;

    use super::*;

    #[test]
    fn svg_quality_and_efficiency_renderers_produce_well_formed_xml() {
        let mut payload = build_placeholder_template();
        // Inject XML special chars to test escaping
        payload.panel_a_title = "01 Retention <128K> & \"Zero-Breaker\" Audit".into();
        payload.quality_rows[0].subtitle = "A & B < C 'quoted'".into();

        let q_svg = render_compare_quality_svg(&payload).unwrap();
        assert!(q_svg.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
        assert!(q_svg.contains("rx=\"0\""));
        assert!(q_svg.contains("font-weight=\"300\""));
        assert!(q_svg.contains("&amp;"));
        assert!(q_svg.contains("&lt;128K&gt;"));
        assert!(validate_svg_xml(&q_svg).is_ok());

        let e_svg = render_compare_efficiency_svg(&payload).unwrap();
        assert!(e_svg.contains("8,192 slots"));
        assert!(e_svg.contains("131,072 slots"));
        assert!(validate_svg_xml(&e_svg).is_ok());
    }

    #[test]
    fn xml_validator_rejects_malformed_svg() {
        assert!(validate_svg_xml("<svg></svg>").is_err()); // missing <?xml ?>
        assert!(validate_svg_xml("<?xml version=\"1.0\"?><svg><g></svg>").is_err());
        assert!(validate_svg_xml("<?xml version=\"1.0\"?><svg>a & b</svg>").is_err());
    }
}

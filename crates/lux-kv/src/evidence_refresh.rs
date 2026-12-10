//! Phase D/E Hybrid Co-Refresh Span Builder, Elastic Budget, Length-Scaled Background Gate,
//! Multilayer Block Score Fusion, and Cyclic MCQ De-Biasing (`torch_core/evidence_refresh.py`,
//! decision D24).

use std::collections::BTreeSet;

use lux_verified_core::state_machine::{
    elastic_refresh_budget, fixes_fixed, group_contiguous_block_spans as core_group_spans,
};

use crate::KvError;

/// Abstract per-token boundary metadata (decision D24: decouples Co-Refresh from any tokenizer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenPieceInfo {
    /// Decoded UTF-8 piece text for this token position.
    pub text: String,
}

impl TokenPieceInfo {
    pub fn new(text: impl Into<String>) -> Self {
        Self { text: text.into() }
    }

    pub fn has_newline(&self) -> bool {
        self.text.contains('\n')
    }

    pub fn is_sentence_or_para_boundary(&self) -> bool {
        self.has_newline()
            || self.text.ends_with('.')
            || self.text.ends_with('?')
            || self.text.ends_with('!')
            || self.text.ends_with('。')
            || self.text.ends_with('．')
    }
}

/// Checks whether a trimmed line matches a structural section/code/table header
/// (`evidence_refresh.py:24-29`).
pub fn is_section_header_line(line: &str) -> bool {
    let s = line.trim_start();
    if s.is_empty() {
        return false;
    }
    // Markdown heading `#{1,6} \S`
    let hashes = s.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hashes) {
        let rest = &s[hashes..];
        if rest.starts_with(char::is_whitespace) && !rest.trim().is_empty() {
            return true;
        }
    }
    // Code declarations
    for kw in [
        "class ",
        "def ",
        "async def ",
        "function ",
        "interface ",
        "struct ",
        "enum ",
        "module ",
        "namespace ",
    ] {
        if let Some(after) = s.strip_prefix(kw) {
            let trimmed = after.trim_start();
            if trimmed
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            {
                return true;
            }
        }
    }
    // Structural section keywords
    for kw in [
        "Chapter ",
        "Section ",
        "Part ",
        "Table ",
        "Appendix ",
        "Passage ",
        "Document ",
        "File ",
    ] {
        if let Some(after) = s.strip_prefix(kw) {
            if !after.trim().is_empty() {
                return true;
            }
        }
    }
    // Markdown table row `|...|...|`
    if s.starts_with('|') && s.matches('|').count() >= 3 {
        return true;
    }
    false
}

/// Locates the nearest enclosing section/code/table header preceding `span_start`
/// (`evidence_refresh.py:32-70`).
pub fn find_enclosing_section_header(
    pieces: &[TokenPieceInfo],
    span_start: usize,
    min_t: usize,
    lookback_tokens: usize,
    max_header_tokens: usize,
) -> Option<(usize, usize)> {
    if span_start <= min_t || lookback_tokens == 0 || span_start > pieces.len() {
        return None;
    }
    let lo = min_t.max(span_start.saturating_sub(lookback_tokens));
    let mut line_end = span_start;
    let mut cur = span_start;
    while cur > lo {
        let mut pos = cur - 1;
        while pos > lo {
            if pieces[pos - 1].has_newline() {
                break;
            }
            pos -= 1;
        }
        let line_start = pos;
        let line_len = line_end - line_start;
        if line_len >= 2 && line_len <= max_header_tokens * 2 {
            let mut text = String::new();
            for p in &pieces[line_start..line_end] {
                text.push_str(&p.text);
            }
            let trimmed = text.trim();
            if !trimmed.is_empty() && is_section_header_line(trimmed) {
                let hdr_end = line_end.min(line_start + max_header_tokens);
                return Some((line_start, hdr_end));
            }
        }
        line_end = line_start;
        cur = line_start;
    }
    None
}

/// Merges sorted block IDs into half-open spans `[(start_bid, end_bid_excl), ...]`
/// delegating to `lux_verified_core::state_machine::group_contiguous_block_spans`.
pub fn group_contiguous_block_spans(
    block_ids: &[usize],
    bridge_gap_blocks: usize,
    max_span_blocks: usize,
) -> Vec<(usize, usize)> {
    core_group_spans(
        block_ids,
        bridge_gap_blocks as i64,
        max_span_blocks as i64,
    )
    .unwrap_or_default()
}

/// Expands `[t0, t1)` up to `halo` tokens on each side to align with paragraph/sentence boundaries
/// (`evidence_refresh.py:105-138`, D24).
pub fn snap_span_to_boundary(
    pieces: &[TokenPieceInfo],
    t0: usize,
    t1: usize,
    min_t: usize,
    max_t: usize,
    halo: usize,
) -> (usize, usize) {
    if halo == 0 || pieces.is_empty() {
        return (t0, t1);
    }
    let lo_lim = min_t.max(t0.saturating_sub(halo));
    let hi_lim = max_t.min(pieces.len()).min(t1.saturating_add(halo));

    let mut new_t0 = lo_lim;
    for pos in (lo_lim + 1..=t0).rev() {
        if pos - 1 < pieces.len() && pieces[pos - 1].is_sentence_or_para_boundary() {
            new_t0 = pos;
            break;
        }
    }

    let mut new_t1 = hi_lim;
    for (pos, piece) in pieces.iter().enumerate().take(hi_lim).skip(t1) {
        if piece.is_sentence_or_para_boundary() {
            new_t1 = pos + 1;
            break;
        }
    }
    (new_t0, new_t1)
}

/// Options for [`build_evidence_refresh_token_ids`].
#[derive(Clone, Debug)]
pub struct RefreshSpanConfig {
    pub sink_tokens: usize,
    pub block_size: usize,
    pub doc_len: usize,
    pub max_refresh_tokens: usize,
    pub bridge_gap_blocks: usize,
    pub max_span_blocks: usize,
    pub boundary_halo: usize,
    pub preserve_section_headers: bool,
    pub header_lookback_tokens: usize,
}

impl Default for RefreshSpanConfig {
    fn default() -> Self {
        Self {
            sink_tokens: 64,
            block_size: 32,
            doc_len: 0,
            max_refresh_tokens: 768,
            bridge_gap_blocks: 5,
            max_span_blocks: 14,
            boundary_halo: 36,
            preserve_section_headers: false,
            header_lookback_tokens: 384,
        }
    }
}

/// Assembles a compact chronological token-ID mini-chunk from highest-scoring promoted spans,
/// with optional boundary snapping and section-header preservation (`evidence_refresh.py:141-242`).
pub fn build_evidence_refresh_token_ids(
    prompt_ids: &[u32],
    promoted_block_ids: &[usize],
    cfg: &RefreshSpanConfig,
    separator_ids: &[u32],
    block_scores: Option<&[f64]>,
    pieces: Option<&[TokenPieceInfo]>,
) -> Vec<u32> {
    let spans = group_contiguous_block_spans(
        promoted_block_ids,
        cfg.bridge_gap_blocks,
        cfg.max_span_blocks,
    );
    if spans.is_empty() {
        return Vec::new();
    }
    let doc_len = cfg.doc_len.min(prompt_ids.len());

    let mut scored_spans: Vec<(usize, usize)> = spans;
    if let Some(scores) = block_scores {
        if !scores.is_empty() {
            scored_spans.sort_by(|a, b| {
                let sa = (a.0..a.1.min(scores.len()))
                    .map(|idx| scores[idx])
                    .fold(0.0f64, f64::max);
                let sb = (b.0..b.1.min(scores.len()))
                    .map(|idx| scores[idx])
                    .fold(0.0f64, f64::max);
                sb.total_cmp(&sa).then_with(|| a.0.cmp(&b.0))
            });
        }
    }

    let mut chosen: Vec<(usize, usize)> = Vec::new();
    let mut used_toks = 0usize;
    for (b0, b1) in scored_spans {
        let t0 = cfg.sink_tokens.saturating_add(b0.saturating_mul(cfg.block_size));
        let t1 = doc_len.min(cfg.sink_tokens.saturating_add(b1.saturating_mul(cfg.block_size)));
        if t1 <= t0 {
            continue;
        }
        let (s0, s1) = match pieces {
            Some(pcs) if cfg.boundary_halo > 0 => {
                snap_span_to_boundary(pcs, t0, t1, cfg.sink_tokens, doc_len, cfg.boundary_halo)
            }
            _ => (t0, t1),
        };
        let seg_len = s1.saturating_sub(s0);
        let sep_extra = if chosen.is_empty() {
            0
        } else {
            separator_ids.len()
        };
        if used_toks + sep_extra + seg_len <= cfg.max_refresh_tokens {
            chosen.push((s0, s1));
            used_toks += sep_extra + seg_len;
        }
    }

    chosen.sort_by_key(|&(s0, _)| s0);
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s0, s1) in chosen {
        if let Some(last) = merged.last_mut() {
            if s0 <= last.1 + 4 {
                last.1 = last.1.max(s1);
                continue;
            }
        }
        merged.push((s0, s1));
    }

    if cfg.preserve_section_headers {
        if let Some(pcs) = pieces {
            if !merged.is_empty() {
                let mut with_headers: Vec<(usize, usize)> = Vec::new();
                let mut seen_hdrs: BTreeSet<(usize, usize)> = BTreeSet::new();
                let used_now: usize = merged.iter().map(|&(a, b)| b - a).sum();
                let mut rem_budget = cfg.max_refresh_tokens.saturating_sub(used_now);
                for &(s0, s1) in &merged {
                    if let Some(hdr) = find_enclosing_section_header(
                        pcs,
                        s0,
                        cfg.sink_tokens,
                        cfg.header_lookback_tokens,
                        24,
                    ) {
                        if !seen_hdrs.contains(&hdr) && hdr.1 <= s0 {
                            let h_len = hdr.1 - hdr.0;
                            if h_len <= rem_budget {
                                with_headers.push(hdr);
                                seen_hdrs.insert(hdr);
                                rem_budget -= h_len;
                            }
                        }
                    }
                    with_headers.push((s0, s1));
                }
                with_headers.sort_by_key(|&(s0, _)| s0);
                merged.clear();
                for (s0, s1) in with_headers {
                    if let Some(last) = merged.last_mut() {
                        if s0 <= last.1 + 2 {
                            last.1 = last.1.max(s1);
                            continue;
                        }
                    }
                    merged.push((s0, s1));
                }
            }
        }
    }

    let mut out = Vec::new();
    for (idx, (s0, s1)) in merged.into_iter().enumerate() {
        if idx > 0 && !out.is_empty() && !separator_ids.is_empty() {
            out.extend_from_slice(separator_ids);
        }
        out.extend_from_slice(&prompt_ids[s0..s1]);
    }
    out
}

/// Elastic `S_max` Saturation & Marginal-SNR Knee-Stopping Rule (`evidence_refresh.py:278-304`).
pub fn compute_elastic_refresh_budget(
    block_scores: &[f64],
    s_max: usize,
    n_cold_slots: usize,
    recent_window: usize,
    block_size: usize,
    is_mcq_or_diffuse: bool,
) -> usize {
    let s_free = s_max
        .saturating_sub(n_cold_slots)
        .saturating_sub(recent_window)
        .max(256);
    let m_upper = if is_mcq_or_diffuse { 2560 } else { 1408 };
    let tau_knee = if is_mcq_or_diffuse { 0.12 } else { 0.25 };

    let mut ranked: Vec<f64> = block_scores
        .iter()
        .copied()
        .filter(|&x| x.is_finite() && x > 0.0)
        .collect();
    if ranked.is_empty() {
        return s_free.min(m_upper);
    }
    ranked.sort_by(|a, b| b.total_cmp(a));
    let r1 = ranked[0].max(1e-9);
    let n_above = ranked.iter().filter(|&&r| (r / r1) >= tau_knee).count();
    let knee_toks = (n_above.saturating_mul(block_size)).max(512);
    s_free.min(m_upper).min(knee_toks)
}

/// Verified integer-scaled wrapper around `lux_verified_core::state_machine::elastic_refresh_budget`.
pub fn compute_elastic_refresh_budget_exact(
    scaled_scores: &[i64],
    s_max: i64,
    n_cold_slots: i64,
    recent_window: i64,
    block_size: i64,
    is_mcq_or_diffuse: bool,
) -> Option<i64> {
    elastic_refresh_budget(
        fixes_fixed(),
        scaled_scores,
        s_max,
        n_cold_slots,
        recent_window,
        block_size,
        is_mcq_or_diffuse,
    )
}

/// Length-scaled non-positive compressed background gate (`<= min_gate <= 0.0`,
/// `evidence_refresh.py:379-403`).
///
/// Strictly `<= 0.0` so Zero-Breaker 0.0000% always holds.
pub fn compute_length_scaled_bg_gate(
    doc_len: usize,
    refresh_len: usize,
    min_gate: f64,
    bg_mass_frac: f64,
    max_position_embeddings: Option<usize>,
) -> f64 {
    let clamped_min = min_gate.min(0.0);
    let target_mass = (bg_mass_frac * (refresh_len.max(64) as f64)).max(1.0);
    let mut needed = -((doc_len.max(1) as f64) / target_mass).max(1.0).ln();
    if let Some(max_pos) = max_position_embeddings {
        if doc_len > max_pos {
            let extrap_ratio = (doc_len as f64) / (max_pos.max(1) as f64);
            needed -= (10.0 * extrap_ratio.max(1.0).log2() + 8.0).min(30.0);
        }
    }
    clamped_min.min(needed)
}

/// Fuses block-relevance scores across deep retrieval layers for multi-head consensus Co-Refresh
/// (`evidence_refresh.py:406-452`).
///
/// - `score_mat`: row-major `[n_layers, n_blocks]`
/// - `promoted_by_layer`: optional `(layer_id, promoted_bids)` pairs
/// - `layer_ids`: optional `[n_layers]` mapping rows to layer IDs
///
/// Returns `(ordered_candidate_block_ids, consensus_scores[n_blocks])`.
#[allow(clippy::too_many_arguments)]
pub fn fuse_multilayer_block_scores(
    score_mat: &[f64],
    n_layers: usize,
    n_blocks: usize,
    promoted_by_layer: Option<&[(usize, Vec<usize>)]>,
    layer_ids: Option<&[usize]>,
    deep_layer_fraction: f64,
    mean_weight: f64,
    top_k_blocks: usize,
) -> Result<(Vec<usize>, Vec<f64>), KvError> {
    if n_layers == 0 || n_blocks == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if score_mat.len() != n_layers * n_blocks {
        return Err(KvError::ShapeMismatch(
            "score_mat length != n_layers * n_blocks",
        ));
    }
    let start_row = (((n_layers as f64) * (1.0 - deep_layer_fraction)).round() as isize)
        .clamp(0, (n_layers - 1) as isize) as usize;
    let n_deep = n_layers - start_row;

    let mut norm_rows = vec![0.0f64; n_deep * n_blocks];
    for r in 0..n_deep {
        let row = &score_mat[(start_row + r) * n_blocks..(start_row + r + 1) * n_blocks];
        let mut rmax = 1e-9f64;
        for &v in row {
            let vp = v.max(0.0);
            if vp > rmax {
                rmax = vp;
            }
        }
        for b in 0..n_blocks {
            norm_rows[r * n_blocks + b] = row[b].max(0.0) / rmax;
        }
    }

    let wm = mean_weight.clamp(0.0, 1.0);
    let mut consensus = vec![0.0f64; n_blocks];
    for b in 0..n_blocks {
        let mut sum = 0.0f64;
        let mut mx = 0.0f64;
        for r in 0..n_deep {
            let v = norm_rows[r * n_blocks + b];
            sum += v;
            if v > mx {
                mx = v;
            }
        }
        consensus[b] = wm * (sum / (n_deep as f64)) + (1.0 - wm) * mx;
    }

    let mut cand: BTreeSet<usize> = BTreeSet::new();
    if let (Some(prom), Some(lids)) = (promoted_by_layer, layer_ids) {
        for &lid in lids.iter().take(n_layers).skip(start_row) {
            for (plid, bids) in prom {
                if *plid == lid {
                    for &bid in bids {
                        if bid < n_blocks {
                            cand.insert(bid);
                        }
                    }
                }
            }
        }
    }
    if cand.len() < top_k_blocks {
        let mut ranked: Vec<usize> = (0..n_blocks).collect();
        ranked.sort_by(|&a, &b| consensus[b].total_cmp(&consensus[a]).then_with(|| a.cmp(&b)));
        for bid in ranked.into_iter().take(top_k_blocks) {
            if consensus[bid] > 0.0 {
                cand.insert(bid);
            }
        }
    }

    let mut ordered: Vec<usize> = cand.into_iter().collect();
    ordered.sort_by(|&a, &b| consensus[b].total_cmp(&consensus[a]).then_with(|| a.cmp(&b)));
    ordered.truncate(top_k_blocks);
    Ok((ordered, consensus))
}

/// 1-Pass Suffix PMI De-Biasing for MCQ choice logits (`evidence_refresh.py:307-327`).
pub fn calibrate_mcq_choice_logits_pmi(
    ctx_logits: &[f64],
    prior_logits: &[f64],
    choice_token_ids: &[(char, usize)],
    alpha: f64,
) -> Result<(char, Vec<(char, f64)>), KvError> {
    if ctx_logits.is_empty() || prior_logits.is_empty() || choice_token_ids.is_empty() {
        return Err(KvError::InvalidParameter("logits and choice_token_ids must be non-empty"));
    }
    let log_softmax = |xs: &[f64]| -> Vec<f64> {
        let mx = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = mx + xs.iter().map(|&x| (x - mx).exp()).sum::<f64>().ln();
        xs.iter().map(|&x| x - lse).collect()
    };
    let c_lp = log_softmax(ctx_logits);
    let p_lp = log_softmax(prior_logits);
    let mut scores = Vec::with_capacity(choice_token_ids.len());
    for &(ch, tid) in choice_token_ids {
        if tid >= c_lp.len() || tid >= p_lp.len() {
            return Err(KvError::OutOfRange("choice token id out of logits bounds"));
        }
        scores.push((ch, c_lp[tid] - alpha * p_lp[tid]));
    }
    let mut best_ch = scores[0].0;
    let mut best_val = scores[0].1;
    for &(ch, sc) in scores.iter().skip(1) {
        if sc > best_val {
            best_val = sc;
            best_ch = ch;
        }
    }
    Ok((best_ch, scores))
}

/// Builds all `M` cyclic option permutations (`evidence_refresh.py:330-346`).
pub fn build_cyclic_mcq_shifts<'a>(
    options: &'a [&'a str],
    letters: &[char],
) -> Result<Vec<Vec<(char, &'a str)>>, KvError> {
    let m = options.len();
    if m == 0 || letters.len() < m {
        return Err(KvError::InvalidParameter("invalid MCQ options vs letters"));
    }
    let mut shifts = Vec::with_capacity(m);
    for s in 0..m {
        let mut row = Vec::with_capacity(m);
        for (j, &letter) in letters.iter().enumerate().take(m) {
            row.push((letter, options[(j + s) % m]));
        }
        shifts.push(row);
    }
    Ok(shifts)
}

//! Canonical `fp40`-ascending Byte-Engram scoring (`core/byte_engram.py`, map D4 & D12).
//!
//! Uses `lux_verified_core::engram_core` for all discrete hashing, 40-bit fingerprint folding,
//! word-token scanning, entity detection, and sealed posting array packing.
//!
//! Canonical order invariants (map **D4** & **D12**):
//! - Query fingerprints are deduplicated into a `BTreeMap<u64, f64>` (keeping max weight per
//!   `fp40`) and summed in **strictly ascending `fp40` order**, eliminating CPython set/dict
//!   summation-order nondeterminism.
//! - Output block rankings sort by descending score with ties broken by **ascending `block_id`**.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use lux_verified_core::engram_core::{
    fp40, is_ascii_digit, is_ascii_word, is_entity_token, poly_hash_utf8, rolling_hashes_utf8,
    word_token_spans, BID24_MASK,
};

/// Exact 102 ASCII-lowercased stopwords (`core/byte_engram.py:27-42`, `Lux.Exec.Engram.Tokens.stopwords`).
pub const CODE_STOPWORDS: &[&[u8]] = &[
    b"self", b"none", b"true", b"false", b"return", b"import", b"from", b"class",
    b"elif", b"else", b"while", b"break", b"continue", b"pass", b"with", b"yield",
    b"lambda", b"raise", b"except", b"finally", b"assert", b"global", b"nonlocal",
    b"this", b"that", b"const", b"function", b"public", b"private", b"static",
    b"void", b"string", b"number", b"boolean", b"null", b"undefined",
    b"what", b"when", b"where", b"which", b"whose", b"whom", b"were", b"been",
    b"have", b"does", b"about", b"after", b"before", b"between", b"into", b"over",
    b"under", b"their", b"there", b"these", b"those", b"would", b"could", b"should",
    b"based", b"only", b"following", b"document", b"passage", b"question", b"answer",
    b"text", b"provided", b"given", b"also", b"more", b"most", b"some", b"such",
    b"than", b"then", b"them", b"they", b"very", b"will", b"your", b"other",
    b"according", b"many", b"much", b"mentioned", b"explain", b"describe",
    b"provide", b"read", b"above", b"against", b"among", b"because", b"both",
    b"during", b"each", b"same", b"through", b"within", b"without",
];

/// Returns `true` if `lower_tok` (already ASCII-lowercased) is in [`CODE_STOPWORDS`].
#[inline]
pub fn is_code_stopword(lower_tok: &[u8]) -> bool {
    CODE_STOPWORDS.contains(&lower_tok)
}

/// ASCII-lowercases `bytes` (mirroring Python `bytes.lower()`).
#[inline]
pub fn lower_ascii_bytes(bytes: &[u8]) -> Vec<u8> {
    bytes
        .iter()
        .map(|&b| if b.is_ascii_uppercase() { b + 32 } else { b })
        .collect()
}

/// Extracts non-stopword identifier runs `[A-Za-z_][A-Za-z0-9_]{3,}` from the trailing
/// `trailing_bytes` of `data`, preserving first-occurrence order (`byte_engram.py:60-70`,
/// `Lux.Exec.Engram.Tokens.codeIdents`).
pub fn extract_code_identifiers(data: &[u8], trailing_bytes: usize) -> Vec<Vec<u8>> {
    let tail = if data.len() > trailing_bytes {
        &data[data.len() - trailing_bytes..]
    } else {
        data
    };
    let mut seen: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut out: Vec<Vec<u8>> = Vec::new();
    let n = tail.len();
    let mut i = 0usize;
    while i < n {
        if is_ascii_word(tail[i]) {
            let start = i;
            while i < n && is_ascii_word(tail[i]) {
                i += 1;
            }
            let run = &tail[start..i];
            let trimmed_start = run.iter().position(|&b| !is_ascii_digit(b)).unwrap_or(run.len());
            let ident = &run[trimmed_start..];
            if ident.len() >= 4 {
                let low = lower_ascii_bytes(ident);
                if !is_code_stopword(&low) {
                    let owned = ident.to_vec();
                    if seen.insert(owned.clone()) {
                        out.push(owned);
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

/// Extracts canonical query `(fp40, weight)` pairs sorted in **strictly ascending `fp40` order**
/// (`byte_engram.py:255-270`, map D4).
///
/// Weights follow v0.9:
/// - Rolling UTF-8 byte windows (`window_sizes`, e.g. `&[8, 16]`): `0.25`
/// - Case-folded standalone word tokens (`0x01 || lower(tok)`): `4.0` if entity else `2.5`
/// - Trailing-`trailing_bytes` code identifiers (default `512`): `4.0`
pub fn extract_query_weights_canonical(
    raw: &[u8],
    window_sizes: &[usize],
    trailing_bytes: usize,
) -> Vec<(u64, f64)> {
    let mut weights: BTreeMap<u64, f64> = BTreeMap::new();
    let mut upsert_max = |fp: u64, w: f64| {
        weights
            .entry(fp)
            .and_modify(|cur| {
                if w > *cur {
                    *cur = w;
                }
            })
            .or_insert(w);
    };

    for &w_sz in window_sizes {
        for h in rolling_hashes_utf8(w_sz, raw) {
            upsert_max(fp40(h), 0.25);
        }
    }

    for (start, len) in word_token_spans(raw) {
        let tok = &raw[start..start + len];
        let low = lower_ascii_bytes(tok);
        if !is_code_stopword(&low) {
            let mut prefixed = Vec::with_capacity(1 + low.len());
            prefixed.push(0x01);
            prefixed.extend_from_slice(&low);
            let fp = fp40(poly_hash_utf8(&prefixed));
            let w_tok = if is_entity_token(raw, start, tok) {
                4.0
            } else {
                2.5
            };
            upsert_max(fp, w_tok);
        }
    }

    for ident in extract_code_identifiers(raw, trailing_bytes) {
        let fp = fp40(poly_hash_utf8(&ident));
        upsert_max(fp, 4.0);
    }

    weights.into_iter().collect()
}

/// Canonical `fp40`-ascending IDF-weighted scoring against a sealed sorted `u64` posting array
/// (`byte_engram.py:273-296`, map **D4** & **D12**).
///
/// - `sealed_sorted`: strictly ascending packed `(fp40 << 24) | bid` array from
///   `lux_verified_core::engram_core::seal_postings`.
/// - `num_blocks`: total indexed blocks `N`.
/// - `query_weights`: arbitrary `(fp40, weight)` pairs (canonicalized internally into ascending
///   `fp40` order with max weight per duplicate `fp40`).
/// - `def_postings`: optional `(fp40, bid)` definition-site pairs receiving `2.0x` multiplier.
/// - `top_k`: optional cap on returned results.
///
/// Returns `(bid, score)` sorted by descending `score`, ties broken by ascending `bid` (D4/D12).
pub fn score_sealed_postings_canonical(
    sealed_sorted: &[u64],
    num_blocks: usize,
    query_weights: &[(u64, f64)],
    def_postings: &[(u64, u64)],
    top_k: Option<usize>,
) -> Vec<(u64, f64)> {
    if num_blocks == 0 || sealed_sorted.is_empty() || query_weights.is_empty() {
        return Vec::new();
    }

    // Canonicalize query weights into strictly ascending fp40 order (D4).
    let mut canonical_qw: BTreeMap<u64, f64> = BTreeMap::new();
    for &(fp, w) in query_weights {
        canonical_qw
            .entry(fp)
            .and_modify(|cur| {
                if w > *cur {
                    *cur = w;
                }
            })
            .or_insert(w);
    }

    let def_set: BTreeSet<(u64, u64)> = def_postings.iter().copied().collect();
    let mut scores: BTreeMap<u64, f64> = BTreeMap::new();
    let n_blocks_f = num_blocks as f64;

    // Sum strictly in ascending fp40 order (map D4).
    for (fp, q_w) in canonical_qw {
        let lo_key = fp << 24;
        let hi_key = lo_key | BID24_MASK;
        let i0 = sealed_sorted.partition_point(|&v| v < lo_key);
        let i1 = sealed_sorted.partition_point(|&v| v <= hi_key);
        let df = i1 - i0;
        if df == 0 {
            continue;
        }
        let idf = ((n_blocks_f + 1.0) / ((df as f64) + 1.0)).ln() + 1.0;
        let spec = if q_w >= 2.0 { idf * idf } else { idf };
        for &entry in &sealed_sorted[i0..i1] {
            let bid = entry & BID24_MASK;
            let w_mult = if def_set.contains(&(fp, bid)) { 2.0 } else { 1.0 };
            *scores.entry(bid).or_insert(0.0) += spec * q_w * w_mult;
        }
    }

    let mut ranked: Vec<(u64, f64)> = scores.into_iter().collect();
    // Descending score, ties broken by ascending bid (D4 / D12).
    ranked.sort_by(|a, b| match b.1.total_cmp(&a.1) {
        Ordering::Equal => a.0.cmp(&b.0),
        ord => ord,
    });
    if let Some(k) = top_k {
        ranked.truncate(k);
    }
    ranked
}

/// Convenience end-to-end query scoring over raw UTF-8 query bytes (`byte_engram.py:231-296`).
pub fn query_sealed_postings_canonical(
    sealed_sorted: &[u64],
    num_blocks: usize,
    query_bytes: &[u8],
    window_sizes: &[usize],
    def_postings: &[(u64, u64)],
    top_k: Option<usize>,
) -> Vec<(u64, f64)> {
    let qw = extract_query_weights_canonical(query_bytes, window_sizes, 512);
    score_sealed_postings_canonical(sealed_sorted, num_blocks, &qw, def_postings, top_k)
}

/// Union-bound heuristic collision upper bound (`byte_engram.py:787-796`, `BE-FPR-1`).
pub fn theoretical_step_fpr_upper_bound(num_indexed_windows: u64, num_query_probes: u64) -> f64 {
    let denom = (1u64 << 40) as f64;
    let prod = (num_indexed_windows as f64) * (num_query_probes as f64);
    (prod / denom).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lux_verified_core::engram_core::seal_postings;

    #[test]
    fn canonical_fp40_ascending_sum_is_permutation_invariant() {
        let pairs = vec![
            (100, 0),
            (100, 1),
            (200, 0),
            (300, 0),
            (300, 2),
            (400, 1),
            (400, 2),
        ];
        let sealed = seal_postings(&pairs, 10).unwrap();
        let qw_a = vec![(100, 0.25), (200, 2.5), (300, 4.0), (400, 2.5)];
        let qw_b = vec![(400, 2.5), (300, 4.0), (200, 2.5), (100, 0.25)];
        let defs = vec![(300, 0)];

        let res_a = score_sealed_postings_canonical(&sealed, 10, &qw_a, &defs, None);
        let res_b = score_sealed_postings_canonical(&sealed, 10, &qw_b, &defs, None);
        // Bit-identical f64 scores regardless of input query_weights order (D4)!
        assert_eq!(res_a.len(), res_b.len());
        for (a, b) in res_a.iter().zip(res_b.iter()) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1.to_bits(), b.1.to_bits());
        }
        // Block 0 has the 2x def-site bonus on fp=300 and should rank first
        assert_eq!(res_a[0].0, 0);
    }

    #[test]
    fn tie_breaking_is_ascending_block_id() {
        let pairs = vec![(500, 3), (500, 1), (500, 2)];
        let sealed = seal_postings(&pairs, 10).unwrap();
        let res = score_sealed_postings_canonical(&sealed, 10, &[(500, 2.5)], &[], None);
        let bids: Vec<u64> = res.iter().map(|&(b, _)| b).collect();
        assert_eq!(bids, vec![1, 2, 3]);
    }

    #[test]
    fn end_to_end_query_extraction_and_scoring() {
        let block0 = b"The Apollo_11 mission landed on Tranquility Base in 1969.";
        let block1 = b"Meanwhile Voyager_2 explored Neptune and Uranus later.";
        let mut pairs = Vec::new();
        for (bid, blk) in [(0u64, block0.as_slice()), (1u64, block1.as_slice())] {
            for &w in &[8usize, 16] {
                for h in rolling_hashes_utf8(w, blk) {
                    pairs.push((fp40(h), bid));
                }
            }
            for (st, len) in word_token_spans(blk) {
                let low = lower_ascii_bytes(&blk[st..st + len]);
                if !is_code_stopword(&low) {
                    let mut p = vec![0x01];
                    p.extend_from_slice(&low);
                    pairs.push((fp40(poly_hash_utf8(&p)), bid));
                }
            }
        }
        let sealed = seal_postings(&pairs, 2).unwrap();
        let ranked = query_sealed_postings_canonical(
            &sealed,
            2,
            b"When did Apollo_11 land on Tranquility?",
            &[8, 16],
            &[],
            Some(2),
        );
        assert!(!ranked.is_empty());
        assert_eq!(ranked[0].0, 0);
        assert_eq!(CODE_STOPWORDS.len(), 102);
    }
}

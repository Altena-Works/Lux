//! Byte-Engram core (`Lux.Exec.Engram.{Hash,Winnow,Tokens,Index}`):
//! - Fixed-base `1315423911` Mersenne-61 (`2^61 - 1`) polynomial & rolling hashes (`u128` products).
//! - Prefix-hash O(1) substring queries (`prefix_hashes_utf8` / `rolling_get`).
//! - 40-bit fingerprint folding (`fp40`) and 64-bit `(fp40 << 24) | bid` entry packing with the
//!   fixed `bid < 2^24` guard (map D2 / `BE-PACK-1`).
//! - Rightmost-minimum winnowing (`winnow_indices` / `winnow_hashes`, `BE-WIN-1`).
//! - Byte-level word-token / entity classifiers and `seal_postings` stop-gram pruning (`BE-IDX-2`).
#![allow(
    clippy::manual_checked_ops,
    clippy::implicit_saturating_sub,
    clippy::manual_map,
    clippy::question_mark,
    clippy::manual_range_contains,
    clippy::manual_div_ceil,
    clippy::manual_swap,
    reason = "explicit branches, matches, and primitive ops keep the extracted Lean first-order \
              without `?` or newer std methods unsupported by Aeneas"
)]

use alloc::vec::Vec;

/// `MERSENNE_61 = 2^61 - 1 = 2305843009213693951` (`byte_engram.py:72`).
pub const MERSENNE_61: u64 = (1u64 << 61) - 1;

/// `DEFAULT_HASH_BASE = 1315423911` (fixed in v1.0, map D3, `byte_engram.py:73`).
pub const DEFAULT_HASH_BASE: u64 = 1_315_423_911;

/// 40-bit fingerprint mask `2^40 - 1`.
pub const FP40_MASK: u64 = (1u64 << 40) - 1;
/// Exclusive 40-bit fingerprint upper bound `2^40`.
pub const FP40_LIMIT: u64 = 1u64 << 40;
/// 24-bit block id mask `2^24 - 1`.
pub const BID24_MASK: u64 = (1u64 << 24) - 1;
/// Exclusive 24-bit block id upper bound `2^24`.
pub const BID24_LIMIT: u64 = 1u64 << 24;

// ---- Mersenne-61 arithmetic & rolling hashes (Lux.Exec.Engram.Hash) ----

/// `(a * b) % MERSENNE_61` computed in `u128` (zero overflow for all `u64` inputs).
pub fn mersenne_mul_mod(a: u64, b: u64) -> u64 {
    let p: u128 = MERSENNE_61 as u128;
    let prod: u128 = (a as u128) * (b as u128);
    (prod % p) as u64
}

/// `(base ^ exp) % MERSENNE_61` by binary exponentiation.
pub fn mersenne_pow(base: u64, exp: u64) -> u64 {
    let mut res: u64 = 1;
    let mut b: u64 = base % MERSENNE_61;
    let mut e: u64 = exp;
    while e > 0 {
        if (e & 1) == 1 {
            res = mersenne_mul_mod(res, b);
        }
        b = mersenne_mul_mod(b, b);
        e >>= 1;
    }
    res
}

/// One step of `poly_hash_utf8`: `(acc * DEFAULT_HASH_BASE + (byte + 1)) % MERSENNE_61`.
pub fn hash_step(acc: u64, byte: u8) -> u64 {
    let p: u128 = MERSENNE_61 as u128;
    let a: u128 = (acc % MERSENNE_61) as u128;
    let prod: u128 = a * (DEFAULT_HASH_BASE as u128);
    let sum: u128 = prod + ((byte as u128) + 1u128);
    (sum % p) as u64
}

/// `poly_hash_utf8(data)` with fixed base `1315423911` (`Lux.Exec.Engram.Hash.polyHashN`).
pub fn poly_hash_utf8(data: &[u8]) -> u64 {
    let mut acc: u64 = 0;
    let mut i: usize = 0;
    while i < data.len() {
        acc = hash_step(acc, data[i]);
        i += 1;
    }
    acc
}

/// One rolling-hash window slide (`Lux.Exec.Engram.Hash.slide`):
/// `((h + (P - (out + 1) * bp % P)) % P * BASE + (inn + 1)) % P`.
pub fn rolling_slide(bp: u64, h: u64, out_byte: u8, in_byte: u8) -> u64 {
    let p: u128 = MERSENNE_61 as u128;
    let bp_mod: u128 = (bp % MERSENNE_61) as u128;
    let t: u64 = ((((out_byte as u128) + 1u128) * bp_mod) % p) as u64;
    let h_mod: u64 = h % MERSENNE_61;
    let removed: u64 = (((h_mod as u128) + ((MERSENNE_61 - t) as u128)) % p) as u64;
    hash_step(removed, in_byte)
}

/// `rolling_hashes_utf8(data, window)` (`Lux.Exec.Engram.Hash.rolling`): empty when `window == 0`
/// or `data.len() < window`, otherwise one hash per `window`-byte slice.
pub fn rolling_hashes_utf8(window: usize, data: &[u8]) -> Vec<u64> {
    let mut out: Vec<u64> = Vec::new();
    if window == 0 || data.len() < window {
        return out;
    }
    let bp = mersenne_pow(DEFAULT_HASH_BASE, (window - 1) as u64);
    let mut h: u64 = 0;
    let mut init_i: usize = 0;
    while init_i < window {
        h = hash_step(h, data[init_i]);
        init_i += 1;
    }
    out.push(h);
    let steps = data.len() - window;
    let mut i: usize = 0;
    while i < steps {
        h = rolling_slide(bp, h, data[i], data[i + window]);
        out.push(h);
        i += 1;
    }
    out
}

/// Prefix hashes `pre[i] = poly_hash_utf8(&data[..i])` for `i = 0..=data.len()`
/// (`Lux.Exec.Engram.Hash.prefixHashes`).
pub fn prefix_hashes_utf8(data: &[u8]) -> Vec<u64> {
    let mut pre: Vec<u64> = Vec::new();
    let mut h: u64 = 0;
    pre.push(h);
    let mut i: usize = 0;
    while i < data.len() {
        h = hash_step(h, data[i]);
        pre.push(h);
        i += 1;
    }
    pre
}

/// Hash of `data[i..j]` from its [`prefix_hashes_utf8`] table (`Lux.Exec.Engram.Hash.rollingGet`).
/// Returns `None` if `i > j` or `j >= pre.len()`.
pub fn rolling_get(pre: &[u64], i: usize, j: usize) -> Option<u64> {
    if i > j || j >= pre.len() {
        return None;
    }
    let len = (j - i) as u64;
    let bp = mersenne_pow(DEFAULT_HASH_BASE, len);
    let t = mersenne_mul_mod(pre[i], bp);
    let pj = pre[j] % MERSENNE_61;
    let p: u128 = MERSENNE_61 as u128;
    Some((((pj as u128) + ((MERSENNE_61 - t) as u128)) % p) as u64)
}

// ---- Fingerprint and 64-bit entry packing ----

/// 40-bit fingerprint folding `(h ^ (h >> 21)) & (2^40 - 1)` (`Lux.Exec.Engram.Hash.fp40`).
pub fn fp40(h: u64) -> u64 {
    (h ^ (h >> 21)) & FP40_MASK
}

/// Packs an already-folded 40-bit fingerprint and 24-bit block id into `(fp << 24) | bid`.
/// Returns `None` if `fp >= 2^40` or `bid >= 2^24` (map D2 / `BE-PACK-1`).
pub fn pack_entry_fp(fp: u64, bid: u64) -> Option<u64> {
    if fp < FP40_LIMIT && bid < BID24_LIMIT {
        Some((fp << 24) | bid)
    } else {
        None
    }
}

/// `pack_entry_u64(fingerprint_61, block_id)` (`Lux.Exec.Engram.Hash.packEntry`):
/// folds `h` with [`fp40`] and packs `(fp40(h) << 24) | bid`, rejecting `bid >= 2^24`.
pub fn pack_entry(h: u64, bid: u64) -> Option<u64> {
    if bid < BID24_LIMIT {
        Some((fp40(h) << 24) | bid)
    } else {
        None
    }
}

/// `unpack_entry_u64(v)` (`Lux.Exec.Engram.Hash.unpack`): returns `(fp40, bid)`.
pub fn unpack_entry(v: u64) -> (u64, u64) {
    ((v >> 24) & FP40_MASK, v & BID24_MASK)
}

// ---- Winnowing (Lux.Exec.Engram.Winnow) ----

/// Rightmost minimum index in `hashes[start..start + stride]` (`Lux.Exec.Engram.Winnow.argminR`).
/// Ties go to the rightmost index (`hashes[i] <= best_val`).
/// Returns `None` if `stride == 0` or `start + stride > hashes.len()`.
pub fn argmin_right(hashes: &[u64], start: usize, stride: usize) -> Option<usize> {
    if stride == 0 || start > hashes.len() || stride > hashes.len() - start {
        return None;
    }
    let mut best_idx = start;
    let mut best_val = hashes[start];
    let mut offset: usize = 1;
    while offset < stride {
        let idx = start + offset;
        let val = hashes[idx];
        if val <= best_val {
            best_idx = idx;
            best_val = val;
        }
        offset += 1;
    }
    Some(best_idx)
}

/// Selected indices of `winnow_hashes(hashes, stride)` (`Lux.Exec.Engram.Winnow.winnowIdx`):
/// keeps all indices when `stride <= 1` or `hashes.len() <= stride`, otherwise slides a window
/// of width `stride` taking the rightmost minimum and dropping consecutive duplicate indices.
pub fn winnow_indices(hashes: &[u64], stride: usize) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    let n = hashes.len();
    if stride <= 1 || n <= stride {
        let mut i: usize = 0;
        while i < n {
            out.push(i);
            i += 1;
        }
        return out;
    }
    let windows = n - stride + 1;
    let mut last: Option<usize> = None;
    let mut s: usize = 0;
    while s < windows {
        match argmin_right(hashes, s, stride) {
            None => {}
            Some(m) => {
                let is_dup = match last {
                    None => false,
                    Some(prev) => prev == m,
                };
                if !is_dup {
                    out.push(m);
                    last = Some(m);
                }
            }
        }
        s += 1;
    }
    out
}

/// `winnow_hashes(hashes, stride)` (`Lux.Exec.Engram.Winnow.winnow`).
pub fn winnow(hashes: &[u64], stride: usize) -> Vec<u64> {
    let idxs = winnow_indices(hashes, stride);
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < idxs.len() {
        out.push(hashes[idxs[i]]);
        i += 1;
    }
    out
}

// ---- Token byte scanners (Lux.Exec.Engram.Tokens) ----

pub fn is_ascii_digit(b: u8) -> bool {
    b >= b'0' && b <= b'9'
}

pub fn is_ascii_upper(b: u8) -> bool {
    b >= b'A' && b <= b'Z'
}

pub fn is_ascii_lower(b: u8) -> bool {
    b >= b'a' && b <= b'z'
}

/// `[A-Za-z0-9_]` (`Lux.Exec.Engram.Tokens.isWord`).
pub fn is_ascii_word(b: u8) -> bool {
    is_ascii_digit(b) || is_ascii_upper(b) || is_ascii_lower(b) || b == b'_'
}

/// `[ \t]` (`Lux.Exec.Engram.Tokens.isSpTab`).
pub fn is_sp_tab(b: u8) -> bool {
    b == b' ' || b == b'\t'
}

/// Returns `(start, len)` spans of maximal `[A-Za-z0-9_]` runs of length `>= 4` not adjacent to
/// `'-'` (`Lux.Exec.Engram.Tokens.wordTokens`).
pub fn word_token_spans(data: &[u8]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    let n = data.len();
    let mut i: usize = 0;
    while i < n {
        if is_ascii_word(data[i]) {
            let start = i;
            while i < n && is_ascii_word(data[i]) {
                i += 1;
            }
            let len = i - start;
            let before_hyphen = start > 0 && data[start - 1] == b'-';
            let after_hyphen = i < n && data[i] == b'-';
            if len >= 4 && !before_hyphen && !after_hyphen {
                out.push((start, len));
            }
        } else {
            i += 1;
        }
    }
    out
}

/// `_is_entity_token(raw, start, tok)` (`Lux.Exec.Engram.Tokens.isEntity`).
pub fn is_entity_token(raw: &[u8], start: usize, tok: &[u8]) -> bool {
    if tok.is_empty() {
        return false;
    }
    let mut i: usize = 0;
    while i < tok.len() {
        let b = tok[i];
        if b == b'_' || is_ascii_digit(b) || (i > 0 && is_ascii_upper(b)) {
            return true;
        }
        i += 1;
    }
    if is_ascii_upper(tok[0]) {
        let mut pos = if start < raw.len() { start } else { raw.len() };
        while pos > 0 && is_sp_tab(raw[pos - 1]) {
            pos -= 1;
        }
        if pos == 0 {
            false
        } else {
            let c = raw[pos - 1];
            c != b'.' && c != b'?' && c != b'!' && c != b':' && c != b'\n' && c != b'\r'
        }
    } else {
        false
    }
}

// ---- Index stop-gram pruning & sealing (Lux.Exec.Engram.Index) ----

/// `max(2, ceil(num_blocks * 0.25)) = max(2, (num_blocks + 3) / 4)` (`Lux.Exec.Engram.Index.dfCap`).
/// Returns `None` if `num_blocks + 3` overflows `u64`.
pub fn df_cap(num_blocks: u64) -> Option<u64> {
    if num_blocks > u64::MAX - 3 {
        None
    } else {
        let q = (num_blocks + 3) / 4;
        Some(if q < 2 { 2 } else { q })
    }
}

/// Stop-gram pruning predicate (`byte_engram.py:221`, `Lux.Exec.Engram.Index.prunedIn`):
/// `num_blocks >= 16 && doc_freq > df_cap(num_blocks)`.
pub fn is_pruned(num_blocks: u64, doc_freq: u64) -> Option<bool> {
    match df_cap(num_blocks) {
        None => None,
        Some(cap) => Some(num_blocks >= 16 && doc_freq > cap),
    }
}

fn pair_lt(a: (u64, u64), b: (u64, u64)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
}

/// Canonicalizes `(fp, bid)` postings (sort lexicographically, deduplicate), prunes stop-grams
/// when `num_blocks >= 16`, packs with `pack_entry_fp` (`fp < 2^40`, `bid < 2^24`), and returns
/// the strictly increasing sealed `u64` array (`Lux.Exec.Engram.Index.seal` under `.fixed`).
pub fn seal_postings(pairs: &[(u64, u64)], num_blocks: u64) -> Option<Vec<u64>> {
    let cap = match df_cap(num_blocks) {
        None => return None,
        Some(c) => c,
    };

    // Copy and insertion-sort lexicographically by (fp, bid).
    let mut sorted: Vec<(u64, u64)> = Vec::new();
    let mut i: usize = 0;
    while i < pairs.len() {
        sorted.push(pairs[i]);
        let mut j = sorted.len() - 1;
        while j > 0 && pair_lt(sorted[j], sorted[j - 1]) {
            let tmp = sorted[j - 1];
            sorted[j - 1] = sorted[j];
            sorted[j] = tmp;
            j -= 1;
        }
        i += 1;
    }

    // Deduplicate adjacent identical (fp, bid) pairs.
    let mut canon: Vec<(u64, u64)> = Vec::new();
    let mut k: usize = 0;
    while k < sorted.len() {
        let cur = sorted[k];
        let mut push_it = canon.is_empty();
        if !push_it {
            let prev = canon[canon.len() - 1];
            if prev.0 != cur.0 || prev.1 != cur.1 {
                push_it = true;
            }
        }
        if push_it {
            canon.push(cur);
        }
        k += 1;
    }

    // Prune stop-grams by contiguous fp runs and pack each surviving entry.
    let mut sealed: Vec<u64> = Vec::new();
    let mut ok = true;
    let mut pos: usize = 0;
    while ok && pos < canon.len() {
        let fp = canon[pos].0;
        let mut end = pos + 1;
        while end < canon.len() && canon[end].0 == fp {
            end += 1;
        }
        let df = (end - pos) as u64;
        let drop_fp = num_blocks >= 16 && df > cap;
        if !drop_fp {
            let mut m = pos;
            while ok && m < end {
                match pack_entry_fp(canon[m].0, canon[m].1) {
                    None => ok = false,
                    Some(word) => sealed.push(word),
                }
                m += 1;
            }
        }
        pos = end;
    }
    if !ok {
        return None;
    }

    // Because `canon` is strictly ascending in `(fp, bid)` and `bid < 2^24`, `sealed` is already
    // strictly increasing in `u64` value; sort-verify is guaranteed by construction.
    Some(sealed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lean_hash_vectors() {
        assert_eq!(MERSENNE_61, 2_305_843_009_213_693_951);
        assert_eq!(poly_hash_utf8(b""), 0);
        assert_eq!(poly_hash_utf8(&[0]), 1);
        assert_eq!(poly_hash_utf8(b"a"), 98);
        assert_eq!(poly_hash_utf8(b"ab"), 128_911_543_377);
        assert_eq!(fp40((1u64 << 61) - 2), 1);
        assert_eq!(pack_entry_fp(1, 5), Some(0x0100_0005));
        assert_eq!(unpack_entry(0x0100_0005), (1, 5));
        // tv_pack_alias: fixed rejects bid >= 2^24
        assert_eq!(pack_entry_fp(4, BID24_LIMIT + 5), None);
        assert_eq!(pack_entry(4, BID24_LIMIT + 5), None);
        assert_eq!(pack_entry(4, BID24_LIMIT), None);
        assert_eq!(pack_entry_fp(FP40_LIMIT, 0), None);
        assert!(pack_entry(MERSENNE_61 - 1, BID24_MASK).is_some());
    }

    #[test]
    fn rolling_and_prefix_match_direct_poly_hash() {
        let data = b"The quick brown fox jumps over the lazy dog 0123456789 \x00\xff!";
        let pre = prefix_hashes_utf8(data);
        assert_eq!(pre.len(), data.len() + 1);

        for w in [0usize, 1, 2, 4, 8, 16, data.len(), data.len() + 1] {
            let rh = rolling_hashes_utf8(w, data);
            if w == 0 || w > data.len() {
                assert!(rh.is_empty());
            } else {
                assert_eq!(rh.len(), data.len() - w + 1);
                for (k, &h) in rh.iter().enumerate() {
                    let direct = poly_hash_utf8(&data[k..k + w]);
                    assert_eq!(h, direct, "w={w} k={k}");
                    assert_eq!(rolling_get(&pre, k, k + w), Some(direct));
                    assert!(h < MERSENNE_61);
                }
            }
        }
        assert_eq!(rolling_get(&pre, 5, 4), None);
        assert_eq!(rolling_get(&pre, 0, pre.len()), None);
    }

    #[test]
    fn lean_winnow_vectors() {
        // tv_ties: ties go rightmost
        assert_eq!(winnow_indices(&[1, 1, 1], 2), vec![1, 2]);
        assert_eq!(winnow_indices(&[3, 1, 1, 2], 2), vec![1, 2]);
        // tv_short
        assert_eq!(winnow(&[5, 4, 3], 3), vec![5, 4, 3]);
        assert_eq!(winnow(&[5, 4, 3], 1), vec![5, 4, 3]);
        assert_eq!(winnow(&[5, 4, 3], 0), vec![5, 4, 3]);
        // tv_classic
        let classic = [
            77u64, 74, 42, 17, 98, 50, 17, 98, 8, 88, 67, 39, 77, 74, 42, 17, 98,
        ];
        assert_eq!(winnow(&classic, 4), vec![17, 17, 8, 39, 17]);
        // Coverage property: every stride-window contains a selected index
        let idxs = winnow_indices(&classic, 4);
        for s in 0..=(classic.len() - 4) {
            assert!(idxs.iter().any(|&i| s <= i && i < s + 4));
        }
        assert_eq!(argmin_right(&classic, 0, 0), None);
        assert_eq!(argmin_right(&classic, classic.len(), 1), None);
    }

    #[test]
    fn token_scanners_and_seal_postings() {
        // tv_wordTokens
        let spans = word_token_spans(b"abc-defg hij_k1 x-yz9999 Long_run");
        let starts: Vec<usize> = spans.iter().map(|s| s.0).collect();
        assert_eq!(starts, vec![9, 25]);
        // tv_isEntity
        assert!(!is_entity_token(b"Hello. World", 7, b"World"));
        assert!(is_entity_token(b"say World", 4, b"World"));
        assert!(is_entity_token(b"foo_bar", 0, b"foo_bar"));

        // tv_dfCap
        assert_eq!(df_cap(0), Some(2));
        assert_eq!(df_cap(16), Some(4));
        assert_eq!(df_cap(17), Some(5));
        assert_eq!(df_cap(100), Some(25));
        assert_eq!(df_cap(u64::MAX), None);
        assert_eq!(is_pruned(16, 4), Some(false));
        assert_eq!(is_pruned(16, 5), Some(true));
        assert_eq!(is_pruned(15, 10), Some(false));

        // seal_postings deduplicates, prunes stop-grams, rejects bid >= 2^24, stays strictly sorted
        let mut pairs = vec![(10, 2), (10, 1), (10, 2)];
        // fp=99 appears in 5 blocks with num_blocks=16 -> df_cap=4 -> pruned!
        for b in 0..5 {
            pairs.push((99, b));
        }
        let sealed = seal_postings(&pairs, 16).unwrap();
        assert_eq!(
            sealed,
            vec![
                pack_entry_fp(10, 1).unwrap(),
                pack_entry_fp(10, 2).unwrap()
            ]
        );
        // Reject bid >= 2^24 on surviving posting
        assert_eq!(seal_postings(&[(1, BID24_LIMIT)], 6), None);
        // Pruned stop-gram with large bid is dropped before packing (matches Lean `kept` then `pack`)
        let pruned_big: Vec<(u64, u64)> = (0..5).map(|i| (7, BID24_LIMIT + i)).collect();
        assert_eq!(seal_postings(&pruned_big, 16), Some(vec![]));
    }
}

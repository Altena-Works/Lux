//! Two-level hierarchy `C = (c1, c2)` over the 0-indexed post-sink token stream: the three discrete
//! surfaces of `Photon.Bridge` (`D:/works/lux-formal/Photon/Bridge.lean`), one function per
//! definition at levels 1 and 2.
//!
//! - Surface 1, index partition: `unitOf` ([`unit_of_l1`], [`unit_of_l2`]), `parent` ([`parent`],
//!   [`lux_parent`]), `childOffset` ([`child_offset`]), `tokOffset` ([`tok_offset_l1`],
//!   [`tok_offset_l2`]).
//! - Surface 2, token spans: `span0` ([`span0_l1`], [`span0_l2`]) and its inclusive form
//!   `span0_eq_Icc` ([`span0_inclusive_l1`], [`span0_inclusive_l2`]).
//! - Surface 3, KV counts: `unitsDone` ([`units_done_l1`], [`units_done_l2`]), `kvStacked`
//!   ([`kv_stacked_2`]), `kvTop` ([`kv_top_2`]), the trailing leaves of `unitsDone_split`
//!   ([`trailing_l1`]).
//!
//! Lux v0.9 counts only the flushed stream `n_flushed = max(0, total - sink - recent_window)`
//! ([`flushed_tokens`], [`lux_v09_complete_counts`]); spec §1.1 Tier 1.
//!
//! Contract: Bridge assumes `C_l >= 1`; Lean's `b / 0 = 0` has no Rust counterpart. Every function
//! returns `None` when a chunk length is `0` or a product or sum exceeds `u64::MAX`, and otherwise
//! `Some` of the Bridge value. Arithmetic is the explicit-guard style of the R0-B spike (no
//! `checked_*`, no `?`), so the extracted Lean stays on primitive `+`, `*`, `/`, `%`.
#![allow(
    clippy::manual_checked_ops,
    clippy::implicit_saturating_sub,
    clippy::manual_map,
    reason = "explicit branches and matches keep the extracted Lean to primitive operators and \
              first-order code (no closures), as in the R0-B spike"
)]

fn add(a: u64, b: u64) -> Option<u64> {
    if a > u64::MAX - b {
        None
    } else {
        Some(a + b)
    }
}

fn mul(a: u64, b: u64) -> Option<u64> {
    if b != 0 && a > u64::MAX / b {
        None
    } else {
        Some(a * b)
    }
}

fn div(n: u64, d: u64) -> Option<u64> {
    if d == 0 {
        None
    } else {
        Some(n / d)
    }
}

fn rem(n: u64, d: u64) -> Option<u64> {
    if d == 0 {
        None
    } else {
        Some(n % d)
    }
}

/// `C_{≤2} = c1 * c2` (`Cle C 2`); `None` if either length is `0` or the product overflows.
pub fn cle2(c1: u64, c2: u64) -> Option<u64> {
    if c1 == 0 || c2 == 0 {
        None
    } else {
        mul(c1, c2)
    }
}

/// Level-1 unit (leaf block) of token `b`: `b / c1` (`unitOf C 1`).
pub fn unit_of_l1(c1: u64, b: u64) -> Option<u64> {
    div(b, c1)
}

/// Level-2 unit (parent) of token `b`: `b / (c1 * c2)` (`unitOf C 2`).
pub fn unit_of_l2(c1: u64, c2: u64, b: u64) -> Option<u64> {
    match cle2(c1, c2) {
        None => None,
        Some(c) => div(b, c),
    }
}

/// Parent of unit `j` one level down: `j / c_l` (`parent C l`).
pub fn parent(c_l: u64, j: u64) -> Option<u64> {
    div(j, c_l)
}

/// Lux's parent index `b // G` of leaf block `b` (`luxParent`, equal to `parent` by
/// `luxParent_eq_parent`).
pub fn lux_parent(g: u64, b: u64) -> Option<u64> {
    parent(g, b)
}

/// Position of unit `j` inside its parent: `j % c_l` (`childOffset C l`).
pub fn child_offset(c_l: u64, j: u64) -> Option<u64> {
    rem(j, c_l)
}

/// Position of token `b` inside its leaf block: `b % c1` (`tokOffset C 1`).
pub fn tok_offset_l1(c1: u64, b: u64) -> Option<u64> {
    rem(b, c1)
}

/// Position of token `b` inside its parent's span: `b % (c1 * c2)` (`tokOffset C 2`).
pub fn tok_offset_l2(c1: u64, c2: u64, b: u64) -> Option<u64> {
    match cle2(c1, c2) {
        None => None,
        Some(c) => rem(b, c),
    }
}

/// Half-open `[g * c, (g + 1) * c)` for a unit of `c >= 1` tokens.
fn span_half_open(c: u64, g: u64) -> Option<(u64, u64)> {
    if c == 0 {
        None
    } else {
        match mul(g, c) {
            None => None,
            Some(start) => match add(g, 1) {
                None => None,
                Some(g1) => match mul(g1, c) {
                    None => None,
                    Some(end) => Some((start, end)),
                },
            },
        }
    }
}

/// Closed `[g * c, g * c + c - 1]` for a unit of `c >= 1` tokens (Lux's `end_pos = start + size - 1`).
/// Defined up to `end = u64::MAX`, one unit further than [`span_half_open`].
fn span_inclusive(c: u64, g: u64) -> Option<(u64, u64)> {
    if c == 0 {
        None
    } else {
        match mul(g, c) {
            None => None,
            Some(start) => match add(start, c - 1) {
                None => None,
                Some(end) => Some((start, end)),
            },
        }
    }
}

/// Token span of leaf block `g`: half-open `[g * c1, (g + 1) * c1)` (`span0 C 1 g`).
pub fn span0_l1(c1: u64, g: u64) -> Option<(u64, u64)> {
    span_half_open(c1, g)
}

/// Token span of parent `g`: half-open `[g * c1 * c2, (g + 1) * c1 * c2)` (`span0 C 2 g`).
pub fn span0_l2(c1: u64, c2: u64, g: u64) -> Option<(u64, u64)> {
    match cle2(c1, c2) {
        None => None,
        Some(c) => span_half_open(c, g),
    }
}

/// [`span0_l1`] as a closed interval `[start, end_inclusive]` (`span0_eq_Icc`, `l = 1`).
pub fn span0_inclusive_l1(c1: u64, g: u64) -> Option<(u64, u64)> {
    span_inclusive(c1, g)
}

/// [`span0_l2`] as a closed interval `[start, end_inclusive]` (`span0_eq_Icc`, `l = 2`).
pub fn span0_inclusive_l2(c1: u64, c2: u64, g: u64) -> Option<(u64, u64)> {
    match cle2(c1, c2) {
        None => None,
        Some(c) => span_inclusive(c, g),
    }
}

/// Closed leaf blocks after `n` tokens: `n / c1` (`unitsDone C 1 n`).
pub fn units_done_l1(c1: u64, n: u64) -> Option<u64> {
    div(n, c1)
}

/// Complete parents after `n` tokens: `n / (c1 * c2)` (`unitsDone C 2 n`).
pub fn units_done_l2(c1: u64, c2: u64, n: u64) -> Option<u64> {
    match cle2(c1, c2) {
        None => None,
        Some(c) => div(n, c),
    }
}

/// Closed leaves no complete parent covers yet: `(n / c1) % c2` (`unitsDone_split`).
pub fn trailing_l1(c1: u64, c2: u64, n: u64) -> Option<u64> {
    match units_done_l1(c1, n) {
        None => None,
        Some(leaves) => rem(leaves, c2),
    }
}

/// Stacked KV entries over both levels: `n / c1 + n / (c1 * c2)` (`kvStacked C 2 n`).
pub fn kv_stacked_2(c1: u64, c2: u64, n: u64) -> Option<u64> {
    match units_done_l1(c1, n) {
        None => None,
        Some(leaves) => match units_done_l2(c1, c2, n) {
            None => None,
            Some(parents) => add(leaves, parents),
        },
    }
}

/// Top-level KV entries: `n / (c1 * c2)` (`kvTop C 2 n`).
pub fn kv_top_2(c1: u64, c2: u64, n: u64) -> Option<u64> {
    units_done_l2(c1, c2, n)
}

/// Flushed post-sink tokens `max(0, total - sink - recent_window)` (spec §1.1). Total: truncated
/// subtraction in two steps, so `sink + recent_window` is never formed.
pub fn flushed_tokens(total: u64, sink: u64, recent_window: u64) -> u64 {
    let after_sink = if total > sink { total - sink } else { 0 };
    if after_sink > recent_window {
        after_sink - recent_window
    } else {
        0
    }
}

/// Lux v0.9 Tier 1 counts for `C = (block_size, parent_group)` over the flushed stream:
/// `(closed_leaves, complete_parents, trailing_leaves)`. Counts the full-parent prefix only; the
/// remainder parent and the materialization thresholds are Tier 2 (V09-SG-4/5).
pub fn lux_v09_complete_counts(
    total: u64,
    sink: u64,
    recent_window: u64,
    block_size: u64,
    parent_group: u64,
) -> Option<(u64, u64, u64)> {
    let n = flushed_tokens(total, sink, recent_window);
    match units_done_l1(block_size, n) {
        None => None,
        Some(leaves) => match units_done_l2(block_size, parent_group, n) {
            None => None,
            Some(parents) => match trailing_l1(block_size, parent_group, n) {
                None => None,
                Some(trailing) => Some((leaves, parents, trailing)),
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map<T>(xs: impl IntoIterator<Item = u64>, f: impl Fn(u64) -> Option<T>) -> Vec<T> {
        xs.into_iter().map(|x| f(x).expect("defined for C_l >= 1")).collect()
    }

    /// `(level-1 units, level-2 units, stacked total, top total, trailing level-1 units)`.
    fn kv5(c1: u64, c2: u64, n: u64) -> Option<(u64, u64, u64, u64, u64)> {
        Some((
            units_done_l1(c1, n)?,
            units_done_l2(c1, c2, n)?,
            kv_stacked_2(c1, c2, n)?,
            kv_top_2(c1, c2, n)?,
            trailing_l1(c1, c2, n)?,
        ))
    }

    // ---- Photon.Bridge test vectors, C = (4, 4) ----

    #[test]
    fn tv_unit1_44() {
        assert_eq!(
            map(0..41, |b| unit_of_l1(4, b)),
            [
                0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6,
                7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10
            ]
        );
    }

    #[test]
    fn tv_unit2_44() {
        assert_eq!(
            map(0..41, |b| unit_of_l2(4, 4, b)),
            [
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2
            ]
        );
    }

    #[test]
    fn tv_parent2_44() {
        assert_eq!(map(0..12, |j| parent(4, j)), [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]);
        assert_eq!(map(0..12, |j| child_offset(4, j)), [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]);
    }

    #[test]
    fn tv_tok_offset2_44() {
        assert_eq!(
            map(0..20, |b| tok_offset_l2(4, 4, b)),
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3]
        );
    }

    #[test]
    fn tv_span_44() {
        assert_eq!(span0_l1(4, 0), Some((0, 4))); // {0, 1, 2, 3}
        assert_eq!(span0_l1(4, 9), Some((36, 40))); // {36, 37, 38, 39}
        assert_eq!(span0_l2(4, 4, 1), Some((16, 32))); // Ico 16 32
        assert_eq!(span0_l2(4, 4, 2), Some((32, 48))); // Ico 32 48
        // Paper's 1-indexed tokSpan H44 l (g + 1) = span0 C44 l g shifted by +1
        // (tokSpan_succ_eq_image), in closed form.
        let shift = |(s, e): (u64, u64)| (s + 1, e + 1);
        assert_eq!(span0_inclusive_l1(4, 10 - 1).map(shift), Some((37, 40))); // {37, .., 40}
        assert_eq!(span0_inclusive_l2(4, 4, 2 - 1).map(shift), Some((17, 32))); // Icc 17 32
    }

    #[test]
    fn tv_kv_44() {
        assert_eq!(
            map([0, 3, 4, 15, 16, 17, 40, 2048], |n| kv5(4, 4, n)),
            [
                (0, 0, 0, 0, 0),
                (0, 0, 0, 0, 0),
                (1, 0, 1, 0, 1),
                (3, 0, 3, 0, 3),
                (4, 1, 5, 1, 0),
                (4, 1, 5, 1, 0),
                (10, 2, 12, 2, 2),
                (512, 128, 640, 128, 0)
            ]
        );
    }

    /// `kvStacked C44 2 2048 = kvHier H44 = 640` and `kvTop C44 2 2048 = kvRec H44 = 128`
    /// (`H44.T = 2048`, `H44.M 1 = 512`, `H44.M 2 = 128` in `Photon.Paper.Cost`).
    #[test]
    fn tv_kv_h44() {
        assert_eq!(units_done_l1(4, 2048), Some(512));
        assert_eq!(units_done_l2(4, 4, 2048), Some(128));
        assert_eq!(kv_stacked_2(4, 4, 2048), Some(640));
        assert_eq!(kv_top_2(4, 4, 2048), Some(128));
    }

    // ---- Lux shapes ----

    #[test]
    fn tv_lux_parent() {
        assert_eq!(
            map([0, 15, 16, 31, 32, 127, 128], |b| lux_parent(16, b)),
            [0, 0, 1, 1, 2, 7, 8]
        );
        assert_eq!(map([0, 127, 128, 255, 256], |b| lux_parent(128, b)), [0, 0, 1, 1, 2]);
    }

    #[test]
    fn tv_lux_c() {
        assert_eq!(
            map([0, 31, 32, 511, 512, 1000, 4095, 4096], |t| {
                Some((unit_of_l1(32, t)?, unit_of_l2(32, 16, t)?))
            }),
            [(0, 0), (0, 0), (1, 0), (15, 0), (16, 1), (31, 1), (127, 7), (128, 8)]
        );
    }

    // ---- C_1 != C_2: these catch a port that swaps c1 and c2 ----

    #[test]
    fn tv_23() {
        assert_eq!(
            map(0..14, |b| unit_of_l1(2, b)),
            [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
        );
        assert_eq!(
            map(0..14, |b| unit_of_l2(2, 3, b)),
            [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2]
        );
        assert_eq!(
            map(0..14, |b| tok_offset_l1(2, b)),
            [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
        );
        assert_eq!(
            map(0..14, |b| tok_offset_l2(2, 3, b)),
            [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1]
        );
        assert_eq!(map(0..9, |j| parent(3, j)), [0, 0, 0, 1, 1, 1, 2, 2, 2]);
        assert_eq!(map(0..9, |j| child_offset(3, j)), [0, 1, 2, 0, 1, 2, 0, 1, 2]);
        assert_eq!(span0_l1(2, 0), Some((0, 2))); // {0, 1}
        assert_eq!(span0_l1(2, 4), Some((8, 10))); // {8, 9}
        assert_eq!(span0_l2(2, 3, 1), Some((6, 12))); // Ico 6 12
        assert_eq!(span0_l2(2, 3, 2), Some((12, 18))); // {12, .., 17}
    }

    #[test]
    fn tv_kv_23() {
        assert_eq!(
            map([0, 1, 2, 5, 6, 11, 12, 14, 20], |n| kv5(2, 3, n)),
            [
                (0, 0, 0, 0, 0),
                (0, 0, 0, 0, 0),
                (1, 0, 1, 0, 1),
                (2, 0, 2, 0, 2),
                (3, 1, 4, 1, 0),
                (5, 1, 6, 1, 2),
                (6, 2, 8, 2, 0),
                (7, 2, 9, 2, 1),
                (10, 3, 13, 3, 1)
            ]
        );
    }

    #[test]
    fn tv_kv_lux() {
        assert_eq!(
            map([0, 31, 32, 511, 512, 543, 1000], |n| {
                Some((
                    units_done_l1(32, n)?,
                    units_done_l2(32, 16, n)?,
                    kv_stacked_2(32, 16, n)?,
                    trailing_l1(32, 16, n)?,
                ))
            }),
            [
                (0, 0, 0, 0),
                (0, 0, 0, 0),
                (1, 0, 1, 1),
                (15, 0, 15, 15),
                (16, 1, 17, 0),
                (16, 1, 17, 0),
                (31, 1, 32, 15)
            ]
        );
        assert_eq!(
            map([0, 15, 16, 31, 32, 127, 128], |b| Some((parent(16, b)?, child_offset(16, b)?))),
            [(0, 0), (0, 15), (1, 0), (1, 15), (2, 0), (7, 15), (8, 0)]
        );
        assert_eq!(
            map([0, 31, 32, 511, 512, 1000, 4095, 4096], |t| {
                Some((tok_offset_l1(32, t)?, tok_offset_l2(32, 16, t)?))
            }),
            [(0, 0), (31, 31), (0, 32), (31, 511), (0, 0), (8, 488), (31, 511), (0, 0)]
        );
    }

    /// `v09_inventory.json` V09-SG-4: `C = (16, 16)`, `(leaves, full parents, kvStacked)`.
    #[test]
    fn tv_v09_16_16() {
        assert_eq!(
            map([0, 15, 16, 255, 256, 511, 512, 4096], |n| {
                Some((
                    units_done_l1(16, n)?,
                    units_done_l2(16, 16, n)?,
                    kv_stacked_2(16, 16, n)?,
                ))
            }),
            [
                (0, 0, 0),
                (0, 0, 0),
                (1, 0, 1),
                (15, 0, 15),
                (16, 1, 17),
                (31, 1, 32),
                (32, 2, 34),
                (256, 16, 272)
            ]
        );
    }

    // ---- Bridge lemmas on small shapes, both orders of (c1, c2) ----

    #[test]
    fn bridge_lemmas_hold_on_small_shapes() {
        for (c1, c2) in [(1, 1), (2, 3), (3, 2), (4, 4), (5, 1), (1, 7)] {
            let c = c1 * c2;
            for b in 0..60 {
                let u1 = unit_of_l1(c1, b).unwrap();
                let u2 = unit_of_l2(c1, c2, b).unwrap();
                // unitOf_luxC / parent_unitOf: the parent of the leaf is the level-2 unit.
                assert_eq!(parent(c2, u1), Some(u2), "C=({c1},{c2}) b={b}");
                // unitOf_mul_add_tokOffset at both levels.
                assert_eq!(u1 * c1 + tok_offset_l1(c1, b).unwrap(), b);
                assert_eq!(u2 * c + tok_offset_l2(c1, c2, b).unwrap(), b);
                // mem_span0 and span0_eq_Icc.
                let (s1, e1) = span0_l1(c1, u1).unwrap();
                let (s2, e2) = span0_l2(c1, c2, u2).unwrap();
                assert!(s1 <= b && b < e1 && s2 <= b && b < e2);
                assert_eq!(span0_inclusive_l1(c1, u1), Some((s1, e1 - 1)));
                assert_eq!(span0_inclusive_l2(c1, c2, u2), Some((s2, e2 - 1)));
                // unitsDone_split.
                let n = b;
                assert_eq!(
                    units_done_l1(c1, n).unwrap(),
                    units_done_l2(c1, c2, n).unwrap() * c2 + trailing_l1(c1, c2, n).unwrap()
                );
            }
        }
    }

    // ---- Boundaries ----

    #[test]
    fn zero_chunk_length_is_none() {
        assert_eq!(cle2(0, 4), None);
        assert_eq!(cle2(4, 0), None);
        assert_eq!(cle2(0, 0), None);
        assert_eq!(unit_of_l1(0, 5), None);
        assert_eq!(unit_of_l2(0, 4, 5), None);
        assert_eq!(unit_of_l2(4, 0, 5), None);
        assert_eq!(parent(0, 5), None);
        assert_eq!(lux_parent(0, 5), None);
        assert_eq!(child_offset(0, 5), None);
        assert_eq!(tok_offset_l1(0, 5), None);
        assert_eq!(tok_offset_l2(0, 4, 5), None);
        assert_eq!(tok_offset_l2(4, 0, 5), None);
        assert_eq!(span0_l1(0, 5), None);
        assert_eq!(span0_l2(0, 4, 5), None);
        assert_eq!(span0_l2(4, 0, 5), None);
        assert_eq!(span0_inclusive_l1(0, 5), None);
        assert_eq!(span0_inclusive_l2(0, 4, 5), None);
        assert_eq!(span0_inclusive_l2(4, 0, 5), None);
        assert_eq!(units_done_l1(0, 5), None);
        assert_eq!(units_done_l2(0, 4, 5), None);
        assert_eq!(units_done_l2(4, 0, 5), None);
        assert_eq!(trailing_l1(0, 4, 5), None);
        assert_eq!(trailing_l1(4, 0, 5), None);
        assert_eq!(kv_stacked_2(0, 4, 5), None);
        assert_eq!(kv_stacked_2(4, 0, 5), None);
        assert_eq!(kv_top_2(4, 0, 5), None);
        assert_eq!(lux_v09_complete_counts(1000, 4, 128, 0, 16), None);
        assert_eq!(lux_v09_complete_counts(1000, 4, 128, 32, 0), None);
    }

    #[test]
    fn overflow_is_none() {
        const M: u64 = u64::MAX;
        // cle2: c1 * c2 just fits / just overflows (2^32 * 2^32 = 2^64).
        assert_eq!(cle2(1 << 32, (1 << 32) - 1), Some((1u64 << 32) * ((1 << 32) - 1)));
        assert_eq!(cle2(1 << 32, 1 << 32), None);
        assert_eq!(cle2(M, 1), Some(M));
        assert_eq!(cle2(M, 2), None);
        assert_eq!(unit_of_l2(1 << 32, 1 << 32, 7), None);
        assert_eq!(units_done_l2(M, 2, 7), None);
        // span0: the last half-open span ends at u64::MAX; one further overflows.
        assert_eq!(span0_l1(1, M - 1), Some((M - 1, M)));
        assert_eq!(span0_l1(1, M), None); // g + 1 overflows
        assert_eq!(span0_l1(2, M / 2), None); // (g + 1) * c = 2^64
        assert_eq!(span0_l1(2, M / 2 - 1), Some((M - 3, M - 1)));
        assert_eq!(span0_l2(2, 2, M / 4), None);
        assert_eq!(span0_l2(2, 2, M / 4 - 1), Some((M - 7, M - 3)));
        // The inclusive span still fits where the half-open end is 2^64.
        assert_eq!(span0_inclusive_l1(1, M), Some((M, M)));
        assert_eq!(span0_inclusive_l1(2, M / 2), Some((M - 1, M)));
        assert_eq!(span0_inclusive_l1(2, M / 2 + 1), None);
        assert_eq!(span0_inclusive_l2(2, 2, M / 4), Some((M - 3, M)));
        assert_eq!(span0_inclusive_l2(2, 2, M / 4 + 1), None);
        // kv_stacked_2: n / c1 + n / (c1 * c2) with C = (1, 1) is 2n.
        assert_eq!(kv_stacked_2(1, 1, M / 2), Some(M - 1));
        assert_eq!(kv_stacked_2(1, 1, M / 2 + 1), None);
        assert_eq!(kv_stacked_2(1, 1, M), None);
        assert_eq!(kv_stacked_2(1, 2, M), None); // M + M / 2
        assert_eq!(kv_stacked_2(2, 1, M), Some(M - 1)); // M / 2 + M / 2
    }

    #[test]
    fn flushed_tokens_saturates() {
        const M: u64 = u64::MAX;
        assert_eq!(flushed_tokens(1000, 4, 128), 868);
        assert_eq!(flushed_tokens(132, 4, 128), 0); // total == sink + recent
        assert_eq!(flushed_tokens(133, 4, 128), 1);
        assert_eq!(flushed_tokens(100, 4, 128), 0); // sink < total < sink + recent
        assert_eq!(flushed_tokens(3, 4, 128), 0); // total < sink
        assert_eq!(flushed_tokens(0, 0, 0), 0);
        // sink + recent_window would overflow; the two-step subtraction does not form it.
        assert_eq!(flushed_tokens(M, M, M), 0);
        assert_eq!(flushed_tokens(M, 1, M - 1), 0);
        assert_eq!(flushed_tokens(M, 0, 0), M);
        assert_eq!(flushed_tokens(M, 1, 1), M - 2);
    }

    #[test]
    fn v09_complete_counts() {
        // PhotonSemigroup defaults: sink 64, recent 128, C = (16, 16).
        assert_eq!(lux_v09_complete_counts(64 + 128 + 4096, 64, 128, 16, 16), Some((256, 16, 0)));
        // n = 1000: 62 leaves = 3 full parents * 16 + 14 trailing.
        assert_eq!(lux_v09_complete_counts(64 + 128 + 1000, 64, 128, 16, 16), Some((62, 3, 14)));
        // UpperBound shape: sink 16, recent 128, C = (32, 16); n = 543 as in tv_kv_lux.
        assert_eq!(lux_v09_complete_counts(16 + 128 + 543, 16, 128, 32, 16), Some((16, 1, 0)));
        // Nothing flushed yet.
        assert_eq!(lux_v09_complete_counts(150, 64, 128, 16, 16), Some((0, 0, 0)));
        // block_size * parent_group overflows.
        assert_eq!(lux_v09_complete_counts(1000, 0, 0, 1 << 32, 1 << 32), None);
    }
}

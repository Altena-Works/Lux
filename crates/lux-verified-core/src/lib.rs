//! Lux v1.0 verified core: the discrete, float-free part of Lux that Charon + Aeneas extract to Lean.
//!
//! Aeneas conventions (spec 2026-12-08-lux-v10-rust-and-lean-verification.md §2.1):
//! - `no_std` + `alloc` only, no `unsafe`, no external crates, no `f32`/`f64`.
//! - Arithmetic on fixed-width `u64`/`u32` (`u128` only for Mersenne products); every overflow is
//!   an explicit branch, never a wrapping or panicking operator.
//! - `usize` only for slice indices and lengths, with the explicit precondition `len <= u32::MAX`.
//! - Only the common subset of `rustc 1.96.0` and Charon's `nightly-2026-11-25`.
#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod descriptor;
pub mod engram_core;
pub mod hier;
pub mod quant_pack;
pub mod schedule;
pub mod state_machine;

/// R0-B extraction spike: `a + b`, or `None` when the sum exceeds `u64::MAX`.
pub fn spike_add_u64(a: u64, b: u64) -> Option<u64> {
    if a > u64::MAX - b {
        None
    } else {
        Some(a + b)
    }
}

/// R0-B extraction spike: `(n / d, n % d)`, or `None` when `d == 0`.
#[allow(
    clippy::manual_checked_ops,
    reason = "explicit branch keeps the extracted Lean to primitive `/` and `%`; std checked_* support in Aeneas is what R0-B tests separately"
)]
pub fn spike_div_rem_u64(n: u64, d: u64) -> Option<(u64, u64)> {
    if d == 0 {
        None
    } else {
        Some((n / d, n % d))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EDGES: [u64; 9] = [0, 1, 2, 3, 7, 1 << 32, u64::MAX / 2, u64::MAX - 1, u64::MAX];

    #[test]
    fn add_is_checked_addition() {
        assert_eq!(spike_add_u64(2, 3), Some(5));
        assert_eq!(spike_add_u64(u64::MAX - 1, 1), Some(u64::MAX));
        assert_eq!(spike_add_u64(u64::MAX, 1), None);
        assert_eq!(spike_add_u64(1, u64::MAX), None);
        // Differential against the standard library on every pair of edge values.
        for a in EDGES {
            for b in EDGES {
                assert_eq!(spike_add_u64(a, b), a.checked_add(b), "a={a} b={b}");
            }
        }
    }

    #[test]
    fn div_rem_is_checked_division() {
        assert_eq!(spike_div_rem_u64(17, 5), Some((3, 2)));
        assert_eq!(spike_div_rem_u64(4, 5), Some((0, 4)));
        assert_eq!(spike_div_rem_u64(u64::MAX, u64::MAX), Some((1, 0)));
        assert_eq!(spike_div_rem_u64(9, 0), None);
        for n in EDGES {
            for d in EDGES {
                let want = n.checked_div(d).zip(n.checked_rem(d));
                assert_eq!(spike_div_rem_u64(n, d), want, "n={n} d={d}");
            }
        }
    }
}

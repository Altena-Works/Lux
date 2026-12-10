//! 64-bit page descriptor (`Lux.Exec.Descriptor`): pack/unpack, field accessors, and validity
//! bounds matching `photon_r/engine/page_table.py:22-58`.
//!
//! Bit layout (`2 + 6 + 8 + 48 = 64` bits):
//! - bits `[62, 64)`: `tier` (`0..=3`)
//! - bits `[56, 62)`: `flags` (`0..=63`)
//! - bits `[48, 56)`: `slots` (`0..=255`)
//! - bits `[0, 48)`: `phys` (`0..2^48`)
#![allow(
    clippy::manual_checked_ops,
    clippy::implicit_saturating_sub,
    clippy::manual_map,
    reason = "explicit branches and matches keep the extracted Lean to primitive operators and \
              first-order code (no closures), as in the R0-B spike"
)]

/// Tier constants (`page_table.py:22-25`).
pub const TIER_RAW: u8 = 0;
pub const TIER_MID_4: u8 = 1;
pub const TIER_COARSE_16: u8 = 2;
pub const TIER_ULTRA_64: u8 = 3;

/// Flag bit constants (`page_table.py:26-29`).
pub const FLAG_DUAL_SLOT: u8 = 1;
pub const FLAG_PINNED_SINK: u8 = 2;
pub const FLAG_CIRCUIT_PROMOTED: u8 = 4;

/// Exclusive upper bounds for the four descriptor fields.
pub const TIER_LIMIT: u64 = 4;
pub const FLAGS_LIMIT: u64 = 64;
pub const SLOTS_LIMIT: u64 = 256;
pub const PHYS_LIMIT: u64 = 1u64 << 48;

/// Bitmasks for extracting descriptor fields.
pub const TIER_MASK: u64 = 0x3;
pub const FLAGS_MASK: u64 = 0x3F;
pub const SLOTS_MASK: u64 = 0xFF;
pub const PHYS_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;

/// Unpacked 64-bit page descriptor (`Lux.Exec.Descriptor.PageDesc`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub struct PageDesc {
    pub tier: u8,
    pub flags: u8,
    pub slots: u8,
    pub phys: u64,
}

/// Returns `true` iff every field of `d` lies within its bit width.
pub fn page_desc_is_valid(d: PageDesc) -> bool {
    (d.tier as u64) < TIER_LIMIT && (d.flags as u64) < FLAGS_LIMIT && d.phys < PHYS_LIMIT
}

/// Constructs a validated [`PageDesc`] from raw `u64` fields in Python `pack_page_descriptor`
/// argument order `(phys, tier, slots, flags)`, returning `None` if any field is out of range.
pub fn page_desc_new(phys: u64, tier: u64, slots: u64, flags: u64) -> Option<PageDesc> {
    if tier < TIER_LIMIT && flags < FLAGS_LIMIT && slots < SLOTS_LIMIT && phys < PHYS_LIMIT {
        Some(PageDesc {
            tier: tier as u8,
            flags: flags as u8,
            slots: slots as u8,
            phys,
        })
    } else {
        None
    }
}

/// Packs a [`PageDesc`] into a 64-bit word (`tier << 62 | flags << 56 | slots << 48 | phys`),
/// returning `None` if any field exceeds its bit width (`Lux.Exec.Descriptor.pack`).
pub fn pack(d: PageDesc) -> Option<u64> {
    if page_desc_is_valid(d) {
        let t = (d.tier as u64) << 62;
        let f = (d.flags as u64) << 56;
        let s = (d.slots as u64) << 48;
        Some(t | f | s | d.phys)
    } else {
        None
    }
}

/// Checked `pack_page_descriptor(phys, tier, slot_count, flags)` (`Lux.Exec.Descriptor.packChecked`).
/// Returns `None` (Python `ValueError`) when any field is out of bounds.
pub fn pack_checked(phys: u64, tier: u64, slots: u64, flags: u64) -> Option<u64> {
    if tier < TIER_LIMIT && flags < FLAGS_LIMIT && slots < SLOTS_LIMIT && phys < PHYS_LIMIT {
        Some((tier << 62) | (flags << 56) | (slots << 48) | phys)
    } else {
        None
    }
}

/// Extracts `phys` (bits `[0, 48)`) from a packed descriptor.
pub fn desc_phys(v: u64) -> u64 {
    v & PHYS_MASK
}

/// Extracts `tier` (bits `[62, 64)`) from a packed descriptor.
pub fn desc_tier(v: u64) -> u8 {
    ((v >> 62) & TIER_MASK) as u8
}

/// Extracts `slots` (bits `[48, 56)`) from a packed descriptor.
pub fn desc_slots(v: u64) -> u8 {
    ((v >> 48) & SLOTS_MASK) as u8
}

/// Extracts `flags` (bits `[56, 62)`) from a packed descriptor.
pub fn desc_flags(v: u64) -> u8 {
    ((v >> 56) & FLAGS_MASK) as u8
}

/// Returns `true` iff all bits set in `flag_mask` are set in the descriptor's `flags` field.
pub fn desc_has_flag(v: u64, flag_mask: u8) -> bool {
    (desc_flags(v) & flag_mask) == flag_mask
}

/// Unpacks a 64-bit word into [`PageDesc`] (`Lux.Exec.Descriptor.unpack`).
pub fn unpack(v: u64) -> PageDesc {
    PageDesc {
        tier: desc_tier(v),
        flags: desc_flags(v),
        slots: desc_slots(v),
        phys: desc_phys(v),
    }
}

/// Unpacks a 64-bit word in Python `unpack_page_descriptor` return order:
/// `(phys, tier, slot_count, flags)` (`Lux.Exec.Descriptor.unpackTuple`).
pub fn unpack_tuple(v: u64) -> (u64, u8, u8, u8) {
    let d = unpack(v);
    (d.phys, d.tier, d.slots, d.flags)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lean_kernel_vectors() {
        // tv_pack_5_2_2_1
        assert_eq!(pack_checked(5, 2, 2, 1), Some(0x8102_0000_0000_0005));
        // tv_unpack_85020123456789AB
        assert_eq!(
            unpack_tuple(0x8502_0123_4567_89AB),
            (0x0123_4567_89AB, 2, 2, 5)
        );
        // tv_all_ones
        assert_eq!(unpack_tuple(u64::MAX), ((1u64 << 48) - 1, 3, 255, 63));
        // tv_slots_256: RAW block of 256 tokens does not fit
        assert_eq!(pack_checked(0, TIER_RAW as u64, 256, 0), None);
        // tv_phys_2_48
        assert_eq!(pack_checked(1u64 << 48, 0, 1, 0), None);
    }

    #[test]
    fn field_bounds_rejected() {
        assert_eq!(pack_checked(0, 4, 0, 0), None);
        assert_eq!(pack_checked(0, u64::MAX, 0, 0), None);
        assert_eq!(pack_checked(0, 0, 256, 0), None);
        assert_eq!(pack_checked(0, 0, u64::MAX, 0), None);
        assert_eq!(pack_checked(0, 0, 0, 64), None);
        assert_eq!(pack_checked(0, 0, 0, u64::MAX), None);
        assert_eq!(pack_checked(PHYS_LIMIT, 0, 0, 0), None);
        assert_eq!(pack_checked(u64::MAX, 0, 0, 0), None);

        // Max valid values succeed.
        let max_v = pack_checked(PHYS_MASK, 3, 255, 63);
        assert_eq!(max_v, Some(u64::MAX));

        // Invalid struct rejected by `pack`.
        assert_eq!(
            pack(PageDesc {
                tier: 4,
                flags: 0,
                slots: 0,
                phys: 0
            }),
            None
        );
        assert_eq!(
            pack(PageDesc {
                tier: 0,
                flags: 64,
                slots: 0,
                phys: 0
            }),
            None
        );
        assert_eq!(
            pack(PageDesc {
                tier: 0,
                flags: 0,
                slots: 0,
                phys: PHYS_LIMIT
            }),
            None
        );
        assert_eq!(page_desc_new(0, 0, 256, 0), None);
    }

    #[test]
    fn roundtrip_bijection_and_accessors() {
        let tiers = [0u64, 1, 2, 3];
        let flags = [0u64, 1, 2, 4, 7, 31, 63];
        let slots = [0u64, 1, 16, 32, 128, 255];
        let phys_vals = [0u64, 1, 5, 0x1234_5678_9ABC, PHYS_MASK - 1, PHYS_MASK];

        for &t in &tiers {
            for &f in &flags {
                for &s in &slots {
                    for &p in &phys_vals {
                        let d = page_desc_new(p, t, s, f).expect("valid fields");
                        assert!(page_desc_is_valid(d));
                        let v = pack(d).expect("valid pack");
                        assert_eq!(pack_checked(p, t, s, f), Some(v));
                        assert_eq!(unpack(v), d);
                        assert_eq!(unpack_tuple(v), (p, t as u8, s as u8, f as u8));
                        assert_eq!(desc_phys(v), p);
                        assert_eq!(desc_tier(v), t as u8);
                        assert_eq!(desc_slots(v), s as u8);
                        assert_eq!(desc_flags(v), f as u8);
                        assert_eq!(
                            desc_has_flag(v, FLAG_DUAL_SLOT),
                            (f as u8 & FLAG_DUAL_SLOT) != 0
                        );
                    }
                }
            }
        }

        let words = [
            0u64,
            1,
            0x8102_0000_0000_0005,
            0x8502_0123_4567_89AB,
            0x4000_0000_0000_0000,
            0xFFFF_FFFF_FFFF_FFFF,
            0xAAAA_AAAA_AAAA_AAAA,
            0x5555_5555_5555_5555,
        ];
        for &w in &words {
            let d = unpack(w);
            assert!(page_desc_is_valid(d));
            assert_eq!(pack(d), Some(w));
        }
    }
}

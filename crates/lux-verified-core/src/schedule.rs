//! Layer schedules and model geometry (`Lux.Exec.Schedule`):
//! - `Sched` A / B / C3 semigroup group-size schedules (`semigroup_compactor.py:30-76`)
//!   and schedule selection precedence (`ragged_kv.py:2026-2036`).
//! - `LoopedLayerSchedule` logical unrolling and physical-to-logical mapping (`retrofit/config.py:11-59`).
//! - `LayerKind`, `zone_partition`, `nope_dim`, `gqa_group_size`, and KV-source mapping
//!   (`retrofit/config.py:74-180, 223-310`).
//!
//! All depth comparisons are exact integer inequalities (`11 * den <= 20 * lid`,
//! `10 * lid <= 9 * den`, `2 * lid < den`) with explicit overflow guards.
#![allow(
    clippy::manual_checked_ops,
    clippy::implicit_saturating_sub,
    clippy::manual_map,
    clippy::manual_range_contains,
    clippy::vec_init_then_push,
    reason = "explicit branches, matches, and Vec::new()+push keep the extracted Lean to \
              primitive operators and first-order code (no closures or std helper methods)"
)]

use alloc::vec::Vec;

fn add_u64(a: u64, b: u64) -> Option<u64> {
    if a > u64::MAX - b {
        None
    } else {
        Some(a + b)
    }
}

fn mul_u64(a: u64, b: u64) -> Option<u64> {
    if b != 0 && a > u64::MAX / b {
        None
    } else {
        Some(a * b)
    }
}

fn max_u64(a: u64, b: u64) -> u64 {
    if a > b {
        a
    } else {
        b
    }
}

fn max_usize(a: usize, b: usize) -> usize {
    if a > b {
        a
    } else {
        b
    }
}

fn to_lower_ascii(b: u8) -> u8 {
    if b >= b'A' && b <= b'Z' {
        b + 32
    } else {
        b
    }
}

fn eq_ascii_lower(input: &[u8], lower_lit: &[u8]) -> bool {
    if input.len() != lower_lit.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < input.len() {
        if to_lower_ascii(input[i]) != lower_lit[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn contains_u64(xs: &[u64], target: u64) -> bool {
    let mut i: usize = 0;
    while i < xs.len() {
        if xs[i] == target {
            return true;
        }
        i += 1;
    }
    false
}

// ---- Sched A / B / C3 ----

/// `max(1, num_layers - 1)`, the depth denominator (`Lux.Exec.Schedule.depthDen`).
pub fn depth_den(num_layers: u64) -> u64 {
    if num_layers > 1 {
        num_layers - 1
    } else {
        1
    }
}

/// Exact integer predicate for `0.55 <= lid / depth_den(num_layers) <= 0.90`
/// (`Lux.Exec.Schedule.inPeak`). Returns `None` if an intermediate product overflows `u64`.
pub fn in_peak(num_layers: u64, lid: u64) -> Option<bool> {
    let den = depth_den(num_layers);
    match mul_u64(11, den) {
        None => None,
        Some(lhs1) => match mul_u64(20, lid) {
            None => None,
            Some(rhs1) => match mul_u64(10, lid) {
                None => None,
                Some(lhs2) => match mul_u64(9, den) {
                    None => None,
                    Some(rhs2) => Some(lhs1 <= rhs1 && lhs2 <= rhs2),
                },
            },
        },
    }
}

/// Sched A (`semigroup_compactor.py:30-44`): `16` in the peak, else `32`.
pub fn sched_a(num_layers: u64, lid: u64) -> Option<u64> {
    match in_peak(num_layers, lid) {
        None => None,
        Some(peak) => Some(if peak { 16 } else { 32 }),
    }
}

/// Sched B (`semigroup_compactor.py:47-61`): `32` in the peak, else `64`.
pub fn sched_b(num_layers: u64, lid: u64) -> Option<u64> {
    match in_peak(num_layers, lid) {
        None => None,
        Some(peak) => Some(if peak { 32 } else { 64 }),
    }
}

/// Sched C3 (`semigroup_compactor.py:64-76`): `128` when `d_l < 0.50`, else `32`.
pub fn sched_c3(num_layers: u64, lid: u64) -> Option<u64> {
    let den = depth_den(num_layers);
    match mul_u64(2, lid) {
        None => None,
        Some(two_lid) => Some(if two_lid < den { 128 } else { 32 }),
    }
}

/// `EngineBudget.semigroup_schedule` (`Lux.Exec.Schedule.Sched`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub enum Sched {
    None,
    A,
    B,
    C3,
}

/// Parses a schedule name (`"c3"`, `"sched_c3"`, `"b"`, `"sched_b"`, `"a"`, `"sched_a"`,
/// ASCII case-insensitive; anything else yields [`Sched::None`]).
pub fn sched_of_config(name: &[u8]) -> Sched {
    if eq_ascii_lower(name, b"c3") || eq_ascii_lower(name, b"sched_c3") {
        Sched::C3
    } else if eq_ascii_lower(name, b"b") || eq_ascii_lower(name, b"sched_b") {
        Sched::B
    } else if eq_ascii_lower(name, b"a") || eq_ascii_lower(name, b"sched_a") {
        Sched::A
    } else {
        Sched::None
    }
}

/// Computes `(lid, group_size)` for one layer under `sched`.
pub fn sched_group_size(sched: Sched, num_layers: u64, lid: u64) -> Option<u64> {
    match sched {
        Sched::None => Some(1),
        Sched::A => sched_a(num_layers, lid),
        Sched::B => sched_b(num_layers, lid),
        Sched::C3 => sched_c3(num_layers, lid),
    }
}

/// Group size per KV-source layer, preserving `kv_layers` order (`Lux.Exec.Schedule.groupsFor`).
pub fn groups_for(sched: Sched, num_layers: u64, kv_layers: &[u64]) -> Option<Vec<(u64, u64)>> {
    let mut out: Vec<(u64, u64)> = Vec::new();
    let mut i: usize = 0;
    while i < kv_layers.len() {
        let lid = kv_layers[i];
        match sched_group_size(sched, num_layers, lid) {
            None => return None,
            Some(g) => out.push((lid, g)),
        }
        i += 1;
    }
    Some(out)
}

/// Schedule selection precedence (`ragged_kv.py:2026-2036`, `Lux.Exec.Schedule.selectSched`):
/// explicit `compact_groups` > C3 > B > A > leaf mode (`G = 1`).
pub fn select_sched(
    explicit: Option<&[(u64, u64)]>,
    use_c3: bool,
    use_b: bool,
    use_a: bool,
    cfg: Sched,
    num_layers: u64,
    kv_layers: &[u64],
) -> Option<Vec<(u64, u64)>> {
    match explicit {
        Some(m) => {
            let mut out: Vec<(u64, u64)> = Vec::new();
            let mut i: usize = 0;
            while i < m.len() {
                out.push(m[i]);
                i += 1;
            }
            Some(out)
        }
        None => {
            if use_c3 || cfg == Sched::C3 {
                groups_for(Sched::C3, num_layers, kv_layers)
            } else if use_b || cfg == Sched::B {
                groups_for(Sched::B, num_layers, kv_layers)
            } else if use_a || cfg == Sched::A {
                groups_for(Sched::A, num_layers, kv_layers)
            } else {
                groups_for(Sched::None, num_layers, kv_layers)
            }
        }
    }
}

// ---- Looped layer schedule (retrofit/config.py:11-59) ----

/// Physical-to-logical unrolled execution schedule (`Lux.Exec.Schedule.LoopedLayerSchedule`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub struct LoopedLayerSchedule {
    pub physical_layers: u64,
    pub core_start: u64,
    /// Exclusive upper bound of the looped core.
    pub core_end: u64,
    pub num_passes: u64,
}

/// `max(0, core_end - core_start)`.
pub fn core_length(s: LoopedLayerSchedule) -> u64 {
    if s.core_end > s.core_start {
        s.core_end - s.core_start
    } else {
        0
    }
}

/// `num_passes <= 1 || core_length == 0`: no looping.
pub fn is_flat(s: LoopedLayerSchedule) -> bool {
    s.num_passes <= 1 || core_length(s) == 0
}

/// Number of logical passes in `s` (`Lux.Exec.Schedule.LoopedLayerSchedule.logicalLayerCount`).
/// Returns `None` on `u64` overflow.
pub fn logical_layer_count(s: LoopedLayerSchedule) -> Option<u64> {
    if is_flat(s) {
        Some(s.physical_layers)
    } else {
        let cl = core_length(s);
        let coda = if s.physical_layers > s.core_end {
            s.physical_layers - s.core_end
        } else {
            0
        };
        match mul_u64(s.num_passes, cl) {
            None => None,
            Some(looped) => match add_u64(s.core_start, looped) {
                None => None,
                Some(pre_and_core) => add_u64(pre_and_core, coda),
            },
        }
    }
}

/// Physical layer id visited at each logical step: prelude, `num_passes` copies of the core,
/// then coda (`Lux.Exec.Schedule.LoopedLayerSchedule.executionOrder`).
/// Returns `None` if `logical_layer_count` overflows `u64` or exceeds `u32::MAX`.
pub fn execution_order(s: LoopedLayerSchedule) -> Option<Vec<u64>> {
    match logical_layer_count(s) {
        None => None,
        Some(total) => {
            if total > (u32::MAX as u64) {
                return None;
            }
            let mut out: Vec<u64> = Vec::new();
            if is_flat(s) {
                let mut i: u64 = 0;
                while i < s.physical_layers {
                    out.push(i);
                    i += 1;
                }
            } else {
                let mut i: u64 = 0;
                while i < s.core_start {
                    out.push(i);
                    i += 1;
                }
                let cl = core_length(s);
                let mut pass: u64 = 0;
                while pass < s.num_passes {
                    let mut offset: u64 = 0;
                    while offset < cl {
                        out.push(s.core_start + offset);
                        offset += 1;
                    }
                    pass += 1;
                }
                let coda = if s.physical_layers > s.core_end {
                    s.physical_layers - s.core_end
                } else {
                    0
                };
                let mut c: u64 = 0;
                while c < coda {
                    out.push(s.core_end + c);
                    c += 1;
                }
            }
            Some(out)
        }
    }
}

/// Logical layer attention type (`Lux.Exec.Schedule.LayerKind`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub enum LayerKind {
    FullAttention,
    LinearAttention,
    SlidingAttention,
    MlaSparse,
    QsaSparse,
}

/// Returns `true` for full/sparse global attention layers (`Lux.Exec.Schedule.Profile.isFullAttention`).
pub fn is_full_attention(k: LayerKind) -> bool {
    match k {
        LayerKind::FullAttention | LayerKind::MlaSparse | LayerKind::QsaSparse => true,
        LayerKind::LinearAttention | LayerKind::SlidingAttention => false,
    }
}

/// Unrolls physical `LayerKind`s according to `s` (`Lux.Exec.Schedule.LoopedLayerSchedule.unrollLayerTypes`).
/// Returns `None` if `execution_order` fails or any visited physical id is `>= phys.len()`.
pub fn unroll_layer_types(s: LoopedLayerSchedule, phys: &[LayerKind]) -> Option<Vec<LayerKind>> {
    match execution_order(s) {
        None => None,
        Some(order) => {
            let phys_len = phys.len() as u64;
            let mut out: Vec<LayerKind> = Vec::new();
            let mut ok = true;
            let mut i: usize = 0;
            while ok && i < order.len() {
                let pid = order[i];
                if pid >= phys_len {
                    ok = false;
                } else {
                    out.push(phys[pid as usize]);
                }
                i += 1;
            }
            if ok {
                Some(out)
            } else {
                None
            }
        }
    }
}

/// Maps each physical layer `p` in `0..s.physical_layers` to its ascending logical indices
/// (`Lux.Exec.Schedule.LoopedLayerSchedule.physicalToLogicalMap`).
/// Returns `None` if `execution_order` fails or visits any id `>= s.physical_layers`.
pub fn physical_to_logical_map(s: LoopedLayerSchedule) -> Option<Vec<Vec<u64>>> {
    if s.physical_layers > (u32::MAX as u64) {
        return None;
    }
    match execution_order(s) {
        None => None,
        Some(order) => {
            let mut ok = true;
            let mut k: usize = 0;
            while ok && k < order.len() {
                if order[k] >= s.physical_layers {
                    ok = false;
                }
                k += 1;
            }
            if !ok {
                None
            } else {
                let mut map: Vec<Vec<u64>> = Vec::new();
                let mut p: u64 = 0;
                while p < s.physical_layers {
                    let mut indices: Vec<u64> = Vec::new();
                    let mut i: usize = 0;
                    while i < order.len() {
                        if order[i] == p {
                            indices.push(i as u64);
                        }
                        i += 1;
                    }
                    map.push(indices);
                    p += 1;
                }
                Some(map)
            }
        }
    }
}

/// Physical ids of the logical KV sources, in first-seen order (`Profile.physicalKvSourceLayers`).
pub fn physical_kv_source_layers(
    loop_schedule: Option<LoopedLayerSchedule>,
    kv_source_layers: &[u64],
) -> Option<Vec<u64>> {
    match loop_schedule {
        None => {
            let mut out: Vec<u64> = Vec::new();
            let mut i: usize = 0;
            while i < kv_source_layers.len() {
                out.push(kv_source_layers[i]);
                i += 1;
            }
            Some(out)
        }
        Some(s) => match execution_order(s) {
            None => None,
            Some(order) => {
                let mut seen: Vec<u64> = Vec::new();
                let mut i: usize = 0;
                while i < order.len() {
                    if contains_u64(kv_source_layers, i as u64) {
                        let ph = order[i];
                        if !contains_u64(&seen, ph) {
                            seen.push(ph);
                        }
                    }
                    i += 1;
                }
                Some(seen)
            }
        },
    }
}

/// Maps each wrapped physical KV layer id to its logical KV layer ids, in physical order
/// (`Profile.physicalToLogicalKvMap`).
pub fn physical_to_logical_kv_map(
    loop_schedule: Option<LoopedLayerSchedule>,
    kv_source_layers: &[u64],
) -> Option<Vec<(u64, Vec<u64>)>> {
    match loop_schedule {
        None => {
            let mut out: Vec<(u64, Vec<u64>)> = Vec::new();
            let mut i: usize = 0;
            while i < kv_source_layers.len() {
                let lid = kv_source_layers[i];
                let mut v: Vec<u64> = Vec::new();
                v.push(lid);
                out.push((lid, v));
                i += 1;
            }
            Some(out)
        }
        Some(s) => match physical_to_logical_map(s) {
            None => None,
            Some(map) => {
                let mut out: Vec<(u64, Vec<u64>)> = Vec::new();
                let mut ph: usize = 0;
                while ph < map.len() {
                    let ls = &map[ph];
                    let mut filtered: Vec<u64> = Vec::new();
                    let mut j: usize = 0;
                    while j < ls.len() {
                        if contains_u64(kv_source_layers, ls[j]) {
                            filtered.push(ls[j]);
                        }
                        j += 1;
                    }
                    if !filtered.is_empty() {
                        out.push((ph as u64, filtered));
                    }
                    ph += 1;
                }
                Some(out)
            }
        },
    }
}

/// `head_dim - rotary_dim` truncated at `0` (`Profile.nopeDim`).
pub fn nope_dim(head_dim: u64, rotary_dim: u64) -> u64 {
    if head_dim > rotary_dim {
        head_dim - rotary_dim
    } else {
        0
    }
}

/// `num_attention_heads / num_kv_heads`, or `None` when `num_kv_heads == 0`.
pub fn gqa_group_size(num_attention_heads: u64, num_kv_heads: u64) -> Option<u64> {
    if num_kv_heads == 0 {
        None
    } else {
        Some(num_attention_heads / num_kv_heads)
    }
}

/// Partition KV-source layers into `(early, reasoning_core, retrieval)` zones
/// (`Lux.Exec.Schedule.zonePartition`).
pub fn zone_partition(kv_layers: &[u64]) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
    let n = kv_layers.len();
    let e: usize;
    let c: usize;
    if n <= 4 {
        e = if n < 1 { n } else { 1 };
        c = if n < 3 { n } else { 3 };
    } else {
        let e0 = max_usize(1, n / 4);
        // `n * 55 / 100` computed without overflowing `usize` for large `n`.
        let q = n / 100;
        let r = n % 100;
        let c55 = q * 55 + (r * 55) / 100;
        let c0 = max_usize(e0 + 1, c55);
        e = e0;
        c = if c0 > n { n } else { c0 };
    }

    let mut early: Vec<u64> = Vec::new();
    let mut core: Vec<u64> = Vec::new();
    let mut retrieval: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        if i < e {
            early.push(kv_layers[i]);
        } else if i < c {
            core.push(kv_layers[i]);
        } else {
            retrieval.push(kv_layers[i]);
        }
        i += 1;
    }
    (early, core, retrieval)
}

/// Indices in `layer_types` whose kind is `LayerKind::FullAttention` (`Lux.Exec.Schedule.fullIdx`).
pub fn full_attention_indices(layer_types: &[LayerKind]) -> Vec<u64> {
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < layer_types.len() {
        if layer_types[i] == LayerKind::FullAttention {
            out.push(i as u64);
        }
        i += 1;
    }
    out
}

/// Inkling-2-Mini looped schedule: 24 physical layers, core `[6, 18)` repeated 3 times = 48 logical.
pub fn inkling_schedule() -> LoopedLayerSchedule {
    LoopedLayerSchedule {
        physical_layers: 24,
        core_start: 6,
        core_end: 18,
        num_passes: 3,
    }
}

/// Logical layer count when a model optionally uses a [`LoopedLayerSchedule`].
pub fn logical_num_layers(num_hidden_layers: u64, loop_schedule: Option<LoopedLayerSchedule>) -> Option<u64> {
    match loop_schedule {
        None => Some(num_hidden_layers),
        Some(s) => logical_layer_count(s),
    }
}

/// Clamped `max(1, L - 1)` helper exposed for convenience with `max_u64`.
pub fn max_layer_depth_den(l1: u64, l2: u64) -> u64 {
    max_u64(depth_den(l1), depth_den(l2))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen35_kv() -> Vec<u64> {
        vec![3, 7, 11, 15, 19, 23, 27, 31]
    }

    fn inkling_phys_types() -> Vec<LayerKind> {
        let local = [
            0u64, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
        ];
        (0..24u64)
            .map(|i| {
                if local.contains(&i) {
                    LayerKind::SlidingAttention
                } else {
                    LayerKind::FullAttention
                }
            })
            .collect()
    }

    #[test]
    fn lean_sched_vectors() {
        let kv = qwen35_kv();
        // qwen35_schedA
        let ga: Vec<u64> = groups_for(Sched::A, 32, &kv)
            .unwrap()
            .into_iter()
            .map(|p| p.1)
            .collect();
        assert_eq!(ga, vec![32, 32, 32, 32, 16, 16, 16, 32]);

        // qwen35_schedB
        let gb: Vec<u64> = groups_for(Sched::B, 32, &kv)
            .unwrap()
            .into_iter()
            .map(|p| p.1)
            .collect();
        assert_eq!(gb, vec![64, 64, 64, 64, 32, 32, 32, 64]);

        // qwen35_schedC3
        let gc: Vec<u64> = groups_for(Sched::C3, 32, &kv)
            .unwrap()
            .into_iter()
            .map(|p| p.1)
            .collect();
        assert_eq!(gc, vec![128, 128, 128, 128, 32, 32, 32, 32]);

        // sched_boundaries (inclusive 0.55 and 0.90, strict < 0.50 for C3)
        assert_eq!(sched_a(21, 11), Some(16));
        assert_eq!(sched_a(21, 10), Some(32));
        assert_eq!(sched_a(11, 9), Some(16));
        assert_eq!(sched_a(21, 19), Some(32));
        assert_eq!(sched_c3(21, 10), Some(32));
        assert_eq!(sched_c3(21, 9), Some(128));

        // select_precedence
        assert_eq!(
            select_sched(Some(&[(3, 7)]), true, true, true, Sched::C3, 32, &[3]),
            Some(vec![(3, 7)])
        );
        assert_eq!(
            select_sched(None, false, true, true, Sched::A, 32, &[19]),
            Some(vec![(19, 32)])
        );
        assert_eq!(
            select_sched(
                None,
                false,
                false,
                false,
                sched_of_config(b"SCHED_A"),
                32,
                &[19]
            ),
            Some(vec![(19, 16)])
        );
        assert_eq!(
            select_sched(None, false, false, false, Sched::None, 32, &[3, 19]),
            Some(vec![(3, 1), (19, 1)])
        );
    }

    #[test]
    fn sched_config_parsing() {
        assert_eq!(sched_of_config(b"c3"), Sched::C3);
        assert_eq!(sched_of_config(b"SCHED_C3"), Sched::C3);
        assert_eq!(sched_of_config(b"B"), Sched::B);
        assert_eq!(sched_of_config(b"sched_b"), Sched::B);
        assert_eq!(sched_of_config(b"a"), Sched::A);
        assert_eq!(sched_of_config(b"Sched_A"), Sched::A);
        assert_eq!(sched_of_config(b"none"), Sched::None);
        assert_eq!(sched_of_config(b""), Sched::None);
        assert_eq!(sched_of_config(b"c4"), Sched::None);
    }

    #[test]
    fn inkling_and_qwen_geometry() {
        let sched = inkling_schedule();
        assert_eq!(logical_layer_count(sched), Some(48));
        assert_eq!(logical_num_layers(24, Some(sched)), Some(48));
        let order = execution_order(sched).unwrap();
        assert_eq!(order.len(), 48);
        assert_eq!(&order[0..6], &[0, 1, 2, 3, 4, 5]);
        assert_eq!(&order[6..18], &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(&order[18..30], &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(&order[30..42], &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(&order[42..48], &[18, 19, 20, 21, 22, 23]);

        let unrolled = unroll_layer_types(sched, &inkling_phys_types()).unwrap();
        let inkling_kv = full_attention_indices(&unrolled);
        assert_eq!(inkling_kv, vec![5, 11, 17, 23, 29, 35, 41, 47]);

        assert_eq!(
            physical_kv_source_layers(Some(sched), &inkling_kv),
            Some(vec![5, 11, 17, 23])
        );
        assert_eq!(
            physical_to_logical_kv_map(Some(sched), &inkling_kv),
            Some(vec![
                (5, vec![5]),
                (11, vec![11, 23, 35]),
                (17, vec![17, 29, 41]),
                (23, vec![47]),
            ])
        );
        assert_eq!(
            zone_partition(&inkling_kv),
            (vec![5, 11], vec![17, 23], vec![29, 35, 41, 47])
        );

        assert_eq!(
            zone_partition(&qwen35_kv()),
            (vec![3, 7], vec![11, 15], vec![19, 23, 27, 31])
        );
        assert_eq!(zone_partition(&[9, 8, 7]), (vec![9], vec![8, 7], vec![]));
        assert_eq!(zone_partition(&[]), (vec![], vec![], vec![]));
        assert_eq!(nope_dim(256, 64), 192);
        assert_eq!(nope_dim(64, 128), 0);
        assert_eq!(gqa_group_size(16, 4), Some(4));
        assert_eq!(gqa_group_size(16, 0), None);
    }

    #[test]
    fn overflow_and_invalid_loop_bounds() {
        assert_eq!(depth_den(0), 1);
        assert_eq!(depth_den(1), 1);
        assert_eq!(in_peak(u64::MAX, 1), None);
        assert_eq!(in_peak(32, u64::MAX), None);
        assert_eq!(sched_a(u64::MAX, 1), None);
        assert_eq!(sched_c3(32, u64::MAX), None);

        // core_end > physical_layers -> execution_order visits >= physical_layers -> map is None.
        let bad = LoopedLayerSchedule {
            physical_layers: 4,
            core_start: 2,
            core_end: 6,
            num_passes: 2,
        };
        assert_eq!(physical_to_logical_map(bad), None);
        assert_eq!(
            unroll_layer_types(bad, &[LayerKind::FullAttention; 4]),
            None
        );

        // logical_layer_count overflow
        let huge = LoopedLayerSchedule {
            physical_layers: u64::MAX,
            core_start: 0,
            core_end: 1u64 << 40,
            num_passes: 1u64 << 30,
        };
        assert_eq!(logical_layer_count(huge), None);
        assert_eq!(execution_order(huge), None);

        // flat schedule
        let flat = LoopedLayerSchedule {
            physical_layers: 4,
            core_start: 1,
            core_end: 3,
            num_passes: 1,
        };
        assert!(is_flat(flat));
        assert_eq!(execution_order(flat), Some(vec![0, 1, 2, 3]));
        assert_eq!(
            physical_to_logical_map(flat),
            Some(vec![vec![0], vec![1], vec![2], vec![3]])
        );
    }
}

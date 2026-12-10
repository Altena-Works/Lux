//! Discrete state machines, routing, causal masks, and selection cores matching:
//! - `Lux.Exec.PhotonSemigroup` (v0.9 flush state machine, remainder parent count `ceil(n_c / G)`,
//!   routing branch selector, stage-1 dedup `valid_mask`, `dual_slot` mass conservation,
//!   zero double-counting contributions, causal segments).
//! - `Lux.Exec.UpperBound` (parent groups, stage-1 routing/dedup, paged dispatch, causal masks).
//! - `Lux.Exec.Mtp` (`reset`, `ingest`, `propose`, `kv_len <= kv_cap` & exact rollback).
//! - `Lux.Exec.SpecDecode` (`argmax_first`, `verify_greedy`, `accept_greedy` with EOS fix,
//!   `prompt_lookup_propose`).
//! - `Lux.Exec.Gqa` (`gqa_fold` / `gqa_unfold` bijection, `gqa_verify_visible`).
//! - `Lux.Exec.Select` (stable top-k, greedy water-filling, dispersed quota discrete core,
//!   contiguous block span grouping, elastic refresh budget, engram block windows).
#![allow(
    clippy::manual_checked_ops,
    clippy::implicit_saturating_sub,
    clippy::manual_map,
    clippy::question_mark,
    clippy::manual_is_multiple_of,
    clippy::manual_abs_diff,
    clippy::manual_swap,
    reason = "explicit branches, matches, and primitive ops keep the extracted Lean first-order \
              without `?` or newer std methods unsupported by Aeneas"
)]

use alloc::vec::Vec;

// ---- Overflow-safe primitive arithmetic helpers (no checked_*, no ?, no u128) ----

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

fn add_usize(a: usize, b: usize) -> Option<usize> {
    if a > usize::MAX - b {
        None
    } else {
        Some(a + b)
    }
}

fn mul_usize(a: usize, b: usize) -> Option<usize> {
    if b != 0 && a > usize::MAX / b {
        None
    } else {
        Some(a * b)
    }
}

fn add_i64(a: i64, b: i64) -> Option<i64> {
    if (b > 0 && a > i64::MAX - b) || (b < 0 && a < i64::MIN - b) {
        None
    } else {
        Some(a + b)
    }
}

fn sub_i64(a: i64, b: i64) -> Option<i64> {
    if (b < 0 && a > i64::MAX + b) || (b > 0 && a < i64::MIN + b) {
        None
    } else {
        Some(a - b)
    }
}

fn mul_i64(a: i64, b: i64) -> Option<i64> {
    if a == 0 || b == 0 {
        return Some(0);
    }
    if a > 0 {
        if b > 0 {
            if a > i64::MAX / b {
                None
            } else {
                Some(a * b)
            }
        } else if b < i64::MIN / a {
            None
        } else {
            Some(a * b)
        }
    } else if b > 0 {
        if a < i64::MIN / b {
            None
        } else {
            Some(a * b)
        }
    } else if a < i64::MAX / b {
        None
    } else {
        Some(a * b)
    }
}

fn min_u64(a: u64, b: u64) -> u64 {
    if a < b {
        a
    } else {
        b
    }
}

fn max_u64(a: u64, b: u64) -> u64 {
    if a > b {
        a
    } else {
        b
    }
}

fn min_usize(a: usize, b: usize) -> usize {
    if a < b {
        a
    } else {
        b
    }
}

fn min_i64(a: i64, b: i64) -> i64 {
    if a < b {
        a
    } else {
        b
    }
}

fn max_i64(a: i64, b: i64) -> i64 {
    if a > b {
        a
    } else {
        b
    }
}

fn abs_diff_usize(a: usize, b: usize) -> usize {
    if a >= b {
        a - b
    } else {
        b - a
    }
}

fn eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn contains_usize(xs: &[usize], target: usize) -> bool {
    let mut i: usize = 0;
    while i < xs.len() {
        if xs[i] == target {
            return true;
        }
        i += 1;
    }
    false
}

fn list_min_u64(xs: &[u64]) -> u64 {
    if xs.is_empty() {
        return 0;
    }
    let mut m = xs[0];
    let mut i: usize = 1;
    while i < xs.len() {
        if xs[i] < m {
            m = xs[i];
        }
        i += 1;
    }
    m
}

// ---- Divergence flags (Lux.Contract.Divergence) ----

/// Divergence toggles matching `Lux.Contract.Divergence.Fixes`.
/// `fixes_fixed()` enables every fix (the Rust v1.0 canon); `fixes_python()` reproduces Python v0.9.
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub struct Fixes {
    pub v09_parent_beam_dup: bool,
    pub v09_mtp_zero_commit: bool,
    pub v09_top_k_invalid: bool,
    pub v09_non_monotonic_pos: bool,
    pub eos_in_accepted: bool,
    pub refresh_overrun: bool,
    pub budget_floor: bool,
}

/// The fixed v1.0 specification (all fixes enabled).
pub fn fixes_fixed() -> Fixes {
    Fixes {
        v09_parent_beam_dup: true,
        v09_mtp_zero_commit: true,
        v09_top_k_invalid: true,
        v09_non_monotonic_pos: true,
        eos_in_accepted: true,
        refresh_overrun: true,
        budget_floor: true,
    }
}

/// Python v0.9.0 behavior (all fixes disabled, for counterexample differential tests).
pub fn fixes_python() -> Fixes {
    Fixes {
        v09_parent_beam_dup: false,
        v09_mtp_zero_commit: false,
        v09_top_k_invalid: false,
        v09_non_monotonic_pos: false,
        eos_in_accepted: false,
        refresh_overrun: false,
        budget_floor: false,
    }
}

// ---- Stable selection top-k (Lux.Exec.Select) ----

/// Stable top-`k` indices of `0..scores.len()` sorted descending by `scores[i]` (ties broken by
/// lower index), matching `Lux.Exec.Select.topk (descBy scores)`.
pub fn topk_desc_i64(scores: &[i64], k: usize) -> Vec<usize> {
    let n = scores.len();
    let take = min_usize(k, n);
    let mut used: Vec<bool> = Vec::new();
    let mut u: usize = 0;
    while u < n {
        used.push(false);
        u += 1;
    }
    let mut out: Vec<usize> = Vec::new();
    let mut step: usize = 0;
    while step < take {
        let mut best: Option<usize> = None;
        let mut i: usize = 0;
        while i < n {
            if !used[i] {
                match best {
                    None => best = Some(i),
                    Some(b) => {
                        if scores[i] > scores[b] {
                            best = Some(i);
                        }
                    }
                }
            }
            i += 1;
        }
        match best {
            None => break,
            Some(b) => {
                used[b] = true;
                out.push(b);
            }
        }
        step += 1;
    }
    out
}

/// Stable top-`k` indices of `0..scores.len()` where `None` ranks strictly below every `Some(_)`,
/// matching `Lux.Exec.Select.topk (descOpt scores)`.
pub fn topk_desc_opt_i64(scores: &[Option<i64>], k: usize) -> Vec<usize> {
    let n = scores.len();
    let take = min_usize(k, n);
    let mut used: Vec<bool> = Vec::new();
    let mut u: usize = 0;
    while u < n {
        used.push(false);
        u += 1;
    }
    let mut out: Vec<usize> = Vec::new();
    let mut step: usize = 0;
    while step < take {
        let mut best: Option<usize> = None;
        let mut i: usize = 0;
        while i < n {
            if !used[i] {
                match best {
                    None => best = Some(i),
                    Some(b) => {
                        let beats = match (scores[i], scores[b]) {
                            (Some(xi), Some(xb)) => xi > xb,
                            (Some(_), None) => true,
                            (None, _) => false,
                        };
                        if beats {
                            best = Some(i);
                        }
                    }
                }
            }
            i += 1;
        }
        match best {
            None => break,
            Some(b) => {
                used[b] = true;
                out.push(b);
            }
        }
        step += 1;
    }
    out
}

// ---- UpperBound & shared parent / stage-1 / causal core (Lux.Exec.UpperBound) ----

/// Error classes matching `Lux.Exec.UpperBound.Err` plus `Overflow`.
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub enum RouteErr {
    ValueError,
    IndexError,
    RuntimeError,
    ParentBeam,
    TopKInvalid,
    NonMonotonic,
    Overflow,
}

/// Attention dispatch geometry passed to `ub_dispatch` and `ps_dispatch`.
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub struct AttnShape {
    pub hq: u64,
    pub hkv: u64,
    pub q_len: usize,
    pub bsz: usize,
    pub rel_bias: bool,
}

/// Exact ceiling division `ceil(n / d)`, returning `None` if `d == 0`. Never overflows `n + d - 1`.
pub fn ceil_div_u64(n: u64, d: u64) -> Option<u64> {
    if d == 0 {
        None
    } else {
        let q = n / d;
        let r = n % d;
        if r == 0 {
            Some(q)
        } else {
            add_u64(q, 1)
        }
    }
}

/// Parent count for `n_c` leaves and group size `g` (`Lux.Exec.UpperBound.numParents`):
/// returns `n_c` when `n_c < g`, else `ceil(n_c / g)`. Returns `None` if `g == 0`.
pub fn num_parents(n_c: u64, g: u64) -> Option<u64> {
    if g == 0 {
        None
    } else if n_c < g {
        Some(n_c)
    } else {
        ceil_div_u64(n_c, g)
    }
}

/// Half-open child ranges `[lo, hi)` of each parent built by `merge_semigroup_digests` /
/// `merge_photon_summaries_semigroup` (`Lux.Exec.UpperBound.parentGroups`).
pub fn parent_groups(n_c: usize, g: usize) -> Option<Vec<(usize, usize)>> {
    if g == 0 {
        return None;
    }
    let mut out: Vec<(usize, usize)> = Vec::new();
    let full = n_c / g;
    if full == 0 {
        let mut i: usize = 0;
        while i < n_c {
            out.push((i, i + 1));
            i += 1;
        }
    } else {
        let mut p: usize = 0;
        while p < full {
            let lo = p * g;
            let hi = lo + g;
            out.push((lo, hi));
            p += 1;
        }
        if n_c % g != 0 {
            out.push((full * g, n_c));
        }
    }
    Some(out)
}

/// `n_par_sel = min(n_par, max(beam, ceil(2 * k / g)))` (`Lux.Exec.UpperBound.nParSel`).
pub fn n_par_sel(g: u64, beam: u64, n_par: u64, k: u64) -> Option<u64> {
    if g == 0 {
        return None;
    }
    match mul_u64(2, k) {
        None => None,
        Some(two_k) => match ceil_div_u64(two_k, g) {
            None => None,
            Some(need) => Some(min_u64(n_par, max_u64(beam, need))),
        },
    }
}

/// Expands selected parent ids `pids` into `(leaf_id, valid)` candidate pairs where
/// `valid == (leaf_id < n)` (the stage-1 `valid_mask` of V09-UB-7 / V09-SG-7).
pub fn stage1_valid_mask(n: usize, g: usize, pids: &[usize]) -> Option<Vec<(usize, bool)>> {
    let mut out: Vec<(usize, bool)> = Vec::new();
    let mut ok = true;
    let mut pi: usize = 0;
    while ok && pi < pids.len() {
        match mul_usize(pids[pi], g) {
            None => ok = false,
            Some(base) => {
                let mut o: usize = 0;
                while ok && o < g {
                    match add_usize(base, o) {
                        None => ok = false,
                        Some(cand) => out.push((cand, cand < n)),
                    }
                    o += 1;
                }
            }
        }
        pi += 1;
    }
    if ok {
        Some(out)
    } else {
        None
    }
}

/// Stage-1 leaf expansion & top-`k` selection with `valid_mask` (`Lux.Exec.UpperBound.stage1`).
/// Invalid candidates (`>= n`) receive `None` (ranking strictly below every real score) and are
/// clamped to `n - 1` if selected.
pub fn stage1_expand(
    n: usize,
    g: usize,
    k: usize,
    pids: &[usize],
    leaf_scores: &[i64],
) -> Option<Vec<usize>> {
    if leaf_scores.len() < n {
        return None;
    }
    let masked = match stage1_valid_mask(n, g, pids) {
        None => return None,
        Some(v) => v,
    };
    let mut cand_scores: Vec<Option<i64>> = Vec::new();
    let mut i: usize = 0;
    while i < masked.len() {
        let (cand, valid) = masked[i];
        if valid {
            cand_scores.push(Some(leaf_scores[cand]));
        } else {
            cand_scores.push(None);
        }
        i += 1;
    }
    let take = min_usize(k, masked.len());
    let picked = topk_desc_opt_i64(&cand_scores, take);
    let mut out: Vec<usize> = Vec::new();
    let mut j: usize = 0;
    while j < picked.len() {
        let cand = masked[picked[j]].0;
        let clamped = if n == 0 { 0 } else { min_usize(cand, n - 1) };
        out.push(clamped);
        j += 1;
    }
    Some(out)
}

/// `UpperBound.route` (`select_topk_pages_per_head`, V09-UB-6/7/8).
pub fn ub_route(
    fixes: Fixes,
    g: usize,
    top_parents: usize,
    np: usize,
    top_k: i64,
    parent_scores: &[i64],
    leaf_scores: &[i64],
) -> Result<Vec<usize>, RouteErr> {
    if fixes.v09_parent_beam_dup && top_parents < 2 {
        return Err(RouteErr::ParentBeam);
    }
    if fixes.v09_top_k_invalid && top_k <= 0 {
        return Err(RouteErr::TopKInvalid);
    }
    if g == 0 || leaf_scores.len() < np {
        return Err(RouteErr::ValueError);
    }
    let np_i64 = if (np as u64) > (i64::MAX as u64) {
        return Err(RouteErr::Overflow);
    } else {
        np as i64
    };
    let k_eff = min_i64(top_k, np_i64);
    if k_eff >= np_i64 {
        let mut all: Vec<usize> = Vec::new();
        let mut i: usize = 0;
        while i < np {
            all.push(i);
            i += 1;
        }
        return Ok(all);
    }
    if k_eff < 0 {
        return Err(RouteErr::RuntimeError);
    }
    let k_u = k_eff as usize;
    let four_g = match mul_usize(4, g) {
        None => return Err(RouteErr::Overflow),
        Some(v) => v,
    };
    let n_par_u64 = match num_parents(np as u64, g as u64) {
        None => return Err(RouteErr::Overflow),
        Some(v) => v,
    };
    let n_par = n_par_u64 as usize;
    if np > 4096 && four_g <= np && top_parents < n_par {
        if parent_scores.len() < n_par {
            return Err(RouteErr::ValueError);
        }
        let n_sel = match n_par_sel(g as u64, top_parents as u64, n_par_u64, k_u as u64) {
            None => return Err(RouteErr::Overflow),
            Some(v) => v as usize,
        };
        let pids = topk_desc_i64(&parent_scores[..n_par], n_sel);
        match stage1_expand(np, g, k_u, &pids, &leaf_scores[..np]) {
            None => Err(RouteErr::Overflow),
            Some(ids) => Ok(ids),
        }
    } else {
        Ok(topk_desc_i64(&leaf_scores[..np], k_u))
    }
}

/// Paged dispatch outcome (`Lux.Exec.UpperBound.Pages`).
#[derive(Clone, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub enum UbPages {
    Sparse(Vec<usize>),
    Dense,
}

/// `UpperBound.dispatch` (`attention_forward`, V09-UB-9).
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors Lux.Exec.UpperBound.dispatch parameters directly"
)]
pub fn ub_dispatch(
    fixes: Fixes,
    g: usize,
    np: usize,
    shape: AttnShape,
    top_k: Option<i64>,
    fixed_ids: Option<&[usize]>,
    parent_scores: &[i64],
    leaf_scores: &[i64],
) -> Result<Option<UbPages>, RouteErr> {
    if shape.q_len == 0 {
        return Ok(None);
    }
    if shape.hkv == 0 || shape.hq % shape.hkv != 0 {
        return Err(RouteErr::ValueError);
    }
    if np == 0 {
        return Ok(Some(UbPages::Dense));
    }
    let selected: Option<Vec<usize>> = match fixed_ids {
        Some(ids) => {
            let mut copy: Vec<usize> = Vec::new();
            let mut i: usize = 0;
            while i < ids.len() {
                copy.push(ids[i]);
                i += 1;
            }
            Some(copy)
        }
        None => match top_k {
            None => None,
            Some(k) => {
                let np_i64 = if (np as u64) > (i64::MAX as u64) {
                    return Err(RouteErr::Overflow);
                } else {
                    np as i64
                };
                if k < np_i64 {
                    match ub_route(fixes, g, 32, np, k, parent_scores, leaf_scores) {
                        Err(e) => return Err(e),
                        Ok(ids) => Some(ids),
                    }
                } else {
                    None
                }
            }
        },
    };
    match selected {
        None => Ok(Some(UbPages::Dense)),
        Some(ids) => {
            if shape.rel_bias && shape.bsz != 1 {
                Err(RouteErr::ValueError)
            } else if ids.is_empty() {
                Err(RouteErr::IndexError)
            } else {
                Ok(Some(UbPages::Sparse(ids)))
            }
        }
    }
}

/// Cache segment kind for causal masking (`Lux.Exec.UpperBound.SegKind`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub enum SegKind {
    Tok,
    Tile,
    Summ,
}

/// Cache segment and its token positions (`Lux.Exec.UpperBound.Seg`).
#[derive(Clone, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub struct Seg {
    pub kind: SegKind,
    pub pos: Vec<u64>,
}

/// Returns `true` iff `xs` is non-decreasing (`Lux.Exec.UpperBound.monoB`).
pub fn is_non_decreasing(xs: &[u64]) -> bool {
    if xs.len() <= 1 {
        return true;
    }
    let mut i: usize = 1;
    while i < xs.len() {
        if xs[i - 1] > xs[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether key position `p` in segment `seg` is visible to query position `qp`
/// (`Lux.Exec.UpperBound.segVisible`).
pub fn seg_visible(prefill: bool, min_q: u64, qp: u64, seg: &Seg, p: u64) -> bool {
    if !prefill {
        return true;
    }
    let last = if seg.pos.is_empty() {
        0
    } else {
        seg.pos[seg.pos.len() - 1]
    };
    match seg.kind {
        SegKind::Tok => p <= qp,
        SegKind::Tile => last < min_q || p <= qp,
        SegKind::Summ => last <= qp,
    }
}

fn seg_monotonic_ok(seg: &Seg) -> bool {
    match seg.kind {
        SegKind::Tok => true,
        SegKind::Tile | SegKind::Summ => is_non_decreasing(&seg.pos),
    }
}

/// Causal visibility matrix per query across segments (`Lux.Exec.UpperBound.causalMask`,
/// V09-UB-10 / V09-SG-11). Under `fixes.v09_non_monotonic_pos`, rejects non-monotonic
/// `Tile`/`Summ` segments in causal prefill with [`RouteErr::NonMonotonic`].
pub fn causal_mask(
    fixes: Fixes,
    causal: bool,
    q_pos: &[u64],
    segs: &[Seg],
) -> Result<Vec<Vec<bool>>, RouteErr> {
    let prefill = causal && q_pos.len() > 1;
    if fixes.v09_non_monotonic_pos && prefill {
        let mut ok = true;
        let mut si: usize = 0;
        while ok && si < segs.len() {
            if !seg_monotonic_ok(&segs[si]) {
                ok = false;
            }
            si += 1;
        }
        if !ok {
            return Err(RouteErr::NonMonotonic);
        }
    }
    let min_q = list_min_u64(q_pos);
    let mut out: Vec<Vec<bool>> = Vec::new();
    let mut qi: usize = 0;
    while qi < q_pos.len() {
        let qp = q_pos[qi];
        let mut row: Vec<bool> = Vec::new();
        let mut si: usize = 0;
        while si < segs.len() {
            let seg = &segs[si];
            let mut pi: usize = 0;
            while pi < seg.pos.len() {
                row.push(seg_visible(prefill, min_q, qp, seg, seg.pos[pi]));
                pi += 1;
            }
            si += 1;
        }
        out.push(row);
        qi += 1;
    }
    Ok(out)
}

// ---- v0.9 PhotonSemigroup (Lux.Exec.PhotonSemigroup) ----

/// Token/block flush counters of `PhotonSemigroupPagedKVCache` (`photon_semigroup_kv.py:401-443`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub struct PsFlushState {
    pub total: u64,
    pub sink: u64,
    pub blocks: u64,
    pub tail: u64,
}

/// Empty initial `PhotonSemigroup` flush state.
pub fn ps_flush_init() -> PsFlushState {
    PsFlushState {
        total: 0,
        sink: 0,
        blocks: 0,
        tail: 0,
    }
}

/// Appends `t` tokens to `PhotonSemigroupPagedKVCache` (sink -> exact recent tail -> flushed
/// completed leaf blocks of size `block_size`). Returns `None` if `block_size == 0` or on `u64`
/// overflow.
pub fn ps_flush_append(
    block_size: u64,
    sink_cap: u64,
    recent_window: u64,
    s: PsFlushState,
    t: u64,
) -> Option<PsFlushState> {
    if block_size == 0 {
        return None;
    }
    if t == 0 {
        return Some(s);
    }
    let total_new = match add_u64(s.total, t) {
        None => return None,
        Some(v) => v,
    };
    let sink_room = if sink_cap > s.sink {
        sink_cap - s.sink
    } else {
        0
    };
    let take = if sink_room < t { sink_room } else { t };
    let sink_new = match add_u64(s.sink, take) {
        None => return None,
        Some(v) => v,
    };
    let rem = t - take;
    if rem == 0 {
        return Some(PsFlushState {
            total: total_new,
            sink: sink_new,
            blocks: s.blocks,
            tail: s.tail,
        });
    }
    let tail_tmp = match add_u64(s.tail, rem) {
        None => return None,
        Some(v) => v,
    };
    let avail = if tail_tmp > recent_window {
        tail_tmp - recent_window
    } else {
        0
    };
    let n_new = avail / block_size;
    let blocks_new = match add_u64(s.blocks, n_new) {
        None => return None,
        Some(v) => v,
    };
    let flushed = n_new * block_size;
    let tail_new = tail_tmp - flushed;
    Some(PsFlushState {
        total: total_new,
        sink: sink_new,
        blocks: blocks_new,
        tail: tail_new,
    })
}

/// Materialized parent count in `PhotonSemigroupPagedKVCache._consolidate`:
/// parents are built iff `num_blocks >= 2 * parent_group`, in which case there are
/// `ceil(num_blocks / parent_group)` parents (including the remainder parent, V09-SG-5).
pub fn ps_parent_count(num_blocks: u64, parent_group: u64) -> Option<u64> {
    if parent_group == 0 {
        return None;
    }
    match mul_u64(2, parent_group) {
        None => None,
        Some(min_blocks) => {
            if num_blocks >= min_blocks {
                ceil_div_u64(num_blocks, parent_group)
            } else {
                Some(0)
            }
        }
    }
}

/// Background summary attention mode (`Lux.Exec.PhotonSemigroup.BgMode`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub enum BgMode {
    None,
    Jensen,
    Cumulant,
}

/// Routing configuration of `PhotonSemigroupPagedKVCache` (`Lux.Exec.PhotonSemigroup.Cfg`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub struct PsCfg {
    pub g: usize,
    pub beam: usize,
    pub hier_min: usize,
    pub use_hier: bool,
    pub drop_raw: bool,
    pub bg: BgMode,
}

/// Default `PsCfg` (`G = 16, beam = 256, hier_min = 8192, use_hier = true, bg = Cumulant`).
pub fn ps_cfg_default() -> PsCfg {
    PsCfg {
        g: 16,
        beam: 256,
        hier_min: 8192,
        use_hier: true,
        drop_raw: false,
        bg: BgMode::Cumulant,
    }
}

/// Constructor guards of `PhotonSemigroupPagedKVCache.__init__` (`Lux.Exec.PhotonSemigroup.validate`).
pub fn ps_validate(bg: &[u8], drop_raw: bool, codec_bf16: bool) -> Result<BgMode, RouteErr> {
    let mode = if eq_bytes(bg, b"none") {
        BgMode::None
    } else if eq_bytes(bg, b"jensen") {
        BgMode::Jensen
    } else if eq_bytes(bg, b"cumulant") {
        BgMode::Cumulant
    } else {
        return Err(RouteErr::ValueError);
    };
    if drop_raw && mode == BgMode::None {
        return Err(RouteErr::ValueError);
    }
    if !codec_bf16 {
        return Err(RouteErr::ValueError);
    }
    Ok(mode)
}

/// `PhotonSemigroup.route` (`select_topk_blocks_hierarchical`, V09-SG-6/7/8).
pub fn ps_route(
    fixes: Fixes,
    cfg: PsCfg,
    force_flat: bool,
    nb: usize,
    top_k: i64,
    parent_scores: &[i64],
    leaf_scores: &[i64],
) -> Result<Vec<usize>, RouteErr> {
    if fixes.v09_parent_beam_dup && cfg.beam < 2 {
        return Err(RouteErr::ParentBeam);
    }
    if fixes.v09_top_k_invalid && top_k < 0 {
        return Err(RouteErr::TopKInvalid);
    }
    if cfg.g == 0 || leaf_scores.len() < nb {
        return Err(RouteErr::ValueError);
    }
    let nb_i64 = if (nb as u64) > (i64::MAX as u64) {
        return Err(RouteErr::Overflow);
    } else {
        nb as i64
    };
    let k_eff = min_i64(top_k, nb_i64);
    if k_eff <= 0 {
        return Ok(Vec::new());
    }
    if k_eff >= nb_i64 {
        let mut all: Vec<usize> = Vec::new();
        let mut i: usize = 0;
        while i < nb {
            all.push(i);
            i += 1;
        }
        return Ok(all);
    }
    let k_u = k_eff as usize;
    let two_g = match mul_usize(2, cfg.g) {
        None => return Err(RouteErr::Overflow),
        Some(v) => v,
    };
    let n_par_u64 = match num_parents(nb as u64, cfg.g as u64) {
        None => return Err(RouteErr::Overflow),
        Some(v) => v,
    };
    let n_par = n_par_u64 as usize;
    if cfg.use_hier && !force_flat && cfg.hier_min < nb && two_g <= nb && cfg.beam < n_par {
        if parent_scores.len() < n_par {
            return Err(RouteErr::ValueError);
        }
        let n_sel = match n_par_sel(cfg.g as u64, cfg.beam as u64, n_par_u64, k_u as u64) {
            None => return Err(RouteErr::Overflow),
            Some(v) => v as usize,
        };
        let pids = topk_desc_i64(&parent_scores[..n_par], n_sel);
        match stage1_expand(nb, cfg.g, k_u, &pids, &leaf_scores[..nb]) {
            None => Err(RouteErr::Overflow),
            Some(ids) => Ok(ids),
        }
    } else {
        Ok(topk_desc_i64(&leaf_scores[..nb], k_u))
    }
}

/// Cold-context branch selector (`Lux.Exec.PhotonSemigroup.Branch`).
#[derive(Clone, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub enum PsBranch {
    PureMerged,
    Sparse(Vec<usize>),
    Dense,
}

/// `PhotonSemigroup.dispatch` (`attention_forward` cold-context branch, V09-SG-9).
pub fn ps_dispatch(
    fixes: Fixes,
    cfg: PsCfg,
    nb: usize,
    shape: AttnShape,
    top_k: Option<i64>,
    parent_scores: &[i64],
    leaf_scores: &[i64],
) -> Result<Option<PsBranch>, RouteErr> {
    if shape.q_len == 0 {
        return Ok(None);
    }
    if shape.hkv == 0 || shape.hq % shape.hkv != 0 {
        return Err(RouteErr::ValueError);
    }
    if nb == 0 {
        return Ok(Some(PsBranch::Dense));
    }
    let is_zero_k = matches!(top_k, Some(0));
    if cfg.drop_raw || is_zero_k {
        if cfg.bg == BgMode::None {
            return Err(RouteErr::ValueError);
        } else {
            return Ok(Some(PsBranch::PureMerged));
        }
    }
    match top_k {
        None => Ok(Some(PsBranch::Dense)),
        Some(k) => {
            let nb_i64 = if (nb as u64) > (i64::MAX as u64) {
                return Err(RouteErr::Overflow);
            } else {
                nb as i64
            };
            if k < nb_i64 {
                match ps_route(fixes, cfg, false, nb, k, parent_scores, leaf_scores) {
                    Err(e) => Err(e),
                    Ok(sel) => {
                        if shape.rel_bias && shape.bsz != 1 {
                            Err(RouteErr::ValueError)
                        } else if sel.is_empty() {
                            Err(RouteErr::IndexError)
                        } else {
                            Ok(Some(PsBranch::Sparse(sel)))
                        }
                    }
                }
            } else {
                Ok(Some(PsBranch::Dense))
            }
        }
    }
}

/// Leaf attention source (`Lux.Exec.PhotonSemigroup.Src`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub enum LeafSrc {
    Raw,
    Summary,
}

/// Cold-context `(leaf, source)` contributions (V09-SG-10 zero double-counting).
pub fn ps_contributions(br: &PsBranch, bg: BgMode, nb: usize) -> Vec<(usize, LeafSrc)> {
    let mut out: Vec<(usize, LeafSrc)> = Vec::new();
    match br {
        PsBranch::PureMerged => {
            let mut b: usize = 0;
            while b < nb {
                out.push((b, LeafSrc::Summary));
                b += 1;
            }
        }
        PsBranch::Dense => {
            let mut b: usize = 0;
            while b < nb {
                out.push((b, LeafSrc::Raw));
                b += 1;
            }
        }
        PsBranch::Sparse(sel) => {
            let mut i: usize = 0;
            while i < sel.len() {
                out.push((sel[i], LeafSrc::Raw));
                i += 1;
            }
            if bg != BgMode::None {
                let mut b: usize = 0;
                while b < nb {
                    if !contains_usize(sel, b) {
                        out.push((b, LeafSrc::Summary));
                    }
                    b += 1;
                }
            }
        }
    }
    out
}

/// Two summary slots (background + peak) iff `dual && block_size >= 2` (V09-SG-12).
pub fn ps_is_dual(dual: bool, block_size: u64) -> bool {
    dual && block_size >= 2
}

/// Summary slots per leaf block: `2` when dual, else `1` (`Lux.Exec.PhotonSemigroup.slotsPerBlock`).
pub fn ps_slots_per_block(dual: bool, block_size: u64) -> u64 {
    if ps_is_dual(dual, block_size) {
        2
    } else {
        1
    }
}

/// Background mass `n_eff = max(C - 1, 1)` when dual, else `C` (`Lux.Exec.PhotonSemigroup.bgMass`).
pub fn ps_bg_mass(dual: bool, block_size: u64) -> u64 {
    if ps_is_dual(dual, block_size) {
        if block_size > 1 {
            block_size - 1
        } else {
            1
        }
    } else {
        block_size
    }
}

/// Peak slot mass: `1` when dual, else `0`. Satisfies `ps_bg_mass + ps_peak_mass == block_size`.
pub fn ps_peak_mass(dual: bool, block_size: u64) -> u64 {
    if ps_is_dual(dual, block_size) {
        1
    } else {
        0
    }
}

/// Dense tile block count `max(64, 4096 / block_size)` (`Lux.Exec.PhotonSemigroup.tileBlocks`).
pub fn ps_tile_blocks(block_size: u64) -> Option<u64> {
    if block_size == 0 {
        None
    } else {
        Some(max_u64(64, 4096 / block_size))
    }
}

// ---- MTP drafter KV cache (Lux.Exec.Mtp) ----

/// Discrete MTP drafter KV cache state (`Lux.Exec.Mtp.MtpSt`).
#[derive(Clone)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
pub struct MtpState {
    pub cap: usize,
    pub kv_len: usize,
    pub valid: Vec<bool>,
}

/// Error classes of `Mtp` (`Lux.Exec.Mtp.Err` plus `Overflow`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub enum MtpErr {
    ValueError,
    ZeroK,
    Overflow,
}

fn mtp_set_range(cap: usize, valid: &[bool], start: usize, count: usize, value: bool) -> Vec<bool> {
    let mut out: Vec<bool> = Vec::new();
    let mut c: usize = 0;
    while c < cap {
        let cur = if c < valid.len() { valid[c] } else { false };
        out.push(cur);
        c += 1;
    }
    if cap == 0 {
        return out;
    }
    let mut j: usize = 0;
    while j < count {
        // `start + j` is bounded by caller check (`start + count <= cap`).
        let slot = (start + j) % cap;
        out[slot] = value;
        j += 1;
    }
    out
}

/// `Mtp.reset`: empty cache with `kv_len = 0` and all `cap` slots masked `false`.
pub fn mtp_reset(cap: usize) -> MtpState {
    let mut valid: Vec<bool> = Vec::new();
    let mut i: usize = 0;
    while i < cap {
        valid.push(false);
        i += 1;
    }
    MtpState {
        cap,
        kv_len: 0,
        valid,
    }
}

/// `Mtp.ingest` (`ingest_accepted`, V09-MTP-1/3): `len == 0` is a no-op; `kv_len + len > cap`
/// returns `Err(MtpErr::ValueError)`.
pub fn mtp_ingest(st: &MtpState, len: usize) -> Result<MtpState, MtpErr> {
    if len == 0 {
        return Ok(st.clone());
    }
    let next_len = match add_usize(st.kv_len, len) {
        None => return Err(MtpErr::Overflow),
        Some(v) => v,
    };
    if next_len > st.cap {
        return Err(MtpErr::ValueError);
    }
    let next_valid = mtp_set_range(st.cap, &st.valid, st.kv_len, len, true);
    Ok(MtpState {
        cap: st.cap,
        kv_len: next_len,
        valid: next_valid,
    })
}

/// `Mtp.propose` (`propose_k_tokens`, V09-MTP-1/2/3): drafts `[kv_len, kv_len + k)`, then
/// rolls back `[kv_len + start, kv_len + k)` where `start = if commit_step0 { 1 } else { 0 }`.
/// Under `fixes.v09_mtp_zero_commit`, rejects `k == 0` with `Err(MtpErr::ZeroK)`.
pub fn mtp_propose(
    fixes: Fixes,
    st: &MtpState,
    k: usize,
    commit_step0: bool,
) -> Result<MtpState, MtpErr> {
    if fixes.v09_mtp_zero_commit && k == 0 {
        return Err(MtpErr::ZeroK);
    }
    let end = match add_usize(st.kv_len, k) {
        None => return Err(MtpErr::Overflow),
        Some(v) => v,
    };
    if end > st.cap {
        return Err(MtpErr::ValueError);
    }
    let start: usize = if commit_step0 { 1 } else { 0 };
    let v1 = mtp_set_range(st.cap, &st.valid, st.kv_len, k, true);
    let v2 = if start < k {
        mtp_set_range(st.cap, &v1, st.kv_len + start, k - start, false)
    } else {
        v1
    };
    let next_len = if commit_step0 {
        match add_usize(st.kv_len, 1) {
            None => return Err(MtpErr::Overflow),
            Some(v) => v,
        }
    } else {
        st.kv_len
    };
    Ok(MtpState {
        cap: st.cap,
        kv_len: next_len,
        valid: v2,
    })
}

/// Checks the MTP prefix invariant: `kv_len <= cap`, `valid.len() == cap`, and
/// `valid[c] == (c < kv_len)` (`Lux.Exec.Mtp.Inv`).
pub fn mtp_check_inv(st: &MtpState) -> bool {
    if st.kv_len > st.cap || st.valid.len() != st.cap {
        return false;
    }
    let mut c: usize = 0;
    while c < st.cap {
        if st.valid[c] != (c < st.kv_len) {
            return false;
        }
        c += 1;
    }
    true
}

/// Column visibility for query row `row` of an ingest batch of length `len` (`Lux.Exec.Mtp.ingestVisible`).
pub fn mtp_ingest_visible(st: &MtpState, len: usize, row: usize, col: usize) -> Option<bool> {
    let end = match add_usize(st.kv_len, len) {
        None => return None,
        Some(v) => v,
    };
    if end > st.cap || row >= len || st.cap == 0 {
        return None;
    }
    let after = mtp_set_range(st.cap, &st.valid, st.kv_len, len, true);
    let col_ok = col < after.len() && after[col];
    let slot_i = (st.kv_len + row) % st.cap;
    Some(col_ok && (len <= 1 || col <= slot_i))
}

/// Column visibility at draft step `step` (`Lux.Exec.Mtp.stepVisible`).
pub fn mtp_step_visible(st: &MtpState, step: usize, col: usize) -> Option<bool> {
    let count = match add_usize(step, 1) {
        None => return None,
        Some(v) => v,
    };
    let end = match add_usize(st.kv_len, count) {
        None => return None,
        Some(v) => v,
    };
    if end > st.cap {
        return None;
    }
    let after = mtp_set_range(st.cap, &st.valid, st.kv_len, count, true);
    Some(col < after.len() && after[col])
}

// ---- Speculative decoding (Lux.Exec.SpecDecode) ----

/// First index of a maximal entry (`0` when empty, matching `Lux.Exec.SpecDecode.argmaxFirst`).
pub fn argmax_first(row: &[i64]) -> usize {
    if row.is_empty() {
        return 0;
    }
    let mut best_idx: usize = 0;
    let mut best_val = row[0];
    let mut i: usize = 1;
    while i < row.len() {
        if row[i] > best_val {
            best_val = row[i];
            best_idx = i;
        }
        i += 1;
    }
    best_idx
}

/// `verify_greedy_draft_tokens` (`Lux.Exec.SpecDecode.verifyGreedy`):
/// requires `preds.len() > draft.len()`, returns `(emitted, accepted)` with
/// `emitted.len() == accepted + 1`.
pub fn verify_greedy(draft: &[u32], preds: &[u32]) -> Option<(Vec<u32>, usize)> {
    if preds.len() <= draft.len() {
        return None;
    }
    let mut emitted: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < draft.len() {
        let p = preds[i];
        emitted.push(p);
        if p != draft[i] {
            return Some((emitted, i));
        }
        i += 1;
    }
    emitted.push(preds[draft.len()]);
    Some((emitted, draft.len()))
}

/// Cuts `tokens` right after the first `eos` (inclusive) (`Lux.Exec.SpecDecode.cutEos`).
pub fn cut_eos(eos: Option<u32>, tokens: &[u32]) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < tokens.len() {
        let tok = tokens[i];
        out.push(tok);
        match eos {
            Some(e) if tok == e => return out,
            _ => {}
        }
        i += 1;
    }
    out
}

/// `acceptGreedy` (`Lux.Exec.SpecDecode.acceptGreedy`, `LX-SPEC-ACC-1`):
/// under `fixes.eos_in_accepted`, stops at the first EOS among emitted tokens and shrinks
/// `accepted = emitted.len() - 1`.
pub fn accept_greedy(
    fixes: Fixes,
    eos: Option<u32>,
    draft: &[u32],
    preds: &[u32],
) -> Option<(Vec<u32>, usize)> {
    match verify_greedy(draft, preds) {
        None => None,
        Some((emitted, accepted)) => {
            if fixes.eos_in_accepted {
                let cut = cut_eos(eos, &emitted);
                let acc = if cut.is_empty() { 0 } else { cut.len() - 1 };
                Some((cut, acc))
            } else {
                Some((emitted, accepted))
            }
        }
    }
}

/// Normalized configuration of `PromptLookupDrafter` (`Lux.Exec.SpecDecode.Pld`).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub struct PldConfig {
    pub max_ngram: usize,
    pub min_ngram: usize,
    pub draft_k: usize,
}

/// Normalizes `(max_ngram, min_ngram, draft_k)` (`Lux.Exec.SpecDecode.Pld.ofArgs`).
pub fn pld_config_from_args(max_ngram: i64, min_ngram: i64, draft_k: i64) -> Option<PldConfig> {
    let mx = max_i64(1, max_ngram);
    let mn = max_i64(1, min_i64(min_ngram, mx));
    let dk = max_i64(1, draft_k);
    if (mx as u64) > (u32::MAX as u64) || (dk as u64) > (u32::MAX as u64) {
        return None;
    }
    Some(PldConfig {
        max_ngram: mx as usize,
        min_ngram: mn as usize,
        draft_k: dk as usize,
    })
}

fn slice_eq_u32(a: &[u32], a_off: usize, b: &[u32], b_off: usize, len: usize) -> bool {
    let mut k: usize = 0;
    while k < len {
        if a[a_off + k] != b[b_off + k] {
            return false;
        }
        k += 1;
    }
    true
}

/// `PromptLookupDrafter.propose_with_confidence` (`Lux.Exec.SpecDecode.propose`, `LX-SPEC-PLD-1`):
/// searches longest suffix n-gram first (`max_n` down to `min_ngram`), most recent occurrence
/// first (`corpus.len() - n - 1` down to `0`), returning `(draft, matched_n)`.
pub fn prompt_lookup_propose(
    cfg: PldConfig,
    corpus: &[u32],
    recent: &[u32],
    k_override: Option<i64>,
) -> (Vec<u32>, usize) {
    let want: usize = match k_override {
        None => cfg.draft_k,
        Some(k) => {
            let clamped = max_i64(1, k);
            if (clamped as u64) > (u32::MAX as u64) {
                u32::MAX as usize
            } else {
                clamped as usize
            }
        }
    };
    if recent.is_empty() || corpus.len() < 2 || want == 0 {
        return (Vec::new(), 0);
    }
    let max_n = min_usize(cfg.max_ngram, min_usize(recent.len(), corpus.len() - 1));
    if max_n < cfg.min_ngram {
        return (Vec::new(), 0);
    }
    let mut n = max_n;
    let mut done = false;
    let mut out_draft: Vec<u32> = Vec::new();
    let mut out_n: usize = 0;
    while !done && n >= cfg.min_ngram {
        let recent_off = recent.len() - n;
        let num_starts = corpus.len() - n;
        let mut t: usize = 0;
        while !done && t < num_starts {
            let i = num_starts - 1 - t;
            if slice_eq_u32(corpus, i, recent, recent_off, n) {
                let cont_start = i + n;
                let avail = corpus.len() - cont_start;
                if avail > 0 {
                    let take = min_usize(want, avail);
                    let mut c: usize = 0;
                    while c < take {
                        out_draft.push(corpus[cont_start + c]);
                        c += 1;
                    }
                    out_n = n;
                    done = true;
                }
            }
            t += 1;
        }
        if !done {
            if n == cfg.min_ngram {
                done = true;
            } else {
                n -= 1;
            }
        }
    }
    (out_draft, out_n)
}

// ---- GQA fold / unfold & verify visibility (Lux.Exec.Gqa) ----

/// Contiguous GQA fold `(h, i) -> (h / g, (h % g) * l + i)` (`Lux.Exec.Gqa.fold`, V09-GQA-1).
/// Returns `None` if `g == 0` or the folded row overflows `u64`.
pub fn gqa_fold(g: u64, l: u64, h: u64, i: u64) -> Option<(u64, u64)> {
    if g == 0 {
        return None;
    }
    let kv = h / g;
    let rem = h % g;
    match mul_u64(rem, l) {
        None => None,
        Some(base) => match add_u64(base, i) {
            None => None,
            Some(r) => Some((kv, r)),
        },
    }
}

/// Contiguous GQA unfold `(kv, r) -> (kv * g + r / l, r % l)` (`Lux.Exec.Gqa.unfold`, V09-GQA-1).
/// Returns `None` if `l == 0` or the unfolded head overflows `u64`.
pub fn gqa_unfold(g: u64, l: u64, kv: u64, r: u64) -> Option<(u64, u64)> {
    if l == 0 {
        return None;
    }
    let head_off = r / l;
    let tok_i = r % l;
    match mul_u64(kv, g) {
        None => None,
        Some(base) => match add_u64(base, head_off) {
            None => None,
            Some(h) => Some((h, tok_i)),
        },
    }
}

/// Speculative verify (`l > 1`) and single-token decode (`l <= 1`) visibility predicate
/// (`Lux.Exec.Gqa.verifyVisible`, V09-GQA-2).
pub fn gqa_verify_visible(
    bias_ok: &[bool],
    slot: &[u64],
    l: usize,
    i: usize,
    c: usize,
) -> Option<bool> {
    if c >= bias_ok.len() {
        return None;
    }
    if l <= 1 {
        Some(bias_ok[c])
    } else if i >= slot.len() {
        None
    } else {
        Some(bias_ok[c] && (c as u64) <= slot[i])
    }
}

// ---- Select: Greedy water-filling & Dispersed quota discrete core (Lux.Exec.Select) ----

/// Greedy tier allocation result (`Lux.Exec.Select.Alloc`, integer-scaled exact form).
#[derive(Clone, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
pub struct GreedyTierAlloc {
    pub tiers: Vec<u8>,
    pub total_cost: u64,
    pub total_util: u64,
}

fn gwf_ratio_gt(num_a: u64, den_a: u64, num_b: u64, den_b: u64) -> Option<bool> {
    let lhs = match mul_u64(num_a, den_b) {
        None => return None,
        Some(v) => v,
    };
    let rhs = match mul_u64(num_b, den_a) {
        None => return None,
        Some(v) => v,
    };
    Some(lhs > rhs)
}

fn gwf_pick_best(cand_num: &[u64], cand_den: &[u64], used: &[bool]) -> Option<Option<usize>> {
    let mut first: usize = 0;
    let mut found_first = false;
    while !found_first && first < used.len() {
        if !used[first] {
            found_first = true;
        } else {
            first += 1;
        }
    }
    if !found_first {
        return Some(None);
    }
    let mut best: usize = first;
    let mut ok = true;
    let mut q: usize = first + 1;
    while ok && q < used.len() {
        if !used[q] {
            match gwf_ratio_gt(cand_num[q], cand_den[q], cand_num[best], cand_den[best]) {
                None => ok = false,
                Some(gt) => {
                    if gt {
                        best = q;
                    }
                }
            }
        }
        q += 1;
    }
    if ok {
        Some(Some(best))
    } else {
        None
    }
}

fn gwf_run_greedy(
    scores: &[u64],
    rem_init: u64,
    dc: [u64; 3],
    dg: [u64; 3],
) -> Option<Vec<u8>> {
    let n = scores.len();
    let mut tiers: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < n {
        tiers.push(3);
        i += 1;
    }
    let total_cands = match mul_usize(3, n) {
        None => return None,
        Some(v) => v,
    };
    // Precompute `(score * dg[step], dc[step])` for every candidate `p in 0..3*n`.
    let mut cand_num: Vec<u64> = Vec::new();
    let mut cand_den: Vec<u64> = Vec::new();
    let mut ok = true;
    let mut p: usize = 0;
    while ok && p < total_cands {
        let step = p / n;
        let idx = p % n;
        match mul_u64(scores[idx], dg[step]) {
            None => ok = false,
            Some(num) => {
                cand_num.push(num);
                cand_den.push(dc[step]);
            }
        }
        p += 1;
    }
    if !ok {
        return None;
    }
    // Stable selection sort of `0..3*n` by descending exact rational ratio.
    let mut used: Vec<bool> = Vec::new();
    let mut u: usize = 0;
    while u < total_cands {
        used.push(false);
        u += 1;
    }
    let mut rem_budget = rem_init;
    let mut done = false;
    let mut round: usize = 0;
    while ok && !done && round < total_cands {
        match gwf_pick_best(&cand_num, &cand_den, &used) {
            None => ok = false,
            Some(None) => done = true,
            Some(Some(b)) => {
                used[b] = true;
                let step = b / n;
                let idx = b % n;
                let delta_c = dc[step];
                if delta_c <= rem_budget {
                    tiers[idx] = (2 - step) as u8;
                    rem_budget -= delta_c;
                }
            }
        }
        round += 1;
    }
    if ok {
        Some(tiers)
    } else {
        None
    }
}

fn gwf_sum_totals(
    scores: &[u64],
    tiers: &[u8],
    costs: [u64; 4],
    utils: [u64; 4],
) -> Option<(u64, u64)> {
    let mut total_cost: u64 = 0;
    let mut total_util: u64 = 0;
    let mut ok = true;
    let mut i: usize = 0;
    while ok && i < scores.len() {
        let t = tiers[i] as usize;
        match add_u64(total_cost, costs[t]) {
            None => ok = false,
            Some(c_next) => match mul_u64(scores[i], utils[t]) {
                None => ok = false,
                Some(u_term) => match add_u64(total_util, u_term) {
                    None => ok = false,
                    Some(u_next) => {
                        total_cost = c_next;
                        total_util = u_next;
                    }
                },
            },
        }
        i += 1;
    }
    if ok {
        Some((total_cost, total_util))
    } else {
        None
    }
}

/// Exact integer greedy water-filling (`Lux.Exec.Select.greedy`, `WF-GREEDY-1`):
/// - `costs` strictly decreasing with `costs[3] > 0`
/// - `utils` strictly decreasing
/// - diminishing marginal ratios `r32 > r21 > r10 > 0` checked by exact cross-multiplication
///
/// Returns `None` on invalid tier curve or `u64` arithmetic overflow.
pub fn greedy_water_filling(
    scores: &[u64],
    budget: u64,
    costs: [u64; 4],
    utils: [u64; 4],
    beta_zero: bool,
) -> Option<GreedyTierAlloc> {
    if !(costs[1] < costs[0]
        && costs[2] < costs[1]
        && costs[3] < costs[2]
        && costs[3] > 0
        && utils[1] < utils[0]
        && utils[2] < utils[1]
        && utils[3] < utils[2])
    {
        return None;
    }
    let dc: [u64; 3] = [
        costs[2] - costs[3],
        costs[1] - costs[2],
        costs[0] - costs[1],
    ];
    let dg: [u64; 3] = [
        utils[2] - utils[3],
        utils[1] - utils[2],
        utils[0] - utils[1],
    ];
    // Diminishing marginal returns: dg[0]/dc[0] > dg[1]/dc[1] > dg[2]/dc[2] > 0
    let r32_lhs = match mul_u64(dg[0], dc[1]) {
        None => return None,
        Some(v) => v,
    };
    let r32_rhs = match mul_u64(dg[1], dc[0]) {
        None => return None,
        Some(v) => v,
    };
    let r21_lhs = match mul_u64(dg[1], dc[2]) {
        None => return None,
        Some(v) => v,
    };
    let r21_rhs = match mul_u64(dg[2], dc[1]) {
        None => return None,
        Some(v) => v,
    };
    if !(r32_lhs > r32_rhs && r21_lhs > r21_rhs) {
        return None;
    }

    let n = scores.len();
    if n == 0 {
        return Some(GreedyTierAlloc {
            tiers: Vec::new(),
            total_cost: 0,
            total_util: 0,
        });
    }
    let n_u64 = n as u64;
    let min_cost = match mul_u64(n_u64, costs[3]) {
        None => return None,
        Some(v) => v,
    };
    let max_cost = match mul_u64(n_u64, costs[0]) {
        None => return None,
        Some(v) => v,
    };

    let tiers: Vec<u8> = if budget <= min_cost {
        let mut t_vec: Vec<u8> = Vec::new();
        let mut i: usize = 0;
        while i < n {
            t_vec.push(3);
            i += 1;
        }
        t_vec
    } else if budget >= max_cost && beta_zero {
        let mut t_vec: Vec<u8> = Vec::new();
        let mut i: usize = 0;
        while i < n {
            t_vec.push(0);
            i += 1;
        }
        t_vec
    } else {
        match gwf_run_greedy(scores, budget - min_cost, dc, dg) {
            None => return None,
            Some(v) => v,
        }
    };

    let (total_cost, total_util) = match gwf_sum_totals(scores, &tiers, costs, utils) {
        None => return None,
        Some(v) => v,
    };

    Some(GreedyTierAlloc {
        tiers,
        total_cost,
        total_util,
    })
}

/// Dispersed quota configuration (`Lux.Exec.Select.DqCfg`) with exact integer rational weights
/// `l1_num / lam_den`, `l1o_num / lam_den`, `l2_num / lam_den`, `l3_num / lam_den`.
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
pub struct DqCfg {
    pub k: i64,
    pub recent_start: Option<i64>,
    pub delta: i64,
    pub l1_num: i64,
    pub l1o_num: i64,
    pub l2_num: i64,
    pub l3_num: i64,
    pub lam_den: i64,
    pub min_score: i64,
    pub max_cores: Option<i64>,
}

/// Default `DqCfg` matching `water_filling.py:224-318` (`l1 = 1/5 = 40/200`, `l1o = 2/25 = 16/200`,
/// `l2 = 1/20 = 10/200`, `l3 = 1/40 = 5/200`, `delta = 4`, `min_score = 0`).
pub fn dq_cfg_default(k: i64) -> DqCfg {
    DqCfg {
        k,
        recent_start: None,
        delta: 4,
        l1_num: 40,
        l1o_num: 16,
        l2_num: 10,
        l3_num: 5,
        lam_den: 200,
        min_score: 0,
        max_cores: None,
    }
}

/// `limit = n` or `min(n, max(0, recent_start))` (`Lux.Exec.Select.dqLimit`).
pub fn dq_limit(n: usize, recent_start: Option<i64>) -> usize {
    match recent_start {
        None => n,
        Some(r) => {
            if r <= 0 {
                0
            } else {
                let ru = r as u64;
                if ru >= (n as u64) {
                    n
                } else {
                    ru as usize
                }
            }
        }
    }
}

/// `core_cap` (`Lux.Exec.Select.coreCap`).
pub fn dq_core_cap(k: i64, max_cores: Option<i64>) -> i64 {
    match max_cores {
        Some(m) => m,
        None => {
            if k >= 12 {
                max_i64(4, min_i64(8, k / 3))
            } else {
                max_i64(4, k / 2)
            }
        }
    }
}

/// NMS span cores of `scores` (`Lux.Exec.Select.nmsCores`, `WF-DQ-1`).
pub fn nms_cores(scores: &[i64], cfg: DqCfg) -> Vec<usize> {
    let limit = dq_limit(scores.len(), cfg.recent_start);
    let cap = dq_core_cap(cfg.k, cfg.max_cores);

    // Filter `i < limit` with `scores[i] > cfg.min_score`.
    let mut cands: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < limit {
        if scores[i] > cfg.min_score {
            cands.push(i);
        }
        i += 1;
    }

    // Stable selection sort of `cands` by descending `scores[b]`.
    let mut used: Vec<bool> = Vec::new();
    let mut u: usize = 0;
    while u < cands.len() {
        used.push(false);
        u += 1;
    }
    let mut ordered: Vec<usize> = Vec::new();
    let mut r: usize = 0;
    while r < cands.len() {
        let mut best: Option<usize> = None;
        let mut j: usize = 0;
        while j < cands.len() {
            if !used[j] {
                match best {
                    None => best = Some(j),
                    Some(b) => {
                        if scores[cands[j]] > scores[cands[b]] {
                            best = Some(j);
                        }
                    }
                }
            }
            j += 1;
        }
        match best {
            None => break,
            Some(b) => {
                used[b] = true;
                ordered.push(cands[b]);
            }
        }
        r += 1;
    }

    // NMS selection: accept `b` when `|b - c| >= delta` for every existing core `c`.
    let mut cores: Vec<usize> = Vec::new();
    let mut oi: usize = 0;
    while oi < ordered.len() {
        let b = ordered[oi];
        let mut far_enough = true;
        let mut ci: usize = 0;
        while ci < cores.len() {
            let dist = abs_diff_usize(b, cores[ci]) as u64;
            if cfg.delta > 0 && dist < (cfg.delta as u64) {
                far_enough = false;
                break;
            }
            ci += 1;
        }
        if far_enough {
            cores.push(b);
            if (cores.len() as i64) >= cap {
                break;
            }
        }
        oi += 1;
    }
    cores
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(Debug))]
struct DqProp {
    priority: i64,
    ring: u8,
    bid: usize,
}

fn dq_prop_lt(a: DqProp, b: DqProp) -> bool {
    a.priority > b.priority
        || (a.priority == b.priority
            && (a.ring < b.ring || (a.ring == b.ring && a.bid < b.bid)))
}

fn dq_push_opt(props: &mut Vec<DqProp>, limit: usize, priority: i64, ring: u8, bid_i: i64) {
    if bid_i >= 0 && (bid_i as u64) < (limit as u64) {
        props.push(DqProp {
            priority,
            ring,
            bid: bid_i as usize,
        });
    }
}

fn dq_push_core_props(
    props: &mut Vec<DqProp>,
    scores: &[i64],
    cfg: DqCfg,
    limit: usize,
    c: usize,
) -> bool {
    let u = scores[c];
    let p0 = match mul_i64(u, cfg.lam_den) {
        None => return false,
        Some(v) => v,
    };
    let p1 = match mul_i64(u, cfg.l1_num) {
        None => return false,
        Some(v) => v,
    };
    let p1o = match mul_i64(u, cfg.l1o_num) {
        None => return false,
        Some(v) => v,
    };
    let p2 = match mul_i64(u, cfg.l2_num) {
        None => return false,
        Some(v) => v,
    };
    let p3 = match mul_i64(u, cfg.l3_num) {
        None => return false,
        Some(v) => v,
    };
    let c_i64 = if (c as u64) > (i64::MAX as u64) {
        return false;
    } else {
        c as i64
    };
    props.push(DqProp {
        priority: p0,
        ring: 0,
        bid: c,
    });
    let left_score = if c > 0 { scores[c - 1] } else { -1 };
    let right_score = if c + 1 < limit { scores[c + 1] } else { -1 };
    let c_minus_1 = match sub_i64(c_i64, 1) {
        None => return false,
        Some(v) => v,
    };
    let c_plus_1 = match add_i64(c_i64, 1) {
        None => return false,
        Some(v) => v,
    };
    if left_score <= right_score {
        dq_push_opt(props, limit, p1, 1, c_plus_1);
        dq_push_opt(props, limit, p1o, 1, c_minus_1);
    } else {
        dq_push_opt(props, limit, p1, 1, c_minus_1);
        dq_push_opt(props, limit, p1o, 1, c_plus_1);
    }
    let c_minus_2 = match sub_i64(c_i64, 2) {
        None => return false,
        Some(v) => v,
    };
    let c_plus_2 = match add_i64(c_i64, 2) {
        None => return false,
        Some(v) => v,
    };
    let c_minus_3 = match sub_i64(c_i64, 3) {
        None => return false,
        Some(v) => v,
    };
    let c_plus_3 = match add_i64(c_i64, 3) {
        None => return false,
        Some(v) => v,
    };
    dq_push_opt(props, limit, p2, 2, c_minus_2);
    dq_push_opt(props, limit, p2, 2, c_plus_2);
    dq_push_opt(props, limit, p3, 3, c_minus_3);
    dq_push_opt(props, limit, p3, 3, c_plus_3);
    true
}

/// `select_dispersed_quota_blocks` (`Lux.Exec.Select.dispersedQuota`, `WF-DQ-1`/`WF-DQ-2`).
/// Returns selected block ids sorted ascending, or `None` if `cfg.lam_den <= 0` or priority
/// multiplication overflows `i64`.
pub fn dispersed_quota(scores: &[i64], cfg: DqCfg) -> Option<Vec<usize>> {
    if cfg.lam_den <= 0 {
        return None;
    }
    let limit = dq_limit(scores.len(), cfg.recent_start);
    if limit == 0 || cfg.k <= 0 {
        return Some(Vec::new());
    }
    let cores = nms_cores(scores, cfg);
    let mut props: Vec<DqProp> = Vec::new();
    let mut ok = true;
    let mut ci: usize = 0;
    while ok && ci < cores.len() {
        if !dq_push_core_props(&mut props, scores, cfg, limit, cores[ci]) {
            ok = false;
        }
        ci += 1;
    }
    if !ok {
        return None;
    }

    // Stable selection sort of proposals by `dq_prop_lt`.
    let mut used: Vec<bool> = Vec::new();
    let mut u: usize = 0;
    while u < props.len() {
        used.push(false);
        u += 1;
    }
    let mut sel: Vec<usize> = Vec::new();
    let mut done = false;
    let mut round: usize = 0;
    while !done && round < props.len() && (sel.len() as i64) < cfg.k {
        let mut best: Option<usize> = None;
        let mut j: usize = 0;
        while j < props.len() {
            if !used[j] {
                match best {
                    None => best = Some(j),
                    Some(b) => {
                        if dq_prop_lt(props[j], props[b]) {
                            best = Some(j);
                        }
                    }
                }
            }
            j += 1;
        }
        match best {
            None => done = true,
            Some(b) => {
                used[b] = true;
                let bid = props[b].bid;
                if !contains_usize(&sel, bid) {
                    sel.push(bid);
                }
            }
        }
        round += 1;
    }

    // Insertion-sort selected bids ascending.
    let mut s_i: usize = 1;
    while s_i < sel.len() {
        let mut j = s_i;
        while j > 0 && sel[j] < sel[j - 1] {
            let tmp = sel[j - 1];
            sel[j - 1] = sel[j];
            sel[j] = tmp;
            j -= 1;
        }
        s_i += 1;
    }
    Some(sel)
}

/// `group_contiguous_block_spans` (`Lux.Exec.Select.groupSpans`): sorts unique block ids ascending
/// and merges gaps `<= max(0, bridge)` when total span stays `<= max(1, max_span)`.
pub fn group_contiguous_block_spans(
    bids: &[usize],
    bridge: i64,
    max_span: i64,
) -> Option<Vec<(usize, usize)>> {
    if bids.is_empty() {
        return Some(Vec::new());
    }
    // Copy, sort ascending, deduplicate.
    let mut sorted: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < bids.len() {
        sorted.push(bids[i]);
        let mut j = sorted.len() - 1;
        while j > 0 && sorted[j] < sorted[j - 1] {
            let tmp = sorted[j - 1];
            sorted[j - 1] = sorted[j];
            sorted[j] = tmp;
            j -= 1;
        }
        i += 1;
    }
    let mut uniq: Vec<usize> = Vec::new();
    let mut k: usize = 0;
    while k < sorted.len() {
        if uniq.is_empty() || uniq[uniq.len() - 1] != sorted[k] {
            uniq.push(sorted[k]);
        }
        k += 1;
    }

    let gap_lim = max_i64(0, bridge) as u64;
    let span_lim = max_i64(1, max_span) as u64;
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut cur_start = uniq[0];
    let mut cur_end = uniq[0];
    let mut idx: usize = 1;
    while idx < uniq.len() {
        let b = uniq[idx];
        // `b > cur_end`, so `b - cur_end - 1` cannot underflow.
        let gap = (b - cur_end - 1) as u64;
        let next_span = match add_u64((b - cur_start) as u64, 1) {
            None => return None,
            Some(v) => v,
        };
        if gap == 0 || (gap <= gap_lim && next_span <= span_lim) {
            cur_end = b;
        } else {
            let end_excl = match add_usize(cur_end, 1) {
                None => return None,
                Some(v) => v,
            };
            spans.push((cur_start, end_excl));
            cur_start = b;
            cur_end = b;
        }
        idx += 1;
    }
    let final_end = match add_usize(cur_end, 1) {
        None => return None,
        Some(v) => v,
    };
    spans.push((cur_start, final_end));
    Some(spans)
}

/// `compute_elastic_refresh_budget` (`Lux.Exec.Select.elasticBudget`, `LX-ER-BUDGET-1`) on
/// integer scores, with `tau = 12/100` (MCQ) or `1/4` (non-MCQ).
pub fn elastic_refresh_budget(
    fixes: Fixes,
    scores: &[i64],
    s_max: i64,
    n_cold: i64,
    recent_w: i64,
    block_c: i64,
    mcq: bool,
) -> Option<i64> {
    let raw0 = match sub_i64(s_max, n_cold) {
        None => return None,
        Some(v) => v,
    };
    let raw = match sub_i64(raw0, recent_w) {
        None => return None,
        Some(v) => v,
    };
    let s_free = if fixes.budget_floor {
        max_i64(0, raw)
    } else {
        max_i64(256, raw)
    };
    let m_up: i64 = if mcq { 2560 } else { 1408 };
    let tau_num: i64 = if mcq { 12 } else { 1 };
    let tau_den: i64 = if mcq { 100 } else { 4 };

    let mut top: Option<i64> = None;
    let mut i: usize = 0;
    while i < scores.len() {
        let x = scores[i];
        if x > 0 {
            match top {
                None => top = Some(x),
                Some(t) => {
                    if x > t {
                        top = Some(x);
                    }
                }
            }
        }
        i += 1;
    }
    match top {
        None => Some(min_i64(s_free, m_up)),
        Some(r1) => {
            let rhs = match mul_i64(tau_num, r1) {
                None => return None,
                Some(v) => v,
            };
            let mut n_above: i64 = 0;
            let mut ok = true;
            let mut j: usize = 0;
            while ok && j < scores.len() {
                let r = scores[j];
                if r > 0 {
                    match mul_i64(r, tau_den) {
                        None => ok = false,
                        Some(lhs) => {
                            if lhs >= rhs {
                                match add_i64(n_above, 1) {
                                    None => ok = false,
                                    Some(v) => n_above = v,
                                }
                            }
                        }
                    }
                }
                j += 1;
            }
            if !ok {
                return None;
            }
            let prod = match mul_i64(n_above, block_c) {
                None => return None,
                Some(v) => v,
            };
            Some(min_i64(s_free, min_i64(m_up, max_i64(512, prod))))
        }
    }
}

/// Byte-Engram prompt block windows `[max(sink, sink + b*cb - ov), min(total, sink + (b+1)*cb + ov))`
/// (`Lux.Exec.Select.engramBlocks`, `LX-RT-PREFILL-10`).
pub fn engram_block_windows(
    total: u64,
    sink: u64,
    block_size: u64,
    overlap: u64,
) -> Option<Vec<(u64, u64)>> {
    if block_size == 0 {
        return None;
    }
    let post = if total > sink { total - sink } else { 0 };
    let n_blocks = post / block_size;
    if n_blocks > (u32::MAX as u64) {
        return None;
    }
    let mut out: Vec<(u64, u64)> = Vec::new();
    let mut ok = true;
    let mut b: u64 = 0;
    while ok && b < n_blocks {
        match mul_u64(b, block_size) {
            None => ok = false,
            Some(off) => match add_u64(sink, off) {
                None => ok = false,
                Some(start_raw) => {
                    let lo_sub = if start_raw > overlap {
                        start_raw - overlap
                    } else {
                        0
                    };
                    let lo = max_u64(sink, lo_sub);
                    match add_u64(start_raw, block_size) {
                        None => ok = false,
                        Some(end_raw) => match add_u64(end_raw, overlap) {
                            None => ok = false,
                            Some(hi_add) => {
                                let hi = min_u64(total, hi_add);
                                out.push((lo, hi));
                            }
                        },
                    }
                }
            },
        }
        b += 1;
    }
    if ok {
        Some(out)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photon_semigroup_flush_parents_and_dual_slot() {
        // Chunking independence for PhotonSemigroup flush (C=16, S=64, W=128)
        let chunks = [10u64, 54, 100, 28, 15, 1, 32, 17];
        let total: u64 = chunks.iter().sum();
        let mut st = ps_flush_init();
        for &c in &chunks {
            st = ps_flush_append(16, 64, 128, st, c).unwrap();
        }
        let one_shot = ps_flush_append(16, 64, 128, ps_flush_init(), total).unwrap();
        assert_eq!(st, one_shot);
        assert_eq!(st.sink + st.tail + 16 * st.blocks, total);
        assert_eq!(st.blocks, (total - 64 - 128) / 16);
        assert!(st.tail < 128 + 16);

        // Overflow / zero guards
        assert_eq!(ps_flush_append(0, 64, 128, ps_flush_init(), 10), None);
        assert_eq!(
            ps_flush_append(
                16,
                64,
                128,
                PsFlushState {
                    total: u64::MAX,
                    sink: 64,
                    blocks: 0,
                    tail: 0
                },
                1
            ),
            None
        );

        // Parent count with remainder: ceil(n_c / G)
        assert_eq!(num_parents(0, 16), Some(0));
        assert_eq!(num_parents(5, 16), Some(5)); // n < G unchanged
        assert_eq!(num_parents(32, 16), Some(2));
        assert_eq!(num_parents(33, 16), Some(3)); // remainder parent!
        assert_eq!(num_parents(u64::MAX, 16), Some((u64::MAX / 16) + 1));
        assert_eq!(num_parents(33, 0), None);

        assert_eq!(ps_parent_count(31, 16), Some(0)); // < 2G -> no parents
        assert_eq!(ps_parent_count(32, 16), Some(2));
        assert_eq!(ps_parent_count(33, 16), Some(3));
        assert_eq!(ps_parent_count(33, 0), None);

        // parent_groups cover [0, n)
        let pg = parent_groups(33, 16).unwrap();
        assert_eq!(pg, vec![(0, 16), (16, 32), (32, 33)]);

        // V09-SG-12 dual_slot mass conservation: bg_mass + peak_mass == C for all C
        for dual in [false, true] {
            for c in 0..=64u64 {
                assert_eq!(
                    ps_bg_mass(dual, c) + ps_peak_mass(dual, c),
                    c,
                    "dual={dual} c={c}"
                );
                assert_eq!(
                    ps_slots_per_block(dual, c),
                    if dual && c >= 2 { 2 } else { 1 }
                );
            }
        }
        assert_eq!(ps_tile_blocks(16), Some(256));
        assert_eq!(ps_tile_blocks(128), Some(64));
        assert_eq!(ps_tile_blocks(0), None);

        // validate constructor guards
        assert_eq!(ps_validate(b"cumulant", false, true), Ok(BgMode::Cumulant));
        assert_eq!(ps_validate(b"none", true, true), Err(RouteErr::ValueError));
        assert_eq!(ps_validate(b"jensen", false, false), Err(RouteErr::ValueError));
        assert_eq!(ps_validate(b"bogus", false, true), Err(RouteErr::ValueError));
    }

    #[test]
    fn v09_sg_and_ub_routing_counterexamples_and_zero_double_counting() {
        // V09-SG-8 counterexample: 33 blocks, G=16, beam=1, hier_min=0, block 32 dominates, top_k=2
        let mut ps_scores = vec![0i64; 3];
        ps_scores[2] = 1;
        let mut ls_scores = vec![0i64; 33];
        ls_scores[32] = 1;
        let cfg_bad = PsCfg {
            beam: 1,
            hier_min: 0,
            ..ps_cfg_default()
        };
        assert_eq!(
            ps_route(fixes_python(), cfg_bad, false, 33, 2, &ps_scores, &ls_scores),
            Ok(vec![32, 32])
        );
        assert_eq!(
            ps_route(fixes_fixed(), cfg_bad, false, 33, 2, &ps_scores, &ls_scores),
            Err(RouteErr::ParentBeam)
        );
        // V09-SG-7 with beam=2 -> [32, 0] (distinct, in bounds)
        let cfg_ok = PsCfg {
            beam: 2,
            hier_min: 0,
            ..ps_cfg_default()
        };
        assert_eq!(
            ps_route(fixes_fixed(), cfg_ok, false, 33, 2, &ps_scores, &ls_scores),
            Ok(vec![32, 0])
        );

        // V09-UB-8 counterexample: 4097 pages, G=16, top_parents=1, page 4096 dominates, top_k=2
        let mut ub_ps = vec![0i64; 257];
        ub_ps[256] = 1;
        let mut ub_ls = vec![0i64; 4097];
        ub_ls[4096] = 1;
        assert_eq!(
            ub_route(fixes_python(), 16, 1, 4097, 2, &ub_ps, &ub_ls),
            Ok(vec![4096, 4096])
        );
        assert_eq!(
            ub_route(fixes_fixed(), 16, 1, 4097, 2, &ub_ps, &ub_ls),
            Err(RouteErr::ParentBeam)
        );
        assert_eq!(
            ub_route(fixes_fixed(), 16, 2, 4097, 2, &ub_ps, &ub_ls),
            Ok(vec![4096, 0])
        );

        // Dispatch & V09-SG-10 zero double counting
        let shape = AttnShape {
            hq: 8,
            hkv: 2,
            q_len: 1,
            bsz: 1,
            rel_bias: false,
        };
        let br = ps_dispatch(
            fixes_fixed(),
            cfg_ok,
            33,
            shape,
            Some(2),
            &ps_scores,
            &ls_scores,
        )
        .unwrap()
        .unwrap();
        assert_eq!(br, PsBranch::Sparse(vec![32, 0]));
        let contribs = ps_contributions(&br, BgMode::Cumulant, 33);
        assert_eq!(contribs.len(), 33);
        for b in 0..33 {
            let cnt = contribs.iter().filter(|&&(leaf, _)| leaf == b).count();
            assert_eq!(cnt, 1, "leaf {b} must appear exactly once");
        }

        // UpperBound dispatch
        let ub_br = ub_dispatch(
            fixes_fixed(),
            16,
            4,
            shape,
            Some(2),
            None,
            &[0],
            &[0, 0, 0, 0],
        )
        .unwrap()
        .unwrap();
        assert_eq!(ub_br, UbPages::Sparse(vec![0, 1]));

        // V09-UB-10 / V09-SG-11 causal_python_leak counterexample
        let non_mono = [Seg {
            kind: SegKind::Tile,
            pos: vec![5, 0],
        }];
        assert_eq!(
            causal_mask(fixes_python(), true, &[1, 2], &non_mono),
            Ok(vec![vec![true, true], vec![true, true]])
        );
        assert_eq!(
            causal_mask(fixes_fixed(), true, &[1, 2], &non_mono),
            Err(RouteErr::NonMonotonic)
        );
        // V09-SG-11 nonvacuous vector
        let segs_ok = [
            Seg {
                kind: SegKind::Tok,
                pos: vec![0],
            },
            Seg {
                kind: SegKind::Summ,
                pos: vec![1, 2],
            },
            Seg {
                kind: SegKind::Tok,
                pos: vec![3],
            },
        ];
        assert_eq!(
            causal_mask(fixes_fixed(), true, &[1, 2], &segs_ok),
            Ok(vec![
                vec![true, false, false, false],
                vec![true, true, true, false]
            ])
        );
    }

    #[test]
    fn mtp_bounds_rollback_and_zero_commit_counterexample() {
        let s0 = mtp_reset(4);
        assert!(mtp_check_inv(&s0));
        let s1 = mtp_ingest(&s0, 2).unwrap();
        assert!(mtp_check_inv(&s1));
        assert_eq!(s1.kv_len, 2);

        // Non-committed propose restores exact state (rollback)
        let s_rb = mtp_propose(fixes_fixed(), &s1, 2, false).unwrap();
        assert_eq!(s_rb, s1);
        assert!(mtp_check_inv(&s_rb));

        // Committed propose advances kv_len by 1 and preserves Inv
        let s2 = mtp_propose(fixes_fixed(), &s1, 2, true).unwrap();
        assert_eq!(s2.kv_len, 3);
        assert!(mtp_check_inv(&s2));

        // Fill to capacity
        let s_full = mtp_ingest(&s2, 1).unwrap();
        assert_eq!(s_full.kv_len, 4);
        assert!(mtp_check_inv(&s_full));
        assert_eq!(mtp_ingest(&s_full, 1), Err(MtpErr::ValueError));

        // V09-MTP-2 counterexample: k=0, commit_step0=true
        let s_py = mtp_propose(fixes_python(), &s_full, 0, true).unwrap();
        assert_eq!(s_py.kv_len, 5); // exceeds cap=4!
        assert!(!mtp_check_inv(&s_py));
        assert_eq!(
            mtp_propose(fixes_fixed(), &s_full, 0, true),
            Err(MtpErr::ZeroK)
        );

        // V09-MTP-4 visibility
        assert_eq!(mtp_ingest_visible(&s0, 3, 1, 0), Some(true));
        assert_eq!(mtp_ingest_visible(&s0, 3, 1, 1), Some(true));
        assert_eq!(mtp_ingest_visible(&s0, 3, 1, 2), Some(false));
        assert_eq!(mtp_step_visible(&s1, 1, 3), Some(true));
    }

    #[test]
    fn spec_decode_accept_and_prompt_lookup() {
        assert_eq!(argmax_first(&[3, 7, 7, -1]), 1);
        assert_eq!(argmax_first(&[]), 0);
        assert_eq!(argmax_first(&[-5]), 0);

        // verify_vectors
        assert_eq!(
            verify_greedy(&[5, 6, 7], &[5, 6, 7, 8]),
            Some((vec![5, 6, 7, 8], 3))
        );
        assert_eq!(
            verify_greedy(&[5, 6, 7], &[5, 9, 7, 8]),
            Some((vec![5, 9], 1))
        );
        assert_eq!(verify_greedy(&[], &[4]), Some((vec![4], 0)));
        assert_eq!(verify_greedy(&[5], &[5]), None);

        // accept_eos_divergence
        assert_eq!(
            accept_greedy(fixes_python(), Some(6), &[5, 6, 7], &[5, 6, 7, 8]),
            Some((vec![5, 6, 7, 8], 3))
        );
        assert_eq!(
            accept_greedy(fixes_fixed(), Some(6), &[5, 6, 7], &[5, 6, 7, 8]),
            Some((vec![5, 6], 1))
        );

        // pld_vectors
        let cfg = pld_config_from_args(5, 1, 4).unwrap();
        let corpus = [1u32, 2, 3, 1, 2, 4, 2];
        assert_eq!(
            prompt_lookup_propose(cfg, &corpus, &[1, 2], None),
            (vec![4, 2], 2)
        );
        assert_eq!(
            prompt_lookup_propose(cfg, &corpus, &[9, 2], None),
            (vec![4, 2], 1)
        );
        assert_eq!(
            prompt_lookup_propose(cfg, &[7, 8], &[8], None),
            (vec![], 0)
        );
        assert_eq!(prompt_lookup_propose(cfg, &corpus, &[], None), (vec![], 0));
    }

    #[test]
    fn gqa_fold_unfold_bijection_and_verify_visible() {
        for hkv in 1..=4u64 {
            for g in 1..=4u64 {
                for l in 1..=5u64 {
                    for h in 0..(hkv * g) {
                        for i in 0..l {
                            let (kv, r) = gqa_fold(g, l, h, i).unwrap();
                            assert!(kv < hkv && r < g * l);
                            assert_eq!(kv, h / g);
                            assert_eq!(kv * (g * l) + r, h * l + i);
                            assert_eq!(gqa_unfold(g, l, kv, r), Some((h, i)));
                        }
                    }
                    for kv in 0..hkv {
                        for r in 0..(g * l) {
                            let (h, i) = gqa_unfold(g, l, kv, r).unwrap();
                            assert!(h < hkv * g && i < l);
                            assert_eq!(h * l + i, kv * (g * l) + r);
                            assert_eq!(gqa_fold(g, l, h, i), Some((kv, r)));
                        }
                    }
                }
            }
        }
        assert_eq!(gqa_fold(0, 4, 1, 0), None);
        assert_eq!(gqa_unfold(4, 0, 1, 0), None);
        assert_eq!(gqa_fold(4, u64::MAX, 3, 1), None);
        assert_eq!(gqa_unfold(u64::MAX, 2, 2, 0), None);

        // V09-GQA-2 visibility
        let bias = [true, true, false, true, true];
        let slots = [1u64, 3, 4];
        assert_eq!(gqa_verify_visible(&bias, &slots, 3, 0, 1), Some(true));
        assert_eq!(gqa_verify_visible(&bias, &slots, 3, 0, 3), Some(false)); // causal!
        assert_eq!(gqa_verify_visible(&bias, &slots, 3, 1, 2), Some(false)); // bias false
        assert_eq!(gqa_verify_visible(&bias, &slots, 1, 0, 4), Some(true)); // decode L=1
        assert_eq!(gqa_verify_visible(&bias, &slots, 1, 0, 2), Some(false));
    }

    #[test]
    fn select_dispersed_quota_greedy_spans_and_budget() {
        // Lean dispersedQuota_probe: [0, 5, 0, 0, 0, 0, 4, 0, 0, 0, 1], k = 4 -> [1, 2, 6, 10]
        let scores = [0i64, 5, 0, 0, 0, 0, 4, 0, 0, 0, 1];
        let cfg = dq_cfg_default(4);
        assert_eq!(dispersed_quota(&scores, cfg), Some(vec![1, 2, 6, 10]));
        // Cores are pairwise >= delta (4) apart
        let cores = nms_cores(&scores, cfg);
        assert_eq!(cores, vec![1, 6, 10]);
        for i in 0..cores.len() {
            for j in (i + 1)..cores.len() {
                assert!(abs_diff_usize(cores[i], cores[j]) >= 4);
            }
        }

        // Greedy water-filling with exact scaled tier costs [64, 16, 4, 1] and utils [20, 17, 10, 4]
        // Marginal ratios: r32 = 6/3 = 2, r21 = 7/12, r10 = 3/48 = 1/16 -> strictly diminishing!
        let costs = [64u64, 16, 4, 1];
        let utils = [20u64, 17, 10, 4];
        let alloc_min = greedy_water_filling(&[10, 5, 1], 3, costs, utils, true).unwrap();
        assert_eq!(alloc_min.tiers, vec![3, 3, 3]);
        assert_eq!(alloc_min.total_cost, 3);
        let alloc_max = greedy_water_filling(&[10, 5, 1], 192, costs, utils, true).unwrap();
        assert_eq!(alloc_max.tiers, vec![0, 0, 0]);
        assert_eq!(alloc_max.total_cost, 192);
        let alloc_mid = greedy_water_filling(&[10, 5, 1], 24, costs, utils, true).unwrap();
        assert!(alloc_mid.total_cost <= 24);
        assert!(alloc_mid.tiers[0] <= alloc_mid.tiers[1]);
        assert!(alloc_mid.tiers[1] <= alloc_mid.tiers[2]);
        // Reject non-diminishing ratios
        assert_eq!(
            greedy_water_filling(&[1], 10, [64, 16, 4, 1], [100, 10, 5, 4], true),
            None
        );

        // group_contiguous_block_spans
        assert_eq!(
            group_contiguous_block_spans(&[5, 1, 2, 0, 10], 1, 10),
            Some(vec![(0, 3), (5, 6), (10, 11)])
        );
        assert_eq!(
            group_contiguous_block_spans(&[0, 2, 4], 2, 10),
            Some(vec![(0, 5)])
        );

        // LX-ER-BUDGET-1 counterexample: s_max=100, n_cold=0, W=256
        assert_eq!(
            elastic_refresh_budget(fixes_python(), &[], 100, 0, 256, 32, false),
            Some(256)
        );
        assert_eq!(
            elastic_refresh_budget(fixes_fixed(), &[], 100, 0, 256, 32, false),
            Some(0)
        );

        // engram_block_windows
        assert_eq!(
            engram_block_windows(100, 4, 32, 0),
            Some(vec![(4, 36), (36, 68), (68, 100)])
        );
        assert_eq!(
            engram_block_windows(100, 4, 32, 4),
            Some(vec![(4, 40), (32, 72), (64, 100)])
        );
        assert_eq!(engram_block_windows(100, 4, 0, 0), None);
    }
}

//! Water-Filling VRAM Budget Allocator & Dispersed Quota Selection (`Lux.Spec.WaterFilling`,
//! `Lux.Exec.Select`, map D10).
//!
//! Includes:
//! - Continuous entropic softmax water-filling (`eps > 0`) with optional global prior KL damping
//!   and explicit **D10 infeasibility error** when `total_cost > budget_vram` at the upper bracket.
//! - Heuristic discrete greedy water-filling (`eps == 0`) with explicit **D10 marginal-cost
//!   monotonicity check** (`Δc_32 <= Δc_21 <= Δc_10`) guaranteeing feasibility (`WF-GREEDY-3`).
//! - Dispersed Quota greedy NMS + Ring-0/1/2/3 selection (`select_dispersed_quota_blocks`).

use std::cmp::Ordering;
use std::collections::BTreeSet;

use crate::dual_slot::first_argmax_f64;
use crate::MathError;

/// Default tier costs `(1, 1/4, 1/16, 1/64)` (`core/water_filling.py:71`).
pub const DEFAULT_TIER_COSTS: [f64; 4] = [1.0, 0.25, 1.0 / 16.0, 1.0 / 64.0];

/// Default tier utilities `(1.0, 0.85, 0.50, 0.20)` (`core/water_filling.py:72`).
pub const DEFAULT_TIER_UTILITIES: [f64; 4] = [1.0, 0.85, 0.50, 0.20];

/// Allocation result across all entries under VRAM budget `budget_vram`.
#[derive(Clone, Debug, PartialEq)]
pub struct WaterFillingAllocation {
    /// Assigned tier per entry in `{0, 1, 2, 3}` (`0 = Raw`, `1 = 1/4`, `2 = 1/16`, `3 = 1/64`).
    pub tiers: Vec<u8>,
    /// Soft probabilities (or one-hot for greedy `eps == 0`), length `n`.
    pub probs: Vec<[f64; 4]>,
    /// Optimal KKT dual water level `lambda* >= 0` (`f64::INFINITY` at minimum-cost floor).
    pub dual_lambda: f64,
    /// Actual Tier-0 equivalent cost.
    pub total_cost: f64,
    /// Total weighted utility.
    pub total_utility: f64,
}

/// Validates strictly decreasing costs/utilities and strictly diminishing marginal utility/cost
/// ratios `(r_32, r_21, r_10)` (`core/water_filling.py:29-48`, `WF-DEF-1`).
pub fn tier_marginal_ratios(costs: [f64; 4], utilities: [f64; 4]) -> Result<[f64; 3], MathError> {
    let [c0, c1, c2, c3] = costs;
    let [g0, g1, g2, g3] = utilities;
    if !(c0.is_finite()
        && c1.is_finite()
        && c2.is_finite()
        && c3.is_finite()
        && c0 > c1
        && c1 > c2
        && c2 > c3
        && c3 > 0.0)
    {
        return Err(MathError::InvalidParameter(
            "costs must strictly decrease c0 > c1 > c2 > c3 > 0",
        ));
    }
    if !(g0.is_finite()
        && g1.is_finite()
        && g2.is_finite()
        && g3.is_finite()
        && g0 > g1
        && g1 > g2
        && g2 > g3
        && g3 >= 0.0)
    {
        return Err(MathError::InvalidParameter(
            "utilities must strictly decrease g0 > g1 > g2 > g3 >= 0",
        ));
    }
    let r_32 = (g2 - g3) / (c2 - c3);
    let r_21 = (g1 - g2) / (c1 - c2);
    let r_10 = (g0 - g1) / (c0 - c1);
    if !(r_32 > r_21 && r_21 > r_10 && r_10 > 0.0) {
        return Err(MathError::InvalidParameter(
            "utilities/costs must satisfy diminishing marginal returns r_32 > r_21 > r_10 > 0",
        ));
    }
    Ok([r_32, r_21, r_10])
}

/// Enforces map **D10** (`WF-GREEDY-3`) marginal cost monotonicity:
/// `(c2 - c3) <= (c1 - c2) <= (c0 - c1)`.
///
/// Without this condition, greedy upgrade skipping can exceed the remaining budget on a later
/// step when a tier jump overwrites a non-adjacent tier.
pub fn check_delta_cost_monotonicity(costs: [f64; 4]) -> Result<(), MathError> {
    let dc_32 = costs[2] - costs[3];
    let dc_21 = costs[1] - costs[2];
    let dc_10 = costs[0] - costs[1];
    if dc_32 <= dc_21 + 1e-15 && dc_21 <= dc_10 + 1e-15 {
        Ok(())
    } else {
        Err(MathError::NonMonotoneDeltaCost)
    }
}

fn soft_probs_for_lambda(
    flat_scores: &[f64],
    costs: [f64; 4],
    utilities: [f64; 4],
    lam: f64,
    eps: f64,
    psi: Option<[f64; 4]>,
) -> Vec<[f64; 4]> {
    let mut probs = Vec::with_capacity(flat_scores.len());
    for &s in flat_scores {
        let mut logits = [0.0f64; 4];
        let mut max_l = f64::NEG_INFINITY;
        for r in 0..4 {
            let mut l = (s * utilities[r] - lam * costs[r]) / eps;
            if let Some(p) = psi {
                l += p[r] / eps;
            }
            logits[r] = l;
            if l > max_l {
                max_l = l;
            }
        }
        let mut e = [0.0f64; 4];
        let mut sum = 0.0f64;
        for r in 0..4 {
            e[r] = (logits[r] - max_l).exp();
            sum += e[r];
        }
        for val in &mut e {
            *val /= sum;
        }
        probs.push(e);
    }
    probs
}

/// Heuristic discrete greedy water-filling (`eps == 0`, `WF-GREEDY-1`, map D10).
///
/// Checks `tier_marginal_ratios` AND `check_delta_cost_monotonicity` (D10), and returns
/// `Err(MathError::InfeasibleBudget)` if `budget_vram < n * c_3 - 1e-12` when `n > 0`.
pub fn solve_water_filling_greedy(
    scores: &[f64],
    budget_vram: f64,
    costs: [f64; 4],
    utilities: [f64; 4],
    beta_prior: f64,
) -> Result<WaterFillingAllocation, MathError> {
    let [r_32, r_21, r_10] = tier_marginal_ratios(costs, utilities)?;
    check_delta_cost_monotonicity(costs)?;
    if !budget_vram.is_finite() || scores.iter().any(|s| s.is_nan()) {
        return Err(MathError::InvalidParameter("budget and scores must be non-NaN"));
    }

    let flat: Vec<f64> = scores.iter().map(|&s| s.max(0.0)).collect();
    let n = flat.len();
    if n == 0 {
        return Ok(WaterFillingAllocation {
            tiers: Vec::new(),
            probs: Vec::new(),
            dual_lambda: 0.0,
            total_cost: 0.0,
            total_utility: 0.0,
        });
    }

    let min_possible_cost = (n as f64) * costs[3];
    let max_possible_cost = (n as f64) * costs[0];
    if budget_vram + 1e-12 < min_possible_cost {
        return Err(MathError::InfeasibleBudget {
            total_cost: min_possible_cost,
            budget: budget_vram,
        });
    }

    if budget_vram <= min_possible_cost + 1e-12 {
        let tiers = vec![3u8; n];
        let probs = vec![[0.0, 0.0, 0.0, 1.0]; n];
        let total_utility = flat.iter().copied().sum::<f64>() * utilities[3];
        return Ok(WaterFillingAllocation {
            tiers,
            probs,
            dual_lambda: f64::INFINITY,
            total_cost: min_possible_cost,
            total_utility,
        });
    }

    if budget_vram >= max_possible_cost - 1e-12 && beta_prior == 0.0 {
        let tiers = vec![0u8; n];
        let probs = vec![[1.0, 0.0, 0.0, 0.0]; n];
        let total_utility = flat.iter().copied().sum::<f64>() * utilities[0];
        return Ok(WaterFillingAllocation {
            tiers,
            probs,
            dual_lambda: 0.0,
            total_cost: max_possible_cost,
            total_utility,
        });
    }

    // Build all 3*n marginal upgrades in concatenation order: (3->2), (2->1), (1->0).
    let rs = [r_32, r_21, r_10];
    let dcs = [costs[2] - costs[3], costs[1] - costs[2], costs[0] - costs[1]];
    let new_tiers = [2u8, 1u8, 0u8];

    let mut order: Vec<usize> = (0..3 * n).collect();
    // Stable sort by descending ratio; ties preserve concatenation order (WF-GREEDY-1).
    order.sort_by(|&a, &b| {
        let ra = flat[a % n] * rs[a / n];
        let rb = flat[b % n] * rs[b / n];
        rb.total_cmp(&ra)
    });

    let mut tiers = vec![3u8; n];
    let mut rem_budget = budget_vram - min_possible_cost;
    let mut lam_star = 0.0f64;

    for pos in order {
        let stage = pos / n;
        let item = pos % n;
        let dc = dcs[stage];
        let ratio = flat[item] * rs[stage];
        if dc <= rem_budget + 1e-12 {
            tiers[item] = new_tiers[stage];
            rem_budget -= dc;
            lam_star = ratio;
        } else if lam_star == 0.0 {
            lam_star = ratio;
        }
    }

    let mut probs = vec![[0.0f64; 4]; n];
    let mut total_cost = 0.0f64;
    let mut total_utility = 0.0f64;
    for i in 0..n {
        let t = tiers[i] as usize;
        probs[i][t] = 1.0;
        total_cost += costs[t];
        total_utility += flat[i] * utilities[t];
    }

    Ok(WaterFillingAllocation {
        tiers,
        probs,
        dual_lambda: lam_star,
        total_cost,
        total_utility,
    })
}

/// Continuous entropic softmax water-filling (`eps > 0`, `WF-SOFT-1`, map D10).
///
/// Per map **D10** (`WF-SOFT-2`), if the soft allocation at the upper bracket still violates
/// `total_cost > budget_vram + 1e-12`, returns `Err(MathError::InfeasibleBudget)` rather than
/// silently returning an over-budget solution.
#[allow(clippy::too_many_arguments)]
pub fn solve_water_filling_continuous(
    scores: &[f64],
    budget_vram: f64,
    costs: [f64; 4],
    utilities: [f64; 4],
    eps: f64,
    global_prior: Option<[f64; 4]>,
    beta_prior: f64,
    bisect_iters: usize,
) -> Result<WaterFillingAllocation, MathError> {
    let [r_32, _, _] = tier_marginal_ratios(costs, utilities)?;
    if !(eps.is_finite() && eps > 0.0) {
        return Err(MathError::InvalidParameter("eps must be positive and finite"));
    }
    if !budget_vram.is_finite() || scores.iter().any(|s| s.is_nan()) {
        return Err(MathError::InvalidParameter("budget and scores must be non-NaN"));
    }

    let flat: Vec<f64> = scores.iter().map(|&s| s.max(0.0)).collect();
    let n = flat.len();
    if n == 0 {
        return Ok(WaterFillingAllocation {
            tiers: Vec::new(),
            probs: Vec::new(),
            dual_lambda: 0.0,
            total_cost: 0.0,
            total_utility: 0.0,
        });
    }

    let min_possible_cost = (n as f64) * costs[3];
    let max_possible_cost = (n as f64) * costs[0];
    if budget_vram + 1e-12 < min_possible_cost {
        return Err(MathError::InfeasibleBudget {
            total_cost: min_possible_cost,
            budget: budget_vram,
        });
    }
    if budget_vram <= min_possible_cost + 1e-12 {
        let tiers = vec![3u8; n];
        let probs = vec![[0.0, 0.0, 0.0, 1.0]; n];
        let total_utility = flat.iter().copied().sum::<f64>() * utilities[3];
        return Ok(WaterFillingAllocation {
            tiers,
            probs,
            dual_lambda: f64::INFINITY,
            total_cost: min_possible_cost,
            total_utility,
        });
    }
    if budget_vram >= max_possible_cost - 1e-12 && beta_prior == 0.0 {
        let tiers = vec![0u8; n];
        let probs = vec![[1.0, 0.0, 0.0, 0.0]; n];
        let total_utility = flat.iter().copied().sum::<f64>() * utilities[0];
        return Ok(WaterFillingAllocation {
            tiers,
            probs,
            dual_lambda: 0.0,
            total_cost: max_possible_cost,
            total_utility,
        });
    }

    let raw_prior = global_prior.unwrap_or([0.05, 0.15, 0.40, 0.40]);
    let prior_sum: f64 = raw_prior.iter().copied().sum();
    if !(prior_sum.is_finite() && prior_sum > 0.0) {
        return Err(MathError::InvalidParameter("global_prior sum must be positive"));
    }
    let mut pi_p = [0.0f64; 4];
    for r in 0..4 {
        pi_p[r] = raw_prior[r] / prior_sum;
    }

    let mut psi = [0.0f64; 4];
    let use_prior = beta_prior > 0.0 && global_prior.is_some();
    let outer_steps = if use_prior { 8 } else { 1 };
    let max_score = flat.iter().copied().fold(0.0f64, f64::max);
    let max_lam = max_score * r_32 * 2.0 + 10.0 * eps + 1.0;

    let mut lam = 0.0f64;
    let mut probs_flat = Vec::new();
    for _ in 0..outer_steps {
        let mut lo = 0.0f64;
        let mut hi = max_lam;
        for _ in 0..bisect_iters {
            let mid = 0.5 * (lo + hi);
            let p = soft_probs_for_lambda(&flat, costs, utilities, mid, eps, Some(psi));
            let cost: f64 = p
                .iter()
                .map(|row| row.iter().zip(costs.iter()).map(|(pr, c)| pr * c).sum::<f64>())
                .sum();
            if cost > budget_vram {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lam = hi;
        probs_flat = soft_probs_for_lambda(&flat, costs, utilities, lam, eps, Some(psi));
        if use_prior {
            let mut p_bar = [0.0f64; 4];
            for row in &probs_flat {
                for r in 0..4 {
                    p_bar[r] += row[r];
                }
            }
            for r in 0..4 {
                let pb = (p_bar[r] / (n as f64)).clamp(1e-9, 1.0);
                let target_psi = -(beta_prior / (n as f64)) * (pb / pi_p[r]).ln();
                psi[r] = 0.5 * psi[r] + 0.5 * target_psi;
            }
        }
    }

    let mut total_cost = 0.0f64;
    let mut total_utility = 0.0f64;
    let mut tiers = Vec::with_capacity(n);
    for (i, row) in probs_flat.iter().enumerate() {
        let c_row: f64 = row.iter().zip(costs.iter()).map(|(pr, c)| pr * c).sum();
        let u_row: f64 = row.iter().zip(utilities.iter()).map(|(pr, g)| pr * g).sum();
        total_cost += c_row;
        total_utility += flat[i] * u_row;
        let t = first_argmax_f64(row).unwrap_or(3) as u8;
        tiers.push(t);
    }

    // D10 infeasibility check (WF-SOFT-2): never silently return an over-budget soft allocation.
    if total_cost > budget_vram + 1e-12 {
        return Err(MathError::InfeasibleBudget {
            total_cost,
            budget: budget_vram,
        });
    }

    Ok(WaterFillingAllocation {
        tiers,
        probs: probs_flat,
        dual_lambda: lam,
        total_cost,
        total_utility,
    })
}

/// Unified water-filling entry point dispatching `eps == 0.0` (greedy) vs `eps > 0.0` (continuous).
#[allow(clippy::too_many_arguments)]
pub fn solve_water_filling(
    scores: &[f64],
    budget_vram: f64,
    costs: [f64; 4],
    utilities: [f64; 4],
    eps: f64,
    global_prior: Option<[f64; 4]>,
    beta_prior: f64,
    bisect_iters: usize,
) -> Result<WaterFillingAllocation, MathError> {
    if eps == 0.0 {
        solve_water_filling_greedy(scores, budget_vram, costs, utilities, beta_prior)
    } else if eps > 0.0 {
        solve_water_filling_continuous(
            scores,
            budget_vram,
            costs,
            utilities,
            eps,
            global_prior,
            beta_prior,
            bisect_iters,
        )
    } else {
        Err(MathError::InvalidParameter("eps must be >= 0"))
    }
}

/// Configuration for `select_dispersed_quota_blocks` (`core/water_filling.py:224-236`).
#[derive(Clone, Debug, PartialEq)]
pub struct DispersedQuotaConfig {
    pub k_raw: usize,
    pub recent_start: Option<usize>,
    pub delta_sep: usize,
    pub lambda_1: f64,
    pub lambda_1_opp: f64,
    pub lambda_2: f64,
    pub lambda_3: f64,
    pub min_score: f64,
    pub max_cores: Option<usize>,
}

impl DispersedQuotaConfig {
    pub fn new(k_raw: usize) -> Self {
        Self {
            k_raw,
            recent_start: None,
            delta_sep: 4,
            lambda_1: 0.20,
            lambda_1_opp: 0.08,
            lambda_2: 0.05,
            lambda_3: 0.025,
            min_score: 1e-6,
            max_cores: None,
        }
    }
}

/// Greedy NMS + Ring-0/1/2/3 dispersed quota block selection (`core/water_filling.py:224-318`,
/// `Lux.Exec.Select.dispersedQuota`).
///
/// Returns selected block IDs sorted ascending (at most `cfg.k_raw`).
pub fn select_dispersed_quota_blocks(scores: &[f64], cfg: &DispersedQuotaConfig) -> Vec<usize> {
    let limit = match cfg.recent_start {
        None => scores.len(),
        Some(rs) => scores.len().min(rs),
    };
    if limit == 0 || cfg.k_raw == 0 {
        return Vec::new();
    }

    let mut cand: Vec<usize> = (0..limit)
        .filter(|&i| scores[i] > cfg.min_score)
        .collect();
    if cand.is_empty() {
        return Vec::new();
    }

    // Stable sort candidates by descending score (equal scores preserve ascending index).
    cand.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));

    let core_cap = match cfg.max_cores {
        Some(m) => m,
        None => {
            if cfg.k_raw >= 12 {
                (cfg.k_raw / 3).clamp(4, 8)
            } else {
                (cfg.k_raw / 2).max(4)
            }
        }
    };

    let mut cores: Vec<usize> = Vec::new();
    if core_cap > 0 {
        for b in cand {
            if cores.iter().all(|&c| b.abs_diff(c) >= cfg.delta_sep) {
                cores.push(b);
                if cores.len() >= core_cap {
                    break;
                }
            }
        }
    }

    // Emit proposals: (priority, ring, bid)
    let mut proposals: Vec<(f64, u8, usize)> = Vec::new();
    let limit_i = limit as isize;
    for core in cores {
        let u_m = scores[core];
        proposals.push((u_m, 0, core));

        let c_i = core as isize;
        let left1 = c_i - 1;
        let right1 = c_i + 1;
        let s_l1 = if left1 >= 0 && left1 < limit_i {
            scores[left1 as usize]
        } else {
            -1.0
        };
        let s_r1 = if right1 >= 0 && right1 < limit_i {
            scores[right1 as usize]
        } else {
            -1.0
        };

        if s_r1 >= s_l1 {
            if right1 >= 0 && right1 < limit_i {
                proposals.push((cfg.lambda_1 * u_m, 1, right1 as usize));
            }
            if left1 >= 0 && left1 < limit_i {
                proposals.push((cfg.lambda_1_opp * u_m, 1, left1 as usize));
            }
        } else {
            if left1 >= 0 && left1 < limit_i {
                proposals.push((cfg.lambda_1 * u_m, 1, left1 as usize));
            }
            if right1 >= 0 && right1 < limit_i {
                proposals.push((cfg.lambda_1_opp * u_m, 1, right1 as usize));
            }
        }

        for b2 in [c_i - 2, c_i + 2] {
            if b2 >= 0 && b2 < limit_i {
                proposals.push((cfg.lambda_2 * u_m, 2, b2 as usize));
            }
        }
        for b3 in [c_i - 3, c_i + 3] {
            if b3 >= 0 && b3 < limit_i {
                proposals.push((cfg.lambda_3 * u_m, 3, b3 as usize));
            }
        }
    }

    // Sort by (-priority, ring, bid).
    proposals.sort_by(|a, b| {
        match b.0.total_cmp(&a.0) {
            Ordering::Equal => match a.1.cmp(&b.1) {
                Ordering::Equal => a.2.cmp(&b.2),
                ord => ord,
            },
            ord => ord,
        }
    });

    let mut selected: Vec<usize> = Vec::new();
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    for (_, _, bid) in proposals {
        if selected.len() >= cfg.k_raw {
            break;
        }
        if seen.insert(bid) {
            selected.push(bid);
        }
    }
    selected.sort_unstable();
    selected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_tier_table_ratios_and_d10_monotonicity() {
        let ratios = tier_marginal_ratios(DEFAULT_TIER_COSTS, DEFAULT_TIER_UTILITIES).unwrap();
        assert!((ratios[0] - 32.0 / 5.0).abs() < 1e-12);
        assert!((ratios[1] - 28.0 / 15.0).abs() < 1e-12);
        assert!((ratios[2] - 1.0 / 5.0).abs() < 1e-12);
        assert!(check_delta_cost_monotonicity(DEFAULT_TIER_COSTS).is_ok());

        // WF-GREEDY-3 counterexample costs=(1.0, 0.5, 0.45, 0.1) has dc_32=0.35 > dc_21=0.05!
        let bad_costs = [1.0, 0.5, 0.45, 0.1];
        let bad_utils = [1.0, 0.99, 0.985, 0.0];
        assert!(tier_marginal_ratios(bad_costs, bad_utils).is_ok());
        assert_eq!(
            solve_water_filling_greedy(&[1.0], 0.2, bad_costs, bad_utils, 0.0),
            Err(MathError::NonMonotoneDeltaCost)
        );
    }

    #[test]
    fn continuous_water_filling_d10_infeasibility_error() {
        // WF-SOFT-2 audit counterexample: n=4 (min_cost=4/64=0.0625), eps=0.05, B=0.062501
        // -> soft cost at lam_max is ~0.0626138 > B, so D10 returns InfeasibleBudget!
        let err = solve_water_filling_continuous(
            &[1.0, 1.0, 1.0, 1.0],
            0.062501,
            DEFAULT_TIER_COSTS,
            DEFAULT_TIER_UTILITIES,
            0.05,
            None,
            0.0,
            40,
        );
        assert!(matches!(err, Err(MathError::InfeasibleBudget { .. })));

        // Feasible budget succeeds and obeys total_cost <= budget
        let ok = solve_water_filling_continuous(
            &[1.0, 0.5, 0.2, 0.1],
            1.5,
            DEFAULT_TIER_COSTS,
            DEFAULT_TIER_UTILITIES,
            0.05,
            None,
            0.0,
            40,
        )
        .unwrap();
        assert!(ok.total_cost <= 1.5 + 1e-12);
        assert_eq!(ok.tiers.len(), 4);
    }

    #[test]
    fn greedy_water_filling_respects_budget_and_ties() {
        let alloc = solve_water_filling_greedy(
            &[1.0, 0.5, 0.2, 0.1],
            0.8,
            DEFAULT_TIER_COSTS,
            DEFAULT_TIER_UTILITIES,
            0.0,
        )
        .unwrap();
        assert!(alloc.total_cost <= 0.8 + 1e-12);
        assert!(alloc.tiers[0] <= alloc.tiers[1]);
    }

    #[test]
    fn dispersed_quota_nms_separation_and_flanking() {
        let mut scores = vec![0.01f64; 32];
        scores[5] = 10.0;
        scores[6] = 8.0; // within delta_sep=4 of 5 -> suppressed as core, becomes Ring-1 flank!
        scores[20] = 9.0;
        scores[21] = 2.0;

        let cfg = DispersedQuotaConfig::new(6);
        let sel = select_dispersed_quota_blocks(&scores, &cfg);
        assert_eq!(sel.len(), 6);
        assert!(sel.contains(&5));
        assert!(sel.contains(&20));
        assert!(sel.contains(&6)); // primary Ring-1 neighbor of core 5
        assert!(sel.windows(2).all(|w| w[0] < w[1])); // strictly ascending
    }
}

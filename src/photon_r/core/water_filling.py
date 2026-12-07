"""KKT Water-Filling Global Prior VRAM Budget Allocator (Section 2.5).

Solves the strictly convex continuous relaxation (and exact epsilon -> 0+ discrete water-filling):
    min_{p_{l,b} in Delta^3}  -sum_{l,b,r} p_{l,b}(r) * S(l,b) * g_r
                              + beta * KL(p_bar || pi_p)
                              + eps * sum_{l,b} KL(p_{l,b} || u)
    s.t.  sum_{l,b,r} p_{l,b}(r) * c_r <= B_VRAM

Automatically & continuously unifies Needle retrieval (sharp S -> Tier-0 focused) and
Global Summarization (flat S -> broad Tier-1 promotion) with zero ad-hoc entropy thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class WaterFillingAllocation:
    """Optimal tier assignment over all (layer, block) entries under VRAM budget B_VRAM."""

    tiers: np.ndarray  # (...,) int8 in {0, 1, 2, 3} (0=Raw, 1=1/4, 2=1/16, 3=1/64)
    probs: np.ndarray  # (..., 4) soft allocation probabilities (or one-hot when eps==0)
    dual_lambda: float  # Optimal KKT water level lambda* >= 0
    total_cost: float  # Actual Tier-0 equivalent cost <= budget_vram
    total_utility: float


def _tier_marginal_ratios(
    costs: tuple[float, float, float, float],
    utilities: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """Return marginal utility-per-cost ratios for upgrades 3->2, 2->1, 1->0."""
    c0, c1, c2, c3 = costs
    g0, g1, g2, g3 = utilities
    if not (c0 > c1 > c2 > c3 > 0.0):
        raise ValueError(f"costs must strictly decrease c0>c1>c2>c3>0, got {costs}")
    if not (g0 > g1 > g2 > g3 >= 0.0):
        raise ValueError(f"utilities must strictly decrease g0>g1>g2>g3>=0, got {utilities}")
    r_32 = (g2 - g3) / (c2 - c3)
    r_21 = (g1 - g2) / (c1 - c2)
    r_10 = (g0 - g1) / (c0 - c1)
    if not (r_32 > r_21 > r_10 > 0.0):
        raise ValueError(
            "Utilities/costs must satisfy diminishing marginal returns "
            f"(r_32 > r_21 > r_10), got {(r_32, r_21, r_10)}"
        )
    return r_32, r_21, r_10


def _soft_probs_for_lambda(
    flat_scores: np.ndarray,
    costs_arr: np.ndarray,
    util_arr: np.ndarray,
    lam: float,
    eps: float,
    psi: np.ndarray | None = None,
) -> np.ndarray:
    # logits shape: (N, 4)
    logits = (flat_scores[:, None] * util_arr[None, :] - lam * costs_arr[None, :]) / eps
    if psi is not None:
        logits = logits + psi[None, :] / eps
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits)
    return e / np.sum(e, axis=-1, keepdims=True)


def solve_water_filling(
    scores: np.ndarray,
    budget_vram: float,
    costs: tuple[float, float, float, float] = (1.0, 0.25, 1.0 / 16.0, 1.0 / 64.0),
    utilities: tuple[float, float, float, float] = (1.0, 0.85, 0.50, 0.20),
    eps: float = 0.0,
    global_prior: tuple[float, float, float, float] | None = None,
    beta_prior: float = 0.0,
    bisect_iters: int = 40,
) -> WaterFillingAllocation:
    """Solve KKT water-filling budget allocation across arbitrary (layer, block) score array.

    Args:
        scores: Non-negative relevance scores S(l, b) of any shape (e.g. (L, B)).
        budget_vram: Total HBM budget measured in Tier-0 equivalent block units.
        costs: (c0, c1, c2, c3) normalized HBM costs.
        utilities: (g0, g1, g2, g3) fidelity utilities with diminishing marginal returns.
        eps: Entropy smoothing temperature. eps == 0.0 uses exact discrete KKT water-filling.
        global_prior: Optional target distribution pi_p in Delta^3 (requires eps > 0, beta_prior > 0).
        beta_prior: KL(p_bar || pi_p) weight.
    """
    r_32, r_21, r_10 = _tier_marginal_ratios(costs, utilities)
    s_arr = np.maximum(np.asarray(scores, dtype=np.float64), 0.0)
    orig_shape = s_arr.shape
    flat = s_arr.reshape(-1)
    n = flat.size

    costs_arr = np.asarray(costs, dtype=np.float64)
    util_arr = np.asarray(utilities, dtype=np.float64)
    min_possible_cost = float(n) * costs_arr[3]
    max_possible_cost = float(n) * costs_arr[0]

    if n == 0:
        empty_t = np.zeros(orig_shape, dtype=np.int8)
        empty_p = np.zeros(orig_shape + (4,), dtype=np.float64)
        return WaterFillingAllocation(empty_t, empty_p, 0.0, 0.0, 0.0)

    if budget_vram <= min_possible_cost + 1e-12:
        tiers = np.full(orig_shape, 3, dtype=np.int8)
        probs = np.zeros(orig_shape + (4,), dtype=np.float64)
        probs[..., 3] = 1.0
        return WaterFillingAllocation(
            tiers=tiers,
            probs=probs,
            dual_lambda=float("inf"),
            total_cost=min_possible_cost,
            total_utility=float(np.sum(flat) * util_arr[3]),
        )

    if budget_vram >= max_possible_cost - 1e-12 and beta_prior == 0.0:
        tiers = np.zeros(orig_shape, dtype=np.int8)
        probs = np.zeros(orig_shape + (4,), dtype=np.float64)
        probs[..., 0] = 1.0
        return WaterFillingAllocation(
            tiers=tiers,
            probs=probs,
            dual_lambda=0.0,
            total_cost=max_possible_cost,
            total_utility=float(np.sum(flat) * util_arr[0]),
        )

    if eps > 0.0:
        # Smooth strictly convex dual (with optional Global Prior fixed-point damping)
        pi_p = (
            np.asarray(global_prior, dtype=np.float64)
            if global_prior is not None
            else np.array([0.05, 0.15, 0.40, 0.40], dtype=np.float64)
        )
        pi_p = pi_p / np.sum(pi_p)
        psi = np.zeros(4, dtype=np.float64)
        outer_steps = 8 if (beta_prior > 0.0 and global_prior is not None) else 1

        lam = 0.0
        probs_flat = np.zeros((n, 4), dtype=np.float64)
        max_lam = float(np.max(flat) * r_32) * 2.0 + 10.0 * eps + 1.0

        for _ in range(outer_steps):
            lo, hi = 0.0, max_lam
            for _ in range(bisect_iters):
                mid = 0.5 * (lo + hi)
                p = _soft_probs_for_lambda(flat, costs_arr, util_arr, mid, eps, psi=psi)
                cost = float(np.sum(p @ costs_arr))
                if cost > budget_vram:
                    lo = mid
                else:
                    hi = mid
            lam = hi
            probs_flat = _soft_probs_for_lambda(flat, costs_arr, util_arr, lam, eps, psi=psi)
            if beta_prior > 0.0 and global_prior is not None:
                p_bar = np.clip(np.mean(probs_flat, axis=0), 1e-9, 1.0)
                target_psi = -(beta_prior / float(n)) * np.log(p_bar / pi_p)
                psi = 0.5 * psi + 0.5 * target_psi

        tiers_flat = np.argmax(probs_flat, axis=-1).astype(np.int8)
        total_cost = float(np.sum(probs_flat @ costs_arr))
        total_util = float(np.sum(flat * (probs_flat @ util_arr)))
        return WaterFillingAllocation(
            tiers=tiers_flat.reshape(orig_shape),
            probs=probs_flat.reshape(orig_shape + (4,)),
            dual_lambda=float(lam),
            total_cost=total_cost,
            total_utility=total_util,
        )

    # Exact discrete KKT water-filling (eps == 0):
    # Each entry starts at Tier 3 and has 3 possible incremental upgrades (3->2, 2->1, 1->0)
    # with strictly decreasing marginal utility/cost ratios S * r_32 > S * r_21 > S * r_10.
    # Sorting all 3*n marginal upgrades by ratio gives the exact greedy KKT water-filling solution!
    # Also find exact dual water level lambda* via the cutoff ratio.
    tiers_flat = np.full(n, 3, dtype=np.int8)
    rem_budget = budget_vram - min_possible_cost

    # Build (ratio, delta_cost, item_idx, new_tier)
    idx_all = np.arange(n, dtype=np.int64)
    ratios = np.concatenate([flat * r_32, flat * r_21, flat * r_10])
    dcosts = np.concatenate(
        [
            np.full(n, costs_arr[2] - costs_arr[3]),
            np.full(n, costs_arr[1] - costs_arr[2]),
            np.full(n, costs_arr[0] - costs_arr[1]),
        ]
    )
    items = np.concatenate([idx_all, idx_all, idx_all])
    new_tiers = np.concatenate(
        [
            np.full(n, 2, dtype=np.int8),
            np.full(n, 1, dtype=np.int8),
            np.full(n, 0, dtype=np.int8),
        ]
    )

    order = np.argsort(-ratios, kind="mergesort")
    lam_star = 0.0
    for pos in order:
        dc = float(dcosts[pos])
        if dc <= rem_budget + 1e-12:
            tiers_flat[items[pos]] = new_tiers[pos]
            rem_budget -= dc
            lam_star = float(ratios[pos])
        else:
            # First rejected upgrade bounds lambda* from below; continue in case a smaller delta fits
            if lam_star == 0.0:
                lam_star = float(ratios[pos])

    probs_flat = np.zeros((n, 4), dtype=np.float64)
    probs_flat[np.arange(n), tiers_flat] = 1.0
    total_cost = float(np.sum(costs_arr[tiers_flat]))
    total_util = float(np.sum(flat * util_arr[tiers_flat]))
    return WaterFillingAllocation(
        tiers=tiers_flat.reshape(orig_shape),
        probs=probs_flat.reshape(orig_shape + (4,)),
        dual_lambda=lam_star,
        total_cost=total_cost,
        total_utility=total_util,
    )


def select_dispersed_quota_blocks(
    scores: np.ndarray,
    *,
    k_raw: int,
    recent_start: int | None = None,
    delta_sep: int = 4,
    lambda_1: float = 0.20,
    lambda_1_opp: float = 0.08,
    lambda_2: float = 0.05,
    lambda_3: float = 0.025,
    min_score: float = 1e-6,
    max_cores: int | None = None,
) -> list[int]:
    """Submodular Dispersed Quota Water-Filling (Turn 3A exact greedy NMS + diminishing returns).

    Extracts disjoint span cores separated by `>= delta_sep` blocks via greedy Non-Maximum
    Suppression (immune to dense positive semantic background floors!), then selects blocks
    in unified submodular marginal-gain order:
      - Ring-0 span core b_m*:           priority = u_m
      - Ring-1 primary neighbor:         priority = lambda_1 * u_m      (0.20 * u_m)
      - Ring-1 opposite neighbor:        priority = lambda_1_opp * u_m  (0.08 * u_m)
      - Ring-2 outer flanks (core +- 2): priority = lambda_2 * u_m      (0.05 * u_m)

    Guarantees:
      1. Multi-span dispersion (e.g., all 4 NIAH-MV cores with u_m >= 0.20 * u_max beat any flank).
      2. Full straddling-sentence flanking on genuine peaks instead of wasting budget on noise floors.
    """
    s = np.asarray(scores, dtype=np.float64)
    limit = int(s.size if recent_start is None else min(s.size, max(0, recent_start)))
    if limit <= 0 or k_raw <= 0:
        return []

    cand = np.flatnonzero(s[:limit] > min_score)
    if cand.size == 0:
        return []

    # 1. Greedy Non-Maximum Suppression (NMS) into disjoint span cores separated by >= delta_sep
    #    (immune to dense positive background floors where every block has sem > 0!).
    #    Cap distinct cores to <= k_raw // 3 (min 4, max 8) so top anchors ALWAYS receive coherent
    #    Ring-1 (+-1 = 96 tok) sentence/paragraph flanking instead of fragmenting into 24 isolated
    #    32-token shards on long multi-document prompts.
    order = cand[np.argsort(-s[cand], kind="mergesort")]
    cores: list[int] = []
    core_cap = (
        int(max_cores)
        if max_cores is not None
        else (max(4, min(8, k_raw // 3)) if k_raw >= 12 else max(4, k_raw // 2))
    )
    for b_np in order:
        b = int(b_np)
        if all(abs(b - c) >= delta_sep for c in cores):
            cores.append(b)
            if len(cores) >= core_cap:
                break

    # 2. Emit exact submodular marginal-gain proposals per disjoint span core
    proposals: list[tuple[float, int, int]] = []
    for core in cores:
        u_m = float(s[core])
        proposals.append((u_m, 0, core))

        left1 = core - 1
        right1 = core + 1
        s_l1 = float(s[left1]) if 0 <= left1 < limit else -1.0
        s_r1 = float(s[right1]) if 0 <= right1 < limit else -1.0
        if s_r1 >= s_l1:
            if 0 <= right1 < limit:
                proposals.append((lambda_1 * u_m, 1, right1))
            if 0 <= left1 < limit:
                proposals.append((lambda_1_opp * u_m, 1, left1))
        else:
            if 0 <= left1 < limit:
                proposals.append((lambda_1 * u_m, 1, left1))
            if 0 <= right1 < limit:
                proposals.append((lambda_1_opp * u_m, 1, right1))

        for b2 in (core - 2, core + 2):
            if 0 <= b2 < limit:
                proposals.append((lambda_2 * u_m, 2, b2))
        for b3 in (core - 3, core + 3):
            if 0 <= b3 < limit:
                proposals.append((lambda_3 * u_m, 3, b3))

    # 3. Unified exact greedy selection by descending submodular marginal gain
    proposals.sort(key=lambda x: (-x[0], x[1], x[2]))
    selected: list[int] = []
    seen: set[int] = set()
    for _, _, bid in proposals:
        if len(selected) >= k_raw:
            break
        if bid not in seen:
            seen.add(bid)
            selected.append(bid)

    return sorted(selected)

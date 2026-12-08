"""Min-Entropy complementary Dual-Slot mass-preserving split.

Equations:
    m_2 = min(C_b - 1, 1 / max_j pi_j) in [1, C_b - 1]
    m_1 = C_b - m_2                    in [1, C_b - 1]
    alpha_i = m_2 * pi_i               in [0, 1]
    P_1(i) = (1 - alpha_i) / m_1,   P_2(i) = pi_i

Properties:
    - Exact mass conservation (up to FP32 rounding): m_1 + m_2 == C_b
    - Strict non-negativity: 0 <= alpha_i <= 1 (unlike Shannon exp(H(pi)) which can exceed 1)
    - Query-independent salience split: if a single token dominates the prefill salience pi_{i*} -> 1,
      slot 2 isolates that token (m_2 -> 1); note that salience is computed at prefill time without
      seeing future queries, so arbitrary query-specific needles still require dynamic Raw restoration.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DualSlotWeights:
    """Complementary convex weights and exact probability masses for a block of size C_b."""

    p1: np.ndarray  # (..., C_b) complementary background convex weights (sum == 1)
    p2: np.ndarray  # (..., C_b) salience / peak convex weights (sum == 1)
    alpha: np.ndarray  # (..., C_b) per-token membership in slot 2, strictly in [0, 1]
    m1: np.ndarray  # (...,) exact mass of slot 1 in [1, C_b - 1]
    m2: np.ndarray  # (...,) exact mass of slot 2 in [1, C_b - 1]
    block_size: int


def _stable_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    shifted = x64 - np.max(x64, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


def compute_dual_slot_weights(
    salience_logits: np.ndarray,
    tau: float = 1.0,
) -> DualSlotWeights:
    """Compute exact Min-Entropy complementary Dual-Slot weights from per-token salience logits.

    Args:
        salience_logits: Array of shape (..., C_b) with C_b >= 2.
        tau: Softmax temperature (> 0).

    Returns:
        DualSlotWeights with exact m1 + m2 == C_b, alpha in [0, 1], p1/p2 on simplex.
    """
    if tau <= 0.0:
        raise ValueError(f"tau must be positive, got {tau}")
    logits = np.asarray(salience_logits, dtype=np.float64)
    if logits.ndim < 1:
        raise ValueError("salience_logits must have at least 1 dimension")
    c_b = int(logits.shape[-1])
    if c_b < 2:
        raise ValueError(f"Dual-Slot requires block_size C_b >= 2, got {c_b}")

    pi = _stable_softmax(logits / float(tau), axis=-1)
    pi_max = np.max(pi, axis=-1)  # in [1/C_b, 1]
    # Min-Entropy effective support size clamped to [1, C_b - 1]
    m2 = np.minimum(float(c_b - 1), 1.0 / np.maximum(pi_max, 1e-15))
    m2 = np.clip(m2, 1.0, float(c_b - 1))
    m1 = float(c_b) - m2

    alpha = np.clip(m2[..., None] * pi, 0.0, 1.0)
    # Recompute m2/m1 from clipped alpha to eliminate floating-point drift at boundaries
    m2_exact = np.sum(alpha, axis=-1)
    m1_exact = np.sum(1.0 - alpha, axis=-1)
    p1 = (1.0 - alpha) / m1_exact[..., None]
    p2 = pi

    return DualSlotWeights(
        p1=p1,
        p2=p2,
        alpha=alpha,
        m1=m1_exact,
        m2=m2_exact,
        block_size=c_b,
    )


def hard_one_peak_weights(
    salience_scores: np.ndarray,
) -> tuple[DualSlotWeights, np.ndarray]:
    """Hard 1-peak complementary split (m2 = 1, m1 = C_b - 1) returning uint8 peak offset.

    This zero-extra-vector variant stores only a 1-byte local offset delta_p in {0..C_b-1}
    so the Peak slot rotates at its exact token position and the DC filter stays exact.
    """
    scores = np.asarray(salience_scores, dtype=np.float64)
    c_b = int(scores.shape[-1])
    if c_b < 2:
        raise ValueError(f"Hard 1-peak requires C_b >= 2, got {c_b}")
    if c_b > 256:
        raise ValueError(f"uint8 local peak offset requires C_b <= 256, got {c_b}")

    peak_idx = np.argmax(scores, axis=-1)
    alpha = np.zeros_like(scores, dtype=np.float64)
    np.put_along_axis(alpha, peak_idx[..., None], 1.0, axis=-1)

    m2 = np.ones(scores.shape[:-1], dtype=np.float64)
    m1 = np.full(scores.shape[:-1], float(c_b - 1), dtype=np.float64)
    p1 = (1.0 - alpha) / float(c_b - 1)
    p2 = alpha.copy()

    return (
        DualSlotWeights(p1=p1, p2=p2, alpha=alpha, m1=m1, m2=m2, block_size=c_b),
        peak_idx.astype(np.uint8),
    )


def exact_lse_error_dual_slot(
    exact_logits: np.ndarray,
    slot1_logit: np.ndarray,
    slot2_logit: np.ndarray,
    m1: np.ndarray,
    m2: np.ndarray,
) -> np.ndarray:
    """Compute exact Delta LSE = LSE_exact(s) - log(m1 * exp(s1) + m2 * exp(s2))."""
    s = np.asarray(exact_logits, dtype=np.float64)
    s_max = np.max(s, axis=-1, keepdims=True)
    lse_exact = s_max[..., 0] + np.log(np.sum(np.exp(s - s_max), axis=-1))

    t1 = np.asarray(slot1_logit, dtype=np.float64) + np.log(np.asarray(m1, dtype=np.float64))
    t2 = np.asarray(slot2_logit, dtype=np.float64) + np.log(np.asarray(m2, dtype=np.float64))
    m_pair = np.maximum(t1, t2)
    lse_approx = m_pair + np.log(np.exp(t1 - m_pair) + np.exp(t2 - m_pair))
    return lse_exact - lse_approx

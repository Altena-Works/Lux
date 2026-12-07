"""Post-RoPE Convex Hull Zero-Breaker structural guard (Section 2.3 & Track 2 MLA).

Proves and enforces:
    sup_{||q|| <= Q_max} (<q, k_eff> - max_{i in b} <q, R(p_i) k_i>)
        = Q_max * dist(k_eff, conv{R(p_i) k_i})

By parameterizing the compressed Key as a Post-RoPE convex combination (in relative-phase
coordinates) using weights w in Delta^{C_b - 1}, dist == 0 holds structurally -> Zero Breaker
Spikes (0.00% violation rate) for EVERY possible query vector q.

For DeepSeek-V4.1 MLA (shared c_KV in R^512 + k_R in R^64), applying the SAME convex weights w
jointly to c_KV and R(p_i - p_bar) k_R guarantees Zero Breaker Spike simultaneously across ALL
64 heads after linear expansion W_UK!
"""

from __future__ import annotations

import numpy as np

from photon_r.core.rope_dc import (
    RoPESpec,
    apply_dc_filter_to_mu,
    apply_rope_partial,
    compress_relative_phase_key,
    dc_filter_matrix,
)


def _validate_simplex(weights: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if np.any(w < -tol):
        raise ValueError(f"Convex guard violated: negative weight min={float(np.min(w))}")
    sums = np.sum(w, axis=-1)
    if np.any(np.abs(sums - 1.0) > 1e-6):
        raise ValueError(
            f"Convex guard violated: weights do not sum to 1 (range [{float(np.min(sums))}, {float(np.max(sums))}])"
        )
    w = np.clip(w, 0.0, None)
    return w / np.sum(w, axis=-1, keepdims=True)


def compress_key_convex_post_rope(
    keys_pre: np.ndarray,
    positions: np.ndarray,
    weights: np.ndarray,
    mu_k: np.ndarray,
    spec: RoPESpec,
    p_bar: float | None = None,
    omega: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compress keys inside the exact Post-RoPE convex hull with separated DC filter.

    Returns:
        (k_rel, psi_cos, psi_sin, p_bar) such that
        k_eff = R(p_bar) @ (k_rel + Psi_b @ mu_k) == sum_i w_i R(p_i) k_i in K_b^{post}.
    """
    w = _validate_simplex(weights)
    k_rel, center = compress_relative_phase_key(
        keys_pre, positions, w, mu_k, spec, p_bar=p_bar, omega=omega
    )
    psi_cos, psi_sin = dc_filter_matrix(positions, w, center, spec, omega=omega)
    return k_rel, psi_cos, psi_sin, center


def compress_mla_joint_convex(
    c_kv: np.ndarray,
    k_rope_pre: np.ndarray,
    positions: np.ndarray,
    weights: np.ndarray,
    mu_c: np.ndarray,
    mu_kr: np.ndarray,
    rope_spec_kr: RoPESpec,
    p_bar: float | None = None,
    omega: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """DeepSeek-V4.1 MLA joint convex compression over shared (c_kv, k_rope).

    Applying the SAME convex simplex weights w to both c_kv (R^512) and R(p_i - p_bar) k_rope (R^64)
    simultaneously places every head h in {0..63} inside its exact Post-RoPE convex hull after
    linear projection W_UK^{(h)}.
    """
    w = _validate_simplex(weights)
    c64 = np.asarray(c_kv, dtype=np.float64)
    mu_c64 = np.asarray(mu_c, dtype=np.float64)
    c_rel = np.sum(w[..., None] * (c64 - mu_c64[..., None, :]), axis=-2)

    kr_rel, psi_cos, psi_sin, center = compress_key_convex_post_rope(
        k_rope_pre, positions, w, mu_kr, rope_spec_kr, p_bar=p_bar, omega=omega
    )
    return c_rel, kr_rel, psi_cos, psi_sin, center


def audit_breaker_margin(
    queries_post_rope: np.ndarray,
    keys_raw_post_rope: np.ndarray,
    key_compressed_post_rope: np.ndarray,
    scale: float | None = None,
) -> tuple[float, float]:
    """Measure worst-case Breaker Spike excess over a batch of Post-RoPE queries.

    Args:
        queries_post_rope: (N_q, d) post-RoPE queries.
        keys_raw_post_rope: (C_b, d) raw post-RoPE keys inside block b.
        key_compressed_post_rope: (d,) effective post-RoPE compressed key.
        scale: Logit scale (default 1 / sqrt(d)).

    Returns:
        (max_excess, violation_rate) where excess = s_comp - max_i s_raw.
        For any k_eff in conv{keys_raw_post_rope}, max_excess <= 0 (up to ~1e-12 fp noise).
    """
    q = np.asarray(queries_post_rope, dtype=np.float64)
    k_raw = np.asarray(keys_raw_post_rope, dtype=np.float64)
    k_comp = np.asarray(key_compressed_post_rope, dtype=np.float64)
    inv_sqrt_d = (1.0 / np.sqrt(q.shape[-1])) if scale is None else float(scale)

    raw_logits = (q @ k_raw.T) * inv_sqrt_d  # (N_q, C_b)
    max_raw = np.max(raw_logits, axis=-1)
    comp_logits = (q @ k_comp) * inv_sqrt_d
    excess = comp_logits - max_raw
    return float(np.max(excess)), float(np.mean(excess > 1e-9))


def assemble_effective_post_rope_key(
    k_rel: np.ndarray,
    psi_cos: np.ndarray,
    psi_sin: np.ndarray,
    mu_k: np.ndarray,
    p_bar: float,
    spec: RoPESpec,
    omega: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble k_eff = R(p_bar) @ (k_rel + Psi_b @ mu_k) for verification/audit."""
    mu_filt = apply_dc_filter_to_mu(mu_k, psi_cos, psi_sin, spec)
    return apply_rope_partial(k_rel + mu_filt, p_bar, spec, omega=omega)

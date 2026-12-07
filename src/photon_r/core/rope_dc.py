"""Decoupled Partial-RoPE, YaRN frequencies, Dirichlet kernel, and exact separated DC synthesis.

Supports both:
- Partial RoPE + NoPE (Qwen3.5-4B: d_rope=64, d_nope=192; DeepSeek-V4.1: d_rope=64, d_nope=512)
- Full RoPE (Qwen3-4B: d_rope=128, d_nope=0)

Implements audited Sections 2.2 & 3.2:
1. Exact Dirichlet rotation average: (1/C_b) sum_{p in b} R_w(p) = D_{C_b}(w) * R_w(p_bar)
2. Block-center relative phase key compression:
       k_rel = sum_{p in b} w_p * R(p - p_bar) * (k_p - mu_K)
   which satisfies exact semigroup parent-block composition!
3. Separated DC synthesis: never add mu_K before R(p_bar); instead synthesize via exact
   Dirichlet/weighted rotation filter Psi_b so Delta_DC == 0 identically.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class RoPESpec:
    """RoPE & optional YaRN frequency specification."""

    head_dim: int
    rotary_dim: int
    rope_theta: float = 1_000_000.0
    yarn_factor: float | None = None
    yarn_original_max_pos: int | None = None
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0

    def __post_init__(self) -> None:
        if self.rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim must be even, got {self.rotary_dim}")
        if self.rotary_dim > self.head_dim:
            raise ValueError(f"rotary_dim ({self.rotary_dim}) > head_dim ({self.head_dim})")

    @property
    def num_pairs(self) -> int:
        return self.rotary_dim // 2

    @property
    def nope_dim(self) -> int:
        return self.head_dim - self.rotary_dim


def yarn_frequencies(spec: RoPESpec) -> np.ndarray:
    """Return angular frequencies omega_m of shape (rotary_dim // 2,) in float64."""
    if spec.rotary_dim == 0:
        return np.empty((0,), dtype=np.float64)
    m = np.arange(spec.num_pairs, dtype=np.float64)
    base_omega = spec.rope_theta ** (-2.0 * m / float(spec.rotary_dim))
    if spec.yarn_factor is None or spec.yarn_factor <= 1.0 or spec.yarn_original_max_pos is None:
        return base_omega

    # Standard YaRN linear ramp between m_low (beta_fast) and m_high (beta_slow)
    def _find_correction_dim(num_rotations: float) -> float:
        return (
            spec.rotary_dim
            * math.log(spec.yarn_original_max_pos / (num_rotations * 2.0 * math.pi))
            / (2.0 * math.log(spec.rope_theta))
        )

    low = max(math.floor(_find_correction_dim(spec.yarn_beta_fast)), 0)
    high = min(math.ceil(_find_correction_dim(spec.yarn_beta_slow)), spec.num_pairs - 1)
    if low == high:
        ramp = np.where(m <= low, 0.0, 1.0)
    else:
        ramp = np.clip((m - low) / float(high - low), 0.0, 1.0)
    # ramp == 0 -> unscaled high frequency; ramp == 1 -> full 1/factor interpolation
    inv_freq_extrap = base_omega
    inv_freq_interp = base_omega / float(spec.yarn_factor)
    return inv_freq_extrap * (1.0 - ramp) + inv_freq_interp * ramp


def dirichlet_kernel(omega: np.ndarray, block_size: int, stride: float = 1.0) -> np.ndarray:
    """Exact Dirichlet kernel D_{C}(stride * omega) = sin(C*w/2) / (C * sin(w/2))."""
    w = np.asarray(omega, dtype=np.float64) * float(stride)
    half_w = 0.5 * w
    sin_half = np.sin(half_w)
    # Handle w in 2*pi*Z cleanly without 0/0
    near_zero = np.abs(sin_half) < 1e-12
    safe_denom = np.where(near_zero, 1.0, float(block_size) * sin_half)
    val = np.sin(0.5 * float(block_size) * w) / safe_denom
    return np.where(near_zero, 1.0, val)


def block_center_position(p0: float, block_size: int, stride: float = 1.0) -> float:
    """Canonical block center position p_bar = p0 + stride * (C_b - 1) / 2."""
    return float(p0) + float(stride) * 0.5 * float(block_size - 1)


def _rotate_2d_pairs(x_rope: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Apply 2D interleaved-pair rotations R(angle) to x_rope of shape (..., rotary_dim).

    Uses NeoX/HF half-split convention (x[..., :M], x[..., M:]) so cos/sin match HF RoPE.
    """
    m = x_rope.shape[-1] // 2
    x1 = x_rope[..., :m]
    x2 = x_rope[..., m:]
    c = np.cos(angles)
    s = np.sin(angles)
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return np.concatenate([out1, out2], axis=-1)


def apply_rope_partial(
    x: np.ndarray,
    positions: np.ndarray | float,
    spec: RoPESpec,
    omega: np.ndarray | None = None,
) -> np.ndarray:
    """Apply RoPE to x[..., :rotary_dim] while leaving x[..., rotary_dim:] (NoPE) untouched.

    Args:
        x: Array of shape (..., head_dim).
        positions: Scalar or array broadcastable to x.shape[:-1].
        spec: RoPESpec defining rotary_dim and frequencies.
    """
    x64 = np.asarray(x, dtype=np.float64)
    w = yarn_frequencies(spec) if omega is None else np.asarray(omega, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.float64)
    angles = pos[..., None] * w  # (..., num_pairs)
    rot_part = _rotate_2d_pairs(x64[..., : spec.rotary_dim], angles)
    if spec.nope_dim == 0:
        return rot_part
    return np.concatenate([rot_part, x64[..., spec.rotary_dim :]], axis=-1)


def compress_relative_phase_key(
    keys_pre: np.ndarray,
    positions: np.ndarray,
    weights: np.ndarray,
    mu_k: np.ndarray,
    spec: RoPESpec,
    p_bar: float | None = None,
    omega: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Compress centered keys into block-center relative phase coordinates.

    Computes:
        k_rel_rope = sum_i w_i * R(p_i - p_bar) * (k_i_rope - mu_K_rope)
        k_rel_nope = sum_i w_i * (k_i_nope - mu_K_nope)

    Args:
        keys_pre: (..., C_b, head_dim) pre-RoPE keys.
        positions: (C_b,) token positions inside block b.
        weights: (..., C_b) convex combination weights (sum == 1).
        mu_k: (..., head_dim) or (head_dim,) static centroid mu^K.
        spec: RoPESpec.
        p_bar: Optional center position; defaults to mean(positions).

    Returns:
        (k_rel of shape (..., head_dim), p_bar).
    """
    k64 = np.asarray(keys_pre, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.float64)
    w_vec = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(mu_k, dtype=np.float64)
    center = float(np.mean(pos)) if p_bar is None else float(p_bar)

    k_centered = k64 - mu[..., None, :]
    rel_pos = pos - center
    k_rel_tokens = apply_rope_partial(k_centered, rel_pos, spec, omega=omega)
    k_rel = np.sum(w_vec[..., None] * k_rel_tokens, axis=-2)
    return k_rel, center


def compose_relative_blocks(
    child_k_rel: np.ndarray,
    child_centers: np.ndarray,
    child_masses: np.ndarray,
    spec: RoPESpec,
    omega: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Exact semigroup composition of K child relative-phase blocks into one parent block.

    Guarantees:
        compose(child_blocks) == compress_relative_phase_key(all_raw_tokens)
    to floating-point precision (~1e-14).
    """
    k_rel = np.asarray(child_k_rel, dtype=np.float64)
    centers = np.asarray(child_centers, dtype=np.float64)
    masses = np.asarray(child_masses, dtype=np.float64)
    total_mass = float(np.sum(masses))
    parent_center = float(np.sum(masses * centers) / total_mass)
    w = masses / total_mass

    shifted = apply_rope_partial(k_rel, centers - parent_center, spec, omega=omega)
    parent_k_rel = np.sum(w[..., None] * shifted, axis=-2)
    return parent_k_rel, parent_center


def dc_filter_matrix(
    positions: np.ndarray,
    weights: np.ndarray,
    p_bar: float,
    spec: RoPESpec,
    omega: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 2D per-pair DC rotation-average filter Psi_b = sum_i w_i R(p_i - p_bar).

    For uniform weights on contiguous [p0..p0+C-1], cos_part == D_C(omega) and sin_part == 0!
    Returns (psi_cos, psi_sin) each of shape (..., num_pairs).
    """
    pos = np.asarray(positions, dtype=np.float64)
    w_vec = np.asarray(weights, dtype=np.float64)
    ang_freq = yarn_frequencies(spec) if omega is None else np.asarray(omega, dtype=np.float64)
    angles = (pos - float(p_bar))[..., None] * ang_freq  # (C_b, num_pairs)
    psi_cos = np.sum(w_vec[..., None] * np.cos(angles), axis=-2)
    psi_sin = np.sum(w_vec[..., None] * np.sin(angles), axis=-2)
    return psi_cos, psi_sin


def apply_dc_filter_to_mu(
    mu_k: np.ndarray,
    psi_cos: np.ndarray,
    psi_sin: np.ndarray,
    spec: RoPESpec,
) -> np.ndarray:
    """Compute Psi_b @ mu_k where RoPE pairs use (psi_cos, psi_sin) and NoPE uses identity."""
    mu = np.asarray(mu_k, dtype=np.float64)
    m = spec.num_pairs
    mu1 = mu[..., :m]
    mu2 = mu[..., m : spec.rotary_dim]
    out1 = mu1 * psi_cos - mu2 * psi_sin
    out2 = mu1 * psi_sin + mu2 * psi_cos
    if spec.nope_dim == 0:
        return np.concatenate([out1, out2], axis=-1)
    return np.concatenate([out1, out2, mu[..., spec.rotary_dim :]], axis=-1)


def reconstruct_separated_dc_dot(
    q_pre: np.ndarray,
    t: float,
    k_rel: np.ndarray,
    p_bar: float,
    mu_k: np.ndarray,
    psi_cos: np.ndarray,
    psi_sin: np.ndarray,
    spec: RoPESpec,
    omega: np.ndarray | None = None,
) -> np.ndarray:
    """Exact separated-DC attention dot product <R(t)q, R(p_bar)(k_rel + Psi_b mu_k)>.

    Matches sum_i w_i <R(t)q, R(p_i)k_i> identically (Delta_DC == 0 to float64 precision).
    """
    q_rot = apply_rope_partial(q_pre, t, spec, omega=omega)
    k_rot = apply_rope_partial(k_rel, p_bar, spec, omega=omega)
    dot_sem = np.sum(q_rot * k_rot, axis=-1)

    # Separated DC term: <R(t - p_bar) q_pre, Psi_b mu_k>
    q_rel = apply_rope_partial(q_pre, t - p_bar, spec, omega=omega)
    mu_filtered = apply_dc_filter_to_mu(mu_k, psi_cos, psi_sin, spec)
    dot_dc = np.sum(q_rel * mu_filtered, axis=-1)
    return dot_sem + dot_dc

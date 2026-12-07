"""PyTorch Partial-RoPE, YaRN frequencies, Dirichlet kernel, and exact separated DC ops."""

from __future__ import annotations

import math
import torch

from photon_r.core.rope_dc import RoPESpec


def yarn_frequencies_torch(
    spec: RoPESpec,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute RoPE/YaRN angular frequencies omega_m of shape (rotary_dim // 2,)."""
    if spec.rotary_dim == 0:
        return torch.empty((0,), device=device, dtype=dtype)
    m = torch.arange(spec.num_pairs, device=device, dtype=torch.float64)
    base_omega = spec.rope_theta ** (-2.0 * m / float(spec.rotary_dim))
    if spec.yarn_factor is None or spec.yarn_factor <= 1.0 or spec.yarn_original_max_pos is None:
        return base_omega.to(dtype=dtype)

    def _find_correction_dim(num_rotations: float) -> float:
        return (
            spec.rotary_dim
            * math.log(spec.yarn_original_max_pos / (num_rotations * 2.0 * math.pi))
            / (2.0 * math.log(spec.rope_theta))
        )

    low = max(math.floor(_find_correction_dim(spec.yarn_beta_fast)), 0)
    high = min(math.ceil(_find_correction_dim(spec.yarn_beta_slow)), spec.num_pairs - 1)
    if low == high:
        ramp = torch.where(m <= low, 0.0, 1.0)
    else:
        ramp = torch.clamp((m - low) / float(high - low), 0.0, 1.0)
    inv_extrap = base_omega
    inv_interp = base_omega / float(spec.yarn_factor)
    return (inv_extrap * (1.0 - ramp) + inv_interp * ramp).to(dtype=dtype)


def dirichlet_kernel_torch(
    omega: torch.Tensor,
    block_size: int,
    stride: float = 1.0,
) -> torch.Tensor:
    """Exact Dirichlet kernel D_C(stride * omega) in float64 precision then cast back."""
    orig_dtype = omega.dtype
    w = omega.to(torch.float64) * float(stride)
    half_w = 0.5 * w
    sin_half = torch.sin(half_w)
    near_zero = torch.abs(sin_half) < 1e-12
    safe_denom = torch.where(near_zero, torch.ones_like(sin_half), float(block_size) * sin_half)
    val = torch.sin(0.5 * float(block_size) * w) / safe_denom
    out = torch.where(near_zero, torch.ones_like(val), val)
    return out.to(orig_dtype)


def _rotate_pairs_torch(x_rope: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Apply NeoX/HF half-split 2D rotation R(angle) to x_rope (..., rotary_dim)."""
    m = x_rope.shape[-1] // 2
    x1 = x_rope[..., :m]
    x2 = x_rope[..., m:]
    c = torch.cos(angles)
    s = torch.sin(angles)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def apply_rope_partial_torch(
    x: torch.Tensor,
    positions: torch.Tensor | float,
    spec: RoPESpec,
    omega: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply RoPE to x[..., :rotary_dim] and preserve x[..., rotary_dim:] (NoPE) verbatim."""
    if spec.rotary_dim == 0:
        return x
    w = (
        yarn_frequencies_torch(spec, device=x.device, dtype=torch.float32)
        if omega is None
        else omega.to(device=x.device, dtype=torch.float32)
    )
    if isinstance(positions, (int, float)):
        pos = torch.tensor(float(positions), device=x.device, dtype=torch.float32)
    else:
        pos = positions.to(device=x.device, dtype=torch.float32)
    angles = pos.unsqueeze(-1) * w  # (..., num_pairs)
    rot_in = x[..., : spec.rotary_dim].to(torch.float32)
    rot_out = _rotate_pairs_torch(rot_in, angles).to(x.dtype)
    if spec.nope_dim == 0:
        return rot_out
    return torch.cat([rot_out, x[..., spec.rotary_dim :]], dim=-1)


def compress_relative_phase_key_torch(
    keys_pre: torch.Tensor,
    positions: torch.Tensor,
    weights: torch.Tensor,
    mu_k: torch.Tensor,
    spec: RoPESpec,
    p_bar: float | torch.Tensor | None = None,
    omega: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compress centered pre-RoPE keys into block-center relative-phase coordinates.

    Args:
        keys_pre: (..., C_b, head_dim)
        positions: (..., C_b) or (C_b,)
        weights: (..., C_b) convex simplex weights (sum == 1)
        mu_k: (..., head_dim) or (head_dim,) static centroid

    Returns:
        (k_rel (..., head_dim), p_bar (...))
    """
    pos_f = positions.to(device=keys_pre.device, dtype=torch.float32)
    center = pos_f.mean(dim=-1) if p_bar is None else (
        torch.as_tensor(p_bar, device=keys_pre.device, dtype=torch.float32)
    )
    k_centered = keys_pre.to(torch.float32) - mu_k.to(device=keys_pre.device, dtype=torch.float32).unsqueeze(-2)
    rel_pos = pos_f - center.unsqueeze(-1)
    k_rel_tokens = apply_rope_partial_torch(k_centered, rel_pos, spec, omega=omega)
    w_f = weights.to(device=keys_pre.device, dtype=torch.float32)
    k_rel = torch.sum(w_f.unsqueeze(-1) * k_rel_tokens, dim=-2)
    return k_rel, center


def compose_relative_blocks_torch(
    child_k_rel: torch.Tensor,
    child_centers: torch.Tensor,
    child_masses: torch.Tensor,
    spec: RoPESpec,
    omega: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact semigroup composition of K child relative-phase blocks into one parent block."""
    masses = child_masses.to(device=child_k_rel.device, dtype=torch.float32)
    centers = child_centers.to(device=child_k_rel.device, dtype=torch.float32)
    total_mass = torch.sum(masses, dim=-1)
    parent_center = torch.sum(masses * centers, dim=-1) / total_mass
    w = masses / total_mass.unsqueeze(-1)
    shifted = apply_rope_partial_torch(
        child_k_rel.to(torch.float32), centers - parent_center.unsqueeze(-1), spec, omega=omega
    )
    parent_k_rel = torch.sum(w.unsqueeze(-1) * shifted, dim=-2)
    return parent_k_rel, parent_center


def dc_filter_matrix_torch(
    positions: torch.Tensor,
    weights: torch.Tensor,
    p_bar: float | torch.Tensor,
    spec: RoPESpec,
    omega: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 2D per-pair DC rotation-average filter Psi_b = sum_i w_i R(p_i - p_bar)."""
    w = (
        yarn_frequencies_torch(spec, device=weights.device, dtype=torch.float32)
        if omega is None
        else omega.to(device=weights.device, dtype=torch.float32)
    )
    pos_f = positions.to(device=weights.device, dtype=torch.float32)
    center = torch.as_tensor(p_bar, device=weights.device, dtype=torch.float32)
    angles = (pos_f - center.unsqueeze(-1)).unsqueeze(-1) * w  # (..., C_b, num_pairs)
    w_f = weights.to(torch.float32).unsqueeze(-1)
    psi_cos = torch.sum(w_f * torch.cos(angles), dim=-2)
    psi_sin = torch.sum(w_f * torch.sin(angles), dim=-2)
    return psi_cos, psi_sin


def apply_dc_filter_torch(
    mu_k: torch.Tensor,
    psi_cos: torch.Tensor,
    psi_sin: torch.Tensor,
    spec: RoPESpec,
) -> torch.Tensor:
    """Apply (psi_cos, psi_sin) to RoPE dims of mu_k and identity to NoPE dims."""
    mu = mu_k.to(device=psi_cos.device, dtype=torch.float32)
    if spec.rotary_dim == 0:
        return mu.expand(*psi_cos.shape[:-1], spec.nope_dim)
    m = spec.num_pairs
    mu1 = mu[..., :m]
    mu2 = mu[..., m : spec.rotary_dim]
    out1 = mu1 * psi_cos - mu2 * psi_sin
    out2 = mu1 * psi_sin + mu2 * psi_cos
    if spec.nope_dim == 0:
        return torch.cat([out1, out2], dim=-1)
    # Broadcast NoPE tail to match leading dims of out1
    nope = mu[..., spec.rotary_dim :].expand(*out1.shape[:-1], spec.nope_dim)
    return torch.cat([out1, out2, nope], dim=-1)


def reconstruct_separated_dc_dot_torch(
    q_pre: torch.Tensor,
    q_pos: torch.Tensor,
    k_rel: torch.Tensor,
    p_bar: torch.Tensor,
    mu_k: torch.Tensor,
    psi_cos: torch.Tensor,
    psi_sin: torch.Tensor,
    spec: RoPESpec,
    omega: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact separated-DC attention dot products for a batch of queries and compressed slots.

    Shapes:
        q_pre: (..., Q, head_dim)
        q_pos: (..., Q) or (Q,)
        k_rel: (..., S, head_dim)
        p_bar: (..., S) or (S,)
        mu_k:  (..., head_dim) broadcastable to (..., 1, head_dim)
        psi_cos, psi_sin: (..., S, num_pairs)

    Returns:
        Dot products of shape (..., Q, S) in float32.
    """
    q32 = q_pre.to(torch.float32)
    k32 = k_rel.to(torch.float32)
    q_rot = apply_rope_partial_torch(q32, q_pos, spec, omega=omega)  # (..., Q, D)
    k_rot = apply_rope_partial_torch(k32, p_bar, spec, omega=omega)  # (..., S, D)
    dot_sem = torch.matmul(q_rot, k_rot.transpose(-1, -2))  # (..., Q, S)

    # Separated DC term: <R(t) q, R(p_bar) (Psi_b mu_k)>
    # Equivalent to <R(t - p_bar) q, Psi_b mu_k>, computed in O(Q*S*D) via matmul!
    mu_filt = apply_dc_filter_torch(mu_k.unsqueeze(-2), psi_cos, psi_sin, spec)  # (..., S, D)
    mu_rot = apply_rope_partial_torch(mu_filt, p_bar, spec, omega=omega)  # (..., S, D)
    dot_dc = torch.matmul(q_rot, mu_rot.transpose(-1, -2))  # (..., Q, S)
    return dot_sem + dot_dc

"""Exact Inclusion-Exclusion merging of Sparse index_topk (Raw) + PHOTON Background + attn_sink.

Implements Carbon Math Theorist Part 2 (Section A) for DeepSeek-V4.1-Flash-1017:
- When Sparse Indexer selects tokens S_{t,b} = b intersect S_t inside a compressed block b,
  those raw tokens are ALREADY in HBM. Subtracting them linearly from block b yields:
      m_{1,b}^{res} = m_{1,b} - sum_{i in S_{t,b}} (1 - alpha_i)
      m_{2,b}^{res} = m_{2,b} - sum_{i in S_{t,b}} alpha_i
      |W_t| + |S_t| + sum_b (m_{1,b}^{res} + m_{2,b}^{res}) == t + 1  (ZERO double-counting!)
- Integrates DeepSeek-V4.1's native learned `attn_sink` (64 scalars/layer, mass=1, value=0)
  into the online Softmax denominator alongside per-query-head background gates delta_{l,h}^{bg}.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from photon_r.core.rope_dc import RoPESpec, apply_rope_partial, yarn_frequencies


@dataclass(frozen=True)
class ResidualBlockState:
    """Compressed block after subtracting tokens already selected as Raw by Sparse Indexer."""

    m1_res: float
    m2_res: float
    k1_rel_res: np.ndarray | None  # (d,) centered relative-phase key for slot 1 (None if m1_res==0)
    v1_res: np.ndarray | None  # (d_v,) value for slot 1
    psi1_cos_res: np.ndarray | None  # (num_pairs,)
    psi1_sin_res: np.ndarray | None  # (num_pairs,)
    k2_rel_res: np.ndarray | None  # (d,) slot 2 (None if m2_res==0)
    v2_res: np.ndarray | None  # (d_v,)
    psi2_cos_res: np.ndarray | None
    psi2_sin_res: np.ndarray | None
    p_bar: float


def subtract_selected_tokens_from_block(
    *,
    m1: float,
    m2: float,
    k1_rel: np.ndarray,
    v1: np.ndarray,
    psi1_cos: np.ndarray,
    psi1_sin: np.ndarray,
    k2_rel: np.ndarray,
    v2: np.ndarray,
    psi2_cos: np.ndarray,
    psi2_sin: np.ndarray,
    p_bar: float,
    selected_keys_pre: np.ndarray,
    selected_values: np.ndarray,
    selected_positions: np.ndarray,
    selected_alphas: np.ndarray,
    mu_k: np.ndarray,
    spec: RoPESpec,
    omega: np.ndarray | None = None,
    eps_mass: float = 1e-9,
) -> ResidualBlockState:
    """Exact O(r_b) inclusion-exclusion subtraction of r_b selected raw tokens from block b.

    If selected_positions is empty, returns the original block unchanged.
    If all tokens in slot 1 or slot 2 are selected (residual mass <= eps_mass), disables that slot.
    """
    r_b = int(len(selected_positions))
    if r_b == 0:
        return ResidualBlockState(
            m1_res=float(m1),
            m2_res=float(m2),
            k1_rel_res=np.array(k1_rel, dtype=np.float64),
            v1_res=np.array(v1, dtype=np.float64),
            psi1_cos_res=np.array(psi1_cos, dtype=np.float64),
            psi1_sin_res=np.array(psi1_sin, dtype=np.float64),
            k2_rel_res=np.array(k2_rel, dtype=np.float64),
            v2_res=np.array(v2, dtype=np.float64),
            psi2_cos_res=np.array(psi2_cos, dtype=np.float64),
            psi2_sin_res=np.array(psi2_sin, dtype=np.float64),
            p_bar=float(p_bar),
        )

    alphas = np.asarray(selected_alphas, dtype=np.float64)
    w1_sel = 1.0 - alphas  # contribution of selected tokens to slot 1
    w2_sel = alphas  # contribution of selected tokens to slot 2

    m1_res = float(m1 - np.sum(w1_sel))
    m2_res = float(m2 - np.sum(w2_sel))

    k_sel_centered = np.asarray(selected_keys_pre, dtype=np.float64) - np.asarray(mu_k, dtype=np.float64)
    pos_sel = np.asarray(selected_positions, dtype=np.float64)
    v_sel = np.asarray(selected_values, dtype=np.float64)
    ang_freq = yarn_frequencies(spec) if omega is None else np.asarray(omega, dtype=np.float64)

    rel_pos = pos_sel - float(p_bar)
    k_sel_rel = apply_rope_partial(k_sel_centered, rel_pos, spec, omega=ang_freq)
    angles = rel_pos[:, None] * ang_freq[None, :]
    cos_sel = np.cos(angles)
    sin_sel = np.sin(angles)

    if m1_res > eps_mass:
        k1_out = (m1 * np.asarray(k1_rel, dtype=np.float64) - np.sum(w1_sel[:, None] * k_sel_rel, axis=0)) / m1_res
        v1_out = (m1 * np.asarray(v1, dtype=np.float64) - np.sum(w1_sel[:, None] * v_sel, axis=0)) / m1_res
        p1_c = (m1 * np.asarray(psi1_cos, dtype=np.float64) - np.sum(w1_sel[:, None] * cos_sel, axis=0)) / m1_res
        p1_s = (m1 * np.asarray(psi1_sin, dtype=np.float64) - np.sum(w1_sel[:, None] * sin_sel, axis=0)) / m1_res
    else:
        m1_res = 0.0
        k1_out = v1_out = p1_c = p1_s = None

    if m2_res > eps_mass:
        k2_out = (m2 * np.asarray(k2_rel, dtype=np.float64) - np.sum(w2_sel[:, None] * k_sel_rel, axis=0)) / m2_res
        v2_out = (m2 * np.asarray(v2, dtype=np.float64) - np.sum(w2_sel[:, None] * v_sel, axis=0)) / m2_res
        p2_c = (m2 * np.asarray(psi2_cos, dtype=np.float64) - np.sum(w2_sel[:, None] * cos_sel, axis=0)) / m2_res
        p2_s = (m2 * np.asarray(psi2_sin, dtype=np.float64) - np.sum(w2_sel[:, None] * sin_sel, axis=0)) / m2_res
    else:
        m2_res = 0.0
        k2_out = v2_out = p2_c = p2_s = None

    return ResidualBlockState(
        m1_res=m1_res,
        m2_res=m2_res,
        k1_rel_res=k1_out,
        v1_res=v1_out,
        psi1_cos_res=p1_c,
        psi1_sin_res=p1_s,
        k2_rel_res=k2_out,
        v2_res=v2_out,
        psi2_cos_res=p2_c,
        psi2_sin_res=p2_s,
        p_bar=float(p_bar),
    )


def merge_sparse_and_background_attention(
    *,
    raw_logits: np.ndarray,
    raw_values: np.ndarray,
    bg_logits: np.ndarray,
    bg_values: np.ndarray,
    bg_masses: np.ndarray,
    attn_sink_logit: float | None = None,
    bg_gate_bias: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Single-pass FP64/FP32-safe merged Softmax over Raw tokens + PHOTON Background + attn_sink.

    Adds log(bg_masses) + bg_gate_bias BEFORE the max reduction.
    If attn_sink_logit is provided, initializes the denominator with exp(attn_sink_logit) (value=0).

    Returns:
        (output_vector of shape (d_v,), sink_weight_fraction).
    """
    r_l = np.asarray(raw_logits, dtype=np.float64)
    r_v = np.asarray(raw_values, dtype=np.float64)
    b_l = np.asarray(bg_logits, dtype=np.float64)
    b_v = np.asarray(bg_values, dtype=np.float64)
    b_m = np.asarray(bg_masses, dtype=np.float64)

    active = b_m > 0.0
    if np.any(active):
        b_l_eff = b_l[active] + np.log(b_m[active]) + float(bg_gate_bias)
        b_v_eff = b_v[active]
    else:
        b_l_eff = np.empty((0,), dtype=np.float64)
        b_v_eff = np.empty((0, r_v.shape[-1]), dtype=np.float64)

    all_logits_list = [r_l, b_l_eff]
    if attn_sink_logit is not None:
        all_logits_list.append(np.array([float(attn_sink_logit)], dtype=np.float64))
    max_logit = float(np.max(np.concatenate(all_logits_list)))

    w_raw = np.exp(r_l - max_logit)
    w_bg = np.exp(b_l_eff - max_logit) if b_l_eff.size > 0 else np.empty((0,), dtype=np.float64)
    w_sink = math.exp(float(attn_sink_logit) - max_logit) if attn_sink_logit is not None else 0.0

    denom = float(np.sum(w_raw) + np.sum(w_bg) + w_sink)
    out = (w_raw @ r_v) + (w_bg @ b_v_eff if b_l_eff.size > 0 else 0.0)
    return out / denom, (w_sink / denom)


def compute_attn_sink_nope_dc_shift(
    q_nope: np.ndarray,
    mu_k_nope: np.ndarray,
    head_dim: int,
) -> float:
    """Compute exact NoPE DC Softmax shift c_q = <q_nope, mu_k_nope> / sqrt(d) (Turn 6A).

    When DeepSeek-V4.1 MLA strips the constant NoPE DC centroid `mu_k_nope` from all keys,
    every raw & compressed logit shifts by `-c_q`. Shifting the native learned `attn_sink`
    logit `s_l -> s_l - c_q` makes the merged Softmax 100% invariant (exact zero drift!).
    """
    qn = np.asarray(q_nope, dtype=np.float64)
    mn = np.asarray(mu_k_nope, dtype=np.float64)
    return float(np.dot(qn, mn) / math.sqrt(float(head_dim)))


def apply_nope_dc_sink_shift(
    attn_sink_logit: float,
    q_nope: np.ndarray,
    mu_k_nope: np.ndarray,
    head_dim: int,
) -> float:
    """Return shifted attn_sink logit `s'_l = s_l - <q_nope, mu_k_nope>/sqrt(d)`."""
    return float(attn_sink_logit) - compute_attn_sink_nope_dc_shift(q_nope, mu_k_nope, head_dim)


def pigeonhole_parent_inclusion_exclusion(
    *,
    parent_state: dict[str, object],
    leaf_states: list[dict[str, object]],
    selected_keys_pre: np.ndarray,
    selected_values: np.ndarray,
    selected_positions: np.ndarray,
    selected_alphas: np.ndarray,
    mu_k: np.ndarray,
    spec: RoPESpec,
    tau_unpack: int = 32,
    omega: np.ndarray | None = None,
) -> tuple[str, list[ResidualBlockState]]:
    """Turn 6A Pigeonhole Inclusion-Exclusion for DeepSeek-V4.1 Sparse Indexer + Semigroup Parents.

    Given `r_P = len(selected_positions)` sparse top-k tokens hitting parent P:
      - r_P == 0: keep parent untouched (O(1), 0 leaf unpacks).
      - 0 < r_P < tau_unpack (default 32): exact O(r_P) direct subtraction on parent (stays 2 slots!).
      - r_P >= tau_unpack: unpack parent to G leaves and run exact per-leaf subtraction.
    Guarantees exact total mass `r_P + sum(m1_res + m2_res) == parent_mass` with zero double-counting.
    """
    r_p = int(len(selected_positions))
    if r_p == 0:
        res = subtract_selected_tokens_from_block(
            m1=float(parent_state["m1"]),  # type: ignore[arg-type]
            m2=float(parent_state["m2"]),  # type: ignore[arg-type]
            k1_rel=parent_state["k1_rel"],  # type: ignore[arg-type]
            v1=parent_state["v1"],  # type: ignore[arg-type]
            psi1_cos=parent_state["psi1_cos"],  # type: ignore[arg-type]
            psi1_sin=parent_state["psi1_sin"],  # type: ignore[arg-type]
            k2_rel=parent_state["k2_rel"],  # type: ignore[arg-type]
            v2=parent_state["v2"],  # type: ignore[arg-type]
            psi2_cos=parent_state["psi2_cos"],  # type: ignore[arg-type]
            psi2_sin=parent_state["psi2_sin"],  # type: ignore[arg-type]
            p_bar=float(parent_state["p_bar"]),  # type: ignore[arg-type]
            selected_keys_pre=selected_keys_pre,
            selected_values=selected_values,
            selected_positions=selected_positions,
            selected_alphas=selected_alphas,
            mu_k=mu_k,
            spec=spec,
            omega=omega,
        )
        return "parent_intact", [res]

    if r_p < int(tau_unpack):
        res = subtract_selected_tokens_from_block(
            m1=float(parent_state["m1"]),  # type: ignore[arg-type]
            m2=float(parent_state["m2"]),  # type: ignore[arg-type]
            k1_rel=parent_state["k1_rel"],  # type: ignore[arg-type]
            v1=parent_state["v1"],  # type: ignore[arg-type]
            psi1_cos=parent_state["psi1_cos"],  # type: ignore[arg-type]
            psi1_sin=parent_state["psi1_sin"],  # type: ignore[arg-type]
            k2_rel=parent_state["k2_rel"],  # type: ignore[arg-type]
            v2=parent_state["v2"],  # type: ignore[arg-type]
            psi2_cos=parent_state["psi2_cos"],  # type: ignore[arg-type]
            psi2_sin=parent_state["psi2_sin"],  # type: ignore[arg-type]
            p_bar=float(parent_state["p_bar"]),  # type: ignore[arg-type]
            selected_keys_pre=selected_keys_pre,
            selected_values=selected_values,
            selected_positions=selected_positions,
            selected_alphas=selected_alphas,
            mu_k=mu_k,
            spec=spec,
            omega=omega,
        )
        return "parent_subtracted", [res]

    # Dense hit (r_P >= tau_unpack): unpack to leaves and subtract per leaf!
    pos_arr = np.asarray(selected_positions, dtype=np.int64)
    k_arr = np.asarray(selected_keys_pre, dtype=np.float64)
    v_arr = np.asarray(selected_values, dtype=np.float64)
    a_arr = np.asarray(selected_alphas, dtype=np.float64)
    out_leaves: list[ResidualBlockState] = []
    for lf in leaf_states:
        s0 = int(lf["start_pos"])  # type: ignore[arg-type]
        s1 = int(lf["end_pos"])  # type: ignore[arg-type]
        mask = (pos_arr >= s0) & (pos_arr <= s1)
        out_leaves.append(
            subtract_selected_tokens_from_block(
                m1=float(lf["m1"]),  # type: ignore[arg-type]
                m2=float(lf["m2"]),  # type: ignore[arg-type]
                k1_rel=lf["k1_rel"],  # type: ignore[arg-type]
                v1=lf["v1"],  # type: ignore[arg-type]
                psi1_cos=lf["psi1_cos"],  # type: ignore[arg-type]
                psi1_sin=lf["psi1_sin"],  # type: ignore[arg-type]
                k2_rel=lf["k2_rel"],  # type: ignore[arg-type]
                v2=lf["v2"],  # type: ignore[arg-type]
                psi2_cos=lf["psi2_cos"],  # type: ignore[arg-type]
                psi2_sin=lf["psi2_sin"],  # type: ignore[arg-type]
                p_bar=float(lf["p_bar"]),  # type: ignore[arg-type]
                selected_keys_pre=k_arr[mask],
                selected_values=v_arr[mask],
                selected_positions=pos_arr[mask],
                selected_alphas=a_arr[mask],
                mu_k=mu_k,
                spec=spec,
                omega=omega,
            )
        )
    return "unpacked_leaves", out_leaves

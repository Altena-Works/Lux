"""Reference FP64 Online-Softmax Ragged Attention for bit-accurate Full-KV vs PHOTON-R comparison."""

from __future__ import annotations

import math
import numpy as np

from photon_r.core.rope_dc import apply_rope_partial, reconstruct_separated_dc_dot, yarn_frequencies
from photon_r.engine.page_table import TIER_RAW, RaggedKVPageTable, unpack_page_descriptor


def full_kv_attention_reference(
    q_pre: np.ndarray,
    t: int,
    all_keys_pre: np.ndarray,
    all_values: np.ndarray,
    positions: np.ndarray,
    page_table: RaggedKVPageTable,
    attn_sink_logits: np.ndarray | None = None,
) -> np.ndarray:
    """Exact Full-KV GQA attention reference for single query step t.

    Args:
        q_pre: (n_q_heads, head_dim) pre-RoPE query.
        t: Current query position.
        all_keys_pre: (n_kv_heads, T, head_dim) pre-RoPE keys.
        all_values: (n_kv_heads, T, head_dim) values.
        positions: (T,) integer positions.
        page_table: Supplies RoPESpec & GQA layout.
        attn_sink_logits: Optional (n_q_heads,) learned sink scalars (DeepSeek-V4.1).

    Returns:
        Attention output of shape (n_q_heads, head_dim).
    """
    q64 = np.asarray(q_pre, dtype=np.float64)
    n_q = q64.shape[0]
    n_kv = all_keys_pre.shape[0]
    group = n_q // n_kv
    spec = page_table.spec
    omega = yarn_frequencies(spec)
    inv_sqrt_d = 1.0 / math.sqrt(float(spec.head_dim))

    q_rot = apply_rope_partial(q64, float(t), spec, omega=omega)
    k_rot = apply_rope_partial(all_keys_pre, positions[None, :], spec, omega=omega)

    out = np.zeros((n_q, spec.head_dim), dtype=np.float64)
    for hq in range(n_q):
        hkv = hq // group
        logits = (k_rot[hkv] @ q_rot[hq]) * inv_sqrt_d  # (T,)
        if attn_sink_logits is not None:
            sink_l = float(attn_sink_logits[hq])
            m = max(float(np.max(logits)), sink_l)
            w = np.exp(logits - m)
            denom = float(np.sum(w)) + math.exp(sink_l - m)
        else:
            m = float(np.max(logits))
            w = np.exp(logits - m)
            denom = float(np.sum(w))
        out[hq] = (w @ all_values[hkv]) / denom
    return out


def ragged_photon_attention_reference(
    q_pre: np.ndarray,
    t: int,
    page_table: RaggedKVPageTable,
    delta_tier_bias: np.ndarray | None = None,
    attn_sink_logits: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[int, float]]:
    """Exact FP64 Ragged Attention over Sink + Mixed-Tier Page Table + Staging Tail.

    Adds log(m_{b,r}) + delta_{h_q}(tier) strictly BEFORE the max reduction.
    Also returns per-compressed-block max attention weight across heads for the Circuit Breaker.
    """
    q64 = np.asarray(q_pre, dtype=np.float64)
    n_q = q64.shape[0]
    n_kv = page_table.num_kv_heads
    group = n_q // n_kv
    spec = page_table.spec
    omega = yarn_frequencies(spec)
    inv_sqrt_d = 1.0 / math.sqrt(float(spec.head_dim))

    q_rot = apply_rope_partial(q64, float(t), spec, omega=omega)
    sink_k, sink_v, sink_pos = page_table.get_sink_raw()
    tail_k, tail_v, tail_pos = page_table.get_tail_raw()

    out = np.zeros((n_q, spec.head_dim), dtype=np.float64)
    comp_block_max_attn: dict[int, float] = {}

    for hq in range(n_q):
        hkv = hq // group
        logits_parts: list[np.ndarray] = []
        values_parts: list[np.ndarray] = []
        comp_ranges: list[tuple[int, int, int]] = []  # (bid, start_idx, end_idx)
        cursor = 0

        # 1. Pinned Sink (Raw)
        if sink_pos.size > 0:
            sk_rot = apply_rope_partial(sink_k[hkv], sink_pos, spec, omega=omega)
            l_s = (sk_rot @ q_rot[hq]) * inv_sqrt_d
            logits_parts.append(l_s)
            values_parts.append(sink_v[hkv])
            cursor += l_s.size

        # 2. Closed blocks via 64-bit atomic page descriptors
        for bid, desc in enumerate(page_table.descriptors):
            phys_id, tier, _, _ = unpack_page_descriptor(desc)
            if tier == TIER_RAW:
                raw = page_table.raw_backing[phys_id]
                rk_rot = apply_rope_partial(raw.keys_pre[hkv], raw.positions, spec, omega=omega)
                l_r = (rk_rot @ q_rot[hq]) * inv_sqrt_d
                logits_parts.append(l_r)
                values_parts.append(raw.values[hkv])
                cursor += l_r.size
            else:
                rec = page_table.compressed_tier2[phys_id]
                bias_t = float(delta_tier_bias[hq, tier]) if delta_tier_bias is not None else 0.0
                # Slot 1
                dot1 = reconstruct_separated_dc_dot(
                    q64[hq],
                    float(t),
                    rec.k1_rel[hkv],
                    rec.p_bar,
                    page_table.mu_k[hkv],
                    rec.psi1_cos[hkv],
                    rec.psi1_sin[hkv],
                    spec,
                    omega=omega,
                )
                l1 = float(dot1) * inv_sqrt_d + math.log(float(rec.m1[hkv])) + bias_t
                if rec.dual_slot and rec.k2_rel is not None and rec.m2 is not None and rec.v2 is not None:
                    dot2 = reconstruct_separated_dc_dot(
                        q64[hq],
                        float(t),
                        rec.k2_rel[hkv],
                        rec.p_bar,
                        page_table.mu_k[hkv],
                        rec.psi2_cos[hkv],  # type: ignore[index]
                        rec.psi2_sin[hkv],  # type: ignore[index]
                        spec,
                        omega=omega,
                    )
                    l2 = float(dot2) * inv_sqrt_d + math.log(float(rec.m2[hkv])) + bias_t
                    logits_parts.append(np.array([l1, l2], dtype=np.float64))
                    values_parts.append(np.stack([rec.v1[hkv], rec.v2[hkv]], axis=0))
                    comp_ranges.append((bid, cursor, cursor + 2))
                    cursor += 2
                else:
                    logits_parts.append(np.array([l1], dtype=np.float64))
                    values_parts.append(rec.v1[hkv : hkv + 1])
                    comp_ranges.append((bid, cursor, cursor + 1))
                    cursor += 1

        # 3. Tier-0 Staging Tail (Raw)
        if tail_pos.size > 0:
            tk_rot = apply_rope_partial(tail_k[hkv], tail_pos, spec, omega=omega)
            l_t = (tk_rot @ q_rot[hq]) * inv_sqrt_d
            logits_parts.append(l_t)
            values_parts.append(tail_v[hkv])
            cursor += l_t.size

        all_l = np.concatenate(logits_parts, axis=0)
        all_v = np.concatenate(values_parts, axis=0)

        # Online-safe FP64 max reduction (initialized with attn_sink if present)
        if attn_sink_logits is not None:
            sink_l = float(attn_sink_logits[hq])
            m = max(float(np.max(all_l)), sink_l)
            w = np.exp(all_l - m)
            denom = float(np.sum(w)) + math.exp(sink_l - m)
        else:
            m = float(np.max(all_l))
            w = np.exp(all_l - m)
            denom = float(np.sum(w))

        probs = w / denom
        out[hq] = probs @ all_v
        for bid, i0, i1 in comp_ranges:
            w_slot_max = float(np.max(probs[i0:i1]))
            if w_slot_max > comp_block_max_attn.get(bid, 0.0):
                comp_block_max_attn[bid] = w_slot_max

    return out, comp_block_max_attn

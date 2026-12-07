"""CPU-only mathematical verification suite proving all Carbon Math Theorist invariants."""

from __future__ import annotations

import math
import numpy as np
import pytest

from photon_r.core.byte_engram import (
    ByteEngramIndex,
    poly_hash_utf8,
    theoretical_step_fpr_upper_bound,
)
from photon_r.core.convex_guard import (
    assemble_effective_post_rope_key,
    audit_breaker_margin,
    compress_key_convex_post_rope,
    compress_mla_joint_convex,
)
from photon_r.core.dual_slot import (
    compute_dual_slot_weights,
    exact_lse_error_dual_slot,
    hard_one_peak_weights,
)
from photon_r.core.inclusion_exclusion import (
    merge_sparse_and_background_attention,
    subtract_selected_tokens_from_block,
)
from photon_r.core.rope_dc import (
    RoPESpec,
    apply_rope_partial,
    compose_relative_blocks,
    compress_relative_phase_key,
    dc_filter_matrix,
    dirichlet_kernel,
    reconstruct_separated_dc_dot,
    yarn_frequencies,
)
from photon_r.core.t2mlr import T2MLRBridgeFP32, sinkhorn_knopp
from photon_r.core.water_filling import solve_water_filling


def test_dual_slot_mass_conservation_and_non_negativity() -> None:
    """Prove m1 + m2 == C_b and alpha in [0, 1] including pathological (0.9, 0.1) case."""
    # Case where Shannon exp(H) breaks (alpha > 1), but Min-Entropy stays strictly in [0, 1]
    logits_pathological = np.log(np.array([0.9, 0.1]))
    dsw = compute_dual_slot_weights(logits_pathological)
    assert np.all((dsw.alpha >= 0.0) & (dsw.alpha <= 1.0))
    assert np.isclose(dsw.m1 + dsw.m2, 2.0, atol=1e-12)
    assert np.isclose(np.sum(dsw.p1), 1.0, atol=1e-12)
    assert np.isclose(np.sum(dsw.p2), 1.0, atol=1e-12)

    # Batch of random blocks C_b = 16 and C_b = 32 across extreme temperatures
    rng = np.random.default_rng(7)
    for c_b in (4, 16, 32):
        logits = rng.standard_normal((50, c_b)) * 5.0
        w = compute_dual_slot_weights(logits, tau=0.5)
        assert np.all((w.alpha >= 0.0) & (w.alpha <= 1.0))
        assert np.allclose(w.m1 + w.m2, float(c_b), atol=1e-11)
        assert np.all((w.m1 >= 1.0 - 1e-12) & (w.m1 <= c_b - 1.0 + 1e-12))
        assert np.all((w.m2 >= 1.0 - 1e-12) & (w.m2 <= c_b - 1.0 + 1e-12))
        assert np.allclose(np.sum(w.p1, axis=-1), 1.0, atol=1e-11)
        assert np.allclose(np.sum(w.p2, axis=-1), 1.0, atol=1e-11)


def test_dual_slot_eliminates_needle_lse_collapse() -> None:
    """Single spike M=15 in C_b=16: 1-slot loses ~11.3 nats, Dual-Slot loses < 1e-5 nats."""
    c_b = 16
    s_exact = np.zeros(c_b, dtype=np.float64)
    s_exact[5] = 15.0

    # 1-slot naive mean + log(16)
    s_bar = float(np.mean(s_exact))
    lse_exact = math.log(math.exp(15.0) + (c_b - 1))
    lse_1slot = s_bar + math.log(c_b)
    err_1slot = lse_exact - lse_1slot
    assert err_1slot > 11.0  # Catastrophic under-estimation

    # Dual-Slot hard 1-peak
    dsw, peak_u8 = hard_one_peak_weights(s_exact)
    assert int(peak_u8) == 5
    s1 = float(dsw.p1 @ s_exact)
    s2 = float(dsw.p2 @ s_exact)
    err_2slot = float(exact_lse_error_dual_slot(s_exact, s1, s2, dsw.m1, dsw.m2))
    assert abs(err_2slot) < 1e-12


def test_deepseek_v41_yarn_dirichlet_numerical_boundaries() -> None:
    """Verify Carbon Math Theorist's exact Dirichlet aliasing numbers for DeepSeek-V4.1."""
    # Main RoPE (L20..L39): rope_theta=10000, factor=16, original_max=65536, d_rope=64
    spec_main = RoPESpec(
        head_dim=576,
        rotary_dim=64,
        rope_theta=10_000.0,
        yarn_factor=16.0,
        yarn_original_max_pos=65_536,
        yarn_beta_fast=32.0,
        yarn_beta_slow=1.0,
    )
    omega = yarn_frequencies(spec_main)
    d16 = dirichlet_kernel(omega, block_size=16)
    # m=1,2,3 are phase-inverted at C_b=16; m=2 is ~ -0.2201
    assert d16[1] < 0.0
    assert abs(d16[2] - (-0.2201)) < 0.002
    assert d16[3] < 0.0
    # YaRN ramp band m >= 21 is distortion-free (D > 0.9999)
    assert np.all(d16[21:] > 0.9999)

    # Compressed KV source layers (L2..L19): compress_rope_theta=160000, C_slot=8
    spec_comp = RoPESpec(head_dim=576, rotary_dim=64, rope_theta=160_000.0)
    d8 = dirichlet_kernel(yarn_frequencies(spec_comp), block_size=8)
    assert abs(d8[0] - (-0.1973)) < 0.002
    assert np.all(d8[3:] > 0.74)


def test_relative_phase_semigroup_and_exact_separated_dc() -> None:
    """Prove Delta_DC == 0 and exact parent-child semigroup composition for Qwen3.5 & DS4.1."""
    rng = np.random.default_rng(123)
    for spec in (
        RoPESpec(head_dim=256, rotary_dim=64, rope_theta=1_000_000.0),  # Qwen3.5-4B
        RoPESpec(head_dim=576, rotary_dim=64, rope_theta=10_000.0, yarn_factor=16.0, yarn_original_max_pos=65_536),
    ):
        omega = yarn_frequencies(spec)
        # Giant DC mean-cone (||mu|| >> ||delta||)
        mu_k = rng.standard_normal(spec.head_dim) * 20.0
        raw_k = mu_k[None, :] + rng.standard_normal((16, spec.head_dim)) * 0.5
        positions = np.arange(1000, 1016, dtype=np.float64)
        w_unif = np.full(16, 1.0 / 16.0, dtype=np.float64)

        # 1. Exact semigroup composition: 4 children of size 4 -> 1 parent of size 16
        child_k_rels = []
        child_centers = []
        for g in range(4):
            sub_k = raw_k[4 * g : 4 * (g + 1)]
            sub_p = positions[4 * g : 4 * (g + 1)]
            ck, cc = compress_relative_phase_key(sub_k, sub_p, np.full(4, 0.25), mu_k, spec, omega=omega)
            child_k_rels.append(ck)
            child_centers.append(cc)
        parent_k_rel, parent_center = compose_relative_blocks(
            np.stack(child_k_rels, axis=0),
            np.array(child_centers),
            np.full(4, 4.0),
            spec,
            omega=omega,
        )
        direct_k_rel, direct_center = compress_relative_phase_key(
            raw_k, positions, w_unif, mu_k, spec, omega=omega
        )
        assert abs(parent_center - direct_center) < 1e-12
        assert np.max(np.abs(parent_k_rel - direct_k_rel)) < 1e-12

        # 2. Exact separated DC dot product vs naive pre-addition of mu_k
        q_pre = rng.standard_normal(spec.head_dim)
        t = 12345.0
        q_rot = apply_rope_partial(q_pre, t, spec, omega=omega)
        k_rot_all = apply_rope_partial(raw_k, positions, spec, omega=omega)
        exact_avg_dot = float(np.mean(k_rot_all @ q_rot))

        psi_c, psi_s = dc_filter_matrix(positions, w_unif, direct_center, spec, omega=omega)
        sep_dot = float(
            reconstruct_separated_dc_dot(
                q_pre, t, direct_k_rel, direct_center, mu_k, psi_c, psi_s, spec, omega=omega
            )
        )
        assert abs(sep_dot - exact_avg_dot) < 1e-10

        # Prove naive pre-addition of mu_k before R(p_bar) produces huge DC aliasing error
        naive_k = apply_rope_partial(direct_k_rel + mu_k, direct_center, spec, omega=omega)
        naive_err = abs(float(q_rot @ naive_k) - exact_avg_dot)
        assert naive_err > 1.0  # Giant DC cone revival!


def test_convex_hull_zero_breaker_and_mla_64_head_simultaneous() -> None:
    """Prove 0.00% Breaker Spike across 5,000 adversarial+random queries for GQA & DS4.1 MLA."""
    rng = np.random.default_rng(99)
    spec = RoPESpec(head_dim=256, rotary_dim=64, rope_theta=1_000_000.0)
    omega = yarn_frequencies(spec)
    mu_k = rng.standard_normal(spec.head_dim) * 5.0
    keys_pre = mu_k[None, :] + rng.standard_normal((16, spec.head_dim))
    positions = np.arange(500, 516, dtype=np.float64)
    w = rng.dirichlet(np.ones(16))

    k_rel, psi_c, psi_s, p_bar = compress_key_convex_post_rope(
        keys_pre, positions, w, mu_k, spec, omega=omega
    )
    k_eff = assemble_effective_post_rope_key(k_rel, psi_c, psi_s, mu_k, p_bar, spec, omega=omega)
    k_raw_post = apply_rope_partial(keys_pre, positions, spec, omega=omega)

    # Test 5,000 random + adversarial queries aligned directly with k_eff
    q_rand = rng.standard_normal((5000, spec.head_dim)) * 10.0
    q_adv = np.vstack([q_rand, k_eff[None, :] * 50.0, -k_eff[None, :] * 50.0])
    max_excess, viol_rate = audit_breaker_margin(q_adv, k_raw_post, k_eff)
    assert max_excess <= 1e-9
    assert viol_rate == 0.0

    # DeepSeek-V4.1 MLA joint convex compression: 1 shared compression -> ALL 64 heads zero-breaker!
    d_c, d_r, n_heads = 64, 16, 64  # scaled d_c/d_r for fast CPU test, full 64 heads
    spec_kr = RoPESpec(head_dim=d_r, rotary_dim=d_r, rope_theta=10_000.0)
    c_kv = rng.standard_normal((16, d_c))
    k_r = rng.standard_normal((16, d_r))
    mu_c = np.mean(c_kv, axis=0)
    mu_kr = np.mean(k_r, axis=0)
    c_rel, kr_rel, pc, ps, pb = compress_mla_joint_convex(
        c_kv, k_r, positions, w, mu_c, mu_kr, spec_kr
    )
    kr_eff = assemble_effective_post_rope_key(kr_rel, pc, ps, mu_kr, pb, spec_kr)
    kr_raw_post = apply_rope_partial(k_r, positions, spec_kr)
    c_eff = c_rel + mu_c

    # Project through 64 independent head matrices W_UK^{(h)}
    for _ in range(n_heads):
        w_uk = rng.standard_normal((d_c, 32))
        k_head_raw = np.concatenate([c_kv @ w_uk, kr_raw_post], axis=-1)
        k_head_eff = np.concatenate([c_eff @ w_uk, kr_eff], axis=-1)
        q_h = rng.standard_normal((128, 32 + d_r)) * 5.0
        exc, vr = audit_breaker_margin(q_h, k_head_raw, k_head_eff)
        assert exc <= 1e-9 and vr == 0.0


def test_byte_engram_tokenizer_agnostic_exact_recall_and_fpr() -> None:
    """Prove UTF-8 Byte-Engram invariance, 100% bilingual needle recall, and 1M FPR bound."""
    # Tokenizer-agnostic hash identity regardless of string segmentation
    s = "拠点-0042-アルファ ERR_0x9F4B"
    assert poly_hash_utf8(s.encode("utf-8")) == poly_hash_utf8(
        b"".join(part.encode("utf-8") for part in ["拠点", "-0042-", "アルファ ", "ERR_0x9F4B"])
    )

    # Index 500 blocks with bilingual exact needles buried inside
    idx = ByteEngramIndex(window_sizes=(8, 16), winnow_stride=2)
    for bid in range(500):
        idx.add_block(bid, f"background text block number {bid} with routine logs and filler content.")
    idx.add_block(137, "Critical token: 拠点-0042-アルファ has passcode JP-9F4B2C-8812.")
    idx.add_block(412, "def compute_eigen_residual_991(x): return x * 0.125")
    idx.seal()

    hits_ja = idx.query_scores("拠点-0042-アルファ の passcode は？", top_k=3)
    assert next(iter(hits_ja)) == 137

    hits_code = idx.query_scores("Where is compute_eigen_residual_991 defined?", top_k=3)
    assert next(iter(hits_code)) == 412

    # Unseen random query yields 0 false positives
    hits_none = idx.query_scores("ZXQ-UNSEEN-TOKEN-999999999-QWERTY")
    assert len(hits_none) == 0

    # Verify theoretical 1M-token FPR bound with 40-bit tag check is well below 1%
    fpr_1m = theoretical_step_fpr_upper_bound(
        num_windows=5_000_000, window_size=16, num_probes=32, fingerprint_bits=40
    )
    assert fpr_1m < 0.001


def test_kkt_water_filling_unifies_needle_and_global_summary() -> None:
    """Prove same VRAM budget auto-selects Tier-0 for Needle and Tier-1 for Global Summary."""
    n_blocks = 128
    budget = 20.0  # Tier-0 equivalent units

    # 1. Sharp Needle scores -> top blocks promoted to Tier 0 (Raw)
    scores_needle = np.full(n_blocks, 0.05, dtype=np.float64)
    scores_needle[[10, 50, 90, 120]] = 50.0
    alloc_needle = solve_water_filling(scores_needle, budget_vram=budget)
    assert alloc_needle.total_cost <= budget + 1e-9
    assert np.all(alloc_needle.tiers[[10, 50, 90, 120]] == 0)

    # 2. Flat Global Summary scores -> zero Tier-0 spikes, broad Tier-1 (1/4) coverage!
    scores_flat = np.full(n_blocks, 1.0, dtype=np.float64)
    alloc_flat = solve_water_filling(scores_flat, budget_vram=budget)
    assert alloc_flat.total_cost <= budget + 1e-9
    assert int(np.sum(alloc_flat.tiers == 0)) == 0
    assert int(np.sum(alloc_flat.tiers == 1)) >= 40  # Broad Tier-1 promotion!

    # 3. Smooth eps > 0 with Global Prior also respects budget
    alloc_smooth = solve_water_filling(
        scores_needle,
        budget_vram=budget,
        eps=0.1,
        global_prior=(0.05, 0.15, 0.40, 0.40),
        beta_prior=0.5,
    )
    assert alloc_smooth.total_cost <= budget + 1e-6


def test_t2mlr_fp32_lyapunov_boundedness_over_long_horizon() -> None:
    """Prove ||M_t||_2 <= 1, ||A_t||_2 < 1, and strict Lyapunov boundedness over 5,000 spike steps."""
    bridge = T2MLRBridgeFP32(hidden_size=64, num_streams=4, h_min=8.0, h_max=4096.0)
    # Check FP32 decays are strictly < 1 even at H=4096 (where BF16 freezes to 1.0!)
    assert bridge.betas.dtype == np.float32
    assert np.all(bridge.betas < 1.0)
    assert bridge.max_beta < 1.0

    # Check near-identity injection at initialization (gate_bias = -7.0 -> sigmoid ~ 0.00091)
    h0 = np.ones(64, dtype=np.float32)
    assert np.max(np.abs(bridge.inject(h0) - h0)) < 1e-6

    rng = np.random.default_rng(2026)
    bound = bridge.theoretical_state_norm_bound()
    for step in range(5000):
        # Time-varying Sinkhorn mixing matrix + occasional 100x norm spikes
        delta_m = rng.standard_normal((4, 4)).astype(np.float32) * 0.5
        if step % 100 == 0:
            m_t = bridge.mixing_matrix(delta_m)
            assert np.linalg.norm(m_t, ord=2) <= 1.0 + 1e-5
            assert np.linalg.norm(bridge.transition_matrix(delta_m), ord=2) <= bridge.max_beta + 1e-5
        scale = 100.0 if step % 250 == 0 else 1.0
        h_end = (rng.standard_normal(64) * scale).astype(np.float32)
        state = bridge.update(h_end, delta_mix_logits=delta_m)
        assert np.all(np.isfinite(state))
        assert float(np.linalg.norm(state, ord="fro")) <= bound + 1e-3


def test_inclusion_exclusion_zero_double_count_and_attn_sink() -> None:
    """Prove |W_t| + |S_t| + sum(m_res) == t + 1 and exact linear subtraction for DS4.1."""
    rng = np.random.default_rng(314)
    spec = RoPESpec(head_dim=64, rotary_dim=32, rope_theta=10_000.0)
    omega = yarn_frequencies(spec)
    c_b = 16
    mu_k = rng.standard_normal(spec.head_dim) * 3.0
    keys_pre = mu_k[None, :] + rng.standard_normal((c_b, spec.head_dim))
    values = rng.standard_normal((c_b, spec.head_dim))
    positions = np.arange(100, 100 + c_b, dtype=np.float64)

    dsw, _ = hard_one_peak_weights(np.linalg.norm(keys_pre - mu_k, axis=-1))
    k1_rel, p1_c, p1_s, p_bar = compress_key_convex_post_rope(
        keys_pre, positions, dsw.p1, mu_k, spec, omega=omega
    )
    k2_rel, p2_c, p2_s, _ = compress_key_convex_post_rope(
        keys_pre, positions, dsw.p2, mu_k, spec, p_bar=p_bar, omega=omega
    )
    v1 = dsw.p1 @ values
    v2 = dsw.p2 @ values

    # Case 1: Partial overlap (4 tokens including the peak token are selected by index_topk)
    peak_idx = int(np.argmax(dsw.alpha))
    sel_idx = np.array(sorted({peak_idx, 0, 3, 11}), dtype=np.int64)
    res = subtract_selected_tokens_from_block(
        m1=float(dsw.m1),
        m2=float(dsw.m2),
        k1_rel=k1_rel,
        v1=v1,
        psi1_cos=p1_c,
        psi1_sin=p1_s,
        k2_rel=k2_rel,
        v2=v2,
        psi2_cos=p2_c,
        psi2_sin=p2_s,
        p_bar=p_bar,
        selected_keys_pre=keys_pre[sel_idx],
        selected_values=values[sel_idx],
        selected_positions=positions[sel_idx],
        selected_alphas=dsw.alpha[sel_idx],
        mu_k=mu_k,
        spec=spec,
        omega=omega,
    )
    # Peak token was selected -> slot 2 disabled (m2_res == 0), total mass strictly conserved!
    assert res.m2_res == 0.0
    assert res.k2_rel_res is None
    assert abs((len(sel_idx) + res.m1_res + res.m2_res) - float(c_b)) < 1e-12

    # Residual slot 1 equals exact average of the remaining (C_b - 4) unselected tokens!
    unsel_mask = np.ones(c_b, dtype=bool)
    unsel_mask[sel_idx] = False
    v_unsel_exact = np.mean(values[unsel_mask], axis=0)
    assert res.v1_res is not None
    assert np.max(np.abs(res.v1_res - v_unsel_exact)) < 1e-12

    # Case 2: All C_b tokens selected -> both residual slots strictly disabled (0 double-count)
    all_idx = np.arange(c_b, dtype=np.int64)
    res_empty = subtract_selected_tokens_from_block(
        m1=float(dsw.m1),
        m2=float(dsw.m2),
        k1_rel=k1_rel,
        v1=v1,
        psi1_cos=p1_c,
        psi1_sin=p1_s,
        k2_rel=k2_rel,
        v2=v2,
        psi2_cos=p2_c,
        psi2_sin=p2_s,
        p_bar=p_bar,
        selected_keys_pre=keys_pre[all_idx],
        selected_values=values[all_idx],
        selected_positions=positions[all_idx],
        selected_alphas=dsw.alpha[all_idx],
        mu_k=mu_k,
        spec=spec,
        omega=omega,
    )
    assert res_empty.m1_res == 0.0 and res_empty.m2_res == 0.0

    # Case 3: Merged Softmax with attn_sink shrinks output when attn_sink dominates
    out_nosink, sink_w0 = merge_sparse_and_background_attention(
        raw_logits=np.array([0.0]),
        raw_values=np.array([[1.0, 2.0]]),
        bg_logits=np.array([0.0]),
        bg_values=np.array([[1.0, 2.0]]),
        bg_masses=np.array([15.0]),
        attn_sink_logit=None,
    )
    assert sink_w0 == 0.0 and np.allclose(out_nosink, [1.0, 2.0])

    out_sink, sink_w = merge_sparse_and_background_attention(
        raw_logits=np.array([0.0]),
        raw_values=np.array([[1.0, 2.0]]),
        bg_logits=np.array([0.0]),
        bg_values=np.array([[1.0, 2.0]]),
        bg_masses=np.array([15.0]),
        attn_sink_logit=10.0,
    )
    assert sink_w > 0.999
    assert np.linalg.norm(out_sink) < 0.01

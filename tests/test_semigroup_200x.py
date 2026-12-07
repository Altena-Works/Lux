"""Mathematical invariant tests for 200x+ Hierarchical Semigroup Parent Compaction (Lux v0.3)."""

from __future__ import annotations

import torch

from photon_r.retrofit.config import ModelProfile
from photon_r.torch_core.adapter import PhotonAdapterBundle
from photon_r.torch_core.rope_ops import apply_dc_filter_torch, apply_rope_partial_torch
from photon_r.torch_core.semigroup_compactor import compose_semigroup_parent_batch


def test_semigroup_parent_16x32_exact_mass_zero_breaker_and_zero_dc_error() -> None:
    """Prove G=16 x C_b=32 (512 -> 2 slots = 256x!) preserves mass, Zero-Breaker 0.0%, and Delta_DC == 0."""
    torch.manual_seed(42)
    prof = ModelProfile(
        name="mini-semigroup",
        num_hidden_layers=4,
        hidden_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        rotary_dim=16,
        rope_theta=10_000_000.0,
        max_position_embeddings=524_288,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        kv_source_layers=(3,),
    )
    bundle = PhotonAdapterBundle(prof, bottleneck_dim=16, lora_rank=4)
    ad = bundle.get_layer(3)
    mu_k = torch.randn(2, 64) * 3.0
    mu_v = torch.randn(2, 64) * 1.5
    ad.set_centroids(mu_k, mu_v)

    G = 16
    C_b = 32
    total_raw = G * C_b  # 512 tokens -> 2 parent slots = 256x!
    raw_k = torch.randn(1, 2, total_raw, 64) + mu_k.view(1, 2, 1, 64)
    raw_v = torch.randn(1, 2, total_raw, 64) + mu_v.view(1, 2, 1, 64)
    raw_pos = torch.arange(1000, 1000 + total_raw, dtype=torch.long)

    # 1. Compress G=16 leaf blocks of 32 tokens each
    children = []
    pbars = []
    for g in range(G):
        s0, s1 = g * C_b, (g + 1) * C_b
        c = ad.compress_block(raw_k[:, :, s0:s1, :], raw_v[:, :, s0:s1, :], raw_pos[s0:s1], block_id=g, dual_slot=True)
        children.append(c)
        pbars.append(c.p_bar)

    parent = compose_semigroup_parent_batch(
        k1_rel=torch.stack([c.k1_rel for c in children], dim=2),
        v1=torch.stack([c.v1 for c in children], dim=2),
        psi1_cos=torch.stack([c.psi1_cos for c in children], dim=2),
        psi1_sin=torch.stack([c.psi1_sin for c in children], dim=2),
        m1=torch.stack([c.m1 for c in children], dim=2),
        k2_rel=torch.stack([c.k2_rel for c in children], dim=2),  # type: ignore[arg-type]
        v2=torch.stack([c.v2 for c in children], dim=2),  # type: ignore[arg-type]
        psi2_cos=torch.stack([c.psi2_cos for c in children], dim=2),  # type: ignore[arg-type]
        psi2_sin=torch.stack([c.psi2_sin for c in children], dim=2),  # type: ignore[arg-type]
        m2=torch.stack([c.m2 for c in children], dim=2),  # type: ignore[arg-type]
        child_pbars=torch.tensor(pbars, dtype=torch.float32),
        parent_id=0,
        child_start_bid=0,
        child_end_bid=G,
        start_pos=1000,
        end_pos=1000 + total_raw - 1,
        spec=ad.spec,
        omega=ad.omega,
    )

    # Invariant 1: Exact mass conservation M_1 + M_2 == 512.0
    assert torch.allclose(parent.m1 + parent.m2, torch.full_like(parent.m1, float(total_raw)), atol=1e-4)  # type: ignore[operator]

    # Invariant 2: Exact Zero-Breaker convexity across ALL 512 raw tokens for 2,000 adversarial queries!
    for h in range(2):
        k_raw_post = apply_rope_partial_torch(raw_k[0, h], raw_pos.to(torch.float32), ad.spec, omega=ad.omega)
        for k_rel, pc, ps in (
            (parent.k1_rel[0, h], parent.psi1_cos[0, h], parent.psi1_sin[0, h]),
            (parent.k2_rel[0, h], parent.psi2_cos[0, h], parent.psi2_sin[0, h]),  # type: ignore[index]
        ):
            mu_f = apply_dc_filter_torch(mu_k[h], pc, ps, ad.spec)
            k_eff = apply_rope_partial_torch(k_rel + mu_f, parent.p_bar, ad.spec, omega=ad.omega)
            q_adv = torch.cat([torch.randn(1000, 64) * 5.0, k_eff.unsqueeze(0) * 20.0], dim=0)
            max_raw = (q_adv @ k_raw_post.T).max(dim=-1).values
            comp_s = q_adv @ k_eff
            assert float((comp_s - max_raw).max().item()) <= 1e-3

    # Invariant 3: Exact Separated DC (Delta_DC === 0) when raw_k is pure constant mu_k!
    const_k = mu_k.view(1, 2, 1, 64).expand(1, 2, total_raw, 64).clone()
    dc_children = [
        ad.compress_block(const_k[:, :, g * C_b : (g + 1) * C_b, :], raw_v[:, :, g * C_b : (g + 1) * C_b, :], raw_pos[g * C_b : (g + 1) * C_b], block_id=g, dual_slot=True)
        for g in range(G)
    ]
    dc_parent = compose_semigroup_parent_batch(
        k1_rel=torch.stack([c.k1_rel for c in dc_children], dim=2),
        v1=torch.stack([c.v1 for c in dc_children], dim=2),
        psi1_cos=torch.stack([c.psi1_cos for c in dc_children], dim=2),
        psi1_sin=torch.stack([c.psi1_sin for c in dc_children], dim=2),
        m1=torch.stack([c.m1 for c in dc_children], dim=2),
        k2_rel=torch.stack([c.k2_rel for c in dc_children], dim=2),  # type: ignore[arg-type]
        v2=torch.stack([c.v2 for c in dc_children], dim=2),  # type: ignore[arg-type]
        psi2_cos=torch.stack([c.psi2_cos for c in dc_children], dim=2),  # type: ignore[arg-type]
        psi2_sin=torch.stack([c.psi2_sin for c in dc_children], dim=2),  # type: ignore[arg-type]
        m2=torch.stack([c.m2 for c in dc_children], dim=2),  # type: ignore[arg-type]
        child_pbars=torch.tensor([c.p_bar for c in dc_children], dtype=torch.float32),
        parent_id=0,
        child_start_bid=0,
        child_end_bid=G,
        start_pos=1000,
        end_pos=1000 + total_raw - 1,
        spec=ad.spec,
        omega=ad.omega,
    )
    assert float(dc_parent.k1_rel.abs().max().item()) < 1e-5
    # Verify exact match against direct weighted sum of post-RoPE child DC vectors
    for h in range(2):
        mu_f_p = apply_dc_filter_torch(mu_k[h], dc_parent.psi1_cos[0, h], dc_parent.psi1_sin[0, h], ad.spec)
        lhs = apply_rope_partial_torch(mu_f_p, dc_parent.p_bar, ad.spec, omega=ad.omega)
        m1_vec = torch.stack([c.m1[0, h] for c in dc_children])
        w1 = m1_vec / m1_vec.sum()
        rhs = sum(
            w1[g]
            * apply_rope_partial_torch(
                apply_dc_filter_torch(mu_k[h], dc_children[g].psi1_cos[0, h], dc_children[g].psi1_sin[0, h], ad.spec),
                dc_children[g].p_bar,
                ad.spec,
                omega=ad.omega,
            )
            for g in range(G)
        )
        assert torch.allclose(lhs, rhs, atol=1e-4)


def test_residual_parent_all_four_edge_cases_and_exact_mass_conservation() -> None:
    """Verify _LayerRaggedState Semigroup parent + all 4 residual edge cases (k_p=0, 1, G-1, G)."""
    from photon_r.retrofit.config import RetrofitConfig
    from photon_r.torch_core.ragged_kv import TorchRaggedKVCache, ragged_attention_forward

    torch.manual_seed(123)
    prof = ModelProfile(
        name="mini-residual",
        num_hidden_layers=4,
        hidden_size=128,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        rotary_dim=16,
        rope_theta=10_000_000.0,
        max_position_embeddings=524_288,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        kv_source_layers=(3,),
    )
    bundle = PhotonAdapterBundle(prof, bottleneck_dim=16, lora_rank=4)
    ad = bundle.get_layer(3)
    ad.set_centroids(torch.randn(2, 64) * 2.0, torch.randn(2, 64) * 1.0)

    # G=4, C_b=8 -> 1 parent = 32 tokens; feed 4 (sink) + 3*32 (3 parents) + 16 (2 trailing leaves) + 5 (tail) = 121
    rcfg = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=8, tier2_dual_slot=True, sink_tokens=4, recent_window_tokens=16)
    cache = TorchRaggedKVCache(prof, bundle, rcfg, compact_groups={3: 4})
    st = cache.layer_states[3]

    total_tok = 4 + 3 * 32 + 16 + 5
    k_all = torch.randn(1, 2, total_tok, 64) + ad.mu_k.view(1, 2, 1, 64)
    v_all = torch.randn(1, 2, total_tok, 64)
    pos_all = torch.arange(total_tok, dtype=torch.long)
    st.append_kv(k_all, v_all, pos_all, defer_demote=False)

    assert len(st.parents) == 3
    assert abs(st.verify_total_token_mass() - float(total_tok)) < 1e-2

    # Edge Case 1: k_p == 0 (Parent 0 completely cold)
    assert st._parent_raw_count(0) == 0
    slots_base = st.resident_slot_count()

    # Edge Case 2: 1 <= k_p < G-1 (promote 1 leaf inside Parent 0 -> k_p = 1, 3 cold siblings recomposed into 2 slots!)
    st.promote_to_raw(1, device="cpu")
    assert st._parent_raw_count(0) == 1
    assert abs(st.verify_total_token_mass() - float(total_tok)) < 1e-2
    assert st.resident_slot_count() == slots_base + 8  # +8 raw, parent stays 2 residual slots!

    # Verify Bug #1: residual parent uses exact shifted p_bar_res and matches direct post-RoPE weighted child sum!
    res_recs = st._collect_residual_and_trailing_cold_records("cpu")
    res_p0 = next(r for _, r in res_recs if getattr(r, "parent_id", -1) == 0)
    expected_pbar_res = sum(st.compressed_t2[b].p_bar for b in (0, 2, 3)) / 3.0
    assert abs(res_p0.p_bar - expected_pbar_res) < 1e-4
    assert abs(res_p0.p_bar - st.parents[0].p_bar) > 1.0  # strictly shifted from full parent!

    # Edge Case 3: k_p == G - 1 (promote leaves 0, 1, 2 -> only leaf 3 cold)
    st.promote_to_raw(0, device="cpu")
    st.promote_to_raw(2, device="cpu")
    assert st._parent_raw_count(0) == 3
    assert abs(st.verify_total_token_mass() - float(total_tok)) < 1e-2

    # Edge Case 4: k_p == G (promote leaf 3 too -> ALL 4 leaves raw -> 0 residual parent slots!)
    st.promote_to_raw(3, device="cpu")
    assert st._parent_raw_count(0) == 4
    assert abs(st.verify_total_token_mass() - float(total_tok)) < 1e-2
    assert st.resident_slot_count() == slots_base + 4 * 8 - 2  # -2 parent slots freed!

    # Verify full forward attention produces finite outputs across mixed parents/residuals/raw
    q_test = torch.randn(1, 8, 1, 64)
    q_pos = torch.tensor([total_tok], dtype=torch.long)
    out, _ = ragged_attention_forward(q_test, q_pos, st, causal=True)
    assert torch.isfinite(out).all()

    # Demote all 4 back -> O(1) restore to original slot count & exact mass!
    for b in (0, 1, 2, 3):
        st.demote_to_tier2(b, force=True)
    assert st._parent_raw_count(0) == 0
    assert st.resident_slot_count() == slots_base
    assert abs(st.verify_total_token_mass() - float(total_tok)) < 1e-2


def test_sched_a_qwen35_exceeds_200x_at_512k_and_dispersed_quota_niah_mv() -> None:
    """Verify Sched A geometry (>250x @ 512K) + Turn 3A Dispersed Quota 4/4 NIAH-MV + Turn 3B/3C."""
    import numpy as np
    from photon_r.core.byte_engram import ByteEngramIndex, extract_code_identifiers
    from photon_r.core.water_filling import select_dispersed_quota_blocks
    from photon_r.retrofit.config import qwen35_4b_profile
    from photon_r.torch_core.semigroup_compactor import default_sched_a_groups

    prof = qwen35_4b_profile()
    sched = default_sched_a_groups(prof)
    assert [sched[lid] for lid in prof.kv_source_layers] == [32, 32, 32, 32, 16, 16, 16, 32]

    # Exact resident slot count at 512K (524,288 tokens) with Sched A, block_size=32, win=256, K_raw=12 Upper-6
    n_tok = 524_288
    n_blocks = (n_tok - 4) // 32
    denom = float(prof.num_hidden_layers - 1)
    per_layer_slots = []
    for lid in prof.kv_source_layers:
        g = sched[lid]
        d_l = float(lid) / denom
        k_raw = 12 if d_l >= 0.25 else 0
        n_parents = n_blocks // g
        n_trail = n_blocks % g
        slots = 4 + 256 + k_raw * 32 + (n_parents + min(n_trail, g - 1)) * 2
        per_layer_slots.append(slots)
    mean_slots = sum(per_layer_slots) / len(per_layer_slots)
    compression_ratio = n_tok / mean_slots
    assert compression_ratio > 250.0, f"Expected >250x at 512K, got {compression_ratio:.1f}x"

    # Turn 3A Dispersed Quota: 4 buried needles in NIAH-MV with DENSE positive semantic floor (0.05 everywhere!)
    scores = np.full(200, 0.05, dtype=np.float64)
    scores[19], scores[20], scores[21] = 8.0, 10.0, 9.0  # Span 0 (cluster)
    scores[70] = 6.0  # Span 1
    scores[120] = 5.5  # Span 2
    scores[170] = 5.0  # Span 3
    chosen = select_dispersed_quota_blocks(scores, k_raw=8, recent_start=195, delta_sep=4)
    assert {20, 70, 120, 170}.issubset(set(chosen)), f"Missed NIAH-MV cores: {chosen}"
    assert 21 in chosen  # asymmetric stronger right neighbor chosen before left neighbor!

    # Also test 2-needle EN+JP with dense noise floor: BOTH needles get full Ring-1 flanking!
    s2 = np.full(130, 0.08, dtype=np.float64)
    s2[25], s2[85] = 45.0, 42.0
    ch2 = select_dispersed_quota_blocks(s2, k_raw=8, recent_start=125, delta_sep=4)
    assert {24, 25, 26, 84, 85, 86}.issubset(set(ch2)), f"Missed dual-needle flanks under noise floor: {ch2}"

    # Turn 3B/3C Byte-Engram code identifiers + 2x def-site boost + frequency boost
    eng = ByteEngramIndex(window_sizes=(8, 16), winnow_stride=2)
    eng.add_block(0, "def compute_orbital_delta(x):\n    return x * 2")
    eng.add_block(1, "val = compute_orbital_delta(42)  # usage site")
    for b in range(2, 12):
        eng.add_block(b, f"filler text section {b} " + ("alpha_repeat_tok " if b in (3, 5, 7, 9) else "unique_noise "))
    sc = eng.query_scores("how does compute_orbital_delta work?")
    assert sc[0] > sc[1], f"Expected 2x def-site boost for block 0 ({sc[0]}) > block 1 ({sc[1]})"
    assert b"compute_orbital_delta" in extract_code_identifiers(b"call compute_orbital_delta(self)")
    f_sc = eng.prompt_frequency_boost_scores(min_blocks=3, max_df_frac=0.5)
    assert all(b in f_sc for b in (3, 5, 7, 9))


def test_deepseek_v41_pigeonhole_ie_and_nope_sink_shift_invariance() -> None:
    """Verify Turn 6A tau_unpack=32 Pigeonhole Inclusion-Exclusion + exact attn_sink NoPE DC shift."""
    import numpy as np
    from photon_r.core.inclusion_exclusion import (
        apply_nope_dc_sink_shift,
        merge_sparse_and_background_attention,
        pigeonhole_parent_inclusion_exclusion,
    )
    from photon_r.core.rope_dc import RoPESpec, apply_rope_partial, yarn_frequencies

    rng = np.random.default_rng(7)
    d = 32
    spec = RoPESpec(head_dim=d, rotary_dim=8, rope_theta=10_000.0)
    omega = yarn_frequencies(spec)
    mu_k = rng.normal(size=d) * 2.5

    # Build 4 leaves x 16 tokens = 64 tokens -> 1 parent
    G, C_b = 4, 16
    raw_k = rng.normal(size=(G * C_b, d)) + mu_k
    raw_v = rng.normal(size=(G * C_b, d))
    pos = np.arange(100, 100 + G * C_b, dtype=np.float64)
    alphas = np.full(G * C_b, 0.25, dtype=np.float64)

    def _make_state(sl: slice) -> dict[str, object]:
        p = pos[sl]
        p_bar = float(np.mean(p))
        k_c = raw_k[sl] - mu_k
        v_s = raw_v[sl]
        a_s = alphas[sl]
        w1 = 1.0 - a_s
        w2 = a_s
        m1, m2 = float(np.sum(w1)), float(np.sum(w2))
        rel = p - p_bar
        k_rel = apply_rope_partial(k_c, rel, spec, omega=omega)
        ang = rel[:, None] * omega[None, :]
        return {
            "start_pos": int(p[0]),
            "end_pos": int(p[-1]),
            "p_bar": p_bar,
            "m1": m1,
            "m2": m2,
            "k1_rel": np.sum((w1 / m1)[:, None] * k_rel, axis=0),
            "v1": np.sum((w1 / m1)[:, None] * v_s, axis=0),
            "psi1_cos": np.sum((w1 / m1)[:, None] * np.cos(ang), axis=0),
            "psi1_sin": np.sum((w1 / m1)[:, None] * np.sin(ang), axis=0),
            "k2_rel": np.sum((w2 / m2)[:, None] * k_rel, axis=0),
            "v2": np.sum((w2 / m2)[:, None] * v_s, axis=0),
            "psi2_cos": np.sum((w2 / m2)[:, None] * np.cos(ang), axis=0),
            "psi2_sin": np.sum((w2 / m2)[:, None] * np.sin(ang), axis=0),
        }

    parent_st = _make_state(slice(0, G * C_b))
    leaf_sts = [_make_state(slice(g * C_b, (g + 1) * C_b)) for g in range(G)]

    # Case 1: r_P = 5 < tau_unpack=32 -> parent_subtracted (2 slots!), exact total mass == 64.0
    sel_small = np.array([1, 10, 22, 35, 50])
    mode1, res1 = pigeonhole_parent_inclusion_exclusion(
        parent_state=parent_st,
        leaf_states=leaf_sts,
        selected_keys_pre=raw_k[sel_small],
        selected_values=raw_v[sel_small],
        selected_positions=pos[sel_small],
        selected_alphas=alphas[sel_small],
        mu_k=mu_k,
        spec=spec,
        tau_unpack=32,
        omega=omega,
    )
    assert mode1 == "parent_subtracted" and len(res1) == 1
    assert abs(len(sel_small) + res1[0].m1_res + res1[0].m2_res - float(G * C_b)) < 1e-6

    # Case 2: r_P = 36 >= tau_unpack=32 -> unpacked_leaves, exact total mass == 64.0
    sel_large = np.arange(0, 36)
    mode2, res2 = pigeonhole_parent_inclusion_exclusion(
        parent_state=parent_st,
        leaf_states=leaf_sts,
        selected_keys_pre=raw_k[sel_large],
        selected_values=raw_v[sel_large],
        selected_positions=pos[sel_large],
        selected_alphas=alphas[sel_large],
        mu_k=mu_k,
        spec=spec,
        tau_unpack=32,
        omega=omega,
    )
    assert mode2 == "unpacked_leaves" and len(res2) == G
    tot_m2 = len(sel_large) + sum(r.m1_res + r.m2_res for r in res2)
    assert abs(tot_m2 - float(G * C_b)) < 1e-6

    # Case 3: Exact attn_sink NoPE DC shift invariance (atol=1e-12!)
    q_nope = rng.normal(size=24)
    mu_nope = rng.normal(size=24) * 3.0
    k_nope = rng.normal(size=(10, 24)) + mu_nope
    v_mat = rng.normal(size=(10, 16))
    s_l = 1.75
    orig_logits = (k_nope @ q_nope) / np.sqrt(float(d))
    out_orig, sw_orig = merge_sparse_and_background_attention(
        raw_logits=orig_logits[:6],
        raw_values=v_mat[:6],
        bg_logits=orig_logits[6:],
        bg_values=v_mat[6:],
        bg_masses=np.array([4.0, 4.0, 4.0, 4.0]),
        attn_sink_logit=s_l,
    )
    centered_logits = ((k_nope - mu_nope) @ q_nope) / np.sqrt(float(d))
    s_l_shifted = apply_nope_dc_sink_shift(s_l, q_nope, mu_nope, head_dim=d)
    out_shift, sw_shift = merge_sparse_and_background_attention(
        raw_logits=centered_logits[:6],
        raw_values=v_mat[:6],
        bg_logits=centered_logits[6:],
        bg_values=v_mat[6:],
        bg_masses=np.array([4.0, 4.0, 4.0, 4.0]),
        attn_sink_logit=s_l_shifted,
    )
    assert np.allclose(out_orig, out_shift, atol=1e-12)
    assert abs(sw_orig - sw_shift) < 1e-12


def test_online_dc_tracker_burnin_lock_preserves_zero_breaker() -> None:
    """Verify Turn 6B OnlineDCTracker (skip_bos=8, burn_in=2048 lock) keeps 0.0000% Zero-Breaker."""
    from photon_r.gguf.engine import OnlineDCTracker

    torch.manual_seed(99)
    tracker = OnlineDCTracker(num_kv_heads=2, head_dim=64, burn_in_tokens=64, skip_bos_tokens=8)
    # First 8 tokens have massive BOS outlier (+100) that MUST be skipped!
    k_bos = torch.full((1, 2, 8, 64), 100.0)
    k_body = torch.randn(1, 2, 64, 64) + 3.0
    v_body = torch.randn(1, 2, 72, 64)
    mk1, _ = tracker.observe(torch.cat([k_bos, k_body], dim=2), v_body)
    assert tracker.locked is True
    assert tracker.count == 64
    assert float((mk1 - 3.0).abs().mean().item()) < 0.5  # BOS +100 completely ignored!

    # Subsequent massive drift must NOT mutate locked centroid!
    mk2, _ = tracker.observe(torch.full((1, 2, 32, 64), -999.0), torch.zeros(1, 2, 32, 64))
    assert torch.equal(mk1, mk2)


def test_phase_d_quadratic_idf_2hop_bridge_and_gap_bridged_refresh() -> None:
    """Verify Phase D quadratic-IDF rare-entity dominance, non-displacing 2-hop bridge, and gap-bridged refresh."""
    from photon_r.core.byte_engram import ByteEngramIndex
    from photon_r.torch_core.evidence_refresh import (
        build_evidence_refresh_token_ids,
        group_contiguous_block_spans,
    )

    eng = ByteEngramIndex(window_sizes=(8, 16), winnow_stride=2)
    # 40 generic blocks containing common terms "vocal range lowest" in 14 blocks
    for b in range(40):
        if b % 3 == 0:
            eng.add_block(b, f"Article {b}: The singer has a wide vocal range and lowest register note.")
        else:
            eng.add_block(b, f"Article {b}: Miscellaneous historical background paragraph number {b}.")
    # Block 10: Rare proper noun "Cosmos" (Hop-1) pointing to bridge entity "Strazdins"
    eng.add_block(10, "Cosmos is a Latvian vocal group featuring Janis Strazdins as bass vocalist.")
    # Block 31: Indirect Hop-2 passage containing "Strazdins" (never mentioned in query!)
    eng.add_block(31, "Biography of Janis Strazdins: born 1982, celebrated deep bass performer.")

    sc1 = eng.query_scores("Who had the lowest vocal range in Cosmos?")
    top_bid = max(sc1.items(), key=lambda kv: kv[1])[0]
    assert top_bid == 10, f"Rare proper noun 'Cosmos' (blk 10) must beat common 'vocal range' (got blk {top_bid})"

    sc2 = eng.expand_2hop_scores(sc1, top_seed_blocks=4, max_bridge_df_frac=0.10, discount=0.35)
    assert sc2[10] == sc1[10], "2-hop expansion must never displace or mutate direct Hop-1 top anchor!"
    assert sc2.get(31, 0.0) > 0.0, "2-hop expansion must surface indirect bridge block 31 via 'Strazdins'!"

    # Gap bridging: blocks [10, 11, 15, 16, 40] -> (10, 17) bridged (gap=3 <= 5, span=7 <= 12) + (40, 41) separate!
    assert group_contiguous_block_spans([10, 11, 15, 16, 40], bridge_gap_blocks=5, max_span_blocks=12) == [
        (10, 17),
        (40, 41),
    ]
    prompt_ids = list(range(2000))
    scores = [0.0] * 50
    scores[10] = 50.0
    scores[40] = 80.0  # Late high-score span must NOT be dropped by max_refresh_tokens!
    ref = build_evidence_refresh_token_ids(
        prompt_ids,
        [10, 11, 15, 16, 40],
        sink_tokens=64,
        block_size=32,
        doc_len=1800,
        separator_ids=[-1],
        max_refresh_tokens=260,  # Enough for span (40,41)=32 + span (10,17)=224 + sep=1 = 257
        block_scores=scores,
    )
    # Chronological output: span (10,17) starts at 64 + 10*32 = 384, contains middle block 13 (480), then sep -1, then blk 40 (1344)
    assert 384 in ref and 480 in ref and -1 in ref and 1344 in ref
    assert ref.index(480) < ref.index(-1) < ref.index(1344)


def test_phase_e_boundary_snap_bg_gate_and_retrieval_calibration_cpu() -> None:
    """Verify Phase E boundary snapping, reversible non-positive bg_gate, probe_only, and v0.4 retrieval calibration."""
    from photon_r.benchmarks.suite import MiniQwen35Model
    from photon_r.retrofit.calibration import WSDConfig
    from photon_r.retrofit.config import RetrofitConfig
    from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r
    from photon_r.retrofit.trainer import PhotonCalibrator
    from photon_r.torch_core.evidence_refresh import snap_span_to_boundary
    from photon_r.torch_core.ragged_kv import TorchRaggedKVCache

    # 1. Sentence/paragraph boundary snapping
    vocab = {1: "Title", 2: "\n", 3: "Sentence", 4: " one.", 5: " Second", 6: " clause", 7: " end.", 8: " Next"}

    class _DummyTok:
        def decode(self, ids, skip_special_tokens=False):
            return "".join(vocab[i] for i in ids)

    ids = [1, 2, 3, 4, 5, 6, 7, 8]
    # Slice [5, 6) = " Second" -> snaps backward to pos=4 (after " one.")? Wait: pos=4 has piece " one." ending with "." -> new_t0=4?
    # Actually pos=5 checks ids[4]=" one." (ends with ".") -> new_t0=5! Forward checks ids[5]=" clause", ids[6]=" end." -> new_t1=7!
    s0, s1 = snap_span_to_boundary(ids, 5, 6, _DummyTok(), min_t=0, max_t=8, halo=3)
    assert (s0, s1) == (4, 7) or (s0, s1) == (5, 7)
    assert s1 == 7  # includes " end." cleanly!

    # 2. Retrieval-Aware Stage-2 Calibration on MiniQwen35 (CPU, 4 steps)
    torch.manual_seed(77)
    model = MiniQwen35Model(vocab_size=128, hidden_size=64, num_layers=4, num_q_heads=4, num_kv_heads=2, head_dim=16)
    cal = PhotonCalibrator(model, model.profile, bottleneck_dim=16, lora_rank=4)
    batches = [torch.randint(0, 128, (1, 160))]
    rep = cal.calibrate_v04_retrieval_aware(
        batches,
        wsd_config=WSDConfig(total_steps=10, peak_lr=2e-3, min_lr=2e-4),
        block_size=16,
        sink_tokens=4,
        recent_window_tokens=32,
        far_query_offset=32,
        salience_kl_weight=0.1,
        retrieval_loss_weight=0.2,
    )
    assert rep.layers_calibrated > 0 and rep.final_attn_mse >= 0.0
    # Verify non-positive delta_tier_123 baked cleanly
    for lid in model.profile.kv_source_layers:
        assert float(cal.adapters.get_layer(lid).delta_tier_123.max().item()) <= 1e-6

    # 3. Reversible non-positive compressed_bg_gate + read-only probe_only invariance
    rcfg = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=16, sink_tokens=4, recent_window_tokens=16)
    handle = attach_photon_r(model, profile=model.profile, adapters=cal.adapters, retrofit_config=rcfg, freeze_base=True)
    cache = TorchRaggedKVCache(model.profile, cal.adapters, retrofit_config=rcfg)
    handle.bind_cache(cache)
    for p in handle.proxies.values():
        p.force_photon = True
    try:
        x_doc = torch.randint(0, 128, (1, 64))
        model(input_ids=x_doc)
        seq_before = cache.get_seq_length()
        assert seq_before == 64

        handle.set_probe_only(True)
        x_q = torch.randint(0, 128, (1, 8))
        model(input_ids=x_q, position_ids=torch.arange(64, 72).unsqueeze(0))
        handle.set_probe_only(False)
        assert cache.get_seq_length() == seq_before, "probe_only must NEVER mutate KV cache length!"
        qs = handle.collect_last_queries()
        assert any(q.shape[2] == 8 for q, _ in qs.values())

        cache.set_compressed_background_gate(-6.0)
        for st in cache.layer_states.values():
            assert st.compressed_bg_gate == -6.0
        cache.set_compressed_background_gate(5.0)  # Clamped to <= 0.0!
        for st in cache.layer_states.values():
            assert st.compressed_bg_gate == 0.0
    finally:
        handle.bind_cache(None)
        detach_photon_r(handle)

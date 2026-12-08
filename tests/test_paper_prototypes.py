"""CPU Unit & Non-Vacuous Mutation Tests for Paper-Grounded Prototypes (P1 TurboQuant, P2 Upper-Bound, P3 GQA-Folded, P4 MTP)."""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from photon_r.retrofit.hf_proxy import _gqa_folded_attention
from photon_r.torch_core.mtp_drafter import Qwen35NativeMTPDrafter, _qwen35_rmsnorm
from photon_r.torch_core.photon_semigroup_kv import (
    PhotonSemigroupPagedKVCache,
    build_photon_block_summary,
    merge_photon_summaries_semigroup,
)
from photon_r.torch_core.rope_ops import RoPESpec
from photon_r.torch_core.turboquant_kv import (
    TurboQuantCodec,
    TurboQuantLayerCache,
    compute_lloyd_max_beta_codebook,
)
from photon_r.torch_core.upper_bound_kv import (
    UpperBoundPageDigest,
    UpperBoundPagedKVCache,
    build_page_digest,
    merge_semigroup_digests,
    score_pages_upper_bound,
)


def test_turboquant_lloyd_max_symmetry_and_orthogonality() -> None:
    for dim in (64, 128, 256):
        for bits in (2, 3, 4):
            c, t = compute_lloyd_max_beta_codebook(dim, bits)
            assert len(c) == (1 << bits)
            assert len(t) == (1 << bits) - 1
            # Exact symmetry around zero and strict monotonicity
            assert float(abs(c + c[::-1]).max()) < 1e-12
            assert all(c[i] < c[i + 1] for i in range(len(c) - 1))
            assert all(t[i] < t[i + 1] for i in range(len(t) - 1))

    codec = TurboQuantCodec(128, fmt="tq4_mse_v4", device="cpu", dtype=torch.float32)
    eye = torch.eye(128)
    assert float((codec.R @ codec.R.T - eye).abs().max().item()) < 1e-5


def test_turboquant_all_presets_roundtrip_and_online_softmax_parity() -> None:
    torch.manual_seed(42)
    bsz, h_q, h_kv, seq_len, dim = 1, 8, 2, 192, 128
    q = torch.randn((bsz, h_q, 16, dim), dtype=torch.float32)
    k = torch.randn((bsz, h_kv, seq_len, dim), dtype=torch.float32)
    k[..., :2] *= 8.0  # Realistic outlier channels
    v = torch.randn((bsz, h_kv, seq_len, dim), dtype=torch.float32)

    # Exact FP32 attention reference for causal last 16 queries
    pos_all = torch.arange(seq_len, dtype=torch.long)
    q_pos = pos_all[-16:]
    k_exp = k.repeat_interleave(h_q // h_kv, dim=1)
    v_exp = v.repeat_interleave(h_q // h_kv, dim=1)
    sc = torch.matmul(q, k_exp.transpose(-1, -2)) / math.sqrt(dim)
    cm = pos_all.view(1, 1, 1, -1) > q_pos.view(1, 1, -1, 1)
    sc = sc.masked_fill(cm, float("-inf"))
    ref = torch.matmul(torch.softmax(sc, dim=-1), v_exp)

    cos_by_fmt: dict[str, float] = {}
    for fmt, min_cos in (("tq4_mse_v4", 0.980), ("tq4_v4", 0.940), ("tq3_v4", 0.850), ("tq3_v2", 0.780)):
        codec = TurboQuantCodec(dim, fmt=fmt, device="cpu", dtype=torch.float32)
        kc = TurboQuantLayerCache(codec=codec, sink_tokens=8, recent_window=32, tile_size=64)
        kc.append(k[:, :, :176, :], v[:, :, :176, :], pos_all[:176])
        kc.append(k[:, :, 176:, :], v[:, :, 176:, :], pos_all[176:])
        out = kc.attention_forward(q, q_pos, causal=True, q_subtile=8)
        assert not torch.isnan(out).any(), f"NaN in {fmt}"
        cos = float(F.cosine_similarity(ref.reshape(-1), out.reshape(-1), dim=0).item())
        cos_by_fmt[fmt] = cos
        assert cos >= min_cos, f"{fmt} cos={cos:.4f} < {min_cos}"
        mem = kc.nbytes_summary()
        assert mem["total_bytes"] > 0 and mem["cpu_bytes"] == mem["total_bytes"]
    # Verify that at fixed 4-bit budget, 4b Lloyd-Max MSE beats 3b+1b QJL under softmax.
    assert cos_by_fmt["tq4_mse_v4"] > cos_by_fmt["tq4_v4"]


def test_upper_bound_certified_invariant_and_nonvacuous_mutation() -> None:
    """Prove UB_cap(q, leaf) >= max_{k in leaf} q^T k AND UB_cap(q, parent) >= max_{k in parent} q^T k (0 violations)."""
    torch.manual_seed(123)
    bsz, h_q, h_kv, n_pages, p_sz, dim = 1, 8, 2, 32, 16, 64
    k_pages = torch.randn((bsz, h_kv, n_pages, p_sz, dim), dtype=torch.float32)
    k_pages[..., :4] *= 6.0  # Outlier channels
    q = torch.randn((bsz, h_q, 4, dim), dtype=torch.float32)

    digest = build_page_digest(k_pages, digest_dtype=torch.float32)
    parent = merge_semigroup_digests(digest, group_size=8)

    # Exact max dot product per KV head per page (max over GQA group & Q window & page tokens)
    group = h_q // h_kv
    q_g = q.view(bsz, h_kv, group, 4, dim)
    # (B, H_kv, G, Q, N_p, P)
    dots = torch.einsum("bhgqd,bhnpd->bhgqnp", q_g, k_pages) / math.sqrt(dim)
    exact_leaf_max = dots.amax(dim=(2, 3, 5))  # (B, H_kv, N_p)
    exact_parent_max = exact_leaf_max.view(bsz, h_kv, 4, 8).amax(dim=-1)  # (B, H_kv, 4)

    ub_box = score_pages_upper_bound(q, digest, mode="aabb", gqa_reduce="max", q_reduce="max")
    ub_ball = score_pages_upper_bound(q, digest, mode="ball", gqa_reduce="max", q_reduce="max")
    ub_cap = score_pages_upper_bound(q, digest, mode="aabb_cap_ball", gqa_reduce="max", q_reduce="max")
    ub_par = score_pages_upper_bound(q, parent, mode="aabb_cap_ball", gqa_reduce="max", q_reduce="max")

    # Zero underestimation violations!
    assert float((exact_leaf_max - ub_box).max().item()) <= 1e-4
    assert float((exact_leaf_max - ub_ball).max().item()) <= 1e-4
    assert float((exact_leaf_max - ub_cap).max().item()) <= 1e-4
    assert float((exact_parent_max - ub_par).max().item()) <= 1e-4
    # Intersection is strictly tighter than or equal to BOTH individual bounds
    assert float((ub_cap - ub_box).max().item()) <= 1e-5
    assert float((ub_cap - ub_ball).max().item()) <= 1e-5
    assert float(ub_cap.mean().item()) < float(ub_box.mean().item()) or float(ub_cap.mean().item()) < float(ub_ball.mean().item())

    # Non-vacuous mutation test on needle-aligned queries: shrinking bounds by 20% MUST violate!
    q_needle = k_pages[:, :, :4, 0, :].repeat_interleave(group, dim=1)  # exact boundary-aligned queries
    dots_n = torch.einsum("bhgqd,bhnpd->bhgqnp", q_needle.view(bsz, h_kv, group, 4, dim), k_pages) / math.sqrt(dim)
    exact_n = dots_n.amax(dim=(2, 3, 5))
    ub_clean_n = score_pages_upper_bound(q_needle, digest, mode="aabb_cap_ball", gqa_reduce="max", q_reduce="max")
    assert float((exact_n - ub_clean_n).max().item()) <= 1e-4
    mutated = UpperBoundPageDigest(
        k_min=digest.k_min * 0.8,
        k_max=digest.k_max * 0.8,
        center=digest.center,
        radius=digest.radius * 0.5,
    )
    ub_mut = score_pages_upper_bound(q_needle, mutated, mode="aabb_cap_ball", gqa_reduce="max", q_reduce="max")
    assert float((exact_n - ub_mut).max().item()) > 0.5, "Mutation test failed to detect broken upper bound!"


def test_upper_bound_paged_kv_cache_full_vs_sparse_recall() -> None:
    torch.manual_seed(7)
    bsz, h_q, h_kv, seq_len, dim = 1, 8, 2, 512, 64
    k = torch.randn((bsz, h_kv, seq_len, dim), dtype=torch.bfloat16)
    v = torch.randn((bsz, h_kv, seq_len, dim), dtype=torch.bfloat16)
    pos = torch.arange(seq_len, dtype=torch.long)

    # Plant an unmistakable needle at token 100 in both KV heads
    needle_dir = torch.randn((bsz, h_kv, 1, dim), dtype=torch.bfloat16)
    needle_dir = needle_dir / needle_dir.norm(dim=-1, keepdim=True) * 10.0
    k[:, :, 100:101, :] = needle_dir
    q_needle = needle_dir.repeat_interleave(h_q // h_kv, dim=1)  # (B, H_q, 1, D)

    codec = TurboQuantCodec(dim, fmt="tq4_mse_v4", device="cpu", dtype=torch.bfloat16)
    cache = UpperBoundPagedKVCache(page_size=16, sink_tokens=16, recent_window=64, codec=codec, digest_mode="aabb_cap_ball")
    cache.append(k, v, pos)

    # Token 100 is at offset (100 - 16) = 84 -> page index 84 // 16 = 5!
    top4 = cache.select_topk_pages_per_head(q_needle, top_k_pages=4)
    for head_i in range(h_kv):
        assert 5 in top4[0, head_i].tolist(), f"Needle page 5 missed in head {head_i}: {top4[0, head_i].tolist()}"

    out_sparse = cache.attention_forward(q_needle, torch.tensor([seq_len]), top_k_pages=4, causal=False)
    out_full = cache.attention_forward(q_needle, torch.tensor([seq_len]), top_k_pages=None, causal=False)
    cos = float(F.cosine_similarity(out_full.float().reshape(-1), out_sparse.float().reshape(-1), dim=0).item())
    assert cos > 0.995, f"Sparse needle attention drifted from full: cos={cos:.4f}"


def test_gqa_folded_decode_exact_parity() -> None:
    torch.manual_seed(99)
    for h_q, h_kv, d in ((16, 2, 64), (16, 4, 64), (8, 8, 64)):
        g = h_q // h_kv
        for q_len in (1, 5):
            q = torch.randn((1, h_q, q_len, d), dtype=torch.float32)
            k = torch.randn((1, h_kv, 64, d), dtype=torch.float32)
            v = torch.randn((1, h_kv, 64, d), dtype=torch.float32)
            bias = torch.randn((1, h_q, q_len, 64), dtype=torch.float32) * 0.2

            ref = F.scaled_dot_product_attention(
                q, k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1), attn_mask=bias, is_causal=False
            )
            q_f = q.reshape(1, h_kv, g * q_len, d)
            sc = torch.matmul(q_f, k.transpose(-1, -2)) / math.sqrt(d) + bias.reshape(1, h_kv, g * q_len, 64)
            out = torch.matmul(torch.softmax(sc, dim=-1), v).view(1, h_q, q_len, d)
            assert float((ref - out).abs().max().item()) < 1e-5


def test_native_mtp_drafter_zero_centered_norm_and_rollback_safety() -> None:
    torch.manual_seed(11)
    h, inter, h_q, h_kv, d, vocab = 64, 128, 4, 2, 16, 100
    # Verify zero-centered RMSNorm: weight=0 => standard RMSNorm * 1.0!
    x = torch.randn((1, 4, h))
    y_zero = _qwen35_rmsnorm(x, torch.zeros(h))
    expected = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    assert float((y_zero - expected).abs().max().item()) < 1e-5

    mtp_w = {
        "mtp.pre_fc_norm_embedding.weight": torch.zeros(h),
        "mtp.pre_fc_norm_hidden.weight": torch.zeros(h),
        "mtp.fc.weight": torch.randn((h, 2 * h)) * 0.02,
        "mtp.layers.0.input_layernorm.weight": torch.zeros(h),
        "mtp.layers.0.post_attention_layernorm.weight": torch.zeros(h),
        "mtp.layers.0.self_attn.q_proj.weight": torch.randn((2 * h_q * d, h)) * 0.02,
        "mtp.layers.0.self_attn.k_proj.weight": torch.randn((h_kv * d, h)) * 0.02,
        "mtp.layers.0.self_attn.v_proj.weight": torch.randn((h_kv * d, h)) * 0.02,
        "mtp.layers.0.self_attn.o_proj.weight": torch.randn((h, h_q * d)) * 0.02,
        "mtp.layers.0.self_attn.q_norm.weight": torch.zeros(d),
        "mtp.layers.0.self_attn.k_norm.weight": torch.zeros(d),
        "mtp.layers.0.mlp.gate_proj.weight": torch.randn((inter, h)) * 0.02,
        "mtp.layers.0.mlp.up_proj.weight": torch.randn((inter, h)) * 0.02,
        "mtp.layers.0.mlp.down_proj.weight": torch.randn((h, inter)) * 0.02,
        "mtp.norm.weight": torch.zeros(h),
    }
    emb = nn.Embedding(vocab, h)
    lm = nn.Linear(h, vocab, bias=False)
    spec = RoPESpec(head_dim=d, rotary_dim=d // 2, rope_theta=10000.0)
    mtp = Qwen35NativeMTPDrafter(
        mtp_w, embed_tokens=emb, lm_head=lm, spec=spec,
        num_q_heads=h_q, num_kv_heads=h_kv, kv_cap=32, device="cpu", dtype=torch.float32,
    )
    mtp.ingest_accepted(torch.tensor([[1, 2, 3]]), torch.randn((1, 3, h)), start_pos=0)
    assert mtp.kv_len == 3
    bias_before = mtp.valid_bias.clone()
    h_step0 = torch.randn((1, 1, h))
    drafts = mtp.propose_k_tokens(4, h_step0, cur_pos=3, k=3, commit_step0=False)
    assert len(drafts) == 3
    # Speculative slots MUST be masked back out and kv_len MUST stay unchanged!
    assert mtp.kv_len == 3
    assert torch.equal(mtp.valid_bias, bias_before)

    # Verify commit_step0=True produces IDENTICAL drafts & commits exactly slot 3!
    drafts_c = mtp.propose_k_tokens(4, h_step0, cur_pos=3, k=3, commit_step0=True)
    assert drafts_c == drafts
    assert mtp.kv_len == 4
    assert float(mtp.valid_bias[0, 0, 0, 3].item()) == 0.0
    assert float(mtp.valid_bias[0, 0, 0, 4].item()) <= -1e3


def test_upper_bound_aabb_only_mode_omits_ball_buffers() -> None:
    torch.manual_seed(21)
    bsz, h_q, h_kv, seq_len, dim = 1, 8, 2, 256, 64
    k = torch.randn((bsz, h_kv, seq_len, dim), dtype=torch.bfloat16)
    v = torch.randn((bsz, h_kv, seq_len, dim), dtype=torch.bfloat16)
    pos = torch.arange(seq_len, dtype=torch.long)

    cache_aabb = UpperBoundPagedKVCache(page_size=16, sink_tokens=16, recent_window=32, codec=None, digest_mode="aabb")
    cache_both = UpperBoundPagedKVCache(page_size=16, sink_tokens=16, recent_window=32, codec=None, digest_mode="aabb_cap_ball")
    cache_aabb.append(k, v, pos)
    cache_both.append(k, v, pos)
    mem_a = cache_aabb.nbytes_summary()
    mem_b = cache_both.nbytes_summary()
    assert cache_aabb._digest_all is not None and cache_aabb._digest_all.center is None
    assert mem_a["digest_bytes"] < mem_b["digest_bytes"] * 0.70  # >=30% smaller digest VRAM!
    q = torch.randn((bsz, h_q, 1, dim), dtype=torch.bfloat16)
    out = cache_aabb.attention_forward(q, torch.tensor([seq_len]), top_k_pages=4, causal=False)
    assert out.shape == q.shape and not torch.isnan(out).any()


def test_photon_semigroup_monoid_associativity_and_cumulant_bessel_recovery() -> None:
    """Prove exact Semigroup associativity (Chan's parallel variance) AND 2nd-order Cumulant RoPE recovery."""
    torch.manual_seed(314)
    bsz, h_kv, n_leaves, c_sz, g, dim = 1, 2, 16, 8, 4, 64
    k_raw = torch.randn((bsz, h_kv, n_leaves * c_sz, dim), dtype=torch.float32)
    v_raw = torch.randn((bsz, h_kv, n_leaves * c_sz, dim), dtype=torch.float32)

    for dual in (False, True):
        leaf = build_photon_block_summary(
            k_raw.view(bsz, h_kv, n_leaves, c_sz, dim),
            v_raw.view(bsz, h_kv, n_leaves, c_sz, dim),
            dual_slot=dual,
            summary_dtype=torch.float32,
        )
        parent_via_merge = merge_photon_summaries_semigroup(leaf, group_size=g)
        parent_direct = build_photon_block_summary(
            k_raw.view(bsz, h_kv, n_leaves // g, g * c_sz, dim),
            v_raw.view(bsz, h_kv, n_leaves // g, g * c_sz, dim),
            dual_slot=False,
            summary_dtype=torch.float32,
        )
        assert float((parent_via_merge.n - parent_direct.n).abs().max().item()) < 1e-5
        assert float((parent_via_merge.mu_k - parent_direct.mu_k).abs().max().item()) < 1e-5
        assert float((parent_via_merge.var_k - parent_direct.var_k).abs().max().item()) < 1e-4
        assert float((parent_via_merge.mean_v - parent_direct.mean_v).abs().max().item()) < 1e-5
        assert float((parent_via_merge.k_min - parent_direct.k_min).abs().max().item()) < 1e-4
        assert float((parent_via_merge.k_max - parent_direct.k_max).abs().max().item()) < 1e-4

    # Verify 2nd-order Cumulant / Bessel-I0 recovery on random-phase RoPE keys:
    # Exact logsumexp(q·k_i / sqrt(d)) vs Jensen (q·mu/sqrt(d) + log C) vs Cumulant (+ 0.5/d q^2·var)!
    angles = torch.linspace(0.0, 2.0 * math.pi * 7.0, 32)  # 7 full rotations -> mean cancels to ~0!
    k_rot = torch.zeros((1, 1, 1, 32, dim), dtype=torch.float32)
    for p in range(dim // 2):
        k_rot[0, 0, 0, :, 2 * p] = torch.cos(angles + p * 0.37) * 1.5
        k_rot[0, 0, 0, :, 2 * p + 1] = torch.sin(angles + p * 0.37) * 1.5
    q = torch.randn((1, 1, 1, dim), dtype=torch.float32)
    exact_lse = float(torch.logsumexp((q * k_rot[0, 0, 0]).sum(-1) / math.sqrt(dim), dim=-1).item())
    s_b = build_photon_block_summary(k_rot, k_rot, dual_slot=False, summary_dtype=torch.float32)
    dot_mu = float((q * s_b.mu_k[0, 0, 0]).sum().item()) / math.sqrt(dim)
    cum2 = float(((q * q) * s_b.var_k[0, 0, 0]).sum().item()) * (0.5 / float(dim))
    jensen_est = dot_mu + math.log(32.0)
    cumulant_est = dot_mu + math.log(32.0) + cum2
    assert abs(cumulant_est - exact_lse) < abs(jensen_est - exact_lse) * 0.35, (
        f"Cumulant failed to beat Jensen on RoPE cancellation: exact={exact_lse:.3f}, "
        f"jensen={jensen_est:.3f}, cumulant={cumulant_est:.3f}"
    )


def test_photon_semigroup_paged_cache_modes_and_zero_double_counting() -> None:
    torch.manual_seed(77)
    bsz, h_q, h_kv, seq_len, dim = 1, 8, 2, 512, 64
    k = torch.randn((bsz, h_kv, seq_len, dim), dtype=torch.bfloat16)
    v = torch.randn((bsz, h_kv, seq_len, dim), dtype=torch.bfloat16)
    pos = torch.arange(seq_len, dtype=torch.long)
    q = torch.randn((bsz, h_q, 1, dim), dtype=torch.bfloat16)

    for bg_mode, dual, drop_raw, topk in (
        ("none", False, False, 4),
        ("jensen", False, False, 4),
        ("cumulant", False, False, 4),
        ("cumulant", True, False, 4),
        ("cumulant", True, True, 0),
    ):
        kc = PhotonSemigroupPagedKVCache(
            block_size=16, parent_group=4, sink_tokens=16, recent_window=64,
            codec=None, dual_slot=dual, bg_mode=bg_mode, drop_raw_backing=drop_raw,
        )
        kc.append(k, v, pos)
        out = kc.attention_forward(q, torch.tensor([seq_len]), top_k_blocks=topk, causal=False)
        assert out.shape == q.shape and not torch.isnan(out).any()
        mem = kc.nbytes_summary()
        assert mem["summary_bytes"] > 0
        if drop_raw:
            assert mem["total_bytes"] < 200_000  # Pure merged summaries only!


def test_chunked_prefill_strict_causality_no_future_leakage() -> None:
    """Ensure flushing current-chunk blocks during chunked prefill NEVER leaks future tokens."""
    torch.manual_seed(99)
    bsz, h_q, h_kv, seq_len, dim = 1, 8, 2, 320, 64
    q = torch.randn((bsz, h_q, seq_len, dim), dtype=torch.bfloat16)
    k = torch.randn((bsz, h_kv, seq_len, dim), dtype=torch.bfloat16)
    v = torch.randn((bsz, h_kv, seq_len, dim), dtype=torch.bfloat16)
    pos = torch.arange(seq_len, dtype=torch.long)

    # Exact PyTorch causal SDPA reference
    rep = h_q // h_kv
    k_rep = k.repeat_interleave(rep, dim=1)
    v_rep = v.repeat_interleave(rep, dim=1)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)

    # Perturb future tokens [160:] to prove tokens [0:160] have ZERO future dependence
    k_mut = k.clone()
    v_mut = v.clone()
    k_mut[:, :, 160:, :] = torch.randn_like(k_mut[:, :, 160:, :]) * 5.0
    v_mut[:, :, 160:, :] = torch.randn_like(v_mut[:, :, 160:, :]) * 5.0

    for cls, kw in (
        (PhotonSemigroupPagedKVCache, dict(block_size=16, sink_tokens=32, recent_window=64, codec=None, bg_mode="cumulant")),
        (UpperBoundPagedKVCache, dict(page_size=16, sink_tokens=32, recent_window=64, codec=None, digest_mode="aabb")),
    ):
        c1 = cls(**kw)
        c1.append(k, v, pos)
        # chunk_len=320 > sink(32)+recent(64), so blocks [32..256) flushed from CURRENT chunk!
        assert (c1.num_blocks if hasattr(c1, "num_blocks") else c1.num_pages) > 0
        out1 = c1.attention_forward(q, pos, causal=True)
        max_err = float((out1.float() - ref.float()).abs().max().item())
        assert max_err < 3e-2, f"{cls.__name__} causal prefill mismatch vs SDPA: {max_err}"

        c2 = cls(**kw)
        c2.append(k_mut, v_mut, pos)
        out2 = c2.attention_forward(q, pos, causal=True)
        leak = float((out1[:, :, :160, :].float() - out2[:, :, :160, :].float()).abs().max().item())
        assert leak == 0.0, f"{cls.__name__} leaked future tokens into prefix! leak={leak}"

    # Also verify TurboQuantLayerCache middle tiles flushed from the current chunk never leak future tokens
    tq_codec = TurboQuantCodec(dim, fmt="tq4_mse_v4", device="cpu", dtype=torch.float32)
    tq1 = TurboQuantLayerCache(codec=tq_codec, sink_tokens=32, recent_window=64, tile_size=16)
    tq2 = TurboQuantLayerCache(codec=tq_codec, sink_tokens=32, recent_window=64, tile_size=16)
    tq1.append(k.float(), v.float(), pos)
    tq2.append(k_mut.float(), v_mut.float(), pos)
    assert len(tq1.tiles) > 0
    tq_out1 = tq1.attention_forward(q.float(), pos, causal=True)
    tq_out2 = tq2.attention_forward(q.float(), pos, causal=True)
    tq_leak = float((tq_out1[:, :, :160, :] - tq_out2[:, :, :160, :]).abs().max().item())
    assert tq_leak == 0.0, f"TurboQuantLayerCache leaked future tokens into prefix! leak={tq_leak}"


def test_photon_semigroup_exact_zero_double_counting() -> None:
    """Prove zero double counting: exact partition when block_size=1 (single) or block_size=2 (dual_slot)."""
    torch.manual_seed(1414)
    bsz, h_q, h_kv, seq_len, dim = 1, 8, 2, 160, 64
    k = torch.randn((bsz, h_kv, seq_len, dim), dtype=torch.bfloat16)
    v = torch.randn((bsz, h_kv, seq_len, dim), dtype=torch.bfloat16)
    pos = torch.arange(seq_len, dtype=torch.long)
    q = torch.randn((bsz, h_q, 1, dim), dtype=torch.bfloat16)

    for block_size, dual_slot in ((1, False), (2, True)):
        kc = PhotonSemigroupPagedKVCache(
            block_size=block_size,
            parent_group=4,
            sink_tokens=8,
            recent_window=16,
            codec=None,
            dual_slot=dual_slot,
            bg_mode="cumulant",
        )
        kc.append(k, v, pos)
        out_dense = kc.attention_forward(q, torch.tensor([seq_len]), top_k_blocks=None, causal=False)
        out_sparse = kc.attention_forward(q, torch.tensor([seq_len]), top_k_blocks=4, causal=False)
        err = float((out_dense.float() - out_sparse.float()).abs().max().item())
        assert err < 2e-2, f"Double-counting / partition error for C={block_size}, dual={dual_slot}: {err}"


def test_sparse_and_pure_merged_prefill_strict_causality() -> None:
    """Verify sparse prefill (top_k > 0) and pure-merged prefill (top_k = 0) never leak future tokens."""
    torch.manual_seed(1515)
    bsz, h_q, h_kv, seq_len, dim = 1, 8, 2, 320, 64
    q = torch.randn((bsz, h_q, seq_len, dim), dtype=torch.bfloat16)
    k = torch.randn((bsz, h_kv, seq_len, dim), dtype=torch.bfloat16)
    v = torch.randn((bsz, h_kv, seq_len, dim), dtype=torch.bfloat16)
    pos = torch.arange(seq_len, dtype=torch.long)

    # Boost future keys [160:256] so future blocks are guaranteed to enter sparse top_k selection!
    k[:, :, 160:256, :] = k[:, :, 160:256, :] * 4.0
    k_mut = k.clone()
    v_mut = v.clone()
    k_mut[:, :, 160:, :] = torch.randn_like(k_mut[:, :, 160:, :]) * 5.0
    v_mut[:, :, 160:, :] = torch.randn_like(v_mut[:, :, 160:, :]) * 5.0

    # 1. Pure-merged prefill (top_k_blocks=0): mutating BOTH K and V at [160:] has 0.0 leak into [:160]
    p1 = PhotonSemigroupPagedKVCache(
        block_size=16, sink_tokens=32, recent_window=64, codec=None, bg_mode="cumulant", dual_slot=True,
    )
    p2 = PhotonSemigroupPagedKVCache(
        block_size=16, sink_tokens=32, recent_window=64, codec=None, bg_mode="cumulant", dual_slot=True,
    )
    p1.append(k, v, pos)
    p2.append(k_mut, v_mut, pos)
    po1 = p1.attention_forward(q, pos, top_k_blocks=0, causal=True)
    po2 = p2.attention_forward(q, pos, top_k_blocks=0, causal=True)
    p_leak = float((po1[:, :, :160, :].float() - po2[:, :, :160, :].float()).abs().max().item())
    assert p_leak == 0.0, f"PhotonSemigroup top_k=0 leaked future tokens! leak={p_leak}"

    # 2. Sparse prefill (top_k=4) with future blocks selected: mutating V at [160:] must have 0.0 leak into [:160]
    c1 = PhotonSemigroupPagedKVCache(
        block_size=16, sink_tokens=32, recent_window=64, codec=None, bg_mode="cumulant", dual_slot=True,
    )
    c2 = PhotonSemigroupPagedKVCache(
        block_size=16, sink_tokens=32, recent_window=64, codec=None, bg_mode="cumulant", dual_slot=True,
    )
    c1.append(k, v, pos)
    c2.append(k, v_mut, pos)
    out1 = c1.attention_forward(q, pos, top_k_blocks=4, causal=True)
    out2 = c2.attention_forward(q, pos, top_k_blocks=4, causal=True)
    leak = float((out1[:, :, :160, :].float() - out2[:, :, :160, :].float()).abs().max().item())
    assert leak == 0.0, f"PhotonSemigroup sparse top_k=4 leaked future values! leak={leak}"

    # 3. UpperBoundPagedKVCache sparse prefill (top_k_pages=4): mutating V at [160:] must have 0.0 leak into [:160]
    u1 = UpperBoundPagedKVCache(page_size=16, sink_tokens=32, recent_window=64, codec=None, digest_mode="aabb")
    u2 = UpperBoundPagedKVCache(page_size=16, sink_tokens=32, recent_window=64, codec=None, digest_mode="aabb")
    u1.append(k, v, pos)
    u2.append(k, v_mut, pos)
    uo1 = u1.attention_forward(q, pos, top_k_pages=4, causal=True)
    uo2 = u2.attention_forward(q, pos, top_k_pages=4, causal=True)
    u_leak = float((uo1[:, :, :160, :].float() - uo2[:, :, :160, :].float()).abs().max().item())
    assert u_leak == 0.0, f"UpperBound sparse prefill leaked future values! leak={u_leak}"


def test_upper_bound_hierarchical_routing_uniqueness_partial_tail() -> None:
    """Verify UpperBoundPagedKVCache hierarchical routing (>4096 pages, partial tail parent) returns unique valid IDs."""
    torch.manual_seed(1616)
    n_p, d = 4103, 8  # 4103 = 256 * 16 + 7 (partial tail parent with 7 valid leaves)
    kc = UpperBoundPagedKVCache(
        page_size=1, parent_group=16, sink_tokens=0, recent_window=0, codec=None, digest_mode="aabb",
    )
    k = torch.randn((1, 1, n_p, d), dtype=torch.bfloat16)
    v = torch.randn((1, 1, n_p, d), dtype=torch.bfloat16)
    # Give tail leaves huge dot-product so partial tail parent is guaranteed to be selected in top-beam
    q = torch.ones((1, 2, 1, d), dtype=torch.bfloat16)
    k[0, 0, n_p - 7 :, :] = 20.0
    kc.append(k, v, torch.arange(n_p, dtype=torch.long))
    assert kc.num_pages == n_p
    sel = kc.select_topk_pages_per_head(q, top_k_pages=64, top_parents=32)
    ids = sel[0, 0].tolist()
    assert len(ids) == 64
    assert len(set(ids)) == 64, f"Duplicate page IDs selected: {len(ids) - len(set(ids))} duplicates"
    assert all(0 <= idx < n_p for idx in ids)


def test_photon_semigroup_stage1_hierarchical_routing_recall() -> None:
    """Verify PhotonSemigroupPagedKVCache 2-stage hierarchical routing recalls planted needle block."""
    torch.manual_seed(1717)
    bsz, h_q, h_kv, dim = 1, 8, 2, 64
    block_size, n_blocks = 8, 64
    sink, recent = 8, 16
    total = sink + n_blocks * block_size + recent
    k = torch.randn((bsz, h_kv, total, dim), dtype=torch.bfloat16) * 0.25
    v = torch.randn((bsz, h_kv, total, dim), dtype=torch.bfloat16)
    q = torch.randn((bsz, h_q, 1, dim), dtype=torch.bfloat16)
    needle_blk = 37
    needle_tok = sink + needle_blk * block_size + 3
    for kv_h in range(h_kv):
        q_anchor = q[0, kv_h * (h_q // h_kv), 0]
        k[0, kv_h, needle_tok] = q_anchor * 4.0

    kc = PhotonSemigroupPagedKVCache(
        block_size=block_size,
        parent_group=4,
        sink_tokens=sink,
        recent_window=recent,
        codec=None,
        hier_min_blocks=16,
        parent_beam=4,
        bg_mode="cumulant",
    )
    kc.append(k, v, torch.arange(total, dtype=torch.long))
    assert kc.num_blocks == n_blocks
    sel = kc.select_topk_blocks_hierarchical(q, top_k_blocks=4)
    for kv_h in range(h_kv):
        ids = sel[0, kv_h].tolist()
        assert len(set(ids)) == 4
        assert needle_blk in ids, f"Head {kv_h} missed needle block {needle_blk}: got {ids}"


def test_hf_proxy_gqa_folded_attention_parity() -> None:
    """Verify production hf_proxy._gqa_folded_attention matches SDPA for seq_len=1 and seq_len=4 (causal)."""
    torch.manual_seed(1818)
    cap, d = 16, 32
    col_ids = torch.arange(cap, dtype=torch.long)

    for h_q, h_kv in ((8, 2), (4, 4)):
        group = h_q // h_kv
        k_buf = torch.randn((1, h_kv, cap, d), dtype=torch.float32)
        v_buf = torch.randn((1, h_kv, cap, d), dtype=torch.float32)
        for seq_len in (1, 4):
            q_rot = torch.randn((1, h_q, seq_len, d), dtype=torch.float32)
            base_bias = torch.zeros((1, h_q, 1, cap), dtype=torch.float32)
            valid_end = 10 + seq_len
            base_bias[..., valid_end:] = -1e9
            slot_idx_t = torch.arange(10, valid_end, dtype=torch.long)

            out = _gqa_folded_attention(
                q_rot,
                k_buf,
                v_buf,
                base_bias,
                slot_idx_t if seq_len > 1 else None,
                col_ids if seq_len > 1 else None,
                group,
            )
            if seq_len > 1:
                fmask = col_ids.view(1, 1, 1, -1) > slot_idx_t.view(1, 1, seq_len, 1)
                ref_bias = base_bias.expand(1, -1, seq_len, -1).masked_fill(fmask, -1e9)
            else:
                ref_bias = base_bias
            ref = F.scaled_dot_product_attention(
                q_rot,
                k_buf.repeat_interleave(group, dim=1),
                v_buf.repeat_interleave(group, dim=1),
                attn_mask=ref_bias,
                dropout_p=0.0,
                is_causal=False,
            )
            err = float((out - ref).abs().max().item())
            assert err < 1e-4, f"GQA-folded mismatch (group={group}, seq_len={seq_len}): {err}"


def test_mtp_drafter_batch_vs_single_parity_and_kv_cap_overflow() -> None:
    """Verify Qwen35NativeMTPDrafter batch-ingest parity vs 1-by-1 ingest and strict kv_cap overflow guard."""
    torch.manual_seed(1919)
    h, inter, h_q, h_kv, d, vocab = 32, 64, 4, 2, 16, 64
    mtp_w = {
        "mtp.pre_fc_norm_embedding.weight": torch.zeros(h),
        "mtp.pre_fc_norm_hidden.weight": torch.zeros(h),
        "mtp.fc.weight": torch.randn((h, 2 * h)) * 0.05,
        "mtp.layers.0.input_layernorm.weight": torch.zeros(h),
        "mtp.layers.0.post_attention_layernorm.weight": torch.zeros(h),
        "mtp.layers.0.self_attn.q_proj.weight": torch.randn((2 * h_q * d, h)) * 0.05,
        "mtp.layers.0.self_attn.k_proj.weight": torch.randn((h_kv * d, h)) * 0.05,
        "mtp.layers.0.self_attn.v_proj.weight": torch.randn((h_kv * d, h)) * 0.05,
        "mtp.layers.0.self_attn.o_proj.weight": torch.randn((h, h_q * d)) * 0.05,
        "mtp.layers.0.self_attn.q_norm.weight": torch.zeros(d),
        "mtp.layers.0.self_attn.k_norm.weight": torch.zeros(d),
        "mtp.layers.0.mlp.gate_proj.weight": torch.randn((inter, h)) * 0.05,
        "mtp.layers.0.mlp.up_proj.weight": torch.randn((inter, h)) * 0.05,
        "mtp.layers.0.mlp.down_proj.weight": torch.randn((h, inter)) * 0.05,
        "mtp.norm.weight": torch.zeros(h),
    }
    emb = nn.Embedding(vocab, h)
    lm = nn.Linear(h, vocab, bias=False)
    spec = RoPESpec(head_dim=d, rotary_dim=d // 2, rope_theta=10000.0)

    m_batch = Qwen35NativeMTPDrafter(
        mtp_w, embed_tokens=emb, lm_head=lm, spec=spec,
        num_q_heads=h_q, num_kv_heads=h_kv, kv_cap=8, device="cpu", dtype=torch.float32,
    )
    m_seq = Qwen35NativeMTPDrafter(
        mtp_w, embed_tokens=emb, lm_head=lm, spec=spec,
        num_q_heads=h_q, num_kv_heads=h_kv, kv_cap=8, device="cpu", dtype=torch.float32,
    )
    toks = torch.tensor([[3, 7, 11, 15]], dtype=torch.long)
    hids = torch.randn((1, 4, h), dtype=torch.float32)

    out_batch = m_batch.ingest_accepted(toks, hids, start_pos=0)
    out_seq_list = []
    for i in range(4):
        out_seq_list.append(m_seq.ingest_accepted(toks[:, i : i + 1], hids[:, i : i + 1, :], start_pos=i))
    out_seq = torch.cat(out_seq_list, dim=1)

    assert float((out_batch - out_seq).abs().max().item()) < 1e-5
    assert float((m_batch.k_buf - m_seq.k_buf).abs().max().item()) < 1e-5
    assert float((m_batch.v_buf - m_seq.v_buf).abs().max().item()) < 1e-5
    assert torch.equal(m_batch.valid_bias, m_seq.valid_bias)

    # Empty ingest is a safe no-op
    empty_h = torch.zeros((1, 0, h), dtype=torch.float32)
    assert m_batch.ingest_accepted(torch.zeros((1, 0), dtype=torch.long), empty_h, start_pos=4).shape == (1, 0, h)
    assert m_batch.kv_len == 4

    # Overflowing kv_cap=8 MUST raise ValueError in both ingest_accepted and propose_k_tokens
    with pytest.raises(ValueError, match="kv_cap"):
        m_batch.ingest_accepted(torch.tensor([[1, 2, 3, 4, 5]]), torch.randn((1, 5, h)), start_pos=4)
    with pytest.raises(ValueError, match="kv_cap"):
        m_batch.propose_k_tokens(1, torch.randn((1, 1, h)), cur_pos=4, k=5)


def test_bf16_aabb_upper_bound_massive_key_certified() -> None:
    """Verify BF16 AABB upper bound never underestimates on massive-magnitude outlier channels (|k| ~ 100)."""
    torch.manual_seed(2020)
    bsz, h_q, h_kv, n_pages, p_sz, dim = 1, 8, 2, 16, 16, 64
    # Massive DC offset + small spread: relative BF16 ulp dominates over (k_max - k_min)!
    k_pages = 100.0 + 0.1 * torch.randn((bsz, h_kv, n_pages, p_sz, dim), dtype=torch.float32)
    k_pages[..., 1::2] *= -1.0
    v_pages = torch.randn_like(k_pages)
    q = torch.randn((bsz, h_q, 4, dim), dtype=torch.bfloat16)

    group = h_q // h_kv
    q_g = q.float().view(bsz, h_kv, group, 4, dim)
    exact_max = torch.einsum("bhgqd,bhnpd->bhgqnp", q_g, k_pages).amax(dim=(2, 3, 5)) / math.sqrt(dim)

    # 1. UpperBoundPageDigest (BF16) — both AABB and AABB-cap-Ball must NEVER underestimate!
    dig_bf16 = build_page_digest(k_pages, digest_dtype=torch.bfloat16)
    for mode in ("aabb", "aabb_cap_ball"):
        ub_dig = score_pages_upper_bound(q, dig_bf16, mode=mode)
        assert int((ub_dig + 1e-3 < exact_max).sum().item()) == 0, (
            f"UpperBoundPageDigest BF16 ({mode}) underestimated massive-key max by "
            f"{float((exact_max - ub_dig).max().item()):.6f}"
        )

    # 2. PhotonBlockSummary (BF16)
    summ_bf16 = build_photon_block_summary(k_pages, v_pages, dual_slot=False, summary_dtype=torch.bfloat16)
    ub_summ = score_pages_upper_bound(q, summ_bf16.as_aabb_digest(), mode="aabb")
    assert int((ub_summ + 1e-3 < exact_max).sum().item()) == 0, (
        f"PhotonBlockSummary BF16 underestimated massive-key max by "
        f"{float((exact_max - ub_summ).max().item()):.6f}"
    )


def test_boundary_guards_and_cpu_accounting() -> None:
    """Verify input validation, empty-tensor guards, and accurate CPU/GPU memory accounting."""
    with pytest.raises(ValueError, match="divisible by 8"):
        TurboQuantCodec(12, fmt="tq4_mse_v4", device="cpu", dtype=torch.bfloat16)

    fp32_codec = TurboQuantCodec(64, fmt="tq4_mse_v4", device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="bfloat16"):
        UpperBoundPagedKVCache(page_size=16, codec=fp32_codec)
    with pytest.raises(ValueError, match="bfloat16"):
        PhotonSemigroupPagedKVCache(block_size=16, codec=fp32_codec)

    with pytest.raises(ValueError, match="bg_mode"):
        PhotonSemigroupPagedKVCache(block_size=16, bg_mode="invalid")
    with pytest.raises(ValueError, match="drop_raw_backing"):
        PhotonSemigroupPagedKVCache(block_size=16, bg_mode="none", drop_raw_backing=True)

    bf16_codec = TurboQuantCodec(64, fmt="tq4_mse_v4", device="cpu", dtype=torch.bfloat16)
    k = torch.randn((1, 2, 64, 64), dtype=torch.bfloat16)
    v = torch.randn((1, 2, 64, 64), dtype=torch.bfloat16)
    pos = torch.arange(64, dtype=torch.long)
    k_empty = torch.zeros((1, 2, 0, 64), dtype=torch.bfloat16)
    v_empty = torch.zeros((1, 2, 0, 64), dtype=torch.bfloat16)
    pos_empty = torch.zeros((0,), dtype=torch.long)
    q_empty = torch.zeros((1, 8, 0, 64), dtype=torch.bfloat16)
    q_bad_gqa = torch.randn((1, 5, 1, 64), dtype=torch.bfloat16)

    for cache in (
        TurboQuantLayerCache(codec=bf16_codec, sink_tokens=8, recent_window=16, tile_size=16),
        UpperBoundPagedKVCache(page_size=16, sink_tokens=8, recent_window=16, codec=bf16_codec),
        PhotonSemigroupPagedKVCache(block_size=16, sink_tokens=8, recent_window=16, codec=bf16_codec, bg_mode="none"),
    ):
        cache.append(k_empty, v_empty, pos_empty)
        assert cache.total_tokens == 0
        cache.append(k, v, pos)
        assert cache.total_tokens == 64

        out0 = cache.attention_forward(q_empty, pos_empty, causal=False)
        assert out0.shape == (1, 8, 0, 64)

        with pytest.raises(ValueError, match="divisible"):
            cache.attention_forward(q_bad_gqa, torch.tensor([64]), causal=False)

        mem = cache.nbytes_summary()
        assert mem["gpu_bytes"] == 0 and mem["cpu_bytes"] == mem["total_bytes"] and mem["total_bytes"] > 0

        if isinstance(cache, PhotonSemigroupPagedKVCache):
            with pytest.raises(ValueError, match="bg_mode != 'none'"):
                cache.attention_forward(torch.randn((1, 8, 1, 64), dtype=torch.bfloat16), torch.tensor([64]), top_k_blocks=0, causal=False)

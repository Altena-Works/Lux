"""CPU tests for 2D Ragged KV Page Table, Qwen3.5-4B hybrid retrofit proxy, and calibration."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np

from photon_r.core.rope_dc import RoPESpec
from photon_r.engine.attention_ref import (
    full_kv_attention_reference,
    ragged_photon_attention_reference,
)
from photon_r.engine.page_table import (
    FLAG_CIRCUIT_PROMOTED,
    FLAG_DUAL_SLOT,
    TIER_COARSE_16,
    TIER_RAW,
    RaggedKVPageTable,
    pack_page_descriptor,
    unpack_page_descriptor,
)
from photon_r.retrofit.calibration import (
    WSDConfig,
    compute_query_weighted_svd,
    generate_synthetic_needles,
    wsd_learning_rate,
)
from photon_r.retrofit.config import (
    RetrofitConfig,
    deepseek_v41_profile,
    profile_from_hf_config,
    qwen35_4b_profile,
)
from photon_r.retrofit.hf_proxy import PhotonAttentionProxy, attach_photon_r, detach_photon_r


def test_atomic_64bit_page_descriptor_roundtrip() -> None:
    desc = pack_page_descriptor(
        phys_page_id=0x123456789AB,
        tier=TIER_COARSE_16,
        slot_count=2,
        flags=FLAG_DUAL_SLOT | FLAG_CIRCUIT_PROMOTED,
    )
    assert desc.dtype == np.uint64
    pid, tier, slots, flags = unpack_page_descriptor(desc)
    assert pid == 0x123456789AB
    assert tier == TIER_COARSE_16
    assert slots == 2
    assert flags == (FLAG_DUAL_SLOT | FLAG_CIRCUIT_PROMOTED)


def test_ragged_page_table_staging_tail_and_exact_raw_equivalence() -> None:
    """Verify Staging Tail (73 tokens -> 4 sink + 4*16 blocks + 5 tail) and exact Raw match."""
    rng = np.random.default_rng(11)
    # Qwen3.5-4B head geometry scaled to 4 Q / 2 KV heads, head_dim=64, rotary_dim=16 (0.25)
    spec = RoPESpec(head_dim=64, rotary_dim=16, rope_theta=1_000_000.0)
    n_kv, n_q, seq_len = 2, 4, 73
    mu_k = rng.standard_normal((n_kv, spec.head_dim)) * 4.0
    mu_v = np.zeros((n_kv, spec.head_dim))
    all_k = mu_k[:, None, :] + rng.standard_normal((n_kv, seq_len, spec.head_dim)) * 0.5
    all_v = rng.standard_normal((n_kv, seq_len, spec.head_dim))
    positions = np.arange(seq_len, dtype=np.int64)

    pt = RaggedKVPageTable(
        layer_id=3,
        num_kv_heads=n_kv,
        spec=spec,
        mu_k=mu_k,
        mu_v=mu_v,
        block_size=16,
        sink_tokens=4,
        recent_window_tokens=32,  # 2 recent blocks stay Raw; older 2 blocks auto-demote to Tier 2
        dual_slot=True,
    )
    for t in range(seq_len):
        pt.append_token(all_k[:, t, :], all_v[:, t, :], position=t)

    assert pt.total_tokens == 73
    assert pt.num_closed_blocks == 4
    assert pt.staging_tail_len == 5  # 73 - 4 - 64 == 5
    assert abs(pt.total_effective_mass() - 73.0) < 1e-11

    # Older blocks 0 and 1 should be auto-demoted to Tier 2; blocks 2 and 3 remain Tier 0
    assert unpack_page_descriptor(pt.descriptors[0])[1] == TIER_COARSE_16
    assert unpack_page_descriptor(pt.descriptors[1])[1] == TIER_COARSE_16
    assert unpack_page_descriptor(pt.descriptors[2])[1] == TIER_RAW
    assert unpack_page_descriptor(pt.descriptors[3])[1] == TIER_RAW

    # Promote blocks 0 and 1 back to Tier 0 -> Ragged Attention matches Full-KV bit-for-bit!
    pt.promote_to_raw(0)
    pt.promote_to_raw(1)
    q_pre = rng.standard_normal((n_q, spec.head_dim))
    out_full = full_kv_attention_reference(q_pre, seq_len, all_k, all_v, positions, pt)
    out_ragged, comp_attn = ragged_photon_attention_reference(q_pre, seq_len, pt)
    assert len(comp_attn) == 0
    assert np.max(np.abs(out_ragged - out_full)) < 1e-12

    # Force demote block 0 and verify Circuit Breaker auto-promotes after 3 high-attention steps
    assert pt.demote_to_compressed(0, force=True)
    assert unpack_page_descriptor(pt.descriptors[0])[1] == TIER_COARSE_16
    for _ in range(2):
        assert pt.step_circuit_breaker({0: 0.62}) == []
    assert pt.step_circuit_breaker({0: 0.62}) == [0]
    assert unpack_page_descriptor(pt.descriptors[0])[1] == TIER_RAW


def test_qwen35_4b_hybrid_introspection_and_reversible_retrofit() -> None:
    """Verify Qwen3.5-4B (24 Gated DeltaNet + 8 Full Attn, partial_rotary=0.25) auto-attach/detach."""
    prof = qwen35_4b_profile()
    assert prof.num_hidden_layers == 32
    assert prof.rotary_dim == 64 and prof.nope_dim == 192
    assert prof.kv_source_layers == (3, 7, 11, 15, 19, 23, 27, 31)

    ds41 = deepseek_v41_profile()
    assert ds41.kv_source_layers == (2, 8, 14, 20)
    assert ds41.rotary_dim == 64 and ds41.nope_dim == 512

    # Mock a HF Qwen3.5 VLM wrapper with `text_config` and `model.language_model.layers`
    class DummyAttn:
        def __init__(self, lid: int) -> None:
            self.lid = lid
            self.calls = 0

        def __call__(self, hidden_states, **kwargs):
            self.calls += 1
            return hidden_states

    layers = []
    for i in range(32):
        if (i + 1) % 4 == 0:
            layers.append(SimpleNamespace(self_attn=DummyAttn(i)))
        else:
            layers.append(SimpleNamespace(linear_attn=DummyAttn(i)))

    text_cfg = SimpleNamespace(
        model_type="qwen3_5_text",
        num_hidden_layers=32,
        hidden_size=2560,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        partial_rotary_factor=0.25,
        rope_theta=1_000_000.0,
        max_position_embeddings=262_144,
        full_attention_interval=4,
    )
    mock_model = SimpleNamespace(
        config=SimpleNamespace(text_config=text_cfg, _name_or_path="Qwen/Qwen3.5-4B"),
        model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)),
    )

    inferred = profile_from_hf_config(mock_model.config)
    assert inferred.rotary_dim == 64 and inferred.nope_dim == 192
    assert inferred.kv_source_layers == (3, 7, 11, 15, 19, 23, 27, 31)

    orig_layer3_attn = layers[3].self_attn
    handle = attach_photon_r(mock_model, retrofit_config=RetrofitConfig(bypass_below_tokens=2048))
    assert handle.wrapped_layer_ids == (3, 7, 11, 15, 19, 23, 27, 31)
    assert isinstance(layers[3].self_attn, PhotonAttentionProxy)
    # Linear attention layer 0 was NOT touched!
    assert not hasattr(layers[0], "self_attn")

    # Short prompt triggers zero-overhead bypass
    x_short = np.zeros((1, 512, 2560), dtype=np.float32)
    out = layers[3].self_attn(x_short)
    assert out is x_short
    assert layers[3].self_attn.bypass_count == 1
    assert layers[3].self_attn.photon_count == 0

    # Long prompt enters PHOTON path
    x_long = np.zeros((1, 4096, 2560), dtype=np.float32)
    layers[3].self_attn(x_long)
    assert layers[3].self_attn.photon_count == 1

    # Detach restores exact original object identity
    detach_photon_r(handle)
    assert layers[3].self_attn is orig_layer3_attn
    assert not handle.active


def test_calibration_query_weighted_svd_wsd_and_needles() -> None:
    """Verify query-weighted SVD preserves low-variance high-query-salience Needle directions."""
    rng = np.random.default_rng(77)
    d = 32
    # Keys have huge noise in dim 0..7, tiny Needle signal in dim 8
    keys = np.zeros((400, d), dtype=np.float64)
    keys[:, :8] = rng.standard_normal((400, 8)) * 5.0
    keys[:, 8] = rng.standard_normal(400) * 0.2
    # Queries care overwhelmingly about dim 8!
    queries = np.zeros((400, d), dtype=np.float64)
    queries[:, :8] = rng.standard_normal((400, 8)) * 0.01
    queries[:, 8] = rng.standard_normal(400) * 50.0

    mu_k, enc, dec, _ = compute_query_weighted_svd(queries, keys, rank=4)
    # Biorthogonality: enc.T @ dec == I_r
    assert np.allclose(enc.T @ dec, np.eye(4), atol=1e-10)
    # Query-weighted low-rank reconstruction hits the theoretical Eckart-Young floor (~0.01)
    # from the 4 dropped noise dims (sqrt(4) * 5.0 * 0.01 / (0.2 * 50.0) = 0.010)
    keys_hat = mu_k[None, :] + ((keys - mu_k[None, :]) @ enc) @ dec.T
    dots_exact = np.sum(queries * keys, axis=-1)
    dots_hat = np.sum(queries * keys_hat, axis=-1)
    rel_err = float(np.linalg.norm(dots_exact - dots_hat) / np.linalg.norm(dots_exact))
    assert rel_err < 0.015
    # And the Needle dim 8 itself is recovered to >99.9% accuracy (0.05% finite-sample cross-cov)
    needle_err = float(np.linalg.norm(keys[:, 8] - keys_hat[:, 8]) / np.linalg.norm(keys[:, 8]))
    assert needle_err < 1e-3

    # Contrast: isotropic rank-4 PCA misses dim 8 completely (>95% dot-product error!)
    _, _, vt_iso = np.linalg.svd(keys - mu_k[None, :], full_matrices=False)
    v_iso = vt_iso[:4].T
    keys_iso = mu_k[None, :] + ((keys - mu_k[None, :]) @ v_iso) @ v_iso.T
    dots_iso = np.sum(queries * keys_iso, axis=-1)
    rel_err_iso = float(np.linalg.norm(dots_exact - dots_iso) / np.linalg.norm(dots_exact))
    assert rel_err_iso > 0.95

    # WSD schedule checks: 10% cooldown & 0.2x output-head LR
    cfg = WSDConfig(total_steps=100, peak_lr=2e-4, min_lr=1e-5, warmup_fraction=0.05, cooldown_fraction=0.10)
    assert abs(wsd_learning_rate(50, cfg) - 2e-4) < 1e-12
    assert abs(wsd_learning_rate(50, cfg, is_output_head=True) - 4e-5) < 1e-12
    assert abs(wsd_learning_rate(100, cfg) - 1e-5) < 1e-12

    needles = generate_synthetic_needles(10, seed=1, bilingual=True)
    assert len(needles) == 10
    assert any("拠点-" in n.sentence for n in needles)
    assert all(n.entropy_bits > 37.0 for n in needles)

"""Full End-to-End PyTorch CPU test suite (ZERO GPU usage) for PHOTON-R."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch

from photon_r.benchmarks.suite import MiniQwen35Model
from photon_r.cli import _guard_device, main as cli_main
from photon_r.core.rope_dc import RoPESpec
from photon_r.engine.runtime import PhotonREngine
from photon_r.retrofit.calibration import WSDConfig
from photon_r.retrofit.config import RetrofitConfig, deepseek_v41_profile, qwen35_4b_profile
from photon_r.retrofit.trainer import PhotonCalibrator
from photon_r.torch_core.adapter import PhotonAdapterBundle
from photon_r.torch_core.phrase_drafter import FrozenTargetPhraseDrafter
from photon_r.torch_core.ragged_kv import (
    TorchRaggedKVCache,
    merge_sparse_inclusion_exclusion_torch,
    ragged_attention_forward,
)
from photon_r.torch_core.rope_ops import (
    apply_dc_filter_torch,
    apply_rope_partial_torch,
    compose_relative_blocks_torch,
    compress_relative_phase_key_torch,
    dc_filter_matrix_torch,
    reconstruct_separated_dc_dot_torch,
    yarn_frequencies_torch,
)
from photon_r.torch_core.t2mlr_torch import TorchT2MLRBridge


def test_torch_rope_semigroup_and_separated_dc_exact() -> None:
    """Verify PyTorch partial-RoPE semigroup composition and Delta_DC == 0 on Qwen3.5 & DS4.1."""
    torch.manual_seed(0)
    for spec in (
        RoPESpec(head_dim=256, rotary_dim=64, rope_theta=1_000_000.0),
        RoPESpec(head_dim=128, rotary_dim=64, rope_theta=10_000.0, yarn_factor=16.0, yarn_original_max_pos=65_536),
    ):
        omega = yarn_frequencies_torch(spec)
        mu_k = torch.randn(spec.head_dim) * 10.0
        raw_k = mu_k.unsqueeze(0) + torch.randn(16, spec.head_dim) * 0.5
        pos = torch.arange(500, 516, dtype=torch.float32)
        w_u = torch.full((16,), 1.0 / 16.0)

        # Semigroup: 4 children of size 4 -> 1 parent of size 16
        c_rels, c_centers = [], []
        for g in range(4):
            ck, cc = compress_relative_phase_key_torch(
                raw_k[4 * g : 4 * (g + 1)],
                pos[4 * g : 4 * (g + 1)],
                torch.full((4,), 0.25),
                mu_k,
                spec,
                omega=omega,
            )
            c_rels.append(ck)
            c_centers.append(cc)
        p_rel, p_center = compose_relative_blocks_torch(
            torch.stack(c_rels, dim=0),
            torch.stack(c_centers, dim=0),
            torch.full((4,), 4.0),
            spec,
            omega=omega,
        )
        d_rel, d_center = compress_relative_phase_key_torch(raw_k, pos, w_u, mu_k, spec, omega=omega)
        assert torch.allclose(p_center, d_center, atol=1e-5)
        assert torch.allclose(p_rel, d_rel, atol=1e-4)

        # Separated DC dot product matches exact block mean dot product
        q_pre = torch.randn(3, spec.head_dim)
        q_pos = torch.tensor([1000.0, 2000.0, 5000.0])
        q_rot = apply_rope_partial_torch(q_pre, q_pos, spec, omega=omega)
        k_rot = apply_rope_partial_torch(raw_k, pos, spec, omega=omega)
        exact_mean_dot = (q_rot @ k_rot.T).mean(dim=-1, keepdim=True)  # (3, 1)

        psi_c, psi_s = dc_filter_matrix_torch(pos, w_u, d_center, spec, omega=omega)
        sep_dot = reconstruct_separated_dc_dot_torch(
            q_pre,
            q_pos,
            d_rel.unsqueeze(0),
            d_center.unsqueeze(0),
            mu_k,
            psi_c.unsqueeze(0),
            psi_s.unsqueeze(0),
            spec,
            omega=omega,
        )
        assert torch.allclose(sep_dot, exact_mean_dot, atol=1e-3, rtol=1e-4)


def test_adapter_bundle_zero_breaker_and_safetensors_roundtrip(tmp_path: Path) -> None:
    """Verify structural Zero-Breaker on Torch PhotonAdapterBundle + FP32 safetensors I/O."""
    torch.manual_seed(7)
    prof = qwen35_4b_profile()
    bundle = PhotonAdapterBundle(prof, bottleneck_dim=32, lora_rank=4)
    # Check adapter parameter footprint is tiny relative to 4B base (~0.02%)
    assert bundle.num_parameters() < 2_000_000

    layer3 = bundle.get_layer(3)
    mu_k = torch.randn(prof.num_key_value_heads, prof.head_dim) * 3.0
    mu_v = torch.randn(prof.num_key_value_heads, prof.head_dim)
    layer3.set_centroids(mu_k, mu_v)

    # Tier 0 bias is strictly pinned to 0.0
    assert torch.all(layer3.get_full_tier_bias()[:, 0] == 0.0)

    # Zero-Breaker audit on compressed Dual-Slot keys across 1,000 random + adversarial queries
    k_pre = mu_k.view(1, -1, 1, prof.head_dim) + torch.randn(1, prof.num_key_value_heads, 16, prof.head_dim)
    v_in = torch.randn(1, prof.num_key_value_heads, 16, prof.head_dim)
    pos = torch.arange(200, 216, dtype=torch.long)
    rec = layer3.compress_block(k_pre, v_in, pos, block_id=0, dual_slot=True)

    # Reconstruct effective Post-RoPE key for slot 1 & slot 2 on KV head 0
    k_raw_post = apply_rope_partial_torch(k_pre[0, 0], pos.to(torch.float32), layer3.spec, omega=layer3.omega)
    for k_rel, pc, ps in (
        (rec.k1_rel[0, 0], rec.psi1_cos[0, 0], rec.psi1_sin[0, 0]),
        (rec.k2_rel[0, 0], rec.psi2_cos[0, 0], rec.psi2_sin[0, 0]),  # type: ignore[index]
    ):
        mu_f = apply_dc_filter_torch(mu_k[0], pc, ps, layer3.spec)
        k_eff = apply_rope_partial_torch(k_rel + mu_f, rec.p_bar, layer3.spec, omega=layer3.omega)
        q_test = torch.cat([torch.randn(1000, prof.head_dim) * 5.0, k_eff.unsqueeze(0) * 20.0], dim=0)
        max_raw = (q_test @ k_raw_post.T).max(dim=-1).values
        comp_s = q_test @ k_eff
        assert float((comp_s - max_raw).max().item()) <= 1e-3  # fp32 tolerance, zero Breaker Spike!

    # Safetensors save & reload bit-exact
    ckpt = tmp_path / "photon_r_qwen35_4b.safetensors"
    bundle.save_safetensors(ckpt)
    assert ckpt.exists()
    bundle2 = PhotonAdapterBundle(prof, bottleneck_dim=32, lora_rank=4)
    bundle2.load_safetensors(ckpt)
    for k, v in bundle.state_dict().items():
        assert torch.equal(v, bundle2.state_dict()[k])


def test_mini_qwen35_raw_equivalence_and_lossless_phrase_speculative() -> None:
    """Prove 100% bit-exact greedy equivalence (Raw PHOTON == Full-KV, and Drafter == No-Drafter)."""
    model = MiniQwen35Model(vocab_size=128, hidden_size=64, num_layers=8, num_q_heads=4, num_kv_heads=2, head_dim=32)
    prompt = torch.randint(0, 128, (1, 48))

    # 1. Exact Full-KV baseline greedy generation (10 tokens)
    model.reset_full_caches()
    with torch.no_grad():
        out = model(prompt, position_ids=torch.arange(48).unsqueeze(0), use_full_cache=True)
        tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        ref_gen = []
        pos_i = 48
        for _ in range(10):
            ref_gen.append(tok)
            out = model(torch.tensor([[tok]]), position_ids=torch.tensor([[pos_i]]), use_full_cache=True)
            pos_i += 1
            tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
    model.reset_full_caches()

    # 2. PhotonREngine with recent_window >= total length (all blocks stay Tier-0 Raw)
    #    -> MUST match Full-KV baseline 100% token-for-token!
    engine_raw = PhotonREngine(
        model,
        profile=model.profile,
        retrofit_config=RetrofitConfig(
            bypass_below_tokens=0,
            recent_window_tokens=128,
            enable_t2mlr_bridge=False,
        ),
    )
    seq_photon_raw, _ = engine_raw.generate(prompt, max_new_tokens=10, chunk_size=24, force_photon=True)
    engine_raw.detach()
    assert seq_photon_raw[0, 48:].tolist() == ref_gen

    # 3. PhotonREngine with compressed blocks (Tier 2) WITHOUT drafter vs WITH Phrase Drafter
    #    -> MUST produce IDENTICAL token stream (100% lossless speculative verification + rollback!)
    adapters = PhotonAdapterBundle(model.profile, bottleneck_dim=16, lora_rank=4)
    rcfg_comp = RetrofitConfig(
        bypass_below_tokens=0,
        sink_tokens=4,
        recent_window_tokens=16,
        enable_t2mlr_bridge=False,
    )
    eng_no_draft = PhotonREngine(model, profile=model.profile, adapters=adapters, retrofit_config=rcfg_comp)
    seq_no_draft, stats_no = eng_no_draft.generate(prompt, max_new_tokens=12, chunk_size=24, force_photon=True)
    eng_no_draft.detach()

    # Craft a phrase vocab containing BOTH matching and deliberately wrong phrases to test rollback!
    target_out_tokens = seq_no_draft[0, 48:].tolist()
    phrases = [
        target_out_tokens[1:4],  # Matches real target continuation -> accepted!
        [127, 126, 125],  # Wrong phrase -> tests KV rollback!
        target_out_tokens[4:7],
        [0, 1, 2],
    ]
    drafter = FrozenTargetPhraseDrafter(
        hidden_size=model.profile.hidden_size, phrase_vocab=phrases, bottleneck_dim=32, max_tree_nodes=8
    )
    eng_draft = PhotonREngine(
        model, profile=model.profile, adapters=adapters, drafter=drafter, retrofit_config=rcfg_comp
    )
    seq_draft, stats_draft = eng_draft.generate(prompt, max_new_tokens=12, chunk_size=24, force_photon=True)
    eng_draft.detach()

    assert seq_draft[0, 48:].tolist() == target_out_tokens
    assert stats_draft.generated_tokens == 12
    assert stats_no.reroute_events >= 1


def test_wsd_two_stage_calibration_and_frozen_base_weights(tmp_path: Path) -> None:
    """Run Stage-1/Stage-2 WSD calibration on MiniQwen35Model on CPU; verify MSE drops & base is frozen."""
    model = MiniQwen35Model(vocab_size=128, hidden_size=64, num_layers=8, num_q_heads=4, num_kv_heads=2, head_dim=32)
    base_snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}

    cal = PhotonCalibrator(model, model.profile, bottleneck_dim=24, lora_rank=4)
    batches = [torch.randint(0, 128, (1, 72)) for _ in range(2)]
    save_file = tmp_path / "mini_qwen35_adapter.safetensors"
    report = cal.calibrate(
        batches,
        wsd_config=WSDConfig(total_steps=18, peak_lr=5e-3, min_lr=5e-4),
        block_size=16,
        sink_tokens=4,
        recent_window_tokens=16,
        save_path=save_file,
    )
    assert report.layers_calibrated == 2  # L3 and L7 only!
    assert report.final_attn_mse <= report.initial_attn_mse
    assert save_file.exists()

    # Verify 100% of base model weights remain bit-identical!
    for k, v in model.state_dict().items():
        assert torch.equal(v, base_snapshot[k])


def test_torch_t2mlr_and_ds41_merged_softmax_and_cli_guard() -> None:
    """Verify TorchT2MLRBridge FP32 stability, DS4.1 sparse+bg merge, and GPU CLI safety guard."""
    bridge = TorchT2MLRBridge(hidden_size=64, num_streams=4, h_min=8.0, h_max=4096.0)
    bridge.reset_state(batch_size=1, device="cpu")
    for _ in range(50):
        state, shift = bridge.update_chunk(torch.randn(1, 16, 64) * 5.0)
        assert state.dtype == torch.float32
        assert torch.isfinite(state).all()
        assert 0.0 <= shift <= 2.0 + 1e-5

    # DeepSeek-V4.1 sparse + residual background merged Softmax with disabled slot (mass=0)
    out_with_zero = merge_sparse_inclusion_exclusion_torch(
        raw_logits=torch.tensor([[1.0, 2.0]]),
        raw_values=torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]),
        bg_logits=torch.tensor([[100.0, 0.5]]),  # slot 0 has huge logit but mass=0 -> MUST be ignored!
        bg_values=torch.tensor([[[999.0, 999.0], [0.5, 0.5]]]),
        bg_residual_masses=torch.tensor([[0.0, 14.0]]),
        attn_sink_logits=torch.tensor([0.0]),
    )
    assert torch.isfinite(out_with_zero).all()
    assert float(out_with_zero.abs().max().item()) < 1.0  # 999.0 slot completely excluded!

    # GPU safety guard blocks accidental CUDA launch
    with pytest.raises(RuntimeError, match="GPU execution blocked"):
        _guard_device("cuda:0", confirm_gpu=False)
    assert _guard_device("cpu", confirm_gpu=False) == "cpu"

    # CLI info and benchmark-cpu run cleanly on CPU
    assert cli_main(["info"]) == 0
    assert cli_main(["benchmark-cpu", "--steps", "10"]) == 0

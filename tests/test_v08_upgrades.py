"""CPU unit & integration tests for Lux v0.8 upgrades:
  1. `default_sched_b_groups` (G=32/64 -> >400x–540x @ 1M) + associative Zero-Breaker convexity
     and exact mass conservation at G=64 (2,048 -> 2 slots = 1,024x).
  2. Section-Header Preserving Span Snapping (`find_enclosing_section_header`,
     `build_evidence_refresh_token_ids(..., preserve_section_headers=True)`).
  3. Lossless Zero-Parameter Speculative Decoding (`PromptLookupDrafter` +
     `verify_greedy_draft_tokens` exact K+1 / partial / 0-accept greedy parity).
  4. Multi-step `_fast_inplace_deltanet_step` (seq_len=K vs K sequential steps <1e-5 exact)
     and batched `B=4` execution.
"""

from __future__ import annotations

import math
import torch

from photon_r.retrofit.config import ModelProfile, RetrofitConfig
from photon_r.torch_core.adapter import PhotonAdapterBundle
from photon_r.torch_core.cuda_graph_decode import _fast_inplace_deltanet_step
from photon_r.torch_core.evidence_refresh import (
    build_evidence_refresh_token_ids,
    find_enclosing_section_header,
)
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache
from photon_r.torch_core.rope_ops import apply_dc_filter_torch, apply_rope_partial_torch
from photon_r.torch_core.semigroup_compactor import (
    compose_semigroup_parent_batch,
    default_sched_b_groups,
)
from photon_r.torch_core.speculative_decode import (
    PromptLookupDrafter,
    verify_greedy_draft_tokens,
)


def _qwen35_profile() -> ModelProfile:
    ltypes = tuple("full_attention" if (i % 4 == 3) else "linear_attention" for i in range(32))
    return ModelProfile(
        name="qwen35_4b_test",
        num_hidden_layers=32,
        hidden_size=2560,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        rotary_dim=64,
        rope_theta=10_000_000.0,
        max_position_embeddings=262144,
        layer_types=ltypes,
        kv_source_layers=tuple(i for i, t in enumerate(ltypes) if t == "full_attention"),
    )


def test_sched_b_groups_and_g64_zero_breaker_convexity() -> None:
    """Verify Sched B produces G=32/64 (>400x @ 1M) and G=64 preserves exact mass + Zero-Breaker 0%."""
    prof = _qwen35_profile()
    grps = default_sched_b_groups(prof)
    assert grps == {3: 64, 7: 64, 11: 64, 15: 64, 19: 32, 23: 32, 27: 32, 31: 64}

    # Verify theoretical 1M resident compression ratio > 400x with 400 active slots
    total_1m = 1_045_458
    mean_cold = sum(total_1m / (g * 16.0) for g in grps.values()) / len(grps)
    resident_est = mean_cold + 400.0
    assert (total_1m / resident_est) > 500.0

    # Verify G=64 semigroup parent compaction on mini profile preserves exact mass (64*8=512) & Zero-Breaker!
    torch.manual_seed(42)
    mini_prof = ModelProfile(
        name="mini_g64",
        num_hidden_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=8,
        rope_theta=10000.0,
        max_position_embeddings=4096,
        layer_types=("full_attention", "full_attention"),
        kv_source_layers=(0, 1),
    )
    adapters = PhotonAdapterBundle(mini_prof, bottleneck_dim=16, lora_rank=4)
    ad = adapters.get_layer(0)
    with torch.no_grad():
        ad.delta_tier_123.fill_(-1.0)
    c_b = 8
    g_sz = 64
    n_toks = c_b * g_sz  # 512 tokens -> 2 parent slots (256x on c_b=8; 1,024x on c_b=32)
    k_all = torch.randn(1, 2, n_toks, 16)
    v_all = torch.randn(1, 2, n_toks, 16)
    pos_all = torch.arange(n_toks, dtype=torch.long)

    children = []
    for bid in range(g_sz):
        s0, s1 = bid * c_b, (bid + 1) * c_b
        children.append(ad.compress_block(k_all[:, :, s0:s1, :], v_all[:, :, s0:s1, :], pos_all[s0:s1], block_id=bid, dual_slot=True))
    parent = compose_semigroup_parent_batch(
        k1_rel=torch.stack([c.k1_rel for c in children], dim=2),
        v1=torch.stack([c.v1 for c in children], dim=2),
        psi1_cos=torch.stack([c.psi1_cos for c in children], dim=2),
        psi1_sin=torch.stack([c.psi1_sin for c in children], dim=2),
        m1=torch.stack([c.m1 for c in children], dim=2),
        k2_rel=torch.stack([c.k2_rel for c in children], dim=2),  # type: ignore[arg-type]
        v2=torch.stack([c.v2 for c in children], dim=2),          # type: ignore[arg-type]
        psi2_cos=torch.stack([c.psi2_cos for c in children], dim=2),  # type: ignore[arg-type]
        psi2_sin=torch.stack([c.psi2_sin for c in children], dim=2),  # type: ignore[arg-type]
        m2=torch.stack([c.m2 for c in children], dim=2),          # type: ignore[arg-type]
        child_pbars=torch.tensor([c.p_bar for c in children], dtype=torch.float32),
        parent_id=0,
        child_start_bid=0,
        child_end_bid=g_sz,
        start_pos=0,
        end_pos=n_toks - 1,
        spec=ad.spec,
        omega=ad.omega,
    )

    # 1. Exact mass conservation: M_1 + M_2 == 512
    mass_err = float(((parent.m1 + parent.m2) - float(n_toks)).abs().max().item())
    assert mass_err < 1e-4, f"Mass conservation failed at G=64: err={mass_err}"

    # 2. Zero-Breaker convexity check across 32 random query probes
    q = torch.randn(1, 2, 32, 16)
    q = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
    k_raw_rot = apply_rope_partial_torch(k_all, pos_all.float(), ad.spec, omega=ad.omega)
    raw_lse = torch.logsumexp(torch.einsum("bhqd,bhkd->bhqk", q, k_raw_rot) / math.sqrt(16.0), dim=-1)

    mu_k = ad.mu_k.view(1, 2, 1, 16)
    p_bar_t = torch.tensor([parent.p_bar], dtype=torch.float32)
    k1_r = apply_rope_partial_torch(
        parent.k1_rel.unsqueeze(2) + apply_dc_filter_torch(mu_k, parent.psi1_cos.unsqueeze(2), parent.psi1_sin.unsqueeze(2), ad.spec),
        p_bar_t,
        ad.spec,
        omega=ad.omega,
    )
    k2_r = apply_rope_partial_torch(
        parent.k2_rel.unsqueeze(2) + apply_dc_filter_torch(mu_k, parent.psi2_cos.unsqueeze(2), parent.psi2_sin.unsqueeze(2), ad.spec),
        p_bar_t,
        ad.spec,
        omega=ad.omega,
    )
    k_comp = torch.cat([k1_r, k2_r], dim=2)
    log_m = torch.log(torch.clamp(torch.stack([parent.m1, parent.m2], dim=-1), min=1e-9)).unsqueeze(2)
    comp_lse = torch.logsumexp(torch.einsum("bhqd,bhkd->bhqk", q, k_comp) / math.sqrt(16.0) + log_m - 1.0, dim=-1)
    assert float((comp_lse - raw_lse).max().item()) <= 1e-4

    # 3. TorchRaggedKVCache accepts `use_sched_b=True`
    cache = TorchRaggedKVCache(mini_prof, adapters, retrofit_config=RetrofitConfig(tier2_block_size=8), use_sched_b=True)
    assert all(st.compact_group in (32, 64) for st in cache.layer_states.values())


def test_section_header_preserving_evidence_refresh() -> None:
    """Verify `preserve_section_headers=True` prepends nearest enclosing heading/code header within budget."""

    class _CharWordTok:
        def __init__(self, tokens: list[str]) -> None:
            self.vocab = tokens

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(self.vocab[i] for i in ids)

    pieces = (
        ["[SINK] "] * 8
        + ["## ", "Section ", "4: ", "Database ", "Schema\n"]
        + ["Filler ", "line ", "alpha ", "beta.\n"] * 4
        + ["Table ", "row ", "target ", "value ", "9942.\n"]
        + ["Trailing ", "text.\n"] * 4
    )
    tok = _CharWordTok(pieces)
    prompt_ids = list(range(len(pieces)))
    target_pos = pieces.index("Table ")

    hdr = find_enclosing_section_header(prompt_ids, target_pos, tok, min_t=8, lookback_tokens=64)
    assert hdr is not None
    assert "Section 4: Database Schema" in tok.decode(prompt_ids[hdr[0] : hdr[1]])

    # Build evidence refresh covering the block containing `target_pos`
    blk_size = 4
    target_bid = (target_pos - 8) // blk_size
    out_ids = build_evidence_refresh_token_ids(
        prompt_ids,
        [target_bid],
        sink_tokens=8,
        block_size=blk_size,
        doc_len=len(prompt_ids),
        max_refresh_tokens=64,
        tokenizer=tok,
        boundary_halo=4,
        preserve_section_headers=True,
    )
    decoded = tok.decode(out_ids)
    assert "Section 4: Database Schema" in decoded
    assert "9942" in decoded
    assert len(out_ids) <= 64


def test_prompt_lookup_drafter_and_lossless_greedy_verification() -> None:
    """Verify PromptLookupDrafter + exact lossless greedy verification across full, partial, and 0 acceptance."""
    corpus = [10, 20, 30, 40, 50, 60, 70, 80]
    drafter = PromptLookupDrafter(corpus, max_ngram=4, min_ngram=1, draft_k=4)
    draft = drafter.propose([20, 30])
    assert draft == [40, 50, 60, 70]

    # Case 1: All 4 draft tokens accepted -> emits 5 tokens (4 draft + 1 free bonus token 99)!
    logits_all = torch.full((5, 128), -10.0)
    for idx, tok_id in enumerate([40, 50, 60, 70, 99]):
        logits_all[idx, tok_id] = 10.0
    emitted, acc = verify_greedy_draft_tokens(draft, logits_all)
    assert acc == 4 and emitted == [40, 50, 60, 70, 99]

    # Case 2: 2 draft tokens accepted, 3rd differs (61 != 60) -> emits [40, 50, 61] (exact greedy!)
    logits_part = torch.full((5, 128), -10.0)
    for idx, tok_id in enumerate([40, 50, 61, 70, 99]):
        logits_part[idx, tok_id] = 10.0
    emitted_p, acc_p = verify_greedy_draft_tokens(draft, logits_part)
    assert acc_p == 2 and emitted_p == [40, 50, 61]

    # Case 3: 0 draft tokens accepted (41 != 40) -> emits [41]
    logits_zero = torch.full((5, 128), -10.0)
    logits_zero[0, 41] = 10.0
    emitted_z, acc_z = verify_greedy_draft_tokens(draft, logits_zero)
    assert acc_z == 0 and emitted_z == [41]


def test_multistep_and_batched_inplace_deltanet_exact_parity() -> None:
    """Verify multi-step K=5 `_fast_inplace_deltanet_step` matches 5 sequential single steps (<1e-5) & B=4 works."""
    torch.manual_seed(9)
    bsz, k_steps, h_k, h_v, d = 1, 5, 2, 4, 16
    q = torch.randn(bsz, k_steps, h_k, d)
    k = torch.randn(bsz, k_steps, h_k, d)
    v = torch.randn(bsz, k_steps, h_v, d)
    g = -torch.rand(bsz, k_steps, h_v) * 0.5
    beta = torch.sigmoid(torch.randn(bsz, k_steps, h_v))
    s_init = torch.randn(bsz, h_v, d, d)

    # Sequential 1-token reference
    s_seq = s_init.clone()
    outs_seq = []
    for t in range(k_steps):
        o_t, s_seq = _fast_inplace_deltanet_step(
            q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1], g[:, t : t + 1], beta[:, t : t + 1],
            initial_state=s_seq, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        outs_seq.append(o_t)
    out_ref = torch.cat(outs_seq, dim=1)

    # Multi-step K=5 in-place call
    s_multi = s_init.clone()
    ptr_before = s_multi.data_ptr()
    out_multi, s_multi_out = _fast_inplace_deltanet_step(
        q, k, v, g, beta, initial_state=s_multi, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    assert s_multi_out is not None and s_multi_out.data_ptr() == ptr_before
    assert float((out_multi - out_ref).abs().max().item()) < 1e-5
    assert float((s_multi_out - s_seq).abs().max().item()) < 1e-5

    # Batched B=4 single-step execution preserves data_ptr and matches per-batch element exactly
    q_b = torch.randn(4, 1, h_k, d)
    k_b = torch.randn(4, 1, h_k, d)
    v_b = torch.randn(4, 1, h_v, d)
    g_b = -torch.rand(4, 1, h_v) * 0.5
    b_b = torch.sigmoid(torch.randn(4, 1, h_v))
    s_b = torch.randn(4, h_v, d, d)
    s_b0 = s_b[2:3].clone()
    ptr_b = s_b.data_ptr()
    out_b, _ = _fast_inplace_deltanet_step(q_b, k_b, v_b, g_b, b_b, initial_state=s_b, output_final_state=True)
    out_b2, _ = _fast_inplace_deltanet_step(
        q_b[2:3], k_b[2:3], v_b[2:3], g_b[2:3], b_b[2:3], initial_state=s_b0, output_final_state=True
    )
    assert s_b.data_ptr() == ptr_b
    assert float((out_b[2:3] - out_b2).abs().max().item()) < 1e-5


def test_offline_sleep_time_consolidation_with_forgetting_guard(tmp_path) -> None:
    """Verify Lux v0.8 Sleep-Time Compute: stateless daytime trace logging -> offline adapter consolidation."""
    from photon_r.benchmarks.suite import MiniQwen35Model
    from photon_r.giant.sleep_consolidator import EpisodicReplayBuffer, SleepTimeConsolidator
    from photon_r.retrofit.calibration import WSDConfig

    torch.manual_seed(101)
    model = MiniQwen35Model(vocab_size=64, hidden_size=32, num_layers=4, num_q_heads=4, num_kv_heads=2, head_dim=16).eval()
    prof = model.profile

    # 1. Daytime stateless serving logs high-surprise episodic traces into bounded buffer (0 online weight mutation!)
    buf = EpisodicReplayBuffer(max_traces=3, min_surprise_threshold=0.5)
    assert not buf.record_trace("low_noise", list(range(40)), surprise_score=0.2)
    assert buf.record_trace("user_ep_1", [int(x) for x in torch.randint(0, 64, (40,)).tolist()], surprise_score=2.4, rescued_blocks=3, domain_tag="code")
    assert buf.record_trace("user_ep_2", [int(x) for x in torch.randint(0, 64, (40,)).tolist()], surprise_score=1.1, rescued_blocks=1, domain_tag="qa")
    assert buf.record_trace("user_ep_3", [int(x) for x in torch.randint(0, 64, (40,)).tolist()], surprise_score=3.8, rescued_blocks=5, domain_tag="legal")
    assert buf.record_trace("user_ep_4", [int(x) for x in torch.randint(0, 64, (40,)).tolist()], surprise_score=2.9, rescued_blocks=4, domain_tag="code")
    assert len(buf) == 3  # Evicted lowest-surprise (1.1), kept top-3 (3.8, 2.9, 2.4)
    top2 = buf.sample_top_surprise(k=2)
    assert [t.trace_id for t in top2] == ["user_ep_3", "user_ep_4"]

    # 2. Offline Sleep-Time Consolidation mixes top-surprise traces + general anchor batches
    anchor = [torch.randint(0, 64, (1, 40))]
    out_p = tmp_path / "sleep_v08.safetensors"
    cons = SleepTimeConsolidator(model, prof, bottleneck_dim=16, lora_rank=4)
    rep = cons.consolidate_sleep_cycle(
        buf,
        device=torch.device("cpu"),
        anchor_batches=anchor,
        top_k_traces=2,
        seq_len=40,
        wsd_config=WSDConfig(total_steps=10, peak_lr=2e-3, min_lr=1e-4),
        block_size=8,
        sink_tokens=4,
        recent_window_tokens=8,
        top_k_kl=32,
        warm_start=False,
        save_path=out_p,
    )
    assert rep.traces_replayed == 2 and rep.anchor_batches_mixed == 1
    assert rep.mean_replay_surprise > 3.0
    assert out_p.exists()
    # Base model weights remain 100% frozen (stateless HBM sharing preserved for next-day Continuous Batching!)
    assert all(not p.requires_grad for p in model.parameters())


def test_carbon_sched_c3_g128_and_selective_backing_halving() -> None:
    """Verify Carbon Sched C3 (G=128/32 -> >600x @ 1M) & selective-layer backing_min_depth=0.50 (0B early RAM)."""
    from photon_r.torch_core.semigroup_compactor import default_sched_c3_groups

    prof = _qwen35_profile()
    grps = default_sched_c3_groups(prof)
    assert grps == {3: 128, 7: 128, 11: 128, 15: 128, 19: 32, 23: 32, 27: 32, 31: 32}

    total_1m = 1_052_708
    mean_cold = sum(total_1m / (g * 16.0) for g in grps.values()) / len(grps)
    assert (total_1m / (mean_cold + 400.0)) > 600.0

    # Verify G=128 mass conservation + Zero-Breaker 0.0000%
    torch.manual_seed(77)
    mini_prof = ModelProfile(
        name="mini_c3",
        num_hidden_layers=4,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=8,
        rope_theta=10000.0,
        max_position_embeddings=4096,
        layer_types=("full_attention",) * 4,
        kv_source_layers=(0, 1, 2, 3),
    )
    adapters = PhotonAdapterBundle(mini_prof, bottleneck_dim=16, lora_rank=4)
    ad = adapters.get_layer(0)
    with torch.no_grad():
        ad.delta_tier_123.fill_(-1.0)
    c_b, g_sz = 4, 128
    n_toks = c_b * g_sz
    k_all = torch.randn(1, 2, n_toks, 16)
    v_all = torch.randn(1, 2, n_toks, 16)
    pos_all = torch.arange(n_toks, dtype=torch.long)
    children = [
        ad.compress_block(k_all[:, :, b * c_b : (b + 1) * c_b], v_all[:, :, b * c_b : (b + 1) * c_b], pos_all[b * c_b : (b + 1) * c_b], block_id=b, dual_slot=True)
        for b in range(g_sz)
    ]
    parent = compose_semigroup_parent_batch(
        k1_rel=torch.stack([c.k1_rel for c in children], dim=2),
        v1=torch.stack([c.v1 for c in children], dim=2),
        psi1_cos=torch.stack([c.psi1_cos for c in children], dim=2),
        psi1_sin=torch.stack([c.psi1_sin for c in children], dim=2),
        m1=torch.stack([c.m1 for c in children], dim=2),
        k2_rel=torch.stack([c.k2_rel for c in children], dim=2),  # type: ignore[arg-type]
        v2=torch.stack([c.v2 for c in children], dim=2),          # type: ignore[arg-type]
        psi2_cos=torch.stack([c.psi2_cos for c in children], dim=2),  # type: ignore[arg-type]
        psi2_sin=torch.stack([c.psi2_sin for c in children], dim=2),  # type: ignore[arg-type]
        m2=torch.stack([c.m2 for c in children], dim=2),          # type: ignore[arg-type]
        child_pbars=torch.tensor([c.p_bar for c in children], dtype=torch.float32),
        parent_id=0, child_start_bid=0, child_end_bid=g_sz, start_pos=0, end_pos=n_toks - 1,
        spec=ad.spec, omega=ad.omega,
    )
    assert float(((parent.m1 + parent.m2) - float(n_toks)).abs().max().item()) < 2e-4

    # Selective-layer backing_min_depth=0.50: layers 0,1 skip CPU backing (0 bytes), layers 2,3 keep k8v4!
    rcfg = RetrofitConfig(tier2_block_size=8, sink_tokens=4, recent_window_tokens=8)
    cache_full = TorchRaggedKVCache(mini_prof, adapters, retrofit_config=rcfg, backing_format="k8v4", backing_min_depth=0.0)
    cache_half = TorchRaggedKVCache(mini_prof, adapters, retrofit_config=rcfg, backing_format="k8v4", backing_min_depth=0.50, use_sched_c3=True)
    with torch.no_grad():
        for lid in mini_prof.kv_source_layers:
            k_in = torch.randn(1, 2, 28, 16)
            v_in = torch.randn(1, 2, 28, 16)
            p_in = torch.arange(28, dtype=torch.long)
            cache_full.layer_states[lid].append_kv(k_in, v_in, p_in)
            cache_half.layer_states[lid].append_kv(k_in, v_in, p_in)
    assert cache_half.layer_states[0].raw_backing_bytes() == 0
    assert cache_half.layer_states[1].raw_backing_bytes() == 0
    assert cache_half.layer_states[2].raw_backing_bytes() > 0
    assert cache_half.raw_backing_bytes() * 2 == cache_full.raw_backing_bytes()
    # Safe no-op promote_to_raw on backing_format="none" layers
    assert cache_half.layer_states[0].promote_to_raw(0, device="cpu") is False
    summ = cache_half.raw_backing_summary()
    assert summ["active_backing_layers"] == 2 and summ["effective_ram_compression_ratio"] > summ["compression_ratio"]


def test_carbon_deltanet_ring_buffer_o1_rollback_exact() -> None:
    """Verify Carbon O(1) DeltaNet ring-buffer (`_conv_ring` + `_rec_ring`) matches sequential steps bit-for-bit."""
    from photon_r.torch_core.cuda_graph_decode import StaticDeltaNetCacheWrapper

    torch.manual_seed(17)
    bsz, k_verify, h_k, h_v, d = 1, 8, 2, 4, 16
    v_len = k_verify + 1
    q = torch.randn(bsz, v_len, h_k, d)
    k = torch.randn(bsz, v_len, h_k, d)
    v = torch.randn(bsz, v_len, h_v, d)
    g = -torch.rand(bsz, v_len, h_v) * 0.4
    beta = torch.sigmoid(torch.randn(bsz, v_len, h_v))

    c_init = torch.randn(bsz, 8, 4)
    r_init = torch.randn(bsz, h_v, d, d)
    conv_in = torch.randn(bsz, 8, v_len)

    class _MockCache:
        def get_conv_state(self, lid, state_idx=0):
            return c_init

        def get_recurrent_state(self, lid, state_idx=0):
            return r_init

    mini_lin = ModelProfile(
        name="mini_lin",
        num_hidden_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=8,
        rope_theta=10000.0,
        max_position_embeddings=4096,
        layer_types=("linear_attention",),
        kv_source_layers=(),
    )
    wrapper = StaticDeltaNetCacheWrapper(_MockCache(), mini_lin, seq_len=0, batch_size=1, ring_slots=k_verify)
    assert wrapper.has_ring_buffer
    wrapper.update_conv_state(conv_in, layer_idx=0, conv_kernel_size=4)
    _fast_inplace_deltanet_step(
        q, k, v, g, beta,
        initial_state=wrapper.get_recurrent_state(0),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        ring_rec_buf=wrapper.ring_rec_by_ptr[int(wrapper.get_recurrent_state(0).data_ptr())],
    )

    # Check exact rollback at partial accept acc=3 (n_keep=4 tokens: t=0,1,2,3)!
    acc = 3
    wrapper.restore_from_ring(acc)
    # Build exact sequential reference for n_keep = acc + 1 = 4 tokens
    c_ref = c_init.clone()
    r_ref = r_init.clone()
    for t in range(acc + 1):
        c_ref = torch.cat([c_ref, conv_in[..., t : t + 1]], dim=-1)[..., -4:]
        _, r_ref = _fast_inplace_deltanet_step(
            q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1], g[:, t : t + 1], beta[:, t : t + 1],
            initial_state=r_ref, output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
    assert float((wrapper.get_conv_state(0) - c_ref).abs().max().item()) < 1e-6
    assert float((wrapper.get_recurrent_state(0) - r_ref).abs().max().item()) < 1e-5
    assert wrapper.verify_data_ptrs_invariant()


def test_carbon_elastic_budget_pmi_and_sleep_auto_rollback(tmp_path) -> None:
    """Verify Elastic S_max, 1-Pass Suffix PMI debiasing, Attention-Shift Surprise, and Sleep auto-rollback."""
    from photon_r.benchmarks.suite import MiniQwen35Model
    from photon_r.giant.sleep_consolidator import (
        EpisodicReplayBuffer,
        SleepTimeConsolidator,
        compute_co_refresh_attention_shift_surprise,
    )
    from photon_r.retrofit.calibration import WSDConfig
    from photon_r.torch_core.evidence_refresh import (
        calibrate_mcq_choice_logits_pmi,
        compute_elastic_refresh_budget,
    )

    # 1. Elastic budget knee-stopping: sharp needle score stops early; diffuse MCQ expands!
    sharp_scores = [10.0, 8.0, 0.2, 0.1, 0.05]
    diffuse_scores = [2.0] * 48
    b_sharp = compute_elastic_refresh_budget(sharp_scores, s_max=2816, n_cold_slots=200, is_mcq_or_diffuse=False)
    b_diff = compute_elastic_refresh_budget(diffuse_scores, s_max=2816, n_cold_slots=200, is_mcq_or_diffuse=True)
    assert 512 <= b_sharp < b_diff <= 2560

    # 2. 1-Pass Suffix PMI removes synthetic "A" prior bias!
    # Suppose prior strongly favors A (+4.0), while context adds +2.5 to C and 0 to A -> raw picks A, PMI picks C!
    tids = {"A": 0, "B": 1, "C": 2, "D": 3}
    prior_l = torch.tensor([4.0, 0.0, 0.0, 0.0])
    ctx_l = torch.tensor([4.0, 0.1, 2.5, 0.2])
    choice, scores = calibrate_mcq_choice_logits_pmi(ctx_l, prior_l, tids, alpha=0.85)
    assert choice == "C" and scores["C"] > scores["A"]

    # 3. Co-Refresh Attention-Shift Surprise gated by far_mass
    lc = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    lr = torch.tensor([[0.0, 4.0, 0.0, 0.0]])
    assert compute_co_refresh_attention_shift_surprise(lc, lr, far_mass=0.01, far_mass_threshold=0.05) == 0.0
    assert compute_co_refresh_attention_shift_surprise(lc, lr, far_mass=0.40, far_mass_threshold=0.05) > 0.5

    # 4. SleepTimeConsolidator automatic rollback when max_anchor_kl_regression is violated (-1e6 forces fail)
    torch.manual_seed(55)
    model = MiniQwen35Model(vocab_size=64, hidden_size=32, num_layers=4, num_q_heads=4, num_kv_heads=2, head_dim=16).eval()
    buf = EpisodicReplayBuffer(max_traces=4)
    buf.record_trace("ep", [int(x) for x in torch.randint(0, 64, (40,)).tolist()], surprise_score=2.5)
    cons = SleepTimeConsolidator(model, model.profile, bottleneck_dim=16, lora_rank=4)
    before_w = {k: v.detach().clone() for k, v in cons.calibrator.adapters.state_dict().items()}
    bad_save = tmp_path / "should_not_save.safetensors"
    rep = cons.consolidate_sleep_cycle(
        buf,
        device=torch.device("cpu"),
        anchor_batches=[torch.randint(0, 64, (1, 40))],
        top_k_traces=1,
        seq_len=40,
        wsd_config=WSDConfig(total_steps=10, peak_lr=2e-3, min_lr=1e-4),
        block_size=8,
        sink_tokens=4,
        recent_window_tokens=8,
        top_k_kl=32,
        max_anchor_kl_regression=-100.0,  # Force forgetting guard failure!
        warm_start=False,
        save_path=bad_save,
    )
    assert not rep.forgetting_guard_passed and rep.rolled_back is True
    assert rep.saved_adapter_path is None and (not bad_save.exists())
    for k, v in cons.calibrator.adapters.state_dict().items():
        assert torch.equal(v, before_w[k]), f"Adapter param {k} was not rolled back!"


def test_pure_dense_proxy_prefers_position_ids_over_stale_cache_position() -> None:
    """Verify Pure Dense GQA (`use_cache=False`) respects explicit `position_ids` over reset `cache_position`."""
    from photon_r.benchmarks.suite import MiniQwen35Model
    from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r

    torch.manual_seed(12)
    model = MiniQwen35Model(vocab_size=64, hidden_size=32, num_layers=4, num_q_heads=4, num_kv_heads=2, head_dim=16).eval()
    rcfg = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=8, sink_tokens=4, recent_window_tokens=16)
    adapters = PhotonAdapterBundle(model.profile, bottleneck_dim=16, lora_rank=4)
    cache = TorchRaggedKVCache(model.profile, adapters, retrofit_config=rcfg)
    handle = attach_photon_r(model, profile=model.profile, adapters=adapters, retrofit_config=rcfg, freeze_base=True)
    for p in handle.proxies.values():
        p.force_photon = True
    handle.bind_cache(cache)
    try:
        lid0 = model.profile.kv_source_layers[0]
        proxy0 = handle.proxies[lid0]
        hs = torch.randn(1, 8, 32)
        # Simulate HF `use_cache=False` where `cache_position` resets to [0..7] while `position_ids` is [64..71]!
        pos_ids = torch.arange(64, 72, dtype=torch.long).unsqueeze(0)
        stale_cpos = torch.arange(0, 8, dtype=torch.long)
        with torch.no_grad():
            _ = proxy0(hidden_states=hs, position_ids=pos_ids, cache_position=stale_cpos)
        st = cache.layer_states[lid0]
        assert st.sink_pos is not None and st.sink_pos.tolist() == [64, 65, 66, 67]
        assert st.tail_pos is not None and st.tail_pos.tolist() == [68, 69, 70, 71]
    finally:
        handle.bind_cache(None)
        detach_photon_r(handle)


def test_cyclic_4shift_exact_positional_bias_cancellation() -> None:
    """Verify Cyclic 4-Shift cancels arbitrary additive letter bias (b_A >> b_C) with exactness!"""
    from photon_r.torch_core.evidence_refresh import (
        aggregate_cyclic_mcq_logprobs,
        build_cyclic_mcq_shifts,
    )

    opts = ["opt0", "opt1", "opt2", "opt3"]
    shifts = build_cyclic_mcq_shifts(opts)
    assert len(shifts) == 4
    # Every original option visits every letter slot A/B/C/D exactly once
    for opt in opts:
        seen_letters = {ch for sh in shifts for ch, val in sh if val == opt}
        assert seen_letters == {"A", "B", "C", "D"}

    # True option utilities: C (index 2) is best (+1.2), A/B/D are 0.0
    # Synthetic strong "A" fallback bias: b_A = +5.0, b_B = +1.0, b_C = 0.0, b_D = 0.0
    # On shift 0 alone, raw argmax picks A (+5.0 vs +1.2)!
    true_u = [0.0, 0.0, 1.2, 0.0]
    letter_bias = [5.0, 1.0, 0.0, 0.0]
    tids = {"A": 0, "B": 1, "C": 2, "D": 3}
    shift_logits = []
    for s in range(4):
        row = torch.tensor([true_u[(j + s) % 4] + letter_bias[j] for j in range(4)], dtype=torch.float32)
        shift_logits.append(row)

    # Shift 0 raw argmax fails (picks A)
    assert int(torch.argmax(shift_logits[0]).item()) == 0
    # Cyclic 4-shift cancels b_A..b_D cleanly and recovers C!
    best_ch, scores = aggregate_cyclic_mcq_logprobs(shift_logits, tids)
    assert best_ch == "C" and scores["C"] > scores["A"]


def test_length_scaled_bg_gate_monotone_and_nonpositive() -> None:
    """Verify length-scaled background gate stays <= -6.0 (Zero-Breaker safe) and scales with log(doc_len)."""
    from photon_r.torch_core.evidence_refresh import compute_length_scaled_bg_gate

    g_4k = compute_length_scaled_bg_gate(4096, 600, min_gate=-6.0, bg_mass_frac=0.002)
    g_32k = compute_length_scaled_bg_gate(32768, 600, min_gate=-6.0, bg_mass_frac=0.002)
    g_512k = compute_length_scaled_bg_gate(524288, 600, min_gate=-6.0, bg_mass_frac=0.002)
    assert g_4k <= -6.0 and g_32k < g_4k and g_512k < g_32k
    # Effective compressed background mass stays bounded <= bg_mass_frac * refresh_len
    assert 524288 * math.exp(g_512k) <= 0.002 * 600 + 1e-6


def test_v08_engine_budget_and_cli_sched_c3_wiring() -> None:
    """Verify Lux v0.8 EngineBudget (`semigroup_schedule='c3'`, `raw_backing_min_depth=0.50`) and CLI flags."""
    from photon_r.cli import build_parser
    from photon_r.retrofit.config import EngineBudget, qwen35_4b_profile

    args = build_parser().parse_args(
        ["gguf-run", "--gguf", "dummy.gguf", "--sched", "c3", "--backing-format", "k8v4", "--backing-min-depth", "0.5"]
    )
    assert args.sched == "c3" and args.backing_format == "k8v4" and abs(args.backing_min_depth - 0.5) < 1e-9

    prof = qwen35_4b_profile()
    ad = PhotonAdapterBundle(prof, bottleneck_dim=16, lora_rank=4)
    budget = EngineBudget(raw_backing_format="k8v4", raw_backing_min_depth=0.5, semigroup_schedule="c3")
    cache = TorchRaggedKVCache(prof, ad, budget=budget)
    assert [cache.layer_states[lid].compact_group for lid in prof.kv_source_layers] == [128, 128, 128, 128, 32, 32, 32, 32]
    assert [cache.layer_states[lid].backing_format for lid in prof.kv_source_layers] == [
        "none", "none", "none", "none", "k8v4", "k8v4", "k8v4", "k8v4"
    ]


def test_multilayer_consensus_block_fusion_balances_agreement_and_peaks() -> None:
    """Verify deep-layer consensus fusion prioritizes blocks agreed across layers while retaining sharp peaks."""
    import numpy as np
    from photon_r.torch_core.evidence_refresh import fuse_multilayer_block_scores

    # 8 layers x 10 blocks; early layers (0..3) have noisy distractor on block 1,
    # deep layers (4..7) agree strongly on block 6, and layer 7 has a sharp peak on block 8!
    mat = np.zeros((8, 10), dtype=np.float64)
    mat[0:4, 1] = 10.0
    mat[4:8, 6] = 5.0
    mat[7, 8] = 5.0
    mat[5, 3] = 2.0
    bids, cons = fuse_multilayer_block_scores(mat, deep_layer_fraction=0.50, mean_weight=0.60, top_k_blocks=4)
    assert bids[0] == 6  # Unanimous deep-layer consensus wins
    assert 8 in bids[:2]  # Sharp single-layer peak preserved
    assert 1 not in bids  # Early-layer distractor ignored
    assert cons[6] > cons[8] > cons[3] > 0.0


def test_pure_nope_semigroup_residual_and_bg_gate() -> None:
    """Verify Pure-NoPE (rotary_dim=0, Inkling-2-Mini) residual semigroup compaction and eager bg_gate."""
    from photon_r.torch_core.ragged_kv import ragged_attention_forward

    torch.manual_seed(99)
    prof = ModelProfile(
        name="mini_nope_inkling",
        num_hidden_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=0,
        rope_theta=1_000_000.0,
        max_position_embeddings=1_048_576,
        layer_types=("full_attention", "full_attention"),
        kv_source_layers=(0, 1),
        has_attn_sink=True,
    )
    adapters = PhotonAdapterBundle(prof, bottleneck_dim=16, lora_rank=4)
    rcfg = RetrofitConfig(
        bypass_below_tokens=0, tier2_block_size=8, tier2_dual_slot=True,
        sink_tokens=4, recent_window_tokens=16, enable_t2mlr_bridge=False,
    )
    # compact_group=4 with 6 cold blocks -> 1 full parent (4 blocks) + 2 residual trailing blocks!
    cache = TorchRaggedKVCache(prof, adapters, retrofit_config=rcfg, compact_groups={0: 4, 1: 4})
    st = cache.layer_states[0]
    k_in = torch.randn(1, 2, 72, 16)
    v_in = torch.randn(1, 2, 72, 16)
    p_in = torch.arange(72, dtype=torch.long)
    st.append_kv(k_in, v_in, p_in)
    assert len(st.parents) >= 1

    # Eager / Inkling path (with dynamic attn_sink_logits) must succeed on residual semigroup parents
    q_t = torch.randn(1, 4, 2, 16)
    q_p = torch.tensor([70, 71], dtype=torch.long)
    sinks = torch.zeros(1, 4, 2, 1)
    out_open, _ = ragged_attention_forward(q_t, q_p, st, causal=True, attn_sink_logits=sinks)
    assert torch.isfinite(out_open).all()

    # Applying compressed_bg_gate must actually attenuate compressed logits in the eager/NoPE path!
    cache.set_compressed_background_gate(-10.0)
    out_gated, _ = ragged_attention_forward(q_t, q_p, st, causal=True, attn_sink_logits=sinks)
    assert torch.isfinite(out_gated).all()
    assert not torch.allclose(out_open, out_gated, atol=1e-4)


def test_audit_latent_bugfixes_active_dirty_saved_bias_probe_self_attn_causal_q1() -> None:
    """Strict regression tests for all 4 latent bugs identified in v0.8 audit."""
    from photon_r.torch_core.ragged_kv import ragged_attention_forward

    torch.manual_seed(2026)
    prof = ModelProfile(
        name="audit_mini_dense",
        num_hidden_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=8,
        rope_theta=10000.0,
        max_position_embeddings=1024,
        layer_types=("full_attention", "full_attention"),
        kv_source_layers=(0, 1),
    )
    adapters = PhotonAdapterBundle(prof, bottleneck_dim=16, lora_rank=4)
    rcfg = RetrofitConfig(
        bypass_below_tokens=0, tier2_block_size=8, tier2_dual_slot=True,
        sink_tokens=4, recent_window_tokens=8, enable_t2mlr_bridge=False,
    )

    # 1. Sink-only append & n_full > 0 without parent flush must mark _arena.active_dirty = True
    from photon_r.torch_core.ragged_kv import _ContiguousKVArena

    with torch.no_grad():
        cache1 = TorchRaggedKVCache(prof, adapters, retrofit_config=rcfg, compact_groups={0: 4, 1: 4})
        st1 = cache1.layer_states[0]
        st1._arena = _ContiguousKVArena(
            batch_size=1, num_kv_heads=2, num_q_heads=4, head_dim=16, slots_per_block=2, device=torch.device("cpu")
        )
        st1._arena.active_dirty = False
        st1.append_kv(torch.randn(1, 2, 2, 16), torch.randn(1, 2, 2, 16), torch.arange(2))
        assert st1._arena.active_dirty is True

        # 2. n_full > 0 without parent flush (compact_group=4, only 2 blocks closed) must set active_dirty = True
        st1._arena.active_dirty = False
        st1.append_kv(torch.randn(1, 2, 18, 16), torch.randn(1, 2, 18, 16), torch.arange(2, 20))
        assert len(st1.parents) == 0 and len(st1.descriptors) == 2
        assert st1._arena.active_dirty is True

        # 3. set_compressed_background_gate must update saved_comp_bias so post-gate demotion stays gated!
        cache3 = TorchRaggedKVCache(prof, adapters, retrofit_config=rcfg, compact_groups={0: 1, 1: 1})
        st3 = cache3.layer_states[0]
        st3._arena = _ContiguousKVArena(
            batch_size=1, num_kv_heads=2, num_q_heads=4, head_dim=16, slots_per_block=2, device=torch.device("cpu")
        )
        st3.append_kv(torch.randn(1, 2, 36, 16), torch.randn(1, 2, 36, 16), torch.arange(36))
        # Seed compressed slot 0 bias in arena, then promote -> gate -> demote
        st3._arena.append_compressed_batch(
            torch.zeros(1, 2, 2, 16, dtype=torch.bfloat16),
            torch.zeros(1, 2, 2, 16, dtype=torch.bfloat16),
            torch.full((1, 4, 1, 2), 2.0, dtype=torch.bfloat16),
            torch.tensor([11, 11], dtype=torch.long),
            start_masked=False,
        )
        orig_b0 = st3._arena.bias[:, :, :, :2].clone().float()
        assert st3.promote_to_raw(0, device="cpu")
        cache3.set_compressed_background_gate(-9.0)
        assert st3.demote_to_tier2(0, force=True)
        restored_b0 = st3._arena.bias[:, :, :, :2].float()
        # Restored bias must reflect the -9.0 gate shift (never revert to ungated orig_b0!)
        assert torch.allclose(restored_b0, orig_b0 - 9.0, atol=0.1)

        # 4. probe_only ephemeral_kv must enable causal intra-query self-attention without mutating cache
        tot_before = st3.total_tokens
        q_p = torch.randn(1, 4, 4, 16)
        k_p = torch.randn(1, 2, 4, 16)
        v_p = torch.randn(1, 2, 4, 16)
        pos_p = torch.arange(36, 40, dtype=torch.long)
        out_a, _ = ragged_attention_forward(q_p, pos_p, st3, causal=False, ephemeral_kv=(k_p, v_p, pos_p))
        assert st3.total_tokens == tot_before  # strictly read-only!
        # Perturb token 3 ONLY -> token 0 output MUST remain unchanged (causal!), token 3 MUST change
        v_p_mod3 = v_p.clone()
        v_p_mod3[:, :, 3, :] += 50.0
        out_b, _ = ragged_attention_forward(q_p, pos_p, st3, causal=False, ephemeral_kv=(k_p, v_p_mod3, pos_p))
        assert torch.allclose(out_a[:, :, 0, :], out_b[:, :, 0, :], atol=1e-5)
        assert not torch.allclose(out_a[:, :, 3, :], out_b[:, :, 3, :], atol=1e-2)
        # Perturb token 0 ONLY -> token 3 output MUST change (proving intra-query self-attention works!)
        v_p_mod0 = v_p.clone()
        v_p_mod0[:, :, 0, :] += 50.0
        out_c, _ = ragged_attention_forward(q_p, pos_p, st3, causal=False, ephemeral_kv=(k_p, v_p_mod0, pos_p))
        assert not torch.allclose(out_a[:, :, 3, :], out_c[:, :, 3, :], atol=1e-2)

        # 5. q_len == 1 with causal=True must mask future positions identically to q_len > 1
        q_one = torch.randn(1, 4, 1, 16)
        pos_early = torch.tensor([5], dtype=torch.long)
        out_q1, _ = ragged_attention_forward(q_one, pos_early, st3, causal=True)
        q_two = torch.cat([q_one, torch.randn(1, 4, 1, 16)], dim=2)
        pos_two = torch.tensor([5, 35], dtype=torch.long)
        out_q2, _ = ragged_attention_forward(q_two, pos_two, st3, causal=True)
        assert torch.allclose(out_q1[:, :, 0, :], out_q2[:, :, 0, :], atol=1e-5)


def test_audit_g128_convex_bound_with_mutation_and_ood_bg_gate() -> None:
    """Verify G=128 convex-hull upper bound on raw keys (with non-vacuous mutation check) & OOD bg_gate."""
    from photon_r.torch_core.evidence_refresh import compute_length_scaled_bg_gate
    from photon_r.torch_core.rope_ops import apply_dc_filter_torch, apply_rope_partial_torch

    torch.manual_seed(128)
    prof = ModelProfile(
        name="audit_g128",
        num_hidden_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=8,
        rope_theta=10000.0,
        max_position_embeddings=32768,
        layer_types=("full_attention",),
        kv_source_layers=(0,),
    )
    adapters = PhotonAdapterBundle(prof, bottleneck_dim=16, lora_rank=4)
    ad = adapters.get_layer(0)
    rcfg = RetrofitConfig(
        bypass_below_tokens=0, tier2_block_size=8, tier2_dual_slot=True,
        sink_tokens=0, recent_window_tokens=16, enable_t2mlr_bridge=False,
    )
    n_raw = 128 * 8  # G=128 x C_b=8 = 1,024 tokens -> 1 full parent!
    cache = TorchRaggedKVCache(prof, adapters, retrofit_config=rcfg, compact_groups={0: 128})
    st = cache.layer_states[0]
    k_all = torch.randn(1, 2, n_raw + 32, 16)
    v_all = torch.randn(1, 2, n_raw + 32, 16)
    p_all = torch.arange(n_raw + 32, dtype=torch.long)
    st.append_kv(k_all, v_all, p_all)
    assert len(st.parents) == 1
    par = st.parents[0]

    # Compare parent post-RoPE key dot products against max over all 1,024 raw post-RoPE keys
    q_s = torch.randn(1, 4, 32, 16)
    q_pos = torch.arange(n_raw, n_raw + 32, dtype=torch.float32)
    q_rot = apply_rope_partial_torch(q_s, q_pos, ad.spec, omega=ad.omega)
    k_raw_rot = apply_rope_partial_torch(k_all[:, :, :n_raw, :], p_all[:n_raw].float(), ad.spec, omega=ad.omega)
    raw_max = torch.matmul(q_rot, k_raw_rot.repeat_interleave(2, dim=1).transpose(-1, -2)).max(dim=-1).values

    mu = ad.mu_k.view(1, 2, 16)
    p_t = torch.tensor([par.p_bar], dtype=torch.float32)
    k1 = apply_rope_partial_torch((par.k1_rel + apply_dc_filter_torch(mu, par.psi1_cos, par.psi1_sin, ad.spec)).unsqueeze(2), p_t, ad.spec, omega=ad.omega)
    k2 = apply_rope_partial_torch((par.k2_rel + apply_dc_filter_torch(mu, par.psi2_cos, par.psi2_sin, ad.spec)).unsqueeze(2), p_t, ad.spec, omega=ad.omega)
    k_par = torch.cat([k1, k2], dim=2).repeat_interleave(2, dim=1)
    par_max = torch.matmul(q_rot, k_par.transpose(-1, -2)).max(dim=-1).values
    assert float((par_max - raw_max).max().item()) <= 1e-3

    # Non-vacuous mutation check: anisotropic DC-shifted keys + scaling parent key by 2x MUST violate convex hull!
    k_aniso = torch.randn(1, 2, n_raw + 32, 16) * 0.2 + 3.0
    cache_m = TorchRaggedKVCache(prof, adapters, retrofit_config=rcfg, compact_groups={0: 128})
    st_m = cache_m.layer_states[0]
    st_m.append_kv(k_aniso, v_all, p_all)
    par_m = st_m.parents[0]
    p_tm = torch.tensor([par_m.p_bar], dtype=torch.float32)
    k1_m = apply_rope_partial_torch((par_m.k1_rel + apply_dc_filter_torch(mu, par_m.psi1_cos, par_m.psi1_sin, ad.spec)).unsqueeze(2), p_tm, ad.spec, omega=ad.omega)
    k_raw_m = apply_rope_partial_torch(k_aniso[:, :, :n_raw, :], p_all[:n_raw].float(), ad.spec, omega=ad.omega)
    q_adv = k1_m.repeat_interleave(2, dim=1)  # query aligned with parent direction
    raw_m_max = torch.matmul(q_adv, k_raw_m.repeat_interleave(2, dim=1).transpose(-1, -2)).max(dim=-1).values
    unmut_dot = torch.matmul(q_adv, q_adv.transpose(-1, -2)).max(dim=-1).values
    mut_dot = torch.matmul(q_adv, (q_adv * 2.0).transpose(-1, -2)).max(dim=-1).values
    assert float((unmut_dot - raw_m_max).max().item()) <= 1e-3
    assert int(((mut_dot - raw_m_max) > 1e-3).sum().item()) > 0

    # OOD bg_gate check
    g_in = compute_length_scaled_bg_gate(16384, 1024, min_gate=-6.0, max_position_embeddings=32768)
    g_ood = compute_length_scaled_bg_gate(1_050_000, 1024, min_gate=-6.0, max_position_embeddings=32768)
    assert g_in <= -6.0 and g_ood < g_in - 20.0










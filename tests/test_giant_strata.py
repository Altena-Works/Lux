"""CPU tests for Lux v0.6 Ultra-Giant Model Suite (`photon_r.giant` — Strata / Sync-Strata / ExStrata)."""

from __future__ import annotations

import torch

from photon_r.giant import (
    AdaptiveExpertCache,
    AsyncKVPrefetcher,
    DisjointExpertOwnershipGuard,
    MessageBoundaryCache,
    apply_moe_tail_skip,
    compute_ngram_repetition,
    dequantize_k8v4,
    evaluate_exstrata_gate,
    kva_prefill_context,
    plan_giant_hardware_budget,
    plan_kva_prefill,
    quantize_k8v4,
)
from photon_r.retrofit.config import (
    deepseek_v41_profile,
    inkling_2_mini_profile,
    profile_from_hf_config,
    qwen38_fn_profile,
)


def test_adaptive_disjoint_expert_cache_and_tail_skip() -> None:
    """Verify Strata disjoint multi-GPU expert ownership + Sync-Strata R4/R7/adaptive MoE tail-skip."""
    helper_owned = {(0, 1), (0, 3), (5, 7)}
    guard = DisjointExpertOwnershipGuard(peer_holds_fn=lambda lid, eid: (lid, eid) in helper_owned)
    cache = AdaptiveExpertCache(capacity_slots=2, promote_min_heat=1.5, ownership_guard=guard)

    # Helper-owned expert (0, 1) must NEVER be duplicated onto primary VRAM!
    gpu_ids, cpu_ids = cache.record_routing(0, [1, 2, 4])
    assert gpu_ids == [] and cpu_ids == [1, 2, 4]
    assert not cache.holds(0, 1)
    assert cache.holds(0, 2) and cache.holds(0, 4)
    assert guard.skipped_duplicates == 1

    # Second call hits cached (0, 2) and (0, 4)
    gpu_ids2, cpu_ids2 = cache.record_routing(0, [1, 2, 4])
    assert gpu_ids2 == [2, 4] and cpu_ids2 == [1]

    # Hotter expert (0, 9) evicts colder expert once heat surpasses 1.15x hysteresis
    cache.decay_step()
    for _ in range(5):
        cache.record_routing(0, [9])
    assert cache.holds(0, 9) and cache.evictions >= 1

    # Sync-Strata MoE Tail-Skip (R4 & adaptive cumulative prob 0.85) preserves weight sum
    w = torch.tensor([[0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.015, 0.005]])
    idx = torch.arange(8).unsqueeze(0)
    w_r4, idx_r4, st_r4 = apply_moe_tail_skip(w, idx, keep_k=4, renormalize=True)
    assert w_r4.shape == (1, 4) and idx_r4.tolist() == [[0, 1, 2, 3]]
    assert abs(float(w_r4.sum()) - float(w.sum())) < 1e-5
    assert abs(st_r4.skipped_fraction - 0.5) < 1e-6 and st_r4.retained_prob_mass >= 0.89

    w_ad, _, st_ad = apply_moe_tail_skip(w, idx, min_cum_prob=0.80, min_k=2, renormalize=True)
    assert st_ad.mean_active_k == 3.0  # 0.40 + 0.25 + 0.15 = 0.80
    assert abs(float(w_ad.sum()) - float(w.sum())) < 1e-5


def test_kva_prefill_plan_and_real_qwen4_exp_moe_skip() -> None:
    """Verify Strata KVA split planner (DeepSeek-V4.1 / Qwen3.8-FN) + reversible MoE-skip on real Qwen4Exp."""
    p_ds = deepseek_v41_profile()
    p_q38 = qwen38_fn_profile()
    plan_ds = plan_kva_prefill(p_ds, prompt_tokens=32_768)
    plan_q38 = plan_kva_prefill(p_q38, prompt_tokens=32_768)
    assert plan_ds.enabled and plan_ds.split_layer == 30  # 75% of 40L
    assert plan_q38.enabled and plan_q38.split_layer == 36  # Strata verified 36/48!
    assert "ON" in plan_q38.summary_line()

    # Safety turn-aways (warm read, short prompt, multimodal)
    assert not plan_kva_prefill(p_q38, 32_768, is_cold_read=False).enabled
    assert not plan_kva_prefill(p_q38, 32_768, has_images=True).enabled
    assert not plan_kva_prefill(p_q38, 2_048).enabled

    # Reversible late-layer MoE-skip execution on REAL HuggingFace Qwen4ExpForCausalLM!
    import pytest

    mod = pytest.importorskip("transformers.models.qwen4_exp")
    cfg = mod.Qwen4ExpTextConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2,
        full_attention_interval=4,
        rope_parameters={"partial_rotary_factor": 0.25, "rope_theta": 10_000_000.0, "rope_type": "default", "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[],
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=32,
        indexer_compress_ratio=4,
        use_cache=True,
    )
    model = mod.Qwen4ExpForCausalLM(cfg).eval()
    prof = profile_from_hf_config(model.config)
    mini_plan = plan_kva_prefill(prof, prompt_tokens=160, split_layer=6, exact_suffix=32, min_prompt=64)
    assert mini_plan.enabled and mini_plan.approx_prefix_tokens == 128

    ids = torch.randint(0, 128, (1, 160))
    orig_mlp6 = model.model.layers[6].mlp
    with torch.no_grad():
        with kva_prefill_context(model, mini_plan) as proxies:
            assert set(proxies.keys()) == {6, 7}
            out_pref = model(input_ids=ids[:, :128], use_cache=True)
            assert proxies[6].skipped_calls == 1 and proxies[7].skipped_calls == 1
        # Original MLPs MUST be 100% restored for exact suffix & decode!
        assert model.model.layers[6].mlp is orig_mlp6
        out_tail = model(input_ids=ids[:, 128:], cache=out_pref.cache, use_cache=True)
    assert torch.isfinite(out_tail.logits).all()


def test_k8v4_quantization_async_prefetch_boundary_cache_and_exstrata_gate() -> None:
    """Verify k8v4 asymmetric KV quant (2.4x+ smaller), AsyncKVPrefetcher, MessageBoundaryCache, and ε_A gate."""
    torch.manual_seed(7)
    k = torch.randn(1, 4, 32, 256, dtype=torch.bfloat16)
    v = torch.randn(1, 4, 32, 256, dtype=torch.bfloat16)

    qblk = quantize_k8v4(k, v, fmt="k8v4", group_size=32)
    assert qblk.compression_ratio >= 2.4, f"Expected >=2.4x vs BF16, got {qblk.compression_ratio:.2f}x"
    k_rec, v_rec = dequantize_k8v4(qblk)
    # Keys (INT8) must stay ultra-accurate; Values (INT4) stay tightly bounded
    k_cos = torch.nn.functional.cosine_similarity(k.float().flatten(), k_rec.float().flatten(), dim=0).item()
    v_cos = torch.nn.functional.cosine_similarity(v.float().flatten(), v_rec.float().flatten(), dim=0).item()
    assert k_cos > 0.999 and v_cos > 0.985, f"Unexpected quant drift: k_cos={k_cos}, v_cos={v_cos}"

    # Dual-stream prefetcher CPU fallback round-trip
    pf = AsyncKVPrefetcher(torch.device("cpu"))
    pf.enqueue(3, k, v)
    got = pf.consume(3)
    assert got is not None and torch.equal(got[0], k) and torch.equal(got[1], v)
    pf.drain()

    # Turn-boundary prefix cache hit & LRU eviction
    mbc = MessageBoundaryCache(max_entries=2, min_prefix_tokens=16, max_tail_tokens=8)
    assert mbc.should_checkpoint(prefix_len=20, tail_len=4)
    assert not mbc.should_checkpoint(prefix_len=8, tail_len=4)
    toks = list(range(24))
    mbc.put(toks[:20], {"snap": "turn1"}, approx_bytes=100)
    # Edited last 4 tokens still hit the turn-boundary checkpoint at pos=20!
    edited = toks[:20] + [99, 98, 97, 96]
    hit = mbc.lookup_longest_prefix(edited, boundary_positions=[10, 20])
    assert hit is not None and hit.prefix_len == 20 and hit.payload["snap"] == "turn1"

    # ExStrata ε_A parity gate (PASS on tiny noise, FAIL on degraded logits or 4-gram loop)
    ref = torch.randn(32, 256) * 2.5
    good = ref + 0.02 * torch.randn_like(ref)
    rep_ok = evaluate_exstrata_gate(ref, good, generated_ids=list(range(30)))
    assert rep_ok.passed and rep_ok.mean_kl_nats < 0.05 and rep_ok.top1_agreement > 0.90

    bad = torch.randn(32, 256)
    rep_bad = evaluate_exstrata_gate(ref, bad, generated_ids=[1, 2, 3, 4] * 10)
    assert not rep_bad.passed and rep_bad.repeat_4gram_ratio > 0.5
    assert compute_ngram_repetition([1, 2, 3, 4] * 5, n=4) > 0.5

    # Hardware planner & CLI parser check for DeepSeek-V4.1, Qwen3.8-FN, Inkling-2-Mini
    plan_ds = plan_giant_hardware_budget(deepseek_v41_profile(), vram_gb=16.0, ram_gb=64.0)
    plan_q38 = plan_giant_hardware_budget(qwen38_fn_profile(), vram_gb=16.0, ram_gb=64.0)
    plan_ink = plan_giant_hardware_budget(inkling_2_mini_profile(), vram_gb=16.0, ram_gb=64.0)
    assert plan_ds.kv_format == "k8v4" and plan_ds.kva_split_layer == 30
    assert plan_ds.total_routed_experts == 40 * 384 and plan_ds.vram_hot_expert_slots > 0 and plan_ds.moe_tail_skip_k == 4
    assert plan_q38.kva_split_layer == 36 and plan_q38.moe_tail_skip_k == 7 and plan_q38.vram_hot_expert_slots > 0
    assert plan_ink.vram_hot_expert_slots > 0

    from photon_r.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["giant-plan", "--model", "deepseek-v41", "--vram-gb", "16", "--ram-gb", "64"])
    assert args.func(args) == 0


def test_gguf_convert_never_silently_reuses_stale_sidecar(tmp_path) -> None:
    """Verify `lux gguf-convert` always overwrites cleanly and `--force-fresh` ignores embedded photon.* tensors."""
    import numpy as np
    from photon_r.cli import build_parser
    from photon_r.gguf.codec import write_photon_sidecar_gguf
    from photon_r.gguf.engine import PhotonGGUFEngine

    base_p = tmp_path / "base.gguf"
    meta = {
        "general.architecture": "llama",
        "general.name": "tiny-llama",
        "llama.block_count": 2,
        "llama.embedding_length": 32,
        "llama.attention.head_count": 4,
        "llama.attention.head_count_kv": 2,
        "llama.rope.dimension_count": 8,
        "llama.rope.freq_base": 500_000.0,
        "llama.context_length": 8192,
        "photon_r.enabled": False,
    }
    write_photon_sidecar_gguf(base_p, metadata=meta, tensors_f32={"token_embd.weight": np.zeros((16, 32), dtype=np.float32)})

    out_sidecar = tmp_path / "out.photon-r.gguf"
    parser = build_parser()
    # Run twice -> second call must overwrite cleanly without skipping
    args1 = parser.parse_args(["gguf-convert", "--gguf", str(base_p), "--out", str(out_sidecar), "--mode", "sidecar"])
    assert args1.func(args1) == 0 and out_sidecar.exists()
    args2 = parser.parse_args(["gguf-convert", "--gguf", str(base_p), "--out", str(out_sidecar), "--mode", "sidecar", "--force-fresh"])
    assert args2.func(args2) == 0

    # Verify ignore_embedded=True resets to fresh realtime_view even on an embedded updated GGUF
    upd_p = tmp_path / "updated.gguf"
    eng0 = PhotonGGUFEngine.open_realtime_view(base_p)
    PhotonGGUFEngine.convert_and_save(base_p, eng0.adapters, upd_p, mode="updated_gguf")
    assert PhotonGGUFEngine.open_realtime_view(upd_p, ignore_embedded=False).plan.mode == "embedded_updated"
    assert PhotonGGUFEngine.open_realtime_view(upd_p, ignore_embedded=True).plan.mode == "realtime_view"


def test_ragged_kv_live_k8v4_backing_promote_rollback_and_cli() -> None:
    """Verify live `backing_format='k8v4'` inside TorchRaggedKVCache (2.4x RAM cut + promote + rollback + parity)."""
    from photon_r.cli import build_parser
    from photon_r.retrofit.config import EngineBudget, ModelProfile, RetrofitConfig
    from photon_r.torch_core.adapter import PhotonAdapterBundle
    from photon_r.torch_core.ragged_kv import TorchRaggedKVCache, ragged_attention_forward

    torch.manual_seed(11)
    prof = ModelProfile(
        name="tiny-k8v4",
        num_hidden_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        rotary_dim=32,
        rope_theta=10_000.0,
        max_position_embeddings=4096,
        layer_types=("full_attention", "full_attention"),
        kv_source_layers=(0, 1),
    )
    adapters = PhotonAdapterBundle(prof, bottleneck_dim=32, lora_rank=4)
    rcfg = RetrofitConfig(tier2_block_size=16, sink_tokens=4, recent_window_tokens=16)

    c_bf16 = TorchRaggedKVCache(prof, adapters, rcfg, EngineBudget(raw_backing_format="bf16"))
    c_k8v4 = TorchRaggedKVCache(prof, adapters, rcfg, EngineBudget(raw_backing_format="k8v4"))

    t_len = 132  # 4 sink + 8 full blocks of 16 tokens
    pos = torch.arange(t_len, dtype=torch.long)
    k = torch.randn(1, 2, t_len, 64)
    v = torch.randn(1, 2, t_len, 64)
    q = torch.randn(1, 4, 1, 64)
    q_pos = torch.tensor([t_len], dtype=torch.long)

    with torch.no_grad():
        for lid in prof.kv_source_layers:
            c_bf16.layer_states[lid].append_kv(k, v, pos)
            c_k8v4.layer_states[lid].append_kv(k, v, pos)

        s_bf16 = c_bf16.raw_backing_summary()
        s_k8v4 = c_k8v4.raw_backing_summary()
        assert s_k8v4["format"] == "k8v4" and s_k8v4["num_blocks"] == s_bf16["num_blocks"] == 16
        assert float(s_k8v4["compression_ratio"]) >= 2.25, f"Expected >=2.25x vs BF16, got {s_k8v4}"
        assert int(s_k8v4["total_bytes"]) < int(s_bf16["total_bytes"])

        # Promote an evicted older block (bid=0) from k8v4 CPU backing and verify attention parity vs BF16!
        for c in (c_bf16, c_k8v4):
            c.layer_states[0].promote_to_raw(0, device="cpu")
        out_bf16, _ = ragged_attention_forward(q, q_pos, c_bf16.layer_states[0])
        out_k8v4, _ = ragged_attention_forward(q, q_pos, c_k8v4.layer_states[0])
        cos = torch.nn.functional.cosine_similarity(out_bf16.float().flatten(), out_k8v4.float().flatten(), dim=0).item()
        assert cos > 0.99, f"Expected live k8v4 promoted attention cosine > 0.99, got {cos}"

        # Rollback across a block boundary must cleanly materialize k8v4 block back into staging tail!
        c_k8v4.layer_states[0].rollback_tokens(5)
        assert c_k8v4.layer_states[0].total_tokens == t_len - 5
        assert c_k8v4.layer_states[0].tail_k is not None and c_k8v4.layer_states[0].tail_k.shape[2] == 11

    # Verify CLI parser accepts --backing-format k8v4 --async-prefetch
    parser = build_parser()
    args = parser.parse_args(["gguf-run", "--gguf", "dummy.gguf", "--prompt", "hi", "--backing-format", "k8v4", "--async-prefetch"])
    assert args.backing_format == "k8v4" and args.async_prefetch is True

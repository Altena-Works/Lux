"""Comprehensive CPU tests for Looped Transformers (Inkling-2-Mini) & Sparse MoE (Qwen3.8-FN)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from photon_r.gguf.codec import write_photon_sidecar_gguf
from photon_r.gguf.engine import PhotonGGUFEngine, profile_from_gguf
from photon_r.retrofit.calibration import WSDConfig
from photon_r.retrofit.config import (
    LoopedLayerSchedule,
    ModelProfile,
    MoEProfile,
    RetrofitConfig,
    inkling_2_mini_profile,
    profile_from_hf_config,
    qwen38_fn_profile,
)
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r
from photon_r.retrofit.trainer import PhotonCalibrator
from photon_r.torch_core.adapter import PhotonAdapterBundle
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache
from photon_r.torch_core.semigroup_compactor import default_sched_a_groups


class _MiniSparseMoE(nn.Module):
    """Minimal Top-K Sparse MoE + Optional Shared Expert FFN (mirrors Inkling-2-Mini & Qwen3.8-FN)."""

    def __init__(self, hidden: int, inter: int, n_experts: int = 4, top_k: int = 2, shared: bool = True) -> None:
        super().__init__()
        self.top_k = top_k
        self.gate = nn.Linear(hidden, n_experts, bias=False)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(hidden, inter, bias=False), nn.SiLU(), nn.Linear(inter, hidden, bias=False)) for _ in range(n_experts)])
        self.shared_expert = (
            nn.Sequential(nn.Linear(hidden, inter, bias=False), nn.SiLU(), nn.Linear(inter, hidden, bias=False))
            if shared
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.gate(x), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(x)
        for e_id, exp in enumerate(self.experts):
            mask = (topk_idx == e_id)
            if mask.any():
                w = (topk_w * mask.to(topk_w.dtype)).sum(dim=-1, keepdim=True)
                out = out + w * exp(x)
        if self.shared_expert is not None:
            out = out + self.shared_expert(x)
        return out


class _FusedQKVAttn(nn.Module):
    """Attention module using fused `qkv_proj` (and optional Qwen3.5/3.8 output gate) + `o_proj`."""

    def __init__(self, hidden: int, n_q: int, n_kv: int, head_dim: int, gated: bool = False) -> None:
        super().__init__()
        self.n_q = n_q
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.gated = gated
        q_out = (2 if gated else 1) * n_q * head_dim
        self.qkv_proj = nn.Linear(hidden, q_out + 2 * n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_q * head_dim, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor, **kwargs):
        bsz, seq_len, _ = hidden_states.shape
        q_dim = self.n_q * self.head_dim
        kv_dim = self.n_kv * self.head_dim
        qkv = self.qkv_proj(hidden_states)
        if self.gated:
            q_raw, k_raw, v_raw = torch.split(qkv, [2 * q_dim, kv_dim, kv_dim], dim=-1)
            q, g = torch.chunk(q_raw.view(bsz, seq_len, self.n_q, 2 * self.head_dim), 2, dim=-1)
            g = g.reshape(bsz, seq_len, q_dim)
        else:
            q_raw, k_raw, v_raw = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
            q = q_raw.view(bsz, seq_len, self.n_q, self.head_dim)
            g = None
        k = k_raw.view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
        v = v_raw.view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
        q = q.transpose(1, 2)
        group = self.n_q // self.n_kv
        if group > 1:
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(bsz, seq_len, q_dim)
        if g is not None:
            out = out * torch.sigmoid(g)
        return self.o_proj(out), None


class _MiniLoopedMoELayer(nn.Module):
    def __init__(self, hidden: int, n_q: int, n_kv: int, head_dim: int, gated: bool = False) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden)
        self.self_attn = _FusedQKVAttn(hidden, n_q, n_kv, head_dim, gated=gated)
        self.norm2 = nn.RMSNorm(hidden)
        self.mlp = _MiniSparseMoE(hidden, hidden * 2, n_experts=4, top_k=2, shared=True)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        attn_out, _ = self.self_attn(self.norm1(x), **kwargs)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class MiniLoopedMoEModel(nn.Module):
    """Mini Inkling-2-Mini architecture: 6 physical layers (`2 + 3x2 + 2 = 10` logical passes) + SWA/Global + MoE."""

    def __init__(self, vocab_size: int = 128, hidden: int = 64, n_q: int = 4, n_kv: int = 2, head_dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList([_MiniLoopedMoELayer(hidden, n_q, n_kv, head_dim, gated=False) for _ in range(6)])
        self.norm = nn.RMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

        # Physical layers: 0=SWA, 1=Global(prelude), 2=SWA(core), 3=Global(core x3!), 4=SWA(coda), 5=Global(coda)
        # Logical global KV planes: 1 (prelude), 3, 5, 7 (core passes 0,1,2!), 9 (coda) -> 5 independent KV planes!
        sched = LoopedLayerSchedule(physical_layers=6, core_start=2, core_end=4, num_passes=3, gate_rank=16)
        phys_types = ("sliding_attention", "full_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention")
        log_types = sched.unroll_layer_types(phys_types)
        kv_srcs = tuple(i for i, t in enumerate(log_types) if t == "full_attention")
        self.profile = ModelProfile(
            name="mini-inkling-looped-moe",
            num_hidden_layers=6,
            hidden_size=hidden,
            num_attention_heads=n_q,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
            rotary_dim=head_dim,
            rope_theta=100_000.0,
            max_position_embeddings=65_536,
            layer_types=log_types,
            kv_source_layers=kv_srcs,
            sliding_window=32,
            loop_schedule=sched,
            moe=MoEProfile(num_experts=4, num_experts_per_tok=2, num_shared_experts=1, moe_intermediate_size=hidden * 2),
            use_value_norm=True,
            qk_l2_clip=20.0,
        )

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        x = self.embed(input_ids)
        assert self.profile.loop_schedule is not None
        for phys_lid in self.profile.loop_schedule.execution_order():
            x = self.layers[phys_lid](x, position_ids=position_ids)
        return self.lm_head(self.norm(x))


def test_real_hf_config_introspection_inkling_2_mini_and_qwen38_fn() -> None:
    """Verify exact HF config.json auto-introspection matches real Inkling-2-Mini and Qwen3.8-Flash-Next."""
    # 1. Real thinkingmachines/Inkling-2-Mini config fields
    inkling_cfg = SimpleNamespace(
        _name_or_path="thinkingmachines/Inkling-2-Mini",
        model_type="inkling2_loop_text",
        num_hidden_layers=24,
        hidden_size=2304,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        model_max_length=1_048_576,
        local_layer_ids=[0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
        sliding_window_size=1024,
        loop_config={"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": False},
        n_routed_experts=128,
        n_shared_experts=0,
        num_experts_per_tok=8,
        intermediate_size=1152,
        route_scale=8.0,
        use_value_norm_no_gamma=True,
        qk_l2_clip_threshold=22.627416997969522,
        log_scaling_alpha=0.1,
        log_scaling_n_floor=8192,
    )
    p_ink = profile_from_hf_config(inkling_cfg)
    assert p_ink.is_looped and p_ink.is_moe
    assert p_ink.num_hidden_layers == 24
    assert p_ink.logical_num_layers == 48
    assert p_ink.physical_kv_source_layers == (5, 11, 17, 23)
    assert p_ink.kv_source_layers == (5, 11, 17, 23, 29, 35, 41, 47)
    assert p_ink.physical_to_logical_kv_map() == {5: (5,), 11: (11, 23, 35), 17: (17, 29, 41), 23: (47,)}
    assert p_ink.moe is not None and p_ink.moe.num_experts == 128 and p_ink.moe.num_experts_per_tok == 8
    assert p_ink.use_value_norm is True and abs((p_ink.qk_l2_clip or 0.0) - 22.6274) < 1e-3
    # Verify Sched A on 48 logical layers produces optimal [32,32,32,32,16,16,16,32] -> >250x @ 512K!
    sched_ink = default_sched_a_groups(p_ink)
    assert [sched_ink[lid] for lid in p_ink.kv_source_layers] == [32, 32, 32, 32, 16, 16, 16, 32]
    assert inkling_2_mini_profile().kv_source_layers == p_ink.kv_source_layers

    # 2. Real Qwen/Qwen3.8-Flash-Next config fields
    q38_cfg = SimpleNamespace(
        _name_or_path="Qwen/Qwen3.8-Flash-Next",
        model_type="qwen4_exp_text",
        num_hidden_layers=48,
        hidden_size=2560,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        max_position_embeddings=262_144,
        full_attention_interval=4,
        layer_types=["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(48)],
        rope_parameters={"partial_rotary_factor": 0.25, "rope_theta": 10_000_000},
        num_experts=512,
        num_experts_per_tok=10,
        moe_intermediate_size=640,
        shared_expert_intermediate_size=640,
        hc_count=4,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    )
    p_q38 = profile_from_hf_config(q38_cfg)
    assert (not p_q38.is_looped) and p_q38.is_moe
    assert p_q38.num_hidden_layers == 48 and p_q38.logical_num_layers == 48
    assert p_q38.rotary_dim == 64 and p_q38.nope_dim == 192
    assert p_q38.kv_source_layers == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47)
    assert p_q38.hc_mult == 4 and p_q38.sparse_index_topk == 2048
    assert p_q38.moe is not None and p_q38.moe.num_experts == 512 and p_q38.moe.num_experts_per_tok == 10
    assert qwen38_fn_profile().kv_source_layers == p_q38.kv_source_layers


def test_looped_moe_virtual_kv_isolation_fused_qkv_and_calibration() -> None:
    """Verify Looped MoE forward pass isolates KV per (physical_layer, loop_pass) with 100% frozen MoE weights."""
    torch.manual_seed(2026)
    model = MiniLoopedMoEModel()
    prof = model.profile
    assert prof.physical_kv_source_layers == (1, 3, 5)
    assert prof.kv_source_layers == (1, 3, 5, 7, 9)
    assert prof.physical_to_logical_kv_map() == {1: (1,), 3: (3, 5, 7), 5: (9,)}

    # Snapshot MoE router + expert weights before attaching Lux
    moe_snap = {k: v.detach().clone() for k, v in model.named_parameters() if "mlp." in k}

    # 1. Stage-1 + Stage-2 Calibration across ALL 5 logical planes (3 loop passes of physical layer 3!)
    cal = PhotonCalibrator(model, prof, bottleneck_dim=16, lora_rank=4)
    batches = [torch.randint(0, 128, (1, 128))]
    rep = cal.calibrate_v04_retrieval_aware(
        batches,
        wsd_config=WSDConfig(total_steps=10, peak_lr=2e-3, min_lr=2e-4),
        block_size=16,
        sink_tokens=4,
        recent_window_tokens=32,
        far_query_offset=16,
    )
    assert rep.layers_calibrated == 5, f"Expected all 5 logical planes calibrated, got {rep.layers_calibrated}"
    # Verify distinct DC centroids across loop passes 3, 5, 7 of the SAME physical layer 3!
    mu3 = cal.adapters.get_layer(3).mu_k
    mu5 = cal.adapters.get_layer(5).mu_k
    mu7 = cal.adapters.get_layer(7).mu_k
    assert not torch.allclose(mu3, mu5, atol=1e-4), "Loop pass 0 and pass 1 must have distinct DC centroids!"
    assert not torch.allclose(mu5, mu7, atol=1e-4), "Loop pass 1 and pass 2 must have distinct DC centroids!"

    # 2. Live Ragged KV inference with Semigroup compaction across looped passes
    rcfg = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=16, sink_tokens=4, recent_window_tokens=16, enable_t2mlr_bridge=False)
    handle = attach_photon_r(model, profile=prof, adapters=cal.adapters, retrofit_config=rcfg, freeze_base=True)
    cache = TorchRaggedKVCache(prof, cal.adapters, retrofit_config=rcfg, compact_groups={lid: 2 for lid in prof.kv_source_layers})
    handle.bind_cache(cache)
    for p in handle.proxies.values():
        p.force_photon = True

    try:
        x_prefill = torch.randint(0, 128, (1, 96))
        handle.reset_loop_cursors()
        out1 = model(x_prefill, position_ids=torch.arange(96).unsqueeze(0))
        assert torch.isfinite(out1).all()
        # Every logical plane (1, 3, 5, 7, 9) must hold EXACTLY 96 tokens (ZERO clobbering across 3x loop!)
        for lid in prof.kv_source_layers:
            st = cache.layer_states[lid]
            assert st.total_tokens == 96, f"Logical layer {lid} expected 96 tokens, got {st.total_tokens}"
            assert abs(st.verify_total_token_mass() - 96.0) < 1e-2

        # 1-token decode step across all 3 loop passes
        x_dec = torch.randint(0, 128, (1, 1))
        out2 = model(x_dec, position_ids=torch.tensor([[96]]))
        assert torch.isfinite(out2).all()
        for lid in prof.kv_source_layers:
            assert cache.layer_states[lid].total_tokens == 97

        # Verify collect_last_queries() returns all 5 logical layers!
        qs = handle.collect_last_queries()
        assert set(qs.keys()) == {1, 3, 5, 7, 9}
    finally:
        handle.bind_cache(None)
        detach_photon_r(handle)

    # Verify 100% bit-exact MoE router & expert weight preservation after attach+detach!
    for k, orig_v in moe_snap.items():
        cur_v = dict(model.named_parameters())[k]
        assert torch.equal(orig_v, cur_v), f"MoE weight {k} mutated!"


def test_gguf_looped_and_moe_auto_introspection_and_manifest(tmp_path: Path) -> None:
    """Verify GGUF reader & runtime manifest auto-detect Looped (Inkling) and MoE (Qwen3.8-FN) metadata."""
    gguf_p = tmp_path / "mini_inkling_moe.gguf"
    meta = {
        "general.architecture": "inkling2",
        "general.name": "Mini-Inkling-2-MoE",
        "photon_r.enabled": False,
        "inkling2.block_count": 24,
        "inkling2.embedding_length": 2304,
        "inkling2.attention.head_count": 24,
        "inkling2.attention.head_count_kv": 8,
        "inkling2.attention.key_length": 128,
        "inkling2.rope.dimension_count": 128,
        "inkling2.rope.freq_base": 1_000_000.0,
        "inkling2.context_length": 1_048_576,
        "inkling2.attention.sliding_window": 1024,
        "inkling2.attention.local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
        "inkling2.loop.core_start": 6,
        "inkling2.loop.core_end": 18,
        "inkling2.loop.num_passes": 3,
        "inkling2.loop.gate_rank": 64,
        "inkling2.expert_count": 128,
        "inkling2.expert_used_count": 8,
        "inkling2.expert_shared_count": 0,
    }
    write_photon_sidecar_gguf(gguf_p, metadata=meta, tensors_f32={"token_embd.weight": np.zeros((16, 16), dtype=np.float32)})
    prof, _ = profile_from_gguf(gguf_p)
    assert prof.is_looped and prof.is_moe
    assert prof.logical_num_layers == 48
    assert prof.kv_source_layers == (5, 11, 17, 23, 29, 35, 41, 47)
    assert prof.moe is not None and prof.moe.num_experts == 128

    eng = PhotonGGUFEngine.open_realtime_view(gguf_p)
    man_p = eng.export_runtime_manifest(tmp_path / "inkling_manifest.json")
    import json
    man = json.loads(man_p.read_text(encoding="utf-8"))
    assert man["logical_layers"] == 48
    assert man["looped"]["num_passes"] == 3
    assert man["moe"]["num_experts"] == 128
    assert man["physical_kv_source_layers"] == [5, 11, 17, 23]


class _MiniLinearAttnLayer(nn.Module):
    """Minimal GDN linear-attention placeholder + Sparse MoE (skipped by Lux proxy)."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden)
        self.linear_attn = nn.Linear(hidden, hidden, bias=False)
        self.norm2 = nn.RMSNorm(hidden)
        self.mlp = _MiniSparseMoE(hidden, hidden * 2, n_experts=6, top_k=2, shared=True)

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        x = x + self.linear_attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class MiniQwen38FNModel(nn.Module):
    """Mini Qwen3.8-Flash-Next: 8 layers (3:1 GDN + Gated Full-Attn `q_proj->(q,g)`), partial RoPE 25%, Sparse MoE."""

    def __init__(self, vocab_size: int = 128, hidden: int = 64, n_q: int = 6, n_kv: int = 2, head_dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList([
            _MiniLoopedMoELayer(hidden, n_q, n_kv, head_dim, gated=True)
            if (i + 1) % 4 == 0
            else _MiniLinearAttnLayer(hidden)
            for i in range(8)
        ])
        self.norm = nn.RMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        self.profile = ModelProfile(
            name="mini-qwen38-fn",
            num_hidden_layers=8,
            hidden_size=hidden,
            num_attention_heads=n_q,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
            rotary_dim=head_dim // 4,
            rope_theta=10_000_000.0,
            max_position_embeddings=262_144,
            layer_types=tuple("full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(8)),
            kv_source_layers=(3, 7),
            moe=MoEProfile(num_experts=6, num_experts_per_tok=2, num_shared_experts=1, moe_intermediate_size=hidden * 2),
            hc_mult=4,
            sparse_index_topk=2048,
        )

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        x = self.embed(input_ids)
        for lay in self.layers:
            x = lay(x, position_ids=position_ids)
        return self.lm_head(self.norm(x))


def test_qwen38_fn_hybrid_moe_gated_attn_and_gguf(tmp_path: Path) -> None:
    """Verify Qwen3.8-FN 3:1 hybrid GDN+QSA, gated fused QKV, partial RoPE 25%, frozen MoE, and GGUF introspection."""
    torch.manual_seed(3800)
    model = MiniQwen38FNModel()
    prof = model.profile
    assert prof.kv_source_layers == (3, 7) and prof.rotary_dim == 4 and prof.nope_dim == 12
    moe_snap = {k: v.detach().clone() for k, v in model.named_parameters() if "mlp." in k or "linear_attn." in k}

    cal = PhotonCalibrator(model, prof, bottleneck_dim=16, lora_rank=4)
    rep = cal.calibrate_v04_retrieval_aware(
        [torch.randint(0, 128, (1, 128))],
        wsd_config=WSDConfig(total_steps=10, peak_lr=2e-3, min_lr=2e-4),
        block_size=16,
        sink_tokens=4,
        recent_window_tokens=32,
        far_query_offset=16,
    )
    assert rep.layers_calibrated == 2

    rcfg = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=16, sink_tokens=4, recent_window_tokens=16, enable_t2mlr_bridge=False)
    handle = attach_photon_r(model, profile=prof, adapters=cal.adapters, retrofit_config=rcfg, freeze_base=True)
    assert set(handle.proxies.keys()) == {3, 7}
    cache = TorchRaggedKVCache(prof, cal.adapters, retrofit_config=rcfg, compact_groups={3: 2, 7: 2})
    handle.bind_cache(cache)
    for p in handle.proxies.values():
        p.force_photon = True
    try:
        out = model(torch.randint(0, 128, (1, 96)), position_ids=torch.arange(96).unsqueeze(0))
        assert torch.isfinite(out).all()
        for lid in (3, 7):
            assert cache.layer_states[lid].total_tokens == 96
            assert abs(cache.layer_states[lid].verify_total_token_mass() - 96.0) < 1e-2
    finally:
        handle.bind_cache(None)
        detach_photon_r(handle)

    for k, orig_v in moe_snap.items():
        assert torch.equal(orig_v, dict(model.named_parameters())[k]), f"Weight {k} mutated!"

    # GGUF introspection for Qwen3.8-FN (48L 3:1 hybrid + 512 experts)
    gguf_p = tmp_path / "mini_qwen38_fn.gguf"
    meta = {
        "general.architecture": "qwen35moe",
        "general.name": "Qwen3.8-Flash-Next",
        "photon_r.enabled": False,
        "qwen35moe.block_count": 48,
        "qwen35moe.embedding_length": 2560,
        "qwen35moe.attention.head_count": 24,
        "qwen35moe.attention.head_count_kv": 2,
        "qwen35moe.attention.key_length": 256,
        "qwen35moe.rope.dimension_count": 64,
        "qwen35moe.rope.freq_base": 10_000_000.0,
        "qwen35moe.context_length": 262_144,
        "qwen35moe.full_attention_interval": 4,
        "qwen35moe.expert_count": 512,
        "qwen35moe.expert_used_count": 10,
        "qwen35moe.expert_shared_count": 1,
    }
    write_photon_sidecar_gguf(gguf_p, metadata=meta, tensors_f32={"token_embd.weight": np.zeros((16, 16), dtype=np.float32)})
    p_gg, _ = profile_from_gguf(gguf_p)
    assert (not p_gg.is_looped) and p_gg.is_moe
    assert p_gg.kv_source_layers == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47)
    assert p_gg.moe is not None and p_gg.moe.num_experts == 512 and p_gg.moe.num_experts_per_tok == 10


def test_native_hf_inkling2_loop_exact_equivalence_and_compression() -> None:
    """E2E test on the REAL HuggingFace `Inkling2LoopForCausalLM` class (exact NoPE+RelBias+LogScale+Sink+Loop)."""
    import pytest

    mod = pytest.importorskip("transformers.models.inkling2_loop")
    Inkling2LoopTextConfig = mod.Inkling2LoopTextConfig
    Inkling2LoopForCausalLM = mod.Inkling2LoopForCausalLM

    torch.manual_seed(42)
    cfg = Inkling2LoopTextConfig(
        vocab_size=256,
        unpadded_vocab_size=256,
        eos_token_id=0,
        hidden_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=16,
        d_rel=8,
        rel_extent=32,
        log_scaling_n_floor=16,
        log_scaling_alpha=0.1,
        n_layers_per_attn_res_block=2,
        layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=3,
        loop_gate_rank=8,
        use_cache=True,
    )
    model = Inkling2LoopForCausalLM(cfg).eval()
    prof = profile_from_hf_config(model.config)
    assert prof.is_looped and prof.is_moe and prof.rotary_dim == 0 and prof.has_attn_sink
    assert prof.physical_kv_source_layers == (1, 3, 5)
    assert prof.kv_source_layers == (1, 3, 5, 7, 9)

    ids = torch.randint(0, 256, (1, 48))
    with torch.no_grad():
        base1 = model(input_ids=ids[:, :40], use_cache=True)
        base2 = model(input_ids=ids[:, 40:41], cache=base1.cache, use_cache=True)

    adapters = PhotonAdapterBundle(prof, bottleneck_dim=16, lora_rank=4)
    rcfg_exact = RetrofitConfig(
        bypass_below_tokens=0, tier2_block_size=16, sink_tokens=4, recent_window_tokens=128, enable_t2mlr_bridge=False
    )
    handle = attach_photon_r(model, profile=prof, adapters=adapters, retrofit_config=rcfg_exact, freeze_base=True)
    cache_exact = TorchRaggedKVCache(prof, adapters, rcfg_exact, use_sched_a=False)
    handle.bind_cache(cache_exact)
    for p in handle.proxies.values():
        p.force_photon = True
    try:
        with torch.no_grad():
            lux1 = model(input_ids=ids[:, :40], use_cache=True)
            lux2 = model(input_ids=ids[:, 40:41], cache=lux1.cache, use_cache=True)
        # Machine-precision match against unmodified native Inkling2LoopForCausalLM!
        assert (lux1.logits[:, -1, :] - base1.logits[:, -1, :]).abs().max().item() < 1e-4
        assert (lux2.logits[:, -1, :] - base2.logits[:, -1, :]).abs().max().item() < 1e-4
        # Per-loop-pass KV isolation across logical passes (3, 5, 7) of physical layer 3
        assert not torch.allclose(cache_exact.layer_states[3].sink_k, cache_exact.layer_states[5].sink_k)
        assert not torch.allclose(cache_exact.layer_states[5].sink_k, cache_exact.layer_states[7].sink_k)

        # Compressed Tier-2 + Phase E probe_only + autoregressive decode
        rcfg_comp = RetrofitConfig(
            bypass_below_tokens=0, tier2_block_size=8, sink_tokens=4, recent_window_tokens=8, enable_t2mlr_bridge=False
        )
        cache_comp = TorchRaggedKVCache(prof, adapters, rcfg_comp, use_sched_a=False)
        handle.bind_cache(cache_comp)
        with torch.no_grad():
            c1 = model(input_ids=ids[:, :40], use_cache=True)
            handle.set_probe_only(True)
            model(input_ids=ids[:, 40:44], cache=c1.cache, use_cache=True)
            handle.set_probe_only(False)
            assert set(handle.collect_last_queries().keys()) == set(prof.kv_source_layers)
            c2 = model(input_ids=ids[:, 40:41], cache=c1.cache, use_cache=True)
        assert torch.isfinite(c2.logits).all()
        assert cache_comp.layer_states[3].resident_slot_count() < 41
    finally:
        handle.bind_cache(None)
        detach_photon_r(handle)


def test_native_hf_qwen4_exp_exact_equivalence_and_compression() -> None:
    """E2E test on the REAL HuggingFace `Qwen4ExpForCausalLM` (Qwen3.8-Flash-Next) class."""
    import pytest

    mod = pytest.importorskip("transformers.models.qwen4_exp")
    Qwen4ExpTextConfig = mod.Qwen4ExpTextConfig
    Qwen4ExpForCausalLM = mod.Qwen4ExpForCausalLM

    torch.manual_seed(42)
    cfg = Qwen4ExpTextConfig(
        vocab_size=256,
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
        rope_parameters={
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000.0,
            "rope_type": "default",
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
        },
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
        indexer_budget=64,
        indexer_compress_ratio=4,
        use_cache=True,
    )
    model = Qwen4ExpForCausalLM(cfg).eval()
    prof = profile_from_hf_config(model.config)
    assert (not prof.is_looped) and prof.is_moe and prof.hc_mult == 4
    assert prof.rotary_dim == 8 and prof.kv_source_layers == (3, 7)

    ids = torch.randint(0, 256, (1, 48))
    with torch.no_grad():
        base1 = model(input_ids=ids[:, :40], use_cache=True)
        base2 = model(input_ids=ids[:, 40:41], cache=base1.cache, use_cache=True)

    adapters = PhotonAdapterBundle(prof, bottleneck_dim=16, lora_rank=4)
    rcfg_exact = RetrofitConfig(
        bypass_below_tokens=0, tier2_block_size=16, sink_tokens=4, recent_window_tokens=128, enable_t2mlr_bridge=False
    )
    handle = attach_photon_r(model, profile=prof, adapters=adapters, retrofit_config=rcfg_exact, freeze_base=True)
    cache_exact = TorchRaggedKVCache(prof, adapters, rcfg_exact, use_sched_a=False)
    handle.bind_cache(cache_exact)
    for p in handle.proxies.values():
        p.force_photon = True
    try:
        with torch.no_grad():
            lux1 = model(input_ids=ids[:, :40], use_cache=True)
            lux2 = model(input_ids=ids[:, 40:41], cache=lux1.cache, use_cache=True)
        # Machine-precision match against unmodified native Qwen4ExpForCausalLM!
        assert (lux1.logits[:, -1, :] - base1.logits[:, -1, :]).abs().max().item() < 1e-4
        assert (lux2.logits[:, -1, :] - base2.logits[:, -1, :]).abs().max().item() < 1e-4

        # Compressed chunked prefill + Phase E probe_only + 2-step autoregressive decode
        rcfg_comp = RetrofitConfig(
            bypass_below_tokens=0, tier2_block_size=8, sink_tokens=4, recent_window_tokens=8, enable_t2mlr_bridge=False
        )
        cache_comp = TorchRaggedKVCache(prof, adapters, rcfg_comp, use_sched_a=False)
        handle.bind_cache(cache_comp)
        with torch.no_grad():
            o1 = model(input_ids=ids[:, :20], use_cache=True)
            o2 = model(input_ids=ids[:, 20:40], cache=o1.cache, use_cache=True)
            handle.set_probe_only(True)
            model(input_ids=ids[:, 40:44], cache=o2.cache, use_cache=True)
            handle.set_probe_only(False)
            assert set(handle.collect_last_queries().keys()) == {3, 7}
            o3 = model(input_ids=ids[:, 40:41], cache=o2.cache, use_cache=True)
            o4 = model(input_ids=ids[:, 41:42], cache=o3.cache, use_cache=True)
        assert torch.isfinite(o4.logits).all()
        assert cache_comp.get_seq_length(3) == 42 and cache_comp.layer_states[3].resident_slot_count() < 42
    finally:
        handle.bind_cache(None)
        detach_photon_r(handle)

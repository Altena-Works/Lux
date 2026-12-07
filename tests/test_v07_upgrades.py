"""CPU unit & integration tests for Lux v0.7 upgrades:
  1. PR #12 bounded-output prefill (`lm_head` skip on intermediate chunks + `logits_to_keep=1` exact parity).
  2. KV-Aware Salience Gate (`val_res_sal_weight`, `key_contrast_sal_weight`, v0.4 backward compatibility)
     + Stage-2 End-to-End Logit-KL/CE Distillation with EMA, Plateau WSD Cooldown, Resumable Checkpoints & ExStrata Gate.
  3. Phase G Choice-Contrastive Balanced MCQ Retrieval (`parse_mcq_options` + `query_choice_contrastive_boost`,
     strict zero-op on non-MCQ queries!).
  4. Native DeepSeek MLA (`DeepseekV2/V3/V4.1`) Proxy (`_extract_deepseek_mla_qkv`) exact zero-compression parity
     + compressed forward with frozen Sparse MoE.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from photon_r.benchmarks.suite import MiniQwen35Model
from photon_r.core.byte_engram import ByteEngramIndex
from photon_r.engine.runtime import PhotonREngine, _forward_compact_outputs
from photon_r.retrofit.calibration import WSDConfig
from photon_r.retrofit.config import EngineBudget, ModelProfile, RetrofitConfig, profile_from_hf_config
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r
from photon_r.retrofit.trainer import PhotonCalibrator
from photon_r.torch_core.adapter import PhotonAdapterBundle
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache
from photon_r.torch_core.rope_ops import apply_rope_partial_torch, yarn_frequencies_torch
from photon_r.core.rope_dc import RoPESpec


def test_pr12_prefill_skips_lm_head_and_preserves_exact_logits() -> None:
    """PR #12 inspired optimization: intermediate chunks skip `lm_head`, final chunk computes 1 row bit-identically."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(3)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = Qwen2ForCausalLM(cfg).eval()

    lm_head_calls: list[tuple[int, ...]] = []
    orig_lm_head = model.lm_head.forward

    def _spy_lm_head(x: torch.Tensor) -> torch.Tensor:
        lm_head_calls.append(tuple(x.shape))
        return orig_lm_head(x)

    model.lm_head.forward = _spy_lm_head  # type: ignore[method-assign]

    ids = torch.randint(0, 256, (1, 48))
    prof = profile_from_hf_config(model.config)
    rcfg = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=16, sink_tokens=4, recent_window_tokens=16)

    # 1. Stage-1 sweep must make ZERO lm_head calls!
    cal = PhotonCalibrator(model, prof, retrofit_config=rcfg, bottleneck_dim=16, lora_rank=4)
    cal.sweep_pre_rope_samples([ids])
    assert len(lm_head_calls) == 0, f"Expected 0 lm_head calls during Stage-1 sweep, got {lm_head_calls}"

    # 2. Intermediate chunk skip + final chunk logits_to_keep=1 -> exact last-token parity vs full forward!
    with torch.no_grad():
        pos_full = torch.arange(48).unsqueeze(0)
        ref_last = model(ids, position_ids=pos_full).logits[:, -1, :].clone()
        lm_head_calls.clear()

        out_compact = _forward_compact_outputs(model, ids, pos_full, need_logits=True, need_hidden_states=False)
        assert lm_head_calls == [(1, 1, 32)], f"Expected 1-row lm_head input, got {lm_head_calls}"
        assert out_compact.logits.shape == (1, 1, 256)
        assert torch.allclose(out_compact.logits[:, -1, :], ref_last, atol=1e-6, rtol=1e-6)

    # 3. PhotonREngine.generate with 3 prefill chunks (chunk_size=16) calls lm_head ONLY on final chunk (1 row)!
    lm_head_calls.clear()
    eng = PhotonREngine(model, profile=prof, retrofit_config=rcfg)
    try:
        out_ids, stats = eng.generate(ids, max_new_tokens=2, chunk_size=16, force_photon=True)
        assert out_ids.shape[1] == 50 and stats.generated_tokens == 2
        # 1 prefill final-chunk call (1 row) + 2 decode calls (1 row each) -> EVERY call had seq_len==1!
        assert len(lm_head_calls) == 3 and all(sh[1] == 1 for sh in lm_head_calls), f"Unexpected lm_head shapes: {lm_head_calls}"
    finally:
        eng.detach()


def test_kv_aware_salience_compat_and_stage2_distill_with_checkpoint_resume(tmp_path: Path) -> None:
    """Verify KV-Aware Salience (v0.4 safetensors compat) + Stage-2 Logit-KL/CE + EMA + Plateau Cooldown + Resume."""
    torch.manual_seed(17)
    model = MiniQwen35Model(vocab_size=64, hidden_size=32, num_layers=4, num_q_heads=4, num_kv_heads=2, head_dim=16)
    model.eval()
    prof = model.profile

    # 1. Backward compatibility: loading a genuine v0.4 safetensors file (lacking val_res/key_contrast keys) must succeed cleanly!
    from safetensors.torch import load_file, save_file

    ad_old = PhotonAdapterBundle(prof, bottleneck_dim=16, lora_rank=4)
    full_path = tmp_path / "full_v07.safetensors"
    ad_old.save_safetensors(full_path)
    sd_v04 = {
        k: v
        for k, v in load_file(str(full_path)).items()
        if not k.endswith(("val_res_sal_weight", "key_contrast_sal_weight"))
    }
    v04_path = tmp_path / "legacy_v04.safetensors"
    save_file(sd_v04, str(v04_path))
    ad_new = PhotonAdapterBundle(prof, bottleneck_dim=16, lora_rank=4)
    ad_new.load_safetensors(v04_path)
    assert torch.all(ad_new.get_layer(prof.kv_source_layers[0]).val_res_sal_weight == 0.0)

    # 2. KV-Aware Salience responds to high-residual Value tokens when weight > 0 while preserving simplex mass
    lay = ad_new.get_layer(prof.kv_source_layers[0])
    with torch.no_grad():
        lay.val_res_sal_weight.fill_(2.0)
        k_blk = torch.zeros(1, 2, 16, 16)
        v_blk = torch.zeros(1, 2, 16, 16)
        v_blk[:, :, 7, :] = 5.0  # Token 7 carries strong Value residual!
        sal = lay.compute_salience_logits(k_blk, v_blk)
        assert int(torch.argmax(sal[0, 0]).item()) == 7

    # 3. Stage-2 End-to-End Logit-KL + CE Distillation with checkpointing, resume, and ExStrata gate!
    batches = [torch.randint(0, 64, (1, 40)), torch.randint(0, 64, (1, 40))]
    ckpt_dir = tmp_path / "ckpts"
    cal = PhotonCalibrator(model, prof, bottleneck_dim=16, lora_rank=4)
    rep1 = cal.calibrate_v07_stage2_distill(
        batches,
        wsd_config=WSDConfig(total_steps=10, peak_lr=3e-3, min_lr=1e-4),
        block_size=8,
        sink_tokens=4,
        recent_window_tokens=8,
        top_k_kl=32,
        ema_decay=0.95,
        checkpoint_dir=ckpt_dir,
        save_every=5,
    )
    assert rep1.steps_run == 10 and rep1.tokens_seen == 400
    assert len(rep1.checkpoint_paths) == 2
    assert rep1.exstrata_gate is not None and math.isfinite(rep1.exstrata_gate.mean_kl_nats)
    # KV-aware salience weight should have received gradients & moved off 0
    assert any(
        float(cal.adapters.get_layer(lid).val_res_sal_weight.abs().max().item()) > 0.0
        for lid in prof.kv_source_layers
    )

    # Resume from step 5 checkpoint cleanly up to step 12
    cal2 = PhotonCalibrator(model, prof, bottleneck_dim=16, lora_rank=4)
    rep2 = cal2.calibrate_v07_stage2_distill(
        batches,
        wsd_config=WSDConfig(total_steps=12, peak_lr=3e-3, min_lr=1e-4),
        block_size=8,
        sink_tokens=4,
        recent_window_tokens=8,
        resume_from=ckpt_dir / "stage2_step_00005.pt",
        save_path=tmp_path / "v07_adapter.safetensors",
    )
    assert rep2.steps_run == 7 and rep2.tokens_seen == 5 * 40 + 7 * 40
    assert (tmp_path / "v07_adapter.safetensors").exists()


def test_phase_g_mcq_choice_contrastive_retrieval_and_zero_op_on_non_mcq() -> None:
    """Phase G boosts uncovered gold MCQ option via contrastive terms while staying 100% zero-op on non-MCQ."""
    idx = ByteEngramIndex()
    # Create 20 blocks: distractor option A ('nagle') repeats across 6 blocks; gold option C ('shutdown_waiting') in 1 block
    for b in range(20):
        if b in (1, 2, 3, 4, 5, 6):
            idx.add_block(b, "TCP termination Nagle algorithm socket buffer handshake packet.")
        elif b == 14:
            idx.add_block(b, "TCP termination sets tcp->shutdown_waiting to flush unacknowledged segments.")
        elif b == 10:
            idx.add_block(b, "TCP termination sends FIN packet to initiate peer close.")
        else:
            idx.add_block(b, f"Generic kernel networking module block number {b} documentation.")
    idx.seal()

    # 1. Non-MCQ query MUST return {} (strict zero-op -> zero regression!)
    non_mcq = "What does tcp->shutdown_waiting ensure during TCP connection termination?"
    assert ByteEngramIndex.parse_mcq_options(non_mcq) is None
    assert idx.query_choice_contrastive_boost(non_mcq, {1: 10.0, 2: 9.0}) == {}

    # 2. Structured 4-choice MCQ query parses cleanly and rescues uncovered gold option C (block 14)!
    mcq_q = (
        "Regarding TCP termination, which statement is correct?\n"
        "A. TCP termination uses the Nagle algorithm to coalesce packets.\n"
        "B. TCP termination waits for a FIN packet from the peer.\n"
        "C. TCP termination uses shutdown_waiting to flush unacknowledged segments.\n"
        "D. TCP termination disables socket keepalive timers."
    )
    parsed = ByteEngramIndex.parse_mcq_options(mcq_q)
    assert parsed is not None and len(parsed[1]) == 4
    # Pretend top_cores only covered blocks 1..6 (monopolized by option A 'Nagle')
    existing = {1: 12.0, 2: 11.5, 3: 11.0, 4: 10.5, 5: 10.0, 6: 9.5}
    boosts = idx.query_choice_contrastive_boost(mcq_q, existing, top_covered_k=6, per_option_cap=1)
    assert 14 in boosts and boosts[14] > 0.0, f"Expected gold option C block 14 to be rescued, got {boosts}"
    assert 10 in boosts, f"Expected uncovered option B block 10 to be balanced too, got {boosts}"


class _MiniDeepSeekMLAAttn(nn.Module):
    """HuggingFace-faithful DeepSeek-V2 / V3 / V4.1 Multi-Head Latent Attention (MLA) module."""

    def __init__(self, hidden: int, n_heads: int, q_rank: int, kv_rank: int, d_nope: int, d_rope: int, d_v: int) -> None:
        super().__init__()
        self.num_heads = n_heads
        self.qk_nope_head_dim = d_nope
        self.qk_rope_head_dim = d_rope
        self.v_head_dim = d_v
        self.kv_lora_rank = kv_rank
        self.q_a_proj = nn.Linear(hidden, q_rank, bias=False)
        self.q_a_layernorm = nn.RMSNorm(q_rank)
        self.q_b_proj = nn.Linear(q_rank, n_heads * (d_nope + d_rope), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(hidden, kv_rank + d_rope, bias=False)
        self.kv_a_layernorm = nn.RMSNorm(kv_rank)
        self.kv_b_proj = nn.Linear(kv_rank, n_heads * (d_nope + d_v), bias=False)
        self.o_proj = nn.Linear(n_heads * d_v, hidden, bias=False)
        self.spec = RoPESpec(head_dim=d_nope + d_rope, rotary_dim=d_rope, rope_theta=10_000.0)
        self.register_buffer("omega", yarn_frequencies_torch(self.spec, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None, **kwargs):
        b, t, _ = hidden_states.shape
        pos = position_ids[0].to(torch.float32) if position_ids is not None else torch.arange(t, dtype=torch.float32)
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states))).view(b, t, self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        comp = self.kv_a_proj_with_mqa(hidden_states)
        c_kv, k_pe = torch.split(comp, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv = self.kv_b_proj(self.kv_a_layernorm(c_kv)).view(b, t, self.num_heads, self.qk_nope_head_dim + self.v_head_dim).transpose(1, 2)
        k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_pe_e = k_pe.view(b, 1, t, self.qk_rope_head_dim).expand(-1, self.num_heads, -1, -1)

        # Native DeepSeek MLA RoPE on q_pe / k_pe only (exact equivalent to Partial-RoPE on [pe, nope])
        q_rot = apply_rope_partial_torch(torch.cat([q_pe, q_nope], dim=-1).float(), pos, self.spec, omega=self.omega)
        k_rot = apply_rope_partial_torch(torch.cat([k_pe_e, k_nope], dim=-1).float(), pos, self.spec, omega=self.omega)
        scores = torch.matmul(q_rot, k_rot.transpose(-1, -2)) / math.sqrt(float(self.qk_nope_head_dim + self.qk_rope_head_dim))
        mask = pos.view(1, 1, 1, -1) > pos.view(1, 1, -1, 1)
        probs = F.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        out = torch.matmul(probs, v.float()).to(hidden_states.dtype)
        merged = out.transpose(1, 2).contiguous().reshape(b, t, -1)
        return self.o_proj(merged), None


class _MiniDeepSeekMLAModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="deepseek_v2",
            num_hidden_layers=2,
            hidden_size=48,
            num_attention_heads=4,
            num_key_value_heads=4,
            q_lora_rank=24,
            kv_lora_rank=16,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=12,
            rope_theta=10_000.0,
            max_position_embeddings=4096,
            n_routed_experts=8,
            num_experts_per_tok=2,
            n_shared_experts=1,
            moe_intermediate_size=32,
        )
        self.embed = nn.Embedding(64, 48)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "self_attn": _MiniDeepSeekMLAAttn(48, 4, 24, 16, 16, 8, 12),
                "mlp": nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 48)),
            })
            for _ in range(2)
        ])
        self.model = SimpleNamespace(layers=self.layers)
        self.lm_head = nn.Linear(48, 64, bias=False)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor | None = None):
        h = self.embed(input_ids)
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], dtype=torch.long).unsqueeze(0)
        for layer in self.layers:
            a_out, _ = layer["self_attn"](h, position_ids=position_ids)
            h = h + a_out
            h = h + layer["mlp"](h)
        return SimpleNamespace(logits=self.lm_head(h))


def test_deepseek_mla_proxy_exact_zero_compression_parity_and_compressed_forward() -> None:
    """Verify native DeepSeek MLA proxy achieves <1e-5 zero-compression parity & compressed forward with frozen MoE."""
    torch.manual_seed(23)
    model = _MiniDeepSeekMLAModel().eval()
    prof = profile_from_hf_config(model.config)
    assert prof.head_dim == 24 and prof.rotary_dim == 8 and prof.nope_dim == 16
    assert prof.is_moe and prof.moe is not None and prof.moe.num_experts == 8

    ids = torch.randint(0, 64, (1, 32))
    pos = torch.arange(32, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        ref_logits = model(ids, position_ids=pos).logits.clone()

    # 1. Zero-compression exact parity (recent_window >= 32, no compression)
    rcfg_exact = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=16, sink_tokens=4, recent_window_tokens=64, enable_t2mlr_bridge=False)
    adapters = PhotonAdapterBundle(prof, bottleneck_dim=16, lora_rank=4)
    handle = attach_photon_r(model, profile=prof, adapters=adapters, retrofit_config=rcfg_exact, freeze_base=True)
    cache_exact = TorchRaggedKVCache(prof, adapters, retrofit_config=rcfg_exact)
    handle.bind_cache(cache_exact)
    for p in handle.proxies.values():
        p.force_photon = True
        assert p._is_deepseek_mla_attention()
    with torch.no_grad():
        out_exact = model(ids, position_ids=pos).logits
    max_err = float((out_exact - ref_logits).abs().max().item())
    assert max_err < 1e-5, f"Expected exact DeepSeek MLA zero-compression parity (<1e-5), got {max_err}"

    # 2. Compressed forward with k8v4 CPU raw backing + frozen base weights!
    rcfg_comp = RetrofitConfig(bypass_below_tokens=0, tier2_block_size=8, sink_tokens=4, recent_window_tokens=8, enable_t2mlr_bridge=False)
    cache_comp = TorchRaggedKVCache(prof, adapters, retrofit_config=rcfg_comp, budget=EngineBudget(raw_backing_format="k8v4"))
    handle.bind_cache(cache_comp)
    with torch.no_grad():
        out_comp = model(ids, position_ids=pos).logits
    assert torch.isfinite(out_comp).all() and cache_comp.raw_backing_summary()["format"] == "k8v4"
    detach_photon_r(handle)

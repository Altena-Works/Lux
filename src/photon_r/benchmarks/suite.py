"""End-to-end CPU/GPU-ready Benchmark Harness & MiniQwen3.5 Hybrid Reference Model."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from photon_r.retrofit.config import ModelProfile
from photon_r.torch_core.rope_ops import apply_rope_partial_torch, yarn_frequencies_torch


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class _MiniGatedDeltaNet(nn.Module):
    """Lightweight O(1)-state linear_attention stand-in matching Qwen3.5's 3:1 hybrid layers."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj_in = nn.Linear(hidden_size, hidden_size, bias=False)
        self.proj_gate = nn.Linear(hidden_size, hidden_size, bias=False)
        self.proj_out = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, **_kwargs) -> tuple[torch.Tensor, None]:
        g = torch.sigmoid(self.proj_gate(hidden_states))
        return self.proj_out(F.silu(self.proj_in(hidden_states)) * g), None


class _MiniQwen35FullAttention(nn.Module):
    """Exact structural miniature of Qwen3.5-4B Gated Full Attention (partial RoPE + QK-RMSNorm + output gate)."""

    def __init__(self, profile: ModelProfile) -> None:
        super().__init__()
        self.profile = profile
        h = profile.hidden_size
        h_q = profile.num_attention_heads
        h_kv = profile.num_key_value_heads
        d = profile.head_dim

        # Qwen3.5 emits 2 * H_q * D (query + sigmoid output gate)
        self.q_proj = nn.Linear(h, 2 * h_q * d, bias=False)
        self.k_proj = nn.Linear(h, h_kv * d, bias=False)
        self.v_proj = nn.Linear(h, h_kv * d, bias=False)
        self.o_proj = nn.Linear(h_q * d, h, bias=False)
        self.q_norm = _RMSNorm(d)
        self.k_norm = _RMSNorm(d)

        from photon_r.core.rope_dc import RoPESpec

        self.spec = RoPESpec(head_dim=d, rotary_dim=profile.rotary_dim, rope_theta=profile.rope_theta)
        self.register_buffer("omega", yarn_frequencies_torch(self.spec, dtype=torch.float32))
        self._full_k_cache: torch.Tensor | None = None
        self._full_v_cache: torch.Tensor | None = None
        self._full_pos_cache: torch.Tensor | None = None

    def reset_full_cache(self) -> None:
        self._full_k_cache = self._full_v_cache = self._full_pos_cache = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        use_full_cache: bool = False,
        **_kwargs,
    ) -> tuple[torch.Tensor, None]:
        bsz, seq_len, _ = hidden_states.shape
        h_q = self.profile.num_attention_heads
        h_kv = self.profile.num_key_value_heads
        d = self.profile.head_dim
        group = h_q // h_kv

        q_and_g = self.q_proj(hidden_states).view(bsz, seq_len, h_q, 2 * d)
        q, gate = torch.chunk(q_and_g, 2, dim=-1)
        k = self.k_proj(hidden_states).view(bsz, seq_len, h_kv, d)
        v = self.v_proj(hidden_states).view(bsz, seq_len, h_kv, d)

        q = self.q_norm(q).transpose(1, 2)  # (B, H_q, S, D)
        k = self.k_norm(k).transpose(1, 2)  # (B, H_kv, S, D)
        v = v.transpose(1, 2)

        if position_ids is not None:
            pos = position_ids.reshape(-1)[:seq_len].to(device=hidden_states.device, dtype=torch.long)
        else:
            start = 0 if (not use_full_cache or self._full_pos_cache is None) else int(self._full_pos_cache.numel())
            pos = torch.arange(start, start + seq_len, device=hidden_states.device, dtype=torch.long)

        if use_full_cache:
            if self._full_k_cache is None:
                self._full_k_cache, self._full_v_cache, self._full_pos_cache = k, v, pos
            else:
                self._full_k_cache = torch.cat([self._full_k_cache, k], dim=2)
                self._full_v_cache = torch.cat([self._full_v_cache, v], dim=2)
                self._full_pos_cache = torch.cat([self._full_pos_cache, pos], dim=0)
            k_all, v_all, pos_all = self._full_k_cache, self._full_v_cache, self._full_pos_cache
        else:
            k_all, v_all, pos_all = k, v, pos

        q_rot = apply_rope_partial_torch(q, pos.to(torch.float32), self.spec, omega=self.omega)
        k_rot = apply_rope_partial_torch(k_all, pos_all.to(torch.float32), self.spec, omega=self.omega)
        if group > 1:
            k_rot = k_rot.repeat_interleave(group, dim=1)
            v_all = v_all.repeat_interleave(group, dim=1)

        logits = torch.matmul(q_rot, k_rot.transpose(-1, -2)) / math.sqrt(float(d))
        mask = pos_all.view(1, 1, 1, -1) > pos.view(1, 1, -1, 1)
        logits = logits.masked_fill(mask, float("-inf"))
        out = torch.matmul(F.softmax(logits, dim=-1), v_all)
        merged = out.transpose(1, 2).contiguous().reshape(bsz, seq_len, h_q * d)
        merged = merged * torch.sigmoid(gate.reshape(bsz, seq_len, h_q * d))
        return self.o_proj(merged), None


class _MiniDecoderLayer(nn.Module):
    def __init__(self, profile: ModelProfile, is_full_attn: bool) -> None:
        super().__init__()
        self.is_full_attn = is_full_attn
        self.norm1 = _RMSNorm(profile.hidden_size)
        self.norm2 = _RMSNorm(profile.hidden_size)
        if is_full_attn:
            self.self_attn = _MiniQwen35FullAttention(profile)
        else:
            self.linear_attn = _MiniGatedDeltaNet(profile.hidden_size)
        self.mlp_up = nn.Linear(profile.hidden_size, profile.hidden_size * 2, bias=False)
        self.mlp_down = nn.Linear(profile.hidden_size * 2, profile.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        h = self.norm1(hidden_states)
        if self.is_full_attn:
            attn_out, _ = self.self_attn(h, position_ids=position_ids, **kwargs)
        else:
            attn_out, _ = self.linear_attn(h)
        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.mlp_down(F.silu(self.mlp_up(self.norm2(hidden_states))))
        return hidden_states


class MiniQwen35Model(nn.Module):
    """Exact architectural miniature of Qwen/Qwen3.5-4B (3:1 DeltaNet:FullAttn, partial_rotary=0.25) for CPU E2E tests."""

    def __init__(
        self,
        *,
        vocab_size: int = 512,
        hidden_size: int = 128,
        num_layers: int = 8,  # 6 DeltaNet + 2 Full Attention (L3, L7)
        num_q_heads: int = 8,
        num_kv_heads: int = 2,
        head_dim: int = 32,
        partial_rotary_factor: float = 0.25,  # rotary_dim=8, nope_dim=24
        seed: int = 42,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        layer_types = tuple("full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_layers))
        kv_sources = tuple(i for i, t in enumerate(layer_types) if t == "full_attention")
        self.profile = ModelProfile(
            name="MiniQwen3.5-Hybrid",
            num_hidden_layers=num_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_q_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            rotary_dim=int(round(head_dim * partial_rotary_factor)),
            rope_theta=1_000_000.0,
            max_position_embeddings=262_144,
            layer_types=layer_types,  # type: ignore[arg-type]
            kv_source_layers=kv_sources,
        )
        # Expose HF-compatible `config.text_config` and `model.language_model.layers`
        self.config = SimpleNamespace(
            _name_or_path="MiniQwen3.5-Hybrid",
            text_config=SimpleNamespace(
                model_type="qwen3_5_text",
                num_hidden_layers=num_layers,
                hidden_size=hidden_size,
                num_attention_heads=num_q_heads,
                num_key_value_heads=num_kv_heads,
                head_dim=head_dim,
                partial_rotary_factor=partial_rotary_factor,
                rope_theta=1_000_000.0,
                max_position_embeddings=262_144,
                full_attention_interval=4,
            ),
        )
        self.embed = nn.Embedding(vocab_size, hidden_size)
        layers = nn.ModuleList(
            [_MiniDecoderLayer(self.profile, is_full_attn=(layer_types[i] == "full_attention")) for i in range(num_layers)]
        )
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=layers))
        self.layers = layers  # register submodules cleanly on nn.Module
        self.norm = _RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def reset_full_caches(self) -> None:
        for layer in self.layers:
            if layer.is_full_attn:
                layer.self_attn.reset_full_cache()

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        use_full_cache: bool = False,
    ) -> SimpleNamespace:
        h = self.embed(input_ids)
        all_h: list[torch.Tensor] = [h] if output_hidden_states else []
        for layer in self.layers:
            h = layer(h, position_ids=position_ids, use_full_cache=use_full_cache)
            if output_hidden_states:
                all_h.append(h)
        h = self.norm(h)
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, hidden_states=tuple(all_h) if output_hidden_states else None)

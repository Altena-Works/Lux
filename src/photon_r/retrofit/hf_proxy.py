"""Non-destructive Hugging Face Attention Proxy for Dense, Hybrid (GDN/SWA/QSA), Looped, and MoE models.

Full PyTorch implementation supporting:
- 100% Frozen Base Weights: never mutates base model parameters (MoE routers, routed/shared
  experts, Gated Residual GR Read/Write, and N-gram PLE tables remain 100% untouched!).
- Reversible `attach_photon_r(model)` / `detach_photon_r(handle)`.
- Hybrid auto-detection: wraps ONLY global KV-producing layers (`full_attention`, `qsa_sparse`,
  `mla_sparse`), automatically skipping Gated DeltaNet (`linear_attention`) and SWA (`sliding_attention`).
- Looped Transformer Virtual-Layer Dispatch (e.g., `thinkingmachines/Inkling-2-Mini` `6 + 3x12 + 6`):
  one physical wrapped attention module maintains isolated logical KV Arenas, DC centroids,
  and adapters per `(physical_layer, loop_pass)` via `logical_layer_ids` + loop cursor!
- Projection auto-detection: supports BOTH separated `(q_proj, k_proj, v_proj)` AND fused `qkv_proj`
  (standard GQA or Qwen3.5/Qwen3.8 Gated Full Attention), plus `q_norm / k_norm / v_norm` & `qk_l2_clip`.
- Short-prompt zero-overhead bypass, Phase E read-only `probe_only` mode, and Phase B CUDAGraph decode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F

from photon_r.retrofit.config import EngineBudget, ModelProfile, RetrofitConfig, profile_from_hf_config
from photon_r.torch_core.adapter import PhotonAdapterBundle
from photon_r.torch_core.ragged_kv import (
    AttentionDiagnostics,
    TorchRaggedKVCache,
    ragged_attention_forward,
)
from photon_r.torch_core.rope_ops import apply_rope_partial_torch
from photon_r.torch_core.t2mlr_torch import TorchT2MLRBridge


@dataclass
class PhotonRetrofitHandle:
    """Reversible handle holding proxies, adapters, active KV cache, and original modules."""

    model: Any
    profile: ModelProfile
    retrofit_config: RetrofitConfig
    budget: EngineBudget
    wrapped_layer_ids: tuple[int, ...]
    adapters: PhotonAdapterBundle | None = None
    t2mlr_bridge: TorchT2MLRBridge | None = None
    proxies: dict[int, PhotonAttentionProxy] = field(default_factory=dict)
    logical_proxies: dict[int, PhotonAttentionProxy] = field(default_factory=dict)
    _originals: dict[int, tuple[Any, str, Any]] = field(default_factory=dict, repr=False)
    _hook_handles: list[Any] = field(default_factory=list, repr=False)
    active: bool = True

    def bind_cache(self, cache: TorchRaggedKVCache | None) -> None:
        """Bind (or clear) the active TorchRaggedKVCache across all wrapped proxies."""
        for proxy in self.proxies.values():
            proxy.active_cache = cache

    def set_probe_only(self, flag: bool) -> None:
        """Toggle Phase E read-only Question Semantic Probe mode across all wrapped proxies."""
        for proxy in self.proxies.values():
            proxy.probe_only = bool(flag)

    def reset_loop_cursors(self) -> None:
        """Reset looped-layer visit cursors cleanly across all wrapped physical proxies."""
        for proxy in self.proxies.values():
            proxy.reset_loop_cursor()

    def collect_diagnostics(self) -> dict[int, AttentionDiagnostics]:
        out: dict[int, AttentionDiagnostics] = {}
        for proxy in self.proxies.values():
            if proxy.last_diagnostics_by_layer:
                out.update(proxy.last_diagnostics_by_layer)
            elif proxy.last_diagnostics is not None:
                out[proxy.layer_id] = proxy.last_diagnostics
        return out

    def collect_last_queries(self) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for proxy in self.proxies.values():
            if proxy.last_query_pairs_by_layer:
                out.update(proxy.last_query_pairs_by_layer)
            elif proxy.last_query_pair is not None:
                out[proxy.layer_id] = proxy.last_query_pair
        return out


def _gqa_folded_attention(
    q_rot: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    bias: torch.Tensor,
    slot_idx_t: torch.Tensor | None,
    col_ids: torch.Tensor | None,
    group: int,
) -> torch.Tensor:
    """Zero-copy GQA-folded attention for static decode / speculative verify buffers."""
    bsz, _h_q, seq_len, d_h = q_rot.shape
    if seq_len > 1:
        assert col_ids is not None and slot_idx_t is not None
        future_mask = col_ids.view(1, 1, 1, -1) > slot_idx_t.view(1, 1, seq_len, 1)
        attn_bias = bias.expand(bsz, -1, seq_len, -1).masked_fill(future_mask, -1e9)
    else:
        attn_bias = bias

    if group > 1:
        h_kv = k_buf.shape[1]
        inv_sqrt_d = d_h**-0.5
        q_f = q_rot.reshape(bsz, h_kv, group * seq_len, d_h)
        scores = torch.matmul(q_f, k_buf.transpose(-1, -2)) * inv_sqrt_d
        b_f = attn_bias.reshape(bsz, h_kv, group * seq_len, -1)
        probs = torch.softmax(scores + b_f, dim=-1, dtype=torch.float32).to(q_rot.dtype)
        return torch.matmul(probs, v_buf).reshape(bsz, h_kv * group, seq_len, d_h)

    return F.scaled_dot_product_attention(
        q_rot,
        k_buf,
        v_buf,
        attn_mask=attn_bias,
        dropout_p=0.0,
        is_causal=False,
    )


def locate_decoder_layers(model: Any) -> Any:
    """Locate the decoder layer ModuleList across Qwen3 / Qwen3.5 / Qwen3.8 / Inkling / VLM wrappers."""
    candidates = [
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "layers"),
        ("transformer", "layers"),
        ("layers",),
    ]
    for path in candidates:
        cur = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and cur is not None:
            return cur
    raise AttributeError(
        f"Could not locate decoder layers on model type {type(model).__name__}. "
        "Expected one of: model.layers, model.language_model.layers, language_model.model.layers, layers"
    )


def _find_attn_attr(layer: Any) -> str:
    for attr in ("self_attn", "attn", "attention", "qsa_attn", "global_attn"):
        if hasattr(layer, attr):
            return attr
    raise AttributeError(f"Decoder layer {type(layer).__name__} has no recognized attention attribute.")


class PhotonAttentionProxy(nn.Module):
    """Reversible Attention Proxy supporting Dense, Hybrid, Looped (multi-pass), and MoE models."""

    def __init__(
        self,
        orig_attn: nn.Module,
        layer_id: int,
        profile: ModelProfile,
        retrofit_config: RetrofitConfig,
        budget: EngineBudget,
        *,
        logical_layer_ids: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self.orig_attn = orig_attn
        self.layer_id = int(layer_id)  # physical layer ID
        self.logical_layer_ids: tuple[int, ...] = (
            tuple(int(x) for x in logical_layer_ids) if logical_layer_ids else (int(layer_id),)
        )
        self.profile = profile
        self.retrofit_config = retrofit_config
        self.budget = budget

        self.active_cache: TorchRaggedKVCache | None = None
        self.force_photon: bool = False
        self.bypass_count: int = 0
        self.photon_count: int = 0
        self._loop_cursor: int = 0

        self.last_diagnostics: AttentionDiagnostics | None = None
        self.last_query_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        self.last_diagnostics_by_layer: dict[int, AttentionDiagnostics] = {}
        self.last_query_pairs_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        # Stage-1 calibration capture hooks (supports both single-layer and per-loop-pass capture!)
        self.capture_buffer: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None
        self.capture_buffers_by_layer: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] | None = None

        # Zero-shot Real-Time PHOTON View hooks (per logical layer for Looped models!)
        self.online_dc_tracker: Any = None
        self.adapter_layer: Any = None
        self.online_dc_trackers: dict[int, Any] = {}
        self.adapter_layers: dict[int, Any] = {}

        # Optional Lux v0.3 Phase B CUDAGraph static single-token decode state
        self.graph_decode_state: dict[int, dict[str, Any]] | dict[str, Any] | None = None
        # Optional Lux v0.4 Phase E read-only Question Semantic Probe mode
        self.probe_only: bool = False

    def reset_loop_cursor(self) -> None:
        self._loop_cursor = 0

    def _is_inkling_attention(self) -> bool:
        """Detect native Hugging Face `Inkling2LoopFullAttention` / `Inkling2LoopSlidingAttention`."""
        return (
            hasattr(self.orig_attn, "sink_proj")
            and hasattr(self.orig_attn, "o_proj")
            and hasattr(self.orig_attn.o_proj, "gate_proj")
            and hasattr(self.orig_attn, "q_proj")
            and hasattr(self.orig_attn.q_proj, "linear")
        )

    def _is_deepseek_mla_attention(self) -> bool:
        """Detect DeepSeek-V2 / V3 / V4.1 Multi-Head Latent Attention (MLA) modules."""
        return (
            hasattr(self.orig_attn, "kv_a_proj_with_mqa")
            and hasattr(self.orig_attn, "kv_b_proj")
            and hasattr(self.orig_attn, "o_proj")
        )

    def _resolve_active_layer_id(self, kwargs: dict[str, Any], *, advance: bool = True) -> int:
        """Resolve active logical layer ID for looped models (or scalar layer_id for standard models)."""
        if len(self.logical_layer_ids) == 1:
            return self.logical_layer_ids[0]
        explicit = kwargs.get("layer_idx", kwargs.get("logical_layer_idx", None))
        if explicit is not None and int(explicit) in self.logical_layer_ids:
            return int(explicit)
        # Native Inkling2Loop passes `cache_offset` (`0` for pass 0, `N + (p-1)*L_core - core_start` for pass p>=1)
        if "cache_offset" in kwargs and self.profile.loop_schedule is not None:
            offset = int(kwargs.get("cache_offset") or 0)
            sched = self.profile.loop_schedule
            if offset == 0:
                return self.logical_layer_ids[0]
            base_off = sched.physical_layers - sched.core_start
            core_len = max(1, sched.core_end - sched.core_start)
            pass_idx = 1 + max(0, (offset - base_off) // core_len)
            if 0 <= pass_idx < len(self.logical_layer_ids):
                return self.logical_layer_ids[pass_idx]
        idx = self._loop_cursor % len(self.logical_layer_ids)
        if advance:
            self._loop_cursor = (idx + 1) % len(self.logical_layer_ids)
        return self.logical_layer_ids[idx]

    def _has_qkv_projections(self) -> bool:
        if self._is_inkling_attention() or self._is_deepseek_mla_attention():
            return True
        has_o = hasattr(self.orig_attn, "o_proj") or hasattr(self.orig_attn, "out_proj")
        if not has_o:
            return False
        has_sep = all(hasattr(self.orig_attn, name) for name in ("q_proj", "k_proj", "v_proj"))
        has_fused = hasattr(self.orig_attn, "qkv_proj") or hasattr(self.orig_attn, "c_attn")
        return has_sep or has_fused

    def _run_o_proj(self, merged: torch.Tensor, hidden_states: torch.Tensor | None = None) -> torch.Tensor:
        proj = getattr(self.orig_attn, "o_proj", None) or getattr(self.orig_attn, "out_proj")
        if self._is_inkling_attention() and hidden_states is not None:
            return proj(merged, hidden_states)
        return proj(merged)

    def _extract_inkling_qkv(
        self,
        hidden_states: torch.Tensor,
        kwargs: dict[str, Any],
        *,
        mutate_conv_cache: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run native `Inkling2LoopFullAttention` Q/K/V projections (LogScaledL2Clip + Dynamic sconv + V-RMSNorm)."""
        bsz, seq_len, _ = hidden_states.shape
        pos_ids = kwargs.get("position_ids")
        if pos_ids is None:
            pos_ids = torch.arange(seq_len, device=hidden_states.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        elif pos_ids.ndim == 1:
            pos_ids = pos_ids.unsqueeze(0).expand(bsz, -1)
        key_hs = kwargs.get("key_hidden_states", hidden_states)
        val_hs = kwargs.get("value_hidden_states", hidden_states)
        if key_hs is None:
            key_hs = hidden_states
        if val_hs is None:
            val_hs = hidden_states
        cache = kwargs.get("cache", kwargs.get("past_key_values", None)) if mutate_conv_cache else None
        conv_mask = kwargs.get("conv_mask", None)
        cache_offset = int(kwargs.get("cache_offset", 0) or 0)
        q_states = self.orig_attn.q_proj(hidden_states, pos_ids)
        k_states = self.orig_attn.k_proj(
            key_hs, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset
        )
        v_states = self.orig_attn.v_proj(
            val_hs, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset
        )
        return q_states, k_states, v_states, None

    def _build_inkling_attn_extras(
        self,
        hidden_states: torch.Tensor,
        q_positions: torch.Tensor,
        kwargs: dict[str, Any],
    ) -> tuple[torch.Tensor | None, Any]:
        """Compute Inkling-2-Mini dynamic per-token sink logits and Relative Position Bias callable."""
        if not self._is_inkling_attention():
            attn_sink = getattr(self.orig_attn, "attn_sink", None)
            return (attn_sink if isinstance(attn_sink, torch.Tensor) else None), None
        sinks = self.orig_attn.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)  # (B, H_q, Q, 1)
        rel_mod = getattr(self.orig_attn, "relative_position_bias", None)
        if rel_mod is None:
            return sinks, None
        bsz = hidden_states.shape[0]
        pos_ids = kwargs.get("position_ids")
        if pos_ids is None:
            pos_ids = q_positions.unsqueeze(0).expand(bsz, -1)
        elif pos_ids.ndim == 1:
            pos_ids = pos_ids.unsqueeze(0).expand(bsz, -1)

        def _rel_bias_fn(qp: torch.Tensor, kp: torch.Tensor) -> torch.Tensor:
            rel_dist = (qp.view(-1, 1) - kp.view(1, -1)).to(dtype=torch.long)
            return rel_mod(hidden_states, rel_dist, pos_ids)

        return sinks, _rel_bias_fn

    def _infer_seq_len(self, args: tuple[Any, ...], kwargs: dict[str, Any], active_lid: int) -> int:
        past_len = 0
        if self.active_cache is not None and active_lid in self.active_cache.layer_states:
            past_len = self.active_cache.get_seq_length(active_lid)
        else:
            past = kwargs.get("past_key_value") or kwargs.get("past_key_values")
            if past is not None and hasattr(past, "get_seq_length"):
                try:
                    past_len = int(past.get_seq_length(active_lid))
                except TypeError:
                    past_len = int(past.get_seq_length())
        hs = kwargs.get("hidden_states", args[0] if args else None)
        cur_len = int(hs.shape[1]) if hs is not None and hasattr(hs, "shape") and len(hs.shape) >= 2 else 0
        return past_len + cur_len

    def _extract_deepseek_mla_qkv(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run frozen DeepSeek-V2 / V3 / V4.1 MLA projections with exact Partial-RoPE layout `[pe, nope]`.

        Returns `(q_pre, k_pre, v_pad, gate=None)` where:
          - `q_pre = cat([q_pe, q_nope], dim=-1)` of shape `(B, H_q, T, d_rope + d_nope)`
          - `k_pre = cat([k_pe_expanded, k_nope], dim=-1)` of shape `(B, H_q, T, d_rope + d_nope)`
          - `v_pad` has `v_states` in `[..., :v_head_dim]` zero-padded to `head_dim` so
            `ragged_attention_forward` runs bit-identically and slices `[..., :v_head_dim]` before `o_proj`.
        """
        bsz, seq_len, _ = hidden_states.shape
        attn = self.orig_attn
        h_q = self.profile.num_attention_heads
        d_rope = int(getattr(attn, "qk_rope_head_dim", self.profile.rotary_dim))
        d_nope = int(getattr(attn, "qk_nope_head_dim", self.profile.head_dim - d_rope))
        d_v = int(getattr(attn, "v_head_dim", d_nope))
        kv_rank = int(getattr(attn, "kv_lora_rank", attn.kv_a_proj_with_mqa.out_features - d_rope))

        # Query projection (low-rank q_a/q_b OR direct q_proj)
        if hasattr(attn, "q_a_proj") and attn.q_a_proj is not None:
            q_lat = attn.q_a_proj(hidden_states)
            if hasattr(attn, "q_a_layernorm") and attn.q_a_layernorm is not None:
                q_lat = attn.q_a_layernorm(q_lat)
            q_raw = attn.q_b_proj(q_lat)
        else:
            q_raw = attn.q_proj(hidden_states)
        q_raw = q_raw.view(bsz, seq_len, h_q, d_nope + d_rope).transpose(1, 2)
        q_nope, q_pe = torch.split(q_raw, [d_nope, d_rope], dim=-1)

        # Compressed KV + decoupled RoPE key
        comp_kv = attn.kv_a_proj_with_mqa(hidden_states)
        c_kv, k_pe = torch.split(comp_kv, [kv_rank, d_rope], dim=-1)
        if hasattr(attn, "kv_a_layernorm") and attn.kv_a_layernorm is not None:
            c_kv = attn.kv_a_layernorm(c_kv)
        kv_full = attn.kv_b_proj(c_kv).view(bsz, seq_len, h_q, d_nope + d_v).transpose(1, 2)
        k_nope, v_states = torch.split(kv_full, [d_nope, d_v], dim=-1)
        k_pe_exp = k_pe.view(bsz, 1, seq_len, d_rope).expand(-1, h_q, -1, -1)

        # Reorder to [pe, nope] matching Lux `apply_rope_partial_torch` (rotates first `rotary_dim` dims!)
        q_pre = torch.cat([q_pe, q_nope], dim=-1)
        k_pre = torch.cat([k_pe_exp, k_nope], dim=-1)
        head_dim = d_rope + d_nope
        if d_v < head_dim:
            v_pad = torch.nn.functional.pad(v_states, (0, head_dim - d_v))
        else:
            v_pad = v_states[..., :head_dim]
        return q_pre, k_pre, v_pad, None

    def _extract_pre_rope_qkv(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run frozen base Q/K/V projections (separated, fused qkv_proj, OR DeepSeek MLA) + QK/V-Norm."""
        if self._is_deepseek_mla_attention():
            return self._extract_deepseek_mla_qkv(hidden_states)
        bsz, seq_len, _ = hidden_states.shape
        h_q = self.profile.num_attention_heads
        h_kv = self.profile.num_key_value_heads
        d = self.profile.head_dim

        gate: torch.Tensor | None = None
        if all(hasattr(self.orig_attn, name) for name in ("q_proj", "k_proj", "v_proj")):
            q_raw = self.orig_attn.q_proj(hidden_states)
            if q_raw.shape[-1] == 2 * h_q * d:
                q_and_g = q_raw.view(bsz, seq_len, h_q, 2 * d)
                q_states, gate = torch.chunk(q_and_g, 2, dim=-1)
                gate = gate.reshape(bsz, seq_len, h_q * d)
            else:
                q_states = q_raw.view(bsz, seq_len, h_q, d)
            k_states = self.orig_attn.k_proj(hidden_states).view(bsz, seq_len, h_kv, d)
            v_states = self.orig_attn.v_proj(hidden_states).view(bsz, seq_len, h_kv, d)
        else:
            qkv_mod = getattr(self.orig_attn, "qkv_proj", None) or getattr(self.orig_attn, "c_attn")
            qkv = qkv_mod(hidden_states)
            q_dim = h_q * d
            kv_dim = h_kv * d
            if qkv.shape[-1] == 2 * q_dim + 2 * kv_dim:
                # Fused Gated QKV: (query+gate, key, value)
                q_raw, k_raw, v_raw = torch.split(qkv, [2 * q_dim, kv_dim, kv_dim], dim=-1)
                q_and_g = q_raw.view(bsz, seq_len, h_q, 2 * d)
                q_states, gate = torch.chunk(q_and_g, 2, dim=-1)
                gate = gate.reshape(bsz, seq_len, q_dim)
            elif qkv.shape[-1] == q_dim + 2 * kv_dim:
                q_raw, k_raw, v_raw = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
                q_states = q_raw.view(bsz, seq_len, h_q, d)
            else:
                raise ValueError(
                    f"Unsupported fused qkv_proj output dim {qkv.shape[-1]} "
                    f"(expected {q_dim + 2 * kv_dim} or {2 * q_dim + 2 * kv_dim})."
                )
            k_states = k_raw.view(bsz, seq_len, h_kv, d)
            v_states = v_raw.view(bsz, seq_len, h_kv, d)

        # Apply QK-RMSNorm BEFORE RoPE (Qwen3 / Qwen3.5 / Qwen3.8 / Inkling)
        if hasattr(self.orig_attn, "q_norm") and self.orig_attn.q_norm is not None:
            q_states = self.orig_attn.q_norm(q_states)
        if hasattr(self.orig_attn, "k_norm") and self.orig_attn.k_norm is not None:
            k_states = self.orig_attn.k_norm(k_states)

        # Optional Value RMSNorm (Inkling-2-Mini `use_value_norm_no_gamma` or explicit `v_norm`)
        if hasattr(self.orig_attn, "v_norm") and self.orig_attn.v_norm is not None:
            v_states = self.orig_attn.v_norm(v_states)
        elif self.profile.use_value_norm:
            v_f = v_states.float()
            v_states = (v_f * torch.rsqrt((v_f * v_f).mean(dim=-1, keepdim=True) + 1e-6)).to(v_states.dtype)

        # Optional QK L2 norm clipping (Inkling-2-Mini `qk_l2_clip_threshold`)
        if self.profile.qk_l2_clip is not None and self.profile.qk_l2_clip > 0.0:
            clip = float(self.profile.qk_l2_clip)
            q_n = torch.linalg.norm(q_states.float(), dim=-1, keepdim=True).clamp(min=1e-6)
            k_n = torch.linalg.norm(k_states.float(), dim=-1, keepdim=True).clamp(min=1e-6)
            q_states = (q_states.float() * torch.clamp(clip / q_n, max=1.0)).to(q_states.dtype)
            k_states = (k_states.float() * torch.clamp(clip / k_n, max=1.0)).to(k_states.dtype)

        return (
            q_states.transpose(1, 2),
            k_states.transpose(1, 2),
            v_states.transpose(1, 2),
            gate,
        )

    def _get_graph_state(self, active_lid: int) -> dict[str, Any] | None:
        if self.graph_decode_state is None:
            return None
        if "arena" in self.graph_decode_state:
            return self.graph_decode_state  # type: ignore[return-value]
        return self.graph_decode_state.get(active_lid)  # type: ignore[union-attr]

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        active_lid = self._resolve_active_layer_id(kwargs, advance=True)

        # Lux v0.3/v0.8 Zero-host-sync CUDAGraph static decode path (B>=1 single-step & K-token speculative verify!)
        gs = self._get_graph_state(active_lid)
        if gs is not None:
            hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            bsz, seq_len, _ = hs.shape
            arena = gs["arena"]
            spec = gs["spec"]
            omega = gs["omega"]
            group = gs["group"]
            if seq_len > 1 and "verify_slots_by_len" in gs and seq_len in gs["verify_slots_by_len"]:
                slot_idx_t, zero_bias_use = gs["verify_slots_by_len"][seq_len]
            elif seq_len > 1 and "verify_slot_idx_t" in gs:
                slot_idx_t = gs["verify_slot_idx_t"]
                zero_bias_use = gs["verify_zero_bias"]
            else:
                slot_idx_t = gs["slot_idx_t"]
                zero_bias_use = gs["zero_bias_1"]

            q_pre, k_pre, v_states, gate = self._extract_pre_rope_qkv(hs)
            pos_ids = kwargs.get("position_ids")
            if pos_ids.ndim == 3:
                q_positions = pos_ids[0, 0, :seq_len]
            elif pos_ids.ndim == 2:
                q_positions = pos_ids[0, :seq_len]
            else:
                q_positions = pos_ids.reshape(-1)[:seq_len]
            pos_f = q_positions.to(torch.float32)

            q_rot = apply_rope_partial_torch(q_pre.to(torch.float32), pos_f, spec, omega=omega).to(torch.bfloat16)
            k_rot = apply_rope_partial_torch(k_pre.to(torch.float32), pos_f, spec, omega=omega).to(torch.bfloat16)
            arena.write_decode_slot_static(slot_idx_t, k_rot, v_states.to(torch.bfloat16), q_positions, zero_bias_use)

            # Lux P3 Zero-Copy GQA-Folded Decode (FlashInfer/FlexDecoding-inspired: 0 repeat_interleave!)
            attn_out = _gqa_folded_attention(
                q_rot,
                arena.k,
                arena.v,
                arena.bias,
                slot_idx_t if seq_len > 1 else None,
                gs["col_ids"] if seq_len > 1 else None,
                group,
            ).to(hs.dtype)

            merged = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
            if gate is not None:
                merged = merged * torch.sigmoid(gate)
            return self._run_o_proj(merged), None

        total_len = self._infer_seq_len(args, kwargs, active_lid)
        hs = kwargs.get("hidden_states", args[0] if args else None)

        # Stage-1 Pre-RoPE calibration capture (per logical layer for Looped Transformers!)
        cap_buf = (
            self.capture_buffers_by_layer.get(active_lid)
            if self.capture_buffers_by_layer is not None
            else self.capture_buffer
        )
        if cap_buf is not None and isinstance(hs, torch.Tensor) and self._has_qkv_projections():
            with torch.no_grad():
                if self._is_inkling_attention():
                    qp, kp, vp, _ = self._extract_inkling_qkv(hs, kwargs, mutate_conv_cache=False)
                else:
                    qp, kp, vp, _ = self._extract_pre_rope_qkv(hs)
                cap_buf.append((qp.detach().cpu(), kp.detach().cpu(), vp.detach().cpu()))

        # Short-prompt zero-overhead bypass (or if no TorchRaggedKVCache is bound)
        if (not self.force_photon and total_len <= self.retrofit_config.bypass_below_tokens) or (
            self.active_cache is None
            or active_lid not in self.active_cache.layer_states
            or not isinstance(hs, torch.Tensor)
            or not self._has_qkv_projections()
        ):
            if total_len <= self.retrofit_config.bypass_below_tokens and not self.force_photon:
                self.bypass_count += 1
            else:
                self.photon_count += 1
            return self.orig_attn(*args, **kwargs)

        # Full PHOTON-R Ragged KV path (100% frozen base projections, isolated per logical layer!)
        self.photon_count += 1
        bsz, seq_len, _ = hs.shape
        is_inkling = self._is_inkling_attention()
        if is_inkling:
            q_pre, k_pre, v_states, gate = self._extract_inkling_qkv(
                hs, kwargs, mutate_conv_cache=(not self.probe_only)
            )
        else:
            q_pre, k_pre, v_states, gate = self._extract_pre_rope_qkv(hs)

        layer_state = self.active_cache.layer_states[active_lid]
        start_pos = layer_state.total_tokens
        cache_pos = kwargs.get("cache_position", None)
        pos_ids = kwargs.get("position_ids", None)
        if isinstance(pos_ids, torch.Tensor) and pos_ids.numel() >= seq_len:
            if pos_ids.ndim == 3:
                # 3D M-RoPE position_ids (3, B, S) from Qwen3.5 / Qwen3.8-FN
                q_positions = pos_ids[0, 0, :seq_len].to(device=hs.device, dtype=torch.long)
            else:
                q_positions = pos_ids.reshape(-1)[:seq_len].to(device=hs.device, dtype=torch.long)
        elif isinstance(cache_pos, torch.Tensor) and cache_pos.numel() >= seq_len:
            q_positions = cache_pos.reshape(-1)[:seq_len].to(device=hs.device, dtype=torch.long)
        else:
            q_positions = torch.arange(start_pos, start_pos + seq_len, device=hs.device, dtype=torch.long)

        attn_sink, rel_bias_fn = self._build_inkling_attn_extras(hs, q_positions, kwargs)

        if self.probe_only:
            attn_out, diag = ragged_attention_forward(
                q_pre,
                q_positions,
                layer_state,
                causal=False,
                attn_sink_logits=attn_sink,
                rel_pos_bias_fn=rel_bias_fn,
                ephemeral_kv=(k_pre, v_states, q_positions),
            )
            self.last_diagnostics = diag
            self.last_diagnostics_by_layer[active_lid] = diag
            q_win = min(16, seq_len)
            qp_pair = (q_pre[:, :, -q_win:, :].detach(), q_positions[-q_win:].detach())
            self.last_query_pair = qp_pair
            self.last_query_pairs_by_layer[active_lid] = qp_pair
            if self._is_deepseek_mla_attention():
                d_v = int(getattr(self.orig_attn, "v_head_dim", self.profile.head_dim - self.profile.rotary_dim))
                attn_out = attn_out[..., :d_v]
            merged = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
            if gate is not None:
                merged = merged * torch.sigmoid(gate)
            return self._run_o_proj(merged, hs), None

        # Per-logical-layer OnlineDCTracker update (critical for Looped models where each pass has its own centroid!)
        tracker = self.online_dc_trackers.get(active_lid, self.online_dc_tracker)
        ad_layer = self.adapter_layers.get(active_lid, self.adapter_layer)
        if tracker is not None and seq_len > 1:
            mk, mv = tracker.observe(k_pre, v_states)
            if ad_layer is not None:
                ad_layer.set_centroids(mk, mv)

        defer = self.active_cache.defer_demote
        layer_state.append_kv(k_pre, v_states, q_positions, defer_demote=True)

        attn_out, diag = ragged_attention_forward(
            q_pre,
            q_positions,
            layer_state,
            causal=True,
            attn_sink_logits=attn_sink,
            rel_pos_bias_fn=rel_bias_fn,
        )
        self.last_diagnostics = diag
        self.last_diagnostics_by_layer[active_lid] = diag
        qp_pair = (q_pre[:, :, -1:, :].detach(), q_positions[-1:].detach())
        self.last_query_pair = qp_pair
        self.last_query_pairs_by_layer[active_lid] = qp_pair

        if not defer:
            layer_state.finalize_demotions()

        if seq_len == 1 and diag.compressed_block_max_attn:
            layer_state.step_circuit_breaker(diag.compressed_block_max_attn, device=hs.device)

        if self._is_deepseek_mla_attention():
            d_v = int(getattr(self.orig_attn, "v_head_dim", self.profile.head_dim - self.profile.rotary_dim))
            attn_out = attn_out[..., :d_v]
        merged = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
        if gate is not None:
            merged = merged * torch.sigmoid(gate)
        proj_out = self._run_o_proj(merged, hs)
        return proj_out, None


def attach_photon_r(
    model: Any,
    *,
    profile: ModelProfile | None = None,
    adapters: PhotonAdapterBundle | None = None,
    retrofit_config: RetrofitConfig | None = None,
    budget: EngineBudget | None = None,
    freeze_base: bool = True,
) -> PhotonRetrofitHandle:
    """Non-destructively wrap ONLY global KV-producing physical layers (supports Dense, Hybrid, Looped & MoE).

    Never mutates MoE routers, routed/shared experts, Gated Residual gates, N-gram PLE tables,
    DeltaNet layers, or SWA layers. On Looped models (e.g., Inkling-2-Mini), each wrapped physical
    layer automatically dispatches across all its logical loop passes via `logical_layer_ids`.
    """
    prof = profile if profile is not None else profile_from_hf_config(model.config)
    rcfg = retrofit_config if retrofit_config is not None else RetrofitConfig()
    bcfg = budget if budget is not None else EngineBudget()

    if freeze_base and isinstance(model, nn.Module):
        for p in model.parameters():
            p.requires_grad_(False)

    layers = locate_decoder_layers(model)
    p2l_map = prof.physical_to_logical_kv_map()
    originals: dict[int, tuple[Any, str, Any]] = {}
    proxies: dict[int, PhotonAttentionProxy] = {}
    logical_proxies: dict[int, PhotonAttentionProxy] = {}
    wrapped_ids: list[int] = []

    for phys_lid, log_ids in p2l_map.items():
        layer = layers[phys_lid]
        attr = _find_attn_attr(layer)
        orig_attn = getattr(layer, attr)
        proxy = PhotonAttentionProxy(
            orig_attn=orig_attn,
            layer_id=phys_lid,
            profile=prof,
            retrofit_config=rcfg,
            budget=bcfg,
            logical_layer_ids=log_ids,
        )
        setattr(layer, attr, proxy)
        originals[phys_lid] = (layer, attr, orig_attn)
        proxies[phys_lid] = proxy
        for lid in log_ids:
            logical_proxies[lid] = proxy
        wrapped_ids.append(phys_lid)

    # Optional middle-layer T2MLR bridge hooked non-destructively (uses physical index when looped!)
    t2mlr: TorchT2MLRBridge | None = None
    hook_handles: list[Any] = []
    if rcfg.enable_t2mlr_bridge and isinstance(model, nn.Module):
        zones = prof.zone_partition()
        core_layers = zones["reasoning_core"]
        if len(core_layers) >= 1:
            l_start = core_layers[0]
            l_end = core_layers[-1]
            phys_start = (
                prof.loop_schedule.execution_order()[l_start]
                if prof.loop_schedule is not None and l_start < prof.logical_num_layers
                else l_start
            )
            if phys_start < len(layers):
                t2mlr = TorchT2MLRBridge(
                    hidden_size=prof.hidden_size,
                    num_streams=rcfg.t2mlr_streams,
                    h_min=rcfg.t2mlr_h_min,
                    h_max=rcfg.t2mlr_h_max,
                )

                def _pre_inject(_mod: nn.Module, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
                    if not inputs or not isinstance(inputs[0], torch.Tensor):
                        return inputs
                    assert t2mlr is not None
                    if t2mlr.state is None:
                        return inputs
                    return (t2mlr.inject(inputs[0]), *inputs[1:])

                hook_handles.append(layers[phys_start].register_forward_pre_hook(_pre_inject))
                t2mlr.l_start_id = l_start  # type: ignore[attr-defined]
                t2mlr.l_end_id = l_end  # type: ignore[attr-defined]

    return PhotonRetrofitHandle(
        model=model,
        profile=prof,
        retrofit_config=rcfg,
        budget=bcfg,
        wrapped_layer_ids=tuple(wrapped_ids),
        adapters=adapters,
        t2mlr_bridge=t2mlr,
        proxies=proxies,
        logical_proxies=logical_proxies,
        _originals=originals,
        _hook_handles=hook_handles,
        active=True,
    )


def detach_photon_r(handle: PhotonRetrofitHandle) -> None:
    """Restore every wrapped layer back to its exact original Attention module and remove hooks."""
    if not handle.active:
        return
    for lid, (layer, attr, orig_attn) in handle._originals.items():
        setattr(layer, attr, orig_attn)
    for h in handle._hook_handles:
        h.remove()
    handle._originals.clear()
    handle._hook_handles.clear()
    handle.proxies.clear()
    handle.logical_proxies.clear()
    handle.active = False

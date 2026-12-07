"""Non-destructive Hugging Face Attention Proxy for Qwen3.5-4B (hybrid) & Qwen3-4B (dense).

Full PyTorch implementation supporting:
- 100% Frozen Base Weights: never mutates base model parameters.
- Reversible `attach_photon_r(model)` / `detach_photon_r(handle)`.
- Hybrid auto-detection: wraps ONLY global `full_attention` layers (skips Qwen3.5's 24
  Gated DeltaNet `linear_attention` layers and any `sliding_attention` layers).
- Auto-detects BOTH standard GQA (`q_proj: H -> H_q * D`) AND Qwen3.5 Gated Full Attention
  (`q_proj: H -> 2 * H_q * D` producing `(query, gate)` with `attn_out * sigmoid(gate)`).
- Short-prompt zero-overhead bypass (`total_len <= bypass_below_tokens`).
- Optional middle-layer `TorchT2MLRBridge` hook at `[L_start, L_end]`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import torch
import torch.nn as nn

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
    _originals: dict[int, tuple[Any, str, Any]] = field(default_factory=dict, repr=False)
    _hook_handles: list[Any] = field(default_factory=list, repr=False)
    active: bool = True

    def bind_cache(self, cache: TorchRaggedKVCache | None) -> None:
        """Bind (or clear) the active TorchRaggedKVCache across all wrapped full_attention proxies."""
        for proxy in self.proxies.values():
            proxy.active_cache = cache

    def collect_diagnostics(self) -> dict[int, AttentionDiagnostics]:
        return {
            lid: p.last_diagnostics
            for lid, p in self.proxies.items()
            if p.last_diagnostics is not None
        }

    def collect_last_queries(self) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        return {
            lid: p.last_query_pair
            for lid, p in self.proxies.items()
            if p.last_query_pair is not None
        }


def locate_decoder_layers(model: Any) -> Any:
    """Locate the decoder layer ModuleList across Qwen3 / Qwen3.5 / VLM wrappers."""
    candidates = [
        ("model", "language_model", "layers"),  # Qwen3.5 VLM wrapper
        ("language_model", "model", "layers"),
        ("model", "layers"),  # Standard HF CausalLM (Qwen3, Llama, Gemma)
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
        "Expected one of: model.layers, model.language_model.layers, language_model.model.layers"
    )


def _find_attn_attr(layer: Any) -> str:
    for attr in ("self_attn", "attention", "attn"):
        if hasattr(layer, attr):
            return attr
    raise AttributeError(f"Decoder layer {type(layer).__name__} has no self_attn/attention attribute")


class PhotonAttentionProxy(nn.Module):
    """Non-destructive PyTorch wrapper around an existing HF full_attention module."""

    def __init__(
        self,
        orig_attn: Any,
        layer_id: int,
        profile: ModelProfile,
        retrofit_config: RetrofitConfig,
        budget: EngineBudget,
    ) -> None:
        super().__init__()
        # Store orig_attn without mutating its parameters; keep accessible for PyTorch traversal
        self.orig_attn = orig_attn
        self.layer_id = int(layer_id)
        self.profile = profile
        self.retrofit_config = retrofit_config
        self.budget = budget

        self.active_cache: TorchRaggedKVCache | None = None
        self.force_photon: bool = False
        self.bypass_count: int = 0
        self.photon_count: int = 0
        self.last_diagnostics: AttentionDiagnostics | None = None
        self.last_query_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        # Optional Stage-1 calibration capture hook (stores detached CPU samples of Pre-RoPE Q, K, V)
        self.capture_buffer: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None
        # Optional zero-shot Real-Time PHOTON View hooks (causal Welford DC tracker + target adapter layer)
        self.online_dc_tracker: Any = None
        self.adapter_layer: Any = None
        # Optional Lux v0.3 Phase B CUDAGraph static single-token decode state (zero CPU sync!)
        self.graph_decode_state: dict[str, Any] | None = None

    def _has_qkv_projections(self) -> bool:
        return all(
            hasattr(self.orig_attn, name) for name in ("q_proj", "k_proj", "v_proj", "o_proj")
        )

    def _infer_seq_len(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> int:
        past_len = 0
        if self.active_cache is not None:
            past_len = self.active_cache.get_seq_length(self.layer_id)
        else:
            past = kwargs.get("past_key_value") or kwargs.get("past_key_values")
            if past is not None and hasattr(past, "get_seq_length"):
                try:
                    past_len = int(past.get_seq_length(self.layer_id))
                except TypeError:
                    past_len = int(past.get_seq_length())
        hs = kwargs.get("hidden_states", args[0] if args else None)
        cur_len = int(hs.shape[1]) if hs is not None and hasattr(hs, "shape") and len(hs.shape) >= 2 else 0
        return past_len + cur_len

    def _extract_pre_rope_qkv(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run frozen base q/k/v projections (+ q_norm/k_norm + Qwen3.5 output gate if present)."""
        bsz, seq_len, _ = hidden_states.shape
        h_q = self.profile.num_attention_heads
        h_kv = self.profile.num_key_value_heads
        d = self.profile.head_dim

        q_raw = self.orig_attn.q_proj(hidden_states)
        gate: torch.Tensor | None = None
        if q_raw.shape[-1] == 2 * h_q * d:
            # Qwen3.5 Gated Full Attention: q_proj emits interleaved (query, gate) per head
            q_and_g = q_raw.view(bsz, seq_len, h_q, 2 * d)
            q_states, gate = torch.chunk(q_and_g, 2, dim=-1)
            gate = gate.reshape(bsz, seq_len, h_q * d)
        else:
            q_states = q_raw.view(bsz, seq_len, h_q, d)

        k_states = self.orig_attn.k_proj(hidden_states).view(bsz, seq_len, h_kv, d)
        v_states = self.orig_attn.v_proj(hidden_states).view(bsz, seq_len, h_kv, d)

        # Apply Qwen3 / Qwen3.5 QK-RMSNorm BEFORE RoPE (matches HF Qwen3/Qwen3.5 exact order!)
        if hasattr(self.orig_attn, "q_norm") and self.orig_attn.q_norm is not None:
            q_states = self.orig_attn.q_norm(q_states)
        if hasattr(self.orig_attn, "k_norm") and self.orig_attn.k_norm is not None:
            k_states = self.orig_attn.k_norm(k_states)

        # Transpose to (B, H, S, D)
        return (
            q_states.transpose(1, 2),
            k_states.transpose(1, 2),
            v_states.transpose(1, 2),
            gate,
        )

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        # Lux v0.3 Phase B: Zero-host-sync CUDAGraph static single-token decode path
        if self.graph_decode_state is not None:
            hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            bsz, seq_len, _ = hs.shape
            gs = self.graph_decode_state
            arena = gs["arena"]
            slot_idx_t = gs["slot_idx_t"]
            zero_bias_1 = gs["zero_bias_1"]
            spec = gs["spec"]
            omega = gs["omega"]
            group = gs["group"]

            q_pre, k_pre, v_states, gate = self._extract_pre_rope_qkv(hs)
            pos_ids = kwargs.get("position_ids")
            q_positions = pos_ids.reshape(-1)
            pos_f = q_positions.to(torch.float32)

            q_rot = apply_rope_partial_torch(q_pre.to(torch.float32), pos_f, spec, omega=omega).to(torch.bfloat16)
            k_rot = apply_rope_partial_torch(k_pre.to(torch.float32), pos_f, spec, omega=omega).to(torch.bfloat16)
            arena.write_decode_slot_static(slot_idx_t, k_rot, v_states.to(torch.bfloat16), q_positions, zero_bias_1)

            attn_out = torch.nn.functional.scaled_dot_product_attention(
                q_rot,
                arena.k,
                arena.v,
                attn_mask=arena.bias,
                dropout_p=0.0,
                is_causal=False,
                enable_gqa=(group > 1),
            ).to(hs.dtype)

            merged = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
            if gate is not None:
                merged = merged * torch.sigmoid(gate)
            return self.orig_attn.o_proj(merged), None

        total_len = self._infer_seq_len(args, kwargs)
        hs = kwargs.get("hidden_states", args[0] if args else None)

        # Stage-1 Pre-RoPE calibration capture (non-intrusive)
        if self.capture_buffer is not None and isinstance(hs, torch.Tensor) and self._has_qkv_projections():
            with torch.no_grad():
                qp, kp, vp, _ = self._extract_pre_rope_qkv(hs)
                self.capture_buffer.append((qp.detach().cpu(), kp.detach().cpu(), vp.detach().cpu()))

        # Short-prompt zero-overhead bypass (or if no TorchRaggedKVCache is bound)
        if (not self.force_photon and total_len <= self.retrofit_config.bypass_below_tokens) or (
            self.active_cache is None or not isinstance(hs, torch.Tensor) or not self._has_qkv_projections()
        ):
            if total_len <= self.retrofit_config.bypass_below_tokens and not self.force_photon:
                self.bypass_count += 1
            else:
                self.photon_count += 1
            return self.orig_attn(*args, **kwargs)

        # Full PHOTON-R Ragged KV path (100% frozen base projections)
        self.photon_count += 1
        bsz, seq_len, _ = hs.shape
        q_pre, k_pre, v_states, gate = self._extract_pre_rope_qkv(hs)

        layer_state = self.active_cache.layer_states[self.layer_id]
        start_pos = layer_state.total_tokens
        cache_pos = kwargs.get("cache_position", None)
        pos_ids = kwargs.get("position_ids", None)
        if isinstance(cache_pos, torch.Tensor) and cache_pos.numel() >= seq_len:
            q_positions = cache_pos.reshape(-1)[:seq_len].to(device=hs.device, dtype=torch.long)
        elif isinstance(pos_ids, torch.Tensor) and pos_ids.numel() >= seq_len:
            q_positions = pos_ids.reshape(-1)[:seq_len].to(device=hs.device, dtype=torch.long)
        else:
            q_positions = torch.arange(start_pos, start_pos + seq_len, device=hs.device, dtype=torch.long)

        # Append Pre-RoPE K, V into 2D Ragged Page Table (always defer demotion until AFTER
        # current query tokens attend, and after speculative rollback if active!)
        if self.online_dc_tracker is not None and seq_len > 1:
            mk, mv = self.online_dc_tracker.observe(k_pre, v_states)
            if self.adapter_layer is not None:
                self.adapter_layer.set_centroids(mk, mv)
        defer = self.active_cache.defer_demote
        # Always defer demotion until AFTER current chunk/token attends so intra-chunk causal attention
        # sees 100% exact Raw KV (critical for Semigroup G=16/32 parents!) with zero extra peak VRAM.
        layer_state.append_kv(k_pre, v_states, q_positions, defer_demote=True)

        attn_sink = getattr(self.orig_attn, "attn_sink", None)
        attn_out, diag = ragged_attention_forward(
            q_pre,
            q_positions,
            layer_state,
            causal=True,
            attn_sink_logits=attn_sink if isinstance(attn_sink, torch.Tensor) else None,
        )
        self.last_diagnostics = diag
        self.last_query_pair = (q_pre[:, :, -1:, :].detach(), q_positions[-1:].detach())

        if not defer:
            layer_state.finalize_demotions()

        # Circuit Breaker check during single-token decode
        if seq_len == 1 and diag.compressed_block_max_attn:
            layer_state.step_circuit_breaker(diag.compressed_block_max_attn, device=hs.device)

        # Reshape (B, H_q, S, D) -> (B, S, H_q * D), apply Qwen3.5 sigmoid gate if present, then o_proj
        merged = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, -1)
        if gate is not None:
            merged = merged * torch.sigmoid(gate)
        proj_out = self.orig_attn.o_proj(merged)

        # Match HF Attention return signature: (attn_output, attn_weights)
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
    """Non-destructively wrap ONLY global `full_attention` layers of a frozen HF model."""
    prof = profile if profile is not None else profile_from_hf_config(model.config)
    rcfg = retrofit_config if retrofit_config is not None else RetrofitConfig()
    bcfg = budget if budget is not None else EngineBudget()

    if freeze_base and isinstance(model, nn.Module):
        for p in model.parameters():
            p.requires_grad_(False)

    layers = locate_decoder_layers(model)
    originals: dict[int, tuple[Any, str, Any]] = {}
    proxies: dict[int, PhotonAttentionProxy] = {}
    wrapped_ids: list[int] = []

    for lid in prof.kv_source_layers:
        layer = layers[lid]
        attr = _find_attn_attr(layer)
        orig_attn = getattr(layer, attr)
        proxy = PhotonAttentionProxy(
            orig_attn=orig_attn,
            layer_id=lid,
            profile=prof,
            retrofit_config=rcfg,
            budget=bcfg,
        )
        setattr(layer, attr, proxy)
        originals[lid] = (layer, attr, orig_attn)
        proxies[lid] = proxy
        wrapped_ids.append(lid)

    # Optional middle-layer T2MLR bridge hooked non-destructively via PyTorch forward hooks
    t2mlr: TorchT2MLRBridge | None = None
    hook_handles: list[Any] = []
    if rcfg.enable_t2mlr_bridge and isinstance(model, nn.Module):
        zones = prof.zone_partition()
        core_layers = zones["reasoning_core"]
        if len(core_layers) >= 1:
            l_start = core_layers[0]
            l_end = core_layers[-1]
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

            hook_handles.append(layers[l_start].register_forward_pre_hook(_pre_inject))
            # Store l_end reference for chunk-boundary updates by PhotonREngine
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
    handle.active = False

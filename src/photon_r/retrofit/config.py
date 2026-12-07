"""Model profiles, hybrid layer introspection, and PHOTON-R runtime configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

LayerKind = Literal["full_attention", "linear_attention", "sliding_attention", "mla_sparse"]


@dataclass(frozen=True)
class ModelProfile:
    """Architectural geometry needed by PHOTON-R math & retrofit modules."""

    name: str
    num_hidden_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    max_position_embeddings: int
    layer_types: tuple[LayerKind, ...]
    kv_source_layers: tuple[int, ...]
    has_attn_sink: bool = False
    sliding_window: int = 128
    # YaRN parameters (None if standard RoPE without YaRN scaling)
    yarn_factor: float | None = None
    yarn_original_max_pos: int | None = None
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    # DeepSeek-V4.1 style native compression / sparse indexer metadata
    compress_rope_theta: float | None = None
    native_compress_ratios: tuple[int, ...] | None = None
    sparse_index_topk: int | None = None
    sparse_block_size: int = 8
    hc_mult: int = 1

    @property
    def nope_dim(self) -> int:
        return self.head_dim - self.rotary_dim

    @property
    def gqa_group_size(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def full_attention_layers(self) -> tuple[int, ...]:
        return tuple(
            i for i, kind in enumerate(self.layer_types) if kind in ("full_attention", "mla_sparse")
        )

    def zone_partition(self) -> dict[str, tuple[int, ...]]:
        """Split KV-producing global attention layers into Early / Reasoning Core / Retrieval zones."""
        targets = self.kv_source_layers
        n = len(targets)
        if n <= 4:
            # e.g., DeepSeek-V4.1 (4 global KV planes: L2, L8, L14, L20)
            return {
                "early": targets[:1],
                "reasoning_core": targets[1:3],
                "retrieval": targets[3:],
            }
        e_end = max(1, n // 4)
        c_end = max(e_end + 1, (n * 55) // 100)
        return {
            "early": targets[:e_end],
            "reasoning_core": targets[e_end:c_end],
            "retrieval": targets[c_end:],
        }


@dataclass(frozen=True)
class RetrofitConfig:
    """Configuration for non-destructive PHOTON-R attachment."""

    bypass_below_tokens: int = 2048
    # Block sizes aligned to true effective compression ratios:
    # Tier 1: 1-slot (C=4 -> 1/4)
    # Tier 2: Dual-slot (C=32 -> 2/32 = 1/16) or 1-slot (C=16 -> 1/16)
    # Tier 3: Dual-slot (C=128 -> 2/128 = 1/64)
    tier1_block_size: int = 4
    tier2_block_size: int = 32
    tier3_block_size: int = 128
    tier2_dual_slot: bool = True
    tier3_dual_slot: bool = True
    sink_tokens: int = 4
    recent_window_tokens: int = 128
    enable_t2mlr_bridge: bool = True
    t2mlr_streams: int = 4
    t2mlr_h_min: float = 8.0
    t2mlr_h_max: float = 4096.0
    t2mlr_chunk_update: int = 16
    enable_phrase_speculative: bool = False
    phrase_tree_max_nodes: int = 16


@dataclass(frozen=True)
class EngineBudget:
    """Hardware-bounded runtime budget (measured in Tier-0 equivalent KV slots / HBM bytes)."""

    max_kv_vram_bytes: int = int(2.5 * (1024**3))
    tier_costs: tuple[float, float, float, float] = (1.0, 0.25, 1.0 / 16.0, 1.0 / 64.0)
    tier_utilities: tuple[float, float, float, float] = (1.0, 0.85, 0.50, 0.20)
    hysteresis_ttl_steps: int = 16
    hysteresis_margin: float = 0.15
    breaker_attention_threshold: float = 0.45
    breaker_consecutive_steps: int = 3
    engram_window_sizes: tuple[int, ...] = (8, 16)
    engram_winnow_stride: int = 4


def qwen35_4b_profile(rope_theta: float = 10_000_000.0) -> ModelProfile:
    """Latest Qwen 4B hybrid architecture: Qwen/Qwen3.5-4B.

    32 layers (3:1 Gated DeltaNet linear_attention : full_attention -> 8 full_attention layers),
    16 Q heads, 4 KV heads, head_dim=256, partial_rotary_factor=0.25 (d_rope=64, d_nope=192),
    native 256K context.
    """
    layer_types: tuple[LayerKind, ...] = tuple(
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(32)
    )
    kv_sources = tuple(i for i, t in enumerate(layer_types) if t == "full_attention")
    return ModelProfile(
        name="Qwen/Qwen3.5-4B",
        num_hidden_layers=32,
        hidden_size=2560,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        rotary_dim=64,  # partial_rotary_factor = 0.25 * 256
        rope_theta=rope_theta,
        max_position_embeddings=262_144,
        layer_types=layer_types,
        kv_source_layers=kv_sources,
        has_attn_sink=False,
        sliding_window=128,
    )


def qwen3_4b_profile(rope_theta: float = 1_000_000.0) -> ModelProfile:
    """Standard dense GQA baseline: Qwen/Qwen3-4B (or Qwen3-4B-Instruct-2507)."""
    layer_types: tuple[LayerKind, ...] = tuple("full_attention" for _ in range(36))
    return ModelProfile(
        name="Qwen/Qwen3-4B",
        num_hidden_layers=36,
        hidden_size=2560,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        rotary_dim=128,
        rope_theta=rope_theta,
        max_position_embeddings=262_144,
        layer_types=layer_types,
        kv_source_layers=tuple(range(36)),
        has_attn_sink=False,
        sliding_window=128,
    )


def deepseek_v41_profile() -> ModelProfile:
    """Local Track 2 target: DeepSeek-V4.1-Flash-1017-abliterated (Mix-256G, ds4.txt)."""
    layer_types: tuple[LayerKind, ...] = tuple(
        "sliding_attention" if i < 2 else "mla_sparse" for i in range(40)
    )
    ratios = (0, 0) + (2,) * 18 + (1,) * 20
    return ModelProfile(
        name="DeepSeek-V4.1-Flash-1017",
        num_hidden_layers=40,
        hidden_size=5120,
        num_attention_heads=64,
        num_key_value_heads=1,  # shared 512-dim MLA latent + 64-dim RoPE key
        head_dim=576,  # 512 (nope latent) + 64 (qk_rope_head_dim)
        rotary_dim=64,
        rope_theta=10_000.0,
        max_position_embeddings=1_048_576,
        layer_types=layer_types,
        kv_source_layers=(2, 8, 14, 20),
        has_attn_sink=True,
        sliding_window=128,
        yarn_factor=16.0,
        yarn_original_max_pos=65_536,
        yarn_beta_fast=32.0,
        yarn_beta_slow=1.0,
        compress_rope_theta=160_000.0,
        native_compress_ratios=ratios,
        sparse_index_topk=512,
        sparse_block_size=8,
        hc_mult=4,
    )


def profile_from_hf_config(hf_config: Any) -> ModelProfile:
    """Auto-introspect a Hugging Face PretrainedConfig (supports text_config wrappers like Qwen3.5)."""
    cfg = getattr(hf_config, "text_config", hf_config)
    n_layers = int(cfg.num_hidden_layers)
    hidden = int(cfg.hidden_size)
    n_q = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_q))
    head_dim = int(getattr(cfg, "head_dim", hidden // n_q))
    # Support both top-level and rope_parameters["partial_rotary_factor"] / ["rope_theta"] (Qwen3.5)
    rope_params = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
    partial = float(
        (rope_params.get("partial_rotary_factor") if isinstance(rope_params, dict) else None)
        or getattr(cfg, "partial_rotary_factor", 1.0)
    )
    rotary_dim = int(round(head_dim * partial))
    rope_theta = float(
        getattr(cfg, "rope_theta", None)
        or (rope_params.get("rope_theta") if isinstance(rope_params, dict) else None)
        or 10_000_000.0
    )
    max_pos = int(getattr(cfg, "max_position_embeddings", 32_768))

    raw_types: Sequence[str] | None = getattr(cfg, "layer_types", None)
    if raw_types is not None and len(raw_types) == n_layers:
        layer_types = tuple(
            t if t in ("full_attention", "linear_attention", "sliding_attention") else "full_attention"
            for t in raw_types
        )
    else:
        interval = getattr(cfg, "full_attention_interval", None)
        if interval is not None and int(interval) > 1:
            iv = int(interval)
            layer_types = tuple(
                "full_attention" if (i + 1) % iv == 0 else "linear_attention" for i in range(n_layers)
            )
        else:
            layer_types = tuple("full_attention" for _ in range(n_layers))

    kv_sources = tuple(i for i, t in enumerate(layer_types) if t == "full_attention")
    name = str(getattr(hf_config, "_name_or_path", getattr(cfg, "model_type", "unknown")))
    return ModelProfile(
        name=name,
        num_hidden_layers=n_layers,
        hidden_size=hidden,
        num_attention_heads=n_q,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        rope_theta=rope_theta,
        max_position_embeddings=max_pos,
        layer_types=layer_types,  # type: ignore[arg-type]
        kv_source_layers=kv_sources,
        sliding_window=int(getattr(cfg, "sliding_window", 128) or 128),
    )

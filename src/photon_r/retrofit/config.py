"""Model profiles, hybrid/looped/MoE layer introspection, and PHOTON-R runtime configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

LayerKind = Literal["full_attention", "linear_attention", "sliding_attention", "mla_sparse", "qsa_sparse"]


@dataclass(frozen=True)
class LoopedLayerSchedule:
    """Looped Transformer virtual-depth schedule (e.g. Inkling-2-Mini: 6 + 3x12 + 6 = 48 logical passes).

    Physical layers in `[0, core_start)` run once (prelude), layers in `[core_start, core_end)`
    execute `num_passes` sequential loop iterations sharing physical weights while maintaining
    independent logical KV planes per `(physical_layer, pass_idx)`, and `[core_end, physical_layers)`
    run once (coda).
    """

    physical_layers: int
    core_start: int
    core_end: int  # exclusive
    num_passes: int = 1
    gate_rank: int = 0
    is_varloop: bool = False

    @property
    def core_length(self) -> int:
        return max(0, self.core_end - self.core_start)

    @property
    def logical_layer_count(self) -> int:
        if self.num_passes <= 1 or self.core_length <= 0:
            return self.physical_layers
        prelude = self.core_start
        coda = max(0, self.physical_layers - self.core_end)
        return prelude + self.num_passes * self.core_length + coda

    def execution_order(self) -> tuple[int, ...]:
        """Return sequence of physical layer IDs visited across one forward pass (length = logical_layer_count)."""
        if self.num_passes <= 1 or self.core_length <= 0:
            return tuple(range(self.physical_layers))
        order: list[int] = list(range(0, self.core_start))
        for _ in range(self.num_passes):
            order.extend(range(self.core_start, self.core_end))
        order.extend(range(self.core_end, self.physical_layers))
        return tuple(order)

    def unroll_layer_types(self, physical_layer_types: Sequence[LayerKind]) -> tuple[LayerKind, ...]:
        """Expand physical layer kinds into logical execution-order layer kinds."""
        return tuple(physical_layer_types[p] for p in self.execution_order())

    def physical_to_logical_map(self) -> dict[int, tuple[int, ...]]:
        """Map each physical layer ID -> tuple of logical KV/execution layer IDs visited per pass."""
        mapping: dict[int, list[int]] = {p: [] for p in range(self.physical_layers)}
        for log_id, phys_id in enumerate(self.execution_order()):
            mapping[phys_id].append(log_id)
        return {p: tuple(v) for p, v in mapping.items()}


@dataclass(frozen=True)
class MoEProfile:
    """Sparse Mixture-of-Experts architectural metadata (e.g. Inkling-2-Mini 128E/8A, Qwen3.8-FN 512E/10A)."""

    num_experts: int
    num_experts_per_tok: int
    num_shared_experts: int = 0
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    route_scale: float = 1.0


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
    # DeepSeek-V4.1 / Qwen3.8-FN native compression / sparse indexer metadata
    compress_rope_theta: float | None = None
    native_compress_ratios: tuple[int, ...] | None = None
    sparse_index_topk: int | None = None
    sparse_block_size: int = 8
    hc_mult: int = 1
    # Looped Transformer & MoE extensions (Lux v0.4: Inkling-2-Mini, Qwen3.8-FN, Qwen3-MoE, etc.)
    loop_schedule: LoopedLayerSchedule | None = None
    moe: MoEProfile | None = None
    use_value_norm: bool = False
    qk_l2_clip: float | None = None
    log_scaling_alpha: float | None = None
    log_scaling_n_floor: int | None = None

    @property
    def nope_dim(self) -> int:
        return self.head_dim - self.rotary_dim

    @property
    def gqa_group_size(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def is_looped(self) -> bool:
        return self.loop_schedule is not None and self.loop_schedule.num_passes > 1

    @property
    def is_moe(self) -> bool:
        return self.moe is not None and self.moe.num_experts > 1

    @property
    def logical_num_layers(self) -> int:
        if self.loop_schedule is not None:
            return self.loop_schedule.logical_layer_count
        return self.num_hidden_layers

    @property
    def physical_kv_source_layers(self) -> tuple[int, ...]:
        """Physical decoder layer indices that must be wrapped by PhotonAttentionProxy."""
        if self.loop_schedule is None:
            return self.kv_source_layers
        order = self.loop_schedule.execution_order()
        kv_set = set(self.kv_source_layers)
        seen: list[int] = []
        for log_id, phys_id in enumerate(order):
            if log_id in kv_set and phys_id not in seen:
                seen.append(phys_id)
        return tuple(seen)

    def physical_to_logical_kv_map(self) -> dict[int, tuple[int, ...]]:
        """Map each wrapped physical layer ID -> its ordered logical KV layer IDs."""
        kv_set = set(self.kv_source_layers)
        if self.loop_schedule is None:
            return {lid: (lid,) for lid in self.kv_source_layers}
        p2l = self.loop_schedule.physical_to_logical_map()
        out: dict[int, tuple[int, ...]] = {}
        for phys_id, log_ids in p2l.items():
            matched = tuple(lid for lid in log_ids if lid in kv_set)
            if matched:
                out[phys_id] = matched
        return out

    @property
    def full_attention_layers(self) -> tuple[int, ...]:
        return tuple(
            i for i, kind in enumerate(self.layer_types) if kind in ("full_attention", "mla_sparse", "qsa_sparse")
        )

    def zone_partition(self) -> dict[str, tuple[int, ...]]:
        """Split KV-producing global attention layers into Early / Reasoning Core / Retrieval zones."""
        targets = self.kv_source_layers
        n = len(targets)
        if n <= 4:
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
    raw_backing_format: str = "bf16"  # "bf16" | "k8v4" | "k8" | "k4" | "none"
    raw_backing_min_depth: float = 0.0  # Lux v0.8: e.g. 0.50 -> selective-layer backing (2x less CPU RAM)
    semigroup_schedule: str = "none"  # "none" | "a" | "b" | "c3"
    enable_async_kv_prefetch: bool = False


def qwen35_4b_profile(rope_theta: float = 10_000_000.0) -> ModelProfile:
    """Latest Qwen 4B hybrid architecture: Qwen/Qwen3.5-4B."""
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
        rotary_dim=64,
        rope_theta=rope_theta,
        max_position_embeddings=262_144,
        layer_types=layer_types,
        kv_source_layers=kv_sources,
        has_attn_sink=False,
        sliding_window=128,
    )


def qwen3_4b_profile(rope_theta: float = 1_000_000.0) -> ModelProfile:
    """Standard dense GQA baseline: Qwen/Qwen3-4B."""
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


def inkling_2_mini_profile(rope_theta: float = 1_000_000.0) -> ModelProfile:
    """Thinking Machines Lab Inkling-2-Mini: Looped Hybrid SWA/Global Sparse MoE (6 + 3x12 + 6 = 48 logical layers).

    Verified directly against `thinkingmachines/Inkling-2-Mini/config.json`:
      - 24 physical layers -> 48 logical layer visits (`loop_config`: core_start=6, core_end=18, num_passes=3)
      - 20 physical SWA layers (`local_layer_ids`, window=1024) + 4 physical Global Full-Attn layers `[5, 11, 17, 23]`
      - Unrolls to 8 independent logical Global KV planes: `(5, 11, 17, 23, 29, 35, 41, 47)`!
      - 128 routed experts (top-8 active), 1M context (`model_max_length=1_048_576`).
    """
    local_ids = {0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22}
    phys_types: tuple[LayerKind, ...] = tuple(
        "sliding_attention" if i in local_ids else "full_attention" for i in range(24)
    )
    sched = LoopedLayerSchedule(
        physical_layers=24, core_start=6, core_end=18, num_passes=3, gate_rank=64, is_varloop=False
    )
    logical_types = sched.unroll_layer_types(phys_types)
    kv_sources = tuple(i for i, t in enumerate(logical_types) if t == "full_attention")
    return ModelProfile(
        name="thinkingmachines/Inkling-2-Mini",
        num_hidden_layers=24,
        hidden_size=2304,
        num_attention_heads=24,
        num_key_value_heads=8,
        head_dim=128,
        rotary_dim=0,
        rope_theta=rope_theta,
        max_position_embeddings=1_048_576,
        layer_types=logical_types,
        kv_source_layers=kv_sources,
        has_attn_sink=True,
        sliding_window=1024,
        loop_schedule=sched,
        moe=MoEProfile(
            num_experts=128,
            num_experts_per_tok=8,
            num_shared_experts=0,
            moe_intermediate_size=1152,
            route_scale=8.0,
        ),
        use_value_norm=True,
        qk_l2_clip=22.627416997969522,
        log_scaling_alpha=0.1,
        log_scaling_n_floor=8192,
    )


def qwen38_fn_profile(rope_theta: float = 10_000_000.0) -> ModelProfile:
    """Alibaba Qwen/Qwen3.8-Flash-Next ("Qwen3.8 FN"): 48L 3:1 GDN + QSA Sparse MoE + 4x Gated Residual.

    Verified directly against `Qwen/Qwen3.8-Flash-Next/config.json`:
      - 48 layers: 36 Gated DeltaNet (`linear_attention`) + 12 QSA (`qsa_sparse`: 3,7,11,...,47)
      - 24 Q heads, 2 KV heads (12:1 GQA), head_dim=256, partial_rotary_factor=0.25 (d_rope=64)
      - 512 routed experts (top-10 active) + shared expert (640), `hc_count=4` Gated Residual
      - Native QSA sparse indexer (`indexer_budget=2048`, `indexer_compress_ratio=4`).
    """
    layer_types: tuple[LayerKind, ...] = tuple(
        "qsa_sparse" if (i + 1) % 4 == 0 else "linear_attention" for i in range(48)
    )
    kv_sources = tuple(i for i, t in enumerate(layer_types) if t == "qsa_sparse")
    return ModelProfile(
        name="Qwen/Qwen3.8-Flash-Next",
        num_hidden_layers=48,
        hidden_size=2560,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        rotary_dim=64,
        rope_theta=rope_theta,
        max_position_embeddings=262_144,
        layer_types=layer_types,
        kv_source_layers=kv_sources,
        has_attn_sink=False,
        sliding_window=128,
        sparse_index_topk=2048,
        sparse_block_size=4,
        hc_mult=4,
        moe=MoEProfile(
            num_experts=512,
            num_experts_per_tok=10,
            num_shared_experts=1,
            moe_intermediate_size=640,
            shared_expert_intermediate_size=640,
        ),
    )


def deepseek_v41_profile() -> ModelProfile:
    """Local Track 2 target: DeepSeek-V4.1-Flash-1017-abliterated (Mix-256G)."""
    layer_types: tuple[LayerKind, ...] = tuple(
        "sliding_attention" if i < 2 else "mla_sparse" for i in range(40)
    )
    ratios = (0, 0) + (2,) * 18 + (1,) * 20
    return ModelProfile(
        name="DeepSeek-V4.1-Flash-1017",
        num_hidden_layers=40,
        hidden_size=5120,
        num_attention_heads=64,
        num_key_value_heads=1,
        head_dim=576,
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
        moe=MoEProfile(
            num_experts=384,
            num_experts_per_tok=6,
            num_shared_experts=1,
            moe_intermediate_size=2304,
            route_scale=1.5,
        ),
    )


def profile_from_hf_config(hf_config: Any) -> ModelProfile:
    """Auto-introspect ANY HF PretrainedConfig (Dense, Hybrid GDN/SWA, Looped Inkling-2-Mini, MoE Qwen3.8-FN)."""
    cfg = getattr(hf_config, "text_config", hf_config)
    n_layers = int(cfg.num_hidden_layers)
    hidden = int(cfg.hidden_size)
    n_q = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_q))
    head_dim = int(getattr(cfg, "head_dim", hidden // n_q))

    model_type_str = str(getattr(cfg, "model_type", "") or "").lower()
    is_deepseek_mla = (
        getattr(cfg, "kv_lora_rank", None) is not None
        and getattr(cfg, "qk_nope_head_dim", None) is not None
        and getattr(cfg, "qk_rope_head_dim", None) is not None
    )
    if is_deepseek_mla:
        d_nope = int(getattr(cfg, "qk_nope_head_dim"))
        d_rope = int(getattr(cfg, "qk_rope_head_dim"))
        head_dim = d_nope + d_rope
        n_kv = n_q
    is_inkling_nope = ("inkling" in model_type_str) or (
        getattr(cfg, "d_rel", None) is not None
        and getattr(cfg, "rope_parameters", None) is None
        and getattr(cfg, "rope_theta", None) is None
    )
    rope_params = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
    partial = float(
        (rope_params.get("partial_rotary_factor") if isinstance(rope_params, dict) else None)
        or getattr(cfg, "partial_rotary_factor", 0.0 if is_inkling_nope else 1.0)
    )
    rotary_dim = int(getattr(cfg, "qk_rope_head_dim")) if is_deepseek_mla else (0 if is_inkling_nope else int(round(head_dim * partial)))
    rope_theta = float(
        getattr(cfg, "rope_theta", None)
        or (rope_params.get("rope_theta") if isinstance(rope_params, dict) else None)
        or 10_000_000.0
    )
    max_pos = int(
        getattr(cfg, "max_position_embeddings", None)
        or getattr(cfg, "model_max_length", None)
        or 32_768
    )

    # 1. Detect QSA / Sparse Indexer (Qwen3.8-FN `indexer_budget` / `indexer_compress_ratio`)
    idx_budget = getattr(cfg, "indexer_budget", None) or getattr(cfg, "index_topk", None)
    idx_blk = int(getattr(cfg, "indexer_compress_ratio", None) or getattr(cfg, "sparse_block_size", 8) or 8)
    global_kind: LayerKind = "qsa_sparse" if (idx_budget is not None and int(idx_budget) > 0) else "full_attention"

    # 2. Detect physical layer types (supports explicit `layer_types` incl. `hybrid_sliding`, `local_layer_ids`, `full_attention_interval`)
    raw_types: Sequence[str] | None = getattr(cfg, "layer_types", None)
    local_layer_ids = getattr(cfg, "local_layer_ids", None)
    if raw_types is not None and len(raw_types) == n_layers:
        def _norm_layer_type(t: str) -> LayerKind:
            if t == "full_attention":
                return global_kind
            if t in ("sliding_attention", "hybrid_sliding"):
                return "sliding_attention"
            if t in ("linear_attention", "mla_sparse", "qsa_sparse"):
                return t  # type: ignore[return-value]
            return global_kind

        phys_types = tuple(_norm_layer_type(str(t)) for t in raw_types)
    elif isinstance(local_layer_ids, (list, tuple, set)):
        loc_set = {int(x) for x in local_layer_ids}
        phys_types = tuple("sliding_attention" if i in loc_set else global_kind for i in range(n_layers))
    else:
        interval = getattr(cfg, "full_attention_interval", None)
        if interval is not None and int(interval) > 1:
            iv = int(interval)
            phys_types = tuple(global_kind if (i + 1) % iv == 0 else "linear_attention" for i in range(n_layers))
        else:
            phys_types = tuple(global_kind for _ in range(n_layers))

    # 3. Detect Looped Transformer schedule (`loop_config` JSON OR native HF `loop_num_passes`/`loop_layer_index_*`)
    loop_schedule: LoopedLayerSchedule | None = None
    loop_cfg = getattr(cfg, "loop_config", None)
    if isinstance(loop_cfg, dict) and int(loop_cfg.get("num_passes", 1)) > 1:
        loop_schedule = LoopedLayerSchedule(
            physical_layers=n_layers,
            core_start=int(loop_cfg.get("core_start", 0)),
            core_end=int(loop_cfg.get("core_end", n_layers)),
            num_passes=int(loop_cfg.get("num_passes", 1)),
            gate_rank=int(loop_cfg.get("gate_rank", 0)),
            is_varloop=bool(loop_cfg.get("is_varloop", False)),
        )
    else:
        num_loops = (
            getattr(cfg, "loop_num_passes", None)
            or getattr(cfg, "num_loops", None)
            or getattr(cfg, "recurrent_depth", None)
        )
        if num_loops is not None and int(num_loops) > 1:
            loop_schedule = LoopedLayerSchedule(
                physical_layers=n_layers,
                core_start=int(
                    getattr(
                        cfg,
                        "loop_layer_index_start",
                        getattr(cfg, "loop_start_layer", getattr(cfg, "prelude_layers", 0)),
                    )
                    or 0
                ),
                core_end=int(
                    getattr(cfg, "loop_layer_index_end", getattr(cfg, "loop_end_layer", n_layers)) or n_layers
                ),
                num_passes=int(num_loops),
                gate_rank=int(getattr(cfg, "loop_gate_rank", 0) or 0),
            )

    layer_types: tuple[LayerKind, ...] = (
        loop_schedule.unroll_layer_types(phys_types) if loop_schedule is not None else phys_types  # type: ignore[arg-type]
    )
    kv_sources = tuple(i for i, t in enumerate(layer_types) if t in ("full_attention", "mla_sparse", "qsa_sparse"))

    # 4. Detect Sparse MoE configuration (Inkling-2-Mini `n_routed_experts`, Qwen3.8-FN `num_experts`, Mixtral `num_local_experts`)
    n_exp = (
        getattr(cfg, "num_experts", None)
        or getattr(cfg, "n_routed_experts", None)
        or getattr(cfg, "num_local_experts", None)
    )
    moe_profile: MoEProfile | None = None
    if n_exp is not None and int(n_exp) > 1:
        shared_sz = int(getattr(cfg, "shared_expert_intermediate_size", 0) or 0)
        n_shared = int(getattr(cfg, "n_shared_experts", 1 if shared_sz > 0 else 0) or 0)
        moe_profile = MoEProfile(
            num_experts=int(n_exp),
            num_experts_per_tok=int(getattr(cfg, "num_experts_per_tok", 2) or 2),
            num_shared_experts=n_shared,
            moe_intermediate_size=int(getattr(cfg, "moe_intermediate_size", getattr(cfg, "intermediate_size", 0)) or 0),
            shared_expert_intermediate_size=shared_sz,
            route_scale=float(getattr(cfg, "route_scale", 1.0) or 1.0),
        )

    hc_mult = int(getattr(cfg, "hc_count", None) or getattr(cfg, "hc_mult", 1) or 1)
    sliding_win = int(getattr(cfg, "sliding_window_size", None) or getattr(cfg, "sliding_window", 128) or 128)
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
        layer_types=layer_types,
        kv_source_layers=kv_sources,
        has_attn_sink=is_inkling_nope,
        sliding_window=sliding_win,
        sparse_index_topk=int(idx_budget) if idx_budget is not None else None,
        sparse_block_size=idx_blk,
        hc_mult=hc_mult,
        loop_schedule=loop_schedule,
        moe=moe_profile,
        use_value_norm=bool(getattr(cfg, "use_value_norm_no_gamma", False)),
        qk_l2_clip=(
            float(getattr(cfg, "qk_l2_clip_threshold"))
            if getattr(cfg, "qk_l2_clip_threshold", None) is not None
            else None
        ),
        log_scaling_alpha=(
            float(getattr(cfg, "log_scaling_alpha"))
            if getattr(cfg, "log_scaling_alpha", None) is not None
            else None
        ),
        log_scaling_n_floor=(
            int(getattr(cfg, "log_scaling_n_floor"))
            if getattr(cfg, "log_scaling_n_floor", None) is not None
            else None
        ),
    )

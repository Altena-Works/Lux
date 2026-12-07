"""Dual-Mode GGUF PHOTON-R Engine:
1. Real-Time PHOTON View (`open_realtime_view`): Zero-write, 0-second startup over ANY standard
   GGUF Transformer model using identity-convex Zero-Breaker adapters + causal online DC tracking.
2. Convert / Update-Then-Run (`convert_to_sidecar` / `update_gguf_file`): Persists calibrated
   FP32 PHOTON-R adapters into either a tiny `.photon-r.gguf` sidecar or a self-contained updated
   `.gguf` file (original quantized weights preserved bit-for-bit!).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import numpy as np
import torch

from photon_r.core.rope_dc import RoPESpec, dirichlet_kernel, yarn_frequencies
from photon_r.gguf.codec import (
    GGUFHeader,
    ShardedGGUFIndex,
    read_gguf_header,
    read_photon_sidecar_tensors,
    read_sharded_gguf_index,
    resolve_gguf_shards,
    write_photon_sidecar_gguf,
    write_updated_gguf,
)
from photon_r.retrofit.config import LayerKind, LoopedLayerSchedule, ModelProfile, MoEProfile, RetrofitConfig
from photon_r.torch_core.adapter import PhotonAdapterBundle


def _meta_get(meta: dict[str, Any], arch: str, suffix: str, default: Any = None) -> Any:
    key = f"{arch}.{suffix}"
    if key in meta:
        return meta[key]
    # Fallback scan for architecture aliases (e.g. qwen35 / qwen3next / deepseek2)
    for k, v in meta.items():
        if k.endswith(f".{suffix}"):
            return v
    return default


def profile_from_gguf(gguf_path: str | Path) -> tuple[ModelProfile, GGUFHeader]:
    """Auto-introspect ANY single or sharded GGUF Transformer model (file, shard, or directory) into a ModelProfile."""
    primary, _, _, _ = resolve_gguf_shards(gguf_path, require_complete=False)
    hdr = read_gguf_header(primary, read_tensors=False)
    meta = hdr.metadata
    arch = hdr.architecture

    n_layers = int(_meta_get(meta, arch, "block_count", 32))
    hidden = int(_meta_get(meta, arch, "embedding_length", 4096))
    n_q = int(_meta_get(meta, arch, "attention.head_count", 32))
    n_kv_raw = _meta_get(meta, arch, "attention.head_count_kv", n_q)
    if isinstance(n_kv_raw, list):
        # Hybrid GGUF where head_count_kv is per-layer (0 or smaller on linear/sliding layers)
        n_kv = int(max(x for x in n_kv_raw if int(x) > 0))
    else:
        n_kv = int(n_kv_raw)

    key_len = _meta_get(meta, arch, "attention.key_length", None)
    kv_lora_rank = _meta_get(meta, arch, "attention.kv_lora_rank", None)
    rope_d_raw = _meta_get(meta, arch, "rope.dimension_count", None)
    if arch.lower().startswith("deepseek41") and key_len is not None and rope_d_raw is not None:
        # DeepSeek-V4.1 MLA stores 512-dim latent (key_length) + 64-dim RoPE (rope.dimension_count)
        head_dim = int(key_len) + int(rope_d_raw)
    elif key_len is not None:
        head_dim = int(key_len)
    elif kv_lora_rank is not None:
        rope_d = int(rope_d_raw if rope_d_raw is not None else 64)
        head_dim = int(kv_lora_rank) + rope_d
    else:
        head_dim = hidden // max(1, n_q)

    rotary_dim = int(rope_d_raw if rope_d_raw is not None else head_dim)
    if rotary_dim > head_dim:
        rotary_dim = head_dim
    rope_theta = float(_meta_get(meta, arch, "rope.freq_base", 1_000_000.0))
    max_pos = int(_meta_get(meta, arch, "context_length", 32_768))
    sliding_window = int(_meta_get(meta, arch, "attention.sliding_window", 128) or 128)

    # Detect hybrid layers (DeepSeek-V4.1, Qwen3.5/Qwen3.8-FN, Inkling-2-Mini local/global SWA)
    kv_src_raw = _meta_get(meta, arch, "attention.kv_source_layers", None)
    if kv_src_raw is None:
        kv_src_raw = _meta_get(meta, arch, "attention.kv_source_layer_ids", None)
    full_iv = _meta_get(meta, arch, "full_attention_interval", None)
    local_ids = _meta_get(meta, arch, "attention.local_layer_ids", None)
    idx_budget = _meta_get(meta, arch, "attention.indexer_budget", None) or _meta_get(meta, arch, "attention.index_topk", None)
    global_kind: LayerKind = "qsa_sparse" if (idx_budget is not None and int(idx_budget) > 0 and "deepseek" not in arch.lower()) else "full_attention"

    if isinstance(kv_src_raw, list) and len(kv_src_raw) > 0:
        kv_sources_phys = tuple(int(x) for x in kv_src_raw)
        phys_types: tuple[LayerKind, ...] = tuple(
            "mla_sparse" if i >= min(kv_sources_phys) else "sliding_attention" for i in range(n_layers)
        )
    elif isinstance(local_ids, list) and len(local_ids) > 0:
        loc_set = {int(x) for x in local_ids}
        phys_types = tuple("sliding_attention" if i in loc_set else global_kind for i in range(n_layers))
    elif isinstance(n_kv_raw, list) and len(n_kv_raw) == n_layers:
        phys_types = tuple(global_kind if int(n_kv_raw[i]) > 0 else "linear_attention" for i in range(n_layers))
    elif full_iv is not None and int(full_iv) > 1:
        iv = int(full_iv)
        phys_types = tuple(global_kind if (i + 1) % iv == 0 else "linear_attention" for i in range(n_layers))
    else:
        phys_types = tuple(global_kind for _ in range(n_layers))

    # Detect Looped Transformer GGUF metadata (e.g. Inkling-2-Mini loop_count / core_start / core_end)
    loop_passes = _meta_get(meta, arch, "loop.num_passes", None) or _meta_get(meta, arch, "loop_count", None)
    loop_schedule: LoopedLayerSchedule | None = None
    if loop_passes is not None and int(loop_passes) > 1:
        c_start = int(_meta_get(meta, arch, "loop.core_start", None) or _meta_get(meta, arch, "loop_start", 0) or 0)
        c_end = int(_meta_get(meta, arch, "loop.core_end", None) or _meta_get(meta, arch, "loop_end", n_layers) or n_layers)
        loop_schedule = LoopedLayerSchedule(
            physical_layers=n_layers,
            core_start=c_start,
            core_end=c_end,
            num_passes=int(loop_passes),
            gate_rank=int(_meta_get(meta, arch, "loop.gate_rank", 0) or 0),
        )

    if isinstance(kv_src_raw, list) and len(kv_src_raw) > 0 and loop_schedule is None:
        layer_types = phys_types
        kv_sources = tuple(int(x) for x in kv_src_raw)
    else:
        layer_types = loop_schedule.unroll_layer_types(phys_types) if loop_schedule is not None else phys_types
        kv_sources = tuple(i for i, t in enumerate(layer_types) if t in ("full_attention", "mla_sparse", "qsa_sparse"))

    # Detect Sparse MoE GGUF metadata (expert_count, expert_used_count, expert_shared_count)
    exp_cnt = _meta_get(meta, arch, "expert_count", None)
    moe_prof: MoEProfile | None = None
    if exp_cnt is not None and int(exp_cnt) > 1:
        moe_prof = MoEProfile(
            num_experts=int(exp_cnt),
            num_experts_per_tok=int(_meta_get(meta, arch, "expert_used_count", 2) or 2),
            num_shared_experts=int(_meta_get(meta, arch, "expert_shared_count", 0) or 0),
            moe_intermediate_size=int(_meta_get(meta, arch, "expert_feed_forward_length", 0) or 0),
            shared_expert_intermediate_size=int(_meta_get(meta, arch, "expert_shared_feed_forward_length", 0) or 0),
        )
    hc_mult = int(_meta_get(meta, arch, "hc_count", None) or _meta_get(meta, arch, "hc_mult", 1) or 1)

    yarn_factor = _meta_get(meta, arch, "rope.scaling.factor", None)
    yarn_orig = _meta_get(meta, arch, "rope.scaling.original_context_length", None)
    model_name = str(meta.get("general.name", Path(gguf_path).stem))

    prof = ModelProfile(
        name=model_name,
        num_hidden_layers=n_layers,
        hidden_size=hidden,
        num_attention_heads=n_q,
        num_key_value_heads=1 if kv_lora_rank is not None and arch.startswith("deepseek") else n_kv,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        rope_theta=rope_theta,
        max_position_embeddings=max_pos,
        layer_types=layer_types,
        kv_source_layers=kv_sources,
        has_attn_sink=("deepseek" in arch.lower() and "41" in arch.lower()),
        sliding_window=sliding_window,
        yarn_factor=float(yarn_factor) if yarn_factor is not None else None,
        yarn_original_max_pos=int(yarn_orig) if yarn_orig is not None else None,
        sparse_index_topk=int(idx_budget) if idx_budget is not None else None,
        hc_mult=hc_mult,
        loop_schedule=loop_schedule,
        moe=moe_prof,
    )
    return prof, hdr


class OnlineDCTracker:
    """Zero-shot causal Welford running centroid tracker with Immutable Burn-In Lock (Turn 6B).

    Skips the first `skip_bos_tokens=8` attention-sink tokens, estimates per-KV-head DC centroids
    online during the first `burn_in_tokens=2048` tokens (RelRMSE <= 3%), then locks permanently
    so Semigroup Parent compaction preserves exact 0.0000% Zero-Breaker and Delta_DC === 0!
    """

    def __init__(
        self,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device | str = "cpu",
        *,
        burn_in_tokens: int = 2048,
        skip_bos_tokens: int = 8,
    ) -> None:
        self.count = 0
        self.total_seen = 0
        self.burn_in_tokens = int(burn_in_tokens)
        self.skip_bos_tokens = int(skip_bos_tokens)
        self.locked = False
        self.mu_k = torch.zeros(num_kv_heads, head_dim, device=device, dtype=torch.float32)
        self.mu_v = torch.zeros(num_kv_heads, head_dim, device=device, dtype=torch.float32)

    @torch.no_grad()
    def observe(self, keys_pre: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Observe pre-RoPE chunk (B, H_kv, S, D); freezes permanently once `burn_in_tokens` observed."""
        seq_len = int(keys_pre.shape[2])
        if self.locked or seq_len == 0:
            self.total_seen += int(keys_pre.shape[0] * seq_len)
            return self.mu_k, self.mu_v

        # Skip BOS sink tokens [0 .. skip_bos_tokens) to avoid outlier sink bias
        start = 0
        if self.total_seen < self.skip_bos_tokens:
            start = min(seq_len, self.skip_bos_tokens - self.total_seen)
        self.total_seen += int(keys_pre.shape[0] * seq_len)
        if start >= seq_len:
            return self.mu_k, self.mu_v

        k32 = keys_pre[:, :, start:, :].to(device=self.mu_k.device, dtype=torch.float32)
        v32 = values[:, :, start:, :].to(device=self.mu_v.device, dtype=torch.float32)
        n_new = int(k32.shape[0] * k32.shape[2])
        if n_new == 0:
            return self.mu_k, self.mu_v
        batch_mk = k32.mean(dim=(0, 2))
        batch_mv = v32.mean(dim=(0, 2))
        tot = self.count + n_new
        alpha = float(n_new) / float(tot)
        self.mu_k = self.mu_k * (1.0 - alpha) + batch_mk * alpha
        self.mu_v = self.mu_v * (1.0 - alpha) + batch_mv * alpha
        self.count = tot
        if self.count >= self.burn_in_tokens:
            self.locked = True
        return self.mu_k, self.mu_v


@dataclass(frozen=True)
class GGUFPhotonPlan:
    """Executable PHOTON-R runtime plan derived from any GGUF model (View or Updated mode)."""

    mode: str  # "realtime_view" | "sidecar_updated" | "embedded_updated"
    gguf_path: Path
    sidecar_path: Path | None
    architecture: str
    profile: ModelProfile
    aliasing_pairs_c16: tuple[int, ...]  # RoPE pairs m where C=16 Dirichlet D < 0.5 (require relative phase)
    aliasing_pairs_c64: tuple[int, ...]
    estimated_kv_bytes_128k_full_bf16: int
    estimated_kv_bytes_128k_photon_bf16: int
    kv_reduction_ratio: float
    compress_rope_freq_base: float | None = None
    indexer_top_k: int | None = None
    indexer_block_size: int | None = None
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    split_count: int = 1
    shard_paths: tuple[Path, ...] = ()
    total_model_bytes: int = 0
    total_tensors: int = 0
    shards_complete: bool = True
    missing_shards: tuple[int, ...] = ()


class PhotonGGUFEngine:
    """Unified GGUF engine supporting BOTH Real-Time PHOTON View and Convert/Update-Then-Run."""

    def __init__(
        self,
        *,
        plan: GGUFPhotonPlan,
        adapters: PhotonAdapterBundle,
        online_trackers: dict[int, OnlineDCTracker] | None = None,
    ) -> None:
        self.plan = plan
        self.adapters = adapters
        self.online_trackers = online_trackers or {}

    @staticmethod
    def _build_plan(
        gguf_path: Path,
        hdr: GGUFHeader,
        profile: ModelProfile,
        *,
        mode: str,
        sidecar_path: Path | None = None,
        shard_index: ShardedGGUFIndex | None = None,
    ) -> GGUFPhotonPlan:
        meta = hdr.metadata
        arch = hdr.architecture
        yarn_bf = float(_meta_get(meta, arch, "rope.scaling.yarn_beta_fast", 32.0) or 32.0)
        yarn_bs = float(_meta_get(meta, arch, "rope.scaling.yarn_beta_slow", 1.0) or 1.0)
        comp_theta = _meta_get(meta, arch, "attention.compress_rope_freq_base", None)
        idx_topk = _meta_get(meta, arch, "attention.indexer.top_k", None)
        idx_bs = _meta_get(meta, arch, "attention.indexer.candidate_block_size", None)
        sidx = shard_index if shard_index is not None else read_sharded_gguf_index(gguf_path, read_tensors=False)
        split_cnt = int(sidx.split_count)

        spec = RoPESpec(
            head_dim=profile.head_dim,
            rotary_dim=profile.rotary_dim,
            rope_theta=profile.rope_theta,
            yarn_factor=profile.yarn_factor,
            yarn_original_max_pos=profile.yarn_original_max_pos,
            yarn_beta_fast=yarn_bf,
            yarn_beta_slow=yarn_bs,
        )
        omega = yarn_frequencies(spec)
        d16 = dirichlet_kernel(omega, 16)
        d64 = dirichlet_kernel(omega, 64)
        alias16 = tuple(int(m) for m in range(spec.num_pairs) if d16[m] < 0.5)
        alias64 = tuple(int(m) for m in range(spec.num_pairs) if d64[m] < 0.5)

        # Estimate 128K BF16 KV bytes (Full vs True 1/16 Dual-Slot PHOTON-R + 512 active raw slots)
        n_src = len(profile.kv_source_layers)
        # MLA stores 1 latent+RoPE tensor per slot (not separate K and V); standard GQA stores 2 (K + V)
        kv_multiplier = 1 if (arch.lower().startswith("deepseek41") and profile.num_key_value_heads == 1) else 2
        bytes_per_slot = n_src * kv_multiplier * profile.num_key_value_heads * profile.head_dim * 2
        full_128k = 131_072 * bytes_per_slot
        photon_128k = (131_072 // 16 + 512) * bytes_per_slot
        ratio = float(full_128k) / float(max(1, photon_128k))

        return GGUFPhotonPlan(
            mode=mode,
            gguf_path=gguf_path,
            sidecar_path=sidecar_path,
            architecture=hdr.architecture,
            profile=profile,
            aliasing_pairs_c16=alias16,
            aliasing_pairs_c64=alias64,
            estimated_kv_bytes_128k_full_bf16=full_128k,
            estimated_kv_bytes_128k_photon_bf16=photon_128k,
            kv_reduction_ratio=ratio,
            compress_rope_freq_base=float(comp_theta) if comp_theta is not None else None,
            indexer_top_k=int(idx_topk) if idx_topk is not None else None,
            indexer_block_size=int(idx_bs) if idx_bs is not None else None,
            yarn_beta_fast=yarn_bf,
            yarn_beta_slow=yarn_bs,
            split_count=split_cnt,
            shard_paths=tuple(s.path for s in sidx.shards),
            total_model_bytes=int(sidx.total_bytes),
            total_tensors=int(sidx.total_tensors),
            shards_complete=bool(sidx.complete),
            missing_shards=tuple(sidx.missing_indices),
        )

    @classmethod
    def open_realtime_view(
        cls,
        gguf_path: str | Path,
        *,
        bottleneck_dim: int = 64,
        lora_rank: int = 8,
        ignore_embedded: bool = False,
    ) -> PhotonGGUFEngine:
        """Mode 1: Open ANY untouched GGUF immediately as a live PHOTON-R model (0-sec startup!).

        If the GGUF already contains embedded `photon.*` tensors (from Mode 2) and `ignore_embedded`
        is False, automatically loads them; otherwise initializes fresh identity-convex adapters +
        OnlineDCTracker.
        """
        sidx = read_sharded_gguf_index(gguf_path, read_tensors=False, require_complete=False)
        p = sidx.primary_path
        profile, hdr = profile_from_gguf(p)
        adapters = PhotonAdapterBundle(profile, bottleneck_dim=bottleneck_dim, lora_rank=lora_rank)

        if (not ignore_embedded) and hdr.has_embedded_photon():
            _, ptensors = read_photon_sidecar_tensors(p)
            if ptensors:
                cls._load_prefixed_tensors(adapters, ptensors)
                plan = cls._build_plan(p, hdr, profile, mode="embedded_updated", shard_index=sidx)
                return cls(plan=plan, adapters=adapters)

        trackers = {
            lid: OnlineDCTracker(profile.num_key_value_heads, profile.head_dim)
            for lid in profile.kv_source_layers
        }
        plan = cls._build_plan(p, hdr, profile, mode="realtime_view", shard_index=sidx)
        return cls(plan=plan, adapters=adapters, online_trackers=trackers)

    @classmethod
    def open_with_sidecar(
        cls,
        gguf_path: str | Path,
        sidecar_gguf_path: str | Path,
        *,
        bottleneck_dim: int = 64,
        lora_rank: int = 8,
    ) -> PhotonGGUFEngine:
        """Load an untouched single or sharded base GGUF paired with its updated `.photon-r.gguf` sidecar."""
        sidx = read_sharded_gguf_index(gguf_path, read_tensors=False, require_complete=False)
        p = sidx.primary_path
        sp = Path(sidecar_gguf_path)
        profile, hdr = profile_from_gguf(p)
        adapters = PhotonAdapterBundle(profile, bottleneck_dim=bottleneck_dim, lora_rank=lora_rank)
        _, ptensors = read_photon_sidecar_tensors(sp)
        cls._load_prefixed_tensors(adapters, ptensors)
        plan = cls._build_plan(p, hdr, profile, mode="sidecar_updated", sidecar_path=sp, shard_index=sidx)
        return cls(plan=plan, adapters=adapters)

    @staticmethod
    def _export_prefixed_tensors(adapters: PhotonAdapterBundle) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        seen_ptrs: set[int] = set()
        for k, v in adapters.state_dict().items():
            # Deduplicate shared Relaxed-LoRA tensors cleanly
            if "shared_linear" in k:
                continue
            ptr = int(v.data_ptr())
            if ptr in seen_ptrs and "shared_" not in k:
                continue
            seen_ptrs.add(ptr)
            out[f"photon.{k}"] = v.detach().cpu().to(torch.float32).numpy()
        return out

    @staticmethod
    def _load_prefixed_tensors(adapters: PhotonAdapterBundle, tensors: dict[str, np.ndarray]) -> None:
        sd = adapters.state_dict()
        updated = {}
        for k in sd.keys():
            pk = f"photon.{k}"
            if pk in tensors:
                updated[k] = torch.from_numpy(tensors[pk]).to(dtype=sd[k].dtype)
            elif "shared_linear" in k:
                # Re-link to shared module weight/bias
                if "salience_proj.shared_linear." in k:
                    suffix = k.split("shared_linear.")[-1]
                    updated[k] = torch.from_numpy(tensors[f"photon.shared_salience_in.{suffix}"])
                elif "val_in.shared_linear." in k:
                    suffix = k.split("shared_linear.")[-1]
                    updated[k] = torch.from_numpy(tensors[f"photon.shared_value_in.{suffix}"])
                elif "val_out.shared_linear." in k:
                    suffix = k.split("shared_linear.")[-1]
                    updated[k] = torch.from_numpy(tensors[f"photon.shared_value_out.{suffix}"])
        adapters.load_state_dict(updated, strict=False)

    @classmethod
    def convert_and_save(
        cls,
        base_gguf_path: str | Path,
        adapters: PhotonAdapterBundle,
        out_path: str | Path,
        *,
        mode: str = "sidecar",
        rcfg: RetrofitConfig | None = None,
    ) -> Path:
        """Mode 2: Convert / update a GGUF model with PHOTON-R metadata & FP32 adapter tensors.

        Args:
            mode:
                - "sidecar": Writes a tiny `.photon-r.gguf` (instant, zero copying of large base GGUF).
                - "updated_gguf": Writes a self-contained updated `.gguf` preserving all base weights bit-for-bit.
        """
        cfg = rcfg if rcfg is not None else RetrofitConfig()
        sidx = read_sharded_gguf_index(base_gguf_path, read_tensors=False, require_complete=False)
        p = sidx.primary_path
        profile, hdr = profile_from_gguf(p)
        tensors_f32 = cls._export_prefixed_tensors(adapters)
        pmeta: dict[str, Any] = {
            "photon_r.base_arch": hdr.architecture,
            "photon_r.base_model_name": profile.name,
            "photon_r.kv_source_layers": list(profile.kv_source_layers),
            "photon_r.block_size": cfg.tier2_block_size,
            "photon_r.dual_slot": cfg.tier2_dual_slot,
            "photon_r.sink_tokens": cfg.sink_tokens,
            "photon_r.recent_window_tokens": cfg.recent_window_tokens,
            "photon_r.rotary_dim": profile.rotary_dim,
            "photon_r.rope_theta": float(profile.rope_theta),
            "photon_r.split_count": int(sidx.split_count),
            "photon_r.total_base_bytes": int(sidx.total_bytes),
        }
        if sidx.is_sharded:
            pmeta["photon_r.shard_files"] = [s.path.name for s in sidx.shards]
        if mode == "sidecar":
            return write_photon_sidecar_gguf(out_path, metadata=pmeta, tensors_f32=tensors_f32)
        if mode == "updated_gguf":
            return write_updated_gguf(p, out_path, photon_metadata=pmeta, photon_tensors_f32=tensors_f32)
        raise ValueError(f"Unsupported convert mode '{mode}'; expected 'sidecar' or 'updated_gguf'")

    def attach_to_model(
        self,
        model: Any,
        *,
        retrofit_config: RetrofitConfig | None = None,
        budget: Any = None,
        drafter: Any = None,
        enable_online_dc: bool | None = None,
    ) -> Any:
        """Bind this GGUF PHOTON-R engine onto a loaded PyTorch/HF Transformer and return PhotonREngine.

        - In `realtime_view` mode (`enable_online_dc=True` by default), attaches live causal
          `OnlineDCTracker` instances to every wrapped `PhotonAttentionProxy` so zero-shot
          prefill tracks exact per-head DC centroids online without any prior calibration!
        - In `sidecar_updated` / `embedded_updated` modes, runs directly with the loaded FP32
          calibrated PHOTON-R adapters (`enable_online_dc=False` by default).
        """
        from photon_r.engine.runtime import PhotonREngine

        use_online = (self.plan.mode == "realtime_view") if enable_online_dc is None else bool(enable_online_dc)
        engine = PhotonREngine(
            model,
            profile=self.plan.profile,
            adapters=self.adapters,
            retrofit_config=retrofit_config,
            budget=budget,
            drafter=drafter,
        )
        if use_online:
            for _, proxy in engine.handle.proxies.items():
                for log_lid in proxy.logical_layer_ids:
                    tracker = self.online_trackers.get(log_lid)
                    if tracker is None:
                        tracker = OnlineDCTracker(
                            self.plan.profile.num_key_value_heads,
                            self.plan.profile.head_dim,
                        )
                        self.online_trackers[log_lid] = tracker
                    proxy.online_dc_trackers[log_lid] = tracker
                    proxy.adapter_layers[log_lid] = self.adapters.get_layer(log_lid)
                # Preserve legacy single-layer attributes for non-looped callers
                first_lid = proxy.logical_layer_ids[0]
                proxy.online_dc_tracker = proxy.online_dc_trackers[first_lid]
                proxy.adapter_layer = proxy.adapter_layers[first_lid]
        return engine

    @classmethod
    def load_hf_gguf_engine(
        cls,
        gguf_path: str | Path,
        *,
        sidecar_path: str | Path | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cpu",
        retrofit_config: RetrofitConfig | None = None,
        budget: EngineBudget | None = None,
        bottleneck_dim: int = 64,
        lora_rank: int = 8,
    ) -> tuple[PhotonGGUFEngine, Any, Any]:
        """Load a single-file GGUF, sharded GGUF, or sharded HF Safetensors directory and wrap in PhotonREngine.

        - If `gguf_path` is a HuggingFace model directory containing `config.json` (including sharded
          `model.safetensors.index.json` models like `DeepSeek-V2-Lite`), loads natively via
          `AutoModelForCausalLM.from_pretrained` and wraps in `PhotonREngine`.
        - If `gguf_path` is a GGUF file, shard (`0000k-of-0000N`), or GGUF shard directory, verifies
          shard completeness (`require_complete=True`) and loads shard 1 via `gguf_file=`. For
          multi-shard custom architectures not supported by HF's single-file `gguf_file=` loader
          (e.g. DeepSeek-V4.1 7-split MoE GGUF), raises a clear message pointing to `lux gguf-view`
          + `lux giant-plan`.
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from photon_r.engine.runtime import PhotonREngine
        from photon_r.retrofit.config import profile_from_hf_config

        raw_p = Path(gguf_path).resolve()
        # Sharded HuggingFace Safetensors directory (e.g. DeepSeek-V2-Lite / Qwen3.5 / Inkling)
        if raw_p.is_dir() and (raw_p / "config.json").exists() and not list(raw_p.glob("*.gguf")):
            tokenizer = AutoTokenizer.from_pretrained(str(raw_p), trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                str(raw_p),
                dtype=dtype,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            ).to(device)
            model.eval()
            prof = profile_from_hf_config(model.config)
            adapters = PhotonAdapterBundle(prof, bottleneck_dim=bottleneck_dim, lora_rank=lora_rank).to(device=device)
            photon_eng = PhotonREngine(
                model, profile=prof, adapters=adapters, retrofit_config=retrofit_config, budget=budget
            )
            plan = GGUFPhotonPlan(
                mode="hf_safetensors_sharded",
                gguf_path=raw_p,
                sidecar_path=Path(sidecar_path) if sidecar_path else None,
                architecture=str(getattr(model.config, "model_type", "hf")),
                profile=prof,
                aliasing_pairs_c16=(),
                aliasing_pairs_c64=(),
                estimated_kv_bytes_128k_full_bf16=0,
                estimated_kv_bytes_128k_photon_bf16=0,
                kv_reduction_ratio=1.0,
                split_count=max(1, len(list(raw_p.glob("*.safetensors")))),
            )
            return cls(plan=plan, adapters=adapters), photon_eng, tokenizer

        # GGUF path (single file, any shard 0000k-of-0000N, or shard directory)
        sidx = read_sharded_gguf_index(raw_p, read_tensors=False, require_complete=True)
        p = sidx.primary_path
        gguf_eng = (
            cls.open_with_sidecar(p, sidecar_path, bottleneck_dim=bottleneck_dim, lora_rank=lora_rank)
            if sidecar_path is not None
            else cls.open_realtime_view(p, bottleneck_dim=bottleneck_dim, lora_rank=lora_rank)
        )
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(p.parent), gguf_file=p.name)
            model = AutoModelForCausalLM.from_pretrained(
                str(p.parent),
                gguf_file=p.name,
                dtype=dtype,
                use_kernels=False,
            ).to(device)
        except Exception as exc:
            if sidx.is_sharded:
                raise RuntimeError(
                    f"HuggingFace `gguf_file=` cannot directly load {sidx.split_count}-shard GGUF "
                    f"({p.name}, arch={sidx.primary_header.architecture!r}, {sidx.total_bytes / (1024**3):.1f} GB). "
                    f"All {sidx.split_count}/{sidx.split_count} shards are verified complete; use "
                    f"`lux gguf-view --gguf \"{p}\" --manifest-out manifest.json` and `lux giant-plan` "
                    f"for C++/CUDA sharded execution, or load a sharded HuggingFace Safetensors directory."
                ) from exc
            raise
        model.eval()
        gguf_eng.adapters.to(device=device)
        photon_eng = gguf_eng.attach_to_model(model, retrofit_config=retrofit_config, budget=budget)
        return gguf_eng, photon_eng, tokenizer

    def export_runtime_manifest(self, out_path: str | Path) -> Path:
        """Export a JSON runtime manifest for custom C++ / llama.cpp runners (e.g., DeepSeek-V4.1 7-split)."""
        pl = self.plan
        p = pl.profile
        sidx = read_sharded_gguf_index(pl.gguf_path, read_tensors=False, require_complete=False)
        payload = {
            "schema": "photon_r.gguf_runtime_manifest.v1",
            "mode": pl.mode,
            "gguf_path": str(pl.gguf_path),
            "sidecar_path": str(pl.sidecar_path) if pl.sidecar_path else None,
            "architecture": pl.architecture,
            "model_name": p.name,
            "split_count": pl.split_count,
            "sharding": {
                "is_sharded": sidx.is_sharded,
                "split_count": sidx.split_count,
                "shards_found": len(sidx.shards),
                "complete": sidx.complete,
                "missing_indices": list(sidx.missing_indices),
                "total_bytes": int(sidx.total_bytes),
                "total_tensors": int(sidx.total_tensors),
                "expected_total_tensors": sidx.expected_total_tensors,
                "shards": [
                    {
                        "index": s.index,
                        "file": s.path.name,
                        "bytes": int(s.file_size),
                        "tensors": int(s.tensor_count),
                    }
                    for s in sidx.shards
                ],
            },
            "layers": p.num_hidden_layers,
            "logical_layers": p.logical_num_layers,
            "kv_source_layers": list(p.kv_source_layers),
            "physical_kv_source_layers": list(p.physical_kv_source_layers),
            "looped": (
                {
                    "core_start": p.loop_schedule.core_start,
                    "core_end": p.loop_schedule.core_end,
                    "num_passes": p.loop_schedule.num_passes,
                    "gate_rank": p.loop_schedule.gate_rank,
                }
                if p.loop_schedule is not None
                else None
            ),
            "moe": (
                {
                    "num_experts": p.moe.num_experts,
                    "num_experts_per_tok": p.moe.num_experts_per_tok,
                    "num_shared_experts": p.moe.num_shared_experts,
                }
                if p.moe is not None
                else None
            ),
            "hc_mult": p.hc_mult,
            "num_attention_heads": p.num_attention_heads,
            "num_key_value_heads": p.num_key_value_heads,
            "head_dim": p.head_dim,
            "rotary_dim": p.rotary_dim,
            "nope_dim": p.nope_dim,
            "rope_theta": p.rope_theta,
            "compress_rope_freq_base": pl.compress_rope_freq_base,
            "yarn": {
                "factor": p.yarn_factor,
                "original_max_pos": p.yarn_original_max_pos,
                "beta_fast": pl.yarn_beta_fast,
                "beta_slow": pl.yarn_beta_slow,
            },
            "sparse_indexer": {
                "top_k": pl.indexer_top_k,
                "candidate_block_size": pl.indexer_block_size,
                "inclusion_exclusion_enabled": pl.indexer_top_k is not None,
            },
            "photon_r_defaults": {
                "block_size": 32,
                "dual_slot": True,
                "sink_tokens": 4,
                "recent_window_tokens": 128,
                "aliasing_pairs_c16": list(pl.aliasing_pairs_c16),
                "aliasing_pairs_c64": list(pl.aliasing_pairs_c64),
                "online_dc_tracking": pl.mode == "realtime_view",
                "adapter_params": self.adapters.num_parameters(),
            },
            "kv_memory_128k_bf16": {
                "full_bytes": pl.estimated_kv_bytes_128k_full_bf16,
                "photon_bytes": pl.estimated_kv_bytes_128k_photon_bf16,
                "reduction_x": round(pl.kv_reduction_ratio, 2),
            },
        }
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

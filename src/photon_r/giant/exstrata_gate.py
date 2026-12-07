"""ExStrata `epsilon_A` Logit Parity Gate & Auto Hardware Tier Planner (Strata / Sync-Strata / ExStrata).

Provides:
  1. `evaluate_exstrata_gate`: ExStrata's strict quantitative acceptance gate (`KL`, `top-1`,
     `confident top-1`, and `4-gram repetition`) so approximate/quantized modes (KVA, `k8v4`,
     `tail_skip`) are NEVER shipped blind without measured distributional parity.
  2. `plan_giant_hardware_budget`: Auto VRAM/RAM/NVMe planner tailored for DeepSeek-V4.1 (256 GB),
     Qwen3.8-Flash-Next (125B / 512 experts), Inkling-2-Mini (26B / 3-Loop), and Dense/Hybrid models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import torch
import torch.nn.functional as F

from photon_r.retrofit.config import ModelProfile


@dataclass(frozen=True)
class ExStrataGateReport:
    """Quantitative quality-parity report modeled on ExStrata's `epsilon_A` gate."""

    passed: bool
    mean_kl_nats: float
    top1_agreement: float
    confident_top1_agreement: float
    confident_count: int
    total_positions: int
    repeat_4gram_ratio: float
    failed_checks: tuple[str, ...]


def compute_ngram_repetition(token_ids: Sequence[int], n: int = 4) -> float:
    """Fraction of n-gram windows in `token_ids` that repeat an earlier n-gram (0.0 = zero loops)."""
    seq = [int(t) for t in token_ids]
    if len(seq) < n + 1:
        return 0.0
    total = len(seq) - n + 1
    seen: set[tuple[int, ...]] = set()
    repeats = 0
    for i in range(total):
        gram = tuple(seq[i : i + n])
        if gram in seen:
            repeats += 1
        else:
            seen.add(gram)
    return float(repeats) / float(total)


def evaluate_exstrata_gate(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    *,
    generated_ids: Sequence[int] | None = None,
    kl_max: float = 0.05,
    top1_min: float = 0.90,
    conf_top1_min: float = 0.95,
    conf_threshold: float = 0.50,
    max_repeat_4gram: float = 0.10,
) -> ExStrataGateReport:
    """Evaluate ExStrata `epsilon_A` distributional parity between reference and candidate logits.

    Args:
        ref_logits: (..., V) reference (exact) logits.
        cand_logits: (..., V) candidate (KVA / k8v4 / tail-skip / compressed) logits.
        generated_ids: Optional generated token IDs for 4-gram degeneration check.
    """
    ref_2d = ref_logits.detach().float().reshape(-1, ref_logits.shape[-1])
    cand_2d = cand_logits.detach().float().reshape(-1, cand_logits.shape[-1])
    assert ref_2d.shape == cand_2d.shape, f"Logit shape mismatch: {ref_2d.shape} vs {cand_2d.shape}"

    n_pos = int(ref_2d.shape[0])
    log_p = F.log_softmax(ref_2d, dim=-1)
    log_q = F.log_softmax(cand_2d, dim=-1)
    p = log_p.exp()
    kl_per_pos = torch.sum(p * (log_p - log_q), dim=-1).clamp(min=0.0)
    mean_kl = float(kl_per_pos.mean().item())

    ref_top1 = torch.argmax(ref_2d, dim=-1)
    cand_top1 = torch.argmax(cand_2d, dim=-1)
    agree = (ref_top1 == cand_top1).to(torch.float32)
    top1_rate = float(agree.mean().item())

    ref_max_p = p.max(dim=-1).values
    conf_mask = ref_max_p >= float(conf_threshold)
    conf_cnt = int(conf_mask.sum().item())
    conf_rate = float(agree[conf_mask].mean().item()) if conf_cnt > 0 else 1.0

    rep4 = compute_ngram_repetition(generated_ids, n=4) if generated_ids is not None else 0.0

    failed: list[str] = []
    if mean_kl > float(kl_max):
        failed.append(f"kl({mean_kl:.4f}>{kl_max})")
    if top1_rate < float(top1_min):
        failed.append(f"top1({top1_rate:.3f}<{top1_min})")
    if conf_cnt > 0 and conf_rate < float(conf_top1_min):
        failed.append(f"conf_top1({conf_rate:.3f}<{conf_top1_min})")
    if rep4 > float(max_repeat_4gram):
        failed.append(f"repeat_4gram({rep4:.3f}>{max_repeat_4gram})")

    return ExStrataGateReport(
        passed=(len(failed) == 0),
        mean_kl_nats=mean_kl,
        top1_agreement=top1_rate,
        confident_top1_agreement=conf_rate,
        confident_count=conf_cnt,
        total_positions=n_pos,
        repeat_4gram_ratio=rep4,
        failed_checks=tuple(failed),
    )


@dataclass(frozen=True)
class GiantHardwarePlan:
    """Auto-tuned VRAM / RAM / NVMe tiering plan for ultra-giant models (Strata + Sync-Strata + Lux)."""

    model_name: str
    vram_gb: float
    ram_gb: float
    kv_format: str                # "k8v4" | "k8" | "k4"
    recommended_max_context: int
    lux_semigroup_ratio: float
    kva_split_layer: int
    kva_exact_suffix: int
    moe_tail_skip_k: int | None
    vram_hot_expert_slots: int
    total_routed_experts: int
    enable_async_kv_prefetch: bool
    enable_boundary_cache: bool
    ssd_cold_table_note: str


def plan_giant_hardware_budget(
    profile: ModelProfile,
    *,
    vram_gb: float = 16.0,
    ram_gb: float = 64.0,
    reserve_vram_gb: float = 1.5,
) -> GiantHardwarePlan:
    """Compute a hardware-aware Strata + Lux execution plan for Dense, Hybrid, Looped, or Giant MoE models."""
    usable_vram = max(2.0, float(vram_gb) - float(reserve_vram_gb))
    # Sync-Strata KV format auto-tiering by VRAM budget
    if vram_gb >= 12.0:
        kv_fmt = "k8v4"
        max_ctx = min(profile.max_position_embeddings, 1_048_576)
    elif vram_gb >= 10.0:
        kv_fmt = "k8v4"
        max_ctx = min(profile.max_position_embeddings, 262_144)
    else:
        kv_fmt = "k4"
        max_ctx = min(profile.max_position_embeddings, 131_072)

    # KVA safe split at 75% depth (Strata verified split=36/48)
    kva_split = max(1, (profile.num_hidden_layers * 3) // 4)
    kva_suffix = 2048

    # Estimate always-resident trunk (Attention/GDN/MLA + routers + embeddings + Lux KV arena)
    n_kv_planes = max(1, len(profile.kv_source_layers))
    lux_ratio = 280.0 if max_ctx >= 512_000 else (108.0 if max_ctx >= 128_000 else 40.0)

    if profile.is_moe and profile.moe is not None:
        total_exp = profile.num_hidden_layers * profile.moe.num_experts
        # Estimate bytes per quantized routed expert (~3-bit IQ3_S: ~3 * hidden * moe_inter * 3 / 8)
        inter = max(256, profile.moe.moe_intermediate_size or (profile.hidden_size // 2))
        bytes_per_expert = max(256 * 1024, int(3 * profile.hidden_size * inter * 0.42))
        trunk_gb = min(usable_vram * 0.55, 2.2 + 0.08 * profile.num_hidden_layers + 0.06 * n_kv_planes)
        free_for_exp_bytes = max(0.0, (usable_vram - trunk_gb) * (1024**3))
        hot_slots = min(total_exp, int(free_for_exp_bytes // bytes_per_expert))
        # Sync-Strata tail_skip: R7 (or ~70% of top_k) for balanced speed/quality when experts spill to RAM
        top_k = profile.moe.num_experts_per_tok
        tail_k = max(2, int(round(top_k * 0.70))) if hot_slots < total_exp else top_k
        ssd_note = (
            "Keep large N-gram/PLE tables (e.g. 28.8 GB) memory-mapped on NVMe SSD; "
            "pin routed experts in RAM with concurrent CPU+GPU execution."
        )
    else:
        total_exp = 0
        hot_slots = 0
        tail_k = None
        ssd_note = "Dense/Hybrid model fits directly in VRAM with Lux Semigroup KV Arena + BF16/k8v4 CPU Raw Backing."

    return GiantHardwarePlan(
        model_name=profile.name,
        vram_gb=float(vram_gb),
        ram_gb=float(ram_gb),
        kv_format=kv_fmt,
        recommended_max_context=int(max_ctx),
        lux_semigroup_ratio=lux_ratio,
        kva_split_layer=kva_split,
        kva_exact_suffix=kva_suffix,
        moe_tail_skip_k=tail_k,
        vram_hot_expert_slots=hot_slots,
        total_routed_experts=total_exp,
        enable_async_kv_prefetch=True,
        enable_boundary_cache=(ram_gb >= 16.0),
        ssd_cold_table_note=ssd_note,
    )

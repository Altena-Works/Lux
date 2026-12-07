"""Adaptive Disjoint Hot-Expert Cache & MoE Tail-Skip (Strata + Sync-Strata Essences).

Designed for ultra-giant Sparse MoE models (DeepSeek-V4.1 256 GB, Qwen3.8-Flash-Next 125B / 512
experts, Inkling-2-Mini 128 experts) running on 12-24 GB consumer GPUs + Pinned System RAM:
  - `AdaptiveExpertCache`: tracks per-(layer, expert) EMA activation heat and keeps the hottest
    experts resident in VRAM while colder experts run concurrently on CPU from pinned RAM.
  - `DisjointExpertOwnershipGuard`: live multi-GPU helper ownership check (`peer_holds`) so
    primary and helper GPUs never waste VRAM caching duplicate expert slots.
  - `apply_moe_tail_skip`: Sync-Strata's adaptive `R4 / R7 / R10` MoE tail-expert skipping with
    exact weight renormalization so low-mass tail experts are skipped cleanly without drift.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable
import torch


class DisjointExpertOwnershipGuard:
    """Prevents primary VRAM cache from duplicating experts already resident on a helper GPU."""

    def __init__(self, peer_holds_fn: Callable[[int, int], bool] | None = None) -> None:
        self._peer_holds_fn = peer_holds_fn
        self.skipped_duplicates: int = 0

    def is_owned_by_peer(self, layer_id: int, expert_id: int) -> bool:
        if self._peer_holds_fn is None:
            return False
        owned = bool(self._peer_holds_fn(int(layer_id), int(expert_id)))
        if owned:
            self.skipped_duplicates += 1
        return owned


class AdaptiveExpertCache:
    """Conversation-adaptive EMA Hot-Expert VRAM Cache with Disjoint Multi-GPU Ownership Guard.

    Mirrors Strata's dynamic expert placement (~700 small experts per GB of free VRAM):
      - Always-active weights (Attention/MLA/DeltaNet, Routers, Shared Experts) stay pinned in VRAM.
      - Routed experts use EMA heat tracking to promote hot experts and evict cold ones.
      - Optional `ownership_guard` queries live helper-GPU residency before every promotion.
    """

    def __init__(
        self,
        capacity_slots: int,
        *,
        ema_decay: float = 0.96,
        promote_min_heat: float = 1.5,
        ownership_guard: DisjointExpertOwnershipGuard | None = None,
    ) -> None:
        self.capacity_slots = max(0, int(capacity_slots))
        self.ema_decay = float(ema_decay)
        self.promote_min_heat = float(promote_min_heat)
        self.ownership_guard = ownership_guard

        self._resident: set[tuple[int, int]] = set()
        self._heat: dict[tuple[int, int], float] = defaultdict(float)
        self.hits: int = 0
        self.misses: int = 0
        self.promotions: int = 0
        self.evictions: int = 0

    @property
    def resident_count(self) -> int:
        return len(self._resident)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return float(self.hits) / float(total) if total > 0 else 0.0

    def holds(self, layer_id: int, expert_id: int) -> bool:
        return (int(layer_id), int(expert_id)) in self._resident

    def decay_step(self) -> None:
        """Apply multiplicative EMA decay across tracked experts."""
        d = self.ema_decay
        for k in list(self._heat.keys()):
            v = self._heat[k] * d
            if v < 1e-4 and k not in self._resident:
                del self._heat[k]
            else:
                self._heat[k] = v

    def record_routing(
        self,
        layer_id: int,
        expert_ids: Iterable[int],
        *,
        allow_promote: bool = True,
    ) -> tuple[list[int], list[int]]:
        """Partition selected `expert_ids` into `(gpu_resident, cpu_fallback)` and adapt cache."""
        lid = int(layer_id)
        gpu_ids: list[int] = []
        cpu_ids: list[int] = []
        for eid_raw in expert_ids:
            eid = int(eid_raw)
            key = (lid, eid)
            self._heat[key] += 1.0
            if key in self._resident:
                self.hits += 1
                gpu_ids.append(eid)
            else:
                self.misses += 1
                cpu_ids.append(eid)
                if allow_promote and self.capacity_slots > 0:
                    self._maybe_promote(key)
        return gpu_ids, cpu_ids

    def _maybe_promote(self, key: tuple[int, int]) -> bool:
        lid, eid = key
        if self.ownership_guard is not None and self.ownership_guard.is_owned_by_peer(lid, eid):
            return False
        if len(self._resident) < self.capacity_slots:
            self._resident.add(key)
            self.promotions += 1
            return True
        if self._heat[key] < self.promote_min_heat:
            return False
        # Evict coldest resident expert only if candidate is strictly hotter (hysteresis margin 1.15x)
        coldest = min(self._resident, key=lambda k: self._heat.get(k, 0.0))
        if self._heat[key] > 1.15 * self._heat.get(coldest, 0.0):
            self._resident.remove(coldest)
            self._resident.add(key)
            self.evictions += 1
            self.promotions += 1
            return True
        return False


@dataclass(frozen=True)
class TailSkipStats:
    """Telemetry from Sync-Strata adaptive MoE tail-expert skipping."""

    original_k: int
    mean_active_k: float
    skipped_fraction: float
    retained_prob_mass: float


def apply_moe_tail_skip(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    keep_k: int | None = None,
    min_cum_prob: float | None = None,
    min_k: int = 1,
    renormalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, TailSkipStats]:
    """Apply Sync-Strata MoE Tail-Skip (`R4 / R7 / R10` or cumulative-mass cutoff) to top-K routing.

    Args:
        topk_weights: (..., K) positive router probabilities/weights (sorted or unsorted).
        topk_indices: (..., K) integer expert indices.
        keep_k: Fixed cap on active experts per token (e.g. 4 for R4, 7 for R7, 10 for R10).
        min_cum_prob: Optional adaptive mass threshold in (0, 1]; keeps fewest top experts whose
            cumulative normalized weight reaches `min_cum_prob` (bounded below by `min_k`).
        min_k: Minimum experts retained per token (default 1).
        renormalize: Renormalize kept weights to preserve original total weight sum per token.

    Returns:
        `(pruned_weights, pruned_indices, TailSkipStats)`.
        When `keep_k` shrinks K statically and `min_cum_prob is None`, output last dim is `keep_k`.
        When `min_cum_prob` is dynamic per token, masked tail weights are zeroed cleanly.
    """
    orig_k = int(topk_weights.shape[-1])
    if orig_k == 0:
        return topk_weights, topk_indices, TailSkipStats(0, 0.0, 0.0, 1.0)

    # Sort descending along last dim so highest-confidence experts are always kept first
    order = torch.argsort(topk_weights, dim=-1, descending=True)
    w_sorted = torch.gather(topk_weights, dim=-1, index=order)
    idx_sorted = torch.gather(topk_indices, dim=-1, index=order)
    orig_sum = w_sorted.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    cap_k = orig_k if keep_k is None else max(max(1, int(min_k)), min(orig_k, int(keep_k)))
    w_cut = w_sorted[..., :cap_k]
    idx_cut = idx_sorted[..., :cap_k]

    if min_cum_prob is not None and 0.0 < float(min_cum_prob) < 1.0:
        norm_w = w_cut / orig_sum
        cum = torch.cumsum(norm_w, dim=-1)
        # Keep index j if cumulative mass BEFORE j was still below threshold (or j < min_k)
        prev_cum = torch.cat([torch.zeros_like(cum[..., :1]), cum[..., :-1]], dim=-1)
        pos = torch.arange(cap_k, device=w_cut.device).view(*([1] * (w_cut.ndim - 1)), cap_k)
        keep_mask = (prev_cum < float(min_cum_prob)) | (pos < max(1, int(min_k)))
        w_eff = torch.where(keep_mask, w_cut, torch.zeros_like(w_cut))
    else:
        keep_mask = torch.ones_like(w_cut, dtype=torch.bool)
        w_eff = w_cut

    kept_sum = w_eff.sum(dim=-1, keepdim=True)
    retained_mass = float((kept_sum / orig_sum).mean().item())
    mean_k = float(keep_mask.to(torch.float32).sum(dim=-1).mean().item())
    skipped_frac = max(0.0, 1.0 - mean_k / float(orig_k))

    if renormalize:
        w_out = w_eff * (orig_sum / kept_sum.clamp(min=1e-12))
    else:
        w_out = w_eff

    stats = TailSkipStats(
        original_k=orig_k,
        mean_active_k=mean_k,
        skipped_fraction=skipped_frac,
        retained_prob_mass=retained_mass,
    )
    return w_out.to(topk_weights.dtype), idx_cut, stats

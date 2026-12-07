"""Strata KVA: Late-Layer State-Only / MoE-Skip Cold Prefill for Ultra-Giant Models.

Implements the exact architectural lesson documented in Strata (`docs/KVA.md`):
  - Reading a long cold prompt (4K-256K+) through all 40-48 layers of a 125B-671B MoE model is
    dominated by transferring & running late-layer routed experts whose outputs for prefix tokens
    are overwritten before generation.
  - KVA runs early layers `[0 .. split_layer)` 100% exact, then for late layers `[split_layer .. L)`
    over prefix positions `[0 .. prompt_len - exact_suffix)` skips the MoE/MLP half (keeping
    Attention KV + GDN recurrent state updates intact!), and runs the final `exact_suffix` (default
    2,048) tokens 100% exact through every layer.
  - Safe defaults match Strata's quality-verified split ratio (~75% exact / top 25% approximated:
    split=36 on 48L Qwen3.8-FN, split=30 on 40L DeepSeek-V4.1, split=24 on 32L Qwen3.5-4B).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator
import torch
import torch.nn as nn

from photon_r.retrofit.config import ModelProfile


@dataclass(frozen=True)
class KVAPrefillPlan:
    """Explicit execution plan for Strata-style late-layer KVA cold prefill."""

    enabled: bool
    reason: str
    split_layer: int
    total_layers: int
    exact_suffix: int
    approx_prefix_tokens: int
    prompt_tokens: int
    mode: str  # "moe-skip" | "exact"

    @property
    def approximated_fraction(self) -> float:
        if not self.enabled or self.prompt_tokens <= 0 or self.total_layers <= 0:
            return 0.0
        layer_frac = float(max(0, self.total_layers - self.split_layer)) / float(self.total_layers)
        tok_frac = float(self.approx_prefix_tokens) / float(self.prompt_tokens)
        return layer_frac * tok_frac

    def summary_line(self) -> str:
        if not self.enabled:
            return (
                f"lux kva: NOT applied ({self.reason}; prompt={self.prompt_tokens}, "
                f"split={self.split_layer}/{self.total_layers}, suffix={self.exact_suffix})"
            )
        return (
            f"lux kva: ON mode={self.mode}, split={self.split_layer}/{self.total_layers}, "
            f"suffix={self.exact_suffix}, approx_prefix={self.approx_prefix_tokens}/{self.prompt_tokens} "
            f"({100.0 * self.approximated_fraction:.1f}% late-layer MoE skipped)"
        )


def plan_kva_prefill(
    profile: ModelProfile,
    prompt_tokens: int,
    *,
    is_cold_read: bool = True,
    has_images: bool = False,
    split_layer: int | None = None,
    exact_suffix: int = 2048,
    min_prompt: int = 4096,
    mode: str = "moe-skip",
) -> KVAPrefillPlan:
    """Determine whether KVA late-layer MoE-skip prefill should activate and its exact split."""
    n_layers = int(profile.num_hidden_layers)
    # Strata verified split=36/48 (= 75% exact, top 25% late layers approximated) as clean quality knee!
    default_split = max(1, (n_layers * 3) // 4)
    eff_split = default_split if split_layer is None else max(1, min(n_layers, int(split_layer)))
    eff_suffix = max(0, int(exact_suffix))
    p_len = max(0, int(prompt_tokens))

    if not is_cold_read:
        return KVAPrefillPlan(False, "warm continuation (start_pos > 0)", eff_split, n_layers, eff_suffix, 0, p_len, "exact")
    if has_images:
        return KVAPrefillPlan(False, "multimodal image prompt", eff_split, n_layers, eff_suffix, 0, p_len, "exact")
    if eff_split >= n_layers:
        return KVAPrefillPlan(False, "split_layer >= num_layers", eff_split, n_layers, eff_suffix, 0, p_len, "exact")
    if p_len < int(min_prompt):
        return KVAPrefillPlan(False, f"prompt < min_prompt ({min_prompt})", eff_split, n_layers, eff_suffix, 0, p_len, "exact")
    if p_len <= eff_suffix + 64:
        return KVAPrefillPlan(False, f"prompt <= exact_suffix + 64 ({eff_suffix + 64})", eff_split, n_layers, eff_suffix, 0, p_len, "exact")

    approx_prefix = p_len - eff_suffix
    return KVAPrefillPlan(
        enabled=True,
        reason="ok",
        split_layer=eff_split,
        total_layers=n_layers,
        exact_suffix=eff_suffix,
        approx_prefix_tokens=approx_prefix,
        prompt_tokens=p_len,
        mode=mode,
    )


class _ZeroMLPProxy(nn.Module):
    """Non-destructive zero-output proxy that skips late-layer MoE/MLP compute during KVA prefix chunks."""

    def __init__(self, orig_mlp: nn.Module) -> None:
        super().__init__()
        self.orig_mlp = orig_mlp
        self.active_skip: bool = True
        self.skipped_calls: int = 0

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if self.active_skip:
            self.skipped_calls += 1
            return torch.zeros_like(hidden_states)
        return self.orig_mlp(hidden_states, *args, **kwargs)


@contextmanager
def kva_prefill_context(
    model: nn.Module,
    plan: KVAPrefillPlan,
) -> Iterator[dict[int, _ZeroMLPProxy]]:
    """Temporarily wrap late-layer `mlp` modules (`>= plan.split_layer`) for KVA `moe-skip` prefix chunks.

    During the prefix chunks `[0 .. plan.approx_prefix_tokens)`, late-layer Attention/GDN states are
    built normally while late-layer MoE/MLP compute (and expert PCIe/CPU transfers) are skipped.
    Always restores every original `mlp` module cleanly on exit (100% reversible, 100% frozen weights).
    """
    if not plan.enabled:
        yield {}
        return

    from photon_r.retrofit.hf_proxy import locate_decoder_layers

    layers = locate_decoder_layers(model)
    originals: list[tuple[Any, str, nn.Module]] = []
    proxies: dict[int, _ZeroMLPProxy] = {}
    try:
        for lid in range(plan.split_layer, min(len(layers), plan.total_layers)):
            layer = layers[lid]
            for attr in ("mlp", "feed_forward", "block_sparse_moe"):
                if hasattr(layer, attr) and isinstance(getattr(layer, attr), nn.Module):
                    orig = getattr(layer, attr)
                    proxy = _ZeroMLPProxy(orig)
                    setattr(layer, attr, proxy)
                    originals.append((layer, attr, orig))
                    proxies[lid] = proxy
                    break
        yield proxies
    finally:
        for layer, attr, orig in originals:
            setattr(layer, attr, orig)

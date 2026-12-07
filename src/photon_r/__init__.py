"""PHOTON-R: Mathematically audited hierarchical Transformer retrofit & long-context engine."""

from photon_r.retrofit.config import (
    EngineBudget,
    ModelProfile,
    RetrofitConfig,
    deepseek_v41_profile,
    qwen3_4b_profile,
    qwen35_4b_profile,
)

__all__ = [
    "EngineBudget",
    "ModelProfile",
    "RetrofitConfig",
    "qwen35_4b_profile",
    "qwen3_4b_profile",
    "deepseek_v41_profile",
]

"""PHOTON-R: Mathematically audited hierarchical Transformer retrofit & long-context engine."""

__version__ = "0.9.0"

from photon_r.retrofit.config import (
    EngineBudget,
    LoopedLayerSchedule,
    ModelProfile,
    MoEProfile,
    RetrofitConfig,
    deepseek_v41_profile,
    inkling_2_mini_profile,
    qwen3_4b_profile,
    qwen35_4b_profile,
    qwen38_fn_profile,
)

__all__ = [
    "__version__",
    "EngineBudget",
    "LoopedLayerSchedule",
    "ModelProfile",
    "MoEProfile",
    "RetrofitConfig",
    "qwen35_4b_profile",
    "qwen38_fn_profile",
    "inkling_2_mini_profile",
    "qwen3_4b_profile",
    "deepseek_v41_profile",
]

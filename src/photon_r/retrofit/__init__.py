"""Non-destructive Hugging Face Transformer retrofit & audited calibration."""

from photon_r.retrofit.calibration import (
    SyntheticNeedle,
    WSDConfig,
    compute_query_weighted_svd,
    generate_synthetic_needles,
    wsd_learning_rate,
)
from photon_r.retrofit.config import (
    EngineBudget,
    ModelProfile,
    RetrofitConfig,
    deepseek_v41_profile,
    profile_from_hf_config,
    qwen3_4b_profile,
    qwen35_4b_profile,
)
from photon_r.retrofit.hf_proxy import (
    PhotonRetrofitHandle,
    attach_photon_r,
    detach_photon_r,
    locate_decoder_layers,
)

__all__ = [
    "ModelProfile",
    "RetrofitConfig",
    "EngineBudget",
    "qwen35_4b_profile",
    "qwen3_4b_profile",
    "deepseek_v41_profile",
    "profile_from_hf_config",
    "PhotonRetrofitHandle",
    "locate_decoder_layers",
    "attach_photon_r",
    "detach_photon_r",
    "WSDConfig",
    "wsd_learning_rate",
    "compute_query_weighted_svd",
    "SyntheticNeedle",
    "generate_synthetic_needles",
]

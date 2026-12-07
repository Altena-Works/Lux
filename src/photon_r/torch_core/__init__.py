"""PyTorch implementations of PHOTON-R mathematically audited modules."""

from photon_r.torch_core.adapter import PhotonAdapterBundle, PhotonLayerAdapter
from photon_r.torch_core.fast_deltanet import FastDeltaNetPrefillEngine, fast_deltanet_prefill
from photon_r.torch_core.phrase_drafter import FrozenTargetPhraseDrafter, PhraseTreeBatch
from photon_r.torch_core.ragged_kv import (
    TorchRaggedKVCache,
    merge_sparse_inclusion_exclusion_torch,
    ragged_attention_forward,
)
from photon_r.torch_core.rope_ops import (
    apply_dc_filter_torch,
    apply_rope_partial_torch,
    compose_relative_blocks_torch,
    compress_relative_phase_key_torch,
    dc_filter_matrix_torch,
    dirichlet_kernel_torch,
    reconstruct_separated_dc_dot_torch,
    yarn_frequencies_torch,
)
from photon_r.torch_core.t2mlr_torch import TorchT2MLRBridge

__all__ = [
    "yarn_frequencies_torch",
    "dirichlet_kernel_torch",
    "apply_rope_partial_torch",
    "compress_relative_phase_key_torch",
    "compose_relative_blocks_torch",
    "dc_filter_matrix_torch",
    "apply_dc_filter_torch",
    "reconstruct_separated_dc_dot_torch",
    "PhotonLayerAdapter",
    "PhotonAdapterBundle",
    "TorchRaggedKVCache",
    "ragged_attention_forward",
    "merge_sparse_inclusion_exclusion_torch",
    "TorchT2MLRBridge",
    "FrozenTargetPhraseDrafter",
    "PhraseTreeBatch",
    "FastDeltaNetPrefillEngine",
    "fast_deltanet_prefill",
]

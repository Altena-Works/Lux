"""Core mathematically audited primitives of PHOTON-R."""

from photon_r.core.byte_engram import ByteEngramIndex, poly_hash_utf8
from photon_r.core.convex_guard import (
    audit_breaker_margin,
    compress_key_convex_post_rope,
    compress_mla_joint_convex,
)
from photon_r.core.dual_slot import DualSlotWeights, compute_dual_slot_weights, hard_one_peak_weights
from photon_r.core.inclusion_exclusion import (
    ResidualBlockState,
    merge_sparse_and_background_attention,
    subtract_selected_tokens_from_block,
)
from photon_r.core.rope_dc import (
    RoPESpec,
    apply_rope_partial,
    block_center_position,
    compose_relative_blocks,
    compress_relative_phase_key,
    dc_filter_matrix,
    dirichlet_kernel,
    reconstruct_separated_dc_dot,
    yarn_frequencies,
)
from photon_r.core.t2mlr import T2MLRBridgeFP32, sinkhorn_knopp
from photon_r.core.water_filling import WaterFillingAllocation, solve_water_filling

__all__ = [
    "DualSlotWeights",
    "compute_dual_slot_weights",
    "hard_one_peak_weights",
    "RoPESpec",
    "yarn_frequencies",
    "dirichlet_kernel",
    "apply_rope_partial",
    "block_center_position",
    "compress_relative_phase_key",
    "compose_relative_blocks",
    "dc_filter_matrix",
    "reconstruct_separated_dc_dot",
    "compress_key_convex_post_rope",
    "compress_mla_joint_convex",
    "audit_breaker_margin",
    "ByteEngramIndex",
    "poly_hash_utf8",
    "WaterFillingAllocation",
    "solve_water_filling",
    "T2MLRBridgeFP32",
    "sinkhorn_knopp",
    "ResidualBlockState",
    "subtract_selected_tokens_from_block",
    "merge_sparse_and_background_attention",
]

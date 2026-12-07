"""PHOTON-R Anti-Collapse Runtime Engine components."""

from photon_r.engine.attention_ref import (
    full_kv_attention_reference,
    ragged_photon_attention_reference,
)
from photon_r.engine.page_table import (
    TIER_COARSE_16,
    TIER_MID_4,
    TIER_RAW,
    TIER_ULTRA_64,
    CompressedBlockRecord,
    RaggedKVPageTable,
    pack_page_descriptor,
    unpack_page_descriptor,
)

__all__ = [
    "TIER_RAW",
    "TIER_MID_4",
    "TIER_COARSE_16",
    "TIER_ULTRA_64",
    "pack_page_descriptor",
    "unpack_page_descriptor",
    "CompressedBlockRecord",
    "RaggedKVPageTable",
    "full_kv_attention_reference",
    "ragged_photon_attention_reference",
]

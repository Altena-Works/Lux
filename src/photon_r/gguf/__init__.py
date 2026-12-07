"""GGUF v2/v3 binary codec and Dual-Mode PHOTON-R GGUF Engine (Real-Time View & Update/Convert)."""

from photon_r.gguf.codec import (
    GGUFHeader,
    GGUFShardInfo,
    GGUFTensorInfo,
    GGUFTensorLocation,
    ShardedGGUFIndex,
    read_gguf_header,
    read_sharded_gguf_index,
    resolve_gguf_shards,
    write_photon_sidecar_gguf,
    write_updated_gguf,
)
from photon_r.gguf.engine import (
    GGUFPhotonPlan,
    OnlineDCTracker,
    PhotonGGUFEngine,
    profile_from_gguf,
)

__all__ = [
    "GGUFHeader",
    "GGUFShardInfo",
    "GGUFTensorInfo",
    "GGUFTensorLocation",
    "ShardedGGUFIndex",
    "read_gguf_header",
    "read_sharded_gguf_index",
    "resolve_gguf_shards",
    "write_photon_sidecar_gguf",
    "write_updated_gguf",
    "profile_from_gguf",
    "OnlineDCTracker",
    "GGUFPhotonPlan",
    "PhotonGGUFEngine",
]

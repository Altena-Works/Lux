"""Lux v0.6 Ultra-Giant Model Engine Suite (Strata / Sync-Strata / ExStrata Essences).

Integrates five production-proven ultra-giant MoE / DeepSeek-class systems techniques
orthogonally with Lux's 100%-frozen hierarchical KV engine:
  1. Adaptive Disjoint Hot-Expert VRAM Cache + MoE Tail-Skip (`expert_cache.py`)
  2. Late-Layer State-Only Cold Prefill (`KVA`, `kva_prefill.py`)
  3. Asymmetric `k8v4` KV Quantization + Dual-Stream Async KV Prefetch + Turn-Boundary Cache (`kv_quant_stream.py`)
  4. ExStrata `epsilon_A` Logit/KL Parity Gate + Auto VRAM/RAM/NVMe Hardware Planner (`exstrata_gate.py`)
"""

from photon_r.giant.expert_cache import (
    AdaptiveExpertCache,
    DisjointExpertOwnershipGuard,
    TailSkipStats,
    apply_moe_tail_skip,
)
from photon_r.giant.kva_prefill import (
    KVAPrefillPlan,
    kva_prefill_context,
    plan_kva_prefill,
)
from photon_r.giant.kv_quant_stream import (
    AsyncKVPrefetcher,
    MessageBoundaryCache,
    QuantizedKVBlock,
    dequantize_k8v4,
    quantize_k8v4,
)
from photon_r.giant.exstrata_gate import (
    ExStrataGateReport,
    GiantHardwarePlan,
    compute_ngram_repetition,
    evaluate_exstrata_gate,
    plan_giant_hardware_budget,
)
from photon_r.giant.sleep_consolidator import (
    EpisodicReplayBuffer,
    EpisodicTrace,
    SleepConsolidationReport,
    SleepTimeConsolidator,
    compute_co_refresh_attention_shift_surprise,
)

__all__ = [
    "AdaptiveExpertCache",
    "AsyncKVPrefetcher",
    "DisjointExpertOwnershipGuard",
    "EpisodicReplayBuffer",
    "EpisodicTrace",
    "ExStrataGateReport",
    "GiantHardwarePlan",
    "KVAPrefillPlan",
    "MessageBoundaryCache",
    "QuantizedKVBlock",
    "SleepConsolidationReport",
    "SleepTimeConsolidator",
    "TailSkipStats",
    "apply_moe_tail_skip",
    "compute_co_refresh_attention_shift_surprise",
    "compute_ngram_repetition",
    "dequantize_k8v4",
    "evaluate_exstrata_gate",
    "kva_prefill_context",
    "plan_giant_hardware_budget",
    "plan_kva_prefill",
    "quantize_k8v4",
]

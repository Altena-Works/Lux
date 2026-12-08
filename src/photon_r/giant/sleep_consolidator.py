"""Offline Idle-Time Continual Adapter Consolidation for Lux v0.8.

Note on terminology:
  Inspired by the awake/idle timing separation of "Sleep-time Compute" (arXiv:2504.13171),
  note that arXiv:2504.13171 rewrites natural-language context without modifying weights, whereas
  `SleepTimeConsolidator` performs offline continual distillation of the tiny (~0.5 MB) Lux
  adapter weights while keeping 100% of base Transformer weights frozen.

Architecture:
  1. Awake / Online Serving (Stateless HBM Base Weights):
     - Base weights stay 100% frozen and shared across concurrent streams.
     - High-surprise turns (elevated entropy or Co-Refresh attention shift) are logged into
       `EpisodicReplayBuffer` with zero online weight mutation.
  2. Offline Idle-Time Consolidation (`SleepTimeConsolidator.consolidate_sleep_cycle`):
     - Replays top-surprise episodic traces mixed with an anchor replay set through
       `PhotonCalibrator.calibrate_v07_stage2_distill(...)` to update the ~0.5 MB adapter,
       guarded by an automatic pre-sleep weight rollback on anchor regression.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence
import torch

from photon_r.retrofit.calibration import WSDConfig
from photon_r.retrofit.config import ModelProfile

if TYPE_CHECKING:
    from photon_r.retrofit.trainer import PhotonCalibrator, Stage2DistillReport


@dataclass(frozen=True)
class EpisodicTrace:
    """Compact daytime episodic memory record captured during stateless online serving."""

    trace_id: str
    token_ids: tuple[int, ...]
    surprise_score: float  # Higher = stronger entropy / circuit-breaker / Co-Refresh rescue signal
    rescued_blocks: int = 0
    domain_tag: str = "general"


@dataclass
class SleepConsolidationReport:
    """Audit report returned by an offline Sleep-Time Consolidation cycle."""

    traces_replayed: int
    anchor_batches_mixed: int
    mean_replay_surprise: float
    distill_report: Stage2DistillReport
    anchor_kl_before: float
    anchor_kl_after: float
    forgetting_guard_passed: bool
    rolled_back: bool = False
    saved_adapter_path: str | None = None


def compute_co_refresh_attention_shift_surprise(
    logits_compressed: torch.Tensor,
    logits_refreshed: torch.Tensor,
    *,
    far_mass: float = 1.0,
    far_mass_threshold: float = 0.05,
    top_k: int = 256,
) -> float:
    """Carbon-contract Surprise metric: Co-Refresh Attention-Shift KL gated by far-context mass.

    Computes `KL(p_refreshed || p_compressed) * 1[far_mass > far_mass_threshold]` over the
    Top-K support of `logits_refreshed` in FP32. Unlike raw next-token entropy H(p_t), this
    measures strictly how much the compressed KV representation disagreed with Tier-0 truth!
    """
    if float(far_mass) <= float(far_mass_threshold):
        return 0.0
    import torch.nn.functional as F

    lc = logits_compressed.detach().to(torch.float32)
    lr = logits_refreshed.detach().to(torch.float32)
    while lc.ndim > 2:
        lc = lc.reshape(-1, lc.shape[-1])
        lr = lr.reshape(-1, lr.shape[-1])
    if lc.ndim == 1:
        lc = lc.unsqueeze(0)
        lr = lr.unsqueeze(0)
    k = min(int(top_k), int(lr.shape[-1]))
    rv, ri = torch.topk(lr, k=k, dim=-1)
    cv = torch.gather(lc, dim=-1, index=ri)
    kl = F.kl_div(
        F.log_softmax(cv, dim=-1),
        F.softmax(rv, dim=-1),
        reduction="batchmean",
    )
    return max(0.0, float(kl.item()))


class EpisodicReplayBuffer:
    """Bounded priority buffer of high-surprise daytime episodic traces (zero online weight mutation)."""

    def __init__(self, max_traces: int = 128, min_surprise_threshold: float = 0.0) -> None:
        self.max_traces = max(1, int(max_traces))
        self.min_surprise_threshold = float(min_surprise_threshold)
        self._traces: list[EpisodicTrace] = []

    def __len__(self) -> int:
        return len(self._traces)

    def record_trace(
        self,
        trace_id: str,
        token_ids: Sequence[int],
        *,
        surprise_score: float,
        rescued_blocks: int = 0,
        domain_tag: str = "general",
    ) -> bool:
        """Record a daytime episodic trace if its surprise meets threshold; evicts lowest-surprise when full."""
        if float(surprise_score) < self.min_surprise_threshold or len(token_ids) < 16:
            return False
        rec = EpisodicTrace(
            trace_id=str(trace_id),
            token_ids=tuple(int(t) for t in token_ids),
            surprise_score=float(surprise_score),
            rescued_blocks=int(rescued_blocks),
            domain_tag=str(domain_tag),
        )
        self._traces.append(rec)
        if len(self._traces) > self.max_traces:
            # Keep highest-surprise episodic memories (bounded O(1) memory footprint)
            self._traces.sort(key=lambda r: r.surprise_score, reverse=True)
            self._traces = self._traces[: self.max_traces]
        return True

    def sample_top_surprise(self, k: int = 8) -> list[EpisodicTrace]:
        """Return top-`k` highest-surprise daytime traces for offline sleep-time replay."""
        ordered = sorted(self._traces, key=lambda r: r.surprise_score, reverse=True)
        return ordered[: max(1, int(k))]

    def clear(self) -> None:
        self._traces.clear()


class SleepTimeConsolidator:
    """Offline Sleep-Time Compute engine consolidating episodic traces into a ~0.45 MB Lux adapter.

    Preserves 100% frozen shared base weights (full Continuous Batching GEMM during daytime serving)
    and guards against catastrophic forgetting by mixing general-domain anchor batches and verifying
    anchor KL before/after consolidation.
    """

    def __init__(
        self,
        model: Any,
        profile: ModelProfile,
        *,
        calibrator: PhotonCalibrator | None = None,
        bottleneck_dim: int = 64,
        lora_rank: int = 8,
    ) -> None:
        self.model = model
        self.profile = profile
        if calibrator is not None:
            self.calibrator = calibrator
        else:
            from photon_r.retrofit.trainer import PhotonCalibrator as _Cal

            self.calibrator = _Cal(model, profile, bottleneck_dim=bottleneck_dim, lora_rank=lora_rank)

    @staticmethod
    def _build_fixed_len_batches(
        traces: Sequence[EpisodicTrace],
        *,
        seq_len: int,
        device: torch.device,
    ) -> list[torch.Tensor]:
        batches: list[torch.Tensor] = []
        for tr in traces:
            ids = list(tr.token_ids)
            if len(ids) >= seq_len:
                use = ids[:seq_len]
            else:
                # Repeat cleanly if short trace (unit tests / short spans)
                reps = (seq_len + len(ids) - 1) // len(ids)
                use = (ids * reps)[:seq_len]
            batches.append(torch.tensor([use], device=device, dtype=torch.long))
        return batches

    @torch.no_grad()
    def _eval_anchor_kl(
        self,
        anchor_batches: Sequence[torch.Tensor],
        *,
        block_size: int,
        sink_tokens: int,
        recent_window_tokens: int,
    ) -> float:
        """Measure compressed-vs-full teacher KL on general-domain anchor batches (forgetting guard)."""
        if not anchor_batches:
            return 0.0
        import torch.nn.functional as F
        from photon_r.retrofit.config import RetrofitConfig
        from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r
        from photon_r.torch_core.ragged_kv import TorchRaggedKVCache
        from photon_r.engine.runtime import _forward_compact_outputs, _supports_kwarg

        dev = anchor_batches[0].device
        kls: list[float] = []

        # Full-KV teacher logits
        t_logits_list: list[torch.Tensor] = []
        for b in anchor_batches:
            pos = torch.arange(b.shape[1], device=dev, dtype=torch.long).unsqueeze(0)
            try:
                t_out = self.model(b, position_ids=pos, use_cache=False)
            except TypeError:
                t_out = self.model(b, position_ids=pos)
            t_logits_list.append(t_out.logits.detach().to(dtype=torch.float32))

        rcfg = RetrofitConfig(
            bypass_below_tokens=0,
            tier2_block_size=block_size,
            tier2_dual_slot=True,
            sink_tokens=sink_tokens,
            recent_window_tokens=recent_window_tokens,
            enable_t2mlr_bridge=False,
        )
        handle = attach_photon_r(
            self.model, profile=self.profile, adapters=self.calibrator.adapters, retrofit_config=rcfg, freeze_base=True
        )
        for p in handle.proxies.values():
            p.force_photon = True
        try:
            for b, t_full in zip(anchor_batches, t_logits_list):
                seq_len = int(b.shape[1])
                split = min(max(sink_tokens + block_size, seq_len // 2), max(1, seq_len - 2))
                cache = TorchRaggedKVCache(self.profile, self.calibrator.adapters, retrofit_config=rcfg)
                handle.bind_cache(cache)
                handle.reset_loop_cursors()

                hf_kw: dict[str, Any] = {}
                cfg_obj = getattr(self.model, "config", None)
                if cfg_obj is not None:
                    try:
                        from transformers import DynamicCache

                        text_cfg = getattr(cfg_obj, "text_config", cfg_obj)
                        hf_c = DynamicCache(config=text_cfg)
                        if _supports_kwarg(self.model.forward, "cache"):
                            hf_kw = {"cache": hf_c, "use_cache": True}
                        elif _supports_kwarg(self.model.forward, "past_key_values"):
                            hf_kw = {"past_key_values": hf_c, "use_cache": True}
                    except Exception:
                        hf_kw = {}

                p1 = torch.arange(0, split, device=dev, dtype=torch.long).unsqueeze(0)
                p2 = torch.arange(split, seq_len, device=dev, dtype=torch.long).unsqueeze(0)
                _forward_compact_outputs(
                    self.model, b[:, :split], p1, need_logits=False, need_hidden_states=False,
                    extra_kwargs=(hf_kw if hf_kw else None),
                )
                s_out = self.model(b[:, split:], position_ids=p2, **hf_kw) if hf_kw else self.model(b[:, split:], position_ids=p2)
                s_sl = s_out.logits[:, :-1, :].to(dtype=torch.float32)
                t_sl = t_full[:, split:-1, :]
                k_top = min(256, int(s_sl.shape[-1]))
                tv, ti = torch.topk(t_sl, k=k_top, dim=-1)
                sv = torch.gather(s_sl, dim=-1, index=ti)
                kl = float(
                    F.kl_div(
                        F.log_softmax(sv, dim=-1).reshape(-1, k_top),
                        F.softmax(tv, dim=-1).reshape(-1, k_top),
                        reduction="batchmean",
                    ).item()
                )
                kls.append(kl)
        finally:
            handle.bind_cache(None)
            detach_photon_r(handle)
        return float(sum(kls) / max(1, len(kls)))

    def consolidate_sleep_cycle(
        self,
        replay_buffer: EpisodicReplayBuffer,
        *,
        device: torch.device,
        anchor_batches: Sequence[torch.Tensor] = (),
        top_k_traces: int = 6,
        seq_len: int = 384,
        wsd_config: WSDConfig | None = None,
        block_size: int = 32,
        sink_tokens: int = 4,
        recent_window_tokens: int = 32,
        top_k_kl: int | None = 256,
        max_anchor_kl_regression: float = 0.05,
        episodic_weight: float = 0.25,
        anchor_weight: float = 1.5,
        warm_start: bool = True,
        save_path: str | Path | None = None,
    ) -> SleepConsolidationReport:
        """Run one offline Sleep-Time Consolidation cycle with Carbon forgetting-guard rollback.

        Balances episodic traces (`episodic_weight=0.25`) against general-domain anchor batches
        (`anchor_weight=1.5`) and snapshots adapter parameters before distillation; if
        `anchor_kl_after > anchor_kl_before + max_anchor_kl_regression`, automatically rolls back
        the adapter weights to their exact pre-sleep state and skips writing `save_path`!
        """
        traces = replay_buffer.sample_top_surprise(k=top_k_traces)
        if not traces:
            raise ValueError("EpisodicReplayBuffer is empty; record daytime traces before sleep consolidation.")

        ep_batches = self._build_fixed_len_batches(traces, seq_len=seq_len, device=device)
        anc_dev = [b.to(device) for b in anchor_batches]
        # Carbon anchor-weighted replay mix (default ratio anchor:episodic = 1.5 : 0.25 -> emphasize anchors!)
        mixed_batches: list[torch.Tensor] = list(ep_batches)
        if anc_dev:
            target_anc_ratio = float(anchor_weight) / max(1e-6, float(episodic_weight))
            anc_reps = max(1, min(4, int(round(target_anc_ratio * len(ep_batches) / max(1, len(anc_dev))))))
            for _ in range(anc_reps):
                mixed_batches.extend(anc_dev)

        kl_before = self._eval_anchor_kl(
            anc_dev, block_size=block_size, sink_tokens=sink_tokens, recent_window_tokens=recent_window_tokens
        )
        # Snapshot exact pre-sleep adapter parameters for automatic rollback if forgetting guard fails
        pre_sleep_state = {
            k: v.detach().cpu().clone() for k, v in self.calibrator.adapters.state_dict().items()
        }

        cfg = wsd_config if wsd_config is not None else WSDConfig(total_steps=20, peak_lr=8e-4, min_lr=5e-5)
        distill_rep = self.calibrator.calibrate_v07_stage2_distill(
            mixed_batches,
            wsd_config=cfg,
            block_size=block_size,
            sink_tokens=sink_tokens,
            recent_window_tokens=recent_window_tokens,
            kl_weight=1.0,
            ce_weight=0.15,
            top_k_kl=top_k_kl,
            ema_decay=0.90,
            plateau_patience=6,
            force_fresh=True,
            run_stage1_sweep=(not warm_start),
            reset_tier_bias=(not warm_start),
            save_path=None,
        )

        kl_after = self._eval_anchor_kl(
            anc_dev, block_size=block_size, sink_tokens=sink_tokens, recent_window_tokens=recent_window_tokens
        )
        forgetting_ok = (len(anc_dev) == 0) or (kl_after <= kl_before + float(max_anchor_kl_regression))
        rolled_back = False
        final_saved_path: str | None = None
        if not forgetting_ok:
            # Strict automatic rollback: NEVER allow catastrophic forgetting into production adapters!
            self.calibrator.adapters.load_state_dict(pre_sleep_state)
            rolled_back = True
        elif save_path is not None:
            saved_p = self.calibrator.adapters.save_safetensors(save_path)
            final_saved_path = str(saved_p)
        mean_surp = float(sum(t.surprise_score for t in traces) / len(traces))

        return SleepConsolidationReport(
            traces_replayed=len(traces),
            anchor_batches_mixed=len(anc_dev),
            mean_replay_surprise=mean_surp,
            distill_report=distill_rep,
            anchor_kl_before=kl_before,
            anchor_kl_after=kl_after,
            forgetting_guard_passed=forgetting_ok,
            rolled_back=rolled_back,
            saved_adapter_path=final_saved_path,
        )

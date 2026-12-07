"""PyTorch FP32 Sinkhorn Hyper-Connection T2MLR Bridge (chunk-boundary compatible)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn


def sinkhorn_knopp_torch(
    logits: torch.Tensor,
    iters: int = 30,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Differentiable Sinkhorn-Knopp projection onto Birkhoff polytope (||M||_2 <= 1)."""
    x = logits.to(torch.float32)
    m = torch.exp(x - torch.max(x)) + eps
    for _ in range(iters):
        m = m / torch.clamp(m.sum(dim=-1, keepdim=True), min=eps)
        m = m / torch.clamp(m.sum(dim=-2, keepdim=True), min=eps)
    return m


class TorchT2MLRBridge(nn.Module):
    """FP32 pre-RMSNorm Sinkhorn multi-timescale T2MLR temporal state bridge.

    - Strictly FP32 state and decays (avoids BF16 freeze at H_k >= 128).
    - Gate bias initialized at -7.0 (near-identity mapping at calibration start).
    - Designed for chunk-boundary updates so Phrase Speculative Decoding verifies in 1 pass.
    """

    def __init__(
        self,
        hidden_size: int,
        num_streams: int = 4,
        h_min: float = 8.0,
        h_max: float = 4096.0,
        sinkhorn_iters: int = 30,
        gate_bias_init: float = -7.0,
        bottleneck: int = 128,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_streams = int(num_streams)
        self.sinkhorn_iters = int(sinkhorn_iters)

        # Log-spaced constant-Q horizons in FP32
        if num_streams == 1:
            horizons = torch.tensor([math.sqrt(h_min * h_max)], dtype=torch.float64)
        else:
            exps = torch.linspace(0.0, 1.0, num_streams, dtype=torch.float64)
            horizons = h_min * ((h_max / h_min) ** exps)
        betas = torch.exp(-1.0 / horizons).to(torch.float32)
        self.register_buffer("betas", betas)
        self.register_buffer("input_scales", (1.0 - betas).to(torch.float32))

        # Low-rank projections keep parameter overhead tiny (< 0.1% of base model)
        self.in_down = nn.Linear(hidden_size, bottleneck, bias=False, dtype=torch.float32)
        self.in_up = nn.Linear(bottleneck, hidden_size, bias=False, dtype=torch.float32)
        self.fuse_down = nn.Linear(hidden_size, bottleneck, bias=False, dtype=torch.float32)
        self.fuse_up = nn.Linear(bottleneck, hidden_size, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.fuse_up.weight)

        self.mix_logits = nn.Parameter(torch.eye(num_streams, dtype=torch.float32) * 4.0)
        self.gate_proj = nn.Linear(hidden_size * 2, 1, dtype=torch.float32)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, float(gate_bias_init))

        self._state: torch.Tensor | None = None

    def reset_state(self, batch_size: int = 1, device: torch.device | str = "cpu") -> None:
        self._state = torch.zeros(batch_size, self.hidden_size, self.num_streams, device=device, dtype=torch.float32)

    @property
    def state(self) -> torch.Tensor | None:
        return self._state

    @staticmethod
    def _rms_norm_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        x32 = x.to(torch.float32)
        rms = torch.sqrt(torch.mean(x32 * x32, dim=-1, keepdim=True) + eps)
        return x32 / rms

    def update_chunk(self, h_end_summary: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Update FP32 state at chunk boundary. Returns (new_state, cosine_shift)."""
        h32 = h_end_summary.to(torch.float32)
        if h32.ndim == 3:
            h32 = h32.mean(dim=1)  # Pool across chunk tokens -> (B, D)
        bsz = h32.shape[0]
        if self._state is None or self._state.shape[0] != bsz or self._state.device != h32.device:
            self.reset_state(bsz, device=h32.device)
        assert self._state is not None

        prev_mean = self._state.mean(dim=-1)
        u_t = self._rms_norm_fp32(self.in_up(torch.nn.functional.silu(self.in_down(h32))))
        m_t = sinkhorn_knopp_torch(self.mix_logits, iters=self.sinkhorn_iters)
        a_t = m_t * self.betas.unsqueeze(0)  # (K, K) with ||A_t||_2 <= beta_max < 1
        new_state = torch.matmul(self._state, a_t) + u_t.unsqueeze(-1) * self.input_scales.view(1, 1, -1)
        self._state = new_state.detach() if not torch.is_grad_enabled() else new_state

        new_mean = new_state.mean(dim=-1)
        denom = torch.clamp(prev_mean.norm(dim=-1) * new_mean.norm(dim=-1), min=1e-7)
        cos_sim = torch.sum(prev_mean * new_mean, dim=-1) / denom
        shift = float(torch.mean(1.0 - cos_sim).item()) if prev_mean.norm().item() > 1e-6 else 0.0
        return new_state, shift

    def inject(self, h_start: torch.Tensor) -> torch.Tensor:
        """Inject gated temporal state into h_start (B, S, D) without changing base dtype."""
        if self._state is None:
            return h_start
        h32 = h_start.to(torch.float32)
        pooled = self._state.mean(dim=-1).unsqueeze(1).expand_as(h32)  # (B, S, D)
        gate = torch.sigmoid(self.gate_proj(torch.cat([h32, pooled], dim=-1)))
        delta = self.fuse_up(torch.nn.functional.silu(self.fuse_down(pooled)))
        return (h32 + gate * delta).to(h_start.dtype)

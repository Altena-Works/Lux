"""FP32 Pre-RMSNorm Sinkhorn Hyper-Connection T2MLR Bridge.

Stability design for long-horizon recurrent streams (T = 10^5..10^6 steps):
1. Strictly FP32 state & decay rates (BF16 7-bit mantissa rounds beta = exp(-1/H) to 1.0
   for H >= 512, freezing long-horizon decay).
2. Pre-RMSNorm on incoming hidden state BEFORE EMA mixing (prevents norm-spike amnesia and
   effective decay distortion from post-mixing RMSNorm).
3. Doubly-stochastic Sinkhorn-Knopp mixing matrix M_t (||M_t||_2 <= 1 in the limit; finite
   iterations leave a small residual tolerance) providing an approximately contractive
   quadratic Lyapunov energy V(S) = ||S||_F^2.
4. Log-spaced constant-Q horizons H_k in [H_min, H_max], beta_k = exp(-1 / H_k) < 1.
5. Gate bias initialized at -7.0 (near-identity mapping at start of calibration).
6. Chunk-boundary update mode for compatibility with chunked prefill / speculative decode.
"""

from __future__ import annotations

import math
import numpy as np


def sinkhorn_knopp(
    logits: np.ndarray,
    iters: int = 50,
    eps: float = 1e-12,
    tol: float = 1e-7,
) -> np.ndarray:
    """Project (K, K) real logits onto the Birkhoff polytope (approximately doubly stochastic up to `tol`)."""
    x = np.asarray(logits, dtype=np.float64)
    shifted = x - np.max(x)
    m = np.exp(shifted) + eps
    for _ in range(iters):
        m = m / np.maximum(np.sum(m, axis=-1, keepdims=True), eps)
        m = m / np.maximum(np.sum(m, axis=-2, keepdims=True), eps)
        err = max(
            float(np.max(np.abs(np.sum(m, axis=-1) - 1.0))),
            float(np.max(np.abs(np.sum(m, axis=-2) - 1.0))),
        )
        if err <= tol:
            break
    return m.astype(np.float32)


def log_spaced_decays(num_streams: int, h_min: float = 8.0, h_max: float = 4096.0) -> np.ndarray:
    """Compute FP32 log-spaced decay rates beta_k = exp(-1 / H_k) for constant-Q horizons."""
    if num_streams < 1:
        raise ValueError(f"num_streams must be >= 1, got {num_streams}")
    if num_streams == 1:
        horizons = np.array([math.sqrt(h_min * h_max)], dtype=np.float64)
    else:
        exponents = np.linspace(0.0, 1.0, num_streams, dtype=np.float64)
        horizons = h_min * ((h_max / h_min) ** exponents)
    betas = np.exp(-1.0 / horizons)
    return betas.astype(np.float32)


def _rms_norm_fp32(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    rms = np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps))
    return x32 / rms


class T2MLRBridgeFP32:
    """FP32 multi-stream temporal middle-layer recurrence bridge with Lyapunov stability."""

    def __init__(
        self,
        hidden_size: int,
        num_streams: int = 4,
        h_min: float = 8.0,
        h_max: float = 4096.0,
        sinkhorn_iters: int = 50,
        gate_bias_init: float = -7.0,
        seed: int = 0,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.num_streams = int(num_streams)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.betas = log_spaced_decays(num_streams, h_min=h_min, h_max=h_max)  # (K,) fp32
        self.input_scales = (1.0 - self.betas).astype(np.float32)  # (K,) fp32

        rng = np.random.default_rng(seed)
        # Small orthogonal-like projections for deterministic reference tests
        scale = 1.0 / math.sqrt(hidden_size)
        self.w_in = (rng.standard_normal((hidden_size, hidden_size)) * scale).astype(np.float32)
        self.w_fuse = (rng.standard_normal((hidden_size, hidden_size)) * scale).astype(np.float32)
        self.w_mix_logits = np.eye(num_streams, dtype=np.float32) * 4.0
        self.gate_bias = np.float32(gate_bias_init)
        self.reset()

    def reset(self) -> None:
        """Reset FP32 stream state S_t of shape (hidden_size, K)."""
        self.state = np.zeros((self.hidden_size, self.num_streams), dtype=np.float32)

    @property
    def max_beta(self) -> float:
        return float(np.max(self.betas))

    def mixing_matrix(self, delta_logits: np.ndarray | None = None) -> np.ndarray:
        """Return doubly stochastic M_t (K, K) with ||M_t||_2 <= 1."""
        logits = self.w_mix_logits if delta_logits is None else (self.w_mix_logits + delta_logits)
        return sinkhorn_knopp(logits, iters=self.sinkhorn_iters)

    def transition_matrix(self, delta_logits: np.ndarray | None = None) -> np.ndarray:
        """Return A_t = M_t @ diag(beta) satisfying ||A_t||_2 <= beta_max < 1."""
        m_t = self.mixing_matrix(delta_logits)
        return (m_t * self.betas[None, :]).astype(np.float32)

    def update(
        self,
        h_end: np.ndarray,
        delta_mix_logits: np.ndarray | None = None,
    ) -> np.ndarray:
        """Update FP32 state S_t = S_{t-1} A_t + u_t b_t^T where u_t = RMSNorm(W_in h_end)."""
        h32 = np.asarray(h_end, dtype=np.float32)
        u_t = _rms_norm_fp32(h32 @ self.w_in)  # ||u_t||_2 == sqrt(hidden_size)
        a_t = self.transition_matrix(delta_mix_logits)
        self.state = (self.state @ a_t + np.outer(u_t, self.input_scales)).astype(np.float32)
        return self.state

    def inject(self, h_start: np.ndarray) -> np.ndarray:
        """Inject gated temporal state into h_start (starts near identity when gate_bias=-7.0)."""
        h32 = np.asarray(h_start, dtype=np.float32)
        pooled = np.mean(self.state, axis=-1)  # (hidden_size,)
        gate = np.float32(1.0 / (1.0 + math.exp(-float(self.gate_bias))))
        return h32 + gate * (pooled @ self.w_fuse)

    def theoretical_state_norm_bound(self) -> float:
        """Lyapunov Frobenius norm ceiling: ||b||_2 * sqrt(d) / (1 - beta_max)."""
        u_max = math.sqrt(float(self.hidden_size))
        b_norm = float(np.linalg.norm(self.input_scales))
        return (b_norm * u_max) / (1.0 - self.max_beta)

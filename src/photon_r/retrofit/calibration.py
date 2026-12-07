"""Audited Stage-1/Stage-2 Calibration Primitives (WSD + 0.2x Output LR + Capacity Probe).

Implements Carbon Math Theorist corrections to Section 3.5:
1. Stage 1 (Query-Covariance Weighted SVD & Layer-wise Attention Output Reconstruction):
   Instead of isotropic residual-stream PCA-64, computes per-KV-head centroid mu_K and
   query-covariance weighted basis Sigma_Q^{1/2} (K - mu_K) so low-variance high-salience
   Needle directions aligned with frozen W_Q are preserved.
2. Stage 2 (Linger & Lose Dwell-Instability Prevention, arxiv-2609.32902):
   - WSD schedule (Warmup -> Stable -> 10% linear/cosine Cooldown) instead of naive cosine.
   - Separate 0.2x LR multiplier for output-projection heads (`Phrase Draft Head` output and
     `ChunkEnc` projection weights) to prevent unchecked norm growth on unpredictable facts.
3. Synthetic Multi-Needle Knowledge Capacity Probe (arxiv-2404.05405):
   Generates `(entity, attribute, value)` tuples with known entropy bits to monitor true
   Retained Knowledge Capacity during calibration rather than relying on validation loss alone.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class WSDConfig:
    """Warmup-Stable-Decay learning-rate schedule with 10% cooldown & output-head LR scaling."""

    total_steps: int
    peak_lr: float = 2e-4
    min_lr: float = 1e-5
    warmup_fraction: float = 0.05
    cooldown_fraction: float = 0.10
    output_head_lr_scale: float = 0.20

    def __post_init__(self) -> None:
        if self.total_steps < 10:
            raise ValueError(f"total_steps must be >= 10, got {self.total_steps}")
        if self.warmup_fraction + self.cooldown_fraction >= 1.0:
            raise ValueError("warmup_fraction + cooldown_fraction must be < 1.0")


def wsd_learning_rate(
    step: int,
    cfg: WSDConfig,
    *,
    is_output_head: bool = False,
) -> float:
    """Compute WSD learning rate at `step` in [0, total_steps]."""
    s = max(0, min(int(step), cfg.total_steps))
    warmup_steps = max(1, int(round(cfg.total_steps * cfg.warmup_fraction)))
    cooldown_steps = max(1, int(round(cfg.total_steps * cfg.cooldown_fraction)))
    decay_start = cfg.total_steps - cooldown_steps

    if s < warmup_steps:
        base = cfg.peak_lr * (float(s + 1) / float(warmup_steps))
    elif s <= decay_start:
        base = cfg.peak_lr
    else:
        progress = float(s - decay_start) / float(max(1, cooldown_steps))
        base = cfg.peak_lr + (cfg.min_lr - cfg.peak_lr) * progress

    return base * (cfg.output_head_lr_scale if is_output_head else 1.0)


def compute_query_weighted_svd(
    queries_pre: np.ndarray,
    keys_pre: np.ndarray,
    rank: int,
    reg_eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-KV-head centroid mu_K and exact Eckart-Young query-weighted biorthogonal factors.

    Minimizes expected attention dot-product error:
        E_q[ || (K - K_hat) q ||_2^2 ] = || (K - K_hat) Sigma_Q^{1/2} ||_F^2

    Returns:
        (mu_k (d,), encoder (d, r), decoder (d, r), singular_values (r,))
        satisfying encoder.T @ decoder == I_r and:
            k_hat = mu_k + ((k - mu_k) @ encoder) @ decoder.T
    """
    q = np.asarray(queries_pre, dtype=np.float64)
    k = np.asarray(keys_pre, dtype=np.float64)
    d = k.shape[-1]
    r = min(int(rank), d)

    mu_k = np.mean(k, axis=0)
    k_centered = k - mu_k[None, :]

    # Empirical second-moment matrix of queries: Sigma_Q = (1/N_q) Q^T Q + eps I
    sigma_q = (q.T @ q) / float(max(1, q.shape[0])) + reg_eps * np.eye(d, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(sigma_q)
    eigvals = np.maximum(eigvals, reg_eps)
    sqrt_sigma_q = (eigvecs * np.sqrt(eigvals)[None, :]) @ eigvecs.T
    inv_sqrt_sigma_q = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T

    # Weighted centered keys: Z = (K - mu_K) Sigma_Q^{1/2}
    z = k_centered @ sqrt_sigma_q
    _, s_vals, vt = np.linalg.svd(z, full_matrices=False)
    v_r = vt[:r].T  # (d, r), orthonormal columns
    encoder = sqrt_sigma_q @ v_r  # (d, r): projects keys onto query-salient coordinates
    decoder = inv_sqrt_sigma_q @ v_r  # (d, r): biorthogonal reconstruction (encoder.T @ decoder == I_r)
    return mu_k, encoder, decoder, s_vals[:r]


@dataclass(frozen=True)
class SyntheticNeedle:
    """Synthetic factual tuple (entity, attribute, value) with exact bit entropy."""

    entity: str
    attribute: str
    value: str
    sentence: str
    entropy_bits: float


def generate_synthetic_needles(
    num_needles: int,
    seed: int = 42,
    bilingual: bool = True,
) -> list[SyntheticNeedle]:
    """Generate unpredictable (entity, attribute, value) needles for Retained Capacity auditing."""
    rng = np.random.default_rng(seed)
    attrs = ["passcode", "vault_id", "checksum", "serial", "build_tag"]
    needles: list[SyntheticNeedle] = []
    # Each needle carries a 6-hex-char code (24 bits) + 4-digit pin (13.29 bits) -> ~37.3 bits
    bits_per_needle = 24.0 + math.log2(10000.0)

    for idx in range(num_needles):
        hex_code = f"{int(rng.integers(0, 1 << 24)):06X}"
        pin = f"{int(rng.integers(0, 10000)):04d}"
        attr = attrs[idx % len(attrs)]
        if bilingual and (idx % 2 == 1):
            entity = f"拠点-{idx:04d}-アルファ"
            value = f"JP-{hex_code}-{pin}"
            sent = f"記録: {entity} の {attr} は {value} である。"
        else:
            entity = f"NODE_{idx:04d}_SIGMA"
            value = f"ID-{hex_code}-{pin}"
            sent = f"Record: the {attr} for {entity} is {value}."
        needles.append(
            SyntheticNeedle(
                entity=entity,
                attribute=attr,
                value=value,
                sentence=sent,
                entropy_bits=bits_per_needle,
            )
        )
    return needles

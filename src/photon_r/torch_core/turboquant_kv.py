"""TurboQuant + 1-Bit QJL Unbiased Online Vector Quantization for KV Cache (Windows Pure PyTorch).

Implements the exact data-oblivious, training-free 3-stage pipeline from:
  - TurboQuant (Zandieh et al., arXiv:2504.19874, ICLR 2026):
      1. Haar-uniform random orthogonal rotation `R` (smears channel outliers into
         an isotropic unit-sphere Beta distribution `f_D(z) ~ (1 - z^2)^((D-3)/2)`).
      2. Optimal `(b-1)`-bit Lloyd-Max scalar quantization over the exact Beta PDF.
      3. 1-bit QJL residual correction (Zandieh et al., arXiv:2406.03482) restoring an
         EXACT unbiased inner-product estimator:
             <q, k> ≈ n_k <q_R, z_hat> + (sqrt(pi/2) / D) * ||r|| * <q_S, sign(S r_z)>
  - Values use `b`-bit rotated Lloyd-Max MSE quantization (un-rotated ONCE on the final
    weighted attention output `out = out_R @ R`, zero per-token un-rotation!).
  - Uses L1-cached 256-entry byte-level lookup tables (LUTs) + GQA-Folded tiled online
    softmax so Windows Zero-Triton PyTorch achieves high speed with O(1) scratch VRAM
    (zero `repeat_kv` explosion, zero DynamicCache 2x cat spikes).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch


# Cache exact Lloyd-Max codebooks per (head_dim, bits)
_LLOYD_MAX_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def compute_lloyd_max_beta_codebook(dim: int, bits: int, *, n_grid: int = 16384, n_iters: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 1D Lloyd-Max optimal centroids & midpoints for a coordinate on S^{dim-1}.

    A coordinate `z` of a Haar-uniform unit vector in R^dim has exact PDF:
        f_D(z) ∝ (1 - z^2)^((dim - 3) / 2)   for z in (-1, 1)
    Returns `(centroids[2^bits], thresholds[2^bits - 1])` in float64.
    """
    key = (int(dim), int(bits))
    if key in _LLOYD_MAX_CACHE:
        return _LLOYD_MAX_CACHE[key]

    n_levels = 1 << int(bits)
    # Quadrature over [-lim, lim] where PDF has virtually 100% mass (sigma = 1/sqrt(dim))
    sigma = 1.0 / math.sqrt(float(dim))
    lim = min(0.999999, 6.5 * sigma)
    xs = np.linspace(-lim, lim, n_grid, dtype=np.float64)
    log_w = 0.5 * float(dim - 3) * np.log(np.clip(1.0 - xs * xs, 1e-30, 1.0))
    log_w -= log_w.max()
    pdf = np.exp(log_w)
    pdf /= pdf.sum()
    cdf = np.cumsum(pdf)

    # Quantile initialization
    q_pts = (np.arange(n_levels, dtype=np.float64) + 0.5) / float(n_levels)
    centroids = np.interp(q_pts, cdf, xs)

    for _ in range(n_iters):
        thresholds = 0.5 * (centroids[:-1] + centroids[1:])
        edges = np.concatenate(([-1.0], thresholds, [1.0]))
        new_c = centroids.copy()
        for k in range(n_levels):
            mask = (xs >= edges[k]) & (xs < edges[k + 1])
            w = pdf[mask]
            w_sum = float(w.sum())
            if w_sum > 1e-18:
                new_c[k] = float((xs[mask] * w).sum() / w_sum)
        if float(np.max(np.abs(new_c - centroids))) < 1e-12:
            centroids = new_c
            break
        centroids = new_c

    # Enforce exact symmetry around 0
    centroids = 0.5 * (centroids - centroids[::-1])
    thresholds = 0.5 * (centroids[:-1] + centroids[1:])
    _LLOYD_MAX_CACHE[key] = (centroids, thresholds)
    return centroids, thresholds


def build_seeded_rotation_and_qjl(
    dim: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 20260419,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Haar-uniform random orthogonal rotation R (D, D) and i.i.d. Gaussian QJL matrix S (D, D)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(dim) * 131)
    g_r = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
    q_mat, r_mat = torch.linalg.qr(g_r)
    signs = torch.sign(torch.diag(r_mat))
    signs[signs == 0] = 1.0
    r_orth = (q_mat * signs.unsqueeze(0)).contiguous()  # Exact R @ R^T = I
    s_gauss = torch.randn((dim, dim), generator=gen, dtype=torch.float32).contiguous()
    return r_orth.to(device=device, dtype=dtype), s_gauss.to(device=device, dtype=dtype)


class TurboQuantCodec:
    """Fast Pure-PyTorch L1-LUT TurboQuant + 1-bit QJL codec for a given head_dim & bit preset.

    Supported presets (`fmt`):
      - `"tq4_mse_v4"` (4.0b K = 4b MSE no QJL, 4.0b V = 4b MSE): ~4.0x vs BF16, 1 GEMM/tile (4b MSE vs 3b+1b QJL ablation).
      - `"tq4_v4"` (4.0b K = 3b MSE + 1b QJL, 4.0b V = 4b MSE): ~3.91x vs BF16, unbiased IP.
      - `"tq3_v4"` (3.0b K = 2b MSE + 1b QJL, 4.0b V = 4b MSE): ~4.45x vs BF16, exact 3.5b avg.
      - `"tq3_v2"` (3.0b K = 2b MSE + 1b QJL, 2.0b V = 2b MSE): ~6.17x vs BF16, 2.5b avg.
      - `"tq4_v4_noqjl"` (ablation: 3b MSE K without QJL + 4b V) for QJL ablation proofs.
    """

    def __init__(
        self,
        dim: int,
        *,
        fmt: str = "tq4_v4",
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        seed: int = 20260419,
    ) -> None:
        if fmt not in ("tq4_mse_v4", "tq4_v4", "tq3_v4", "tq3_v2", "tq4_v4_noqjl"):
            raise ValueError(f"Unsupported TurboQuant preset: {fmt!r}")
        if int(dim) <= 0 or int(dim) % 8 != 0:
            raise ValueError(f"TurboQuantCodec requires dim > 0 divisible by 8, got {dim}")
        self.dim = int(dim)
        self.fmt = fmt
        self.device = torch.device(device)
        self.dtype = dtype
        self.use_qjl = fmt not in ("tq4_mse_v4", "tq4_v4_noqjl")
        self.k_mse_bits = 4 if fmt == "tq4_mse_v4" else (3 if fmt in ("tq4_v4", "tq4_v4_noqjl") else 2)
        self.v_mse_bits = 2 if fmt == "tq3_v2" else 4

        r_mat, s_mat = build_seeded_rotation_and_qjl(self.dim, device=self.device, dtype=dtype, seed=seed)
        self.R = r_mat          # (D, D) orthogonal
        self.R_T = r_mat.t().contiguous()
        self.S = s_mat          # (D, D) i.i.d. N(0, 1)
        self.S_T = s_mat.t().contiguous()
        self.qjl_const = math.sqrt(math.pi / 2.0) / float(self.dim)

        c_k, t_k = compute_lloyd_max_beta_codebook(self.dim, self.k_mse_bits)
        c_v, t_v = compute_lloyd_max_beta_codebook(self.dim, self.v_mse_bits)
        self.c_k = torch.tensor(c_k, device=self.device, dtype=dtype)
        self.t_k = torch.tensor(t_k, device=self.device, dtype=torch.float32)
        self.c_v = torch.tensor(c_v, device=self.device, dtype=dtype)
        self.t_v = torch.tensor(t_v, device=self.device, dtype=torch.float32)

        # Build L1-cached 256-entry byte-unpack LUTs (ZERO bit-shifts during decode!)
        byte_vals = torch.arange(256, dtype=torch.long)

        # 2-bit packed (4 elems/byte) -> (256, 4)
        idx2 = torch.stack([(byte_vals >> (2 * j)) & 0x03 for j in range(4)], dim=-1)
        # 4-bit packed (2 elems/byte) -> (256, 2)
        idx4 = torch.stack([byte_vals & 0x0F, (byte_vals >> 4) & 0x0F], dim=-1)
        # 1-bit packed (8 signs/byte -> {-1, +1}) -> (256, 8)
        bits1 = torch.stack([(byte_vals >> j) & 0x01 for j in range(8)], dim=-1)
        self.lut_qjl_8 = (bits1.to(dtype) * 2.0 - 1.0).to(self.device).contiguous()  # (256, 8)

        if self.k_mse_bits == 4:
            # Pure 4-bit rotated Lloyd-Max MSE packed 2 dims/byte (0 QJL, 1 GEMM/tile)
            self.lut_k_mse = self.c_k[idx4.to(self.device)].contiguous()             # (256, 2)
            self.lut_k_qjl = self.lut_qjl_8                                          # unused
        elif self.k_mse_bits == 3:
            # Joint nibble packing: 2 dims/byte, each nibble = (mse3 << 1) | qjl1
            lo_n = byte_vals & 0x0F
            hi_n = (byte_vals >> 4) & 0x0F
            k_mse_idx = torch.stack([lo_n >> 1, hi_n >> 1], dim=-1).to(self.device)  # (256, 2) in 0..7
            k_qjl_bit = torch.stack([lo_n & 1, hi_n & 1], dim=-1)                    # (256, 2) in 0..1
            self.lut_k_mse = self.c_k[k_mse_idx].contiguous()                        # (256, 2)
            self.lut_k_qjl = (k_qjl_bit.to(dtype) * 2.0 - 1.0).to(self.device).contiguous()  # (256, 2)
        else:
            # 2-bit MSE packed 4/byte + separate 1-bit QJL packed 8/byte
            self.lut_k_mse = self.c_k[idx2.to(self.device)].contiguous()             # (256, 4)
            self.lut_k_qjl = self.lut_qjl_8                                          # (256, 8)

        if self.v_mse_bits == 4:
            self.lut_v_mse = self.c_v[idx4.to(self.device)].contiguous()             # (256, 2)
        else:
            self.lut_v_mse = self.c_v[idx2.to(self.device)].contiguous()             # (256, 4)

    @torch.no_grad()
    def quantize_kv(
        self,
        k_rot: torch.Tensor,  # (B, H_kv, T, D) post-RoPE keys
        v: torch.Tensor,      # (B, H_kv, T, D) values
    ) -> dict[str, torch.Tensor]:
        """Quantize a chunk of post-RoPE K and V into compact packed uint8 + FP16 norms."""
        k_f = k_rot.float()
        v_f = v.float()

        # 1. Keys: unit-sphere normalize + orthogonal rotate + Lloyd-Max MSE + 1-bit QJL residual
        k_norm = torch.linalg.vector_norm(k_f, dim=-1, keepdim=True).clamp(min=1e-8)  # (..., 1)
        u_k = (k_f / k_norm).to(self.dtype)
        z_k = torch.matmul(u_k, self.R_T)  # (..., D)
        k_idx = torch.bucketize(z_k.float(), self.t_k).to(torch.uint8)  # 0..2^b-1
        z_k_hat = self.c_k[k_idx.long()]
        if self.use_qjl:
            r_z = z_k - z_k_hat  # residual in rotated space
            r_norm = torch.linalg.vector_norm(r_z.float(), dim=-1, keepdim=True)  # ||r_z||
            gamma = (k_norm * r_norm).to(torch.float16)  # ||r|| = ||k|| * ||r_z||
            proj_r = torch.matmul(r_z, self.S_T)  # (..., D)
            qjl_bits = (proj_r >= 0).to(torch.uint8)  # 0 or 1
        else:
            gamma = torch.empty((0,), device=k_idx.device, dtype=torch.float16)
            qjl_bits = torch.zeros_like(k_idx)
        k_norm_16 = k_norm.to(torch.float16)

        if self.k_mse_bits == 4:
            k4 = k_idx.view(*k_idx.shape[:-1], self.dim // 2, 2)
            k_packed = (k4[..., 0] | (k4[..., 1] << 4)).contiguous()
            k_qjl_packed = torch.empty((0,), device=k_packed.device, dtype=torch.uint8)
        elif self.k_mse_bits == 3:
            # Joint 4-bit nibble: (mse3 << 1) | qjl1, packed 2/byte
            nib = ((k_idx & 0x07) << 1) | (qjl_bits & 0x01)
            nib_p = nib.view(*nib.shape[:-1], self.dim // 2, 2)
            k_packed = (nib_p[..., 0] | (nib_p[..., 1] << 4)).contiguous()
            k_qjl_packed = torch.empty((0,), device=k_packed.device, dtype=torch.uint8)
        else:
            # 2-bit MSE (4/byte) + separate 1-bit QJL (8/byte)
            k2 = k_idx.view(*k_idx.shape[:-1], self.dim // 4, 4)
            k_packed = (
                k2[..., 0] | (k2[..., 1] << 2) | (k2[..., 2] << 4) | (k2[..., 3] << 6)
            ).contiguous()
            qb = qjl_bits.view(*qjl_bits.shape[:-1], self.dim // 8, 8)
            k_qjl_packed = (
                qb[..., 0]
                | (qb[..., 1] << 1)
                | (qb[..., 2] << 2)
                | (qb[..., 3] << 3)
                | (qb[..., 4] << 4)
                | (qb[..., 5] << 5)
                | (qb[..., 6] << 6)
                | (qb[..., 7] << 7)
            ).contiguous()

        # 2. Values: unit-sphere normalize + orthogonal rotate + Lloyd-Max MSE
        v_norm = torch.linalg.vector_norm(v_f, dim=-1, keepdim=True).clamp(min=1e-8)
        u_v = (v_f / v_norm).to(self.dtype)
        z_v = torch.matmul(u_v, self.R_T)
        v_idx = torch.bucketize(z_v.float(), self.t_v).to(torch.uint8)
        v_norm_16 = v_norm.to(torch.float16)

        if self.v_mse_bits == 4:
            v4 = v_idx.view(*v_idx.shape[:-1], self.dim // 2, 2)
            v_packed = (v4[..., 0] | (v4[..., 1] << 4)).contiguous()
        else:
            v2 = v_idx.view(*v_idx.shape[:-1], self.dim // 4, 4)
            v_packed = (
                v2[..., 0] | (v2[..., 1] << 2) | (v2[..., 2] << 4) | (v2[..., 3] << 6)
            ).contiguous()

        return {
            "k_packed": k_packed,
            "k_qjl_packed": k_qjl_packed,
            "k_norm": k_norm_16,
            "k_gamma": gamma,
            "v_packed": v_packed,
            "v_norm": v_norm_16,
        }

    @torch.no_grad()
    def unpack_k_rotated(self, blk: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Unpack rotated K_mse (unit-sphere * n_k) and QJL sign matrix h_k in rotated space via L1 LUT."""
        kp = blk["k_packed"]
        shape_pre = kp.shape[:-1]
        kp_i = kp.to(torch.int32)
        z_k_hat = self.lut_k_mse[kp_i].reshape(*shape_pre, self.dim)
        k_hat_rot = z_k_hat * blk["k_norm"].to(self.dtype)
        if not self.use_qjl:
            return k_hat_rot, None
        if self.k_mse_bits == 3:
            h_k = self.lut_k_qjl[kp_i].reshape(*shape_pre, self.dim)
        else:
            h_k = self.lut_k_qjl[blk["k_qjl_packed"].to(torch.int32)].reshape(*shape_pre, self.dim)
        return k_hat_rot, h_k

    @torch.no_grad()
    def unpack_v_rotated(self, blk: dict[str, torch.Tensor]) -> torch.Tensor:
        """Unpack rotated V_hat (already scaled by v_norm) via L1 LUT."""
        vp = blk["v_packed"]
        shape_pre = vp.shape[:-1]
        z_v_hat = self.lut_v_mse[vp.to(torch.int32)].reshape(*shape_pre, self.dim)
        return z_v_hat * blk["v_norm"].to(self.dtype)

    @torch.no_grad()
    def unpack_tile(
        self, blk: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        """Unpack rotated K, optional QJL signs, rotated V, and QJL gamma scale for one tile."""
        k_hat_rot, h_k = self.unpack_k_rotated(blk)
        v_hat_rot = self.unpack_v_rotated(blk)
        gamma_scale = (
            blk["k_gamma"].float().squeeze(-1).unsqueeze(2) * self.qjl_const
            if h_k is not None
            else None
        )
        return k_hat_rot, h_k, v_hat_rot, gamma_scale

    @torch.no_grad()
    def tile_scores_and_v(
        self,
        q_r_folded: torch.Tensor,  # (B, H_kv, G*Q, D) bf16
        q_s_folded: torch.Tensor,  # (B, H_kv, G*Q, D) bf16
        blk: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute unbiased attention logits (unscaled) and rotated V for one quantized tile."""
        k_hat_rot, h_k, v_hat_rot, scale = self.unpack_tile(blk)
        scores = torch.matmul(q_r_folded, k_hat_rot.transpose(-1, -2)).float()  # (B, H_kv, G*Q, T)
        if h_k is not None and scale is not None:
            qjl_dot = torch.matmul(q_s_folded, h_k.transpose(-1, -2)).float()
            scores = scores + qjl_dot * scale
        return scores, v_hat_rot


@dataclass
class TurboQuantLayerCache:
    """Per-layer TurboQuant + Exact Sink/Recent KV cache with O(1) scratch tiled online-softmax.

    Keeps the first `sink_tokens` and most recent `recent_window` tokens in exact BF16
    (following KIVI/QJL/TurboQuant best practice), while packing all middle tokens in
    fixed-size quantized tiles (`tile_size`, default 2048).
    """

    codec: TurboQuantCodec
    sink_tokens: int = 16
    recent_window: int = 128
    tile_size: int = 2048
    offload_cold_to_cpu: bool = False

    def __post_init__(self) -> None:
        self.total_tokens: int = 0
        self.sink_k: torch.Tensor | None = None
        self.sink_v: torch.Tensor | None = None
        self.sink_pos: torch.Tensor | None = None
        # Exact BF16 staging buffer (recent window + pending tile fill)
        self.tail_k: torch.Tensor | None = None
        self.tail_v: torch.Tensor | None = None
        self.tail_pos: torch.Tensor | None = None
        # Quantized middle tiles: list of (blk_dict, pos_tensor)
        self.tiles: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []

    def nbytes_summary(self) -> dict[str, int]:
        gpu_b = 0
        cpu_b = 0

        def _add(t: torch.Tensor | None) -> None:
            nonlocal gpu_b, cpu_b
            if t is None:
                return
            nb = int(t.numel() * t.element_size())
            if t.device.type == "cuda":
                gpu_b += nb
            else:
                cpu_b += nb

        for t in (self.sink_k, self.sink_v, self.sink_pos, self.tail_k, self.tail_v, self.tail_pos):
            _add(t)
        for blk, pos in self.tiles:
            _add(pos)
            for t in blk.values():
                _add(t)
        return {"gpu_bytes": gpu_b, "cpu_bytes": cpu_b, "total_bytes": gpu_b + cpu_b}

    @torch.no_grad()
    def append(self, k_rot: torch.Tensor, v: torch.Tensor, pos: torch.Tensor) -> None:
        """Append post-RoPE K and V `(B, H_kv, T, D)` and flush full tiles into TurboQuant."""
        t_in = int(k_rot.shape[2])
        if t_in == 0:
            return
        self.total_tokens += t_in
        k_bf = k_rot.to(self.codec.dtype)
        v_bf = v.to(self.codec.dtype)
        pos_l = pos.to(device=k_rot.device, dtype=torch.long)

        # 1. Fill pinned exact BF16 sink first
        cur_sink = 0 if self.sink_k is None else int(self.sink_k.shape[2])
        if cur_sink < self.sink_tokens:
            take = min(self.sink_tokens - cur_sink, t_in)
            if self.sink_k is None:
                self.sink_k = k_bf[:, :, :take, :].contiguous()
                self.sink_v = v_bf[:, :, :take, :].contiguous()
                self.sink_pos = pos_l[:take].contiguous()
            else:
                self.sink_k = torch.cat([self.sink_k, k_bf[:, :, :take, :]], dim=2)
                self.sink_v = torch.cat([self.sink_v, v_bf[:, :, :take, :]], dim=2)
                self.sink_pos = torch.cat([self.sink_pos, pos_l[:take]], dim=0)
            k_bf = k_bf[:, :, take:, :]
            v_bf = v_bf[:, :, take:, :]
            pos_l = pos_l[take:]
            if k_bf.shape[2] == 0:
                return

        # 2. Append remainder to exact BF16 tail
        if self.tail_k is None:
            self.tail_k = k_bf.contiguous()
            self.tail_v = v_bf.contiguous()
            self.tail_pos = pos_l.contiguous()
        else:
            self.tail_k = torch.cat([self.tail_k, k_bf], dim=2)
            self.tail_v = torch.cat([self.tail_v, v_bf], dim=2)
            self.tail_pos = torch.cat([self.tail_pos, pos_l], dim=0)

        # 3. Quantize overflow into fixed tiles whenever tail exceeds recent_window + tile_size
        #    (or immediately during prefill so peak VRAM never grows!)
        while self.tail_k is not None and int(self.tail_k.shape[2]) >= (self.recent_window + self.tile_size):
            n_flush = self.tile_size
            fk = self.tail_k[:, :, :n_flush, :]
            fv = self.tail_v[:, :, :n_flush, :]
            fp = self.tail_pos[:n_flush]
            blk = self.codec.quantize_kv(fk, fv)
            if self.offload_cold_to_cpu:
                blk = {k_n: t.to("cpu", non_blocking=False) for k_n, t in blk.items()}
                fp = fp.to("cpu", non_blocking=False)
            self.tiles.append((blk, fp))
            self.tail_k = self.tail_k[:, :, n_flush:, :].contiguous()
            self.tail_v = self.tail_v[:, :, n_flush:, :].contiguous()
            self.tail_pos = self.tail_pos[n_flush:].contiguous()

    @torch.no_grad()
    def attention_forward(
        self,
        q_rot: torch.Tensor,   # (B, H_q, Q, D) post-RoPE query
        q_pos: torch.Tensor,   # (Q,)
        *,
        causal: bool = True,
        q_subtile: int = 512,
    ) -> torch.Tensor:
        """Fast Tiled Online-Softmax Attention (unpacks each KV tile ONCE per Q chunk, O(1) scratch VRAM!)."""
        orig_dtype = q_rot.dtype
        device = q_rot.device
        bsz, h_q, q_len, d = q_rot.shape
        if q_len == 0:
            return torch.empty((bsz, h_q, 0, d), device=device, dtype=orig_dtype)
        h_kv = (
            int(self.sink_k.shape[1])
            if self.sink_k is not None
            else (int(self.tail_k.shape[1]) if self.tail_k is not None else h_q)
        )
        if h_q % h_kv != 0:
            raise ValueError(f"num_q_heads ({h_q}) must be divisible by num_kv_heads ({h_kv})")
        group = h_q // h_kv
        inv_sqrt_d = 1.0 / math.sqrt(float(d))
        q_bf = q_rot.to(self.codec.dtype)
        q_pos_l = q_pos.to(device=device, dtype=torch.long)

        # Pre-rotate Q ONCE for all quantized tiles (ZERO per-key un-rotation!)
        # Keep Q as (B, H_kv, G, Q, D) so we can sub-tile along Q while unpacking each KV tile ONCE!
        q_gqd = q_bf.reshape(bsz, h_kv, group, q_len, d)
        q_r_gqd = torch.matmul(q_gqd, self.codec.R_T)
        q_s_gqd = torch.matmul(q_r_gqd, self.codec.S_T) if self.codec.use_qjl else None

        m_running = torch.full((bsz, h_kv, group, q_len, 1), -1e30, device=device, dtype=torch.float32)
        l_running = torch.zeros((bsz, h_kv, group, q_len, 1), device=device, dtype=torch.float32)
        acc_exact = torch.zeros((bsz, h_kv, group, q_len, d), device=device, dtype=torch.float32)
        acc_rot = torch.zeros((bsz, h_kv, group, q_len, d), device=device, dtype=torch.float32)

        q_step = q_len if q_len <= q_subtile else q_subtile

        def _accum_segment(
            k_seg: torch.Tensor,       # (B, H_kv, T, D) bf16
            v_seg: torch.Tensor,       # (B, H_kv, T, D) bf16
            k_pos: torch.Tensor | None,
            *,
            is_rotated: bool,
            h_k: torch.Tensor | None = None,
            gamma_scale: torch.Tensor | None = None,  # (B, H_kv, 1, T) fp32
            needs_causal: bool = False,
        ) -> None:
            k_t = k_seg.transpose(-1, -2)  # (B, H_kv, D, T)
            hk_t = h_k.transpose(-1, -2) if h_k is not None else None
            q_src = q_r_gqd if is_rotated else q_gqd
            for q0 in range(0, q_len, q_step):
                q1 = min(q_len, q0 + q_step)
                ql = q1 - q0
                qs = q_src[:, :, :, q0:q1, :].reshape(bsz, h_kv, group * ql, d)
                scores_f = torch.matmul(qs, k_t).float()
                if hk_t is not None and q_s_gqd is not None and gamma_scale is not None:
                    qss = q_s_gqd[:, :, :, q0:q1, :].reshape(bsz, h_kv, group * ql, d)
                    scores_f = scores_f + torch.matmul(qss, hk_t).float() * gamma_scale
                scores_f = scores_f * inv_sqrt_d
                scores_f = scores_f.view(bsz, h_kv, group, ql, -1)
                if needs_causal and k_pos is not None:
                    cm = k_pos.view(1, 1, 1, 1, -1) > q_pos_l[q0:q1].view(1, 1, 1, ql, 1)
                    scores_f = scores_f.masked_fill(cm, -1e30)
                tile_max = scores_f.max(dim=-1, keepdim=True).values
                m_prev = m_running[:, :, :, q0:q1, :]
                m_new = torch.maximum(m_prev, tile_max)
                alpha = torch.exp(m_prev - m_new)
                p = torch.exp(scores_f - m_new)
                l_running[:, :, :, q0:q1, :] = l_running[:, :, :, q0:q1, :] * alpha + p.sum(dim=-1, keepdim=True)
                acc_exact[:, :, :, q0:q1, :] = acc_exact[:, :, :, q0:q1, :] * alpha
                acc_rot[:, :, :, q0:q1, :] = acc_rot[:, :, :, q0:q1, :] * alpha
                pv = torch.matmul(p.reshape(bsz, h_kv, group * ql, -1).to(v_seg.dtype), v_seg).float()
                pv = pv.view(bsz, h_kv, group, ql, d)
                if is_rotated:
                    acc_rot[:, :, :, q0:q1, :] = acc_rot[:, :, :, q0:q1, :] + pv
                else:
                    acc_exact[:, :, :, q0:q1, :] = acc_exact[:, :, :, q0:q1, :] + pv
                m_running[:, :, :, q0:q1, :] = m_new

        # 1. Exact Sink
        if self.sink_k is not None and self.sink_v is not None and self.sink_pos is not None:
            _accum_segment(
                self.sink_k,
                self.sink_v,
                self.sink_pos,
                is_rotated=False,
                needs_causal=(causal and q_len > 1),
            )

        # 2. Quantized Middle Tiles (batch up to 4 tiles = 8192 tokens per unpack for minimal loop overhead!)
        merge_n = 4 if q_len == 1 else 2
        n_tiles = len(self.tiles)
        q_pos_min = int(q_pos_l.min().item()) if (causal and q_len > 1) else 0
        for i0 in range(0, n_tiles, merge_n):
            chunk_tiles = self.tiles[i0 : min(n_tiles, i0 + merge_n)]
            if len(chunk_tiles) == 1:
                blk, t_pos = chunk_tiles[0]
                if blk["k_packed"].device != device:
                    blk_dev = {k_n: t.to(device, non_blocking=True) for k_n, t in blk.items()}
                else:
                    blk_dev = blk
                k_hat_rot, h_k, v_hat_rot, g_sc = self.codec.unpack_tile(blk_dev)
                tile_pos = t_pos
            else:
                ks_u, hks_u, vs_u, gs_u, ps_u = [], [], [], [], []
                for blk, t_pos in chunk_tiles:
                    blk_dev = (
                        {k_n: t.to(device, non_blocking=True) for k_n, t in blk.items()}
                        if blk["k_packed"].device != device
                        else blk
                    )
                    kh, hk, vh, gs = self.codec.unpack_tile(blk_dev)
                    ks_u.append(kh)
                    vs_u.append(vh)
                    ps_u.append(t_pos)
                    if hk is not None and gs is not None:
                        hks_u.append(hk)
                        gs_u.append(gs)
                k_hat_rot = torch.cat(ks_u, dim=2)
                v_hat_rot = torch.cat(vs_u, dim=2)
                h_k = torch.cat(hks_u, dim=2) if hks_u else None
                g_sc = torch.cat(gs_u, dim=3) if gs_u else None
                tile_pos = torch.cat(ps_u, dim=0)
            # Apply causal mask whenever a flushed tile overlaps the current query chunk
            tile_needs_causal = bool(causal and q_len > 1 and int(tile_pos.max().item()) >= q_pos_min)
            _accum_segment(
                k_hat_rot,
                v_hat_rot,
                tile_pos.to(device=device, dtype=torch.long) if tile_needs_causal else None,
                is_rotated=True,
                h_k=h_k,
                gamma_scale=g_sc,
                needs_causal=tile_needs_causal,
            )

        # 3. Exact Recent Tail
        if self.tail_k is not None and self.tail_v is not None and self.tail_pos is not None:
            t_tot = int(self.tail_k.shape[2])
            for t0 in range(0, t_tot, self.tile_size):
                t1 = min(t_tot, t0 + self.tile_size)
                _accum_segment(
                    self.tail_k[:, :, t0:t1, :],
                    self.tail_v[:, :, t0:t1, :],
                    self.tail_pos[t0:t1],
                    is_rotated=False,
                    needs_causal=(causal and q_len > 1),
                )

        # Finalize: un-rotate acc_rot ONCE by R (exact by linearity!)
        out_rot_unrot = torch.matmul(acc_rot.to(self.codec.dtype), self.codec.R).float()
        out = (acc_exact + out_rot_unrot) / l_running.clamp(min=1e-12)
        return out.reshape(bsz, h_q, q_len, d).to(orig_dtype)

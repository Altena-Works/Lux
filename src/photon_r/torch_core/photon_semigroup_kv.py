"""PHOTON-Inspired Hierarchical Semigroup Multi-Token Merging (`C -> 1..2` Slots) + Local Expansion.

Adapts the 2-tier coarse-merge + local-expansion concept of PHOTON (`arXiv:2512.20687`, a
pre-trained hierarchical architecture) to 100% frozen-weight KV-cache retrofits:
  1. **Associative Monoid Block Summaries (`S_B`)** compressing `C` consecutive tokens into
     1 merged Cumulant slot (or 2 Dual-Slots: 1 peak + 1 Cumulant residual, mass `1 + (C-1) = C`):
         S_B = (n_B, mu_k, var_k, k_min, k_max, mean_v)  [+ optional (k_peak, v_peak)]
     Composes associatively into multi-level Semigroup parent trees (`G` children -> 1 parent)
     via Chan's parallel variance formula:
         mu_P  = sum_c w_c mu_c
         var_P = sum_c w_c (var_c + (mu_c - mu_P)^2)
         v_P   = sum_c w_c v_c
         k_min_P = min_c k_min_c,  k_max_P = max_c k_max_c

  2. **2nd-Order Cumulant / Bessel-I0 Attention Logit for Merged Background Slots**:
     Addresses both KeepKV's "Attention Sag" (Jensen lower bound of `q·mu + log n`) and
     high-frequency RoPE phase cancellation (`E[exp(r cos theta)] = I_0(r) ~ exp(r^2/4)`):
         ell_B(q) = (q·mu_B)/sqrt(d) + log(n_B) + clip((1/(2d)) sum_j q_j^2 var_{B,j}, 0, c_max) + tau_l

  3. **Hierarchical Coarse-to-Fine Routing + Zero-Double-Counting Local Expansion**:
     2-stage Semigroup parent -> leaf AABB upper-bound routing selects Top-K relevant leaf blocks
     independently per KV head. Selected blocks are expanded locally in-place (with their
     merged summary slots masked to `-inf` for zero double-counting), while non-selected
     cold blocks attend via merged 1–2 slot summaries — keeping GDN intact and all Full-Attention
     layers retained.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch

from photon_r.torch_core.turboquant_kv import TurboQuantCodec
from photon_r.torch_core.upper_bound_kv import UpperBoundPageDigest, score_pages_upper_bound


@dataclass
class PhotonBlockSummary:
    """Associative Semigroup summary of `N_b` blocks (each merging `n[b]` tokens into 1 or 2 slots)."""

    n: torch.Tensor       # (N_b,) float32 token counts per block
    mu_k: torch.Tensor    # (B, H_kv, N_b, D) bf16/fp32 mean post-RoPE key (or residual mean if dual_slot)
    var_k: torch.Tensor   # (B, H_kv, N_b, D) bf16/fp32 diagonal variance (Chan's parallel variance)
    k_min: torch.Tensor   # (B, H_kv, N_b, D) bf16/fp32 exact AABB lower bound (over ALL tokens in block)
    k_max: torch.Tensor   # (B, H_kv, N_b, D) bf16/fp32 exact AABB upper bound (over ALL tokens in block)
    mean_v: torch.Tensor  # (B, H_kv, N_b, D) bf16/fp32 mean value (or residual mean if dual_slot)
    # Optional Dual-Slot (C -> 2): exact highest-norm peak token preserved at exact RoPE position (mass=1)
    k_peak: torch.Tensor | None = None  # (B, H_kv, N_b, D) bf16/fp32
    v_peak: torch.Tensor | None = None  # (B, H_kv, N_b, D) bf16/fp32

    @property
    def num_blocks(self) -> int:
        return int(self.mu_k.shape[2])

    @property
    def is_dual_slot(self) -> bool:
        return self.k_peak is not None and self.v_peak is not None

    def as_aabb_digest(self) -> UpperBoundPageDigest:
        return UpperBoundPageDigest(k_min=self.k_min, k_max=self.k_max, center=None, radius=None)

    def nbytes(self) -> int:
        tot = 0
        for t in (self.n, self.mu_k, self.var_k, self.k_min, self.k_max, self.mean_v, self.k_peak, self.v_peak):
            if t is not None:
                tot += int(t.numel() * t.element_size())
        return tot


@torch.no_grad()
def build_photon_block_summary(
    k_blocks: torch.Tensor,  # (B, H_kv, N_b, C, D) post-RoPE exact keys
    v_blocks: torch.Tensor,  # (B, H_kv, N_b, C, D) exact values
    *,
    dual_slot: bool = False,
    summary_dtype: torch.dtype = torch.bfloat16,
) -> PhotonBlockSummary:
    """Build exact associative Semigroup summary `S_B` from `N_b` blocks of `C` tokens."""
    bsz, h_kv, n_b, c_sz, d = k_blocks.shape
    kf = k_blocks.float()
    vf = v_blocks.float()

    # Exact AABB over ALL C tokens (magnitude-aware widening when downcasting to 16-bit)
    k_min_f = kf.amin(dim=-2)
    k_max_f = kf.amax(dim=-2)
    if summary_dtype != torch.float32:
        eps_cast = torch.maximum(k_min_f.abs(), k_max_f.abs()) * (2.0**-7) + 1e-4
        k_min = (k_min_f - eps_cast).to(summary_dtype).contiguous()
        k_max = (k_max_f + eps_cast).to(summary_dtype).contiguous()
    else:
        k_min = k_min_f.contiguous()
        k_max = k_max_f.contiguous()

    if not dual_slot or c_sz < 2:
        n_vec = torch.full((n_b,), float(c_sz), device=k_blocks.device, dtype=torch.float32)
        mu_k = kf.mean(dim=-2)
        var_k = ((kf - mu_k.unsqueeze(-2)) ** 2).mean(dim=-2).clamp(min=0.0)
        mean_v = vf.mean(dim=-2)
        return PhotonBlockSummary(
            n=n_vec,
            mu_k=mu_k.to(summary_dtype).contiguous(),
            var_k=var_k.to(summary_dtype).contiguous(),
            k_min=k_min,
            k_max=k_max,
            mean_v=mean_v.to(summary_dtype).contiguous(),
            k_peak=None,
            v_peak=None,
        )

    # Dual-Slot (C -> 2):
    #   Slot 1 (mass=1): token with largest key-deviation / L2 norm from block mean (most distinctive key!)
    #   Slot 2 (mass=C-1): Cumulant-corrected summary (mu_res, var_res, v_res) of remaining C-1 tokens!
    mu_all = kf.mean(dim=-2, keepdim=True)
    dev_sq = ((kf - mu_all) ** 2).sum(dim=-1)  # (B, H_kv, N_b, C)
    peak_idx = dev_sq.argmax(dim=-1)  # (B, H_kv, N_b)
    p_exp = peak_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 1, d)
    k_peak_f = kf.gather(-2, p_exp).squeeze(-2)  # (B, H_kv, N_b, D)
    v_peak_f = vf.gather(-2, p_exp).squeeze(-2)

    # Exact residual moments over the remaining (C - 1) tokens without scatter masks
    c_res = float(c_sz - 1)
    sum_k_all = kf.sum(dim=-2)
    sum_v_all = vf.sum(dim=-2)
    mu_res = (sum_k_all - k_peak_f) / c_res
    mean_v_res = (sum_v_all - v_peak_f) / c_res
    # Exact residual variance via excluding peak's squared deviation from mu_res
    diff_sq_all = ((kf - mu_res.unsqueeze(-2)) ** 2).sum(dim=-2)
    diff_sq_peak = (k_peak_f - mu_res) ** 2
    var_res = ((diff_sq_all - diff_sq_peak) / c_res).clamp(min=0.0)

    n_vec = torch.full((n_b,), float(c_sz), device=k_blocks.device, dtype=torch.float32)
    return PhotonBlockSummary(
        n=n_vec,
        mu_k=mu_res.to(summary_dtype).contiguous(),
        var_k=var_res.to(summary_dtype).contiguous(),
        k_min=k_min,
        k_max=k_max,
        mean_v=mean_v_res.to(summary_dtype).contiguous(),
        k_peak=k_peak_f.to(summary_dtype).contiguous(),
        v_peak=v_peak_f.to(summary_dtype).contiguous(),
    )


@torch.no_grad()
def merge_photon_summaries_semigroup(
    child: PhotonBlockSummary,
    group_size: int,
) -> PhotonBlockSummary:
    """Associative Semigroup composition of `G` child summaries into 1 parent summary via Chan's formula.

    Matches `build(concat(B_1, ..., B_G))` exactly in fp32 (up to rounding in bf16/fp16) for all
    moments `(n, mu_k, var_k, k_min, k_max, mean_v)`.
    """
    bsz, h_kv, n_c, d = child.mu_k.shape
    g = int(group_size)
    n_full = (n_c // g) * g
    if n_full == 0:
        return child
    rem = n_c - n_full
    dt = child.mu_k.dtype

    # When child is dual_slot (1 peak + C-1 residual), fold peak back into full block moments before parent merge
    if child.is_dual_slot:
        assert child.k_peak is not None and child.v_peak is not None
        n_tot_c = child.n.view(1, 1, n_c, 1)
        n_res_c = (child.n - 1.0).clamp(min=1.0).view(1, 1, n_c, 1)
        mu_r = child.mu_k.float()
        var_r = child.var_k.float()
        kp = child.k_peak.float()
        vp = child.v_peak.float()
        vr = child.mean_v.float()
        mu_full = (n_res_c * mu_r + kp) / n_tot_c
        v_full = (n_res_c * vr + vp) / n_tot_c
        var_full = (
            n_res_c * (var_r + (mu_r - mu_full) ** 2) + (kp - mu_full) ** 2
        ) / n_tot_c
    else:
        mu_full = child.mu_k.float()
        var_full = child.var_k.float()
        v_full = child.mean_v.float()

    n_g = child.n[:n_full].view(n_full // g, g)  # (N_p, G)
    p_n = n_g.sum(dim=1)  # (N_p,)
    w = (n_g / p_n.unsqueeze(1).clamp(min=1e-9)).view(1, 1, n_full // g, g, 1)

    mu_g = mu_full[:, :, :n_full, :].view(bsz, h_kv, n_full // g, g, d)
    var_g = var_full[:, :, :n_full, :].view(bsz, h_kv, n_full // g, g, d)
    v_g = v_full[:, :, :n_full, :].view(bsz, h_kv, n_full // g, g, d)
    km_g = child.k_min[:, :, :n_full, :].view(bsz, h_kv, n_full // g, g, d)
    kx_g = child.k_max[:, :, :n_full, :].view(bsz, h_kv, n_full // g, g, d)

    # Chan's exact parallel variance composition (associative monoid!)
    p_mu = (w * mu_g).sum(dim=3)
    p_var = (w * (var_g + (mu_g - p_mu.unsqueeze(3)) ** 2)).sum(dim=3).clamp(min=0.0)
    p_v = (w * v_g).sum(dim=3)
    p_kmin = km_g.amin(dim=3)
    p_kmax = kx_g.amax(dim=3)

    if rem > 0:
        n_r = child.n[n_full:]
        pn_r = n_r.sum(dim=0, keepdim=True)
        wr = (n_r / pn_r.clamp(min=1e-9)).view(1, 1, rem, 1)
        mu_r_sl = mu_full[:, :, n_full:, :]
        var_r_sl = var_full[:, :, n_full:, :]
        v_r_sl = v_full[:, :, n_full:, :]
        pmu_r = (wr * mu_r_sl).sum(dim=2, keepdim=True)
        pvar_r = (wr * (var_r_sl + (mu_r_sl - pmu_r) ** 2)).sum(dim=2, keepdim=True).clamp(min=0.0)
        pv_r = (wr * v_r_sl).sum(dim=2, keepdim=True)
        p_n = torch.cat([p_n, pn_r], dim=0)
        p_mu = torch.cat([p_mu, pmu_r], dim=2)
        p_var = torch.cat([p_var, pvar_r], dim=2)
        p_v = torch.cat([p_v, pv_r], dim=2)
        p_kmin = torch.cat([p_kmin, child.k_min[:, :, n_full:, :].amin(dim=2, keepdim=True)], dim=2)
        p_kmax = torch.cat([p_kmax, child.k_max[:, :, n_full:, :].amax(dim=2, keepdim=True)], dim=2)

    return PhotonBlockSummary(
        n=p_n.contiguous(),
        mu_k=p_mu.to(dt).contiguous(),
        var_k=p_var.to(dt).contiguous(),
        k_min=p_kmin.contiguous(),
        k_max=p_kmax.contiguous(),
        mean_v=p_v.to(dt).contiguous(),
        k_peak=None,
        v_peak=None,
    )


class PhotonSemigroupPagedKVCache:
    """PHOTON Hierarchical Multi-Token Merging (`C -> 1..2` Slots) + Cumulant Background + Local Expansion.

    Supports all 4 ablation regimes cleanly under ONE unified code path:
      - `bg_mode="none"`       : Top-K local expansion only (no merged background)
      - `bg_mode="jensen"`     : Merged background with `q·mu/sqrt(d) + log(n) + tau` (Jensen lower bound)
      - `bg_mode="cumulant"`   : Merged background with 2nd-order Cumulant / Bessel-I0 correction
                                 `q·mu/sqrt(d) + log(n) + clip(0.5/d * q^2·var, 0, c_max) + tau`
      - `drop_raw_backing=True` or `top_k_blocks=0`: pure merged slots only (0 raw expansion; requires `bg_mode != "none"`).
    """

    def __init__(
        self,
        *,
        block_size: int = 16,
        parent_group: int = 16,
        sink_tokens: int = 64,
        recent_window: int = 128,
        codec: TurboQuantCodec | None = None,
        offload_raw_to_cpu: bool = False,
        dual_slot: bool = False,
        bg_mode: str = "cumulant",   # "none" | "jensen" | "cumulant"
        cumulant_clip: float = 4.0,
        tau_bg: float = 0.0,
        parent_beam: int = 256,
        hier_min_blocks: int = 8192,
        use_hierarchical_routing: bool = True,
        drop_raw_backing: bool = False,  # True -> pure multi-token merging (0 raw backing RAM!)
    ) -> None:
        if bg_mode not in ("none", "jensen", "cumulant"):
            raise ValueError(f"Unsupported bg_mode: {bg_mode!r}; expected 'none', 'jensen', or 'cumulant'")
        if drop_raw_backing and bg_mode == "none":
            raise ValueError("drop_raw_backing=True requires bg_mode in ('jensen', 'cumulant'), not 'none'")
        if codec is not None and codec.dtype != torch.bfloat16:
            raise ValueError(f"PhotonSemigroupPagedKVCache requires bfloat16 codec, got {codec.dtype}")
        self.block_size = int(block_size)
        self.parent_group = int(parent_group)
        self.sink_tokens = int(sink_tokens)
        self.recent_window = int(recent_window)
        self.codec = codec
        self.offload_raw_to_cpu = bool(offload_raw_to_cpu)
        self.dual_slot = bool(dual_slot)
        self.bg_mode = bg_mode
        self.cumulant_clip = float(cumulant_clip)
        self.tau_bg = float(tau_bg)
        self.parent_beam = int(parent_beam)
        self.hier_min_blocks = int(hier_min_blocks)
        self.use_hierarchical_routing = bool(use_hierarchical_routing)
        self.drop_raw_backing = bool(drop_raw_backing)

        self.total_tokens: int = 0
        self.sink_k: torch.Tensor | None = None
        self.sink_v: torch.Tensor | None = None
        self.sink_pos: torch.Tensor | None = None
        self.tail_k: torch.Tensor | None = None
        self.tail_v: torch.Tensor | None = None
        self.tail_pos: torch.Tensor | None = None

        self._summary_chunks: list[PhotonBlockSummary] = []
        self._page_k_chunks: list[torch.Tensor] = []
        self._page_v_chunks: list[torch.Tensor] = []
        self._page_pos_chunks: list[torch.Tensor] = []
        self._tq_page_chunks: list[dict[str, torch.Tensor]] = []
        self._num_blocks: int = 0

        self._dirty: bool = True
        self._leaf_all: PhotonBlockSummary | None = None
        self._parent_all: PhotonBlockSummary | None = None
        self._bf16_k_all: torch.Tensor | None = None
        self._bf16_v_all: torch.Tensor | None = None
        self._page_pos_all: torch.Tensor | None = None
        self._tq_all: dict[str, torch.Tensor] | None = None

    @property
    def num_blocks(self) -> int:
        return self._num_blocks

    def _consolidate(self) -> None:
        if not self._dirty or self._num_blocks == 0:
            self._dirty = False
            return
        has_dual = self._summary_chunks[0].is_dual_slot
        self._leaf_all = PhotonBlockSummary(
            n=torch.cat([s.n for s in self._summary_chunks], dim=0),
            mu_k=torch.cat([s.mu_k for s in self._summary_chunks], dim=2),
            var_k=torch.cat([s.var_k for s in self._summary_chunks], dim=2),
            k_min=torch.cat([s.k_min for s in self._summary_chunks], dim=2),
            k_max=torch.cat([s.k_max for s in self._summary_chunks], dim=2),
            mean_v=torch.cat([s.mean_v for s in self._summary_chunks], dim=2),
            k_peak=(torch.cat([s.k_peak for s in self._summary_chunks if s.k_peak is not None], dim=2) if has_dual else None),
            v_peak=(torch.cat([s.v_peak for s in self._summary_chunks if s.v_peak is not None], dim=2) if has_dual else None),
        )
        self._summary_chunks = [self._leaf_all]

        if self._num_blocks >= self.parent_group * 2:
            self._parent_all = merge_photon_summaries_semigroup(self._leaf_all, self.parent_group)
        else:
            self._parent_all = None

        if self._page_pos_chunks:
            self._page_pos_all = torch.cat(self._page_pos_chunks, dim=0)
            self._page_pos_chunks = [self._page_pos_all]

        if not self.drop_raw_backing:
            if self.codec is None:
                self._bf16_k_all = torch.cat(self._page_k_chunks, dim=2)
                self._bf16_v_all = torch.cat(self._page_v_chunks, dim=2)
                self._page_k_chunks = [self._bf16_k_all]
                self._page_v_chunks = [self._bf16_v_all]
            else:
                keys = list(self._tq_page_chunks[0].keys())
                merged: dict[str, torch.Tensor] = {}
                for k_n in keys:
                    if self._tq_page_chunks[0][k_n].numel() == 0:
                        merged[k_n] = self._tq_page_chunks[0][k_n]
                    else:
                        merged[k_n] = torch.cat([c[k_n] for c in self._tq_page_chunks], dim=2)
                self._tq_all = merged
                self._tq_page_chunks = [merged]
        self._dirty = False

    def nbytes_summary(self) -> dict[str, int]:
        self._consolidate()
        gpu_b = 0
        cpu_b = 0
        summary_b = 0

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
        # Note: `_page_pos_all` (8 B/token index metadata) is excluded from KV payload accounting.
        if self._leaf_all is not None:
            summary_b += self._leaf_all.nbytes()
            for t in (
                self._leaf_all.n, self._leaf_all.mu_k, self._leaf_all.var_k,
                self._leaf_all.k_min, self._leaf_all.k_max, self._leaf_all.mean_v,
                self._leaf_all.k_peak, self._leaf_all.v_peak,
            ):
                _add(t)
        if self._parent_all is not None:
            summary_b += self._parent_all.nbytes()
            for t in (
                self._parent_all.n, self._parent_all.mu_k, self._parent_all.var_k,
                self._parent_all.k_min, self._parent_all.k_max, self._parent_all.mean_v,
                self._parent_all.k_peak, self._parent_all.v_peak,
            ):
                _add(t)
        if self._bf16_k_all is not None:
            _add(self._bf16_k_all)
            _add(self._bf16_v_all)
        if self._tq_all is not None:
            for t in self._tq_all.values():
                _add(t)
        return {
            "gpu_bytes": gpu_b,
            "cpu_bytes": cpu_b,
            "summary_bytes": summary_b,
            "total_bytes": gpu_b + cpu_b,
        }

    @torch.no_grad()
    def append(self, k_rot: torch.Tensor, v: torch.Tensor, pos: torch.Tensor) -> None:
        t_in = int(k_rot.shape[2])
        if t_in == 0:
            return
        self.total_tokens += t_in
        k_bf = k_rot.to(torch.bfloat16)
        v_bf = v.to(torch.bfloat16)
        pos_l = pos.to(device=k_rot.device, dtype=torch.long)

        # 1. Exact Sink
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

        # 2. Exact Recent Tail
        if self.tail_k is None:
            self.tail_k = k_bf.contiguous()
            self.tail_v = v_bf.contiguous()
            self.tail_pos = pos_l.contiguous()
        else:
            self.tail_k = torch.cat([self.tail_k, k_bf], dim=2)
            self.tail_v = torch.cat([self.tail_v, v_bf], dim=2)
            self.tail_pos = torch.cat([self.tail_pos, pos_l], dim=0)

        # 3. Flush completed blocks into PHOTON Semigroup summaries S_B (+ optional raw backing)
        avail = int(self.tail_k.shape[2]) - self.recent_window
        n_new = avail // self.block_size
        if n_new <= 0:
            return
        n_tok = n_new * self.block_size
        bsz, h_kv, _, d = self.tail_k.shape
        fk = self.tail_k[:, :, :n_tok, :].view(bsz, h_kv, n_new, self.block_size, d)
        fv = self.tail_v[:, :, :n_tok, :].view(bsz, h_kv, n_new, self.block_size, d)
        fpos = self.tail_pos[:n_tok].view(n_new, self.block_size).contiguous()
        self._page_pos_chunks.append(fpos)

        summ = build_photon_block_summary(fk, fv, dual_slot=self.dual_slot, summary_dtype=torch.bfloat16)
        self._summary_chunks.append(summ)

        if not self.drop_raw_backing:
            if self.codec is None:
                if self.offload_raw_to_cpu:
                    self._page_k_chunks.append(fk.to("cpu", non_blocking=False))
                    self._page_v_chunks.append(fv.to("cpu", non_blocking=False))
                else:
                    self._page_k_chunks.append(fk.contiguous())
                    self._page_v_chunks.append(fv.contiguous())
            else:
                tq_blk = self.codec.quantize_kv(fk, fv)
                if self.offload_raw_to_cpu:
                    tq_blk = {k_n: t.to("cpu", non_blocking=False) for k_n, t in tq_blk.items()}
                self._tq_page_chunks.append(tq_blk)

        self._num_blocks += n_new
        self._dirty = True
        self.tail_k = self.tail_k[:, :, n_tok:, :].contiguous()
        self.tail_v = self.tail_v[:, :, n_tok:, :].contiguous()
        self.tail_pos = self.tail_pos[n_tok:].contiguous()

    @torch.no_grad()
    def select_topk_blocks_hierarchical(
        self,
        q_rot: torch.Tensor,  # (B, H_q, Q, D)
        top_k_blocks: int,
        *,
        force_flat: bool = False,
    ) -> torch.Tensor:
        """2-Stage Hierarchical Semigroup Routing (Parent 256-tok -> Leaf 16/32-tok) per KV head."""
        self._consolidate()
        assert self._leaf_all is not None
        bsz, h_kv = int(q_rot.shape[0]), int(self._leaf_all.k_min.shape[1])
        n_b = self._num_blocks
        k_eff = min(int(top_k_blocks), n_b)
        if k_eff <= 0:
            return torch.empty((bsz, h_kv, 0), device=q_rot.device, dtype=torch.long)
        if k_eff >= n_b:
            return torch.arange(n_b, device=q_rot.device, dtype=torch.long).view(1, 1, n_b).expand(bsz, h_kv, n_b)

        # Stage 1: Coarse Semigroup Parent pruning past `hier_min_blocks`
        if (
            self.use_hierarchical_routing
            and not force_flat
            and n_b > self.hier_min_blocks
            and self._parent_all is not None
            and self._parent_all.num_blocks > self.parent_beam
        ):
            p_dig = self._parent_all.as_aabb_digest()
            p_scores = score_pages_upper_bound(q_rot, p_dig, mode="aabb", gqa_reduce="max", q_reduce="max")
            n_par_sel = min(
                self._parent_all.num_blocks,
                max(self.parent_beam, (2 * k_eff + self.parent_group - 1) // self.parent_group),
            )
            top_pids = torch.topk(p_scores, k=n_par_sel, dim=-1).indices  # (B, H_kv, n_par_sel)
            offs = torch.arange(self.parent_group, device=q_rot.device, dtype=torch.long).view(1, 1, 1, self.parent_group)
            cand_leaves = (top_pids.unsqueeze(-1) * self.parent_group + offs).reshape(bsz, h_kv, -1)
            # Deduplicate / clip any padded tail leaves safely
            valid_mask = cand_leaves < n_b
            cand_clamped = cand_leaves.clamp(max=n_b - 1)

            d = int(self._leaf_all.k_min.shape[-1])
            idx_exp = cand_clamped.unsqueeze(-1).expand(-1, -1, -1, d)
            sub_dig = UpperBoundPageDigest(
                k_min=self._leaf_all.k_min.gather(2, idx_exp),
                k_max=self._leaf_all.k_max.gather(2, idx_exp),
                center=None,
                radius=None,
            )
            sub_scores = score_pages_upper_bound(q_rot, sub_dig, mode="aabb", gqa_reduce="max", q_reduce="max")
            sub_scores = sub_scores.masked_fill(~valid_mask, -1e30)
            sub_top = torch.topk(sub_scores, k=min(k_eff, int(sub_scores.shape[-1])), dim=-1).indices
            return cand_clamped.gather(2, sub_top)

        # Direct leaf AABB scoring when sequence fits in <= parent_beam parents
        l_scores = score_pages_upper_bound(q_rot, self._leaf_all.as_aabb_digest(), mode="aabb", gqa_reduce="max", q_reduce="max")
        return torch.topk(l_scores, k=k_eff, dim=-1).indices

    @torch.no_grad()
    def attention_forward(
        self,
        q_rot: torch.Tensor,   # (B, H_q, Q, D)
        q_pos: torch.Tensor,   # (Q,)
        *,
        top_k_blocks: int | None = None,  # None -> dense over all raw; 0 -> PURE merged slots only; >0 -> local expand + merged bg!
        causal: bool = True,
        q_subtile: int = 512,
        attn_sink: torch.Tensor | None = None,
        rel_bias_fn: Any = None,
    ) -> torch.Tensor:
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
        q_bf = q_rot.to(torch.bfloat16)
        q_pos_l = q_pos.to(device=device, dtype=torch.long)

        q_gqd = q_bf.reshape(bsz, h_kv, group, q_len, d)
        q_r_gqd = torch.matmul(q_gqd, self.codec.R_T) if (self.codec is not None and not self.drop_raw_backing) else None
        q_s_gqd = (
            torch.matmul(q_r_gqd, self.codec.S_T)
            if (self.codec is not None and self.codec.use_qjl and q_r_gqd is not None)
            else None
        )

        if attn_sink is not None:
            if attn_sink.ndim == 1:
                m_run = attn_sink.view(1, h_kv, group, 1, 1).expand(bsz, h_kv, group, q_len, 1).float().clone()
            else:
                m_run = attn_sink.reshape(bsz, h_kv, group, q_len, 1).float().clone()
            l_run = torch.ones((bsz, h_kv, group, q_len, 1), device=device, dtype=torch.float32)
        else:
            m_run = torch.full((bsz, h_kv, group, q_len, 1), -1e30, device=device, dtype=torch.float32)
            l_run = torch.zeros((bsz, h_kv, group, q_len, 1), device=device, dtype=torch.float32)
        acc_ex = torch.zeros((bsz, h_kv, group, q_len, d), device=device, dtype=torch.float32)
        acc_rt = torch.zeros((bsz, h_kv, group, q_len, d), device=device, dtype=torch.float32)
        q_step = q_len if q_len <= q_subtile else q_subtile

        def _accum_scores(
            sc_5d: torch.Tensor,   # (B, H_kv, G, ql, K_seg) float32
            v_seg: torch.Tensor,   # (B, H_kv, K_seg, D) bf16
            q0: int,
            q1: int,
            *,
            is_rot: bool,
        ) -> None:
            ql = q1 - q0
            t_max = sc_5d.max(dim=-1, keepdim=True).values
            m_prev = m_run[:, :, :, q0:q1, :]
            m_new = torch.maximum(m_prev, t_max)
            alpha = torch.exp(m_prev - m_new)
            p = torch.exp(sc_5d - m_new)
            l_run[:, :, :, q0:q1, :] = l_run[:, :, :, q0:q1, :] * alpha + p.sum(dim=-1, keepdim=True)
            acc_ex[:, :, :, q0:q1, :] = acc_ex[:, :, :, q0:q1, :] * alpha
            acc_rt[:, :, :, q0:q1, :] = acc_rt[:, :, :, q0:q1, :] * alpha
            pv = torch.matmul(p.reshape(bsz, h_kv, group * ql, -1).to(v_seg.dtype), v_seg).float()
            pv = pv.view(bsz, h_kv, group, ql, d)
            if is_rot:
                acc_rt[:, :, :, q0:q1, :] = acc_rt[:, :, :, q0:q1, :] + pv
            else:
                acc_ex[:, :, :, q0:q1, :] = acc_ex[:, :, :, q0:q1, :] + pv
            m_run[:, :, :, q0:q1, :] = m_new

        def _accum(
            k_seg: torch.Tensor,
            v_seg: torch.Tensor,
            k_pos: torch.Tensor | None,
            *,
            is_rot: bool,
            h_k: torch.Tensor | None = None,
            gamma_scale: torch.Tensor | None = None,
            needs_causal: bool = False,
        ) -> None:
            k_t = k_seg.transpose(-1, -2)
            hk_t = h_k.transpose(-1, -2) if h_k is not None else None
            q_src = q_r_gqd if (is_rot and q_r_gqd is not None) else q_gqd
            for q0 in range(0, q_len, q_step):
                q1 = min(q_len, q0 + q_step)
                ql = q1 - q0
                qs = q_src[:, :, :, q0:q1, :].reshape(bsz, h_kv, group * ql, d)
                sc = torch.matmul(qs, k_t).float()
                if hk_t is not None and q_s_gqd is not None and gamma_scale is not None:
                    qss = q_s_gqd[:, :, :, q0:q1, :].reshape(bsz, h_kv, group * ql, d)
                    sc = sc + torch.matmul(qss, hk_t).float() * gamma_scale
                sc = (sc * inv_sqrt_d).view(bsz, h_kv, group, ql, -1)
                if rel_bias_fn is not None and k_pos is not None:
                    if k_pos.ndim == 1:
                        sc = sc + rel_bias_fn(q_pos_l[q0:q1], k_pos).float().view(bsz, h_kv, group, ql, -1)
                    else:
                        if bsz != 1:
                            raise ValueError("rel_bias_fn with per-head sparse k_pos requires batch_size == 1")
                        for h_i in range(h_kv):
                            rb_h = rel_bias_fn(q_pos_l[q0:q1], k_pos[0, h_i]).float().view(bsz, h_kv, group, ql, -1)
                            sc[:, h_i] = sc[:, h_i] + rb_h[:, h_i]
                if needs_causal and k_pos is not None:
                    kp_view = (
                        k_pos.view(1, 1, 1, 1, -1)
                        if k_pos.ndim == 1
                        else k_pos.view(bsz, h_kv, 1, 1, -1)
                    )
                    cm = kp_view > q_pos_l[q0:q1].view(1, 1, 1, ql, 1)
                    sc = sc.masked_fill(cm, -1e30)
                _accum_scores(sc, v_seg, q0, q1, is_rot=is_rot)

        def _accum_merged_summaries(
            summ: PhotonBlockSummary,
            excluded_ids: torch.Tensor | None,  # (B, H_kv, K_sel) blocks expanded locally -> mask to -inf!
        ) -> None:
            """Attend directly to merged PHOTON `C -> 1..2` summary slots with 2nd-order Cumulant logit!"""
            n_b = summ.num_blocks
            if n_b == 0:
                return
            mu_t = summ.mu_k.transpose(-1, -2)   # (B, H_kv, D, N_b)
            var_t = summ.var_k.transpose(-1, -2) # (B, H_kv, D, N_b)
            n_eff = (summ.n - 1.0).clamp(min=1.0) if summ.is_dual_slot else summ.n
            log_n = torch.log(n_eff.clamp(min=1.0)).view(1, 1, 1, 1, n_b)
            inv_2d = 0.5 / float(d)

            # Build per-KV-head exclusion mask (ZERO double-counting of locally expanded blocks!)
            ex_mask = None
            if excluded_ids is not None and int(excluded_ids.shape[-1]) > 0:
                ex_mask = torch.zeros((bsz, h_kv, n_b), device=device, dtype=torch.bool)
                ex_mask.scatter_(2, excluded_ids, True)
                ex_mask = ex_mask.view(bsz, h_kv, 1, 1, n_b)

            # Optional causal block mask when q_len > 1 so current-chunk blocks cannot leak future tokens
            blk_max_pos = (
                self._page_pos_all[:, -1].to(device).view(1, 1, 1, 1, n_b)
                if (causal and q_len > 1 and self._page_pos_all is not None)
                else None
            )

            for q0 in range(0, q_len, q_step):
                q1 = min(q_len, q0 + q_step)
                ql = q1 - q0
                qs = q_gqd[:, :, :, q0:q1, :].reshape(bsz, h_kv, group * ql, d)
                # Slot B (Merged Cumulant Background, mass = n_eff)
                sc_bg = torch.matmul(qs, mu_t).float() * inv_sqrt_d
                if self.bg_mode == "cumulant" and self.cumulant_clip > 0.0:
                    q_sq = (qs.float() * qs.float()).to(summ.var_k.dtype)
                    cum2 = (torch.matmul(q_sq, var_t).float() * inv_2d).clamp(min=0.0, max=self.cumulant_clip)
                    sc_bg = sc_bg + cum2
                sc_bg = sc_bg.view(bsz, h_kv, group, ql, n_b) + log_n + self.tau_bg
                if ex_mask is not None:
                    sc_bg = sc_bg.masked_fill(ex_mask, -1e30)
                if blk_max_pos is not None:
                    c_blk = blk_max_pos > q_pos_l[q0:q1].view(1, 1, 1, ql, 1)
                    sc_bg = sc_bg.masked_fill(c_blk, -1e30)
                _accum_scores(sc_bg, summ.mean_v, q0, q1, is_rot=False)

                # Optional Dual-Slot Peak (mass = 1, exact unblurred key & value!)
                if summ.is_dual_slot and summ.k_peak is not None and summ.v_peak is not None:
                    sc_pk = (torch.matmul(qs, summ.k_peak.transpose(-1, -2)).float() * inv_sqrt_d).view(
                        bsz, h_kv, group, ql, n_b
                    ) + self.tau_bg
                    if ex_mask is not None:
                        sc_pk = sc_pk.masked_fill(ex_mask, -1e30)
                    if blk_max_pos is not None:
                        c_blk = blk_max_pos > q_pos_l[q0:q1].view(1, 1, 1, ql, 1)
                        sc_pk = sc_pk.masked_fill(c_blk, -1e30)
                    _accum_scores(sc_pk, summ.v_peak, q0, q1, is_rot=False)

        # 1. Exact Sink
        if self.sink_k is not None and self.sink_v is not None and self.sink_pos is not None:
            _accum(self.sink_k, self.sink_v, self.sink_pos, is_rot=False, needs_causal=(causal and q_len > 1))

        # 2. Cold Context: Dense Raw Prefill OR Pure Merged Slots OR Hierarchical Local Expansion + Merged Background!
        if self._num_blocks > 0:
            pure_merged = self.drop_raw_backing or (top_k_blocks is not None and int(top_k_blocks) == 0)
            if pure_merged:
                if self.bg_mode == "none":
                    raise ValueError("Pure merged mode (top_k_blocks=0 or drop_raw_backing=True) requires bg_mode != 'none'")
                self._consolidate()
                assert self._leaf_all is not None
                _accum_merged_summaries(self._leaf_all, excluded_ids=None)
            elif top_k_blocks is not None and int(top_k_blocks) < self._num_blocks:
                # Hierarchical 2-stage Semigroup Routing + Local Expansion + Merged Background!
                sel_ids = self.select_topk_blocks_hierarchical(q_rot, top_k_blocks=int(top_k_blocks))
                self._consolidate()
                assert self._leaf_all is not None
                k_sel = int(sel_ids.shape[-1])
                sparse_causal = bool(causal and q_len > 1)
                sel_k_pos = None
                if (rel_bias_fn is not None or sparse_causal) and self._page_pos_all is not None:
                    sel_k_pos = self._page_pos_all[sel_ids.to(self._page_pos_all.device)].reshape(
                        bsz, h_kv, k_sel * self.block_size
                    ).to(device)
                if self.codec is None:
                    assert self._bf16_k_all is not None and self._bf16_v_all is not None
                    src_dev = self._bf16_k_all.device
                    idx_s = sel_ids.to(src_dev)
                    i5 = idx_s.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, self.block_size, d)
                    gk = self._bf16_k_all.gather(2, i5).reshape(bsz, h_kv, k_sel * self.block_size, d).to(device, non_blocking=True)
                    gv = self._bf16_v_all.gather(2, i5).reshape(bsz, h_kv, k_sel * self.block_size, d).to(device, non_blocking=True)
                    _accum(gk, gv, sel_k_pos, is_rot=False, needs_causal=sparse_causal)
                else:
                    assert self._tq_all is not None
                    src_dev = self._tq_all["k_packed"].device
                    idx_s = sel_ids.to(src_dev)
                    blk_sel: dict[str, torch.Tensor] = {}
                    for k_n, t_all in self._tq_all.items():
                        if t_all.numel() == 0:
                            blk_sel[k_n] = t_all
                        else:
                            c_dim = int(t_all.shape[-1])
                            i5 = idx_s.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, self.block_size, c_dim)
                            blk_sel[k_n] = (
                                t_all.gather(2, i5).reshape(bsz, h_kv, k_sel * self.block_size, c_dim).to(device, non_blocking=True)
                            )
                    kh, hk, vh, g_sc = self.codec.unpack_tile(blk_sel)
                    _accum(kh, vh, sel_k_pos, is_rot=True, h_k=hk, gamma_scale=g_sc, needs_causal=sparse_causal)

                # Non-expanded cold blocks participate via merged 1–2 slot summaries (zero double-counting)
                if self.bg_mode in ("jensen", "cumulant"):
                    _accum_merged_summaries(self._leaf_all, excluded_ids=sel_ids)
            else:
                # Full tiled scan directly over chunks (ZERO torch.cat spike during prefill!)
                tile_blocks = max(64, 4096 // self.block_size)
                q_min_pos = int(q_pos_l.min().item()) if (causal and q_len > 1) else -1
                if self.codec is None:
                    for ck, cv, cpos in zip(self._page_k_chunks, self._page_v_chunks, self._page_pos_chunks):
                        nb_c = int(ck.shape[2])
                        for p0 in range(0, nb_c, tile_blocks):
                            p1 = min(nb_c, p0 + tile_blocks)
                            n_tok = (p1 - p0) * self.block_size
                            gk = ck[:, :, p0:p1, :, :].reshape(bsz, h_kv, n_tok, d).to(device, non_blocking=True)
                            gv = cv[:, :, p0:p1, :, :].reshape(bsz, h_kv, n_tok, d).to(device, non_blocking=True)
                            tile_causal = bool(causal and q_len > 1 and int(cpos[p1 - 1, -1].item()) >= q_min_pos)
                            gp = cpos[p0:p1, :].reshape(n_tok).to(device) if (tile_causal or rel_bias_fn is not None) else None
                            _accum(gk, gv, gp, is_rot=False, needs_causal=tile_causal)
                else:
                    for tq_c, cpos in zip(self._tq_page_chunks, self._page_pos_chunks):
                        nb_c = int(tq_c["k_packed"].shape[2])
                        for p0 in range(0, nb_c, tile_blocks):
                            p1 = min(nb_c, p0 + tile_blocks)
                            n_tok = (p1 - p0) * self.block_size
                            blk_sl: dict[str, torch.Tensor] = {}
                            for k_n, t_all in tq_c.items():
                                if t_all.numel() == 0:
                                    blk_sl[k_n] = t_all
                                else:
                                    c_dim = int(t_all.shape[-1])
                                    blk_sl[k_n] = t_all[:, :, p0:p1, :, :].reshape(bsz, h_kv, n_tok, c_dim).to(device, non_blocking=True)
                            kh, hk, vh, g_sc = self.codec.unpack_tile(blk_sl)
                            tile_causal = bool(causal and q_len > 1 and int(cpos[p1 - 1, -1].item()) >= q_min_pos)
                            gp = cpos[p0:p1, :].reshape(n_tok).to(device) if (tile_causal or rel_bias_fn is not None) else None
                            _accum(kh, vh, gp, is_rot=True, h_k=hk, gamma_scale=g_sc, needs_causal=tile_causal)

        # 3. Exact Recent Tail
        if self.tail_k is not None and self.tail_v is not None and self.tail_pos is not None:
            t_tot = int(self.tail_k.shape[2])
            for t0 in range(0, t_tot, 2048):
                t1 = min(t_tot, t0 + 2048)
                _accum(
                    self.tail_k[:, :, t0:t1, :],
                    self.tail_v[:, :, t0:t1, :],
                    self.tail_pos[t0:t1],
                    is_rot=False,
                    needs_causal=(causal and q_len > 1),
                )

        if self.codec is not None and not self.drop_raw_backing:
            out_rot = torch.matmul(acc_rt.to(self.codec.dtype), self.codec.R).float()
            out = (acc_ex + out_rot) / l_run.clamp(min=1e-12)
        else:
            out = acc_ex / l_run.clamp(min=1e-12)
        return out.reshape(bsz, h_q, q_len, d).to(orig_dtype)

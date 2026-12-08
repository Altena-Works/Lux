"""Certified Upper-Bound Page Index (Quest AABB + ArkVale Ball + Exact Semigroup) & TurboQuant Recall.

Implements primary-paper KV retrieval primitives without convex-hull underestimation:
  - Quest (Tang et al., arXiv:2406.10774, ICML 2024):
      Page-level element-wise (k_min, k_max) bounding box giving exact upper bound:
          UB_box(q, B) = sum_j max(q_j * k_min[j], q_j * k_max[j]) >= max_{k in B} q^T k
  - ArkVale (Chen et al., arXiv:2407.02490, NeurIPS 2024):
      Page-level bounding sphere (center c_B, radius r_B) giving exact upper bound:
          UB_ball(q, B) = q^T c_B + r_B * ||q||_2 >= max_{k in B} q^T k
      Combined certified intersection upper bound:
          UB_cap(q, B) = min(UB_box(q, B), UB_ball(q, B)) >= max_{k in B} q^T k
  - Exact Associative Semigroup Parent Tree (for 128K-1M+ sub-millisecond 2-stage scan):
      k_min(A U B) = min(k_min(A), k_min(B)), k_max(A U B) = max(k_max(A), k_max(B))
      c_AB = 0.5 * (c_A + c_B), r_AB = max(||c_A - c_AB|| + r_A, ||c_B - c_AB|| + r_B)
      Guarantees UB_cap(q, parent) >= max_{leaf in parent} UB_cap(q, leaf) >= max_{k in parent} q^T k.
  - Per-KV-Head GQA Max Aggregation (Ada-KV, arXiv:2407.11550) + SnapKV Observation-Window
    Priority (Li et al., arXiv:2404.14469): scores each KV head independently without diluting
    retrieval heads via GQA mean pooling, and uses SnapKV purely for GPU-residency priority
    (never permanent destructive eviction).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch

from photon_r.torch_core.turboquant_kv import TurboQuantCodec


@dataclass
class UpperBoundPageDigest:
    """Exact certified upper-bound geometric digest for `N_p` pages of shape `(B, H_kv, N_p, D)`.

    In `aabb` mode (pure Quest), `center` and `radius` may be `None` to save 33% GPU digest VRAM.
    """

    k_min: torch.Tensor   # (B, H_kv, N_p, D) fp16/bf16
    k_max: torch.Tensor   # (B, H_kv, N_p, D) fp16/bf16
    center: torch.Tensor | None = None  # (B, H_kv, N_p, D) fp16/bf16
    radius: torch.Tensor | None = None  # (B, H_kv, N_p, 1) fp32

    @property
    def num_pages(self) -> int:
        return int(self.k_min.shape[2])

    def nbytes(self) -> int:
        tot = int(self.k_min.numel() * self.k_min.element_size()) + int(self.k_max.numel() * self.k_max.element_size())
        if self.center is not None:
            tot += int(self.center.numel() * self.center.element_size())
        if self.radius is not None:
            tot += int(self.radius.numel() * self.radius.element_size())
        return tot


@torch.no_grad()
def build_page_digest(
    k_pages: torch.Tensor,  # (B, H_kv, N_p, P, D) post-RoPE (or rotated!) keys
    *,
    digest_dtype: torch.dtype = torch.bfloat16,
    include_ball: bool = True,
) -> UpperBoundPageDigest:
    """Build exact per-page AABB (k_min, k_max) and optional enclosing sphere (center, radius)."""
    kf = k_pages.float()
    k_min = kf.amin(dim=-2)  # (B, H_kv, N_p, D)
    k_max = kf.amax(dim=-2)  # (B, H_kv, N_p, D)
    # Certified magnitude-aware cast margin: covers bf16 2^-8 rounding even on massive-key channels
    if digest_dtype != torch.float32:
        eps_cast = torch.maximum(k_min.abs(), k_max.abs()) * (2.0**-7) + 1e-4
        k_min_out = (k_min - eps_cast).to(digest_dtype).contiguous()
        k_max_out = (k_max + eps_cast).to(digest_dtype).contiguous()
    else:
        k_min_out = k_min.contiguous()
        k_max_out = k_max.contiguous()
    if not include_ball:
        return UpperBoundPageDigest(
            k_min=k_min_out,
            k_max=k_max_out,
            center=None,
            radius=None,
        )
    center = kf.mean(dim=-2)  # (B, H_kv, N_p, D)
    center_out = center.to(digest_dtype).contiguous()
    # Compute enclosing radius around the ACTUAL stored center so bf16 center rounding cannot break UB!
    diff = kf - center_out.float().unsqueeze(-2)
    radius = torch.linalg.vector_norm(diff, dim=-1).amax(dim=-1, keepdim=True) * 1.005 + 1e-4  # (B, H_kv, N_p, 1)
    return UpperBoundPageDigest(
        k_min=k_min_out,
        k_max=k_max_out,
        center=center_out,
        radius=radius.to(torch.float32).contiguous(),
    )


@torch.no_grad()
def merge_semigroup_digests(
    digest: UpperBoundPageDigest,
    group_size: int,
) -> UpperBoundPageDigest:
    """Exact associative semigroup reduction of `group_size` leaf pages into parent digests.

    Guarantees UB_cap(q, parent) >= max_{leaf in parent} UB_cap(q, leaf) >= max_{k in parent} q^T k!
    """
    bsz, h_kv, n_p, d = digest.k_min.shape
    g = int(group_size)
    n_full = (n_p // g) * g
    if n_full == 0:
        return digest
    rem = n_p - n_full
    km = digest.k_min[:, :, :n_full, :].view(bsz, h_kv, n_full // g, g, d)
    kx = digest.k_max[:, :, :n_full, :].view(bsz, h_kv, n_full // g, g, d)
    p_min = km.amin(dim=3)
    p_max = kx.amax(dim=3)
    has_ball = (digest.center is not None) and (digest.radius is not None)
    p_cen = None
    p_rad = None
    if has_ball:
        assert digest.center is not None and digest.radius is not None
        ct = digest.center[:, :, :n_full, :].float().view(bsz, h_kv, n_full // g, g, d)
        rd = digest.radius[:, :, :n_full, :].float().view(bsz, h_kv, n_full // g, g, 1)
        p_cen = ct.mean(dim=3).to(digest.center.dtype)
        dist = torch.linalg.vector_norm(ct - p_cen.float().unsqueeze(3), dim=-1, keepdim=True)
        p_rad = (dist + rd).amax(dim=3) * 1.005 + 1e-4

    if rem > 0:
        km_r = digest.k_min[:, :, n_full:, :].amin(dim=2, keepdim=True)
        kx_r = digest.k_max[:, :, n_full:, :].amax(dim=2, keepdim=True)
        p_min = torch.cat([p_min, km_r], dim=2)
        p_max = torch.cat([p_max, kx_r], dim=2)
        if has_ball:
            assert digest.center is not None and digest.radius is not None and p_cen is not None and p_rad is not None
            ct_r = digest.center[:, :, n_full:, :].float()
            rd_r = digest.radius[:, :, n_full:, :].float()
            pc_r = ct_r.mean(dim=2, keepdim=True).to(digest.center.dtype)
            pr_r = (torch.linalg.vector_norm(ct_r - pc_r.float(), dim=-1, keepdim=True) + rd_r).amax(dim=2, keepdim=True) * 1.005 + 1e-4
            p_cen = torch.cat([p_cen, pc_r], dim=2)
            p_rad = torch.cat([p_rad, pr_r], dim=2)

    return UpperBoundPageDigest(
        k_min=p_min.contiguous(),
        k_max=p_max.contiguous(),
        center=(p_cen.to(digest.center.dtype).contiguous() if (has_ball and p_cen is not None and digest.center is not None) else None),
        radius=(p_rad.to(torch.float32).contiguous() if (has_ball and p_rad is not None) else None),
    )


@torch.no_grad()
def score_pages_upper_bound(
    q: torch.Tensor,  # (B, H_q, Q, D) in SAME basis as digest (post-RoPE or rotated)
    digest: UpperBoundPageDigest,
    *,
    mode: str = "aabb_cap_ball",  # "aabb" (Quest) | "ball" (ArkVale sphere) | "aabb_cap_ball" (tightest!)
    gqa_reduce: str = "max",      # "max" (Ada-KV GQA-safe) | "mean"
    q_reduce: str = "max",        # "max" | "mean" across observation window Q
) -> torch.Tensor:
    """Compute certified upper-bound page scores per KV head of shape `(B, H_kv, N_p)`.

    Vectorized algebraic identity for AABB (no 5D broadcast!):
        sum_j max(q_j * k_min[j], q_j * k_max[j])
        = sum_j (q_pos_j * k_max[j] + q_neg_j * k_min[j])
        = q_pos @ k_max^T + q_neg @ k_min^T    (TWO Tensor-Core GEMMs!)
    """
    bsz, h_q, q_len, d = q.shape
    h_kv = int(digest.k_min.shape[1])
    group = h_q // h_kv
    q_f = q.reshape(bsz, h_kv, group * q_len, d)
    q_dt = q_f.to(digest.k_min.dtype)

    ub_box = None
    ub_ball = None
    if mode in ("aabb", "aabb_cap_ball"):
        q_pos = torch.clamp(q_dt, min=0.0)
        q_neg = torch.clamp(q_dt, max=0.0)
        # Fast Tensor-Core GEMM formulation of Quest AABB upper bound!
        ub_box = (
            torch.matmul(q_pos, digest.k_max.transpose(-1, -2)).float()
            + torch.matmul(q_neg, digest.k_min.transpose(-1, -2)).float()
        )  # (B, H_kv, G*Q, N_p)

    if mode in ("ball", "aabb_cap_ball"):
        assert digest.center is not None and digest.radius is not None, "Ball digest required for ball/aabb_cap_ball mode"
        q_norm = torch.linalg.vector_norm(q_f.float(), dim=-1, keepdim=True)  # (B, H_kv, G*Q, 1)
        dot_c = torch.matmul(q_dt, digest.center.transpose(-1, -2)).float()   # (B, H_kv, G*Q, N_p)
        # radius: (B, H_kv, N_p, 1) -> (B, H_kv, 1, N_p)
        ub_ball = dot_c + q_norm * digest.radius.squeeze(-1).unsqueeze(2)

    if mode == "aabb":
        ub = ub_box
    elif mode == "ball":
        ub = ub_ball
    else:
        assert ub_box is not None and ub_ball is not None
        ub = torch.minimum(ub_box, ub_ball)

    assert ub is not None
    # Shape: (B, H_kv, G, Q, N_p)
    ub = ub.view(bsz, h_kv, group, q_len, -1)
    # Reduce over observation window Q first, then GQA group G
    if q_len > 1:
        ub = ub.amax(dim=3) if q_reduce == "max" else ub.mean(dim=3)
    else:
        ub = ub.squeeze(3)
    # Reduce over GQA group G -> (B, H_kv, N_p)
    if group > 1:
        scores = ub.amax(dim=2) if gqa_reduce == "max" else ub.mean(dim=2)
    else:
        scores = ub.squeeze(2)
    return scores * (1.0 / math.sqrt(float(d)))


class UpperBoundPagedKVCache:
    """Unified ArkVale / Quest / TurboQuant Per-KV-Head Paged KV Cache.

    Stores fixed-size pages (`page_size`, default 32) in either:
      - Exact BF16 (for textbook Quest / ArkVale baseline comparison), OR
      - TurboQuant packed uint8 (on GPU or CPU RAM for 128K-1M scale).
    Maintains AABB + optional Ball digests in post-RoPE space with magnitude-aware BF16 widening
    so upper-bound scoring preserves `ub >= max q·k` under 16-bit casts.
    """

    def __init__(
        self,
        *,
        page_size: int = 32,
        sink_tokens: int = 16,
        recent_window: int = 128,
        codec: TurboQuantCodec | None = None,
        offload_pages_to_cpu: bool = False,
        digest_mode: str = "aabb_cap_ball",
        parent_group: int = 16,
    ) -> None:
        if codec is not None and codec.dtype != torch.bfloat16:
            raise ValueError(f"UpperBoundPagedKVCache requires bfloat16 codec, got {codec.dtype}")
        self.page_size = int(page_size)
        self.sink_tokens = int(sink_tokens)
        self.recent_window = int(recent_window)
        self.codec = codec
        self.offload_pages_to_cpu = bool(offload_pages_to_cpu)
        self.digest_mode = digest_mode
        self.parent_group = int(parent_group)

        self.total_tokens: int = 0
        self.sink_k: torch.Tensor | None = None
        self.sink_v: torch.Tensor | None = None
        self.sink_pos: torch.Tensor | None = None
        self.tail_k: torch.Tensor | None = None
        self.tail_v: torch.Tensor | None = None
        self.tail_pos: torch.Tensor | None = None

        # Paged cold storage: each page holds exactly `page_size` tokens
        # Stored in chunked lists then lazily concatenated into contiguous tensors for fast gather!
        self._page_k_chunks: list[torch.Tensor] = []  # BF16 mode: (B, H_kv, N_c, P, D)
        self._page_v_chunks: list[torch.Tensor] = []
        self._page_pos_chunks: list[torch.Tensor] = []  # (N_c, P) long positions (for rel_bias_fn e.g. Inkling-2)
        self._tq_page_chunks: list[dict[str, torch.Tensor]] = []  # TQ mode: packed (B, H_kv, N_c, P, ...)
        self._digest_chunks: list[UpperBoundPageDigest] = []
        self._num_pages: int = 0

        # Cached contiguous views (invalidated on append)
        self._dirty: bool = True
        self._digest_all: UpperBoundPageDigest | None = None
        self._parent_digest: UpperBoundPageDigest | None = None
        self._bf16_k_all: torch.Tensor | None = None
        self._bf16_v_all: torch.Tensor | None = None
        self._page_pos_all: torch.Tensor | None = None
        self._tq_all: dict[str, torch.Tensor] | None = None

    @property
    def num_pages(self) -> int:
        return self._num_pages

    def _consolidate(self) -> None:
        if not self._dirty or self._num_pages == 0:
            self._dirty = False
            return
        has_ball = self._digest_chunks[0].center is not None
        self._digest_all = UpperBoundPageDigest(
            k_min=torch.cat([d.k_min for d in self._digest_chunks], dim=2),
            k_max=torch.cat([d.k_max for d in self._digest_chunks], dim=2),
            center=(torch.cat([d.center for d in self._digest_chunks if d.center is not None], dim=2) if has_ball else None),
            radius=(torch.cat([d.radius for d in self._digest_chunks if d.radius is not None], dim=2) if has_ball else None),
        )
        if self._num_pages >= self.parent_group * 4:
            self._parent_digest = merge_semigroup_digests(self._digest_all, self.parent_group)
        else:
            self._parent_digest = None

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
        self._digest_chunks = [self._digest_all]
        if self._page_pos_chunks:
            self._page_pos_all = torch.cat(self._page_pos_chunks, dim=0)
            self._page_pos_chunks = [self._page_pos_all]
        self._dirty = False

    def nbytes_summary(self) -> dict[str, int]:
        self._consolidate()
        gpu_b = 0
        cpu_b = 0
        digest_b = 0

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
        if self._digest_all is not None:
            digest_b += self._digest_all.nbytes()
            for t in (self._digest_all.k_min, self._digest_all.k_max, self._digest_all.center, self._digest_all.radius):
                _add(t)
        if self._parent_digest is not None:
            digest_b += self._parent_digest.nbytes()
            for t in (self._parent_digest.k_min, self._parent_digest.k_max, self._parent_digest.center, self._parent_digest.radius):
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
            "digest_bytes": digest_b,
            "total_bytes": gpu_b + cpu_b,
        }

    @torch.no_grad()
    def append(self, k_rot: torch.Tensor, v: torch.Tensor, pos: torch.Tensor) -> None:
        """Append post-RoPE K, V `(B, H_kv, T, D)` and page overflow with upper-bound digests."""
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

        # 2. Exact Tail
        if self.tail_k is None:
            self.tail_k = k_bf.contiguous()
            self.tail_v = v_bf.contiguous()
            self.tail_pos = pos_l.contiguous()
        else:
            self.tail_k = torch.cat([self.tail_k, k_bf], dim=2)
            self.tail_v = torch.cat([self.tail_v, v_bf], dim=2)
            self.tail_pos = torch.cat([self.tail_pos, pos_l], dim=0)

        # 3. Flush completed pages beyond recent_window
        avail = int(self.tail_k.shape[2]) - self.recent_window
        n_new_pages = avail // self.page_size
        if n_new_pages <= 0:
            return
        n_tok = n_new_pages * self.page_size
        bsz, h_kv, _, d = self.tail_k.shape
        fk = self.tail_k[:, :, :n_tok, :].view(bsz, h_kv, n_new_pages, self.page_size, d)
        fv = self.tail_v[:, :, :n_tok, :].view(bsz, h_kv, n_new_pages, self.page_size, d)
        fpos = self.tail_pos[:n_tok].view(n_new_pages, self.page_size).contiguous()
        self._page_pos_chunks.append(fpos)

        # Build exact upper-bound digest in post-RoPE space (skip ball tensors in pure AABB mode -> -33% GPU RAM!)
        need_ball = self.digest_mode in ("ball", "aabb_cap_ball")
        if self.codec is None:
            dig = build_page_digest(fk, digest_dtype=torch.bfloat16, include_ball=need_ball)
            if self.offload_pages_to_cpu:
                self._page_k_chunks.append(fk.to("cpu", non_blocking=False))
                self._page_v_chunks.append(fv.to("cpu", non_blocking=False))
            else:
                self._page_k_chunks.append(fk.contiguous())
                self._page_v_chunks.append(fv.contiguous())
        else:
            # Build digest directly on post-RoPE keys (matches q_rot directly in score_pages_upper_bound!)
            dig = build_page_digest(fk, digest_dtype=torch.bfloat16, include_ball=need_ball)
            tq_blk = self.codec.quantize_kv(fk, fv)  # shapes: (B, H_kv, N_p, P, ...)
            if self.offload_pages_to_cpu:
                tq_blk = {k_n: t.to("cpu", non_blocking=False) for k_n, t in tq_blk.items()}
            self._tq_page_chunks.append(tq_blk)

        self._digest_chunks.append(dig)
        self._num_pages += n_new_pages
        self._dirty = True

        self.tail_k = self.tail_k[:, :, n_tok:, :].contiguous()
        self.tail_v = self.tail_v[:, :, n_tok:, :].contiguous()
        self.tail_pos = self.tail_pos[n_tok:].contiguous()

    @torch.no_grad()
    def select_topk_pages_per_head(
        self,
        q_rot: torch.Tensor,  # (B, H_q, Q_obs, D)
        top_k_pages: int,
        *,
        top_parents: int = 32,
    ) -> torch.Tensor:
        """Select top-K page indices INDEPENDENTLY per KV head: returns `(B, H_kv, K_eff)` long."""
        self._consolidate()
        assert self._digest_all is not None
        bsz, h_kv = int(q_rot.shape[0]), int(self._digest_all.k_min.shape[1])
        n_p = self._num_pages
        k_eff = min(int(top_k_pages), n_p)
        if k_eff >= n_p:
            return torch.arange(n_p, device=q_rot.device, dtype=torch.long).view(1, 1, n_p).expand(bsz, h_kv, n_p)

        # 2-stage hierarchical upper-bound pruning when very long (> 4096 pages)
        if n_p > 4096 and self._parent_digest is not None and self._parent_digest.num_pages > top_parents:
            p_scores = score_pages_upper_bound(q_rot, self._parent_digest, mode=self.digest_mode, gqa_reduce="max", q_reduce="max")
            # Ensure enough candidate leaves: at least max(top_parents, ceil(2 * k_eff / group))
            n_par_sel = min(self._parent_digest.num_pages, max(int(top_parents), (2 * k_eff + self.parent_group - 1) // self.parent_group))
            top_pids = torch.topk(p_scores, k=n_par_sel, dim=-1).indices  # (B, H_kv, n_par_sel)
            # Expand parent IDs to leaf IDs per head and mask padded tail leaves (prevents duplicates!)
            offs = torch.arange(self.parent_group, device=q_rot.device, dtype=torch.long).view(1, 1, 1, self.parent_group)
            cand_leaves = (top_pids.unsqueeze(-1) * self.parent_group + offs).reshape(bsz, h_kv, -1)
            valid_mask = cand_leaves < n_p
            cand_clamped = cand_leaves.clamp(max=n_p - 1)
            idx_exp = cand_clamped.unsqueeze(-1).expand(-1, -1, -1, self._digest_all.k_min.shape[-1])
            sub_dig = UpperBoundPageDigest(
                k_min=self._digest_all.k_min.gather(2, idx_exp),
                k_max=self._digest_all.k_max.gather(2, idx_exp),
                center=(self._digest_all.center.gather(2, idx_exp) if self._digest_all.center is not None else None),
                radius=(self._digest_all.radius.gather(2, cand_clamped.unsqueeze(-1)) if self._digest_all.radius is not None else None),
            )
            sub_scores = score_pages_upper_bound(q_rot, sub_dig, mode=self.digest_mode, gqa_reduce="max", q_reduce="max")
            sub_scores = sub_scores.masked_fill(~valid_mask, -1e30)
            sub_top = torch.topk(sub_scores, k=min(k_eff, int(sub_scores.shape[-1])), dim=-1).indices
            return cand_clamped.gather(2, sub_top)

        scores = score_pages_upper_bound(q_rot, self._digest_all, mode=self.digest_mode, gqa_reduce="max", q_reduce="max")
        return torch.topk(scores, k=k_eff, dim=-1).indices

    @torch.no_grad()
    def attention_forward(
        self,
        q_rot: torch.Tensor,   # (B, H_q, Q, D)
        q_pos: torch.Tensor,   # (Q,)
        *,
        top_k_pages: int | None = None,  # None -> full dense over all pages!
        causal: bool = True,
        q_subtile: int = 512,
        fixed_page_ids: torch.Tensor | None = None,  # Optional pre-selected SnapKV/obs-window pages `(B, H_kv, K)`
        attn_sink: torch.Tensor | None = None,  # Optional dynamic/learned attention sink `(B, H_q, Q, 1)` or `(H_q,)`
        rel_bias_fn: Any = None,  # Optional callable `(q_pos, k_pos) -> (B, H_q, Q, K_seg)` (e.g. Inkling-2)
    ) -> torch.Tensor:
        """Per-KV-Head Sparse (or Full) Online-Softmax Attention over Sink + Recalled Pages + Exact Tail."""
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
        q_r_gqd = torch.matmul(q_gqd, self.codec.R_T) if self.codec is not None else None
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
                        rb = rel_bias_fn(q_pos_l[q0:q1], k_pos).float().view(bsz, h_kv, group, ql, -1)
                        sc = sc + rb
                    else:
                        # Per-KV-head positions (B, H_kv, K_seg) during sparse gather (B=1)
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
                t_max = sc.max(dim=-1, keepdim=True).values
                m_prev = m_run[:, :, :, q0:q1, :]
                m_new = torch.maximum(m_prev, t_max)
                alpha = torch.exp(m_prev - m_new)
                p = torch.exp(sc - m_new)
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

        # 1. Exact Sink
        if self.sink_k is not None and self.sink_v is not None and self.sink_pos is not None:
            _accum(self.sink_k, self.sink_v, self.sink_pos, is_rot=False, needs_causal=(causal and q_len > 1))

        # 2. Paged Cold Context (either Full tiled scan or Per-KV-Head Upper-Bound Top-K Recall!)
        if self._num_pages > 0:
            if fixed_page_ids is not None:
                sel_ids = fixed_page_ids
            elif top_k_pages is not None and top_k_pages < self._num_pages:
                sel_ids = self.select_topk_pages_per_head(q_rot, top_k_pages=top_k_pages)
            else:
                sel_ids = None

            if sel_ids is not None:
                # Consolidate lazily ONCE only when sparse page gather is actually needed!
                self._consolidate()
                # Gather ONLY the recalled top-K pages per KV head!
                k_sel = int(sel_ids.shape[-1])
                sparse_causal = bool(causal and q_len > 1)
                sel_k_pos = None
                if (rel_bias_fn is not None or sparse_causal) and self._page_pos_all is not None:
                    # self._page_pos_all: (N_p, P) -> gather per head: (B, H_kv, k_sel * P)
                    sel_k_pos = self._page_pos_all[sel_ids.to(self._page_pos_all.device)].reshape(
                        bsz, h_kv, k_sel * self.page_size
                    ).to(device)
                if self.codec is None:
                    assert self._bf16_k_all is not None and self._bf16_v_all is not None
                    src_dev = self._bf16_k_all.device
                    idx_s = sel_ids.to(src_dev)
                    idx_5d = idx_s.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, self.page_size, d)
                    gk = self._bf16_k_all.gather(2, idx_5d).reshape(bsz, h_kv, k_sel * self.page_size, d).to(device, non_blocking=True)
                    gv = self._bf16_v_all.gather(2, idx_5d).reshape(bsz, h_kv, k_sel * self.page_size, d).to(device, non_blocking=True)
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
                            # t_all: (B, H_kv, N_p, P, C)
                            c_dim = int(t_all.shape[-1])
                            i5 = idx_s.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, self.page_size, c_dim)
                            blk_sel[k_n] = (
                                t_all.gather(2, i5)
                                .reshape(bsz, h_kv, k_sel * self.page_size, c_dim)
                                .to(device, non_blocking=True)
                            )
                    kh, hk, vh, g_sc = self.codec.unpack_tile(blk_sel)
                    _accum(kh, vh, sel_k_pos, is_rot=True, h_k=hk, gamma_scale=g_sc, needs_causal=sparse_causal)
            else:
                # Full tiled scan directly over chunk lists -> ZERO torch.cat copies & ZERO 2x VRAM spike during prefill!
                tile_pages = 128
                q_min_pos = int(q_pos_l.min().item()) if (causal and q_len > 1) else -1
                if self.codec is None:
                    for ck, cv, cpos in zip(self._page_k_chunks, self._page_v_chunks, self._page_pos_chunks):
                        np_c = int(ck.shape[2])
                        for p0 in range(0, np_c, tile_pages):
                            p1 = min(np_c, p0 + tile_pages)
                            n_tok = (p1 - p0) * self.page_size
                            gk = ck[:, :, p0:p1, :, :].reshape(bsz, h_kv, n_tok, d).to(device, non_blocking=True)
                            gv = cv[:, :, p0:p1, :, :].reshape(bsz, h_kv, n_tok, d).to(device, non_blocking=True)
                            tile_causal = bool(causal and q_len > 1 and int(cpos[p1 - 1, -1].item()) >= q_min_pos)
                            gp = cpos[p0:p1, :].reshape(n_tok).to(device) if (tile_causal or rel_bias_fn is not None) else None
                            _accum(gk, gv, gp, is_rot=False, needs_causal=tile_causal)
                else:
                    for tq_c, cpos in zip(self._tq_page_chunks, self._page_pos_chunks):
                        np_c = int(tq_c["k_packed"].shape[2])
                        for p0 in range(0, np_c, tile_pages):
                            p1 = min(np_c, p0 + tile_pages)
                            n_tok = (p1 - p0) * self.page_size
                            blk_sl: dict[str, torch.Tensor] = {}
                            for k_n, t_all in tq_c.items():
                                if t_all.numel() == 0:
                                    blk_sl[k_n] = t_all
                                else:
                                    c_dim = int(t_all.shape[-1])
                                    blk_sl[k_n] = (
                                        t_all[:, :, p0:p1, :, :].reshape(bsz, h_kv, n_tok, c_dim).to(device, non_blocking=True)
                                    )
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

        if self.codec is not None:
            out_rot = torch.matmul(acc_rt.to(self.codec.dtype), self.codec.R).float()
            out = (acc_ex + out_rot) / l_run.clamp(min=1e-12)
        else:
            out = acc_ex / l_run.clamp(min=1e-12)
        return out.reshape(bsz, h_q, q_len, d).to(orig_dtype)

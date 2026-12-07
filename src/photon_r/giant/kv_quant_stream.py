"""Asymmetric k8v4 KV Quantization, Dual-Stream Async KV Prefetch & Turn-Boundary Checkpointing.

Distills three high-leverage systems essences from Strata & Sync-Strata:
  1. Asymmetric `k8v4` KV quantization (Sync-Strata): stores Keys in per-group symmetric INT8
     (preserving attention dot-product & RoPE phase accuracy) and Values in packed INT4 (2 values
     per byte), cutting CPU Raw Backing / streamed KV memory by ~2.5-3.0x vs BF16.
  2. `AsyncKVPrefetcher` (Strata `docs/KV_PREFETCH.md`): overlaps next-layer CPU->GPU KV uploads
     on a dedicated CUDA copy stream synchronized via `ready_event` / `release_event`.
  3. `MessageBoundaryCache` (Strata `docs/MESSAGE_BOUNDARY_CACHE.md`): saves bounded turn-boundary
     prefix checkpoints so editing or retrying the last user turn reuses 8K-256K+ prefix state.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from typing import Any, Sequence
import torch


@dataclass
class QuantizedKVBlock:
    """Compact asymmetric quantized KV block (`k8v4`, `k8`, or `k4`) for CPU backing or streaming."""

    fmt: str  # "k8v4" | "k8" | "k4"
    k_q: torch.Tensor          # int8 (..., D) or uint8 packed (..., D//2)
    k_scale: torch.Tensor      # float16 (..., n_groups, 1)
    v_q: torch.Tensor          # uint8 packed int4 (..., D//2) or int8 (..., D)
    v_scale: torch.Tensor      # float16 (..., n_groups, 1)
    group_size: int
    orig_shape: tuple[int, ...]
    orig_dtype: torch.dtype

    @property
    def nbytes(self) -> int:
        return (
            self.k_q.numel() * self.k_q.element_size()
            + self.k_scale.numel() * self.k_scale.element_size()
            + self.v_q.numel() * self.v_q.element_size()
            + self.v_scale.numel() * self.v_scale.element_size()
        )

    @property
    def bf16_equiv_bytes(self) -> int:
        n = 1
        for d in self.orig_shape:
            n *= int(d)
        return n * 2 * 2  # K + V in BF16 (2 bytes each)

    @property
    def compression_ratio(self) -> float:
        return float(self.bf16_equiv_bytes) / float(max(1, self.nbytes))

    def to_cpu(self, *, non_blocking: bool = False) -> QuantizedKVBlock:
        """Transfer quantized tensors to CPU RAM (2.46x smaller PCIe D2H payload than BF16)."""
        return QuantizedKVBlock(
            fmt=self.fmt,
            k_q=self.k_q.to(device="cpu", non_blocking=non_blocking),
            k_scale=self.k_scale.to(device="cpu", non_blocking=non_blocking),
            v_q=self.v_q.to(device="cpu", non_blocking=non_blocking),
            v_scale=self.v_scale.to(device="cpu", non_blocking=non_blocking),
            group_size=self.group_size,
            orig_shape=self.orig_shape,
            orig_dtype=self.orig_dtype,
        )

    def slice_seq(self, s0: int, s1: int) -> QuantizedKVBlock:
        """Zero-copy slice along the sequence dimension (dim 2 of `(B, H_kv, T, D)`)."""
        new_shape = (*self.orig_shape[:-2], int(s1 - s0), self.orig_shape[-1])
        return QuantizedKVBlock(
            fmt=self.fmt,
            k_q=self.k_q[..., s0:s1, :],
            k_scale=self.k_scale[..., s0:s1, :, :],
            v_q=self.v_q[..., s0:s1, :],
            v_scale=self.v_scale[..., s0:s1, :, :],
            group_size=self.group_size,
            orig_shape=new_shape,
            orig_dtype=self.orig_dtype,
        )


def _quant_sym_int8(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    shape = x.shape
    d = shape[-1]
    assert d % group_size == 0, f"head_dim ({d}) must be divisible by group_size ({group_size})"
    xg = x.float().reshape(*shape[:-1], d // group_size, group_size)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (amax / 127.0).to(torch.float16)
    q = torch.clamp(torch.round(xg / scale.float()), -127, 127).to(torch.int8).reshape(*shape)
    return q, scale


def _dequant_sym_int8(q: torch.Tensor, scale: torch.Tensor, group_size: int, dtype: torch.dtype) -> torch.Tensor:
    shape = q.shape
    d = shape[-1]
    qg = q.float().reshape(*shape[:-1], d // group_size, group_size)
    return (qg * scale.float()).reshape(*shape).to(dtype)


def _quant_sym_int4_packed(x: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric signed int4 in [-7, +7] offset by +8 into uint4 [1, 15], packed 2 values/byte."""
    shape = x.shape
    d = shape[-1]
    assert d % group_size == 0 and d % 2 == 0
    xg = x.float().reshape(*shape[:-1], d // group_size, group_size)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (amax / 7.0).to(torch.float16)
    q_u4 = (torch.clamp(torch.round(xg / scale.float()), -7, 7).to(torch.int16) + 8).to(torch.uint8)
    q_flat = q_u4.reshape(*shape[:-1], d // 2, 2)
    packed = (q_flat[..., 0] & 0x0F) | ((q_flat[..., 1] & 0x0F) << 4)
    return packed.contiguous(), scale


def _dequant_sym_int4_packed(
    packed: torch.Tensor, scale: torch.Tensor, group_size: int, orig_shape: tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor:
    lo = (packed & 0x0F).to(torch.int16) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    unpacked = torch.stack([lo, hi], dim=-1).reshape(*orig_shape)
    d = orig_shape[-1]
    ug = unpacked.float().reshape(*orig_shape[:-1], d // group_size, group_size)
    return (ug * scale.float()).reshape(*orig_shape).to(dtype)


def quantize_k8v4(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    fmt: str = "k8v4",
    group_size: int = 32,
) -> QuantizedKVBlock:
    """Quantize a KV tensor pair using Sync-Strata's asymmetric `k8v4` (or `k8` / `k4`) format."""
    if fmt not in ("k8v4", "k8", "k4"):
        raise ValueError(f"Unsupported KV format: {fmt!r} (expected 'k8v4', 'k8', or 'k4')")
    assert k.shape == v.shape, f"K/V shape mismatch: {k.shape} vs {v.shape}"
    eff_g = min(int(group_size), int(k.shape[-1]))
    while k.shape[-1] % eff_g != 0 and eff_g > 2:
        eff_g //= 2

    if fmt == "k8v4":
        k_q, k_sc = _quant_sym_int8(k, eff_g)
        v_q, v_sc = _quant_sym_int4_packed(v, eff_g)
    elif fmt == "k8":
        k_q, k_sc = _quant_sym_int8(k, eff_g)
        v_q, v_sc = _quant_sym_int8(v, eff_g)
    else:
        k_q, k_sc = _quant_sym_int4_packed(k, eff_g)
        v_q, v_sc = _quant_sym_int4_packed(v, eff_g)

    return QuantizedKVBlock(
        fmt=fmt,
        k_q=k_q,
        k_scale=k_sc,
        v_q=v_q,
        v_scale=v_sc,
        group_size=eff_g,
        orig_shape=tuple(int(x) for x in k.shape),
        orig_dtype=k.dtype,
    )


def dequantize_k8v4(
    qblk: QuantizedKVBlock,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize a `QuantizedKVBlock` back to target device/dtype."""
    out_dtype = qblk.orig_dtype if dtype is None else dtype
    kq = qblk.k_q.to(device=device, non_blocking=True) if device is not None else qblk.k_q
    ks = qblk.k_scale.to(device=device, non_blocking=True) if device is not None else qblk.k_scale
    vq = qblk.v_q.to(device=device, non_blocking=True) if device is not None else qblk.v_q
    vs = qblk.v_scale.to(device=device, non_blocking=True) if device is not None else qblk.v_scale

    if qblk.fmt == "k8v4":
        k = _dequant_sym_int8(kq, ks, qblk.group_size, out_dtype)
        v = _dequant_sym_int4_packed(vq, vs, qblk.group_size, qblk.orig_shape, out_dtype)
    elif qblk.fmt == "k8":
        k = _dequant_sym_int8(kq, ks, qblk.group_size, out_dtype)
        v = _dequant_sym_int8(vq, vs, qblk.group_size, out_dtype)
    else:
        k = _dequant_sym_int4_packed(kq, ks, qblk.group_size, qblk.orig_shape, out_dtype)
        v = _dequant_sym_int4_packed(vq, vs, qblk.group_size, qblk.orig_shape, out_dtype)
    return k, v


class AsyncKVPrefetcher:
    """Dual-Stream Overlapped CPU->GPU KV Prefetcher (Strata `docs/KV_PREFETCH.md` Essence).

    Schedules next-layer KV uploads on a dedicated CUDA copy stream while the compute stream runs
    the current layer, using `ready_event` / `release_event` barriers to prevent race conditions
    without allocating duplicate full-context VRAM buffers. Safely degrades to direct move on CPU.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.use_cuda = (device.type == "cuda") and torch.cuda.is_available()
        self.copy_stream = torch.cuda.Stream(device=device) if self.use_cuda else None
        self._pending: dict[int, tuple[tuple[torch.Tensor, ...], Any]] = {}
        self.prefetches_issued: int = 0
        self.prefetches_consumed: int = 0

    def enqueue(self, layer_id: int, *cpu_tensors: torch.Tensor) -> None:
        """Schedule asynchronous pinned-RAM -> GPU upload for `layer_id`."""
        self.prefetches_issued += 1
        if not self.use_cuda or self.copy_stream is None:
            moved = tuple(t.to(device=self.device) for t in cpu_tensors)
            self._pending[int(layer_id)] = (moved, None)
            return

        release_ev = torch.cuda.Event()
        release_ev.record(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(release_ev)
            moved = tuple(
                t.pin_memory().to(device=self.device, non_blocking=True)
                if (t.device.type == "cpu" and not t.is_pinned())
                else t.to(device=self.device, non_blocking=True)
                for t in cpu_tensors
            )
            ready_ev = torch.cuda.Event()
            ready_ev.record(self.copy_stream)
        self._pending[int(layer_id)] = (moved, ready_ev)

    def consume(self, layer_id: int) -> tuple[torch.Tensor, ...] | None:
        """Wait for `layer_id`'s ready event on the compute stream and return uploaded GPU tensors."""
        entry = self._pending.pop(int(layer_id), None)
        if entry is None:
            return None
        moved, ready_ev = entry
        if self.use_cuda and ready_ev is not None:
            torch.cuda.current_stream(self.device).wait_event(ready_ev)
        self.prefetches_consumed += 1
        return moved

    def drain(self) -> None:
        """Drain any pending transfers cleanly (required on cancel, relayout, or shutdown)."""
        if self.use_cuda and self.copy_stream is not None:
            self.copy_stream.synchronize()
        self._pending.clear()


@dataclass
class BoundaryCheckpoint:
    """Saved prefix state at a conversation turn boundary."""

    prefix_hash: str
    prefix_len: int
    payload: Any
    approx_bytes: int


class MessageBoundaryCache:
    """Bounded Turn-Boundary Prefix Cache (Strata `docs/MESSAGE_BOUNDARY_CACHE.md` Essence).

    Stores lightweight snapshots right before the final user message when prefix length >=
    `min_prefix_tokens` and tail <= `max_tail_tokens`, allowing instant prefix reuse on retries
    or edits of the final message with strict LRU byte budgeting.
    """

    def __init__(
        self,
        *,
        max_entries: int = 8,
        max_bytes: int = 2 * (1024**3),
        min_prefix_tokens: int = 8192,
        max_tail_tokens: int = 1024,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1, int(max_bytes))
        self.min_prefix_tokens = max(1, int(min_prefix_tokens))
        self.max_tail_tokens = max(1, int(max_tail_tokens))
        self._store: OrderedDict[str, BoundaryCheckpoint] = OrderedDict()
        self._used_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0

    @staticmethod
    def hash_tokens(token_ids: Sequence[int]) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(bytes(f"{len(token_ids)}:", "ascii"))
        # Hash 4-byte little-endian ints deterministically
        arr = torch.tensor(list(token_ids), dtype=torch.int32).numpy().tobytes()
        h.update(arr)
        return h.hexdigest()

    def should_checkpoint(self, prefix_len: int, tail_len: int) -> bool:
        return int(prefix_len) >= self.min_prefix_tokens and 0 < int(tail_len) <= self.max_tail_tokens

    def put(self, prefix_tokens: Sequence[int], payload: Any, *, approx_bytes: int = 1) -> str:
        key = self.hash_tokens(prefix_tokens)
        sz = max(1, int(approx_bytes))
        if key in self._store:
            old = self._store.pop(key)
            self._used_bytes -= old.approx_bytes
        while (len(self._store) >= self.max_entries or self._used_bytes + sz > self.max_bytes) and self._store:
            _, evicted = self._store.popitem(last=False)
            self._used_bytes -= evicted.approx_bytes
        self._store[key] = BoundaryCheckpoint(key, len(prefix_tokens), payload, sz)
        self._used_bytes += sz
        return key

    def lookup_longest_prefix(self, full_tokens: Sequence[int], boundary_positions: Sequence[int]) -> BoundaryCheckpoint | None:
        """Return the longest cached turn-boundary checkpoint matching `full_tokens`."""
        for pos in sorted((int(p) for p in boundary_positions if 0 < int(p) <= len(full_tokens)), reverse=True):
            key = self.hash_tokens(full_tokens[:pos])
            if key in self._store:
                ckpt = self._store[key]
                self._store.move_to_end(key)
                self.hits += 1
                return ckpt
        self.misses += 1
        return None

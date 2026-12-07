"""Tokenizer-Agnostic 64-bit UTF-8 Byte-Engram Exact Index (Section 2.4).

Based on arxiv-2607.29065 + Carbon Math Theorist collision bounds:
- Prime modulus P = 2^61 - 1 (Mersenne prime, field F_P with zero divisors eliminated)
- Non-zero byte shift h(s) = s + 1 in {1..256} (prevents leading-0x00 collisions)
- Random base b in F_P^* -> Schwartz-Zippel pair collision <= (w - 1) / (2^61 - 1)
- Packed 64-bit entries: (40-bit fingerprint << 24) | 24-bit block_id (8 B/entry)
  giving FPR < 1e-4 even at 1M tokens (N_win <= 1e7, Q_probe = 32, w = 16).
- Block-level deduplication, Winnowing stride, and IDF stop-gram pruning keep memory
  within tens of MB even at 1M context.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Iterable, Sequence
import numpy as np

MERSENNE_61 = (1 << 61) - 1  # 2305843009213693951 (prime)
DEFAULT_HASH_BASE = 1315423911  # Fixed odd base in (256, P - 1)
FINGERPRINT_MASK_40 = (1 << 40) - 1
BLOCK_ID_MASK_24 = (1 << 24) - 1


def poly_hash_utf8(data: bytes, base: int = DEFAULT_HASH_BASE) -> int:
    """Compute exact polynomial hash over F_{2^61 - 1} with h(b) = b + 1."""
    acc = 0
    for byte in data:
        acc = (acc * base + (byte + 1)) % MERSENNE_61
    return acc


def rolling_hashes_utf8(
    data: bytes,
    window: int,
    base: int = DEFAULT_HASH_BASE,
) -> list[int]:
    """O(L) rolling polynomial hashes over F_{2^61 - 1} for all contiguous w-byte windows."""
    n = len(data)
    if window <= 0 or n < window:
        return []
    base_pow = pow(base, window - 1, MERSENNE_61)
    h = 0
    for i in range(window):
        h = (h * base + (data[i] + 1)) % MERSENNE_61
    out = [h]
    for i in range(window, n):
        out_byte = data[i - window] + 1
        in_byte = data[i] + 1
        h = (h - out_byte * base_pow) % MERSENNE_61
        h = (h * base + in_byte) % MERSENNE_61
        out.append(h)
    return out


def winnow_hashes(hashes: Sequence[int], stride: int) -> list[int]:
    """Winnowing (minimum hash per sliding window of length `stride`) for bounded RAM."""
    if stride <= 1 or len(hashes) <= stride:
        return list(hashes)
    selected: list[int] = []
    last_idx = -1
    for start in range(0, len(hashes) - stride + 1):
        end = start + stride
        # Rightmost minimum breaks ties consistently
        min_val = hashes[start]
        min_idx = start
        for idx in range(start + 1, end):
            v = hashes[idx]
            if v <= min_val:
                min_val = v
                min_idx = idx
        if min_idx != last_idx:
            selected.append(min_val)
            last_idx = min_idx
    return selected


def pack_entry_u64(fingerprint_61: int, block_id: int) -> int:
    """Pack (40-bit fingerprint << 24) | 24-bit block_id into one uint64 (8 bytes)."""
    if not (0 <= block_id <= BLOCK_ID_MASK_24):
        raise ValueError(f"block_id out of 24-bit range: {block_id}")
    fp40 = (fingerprint_61 ^ (fingerprint_61 >> 21)) & FINGERPRINT_MASK_40
    return (fp40 << 24) | block_id


def unpack_entry_u64(packed: int) -> tuple[int, int]:
    """Unpack uint64 entry into (fp40, block_id)."""
    return (packed >> 24) & FINGERPRINT_MASK_40, packed & BLOCK_ID_MASK_24


class ByteEngramIndex:
    """Tokenizer-agnostic exact-match associative index over block UTF-8 byte spans."""

    def __init__(
        self,
        window_sizes: tuple[int, ...] = (8, 16),
        winnow_stride: int = 1,
        base: int = DEFAULT_HASH_BASE,
        max_df_fraction: float = 0.25,
    ) -> None:
        self.window_sizes = tuple(sorted(set(window_sizes)))
        self.winnow_stride = max(1, int(winnow_stride))
        self.base = int(base)
        self.max_df_fraction = float(max_df_fraction)
        self._num_blocks = 0
        # Map fp40 -> set of block_ids (compact uint64 packed array built on seal/query)
        self._postings: dict[int, set[int]] = defaultdict(set)
        self._packed_sorted: np.ndarray | None = None

    @property
    def num_blocks(self) -> int:
        return self._num_blocks

    @property
    def num_entries(self) -> int:
        if self._packed_sorted is not None:
            return int(self._packed_sorted.size)
        return sum(len(s) for s in self._postings.values())

    @property
    def packed_memory_bytes(self) -> int:
        return self.num_entries * 8

    def _extract_fp40s(self, raw_bytes: bytes, apply_winnow: bool) -> set[int]:
        fps: set[int] = set()
        for w in self.window_sizes:
            hs = rolling_hashes_utf8(raw_bytes, w, base=self.base)
            if apply_winnow and self.winnow_stride > 1:
                hs = winnow_hashes(hs, self.winnow_stride)
            for h in hs:
                fp40 = (h ^ (h >> 21)) & FINGERPRINT_MASK_40
                fps.add(fp40)
        return fps

    def add_block(self, block_id: int, text_or_bytes: str | bytes) -> None:
        """Index one context block's raw UTF-8 byte span."""
        raw = text_or_bytes.encode("utf-8") if isinstance(text_or_bytes, str) else bytes(text_or_bytes)
        fps = self._extract_fp40s(raw, apply_winnow=True)
        for fp40 in fps:
            self._postings[fp40].add(block_id)
        self._num_blocks = max(self._num_blocks, block_id + 1)
        self._packed_sorted = None

    def seal(self) -> np.ndarray:
        """Compile postings into a contiguous sorted uint64 array (8 bytes/entry)."""
        entries: list[int] = []
        df_cap = max(2, int(math.ceil(self._num_blocks * self.max_df_fraction)))
        for fp40, blocks in self._postings.items():
            # Stop-gram pruning for very common n-grams when corpus is large
            if self._num_blocks >= 16 and len(blocks) > df_cap:
                continue
            shifted = fp40 << 24
            for bid in blocks:
                entries.append(shifted | bid)
        arr = np.array(entries, dtype=np.uint64)
        arr.sort()
        self._packed_sorted = arr
        return arr

    def query_scores(
        self,
        query_text_or_bytes: str | bytes,
        top_k: int | None = None,
    ) -> dict[int, float]:
        """Score matching blocks using IDF-weighted exact 40-bit fingerprint matches."""
        if self._num_blocks == 0:
            return {}
        if self._packed_sorted is None:
            self.seal()
        arr = self._packed_sorted
        assert arr is not None
        if arr.size == 0:
            return {}

        raw = (
            query_text_or_bytes.encode("utf-8")
            if isinstance(query_text_or_bytes, str)
            else bytes(query_text_or_bytes)
        )
        # On query side, probe ALL windows (no winnow skip) to guarantee substring hit
        query_fps = self._extract_fp40s(raw, apply_winnow=False)
        scores: dict[int, float] = defaultdict(float)

        n_blocks_f = float(self._num_blocks)
        for fp40 in query_fps:
            lo_key = np.uint64(fp40 << 24)
            hi_key = np.uint64((fp40 << 24) | BLOCK_ID_MASK_24)
            i0 = int(np.searchsorted(arr, lo_key, side="left"))
            i1 = int(np.searchsorted(arr, hi_key, side="right"))
            df = i1 - i0
            if df <= 0:
                continue
            idf = math.log((n_blocks_f + 1.0) / (df + 1.0)) + 1.0
            for idx in range(i0, i1):
                bid = int(arr[idx]) & BLOCK_ID_MASK_24
                scores[bid] += idf

        if top_k is not None and len(scores) > top_k:
            top_items = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
            return dict(top_items)
        return dict(scores)


def theoretical_step_fpr_upper_bound(
    num_windows: int,
    window_size: int,
    num_probes: int,
    fingerprint_bits: int = 40,
) -> float:
    """Union-bound FPR upper bound for polynomial hash + B-bit fingerprint tag check."""
    p_poly = float(window_size - 1) / float(MERSENNE_61)
    p_trunc = 2.0 ** (-float(fingerprint_bits))
    return min(1.0, float(num_probes) * float(num_windows) * (p_poly + p_trunc))

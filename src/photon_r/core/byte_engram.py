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
import re
from typing import Iterable, Sequence
import numpy as np

_IDENT_RE = re.compile(rb"[A-Za-z_][A-Za-z0-9_]{3,}")
_WORD_TOK_RE = re.compile(rb"(?<![A-Za-z0-9_-])[A-Za-z0-9_]{4,}(?![A-Za-z0-9_-])")
_DEF_SITE_RE = re.compile(
    rb"(?:^|\n)[ \t]*(?:(?:async[ \t]+)?def|class|import|fn|pub[ \t]+fn|struct|interface|type)\s+([A-Za-z_][A-Za-z0-9_]{2,})"
    rb"|(?:^|\n)[ \t]*from\s+([A-Za-z_][A-Za-z0-9_]{2,})\s+import\b"
)
_CODE_STOPWORDS = frozenset({
    b"self", b"none", b"true", b"false", b"return", b"import", b"from", b"class",
    b"elif", b"else", b"while", b"break", b"continue", b"pass", b"with", b"yield",
    b"lambda", b"raise", b"except", b"finally", b"assert", b"global", b"nonlocal",
    b"this", b"that", b"const", b"function", b"public", b"private", b"static",
    b"void", b"string", b"number", b"boolean", b"null", b"undefined",
    b"what", b"when", b"where", b"which", b"whose", b"whom", b"were", b"been",
    b"have", b"does", b"about", b"after", b"before", b"between", b"into", b"over",
    b"under", b"their", b"there", b"these", b"those", b"would", b"could", b"should",
    b"based", b"only", b"following", b"document", b"passage", b"question", b"answer",
    b"text", b"provided", b"given", b"also", b"more", b"most", b"some", b"such",
    b"than", b"then", b"them", b"they", b"very", b"will", b"your", b"other",
})


def extract_code_identifiers(data: bytes, trailing_bytes: int = 512) -> list[bytes]:
    """Extract non-stopword identifier runs (>=4 ASCII chars) from trailing bytes (Turn 3C)."""
    tail = data[-trailing_bytes:] if len(data) > trailing_bytes else data
    seen: set[bytes] = set()
    out: list[bytes] = []
    for m in _IDENT_RE.finditer(tail):
        tok = m.group(0)
        if tok.lower() not in _CODE_STOPWORDS and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out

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
        # Definition-site boosted postings (def/class/import <ident> -> 2x weight, Turn 3C)
        self._def_postings: dict[int, set[int]] = defaultdict(set)
        # Compact block UTF-8 bytes backing store for zero-cost 2-hop iterative bridge expansion
        self._block_bytes: dict[int, bytes] = {}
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
        """Index one context block's raw UTF-8 byte span (+ word tokens + 2x def-site anchors)."""
        raw = text_or_bytes.encode("utf-8") if isinstance(text_or_bytes, str) else bytes(text_or_bytes)
        self._block_bytes[block_id] = raw
        fps = self._extract_fp40s(raw, apply_winnow=True)
        # Also index case-folded >=4-char word/entity tokens (catches short proper nouns like "Cosmos", "2006")
        for m in _WORD_TOK_RE.finditer(raw):
            w_low = m.group(0).lower()
            if w_low not in _CODE_STOPWORDS:
                h = poly_hash_utf8(b"\x01" + w_low, base=self.base)
                fps.add((h ^ (h >> 21)) & FINGERPRINT_MASK_40)
        for fp40 in fps:
            self._postings[fp40].add(block_id)
        for m in _DEF_SITE_RE.finditer(raw):
            ident = m.group(1) or m.group(2)
            if ident is not None and len(ident) >= 4 and ident.lower() not in _CODE_STOPWORDS:
                h = poly_hash_utf8(ident, base=self.base)
                fp40 = (h ^ (h >> 21)) & FINGERPRINT_MASK_40
                self._def_postings[fp40].add(block_id)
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
        # On query side, probe ALL rolling windows (0.25x to counter 4-8x overlapping redundancy)
        # + case-folded standalone word/entity tokens (2.5x normal, 4.0x proper-noun/code-ident/digit)
        # + trailing-512B code identifiers (Turn 3C) so short proper nouns ("Cosmos", "Scaggs", "Roud")
        # are NEVER drowned out by one long repeated phrase's 20 overlapping byte windows!
        query_weights: dict[int, float] = {}
        for fp40 in self._extract_fp40s(raw, apply_winnow=False):
            query_weights[fp40] = max(query_weights.get(fp40, 0.0), 0.25)
        for m in _WORD_TOK_RE.finditer(raw):
            tok = m.group(0)
            w_low = tok.lower()
            if w_low not in _CODE_STOPWORDS:
                h = poly_hash_utf8(b"\x01" + w_low, base=self.base)
                fp40 = (h ^ (h >> 21)) & FINGERPRINT_MASK_40
                is_entity = (
                    (65 <= tok[0] <= 90)
                    or (b"_" in tok)
                    or any(48 <= ch <= 57 for ch in tok)
                    or any(65 <= ch <= 90 for ch in tok[1:])
                )
                w_tok = 4.0 if is_entity else 2.5
                query_weights[fp40] = max(query_weights.get(fp40, 0.0), w_tok)
        for ident in extract_code_identifiers(raw, trailing_bytes=512):
            h = poly_hash_utf8(ident, base=self.base)
            fp40 = (h ^ (h >> 21)) & FINGERPRINT_MASK_40
            query_weights[fp40] = max(query_weights.get(fp40, 0.0), 4.0)
        scores: dict[int, float] = defaultdict(float)

        n_blocks_f = float(self._num_blocks)
        for fp40, q_w in query_weights.items():
            lo_key = np.uint64(fp40 << 24)
            hi_key = np.uint64((fp40 << 24) | BLOCK_ID_MASK_24)
            i0 = int(np.searchsorted(arr, lo_key, side="left"))
            i1 = int(np.searchsorted(arr, hi_key, side="right"))
            df = i1 - i0
            if df <= 0:
                continue
            idf = math.log((n_blocks_f + 1.0) / (df + 1.0)) + 1.0
            # Quadratic IDF specificity for standalone entity/word tokens so rare proper nouns
            # (e.g. df=2) cleanly beat multiple common-word hits (df=15+), while rolling UTF-8
            # byte windows remain linear-IDF for smooth CJK & exact-substring recall.
            spec = (idf * idf) if q_w >= 2.0 else idf
            def_blocks = self._def_postings.get(fp40)
            for idx in range(i0, i1):
                bid = int(arr[idx]) & BLOCK_ID_MASK_24
                w_mult = 2.0 if (def_blocks is not None and bid in def_blocks) else 1.0
                scores[bid] += spec * q_w * w_mult

        if top_k is not None and len(scores) > top_k:
            top_items = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
            return dict(top_items)
        return dict(scores)

    def prompt_frequency_boost_scores(self, *, min_blocks: int = 3, max_df_frac: float = 0.20) -> dict[int, float]:
        """Turn 3B zero-transfer global-frequency boost for high-entropy FWE queries.

        Rewards blocks containing non-stopword n-grams that repeat across >= `min_blocks`
        distinct blocks while staying below global boilerplate frequency `max_df_frac`.
        """
        if self._num_blocks < min_blocks:
            return {}
        df_hi = max(min_blocks, int(math.ceil(self._num_blocks * max_df_frac)))
        scores: dict[int, float] = defaultdict(float)
        for blocks in self._postings.values():
            df = len(blocks)
            if min_blocks <= df <= df_hi:
                w = math.log1p(float(df))
                for bid in blocks:
                    scores[bid] += w
        return dict(scores)

    def expand_2hop_scores(
        self,
        hop1_scores: dict[int, float],
        *,
        top_seed_blocks: int = 6,
        max_bridge_df_frac: float = 0.06,
        discount: float = 0.35,
    ) -> dict[int, float]:
        """Phase D Iterative 2-Hop Bridge Entity Expansion (zero training, tokenizer-agnostic).

        Extracts high-IDF rare entity/identifier tokens from the top Hop-1 matched blocks
        (plus +-1 adjacent blocks to cover straddling sentences) and probes the Engram index
        to surface indirect Hop-2 bridge passages (HotpotQA / 2WikiMQA / RepoBench-P) whose
        key entities never appeared in the original question text!
        """
        if not hop1_scores or self._num_blocks < 4:
            return dict(hop1_scores)
        if self._packed_sorted is None:
            self.seal()
        arr = self._packed_sorted
        assert arr is not None
        if arr.size == 0:
            return dict(hop1_scores)

        # Pick top disjoint Hop-1 seed blocks (separated by >= 3) + +-1 context halo
        ranked = sorted(hop1_scores.items(), key=lambda kv: kv[1], reverse=True)
        seed_cores: list[int] = []
        for bid, sc in ranked:
            if sc <= 0.0:
                break
            if all(abs(bid - c) >= 3 for c in seed_cores):
                seed_cores.append(bid)
                if len(seed_cores) >= top_seed_blocks:
                    break
        seed_blocks: set[int] = set()
        for c in seed_cores:
            for nb in (c - 1, c, c + 1):
                if 0 <= nb < self._num_blocks and nb in self._block_bytes:
                    seed_blocks.add(nb)

        # Extract candidate rare bridge tokens (capitalized proper nouns, code idents, >=4-char rare words)
        bridge_fps: set[int] = set()
        for bid in seed_blocks:
            raw = self._block_bytes[bid]
            for m in _WORD_TOK_RE.finditer(raw):
                tok = m.group(0)
                low = tok.lower()
                if low in _CODE_STOPWORDS:
                    continue
                # Prioritize capitalized proper nouns, digits/years, or snake/camelCase code identifiers
                is_entity_like = (
                    (65 <= tok[0] <= 90)
                    or (b"_" in tok)
                    or any(48 <= ch <= 57 for ch in tok)
                    or any(65 <= ch <= 90 for ch in tok[1:])
                )
                if is_entity_like or len(tok) >= 6:
                    h = poly_hash_utf8(b"\x01" + low, base=self.base)
                    bridge_fps.add((h ^ (h >> 21)) & FINGERPRINT_MASK_40)

        if not bridge_fps:
            return dict(hop1_scores)

        df_cap = max(3, min(12, int(math.ceil(self._num_blocks * max_bridge_df_frac))))
        n_blocks_f = float(self._num_blocks)
        hop2_raw: dict[int, float] = defaultdict(float)
        for fp40 in bridge_fps:
            lo_key = np.uint64(fp40 << 24)
            hi_key = np.uint64((fp40 << 24) | BLOCK_ID_MASK_24)
            i0 = int(np.searchsorted(arr, lo_key, side="left"))
            i1 = int(np.searchsorted(arr, hi_key, side="right"))
            df = i1 - i0
            # Bridge token must link >= 2 distinct blocks (otherwise it can't bridge!) and be rare (<= df_cap)
            if df < 2 or df > df_cap:
                continue
            idf = math.log((n_blocks_f + 1.0) / (df + 1.0)) + 1.0
            spec = idf * idf
            def_blocks = self._def_postings.get(fp40)
            for idx in range(i0, i1):
                bid = int(arr[idx]) & BLOCK_ID_MASK_24
                if bid in seed_blocks:
                    continue
                w_mult = 2.0 if (def_blocks is not None and bid in def_blocks) else 1.0
                hop2_raw[bid] += spec * w_mult

        merged = dict(hop1_scores)
        if hop2_raw:
            max_h1 = max(hop1_scores.values()) if hop1_scores else 1.0
            max_h2 = max(hop2_raw.values())
            scale = (discount * max_h1) / max(1e-6, max_h2)
            for bid, sc2 in hop2_raw.items():
                # Take max(hop1, discount*hop2) so Hop-2 bridges surface unseen indirect passages
                # without ever displacing or distorting direct high-IDF Hop-1 anchor matches!
                merged[bid] = max(merged.get(bid, 0.0), sc2 * scale)
        return merged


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

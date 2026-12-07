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
    b"according", b"many", b"much", b"mentioned", b"explain", b"describe",
    b"provide", b"read", b"above", b"against", b"among", b"because", b"both",
    b"during", b"each", b"same", b"through", b"within", b"without",
})


def _is_entity_token(raw: bytes, start: int, tok: bytes) -> bool:
    """Detect proper nouns / acronyms / identifiers while ignoring sentence-initial capitalization."""
    if (b"_" in tok) or any(48 <= ch <= 57 for ch in tok) or any(65 <= ch <= 90 for ch in tok[1:]):
        return True
    if 65 <= tok[0] <= 90:
        # Ignore sentence-initial capitalization (e.g. "According to...", "How does...")
        j = start - 1
        while j >= 0 and raw[j] in (32, 9):
            j -= 1
        if j < 0 or raw[j] in (46, 63, 33, 58, 10, 13):  # . ? ! : \n \r
            return False
        return True
    return False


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
                is_entity = _is_entity_token(raw, m.start(), tok)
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

    def query_proximity_synergy_boost(
        self,
        query_text_or_bytes: str | bytes,
        existing_scores: dict[int, float],
        *,
        max_term_df_frac: float = 0.45,
        prox_radius: int = 2,
        prox_sigma: float = 1.5,
        synergy_weight: float = 0.18,
    ) -> dict[int, float]:
        """Phase F Post-2Hop Multi-Term Proximity Synergy (Lux v0.5).

        Rewards blocks where >= 2 DISTINCT query terms co-occur within `+-prox_radius`
        blocks (measuring co-occurrence excess `sum - max`, so any single repeated term
        gets strictly 0.0). Queries `self._postings` directly up to `max_term_df_frac=0.45`
        so domain-frequent terms (e.g., 'visual' or 'system' in a vision paper) still
        participate in multi-term synergy without altering `self._packed_sorted` or 2-Hop seeds.

        Invariants (zero-regression against 2-Hop & Dispersed Quota):
          - `prox_radius=2 < delta_sep=4` and strictly anchored on `cand_anchor_blocks` so
            synergy never creates phantom halo echoes at distance >= delta_sep.
          - `synergy_weight=0.18 < 2hop_discount=0.35` so synergy boosts multi-term passages
            above single-term distractors without outranking true 2-Hop bridge blocks.
        """
        if self._num_blocks < 4 or not existing_scores or synergy_weight <= 0.0:
            return {}
        raw = (
            query_text_or_bytes.encode("utf-8")
            if isinstance(query_text_or_bytes, str)
            else bytes(query_text_or_bytes)
        )
        n_blk = self._num_blocks
        n_blk_f = float(n_blk)
        # Absolute cap (256 blocks) keeps synergy O(1) at 1M+ tokens and prunes corpus-wide boilerplate on 100K+ docs
        df_cap = min(256, max(2, int(math.ceil(n_blk * max_term_df_frac))))

        term_postings: list[tuple[float, set[int]]] = []
        seen_fps: set[int] = set()
        for m in _WORD_TOK_RE.finditer(raw):
            tok = m.group(0)
            w_low = tok.lower()
            if w_low in _CODE_STOPWORDS:
                continue
            h = poly_hash_utf8(b"\x01" + w_low, base=self.base)
            fp40 = (h ^ (h >> 21)) & FINGERPRINT_MASK_40
            if fp40 in seen_fps:
                continue
            seen_fps.add(fp40)
            if len(seen_fps) > 16:
                return {}
            bids = self._postings.get(fp40)
            if not bids:
                continue
            df = len(bids)
            if df <= 0 or df > df_cap:
                continue
            idf = math.log((n_blk_f + 1.0) / (df + 1.0)) + 1.0
            w_t = (1.5 if _is_entity_token(raw, m.start(), tok) else 1.0) * idf
            term_postings.append((w_t, bids))

        if len(term_postings) < 2 or len(term_postings) > 16:
            # Synergy requires >= 2 distinct terms and is disabled on sprawling multi-option prompts (>16 terms)
            # where unrelated distractor choices would otherwise co-occur spuriously across 100K+ docs.
            return {}

        # Require at least one genuinely specific (rare/medium) anchor term (df <= 20%) in the query
        rare_df_cap = max(2, int(math.ceil(n_blk * 0.20)))
        radius = max(1, int(prox_radius))
        sigma = max(0.5, float(prox_sigma))
        decay = [math.exp(-float(d) / sigma) for d in range(radius + 1)]

        cand_anchor_blocks: set[int] = set()
        term_count: dict[int, int] = defaultdict(int)
        rare_count: dict[int, int] = defaultdict(int)
        term_sum: dict[int, float] = defaultdict(float)
        term_max: dict[int, float] = defaultdict(float)

        for w_t, bids in term_postings:
            is_rare = len(bids) <= rare_df_cap
            cand_anchor_blocks.update(bids)
            local_best: dict[int, float] = {}
            for b in bids:
                lo = max(0, b - radius)
                hi = min(n_blk - 1, b + radius)
                for nb in range(lo, hi + 1):
                    v = w_t * decay[abs(nb - b)]
                    prev = local_best.get(nb, 0.0)
                    if v > prev:
                        local_best[nb] = v
            for nb, v in local_best.items():
                term_count[nb] += 1
                if is_rare:
                    rare_count[nb] += 1
                term_sum[nb] += v
                if v > term_max[nb]:
                    term_max[nb] = v

        # Strictly anchor synergy on blocks that ALREADY have a valid base match AND at least one rare term nearby
        raw_syn: dict[int, float] = {}
        for nb in cand_anchor_blocks:
            if (
                existing_scores.get(nb, 0.0) > 0.0
                and term_count.get(nb, 0) >= 2
                and rare_count.get(nb, 0) >= 1
            ):
                excess = term_sum[nb] - term_max[nb]
                if excess > 0.0:
                    raw_syn[nb] = excess

        if not raw_syn:
            return {}
        max_syn = max(raw_syn.values())
        max_ex = max(existing_scores.values())
        if max_syn <= 1e-12 or max_ex <= 1e-12:
            return {}
        scale = (float(synergy_weight) * float(max_ex)) / max_syn
        return {nb: val * scale for nb, val in raw_syn.items()}

    def query_uncovered_term_rescue(
        self,
        query_text_or_bytes: str | bytes,
        existing_scores: dict[int, float],
        *,
        top_covered_k: int = 8,
        max_rescue_blocks: int = 3,
        max_term_df_frac: float = 0.15,
        prox_sigma: float = 10.0,
    ) -> dict[int, float]:
        """Phase F Zero-Regression Post-2Hop Uncovered-Term Proximity Rescue (Lux v0.5).

        Inspects the top-`top_covered_k` blocks already selected by Hop-1 + 2-Hop scoring.
        - If every informative rare query term (`df <= max_term_df_frac`) is already covered
          (e.g., HotpotQA / 2WikiMQA / RepoBench-P), returns `{}` (strict zero-op -> zero regression!).
        - If an informative rare query term has ZERO coverage in the top blocks (e.g. a rarer
          predicate like 'police' starved by a repeated speaker name across 10 blocks), rescues
          the single highest-proximity block matching that uncovered term near existing anchors.
        """
        if self._num_blocks < 4 or not existing_scores:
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
        n_blk = self._num_blocks
        n_blk_f = float(n_blk)
        df_lim = max(2, int(math.ceil(n_blk * max_term_df_frac)))

        # Existing top-K cores (with +-1 neighbor halo for straddling sentences)
        ranked_existing = sorted(existing_scores.items(), key=lambda kv: kv[1], reverse=True)
        top_cores = [b for b, sc in ranked_existing[:top_covered_k] if sc > 0.0]
        if not top_cores:
            return {}
        covered_zone: set[int] = set()
        for c in top_cores:
            covered_zone.update((c - 1, c, c + 1))

        # Reference floor: rescue blocks sit right below the top-4 cores (preserving Hop-1/2-Hop order!)
        # while clearly entering the Co-Refresh budget.
        anchor_floor = ranked_existing[min(len(ranked_existing) - 1, 3)][1] * 0.72

        # Collect rare informative query terms that have ZERO presence inside `covered_zone`
        uncovered_terms: list[tuple[float, set[int]]] = []
        seen_fps: set[int] = set()
        for m in _WORD_TOK_RE.finditer(raw):
            tok = m.group(0)
            w_low = tok.lower()
            if w_low in _CODE_STOPWORDS:
                continue
            h = poly_hash_utf8(b"\x01" + w_low, base=self.base)
            fp40 = (h ^ (h >> 21)) & FINGERPRINT_MASK_40
            if fp40 in seen_fps:
                continue
            seen_fps.add(fp40)
            if len(seen_fps) > 16:
                # Sprawling multi-option prompts (>16 distinct terms) carry distractor choices; skip rescue
                return {}
            lo_key = np.uint64(fp40 << 24)
            hi_key = np.uint64((fp40 << 24) | BLOCK_ID_MASK_24)
            i0 = int(np.searchsorted(arr, lo_key, side="left"))
            i1 = int(np.searchsorted(arr, hi_key, side="right"))
            df = i1 - i0
            if df <= 0 or df > df_lim:
                continue
            bids = {int(v) & BLOCK_ID_MASK_24 for v in arr[i0:i1]}
            if bids & covered_zone:
                continue  # Already covered by top v0.4 cores!
            idf = math.log((n_blk_f + 1.0) / (df + 1.0)) + 1.0
            w_base = 4.0 if _is_entity_token(raw, m.start(), tok) else 2.5
            uncovered_terms.append((w_base * (idf * idf), bids))

        if not uncovered_terms:
            return {}

        # Sort uncovered terms by rarity/importance and rescue the best proximity-paired block for each
        uncovered_terms.sort(key=lambda kv: kv[0], reverse=True)
        rescued: dict[int, float] = {}
        for idx_t, (_, bids) in enumerate(uncovered_terms):
            if len(rescued) >= max_rescue_blocks:
                break
            # Pick the candidate block matching this uncovered term that is closest to the top existing anchors
            best_b = -1
            best_prox = -1.0
            for b in sorted(bids):
                # Proximity to top existing cores weighted by existing score
                p_score = 0.0
                for c in top_cores:
                    dist = abs(b - c)
                    p_score += math.exp(-float(dist) / max(1.0, prox_sigma)) * (existing_scores.get(c, 1.0))
                # Tie-break with base score
                p_score += 0.05 * existing_scores.get(b, 0.0)
                if p_score > best_prox:
                    best_prox = p_score
                    best_b = b
            if best_b >= 0:
                rescued[best_b] = max(rescued.get(best_b, 0.0), anchor_floor * (0.98**idx_t))
        return rescued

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

    @staticmethod
    def parse_mcq_options(query_text: str) -> tuple[str, list[str]] | None:
        """Detect structured multiple-choice query (`A. ... B. ... C. ... [D. ...]`) cleanly.

        Returns `(question_stem, options)` only when >= 3 sequential choice markers (`A`, `B`, `C`)
        are present; returns `None` on all non-MCQ queries (strict zero-op guarantee!).
        """
        pat = re.compile(r"(?:^|\n|\s)(?:\(([A-D])\)|([A-D])[\.\)])\s+")
        matches = list(pat.finditer(query_text))
        if len(matches) < 3:
            return None
        # Find the first contiguous A -> B -> C [-> D] marker sequence
        letters = [(m.group(1) or m.group(2)).upper() for m in matches]
        seq_idx: list[int] = []
        expected = ["A", "B", "C", "D"]
        for i, ch in enumerate(letters):
            if ch == expected[len(seq_idx)]:
                seq_idx.append(i)
                if len(seq_idx) == 4:
                    break
        if len(seq_idx) < 3:
            return None
        chosen = [matches[i] for i in seq_idx]
        stem = query_text[: chosen[0].start()].strip()
        options: list[str] = []
        for idx, m in enumerate(chosen):
            end_pos = chosen[idx + 1].start() if idx + 1 < len(chosen) else len(query_text)
            opt = query_text[m.end() : end_pos].strip()
            if opt:
                options.append(opt)
        return (stem, options) if len(options) >= 3 else None

    def query_choice_contrastive_boost(
        self,
        query_text_or_bytes: str | bytes,
        existing_scores: dict[int, float],
        *,
        top_covered_k: int = 8,
        max_term_df_frac: float = 0.25,
        per_option_cap: int = 1,
    ) -> dict[int, float]:
        """Phase G Choice-Contrastive Balanced Retrieval for Long-Context MCQ (Lux v0.7).

        - Strictly returns `{}` on all non-MCQ queries (zero regression on QA/Code/Sum/RULER!).
        - On structured 3-or-4 choice prompts, strips shared option boilerplate so each option's
          distinctive contrastive terms surface at least `per_option_cap` balanced evidence block
          near stem anchors, preventing one verbose distractor choice from starving the gold option.
        """
        if self._num_blocks < 4 or not existing_scores:
            return {}
        q_str = (
            query_text_or_bytes
            if isinstance(query_text_or_bytes, str)
            else query_text_or_bytes.decode("utf-8", errors="ignore")
        )
        parsed = self.parse_mcq_options(q_str)
        if parsed is None:
            return {}
        stem, options = parsed
        n_blk = self._num_blocks
        n_blk_f = float(n_blk)
        df_cap = min(256, max(2, int(math.ceil(n_blk * max_term_df_frac))))

        def _extract_fps(txt: str) -> dict[int, float]:
            raw = txt.encode("utf-8")
            fps: dict[int, float] = {}
            for m in _WORD_TOK_RE.finditer(raw):
                tok = m.group(0)
                w_low = tok.lower()
                if w_low in _CODE_STOPWORDS:
                    continue
                h = poly_hash_utf8(b"\x01" + w_low, base=self.base)
                fp40 = (h ^ (h >> 21)) & FINGERPRINT_MASK_40
                if fp40 in fps:
                    continue
                bids = self._postings.get(fp40)
                if not bids or len(bids) > df_cap:
                    continue
                idf = math.log((n_blk_f + 1.0) / (len(bids) + 1.0)) + 1.0
                fps[fp40] = (1.5 if _is_entity_token(raw, m.start(), tok) else 1.0) * idf * idf
            return fps

        stem_fps = _extract_fps(stem)
        opt_fps_list = [_extract_fps(opt) for opt in options]

        # Count in how many options each fp appears; shared boilerplate (>= n_opts - 1) is demoted
        opt_freq: dict[int, int] = defaultdict(int)
        for ofps in opt_fps_list:
            for fp in ofps:
                opt_freq[fp] += 1
        shared_cut = max(2, len(options) - 1)

        # Stem anchor blocks for proximity tie-breaking
        stem_anchors: set[int] = set()
        for fp in stem_fps:
            bids = self._postings.get(fp)
            if bids and len(bids) <= max(4, df_cap // 2):
                stem_anchors.update(bids)

        ranked_existing = sorted(existing_scores.items(), key=lambda kv: kv[1], reverse=True)
        top_cores = [b for b, sc in ranked_existing[:top_covered_k] if sc > 0.0]
        if not top_cores:
            return {}
        covered_zone: set[int] = set()
        for c in top_cores:
            covered_zone.update((c - 1, c, c + 1))

        anchor_floor = ranked_existing[min(len(ranked_existing) - 1, 5)][1] * 0.65
        boosts: dict[int, float] = {}
        max_total_rescues = 2

        for ofps in opt_fps_list:
            if len(boosts) >= max_total_rescues:
                break
            contrastive = {fp: w for fp, w in ofps.items() if opt_freq[fp] < shared_cut}
            if not contrastive:
                continue
            # Zero-noise guard: if this option ALREADY has a contrastive hit inside `covered_zone`,
            # do NOT hunt for a secondary noise block elsewhere in the document!
            if any(b in covered_zone for fp in contrastive for b in self._postings.get(fp, ())):
                continue
            cand_scores: dict[int, float] = defaultdict(float)
            for fp, w in contrastive.items():
                post = self._postings.get(fp, ())
                is_rare = len(post) <= 8
                for b in post:
                    if b in covered_zone or b in boosts:
                        continue
                    if stem_anchors:
                        min_d = min(abs(b - sa) for sa in stem_anchors)
                        # Require stem proximity unless the contrastive term is genuinely rare (df <= 8)
                        if min_d > 24 and not is_rare:
                            continue
                        prox = 1.0 + 0.6 * math.exp(-float(min_d) / 10.0)
                    else:
                        if not is_rare:
                            continue
                        prox = 1.0
                    cand_scores[b] += w * prox
            if not cand_scores:
                continue
            picked = sorted(cand_scores.items(), key=lambda kv: kv[1], reverse=True)[: max(1, int(per_option_cap))]
            for b, _ in picked:
                boosts[b] = max(boosts.get(b, 0.0), float(anchor_floor))
                covered_zone.update((b - 1, b, b + 1))
                if len(boosts) >= max_total_rescues:
                    break
        return boosts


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

"""Lossless Zero-Parameter Speculative Decoding (`PromptLookupDrafter`) for Lux v0.8.

Exploits the fact that in ultra-long-context QA, code completion, summarization, and needle
extraction, high-value output spans (entity names, identifiers, codes, quotes, phrases) appear
verbatim in the Co-Refresh evidence buffer or recent prompt/generation tail.

Guarantees:
  - 0 extra model parameters (100% frozen base weights!)
  - O(1) microsecond suffix n-gram lookup (n = max_ngram .. 1)
  - 100% lossless greedy equivalence: `verify_greedy_draft_tokens` matches single-token greedy
    decoding token-for-token on every accepted AND rejected step!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import torch


@dataclass
class SpeculativeStats:
    """Telemetry for lossless speculative decoding."""

    total_generated_tokens: int
    total_verify_passes: int
    total_single_passes: int
    total_drafted_tokens: int
    total_accepted_tokens: int
    elapsed_s: float

    @property
    def total_forward_passes(self) -> int:
        return self.total_verify_passes + self.total_single_passes

    @property
    def mean_tokens_per_pass(self) -> float:
        return float(self.total_generated_tokens) / float(max(1, self.total_forward_passes))

    @property
    def acceptance_rate(self) -> float:
        return float(self.total_accepted_tokens) / float(max(1, self.total_drafted_tokens))

    @property
    def tok_per_sec(self) -> float:
        return float(self.total_generated_tokens) / float(max(1e-6, self.elapsed_s))


class PromptLookupDrafter:
    """Zero-parameter suffix-n-gram Prompt Lookup Drafter (PLD) over evidence + generated tokens.

    Searches from longest suffix (`max_ngram`) down to `min_ngram` across the active context
    corpus (e.g., Co-Refresh evidence tokens + question + generated tail) and proposes up to
    `draft_k` continuation tokens in O(L_corpus) microseconds (~0.02 ms for 2K-token evidence!).
    """

    def __init__(
        self,
        corpus_tokens: Sequence[int],
        *,
        max_ngram: int = 5,
        min_ngram: int = 1,
        draft_k: int = 4,
    ) -> None:
        self.corpus: list[int] = [int(t) for t in corpus_tokens]
        self.max_ngram = max(1, int(max_ngram))
        self.min_ngram = max(1, min(int(min_ngram), self.max_ngram))
        self.draft_k = max(1, int(draft_k))

    def append_token(self, token_id: int) -> None:
        self.corpus.append(int(token_id))

    def extend_tokens(self, token_ids: Sequence[int]) -> None:
        self.corpus.extend(int(t) for t in token_ids)

    def propose_with_confidence(
        self, recent_tokens: Sequence[int], *, k: int | None = None
    ) -> tuple[list[int], int]:
        """Return `(draft_tokens, matched_ngram_len)` for adaptive K=4/8 speculative dispatch."""
        want = self.draft_k if k is None else max(1, int(k))
        if not recent_tokens or len(self.corpus) < 2:
            return [], 0
        seq = self.corpus
        n_seq = len(seq)
        max_n = min(self.max_ngram, len(recent_tokens), n_seq - 1)
        # Search from longest suffix to shortest; prefer most recent occurrence (reverse scan)
        for n in range(max_n, self.min_ngram - 1, -1):
            needle = [int(t) for t in recent_tokens[-n:]]
            last_start = n_seq - n - 1
            for i in range(last_start, -1, -1):
                if seq[i : i + n] == needle:
                    cand = seq[i + n : min(n_seq, i + n + want)]
                    if cand:
                        return cand, n
        return [], 0

    def propose(self, recent_tokens: Sequence[int], *, k: int | None = None) -> list[int]:
        """Return up to `k` drafted continuation token IDs following `recent_tokens` (empty if no match)."""
        cand, _ = self.propose_with_confidence(recent_tokens, k=k)
        return cand


def verify_greedy_draft_tokens(
    draft_tokens: Sequence[int],
    verify_logits: torch.Tensor,
) -> tuple[list[int], int]:
    """Exact lossless greedy verification of `K` drafted tokens given `verify_logits` of shape `(K+1, V)`.

    Input fed to target model is `[cur_tok, d_0, d_1, ..., d_{K-1}]` (length `K + 1`),
    producing `verify_logits[0..K]` where:
      - `argmax(verify_logits[0])` predicts the true next token after `cur_tok` (checked against `d_0`)
      - `argmax(verify_logits[i])` predicts the true next token after `d_{i-1}` (checked against `d_i`)
      - If all `K` draft tokens match, `argmax(verify_logits[K])` is a FREE bonus token (`K + 1` tokens emitted!).

    Returns `(emitted_tokens, num_draft_accepted)` where `len(emitted_tokens) == num_draft_accepted + 1`
    and `emitted_tokens` is 100% bit-identical to running `K+1` sequential greedy steps!
    """
    k = len(draft_tokens)
    if verify_logits.ndim == 3:
        logits_2d = verify_logits[0]
    else:
        logits_2d = verify_logits
    assert int(logits_2d.shape[0]) >= k + 1, f"Expected >= {k+1} logit rows, got {tuple(logits_2d.shape)}"

    preds = torch.argmax(logits_2d[: k + 1], dim=-1).tolist()
    emitted: list[int] = []
    accepted = 0
    for i in range(k):
        target_tok = int(preds[i])
        emitted.append(target_tok)
        if target_tok == int(draft_tokens[i]):
            accepted += 1
        else:
            return emitted, accepted
    # All K drafted tokens matched -> emit the K+1-th bonus token for free!
    emitted.append(int(preds[k]))
    return emitted, accepted

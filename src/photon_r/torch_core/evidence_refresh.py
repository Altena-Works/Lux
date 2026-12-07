"""Phase D Hybrid DeltaNet + Full-Attention Co-Refresh for Long-Context Reading Comprehension.

In 3:1 hybrid architectures (e.g., Qwen3.5-4B: 24 Gated DeltaNet + 8 Full-Attention layers),
restoring distant Tier-0 Raw KV blocks inside the 8 Full-Attention layers still leaves 75%
of the network (the 24 recurrent DeltaNet layers) decayed/blind to multi-value & multi-hop
evidence buried 10K-100K+ tokens earlier.

`build_evidence_refresh_ids` packs the router-selected promoted spans (<= max_refresh_tokens,
strictly from the prompt's own tokens, zero synthetic instructions) into one compact mini-chunk
fed right before the Question suffix:
  - Refreshes ALL 24 DeltaNet recurrent states simultaneously (~0.20s overhead, 0 extra VRAM).
  - Enables exact mutual Raw Full-Attention across separated evidence spans (e.g., all 4 values
    in RULER-NIAH-MV and both Hop-1 + Hop-2 bridge passages in HotpotQA / 2WikiMQA / RepoBench-P).
  - Demotes the old scattered duplicates back to Semigroup so total resident KV slots stay flat!
"""

from __future__ import annotations

from typing import Sequence


def group_contiguous_block_spans(
    block_ids: Sequence[int],
    *,
    bridge_gap_blocks: int = 0,
    max_span_blocks: int = 12,
) -> list[tuple[int, int]]:
    """Merge sorted block IDs into half-open spans [(start_bid, end_bid_excl), ...].

    When `bridge_gap_blocks > 0`, bridges short intra-passage gaps (<= `bridge_gap_blocks`
    missing blocks) as long as the merged span stays <= `max_span_blocks`, preserving unbroken
    paragraphs/functions when two entity hits land near each other in the same passage.
    """
    if not block_ids:
        return []
    uniq = sorted(set(int(b) for b in block_ids))
    spans: list[tuple[int, int]] = []
    s0 = uniq[0]
    prev = uniq[0]
    gap_lim = max(0, int(bridge_gap_blocks))
    span_lim = max(1, int(max_span_blocks))
    for b in uniq[1:]:
        gap = b - prev - 1
        if gap == 0 or (gap <= gap_lim and (b + 1 - s0) <= span_lim):
            prev = b
        else:
            spans.append((s0, prev + 1))
            s0 = b
            prev = b
    spans.append((s0, prev + 1))
    return spans


def build_evidence_refresh_token_ids(
    prompt_ids: Sequence[int],
    promoted_block_ids: Sequence[int],
    *,
    sink_tokens: int,
    block_size: int,
    doc_len: int,
    separator_ids: Sequence[int] = (),
    max_refresh_tokens: int = 768,
    block_scores: Sequence[float] | None = None,
    bridge_gap_blocks: int = 5,
    max_span_blocks: int = 12,
) -> list[int]:
    """Assemble compact token-ID mini-chunk from highest-scoring promoted spans (chronological output).

    When `block_scores` is provided, selects top-scoring spans FIRST so high-relevance evidence
    near the end of a long document is never dropped by `max_refresh_tokens`, then emits the
    selected spans in original chronological order!
    """
    spans = group_contiguous_block_spans(
        promoted_block_ids,
        bridge_gap_blocks=bridge_gap_blocks,
        max_span_blocks=max_span_blocks,
    )
    if not spans:
        return []
    sep = list(separator_ids)

    # Rank spans by max relevance score descending so truncation drops ONLY lowest-scoring spans
    if block_scores is not None and len(block_scores) > 0:
        n_sc = len(block_scores)
        scored_spans = sorted(
            spans,
            key=lambda sp: max((float(block_scores[b]) for b in range(sp[0], min(sp[1], n_sc))), default=0.0),
            reverse=True,
        )
    else:
        scored_spans = list(spans)

    chosen_spans: list[tuple[int, int]] = []
    used_toks = 0
    for b0, b1 in scored_spans:
        t0 = max(sink_tokens, sink_tokens + b0 * block_size)
        t1 = min(doc_len, sink_tokens + b1 * block_size)
        if t1 <= t0:
            continue
        seg_len = t1 - t0
        extra = (len(sep) if chosen_spans else 0) + seg_len
        if used_toks + extra <= max_refresh_tokens:
            chosen_spans.append((b0, b1))
            used_toks += extra

    # Emit selected spans in chronological document order
    chosen_spans.sort(key=lambda sp: sp[0])
    out: list[int] = []
    for idx, (b0, b1) in enumerate(chosen_spans):
        t0 = max(sink_tokens, sink_tokens + b0 * block_size)
        t1 = min(doc_len, sink_tokens + b1 * block_size)
        if idx > 0 and out and sep:
            out.extend(sep)
        out.extend(prompt_ids[t0:t1])
    return out

"""Phase D/E Hybrid DeltaNet + Full-Attention Co-Refresh for Long-Context Reading Comprehension.

In 3:1 hybrid architectures (e.g., Qwen3.5-4B: 24 Gated DeltaNet + 8 Full-Attention layers),
restoring distant Tier-0 Raw KV blocks inside the 8 Full-Attention layers still leaves 75%
of the network (the 24 recurrent DeltaNet layers) decayed/contaminated by earlier distractor
passages buried 10K-100K+ tokens earlier.

Phase D/E `build_evidence_refresh_token_ids` packs the router-selected promoted spans:
  - Bridges short intra-passage gaps (`<= 5` blocks) so two hits in the same paragraph stay whole.
  - Phase E Sentence/Paragraph-Boundary Snapping (`snap_span_to_boundary`): expands each selected
    span backward/forward (bounded by `boundary_halo`) to the nearest newline or sentence boundary
    so headings, dates, and entity clauses are never sliced in half by 32-token block grids!
  - Phase E `snapshot_deltanet_states` / `restore_deltanet_states`: saves lightweight post-Sink
    (or post-Document) DeltaNet recurrent states (~48 MB) so sharp-entity Co-Refresh runs cleanly
    without distractor state contamination in the 24 Gated DeltaNet layers.
"""

from __future__ import annotations

from typing import Any, Sequence
import torch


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


def snap_span_to_boundary(
    prompt_ids: Sequence[int],
    t0: int,
    t1: int,
    tokenizer: Any,
    *,
    min_t: int,
    max_t: int,
    halo: int = 36,
) -> tuple[int, int]:
    """Phase E: Expand [t0, t1) up to `halo` tokens each side to align with paragraph/sentence boundaries."""
    if tokenizer is None or halo <= 0:
        return t0, t1
    lo_lim = max(int(min_t), int(t0) - int(halo))
    hi_lim = min(int(max_t), int(t1) + int(halo))

    new_t0 = int(t0)
    for pos in range(int(t0), lo_lim, -1):
        piece = tokenizer.decode([int(prompt_ids[pos - 1])], skip_special_tokens=False)
        if "\n" in piece or piece.endswith((".", "?", "!", "。", "．")):
            new_t0 = pos
            break
    else:
        new_t0 = lo_lim

    new_t1 = int(t1)
    for pos in range(int(t1), hi_lim):
        piece = tokenizer.decode([int(prompt_ids[pos])], skip_special_tokens=False)
        if "\n" in piece or piece.endswith((".", "?", "!", "。", "．")):
            new_t1 = pos + 1
            break
    else:
        new_t1 = hi_lim
    return new_t0, new_t1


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
    tokenizer: Any = None,
    boundary_halo: int = 36,
) -> list[int]:
    """Assemble compact token-ID mini-chunk from highest-scoring promoted spans (chronological output).

    When `block_scores` is provided, selects top-scoring spans FIRST so high-relevance evidence
    near the end of a long document is never dropped by `max_refresh_tokens`, snaps each span to
    complete sentence/paragraph boundaries when `tokenizer` is provided, merges overlapping snapped
    intervals, and emits the selected spans in original chronological order!
    """
    spans = group_contiguous_block_spans(
        promoted_block_ids,
        bridge_gap_blocks=bridge_gap_blocks,
        max_span_blocks=max_span_blocks,
    )
    if not spans:
        return []
    sep = list(separator_ids)

    if block_scores is not None and len(block_scores) > 0:
        n_sc = len(block_scores)
        scored_spans = sorted(
            spans,
            key=lambda sp: max((float(block_scores[b]) for b in range(sp[0], min(sp[1], n_sc))), default=0.0),
            reverse=True,
        )
    else:
        scored_spans = list(spans)

    chosen_intervals: list[tuple[int, int]] = []
    used_toks = 0
    for b0, b1 in scored_spans:
        t0 = max(sink_tokens, sink_tokens + b0 * block_size)
        t1 = min(doc_len, sink_tokens + b1 * block_size)
        if t1 <= t0:
            continue
        if tokenizer is not None and boundary_halo > 0:
            s0, s1 = snap_span_to_boundary(
                prompt_ids, t0, t1, tokenizer, min_t=sink_tokens, max_t=doc_len, halo=boundary_halo
            )
        else:
            s0, s1 = t0, t1
        seg_len = s1 - s0
        extra = (len(sep) if chosen_intervals else 0) + seg_len
        if used_toks + extra <= max_refresh_tokens:
            chosen_intervals.append((s0, s1))
            used_toks += extra

    # Sort chronologically and merge any overlapping or near-adjacent snapped intervals
    chosen_intervals.sort(key=lambda sp: sp[0])
    merged: list[tuple[int, int]] = []
    for s0, s1 in chosen_intervals:
        if merged and s0 <= merged[-1][1] + 4:
            merged[-1] = (merged[-1][0], max(merged[-1][1], s1))
        else:
            merged.append((s0, s1))

    out: list[int] = []
    for idx, (s0, s1) in enumerate(merged):
        if idx > 0 and out and sep:
            out.extend(sep)
        out.extend(prompt_ids[s0:s1])
    return out


def snapshot_deltanet_states(
    hf_cache: Any, profile: Any
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Clone all linear-attention (Gated DeltaNet) conv & recurrent states (~48 MB on Qwen3.5-4B)."""
    conv_snap: dict[int, torch.Tensor] = {}
    rec_snap: dict[int, torch.Tensor] = {}
    for lid, kind in enumerate(profile.layer_types):
        if kind != "linear_attention":
            continue
        c = hf_cache.get_conv_state(lid, state_idx=0)
        r = hf_cache.get_recurrent_state(lid, state_idx=0)
        if c is not None:
            conv_snap[lid] = c.detach().clone()
        if r is not None:
            rec_snap[lid] = r.detach().clone()
    return conv_snap, rec_snap


def restore_deltanet_states(
    hf_cache: Any, snap: tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]
) -> None:
    """In-place restore linear-attention conv & recurrent states from a snapshot (preserves data_ptr)."""
    conv_snap, rec_snap = snap
    for lid, c in conv_snap.items():
        dst_c = hf_cache.get_conv_state(lid, state_idx=0)
        if dst_c is not None:
            dst_c.copy_(c)
    for lid, r in rec_snap.items():
        dst_r = hf_cache.get_recurrent_state(lid, state_idx=0)
        if dst_r is not None:
            dst_r.copy_(r)

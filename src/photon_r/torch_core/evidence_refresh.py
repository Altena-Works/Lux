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

import re
from typing import Any, Sequence
import torch

_SECTION_HEADER_RE = re.compile(
    r"^\s*(?:#{1,6}\s+\S|"
    r"(?:class|def|async\s+def|function|interface|struct|enum|module|namespace)\s+[A-Za-z_]|"
    r"(?:Chapter|Section|Part|Table|Appendix|Passage|Document|File)\s+[\w\d\.\-\#]+|"
    r"\|[^|\n]+\|[^|\n]+\|)"
)


def find_enclosing_section_header(
    prompt_ids: Sequence[int],
    span_start: int,
    tokenizer: Any,
    *,
    min_t: int,
    lookback_tokens: int = 384,
    max_header_tokens: int = 24,
) -> tuple[int, int] | None:
    """Locate the nearest enclosing section/code/table header line preceding `span_start` (Lux v0.8).

    Returns `(hdr_start, hdr_end)` token interval (<= `max_header_tokens`) when a structural
    heading (`# ...`, `def/class ...`, `Section/Document/File ...`, or markdown table header)
    lies within `lookback_tokens` before `span_start` and outside the span itself; else `None`.
    """
    if tokenizer is None or span_start <= min_t or lookback_tokens <= 0:
        return None
    lo = max(int(min_t), int(span_start) - int(lookback_tokens))
    # Scan backwards line-by-line using token pieces
    line_end = int(span_start)
    cur = int(span_start)
    while cur > lo:
        # Walk back to start of current line
        pos = cur - 1
        while pos > lo:
            piece = tokenizer.decode([int(prompt_ids[pos - 1])], skip_special_tokens=False)
            if "\n" in piece:
                break
            pos -= 1
        line_start = pos
        line_len = line_end - line_start
        if 2 <= line_len <= max_header_tokens * 2:
            text = tokenizer.decode(list(prompt_ids[line_start:line_end]), skip_special_tokens=False).strip()
            if text and _SECTION_HEADER_RE.match(text):
                hdr_end = min(line_end, line_start + max_header_tokens)
                return (line_start, hdr_end)
        line_end = line_start
        cur = line_start
    return None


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
    max_span_blocks: int = 14,
    tokenizer: Any = None,
    boundary_halo: int = 36,
    preserve_section_headers: bool = False,
    header_lookback_tokens: int = 384,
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

    # Lux v0.8 optional Section-Header Preserving Snap: prepend nearest enclosing heading/code/table
    # header line for each disjoint span (deduplicated, bounded within max_refresh_tokens!)
    if preserve_section_headers and tokenizer is not None and merged:
        with_headers: list[tuple[int, int]] = []
        seen_hdrs: set[tuple[int, int]] = set()
        rem_budget = max(0, int(max_refresh_tokens) - sum(b - a for a, b in merged))
        for s0, s1 in merged:
            hdr = find_enclosing_section_header(
                prompt_ids, s0, tokenizer, min_t=sink_tokens, lookback_tokens=header_lookback_tokens
            )
            if hdr is not None and hdr not in seen_hdrs and hdr[1] <= s0:
                h_len = hdr[1] - hdr[0]
                if h_len <= rem_budget:
                    with_headers.append(hdr)
                    seen_hdrs.add(hdr)
                    rem_budget -= h_len
            with_headers.append((s0, s1))
        with_headers.sort(key=lambda sp: sp[0])
        merged = []
        for s0, s1 in with_headers:
            if merged and s0 <= merged[-1][1] + 2:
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


def compute_elastic_refresh_budget(
    block_scores: Sequence[float],
    *,
    s_max: int = 2816,
    n_cold_slots: int = 0,
    recent_window: int = 256,
    block_size: int = 32,
    is_mcq_or_diffuse: bool = False,
) -> int:
    """Carbon Turn-4/5 Elastic `S_max` Saturation & Marginal-SNR Knee-Stopping Rule (Lux v0.8).

    Utilizes already-allocated idle GPU Arena slots (`S_free = S_max - N_cold - W_recent`) up to:
      - Sharp QA (`is_mcq_or_diffuse=False`): `M_upper = 1408`, `tau_knee = 0.25` (zero distractor dilution!)
      - Diffuse / 4-choice MCQ (`is_mcq_or_diffuse=True`): `M_upper = 2560`, `tau_knee = 0.12`
    """
    s_free = max(256, int(s_max) - int(n_cold_slots) - int(recent_window))
    m_upper = 2560 if is_mcq_or_diffuse else 1408
    tau_knee = 0.12 if is_mcq_or_diffuse else 0.25
    if not block_scores:
        return min(s_free, m_upper)
    ranked = sorted((float(x) for x in block_scores if float(x) > 0.0), reverse=True)
    if not ranked:
        return min(s_free, m_upper)
    r1 = max(1e-9, ranked[0])
    n_above = sum(1 for r in ranked if (r / r1) >= tau_knee)
    knee_toks = max(512, n_above * int(block_size))
    return int(min(s_free, m_upper, knee_toks))


def calibrate_mcq_choice_logits_pmi(
    ctx_logits: torch.Tensor,
    prior_logits: torch.Tensor,
    choice_token_ids: dict[str, int],
    *,
    alpha: float = 0.85,
) -> tuple[str, dict[str, float]]:
    """Carbon Turn-4/5 1-Pass Suffix PMI De-Biasing for 4-Choice MCQ (eliminates `"A"` fallback bias!).

    Computes `z_cal(c) = log P(c | ctx, suffix) - alpha * log P(c | suffix)` over choice letters
    `{A, B, C, D}` with zero extra training and zero effect on non-MCQ tasks.
    """
    import torch.nn.functional as F

    c_logp = F.log_softmax(ctx_logits.reshape(-1).to(torch.float32), dim=-1)
    p_logp = F.log_softmax(prior_logits.reshape(-1).to(torch.float32), dim=-1)
    scores: dict[str, float] = {}
    for ch, tid in choice_token_ids.items():
        scores[ch] = float(c_logp[int(tid)].item() - float(alpha) * p_logp[int(tid)].item())
    best_ch = max(scores.items(), key=lambda kv: kv[1])[0]
    return best_ch, scores


def build_cyclic_mcq_shifts(
    options: Sequence[str],
    letters: Sequence[str] = ("A", "B", "C", "D"),
) -> list[list[tuple[str, str]]]:
    """Build all `M` cyclic option permutations so every option visits every letter slot once.

    Shift `s` assigns `letters[j] -> options[(j + s) % M]`.
    Evaluating all `M` shifts over the SAME shared compressed KV cache cancels positional
    letter bias `(b_A + b_B + b_C + b_D)` with mathematical exactness!
    """
    m = len(options)
    if m == 0 or len(letters) < m:
        raise ValueError(f"Invalid MCQ options ({m}) vs letters ({len(letters)}).")
    shifts: list[list[tuple[str, str]]] = []
    for s in range(m):
        shifts.append([(str(letters[j]), str(options[(j + s) % m])) for j in range(m)])
    return shifts


def aggregate_cyclic_mcq_logprobs(
    shift_logits: Sequence[torch.Tensor],
    choice_token_ids: dict[str, int],
    letters: Sequence[str] = ("A", "B", "C", "D"),
) -> tuple[str, dict[str, float]]:
    """De-permute and average log-probabilities across all `M` cyclic shifts (exact bias cancellation!).

    For shift `s`, letter `letters[j]` held original option `(j + s) % M`, i.e. `letters[(j + s) % M]`.
    """
    import torch.nn.functional as F

    m = len(shift_logits)
    assert m > 0 and len(letters) >= m
    use_letters = [str(letters[j]) for j in range(m)]
    tids = [int(choice_token_ids[ch]) for ch in use_letters]
    accum = [0.0 for _ in range(m)]

    for s, logits_s in enumerate(shift_logits):
        # Softmax restricted to the M choice tokens so off-choice mass cancels cleanly
        raw_c = logits_s.reshape(-1).to(torch.float32)[tids]
        logp_c = F.log_softmax(raw_c, dim=-1)
        for j in range(m):
            orig_idx = (j + s) % m
            accum[orig_idx] += float(logp_c[j].item())

    mean_scores = {use_letters[i]: accum[i] / float(m) for i in range(m)}
    best_ch = max(mean_scores.items(), key=lambda kv: kv[1])[0]
    return best_ch, mean_scores


def compute_length_scaled_bg_gate(
    doc_len: int,
    refresh_len: int,
    *,
    min_gate: float = -6.0,
    bg_mass_frac: float = 0.002,
    max_position_embeddings: int | None = None,
) -> float:
    """Compute a length-scaled non-positive compressed background gate (strictly <= min_gate <= 0.0).

    Keeps total compressed Softmax background mass `doc_len * exp(gate)` bounded to at most
    `bg_mass_frac * refresh_len` even at 512K-1M+ tokens, and adds an OOD-RoPE safety margin
    whenever `doc_len` exceeds a model's native `max_position_embeddings` (preventing unseen
    RoPE-frequency logit spikes on 100%-RoPE models like Qwen2.5-3B extrapolated 16x to 512K!).
    Strictly <= 0.0 so Zero-Breaker 0.0000% always holds!
    """
    import math

    target_mass = max(1.0, float(bg_mass_frac) * float(max(64, int(refresh_len))))
    needed = -math.log(max(1.0, float(max(1, int(doc_len))) / target_mass))
    if max_position_embeddings is not None and int(doc_len) > int(max_position_embeddings):
        # Extrapolating beyond native RoPE training window: suppress OOD compressed-key logit spikes!
        extrap_ratio = float(doc_len) / float(max(1, int(max_position_embeddings)))
        needed -= min(30.0, 10.0 * math.log2(max(1.0, extrap_ratio)) + 8.0)
    return float(min(float(min_gate), needed))


def fuse_multilayer_block_scores(
    score_mat: Any,
    promoted_by_layer: dict[int, list[int]] | None = None,
    layer_ids: Sequence[int] | None = None,
    *,
    deep_layer_fraction: float = 0.50,
    mean_weight: float = 0.60,
    top_k_blocks: int = 96,
) -> tuple[list[int], list[float]]:
    """Fuse block-relevance scores across the deep retrieval layers for multi-head consensus Co-Refresh.

    Instead of relying on a single reference layer (e.g. `kv_source_layers[-2]`), normalizes
    each deep layer's relevance row by its maximum positive score and computes
    `consensus[b] = mean_weight * mean_l(norm[l, b]) + (1 - mean_weight) * max_l(norm[l, b])`.
    Returns `(candidate_block_ids_sorted_by_score, consensus_scores)` suitable for
    `build_evidence_refresh_token_ids(...)`.
    """
    import numpy as np

    mat = np.asarray(score_mat, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        return [], []
    n_layers, n_blocks = mat.shape
    start_row = max(0, int(round(n_layers * (1.0 - float(deep_layer_fraction)))))
    if start_row >= n_layers:
        start_row = n_layers - 1
    sub = np.maximum(mat[start_row:, :], 0.0)
    row_max = np.maximum(sub.max(axis=1, keepdims=True), 1e-9)
    norm = sub / row_max
    w_m = float(max(0.0, min(1.0, mean_weight)))
    consensus = w_m * norm.mean(axis=0) + (1.0 - w_m) * norm.max(axis=0)

    # Candidate pool: union of promoted blocks from deep layers (if provided), topped up by consensus rank
    cand: set[int] = set()
    if promoted_by_layer and layer_ids:
        for row_idx in range(start_row, min(n_layers, len(layer_ids))):
            lid = int(layer_ids[row_idx])
            for bid in promoted_by_layer.get(lid, ()):
                if 0 <= int(bid) < n_blocks:
                    cand.add(int(bid))
    if len(cand) < int(top_k_blocks):
        ranked = np.argsort(-consensus)[: min(n_blocks, int(top_k_blocks))]
        for bid in ranked.tolist():
            if consensus[bid] > 0.0:
                cand.add(int(bid))
    ordered = sorted(cand, key=lambda b: float(consensus[b]), reverse=True)[: int(top_k_blocks)]
    return ordered, [float(x) for x in consensus.tolist()]




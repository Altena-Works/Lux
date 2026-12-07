"""CPU unit tests for Lux v0.5 Phase F Submodular Multi-Term Coverage & Proximity Co-Occurrence."""

from __future__ import annotations

from photon_r.core.byte_engram import ByteEngramIndex


def test_submodular_coverage_prevents_repeated_entity_starvation() -> None:
    """A repeated proper noun across 10 blocks must NOT starve a rarer query predicate nearby."""
    idx = ByteEngramIndex(window_sizes=(8, 16), winnow_stride=2)
    # 80-block synthetic speech where 'Toby Schindelbeck' appears in 10 scattered blocks,
    # while 'police' appears in block 11 right after block 2's mention of Toby Schindelbeck.
    for b in range(80):
        if b in (2, 20, 30, 40, 50, 55, 60, 65, 70, 75):
            idx.add_block(b, f"Toby Schindelbeck addressed the city council in segment {b} about budgets.")
        elif b == 11:
            idx.add_block(b, "The law is a piece of paper. The police say they are not paid enough to enforce laws.")
        elif b in (15, 25, 35):
            idx.add_block(b, "According to the municipal register, attendance remained steady throughout the quarter.")
        else:
            idx.add_block(b, f"General municipal meeting minutes and routine procedural notes for section {b}.")
    idx.seal()

    query = "According to the text, what is Toby Schindelbeck's observation about the police?"
    base_scores = idx.query_scores(query)
    # Verify 'According' (sentence-initial discourse stopword) does NOT pollute top-3 base scores
    top3_base = [b for b, _ in sorted(base_scores.items(), key=lambda kv: -kv[1])[:3]]
    assert 15 not in top3_base and 25 not in top3_base and 35 not in top3_base

    # Phase F rescue MUST surface the uncovered predicate block 11 ('police') near block 2!
    rescued = idx.query_uncovered_term_rescue(query, base_scores, top_covered_k=8, max_rescue_blocks=3)
    assert 11 in rescued, f"Expected uncovered predicate block 11 ('police') rescued, got {rescued}"

    # Zero-regression monotonicity: once block 11 is merged into top cores, rescue returns {} (strict zero-op!)
    merged = dict(base_scores)
    merged[11] = max(base_scores.values()) + 1.0
    rescued_after = idx.query_uncovered_term_rescue(query, merged, top_covered_k=8, max_rescue_blocks=3)
    assert rescued_after == {}, f"Expected strict zero-op when all rare terms covered, got {rescued_after}"


def test_proximity_synergy_surfaces_multiterm_cooccurrence_with_domain_frequent_terms() -> None:
    """Blocks co-occurring >= 2 distinct query terms (even when one has df=35%) get positive synergy,
    while isolated single-term blocks get strictly 0.0 synergy."""
    idx = ByteEngramIndex(window_sizes=(8, 16), winnow_stride=2, max_df_fraction=0.25)
    for b in range(60):
        if b == 30:
            idx.add_block(b, "Spiking neural networks (SNNs) show strong potential for modeling the visual cortex.")
        elif b == 31:
            idx.add_block(b, "They capture the hierarchical dynamics of the biological visual system efficiently.")
        elif b in range(5, 27):
            # Domain-frequent term 'visual' appears in 24/60 = 40% (> 25% seal cap, <= 45% synergy cap!)
            idx.add_block(b, f"Standard visual benchmark table entry {b} without spiking details.")
        elif b == 50:
            idx.add_block(b, "Future potential applications in unrelated robotics hardware benchmarks.")
        else:
            idx.add_block(b, f"Unrelated background discussion paragraph number {b}.")
    idx.seal()

    query = "What is the potential of using SNNs in modeling the visual system?"
    base_scores = idx.query_scores(query)
    syn = idx.query_proximity_synergy_boost(query, base_scores, max_term_df_frac=0.45, prox_radius=4)
    # Block 30/31 co-occur SNNs + potential + modeling + visual + system -> top synergy!
    assert 30 in syn and 31 in syn
    top_syn_block = max(syn.items(), key=lambda kv: kv[1])[0]
    assert top_syn_block in (30, 31), f"Expected block 30 or 31 to lead synergy, got {top_syn_block}"
    # Isolated single-term block 50 ('potential' alone) must get strictly 0.0 synergy!
    assert syn.get(50, 0.0) == 0.0

    # Sprawling multi-option query (>16 distinct terms) MUST return {} (strict zero-op for LBv2_Ultra safety!)
    long_mcq = " ".join(f"optionterm{i}" for i in range(25)) + " SNNs visual system"
    assert idx.query_proximity_synergy_boost(long_mcq, base_scores) == {}
    assert idx.query_uncovered_term_rescue(long_mcq, base_scores) == {}


def test_gguf_run_cli_parser_and_gpu_guard() -> None:
    """Verify `lux gguf-run` CLI wiring and strict CPU-default GPU safety guard."""
    import pytest
    from photon_r.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["gguf-run", "--gguf", "dummy.gguf", "--prompt", "hello", "--device", "cuda:0"])
    assert args.command == "gguf-run"
    assert args.confirm_gpu is False
    with pytest.raises(RuntimeError, match="GPU execution blocked"):
        args.func(args)

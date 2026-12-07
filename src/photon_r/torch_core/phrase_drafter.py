"""Frozen-Target Phrase-Level Speculative Decoder (PHOTON Top-Down Parallel Chunk Decoder).

Based on arxiv-2611.12464:
- Keeps base Transformer & its tokenizer 100% frozen.
- Tiny MLP draft head (hidden -> 257 -> V_draft; 8K entries ~ 3.4M params) predicts multi-token
  phrases / code snippets / Japanese expressions in a separate draft vocabulary.
- Builds a bounded Prefix Tree (capped at max_tree_nodes <= 16 for DeepSeek-V4.1 --cpu-moe
  bandwidth sweet spot) with exact causal tree mask.
- Target model verifies all tree nodes in ONE forward pass -> 100% lossless greedy equivalence
  to the target proxy!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import torch
import torch.nn as nn


@dataclass(frozen=True)
class PhraseTreeBatch:
    """Packed prefix-tree candidate batch for single-pass target verification."""

    token_ids: list[int]  # length N_nodes <= max_tree_nodes (node 0 is root / last committed token)
    parent_idx: list[int]  # parent index in [0..N_nodes-1] (-1 for root)
    depths: list[int]  # tree depth of each node (0 for root)
    attention_mask: torch.Tensor  # (N_nodes, N_nodes) bool True where node i attends to node j


class FrozenTargetPhraseDrafter(nn.Module):
    """Lightweight phrase-level speculative draft head operating on frozen target hidden states."""

    def __init__(
        self,
        hidden_size: int,
        phrase_vocab: Sequence[Sequence[int]],
        bottleneck_dim: int = 257,
        max_tree_nodes: int = 16,
    ) -> None:
        super().__init__()
        if len(phrase_vocab) == 0:
            raise ValueError("phrase_vocab must contain at least 1 phrase entry")
        self.hidden_size = int(hidden_size)
        self.vocab_size = len(phrase_vocab)
        self.bottleneck_dim = int(bottleneck_dim)
        self.max_tree_nodes = int(max_tree_nodes)
        self.phrase_vocab: tuple[tuple[int, ...], ...] = tuple(tuple(int(t) for t in p) for p in phrase_vocab)

        self.norm = nn.LayerNorm(hidden_size, dtype=torch.float32)
        self.down = nn.Linear(hidden_size, bottleneck_dim, dtype=torch.float32)
        self.head = nn.Linear(bottleneck_dim, self.vocab_size, bias=False, dtype=torch.float32)

    def output_head_parameters(self) -> list[nn.Parameter]:
        """Subject to 0.2x LR scaling under WSD (Linger & Lose protection)."""
        return [self.head.weight]

    def forward(self, target_hidden: torch.Tensor) -> torch.Tensor:
        """Predict phrase logits of shape (..., V_draft) from frozen target hidden state."""
        h = self.norm(target_hidden.to(torch.float32))
        return self.head(torch.nn.functional.silu(self.down(h)))

    @torch.no_grad()
    def propose_prefix_tree(
        self,
        last_hidden: torch.Tensor,
        root_token_id: int,
        top_k_phrases: int = 6,
    ) -> PhraseTreeBatch:
        """Build a deduplicated prefix tree capped at `max_tree_nodes` from top-K phrase predictions."""
        logits = self.forward(last_hidden.reshape(-1))
        k = min(top_k_phrases, self.vocab_size)
        top_ids = torch.topk(logits, k=k, dim=-1).indices.tolist()

        token_ids: list[int] = [int(root_token_id)]
        parent_idx: list[int] = [-1]
        depths: list[int] = [0]
        children_map: dict[tuple[int, int], int] = {}  # (parent_node, tok_id) -> child_node

        for pid in top_ids:
            cur_parent = 0
            for tok in self.phrase_vocab[pid]:
                key = (cur_parent, tok)
                if key in children_map:
                    cur_parent = children_map[key]
                    continue
                if len(token_ids) >= self.max_tree_nodes:
                    break
                new_idx = len(token_ids)
                token_ids.append(tok)
                parent_idx.append(cur_parent)
                depths.append(depths[cur_parent] + 1)
                children_map[key] = new_idx
                cur_parent = new_idx
            if len(token_ids) >= self.max_tree_nodes:
                break

        # Build exact ancestor causal mask: node i attends to itself and all its ancestors
        n = len(token_ids)
        mask = torch.zeros((n, n), dtype=torch.bool)
        for i in range(n):
            cur = i
            while cur != -1:
                mask[i, cur] = True
                cur = parent_idx[cur]

        return PhraseTreeBatch(
            token_ids=token_ids,
            parent_idx=parent_idx,
            depths=depths,
            attention_mask=mask,
        )

    @staticmethod
    @torch.no_grad()
    def verify_phrase_tree(
        tree: PhraseTreeBatch,
        target_logits: torch.Tensor,
    ) -> tuple[list[int], list[int]]:
        """Exact lossless greedy verification over the prefix tree.

        Args:
            tree: PhraseTreeBatch of length N_nodes.
            target_logits: (N_nodes, V_target) logits from ONE forward pass of the target model.

        Returns:
            (accepted_token_ids, accepted_node_indices)
            Always returns at least 1 token (the target model's own argmax at root node 0 ->
            arithmetic floor = 1.0 token/pass, mathematically identical to greedy decoding!).
        """
        argmax_ids = torch.argmax(target_logits, dim=-1).tolist()
        # Index children by (parent_idx, token_id)
        child_lookup: dict[tuple[int, int], int] = {}
        for idx in range(1, len(tree.token_ids)):
            child_lookup[(tree.parent_idx[idx], tree.token_ids[idx])] = idx

        accepted_tokens: list[int] = []
        accepted_nodes: list[int] = [0]
        cur_node = 0

        while True:
            next_tok = int(argmax_ids[cur_node])
            accepted_tokens.append(next_tok)
            nxt = child_lookup.get((cur_node, next_tok))
            if nxt is None:
                break
            cur_node = nxt
            accepted_nodes.append(cur_node)

        return accepted_tokens, accepted_nodes

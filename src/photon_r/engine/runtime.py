"""PhotonREngine: End-to-End Chunked Prefill, Drift-Guarded Decode Loop & Speculative Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
import re
from typing import Any, Callable
import numpy as np
import torch
import torch.nn as nn

from photon_r.core.byte_engram import poly_hash_utf8
from photon_r.retrofit.config import EngineBudget, ModelProfile, RetrofitConfig
from photon_r.retrofit.hf_proxy import PhotonRetrofitHandle, attach_photon_r, detach_photon_r
from photon_r.torch_core.adapter import PhotonAdapterBundle
from photon_r.torch_core.phrase_drafter import FrozenTargetPhraseDrafter
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache

_EXACTNESS_PATTERN = re.compile(r'([0-9]{3,}|0x[0-9a-fA-F]+|[\{\}\[\]"`]|_[a-zA-Z0-9]+)')


@dataclass
class GenerationStats:
    """Telemetry returned alongside generated token IDs for auditing & benchmarking."""

    prompt_tokens: int
    generated_tokens: int
    forward_passes: int
    reroute_events: int
    circuit_breaker_promotions: int
    repetition_guard_triggers: int
    tokens_per_pass: float
    mean_entropy_trace: list[float] = field(default_factory=list)


def _supports_kwarg(fn: Any, kw: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD or p.name == kw:
            return True
    return False


def _forward_compact_outputs(
    model: nn.Module,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    need_logits: bool = True,
    need_hidden_states: bool = False,
    extra_kwargs: dict[str, Any] | None = None,
) -> Any:
    """PR #12 inspired bounded-output forward pass (zero wasted `(chunk_len x vocab)` buffers!).

    - Intermediate prefill chunks (`need_logits=False`, `need_hidden_states=False`): calls the
      transformer backbone directly (`model.model` / `model.transformer`) when available so
      `lm_head` is skipped completely (0 bytes of vocab logits allocated!), falling back to
      `logits_to_keep=1` if no standalone backbone attribute exists.
    - Final prefill chunk (`need_logits=True`): passes `logits_to_keep=1` (or `num_logits_to_keep=1`)
      so only 1 output row `(B, 1, V)` is computed instead of `(B, chunk_len, V)` (bit-identical!).
    """
    extras = dict(extra_kwargs) if extra_kwargs else {}
    if (not need_logits) and (not need_hidden_states):
        for attr in ("model", "transformer"):
            backbone = getattr(model, attr, None)
            if isinstance(backbone, nn.Module) and _supports_kwarg(backbone.forward, "position_ids"):
                b_kw = {k: v for k, v in extras.items() if _supports_kwarg(backbone.forward, k)}
                return backbone(input_ids=input_ids, position_ids=position_ids, **b_kw)

    kwargs: dict[str, Any] = {"position_ids": position_ids}
    for k, v in extras.items():
        if _supports_kwarg(model.forward, k):
            kwargs[k] = v
    if _supports_kwarg(model.forward, "output_hidden_states"):
        kwargs["output_hidden_states"] = need_hidden_states
    if int(input_ids.shape[1]) > 1:
        if _supports_kwarg(model.forward, "logits_to_keep"):
            kwargs["logits_to_keep"] = 1
        elif _supports_kwarg(model.forward, "num_logits_to_keep"):
            kwargs["num_logits_to_keep"] = 1
    return model(input_ids, **kwargs)


class PhotonREngine:
    """Full PHOTON-R Anti-Collapse Inference Engine (works on CPU or CUDA; CPU-safe default)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        profile: ModelProfile,
        adapters: PhotonAdapterBundle | None = None,
        drafter: FrozenTargetPhraseDrafter | None = None,
        retrofit_config: RetrofitConfig | None = None,
        budget: EngineBudget | None = None,
        decode_token_fn: Callable[[list[int]], str] | None = None,
    ) -> None:
        self.model = model
        self.profile = profile
        self.rcfg = retrofit_config if retrofit_config is not None else RetrofitConfig()
        self.budget = budget if budget is not None else EngineBudget()
        self.adapters = adapters if adapters is not None else PhotonAdapterBundle(profile)
        self.drafter = drafter
        self.decode_token_fn = decode_token_fn

        self.handle: PhotonRetrofitHandle = attach_photon_r(
            model,
            profile=profile,
            adapters=self.adapters,
            retrofit_config=self.rcfg,
            budget=self.budget,
            freeze_base=True,
        )

    def detach(self) -> None:
        detach_photon_r(self.handle)

    def _tokens_to_text(self, token_ids: list[int]) -> str:
        if self.decode_token_fn is not None:
            return self.decode_token_fn(token_ids)
        # Fallback deterministic UTF-8 byte representation when no tokenizer is attached
        return " ".join(f"T{t}" for t in token_ids)

    def _is_exactness_context(self, recent_text: str) -> bool:
        return bool(_EXACTNESS_PATTERN.search(recent_text))

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 64,
        chunk_size: int = 512,
        budget_tier0_blocks: float = 32.0,
        reroute_interval: int = 32,
        entropy_jump_sigma: float = 2.0,
        force_photon: bool = False,
        eos_token_id: int | None = None,
    ) -> tuple[torch.Tensor, GenerationStats]:
        """Run Chunked Prefill + Continuous Drift-Guarded Decode Loop.

        Args:
            input_ids: (1, PromptLen) integer token IDs.
            max_new_tokens: Maximum tokens to generate.
            chunk_size: Prefill chunk size (default 512) keeping peak memory bounded.
            budget_tier0_blocks: Global KKT Water-Filling HBM budget in Tier-0 block units.
            reroute_interval: Heartbeat interval (in generated tokens) for Mid-Decode Re-Routing.
            force_photon: Force PHOTON-R path even below `bypass_below_tokens` (for ablations).
        """
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"Expected input_ids of shape (1, T), got {tuple(input_ids.shape)}")
        device = input_ids.device
        prompt_len = int(input_ids.shape[1])

        cache = TorchRaggedKVCache(
            profile=self.profile,
            adapters=self.adapters,
            retrofit_config=self.rcfg,
            budget=self.budget,
        )
        self.handle.bind_cache(cache)
        for p in self.handle.proxies.values():
            p.force_photon = force_photon
        if self.handle.t2mlr_bridge is not None:
            self.handle.t2mlr_bridge.reset_state(batch_size=1, device=device)

        # --- Stage A: Chunked Prefill + Byte-Engram Indexing ---
        block_size = cache.layer_states[self.profile.kv_source_layers[0]].block_size
        sink_n = self.rcfg.sink_tokens
        prompt_list = input_ids[0].tolist()
        # Index every closed prompt block into UTF-8 Byte-Engram
        n_prompt_blocks = max(0, (prompt_len - sink_n) // block_size)
        for bid in range(n_prompt_blocks):
            s0 = sink_n + bid * block_size
            s1 = s0 + block_size
            cache.index_block_text(bid, self._tokens_to_text(prompt_list[s0:s1]))
        cache.byte_engram.seal()

        forward_passes = 0
        last_logits: torch.Tensor | None = None
        last_hidden: torch.Tensor | None = None
        need_drafter_h = self.drafter is not None
        for start in range(0, prompt_len, chunk_size):
            end = min(prompt_len, start + chunk_size)
            chunk = input_ids[:, start:end]
            pos = torch.arange(start, end, device=device, dtype=torch.long).unsqueeze(0)
            is_last_chunk = end >= prompt_len
            out = _forward_compact_outputs(
                self.model,
                chunk,
                pos,
                need_logits=is_last_chunk,
                need_hidden_states=(is_last_chunk and need_drafter_h),
            )
            forward_passes += 1
            if is_last_chunk:
                last_logits = out.logits[:, -1, :]
                if hasattr(out, "hidden_states") and out.hidden_states is not None:
                    last_hidden = out.hidden_states[-1][:, -1, :]

        assert last_logits is not None

        # Pre-answer Dual-Path + KKT Water-Filling rebalance
        reroute_events = 0
        if n_prompt_blocks > 0:
            q_tail_text = self._tokens_to_text(prompt_list[max(0, prompt_len - 64) :])
            cache.rebalance_global_budget(
                queries_by_layer=self.handle.collect_last_queries(),
                query_text=q_tail_text,
                budget_tier0_blocks=budget_tier0_blocks,
                device=device,
            )
            reroute_events += 1

        # --- Stage B: Continuous Drift-Guarded Decode Loop ---
        generated: list[int] = []
        entropy_trace: list[float] = []
        recent_hashes: list[int] = []
        rep_guard_triggers = 0
        cb_promotions = 0
        cur_pos = prompt_len

        next_tok = int(torch.argmax(last_logits, dim=-1).item())
        while len(generated) < max_new_tokens:
            generated.append(next_tok)
            if eos_token_id is not None and next_tok == eos_token_id:
                break

            # Repetition Loop Breaker via 16-byte rolling UTF-8 hash over generated tail
            gen_tail_text = self._tokens_to_text(generated[-16:])
            h_tail = poly_hash_utf8(gen_tail_text.encode("utf-8"))
            is_looping = h_tail in recent_hashes[-8:] and len(generated) >= 16
            recent_hashes.append(h_tail)

            # Optional Frozen-Target Phrase Speculative Step
            if (
                self.drafter is not None
                and last_hidden is not None
                and not is_looping
                and (max_new_tokens - len(generated)) >= 2
            ):
                tree = self.drafter.propose_prefix_tree(last_hidden, root_token_id=next_tok)
                # Verify linear main branch in 1 forward pass (tree root + longest greedy branch)
                branch_ids = [tree.token_ids[0]]
                cur_n = 0
                for idx in range(1, len(tree.token_ids)):
                    if tree.parent_idx[idx] == cur_n:
                        branch_ids.append(tree.token_ids[idx])
                        cur_n = idx
                tok_tensor = torch.tensor([branch_ids], device=device, dtype=torch.long)
                pos_tensor = torch.arange(cur_pos, cur_pos + len(branch_ids), device=device, dtype=torch.long).unsqueeze(0)
                cache.defer_demote = True
                out = self.model(tok_tensor, position_ids=pos_tensor, output_hidden_states=True)
                cache.defer_demote = False
                forward_passes += 1
                # Exact lossless greedy verification on branch
                branch_logits = out.logits[0]  # (L_b, V)
                accepted: list[int] = []
                for step_i in range(len(branch_ids)):
                    pred_tok = int(torch.argmax(branch_logits[step_i]).item())
                    accepted.append(pred_tok)
                    if step_i + 1 < len(branch_ids) and pred_tok != branch_ids[step_i + 1]:
                        break
                # Roll back rejected draft tokens BEFORE finalizing block demotions!
                n_committed_inputs = len(accepted)  # input positions actually validated
                n_rejected = len(branch_ids) - n_committed_inputs
                for st in cache.layer_states.values():
                    if n_rejected > 0:
                        st.rollback_tokens(n_rejected)
                    st.finalize_demotions()
                cur_pos += n_committed_inputs
                # Commit accepted prefix (all except final bonus token which feeds next iter)
                for tok_ok in accepted[:-1]:
                    if len(generated) < max_new_tokens:
                        generated.append(tok_ok)
                next_tok = accepted[-1]
                last_hidden = out.hidden_states[-1][:, n_committed_inputs - 1, :]
            else:
                tok_tensor = torch.tensor([[next_tok]], device=device, dtype=torch.long)
                pos_tensor = torch.tensor([[cur_pos]], device=device, dtype=torch.long)
                out = self.model(
                    tok_tensor,
                    position_ids=pos_tensor,
                    output_hidden_states=(self.drafter is not None),
                )
                forward_passes += 1
                cur_pos += 1
                step_logits = out.logits[:, -1, :].clone()
                if is_looping:
                    rep_guard_triggers += 1
                    # Dampen recently repeated tokens to break loop cleanly
                    for rtok in set(generated[-8:]):
                        step_logits[:, rtok] -= 3.0
                next_tok = int(torch.argmax(step_logits, dim=-1).item())
                if hasattr(out, "hidden_states") and out.hidden_states is not None:
                    last_hidden = out.hidden_states[-1][:, -1, :]

            # Event-Driven Mid-Decode Re-Routing (Entropy Jump / Heartbeat / Loop / Exactness)
            diags = self.handle.collect_diagnostics()
            if diags:
                cur_ent = float(np.mean([d.mean_entropy for d in diags.values()]))
                entropy_jump = False
                if len(entropy_trace) >= 4:
                    mu_e = float(np.mean(entropy_trace[-16:]))
                    sd_e = float(np.std(entropy_trace[-16:])) + 1e-4
                    entropy_jump = cur_ent > (mu_e + entropy_jump_sigma * sd_e)
                entropy_trace.append(cur_ent)

                need_reroute = (
                    entropy_jump
                    or is_looping
                    or (len(generated) % max(1, reroute_interval) == 0)
                )
                if need_reroute and n_prompt_blocks > 0:
                    w_eng = 4.0 if self._is_exactness_context(gen_tail_text) else 2.0
                    cache.rebalance_global_budget(
                        queries_by_layer=self.handle.collect_last_queries(),
                        query_text=gen_tail_text,
                        budget_tier0_blocks=budget_tier0_blocks,
                        w_engram=w_eng,
                        device=device,
                    )
                    reroute_events += 1

        self.handle.bind_cache(None)
        full_seq = torch.cat(
            [input_ids, torch.tensor([generated], device=device, dtype=torch.long)], dim=1
        )
        tpp = float(len(generated)) / float(max(1, forward_passes - math.ceil(prompt_len / chunk_size)))
        stats = GenerationStats(
            prompt_tokens=prompt_len,
            generated_tokens=len(generated),
            forward_passes=forward_passes,
            reroute_events=reroute_events,
            circuit_breaker_promotions=cb_promotions,
            repetition_guard_triggers=rep_guard_triggers,
            tokens_per_pass=tpp,
            mean_entropy_trace=entropy_trace,
        )
        return full_seq, stats

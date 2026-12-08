"""Bit-exact compact NVFP4/MXFP8 loader for `thinkingmachines/Inkling-2-Mini` on 16 GB GPUs.

Why this exists:
  `transformers` `Inkling2LoopDequantizeExperts` eagerly dequantizes all 24x128 experts to BF16
  (~51 GB RAM) during `from_pretrained()`. On a 16 GB RTX 5070 Ti + 190 GB host RAM:
  - Text-only dense weights (embed, 24x attn, norms, loop gates, routers, lm_head) = 3.22 GB -> GPU.
  - Looped core layers 6..17 (NVFP4, executed 3x per token = 75% of all 48 passes!) = 6.88 GB -> GPU.
  - Remaining 12 non-looped layers (0..5 NVFP4, 18..19 NVFP4, 20..23 MXFP8) = 8.79 GB -> pinned CPU RAM.
  - On forward, ONLY active `expert_hit` experts are dequantized on GPU using the exact
    `Inkling2LoopDequantizeExperts` E2M1 / MXFP8 formula -> 0.00e+00 quantization drift vs official HF!
"""

from __future__ import annotations

import gc
import re
import time
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, Inkling2LoopForCausalLM
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU


E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _make_e2m1_lut(device: torch.device) -> torch.Tensor:
    e2m1 = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
    byte = torch.arange(256, device=device)
    return torch.stack((e2m1[byte & 0xF], e2m1[byte >> 4]), dim=-1).contiguous()


def _dequant_nvfp4(
    w_u8: torch.Tensor,
    scale_f8: torch.Tensor,
    factor_f32: torch.Tensor,
    lut: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Bit-exact match to `Inkling2LoopDequantizeExperts` NVFP4 path (uses int32 indexing for 2x lower bandwidth)."""
    k, rows, half_cols = w_u8.shape
    block_scale = scale_f8.float()
    codes = w_u8.to(torch.int32)
    vals = lut[codes].view(*block_scale.shape, 16) * block_scale[..., None]
    vals = vals * factor_f32[:, None, None, None]
    return vals.reshape(k, rows, half_cols * 2).to(out_dtype)


def _dequant_mxfp8(
    w_f8: torch.Tensor,
    scale_u8: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Bit-exact match to `Inkling2LoopDequantizeExperts` MXFP8 path."""
    k, rows, cols = w_f8.shape
    block_scale = scale_u8.float()
    vals = w_f8.float().view(*block_scale.shape, 32)
    vals = vals * torch.exp2(block_scale - 127.0)[..., None]
    return vals.reshape(k, rows, cols).to(out_dtype)


class CompactInkling2Experts(nn.Module):
    """Drop-in replacement for `Inkling2LoopExperts` holding raw NVFP4/MXFP8 checkpoint tensors.

    Produces mathematically identical BF16 expert weights to `transformers` `Inkling2LoopDequantizeExperts`
    + `Interleave(dim=1)` while keeping memory at 573 MB/layer (NVFP4) or 1,051 MB/layer (MXFP8).
    """

    def __init__(
        self,
        config,
        *,
        is_nvfp4: bool,
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_factor: torch.Tensor | None = None,
        w2_factor: torch.Tensor | None = None,
        compute_device: torch.device,
        compute_dtype: torch.dtype = torch.bfloat16,
        resident_on_gpu: bool = True,
        prefill_expert_chunk: int = 16,
        shared_lut: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_experts = int(config.n_routed_experts)
        self.hidden_dim = int(config.hidden_size)
        self.intermediate_dim = int(config.moe_intermediate_size)
        self.is_nvfp4 = bool(is_nvfp4)
        self.compute_device = compute_device
        self.compute_dtype = compute_dtype
        self.resident_on_gpu = bool(resident_on_gpu)
        self.prefill_expert_chunk = int(prefill_expert_chunk)
        self.act_fn = Inkling2LoopSoftcappedSwiGLU(config)

        # Store raw compact tensors (GPU resident or pinned CPU RAM)
        if resident_on_gpu:
            self.w13_weight = w13_weight.to(compute_device, non_blocking=True)
            self.w13_scale = w13_scale.to(compute_device, non_blocking=True)
            self.w2_weight = w2_weight.to(compute_device, non_blocking=True)
            self.w2_scale = w2_scale.to(compute_device, non_blocking=True)
            self.w13_factor = w13_factor.to(compute_device, non_blocking=True) if w13_factor is not None else None
            self.w2_factor = w2_factor.to(compute_device, non_blocking=True) if w2_factor is not None else None
        else:
            pin = compute_device.type == "cuda"
            self.w13_weight = w13_weight.pin_memory() if pin else w13_weight
            self.w13_scale = w13_scale.pin_memory() if pin else w13_scale
            self.w2_weight = w2_weight.pin_memory() if pin else w2_weight
            self.w2_scale = w2_scale.pin_memory() if pin else w2_scale
            self.w13_factor = (
                w13_factor.to(compute_device, non_blocking=True) if w13_factor is not None else None
            )
            self.w2_factor = (
                w2_factor.to(compute_device, non_blocking=True) if w2_factor is not None else None
            )

        self._lut = shared_lut if shared_lut is not None else _make_e2m1_lut(compute_device)

    def _fetch_dequant_chunk(self, idx_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize a subset of experts `idx_t` (1D long tensor) onto `compute_device` in `compute_dtype`."""
        if self.resident_on_gpu:
            idx_src = idx_t.to(self.compute_device)
            w13_w = self.w13_weight.index_select(0, idx_src)
            w13_s = self.w13_scale.index_select(0, idx_src)
            w2_w = self.w2_weight.index_select(0, idx_src)
            w2_s = self.w2_scale.index_select(0, idx_src)
        else:
            idx_cpu = idx_t.cpu()
            w13_w = self.w13_weight.index_select(0, idx_cpu).to(self.compute_device, non_blocking=True)
            w13_s = self.w13_scale.index_select(0, idx_cpu).to(self.compute_device, non_blocking=True)
            w2_w = self.w2_weight.index_select(0, idx_cpu).to(self.compute_device, non_blocking=True)
            w2_s = self.w2_scale.index_select(0, idx_cpu).to(self.compute_device, non_blocking=True)
            idx_src = idx_t.to(self.compute_device)

        if self.is_nvfp4:
            assert self.w13_factor is not None and self.w2_factor is not None
            f13 = self.w13_factor.index_select(0, idx_src)
            f2 = self.w2_factor.index_select(0, idx_src)
            w13 = _dequant_nvfp4(w13_w, w13_s, f13, self._lut, self.compute_dtype)
            w2 = _dequant_nvfp4(w2_w, w2_s, f2, self._lut, self.compute_dtype)
        else:
            w13 = _dequant_mxfp8(w13_w, w13_s, self.compute_dtype)
            w2 = _dequant_mxfp8(w2_w, w2_s, self.compute_dtype)
        return w13, w2

    def dequant_single_interleaved(self, expert_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(gate_up_proj [2I, H], down_proj [H, I])` matching HF `Interleave(dim=1)` exactly."""
        idx_t = torch.tensor([expert_idx], dtype=torch.long)
        w13, w2 = self._fetch_dequant_chunk(idx_t)
        w13 = w13.view(1, self.intermediate_dim, 2, self.hidden_dim).transpose(1, 2).reshape(
            2 * self.intermediate_dim, self.hidden_dim
        ).contiguous()
        return w13, w2[0]

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        # Ultra-fast batched path for single-token decode (T == 1, top_k == 8)
        if num_tokens == 1:
            e_ids = top_k_index[0]  # [K]
            w13, w2 = self._fetch_dequant_chunk(e_ids)  # [K, 2I, H], [K, H, I]
            x = hidden_states.to(self.compute_dtype)  # [1, H]
            # w13 rows are interleaved [gate_0, up_0, gate_1, up_1, ...]
            gate_up = torch.einsum("d,kod->ko", x[0], w13)  # [K, 2I]
            act = self.act_fn(gate_up[:, 0::2], gate_up[:, 1::2])  # [K, I]
            out_k = torch.einsum("ki,kdi->kd", act, w2)  # [K, H]
            out = (out_k.float() * top_k_weights[0, :, None].float()).sum(dim=0, keepdim=True)
            return out.to(hidden_states.dtype)

        # General multi-token path (prefill / verify): sort tokens by expert (1 sync total, ZERO per-expert syncs!)
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        x_in = hidden_states.to(self.compute_dtype)
        top_k = top_k_index.shape[1]
        flat_exp = top_k_index.reshape(-1)  # [T*K]
        flat_tok = torch.arange(num_tokens, device=hidden_states.device, dtype=torch.long).repeat_interleave(top_k)
        flat_w = top_k_weights.reshape(-1)

        order = torch.argsort(flat_exp, stable=True)
        sorted_exp = flat_exp[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]

        counts = torch.bincount(sorted_exp, minlength=self.num_experts).cpu().tolist()
        offsets = [0] * (self.num_experts + 1)
        for e in range(self.num_experts):
            offsets[e + 1] = offsets[e] + counts[e]
        hit_list = [e for e in range(self.num_experts) if counts[e] > 0]
        if not hit_list:
            return final_hidden_states.to(hidden_states.dtype)

        n_hit = len(hit_list)
        for start in range(0, n_hit, self.prefill_expert_chunk):
            sub_list = hit_list[start : start + self.prefill_expert_chunk]
            sub_ids = torch.tensor(sub_list, dtype=torch.long, device=hidden_states.device)
            w13_chunk, w2_chunk = self._fetch_dequant_chunk(sub_ids)
            for local_i, exp_id in enumerate(sub_list):
                s0, s1 = offsets[exp_id], offsets[exp_id + 1]
                tok_idx = sorted_tok[s0:s1]
                w_sel = sorted_w[s0:s1]
                cur_x = x_in.index_select(0, tok_idx)
                gu = F.linear(cur_x, w13_chunk[local_i])
                act = self.act_fn(gu[..., 0::2], gu[..., 1::2])
                cur_out = F.linear(act, w2_chunk[local_i]) * w_sel[:, None]
                final_hidden_states.index_add_(0, tok_idx, cur_out.to(torch.float32))
            del w13_chunk, w2_chunk

        return final_hidden_states.to(hidden_states.dtype)


def _rename_inkling2_dense_key(key: str) -> str | None:
    """Apply the exact `transformers` `inkling2_loop_text` renames for non-expert, non-visual tensors."""
    if key.startswith("model.visual.") or ".mlp.experts." in key:
        return None
    if key in ("model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries"):
        return None  # handled jointly by merge op

    k = key
    # 1. Loop-specific renames first (matching conversion_mapping.py order)
    k = re.sub(r"controllers\.attn\.", "q_message_gate.", k)
    k = re.sub(r"controllers\.k\.", "k_message_gate.", k)
    k = re.sub(r"controllers\.v\.", "v_message_gate.", k)
    k = re.sub(r"controllers\.mlp\.", "mlp_message_gate.", k)
    k = re.sub(r"_message_gate\.down_weight", "_message_gate.down_proj.weight", k)
    k = re.sub(r"_message_gate\.gain_weight", "_message_gate.message_gate_proj.weight", k)
    k = re.sub(r"_message_gate\.forget_weight", "_message_gate.forget_gate_proj.weight", k)

    # 2. inkling2_text renames
    k = re.sub(r"model\.llm\.unembed\.", "lm_head.", k)
    k = re.sub(r"model\.llm\.", "model.", k)
    k = re.sub(r"embed\.weight", "embed_tokens.weight", k)
    k = re.sub(r"embed_norm\.", "embed_tokens.embed_norm.", k)
    k = k.replace("mlp.gate.bias", "mlp.gate.e_score_correction_bias")
    k = re.sub(r"\.attn\.", ".self_attn.", k)
    k = re.sub(r"self_attn\.wq_du", "self_attn.q_proj.linear", k)
    k = re.sub(r"self_attn\.wk_dv", "self_attn.k_proj.linear", k)
    k = re.sub(r"self_attn\.wv_dv", "self_attn.v_proj.linear", k)
    k = re.sub(r"self_attn\.k_sconv\.", "self_attn.k_proj.sconv.", k)
    k = re.sub(r"self_attn\.v_sconv\.", "self_attn.v_proj.sconv.", k)
    k = re.sub(r"self_attn\.rel_logits_proj\.", "self_attn.relative_position_bias.", k)
    k = re.sub(r"self_attn\.wr_du", "self_attn.relative_position_bias.linear", k)
    k = re.sub(r"self_attn\.q_l2_clip\.", "self_attn.q_proj.norm.", k)
    k = re.sub(r"self_attn\.rel_l2_clip\.", "self_attn.relative_position_bias.norm.", k)
    k = re.sub(r"self_attn\.wo_ud", "self_attn.o_proj.linear", k)
    k = re.sub(r"self_attn\.gate_attn", "self_attn.o_proj.gate_proj", k)
    k = re.sub(r"self_attn\.attn_sink_proj", "self_attn.sink_proj", k)
    k = re.sub(r"attn_sconv\.", "post_attention_convolution.", k)
    k = re.sub(r"mlp_sconv\.", "post_mlp_convolution.", k)
    k = re.sub(r"(convolution|sconv)\.weight(?!_)", r"\1.conv1d.weight", k)
    k = re.sub(r"(convolution|sconv)\.static_w", r"\1.static_weight", k)
    k = re.sub(r"(convolution|sconv)\.weight_proj", r"\1.weight_proj.weight", k)
    k = re.sub(r"mlp_norm", "post_attention_layernorm", k)
    k = re.sub(r"attn_norm", "input_layernorm", k)
    k = re.sub(r"(q|k|v)_input_norm", r"\1_input_layernorm", k)
    # Inkling2IndexOffsetWeightRename(offset=1)
    m = re.search(r"attn_res\.attn_queries\.(\d+)", k)
    if m:
        idx = int(m.group(1)) + 1
        k = re.sub(r"attn_res\.attn_queries\.\d+", f"layers.{idx}.attention_input.query", k)
    k = re.sub(r"attn_res\.mlp_queries\.(\d+)", r"layers.\1.mlp_input.query", k)
    k = re.sub(r"attn_res\.output_query", "final_input.query", k)
    return k


def load_inkling2_mini_compact(
    model_id_or_dir: str | Path = "thinkingmachines/Inkling-2-Mini",
    *,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    gpu_expert_layers: Iterable[int] | None = None,
    prefill_expert_chunk: int = 16,
) -> tuple[Inkling2LoopForCausalLM, AutoTokenizer, dict]:
    """Load `Inkling-2-Mini` text backbone onto GPU with bit-exact NVFP4/MXFP8 compact experts."""
    t0 = time.perf_counter()
    dev = torch.device(device)

    # Resolve snapshot directory
    p = Path(model_id_or_dir)
    if not p.exists():
        from huggingface_hub import snapshot_download

        p = Path(
            snapshot_download(
                str(model_id_or_dir),
                local_files_only=True,
                ignore_patterns=["mtp.safetensors", ".eval_results/*"],
            )
        )
    sf_path = p / "model-00001-of-00001.safetensors"
    if not sf_path.exists():
        raise FileNotFoundError(f"Expected safetensors at {sf_path}")

    full_cfg = AutoConfig.from_pretrained(str(p))
    text_cfg = full_cfg.get_text_config() if hasattr(full_cfg, "get_text_config") else full_cfg
    text_cfg.use_cache = True

    if gpu_expert_layers is None:
        # Default: ALL 12 looped core layers (6..17) on GPU -> 75% of all 48 passes run 100% on GPU!
        gpu_exp_set = set(range(int(text_cfg.loop_layer_index_start), int(text_cfg.loop_layer_index_end)))
    else:
        gpu_exp_set = {int(i) for i in gpu_expert_layers}

    # 1. Instantiate skeleton on meta device (0 RAM / 0 VRAM)
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(text_cfg)

    # Track strict FP32 modules from Inkling2LoopPreTrainedModel
    fp32_patterns = tuple(getattr(model, "_keep_in_fp32_modules_strict", ()))

    def _target_dtype(param_name: str, default_dt: torch.dtype) -> torch.dtype:
        for pat in fp32_patterns:
            if pat in param_name:
                return torch.float32
        return default_dt

    # 2. Load dense text tensors directly from safetensors (skipping vision + experts)
    param_map = dict(model.named_parameters())
    buf_map = dict(model.named_buffers())
    all_targets = {**param_map, **buf_map}
    dense_sd: dict[str, torch.Tensor] = {}

    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        # Jointly merge cross-pass message queries
        q_am = f.get_tensor("model.llm.middle_cycle_cross_pass_queries")
        q_kv = f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries")
        q_attn, q_mlp = q_am.unflatten(0, (-1, 2)).unbind(1)
        q_k, q_v = q_kv.unflatten(0, (-1, 2)).unbind(1)
        dense_sd["model.message_input.query"] = torch.stack((q_attn, q_k, q_v, q_mlp), dim=1).to(
            device=dev, dtype=torch.float32
        )

        for k in keys:
            dst = _rename_inkling2_dense_key(k)
            if dst is None:
                continue
            t = f.get_tensor(k)
            if dst == "lm_head.weight":
                # Inkling2UnpadVocab
                t = t[: int(text_cfg.unpadded_vocab_size)].contiguous()
            if dst not in all_targets:
                raise KeyError(f"Unmapped Inkling2 key: {k} -> {dst}")
            dt = _target_dtype(dst, dtype)
            dense_sd[dst] = t.to(device=dev, dtype=dt)

        # Verify zero missing dense keys (everything except mlp.experts.{gate_up_proj,down_proj})
        expected_dense = {
            name for name in all_targets if ".mlp.experts.gate_up_proj" not in name and ".mlp.experts.down_proj" not in name
        }
        missing = expected_dense - set(dense_sd.keys())
        if missing:
            raise RuntimeError(f"Missing dense keys ({len(missing)}): {sorted(missing)[:10]}")

        # Materialize dense weights onto GPU
        model.load_state_dict(dense_sd, strict=False, assign=True)
        del dense_sd

        # 3. Replace each layer's `mlp.experts` with bit-exact `CompactInkling2Experts`
        shared_lut = _make_e2m1_lut(dev)
        gpu_exp_bytes = 0
        cpu_exp_bytes = 0
        for lid in range(int(text_cfg.num_hidden_layers)):
            pfx = f"model.llm.layers.{lid}.mlp.experts."
            w13_w = f.get_tensor(pfx + "w13_weight")
            w13_s = f.get_tensor(pfx + "w13_weight_scale")
            w2_w = f.get_tensor(pfx + "w2_weight")
            w2_s = f.get_tensor(pfx + "w2_weight_scale")
            is_nvfp4 = (pfx + "w13_weight_amax") in keys
            if is_nvfp4:
                w13_f = f.get_tensor(pfx + "w13_weight_amax").float() / f.get_tensor(
                    pfx + "w13_weight_outer_scale_denominator"
                ).float()
                w2_f = f.get_tensor(pfx + "w2_weight_amax").float() / f.get_tensor(
                    pfx + "w2_weight_outer_scale_denominator"
                ).float()
            else:
                w13_f = None
                w2_f = None

            on_gpu = lid in gpu_exp_set
            layer_bytes = (
                w13_w.numel() * w13_w.element_size()
                + w13_s.numel() * w13_s.element_size()
                + w2_w.numel() * w2_w.element_size()
                + w2_s.numel() * w2_s.element_size()
            )
            if on_gpu:
                gpu_exp_bytes += layer_bytes
            else:
                cpu_exp_bytes += layer_bytes

            compact_mod = CompactInkling2Experts(
                text_cfg,
                is_nvfp4=is_nvfp4,
                w13_weight=w13_w,
                w13_scale=w13_s,
                w2_weight=w2_w,
                w2_scale=w2_s,
                w13_factor=w13_f,
                w2_factor=w2_f,
                compute_device=dev,
                compute_dtype=dtype,
                resident_on_gpu=on_gpu,
                prefill_expert_chunk=prefill_expert_chunk,
                shared_lut=shared_lut,
            )
            model.model.layers[lid].mlp.experts = compact_mod

    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(p))
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        vram_gb = torch.cuda.memory_allocated(dev) / (1024**3)
    else:
        vram_gb = 0.0

    info = {
        "snapshot_dir": str(p),
        "load_sec": round(time.perf_counter() - t0, 2),
        "gpu_expert_layers": sorted(gpu_exp_set),
        "gpu_expert_gb": round(gpu_exp_bytes / (1024**3), 3),
        "cpu_expert_gb": round(cpu_exp_bytes / (1024**3), 3),
        "model_vram_gb": round(vram_gb, 3),
    }
    return model, tokenizer, info


if __name__ == "__main__":
    import json
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tok, info = load_inkling2_mini_compact(device=dev)
    print("LOAD INFO:", json.dumps(info, indent=2))

    # 1. Bit-exact parity verification against HF Inkling2LoopDequantizeExperts on NVFP4 (L6) & MXFP8 (L23)
    sf_path = Path(info["snapshot_dir"]) / "model-00001-of-00001.safetensors"
    hf_deq = Inkling2LoopDequantizeExperts()
    hf_ilv = Interleave(dim=1)
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        for lid, label in [(6, "NVFP4"), (23, "MXFP8")]:
            pfx = f"model.llm.layers.{lid}.mlp.experts."
            pats = ["w13_weight", "w13_weight_scale", "w13_weight_amax", "w13_weight_outer_scale_denominator"]
            inp = {}
            for pat in pats:
                if (pfx + pat) in f.keys():
                    t = f.get_tensor(pfx + pat)
                    # slice first 8 experts to keep verification instant
                    inp[pat] = t[:8] if t.ndim >= 1 and t.shape[0] == 128 else t
            ref_w13 = hf_deq.convert(inp, pats, ["gate_up_proj"])["gate_up_proj"]
            ref_w13 = hf_ilv.convert({"gate_up_proj": ref_w13}, ["gate_up_proj"], ["gate_up_proj"])["gate_up_proj"]

            mod = model.model.layers[lid].mlp.experts
            got_w13_0, _ = mod.dequant_single_interleaved(0)
            diff = (got_w13_0.cpu().float() - ref_w13[0].float()).abs().max().item()
            print(f"Bit-exact parity L{lid:02d} ({label}): max_abs_err={diff:.3e}")
            assert diff == 0.0, f"Non-zero diff on L{lid}: {diff}"

    # 2. Real greedy generation smoke test!
    prompt = "The capital of Japan is"
    ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
    with torch.no_grad():
        t_p0 = time.perf_counter()
        out = model(input_ids=ids, use_cache=True)
        torch.cuda.synchronize()
        t_p1 = time.perf_counter()
        cache = out.cache
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen = [int(next_tok.item())]
        t_d0 = time.perf_counter()
        cur_pos = ids.shape[1]
        for _ in range(15):
            out = model(
                input_ids=next_tok,
                position_ids=torch.tensor([[cur_pos]], device=dev, dtype=torch.long),
                cache=cache,
                use_cache=True,
            )
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen.append(int(next_tok.item()))
            cur_pos += 1
        torch.cuda.synchronize()
        t_d1 = time.perf_counter()
    print(f"Prefill ({ids.shape[1]} tok): {(t_p1-t_p0)*1000:.1f} ms | Decode 15 tok: {15/(t_d1-t_d0):.2f} tok/s")
    print(f"Peak VRAM: {torch.cuda.max_memory_allocated()/(1024**3):.3f} GB")
    print("Generated:", repr(prompt + tok.decode(gen)))

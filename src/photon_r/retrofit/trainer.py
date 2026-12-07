"""PyTorch Stage-1 (Attention Output Reconstruction) & Stage-2 (WSD + 0.2x LR) Calibrator."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

from photon_r.engine.runtime import _forward_compact_outputs, _supports_kwarg
from photon_r.giant.exstrata_gate import ExStrataGateReport, evaluate_exstrata_gate
from photon_r.retrofit.calibration import WSDConfig, wsd_learning_rate
from photon_r.retrofit.config import ModelProfile, RetrofitConfig
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r
from photon_r.torch_core.adapter import PhotonAdapterBundle
from photon_r.torch_core.ragged_kv import TorchRaggedKVCache, ragged_attention_forward
from photon_r.torch_core.rope_ops import apply_rope_partial_torch


@dataclass
class CalibrationReport:
    """Summary metrics recorded during Stage-1 & Stage-2 calibration."""

    layers_calibrated: int
    initial_attn_mse: float
    final_attn_mse: float
    best_step: int
    adapter_params: int
    saved_path: str | None = None


@dataclass
class Stage2DistillReport:
    """Telemetry returned by Lux v0.7 End-to-End Stage-2 Logit-KL + CE Distillation."""

    steps_run: int
    tokens_seen: int
    initial_kl: float
    final_kl: float
    best_ema_kl: float
    final_ce: float
    early_cooldown_step: int | None
    checkpoint_paths: tuple[str, ...] = ()
    exstrata_gate: ExStrataGateReport | None = None
    saved_path: str | None = None


def _exact_causal_attention(
    q_pre: torch.Tensor,
    k_pre: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    spec,
    omega: torch.Tensor,
) -> torch.Tensor:
    """Exact full-KV causal attention target used as Stage-1 ground truth."""
    b, h_q, seq_len, d = q_pre.shape
    h_kv = k_pre.shape[1]
    group = h_q // h_kv
    q_rot = apply_rope_partial_torch(q_pre.to(torch.float32), positions.to(torch.float32), spec, omega=omega)
    k_rot = apply_rope_partial_torch(k_pre.to(torch.float32), positions.to(torch.float32), spec, omega=omega)
    if group > 1:
        k_rot = k_rot.repeat_interleave(group, dim=1)
        v_exp = v.to(torch.float32).repeat_interleave(group, dim=1)
    else:
        v_exp = v.to(torch.float32)

    logits = torch.matmul(q_rot, k_rot.transpose(-1, -2)) / math.sqrt(float(d))
    causal_mask = positions.view(1, 1, 1, -1) > positions.view(1, 1, -1, 1)
    logits = logits.masked_fill(causal_mask, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return torch.matmul(probs, v_exp)


class PhotonCalibrator:
    """Two-stage offline/WSD calibrator keeping base model weights 100% frozen."""

    def __init__(
        self,
        model: nn.Module,
        profile: ModelProfile,
        *,
        retrofit_config: RetrofitConfig | None = None,
        bottleneck_dim: int = 64,
        lora_rank: int = 8,
    ) -> None:
        self.model = model
        self.profile = profile
        self.rcfg = retrofit_config if retrofit_config is not None else RetrofitConfig()
        self.adapters = PhotonAdapterBundle(
            profile, bottleneck_dim=bottleneck_dim, lora_rank=lora_rank
        )

    @torch.no_grad()
    def sweep_pre_rope_samples(
        self,
        calibration_batches: Sequence[torch.Tensor],
    ) -> dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        """Stage-1 Sweep: run base model once, capture Pre-RoPE (Q, K, V) per global layer, fit centroids."""
        handle = attach_photon_r(
            self.model,
            profile=self.profile,
            retrofit_config=RetrofitConfig(bypass_below_tokens=10**9, enable_t2mlr_bridge=False),
            freeze_base=True,
        )
        captured: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
            lid: [] for lid in self.profile.kv_source_layers
        }
        for _, proxy in handle.proxies.items():
            proxy.capture_buffers_by_layer = {log_lid: captured[log_lid] for log_lid in proxy.logical_layer_ids}

        try:
            for batch in calibration_batches:
                handle.reset_loop_cursors()
                seq_len = batch.shape[1]
                pos = torch.arange(seq_len, device=batch.device, dtype=torch.long).unsqueeze(0)
                # PR #12 optimization: skip lm_head completely during Stage-1 QKV sweep!
                _forward_compact_outputs(self.model, batch, pos, need_logits=False, need_hidden_states=False)
        finally:
            detach_photon_r(handle)

        # Fit exact per-KV-head static DC mean-cone centroids mu_K, mu_V
        for lid, samples in captured.items():
            if not samples:
                continue
            all_k = torch.cat([kp.to(torch.float32) for _, kp, _ in samples], dim=2)  # (B, H_kv, T, D)
            all_v = torch.cat([vp.to(torch.float32) for _, _, vp in samples], dim=2)
            mu_k = all_k.mean(dim=(0, 2))  # (H_kv, D)
            mu_v = all_v.mean(dim=(0, 2))
            self.adapters.get_layer(lid).set_centroids(mu_k, mu_v)

        return captured

    def calibrate(
        self,
        calibration_batches: Sequence[torch.Tensor],
        *,
        wsd_config: WSDConfig | None = None,
        block_size: int = 16,
        sink_tokens: int = 4,
        recent_window_tokens: int = 16,
        save_path: str | Path | None = None,
    ) -> CalibrationReport:
        """Run Stage-1 centroid sweep + Stage-2 WSD Attention-Output-Reconstruction training.

        Notice:
        - Base model is NEVER run during the gradient loop (0.00 GiB teacher VRAM during training!).
        - WSD schedule with 10% cooldown + 0.2x LR on output heads prevents Linger & Lose collapse.
        """
        captured = self.sweep_pre_rope_samples(calibration_batches)
        train_device = calibration_batches[0].device if calibration_batches else torch.device("cpu")
        self.adapters.to(device=train_device)
        cfg = wsd_config if wsd_config is not None else WSDConfig(total_steps=30, peak_lr=2e-3, min_lr=1e-4)

        param_groups = self.adapters.parameter_groups_for_wsd(
            peak_lr=cfg.peak_lr, output_scale=cfg.output_head_lr_scale
        )
        optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)

        # Precompute exact Full-KV attention targets once per layer/sample
        targets: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for lid, samples in captured.items():
            adapter = self.adapters.get_layer(lid)
            for qp, kp, vp in samples:
                qp_d = qp.to(device=train_device, dtype=torch.float32)
                kp_d = kp.to(device=train_device, dtype=torch.float32)
                vp_d = vp.to(device=train_device, dtype=torch.float32)
                seq_len = qp_d.shape[2]
                pos = torch.arange(seq_len, device=train_device, dtype=torch.long)
                with torch.no_grad():
                    o_exact = _exact_causal_attention(qp_d, kp_d, vp_d, pos, adapter.spec, adapter.omega)
                targets.append((lid, qp_d, kp_d, vp_d, pos, o_exact))

        initial_mse = float("inf")
        best_mse = float("inf")
        best_step = 0
        best_state: dict[str, torch.Tensor] | None = None
        last_mse = float("inf")

        for step in range(cfg.total_steps):
            # Apply WSD schedule with separate 0.2x LR for output-head group
            for g in optimizer.param_groups:
                g["lr"] = wsd_learning_rate(step, cfg, is_output_head=bool(g["is_output_head"]))

            optimizer.zero_grad()
            total_loss = torch.tensor(0.0, device=train_device, dtype=torch.float32)
            count = 0

            for lid, qp, kp, vp, pos, o_exact in targets:
                rcfg_step = RetrofitConfig(
                    tier2_block_size=block_size,
                    tier2_dual_slot=True,
                    sink_tokens=sink_tokens,
                    recent_window_tokens=recent_window_tokens,
                )
                cache = TorchRaggedKVCache(self.profile, self.adapters, retrofit_config=rcfg_step)
                st = cache.layer_states[lid]
                # Append full sequence so older blocks compress through differentiable adapter
                st.append_kv(kp, vp, pos)
                o_photon, _ = ragged_attention_forward(qp, pos, st, causal=True)
                # Evaluate reconstruction MSE over suffix tokens attending to compressed history
                eval_start = min(qp.shape[2] - 1, sink_tokens + block_size)
                loss = F.mse_loss(o_photon[:, :, eval_start:, :], o_exact[:, :, eval_start:, :])
                total_loss = total_loss + loss
                count += 1

            mean_loss = total_loss / float(max(1, count))
            loss_val = float(mean_loss.item())
            if step == 0:
                initial_mse = loss_val
            last_mse = loss_val

            if loss_val < best_mse:
                best_mse = loss_val
                best_step = step
                best_state = {k: v.detach().clone() for k, v in self.adapters.state_dict().items()}

            mean_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.adapters.parameters(), max_norm=1.0)
            optimizer.step()

        if best_state is not None:
            self.adapters.load_state_dict(best_state)

        saved_str: str | None = None
        if save_path is not None:
            saved_str = str(self.adapters.save_safetensors(save_path))

        return CalibrationReport(
            layers_calibrated=len(captured),
            initial_attn_mse=initial_mse,
            final_attn_mse=min(best_mse, last_mse),
            best_step=best_step,
            adapter_params=self.adapters.num_parameters(),
            saved_path=saved_str,
        )

    def calibrate_v03_value_weighted(
        self,
        calibration_batches: Sequence[torch.Tensor],
        *,
        wsd_config: WSDConfig | None = None,
        block_size: int = 32,
        sink_tokens: int = 4,
        recent_window_tokens: int = 64,
        far_query_offset: int = 128,
        salience_kl_weight: float = 0.15,
        save_path: str | Path | None = None,
    ) -> CalibrationReport:
        """Lux v0.3 Turn 7A Value-Weighted Far-Query Max-Head Salience Stage-2 Calibration (<45s).

        Trains the 111,944-param adapter with:
          1. Exact Full-KV attention output reconstruction MSE (under block_size=32 Dual-Slot).
          2. Value-Weighted Far-Query Max-Head Salience distillation:
               w_i* = avg_{t >= i + far_query_offset}(max_{h in G} alpha_{t,h,i}) * ||v_i - v_bar_b||_2
             so the Dual-Slot salience gate prioritizes tokens that carry high-value residual
             information to distant queries (code definitions, entities, multi-hop bridges!).
          3. Constrained non-positive tier bias delta_l = -softplus(raw) <= 0 (Zero-Breaker safe!).
        """
        captured = self.sweep_pre_rope_samples(calibration_batches)
        train_device = calibration_batches[0].device if calibration_batches else torch.device("cpu")
        self.adapters.to(device=train_device)
        for lid in self.profile.kv_source_layers:
            ad = self.adapters.get_layer(lid)
            ad.constrain_non_positive_tier_bias = True
            with torch.no_grad():
                # Initialize raw delta negative so -softplus(-4.0) ~= -0.018 (near zero start)
                ad.delta_tier_123.fill_(-4.0)

        cfg = wsd_config if wsd_config is not None else WSDConfig(total_steps=45, peak_lr=2.5e-3, min_lr=1e-4)
        param_groups = self.adapters.parameter_groups_for_wsd(
            peak_lr=cfg.peak_lr, output_scale=cfg.output_head_lr_scale
        )
        optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)

        # Precompute exact Full-KV attention output + Value-Weighted Far-Query Max-Head Salience targets!
        targets = []
        for lid, samples in captured.items():
            ad = self.adapters.get_layer(lid)
            h_kv = ad.num_kv_heads
            group = max(1, ad.num_q_heads // h_kv)
            for qp, kp, vp in samples:
                qp_d = qp.to(device=train_device, dtype=torch.float32)
                kp_d = kp.to(device=train_device, dtype=torch.float32)
                vp_d = vp.to(device=train_device, dtype=torch.float32)
                seq_len = qp_d.shape[2]
                pos = torch.arange(seq_len, device=train_device, dtype=torch.long)
                with torch.no_grad():
                    q_rot = apply_rope_partial_torch(qp_d, pos.to(torch.float32), ad.spec, omega=ad.omega)
                    k_rot = apply_rope_partial_torch(kp_d, pos.to(torch.float32), ad.spec, omega=ad.omega)
                    k_exp = k_rot.repeat_interleave(group, dim=1) if group > 1 else k_rot
                    v_exp = vp_d.repeat_interleave(group, dim=1) if group > 1 else vp_d
                    logits = torch.matmul(q_rot, k_exp.transpose(-1, -2)) / math.sqrt(float(ad.spec.head_dim))
                    cmask = pos.view(1, 1, 1, -1) > pos.view(1, 1, -1, 1)
                    probs = F.softmax(logits.masked_fill(cmask, float("-inf")), dim=-1)  # (B, H_q, T, T)
                    o_exact = torch.matmul(probs, v_exp)

                    # Max across GQA group heads per KV head: (B, H_kv, T_q, T_k)
                    p_grp_max = probs.view(probs.shape[0], h_kv, group, seq_len, seq_len).amax(dim=2)
                    # Far-query mask: t >= i + far_query_offset
                    far_mask = (pos.view(seq_len, 1) >= (pos.view(1, seq_len) + far_query_offset)).to(torch.float32)
                    far_denom = torch.clamp(far_mask.sum(dim=0), min=1.0)  # (T_k,)
                    far_sal = (p_grp_max * far_mask.view(1, 1, seq_len, seq_len)).sum(dim=2) / far_denom.view(1, 1, -1)

                    # Per-block value residual norm ||v_i - v_bar_b||_2 on closed blocks [sink .. sink + n_blk*C_b)
                    n_blk = max(0, (seq_len - sink_tokens - recent_window_tokens) // block_size)
                    if n_blk > 0:
                        u0, u1 = sink_tokens, sink_tokens + n_blk * block_size
                        v_blk = vp_d[:, :, u0:u1, :].view(vp_d.shape[0], h_kv, n_blk, block_size, -1)
                        v_bar = v_blk.mean(dim=3, keepdim=True)
                        v_res_norm = torch.linalg.norm(v_blk - v_bar, dim=-1)  # (B, H_kv, n_blk, C_b)
                        w_star = far_sal[:, :, u0:u1].view(vp_d.shape[0], h_kv, n_blk, block_size) * v_res_norm
                        w_target_probs = F.softmax(torch.log(torch.clamp(w_star, min=1e-7)), dim=-1)
                    else:
                        w_target_probs = None
                targets.append((lid, qp_d, kp_d, vp_d, pos, o_exact, w_target_probs, n_blk))

        initial_mse = float("inf")
        best_mse = float("inf")
        best_step = 0
        best_state: dict[str, torch.Tensor] | None = None
        last_mse = float("inf")

        for step in range(cfg.total_steps):
            for g in optimizer.param_groups:
                g["lr"] = wsd_learning_rate(step, cfg, is_output_head=bool(g["is_output_head"]))
            optimizer.zero_grad()
            total_loss = torch.tensor(0.0, device=train_device, dtype=torch.float32)
            mse_accum = 0.0
            count = 0

            for lid, qp, kp, vp, pos, o_exact, w_target_probs, n_blk in targets:
                rcfg_step = RetrofitConfig(
                    tier2_block_size=block_size,
                    tier2_dual_slot=True,
                    sink_tokens=sink_tokens,
                    recent_window_tokens=recent_window_tokens,
                )
                cache = TorchRaggedKVCache(self.profile, self.adapters, retrofit_config=rcfg_step)
                st = cache.layer_states[lid]
                st.block_size = block_size
                st.append_kv(kp, vp, pos)
                o_photon, _ = ragged_attention_forward(qp, pos, st, causal=True)
                eval_start = min(qp.shape[2] - 1, sink_tokens + block_size)
                mse_loss = F.mse_loss(o_photon[:, :, eval_start:, :], o_exact[:, :, eval_start:, :])
                loss = mse_loss

                # Value-Weighted Far-Query Salience KL distillation
                if w_target_probs is not None and n_blk > 0 and salience_kl_weight > 0.0:
                    ad = self.adapters.get_layer(lid)
                    u0, u1 = sink_tokens, sink_tokens + n_blk * block_size
                    k_blk = kp[:, :, u0:u1, :].view(kp.shape[0], ad.num_kv_heads, n_blk, block_size, -1)
                    v_blk = vp[:, :, u0:u1, :].view(vp.shape[0], ad.num_kv_heads, n_blk, block_size, -1)
                    k_c = k_blk - ad.mu_k.view(1, ad.num_kv_heads, 1, 1, -1)
                    v_c = v_blk - ad.mu_v.view(1, ad.num_kv_heads, 1, 1, -1)
                    pred_log_p = F.log_softmax(ad.compute_salience_logits(k_c, v_c), dim=-1)
                    kl_loss = F.kl_div(
                        pred_log_p.reshape(-1, block_size),
                        w_target_probs.reshape(-1, block_size),
                        reduction="batchmean",
                    )
                    loss = loss + float(salience_kl_weight) * kl_loss

                total_loss = total_loss + loss
                mse_accum += float(mse_loss.item())
                count += 1

            mean_loss = total_loss / float(max(1, count))
            mean_mse = mse_accum / float(max(1, count))
            if step == 0:
                initial_mse = mean_mse
            last_mse = mean_mse
            if mean_mse < best_mse:
                best_mse = mean_mse
                best_step = step
                best_state = {k: v.detach().clone() for k, v in self.adapters.state_dict().items()}

            mean_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.adapters.parameters(), max_norm=1.0)
            optimizer.step()

        if best_state is not None:
            self.adapters.load_state_dict(best_state)
        # Bake -softplus(raw) directly into delta_tier_123 so saved safetensors loads cleanly anywhere!
        with torch.no_grad():
            for lid in self.profile.kv_source_layers:
                ad = self.adapters.get_layer(lid)
                ad.delta_tier_123.copy_(-F.softplus(ad.delta_tier_123))
                ad.constrain_non_positive_tier_bias = False

        saved_str: str | None = None
        if save_path is not None:
            saved_str = str(self.adapters.save_safetensors(save_path))

        return CalibrationReport(
            layers_calibrated=len(captured),
            initial_attn_mse=initial_mse,
            final_attn_mse=min(best_mse, last_mse),
            best_step=best_step,
            adapter_params=self.adapters.num_parameters(),
            saved_path=saved_str,
        )

    def calibrate_v04_retrieval_aware(
        self,
        calibration_batches: Sequence[torch.Tensor],
        *,
        wsd_config: WSDConfig | None = None,
        block_size: int = 32,
        sink_tokens: int = 4,
        recent_window_tokens: int = 64,
        far_query_offset: int = 128,
        salience_kl_weight: float = 0.15,
        retrieval_loss_weight: float = 0.20,
        save_path: str | Path | None = None,
    ) -> CalibrationReport:
        """Lux v0.4 Phase E: Retrieval-Aware Value-Weighted Stage-2 Calibration.

        Extends v0.3 Value-Weighted Salience Calibration with a differentiable Far-Query Block
        Retrieval InfoNCE Loss:
          - For every far query t, computes exact Full-KV block attention mass P_exact(t, b)
            and identifies the true evidence block b*(t) = argmax_b P_exact(t, b).
          - Trains the 112K-param adapter (base weights 100% frozen, delta_l <= 0) so compressed
            dual-slot keys rank the true evidence block #1 under Semantic MaxSim!
        """
        captured = self.sweep_pre_rope_samples(calibration_batches)
        train_device = calibration_batches[0].device if calibration_batches else torch.device("cpu")
        self.adapters.to(device=train_device, dtype=torch.float32)

        with torch.no_grad():
            for lid in self.profile.kv_source_layers:
                ad = self.adapters.get_layer(lid)
                ad.constrain_non_positive_tier_bias = True
                ad.delta_tier_123.fill_(-4.0)

        cfg = wsd_config if wsd_config is not None else WSDConfig(total_steps=50, peak_lr=2.5e-3, min_lr=1e-4)
        param_groups = self.adapters.parameter_groups_for_wsd(
            peak_lr=cfg.peak_lr, output_scale=cfg.output_head_lr_scale
        )
        optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)

        targets = []
        for lid, samples in captured.items():
            ad = self.adapters.get_layer(lid)
            h_kv = ad.num_kv_heads
            group = max(1, ad.num_q_heads // h_kv)
            for qp, kp, vp in samples:
                qp_d = qp.to(device=train_device, dtype=torch.float32)
                kp_d = kp.to(device=train_device, dtype=torch.float32)
                vp_d = vp.to(device=train_device, dtype=torch.float32)
                seq_len = qp_d.shape[2]
                pos = torch.arange(seq_len, device=train_device, dtype=torch.long)
                with torch.no_grad():
                    q_rot = apply_rope_partial_torch(qp_d, pos.to(torch.float32), ad.spec, omega=ad.omega)
                    k_rot = apply_rope_partial_torch(kp_d, pos.to(torch.float32), ad.spec, omega=ad.omega)
                    k_exp = k_rot.repeat_interleave(group, dim=1) if group > 1 else k_rot
                    v_exp = vp_d.repeat_interleave(group, dim=1) if group > 1 else vp_d
                    logits = torch.matmul(q_rot, k_exp.transpose(-1, -2)) / math.sqrt(float(ad.spec.head_dim))
                    cmask = pos.view(1, 1, 1, -1) > pos.view(1, 1, -1, 1)
                    probs = F.softmax(logits.masked_fill(cmask, float("-inf")), dim=-1)
                    o_exact = torch.matmul(probs, v_exp)

                    p_grp_max = probs.view(probs.shape[0], h_kv, group, seq_len, seq_len).amax(dim=2)
                    far_mask = (pos.view(seq_len, 1) >= (pos.view(1, seq_len) + far_query_offset)).to(torch.float32)
                    far_denom = torch.clamp(far_mask.sum(dim=0), min=1.0)
                    far_sal = (p_grp_max * far_mask.view(1, 1, seq_len, seq_len)).sum(dim=2) / far_denom.view(1, 1, -1)

                    n_blk = max(0, (seq_len - sink_tokens - recent_window_tokens) // block_size)
                    if n_blk >= 2:
                        u0, u1 = sink_tokens, sink_tokens + n_blk * block_size
                        v_blk = vp_d[:, :, u0:u1, :].view(vp_d.shape[0], h_kv, n_blk, block_size, -1)
                        v_bar = v_blk.mean(dim=3, keepdim=True)
                        v_res_norm = torch.linalg.norm(v_blk - v_bar, dim=-1)
                        w_star = far_sal[:, :, u0:u1].view(vp_d.shape[0], h_kv, n_blk, block_size) * v_res_norm
                        w_target_probs = F.softmax(torch.log(torch.clamp(w_star, min=1e-7)), dim=-1)

                        # Ground-truth block attention distribution for far tail queries [u1 .. seq_len)
                        q_far_start = u1
                        blk_mass = probs[:, :, q_far_start:, u0:u1].view(
                            probs.shape[0], ad.num_q_heads, seq_len - q_far_start, n_blk, block_size
                        ).sum(dim=-1).mean(dim=1)  # (B, T_far, n_blk)
                        blk_target_dist = blk_mass / torch.clamp(blk_mass.sum(dim=-1, keepdim=True), min=1e-7)
                    else:
                        w_target_probs = None
                        blk_target_dist = None
                targets.append((lid, qp_d, kp_d, vp_d, pos, o_exact, w_target_probs, blk_target_dist, n_blk))

        initial_mse = float("inf")
        best_score = float("inf")
        best_mse = float("inf")
        best_step = 0
        best_state: dict[str, torch.Tensor] | None = None
        last_mse = float("inf")

        for step in range(cfg.total_steps):
            for g in optimizer.param_groups:
                g["lr"] = wsd_learning_rate(step, cfg, is_output_head=bool(g["is_output_head"]))
            optimizer.zero_grad()
            total_loss = torch.tensor(0.0, device=train_device, dtype=torch.float32)
            mse_accum = 0.0
            count = 0

            for lid, qp, kp, vp, pos, o_exact, w_target_probs, blk_target_dist, n_blk in targets:
                rcfg_step = RetrofitConfig(
                    tier2_block_size=block_size,
                    tier2_dual_slot=True,
                    sink_tokens=sink_tokens,
                    recent_window_tokens=recent_window_tokens,
                )
                cache = TorchRaggedKVCache(self.profile, self.adapters, retrofit_config=rcfg_step)
                st = cache.layer_states[lid]
                st.block_size = block_size
                st.append_kv(kp, vp, pos)
                o_photon, _ = ragged_attention_forward(qp, pos, st, causal=True)
                eval_start = min(qp.shape[2] - 1, sink_tokens + block_size)
                mse_loss = F.mse_loss(o_photon[:, :, eval_start:, :], o_exact[:, :, eval_start:, :])
                loss = mse_loss

                ad = self.adapters.get_layer(lid)
                if w_target_probs is not None and n_blk >= 2 and salience_kl_weight > 0.0:
                    u0, u1 = sink_tokens, sink_tokens + n_blk * block_size
                    k_blk = kp[:, :, u0:u1, :].view(kp.shape[0], ad.num_kv_heads, n_blk, block_size, -1)
                    v_blk = vp[:, :, u0:u1, :].view(vp.shape[0], ad.num_kv_heads, n_blk, block_size, -1)
                    k_c = k_blk - ad.mu_k.view(1, ad.num_kv_heads, 1, 1, -1)
                    v_c = v_blk - ad.mu_v.view(1, ad.num_kv_heads, 1, 1, -1)
                    pred_log_p = F.log_softmax(ad.compute_salience_logits(k_c, v_c), dim=-1)
                    kl_loss = F.kl_div(
                        pred_log_p.reshape(-1, block_size),
                        w_target_probs.reshape(-1, block_size),
                        reduction="batchmean",
                    )
                    loss = loss + float(salience_kl_weight) * kl_loss

                # Retrieval-Aware Block Ranking Distillation (trains compressed dual-slot keys for Semantic MaxSim!)
                if blk_target_dist is not None and n_blk >= 2 and retrieval_loss_weight > 0.0:
                    u0, u1 = sink_tokens, sink_tokens + n_blk * block_size
                    q_far = qp[:, :, u1:, :]
                    q_far_pos = pos[u1:].to(torch.float32)
                    q_far_rot = apply_rope_partial_torch(q_far, q_far_pos, ad.spec, omega=ad.omega)
                    # Differentiable compressed block keys from closed blocks [0..n_blk)
                    from photon_r.torch_core.rope_ops import apply_dc_filter_torch

                    k_eff_list = []
                    for bid in range(n_blk):
                        rec = st.compressed_t2[bid]
                        p_b = torch.tensor([rec.p_bar], device=train_device, dtype=torch.float32)
                        mu1 = apply_dc_filter_torch(ad.mu_k.unsqueeze(0), rec.psi1_cos, rec.psi1_sin, ad.spec)
                        ke1 = apply_rope_partial_torch(rec.k1_rel + mu1, p_b, ad.spec, omega=ad.omega)
                        if rec.k2_rel is not None and rec.psi2_cos is not None and rec.psi2_sin is not None:
                            mu2 = apply_dc_filter_torch(ad.mu_k.unsqueeze(0), rec.psi2_cos, rec.psi2_sin, ad.spec)
                            ke2 = apply_rope_partial_torch(rec.k2_rel + mu2, p_b, ad.spec, omega=ad.omega)
                            k_eff_list.append(torch.stack([ke1, ke2], dim=2))  # (B, H_kv, 2, D)
                        else:
                            k_eff_list.append(ke1.unsqueeze(2))
                    k_comp = torch.stack(k_eff_list, dim=2)  # (B, H_kv, n_blk, S_slot, D)
                    bsz_r, h_kv_r, nb_r, s_slot, d_r = k_comp.shape
                    group_r = max(1, ad.num_q_heads // h_kv_r)
                    k_flat = k_comp.reshape(bsz_r, h_kv_r, nb_r * s_slot, d_r)
                    k_exp = k_flat.repeat_interleave(group_r, dim=1) if group_r > 1 else k_flat
                    sim = torch.matmul(q_far_rot, k_exp.transpose(-1, -2)) / math.sqrt(float(d_r))
                    # Max over slots per block, mean over query heads -> (B, T_far, n_blk)
                    blk_logits = sim.view(bsz_r, ad.num_q_heads, -1, nb_r, s_slot).amax(dim=-1).mean(dim=1)
                    ret_loss = F.kl_div(
                        F.log_softmax(blk_logits, dim=-1).reshape(-1, nb_r),
                        blk_target_dist.reshape(-1, nb_r),
                        reduction="batchmean",
                    )
                    loss = loss + float(retrieval_loss_weight) * ret_loss

                total_loss = total_loss + loss
                mse_accum += float(mse_loss.item())
                count += 1

            mean_loss = total_loss / float(max(1, count))
            mean_mse = mse_accum / float(max(1, count))
            if step == 0:
                initial_mse = mean_mse
            last_mse = mean_mse
            if float(mean_loss.item()) < best_score:
                best_score = float(mean_loss.item())
                best_mse = mean_mse
                best_step = step
                best_state = {k: v.detach().clone() for k, v in self.adapters.state_dict().items()}

            mean_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.adapters.parameters(), max_norm=1.0)
            optimizer.step()

        if best_state is not None:
            self.adapters.load_state_dict(best_state)
        with torch.no_grad():
            for lid in self.profile.kv_source_layers:
                ad = self.adapters.get_layer(lid)
                ad.delta_tier_123.copy_(-F.softplus(ad.delta_tier_123))
                ad.constrain_non_positive_tier_bias = False

        saved_str: str | None = None
        if save_path is not None:
            saved_str = str(self.adapters.save_safetensors(save_path))

        return CalibrationReport(
            layers_calibrated=len(captured),
            initial_attn_mse=initial_mse,
            final_attn_mse=min(best_mse, last_mse),
            best_step=best_step,
            adapter_params=self.adapters.num_parameters(),
            saved_path=saved_str,
        )

    def calibrate_v07_stage2_distill(
        self,
        calibration_batches: Sequence[torch.Tensor],
        *,
        wsd_config: WSDConfig | None = None,
        block_size: int = 32,
        sink_tokens: int = 4,
        recent_window_tokens: int = 32,
        kl_weight: float = 1.0,
        ce_weight: float = 0.25,
        temperature: float = 1.0,
        top_k_kl: int | None = None,
        ema_decay: float = 0.99,
        plateau_patience: int = 0,
        plateau_min_delta: float = 1e-3,
        checkpoint_dir: str | Path | None = None,
        save_every: int = 0,
        resume_from: str | Path | None = None,
        force_fresh: bool = False,
        run_stage1_sweep: bool = True,
        reset_tier_bias: bool = True,
        save_path: str | Path | None = None,
    ) -> Stage2DistillReport:
        """Lux v0.7 End-to-End Stage-2 Logit-KL + CE Distillation with EMA, Plateau WSD Cooldown,
        Resumable Checkpoints, and Live ExStrata `epsilon_A` Parity Gate.

        Addresses the Stage-2 KL plateau & jitter problem:
          1. Base weights stay 100% frozen; teacher logits are precomputed once (0 extra teacher VRAM in loop).
          2. Supports Top-K sparse logit KL (denoise tail vocab) + CE + non-positive tier bias (`delta <= 0`).
          3. EMA weight averaging smooths batch-to-batch KL variance cleanly.
          4. Plateau-triggered WSD cooldown enters the 10% decay phase early when rolling EMA KL stalls.
          5. Explicit resumable checkpoints (`resume_from` vs `force_fresh=True`) prevent silent stale reuse.
        """
        if not calibration_batches:
            raise ValueError("calibration_batches must be non-empty")

        train_device = calibration_batches[0].device
        self.adapters.to(device=train_device, dtype=torch.float32)

        # Stage-1 centroid initialization when requested and not resuming from an existing checkpoint
        if run_stage1_sweep and (resume_from is None or force_fresh):
            self.sweep_pre_rope_samples(calibration_batches)

        # Precompute exact Full-KV teacher logits once with base model untouched.
        # Keep teacher logits off-GPU in compact dtype (or BF16 on CPU when CUDA) so 248K-vocab models
        # consume 0 extra GPU VRAM during the Stage-2 optimization loop!
        teacher_logits_cpu: list[torch.Tensor] = []
        t_store_dtype = torch.bfloat16 if train_device.type == "cuda" else torch.float32
        with torch.no_grad():
            for batch in calibration_batches:
                seq_len = int(batch.shape[1])
                pos = torch.arange(seq_len, device=train_device, dtype=torch.long).unsqueeze(0)
                try:
                    t_out = self.model(batch, position_ids=pos, use_cache=False)
                except TypeError:
                    t_out = self.model(batch, position_ids=pos)
                teacher_logits_cpu.append(t_out.logits.detach().to(device="cpu", dtype=t_store_dtype))

        for lid in self.profile.kv_source_layers:
            ad = self.adapters.get_layer(lid)
            ad.constrain_non_positive_tier_bias = True
            if reset_tier_bias and (resume_from is None or force_fresh):
                with torch.no_grad():
                    ad.delta_tier_123.fill_(-4.0)
            elif not reset_tier_bias:
                # Invert -softplus(raw) = current_delta (for warm-start from calibrated v0.4/v0.7 safetensors)
                with torch.no_grad():
                    pos_mag = torch.clamp(-ad.delta_tier_123.detach(), min=1e-4)
                    raw_init = torch.log(torch.expm1(pos_mag).clamp(min=1e-6))
                    ad.delta_tier_123.copy_(raw_init)

        cfg = wsd_config if wsd_config is not None else WSDConfig(total_steps=20, peak_lr=2e-3, min_lr=1e-4)
        param_groups = self.adapters.parameter_groups_for_wsd(
            peak_lr=cfg.peak_lr, output_scale=cfg.output_head_lr_scale
        )
        optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)

        start_step = 0
        tokens_seen = 0
        ema_state: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in self.adapters.state_dict().items()
        }

        if resume_from is not None and not force_fresh:
            ckpt = torch.load(str(resume_from), map_location=train_device, weights_only=False)
            self.adapters.load_state_dict(ckpt["adapters"], strict=False)
            if "ema" in ckpt:
                ema_state = {k: v.to(device=train_device) for k, v in ckpt["ema"].items()}
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt.get("step", 0))
            tokens_seen = int(ckpt.get("tokens_seen", 0))

        rcfg = RetrofitConfig(
            bypass_below_tokens=0,
            tier2_block_size=block_size,
            tier2_dual_slot=True,
            sink_tokens=sink_tokens,
            recent_window_tokens=recent_window_tokens,
            enable_t2mlr_bridge=False,
        )
        handle = attach_photon_r(
            self.model,
            profile=self.profile,
            adapters=self.adapters,
            retrofit_config=rcfg,
            freeze_base=True,
        )
        for p in handle.proxies.values():
            p.force_photon = True

        initial_kl = float("inf")
        final_kl = float("inf")
        final_ce = float("inf")
        best_ema_kl = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        rolling_kl: float | None = None
        best_rolling_kl = float("inf")
        stall_steps = 0
        early_cooldown_step: int | None = None
        cooldown_steps = max(1, int(round(cfg.total_steps * cfg.cooldown_fraction)))
        saved_ckpts: list[str] = []
        eff_total_steps = cfg.total_steps

        def _make_hf_cache() -> dict[str, Any]:
            """Create a fresh HF DynamicCache for hybrid linear+full attention models when supported."""
            cfg_obj = getattr(self.model, "config", None)
            if cfg_obj is None:
                return {}
            try:
                from transformers import DynamicCache

                text_cfg = getattr(cfg_obj, "text_config", cfg_obj)
                hf_c = DynamicCache(config=text_cfg)
                # Prefer `cache` on transformers >=5.x hybrid models (avoids `past_key_values` deprecation warning)
                if _supports_kwarg(self.model.forward, "cache"):
                    return {"cache": hf_c, "use_cache": True}
                if _supports_kwarg(self.model.forward, "past_key_values"):
                    return {"past_key_values": hf_c, "use_cache": True}
            except Exception:
                return {}
            return {}

        class _ReadOnlyCacheView:
            """Read-only wrapper over an HF DynamicCache for Chunk-2 autograd forward.

            Returns cloned post-Chunk-1 linear-attention states on reads and turns post-forward
            `update_*` calls into no-ops so HuggingFace's in-place `copy_` never invalidates
            saved autograd tensors (e.g. Qwen3.5 GatedDeltaNet `[B, H_v, D_k, D_v]`).
            """

            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def __getattr__(self, name: str) -> Any:
                return getattr(self._inner, name)

            def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> Any:
                t = self._inner.get_recurrent_state(layer_idx, state_idx=state_idx)
                return t.detach().clone() if isinstance(t, torch.Tensor) else t

            def get_conv_state(self, layer_idx: int, state_idx: int = 0) -> Any:
                t = self._inner.get_conv_state(layer_idx, state_idx=state_idx)
                return t.detach().clone() if isinstance(t, torch.Tensor) else t

            def update_recurrent_state(self, state: Any, layer_idx: int, state_idx: int = 0, *_a: Any, **_kw: Any) -> Any:
                return state

            def update_conv_state(self, state: Any, layer_idx: int, state_idx: int = 0, *_a: Any, **_kw: Any) -> Any:
                return state

            def update(self, key_states: Any, value_states: Any, layer_idx: int, *_a: Any, **_kw: Any) -> tuple[Any, Any]:
                return key_states, value_states

        def _forward_two_chunk_compressed(batch: torch.Tensor) -> tuple[torch.Tensor, int]:
            """Run 2-chunk forward: Chunk 1 compresses prefix blocks into Tier-2 (differentiable!),
            Chunk 2 attends causally over those compressed Tier-2 blocks to produce query logits."""
            seq_len = int(batch.shape[1])
            # Guarantee at least 1 compressed block demoted before Chunk 2 starts!
            min_prefix = sink_tokens + block_size + max(block_size, recent_window_tokens)
            split_pos = min(max(sink_tokens + block_size, seq_len // 2), max(1, seq_len - 2))
            if min_prefix < seq_len - 2:
                split_pos = max(split_pos, min_prefix)
            hf_kw = _make_hf_cache()
            pos1 = torch.arange(0, split_pos, device=train_device, dtype=torch.long).unsqueeze(0)
            pos2 = torch.arange(split_pos, seq_len, device=train_device, dtype=torch.long).unsqueeze(0)
            # Chunk 1: prefill prefix (skip lm_head via PR #12 compact forward, finalize_demotions demotes early blocks!)
            _forward_compact_outputs(
                self.model,
                batch[:, :split_pos],
                pos1,
                need_logits=False,
                need_hidden_states=False,
                extra_kwargs=hf_kw if hf_kw else None,
            )
            # Chunk 2: attend over differentiable Tier-2 compressed KV slots using read-only cache view!
            if hf_kw:
                ro_kw = dict(hf_kw)
                for ck in ("cache", "past_key_values"):
                    if ck in ro_kw and ro_kw[ck] is not None:
                        ro_kw[ck] = _ReadOnlyCacheView(ro_kw[ck])
                s_out2 = self.model(batch[:, split_pos:], position_ids=pos2, **ro_kw)
            else:
                s_out2 = self.model(batch[:, split_pos:], position_ids=pos2)
            return s_out2.logits, split_pos

        try:
            step = start_step
            while step < eff_total_steps:
                # Plateau-aware WSD learning rate: smoothly enters cooldown once early_cooldown_step triggers
                if early_cooldown_step is not None:
                    prog = float(step - early_cooldown_step) / float(max(1, cooldown_steps))
                    prog = min(1.0, max(0.0, prog))
                    base_lr = cfg.peak_lr + (cfg.min_lr - cfg.peak_lr) * prog
                    for g in optimizer.param_groups:
                        g["lr"] = base_lr * (cfg.output_head_lr_scale if bool(g["is_output_head"]) else 1.0)
                else:
                    for g in optimizer.param_groups:
                        g["lr"] = wsd_learning_rate(step, cfg, is_output_head=bool(g["is_output_head"]))

                b_idx = step % len(calibration_batches)
                batch = calibration_batches[b_idx]

                optimizer.zero_grad()
                cache = TorchRaggedKVCache(self.profile, self.adapters, retrofit_config=rcfg)
                handle.bind_cache(cache)
                handle.reset_loop_cursors()

                s_logits2, split_pos = _forward_two_chunk_compressed(batch)
                s_sl = s_logits2[:, :-1, :].to(dtype=torch.float32)
                t_sl = teacher_logits_cpu[b_idx][:, split_pos:-1, :].to(device=train_device, dtype=torch.float32)
                y_sl = batch[:, split_pos + 1 :]

                inv_t = 1.0 / float(max(1e-4, temperature))
                if top_k_kl is not None and 0 < int(top_k_kl) < s_sl.shape[-1]:
                    k_top = int(top_k_kl)
                    t_top_v, t_top_i = torch.topk(t_sl * inv_t, k=k_top, dim=-1)
                    s_top_v = torch.gather(s_sl * inv_t, dim=-1, index=t_top_i)
                    kl_loss = F.kl_div(
                        F.log_softmax(s_top_v, dim=-1).reshape(-1, k_top),
                        F.softmax(t_top_v, dim=-1).reshape(-1, k_top),
                        reduction="batchmean",
                    ) * (float(temperature) ** 2)
                else:
                    kl_loss = F.kl_div(
                        F.log_softmax(s_sl * inv_t, dim=-1).reshape(-1, s_sl.shape[-1]),
                        F.softmax(t_sl * inv_t, dim=-1).reshape(-1, t_sl.shape[-1]),
                        reduction="batchmean",
                    ) * (float(temperature) ** 2)

                ce_loss = F.cross_entropy(s_sl.reshape(-1, s_sl.shape[-1]), y_sl.reshape(-1))
                loss = float(kl_weight) * kl_loss + float(ce_weight) * ce_loss

                kl_val = float(kl_loss.item())
                ce_val = float(ce_loss.item())
                if step == start_step:
                    initial_kl = kl_val
                final_kl = kl_val
                final_ce = ce_val
                tokens_seen += int(batch.numel())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.adapters.parameters(), max_norm=1.0)
                optimizer.step()

                # Update EMA weights
                with torch.no_grad():
                    for k, v in self.adapters.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                        else:
                            ema_state[k].copy_(v.detach())

                rolling_kl = kl_val if rolling_kl is None else (0.85 * rolling_kl + 0.15 * kl_val)
                if rolling_kl < best_rolling_kl - float(plateau_min_delta):
                    best_rolling_kl = rolling_kl
                    stall_steps = 0
                else:
                    stall_steps += 1

                if kl_val < best_ema_kl:
                    best_ema_kl = kl_val
                    best_state = {k: v.detach().clone() for k, v in ema_state.items()}

                # Trigger early WSD cooldown if plateau detected during stable phase
                warmup_end = max(1, int(round(cfg.total_steps * cfg.warmup_fraction)))
                if (
                    plateau_patience > 0
                    and early_cooldown_step is None
                    and step >= warmup_end
                    and stall_steps >= int(plateau_patience)
                    and (step + cooldown_steps) < eff_total_steps
                ):
                    early_cooldown_step = step + 1
                    eff_total_steps = early_cooldown_step + cooldown_steps

                step += 1
                if checkpoint_dir is not None and save_every > 0 and (step % save_every == 0):
                    cdir = Path(checkpoint_dir)
                    cdir.mkdir(parents=True, exist_ok=True)
                    ck_p = cdir / f"stage2_step_{step:05d}.pt"
                    torch.save(
                        {
                            "step": step,
                            "tokens_seen": tokens_seen,
                            "adapters": self.adapters.state_dict(),
                            "ema": ema_state,
                            "optimizer": optimizer.state_dict(),
                        },
                        str(ck_p),
                    )
                    saved_ckpts.append(str(ck_p))

            # Load best EMA weights and run Live ExStrata ε_A Parity Gate on batch 0
            if best_state is not None:
                self.adapters.load_state_dict(best_state)
            with torch.no_grad():
                for lid in self.profile.kv_source_layers:
                    ad = self.adapters.get_layer(lid)
                    ad.delta_tier_123.copy_(-F.softplus(ad.delta_tier_123))
                    ad.constrain_non_positive_tier_bias = False

                b0 = calibration_batches[0]
                eval_cache = TorchRaggedKVCache(self.profile, self.adapters, retrofit_config=rcfg)
                handle.bind_cache(eval_cache)
                handle.reset_loop_cursors()
                ev_logits2, ev_split = _forward_two_chunk_compressed(b0)
                t0 = teacher_logits_cpu[0][:, ev_split:, :].to(device=train_device, dtype=torch.float32)
                gate = evaluate_exstrata_gate(t0, ev_logits2.to(dtype=torch.float32))
        finally:
            handle.bind_cache(None)
            detach_photon_r(handle)

        saved_str: str | None = None
        if save_path is not None:
            saved_str = str(self.adapters.save_safetensors(save_path))

        return Stage2DistillReport(
            steps_run=step - start_step,
            tokens_seen=tokens_seen,
            initial_kl=initial_kl,
            final_kl=final_kl,
            best_ema_kl=best_ema_kl,
            final_ce=final_ce,
            early_cooldown_step=early_cooldown_step,
            checkpoint_paths=tuple(saved_ckpts),
            exstrata_gate=gate,
            saved_path=saved_str,
        )

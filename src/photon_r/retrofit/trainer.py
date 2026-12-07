"""PyTorch Stage-1 (Attention Output Reconstruction) & Stage-2 (WSD + 0.2x LR) Calibrator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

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
                self.model(batch, position_ids=pos)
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
                    k_c = k_blk - ad.mu_k.view(1, ad.num_kv_heads, 1, 1, -1)
                    norm_s = torch.linalg.norm(k_c, dim=-1)
                    learn_s = ad.salience_out(F.silu(ad.salience_proj(k_c))).squeeze(-1)
                    tau_h = torch.exp(torch.clamp(ad.log_tau, -2.0, 2.0)).view(1, ad.num_kv_heads, 1, 1)
                    pred_log_p = F.log_softmax((norm_s + learn_s) / tau_h, dim=-1)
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
                    k_c = k_blk - ad.mu_k.view(1, ad.num_kv_heads, 1, 1, -1)
                    norm_s = torch.linalg.norm(k_c, dim=-1)
                    learn_s = ad.salience_out(F.silu(ad.salience_proj(k_c))).squeeze(-1)
                    tau_h = torch.exp(torch.clamp(ad.log_tau, -2.0, 2.0)).view(1, ad.num_kv_heads, 1, 1)
                    pred_log_p = F.log_softmax((norm_s + learn_s) / tau_h, dim=-1)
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

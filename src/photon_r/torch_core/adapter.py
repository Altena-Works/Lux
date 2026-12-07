"""FP32 External PHOTON-R Adapter Modules with Relaxed Recursive LoRA & Safetensors I/O.

Design properties:
- Base Transformer weights stay 100% frozen.
- Key compression is STRUCTURALLY constrained inside the exact Post-RoPE convex hull using
  Min-Entropy complementary Dual-Slot simplex weights -> Zero Breaker Spikes (0.00%).
- Value compression uses an expressive shared-backbone + per-layer Relaxed LoRA residual MLP
  (initialized near-zero so compression starts as exact convex Value averaging).
- Per-Query-Head tier bias delta_{l, h_q}(tier) has Tier 0 strictly pinned to 0.0.
- Full FP32 serialization to `.safetensors` (typical size 0.15%-0.4% of base model).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

from photon_r.core.rope_dc import RoPESpec
from photon_r.retrofit.config import ModelProfile
from photon_r.torch_core.rope_ops import (
    compress_relative_phase_key_torch,
    dc_filter_matrix_torch,
    yarn_frequencies_torch,
)


@dataclass
class CompressedTorchBlock:
    """PyTorch compressed block record stored on GPU/CPU inside TorchRaggedKVCache."""

    block_id: int
    start_pos: int
    block_size: int
    p_bar: float
    dual_slot: bool
    # Shapes: (B, n_kv_heads, head_dim) and (B, n_kv_heads, num_pairs), masses: (B, n_kv_heads)
    k1_rel: torch.Tensor
    v1: torch.Tensor
    psi1_cos: torch.Tensor
    psi1_sin: torch.Tensor
    m1: torch.Tensor
    k2_rel: torch.Tensor | None = None
    v2: torch.Tensor | None = None
    psi2_cos: torch.Tensor | None = None
    psi2_sin: torch.Tensor | None = None
    m2: torch.Tensor | None = None


def min_entropy_dual_slot_torch(
    salience_logits: torch.Tensor,
    tau: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable Min-Entropy complementary Dual-Slot split (exact mass conservation).

    Args:
        salience_logits: (..., C_b) float32 logits with C_b >= 2.

    Returns:
        (p1, p2, alpha, m1, m2)
    """
    c_b = salience_logits.shape[-1]
    if c_b < 2:
        raise ValueError(f"Dual-Slot requires C_b >= 2, got {c_b}")
    pi = F.softmax(salience_logits.to(torch.float32) / float(tau), dim=-1)
    pi_max = torch.max(pi, dim=-1).values
    m2 = torch.clamp(1.0 / torch.clamp(pi_max, min=1e-7), min=1.0, max=float(c_b - 1))
    alpha = torch.clamp(m2.unsqueeze(-1) * pi, min=0.0, max=1.0)
    m2_exact = torch.sum(alpha, dim=-1)
    m1_exact = torch.sum(1.0 - alpha, dim=-1)
    p1 = (1.0 - alpha) / torch.clamp(m1_exact.unsqueeze(-1), min=1e-7)
    p2 = pi
    return p1, p2, alpha, m1_exact, m2_exact


class RelaxedLoRALinear(nn.Module):
    """Shared base linear weight + per-layer low-rank delta (arxiv-2410.20672)."""

    def __init__(self, shared_linear: nn.Linear, rank: int = 8) -> None:
        super().__init__()
        self.shared_linear = shared_linear
        in_f = shared_linear.in_features
        out_f = shared_linear.out_features
        self.rank = int(rank)
        self.lora_a = nn.Parameter(torch.randn(rank, in_f, dtype=torch.float32) * (1.0 / (in_f**0.5)))
        # Zero-init B so adapter starts identical to the shared backbone
        self.lora_b = nn.Parameter(torch.zeros(out_f, rank, dtype=torch.float32))
        self.scale = 1.0 / float(max(1, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.shared_linear(x)
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale
        return base + delta


class PhotonLayerAdapter(nn.Module):
    """Per-global-layer FP32 PHOTON-R adapter (DC centroids, Key convex scorer, Value residual MLP)."""

    def __init__(
        self,
        *,
        layer_id: int,
        num_q_heads: int,
        num_kv_heads: int,
        spec: RoPESpec,
        shared_salience_in: nn.Linear,
        shared_value_in: nn.Linear,
        shared_value_out: nn.Linear,
        lora_rank: int = 8,
    ) -> None:
        super().__init__()
        self.layer_id = int(layer_id)
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.spec = spec

        # Static per-KV-head DC mean-cone centroids (calibrated in Stage 1)
        self.register_buffer("mu_k", torch.zeros(num_kv_heads, spec.head_dim, dtype=torch.float32))
        self.register_buffer("mu_v", torch.zeros(num_kv_heads, spec.head_dim, dtype=torch.float32))
        self.register_buffer("omega", yarn_frequencies_torch(spec, dtype=torch.float32))

        # Salience gate predicting per-token importance inside block b (Relaxed LoRA on shared MLP)
        self.salience_proj = RelaxedLoRALinear(shared_salience_in, rank=lora_rank)
        self.salience_out = nn.Linear(shared_salience_in.out_features, 1, dtype=torch.float32)
        nn.init.zeros_(self.salience_out.weight)
        nn.init.zeros_(self.salience_out.bias)
        self.log_tau = nn.Parameter(torch.zeros(num_kv_heads, dtype=torch.float32))
        # Lux v0.7 KV-Aware Salience Gates (zero-initialized -> 100% backward-compatible with v0.4 adapters!)
        # Lets Dual-Slot salience distinguish high Value-residual & block-contrastive tokens while keeping
        # compressed Keys strictly inside the Post-RoPE convex hull (Zero-Breaker 0.0000% preserved!).
        self.val_res_sal_weight = nn.Parameter(torch.zeros(num_kv_heads, dtype=torch.float32))
        self.key_contrast_sal_weight = nn.Parameter(torch.zeros(num_kv_heads, dtype=torch.float32))

        # Expressive non-linear Value compressor (residual over convex weighted mean)
        self.val_in = RelaxedLoRALinear(shared_value_in, rank=lora_rank)
        self.val_out = RelaxedLoRALinear(shared_value_out, rank=lora_rank)
        # Residual gate initialized to 0 so untrained adapter == exact convex Value average
        self.val_res_scale = nn.Parameter(torch.zeros(num_kv_heads, 1, dtype=torch.float32))

        # Per-Query-Head tier bias delta_{l, h_q}(tier) for tiers {1, 2, 3} (tier 0 is strictly 0.0!)
        self.delta_tier_123 = nn.Parameter(torch.zeros(num_q_heads, 3, dtype=torch.float32))
        self.constrain_non_positive_tier_bias: bool = False

    def get_full_tier_bias(self) -> torch.Tensor:
        """Return (num_q_heads, 4) tier bias with Tier 0 strictly pinned to 0.0."""
        zeros = torch.zeros(self.num_q_heads, 1, device=self.delta_tier_123.device, dtype=torch.float32)
        d123 = -F.softplus(self.delta_tier_123) if self.constrain_non_positive_tier_bias else self.delta_tier_123
        return torch.cat([zeros, d123], dim=-1)

    @torch.no_grad()
    def set_centroids(self, mu_k: torch.Tensor, mu_v: torch.Tensor) -> None:
        self.mu_k.copy_(mu_k.to(device=self.mu_k.device, dtype=torch.float32))
        self.mu_v.copy_(mu_v.to(device=self.mu_v.device, dtype=torch.float32))

    def output_head_parameters(self) -> list[nn.Parameter]:
        """Parameters subject to 0.2x LR scaling to prevent Linger & Lose dwell instability."""
        return [
            self.salience_out.weight,
            self.salience_out.bias,
            self.val_res_sal_weight,
            self.key_contrast_sal_weight,
            self.val_out.lora_b,
            self.val_res_scale,
            self.delta_tier_123,
        ]

    def compute_salience_logits(
        self,
        k_centered: torch.Tensor,
        v_centered: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute KV-aware per-token salience logits over block dim `-2` (`(..., H_kv, ..., C_b, D)`).

        When `val_res_sal_weight == 0` and `key_contrast_sal_weight == 0` (e.g., v0.4 safetensors),
        reduces bit-identically to `(||k_centered||_2 + learned_sal(k_centered)) / tau_per_head`.
        """
        norm_sal = torch.linalg.norm(k_centered, dim=-1)
        learned_sal = self.salience_out(F.silu(self.salience_proj(k_centered))).squeeze(-1)
        raw = norm_sal + learned_sal

        # Broadcast shape matching H_kv (dim 1) across both 4D (B, H_kv, C_b, D) and 5D (B, H_kv, n_blk, C_b, D)
        extra_ones = (1,) * (k_centered.ndim - 3)
        h_shape = (1, self.num_kv_heads, *extra_ones)

        if bool(torch.any(self.key_contrast_sal_weight != 0.0)) or self.key_contrast_sal_weight.requires_grad:
            k_blk_mean = k_centered.mean(dim=-2, keepdim=True)
            k_contrast = torch.linalg.norm(k_centered - k_blk_mean, dim=-1)
            k_contrast_norm = k_contrast / torch.clamp(k_contrast.mean(dim=-1, keepdim=True), min=1e-6)
            raw = raw + self.key_contrast_sal_weight.view(*h_shape) * k_contrast_norm

        if v_centered is not None and (
            bool(torch.any(self.val_res_sal_weight != 0.0)) or self.val_res_sal_weight.requires_grad
        ):
            v_blk_mean = v_centered.mean(dim=-2, keepdim=True)
            v_res = torch.linalg.norm(v_centered - v_blk_mean, dim=-1)
            v_res_norm = v_res / torch.clamp(v_res.mean(dim=-1, keepdim=True), min=1e-6)
            raw = raw + self.val_res_sal_weight.view(*h_shape) * v_res_norm

        tau_per_head = torch.exp(torch.clamp(self.log_tau, -2.0, 2.0)).view(*h_shape)
        return raw / tau_per_head

    def compress_block(
        self,
        keys_pre: torch.Tensor,
        values: torch.Tensor,
        positions: torch.Tensor,
        *,
        block_id: int,
        dual_slot: bool = True,
    ) -> CompressedTorchBlock:
        """Compress a block of shape (B, H_kv, C_b, D) into Post-RoPE convex Dual-Slot record."""
        k32 = keys_pre.to(torch.float32)
        v32 = values.to(torch.float32)
        b_sz, h_kv, c_b, d = k32.shape
        pos_f = positions.to(device=k32.device, dtype=torch.float32)
        start_pos = int(pos_f[0].item())

        mu_k = self.mu_k.view(1, h_kv, 1, d)
        mu_v = self.mu_v.view(1, h_kv, 1, d)
        k_centered = k32 - mu_k
        v_centered = v32 - mu_v

        if not dual_slot:
            w_u = torch.full((b_sz, h_kv, c_b), 1.0 / float(c_b), device=k32.device, dtype=torch.float32)
            k1_rel, p_bar = compress_relative_phase_key_torch(
                k32, pos_f, w_u, self.mu_k.view(1, h_kv, d), self.spec, omega=self.omega
            )
            psi1_c, psi1_s = dc_filter_matrix_torch(pos_f, w_u, p_bar, self.spec, omega=self.omega)
            v1_base = torch.sum(w_u.unsqueeze(-1) * v_centered, dim=-2)
            v1 = v1_base + self.val_res_scale.view(1, h_kv, d if False else 1) * self.val_out(
                F.silu(self.val_in(v1_base))
            ) + self.mu_v.view(1, h_kv, d)
            return CompressedTorchBlock(
                block_id=block_id,
                start_pos=start_pos,
                block_size=c_b,
                p_bar=float(p_bar.item()) if p_bar.ndim == 0 else float(p_bar.reshape(-1)[0].item()),
                dual_slot=False,
                k1_rel=k1_rel,
                v1=v1,
                psi1_cos=psi1_c,
                psi1_sin=psi1_s,
                m1=torch.full((b_sz, h_kv), float(c_b), device=k32.device, dtype=torch.float32),
            )

        # Salience score: KV-aware (||k_centered||_2 + learned gate + block Value-residual / Key-contrast)
        sal_logits = self.compute_salience_logits(k_centered, v_centered)

        p1, p2, _, m1, m2 = min_entropy_dual_slot_torch(sal_logits, tau=1.0)
        mu_k_flat = self.mu_k.view(1, h_kv, d)
        mu_v_flat = self.mu_v.view(1, h_kv, d)

        # Key side: STRICT Post-RoPE convex hull (Zero Breaker Spike!)
        k1_rel, p_bar = compress_relative_phase_key_torch(
            k32, pos_f, p1, mu_k_flat, self.spec, omega=self.omega
        )
        k2_rel, _ = compress_relative_phase_key_torch(
            k32, pos_f, p2, mu_k_flat, self.spec, p_bar=p_bar, omega=self.omega
        )
        psi1_c, psi1_s = dc_filter_matrix_torch(pos_f, p1, p_bar, self.spec, omega=self.omega)
        psi2_c, psi2_s = dc_filter_matrix_torch(pos_f, p2, p_bar, self.spec, omega=self.omega)

        # Value side: convex weighted average + learned non-linear residual refinement
        v1_c = torch.sum(p1.unsqueeze(-1) * v_centered, dim=-2)
        v2_c = torch.sum(p2.unsqueeze(-1) * v_centered, dim=-2)
        res_s = self.val_res_scale.view(1, h_kv, 1)
        v1 = v1_c + res_s * self.val_out(F.silu(self.val_in(v1_c))) + mu_v_flat
        v2 = v2_c + res_s * self.val_out(F.silu(self.val_in(v2_c))) + mu_v_flat

        return CompressedTorchBlock(
            block_id=block_id,
            start_pos=start_pos,
            block_size=c_b,
            p_bar=float(p_bar.item()) if p_bar.ndim == 0 else float(p_bar.reshape(-1)[0].item()),
            dual_slot=True,
            k1_rel=k1_rel,
            v1=v1,
            psi1_cos=psi1_c,
            psi1_sin=psi1_s,
            m1=m1,
            k2_rel=k2_rel,
            v2=v2,
            psi2_cos=psi2_c,
            psi2_sin=psi2_s,
            m2=m2,
        )


class PhotonAdapterBundle(nn.Module):
    """Complete external FP32 PHOTON-R adapter bundle for all global KV layers of a model."""

    def __init__(
        self,
        profile: ModelProfile,
        *,
        bottleneck_dim: int = 64,
        lora_rank: int = 8,
    ) -> None:
        super().__init__()
        self.profile = profile
        self.spec = RoPESpec(
            head_dim=profile.head_dim,
            rotary_dim=profile.rotary_dim,
            rope_theta=profile.rope_theta,
            yarn_factor=profile.yarn_factor,
            yarn_original_max_pos=profile.yarn_original_max_pos,
            yarn_beta_fast=profile.yarn_beta_fast,
            yarn_beta_slow=profile.yarn_beta_slow,
        )
        # Shared Relaxed-Recursive backbone weights across all global KV layers
        self.shared_salience_in = nn.Linear(profile.head_dim, bottleneck_dim, dtype=torch.float32)
        self.shared_value_in = nn.Linear(profile.head_dim, bottleneck_dim, dtype=torch.float32)
        self.shared_value_out = nn.Linear(bottleneck_dim, profile.head_dim, dtype=torch.float32)
        nn.init.zeros_(self.shared_value_out.weight)
        nn.init.zeros_(self.shared_value_out.bias)

        self.layers = nn.ModuleDict(
            {
                str(lid): PhotonLayerAdapter(
                    layer_id=lid,
                    num_q_heads=profile.num_attention_heads,
                    num_kv_heads=profile.num_key_value_heads,
                    spec=self.spec,
                    shared_salience_in=self.shared_salience_in,
                    shared_value_in=self.shared_value_in,
                    shared_value_out=self.shared_value_out,
                    lora_rank=lora_rank,
                )
                for lid in profile.kv_source_layers
            }
        )

    def get_layer(self, layer_id: int) -> PhotonLayerAdapter:
        return self.layers[str(layer_id)]  # type: ignore[return-value]

    def parameter_groups_for_wsd(self, peak_lr: float, output_scale: float = 0.20) -> list[dict]:
        """Split parameters into body (1.0x LR) and output heads (0.2x LR, Linger & Lose fix)."""
        out_ids: set[int] = set()
        out_params: list[nn.Parameter] = []
        for lid in self.profile.kv_source_layers:
            for p in self.get_layer(lid).output_head_parameters():
                if id(p) not in out_ids:
                    out_ids.add(id(p))
                    out_params.append(p)
        # Also include shared_value_out in output-head group
        for p in self.shared_value_out.parameters():
            if id(p) not in out_ids:
                out_ids.add(id(p))
                out_params.append(p)

        body_params = [p for p in self.parameters() if id(p) not in out_ids]
        return [
            {"params": body_params, "lr": peak_lr, "is_output_head": False},
            {"params": out_params, "lr": peak_lr * output_scale, "is_output_head": True},
        ]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save_safetensors(self, path: str | Path) -> Path:
        from safetensors.torch import save_model

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        save_model(self, str(p), metadata={"model_name": self.profile.name, "format": "photon_r_v2"})
        return p

    def load_safetensors(self, path: str | Path) -> None:
        from safetensors.torch import load_model

        missing, unexpected = load_model(self, str(path), strict=False, device="cpu")
        allowed_optional = ("val_res_sal_weight", "key_contrast_sal_weight")
        bad_missing = [k for k in missing if not k.endswith(allowed_optional)]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"Incompatible PHOTON-R adapter safetensors {path}: missing={bad_missing}, unexpected={unexpected}"
            )

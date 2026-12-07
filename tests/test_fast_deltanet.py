"""CPU unit tests verifying exact mathematical equivalence of FastDeltaNetPrefillEngine."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from photon_r.torch_core.fast_deltanet import FastDeltaNetPrefillEngine


def _ref_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Minimal pure-PyTorch reference matching HuggingFace Qwen3.5 `torch_chunk_gated_delta_rule`."""
    initial_dtype = query.dtype
    b, l, hk, dk = key.shape
    hv, dv = value.shape[-2:]
    if hk != hv:
        query = query.repeat_interleave(hv // hk, dim=2)
        key = key.repeat_interleave(hv // hk, dim=2)
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g)
    ]
    if use_qk_l2norm_in_kernel:
        query = query * torch.rsqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6)
        key = key * torch.rsqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6)
    query = query * (dk**-0.5)
    pad = (chunk_size - l % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad)) for x in (beta, decay))
    n_c = (l + pad) // chunk_size
    vb = (value * beta.unsqueeze(-1)).reshape(b, hv, n_c, chunk_size, dv)
    kb = (key * beta.unsqueeze(-1)).reshape(b, hv, n_c, chunk_size, dk)
    query = query.reshape(b, hv, n_c, chunk_size, dk)
    key = key.reshape(b, hv, n_c, chunk_size, dk)
    decay = decay.reshape(b, hv, n_c, chunk_size)
    mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool).triu(1)
    cum = decay.cumsum(dim=3)
    pw = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(mask, float("-inf")).exp()
    ut = (kb @ key.transpose(-1, -2)) * pw
    intra = (query @ key.transpose(-1, -2)) * pw
    dkb = kb * cum.exp().unsqueeze(-1)
    nv = torch.linalg.solve_triangular(ut, vb, upper=False, unitriangular=True)
    kc = torch.linalg.solve_triangular(ut, dkb, upper=False, unitriangular=True)
    st = torch.zeros(b, hv, dk, dv) if initial_state is None else initial_state.float().clone()
    out = torch.zeros_like(nv)
    query = query * cum.exp().unsqueeze(-1)
    key = key * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    cd = cum[..., -1].exp()[..., None, None]
    for i in range(n_c):
        vn = nv[:, :, i] - kc[:, :, i] @ st
        out[:, :, i] = query[:, :, i] @ st + intra[:, :, i] @ vn
        st = st * cd[:, :, i] + key[:, :, i].transpose(-1, -2) @ vn
    out = out.reshape(b, hv, -1, dv)[:, :, :l].transpose(1, 2).to(initial_dtype).contiguous()
    return out, (st if output_final_state else None)


def test_fast_deltanet_prefill_exact_equivalence_cpu() -> None:
    """Verify FastDeltaNetPrefillEngine matches reference on aligned + padded + GVA inputs."""
    torch.manual_seed(42)
    eng = FastDeltaNetPrefillEngine(enable_cuda_graph=False)
    for seq_len in (128, 100):
        q = torch.randn(1, seq_len, 4, 32, dtype=torch.float32)
        k = torch.randn(1, seq_len, 4, 32, dtype=torch.float32)
        v = torch.randn(1, seq_len, 8, 32, dtype=torch.float32)
        g = -torch.rand(1, seq_len, 8, dtype=torch.float32) * 0.15
        beta = torch.sigmoid(torch.randn(1, seq_len, 8, dtype=torch.float32))
        s0 = torch.randn(1, 8, 32, 32, dtype=torch.float32) * 0.1

        out_ref, st_ref = _ref_chunk_gated_delta_rule(
            q, k, v, g, beta, chunk_size=32, initial_state=s0, output_final_state=True, use_qk_l2norm_in_kernel=True
        )
        out_fast, st_fast = eng(
            q, k, v, g, beta, chunk_size=32, initial_state=s0, output_final_state=True, use_qk_l2norm_in_kernel=True
        )
        assert st_ref is not None and st_fast is not None
        assert torch.allclose(out_fast, out_ref, atol=1e-5, rtol=1e-4)
        assert torch.allclose(st_fast, st_ref, atol=1e-5, rtol=1e-4)

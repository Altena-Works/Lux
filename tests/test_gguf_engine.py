"""CPU unit tests for Dual-Mode GGUF PHOTON-R Engine (Real-Time View + Sidecar & Updated GGUF)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from photon_r.gguf.codec import read_gguf_header, write_photon_sidecar_gguf
from photon_r.gguf.engine import OnlineDCTracker, PhotonGGUFEngine, profile_from_gguf


def _make_synthetic_base_gguf(path: Path) -> Path:
    """Create a tiny valid GGUF v3 file mimicking a Qwen3.5 hybrid Transformer."""
    meta = {
        "general.architecture": "qwen35",
        "general.name": "Synthetic-Qwen3.5-GGUF",
        "qwen35.block_count": 8,
        "qwen35.embedding_length": 128,
        "qwen35.attention.head_count": 8,
        "qwen35.attention.head_count_kv": 2,
        "qwen35.attention.key_length": 32,
        "qwen35.rope.dimension_count": 8,
        "qwen35.rope.freq_base": 10_000_000.0,
        "qwen35.context_length": 262_144,
        "qwen35.full_attention_interval": 4,
    }
    base_tensors = {
        "blk.3.attn_q.weight": np.ones((128, 128), dtype=np.float32) * 0.25,
        "blk.7.attn_k.weight": np.arange(64 * 128, dtype=np.float32).reshape(64, 128),
    }
    # Write as standard GGUF v3 (overwrite general.architecture to qwen35 via custom writer)
    out = write_photon_sidecar_gguf(path, metadata=meta, tensors_f32=base_tensors)
    # Note: write_photon_sidecar_gguf sets general.architecture from metadata override!
    hdr = read_gguf_header(out)
    assert hdr.architecture == "qwen35"
    # Remove photon_r.enabled flag by writing a clean synthetic base GGUF via codec helper
    return out


def test_gguf_realtime_view_sidecar_and_updated_gguf_roundtrip(tmp_path: Path) -> None:
    """Test Mode 1 (Real-Time View) + Mode 2 (Sidecar .photon-r.gguf & Self-Contained Updated .gguf)."""
    # Build a clean base GGUF without photon_r.enabled
    base_path = tmp_path / "base_qwen35.gguf"
    meta = {
        "general.architecture": "qwen35",
        "general.name": "Synthetic-Qwen3.5-GGUF",
        "photon_r.enabled": False,
        "qwen35.block_count": 8,
        "qwen35.embedding_length": 128,
        "qwen35.attention.head_count": 8,
        "qwen35.attention.head_count_kv": 2,
        "qwen35.attention.key_length": 32,
        "qwen35.rope.dimension_count": 8,
        "qwen35.rope.freq_base": 10_000_000.0,
        "qwen35.context_length": 262_144,
        "qwen35.full_attention_interval": 4,
    }
    base_w = np.arange(64 * 128, dtype=np.float32).reshape(64, 128)
    write_photon_sidecar_gguf(base_path, metadata=meta, tensors_f32={"blk.3.attn_k.weight": base_w})

    # Mode 1: Real-Time PHOTON View (zero writes, online DC tracker active)
    eng_rt = PhotonGGUFEngine.open_realtime_view(base_path, bottleneck_dim=16, lora_rank=4)
    assert eng_rt.plan.mode == "realtime_view"
    assert eng_rt.plan.profile.kv_source_layers == (3, 7)
    assert eng_rt.plan.profile.rotary_dim == 8
    assert eng_rt.plan.kv_reduction_ratio > 10.0

    # Verify OnlineDCTracker matches exact running mean
    tracker = eng_rt.online_trackers[3]
    k_c1 = torch.randn(1, 2, 16, 32) + 5.0
    v_c1 = torch.randn(1, 2, 16, 32) - 2.0
    k_c2 = torch.randn(1, 2, 32, 32) + 5.0
    v_c2 = torch.randn(1, 2, 32, 32) - 2.0
    tracker.observe(k_c1, v_c1)
    mk, mv = tracker.observe(k_c2, v_c2)
    # OnlineDCTracker skips first 8 BOS sink tokens (Turn 6B)
    expected_mk = torch.cat([k_c1, k_c2], dim=2)[:, :, 8:, :].mean(dim=(0, 2))
    assert tracker.total_seen == 48
    assert tracker.count == 40
    assert torch.allclose(mk, expected_mk, atol=1e-5)

    # Set non-trivial calibrated centroids before Mode 2 export
    eng_rt.adapters.get_layer(3).set_centroids(mk, mv)

    # Mode 2A: Export lightweight `.photon-r.gguf` sidecar & reload bit-exact!
    sidecar_path = tmp_path / "base_qwen35.photon-r.gguf"
    PhotonGGUFEngine.convert_and_save(base_path, eng_rt.adapters, sidecar_path, mode="sidecar")
    assert sidecar_path.exists()
    eng_sc = PhotonGGUFEngine.open_with_sidecar(base_path, sidecar_path, bottleneck_dim=16, lora_rank=4)
    assert eng_sc.plan.mode == "sidecar_updated"
    assert torch.allclose(eng_sc.adapters.get_layer(3).mu_k, mk, atol=1e-6)

    # Mode 2B: Export self-contained updated `.gguf` & verify auto-detection + base weights intact!
    updated_path = tmp_path / "base_qwen35_updated.gguf"
    PhotonGGUFEngine.convert_and_save(base_path, eng_rt.adapters, updated_path, mode="updated_gguf")
    assert updated_path.exists()
    hdr_upd = read_gguf_header(updated_path, read_tensors=True)
    assert hdr_upd.has_embedded_photon() is True
    assert any(t.name == "blk.3.attn_k.weight" for t in hdr_upd.tensors)
    assert any(t.name == "photon.layers.3.mu_k" for t in hdr_upd.tensors)

    eng_upd = PhotonGGUFEngine.open_realtime_view(updated_path, bottleneck_dim=16, lora_rank=4)
    assert eng_upd.plan.mode == "embedded_updated"
    assert torch.allclose(eng_upd.adapters.get_layer(3).mu_k, mk, atol=1e-6)


def test_gguf_deepseek41_profile_and_live_online_dc_view(tmp_path: Path) -> None:
    """Verify DeepSeek-V4.1 GGUF metadata parsing (kv_source_layers) + live OnlineDCTracker inference."""
    import json
    from photon_r.benchmarks.suite import MiniQwen35Model
    from photon_r.retrofit.config import RetrofitConfig

    ds_path = tmp_path / "synthetic_ds41.gguf"
    ds_meta = {
        "general.architecture": "deepseek41",
        "general.name": "Synthetic-DeepSeek-V4.1",
        "photon_r.enabled": False,
        "deepseek41.block_count": 40,
        "deepseek41.embedding_length": 5120,
        "deepseek41.attention.head_count": 64,
        "deepseek41.attention.head_count_kv": 1,
        "deepseek41.attention.key_length": 512,
        "deepseek41.rope.dimension_count": 64,
        "deepseek41.rope.freq_base": 10_000.0,
        "deepseek41.context_length": 1_048_576,
        "deepseek41.attention.kv_source_layers": [2, 8, 14, 20],
        "deepseek41.attention.compress_rope_freq_base": 160_000.0,
        "deepseek41.attention.indexer.top_k": 512,
        "deepseek41.attention.indexer.candidate_block_size": 8,
        "deepseek41.rope.scaling.factor": 16.0,
        "deepseek41.rope.scaling.original_context_length": 65536,
        "split.count": 7,
    }
    write_photon_sidecar_gguf(ds_path, metadata=ds_meta, tensors_f32={"blk.2.attn_kv_a.weight": np.zeros((4, 4), dtype=np.float32)})
    eng_ds = PhotonGGUFEngine.open_realtime_view(ds_path, bottleneck_dim=32, lora_rank=4)
    assert eng_ds.plan.profile.kv_source_layers == (2, 8, 14, 20)
    assert eng_ds.plan.profile.head_dim == 576
    assert eng_ds.plan.profile.rotary_dim == 64
    assert eng_ds.plan.indexer_top_k == 512
    assert eng_ds.plan.compress_rope_freq_base == 160_000.0
    assert eng_ds.plan.split_count == 7
    # 4 planes * 1 KV * 576 * 2 bytes * 131072 = 603,979,776 bytes (~0.56 GB full -> ~0.037 GB PHOTON!)
    assert eng_ds.plan.estimated_kv_bytes_128k_photon_bf16 < 50_000_000

    manifest_path = tmp_path / "ds41_manifest.json"
    eng_ds.export_runtime_manifest(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["kv_source_layers"] == [2, 8, 14, 20]
    assert manifest["sparse_indexer"]["inclusion_exclusion_enabled"] is True

    # Live end-to-end Real-Time View execution on MiniQwen35Model: OnlineDCTracker auto-populates mu_k/mu_v!
    model = MiniQwen35Model(vocab_size=128, hidden_size=64, num_layers=8, num_q_heads=4, num_kv_heads=2, head_dim=32)
    q_path = tmp_path / "mini_qwen35.gguf"
    q_meta = {
        "general.architecture": "qwen35",
        "general.name": "MiniQwen35",
        "photon_r.enabled": False,
        "qwen35.block_count": 8,
        "qwen35.embedding_length": 64,
        "qwen35.attention.head_count": 4,
        "qwen35.attention.head_count_kv": 2,
        "qwen35.attention.key_length": 32,
        "qwen35.rope.dimension_count": 8,
        "qwen35.rope.freq_base": 10_000_000.0,
        "qwen35.context_length": 262_144,
        "qwen35.full_attention_interval": 4,
    }
    write_photon_sidecar_gguf(q_path, metadata=q_meta, tensors_f32={"blk.3.attn_k.weight": np.zeros((4, 4), dtype=np.float32)})
    gguf_eng = PhotonGGUFEngine.open_realtime_view(q_path, bottleneck_dim=16, lora_rank=4)
    assert float(gguf_eng.adapters.get_layer(3).mu_k.abs().sum()) == 0.0
    photon_eng = gguf_eng.attach_to_model(
        model,
        retrofit_config=RetrofitConfig(bypass_below_tokens=8, recent_window_tokens=16, enable_t2mlr_bridge=False),
    )
    prompt = torch.randint(0, 128, (1, 48))
    out_seq, stats = photon_eng.generate(prompt, max_new_tokens=6, chunk_size=16, force_photon=True)
    photon_eng.detach()
    assert out_seq.shape[1] == 54
    assert stats.generated_tokens == 6
    assert gguf_eng.online_trackers[3].total_seen == 48
    assert gguf_eng.online_trackers[3].count == 40
    assert float(gguf_eng.adapters.get_layer(3).mu_k.abs().sum()) > 0.0

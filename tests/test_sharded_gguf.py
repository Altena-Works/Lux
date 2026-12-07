"""CPU unit & integration tests for Sharded GGUF (`*-00001-of-0000N.gguf`) & Sharded HF Safetensors support."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from photon_r.cli import build_parser
from photon_r.gguf.codec import (
    read_sharded_gguf_index,
    resolve_gguf_shards,
    write_photon_sidecar_gguf,
)
from photon_r.gguf.engine import PhotonGGUFEngine, profile_from_gguf


def _build_synthetic_3shard_deepseek(root: Path) -> tuple[Path, Path, Path]:
    """Create a realistic 3-shard DeepSeek-V4.1-style GGUF set (only shard 1 holds full model KV metadata!)."""
    prefix = "MiniDeepSeek-V41"
    s1 = root / f"{prefix}-00001-of-00003.gguf"
    s2 = root / f"{prefix}-00002-of-00003.gguf"
    s3 = root / f"{prefix}-00003-of-00003.gguf"

    meta_s1 = {
        "general.architecture": "deepseek41",
        "general.name": "MiniDeepSeek-V4.1-Sharded",
        "deepseek41.block_count": 40,
        "deepseek41.embedding_length": 5120,
        "deepseek41.attention.head_count": 64,
        "deepseek41.attention.head_count_kv": 1,
        "deepseek41.attention.key_length": 512,
        "deepseek41.rope.dimension_count": 64,
        "deepseek41.rope.freq_base": 10_000.0,
        "deepseek41.context_length": 1_048_576,
        "deepseek41.attention.kv_source_layers": [2, 8, 14, 20],
        "deepseek41.expert_count": 384,
        "deepseek41.expert_used_count": 6,
        "deepseek41.expert_shared_count": 1,
        "split.no": 0,
        "split.count": 3,
        "split.tensors.count": 4,
        "photon_r.enabled": False,
    }
    meta_s2 = {"general.architecture": "unknown", "split.no": 1, "split.count": 3, "split.tensors.count": 4, "photon_r.enabled": False}
    meta_s3 = {"general.architecture": "unknown", "split.no": 2, "split.count": 3, "split.tensors.count": 4, "photon_r.enabled": False}

    t1 = np.arange(8, dtype=np.float32).reshape(2, 4)
    t2 = np.full((3, 4), 2.5, dtype=np.float32)
    t3 = np.full((2, 6), -3.25, dtype=np.float32)
    t4 = np.arange(12, dtype=np.float32).reshape(3, 4)

    write_photon_sidecar_gguf(s1, metadata=meta_s1, tensors_f32={"output.weight": t1})
    write_photon_sidecar_gguf(s2, metadata=meta_s2, tensors_f32={"blk.1.ple.weight": t2})
    write_photon_sidecar_gguf(s3, metadata=meta_s3, tensors_f32={"blk.2.attn_kv.weight": t3, "blk.2.ffn_exp.0.weight": t4})
    return s1, s2, s3


def test_sharded_gguf_resolve_index_read_convert_and_manifest(tmp_path: Path) -> None:
    """Passing shard 1, shard 3, OR the directory must all resolve to full 3-shard DeepSeek metadata & tensor map."""
    s1, s2, s3 = _build_synthetic_3shard_deepseek(tmp_path)

    # 1. Resolve from directory, shard 1, AND shard 3 (which lacks model metadata!)
    for inp in (tmp_path, s1, s3):
        prim, shards, split_cnt, missing = resolve_gguf_shards(inp, require_complete=True)
        assert prim == s1 and len(shards) == 3 and split_cnt == 3 and missing == ()
        prof, hdr = profile_from_gguf(inp)
        assert hdr.architecture == "deepseek41"
        assert prof.num_hidden_layers == 40 and prof.kv_source_layers == (2, 8, 14, 20)
        assert prof.is_moe and prof.moe is not None and prof.moe.num_experts == 384

    # 2. Unified ShardedGGUFIndex spans all 4 tensors across shards 0, 1, 2 + exact raw read
    sidx = read_sharded_gguf_index(s3, read_tensors=True, require_complete=True)
    assert sidx.is_sharded and sidx.complete
    assert sidx.total_tensors == 4 and sidx.expected_total_tensors == 4
    assert set(sidx.tensor_map.keys()) == {"output.weight", "blk.1.ple.weight", "blk.2.attn_kv.weight", "blk.2.ffn_exp.0.weight"}
    assert sidx.tensor_map["blk.1.ple.weight"].shard_index == 1
    assert sidx.tensor_map["blk.2.attn_kv.weight"].shard_index == 2
    raw_t3 = np.frombuffer(sidx.read_tensor_raw("blk.2.attn_kv.weight", 2 * 6 * 4), dtype=np.float32).reshape(2, 6)
    assert np.allclose(raw_t3, -3.25)

    # 3. Real-time view + runtime manifest + CLI view/convert from shard 3 & directory!
    eng = PhotonGGUFEngine.open_realtime_view(s3)
    assert eng.plan.split_count == 3 and eng.plan.shards_complete and eng.plan.total_tensors == 4
    man_path = tmp_path / "manifest.json"
    eng.export_runtime_manifest(man_path)
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert man["sharding"]["is_sharded"] is True
    assert man["sharding"]["complete"] is True
    assert len(man["sharding"]["shards"]) == 3
    assert man["sharding"]["total_tensors"] == 4

    # 4. Sidecar & updated_gguf conversion from shard directory works cleanly without touching shards 2..3
    sidecar_p = tmp_path / "mini_ds.photon-r.gguf"
    upd_s1_p = tmp_path / "MiniDeepSeek-V41-updated-00001-of-00003.gguf"
    parser = build_parser()
    assert parser.parse_args(["gguf-view", "--gguf", str(tmp_path)]).func(
        parser.parse_args(["gguf-view", "--gguf", str(tmp_path)])
    ) == 0
    a_sc = parser.parse_args(["gguf-convert", "--gguf", str(s3), "--out", str(sidecar_p), "--mode", "sidecar", "--force-fresh"])
    assert a_sc.func(a_sc) == 0 and sidecar_p.exists()
    eng_sc = PhotonGGUFEngine.open_with_sidecar(tmp_path, sidecar_p)
    assert eng_sc.plan.mode == "sidecar_updated" and eng_sc.plan.split_count == 3

    a_up = parser.parse_args(["gguf-convert", "--gguf", str(s3), "--out", str(upd_s1_p), "--mode", "updated_gguf", "--force-fresh"])
    assert a_up.func(a_up) == 0 and upd_s1_p.exists()
    assert PhotonGGUFEngine.open_realtime_view(upd_s1_p).plan.mode == "embedded_updated"

    # 5. Missing shard detection raises clean FileNotFoundError when require_complete=True
    s2.unlink()
    sidx_inc = read_sharded_gguf_index(s3, read_tensors=False, require_complete=False)
    assert not sidx_inc.complete and sidx_inc.missing_indices == (1,)
    with pytest.raises(FileNotFoundError, match="00002-of-00003"):
        resolve_gguf_shards(s3, require_complete=True)


def test_sharded_hf_safetensors_directory_load(tmp_path: Path) -> None:
    """Verify `PhotonGGUFEngine.load_hf_gguf_engine` transparently loads a sharded HF Safetensors directory."""
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    cfg = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    model_dir = tmp_path / "sharded_hf_model"
    # Force multi-shard Safetensors output (`model-00001-of-0000N.safetensors` + `model.safetensors.index.json`)
    model.save_pretrained(model_dir, max_shard_size="10KB", safe_serialization=True)
    shards = sorted(model_dir.glob("*.safetensors"))
    assert len(shards) >= 2 and (model_dir / "model.safetensors.index.json").exists()

    # Create a minimal dummy tokenizer file in model_dir? Monkeypatch AutoTokenizer so zero network needed!
    orig_from_pretrained = AutoTokenizer.from_pretrained

    class _DummyTok:
        eos_token_id = 1

        def encode(self, text: str, return_tensors: str | None = None):
            ids = [2, 3, 4, 5]
            return torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return "ok"

    AutoTokenizer.from_pretrained = classmethod(lambda cls, *a, **kw: _DummyTok())  # type: ignore[assignment]
    try:
        gguf_eng, photon_eng, _ = PhotonGGUFEngine.load_hf_gguf_engine(
            model_dir, device="cpu", dtype=torch.float32
        )
        assert gguf_eng.plan.mode == "hf_safetensors_sharded"
        assert gguf_eng.plan.split_count >= 2
        with torch.no_grad():
            out_ids, stats = photon_eng.generate(torch.tensor([[2, 3, 4, 5]]), max_new_tokens=3)
        assert out_ids.shape[1] >= 5 and stats.generated_tokens >= 1
        photon_eng.detach()
    finally:
        AutoTokenizer.from_pretrained = orig_from_pretrained

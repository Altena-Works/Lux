# Changelog

## v0.1.0 (2026-12-07)

初回公開版（PyTorch 参照実装 + GGUF デュアルモード変換・解析基盤）。

### 追加した機能
- **PHOTON-R 数理コア (`src/photon_r/core/`)**:
  - Min-Entropy 相補 Dual-Slot 分割 (`dual_slot.py`)
  - Partial-RoPE / YaRN ブロック中心相対位相圧縮および分離 DC 合成 $\Delta_{\text{DC}} \equiv 0$ (`rope_dc.py`)
  - Post-RoPE 凸包 Zero-Breaker 保証（GQA / DeepSeek-V4.1 64-head MLA 同時保証）(`convex_guard.py`)
  - 64-bit UTF-8 Byte-Engram ローリングハッシュ索引 + Winnowing + IDF 枝刈り (`byte_engram.py`)
  - KKT 双対水入れ法による大域 VRAM 予算配分 (`water_filling.py`)
  - FP32 Pre-RMSNorm + Sinkhorn-Knopp 二重確率行列 T2MLR (`t2mlr.py`)
  - DeepSeek-V4.1 Sparse `index_topk` + PHOTON 背景 + `attn_sink` 向け $O(r_b)$ 包除原理減算 (`inclusion_exclusion.py`)
- **PyTorch 非破壊プロキシ・Ragged KV エンジン (`src/photon_r/torch_core/`, `retrofit/`, `engine/`)**:
  - ベース重み 100% 凍結で `full_attention` 層のみ自動ラップする `PhotonAttentionProxy`（Qwen3.5 Gated Full Attention + 24 層 Gated DeltaNet 自動スキップ対応）
  - 64-bit Page Descriptor による 2D Ragged KV ページテーブル、BF16 CPU 退避、事前回転済み BF16 + Q-tiled Fused SDPA (`enable_gqa=True`)、サーキットブレーカー
  - Stage-1 Pre-RoPE 統計収集 + Stage-2 WSD 校正パイプライン（`safetensors` 入出力）
- **GGUF デュアルモード基盤 (`src/photon_r/gguf/`)**:
  - 依存ゼロの GGUF v2/v3 バイナリリーダ／ライタ
  - Mode 1（リアルタイム PHOTON View + 因果 Welford `OnlineDCTracker`）および Mode 2（`.photon-r.gguf` サイドカー／元量子化重み保持の単体更新 `.gguf` 書出し）
  - `Qwen3.8-27B` / `DeepSeek-V4.1-Flash-1017` 実物 GGUF 自動解析・ランタイムマニフェスト出力
- **ベンチマーク・可視化基盤 (`src/photon_r/benchmarks/`, `scripts/`)**:
  - RTX 5070 Ti (16 GB) での `Qwen/Qwen3.5-4B` 実測（16K 4-arm、16K〜512K スケーリング、LongBench v1 / LongBench v2 / RULER 32K）
  - 白背景 300 DPI 横棒・4 パネル系統比較グラフおよびライトモード HTML レポート生成 CLI (`lux dashboard` / `lux plot`)

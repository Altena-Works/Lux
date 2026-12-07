# Changelog

## v0.3.0 (2026-12-07)

512K での **200x 超 KV 圧縮（実測 `283.6x`）・1M コンテキスト（実測 `321.9x`）**、Windows Zero-Triton **`torch.cuda.CUDAGraph` フラットデコード（1K〜1M 全域 `53〜56.6 tok/s`）**、および **長文読解・複数文書対応 Phase D（Hybrid DeltaNet Co-Refresh + 2次 IDF + 2-Hop 拡張）** を統合したメジャー最適化版です。ベース重みは引き続き **100% 凍結** です。

### 追加・改良した機能
- **階層型 Semigroup Parent Compaction (`src/photon_r/torch_core/semigroup_compactor.py`, `ragged_kv.py`)**:
  - `Sched A` グループ階層圧縮（`[32, 32, 32, 32, 16, 16, 16, 32]` × `C_b = 32`）により、512K で `283.6x`（`1,845` スロット/層・`9.52 GB`）、1M で `321.9x`（`3,248` スロット/層・`9.76 GB`）を達成しました。
  - Exact Residual Parent Recomposition（4 エッジケース $k_p \in \{0, 1..G-2, G-1, G\}$）により、昇格・降格時の総トークン質量保存と位相中心 $\bar{p}_{\text{res}}$ の厳密性を維持しています。
  - 実アクティベーション Zero-Breaker 監査（`575,680` チェック：Leaf `16x` / Semigroup `256x` / `512x`）で **違反率 `0.0000%`（0 件）** を検証しました。
- **Windows Zero-Triton `torch.cuda.CUDAGraph` + インプレース cuBLAS DeltaNet (`src/photon_r/torch_core/cuda_graph_decode.py`)**:
  - 24 層の Gated DeltaNet 状態を固定 `data_ptr()` に保つ `StaticDeltaNetCacheWrapper` と、中間バッファ割り当てを排除した `_fast_inplace_deltanet_step`（`bmm` + `baddbmm_`）を実装しました。
  - 全 32 層＋`lm_head` を単一 CUDAGraph へ取り込み、WDDM 上の Python 起動オーバーヘッドを削減した結果、**1K〜512K で `56.3〜56.6 tok/s`（v0.2 比最大 5.06x、Original Eager 比最大 4.32x）、1M で `53.06 tok/s`** のフラットデコードと `top1_match = 32/32` の厳密等価性を確認しました。
- **Phase C / D 長文読解・マルチホップ最適化 (`core/byte_engram.py`, `core/water_filling.py`, `torch_core/evidence_refresh.py`, `retrofit/trainer.py`)**:
  - Value-Weighted Far-Query Max-Head Salience による Stage-2 校正（`calibrate_v03_value_weighted`、非正 tier bias 制約 $\delta_\ell \le 0$）で `artifacts/photon_r_qwen35_4b_v03.safetensors` を生成しました。
  - Greedy NMS + 統一劣モジュラ周辺利得による分散クォータ水入れ法（`select_dispersed_quota_blocks`）、2次 IDF 固有表現重み、非置換 2-Hop ブリッジ拡張（`expand_2hop_scores`）、パッセージ内ギャップ連結付き Hybrid DeltaNet Co-Refresh（`build_evidence_refresh_token_ids`）、およびシステムプロンプト保護（`sink_tokens=64`）を実装しました。
  - 主流 57 問ベンチマーク（公式 `THUDM/LongBench` v1 30 問＋公式 `THUDM/LongBench-v2` 18 問＋RULER 準拠 32K 9 問）において、総合スコアが **v0.1 の `19.15` → v0.3 の `53.27`（Original Full-KV `54.58` の 97.6%、0/57 OOM）** へ大幅に向上し、`LongBench-v2 Ultra`（80K〜144K、Original は 6/6 OOM）で **`66.7%`（KV `111.5x` 圧縮・`9.26 GB`）**、RULER 準拠 `NIAH-MV`・`FWE` で **`100.0%`** を達成しました。
- **DeepSeek-V4.1 向け包除原理・NoPE DC シフト (`core/inclusion_exclusion.py`)**:
  - 鳩の巣原理ベースの `pigeonhole_parent_inclusion_exclusion`（$\tau_{\text{unpack}}=32$）および厳密不変な `attn_sink` NoPE DC シフトを追加しました。

## v0.2.0 (2026-12-07)

Contiguous BF16 GPU KV Arena および $O(1)$ インプレースデコード追記の導入により、512K 帯のスループット・VRAM 効率を改善した中間マイルストーン版です（512K KV `15.8x -> 16.0x`, Decode `5.85 -> 11.15 tok/s`, TTFT `406.2 s -> 329.5 s`）。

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

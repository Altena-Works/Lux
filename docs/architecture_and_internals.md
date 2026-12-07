# Lux アーキテクチャと詳細実装

[README に戻る](../README.md) · [実測ベンチマーク詳細](benchmarks.md) · [変更履歴](../CHANGELOG.md)

この文書では、Lux（内部エンジン名 PHOTON-R）の主要モジュールの実装内容、対応状況、CPU 自動テストの範囲、および参考にした研究・実装をまとめています。

![Lux v0.7 バージョン色分けアーキテクチャ・進化マップ](../figures/measured/lux_v07_architecture.png)

## 実装済みモジュールと対応状況

印のない項目は現行コードに実装済みです。［計画］を付けた項目は未着手です。

### 非破壊プロキシとモデル対応（`src/photon_r/retrofit/hf_proxy.py`, `config.py`）

既存の学習済みモデルのベース重みを 100% 凍結したまま、Global Attention 層のみを可逆的にラップします。GDN（Gated DeltaNet）、SWA（Sliding Window Attention）、および Sparse MoE のルータと Expert は改変しません。

対応する射影およびモデル構造は次のとおりです。

- 分離 4 射影（`q_proj` / `k_proj` / `v_proj` / `o_proj`）、融合 QKV（`qkv_proj` / `c_attn`）、Gated Full Attention（`Qwen3.5` / `Qwen3.8`）
- ネイティブ `Inkling2LoopFullAttention`（`thinkingmachines/Inkling-2-Mini`）：純粋 NoPE（`rotary_dim=0`）、`LogScaledL2Clip`、Dynamic Short-Conv、動的 `sink_proj`、`RelativePositionBias`、2 引数 `o_proj`、`cache_offset` による 3 ループ 48 論理パスの KV 隔離
- ネイティブ `Qwen4ExpTextAttention`（`Qwen/Qwen3.8-Flash-Next`）：48 層 3:1 GDN+QSA、512 Expert 凍結、3D M-RoPE、`hc_count=4`
- ネイティブ DeepSeek MLA（`DeepSeek-V2 / V3 / V4.1`）：`profile_from_hf_config` での `kv_lora_rank` / `qk_nope_head_dim` / `qk_rope_head_dim` 自動検出と `_extract_deepseek_mla_qkv` による `[q_pe, q_nope]` 並べ替え・`v_head_dim` スライス（無圧縮誤差 `< 1e-5`・凍結 MoE＋`k8v4` 圧縮対応）

### 長文読解エンジン Phase E / F / G ＆ Stage-2 蒸留（`core/byte_engram.py`, `torch_core/evidence_refresh.py`, `adapter.py`, `retrofit/trainer.py`）

圧縮 KV による大域走査と、質問に応じた動的 Raw 復元を組み合わせて長文読解の精度を維持します。

- 読み取り専用の Question Semantic Probe（`probe_only=True`）と意味起点の 2-Hop ブリッジ拡張
- Post-2Hop Multi-Term Proximity Synergy（$O(1)$ 上限 `df_cap=256`）および Zero-Regression Uncovered-Term Rescue
- Phase G 選択肢対照バランス MCQ レスキュー（`parse_mcq_options` / `query_choice_contrastive_boost`）：非 MCQ では厳密ノーオペ（`{}`）、3〜4 択設問では既カバー選択肢へのノイズ再注入を防ぎつつ未カバー選択肢の対照根拠を最大 2 ブロック補完
- 文・段落の境界スナップ、Post-Sink の DeltaNet 状態復元、可逆非正背景ゲート `bg_gate <= 0`、連続 Post-Sink RoPE による Clean-State Co-Refresh
- KV-Aware Salience ゲート（ゼロ初期化 `val_res_sal_weight` / `key_contrast_sal_weight`、v0.4 `safetensors` 完全後方互換）と 2 チャンク End-to-End Stage-2 Logit-KL/CE 蒸留（`calibrate_v07_stage2_distill`：EMA・プラトー検知 WSD・リジューム対応チェックポイント・`_ReadOnlyCacheView` による GDN 安全微分・ExStrata ゲート、[photon_r_qwen35_4b_v07.safetensors](../artifacts/photon_r_qwen35_4b_v07.safetensors)）

### 階層型 KV 圧縮と Zero-Breaker 数理保証（`torch_core/semigroup_compactor.py`, `core/dual_slot.py`, `core/rope_dc.py`, `core/convex_guard.py`）

- Semigroup Parent Compaction（`Sched A`、論理層深度正規化 $G \in \{16, 32\}$）と Exact Residual Parent Recomposition により、総トークン質量を保存したまま 512K で `283.6x`、1M で `313.2x` の圧縮を実現します。
- Dual-Slot Min-Entropy 分割により相補質量（$m_1 + m_2 = C_b$）を保存し、分離 DC 合成により Partial-RoPE / YaRN 帯域の DC 誤差をゼロ（$\Delta_{\text{DC}} \equiv 0$）に保ちます。
- Post-RoPE 凸包制約により、圧縮スロットが元トークンを超える注目度を生む Breaker Spike を理論上 0% に抑えます。

### Windows Zero-Triton 高速 Prefill / Decode ＆ PR #12 有界出力（`engine/runtime.py`, `torch_core/fast_deltanet.py`, `cuda_graph_decode.py`, `ragged_kv.py`）

Triton に依存しない Windows 環境向けに、以下の高速化を統合しています。

- PR #12 着想の有界出力 Prefill（`_forward_compact_outputs`）：中間チャンクおよび Stage-1 スイープで `lm_head` を完全スキップし、最終チャンクのみ `logits_to_keep=1` で 1 行出力（248K 語彙の不要バッファ削減・`+7.6%` / `-69 MB`・`top1` 完全一致）
- Batched-TRSM と連続 `bmm` による `fast_deltanet_prefill()`（CPU 実装との誤差 `< 1e-5`）
- Blackwell 向け `repeat_interleave` 融合 SDPA、ベクトル化 Arena 更新、512 スロット単位のスライス量子化
- 全 32 層と `lm_head` を単一グラフ化した `PhotonCUDAGraphDecoder`（Looped 仮想層に対応）

### 超巨大モデル向け Strata / Sync-Strata / ExStrata 統合スイート（`src/photon_r/giant/`）

DeepSeek-V4.1（384 Expert MoE）や Qwen3.8-Flash-Next（512 Expert MoE）等の超巨大モデル運用に向けた機構を `photon_r.giant` にまとめています。

- Strata KVA 75% Split Prefill（`giant/kva_prefill.py`）：可逆な `_ZeroMLPProxy` により Prefix 後半層の MoE/MLP 計算を一時スキップし、Attention/GDN 状態と厳密 Suffix（`exact_suffix=2048`）を保持します。
- Disjoint Multi-GPU Expert Cache と MoE Tail-Skip（`giant/expert_cache.py`）：EMA ヒート管理付きの `AdaptiveExpertCache`、複数 GPU 間での Expert 重複保持を `peer_holds` 照合で防ぐ `DisjointExpertOwnershipGuard`、および Sync-Strata の `apply_moe_tail_skip`（`R4` / `R7` / 累積確率再正規化）を備えます。
- 非対称 `k8v4` KV 量子化・非同期プリフェッチ・境界キャッシュ（`giant/kv_quant_stream.py`）：INT8 Keys と Packed INT4 Values の `quantize_k8v4` / `dequantize_k8v4`（`2.46x` 圧縮）、二重ストリーム `AsyncKVPrefetcher`、ターン境界を再利用する `MessageBoundaryCache` を備えます。
- ExStrata `ε_A` 分布パリティゲートと自動ハードウェア設計（`giant/exstrata_gate.py`）：KL（nats）・Top-1・Confident Top-1・4-gram 反復率を判定する `evaluate_exstrata_gate` と、`lux giant-plan` を実装しています。

### ライブ `k8v4` CPU Raw Backing と Dual-Stream 非同期昇格（`torch_core/ragged_kv.py`）

`EngineBudget(raw_backing_format="k8v4", enable_async_kv_prefetch=True)` または `lux gguf-run --backing-format k8v4 --async-prefetch` を指定すると、GPU 上でチャンク一括量子化してから CPU へ退避します。これにより PCIe の D2H/H2D 転送量と CPU Raw Backing RAM を約 `2.46x` 削減します。

### GGUF 変換・シャード統合解析・CLI 実行（`gguf/codec.py`, `gguf/engine.py`, `cli.py`）

依存ゼロの GGUF v2/v3 リーダおよびライタにより、リアルタイム PHOTON View（因果 Welford `OnlineDCTracker` 付き）と変換モード（`.photon-r.gguf` サイドカーまたは単体更新 `.gguf`）の両方に対応します。

- マルチシャード GGUF 対応（`resolve_gguf_shards`, `read_sharded_gguf_index`, `ShardedGGUFIndex`）：単体ファイル、分割シャード（`*-00001-of-0000N.gguf` や途中のシャード）、シャードディレクトリのいずれを渡してもシャード 1 へ自動正規化し、`split.count`・欠損シャード・合算テンソル数を検証します。実物の 7 分割 322.59 GB `DeepSeek-V4.1-Flash-1017-abliterated-Mix-256G`（1,043 テンソル）で解析を確認済みです。
- シャード HF Safetensors 対応（`load_hf_gguf_engine`）：`model.safetensors.index.json` を持つ分割 HuggingFace モデルを直接読み込み、`PhotonREngine` でラップして推論できます。
- 変換時の安全策：`lux gguf-convert --force-fresh` により、既存サイドカーや埋め込み済み `photon.*` テンソルの意図しない再利用を防ぎます。
- CLI 実行（`lux gguf-run`）：CPU を既定とし、GPU 利用時は `--device cuda --confirm-gpu` の明示が必要です。大規模 GGUF 本体での MoE/Looped ディスパッチ実行は今後の拡張対象です。

### DeepSeek-V4.1 向け包除原理と計画中の機能（`core/inclusion_exclusion.py`）

- 実装済み：$\tau_{\text{unpack}}=32$ による親・葉の鳩の巣包除原理減算、誤差 $< 10^{-12}$ で不変な `attn_sink` NoPE DC シフト、および HF 側のネイティブ DeepSeek MLA プロキシ（`_extract_deepseek_mla_qkv`）と 7 分割 GGUF マニフェスト出力（[deepseek_v41_photon_manifest.json](../artifacts/deepseek_v41_photon_manifest.json)）を実装しています。
- ［計画］Rust による `v1.0` ネイティブ推論ランタイム書き換えと `ggml` / `llama.cpp` 量子化カーネル直結：現在の `v0.x` は Python での検討・検証段階であり、基本設計が固まった `v1.0` でゼロ Python・マルチプラットフォーム対応（Desktop / Android / iOS）の推論コアを Rust で再実装する予定です。

## テストと検証範囲

CPU のみで全 52 件の単体・結合テストを実行できます。主な検証対象は次のとおりです。

- PR #12 `lm_head` スキップ・`logits_to_keep=1` 厳密一致、KV-Aware Salience（v0.4 互換）・Stage-2 2 チャンク蒸留・リジューム・ExStrata ゲート、Phase G MCQ レスキュー（非 MCQ 厳密ノーオペ）、ネイティブ DeepSeek MLA 無圧縮 `< 1e-5` 一致・`k8v4` 圧縮推論
- マルチシャード GGUF の自動解決・欠損検出・シャード変換、および 12 分割 HF Safetensors の読み込み
- ライブ `k8v4` CPU Raw Backing の昇格とロールバック
- `photon_r.giant` の可逆 KVA MoE スキップ、Disjoint Expert Cache、MoE Tail-Skip、`k8v4`、`AsyncKVPrefetcher`、`MessageBoundaryCache`、ExStrata `ε_A` パリティゲート、`lux giant-plan`、`gguf-convert --force-fresh`
- ネイティブ HF クラス（`Inkling2LoopForCausalLM` / `Qwen4ExpForCausalLM`）での無圧縮厳密一致と圧縮推論
- Phase F の近接シナジー・未回収語救済、Semigroup 256x/512x 結合、残余親 4 エッジケース、Zero-Breaker、FastDeltaNet 等価性、鳩の巣包除原理、T2MLR、投機的ロールバック、GGUF ラウンドトリップ、`lux gguf-run` CLI ガード、グラフ生成

```sh
# Windows PowerShell (GPU に一切触れずに検証します)
$env:CUDA_VISIBLE_DEVICES=""
pytest tests -q
```

## 取り入れた研究と参考文献

### 実装済み

- 階層型トークン／KV 圧縮と非破壊レトロフィット：既存の学習済み Transformer に対し、凍結重みを維持したまま階層圧縮と動的復元を導入する枠組みです（出典：Fujitsu PHOTON `arXiv:2512.20687`、[kmizu/photon-plugin](https://github.com/kmizu/photon-plugin)）。
- Dual-Slot Min-Entropy 分割・階層型 Semigroup Compaction・Post-RoPE 凸包 Zero-Breaker・分離 DC 合成：最大 512x 圧縮でも Breaker Spike を理論・実測ともに 0% に抑え、Partial-RoPE / YaRN 帯域の DC 歪みをゼロ化する数理構造です。
- Phase E/F Clean-State Co-Refresh と Post-2Hop 近接シナジー：Q-Probe、境界スナップ、Post-Sink DeltaNet 復元、可逆 `bg_gate <= 0`、`df_cap=256` 近接シナジー、未回収語救済により、ハイブリッド層の中間状態汚染と取りこぼしを解消する動的復元機構です。
- Looped Transformer 仮想層 KV 隔離と Sparse MoE 非破壊ラップ：`Inkling2LoopForCausalLM` のループパス別 KV・DC セントロイド分離と、`Qwen4ExpForCausalLM` の 100% 凍結対応です。
- Sinkhorn-Knopp 二重確率行列による T2MLR 中間層ブリッジ：スペクトルノルム $\|M_t\|_2 \le 1$ を保つ安定した複数ストリーム中間層接続です。
- Sparse `index_topk` と PHOTON 背景の鳩の巣包除原理合成：DeepSeek-V4.1 の疎インデクサと圧縮背景の二重計上を防ぐ減算および `attn_sink` NoPE DC シフトです。
- 超巨大モデル向け Strata / Sync-Strata / ExStrata 統合設計（`photon_r.giant`）：75% KVA Split Prefill、Disjoint Multi-GPU Expert Cache、MoE Tail-Skip（`R4/R7`）、非対称 `k8v4` KV 量子化、Dual-Stream 非同期 H2D プリフェッチ、ターン境界キャッシュ、`ε_A` パリティゲートを Lux と組み合わせた基盤です。

### 計画（v0.8 〜 v1.0 ロードマップ）

- `v1.0` Rust ネイティブ推論ランタイム化：Python はオフライン校正（`lux-calibrate`）専用に限定し、`Byte-Engram`・`k8v4`・Semigroup・Ragged KV コアを Rust へ書き換えて、NumPy / Python 非依存のマルチプラットフォーム実行（Desktop / Android / iOS / `ggml` 接続）を実現する計画です。
- DeepSeek-V4.1 実機接続：`ggml` / `llama.cpp` 量子化カーネル直結による 256 GB 7 分割 GGUF のネイティブ PHOTON 推論
- `Inkling-2-Mini`・`Qwen3.8-Flash-Next` 実重みでの GPU ベンチマーク：20 GB 以上の VRAM またはオフロード環境での end-to-end 計測とアダプタ公開

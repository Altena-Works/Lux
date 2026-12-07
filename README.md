# Lux

**v0.6.1** · Python 3.10+ / PyTorch · [Noncommercial No-Fee License 1.2](LICENSE) · [変更履歴](CHANGELOG.md)

**Lux**（内部エンジン名 **PHOTON-R**）は、既存の学習済み Transformer / GGUF モデルに対し、**ベース重みを一切改変せず（100% 凍結）** に超長文向け階層型 KV 圧縮・動的 Raw 復元・高速 CUDAGraph デコードを導入する推論エンジンです。富士通の階層型アーキテクチャ PHOTON（`arXiv:2512.20687`）および `kmizu/photon-plugin` の設計を出発点とし、以下の数理・システム機構を統合しています。

- **長文読解エンジン Phase F で公開読解 6 群平均が Original Full-KV を突破（`101.8%`）**：Phase E（読み取り専用 Question Semantic Probe・境界スナップ・Clean-State Hybrid Co-Refresh）に加え、v0.5 では **Post-2Hop Multi-Term Proximity Synergy（$O(1)$ `df_cap=256`）＋ Zero-Regression Uncovered-Term Rescue** を導入しました。公式 `THUDM/LongBench` v1・v2 を含む主流 57 問評価で、**公開読解 6 グループ平均 `50.21`（Original Full-KV `49.31` の `101.8%`、v0.4 比 `+5.0%`、v0.3 比 `+39.5%`）**、**`MultiFieldQA` `52.9`（v0.4 `40.4` 比 `+12.5 pt / +30.9%`・Full-KV の `96.2%`）**、`HotpotQA` **`83.3`**（Full-KV 同点）、`2WikiMQA` **`53.7`**、`RepoBench-P` **`75.2`**（Full-KV 超え `+17.2 pt`）、`GovReport` **`11.2`**、`LongBench-v2 Ultra`（80K–144K、Original は 6/6 OOM）で **`83.3%`**（5/6 正答・`107.8x`・`9.23 GB`）、10 グループ総合 **`62.35`**（全 10 グループ回帰ゼロ・0/57 OOM）を達成しています。実アクティベーション 575,680 回監査でも Zero-Breaker **違反 0 件（`0.0000%`）** を維持しています。
- **1K〜1M 全条件 `100.0%` 再現率・`~60 tok/s` デコード・Prefill 最大 `+20.1%` 高速化**：`Sched A` Semigroup Parent Compaction・Blackwell 向け `repeat_interleave` 融合 SDPA・ベクトル化 Arena・Batched-TRSM `fast_deltanet_prefill()`・512 スロット単位スライス量子化を統合しました。RTX 5070 Ti (16 GB) 上で `Qwen/Qwen3.5-4B` を **512K（`283.6x`・`9.43 GB`・TTFT `148.66s`〔v0.3 比 `-30.0s / +20.1%`〕・Decode `59.81 tok/s`）** および **1M（`313.2x`・`9.59 GB`・TTFT `312.71s`〔v0.3 比 `-61.0s / +19.5%`〕・Decode `57.07 tok/s`）** まで全 9 条件 `100.0%` 再現率で完走します。
- **実物 HF クラスでの Looped Transformer・Sparse MoE 完全対応**：`transformers` ネイティブの **`Inkling2LoopForCausalLM`**（`thinkingmachines/Inkling-2-Mini`：純粋 NoPE・3 ループ 48 論理パス・動的 `sink_proj`・`RelativePositionBias`・Dynamic Short-Conv・128 Expert 凍結）および **`Qwen4ExpForCausalLM`**（`Qwen/Qwen3.8-Flash-Next`：48 層 3:1 GDN+QSA・512 Expert 凍結・`hc_count=4`・3D M-RoPE）に対し、実モデルクラス上での無圧縮厳密一致（最大誤差 `1.19e-07`）と圧縮＋Phase E/F 推論を自動テストで検証済みです。
- **超巨大モデル向け Strata / Sync-Strata / ExStrata 統合スイート（v0.6 NEW, `photon_r.giant`）**：DeepSeek-V4.1（256 GB・384 Expert MoE）や Qwen3.8-Flash-Next（512 Expert MoE）等の超巨大モデル運用に向け、**Strata KVA 75% Split Prefill**（RTX 5070 Ti 32K 実測 **`+25.3%` 高速化**・Phase E/F Co-Refresh 併用で **`KL = 0.0024 nats` / `top1 = 1.00` / 再現率 `100%`**）、**Sync-Strata 非対称 `k8v4` KV 量子化**（**`2.46x`**・`K_cos = 0.99995`）、**Dual-Stream `AsyncKVPrefetcher`**（8 層 **`-40.6%`**）、**`MessageBoundaryCache`**（32K ターン再利用 **`113.1x`**）、**Disjoint Multi-GPU Expert Cache + MoE Tail-Skip**、**ExStrata `ε_A` パリティゲート**、および `lux giant-plan`・`lux gguf-convert --force-fresh` を統合しました。

## アーキテクチャ概要

![Lux v0.6 バージョン色分けアーキテクチャ・進化マップ](figures/measured/lux_v06_architecture.png)

<details>
<summary>過去バージョン（Lux v0.5 / v0.4 / v0.3）アーキテクチャ図との比較</summary>

![Lux v0.5 バージョン色分けアーキテクチャ・進化マップ](figures/measured/lux_v05_architecture.png)

![Lux v0.4 アーキテクチャ概要](figures/measured/lux_v04_architecture.png)

![Lux v0.3 アーキテクチャ概要](figures/measured/lux_v03_architecture.png)

</details>

## バージョン進化サマリー（RTX 5070 Ti 16 GB / Qwen3.5-4B）

| マイルストーン | 512K KV 圧縮率（Peak VRAM） | 512K Decode / TTFT | 1M 完走（圧縮率 / VRAM / Decode / TTFT） | 公開読解 6 群平均（非 OOM） | 主流 57 問 総合 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Original Qwen3.5-4B (Full-KV)** | OOM (>16.0 GB) | OOM | OOM | **49.31** | 54.58（7/57 OOM） |
| **Lux v0.1.0**（Dual-Slot 1/16） | 15.79x (12.83 GB) | 5.85 tok/s / 406.2 s | 未計測 | 17.64 | 19.15（0/57 OOM） |
| **Lux v0.2.0**（GPU Arena） | 16.01x (12.71 GB) | 11.15 tok/s / 329.5 s | 未計測 | — | — |
| **Lux v0.3.0**（Semigroup + CG + Phase D） | 283.6x (9.52 GB) | 56.42 tok/s / 178.6 s | 321.9x / 9.76 GB / 53.06 tok/s / 373.7 s | 36.00 | 53.27（0/57 OOM） |
| **Lux v0.4.0**（Phase E + Fast Prefill + Looped/MoE） | **283.6x (9.43 GB)** | **59.81 tok/s / 148.7 s** | **313.2x / 9.59 GB / 57.07 tok/s / 312.7 s** | 47.80（97.0%） | 60.91（0/57 OOM） |
| **Lux v0.5.0**（Phase F + ネイティブ HF Looped/MoE） | **283.6x (9.43 GB)** | **59.81 tok/s / 148.7 s** | **313.2x / 9.59 GB / 57.07 tok/s / 312.7 s** | **50.21（101.8%）** | **62.35（0/57 OOM）** |
| **Lux v0.6.0**（Ultra-Giant / Strata + ExStrata） | **283.6x + k8v4 2.46x** | **KVA +25.3% · ターン 113x** | **313.2x / 9.59 GB / 57.07 tok/s / 312.7 s** | **50.21（101.8%）** | **62.35（0/57 OOM）** |

### v0.3 → v0.4 → v0.5 公開読解スコア推移

![Lux v0.3 → v0.4 → v0.5 公開読解スコア推移](figures/measured/lux_v05_reading_progression.png)

<details>
<summary>v0.3.0 → v0.4.0 向上率サマリー（%）グラフ</summary>

![1. 長文読解スコアの相対変化率 — Lux v0.3.0 → v0.4](figures/measured/lux_v04_vs_v03_delta_1_reading.png)

![2. 推論速度の向上率（Decode / Prefill）— Lux v0.3.0 → v0.4](figures/measured/lux_v04_vs_v03_delta_2_speed.png)

![3. メモリ使用量の変化率 — Lux v0.3.0 → v0.4](figures/measured/lux_v04_vs_v03_delta_3_memory_quality.png)

</details>

## 導入と利用方法

> [!WARNING]
> CLI の既定デバイスは **CPU** です。GPU ベンチマークスクリプトを実行される際は、他タスクと GPU が競合しないよう `CUDA_VISIBLE_DEVICES` で対象デバイスを明示してください。

### 1. ソースからのインストール

```sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

# コア（CPU・GGUF 解析・変換・グラフ生成）
pip install -e ".[dev]"

# GPU 推論・HuggingFace モデル校正を使う場合
pip install -e ".[gpu,dev]"
```

### 2. CLI の基本操作

インストール後は `lux`（別名 `photon-r`）コマンドをご利用いただけます。

```sh
# 対応モデルプロファイル一覧（Qwen3.5-4B / Qwen3.8-FN / Inkling-2-Mini / Qwen3-4B / DeepSeek-V4.1）を表示します
lux info

# CPU のみでの end-to-end 校正＋推論動作確認（MiniQwen3.5）
lux benchmark-cpu --steps 12

# Mode 1: 未改造 GGUF（単体・分割シャード `0000k-of-0000N`・シャードディレクトリすべて対応）をそのまま解析・マニフェスト出力します
lux gguf-view --gguf /path/to/model-dir-or-shard.gguf --manifest-out artifacts/runtime_manifest.json

# Mode 2: 校正済みアダプタを .photon-r.gguf サイドカーまたは単体更新 .gguf として出力します（--force-fresh で埋め込み・既存出力の再利用を完全抑止）
lux gguf-convert --gguf /path/to/model.gguf --adapter artifacts/photon_r_qwen35_4b_v04.safetensors --mode sidecar --out model.photon-r.gguf --force-fresh
lux gguf-convert --gguf /path/to/model.gguf --adapter artifacts/photon_r_qwen35_4b_v04.safetensors --mode updated_gguf --out model_photon.gguf

# 超巨大モデル（DeepSeek-V4.1 / Qwen3.8-FN / Inkling-2-Mini）向け VRAM/RAM/NVMe 階層設計を自動算出します
lux giant-plan --model deepseek-v41 --vram-gb 16 --ram-gb 64
lux giant-plan --model qwen38-fn --vram-gb 16 --ram-gb 64

# GGUF 単体ファイル・シャード HF Safetensors ディレクトリからのワンコマンド推論（既定は CPU 安全実行、k8v4 CPU Backing・非同期昇格も選択可）
lux gguf-run --gguf /path/to/model-or-hf-dir --backing-format k8v4 --async-prefetch --prompt "長い文脈..." --query "質問" --max-new-tokens 64

# 実測 JSON から白背景 300 DPI の系統比較グラフおよびライトモード HTML レポートを生成します
lux dashboard --sweep-json figures/measured/qwen35_5070ti_v04_sweep_compat.json --ultralong-json figures/measured/qwen35_5070ti_v04_scaling_rows.json --mainstream-json figures/measured/qwen35_5070ti_v05_mainstream_raw.json --out-dir figures/measured --prefix lux_qwen35_5070ti_v05
```

### 3. Python からの非破壊アタッチ

```python
from photon_r.gguf.engine import PhotonGGUFEngine
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r
from photon_r.torch_core.cuda_graph_decode import PhotonCUDAGraphDecoder
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill

# 例 1: 未改造 GGUF（Looped / MoE / Hybrid 含む）をリアルタイム PHOTON View として開きます
gguf_engine = PhotonGGUFEngine.open_realtime_view("/path/to/model.gguf")
photon_engine = gguf_engine.attach_to_model(model)

# 例 2: 任意の HF モデルに可逆アタッチし、高速 Prefill + CUDAGraph Decode を実行します
handle = attach_photon_r(model, adapters=adapters, freeze_base=True)
with fast_deltanet_prefill():
    # ... チャンク Prefill + Phase E Co-Refresh 後、PhotonCUDAGraphDecoder で ~60 tok/s デコード ...
    pass
detach_photon_r(handle)
```

## 主な機能

状態の表記：印のない項目は現行のコードに実装済みです。**［実装中］**は一部接続が残っている状態、**［計画］**は未着手です。

- **ベース重み 100% 凍結の非破壊プロキシ (`retrofit/hf_proxy.py`)**：分離 4 射影（`q_proj / k_proj / v_proj / o_proj`）・融合 QKV（`qkv_proj / c_attn`）・Gated Full Attention（`Qwen3.5` / `Qwen3.8`）・ネイティブ `Inkling2LoopFullAttention`（純粋 NoPE・`LogScaledL2Clip`・Dynamic Short-Conv・動的 `sink_proj`・`RelativePositionBias`・2 引数 `o_proj`・`cache_offset` ループ隔離）および `Qwen4ExpTextAttention`（3D M-RoPE・`hc_count=4`）に対応し、GDN / SWA / Sparse MoE ルータ＆Expert を一切改変せず Global 層のみを可逆ラップします。
- **長文読解エンジン Phase E/F (`core/byte_engram.py`, `torch_core/evidence_refresh.py`, `ragged_kv.py`, `retrofit/trainer.py`)**：読み取り専用 Question Semantic Probe（`probe_only=True`）・意味起点 2-Hop ブリッジ・**Post-2Hop Multi-Term Proximity Synergy（$O(1)$ `df_cap=256`）＋ Zero-Regression Uncovered-Term Rescue**・文／段落境界スナップ・Post-Sink DeltaNet 状態復元・可逆非正背景ゲート `bg_gate <= 0`・連続 Post-Sink RoPE Co-Refresh・Retrieval-Aware InfoNCE Stage-2 校正（[photon_r_qwen35_4b_v04.safetensors](artifacts/photon_r_qwen35_4b_v04.safetensors)）を備えています。
- **階層型 Semigroup Parent Compaction (`torch_core/semigroup_compactor.py`, `ragged_kv.py`)**：`Sched A`（論理層深度正規化 $G \in \{16, 32\}$）と Exact Residual Parent Recomposition により、512K で `283.6x`・1M で `313.2x` を総トークン質量保存付きで達成します。
- **Windows Zero-Triton 高速 Prefill / Decode (`torch_core/fast_deltanet.py`, `cuda_graph_decode.py`, `ragged_kv.py`)**：Batched-TRSM + 連続 `bmm` の `fast_deltanet_prefill()`、Blackwell 向け `repeat_interleave` 融合 SDPA、ベクトル化 Arena 更新、512 スロット単位スライス量子化、および単一 `PhotonCUDAGraphDecoder`（Looped 仮想層対応）を統合しています。
- **Dual-Slot Min-Entropy 分割・分離 DC 合成・Zero-Breaker 保証 (`core/dual_slot.py`, `core/rope_dc.py`, `core/convex_guard.py`)**：相補質量保存（$m_1 + m_2 = C_b$）、Partial-RoPE / YaRN での DC 誤差厳密ゼロ（$\Delta_{\text{DC}} \equiv 0$）、および Post-RoPE 凸包制約による Breaker Spike 理論 0% 保証を備えています。
- **超巨大モデル向け Strata / Sync-Strata / ExStrata 統合スイート (`giant/expert_cache.py`, `kva_prefill.py`, `kv_quant_stream.py`, `exstrata_gate.py`)**：Strata 75% KVA Split Prefill（可逆 `_ZeroMLPProxy`）、複数 GPU 間重複ゼロの `DisjointExpertOwnershipGuard` + `AdaptiveExpertCache`、Sync-Strata `apply_moe_tail_skip`（R4/R7/累積確率）と非対称 `k8v4` KV 量子化（`2.46x`）、Dual-Stream `AsyncKVPrefetcher`、`MessageBoundaryCache`、ExStrata `ε_A` 分布パリティゲート、および `lux giant-plan` を実装済みです。
- **GGUF デュアルモード変換・シャード統合解析基盤 (`gguf/codec.py`, `gguf/engine.py`)**：依存ゼロの GGUF v2/v3 リーダ／ライタにより、単体ファイルだけでなく**マルチシャード GGUF（`*-00001-of-0000N.gguf`・任意途中シャード・ディレクトリ指定）**の自動解決・欠損検証・全シャード横断インデックス（`ShardedGGUFIndex`、実物 7 分割 322.59 GB `DeepSeek-V4.1-Flash` 1,043 テンソル検証済み）および**シャード HF Safetensors ディレクトリ読み込み**に対応します（`--force-fresh` により既存サイドカー・埋め込みアダプタのサイレント再利用を防止）。
- **`TorchRaggedKVCache` ライブ `k8v4` CPU Raw Backing ＆ Dual-Stream 非同期昇格 (`torch_core/ragged_kv.py`)**：`EngineBudget(raw_backing_format="k8v4", enable_async_kv_prefetch=True)` により、GPU 上でチャンク一括量子化してから CPU へ退避することで PCIe D2H/H2D 転送量および CPU Raw Backing RAM を約 `2.46x` 削減します。
- **DeepSeek-V4.1 向け鳩の巣包除原理と NoPE DC シフト (`core/inclusion_exclusion.py`)**：$\tau_{\text{unpack}}=32$ による親・葉包除原理減算および厳密不変（誤差 $< 10^{-12}$）な `attn_sink` NoPE DC シフトを実装済みです。
- **単一 GGUF のワンコマンド直接推論 CLI (`lux gguf-run`, `cli.py`)**：CPU 既定・GPU 安全ガード（`--confirm-gpu`）付きで GGUF＋サイドカー／アダプタ推論を実行する CLI を実装済みです（実物大規模 GGUF の GPU 計測および GGUF 本体での MoE/Looped ディスパッチ実行は今後の拡張対象）。
- **DeepSeek-V4.1 MLA 射影プロキシと `llama.cpp` 量子化カーネル直結 ［計画］**：4-plane KV 自動検出とマニフェスト出力（[deepseek_v41_photon_manifest.json](artifacts/deepseek_v41_photon_manifest.json)）までは完了していますが、HF 側 MLA 射影フックおよび `llama.cpp` C++ 側 KV キャッシュ差し替えは未着手です。

## 実測ベンチマーク（RTX 5070 Ti 16 GB / Qwen3.5-4B）

2026-12-07 に **NVIDIA GeForce RTX 5070 Ti (16 GB)** 上で、`Qwen/Qwen3.5-4B`（BF16、ベース重み `9.08 GB`・100% 凍結、v0.4 校正済みアダプタ [photon_r_qwen35_4b_v04.safetensors](artifacts/photon_r_qwen35_4b_v04.safetensors)）を用いて実測しました。

- **CUDAGraph 厳密等価性ゲート**：全 24 層 DeltaNet および全 8 層 GPU Arena の `data_ptr()` 完全不変（`ptrs_invariant = True`）、Eager との 32 ステップ比較で **`top1_match = 32/32`**。
- **v0.4 Zero-Breaker 実アクティベーション監査**（全 8 Full-Attention 層・合計 **575,680 回チェック**、[qwen35_5070ti_v04_zero_breaker_audit.json](figures/measured/qwen35_5070ti_v04_zero_breaker_audit.json)）：
  - Leaf Dual-Slot (`32 → 2` スロット・`16x`)：`526,336` チェック、**違反 0 件（`0.0000%`）**、`max_excess = -0.4754`、質量誤差 `3.81e-6`
  - Semigroup $G=16$ (`512 → 2` スロット・`256x`)：`32,896` チェック、**違反 0 件（`0.0000%`）**、`max_excess = -2.3988`、質量誤差 `3.05e-5`
  - Semigroup $G=32$ (`1,024 → 2` スロット・`512x`)：`16,448` チェック、**違反 0 件（`0.0000%`）**、`max_excess = -3.2008`、質量誤差 `6.10e-5`

### 1. 1K 〜 1M 系統的スケーリング比較（KV キャッシュ / Peak VRAM / CUDAGraph Decode / Prefill）

![Lux v0.4 vs Original Qwen3.5-4B 1K〜1M 系統的性能スケーリング](figures/measured/lux_qwen35_5070ti_v04_scaling_overview.png)

| 入力長（実トークン） | 方式 | OOM | バイリンガル再現率 | KV 常駐スロット（削減率） | Peak VRAM | Decode 速度 | TTFT | Prefill 実効速度 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1K** (1,164) | Original Full-KV | No | 100.0% | 1,212 (1.0x) | 8.85 GB | 20.81 tok/s | 1.44 s | 810 tok/s |
| **1K** (1,164) | **Lux v0.4** | No | **100.0%** | **399 (3.0x)** | 9.15 GB | **60.05 tok/s (2.89x)** | **0.46 s** | **2,554 tok/s** |
| **4K** (4,229) | Original Full-KV | No | 100.0% | 4,275 (1.0x) | 9.36 GB | 22.67 tok/s | 0.96 s | 4,420 tok/s |
| **4K** (4,229) | **Lux v0.4** | No | **100.0%** | **400 (10.7x)** | **9.22 GB** | **59.98 tok/s (2.65x)** | 1.50 s | 2,820 tok/s |
| **16K** (16,517) | Original Full-KV | No | 100.0% | 16,567 (1.0x) | 9.91 GB | 19.04 tok/s | 3.80 s | 4,350 tok/s |
| **16K** (16,517) | **Lux v0.4** | No | **100.0%** | **433 (38.3x)** | **9.24 GB** | **59.97 tok/s (3.15x)** | 4.72 s | **3,498 tok/s** |
| **32K** (32,951) | Original Full-KV | No | 100.0% | 32,999 (1.0x) | 11.29 GB | 13.09 tok/s | 8.76 s | 3,763 tok/s |
| **32K** (32,951) | **Lux v0.4** | No | **100.0%** | **567 (58.2x)** | **9.48 GB** | **60.16 tok/s (4.60x)** | 11.74 s | 2,806 tok/s |
| **64K** (65,409) | Original Full-KV | **OOM** | — | 65,409 (1.0x) | >16.0 GB | — | — | — |
| **64K** (65,409) | **Lux v0.4** | **No** | **100.0%** | **625 (104.7x)** | **9.66 GB** | **60.01 tok/s** | **18.59 s** | **3,518 tok/s** |
| **128K** (130,966) | Original Full-KV | **OOM** | — | 130,966 (1.0x) | >16.0 GB | — | — | — |
| **128K** (130,966) | **Lux v0.4** | **No** | **100.0%** | **792 (165.4x)** | **9.67 GB** | **59.92 tok/s** | **37.73 s** | **3,471 tok/s** |
| **256K** (262,008) | Original Full-KV | **OOM** | — | 262,008 (1.0x) | >16.0 GB | — | — | — |
| **256K** (262,008) | **Lux v0.4** | **No** | **100.0%** | **1,144 (229.1x)** | **9.70 GB** | **59.93 tok/s** | **74.23 s** | **3,530 tok/s** |
| **512K** (523,188) | Original Full-KV | **OOM** | — | 523,188 (1.0x) | >16.0 GB | — | — | — |
| **512K** (523,188) | **Lux v0.4** | **No** | **100.0%** | **1,845 (283.6x)** | **9.43 GB** | **59.81 tok/s** | **148.66 s** | **3,519 tok/s** |
| **1M** (1,045,458) | Original Full-KV | **OOM** | — | 1,045,458 (1.0x) | >16.0 GB | — | — | — |
| **1M** (1,045,458) | **Lux v0.4** | **No** | **100.0%** | **3,338 (313.2x)** | **9.59 GB** | **57.07 tok/s** | **312.71 s** | **3,343 tok/s** |

### 2. 主流・実務 57 問ベンチマーク（公式 LongBench v1 / v2 + \*RULER 準拠 32K）

![Lux v0.5 vs Original Qwen3.5-4B 主流 57 問品質比較（3 軸公正比較）](figures/measured/qwen35_5070ti_v05_mainstream_quality.png)

![Lux v0.5 vs Original Qwen3.5-4B 主流ベンチマーク常駐 KV スロット比較](figures/measured/qwen35_5070ti_v05_mainstream_efficiency.png)

| 評価グループ（問数） | データ出所 | 指標 | Original Full-KV | Lux v0.1 | Lux v0.3 | Lux v0.4 (Phase E) | **Lux v0.5 (Phase F)** | Lux v0.5 KV 削減率 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LongBench v1: HotpotQA** (6) | 公式 `THUDM/LongBench` | F1 | 83.3 | 19.6 | 45.4 | 83.3 | **83.3** | 5.2x (1,765) |
| **LongBench v1: 2WikiMQA** (6) | 公式 `THUDM/LongBench` | F1 | 54.2 | 12.1 | 38.6 | 53.7 | **53.7** | 5.1x (1,821) |
| **LongBench v1: MultiFieldQA** (6) | 公式 `THUDM/LongBench` | F1 | 55.0 | 26.8 | 44.9 | 40.4 | **52.9** | 4.6x (1,772) |
| **LongBench v1: RepoBench-P** (6) | 公式 `THUDM/LongBench` | Sim | 58.0 | 13.2 | 50.8 | 73.4 | **75.2** | 3.4x (2,860) |
| **LongBench v1: GovReport** (6) | 公式 `THUDM/LongBench` | ROUGE-L | 12.0 | 11.4 | 11.3 | 11.0 | **11.2** | 4.1x (1,804) |
| **LongBench v2 Std** 12K–58K (12) | 公式 `THUDM/LongBench-v2` | 4択 Acc | 33.3 (1/12 OOM) | 16.7 | 25.0 | 25.0 | **25.0** | 21.8x (1,345) |
| **公開読解 6 グループ平均**（非 OOM） | 公式 LongBench のみ | — | **49.31** | 17.64 | 36.00 | 47.80 | **50.21（101.8%）** | — |
| **LongBench v2 Ultra** 80K–144K (6) | 公式 `THUDM/LongBench-v2` | 4択 Acc | **0.0 (6/6 OOM)** | 16.7 | 66.7 | 83.3 | **83.3** (5/6 正答) | **107.8x (1,080 / 9.23 GB)** |
| **RULER\* 32K: VT** (3) | \*RULER 仕様ローカル再現 | Acc | 50.0 | 50.0 | 50.0 | 50.0 | **50.0** | 40.3x (820) |
| **RULER\* 32K: NIAH-MV** (3) | \*RULER 仕様ローカル再現 | Acc | 100.0 | 25.0 | 100.0 | 100.0 | **100.0** | 38.4x (861) |
| **RULER\* 32K: FWE** (3) | \*RULER 仕様ローカル再現 | Acc | 100.0 | 0.0 | 100.0 | 88.9 | **88.9** | 36.4x (1,006) |
| **10 グループ非加重総合平均** (57) | — | — | **54.58** (7/57 OOM) | 19.15 | 53.27 | 60.91 | **62.35** (0/57 OOM) | — |

また、人工マーカー（`TAG_EVENT:` / `RECORD:` 等）を一切含まない**タグなし純粋 Zipf FWE + Clean 物語背景 NIAH-MV**（[run_qwen35_v04_zipf_ruler_5070ti.py](scripts/run_qwen35_v04_zipf_ruler_5070ti.py)）での追加実測でも、`Zipf_FWE` **`88.9%`**（Original Full-KV `55.6%` 比 `+33.3 pt`・`23.0x` 圧縮）、`Clean_NIAH_MV` **`100.0%`**（`40.3x` 圧縮）を確認しています。

### 3. 16K 4-Arm 品質・アブレーション比較（動的 Raw 復元の必要性）

![16K 4-Arm 品質比較（Original Full-KV / Lux PHOTON-R / Compressed-Only / Naive 1/16）](figures/measured/qwen35_5070ti_quality.png)

| 方式 | Single Needle (EN+JP) | Multi-Needle (4項目) | Multi-Hop (2-Hop) | Global Summary (5項目) | 平均スコア | 常駐 KV スロット（削減率） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original Qwen3.5-4B (Full-KV)** | 100.0% | 75.0% | 100.0% | 100.0% | **93.8%** | 16,620.6 (1.00x) |
| **Lux / PHOTON-R（動的復元あり）** | **100.0%** | **75.0%** | **100.0%** | **80.0%** | **88.8%** | **2,464.7 (6.74x)** |
| PHOTON-R（Compressed-Only / 復元なし） | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 2,199.7 (7.56x) |
| Naive 1/16 KV 圧縮 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1,170.9 (14.19x) |

### 4. 超巨大モデル向け Strata / Sync-Strata / ExStrata 統合ベンチマーク（RTX 5070 Ti 実測）

![Lux v0.6 Strata / Sync-Strata / ExStrata 実測（RTX 5070 Ti）](figures/measured/lux_v06_strata_essences_5070ti.png)

| 機構（実測条件） | ベースライン | **Lux v0.6 実測** | 改善率 / 圧縮率 | 品質・パリティ（ExStrata `ε_A` ゲート） |
| :--- | ---: | ---: | ---: | :--- |
| **Strata KVA 32K Prefill (`split=28/32`)** + Co-Refresh | 10.76 s (3,022 tok/s) | **8.67 s (3,751 tok/s)** | **+24.1% (1.24x)** | 再現率 **`100.0%`** · **`KL = 0.0013`** · `top1 = 1.00` |
| **Strata KVA 32K Prefill (`split=24/32`, 75%)** + Co-Refresh | 10.76 s (3,022 tok/s) | **8.59 s (3,786 tok/s)** | **+25.3% (1.25x)** | 再現率 **`100.0%`** · **`KL = 0.0024`** · `top1 = 1.00` |
| **Sync-Strata `k8v4` 非対称 KV 量子化**（実 Qwen3.5-4B KV） | 2.00 MB (BF16) | **0.81 MB (INT8 K + INT4 V)** | **2.46x 圧縮** | `K_cos = 0.99995` · `V_cos = 0.99236` |
| **Strata Dual-Stream `AsyncKVPrefetcher`**（8 層 H2D 重複） | 1.81 ms（直列） | **1.08 ms（二重ストリーム）** | **-40.6%** | 厳密等価（`ready_event`/`release_event` 同期） |
| **Strata `MessageBoundaryCache`**（32K 最終ターン編集） | 9.00 s（毎回再 Prefill） | **0.080 s（境界再利用）** | **113.1x (-99.1%)** | 厳密プレフィックス一致（トークンハッシュ照合） |

**測定結果を読む際の注意点（正直な限界）**
- **圧縮単体（復元なし）での崩壊**：上記アブレーションの通り、動的 Raw 復元を切った `Compressed-Only` は **0.0%** になります。Lux の読解性能は「圧縮 KV による大域走査＋Zero-Breaker 保証＋Phase E 動的 Raw 復元および Clean-State Co-Refresh」の組み合わせによって成り立っています。
- **単一文書読解・多択読解の残差**：Phase F により `MultiFieldQA` は `40.4 → 52.9`（Full-KV `55.0` の `96.2%`）まで大幅回復し、公開読解 6 群平均も `50.21`（Full-KV `49.31` の `101.8%`）へ到達しましたが、`LongBench v2 Std`（`25.0` vs Full-KV `33.3`）の 12K–58K 長文 4 択推論には依然として改善余地が残っています。
- **データ出所の区別**：`LongBench v1`（30 問）および `LongBench v2`（18 問）は HuggingFace の公開実データをそのまま使用していますが、`*RULER-Style 32K`（9 問）および純粋 Zipf 32K（6 問）は NVIDIA RULER のタスク仕様に沿ってローカルで生成した再現ハーネスでの計測です。また、1K〜1M の `100.0%` 再現率は英日 2 件の固有値抽出課題（合成 NIAH）での結果です。
- **実測対象モデル**：GPU 実機での大規模ベンチマークが完了しているモデルは `Qwen/Qwen3.5-4B` です。`Inkling-2-Mini`（Looped + MoE）および `Qwen3.8-Flash-Next`（3:1 Hybrid + 512 Expert MoE）は、ネイティブ Hugging Face 実クラス（`Inkling2LoopForCausalLM` / `Qwen4ExpForCausalLM`）での無圧縮厳密一致（最大誤差 `1.19e-07`）・圧縮推論・仮想層 KV 隔離・GGUF ラウンドトリップまで CPU 自動テストで検証済みですが、配布実重み（20 GB+ VRAM 級）での GPU 実測は未実施です。

## 開発と検証

CPU のみで全 48 件の単体・結合テスト（マルチシャード GGUF 自動解決・欠損検出・シャード変換・12 分割 HF Safetensors 読み込み、ライブ `k8v4` CPU Raw Backing 昇格＆ロールバック、`photon_r.giant` の KVA 可逆 MoE スキップ・Disjoint Expert Cache・MoE Tail-Skip・`k8v4`・`AsyncKVPrefetcher`・`MessageBoundaryCache`・ExStrata `ε_A` ゲート・`lux giant-plan`・`gguf-convert --force-fresh`、ネイティブ HF `Inkling2LoopForCausalLM` / `Qwen4ExpForCausalLM` 実クラス厳密一致＆圧縮、Phase F 近接シナジー・未回収語レスキュー、Semigroup 256x/512x 結合、残余親 4 エッジケース、Zero-Breaker、FastDeltaNet 厳密等価、鳩の巣包除原理、T2MLR、投機的ロールバック、GGUF ラウンドトリップ、`lux gguf-run` CLI ガード、ライトモードグラフ生成）を実行できます。

```sh
# Windows PowerShell (GPU に一切触れずに検証します)
$env:CUDA_VISIBLE_DEVICES=""
pytest tests -q
```

## 取り入れた研究と参考文献

Lux が設計に取り入れた論文・公開実装を、実装状態ごとに示します。

<details>
<summary><strong>実装済み</strong></summary>

- **階層型トークン／KV 圧縮と非破壊レトロフィット**：既存の学習済み Transformer に対し、凍結重みを維持したまま階層圧縮と動的復元を導入する枠組みです。
  - 出典：Fujitsu PHOTON（`arXiv:2512.20687`）、[kmizu/photon-plugin](https://github.com/kmizu/photon-plugin)
- **Dual-Slot Min-Entropy 分割・階層型 Semigroup Compaction・Post-RoPE 凸包 Zero-Breaker・分離 DC 合成**：最大 512x 圧縮でも Breaker Spike を理論・実測ともに 0% に抑え、Partial-RoPE / YaRN 帯域の DC 歪みをゼロ化する数理構造です。
- **Phase E/F Clean-State Co-Refresh & Post-2Hop 近接シナジー（Q-Probe・境界スナップ・Post-Sink DeltaNet 復元・可逆 `bg_gate <= 0`・`df_cap=256` 近接シナジー・未回収語レスキュー）**：ハイブリッド層の中間状態汚染と遠方 RoPE 外挿および頻出ドメイン語・反復固有表現による取りこぼしを解消し、公開長文読解で Full-KV 比 101.8% を達成する動的復元機構です。
- **Looped Transformer 仮想層 KV 隔離 & Sparse MoE 非破壊ラップ**：重み共有ループ層（`Inkling2LoopForCausalLM`）のループパス別 KV・DC セントロイド分離・純粋 NoPE + 動的 `sink_proj` + `RelativePositionBias` 対応と、大規模 Sparse MoE（`Qwen4ExpForCausalLM`）の 100% 凍結対応です。
- **Sinkhorn-Knopp 二重確率行列による T2MLR 中間層ブリッジ**：スペクトルノルム $\|M_t\|_2 \le 1$ を保つ安定した複数ストリーム中間層接続です。
- **Sparse `index_topk` と PHOTON 背景の鳩の巣包除原理合成**：DeepSeek-V4.1 の疎インデクサと圧縮背景の二重計上を防ぐ包除原理減算および `attn_sink` NoPE DC シフトです。
- **超巨大モデル向け Strata / Sync-Strata / ExStrata 統合設計（`photon_r.giant`）**：75% KVA Split Prefill・Disjoint Multi-GPU Expert Cache・MoE Tail-Skip（`R4/R7`）・非対称 `k8v4` KV 量子化・Dual-Stream 非同期 H2D プリフェッチ・ターン境界キャッシュ・`ε_A` 分布パリティゲートを Lux の階層 KV・Phase E/F Co-Refresh と組み合わせた超巨大モデル基盤です。

</details>

<details>
<summary><strong>計画（v0.7 以降）</strong></summary>

- **DeepSeek-V4.1 実機接続**：MLA 射影プロキシおよび `llama.cpp` 量子化カーネル直結による 256 GB 7 分割 GGUF のネイティブ PHOTON 推論。
- **`Inkling-2-Mini`・`Qwen3.8-Flash-Next` 実重みでの GPU ベンチマーク**：実モデル重みダウンロード環境（>20 GB VRAM またはオフロード）での end-to-end 計測とアダプタ公開。
- **GGUF 本体での MoE / Looped ネイティブ推論**：`PhotonGGUFEngine` のフォワード側での Top-K MoE ディスパッチおよびループ反復実行。

</details>

## ライセンス

[Lux (PHOTON-R) Noncommercial No-Fee License 1.2](LICENSE)（非商用・無償利用ライセンス）で公開しています。商用利用には別途事前の書面許諾が必要です。

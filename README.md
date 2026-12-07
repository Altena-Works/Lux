# Lux

**v0.3.0** · Python 3.10+ / PyTorch · [Noncommercial No-Fee License 1.2](LICENSE) · [変更履歴](CHANGELOG.md)

**Lux**（内部エンジン名 **PHOTON-R**）は、既存の学習済み Transformer / GGUF モデルに対し、**ベース重みを一切改変せず（100% 凍結）** に超長文向け階層型 KV 圧縮・動的 Raw 復元・静的 CUDAGraph デコードを導入する推論エンジンです。富士通の階層型アーキテクチャ PHOTON（`arXiv:2512.20687`）および `kmizu/photon-plugin` の設計を出発点とし、以下の数理・システム機構を統合しています。

- **512K で `283.6x`・1M で `321.9x` の階層型 KV 圧縮**：`Sched A` Semigroup Parent Compaction（$G \in \{16, 32\} \times C_b = 32$）と Exact Residual Parent Recomposition により、RTX 5070 Ti (16 GB) 上で `Qwen/Qwen3.5-4B` を **512K（`9.52 GB`）および 1M（`9.76 GB`）まで 100.0% 再現率で完走** させます。
- **1K〜1M 全域 `53〜56.6 tok/s` のフラットデコード**：Windows Zero-Triton 環境で全 32 層（24 Gated DeltaNet + 8 Full Attention）と `lm_head` を単一 `torch.cuda.CUDAGraph` へ取り込み、インプレース cuBLAS DeltaNet ステップと静的 BF16 GPU Arena により、512K で **`56.42 tok/s`**（v0.2 比 **5.06x**、Original Full-KV Eager 32K 比 **4.32x**）、1M で **`53.06 tok/s`** を達成しています。
- **長文読解の崩壊抑止（Phase D）と Zero-Breaker `0.0000%` 保証**：Dual-Slot Min-Entropy 分割・分離 DC 合成（$\Delta_{\text{DC}} \equiv 0$）・Post-RoPE 凸包 Zero-Breaker 制約（実アクティベーション 575,680 回監査で **違反 0 件**）に加え、2次 IDF 固有表現重み・非置換 2-Hop 拡張・Hybrid DeltaNet Co-Refresh を備えています。公式 `THUDM/LongBench` v1・v2 を含む 57 問評価で、**総合スコア `53.27`（Original Full-KV `54.58` の 97.6%、0/57 OOM）**、`LongBench-v2 Ultra`（80K〜144K、Original は 6/6 OOM）で **`66.7%`（KV `111.5x` 圧縮・`9.26 GB`）** を達成しました。

## アーキテクチャ概要

![Lux v0.3 アーキテクチャ概要](figures/measured/lux_v03_architecture.png)

## バージョン進化サマリー（RTX 5070 Ti 16 GB / Qwen3.5-4B）

| マイルストーン | 512K KV 圧縮率（常駐スロット/層） | 512K Peak VRAM | 512K Decode 速度 | 1M 完走・KV 圧縮率 | 主流 57 問 総合スコア |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Original Qwen3.5-4B (Full-KV)** | OOM (523,189) | >16.0 GB (OOM) | OOM | OOM | 54.58（7/57 OOM） |
| **Lux v0.1.0**（Dual-Slot 1/16） | 15.79x (33,134) | 12.83 GB | 5.85 tok/s | 未計測 | 19.15（0/57 OOM） |
| **Lux v0.2.0**（Contiguous GPU Arena） | 16.01x (32,681) | 12.71 GB | 11.15 tok/s | 未計測 | — |
| **Lux v0.3.0**（Semigroup + CUDAGraph + Phase D） | **283.6x (1,845)** | **9.52 GB** | **56.42 tok/s** | **321.9x (3,248 / 9.76 GB / 53.06 tok/s)** | **53.27（0/57 OOM）** |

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
# 対応モデルプロファイル一覧を表示します
lux info

# CPU のみでの end-to-end 校正＋推論動作確認（MiniQwen3.5）
lux benchmark-cpu --steps 12

# Mode 1: 未改造 GGUF をそのままリアルタイム PHOTON View として解析・マニフェスト出力します
lux gguf-view --gguf /path/to/model.gguf --manifest-out artifacts/runtime_manifest.json

# Mode 2: 校正済みアダプタを .photon-r.gguf サイドカーまたは単体更新 .gguf として出力します
lux gguf-convert --gguf /path/to/model.gguf --adapter artifacts/photon_r_qwen35_4b_v03.safetensors --mode sidecar --out model.photon-r.gguf
lux gguf-convert --gguf /path/to/model.gguf --adapter artifacts/photon_r_qwen35_4b_v03.safetensors --mode updated_gguf --out model_photon.gguf

# 実測 JSON から白背景 300 DPI の系統比較グラフおよびライトモード HTML レポートを生成します
lux dashboard --sweep-json figures/measured/qwen35_5070ti_raw_metrics.json --ultralong-json figures/measured/qwen35_5070ti_ultralong_raw.json --mainstream-json figures/measured/qwen35_5070ti_v03_mainstream_raw.json --out-dir figures/measured --prefix lux_qwen35_5070ti_v03
```

### 3. Python からの非破壊アタッチ

```python
from photon_r.gguf.engine import PhotonGGUFEngine
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r
from photon_r.torch_core.cuda_graph_decode import PhotonCUDAGraphDecoder

# 例 1: 未改造 GGUF をゼロ校正・リアルタイム PHOTON View として開きます
gguf_engine = PhotonGGUFEngine.open_realtime_view("/path/to/model.gguf")
photon_engine = gguf_engine.attach_to_model(model)

# 例 2: 任意の HF モデルに可逆アタッチし、終了後に元モジュールへ完全復元します
handle = attach_photon_r(model, adapters=adapters, freeze_base=True)
# ... Prefill 後、PhotonCUDAGraphDecoder で 1K〜1M フラットデコードを実行可能 ...
detach_photon_r(handle)
```

## 主な機能

状態の表記：印のない項目は現行のコードに実装済みです。**［実装中］**は一部接続が残っている状態、**［計画］**は未着手です。

- **ベース重み 100% 凍結の非破壊プロキシ (`retrofit/hf_proxy.py`)**：`q_proj / k_proj / v_proj / o_proj` を持つ標準 GQA/MHA モデルおよび `Qwen3.5` の Gated Full Attention（`q_proj -> (query, gate)` + `q_norm / k_norm` + 24 層 Gated DeltaNet 自動スキップ）を自動判別し、Global Full-Attention 層のみを可逆ラップします。
- **階層型 Semigroup Parent Compaction (`torch_core/semigroup_compactor.py`, `ragged_kv.py`)**：`Sched A`（層ごとのグルーピング $G \in \{16, 32\}$）により 512〜1,024 トークンを 2 スロットへ結合しつつ、昇格時には 4 種の残余エッジケース（$k_p \in \{0, 1..G-2, G-1, G\}$）を正確な位相中心 $\bar{p}_{\text{res}}$ で再合成し、総トークン質量保存を維持します。
- **Dual-Slot Min-Entropy 分割・分離 DC 合成・Zero-Breaker 保証 (`core/dual_slot.py`, `core/rope_dc.py`, `core/convex_guard.py`)**：相補質量保存（$m_1 + m_2 = C_b$）、Partial-RoPE / YaRN での DC 誤差厳密ゼロ（$\Delta_{\text{DC}} \equiv 0$）、および Post-RoPE 凸包制約による Breaker Spike 理論 0% 保証を備えています。
- **Windows Zero-Triton `torch.cuda.CUDAGraph` デコーダ (`torch_core/cuda_graph_decode.py`)**：`StaticDeltaNetCacheWrapper` とゼロ割り当て cuBLAS インプレース DeltaNet ステップ、静的 BF16 GPU Arena により、全 32 層＋`lm_head` を単一グラフ化して 1K〜1M 全域でフラットな生成速度を実現します。
- **Phase D 読解強化・分散クォータ復元 (`core/byte_engram.py`, `core/water_filling.py`, `torch_core/evidence_refresh.py`)**：64-bit UTF-8 Byte-Engram に 2 次 IDF 固有表現重み・非置換 2-Hop ブリッジ拡張・フラットクエリ大域頻度ブーストを統合し、Greedy NMS 分散クォータ水入れ法とパッセージ内ギャップ連結付き Hybrid DeltaNet Co-Refresh で複数値・複数文書タスクの読解精度を引き上げます。
- **Value-Weighted Stage-2 校正 (`retrofit/trainer.py`, `torch_core/adapter.py`)**：Far-Query Max-Head Salience 重み付け損失と非正 tier bias 制約（$\delta_\ell \le 0$）により、111,944 FP32 パラメータ（約 528 KB）の v0.3 アダプタ [photon_r_qwen35_4b_v03.safetensors](artifacts/photon_r_qwen35_4b_v03.safetensors) を約 19 秒で校正できます。
- **GGUF デュアルモード変換・解析基盤 (`gguf/codec.py`, `gguf/engine.py`)**：依存ゼロの GGUF v2/v3 リーダ／ライタを備え、Mode 1（リアルタイム PHOTON View + 因果 Welford `OnlineDCTracker`）および Mode 2（`.photon-r.gguf` サイドカー／単体更新 `.gguf`）に対応します。実物 `Qwen3.8-27B-UD-Q4_K_M.gguf` および `DeepSeek-V4.1-Flash-1017-abliterated-Mix-256G`（7 分割）での自動解析を確認済みです。
- **DeepSeek-V4.1 向け鳩の巣包除原理と NoPE DC シフト (`core/inclusion_exclusion.py`)**：$\tau_{\text{unpack}}=32$ による親・葉切替の包除原理減算および厳密不変（誤差 $< 10^{-12}$）な `attn_sink` NoPE DC シフトを実装済みです。
- **単一 GGUF のワンコマンド直接推論 CLI (`lux gguf-run`) ［実装中］**：Python API（`PhotonGGUFEngine.load_hf_gguf_engine`）は実装済みですが、CLI サブコマンド化および実物 GGUF での実推論検証は未完了です。
- **DeepSeek-V4.1 MLA 射影プロキシと `llama.cpp` 量子化カーネル直結 ［計画］**：4-plane KV 自動検出とマニフェスト出力（[deepseek_v41_photon_manifest.json](artifacts/deepseek_v41_photon_manifest.json)）までは完了していますが、HF 側 MLA 射影フックおよび `llama.cpp` C++ 側 KV キャッシュ差し替えは未着手です。
- **融合 QKV (`qkv_proj`)・他アーキテクチャへの実機展開 ［計画］**：現在は分離 4 射影（`q_proj, k_proj, v_proj, o_proj`）を前提としています。

## 実測ベンチマーク（RTX 5070 Ti 16 GB / Qwen3.5-4B）

2026-12-07 に **NVIDIA GeForce RTX 5070 Ti (16 GB)** 上で、`Qwen/Qwen3.5-4B`（BF16、ベース重み `9.08 GB`・100% 凍結、校正済みアダプタ [photon_r_qwen35_4b_v03.safetensors](artifacts/photon_r_qwen35_4b_v03.safetensors)）を用いて実測しました。

- **CUDAGraph 厳密等価性ゲート**：全 24 層 DeltaNet および全 8 層 GPU Arena の `data_ptr()` 完全不変（`ptrs_invariant = True`）、Eager との 32 ステップ比較で **`top1_match = 32/32`**。
- **v0.3 Zero-Breaker 実アクティベーション監査**（全 8 Full-Attention 層・合計 **575,680 回チェック**、[qwen35_5070ti_v03_zero_breaker_audit.json](figures/measured/qwen35_5070ti_v03_zero_breaker_audit.json)）：
  - Leaf Dual-Slot (`32 → 2` スロット・`16x`)：`526,336` チェック、**違反 0 件（`0.0000%`）**、`max_excess = -0.5365`、質量誤差 `3.81e-6`
  - Semigroup $G=16$ (`512 → 2` スロット・`256x`)：`32,896` チェック、**違反 0 件（`0.0000%`）**、`max_excess = -2.4002`、質量誤差 `6.10e-5`
  - Semigroup $G=32$ (`1,024 → 2` スロット・`512x`)：`16,448` チェック、**違反 0 件（`0.0000%`）**、`max_excess = -3.2311`、質量誤差 `6.10e-5`

### 1. 1K 〜 1M 系統的スケーリング比較（KV キャッシュ / Peak VRAM / CUDAGraph Decode / Prefill）

![Lux v0.3 vs Original Qwen3.5-4B 1K〜1M 系統的性能スケーリング（KVキャッシュ・Peak VRAM・Decode・Prefill/TTFT）](figures/measured/lux_qwen35_5070ti_v03_scaling_overview.png)

| 入力長（実トークン） | 方式 | OOM | バイリンガル再現率 | KV 常駐スロット（削減率） | Peak VRAM | Decode 速度 | TTFT | Prefill 実効速度 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1K** (1,164) | Original Full-KV | No | 100.0% | 1,212 (1.0x) | 8.85 GB | 20.81 tok/s | 1.44 s | 810 tok/s |
| **1K** (1,164) | **Lux v0.3** | No | **100.0%** | **399 (3.0x)** | 9.06 GB | **56.51 tok/s (2.72x)** | **0.48 s** | **2,417 tok/s** |
| **4K** (4,229) | Original Full-KV | No | 100.0% | 4,277 (1.0x) | 8.95 GB | 22.64 tok/s | 1.24 s | 3,412 tok/s |
| **4K** (4,229) | **Lux v0.3** | No | **100.0%** | **400 (10.7x)** | 9.33 GB | **56.65 tok/s (2.50x)** | 1.59 s | 2,653 tok/s |
| **16K** (16,517) | Original Full-KV | No | 100.0% | 16,565 (1.0x) | 9.79 GB | 19.07 tok/s | 3.74 s | 4,415 tok/s |
| **16K** (16,517) | **Lux v0.3** | No | **100.0%** | **433 (38.3x)** | **9.35 GB** | **56.58 tok/s (2.97x)** | 5.31 s | 3,108 tok/s |
| **32K** (32,951) | Original Full-KV | No | 100.0% | 32,999 (1.0x) | 11.44 GB | 13.09 tok/s | 7.91 s | 4,167 tok/s |
| **32K** (32,951) | **Lux v0.3** | No | **100.0%** | **497 (66.4x)** | **9.36 GB** | **56.55 tok/s (4.32x)** | 10.31 s | 3,195 tok/s |
| **64K** (65,409) | Original Full-KV | **OOM** | — | 65,409 (1.0x) | >16.0 GB | — | — | — |
| **64K** (65,409) | **Lux v0.3** | **No** | **100.0%** | **625 (104.7x)** | **9.36 GB** | **56.51 tok/s** | **20.81 s** | **3,143 tok/s** |
| **128K** (130,966) | Original Full-KV | **OOM** | — | 130,966 (1.0x) | >16.0 GB | — | — | — |
| **128K** (130,966) | **Lux v0.3** | **No** | **100.0%** | **792 (165.4x)** | **9.38 GB** | **56.27 tok/s** | **43.81 s** | **2,989 tok/s** |
| **256K** (262,008) | Original Full-KV | **OOM** | — | 262,008 (1.0x) | >16.0 GB | — | — | — |
| **256K** (262,008) | **Lux v0.3** | **No** | **100.0%** | **1,144 (229.1x)** | **9.41 GB** | **56.47 tok/s** | **85.23 s** | **3,074 tok/s** |
| **512K** (523,188) | Original Full-KV | **OOM** | — | 523,188 (1.0x) | >16.0 GB | — | — | — |
| **512K** (523,188) | **Lux v0.3** | **No** | **100.0%** | **1,845 (283.6x)** | **9.52 GB** | **56.42 tok/s** | **178.63 s** | **2,929 tok/s** |
| **1M** (1,045,458) | Original Full-KV | **OOM** | — | 1,045,458 (1.0x) | >16.0 GB | — | — | — |
| **1M** (1,045,458) | **Lux v0.3** | **No** | **100.0%** | **3,248 (321.9x)** | **9.76 GB** | **53.06 tok/s** | **373.66 s** | **2,798 tok/s** |

### 2. 主流・実務 57 問ベンチマーク（公式 LongBench v1 / v2 + RULER 準拠 32K）

![Lux v0.3 vs Original Qwen3.5-4B 主流 57 問品質比較（LongBench v1 / LongBench v2 / RULER 準拠 32K）](figures/measured/qwen35_5070ti_v03_mainstream_quality.png)

![Lux v0.3 vs Original Qwen3.5-4B 主流ベンチマーク常駐 KV スロット比較](figures/measured/qwen35_5070ti_v03_mainstream_efficiency.png)

| 評価グループ（問数） | データ出所 | 指標 | Original Full-KV (16 GB) | Lux v0.1 | **Lux v0.3 (Phase D)** | Lux KV 削減率（常駐スロット） |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| **LongBench v1: HotpotQA** (6) | 公式 `THUDM/LongBench` | F1 | 83.3 | 19.6 | **45.4** | 5.3x (1,741) |
| **LongBench v1: 2WikiMQA** (6) | 公式 `THUDM/LongBench` | F1 | 54.2 | 12.1 | **38.6** | 5.1x (1,823) |
| **LongBench v1: MultiFieldQA** (6) | 公式 `THUDM/LongBench` | F1 | 55.0 | 26.8 | **44.9** | 3.7x (2,209) |
| **LongBench v1: RepoBench-P** (6) | 公式 `THUDM/LongBench` | Sim | 58.0 | 13.2 | **50.8** | 5.0x (1,954) |
| **LongBench v1: GovReport** (6) | 公式 `THUDM/LongBench` | ROUGE-L | 12.0 | 11.4 | **11.3** | 2.2x (3,398) |
| **LongBench v2 Std** 12K–58K (12) | 公式 `THUDM/LongBench-v2` | 4択 Acc | 33.3 (1/12 OOM) | 16.7 | **25.0** | 20.6x (1,422) |
| **LongBench v2 Ultra** 80K–144K (6) | 公式 `THUDM/LongBench-v2` | 4択 Acc | **0.0 (6/6 OOM)** | 16.7 | **66.7** (4/6 正答) | **111.5x (1,045 / 9.26 GB)** |
| **RULER\* 32K: VT** (3) | \*RULER 仕様ローカル再現 | Acc | 50.0 | 50.0 | **50.0** | 34.9x (946) |
| **RULER\* 32K: NIAH-MV** (3) | \*RULER 仕様ローカル再現 | Acc | 100.0 | 25.0 | **100.0** | 34.9x (948) |
| **RULER\* 32K: FWE** (3) | \*RULER 仕様ローカル再現 | Acc | 100.0 | 0.0 | **100.0** | 36.5x (1,003) |
| **10 グループ非加重平均** (57) | — | — | **54.58** (7/57 OOM) | 19.15 | **53.27** (0/57 OOM) | — |

### 3. 16K 4-Arm 品質・アブレーション比較（動的 Raw 復元の必要性）

![16K 4-Arm 品質比較（Original Full-KV / Lux PHOTON-R / Compressed-Only / Naive 1/16）](figures/measured/qwen35_5070ti_quality.png)

| 方式 | Single Needle (EN+JP) | Multi-Needle (4項目) | Multi-Hop (2-Hop) | Global Summary (5項目) | 平均スコア | 常駐 KV スロット（削減率） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original Qwen3.5-4B (Full-KV)** | 100.0% | 75.0% | 100.0% | 100.0% | **93.8%** | 16,620.6 (1.00x) |
| **Lux / PHOTON-R（動的復元あり）** | **100.0%** | **75.0%** | **100.0%** | **80.0%** | **88.8%** | **2,464.7 (6.74x)** |
| PHOTON-R（Compressed-Only / 復元なし） | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 2,199.7 (7.56x) |
| Naive 1/16 KV 圧縮 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1,170.9 (14.19x) |

**測定結果を読む際の注意点（正直な限界）**
- **圧縮単体（復元なし）での崩壊**：上記アブレーションの通り、動的 Raw 復元を切った `Compressed-Only` は **0.0%** になります。Lux の読解性能は「圧縮 KV による大域走査＋Zero-Breaker 保証＋動的 Raw 復元および Hybrid DeltaNet Co-Refresh」の組み合わせによって成り立っています。
- **複数文書マルチホップ QA の残差**：`LongBench v1` の `HotpotQA`（`45.4` vs Full-KV `83.3`）や `2WikiMQA`（`38.6` vs `54.2`）では v0.1 比で大幅に改善したものの、質問文に表出しない間接 2-Hop 根拠文書を 100% 捕捉するには至っておらず、Full-KV との差が残っています。
- **データ出所の区別**：`LongBench v1`（30 問）および `LongBench v2`（18 問）は HuggingFace の公開実データをそのまま使用していますが、`RULER* 32K`（9 問）は NVIDIA RULER のタスク仕様に沿ってローカルで手続き生成した再現ハーネス（[run_qwen35_mainstream_bench_5070ti.py](scripts/run_qwen35_mainstream_bench_5070ti.py)）での計測です。また、1K〜1M の `100.0%` 再現率は英日 2 件の固有値抽出課題（合成 NIAH）での結果です。
- **Prefill / TTFT の律速**：Windows 環境で `causal-conv1d` / `flash-linear-attention` が利用できないため、`Qwen3.5-4B` の 24 層 Gated DeltaNet が純 PyTorch フォールバックで動作しています。Decode は CUDAGraph＋インプレース cuBLAS で `56.6 tok/s` まで高速化しましたが、Prefill（`~2,930 tok/s`）は DeltaNet の純 PyTorch チャンク処理が律速となっています。
- **実測対象モデル**：v0.3.0 時点で GPU 実測が完了しているモデルは `Qwen/Qwen3.5-4B` のみです。

## 開発と検証

CPU のみで全 30 件の単体・結合テスト（Semigroup 256x/512x 結合、残余親 4 エッジケース、Zero-Breaker、Phase D 2次 IDF・2-Hop・ギャップ連結、鳩の巣包除原理、T2MLR、投機的ロールバック、GGUF ラウンドトリップ、ライトモードグラフ生成）を実行できます。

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
- **64-bit UTF-8 Byte-Engram + 劣モジュラ分散クォータ水入れ法 + Hybrid Co-Refresh**：トークナイザ非依存のローリングハッシュ索引、2次 IDF・非置換 2-Hop 拡張、Greedy NMS 分散配分、およびハイブリッド層の状態再同期を統合した動的復元機構です。
- **Sinkhorn-Knopp 二重確率行列による T2MLR 中間層ブリッジ**：スペクトルノルム $\|M_t\|_2 \le 1$ を保つ安定した複数ストリーム中間層接続です。
- **Sparse `index_topk` と PHOTON 背景の鳩の巣包除原理合成**：DeepSeek-V4.1 の疎インデクサと圧縮背景の二重計上を防ぐ包除原理減算および `attn_sink` NoPE DC シフトです。

</details>

<details>
<summary><strong>計画（v0.4 以降）</strong></summary>

- **質問通過後 Semantic MaxSim 第 2 段 Co-Refresh と公式 `NVIDIA/RULER` 統合**：`HotpotQA` / `2WikiMQA` のさらなる Full-KV 肉薄と、公式 `NVIDIA/RULER` ジェネレータ準拠スイートの追加。
- **DeepSeek-V4.1 実機接続**：MLA 射影プロキシおよび `llama.cpp` 量子化カーネル直結による 256 GB 7 分割 GGUF のネイティブ PHOTON 推論。
- **融合 QKV (`qkv_proj`)・他アーキテクチャ実測**：Llama / Mistral / Gemma / Phi 系およびカスタム Attention 層への拡張と実機検証。

</details>

## ライセンス

[Lux (PHOTON-R) Noncommercial No-Fee License 1.2](LICENSE)（非商用・無償利用ライセンス）で公開しています。商用利用には別途事前の書面許諾が必要です。

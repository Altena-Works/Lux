<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/lux_banner_dark.svg">
    <img src="figures/lux_banner_light.svg" alt="Lux — キューブエンブレムとワードマーク" width="760" height="252">
  </picture>
</p>

<p align="center">
  <a href="CHANGELOG.md"><img alt="Version v0.7.0 PHOTON-R" src="https://img.shields.io/badge/v0.7.0-PHOTON--R-7A6546?style=for-the-badge&labelColor=1A1714"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-7A6546?style=for-the-badge&labelColor=1A1714&logo=python&logoColor=F7EED4">
  <img alt="PyTorch CUDA / CPU" src="https://img.shields.io/badge/PyTorch-CUDA%20%2F%20CPU-7A6546?style=for-the-badge&labelColor=1A1714&logo=pytorch&logoColor=F7EED4">
  <a href="LICENSE"><img alt="License Noncommercial 1.2" src="https://img.shields.io/badge/License-Noncommercial%201.2-7A6546?style=for-the-badge&labelColor=1A1714"></a>
  <a href="docs/architecture_and_internals.md"><img alt="Docs Guide" src="https://img.shields.io/badge/Docs-Guide-7A6546?style=for-the-badge&labelColor=1A1714&logo=readthedocs&logoColor=F7EED4"></a>
  <a href="https://github.com/Altena-Works/Lux/commits/main"><img alt="Last commit" src="https://img.shields.io/github/last-commit/Altena-Works/Lux/main?style=for-the-badge&labelColor=1A1714&color=7A6546"></a>
  <a href="https://github.com/sponsors/4ltena"><img alt="Sponsor 4ltena" src="https://img.shields.io/badge/Sponsor-4ltena-7A6546?style=for-the-badge&labelColor=1A1714&logo=githubsponsors&logoColor=F7EED4"></a>
</p>

<p align="center">
  <strong>非破壊・超長文 KV 圧縮エンジン · CPU 既定 / CUDA 対応</strong> · <a href="CHANGELOG.md">変更履歴</a><br>
  <sub>現在の <code>v0.x</code> はアーキテクチャ検討段階のため Python で実装しています。基本方針が固まった <code>v1.0</code> では、マルチプラットフォーム対応とより効率的・安全な動作に向けて推論ランタイムを Rust で書き換える予定です。</sub>
</p>

Lux（内部エンジン名 PHOTON-R）は、既存の学習済み Transformer や GGUF モデルに対し、ベース重みを一切改変せず（100% 凍結）に階層型 KV 圧縮・動的 Raw 復元・高速 CUDAGraph デコードを導入する推論エンジンです。富士通の階層型アーキテクチャ PHOTON（`arXiv:2512.20687`）および `kmizu/photon-plugin` の設計を出発点としています。

- 長文読解（公式 LongBench 含む 57 問）：公開読解 6 群平均 `50.21`（Original Full-KV 比 `101.8%`）、総合 `62.35`（OOM 0 件）を達成しています。ライブ `k8v4` 併用でも `HotpotQA 83.3` / `MultiFieldQA 52.9` / `LBv2 Ultra 83.3%` を回帰ゼロで維持します。
- 超長文スケーリング（RTX 5070 Ti 16 GB / `Qwen3.5-4B`）：512K を `9.43 GB`・`59.8 tok/s`、1M を `9.59 GB`・`57.1 tok/s`（GPU 常駐 KV `313.2x` 圧縮）で完走します。さらにライブ `k8v4` バッキングにより 256K の CPU RAM を `8.13 → 3.31 GB`（`2.46x`）へ削減し、32K〜256K のバイリンガル再現率 `100%` を確認済みです。
- 新世代アーキテクチャ対応：ネイティブ HF クラスの Looped Transformer（`Inkling-2-Mini`、誤差 `1.19e-07`）、Sparse MoE（`Qwen3.8-Flash-Next`）、および **DeepSeek MLA（V2/V3/V4.1、無圧縮誤差 `< 1e-5`）** に対応しています。
- 省メモリ Prefill・蒸留・超巨大モデル対応：PR #12 着想の `lm_head` スキップ（`+7.6%` / `-69 MB`）、KV-Aware Stage-2 蒸留（`15.1 s` で Top-256 KL `-90.5%`・Zero-Breaker `0%`）、Strata KVA（`+25.3%`）、およびマルチシャード GGUF / 分割 HF Safetensors に対応しています。

モジュールごとの実装詳細と参考文献は [docs/architecture_and_internals.md](docs/architecture_and_internals.md) に、全実測表と監査ログは [docs/benchmarks.md](docs/benchmarks.md) にまとめています。

## アーキテクチャ概要

![Lux v0.7 バージョン色分けアーキテクチャ・進化マップ](figures/measured/lux_v07_architecture.png)

<details>
<summary>過去バージョン（Lux v0.6 / v0.5 / v0.4 / v0.3）アーキテクチャ図との比較</summary>

![Lux v0.6 バージョン色分けアーキテクチャ・進化マップ](figures/measured/lux_v06_architecture.png)

![Lux v0.5 バージョン色分けアーキテクチャ・進化マップ](figures/measured/lux_v05_architecture.png)

![Lux v0.4 アーキテクチャ概要](figures/measured/lux_v04_architecture.png)

![Lux v0.3 アーキテクチャ概要](figures/measured/lux_v03_architecture.png)

</details>

## 導入と利用方法

> [!WARNING]
> CLI の既定デバイスは CPU です。GPU ベンチマークスクリプトを実行する際は、他タスクと GPU が競合しないよう `CUDA_VISIBLE_DEVICES` で対象デバイスを明示してください。

### 1. ソースからのインストール

Python 3.10 以上と仮想環境を用意したうえでインストールします。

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

インストール後は `lux`（別名 `photon-r`）コマンドを利用できます。

```sh
# 対応モデルプロファイル一覧を表示します
lux info

# CPU のみでの end-to-end 校正＋推論動作確認（MiniQwen3.5）
lux benchmark-cpu --steps 12

# Mode 1: 未改造 GGUF（単体・分割シャード・シャードディレクトリ対応）を解析しマニフェストを出力します
lux gguf-view --gguf /path/to/model-dir-or-shard.gguf --manifest-out artifacts/runtime_manifest.json

# Mode 2: 校正済みアダプタをサイドカーまたは単体更新 .gguf として出力します（--force-fresh で再利用を抑止）
lux gguf-convert --gguf /path/to/model.gguf --adapter artifacts/photon_r_qwen35_4b_v04.safetensors --mode sidecar --out model.photon-r.gguf --force-fresh
lux gguf-convert --gguf /path/to/model.gguf --adapter artifacts/photon_r_qwen35_4b_v04.safetensors --mode updated_gguf --out model_photon.gguf

# 超巨大モデル向け VRAM / RAM / NVMe 階層設計を自動算出します
lux giant-plan --model deepseek-v41 --vram-gb 16 --ram-gb 64
lux giant-plan --model qwen38-fn --vram-gb 16 --ram-gb 64

# GGUF または分割 HF Safetensors ディレクトリからの推論（既定は CPU 安全実行、GPU 利用時は --device cuda --confirm-gpu を明示）
lux gguf-run --gguf /path/to/model-or-hf-dir --backing-format k8v4 --async-prefetch --prompt "長い文脈..." --query "質問" --max-new-tokens 64

# 実測 JSON から白背景 300 DPI の比較グラフとライトモード HTML レポートを生成します
lux dashboard --sweep-json figures/measured/qwen35_5070ti_v04_sweep_compat.json --ultralong-json figures/measured/qwen35_5070ti_v04_scaling_rows.json --mainstream-json figures/measured/qwen35_5070ti_v05_mainstream_raw.json --out-dir figures/measured --prefix lux_qwen35_5070ti_v05
```

### 3. Python からの非破壊アタッチ

```python
from photon_r.gguf.engine import PhotonGGUFEngine
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill

# 例 1: 未改造 GGUF（単体・分割シャード・Looped / MoE 含む）をリアルタイム PHOTON View として開きます
gguf_engine = PhotonGGUFEngine.open_realtime_view("/path/to/model-or-shard.gguf")
photon_engine = gguf_engine.attach_to_model(model)

# 例 2: 任意の HF モデルに可逆アタッチし、高速 Prefill と CUDAGraph Decode を実行します
handle = attach_photon_r(model, adapters=adapters, freeze_base=True)
with fast_deltanet_prefill():
    # チャンク Prefill + Phase E/F Co-Refresh 後、PhotonCUDAGraphDecoder でデコードします
    pass
detach_photon_r(handle)
```

## 実測ベンチマーク概要（RTX 5070 Ti 16 GB / Qwen3.5-4B）

2026-12-07 に NVIDIA GeForce RTX 5070 Ti (16 GB) 上で `Qwen/Qwen3.5-4B`（BF16、ベース重み `9.08 GB`・100% 凍結）を用いて計測しました。全条件の数値表、16K アブレーション、および 575,680 回の Zero-Breaker 監査ログは [docs/benchmarks.md](docs/benchmarks.md) に掲載しています。

### バージョン進化サマリー

| バージョン | 512K KV 圧縮率（Peak VRAM） | 512K Decode / TTFT | 1M 完走（圧縮率 / VRAM / Decode / TTFT） | 公開読解 6 群平均（非 OOM） | 主流 57 問 総合 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Original Qwen3.5-4B (Full-KV) | OOM (>16.0 GB) | OOM | OOM | 49.31 | 54.58（7/57 OOM） |
| Lux v0.1.0（Dual-Slot 1/16） | 15.79x (12.83 GB) | 5.85 tok/s / 406.2 s | 未計測 | 17.64 | 19.15（0/57 OOM） |
| Lux v0.2.0（GPU Arena） | 16.01x (12.71 GB) | 11.15 tok/s / 329.5 s | 未計測 | — | — |
| Lux v0.3.0（Semigroup + CG + Phase D） | 283.6x (9.52 GB) | 56.42 tok/s / 178.6 s | 321.9x / 9.76 GB / 53.06 tok/s / 373.7 s | 36.00 | 53.27（0/57 OOM） |
| Lux v0.4.0（Phase E + Fast Prefill + Looped/MoE） | 283.6x (9.43 GB) | 59.81 tok/s / 148.7 s | 313.2x / 9.59 GB / 57.07 tok/s / 312.7 s | 47.80（97.0%） | 60.91（0/57 OOM） |
| Lux v0.5.0（Phase F + ネイティブ HF Looped/MoE） | 283.6x (9.43 GB) | 59.81 tok/s / 148.7 s | 313.2x / 9.59 GB / 57.07 tok/s / 312.7 s | 50.21（101.8%） | 62.35（0/57 OOM） |
| Lux v0.6.0 / v0.6.1（Ultra-Giant / Strata + シャード対応） | 283.6x + k8v4 2.46x | KVA +25.3% · ターン 113x | 313.2x / 9.59 GB / 57.07 tok/s / 312.7 s | 50.21（101.8%） | 62.35（0/57 OOM） |
| Lux v0.7.0（PR #12 + ライブ k8v4 + Stage-2 + Phase G + MLA） | 283.6x + ライブ k8v4 2.46x | Prefill +7.6% · Stage-2 15s | 313.2x / 9.59 GB / 57.07 tok/s / 312.7 s | 50.21（回帰ゼロ） | 62.35（LBv2 Ultra 83.3%） |

### 主な実測グラフ

![Lux v0.7.0 RTX 5070 Ti 統合実測（PR #12 / Live k8v4 / Stage-2 / LongBench）](figures/measured/lux_v07_benchmark_5070ti.png)

![Lux v0.4 vs Original Qwen3.5-4B 1K〜1M 系統的性能スケーリング](figures/measured/lux_qwen35_5070ti_v04_scaling_overview.png)

![Lux v0.5 vs Original Qwen3.5-4B 主流 57 問品質比較（3 軸公正比較）](figures/measured/qwen35_5070ti_v05_mainstream_quality.png)

![Lux v0.3 → v0.4 → v0.5 公開読解スコア推移](figures/measured/lux_v05_reading_progression.png)

![Lux v0.6 Strata / Sync-Strata / ExStrata 実測（RTX 5070 Ti）](figures/measured/lux_v06_strata_essences_5070ti.png)

### 測定結果を読む際の注意点

動的 Raw 復元を無効にした圧縮単体（`Compressed-Only`）では 16K 品質評価が `0.0%` に低下するため、Lux の読解性能は圧縮 KV の大域走査・Zero-Breaker 保証・動的 Raw 復元（CPU 側 `k8v4` バッキング併用）と Clean-State Co-Refresh の組み合わせによって成り立っています。したがって `313.2x` は GPU 常駐 KV スロットの削減率であり、論文（`arXiv:2512.20687`）の 118B 事前学習モデルによるスループット倍率とは前提が異なります（実測の単流 Decode 高速化は `32K` で `4.60x`）。公開読解 6 群平均は `50.21`（Full-KV 比 `101.8%`）に達していますが、12K–58K の 4 択推論である `LongBench v2 Std`（`25.0` vs Full-KV `33.3`）には引き続き改善余地が残っています。

`LongBench v1`（30 問）と `LongBench v2`（18 問）は HuggingFace の公開データをそのまま使用しています。一方、`*RULER-Style 32K`（9 問）と純粋 Zipf 32K（6 問）は NVIDIA RULER の仕様に沿ってローカルで生成した再現ハーネスでの計測であり、1K〜1M および `k8v4` 32K〜256K の `100.0%` 再現率は英日 2 件の抽出課題での結果です。GPU 実機での大規模ベンチマーク完了モデルは `Qwen/Qwen3.5-4B` であり、`Inkling-2-Mini`・`Qwen3.8-Flash-Next`・DeepSeek MLA（CPU テストで無圧縮厳密一致検証済み）および `DeepSeek-V4.1-Flash`（7 分割 322.59 GB GGUF 解析検証済み）の配布実重みでの GPU 実測は未実施です。

## 開発と検証

CPU のみで全 52 件の単体・結合テスト（PR #12 `lm_head` スキップ、KV-Aware Salience ＆ Stage-2 蒸留、Phase G MCQ、DeepSeek MLA、シャード GGUF / HF Safetensors、ライブ `k8v4` Backing、`photon_r.giant`、実 HF クラス厳密一致、Phase F、Semigroup 512x、Zero-Breaker 等）を実行できます。検証項目の詳細は [docs/architecture_and_internals.md](docs/architecture_and_internals.md#テストと検証範囲) にまとめています。

```sh
# Windows PowerShell (GPU に一切触れずに検証します)
$env:CUDA_VISIBLE_DEVICES=""
pytest tests -q
```

## 詳細ドキュメント

- [アーキテクチャと詳細実装・参考文献](docs/architecture_and_internals.md)：各モジュールの仕組み、対応状況、テスト範囲、参考文献をまとめています。
- [実測ベンチマーク詳細](docs/benchmarks.md)：1K〜1M 全条件表、主流 57 問の個別スコア、16K アブレーション、575,680 回 Zero-Breaker 監査ログを掲載しています。
- [変更履歴](CHANGELOG.md)：v0.1.0 から v0.7.0 までの機能追加と実測値の推移を記録しています。

## ライセンス

[Lux (PHOTON-R) Noncommercial No-Fee License 1.2](LICENSE)（非商用・無償利用ライセンス）で公開しています。商用利用には別途事前の書面許諾が必要です。

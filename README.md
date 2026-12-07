# Lux

**v0.1.0** · Python 3.10+ / PyTorch · MIT License · [変更履歴](CHANGELOG.md)

**Lux**（内部エンジン名 **PHOTON-R**）は、既存の凍結済み Transformer / GGUF モデルに対し、ベース重みを一切改変せず（100% 凍結）に階層型 KV 圧縮と動的 Raw 復元を導入する長文推論エンジンです。富士通の階層型アーキテクチャ PHOTON（`arXiv:2512.20687`）および `kmizu/photon-plugin` の設計を出発点とし、Dual-Slot Min-Entropy 分割・Partial-RoPE 相対位相圧縮・分離 DC 合成（$\Delta_{\text{DC}} \equiv 0$）・Post-RoPE 凸包 Zero-Breaker 保証・64-bit UTF-8 Byte-Engram・KKT 水入れ法による VRAM 予算配分を統合しています。

- **v0.1.0 の提供範囲**：PyTorch ベースの非破壊推論エンジン本体、校正ツール、GGUF デュアルモード（Mode 1 リアルタイム View / Mode 2 サイドカー・単体更新 GGUF 変換）、および RTX 5070 Ti (16 GB) 上での `Qwen/Qwen3.5-4B` 実測スクリプト群を収録しています。
- **v0.1.0 の内容と状態**：完了した機能に加えて、実装中および計画中の項目を「主な機能」に明記しています。実装中・計画中の項目は現時点では利用できません。

## 導入と利用方法

> [!WARNING]
> CLI の既定デバイスは **CPU** です。GPU を使用するベンチマークスクリプトを実行する際は、他タスクと GPU が競合しないよう `CUDA_VISIBLE_DEVICES` で対象デバイスを明示してください。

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

インストール後は `lux`（別名 `photon-r`）コマンドを利用できます。

```sh
# 対応モデルプロファイル一覧を表示
lux info

# CPU のみでの end-to-end 校正＋推論動作確認（MiniQwen3.5）
lux benchmark-cpu --steps 12

# Mode 1: 未改造 GGUF をそのままリアルタイム PHOTON View として解析・マニフェスト出力
lux gguf-view --gguf /path/to/model.gguf --manifest-out artifacts/runtime_manifest.json

# Mode 2: 校正済みアダプタを .photon-r.gguf サイドカーまたは単体更新 .gguf として出力
lux gguf-convert --gguf /path/to/model.gguf --adapter artifacts/photon_r_qwen35_4b.safetensors --mode sidecar --out model.photon-r.gguf
lux gguf-convert --gguf /path/to/model.gguf --adapter artifacts/photon_r_qwen35_4b.safetensors --mode updated_gguf --out model_photon.gguf

# 実測 JSON から白背景 300 DPI の系統比較グラフおよびライトモード HTML レポートを生成
lux dashboard --sweep-json figures/measured/qwen35_5070ti_raw_metrics.json --ultralong-json figures/measured/qwen35_5070ti_ultralong_raw.json --out-dir figures/measured --prefix lux_qwen35_5070ti
```

### 3. Python からの非破壊アタッチ

```python
from photon_r.gguf.engine import PhotonGGUFEngine
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r

# 例 1: 未改造 GGUF をゼロ校正・リアルタイム PHOTON View として開く
gguf_engine = PhotonGGUFEngine.open_realtime_view("/path/to/model.gguf")
# ロード済み PyTorch/HF モデルに OnlineDCTracker ごと接続
photon_engine = gguf_engine.attach_to_model(model)

# 例 2: 任意の HF モデルに可逆アタッチし、終了後に元モジュールへ完全復元する
handle = attach_photon_r(model, adapters=adapters, freeze_base=True)
# ... 推論 ...
detach_photon_r(handle)
```

## 主な機能

状態の表記：印のない項目は現行のコードに入っています。**［実装中］**は一部接続が残っている状態、**［計画］**は未着手です。

- **ベース重み 100% 凍結の非破壊プロキシ (`retrofit/hf_proxy.py`)**：`q_proj / k_proj / v_proj / o_proj` を持つ標準 GQA/MHA モデルおよび `Qwen3.5` の Gated Full Attention（`q_proj -> (query, gate)` + `q_norm / k_norm` + 24 層 Gated DeltaNet 自動スキップ）を自動判別し、Global Full-Attention 層のみを可逆ラップします。
- **Dual-Slot Min-Entropy 分割と Zero-Breaker 保証 (`core/dual_slot.py`, `core/convex_guard.py`)**：1 ブロックを 2 スロットへ相補質量保存（$m_1 + m_2 = C_b$）で圧縮し、Post-RoPE 凸包制約により圧縮キーが元の生キーの最大ロジットを超過する Breaker Spike を理論上 0% に抑えます。
- **Partial-RoPE / YaRN 相対位相圧縮と分離 DC 合成 (`core/rope_dc.py`, `torch_core/rope_ops.py`)**：高周波エイリアシング帯域をブロック中心相対位相で圧縮し、静的 DC 成分 $\mu_K$ に正確な回転平均フィルタ $\Psi_b$ を適用することで DC 誤差を厳密ゼロ（$\Delta_{\text{DC}} \equiv 0$）とします。
- **2D Ragged KV ページテーブルと動的復元 (`torch_core/ragged_kv.py`, `core/byte_engram.py`, `core/water_filling.py`)**：64-bit Page Descriptor で Tier-0 (Raw) / Tier-2 (Dual-Slot 圧縮) / BF16 CPU 退避を管理し、64-bit UTF-8 Byte-Engram と Semantic MaxSim の 2 経路スコアから KKT 水入れ法で必要ブロックのみを Tier-0 へ動的昇格します。
- **Stage-1 / Stage-2 軽量校正 (`retrofit/trainer.py`)**：Pre-RoPE 統計収集と WSD スケジュールにより、111,944 FP32 パラメータ（約 528 KB）の軽量アダプタを `safetensors` 形式で保存・読込できます。
- **GGUF デュアルモード変換・解析基盤 (`gguf/codec.py`, `gguf/engine.py`)**：依存ゼロの GGUF v2/v3 リーダ／ライタを備え、Mode 1（リアルタイム PHOTON View + 因果 Welford `OnlineDCTracker`）および Mode 2（`.photon-r.gguf` サイドカー／元量子化重み保持の単体更新 `.gguf`）の両方に対応します。実物 `Qwen3.8-27B-UD-Q4_K_M.gguf` および `DeepSeek-V4.1-Flash-1017-abliterated-Mix-256G`（7 分割）での自動解析とマニフェスト生成を確認済みです。
- **T2MLR 中間層ブリッジと投機的デコード (`core/t2mlr.py`, `torch_core/t2mlr_torch.py`, `torch_core/phrase_drafter.py`)**：Sinkhorn-Knopp 二重確率行列による中間層ブリッジおよびロールバック対応フレーズドラフタを実装し、CPU 単体・結合テストを通過しています（GPU 長文ベンチでは KV 圧縮単独の効果を切り分けるため既定オフにしています）。
- **単一 GGUF のワンコマンド直接推論 CLI (`lux gguf-run`) ［実装中］**：Python API（`PhotonGGUFEngine.load_hf_gguf_engine`）は実装済みですが、CLI サブコマンド化および実物 GGUF での実推論検証は未完了です。
- **DeepSeek-V4.1 MLA 射影プロキシと `llama.cpp` 量子化カーネル直結 ［計画］**：64-head 同時 Zero-Breaker (`convex_guard.py`)・`index_topk` 包除原理合成 (`inclusion_exclusion.py`)・4-plane KV 自動検出（`kv_source_layers=[2, 8, 14, 20]`、128K KV `0.562 GB -> 0.037 GB`）とマニフェスト出力（[deepseek_v41_photon_manifest.json](artifacts/deepseek_v41_photon_manifest.json)）までは完了しています。`kv_a_proj_with_mqa` / `kv_b_proj` の HF 射影フックおよび `llama.cpp` C++ 側 KV キャッシュ差し替えパッチは未着手です。
- **融合 QKV (`qkv_proj`)・非標準 Attention 層への拡張 ［計画］**：現在は分離 4 射影（`q_proj, k_proj, v_proj, o_proj`）を前提としています。

> [!NOTE]
> **モデル対応状況の概要**
> - **動作確認済み（実機 GPU 実測）**：`Qwen/Qwen3.5-4B`（Hybrid 32 層：24 Gated DeltaNet + 8 Gated Full Attention）。
> - **GGUF 自動解析確認済み**：`Qwen3.8-27B-UD-Q4_K_M.gguf`、`DeepSeek-V4.1-Flash-1017-abliterated-Mix-256G`。
> - **標準構造での自動適用対象**：Llama / Mistral / Gemma / Qwen2・3 系など、標準 `q_proj / k_proj / v_proj / o_proj` + RoPE（または Hybrid）構造を持つ Transformer。

## 実測ベンチマーク（RTX 5070 Ti 16 GB / Qwen3.5-4B）

2026-12-07 に **NVIDIA GeForce RTX 5070 Ti (16 GB)** 上で、`Qwen/Qwen3.5-4B`（BF16、ベース重み `9.08 GB`・100% 凍結、校正済みアダプタ [photon_r_qwen35_4b.safetensors](artifacts/photon_r_qwen35_4b.safetensors)）を用いて、Original Full-KV と Lux (PHOTON-R) を同一ハードウェア上で実測比較しました。

- **健全性検証**：Raw PHOTON-R vs Original `Qwen3.5-4B` — `top1_match = True`、`max_logit_diff = 0.375`（BF16）。
- **Zero-Breaker 実アクティベーション監査**（8,192 回チェック）：**Breaker Spike 違反率 = `0.0000%`**（違反 0 件、`max_excess = -0.150049`）。

### 1. 系統的スケーリング比較（16K 〜 512K：KVキャッシュ / Peak VRAM / Decode / Prefill・TTFT）

![Lux (PHOTON-R) vs Original Qwen3.5-4B 16K〜512K 系統的性能スケーリング（KVキャッシュ・Peak VRAM・Decode・Prefill/TTFT）](figures/measured/lux_qwen35_5070ti_scaling_overview.png)

| 入力長（実トークン） | 方式 | OOM | KV 常駐スロット（削減率） | Peak VRAM | Decode 速度 | TTFT（最初の出力） | Prefill 実効速度 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **16K** (16,463) | Original Full-KV | No | 16,471 (1.00x) | 10.92 GB | 20.25 tok/s | 3.92 s | 4,202 tok/s |
| **16K** (16,463) | **Lux (PHOTON-R)** | No | **2,261 (7.28x)** | **9.90 GB** | 6.78 tok/s | 5.93 s | 2,777 tok/s |
| **32K** (32,839) | Original Full-KV | No | 32,847 (1.00x) | 11.42 GB | 12.67 tok/s | 9.05 s | 3,628 tok/s |
| **32K** (32,839) | **Lux (PHOTON-R)** | No | **4,301 (7.64x)** | **10.18 GB** | 4.03 tok/s | 13.09 s | 2,509 tok/s |
| **64K** (65,357) | Original Full-KV | No | 65,365 (1.00x) | 14.87 GB | 0.57 tok/s | 22.99 s | 2,842 tok/s |
| **64K** (65,357) | **Lux (PHOTON-R)** | No | **8,371 (7.81x)** | **11.01 GB** | **2.30 tok/s (4.07x)** | 40.07 s | 1,631 tok/s |
| **128K** (130,964) | Original Full-KV | **OOM** | 130,964 (1.00x) | 16.00 GB | — | — | — |
| **128K** (130,964) | **Lux (PHOTON-R)** | **No** | **8,620 (15.19x)** | **9.91 GB** | **9.16 tok/s** | **49.9 s** | **2,625 tok/s** |
| **256K** (262,010) | Original Full-KV | **OOM** | 262,010 (1.00x) | 16.00 GB | — | — | — |
| **256K** (262,010) | **Lux (PHOTON-R)** | **No** | **16,845 (15.55x)** | **10.88 GB** | **9.03 tok/s** | **157.6 s** | **1,662 tok/s** |
| **512K** (523,189) | Original Full-KV | **OOM** | 523,189 (1.00x) | 16.00 GB | — | — | — |
| **512K** (523,189) | **Lux (PHOTON-R)** | **No** | **33,134 (15.79x)** | **12.83 GB** | **5.85 tok/s** | **406.2 s** | **1,288 tok/s** |

### 2. 16K 4-Arm 品質・アブレーション比較

![16K 4-Arm 品質比較（Original Full-KV / Lux PHOTON-R / Compressed-Only / Naive 1/16）](figures/measured/qwen35_5070ti_quality.png)

| 方式 | Single Needle (EN+JP) | Multi-Needle (4項目) | Multi-Hop (2-Hop) | Global Summary (5項目) | 平均スコア | 常駐 KV スロット（削減率） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original Qwen3.5-4B (Full-KV)** | 100.0% | 75.0% | 100.0% | 100.0% | **93.8%** | 16,620.6 (1.00x) |
| **Lux / PHOTON-R** | **100.0%** | **75.0%** | **100.0%** | **80.0%** | **88.8%** | **2,464.7 (6.74x)** |
| PHOTON-R (Compressed-Only / 復元なし) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 2,199.7 (7.56x) |
| Naive 1/16 KV 圧縮 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1,170.9 (14.19x) |

### 3. 128K / 256K / 512K 超長文バイリンガル再現率と KV 効率

![128K〜512K 超長文バイリンガル再現率比較](figures/measured/qwen35_5070ti_ultralong_quality.png)

![128K〜512K 常駐 KV スロット効率比較](figures/measured/qwen35_5070ti_ultralong_efficiency.png)

| コンテキスト長（実トークン） | Original Full-KV | Lux / PHOTON-R（英日 2 項目完全一致） | Lux Peak VRAM | Lux 常駐 KV スロット |
| :--- | :---: | :---: | ---: | ---: |
| **128K** (130,964 tok) | OOM (0.0%) | **100.0%** (2/2) | 9.91 GB | 8,620 (15.19x) |
| **256K** (262,010 tok) | OOM (0.0%) | **100.0%** (2/2) | 10.88 GB | 16,845 (15.55x) |
| **512K** (523,189 tok) | OOM (0.0%) | **100.0%** (2/2) | 12.83 GB | 33,134 (15.79x) |

**測定結果を読む際の注意点（限界）**
- **評価タスクの範囲**：上記の 128K〜512K における `100.0%` は、長文内の先頭 20%（英語）および 65%（日本語）に埋め込んだ固有値 2 件を完全一致抽出する合成 NIAH 課題での結果であり、自由記述の深い読解や実データ長文ベンチマークの総合精度と同義ではありません。LongBench v1 / LongBench v2 / NVIDIA RULER 32K を含む主流ベンチマークの評価スクリプトは [run_qwen35_mainstream_bench_5070ti.py](scripts/run_qwen35_mainstream_bench_5070ti.py) として同梱しています。
- **16K〜64K と 128K〜512K の計測条件差**：16K〜64K スイープは初期実装（`block_size=16`、デコード毎のパックキャッシュ再構築あり）で取得した値であり、128K〜512K は `block_size=32`（True 1/16 Dual-Slot）および $O(1)$ デコードキャッシュ・Q-tiled SDPA・`logits_to_keep=1` 最適化後の実測値です。
- **Prefill / TTFT の律速**：Windows 環境で `causal-conv1d` / `flash-linear-attention` が無効なため、`Qwen3.5-4B` の 24 層の Gated DeltaNet が純 PyTorch フォールバックで動作しています。このため 16K〜64K 帯の Prefill / TTFT では DeltaNet 層と Python 側のプロキシ処理が支配的であり、ネイティブ CUDA/C++ カーネル実装時の理論速度とは乖離します。
- **実測対象モデル**：v0.1.0 時点で GPU 実測が完了しているモデルは `Qwen/Qwen3.5-4B` のみです。

## 開発と検証

CPU のみで全 23 件の単体・結合テスト（数理不変量、Zero-Breaker、T2MLR、投機的ロールバック、GGUF 変換ラウンドトリップ、ライトモードグラフ生成）を実行できます。

```sh
# Windows PowerShell (GPU に一切触れずに検証)
$env:CUDA_VISIBLE_DEVICES=""
pytest tests -q
```

## 取り入れた研究と参考文献

Lux が設計に取り入れた論文・公開実装を、実装状態ごとに示します。

<details>
<summary><strong>実装済み</strong></summary>

- **階層型トークン／KV 圧縮と非破壊レトロフィット**：既存の学習済み Transformer に対し、凍結重みを維持したまま階層圧縮と動的復元を導入する枠組みです。
  - 出典：Fujitsu PHOTON（`arXiv:2512.20687`）、[kmizu/photon-plugin](https://github.com/kmizu/photon-plugin)
- **Dual-Slot Min-Entropy 分割・Post-RoPE 凸包 Zero-Breaker・分離 DC 合成**：圧縮ブロックによる過大アテンション（Breaker Spike）を凸包条件で厳密遮断し、Partial-RoPE / YaRN 周波数帯域の DC 歪みをゼロ化する数理構造です。
- **64-bit UTF-8 Byte-Engram + KKT 水入れ法**：トークナイザ分割に依存しない UTF-8 ローリングハッシュ索引と、セマンティック MaxSim を KKT 双対問題で統合して Tier-0 Raw ブロックを動的配分する機構です。
- **Sinkhorn-Knopp 二重確率行列による T2MLR 中間層ブリッジ**：スペクトルノルム $\|M_t\|_2 \le 1$ を保つ安定した複数ストリーム中間層接続です。
- **Sparse `index_topk` と PHOTON 背景の包除原理合成**：DeepSeek-V4.1 の疎インデクサと圧縮背景の二重計上を防ぐ $O(r_b)$ 減算および `attn_sink` 統合です。

</details>

<details>
<summary><strong>計画（v0.2 以降）</strong></summary>

- **主流長文ベンチマーク結果の統合**：`THUDM/LongBench` v1、`THUDM/LongBench-v2`（全 6 実務ドメイン）、NVIDIA RULER 32K の実測値と失敗モード分析の追加。
- **DeepSeek-V4.1 実機接続**：MLA 射影プロキシおよび `llama.cpp` 量子化カーネル直結による 256 GB 7 分割 GGUF のネイティブ PHOTON 推論。
- **融合 QKV (`qkv_proj`)・他アーキテクチャ実測**：Llama / Mistral / Gemma / Phi 系およびカスタム Attention 層への拡張と実機検証。

</details>

## ライセンス

[MIT License](LICENSE) で公開しています。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/lux_banner_dark.svg">
    <img src="figures/lux_banner_light.svg" alt="Lux — キューブエンブレムとワードマーク" width="760" height="252">
  </picture>
</p>

<p align="center">
  <a href="CHANGELOG.md"><img alt="Version v0.9.0 PHOTON 2-Tier" src="https://img.shields.io/badge/v0.9.0-PHOTON%202--Tier-0F766E?style=for-the-badge&labelColor=1A1714"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-7A6546?style=for-the-badge&labelColor=1A1714&logo=python&logoColor=F7EED4">
  <img alt="PyTorch CUDA / CPU" src="https://img.shields.io/badge/PyTorch-CUDA%20%2F%20CPU-7A6546?style=for-the-badge&labelColor=1A1714&logo=pytorch&logoColor=F7EED4">
  <a href="LICENSE"><img alt="License Noncommercial 1.2" src="https://img.shields.io/badge/License-Noncommercial%201.2-7A6546?style=for-the-badge&labelColor=1A1714"></a>
  <a href="docs/architecture_and_internals.md"><img alt="Docs Guide" src="https://img.shields.io/badge/Docs-Guide-7A6546?style=for-the-badge&labelColor=1A1714&logo=readthedocs&logoColor=F7EED4"></a>
  <a href="https://github.com/Altena-Works/Lux/commits/main"><img alt="Last commit" src="https://img.shields.io/github/last-commit/Altena-Works/Lux/main?style=for-the-badge&labelColor=1A1714&color=7A6546"></a>
  <a href="https://github.com/sponsors/4ltena"><img alt="Sponsor 4ltena" src="https://img.shields.io/badge/Sponsor-4ltena-7A6546?style=for-the-badge&labelColor=1A1714&logo=githubsponsors&logoColor=F7EED4"></a>
</p>

<p align="center">
  <strong>非破壊・PHOTON 2 階層半群 KV 圧縮エンジン · CPU 既定 / CUDA 対応</strong> · <a href="CHANGELOG.md">変更履歴</a><br>
  <sub>現在の <code>v0.x</code> はアーキテクチャ検証段階のため Python で実装しています（次段で TBCR 長期記憶を統合予定）。基本方針が固まった <code>v1.0</code> では、マルチプラットフォーム対応とより効率的・安全な動作に向けて推論ランタイムを Rust で書き換える予定です。</sub>
</p>

Lux（内部エンジン名 PHOTON-R）は、既存の学習済み Transformer や GGUF モデルに対し、ベース重みを一切改変せず（100% 凍結）に **量子化付きメモリ階層化＋PHOTON 着想の 2 階層半群 KV 合併（複数トークン合併 $C=16 \to 1$ スロット＋2 次キュムラント / Bessel-$I_0$ 背景参加＋KV ヘッド独立の局所展開）** および **GQA-Folded ゼロコピー CUDAGraph デコード** を導入する推論エンジンです。粗階層合併＋密階層局所展開の 2 階層構造は富士通 PHOTON（`arXiv:2512.20687`・事前学習型階層アーキテクチャ）の構想に着想を得つつ、凍結重みへの非破壊後付けの出発点として [kmizu/photon-plugin](https://github.com/kmizu/photon-plugin)（MIT）を、AABB 上界ルーティングに Quest（`arXiv:2406.10774`）、並列分散の結合律合成に Chan らの公式、4-bit 回転量子化に TurboQuant（`arXiv:2504.19874`）を組み合わせています。

## v0.9.0 実測サマリー（RTX 5070 Ti `16 GiB` / `896 GB/s`・100% 凍結重み）

**v0.8.0 からの構造刷新**：v0.8.0 で凍結 107 問の非 OOM 97 問プールが Full-KV `54.57` に対し `43.33`（`-11.25 pt, p=0.0032`）へ低下した失敗解析を踏まえ、「浅層 4/8 層の Raw 破棄」と「再 Prefill による 24 層 GDN（Gated DeltaNet）状態の巻き戻し」を廃止しました。v0.9.0 では **24/24 層 GDN を常時無傷** に保ち、**全 8/8 層 Full-Attention を無破棄の量子化付きメモリ階層（TQ4 冷退避＋`C=16→1` 半群合併）** で維持します（先頭 2 層はデコード時も Dense、深層 6 層は非選出ブロックを `tau_bg=0.0` の合併背景として残しつつ上位 2K トークンを局所展開、二重計上ゼロ）。なお `C=16`・`G=16`・上位 2K・先頭 2 層 Dense・`tq4_mse_v4` は独立検証セット `Proto-Val 45` で選定した固定ハイパーパラメータであり、調整値ゼロと言えるのは背景ロジットのバイアス項 `tau_bg=0.0` のみです。

**凍結 107 問評価セット（`Qwen/Qwen3.5-4B`・厳密因果 Prefill・投機 OFF・v0.8 失敗解析後の再利用／第 2 回評価）**：ハイパーパラメータは独立 `Proto-Val 45` で固定した一方、アーキテクチャ方針（全層保持・GDN 無傷）は v0.8 の同 107 問失敗解析から導いているため、本評価は **再利用評価** として位置づけます。品質の比較は **Full-KV が OOM しない非 OOM 整合プール** で行い、優越性ではなく **事前登録マージン `δ=-3.0` に対する非劣性** を検証しました（統計手続き：両側 paired sign-flip permutation `10,000` 回＋paired bootstrap `95% CI`、部分群 `p` 値は多重比較未補正の探索値）。
- **主要 `LBv1`（`n=80`、平均展開率 `24.9%` / 合併近似 `75.1%`）**：Full-KV `53.67` / BM25-RAG `41.92` / v0.8 `43.78` → **Lux v0.9 `54.10`（対 Full 差 `+0.43 [-0.13, +1.25]`, `p=0.290`、非劣性 PASS；不一致 11/80 問＝v0.9 優位 6・Full 優位 5・完全一致 69；対 v0.8 `+10.32 pt, p=0.0062`・対 BM25 `+12.18 pt, p=0.0110`）**。
- **非 OOM 整合プール（`n=97`、平均展開率 `22.1%`；`LBv2 Std 17` 問は平均展開率 `9.0%` / 合併近似 `91.0%`）**：Full-KV `54.57` / BM25 `42.82` / v0.8 `43.33` → **Lux v0.9 `54.93`（対 Full 差 `+0.35 [-0.10, +1.02]`, `p=0.280`、非劣性 PASS；不一致 11/97 問・完全一致 86/97；対 v0.8 `+11.60 pt, p=0.0020`・対 BM25 `+12.11 pt, p=0.0050`）**。
- **超長文 `LBv2 Ultra`（`n=10`, `76K–151K`、平均展開率 `2.3%` / 合併近似 `97.7%`）**：Full-KV が `10/10` 物理 OOM となる領域を **0/10 OOM（VRAM 内完走 Peak `11.11 GiB` @ `151,405 tok`、PCIe 転送 0）** で完走しましたが、正答率は **`40.0`（BM25 `50.0` に対し `-10.0 pt, p=1.0`, `n=10` のため統計判定不能）** であり、超長文 4 択の精度改善は今後の主要課題です。
- **リーク全廃 `RULER* 32K`（同一 ID の Full-KV 対比）**：`NIAH_MV` `100.0`（Full `100.0`）・`FWE` `100.0`（Full `100.0`）を維持した一方、多段参照追跡 **`RULER_VT` は Full-KV `50.0` に対し `25.0`（`-25.0 pt`）** へ低下しました。また局所展開を 0 にした負対照（`NEG_pure_merge_c8`）は `Proto-Val LBv1 = 43.01`（対 Full `-13.62 pt, p=0.011`）へ崩壊し、凍結重みでは局所展開が不可欠であることを示しています。

**他アーキテクチャでの小規模予備確認（同一 `C=16→1, tau_bg=0` 構成）**：
- **Pure Dense 36 層 GQA `Qwen/Qwen2.5-3B-Instruct`（`n=12` 予備確認）**：初回転移で崩壊した原因を切り分けた結果、同チャンク因果マスク欠落（v0.9 新規モジュール限定バグ、修正済）と非 QK-Norm モデル特有の先頭層巨大 `k_proj.bias`（`||k||=196.6`）が判明し、転移先診断に基づき `has_qk_norm` 自動検出による先頭 2 層 BF16 保持規則を追加しました（したがって Zero-Tuning ではありません）。修正後は Full-KV `56.16` / BM25 `44.75` → **Lux v0.9 `56.63`（差 `+0.47 [-1.64, +3.04], p=1.0`, `2.08×` KV 圧縮）** でした。
- **Pure-NoPE Looped 128-Expert MoE `thinkingmachines/Inkling-2-Mini`（`20.2 GB`・オフロード前提：`GPU 9.48 GiB + CPU 8.19 GiB`・動作確認）**：HotpotQA `n=6` 平均 `72.73`（ただし Full-KV 対照があるのは `n=2` パイロットのみ：Full `54.76` / v0.8 `50.00` / v0.9 `50.00`）、Full-KV が OOM する 32K バイリンガル Needle（易しい検索動作確認）で `EN=True, JA=True`（`13.24 GiB`）を確認しました。

**1.05M Host+GPU 総 KV 実メモリ会計（メモリ確保のみ・品質未検証）と単流・投機の分離実測**：
- **1.05M 実確保メモリ会計（`Qwen3.5-4B` 全 8/8 層、`BF16 32.00 GiB` 比）**：`C=16→1 + TQ4` は GPU 葉 `5.00 GiB` + 親 `0.31 GiB` + CPU TQ4 `8.13 GiB` = **`13.44 GiB`（`2.38×`）**、`C=32→1 + TQ4` は **`10.78 GiB`（`2.97×`）**、`C=32→1 + TQ3-V2` は **`7.85 GiB`（`4.08×`）** です。**読解品質を実測した上限は `151K`・`C=16 TQ4` までであり、`1.05M` および `C=32 / TQ3-V2` の品質は未検証** です。
- **短〜中長文の単流 `B=1, K=1` デコード速度（`P3` GQA-Folded ゼロコピー CUDAGraph、`32K`・VRAM 内 `S_cap=512` 固定アリーナ、PCIe CPU→GPU 転送なし）**：重み単体の帯域上限（`896 GB/s ÷ 9.3 GB ≈ 96.1 tok/s`、`Qwen2.5-3B` は `÷ 6.2 GB ≈ 145.2 tok/s`）に対し、`Qwen3.5-4B` は **`73.74 tok/s`（帯域効率 `76.5%`）**、`Qwen2.5-3B` は **`101.74 tok/s`（帯域効率 `70.4%`, `8/8` 一致）** です。151K–1.05M の PCIe 転送込み実測速度は別途計測が必要です。
- **独立オプション枠（PHOTON 本体と分離・品質評価時は常時 OFF）**：`Qwen3.5-4B` 同梱の凍結 `mtp.*` ドラフター（`230 MiB`）＋Hybrid PLD8/MTP3 投機は、非転写 3 課題で **`106.94–133.95 tok/s`（`1.45–1.82×`）**、転写抽出課題で **`353.51 tok/s`（`4.79×`, 受理率 `98.5%`, `exact_k1=True`）** です。

モジュールごとの実装詳細と構成要素別の出典分離は [docs/architecture_and_internals.md](docs/architecture_and_internals.md) に、全実測表・信頼区間・`box-xray` 照合・限界の詳細は [docs/benchmarks.md](docs/benchmarks.md) にまとめています。

## アーキテクチャ概要

![Lux v0.9 バージョン色分けアーキテクチャ・進化マップ](figures/measured/lux_v09_architecture.png)

<details>
<summary>過去バージョン（Lux v0.8 / v0.7 / v0.6 / v0.5 / v0.4 / v0.3）アーキテクチャ図との比較</summary>

![Lux v0.8 バージョン色分けアーキテクチャ・進化マップ](figures/measured/lux_v08_architecture.png)

![Lux v0.7 バージョン色分けアーキテクチャ・進化マップ](figures/measured/lux_v07_architecture.png)

![Lux v0.6 バージョン色分けアーキテクチャ・進化マップ](figures/measured/lux_v06_architecture.png)

![Lux v0.5 バージョン色分けアーキテクチャ・進化マップ](figures/measured/lux_v05_architecture.png)

![Lux v0.4 アーキテクチャ概要](figures/measured/lux_v04_architecture.png)

![Lux v0.3 アーキテクチャ概要](figures/measured/lux_v03_architecture.png)

</details>

## 導入と利用方法

> [!WARNING]
> CLI の既定デバイスは CPU です。GPU スクリプトを実行する際は `CUDA_VISIBLE_DEVICES` で対象 GPU を明示してください。Windows PowerShell で GPU を完全に隠すには `"-1"` を指定します（空文字 `""` では GPU が隠れません）。

Python 3.10 以上と仮想環境を用意し、コアまたは GPU 依存をインストールします。

```sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate

pip install -e ".[dev]"
pip install -e ".[gpu,dev]"
```

インストール後は `lux`（別名 `photon-r`）コマンドでプロファイル確認、GGUF 解析・サイドカー変換、および推論を実行できます。

```sh
lux info
lux benchmark-cpu --steps 12
lux gguf-view --gguf /path/to/model-dir-or-shard.gguf --manifest-out artifacts/runtime_manifest.json
lux gguf-convert --gguf /path/to/model.gguf --adapter artifacts/photon_r_qwen35_4b_v04.safetensors --mode sidecar --out model.photon-r.gguf --force-fresh
lux giant-plan --model deepseek-v41 --vram-gb 16 --ram-gb 64
lux gguf-run --gguf /path/to/model-or-hf-dir --sched c3 --backing-format k8v4 --backing-min-depth 0.5 --async-prefetch --prompt "長い文脈..." --query "質問" --max-new-tokens 64
```

Python から任意の HF / GGUF モデルへ可逆アタッチする最小例は次のとおりです。

```python
from photon_r.gguf.engine import PhotonGGUFEngine
from photon_r.retrofit.hf_proxy import attach_photon_r, detach_photon_r
from photon_r.torch_core.fast_deltanet import fast_deltanet_prefill

gguf_engine = PhotonGGUFEngine.open_realtime_view("/path/to/model-or-shard.gguf")
photon_engine = gguf_engine.attach_to_model(model)

handle = attach_photon_r(model, adapters=adapters, freeze_base=True)
with fast_deltanet_prefill():
    pass
detach_photon_r(handle)
```

## 実測ベンチマーク概要（RTX 5070 Ti `16 GiB` / `896 GB/s`・`Qwen/Qwen3.5-4B`）

### バージョン進化サマリー（GPU スロット比・単流 `B=1, K=1`・監査済み品質）

| バージョン | 1.05M GPU スロット比（平均スロット/層） | 1.05M Host+GPU 総 KV（うち CPU Backing） | 1.05M 単流 `B=1, K=1` Decode（Peak VRAM） | 品質指標（単一構成・非 OOM 整合） |
| :--- | ---: | ---: | ---: | :--- |
| Original Full-KV (`Qwen3.5-4B` BF16) | OOM (`1,052,708`) | `32.13 GiB`（VRAM 上限超過） | OOM（`48K` 急落 / `64K` `16.07 GiB`） | Dev-51: `53.20` / 未見 Held-Out-97: `54.57` |
| Lux v0.1.0（Leaf `32→2`, `512K` 上限） | `15.8×`（512K 実測） | `~32.1 GiB` BF16 | `5.85 tok/s`（`512K` / `12.83 GiB`） | Dev 公開 6 群: `17.64` |
| Lux v0.2.0（GPU Arena） | `31.2×`（`33,476`） | `~32.1 GiB` BF16 | `11.15 tok/s`（`512K` / `12.71 GiB`） | — |
| Lux v0.3.0（Semigroup `Sched A` + CG） | `321.9×`（`3,248`） | `~32.1 GiB` BF16 | `53.06 tok/s`（`9.76 GiB`） | Dev 公開 6 群: `36.00` |
| Lux v0.4.0（Phase E + Fast Prefill） | `313.2×`（`3,338`） | `~32.1 GiB` BF16 | `57.07 tok/s`（`9.59 GiB`） | Dev 公開 6 群: `47.80`（Ultra `83.3%`†撤回） |
| Lux v0.5.0–v0.7.0（Phase F/G + `k8v4` + PR#12） | `313.2×`†（v0.4 継承） | `~15.7 GiB`（`k8v4` `13.11 GiB`） | `57.07 tok/s`†（v0.4 継承） | Dev 公開 6 群: `50.21`（Ultra `83.3%`†撤回） |
| Lux v0.8.0（`Sched C3` + Selective `k8v4`） | `589.4×`（`1,786`） | `9.24 GiB`（`3.48×` / 4/8 層破棄） | `63.38–64.20 tok/s`（`9.63–10.33 GiB`） | Dev-51: `56.88` / 未見 Held-Out-97: `43.33`（BM25 `42.82`） |
| **Lux v0.9.0（2 階層半群 + P3）** | 葉 `16–32×` / 親 `256–512×` | `13.44 GiB`（`C=16 TQ4`） / `7.85 GiB`（`C=32 TQ3-V2`・**メモリ会計のみ**） | `73.74 tok/s`（`32K` VRAM 内・PCIe なし） | **再利用 97 問非 OOM: `54.93`（Full `54.57` と非劣性 PASS・不一致 11/97・0/10 OOM）** |

投機デコード（独立オプション枠の Native MTP + Hybrid PLD8/MTP3：非転写 `106.94–133.95 tok/s` / 転写 `353.51 tok/s`；旧 PLD 単体 `72.89 / 315.00 tok/s`）および静的複製バッチ `B=24`（合計 `519.22 tok/s` / 1 本 `21.63 tok/s`）は単流 `B=1, K=1` と別枠のため上記表には混ぜていません。`†` 付き 1M 値は v0.4 計測の引き継ぎ、`†撤回` は旧 `active_dirty`・MCQ バグによる撤回値です。

### 主な実測グラフ

![Lux v0.1 → v0.9 (PHOTON 着想 2 階層半群) 1.05M キャッシュ進化比較](figures/measured/lux_v01_to_v09_1m_cache_evolution_5070ti.png)

![Lux v0.8.0 → v0.9.0 監査準拠・box-xray 照合サマリー（RTX 5070 Ti 16 GiB）](figures/measured/lux_v09_vs_v08_gains_5070ti.png)

![Lux v0.9.0 再利用 107 問（v0.8→v0.9）＆Pure Dense Qwen2.5-3B 実測](figures/measured/lux_v09_quality_and_model2_5070ti.png)

![Lux v0.8 → v0.9 Inkling-2-Mini Looped 128-Expert MoE 実測](figures/measured/lux_v09_inkling2_moe_5070ti.png)

### 測定結果を読む際の注意点

- **評価セット再利用と非劣性の位置づけ**：凍結 107 問は v0.8 の失敗解析に使用済みのため、v0.9 では「完全未見」ではなく **再利用評価** として扱います。品質主張は非 OOM 97 問での **Full-KV に対する非劣性（`δ=-3.0` 事前登録、`CI95 [-0.10, +1.02]`、86/97 問でスコア一致）** に留めます。
- **量子化付きメモリ階層化と未検証領域**：v0.9 は全 8/8 層の冷ブロックを TQ4 で保持する量子化付きメモリ階層化であり、純粋な不可逆圧縮ではありません（展開 0 の純合併負対照 `NEG_pure_merge_c8` は `Proto-Val LBv1 = 43.01`, `-13.62 pt` へ崩壊）。読解品質を検証したのは `151K`・`C=16 TQ4` までであり、`1.05M` および `C=32 / TQ3-V2` の品質は未検証です。また `P3 73.74 tok/s` は `32K` VRAM 内固定アリーナの速度であり、PCIe CPU→GPU 転送を含みません。
- **残っている負の結果と未実施比較**：`LBv2 Ultra (n=10, 76K–151K)` は `40.0`（BM25 `50.0`, `p=1.0`）、`RULER_VT 32K` は `25.0`（Full-KV `50.0` 比 `-25.0 pt`）と課題が残ります。外部の Quest / InfLLM / ShadowKV / 単純 Full-KV CPU オフロード実装との同機比較、および `Qwen3.8-Flash-Next` / `DeepSeek-V4.1-Flash` の GPU 実測は未実施です。なお、今回修正した同チャンク因果マスク欠落は v0.9 新規モジュール（`photon_semigroup_kv.py` / `upper_bound_kv.py`）に限定されたバグであり、v0.8.0 の既存計測には影響しません。

## 開発と検証

CPU のみで全 86 件の単体・結合・回帰・因果・変異テストを実行できます。Windows PowerShell で GPU を完全に無効化するには `CUDA_VISIBLE_DEVICES="-1"` を指定します（`torch.cuda.is_available() == False`）。

```sh
# Windows PowerShell (GPU に一切触れずに検証します)
$env:CUDA_VISIBLE_DEVICES="-1"
pytest tests -q
```

## 詳細ドキュメント

各詳細は [アーキテクチャと詳細実装・帰属](docs/architecture_and_internals.md)、[実測ベンチマーク詳細](docs/benchmarks.md)、および [変更履歴](CHANGELOG.md) にまとめています。

## ライセンス

[Lux (PHOTON-R) Noncommercial No-Fee License 1.2](LICENSE)（非商用・無償利用ライセンス）で公開しています。商用利用には別途事前の書面許諾が必要です。

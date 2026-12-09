<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/lux_banner_dark.svg">
    <img src="figures/lux_banner_light.svg" alt="Lux — キューブエンブレムとワードマーク" width="760" height="252">
  </picture>
</p>

<p align="center">
  <a href="CHANGELOG.md"><img alt="Version v0.9.1 PHOTON 2-Tier" src="https://img.shields.io/badge/v0.9.1-PHOTON%202--Tier-0F766E?style=for-the-badge&labelColor=1A1714"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-7A6546?style=for-the-badge&labelColor=1A1714&logo=python&logoColor=F7EED4">
  <img alt="PyTorch CUDA / CPU" src="https://img.shields.io/badge/PyTorch-CUDA%20%2F%20CPU-7A6546?style=for-the-badge&labelColor=1A1714&logo=pytorch&logoColor=F7EED4">
  <a href="LICENSE"><img alt="License PolyForm-Noncommercial-1.0.0" src="https://img.shields.io/badge/License-PolyForm--Noncommercial--1.0.0-7A6546?style=for-the-badge&labelColor=1A1714"></a>
  <a href="docs/architecture_and_internals.md"><img alt="Docs Guide" src="https://img.shields.io/badge/Docs-Guide-7A6546?style=for-the-badge&labelColor=1A1714&logo=readthedocs&logoColor=F7EED4"></a>
  <a href="https://github.com/Altena-Works/Lux/commits/main"><img alt="Last commit" src="https://img.shields.io/github/last-commit/Altena-Works/Lux/main?style=for-the-badge&labelColor=1A1714&color=7A6546"></a>
  <a href="https://github.com/sponsors/4ltena"><img alt="Sponsor 4ltena" src="https://img.shields.io/badge/Sponsor-4ltena-7A6546?style=for-the-badge&labelColor=1A1714&logo=githubsponsors&logoColor=F7EED4"></a>
</p>

<p align="center">
  <strong>非破壊・PHOTON 2 階層半群 KV 圧縮エンジン · CPU 既定 / CUDA 対応</strong> · <a href="CHANGELOG.md">変更履歴</a><br>
  <sub>現在の <code>v0.x</code> はアーキテクチャ検証段階のため Python で実装しています（次段で TBCR 長期記憶を統合予定）。基本方針が固まった <code>v1.0</code> では、マルチプラットフォーム対応とより効率的・安全な動作に向けて推論ランタイムを Rust で書き換える予定です。</sub>
</p>

Lux（内部エンジン名 PHOTON-R）は、既存の学習済み Transformer や GGUF モデルに対し、ベース重みを改変せず（100% 凍結）に量子化付きメモリ階層化・2 階層半群 KV 合併（複数トークン合併 $C=16 \to 1$ スロット・2 次キュムラント背景参加・KV ヘッド独立の局所展開）および GQA-Folded ゼロコピー CUDAGraph デコードを導入する推論エンジンです。粗階層合併と密階層局所展開の 2 階層構造は富士通 PHOTON（`arXiv:2512.20687`・事前学習型階層アーキテクチャ）の構想に着想を得つつ、凍結重みへの非破壊後付けの出発点として [kmizu/photon-plugin](https://github.com/kmizu/photon-plugin)（MIT）を、AABB 上界ルーティングに Quest（`arXiv:2406.10774`）、並列分散の結合律合成に Chan らの公式、4-bit 回転量子化に TurboQuant（`arXiv:2504.19874`）を組み合わせています。

## v0.9.0 実測サマリー（RTX 5070 Ti `16 GiB` / `896 GB/s`・100% 凍結重み）

v0.9.0 では v0.8.0 の失敗解析を踏まえて浅層の Raw 破棄と再 Prefill による GDN 状態の巻き戻しを廃止し、全 8/8 層の Full-Attention を TQ4 冷退避と `C=16→1` 半群合併で保持したまま 24/24 層の GDN を常時無傷に保つ構造へ刷新しました。ハイパーパラメータは独立検証セット `Proto-Val 45` で固定しており、調整値ゼロと言えるのは背景バイアス `tau_bg=0.0` のみです。

| 項目（対象・条件） | 主な実測結果 | 補足・前提 |
| :--- | :--- | :--- |
| 再利用 107 問・非 OOM 整合（`Qwen3.5-4B`, `n=97`, 投機 OFF） | Full-KV `54.57` / v0.8 `43.33` / BM25 `42.82` → Lux v0.9 `54.93`（対 Full 差 `+0.35 [-0.10, +1.02]`, 非劣性 PASS） | 86/97 問でスコア一致（主要 `LBv1 n=80`: `54.10` vs Full `53.67`） |
| 超長文 `LBv2 Ultra`（`76K–151K`, `n=10`） | Full-KV `10/10 OOM` → Lux v0.9 `0/10 OOM`（`11.11 GiB`）、正答率 `40.0` | BM25 `50.0` に対し `-10.0 pt`（`p=1.0`, `n=10`）。長文 4 択に課題あり |
| リーク全廃 `RULER* 32K`（`n=9`） | `NIAH_MV 100.0` / `FWE 100.0` / `RULER_VT 25.0`（Full `50.0`） | 多段参照追跡（`VT`）は低下。展開 0 の純合併負対照は `43.01` へ崩壊 |
| 他アーキテクチャ予備確認（同一 `C=16→1, tau_bg=0`） | `Qwen2.5-3B`（`n=12`）: `56.63` vs Full `56.16`（`2.08×` 圧縮） / `Inkling-2-Mini`（オフロード前提）: HotpotQA `n=2` 対照 `50.00` vs Full `54.76`, 32K Needle `EN/JA=True` | 非 QK-Norm モデルは `has_qk_norm` 検出で先頭 2 層を BF16 保持（Zero-Tuning ではない） |
| 1.05M Host+GPU 総 KV 実メモリ会計（`Qwen3.5-4B` 全 8/8 層） | BF16 `32.00 GiB` → `C=16 TQ4`: `13.44 GiB`（`2.38×`） / `C=32 TQ3-V2`: `7.85 GiB`（`4.08×`） | メモリ確保のみの会計（品質実測の上限は `151K`・`C=16 TQ4` まで） |
| 単流デコード `B=1, K=1`（`P3` GQA-Folded CUDAGraph） | `Qwen3.5-4B`: `73.74 tok/s`（帯域効率 `76.5%`） / `Qwen2.5-3B`: `101.74 tok/s`（`70.4%`） | `32K` VRAM 内固定アリーナ実測（PCIe 転送なし） |
| 独立オプション投機デコード（Native MTP + Hybrid PLD8/MTP3） | 非転写 3 課題 `106.94–133.95 tok/s`（`1.45–1.82×`） / 転写 `353.51 tok/s`（`4.79×`, 受理率 `98.5%`） | PHOTON 本体と分離（`230 MiB` 凍結 `mtp.*`、品質評価時は常時 OFF） |

各評価の内訳・統計検定・`box-xray` 算術照合・負の結果の詳細は [docs/benchmarks.md](docs/benchmarks.md) に、モジュール構造と出典の区別は [docs/architecture_and_internals.md](docs/architecture_and_internals.md) にまとめています。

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
| Lux v0.9.0（2 階層半群 + P3） | 葉 `16–32×` / 親 `256–512×` | `13.44 GiB`（`C=16 TQ4`） / `7.85 GiB`（`C=32 TQ3-V2`・メモリ会計のみ） | `73.74 tok/s`（`32K` VRAM 内・PCIe なし） | 再利用 97 問非 OOM: `54.93`（Full `54.57` と非劣性 PASS・不一致 11/97・0/10 OOM） |

投機デコード（独立オプション枠の Native MTP + Hybrid PLD8/MTP3 や旧 PLD 単体）および静的複製バッチ `B=24`（合計 `519.22 tok/s` / 1 本 `21.63 tok/s`）は単流 `B=1, K=1` と別枠のため上記表には混ぜていません。`†` 付き 1M 値は v0.4 計測の引き継ぎ、`†撤回` は旧 `active_dirty`・MCQ バグによる撤回値です。

### 主な実測グラフ

![Lux v0.1 → v0.9 (PHOTON 着想 2 階層半群) 1.05M キャッシュ進化比較](figures/measured/lux_v01_to_v09_1m_cache_evolution_5070ti.png)

![Lux v0.8.0 → v0.9.0 監査準拠・box-xray 照合サマリー（RTX 5070 Ti 16 GiB）](figures/measured/lux_v09_vs_v08_gains_5070ti.png)

![Lux v0.9.0 再利用 107 問（v0.8→v0.9）＆Pure Dense Qwen2.5-3B 実測](figures/measured/lux_v09_quality_and_model2_5070ti.png)

![Lux v0.8 → v0.9 Inkling-2-Mini Looped 128-Expert MoE 実測](figures/measured/lux_v09_inkling2_moe_5070ti.png)

### 測定結果を読む際の注意点

- 凍結 107 問は v0.8 の失敗解析に使用済みのため再利用評価として扱い、品質主張は非 OOM 97 問での Full-KV に対する非劣性（事前登録 `δ=-3.0`, `CI95 [-0.10, +1.02]`）に留めます。
- v0.9 は全 8/8 層の冷ブロックを TQ4 で保持する量子化付きメモリ階層化であり、読解品質を検証したのは `151K`・`C=16 TQ4` までです（`1.05M`・`C=32 / TQ3-V2` の品質と 151K 以上の PCIe 転送込み速度は未検証）。
- `LBv2 Ultra`（`40.0` vs BM25 `50.0`）と `RULER_VT 32K`（`25.0` vs Full `50.0`）に課題が残ります。外部公開実装（Quest / InfLLM / ShadowKV 等）との同機比較、および `Qwen3.8-Flash-Next` / `DeepSeek-V4.1-Flash` の GPU 実測は未実施です。詳細は [docs/benchmarks.md](docs/benchmarks.md) の §2.0・§7.3 を参照してください。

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

[PolyForm Noncommercial License 1.0.0](LICENSE)（SPDX: `PolyForm-Noncommercial-1.0.0`・非営利利用限定）で公開しています。著作権表示・富士通株式会社との非提携・第三者特許の非許諾・モデル重みおよび生成 GGUF の扱い・帰属表示の詳細は [NOTICE](NOTICE) を参照してください。商用利用など本ライセンスで許諾されない利用には、別途事前の書面許諾が必要です（`v0.9.1` 未満のリリースは旧 `Lux (PHOTON-R) Noncommercial No-Fee License 1.2` の下で配布されています）。

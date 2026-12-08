# Lux 実測ベンチマーク詳細（RTX 5070 Ti 16 GiB / 896 GB/s）

[README に戻る](../README.md) · [アーキテクチャと詳細実装](architecture_and_internals.md) · [変更履歴](../CHANGELOG.md)

2026-12-07〜2026-12-08 に NVIDIA GeForce RTX 5070 Ti（物理 VRAM `16 GiB`、実効帯域 `896 GB/s`、Windows Zero-Triton 環境 `use_kernels=False`）上で、`Qwen/Qwen3.5-4B`（BF16、ベース重み `9.3 GB`・100% 凍結）、`Qwen/Qwen2.5-3B-Instruct`（BF16、ベース重み `6.2 GB`・100% 凍結）、および `thinkingmachines/Inkling-2-Mini`（混合 NVFP4+MXFP8、`20.2 GB`・オフロード前提・100% 凍結）を用いて実測した全データを掲載しています。VRAM および RAM の単位は特記なき限り **`GiB`（`bytes / 1024^3`）** に統一しています。

## 0. ハードウェア帯域上限の算術照合（`box-xray` 基準・RTX 5070 Ti 16 GiB / 896 GB/s）

![Lux v0.8.0 × box-xray 算術照合・再実測サマリー](../figures/measured/lux_v08_box_xray_audit_5070ti.png)

単流デコード（`B=1, K=1`、投機なし・並列合算なし）の速度は HBM 帯域 `896 GB/s` による物理上限を受けます。各モデルの公式設定および配布ファイル実寸から算出した単流帯域上限と実測の対応は次のとおりです。

| モデル（量子化・重み出所） | 16 GiB 適合判定 | 重み単体上限 (`B=1, K=1`) | KV=重み交点 | 32K 純 KV 圧縮理論上限 (`B=1, K=1`) | Lux `B=1, K=1` 実測（帯域効率） |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `Qwen/Qwen3.5-4B`（BF16・公式 `9.3 GB`・KV `32.0 KB/tok`） | 載る（Full-KV 物理上限 `~48K–64K`） | `96.1 tok/s` | `284,416 tok` | `1.11×`（`1.05M` で最大 `4.6×`） | **v0.9 P3**: `32K 73.74 tok/s`（**`76.5%`**） / v0.8 `32K 66.43`（`69%`） / `1.05M 63.4–64.2`（`66–67%`） |
| `Qwen/Qwen2.5-3B-Instruct`（BF16・公式 `6.2 GB`・KV `36.0 KB/tok`） | 載る（Full-KV 物理上限 `131K` WDDM 境界） | `145.2 tok/s` | `167,423 tok` | `1.19×`（`131K` で `1.76×`） | **v0.9 P3**: `32K 101.74 tok/s`（**`70.4%`**） / v0.8 `32K 65.08`（`45%`） / `131K 64.99`（`45%`） |
| `thinkingmachines/Inkling-2-Mini`（混合 NVFP4+MXFP8・実寸 `20.2 GB`） | **載る（オフロード前提）**（GPU 常駐 `9.48 GiB`: dense+L6–17 / CPU ピン留め退避 `8.19 GiB`: L0–5,L18–23 active-8 転送） | オフロード転送律速 | — | 単流帯域式と別枠 | 短文 Decode `2.58 tok/s`（PCIe active-8 転送律速） |

> 重要：単流 `B=1, K=1` で理論帯域上限 `96.1 tok/s` を超える数値（`168.1〜348.8 tok/s` や `519.2 tok/s`）は、すべて投機的デコード（`PromptLookupDrafter` `K=4/8`、受理率に強く依存）または同一文脈を `B` 本複製した静的バッチ合算（`B=24` で 1 本あたり `21.6 tok/s`）によるものです。単流 `B=1, K=1` の純 KV 圧縮比とは分離して報告します。

## 1. オラクル等価性・CUDAGraph パリティ・凸包恒等式監査

### 1.1 無改造 HF オラクル照合および CUDAGraph 等価性ログ

再現スクリプト [verify_hf_oracle_parity.py](../scripts/verify_hf_oracle_parity.py) および生ログ [qwen35_5070ti_v08_hf_oracle_parity.json](../figures/measured/qwen35_5070ti_v08_hf_oracle_parity.json)（`Qwen/Qwen3.5-4B`、`hotpotqa_0_a30caa5d`、`9,326 tok` → Co-Refresh `1,276 tok`、`bg_gate = -25.0`）の実測結果は次のとおりです。

| 検証項目 | 比較対象 | `top1` / 貪欲一致 | `max_logit_diff` | `p95` / `mean_logit_diff` | 備考 |
| :--- | :--- | :---: | ---: | ---: | :--- |
| 無改造 HF オラクル vs Lux Co-Refresh | `[Sink + Refreshed Evidence + Query]` を無改造 HF で直接実行 | **`16/16` 一致** | `0.3125`（Prefill） | `mean 0.0391` / `cos 0.999689` | v0.8 `active_dirty` 修正後 |
| Lux Eager vs Lux CUDAGraph（v0.8） | 同一 Lux キャッシュ上の Eager と単一 CUDAGraph（16 ステップ） | **`16/16` 一致** | `0.54688` | `p95 0.39375` / `mean 0.0328` | 全 24 層 GDN・全 8 層 Arena `data_ptr()` 不変 |
| （参考・過去記録）Lux v0.3 CUDAGraph | v0.3 32 ステップ比較（`qwen35_5070ti_v03_cudagraph_raw.json`） | `32/32` 一致 | **`12.25`** | — | 監査指摘により旧ログの最大差分を明示 |

### 1.2 凸包下界（Zero-Breaker 恒等式）実アクティベーション監査

圧縮キーは post-RoPE キーの凸結合（v0.8 の LSE 定義では Jensen の下界）として構成されるため、任意のクエリに対して $q \cdot k_{\text{eff}} \le \max_i q \cdot k_i$ が**構成上の恒等式**として成立します。以下の違反 `0` 件は「凸結合実装が壊れていないこと」の検証であり、読解品質を保証するものではありません（CPU テストでは故意にスケールを 1.5 倍した変異テストで `100%` 違反検出を確認済み）。なお、FP32 の RoPE では 1M 付近の遠距離位置で丸め誤差により敵対的クエリで最大 excess `+0.011` が生じます（以下の実測は `<=4.2K` の実アクティベーションおよび純粋 NoPE `rotary_dim=0`）。

| モデル / 階層 | 圧縮形式 | チェック回数 | 違反件数 | `max_excess` | 質量誤差（fp32 1 ULP 相当） | 生データ |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `Qwen3.5-4B` Leaf Dual-Slot | `32 → 2`（`16×`） | 526,336 | 0 (`0.0000%`) | `-0.4754` | `3.81e-6` | [v04_zb_audit.json](../figures/measured/qwen35_5070ti_v04_zero_breaker_audit.json) |
| `Qwen3.5-4B` Semigroup `G=16 / 32` | `512 / 1,024 → 2` | 32,896 / 16,448 | 0 (`0.0000%`) | `-2.3988` / `-3.2008` | `3.05e-5` / `6.10e-5` | [v04_zb_audit.json](../figures/measured/qwen35_5070ti_v04_zero_breaker_audit.json) |
| `Qwen3.5-4B` Semigroup `G=64` (`Sched B`) | `2,048 → 2`（`1,024×`） | 4,096 | 0 (`0.0000%`) | `-0.0193` | `1.22e-4` | [v08_1m_raw.json](../figures/measured/qwen35_5070ti_v08_1m_raw.json) |
| `Qwen3.5-4B` Semigroup `G=128` (`Sched C3`) | `4,096 → 2`（`2,048×`） | 4,096 | 0 (`0.0000%`) | `-0.0807` | `2.44e-4` | [v08_carbon_raw.json](../figures/measured/qwen35_5070ti_v08_carbon_contract_raw.json) |
| `Inkling-2-Mini` Pure-NoPE `G=32 / 64 / 128` | `512× / 1,024× / 2,048×` | 各 12,288 | 各 0 (`0.0000%`) | `-0.881` / `-1.263` / `-1.263` | `6.1e-5` / `1.22e-4` / `4.88e-4` | [inkling2_v08_moe_raw.json](../figures/measured/inkling2_5070ti_v08_moe_raw.json) |

## 2. 監査対応・公正品質評価（`Qwen/Qwen3.5-4B`：v0.9 PHOTON 2 階層半群 vs v0.8 vs BM25 vs Full-KV）

![Lux v0.9.0 再利用 107 問（v0.8→v0.9）＆Pure Dense Qwen2.5-3B 実測](../figures/measured/lux_v09_quality_and_model2_5070ti.png)

### 2.0 Lux v0.9.0 2 階層半群 — 凍結 107 問評価セット（v0.8 失敗解析後の再利用・厳密因果・投機 OFF）

生ログ：[qwen35_5070ti_v09_photon_semigroup_heldout.json](../figures/measured/qwen35_5070ti_v09_photon_semigroup_heldout.json)。v0.8.0 で非 OOM 97 問プールが Full-KV `54.57` に対し `43.33`（`-11.25 pt, p=0.0032`）へ低下した要因（浅層 4/8 層の Raw 破棄と再 Prefill による 24 層 GDN 状態の巻き戻し）を廃止し、全 8/8 層無破棄・24/24 層 GDN 無傷の 2 階層半群構成へ刷新しました。ハイパーパラメータ（`C=16`, `G=16`, `bg_mode="cumulant"`, `tau_bg=0.0`, `L0–1 Dense`, `L2–7 Top-2K 展開`, `tq4_mse_v4`）は独立検証セット `Proto-Val 45` で選定・固定しており、調整値ゼロと言えるのは背景バイアス項 `tau_bg=0.0` のみです。アーキテクチャ方針自体は v0.8 の本 107 問失敗解析を踏まえて決めたため、**再利用評価（第 2 回確認評価）** として位置づけます。同チャンク因果マスク修正（v0.9 新規モジュール `photon_semigroup_kv.py` / `upper_bound_kv.py` 限定の不具合；v0.8.0 計測への影響なし）後に全問を再計測しています。統計検定は両側 paired sign-flip permutation（`10,000` 回）・paired bootstrap `95% CI`・McNemar 厳密検定（2 値 4 択）・Wilson `95% CI` を用い、非劣性マージン `δ=-3.0` を事前設定しています（各サブタスクの `p` 値は多重比較未補正の探索値）。

| 評価グループ（問数・平均展開率 / 合併近似率） | 指標 | Original Full-KV | 同予算 BM25-RAG | Lux v0.8.0 | **Lux v0.9 (`C=16→1`)** | v0.9 vs Full-KV（95% CI / 不一致数） | v0.9 vs v0.8（95% CI / p値） |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `LBv1 HotpotQA` (`n=20`, 展開 `~24%`) | F1 | `50.36` | `30.24` | `43.79` | `50.36` | `0.00 [0.00, 0.00]`（不一致 `0/20`） | `+6.57 [-10.0, +24.0]` (`p=0.623`) |
| `LBv1 2WikiMQA` (`n=20`, 展開 `~25%`) | F1 | `58.69` | `38.33` | `46.47` | `58.69` | `0.00 [0.00, 0.00]`（不一致 `0/20`） | `+12.22 [-5.0, +32.2]` (`p=0.382`) |
| `LBv1 MultiFieldQA` (`n=20`, 展開 `~26%`) | F1 | `52.36` | `45.50` | `37.18` | `52.76` | `+0.40 [-0.76, +1.68]` (`p=0.625`) | **`+15.59 [+5.79, +27.47]` (`p=0.009`)** |
| `LBv1 RepoBench-P` (`n=20`, 展開 `~25%`) | `fuzz.ratio` | `53.28` | `53.60` | `47.70` | `54.59` | `+1.32 [-0.36, +4.12]` (`p=0.466`) | `+6.89 [-0.06, +16.01]` (`p=0.105`) |
| `LBv2 Std 16.9K–41.8K` (`n=17`, 展開 `9.0%` / 合併 `91.0%`) | 4 択 Acc | `58.82` `[36.0, 78.4]` | `47.06` `[26.2, 69.0]` | `41.18` `[21.6, 64.0]` | `58.82` `[36.0, 78.4]` | `0.00`（不一致 `0/17`, McNemar `p=1.0`） | `+17.65 [-5.88, +41.18]` (`p=0.373`) |
| `LBv2 Ultra 76.1K–151.4K` (`n=10`, 展開 `2.3%` / 合併 `97.7%`) | 4 択 Acc | `0.0` (`10/10 OOM`) | `50.0` `[23.7, 76.3]` | `40.0` `[16.8, 68.7]` | `40.0`（`0/10 OOM`, `11.11 GiB`） | Full-KV 全件物理 OOM | `0.0`（**対 BM25 `-10.0, p=1.0`・限界**） |
| **主要 `LBv1` (`n=80`, 展開 `24.9%` / 合併 `75.1%`)** | 均等平均 | `53.67` | `41.92` | `43.78` | **`54.10`** | **`+0.43 [-0.13, +1.25]` 非劣性 PASS**（不一致 `11/80`: +6/-5） | **`+10.32 [+2.95, +17.80]` (`p=0.0062`)** |
| **非 OOM 整合 (`n=97`, 展開 `22.1%` / 合併 `77.9%`)** | 均等平均 | `54.57` | `42.82` | `43.33` | **`54.93`** | **`+0.35 [-0.10, +1.02]` 非劣性 PASS**（不一致 `11/97`: +6/-5） | **`+11.60 [+4.15, +19.38]` (`p=0.0020`)** |
| *（参考・OOM=0 点計上）全 107 問* | 均等平均 | *`49.47` (`10 OOM`)* | *`43.49` (`0 OOM`)* | *`43.02` (`0 OOM`)* | *`53.53` (`0 OOM`)* | *OOM=0 計上の参考値（品質比較は非 OOM 97 問を使用）* | *`+10.52 [+3.94, +17.63]` (`p=0.0026`)* |

- **対 BM25-RAG 統計差（非 OOM 整合）**：主要 `LBv1 (n=80)` `+12.18 [+3.13, +21.73] (p=0.0110)`、非 OOM `97` 問 `+12.11 [+3.42, +21.04] (p=0.0050)`。一方、超長文 `LBv2 Ultra (n=10)` では v0.9 `40.0` に対し BM25 `50.0`（`p=1.0`, `n=10` で統計判定不能）と上回れておらず、主要な限界として明記します。なお `151K` までは全冷ブロック（TQ4）が GPU VRAM 内に収まり（Peak `11.11 GiB`）、PCIe CPU→GPU 転送は発生していません。
- **リーク全廃 `RULER* 32K`（`n=9`、同一 ID の Full-KV / BM25 対比）**：`NIAH_MV` `100.0`（Full `100.0` / BM25 `75.0`）、`FWE` `100.0`（Full `100.0` / BM25 `100.0`）に対し、多段変数追跡 **`RULER_VT` は Full-KV `50.0`（BM25 `0.0` / v0.8 `100.0`）に対して `25.0`（`-25.0 pt`）** へ低下しました（疎 Top-2K 展開が多段参照連鎖を取りこぼす既知の弱点）。
- **Stage-1 厳密因果 KL 診断＆負対照（[proto_photon_semigroup_diag_5070ti.json](../figures/measured/proto_photon_semigroup_diag_5070ti.json) / [proto_val_45_photon_semigroup_5070ti.json](../figures/measured/proto_val_45_photon_semigroup_5070ti.json)）**：厳密因果 Prefill `pfKL = 0.00326`・24 層 GDN 最小コサイン `0.9932`・Decode Top-64 KL `0.00404`（1 スロット `tau=0`）/ `0.00235`（`tau=-1`）/ `0.00236`（Dual-Slot `tau=0`、背景破棄 `0.00265` 比 `-10.9%`）。局所展開を 0 にした純合併のみ（`NEG_pure_merge_c8`）は `Proto-Val LBv1 = 43.01`（対 Full `-13.62 pt, p=0.011`・Decode KL `0.265`）へ低下し、Prefill 中合併は `pfKL = 0.647` で 24 層 GDN が崩壊することを確認しています。
- **他アーキテクチャでの小規模予備確認（[v09_cross_arch_transfer_5070ti.json](../figures/measured/v09_cross_arch_transfer_5070ti.json)）**：
  - `Qwen/Qwen2.5-3B-Instruct`（Pure Dense 36 層 GQA・`n=12` 予備確認）：初回転移で崩壊した原因（同チャンク因果マスク欠落＋非 QK-Norm `L0` の `||k||=196.6` 量子化誤差）の診断を経て `has_qk_norm` による先頭 2 層 BF16 保持規則を追加したため、Zero-Tuning ではありません。修正後は Full-KV `56.16` / BM25 `44.75` → **Lux v0.9 `56.63`（差 `+0.47 [-1.64, +3.04], p=1.0`, 対 BM25 `+11.88`, `2.08×` KV 圧縮）**。
  - `thinkingmachines/Inkling-2-Mini`（Pure-NoPE Looped 128-Expert MoE・オフロード前提・動作確認）：HotpotQA `n=6` 平均 `72.73`（うち Full-KV 対照ありは `n=2` パイロットのみ：Full `54.76` / BM25 `50.00` / v0.8 `50.00` / v0.9 `50.00`；残り 4 問は比較対象なしの単独確認）、Full-KV が OOM する 32K バイリンガル Needle（易しい検索動作確認）で `EN=True, JA=True`（`13.24 GiB`, `2.34×`）。

### 2.1（参考：v0.8.0 監査記録）完全未見 Held-Out 107 問

![Lux v0.8.0 監査準拠 Held-Out 107 問＆Pure Dense Qwen2.5-3B 実測](../figures/measured/lux_v08_quality_and_model2_5070ti.png)

単一の固定構成（`Sched A`、Selective `k8v4 d>=0.50`、適応再 Prefill 予算 `min(3840, max(1536, int(0.06 * doc_len)))`、深層多層合意、`preserve_section_headers=False`、大小文字区別 MCQ 抽出、公式 Levenshtein `fuzz.ratio` 採点、検索語リークを全廃した `RULER*` `retrieval_query == q_body`、人工 `0.96` メモリ上限なし）で、Original Full-KV、同予算 Okapi BM25-RAG（無改造 Full-KV）、および Lux v0.8 の 3 方式を全設問で比較しました。

生ログ：[qwen35_5070ti_v08_heldout_report.json](../figures/measured/qwen35_5070ti_v08_heldout_report.json)（開発用 57 問と 0 件重複）。

| 評価グループ（未見問数） | 指標 | Original Full-KV | 同予算 BM25-RAG (Full-KV) | Lux v0.8（単一構成） | Lux vs Full-KV（95% CI / p値） | Lux vs BM25-RAG（95% CI / p値） | Lux 平均 GPU スロット（削減率） |
| :--- | :---: | ---: | ---: | ---: | :--- | :--- | ---: |
| `LBv1 HotpotQA` (`n=20`) | F1 | `50.36` | `30.24` | `43.79` | `-6.57` `[-24.0, +10.0]` (`p=0.623`) | **`+13.55`** `[-7.0, +34.5]` (`p=0.221`) | `1,632` (`5.8×`) |
| `LBv1 2WikiMQA` (`n=20`) | F1 | `58.69` | `38.33` | `46.47` | `-12.22` `[-32.2, +5.0]` (`p=0.382`) | **`+8.13`** `[-18.0, +34.5]` (`p=0.593`) | `1,628` (`5.5×`) |
| `LBv1 MultiFieldQA` (`n=20`) | F1 | `52.36` | `45.50` | `37.18` | `-15.19` `[-27.2, -5.0]` (`p=0.015`) | `-8.32` `[-21.2, +3.8]` (`p=0.238`) | `1,633` (`5.2×`) |
| `LBv1 RepoBench-P` (`n=20`) | `fuzz.ratio` | `53.28` | `53.60` | `47.70` | `-5.58` `[-14.3, +0.2]` (`p=0.106`) | `-5.90` `[-17.1, +4.8]` (`p=0.313`) | `2,555` (`3.9×`) |
| `LBv2 Std 12K–48K` (`n=17`) | 4 択 Acc | `58.82` `[36.0, 78.4]` | `47.06` `[26.2, 69.0]` | `41.18` `[21.6, 64.0]` | `-17.65` `[-41.2, +5.9]` (`p=0.373`) | `-5.88` `[-29.4, +17.7]` (`p=1.000`) | `2,006` (`13.1×`) |
| `LBv2 Ultra 82K–135K` (`n=10`) | 4 択 Acc | `0.0` (`10/10 OOM`) | `50.0` `[23.7, 76.3]` | `40.0` `[16.8, 68.7]` | Full-KV 全件物理 OOM | `-10.0` `[-30.0, 0.0]` (`p=1.000`) | `4,209` (`24.8×`) |
| **非 OOM 整合プール (`n=97`)** | 均等平均 | **`54.57`** | `42.82` | **`43.33`**（Full-KV 比 `79.4%`） | **`-11.25`** `[-19.1, -3.8]` (`p=0.0032`) | `+0.51` `[-8.7, +9.7]` (`p=0.921`) | — |
| **全 107 問プール（OOM=0 含）** | 均等平均 | `49.47` (`10/107 OOM`) | `43.49` (`0 OOM`) | `43.02` (`0 OOM`) | Full-KV 10 件 OOM | `-0.47` `[-8.9, +7.9]` (`p=0.914`) | — |

未見 Held-Out から判明した実態として、マルチホップ推論（`HotpotQA` + `2WikiMQA` 計 40 問）では、圧縮 KV の意味走査＋2-Hop ブリッジにより同予算の純語彙 BM25-RAG を `+8.1〜+13.6 pt` 上回り、Full-KV の `79–87%` を維持しました。一方、単一文書・コード・4 択（`MultiFieldQA`・`RepoBench-P`・`LBv2`）の未見データでは、過去の `Dev-57` 調整による過適合が露呈し、非 OOM 97 問全体では Full-KV を `-11.25 pt`（`p=0.0032`）下回り、同予算 BM25-RAG とは統計的同等（`+0.51 pt`, `p=0.921`）でした。

### 2.2 開発用 57 問（単一固定構成での再計測＋`Raw-Promote-Only` アブレーション）

生ログ：[qwen35_5070ti_v08_audit_clean_dev57.json](../figures/measured/qwen35_5070ti_v08_audit_clean_dev57.json)。

| 評価グループ（問数） | 指標 | Original Full-KV | 同予算 BM25-RAG | Lux Raw-Promote-Only（再 Prefill なし） | Lux v0.8（単一構成） | Lux 平均 GPU スロット（削減率） |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `LBv1 HotpotQA` (`n=6`) | F1 | `83.33` | `33.33` | `66.67` | `83.33` | `1,629` (`5.7×`) |
| `LBv1 2WikiMQA` (`n=6`) | F1 | `54.17` | `37.50` | — | `53.70` | `1,612` (`5.8×`) |
| `LBv1 MultiFieldQA` (`n=6`) | F1 | `55.03` | `56.00` | `57.30` | `52.88` | `1,615` (`5.1×`) |
| `LBv1 RepoBench-P` (`n=6`) | `fuzz.ratio` | `55.98` | `67.14` | — | `65.58` | `2,781` (`3.5×`) |
| `LBv1 GovReport` (`n=6`) | ROUGE-L | `11.99` | `9.68` | — | `11.32` | `1,612` (`4.4×`) |
| `LBv2 Std 12K–58K` (`n=12`) | 4 択 Acc | `33.33` (`0/12 OOM`) | `33.33` | — | `33.33` `[13.8, 60.9]` | `2,112` (`13.7×`) |
| `LBv2 Ultra 100K–144K` (`n=6`) | 4 択 Acc | `0.0` (`6/6 OOM`) | `66.67` `[30.0, 90.3]` | — | `33.33` `[9.7, 70.0]` | `4,125` (`28.4×`) |
| `RULER* VT 32K`（リーク全廃, `n=3`） | Acc | `50.0` | `0.0` | — | **`100.0`** | `2,132` (`15.5×`) |
| `RULER* NIAH-MV 32K`（リーク全廃, `n=3`） | Acc | `100.0` | `75.0` | — | `100.0` | `2,148` (`15.4×`) |
| `RULER* FWE 32K`（リーク全廃, `n=3`） | Acc | `100.0` | `100.0` | — | `100.0` | `2,367` (`15.4×`) |
| **非 OOM 整合プール (`n=51`)** | 均等平均 | `53.20` | `42.10` | — | `56.88`（対 Full `p=0.521` / 対 BM25 `p=0.010`） | — |
| **全 57 問プール（OOM=0 含）** | 均等平均 | `47.60` (`6/57 OOM`) | `44.68` (`0 OOM`) | — | `54.40` (`0 OOM`, 対 BM25 `p=0.092`) | — |

> 注記：再 Prefill なしの `Raw-Promote-Only`（CPU `k8v4` から GPU へ Raw ブロックを昇格するだけで DeltaNet 巻き戻し・再 Prefill を行わない方式）でも、`HotpotQA 66.67`（BM25 `33.33` 超え）・`MultiFieldQA 57.30`（Full-KV `55.03` 同等）が得られます。また、検索語リークを完全除去した `RULER_VT 32K`（`retrieval_query == q_body`、4 変数すべてが質問文に含まれない設計）では純語彙 BM25 が `0.0%` に落ち込むのに対し、Lux は `100.0%` を維持しました。なお、過去の `v0.4/v0.5/v0.7` で報告していた `LBv2 Ultra 83.3%` は、旧 `active_dirty` バグおよび小文字 `"a"` 誤抽出の影響が判明したため `†撤回` 済みです。

## 3. 真の物理 OOM 境界・同条件 CUDAGraph 速度比較・投機デコード実態

![Lux v0.8.0 → v0.9.0 監査準拠サマリー](../figures/measured/lux_v09_vs_v08_gains_5070ti.png)

生ログ：[lux_v08_fair_speed_oom_and_sleep_5070ti.json](../figures/measured/lux_v08_fair_speed_oom_and_sleep_5070ti.json)（人工 `0.96` 上限なし、OOM 決め打ちスキップ全廃、全条件実走）。

### 3.1 `Qwen/Qwen3.5-4B`（BF16・`B=1, K=1`、RTX 5070 Ti `16 GiB / 896 GB/s`）

| 文脈長 | `box-xray` Full-KV 帯域上限 | Original Full-KV Python (`B=1, K=1`) | Full-KV Static CUDAGraph (`B=1, K=1`)* | Lux v0.8 CUDAGraph (`B=1, K=1`, `Sched C3`) | 同一 CG 内比（`box-xray` 理想純 KV 上限） |
| ---: | ---: | :--- | :--- | :--- | :--- |
| `1,024` | `96.0 tok/s` | `28.11 tok/s` (`8.90 GiB`) | `67.36 tok/s` (`9.12 GiB`, `70%`) | `66.34 tok/s` (`9.14 GiB`, `69%`) | `0.99×` (`1.00×`) |
| `4,096` | `95.0 tok/s` | `27.92 tok/s` (`9.49 GiB`) | `56.79 tok/s` (`9.88 GiB`, `60%`) | `66.49 tok/s` (`9.77 GiB`, `69%`) | `1.17×` (`1.01×`) |
| `16,384` | `91.2 tok/s` | `20.78 tok/s` (`10.17 GiB`) | `35.51 tok/s` (`11.09 GiB`, `39%`) | `66.50 tok/s` (`10.26 GiB`, `69%`) | `1.87×` (`1.06×`) |
| `32,768` | `86.6 tok/s` | `13.51 tok/s` (`12.03 GiB`) | `23.66 tok/s` (`13.01 GiB`, `27%`) | `66.43 tok/s` (`10.90 GiB`, `69%`) | `2.81×` (`1.11×`) |
| `49,152` | `82.4 tok/s` | `0.76 tok/s` (`14.05 GiB`, WDDM 急落) | `4.93 tok/s` (`15.09 GiB`) | `66.48 tok/s` (`11.55 GiB`, `69%`) | `13.48×`（WDDM 退避影響） |
| `65,536` | `78.6 tok/s` | `0.55 tok/s` (`16.07 GiB`, 16 GiB 超過) | **OOM** (`>16 GiB`) | `66.43 tok/s` (`12.06 GiB`, `69%`) | Full-KV 16 GiB 超過 |
| `98,304` | `72.0 tok/s` | **OOM** (`>16 GiB`) | **OOM** (`>16 GiB`) | `66.51 tok/s` (`12.07 GiB`, `69%`) | Full-KV OOM |

> *`box-xray` 算術との乖離理由の明示：`Full-KV Static CUDAGraph` が `16K–32K` で `35.5 → 23.7 tok/s` へ低下し、同一ハーネス比が `box-xray` 理想 FlashAttention 純 KV 上限（`32K: 1.11×`）を上回ったのは、Windows PyTorch SDPA において加算バイアス `attn_mask=bias`＋`repeat_interleave(4)`（4 倍の KV HBM 展開）が FlashAttention を無効化するためです。理想的な FlashAttention Full-KV 実装に対する純 KV 圧縮のみの理論加速は `32K` で最大 `1.11×` です。

### 3.2 投機デコード `K=4/8`（非転写 vs 転写）および静的複製バッチ `B=24`（`Qwen3.5-4B`）

| モード・課題条件（文脈長） | 比較基準（Lux `K=1`） | 実測速度 | 受理率 / `tok/pass` | Lux `K=1` トークン ID 一致 | 出所 JSON |
| :--- | ---: | ---: | ---: | :---: | :--- |
| **非転写・自由要約**（HotpotQA `6,135 tok`、プロンプト PLD のみ） | `66.41 tok/s` | **`72.89 tok/s`**（`1.10×`） | `16.7%` / `1.33` | `False`（BF16 `M=1` vs `M=K+1` 丸め差で分岐） | [fair_speed_sleep.json](../figures/measured/lux_v08_fair_speed_oom_and_sleep_5070ti.json) |
| **実証拠転写・構造抽出**（1.05M 文書、証拠＋質問 PLD） | `63.38 tok/s` | `315.00 tok/s`（`4.97×`） | `91.0%` / `7.07` | `True`（`106/106`、Lux `K=1` と一致） | [v08_carbon_raw.json](../figures/measured/qwen35_5070ti_v08_carbon_contract_raw.json) |
| **Verbatim 上限参考**（1.05M、drafter に `greedy_ids` 投入） | `63.38 tok/s` | `348.78 tok/s`（上限参考） | `100.0%` / `7.57` | `True`（検証パス天井計測） | [v08_carbon_raw.json](../figures/measured/qwen35_5070ti_v08_carbon_contract_raw.json) |
| **静的複製バッチ `B=24`**（1.05M 同一文脈を `expand(24)` 複製・総計 `25.3M tok`） | `63.38 tok/s` (`B=1`) | **合計 `519.22 tok/s`**（**1 本 `21.63 tok/s`**、`15.39 GiB`） | 投機なし（`K=1`） | `True`（`B=1` と一致） | [v08_carbon_raw.json](../figures/measured/qwen35_5070ti_v08_carbon_contract_raw.json) |
| **v0.9 P3 単流 `B=1, K=1`**（GQA-Folded ゼロコピー CUDAGraph、`32K` VRAM 内 `S_cap=512`・PCIe 転送なし） | `59.51`（旧 repeat） | **`73.74 tok/s`**（`76.5%` 効率、`9.09 GiB`） / `Qwen2.5-3B: 101.74 tok/s`（`70.4%`） | 投機なし（`K=1`） | `True`（`8/8` 一致） | [proto_p3_gqa_decode_5070ti.json](../figures/measured/proto_p3_gqa_decode_5070ti.json) |
| **v0.9 独立オプション：Native MTP + Hybrid PLD8/MTP3**（`Qwen3.5` 同梱 `230 MiB` 凍結 `mtp.*`、非転写 3 課題） | `73.34–73.92` (`P3 K=1`) | **`106.94–133.95 tok/s`**（`1.45–1.82×`；6K 非転写 QA `106.94`, `exact_k1=True`） | `51.6–67.1%` / `2.65–3.57` | 6K QA `True`（短文 BF16 分岐あり） | [proto_p4_mtp_spec_5070ti.json](../figures/measured/proto_p4_mtp_spec_5070ti.json) |
| **v0.9 独立オプション：Hybrid PLD8/MTP3（転写抽出 6K）** | `73.76` (`P3 K=1`) | **`353.51 tok/s`**（`4.79×`） | `98.5%` / `8.33` | `True`（`exact_k1=True`） | [proto_p4_mtp_spec_5070ti.json](../figures/measured/proto_p4_mtp_spec_5070ti.json) |

### 3.3 `Qwen/Qwen2.5-3B-Instruct`（Pure Dense 36/36 Full-Attention・BF16、`B=1, K=1`）

| 文脈長 | `box-xray` 帯域上限 | Original Full-KV Python (`B=1, K=1`) | Full-KV CUDAGraph (`B=1, K=1`) | Lux v0.8 CUDAGraph (`B=1, K=1`, `Sched C3`) | 備考 |
| ---: | ---: | :--- | :--- | :--- | :--- |
| `4,096` | `141.2 tok/s` | `28.38 tok/s` (`6.28 GiB`) | `41.67 tok/s` (`6.63 GiB`) | `65.29 tok/s` (`6.62 GiB`) | — |
| `32,768` | `121.4 tok/s` | `9.88 tok/s` (`7.89 GiB`) | `8.89 tok/s` (`10.14 GiB`) | `65.08 tok/s` (`7.68 GiB`) | 理想純 KV 上限 `1.19×` |
| `65,536` | `104.7 tok/s` | `4.58 tok/s` (`10.88 GiB`) | `4.69 tok/s` (`14.25 GiB`) | `63.91 tok/s` (`8.89 GiB`) | Full-KV 64K 実走完走 |
| `131,072` | `82.1 tok/s` | **`0.29 tok/s` (`15.97 GiB`, 16 GiB 境界 WDDM 退避)** | **OOM** (`>16 GiB`) | **`64.99 tok/s` (`11.15 GiB`)** | 131K 実走（決め打ち廃止） |
| `262,144` | `57.3 tok/s` | **OOM** (`>16 GiB`) | **OOM** (`>16 GiB`) | **`64.87 tok/s` (`11.18 GiB`)** | 264K 物理 OOM 確認 |
| `1,052,826` | — | **OOM** (`>16 GiB`) | **OOM** | `B=1 K=1: 55.1` / `Spec K=4/8 (転写): 306.44 tok/s` (`92.9%` 受理) / `静的 B=24: 267.5 tok/s` (`10.05 GiB`) | `1.05M` 文書を処理し約 `1.2K` 再 Prefill 文脈で回答；GPU スロット `543.0×`（`1,939`）・CPU バッキング `7.48 GiB`（[qwen25_1m_raw.json](../figures/measured/qwen25_3b_5070ti_v08_1m_dense_raw.json)） |

## 4. 1.05M コンテキスト Host+GPU 総 KV メモリ会計（v0.1 → v0.9）

![Lux v0.1 → v0.9 (PHOTON 着想 2 階層半群) 1.05M キャッシュ進化比較](../figures/measured/lux_v01_to_v09_1m_cache_evolution_5070ti.png)

`Qwen/Qwen3.5-4B`・`1,052,708` トークン時の全テンソル実測内訳は次のとおりです（[lux_v08_fair_speed_oom_and_sleep_5070ti.json](../figures/measured/lux_v08_fair_speed_oom_and_sleep_5070ti.json)）。

| 構成項目（1,052,708 tok、BF16 Full-KV 換算 `32.126 GiB`） | 実測容量（`GiB`） | 対 BF16 Full-KV 削減比 | 備考 |
| :--- | ---: | ---: | :--- |
| GPU KV Arena（常駐スロット `1,749〜1,786`/層） | **`0.120 GiB`** | GPU スロット比 **`589.4×〜601.9×`** | 16 GiB GPU に収まる直接要因 |
| CPU Selective `k8v4` Backing（深層 `d>=0.50` のみ・非可逆） | `6.557 GiB` | Backing 単体 **`4.90×`** | 浅層 `d<0.50` は退避破棄（Co-Refresh 再 Prefill で補完） |
| CPU 圧縮葉レコード（`compressed_t2` 全層）＋親レコード | `2.518 + 0.049 GiB` | — | 従来未計上だった葉テンソルを明示計上 |
| **Host + GPU 総 KV メモリ合計（v0.8 `Sched C3`・4/8 層破棄）** | **`9.243 GiB`** | **総メモリ比 `3.48×`** | 全テンソル合算の実質削減率 |

`v0.9.0` 2 階層半群（**全 8/8 層無破棄の量子化付きメモリ階層化**・`1,048,576` トークン実テンソル確保、[proto_photon_semigroup_1m_5070ti.json](../figures/measured/proto_photon_semigroup_1m_5070ti.json)）のメモリ会計は次のとおりです。**注意：読解品質を実測した上限は `151K`・`C=16 TQ4` までであり、下表の `1.05M` および `C=32 / TQ3-V2` はメモリ確保と走査時間の計測のみで品質は未検証です。**

| v0.9 プリセット（`1,048,576 tok`, 全 8/8 層, BF16 `32.00 GiB`） | GPU 葉＋親要約 | CPU 冷退避 | **Host+GPU 合計** | 対 BF16 削減比 | 8 層走査＋背景計算 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `photon_cum1_c16_tq4_all8L`（`C=16→1` + TQ4） | `5.002 + 0.313 GiB` | `8.125 GiB` | **`13.440 GiB`** | `2.38×` | `33.99 ms` |
| `photon_dual2_c16_tq4_all8L`（`C=16→2` + TQ4） | `7.002 + 0.313 GiB` | `8.125 GiB` | **`15.440 GiB`** | `2.07×` | `26.42 ms` |
| `photon_cum1_c32_tq4_all8L`（`C=32→1` + TQ4） | `2.501 + 0.156 GiB` | `8.125 GiB` | **`10.782 GiB`** | `2.97×` | `20.07 ms` |
| `photon_cum1_c32_tq3v2_all8L`（`C=32→1` + TQ3-V2） | `2.501 + 0.156 GiB` | `5.188 GiB` | **`7.845 GiB`** | **`4.08×`** | `20.60 ms` |

> 注記：進化グラフ上の `v0.5† / v0.6† / v0.7†` の 1M GPU スロット値（`313.2×`）は `v0.4` `Sched A` の実測を引き継いだものであり、版ごとに 1M GPU 計測をやり直したものではありません。

## 5. 完全分離アンカー 3 サイクル Sleep-Time 継続学習監査（`Qwen/Qwen3.5-4B`）

学習用アンカー（`n=4`）と評価用未見一般アンカー（`n=4`）・未見コード（`n=3`）を完全に分離（重複 0 件）し、2 チャンク圧縮 KV 読み出し時の Top-64 Logit KL を全サイクル（`0 → 1 → 2 → 3`）記録しました（[lux_v08_fair_speed_oom_and_sleep_5070ti.json](../figures/measured/lux_v08_fair_speed_oom_and_sleep_5070ti.json)）。

| サイクル | 所要時間 | ロールバック | 未知コード Held-Out KL（↓） | 学習内アンカー KL（↓） | **完全未見一般アンカー KL（↓）** |
| :---: | ---: | :---: | ---: | ---: | ---: |
| Cycle 0（ベース） | — | — | `0.6110` | `0.4588` | `0.3878` |
| Cycle 1 | `10.25 s` | `False` | `0.6089` | `0.4608` | `0.3924` |
| Cycle 2 | `9.68 s` | `False` | `0.6077` | `0.4619` | `0.4000` |
| **Cycle 3（最終）** | `9.94 s` | `False` | **`0.6063`**（`-0.0047`） | `0.4636`（`+0.0048`） | **`0.3932`**（`+0.0054` 有界ドリフト） |

> 透明性注記：完全未見一般アンカーでは忘却ゼロとならず、`+0.0054 nats` の有界ドリフトが観測されました。なお、忘却ガードを意図的に超過させた実機 GPU ロールバック検証では重み復元誤差 `0.00e+00` を確認済みです（[qwen35_5070ti_v08_carbon_contract_raw.json](../figures/measured/qwen35_5070ti_v08_carbon_contract_raw.json)）。

## 6. 第 3 実機モデル系統：Looped 128-Expert Sparse MoE `thinkingmachines/Inkling-2-Mini`

![Lux v0.8 → v0.9 Inkling-2-Mini MoE 実測](../figures/measured/lux_v09_inkling2_moe_5070ti.png)

生ログ：[inkling2_5070ti_v08_moe_raw.json](../figures/measured/inkling2_5070ti_v08_moe_raw.json)。配布重み（混合 NVFP4+MXFP8、`20.2 GB`）は RTX 5070 Ti `16 GiB` に対し「載る（オフロード前提）」となります。dense 層とループ中核 12 層（L6–17、全 48 パスの 75%）を GPU `9.48 GiB` に常駐させ、残り 12 層（L0–5・L18–23、`8.19 GiB`）を CPU ピン留め RAM に退避し各トークンで active-8 Expert のみ H2D 転送します。HF 公式 `Inkling2LoopDequantizeExperts` との数値差は `0.000e+00`（ビット厳密一致）です。

Gate 1（無圧縮パリティ・ループ KV 隔離）では L5 同入力誤差 `mean=1.15e-3, max=1.56e-2`、全 48 パス `cos=0.999903`、`exact_token_parity=True`、物理層 11 の 3 ループ KV 隔離（L11/23/35 差 `2.750 / 1.672`）、128 Expert ルータ 100% 凍結確認（`frozen_moe=True`）、`chunk=1024` Prefill `298.3 tok/s`（`12.21 GiB`）、短文 Decode `2.58 tok/s` を確認しました。Gate 2（非 HotpotQA 合成校正・純粋 NoPE 凸包監査）では 8 独立ループ平面を `16.57 s`（`192.4 KB`）で校正し、純粋 NoPE（`rotary_dim=0`）凸包監査は `G=32 / 64 / 128` すべて `0 / 12,288`（`0.0000%`）でした。

| Gate 3 文脈長（実トークン） | Original Full-KV（オフロード前提） | Lux v0.8 `Sched C3 + Selective k8v4` | Lux GPU スロット（削減率） | Lux Host+GPU 総 KV |
| ---: | :--- | :--- | ---: | ---: |
| `4K` (`3,976 tok`) | `12.20 GiB`・`2.96 tok/s`・再現 `OK` | `12.98 GiB`・`2.57 tok/s`・再現 `OK` | `851` (`4.7×`) | `132.1 MiB` |
| `16K` (`16,198 tok`) | **物理 OOM**（`>16 GiB`） | `13.01 GiB`・`2.54 tok/s`・再現 `OK` | `536` (`30.2×`) | `221.7 MiB` |
| `32K` (`32,560 tok`) | **物理 OOM**（`>16 GiB`） | `13.01 GiB`・`2.50 tok/s`・再現 `OK` | `921` (`35.4×` / Doc `36.0×`) | `373.1 MiB` |

Gate 4（`LongBench v1 HotpotQA`、時間枠内の `n=2` パイロット実測、約 `9.6K tok`）では Original Full-KV 平均 F1 `54.76`（`13.39–13.40 GiB`）、同予算 BM25-RAG `50.00`（`11.99 GiB`）、Lux v0.8 `50.00`（`13.01 GiB`・`7.8–8.7×` スロット削減）でした（`n=2` の少数確認であり、統計的有意差の主張は行いません）。

## 7. 過去世代アブレーション・Strata・PR #12・限界の開示

### 7.1 16K 4-Arm アブレーション（`Qwen3.5-4B`、動的復元なしの崩壊確認）

| 方式（16K、`Qwen3.5-4B`） | Single Needle | Multi-Needle | Multi-Hop | Global Summary | 平均 | 常駐 GPU スロット（削減率） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Full-KV | `100.0%` | `75.0%` | `100.0%` | `100.0%` | `93.8%` | `16,621` (`1.0×`) |
| Lux（動的復元あり） | `100.0%` | `75.0%` | `100.0%` | `80.0%` | `88.8%` | `2,465` (`6.7×`) |
| `Compressed-Only`（復元なし） | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `2,200` (`7.6×`) |
| `Naive 1/16` 圧縮 | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `1,171` (`14.2×`) |

### 7.2 Strata / PR #12 個別実測（`Qwen3.5-4B`、`qwen35_5070ti_v07_raw.json` 等）

有界出力 Prefill（`chunk=2048`・248K 語彙・`lm_head` 1 回のみ）は `4K` で `0.94s → 0.87s`（`+7.6%`, `-68 MiB`）、`16K` で `4.01s → 3.82s`（`+5.2%`, `-69 MiB`、`top1` 一致）でした。Strata KVA 75% Split Prefill（`32K` + Co-Refresh）は `10.76s → 8.59s`（`+25.3%`, `KL=0.0024`, `top1=1.00`）、Dual-Stream `AsyncKVPrefetcher`（8 層 H2D 重複）は `1.81 ms → 1.08 ms`（`-40.6%`）、`MessageBoundaryCache`（`32K` 最終ターン編集）は `9.00s → 0.080s`（`113.1×`）でした。

### 7.3 未計測・限界事項

同予算 Okapi BM25-RAG（Full-KV）、再 Prefill なし `Raw-Promote-Only`、背景破棄 `v0.9-noBG`（自前 Quest 相当）、および局所展開なし `NEG_pure_merge_c8` とは同一設問で実測比較しましたが、外部公開リポジトリ（`Quest` / `InfLLM` / `ShadowKV` / `RetrievalAttention` / `SnapKV` 公式実装）および単純な Full-KV CPU オフロードとの同機実測比較は未実施です。また `Qwen/Qwen3.8-Flash-Next`（512 Expert MoE）および DeepSeek MLA（`DeepSeek-V4.1-Flash` 7 分割 322.59 GB GGUF ヘッダ解析済）は CPU 自動テストまで検証済みであり、配布実重みでの GPU 実測は未実施です。`LBv2 Ultra (n=10, 76K–151K)` は `40.0`（BM25 `50.0`, `p=1.0`）、`RULER_VT 32K` は `25.0`（Full-KV `50.0` 比 `-25.0 pt`）と長文 4 択・多段参照追跡に課題が残ります。1.05M および `C=32 / TQ3-V2` は実メモリ会計のみで品質未検証、P3 `73.74 tok/s` は 32K VRAM 内固定アリーナの速度で PCIe 転送を含みません。実文書の読解能力は §2.0 の再利用 107 問非 OOM 97 問プール（`54.93` vs Full-KV `54.57`, 非劣性 PASS・不一致 `11/97`）で評価してください。

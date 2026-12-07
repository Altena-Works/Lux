# Lux 実測ベンチマーク詳細（RTX 5070 Ti 16 GB / Qwen3.5-4B）

[README に戻る](../README.md) · [アーキテクチャと詳細実装](architecture_and_internals.md) · [変更履歴](../CHANGELOG.md)

2026-12-07 に NVIDIA GeForce RTX 5070 Ti (16 GB) 上で、`Qwen/Qwen3.5-4B`（BF16、ベース重み `9.08 GB`・100% 凍結、v0.4 校正済みアダプタ [photon_r_qwen35_4b_v04.safetensors](../artifacts/photon_r_qwen35_4b_v04.safetensors)）を用いて実測した全データを掲載しています。

## 等価性検証と Zero-Breaker 実アクティベーション監査

CUDAGraph と Eager 実行の等価性検証では、全 24 層 DeltaNet および全 8 層 GPU Arena の `data_ptr()` が完全不変（`ptrs_invariant = True`）であり、Eager との 32 ステップ比較で `top1_match = 32/32` を確認しました。

また、全 8 Full-Attention 層を対象とした合計 575,680 回の v0.4 Zero-Breaker 実アクティベーション監査（[qwen35_5070ti_v04_zero_breaker_audit.json](../figures/measured/qwen35_5070ti_v04_zero_breaker_audit.json)）の結果は次のとおりです。

| 階層 | 圧縮形式 | チェック回数 | 違反件数 | `max_excess` | 質量誤差 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Leaf Dual-Slot | `32 → 2` スロット（`16x`） | 526,336 | 0（`0.0000%`） | `-0.4754` | `3.81e-6` |
| Semigroup $G=16$ | `512 → 2` スロット（`256x`） | 32,896 | 0（`0.0000%`） | `-2.3988` | `3.05e-5` |
| Semigroup $G=32$ | `1,024 → 2` スロット（`512x`） | 16,448 | 0（`0.0000%`） | `-3.2008` | `6.10e-5` |

## 1. 1K 〜 1M 系統的スケーリング比較

![Lux v0.4 vs Original Qwen3.5-4B 1K〜1M 系統的性能スケーリング](../figures/measured/lux_qwen35_5070ti_v04_scaling_overview.png)

| 入力長（実トークン） | 方式 | OOM | バイリンガル再現率 | KV 常駐スロット（削減率） | Peak VRAM | Decode 速度 | TTFT | Prefill 実効速度 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1K (1,164) | Original Full-KV | No | 100.0% | 1,212 (1.0x) | 8.85 GB | 20.81 tok/s | 1.44 s | 810 tok/s |
| 1K (1,164) | Lux v0.4 | No | 100.0% | 399 (3.0x) | 9.15 GB | 60.05 tok/s (2.89x) | 0.46 s | 2,554 tok/s |
| 4K (4,229) | Original Full-KV | No | 100.0% | 4,275 (1.0x) | 9.36 GB | 22.67 tok/s | 0.96 s | 4,420 tok/s |
| 4K (4,229) | Lux v0.4 | No | 100.0% | 400 (10.7x) | 9.22 GB | 59.98 tok/s (2.65x) | 1.50 s | 2,820 tok/s |
| 16K (16,517) | Original Full-KV | No | 100.0% | 16,567 (1.0x) | 9.91 GB | 19.04 tok/s | 3.80 s | 4,350 tok/s |
| 16K (16,517) | Lux v0.4 | No | 100.0% | 433 (38.3x) | 9.24 GB | 59.97 tok/s (3.15x) | 4.72 s | 3,498 tok/s |
| 32K (32,951) | Original Full-KV | No | 100.0% | 32,999 (1.0x) | 11.29 GB | 13.09 tok/s | 8.76 s | 3,763 tok/s |
| 32K (32,951) | Lux v0.4 | No | 100.0% | 567 (58.2x) | 9.48 GB | 60.16 tok/s (4.60x) | 11.74 s | 2,806 tok/s |
| 64K (65,409) | Original Full-KV | OOM | — | 65,409 (1.0x) | >16.0 GB | — | — | — |
| 64K (65,409) | Lux v0.4 | No | 100.0% | 625 (104.7x) | 9.66 GB | 60.01 tok/s | 18.59 s | 3,518 tok/s |
| 128K (130,966) | Original Full-KV | OOM | — | 130,966 (1.0x) | >16.0 GB | — | — | — |
| 128K (130,966) | Lux v0.4 | No | 100.0% | 792 (165.4x) | 9.67 GB | 59.92 tok/s | 37.73 s | 3,471 tok/s |
| 256K (262,008) | Original Full-KV | OOM | — | 262,008 (1.0x) | >16.0 GB | — | — | — |
| 256K (262,008) | Lux v0.4 | No | 100.0% | 1,144 (229.1x) | 9.70 GB | 59.93 tok/s | 74.23 s | 3,530 tok/s |
| 512K (523,188) | Original Full-KV | OOM | — | 523,188 (1.0x) | >16.0 GB | — | — | — |
| 512K (523,188) | Lux v0.4 | No | 100.0% | 1,845 (283.6x) | 9.43 GB | 59.81 tok/s | 148.66 s | 3,519 tok/s |
| 1M (1,045,458) | Original Full-KV | OOM | — | 1,045,458 (1.0x) | >16.0 GB | — | — | — |
| 1M (1,045,458) | Lux v0.4 | No | 100.0% | 3,338 (313.2x) | 9.59 GB | 57.07 tok/s | 312.71 s | 3,343 tok/s |

## 2. 主流・実務 57 問ベンチマーク（公式 LongBench v1 / v2 + \*RULER 準拠 32K）

![Lux v0.5 vs Original Qwen3.5-4B 主流 57 問品質比較（3 軸公正比較）](../figures/measured/qwen35_5070ti_v05_mainstream_quality.png)

![Lux v0.5 vs Original Qwen3.5-4B 主流ベンチマーク常駐 KV スロット比較](../figures/measured/qwen35_5070ti_v05_mainstream_efficiency.png)

| 評価グループ（問数） | データ出所 | 指標 | Original Full-KV | Lux v0.1 | Lux v0.3 | Lux v0.4 (Phase E) | Lux v0.5 (Phase F) | Lux v0.5 KV 削減率 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LongBench v1: HotpotQA (6) | 公式 `THUDM/LongBench` | F1 | 83.3 | 19.6 | 45.4 | 83.3 | 83.3 | 5.2x (1,765) |
| LongBench v1: 2WikiMQA (6) | 公式 `THUDM/LongBench` | F1 | 54.2 | 12.1 | 38.6 | 53.7 | 53.7 | 5.1x (1,821) |
| LongBench v1: MultiFieldQA (6) | 公式 `THUDM/LongBench` | F1 | 55.0 | 26.8 | 44.9 | 40.4 | 52.9 | 4.6x (1,772) |
| LongBench v1: RepoBench-P (6) | 公式 `THUDM/LongBench` | Sim | 58.0 | 13.2 | 50.8 | 73.4 | 75.2 | 3.4x (2,860) |
| LongBench v1: GovReport (6) | 公式 `THUDM/LongBench` | ROUGE-L | 12.0 | 11.4 | 11.3 | 11.0 | 11.2 | 4.1x (1,804) |
| LongBench v2 Std 12K–58K (12) | 公式 `THUDM/LongBench-v2` | 4択 Acc | 33.3 (1/12 OOM) | 16.7 | 25.0 | 25.0 | 25.0 | 21.8x (1,345) |
| 公開読解 6 グループ平均（非 OOM） | 公式 LongBench のみ | — | 49.31 | 17.64 | 36.00 | 47.80 | 50.21（101.8%） | — |
| LongBench v2 Ultra 80K–144K (6) | 公式 `THUDM/LongBench-v2` | 4択 Acc | 0.0 (6/6 OOM) | 16.7 | 66.7 | 83.3 | 83.3 (5/6 正答) | 107.8x (1,080 / 9.23 GB) |
| RULER\* 32K: VT (3) | \*RULER 仕様ローカル再現 | Acc | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 | 40.3x (820) |
| RULER\* 32K: NIAH-MV (3) | \*RULER 仕様ローカル再現 | Acc | 100.0 | 25.0 | 100.0 | 100.0 | 100.0 | 38.4x (861) |
| RULER\* 32K: FWE (3) | \*RULER 仕様ローカル再現 | Acc | 100.0 | 0.0 | 100.0 | 88.9 | 88.9 | 36.4x (1,006) |
| 10 グループ非加重総合平均 (57) | — | — | 54.58 (7/57 OOM) | 19.15 | 53.27 | 60.91 | 62.35 (0/57 OOM) | — |

また、人工マーカー（`TAG_EVENT:` / `RECORD:` 等）を含まないタグなし純粋 Zipf FWE + Clean 物語背景 NIAH-MV（[run_qwen35_v04_zipf_ruler_5070ti.py](../scripts/run_qwen35_v04_zipf_ruler_5070ti.py)）での追加実測でも、`Zipf_FWE` は `88.9%`（Original Full-KV `55.6%` 比 `+33.3 pt`・`23.0x` 圧縮）、`Clean_NIAH_MV` は `100.0%`（`40.3x` 圧縮）を確認しています。

<details>
<summary>v0.3.0 → v0.4.0 向上率サマリー（%）グラフ</summary>

![1. 長文読解スコアの相対変化率 — Lux v0.3.0 → v0.4](../figures/measured/lux_v04_vs_v03_delta_1_reading.png)

![2. 推論速度の向上率（Decode / Prefill）— Lux v0.3.0 → v0.4](../figures/measured/lux_v04_vs_v03_delta_2_speed.png)

![3. メモリ使用量の変化率 — Lux v0.3.0 → v0.4](../figures/measured/lux_v04_vs_v03_delta_3_memory_quality.png)

</details>

## 3. 16K 4-Arm 品質・アブレーション比較（動的 Raw 復元の必要性）

![16K 4-Arm 品質比較（Original Full-KV / Lux PHOTON-R / Compressed-Only / Naive 1/16）](../figures/measured/qwen35_5070ti_quality.png)

| 方式 | Single Needle (EN+JP) | Multi-Needle (4項目) | Multi-Hop (2-Hop) | Global Summary (5項目) | 平均スコア | 常駐 KV スロット（削減率） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Qwen3.5-4B (Full-KV) | 100.0% | 75.0% | 100.0% | 100.0% | 93.8% | 16,620.6 (1.00x) |
| Lux / PHOTON-R（動的復元あり） | 100.0% | 75.0% | 100.0% | 80.0% | 88.8% | 2,464.7 (6.74x) |
| PHOTON-R（Compressed-Only / 復元なし） | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 2,199.7 (7.56x) |
| Naive 1/16 KV 圧縮 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 1,170.9 (14.19x) |

## 4. 超巨大モデル向け Strata / Sync-Strata / ExStrata 統合ベンチマーク

![Lux v0.6 Strata / Sync-Strata / ExStrata 実測（RTX 5070 Ti）](../figures/measured/lux_v06_strata_essences_5070ti.png)

| 機構（実測条件） | ベースライン | Lux v0.6 実測 | 改善率 / 圧縮率 | 品質・パリティ（ExStrata `ε_A` ゲート） |
| :--- | ---: | ---: | ---: | :--- |
| Strata KVA 32K Prefill (`split=28/32`) + Co-Refresh | 10.76 s (3,022 tok/s) | 8.67 s (3,751 tok/s) | +24.1% (1.24x) | 再現率 `100.0%` · `KL = 0.0013` · `top1 = 1.00` |
| Strata KVA 32K Prefill (`split=24/32`, 75%) + Co-Refresh | 10.76 s (3,022 tok/s) | 8.59 s (3,786 tok/s) | +25.3% (1.25x) | 再現率 `100.0%` · `KL = 0.0024` · `top1 = 1.00` |
| Sync-Strata `k8v4` 非対称 KV 量子化（実 Qwen3.5-4B KV） | 2.00 MB (BF16) | 0.81 MB (INT8 K + INT4 V) | 2.46x 圧縮 | `K_cos = 0.99995` · `V_cos = 0.99236` |
| Strata Dual-Stream `AsyncKVPrefetcher`（8 層 H2D 重複） | 1.81 ms（直列） | 1.08 ms（二重ストリーム） | -40.6% | 厳密等価（`ready_event`/`release_event` 同期） |
| Strata `MessageBoundaryCache`（32K 最終ターン編集） | 9.00 s（毎回再 Prefill） | 0.080 s（境界再利用） | 113.1x (-99.1%) | 厳密プレフィックス一致（トークンハッシュ照合） |

## 5. Lux v0.7.0 統合実測（PR #12 / Live `k8v4` / KV-Aware Stage-2 / Phase G MCQ）

![Lux v0.7.0 RTX 5070 Ti 統合実測](../figures/measured/lux_v07_benchmark_5070ti.png)

全実測生ログは [qwen35_5070ti_v07_raw.json](../figures/measured/qwen35_5070ti_v07_raw.json) に保存しています。

### 5.1 PR #12 有界出力 Prefill（`chunk_size=2048`・248K 語彙・ウォームアップ済み）

| 入力長 | 方式 | Peak VRAM | VRAM 削減 | Prefill 時間 | 速度向上 | `lm_head` 呼び出し | `top1` 一致 |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| 4K (4,096) | Full-Logits Prefill | 10.66 GB | — | 0.94 s | — | 全チャンク全行 | — |
| 4K (4,096) | Lux v0.7 Compact | 10.59 GB | -68.0 MB | 0.87 s | +7.6% | 1 回（1 行のみ） | 一致 |
| 16K (16,384) | Full-Logits Prefill | 11.04 GB | — | 4.01 s | — | 全チャンク全行 | — |
| 16K (16,384) | Lux v0.7 Compact | 10.97 GB | -68.9 MB | 3.82 s | +5.2% | 1 回（1 行のみ） | 一致 |

### 5.2 ライブ `k8v4` CPU Raw Backing ＋ Dual-Stream 非同期昇格

| 対象条件 | BF16 換算 CPU RAM | `k8v4` 実 CPU RAM（圧縮率） | Peak GPU VRAM | TTFT | 品質 / 再現率 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| 32K バイリンガル (32,835 tok) | 1,024.0 MB | 417.2 MB (2.46x) | 9.58 GB | 9.87 s | 100.0%（`top1` 一致） |
| 128K バイリンガル (131,228 tok) | 4,105.0 MB | 1,672.4 MB (2.46x) | 9.48 GB | 38.79 s | 100.0% |
| 256K バイリンガル (259,678 tok) | 8,126.8 MB | 3,310.9 MB (2.46x) | 9.50 GB | 75.07 s | 100.0% |
| 公式 `LongBench v1`: HotpotQA (6) | BF16 比 2.45x | ライブ `k8v4` | ~9.5 GB | — | F1 `83.3`（v0.5 BF16 と完全一致） |
| 公式 `LongBench v1`: MultiFieldQA (6) | BF16 比 2.45x | ライブ `k8v4` | ~9.5 GB | — | F1 `52.9`（v0.5 BF16 と完全一致） |

### 5.3 KV-Aware Stage-2 蒸留・Zero-Breaker 監査・Phase G 公式 `LongBench v2`

KV-Aware Stage-2 蒸留（30 ステップ・`15.1 s`・[photon_r_qwen35_4b_v07.safetensors](../artifacts/photon_r_qwen35_4b_v07.safetensors)）では、v0.4 互換ロードを確認したうえで、Top-256 単位トークン Logit KL が `0.7697 → 0.0728 nats/tok`（`-90.5%`、EMA 最良 `0.0728`）へ低下しました。Zero-Breaker 実アクティベーション監査は `0 / 5,632` 違反（`0.0000%`、`max_excess = -0.019`）です。なお、Co-Refresh なしの圧縮単体 248K 全語彙 ExStrata 評価は `KL = 0.8547 nats / top1 = 77.6%` であり、凍結重みでの高品質読解には動的 Raw 復元と Co-Refresh の併用が不可欠であることを再確認しています。

フル v0.7 スタック（Phase G + `k8v4` + PR #12 + v0.7 アダプタ）での公式 `LongBench v2` 評価では、`LBv2 Ultra (80K–144K)` が `83.3%`（5/6 正答、Peak VRAM `9.49 GB`、`k8v4` CPU RAM `1.27–1.83 GB`）と v0.5 水準を完全維持しました。`LBv2 Std (12K–58K)` は `25.0%`（v0.5 と同率・回帰ゼロ、Full-KV `33.3%`）です。

## 測定結果を読む際の注意点（限界とデータ出所）

- 圧縮単体での崩壊と圧縮率の前提：上記 16K アブレーションおよび v0.7 の圧縮単体 ExStrata 評価のとおり、動的 Raw 復元を切った `Compressed-Only` では品質が大きく低下します。Lux の読解性能は、圧縮 KV による大域走査、Zero-Breaker 保証、および CPU 側 `k8v4` バッキングからの動的 Raw 復元と Clean-State Co-Refresh の組み合わせによって成り立っています。表中の `313.2x` は GPU 常駐 KV スロットの削減率であり、単流 Decode の実測高速化は `32K` で `4.60x` です。
- 多択読解の残差：Phase F により `MultiFieldQA` は `40.4 → 52.9`（Full-KV `55.0` の `96.2%`）へ回復し、公開読解 6 群平均も `50.21`（Full-KV `49.31` の `101.8%`）に到達しましたが、`LongBench v2 Std`（`25.0` vs Full-KV `33.3`）の 12K–58K 長文 4 択推論には改善余地が残っています。
- データ出所の区別：`LongBench v1`（30 問）と `LongBench v2`（18 問）は HuggingFace の公開実データをそのまま使用しています。一方、`*RULER-Style 32K`（9 問）と純粋 Zipf 32K（6 問）は NVIDIA RULER のタスク仕様に沿ってローカルで生成した再現ハーネスでの計測であり、1K〜1M および `k8v4` 32K〜256K の `100.0%` 再現率は英日 2 件の固有値抽出課題（合成 NIAH）での結果です。
- 実測対象モデル：GPU 実機での大規模ベンチマークが完了しているモデルは `Qwen/Qwen3.5-4B` です。`Inkling-2-Mini`（Looped + MoE）、`Qwen3.8-Flash-Next`（3:1 Hybrid + 512 Expert MoE）、および DeepSeek MLA は CPU 自動テストで無圧縮厳密一致や圧縮推論まで検証済みであり、`DeepSeek-V4.1-Flash`（7 分割 322.59 GB GGUF）はヘッダ・シャード整合性解析とマニフェスト出力まで検証済みですが、これらの配布実重みでの GPU 実測は未実施です。

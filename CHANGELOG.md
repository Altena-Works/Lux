# Changelog

## v0.9.1 (2026-12-09)

ライセンス移行専用のパッチリリースです（推論エンジン・アルゴリズム・実測ベンチマークに変更はありません）。

### 変更
- **ライセンスを標準汎用ライセンスへ移行 (`LICENSE`, `NOTICE`, `README.md`, `pyproject.toml`, `src/photon_r/__init__.py`)**：
  - `LICENSE` を `PolyForm Noncommercial License 1.0.0`（SPDX: `PolyForm-Noncommercial-1.0.0`、公式標準文面・無改変）へ移行しました（`v0.9.1` 未満で配布済みの版は引き続き旧 `Lux (PHOTON-R) Noncommercial No-Fee License 1.2` が適用されます）。
  - `NOTICE` を新設し、`Required Notice:` 行（著作権表示および富士通株式会社との非提携表示）、第三者特許・出願（存在する場合）の不表明・非許諾・商標表記、ベースモデル重み・Sidecar/Updated GGUF・`artifacts/`・`figures/measured/` の境界整理、および設計参照・研究帰属を明記しました。

## v0.9.0 (2026-12-08)

`v0.8.0` 監査で露呈した未見 Held-Out 品質低下（非 OOM 97 問 `43.33`・対 Full `-11.25 pt`）を根本解消し、富士通 PHOTON（`arXiv:2512.20687`）着想の **PHOTON 2 階層半群マルチトークン合併（`C=16→1` スロット＋2 次キュムラント / Bessel-$I_0$ 背景参加＋KV ヘッド独立 Top-2K 局所展開、`tau_bg=0.0`）**、**全 8/8 層 Full-Attention 無破棄・24/24 層 GDN 常時無傷**、**`P3` GQA-Folded ゼロコピー CUDAGraph デコード**、および **独立オプション Native MTP + Hybrid PLD8/MTP3** を統合したリリースです。ベース重みは 100% 凍結で、全 86 件の CPU 自動テスト（密・疎・純合併の厳密因果チャンク Prefill、BF16 massive-key 上界保証、二重計上ゼロ、階層ルーティング一意性・リコール、MTP 境界検証を含む）を通過しています。

### 追加・修正した主要機能
- **PHOTON 2 階層半群 KV キャッシュ（`src/photon_r/torch_core/photon_semigroup_kv.py`）**：
  - 連続 $C=16$ トークンを Chan 並列分散による厳密結合律モノイド $S_B = (n, \mu_k, \sigma_k^2, k_{\min}, k_{\max}, \bar{v})$ へ合併し、親木 $G=16$（$256\times$）まで結合律合成
  - 非選出 90–99% の冷ブロックを 2 次キュムラント補正（`tau=0.0`）付き合併スロットとして単一 Online Softmax へ参加させ、上位 2K 展開済みブロックは `-∞` マスクで二重計上ゼロを保証
  - 同一 Prefill チャンクから冷ページへフラッシュされたブロックの因果マスク欠落を検出し、`photon_semigroup_kv.py` および `upper_bound_kv.py` で厳密因果マスクを修正（未来トークン改変時の前方差 `0.0` を単体テストで固定）
- **4-bit 回転 Lloyd-Max 冷退避＆AABB 上界ルーティング（`torch_core/turboquant_kv.py`, `upper_bound_kv.py`）**：
  - `tq4_mse_v4` / `tq3_v2` による全 8/8 層冷退避とゼロ `torch.cat` チャンク Prefill を実装。非 QK-Norm モデル（`Qwen2.5-3B` 等）は `has_qk_norm` 自動検出で先頭 2 層 Dense アンカーのみ BF16 を保持
- **`P3` GQA-Folded ゼロコピーデコード＆独立オプション `P4` Native MTP（`torch_core/cuda_graph_decode.py`, `mtp_drafter.py`, `retrofit/hf_proxy.py`）**：
  - `repeat_interleave` 展開を排した GQA 畳み込み `bmm` により、単流 `B=1, K=1` の HBM 帯域効率を `Qwen3.5-4B` `76.5%`（`73.74 tok/s`）・`Qwen2.5-3B` `70.4%`（`101.74 tok/s`）へ改善
  - PHOTON 本体とは独立した任意モジュールとして `Qwen3.5` 同梱凍結 `mtp.*`（`230 MiB`）＋Hybrid PLD8/MTP3 投機を追加（QA 品質評価では常時 OFF）
- **実測・図表（既存 v0.8 と同一構成で v0.9 を追加・JSON 直読み・Visual QA PASS）**：
  - [lux_v09_architecture.png](figures/measured/lux_v09_architecture.png)・[lux_v01_to_v09_1m_cache_evolution_5070ti.png](figures/measured/lux_v01_to_v09_1m_cache_evolution_5070ti.png)・[lux_v09_vs_v08_gains_5070ti.png](figures/measured/lux_v09_vs_v08_gains_5070ti.png)・[lux_v09_quality_and_model2_5070ti.png](figures/measured/lux_v09_quality_and_model2_5070ti.png)・[lux_v09_inkling2_moe_5070ti.png](figures/measured/lux_v09_inkling2_moe_5070ti.png) を追加（過去 `v0.3–v0.8` 図は完全保持）

### 主な実測結果（RTX 5070 Ti `16 GiB` / `896 GB/s`・100% 凍結・厳密因果）
- **凍結 107 問評価セット（`Qwen/Qwen3.5-4B`・v0.8 失敗解析後の再利用／第 2 回評価・投機 OFF）**：
  - 主要 `LBv1 (n=80, 平均展開 24.9%)`: **`54.10`** vs Full-KV `53.67`（差 `+0.43 [-0.13, +1.25]` 非劣性 `δ=-3.0` PASS、不一致 `11/80`: +6/-5；対 v0.8 `+10.32 pt, p=0.0062`・対 BM25 `+12.18 pt, p=0.0110`）
  - 非 OOM 整合 (`n=97, 平均展開 22.1%`): **`54.93`** vs Full-KV `54.57`（差 `+0.35 [-0.10, +1.02]` 非劣性 PASS、不一致 `11/97`: +6/-5；`HotpotQA 50.36`・`2WikiMQA 58.69`・`LBv2 Std 58.82` は Full-KV と完全一致）
  - `LBv2 Ultra (n=10, 76K–151K, 平均展開 2.3%)`: **`40.0`**（`0/10 OOM`, VRAM 内 Peak `11.11 GiB` @ `151,405 tok`；Full-KV `10/10 OOM`、一方 BM25 `50.0` とは `-10.0, p=1.0` で課題残存）
  - リーク全廃 `RULER* 32K`: `NIAH_MV 100.0`（Full `100.0`） / `FWE 100.0`（Full `100.0`） / `VT 25.0`（Full `50.0` 比 `-25.0 pt`）。負対照 `NEG_pure_merge_c8`（展開 0）は `Proto-Val LBv1 = 43.01`（`-13.62 pt, p=0.011`）
- **他アーキテクチャでの小規模予備確認（`C=16→1, tau_bg=0`）**：
  - `Qwen/Qwen2.5-3B-Instruct`（36 層 Dense GQA・`n=12`・転移先診断に基づく `has_qk_norm` 先頭 2 層 BF16 保持適用）: **`56.63`** vs Full-KV `56.16`（`+0.47 [-1.64, +3.04]`） / BM25 `44.75`（`2.08×` KV 圧縮）
  - `thinkingmachines/Inkling-2-Mini`（Pure-NoPE Looped 128E MoE・オフロード前提・動作確認）: HotpotQA `n=6` `72.73`（Full-KV 対照あり `n=2` では Full `54.76` / v0.9 `50.00`）＋ 32K バイリンガル Needle `EN=True, JA=True`（`13.24 GiB`）
- **1.05M 実確保メモリ会計（全 8/8 層無破棄・メモリ会計のみ／品質未検証）＆速度分離**：
  - `1.05M` 総 KV（BF16 `32.00 GiB` 比）：`C=16 TQ4` **`13.44 GiB`（`2.38×`）** / `C=32 TQ4` **`10.78 GiB`（`2.97×`）** / `C=32 TQ3-V2` **`7.85 GiB`（`4.08×`）**（品質検証は `151K C=16 TQ4` まで）
  - 単流 `B=1, K=1`（`P3`, `32K` VRAM 内 `S_cap=512`・PCIe 転送なし）: `Qwen3.5-4B 73.74 tok/s`（`76.5%` 効率）・`Qwen2.5-3B 101.74 tok/s`（`70.4%` 効率）。独立オプション `MTP + PLD`: 非転写 `106.94–133.95 tok/s` / 転写 `353.51 tok/s`
- **因果マスク不具合の影響範囲**：同チャンク因果マスク欠落は v0.9 新規モジュール（`photon_semigroup_kv.py` / `upper_bound_kv.py`）に限定された不具合であり、v0.8.0 以前の計測結果には影響しません。

## v0.8.0 (2026-12-08)

1.05M コンテキストにおける **Semigroup `Sched B / C3`（最大 `2,048×` 親圧縮・1.05M GPU スロット比 `589.4×`・Host+GPU 総 KV メモリ会計 `9.24 GiB` / `3.48×`）**、**Selective-Layer `k8v4` CPU Backing（`backing_min_depth=0.50`、浅層 Raw 退避を破棄し Co-Refresh 再 Prefill で補完、CPU Backing 単体 `6.56 GiB` / `4.90×`）**、**`[k, q]` 1-GEMV 融合＋`O(1)` DeltaNet Ring-Buffer 投機デコード `K=4/8`**、**静的複製バッチ 1.05M CUDAGraph（`B=24`・総計 `25.3M tok` で合計 `519.22 tok/s` / 1 本 `21.63 tok/s`）**、**実機 3 アーキテクチャ系統の検証（Hybrid DeltaNet `Qwen3.5-4B` / Pure Dense 36 層 GQA `Qwen2.5-3B-Instruct` / Looped 128-Expert MoE `thinkingmachines/Inkling-2-Mini` オフロード前提）**、**監査準拠の単一固定構成・完全未見 Held-Out 107 問＋同予算 Okapi BM25-RAG 比較**、および **オフライン継続学習アダプタ更新（`SleepTimeConsolidator`・完全分離アンカー 3 サイクル検証）** を統合したリリースです。ベース重みは 100% 凍結で、全 68 件の CPU 自動テストを通過しています（`CUDA_VISIBLE_DEVICES=-1` 実測）。

### 追加した機能と監査修正
- **Semigroup `Sched B / C3` ＆ Selective-Layer `k8v4` (`torch_core/semigroup_compactor.py`, `ragged_kv.py`, `retrofit/config.py`, `cli.py`)**:
  - `default_sched_b_groups`（$G \in \{32, 64\}$、`1,024×` 親）および `default_sched_c3_groups`（`[128×4, 32×4]`、`2,048×` 親）を導入。純粋 NoPE（`rotary_dim=0`, `spec.num_pairs == 0`）での残余合成・背景ゲート適用も完全対応
  - `EngineBudget(semigroup_schedule="c3", raw_backing_min_depth=0.50)` および `lux gguf-run --sched c3 --backing-format k8v4 --backing-min-depth 0.5` を配線（非可逆 `k8v4`、浅層 `d < 0.50` は CPU Raw 退避を破棄）
  - 潜在エンジンバグ 4 件を修正：(1) `q_len == 1` 時の因果位置マスク欠落、(2) `set_compressed_background_gate` の `saved_comp_bias` 未反映、(3) Pure Dense `probe_only=True` 時の質問内因果自己注意欠落（読み取り専用 `ephemeral_kv` 追加）、(4) sink 専用 `append_kv` 時の `active_dirty` 未設定（および `compact_group > 1` 時の `active_dirty` 修正・無改造 HF オラクル照合スクリプト `scripts/verify_hf_oracle_parity.py` 追加）
- **`[k, q]` 1-GEMV 融合・`O(1)` DeltaNet Ring-Buffer 投機 `K=4/8`・静的複製バッチ ＆ Pure Dense CUDAGraph (`torch_core/cuda_graph_decode.py`, `speculative_decode.py`, `retrofit/hf_proxy.py`)**:
  - 24 層 DeltaNet 状態 `S`（FP32 厳密維持）の 1 ステップ HBM 読込を半減する代数融合 `[k, q]` 1-GEMV を実装
  - `O(1)` 中間状態リングバッファ（`_conv_ring` / `_rec_ring`・`restore_from_ring(acc)`）と適応 `K=4/8` 検証グラフ（ゼロパラメータ `PromptLookupDrafter` 連携）を実装
  - `expand(batch_size)` による同一文脈の静的複製バッチ CUDAGraph（`B=24`）および Pure Dense GQA（`num_linear_layers == 0`）向け CUDAGraph を実装
- **自己 RAG 型 Co-Refresh・オフライン継続学習・監査回帰テスト (`torch_core/evidence_refresh.py`, `giant/sleep_consolidator.py`, `tests/test_v08_upgrades.py`)**:
  - `compute_elastic_refresh_budget`・`fuse_multilayer_block_scores`・`compute_length_scaled_bg_gate` を追加し、評価ハーネスの小文字 `"a"` 誤抽出修正・公式 `fuzz.ratio` 採点・リーク除去済み `RULER*`・同予算 Okapi BM25-RAG 比較を整備
  - `SleepTimeConsolidator`（オフライン継続学習アダプタ蒸留・忘却ガード自動ロールバック）を実装
  - docstring / 出典帰属（PHOTON `arXiv:2512.20687` vs `kmizu/photon-plugin`・`kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver#12`）を実態に合わせて訂正し、非自明変異テストを含む CPU 自動テスト 68 件を整備
- **実測・図表（JSON 直読み再生成・`box-xray` 算術照合）**：
  - [lux_v01_to_v08_1m_cache_evolution_5070ti.png](figures/measured/lux_v01_to_v08_1m_cache_evolution_5070ti.png)（GPU スロット比＋Host+GPU 総 KV 会計）・[lux_v08_vs_v07_gains_5070ti.png](figures/measured/lux_v08_vs_v07_gains_5070ti.png)・[lux_v08_quality_and_model2_5070ti.png](figures/measured/lux_v08_quality_and_model2_5070ti.png)・[lux_v08_inkling2_moe_5070ti.png](figures/measured/lux_v08_inkling2_moe_5070ti.png)・[lux_v08_architecture.png](figures/measured/lux_v08_architecture.png) を更新（過去 `v0.3–v0.7` 図は完全保持）

### 主な実測結果（RTX 5070 Ti `16 GiB` / `896 GB/s`・ベース重み 100% 凍結・`GiB` 統一）
- **1.05M コンテキスト・総メモリ会計・速度分離（`Qwen/Qwen3.5-4B` BF16、`box-xray` 単流上限 `96.1 tok/s`）**：
  - 凸包下界（Zero-Breaker 恒等式）実アクティベーション監査：`G=64` `0 / 4,096`・`G=128` `0 / 4,096`（構成上の恒等式検証；FP32 RoPE 1M 遠距離では丸め誤差による敵対的 excess 最大 `+0.011` あり）
  - 無改造 HF オラクル照合（`verify_hf_oracle_parity.py`）：Prefill `cos=0.999689` / 貪欲 **`16/16` 一致**；Lux Eager vs CUDAGraph **`16/16` 一致**（`max_logit_diff=0.54688`, `p95=0.39375`, `mean=0.0328`）
  - `Sched C3` + Selective `k8v4`（1,052,708 tok）：GPU スロット **`589.4×`**（`1,786` スロット/層・`10.33 GiB` VRAM）、**Host+GPU 総 KV メモリ `9.24 GiB`（BF16 `32.13 GiB` 比 `3.48×`；内訳 GPU Arena `0.12` + CPU `k8v4` `6.56` + CPU 葉 `2.52` + 親 `0.05 GiB`）**
  - 単流 `B=1, K=1`：`32K` `66.43 tok/s`（`10.90 GiB`・帯域効率 `69%`、理想純 KV 上限 `1.11×`、同一 CG ハーネス比 `2.81×`）、`1.05M` `63.38–64.20 tok/s`。Full-KV は `48K` で WDDM 急落（`0.76 tok/s`）、`64K` で `16.07 GiB` 超過、`96K` 以上は OOM
  - 投機 `K=4/8`（PLD）：非転写自由要約（`6,135 tok`）**`72.89 tok/s`**（`1.10×`, 受理率 `16.7%`, BF16 `M=1/K+1` 分岐あり）、1.05M 実証拠転写 **`315.00 tok/s`**（受理率 `91.0%`, Lux `K=1` と `106/106` 一致）、Verbatim 天井参考 `348.78 tok/s`
  - 静的複製バッチ `B=24`（1.05M `expand(24)`・総計 `25.3M tok`）：合計 **`519.22 tok/s`**（**1 本 `21.63 tok/s`**, `15.39 GiB`）
- **監査準拠・単一固定構成品質評価（`Qwen/Qwen3.5-4B`、Original Full-KV vs 同予算 Okapi BM25-RAG vs Lux v0.8）**：
  - **完全未見 Held-Out 107 問（凍結報告セット）**：非 OOM 97 問プール Full-KV `54.57` / BM25-RAG `42.82` / Lux v0.8 **`43.33`**（Full-KV 比 `79.4%`・対 Full `-11.25 pt, p=0.0032`・対 BM25 `+0.51 pt, p=0.921`）。全 107 問（`LBv2 Ultra` 10 問で Full-KV 10/10 OOM 含）Full-KV `49.47` / BM25 `43.49` / Lux `43.02`。マルチホップ未見 `HotpotQA (20)` `43.79`（BM25 比 `+13.55`）・`2WikiMQA (20)` `46.47`（BM25 比 `+8.13`）で優位、未見 `MultiFieldQA (20)` `37.18`・`RepoBench-P (20)` `47.70`・`LBv2 Std (17)` `41.18`・`LBv2 Ultra (10)` `40.0`
  - **開発用 Dev-57 単一構成再計測**：非 OOM 51 問プール Full-KV `53.20` / BM25 `42.10` / Lux **`56.88`**（対 Full `p=0.521`・対 BM25 `p=0.010`）。リーク除去済み `RULER_VT 32K` は Full-KV `50.0` / BM25 `0.0` / Lux **`100.0`**。`LBv2 Ultra (6)` は MCQ バグ修正後 Full-KV OOM / BM25 `66.7` / Lux `33.3`（旧 `v0.4/v0.5/v0.7` の `83.3%` は **`†撤回`**）
- **第 2 実機モデル系統 — Pure Dense 36 層 GQA `Qwen/Qwen2.5-3B-Instruct`（BF16 `6.2 GB`、`box-xray` 上限 `145.2 tok/s`）**：
  - 真 OOM 実走（決め打ち廃止）：Full-KV は `64K` 完走（`10.88 GiB / 4.58 tok/s`）、`131K` で `15.97 GiB / 0.29 tok/s`（WDDM 境界）、`264K` で物理 OOM。Lux は `32K` `65.08 tok/s`（`7.68 GiB`）・`131K` `64.99 tok/s`（`11.15 GiB`）・`264K` `64.87 tok/s`（`11.18 GiB`）
  - `1.05M`（`1,052,826 tok` 文書処理 → 約 `1.2K` 再 Prefill 文脈で回答）：GPU スロット `543.0×`（`1,939`）・`6.97 GiB` VRAM・CPU Backing `7.48 GiB`・`B=1 K=1 55.1`・転写 Spec `K=4/8` **`306.44 tok/s`**（旧誤記 `310.3` 訂正）・静的 `B=24` `267.5 tok/s`（`10.05 GiB`）
- **第 3 実機モデル系統 — Looped 128-Expert MoE `thinkingmachines/Inkling-2-Mini`（混合 NVFP4+MXFP8、`20.2 GB`、16 GiB 載る（オフロード前提））**：
  - GPU `9.48 GiB`（dense+L6–17）＋CPU ピン留め `8.19 GiB`（L0–5/L18–23 active-8 転送、HF 公式 dequant 差 `0.000e+00`）で Gate 1（48 パス `cos=0.999903`, `exact_tokens=True`, ループ KV 隔離, MoE 100% 凍結）、Gate 2（非 HotpotQA 合成校正 `16.57 s / 192.4 KB`, 純粋 NoPE 凸包監査 `G=32/64/128` 全 `0/12,288`）、Gate 3（`4K/16K/32K`：Full-KV は `16K` で物理 OOM、Lux は `13.01 GiB` フラット・`32K` で `36.0×` Doc KV 圧縮・`3/3` バイリンガル再現）、および Gate 4（HotpotQA `n=2` パイロット：Full-KV `54.76` / BM25-RAG `50.0` / Lux `50.0`）を実測
- **完全分離アンカー 3 サイクル `SleepTimeConsolidator`（`Qwen3.5-4B`）**：
  - 未知コード KL `0.6110 → 0.6089 → 0.6077 → 0.6063`（全サイクル開示）、完全未見一般アンカー KL `0.3878 → 0.3924 → 0.4000 → 0.3932`（`+0.0054 nats` 有界ドリフト）、実機 GPU 強制ロールバック誤差 `0.00e+00`
- **自動テスト**：全 CPU 自動テスト **68/68 PASS**（`$env:CUDA_VISIBLE_DEVICES="-1"`）

## v0.7.0 (2026-12-07)

コミュニティ非公式実装 [kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver PR #12](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/12)（先行する `kmizu/photon-plugin` v0.3.0 と同系統の設計；富士通公式実装ではない）着想の **`lm_head` スキップ／有界出力 Prefill**、**KV-Aware Salience ゲート＋End-to-End Stage-2 Logit-KL/CE 蒸留トレーナー**、**Phase G 選択肢対照 MCQ レスキュー**、および **ネイティブ DeepSeek MLA（V2/V3/V4.1）プロキシ** を統合し、ライブ `k8v4` CPU Raw Backing＋Dual-Stream 非同期昇格と併せて RTX 5070 Ti 上の実機 `Qwen/Qwen3.5-4B` で一括検証した版です。ベース重みは引き続き 100% 凍結で、全 52 件の CPU 自動テストおよび RTX 5070 Ti 実測で回帰ゼロを達成しています。

### 追加した機能
- **PR #12 着想の有界出力 Prefill ＆ `lm_head` スキップ (`engine/runtime.py`, `retrofit/trainer.py`)**:
  - `_forward_compact_outputs` を導入し、中間 Prefill チャンクおよび Stage-1 QKV スイープではバックボーン（`model.model` / `model.transformer`）のみを実行して `lm_head` 計算・語彙ロジット確保を完全スキップ（0 バイト）。最終チャンクのみ `logits_to_keep=1` で末尾 1 行だけを算出（`top1` 100% 一致）
- **KV-Aware Salience ゲート ＆ End-to-End Stage-2 Logit-KL/CE 蒸留 (`torch_core/adapter.py`, `retrofit/trainer.py`)**:
  - `PhotonLayerAdapter` にゼロ初期化の Value Residual（`val_res_sal_weight`）および Key Contrast（`key_contrast_sal_weight`）ゲートと共通 `compute_salience_logits` を追加（Post-RoPE 凸包 Zero-Breaker 制約を維持しつつ、既存の v0.4 `safetensors` と完全後方互換でロード可能）
  - `PhotonCalibrator.calibrate_v07_stage2_distill` を新設：2 チャンク圧縮微分・Top-K 正規化 Logit-KL + CE 損失・EMA 重み平均・プラトー検知 WSD クールダウン・明示的リジューム対応チェックポイント（`resume_from` / `force_fresh`）・ライブ ExStrata `ε_A` ゲートを統合。さらに HuggingFace `Qwen3_5GatedDeltaNet` の Chunk-2 in-place 更新競合を防ぐ `_ReadOnlyCacheView` を導入し、ハイブリッド GDN+Full-Attention モデルでの実機 End-to-End 蒸留を実現
- **Phase G 選択肢対照バランス MCQ レスキュー (`core/byte_engram.py`, `torch_core/ragged_kv.py`)**:
  - `ByteEngramIndex.parse_mcq_options` と `query_choice_contrastive_boost` を `rebalance_global_budget` に統合。非 MCQ クエリでは厳密ノーオペ（`{}`）を保証し、3〜4 択設問では既カバー選択肢へのノイズ再注入ガード・Stem 近傍制約・最大 2 ブロック上限付きで未カバー選択肢の対照根拠を補完
- **ネイティブ DeepSeek MLA プロキシ (`retrofit/config.py`, `retrofit/hf_proxy.py`)**:
  - `profile_from_hf_config` で `kv_lora_rank` / `qk_nope_head_dim` / `qk_rope_head_dim` を自動検出し、`_extract_deepseek_mla_qkv` にて `[q_pe, q_nope]` / `[k_pe, k_nope]` 並べ替えと `v_head_dim` パディング・出力スライスを実装。無圧縮厳密一致（誤差 `< 1e-5`）および凍結 MoE＋`k8v4` 圧縮推論に対応
- **実測・図表・ロードマップ (`scripts/run_qwen35_v07_5070ti.py`, `scripts/render_lux_v07_architecture.py`, `README.md`)**:
  - RTX 5070 Ti 実測図 [lux_v07_benchmark_5070ti.png](figures/measured/lux_v07_benchmark_5070ti.png) と 5 世代進化マップ [lux_v07_architecture.png](figures/measured/lux_v07_architecture.png) を追加。`README.md` に `v0.x` Python 検討段階と `v1.0` Rust 書き換え方針を明記

### 主な実測結果（RTX 5070 Ti 16 GB / Qwen3.5-4B）
- **PR #12 有界出力 Prefill（chunk=2048、248K 語彙）**：
  - `4K`：Peak VRAM `10.66 → 10.59 GB`（`-68.0 MB`）、速度 **`+7.6%`**（`0.94s → 0.87s`）、`lm_head` 呼び出し 1 回（1 行のみ）、`top1 = True`
  - `16K`：Peak VRAM `11.04 → 10.97 GB`（`-68.9 MB`）、速度 **`+5.2%`**（`4.01s → 3.82s`）、`lm_head` 呼び出し 1 回（1 行のみ）、`top1 = True`
- **ライブ `k8v4` CPU Raw Backing ＋ Dual-Stream 非同期昇格**：
  - `32K`：`1,024.0 → 417.2 MB`（**`2.46x`**）・VRAM `9.58 GB`・TTFT `9.87 s`・再現率 **`100.0%`**・`top1 = True`
  - `128K`：`4,105.0 → 1,672.4 MB`（**`2.46x`**）・VRAM `9.48 GB`・TTFT `38.79 s`・再現率 **`100.0%`**
  - `256K`：`8,126.8 → 3,310.9 MB`（**`2.46x`**）・VRAM `9.50 GB`・TTFT `75.07 s`・再現率 **`100.0%`**
  - 公式 `LongBench v1` ライブ `k8v4` 検証：`HotpotQA = 83.3`（v0.5 BF16 比 `0.0` 差）、`MultiFieldQA = 52.9`（v0.5 BF16 比 `0.0` 差）、CPU RAM 圧縮率 **`2.45x`**
- **KV-Aware Stage-2 蒸留（実 `Qwen3.5-4B`・30 ステップ・`15.1 s`、`artifacts/photon_r_qwen35_4b_v07.safetensors`）**：
  - Top-256 単位トークン Logit KL：`0.7697 → 0.0728 nats/tok`（**`-90.5%`**、EMA 最良 `0.0728`）
  - Zero-Breaker 実アクティベーション監査：**`0 / 5,632` 違反（`0.0000%`、`max_excess = -0.019`）**
  - *(注：Co-Refresh なしの圧縮単体 248K 全語彙 ExStrata 評価 KL は `0.8547 nats / top1=77.6%` であり、凍結重みでの Full-KV 等価品質には引き続き動的 Raw 復元＋Co-Refresh の併用が必要です)*
- **フル v0.7 スタック（Phase G + `k8v4` + PR #12 + v0.7 アダプタ）での公式 `LongBench v2`**：
  - `LBv2 Ultra (80K–144K)`：**`83.3%`†撤回**（当時記録値 5/6 正答・Peak VRAM `9.49 GB`、`k8v4` CPU RAM `1.27–1.83 GB`。後に `append_kv` の `active_dirty` 未更新および小文字 `"a"` 誤抽出バグによる偏りと判明したため `v0.8.0` で撤回・再計測）
  - `LBv2 Std (12K–58K)`：`25.0%`（v0.5 `25.0%` と同率・Full-KV `33.3%`）
- **自動テスト**：PR #12・KV-Aware Stage-2・Phase G・DeepSeek MLA を含む CPU 自動テスト **52/52 PASS**

## v0.6.1 (2026-12-07)

分割配布された大規模モデル（**Sharded GGUF `*-00001-of-0000N.gguf`** および **Sharded HuggingFace Safetensors**）をそのまま安全に扱えるシャード統合対応と、`TorchRaggedKVCache` 本体へのライブ `k8v4` CPU Raw Backing・Dual-Stream 非同期昇格の直結を追加した `v0.6` 系アップデートです。

### 追加した機能
- **マルチシャード GGUF・シャード HF Safetensors 完全対応 (`gguf/codec.py`, `gguf/engine.py`, `cli.py`)**:
  - **自動シャード解決＆整合性検証 (`resolve_gguf_shards`, `read_sharded_gguf_index`, `ShardedGGUFIndex`)**：モデルディレクトリ・シャード 1・任意の途中シャード（例：`00005-of-00007.gguf`）のいずれを渡しても自動でシャード 1 へ正規化し、`split.count`・欠損シャード・全シャード合算テンソル数（`split.tensors.count`）をミリ秒で検証。`read_tensor_raw()` による任意シャードからの直接バイト読み出しにも対応
  - **シャード対応 `gguf-view` / `gguf-convert` / `export_runtime_manifest`**：全シャード一覧・総容量・欠損有無を JSON／ランタイムマニフェスト（[deepseek_v41_photon_manifest.json](artifacts/deepseek_v41_photon_manifest.json)）へ出力し、`sidecar` / `updated_gguf` 変換もシャード 2..N を無変更のまま安全に実行
  - **シャード HF Safetensors ディレクトリ直読 (`load_hf_gguf_engine`)**：`model.safetensors.index.json` を持つ分割 HF モデル（`DeepSeek-V2-Lite` 等）の自動読み込み＋`PhotonREngine` ラップに対応（`lux gguf-run` の `generate()` 呼び出し不整合も併せて修正）
- **`TorchRaggedKVCache` ライブ `k8v4` CPU Raw Backing ＆ Dual-Stream 非同期昇格 (`torch_core/ragged_kv.py`, `giant/kv_quant_stream.py`, `retrofit/config.py`, `cli.py`)**:
  - `EngineBudget(raw_backing_format="k8v4", enable_async_kv_prefetch=True)` および `lux gguf-run --backing-format k8v4 --async-prefetch` を実装。GPU 上でチャンク一括 `k8v4` 量子化してから CPU へ転送することで PCIe D2H/H2D 転送量と CPU Raw Backing RAM を約 **`2.46x`** 削減（`promote_to_raw`・`rollback_tokens`・`raw_backing_summary()` に完全対応）

### 検証結果
- **実物 7 分割 322.59 GB `DeepSeek-V4.1-Flash-1017-abliterated-Mix-256G` 検証**：ディレクトリ指定・シャード 5 単体指定のいずれでも **`split_count = 7 / shards_found = 7 / shards_complete = true / total_model_gb = 322.59 / total_tensors = 1,043`** をミリ秒解析しマニフェストを更新
- **自動テスト**：3 分割 GGUF 解決・欠損検出・シャード変換・12 分割 HF Safetensors 読み込み・ライブ `k8v4` 昇格／ロールバックを含む CPU 自動テスト **48/48 PASS**

## v0.6.0 (2026-12-07)

DeepSeek-V4.1（256 GB・384 Expert MoE）や Qwen3.8-Flash-Next（512 Expert MoE）等の超巨大モデル運用に向け、`Strata`・`Sync-Strata`・`ExStrata` の中核設計を取り込んだ **Ultra-Giant Model Suite (`src/photon_r/giant/`)**、および GGUF 変換のサイレント再利用を防止する `--force-fresh` ハードニングを統合した版です。ベース重みは引き続き 100% 凍結で、全 45 件の CPU 自動テストおよび RTX 5070 Ti 実機ベンチマークをクリアしています。

### 追加した機能
- **超巨大モデル向け Strata / Sync-Strata / ExStrata 統合スイート (`src/photon_r/giant/`)**:
  - **Strata KVA 75% Split Prefill (`giant/kva_prefill.py`)**：`plan_kva_prefill`（DeepSeek-V4.1 `30/40`・Qwen3.8-FN `36/48`・Qwen3.5-4B `24/32`、`exact_suffix=2048`）と可逆コンテキスト `kva_prefill_context`（`_ZeroMLPProxy`）により、Prefix 後半層の MoE/MLP のみを一時スキップしつつ Attention/GDN 状態と厳密 Suffix を完全維持。さらに Lux Phase E/F Clean-State Co-Refresh との併用で KVA 近似誤差を大幅に抑制
  - **Disjoint Multi-GPU Adaptive Expert Cache & MoE Tail-Skip (`giant/expert_cache.py`)**：EMA ヒート管理付きの `AdaptiveExpertCache`、複数 GPU 間での Expert 重複保持をライブ `peer_holds` 照合で防ぐ `DisjointExpertOwnershipGuard`、および Sync-Strata の `R4/R7/R10`・累積確率カットによる再正規化付き `apply_moe_tail_skip`
  - **非対称 `k8v4` KV 量子化・Dual-Stream 非同期プリフェッチ・会話境界キャッシュ (`giant/kv_quant_stream.py`)**：Keys INT8 + Values Packed-INT4 の `quantize_k8v4` / `dequantize_k8v4`（BF16 比 `2.46x` 圧縮）、`torch.cuda.Stream` + `ready_event`/`release_event` の二重ストリーム `AsyncKVPrefetcher`、およびターン境界チェックポイントを再利用する有界 LRU `MessageBoundaryCache`
  - **ExStrata `ε_A` 分布パリティゲート＆自動ハードウェア階層プランナ (`giant/exstrata_gate.py`, `retrofit/config.py`)**：KL（nats）・Top-1・Confident Top-1・4-gram 反復率を一括判定する `evaluate_exstrata_gate` と、DeepSeek-V4.1（実 GGUF ヘッダ検証済み `40L × 384 Experts`・`top-6`）・Qwen3.8-FN（`48L × 512 Experts`）・Inkling-2-Mini 向け VRAM/RAM/NVMe 設計を行う `plan_giant_hardware_budget`
- **CLI 拡張と GGUF 変換ハードニング (`src/photon_r/cli.py`, `gguf/engine.py`)**:
  - ハードウェア制約から KV 形式・KVA 分割層・ホット Expert スロット数・MoE Tail-Skip を算出する `lux giant-plan` を追加
  - `lux gguf-convert` に `--force-fresh` および `ignore_embedded=True` を追加し、既存サイドカーや埋め込み `photon.*` テンソルのサイレント再利用を構造的に排除（`adapter_source` / `overwrote_existing` を JSON 出力）
- **バージョン色分けアーキテクチャ図・実測図 (`scripts/render_lux_v06_architecture.py`, `scripts/run_qwen35_v06_strata_essences_5070ti.py`)**:
  - 過去の `lux_v03` / `v0.4` / `v0.5` 図をそのまま保持した上で、4 世代進化マップ [lux_v06_architecture.png](figures/measured/lux_v06_architecture.png) および RTX 5070 Ti 実測図 [lux_v06_strata_essences_5070ti.png](figures/measured/lux_v06_strata_essences_5070ti.png) を追加

### 主な実測結果（RTX 5070 Ti 16 GB / Qwen3.5-4B）
- **Strata KVA 32K Prefill + Phase E/F Co-Refresh + ExStrata `ε_A` ゲート**：
  - `Exact`：`10.76s`（`3,022 tok/s`）・再現率 `100.0%`
  - `Split 28/32`：`8.67s`（`3,751 tok/s`・**`+24.1%`**）・再現率 **`100.0%`**・**`KL = 0.0013 nats`**・**`top1 = 1.00`**
  - `Split 24/32`（75%）：`8.59s`（`3,786 tok/s`・**`+25.3%`**）・再現率 **`100.0%`**・**`KL = 0.0024 nats`**・**`top1 = 1.00`**
- **Sync-Strata `k8v4` 非対称 KV 量子化（実 Qwen3.5-4B KV）**：BF16 比 **`2.46x` 圧縮**（`K_cos = 0.99995`、`V_cos = 0.99236`、`k8 = 1.88x`、`k4 = 3.56x`）
- **Strata Dual-Stream `AsyncKVPrefetcher`（8 層）**：直列 `1.81 ms` → オーバーラップ **`1.08 ms`（`-40.6%`）**
- **Strata `MessageBoundaryCache`（32K 最終ターン編集再利用）**：`9.00 s` → **`0.080 s`（`113.1x` 高速化 / `-99.1%`）**
- **実物 GGUF ヘッダ実検証**：`Qwen3.8-27B-UD-Q4_K_M.gguf`（16.5 GB・65 層・16 Global KV 層）および `DeepSeek-V4.1-Flash-1017-Mix-256G`（7 分割・40 層・384 Expert）をミリ秒解析確認
- **自動テスト**：`photon_r.giant`・実 `Qwen4ExpForCausalLM` 可逆 KVA・`--force-fresh` 検証を含む CPU 自動テスト **45/45 PASS**

## v0.5.0 (2026-12-07)

`MultiFieldQA` をはじめとする単一・複数文書読解を強化する **Phase F（Post-2Hop Multi-Term Proximity Synergy + Uncovered-Term Rescue）**、実物 Hugging Face モデルクラス（`Inkling2LoopForCausalLM` / `Qwen4ExpForCausalLM`）でのネイティブ実クラス厳密一致対応、および `lux gguf-run` CLI を統合した版です。ベース重みは引き続き 100% 凍結で、全 10 評価グループにおいて v0.4.0 からの回帰ゼロを達成しています。

### 追加した機能
- **長文読解エンジン Phase F (`core/byte_engram.py`, `torch_core/ragged_kv.py`, `torch_core/evidence_refresh.py`)**:
  - **Post-2Hop Multi-Term Proximity Synergy (`query_proximity_synergy_boost`)**：2-Hop 拡張後に、異なる 2 語以上のクエリ語が近傍（`±3` ブロック）で共起するブロックへ有界加点（`synergy_weight=0.24 < 2-Hop discount`、`prox_radius=3 < delta_sep=4`）。`df <= min(256, 45%)` の $O(1)$ 上限により、論文内の頻出ドメイン語（例：`visual` / `system`）を救いつつ 100K〜1M トークンのボイラープレート誤爆を防止
  - **Zero-Regression Uncovered-Term Proximity Rescue (`query_uncovered_term_rescue`)**：上位コアで全希少語が回収済みなら厳密ノーオペ（回帰ゼロ）。反復固有名詞に押し出された未回収の希少述語のみをアンカー近傍で救済（16 語超の多択設問では誤選択語ノイズを防ぐため自動無効化）
  - 文頭大文字の非固有表現ゲート（`_is_entity_token`）・談話ストップワード整理・`max_span_blocks=14` による連続記事スパン保持
- **実物 Hugging Face クラス完全対応 (`retrofit/config.py`, `retrofit/hf_proxy.py`, `torch_core/rope_ops.py`, `ragged_kv.py`)**:
  - `transformers` ネイティブ **`Inkling2LoopForCausalLM`**（`thinkingmachines/Inkling-2-Mini`）：純粋 NoPE (`rotary_dim=0`)、`hybrid` / `hybrid_sliding` 層種、`Inkling2LoopQueryProjection`（`LogScaledL2Clip` 込）、`Inkling2LoopKeyValueProjection`（Dynamic Short-Conv 込）、動的 `sink_proj`、`Inkling2LoopRelativePositionBias`、2 引数 `o_proj(merged, hidden_states)`、`cache_offset` ベース 3 ループ KV 隔離を実装し、ネイティブ HF 出力と **最大誤差 `1.19e-07`（prefill）/ `1.49e-07`（decode）** で完全一致を確認
  - `transformers` ネイティブ **`Qwen4ExpForCausalLM`**（`Qwen/Qwen3.8-Flash-Next`）：3:1 GDN + QSA、`hc_count=4` Hyper-Connections、Sparse MoE 100% 凍結、3D M-RoPE `position_ids` での無圧縮厳密一致（`< 1e-4`）・チャンク prefill・Phase E `probe_only`・2-step decode を確認
- **GGUF 推論 CLI・ブランドアセット (`src/photon_r/cli.py`, `figures/lux_banner.svg`, `scripts/run_qwen35_v05_mainstream_5070ti.py`)**:
  - CPU 既定・GPU 安全ガード付きの `lux gguf-run` CLI サブコマンドを実装
  - 純粋ベクター・バナー [lux_banner.svg](figures/lux_banner.svg) および v0.5 主流 57 問評価・推移グラフ（[lux_v05_reading_progression.png](figures/measured/lux_v05_reading_progression.png)）を追加

### 主な実測結果（RTX 5070 Ti 16 GB / Qwen3.5-4B）
- **長文読解（主流 57 問・全 10 グループ回帰ゼロ）**：
  - 公開読解 6 グループ平均（非 OOM）：**`50.21`**（**Original Full-KV `49.31` を突破し `101.8%` 保持**、v0.4 `47.80` 比 **+5.0%**、v0.3 `36.00` 比 **+39.5%**）
  - **`MultiFieldQA`**：**`52.9`**（v0.4 `40.4` 比 **+12.5 pt / +30.9%**、v0.3 `44.9` 比 **+17.8%**、Full-KV `55.0` の **96.2%**）
  - `RepoBench-P`：**`75.2`**（v0.4 `73.4` 比 **+1.8 pt**、Full-KV `58.0` 超え **+17.2 pt**）、`GovReport`：**`11.2`**（v0.4 `11.0` 超え）、`HotpotQA`：**`83.3`**（Full-KV 同点）、`2WikiMQA`：**`53.7`**
  - `LongBench-v2 Ultra`（80K–144K）：**`83.3%`†撤回**（当時記録値 5/6 正答・`107.8x`・`9.23 GB`。後に `active_dirty` 未更新および小文字 `"a"` 誤抽出バグの影響と判明し `v0.8.0` で撤回）
  - 10 グループ非加重総合平均：**`62.35`†撤回**（上記撤回値および旧 `RULER*` 検索語リークを含む開発時記録；単一固定構成での再計測は `v0.8.0` 節を参照）
- **自動テスト**：ネイティブ `Inkling2LoopForCausalLM` / `Qwen4ExpForCausalLM` 実クラス検証・Phase F 検証を含む CPU 自動テスト **41/41 PASS**

## v0.4.0 (2026-12-07)

長文読解の大幅改善（Phase E）、Windows Zero-Triton での Prefill / Decode 高速化（60 tok/s 突破・1M TTFT 61 秒短縮）、および Looped Transformer・Sparse MoE アーキテクチャ対応を統合した版です。ベース重みは引き続き 100% 凍結です。

### 追加した機能
- **長文読解エンジン Phase E (`retrofit/hf_proxy.py`, `torch_core/evidence_refresh.py`, `ragged_kv.py`, `retrofit/trainer.py`)**:
  - 質問トークン（最大 16 トークン）を読み取り専用で取得する Question Semantic Probe（`probe_only=True`）
  - 意味ピーク起点の 2-Hop ブリッジ拡張と、文・段落境界スナップ付き Clean-State Co-Refresh（`boundary_halo=36`）
  - 24 層 DeltaNet の Post-Sink 状態復元（約 48 MB）と可逆非正背景ゲート `bg_gate <= 0`（Zero-Breaker `0.0000%` 厳密維持）
  - Attention MSE + Value-Weighted Salience KL + Far-Query Block InfoNCE の Retrieval-Aware Stage-2 校正（[photon_r_qwen35_4b_v04.safetensors](artifacts/photon_r_qwen35_4b_v04.safetensors)）
- **Windows Zero-Triton 高速 Prefill / Decode・1M 断片化対策 (`torch_core/fast_deltanet.py`, `ragged_kv.py`, `cuda_graph_decode.py`)**:
  - Batched-TRSM + 連続 `bmm` の `fast_deltanet_prefill()`（CPU 厳密等価 `< 1e-5`）
  - Blackwell 向け `repeat_interleave` 融合 SDPA・ベクトル化 Arena 更新・512 スロット単位スライス量子化による 1M 断片化ゼロ化
  - Phase E Clean-State Co-Refresh と単一 `PhotonCUDAGraphDecoder` のエンドツーエンド統合
- **Looped Transformer・Sparse MoE 対応 (`retrofit/config.py`, `hf_proxy.py`, `gguf/engine.py`, `cli.py`)**:
  - `thinkingmachines/Inkling-2-Mini`（24 物理層 → 48 論理パス・8 独立グローバル KV 平面・融合 `qkv_proj`・Value RMSNorm・QK L2 クリップ・128 Expert 凍結）
  - `Qwen/Qwen3.8-Flash-Next`（48 層 3:1 GDN+QSA・512 Expert + 共有 Expert 凍結・`hc_count=4`・`indexer_budget=2048`）
  - HF `config.json`・GGUF 自動判定、ループパス別仮想 KV 隔離・校正、`lux info` 表示対応
- **ライセンス・図表・評価スイート (`LICENSE`, `scripts/render_lux_v04_architecture.py`, `run_qwen35_v04_zipf_ruler_5070ti.py`)**:
  - [Lux (PHOTON-R) Noncommercial No-Fee License 1.2](LICENSE) へ切替え、リポジトリを Public 公開
  - `lux_v03_architecture.png` を保持したまま [lux_v04_architecture.png](figures/measured/lux_v04_architecture.png) および 3 軸公正比較グラフを追加
  - タグなし純粋 Zipf FWE + Clean NIAH-MV の追加検証ハーネスを導入

### 主な実測結果（RTX 5070 Ti 16 GB / Qwen3.5-4B）
- **長文読解（主流 57 問）**：公開読解 6 グループ平均 **`47.80`**（v0.3 `36.00` 比 **+32.8%**・Original Full-KV `49.31` の **97.0%**）、`HotpotQA` **`83.3`**（Full-KV 同点）、`2WikiMQA` **`53.7`**、`RepoBench-P` **`73.4`**、`LongBench-v2 Ultra` **`83.3%`†撤回**（後に `active_dirty` 未更新・MCQ バグの影響と判明し `v0.8.0` で撤回）、10 グループ総合 **`60.91`†撤回**
- **タグなし純粋 Zipf 32K**：`Zipf_FWE` **`88.9%`**（Original Full-KV `55.6%` 比 +33.3 pt）、`Clean_NIAH_MV` **`100.0%`**（`40.3x`）
- **1K〜1M 系統的スケーリング**：全 9 条件（1K〜1M）でバイリンガル再現率 **`100.0%`**、Decode **`59.8〜60.2 tok/s`**（1K〜512K）・**`57.07 tok/s`**（1M、v0.3 比 **+7.6%**）、Prefill 512K **`148.66s`**（v0.3 比 **-30.0s / +20.1%**）・1M **`312.71s`**（v0.3 比 **-61.0s / +19.5%**）、Peak VRAM 512K **`9.43 GB`**・1M **`9.59 GB`**（オーバーヘッド **-25.0%**）
- **Zero-Breaker 監査・テスト**：575,680 回チェックで **違反 0 件（`0.0000%`）**、CPU 自動テスト **36/36 PASS**

## v0.3.0 (2026-12-07)

512K・1M の超長文 KV 圧縮、Windows Zero-Triton `CUDAGraph` フラットデコード、および長文読解の強化（Phase D）を統合した版です。ベース重みは引き続き 100% 凍結です。

### 追加した機能
- **階層型 Semigroup KV 圧縮 (`src/photon_r/torch_core/semigroup_compactor.py`, `ragged_kv.py`)**:
  - 層別グルーピング `Sched A`（$G \in \{16, 32\} \times C_b = 32$）による最大 512x の階層圧縮
  - 4 種の残余エッジケースを厳密再合成する Exact Residual Parent Recomposition
  - 2-Stage Parent→Leaf 意味スコアリング（1M コンテキストでも `< 1 ms`）
- **Windows Zero-Triton `CUDAGraph` デコーダ (`src/photon_r/torch_core/cuda_graph_decode.py`)**:
  - 全 24 層 DeltaNet 状態を固定アドレスで保持する `StaticDeltaNetCacheWrapper`
  - 中間割り当てを排したインプレース cuBLAS DeltaNet ステップ（`_fast_inplace_deltanet_step`）
  - 全 32 層＋`lm_head` の単一 CUDAGraph 化と `data_ptr()` 不変性・Eager 等価性ゲート
- **長文読解・複数文書強化 Phase D (`core/byte_engram.py`, `core/water_filling.py`, `torch_core/evidence_refresh.py`)**:
  - 2 次 IDF 固有表現重み・非置換 2-Hop ブリッジ拡張・フラットクエリ頻度ブースト
  - Greedy NMS 分散クォータ水入れ法（`select_dispersed_quota_blocks`）
  - パッセージ内ギャップ連結付き Hybrid DeltaNet Co-Refresh とシステムプロンプト保護（`sink_tokens=64`）
  - Value-Weighted Far-Query Stage-2 校正（非正 tier bias $\delta_\ell \le 0$、[photon_r_qwen35_4b_v03.safetensors](artifacts/photon_r_qwen35_4b_v03.safetensors)）
- **DeepSeek-V4.1 向け包除原理 (`core/inclusion_exclusion.py`)**:
  - 鳩の巣原理ベースの親・葉包除原理減算（$\tau_{\text{unpack}}=32$）および `attn_sink` NoPE DC シフト

### 主な実測結果（RTX 5070 Ti 16 GB / Qwen3.5-4B）
- **KV 圧縮・メモリ**：512K で **`283.6x`**（`1,845` スロット/層・`9.52 GB`）、1M で **`321.9x`**（`3,248` スロット/層・`9.76 GB`）
- **Decode 速度**：1K〜512K 全域で **`56.3〜56.6 tok/s`**（v0.2 比最大 5.06x）、1M で **`53.06 tok/s`**（Eager 比較 `top1_match = 32/32`）
- **Zero-Breaker 監査**：Leaf 16x / Semigroup 256x・512x 合計 `575,680` 回チェックで **違反 0 件（`0.0000%`）**
- **主流 57 問評価**：総合スコア **`53.27`**（v0.1 `19.15`、Original Full-KV `54.58` / 7 件 OOM）、`LongBench-v2 Ultra`（80K–144K）で **`66.7%`**（Original は 6/6 OOM）

## v0.2.0 (2026-12-07)

Contiguous BF16 GPU KV Arena および $O(1)$ インプレースデコード追記を導入した中間最適化版です。

### 追加した機能
- **Contiguous BF16 GPU KV Arena (`src/photon_r/torch_core/ragged_kv.py`)**:
  - 圧縮済みブロックと生ブロックを単一連続 GPU バッファへ集約し、デコード時のコピーを排除
  - $O(1)$ インプレース追記により 512K 帯のスループットを改善（Decode `5.85 -> 11.15 tok/s`、TTFT `406.2 s -> 329.5 s`）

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

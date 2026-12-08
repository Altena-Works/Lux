# Lux アーキテクチャと詳細実装

[README に戻る](../README.md) · [実測ベンチマーク詳細](benchmarks.md) · [変更履歴](../CHANGELOG.md)

この文書では、Lux（内部エンジン名 PHOTON-R）の主要モジュールの実装内容、対応状況、CPU 自動テストの範囲、および参考にした研究・実装の帰属をまとめています。

![Lux v0.9 バージョン色分けアーキテクチャ・進化マップ](../figures/measured/lux_v09_architecture.png)

## 実装済みモジュールと対応状況

印のない項目は現行コードに実装済みです。［計画］を付けた項目は未着手です。

### v0.9.0 PHOTON 2 階層半群 KV 圧縮・2 次キュムラント補正・GQA-Folded ゼロコピーデコード（`torch_core/photon_semigroup_kv.py`, `turboquant_kv.py`, `upper_bound_kv.py`, `cuda_graph_decode.py`, `mtp_drafter.py`）

- **結合律モノイドによる複数トークン合併（`torch_core/photon_semigroup_kv.py`）**：連続 $C=16$ トークンを結合律半群要約 $S_B = (n, \mu_k, \sigma_k^2, k_{\min}, k_{\max}, \bar{v})$（Chan の並列分散公式で厳密結合律、葉 $16\times$ / 親 $G=16$ で $256\times$）へ合併します。**全 8/8 Full-Attention 層を無破棄で維持**（先頭 2 層 Dense・深層 6 層 2 階層）し、**24/24 GDN 層は再 Prefill・状態リセットを行わず常時無傷**に保ちます。
- **2 次キュムラント / Bessel-$I_0$ 背景参加と二重計上ゼロ局所展開**：デコード時に各 KV ヘッド独立の AABB 上界ルーティング（`hier_min_blocks=8192, parent_beam=256`）で上位 2K トークンを局所展開（`-∞` マスクで二重計上 0）し、残りの非選出ブロックは合併スロット $\ell_B(q) = q\cdot\mu_B/\sqrt{d} + \log n_B + \mathrm{clip}(\frac{1}{2d}\sum q_j^2\sigma_{B,j}^2, 0, 4)$（背景バイアス `tau_bg=0.0`）として単一 Online Softmax に参加します。密・疎・純合併の全経路で同チャンク内未来リークを遮断する厳密因果チャンク Prefill を実装済みです。
- **4-bit 回転 Lloyd-Max 冷退避（`torch_core/turboquant_kv.py`）**：Haar ランダム直交回転＋最適 Beta 分布 Lloyd-Max 量子化（`tq4_mse_v4` / `tq3_v2`）により、全 8/8 層の冷ブロックを 1.05M 時 `13.44 GiB`（`C=16 TQ4`）〜`7.85 GiB`（`C=32 TQ3-V2`）へ圧縮します。QK-Norm を持たないモデル（`Qwen2.5-3B` 等）は `has_qk_norm` 自動検出により先頭 2 層 Dense アンカーのみ BF16 を保持します。
- **GQA-Folded ゼロコピーデコード＆独立オプション Native MTP（`cuda_graph_decode.py`, `mtp_drafter.py`）**：`repeat_interleave` を廃止した GQA 畳み込み `bmm` により、単流 `B=1, K=1` の実効帯域効率を `Qwen3.5-4B` `76.5%`（`73.74 tok/s`）・`Qwen2.5-3B` `70.4%`（`101.74 tok/s`）へ引き上げました。また PHOTON 本体とは分離した独立オプション枠として、`Qwen3.5` 同梱の凍結 `mtp.*` 層（`230 MiB`）と Hybrid PLD8/MTP3 投機（`commit_step0=True`, `64-tok` シード）を実装しています（品質評価時は常時 OFF）。

### 非破壊プロキシとモデル対応（`src/photon_r/retrofit/hf_proxy.py`, `config.py`）

既存の学習済みモデルのベース重みを 100% 凍結したまま、Global Attention 層のみを可逆的にラップします。GDN（Gated DeltaNet）、SWA（Sliding Window Attention）、および Sparse MoE のルータと Expert は改変しません。

対応する射影およびモデル構造は次のとおりです。

- 分離 4 射影（`q_proj` / `k_proj` / `v_proj` / `o_proj`）、融合 QKV（`qkv_proj` / `c_attn`）、Gated Full Attention（`Qwen3.5` / `Qwen3.8`）
- Pure Dense GQA（`Qwen/Qwen2.5-3B-Instruct` 等の 36/36 全層 Full-Attention・0 Linear 層モデル）：`use_cache=False` チャンク Prefill での `position_ids` 優先、読み取り専用 probe 時の質問内因果自己注意（`ephemeral_kv`）、および Pure-Dense CUDAGraph デコードにより、1.05M 文書を処理し位置を詰め直した約 1.2K の再 Prefill 文脈で回答する動作を RTX 5070 Ti（16 GiB）で実測済み
- ネイティブ `Inkling2LoopFullAttention`（`thinkingmachines/Inkling-2-Mini`・24 物理層 → 48 論理パス・128 Expert / Top-8 Active MoE）：純粋 NoPE（`rotary_dim=0`）、`LogScaledL2Clip`、Dynamic Short-Conv、動的 `sink_proj`、`RelativePositionBias`、2 引数 `o_proj`、`cache_offset` による 3 ループ 8 独立グローバル KV 平面の隔離。RTX 5070 Ti 16 GiB 上で **載る（オフロード前提）** 構成（dense + ループ中核 L6–17 を GPU `9.48 GiB` 常駐、L0–5 / L18–23 を CPU ピン留め退避 `8.19 GiB`・active-8 転送、HF 公式 dequant との差 `0.000e+00`）で実測済み
- ネイティブ `Qwen4ExpTextAttention`（`Qwen/Qwen3.8-Flash-Next`）：48 層 3:1 GDN+QSA、512 Expert 凍結、3D M-RoPE、`hc_count=4`（CPU テストで無圧縮一致検証済み・配布実重み GPU 未実測）
- ネイティブ DeepSeek MLA（`DeepSeek-V2 / V3 / V4.1`）：`profile_from_hf_config` での `kv_lora_rank` / `qk_nope_head_dim` / `qk_rope_head_dim` 自動検出と `_extract_deepseek_mla_qkv` による `[q_pe, q_nope]` 並べ替え・`v_head_dim` スライス（CPU テストで無圧縮誤差 `< 1e-5`・凍結 MoE＋`k8v4` 圧縮検証済み・配布実重み GPU 未実測）

### 長文読解パイプライン（自己 RAG 型 Co-Refresh）と校正（`core/byte_engram.py`, `torch_core/evidence_refresh.py`, `adapter.py`, `retrofit/trainer.py`）

Lux の長文読解は、圧縮 KV 単体から直接回答するのではなく、**圧縮 KV の大域走査＋語彙索引による質問依存の証拠検索と、位置を詰め直した再 Prefill（Clean-State Co-Refresh／自己 RAG）** で回答します。動的復元を無効にした圧縮単体（`Compressed-Only`）では 16K 評価が `0.0%` へ低下するため、再 Prefill なしの `Raw-Promote-Only` アブレーションおよび同予算 `Okapi BM25-RAG (Full-KV)` ベースラインとの比較を [docs/benchmarks.md](benchmarks.md) に明記しています。

- 読み取り専用の Question Semantic Probe（`probe_only=True`・質問トークン間は `ephemeral_kv` による因果自己注意）と意味起点の 2-Hop ブリッジ拡張
- 語彙索引 `ByteEngramIndex`（固定奇数基数 `1315423911` のローリングハッシュ・理論 FPR 上界約 `2.9e-4`）：Post-2Hop Multi-Term Proximity Synergy（`df_cap=256`）、Uncovered-Term Rescue、および Phase G 選択肢対照バランス MCQ レスキュー（非 MCQ では厳密ノーオペ `{}`）
- 予算配分（`core/water_filling.py`：LP 緩和に基づく貪欲ソルバ）と、文・段落境界スナップ、深層多層コンセンサス融合（`fuse_multilayer_block_scores`）、適応予算（`compute_elastic_refresh_budget`）、Post-Sink DeltaNet/SWA 状態復元、および長さ比例＋OOD 背景ゲート（`compute_length_scaled_bg_gate`、常に $\le -6.0$）による Clean-State Co-Refresh
- オフライン継続学習アダプタ更新（`giant/sleep_consolidator.py`）：昼間推論の 100% 凍結ステートレス性を保ったまま、アイドル時に `0.5 MB` アダプタのみをアンカー重み付け蒸留＋忘却ガード自動ロールバックで更新します（重み無更新の自然言語書き換えである原論文 Sleep-time compute `arXiv:2504.13171` とは異なり、待機時間統合の比喩を借りたオフライン継続学習です）
- KV-Aware Salience ゲート（ゼロ初期化 `val_res_sal_weight` / `key_contrast_sal_weight`、v0.4 `safetensors` 後方互換）と 2 チャンク End-to-End Stage-2 Logit-KL/CE 蒸留（`calibrate_v07_stage2_distill`、`_ReadOnlyCacheView` による GDN 安全微分、出力ヘッド学習率係数 `0.2×`）

### 階層型 KV 圧縮と凸包下界（Zero-Breaker 恒等式）（`torch_core/semigroup_compactor.py`, `core/dual_slot.py`, `core/rope_dc.py`, `core/convex_guard.py`）

- Semigroup Parent Compaction（`Sched A` $G \in \{16, 32\}$、`Sched B` $G \in \{32, 64\}$、`Sched C3` `[128×4, 32×4]` の最大 `2,048×` 親圧縮）と Residual Parent Recomposition（昇格対象外の残余兄弟葉を 1 つの 2 スロット残差親へ再合成し、総トークン質量を保存）により、1.05M 時の GPU 常駐 KV スロットを最大 `589.4×`（Pure Dense 36 層で `543.0×`）へ削減します。
- Dual-Slot Min-Entropy 分割（クエリ非依存の salience 重み付け、相補質量 $m_1 + m_2 = C_b$ 保存）および分離 DC 合成により、Partial-RoPE / YaRN 帯域の DC 成分を解析的に分離します。
- **Zero-Breaker 不等式の位置づけと限界**：圧縮キーが post-RoPE キーの凸結合（v0.8 の LSE 定義では Jensen の下界）で構成されるため、任意のクエリ $q$ に対して $q \cdot k_{\text{eff}} \le \max_i q \cdot k_i$ が**構成上の恒等式**として成立します。したがって実アクティベーション監査での違反 `0` 件は「凸結合の実装が壊れていないこと」の検証であり、読解品質や情報保持を保証するものではありません（片側下界のため、鋭いクエリでは圧縮値の内容が薄まる）。また、FP32 の RoPE では 1M 付近の遠距離位置で $R(\bar{p})R(p_i - \bar{p}) \ne R(p_i)$ の丸め誤差が生じ、敵対的クエリで最大 excess `+0.011` が生じます（`<=4.2K` の実アクティベーションおよび純粋 NoPE `rotary_dim=0` では `0` 件）。

### Windows Zero-Triton 高速 Prefill / Decode ＆ 有界出力（`engine/runtime.py`, `torch_core/fast_deltanet.py`, `cuda_graph_decode.py`, `ragged_kv.py`）

Triton に依存しない Windows 環境向けに、以下の高速化を統合しています。

- 有界出力 Prefill（`_forward_compact_outputs`）：中間チャンクおよび Stage-1 スイープで `lm_head` をスキップし、最終チャンクのみ `logits_to_keep=1` で 1 行出力（非公式コミュニティ実装 `kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver` PR #12 および先行する `kmizu/photon-plugin` v0.3.0 の設計を参照）。
- Batched-TRSM と連続 `bmm` による `fast_deltanet_prefill()`（CPU 実装との誤差 `< 1e-5`）
- Blackwell 向け `repeat_interleave` 融合 SDPA、ベクトル化 Arena 更新、512 スロット単位のスライス量子化
- 全層と `lm_head` を単一グラフ化した `PhotonCUDAGraphDecoder`：`[k, q]` 1-GEMV 融合（FP32 状態 `S` 保持）、`O(1)` DeltaNet 中間状態リングバッファによる適応 `K=4/8` 投機デコード（ゼロパラメータ `PromptLookupDrafter` 連携；**Lux 自身の `K=1` 貪欲出力とトークン ID が一致**、元モデル出力との一致ではない）、および **同一文脈を `B` 本に複製した静的バッチ**（`expand(batch_size)`）実行に対応します。なお `torch_core/phrase_drafter.py` は未学習スキャフォールディングであり、`engine/runtime.py` では主枝のみを検証します。

### 超巨大モデル向け Strata / Sync-Strata / ExStrata 統合スイート（`src/photon_r/giant/`）

DeepSeek-V4.1（384 Expert MoE）や Qwen3.8-Flash-Next（512 Expert MoE）等の超巨大モデル運用に向けた機構を `photon_r.giant` にまとめています。

- Strata KVA 75% Split Prefill（`giant/kva_prefill.py`）：可逆な `_ZeroMLPProxy` により Prefix 後半層の MoE/MLP 計算を一時スキップし、Attention/GDN 状態と厳密 Suffix（`exact_suffix=2048`）を保持します。
- Disjoint Multi-GPU Expert Cache と MoE Tail-Skip（`giant/expert_cache.py`）：EMA ヒート管理付きの `AdaptiveExpertCache`、複数 GPU 間での Expert 重複保持を `peer_holds` 照合で防ぐ `DisjointExpertOwnershipGuard`、および `apply_moe_tail_skip` を備えます。
- 非対称 `k8v4` KV 量子化（非可逆：INT8 Keys + Packed INT4 Values、BF16 比 `2.46×` 圧縮）、二重ストリーム `AsyncKVPrefetcher`、ターン境界を再利用する `MessageBoundaryCache`（`giant/kv_quant_stream.py`）、および ExStrata `ε_A` パリティゲート・`lux giant-plan`（`giant/exstrata_gate.py`）を備えます。

### Selective-Layer `k8v4` CPU Raw Backing と総 KV メモリ会計（`torch_core/ragged_kv.py`）

`EngineBudget(raw_backing_format="k8v4", raw_backing_min_depth=0.50, semigroup_schedule="c3", enable_async_kv_prefetch=True)` を指定すると、深層（`d >= 0.50`）のみを非可逆 `k8v4` 量子化して CPU へ退避し、**浅層（`d < 0.50`）の Raw 退避は破棄します（浅層は CPU から Raw 復元できず `promote_to_raw` は `False` を返します）**。読解時の浅層表現は Clean-State Co-Refresh の再 Prefill で全層を再計算して補完します。1.05M 時の CPU バッキング単体は `6.56 GiB`（BF16 全層 `32.18 GiB` 比 `4.91×`）ですが、GPU Arena・CPU `k8v4` バッキング・CPU 圧縮葉レコード（`compressed_t2`）・親レコードをすべて合算した **Host+GPU 総 KV メモリ会計** の実測値を [docs/benchmarks.md](benchmarks.md) に明記しています。

### GGUF 変換・シャード統合解析・CLI 実行（`gguf/codec.py`, `gguf/engine.py`, `cli.py`）

依存ゼロの GGUF v2/v3 リーダおよびライタにより、リアルタイム PHOTON View と変換モード（`.photon-r.gguf` サイドカーまたは単体更新 `.gguf`）に対応します。

- マルチシャード GGUF 対応（`resolve_gguf_shards`, `read_sharded_gguf_index`, `ShardedGGUFIndex`）：実物の 7 分割 322.59 GB `DeepSeek-V4.1-Flash-1017-abliterated-Mix-256G`（1,043 テンソル）で解析を確認済みです。
- シャード HF Safetensors 対応（`load_hf_gguf_engine`）および `--force-fresh` ハードニングを備えます。
- CLI 実行（`lux gguf-run`）：CPU を既定とし、GPU 利用時は `--device cuda --confirm-gpu` の明示が必要です。

### 補助数理モジュールと計画中の機能（`core/t2mlr.py`, `core/inclusion_exclusion.py`）

- 実装済み補助モジュール：`core/t2mlr.py` は有限反復 Sinkhorn-Knopp 近似による二重確率ブリッジ（有限反復残差あり：行和誤差最大約 `0.08`・$\|M_t\|_2$ 最大約 `1.013`、BF16 丸め限界は `H >= 512`）、`core/inclusion_exclusion.py` は線形の残差減算と `attn_sink` NoPE DC シフトのスタンドアロン補助ユーティリティ（現行の主推論経路からは独立）です。
- ［計画］`v0.9` TBCR 長期記憶統合および `v1.0` Rust ネイティブ推論ランタイム書き換え（`ggml` / `llama.cpp` 量子化カーネル直結）。

## テストと検証範囲

CPU のみで全 86 件の単体・結合・回帰・因果・変異テストを実行できます。主な検証対象は次のとおりです。

- v0.9 機構と厳密因果テスト：`PhotonBlockSummary` Chan 並列分散の厳密結合律（1/2 スロット `< 1e-4`）、ランダム位相 RoPE 打消しに対する 2 次キュムラント / Bessel-$I_0$ の Jensen 優位性、`block_size=1` / `dual_slot=2` での二重計上ゼロ厳密一致、**密・疎・純合併チャンク Prefill 厳密因果テスト（未来トークン改変時の前方出力差 `0.0`）**、massive-key チャネルでの BF16 AABB/球上界保証、`UpperBoundPagedKVCache` 端数親での一意性・`PhotonSemigroupPagedKVCache` 2 段階層リコール、`hf_proxy._gqa_folded_attention` の SDPA 一致、`Qwen35NativeMTPDrafter` のバッチ vs 逐次一致・`kv_cap` 超過検知・`commit_step0` 一致、各種境界・CPU 会計ガード

- v0.8 機構と監査回帰テスト：`Sched B / C3`（`G=64/128` 凸包恒等式＋故意に壊した変異テストでの 100% 違反検出）、Pure-NoPE（`rotary_dim=0`）Semigroup 残余合成・`bg_gate`、Selective `k8v4`、`[k, q]` 1-GEMV・`O(1)` Ring 投機 `K=4/8`、`active_dirty`（sink 専用追記含む）・`saved_comp_bias` ゲート伝播・`q_len==1` 因果マスク・Pure-Dense probe 内自己注意（`ephemeral_kv`）、`SleepTimeConsolidator` 自動ロールバック
- 有界出力 `lm_head` スキップ・`logits_to_keep=1` 一致、KV-Aware Salience・Stage-2 蒸留、Phase G MCQ レスキュー、DeepSeek MLA・`Inkling2LoopForCausalLM`・`Qwen4ExpForCausalLM` 無圧縮一致、マルチシャード GGUF / HF Safetensors、Strata KVA / `k8v4` / `AsyncKVPrefetcher` / `MessageBoundaryCache` / `ExStrata`

Windows PowerShell では環境変数の空文字（`""`）では GPU が隠れないため、CPU 専用検証では **`"-1"`** を指定します。

```sh
# Windows PowerShell (GPU に一切触れずに検証します: torch.cuda.is_available() == False)
$env:CUDA_VISIBLE_DEVICES="-1"
pytest tests -q
```

## 参考にした研究・実装の帰属

### 実装済み要素と出典の区別

- **階層型トークン圧縮の発想元（事前学習方式との明確な違い）**：Fujitsu PHOTON（`arXiv:2512.20687`、2025-12-22）は Pile 134B トークンから階層 chunker / encoder / local decoder をエンドツーエンドで事前学習する方式であり、凍結重みへの後付けや外部 KV 退避は含みません。Lux v0.9 は同論文の「粗階層への複数トークン合併＋密階層の局所展開」という **2 階層構造の発想に着想を得た** ものであり、実装本体は学習済み凍結重み向けに **Quest（`arXiv:2406.10774`）の AABB 上界ルーティング、Chan らの並列分散公式による 2 次キュムラント補正、TurboQuant（`arXiv:2504.19874`）の 4-bit 回転量子化** を組み合わせた量子化付きメモリ階層化エンジンです（富士通 PHOTON 本体アルゴリズムの再実装ではありません）。
- **AABB 上界ページルーティング**：Quest（`arXiv:2406.10774`）の `(k_min, k_max)` 座標軸平行包囲箱上界を KV ヘッド独立・2 段半群親木へ統合しています（ブロック代表＋選択展開の設計空間は InfLLM / ShadowKV / RetrievalAttention 系と共通します）。
- **4-bit 回転 Lloyd-Max 量子化**：TurboQuant（`arXiv:2504.19874`、ICLR 2026）の Haar 直交回転＋最適 Beta 分布 Lloyd-Max 量子化を冷ブロック退避に採用しています。
- **2 次キュムラント / Bessel-$I_0$ 背景補正**：KeepKV（`arXiv:2504.14225`）が指摘した合併時の Attention Sag と高周波 RoPE 位相打消しを、Chan らの並列分散半群統計量による 2 次キュムラント項（背景バイアス `tau_bg=0` のみ調整値ゼロ）で補正しています。
- **独立オプション投機デコード**：`Qwen3.5-4B` 同梱の凍結 `mtp.*` 予測層および `PromptLookupDrafter` を 2 階層 KV 圧縮本体から分離した任意モジュールとして実装しています。
- **凍結重みへの非破壊レトロフィットと動的 Raw KV 復元**：[kmizu/photon-plugin](https://github.com/kmizu/photon-plugin)（MIT、2026-12-06 作成）の設計を出発点としています。
- **有界出力 Prefill（`lm_head` スキップ）**：コミュニティ非公式実装 [kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver PR #12](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/12) および先行実装 `kmizu/photon-plugin` v0.3.0 の設計を参照しています（富士通公式実装ではありません）。
- **補助的な着想元（実装差分の明記）**：
  - `arxiv-2607.29065`：ローリングハッシュ索引の着想（実装は固定基数 `1315423911`、理論 FPR 上界約 `2.9e-4`）。
  - `arxiv-2609.32902`：校正時の出力ヘッド学習率縮小の着想（論文の `1/10–1/20` に対し実装は `0.2×`）。
  - `arxiv-2410.20672`：LoRA 射影の非破壊アダプタ設計（論文の SVD 初期化に対し実装はゼロ初期化）。
  - `arXiv:2504.13171`（Sleep-time compute）：待機時統合の比喩のみ借用（原論文は重み無更新の自然言語書き換え、Lux はアダプタ継続蒸留）。
  - `arxiv-2611.12464`：フレーズドラフトの実験的スキャフォールディング（`phrase_drafter.py`、未学習・主枝のみ検証）。
- **超巨大モデル向け Strata / Sync-Strata / ExStrata 統合基盤（`photon_r.giant`）**：75% KVA Split Prefill、Disjoint Multi-GPU Expert Cache、MoE Tail-Skip、非可逆 `k8v4` KV 量子化、Dual-Stream 非同期 H2D プリフェッチ、ターン境界キャッシュ、`ε_A` パリティゲートを Lux と組み合わせた基盤です。

### 計画（v0.9 〜 v1.0 ロードマップ）

- `v0.9` TBCR 長期記憶統合：対話ターン記憶（Turn Store）と棄権判定（Abstention）を Lux の圧縮 KV・Sleep-Time 基盤の上位層として統合する計画です（`v0.8` には前倒しせず分離設計）。
- `v1.0` Rust ネイティブ推論ランタイム化：Python はオフライン校正専用に限定し、`Byte-Engram`・`k8v4`・Semigroup・Ragged KV・Fused CUDA/PTX コアを Rust へ書き換えて、マルチプラットフォーム実行（Desktop / Android / iOS / `ggml` 接続）を実現する計画です。
- DeepSeek-V4.1・Qwen3.8-Flash-Next 実重みでの GPU 検証。

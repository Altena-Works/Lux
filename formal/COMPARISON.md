# COMPARISON：PHOTON の形式化と Lux / Rust 版の接点

作成日：2026-12-08　対象：`Photon/Bridge.lean`（名前空間 `Photon.Bridge`）

## 0. 前提

- **Lux のソース。** `D:\works\photon-r\src\photon_r\` の Python を読んだ（変更はしていない）。行番号は 2026-12-08 時点の作業ツリーのものである。§1・§2 で引用した 7 ファイル（`torch_core/ragged_kv.py`、`torch_core/semigroup_compactor.py`、`torch_core/evidence_refresh.py`、`retrofit/config.py`、`engine/runtime.py`、`engine/page_table.py`、`gguf/engine.py`）の SHA-256 は、`photon-r/.project-notes/specs/2026-12-08-source-manifest.sha256` に記録された値と一致することを確かめた。§3 で引用した `torch_core/adapter.py` も manifest の値と一致する。`retrofit/trainer.py` は manifest に無いので、作業ツリーのファイル（SHA-256 `2d4471dbf98a7da9…`）を読んだ。以下、パスは `src/photon_r/` を省いて書く。`photon-r/` で始まるパス（テスト、成果物）は Lux のリポジトリの直下からのパスである。
- **Bridge の定義。** すべて ℕ 上で計算できる。再帰も `noncomputable` も使っていない。`lake env lean` は警告なしで通った。検査器 (a)(e) の手順を一時コピーで実行し、Bridge の 71 定数に違反がないこと、公理が `propext`・`Classical.choice`・`Quot.sound` だけであることを確かめた。
- **index の始まり。** 論文は 1 始まりである（§2.1, p.2：`I_g^(l) := {(g-1)C_l + i | i ∈ [C_l]}`）。Lux と Rust は 0 始まりである。Bridge は 0 始まりで定義した。論文の記法（`Photon.Paper.Hier` の `chunkIdx`・`tokSpan`・`metaCtx`）とは、token `b ↦ b + 1`、unit `g ↦ g + 1` で換算する。この換算の選び方は**推定**である。ただし換算後の一致は補題で厳密に示した（§2 の表の「論文の 1 始まり」の行）。

## 1. Lux の階層を Bridge の言葉で書く

Lux の 1 層分の KV 状態（`_LayerRaggedState`、`torch_core/ragged_kv.py:312-381`）は、次の 2 段の階層である。

| 段 | Lux | Bridge |
|---|---|---|
| 位置 | 先頭の `sink_tokens` 個（既定 4、`retrofit/config.py:193`）は sink に固定され、ブロックに入らない（`torch_core/ragged_kv.py:406-419`、`engine/page_table.py:224-228`）。残りが tail に入る。 | 位置 `b` は sink の後の通し番号である。Lux の位置 `p` とは `b = p − S`（`S = sink_tokens`）。runtime の prefill は位置を `arange` で振る（`engine/runtime.py:191`）。 |
| level 1 | leaf block。`C_b = tier2_block_size`（既定 32、`retrofit/config.py:189`、`torch_core/ragged_kv.py:2043`）個のトークンが埋まると閉じる。 | `C_1 = C_b` |
| level 2 | semigroup parent。連続する `G = compact_group` 個の leaf をまとめる（`torch_core/ragged_kv.py:344, 702-711`）。`G` は層ごとに決まる。既定のスケジュール Sched A/B/C3 では 16・32・64・128 のどれかになる（`torch_core/semigroup_compactor.py:30-76`、`torch_core/ragged_kv.py:2026-2036, 2051`）。`compact_groups` 引数を渡すと、スケジュールより優先して任意の値を指定できる（`torch_core/ragged_kv.py:2027-2028`）。Lux が保証するのは `max(1, ·)` で 1 以上にすることだけである（`:344`）。Lux のテストは `G = 2`・`4` も使う（`photon-r/tests/test_looped_moe.py:261`、`photon-r/tests/test_v08_upgrades.py:665`）。スケジュールが無ければ `G = 1` で、親は作られない（`torch_core/ragged_kv.py:2035-2036, 512`）。`naive_mode` のときも親は作られない（`:512`。既定は False、`:378`）。 | `C_2 = G` |

Bridge ではこれを `luxC Cb G`（`l = 1` で `Cb`、それ以外で `G`）と書く。`G` が層ごとに違うので、層ごとに別の階層 `luxC 32 G_lid` になる。Lux に 3 段目以上の親は無い。Bridge の多段の補題（`unitOf_eq_foldl`、`iterate_luxParent`）は、Rust 版が段を増やすときのためにある。

## 2. 対応表

「一致」は、§1 の読み替え（`b = p − S`、`C = luxC C_b G`）のもとで、整数として同じ値を計算するという意味である。

### 接点 1：index の分割（Lux の親 index `b // G` は 0 始まりの `I_g`）

| 内容 | Bridge（Lean 名） | Lux（file:line） | 程度 |
|---|---|---|---|
| token → leaf block | `unitOf C 1 b = b / C_b`（`unitOf_luxC` の左） | `torch_core/ragged_kv.py:439`（`n_full = tail_len // block_size`）、`:594-597`（`bid = len(self.descriptors)`、`s0 = j * block_size`）、`engine/page_table.py:234-247` | 一致 |
| leaf → parent（`b // G`） | `luxParent G b = b / G`、`luxParent_eq_unitOf`（`l = 1`、`C_1 = G`）、`luxParent_eq_parent`、`parent` | `torch_core/ragged_kv.py:905`（`b // g_sz`）、`:1078`（`block_id // self.compact_group`、promote）、`:1102`（同、demote）、`:1127`（`b // g_sz`、スロット数） | 一致 |
| token → parent | `unitOf (luxC Cb G) 2 t = luxParent G (t / Cb)`（`unitOf_luxC`）、`unitOf_succ`、`parent_unitOf`（`(b / C_{≤l-1}) / C_l = b / C_{≤l}`） | 上の 2 行の合成。`torch_core/semigroup_compactor.py:3-4`（「G=16 x 32 tok = 512 raw tokens」） | 一致 |
| 多段の合成 | `unitOf_eq_foldl`（親の連鎖）、`iterate_luxParent`（`b // G` を k 回 = `b / G^k`） | 該当なし（Lux は 2 段） | Bridge が一般化 |
| parent → 子の範囲 | `Hier.chunkIdx0 (C l) g = [g·C_l, (g+1)·C_l)`、`Hier.mem_chunkIdx0` | `torch_core/ragged_kv.py:807-809`（`c0 = pid * g_sz`、`c1 = c0 + g_sz`）、`:880-882`、`:907-909`。`:721-723`（`first_bid = n_existing*g_sz`、`last_bid = n_total_parents*g_sz`）は親 1 つの範囲ではなく、新しく作る親 `[n_existing, n_total_parents)` の子の範囲の和 `[n_existing·G, n_total_parents·G)` である（`chunkIdx0` の和。leaf を level-0 の unit と見た `biUnion_span0`（`C = flatC G`、`l = 1`）に当たる） | 一致 |
| 親の中の位置 | `childOffset`、`parent_mul_add_childOffset`、`childOffset_lt` | 明示的な計算は無い | — |
| ブロック内の位置 | `tokOffset`、`unitOf_mul_add_tokOffset`、`tokOffset_lt` | `torch_core/ragged_kv.py:455`（`canonical_pos = arange(block_size)`） | 対応（`l = 1`） |
| 論文の 1 始まり | `succ_mem_chunkIdx_iff`：`j + 1 ∈ I_{g+1}^(l) ↔ parent C l j = g` | — | 換算は推定、補題は厳密 |

### 接点 2：トークン範囲

| 内容 | Bridge（Lean 名） | Lux（file:line） | 程度 |
|---|---|---|---|
| unit の範囲（半開区間） | `span0 C l g = [g·C_{≤l}, (g+1)·C_{≤l})`、`mem_span0`、`card_span0` | leaf：`engine/runtime.py:177-181`（`s0 = sink_n + bid * block_size`、`s1 = s0 + block_size`）。`torch_core/ragged_kv.py:596-598` は同じ切り方を tail 内の相対位置で行い（`s0 = j * block_size`）、始点の位置を `start_p` に記録する | 一致（Lux 側は `+S`） |
| 閉区間の終端 | `span0_eq_Icc`：終端 `(g+1)·C_{≤l} − 1` | parent：`torch_core/ragged_kv.py:810-811`（`en_pos = leaves[(idx+1)*g_sz - 1].start_pos + block_size - 1`）。leaf：`:586`（`p_starts_gpu + block_size - 1`）。`:957-958` は別物で、一部の子が raw に昇格した親の residual parent である（下の注） | 一致（`:957-958` を除く） |
| 親の範囲 = 子の範囲の和 | `span0_succ` | `torch_core/ragged_kv.py:810-811`（親の始点 = 最初の子の始点、終点 = 最後の子の終点） | 一致 |
| ブロック列 → トークン列 | `biUnion_span0`：`[g₀, g₁)` の和 = `[g₀·C_{≤l}, g₁·C_{≤l})` | `torch_core/evidence_refresh.py:187-188`（`t0 = sink + b0 * block_size`、`t1 = min(doc_len, sink + b1 * block_size)`） | 一致（`doc_len` での切り詰めは Lux 側の追加） |
| 分割 | `disjoint_span0`、`biUnion_span0`（`g₀ = 0`） | 暗黙の前提 | — |
| 論文の 1 始まり | `tokSpan_succ_eq_image`、`succ_mem_tokSpan_iff`、`succ_mem_metaCtx_iff` | — | 換算は推定、補題は厳密 |

**residual parent の範囲（`:957-958`）。** `_collect_residual_and_trailing_cold_records` は、一部の子が raw に昇格した親 `pid` について、残った cold な子 `cold_bids` だけから residual parent を作る（`torch_core/ragged_kv.py:905-962`）。範囲は、最初の cold な子の始点から最後の cold な子の終点まで（`start_pos=leaves[0].start_pos`、`end_pos=leaves[-1].start_pos + block_size - 1`）で、`span0` の部分集合である。端の子が raw なら `span0` より狭い。途中の子だけが raw なら、区間は raw の子のトークンも含み、cold な子の範囲の和にならない。Bridge はこの範囲を定義していない。

### 接点 3：KV の個数

| 内容 | Bridge（Lean 名） | Lux（file:line） | 程度 |
|---|---|---|---|
| 閉じた leaf の数 | `unitsDone C 1 n = n / C_b` | `len(self.descriptors)`（`torch_core/ragged_kv.py:594-595, 667-669`）、`engine/runtime.py:177`（`n_prompt_blocks = (prompt_len - sink_n) // block_size`） | 一致 |
| 完成した parent の数 | `unitsDone C 2 n`、`unitsDone_succ`（= 閉じた leaf の数 `/ G`） | `torch_core/ragged_kv.py:711`（`n_total_parents = len(self.descriptors) // g_sz`）、`:1023`（巻き戻し後の `valid_p`） | 一致（`G ≥ 2` かつ `naive_mode` でないとき。`G = 1` か `naive_mode` なら Lux に親は無い。§1 参照） |
| 完成の判定 | `lt_unitsDone_iff`：`g < unitsDone ↔ span0 C l g ⊆ [0, n)` | `torch_core/ragged_kv.py:713`（完成した分だけ親を作る） | 対応 |
| 親に入らない末尾の leaf | `unitsDone_split`：`unitsDone C l n = unitsDone C (l+1) n · C_{l+1} + unitsDone C l n % C_{l+1}` | `torch_core/ragged_kv.py:965`、`:1131-1133`（`range(len(self.parents) * g_sz, len(self.descriptors))`） | 個数は一致（Lux はさらに raw のものを除く） |
| 全レベルの合計 / 最上位 | `kvStacked`、`kvTop`。`n = T` で `kvStacked_T : = Cost.kvHier`、`kvTop_T : = Cost.kvRec`、`unitsDone_T : = M_l` | 該当なし。Lux のスロット数は `resident_slot_count`（`torch_core/ragged_kv.py:1113-1134`）で、数え方が違う（下記） | 異なる |
| tier のコスト | — | `retrofit/config.py:209`（`tier_costs = (1, 1/4, 1/16, 1/64)`。`C = (4,4,4)` の `1/C_{≤l}` に等しい、LX-PH-4）。`tier1_block_size`・`tier3_block_size`（`retrofit/config.py:188, 190`）は `src` の他の場所から参照されていない（grep で確認） | 比較対象外 |
| GGUF の見積もり | — | `gguf/engine.py:307-310`（`photon_128k = (131_072 // 16 + 512) * bytes_per_slot`） | 異なる（Lux 独自の見積もり） |

**数え方の違い（積み上げか、互いに素か）。** 論文の HierGen は全レベルの KV を積み上げて持つ（`Cost.kvHier = Σ_l M_l`）。RecGen は最上位だけを持つ（`Cost.kvRec = M_L`）。Lux の `resident_slot_count` は、各トークンをちょうど 1 つの tier で数える。式は `n_sink + n_tail + n_raw + (n_active_parents + n_trailing_cold) · s_per` で、`s_per` は dual-slot のとき 2 である（`torch_core/ragged_kv.py:1115-1134`）。したがって Lux の圧縮部分は、RecGen 型の最上位の個数（`kvTop`）に近い。そこに unit あたり `s_per` スロット、raw のトークン、親に入らない末尾の leaf が加わる。インベントリ LX-PH-4 と同じ結論である。Lux の 589.4× などの倍率は「GPU 常駐スロットあたりのトークン数」である。論文の測定値は KV の GiB なので、数値を直接比べられない（LX-PH-14）。

**巻き戻し。** 投機的デコードの巻き戻し（`torch_core/ragged_kv.py:977-1036`）は、閉じたブロックを開き直した後、親の数を `len(self.descriptors) // self.compact_group` に切り詰める（`:1022-1029`）。このため巻き戻しの後でも、親の数は新しい `n` での `unitsDone C 2 n` に等しい（コードの読みによる。実行はしていない）。

## 3. Lux が実装していない論文の構成要素

インベントリ（`photon-r/.project-notes/specs/2026-12-08-lean-formalization-inventory.json`、キー `paper-photon`、LX-PH-1〜17）の結論は、「Lux は PHOTON のモデルを一つも実装していない」である。論文のモデルは、134B トークンの Pile でゼロから学習するモデルの族である。Lux は、凍結した既存モデルの KV キャッシュを変換する仕組みである（LX-PH-1）。

| 論文の構成要素 | Lux の状況 | 根拠 |
|---|---|---|
| Context chunker `C^(l)`（連結 + 学習した線形写像） | 無い。Lux の leaf（dual-slot）の要約は、凍結モデルの K/V に後付けした adapter で、学習するサリエンシーゲートを持つ。parent は学習するパラメータを持たない、質量で重み付けした凸結合である。どちらも論文の `C^(l)` とは別物で、共通なのは連続ブロックへの分割だけである（下の注）。 | LX-PH-3、LX-PH-5、`torch_core/adapter.py`、`torch_core/semigroup_compactor.py` |
| Context encoder `F^(l)`（unit 列上の自己回帰 Transformer） | 無い。圧縮したスロットを、凍結したモデルの attention がそのまま読む。 | LX-PH-3 |
| Converter `U^(l)` と local decoder `G^(l)` | 無い。Lux の「復元」は、CPU に置いた raw KV を戻す操作である（`promote_to_raw`）。生成による復元ではない。 | LX-PH-6 |
| 損失 `L_token + α·L_rec` | 無い。基底の重みは凍結している。「Relaxed Recursive LoRA」は名前が似ているだけである。Lux が学習するのは adapter のパラメータだけで、損失は較正の版によって違う（下の注）。`L_rec` に当たる項は無い。 | LX-PH-1、LX-PH-13、`retrofit/trainer.py` |
| HierGen / RecGen | 無い。各層が実際の K/V を追加して古いブロックを圧縮する動きは、HierGen の手順 (2)（ボトムアップの再符号化）に最も近い。デコーダ側の再構成が無いので RecGen ではない。 | LX-PH-7 |
| chunk 並列デコード | 無い。Lux の並列は 1 本の自己回帰列の投機的デコード（draft-and-verify）であり、別物である。 | LX-PH-15 |
| prefill | Lux の「chunked prefill」は 512 トークンずつ凍結モデルを回す処理である。論文の prefill は学習した階層エンコーダを 1 回通す。共通なのは "chunk" という単語だけである。 | LX-PH-12 |
| 名前だけの一致 | PHOTON-R、PHOTON View、PHOTON 背景、ネイティブ PHOTON 推論、`Photon*` クラス名。論文の構成要素ではない。凍結したままの後付けと動的復元は kmizu/photon-plugin に由来し、論文には無い。 | LX-PH-2、LX-PH-8〜11 |
| Zero-Breaker（注意スコアの上界） | 論文に対応するものが無い。 | LX-PH-16 |

**leaf と parent の要約（chunker の行の注）。** インベントリの LX-PH-3 が「fixed convex average」と呼ぶのは semigroup parent の写像である。LX-PH-5 は `π = softmax(s/τ)` と書くだけで、`s` を学習するかどうかには触れていない。

- **leaf。** `C_b` 個のトークンを、adapter の `PhotonLayerAdapter.compress_block` で 2 スロットに要約する（`torch_core/adapter.py:204-288`。呼び出しは `torch_core/ragged_kv.py:456-458`）。各スロットの Value は、トークンの Value を重み `p1`・`p2` で凸結合したものである。どちらの重みも和が 1 になる（`min_entropy_dual_slot_torch`、`adapter.py:52-75`）。Key も同じ重みで作る（`:256-263`）。重みはサリエンシーのロジットから作る（`:249-251`）。ロジットは `‖k − μ_k‖` に次の 2 つを足し、ヘッドごとの温度 `exp(log_tau)` で割ったものである（`compute_salience_logits`、`:169-202`）。
  - 学習するゲート `salience_out(silu(salience_proj(k)))`。`salience_proj` は Relaxed LoRA である（`:124-128, 180`）。
  - KV-aware の重み `val_res_sal_weight`・`key_contrast_sal_weight` を掛けた項（`:130-134, 187-199`）。

  `μ_k`・`μ_v` は Stage 1 で測ったデータ平均である（`retrofit/trainer.py:125-133`）。Value にはさらに、`val_res_scale` を掛けた学習する残差 `val_out(silu(val_in(·)))` が足される（`adapter.py:136-140, 265-270`）。コードは `val_res_scale ≠ 0` を許し、そのとき Value は凸結合でなくなる。
- **v0.8 の成果物の値。** safetensors を CPU で読んだ（最大絶対値）。
  - `photon-r/artifacts/photon_r_qwen35_4b_v08_sleep.safetensors` ではゲートを学習している。`salience_out.weight` は 0.0291、`log_tau` は 0.113、`val_res_sal_weight` は 0.0028、`key_contrast_sal_weight` は 0.0027 である。
  - `photon_r_qwen25_3b_v08` と `photon_r_inkling2_mini_v08` では、`salience_out`・`log_tau`・KV-aware の重みがすべて 0 である。このため重みは `‖k − μ_k‖` だけで決まる。
  - 3 つとも、`val_res_scale` と `val_out` の出力側（`val_out.lora_b`、`shared_value_out`）が 0 である。このため Value の残差は 0 で、実際の Value は凸結合になる。

  Rust 版で leaf の要約を固定の関数として作ると、ゲートを学習した成果物を再現できない。
- **parent。** 学習するパラメータを持たない。子のスロットを、質量 `w = m / Σm` で重み付けして凸結合する。Key は RoPE で親の位置に回してから足す（`torch_core/semigroup_compactor.py:261-291`、LX-PH-3）。
- **論文。** `C^(l)` は連結に線形写像を続けたものである（§2.1.1, p.3。`Photon.Paper.Model.linChunk`）。`linChunk` の docstring の読みでは、Tables 10–12 の level 1 は連結だけで、level 2 が線形写像を持つ。`C^(l)` は `F^(l)`・`U^(l)`・`G^(l)` と同時に、式 (1) の損失で Pile 上でゼロから学習する（§2.2, p.3、§3, p.5、LX-PH-1）。

**Lux の学習損失（損失の行の注）。** 最適化器に渡すのは adapter のパラメータだけである（`torch_core/adapter.py:338-357`、`retrofit/trainer.py:158-161`）。損失は較正の版によって違う。

- `calibrate`：全 KV の注意出力との MSE（`retrofit/trainer.py:204-206`）。
- `calibrate_v03_value_weighted`：この MSE に、サリエンシーの KL を足す（`:348-365`）。
- `calibrate_v04_retrieval_aware`：さらにブロック検索の KL を足す（`:519-571`）。
- `calibrate_v07_stage2_distill`：全 KV の凍結モデルのロジット（教師）との KL と、次トークンの CE の重み付き和（`:851-864`）。

v0.7 の CE は次トークン予測の損失だが、学習するのは adapter だけである。どの版にも `L_rec`（エンコーダの状態とデコーダの再構成の一致）に当たる項は無い。

このため、論文の形式化が Lux / Rust と直接つながるのは、§2 の 3 つの接点だけである。

## 4. 後の Lux 仕様と Rust 版との接続

1. **Lux 仕様。** Rust 版の着手時に、親仕様（`photon-r/.project-notes/specs/2026-12-08-lean-formalization.md`）を再開して作る。Lux 独自の仕組み（semigroup parent、dual-slot の質量、Zero-Breaker、tier の状態機械、投機的デコードの正確さ）には論文の対応物が無いので、独自の Lean 仕様が要る。Lux 仕様の index・範囲・個数の定義は、`Photon.Bridge` の定義を使うか、それと等しいことを示す。
2. **テストベクトル。** Rust の関数（leaf block、parent、範囲、完成した unit の数）は、次のベクトルで Bridge の定義と同じ値を返さなければならない。`tv_kv_H44` を除き、どれも `decide` でカーネルが検査している。`tv_kv_H44` は `rfl` の補題 `kvStacked_T`・`kvTop_T` から従う。`C = (4,4)` のベクトルは `C_1 = C_2` なので、`C_1` と `C_2` を取り違えた実装も通してしまう。`tv_23`・`tv_kv_23`・`tv_kv_lux` は `C_1 ≠ C_2` なので、この誤りを検出する。2026-12-08 に一時コピーで次の 2 点を確かめた。
   - `decide` を使う 11 個のベクトルそれぞれで、期待値を 1 つ変えると `decide` が失敗する。
   - 新しい 3 つのベクトルで `C_1` と `C_2` を入れ替えると（`luxC 2 3 ↦ luxC 3 2`、`luxC 32 16 ↦ luxC 16 32`）、3 つとも失敗する。

   | Lean 名 | 内容 |
   |---|---|
   | `tv_unit1_44`、`tv_unit2_44` | `C = (4,4)`、トークン 0〜40 の level-1 / level-2 の unit |
   | `tv_parent2_44` | level-1 の unit 0〜11 の親と、親の中の位置 |
   | `tv_tokOffset2_44` | トークン 0〜19 の level-2 の unit の中の位置 |
   | `tv_span_44` | 0 始まりの `span0` と、論文の 1 始まりの `tokSpan H44` |
   | `tv_kv_44`、`tv_kv_H44` | `n ∈ {0, 3, 4, 15, 16, 17, 40, 2048}` での（level-1 の数、level-2 の数、積み上げ合計、最上位、末尾の leaf）。`n = 2048` で `640 = kvHier H44`、`128 = kvRec H44` |
   | `tv_luxParent` | `b // 16`（Sched A）と `b // 128`（Sched C3） |
   | `tv_luxC` | `C_b = 32`、`G = 16` で、sink の後のトークン `t` の（leaf block、parent） |
   | `tv_23` | `C = (2,3)`（`C_1 ≠ C_2`）。トークン 0〜13 の level-1 / level-2 の unit とその中の位置、level-1 の unit 0〜8 の親と親の中の位置、level 1 と level 2 の `span0` |
   | `tv_kv_23` | `C = (2,3)`、`n ∈ {0, 1, 2, 5, 6, 11, 12, 14, 20}` での（level-1 の数、level-2 の数、積み上げ合計、最上位、末尾の leaf） |
   | `tv_kv_lux` | `C_b = 32`、`G = 16`。`n ∈ {0, 31, 32, 511, 512, 543, 1000}` での（閉じた leaf、完成した parent、積み上げ合計、末尾の leaf）。leaf block `b` の（parent、親の中の位置）。トークンの leaf block の中と parent の範囲の中での位置 |

3. **Rust の整数演算。** 非負の整数では、Rust の `/` と `%`（切り捨て）は ℕ の `/` と `%` に一致する。違いは 2 つある。
   - 0 での除算：Lean では `b / 0 = 0` だが、Rust は panic する。Lux は `compact_group` を `max(1, ·)` で 1 以上にしている（`torch_core/ragged_kv.py:344`）。Rust 版も `C_l ≥ 1` を前提にする（Bridge の補題も、分割に関するものは `0 < C_{≤l}` を仮定している）。
   - 桁あふれ：`(g+1)·C_{≤l}` が `u64` / `usize` に収まることを示す必要がある。
4. **Aeneas。** 後で、Rust の index・範囲・個数の関数を Charon と Aeneas で Lean に抽出し、Bridge の定義との一致（refinement）を定理として示す。以下は、インベントリが 2026-12-08 に一次資料から記録した事項である。この文書の作成時にはネットワークを使っておらず、再確認はしていない。
   - Aeneas main（`0a8562f`）の Lean backend は、Lean v4.36.0 と Mathlib `fc4f59e` に固定されている（TOOL-AENEAS-PIN）。この形式化も同じピンである（`lean-toolchain`、`lakefile.toml`）。そのため、抽出した Lean と `Photon.Bridge` を 1 つのプロジェクトで扱える。
   - Aeneas は f32/f64 に対応していない。issue #828 "unsupported floats" は open である（TOOL-AENEAS-FLOAT-GAP）。Lux の float の部分（`k_P`、`v_P`、`ψ`、質量）は Aeneas の対象外とし、許容誤差つきのテストで比べる。Bridge は float を含まないので、全体が Aeneas の対象になる。
   - Rust 側の `#[verify::test]` は、Aeneas が `#guard` に変換する（TOOL-AENEAS-VERIFYTEST）。上のベクトルを `#[verify::test]` に埋め込めば、`cargo test` と抽出後の Lean の両方で同じ期待値を検査できる。
   - Aeneas には Windows 版のバイナリが無い。抽出は WSL2 か Linux の CI で行う（TOOL-AENEAS-WINDOWS）。

## 5. 既知のモデル化の差（論文モジュールが報告しているもの）

どれも学習する写像・幅・生成に関する差であり、§2 の 3 つの接点には影響しない。

- **Teacher forcing。** `G^(l)` の入力はモジュールによって違う。
  - PH-LDEC-1（`Photon.Paper.Model.decodeLevel`）、PH-FULL-1 本体（`Photon.Paper.Model.Photon2.forward`）、PH-FULL-1 の組み立て（`Photon.Paper.Generation.photon2Gen`）では、論文の式のとおり `G^(l)` が自分の出力を読む。
  - PH-DEP-1（`Photon.Paper.Dependency.Photon2Model`）では、level 1 を Dec. (l = 1) Embedder（`decEmb`）経由で teacher forcing する（`decodeLevelTF`。推定）。

  PPL と zero-shot は teacher forcing の HierGen でしか測られておらず、RecGen での品質は測られていない（B.3, p.13。`Photon/Paper/Tables.lean` の PH-T2 の登録行）。
- **level 1 の shift の読み方が 2 通りある。** §2.1.2 の式は、chunk `g` を 1 つ前の latent `X̂_{g-1}` で条件付ける（ずらした条件付け）。
  - PH-DEP-1（`Photon2Model.forward`）と `Photon2.forward` は、これを全レベルで使う（`decodeLevel`・`decodeLevelTF` の `x0 :: xhat`）。
  - `photon2Gen` は level 2 ではずらすが、level 1 ではずらさない。level-0 の chunk `j` は、新しい level-1 latent の `j` 番目で条件付ける（推定）。Def A.2（p.10）と Def A.3（p.11）は、top-down の decoder を最上位の状態 `X_g^(L)` で条件付けると書く。level 1 でもずらすと、最初の chunk が前の meta-context の最後の level-1 latent に依存する。この latent は RecGen の状態に含まれないので、Def A.2/A.3 の形にするにはずらさない読みが要る（`photon2Gen` の docstring）。
- **`photon2Gen` のトークンは独立にサンプルされる。** `X_g` から決まる level-0 の latent ごとに、LM head でトークンを独立にサンプルする（`List.mapM`）。`G^(1)` が読み戻すのはサンプルしたトークンではなく latent である。このため `X_g` を固定すると、meta-context の中のトークンは互いに独立になる。
- **`D_0` と `D_1` の幅。** 本文ではデコーダの出力幅が `D_0` である（`U^(1) ∈ ℝ^{R_1 × D_0}`）。Tables 10–12 では、level-1 のデコーダと LM head が `D_1 = C_1·D_0 = 1664` で動く（`Photon.Paper.Model.Photon2.forward` の docstring と PH-FULL-1 の note、`Photon.Paper.Tables.level_widths_stmt` と PH-PARAM-2 の note）。`L_rec` は各レベルの 2 つの列が同じ幅だと仮定しているが、報告された構成では 1664 と `D_0 = 416` で食い違う（`Photon.Paper.Loss.Lrec` の docstring、PH-LOSS-3）。
- **`R_l = 2` は推定。** 論文は値を書いていない。パラメータ数（5,541,120 = 1664·2·1664 + 2·1664）から推定した（`Photon.Paper.Model.linConverter` の docstring と PH-CONV-1 の note、`Photon.Paper.Tables.R`、PH-PARAM-2）。`Photon/Paper/Cost.lean` は `R_l` を変数のまま扱い、`R_l = 2` は前提が満たせることを示す `Photon.Paper.Cost.H44_premises` にだけ使う。
- **PH-CLAIM-HALF は「footprint」の読み方に依存する。** 「footprint = デコード中に使うモジュールのパラメータ数」と読むと、RecGen の常駐割合は 78.4 / 77.7 / 77.2 % で、半分にならない。この読みで反証した（`Photon.Paper.Claims.recgen_halves_footprint`、`Photon.Paper.Claims.resident_share`、PH-CLAIM-HALF の note）。KV メモリと読むと、Table 2 の DE（decode-heavy）では HierGen 0.023 GiB に対して RecGen 0.012 GiB で、比は 23/12 ≈ 1.92 である。つまりおおよそ半分になる。PF では 0.031 GiB で同じである（`Photon.Paper.Tables.table2`、`Photon.Paper.Tables.kvPredicted`）。
- **0 始まりと 1 始まりの換算は推定。** `Photon/Paper/Hier.lean` と本モジュールで、換算を補題として示した。

## 6. Bridge の側の注意（Lux と比べるとき）

- **sink の分だけずれる。** Bridge の位置は sink の後の通し番号である。Lux の位置 `p` は `p − S` に読み替える（§1）。
- **`T` は割り切れなくてよい。** 論文は `T = G·B` を仮定する（`Hier.PhotonHier.hT`）。Bridge の `unitOf`・`span0`・`unitsDone` は任意の `n` で定義され、完成した unit だけを数える。Lux も、埋まっていないトークンを tail に raw のまま置く。この仮定を使うのは `*_T` の補題だけである。
- **dual-slot。** Bridge は unit の数を数える。Lux は圧縮した unit 1 つに `s_per`（dual-slot のとき 2）スロットを使う。スロット数へ換算するときに掛ける。

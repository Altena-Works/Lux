# 義務表の決定記録

`gen_obligations.py` が `source/paper-inventory.json`（凍結したインベントリ）から
`Photon/Registry/Obligations.lean` を生成する。この文書は、生成規則と、規則からはみ出す例外の理由を記録する。
親文書は `.project-notes/specs/2026-12-08-photon-paper-formalization.md`（§4.1、§4.2、§4.3、§5）。

## 生成規則

- PH-* の各項目に 1 行 `(id, "main", 義務)` を出す。義務は `formalization` 欄から決める。

  | formalization | Obligation |
  |---|---|
  | prove | `.prove` |
  | refute | `.refute` |
  | exec-spec | `.execSpec` |
  | interface-only | `.interfaceOnly` |
  | empirical | `.empirical` |
  | out-of-scope | `.outOfScope` |

- 例外は、スクリプト冒頭の表 `DECISIONS` だけに書く。各行の理由は下の D1〜D3 に書く。
- 結果：41 項目から 44 行（PH-ABS-1 が 1 行を 2 行に置き換え、PH-FULL-1 と PH-THM-A6 が 1 行ずつ加える）。
- 再生成：`python -I obligations/gen_obligations.py`（プロジェクトの根から）。出力は決定的で、同じ入力からは同じバイト列になる。

## 例外の行

### D1　PH-ABS-1：`main` を `table1-max` と `cross-table` に置き換える（どちらも execSpec）

- 要旨の「最大 10^3 倍」は、1 つの命題として真偽を決められない。仕様 §4.1 に従い、表の算術として確かめられる 2 つの事実に分ける。
  - `table1-max`：Table 1 の PHOTON/Vanilla の TPM 比の最大値は 475.3×（1.2B DE）で、10^3 未満である。
  - `cross-table`：表をまたいだ RecGen の比 13642.50/7.35（約 1856×、600M DE）は 10^3 を超える。
- 両方を並べると、10^3 を超えるのは Table 2 と Table 1 を混ぜたときだけだと読める。`main` 行を残すと、どちらの事実が要旨を支えるのかが曖昧になるので、残さない。

### D2　PH-FULL-1：`assembly`（execSpec）を加える

- 仕様 §4.3 の最後の項目による。2 レベルの具体的な構成（`concatChunk`、`StreamEnc`、`linConverter`、`decodeChunk`）から `GenModel` を組み立てる定義が型検査を通ることを、別の行として要求する。
- `main`（interfaceOnly）は合成 D∘E の抽象的なインターフェースのままにする。

### D3　PH-THM-A6：`all-states-corollary`（prove）を加える

- 仕様 §4.3 による。Theorem A.6 の本体（`main`）は `ConsistentFrom`（初期状態から到達できる状態の上だけで一致を要求する Def A.4）を前提に示す。
- 論文の字面どおりの「すべての状態で一致」の形は、本体から導く系として別の行で示す。

## ゲート定理の名前（行は追加しない）

次の 3 つは、生成規則どおりの `main`（prove）行である。仕様 §5 のゲートとして、証明する宣言の名前を次に固定する。

| id | role | 宣言 | 内容 |
|---|---|---|---|
| PH-CENC-1 | main | `StreamEnc.run_prefix` | 因果性：X_g^(l) は A_{1..g}^(l) だけで決まる（S2 のゲート） |
| PH-LDEC-1 | main | `decodeLevel_chunk` | チャンク内の局所デコード（S2 のゲート） |
| PH-DEP-1 | main | `photon2_noninterference` | 「各レベルにシフトがある」解釈の下での依存集合（S3 のゲート） |

## 義務表の指紋（凍結値）

- 値：`frozenObligationsFingerprint = 0xED379221BF68F1ED`（10 進で 17093291584350908909）。`Photon/Check.lean` に置く。
- 計算：64 ビットの FNV-1a を、次の正規形の UTF-8 バイト列にかける。Lean（`Photon.Check.fnv1a64`）と生成スクリプト（`fnv1a64`）が同じ値を独立に計算し、一致を確かめた。

  ```
  <inventorySha256>\n
  <id>\t<role>\t<obligationTag>\n   （行ごと、表の順）
  ```

- 正規形の先頭に、インベントリの SHA-256（`inventorySha256 = de77863a6101218cb36ec771646b76008419d7e4b068ea08da9913aeb597ad24`）を含める。そのため、行を手で書き換えた場合だけでなく、別のインベントリから再生成した場合もビルドが失敗する。仕様 §4.2 (c) の「義務表の SHA-256 が凍結値と一致する」は、この指紋の照合で実装した。
- 義務表を変えてよいのは、この文書に決定を書き足したときだけである。手順：`DECISIONS` を直す → 再生成する → スクリプトが表示する指紋を `frozenObligationsFingerprint` と上の値に写す。

## Check の設計上の決定

- **許される status。** 統合役の指示に従う。prove→{proved, deferred}、refute→{refuted, deferred}、execSpec→{exec, proved, deferred}、interfaceOnly→{interface, exec, proved}、empirical→{recorded, proved}、outOfScope→{excluded}。仕様 §4.2 (c) は empirical を recorded とだけ書くが、測定値の算術を証明した場合（より強い成果）も許す。deferred と excluded は空でない `note` を要する。
- **(a) の対象。** 定義元のモジュール名が `Photon` で始まる定数（`Name.isPrefixOf` で判定。`PhotonX` は含まない）と、Check 自身の定数。Check から import されていないモジュールは見えない。そこで、`requireComplete = true` のときは、`Photon/**/*.lean` の全モジュールが Check から（`Photon.Registry` 経由で）import されていることも要求する。作業中のモジュールでビルドを壊さないよう、この網羅の検査は `requireComplete` が false の間は止めてある。
- **(d) の望遠鏡。** 仕様どおり、`_stmt` の定義の値を（簡約せずに）`forallTelescope` で開く。`¬ P` は `P → False` に展開しない。前提や束縛の型が別の Prop 前提に依存する場合は、閉包を連言で書けないのでビルドエラーにする。インスタンス束縛は非 Prop の束縛として ∃ に入れる。
- **(d) の限界。** (d) は `_stmt` の値の先頭の ∀ の並びにある Prop 束縛だけを見る。∧ や ↔ の内側、または ∀ でない先頭の下に入れ子になった前提は、(d) の対象外である。`_stmt` を別の定数の別名として定義した場合も、先頭が ∀ でないので同じく素通りする。入れ子の前提を持つ proved の行と、その前提が満たせることを示す定理を次に挙げる（各 `_stmt` の定義を読んで確かめた）。添字の範囲の前提（`1 ≤ l ≤ L`、`1 ≤ g`、`g ∈ Icc 1 M_l` など）は、具体的な階層 `toyHier`（`L = 3`、`M = [128, 32, 8, 2]`）と `H44`（`L = 2`、`C = (4, 4)`）で満たせる。
  - PH-CX-1（`prefill_cost_stmt`）、PH-KV-1（`kv_size_stmt`）、PH-KV-2（`kv_access_stmt`）、PH-KV-3（`hier_vs_rec_stmt`）：入れ子の前提は、`C_l ≥ 2`（CX-1、KV-1）、範囲 `1 ≤ l ≤ L`（4 行すべて）と `1 ≤ j ≤ C_l`（KV-1）、支配の閾値 `C_l(2R_l + C_l − 1) ≤ M_l + 1`（KV-2）。`H44_premises`（`L = 2`、すべての `C_l ≥ 2`、`R_l = 2` のとき level 1 が閾値を満たす）。
  - PH-LOSS-4（`cosDist_spec_stmt`）：`x ≠ 0`、`y ≠ 0`、採点する位置での `X^(l−1)_j ≠ 0`。`cosDist_spec_premises`。
  - PH-CX-2（`local_decode_stmt`）：`1 ≤ j ≤ C`、`1 ≤ C`。`local_decode_premises`。
  - PH-CONS-1（`consistentFrom_iff_paths_stmt`）：↔ の右辺の `path 0 = s0`、各ステップが `hierStep` の台に入ること、`(t, b)` がデコーダの台に入ること。`lemA5_nonvacuous`（`exModel`、`n = 0`、`path ≡ exS0`。`n = 0` なのでステップの前提は空であり、`n ≥ 1` の例は置いていない）。
  - PH-NOT-1（`hier_notation_stmt`）、PH-IDX-2（`metaCtx_spec_stmt`）：範囲の前提だけ。`chunkIdx_partition_nonvacuous`（`toyHier`、`l = l' = 1`、`g = 1`）。
  - PH-IDX-1（`chunkIdx_partition_stmt`）：先頭の `1 ≤ l ≤ L` は (d) が `chunkIdx_partition_nonvacuous` で検査する。内側の `g ∈ Icc 1 M_l` は `toyHier` の `M_1 = 32` で満たせる。
  - 前提なし：PH-CENC-1（`run_prefix_stmt`）、PH-TPM-1（`tpm_reproduces_stmt`）、PH-PARAM-1（`param_rows_stmt`）、PH-PARAM-2（`level_widths_stmt`）、PH-ABS-1 の `table1-max`（`abs1_table1_max_stmt`）と `cross-table`（`abs1_cross_table_stmt`）。どれも閉じた事実か、前提のない ∀ である。
  - 前提がすべて先頭にあり、(d) が `nonvacuous?` で検査する：PH-LDEC-1、PH-DEP-1、PH-LEM-A5、PH-THM-A6 の `main` と `all-states-corollary`、PH-RECGEN-DET。
  - 入れ子の前提を持つ proved の行を加えるときは、この一覧に足し、前提が満たせることを示す定理を置く（独立レビューで確かめる）。
- **(b) と (d) の defeq。** 既定の透過度の `isDefEq` で判定する。`_stmt` の宇宙パラメータは新しいメタ変数で具体化するので、宇宙を固定した定理も受け付ける。
- **(e) の例外。** Lean 4.36 は、構成子を 2 つ以上持つ帰納型 `I` に対して、`I.ctorIdx` に `@[implemented_by I.ctorIdx._impl]`（unsafe な構成子タグの読み出し）を自動で付ける（`Lean/Meta/Constructions/CtorIdx.lean`）。`Photon.Registry.Types` の `Obligation` と `Status` がこれに当たる。`I.ctorIdx` が実際に `I.ctorIdx._impl` を指している組だけを、(e) の対象から外す。(a) は外さない。

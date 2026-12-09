# photon_formal：PHOTON 論文の Lean 4 形式化

PHOTON（arXiv:2512.20687v2）の記法、アーキテクチャ、損失、計算量、生成手順と Theorem A.6、表の算術を、Lean 4 と Mathlib で形式化した。目的は、後で作る Lux の Rust 版と比べるときの土台にすることである。Lux と論文が直接つながる 3 つの接点（チャンクの index、トークン範囲、KV の個数）は `Photon.Bridge` にまとめ、`COMPARISON.md` で Lux の Python と対応させた。

## ビルドと検査

前提：elan と、`lean-toolchain` が指す `leanprover/lean4:v4.36.0`。Mathlib（`fc4f59e`）とその依存は、ビルド済みのものを `.lake/packages` に置いてある。`.lake` が無い環境では `lake exe cache get` で取得する（ネットワークが要る）。

1. プロジェクトの直下で `lake build --wfail` を実行する。最後に次の行が出て、成功すれば検査はすべて通っている。

   ```
   Photon.Check ok: … 44 entries; 44/44 obligation rows registered; requireComplete=true; fingerprint 0xed379221bf68f1ed
   ```

   `Photon/Check.lean` は、ビルドの途中で次の 5 つを検査し、1 つでも破れていればビルドを止める。
   - (a) 公理は `propext`、`Classical.choice`、`Quot.sound` だけである。`sorry`、`axiom`、`native_decide`・`bv_decide` の公理を含まない。
   - (b) 登録した定理の型が、命題 `_stmt` と一致する。反証した行では `¬ _stmt` と一致する。
   - (c) 登録が義務表と一致し、許された status だけを使う。義務表の指紋も凍結した値と一致する。
   - (d) 前提を持つ定理には、前提が満たせることを示す `_nonvacuous` がある。
   - (e) `opaque`、`partial`、`unsafe`、`implemented_by`、`extern` を使っていない。
2. 一覧表を作り直すときは `lake env lean --run tools/RegistryMd.lean > REGISTRY.md` を実行する。
3. 義務表を作り直すときは `python -I obligations/gen_obligations.py` を実行する。凍結したインベントリからはバイト単位で同じ `Photon/Registry/Obligations.lean` が出る（2026-12-08 に `cmp` で確認）。

## 結果

義務表の 44 行（論文の 41 項目と、判断で加えた 3 行）の内訳は次のとおりである。先送り（deferred）は無い。

| status | 行数 | 意味 |
|---|---|---|
| proved | 22 | `_stmt` を証明した |
| refuted | 2 | `¬ _stmt` を証明した |
| exec | 8 | 論文の定義・手順を Lean の定義として書いた |
| interface | 4 | 抽象的な型（構造体）として書いた |
| recorded | 8 | 論文の測定値を出典つきで記録した |

主な結果：

- **Theorem A.6（RecGen と HierGen の分布の一致）を証明した。** Def A.4 は、初期状態から到達できる状態だけで一致を求める形（`ConsistentFrom`）にした。前提が空虚でないことを示すモデルも置いた。このモデルの再エンコードは下位の状態を実際に読み、到達できる状態では一貫性を満たすが、すべての状態では満たさない。
- **PH-DEP-1：** 2 レベルのモデルで、トークン i のロジットが依存するのは `depSet2` に含まれるトークンだけであることを、アーキテクチャから導いた（`photon2_noninterference`）。
- **PH-LOSS-5（反証）：** `L_rec = 0` でも `X̂ = X` とは限らない。コサイン距離は尺度によらないので、`X̂ = 2X` でも `L_rec = 0` になる。
- **PH-CLAIM-HALF（反証）：** 「RecGen で GPU に常駐するモデルが半分になる」という主張は、論文自身のパラメータ表と合わない。常駐の割合は 77〜78% である。ただし「footprint」をパラメータ数と読んだ場合の結論である。KV メモリと読めば、Table 2 の DE ではおよそ半分になる。
- **PH-ABS-1：** 同じ規模どうしで比べると、Table 1 の TPM 比の最大は約 475.3× で、10^3 に届かない。10^3 を超えるのは、表をまたいだ比 13642.50 / 7.35（約 1856×）だけである。

各行の宣言名、出典、注記は `REGISTRY.md` にある。

## 限界

- **(d) の検査範囲。** (d) が見るのは、`_stmt` の先頭の ∀ に並ぶ前提だけである。∧ の内側にある前提について、満たせることを示す定理は `obligations/decisions.md` に一覧した。
- **抽象化した対象。** 実数値の構成要素（エンコーダ、デコーダ）は、抽象的な関数として扱った。たとえば PH-CENC-1 の因果性は、状態機械として定義したことから従う。実際の Transformer が因果的であることは示していない。
- **推定した読み方。** 論文に書かれていない読み方は、docstring と注記に「inferred」と書いた。主なものは次のとおりである。
  - level 1 の teacher forcing
  - `D_0` と `D_1` の幅の食い違い
  - `R_l = 2`
  - level 1 の shift の 2 通りの読み方
  - 0 始まりへの換算
  - Fig. 5 の損失は和ではなく平均であること

  一覧は `COMPARISON.md` §5 にある。
- **測定値の扱い。** 論文の測定値そのものの真偽は扱っていない。示したのは、表どうしの算術の整合だけである。
- **Lux 側の範囲。** Lux の仕様、Python との照合、Rust 版はまだ無い。Rust 版に着手するときに、`D:\works\photon-r\.project-notes\specs\2026-12-08-lean-formalization.md` を再開して作る。

## ファイル

| パス | 内容 |
|---|---|
| `Photon/Paper/Hier.lean` | 記法、チャンクの index 分割、meta-context |
| `Photon/Paper/Model.lean` | チャンカー、ストリーミングエンコーダ（因果性）、converter、local decoder、2 レベルの組み立て |
| `Photon/Paper/Dependency.lean` | PH-DEP-1：依存集合と非干渉 |
| `Photon/Paper/Loss.lean` | `L_token`、`L_rec`、コサイン距離、PH-LOSS-5 の反証 |
| `Photon/Paper/Cost.lean` | 読み出し数と KV の個数（厳密な数え方のモデル） |
| `Photon/Paper/Generation.lean` | HierGen、RecGen、Def A.4、Lemma A.5、Theorem A.6、RecGen の決定性 |
| `Photon/Paper/Tables.lean`、`Claims.lean` | 表 1〜12 の記録と算術、PH-CLAIM-HALF、PH-ABS-1 |
| `Photon/Bridge.lean` | Lux / Rust との接点（0 始まりの index、範囲、個数、テストベクトル） |
| `Photon/Check.lean`、`Photon/Registry*.lean` | ビルド時の検査と登録 |
| `obligations/` | 凍結したインベントリ、義務表の生成スクリプト、判断の記録 |
| `REGISTRY.md` | 全 44 行の一覧（生成物） |
| `COMPARISON.md` | Lux の Python との対応、Rust 版との接続方法 |
| `CHECKS.md` | 検査器の変異確認の記録 |

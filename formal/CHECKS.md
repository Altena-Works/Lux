# Check の変異確認（S0）

仕様 §5 の S0 ゲート：`Photon.Check` の検査を 1 つずつわざと破り、そのたびに `lake build` が失敗することを確かめてから、元に戻す。

- 実施日：2026-12-08。Lean 4.36.0、Mathlib `fc4f59e`。
- 対象：最終版の `Photon/Check.lean`（sha256 `c635827b65e5bd867474493ee90cb83fa5f67bbe836063ff2003b0043bd3b36e`）。下の記録は、すべてこの版に対する最後の通し実行のものである。
- 変異は、明記したもの以外 `lake build`（`--wfail` なし）で起こした。`--wfail` で警告がエラーになるからではなく、Check 自身がビルドを止めることを示すためである。

## 手順

1. 統合役が所有する `Photon/Registry.lean`、生成物 `Photon/Registry/Obligations.lean`、`Photon/Check.lean` の写しと sha256 を作業領域に保存した。
2. 使い捨てのモジュール `Photon/Paper/MutationProbe.lean` を置き、確認の間だけ `Photon/Registry.lean` を次のように変えた。

   ```diff
    import Photon.Registry.Types
   +import Photon.Paper.MutationProbe
   ...
    def all : List Entry :=
   -  []
   +  Photon.Paper.MutationProbe.registry
   ```

3. 基準のプローブ（正しい登録が 4 件）：
   - `PH-CX-1`（proved）：`probe_stmt := ∀ n m : Nat, n < m → 0 < n → 1 < m`、`probe : probe_stmt`、`probe_nonvacuous : ∃ n m : Nat, n < m ∧ 0 < n`。(b) と (d) を通す。
   - `PH-LOSS-5`（refuted）：`refuted : ¬ refuted_stmt`。
   - `PH-KV-1`（deferred）：`deferred_stmt` と note。
   - `PH-TPM-1`（exec）：`execDef`。
4. 変異を 1 つずつ入れて `lake build` を実行し、終了コードとエラーを記録した。
5. 最後にプローブを消し、プローブのビルド出力（`.lake/build/{lib/lean,ir}/Photon/Paper/MutationProbe.*`）も消して、3 つのファイルをバイト単位で元に戻した（`cmp` と sha256 で確認）。

## 結果

| # | 変異 | コマンド | 結果 | 失敗の抜粋 |
|---|---|---|---|---|
| 0 | なし（基準のプローブ） | `lake build --wfail` | 成功 | `Photon.Check ok: 160 Photon constants; 4 entries; 4/44 obligation rows registered; …` |
| 1 | `theorem probe_sorry : (2 : Nat) + 2 = 5 := sorry` | `lake build` | 失敗（exit 1） | `(a) Photon.Paper.MutationProbe.probe_sorry depends on axioms [sorryAx]` |
| 2a | `axiom probe_axiom : (2 : Nat) + 2 = 5` と、それを使う定理 | `lake build` | 失敗 | `(a) …probe_uses_axiom depends on axioms [Photon.Paper.MutationProbe.probe_axiom]`、`(a) …probe_axiom depends on axioms […probe_axiom]` |
| 2b | `import Std.Tactic.BVDecide` と `theorem probe_bv (x y : BitVec 8) : (x &&& y) + (x \|\|\| y) = x + y := by bv_decide` | `lake build` | 失敗 | `(a) …probe_bv depends on axioms [Photon.Paper.MutationProbe.probe_bv._native.bv_decide.ax_1_5]` |
| 3 | `probe` の型を `_stmt` と食い違わせる（`1 < m` を `0 < m` に） | `lake build` | 失敗 | `(b) PH-CX-1/main (…probe): type ∀ (n m : Nat), n < m → 0 < n → 0 < m is not defeq to Paper.MutationProbe.probe_stmt` |
| 4 | 登録から `nonvacuous? := ``probe_nonvacuous` を削除 | `lake build` | 失敗 | `(d) PH-CX-1/main (…probe): …probe_stmt has Prop premises; register nonvacuous? : ∃ n m, n < m ∧ 0 < n` |
| 5 | `Obligations.lean` の 1 行を書き換え：`("PH-FIG5", "main", .empirical)` → `.outOfScope` | `lake build` | 失敗 | `(c) obligation table fingerprint 0xf454d60ace446ef8 ≠ frozen 0xed379221bf68f1ed; the table was edited or regenerated from another inventory` |
| 6 | `def probeImpl …` と `@[implemented_by probeImpl] def probeSpec …` | `lake build` | 失敗 | `(e) Photon.Paper.MutationProbe.probeSpec has @[implemented_by Photon.Paper.MutationProbe.probeImpl]` |

仕様が求める 6 種類（sorry、許可外の公理（bv_decide）、`_stmt` と食い違う定理、`_nonvacuous` の削除、義務表の 1 行の書き換え、`implemented_by` の付与）は、1、2b、3、4、5、6 で確かめた。2a は `axiom` 宣言の場合である。

### 追加の確認

| # | 変異 | 結果 | 失敗の抜粋 |
|---|---|---|---|
| 7 | `partial def probeLoop (n : Nat) : Nat := probeLoop n` | 失敗 | `(e) …probeLoop._unsafe_rec is partial`、`(e) …probeLoop is opaque (opaque or partial)` |
| 8 | `Check.lean` の `requireComplete` を `true` に | 失敗（41 件） | `coverage: Photon.Paper.Hier is not imported by Photon.Check (import it in Photon.Registry)` と、未登録の 40 行の `(c) obligation (PH-NOT-1, main) is not registered` など |
| 9 | 登録の側の違反 5 種類を同時に入れる | 失敗（5 件） | `(b) PH-CX-2/main (noSuchDecl): declaration not found`、`(c) (PH-TPM-1, main) registered more than once`、`(c) PH-NOPE/main is not in the obligation table`、`(c) PH-KV-3/main: status …exec not allowed for …prove`、`(c) PH-KV-2/main: …deferred needs a note` |
| 10 | `probe_nonvacuous` を、前提を 1 つ落とした `∃ n m : Nat, n < m` に弱める | 失敗 | `(d) …probe_nonvacuous has type ∃ n m, n < m expected ∃ n m, n < m ∧ 0 < n` |

- 8 の `Photon.Paper.Hier` は、並行して作業中の S1 のファイルである。`Photon.Registry` からまだ import されていないので、網羅の検査が正しく検出した。
- 最初の bv_decide の試行（`x &&& x = x`）は、ビルドが成功した。この目標は bv_decide の前処理（bv_normalize）が SAT を使わずに閉じるので、公理が生じない（`#print axioms` で `[propext, Classical.choice, Quot.sound]` を確認）。Check の見落としではない。SAT を要する目標（2b）に替えて確かめた。

## 元に戻したことの確認

- `Obligations.lean`：変異 5 のあと `python -I obligations/gen_obligations.py` で再生成した。保存した写しと `cmp` で一致した。
- `Check.lean`：変異 8 のあと写しで戻した。`cmp` で一致した。
- `Registry.lean`：戻す前に、プローブ版と `cmp` で一致すること（確認の間にほかの誰も変えていないこと）を確かめた。そのあと写しで戻し、`cmp` と sha256（`4e5bee5d0cfc47573da3c567e7583d17cb076141b12562d7256b88b86410e85b`、作業前と同じ）で一致した。
- `Photon/Paper/MutationProbe.lean` とそのビルド出力を削除した。`Photon/Paper/` には S1 の `Hier.lean` だけが残る。

## 最終状態

```
$ lake build --wfail
info: Photon/Check.lean:177:0: Photon.Check ok: 151 Photon constants; 0 entries; 0/44 obligation rows registered; requireComplete=false; fingerprint 0xed379221bf68f1ed
Build completed successfully (12 jobs).
```

registry は空で、`requireComplete` は false である。

## 追記：統合後（S1〜S4）の状態

- 上の記録の `Check.lean`（sha256 `c635827b…`）は S0 の終わりの版である。その後、統合役は 33 行目だけを `requireComplete : Bool := true` に変えた。現在の sha256 は `85f743ec7e8cd1486ca8413ad529ccd3c2a23a62ab82595147736ffc75a91b00` である。
- 変異 1〜7、9、10 は `requireComplete = false` で実行した。網羅の検査（`requireComplete = true` の分岐）は、変異 8 で確かめた。
- 統合のときに `lakefile.toml` へ `allowNonModules = true` を加えた。Mathlib は `requiresModuleSystem` を設定しているので、`module` ヘッダーの無い Photon のファイルが Mathlib を import するたびに Lake が警告を出す。そのため `--wfail` が失敗していた。Check の検査内容は変わらない。
- Bridge のテストベクトルの変異確認（期待値を 1 つ変える、`C_1` と `C_2` を入れ替える）は `COMPARISON.md` §4 の 2 に記録した。

最終のビルド（2026-12-08、独立レビューの指摘を直した後）：

```
$ lake build --wfail
info: Photon/Check.lean:177:0: Photon.Check ok: 1085 Photon constants; 44 entries; 44/44 obligation rows registered; requireComplete=true; fingerprint 0xed379221bf68f1ed
Build completed successfully (6142 jobs).
```

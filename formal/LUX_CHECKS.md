# Lux.Check の変異確認（R0-C）

仕様 `2026-12-08-lux-v10-rust-and-lean-verification.md` §4 R0 の「Check 変異 8 種検出」：`Lux.Check` の検査を 1 つずつわざと破り、そのたびに `lake build` が失敗することを確かめてから、元に戻した。手順は `CHECKS.md`（Photon の S0）に合わせた。

- 実施日：2026-12-09。Lean 4.36.0、Mathlib `fc4f59e`、Aeneas `0a8562f`。GPU は使っていない（Python は `CUDA_VISIBLE_DEVICES=-1` と `-I` で実行）。
- 対象：`Lux/Check.lean`（sha256 `0160a7d7c3ebece7f33b8e164973fecdeca774617426a2f517a4987c2ed3081a`）、`Lux/Registry/Obligations.lean`（sha256 `9ce9dae8a8e4ed9f976173660c691862fcc105f47b3dd80d32c6e1a22ba3969d`、201 行、指紋 `0x7fe0af930e606849`）。下の記録は、すべてこの版に対するものである。
- 基準の 0 だけ `lake build --wfail` で、変異はすべて `lake build`（`--wfail` なし）で起こした。警告ではなく Check 自身がビルドを止めることを示すためである。各変異のログで、失敗した対象が `Lux.Check` だけであることを確かめた（`Some required targets logged failures: - Lux.Check`）。

## 手順

1. `Lux/Registry.lean`、`Lux/Registry/Obligations.lean`、`Lux/Check.lean` の写しと sha256 を `.project-notes/backup-r0c/orig/` に保存した。
2. 使い捨てのモジュール `Lux/Exec/MutationProbe.lean` を置いた。`Lux.Exec` に置いたのは、(e) の属性の禁止と import 閉包の禁止の両方がかかる場所だからである。確認の間だけ `Lux/Registry.lean` を次のように変えた。

   ```diff
    import Lux.Refine.Spike
   +import Lux.Exec.MutationProbe
   ...
   -def all : List Entry := []
   +def all : List Entry := Lux.Exec.MutationProbe.registry
   ```

3. 基準のプローブ（正しい登録が 4 件）：
   - `V09-SG-1`（proved）：`probe_stmt := ∀ n m : Nat, n < m → 0 < n → 1 < m`、`probe : probe_stmt`、`probe_nonvacuous : ∃ n m : Nat, n < m ∧ 0 < n`。(b) と (d) を通す。
   - `LX-RKV-SM-2`（refuted）：`refuted : ¬ refuted_stmt`。
   - `V09-SG-2`（deferred）：`deferred_stmt` と note。
   - `LX-SG-2`（exec）：`execDef`。
4. 変異は毎回、保存した写しと基準のプローブから作り直し、1 つだけ入れて `lake build` を実行した。終了コードとエラーを記録した。8 と 9 では、`Lux/Rust/MutationProbe.lean` も置いて `Lux.Registry` から import した。
5. 最後にプローブとそのビルド出力を消し、3 つのファイルを元に戻した（下の「元に戻したことの確認」）。

## 結果

| # | 変異 | コマンド | 結果 | 失敗の抜粋 |
|---|---|---|---|---|
| 0 | なし（基準のプローブ） | `lake build --wfail` | 成功 | `Lux.Check ok: 137 Lux constants (3 in Lux.Rust, modules [Lux.Rust.Spike]); 1 Exec/Contract modules isolated; 4 entries; 4/201 obligation rows registered; requireComplete=false; …` |
| 1 | `theorem probe_sorry : (2 : Nat) + 2 = 5 := sorry` | `lake build` | 失敗（exit 1） | `(a) Lux.Exec.MutationProbe.probe_sorry depends on axioms [sorryAx]` |
| 2a | `axiom probe_axiom : (2 : Nat) + 2 = 5` と、それを使う定理 | `lake build` | 失敗 | `(a) …probe_axiom depends on axioms […probe_axiom]`、`(a) …probe_uses_axiom depends on axioms […probe_axiom]` |
| 2b | `import Std.Tactic.BVDecide` と `theorem probe_bv (x y : BitVec 8) : (x &&& y) + (x \|\|\| y) = x + y := by bv_decide` | `lake build` | 失敗 | `(a) …probe_bv depends on axioms [Lux.Exec.MutationProbe.probe_bv._native.bv_decide.ax_1_5]` |
| 3 | `probe` の型を `_stmt` と食い違わせる（`1 < m` を `0 < m` に） | `lake build` | 失敗 | `(b) V09-SG-1/main (Lux.Exec.MutationProbe.probe): type ∀ (n m : ℕ), n < m → 0 < n → 0 < m is not defeq to Exec.MutationProbe.probe_stmt` |
| 4 | 登録から `nonvacuous? := ``probe_nonvacuous` を削除 | `lake build` | 失敗 | `(d) V09-SG-1/main (…probe): …probe_stmt has Prop premises; register nonvacuous? : ∃ n m, n < m ∧ 0 < n` |
| 5 | `Obligations.lean` の 1 行を書き換え：`("V09-GQA-4", "main", .empirical, .nonClaim)` → `.outOfScope` | `lake build` | 失敗 | `(c) obligation table fingerprint 0x8924273c3072c68 ≠ frozen 0x7fe0af930e606849; the table was edited or regenerated from other sources` |
| 6a | プローブ（`Lux.Exec`）に `import Mathlib.Algebra.Order.Ring.Nat` | `lake build` | 失敗 | `(e) the import closure of Lux.Exec.MutationProbe contains 420 banned modules, e.g. [Mathlib.Algebra.Order.Ring.Nat, Mathlib.Algebra.Order.Group.Nat, Mathlib.Algebra.Order.GroupWithZero.Canonical]` |
| 6b | プローブ（`Lux.Exec`）に `import Aeneas` | `lake build` | 失敗 | `(e) the import closure of Lux.Exec.MutationProbe contains 1485 banned modules, e.g. [Aeneas, Aeneas.Command, Aeneas.Data]` |
| 7a | `def probeImpl …` と `@[implemented_by probeImpl] def probeSpec …` | `lake build` | 失敗 | `(e) Lux.Exec.MutationProbe.probeSpec has @[implemented_by Lux.Exec.MutationProbe.probeImpl]` |
| 7b | `partial def probeLoop (n : Nat) : Nat := probeLoop n` | `lake build` | 失敗 | `(e) …probeLoop._unsafe_rec is partial`、`(e) …probeLoop is opaque (opaque or partial)` |
| 8a | `Lux/Rust/MutationProbe.lean` に `def probeFloat (x : Float) : Float := x + 1.0`（`rustModules` に追加） | `lake build` | 失敗 | `(f) Lux.Rust.MutationProbe.probeFloat mentions float names [Float]` |
| 8b | `Lux/Rust/MutationProbe.lean` に `def F32 : Type := UInt32` と `def probeF32 (x : F32) : F32 := x`（`rustModules` に追加） | `lake build` | 失敗 | `(f) …probeF32 mentions float names [Lux.Rust.MutationProbe.F32]`、`(f) …F32 mentions float names [Lux.Rust.MutationProbe.F32]` |

仕様が求める 8 種類は、1（sorry）、2（許可外の公理：2a が `axiom`、2b が `bv_decide`）、3（`_stmt` と食い違う定理）、4（`_nonvacuous` の欠落）、5（義務表の 1 行の書き換え）、6（`Lux.Exec` からの Mathlib または Aeneas の import：6a と 6b）、7（`implemented_by` と `partial def`：7a と 7b）、8（`Lux.Rust` への `Float` と `F32`：8a と 8b）で確かめた。

### 追加の確認

| # | 変異 | 結果 | 失敗の抜粋 |
|---|---|---|---|
| 9 | `Lux/Rust/MutationProbe.lean`（float なし）を import し、`rustModules` には加えない | 失敗 | `(f) Lux.Rust.MutationProbe is imported but missing from Lux.Registry.rustModules` |
| 10 | `Check.lean` の `requireComplete` を `true` に | 失敗（197 件） | 未登録の 197 行（201 − 4）の `(c) obligation (LX-PH-3, main) is not registered` など |
| 10b | 10 に加えて、どこからも import しない `Lux/Spec/Stray.lean` を置く | 失敗（198 件） | `coverage: Lux.Spec.Stray is not imported by Lux.Check (import it in Lux.Registry)` と、10 の 197 件 |

## 元に戻したことの確認

- `Obligations.lean`：`python -I obligations/gen_lux_obligations.py` で再生成した。保存した写しと `cmp` で一致した。
- `Check.lean` と `Registry.lean`：保存した写しで戻し、`cmp` と sha256 で一致した。
- `Lux/Exec/MutationProbe.lean`、`Lux/Rust/MutationProbe.lean`、`Lux/Spec/Stray.lean` と、空になった `Lux/Exec/`、`Lux/Spec/` を削除した。ビルド出力（`.lake/build/{lib/lean,ir}/Lux/{Exec,Spec}/…` と `.lake/build/{lib/lean,ir}/Lux/Rust/MutationProbe.*`）も削除した。
- R0-C の前からあったファイル 31 個（`Photon/`、`Photon.lean`、`lakefile.toml`、`lake-manifest.json`、`Lux/Rust/*`、`Lux/Refine/*`、`conformance/*`、`obligations/` の既存分、文書類）の sha256 は作業前と同じである（`.project-notes/backup-r0c/before.sha256`）。

## 最終状態

```
$ lake build --wfail
info: Photon/Check.lean:177:0: Photon.Check ok: 1085 Photon constants; 44 entries; 44/44 obligation rows registered; requireComplete=true; fingerprint 0xed379221bf68f1ed
info: Lux/Check.lean:253:0: Lux.Check ok: 127 Lux constants (3 in Lux.Rust, modules [Lux.Rust.Spike]); 0 Exec/Contract modules isolated; 0 entries; 0/201 obligation rows registered; requireComplete=false; fingerprint 0x7fe0af930e606849
Build completed successfully (6760 jobs).

$ python -I conformance/check_aeneas_manifest.py
PASS 2 files match D:\works\lux-formal\Lux\Rust\MANIFEST.sha256
```

Lux の registry は空で、`requireComplete` は false である。`Lux/Rust/Spike.lean`（Aeneas の出力）と `Lux/Refine/Spike.lean` は (a)、(e)、(f) を通る。

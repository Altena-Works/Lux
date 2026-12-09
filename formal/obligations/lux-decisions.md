# Lux 義務表の決定記録

`gen_lux_obligations.py` が `source/` の凍結した 3 ファイルから `Lux/Registry/Obligations.lean` を生成する。この文書は生成規則と、規則で決めた行の内訳を記録する。
親文書は `D:\works\photon-r\.project-notes\specs\2026-12-08-lux-v10-rust-and-lean-verification.md`（r2、§3.2、§3.3、§4 R0）と、その親 `2026-12-08-lean-formalization.md`（r3、§4.2 の 6）。Photon の義務表（`decisions.md`）は変えない。

## 入力（凍結した写し）

| ファイル | 元 | SHA-256 |
|---|---|---|
| `source/v08_inventory.json` | `photon-r/.project-notes/specs/2026-12-08-lean-formalization-inventory.json` | `39b64d55584a8686a55806e53d6341624ebea3c66eba415172e16a8ca7331644` |
| `source/v08_map.md` | `photon-r/.project-notes/specs/2026-12-08-lean-formalization-map.md` | `d22e9bfaf24ebf92c392693677e940e6deb893390a58765c6423fb2125f289cd` |
| `source/v09_inventory.json` | R0-A で作成済み | `ddcf3edee0dbe7ecbb761625e78edf01b4b6d44702f0a0bcd0f680a4faa1a408` |

- v0.8 の優先度（P0/P1/P2）は JSON に無く、マップ §2 の表にだけある。親仕様 §4.2 の 6 も「インベントリとマップ §2 の表の凍結した写し」を入力にしている。そのためマップも写した。

## 生成規則

- **v0.8。** マップ §2.1〜§2.4 の表の行のうち、優先度が P0 か P1 の id。
  - 優先度はセルの先頭の `P0`/`P1`/`P2` で決める。括弧内の注記は見ない。
  - `PH-*` は外す。PH-NOT-1、PH-IDX-1、PH-IDX-2 の 3 件が該当し、これらの行は Photon の義務表にある。
  - 義務は、マップの「義務」欄から全角括弧（…）を除いた文に現れる語（prove、refute、exec-spec、interface、empirical、out-of-scope）を、現れた順に取る。最初の語を `main` にし、2 つ目以降はその語を役割名にする（例：`("BE-PACK-1", "refute", .refute, .p0)`）。
  - `a / b` は、同じ行に並ぶ id にそれぞれ割り当てる（LX-HP-DISPATCH-16 は prove、LX-HP-BYPASS-17 は exec-spec）。
  - id は v08_inventory.json に実在しなければならない（スクリプトが検査する）。
  - マップ §2.5 以降にだけ現れる id（TEST-*、ML-*、TOOL-*、UNT-* の一部）は、優先度が無いので表に入れない。
- **v0.9。** v09_inventory.json の 50 項目それぞれに 1 行 `(id, "main", formalization)`。優先度の欄には `tier` を入れる（T1/T2/T3/non-claim）。
- 語と `Obligation` の対応：prove→`.prove`、refute→`.refute`、exec-spec→`.execSpec`、interface と interface-only→`.interfaceOnly`、empirical→`.empirical`、out-of-scope→`.outOfScope`。
- 結果：201 行。v0.8 は 133 id、151 行。v0.9 は 50 行。
- 比較方式（EX/AE/FV/PT）は行に入れない。ソースのマップと v0.9 の `comparison` 欄に残る。Check が使わないためである。
- 再生成：`CUDA_VISIBLE_DEVICES=-1 python -I obligations/gen_lux_obligations.py`（プロジェクトの根から）。出力は決定的で、2 回生成してバイト一致を確かめた。

## マップと JSON の `formalization` が食い違う行

上の規則はマップを正とする。親仕様 r3 も、見つかった食い違い（LX-RKV-RB-1、RD-SEMI-1）をマップの「prove + refute」に従って決めている。P0/P1 の 133 id の内訳は次のとおり。

- 一致（105 id）：マップの語が 1 つで、JSON と同じ。
- 複合で、先頭が JSON と同じ（11 id、役割を 1 つ追加）：BE-HASH-1、BE-TOK-1、BE-IDX-1、WF-DQ-1、LX-ROPE-2、LX-ADP-6、LX-RKV-APPEND-1、LX-ER-BUDGET-1、LX-CG-SPEC-1、LX-PT-DESC-1、LX-KV-Q8-35。
- 複合で、JSON は 2 つ目の語（7 id）：BE-PACK-1、BE-HASH-4、BE-AUX-SYN、WF-GREEDY-3、RD-SEMI-1、LX-RKV-GATE-1、LX-RKV-RB-1。JSON はどれも refute で、マップは「prove + refute」。`main` は prove、`refute` を追加の役割にする。
- JSON の語がマップに無い（10 id、マップの語に置き換わる）：

  | id | 優先度 | JSON | マップ（採用） |
  |---|---|---|---|
  | LX-PH-7 | P0 | interface | exec-spec |
  | WF-DEF-1 | P1 | exec-spec | prove |
  | DS-DEF-1 | P0 | exec-spec | prove |
  | LIT-2611-1 | P1 | out-of-scope | prove |
  | UNT-TORCH-BREAKER | P0 | exec-spec | refute |
  | UNT-ARENA-GPU | P1 | exec-spec | empirical |
  | LX-SPEC-PLD-1 | P0 | exec-spec | prove |
  | LX-RT-SPEC-13 | P1 | prove | refute |
  | LX-CFG-PROFILE-24 | P1 | prove | exec-spec |
  | TOOL-EX-K8V4-QUANT | P0 | exec-spec | prove |

  マップは 1 つのセルに複数の id をまとめることがある（WF-DEF-1 と WF-SOFT-1、DS-DEF-1 と DS-INV-1 など）。そのため、まとめた id の一方だけが定義である行（WF-DEF-1、DS-DEF-1）も prove になる。この 10 行の義務を変えるときは、下の手順で表を変える。

## 行数の内訳（優先度 × 義務）

| 優先度 | prove | refute | execSpec | interfaceOnly | empirical | 計 |
|---|---|---|---|---|---|---|
| P0 | 53 | 8 | 24 | 3 | 2 | 90 |
| P1 | 20 | 16 | 22 | 1 | 2 | 61 |
| T1 | 6 | 0 | 0 | 0 | 0 | 6 |
| T2 | 22 | 3 | 4 | 0 | 0 | 29 |
| T3 | 9 | 0 | 0 | 1 | 0 | 10 |
| non-claim | 0 | 0 | 0 | 0 | 5 | 5 |

prove か refute の行は 137 行ある。これが deferred の上限（20%）の分母の候補になる。分母の正式な定義（PH の扱いを含む）は R9 で決める。

## 義務表の指紋（凍結値）

- 値：`frozenObligationsFingerprint = 0x7FE0AF930E606849`。`Lux/Check.lean` に置く。生成物の先頭のコメントにも同じ値を書く（コメントは検査に使わない）。
- 計算：64 ビットの FNV-1a を、次の正規形の UTF-8 バイト列にかける。Lean（`Lux.Check.fnv1a64`）と生成スクリプト（`fnv1a64`）が同じ値を独立に計算し、一致を確かめた。

  ```
  <sha256 of v08_inventory.json>\n
  <sha256 of v08_map.md>\n
  <sha256 of v09_inventory.json>\n
  <id>\t<role>\t<obligationTag>\t<priorityTag>\n   （行ごと、表の順）
  ```

- 正規形の先頭に入力 3 つの SHA-256 を含めるので、行を手で書き換えた場合だけでなく、別の入力から再生成した場合もビルドが失敗する。
- 義務表を変えてよいのは、この文書に決定を書き足したときだけである。手順：規則（スクリプト）を直す → 再生成する → スクリプトが表示する指紋を `frozenObligationsFingerprint` と上の値に写す。

## Check の設計上の決定

- **型。** `Obligation`、`Status`、`Entry` は凍結した `Photon.Registry.Types` のものを `Lux.Registry` に再輸出する。許される status、(b) と (d) の手順は `Photon.Check` と同じにした（`decisions.md` の「Check の設計上の決定」）。Lux が加えたのは、行の帯を表す `Priority` だけである。
- **(a) の対象。** 定義元のモジュール名が `Lux` で始まる定数と、Check 自身の定数。`Lux.Registry` から import されていないモジュールは見えない。
- **(e) の範囲。** 仕様 §3.3 どおり、属性の禁止は `Lux.Spec`、`Lux.Exec`、`Lux.Rust`、`Lux.Refine` のモジュールに、import 閉包の禁止は `Lux.Exec` と `Lux.Contract` のモジュールにかける。閉包で禁止するのは、根が `Mathlib`、`Aeneas`、`AeneasMeta` のモジュールと `Lux.Rust.*` である。`Photon.*` の属性は `Photon.Check` (e) が検査する。
- **IO 駆動部の許可リスト。** `Lux.Registry.ioDrivers`（初期は空）。指定した宣言と、その名前を接頭辞に持つ補助宣言を (a) と (e) から外す。外せるのは `Lux.Contract` のモジュールにある定数だけで、`Lux.Rust` などには効かない。
- **(f)。** `Lux.Rust` のモジュールの定数ごとに、`axiom` 宣言でないこと、`sorryAx` を使わないこと、型と値に `Float`、`Float32`、または成分に `F32`/`F64` を持つ名前が現れないことを見る。Aeneas（`0a8562f`）の Lean 標準ライブラリには `F32`/`F64` という名前が無い（grep で確認）。そのため、名前で検出する。auto-bound implicit は、環境からは検出できないので見ない（`lakefile.toml` が `autoImplicit = false` を全体に設定している）。
- **(f) の網羅。** ファイルを読まずに、`Lux.Registry.rustModules` と import された `Lux.Rust.*` モジュールの集合が一致することを見る。ディスク上に `Lux/Rust/X.lean` があり、一覧にも import にも無い場合は、Lean の中からは分からない。G3（`check_aeneas_manifest.py`）はそのファイルを検出するが、`--write` で manifest を書き直した後は検出しない。この穴は R1 以降の課題として残す。
- **`requireComplete`。** R0〜R8 は `false`、R9 で `true` にする。`true` のとき、(c) は全行の登録を要求し、網羅の検査は `Lux/**/*.lean` の全モジュールが import されていることを要求する。後者はディレクトリの一覧を読むので、Lake のキャッシュが残っていると働かない。新しいビルドでだけ信頼できる（`Photon.Check` と同じ作り）。
- **ゲート名指しの定理（deferred 不可）。** 仕様 §4 の検証打ち切り規則にあるが、今回の (a)〜(f) には含めていない。対象の行が登録される R1 以降に Check へ加える。

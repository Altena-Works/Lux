# Lux / PHOTON Lean 4 形式化マップ（草案 v0）

作成日: 2026-12-08。読み取りのみで作成した草案で、Lean ファイルはまだ1つも作っていない。

入力:
- サーベイ 7 本: paper-photon, py-core, py-torch-core, py-engine-giant, tests-oracles, tooling-rust-lean, mathlib-scout
- 監査報告 D:/works/reports/Lux-v0.8監査報告.md

この文書の各項目は、サーベイの inventory id（例 `BE-HASH-1`）で元の記述に戻れる。

---

## 0. 前提と凡例

### 0.1 固定するもの

| 項目 | 値 | 根拠 |
|---|---|---|
| Lean | v4.36.0 | 計画のピン。mathlib-scout が C:/Users/nisim/pnp/pequalnp-proofs/lean の lake-manifest で確認 (ML-ENV) |
| Mathlib | rev fc4f59e577feb1a4956671bc04ac18aaaf8cd842 | 同上 |
| Aeneas（将来） | main 0a8562fa5bf989a4ecfd7d89af51f6b70509142b (2026-12-07) | backends/lean の lean-toolchain = v4.36.0、mathlib = fc4f59e…。計画のピンと完全一致 (TOOL-AENEAS-PIN、一次資料をサーベイが取得) |
| Charon（将来） | charon-pin 3f69bd9f4c823f77943875ae377a43b7e2c3117a、Rust nightly-2026-11-25 | TOOL-AENEAS-PIN |

### 0.2 行番号の基準

- 行番号は D:/works/photon-r の作業ツリー（2026-12-08 時点）を指す。git status では 21 ファイルが未コミットの変更を含む。
- 主要 Python 34 ファイルの SHA-256 を次に保存した: C:/Users/nisim/AppData/Local/Temp/claude/s/070095882397/scratchpad/formal-understand/synthesis/source-manifest.sha256
- 監査報告の行番号は修正前の木を指す箇所がある。例えば §3.5 の「gate が saved_comp_bias に反映されない」(ragged_kv.py:1145-1150) は、現行の木では修正済み。LX-RKV-GATE-1 と TEST-V08-15 がそう読んでいる。
- 本マップでは次の4箇所を自分で読み、サーベイの行番号と一致することを確かめた:
  - core/byte_engram.py:72-73, 78-104, 215, 787-796
  - core/water_filling.py:68, 105, 117, 198, 202, 224, 265
  - giant/kv_quant_stream.py:83-123
  - torch_core/semigroup_compactor.py:162（親中心 = 子 p̄ の単純平均）

### 0.3 パス略記

起点は D:/works/photon-r/。
- `core/` = src/photon_r/core/
- `tc/` = src/photon_r/torch_core/
- `eng/` = src/photon_r/engine/
- `gi/` = src/photon_r/giant/
- `gg/` = src/photon_r/gguf/
- `rf/` = src/photon_r/retrofit/
- `tests/`, `scripts/`, `docs/`, `README.md` はリポジトリ直下

### 0.4 記号

- **[code]**: 実装の実際の挙動。**[doc]**: docstring、README、docs の主張。両者は常に分けて書く。
- 証拠ラベル:
  - 【probe】: サーベイが CPU で実行して確認した
  - 【src】: 一次資料（ソース・公式文書・リリース一覧）で確認した
  - 【読解】: コードを読んだだけ
  - 【未確認】: どれでもない
- 優先度:
  - **P0**: Rust v1.0 の対象（Byte-Engram、k8v4 backing、Semigroup compaction、Ragged KV、decode/speculative core）。その正しさの主張と、比較契約の基盤を含む。
  - **P1**: v1.0 が呼ぶ補助ロジック、または監査の主要な反証。
  - **P2**: 論文だけの内容、オフライン校正、死んだコード、経験的な数値。
- Rust 比較方式:
  - **EX**: 整数またはビットの完全一致
  - **AE**: Aeneas refinement 証明
  - **FV**: float ベクトルを許容誤差つきで比較
  - **PT**: property test
  - **—**: 比較しない

---

## 1. Lean プロジェクト構成

### 1.1 パッケージ

1 パッケージに 2 ライブラリと 2 実行ファイルを置く。論文の形式化は `Photon` に分ける（決定 D17）。

```lean
-- lakefile.lean（草案・未ビルド）
import Lake
open Lake DSL

package «lux-formal» where
  leanOptions := #[⟨`autoImplicit, false⟩, ⟨`relaxedAutoImplicit, false⟩]

require mathlib from git
  "https://github.com/leanprover-community/mathlib4" @ "fc4f59e577feb1a4956671bc04ac18aaaf8cd842"
-- Aeneas は M9 で追加する。追加時の Lean/Mathlib のピンは Aeneas の backends/lean と一致させる。
-- require aeneas from git "https://github.com/AeneasVerif/aeneas" @ "0a8562fa…" / "backends/lean"

@[default_target] lean_lib Photon
@[default_target] lean_lib Lux
lean_exe «gen-vectors» where root := `Lux.Contract.GenVectors
lean_exe «lux-oracle»  where root := `Lux.Contract.Oracle
```

- lean-toolchain は `leanprover/lean4:v4.36.0` とする。
- mathlib の build cache は C:/Users/nisim/pnp/pequalnp-proofs/lean の lake-manifest を写して再利用できる。これはサーベイ ML-ENV の観察で、実際に試してはいない。

### 1.2 設計規約

1. **Spec 層（ℝ、noncomputable）と ℚ の双子。** ベクトルが要る定義には ℚ 版を置き、`(specQ x : ℝ) = specR x` を証明する。ℚ 版がそのまま厳密なベクトル生成器になる。
2. **Exec 層。** 型は UInt64、BitVec、Nat、ZMod (2^61−1)、Float32/Float を使う。Float は v4.33 以降の core 論理モデルで、RNE 丸めが定義されている (TOOL-LEAN-FLOATMODEL、ML-FLOAT-1)。超越関数は opaque なので、Exec 層では関数を引数に取るインタフェースとして扱う (ML-FLOAT-2)。
3. **Rust との関係を主張する定理では `native_decide` を使わない。** これは TOOL-LEAN-TRUST による。`native_decide` を許すのはベクトル生成モジュールだけで、出力には「経験的」と明記する。
4. **Mathlib に無いものは Lux.Spec.Basic に局所定義する。**
   - log-sum-exp と softmax (ML-GAP-LSE)
   - round-half-to-even `rne` (ML-GAP-RNE)
   - Fin 上の first-max argmax (ML-ARGMAX)
   - `IsProb` 述語。`stdSimplex` は 2026-08-29 に非推奨になったので避ける (ML-SIMPLEX)
   - Float→ℚ の橋渡しは作らない（決定 D21）。必要になったときに作る。
5. **Audit 層の書き方。** 主張ごとに `theorem <claim>_holds` か、反例を与える `theorem <claim>_refuted`（具体的な証拠を `decide` / `norm_num` で検査）を置く。各定理には [doc] の出典行と [code] の出典行を docstring に記録する。

### 1.3 モジュール木と担当 inventory id

```
Photon/
  Paper/Hier.lean         PH-NOT-1, PH-IDX-1, PH-IDX-2
  Paper/Model.lean        PH-ENC-1, PH-CHUNK-1, PH-CENC-1, PH-STEP-1, PH-DEC-1, PH-CONV-1, PH-LDEC-1, PH-FULL-1
  Paper/Dependency.lean   PH-DEP-1（論文には書かれていない。論文の定義から導出）
  Paper/Loss.lean         PH-LOSS-1, PH-LOSS-2, PH-LOSS-3, PH-LOSS-4
  Paper/Generation.lean   PH-GEN-1, PH-GEN-2, PH-CONS-1, PH-LEM-A5, PH-THM-A6
  Paper/Cost.lean         PH-CX-1, PH-CX-2, PH-KV-1, PH-KV-2, PH-KV-3
  Paper/Tables.lean       PH-KV-4, PH-TPM-1, PH-T1, PH-T2, PH-T3, PH-ALPHA, PH-FIG5, PH-EXP-1, PH-EXP-2, PH-PARAM-1, PH-PARAM-2
  Paper/Claims.lean       PH-LOSS-5, PH-RECGEN-DET, PH-CLAIM-HALF, PH-ABS-1（論文の自己矛盾）
  Bridge.lean             論文と Lux で共有する補題だけ: PH-IDX-1↔LX-PH-3, PH-IDX-2, PH-KV-1↔LX-PH-4, LX-PH-17
Lux/
  Spec/Basic.lean         LSE/softmax, rne, argmaxFin, IsProb（ML-GAP-LSE, ML-GAP-RNE, ML-ARGMAX, ML-SIMPLEX, ML-CM-1..3, ML-JENSEN-1..3）
  Spec/Rope.lean          RD-ROT-1, RD-DEF-1, RD-DIR-1, RD-REL-1, RD-DC-1, LX-ROPE-2, LX-ROPE-3, LX-ROPE-4, LX-ROPE-5
  Spec/Compress.lean      CG-HULL-1, CG-SUP-1, CG-MLA-1, CG-AUDIT-1, LX-ADP-2, LX-ADP-4, LX-ADP-5, LX-ADP-6
  Spec/DualSlot.lean      DS-DEF-1, DS-INV-1, DS-HARD-1, LX-ADP-3, LX-PT-COMPRESS-3, LX-PH-5
  Spec/Semigroup.lean     RD-SEMI-1, LX-SG-1, LX-SG-2, LX-PH-3
  Spec/Attention.lean     LX-AR-FULL-7, LX-AR-RAGGED-8, LX-RKV-ATTN-1, LX-RKV-MASK-1, LX-CG-GATTN-1, IE-MERGE-1, IE-SINK-1, LX-RKV-IE-1
  Spec/Mass.lean          LX-RKV-SEMI-2, LX-PT-MASS-6, IE-SUB-1, IE-MASS-1, IE-PIGEON-1
  Spec/Accounting.lean    LX-PH-4, LX-PH-14, LX-RKV-RES-1（ℝ 側の補題）
  Spec/WaterFilling.lean  WF-DEF-1, WF-SOFT-1
  Spec/DeltaNet.lean      LX-CG-DN-1, LX-FDN-1
  Spec/Gate.lean          LX-ER-GATE-1, LX-ADP-7
  Spec/Mcq.lean           LX-ER-MCQ-1
  Spec/DCTracker.lean     LX-GG-DC-32
  Spec/Adapter.lean       LX-ADP-1, LX-PH-13
  Spec/T2MLR.lean         TM-UPD-1, TM-DECAY-1, TM-LYAP-1, LX-T2-2（P2）
  Exec/Float.lean         binary16/bfloat16 Format, f32ToF16, roundTiesEvenInt（TOOL-LEAN-FLOATMODEL, ML-FLOAT-1, ML-FLOAT-3, ML-FLOAT-FMT）
  Exec/Engram/Hash.lean   BE-CONST-1, BE-HASH-1, BE-HASH-2, BE-HASH-3, BE-FP-1, BE-PACK-1, LIT-2607-1, TOOL-EX-ENGRAM-HASH
  Exec/Engram/Winnow.lean BE-WIN-1
  Exec/Engram/Tokens.lean BE-TOK-1, BE-TOK-2, BE-TOK-3, BE-TOK-4
  Exec/Engram/Index.lean  BE-IDX-1, BE-IDX-2, BE-SCORE-1, BE-SCORE-2, BE-AUX-2HOP, BE-AUX-SYN, BE-AUX-RESCUE, BE-AUX-FREQ, BE-AUX-MCQ
  Exec/Descriptor.lean    LX-PT-DESC-1, LX-RKV-DESC-1
  Exec/Quant.lean         LX-QUANT-1, LX-KV-Q8-35, LX-KV-Q4-36, LX-KV-FMT-37, TOOL-EX-K8V4-QUANT
  Exec/Schedule.lean      LX-SG-3, LX-CFG-LOOP-23, LX-CFG-PROFILE-24, LX-CFG-DEFAULTS-25
  Exec/Ragged.lean        LX-RKV-ARENA-1, LX-RKV-ARENA-2, LX-RKV-SM-1, LX-RKV-APPEND-1, LX-RKV-SEMI-1, LX-RKV-RES-1,
                          LX-RKV-RB-1, LX-RKV-BACK-1, LX-RKV-BRK-1, LX-PH-6, LX-PH-7, LX-PH-12
  Exec/PageTable.lean     LX-PT-APPEND-2, LX-PT-DEMOTE-4, LX-PT-BREAKER-5（numpy 版。基準の写しとしてのみ使う）
  Exec/Select.lean        WF-GREEDY-1, WF-DQ-1, WF-DQ-2, LX-RKV-REBAL-1, LX-ER-FUSE-1, LX-ER-BUDGET-1, LX-ER-REFRESH-1, LX-RT-PREFILL-10
  Exec/Decode.lean        LX-SPEC-ACC-1, LX-SPEC-PLD-1, LX-CG-SPEC-1, LX-CG-RING-1, LX-CG-ARENA-1, LX-RT-DECODE-12,
                          LX-PHRASE-1, LX-PH-15, LIT-2611-1
  Exec/Proxy.lean         LX-HP-DISPATCH-16, LX-HP-BYPASS-17, LX-HP-QKV-18, LX-HP-MLA-19, LX-HP-PATH-20, LX-RT-REROUTE-14（P1–P2）
  Exec/Gguf.lean          LX-GG-HDR-27, LX-GG-WRITE-28, LX-GG-UPDATE-29, LX-GG-SHARD-30, LX-GG-PROFILE-31, LX-GG-TENSORS-34（P2）
  Exec/Misc.lean          LX-KV-MBC-39, LX-EX-CACHE-40, LX-EX-TAIL-41, LX-KVA-PLAN-42, LX-GATE-44（P1–P2）
  Contract/Encoding.lean  16進ビット・u64 の文字列表現・NaN 方針（TOOL-LEAN-JSON, ML-JSON-1, ML-JSON-2, ML-JSON-3, TOOL-LEAN-FLOAT-NATIVE）
  Contract/Schema.lean    ベクトル族ごとの Case 構造（§3.3）
  Contract/Tolerance.lean 許容誤差クラス（LX-NUM-1, §3.4）
  Contract/Adapter.lean   safetensors 契約と alias map（LX-ADP-IO-1）
  Contract/GenVectors.lean（exe）
  Contract/Oracle.lean    （exe。JSON Lines の DRT 用、TOOL-DRT-JSON）
  Audit/ZeroBreaker.lean  LX-PH-16, DS-JENSEN-1, TEST-MATH-6, TEST-V08-16
  Audit/Semigroup.lean    RD-SEMI-1（docstring）, LX-SG-1（docstring "exact"）
  Audit/WaterFilling.lean WF-GREEDY-2, WF-GREEDY-3, WF-SOFT-2, UNT-WF-KKT
  Audit/Sinkhorn.lean     TM-SK-1, LX-T2-1, TM-LYAP-1, UNT-SINKHORN, UNT-BF16-BETA
  Audit/Engram.lean       BE-HASH-4, BE-FPR-1, UNT-ENGRAM-FPR, BE-PACK-1, BE-TOK-1（0x01 衝突）, BE-AUX-MCQ, BE-AUX-SYN, BE-AUX-2HOP
  Audit/Rope.lean         RD-DIR-1, LX-RKV-SEM-1, UNT-ROPE-FP32
  Audit/Ragged.lean       LX-RKV-SM-2, UNT-TORCH-BREAKER, LX-RKV-APPEND-2, LX-RKV-GATE-1, LX-RKV-ATTN-3, LX-RKV-RB-1, LX-CG-BATCH-1
  Audit/Decode.lean       LX-RT-SPEC-13, LX-CG-SPEC-1（FP の主張）, LX-RT-HFCACHE-11, LX-RT-STATS-15, UNT-DRAFT-TREE
  Audit/Budget.lean       LX-ER-REFRESH-1, LX-ER-BUDGET-1, LX-ER-GATE-1（docstring）, LX-KV-FMT-37, UNT-K8V4-RATIO, LX-GG-PLAN-33, LX-PH-14
  Audit/Misc.lean         LX-PT-DESC-1（docstring の atomic 書き込み）, LX-KVA-CTX-43, LX-EX-CACHE-40, LX-GG-DC-32（docstring）, UNT-IE-WIRING
  Audit/Attribution.lean  LX-PH-1, LX-PH-2, LIT-PHOTON-1（主張の記録だけで、定理は置かない）
# M9 以降に追加: Lux/Rust/*（Aeneas が生成。手で編集しない）, Lux/Refine/*（refinement 定理）
```

出力しないもの: LX-PH-8 〜 LX-PH-11（名前だけの一致）、LX-FDN-2、LX-HP-GRAPH-21、LX-KV-PREF-38、LX-PLAN-45、LX-SLEEP-*、LX-SCHEMA-49、LIT-2410-1、LIT-2609-1（§6.1）。

---

## 2. 対応表

列: inventory id | Python 対応 (file:line) | Lean 対象 | 証明義務 / exec-spec | 将来の Rust 比較 | 優先度

### 2.1 PHOTON 論文（Photon.*）

Lux は論文の構成要素を一つも実装していない（paper-photon summary、LX-PH-1）。そのため Python 対応はほとんどが「なし」になる。

| id | Python 対応 | Lean 対象 | 義務 | Rust 比較 | 優先度 |
|---|---|---|---|---|---|
| PH-NOT-1 | なし。類似物は rf/config.py:205-219 の tier_costs | Photon.Paper.Hier `PhotonHier`, `Cle`, `M`, `M_mul`, `M_antitone` | prove | EX（u64 checked_mul、(T, C 列) の格子上） | P1 |
| PH-IDX-1 | tc/ragged_kv.py:1077-1080（`pid = bid // G`） | `chunkIdx`, `chunkIdx_partition`, `chunkIdx_disjoint`, `mem_chunk0`（0-indexed） | prove | EX + PT（b < N の全 b で b/G を照合） | P0 |
| PH-IDX-2 | 親のトークン範囲 tc/ragged_kv.py:702-876 | `tokSpan_succ`, `metaCtx_partition`（Lux では sink だけ平行移動） | prove | EX | P1 |
| PH-ENC-1, PH-CENC-1, PH-STEP-1, PH-DEC-1, PH-FULL-1 | なし | `StreamEnc`, `StreamEnc.run_prefix`（因果性） | interface。run_prefix は prove | — | P2 |
| PH-CHUNK-1, PH-CONV-1 | なし | `concatChunk`, `concatChunk_injective`, `linConverter` | exec-spec。R_l = 2 は推定で、論文に記載なし | — | P2 |
| PH-LDEC-1 | なし | `decodeChunk`, `decodeLevel_chunk`（チャンクの独立性） | prove | — | P2 |
| PH-DEP-1 | なし | `depSet2`, `photon2_noninterference` | prove。各レベルにシフトがあるという解釈が前提（§7 Q1） | — | P2 |
| PH-LOSS-1, PH-LOSS-2, PH-LOSS-3 | なし | `Lphoton`, `Ltoken`, `cosDist`, `Lrec` | exec-spec | — | P2 |
| PH-LOSS-4 | なし | `cosDist_mem`, `cosDist_eq_zero_iff` | prove | — | P2 |
| PH-GEN-1, PH-GEN-2, PH-CONS-1, PH-LEM-A5, PH-THM-A6 | なし | `GenModel`, `hierStep`, `recStep`, `Consistent`, `lemA5`, `thmA6`（PMF の結合と帰納法） | prove（Thm A.6 が論文の中心定理） | — | P2 |
| PH-CX-1, PH-CX-2, PH-KV-1, PH-KV-2, PH-KV-3 | なし。会計の類似物は rf/config.py:205-219 | `pairs`, `kvHier`, `kvRec`, `kvHier_eq`, `prefill_geom`, `two_localReadsChunk` | prove（整数の厳密な個数） | EX | P2（PH-KV-1 は Bridge 経由で P1） |
| PH-KV-4, PH-TPM-1, PH-T1, PH-T2, PH-T3, PH-ALPHA, PH-FIG5, PH-EXP-1, PH-EXP-2 | なし | Photon.Paper.Tables（ℚ 上の `norm_num`） | 算術の検算だけ（数値は経験値） | — | P2 |
| PH-PARAM-1, PH-PARAM-2 | なし | `llamaParams` とパラメータ表の合計 | exec-spec（整数の検算） | — | P2 |
| PH-LOSS-5 | なし | Photon.Paper.Claims `Lrec_zero_not_consistent` | refute（L_rec = 0 でも Def A.4 は成り立たない） | — | P2 |
| PH-RECGEN-DET | なし | `consistency_forces_invariance` | prove（論文の定義から導く帰結） | — | P2 |
| PH-CLAIM-HALF, PH-ABS-1 | なし | ℚ 算術: 常駐率 78%、Table 1 の最大値 475× | refute（論文の自己矛盾） | — | P2 |
| LX-PH-1, LX-PH-2 | README.md:23; docs/architecture_and_internals.md:101 | Lux.Audit.Attribution（記録だけ） | out-of-scope（帰属の誤り） | — | P2 |
| LX-PH-3 | tc/semigroup_compactor.py:30-189; tc/ragged_kv.py:1077-1080 | Spec.Semigroup + Bridge `lux_parent_idx` | prove | FV（fp32）+ EX（index） | P0 |
| LX-PH-4 | rf/config.py:188-194, 205-219 | Spec.Accounting `luxSlots` と `photonStacked3`（互いに素な tier と積み上げ型の違い） | exec-spec（ℚ） | EX（有理数のスロット数） | P1 |
| LX-PH-5 | core/dual_slot.py:42-84; tc/adapter.py:52-75 | Spec.DualSlot `dual_mass` | prove | FV + PT | P0 |
| LX-PH-6, LX-PH-7, LX-PH-12 | tc/ragged_kv.py:387, 1038-1085; rf/hf_proxy.py:572-581; eng/runtime.py:133-154 | Exec.Ragged の追記・降格・チャンク prefill | exec-spec | EX（状態の trace）+ FV（KV） | P0 |
| LX-PH-8, LX-PH-9, LX-PH-10, LX-PH-11 | gg/engine.py:2-3, 169-175; core/inclusion_exclusion.py; docs/architecture_and_internals.md:113 | なし | out-of-scope（名前の一致だけ） | — | P2 |
| LX-PH-13 | tc/adapter.py:1, 78-95, 312 | Spec.Adapter `relaxedLoRA` | interface | FV | P2 |
| LX-PH-14 | README.md:25, 167 | Audit.Budget `luxRatio`（トークン数 ÷ GPU 常駐スロット数） | exec-spec（定義の明示） | EX | P1 |
| LX-PH-15 | tc/cuda_graph_decode.py:314, 395-397 | Exec.Decode `spec_eq_greedy` | prove | EX（トークン） | P0 |
| LX-PH-16 | tc/semigroup_compactor.py:8-11; docs/architecture_and_internals.md:36, 40, 102 | Audit.ZeroBreaker | prove（恒等式として。品質の保証にはならない） | PT | P0 |
| LX-PH-17 | docs/architecture_and_internals.md:76, 112 | Photon.Bridge | interface（共有面を列挙するだけ） | EX | P1 |

### 2.2 `core/`（numpy 参照実装）

実行時に core を直接呼ぶのは次の4つだけである（py-core summary の読解）:
- ByteEngramIndex
- select_dispersed_quota_blocks
- solve_water_filling
- RoPESpec

呼び出し元は tc/ragged_kv.py:2056-2059, 2280, 2334。

| id | Python 対応 | Lean 対象 | 義務 | Rust 比較 | 優先度 |
|---|---|---|---|---|---|
| BE-CONST-1 | core/byte_engram.py:72-75 | Exec.Engram.Hash `P`, `BASE`, `P_prime`（`lucas_lehmer_sufficiency 61` と norm_num で証明済み【probe】ML-MOD-3） | prove | EX | P0 |
| BE-HASH-1 | core/byte_engram.py:78-83 | `polyHashN`, `polyHashZ`, `polyHashN_eq` | exec-spec + prove | AE + EX（fuzz）。Rust は u128 か Mersenne 還元 | P0 |
| BE-HASH-2 | core/byte_engram.py:86-106 | `rolling`, `rolling_get`, `rolling_length` | prove | AE + EX。Rust の減算は (h + P − t) mod P とする（Python の `%` は常に非負） | P0 |
| BE-HASH-3, LIT-2607-1 | core/byte_engram.py:78-106; arXiv 2607.29065 Eq.2, Eq.4-9 | `polyHashZ_append`, `hash_tokens`（`Nat.ofDigits_append` を使う、ML-MOD-2） | prove | PT（ランダムな分割） | P0 |
| BE-FP-1 | core/byte_engram.py:135, 188, 202, 209, 263, 269, 342, 475, 599, 709 | `fp40`, `fp40_lt`, `fp40_fiber`（bv_decide） | prove | AE + EX | P0 |
| BE-PACK-1 | core/byte_engram.py:131-141, 215-229 | `pack`, `unpack_pack` と、Audit の証拠 bid = 2^24 + 5 | prove + refute | EX。Rust は bid ≥ 2^24 を拒否する（D2） | P0 |
| BE-WIN-1 | core/byte_engram.py:109-128, 181-190, 256; rf/config.py:215-216 | Exec.Engram.Winnow `winnowIdx`, `winnow_cover`, `detect`（w + k − 1 = 11 と 19 バイト） | prove | AE + EX | P0 |
| BE-TOK-1 | core/byte_engram.py:22, 198-202, 258-266 | `wordTokens`（lookaround を使わない scanner 形）と Audit の 0x01 衝突証拠 | exec-spec + refute（0x01 はドメイン分離にならない） | EX（Python re と、2 万件のランダム入力で一致済み【probe】） | P0 |
| BE-TOK-2, BE-TOK-3, BE-TOK-4 | core/byte_engram.py:21, 23-26, 45-70, 205-211, 267-270, 591-596 | `codeIdents`, `defSites`, `isEntity` と、`_CODE_STOPWORDS` を byte 単位で定数化したもの | exec-spec | EX | P0 |
| BE-IDX-1 | core/byte_engram.py:147-213 | `Index`, `addBlock`, `addBlock_mono` | exec-spec + prove | EX（posting をソート済み集合として比較） | P0 |
| BE-IDX-2 | core/byte_engram.py:167-179, 215-229 | `seal`, `seal_sorted`, `df_eq`（df_cap = max(2, ceil(0.25N))、N ≥ 16 のときだけ刈る） | prove | EX（Vec<u64>） | P0 |
| BE-SCORE-1 | core/byte_engram.py:231-296 | ℝ 上の `idf`, `score` と、正準的な和の順序（D4） | exec-spec | 当たり集合は EX、スコアは FV（相対 1e-12）、順位は同点を考慮して比較 | P0 |
| BE-SCORE-2 | core/byte_engram.py:145, 282-291 | `idf_ge_one`, `score_pos_iff`。「exact-match」は fp40 が等しいという意味にすぎない | prove | PT | P0 |
| BE-HASH-4 | core/byte_engram.py:4-6, 73 | Audit.Engram `sz_collision`（基数が一様ランダムの場合）と、固定基数では確率として意味を持たないことの明記 | ランダム基数なら prove、固定基数の読みは refute | PT（toPoly の単射性） | P1 |
| BE-FPR-1 | core/byte_engram.py:7-8, 787-796 | `fprBound`（式は EX で一致）。確率の主張はモデル仮定の axiom として明示的に分ける | refute（確率保証としては成り立たない） | EX（f64 で式を再計算） | P1 |
| BE-AUX-2HOP | core/byte_engram.py:541-635; tc/ragged_kv.py:2168-2170, 2232-2234 | `merged_ge`, `hop2_le`, `max_preserved` | prove（docstring の主張は値の意味でだけ成立） | 集合は EX、値は FV、不変量は PT | P1 |
| BE-AUX-SYN | core/byte_engram.py:298-414; tc/ragged_kv.py:2178-2183 | `single_term_zero`, `syn_max` と、「2-hop を追い越さない」への反例 | prove + refute | 集合は EX、値は FV | P1 |
| BE-AUX-RESCUE, BE-AUX-FREQ | core/byte_engram.py:416-539; tc/ragged_kv.py:2184-2189, 2205-2210 | `rescue_le`, `freqScore` | exec-spec | FV + EX（集合） | P1 |
| BE-AUX-MCQ | core/byte_engram.py:637-784; tc/ragged_kv.py:2191-2196 | 反例 "Who met A. Lincoln, B. Franklin and C. Darwin?" | refute | EX（parse 結果） | P1 |
| WF-DEF-1, WF-SOFT-1 | core/water_filling.py:1-65, 129-170; rf/config.py:209-210 | Spec.WaterFilling `TierTable`, `gibbs_min`, `cost_antitone` | prove | FV | P1 |
| WF-SOFT-2 | core/water_filling.py:24-25, 140-170 | Audit 反例（ε = 0.05 で cost 0.0626138 > B = 0.062501） | refute | FV | P1 |
| WF-GREEDY-1 | core/water_filling.py:172-221; tc/ragged_kv.py:2328-2339 | Exec.Select `greedy`（安定ソート。ratio が同点なら連結順） | exec-spec | EX（tier ベクトル） | P1 |
| WF-GREEDY-2, UNT-WF-KKT | core/water_filling.py:3, 20, 85 | Audit `greedy_not_optimal`（scores = [1, 0.5]、B = 17/64 で効用 0.75 < 0.95） | refute | EX + 総当たり oracle | P1 |
| WF-GREEDY-3 | core/water_filling.py:25, 105-115, 198-209 | `greedy_feasible`（Δc が単調という前提つき）と、前提を外したときの反例（cost 0.5 > B 0.2） | prove + refute | PT | P1 |
| WF-DQ-1 | core/water_filling.py:224-318; tc/ragged_kv.py:2280-2286 | Exec.Select `dispersedQuota`, `cores_sep`, `card_le` | exec-spec + prove | EX（Vec<usize>。優先度は IEEE の乗算 1 回で決まる） | P1 |
| WF-DQ-2 | core/water_filling.py:237-249, 307 | `cores_first`。"submodular" と "exact greedy" は名前だけ | prove（限定した形で） | PT | P1 |
| DS-DEF-1, DS-INV-1 | core/dual_slot.py:3-14, 27-85; eng/page_table.py:161-168 | Spec.DualSlot `dualSlot`, `alpha_mem`, `mass`, `p1_simplex`, `p2_eq` | prove | FV（1e-12）+ PT | P0（numpy 版は oracle として使う） |
| DS-HARD-1 | core/dual_slot.py:88-115 | `hardPeak`（first argmax、u8） | exec-spec | EX（NaN の扱いを揃える） | P1 |
| DS-JENSEN-1 | core/dual_slot.py:118-134 | Audit.ZeroBreaker `dual_slot_jensen`（`convexOn_exp.map_sum_le`、ML-JENSEN-1） | prove | PT（ΔLSE ≥ −1e-12） | P0 |
| RD-DEF-1 | core/rope_dc.py:23-76 | Spec.Rope `yarnFreq` | exec-spec | FV（相対 1e-15）。HF との一致は別に検証【未確認】 | P1 |
| RD-ROT-1 | core/rope_dc.py:96-131 | `R`, `R_add`, `R_inner`（`Circle.exp_add` か `Matrix.mul_fin_two` を使う。ML-ROT-1/2、R2_add は probe で証明済み） | prove | FV | P0 |
| RD-REL-1, RD-DC-1 | core/rope_dc.py:134-170, 198-260 | `center_invariant`, `separated_dc`, `psi_uniform` | prove | FV（1e-10 〜 1e-12） | P0 |
| RD-SEMI-1 | core/rope_dc.py:9-11, 173-195 | Spec.Semigroup `Moment`（AddCommMonoid）, `compose_eq`, `compose_assoc`。Audit で docstring を反証（既定の p̄ では差 0.71【probe】） | prove + refute | FV（p_bar = P のとき 1e-12） | P0 |
| RD-DIR-1 | core/rope_dc.py:8, 79-93, 207 | `dirichlet` の恒等式と Audit の符号反例（x = 2π、C = 4 で 1 を返すが真値は −1） | prove + refute | FV（特異点を除く）、特異点では方針を EX で決める | P2（呼び出し元は gg/engine.py:298-299 だけ） |
| CG-HULL-1 | core/convex_guard.py:29-62, 123-134 | Spec.Compress `keff_eq`, `zero_breaker` | prove | PT（excess ≤ 1e-9） | P0 |
| CG-SUP-1 | core/convex_guard.py:3-5 | `breaker_sup`（= Q·dist(k, conv K)） | prove | — | P2 |
| CG-MLA-1, CG-AUDIT-1 | core/convex_guard.py:11-13, 65-120 | `mla_joint`, `auditMargin` | prove / exec-spec | PT / FV | P2 |
| IE-SUB-1, IE-MASS-1, IE-MERGE-1, IE-SINK-1, IE-PIGEON-1 | core/inclusion_exclusion.py:5-9, 39-305 | Spec.Mass `residual_exact`, `global_mass`; Spec.Attention `merge_eq_replicated`, `softmax_shift` | prove | FV（移植する場合だけ） | P2（配線されていない: :3-4） |
| TM-SK-1, TM-DECAY-1, TM-UPD-1, TM-LYAP-1 | core/t2mlr.py:4-132 | Audit.Sinkhorn `opNorm_le_sqrt`, `ds_norm`（`Matrix.l2_opNorm_le_one_of_mem_doublyStochastic`、ML-DS-2）と有限反復の反例; `bf16_rounds_to_one` | prove + refute | PT | P2（実行時は t2mlr_torch を使い、しかも何もしない） |
| LIT-PHOTON-1 | core/convex_guard.py:1; core/rope_dc.py:7 | Audit.Attribution | out-of-scope（節番号が論文と一致しない） | — | P2 |
| LIT-2611-1 | tc/phrase_drafter.py:1 | Exec.Decode `spec_eq_greedy`（共有） | prove | EX | P1 |
| LIT-2410-1, LIT-2609-1 | tc/adapter.py:79; rf/calibration.py:5-7 | なし | out-of-scope（Python で行う校正） | — | P2 |

### 2.3 `torch_core/`（実行経路）

| id | Python 対応 | Lean 対象 | 義務 | Rust 比較 | 優先度 |
|---|---|---|---|---|---|
| LX-ROPE-1 | tc/rope_ops.py:11-39; core/rope_dc.py:24-76; 成果物 safetensors の `layers.*.omega` F32[32] | Exec: ω 表は入力として扱う（ファイルから読み込む）。YaRN は Spec.Rope | exec-spec | EX（ω の f32 ビット。再計算せず読み込む） | P0 |
| LX-ROPE-2 | tc/rope_ops.py:59-92 | Spec `rope`, `rope_add`, `inner_rope`。Exec の角度は fl32(fl32(p)·ω) | prove + exec-spec | FV（cos/sin は Lean では opaque） | P0 |
| LX-ROPE-3, LX-ROPE-5 | tc/rope_ops.py:147-226; tc/ragged_kv.py:1870-1883 | `dc_shift`, `sep_dc_eq` | prove | FV | P0 |
| LX-ROPE-4 | tc/rope_ops.py:42-56 | `psi_uniform_dirichlet` | prove | PT | P2（死んだコード） |
| LX-ADP-1, LX-ADP-IO-1 | tc/adapter.py:78-95, 291-333, 362-379 | Spec.Adapter `RelaxedLoRA.apply`; Contract.Adapter（キー集合と alias map） | interface | FV。loader のキーは EX（文字列一致） | P0 |
| LX-ADP-2 | tc/adapter.py:169-202 | Spec.Compress `salience` | exec-spec | FV | P0 |
| LX-ADP-3 | tc/adapter.py:52-75 | Spec.DualSlot の fp32 版（1e-7 の clamp。ℝ 上では clamp は効かない） | prove | FV（実測で 1.2e-7 以内） | P0 |
| LX-ADP-4 | tc/adapter.py:204-288; tc/rope_ops.py:95-124; tc/ragged_kv.py:538-541, 586 | `effKey_eq`（μ が消える）, `zero_breaker`, `jensen_mass` | prove | FV + PT | P0 |
| LX-ADP-5 | tc/ragged_kv.py:437-458, 518-519, 586, 591-599 | `compress_shift`（連続性を仮定 `hcontig` に置く） | prove | PT。Rust は連続性を検査する（D2） | P0 |
| LX-ADP-6 | tc/adapter.py:136-140, 225-234, 265-270 | `valueSlot`, `value_convex`（r = 0。v0.8 の成果物 2 つは r = 0【読解: header】） | exec-spec + prove | FV | P0 |
| LX-ADP-7 | tc/adapter.py:142-150; rf/trainer.py:387-392 | Spec.Gate `TierBias`（`hneg` は読み込み時の前提条件） | interface | 読み込んだ値は EX。loader で τ ≤ 0 を assert | P0 |
| LX-SG-1 | tc/semigroup_compactor.py:101-189, 233-311 | `compose_eff`（親中心の選び方に依存しない）, `compose_assoc` | prove | FV（fp32。p ≈ 9e5 で 3.2e-4【probe】）+ 質量は EX | P0 |
| LX-SG-2 | tc/semigroup_compactor.py:192-230 | `toArenaSlots` | exec-spec | FV（bf16 で 1 ulp）+ end_pos は EX | P0 |
| LX-SG-3 | tc/semigroup_compactor.py:30-76; tc/ragged_kv.py:2026-2036 | Exec.Schedule `schedA`, `schedB`, `schedC3`（境界 0.55 / 0.90 / 0.5 は f64 の除算で比較） | exec-spec | EX | P0 |
| LX-RKV-ARENA-1 | tc/ragged_kv.py:95-176, 178-201, 217-237, 253-309 | Exec.Ragged `Arena`（inv1: comp_end ≤ active_end ≤ cap、inv2: cap までの残りは MASK）, `slotsOfBlock` | prove | AE + EX | P0 |
| LX-RKV-ARENA-2 | tc/ragged_kv.py:178-215, 702-890, 1058-1111 | `visible`, `mask_inv`（全操作で保存される） | prove | AE + EX（可視スロットの bitmap trace） | P0 |
| LX-RKV-SM-1 | tc/ragged_kv.py:387-700, 970-975, 1038-1111; eng/page_table.py:22-58; rf/hf_proxy.py:580-601 | `BlockSt`, `demoteOld`, `raw_iff_resident`, `compressed_total` | prove | AE + EX（記述子 u64 の trace） | P0 |
| LX-RKV-SM-2, UNT-TORCH-BREAKER | tc/ragged_kv.py:1049, 1075, 1089-1092, 1586-1606; rf/hf_proxy.py:600-601; rf/config.py:211-214 | Audit.Ragged `sticky_on_cuda` | refute | PT（決定 D8 で時計を定義） | P0 |
| LX-RKV-DESC-1 | eng/page_table.py:32-58; tc/ragged_kv.py:667-669, 1071-1073, 1097-1099 | Exec.Descriptor（LX-PT-DESC-1 と共通） | prove | AE + EX | P0 |
| LX-RKV-APPEND-1 | tc/ragged_kv.py:387-436, 437-510, 589-700 | `appendKV`, `appendKV_tokens`, `appendKV_partition` | exec-spec + prove | EX（帳簿）+ FV（記録テンソル） | P0 |
| LX-RKV-APPEND-2 | tc/ragged_kv.py:449-454, 538, 546, 629 | Audit の index 写像の反例（b-major と j-major の取り違え） | refute | PT（B = 2、n_full = 3） | P1（実際は B = 1 だけ。D13） |
| LX-RKV-SEMI-1 | tc/ragged_kv.py:702-876, 1022-1031 | `flush`, `parents_len` | exec-spec | EX（親の範囲と end_pos）+ FV | P0 |
| LX-RKV-SEMI-2 | tc/ragged_kv.py:892-968, 1157-1183, 1230-1302 | Spec.Mass `mass_conservation` | prove | PT（ℝ では厳密、fp32 は許容誤差つき） | P0 |
| LX-RKV-RES-1 | tc/ragged_kv.py:1113-1134 | `resident_eq_unmasked`, `physical_eq` | prove | EX | P0 |
| LX-RKV-ATTN-1 | tc/ragged_kv.py:1609-1646, 1810-1956 | Spec.Attention `refAttention`（CPU の厳密 FP32 経路） | exec-spec | FV（相対 1e-5 程度） | P0 |
| LX-RKV-ATTN-2, UNT-ARENA-GPU | tc/ragged_kv.py:1648-1808 | ℝ 上で、仮定（μ が不変、gate を追記前に適用）のもとで `fast_eq_ref_real` | empirical | ATTN-1 に対して FV | P1（GPU のみ） |
| LX-RKV-ATTN-3 | tc/ragged_kv.py:1195-1198, 1345-1496, 1733-1808, 1870-1883; rf/hf_proxy.py:572-578 | Audit.Ragged `drift_shift`（凸包の外へ出る） | refute | PT（D7） | P0 |
| LX-RKV-MASK-1 | tc/ragged_kv.py:586, 811, 1279, 1707, 1721, 1890; rf/hf_proxy.py:468-483 | `graph_mask_eq`（前提3つのもと） | prove | EX（マスクの真偽値） | P0 |
| LX-RKV-GATE-1 | tc/ragged_kv.py:584-587, 873-876, 1136-1155, 1300-1301, 1460-1461, 1884-1885, 2105-2108 | `gate_nonpos` と、可逆性・一様性への反例（bf16 の再丸め、後から追記したスロットには gate が掛からない） | prove + refute | EX（bf16 ビット）+ PT | P1（D9） |
| LX-RKV-SEM-1 | tc/ragged_kv.py:1498-1584; rf/hf_proxy.py:593 | Audit.Rope の符号反例と修正版 `fixed` | refute | FV（D2: 修正版を仕様にする） | P1 |
| LX-RKV-BRK-1 | tc/ragged_kv.py:1586-1606 | `breakerStep` | exec-spec | AE + EX | P1 |
| LX-RKV-REBAL-1 | tc/ragged_kv.py:2110-2359; core/water_filling.py:224-284 | Exec.Select `rebalance`（スコア行列は入力）, `perLayerK`（Python round は half-even） | exec-spec | EX（記録したスコア行列を与えて、昇格リストを比較） | P1 |
| LX-RKV-RB-1 | tc/ragged_kv.py:977-1036 | `rollback_exact`（全ブロックが raw_resident という仮定のもと）と、一般の場合の反例 | prove + refute | EX（往復）+ PT | P0 |
| LX-RKV-BACK-1 | tc/ragged_kv.py:51-84, 331-332, 459-509, 1058-1069, 2021-2024, 2050 | `Backing`, `none_unpromotable` | exec-spec | EX | P0 |
| LX-QUANT-1 | gi/kv_quant_stream.py:22-185 | Exec.Quant（§2.4 の Q8/Q4 と共通） | exec-spec | EX | P0 |
| LX-RKV-IE-1 | tc/ragged_kv.py:1959-1994 | `mergeIE` | exec-spec | FV | P2（呼び出し元なし） |
| LX-ER-GATE-1 | tc/evidence_refresh.py:379-403 | Spec.Gate `gate_mass`, `gate_le` | prove | FV（1e-12） | P1 |
| LX-ER-BUDGET-1 | tc/evidence_refresh.py:278-304 | `elasticBudget` と反例（s_max = 100 → 256） | exec-spec + refute | EX | P1 |
| LX-ER-REFRESH-1 | tc/evidence_refresh.py:73-102, 105-138, 141-242 | `buildRefresh` と反例（予算 4 → 6 トークン） | refute | EX（トークン列） | P1 |
| LX-ER-TOK-1 | tc/evidence_refresh.py:24-70, 105-138, 245-275 | interface `TokenDecoder`（各トークンの境界表として抽象化） | interface | decode を mock にして EX | P2 |
| LX-ER-MCQ-1 | tc/evidence_refresh.py:307-376 | Spec.Mcq `cyclic_bias_cancel`（加法モデルに限る） | prove | FV + 文字は EX | P2 |
| LX-ER-FUSE-1 | tc/evidence_refresh.py:406-452 | `consensus` | exec-spec | EX（同点は D12 で決める） | P1 |
| LX-CG-DN-1 | tc/cuda_graph_decode.py:31-115 | Spec.DeltaNet `gdrStep`, `fused_eq_ref` | prove | 素朴な漸化式に対して FV | P0 |
| LX-CG-RING-1 | tc/cuda_graph_decode.py:95-115, 171-254, 871-880 | `ring_restore` | prove | 同じ演算を再生すれば EX、そうでなければ FV | P0 |
| LX-CG-SPEC-1 | tc/cuda_graph_decode.py:640-650, 748-931; tc/speculative_decode.py:1-12 | Exec.Decode `spec_eq_greedy`（f は決定的な純関数）。FP でのビット一致の主張は Audit.Decode に分ける | prove + empirical | EX（決定的な CPU 上のトークン） | P0 |
| LX-SPEC-ACC-1 | tc/speculative_decode.py:103-137 | `acceptGreedy`, `accept_len`, `accept_prefix` | prove | AE + EX（argmax は先頭の最大値） | P0 |
| LX-SPEC-PLD-1 | tc/speculative_decode.py:49-100 | `pld`, `pld_sound` | prove | AE + EX | P0 |
| LX-PHRASE-1, UNT-DRAFT-TREE | tc/phrase_drafter.py:1-149; eng/runtime.py:240-282 | `tree_verify_greedy`, `mainBranch` | prove | EX | P2（v0.8 の本番デコードでは使われない） |
| LX-CG-ARENA-1 | tc/cuda_graph_decode.py:368-414, 507-513, 623-705, 933-943 | `slot_bound`（Rust API が満たすべき前提条件） | prove | EX。Rust はスロットが尽きたらエラーを返す | P0 |
| LX-CG-BATCH-1 | tc/cuda_graph_decode.py:180-204, 314-322, 384-410, 672-746 | Audit.Ragged `batch_is_replica` | refute | PT | P1 |
| LX-CG-GATTN-1 | rf/hf_proxy.py:436-488 | `graphAttn`（LX-RKV-MASK-1 の前提のもとで refAttention と一致） | exec-spec | FV | P1 |
| LX-FDN-1 | tc/fast_deltanet.py:21-91, 139-153, 226-239 | `chunk_eq_recurrent`, `pad_invariant` | prove | FV | P1 |
| LX-FDN-2, LX-T2-2 | tc/fast_deltanet.py:107-270; tc/t2mlr_torch.py:24-115 | なし | out-of-scope（振り分けだけのコード、推論時は何もしない） | — | P2 |
| LX-T2-1 | tc/t2mlr_torch.py:10-21, 96-97 | Audit.Sinkhorn の反例 [[1,1],[0,0]] | refute | PT | P2 |
| LX-NUM-1 | tc/ragged_kv.py:459-487, 540, 585, 870-874; tc/semigroup_compactor.py:162, 225-228; tc/rope_ops.py:84-89 | Contract.Tolerance（丸めが起きる箇所の表） | empirical | 段階ごとの許容誤差で FV（§3.4） | P0 |

### 2.4 `engine/`, `gguf/`, `giant/`, `retrofit/`

| id | Python 対応 | Lean 対象 | 義務 | Rust 比較 | 優先度 |
|---|---|---|---|---|---|
| LX-PT-DESC-1 | eng/page_table.py:22-58 | Exec.Descriptor `pack`, `unpack_pack`, `pack_unpack`（bv_decide）。docstring の atomic 書き込みと res_tag は Audit.Misc で扱う | prove + refute（docstring） | AE + EX（0x85020123456789AB） | P0 |
| LX-PT-APPEND-2, LX-PT-DEMOTE-4, LX-PT-BREAKER-5 | eng/page_table.py:95-158, 218-309 | Exec.PageTable `counts`, `tiers_subset`, `circuit_sticky`, `promote_iff` | prove | EX（trace） | P1（Rust の仕様源は torch 版。D15） |
| LX-PT-COMPRESS-3, LX-PT-MASS-6 | eng/page_table.py:160-216, 311-323 | Spec.DualSlot と Spec.Mass `effMass_eq_total` | prove | FV（1e-9） | P1 |
| LX-AR-FULL-7 | eng/attention_ref.py:12-60 | Spec.Attention `fullAttn`, `shift_invariant` | exec-spec | FV（f64 オラクル、1e-12） | P0 |
| LX-AR-RAGGED-8 | eng/attention_ref.py:63-183 | `slot_mass`（exp(l + log m) = m·exp l）, `ragged_eq_full_of_all_raw` | prove | FV | P0 |
| LX-RT-FWD-9 | eng/runtime.py:38-86 | interface（最終行の logits。ℝ 上で等しい） | interface | FV | P2 |
| LX-RT-PREFILL-10 | eng/runtime.py:145-206; scripts/run_qwen35_mainstream_bench_5070ti.py:227-232 | `engramBlocks`（overlap を引数にする。D5） | exec-spec | EX（区間） | P1 |
| LX-RT-HFCACHE-11 | eng/runtime.py:188-199, 258, 286-290; rf/hf_proxy.py:288-301, 507-518 | Audit.Decode `bypass_fixpoint` | refute | —（D14 で比較経路を変える） | P1 |
| LX-RT-DECODE-12 | eng/runtime.py:220-301 | `DecState.step`, `greedy_of_not_loop` | exec-spec | EX（トークンと u64 ハッシュ） | P1 |
| LX-RT-SPEC-13 | eng/runtime.py:240-282; tc/phrase_drafter.py:63-111 | Audit.Decode の EOS 反例 | refute | mock model で EX | P1 |
| LX-RT-REROUTE-14 | eng/runtime.py:21, 129-130, 208-218, 303-328 | `needReroute`（std は母集団の式） | exec-spec | EX（真偽値） | P2 |
| LX-RT-STATS-15 | eng/runtime.py:24-35, 225, 330-345 | Audit.Decode `cb_zero` | refute | — | P2 |
| LX-HP-DISPATCH-16, LX-HP-BYPASS-17 | rf/hf_proxy.py:169-211, 288-301, 490-518 | Exec.Proxy `cursor_cycle`, `bypass`（真理値表） | prove / exec-spec | EX | P1 |
| LX-HP-QKV-18, LX-HP-MLA-19, LX-HP-PATH-20 | rf/hf_proxy.py:303-424, 520-610 | `l2clip_norm_le`, `mlaReorder`, `layerStep` | exec-spec | FV / EX（状態） | P1（モデルに依存） |
| LX-HP-GRAPH-21, LX-HP-ATTACH-22 | rf/hf_proxy.py:426-488, 613-724 | `futureMask` だけ / ラップする層の集合 | out-of-scope / interface | FV / EX | P2 |
| LX-CFG-LOOP-23 | rf/config.py:11-59, 266-310 | Exec.Schedule `order`, `length_order`, Inkling の例を `decide` で検査 | prove | EX | P1 |
| LX-CFG-PROFILE-24, LX-CFG-HFINTRO-26 | rf/config.py:74-180, 223-243, 392-563 | `zones`, `profileOfConfig`（fixture 上で） | exec-spec | EX（JSON） | P1 |
| LX-CFG-DEFAULTS-25 | rf/config.py:183-220 | Exec.Schedule `RetrofitConfig`, `EngineBudget` の既定値 | exec-spec | EX（JSON の定数） | P0（ベクトルの前提になる） |
| LX-GG-HDR-27, LX-GG-WRITE-28, LX-GG-UPDATE-29, LX-GG-SHARD-30, LX-GG-PROFILE-31, LX-GG-TENSORS-34 | gg/codec.py:22-571; gg/engine.py:33-166, 390-424 | Exec.Gguf `parseHeader`, `dataOffset_aligned`, `read_write`, `base_bytes_preserved` | exec-spec + prove | EX（バイト列） | P2 |
| LX-GG-DC-32 | gg/engine.py:169-224; rf/hf_proxy.py:572-578 | Spec.DCTracker `fold_eq_mean`（ℚ 上） | prove | FV（f32、1e-6） | P1 |
| LX-GG-PLAN-33 | gg/engine.py:288-310 | Audit.Budget `ratio_const`（= 131072/8704） | prove（「推定」がモデルに依存しない定数だと示す） | — | P2 |
| LX-KV-Q8-35 | gi/kv_quant_stream.py:83-98 | Exec.Quant `quantI8`, `q8_err`, `no_clamp`（fp16 が正規数のとき） | prove + exec-spec | EX（i8 コードと f16 スケールのビット）。Rust は round_ties_even を使う | P0 |
| LX-KV-Q4-36 | gi/kv_quant_stream.py:101-123 | `pack4`, `unpack_pack4`, `code_range`, `q4_err` | prove | EX（u8 バイト列 + f16） | P0 |
| LX-KV-FMT-37, UNT-K8V4-RATIO, TOOL-EX-K8V4-QUANT | gi/kv_quant_stream.py:22-80, 126-185; tc/ragged_kv.py:51-76, 493-504 | `effG`, `ratio_k8v4`（4g/(1.5g + 4) < 8/3） | prove | EX（サイズ） | P0 |
| LX-KV-PREF-38 | gi/kv_quant_stream.py:188-241 | なし | out-of-scope（CUDA stream。record_stream の欠落はリスクとして記録） | — | P2 |
| LX-KV-MBC-39, UNT-MBC-BUDGET | gi/kv_quant_stream.py:244-314 | Exec.Misc `put_inv` | prove | EX（BLAKE2b-128 の hex と LRU の trace） | P2 |
| LX-EX-CACHE-40, LX-EX-TAIL-41 | gi/expert_cache.py:21-211 | `card_le`, `renorm_sum` と、「最も熱いものを保持する」への反例 | prove + refute | 同点規則を固定して EX、値は FV | P2 |
| LX-KVA-PLAN-42, LX-KVA-CTX-43 | gi/kva_prefill.py:26-153 | `planKVA` と「KV intact」の反例 | exec-spec + refute | EX / empirical | P2 |
| LX-GATE-44 | gi/exstrata_gate.py:21-112 | Exec.Misc `gatePass`, `kl_nonneg` | exec-spec | FV（logits を比較するハーネスとして再利用） | P1 |
| LX-PLAN-45, LX-SLEEP-SURP-46, LX-SLEEP-BUF-47, LX-SLEEP-CYCLE-48, LX-SCHEMA-49 | gi/exstrata_gate.py:115-199; gi/sleep_consolidator.py:60-371; src/photon_r/benchmarks/compare_schema.py:10-181 | なし | out-of-scope（ヒューリスティック、校正、表示用） | — | P2 |

### 2.5 テスト → オラクルの独立性 → ベクトル族

「独立」は実装と別の根拠と比べる oracle、「自己」は実装自身や同じ導出と比べるもの、「恒等式」は構成上必ず成り立つ性質を指す。

| test id | Python | 独立性 | Lean 側 | ベクトル族 |
|---|---|---|---|---|
| TEST-MATH-1 | tests/test_math_invariants.py:43-63 | 性質の検査 | Spec.DualSlot | V-DUAL（fp64、1e-12） |
| TEST-MATH-2 | tests/test_math_invariants.py:66-85 | **循環**（salience = 正解の logits） | Audit.ZeroBreaker に注記 | なし |
| TEST-MATH-3 | tests/test_math_invariants.py:88-113 | 閉じた式の定数 | Spec.Rope | V-ROPE |
| TEST-MATH-4, TEST-MATH-5, TEST-E2E-1 | tests/test_math_invariants.py:116-170; tests/test_torch_e2e_cpu.py:35-93 | **独立**（直接圧縮と合成の比較） | Spec.Semigroup / Rope | V-SEMI（fp64 1e-12 / fp32 1e-4） |
| TEST-SG-1 | tests/test_semigroup_200x.py:13-132 | 質量は独立、DC は自己 | Spec.Semigroup | V-SEMI |
| TEST-MATH-6, TEST-V08-16, TEST-E2E-2 | tests/test_math_invariants.py:173-217; tests/test_v08_upgrades.py:783-852; tests/test_torch_e2e_cpu.py:94-138 | **恒等式**（Jensen）。「mutation check」は実装を変異させていない | Audit.ZeroBreaker | PT のみ |
| TEST-MATH-7, TEST-SG-4, TEST-SG-7, TEST-PF-1, TEST-V07-3 | tests/test_math_invariants.py:220-250; tests/test_semigroup_200x.py:215-270, 411-460; tests/test_phase_f_submodular.py:8-74; tests/test_v07_upgrades.py:163-284 | 一部だけ独立。top-1 は実際には「最初に挿入された要素」 | Exec.Engram.* | V-ENGRAM（EX u64）、V-SPANS |
| TEST-MATH-8 | tests/test_math_invariants.py:253-280 | 実行可能性だけを見る（最適性は見ない） | Exec.Select / Audit.WaterFilling | V-WF（EX）と総当たりの最適値 |
| TEST-MATH-9 | tests/test_math_invariants.py:283-308 | 1e-5 の余裕で誤差が隠れる | Audit.Sinkhorn | なし |
| TEST-MATH-10, TEST-SG-5 | tests/test_math_invariants.py:311-411; tests/test_semigroup_200x.py:273-388 | 独立（未選択トークンの平均） | Spec.Mass | P2 |
| TEST-ENG-1 | tests/test_engine_and_retrofit.py:37-49 | **独立**（定数） | Exec.Descriptor | V-DESC |
| TEST-ENG-2 | tests/test_engine_and_retrofit.py:52-104 | **独立**（fp64 の full attention） | Exec.PageTable / Spec.Attention | V-PT（trace） |
| TEST-ENG-3, TEST-LOOP-1, TEST-V08-12 | tests/test_engine_and_retrofit.py:107-178; tests/test_looped_moe.py:157-226; tests/test_v08_upgrades.py:601-618 | 定数 | Exec.Schedule | V-CFG |
| TEST-SG-2, TEST-E2E-6, TEST-GIANT-5, TEST-V08-15 | tests/test_semigroup_200x.py:135-212; tests/test_torch_e2e_cpu.py:265-322; tests/test_giant_strata.py:228-289; tests/test_v08_upgrades.py:687-780 | 自己（状態）。V08-15 の (4)(5) は CPU の遅い経路だけを通る | Exec.Ragged | V-RKV（イベント trace） |
| TEST-SG-3, TEST-V08-1, TEST-V08-6 | tests/test_semigroup_200x.py:215-270; tests/test_v08_upgrades.py:53-147, 318-393 | 比率はテスト自身の式、出力は上位集合かどうかだけ | Exec.Schedule / Select | V-SCHED、V-DQ（出力を全部書き出す） |
| TEST-SG-6, TEST-GGUF-2 | tests/test_semigroup_200x.py:391-408; tests/test_gguf_engine.py:108-183 | **独立**（一括平均） | Spec.DCTracker | V-DC |
| TEST-SG-8, TEST-V08-2 | tests/test_semigroup_200x.py:463-536; tests/test_v08_upgrades.py:150-192 | tokenizer に依存。アサートが「または」で結果を固定しない | Exec.Select（refresh） | V-REFRESH（境界表つき） |
| TEST-V08-3 | tests/test_v08_upgrades.py:195-220 | 合成した logits | Exec.Decode | V-SPEC |
| TEST-V08-4, TEST-V08-7, TEST-FDN-1 | tests/test_v08_upgrades.py:223-269, 396-458; tests/test_fast_deltanet.py:1-87 | **自己**（同じ導出と比べる） | Spec.DeltaNet。素朴な漸化式の oracle を Lean 側に新設する | V-GDN |
| TEST-V08-8, TEST-V08-10, TEST-V08-11, TEST-V08-13 | tests/test_v08_upgrades.py:461-522, 556-598, 621-637 | 閉じた式 | Spec.Gate / Mcq、Exec.Select | V-GATE, V-MCQ, V-FUSE |
| TEST-V07-1, TEST-V07-4, TEST-LOOP-4, TEST-E2E-3 | tests/test_v07_upgrades.py:33-89, 285-319; tests/test_looped_moe.py:457-635; tests/test_torch_e2e_cpu.py:139-207 | **独立**（HF の参照モデル）。LOOP-4 は importorskip で黙ってスキップされうる | interface | 書き出した小さな重みで logits を FV（P1） |
| TEST-GIANT-3 | tests/test_giant_strata.py:131-189 | cos で見る統計的な検査 | Exec.Quant | V-K8V4（EX ビット） |
| TEST-ENG-4, TEST-E2E-4, TEST-V08-5, TEST-V07-2 | tests/test_engine_and_retrofit.py:181-225; tests/test_torch_e2e_cpu.py:208-232; tests/test_v08_upgrades.py:272-315; tests/test_v07_upgrades.py:90-162 | 校正 | out-of-scope | なし |
| TEST-GIANT-1, TEST-GIANT-2, TEST-GIANT-4, TEST-GGUF-1, TEST-SHARD-1, TEST-LOOP-2, TEST-LOOP-3, TEST-E2E-5, TEST-V08-9, TEST-V08-14, TEST-VIS-1 | tests/test_giant_strata.py:29-130, 190-227; tests/test_gguf_engine.py:41-107; tests/test_sharded_gguf.py:60-164; tests/test_looped_moe.py:227-456; tests/test_torch_e2e_cpu.py:233-264; tests/test_v08_upgrades.py:525-553, 640-684; tests/test_dashboard.py:14-51; tests/test_tbcr_plots.py:16-44 | 個別に異なる | P2 | 必要になったら |

テストのない主張・反証（UNT-*）とその行き先:

| UNT id | 行き先 | 行き先の id |
|---|---|---|
| UNT-WF-KKT | Audit.WaterFilling | WF-GREEDY-2 |
| UNT-SINKHORN | Audit.Sinkhorn | TM-SK-1 |
| UNT-ENGRAM-FPR | Audit.Engram | BE-FPR-1 |
| UNT-ROPE-FP32 | Audit.Rope | 監査 §3.2 の +0.011 |
| UNT-ARENA-GPU | Spec.Attention の empirical | LX-RKV-ATTN-2 |
| UNT-DRAFT-TREE | Exec.Decode | — |
| UNT-IE-WIRING | Audit.Misc | — |
| UNT-K8V4-RATIO | Exec.Quant | — |
| UNT-BF16-BETA | Audit.Sinkhorn | — |
| UNT-ROUNDING-PARITY | Contract.Encoding（D12） | — |
| UNT-TORCH-BREAKER | Audit.Ragged | — |
| UNT-MBC-BUDGET | Exec.Misc | — |

### 2.6 主張と実装の対照（Lux.Audit への入力）

| 箇所 | [doc] の主張 | [code] の実際 | Lean での結論 | id / 証拠 |
|---|---|---|---|---|
| docs/architecture_and_internals.md:36, 40, 102; tc/semigroup_compactor.py:8-11 | Zero-Breaker が品質を保証する | 凸結合の恒等式（Jensen）。品質については何も言えない | 恒等式として証明し、品質への含意は無いと明記する | LX-PH-16、CG-HULL-1。監査 §3.2 |
| tc/semigroup_compactor.py:112 | 厳密な semigroup merge | 有効キーの質量加重平均。親中心は単純平均（:162）で、ℝ 上は中心の選び方に依存しない | 限定した意味で証明 | LX-SG-1【probe】 |
| core/rope_dc.py:182-184 | 直接圧縮と無条件に一致する | 既定の p̄ では差が 0.71 | 反例を与える。p_bar = P なら一致を証明 | RD-SEMI-1【probe】 |
| core/water_filling.py:3, 20, 85 | 厳密な KKT 解 | 比率で並べた貪欲法。反例は [1, 0.5]、B = 17/64 | 反証 | WF-GREEDY-2【probe】、監査 §3.4（3000 例中 10.8% が最適でない） |
| core/water_filling.py:24-25 | total_cost ≤ budget | ε > 0 で λ_max が実行不可能だと予算を超える | 反証 | WF-SOFT-2【probe】 |
| core/t2mlr.py:7-10; tc/t2mlr_torch.py:10-21 | Sinkhorn により ‖M‖₂ ≤ 1 | 有限回の反復なので列和しか 1 にならない（3 反復で 1.221） | 反証。極限で二重確率になる場合だけ証明 | TM-SK-1【probe】、LX-T2-1 |
| core/byte_engram.py:4-8 | Schwartz–Zippel、FPR ≈ 2.9e-4 | 基数は固定。docstring が参照する関数名は存在しない。Q ≫ 32 | ランダム基数なら証明。固定基数では確率として反証 | BE-HASH-4, BE-FPR-1、監査 §2 |
| core/byte_engram.py:145 | exact-match 索引 | 等しいのは fp40 だけ | 「fp40 が等しい」の意味でだけ証明 | BE-SCORE-2 |
| core/byte_engram.py:641-642, 680 | MCQ でない入力では何もしない | 反例の文が MCQ と判定される | 反証 | BE-AUX-MCQ【probe】 |
| core/byte_engram.py:316-320 | 2-hop を追い越さない | 呼び出し側が既存スコアに足す（tc/ragged_kv.py:2183） | 反証 | BE-AUX-SYN |
| tc/adapter.py:52-75 | Min-Entropy 分割 | エントロピーは最小化していない。閉じた式 | 閉じた式の不変量を証明 | LX-ADP-3 |
| core/dual_slot.py:3-14 | FP32 で計算 | fp64 | 注記 | DS-INV-1 |
| core/rope_dc.py:79-93 | Dirichlet 核 | x = 2π·奇数かつ C が偶数のとき符号を誤る | 反証 | RD-DIR-1【probe】 |
| tc/ragged_kv.py:1498-1584 | attention と整合した意味スコア | 回転が R(t − p̄) で、正しくは R(p̄ − t) | 反証し、修正版を置く | LX-RKV-SEM-1【probe】 |
| tc/ragged_kv.py（TTL の docstring） | TTL を過ぎたら降格する | CUDA では _step が 0 のまま | 反証 | LX-RKV-SM-2【読解】 |
| tc/ragged_kv.py:1195-1198 付近 | μ が更新されても Zero-Breaker を保つ | 凸包の外へ出る | 反証 | LX-RKV-ATTN-3【読解】 |
| tc/ragged_kv.py:1136-1155 | gate は可逆で一様に掛かる | bf16 で再丸めされ、後から追記したスロットには掛からない | 反証。gate ≤ 0 は証明 | LX-RKV-GATE-1 |
| tc/ragged_kv.py:449-454 | B ≥ 1 で正しい | B > 1 で葉の index を取り違える | 反証 | LX-RKV-APPEND-2【probe】 |
| tc/speculative_decode.py:116; tc/cuda_graph_decode.py docstring | 100% bit-identical | ℝ 上の抽象モデルでは greedy と等しい。FP では検証用と 1 ステップ用でカーネルが異なる | 抽象モデルで証明。FP は経験的 | LX-CG-SPEC-1 |
| eng/runtime.py:247-282 | lossless な greedy 検証 | 採択トークン中の EOS を検査しない | 反証 | LX-RT-SPEC-13 |
| eng/runtime.py:248-258 | 木全体を 1 回で検証する | 主枝だけを検証する | 注記 | UNT-DRAFT-TREE、監査 §3.4 |
| tc/evidence_refresh.py:141-242 | max_refresh_tokens 以内に収まる | 予算 4 で 6 トークン | 反証 | LX-ER-REFRESH-1【probe】 |
| tc/evidence_refresh.py:278-304 | S_free = S_max − N_cold − W | 下限 256 があるので S_max を超える | 反証 | LX-ER-BUDGET-1 |
| tc/evidence_refresh.py:393 | gate は厳密に ≤ min_gate ≤ 0 | 0 以下になるのは min_gate ≤ 0 のときだけ | 条件つきで証明 | LX-ER-GATE-1 |
| gi/kv_quant_stream.py（module docstring） | k8v4 で約 2.5〜3.0 倍 | 上限は 8/3。g = 32 で 2.4615 | 上限を証明 | LX-KV-FMT-37【probe】 |
| eng/page_table.py（docstring） | 64-bit の atomic 書き込みと res_tag | Python の list への代入で、res_tag は無い | 注記 | LX-PT-DESC-1 |
| gg/engine.py:288-310 | KV 削減の推定 | モデルに依存しない定数 15.0588 | 定数であることを証明 | LX-GG-PLAN-33 |
| eng/runtime.py:24-35 | circuit_breaker_promotions | 常に 0 | 反証 | LX-RT-STATS-15 |
| eng/runtime.py:188-199 | ドリフトを防ぐデコードループ | force_photon = False では bypass の不動点に陥る | 反証 | LX-RT-HFCACHE-11【読解。推論で、実行はしていない】 |
| gi/kva_prefill.py:103-153 | KV intact | 後段の層は近似値になる | 反証（経験的に） | LX-KVA-CTX-43 |
| gg/engine.py:170-175 | Welford、RelRMSE ≤ 3% | 分散を持たない逐次平均。RelRMSE は計算していない | 平均を証明し、RelRMSE は未検証と注記 | LX-GG-DC-32 |
| eng/runtime.py:65; rf/hf_proxy.py:313; tc/adapter.py:177 | bit-identical | テストは 1e-6、1e-5、argmax 一致でしか見ていない | ℝ 上で等しいことだけ証明 | LX-RT-FWD-9, TEST-V07-1, TEST-V07-2, TEST-V07-4 |
| core/t2mlr.py:3-5（以前の版） | BF16 は β ≥ 0.9922 で凍結する | H ≥ 512 で 1.0 に丸まる | 証明 | TM-DECAY-1、監査 §2 |
| README.md:167 | 回答は圧縮 KV が支える | 検索して位置 64 から再 prefill している（scripts/run_v08_quality_and_model2_5070ti.py:203-229） | out-of-scope として記録 | LX-PH-1、監査 §3.1 |
| docs/architecture_and_internals.md:101 | 凍結した後付けと動的復元は PHOTON 由来 | 出典は photon-plugin | 帰属の記録 | LX-PH-2 |
| gi/expert_cache.py | 最も熱い expert を常駐させる | 保証されない | 反証 | LX-EX-CACHE-40 |
| core/inclusion_exclusion.py:3-4 | 鳩の巣の包除原理 | 線形の残差減算で、配線もされていない | 注記 | UNT-IE-WIRING、監査 §3.4 |

---

## 3. 将来の Rust 書き換えとの比較アーキテクチャ

### 3.1 全体の構成

Lean を基準にし、現行 Python と将来の Rust をそれぞれ Lean と照合する三方比較にする。

```
            ┌──────────────────── Lean: lux-formal ────────────────────┐
            │ Lux.Spec（ℝ, 定理） ⇄ ℚ の双子 ⇄ Lux.Exec（UInt64/BitVec/   │
            │   ZMod/Float32 論理モデル）                                 │
            │ gen-vectors ──► vectors/<family>.json（float は16進ビット）│
            │ lux-oracle  ◄── JSON Lines（DRT。プロセス境界で受け渡す）   │
            └───────┬────────────────────────────────┬──────────────────┘
                    │                                │
   (今) Python CPU 照合                       (将来) Rust v1.0
   CUDA_VISIBLE_DEVICES=-1 python -I         ① cargo test がベクトルを読む（EX/FV）
   現行の photon_r に同じ入力を与える        ② proptest/cargo-fuzz → lux-oracle（DRT）
   差分は py_divergence として記録           ③ Charon + Aeneas（WSL2）→ Lux.Rust.* → Lux.Refine.*
                                             ④ #[verify::test] → 生成 Lean の #guard
```

- **基準は Lean。** 現行 Python は CPU で実行し、Lean の exec-spec が今の挙動を写しているかを確かめるために使う。D2 で修正版を仕様にした箇所は、ベクトルに `py_divergence: "<id>"` を付けて差分を許す。
- **GPU の出力は基準にしない。** 理由は 3 つある: AGENTS.md の規則、GPU 演算が非決定的なこと、高速経路が CPU では通らないこと（LX-RKV-ATTN-2）。
- **Python 照合ハーネスの注意。**
  - `-I` は PYTHONPATH を無視するので、ハーネスは src を sys.path に明示的に足す必要がある。
  - CUDA を隠す値は `-1` を使う。AGENTS.md は `""` と書いているが、この機械では空文字だと GPU が見えたままになる（MEMORY.md）。決定 D23 を参照。
  - torch の ragged は CPU では厳密な FP32 経路を通る（LX-RKV-ATTN-1）。k8v4 backing は grad 無効のときだけ書かれるので（LX-RKV-BACK-1、TEST-GIANT-5）、`torch.no_grad()` の中で実行する。

### 3.2 カーネルの種類ごとの方式

| 層 | 対象 | 方式 | ツール根拠 |
|---|---|---|---|
| L1 整数・ビット | Engram の hash / fp40 / pack / winnow / tokens / seal、記述子、int4 のニブル詰め、スケジュール、PLD / acceptGreedy、arena の index、状態遷移 | Aeneas refinement で `@[step] theorem f.spec : f x ⦃ r => r.val = Spec x ⦄` を示す。同時に EX ベクトルと `#[verify::test]` → `#guard` で確認する | TOOL-AENEAS-PIN/SUBSET/SCALAR/WP/COLLECTIONS/VERIFYTEST |
| L2 実数の数学 | Zero-Breaker、semigroup、dual-slot、RoPE の恒等式、質量保存、gate、DeltaNet | ℝ で定理を示し、ℚ の双子でベクトルを作る。Rust の f32/f64 とは FV で比べ、不変量は PT で見る | ML-JENSEN-*, ML-CM-*, ML-ROT-*, ML-DS-* |
| L3 float のビット一致 | k8v4 の量子化・逆量子化、f32→f16 / bf16 変換、固定順の和 | Lean の Float32 論理モデル（RNE）で Rust と同じ演算順のプログラムを書き、`to_bits()` が完全一致するか比べる。小さな集合は `decide`（+kernel）で証明し、大きな集合はコンパイル済み Lean で生成する | TOOL-LEAN-FLOATMODEL, ML-FLOAT-1/3/FMT |
| L4 超越関数を含むもの | softmax、exp / log、cos / sin 表、attention 出力、logits | FV（ULP か相対誤差）。logits は ExStrata gate（LX-GATE-44）で比べる | ML-FLOAT-2（opaque） |
| L5 状態機械 | Ragged の層状態、page table、breaker、rollback、ring | Lean の exec に trace 意味論を与え、JSON のイベント trace で比べる。純粋な遷移関数は AE | TOOL-AENEAS-*, TOOL-DRT-JSON |
| L6 差分ランダムテスト | L1〜L5 全体 | Cedar 型の DRT。Rust の fuzz 入力を JSON Lines にし、`lux-oracle` の標準入力へ流す。Windows では Lean (MinGW) と Rust (MSVC) の ABI が異なるので FFI は使わない | TOOL-DRT-JSON |

Aeneas の対象にする Rust には次の規約を課す（TOOL-AENEAS-SUBSET）:
- float を使わない
- unsafe を使わない
- 単相（monomorphic）にする
- workspace 外の crate を呼ばない
- 外側のループを抜ける break を使わない

float を使うカーネルは L3 か L4 に回す。生成された Lean に `F32` / `F64` や auto-bound implicit が現れないことを CI で検査する（TOOL-AENEAS-FLOAT-GAP）。

### 3.3 ベクトルの形式（Lux.Contract.Encoding / Schema）

- **float** は `"0x3e99999a"` のように16進のビットパターン文字列で書く。f64 は `"0x…"` の16桁。10進の JSON 数値は使わない。
  - Lean の `ToJson Float` は小数 6 桁の toString を経由する。`toJson (0.1+0.2)` は `"0.3"` になり、`1e-20` は `0` になる（【probe】ML-JSON-3、TOOL-LEAN-JSON）。
  - Lean core には Float32 の ToJson が無い（【probe】）。
- **u64** は10進文字列で書く。Lean の `ToJson UInt64` がもともと文字列を出す（【probe】ML-JSON-2）。Rust 側は serde の `DisplayFromStr` などで合わせる。2^53 を超える整数もすべて文字列にする。
- **NaN** はクラス（isNaN）だけを比べ、ビットは比べない。Lean は正準の +qNaN、Rust x86 は −qNaN を出す（【probe】TOOL-LEAN-FLOAT-NATIVE）。
- **メタデータ**: 各ファイルに次を持たせる。
  - `source_manifest_sha256`（§0.2）
  - `lean_commit`
  - `family`
  - `tolerance_class`
  - `rounding`（rne / trunc など）
  - `tie_rule`
  - `py_divergence`（無ければ null）
  - `kernel_checked`（decide で検証したかどうか）

```json
{"family":"V-K8V4","tolerance_class":"T0","rounding":"rne","tie_rule":"n/a",
 "py_divergence":null,"kernel_checked":false,
 "cases":[{"in":{"x_bits":["0x3f800000","0xbf000000"],"group":2},
           "out":{"q":["127","-64"],"scale_f16":"0x2008"}}]}
```

上の値は形式を示すための例で、計算はしていない。

### 3.4 許容誤差のクラス（Lux.Contract.Tolerance、出典 LX-NUM-1 ほか）

| クラス | 用途 | 既定値 | 根拠 |
|---|---|---|---|
| T0 | 整数、ビット、トークン列、真偽値 | 完全一致 | — |
| T1 | numpy の fp64 参照 | 相対 1e-12 | TEST-MATH-1/4/5、DS-DEF-1 |
| T2 | fp32 の算術（attention、圧縮） | 相対 1e-5、合成は 1e-4 | TEST-E2E-1、LX-RKV-ATTN-1 |
| T3 | bf16 での保存 | 相対 2^-8 | LX-NUM-1 |
| T4 | 大きな位置（1M 付近）の RoPE | 絶対 1e-3 | LX-NUM-1、監査 §3.2 |
| T5 | 超越関数（libm の差） | f32 で 4 ulp | 【未確認】仮の値。実測してから決める |
| T6 | logits | ExStrata gate（mean KL ≤ 0.05 など） | LX-GATE-44 |

誤差界を形式的に証明することは v1.0 ではしない（D21）。許容誤差の数値は経験的な方針として扱う。

### 3.5 ツールの主張の確認状況

| 主張 | 状態 | 出典 |
|---|---|---|
| Aeneas main の Lean backend が v4.36.0 と Mathlib fc4f59e に固定されている | 確認（一次資料） | TOOL-AENEAS-PIN: lean-toolchain、lake-manifest、charon-pin |
| Aeneas は f32/f64 に未対応。float が不健全に抽出された報告がある | 確認（issue #828 は open、PR #1073 と #1553 は未マージ） | TOOL-AENEAS-FLOAT-GAP |
| Aeneas に Windows 用バイナリは無い | 確認（リリースの資産一覧） | TOOL-AENEAS-WINDOWS |
| 未対応の構文（入れ子ループからの return・外側への break、unsafe、並行性） | 確認（README の Limitations） | TOOL-AENEAS-SUBSET |
| closures、Vec、dyn の対応範囲 | 一部だけ確認（tests/src にファイルがある程度。完全対応の保証ではない） | TOOL-AENEAS-SUBSET |
| `step` タクティク（旧 progress）と `⦃ ⦄` による WP 記法 | 確認（Primitives.lean と WP.lean、main 時点）。API が最近変わったので今後も変わりうる | TOOL-AENEAS-WP |
| `#[verify::test]` から `#guard` が出力される | 確認（documentation/std-models.md） | TOOL-AENEAS-VERIFYTEST |
| hax v0.5.0 は Lean v4.35.0 に固定されている | 確認（リリース） | TOOL-HAX。不採用 |
| Lean の Float32/Float モデルは RNE で、`decide` でビット単位に評価できる | 確認（ローカル実測、v4.36.0） | TOOL-LEAN-FLOATMODEL, ML-FLOAT-3 |
| sqrt は `decide +kernel` でなければ評価が止まる。toFloat32、exp、round、floor は opaque | 確認（ローカル実測とソース） | TOOL-LEAN-FLOATMODEL, ML-FLOAT-2 |
| 論理モデルとネイティブ実装の一致 | **信頼の仮定**（TestFloat による経験的な検証で、証明ではない） | TOOL-LEAN-FLOAT-NATIVE |
| Rust と Lean で 0.1+0.2、sqrt、fma、キャストの結果が一致する | 確認（ローカル実測、rustc 1.96.0） | TOOL-LEAN-FLOAT-NATIVE |
| Rust の基本演算は RNE で、FMA に縮約しない | 確認（RFC 3514） | TOOL-RUST-FLOAT-RFC3514 |
| serde_json は `float_roundtrip` を有効にしないと f64 が往復で一致しない | 確認（Cargo.toml） | TOOL-LEAN-JSON |
| `half` crate の f16 変換がすべての入力で RNE になる | **未確認** | tooling の open question |
| bv_decide が Windows で動く（cadical.exe が同梱） | 確認（ローカル probe） | ML-BVDECIDE |
| Mathlib の `round` は同点を +∞ 側に丸める。RNE は Mathlib に無い | 確認（probe と grep） | ML-ROUND-2, ML-GAP-RNE |
| (2^61−1) が素数であることを Lucas–Lehmer と norm_num で示せる | 確認（probe でコンパイル） | ML-MOD-3 |
| 二重確率行列の L2 作用素ノルムは 1 以下 | 確認（型検査） | ML-DS-2 |
| FloatSpec、Flean、FloatLib は core の Float と接続していない | 確認（サーベイ）。toolchain も合わない | TOOL-LEAN-FP-LIBS |
| Creusot の float 対応 | 未確認（対照として挙げただけ） | TOOL-CREUSOT |
| Kani は sin/cos/sqrt を過大近似する | 確認（公式文書） | TOOL-KANI |

---

## 4. マイルストーン（依存順）と検証ゲート

共通ゲート（すべての M に適用する）:
- **G1** `lake build` が成功する。
- **G2** sorry が 0 件。全定理の `#print axioms` に `sorryAx` が出ず、ソースの grep でも 0 件。
- **G3** axiom が許可リスト {propext, Classical.choice, Quot.sound} に収まる。native_decide 由来の axiom は `Lux.Contract.GenVectors` にだけ許し、そこで生成したベクトルに「経験的」と印を付ける。
- **G4** ベクトルを現行 Python と CPU で照合する（`CUDA_VISIBLE_DEVICES=-1 python -I`）。差分はすべて `py_divergence` 付きで説明されている。

| M | 内容 | 依存 | 主な id | 個別ゲート |
|---|---|---|---|---|
| M0 | 骨格、CI、ピン、Spec.Basic（LSE、rne、IsProb、argmaxFin） | — | ML-*, ML-ENV | G1〜G3。CI で `#print axioms` を走らせるスクリプトが動く |
| M1 | Contract.Encoding / Schema / Tolerance、Exec.Float（binary16 / bf16 の Format、f32ToF16、roundTiesEvenInt） | M0 | TOOL-LEAN-FLOATMODEL, ML-JSON-*, ML-FLOAT-FMT | `f32ToF16 65520 = 0x7C00` などを `decide +kernel` で検査。Python 側で struct と numpy.float16 を使い、16進の往復が一致すること（G4） |
| M2 | Exec の整数カーネル: Engram 一式、Descriptor、Schedule、LoopedLayerSchedule、PLD / acceptGreedy、groupSpans、dispersedQuota | M1 | BE-*, LX-PT-DESC-1, LX-SG-3, LX-CFG-*, LX-SPEC-*, WF-DQ-1 | polyHash_append、rolling_get、unpack_pack（bv_decide）、winnow_cover、accept_prefix が証明済み。Python との照合は EX で全件一致（G4） |
| M3 | Spec の実数の中核: Rope、Compress（Zero-Breaker）、DualSlot、Semigroup、Attention、Mass、Gate、DeltaNet | M0 | RD-*, CG-HULL-1, LX-ADP-*, DS-*, LX-SG-1/2, LX-AR-*, LX-RKV-ATTN-1, LX-RKV-SEMI-2, LX-CG-DN-1 | ℚ の双子と cast の補題がそろう。numpy に対して T1、torch CPU に対して T2/T4 で照合（G4） |
| M5 | Exec.Quant（k8v4 のビット一致） | M1 | LX-KV-Q8-35/Q4-36/FMT-37, LX-QUANT-1 | 小さな集合は `decide +kernel`、大きな集合はコンパイル済み生成。torch CPU の int8 / u8 コードと fp16 スケールのビットが完全一致する。underflow するグループは D11 の方針で扱う |
| M4 | Exec の状態機械: Ragged（arena、追記、flush、rollback、backing、breaker）、PageTable、スコアを入力とする rebalance | M2, M3, M5 | LX-RKV-*, LX-PT-*, LX-RKV-REBAL-1 | mask_inv、raw_iff_resident、resident_eq_unmasked が証明済み。torch CPU のイベント trace で整数状態が EX 一致（G4） |
| M6 | Audit: 全反証の証拠と、恒等式の証明 | M2〜M5 | §2.6 の全行 | 各反例を `decide` / `norm_num` で検査し、サーベイの probe 出力と数値が一致する（G4） |
| M8 | Exec.Decode（spec_eq_greedy、ring_restore、slot_bound）と `lux-oracle` 実行ファイル | M2, M3, M4 | LX-CG-SPEC-1, LX-CG-RING-1, LX-CG-ARENA-1, LX-SPEC-* | spec_eq_greedy が証明済み。oracle が JSON Lines に応答し、Python CPU の mock model とトークン列が一致する |
| M7 | Photon.Paper 一式（M0 以降なら並行して進められる） | M0 | PH-* | thmA6、chunkIdx_partition、kvHier_eq が証明済み。Tables の算術は `norm_num`。Python は無いので G4 は対象外 |
| M9 | Rust との接続（Rust v1.0 ができてから） | M2〜M8、Rust 実装 | TOOL-AENEAS-*, TOOL-DRT-JSON | Charon と Aeneas を WSL2 / Linux CI で動かして抽出し、Lux.Refine の refinement 定理を示す。`cargo test` が全ベクトルを通る。DRT を毎晩回す。生成 Lean に float が無いことを CI で検査する |

最短経路: M0 → M1 → M2 → M3 → M5 → M4 → M6 → M8 → M9。M7 は独立している。

---

## 5. 所有者が決めること（推奨の既定と理由）

| # | 決定 | 推奨の既定 | 理由 |
|---|---|---|---|
| D1 | 意味論の基準 | Lean の ℝ 仕様を正典とする。数値経路は torch_core の実行経路（fp32 演算、bf16 保存）を基準に FV で比べる。numpy の core は fp64 のオラクルとしてだけ使う | 実行時に core を直接呼ぶのは 4 つだけで、残りは torch_core の別実装が動く（py-core summary） |
| D2 | Python のバグと互換にするか | **修正版を仕様にする**。互換が必要な箇所はベクトルに `py_divergence` を付けて差分を許す。対象: 意味スコアの符号、seal の bid の範囲、refresh の超過、budget の下限、B > 1 の追記、EOS、連続性の検査 | 互換にすると欠陥まで固定してしまう。ベンチマーク数値はもともと対象外（§6.1） |
| D3 | Byte-Engram の基数 | v1.0 は固定のまま。docstring の FPR を「モデル仮定」に格下げする。ランダム基数は v1.x の選択肢に残す | 決定的な索引を保てる。Schwartz–Zippel が証明できるのはランダム基数の場合だけ（BE-HASH-4） |
| D4 | Engram の正準順序 | 和は fp40 の昇順に取る。同点は bid の昇順。Python とは同点を考慮した FV で比べる | Python の和の順は CPython の set 順に依存し、Rust では再現できない（BE-SCORE-1） |
| D5 | Engram のブロック分割 | overlap を引数にし、0 と 4 の両方でベクトルを作る。Rust の既定は 4（計測で使っている経路に合わせる） | runtime は重ねず（eng/runtime.py:179-181）、スクリプトは ±4 重ねる（LX-RT-PREFILL-10） |
| D6 | RoPE の角度の精度 | Rust は角度を f64 で計算し、位置 2^20 まで検証する。Python の fp32 は T4 の許容誤差で比べる | 1M 付近で Zero-Breaker の excess が +0.011 となり、v0.8 自身の閾値を超える（監査 §3.2、UNT-ROPE-FP32） |
| D7 | 圧縮レコードの表現 | μ をレコードごとに凍結する。あるいは有効キー E（= Σ p_i R(p_i)k_i）を直接持たせる。後者なら semigroup は (m, m·E) の加法モノイドになり、合成に回転が要らない | μ のドリフトで凸包の外へ出る（LX-RKV-ATTN-3）。E を持てば大きな角度での丸めも合成から消える。ただし設計変更なので承認が要る |
| D8 | ヒステリシスの時計 | デコードの 1 ステップごとに進む時計を明示的に定義する | CUDA では _step が進まず、昇格が永続してしまう（LX-RKV-SM-2） |
| D9 | 背景 gate | gate を bias と別に保持し、後から追記したスロットも含めて一様に適用する。bf16 での再丸めはしない | 可逆性と一様性の反例がある（LX-RKV-GATE-1） |
| D10 | water-filling | 貪欲法を残し「ヒューリスティック」と明記する。Δc の単調性を設定読み込み時に検査する。ε > 0 で実行不可能な λ_max を返したときはエラーにする | 互換性と実行可能性の保証を両立できる（WF-GREEDY-3, WF-SOFT-2）。厳密な DP は任意 |
| D11 | k8v4 で scale が 0 になるグループ | 仕様は q = 0、scale = 0 とする（CPU での観測と一致）。scale が inf になる入力は拒否する | NaN を int8 にキャストした結果は実装定義である（LX-KV-Q8-35） |
| D12 | 丸めと同点の規則 | 丸めは全面的に RNE（Rust では `round_ties_even`）。argmax は先頭の最大値。ソートは安定にし、第2キーを bid の昇順とする | torch.round、Python の round、Mathlib の round、Rust の round はそれぞれ異なる（UNT-ROUNDING-PARITY） |
| D13 | バッチ | prefill と追記の仕様は B = 1 に限る。バッチデコードは「1 文脈の複製」としてだけ扱う | LX-RKV-APPEND-2、LX-CG-BATCH-1 |
| D14 | デコードループの比較対象 | ベンチマークスクリプトの手動ループ（force_photon = True、bypass = 0、DynamicCache を明示）を使う。runtime.generate は使わない | runtime.generate は bypass の不動点に陥る（LX-RT-HFCACHE-11） |
| D15 | Rust の仕様源 | torch の _LayerRaggedState（C_b = 32、semigroup、rollback、k8v4）。numpy の page_table は全ブロックが raw の場合の一致を見る oracle にだけ使う | 二つは別の実装で、既定値も違う（py-engine-giant の open question） |
| D16 | v1.0 の範囲外とするもの | T2MLR、inclusion_exclusion、convex_guard（numpy）、GGUF codec、expert cache、KVA、sleep、phrase drafter の木 | どれも推論経路で使われていないか、Python 側にとどまる（§2.2〜2.4） |
| D17 | 論文の形式化 | `Photon` ライブラリに分け、Lux と共有するのは Bridge の補題だけにする | Lux は論文の構成要素を一つも実装していない（LX-PH-1） |
| D18 | ベクトルの交換形式 | float は16進ビット、u64 は10進文字列、JSON | §3.3 |
| D19 | Aeneas の採用 | 整数カーネルに限って採用する。WSL2 / Linux の CI で動かし、commit を固定する。Lake への依存追加は M9 まで遅らせる | ピンは今は一致しているが、Aeneas は毎日更新される |
| D20 | float のビット一致の範囲 | 超越関数を含まないカーネル（k8v4、f16 / bf16 変換、固定順の和）に限る。Rust の参照経路では SIMD による並べ替えと rayon を使わない | 超越関数は Lean で opaque、Rust でも値が規定されていない |
| D21 | 誤差界の形式証明 | v1.0 ではしない。FV の許容誤差は経験的な方針として扱う | Float→ℚ の橋渡しと RNE の誤差補題を自作する工数が大きい（ML-FLOAT-GAP） |
| D22 | ソースの固定 | ベクトルを作る前に現行の作業ツリーを commit かタグで固定する（所有者の操作） | 未コミットの変更が 21 ファイルある。行番号と挙動の基準が動く |
| D23 | GPU を隠す値 | `CUDA_VISIBLE_DEVICES=-1` を正とし、AGENTS.md の `""` を直す | この機械では空文字だと GPU が見えたまま（MEMORY.md） |
| D24 | tokenizer | ベクトルにはトークン ID と各トークンの境界表を持たせ、decode は抽象化する | evidence refresh の補助関数が tokenizer.decode に依存している（LX-ER-TOK-1） |

---

## 6. リスクと明示的な除外

### 6.1 除外するもの

- **CUDA と GPU にしかない実装**
  - CUDAGraph の capture / replay
  - SDPA の tiling と backend の選択
  - 512 スロットへのパディング
  - async prefetch の stream
  - arena の高速経路の意味（FV で比べるだけ）

  id: LX-RKV-ATTN-2, LX-HP-GRAPH-21, LX-KV-PREF-38, LX-FDN-2, LX-CG-ARENA-1 の容量の決め方
- **学習と校正**
  - Stage-2 の蒸留
  - WSD
  - sleep consolidator
  - 問い合わせで重み付けした SVD

  id: TEST-ENG-4, LX-SLEEP-*, LIT-2609-1, LIT-2410-1
- **経験的なベンチマーク数値**
  - 589.4×、543.0×、32.1× の外挿
  - 4.91×（2.455 × 2）
  - PHOTON の Table 1〜3 の測定値。算術の整合性だけは見る

  id: LX-PH-14, PH-T1..3, PH-ALPHA, PH-FIG5、監査 §4
- **品質についての主張。** 「Zero-Breaker が読解性能を支える」は形式化できない。監査は反対の結論を出している（§3.2）。
- **HF transformers の内部と、凍結したベース LM の forward。** インタフェースとしてだけ扱う。
- **GGML の量子化形式（Q4_K など）。** codec がデコードを実装していない（LX-GG-HDR-27）。
- **ヒューリスティックな計画器、ダッシュボード、図の型**（LX-PLAN-45, LX-SCHEMA-49, TEST-VIS-1）。
- **PHOTON の模型としての Lux。** そういう対応は存在しない（LX-PH-1）。

### 6.2 リスク

| リスク | 影響 | 緩和策 |
|---|---|---|
| Aeneas が float を黙って不健全に抽出する（#828） | 偽の refinement 証明ができる | 生成 Lean に F32 / F64 / auto-bound が無いことを CI で検査し、float を Aeneas の対象から外す |
| toolchain が漂流する（Aeneas は毎日更新、hax は v4.35、FloatSpec は v4.29 / v4.34-rc2、stdSimplex は非推奨） | ビルドが壊れる | commit を固定し、非推奨 API を避け（IsProb を局所定義）、他の Lean ライブラリに依存しない |
| Lean の ToJson Float が非可逆、Float32 の ToJson が無い | ベクトルが黙って丸められる | 16進ビットに統一する（§3.3） |
| NaN のビットが Lean と Rust で違う | 一致すべきものが不一致と判定される | NaN はクラスで比べる |
| 論理モデルとネイティブの一致は信頼の仮定。native_decide は axiom を足す | 信頼の基盤が広がる | 定理には kernel の decide だけを使う。native で作ったベクトルには「経験的」と印を付ける |
| decide の計算時間（小さなファイルで約 31 秒、大きくしたときは未測定） | CI が遅くなる | kernel で検証する集合を小さく保つ |
| Python の set / dict 順と、安定でない argsort | 同点の順位が反転する | 正準順序を仕様にし（D4, D12）、FV は同点を考慮する |
| CPU と GPU で経路が違う | Python CPU のベクトルが GPU の意味を確かめられない | GPU 経路は ℝ 上の等価性と FV だけで扱う（UNT-ARENA-GPU） |
| 行番号のずれ（未コミットの変更、監査報告が修正前の木を指す） | 参照が古くなる | SHA-256 manifest を取り、D22 で固定する |
| 論文の曖昧さ（各レベルにシフトがあるか、R_l は推定、L_rec の形が合わない） | Photon.Paper の定理の前提が揺れる | 前提を仮定として明示し、導出した項目に印を付ける |
| テスト件数が食い違う（def test_ が約 68 件、監査は 65/65）。importorskip がある | 「全件通過」の意味がはっきりしない | M4 の G4 で実際に走ったテストの一覧を記録する |
| ABI の混在（MinGW と MSVC） | FFI が壊れる | プロセス境界と JSON でやり取りする |
| 範囲の肥大（サーベイの項目は約 360） | 工数が膨らむ | P0 から始め、P2 は Tables / Claims を除いて後回しにする |
| libm の違い（exp、log、cos、sin） | f32 で ulp 単位の差が出る | T5 の値を実測してから決める |
| 整数幅（Aeneas の Usize はプラットフォーム依存。Mersenne の積には u128 が要る） | オーバーフローの証明が通らない | spec を Nat / ZMod で書き、`⦃ ⦄` で fail しないことを示す |
| 剰余の意味（Python の `%` と Rust の `%`。Lean の emod は Python と一致） | ローリングハッシュが食い違う | 非負の減算形を Rust の規約にする（BE-HASH-2） |

---

## 7. 未確認事項（サーベイの open question から抜粋）

1. **論文の因果シフト。** X̂_{g−1} によるシフトが全レベルに掛かるのか、最上位だけなのか。PH-DEP-1 はこの答えに依存し、公式コードが無いので確かめられない。
2. **YaRN の一致。** yarn_frequencies が HF transformers（固定したバージョン）と一致するか。high の上限が M−1 か r−1 か、mscale を省いているかが論点（RD-DEF-1, LX-ROPE-1）。
3. **`half` crate の f16 変換。** 全入力で RNE になるかは、2^32 通りを網羅テストして確かめる必要がある。
4. **tier 1 の使用。** EngineBudget の tier 1 が現行の推論経路で使われているか。demotion が生成トークンごとに起きるのか、チャンク境界でだけ起きるのか（LX-PH-4, LX-PH-7）。
5. **docstring の出典。** core の docstring の節参照（「Section 2.3」「Sections 2.2 & 3.2」）が指す文書はどれか（LIT-PHOTON-1）。
6. **GPU での k8v4 のビット一致。** GPU 上で量子化した k8v4 が CPU とビット一致するか（LX-KV-FMT-37 の open question）。
7. **rollback の到達範囲。** 投機デコードの rollback が COLD のブロックに届くことがあるか。届かないなら、それを前提条件として明記できる（LX-RKV-RB-1）。
8. **テストの実行状況。** importorskip を使うテスト（Inkling2Loop、Qwen4Exp）が、監査の「65/65 通過」で実際に走ったか。

# Lux (PHOTON-R) v1.0 形式検証サマリー

> **論文全文（arXiv 形式 PDF / Zenodo）**  
> 本ドキュメントは GitHub 閲覧用の簡潔な要約です。定義・定理・証明構造・付録一覧を含む全文は Zenodo の公開版 PDF を参照してください。
>
> - **Zenodo Record / DOI**: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25048137.svg)](https://doi.org/10.5281/zenodo.25048137) (`https://doi.org/10.5281/zenodo.25048137`)
> - **日本語版 PDF（29 ページ）**: [`lux_v10_mathematical_foundations_and_formal_verification.pdf`](https://zenodo.org/records/25048137/files/lux_v10_mathematical_foundations_and_formal_verification.pdf)
> - **英語版 PDF（31 ページ）**: [`lux_v10_mathematical_foundations_and_formal_verification_en.pdf`](https://zenodo.org/records/25048137/files/lux_v10_mathematical_foundations_and_formal_verification_en.pdf)

---

## 1. 検証の到達点（G1〜G4）

| 検証基準 | 対象 | 結果 |
| :--- | :--- | :--- |
| **G2（PHOTON 論文形式化）** | `formal/Photon/*`（`arXiv:2512.20687v2`） | **44/44 検証項目登録**・`1,085` 定数・`requireComplete = true`・fingerprint `0xed379221bf68f1ed`・`sorry` 0 件 |
| **G2（Lux v0.8+v0.9 形式化）** | `formal/Lux/*`（`Spec` / `Exec` / `ExecProofs` / `Contract` / `Rust` / `Refine`） | **201/201 検証項目登録**・`10,376` 定数（うち `Lux.Rust` `1,729` 定数）・22 `Exec/Contract` モジュール完全隔離・`requireComplete = true`・fingerprint `0x7fe0af930e606849`・`lake build --wfail` 警告 0 件 |
| **G3（Rust → Lean 抽出）** | `crates/lux-verified-core` → `Lux/Rust/LuxVerifiedCore.lean` | Charon + Aeneas **304/304 透過関数** 0 エラー抽出（12,190 行・追加公理 0）・`check_aeneas_manifest.py` **8/8 SHA-256 一致** |
| **G3（詳細化証明）** | `Lux.Refine.{Bridge,Descriptor,Schedule,QuantPack,Engram,V09}` | 抽出済み Rust 関数が `Photon.Bridge`（Tier 1）および `Lux.Exec.*`（Tier 2）を厳密に詳細化し、パニック・オーバーフローを起こさないことを `True` 証明 |
| **G4（3 者差動照合）** | Lean (`gen-vectors`) ↔ Python v0.9.0 ↔ Rust v1.0 | **全 13 ベクトル族・6,219/6,219 ケース中 0 不一致** |
| **G1（Rust ワークスペース）** | 9 クレート（外部依存 0・CPU 8 クレート `#![forbid(unsafe_code)]` ＋ `lux-cuda`） | `cargo test --workspace` **152/152 PASS**・`cargo clippy --workspace --all-targets -- -D warnings` 警告 0 件 |
| **R8（CUDA 実機パリティ）** | `crates/lux-cuda`（RTX 5070 Ti `sm_120`、`nvcc 13.3` PTX） | `k8v4` `0.00e0` ビット一致 / `GQA-Folded` `8.94e-8` / `PhotonSemigroup` AABB `3.58e-7`・Attn `2.98e-8`・`ExStrata PASS` / `AsyncKVPrefetcher` PASS |

- **使用公理**: `{propext, Classical.choice, Quot.sound}` のみ（`sorry` / `axiom` / `native_decide` / `bv_decide` すべて 0 件）。
- **禁止属性**: `Lux.Spec` / `Lux.Exec` / `Lux.Rust` / `Lux.Refine` における `partial` / `opaque` / `unsafe` / `@[implemented_by]` / `@[extern]` および `Lux.Rust` の `Float`/`F32`/`F64` すべて 0 件。

---

## 2. 3 層検証アーキテクチャ

1. **Tier 1（論文との離散接点・`Lux.Refine.Bridge`）**  
   PHOTON 論文（`arXiv:2512.20687v2`）と Lux が共有する **階層チャンク分割・トークン範囲・KV 個数カウント** の 3 面について、凍結済み `Photon.Bridge` と `lux-verified-core::hier`（Aeneas 抽出）の厳密一致を証明。
2. **Tier 2（離散コアの Rust→Lean 詳細化・`Lux.Refine.*`）**  
   `no_std + alloc`・浮動小数点非使用の `lux-verified-core`（6 モジュール：記述子・層スケジュール・ByteEngram・量子化ビットパック・v0.9 状態機械・階層算術）を Charon + Aeneas で抽出し、純粋 Lean 実行仕様 `Lux.Exec.*` への詳細化とパニック不在を証明。
3. **Tier 3（実数体 $\mathbb{R}$ 上の代数仕様・`Lux.Spec.*`）**  
   2 階層半群 KV 合併・2 次キュムラント（対角ガウス積分のモーメント母関数）・上界ルーティング・直交回転量子化・GQA 畳み込み・v0.8 互換機構の代数的性質を Mathlib 上で証明。

---

## 3. 主な証明済み定理と形式反証

### 主な証明済み定理
- **PHOTON 論文（`Photon.*`）**: 到達可能状態一貫性 `ConsistentFrom` の下での **Theorem A.6（`RecGen = HierGen`）**、2 レベル依存集合非干渉（`PH-DEP-1`）。
- **v0.9 2 階層半群（`Lux.Spec.PhotonSemigroup`, `Lux.Exec.PhotonSemigroup`）**:
  - Chan 並列分散公式による厳密結合律モノイドとストリーム分割不変性（`V09-SG-13`）
  - Dual-Slot 折戻し質量保存 $(C - 1) + 1 = C$（`V09-SG-14`）
  - 対角ガウス MGF に由来する 2 次キュムラント補正 $\mathrm{cum}_2 \ge 0$ とクリップ境界 $\ell_{\text{jensen}} \le \ell_{\text{cumulant}} \le \ell_{\text{jensen}} + c_{\max}$（`V09-SG-15`）
  - 二重計上ゼロ分割（`V09-SG-10`）、厳密因果非干渉および Online Softmax ＝ 一括 Softmax 等価性（`V09-SG-11`, `V09-SG-16`）
- **上界ルーティング・回転量子化・GQA（`UpperBound`, `TurboQuant`, `Gqa`, `Mtp`）**:
  - 厳密 $\mathbb{R}$ AABB / 球 / キャップ上界と親マージ単調性（`V09-UB-11..12`）
  - 直交回転の内積不変性と Lloyd-Max 反対称性（`V09-TQ-8..9`）、明示的 `R`/`S`/コードブック契約（`V09-TQ-10`）
  - GQA-Folded 全単射と `repeat_interleave` SDPA 等価性（`V09-GQA-1..3`）
  - MTP キャッシュ境界 `kv_len ≤ kv_cap` と厳密ロールバック（`V09-MTP-1, 3, 4`）
- **v0.8 互換・周辺機構**: Zero-Breaker 凸包恒等式（`CG-HULL-1`）、Gated DeltaNet WY チャンク等価性（`LX-FDN-1`）、ByteEngram Mersenne-61 素数性＆Winnowing 窓被覆（`BE-*`）、投機デコード `spec_eq_greedy`（`LX-SPEC-ACC-1`）。

### 主な形式反証（実装バグ・主張の過剰を機械検出）
- **論文側（2 件）**: `PH-LOSS-5`（$L_{\text{rec}} = 0 \not\Rightarrow \hat{X} = X$、コサイン距離の尺度不変性）、`PH-CLAIM-HALF`（`RecGen` の常駐パラメータ比率は 77–78% で半減主張と矛盾）。
- **Lux 側（27 件のうち代表例）**: `V09-SG-8` / `V09-UB-8`（端数親存在時の `parent_beam ≤ 1` 重複選択）、`V09-MTP-2`（`k = 0, commit_step0` による容量超過）、`UNT-WF-KKT`（Water-Filling KKT 反証）、`RD-SEMI-1`（無重み中心半群の破綻）、`LX-RKV-ATTN-3`（$\mu$ ドリフト誤差）。

---

## 4. 明示的 Non-Claim（Lean 証明が保証しない範囲）

以下は `Obligations.lean` の `.recorded` 行として明示的に証明対象外（Non-Claim）に切り分けており、実機ベンチマーク（`docs/benchmarks.md`）および差動テストで別途評価します。

- 下流タスクの読解精度（LongBench / RULER 等）および実機スループット（tok/s）
- 浮動小数点丸め誤差・BF16 拡幅マージン・有限マスク値（`-1e9` / `-1e4`）の減衰十分性
- 実モデルの Key 分布に対する対角ガウス / Bessel-$I_0$ 近似・QJL 不偏性・Lloyd-Max 収束精度
- GPU / CUDA カーネル実装のメモリ安全性（CPU 参照実装との差動パリティ検証で担保）

---

## 5. 再現コマンド

```bash
# G2: Lean 4 全検証（Photon 44/44 + Lux 201/201, requireComplete = true）
cd formal && lake build --wfail

# G3: Aeneas 抽出 SHA-256 マニフェスト照合
CUDA_VISIBLE_DEVICES=-1 python -I formal/conformance/check_aeneas_manifest.py

# G4: Lean 契約ベクトル ↔ Python v0.9.0 照合（13 族 6,219 ケース）
CUDA_VISIBLE_DEVICES=-1 python formal/conformance/check_python.py

# G1: 純 Rust ワークスペース全テスト・clippy（Lean ベクトル 6,219 件照合を含む）
CUDA_VISIBLE_DEVICES=-1 cargo test --workspace
CUDA_VISIBLE_DEVICES=-1 cargo clippy --workspace --all-targets -- -D warnings
```

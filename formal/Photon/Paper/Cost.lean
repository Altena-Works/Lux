import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Photon.Paper.Hier

/-!
# PHOTON computation and KV-cache counts (PH-CX-1, PH-CX-2, PH-KV-1, PH-KV-2, PH-KV-3)

PHOTON (arXiv:2512.20687v2) §2.3.2 "Computation", "KV Cache Size", "KV Cache Access" (p.4,
photon.txt:190-258) and §2.3.3 "Inference Cost" with its Takeaway table (p.5,
photon.txt:261-305) state every cost with `O(·)` / `Θ(·)`. The inventory restates them as exact
integer counts. This module fixes that counting model and proves the closed forms over `ℕ`.

**Counting model (inferred exact-count model of the paper's `O(·)` statements).**

* One *read* is one query–key pair of one attention layer. Layers, heads and widths are not
  counted (the paper's `O(·)` omits them as well).
* A causal stream of `m` units: step `g ∈ [m]` attends to its prefix of length exactly `g`
  (itself included). The paper says `Θ(g)`; `= g` is inferred. Total `pairs m = ∑_{g=1}^{m} g`.
* Global encoder `F^(l)` runs causally over the `M_l` level-`l` units (prefill, and HierGen
  decoding over a length-`T` continuation), so level `l` costs `pairs M_l`.
* Local decoder `G^(l)`, step `j ∈ [C_l]` of a chunk: the concatenated sequence
  `[U_{g-1}^(l); X̂_{I_g,<j}]` with mask `M_{R_l,j}^(l-1) ∈ {0,−∞}^{(R_l+j−1)×(R_l+j−1)}`
  (§2.1.2, p.3) has `R_l + j − 1` positions, all read by the query and all held in the local
  KV cache (`localSpan`). `R_l` is a parameter here; nothing assumes `R_l = 2`.
* KV footprint: one global KV entry per level-`l` unit (per layer, layers not counted):
  HierGen keeps all levels (`kvHier = ∑_l M_l`), RecGen only level `L` (`kvRec = M_L`).
* RecGen: one top-level step per meta-context of `B = C_{≤L}` tokens.

Everything is computable (no `noncomputable`, no division in the statements) so a later
Lux / Rust comparison can evaluate the counts.
-/

namespace Photon.Paper.Cost

open Finset Photon.Paper.Hier

/-! ## Counting model -/

/-- Query–key pairs of causal attention over a stream of `m` units: step `g ∈ [m]` reads its
prefix of length `g` (§2.3.2, p.4: "step g attends to a prefix of length Θ(g)"; `Θ(g) = g` is
inferred). Inferred exact-count model of the paper's `∑_{g=1}^{M_l} O(g)`. -/
def pairs (m : ℕ) : ℕ := ∑ g ∈ Icc 1 m, g

/-- Width read at step `j ∈ [C_l]` of a level-`l` local decoder: `R_l + j − 1` positions
(§2.1.2, p.3: mask `M_{R_l,j}^(l-1) ∈ {0,−∞}^{(R_l+j−1)×(R_l+j−1)}`; "position j focuses solely
on the outputs of the R_l converter and the preceding (j−1) positions"). It is also the local
KV cache size at that step. Meaningful for `j ≥ 1`. -/
def localSpan (R j : ℕ) : ℕ := R + j - 1

/-- Local reads of one level-`l` chunk: `∑_{j=1}^{C_l} (R_l + j − 1)` (inferred exact count of
§2.3.2, p.4: "reads KV only within a bounded window of size O(R_l + C_l)"). -/
def localReadsChunk (R C : ℕ) : ℕ := ∑ j ∈ Icc 1 C, localSpan R j

/-- Level-`l` local reads over the whole sequence: `M_l` chunks (`R l` is the converter length
`R_l`; inferred exact count of the paper's `O(T(R_l + C_l)/C_{≤(l−1)})`, p.4). -/
def localReads (H : PhotonHier) (R : ℕ → ℕ) (l : ℕ) : ℕ :=
  H.M l * localReadsChunk (R l) (H.C l)

/-- HierGen global KV footprint `∑_{l=1}^{L} M_l` entries (§2.3.2 "KV Cache Size", p.4;
p.5 table "Size: ∑_l O(T/C_{≤l})"). -/
def kvHier (H : PhotonHier) : ℕ := ∑ l ∈ Icc 1 H.L, H.M l

/-- RecGen global KV footprint `M_L` entries: only `KV^(L)` is kept (§2.3.3, p.5: "reducing
the global KV footprint from ∑_l O(T/C_{≤l}) to O(T/C_{≤L})"). -/
def kvRec (H : PhotonHier) : ℕ := H.M H.L

/-- HierGen global reads `∑_{l=1}^{L} pairs M_l`. The same count is the prefill attention cost
of the hierarchical encoder (PH-CX-1, p.4 "∑_l O(M_l²)") and the HierGen decode-time global
KV reads (PH-KV-2, p.4; p.5 table "Access: ∑_l O((T/C_{≤l})²)"). -/
def readsHier (H : PhotonHier) : ℕ := ∑ l ∈ Icc 1 H.L, pairs (H.M l)

/-- RecGen global reads `pairs M_L` (p.5: "global KV reads collapse to the top-level term
O((T/C_{≤L})²)"). -/
def readsRec (H : PhotonHier) : ℕ := pairs (H.M H.L)

/-- Level-`l` units per meta-context, `∏_{k=l+1}^{L} C_k = C_{≤L} / C_{≤l}` (inferred helper:
the paper's footprint / read ratios are sums of these). -/
def unitsPerMeta (H : PhotonHier) (l : ℕ) : ℕ := ∏ k ∈ Ioc l H.L, H.C k

/-- Bytes of one global KV entry at a level: `2·n_layers·d·bytes` (K and V; inferred: KV heads
= attention heads, width `d` of that level's encoder; inventory PH-KV-1 / PH-KV-4). -/
def kvBytesPerUnit (nLayers d bytesPerElt : ℕ) : ℕ := 2 * nLayers * d * bytesPerElt

/-- HierGen global KV bytes `∑_l M_l · 2·n_l·d_l·bytes` (inventory PH-KV-1). -/
def kvBytesHier (H : PhotonHier) (nLayers d : ℕ → ℕ) (bytesPerElt : ℕ) : ℕ :=
  ∑ l ∈ Icc 1 H.L, H.M l * kvBytesPerUnit (nLayers l) (d l) bytesPerElt

/-- RecGen global KV bytes `M_L · 2·n_L·d_L·bytes`. -/
def kvBytesRec (H : PhotonHier) (nLayers d : ℕ → ℕ) (bytesPerElt : ℕ) : ℕ :=
  H.M H.L * kvBytesPerUnit (nLayers H.L) (d H.L) bytesPerElt

/-! ## Closed forms -/

theorem two_pairs (m : ℕ) : 2 * pairs m = m * (m + 1) := by
  induction m with
  | zero => simp [pairs]
  | succ m ih =>
    simp only [pairs] at ih ⊢
    rw [sum_Icc_succ_top (by omega), mul_add, ih]
    ring

theorem two_localReadsChunk (R C : ℕ) : 2 * localReadsChunk R C = C * (2 * R + C - 1) := by
  induction C with
  | zero => simp [localReadsChunk]
  | succ c ih =>
    simp only [localReadsChunk] at ih ⊢
    rw [sum_Icc_succ_top (by omega), mul_add, ih, localSpan,
      show R + (c + 1) - 1 = R + c by omega, show 2 * R + (c + 1) - 1 = 2 * R + c by omega]
    rcases c with _ | c
    · simp
    · rw [show 2 * R + (c + 1) - 1 = 2 * R + c by omega]
      ring

theorem localSpan_le {R C j : ℕ} (hj : 1 ≤ j) (hjC : j ≤ C) :
    localSpan R j ≤ R + C - 1 ∧ localSpan R j < R + C := by
  simp only [localSpan]
  omega

/-- At most `R_l + C_l` reads per generated token, a bound with no `T` in it. -/
theorem localReadsChunk_le (R C : ℕ) : localReadsChunk R C ≤ C * (R + C) := by
  have h := sum_le_card_nsmul (Icc 1 C) (localSpan R) (R + C) fun j hj => by
    have := mem_Icc.1 hj
    exact (localSpan_le (C := C) this.1 this.2).2.le
  rw [localReadsChunk]
  simpa [Nat.card_Icc] using h

/-- Geometric tail: if `(r+1)·f(a+i+1) ≤ f(a+i)` for `i < n`, then
`r · ∑_{i=0}^{n} f(a+i) ≤ (r+1)·f(a)`. -/
theorem geom_tail (r : ℕ) (f : ℕ → ℕ) (n : ℕ) :
    ∀ a, (∀ i < n, (r + 1) * f (a + i + 1) ≤ f (a + i)) →
      r * ∑ i ∈ range (n + 1), f (a + i) ≤ (r + 1) * f a := by
  induction n with
  | zero =>
    intro a _
    simpa using Nat.mul_le_mul_right (f a) (Nat.le_succ r)
  | succ n ih =>
    intro a h
    have h' : ∀ i < n, (r + 1) * f (a + 1 + i + 1) ≤ f (a + 1 + i) := fun i hi => by
      have := h (i + 1) (by omega)
      rwa [show a + (i + 1) + 1 = a + 1 + i + 1 by omega, show a + (i + 1) = a + 1 + i by omega]
        at this
    have h0 := h 0 (by omega)
    simp only [add_zero] at h0
    have e : ∑ i ∈ range (n + 1), f (a + (i + 1)) = ∑ i ∈ range (n + 1), f (a + 1 + i) :=
      sum_congr rfl fun i _ => by rw [show a + (i + 1) = a + 1 + i by omega]
    rw [sum_range_succ', e, add_zero, mul_add]
    have := ih (a + 1) h'
    linarith

theorem sum_Icc_one_succ (f : ℕ → ℕ) (n : ℕ) :
    ∑ l ∈ Icc 1 (n + 1), f l = ∑ i ∈ range (n + 1), f (1 + i) := by
  rw [← Ico_add_one_right_eq_Icc, sum_Ico_eq_sum_range, Nat.add_sub_cancel]

/-- With every `C_l ≥ 2` on `[L]`: `2·M_l ≤ M_{l-1}` for `l ∈ [L]`. -/
theorem two_M_le (H : PhotonHier) (h2 : ∀ l, 1 ≤ l → l ≤ H.L → 2 ≤ H.C l) {l : ℕ}
    (h1 : 1 ≤ l) (hl : l ≤ H.L) : 2 * H.M l ≤ H.M (l - 1) := by
  rw [H.M_mul h1 hl, mul_comm]
  exact Nat.mul_le_mul_left _ (h2 l h1 hl)

theorem kvHier_le (H : PhotonHier) (h2 : ∀ l, 1 ≤ l → l ≤ H.L → 2 ≤ H.C l) :
    kvHier H ≤ 2 * H.M 1 := by
  rcases Nat.eq_zero_or_pos H.L with h0 | hpos
  · rw [kvHier, h0, Icc_eq_empty (by omega), sum_empty]
    exact Nat.zero_le _
  obtain ⟨n, hn⟩ : ∃ n, H.L = n + 1 := ⟨H.L - 1, by omega⟩
  have h := geom_tail 1 H.M n 1 fun i hi => by
    have := two_M_le H h2 (l := 1 + i + 1) (by omega) (by omega)
    rwa [Nat.add_sub_cancel] at this
  rw [kvHier, hn, sum_Icc_one_succ]
  simpa using h

theorem sum_sq_M_le (H : PhotonHier) (h2 : ∀ l, 1 ≤ l → l ≤ H.L → 2 ≤ H.C l) :
    3 * ∑ l ∈ Icc 1 H.L, H.M l ^ 2 ≤ 4 * H.M 1 ^ 2 := by
  rcases Nat.eq_zero_or_pos H.L with h0 | hpos
  · rw [h0, Icc_eq_empty (by omega), sum_empty]
    exact Nat.zero_le _
  obtain ⟨n, hn⟩ : ∃ n, H.L = n + 1 := ⟨H.L - 1, by omega⟩
  have h := geom_tail 3 (fun l => H.M l ^ 2) n 1 fun i hi => by
    have := two_M_le H h2 (l := 1 + i + 1) (by omega) (by omega)
    rw [Nat.add_sub_cancel] at this
    calc (3 + 1) * H.M (1 + i + 1) ^ 2 = (2 * H.M (1 + i + 1)) ^ 2 := by ring
      _ ≤ H.M (1 + i) ^ 2 := Nat.pow_le_pow_left this 2
  rw [hn, sum_Icc_one_succ (fun l => H.M l ^ 2)]
  simpa using h

/-- `C_{≤L} = C_{≤l} · ∏_{k=l+1}^{L} C_k` for `l ≤ L`. -/
theorem Cle_eq_mul (H : PhotonHier) {l : ℕ} (hl : l ≤ H.L) :
    Cle H.C H.L = Cle H.C l * unitsPerMeta H l := by
  have e : ∀ m, Icc 1 m = Ioc 0 m := fun m => by
    ext
    simp only [mem_Icc, mem_Ioc]
    omega
  simp only [Cle, unitsPerMeta, e]
  exact (prod_Ioc_consecutive _ (Nat.zero_le l) hl).symm

/-- `M_l = G · ∏_{k=l+1}^{L} C_k` for `l ≤ L` (uses `T = G·B`, App. A.1, p.10). -/
theorem M_eq_G_mul (H : PhotonHier) {l : ℕ} (hl : l ≤ H.L) :
    H.M l = H.G * unitsPerMeta H l := by
  rw [PhotonHier.M, H.hT, Cle_eq_mul H hl, mul_left_comm]
  exact Nat.mul_div_cancel_left _ (H.Cle_pos hl)

theorem two_readsHier (H : PhotonHier) :
    2 * readsHier H = ∑ l ∈ Icc 1 H.L, H.M l * (H.M l + 1) := by
  rw [readsHier, mul_sum]
  exact sum_congr rfl fun _ _ => two_pairs _

theorem two_readsRec (H : PhotonHier) : 2 * readsRec H = H.G * (H.G + 1) := by
  rw [readsRec, H.M_top]
  exact two_pairs _

theorem kvHier_eq (H : PhotonHier) :
    kvHier H = kvRec H * ∑ l ∈ Icc 1 H.L, unitsPerMeta H l := by
  rw [kvHier, kvRec, H.M_top, mul_sum]
  exact sum_congr rfl fun l hl => M_eq_G_mul H (mem_Icc.1 hl).2

theorem two_readsHier_eq (H : PhotonHier) :
    2 * readsHier H = H.G ^ 2 * ∑ l ∈ Icc 1 H.L, unitsPerMeta H l ^ 2 +
      H.G * ∑ l ∈ Icc 1 H.L, unitsPerMeta H l := by
  rw [two_readsHier, mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun l hl => ?_
  rw [M_eq_G_mul H (mem_Icc.1 hl).2]
  ring

/-- `(G/(G+1))·S₂ ≤ readsHier / readsRec ≤ S₂` from the exact forms of both counts. -/
theorem ratio_sandwich {G S1 S2 rH rR : ℕ} (h1 : 2 * rH = G ^ 2 * S2 + G * S1)
    (h2 : 2 * rR = G * (G + 1)) (hS : S1 ≤ S2) :
    rH ≤ S2 * rR ∧ G * (S2 * rR) ≤ (G + 1) * rH := by
  constructor
  · have : 2 * rH ≤ 2 * (S2 * rR) := by
      rw [h1, show 2 * (S2 * rR) = S2 * (2 * rR) by ring, h2,
        show S2 * (G * (G + 1)) = G ^ 2 * S2 + G * S2 by ring]
      exact Nat.add_le_add_left (Nat.mul_le_mul_left _ hS) _
    exact Nat.le_of_mul_le_mul_left this (by norm_num)
  · have : 2 * (G * (S2 * rR)) ≤ 2 * ((G + 1) * rH) := by
      rw [show 2 * (G * (S2 * rR)) = G * S2 * (2 * rR) by ring, h2,
        show 2 * ((G + 1) * rH) = (G + 1) * (2 * rH) by ring, h1,
        show (G + 1) * (G ^ 2 * S2 + G * S1) = G * S2 * (G * (G + 1)) + (G + 1) * (G * S1) by
          ring]
      exact Nat.le_add_right _ _
    exact Nat.le_of_mul_le_mul_left this (by norm_num)

theorem two_localReads (H : PhotonHier) (R : ℕ → ℕ) (l : ℕ) :
    2 * localReads H R l = H.M l * H.C l * (2 * R l + H.C l - 1) := by
  rw [localReads, mul_left_comm, two_localReadsChunk, mul_assoc]

/-- Local reads are linear in `T`: `local_l · C_{≤(l−1)} ≤ T·(R_l + C_l)`, the exact form of
the paper's `O(T(R_l + C_l)/C_{≤(l−1)})` (p.4). -/
theorem localReads_mul_Cle_le (H : PhotonHier) (R : ℕ → ℕ) {l : ℕ} (h1 : 1 ≤ l)
    (hl : l ≤ H.L) : localReads H R l * Cle H.C (l - 1) ≤ H.T * (R l + H.C l) := by
  have hT : H.M (l - 1) * Cle H.C (l - 1) = H.T := H.M_mul_Cle (by omega)
  rw [H.M_mul h1 hl] at hT
  rw [← hT, localReads]
  calc H.M l * localReadsChunk (R l) (H.C l) * Cle H.C (l - 1)
      ≤ H.M l * (H.C l * (R l + H.C l)) * Cle H.C (l - 1) :=
        Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (localReadsChunk_le _ _))
    _ = H.M l * H.C l * Cle H.C (l - 1) * (R l + H.C l) := by ring

/-- Global reads dominate once `C_l(2R_l + C_l − 1) ≤ M_l + 1` (inferred exact threshold for
the paper's "for large T, global reads dominate", p.4). -/
theorem localReads_le_pairs (H : PhotonHier) (R : ℕ → ℕ) (l : ℕ)
    (h : H.C l * (2 * R l + H.C l - 1) ≤ H.M l + 1) : localReads H R l ≤ pairs (H.M l) := by
  have h2 : 2 * localReads H R l ≤ 2 * pairs (H.M l) := by
    rw [two_localReads, two_pairs, mul_assoc]
    exact Nat.mul_le_mul_left _ h
  omega

/-- RecGen amortized global reads per token are unbounded in the continuation length: for any
`B` and `K` there is a number `G` of meta-contexts (`T = G·B` tokens) with more than `K·T`
top-level reads. -/
theorem pairs_unbounded (B K : ℕ) : ∃ G, K * (G * B) < pairs G := by
  refine ⟨2 * K * B + 1, ?_⟩
  have h := two_pairs (2 * K * B + 1)
  have e : 2 * (K * ((2 * K * B + 1) * B)) + 2 * (2 * K * B + 1) =
      (2 * K * B + 1) * (2 * K * B + 1 + 1) := by ring
  omega

/-! ## The `C = (4, 4)`, `T = 2048` configuration -/

/-- Two levels with `C = (4, 4)`, `T = 2048` (the paper's context length, §3, p.5), `G = 128`. -/
def H44 : PhotonHier where
  L := 2
  C := fun _ => 4
  hC := fun _ _ _ => by decide
  G := 128
  T := 2048
  hT := by decide

/-- The nested premises of the statements below are satisfiable by a non-degenerate
hierarchy: `H44` has `L = 2` and every `C_l ≥ 2`; with `R_l = 2` (inferred, for this witness
only) level 1 meets the dominance threshold of `kv_access_stmt` (`28 ≤ 513`). -/
theorem H44_premises : H44.L = 2 ∧ (∀ l, 1 ≤ l → l ≤ H44.L → 2 ≤ H44.C l) ∧
    H44.C 1 * (2 * 2 + H44.C 1 - 1) ≤ H44.M 1 + 1 :=
  ⟨rfl, fun _ _ _ => show 2 ≤ 4 by decide, by decide⟩

/-! ## Registered statements -/

/-- PH-CX-1 (§2.3.2 "Computation", p.4, photon.txt:253-258, 190-193): the level-`l` global
encoder processes `M_l` units at prefill cost `∑_l O(M_l²)`, replacing the vanilla `O(T²)` by a
sum over shorter sequences. Inferred exact-count model: level `l` costs `pairs M_l =
M_l(M_l+1)/2` query–key pairs, vanilla `pairs T = T(T+1)/2`; layer counts and widths are not
counted. Geometry (inventory): if every `C_l ≥ 2` then each `M_l ≤ T/2` (`l ≥ 1`) and
`3·∑_{l≥1} M_l² ≤ 4·M_1²`. -/
def prefill_cost_stmt : Prop :=
  ∀ H : PhotonHier,
    (∀ l, 2 * pairs (H.M l) = H.M l * (H.M l + 1)) ∧
    2 * pairs H.T = H.T * (H.T + 1) ∧
    2 * ∑ l ∈ Icc 1 H.L, pairs (H.M l) = ∑ l ∈ Icc 1 H.L, H.M l * (H.M l + 1) ∧
    ((∀ l, 1 ≤ l → l ≤ H.L → 2 ≤ H.C l) →
      (∀ l, 1 ≤ l → l ≤ H.L → 2 * H.M l ≤ H.T) ∧
      3 * ∑ l ∈ Icc 1 H.L, H.M l ^ 2 ≤ 4 * H.M 1 ^ 2)

theorem prefill_cost : prefill_cost_stmt := fun H =>
  ⟨fun _ => two_pairs _, two_pairs _, two_readsHier H, fun h2 =>
    ⟨fun l h1 hl => by
      have h := two_M_le H h2 (l := 1) le_rfl (by omega)
      have hm := H.M_antitone (l := 1) (l' := l) h1 hl
      rw [Nat.sub_self, H.M_zero] at h
      omega,
    sum_sq_M_le H h2⟩⟩

/-- PH-CX-2 (§2.3.2, p.4, photon.txt:194-202; §2.1.2, p.3, photon.txt:113-127): each local
decoder attends only within its chunk with maximum span `R_l + C_l`: exactly `R_l + j − 1` at
step `j`, at most `R_l + C_l − 1 < R_l + C_l`, attained at `j = C_l`. A chunk costs
`∑_j (R_l + j − 1)` with `2·local = C_l(2R_l + C_l − 1) ≤ 2·C_l(R_l + C_l)`, i.e. at most
`R_l + C_l` reads per generated token: `O(1)` with respect to `T` (none of these counts takes
`T`). Only the local part is `O(1)`: RecGen's top-level step `g` reads `g` entries for `B`
tokens (≈ `g/B` per token, inventory); averaged over `T = G·B` tokens this is exactly
`(G+1)/(2B)` per token, unbounded in `T`. Chunk-parallel decoding is a dependency fact
(PH-LDEC-1), not a count, and is not stated here. -/
def local_decode_stmt : Prop :=
  (∀ R C : ℕ,
    (∀ j, 1 ≤ j → j ≤ C → localSpan R j ≤ R + C - 1 ∧ localSpan R j < R + C) ∧
    (1 ≤ C → localSpan R C = R + C - 1) ∧
    2 * localReadsChunk R C = C * (2 * R + C - 1) ∧
    localReadsChunk R C ≤ C * (R + C)) ∧
  (∀ G B : ℕ, 2 * B * pairs G = G * B * (G + 1)) ∧
  (∀ B K : ℕ, ∃ G : ℕ, K * (G * B) < pairs G)

theorem local_decode : local_decode_stmt :=
  ⟨fun _ _ => ⟨fun _ hj hjC => localSpan_le hj hjC, fun _ => rfl, two_localReadsChunk _ _,
      localReadsChunk_le _ _⟩,
    fun G B => by rw [mul_comm 2 B, mul_assoc, two_pairs]; ring,
    pairs_unbounded⟩

/-- The nested premises of `local_decode_stmt` (`1 ≤ j ≤ C`, `1 ≤ C`), which rule (d) of
`Photon.Check` does not see (the statement is a conjunction), are satisfiable: `j = 1`,
`C = 4` (the paper's `C_l`). -/
theorem local_decode_premises : ∃ j C : ℕ, 1 ≤ j ∧ j ≤ C ∧ 1 ≤ C :=
  ⟨1, 4, le_rfl, by decide, by decide⟩

/-- PH-KV-1 (§2.3.2 "KV Cache Size", p.4, photon.txt:204-217): the global encoder stores KV for
`M_l` units at level `l`, total `kvHier = ∑_{l=1}^{L} M_l` entries (`∑_l O(T/C_{≤l})`; bytes:
`kvBytesHier`, `2·n_l·d_l·bytes` per entry). Each local decoder needs only the current chunk's
KV, `R_l + j − 1 < R_l + C_l` entries at step `j` (`O(R_l + C_l)`, independent of `T`).
Geometry (inventory): if every `C_l ≥ 2` then `kvHier ≤ 2·M_1`. For `C = (4,4)`, `T = 2048`:
`512 + 128 = 640` entries. -/
def kv_size_stmt : Prop :=
  (∀ H : PhotonHier, ∀ R : ℕ → ℕ,
    (∀ l, 1 ≤ l → l ≤ H.L → ∀ j, 1 ≤ j → j ≤ H.C l → localSpan (R l) j < R l + H.C l) ∧
    ((∀ l, 1 ≤ l → l ≤ H.L → 2 ≤ H.C l) → kvHier H ≤ 2 * H.M 1)) ∧
  H44.M 1 = 512 ∧ H44.M 2 = 128 ∧ kvHier H44 = 640

theorem kv_size : kv_size_stmt :=
  ⟨fun H _ => ⟨fun _ _ _ _ hj hjC => (localSpan_le hj hjC).2, kvHier_le H⟩,
    by decide, by decide, by decide⟩

/-- PH-KV-2 (§2.3.2 "KV Cache Access", p.4, photon.txt:219-251): the level-`l` global encoder
takes `M_l` causal steps, step `g` reads a prefix of length `Θ(g)` (here `g`, inferred), so
`global_l = pairs M_l` with `2·global_l = M_l(M_l+1)` (`O((T/C_{≤l})²)`), summed over levels.
Local reads: `local_l = M_l·∑_{j=1}^{C_l}(R_l + j − 1)`, i.e. `2·local_l = M_l·C_l·(2R_l + C_l −
1) = M_{l−1}(2R_l + C_l − 1)`; linear in `T`: `local_l·C_{≤(l−1)} ≤ T·(R_l + C_l)`
(`O(T(R_l + C_l)/C_{≤(l−1)})`). Global reads dominate for large `T`: once
`C_l(2R_l + C_l − 1) ≤ M_l + 1` (inferred exact threshold), `local_l ≤ global_l`. -/
def kv_access_stmt : Prop :=
  ∀ H : PhotonHier, ∀ R : ℕ → ℕ,
    (∀ l, 2 * pairs (H.M l) = H.M l * (H.M l + 1)) ∧
    2 * readsHier H = ∑ l ∈ Icc 1 H.L, H.M l * (H.M l + 1) ∧
    (∀ l, 2 * localReads H R l = H.M l * H.C l * (2 * R l + H.C l - 1)) ∧
    (∀ l, 1 ≤ l → l ≤ H.L →
      2 * localReads H R l = H.M (l - 1) * (2 * R l + H.C l - 1) ∧
      localReads H R l * Cle H.C (l - 1) ≤ H.T * (R l + H.C l)) ∧
    (∀ l, H.C l * (2 * R l + H.C l - 1) ≤ H.M l + 1 → localReads H R l ≤ pairs (H.M l))

theorem kv_access : kv_access_stmt := fun H R =>
  ⟨fun _ => two_pairs _, two_readsHier H, two_localReads H R,
    fun _ h1 hl => ⟨by rw [two_localReads, H.M_mul h1 hl], localReads_mul_Cle_le H R h1 hl⟩,
    localReads_le_pairs H R⟩

/-- PH-KV-3 (§2.3.3 "Inference Cost" and Takeaway table, p.5, photon.txt:261-305): HierGen
footprint `∑_l M_l` and reads `∑_l pairs M_l`; RecGen keeps only `KV^(L)`: footprint
`M_L = G` (`O(T/C_{≤L})`), reads `pairs G` (`O((T/C_{≤L})²)`). Exact ratios under the
divisibility `T = G·B` (built into `PhotonHier`), with `P_l = ∏_{k=l+1}^{L} C_k`:
footprint `kvHier = kvRec · ∑_l P_l`; reads `2·readsHier = G²·∑_l P_l² + G·∑_l P_l`, so
`G/(G+1)·∑_l P_l² ≤ readsHier/readsRec ≤ ∑_l P_l²` (asymptotic read ratio `∑_l P_l²`). For
`C = (4,4)`: footprint ratio `5`, read ratio `17`. The top-down local accesses grow linearly in
`T` (as in PH-KV-2). "Prefill unchanged" is not a count and is not restated; the Takeaway's
"halving the GPU-resident model footprint" is PH-CLAIM-HALF. -/
def hier_vs_rec_stmt : Prop :=
  (∀ H : PhotonHier, ∀ R : ℕ → ℕ,
    kvRec H = H.G ∧ 2 * readsRec H = H.G * (H.G + 1) ∧
    kvHier H = kvRec H * ∑ l ∈ Icc 1 H.L, unitsPerMeta H l ∧
    2 * readsHier H = H.G ^ 2 * ∑ l ∈ Icc 1 H.L, unitsPerMeta H l ^ 2 +
      H.G * ∑ l ∈ Icc 1 H.L, unitsPerMeta H l ∧
    readsHier H ≤ (∑ l ∈ Icc 1 H.L, unitsPerMeta H l ^ 2) * readsRec H ∧
    H.G * ((∑ l ∈ Icc 1 H.L, unitsPerMeta H l ^ 2) * readsRec H) ≤ (H.G + 1) * readsHier H ∧
    (∀ l, 1 ≤ l → l ≤ H.L → localReads H R l * Cle H.C (l - 1) ≤ H.T * (R l + H.C l))) ∧
  ∑ l ∈ Icc 1 H44.L, unitsPerMeta H44 l = 5 ∧
  ∑ l ∈ Icc 1 H44.L, unitsPerMeta H44 l ^ 2 = 17 ∧
  kvHier H44 = 5 * kvRec H44

theorem hier_vs_rec : hier_vs_rec_stmt := by
  refine ⟨fun H R => ?_, by decide, by decide, by decide⟩
  have hS : ∑ l ∈ Icc 1 H.L, unitsPerMeta H l ≤ ∑ l ∈ Icc 1 H.L, unitsPerMeta H l ^ 2 :=
    sum_le_sum fun _ _ => Nat.le_self_pow two_ne_zero _
  have hsw := ratio_sandwich (two_readsHier_eq H) (two_readsRec H) hS
  exact ⟨H.M_top, two_readsRec H, kvHier_eq H, two_readsHier_eq H, hsw.1, hsw.2,
    fun _ h1 hl => localReads_mul_Cle_le H R h1 hl⟩

example : kvBytesPerUnit 16 1664 2 = 106496 := by decide

/-! ## Registry -/

open Photon.Registry in
/-- Registry rows of this module. -/
def registry : List Entry :=
  [ { id := "PH-CX-1", decl := ``prefill_cost, stmt? := some ``prefill_cost_stmt,
      status := .proved,
      source := "§2.3.2 Computation, p.4 (photon.txt:253-258, 190-193)",
      note := "Inferred exact-count model of the paper's O(·): one read = one query-key pair, " ++
        "step g of a causal stream reads g entries (Θ(g) = g); layers/heads/widths not counted. " ++
        "The C_l ≥ 2 premise is nested (not checked by (d)); H44_premises shows it holds for " ++
        "C = (4,4), L = 2." },
    { id := "PH-CX-2", decl := ``local_decode, stmt? := some ``local_decode_stmt,
      status := .proved,
      source := "§2.3.2, p.4 (photon.txt:194-202); §2.1.2, p.3 (photon.txt:113-127)",
      note := "Exact step-j span R_l + j - 1 is read off the mask size M_{R_l,j}; the paper's " ++
        "bound R_l + C_l is proved as R_l + C_l - 1 < R_l + C_l. RecGen amortization is stated " ++
        "as the exact average (G+1)/(2B) per token and its unboundedness (inferred encoding of " ++
        "'≈ g/B at step g'). Chunk parallelism is not a count and is left to PH-LDEC-1. " ++
        "Nested premises 1 ≤ j ≤ C, 1 ≤ C are not checked by (d); witness " ++
        "local_decode_premises." },
    { id := "PH-KV-1", decl := ``kv_size, stmt? := some ``kv_size_stmt,
      status := .proved,
      source := "§2.3.2 KV Cache Size, p.4 (photon.txt:204-217)",
      note := "One global KV entry per level-l unit (per layer; layers not counted). Byte " ++
        "counts kvBytesPerUnit / kvBytesHier / kvBytesRec are computable defs (KV heads = heads " ++
        "inferred). Local KV at step j is R_l + j - 1 entries (inferred from the mask size). " ++
        "C_l ≥ 2 premise nested; witness H44_premises." },
    { id := "PH-KV-2", decl := ``kv_access, stmt? := some ``kv_access_stmt,
      status := .proved,
      source := "§2.3.2 KV Cache Access, p.4 (photon.txt:219-251)",
      note := "Inferred exact counts: global_l = M_l(M_l+1)/2, " ++
        "2·local_l = M_l·C_l·(2R_l + C_l - 1). R_l is a free parameter (no R_l = 2 assumed). " ++
        "'Global reads dominate for large T' is encoded as the inferred exact threshold " ++
        "C_l(2R_l + C_l - 1) ≤ M_l + 1 (nested premise; witness H44_premises with R_l = 2)." },
    { id := "PH-KV-3", decl := ``hier_vs_rec, stmt? := some ``hier_vs_rec_stmt,
      status := .proved,
      source := "§2.3.3 Inference Cost and Takeaway table, p.5 (photon.txt:261-305)",
      note := "Footprint ratio kvHier = kvRec · Σ_l Π_{k>l} C_k proved in general (5 for " ++
        "C = (4,4)); read ratio proved as the exact sandwich G/(G+1)·Σ_l P_l² ≤ " ++
        "readsHier/readsRec ≤ Σ_l P_l² (17 for (4,4)). 'Prefill unchanged' is not restated; " ++
        "'halving the footprint' is PH-CLAIM-HALF. Nested range premise 1 ≤ l ≤ L is not " ++
        "checked by (d); witness H44_premises (L = 2)." } ]

end Photon.Paper.Cost

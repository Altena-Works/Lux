import Lux.Exec.Select

/-!
# UpperBound paged KV: routing, dispatch and causal masks (`Lux.Exec.UpperBound`)

Core only (no Mathlib, Aeneas or `Lux.Rust`). The discrete half of
`torch_core/upper_bound_kv.py` (v0.9), per batch row and KV head. Scores are inputs (`Nat → Rat`):
`score_pages_upper_bound` is Tier 3 (V09-UB-11..13). `Lux.Exec.PhotonSemigroup` reuses the parent
groups, the stage-1 expansion and the causal predicates defined here.

- `parentGroups` (V09-UB-5 / V09-SG-5): the `merge_*` partition, `⌈n/G⌉` groups covering `[0, n)`.
- `routeKind`, `route` (V09-UB-6): `select_topk_pages_per_head`. `stage1` expands the selected
  parents into leaves, masks the padded tail (`none`, the `-1e30` fill) and clamps to `n - 1`.
- `route_sound` (V09-UB-7): ids `< n_p` and duplicate-free once `top_parents ≥ 2`.
- `stage1_dup` (V09-UB-8): `top_parents = 1` returns `[4096, 4096]`.
- `dispatch` (V09-UB-9): fixed ids, then sparse (`top_k_pages < n_p`), then dense; error classes.
- `causalMask` (V09-UB-10): token, tile and block-summary visibility; sound under monotone
  positions, which the fixed branch (`v09NonMonotonicPos`) checks. `ubSegs` lists the segments.

`fixes` selects the Python v0.9 behaviour or the proposed fixes of `v09ParentBeamDup`,
`v09TopKInvalid` and `v09NonMonotonicPos` (`Lux.Contract.Divergence`).
-/

namespace Lux.Exec.UpperBound

open Lux.Contract.Divergence (Fixes DivId)
open Lux.Exec.Select (topk descBy descOpt StrictWeak topk_nodup topk_lt topk_length topk_dom
  descBy_sw descOpt_sw)

/-- Error classes: Python's `ValueError`, `IndexError` and `RuntimeError`, and the typed errors of
the proposed fixes. -/
inductive Err
  | valueError | indexError | runtimeError | parentBeam | topKInvalid | nonMonotonic
  deriving DecidableEq, Repr

/-- Decidable equality of outcomes, for kernel-checked vectors. -/
instance instDecEqExcept {α : Type} [DecidableEq α] : DecidableEq (Except Err α) := fun a b =>
  match a, b with
  | .ok x, .ok y => if h : x = y then isTrue (h ▸ rfl) else isFalse fun e => h (by cases e; rfl)
  | .error x, .error y => if h : x = y then isTrue (h ▸ rfl) else isFalse fun e => h (by cases e; rfl)
  | .ok _, .error _ => isFalse fun e => by cases e
  | .error _, .ok _ => isFalse fun e => by cases e

/-! ## Parent groups (V09-UB-5, V09-SG-5) -/

/-- The children `[lo, hi)` of each parent built by `merge_semigroup_digests` /
`merge_photon_summaries_semigroup`: unchanged units when `n < G`, else `n / G` full groups plus
the remainder. -/
def parentGroups (n G : Nat) : List (Nat × Nat) :=
  if n / G = 0 then (List.range n).map fun i => (i, i + 1)
  else (List.range (n / G)).map (fun p => (p * G, (p + 1) * G)) ++
    (if n % G = 0 then [] else [(G * (n / G), n)])

/-- The number of parents. -/
def numParents (n G : Nat) : Nat := (parentGroups n G).length

theorem flatMap_full_groups (q G : Nat) :
    ((List.range q).map (fun p => (p * G, (p + 1) * G))).flatMap
      (fun g => List.range' g.1 (g.2 - g.1)) = List.range (q * G) := by
  induction q with
  | zero => simp
  | succ q ih =>
    rw [List.range_succ, List.map_append, List.flatMap_append, ih, Nat.succ_mul, List.range_add]
    simp [List.range'_eq_map_range, Nat.succ_mul]

theorem flatMap_units (n : Nat) :
    (List.range n).flatMap (fun i => List.range' i 1) = List.range n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [List.range_succ, List.flatMap_append, ih]; simp

/-- The groups partition `[0, n)`: concatenated, they are `[0, n)` in order, so every child lies in
exactly one group. -/
theorem parentGroups_cover (n G : Nat) :
    (parentGroups n G).flatMap (fun g => List.range' g.1 (g.2 - g.1)) = List.range n := by
  unfold parentGroups
  split
  · simp only [List.flatMap_map, Nat.add_sub_cancel_left]; exact flatMap_units n
  · rw [List.flatMap_append, flatMap_full_groups]
    have hdm := Nat.div_add_mod n G
    rw [Nat.mul_comm] at hdm
    split
    · next h => rw [h, Nat.add_zero] at hdm; simp [hdm]
    · have hle : n / G * G ≤ n := Nat.div_mul_le_self n G
      conv => rhs; rw [← Nat.add_sub_cancel' hle]
      rw [List.range_add, ← List.range'_eq_map_range, Nat.mul_comm G]; simp

/-- `⌈n / G⌉` once `G ≤ n`. -/
theorem parentGroups_length (n G : Nat) (hG : 0 < G) (h : G ≤ n) :
    numParents n G = (n + G - 1) / G := by
  have hq : n / G ≠ 0 := by
    have := (Nat.le_div_iff_mul_le hG).mpr (by rw [Nat.one_mul]; exact h); omega
  unfold numParents parentGroups
  rw [ite_eq_right hq]
  have hdm := Nat.div_add_mod n G
  have hr := Nat.mod_lt n hG
  have e : n + G - 1 = (n % G + G - 1) + G * (n / G) := by omega
  rw [e, Nat.add_mul_div_left _ _ hG]
  simp only [List.length_append, List.length_map, List.length_range]
  split
  · next h0 =>
    have h1 : (n % G + G - 1) / G = 0 := Nat.div_eq_of_lt (by omega)
    rw [h1]; simp
  · next h0 =>
    have : (n % G + G - 1) / G = 1 := by
      apply Nat.le_antisymm
      · exact Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul hG).mpr (by omega))
      · exact (Nat.le_div_iff_mul_le hG).mpr (by omega)
    rw [this]; simp; omega

/-- In the cache, parents exist iff `n_p ≥ 4G` (`upper_bound_kv.py:285`), so `merge` never takes
the `n < G` branch. -/
theorem parents_full (n G : Nat) (hG : 0 < G) (h : 4 * G ≤ n) : 0 < n / G :=
  (Nat.le_div_iff_mul_le hG).mpr (by omega)

/-! ## Stage-1 expansion (V09-UB-7 / V09-SG-7) -/

/-- `cand_leaves = top_pids · G + offs` (L452-453), flattened in parent-major order. -/
def cands (G : Nat) (pids : List Nat) : List Nat := pids.flatMap fun p => (List.range G).map (p * G + ·)

/-- The stage-1 leaf selection for one head: candidates `≥ n` are masked (`none`, the `-1e30`
fill, below every real score) and clamped to `n - 1`; `topk` takes `min(k, |cand|)` of them
(L454-466). `ls` scores the leaves. -/
def stage1 (n G k : Nat) (pids : List Nat) (ls : Nat → Rat) : List Nat :=
  let c := cands G pids
  (topk (descOpt fun j => if c.getD j 0 < n then some (ls (c.getD j 0)) else none) c.length
    (min k c.length)).map fun j => min (c.getD j 0) (n - 1)

theorem stage1_lt (n G k : Nat) (pids : List Nat) (ls : Nat → Rat) (hn : 0 < n) :
    ∀ x ∈ stage1 n G k pids ls, x < n := by
  intro x hx
  obtain ⟨j, -, rfl⟩ := List.mem_map.mp hx
  omega

theorem map_getD_range (c : List Nat) : (List.range c.length).map (fun j => c.getD j 0) = c := by
  apply List.ext_getElem (by simp)
  intro i h1 h2
  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h2]

/-- If at least `k` indices carry a score, `topk` selects only scored indices. -/
theorem topk_some (sc : Nat → Option Rat) (L k : Nat)
    (hv : min k L ≤ ((List.range L).filter fun j => (sc j).isSome).length) :
    ∀ i ∈ topk (descOpt sc) L k, (sc i).isSome := by
  intro i hi
  apply Classical.byContradiction
  intro hni
  have hsub : ∀ j ∈ (List.range L).filter (fun j => (sc j).isSome), j ∈ topk (descOpt sc) L k := by
    intro j hj
    have hj' := List.mem_filter.mp hj
    apply Classical.byContradiction
    intro hjn
    have := topk_dom (descOpt sc) (descOpt_sw sc) L k i j hi (List.mem_range.mp hj'.1) hjn
    revert this hni
    unfold descOpt
    cases h1 : sc j <;> cases h2 : sc i <;> simp_all
  have hnd : (i :: (List.range L).filter (fun j => (sc j).isSome)).Nodup := by
    refine List.nodup_cons.mpr ⟨fun h => hni (List.mem_filter.mp h).2, ?_⟩
    exact List.nodup_range.sublist List.filter_sublist
  have hle := hnd.length_le_of_subset (by
    intro j hj
    rcases List.mem_cons.mp hj with h | h
    · exact h ▸ hi
    · exact hsub j h)
  rw [List.length_cons, topk_length _ (descOpt_sw sc)] at hle
  omega

theorem cands_nodup (G : Nat) (pids : List Nat) (h : pids.Nodup) : (cands G pids).Nodup := by
  unfold cands List.Nodup
  rw [List.pairwise_flatMap]
  refine ⟨fun p _ => ?_, ?_⟩
  · rw [List.pairwise_map]; exact List.nodup_range.imp fun hne => by omega
  · refine h.imp_of_mem fun {a b} _ _ hab => ?_
    intro x hx y hy hxy
    obtain ⟨o, ho, rfl⟩ := List.mem_map.mp hx
    obtain ⟨o', ho', rfl⟩ := List.mem_map.mp hy
    have ho := List.mem_range.mp ho
    have ho' := List.mem_range.mp ho'
    rcases Nat.lt_or_gt_of_ne hab with hl | hl
    · have := Nat.mul_le_mul_right G (Nat.succ_le_of_lt hl)
      rw [Nat.succ_mul] at this; omega
    · have := Nat.mul_le_mul_right G (Nat.succ_le_of_lt hl)
      rw [Nat.succ_mul] at this; omega

/-- The number of valid candidates. -/
def nValid (n G : Nat) (pids : List Nat) : Nat := ((cands G pids).filter fun c => decide (c < n)).length

/-- V09-UB-7 / V09-SG-7 core: with distinct parents and at least `k` valid candidates, the
selection is duplicate-free and every id is a real leaf. -/
theorem stage1_nodup (n G k : Nat) (pids : List Nat) (ls : Nat → Rat) (hp : pids.Nodup)
    (hv : k ≤ nValid n G pids) :
    (stage1 n G k pids ls).Nodup ∧ ∀ x ∈ stage1 n G k pids ls, x ∈ cands G pids ∧ x < n := by
  unfold stage1
  generalize hc : cands G pids = c at hv
  have hcn : c.Nodup := hc ▸ cands_nodup G pids hp
  let sc := fun j => if c.getD j 0 < n then some (ls (c.getD j 0)) else none
  have hcount : ((List.range c.length).filter fun j => (sc j).isSome).length = nValid n G pids := by
    have e : (List.range c.length).filter (fun j => (sc j).isSome) =
        (List.range c.length).filter ((fun x => decide (x < n)) ∘ fun j => c.getD j 0) :=
      List.filter_congr (by intro j _; simp only [sc, Function.comp]; split <;> simp_all)
    unfold nValid
    rw [hc, e, ← List.length_map (f := fun j => c.getD j 0), ← List.filter_map, map_getD_range]
  have hsome := topk_some sc c.length (min k c.length) (by rw [hcount]; omega)
  have hval : ∀ j ∈ topk (descOpt sc) c.length (min k c.length), j < c.length ∧ c.getD j 0 < n := by
    intro j hj
    refine ⟨topk_lt _ (descOpt_sw sc) _ _ _ hj, ?_⟩
    have := hsome j hj; simp only [sc] at this; split at this <;> simp_all
  constructor
  · unfold List.Nodup; rw [List.pairwise_map]
    refine (topk_nodup _ (descOpt_sw sc) _ _).imp_of_mem fun {a b} ha hb hab => ?_
    have ha' := hval a ha; have hb' := hval b hb
    rw [Nat.min_eq_left (by omega), Nat.min_eq_left (by omega)]
    exact fun e => hab ((hcn.getD_inj ha'.1 hb'.1).mp e)
  · intro x hx
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hx
    have hj' := hval j hj
    rw [Nat.min_eq_left (by omega)]
    refine ⟨?_, hj'.2⟩
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj'.1]
    exact List.getElem_mem hj'.1

/-! ## Routing (V09-UB-6) and its soundness (V09-UB-7) -/

/-- `n_par_sel = min(#parents, max(beam, ⌈2·k_eff / G⌉))`, written `(2k + G - 1) // G`. -/
def nParSel (G beam nPar k : Nat) : Nat := min nPar (max beam ((2 * k + G - 1) / G))

/-- `select_topk_pages_per_head` (L428-469) for one head, `ps` / `ls` the parent and page scores.
`k_eff >= n_p` returns every page; stage 1 runs iff `n_p > 4096`, parents exist (`n_p ≥ 4G`) and
`#parents > top_parents`; otherwise a flat top-k. A negative `k_eff` makes `torch.topk` raise
`RuntimeError` on either path. Fixed: `top_parents < 2` (`v09ParentBeamDup`) and
`top_k_pages ≤ 0` (`v09TopKInvalid`) are typed errors. -/
def route (fixes : Fixes) (G topParents np : Nat) (topK : Int) (ps ls : Nat → Rat) :
    Except Err (List Nat) :=
  if fixes .v09ParentBeamDup = true ∧ topParents < 2 then .error .parentBeam
  else if fixes .v09TopKInvalid = true ∧ topK ≤ 0 then .error .topKInvalid
  else
    let kEff : Int := min topK np
    if (np : Int) ≤ kEff then .ok (List.range np)
    else if kEff < 0 then .error .runtimeError
    else if 4096 < np ∧ 4 * G ≤ np ∧ topParents < numParents np G then
      .ok (stage1 np G kEff.toNat
        (topk (descBy ps) (numParents np G) (nParSel G topParents (numParents np G) kEff.toNat)) ls)
    else .ok (topk (descBy ls) np kEff.toNat)

/-- Valid leaves contributed by parent `p`. -/
def vcount (n G p : Nat) : Nat := (((List.range G).map (p * G + ·)).filter fun c => decide (c < n)).length

theorem nValid_eq_sum (n G : Nat) (pids : List Nat) :
    nValid n G pids = (pids.map (vcount n G)).sum := by
  unfold nValid cands vcount; rw [List.filter_flatMap, List.length_flatMap]

theorem vcount_full (n G p : Nat) (h : (p + 1) * G ≤ n) : vcount n G p = G := by
  unfold vcount
  rw [List.filter_eq_self.mpr]
  · simp
  · intro c hc
    obtain ⟨o, ho, rfl⟩ := List.mem_map.mp hc
    have := List.mem_range.mp ho; rw [Nat.succ_mul] at h; simp; omega

theorem vcount_pos (n G p : Nat) (hG : 0 < G) (h : p * G < n) : 1 ≤ vcount n G p := by
  unfold vcount
  exact List.length_pos_of_mem (List.mem_filter.mpr
    ⟨List.mem_map.mpr ⟨0, List.mem_range.mpr hG, rfl⟩, by simpa using h⟩)

theorem sum_ge_mul (l : List Nat) (f : Nat → Nat) (a : Nat) (h : ∀ p ∈ l, a ≤ f p) :
    l.length * a ≤ (l.map f).sum := by
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.length_cons, List.map_cons, List.sum_cons, Nat.succ_mul]
    have := ih fun p hp => h p (List.mem_cons_of_mem _ hp)
    have := h x (List.mem_cons_self ..)
    omega

/-- At most one element (`q`) falls short of `G`, and it still counts at least one. -/
theorem sum_ge_one_short (l : List Nat) (f : Nat → Nat) (q G : Nat) (hl : l.Nodup) (hG1 : 1 ≤ G)
    (hne : l ≠ []) (h1 : ∀ p ∈ l, 1 ≤ f p) (hG : ∀ p ∈ l, p ≠ q → G ≤ f p) :
    (l.length - 1) * G + 1 ≤ (l.map f).sum := by
  have hlen : 1 ≤ l.length := List.length_pos_iff.mpr hne
  have e : (l.length - 1) * G + G = l.length * G := by
    rw [← Nat.succ_mul, Nat.succ_eq_add_one, Nat.sub_add_cancel hlen]
  by_cases hq : q ∈ l
  · rw [((List.perm_cons_erase hq).map f).sum_nat, List.map_cons, List.sum_cons]
    have := sum_ge_mul (l.erase q) f G fun p hp => by
      have := (hl.mem_erase_iff).mp hp; exact hG p this.2 this.1
    rw [List.length_erase_of_mem hq] at this
    have := h1 q hq
    omega
  · have := sum_ge_mul l f G fun p hp => hG p hp fun e => hq (e ▸ hp)
    omega

/-- A duplicate-free list of `N` values below `N` contains every value below `N`. -/
theorem all_mem (l : List Nat) (N : Nat) (hl : l.Nodup) (hlt : ∀ p ∈ l, p < N)
    (hlen : l.length = N) (a : Nat) (ha : a < N) : a ∈ l := by
  apply Classical.byContradiction
  intro hna
  have := hl.length_le_of_subset (l₂ := (List.range N).erase a) fun p hp =>
    (List.mem_erase_of_ne fun (e : p = a) => hna (e ▸ hp)).mpr (List.mem_range.mpr (hlt p hp))
  rw [List.length_erase_of_mem (List.mem_range.mpr ha), List.length_range] at this
  omega

theorem lt_numParents (n G p : Nat) (hG : 0 < G) (hGn : G ≤ n) (hp : p < numParents n G) :
    p * G < n := by
  rw [parentGroups_length n G hG hGn] at hp
  apply Classical.byContradiction; intro hc
  have h2 : (n + G - 1) / G < p + 1 := (Nat.div_lt_iff_lt_mul hG).mpr (by rw [Nat.succ_mul]; omega)
  omega

/-- The valid-candidate bound behind V09-UB-7 / V09-SG-7: with `beam ≥ 2`, the selected parents
hold at least `k` real leaves (`k < n`). -/
theorem valid_ge (n G k beam : Nat) (pids : List Nat) (hG : 0 < G) (hGn : G ≤ n) (hk : k < n)
    (hbeam : 2 ≤ beam) (hp : pids.Nodup) (hlt : ∀ p ∈ pids, p < numParents n G)
    (hlen : pids.length = nParSel G beam (numParents n G) k) : k ≤ nValid n G pids := by
  have hlt' : ∀ p ∈ pids, p * G < n := fun p hp => lt_numParents n G p hG hGn (hlt p hp)
  by_cases hall : pids.length = numParents n G
  · -- every parent is selected: all `n` leaves are candidates
    have hsub : ∀ x ∈ List.range n, x ∈ (cands G pids).filter fun c => decide (c < n) := by
      intro x hx
      have hx := List.mem_range.mp hx
      have hxp : x / G < numParents n G := by
        rw [parentGroups_length n G hG hGn]
        apply (Nat.le_div_iff_mul_le hG).mpr
        have := Nat.div_mul_le_self x G
        have := (Nat.div_add_mod' x G)
        have := Nat.mod_lt x hG
        rw [Nat.succ_mul]; omega
      refine List.mem_filter.mpr ⟨List.mem_flatMap.mpr ⟨x / G,
        all_mem pids _ hp hlt hall _ hxp, List.mem_map.mpr ⟨x % G, List.mem_range.mpr
          (Nat.mod_lt x hG), ?_⟩⟩, by simpa using hx⟩
      exact Nat.div_add_mod' x G
    have := List.nodup_range.length_le_of_subset hsub
    unfold nValid; rw [List.length_range] at this; omega
  · -- fewer parents: `m ≥ 2` and `m·G ≥ 2k`
    have hm : pids.length = max beam ((2 * k + G - 1) / G) := by
      unfold nParSel at hlen; omega
    rw [nValid_eq_sum]
    have hs := sum_ge_one_short pids (vcount n G) (n / G) G hp hG
      (List.ne_nil_of_length_pos (by omega))
      (fun p hp' => vcount_pos n G p hG (hlt' p hp'))
      (fun p hp' hne => Nat.le_of_eq <| Eq.symm <| vcount_full n G p (by
        have h1 := (Nat.le_div_iff_mul_le hG).mpr (Nat.le_of_lt (hlt' p hp'))
        have h2 : p + 1 ≤ n / G := by omega
        exact Nat.le_trans (Nat.mul_le_mul_right G h2) (Nat.div_mul_le_self n G)))
    have hq := Nat.div_add_mod' (2 * k + G - 1) G
    have hr := Nat.mod_lt (2 * k + G - 1) hG
    have hmq := Nat.mul_le_mul_right G (show (2 * k + G - 1) / G ≤ pids.length by omega)
    have e : (pids.length - 1) * G + G = pids.length * G := by
      rw [← Nat.succ_mul, Nat.succ_eq_add_one, Nat.sub_add_cancel (by omega)]
    have hm2 := Nat.mul_le_mul_right G (show 1 ≤ pids.length - 1 by omega)
    rw [Nat.one_mul] at hm2
    omega

/-- V09-UB-7: once `top_parents ≥ 2`, every routed id is a page `< n_p` and no page repeats. -/
theorem route_sound (fixes : Fixes) (G tp np : Nat) (topK : Int) (ps ls : Nat → Rat)
    (ids : List Nat) (hG : 0 < G) (htp : 2 ≤ tp) (h : route fixes G tp np topK ps ls = .ok ids) :
    (∀ x ∈ ids, x < np) ∧ ids.Nodup := by
  unfold route at h; dsimp only at h
  split at h; · cases h
  split at h; · cases h
  split at h
  · cases h; exact ⟨fun x hx => List.mem_range.mp hx, List.nodup_range⟩
  split at h; · cases h
  split at h
  · next hk1 hk2 hst =>
    cases h
    have hk : (min topK (np : Int)).toNat < np := by omega
    have hpar := topk_length (descBy ps) (descBy_sw ps) (numParents np G)
      (nParSel G tp (numParents np G) (min topK (np : Int)).toNat)
    refine ⟨stage1_lt _ _ _ _ _ (by omega), (stage1_nodup _ _ _ _ _
      (topk_nodup _ (descBy_sw ps) _ _) (valid_ge np G _ tp _ hG (by omega) hk htp
        (topk_nodup _ (descBy_sw ps) _ _) (fun p hp => topk_lt _ (descBy_sw ps) _ _ _ hp)
        (by rw [hpar]; unfold nParSel; omega))).1⟩
  · cases h
    exact ⟨fun x hx => topk_lt _ (descBy_sw ls) _ _ _ hx, topk_nodup _ (descBy_sw ls) _ _⟩

/-! ## `top_parents = 1` duplicates a page (V09-UB-8) -/

/-- The R0-A CPU counterexample: `page_size = 1`, 4097 pages, `G = 16`, `top_parents = 1`, page 4096
(the remainder parent 256) dominates, `top_k_pages = 2`. -/
theorem route_dup :
    route Lux.Contract.Divergence.python 16 1 4097 2 (fun p => if p = 256 then 1 else 0)
      (fun i => if i = 4096 then 1 else 0) = .ok [4096, 4096] := by decide +kernel

/-- The fixed branch rejects the same call. -/
theorem route_dup_fixed :
    route Lux.Contract.Divergence.fixed 16 1 4097 2 (fun p => if p = 256 then 1 else 0)
      (fun i => if i = 4096 then 1 else 0) = .error .parentBeam := by decide +kernel

/-! ## Paged dispatch (V09-UB-9) -/

/-- The paged part of `attention_forward`: the gathered pages, or the dense tiled scan. -/
inductive Pages
  | sparse (ids : List Nat)
  | dense
  deriving DecidableEq, Repr

/-- The pages attended raw, with multiplicity. -/
def Pages.list (np : Nat) : Pages → List Nat
  | .sparse ids => ids
  | .dense => List.range np

/-- Whether page `p` is attended. -/
def Pages.selected (p : Nat) : Pages → Bool
  | .sparse ids => decide (p ∈ ids)
  | .dense => true

/-- Page selection (L586-591): `fixed_page_ids` first, then routing when `top_k_pages < n_p`
(with the default `top_parents = 32`), else dense (`none`). -/
def selIds (fixes : Fixes) (G np : Nat) (topK : Option Int) (fixedIds : Option (List Nat))
    (ps ls : Nat → Rat) : Except Err (Option (List Nat)) :=
  match fixedIds with
  | some ids => .ok (some ids)
  | none => match topK with
    | some k => if k < np then (route fixes G 32 np k ps ls).map some else .ok none
    | none => .ok none

/-- `attention_forward` (L471-678) up to the attended pages, for one head; `none` when
`q_len = 0` (an empty output). `h_q % h_kv ≠ 0` raises `ValueError` (L496-497). A sparse gather
with `rel_bias_fn` and `bsz ≠ 1` raises `ValueError` (L545-546); an empty selection raises
`IndexError` in `_accum` (the max over an empty segment). Sink and tail are always raw. -/
def dispatch (fixes : Fixes) (G np hq hkv qLen bsz : Nat) (relBias : Bool) (topK : Option Int)
    (fixedIds : Option (List Nat)) (ps ls : Nat → Rat) : Except Err (Option Pages) :=
  if qLen = 0 then .ok none
  else if hq % hkv ≠ 0 then .error .valueError
  else if np = 0 then .ok (some .dense)
  else match selIds fixes G np topK fixedIds ps ls with
    | .error e => .error e
    | .ok none => .ok (some .dense)
    | .ok (some ids) =>
      if relBias = true ∧ bsz ≠ 1 then .error .valueError
      else if ids = [] then .error .indexError
      else .ok (some (.sparse ids))

theorem selIds_nodup (fixes : Fixes) (G np : Nat) (topK : Option Int) (fixedIds : Option (List Nat))
    (ps ls : Nat → Rat) (ids : List Nat) (hG : 0 < G)
    (hfix : ∀ f, fixedIds = some f → f.Nodup) (h : selIds fixes G np topK fixedIds ps ls = .ok (some ids)) :
    ids.Nodup := by
  unfold selIds at h
  split at h
  · cases h; exact hfix _ rfl
  · split at h
    · next k =>
      split at h
      · revert h
        cases hr : route fixes G 32 np k ps ls with
        | error e => intro h; cases h
        | ok l =>
          intro h
          simp only [Except.map, Except.ok.injEq, Option.some.injEq] at h
          subst h
          exact (route_sound fixes G 32 np k ps ls l hG (by decide) hr).2
      · cases h
    · cases h

/-- V09-UB-9: page `p < n_p` is attended once if selected and never otherwise (dense: once),
given `fixed_page_ids` without duplicates (they are not validated, L586-587). -/
theorem dispatch_multiplicity (fixes : Fixes) (G np hq hkv qLen bsz : Nat) (relBias : Bool)
    (topK : Option Int) (fixedIds : Option (List Nat)) (ps ls : Nat → Rat) (br : Pages)
    (hG : 0 < G) (hfix : ∀ f, fixedIds = some f → f.Nodup)
    (h : dispatch fixes G np hq hkv qLen bsz relBias topK fixedIds ps ls = .ok (some br))
    (p : Nat) (hp : p < np) : (br.list np).count p = if br.selected p then 1 else 0 := by
  unfold dispatch at h
  split at h; · cases h
  split at h; · cases h
  split at h; · omega
  split at h
  · cases h
  · cases h; simp [Pages.list, Pages.selected, List.count_range, hp]
  · next ids hs =>
    split at h; · cases h
    split at h; · cases h
    cases h
    have hnd := selIds_nodup fixes G np topK fixedIds ps ls ids hG hfix hs
    simp only [Pages.list, Pages.selected, hnd.count, decide_eq_true_eq]

/-! ## Causal masks (V09-UB-10, V09-SG-11) -/

/-- How a cache segment is masked in prefill. -/
inductive SegKind
  /-- token mask `k_pos > q_pos`: sink, tail, gathered pages or blocks -/
  | tok
  /-- dense tile: token-masked only if its last position is `≥ min q_pos`, else unmasked -/
  | tile
  /-- a block summary slot: hidden iff the block's last position is `> q_pos` -/
  | summ
  deriving DecidableEq, Repr

/-- A cache segment and the positions of its tokens (for `summ`, the block's tokens). -/
structure Seg where
  kind : SegKind
  pos : List Nat
  deriving Repr

/-- `q_pos.min()`. -/
def listMin (l : List Nat) : Nat := l.foldl min (l.headD 0)

/-- Whether the token at position `p` of `s` (raw, or through its block's summary) is visible to
the query at `qp`. The tile and block rules read the LAST position as the maximum. -/
def segVisible (prefill : Bool) (minQ qp : Nat) (s : Seg) (p : Nat) : Bool :=
  !prefill || match s.kind with
    | .tok => decide (p ≤ qp)
    | .tile => decide (s.pos.getLastD 0 < minQ) || decide (p ≤ qp)
    | .summ => decide (s.pos.getLastD 0 ≤ qp)

/-- Positions are non-decreasing (adjacent pairs). -/
def monoB (l : List Nat) : Bool := (l.zip l.tail).all fun pr => decide (pr.1 ≤ pr.2)

/-- The visibility of every key per query, segment by segment. Prefill is `causal ∧ q_len > 1`;
decode applies no mask. Fixed (`v09NonMonotonicPos`): in prefill, a tile or block whose
positions are not non-decreasing is a typed error. -/
def causalMask (fixes : Fixes) (causal : Bool) (qpos : List Nat) (segs : List Seg) :
    Except Err (List (List Bool)) :=
  let prefill := causal && decide (1 < qpos.length)
  if fixes .v09NonMonotonicPos = true ∧ prefill = true ∧
      (segs.all fun s => s.kind == .tok || monoB s.pos) = false then .error .nonMonotonic
  else .ok (qpos.map fun qp => segs.flatMap fun s => s.pos.map (segVisible prefill (listMin qpos) qp s))

theorem foldl_min_le (l : List Nat) (a : Nat) : l.foldl min a ≤ a ∧ ∀ q ∈ l, l.foldl min a ≤ q := by
  induction l generalizing a with
  | nil => simp
  | cons x l ih =>
    have := ih (min a x)
    refine ⟨by simp only [List.foldl_cons]; omega, ?_⟩
    intro q hq
    rcases List.mem_cons.mp hq with rfl | hq
    · simp only [List.foldl_cons]; omega
    · exact this.2 q hq

theorem listMin_le (l : List Nat) (q : Nat) (h : q ∈ l) : listMin l ≤ q :=
  (foldl_min_le l _).2 q h

theorem monoB_cons (a : Nat) (t : List Nat) (h : monoB (a :: t) = true) :
    (∀ x ∈ t, a ≤ x) ∧ monoB t = true := by
  induction t generalizing a with
  | nil => simp [monoB]
  | cons b t ih =>
    simp only [monoB, List.tail_cons, List.zip_cons_cons, List.all_cons, Bool.and_eq_true,
      decide_eq_true_eq] at h
    have := ih b h.2
    refine ⟨fun x hx => ?_, h.2⟩
    rcases List.mem_cons.mp hx with rfl | hx
    · exact h.1
    · exact Nat.le_trans h.1 (this.1 x hx)

theorem monoB_pairwise (l : List Nat) (h : monoB l = true) : l.Pairwise (· ≤ ·) := by
  induction l with
  | nil => exact List.Pairwise.nil
  | cons a t ih =>
    have := monoB_cons a t h
    exact List.Pairwise.cons this.1 (ih this.2)

theorem le_getLastD (l : List Nat) (h : l.Pairwise (· ≤ ·)) (p : Nat) (hp : p ∈ l) :
    p ≤ l.getLastD 0 := by
  induction l generalizing p with
  | nil => cases hp
  | cons a t ih =>
    cases t with
    | nil => rw [List.mem_singleton.mp hp]; exact Nat.le_refl _
    | cons b t =>
      have h' := List.pairwise_cons.mp h
      have e : (a :: b :: t).getLastD 0 = (b :: t).getLastD 0 := by simp
      rw [e]
      rcases List.mem_cons.mp hp with rfl | hp
      · exact Nat.le_trans (h'.1 b (List.mem_cons_self ..)) (ih h'.2 b (List.mem_cons_self ..))
      · exact ih h'.2 p hp

/-- Prefill soundness of one key: if the tile or block is sorted, a visible key has
`pos ≤ q_pos`. For `summ` this is every token of the block (a partly visible block is dropped). -/
theorem segVisible_sound (minQ qp : Nat) (s : Seg) (p : Nat) (hq : minQ ≤ qp) (hp : p ∈ s.pos)
    (hmono : s.kind ≠ .tok → s.pos.Pairwise (· ≤ ·)) (hv : segVisible true minQ qp s p = true) :
    p ≤ qp := by
  unfold segVisible at hv
  cases hk : s.kind <;> rw [hk] at hv <;> simp at hv
  · exact hv
  · have := le_getLastD _ (hmono (by simp [hk])) p hp
    simp only [List.getLastD_eq_getLast?] at this; omega
  · have := le_getLastD _ (hmono (by simp [hk])) p hp
    simp only [List.getLastD_eq_getLast?] at this; omega

/-- V09-UB-10 / V09-SG-11: `causalMask` returns the visibility table, and in prefill every visible
key (raw, in a skipped tile, or through a block summary) has `pos ≤ q_pos`, provided tiles and
blocks have non-decreasing positions (Mono) or the fixed branch accepted them. -/
theorem causal_sound (fixes : Fixes) (causal : Bool) (qpos : List Nat) (segs : List Seg)
    (out : List (List Bool)) (h : causalMask fixes causal qpos segs = .ok out)
    (hm : fixes .v09NonMonotonicPos = true ∨ ∀ s ∈ segs, s.kind ≠ .tok → s.pos.Pairwise (· ≤ ·)) :
    out = qpos.map (fun qp => segs.flatMap fun s =>
        s.pos.map (segVisible (causal && decide (1 < qpos.length)) (listMin qpos) qp s)) ∧
      ∀ qp ∈ qpos, ∀ s ∈ segs, ∀ p ∈ s.pos, causal = true → 1 < qpos.length →
        segVisible true (listMin qpos) qp s p = true → p ≤ qp := by
  unfold causalMask at h; dsimp only at h
  split at h
  · cases h
  · next hc =>
    cases h
    refine ⟨rfl, fun qp hqp s hs p hp hcz hlen hv => ?_⟩
    have hmono : s.kind ≠ .tok → s.pos.Pairwise (· ≤ ·) := by
      rcases hm with hf | hm
      · intro hk
        have hall : (segs.all fun s => s.kind == .tok || monoB s.pos) = true := by
          cases e : (segs.all fun s => s.kind == .tok || monoB s.pos)
          · exact absurd ⟨hf, by simp [hcz, hlen], e⟩ hc
          · rfl
        have := List.all_eq_true.mp hall s hs
        simp only [Bool.or_eq_true, beq_iff_eq] at this
        exact monoB_pairwise _ (this.resolve_left hk)
      · exact hm s hs
    exact segVisible_sound _ qp s p (listMin_le qpos qp hqp) hp hmono hv

/-- Split a flush chunk's pages (or blocks) into dense tiles of `ts` (L638-646). -/
def tiles (ts : Nat) (chunk : List (List Nat)) : List Seg :=
  (List.range ((chunk.length + ts - 1) / ts)).map fun t => ⟨.tile, ((chunk.drop (t * ts)).take ts).flatten⟩

/-- The segments one head attends: the sink, then the gathered pages (`sel`, token mask) or the
dense tiles of 128 pages per flush chunk (`chunks`: page positions per chunk), then the tail. -/
def ubSegs (sinkPos : List Nat) (chunks : List (List (List Nat))) (tailPos : List Nat)
    (sel : Option (List Nat)) : List Seg :=
  [⟨.tok, sinkPos⟩] ++
    (match sel with
     | some ids => [⟨.tok, ids.flatMap fun p => chunks.flatten.getD p []⟩]
     | none => chunks.flatMap (tiles 128)) ++
    [⟨.tok, tailPos⟩]

/-- Decode (`q_len = 1`, or `causal = false`) applies no mask. -/
theorem decode_all (minQ qp : Nat) (s : Seg) (p : Nat) : segVisible false minQ qp s p = true := rfl

/-- The `v09NonMonotonicPos` leak: a tile `[5, 0]` reads `0` as its maximum, so for queries at
`1, 2` it is not masked and the key at position 5 is visible to the query at 1. -/
theorem causal_python_leak :
    causalMask Lux.Contract.Divergence.python true [1, 2] [⟨.tile, [5, 0]⟩] =
      .ok [[true, true], [true, true]] ∧
    causalMask Lux.Contract.Divergence.fixed true [1, 2] [⟨.tile, [5, 0]⟩] = .error .nonMonotonic := by
  decide +kernel

/-! ## Registry -/

def V09_UB_5_stmt : Prop :=
  ∀ n G : Nat,
    (parentGroups n G).flatMap (fun g => List.range' g.1 (g.2 - g.1)) = List.range n ∧
      (0 < G → G ≤ n → numParents n G = (n + G - 1) / G) ∧ (0 < G → 4 * G ≤ n → 0 < n / G)

theorem V09_UB_5 : V09_UB_5_stmt := fun n G =>
  ⟨parentGroups_cover n G, parentGroups_length n G, parents_full n G⟩

def V09_UB_7_stmt : Prop :=
  ∀ (fixes : Fixes) (G tp np : Nat) (topK : Int) (ps ls : Nat → Rat) (ids : List Nat),
    0 < G → 2 ≤ tp → route fixes G tp np topK ps ls = .ok ids → (∀ x ∈ ids, x < np) ∧ ids.Nodup

theorem V09_UB_7 : V09_UB_7_stmt := route_sound

/-- Stage 1 with `top_parents = 2` on the V09-UB-8 cache: parents 256 and 0, pages 4096 and 0. -/
theorem V09_UB_7_nonvacuous :
    ∃ (fixes : Fixes) (G tp np : Nat) (topK : Int) (ps ls : Nat → Rat) (ids : List Nat),
      0 < G ∧ 2 ≤ tp ∧ route fixes G tp np topK ps ls = .ok ids :=
  ⟨Lux.Contract.Divergence.python, 16, 2, 4097, 2, fun p => if p = 256 then 1 else 0,
    fun i => if i = 4096 then 1 else 0, [4096, 0], by decide +kernel⟩

def V09_UB_8_stmt : Prop :=
  ∀ (G tp np : Nat) (topK : Int) (ps ls : Nat → Rat) (ids : List Nat),
    route Lux.Contract.Divergence.python G tp np topK ps ls = .ok ids → ids.Nodup

theorem V09_UB_8 : ¬ V09_UB_8_stmt := fun h =>
  absurd (h _ _ _ _ _ _ _ route_dup) (by decide)

def V09_UB_9_stmt : Prop :=
  ∀ (fixes : Fixes) (G np hq hkv qLen bsz : Nat) (relBias : Bool) (topK : Option Int)
    (fixedIds : Option (List Nat)) (ps ls : Nat → Rat) (br : Pages),
    0 < G → (∀ f, fixedIds = some f → f.Nodup) →
    dispatch fixes G np hq hkv qLen bsz relBias topK fixedIds ps ls = .ok (some br) →
    ∀ p, p < np → (br.list np).count p = if br.selected p then 1 else 0

theorem V09_UB_9 : V09_UB_9_stmt := dispatch_multiplicity

theorem V09_UB_9_nonvacuous :
    ∃ (fixes : Fixes) (G np hq hkv qLen bsz : Nat) (relBias : Bool) (topK : Option Int)
      (fixedIds : Option (List Nat)) (ps ls : Nat → Rat) (br : Pages) (p : Nat),
      0 < G ∧ (∀ f, fixedIds = some f → f.Nodup) ∧
      dispatch fixes G np hq hkv qLen bsz relBias topK fixedIds ps ls = .ok (some br) ∧ p < np :=
  ⟨Lux.Contract.Divergence.python, 16, 4, 1, 1, 1, 1, false, some 2, none, fun _ => 0, fun _ => 0,
    .sparse [0, 1], 0, ⟨by decide, (fun _ h => by cases h), by decide +kernel, by decide⟩⟩

def V09_UB_10_stmt : Prop :=
  ∀ (fixes : Fixes) (causal : Bool) (qpos : List Nat) (segs : List Seg) (out : List (List Bool)),
    causalMask fixes causal qpos segs = .ok out →
    (fixes .v09NonMonotonicPos = true ∨ ∀ s ∈ segs, s.kind ≠ .tok → s.pos.Pairwise (· ≤ ·)) →
    out = qpos.map (fun qp => segs.flatMap fun s =>
        s.pos.map (segVisible (causal && decide (1 < qpos.length)) (listMin qpos) qp s)) ∧
      ∀ qp ∈ qpos, ∀ s ∈ segs, ∀ p ∈ s.pos, causal = true → 1 < qpos.length →
        segVisible true (listMin qpos) qp s p = true → p ≤ qp

theorem V09_UB_10 : V09_UB_10_stmt := causal_sound

theorem V09_UB_10_nonvacuous :
    ∃ (fixes : Fixes) (causal : Bool) (qpos : List Nat) (segs : List Seg) (out : List (List Bool)),
      causalMask fixes causal qpos segs = .ok out ∧
      (fixes .v09NonMonotonicPos = true ∨ ∀ s ∈ segs, s.kind ≠ .tok → s.pos.Pairwise (· ≤ ·)) :=
  ⟨Lux.Contract.Divergence.fixed, true, [1, 2], [⟨.tile, [0, 1]⟩, ⟨.tok, [2, 3]⟩],
    [[true, true, false, false], [true, true, true, false]], by decide +kernel, Or.inl rfl⟩

open Lux.Registry in
def registry : List Entry := [
  { id := "V09-UB-5", decl := ``V09_UB_5, stmt? := ``V09_UB_5_stmt, status := .proved,
    source := "torch_core/upper_bound_kv.py:97-146, 285-288",
    note := "parentGroups covers [0, n) in order (so the groups are disjoint), ⌈n/G⌉ groups once \
      G ≤ n; parents exist iff n_p ≥ 4G, so n_p / G > 0. Shared with V09-SG-5." },
  { id := "V09-UB-6", decl := ``route, status := .exec,
    source := "torch_core/upper_bound_kv.py:428-469",
    note := "One head; scores are inputs (score_pages_upper_bound is Tier 3). torch.topk ties are \
      broken by the lower index. Fixed: top_parents < 2 and top_k_pages <= 0 are typed errors." },
  { id := "V09-UB-7", decl := ``V09_UB_7, stmt? := ``V09_UB_7_stmt,
    nonvacuous? := ``V09_UB_7_nonvacuous, status := .proved,
    source := "torch_core/upper_bound_kv.py:450-466",
    note := "route_sound for either branch of fixes: stage1_nodup plus valid_ge (all parents, or \
      >= 2 parents with m·G >= 2k, hold >= k real pages). Invalid candidates rank below every \
      real score (the -1e30 fill as none). fixed_page_ids bypass routing (V09-UB-9)." },
  { id := "V09-UB-8", decl := ``V09_UB_8, stmt? := ``V09_UB_8_stmt, status := .refuted,
    source := "torch_core/upper_bound_kv.py:434, 446-466",
    note := "route_dup: 4097 pages, G = 16, top_parents = 1, top_k_pages = 2 gives [4096, 4096]; \
      route_dup_fixed rejects it (v09ParentBeamDup)." },
  { id := "V09-UB-9", decl := ``V09_UB_9, stmt? := ``V09_UB_9_stmt,
    nonvacuous? := ``V09_UB_9_nonvacuous, status := .proved,
    source := "torch_core/upper_bound_kv.py:490-497, 584-665",
    note := "dispatch_multiplicity. Routing uses the default top_parents = 32; empty selections \
      raise IndexError, rel_bias_fn with bsz != 1 on the sparse path raises ValueError." },
  { id := "V09-UB-10", decl := ``V09_UB_10, stmt? := ``V09_UB_10_stmt,
    nonvacuous? := ``V09_UB_10_nonvacuous, status := .proved,
    source := "torch_core/upper_bound_kv.py:556-563, 580-582, 597-604, 633-678",
    note := "causal_sound: Mono per tile (or the v09NonMonotonicPos fix) makes the last-position \
      rule sound; causal_python_leak shows the leak without it. decode_all: no mask in decode." }
]

end Lux.Exec.UpperBound

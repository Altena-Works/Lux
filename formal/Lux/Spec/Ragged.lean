import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Interval
import Lux.Spec.Basic
import Lux.Spec.Rope
import Lux.Spec.Compress
import Lux.Exec.Select
import Lux.Registry.Types

/-!
# Ragged KV Arena, Semigroup Compactor, and Lifecycle (`Lux.Spec.Ragged`)

Formalizes `src/photon_r/torch_core/semigroup_compactor.py` and the stateful bookkeeping,
arena layout, semigroup flushing, mass conservation, rollback, backing, circuit breaker,
and rebalance logic of `src/photon_r/torch_core/ragged_kv.py`.

Covers 18 obligation rows:
- `LX-SG-1` (`prove`): Parent composition effective-key invariance over parent center `p̄_P`,
  dual-slot mass conservation `m_{P,1} + m_{P,2} = G · C`, and associativity of the
  weighted-mean semigroup `(m, E)`.
- `LX-SG-2` (`execSpec`): `toArenaSlots` (`parent_to_arena_slots`).
- `LX-RKV-ARENA-1` (`prove`): Arena bounds `compEnd ≤ activeEnd ≤ cap`, `[activeEnd, cap)`
  masked, disjoint block slot ranges, `truncateCompressed`, `growCap`, and `appendInPlace`.
- `LX-RKV-ARENA-2` (`prove`): Mask / saved-bias invariant `MaskInv` across leaf and semigroup
  modes, preserved by `appendCompressedMasked`, `syncSlotMask`, and `truncateCompressed`.
- `LX-RKV-SM-1` (`prove`): Closed-block lifecycle `raw_iff_resident` and `compressed_total`
  across `closeBlock`, `demoteOld`, `promoteToRaw`, and `demoteToTier2`.
- `LX-RKV-SM-2` (`refute`): Refutes docstring claim that promoted blocks demote after `ttl`
  steps on CUDA where `_step ≡ 0`.
- `UNT-TORCH-BREAKER` (`refute`): Refutes that the torch-path hysteresis TTL / breaker fires
  or expires under CUDA proxy steps (which always receive empty `comp_attn = []`).
- `LX-RKV-APPEND-1` (`execSpec` + `prove`): `appendKV` and exact token/partition conservation.
- `LX-RKV-APPEND-2` (`refute`): Refutes batched closing index alignment for `B > 1, n_full > 1`.
- `LX-RKV-SEMI-1` (`execSpec`): `flushParents` and parent count `⌊nDesc / G⌋`.
- `LX-RKV-SEMI-2` (`prove`): Residual recomposition and exact token-mass conservation over `ℝ`.
- `LX-RKV-RES-1` (`prove`): `residentSlotCount` equals unmasked slots in `[0, activeEnd)`, and
  `activeEnd = residentSlotCount + s * |touchedParents|`.
- `LX-RKV-BRK-1` (`execSpec`): `breakerStep` state transition.
- `LX-RKV-REBAL-1` (`execSpec`): `perLayerK` (RNE rounding) and `rebalanceLayer` / `rebalanceGlobal`.
- `LX-RKV-RB-1` (`prove` + `refute`): Exact append-then-rollback round trip when popped blocks are
  raw-resident, and refutation of unconditional losslessness when a popped block was demoted with
  `backing = .none`.
- `LX-RKV-BACK-1` (`execSpec`): `Backing`, `layerBacking`, `materializeBacking`, `none_unpromotable`.
-/

namespace Lux.Spec.Ragged

open Finset Lux.Spec Lux.Spec.Rope Lux.Spec.Compress

/-! ## Section 1: Semigroup Parent Composition (`LX-SG-1`, `LX-SG-2`) -/

/-- A single compressed slot channel `(k_rel, v, Ψ, m, p̄)` for `M` rotary pairs, `N` NoPE dims,
and value dimension `Dv` (`semigroup_compactor.py:101-189`). -/
structure CompChannel (M N Dv : ℕ) where
  kRel : RopeVec M N
  v : Fin Dv → ℝ
  psi : Fin M → ℂ
  m : ℝ
  pbar : ℝ

/-- Effective post-RoPE key of a channel: `E = R(p̄)(k_rel + Ψ ⊙ μ)`. -/
noncomputable def CompChannel.effKey {M N Dv : ℕ} (ω : Fin M → ℝ) (ch : CompChannel M N Dv)
    (μ : RopeVec M N) : RopeVec M N :=
  assembleKey ω ch.kRel ch.psi ch.pbar μ

/-- Compose `G` child channels into a parent channel at an arbitrary parent center `pP`
(`semigroup_compactor.py:101-189`). Over `ℝ` with `M = ∑ m_c ≠ 0`, `w_c = m_c / M`. -/
noncomputable def composeChannel {M N Dv G : ℕ} (ω : Fin M → ℝ)
    (children : Fin G → CompChannel M N Dv) (pP : ℝ) : CompChannel M N Dv :=
  let Mtot := ∑ c : Fin G, (children c).m
  let w : Fin G → ℝ := fun c => (children c).m / Mtot
  { kRel := ∑ c : Fin G, w c • rope ω ((children c).pbar - pP) (children c).kRel
    v := fun d => ∑ c : Fin G, w c * (children c).v d
    psi := fun m => ∑ c : Fin G,
      ((w c : ℝ) : ℂ) * Complex.exp (Complex.I * ((((children c).pbar - pP) * ω m : ℝ) : ℂ)) *
        (children c).psi m
    m := Mtot
    pbar := pP }

/-- Effective-key invariance: `E_P = R(p̄_P)(k_P + Ψ_P ⊙ μ)` equals the mass-weighted average of
child effective keys `∑_c (m_c / M) E_c`, independent of the choice of parent center `p̄_P`. -/
theorem composeChannel_effKey {M N Dv G : ℕ} (ω : Fin M → ℝ)
    (children : Fin G → CompChannel M N Dv) (μ : RopeVec M N) (pP : ℝ)
    (hM : ∑ c : Fin G, (children c).m ≠ 0) :
    (composeChannel ω children pP).effKey ω μ =
      ∑ c : Fin G, ((children c).m / ∑ c' : Fin G, (children c').m) •
        (children c).effKey ω μ := by
  set Mtot := ∑ c' : Fin G, (children c').m
  set w : Fin G → ℝ := fun c => (children c).m / Mtot
  have hw_sum : ∑ c : Fin G, w c = 1 := by
    simp only [w, ← Finset.sum_div]
    exact div_self hM
  have hk :
      rope ω pP (composeChannel ω children pP).kRel =
        ∑ c : Fin G, w c • rope ω (children c).pbar (children c).kRel := by
    dsimp only [composeChannel]
    rw [rope_sum]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [rope_smul, rope_add, add_sub_cancel]
  have hdc :
      rope ω pP (dcApply (composeChannel ω children pP).psi μ) =
        ∑ c : Fin G, w c • rope ω (children c).pbar (dcApply (children c).psi μ) := by
    apply Prod.ext
    · funext m
      simp only [composeChannel, rope, rotC, dcApply, Prod.fst_sum, Finset.sum_apply,
        Prod.smul_fst, Pi.smul_apply, Complex.real_smul, Finset.sum_mul, Finset.mul_sum]
      refine Finset.sum_congr rfl fun c _ => ?_
      have hexp :
          Complex.exp (Complex.I * ((pP * ω m : ℝ) : ℂ)) *
              (((w c : ℝ) : ℂ) *
                Complex.exp (Complex.I * ((((children c).pbar - pP) * ω m : ℝ) : ℂ)) *
                (children c).psi m * μ.1 m) =
            ((w c : ℝ) : ℂ) *
              (Complex.exp (Complex.I * ((pP * ω m : ℝ) : ℂ) +
                Complex.I * ((((children c).pbar - pP) * ω m : ℝ) : ℂ)) *
                ((children c).psi m * μ.1 m)) := by
        rw [Complex.exp_add]; ring
      rw [hexp]
      congr 3
      push_cast
      ring
    · funext j
      simp only [composeChannel, rope, dcApply, Prod.snd_sum, Finset.sum_apply, Prod.smul_snd,
        Pi.smul_apply, smul_eq_mul, ← Finset.sum_mul, hw_sum, one_mul]
  unfold CompChannel.effKey assembleKey
  have hpbar : (composeChannel ω children pP).pbar = pP := rfl
  rw [hpbar, rope_add_vec, hk, hdc, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [← smul_add, ← rope_add_vec]

/-- Effective-key slot abstraction `(m, E)` for semigroup associativity (`LX-SG-1`). -/
structure EffSlot (M N : ℕ) where
  m : ℝ
  E : RopeVec M N

/-- Weighted-mean semigroup merge on `(m, E)`. -/
noncomputable def EffSlot.merge {M N : ℕ} (a b : EffSlot M N) : EffSlot M N :=
  let Mtot := a.m + b.m
  ⟨Mtot, (a.m / Mtot) • a.E + (b.m / Mtot) • b.E⟩

theorem EffSlot.merge_assoc {M N : ℕ} (a b c : EffSlot M N)
    (ha : 0 < a.m) (hb : 0 < b.m) (hc : 0 < c.m) :
    (a.merge b).merge c = a.merge (b.merge c) := by
  have hab : a.m + b.m ≠ 0 := by linarith
  have hbc : b.m + c.m ≠ 0 := by linarith
  have habc1 : a.m + b.m + c.m ≠ 0 := by linarith
  have habc2 : a.m + (b.m + c.m) ≠ 0 := by linarith
  cases a with | mk ma Ea =>
  cases b with | mk mb Eb =>
  cases c with | mk mc Ec =>
  simp only [EffSlot.merge, EffSlot.mk.injEq]
  refine ⟨add_assoc _ _ _, Prod.ext ?_ ?_⟩
  · funext m
    simp only [Prod.fst_add, Pi.add_apply, Prod.smul_fst, Pi.smul_apply, Complex.real_smul]
    have habC : (ma : ℂ) + (mb : ℂ) ≠ 0 := by exact_mod_cast hab
    have hbcC : (mb : ℂ) + (mc : ℂ) ≠ 0 := by exact_mod_cast hbc
    have habc1C : (ma : ℂ) + (mb : ℂ) + (mc : ℂ) ≠ 0 := by exact_mod_cast habc1
    have habc2C : (ma : ℂ) + ((mb : ℂ) + (mc : ℂ)) ≠ 0 := by exact_mod_cast habc2
    push_cast
    field_simp [habC, hbcC, habc1C, habc2C]
    ring
  · funext j
    simp only [Prod.snd_add, Pi.add_apply, Prod.smul_snd, Pi.smul_apply, smul_eq_mul]
    field_simp [hab, hbc, habc1, habc2]
    ring

/-- Dual-slot parent mass conservation: if each of `G` children has `m1 c + m2 c = C`, then
`(∑ c, m1 c) + (∑ c, m2 c) = G · C`. -/
theorem parent_dual_mass {G : ℕ} (m1 m2 : Fin G → ℝ) (C : ℝ)
    (h : ∀ c : Fin G, m1 c + m2 c = C) :
    (∑ c : Fin G, m1 c) + (∑ c : Fin G, m2 c) = (G : ℝ) * C := by
  rw [← Finset.sum_add_distrib]
  calc ∑ c : Fin G, (m1 c + m2 c) = ∑ _c : Fin G, C := Finset.sum_congr rfl fun c _ => h c
    _ = (G : ℝ) * C := by simp [Finset.sum_const, nsmul_eq_mul]

/-- LX-SG-1: Parent composition preserves effective keys independent of `p̄_P`, conserves dual-slot
mass `G · C`, and forms an associative weighted-mean semigroup on `(m, E)`. -/
def LX_SG_1_stmt : Prop :=
  (∀ (M N Dv G : ℕ) (ω : Fin M → ℝ) (children : Fin G → CompChannel M N Dv)
      (μ : RopeVec M N) (pP : ℝ),
    ∑ c : Fin G, (children c).m ≠ 0 →
    (composeChannel ω children pP).effKey ω μ =
      ∑ c : Fin G, ((children c).m / ∑ c' : Fin G, (children c').m) •
        (children c).effKey ω μ) ∧
  (∀ (G : ℕ) (m1 m2 : Fin G → ℝ) (C : ℝ), (∀ c : Fin G, m1 c + m2 c = C) →
    (∑ c : Fin G, m1 c) + (∑ c : Fin G, m2 c) = (G : ℝ) * C) ∧
  (∀ (M N : ℕ) (a b c : EffSlot M N), 0 < a.m → 0 < b.m → 0 < c.m →
    (a.merge b).merge c = a.merge (b.merge c))

theorem LX_SG_1 : LX_SG_1_stmt :=
  ⟨fun _ _ _ _ ω ch μ pP hM => composeChannel_effKey ω ch μ pP hM,
   fun _ m1 m2 C h => parent_dual_mass m1 m2 C h,
   fun _ _ a b c ha hb hc => EffSlot.merge_assoc a b c ha hb hc⟩

/-- A composed parent record (`semigroup_compactor.py:192-230`). -/
structure ParentRecord (M N Dv Hkv : ℕ) where
  dual : Bool
  slot1 : Fin Hkv → CompChannel M N Dv
  slot2 : Fin Hkv → CompChannel M N Dv
  endPos : ℤ

/-- An arena slot materialized from a parent record (`LX-SG-2`). -/
structure ParentArenaSlot (M N Dv Hq : ℕ) where
  kRot : RopeVec M N
  v : Fin Dv → ℝ
  bias : Fin Hq → ℝ
  endPos : ℤ

/-- `parent_to_arena_slots` over `ℝ` (`LX-SG-2`, `semigroup_compactor.py:192-230`). -/
noncomputable def toArenaSlots {M N Dv Hkv Hq : ℕ} (hHkv : 0 < Hkv) (g : ℕ)
    (ω : Fin M → ℝ) (P : ParentRecord M N Dv Hkv) (μ : Fin Hkv → RopeVec M N)
    (τ2 : Fin Hq → ℝ) (hkv : Fin Hkv) : List (ParentArenaSlot M N Dv Hq) :=
  let mkSlot (ch : Fin Hkv → CompChannel M N Dv) : ParentArenaSlot M N Dv Hq :=
    { kRot := (ch hkv).effKey ω (μ hkv)
      v := (ch hkv).v
      bias := fun hq =>
        let kvIdx : Fin Hkv := ⟨(hq.val / max 1 g) % Hkv, Nat.mod_lt _ hHkv⟩
        Real.log (max ((ch kvIdx).m) (1e-9 : ℝ)) + τ2 hq
      endPos := P.endPos }
  if P.dual then [mkSlot P.slot1, mkSlot P.slot2] else [mkSlot P.slot1]

/-! ## Section 2: Arena Layout & Mask Invariant (`LX-RKV-ARENA-1`, `LX-RKV-ARENA-2`) -/

/-- Arena bookkeeping state (`ragged_kv.py:95-309`). `bias j = none` denotes `MASK = bf16(-1e9)`. -/
structure Arena where
  cap : ℕ
  compEnd : ℕ
  activeEnd : ℕ
  bias : ℕ → Option ℚ
  pos : ℕ → ℤ
  saved : ℕ → ℚ

/-- Arena structural invariant (`LX-RKV-ARENA-1`): `compEnd ≤ activeEnd ≤ cap` and all slots at or
above `activeEnd` are masked (`bias j = none`). -/
def Arena.WF (a : Arena) : Prop :=
  a.compEnd ≤ a.activeEnd ∧ a.activeEnd ≤ a.cap ∧ ∀ j, a.activeEnd ≤ j → a.bias j = none

/-- Slot range `[bid * s, (bid + 1) * s)` owned by compressed block / parent `bid`. -/
def slotsOfBlock (s bid : ℕ) : Finset ℕ := Finset.Ico (bid * s) ((bid + 1) * s)

theorem slotsOfBlock_card (s bid : ℕ) : (slotsOfBlock s bid).card = s := by
  unfold slotsOfBlock
  rw [Nat.card_Ico, Nat.succ_mul]
  omega

theorem slotsOfBlock_disjoint (s bid1 bid2 : ℕ) (hne : bid1 ≠ bid2) :
    Disjoint (slotsOfBlock s bid1) (slotsOfBlock s bid2) := by
  rw [Finset.disjoint_left]
  intro j h1 h2
  simp only [slotsOfBlock, Finset.mem_Ico] at h1 h2
  rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
  · have : (bid1 + 1) * s ≤ bid2 * s := Nat.mul_le_mul_right s (Nat.succ_le_of_lt hlt)
    omega
  · have : (bid2 + 1) * s ≤ bid1 * s := Nat.mul_le_mul_right s (Nat.succ_le_of_lt hgt)
    omega

theorem mem_slotsOfBlock_iff (s bid j : ℕ) (hs : 0 < s) :
    j ∈ slotsOfBlock s bid ↔ j / s = bid := by
  simp only [slotsOfBlock, Finset.mem_Ico]
  constructor
  · intro ⟨h1, h2⟩
    have hlo : bid ≤ j / s := (Nat.le_div_iff_mul_le hs).2 h1
    have hhi : j / s < bid + 1 := (Nat.div_lt_iff_lt_mul hs).2 h2
    omega
  · intro hd
    subst hd
    constructor
    · exact Nat.div_mul_le_self j s
    · rw [Nat.succ_mul]
      have hdm := Nat.div_add_mod j s
      rw [Nat.mul_comm] at hdm
      have := Nat.mod_lt j hs
      omega

/-- Arena capacity growth rounded up to a multiple of 256 (`ragged_kv.py:132-145`). -/
def Arena.growCap (need cap : ℕ) : ℕ :=
  256 * ((max (need + 256) (cap * 5 / 4 + 512) + 255) / 256)

theorem Arena.growCap_spec (need cap : ℕ) :
    need ≤ Arena.growCap need cap ∧ cap ≤ Arena.growCap need cap ∧ 256 ∣ Arena.growCap need cap := by
  unfold Arena.growCap
  refine ⟨?_, ?_, Nat.dvd_mul_right 256 _⟩ <;> omega

/-- `truncate_compressed(n)`: sets `compEnd := min compEnd (n * s)` and masks removed slots. -/
def Arena.truncateCompressed (a : Arena) (n s : ℕ) : Arena :=
  let newEnd := min a.compEnd (n * s)
  { a with
    compEnd := newEnd
    bias := fun j => if newEnd ≤ j ∧ j < a.compEnd then none else a.bias j }

theorem Arena.truncateCompressed_wf (a : Arena) (n s : ℕ) (h : a.WF) :
    (a.truncateCompressed n s).WF := by
  obtain ⟨h1, h2, h3⟩ := h
  refine ⟨le_trans (Nat.min_le_left _ _) h1, h2, fun j hj => ?_⟩
  simp only [Arena.truncateCompressed]
  split_ifs
  · rfl
  · exact h3 j hj

/-- In-place single-token decode write into slot `activeEnd` when `activeEnd < cap`. -/
def Arena.appendInPlace (a : Arena) (p : ℤ) : Arena :=
  if a.activeEnd < a.cap then
    { a with
      activeEnd := a.activeEnd + 1
      bias := fun j => if j = a.activeEnd then some 0 else a.bias j
      pos := fun j => if j = a.activeEnd then p else a.pos j }
  else a

theorem Arena.appendInPlace_wf (a : Arena) (p : ℤ) (h : a.WF) :
    (a.appendInPlace p).WF := by
  obtain ⟨h1, h2, h3⟩ := h
  unfold Arena.appendInPlace
  split_ifs with hlt
  · refine ⟨by dsimp only; omega, by dsimp only; omega, fun j hj => ?_⟩
    dsimp only at hj ⊢
    rw [ite_eq_right (by omega)]
    exact h3 j (by omega)
  · exact ⟨h1, h2, h3⟩

/-- LX-RKV-ARENA-1: Arena layout invariants (`compEnd ≤ activeEnd ≤ cap`, trailing mask,
disjoint block slot ranges of cardinality `s`, capacity growth alignment, and preservation under
`truncateCompressed` and `appendInPlace`). -/
def LX_RKV_ARENA_1_stmt : Prop :=
  (∀ s bid : ℕ, (slotsOfBlock s bid).card = s) ∧
  (∀ s bid1 bid2 : ℕ, bid1 ≠ bid2 → Disjoint (slotsOfBlock s bid1) (slotsOfBlock s bid2)) ∧
  (∀ need cap : ℕ, need ≤ Arena.growCap need cap ∧ cap ≤ Arena.growCap need cap ∧
    256 ∣ Arena.growCap need cap) ∧
  (∀ (a : Arena) (n s : ℕ), a.WF → (a.truncateCompressed n s).WF) ∧
  (∀ (a : Arena) (p : ℤ), a.WF → (a.appendInPlace p).WF)

theorem LX_RKV_ARENA_1 : LX_RKV_ARENA_1_stmt :=
  ⟨slotsOfBlock_card, slotsOfBlock_disjoint, Arena.growCap_spec,
   Arena.truncateCompressed_wf, Arena.appendInPlace_wf⟩

/-- Number of RAW blocks inside parent `pid`'s child range `[pid * G, (pid + 1) * G)`. -/
def rawCount (G : ℕ) (raw : Finset ℕ) (pid : ℕ) : ℕ :=
  ((Finset.Ico (pid * G) ((pid + 1) * G)).filter (· ∈ raw)).card

/-- Whether compressed arena slot `j` is visible (unmasked): in leaf mode (`G ≤ 1`) iff
`j / s ∉ raw`; in semigroup mode (`G > 1`) iff `rawCount G raw (j / s) = 0`. -/
def slotVisible (G s : ℕ) (raw : Finset ℕ) (j : ℕ) : Bool :=
  if G ≤ 1 then decide (j / s ∉ raw) else decide (rawCount G raw (j / s) = 0)

/-- Mask / saved-bias invariant (`LX-RKV-ARENA-2`, `ragged_kv.py:178-215`): every compressed slot
`j < compEnd` holds `some (saved j)` iff it is visible, and `none` (`MASK`) otherwise. -/
def MaskInv (G s : ℕ) (raw : Finset ℕ) (a : Arena) : Prop :=
  ∀ j < a.compEnd, a.bias j = if slotVisible G s raw j then some (a.saved j) else none

/-- Appending `s` newly compressed slots for record `pid = compEnd / s`, starting masked
(`start_masked = True`, `ragged_kv.py:702-876`). -/
def Arena.appendCompressedMasked (a : Arena) (s : ℕ) (sv : ℕ → ℚ) : Arena :=
  { a with
    compEnd := a.compEnd + s
    activeEnd := max a.activeEnd (a.compEnd + s)
    bias := fun j => if a.compEnd ≤ j ∧ j < a.compEnd + s then none else a.bias j
    saved := fun j => if a.compEnd ≤ j ∧ j < a.compEnd + s then sv j else a.saved j }

/-- Mask / unmask the slot range `[pid * s, (pid + 1) * s)` intersecting `[0, compEnd)`
(`ragged_kv.py:178-215, 878-890, 1058-1111`). -/
def Arena.syncSlotMask (G s : ℕ) (raw : Finset ℕ) (a : Arena) (pid : ℕ) : Arena :=
  { a with
    bias := fun j =>
      if pid * s ≤ j ∧ j < (pid + 1) * s ∧ j < a.compEnd then
        if slotVisible G s raw j then some (a.saved j) else none
      else a.bias j }

theorem maskInv_appendCompressedMasked (G s : ℕ) (raw : Finset ℕ) (a : Arena) (sv : ℕ → ℚ)
    (hs : 0 < s) (hdiv : s ∣ a.compEnd) (hinv : MaskInv G s raw a)
    (hnew : slotVisible G s raw a.compEnd = false) :
    MaskInv G s raw (a.appendCompressedMasked s sv) := by
  obtain ⟨k, hk⟩ := hdiv
  intro j hj
  simp only [Arena.appendCompressedMasked] at hj ⊢
  by_cases hlt : j < a.compEnd
  · have hnot : ¬ (a.compEnd ≤ j ∧ j < a.compEnd + s) := by omega
    simp only [hnot, ↓reduceIte]
    exact hinv j hlt
  · have hin : a.compEnd ≤ j ∧ j < a.compEnd + s := ⟨by omega, hj⟩
    rw [ite_eq_left hin]
    have hquot : j / s = a.compEnd / s := by
      have h1 : j / s = k := (mem_slotsOfBlock_iff s k j hs).1 (by
        simp only [slotsOfBlock, Finset.mem_Ico]
        rw [mul_comm k s, ← hk, Nat.succ_mul, mul_comm k s, ← hk]
        exact hin)
      have h2 : a.compEnd / s = k := by rw [hk, Nat.mul_div_right k hs]
      rw [h1, h2]
    have hvis : slotVisible G s raw j = false := by
      unfold slotVisible at hnew ⊢
      rw [hquot]
      exact hnew
    simp [hvis]

private theorem rawCount_insert_ne (G : ℕ) (raw : Finset ℕ) (bid pid : ℕ)
    (hG : 1 < G) (hne : bid / G ≠ pid) :
    rawCount G (insert bid raw) pid = rawCount G raw pid := by
  unfold rawCount
  congr 1
  ext x
  simp only [Finset.mem_filter, Finset.mem_Ico, Finset.mem_insert]
  constructor
  · rintro ⟨hx, rfl | hm⟩
    · have hdiv : x / G = pid := (mem_slotsOfBlock_iff G pid x (by omega)).1 (by
        simp [slotsOfBlock, hx])
      exact absurd hdiv hne
    · exact ⟨hx, hm⟩
  · rintro ⟨hx, hm⟩
    exact ⟨hx, Or.inr hm⟩

private theorem rawCount_erase_ne (G : ℕ) (raw : Finset ℕ) (bid pid : ℕ)
    (hG : 1 < G) (hne : bid / G ≠ pid) :
    rawCount G (raw.erase bid) pid = rawCount G raw pid := by
  unfold rawCount
  congr 1
  ext x
  simp only [Finset.mem_filter, Finset.mem_Ico, Finset.mem_erase]
  constructor
  · rintro ⟨hx, _, hm⟩
    exact ⟨hx, hm⟩
  · rintro ⟨hx, hm⟩
    refine ⟨hx, ?_, hm⟩
    rintro rfl
    have hdiv : x / G = pid := (mem_slotsOfBlock_iff G pid x (by omega)).1 (by
      simp [slotsOfBlock, hx])
    exact hne hdiv

theorem maskInv_promote_sync (G s : ℕ) (raw : Finset ℕ) (a : Arena) (bid : ℕ)
    (hs : 0 < s) (hinv : MaskInv G s raw a) :
    let pid := if G ≤ 1 then bid else bid / G
    MaskInv G s (insert bid raw) (a.syncSlotMask G s (insert bid raw) pid) := by
  intro pid j hj
  simp only [Arena.syncSlotMask] at hj ⊢
  by_cases hin : pid * s ≤ j ∧ j < (pid + 1) * s ∧ j < a.compEnd
  · rw [ite_eq_left hin]
  · rw [ite_eq_right hin]
    rw [hinv j hj]
    have hqne : j / s ≠ pid := by
      intro hq
      apply hin
      have hm := (mem_slotsOfBlock_iff s pid j hs).2 hq
      simp only [slotsOfBlock, Finset.mem_Ico] at hm
      exact ⟨hm.1, hm.2, hj⟩
    have hvis : slotVisible G s (insert bid raw) j = slotVisible G s raw j := by
      unfold slotVisible
      split_ifs with hG
      · have hpid : pid = bid := ite_eq_left hG
        rw [hpid] at hqne
        simp [Finset.mem_insert, hqne]
      · have hpid : pid = bid / G := ite_eq_right hG
        rw [hpid] at hqne
        rw [rawCount_insert_ne G raw bid (j / s) (by omega) hqne.symm]
    rw [hvis]

theorem maskInv_demote_sync (G s : ℕ) (raw : Finset ℕ) (a : Arena) (bid : ℕ)
    (hs : 0 < s) (hinv : MaskInv G s raw a) :
    let pid := if G ≤ 1 then bid else bid / G
    MaskInv G s (raw.erase bid) (a.syncSlotMask G s (raw.erase bid) pid) := by
  intro pid j hj
  simp only [Arena.syncSlotMask] at hj ⊢
  by_cases hin : pid * s ≤ j ∧ j < (pid + 1) * s ∧ j < a.compEnd
  · rw [ite_eq_left hin]
  · rw [ite_eq_right hin]
    rw [hinv j hj]
    have hqne : j / s ≠ pid := by
      intro hq
      apply hin
      have hm := (mem_slotsOfBlock_iff s pid j hs).2 hq
      simp only [slotsOfBlock, Finset.mem_Ico] at hm
      exact ⟨hm.1, hm.2, hj⟩
    have hvis : slotVisible G s (raw.erase bid) j = slotVisible G s raw j := by
      unfold slotVisible
      split_ifs with hG
      · have hpid : pid = bid := ite_eq_left hG
        rw [hpid] at hqne
        simp [Finset.mem_erase, hqne]
      · have hpid : pid = bid / G := ite_eq_right hG
        rw [hpid] at hqne
        rw [rawCount_erase_ne G raw bid (j / s) (by omega) hqne.symm]
    rw [hvis]

theorem maskInv_truncate (G s : ℕ) (raw : Finset ℕ) (a : Arena) (n : ℕ)
    (hinv : MaskInv G s raw a) :
    MaskInv G s raw (a.truncateCompressed n s) := by
  intro j hj
  simp only [Arena.truncateCompressed] at hj ⊢
  have hlt : j < a.compEnd := lt_of_lt_of_le hj (Nat.min_le_left _ _)
  have hnot : ¬ (min a.compEnd (n * s) ≤ j ∧ j < a.compEnd) := by omega
  simp only [hnot, ↓reduceIte]
  exact hinv j hlt

/-- LX-RKV-ARENA-2: `MaskInv` is preserved by appending masked compressed slots, promoting a block
with mask sync, demoting a block with mask sync, and truncating compressed slots. -/
def LX_RKV_ARENA_2_stmt : Prop :=
  (∀ (G s : ℕ) (raw : Finset ℕ) (a : Arena) (sv : ℕ → ℚ),
    0 < s → s ∣ a.compEnd → MaskInv G s raw a → slotVisible G s raw a.compEnd = false →
    MaskInv G s raw (a.appendCompressedMasked s sv)) ∧
  (∀ (G s : ℕ) (raw : Finset ℕ) (a : Arena) (bid : ℕ),
    0 < s → MaskInv G s raw a →
    let pid := if G ≤ 1 then bid else bid / G
    MaskInv G s (insert bid raw) (a.syncSlotMask G s (insert bid raw) pid)) ∧
  (∀ (G s : ℕ) (raw : Finset ℕ) (a : Arena) (bid : ℕ),
    0 < s → MaskInv G s raw a →
    let pid := if G ≤ 1 then bid else bid / G
    MaskInv G s (raw.erase bid) (a.syncSlotMask G s (raw.erase bid) pid)) ∧
  (∀ (G s : ℕ) (raw : Finset ℕ) (a : Arena) (n : ℕ),
    MaskInv G s raw a → MaskInv G s raw (a.truncateCompressed n s))

theorem LX_RKV_ARENA_2 : LX_RKV_ARENA_2_stmt :=
  ⟨maskInv_appendCompressedMasked, maskInv_promote_sync, maskInv_demote_sync, maskInv_truncate⟩

/-! ## Section 3: Backing, Lifecycle State Machine, Hysteresis & Breaker
(`LX-RKV-BACK-1`, `LX-RKV-SM-1`, `LX-RKV-SM-2`, `LX-RKV-BRK-1`, `UNT-TORCH-BREAKER`) -/

/-- Raw backing format per layer (`LX-RKV-BACK-1`, `ragged_kv.py:51-84, 2021-2024`). -/
inductive Backing where
  | bf16 | k8v4 | k8 | k4 | none
  deriving DecidableEq, Repr

/-- Per-layer backing selection: `.none` if `lid / max(1, L - 1) < minDepth`, else `fmt`. -/
def layerBacking (lid numLayers : ℕ) (minDepth : ℚ) (fmt : Backing) : Backing :=
  let denom : ℚ := (max 1 (numLayers - 1) : ℕ)
  if (lid : ℚ) / denom < minDepth then .none else fmt

/-- Materialize raw KV from backing (`none` iff backing is `.none`). -/
def materializeBacking (b : Backing) (payload : List ℕ) : Option (List ℕ) :=
  match b with
  | .none => none
  | _ => some payload

/-- Block residency tier (`ragged_kv.py:387-1111`). -/
inductive BlockTier where
  | raw (circuit : Bool)
  | cold
  deriving DecidableEq, Repr

/-- Per-block lifecycle metadata. -/
structure BlockEntry where
  tier : BlockTier
  promotedAt : Option ℕ
  hasResident : Bool
  hasBacking : Bool
  hasCompressed : Bool
  deriving DecidableEq, Repr

/-- Closed-block lifecycle state machine for one layer (`LX-RKV-SM-1`). -/
structure LayerSM where
  blocks : List BlockEntry
  step : ℕ
  ttl : ℕ
  recentBlocks : ℕ
  backing : Backing
  deriving DecidableEq, Repr

/-- Whether a `BlockTier` is RAW. -/
def BlockTier.isRaw : BlockTier → Bool
  | .raw _ => true
  | .cold => false

/-- Lifecycle invariant: every block is RAW iff it is in `raw_resident`, and every closed block
has a `compressed_t2` record (`ragged_kv.py:387-700, 1038-1111`). -/
def LayerSM.WF (L : LayerSM) : Prop :=
  ∀ e ∈ L.blocks, (e.tier.isRaw = true ↔ e.hasResident = true) ∧ e.hasCompressed = true

/-- Check whether `e` is currently protected by hysteresis TTL (`step - promoted_step < ttl`). -/
def LayerSM.inHysteresis (L : LayerSM) (e : BlockEntry) : Bool :=
  match e.promotedAt with
  | none => false
  | some p => decide (L.step - p < L.ttl)

/-- Close a new block as RAW with `compressed_t2` populated (`ragged_kv.py:667-675`). -/
def LayerSM.closeBlock (L : LayerSM) : LayerSM :=
  { L with
    blocks := L.blocks ++ [{
      tier := .raw false
      promotedAt := none
      hasResident := true
      hasBacking := (L.backing != .none)
      hasCompressed := true }] }

/-- `_demote_old_blocks`: demote RAW blocks outside the recent window, not circuit-promoted, and
not protected by TTL hysteresis (`ragged_kv.py:1038-1056`). -/
def LayerSM.demoteOld (L : LayerSM) : LayerSM :=
  let n := L.blocks.length
  { L with
    blocks := L.blocks.mapIdx fun i e =>
      if i + L.recentBlocks < n && (e.tier == .raw false) && !L.inHysteresis e then
        { e with tier := .cold, hasResident := false }
      else e }

/-- `promote_to_raw(bid, circuit)` (`ragged_kv.py:1058-1086`). -/
def LayerSM.promoteToRaw (L : LayerSM) (bid : ℕ) (circuit : Bool) : LayerSM × Bool :=
  match L.blocks[bid]? with
  | none => (L, false)
  | some e =>
    if e.hasResident || e.hasBacking then
      let e' := { e with tier := .raw circuit, promotedAt := some L.step, hasResident := true }
      ({ L with blocks := L.blocks.set bid e' }, true)
    else (L, false)

/-- `demote_to_tier2(bid, force)` (`ragged_kv.py:1088-1111`): blocked iff `¬force ∧ inHysteresis`. -/
def LayerSM.demoteToTier2 (L : LayerSM) (bid : ℕ) (force : Bool) : LayerSM × Bool :=
  match L.blocks[bid]? with
  | none => (L, false)
  | some e =>
    if !force && L.inHysteresis e then (L, false)
    else
      let e' := { e with tier := .cold, hasResident := false }
      ({ L with blocks := L.blocks.set bid e' }, true)

/-- With no resident copy and no backing (`backing = .none`), a demoted block cannot be promoted
(`LX-RKV-BACK-1`). -/
theorem none_unpromotable (L : LayerSM) (bid : ℕ) (circuit : Bool) (e : BlockEntry)
    (he : L.blocks[bid]? = some e) (hres : e.hasResident = false) (hback : e.hasBacking = false) :
    L.promoteToRaw bid circuit = (L, false) := by
  simp [LayerSM.promoteToRaw, he, hres, hback]

theorem LayerSM.closeBlock_wf (L : LayerSM) (h : L.WF) : L.closeBlock.WF := by
  intro e he
  simp only [LayerSM.closeBlock, List.mem_append, List.mem_singleton] at he
  rcases he with he | rfl
  · exact h e he
  · simp [BlockTier.isRaw]

theorem LayerSM.demoteOld_wf (L : LayerSM) (h : L.WF) : L.demoteOld.WF := by
  intro e he
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem he
  simp only [LayerSM.demoteOld, List.length_mapIdx] at hi
  simp only [LayerSM.demoteOld, List.getElem_mapIdx]
  have h0 := h L.blocks[i] (List.getElem_mem hi)
  split_ifs
  · exact ⟨by simp [BlockTier.isRaw], h0.2⟩
  · exact h0

private theorem mem_list_set {α : Type} (l : List α) (i : ℕ) (v : α) (x : α)
    (hx : x ∈ l.set i v) : x ∈ l ∨ x = v := by
  obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hx
  rw [List.length_set] at hk
  by_cases hki : i = k
  · subst hki; rw [List.getElem_set_self]; exact Or.inr rfl
  · rw [List.getElem_set_ne hki]; exact Or.inl (List.getElem_mem hk)

theorem LayerSM.promoteToRaw_wf (L : LayerSM) (bid : ℕ) (circuit : Bool) (h : L.WF) :
    (L.promoteToRaw bid circuit).1.WF := by
  unfold LayerSM.promoteToRaw
  cases hget : L.blocks[bid]? with
  | none => exact h
  | some e0 =>
    dsimp only
    split_ifs with hok
    · intro e he
      rcases mem_list_set _ _ _ _ he with hmem | rfl
      · exact h e hmem
      · have he0 : e0 ∈ L.blocks := List.mem_of_getElem? hget
        exact ⟨by simp [BlockTier.isRaw], (h e0 he0).2⟩
    · exact h

theorem LayerSM.demoteToTier2_wf (L : LayerSM) (bid : ℕ) (force : Bool) (h : L.WF) :
    (L.demoteToTier2 bid force).1.WF := by
  unfold LayerSM.demoteToTier2
  cases hget : L.blocks[bid]? with
  | none => exact h
  | some e0 =>
    dsimp only
    split_ifs with hblk
    · exact h
    · intro e he
      rcases mem_list_set _ _ _ _ he with hmem | rfl
      · exact h e hmem
      · have he0 : e0 ∈ L.blocks := List.mem_of_getElem? hget
        exact ⟨by simp [BlockTier.isRaw], (h e0 he0).2⟩

/-- LX-RKV-SM-1: The closed-block lifecycle invariants (`raw_iff_resident` and `compressed_total`)
hold initially on an empty layer and are preserved by `closeBlock`, `demoteOld`, `promoteToRaw`,
and `demoteToTier2`. -/
def LX_RKV_SM_1_stmt : Prop :=
  (∀ (step ttl recent : ℕ) (b : Backing), (LayerSM.mk [] step ttl recent b).WF) ∧
  (∀ (L : LayerSM), L.WF → L.closeBlock.WF) ∧
  (∀ (L : LayerSM), L.WF → L.demoteOld.WF) ∧
  (∀ (L : LayerSM) (bid : ℕ) (circuit : Bool), L.WF → (L.promoteToRaw bid circuit).1.WF) ∧
  (∀ (L : LayerSM) (bid : ℕ) (force : Bool), L.WF → (L.demoteToTier2 bid force).1.WF)

theorem LX_RKV_SM_1 : LX_RKV_SM_1_stmt :=
  ⟨fun _ _ _ _ _ he => absurd he (List.not_mem_nil),
   LayerSM.closeBlock_wf, LayerSM.demoteOld_wf, LayerSM.promoteToRaw_wf, LayerSM.demoteToTier2_wf⟩

/-- Circuit breaker state (`LX-RKV-BRK-1`, `ragged_kv.py:1586-1606`). -/
structure BreakerState where
  step : ℕ
  streaks : List (ℕ × ℕ)
  deriving DecidableEq, Repr

/-- `step_circuit_breaker(comp_attn)` (`LX-RKV-BRK-1`, `ragged_kv.py:1586-1606`): increments `step`,
resets any bid absent from `obs`, increments streak when `w > thr`, promotes and resets streak when
`streak ≥ nConsec`. -/
def breakerStep (thr : ℚ) (nConsec : ℕ) (st : BreakerState) (obs : List (ℕ × ℚ)) :
    BreakerState × List ℕ :=
  let init : List (ℕ × ℕ) × List ℕ := ([], [])
  let (nextStreaks, promoted) := obs.foldl (fun (acc, prom) (bid, w) =>
    let prev := match st.streaks.find? (fun p => p.1 == bid) with
      | some (_, c) => c
      | none => 0
    if thr < w then
      let s' := prev + 1
      if nConsec ≤ s' then (acc ++ [(bid, 0)], prom ++ [bid])
      else (acc ++ [(bid, s')], prom)
    else (acc ++ [(bid, 0)], prom)) init
  ({ step := st.step + 1, streaks := nextStreaks }, promoted)

/-- `hf_proxy.py:600-601` invokes `step_circuit_breaker` only when `comp_attn` is non-empty;
on CUDA fast/fallback paths `comp_attn = []`, so `step` never advances. -/
def cudaProxyBreakerStep (thr : ℚ) (nConsec : ℕ) (st : BreakerState)
    (compAttn : List (ℕ × ℚ)) : BreakerState × List ℕ :=
  if compAttn.isEmpty then (st, []) else breakerStep thr nConsec st compAttn

/-- Sticky-on-CUDA theorem: when `L.step = 0` and `0 < L.ttl`, any block promoted at step 0 is
blocked from non-force demotion forever. -/
theorem sticky_on_cuda (L : LayerSM) (bid : ℕ) (e : BlockEntry)
    (hstep : L.step = 0) (httl : 0 < L.ttl)
    (he : L.blocks[bid]? = some e) (hprom : e.promotedAt = some 0) :
    (L.demoteToTier2 bid false).2 = false := by
  simp [LayerSM.demoteToTier2, LayerSM.inHysteresis, he, hprom, hstep, httl]

/-- LX-RKV-SM-2 (refuted claim): Non-force `demoteToTier2` demotes a promoted block after `ttl`
CUDA proxy decode steps (where CUDA attention returns empty `comp_attn = []`). -/
def LX_RKV_SM_2_stmt : Prop :=
  ∀ (L : LayerSM) (bid : ℕ),
    L.step = 0 → 0 < L.ttl → bid < L.blocks.length →
    (L.promoteToRaw bid false).2 = true →
    let L1 := (L.promoteToRaw bid false).1
    let brkAfter := Nat.repeat (fun s => (cudaProxyBreakerStep (45 / 100) 3 s []).1)
      L.ttl { step := L1.step, streaks := [] }
    let L2 := { L1 with step := brkAfter.step }
    (L2.demoteToTier2 bid false).2 = true

theorem LX_RKV_SM_2 : ¬ LX_RKV_SM_2_stmt := by
  intro h
  let L0 : LayerSM :=
    { blocks := [{ tier := .cold, promotedAt := none, hasResident := false,
                   hasBacking := true, hasCompressed := true }]
      step := 0, ttl := 16, recentBlocks := 1, backing := .bf16 }
  have hcontra := h L0 0 rfl (by decide) (by decide) (by decide)
  exact absurd hcontra (by decide)

/-- UNT-TORCH-BREAKER (refuted claim): Under the torch CUDA inference path (`comp_attn = []`),
running `ttl` decode steps with default config (`ttl = 16`, `θ = 0.45`, `K = 3`) advances the
breaker clock past `ttl` so that `_demote_old_blocks` demotes a promoted block outside the recent
window. -/
def UNT_TORCH_BREAKER_stmt : Prop :=
  ∀ (L : LayerSM) (bid : ℕ),
    L.step = 0 → L.ttl = 16 → bid + L.recentBlocks < L.blocks.length →
    (L.promoteToRaw bid false).2 = true →
    let L1 := (L.promoteToRaw bid false).1
    let brkAfter := Nat.repeat (fun s => (cudaProxyBreakerStep (45 / 100) 3 s []).1)
      L.ttl { step := L1.step, streaks := [] }
    let L2 := ({ L1 with step := brkAfter.step }).demoteOld
    ∃ e, L2.blocks[bid]? = some e ∧ e.tier = .cold

theorem UNT_TORCH_BREAKER : ¬ UNT_TORCH_BREAKER_stmt := by
  intro h
  let blk : BlockEntry :=
    { tier := .cold, promotedAt := none, hasResident := false,
      hasBacking := true, hasCompressed := true }
  let L0 : LayerSM :=
    { blocks := [blk, blk], step := 0, ttl := 16, recentBlocks := 1, backing := .bf16 }
  obtain ⟨e, he, hcold⟩ := h L0 0 rfl rfl (by decide) (by decide)
  have hraw : e.tier = .raw false := by
    have : e = { tier := .raw false, promotedAt := some 0, hasResident := true,
                 hasBacking := true, hasCompressed := true } := by
      have he' : some e = some { tier := .raw false, promotedAt := some 0, hasResident := true,
                                 hasBacking := true, hasCompressed := true } :=
        he.symm.trans (by decide)
      exact Option.some.inj he'
    rw [this]
  rw [hraw] at hcold
  cases hcold

/-! ## Section 4: `appendKV`, Batched Index Bug, Semigroup Flush, Mass Conservation,
Resident Slot Count, Rollback, and Rebalance
(`LX-RKV-APPEND-1`, `LX-RKV-APPEND-2`, `LX-RKV-SEMI-1`, `LX-RKV-SEMI-2`, `LX-RKV-RES-1`,
 `LX-RKV-RB-1`, `LX-RKV-REBAL-1`) -/

/-- Abstract token identifier. -/
abbrev Tok := ℕ

/-- A closed block in `RaggedState`. -/
structure ClosedBlock where
  tokens : List Tok
  isRaw : Bool
  hasResident : Bool
  hasBacking : Bool
  deriving DecidableEq, Repr

/-- A semigroup parent metadata record covering `[childStart, childStart + G)`. -/
structure ParentMeta where
  childStart : ℕ
  endPos : ℕ
  deriving DecidableEq, Repr

/-- Discrete layer bookkeeping state (`ragged_kv.py:387-1134`). -/
structure RaggedState where
  sinkCap : ℕ
  blockSize : ℕ
  groupSize : ℕ
  slotsPerRec : ℕ
  backing : Backing
  sink : List Tok
  blocks : List ClosedBlock
  tail : List Tok
  parents : List ParentMeta
  totalTokens : ℕ
  deriving DecidableEq, Repr

/-- `_flush_semigroup_parents` (`LX-RKV-SEMI-1`, `ragged_kv.py:702-876`): composes new parents up
to `⌊blocks.length / G⌋` when `G > 1`. -/
def flushParents (st : RaggedState) : RaggedState :=
  if st.groupSize ≤ 1 then st
  else
    let target := st.blocks.length / st.groupSize
    let cur := st.parents.length
    if target ≤ cur then st
    else
      let newParents := (List.range (target - cur)).map fun i =>
        let pid := cur + i
        let childStart := pid * st.groupSize
        let endPos := st.sinkCap + (childStart + st.groupSize) * st.blockSize - 1
        { childStart := childStart, endPos := endPos }
      { st with parents := st.parents ++ newParents }

theorem flushParents_len (st : RaggedState) (hG : 1 < st.groupSize)
    (hle : st.parents.length ≤ st.blocks.length / st.groupSize) :
    (flushParents st).parents.length = st.blocks.length / st.groupSize := by
  unfold flushParents
  have h1 : ¬ (st.groupSize ≤ 1) := by omega
  simp only [h1, ↓reduceIte]
  split_ifs with h2
  · omega
  · simp; omega

/-- `append_kv` (`LX-RKV-APPEND-1`, `ragged_kv.py:387-700`): fills sink up to `S`, appends
remainder to tail, closes `⌊|tail|/C⌋` full blocks as RAW, flushes semigroup parents, and keeps the
remainder in tail. -/
def appendKV (st : RaggedState) (toks : List Tok) : RaggedState × List ℕ :=
  let needSink := st.sinkCap - st.sink.length
  let toSink := toks.take needSink
  let afterSink := toks.drop needSink
  let sink' := st.sink ++ toSink
  let tailAll := st.tail ++ afterSink
  let nFull := if st.blockSize = 0 then 0 else tailAll.length / st.blockSize
  let oldBlocks := st.blocks.length
  let newBlocks : List ClosedBlock := (List.range nFull).map fun j =>
    { tokens := (tailAll.drop (j * st.blockSize)).take st.blockSize
      isRaw := true
      hasResident := true
      hasBacking := (st.backing != .none) }
  let tail' := tailAll.drop (nFull * st.blockSize)
  let st1 : RaggedState :=
    { st with
      sink := sink'
      blocks := st.blocks ++ newBlocks
      tail := tail'
      totalTokens := st.totalTokens + toks.length }
  let st2 := flushParents st1
  let closedIds := (List.range nFull).map (oldBlocks + ·)
  (st2, closedIds)

/-- Partition invariant for `RaggedState`: `0 < C`, sink bounded by `S`, blocks/tail empty while sink
is unfilled, `|tail| < C`, every block has length `C`, and `|sink| + C·|blocks| + |tail| = total`. -/
def RaggedState.PartitionInv (st : RaggedState) : Prop :=
  0 < st.blockSize ∧
  st.sink.length ≤ st.sinkCap ∧
  (st.sink.length < st.sinkCap → st.blocks = [] ∧ st.tail = []) ∧
  st.tail.length < st.blockSize ∧
  (∀ b ∈ st.blocks, b.tokens.length = st.blockSize) ∧
  st.sink.length + st.blockSize * st.blocks.length + st.tail.length = st.totalTokens

private theorem flushParents_fields (s : RaggedState) :
    (flushParents s).blockSize = s.blockSize ∧
    (flushParents s).sinkCap = s.sinkCap ∧
    (flushParents s).sink = s.sink ∧
    (flushParents s).blocks = s.blocks ∧
    (flushParents s).tail = s.tail ∧
    (flushParents s).totalTokens = s.totalTokens := by
  unfold flushParents
  by_cases h1 : s.groupSize ≤ 1
  · rw [ite_eq_left h1]; exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
  · rw [ite_eq_right h1]
    dsimp only
    by_cases h2 : s.blocks.length / s.groupSize ≤ s.parents.length
    · rw [ite_eq_left h2]; exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
    · rw [ite_eq_right h2]; exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem appendKV_tokens (st : RaggedState) (toks : List Tok) :
    (appendKV st toks).1.totalTokens = st.totalTokens + toks.length := by
  unfold appendKV
  dsimp only
  exact (flushParents_fields _).2.2.2.2.2

theorem appendKV_partition (st : RaggedState) (toks : List Tok) (h : st.PartitionInv) :
    (appendKV st toks).1.PartitionInv ∧
    (appendKV st toks).1.totalTokens = st.totalTokens + toks.length := by
  obtain ⟨hC, hsink, hunfilled, htail, hblen, htot⟩ := h
  have hC0 : st.blockSize ≠ 0 := Nat.ne_of_gt hC
  set needSink := st.sinkCap - st.sink.length
  set tailAll := st.tail ++ toks.drop needSink
  set nFull := tailAll.length / st.blockSize
  have hdiv_mod : nFull * st.blockSize + tailAll.length % st.blockSize = tailAll.length := by
    dsimp only [nFull]
    rw [Nat.mul_comm]
    exact Nat.div_add_mod tailAll.length st.blockSize
  have hrem : tailAll.length - nFull * st.blockSize = tailAll.length % st.blockSize := by omega
  have hmod_lt : tailAll.length % st.blockSize < st.blockSize := Nat.mod_lt _ hC
  have hnew_len : ∀ b ∈ ((List.range nFull).map fun j =>
      ({ tokens := (tailAll.drop (j * st.blockSize)).take st.blockSize
         isRaw := true, hasResident := true, hasBacking := (st.backing != .none) } : ClosedBlock)),
      b.tokens.length = st.blockSize := by
    intro b hb
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hb
    have hj' : j < nFull := List.mem_range.mp hj
    simp only [List.length_take, List.length_drop]
    have hmul : (j + 1) * st.blockSize ≤ nFull * st.blockSize :=
      Nat.mul_le_mul_right st.blockSize (Nat.succ_le_of_lt hj')
    rw [Nat.succ_mul] at hmul
    omega
  set s1 : RaggedState :=
    { st with
      sink := st.sink ++ toks.take needSink
      blocks := st.blocks ++ (List.range nFull).map fun j =>
        { tokens := (tailAll.drop (j * st.blockSize)).take st.blockSize
          isRaw := true, hasResident := true, hasBacking := (st.backing != .none) }
      tail := tailAll.drop (nFull * st.blockSize)
      totalTokens := st.totalTokens + toks.length }
  have hf := flushParents_fields s1
  refine ⟨?_, appendKV_tokens st toks⟩
  unfold RaggedState.PartitionInv
  have hst1 : (appendKV st toks).1 = flushParents s1 := by
    simp only [appendKV, hC0, ↓reduceIte, s1, nFull, tailAll, needSink]
  rw [hst1, hf.1, hf.2.1, hf.2.2.1, hf.2.2.2.1, hf.2.2.2.2.1, hf.2.2.2.2.2]
  dsimp only [s1]
  refine ⟨hC, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [List.length_append, List.length_take]; omega
  · intro hlt
    simp only [List.length_append, List.length_take] at hlt
    have hdrop_nil : toks.drop needSink = [] := List.drop_eq_nil_of_le (by omega)
    have ⟨hb_nil, ht_nil⟩ := hunfilled (by omega)
    have hta : tailAll = [] := by simp [tailAll, ht_nil, hdrop_nil]
    have hn0 : nFull = 0 := by simp [nFull, hta]
    simp [hb_nil, hn0, hta]
  · simp only [List.length_drop]; omega
  · intro b hb
    rcases List.mem_append.mp hb with hb1 | hb2
    · exact hblen b hb1
    · exact hnew_len b hb2
  · simp only [List.length_append, List.length_take, List.length_map, List.length_range,
      List.length_drop]
    have hta_eq : tailAll.length = st.tail.length + (toks.length - needSink) := by
      simp [tailAll, List.length_append, List.length_drop]
    rw [Nat.mul_add, Nat.mul_comm st.blockSize nFull]
    omega

/-- LX-RKV-APPEND-1 (prove): `appendKV` preserves `PartitionInv` and adds `toks.length` to
`totalTokens`. -/
def LX_RKV_APPEND_1_prove_stmt : Prop :=
  ∀ (st : RaggedState) (toks : List Tok),
    st.PartitionInv →
    (appendKV st toks).1.PartitionInv ∧
      (appendKV st toks).1.totalTokens = st.totalTokens + toks.length

theorem LX_RKV_APPEND_1_prove : LX_RKV_APPEND_1_prove_stmt := appendKV_partition

theorem LX_RKV_APPEND_1_prove_nonvacuous :
    ∃ (st : RaggedState) (_ : List Tok), st.PartitionInv :=
  ⟨{ sinkCap := 4, blockSize := 32, groupSize := 1, slotsPerRec := 2, backing := .bf16,
     sink := [], blocks := [], tail := [], parents := [], totalTokens := 0 }, [],
   ⟨by decide, by decide, fun _ => ⟨rfl, rfl⟩, by decide, fun _ h => absurd h (List.not_mem_nil),
    by decide⟩⟩

/-- Batched closing index maps (`LX-RKV-APPEND-2`, `ragged_kv.py:449-454, 538, 629`):
b-major `b * nFull + j` vs j-major `j * B + b`. -/
def bMajorIdx (nFull b j : ℕ) : ℕ := b * nFull + j
def jMajorIdx (B b j : ℕ) : ℕ := j * B + b

/-- LX-RKV-APPEND-2 (refuted claim): Batched closing's b-major layout matches the j-major leaf
slicing for all `B ≥ 1` and `nFull ≥ 1`. -/
def LX_RKV_APPEND_2_stmt : Prop :=
  ∀ (B nFull b j : ℕ), 0 < B → 0 < nFull → b < B → j < nFull →
    bMajorIdx nFull b j = jMajorIdx B b j

theorem LX_RKV_APPEND_2 : ¬ LX_RKV_APPEND_2_stmt := by
  intro h
  have hbad := h 2 3 1 0 (by decide) (by decide) (by decide) (by decide)
  simp [bMajorIdx, jMajorIdx] at hbad

/-! ### Semigroup Mass Conservation (`LX-RKV-SEMI-2`) & Resident Slot Count (`LX-RKV-RES-1`) -/

/-- Set of RAW block IDs in `st`. -/
def rawBidSet (st : RaggedState) : Finset ℕ :=
  (Finset.range st.blocks.length).filter fun b =>
    (match st.blocks[b]? with
     | some blk => blk.isRaw
     | none => false) = true

/-- Effective group size `max 1 st.groupSize` (`1` in leaf mode). -/
def effG (st : RaggedState) : ℕ := max 1 st.groupSize

/-- Number of full semigroup parents `⌊nBlocks / effG⌋`. -/
def nFullParents (st : RaggedState) : ℕ := st.blocks.length / effG st

/-- Cold blocks inside parent `pid`. -/
def coldInParent (G : ℕ) (raw : Finset ℕ) (pid : ℕ) : ℕ :=
  ((Finset.Ico (pid * G) ((pid + 1) * G)).filter (· ∉ raw)).card

/-- Visible parents (`rawCount = 0`). -/
def visibleParents (st : RaggedState) : Finset ℕ :=
  (Finset.range (nFullParents st)).filter fun pid => rawCount (effG st) (rawBidSet st) pid = 0

/-- Partially-raw parents (`1 ≤ rawCount < G`) that emit residual recomposition records. -/
def residualParents (st : RaggedState) : Finset ℕ :=
  (Finset.range (nFullParents st)).filter fun pid =>
    0 < rawCount (effG st) (rawBidSet st) pid ∧ rawCount (effG st) (rawBidSet st) pid < effG st

/-- Fully-raw parents (`rawCount = G`). -/
def fullRawParents (st : RaggedState) : Finset ℕ :=
  (Finset.range (nFullParents st)).filter fun pid =>
    rawCount (effG st) (rawBidSet st) pid = effG st

/-- Touched parents (`1 ≤ rawCount`) whose compressed arena slots are masked. -/
def touchedParents (st : RaggedState) : Finset ℕ :=
  (Finset.range (nFullParents st)).filter fun pid =>
    0 < rawCount (effG st) (rawBidSet st) pid

/-- Trailing cold leaves `b ∈ [nFullParents * G, nBlocks)` with `b ∉ rawBidSet`. -/
def trailingColdLeaves (st : RaggedState) : Finset ℕ :=
  (Finset.Ico (nFullParents st * effG st) st.blocks.length).filter (· ∉ rawBidSet st)

/-- Total token mass carried by visible parents (`∑_{pid visible} G · C`). -/
noncomputable def visibleParentMass (st : RaggedState) : ℝ :=
  ∑ _pid ∈ visibleParents st, ((effG st : ℝ) * (st.blockSize : ℝ))

/-- Total token mass carried by residual recomposition records (`∑_{pid residual} coldInParent · C`). -/
noncomputable def residualParentMass (st : RaggedState) : ℝ :=
  ∑ pid ∈ residualParents st, ((coldInParent (effG st) (rawBidSet st) pid : ℝ) * (st.blockSize : ℝ))

/-- Total token mass carried by trailing cold leaves (`|trailingCold| · C`). -/
noncomputable def trailingColdMass (st : RaggedState) : ℝ :=
  ((trailingColdLeaves st).card : ℝ) * (st.blockSize : ℝ)

private theorem range_eq_biUnion_Ico (k G : ℕ) :
    Finset.range (k * G) = (Finset.range k).biUnion (fun pid => Finset.Ico (pid * G) ((pid + 1) * G)) := by
  ext x
  simp only [Finset.mem_range, Finset.mem_biUnion, Finset.mem_Ico]
  constructor
  · intro hx
    have hG : 0 < G := by
      rcases Nat.eq_zero_or_pos G with rfl | hpos
      · simp at hx
      · exact hpos
    refine ⟨x / G, (Nat.div_lt_iff_lt_mul hG).2 hx, Nat.div_mul_le_self x G, ?_⟩
    rw [Nat.succ_mul]
    have hdm := Nat.div_add_mod x G
    rw [Nat.mul_comm] at hdm
    have := Nat.mod_lt x hG
    omega
  · rintro ⟨pid, hpid, _, hx2⟩
    have : (pid + 1) * G ≤ k * G := Nat.mul_le_mul_right G (Nat.succ_le_of_lt hpid)
    omega

private theorem card_filter_range_split (n G : ℕ) (P : ℕ → Prop) [DecidablePred P] :
    ((Finset.range n).filter P).card =
      (∑ pid ∈ Finset.range (n / G), ((Finset.Ico (pid * G) ((pid + 1) * G)).filter P).card) +
      ((Finset.Ico (n / G * G) n).filter P).card := by
  have hle : n / G * G ≤ n := Nat.div_mul_le_self n G
  have hsplit : Finset.range n = Finset.range (n / G * G) ∪ Finset.Ico (n / G * G) n := by
    ext x; simp only [Finset.mem_union, Finset.mem_range, Finset.mem_Ico]; omega
  have hdisj : Disjoint (Finset.range (n / G * G)) (Finset.Ico (n / G * G) n) := by
    rw [Finset.disjoint_left]; intro x h1 h2
    simp only [Finset.mem_range, Finset.mem_Ico] at h1 h2; omega
  rw [hsplit, Finset.filter_union, Finset.card_union_of_disjoint (Disjoint.mono
    (Finset.filter_subset _ _) (Finset.filter_subset _ _) hdisj)]
  congr 1
  rw [range_eq_biUnion_Ico (n / G) G, Finset.filter_biUnion, Finset.card_biUnion]
  intro a _ b _ hne
  exact Disjoint.mono (Finset.filter_subset _ _) (Finset.filter_subset _ _)
    (slotsOfBlock_disjoint G a b hne)

private theorem rawCount_add_coldInParent (G : ℕ) (raw : Finset ℕ) (pid : ℕ) :
    rawCount G raw pid + coldInParent G raw pid = G := by
  unfold rawCount coldInParent
  rw [Finset.card_filter_add_card_filter_not, Nat.card_Ico, Nat.succ_mul]
  omega

/-- LX-RKV-SEMI-2: Exact token-mass conservation over `ℝ` for semigroup + residual recomposition. -/
def LX_RKV_SEMI_2_stmt : Prop :=
  ∀ (st : RaggedState), st.PartitionInv →
    (st.sink.length : ℝ) + (st.tail.length : ℝ) +
      (st.blockSize : ℝ) * ((rawBidSet st).card : ℝ) +
      visibleParentMass st + residualParentMass st + trailingColdMass st =
      (st.totalTokens : ℝ)

theorem LX_RKV_SEMI_2 : LX_RKV_SEMI_2_stmt := by
  intro st hpart
  have hcold_total :
      ((Finset.range st.blocks.length).filter (· ∉ rawBidSet st)).card + (rawBidSet st).card =
        st.blocks.length := by
    have hsub : rawBidSet st ⊆ Finset.range st.blocks.length := by
      unfold rawBidSet; exact Finset.filter_subset _ _
    have h1 := Finset.card_filter_add_card_filter_not (s := Finset.range st.blocks.length)
      (p := (· ∈ rawBidSet st))
    have heq : (Finset.range st.blocks.length).filter (· ∈ rawBidSet st) = rawBidSet st := by
      ext x; simp only [Finset.mem_filter]
      exact ⟨fun h => h.2, fun h => ⟨hsub h, h⟩⟩
    rw [heq, Finset.card_range] at h1
    omega
  have hsplit := card_filter_range_split st.blocks.length (effG st) (· ∉ rawBidSet st)
  have hparent_cold :
      ∑ pid ∈ Finset.range (nFullParents st), coldInParent (effG st) (rawBidSet st) pid =
        (visibleParents st).card * effG st +
        ∑ pid ∈ residualParents st, coldInParent (effG st) (rawBidSet st) pid := by
    have hpart_parents :
        Finset.range (nFullParents st) =
          (visibleParents st ∪ residualParents st) ∪ fullRawParents st := by
      ext pid
      simp only [Finset.mem_union, visibleParents, residualParents, fullRawParents,
        Finset.mem_filter, Finset.mem_range]
      constructor
      · intro hp
        have hle : rawCount (effG st) (rawBidSet st) pid ≤ effG st := by
          have := rawCount_add_coldInParent (effG st) (rawBidSet st) pid; omega
        by_cases h0 : rawCount (effG st) (rawBidSet st) pid = 0
        · exact Or.inl (Or.inl ⟨hp, h0⟩)
        · by_cases htop : rawCount (effG st) (rawBidSet st) pid = effG st
          · exact Or.inr ⟨hp, htop⟩
          · exact Or.inl (Or.inr ⟨hp, by omega, by omega⟩)
      · rintro ((⟨hp, _⟩ | ⟨hp, _⟩) | ⟨hp, _⟩) <;> exact hp
    have hd1 : Disjoint (visibleParents st) (residualParents st) := by
      rw [Finset.disjoint_left]; intro pid h1 h2
      simp only [visibleParents, residualParents, Finset.mem_filter] at h1 h2; omega
    have hd2 : Disjoint (visibleParents st ∪ residualParents st) (fullRawParents st) := by
      have hG : 0 < effG st := Nat.lt_of_lt_of_le Nat.zero_lt_one (Nat.le_max_left 1 st.groupSize)
      rw [Finset.disjoint_left]; intro pid h1 h2
      simp only [Finset.mem_union, visibleParents, residualParents, fullRawParents,
        Finset.mem_filter] at h1 h2
      rcases h1 with h1 | h1 <;> omega
    rw [hpart_parents, Finset.sum_union hd2, Finset.sum_union hd1]
    have hvis :
        ∑ pid ∈ visibleParents st, coldInParent (effG st) (rawBidSet st) pid =
          (visibleParents st).card * effG st := by
      calc ∑ pid ∈ visibleParents st, coldInParent (effG st) (rawBidSet st) pid
          = ∑ _pid ∈ visibleParents st, effG st := by
            refine Finset.sum_congr rfl fun pid hpid => ?_
            have h0 : rawCount (effG st) (rawBidSet st) pid = 0 :=
              (Finset.mem_filter.mp hpid).2
            have := rawCount_add_coldInParent (effG st) (rawBidSet st) pid
            omega
        _ = (visibleParents st).card * effG st := by simp [Finset.sum_const, smul_eq_mul]
    have hfull :
        ∑ pid ∈ fullRawParents st, coldInParent (effG st) (rawBidSet st) pid = 0 := by
      apply Finset.sum_eq_zero
      intro pid hpid
      have htop : rawCount (effG st) (rawBidSet st) pid = effG st :=
        (Finset.mem_filter.mp hpid).2
      have := rawCount_add_coldInParent (effG st) (rawBidSet st) pid
      omega
    rw [hvis, hfull, add_zero]
  have hnat :
      st.blocks.length =
        (rawBidSet st).card +
        (visibleParents st).card * effG st +
        (∑ pid ∈ residualParents st, coldInParent (effG st) (rawBidSet st) pid) +
        (trailingColdLeaves st).card := by
    change _ = _ + _ + _ + ((Finset.Ico (nFullParents st * effG st) st.blocks.length).filter
      (· ∉ rawBidSet st)).card
    unfold coldInParent at hparent_cold ⊢
    unfold nFullParents at hparent_cold ⊢
    omega
  have htotR :
      ((st.sink.length : ℝ) + (st.blockSize : ℝ) * (st.blocks.length : ℝ) + (st.tail.length : ℝ)) =
        (st.totalTokens : ℝ) := by
    exact_mod_cast hpart.2.2.2.2.2
  have hnatR :
      (st.blocks.length : ℝ) =
        ((rawBidSet st).card : ℝ) +
        ((visibleParents st).card : ℝ) * (effG st : ℝ) +
        (∑ pid ∈ residualParents st, (coldInParent (effG st) (rawBidSet st) pid : ℝ)) +
        ((trailingColdLeaves st).card : ℝ) := by
    exact_mod_cast hnat
  have hvisM : visibleParentMass st = ((visibleParents st).card : ℝ) * ((effG st : ℝ) * (st.blockSize : ℝ)) := by
    unfold visibleParentMass; simp [Finset.sum_const, nsmul_eq_mul]
  have hresM : residualParentMass st =
      (∑ pid ∈ residualParents st, (coldInParent (effG st) (rawBidSet st) pid : ℝ)) * (st.blockSize : ℝ) := by
    unfold residualParentMass; rw [Finset.sum_mul]
  unfold trailingColdMass
  rw [← htotR, hnatR, hvisM, hresM]
  ring

theorem LX_RKV_SEMI_2_nonvacuous : ∃ st : RaggedState, st.PartitionInv :=
  ⟨{ sinkCap := 4, blockSize := 32, groupSize := 4, slotsPerRec := 2, backing := .bf16,
     sink := [], blocks := [], tail := [], parents := [], totalTokens := 0 },
   ⟨by decide, by decide, fun _ => ⟨rfl, rfl⟩, by decide, fun _ h => absurd h (List.not_mem_nil),
    by decide⟩⟩

/-- Attended (unmasked) resident slot count (`LX-RKV-RES-1`, `ragged_kv.py:1113-1134`):
`sink + tail + C · |raw| + s · (nFullParents - |fullRawParents| + |trailingCold|)`. -/
def residentSlotCount (st : RaggedState) : ℕ :=
  st.sink.length + st.tail.length + st.blockSize * (rawBidSet st).card +
    st.slotsPerRec * (nFullParents st - (fullRawParents st).card + (trailingColdLeaves st).card)

/-- Active region length `[compEnd, activeEnd)` in a synced arena:
`sink + tail + C · |raw| + s · (|residualParents| + |trailingCold|)`. -/
def syncedActiveRegionLen (st : RaggedState) : ℕ :=
  st.sink.length + st.tail.length + st.blockSize * (rawBidSet st).card +
    st.slotsPerRec * ((residualParents st).card + (trailingColdLeaves st).card)

/-- Synced arena predicate matching `get_synced_arena` (`ragged_kv.py:1113-1343`). -/
def SyncedArena (st : RaggedState) (a : Arena) : Prop :=
  0 < st.slotsPerRec ∧
  a.compEnd = nFullParents st * st.slotsPerRec ∧
  a.activeEnd = a.compEnd + syncedActiveRegionLen st ∧
  (∀ j < a.compEnd, (a.bias j).isSome = decide (rawCount (effG st) (rawBidSet st) (j / st.slotsPerRec) = 0)) ∧
  (∀ j, a.compEnd ≤ j → j < a.activeEnd → (a.bias j).isSome = true)

private theorem card_unmasked_comp (st : RaggedState) (a : Arena) (hsync : SyncedArena st a) :
    ((Finset.range a.compEnd).filter (fun j => (a.bias j).isSome)).card =
      st.slotsPerRec * (visibleParents st).card := by
  obtain ⟨hs, hcomp, _, hcbias, _⟩ := hsync
  have h1 :
      (Finset.range a.compEnd).filter (fun j => (a.bias j).isSome) =
        (Finset.range (nFullParents st * st.slotsPerRec)).filter
          (fun j => rawCount (effG st) (rawBidSet st) (j / st.slotsPerRec) = 0) := by
    rw [hcomp]
    ext j
    simp only [Finset.mem_filter, Finset.mem_range]
    constructor
    · rintro ⟨hj, hb⟩
      have := hcbias j (by omega)
      rw [hb] at this
      exact ⟨hj, by simpa using this.symm⟩
    · rintro ⟨hj, h0⟩
      have := hcbias j (by omega)
      exact ⟨hj, by rw [this]; simp [h0]⟩
  rw [h1, range_eq_biUnion_Ico (nFullParents st) st.slotsPerRec, Finset.filter_biUnion,
    Finset.card_biUnion]
  · calc ∑ pid ∈ Finset.range (nFullParents st),
            ((Finset.Ico (pid * st.slotsPerRec) ((pid + 1) * st.slotsPerRec)).filter
              (fun j => rawCount (effG st) (rawBidSet st) (j / st.slotsPerRec) = 0)).card
        = ∑ pid ∈ Finset.range (nFullParents st),
            if rawCount (effG st) (rawBidSet st) pid = 0 then st.slotsPerRec else 0 := by
          refine Finset.sum_congr rfl fun pid _ => ?_
          have hconst : ∀ j ∈ Finset.Ico (pid * st.slotsPerRec) ((pid + 1) * st.slotsPerRec),
              j / st.slotsPerRec = pid := fun j hj =>
            (mem_slotsOfBlock_iff st.slotsPerRec pid j hs).1 (by simpa [slotsOfBlock] using hj)
          by_cases h0 : rawCount (effG st) (rawBidSet st) pid = 0
          · rw [ite_eq_left h0]
            have hfilt :
                (Finset.Ico (pid * st.slotsPerRec) ((pid + 1) * st.slotsPerRec)).filter
                  (fun j => rawCount (effG st) (rawBidSet st) (j / st.slotsPerRec) = 0) =
                Finset.Ico (pid * st.slotsPerRec) ((pid + 1) * st.slotsPerRec) := by
              rw [Finset.filter_eq_self]
              intro j hj; rw [hconst j hj]; exact h0
            rw [hfilt, Nat.card_Ico, Nat.succ_mul]; omega
          · rw [ite_eq_right h0]
            have hfilt :
                (Finset.Ico (pid * st.slotsPerRec) ((pid + 1) * st.slotsPerRec)).filter
                  (fun j => rawCount (effG st) (rawBidSet st) (j / st.slotsPerRec) = 0) = ∅ := by
              rw [Finset.filter_eq_empty_iff]
              intro j hj; rw [hconst j hj]; exact h0
            rw [hfilt, Finset.card_empty]
      _ = ∑ _pid ∈ visibleParents st, st.slotsPerRec := by
          rw [← Finset.sum_filter]; rfl
      _ = st.slotsPerRec * (visibleParents st).card := by
          simp [Finset.sum_const, smul_eq_mul, Nat.mul_comm]
  · intro x _ y _ hne
    exact Disjoint.mono (Finset.filter_subset _ _) (Finset.filter_subset _ _)
      (slotsOfBlock_disjoint st.slotsPerRec x y hne)

/-- LX-RKV-RES-1: In a synced arena, `residentSlotCount` equals the number of unmasked slots in
`[0, activeEnd)`, and physical occupancy satisfies `activeEnd = residentSlotCount + s * |touchedParents|`. -/
def LX_RKV_RES_1_stmt : Prop :=
  ∀ (st : RaggedState) (a : Arena), SyncedArena st a →
    residentSlotCount st = ((Finset.range a.activeEnd).filter (fun j => (a.bias j).isSome)).card ∧
    a.activeEnd = residentSlotCount st + st.slotsPerRec * (touchedParents st).card

theorem LX_RKV_RES_1 : LX_RKV_RES_1_stmt := by
  intro st a hsync
  have ⟨_, hcomp, hact, _, habias⟩ := hsync
  have hpart_cards :
      (visibleParents st).card + (residualParents st).card + (fullRawParents st).card =
        nFullParents st := by
    have hu :
        Finset.range (nFullParents st) =
          (visibleParents st ∪ residualParents st) ∪ fullRawParents st := by
      ext pid
      simp only [Finset.mem_union, visibleParents, residualParents, fullRawParents,
        Finset.mem_filter, Finset.mem_range]
      constructor
      · intro hp
        have hle : rawCount (effG st) (rawBidSet st) pid ≤ effG st := by
          have := rawCount_add_coldInParent (effG st) (rawBidSet st) pid; omega
        by_cases h0 : rawCount (effG st) (rawBidSet st) pid = 0
        · exact Or.inl (Or.inl ⟨hp, h0⟩)
        · by_cases htop : rawCount (effG st) (rawBidSet st) pid = effG st
          · exact Or.inr ⟨hp, htop⟩
          · exact Or.inl (Or.inr ⟨hp, by omega, by omega⟩)
      · rintro ((⟨hp, _⟩ | ⟨hp, _⟩) | ⟨hp, _⟩) <;> exact hp
    have hd1 : Disjoint (visibleParents st) (residualParents st) := by
      rw [Finset.disjoint_left]; intro pid h1 h2
      simp only [visibleParents, residualParents, Finset.mem_filter] at h1 h2; omega
    have hd2 : Disjoint (visibleParents st ∪ residualParents st) (fullRawParents st) := by
      have hG : 0 < effG st := Nat.lt_of_lt_of_le Nat.zero_lt_one (Nat.le_max_left 1 st.groupSize)
      rw [Finset.disjoint_left]; intro pid h1 h2
      simp only [Finset.mem_union, visibleParents, residualParents, fullRawParents,
        Finset.mem_filter] at h1 h2
      rcases h1 with h1 | h1 <;> omega
    have hc := congr_arg Finset.card hu
    rw [Finset.card_range, Finset.card_union_of_disjoint hd2, Finset.card_union_of_disjoint hd1] at hc
    exact hc.symm
  have htouch : (visibleParents st).card + (touchedParents st).card = nFullParents st := by
    have h1 := Finset.card_filter_add_card_filter_not
      (s := Finset.range (nFullParents st))
      (p := fun pid => rawCount (effG st) (rawBidSet st) pid = 0)
    have h2 : (Finset.range (nFullParents st)).filter
        (fun pid => ¬ rawCount (effG st) (rawBidSet st) pid = 0) = touchedParents st := by
      ext pid
      simp only [touchedParents, Finset.mem_filter]
      constructor <;> (rintro ⟨ha, hb⟩; exact ⟨ha, by omega⟩)
    rw [h2, Finset.card_range] at h1
    exact h1
  have hres_eq :
      residentSlotCount st = st.slotsPerRec * (visibleParents st).card + syncedActiveRegionLen st := by
    unfold residentSlotCount syncedActiveRegionLen
    have hsub : nFullParents st - (fullRawParents st).card =
        (visibleParents st).card + (residualParents st).card := by omega
    rw [hsub]
    ring
  have hsplit : Finset.range a.activeEnd = Finset.range a.compEnd ∪ Finset.Ico a.compEnd a.activeEnd := by
    ext j; simp only [Finset.mem_union, Finset.mem_range, Finset.mem_Ico]; omega
  have hdisj : Disjoint (Finset.range a.compEnd) (Finset.Ico a.compEnd a.activeEnd) := by
    rw [Finset.disjoint_left]; intro j h1 h2
    simp only [Finset.mem_range, Finset.mem_Ico] at h1 h2; omega
  have hact_unmasked :
      ((Finset.Ico a.compEnd a.activeEnd).filter (fun j => (a.bias j).isSome)).card =
        syncedActiveRegionLen st := by
    have hself :
        (Finset.Ico a.compEnd a.activeEnd).filter (fun j => (a.bias j).isSome) =
          Finset.Ico a.compEnd a.activeEnd := by
      rw [Finset.filter_eq_self]
      intro j hj
      simp only [Finset.mem_Ico] at hj
      exact habias j hj.1 hj.2
    rw [hself, Nat.card_Ico, hact]; omega
  constructor
  · rw [hsplit, Finset.filter_union,
      Finset.card_union_of_disjoint (Disjoint.mono (Finset.filter_subset _ _)
        (Finset.filter_subset _ _) hdisj),
      card_unmasked_comp st a hsync, hact_unmasked, hres_eq]
  · rw [hact, hcomp, hres_eq]
    have : nFullParents st * st.slotsPerRec =
        st.slotsPerRec * (visibleParents st).card + st.slotsPerRec * (touchedParents st).card := by
      rw [← Nat.mul_add, htouch, Nat.mul_comm]
    omega

theorem LX_RKV_RES_1_nonvacuous : ∃ (st : RaggedState) (a : Arena), SyncedArena st a :=
  ⟨{ sinkCap := 4, blockSize := 32, groupSize := 4, slotsPerRec := 2, backing := .bf16,
     sink := [], blocks := [], tail := [], parents := [], totalTokens := 0 },
   { cap := 512, compEnd := 0, activeEnd := 0, bias := fun _ => none, pos := fun _ => 0,
     saved := fun _ => 0 },
   ⟨by decide, by simp [nFullParents],
    by simp [syncedActiveRegionLen, rawBidSet, residualParents, trailingColdLeaves, nFullParents],
    fun _ h => by simp at h, fun _ h1 h2 => by simp at h1 h2⟩⟩

/-! ### Rollback (`LX-RKV-RB-1` main + refute) -/

/-- `rollback_tokens(n)` (`LX-RKV-RB-1`, `ragged_kv.py:977-1036`): subtracts `n` from `totalTokens`
(floored at 0); truncates tail if `n ≤ |tail|`, otherwise walks back over closed blocks, reopening
the partially popped block from `raw_resident` or `raw_backing` (dropping tokens if neither exists),
and truncates `parents` to `⌊nBlocks' / G⌋`. -/
def rollbackTokens (st : RaggedState) (n : ℕ) : RaggedState :=
  let total' := st.totalTokens - n
  if n ≤ st.tail.length then
    { st with tail := st.tail.take (st.tail.length - n), totalTokens := total' }
  else if st.blockSize = 0 then
    { st with tail := [], totalTokens := total' }
  else
    let rem := n - st.tail.length
    let nFullPop := rem / st.blockSize
    let partialRem := rem % st.blockSize
    let (blocks', tail') :=
      if partialRem = 0 then
        (st.blocks.take (st.blocks.length - nFullPop), [])
      else
        let popCnt := nFullPop + 1
        let kept := st.blocks.take (st.blocks.length - popCnt)
        let reopenedTail :=
          if popCnt ≤ st.blocks.length then
            match st.blocks[st.blocks.length - popCnt]? with
            | some blk =>
              if blk.hasResident || blk.hasBacking then blk.tokens.take (st.blockSize - partialRem)
              else []
            | none => []
          else []
        (kept, reopenedTail)
    let parents' :=
      if st.groupSize ≤ 1 then st.parents
      else st.parents.take (blocks'.length / st.groupSize)
    { st with blocks := blocks', tail := tail', parents := parents', totalTokens := total' }

/-- LX-RKV-RB-1 (main): When the sink is full (`|sink| = S`), rolling back `toks.length` tokens
after `appendKV st toks` restores the exact `sink`, `blocks`, `tail`, and `totalTokens` (since every
popped block was newly closed as `raw_resident`). -/
def LX_RKV_RB_1_stmt : Prop :=
  ∀ (st : RaggedState) (toks : List Tok),
    st.PartitionInv → st.sink.length = st.sinkCap →
    let st1 := (appendKV st toks).1
    let st2 := rollbackTokens st1 toks.length
    st2.sink = st.sink ∧ st2.blocks = st.blocks ∧ st2.tail = st.tail ∧
      st2.totalTokens = st.totalTokens

theorem LX_RKV_RB_1 : LX_RKV_RB_1_stmt := by
  intro st toks hpart hsinkFull
  obtain ⟨hC, _, _, htail, _, _⟩ := hpart
  have hC0 : st.blockSize ≠ 0 := Nat.ne_of_gt hC
  have hneed : st.sinkCap - st.sink.length = 0 := by omega
  set tailAll := st.tail ++ toks
  set nFull := tailAll.length / st.blockSize
  set newBlocks : List ClosedBlock := (List.range nFull).map fun j =>
    { tokens := (tailAll.drop (j * st.blockSize)).take st.blockSize
      isRaw := true
      hasResident := true
      hasBacking := (st.backing != .none) }
  set tail1 := tailAll.drop (nFull * st.blockSize)
  set s1 : RaggedState :=
    { st with
      sink := st.sink
      blocks := st.blocks ++ newBlocks
      tail := tail1
      totalTokens := st.totalTokens + toks.length }
  have hst1_raw : (appendKV st toks).1 = flushParents s1 := by
    simp only [appendKV, hneed, List.take_zero, List.append_nil, List.drop_zero, hC0, ↓reduceIte,
      s1, nFull, newBlocks, tail1, tailAll]
  have hf := flushParents_fields s1
  dsimp only
  rw [hst1_raw]
  unfold rollbackTokens
  rw [hf.1, hf.2.2.1, hf.2.2.2.1, hf.2.2.2.2.1, hf.2.2.2.2.2]
  dsimp only [s1]
  have htail1_len : tail1.length = tailAll.length - nFull * st.blockSize := List.length_drop
  have hta_len : tailAll.length = st.tail.length + toks.length := List.length_append
  have hmul_le : nFull * st.blockSize ≤ tailAll.length := Nat.div_mul_le_self tailAll.length st.blockSize
  have hdiv_eq : nFull * st.blockSize + tail1.length = st.tail.length + toks.length := by omega
  by_cases hle : toks.length ≤ tail1.length
  · rw [ite_eq_left hle]
    have hn0 : nFull = 0 := by
      by_contra hne
      have h1 : 1 ≤ nFull := Nat.pos_of_ne_zero hne
      have h2 : st.blockSize ≤ nFull * st.blockSize := Nat.le_mul_of_pos_left _ h1
      omega
    have hnb : newBlocks = [] := by simp [newBlocks, hn0]
    have ht1 : tail1 = st.tail ++ toks := by simp [tail1, hn0, tailAll]
    refine ⟨rfl, by simp [hnb], ?_, Nat.add_sub_cancel _ _⟩
    dsimp only
    rw [ht1, List.length_append, Nat.add_sub_cancel, List.take_left]
  · rw [ite_eq_right hle, ite_eq_right hC0]
    have hn_pos : 1 ≤ nFull := by
      rcases Nat.eq_zero_or_pos nFull with hn0 | hpos
      · rw [hn0, Nat.zero_mul, Nat.zero_add] at hdiv_eq
        omega
      · exact hpos
    have hrem : toks.length - tail1.length = nFull * st.blockSize - st.tail.length := by omega
    by_cases hst_tail0 : st.tail.length = 0
    · have hst_nil : st.tail = [] := List.eq_nil_of_length_eq_zero hst_tail0
      have hrem_eq : toks.length - tail1.length = nFull * st.blockSize := by omega
      have hdiv : (toks.length - tail1.length) / st.blockSize = nFull := by
        rw [hrem_eq, Nat.mul_div_cancel _ hC]
      have hmod : (toks.length - tail1.length) % st.blockSize = 0 := by
        rw [hrem_eq, Nat.mul_mod_left]
      dsimp only
      rw [hdiv, hmod, ite_eq_left rfl]
      have hlen_nb : newBlocks.length = nFull := by simp [newBlocks]
      refine ⟨rfl, ?_, hst_nil.symm, Nat.add_sub_cancel _ _⟩
      dsimp only
      rw [List.length_append, hlen_nb, Nat.add_sub_cancel, List.take_left]
    · have hst_pos : 0 < st.tail.length := Nat.pos_of_ne_zero hst_tail0
      have hdecomp : nFull * st.blockSize = (nFull - 1) * st.blockSize + st.blockSize := by
        cases hnf : nFull with
        | zero => omega
        | succ k => simp [Nat.succ_mul]
      have hrem_eq : toks.length - tail1.length =
          (nFull - 1) * st.blockSize + (st.blockSize - st.tail.length) := by omega
      have hsub_lt : st.blockSize - st.tail.length < st.blockSize := by omega
      have hdiv : (toks.length - tail1.length) / st.blockSize = nFull - 1 := by
        rw [hrem_eq, Nat.add_comm, Nat.add_mul_div_right _ _ hC, Nat.div_eq_of_lt hsub_lt,
          Nat.zero_add]
      have hmod : (toks.length - tail1.length) % st.blockSize = st.blockSize - st.tail.length := by
        rw [hrem_eq, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hsub_lt]
      have hsub_ne : st.blockSize - st.tail.length ≠ 0 := by omega
      dsimp only
      rw [hdiv, hmod, ite_eq_right hsub_ne]
      have hpop : nFull - 1 + 1 = nFull := by omega
      have hlen_nb : newBlocks.length = nFull := by simp [newBlocks]
      have hlen_app : (st.blocks ++ newBlocks).length = st.blocks.length + nFull := by
        rw [List.length_append, hlen_nb]
      have hsub_idx : (st.blocks ++ newBlocks).length - nFull = st.blocks.length := by omega
      have hget : (st.blocks ++ newBlocks)[st.blocks.length]? =
          some { tokens := tailAll.take st.blockSize, isRaw := true, hasResident := true,
                 hasBacking := (st.backing != .none) } := by
        rw [List.getElem?_append_right (le_refl _), Nat.sub_self]
        simp [newBlocks, List.getElem?_map, List.getElem?_range (show 0 < nFull by omega)]
      refine ⟨rfl, ?_, ?_, Nat.add_sub_cancel _ _⟩
      · dsimp only
        rw [hpop, hsub_idx, List.take_left]
      · dsimp only
        rw [hpop, ite_eq_left (by omega), hsub_idx, hget]
        simp only [Bool.true_or, ↓reduceIte]
        have hlen_back : st.blockSize - (st.blockSize - st.tail.length) = st.tail.length := by omega
        rw [hlen_back, List.take_take, Nat.min_eq_left (by omega)]
        exact List.take_left

theorem LX_RKV_RB_1_nonvacuous :
    ∃ (st : RaggedState) (_ : List Tok), st.PartitionInv ∧ st.sink.length = st.sinkCap :=
  ⟨{ sinkCap := 0, blockSize := 4, groupSize := 1, slotsPerRec := 1, backing := .bf16,
     sink := [], blocks := [], tail := [], parents := [], totalTokens := 0 }, [],
   ⟨⟨by decide, by decide, fun h => by simp at h, by decide,
     fun _ h => absurd h (List.not_mem_nil), by decide⟩, rfl⟩⟩

/-- LX-RKV-RB-1 (refuted claim): `rollbackTokens` unconditionally preserves `PartitionInv` even
when a reopened block was demoted with `backing = .none`. -/
def LX_RKV_RB_1_refute_stmt : Prop :=
  ∀ (st : RaggedState) (n : ℕ),
    st.PartitionInv → n ≤ st.blocks.length * st.blockSize + st.tail.length →
    (rollbackTokens st n).PartitionInv

theorem LX_RKV_RB_1_refute : ¬ LX_RKV_RB_1_refute_stmt := by
  intro h
  let st0 : RaggedState :=
    { sinkCap := 0, blockSize := 4, groupSize := 1, slotsPerRec := 1, backing := .none,
      sink := [],
      blocks := [{ tokens := [1, 2, 3, 4], isRaw := false, hasResident := false, hasBacking := false }],
      tail := [], parents := [], totalTokens := 4 }
  have hpart0 : st0.PartitionInv :=
    ⟨by decide, by decide, fun h0 => by simp [st0] at h0, by decide,
     fun b hb => by simp [st0] at hb; subst hb; rfl, by decide⟩
  have hrb := h st0 1 hpart0 (by decide)
  have htot := hrb.2.2.2.2.2
  simp [rollbackTokens, st0] at htot

/-! ### Rebalance (`LX-RKV-REBAL-1`) -/

/-- `per_layer_k = max(1, round(B0 / n_active))` using Python's round-half-to-even
(`LX-RKV-REBAL-1`, `ragged_kv.py:2270-2285`). -/
def perLayerK (B0 : ℚ) (nActive : ℕ) : ℕ :=
  let denom : ℚ := (max 1 nActive : ℕ)
  max 1 (Int.toNat (Lux.Exec.Float.roundTiesEvenInt (B0 / denom)))

/-- Single-layer dispersed-quota rebalance transition given precomputed block scores
(`LX-RKV-REBAL-1`, `ragged_kv.py:2110-2359`). -/
def rebalanceLayer (sm : LayerSM) (scores : List ℚ) (recentStart k : ℕ) (depthOk : Bool) :
    LayerSM × List ℕ :=
  if !depthOk || sm.backing == .none || recentStart == 0 then (sm, [])
  else
    let elig := min recentStart (min sm.blocks.length scores.length)
    let scoreOf : ℕ → ℚ := fun bid => scores.getD bid 0
    let selected := Lux.Exec.Select.topk (Lux.Exec.Select.descBy scoreOf) elig k
    let sm1 := (List.range elig).foldl (fun acc bid =>
      if selected.contains bid then acc
      else (acc.demoteToTier2 bid false).1) sm
    selected.foldl (fun (acc, prom) bid =>
      let (acc', ok) := acc.promoteToRaw bid false
      if ok then (acc', prom ++ [bid]) else (acc', prom)) (sm1, [])

/-- Multi-layer `rebalance_global_budget` over a list of `(layer, scores, depthOk)` tuples. -/
def rebalanceGlobal (B0 : ℚ) (recentBlocks : ℕ) (layers : List (LayerSM × List ℚ × Bool)) :
    List (LayerSM × List ℕ) :=
  let nActive := layers.countP fun (sm, _, ok) => ok && (sm.backing != .none)
  let k := perLayerK B0 nActive
  layers.map fun (sm, scores, depthOk) =>
    let recentStart := sm.blocks.length - recentBlocks
    rebalanceLayer sm scores recentStart k depthOk

/-! ## Registry (18 obligation rows) -/

open Lux.Registry in
def registry : List Entry := [
  { id := "LX-SG-1", decl := ``LX_SG_1, stmt? := ``LX_SG_1_stmt, status := .proved,
    source := "torch_core/semigroup_compactor.py:101-189, 233-311",
    note := "Proves effective-key invariance over parent center p_P, dual-slot mass G*C, and associativity of the weighted-mean semigroup (m, E)." },
  { id := "LX-SG-2", decl := ``toArenaSlots, status := .exec,
    source := "torch_core/semigroup_compactor.py:192-230",
    note := "parent_to_arena_slots emitting 1 or 2 slots with effKey, v, log(max(m, 1e-9)) + tau2, and endPos." },
  { id := "LX-RKV-ARENA-1", decl := ``LX_RKV_ARENA_1, stmt? := ``LX_RKV_ARENA_1_stmt, status := .proved,
    source := "torch_core/ragged_kv.py:95-176, 178-201, 217-237, 253-309",
    note := "Arena bounds compEnd <= activeEnd <= cap, trailing mask, disjoint slot ranges, 256-aligned growCap, and WF preservation." },
  { id := "LX-RKV-ARENA-2", decl := ``LX_RKV_ARENA_2, stmt? := ``LX_RKV_ARENA_2_stmt, status := .proved,
    source := "torch_core/ragged_kv.py:178-215, 702-890, 1058-1111",
    note := "MaskInv preserved across appendCompressedMasked, promote/demote syncSlotMask, and truncateCompressed in leaf and semigroup modes." },
  { id := "LX-RKV-SM-1", decl := ``LX_RKV_SM_1, stmt? := ``LX_RKV_SM_1_stmt, status := .proved,
    source := "torch_core/ragged_kv.py:387-700, 970-975, 1038-1111",
    note := "Closed-block lifecycle invariants raw_iff_resident and compressed_total preserved by closeBlock, demoteOld, promoteToRaw, and demoteToTier2." },
  { id := "LX-RKV-SM-2", decl := ``LX_RKV_SM_2, stmt? := ``LX_RKV_SM_2_stmt, status := .refuted,
    source := "torch_core/ragged_kv.py:1049, 1075, 1089-1092, 1586-1606; retrofit/hf_proxy.py:600-601",
    note := "Refutes TTL demotion on CUDA: empty comp_attn keeps step = 0 forever, so step - 0 < ttl blocks non-force demotion." },
  { id := "UNT-TORCH-BREAKER", decl := ``UNT_TORCH_BREAKER, stmt? := ``UNT_TORCH_BREAKER_stmt, status := .refuted,
    source := "retrofit/config.py:211-214; torch_core/ragged_kv.py:1038-1111, 1586-1606",
    note := "Refutes that the torch-path hysteresis TTL (16) and breaker (0.45 x 3) advance or expire on CUDA inference (comp_attn = [])." },
  { id := "LX-RKV-APPEND-1", decl := ``appendKV, status := .exec,
    source := "torch_core/ragged_kv.py:387-436, 437-510, 589-700",
    note := "append_kv state transition filling sink, closing full blocks as RAW, flushing semigroup parents, and retaining tail." },
  { id := "LX-RKV-APPEND-1", role := "prove", decl := ``LX_RKV_APPEND_1_prove,
    stmt? := ``LX_RKV_APPEND_1_prove_stmt, nonvacuous? := ``LX_RKV_APPEND_1_prove_nonvacuous,
    status := .proved,
    source := "torch_core/ragged_kv.py:387-700",
    note := "Proves appendKV preserves PartitionInv (sink + C * blocks + tail = totalTokens) and adds toks.length." },
  { id := "LX-RKV-APPEND-2", decl := ``LX_RKV_APPEND_2, stmt? := ``LX_RKV_APPEND_2_stmt, status := .refuted,
    source := "torch_core/ragged_kv.py:449-454, 538, 546, 629",
    note := "Counterexample B = 2, n_full = 3, b = 1, j = 0: b-major index 3 != j-major index 1." },
  { id := "LX-RKV-SEMI-1", decl := ``flushParents, status := .exec,
    source := "torch_core/ragged_kv.py:702-876, 1022-1031",
    note := "_flush_semigroup_parents; flushParents_len proves parents.length = blocks.length / G." },
  { id := "LX-RKV-SEMI-2", decl := ``LX_RKV_SEMI_2, stmt? := ``LX_RKV_SEMI_2_stmt,
    nonvacuous? := ``LX_RKV_SEMI_2_nonvacuous, status := .proved,
    source := "torch_core/ragged_kv.py:892-968, 1157-1183, 1230-1302",
    note := "Exact token-mass conservation over R across sink, tail, RAW blocks, visible parents, residual recomposition, and trailing cold leaves." },
  { id := "LX-RKV-RES-1", decl := ``LX_RKV_RES_1, stmt? := ``LX_RKV_RES_1_stmt,
    nonvacuous? := ``LX_RKV_RES_1_nonvacuous, status := .proved,
    source := "torch_core/ragged_kv.py:1113-1134",
    note := "Proves residentSlotCount = unmasked slots in [0, activeEnd) and physical occupancy activeEnd = residentSlotCount + s * |touchedParents|." },
  { id := "LX-RKV-BRK-1", decl := ``breakerStep, status := .exec,
    source := "torch_core/ragged_kv.py:1586-1606",
    note := "step_circuit_breaker streak update, reset, and promotion list transition." },
  { id := "LX-RKV-REBAL-1", decl := ``rebalanceGlobal, status := .exec,
    source := "torch_core/ragged_kv.py:2110-2359; core/water_filling.py:224-284",
    note := "perLayerK (RNE via roundTiesEvenInt) and score-driven dispersed-quota rebalanceLayer / rebalanceGlobal." },
  { id := "LX-RKV-RB-1", decl := ``LX_RKV_RB_1, stmt? := ``LX_RKV_RB_1_stmt,
    nonvacuous? := ``LX_RKV_RB_1_nonvacuous, status := .proved,
    source := "torch_core/ragged_kv.py:977-1036",
    note := "Exact round-trip rollback after appendKV when sink is full (all popped blocks are raw_resident)." },
  { id := "LX-RKV-RB-1", role := "refute", decl := ``LX_RKV_RB_1_refute,
    stmt? := ``LX_RKV_RB_1_refute_stmt, status := .refuted,
    source := "torch_core/ragged_kv.py:977-1036",
    note := "Counterexample: popping a cold block with backing = none drops its tokens while decrementing totalTokens, breaking PartitionInv." },
  { id := "LX-RKV-BACK-1", decl := ``layerBacking, status := .exec,
    source := "torch_core/ragged_kv.py:51-84, 331-332, 459-509, 1058-1069, 2021-2024, 2050",
    note := "Backing enum, depth-gated layerBacking, materializeBacking, and none_unpromotable." }
]

end Lux.Spec.Ragged

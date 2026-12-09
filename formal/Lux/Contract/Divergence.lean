import Lux.Contract.Schema

/-!
# Python divergences (`Lux.Contract.Divergence`)

Core only. Parent spec 2026-12-08-lean-formalization §4.2 3 (decision B: `.python` and `.fixed`
variants, `.fixed` is the Rust canon) and map D2 / D8 / D9 / D13 for the v0.8 entries; R0-A
(`obligations/source/v09_inventory.json`, its `open_questions`) for the v0.9 entries.

- `DivId` closes the list of places where Python v0.9.0 differs from the fixed spec.
- An Exec function with a divergence takes `fixes : Fixes`; `fixed` switches every fix on and
  `python` every fix off. `gen-vectors` computes a case's `divergence` list by evaluating
  `onlyPython d` for each `d` and keeping the `d` whose output differs from `out_fixed` (beyond the
  family tolerance for FV families); nobody writes it by hand.
- `info d` records the map / inventory ids, the decision, the Exec function(s) that will carry the
  branch (planned names until those modules exist), the vector families, and whether the Python
  behaviour is observable on CPU. Entries with `cpuObservable = false` are exempt from the
  "one diverging case per DivId" rule of `Lux.Contract.Schema`.
-/

namespace Lux.Contract.Divergence

open Lux.Contract.Schema (Family)

inductive DivId where
  -- v0.8 (map D2, D8, D9)
  | semScoreSign | sealBidRange | refreshOverrun | budgetFloor | appendBatch | eosInAccepted
  | contiguity | gateRerounding | cudaClock
  -- v0.9 boundary defects found in R0-A
  | v09ParentBeamDup | v09MtpZeroCommit | v09TopKInvalid | v09NonMonotonicPos
  deriving DecidableEq, Repr, Inhabited

def DivId.all : List DivId :=
  [.semScoreSign, .sealBidRange, .refreshOverrun, .budgetFloor, .appendBatch, .eosInAccepted,
   .contiguity, .gateRerounding, .cudaClock,
   .v09ParentBeamDup, .v09MtpZeroCommit, .v09TopKInvalid, .v09NonMonotonicPos]

/-- The JSON tag of a divergence (its constructor name). -/
def DivId.tag : DivId → String
  | .semScoreSign => "semScoreSign" | .sealBidRange => "sealBidRange"
  | .refreshOverrun => "refreshOverrun" | .budgetFloor => "budgetFloor"
  | .appendBatch => "appendBatch" | .eosInAccepted => "eosInAccepted"
  | .contiguity => "contiguity" | .gateRerounding => "gateRerounding" | .cudaClock => "cudaClock"
  | .v09ParentBeamDup => "v09ParentBeamDup" | .v09MtpZeroCommit => "v09MtpZeroCommit"
  | .v09TopKInvalid => "v09TopKInvalid" | .v09NonMonotonicPos => "v09NonMonotonicPos"

def DivId.ofTag? (s : String) : Option DivId := DivId.all.find? (·.tag == s)

/-- Which divergences an Exec function corrects (`true` = fixed behaviour). -/
abbrev Fixes := DivId → Bool

/-- The fixed spec, the Rust canon. -/
def fixed : Fixes := fun _ => true

/-- Python v0.9.0 as observed on CPU. -/
def python : Fixes := fun _ => false

/-- The fixed spec with only `d` switched to the Python behaviour. -/
def onlyPython (d : DivId) : Fixes := fun d' => d' != d

structure Info where
  /-- Map (v0.8) or inventory (v0.9) ids. -/
  ids : List String
  /-- Map decision or open question that settles the fixed behaviour. -/
  decision : String
  /-- Exec function(s) carrying the branch (planned names until the module exists). -/
  execFns : List String
  families : List Family
  /-- `false`: the Python difference does not show on CPU; exempt from the branch-case rule. -/
  cpuObservable : Bool := true
  /-- Python v0.9.0 behaviour. -/
  python : String
  /-- `.fixed` behaviour. -/
  fixed : String
  deriving Repr

def info : DivId → Info
  | .semScoreSign =>
    { ids := ["LX-RKV-SEM-1"], decision := "D2", families := [.rope],
      execFns := ["Lux.Exec.Ragged.semScore"],
      python := "tc/ragged_kv.py:1498-1584 rotates the query by R(t - p̄)",
      fixed := "rotates by R(p̄ - t), consistent with the attention logits" }
  | .sealBidRange =>
    { ids := ["BE-PACK-1"], decision := "D2", families := [.engram],
      execFns := ["Lux.Exec.Engram.Hash.pack"],
      python := "core/byte_engram.py:131-141 packs bid >= 2^24 into the 24-bit field (aliasing)",
      fixed := "rejects bid >= 2^24" }
  | .refreshOverrun =>
    { ids := ["LX-ER-REFRESH-1"], decision := "D2", families := [.refresh],
      execFns := ["Lux.Exec.Select.buildRefresh"],
      python := "tc/evidence_refresh.py:141-242 can exceed max_refresh_tokens (budget 4 gives 6)",
      fixed := "never exceeds max_refresh_tokens" }
  | .budgetFloor =>
    { ids := ["LX-ER-BUDGET-1"], decision := "D2", families := [.budget],
      execFns := ["Lux.Exec.Select.elasticBudget"],
      python := "tc/evidence_refresh.py:278-304 floors s_free at 256, above s_max (100 gives 256)",
      fixed := "s_free never exceeds s_max - n_cold - W clipped at 0" }
  | .appendBatch =>
    { ids := ["LX-RKV-APPEND-2"], decision := "D2, D13", families := [.rkv],
      execFns := ["Lux.Exec.Ragged.append"],
      python := "tc/ragged_kv.py:449-454 mixes b-major and j-major leaf indices when B > 1",
      fixed := "B = 1 only; B != 1 is rejected (batch decode = copies of one context)" }
  | .eosInAccepted =>
    { ids := ["LX-RT-SPEC-13"], decision := "D2, D14", families := [.decode],
      execFns := ["Lux.Exec.Decode.step"],
      python := "eng/runtime.py:247-282 does not check the accepted draft tokens for EOS",
      fixed := "stops at the first EOS among the accepted tokens" }
  | .contiguity =>
    { ids := ["LX-ADP-5"], decision := "D2", families := [.rkv],
      execFns := ["Lux.Exec.Ragged.compressShift"],
      python := "tc/ragged_kv.py:437-458 assumes contiguous positions without checking",
      fixed := "checks contiguity and rejects a non-contiguous block" }
  | .gateRerounding =>
    { ids := ["LX-RKV-GATE-1"], decision := "D9", families := [.rkv],
      execFns := ["Lux.Exec.Ragged.applyGate"],
      python := "tc/ragged_kv.py:1136-1155 folds the gate into the bias with bf16 re-rounding; \
        slots appended later get no gate",
      fixed := "keeps the gate separate and applies it uniformly, without bf16 re-rounding" }
  | .cudaClock =>
    { ids := ["LX-RKV-SM-2"], decision := "D8", families := [.rkv],
      execFns := ["Lux.Exec.Ragged.tick"], cpuObservable := false,
      python := "on CUDA _step stays 0, so breaker promotions never expire (CPU advances it)",
      fixed := "explicit clock advanced once per decode step" }
  | .v09ParentBeamDup =>
    { ids := ["V09-SG-8", "V09-UB-8"], decision := "v09 open question 1",
      families := [.v09Sg, .v09Ub],
      execFns := ["Lux.Exec.PhotonSemigroup.route", "Lux.Exec.UpperBound.route"],
      python := "parent_beam / top_parents <= 1 lets stage-1 routing return a leaf twice \
        (raw block counted twice)",
      fixed := "rejects parent_beam / top_parents < 2 with a typed error (proposed)" }
  | .v09MtpZeroCommit =>
    { ids := ["V09-MTP-2"], decision := "v09 open question 2", families := [.v09Mtp],
      execFns := ["Lux.Exec.Mtp.propose"],
      python := "propose_k_tokens(k = 0, commit_step0 = True) increments kv_len without writing \
        a slot and can exceed kv_cap",
      fixed := "rejects k = 0 with a typed error (proposed)" }
  | .v09TopKInvalid =>
    { ids := ["V09-SG-9", "V09-UB-9"], decision := "v09 open question 4",
      families := [.v09Sg, .v09Ub],
      execFns := ["Lux.Exec.PhotonSemigroup.route", "Lux.Exec.UpperBound.route"],
      python := "top_k_blocks < 0 (PhotonSemigroup) and top_k_pages = 0 (UpperBound) raise \
        IndexError in _accum",
      fixed := "typed error outcome, compared as an error class in the vectors (proposed)" }
  | .v09NonMonotonicPos =>
    { ids := ["V09-SG-11", "V09-UB-10"], decision := "v09 open question 3",
      families := [.v09Sg, .v09Ub],
      execFns := ["Lux.Exec.PhotonSemigroup.causalMask", "Lux.Exec.UpperBound.causalMask"],
      python := "block and tile masks use the last position as the maximum, leaking a future \
        token when positions are not non-decreasing",
      fixed := "checks non-decreasing positions and rejects others with a typed error (proposed)" }

theorem fixed_apply (d : DivId) : fixed d = true := rfl
theorem python_apply (d : DivId) : python d = false := rfl
theorem onlyPython_self (d : DivId) : onlyPython d d = false := by cases d <;> decide
theorem onlyPython_other {d d' : DivId} (h : d' ≠ d) : onlyPython d d' = true := by
  simp [onlyPython, h]

theorem all_complete (d : DivId) : d ∈ DivId.all := by cases d <;> decide
theorem all_length : DivId.all.length = 13 := rfl
theorem tag_roundtrip (d : DivId) : DivId.ofTag? d.tag = some d := by cases d <;> decide

/-- Every divergence names at least one vector family and one Exec function. -/
theorem info_nonempty (d : DivId) : (info d).families ≠ [] ∧ (info d).execFns ≠ [] := by
  cases d <;> decide

/-- Only `cudaClock` is exempt from the CPU branch-case rule. -/
theorem cpuObservable_iff (d : DivId) : (info d).cpuObservable = false ↔ d = .cudaClock := by
  cases d <;> decide

end Lux.Contract.Divergence

import Lean

/-!
# Registry types

Every formalized paper item is recorded as an `Entry`. Each paper module defines its own
`registry : List Photon.Registry.Entry` in its namespace; `Photon.Registry` concatenates them and
`Photon.Check` validates the result against the frozen obligation table at build time.

Owned by the integrator. Paper modules only construct values of these types.
-/

namespace Photon.Registry

/-- What the obligation table asks for, copied from the frozen survey inventory. -/
inductive Obligation where
  | prove | refute | execSpec | interfaceOnly | empirical | outOfScope
  deriving DecidableEq, Repr, Inhabited

/-- What the formalization delivers for one (id, role) row. -/
inductive Status where
  /-- A theorem whose type is defeq to `<decl>_stmt`. -/
  | proved
  /-- A theorem whose type is defeq to `¬ <decl>_stmt`. -/
  | refuted
  /-- A computable definition (exact arithmetic or data structure) mirroring the paper. -/
  | exec
  /-- An abstract interface (structure / function type) with no further content to prove. -/
  | interface
  /-- An empirical paper value recorded with its source; no theorem. -/
  | recorded
  /-- Deliberately not formalized; `note` gives the reason. -/
  | excluded
  /-- Not finished; `<decl>_stmt` states the proposition and `note` gives the reason. -/
  | deferred
  deriving DecidableEq, Repr, Inhabited

structure Entry where
  /-- Inventory id, e.g. `"PH-IDX-1"`. -/
  id : String
  /-- Distinguishes several obligations of one id, e.g. `"main"`, `"partition"`. -/
  role : String := "main"
  /-- The declaration that discharges the row. -/
  decl : Lean.Name
  /-- `<decl>_stmt : Prop`, required for `proved`, `refuted` and `deferred`. -/
  stmt? : Option Lean.Name := none
  /-- `<decl>_nonvacuous`, required when the statement has Prop-typed premises. -/
  nonvacuous? : Option Lean.Name := none
  status : Status
  /-- Paper location: section / equation / page, e.g. `"§2.1.1 Eq.(1), p.3"`. -/
  source : String
  /-- Reason for `deferred` / `excluded`, assumptions marked as inferred, etc. -/
  note : String := ""
  deriving Repr, Inhabited

end Photon.Registry

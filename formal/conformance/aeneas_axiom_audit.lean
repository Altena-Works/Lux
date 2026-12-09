import Aeneas

/-!
R0-B audit (spec 2026-12-08-lux-v10 §3.3 (a), §4 R0): the axioms used by every constant that an
`Aeneas*` module in the import closure of `Aeneas` defines, via `Lean.collectAxioms`.

Run: `lake env lean conformance/aeneas_axiom_audit.lean`. It only reports; the enforcing gate is
`Lux.Check` (a), which rejects any `Lux.*` constant whose axioms leave the allowed set — including
axioms it reaches through Aeneas.
-/

open Lean Elab Command

#eval show CommandElabM Unit from do
  let env ← getEnv
  let allowed : List Name := [``propext, ``Classical.choice, ``Quot.sound]
  let mods := env.header.moduleNames
  let isAeneas (m : Name) : Bool := m.getRoot == `Aeneas || m.getRoot == `AeneasMeta
  let mut total := 0
  let mut declared : Array Name := #[]
  let mut uses : Std.HashMap Name (Array Name) := {}
  for (c, ci) in env.constants.map₁.toList do
    let some idx := env.getModuleIdxFor? c | continue
    unless isAeneas mods[idx.toNat]! do continue
    total := total + 1
    if ci matches .axiomInfo _ then declared := declared.push c
    for a in ← collectAxioms c do
      uses := uses.insert a ((uses.getD a #[]).push c)
  let nMods := (mods.filter isAeneas).size
  let mut lines : Array String := #[
    s!"Aeneas audit: {nMods} modules, {total} constants",
    s!"declared `axiom`s in Aeneas modules: {declared.size} {declared.qsort Name.lt |>.toList}"]
  for (a, cs) in uses.toArray.qsort (fun x y => Name.lt x.1 y.1) do
    let tag := if allowed.contains a then "allowed" else "NOT ALLOWED"
    let shown := (cs.qsort Name.lt).toList.take 12
    lines := lines.push s!"{a} [{tag}]: used by {cs.size} constants{if allowed.contains a then "" else s!", e.g. {shown}"}"
  logInfo (String.intercalate "\n" lines.toList)

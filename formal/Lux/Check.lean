import Lean
import Lux.Registry
import Lux.Registry.Obligations

/-!
# Build-time checks for `Lux`

Implements spec 2026-12-08-lux-v10 §3.3 (a)–(f), after `Photon.Check` (which keeps checking
`Photon.*`). The `run_meta` block at the end runs while this module is elaborated, so any failure is
an error and `lake build` fails. It inspects the Lean environment only; the file-level G3 check
(`conformance/check_aeneas_manifest.py`) is separate.

"Lux constant": a constant defined in a module whose name starts with `Lux` (imported here, plus this
module's own). Modules this module does not import (through `Lux.Registry`) are invisible.

- (a) Every Lux constant depends only on `propext`, `Classical.choice`, `Quot.sound`. Catches
  `sorryAx`, `axiom` declarations and the `_native.*` axioms of `native_decide` / `bv_decide`.
- (b) Every registry entry's `decl` exists; `proved` / `refuted` need a theorem whose type is defeq
  to `stmt` / `¬ stmt`; `stmt?` is required for `proved`, `refuted`, `deferred`.
- (c) Registry ↔ obligation table: known `(id, role)`, allowed status, no duplicates, a note for
  `deferred` / `excluded`, completeness when `requireComplete`, frozen table fingerprint.
- (d) A `proved` entry whose `stmt` unfolds to a ∀-telescope with Prop binders needs
  `nonvacuous? : ∃ (non-Prop binders), H₁ ∧ … ∧ Hₙ` (instance binders count as non-Prop).
- (e) The import closure of every `Lux.Exec.*` / `Lux.Contract.*` module contains no `Mathlib.*`,
  `Aeneas.*`, `AeneasMeta.*` or `Lux.Rust.*` module; no constant of a `Lux.Spec.*`, `Lux.Exec.*`,
  `Lux.Rust.*` or `Lux.Refine.*` module is opaque (includes `partial def`), unsafe,
  `@[implemented_by]` or `@[extern]`.
- (f) No constant of a `Lux.Rust.*` module is an `axiom`, uses `sorryAx`, or mentions `Float`,
  `Float32` or a name with an `F32` / `F64` component; `Lux.Registry.rustModules` equals the set of
  imported `Lux.Rust.*` modules.
- Exemptions: `Lux.Registry.ioDrivers` (only inside `Lux.Contract` modules) from (a) and (e); the
  `I.ctorIdx` / `I.ctorIdx._impl` pair Lean generates for every inductive with several
  constructors from (e).
- Coverage (only when `requireComplete`, as in `Photon.Check`): every `Lux/**/*.lean` module is
  imported here. This lists the directory, so it is only trustworthy on a fresh build (R9).
-/

namespace Lux.Check

open Lean Meta Lux.Registry

/-- `false` during R0–R8; R9 flips it. When `true`, every obligation row must be registered and every
`Lux/**/*.lean` module must be imported here. -/
def requireComplete : Bool := false

/-- `fnv1a64 canonicalObligations`, frozen from the generated table (obligations/lux-decisions.md).
Editing a row of `Lux/Registry/Obligations.lean` (or regenerating it from other sources) changes the
fingerprint and fails the build. -/
def frozenObligationsFingerprint : UInt64 := 0x7FE0AF930E606849

def allowedAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

def obligationTag : Obligation → String
  | .prove => "prove" | .refute => "refute" | .execSpec => "execSpec"
  | .interfaceOnly => "interfaceOnly" | .empirical => "empirical" | .outOfScope => "outOfScope"

def priorityTag : Priority → String
  | .p0 => "P0" | .p1 => "P1" | .t1 => "T1" | .t2 => "T2" | .t3 => "T3" | .nonClaim => "non-claim"

/-- Canonical serialization of the table; must match `canonical` in `gen_lux_obligations.py`. -/
def canonicalObligations : String :=
  String.join (sourceSha256.map (· ++ "\n")) ++
    String.join (obligations.map fun (i, r, o, p) =>
      s!"{i}\t{r}\t{obligationTag o}\t{priorityTag p}\n")

/-- 64-bit FNV-1a over the UTF-8 bytes of `s`. -/
def fnv1a64 (s : String) : UInt64 :=
  s.toUTF8.foldl (fun h b => (h ^^^ b.toUInt64) * 0x100000001B3) 0xCBF29CE484222325

def hex (x : UInt64) : String := "0x" ++ String.ofList (Nat.toDigits 16 x.toNat)

def allowedStatuses : Obligation → List Status
  | .prove => [.proved, .deferred]
  | .refute => [.refuted, .deferred]
  | .execSpec => [.exec, .proved, .deferred]
  | .interfaceOnly => [.interface, .exec, .proved]
  | .empirical => [.recorded, .proved]
  | .outOfScope => [.excluded]

/-- Modules whose constants (e) bans from being opaque, partial, unsafe, implemented_by, extern. -/
def implBanned : List Name := [`Lux.Spec, `Lux.Exec, `Lux.Rust, `Lux.Refine]

/-- Modules whose import closure (e) keeps free of `bannedImport`. -/
def importIsolated : List Name := [`Lux.Exec, `Lux.Contract]

def bannedImport (m : Name) : Bool :=
  [`Mathlib, `Aeneas, `AeneasMeta].contains m.getRoot || (`Lux.Rust).isPrefixOf m

def under (ps : List Name) (m : Name) : Bool := ps.any (·.isPrefixOf m)

/-- Lux constants with their module; this module's own constants get `env.mainModule`. -/
def luxConstants (env : Environment) : Array (ConstantInfo × Name) :=
  env.constants.fold (init := #[]) fun acc n c =>
    match env.getModuleIdxFor? n with
    | some i =>
      let m := env.header.moduleNames[i.toNat]!
      if (`Lux).isPrefixOf m then acc.push (c, m) else acc
    | none => acc.push (c, env.mainModule)

def isIoDriver (n m : Name) : Bool :=
  (`Lux.Contract).isPrefixOf m && ioDrivers.any (·.isPrefixOf n)

/-- Lean itself gives `I.ctorIdx` (an inductive `I` with several constructors)
`@[implemented_by I.ctorIdx._impl]`, an unsafe constructor-tag read
(Lean/Meta/Constructions/CtorIdx.lean). Exactly that generated pair is exempt from (e). -/
def isGeneratedCtorIdx (env : Environment) (n : Name) : Bool :=
  (isCtorIdxCore? env n).isSome && Compiler.getImplementedBy? env n == some (n.str "_impl")

def isFloatName (n : Name) : Bool :=
  (`Float).isPrefixOf n || (`Float32).isPrefixOf n ||
    n.components.any fun s => s == `F32 || s == `F64

/-- (a), (e) and (f) for one Lux constant `c` of module `m`. -/
def checkConstant (env : Environment) (c : ConstantInfo) (m : Name) : MetaM (Array MessageData) := do
  if isIoDriver c.name m then return #[]
  let mut errs := #[]
  let axs ← collectAxioms c.name
  let bad := axs.filter (!allowedAxioms.contains ·)
  unless bad.isEmpty do errs := errs.push m!"(a) {c.name} depends on axioms {bad}"
  if under implBanned m then
    if c matches .opaqueInfo _ then errs := errs.push m!"(e) {c.name} is opaque (opaque or partial)"
    let ctorIdxImpl := c.name matches .str _ "_impl" && isGeneratedCtorIdx env c.name.getPrefix
    if c.isUnsafe && !ctorIdxImpl then errs := errs.push m!"(e) {c.name} is unsafe"
    if c.isPartial then errs := errs.push m!"(e) {c.name} is partial"
    if let some impl := Compiler.getImplementedBy? env c.name then
      unless isGeneratedCtorIdx env c.name do
        errs := errs.push m!"(e) {c.name} has @[implemented_by {impl}]"
    if isExtern env c.name then errs := errs.push m!"(e) {c.name} has @[extern]"
  if (`Lux.Rust).isPrefixOf m then
    if c matches .axiomInfo _ then errs := errs.push m!"(f) {c.name} is an unresolved axiom"
    if axs.contains ``sorryAx then errs := errs.push m!"(f) {c.name} uses sorry"
    let used := c.type.getUsedConstants ++ ((c.value? (allowOpaque := true)).map (·.getUsedConstants)).getD #[]
    let floats := (used.push c.name).filter isFloatName |>.toList.eraseDups
    unless floats.isEmpty do errs := errs.push m!"(f) {c.name} mentions float names {floats}"
  return errs

/-- (e): modules in the import closure of `isolated` that `bannedImport` rejects. -/
def bannedInClosure (env : Environment) (isolated : Name) : Array Name := Id.run do
  let some i := env.getModuleIdx? isolated | return #[]
  let mut todo := #[i]
  let mut seen : Std.HashSet Nat := {}
  let mut bad := #[]
  while h : todo.size > 0 do
    let j := todo[todo.size - 1]
    todo := todo.pop
    if seen.contains j.toNat then continue
    seen := seen.insert j.toNat
    for imp in env.header.moduleData[j.toNat]!.imports do
      if bannedImport imp.module then bad := bad.push imp.module
      if let some k := env.getModuleIdx? imp.module then todo := todo.push k
  return bad.toList.eraseDups.toArray

/-- (e) import isolation and (f) Rust-module coverage. -/
def checkModules (env : Environment) : Array MessageData := Id.run do
  let mods := env.header.moduleNames
  let mut errs := #[]
  for m in mods.filter (under importIsolated) do
    let bad := bannedInClosure env m
    unless bad.isEmpty do
      errs := errs.push m!"(e) the import closure of {m} contains {bad.size} banned modules, \
        e.g. {bad.toList.take 3}"
  for m in rustModules do
    unless mods.contains m do
      errs := errs.push m!"(f) {m} is in Lux.Registry.rustModules but not imported by Lux.Check"
  for m in mods.filter ((`Lux.Rust).isPrefixOf ·) do
    unless rustModules.contains m do
      errs := errs.push m!"(f) {m} is imported but missing from Lux.Registry.rustModules"
  return errs

/-- `∃ (non-Prop binders), H₁ ∧ … ∧ Hₙ` for the ∀-telescope of `stmt`'s unfolded value, or
`none` when the telescope has no Prop binder. -/
def premiseClosure (stmt : ConstantInfo) : MetaM (Option Expr) := do
  let body := stmt.instantiateValueLevelParams! (← mkFreshLevelMVarsFor stmt)
  forallTelescope body fun xs _ => do
    let mut vars := #[]
    let mut hyps := #[]
    for x in xs do
      let d ← x.fvarId!.getDecl
      if !d.binderInfo.isInstImplicit && (← isProp d.type) then hyps := hyps.push d.type
      else vars := vars.push x
    if hyps.isEmpty then return none
    let mut e := mkAndN hyps.toList
    for x in vars.reverse do
      e ← mkAppM ``Exists #[← mkLambdaFVars #[x] e]
    if e.hasFVar then
      throwError "{stmt.name}: a binder or premise depends on a Prop premise; \
        the closure is not a plain conjunction"
    return some e

/-- (b) and (d) for one registry entry. -/
def checkEntry (env : Environment) (e : Entry) : MetaM (Array MessageData) := do
  let tag := m!"{e.id}/{e.role} ({e.decl})"
  let some info := env.find? e.decl | return #[m!"(b) {tag}: declaration not found"]
  let needsThm := e.status == .proved || e.status == .refuted
  let isThm := info matches .thmInfo _
  let mut errs := #[]
  if needsThm && !isThm then errs := errs.push m!"(b) {tag}: {repr e.status} needs a theorem"
  unless needsThm || e.status == .deferred do return errs
  let some s := e.stmt? | return errs.push m!"(b) {tag}: stmt? is required"
  let some sInfo := env.find? s | return errs.push m!"(b) {tag}: stmt {s} not found"
  let sc ← mkConstWithFreshMVarLevels s
  unless ← isProp sc do errs := errs.push m!"(b) {tag}: {s} is not a Prop"
  if needsThm && isThm then
    let want := if e.status == .refuted then mkNot sc else sc
    unless ← isDefEq info.type want do
      errs := errs.push m!"(b) {tag}: type{indentExpr info.type}\nis not defeq to{indentExpr want}"
  unless e.status == .proved do return errs
  unless sInfo matches .defnInfo _ do return errs.push m!"(d) {tag}: {s} must be a def to unfold"
  let some closure ← premiseClosure sInfo | return errs
  let some nv := e.nonvacuous? |
    return errs.push m!"(d) {tag}: {s} has Prop premises; register nonvacuous? : {closure}"
  let some (.thmInfo nvInfo) := env.find? nv |
    return errs.push m!"(d) {tag}: nonvacuous {nv} is not a theorem"
  unless ← isDefEq nvInfo.type closure do
    errs := errs.push m!"(d) {tag}: {nv} has type{indentExpr nvInfo.type}\nexpected{indentExpr closure}"
  return errs

/-- (c): registry against the obligation table. -/
def checkTable (entries : List Entry) : Array MessageData := Id.run do
  let mut errs := #[]
  let keys := entries.map fun e => (e.id, e.role)
  let rows := obligations.map fun (i, r, o, _) => ((i, r), o)
  for k in keys.eraseDups do
    if keys.count k > 1 then errs := errs.push m!"(c) {k} registered more than once"
  for k in (rows.map (·.1)).eraseDups do
    if (rows.map (·.1)).count k > 1 then errs := errs.push m!"(c) {k} appears twice in obligations"
  for e in entries do
    match rows.lookup (e.id, e.role) with
    | none => errs := errs.push m!"(c) {e.id}/{e.role} is not in the obligation table"
    | some o =>
      unless (allowedStatuses o).contains e.status do
        errs := errs.push m!"(c) {e.id}/{e.role}: status {repr e.status} not allowed for {repr o}"
    if (e.status == .deferred || e.status == .excluded) && e.note.all Char.isWhitespace then
      errs := errs.push m!"(c) {e.id}/{e.role}: {repr e.status} needs a note"
  if requireComplete then
    for (k, _) in rows do
      unless keys.contains k do errs := errs.push m!"(c) obligation {k} is not registered"
  let fp := fnv1a64 canonicalObligations
  unless fp == frozenObligationsFingerprint do
    errs := errs.push m!"(c) obligation table fingerprint {hex fp} ≠ frozen \
      {hex frozenObligationsFingerprint}; the table was edited or regenerated from other sources"
  return errs

/-- Modules under `Lux/` (next to this file) that this module does not import. -/
def unimportedModules (env : Environment) : MetaM (Array Name) := do
  let some dir := (System.FilePath.mk (← getFileName)).parent | return #[]
  let depth := dir.components.length - 1
  let files ← dir.walkDir
  let mods := files.filter (·.extension == some "lean") |>.map fun f =>
    (f.withExtension "").components.drop depth |>.foldl Name.str .anonymous
  return mods.filter fun m => m != `Lux.Check && !env.header.moduleNames.contains m

run_meta do
  let env ← getEnv
  let consts := luxConstants env
  let mut errs := #[]
  if requireComplete then
    for m in ← unimportedModules env do
      errs := errs.push m!"coverage: {m} is not imported by Lux.Check (import it in Lux.Registry)"
  for (c, m) in consts do errs := errs ++ (← checkConstant env c m)
  errs := errs ++ checkModules env
  for e in Registry.all do errs := errs ++ (← checkEntry env e)
  errs := errs ++ checkTable Registry.all
  unless errs.isEmpty do
    throwError "Lux.Check failed ({errs.size}):\n{MessageData.joinSep errs.toList "\n"}"
  let nRust := consts.filter (fun (_, m) => (`Lux.Rust).isPrefixOf m) |>.size
  let nIso := env.header.moduleNames.filter (under importIsolated) |>.size
  let registered := obligations.countP fun (i, r, _) =>
    Registry.all.any fun e => e.id == i && e.role == r
  logInfo m!"Lux.Check ok: {consts.size} Lux constants ({nRust} in Lux.Rust, modules {rustModules}); \
    {nIso} Exec/Contract modules isolated; {Registry.all.length} entries; \
    {registered}/{obligations.length} obligation rows registered; requireComplete={requireComplete}; \
    fingerprint {hex (fnv1a64 canonicalObligations)}"

end Lux.Check

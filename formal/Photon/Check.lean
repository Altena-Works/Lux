import Lean
import Photon.Registry
import Photon.Registry.Obligations

/-!
# Build-time checks

Implements spec §4.2 (a)–(e) (`.project-notes/specs/2026-12-08-photon-paper-formalization.md`).
The `run_meta` block at the end runs while this module is elaborated, so any failure is an error
and `lake build` fails.

- (a) Every constant of a `Photon` module (imported here, plus this module's own) depends only on
  `propext`, `Classical.choice`, `Quot.sound`. Catches `sorryAx`, `axiom` declarations and the
  `_native.*` axioms of `native_decide` / `bv_decide`.
- (b) Every registry entry's `decl` exists; `proved` / `refuted` need a theorem whose type is
  defeq to `stmt` / `¬ stmt`; `stmt?` is required for `proved`, `refuted`, `deferred`.
- (c) Registry ↔ obligation table: known `(id, role)`, allowed status, no duplicates, a note for
  `deferred` / `excluded`, completeness when `requireComplete`, frozen table fingerprint.
- (d) A `proved` entry whose `stmt` unfolds to a ∀-telescope with Prop binders needs
  `nonvacuous? : ∃ (non-Prop binders), H₁ ∧ … ∧ Hₙ` (instance binders count as non-Prop).
- (e) No `Photon` constant is opaque (includes `partial def`), unsafe, `@[implemented_by]` or
  `@[extern]`.
- Coverage (only when `requireComplete`, so modules still in progress do not break the build):
  every `Photon/**/*.lean` module is imported here, otherwise (a) and (e) cannot see it.
-/

namespace Photon.Check

open Lean Meta Photon.Registry

/-- When `true`, every obligation row must be registered and every `Photon/**/*.lean` module must be
imported here. The integrator flips it at the end. -/
def requireComplete : Bool := true

/-- `fnv1a64 canonicalObligations`, frozen from the generated table (see obligations/decisions.md).
Editing a row of `Photon/Registry/Obligations.lean` (or regenerating it from a different inventory)
changes the fingerprint and fails the build. -/
def frozenObligationsFingerprint : UInt64 := 0xED379221BF68F1ED

def allowedAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

def obligationTag : Obligation → String
  | .prove => "prove" | .refute => "refute" | .execSpec => "execSpec"
  | .interfaceOnly => "interfaceOnly" | .empirical => "empirical" | .outOfScope => "outOfScope"

/-- Canonical serialization of the table; must match `canonical` in `gen_obligations.py`. -/
def canonicalObligations : String :=
  inventorySha256 ++ "\n" ++
    String.join (obligations.map fun (i, r, o) => s!"{i}\t{r}\t{obligationTag o}\n")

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

/-- Constants defined in a `Photon` module: imported ones by module name, plus every constant of
the module being elaborated (this one). -/
def photonConstants (env : Environment) : Array ConstantInfo :=
  env.constants.fold (init := #[]) fun acc n c =>
    match env.getModuleIdxFor? n with
    | some i => if (`Photon).isPrefixOf env.header.moduleNames[i.toNat]! then acc.push c else acc
    | none => acc.push c

/-- Lean itself gives `I.ctorIdx` (an inductive `I` with several constructors)
`@[implemented_by I.ctorIdx._impl]`, an unsafe constructor-tag read
(Lean/Meta/Constructions/CtorIdx.lean). Exactly that generated pair is exempt from (e). -/
def isGeneratedCtorIdx (env : Environment) (n : Name) : Bool :=
  (isCtorIdxCore? env n).isSome && Compiler.getImplementedBy? env n == some (n.str "_impl")

/-- (a) and (e) for one constant. -/
def checkConstant (env : Environment) (c : ConstantInfo) : MetaM (Array MessageData) := do
  let mut errs := #[]
  let bad := (← collectAxioms c.name).filter (!allowedAxioms.contains ·)
  unless bad.isEmpty do errs := errs.push m!"(a) {c.name} depends on axioms {bad}"
  if c matches .opaqueInfo _ then errs := errs.push m!"(e) {c.name} is opaque (opaque or partial)"
  let ctorIdxImpl := c.name matches .str _ "_impl" && isGeneratedCtorIdx env c.name.getPrefix
  if c.isUnsafe && !ctorIdxImpl then errs := errs.push m!"(e) {c.name} is unsafe"
  if c.isPartial then errs := errs.push m!"(e) {c.name} is partial"
  if let some impl := Compiler.getImplementedBy? env c.name then
    unless isGeneratedCtorIdx env c.name do
      errs := errs.push m!"(e) {c.name} has @[implemented_by {impl}]"
  if isExtern env c.name then errs := errs.push m!"(e) {c.name} has @[extern]"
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
  let rows := obligations.map fun (i, r, o) => ((i, r), o)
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
      {hex frozenObligationsFingerprint}; the table was edited or regenerated from another inventory"
  return errs

/-- Modules under `Photon/` (next to this file) that this module does not import. -/
def unimportedModules (env : Environment) : MetaM (Array Name) := do
  let some dir := (System.FilePath.mk (← getFileName)).parent | return #[]
  let depth := dir.components.length - 1
  let files ← dir.walkDir
  let mods := files.filter (·.extension == some "lean") |>.map fun f =>
    (f.withExtension "").components.drop depth |>.foldl Name.str .anonymous
  return mods.filter fun m => m != `Photon.Check && !env.header.moduleNames.contains m

run_meta do
  let env ← getEnv
  let consts := photonConstants env
  let mut errs := #[]
  if requireComplete then
    for m in ← unimportedModules env do
      errs := errs.push m!"coverage: {m} is not imported by Photon.Check (import it in Photon.Registry)"
  for c in consts do errs := errs ++ (← checkConstant env c)
  for e in Registry.all do errs := errs ++ (← checkEntry env e)
  errs := errs ++ checkTable Registry.all
  unless errs.isEmpty do
    throwError "Photon.Check failed ({errs.size}):\n{MessageData.joinSep errs.toList "\n"}"
  let registered := obligations.countP fun (i, r, _) =>
    Registry.all.any fun e => e.id == i && e.role == r
  logInfo m!"Photon.Check ok: {consts.size} Photon constants; {Registry.all.length} entries; \
    {registered}/{obligations.length} obligation rows registered; requireComplete={requireComplete}; \
    fingerprint {hex (fnv1a64 canonicalObligations)}"

end Photon.Check

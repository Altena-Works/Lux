import Lux.Registry.Types
import Lux.Rust.LuxVerifiedCore
import Lux.Refine.Spike
import Lux.Refine.Bridge
import Lux.Spec.Basic
import Lux.Exec.Float
import Lux.Exec.Descriptor
import Lux.Exec.Schedule
import Lux.Exec.Quant
import Lux.Exec.SpecDecode
import Lux.Exec.Engram.Hash
import Lux.Exec.Engram.Winnow
import Lux.Exec.Engram.Tokens
import Lux.Exec.Engram.Index
import Lux.Exec.Select
import Lux.Exec.UpperBound
import Lux.Exec.PhotonSemigroup
import Lux.Exec.Mtp
import Lux.ExecProofs.Quant
import Lux.ExecProofs.Engram
import Lux.Contract.Encoding
import Lux.Contract.Tolerance
import Lux.Contract.Schema
import Lux.Contract.Divergence

/-!
# Registry of all Lux modules

Owned by the integrator. `Lux.Check` sees only the modules imported here (directly or not): when a
Lux module is added, import it here, and append its `registry` to `all`.
-/

namespace Lux.Registry

/-- Every registered (id, role) row. -/
def all : List Entry :=
  Lux.Refine.Bridge.registry ++ Lux.Exec.Descriptor.registry ++ Lux.Exec.Schedule.registry ++
    Lux.Exec.Quant.registry ++ Lux.Exec.SpecDecode.registry ++
    Lux.Exec.Engram.Hash.registry ++ Lux.Exec.Engram.Winnow.registry ++
    Lux.Exec.Engram.Tokens.registry ++ Lux.Exec.Engram.Index.registry ++
    Lux.ExecProofs.Quant.registry ++ Lux.ExecProofs.Engram.registry ++
    Lux.Exec.Select.registry ++ Lux.Exec.UpperBound.registry ++
    Lux.Exec.PhotonSemigroup.registry ++ Lux.Exec.Mtp.registry

/-- The Aeneas output modules (`Lux/Rust/*.lean`). Check (f) requires every listed module to be
imported here and every imported `Lux.Rust.*` module to be listed. -/
def rustModules : List Lean.Name := [`Lux.Rust.LuxVerifiedCore]

/-- IO drivers (the `GenVectors` / `Oracle` main loops) exempt from Check (a) and (e). An entry
exempts the named declaration and its auxiliary declarations (names it prefixes), and only when they
live in a `Lux.Contract` module. -/
def ioDrivers : List Lean.Name := []

end Lux.Registry

import Lux.Registry.Types
import Lux.Rust.LuxVerifiedCore
import Lux.Refine.Spike
import Lux.Refine.Bridge
import Lux.Refine.Descriptor
import Lux.Refine.Schedule
import Lux.Refine.QuantPack
import Lux.Refine.Engram
import Lux.Refine.V09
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
import Lux.Exec.TurboQuant
import Lux.Exec.Gqa
import Lux.ExecProofs.Quant
import Lux.ExecProofs.Engram
import Lux.ExecProofs.EngramAux
import Lux.Spec.PhotonSemigroup
import Lux.Spec.UpperBound
import Lux.Spec.TurboQuant
import Lux.Spec.Gqa
import Lux.Spec.DualSlot
import Lux.Spec.Rope
import Lux.Spec.Compress
import Lux.Spec.WaterFilling
import Lux.Spec.Adapter
import Lux.Spec.PhotonBridgeClaims
import Lux.Spec.DeltaNet
import Lux.Spec.CudaGraph
import Lux.Spec.PageTable
import Lux.Spec.Runtime
import Lux.Spec.Ragged
import Lux.Spec.Attention
import Lux.Contract.Encoding
import Lux.Contract.Tolerance
import Lux.Contract.Schema
import Lux.Contract.Divergence
import Lux.Contract.GenVectors
import Lux.Contract.Oracle
import Lux.Contract.Eval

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
    Lux.ExecProofs.EngramAux.registry ++
    Lux.Exec.Select.registry ++ Lux.Exec.UpperBound.registry ++
    Lux.Exec.PhotonSemigroup.registry ++ Lux.Exec.Mtp.registry ++
    Lux.Exec.TurboQuant.registry ++ Lux.Exec.Gqa.registry ++
    Lux.Spec.PhotonSemigroup.registry ++ Lux.Spec.UpperBound.registry ++
    Lux.Spec.TurboQuant.registry ++ Lux.Spec.Gqa.registry ++
    Lux.Spec.DualSlot.registry ++ Lux.Spec.Rope.registry ++
    Lux.Spec.Compress.registry ++ Lux.Spec.WaterFilling.registry ++
    Lux.Spec.Adapter.registry ++ Lux.Spec.PhotonBridgeClaims.registry ++
    Lux.Spec.DeltaNet.registry ++ Lux.Spec.CudaGraph.registry ++
    Lux.Spec.PageTable.registry ++ Lux.Spec.Runtime.registry ++
    Lux.Spec.Ragged.registry ++ Lux.Spec.Attention.registry

/-- The Aeneas output modules (`Lux/Rust/*.lean`). Check (f) requires every listed module to be
imported here and every imported `Lux.Rust.*` module to be listed. -/
def rustModules : List Lean.Name := [`Lux.Rust.LuxVerifiedCore]

/-- IO drivers (the `GenVectors` / `Oracle` main loops) exempt from Check (a) and (e). An entry
exempts the named declaration and its auxiliary declarations (names it prefixes), and only when they
live in a `Lux.Contract` module. -/
def ioDrivers : List Lean.Name :=
  [``Lux.Contract.GenVectors.runGen, ``Lux.Contract.Oracle.loop, ``Lux.Contract.Oracle.runOracle]

end Lux.Registry

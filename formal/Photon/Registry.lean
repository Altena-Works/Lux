import Photon.Registry.Types
import Photon.Paper.Hier
import Photon.Paper.Model
import Photon.Paper.Loss
import Photon.Paper.Cost
import Photon.Paper.Tables
import Photon.Paper.Claims
import Photon.Paper.Dependency
import Photon.Paper.Generation
import Photon.Bridge

/-!
# Registry of all paper modules

Owned by the integrator. When a paper module is added, import it here and append its
`registry` to `all`. `Photon.Check` validates `all` at build time.
-/

namespace Photon.Registry

/-- Every registered (id, role) row of the formalization. -/
def all : List Entry :=
  Photon.Paper.Hier.registry ++ Photon.Paper.Model.registry ++ Photon.Paper.Loss.registry ++
    Photon.Paper.Cost.registry ++ Photon.Paper.Tables.registry ++ Photon.Paper.Claims.registry ++
    Photon.Paper.Dependency.registry ++ Photon.Paper.Generation.registry

end Photon.Registry

import Photon.Registry.Types

/-!
# Lux registry types

`Obligation`, `Status` and `Entry` are the frozen `Photon.Registry` ones, re-exported here so that
Lux modules write `Lux.Registry.Entry`. Lux adds `Priority`, the band of an obligation row.
Owned by the integrator. Lux modules only construct values of these types.
-/

namespace Lux.Registry

export Photon.Registry (Obligation Status Entry)

/-- Band of an obligation row: the map priority of a v0.8 item (`P0`, `P1`; `P2` rows are not in
the table), or the tier of a v0.9 item (spec 2026-12-08-lux-v10 §1.1-§1.2). -/
inductive Priority where
  | p0 | p1 | t1 | t2 | t3 | nonClaim
  deriving DecidableEq, Repr, Inhabited

end Lux.Registry

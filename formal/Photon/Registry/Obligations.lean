-- GENERATED FILE: do not edit by hand.
-- Source: obligations/source/paper-inventory.json, generator: obligations/gen_obligations.py,
-- exceptions to the 1:1 rule: obligations/decisions.md. Regenerate with
--   python -I obligations/gen_obligations.py
import Photon.Registry.Types

namespace Photon.Registry

/-- SHA-256 of `obligations/source/paper-inventory.json` this table was generated from. -/
def inventorySha256 : String :=
  "de77863a6101218cb36ec771646b76008419d7e4b068ea08da9913aeb597ad24"

/-- The obligation table: one `(id, role, obligation)` row per required delivery. -/
def obligations : List (String × String × Obligation) := [
  ("PH-NOT-1", "main", .prove),
  ("PH-IDX-1", "main", .prove),
  ("PH-IDX-2", "main", .prove),
  ("PH-ENC-1", "main", .interfaceOnly),
  ("PH-CHUNK-1", "main", .execSpec),
  ("PH-CENC-1", "main", .prove),
  ("PH-STEP-1", "main", .interfaceOnly),
  ("PH-DEC-1", "main", .interfaceOnly),
  ("PH-CONV-1", "main", .execSpec),
  ("PH-LDEC-1", "main", .prove),
  ("PH-FULL-1", "main", .interfaceOnly),
  ("PH-FULL-1", "assembly", .execSpec),
  ("PH-DEP-1", "main", .prove),
  ("PH-LOSS-1", "main", .execSpec),
  ("PH-LOSS-2", "main", .execSpec),
  ("PH-LOSS-3", "main", .execSpec),
  ("PH-LOSS-4", "main", .prove),
  ("PH-LOSS-5", "main", .refute),
  ("PH-GEN-1", "main", .execSpec),
  ("PH-GEN-2", "main", .execSpec),
  ("PH-CONS-1", "main", .prove),
  ("PH-LEM-A5", "main", .prove),
  ("PH-THM-A6", "main", .prove),
  ("PH-THM-A6", "all-states-corollary", .prove),
  ("PH-RECGEN-DET", "main", .prove),
  ("PH-CX-1", "main", .prove),
  ("PH-CX-2", "main", .prove),
  ("PH-KV-1", "main", .prove),
  ("PH-KV-2", "main", .prove),
  ("PH-KV-3", "main", .prove),
  ("PH-KV-4", "main", .empirical),
  ("PH-CLAIM-HALF", "main", .refute),
  ("PH-TPM-1", "main", .execSpec),
  ("PH-EXP-1", "main", .empirical),
  ("PH-EXP-2", "main", .empirical),
  ("PH-T1", "main", .empirical),
  ("PH-T2", "main", .empirical),
  ("PH-T3", "main", .empirical),
  ("PH-ALPHA", "main", .empirical),
  ("PH-FIG5", "main", .empirical),
  ("PH-ABS-1", "table1-max", .execSpec),
  ("PH-ABS-1", "cross-table", .execSpec),
  ("PH-PARAM-1", "main", .execSpec),
  ("PH-PARAM-2", "main", .execSpec)
]

end Photon.Registry

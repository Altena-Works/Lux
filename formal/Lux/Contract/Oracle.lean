import Lux.Contract.Eval

/-!
# Executable JSONL Oracle (`Lux.Contract.Oracle`)

Core only (no Mathlib, Aeneas, AeneasMeta or `Lux.Rust`).
Reads one JSON request per line from stdin and writes one JSON response per line to stdout for
all discrete executable specs (`desc`, `sched`, `spec`, `f16`, `k8v4`, `engram`, `wf`, `dq`,
`v09_sg`, `v09_ub`, `v09_tq`, `v09_mtp`, `v09_gqa`).
-/

namespace Lux.Contract.Oracle

partial def loop (stdin stdout : IO.FS.Stream) : IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then
    return
  let trimmed := line.trimAscii.toString
  if !trimmed.isEmpty then
    stdout.putStrLn (Lux.Contract.Eval.handleOracleLine trimmed)
    stdout.flush
  loop stdin stdout

def runOracle : IO Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  loop stdin stdout

end Lux.Contract.Oracle

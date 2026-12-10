import Lux.Contract.GenVectors

def main (args : List String) : IO Unit := do
  let outDir : System.FilePath := match args with
    | d :: _ => d
    | [] => "vectors"
  Lux.Contract.GenVectors.runGen outDir

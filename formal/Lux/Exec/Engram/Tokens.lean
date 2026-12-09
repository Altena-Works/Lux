import Lux.Registry.Types

/-!
# Byte-Engram tokens (`Lux.Exec.Engram.Tokens`)

Core only. The regexes of `photon_r/core/byte_engram.py` as plain byte scanners (bytes patterns:
character classes are ASCII; `\s` is `[ \t\n\r\x0b\x0c]`, `\b` is an ASCII word boundary, `^` is
the string start only since no `re.MULTILINE`):

- `wordTokens` = `_WORD_TOK_RE.finditer` (L22) `(?<![A-Za-z0-9_-])[A-Za-z0-9_]{4,}(?![A-Za-z0-9_-])`.
  A match is a maximal run of `[A-Za-z0-9_]` of length ≥ 4 whose neighbours are not `-`: inside a
  run the lookbehind fails, and the greedy run ends before a non-word byte, so the lookahead only
  rejects a following `-` (backtracking leaves a word byte next).
- `codeIdents` = `extract_code_identifiers` (L60-70): `_IDENT_RE` `[A-Za-z_][A-Za-z0-9_]{3,}` over
  the last 512 bytes matches, in each maximal word run, the run without its leading digits when
  that has length ≥ 4; then drop stopwords (ASCII-lowercased) and repeats (exact bytes), keeping the
  first occurrence.
- `defSites` = the identifiers of `_DEF_SITE_RE.finditer` (L23-26), `group(1) or group(2)`, found by
  trying both alternatives at the string start and after each `\n`, resuming after each match.
- `isEntity` = `_is_entity_token` (L45-57). `stopwords` = `_CODE_STOPWORDS` (L27-42, 102 entries; the inventory says 96).
-/

namespace Lux.Exec.Engram.Tokens

def isDigit (b : UInt8) : Bool := 48 ≤ b && b ≤ 57
def isUpper (b : UInt8) : Bool := 65 ≤ b && b ≤ 90
def isLowerAlpha (b : UInt8) : Bool := 97 ≤ b && b ≤ 122
/-- `[A-Za-z0-9_]`, the bytes-pattern `\w`. -/
def isWord (b : UInt8) : Bool := isDigit b || isUpper b || isLowerAlpha b || b == 95
/-- `[A-Za-z_]`. -/
def isIdentStart (b : UInt8) : Bool := isUpper b || isLowerAlpha b || b == 95
/-- `[ \t]`. -/
def isSpTab (b : UInt8) : Bool := b == 32 || b == 9
/-- The bytes-pattern `\s`: `[ \t\n\r\x0b\x0c]`. -/
def isSpace (b : UInt8) : Bool := b == 32 || (9 ≤ b && b ≤ 13)

/-- `bytes.lower()`: ASCII only. -/
def lowerBytes (t : List UInt8) : List UInt8 := t.map fun b => if isUpper b then b + 32 else b

/-- `_CODE_STOPWORDS` (byte_engram.py:27-42), in source order. -/
def stopwords : List String := [
  "self", "none", "true", "false", "return", "import", "from", "class",
  "elif", "else", "while", "break", "continue", "pass", "with", "yield",
  "lambda", "raise", "except", "finally", "assert", "global", "nonlocal",
  "this", "that", "const", "function", "public", "private", "static",
  "void", "string", "number", "boolean", "null", "undefined",
  "what", "when", "where", "which", "whose", "whom", "were", "been",
  "have", "does", "about", "after", "before", "between", "into", "over",
  "under", "their", "there", "these", "those", "would", "could", "should",
  "based", "only", "following", "document", "passage", "question", "answer",
  "text", "provided", "given", "also", "more", "most", "some", "such",
  "than", "then", "them", "they", "very", "will", "your", "other",
  "according", "many", "much", "mentioned", "explain", "describe",
  "provide", "read", "above", "against", "among", "because", "both",
  "during", "each", "same", "through", "within", "without"]

/-- The stopwords as byte strings. -/
def stopwordBytes : List (List UInt8) := stopwords.map (·.toUTF8.toList)

def isStop (t : List UInt8) : Bool := stopwordBytes.contains t

theorem stopwords_length : stopwords.length = 102 := rfl

/-! ## Maximal word runs -/

/-- A maximal run of `[A-Za-z0-9_]` bytes, with the bytes just before and after it. -/
structure Run where
  start : Nat
  bytes : List UInt8
  before : Option UInt8
  after : Option UInt8
  deriving Repr, DecidableEq

/-- Scanner state: finished runs (reversed), the open run (start, reversed bytes, byte before),
the previous byte and the current index. -/
structure RunState where
  done : List Run := []
  cur : Option (Nat × List UInt8 × Option UInt8) := none
  prev : Option UInt8 := none
  idx : Nat := 0

def RunState.feed (st : RunState) (b : UInt8) : RunState :=
  let st' : RunState :=
    if isWord b then
      match st.cur with
      | some (s, bs, bef) => { st with cur := some (s, b :: bs, bef) }
      | none => { st with cur := some (st.idx, [b], st.prev) }
    else
      match st.cur with
      | some (s, bs, bef) =>
        { st with done := ⟨s, bs.reverse, bef, some b⟩ :: st.done, cur := none }
      | none => st
  { st' with prev := some b, idx := st.idx + 1 }

def RunState.finish (st : RunState) : List Run :=
  match st.cur with
  | some (s, bs, bef) => (⟨s, bs.reverse, bef, none⟩ :: st.done).reverse
  | none => st.done.reverse

def wordRuns (data : List UInt8) : List Run := (data.foldl RunState.feed {}).finish

/-- `_WORD_TOK_RE.finditer(data)` as `(m.start(), m.group(0))`. -/
def wordTokens (data : List UInt8) : List (Nat × List UInt8) :=
  (wordRuns data).filterMap fun r =>
    if 4 ≤ r.bytes.length && r.before != some 45 && r.after != some 45 then some (r.start, r.bytes)
    else none

/-- `extract_code_identifiers(data, trailing)` (byte_engram.py:60-70). -/
def codeIdents (data : List UInt8) (trailing : Nat := 512) : List (List UInt8) :=
  let tail := if data.length > trailing then data.drop (data.length - trailing) else data
  let cands := (wordRuns tail).filterMap fun r =>
    let t := r.bytes.dropWhile isDigit
    if 4 ≤ t.length then some t else none
  (cands.foldl (fun (acc : List (List UInt8)) t =>
    if isStop (lowerBytes t) || acc.contains t then acc else t :: acc) []).reverse

/-- `_is_entity_token(raw, start, tok)` (byte_engram.py:45-57). -/
def isEntity (raw : List UInt8) (start : Nat) (tok : List UInt8) : Bool :=
  if tok.contains 95 || tok.any isDigit || (tok.drop 1).any isUpper then true
  else if (tok.head?.map isUpper).getD false then
    match ((raw.take start).reverse.dropWhile isSpTab).head? with
    | none => false
    | some c => !([46, 63, 33, 58, 10, 13] : List UInt8).contains c
  else false

/-! ## Definition sites

Each matcher takes the remaining bytes and returns what is left after it (no recursion: Lean
compiles even structural recursion through a partial `_unsafe_rec`, which `Lux.Check` (e) rejects).
-/

/-- The literal `s` at the front. -/
def lit (l : List UInt8) (s : String) : Option (List UInt8) :=
  let k := s.toUTF8.toList
  if l.take k.length == k then some (l.drop k.length) else none

/-- `\s+`. -/
def spaces1 (l : List UInt8) : Option (List UInt8) :=
  if (l.head?.map isSpace).getD false then some (l.dropWhile isSpace) else none

/-- `[ \t]+`. -/
def spTabs1 (l : List UInt8) : Option (List UInt8) :=
  if (l.head?.map isSpTab).getD false then some (l.dropWhile isSpTab) else none

/-- `[A-Za-z_][A-Za-z0-9_]{2,}` (greedy): the identifier and the rest. -/
def ident (l : List UInt8) : Option (List UInt8 × List UInt8) :=
  let t := l.takeWhile isWord
  if (l.head?.map isIdentStart).getD false && 3 ≤ t.length then some (t, l.drop t.length) else none

/-- The keyword group `(?:async[ \t]+)?def|class|import|fn|pub[ \t]+fn|struct|interface|type`.
At most one alternative can match (no keyword is a prefix of another), so the order is moot. -/
def keyword (l : List UInt8) : Option (List UInt8) :=
  lit l "def" <|> (lit l "async" >>= spTabs1 >>= (lit · "def")) <|> lit l "class" <|>
    lit l "import" <|> lit l "fn" <|> (lit l "pub" >>= spTabs1 >>= (lit · "fn")) <|>
    lit l "struct" <|> lit l "interface" <|> lit l "type"

/-- First alternative after the anchor: `[ \t]*(?:keyword)\s+(ident)`. -/
def alt1 (l : List UInt8) : Option (List UInt8 × List UInt8) :=
  keyword (l.dropWhile isSpTab) >>= spaces1 >>= ident

/-- Second alternative after the anchor: `[ \t]*from\s+(ident)\s+import\b`. -/
def alt2 (l : List UInt8) : Option (List UInt8 × List UInt8) := do
  let r ← lit (l.dropWhile isSpTab) "from" >>= spaces1
  let (id, e) ← ident r
  let v ← spaces1 e >>= (lit · "import")
  if (v.head?.map isWord).getD false then none else some (id, v)

/-- A match at the current position (`first`: position 0, where `^` holds). `(?:^|\n)` gives the
anchors, `^` first; alternative 1 is tried on every anchor before alternative 2. Returns the
identifier and the bytes after the match. -/
def matchAt (first : Bool) (l : List UInt8) : Option (List UInt8 × List UInt8) :=
  let anchors := (if first then [l] else []) ++ (if l.head? == some 10 then [l.drop 1] else [])
  anchors.findSome? alt1 <|> anchors.findSome? alt2

/-- One `finditer` step on `(first, rest, found)`: resume after a match, else one byte later. -/
def defStep (st : Bool × List UInt8 × List (List UInt8)) : Bool × List UInt8 × List (List UInt8) :=
  let (first, l, acc) := st
  if l.isEmpty then st
  else match matchAt first l with
    | some (id, rest) => (false, rest, id :: acc)
    | none => (false, l.drop 1, acc)

/-- `[m.group(1) or m.group(2) for m in _DEF_SITE_RE.finditer(data)]`. Every step shortens the
rest (a match is never empty), so `data.length + 1` steps reach the end. -/
def defSites (data : List UInt8) : List (List UInt8) :=
  (Nat.repeat defStep (data.length + 1) (true, data, [])).2.2.reverse

/-! ## Vectors (kernel-checked) -/

/-- `"abc-defg hij_k1 x-yz9999 Long_run"`: `defg` is preceded by `-`, `hij_k1` is the only clean run
of length ≥ 4 besides `Long_run`; `yz9999` is preceded by `-`. -/
theorem tv_wordTokens :
    (wordTokens "abc-defg hij_k1 x-yz9999 Long_run".toUTF8.toList).map (·.1) = [9, 25] := by decide +kernel
theorem tv_codeIdents :
    codeIdents "9abcd self 12ab3 Foo_ foo_bar foo_bar".toUTF8.toList =
      ["abcd".toUTF8.toList, "Foo_".toUTF8.toList, "foo_bar".toUTF8.toList] := by decide +kernel
theorem tv_isEntity :
    isEntity "Hello. World".toUTF8.toList 7 "World".toUTF8.toList = false ∧
      isEntity "say World".toUTF8.toList 4 "World".toUTF8.toList = true := by decide +kernel

/-! ## Registry -/

open Lux.Registry in
def registry : List Entry := [
  { id := "BE-TOK-1", decl := ``wordTokens, status := .exec,
    source := "core/byte_engram.py:22, 198-202, 258-266",
    note := "Lookaround-free scanner: maximal [A-Za-z0-9_] runs of length >= 4 whose neighbours are \
      not '-'. Compared with Python re on CPU (scratch r2b2). The refute role (0x01 prefix is no \
      domain separation) is left to Audit.Engram." },
  { id := "BE-TOK-2", decl := ``codeIdents, status := .exec,
    source := "core/byte_engram.py:21, 60-70, 267-270",
    note := "Last 512 bytes; per maximal word run, the run without leading digits when its length is \
      >= 4; drop ASCII-lowercased stopwords and exact repeats, first occurrence order." },
  { id := "BE-TOK-3", decl := ``defSites, status := .exec,
    source := "core/byte_engram.py:23-26, 205-211",
    note := "_DEF_SITE_RE as a scanner: anchors at the string start and after each newline, the first \
      alternative on every anchor before the second, resume after each match; returns \
      group(1) or group(2). The len >= 4 / stopword filter is applied in Index.defFps." },
  { id := "BE-TOK-4", decl := ``isEntity, status := .exec,
    source := "core/byte_engram.py:45-57, 591-596",
    note := "_is_entity_token; stopwords is _CODE_STOPWORDS (102 entries, stopwords_length; the inventory text says 96) as a byte \
      table (stopwordBytes). The 2-hop entity test (591-596) belongs to BE-AUX-2HOP." }
]

end Lux.Exec.Engram.Tokens

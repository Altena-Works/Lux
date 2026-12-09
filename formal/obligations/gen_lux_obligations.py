"""Generate Lux/Registry/Obligations.lean from the frozen v0.8 and v0.9 inventories.

Run from the project root (no GPU is touched; the variable only keeps it that way):
    CUDA_VISIBLE_DEVICES=-1 python -I obligations/gen_lux_obligations.py

Rules (reasons: obligations/lux-decisions.md):
- v0.8: every id in the tables of map §2.1-§2.4 (source/v08_map.md) whose priority is P0 or P1,
  except PH-* (their rows live in Photon/Registry/Obligations.lean). The obligations come from the
  map's obligation column in order of appearance: the first is role "main", each further one gets
  its kind as role. `a / b` over as many ids assigns respectively. Every id must exist in
  source/v08_inventory.json.
- v0.9: one row (id, "main", formalization) per item of source/v09_inventory.json; priority = tier.
Prints the FNV-1a fingerprint that Lux/Check.lean recomputes, as an independent cross-check.
"""
import hashlib
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCES = [ROOT / "obligations" / "source" / n
           for n in ("v08_inventory.json", "v08_map.md", "v09_inventory.json")]
OUTPUT = ROOT / "Lux" / "Registry" / "Obligations.lean"

# map obligation word / inventory `formalization` -> Lean `Obligation` constructor
KIND = {
    "prove": "prove",
    "refute": "refute",
    "exec-spec": "execSpec",
    "interface": "interfaceOnly",
    "interface-only": "interfaceOnly",
    "empirical": "empirical",
    "out-of-scope": "outOfScope",
}
TIER = {"T1": "t1", "T2": "t2", "T3": "t3", "non-claim": "nonClaim"}
PRIORITY_TAG = {"p0": "P0", "p1": "P1", "t1": "T1", "t2": "T2", "t3": "T3", "nonClaim": "non-claim"}
OBLIGATION_TAG = {v: v for v in KIND.values()}

WORD = re.compile(r"(?<![A-Za-z-])(out-of-scope|exec-spec|interface|empirical|prove|refute)(?![A-Za-z-])")
PAREN = re.compile(r"（[^（）]*）")
SAFE = re.compile(r"^[A-Za-z0-9-]+$")


def map_table(text):
    """(map line, id, priority, obligation text of the id) for every row of the tables in map
    §2.1-§2.4, in order."""
    lines = text.split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith("### 2.1 "))
    end = next(i for i, l in enumerate(lines) if l.startswith("### 2.5 "))
    out = []
    for n in range(start, end):
        line = lines[n]
        if not line.startswith("|") or line.startswith("| id ") or line.startswith("|---"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        assert len(cells) == 6, f"map line {n + 1}: expected 6 cells"
        ids = [i.strip() for i in cells[0].split(",")]
        prio = re.match(r"P[012]", cells[5])
        assert prio, f"map line {n + 1}: no priority"
        parts = PAREN.sub("", cells[3]).split(" / ")
        assert len(parts) in (1, len(ids)), f"map line {n + 1}: '/' alternatives do not match the ids"
        for k, ident in enumerate(ids):
            out.append((n + 1, ident, prio.group(0), parts[k if len(parts) > 1 else 0]))
    return out


def v08_rows(inventory, table):
    known = {it["id"] for sec in inventory.values() for it in sec.get("items", [])}
    rows = []
    for line, ident, prio, text in table:
        if prio not in ("P0", "P1") or ident.startswith("PH-"):
            continue
        assert ident in known, f"{ident} is in the map but not in v08_inventory.json"
        kinds = WORD.findall(text)
        assert kinds and len(set(kinds)) == len(kinds), f"map line {line}: obligations of {ident}"
        for k, kind in enumerate(kinds):
            rows.append((ident, "main" if k == 0 else kind, KIND[kind], prio.lower()))
    return rows


def v09_rows(inventory):
    return [(it["id"], "main", KIND[it["formalization"]], TIER[it["tier"]]) for it in inventory["items"]]


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def canonical(shas, rows):
    # Must match Lux.Check.canonicalObligations.
    return "".join(s + "\n" for s in shas) + "".join(
        f"{i}\t{r}\t{OBLIGATION_TAG[o]}\t{PRIORITY_TAG[p]}\n" for i, r, o, p in rows)


def main():
    raw = [p.read_bytes() for p in SOURCES]
    shas = [hashlib.sha256(b).hexdigest() for b in raw]
    v08, v09 = json.loads(raw[0].decode("utf-8")), json.loads(raw[2].decode("utf-8"))
    table = map_table(raw[1].decode("utf-8"))
    assert len({t[1] for t in table}) == len(table), "an id appears twice in the map tables"
    a, b = v08_rows(v08, table), v09_rows(v09)
    ids08, ids09 = {r[0] for r in a}, {r[0] for r in b}
    assert len(ids08) == 133 and len(a) == 151, f"v0.8: {len(ids08)} ids, {len(a)} rows"
    assert len(ids09) == len(v09["items"]) == 50, "v0.9 must hold 50 unique ids"
    assert all(i.startswith("V09-") for i in ids09) and not ids08 & ids09
    rows = a + b
    keys = [(i, r) for i, r, _, _ in rows]
    assert len(set(keys)) == len(keys), "duplicate (id, role)"
    assert all(SAFE.match(i) and SAFE.match(r) for i, r in keys), "unsafe id/role characters"

    fp = fnv1a64(canonical(shas, rows).encode("utf-8"))
    body = ",\n".join(f'  ("{i}", "{r}", .{o}, .{p})' for i, r, o, p in rows)
    sha_list = ",\n".join(f'  "{s}"' for s in shas)
    OUTPUT.write_text(
        "-- GENERATED FILE: do not edit by hand.\n"
        "-- Sources: obligations/source/{v08_inventory.json,v08_map.md,v09_inventory.json},\n"
        "-- generator: obligations/gen_lux_obligations.py, rules: obligations/lux-decisions.md.\n"
        "-- Regenerate with  python -I obligations/gen_lux_obligations.py\n"
        f"-- Fingerprint (FNV-1a 64 of Lux.Check.canonicalObligations): 0x{fp:016X}\n"
        "-- (frozen in Lux/Check.lean; a mismatch fails the build)\n"
        "import Lux.Registry.Types\n\n"
        "namespace Lux.Registry\n\n"
        "/-- SHA-256 of the sources this table was generated from: `v08_inventory.json`,\n"
        "`v08_map.md`, `v09_inventory.json` (in this order). -/\n"
        f"def sourceSha256 : List String := [\n{sha_list}\n]\n\n"
        "/-- The obligation table: one `(id, role, obligation, priority)` row per required delivery. -/\n"
        "def obligations : List (String × String × Obligation × Priority) := [\n"
        f"{body}\n]\n\n"
        "end Lux.Registry\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {OUTPUT.relative_to(ROOT).as_posix()}: {len(rows)} rows "
          f"(v0.8 {len(a)} rows / {len(ids08)} ids, v0.9 {len(b)} rows)")
    for p, s in zip(SOURCES, shas):
        print(f"  sha256 {s}  {p.relative_to(ROOT).as_posix()}")
    print(f"fingerprint (FNV-1a 64) 0x{fp:016X}")


if __name__ == "__main__":
    main()

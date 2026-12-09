"""Generate Photon/Registry/Obligations.lean from the frozen survey inventory.

Run from the project root:
    python -I obligations/gen_obligations.py

One row (id, "main", obligation) per PH-* item, mapped from its `formalization` field,
then the exceptions in DECISIONS (each one is explained in obligations/decisions.md).
Prints the FNV-1a fingerprint that Photon/Check.lean recomputes, as an independent cross-check.
"""
import hashlib
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
INVENTORY = ROOT / "obligations" / "source" / "paper-inventory.json"
OUTPUT = ROOT / "Photon" / "Registry" / "Obligations.lean"

FORMALIZATION_TO_OBLIGATION = {
    "prove": "prove",
    "refute": "refute",
    "exec-spec": "execSpec",
    "interface-only": "interfaceOnly",
    "empirical": "empirical",
    "out-of-scope": "outOfScope",
}

# ---------------------------------------------------------------------------------------------
# Decisions beyond the 1:1 rule. Reasons: obligations/decisions.md (D1-D3).
#   id          drop "main"?  extra rows (role, obligation), emitted right after the item
# ---------------------------------------------------------------------------------------------
DECISIONS = {
    "PH-ABS-1":  (True,  [("table1-max", "execSpec"),            # D1: Table 1 max 475.3x < 10^3
                          ("cross-table", "execSpec")]),         # D1: 13642.50/7.35 > 10^3
    "PH-FULL-1": (False, [("assembly", "execSpec")]),            # D2: 2-level GenModel type-checks
    "PH-THM-A6": (False, [("all-states-corollary", "prove")]),   # D3: "all states" form as corollary
}

SAFE = re.compile(r"^[A-Za-z0-9-]+$")


def rows_from(items):
    rows = []
    for item in items:
        ident = item["id"]
        drop_main, extra = DECISIONS.get(ident, (False, []))
        if not drop_main:
            rows.append((ident, "main", FORMALIZATION_TO_OBLIGATION[item["formalization"]]))
        rows.extend((ident, role, obl) for role, obl in extra)
    return rows


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def canonical(sha, rows):
    # Must match Photon.Check.canonicalObligations.
    return sha + "\n" + "".join(f"{i}\t{r}\t{o}\n" for i, r, o in rows)


def main():
    raw = INVENTORY.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    items = json.loads(raw.decode("utf-8"))["items"]
    ids = [it["id"] for it in items]
    assert len(ids) == 41 and len(set(ids)) == len(ids), "inventory must hold 41 unique PH-* ids"
    assert set(DECISIONS) <= set(ids), "a decision names an unknown id"
    rows = rows_from(items)
    keys = [(i, r) for i, r, _ in rows]
    assert len(set(keys)) == len(keys), "duplicate (id, role)"
    assert all(SAFE.match(i) and SAFE.match(r) for i, r in keys), "unsafe id/role characters"

    body = ",\n".join(f'  ("{i}", "{r}", .{o})' for i, r, o in rows)
    OUTPUT.write_text(
        "-- GENERATED FILE: do not edit by hand.\n"
        "-- Source: obligations/source/paper-inventory.json, generator: obligations/gen_obligations.py,\n"
        "-- exceptions to the 1:1 rule: obligations/decisions.md. Regenerate with\n"
        "--   python -I obligations/gen_obligations.py\n"
        "import Photon.Registry.Types\n\n"
        "namespace Photon.Registry\n\n"
        "/-- SHA-256 of `obligations/source/paper-inventory.json` this table was generated from. -/\n"
        f'def inventorySha256 : String :=\n  "{sha}"\n\n'
        "/-- The obligation table: one `(id, role, obligation)` row per required delivery. -/\n"
        "def obligations : List (String × String × Obligation) := [\n"
        f"{body}\n]\n\n"
        "end Photon.Registry\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {OUTPUT.relative_to(ROOT)}: {len(rows)} rows, inventory sha256 {sha}")
    print(f"fingerprint (FNV-1a 64) 0x{fnv1a64(canonical(sha, rows).encode('utf-8')):016X}")


if __name__ == "__main__":
    main()

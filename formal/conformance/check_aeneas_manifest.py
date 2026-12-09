"""G3 external manifest check for the Aeneas extraction (spec 2026-12-08-lux-v10 §3.3).

Compares the SHA-256 of every `crates/lux-verified-core/src/**/*.rs` (photon-r) and every
`Lux/Rust/*.lean` (lux-formal) with `Lux/Rust/MANIFEST.sha256`. Any changed byte, added file or
removed file fails. Reads the files on every run, so it cannot be fooled by Lake's .olean cache.

Manifest lines: `<sha256>  photon-r/<relpath>` or `<sha256>  lux-formal/<relpath>`, sorted, LF.

  python -I check_aeneas_manifest.py              # check, exit 0 on match, 1 on mismatch
  python -I check_aeneas_manifest.py --write      # rewrite the manifest after a re-extraction
  python -I check_aeneas_manifest.py --self-test  # mutation check of this checker on temp copies
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

LUX_FORMAL = Path(__file__).resolve().parents[1]
RS_SRC = Path("crates/lux-verified-core/src")
PHOTON_R = LUX_FORMAL.parent if (LUX_FORMAL.parent / RS_SRC).is_dir() else LUX_FORMAL.parent / "photon-r"
LEAN_DIR = Path("Lux/Rust")
MANIFEST = LEAN_DIR / "MANIFEST.sha256"


def current(photon_r: Path, lux_formal: Path) -> dict[str, str]:
    files = [("photon-r", photon_r, p) for p in sorted((photon_r / RS_SRC).rglob("*.rs"))]
    files += [("lux-formal", lux_formal, p) for p in sorted((lux_formal / LEAN_DIR).glob("*.lean"))]
    return {
        f"{tag}/{p.relative_to(root).as_posix()}": hashlib.sha256(p.read_bytes()).hexdigest()
        for tag, root, p in files
    }


def read_manifest(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        digest, sep, name = line.partition("  ")
        if not sep or len(digest) != 64 or name in entries:
            raise ValueError(f"{path}:{n}: malformed or duplicate line: {line!r}")
        entries[name] = digest
    return entries


def check(photon_r: Path, lux_formal: Path) -> list[str]:
    """Return one message per discrepancy; empty means PASS."""
    have = current(photon_r, lux_formal)
    if not any(k.startswith("photon-r/") for k in have) or not any(k.startswith("lux-formal/") for k in have):
        return ["no .rs or no .lean files found; wrong roots?"]
    want = read_manifest(lux_formal / MANIFEST)
    errs = [f"missing from disk: {k}" for k in sorted(want.keys() - have.keys())]
    errs += [f"not in manifest: {k}" for k in sorted(have.keys() - want.keys())]
    errs += [f"sha256 mismatch: {k}" for k in sorted(want.keys() & have.keys()) if want[k] != have[k]]
    return errs


def write(photon_r: Path, lux_formal: Path) -> None:
    lines = [f"{d}  {k}\n" for k, d in sorted(current(photon_r, lux_formal).items())]
    (lux_formal / MANIFEST).write_bytes("".join(lines).encode("utf-8"))
    print(f"wrote {len(lines)} entries to {lux_formal / MANIFEST}")


def self_test(photon_r: Path, lux_formal: Path) -> None:
    """Each mutation runs on a fresh temp copy; the real trees are only read."""

    def flip(p: Path) -> None:
        b = bytearray(p.read_bytes())
        b[len(b) // 2] ^= 0x01
        p.write_bytes(bytes(b))

    def touch_new(p: Path) -> None:
        (p.parent / "Extra.lean").write_text("-- stray\n", encoding="utf-8")

    rs = sorted((photon_r / RS_SRC).rglob("*.rs"))[0].relative_to(photon_r)
    lean = sorted((lux_formal / LEAN_DIR).glob("*.lean"))[0].relative_to(lux_formal)
    cases = [
        ("unchanged copy", None, None, True),
        (f"1-byte flip in {rs.as_posix()}", "photon-r", (rs, flip), False),
        (f"1-byte flip in {lean.as_posix()}", "lux-formal", (lean, flip), False),
        (f"deleted {lean.as_posix()}", "lux-formal", (lean, Path.unlink), False),
        ("extra Lux/Rust/Extra.lean", "lux-formal", (lean, touch_new), False),
    ]
    for name, side, mutation, want_pass in cases:
        with tempfile.TemporaryDirectory() as tmp:
            pr, lf = Path(tmp, "photon-r"), Path(tmp, "lux-formal")
            shutil.copytree(photon_r / RS_SRC, pr / RS_SRC)
            shutil.copytree(lux_formal / LEAN_DIR, lf / LEAN_DIR)
            if mutation:
                rel, fn = mutation
                fn((pr if side == "photon-r" else lf) / rel)
            errs = check(pr, lf)
            ok = (not errs) == want_pass
            print(f"[{'ok' if ok else 'FAIL'}] {name}: {'PASS' if not errs else '; '.join(errs)}")
            assert ok, f"self-test case failed: {name}"
    print("self-test: all mutations detected")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photon-r", type=Path, default=PHOTON_R)
    ap.add_argument("--lux-formal", type=Path, default=LUX_FORMAL)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.write:
        write(a.photon_r, a.lux_formal)
        return 0
    if a.self_test:
        self_test(a.photon_r, a.lux_formal)
        return 0
    errs = check(a.photon_r, a.lux_formal)
    for e in errs:
        print(f"FAIL {e}", file=sys.stderr)
    if not errs:
        print(f"PASS {len(current(a.photon_r, a.lux_formal))} files match {a.lux_formal / MANIFEST}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())

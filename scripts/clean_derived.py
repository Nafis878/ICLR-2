"""Delete DERIVED artifacts so a smoke run starts clean.

CLAUDE.md 1 rule 4: never delete or overwrite raw generations - they are the
expensive artifact. This script therefore refuses to touch data/raw/ and, by
default, refuses to touch data/generations/ too. Passing --generations is an
explicit, deliberate act.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SAFE_TO_DELETE = [
    "data/questions", "data/screen", "data/prompts", "data/labels",
    "data/activations", "data/splits",
]
NEVER = ["data/raw"]
GUARDED = ["data/generations"]


def main() -> int:
    p = argparse.ArgumentParser(prog="python scripts/clean_derived.py")
    p.add_argument("--generations", action="store_true",
                   help="ALSO delete data/generations/ (the expensive artifact)")
    p.add_argument("--results", action="store_true", help="also delete results/*.json")
    p.add_argument("--yes", action="store_true", help="do not prompt")
    args = p.parse_args()

    targets = [ROOT / d for d in SAFE_TO_DELETE]
    if args.generations:
        targets += [ROOT / d for d in GUARDED]
    existing = [t for t in targets if t.exists()]

    print("clean_derived will DELETE:")
    for t in existing:
        print(f"   {t.relative_to(ROOT).as_posix()}")
    if args.results:
        print("   results/*.json")
    print("clean_derived will NEVER touch:")
    for d in NEVER:
        print(f"   {d}  (CLAUDE.md 1 rule 4)")
    if not args.generations:
        for d in GUARDED:
            print(f"   {d}  (pass --generations to include it)")

    if not existing and not args.results:
        print("nothing to do")
        return 0
    if not args.yes:
        try:
            if input("proceed? [y/N] ").strip().lower() != "y":
                print("aborted")
                return 1
        except EOFError:
            print("aborted (no tty; pass --yes)")
            return 1

    for t in existing:
        shutil.rmtree(t)
        print(f"deleted {t.relative_to(ROOT).as_posix()}")
    if args.results:
        for f in sorted((ROOT / "results").glob("*.json")):
            f.unlink()
            print(f"deleted {f.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

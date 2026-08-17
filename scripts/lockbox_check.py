"""make lockbox-check — fail the build if anything reads the test split.

CLAUDE.md §1 rule 2: `data/splits/test_questions.json` is not read by any code
until Phase 7, and `make lockbox-check` "greps for test-split reads outside
`src/silentcues/final_eval.py`" and must pass before every commit.

Implemented in Python rather than as a shell grep so it behaves identically on
Windows and Linux, and so the allowlist is explicit and reviewable rather than
buried in a pipeline of `grep -v`.

Exit 0 = clean. Exit 1 = a violation. Exit 2 = the check itself is broken.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Files permitted to mention the lockbox path or the lockbox loader.
ALLOWED = {
    "src/silentcues/final_eval.py",      # the one stage permitted to open it
    "src/silentcues/splits.py",          # defines the path and the guarded loader
    "scripts/lockbox_check.py",          # this file
    "tests/test_splits.py",              # asserts the guard refuses other callers
    "tests/test_lockbox.py",             # asserts this checker works
}

# Patterns that constitute "reading the test split".
PATTERNS = [
    (re.compile(r"test_questions\.json"), "references the lockbox file by name"),
    (re.compile(r"\bTEST_PATH\b"), "references splits.TEST_PATH"),
    (re.compile(r"load_test_groups_LOCKBOX"), "calls the lockbox loader"),
    (re.compile(r"test_groups"), "references the test group list"),
]

SEARCH_GLOBS = ["src/**/*.py", "tests/**/*.py", "scripts/**/*.py", "notebooks/**/*.ipynb"]


def relpath(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def main() -> int:
    files: list[Path] = []
    for g in SEARCH_GLOBS:
        files += sorted(ROOT.glob(g))
    if not files:
        print("lockbox-check: found no files to scan — the check is misconfigured")
        return 2

    violations: list[str] = []
    n_scanned = 0
    for f in files:
        rel = relpath(f)
        if rel in ALLOWED:
            continue
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            print(f"lockbox-check: cannot read {rel}: {exc}")
            return 2
        n_scanned += 1
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat, why in PATTERNS:
                if pat.search(line):
                    violations.append(f"{rel}:{lineno}: {why}\n      {line.strip()[:120]}")

    # The lockbox file itself must not have been read into any results file.
    for res in sorted((ROOT / "results").glob("*.json")):
        text = res.read_text(encoding="utf-8", errors="replace")
        if "test_questions.json" in text or '"test_groups"' in text:
            violations.append(
                f"{relpath(res)}: a results file mentions the lockbox; a stage may have opened it"
            )

    if violations:
        print("lockbox-check: FAIL — the test split must not be read before Phase 7")
        print("               (CLAUDE.md §1 rule 2)")
        for v in violations:
            print(f"   {v}")
        print(f"\n{len(violations)} violation(s). Allowed files: {sorted(ALLOWED)}")
        return 1

    print(f"lockbox-check: OK — {n_scanned} file(s) scanned, no reads of the test split "
          f"outside {len(ALLOWED)} allowlisted files")
    return 0


if __name__ == "__main__":
    sys.exit(main())

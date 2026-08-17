"""make check-report — fail if REPORT.md contains a numeral with no results/ key.

CLAUDE.md §1 rule 1 and the Phase 7 prompt: "add a `make check-report` that fails if
`REPORT.md` contains a numeral that does not resolve to a key" in
`results/paper_numbers.json`.

Implemented now, in Phase 0, rather than at the end. A gate written after the
document it polices tends to get shaped around that document's existing violations.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "REPORT.md"
NUMBERS = ROOT / "results" / "paper_numbers.json"

# Numerals that are structural rather than empirical, and so need no results key.
# Deliberately short: every addition here is a hole in the gate.
EXEMPT = re.compile(
    r"^\d{4}$"          # years
    r"|^[0-9]$"         # single digits: section numbers, list markers
    r"|^0\.05$"         # alpha, fixed by the protocol
    r"|^0\.95$"         # CI level, fixed by the protocol
)

NUMERAL = re.compile(r"-?\d+(?:\.\d+)?")
CODE_FENCE = re.compile(r"^```")
INLINE_CODE = re.compile(r"`[^`]*`")


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def numeral_strings(values) -> set[str]:
    """Every way a number in paper_numbers.json might legitimately be written."""
    out: set[str] = set()
    for v in values:
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, (int, float)):
            out.add(str(v))
            out.add(f"{v:g}")
            if isinstance(v, float):
                for nd in (1, 2, 3, 4):
                    out.add(f"{v:.{nd}f}")
                out.add(f"{v * 100:.1f}")
                out.add(f"{v * 100:.0f}")
        elif isinstance(v, str):
            out.add(v)
    return out


def main() -> int:
    if not REPORT.exists():
        print("check-report: REPORT.md does not exist yet (Phase 7 artifact). Nothing to check.")
        return 0
    if not NUMBERS.exists():
        print(
            "check-report: FAIL - results/paper_numbers.json does not exist, so no numeral in "
            "REPORT.md can resolve to a key. Generate it with final_eval.py first."
        )
        return 1

    allowed = numeral_strings(flatten(json.loads(NUMBERS.read_text(encoding="utf-8"))).values())
    bad: list[str] = []
    in_fence = False
    for lineno, raw in enumerate(REPORT.read_text(encoding="utf-8").splitlines(), 1):
        if CODE_FENCE.match(raw.strip()):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        line = INLINE_CODE.sub(" ", raw)
        for m in NUMERAL.finditer(line):
            tok = m.group(0)
            if EXEMPT.match(tok) or tok in allowed:
                continue
            bad.append(
                f"REPORT.md:{lineno}: numeral {tok!r} does not resolve to a "
                f"results/paper_numbers.json key\n      {raw.strip()[:110]}"
            )

    if bad:
        print(f"check-report: FAIL - {len(bad)} unresolved numeral(s):")
        for b in bad:
            print(f"   {b}")
        return 1
    print("check-report: OK - every numeral in REPORT.md resolves to a paper_numbers.json key")
    return 0


if __name__ == "__main__":
    sys.exit(main())

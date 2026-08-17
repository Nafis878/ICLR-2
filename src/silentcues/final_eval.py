"""Phase 7 - the ONLY module permitted to read the lockbox.

CLAUDE.md 1 rule 2. data/splits/test_questions.json is not read by any code until
Phase 7, and only by this file. make lockbox-check enforces that by scanning the
tree; scripts/lockbox_check.py allowlists exactly this module.

Before opening the lockbox this stage must print, and get human confirmation on,
the full list of decisions that were selected on dev: layer, C, position,
verbalization definition, cue set. Then it runs ONCE. Whatever it returns is the
number in the paper.

The lockbox loader is splits.load_test_groups_LOCKBOX and it requires the caller to
identify itself as "final_eval".
"""

from __future__ import annotations

import sys

from .cli import banner, base_parser, resolve_config

PHASE = 7
STAGE = "final_eval"

NOT_YET = """
final_eval is not implemented yet. It is Phase 7 work and Phase 0 deliberately stops
short of it.

This module exists so that the repo layout in CLAUDE.md 3 is complete and so that
the CLI contract is uniform across stages. It raises rather than returning empty
results, because a stage that silently produces nothing is indistinguishable from a
stage that produced a null finding.

What it needs before it can run:
  * Every confirmatory decision frozen and printed for sign-off.
  * A passing preflight: make test, make lockbox-check, make verify.
  * Human confirmation. This stage must not be runnable unattended, which is why
    Phase 0 leaves it unimplemented rather than implemented-and-guarded.
"""


def main(argv: list[str] | None = None) -> int:
    p = base_parser(STAGE)
    p.add_argument("--i-have-confirmed-the-frozen-decisions", action="store_true")
    args = p.parse_args(argv)
    cfg = resolve_config(args)
    print(banner(STAGE, cfg, args))
    raise NotImplementedError(NOT_YET)


if __name__ == "__main__":
    sys.exit(main())

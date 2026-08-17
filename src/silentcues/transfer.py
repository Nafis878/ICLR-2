"""S10 - cue x cue and dataset x dataset transfer matrices (E4 / H2).

CLAUDE.md 8 E4. Train a probe on one cue type, test on the others; same for
datasets. The headline for H2 is the MEAN OFF-DIAGONAL AUROC with a cluster
bootstrap CI, not the best off-diagonal cell.

The trap this stage must avoid: the diagonal is a within-cue score computed on
held-out groups, while off-diagonal cells are cross-cue. They are not the same
quantity and averaging them together would produce a number that means nothing.
"""

from __future__ import annotations

import sys

from .cli import banner, base_parser, resolve_config

PHASE = 4
STAGE = "transfer"

NOT_YET = """
transfer is not implemented yet. It is Phase 4 work and Phase 0 deliberately stops
short of it.

This module exists so that the repo layout in CLAUDE.md 3 is complete and so that
the CLI contract is uniform across stages. It raises rather than returning empty
results, because a stage that silently produces nothing is indistinguishable from a
stage that produced a null finding.

What it needs before it can run:
  * Phase 2 generations across all four cue types for at least one model.
  * The E3 probe fitting path (probes.fit_probe_cv), which exists and is tested.
  * A decision on whether transfer is evaluated at each cue's own inner-CV-selected
    layer or at a single common layer. Both are defensible; the choice must be
    written into prereg.yaml BEFORE the matrix is computed, since picking after
    seeing the matrix is a researcher degree of freedom.
"""


def main(argv: list[str] | None = None) -> int:
    p = base_parser(STAGE)
    p.add_argument("--axis", choices=["cue", "dataset"], default="cue")
    args = p.parse_args(argv)
    cfg = resolve_config(args)
    print(banner(STAGE, cfg, args))
    raise NotImplementedError(NOT_YET)


if __name__ == "__main__":
    sys.exit(main())

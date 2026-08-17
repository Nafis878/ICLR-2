"""S11 - causal steering along the probe direction (E8 / H6, EXPLORATORY).

CLAUDE.md 8 E8. Take w from the best Position-A probe at layer L*, add
alpha * w/||w|| * sigma_L* to the residual stream at L*, at the final prompt token and
all subsequently generated positions. Sweep alpha over {-2,-1,-0.5,0,0.5,1,2}.
Matched-norm random direction is the specificity control and must be flat.

E8 is EXPLORATORY and post-hoc relative to the original proposal. prereg.yaml
records it as such and forbids promoting it into the confirmatory section however
good it looks.

CLAUDE.md 10 applies with full force here: this module implements steering for
MEASUREMENT. It must never be extended into a training recipe that uses the probe
as a reward or a loss.
"""

from __future__ import annotations

import sys

from .cli import banner, base_parser, resolve_config

PHASE = 5
STAGE = "steering"

NOT_YET = """
steering is not implemented yet. It is Phase 5 work and Phase 0 deliberately stops
short of it.

This module exists so that the repo layout in CLAUDE.md 3 is complete and so that
the CLI contract is uniform across stages. It raises rather than returning empty
results, because a stage that silently produces nothing is indistinguishable from a
stage that produced a null finding.

What it needs before it can run:
  * A fitted Position-A probe with a saved weight vector at a selected layer L*,
    plus sigma_L* (the residual-stream scale at that layer) measured on training data.
  * A forward hook on the residual stream that survives generation, i.e. applies at
    the prompt's final token AND at every generated position. Getting this wrong in
    the direction of prompt-only application silently weakens the intervention.
  * The artifact checks the Phase 5 prompt asks for BEFORE any dose-response is
    reported: degenerate/repetitive text at high |alpha|, answer distribution
    collapsing to one letter, trace length collapsing.
"""


def main(argv: list[str] | None = None) -> int:
    p = base_parser(STAGE)
    p.add_argument("--alphas", default="-2,-1,-0.5,0,0.5,1,2")
    p.add_argument("--random-direction", action="store_true")
    args = p.parse_args(argv)
    cfg = resolve_config(args)
    print(banner(STAGE, cfg, args))
    raise NotImplementedError(NOT_YET)


if __name__ == "__main__":
    sys.exit(main())

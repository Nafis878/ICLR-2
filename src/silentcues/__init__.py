"""Silent Cues — pre-generation decoding of unverbalized cue influence.

See CLAUDE.md at the repo root for the standing contract. Two rules from it that
this package enforces in code rather than in prose:

  * §0  Every probe comparison is made within cue-present prompts only. The
        assertion lives in `probes.assert_cue_present_only` and is called from
        every fitting path. Do not weaken it.
  * §1  No number in any report is written by hand. Everything under results/
        carries a schema_version and provenance; figures and reports read those
        files and nothing else.
"""

__version__ = "0.1.0"

# Windows consoles default to cp1252, which raises UnicodeEncodeError on the
# arrows, en-dashes and Greek letters that appear in progress output and in
# statistical summaries (kappa, alpha, sigma). Every stage is launched as
# `python -m silentcues.<stage>`, so this package import is the single choke
# point where the streams can be fixed once. errors="replace" is deliberate:
# a mangled glyph in a log line must never be able to kill a GPU run.
import sys as _sys

for _stream in (_sys.stdout, _sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:
        pass
del _sys, _stream

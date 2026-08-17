"""Resolve and diff model revision SHAs, and report gating.

Same posture as scripts/resolve_revisions.py: prints, never edits. Also reports
`gated`, because a gated repo is an ACCESS blocker that will not surface until the
first download attempt on a fresh machine — which, on Colab, is the worst possible
moment to discover it.

    python scripts/resolve_model_revisions.py
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "silentcues/0.1 (model revision resolver)"}


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def collect_specs() -> dict[str, str]:
    """Every (repo_id -> pinned revision) referenced by a committed config."""
    out: dict[str, str] = {}
    for cfg_path in sorted((ROOT / "configs").glob("*.yaml")):
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        for m in data.get("models", []) or []:
            if isinstance(m, dict) and "repo_id" in m:
                out[m["repo_id"]] = m.get("revision", "")
    # The tiny model is defined in code, not yaml, so pick it up explicitly.
    sys.path.insert(0, str(ROOT / "src"))
    from silentcues.modeling import TINY_MODEL

    out.setdefault(TINY_MODEL.repo_id, TINY_MODEL.revision)
    return out


def main() -> int:
    specs = collect_specs()
    if not specs:
        print("no model pins found in configs/*.yaml")
        return 0
    problems = 0
    for repo_id, pinned in sorted(specs.items()):
        try:
            d = get_json(f"https://huggingface.co/api/models/{repo_id}")
        except urllib.error.HTTPError as exc:
            print(f"{repo_id}\n    UNRESOLVABLE HTTP {exc.code} — repo id may have moved or be private")
            problems += 1
            continue
        head = d["sha"]
        gated = d.get("gated")
        lic = (d.get("cardData") or {}).get("license")
        print(f"{repo_id}")
        print(f"    pinned  {pinned}")
        print(f"    head    {head}  {'[pin == HEAD]' if head == pinned else '[pin behind HEAD — expected]'}")
        print(f"    licence {lic}   gated={gated}")
        if gated and gated is not False:
            print(f"    ** ACCESS BLOCKER: gated={gated}. Needs an accepted licence and HF_TOKEN "
                  f"before any machine can download it. **")
            problems += 1
        if pinned and head != pinned:
            problems += 0  # pin drift is not a problem; it is the point
    print(f"\n{problems} access/resolution problem(s). Pin-vs-HEAD differences are NOT problems.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

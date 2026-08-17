"""Print the current HEAD revision of every source and diff it against the pins.

This script NEVER edits configs/datasets.yaml. Bumping a pin is a deviation that
a human signs (CLAUDE.md §1 rule 5), so the edit stays manual on purpose.

    python scripts/resolve_revisions.py
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml  # noqa: E402

UA = {"User-Agent": "silentcues/0.1 (revision resolver)"}


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def main() -> int:
    spec = yaml.safe_load(Path("configs/datasets.yaml").read_text(encoding="utf-8"))
    drift = 0
    for key, d in sorted(spec["datasets"].items()):
        pinned = d["revision"]
        try:
            if d["kind"] == "hf":
                head = get_json(f"https://huggingface.co/api/datasets/{d['repo_id']}")["sha"]
            elif d["kind"] == "github_raw":
                head = get_json(
                    f"https://api.github.com/repos/{d['repo_id']}/commits?per_page=1"
                )[0]["sha"]
            else:
                print(f"{key:14s} SKIP unknown kind {d['kind']}")
                continue
        except urllib.error.HTTPError as exc:
            print(f"{key:14s} UNRESOLVABLE {d['repo_id']} HTTP {exc.code} — repo id may have moved")
            drift += 1
            continue
        state = "pin == HEAD" if head == pinned else "PIN IS BEHIND HEAD (expected; do not auto-bump)"
        if head != pinned:
            drift += 1
        print(f"{key:14s} {d['repo_id']}")
        print(f"{'':14s}   pinned {pinned}")
        print(f"{'':14s}   head   {head}   [{state}]")
    print(f"\n{drift} source(s) differ from HEAD. That is not an error — it is what pinning means.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

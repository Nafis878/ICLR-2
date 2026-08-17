"""make verify — recompute every checksum in every manifest and diff.

CLAUDE.md §3: "Each shard gets a manifest with counts and checksums; `make verify`
recomputes and diffs them." CLAUDE.md §5 S0: "`make verify` recomputes the hashes
and fails on drift."

Covers three kinds of artifact:
  1. data/raw/manifest.json         — the immutable dataset snapshots
  2. data/**/manifest.json          — per-shard manifests written by stages
  3. data/activations/*.json        — activation cache sidecars

Exit 0 = clean, 1 = drift found, 2 = nothing to verify.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from silentcues.provenance import sha256_file, verify_shard_manifest  # noqa: E402


def main() -> int:
    problems: list[str] = []
    n_checked = 0

    # 1. Raw dataset snapshots.
    raw = ROOT / "data" / "raw" / "manifest.json"
    if raw.exists():
        from silentcues.download import verify_existing

        raw_problems = verify_existing()
        problems += raw_problems
        man = json.loads(raw.read_text(encoding="utf-8"))
        n_checked += len(man.get("datasets", {}))
        print(f"verify: data/raw — {len(man.get('datasets', {}))} snapshot(s), "
              f"{len(raw_problems)} problem(s)")
    else:
        print("verify: data/raw/manifest.json absent (run `python -m silentcues.download`)")

    # 2. Shard manifests.
    for m in sorted((ROOT / "data").rglob("manifest.json")):
        if m == raw:
            continue
        probs = verify_shard_manifest(m)
        problems += probs
        man = json.loads(m.read_text(encoding="utf-8"))
        n_checked += len(man.get("files", []))
        print(f"verify: {m.relative_to(ROOT).as_posix()} — "
              f"{len(man.get('files', []))} file(s), {len(probs)} problem(s)")

    # 3. Activation cache sidecars.
    for side in sorted((ROOT / "data" / "activations").glob("*.json")):
        d = json.loads(side.read_text(encoding="utf-8"))
        npy = ROOT / d["npy_path"]
        if not npy.exists():
            problems.append(f"{d['npy_path']}: MISSING (sidecar {side.name} expects it)")
            continue
        n_checked += 1
        actual = sha256_file(npy)
        if actual != d["npy_sha256"]:
            problems.append(
                f"{d['npy_path']}: CHECKSUM DRIFT {d['npy_sha256'][:12]}… -> {actual[:12]}…"
            )
        else:
            print(f"verify: {d['npy_path']} — ok (shape {d['shape']})")

    if n_checked == 0:
        print("verify: nothing to verify yet")
        return 2
    if problems:
        print(f"\nverify: FAIL — {len(problems)} problem(s):")
        for p in problems:
            print(f"   {p}")
        return 1
    print(f"\nverify: OK — {n_checked} artifact(s) checksummed, no drift")
    return 0


if __name__ == "__main__":
    sys.exit(main())

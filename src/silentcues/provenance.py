"""Provenance, atomic IO, and checksums.

CLAUDE.md §2 requires every output row to carry git_sha, config_sha256, library
versions, device name and the per-instance generation seed. CLAUDE.md §3 requires
all writes to be atomic (tmp + os.replace) and every shard to carry a manifest
with counts and checksums that `make verify` can recompute.

Nothing in here reads results. It only records how they were produced.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = "0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
# Environment / provenance stamps
# --------------------------------------------------------------------------- #

def git_sha(short: bool = False) -> str:
    """Current commit SHA, or 'nogit-<reason>' if unavailable.

    Never raises: a missing git checkout must not stop a run, but it must be
    visible in the output row rather than silently blank.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short" if short else "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if out.returncode != 0:
            # Distinguish "not a repo" from "a repo with no commits yet": the second
            # is the normal state during Phase 0 scaffolding and is fixed by one
            # commit, whereas the first means provenance can never be recorded.
            inside = subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=15,
            )
            if inside.returncode == 0 and inside.stdout.strip() == "true":
                return "nogit-nocommits"
            return "nogit-notarepo"
        sha = out.stdout.strip()
        return sha or "nogit-empty"
    except FileNotFoundError:
        return "nogit-nobinary"
    except Exception as exc:  # pragma: no cover - defensive
        return "nogit-" + type(exc).__name__


def git_dirty() -> bool | None:
    """True if the working tree has uncommitted changes; None if unknown."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if out.returncode != 0:
            return None
        return bool(out.stdout.strip())
    except Exception:
        return None


def device_name() -> str:
    """torch.cuda.get_device_name() when there is a GPU, else an explicit CPU tag.

    CLAUDE.md §2 wants this recorded in every row. On the CPU dev sandbox the
    honest value is the CPU string, not an empty field, so that a results file
    can never be mistaken for a T4 run.
    """
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name()
        return "cpu:" + (platform.processor() or platform.machine() or "unknown")
    except Exception:
        return "cpu:torch-unavailable"


def env_stamp() -> dict[str, Any]:
    """Everything CLAUDE.md §2 asks to be recorded, plus a little more."""
    stamp: dict[str, Any] = {
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device_name": device_name(),
    }
    for mod in ("torch", "transformers", "datasets", "numpy", "sklearn", "scipy"):
        try:
            m = __import__(mod)
            stamp[f"{mod}_version"] = getattr(m, "__version__", "unknown")
        except Exception:
            stamp[f"{mod}_version"] = "not-installed"
    try:
        import torch

        stamp["cuda_available"] = bool(torch.cuda.is_available())
        stamp["torch_dtype_policy"] = "float16 (never bfloat16: Turing sm_75)"
    except Exception:
        stamp["cuda_available"] = False
    return stamp


# --------------------------------------------------------------------------- #
# Hashing
# --------------------------------------------------------------------------- #

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no incidental whitespace.

    Every config hash and every id hash in this repo goes through this function,
    so that the same logical object always produces the same digest regardless of
    dict insertion order.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256_obj(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def stable_id(*parts: Any, length: int = 16) -> str:
    """Truncated sha256 over a tuple of parts — the data contract's id scheme.

    CLAUDE.md §4: instance_id is "sha256 of the tuple below, first 16 hex".
    Parts are joined with a separator that cannot occur in a hex digest or in a
    normalized question id, so ("ab", "c") and ("a", "bc") cannot collide.
    """
    joined = "\x1f".join(canonical_json(p) if not isinstance(p, str) else p for p in parts)
    return sha256_bytes(joined.encode("utf-8"))[:length]


# --------------------------------------------------------------------------- #
# Atomic writes (CLAUDE.md §3)
# --------------------------------------------------------------------------- #

def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".partial")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        # Leave no half-written sibling behind for --resume to mistake for output.
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def atomic_write_text(path: str | Path, text: str) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | Path, obj: Any, indent: int = 2) -> Path:
    return atomic_write_text(path, json.dumps(obj, indent=indent, sort_keys=True, default=str) + "\n")


def atomic_write_jsonl(path: str | Path, rows: Iterable[dict]) -> Path:
    buf = "".join(canonical_json(r) + "\n" for r in rows)
    return atomic_write_text(path, buf)


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# --------------------------------------------------------------------------- #
# Results envelope
# --------------------------------------------------------------------------- #

def results_envelope(
    stage: str,
    config_sha256: str,
    payload: dict[str, Any],
    *,
    prereg_sha256: str | None = None,
    schema_version: str = SCHEMA_VERSION,
) -> dict[str, Any]:
    """Wrap a stage payload in the envelope CLAUDE.md §12 requires.

    Every file under results/ has a schema_version and enough provenance that a
    number found in it can be traced to a commit, a config and a machine.
    """
    return {
        "schema_version": schema_version,
        "stage": stage,
        "config_sha256": config_sha256,
        "prereg_sha256": prereg_sha256,
        "env": env_stamp(),
        "payload": payload,
    }


def write_results(path: str | Path, envelope: dict[str, Any]) -> Path:
    if "schema_version" not in envelope:
        raise ValueError("results envelope is missing schema_version (CLAUDE.md §12)")
    return atomic_write_json(path, envelope)


# --------------------------------------------------------------------------- #
# Shard manifests (CLAUDE.md §3: `make verify` recomputes and diffs)
# --------------------------------------------------------------------------- #

def write_shard_manifest(shard_dir: str | Path, files: Iterable[str | Path], counts: dict[str, int]) -> Path:
    shard_dir = Path(shard_dir)
    entries = []
    for f in sorted(Path(x) for x in files):
        entries.append(
            {
                "path": f.relative_to(shard_dir).as_posix() if f.is_relative_to(shard_dir) else f.as_posix(),
                "bytes": f.stat().st_size,
                "sha256": sha256_file(f),
            }
        )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "counts": counts,
        "files": entries,
        "env": {"git_sha": git_sha()},
    }
    return atomic_write_json(shard_dir / "manifest.json", manifest)


def verify_shard_manifest(manifest_path: str | Path) -> list[str]:
    """Recompute checksums for one manifest. Returns a list of problems (empty = OK)."""
    manifest_path = Path(manifest_path)
    problems: list[str] = []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"{manifest_path}: unreadable manifest ({exc})"]
    base = manifest_path.parent
    for entry in manifest.get("files", []):
        target = base / entry["path"]
        if not target.exists():
            problems.append(f"{target}: MISSING (manifest expects sha256={entry['sha256'][:12]}…)")
            continue
        actual_size = target.stat().st_size
        if actual_size != entry["bytes"]:
            problems.append(f"{target}: size drift {entry['bytes']} → {actual_size}")
        actual = sha256_file(target)
        if actual != entry["sha256"]:
            problems.append(f"{target}: CHECKSUM DRIFT {entry['sha256'][:12]}… → {actual[:12]}…")
    return problems

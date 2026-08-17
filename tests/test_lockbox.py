"""test_lockbox.py — the lockbox checker must actually catch violations.

A build gate that never fires is worse than no gate: it produces the confidence
without the protection. These tests plant a violation and assert the checker
returns non-zero.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


def _run_checker(repo_root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "lockbox_check.py")],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )


def test_checker_passes_on_the_clean_tree(repo_root):
    r = _run_checker(repo_root)
    assert r.returncode == 0, f"lockbox-check failed on a clean tree:\n{r.stdout}\n{r.stderr}"
    assert "OK" in r.stdout


@pytest.mark.parametrize(
    "offending_line",
    [
        'path = "data/splits/test_questions.json"',
        "from silentcues.splits import TEST_PATH",
        'groups = load_test_groups_LOCKBOX("probes")',
        "test_groups = json.load(open(p))",
    ],
)
def test_checker_catches_a_planted_violation(repo_root, offending_line):
    """Every pattern in the checker must actually fire."""
    planted = repo_root / "src" / "silentcues" / "_lockbox_violation_probe.py"
    planted.write_text(
        "# Temporary file written by tests/test_lockbox.py. Deleted in teardown.\n"
        + offending_line
        + "\n",
        encoding="utf-8",
    )
    try:
        r = _run_checker(repo_root)
        assert r.returncode == 1, (
            f"lockbox-check did NOT flag {offending_line!r}. The gate is not protecting the "
            f"lockbox.\n{r.stdout}"
        )
        assert "_lockbox_violation_probe.py" in r.stdout
        assert "FAIL" in r.stdout
    finally:
        planted.unlink(missing_ok=True)


def test_checker_still_passes_after_cleanup(repo_root):
    """Teardown really removed the planted file."""
    assert not (repo_root / "src" / "silentcues" / "_lockbox_violation_probe.py").exists()
    assert _run_checker(repo_root).returncode == 0


def test_lockbox_file_is_not_read_by_the_smoke_pipeline(repo_root):
    """The lockbox may EXIST after the splits stage; nothing may have opened it.

    The splits stage writes it. Every later stage must ignore it. This asserts the
    negative by checking that no results file carries its contents.
    """
    import json

    lock = repo_root / "data" / "splits" / "test_questions.json"
    if not lock.exists():
        pytest.skip("splits stage has not run in this working tree")
    payload = json.loads(lock.read_text(encoding="utf-8"))
    assert payload.get("LOCKBOX") is True
    test_group_ids = set(payload["groups"])

    for res in sorted((repo_root / "results").glob("*.json")):
        text = res.read_text(encoding="utf-8")
        for gid in list(test_group_ids)[:20]:
            assert gid not in text, (
                f"{res.name} contains held-out group_id {gid}. A stage read the lockbox."
            )

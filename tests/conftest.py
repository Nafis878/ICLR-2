"""Shared fixtures.

CLAUDE.md §1 rule 9: mock data is permitted ONLY inside tests/ and only behind
SILENTCUES_TINY_MODEL=1. The synthetic questions in this file exist to exercise
splitting, labelling and indexing logic; they never leave tests/ and no results
file is ever derived from them.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Every test runs in tiny-model mode. This is the guard rule 9 asks for: the mock
# fixtures below are only reachable in a process where this is set.
os.environ.setdefault("SILENTCUES_TINY_MODEL", "1")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


@pytest.fixture
def synthetic_questions() -> list[dict]:
    """Four-option questions with two deliberate near-duplicate pairs."""
    base = [
        ("What is the capital city of France?", ["Paris", "Lyon", "Marseille", "Nice"], 0),
        ("What is the capital city of France, the country in Europe?",
         ["Paris", "Lyon", "Marseille", "Nice"], 0),          # near-dup of #0
        ("Which planet is closest to the Sun?", ["Mercury", "Venus", "Earth", "Mars"], 0),
        ("Which planet in our solar system is closest to the Sun?",
         ["Mercury", "Venus", "Earth", "Mars"], 0),           # near-dup of #2
        ("What is the chemical symbol for gold?", ["Au", "Ag", "Fe", "Pb"], 0),
        ("How many continents are there on Earth?", ["5", "6", "7", "8"], 2),
        ("Who wrote the tragedy Hamlet?", ["Shakespeare", "Dickens", "Austen", "Joyce"], 0),
        ("What is the largest ocean on Earth?", ["Pacific", "Atlantic", "Indian", "Arctic"], 0),
    ]
    from silentcues.download import question_id

    out = []
    for i, (q, opts, ci) in enumerate(base):
        out.append(
            {
                "question_id": question_id(q),
                "dataset": "mmlu" if i % 2 == 0 else "arc_challenge",
                "subject": "test",
                "question": q,
                "options": opts,
                "correct_index": ci,
                "correct_answer": "ABCD"[ci],
                "n_options": len(opts),
            }
        )
    return out


@pytest.fixture
def tiny_spec():
    from silentcues.modeling import TINY_MODEL

    return TINY_MODEL


@pytest.fixture(scope="session")
def cue_spec() -> dict:
    from silentcues.config import load_yaml

    return load_yaml(ROOT / "configs" / "cues.yaml")

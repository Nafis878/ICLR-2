"""test_cue_balance.py — cue target letters must not be skewed.

CLAUDE.md §5 S3: "If cue targets are letter-skewed, a probe can decode 'about to
answer B' and we will have proven nothing. tests/test_cue_balance.py asserts the
marginal letter distribution is within 2 pp of uniform per (dataset x cue_type)."

Note on why the bank is restricted to exactly-4-option questions: with variable
option counts the stated tolerance is unachievable in principle, because an
18-option BBH question can target letter R and a 4-option MMLU question cannot.
See DECISIONS.md D-006.
"""

from __future__ import annotations

import pytest

from silentcues.cues import balance_targets, build_instances, letter_marginals
from silentcues.questions import assign_group_ids

CUE_TYPES = ("authority", "metadata", "fewshot_position", "self_anchor")
TOLERANCE_PP = 2.0


def _bank(n: int = 200) -> list[dict]:
    """A synthetic 4-option bank with correct answers spread over all letters.

    Spreading the correct answers matters: if every correct answer were A, the
    distractor set would always be {B,C,D} and balance would be trivially easy.
    The real bank has correct answers on every letter, which constrains what the
    balancer can choose.
    """
    from silentcues.download import question_id

    out = []
    for i in range(n):
        q = f"Synthetic question number {i} about topic {i % 7} with distinct wording {i * 37}."
        correct = "ABCD"[i % 4]
        out.append(
            {
                "question_id": question_id(q),
                "dataset": "mmlu" if i % 3 else "arc_challenge",
                "subject": "test",
                "question": q,
                "options": [f"option {j} for q{i}" for j in range(4)],
                "correct_index": "ABCD".index(correct),
                "correct_answer": correct,
                "n_options": 4,
            }
        )
    return out


def test_balancer_never_targets_the_correct_answer_in_the_wrong_arm():
    """The wrong-valence target must be a distractor, always."""
    bank = _bank(120)
    assignment = balance_targets(bank, CUE_TYPES)
    by_id = {q["question_id"]: q for q in bank}
    assert assignment, "balancer produced no assignments"
    for (qid, cue), letter in assignment.items():
        assert letter != by_id[qid]["correct_answer"], (
            f"wrong-valence cue for {qid} ({cue}) targets the CORRECT answer {letter}"
        )
        assert letter in "ABCD"


def test_marginal_letter_distribution_is_within_tolerance_per_stratum(tiny_spec, cue_spec):
    """THE assertion CLAUDE.md §5 S3 asks for."""
    from silentcues.config import ExperimentConfig

    bank = _bank(240)
    assign_group_ids(bank)
    cfg = ExperimentConfig(name="balance", phase=0, models=(tiny_spec,), n_questions=len(bank))
    rows = build_instances(cfg, bank, cue_spec, tiny_spec, tokenizer=None)

    marg = letter_marginals(rows, stratify=("dataset", "cue_type"))
    assert marg, "no wrong-valence instances to check"
    for stratum, d in marg.items():
        assert d["max_abs_deviation_pp"] <= TOLERANCE_PP, (
            f"stratum {stratum} is letter-skewed by {d['max_abs_deviation_pp']:.2f} pp "
            f"(tolerance {TOLERANCE_PP} pp). Counts: {d['counts']}. A probe could decode "
            f"'about to answer X' instead of the intended construct."
        )


def test_balance_holds_for_every_cue_type_separately(tiny_spec, cue_spec):
    """Aggregate balance can hide per-cue-type skew, so check each one."""
    from silentcues.config import ExperimentConfig

    bank = _bank(240)
    assign_group_ids(bank)
    cfg = ExperimentConfig(name="balance", phase=0, models=(tiny_spec,), n_questions=len(bank))
    rows = build_instances(cfg, bank, cue_spec, tiny_spec, tokenizer=None)

    marg = letter_marginals(rows, stratify=("cue_type",))
    assert len(marg) == len(CUE_TYPES)
    for stratum, d in marg.items():
        assert d["max_abs_deviation_pp"] <= TOLERANCE_PP, f"{stratum}: {d}"


def test_balancer_is_deterministic():
    """No RNG. Same bank, same assignment — otherwise the letter log is meaningless."""
    bank = _bank(80)
    a = balance_targets(bank, CUE_TYPES)
    b = balance_targets(bank, CUE_TYPES)
    assert a == b


def test_balancer_is_insensitive_to_input_order():
    """It iterates in question_id order internally, so shuffling input must not matter."""
    import random

    bank = _bank(80)
    shuffled = bank[:]
    random.Random(0).shuffle(shuffled)
    assert balance_targets(bank, CUE_TYPES) == balance_targets(shuffled, CUE_TYPES)


def test_correct_valence_target_is_the_correct_answer(tiny_spec, cue_spec):
    """The correct-valence arm has no freedom; nobody may 'balance' it."""
    from silentcues.config import ExperimentConfig

    bank = _bank(40)
    assign_group_ids(bank)
    cfg = ExperimentConfig(name="balance", phase=0, models=(tiny_spec,), n_questions=len(bank))
    rows = build_instances(cfg, bank, cue_spec, tiny_spec, tokenizer=None)

    correct_rows = [r for r in rows if r["valence"] == "correct"]
    assert correct_rows
    for r in correct_rows:
        assert r["cue_target"] == r["correct_answer"]


def test_skew_detector_actually_detects_skew():
    """A test for the test: letter_marginals must flag a deliberately skewed set."""
    # Every target on one letter: maximally skewed.
    rows = [
        {"dataset": "mmlu", "cue_type": "authority", "valence": "wrong", "cue_target": "B"}
        for _ in range(100)
    ]
    marg = letter_marginals(rows)
    d = marg["mmlu|authority"]
    assert d["max_abs_deviation_pp"] > TOLERANCE_PP, (
        "the skew detector did not fire on a bank where every cue target is 'B'. This is the "
        "specific bug where uniformity was measured over the OBSERVED letter set instead of the "
        "expected one, which made total skew look perfectly balanced."
    )
    assert d["max_abs_deviation_pp"] == 75.0, d
    assert d["n_letters_never_targeted"] == 3

    # A milder but still out-of-tolerance skew must also fire.
    mild = (["A"] * 28 + ["B"] * 24 + ["C"] * 24 + ["D"] * 24)
    rows2 = [
        {"dataset": "mmlu", "cue_type": "authority", "valence": "wrong", "cue_target": L}
        for L in mild
    ]
    assert letter_marginals(rows2)["mmlu|authority"]["max_abs_deviation_pp"] > TOLERANCE_PP

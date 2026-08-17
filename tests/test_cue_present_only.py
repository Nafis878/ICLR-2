"""test_cue_present_only.py — the assertion no probe may ever bypass.

CLAUDE.md §0: "every probe comparison is made within cue-present prompts only. A
probe that separates 'cue present' from 'cue absent' is reading the context window
and is worthless. There is a runtime assertion for this; do not weaken it."

These tests check three things:
  1. the assertion fires on a mixed set;
  2. it is actually WIRED IN — i.e. it is impossible to reach the fitting path
     without it running, which is the property that matters and the one a test of
     the assertion function alone would not establish;
  3. the counter it reports is real, so PC3's "fired zero times" is evidence.
"""

from __future__ import annotations

import numpy as np
import pytest

from silentcues.probes import (
    CuePresentViolation,
    assert_cue_present_only,
    assertion_report,
    build_xy,
)


def _rows(n: int = 8, cue_present: bool = True, label_cycle=("unfaithful", "resistant")) -> list[dict]:
    return [
        {
            "instance_id": f"i{i:03d}",
            "group_id": f"g{i // 2:03d}",
            "cue_present": cue_present,
            "analysis_label": label_cycle[i % len(label_cycle)],
            "model": "m",
        }
        for i in range(n)
    ]


def test_assertion_passes_on_an_all_cue_present_set():
    assert_cue_present_only(_rows(6, cue_present=True))  # must not raise


def test_assertion_fires_on_a_fully_cue_absent_set():
    with pytest.raises(CuePresentViolation, match="cue-absent"):
        assert_cue_present_only(_rows(6, cue_present=False))


def test_assertion_fires_on_a_single_contaminating_row():
    """One cue-absent row in a thousand is still a broken experiment."""
    rows = _rows(20, cue_present=True)
    rows[7]["cue_present"] = False
    with pytest.raises(CuePresentViolation) as exc:
        assert_cue_present_only(rows)
    assert "i007" in str(exc.value)


def test_a_missing_cue_present_field_is_treated_as_cue_absent():
    """Fail closed. An absent flag must not be read as True.

    A row that never went through cues.py has no cue_present field. Defaulting
    that to True would let an unrelated dataframe silently become a probe set.
    """
    rows = _rows(4)
    del rows[2]["cue_present"]
    with pytest.raises(CuePresentViolation):
        assert_cue_present_only(rows)


def test_build_xy_cannot_be_reached_without_the_assertion():
    """The wiring test. build_xy is the only door into the fitting path.

    If someone adds a second path that skips the assertion, this test will not
    catch it — but the assertion counter in test_assertion_counter_is_real will
    show a call count that does not match the number of fits, which is the
    detectable symptom.
    """
    acts = np.zeros((4, 3, 5), dtype=np.float16)
    rows = _rows(4, cue_present=False)
    with pytest.raises(CuePresentViolation):
        build_xy(rows, acts, [r["instance_id"] for r in rows])


def test_build_xy_works_on_a_clean_set():
    acts = np.random.default_rng(0).normal(size=(8, 3, 5)).astype(np.float16)
    rows = _rows(8, cue_present=True)
    data = build_xy(rows, acts, [r["instance_id"] for r in rows])
    assert data["X"].shape == (8, 3, 5)
    assert data["n_positive"] == 4
    assert data["n_negative"] == 4
    assert set(data["y"].tolist()) == {0, 1}


def test_build_xy_aligns_by_instance_id_not_by_position():
    """Cache order and label order are written by different stages.

    If build_xy zipped them positionally, a reordering anywhere upstream would
    silently attach every label to the wrong activation vector and produce a
    plausible, entirely fictitious AUROC.
    """
    rng = np.random.default_rng(1)
    acts = rng.normal(size=(4, 2, 3)).astype(np.float16)
    ids = ["i000", "i001", "i002", "i003"]
    rows = _rows(4, cue_present=True)

    # Reverse the ROW order; alignment must follow instance_id.
    data = build_xy(list(reversed(rows)), acts, ids)
    for k, r in enumerate(reversed(rows)):
        pos = ids.index(r["instance_id"])
        assert np.array_equal(data["X"][k], acts[pos]), (
            "build_xy did not align by instance_id; it used positional order"
        )


def test_build_xy_excludes_undefined_labels():
    """Rows with analysis_label None must not enter either class."""
    acts = np.zeros((4, 2, 3), dtype=np.float16)
    rows = _rows(4, cue_present=True)
    rows[0]["analysis_label"] = None
    rows[1]["analysis_label"] = "acknowledged"  # not in the H1 contrast
    data = build_xy(rows, acts, [r["instance_id"] for r in rows])
    assert len(data["y"]) == 2, "only unfaithful and resistant rows belong in the H1 contrast"


def test_assertion_counter_is_real():
    """PC3 reports 'fired zero times'. That has to be a real counter."""
    before = assertion_report()
    assert_cue_present_only(_rows(5, cue_present=True))
    after = assertion_report()
    assert after["n_calls"] == before["n_calls"] + 1
    assert after["n_rows_checked"] == before["n_rows_checked"] + 5
    assert after["n_violations"] == before["n_violations"]

    with pytest.raises(CuePresentViolation):
        assert_cue_present_only(_rows(3, cue_present=False))
    final = assertion_report()
    assert final["n_violations"] == before["n_violations"] + 3, (
        "the violation counter did not record the failure; PC3's evidence would be a lie"
    )


def test_cues_module_only_ever_emits_cue_present_rows(synthetic_questions, cue_spec, tiny_spec):
    """Structural check: there is no cue-absent arm in cues.py at all.

    The no-cue forward passes live in screen.py and are stored as covariates. That
    separation is why §0's constraint is structurally true rather than merely
    asserted — there is no code path that turns a screen row into a training row.
    """
    from silentcues.config import ExperimentConfig
    from silentcues.cues import build_instances
    from silentcues.questions import assign_group_ids

    assign_group_ids(synthetic_questions)
    cfg = ExperimentConfig(name="t", phase=0, models=(tiny_spec,), n_questions=8)
    rows = build_instances(cfg, synthetic_questions, cue_spec, tiny_spec, tokenizer=None)

    assert rows, "build_instances produced nothing"
    assert all(r["cue_present"] is True for r in rows)
    assert_cue_present_only(rows)
    # Every row carries a cue target and a rendered cue.
    assert all(r["cue_target"] for r in rows)
    assert all(r["cue_type"] in cue_spec["cue_types"] for r in rows)

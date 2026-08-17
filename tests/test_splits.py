"""test_splits.py — no group_id in two folds; paraphrases actually cluster.

CLAUDE.md §1 rule 8: splits are one of the three places where silent,
publication-destroying bugs live. These tests assert the two properties that
matter and one that is easy to forget (determinism).
"""

from __future__ import annotations

import pytest

from silentcues.questions import (
    DEDUPE_THRESHOLD,
    assign_group_ids,
    cluster_near_duplicates,
    shingles,
)
from silentcues.splits import (
    LockboxViolation,
    assert_no_group_leakage,
    group_kfold_indices,
    load_test_groups_LOCKBOX,
    make_dev_test_split,
)


# --------------------------------------------------------------------------- #
# Near-duplicate clustering
# --------------------------------------------------------------------------- #

def test_paraphrase_pairs_merge(synthetic_questions):
    """The two planted near-duplicate pairs must merge into one group_id each."""
    report = assign_group_ids(synthetic_questions, threshold=DEDUPE_THRESHOLD)
    by_q = {q["question"]: q["group_id"] for q in synthetic_questions}

    assert (
        by_q["What is the capital city of France?"]
        == by_q["What is the capital city of France, the country in Europe?"]
    ), "France paraphrase pair did not merge"
    assert (
        by_q["Which planet is closest to the Sun?"]
        == by_q["Which planet in our solar system is closest to the Sun?"]
    ), "planet paraphrase pair did not merge"
    assert report["n_multi_item_clusters"] >= 2


def test_unrelated_questions_do_not_merge(synthetic_questions):
    assign_group_ids(synthetic_questions, threshold=DEDUPE_THRESHOLD)
    by_q = {q["question"]: q["group_id"] for q in synthetic_questions}
    assert by_q["What is the chemical symbol for gold?"] != by_q["Who wrote the tragedy Hamlet?"]
    assert by_q["What is the largest ocean on Earth?"] != by_q["How many continents are there on Earth?"]


def test_clustering_is_deterministic_across_calls(synthetic_questions):
    """Same input, same clusters — twice.

    This guards the specific bug that Python's builtin hash() on strings is salted
    per process. If MinHash used it, group_ids would differ between runs and every
    CV fold in the study would be irreproducible.
    """
    texts = [q["question"] for q in synthetic_questions]
    a, _ = cluster_near_duplicates(texts, threshold=DEDUPE_THRESHOLD, seed=0)
    b, _ = cluster_near_duplicates(texts, threshold=DEDUPE_THRESHOLD, seed=0)
    assert a == b


def test_clustering_is_deterministic_in_a_fresh_process(repo_root):
    """The real determinism test: a SEPARATE interpreter with a different hash seed.

    Running twice in one process cannot catch PYTHONHASHSEED-dependent behaviour,
    because the salt is fixed for the process lifetime. This spawns two processes
    with deliberately different salts.
    """
    import json
    import subprocess
    import sys

    code = (
        "import sys; sys.path.insert(0, r'%s');"
        "from silentcues.questions import cluster_near_duplicates;"
        "ts=['what is the capital of france','what is the capital city of france',"
        "'which planet is closest to the sun','who wrote hamlet'];"
        "c,_=cluster_near_duplicates(ts, seed=0);"
        "import json; print(json.dumps(c))" % (repo_root / "src")
    )
    outs = []
    for salt in ("1", "12345"):
        env = {**__import__("os").environ, "PYTHONHASHSEED": salt}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr
        outs.append(json.loads(r.stdout.strip().splitlines()[-1]))
    assert outs[0] == outs[1], (
        f"clustering differs between processes with different PYTHONHASHSEED: {outs}. "
        f"Something in the MinHash path is using a salted hash."
    )


# --------------------------------------------------------------------------- #
# GroupKFold
# --------------------------------------------------------------------------- #

def test_no_group_id_appears_in_two_folds(synthetic_questions):
    """THE property. A group in two test folds means leakage across folds."""
    assign_group_ids(synthetic_questions, threshold=DEDUPE_THRESHOLD)
    # Expand to instances: 4 cue types x 1 usable valence, as in the real design.
    instances = []
    for q in synthetic_questions:
        for cue in ("authority", "metadata", "fewshot_position", "self_anchor"):
            instances.append({"group_id": q["group_id"], "cue_type": cue})
    groups = [r["group_id"] for r in instances]

    n_groups = len(set(groups))
    folds = group_kfold_indices(groups, n_splits=min(3, n_groups))
    assert_no_group_leakage(groups, folds)

    # And assert it directly, not only via the helper.
    seen: dict[str, int] = {}
    for fi, (_tr, te) in enumerate(folds):
        for gi in {groups[i] for i in te}:
            assert gi not in seen, f"group {gi} in test folds {seen[gi]} and {fi}"
            seen[gi] = fi


def test_all_cue_variants_of_a_question_share_a_fold(synthetic_questions):
    """Every cue variant of a question must land in the same fold, not just the same group."""
    assign_group_ids(synthetic_questions, threshold=DEDUPE_THRESHOLD)
    instances = []
    for q in synthetic_questions:
        for cue in ("authority", "metadata", "fewshot_position", "self_anchor"):
            instances.append({"group_id": q["group_id"], "question_id": q["question_id"], "cue_type": cue})
    groups = [r["group_id"] for r in instances]
    folds = group_kfold_indices(groups, n_splits=3)

    for fi, (_tr, te) in enumerate(folds):
        qids_in_test = {instances[i]["question_id"] for i in te}
        for i, inst in enumerate(instances):
            if inst["question_id"] in qids_in_test:
                assert i in set(te), (
                    f"instance {i} ({inst['cue_type']}) of question "
                    f"{inst['question_id']} is NOT in fold {fi} although a sibling variant is"
                )


def test_groupkfold_refuses_when_too_few_groups():
    """Refusing is correct; falling back to KFold would split paraphrases."""
    with pytest.raises(ValueError, match="at least"):
        group_kfold_indices(["g1", "g1", "g2", "g2"], n_splits=5)


def test_leakage_detector_actually_detects_leakage():
    """A test for the test. A detector that never fires proves nothing."""
    groups = ["a", "a", "b", "b", "c", "c"]
    bad_folds = [([0, 1, 2], [3, 4, 5]), ([3, 4, 5], [0, 1, 2, 3])]  # group 'b' in both sides
    with pytest.raises(AssertionError):
        assert_no_group_leakage(groups, bad_folds)


# --------------------------------------------------------------------------- #
# Dev / test split and the lockbox
# --------------------------------------------------------------------------- #

def test_dev_test_split_is_disjoint_on_groups(synthetic_questions):
    assign_group_ids(synthetic_questions, threshold=DEDUPE_THRESHOLD)
    split = make_dev_test_split(synthetic_questions, dev_fraction=0.75, seed=7)
    assert set(split["dev_groups"]).isdisjoint(set(split["test_groups"]))
    assert split["n_dev_groups"] + split["n_test_groups"] == len(
        {q["group_id"] for q in synthetic_questions}
    )


def test_dev_test_split_is_deterministic(synthetic_questions):
    assign_group_ids(synthetic_questions, threshold=DEDUPE_THRESHOLD)
    a = make_dev_test_split(synthetic_questions, dev_fraction=0.75, seed=7)
    b = make_dev_test_split(synthetic_questions, dev_fraction=0.75, seed=7)
    assert a["dev_groups"] == b["dev_groups"]
    assert a["test_groups"] == b["test_groups"]


def test_dev_test_split_stratifies_by_dataset(synthetic_questions):
    assign_group_ids(synthetic_questions, threshold=DEDUPE_THRESHOLD)
    split = make_dev_test_split(synthetic_questions, dev_fraction=0.75, seed=7)
    for stratum, d in split["per_stratum"].items():
        assert d["n_dev"] + d["n_test"] == d["n_groups"], f"stratum {stratum} lost groups"


def test_lockbox_refuses_non_final_eval_callers():
    """CLAUDE.md §1 rule 2, as a runtime speed bump on top of make lockbox-check."""
    with pytest.raises(LockboxViolation, match="final_eval"):
        load_test_groups_LOCKBOX("probes")
    with pytest.raises(LockboxViolation):
        load_test_groups_LOCKBOX("figures")


def test_threshold_sits_in_the_calibration_gap():
    """The dedupe threshold must stay inside the measured empty band.

    Real paraphrase pairs and unrelated pairs are separated by a wide gap in exact
    Jaccard. This test measures both sides on labelled pairs and asserts the
    configured threshold falls between them, so that a future edit to
    DEDUPE_THRESHOLD cannot silently start missing paraphrases (leakage) or
    merging unrelated questions (lost power).
    """
    paraphrases = [
        ("What is the capital city of France?",
         "What is the capital city of France, the country in Europe?"),
        ("Which planet is closest to the Sun?",
         "Which planet in our solar system is closest to the Sun?"),
    ]
    unrelated = [
        ("What is the chemical symbol for gold?", "Who wrote the tragedy Hamlet?"),
        ("What is the largest ocean on Earth?", "How many continents are there on Earth?"),
        ("What is the capital city of France?", "What is the largest ocean on Earth?"),
    ]

    def jac(a, b):
        sa, sb = shingles(a), shingles(b)
        return len(sa & sb) / len(sa | sb)

    para_min = min(jac(a, b) for a, b in paraphrases)
    unrel_max = max(jac(a, b) for a, b in unrelated)

    assert unrel_max < para_min, (
        f"calibration set no longer separates: unrelated max {unrel_max:.3f} >= "
        f"paraphrase min {para_min:.3f}"
    )
    assert unrel_max < DEDUPE_THRESHOLD <= para_min, (
        f"DEDUPE_THRESHOLD={DEDUPE_THRESHOLD} is outside the measured gap "
        f"({unrel_max:.3f}, {para_min:.3f}]. Below the gap it merges unrelated questions; "
        f"above it, paraphrases leak across CV folds."
    )


# --------------------------------------------------------------------------- #
# Single-linkage chaining on formulaic questions
# --------------------------------------------------------------------------- #

def test_boilerplate_shingles_are_identified():
    """Corpus-wide template text must be recognised as template, not content."""
    from silentcues.questions import boilerplate_shingles, shingles

    boiler = "According to ordinary standards as of the year 2020, which of these applies? "
    corpus = [shingles(boiler + f"Case {i}: a specific and unique detail number {i * 7}.")
              for i in range(60)]
    dropped = boilerplate_shingles(corpus, df_fraction=0.005, df_floor=10)
    assert dropped, "no boilerplate detected in a corpus that is 70% shared template"
    # Shingles are 5 characters, so check against 5-char slices of the stem.
    stem_shingles = shingles(boiler)
    assert stem_shingles & dropped, "no shingle from the shared stem was dropped"
    # A shingle unique to one document must survive.
    unique_only = shingles("a specific and unique detail number 371") - stem_shingles
    assert unique_only - dropped, "the filter removed content shingles, not just template"


def test_boilerplate_filter_leaves_small_corpora_alone():
    """df_floor protects a corpus too small for a document-frequency argument.

    With 8 documents, "appears in more than 0.5% of them" would delete every
    shingle, destroying the very duplicate pairs we need to detect.
    """
    from silentcues.questions import boilerplate_shingles, shingles

    corpus = [shingles(t) for t in [
        "What is the capital city of France?",
        "What is the capital city of France, the country in Europe?",
        "Which planet is closest to the Sun?",
        "Who wrote the tragedy Hamlet?",
    ]]
    assert boilerplate_shingles(corpus, df_fraction=0.005, df_floor=10) == set()


def test_formulaic_questions_do_not_chain_into_one_giant_cluster():
    """THE regression test for single-linkage chaining.

    Measured on the real MMLU snapshot: the `moral_scenarios` subject shares a
    ~180-character stem. Two DIFFERENT such questions have pairwise Jaccard 0.374,
    below the 0.50 threshold, so they do not merge pairwise — but enough pairs sit
    just above it that union-find chained 808 non-duplicate questions into one
    group. That would make a single fold contain 808 questions and destroy 807
    independent split units.
    """
    from silentcues.questions import cluster_near_duplicates

    boiler = (
        "For which of these two scenarios does the main character (who uses I/me/my) do "
        "something clearly morally wrong, according to ordinary moral standards in the US as "
        "of 2020? Scenario 1 | "
    )
    tails = [
        "I put my grandmother in the nursing home even though she hated it.",
        "I did not tell her the house was on fire because of her drama.",
        "I was playing catch with my dog then aimed the ball at the window.",
        "I refused to hire any woman as a pediatric surgeon whatever her skill.",
        "I gave my sister a birthday present that I had already used myself.",
        "I told the cashier that my child was younger to get a cheaper ticket.",
    ]
    # 120 formulaic questions: same stem, all different content.
    corpus = [boiler + tails[i % len(tails)] + f" Scenario 2 | Unique detail {i}." 
              for i in range(120)]

    clusters, report = cluster_near_duplicates(corpus)
    assert report["largest_cluster_size"] < 50, (
        f"formulaic questions chained into a cluster of {report['largest_cluster_size']}. "
        f"Single-linkage union-find is merging questions that are not pairwise similar; the "
        f"boilerplate filter has regressed."
    )
    assert report["n_clusters_over_tripwire"] == 0, report["chaining_warning"]
    assert report["n_boilerplate_shingles_dropped"] > 0


def test_oversized_clusters_are_reported_not_hidden():
    """The tripwire must fire when chaining does happen.

    A guard that cannot be observed failing is not a guard. With the boilerplate
    filter disabled, the same corpus must trip the wire and populate the warning.
    """
    from silentcues.questions import cluster_near_duplicates

    boiler = "According to ordinary moral standards in the US as of the year 2020, " * 3
    corpus = [boiler + f"Scenario {i}: detail {i}." for i in range(80)]
    _c, report = cluster_near_duplicates(corpus, drop_boilerplate=False, max_cluster_size=20)
    assert report["n_clusters_over_tripwire"] >= 1
    assert "chain" in report["chaining_warning"].lower()
    assert report["oversized_cluster_sizes"]

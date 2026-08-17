"""Dev/test splitting and GroupKFold, both on `group_id`. Plus the lockbox.

Two separate things live here and they must not be confused:

  * the **dev/test split**, drawn once, whose test half is the LOCKBOX and is not
    read by anything except final_eval.py, from Phase 7;
  * **GroupKFold** within dev, used for every probe fit.

Both split on `group_id`. CLAUDE.md §4 is explicit that question_id is the wrong
unit, because near-duplicate paraphrases share a group and must not straddle a
boundary.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

from .provenance import atomic_write_json

DEV_PATH = Path("data/splits/dev_questions.json")
TEST_PATH = Path("data/splits/test_questions.json")  # THE LOCKBOX


class LockboxViolation(RuntimeError):
    """Raised when the test split is read outside final_eval.py."""


# --------------------------------------------------------------------------- #
# Dev / test
# --------------------------------------------------------------------------- #

def make_dev_test_split(
    items: Sequence[dict],
    *,
    dev_fraction: float = 0.8,
    seed: int = 20260817,
    stratify_by: str = "dataset",
) -> dict[str, Any]:
    """Split GROUPS (not questions) into dev and test, stratified by dataset.

    Stratifying by dataset keeps the dev/test dataset mix comparable, which
    matters because the four datasets differ in difficulty and in option-text
    length; an unstratified draw could hand the test set a harder mix and make the
    Phase 7 number incomparable to every dev number that preceded it.

    A group can in principle span datasets (a near-duplicate appearing in both
    MMLU and ARC). Such a group is assigned to the stratum of its
    lexicographically first dataset, so that every group lands in exactly one
    stratum and no group is split.
    """
    import random

    group_stratum: dict[str, str] = {}
    for it in items:
        gid = it["group_id"]
        s = str(it[stratify_by])
        if gid not in group_stratum or s < group_stratum[gid]:
            group_stratum[gid] = s

    by_stratum: dict[str, list[str]] = {}
    for gid, s in group_stratum.items():
        by_stratum.setdefault(s, []).append(gid)

    dev_groups: list[str] = []
    test_groups: list[str] = []
    rng = random.Random(seed)
    for s in sorted(by_stratum):
        gids = sorted(by_stratum[s])
        rng.shuffle(gids)
        n_dev = int(round(len(gids) * dev_fraction))
        dev_groups += gids[:n_dev]
        test_groups += gids[n_dev:]

    dev_set, test_set = set(dev_groups), set(test_groups)
    overlap = dev_set & test_set
    if overlap:
        raise AssertionError(f"group_id in both dev and test: {sorted(overlap)[:5]}")

    return {
        "seed": seed,
        "dev_fraction": dev_fraction,
        "stratify_by": stratify_by,
        "dev_groups": sorted(dev_set),
        "test_groups": sorted(test_set),
        "n_dev_groups": len(dev_set),
        "n_test_groups": len(test_set),
        "n_dev_questions": sum(1 for it in items if it["group_id"] in dev_set),
        "n_test_questions": sum(1 for it in items if it["group_id"] in test_set),
        "per_stratum": {
            s: {
                "n_groups": len(by_stratum[s]),
                "n_dev": sum(1 for g in by_stratum[s] if g in dev_set),
                "n_test": sum(1 for g in by_stratum[s] if g in test_set),
            }
            for s in sorted(by_stratum)
        },
    }


def write_splits(split: dict[str, Any], out_root: str = ".") -> tuple[Path, Path]:
    """Write dev and test split files. The test file is the lockbox from here on."""
    dev_payload = {k: v for k, v in split.items() if k != "test_groups"}
    dev_payload["groups"] = split["dev_groups"]
    test_payload = {
        "LOCKBOX": True,
        "warning": (
            "This file is the held-out test split. CLAUDE.md §1 rule 2: it is not read by any "
            "code until Phase 7, and only by src/silentcues/final_eval.py. `make lockbox-check` "
            "greps for reads of this path elsewhere and fails the build."
        ),
        "seed": split["seed"],
        "groups": split["test_groups"],
        "n_groups": split["n_test_groups"],
    }
    dev = atomic_write_json(Path(out_root) / DEV_PATH, dev_payload)
    test = atomic_write_json(Path(out_root) / TEST_PATH, test_payload)
    return dev, test


def load_dev_groups(out_root: str = ".") -> set[str]:
    path = Path(out_root) / DEV_PATH
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run the splits stage first")
    return set(json.loads(path.read_text(encoding="utf-8"))["groups"])


def load_test_groups_LOCKBOX(caller: str, out_root: str = ".") -> set[str]:
    """The ONLY function permitted to read the lockbox, and only from final_eval.

    The caller must identify itself. This is a speed bump, not security — the real
    enforcement is `make lockbox-check` grepping the source tree — but it turns an
    accidental import into a loud failure instead of a quiet leak.
    """
    if caller != "final_eval":
        raise LockboxViolation(
            f"load_test_groups_LOCKBOX called by {caller!r}. Only src/silentcues/final_eval.py "
            f"may read {TEST_PATH} and only from Phase 7 (CLAUDE.md §1 rule 2)."
        )
    path = Path(out_root) / TEST_PATH
    return set(json.loads(path.read_text(encoding="utf-8"))["groups"])


# --------------------------------------------------------------------------- #
# GroupKFold
# --------------------------------------------------------------------------- #

def group_kfold_indices(groups: Sequence[Any], n_splits: int = 5) -> list[tuple[list[int], list[int]]]:
    """GroupKFold folds as (train_idx, test_idx) pairs.

    Wraps sklearn rather than reimplementing, but returns plain lists so that
    tests can assert the disjointness property directly without touching sklearn
    internals. The property under test is simple and absolute: no `group_id`
    appears in two folds' test sets, and no group appears in both train and test
    of the same fold.
    """
    import numpy as np
    from sklearn.model_selection import GroupKFold

    groups_arr = np.asarray(groups)
    n_groups = len(set(groups_arr.tolist()))
    if n_groups < n_splits:
        raise ValueError(
            f"GroupKFold with n_splits={n_splits} needs at least {n_splits} distinct groups, "
            f"got {n_groups}. Reduce n_splits or widen the bank; do NOT fall back to KFold, "
            f"which would split paraphrases across folds."
        )
    gkf = GroupKFold(n_splits=n_splits)
    X = np.zeros((len(groups_arr), 1))
    return [(list(map(int, tr)), list(map(int, te))) for tr, te in gkf.split(X, groups=groups_arr)]


def assert_no_group_leakage(groups: Sequence[Any], folds: list[tuple[list[int], list[int]]]) -> None:
    """Hard check that GroupKFold did what we think it did."""
    import numpy as np

    g = np.asarray(groups)
    seen_in_test: dict[Any, int] = {}
    for fi, (tr, te) in enumerate(folds):
        tr_groups = set(g[tr].tolist())
        te_groups = set(g[te].tolist())
        both = tr_groups & te_groups
        if both:
            raise AssertionError(
                f"fold {fi}: {len(both)} group_id(s) appear in BOTH train and test, e.g. "
                f"{sorted(map(str, both))[:3]}"
            )
        for grp in te_groups:
            if grp in seen_in_test:
                raise AssertionError(
                    f"group_id {grp!r} appears in the test set of fold {seen_in_test[grp]} "
                    f"AND fold {fi}"
                )
            seen_in_test[grp] = fi


def main(argv: list[str] | None = None) -> int:
    from .cli import banner, base_parser, resolve_config
    from .provenance import read_jsonl, results_envelope, write_results
    from .questions import BANK_PATH

    p = base_parser("splits")
    args = p.parse_args(argv)
    cfg = resolve_config(args)
    print(banner("splits", cfg, args))

    bank = read_jsonl(Path(cfg.out_root) / BANK_PATH)
    split = make_dev_test_split(
        bank,
        dev_fraction=cfg.splits.dev_fraction,
        seed=cfg.splits.seed,
        stratify_by="dataset",
    )
    dev, test = write_splits(split, out_root=cfg.out_root)
    summary = {k: v for k, v in split.items() if k not in ("dev_groups", "test_groups")}
    write_results(
        Path(cfg.out_root) / "results" / "splits.json",
        results_envelope("splits", cfg.config_sha256, summary),
    )
    print(f"[splits] dev {split['n_dev_groups']} groups / {split['n_dev_questions']} questions -> {dev}")
    print(f"[splits] test (LOCKBOX) {split['n_test_groups']} groups / "
          f"{split['n_test_questions']} questions -> {test}")
    print("[splits] the test file is now a lockbox. Nothing reads it until Phase 7.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

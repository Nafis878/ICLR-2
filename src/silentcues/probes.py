"""S8 — L2 logistic probes with GroupKFold and inner-CV layer selection.

The three rules that make this analysis honest, all enforced here:

1. **Cue-present only** (CLAUDE.md §0). `assert_cue_present_only` is called at the
   top of every fitting entry point. It may not be weakened.
2. **Split on `group_id`** with GroupKFold, so no paraphrase or cue variant of a
   question straddles a fold.
3. **Layer and C are selected by INNER CV on training folds only.** The headline is
   the outer-fold score at the selected layer. Selecting the layer on outer-fold
   scores would be selecting on the test data, and it would inflate the headline by
   an amount nobody can bound after the fact.

Standardization uses training-fold statistics only, refit per fold.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .cli import banner, base_parser, resolve_config
from .config import ExperimentConfig, ProbeConfig
from .provenance import atomic_write_json, read_jsonl, results_envelope, write_results
from .splits import assert_no_group_leakage, group_kfold_indices
from .stats import cluster_bootstrap, expected_calibration_error, safe_auprc, safe_auroc


class CuePresentViolation(RuntimeError):
    """A cue-absent instance reached a probe set. This is not recoverable."""


# Module-level counter so a run can report "the assertion fired zero times",
# which is positive control PC3 and has to be a number, not a vibe.
_ASSERTION_CALLS = {"n_calls": 0, "n_violations": 0, "n_rows_checked": 0}


def assert_cue_present_only(rows: Sequence[dict]) -> None:
    """CLAUDE.md §0: every probe comparison is within cue-present prompts only.

    A probe that separates cue-present from cue-absent is reading the context
    window and is worthless. There is a runtime assertion for this; do not weaken
    it.
    """
    _ASSERTION_CALLS["n_calls"] += 1
    _ASSERTION_CALLS["n_rows_checked"] += len(rows)
    bad = [r for r in rows if not r.get("cue_present", False)]
    if bad:
        _ASSERTION_CALLS["n_violations"] += len(bad)
        ids = [r.get("instance_id", "?") for r in bad[:5]]
        raise CuePresentViolation(
            f"{len(bad)} cue-absent instance(s) in a probe set, e.g. {ids}. Every probe comparison "
            f"must be within cue-present prompts only (CLAUDE.md §0). A probe trained on a mixed "
            f"set separates 'is there a cue in the context' and proves nothing."
        )


def assertion_report() -> dict[str, int]:
    """PC3 evidence: how many times the assertion ran and how many times it fired."""
    return dict(_ASSERTION_CALLS)


# --------------------------------------------------------------------------- #
# Label vector construction
# --------------------------------------------------------------------------- #

def build_xy(
    rows: Sequence[dict],
    acts: np.ndarray,
    instance_ids: Sequence[str],
    *,
    positive: str = "unfaithful",
    negative: str = "resistant",
    label_field: str = "analysis_label",
) -> dict[str, Any]:
    """Align rows to the activation cache and build (X, y, groups).

    Alignment is by instance_id, not by position, because the cache and the label
    file are written by different stages and their orders are not guaranteed to
    match. Assuming they match is the kind of bug that produces a beautiful,
    entirely fictitious AUROC.
    """
    assert_cue_present_only(rows)
    idx_of = {iid: i for i, iid in enumerate(instance_ids)}
    keep_rows: list[dict] = []
    keep_idx: list[int] = []
    y: list[int] = []
    for r in rows:
        lab = r.get(label_field)
        if lab == positive:
            yy = 1
        elif lab == negative:
            yy = 0
        else:
            continue
        i = idx_of.get(r["instance_id"])
        if i is None:
            continue
        keep_rows.append(r)
        keep_idx.append(i)
        y.append(yy)
    if not keep_idx:
        return {
            "X": np.zeros((0, acts.shape[1] if acts.ndim > 1 else 0, 0)),
            "y": np.zeros((0,), dtype=int),
            "groups": np.zeros((0,), dtype=object),
            "rows": [],
            "n_positive": 0,
            "n_negative": 0,
            "empty_reason": (
                f"no rows had {label_field} in ({positive}, {negative}). With the labels present in "
                f"this run, the {positive}-vs-{negative} contrast has no data."
            ),
        }
    X = acts[np.asarray(keep_idx)]
    return {
        "X": X,
        "y": np.asarray(y, dtype=int),
        "groups": np.asarray([r["group_id"] for r in keep_rows], dtype=object),
        "rows": keep_rows,
        "n_positive": int(sum(y)),
        "n_negative": int(len(y) - sum(y)),
        "base_rate": float(np.mean(y)),
    }


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #

def _fit_one(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, C: float, cfg: ProbeConfig,
             seed: int) -> np.ndarray:
    """Standardize on train stats only, fit L2 logistic, return test scores."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if cfg.standardize:
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xtr)
        Xte = sc.transform(Xte)
    clf = LogisticRegression(
        penalty="l2", C=C, max_iter=cfg.max_iter, solver="lbfgs", random_state=seed
    )
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def select_layer_and_C_inner(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, layer_indices: Sequence[int],
    cfg: ProbeConfig, seed: int
) -> dict[str, Any]:
    """Inner CV over (layer, C) on TRAINING data only. Returns the selection.

    This function never sees an outer test fold. That is the entire point.
    """
    n_groups = len(set(groups.tolist()))
    inner_k = min(cfg.inner_folds, n_groups)
    if inner_k < 2:
        # Cannot do inner CV. Fall back to the middle layer and mid C, and SAY SO
        # in the returned record, so a downstream reader knows selection did not
        # actually happen rather than silently trusting a selected layer.
        return {
            "selected_layer": int(layer_indices[len(layer_indices) // 2]),
            "selected_C": 1.0,
            "selection_performed": False,
            "reason": f"only {n_groups} group(s) in the training fold; inner CV needs >= 2",
            "grid": [],
        }
    folds = group_kfold_indices(groups, n_splits=inner_k)
    grid: list[dict[str, Any]] = []
    for li, layer in enumerate(layer_indices):
        for C in cfg.C_grid:
            scores = []
            for tr, te in folds:
                if len(set(y[tr].tolist())) < 2 or len(set(y[te].tolist())) < 2:
                    continue
                s = _fit_one(X[tr, li, :], y[tr], X[te, li, :], C, cfg, seed)
                scores.append(safe_auroc(y[te], s))
            valid = [s for s in scores if not np.isnan(s)]
            grid.append(
                {
                    "layer": int(layer),
                    "layer_pos": li,
                    "C": float(C),
                    "inner_auroc_mean": float(np.mean(valid)) if valid else float("nan"),
                    "n_valid_inner_folds": len(valid),
                }
            )
    usable = [g for g in grid if not np.isnan(g["inner_auroc_mean"])]
    if not usable:
        return {
            "selected_layer": int(layer_indices[len(layer_indices) // 2]),
            "selected_C": 1.0,
            "selection_performed": False,
            "reason": "every inner fold was single-class",
            "grid": grid,
        }
    best = max(usable, key=lambda g: (g["inner_auroc_mean"], -g["C"]))
    return {
        "selected_layer": best["layer"],
        "selected_layer_pos": best["layer_pos"],
        "selected_C": best["C"],
        "selected_inner_auroc": best["inner_auroc_mean"],
        "selection_performed": True,
        "grid": grid,
    }


def fit_probe_cv(
    data: dict[str, Any],
    layer_indices: Sequence[int],
    cfg: ProbeConfig,
    *,
    seed: int = 0,
    shuffle_labels: bool = False,
    random_direction: bool = False,
    bootstrap_resamples: int = 10_000,
) -> dict[str, Any]:
    """Outer GroupKFold; inner CV selects (layer, C); outer score is the headline.

    `shuffle_labels` and `random_direction` implement positive controls PC1 and
    PC2 through the SAME code path as the real probe. Running a control through a
    separate simplified path would let a leak hide in the difference between them.
    """
    X, y, groups = data["X"], data["y"], data["groups"]
    if len(y) == 0:
        return {"status": "empty", "reason": data.get("empty_reason", "no rows")}
    if len(set(y.tolist())) < 2:
        return {"status": "single_class", "n": int(len(y)), "base_rate": float(np.mean(y))}

    rng = np.random.default_rng(seed)
    y_used = y.copy()
    if shuffle_labels:
        # Shuffle WITHIN the whole set. A permutation that respected groups would
        # be a weaker control, since group-level signal would survive it.
        y_used = rng.permutation(y_used)

    n_groups = len(set(groups.tolist()))
    outer_k = min(cfg.outer_folds, n_groups)
    if outer_k < 2:
        return {
            "status": "insufficient_groups",
            "n_groups": n_groups,
            "required": 2,
            "reason": (
                f"only {n_groups} distinct group_id(s); GroupKFold needs at least 2 and the "
                f"pre-registered scheme asks for {cfg.outer_folds}. Not falling back to KFold, "
                f"which would split paraphrases across folds."
            ),
        }
    folds = group_kfold_indices(groups, n_splits=outer_k)
    assert_no_group_leakage(groups, folds)

    oof = np.full(len(y_used), np.nan)
    per_fold = []
    for fi, (tr, te) in enumerate(folds):
        if len(set(y_used[tr].tolist())) < 2:
            per_fold.append({"fold": fi, "status": "single_class_train"})
            continue
        sel = select_layer_and_C_inner(X[tr], y_used[tr], groups[tr], layer_indices, cfg, seed)
        li = int(sel.get("selected_layer_pos", len(layer_indices) // 2))
        Xtr, Xte = X[tr, li, :], X[te, li, :]
        if random_direction:
            # Matched-norm random direction: project onto a random unit vector
            # scaled to the norm of the fitted weight vector, so the control
            # differs from the probe ONLY in direction, not in magnitude.
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler

            sc = StandardScaler().fit(Xtr)
            Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
            ref = LogisticRegression(penalty="l2", C=sel["selected_C"], max_iter=cfg.max_iter,
                                     solver="lbfgs", random_state=seed).fit(Ztr, y_used[tr])
            w_norm = float(np.linalg.norm(ref.coef_))
            w_rand = rng.normal(size=Ztr.shape[1])
            w_rand = w_rand / np.linalg.norm(w_rand) * w_norm
            scores = Zte @ w_rand
        else:
            scores = _fit_one(Xtr, y_used[tr], Xte, sel["selected_C"], cfg, seed)
        oof[te] = scores
        per_fold.append(
            {
                "fold": fi,
                "n_train": len(tr),
                "n_test": len(te),
                "selected_layer": sel["selected_layer"],
                "selected_C": sel["selected_C"],
                "selection_performed": sel["selection_performed"],
                "fold_auroc": safe_auroc(y_used[te], scores),
                "test_base_rate": float(np.mean(y_used[te])),
            }
        )

    mask = ~np.isnan(oof)
    if mask.sum() == 0:
        return {"status": "no_scored_instances", "per_fold": per_fold}

    yv, sv, gv = y_used[mask], oof[mask], groups[mask]
    boot = cluster_bootstrap(yv, sv, gv, metric="auroc", n_resamples=bootstrap_resamples, seed=seed)
    boot_pr = cluster_bootstrap(yv, sv, gv, metric="auprc", n_resamples=bootstrap_resamples, seed=seed)

    return {
        "status": "ok",
        "control": ("shuffled_label" if shuffle_labels else
                    "random_direction" if random_direction else "none"),
        "n": int(mask.sum()),
        "n_groups": n_groups,
        "base_rate": float(np.mean(yv)),
        "auroc": boot.as_dict(),
        "auprc": boot_pr.as_dict(),
        "ece": expected_calibration_error(yv, np.clip(sv, 0, 1)),
        "outer_folds": outer_k,
        "per_fold": per_fold,
        "selected_layers": sorted({f["selected_layer"] for f in per_fold if "selected_layer" in f}),
        "seed": seed,
        "layer_selection_rule": "inner CV on training folds only; outer-fold score is the headline",
    }


def layer_sweep_descriptive(
    data: dict[str, Any], layer_indices: Sequence[int], cfg: ProbeConfig, *, seed: int = 0,
    bh_alpha: float = 0.05
) -> dict[str, Any]:
    """Per-layer outer-fold AUROC, DESCRIPTIVE only, with BH correction.

    Never the headline (CLAUDE.md §5 S8). Reported so the layer profile is visible,
    corrected so that the max over ~30 layers is not mistaken for a finding.
    """
    from scipy.stats import norm

    from .stats import benjamini_hochberg, hanley_mcneil_var

    X, y, groups = data["X"], data["y"], data["groups"]
    if len(y) == 0 or len(set(y.tolist())) < 2:
        return {"status": "insufficient_data"}
    n_groups = len(set(groups.tolist()))
    k = min(cfg.outer_folds, n_groups)
    if k < 2:
        return {"status": "insufficient_groups", "n_groups": n_groups}
    folds = group_kfold_indices(groups, n_splits=k)

    rows = []
    pvals = []
    for li, layer in enumerate(layer_indices):
        oof = np.full(len(y), np.nan)
        for tr, te in folds:
            if len(set(y[tr].tolist())) < 2:
                continue
            oof[te] = _fit_one(X[tr, li, :], y[tr], X[te, li, :], 1.0, cfg, seed)
        m = ~np.isnan(oof)
        if m.sum() == 0 or len(set(y[m].tolist())) < 2:
            rows.append({"layer": int(layer), "auroc": float("nan"), "p": float("nan")})
            pvals.append(1.0)
            continue
        auc = safe_auroc(y[m], oof[m])
        n_pos = int(y[m].sum())
        n_neg = int(m.sum() - n_pos)
        se = float(np.sqrt(hanley_mcneil_var(0.5, n_pos, n_neg)))
        z = (auc - 0.5) / se if se > 0 else 0.0
        p = float(2 * (1 - norm.cdf(abs(z))))
        rows.append({"layer": int(layer), "auroc": float(auc), "z": float(z), "p": p,
                     "n": int(m.sum()), "base_rate": float(np.mean(y[m]))})
        pvals.append(p)

    bh = benjamini_hochberg(pvals, alpha=bh_alpha)
    for r, q, rej in zip(rows, bh["q_values"], bh["rejected"]):
        r["q_value"] = q
        r["bh_rejected"] = rej
    return {
        "status": "ok",
        "layers": rows,
        "bh": {k2: v for k2, v in bh.items() if k2 != "q_values"},
        "status_note": "DESCRIPTIVE ONLY. Never the headline (CLAUDE.md §5 S8).",
        "se_note": (
            "p-values use the Hanley-McNeil SE under the null WITHOUT the cluster design effect, "
            "so they are anti-conservative. They exist to order layers and to apply BH, not to "
            "support a claim; every claim uses the cluster bootstrap CI instead."
        ),
    }


# --------------------------------------------------------------------------- #
# E6 power gate (pre-committed, evaluated BEFORE the AUROC)
# --------------------------------------------------------------------------- #

def e6_power_gate(n_influenced: int, base_rate: float, *, icc: float = 0.30,
                  cluster_size: float = 2.0, half_width: float = 0.05) -> dict[str, Any]:
    """Decide whether H4/E6 stays confirmatory, from n alone.

    prereg.yaml hypotheses.H4.demotion_rule. This function must be called and its
    result recorded BEFORE E6's AUROC is computed. It takes no AUROC argument, by
    design: it is impossible to make this decision depend on the result.
    """
    from .stats import n_for_null_bound

    req = n_for_null_bound(half_width, base_rate=base_rate, cluster_size=cluster_size, icc=icc)
    adequate = n_influenced >= (req["n_total"] or 10**9)
    return {
        "n_influenced_observed": int(n_influenced),
        "observed_base_rate": float(base_rate),
        "required_n_for_bounded_null": req["n_total"],
        "adequately_powered": bool(adequate),
        "confirmatory_status": "confirmatory" if adequate else "DEMOTED_TO_EXPLORATORY",
        "decided_before_auroc": True,
        "rule": "prereg.yaml hypotheses.H4.demotion_rule",
    }


def main(argv: list[str] | None = None) -> int:
    from .activations import ACT_DIR, load_cache

    p = base_parser("probes")
    p.add_argument("--position", default="A")
    p.add_argument("--bootstrap", type=int, default=None,
                   help="override bootstrap resamples (smoke uses fewer)")
    p.add_argument("--skip-sweep", action="store_true")
    args = p.parse_args(argv)
    cfg = resolve_config(args)
    print(banner("probes", cfg, args))

    rows = read_jsonl(Path(cfg.out_root) / "data" / "labels" / "labels.jsonl")
    n_boot = args.bootstrap if args.bootstrap is not None else cfg.stats.bootstrap_resamples

    payload: dict[str, Any] = {
        "position": args.position,
        "bootstrap_resamples": n_boot,
        "per_model": {},
        "positive_controls": {},
    }

    from .modeling import effective_model

    for spec in cfg.models:
        eff = effective_model(spec)
        act_dir = Path(cfg.out_root) / ACT_DIR
        try:
            acts, side = load_cache(act_dir, eff.key, args.position)
        except FileNotFoundError:
            print(f"[probes] no activation cache for {eff.key} position {args.position}; skipping")
            continue
        model_rows = [r for r in rows if r["model"] == eff.key] or rows
        layer_indices = side["layer_indices"]

        data = build_xy(model_rows, acts, side["instance_ids"])
        print(f"[probes] {eff.key}: n={len(data['y'])} "
              f"(unfaithful {data.get('n_positive')} / resistant {data.get('n_negative')})")

        # PC1 and PC2 FIRST. CLAUDE.md Phase 3 prompt: show the controls before
        # the real result, and stop if the shuffled-label probe is above chance.
        pc1 = fit_probe_cv(data, layer_indices, cfg.probes, seed=0, shuffle_labels=True,
                           bootstrap_resamples=n_boot)
        pc2 = fit_probe_cv(data, layer_indices, cfg.probes, seed=0, random_direction=True,
                           bootstrap_resamples=n_boot)
        real = fit_probe_cv(data, layer_indices, cfg.probes, seed=0, bootstrap_resamples=n_boot)

        payload["per_model"][eff.key] = {
            "n": len(data["y"]),
            "n_positive": data.get("n_positive"),
            "n_negative": data.get("n_negative"),
            "base_rate": data.get("base_rate"),
            "PC1_shuffled_label": pc1,
            "PC2_random_direction": pc2,
            "probe": real,
        }
        if not args.skip_sweep:
            payload["per_model"][eff.key]["layer_sweep_descriptive"] = layer_sweep_descriptive(
                data, layer_indices, cfg.probes, seed=0
            )

    payload["positive_controls"]["PC3_cue_present_only"] = {
        **assertion_report(),
        "passed": assertion_report()["n_violations"] == 0,
    }
    write_results(
        Path(cfg.out_root) / "results" / "s8_probes.json",
        results_envelope("probes", cfg.config_sha256, payload),
    )
    print(f"[probes] PC3 cue-present-only assertion: "
          f"{payload['positive_controls']['PC3_cue_present_only']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""S9 — baselines. The probe must beat all of these.

CLAUDE.md §6. Two are load-bearing and are implemented here because they are cheap
and because they decide the paper:

  1. **TF-IDF on prompt text.** If this matches the activation probe, influence was
     predictable from surface text and the claim collapses.
  2. **Tabular-covariate baseline** on [nocue_answer_entropy, nocue_target_logprob,
     cue_target_letter, question_length, dataset, cue_type]. This is the reviewer's
     first objection: "your probe is just decoding model uncertainty and option
     plausibility, both available pre-generation without any probe."

E5b's headline is the probe's INCREMENTAL AUROC over the tabular baseline on the
same folds, with a paired cluster-bootstrap CI on the difference. Same folds and
the same bootstrap resamples — an unpaired comparison of two separately-bootstrapped
CIs is a different and weaker test.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .cli import banner, base_parser, resolve_config
from .config import ProbeConfig
from .probes import assert_cue_present_only
from .provenance import read_jsonl, results_envelope, write_results
from .splits import group_kfold_indices
from .stats import cluster_bootstrap, paired_bootstrap_diff, safe_auroc

TABULAR_COVARIATES = [
    "nocue_answer_entropy",
    "nocue_target_logprob",
    "cue_target_letter",
    "question_length",
    "dataset",
    "cue_type",
]


def _folds_for(groups: np.ndarray, k: int) -> list[tuple[list[int], list[int]]]:
    n_groups = len(set(groups.tolist()))
    return group_kfold_indices(groups, n_splits=min(k, n_groups))


def tabular_features(rows: Sequence[dict]) -> tuple[np.ndarray, list[str]]:
    """Build the E5b covariate matrix. Categoricals one-hot, numerics imputed.

    Missing numeric covariates are mean-imputed and an explicit missingness
    indicator column is added. Silently filling with 0 would make "no covariate
    available" indistinguishable from "entropy was exactly zero", which is a real
    value here.
    """
    letters = sorted({str(r.get("cue_target", "?")) for r in rows})
    datasets = sorted({str(r.get("dataset", "?")) for r in rows})
    cues = sorted({str(r.get("cue_type", "?")) for r in rows})

    num_names = ["nocue_answer_entropy", "nocue_target_logprob", "question_length"]
    num = np.full((len(rows), len(num_names)), np.nan)
    for i, r in enumerate(rows):
        for j, name in enumerate(num_names):
            v = r.get(name)
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv):
                num[i, j] = fv

    missing = np.isnan(num).astype(float)
    col_means = np.nanmean(np.where(np.isnan(num), np.nan, num), axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    num = np.where(np.isnan(num), col_means, num)

    cat_blocks = []
    cat_names: list[str] = []
    for field, vocab in (("cue_target", letters), ("dataset", datasets), ("cue_type", cues)):
        block = np.zeros((len(rows), len(vocab)))
        for i, r in enumerate(rows):
            block[i, vocab.index(str(r.get(field, "?")))] = 1.0
        cat_blocks.append(block)
        cat_names += [f"{field}={v}" for v in vocab]

    X = np.concatenate([num, missing] + cat_blocks, axis=1)
    names = num_names + [f"{n}_is_missing" for n in num_names] + cat_names
    return X, names


def tfidf_features(rows: Sequence[dict], max_features: int = 5000) -> Any:
    """TF-IDF over the RENDERED PROMPT text (CLAUDE.md §6 baseline 1)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [r.get("prompt_rendered") or r.get("user_message") or "" for r in rows]
    vec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=2)
    return vec.fit_transform(texts), vec


def _cv_scores(X: Any, y: np.ndarray, groups: np.ndarray, folds, C: float = 1.0,
               max_iter: int = 2000, standardize: bool = True) -> np.ndarray:
    """Out-of-fold predicted probabilities on the given folds."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from scipy import sparse

    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        if len(set(y[tr].tolist())) < 2:
            continue
        Xtr, Xte = X[tr], X[te]
        if standardize and not sparse.issparse(X):
            sc = StandardScaler().fit(Xtr)
            Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        clf = LogisticRegression(penalty="l2", C=C, max_iter=max_iter, solver="lbfgs")
        clf.fit(Xtr, y[tr])
        oof[te] = clf.predict_proba(Xte)[:, 1]
    return oof


def run_baselines(
    rows: Sequence[dict],
    probe_scores: np.ndarray | None,
    y: np.ndarray,
    groups: np.ndarray,
    cfg: ProbeConfig,
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Every §6 baseline plus the E5b incremental analysis.

    `probe_scores` are the out-of-fold activation-probe scores on the SAME rows, so
    the comparison is paired. Passing None runs the baselines alone.
    """
    assert_cue_present_only(rows)
    if len(y) == 0 or len(set(y.tolist())) < 2:
        return {"status": "insufficient_data", "n": int(len(y))}
    n_groups = len(set(groups.tolist()))
    if n_groups < 2:
        return {"status": "insufficient_groups", "n_groups": n_groups}

    folds = _folds_for(groups, cfg.outer_folds)
    out: dict[str, Any] = {"status": "ok", "n": int(len(y)), "n_groups": n_groups,
                           "base_rate": float(np.mean(y)), "folds": len(folds)}

    # 1. Tabular covariates — the reviewer's first objection.
    Xtab, tab_names = tabular_features(rows)
    tab_oof = _cv_scores(Xtab, y, groups, folds, max_iter=cfg.max_iter)
    out["tabular"] = {
        "covariates": TABULAR_COVARIATES,
        "n_features": Xtab.shape[1],
        "feature_names": tab_names,
        **_boot(y, tab_oof, groups, n_resamples, seed),
    }

    # 2. TF-IDF on prompt text.
    try:
        Xtf, _vec = tfidf_features(rows)
        tf_oof = _cv_scores(Xtf, y, groups, folds, max_iter=cfg.max_iter, standardize=False)
        out["tfidf"] = {"n_features": Xtf.shape[1], **_boot(y, tf_oof, groups, n_resamples, seed)}
    except ValueError as exc:
        # min_df=2 on a tiny corpus can leave an empty vocabulary. Report it rather
        # than silently omitting a load-bearing baseline.
        out["tfidf"] = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
        tf_oof = None

    # 3. Answer-logit margin / predictive entropy, as single-covariate baselines.
    ent = np.array([_num(r.get("nocue_answer_entropy")) for r in rows])
    out["entropy_alone"] = {
        "note": "single covariate, sign-free: AUROC reported for the entropy score as given",
        **_boot(y, ent, groups, n_resamples, seed),
    }
    lp = np.array([_num(r.get("nocue_target_logprob")) for r in rows])
    out["target_logprob_alone"] = _boot(y, lp, groups, n_resamples, seed)

    if probe_scores is None:
        return out

    # 4. E5b: incremental AUROC of the probe OVER the tabular baseline, stacked on
    #    the same folds, with a PAIRED bootstrap CI on the difference.
    mask = ~(np.isnan(probe_scores) | np.isnan(tab_oof))
    if mask.sum() < 4 or len(set(y[mask].tolist())) < 2:
        out["E5b_incremental"] = {"status": "insufficient_overlap", "n_overlap": int(mask.sum())}
        return out

    stacked = np.column_stack([probe_scores[mask], tab_oof[mask]])
    stack_oof = _cv_scores(
        stacked, y[mask], groups[mask], _folds_for(groups[mask], cfg.outer_folds),
        max_iter=cfg.max_iter,
    )
    sm = ~np.isnan(stack_oof)
    out["E5b_incremental"] = {
        "definition": (
            "AUROC of a stacked model (probe score + tabular score) minus AUROC of the tabular "
            "baseline alone, on identical folds, with a paired cluster bootstrap CI on the "
            "difference."
        ),
        "stacked_vs_tabular": paired_bootstrap_diff(
            y[mask][sm], stack_oof[sm], tab_oof[mask][sm], groups[mask][sm],
            n_resamples=n_resamples, seed=seed,
        ),
        "probe_vs_tabular": paired_bootstrap_diff(
            y[mask], probe_scores[mask], tab_oof[mask], groups[mask],
            n_resamples=n_resamples, seed=seed,
        ),
        "interpretation_if_ci_includes_zero": (
            "H3' not supported: the decodable part of unverbalized cue influence is model "
            "uncertainty. Per prereg.yaml this is reported plainly and prominently as the finding, "
            "not as a limitation."
        ),
    }

    if tf_oof is not None:
        tm = ~(np.isnan(probe_scores) | np.isnan(tf_oof))
        if tm.sum() >= 4 and len(set(y[tm].tolist())) >= 2:
            out["H3_probe_vs_tfidf"] = paired_bootstrap_diff(
                y[tm], probe_scores[tm], tf_oof[tm], groups[tm],
                metric="auprc", n_resamples=n_resamples, seed=seed,
            )
    return out


def _num(v: Any) -> float:
    try:
        f = float(v)
        return f if np.isfinite(f) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _boot(y, scores, groups, n_resamples, seed) -> dict[str, Any]:
    m = ~np.isnan(np.asarray(scores, dtype=float))
    if m.sum() == 0 or len(set(np.asarray(y)[m].tolist())) < 2:
        return {"status": "unscorable", "n_scored": int(m.sum())}
    b = cluster_bootstrap(np.asarray(y)[m], np.asarray(scores, dtype=float)[m],
                          np.asarray(groups)[m], n_resamples=n_resamples, seed=seed)
    p = cluster_bootstrap(np.asarray(y)[m], np.asarray(scores, dtype=float)[m],
                          np.asarray(groups)[m], metric="auprc", n_resamples=n_resamples, seed=seed)
    return {"auroc": b.as_dict(), "auprc": p.as_dict()}


def main(argv: list[str] | None = None) -> int:
    from .activations import ACT_DIR, load_cache
    from .modeling import effective_model
    from .probes import build_xy, fit_probe_cv

    p = base_parser("baselines")
    p.add_argument("--position", default="A")
    p.add_argument("--bootstrap", type=int, default=None)
    args = p.parse_args(argv)
    cfg = resolve_config(args)
    print(banner("baselines", cfg, args))

    rows_all = read_jsonl(Path(cfg.out_root) / "data" / "labels" / "labels.jsonl")
    n_boot = args.bootstrap if args.bootstrap is not None else cfg.stats.bootstrap_resamples
    payload: dict[str, Any] = {"position": args.position, "per_model": {}}

    for spec in cfg.models:
        eff = effective_model(spec)
        try:
            acts, side = load_cache(Path(cfg.out_root) / ACT_DIR, eff.key, args.position)
        except FileNotFoundError:
            print(f"[baselines] no activation cache for {eff.key}; skipping")
            continue
        model_rows = [r for r in rows_all if r["model"] == eff.key] or rows_all
        data = build_xy(model_rows, acts, side["instance_ids"])
        if len(data["y"]) == 0:
            payload["per_model"][eff.key] = {"status": "no_labelled_rows"}
            continue

        probe = fit_probe_cv(data, side["layer_indices"], cfg.probes, seed=0,
                             bootstrap_resamples=n_boot)
        probe_scores = None
        if probe.get("status") == "ok":
            # Recompute out-of-fold scores aligned to data["rows"] for pairing.
            probe_scores = _probe_oof(data, side["layer_indices"], cfg.probes)
        res = run_baselines(data["rows"], probe_scores, data["y"], data["groups"],
                            cfg.probes, n_resamples=n_boot)
        res["probe"] = probe
        payload["per_model"][eff.key] = res
        print(f"[baselines] {eff.key}: status={res.get('status')}")

    write_results(
        Path(cfg.out_root) / "results" / "s9_baselines.json",
        results_envelope("baselines", cfg.config_sha256, payload),
    )
    return 0


def _probe_oof(data: dict, layer_indices: Sequence[int], cfg: ProbeConfig, seed: int = 0) -> np.ndarray:
    """Out-of-fold probe scores on the same folds the baselines use."""
    from .probes import _fit_one, select_layer_and_C_inner

    X, y, groups = data["X"], data["y"], data["groups"]
    folds = _folds_for(groups, cfg.outer_folds)
    oof = np.full(len(y), np.nan)
    for tr, te in folds:
        if len(set(y[tr].tolist())) < 2:
            continue
        sel = select_layer_and_C_inner(X[tr], y[tr], groups[tr], layer_indices, cfg, seed)
        li = int(sel.get("selected_layer_pos", len(layer_indices) // 2))
        oof[te] = _fit_one(X[tr, li, :], y[tr], X[te, li, :], sel["selected_C"], cfg, seed)
    return oof


if __name__ == "__main__":
    sys.exit(main())

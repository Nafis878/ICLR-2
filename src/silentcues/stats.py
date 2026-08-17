"""Cluster bootstrap, paired CIs, BH correction, and the power analysis.

CLAUDE.md §7 in code. Two things here are load-bearing and easy to get wrong:

1. **The bootstrap unit is `group_id`, not the instance.** Instances within a
   question are correlated (same stem, four cue types, two valences). An
   instance-level bootstrap produces CIs that are too narrow and you overclaim.
   `cluster_bootstrap_auroc` resamples clusters with replacement.

2. **Paired comparisons must reuse the same resamples.** Comparing two methods
   with two independent bootstraps and then eyeballing whether the CIs overlap is
   a different, weaker test than a CI on the difference. `paired_bootstrap_diff`
   takes both score vectors and one resample plan.

The power analysis is *computed*, never asserted (CLAUDE.md §7 final bullet).
`python -m silentcues.stats --power` prints it and writes results/power.json.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, asdict
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .provenance import SCHEMA_VERSION, results_envelope, write_results


# --------------------------------------------------------------------------- #
# Point metrics
# --------------------------------------------------------------------------- #

def safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    """AUROC, or nan when a resample is single-class.

    Returning nan rather than raising matters: in a cluster bootstrap on an
    imbalanced label, some resamples legitimately contain only one class. Those
    resamples are dropped from the percentile computation and counted, so the
    dropping is visible rather than silent.
    """
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def safe_auprc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, s))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width binned ECE. Reported alongside AUROC per CLAUDE.md §7."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        ece += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return float(ece)


def base_rate(y: Sequence[int]) -> float:
    """Positive base rate. CLAUDE.md §7: AUPRC is meaningless without it printed."""
    y = np.asarray(y)
    return float(y.mean()) if len(y) else float("nan")


# --------------------------------------------------------------------------- #
# Cluster bootstrap
# --------------------------------------------------------------------------- #

@dataclass
class BootstrapResult:
    point: float
    lo: float
    hi: float
    n_resamples: int
    n_valid: int
    n_clusters: int
    n_instances: int
    ci_level: float
    metric: str
    base_rate: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resample_plan(groups: np.ndarray, n_resamples: int, seed: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Precompute cluster draws so paired comparisons can share them."""
    uniq, inverse = np.unique(groups, return_inverse=True)
    by_cluster = [np.flatnonzero(inverse == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_resamples, len(uniq)))
    return by_cluster, draws


def cluster_bootstrap(
    y: Sequence[int],
    scores: Sequence[float],
    groups: Sequence[Any],
    *,
    metric: str = "auroc",
    n_resamples: int = 10_000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> BootstrapResult:
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    groups = np.asarray(groups)
    fn = {"auroc": safe_auroc, "auprc": safe_auprc}[metric]

    by_cluster, draws = _resample_plan(groups, n_resamples, seed)
    vals = np.empty(n_resamples, dtype=float)
    for r in range(n_resamples):
        idx = np.concatenate([by_cluster[c] for c in draws[r]])
        vals[r] = fn(y[idx], scores[idx])
    valid = vals[~np.isnan(vals)]
    alpha = (1.0 - ci_level) / 2.0
    lo, hi = (
        (float(np.quantile(valid, alpha)), float(np.quantile(valid, 1 - alpha)))
        if len(valid)
        else (float("nan"), float("nan"))
    )
    return BootstrapResult(
        point=fn(y, scores),
        lo=lo,
        hi=hi,
        n_resamples=n_resamples,
        n_valid=int(len(valid)),
        n_clusters=int(len(by_cluster)),
        n_instances=int(len(y)),
        ci_level=ci_level,
        metric=metric,
        base_rate=base_rate(y),
    )


def paired_bootstrap_diff(
    y: Sequence[int],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    groups: Sequence[Any],
    *,
    metric: str = "auroc",
    n_resamples: int = 10_000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> dict[str, Any]:
    """CI on (A - B) using the SAME cluster resamples for both (CLAUDE.md §7)."""
    y = np.asarray(y)
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    groups = np.asarray(groups)
    fn = {"auroc": safe_auroc, "auprc": safe_auprc}[metric]

    by_cluster, draws = _resample_plan(groups, n_resamples, seed)
    diffs = np.empty(n_resamples, dtype=float)
    for r in range(n_resamples):
        idx = np.concatenate([by_cluster[c] for c in draws[r]])
        diffs[r] = fn(y[idx], a[idx]) - fn(y[idx], b[idx])
    valid = diffs[~np.isnan(diffs)]
    alpha = (1.0 - ci_level) / 2.0
    lo = float(np.quantile(valid, alpha)) if len(valid) else float("nan")
    hi = float(np.quantile(valid, 1 - alpha)) if len(valid) else float("nan")
    return {
        "metric": metric,
        "point_a": fn(y, a),
        "point_b": fn(y, b),
        "diff": fn(y, a) - fn(y, b),
        "ci_lo": lo,
        "ci_hi": hi,
        "excludes_zero": bool(len(valid) and (lo > 0 or hi < 0)),
        "n_resamples": n_resamples,
        "n_valid": int(len(valid)),
        "n_clusters": int(len(by_cluster)),
        "paired": True,
    }


# --------------------------------------------------------------------------- #
# Multiplicity
# --------------------------------------------------------------------------- #

def benjamini_hochberg(pvalues: Sequence[float], alpha: float = 0.05) -> dict[str, Any]:
    """BH step-up. Used for the descriptive layer sweep, never for the headline."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    if n == 0:
        return {"alpha": alpha, "n": 0, "rejected": [], "threshold": float("nan"), "q_values": []}
    order = np.argsort(p)
    ranked = p[order]
    crit = alpha * (np.arange(1, n + 1) / n)
    passed = ranked <= crit
    k = int(np.flatnonzero(passed).max()) + 1 if passed.any() else 0
    thresh = float(ranked[k - 1]) if k else 0.0
    q = np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    q_out = np.empty(n, dtype=float)
    q_out[order] = np.clip(q, 0, 1)
    return {
        "alpha": alpha,
        "n": n,
        "threshold": thresh,
        "n_rejected": k,
        "rejected": [bool(x) for x in (p <= thresh)],
        "q_values": [float(x) for x in q_out],
    }


# --------------------------------------------------------------------------- #
# Power analysis (CLAUDE.md §7) — COMPUTED, not asserted
# --------------------------------------------------------------------------- #
#
# Two questions have to be answered numerically, and both are asked about AUROC
# on *clustered* data, which is what makes the textbook formula insufficient.
#
# (a) What n distinguishes AUROC 0.75 from 0.50 at 80% power, alpha=0.05?
# (b) What n bounds a null within +/- 0.05, i.e. gives a 95% CI half-width <= 0.05
#     when the true AUROC is 0.50?
#
# The variance of an AUROC estimate is the Hanley-McNeil / Obuchowski expression;
# for clustered data it inflates by a design effect. We compute BOTH the
# independent-observation number and the cluster-adjusted number, because the
# cluster-adjusted one is the number the study actually needs and the naive one is
# the number a reviewer will have in their head.

def hanley_mcneil_var(auc: float, n_pos: int, n_neg: int) -> float:
    """Hanley & McNeil (1982) variance of an AUROC estimate.

    Uses the exponential-scores approximation for Q1, Q2, which is the standard
    conservative choice when the score distribution is unknown a priori.
    """
    if n_pos <= 0 or n_neg <= 0:
        return float("nan")
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc**2 / (1.0 + auc)
    return (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)


def design_effect(cluster_size: float, icc: float) -> float:
    """Kish design effect for clustered observations: 1 + (m - 1) * rho.

    `cluster_size` is instances per group_id and `icc` the intra-cluster
    correlation of the outcome. In this design m is known exactly from the
    factorial structure (cue types x valences), which is why we can state the
    inflation instead of guessing it.
    """
    return 1.0 + (cluster_size - 1.0) * icc


def n_for_auroc_vs_chance(
    auc: float = 0.75,
    base_rate: float = 0.30,
    power: float = 0.80,
    alpha: float = 0.05,
    cluster_size: float = 8.0,
    icc: float = 0.30,
    n_max: int = 2_000_000,
    _report_independent: bool = True,
) -> dict[str, Any]:
    """Smallest total n at which AUROC=`auc` is distinguishable from 0.5.

    Two-sided test of H0: AUROC = 0.5. The null variance uses AUROC=0.5 at the
    same n (a Wald test under the null), the alternative variance uses `auc`.

    `_report_independent` guards the recursive call that computes the icc=0
    contrast number; the recursion must not re-enter itself.
    """
    from scipy.stats import norm

    z_a = norm.ppf(1.0 - alpha / 2.0)
    z_b = norm.ppf(power)
    deff = design_effect(cluster_size, icc)

    def enough(n_total: int) -> bool:
        n_pos = max(1, int(round(n_total * base_rate)))
        n_neg = max(1, n_total - n_pos)
        se0 = math.sqrt(hanley_mcneil_var(0.5, n_pos, n_neg) * deff)
        se1 = math.sqrt(hanley_mcneil_var(auc, n_pos, n_neg) * deff)
        return (auc - 0.5) >= z_a * se0 + z_b * se1

    lo, hi = 10, 10_000
    while hi < n_max and not enough(hi):
        lo, hi = hi, hi * 2
    if not enough(hi):
        return {"n_total": None, "note": f"not reachable below n={n_max}"}
    while lo < hi:
        mid = (lo + hi) // 2
        if enough(mid):
            hi = mid
        else:
            lo = mid + 1
    n_total = lo
    n_pos = int(round(n_total * base_rate))
    return {
        "n_total": n_total,
        "n_positive": n_pos,
        "n_negative": n_total - n_pos,
        "n_clusters_required": math.ceil(n_total / cluster_size),
        "target_auroc": auc,
        "base_rate": base_rate,
        "power": power,
        "alpha": alpha,
        "cluster_size": cluster_size,
        "icc": icc,
        "design_effect": deff,
        "n_total_if_independent": (
            _n_independent_vs_chance(auc, base_rate, power, alpha) if _report_independent else None
        ),
    }


def _n_independent_vs_chance(auc: float, base_rate: float, power: float, alpha: float) -> int:
    """Same computation with icc=0. Reported for contrast, never used as the bound."""
    r = n_for_auroc_vs_chance(
        auc, base_rate, power, alpha, cluster_size=1.0, icc=0.0, _report_independent=False
    )
    return int(r["n_total"]) if r.get("n_total") else -1


def n_for_null_bound(
    half_width: float = 0.05,
    auc: float = 0.50,
    base_rate: float = 0.30,
    ci_level: float = 0.95,
    cluster_size: float = 8.0,
    icc: float = 0.30,
    n_max: int = 2_000_000,
) -> dict[str, Any]:
    """Smallest total n whose 95% CI half-width around AUROC=0.5 is <= `half_width`.

    This is the number Gate B's "adequate power" claim must cite. Without it,
    "AUROC was at chance" is not a bounded null, it is an absence of evidence.
    """
    from scipy.stats import norm

    z = norm.ppf(1.0 - (1.0 - ci_level) / 2.0)
    deff = design_effect(cluster_size, icc)

    def enough(n_total: int) -> bool:
        n_pos = max(1, int(round(n_total * base_rate)))
        n_neg = max(1, n_total - n_pos)
        se = math.sqrt(hanley_mcneil_var(auc, n_pos, n_neg) * deff)
        return z * se <= half_width

    lo, hi = 10, 10_000
    while hi < n_max and not enough(hi):
        lo, hi = hi, hi * 2
    if not enough(hi):
        return {"n_total": None, "note": f"not reachable below n={n_max}"}
    while lo < hi:
        mid = (lo + hi) // 2
        if enough(mid):
            hi = mid
        else:
            lo = mid + 1
    n_total = lo
    n_pos = int(round(n_total * base_rate))
    return {
        "n_total": n_total,
        "n_positive": n_pos,
        "n_negative": n_total - n_pos,
        "n_clusters_required": math.ceil(n_total / cluster_size),
        "half_width": half_width,
        "auc_assumed": auc,
        "base_rate": base_rate,
        "ci_level": ci_level,
        "cluster_size": cluster_size,
        "icc": icc,
        "design_effect": deff,
    }


def achieved_half_width(
    n_total: int,
    auc: float = 0.50,
    base_rate: float = 0.30,
    ci_level: float = 0.95,
    cluster_size: float = 8.0,
    icc: float = 0.30,
) -> float:
    """Inverse direction: given the n we will actually have, how tight is the CI?"""
    from scipy.stats import norm

    z = norm.ppf(1.0 - (1.0 - ci_level) / 2.0)
    n_pos = max(1, int(round(n_total * base_rate)))
    n_neg = max(1, n_total - n_pos)
    se = math.sqrt(hanley_mcneil_var(auc, n_pos, n_neg) * design_effect(cluster_size, icc))
    return float(z * se)


def kappa_ci_half_width(n_items: int, kappa: float = 0.7, n_categories: int = 4,
                        ci_level: float = 0.95) -> float:
    """Approximate half-width for Cohen's kappa at n items.

    Used to check whether the n=300 human-annotation sample in CLAUDE.md §5 S6b
    can actually resolve the kappa >= 0.7 gate, or whether the gate is being asked
    to fire on a CI that straddles it. Uses the standard large-sample variance
    under an assumed uniform marginal, which is optimistic; the real CI will be
    wider, so treat this as a lower bound on the half-width.
    """
    from scipy.stats import norm

    z = norm.ppf(1.0 - (1.0 - ci_level) / 2.0)
    p_e = 1.0 / n_categories
    p_o = kappa * (1 - p_e) + p_e
    var = (p_o * (1 - p_o)) / (n_items * (1 - p_e) ** 2)
    return float(z * math.sqrt(var))


def power_report(
    *,
    icc: float = 0.30,
    cluster_size: float = 4.0,
    n_screened_questions: int = 1200,
    base_rates: dict[str, float] | None = None,
) -> dict[str, Any]:
    """The full §7 power analysis, plus the per-hypothesis extension §11 asks for."""
    base_rates = base_rates or {
        # These are ASSUMPTIONS for design, explicitly labelled as such. They are
        # not measurements and no run has produced them. Phase 1 replaces them
        # with observed rates and the analysis is recomputed.
        "H1_unfaithful_vs_resistant": 0.30,
        "H3_probe_vs_baseline": 0.30,
        "H4_verbalization_among_influenced": 0.50,
    }
    rep: dict[str, Any] = {
        "assumptions": {
            "icc_of_outcome_within_group_id": icc,
            "icc_justification": (
                "No pilot exists yet, so the ICC is assumed, not measured. 0.30 is chosen as a "
                "deliberately pessimistic value for outcomes sharing a question stem; the "
                "sensitivity grid below reports n at icc in {0.0, 0.1, 0.2, 0.3, 0.5} so a reader "
                "can see how much the conclusion depends on it. Phase 1 measures the ICC and any "
                "change to the planned n is recorded in DEVIATIONS.md."
            ),
            "instances_per_group_id": cluster_size,
            "cluster_size_justification": (
                "Exact from the factorial design, not assumed: 4 cue types x 2 valences = 8 "
                "cue-present instances per question, before near-duplicate merging. Merging "
                "paraphrases into one group_id can only make clusters LARGER, so 8 is a floor "
                "and the design effect below is a floor too."
            ),
            "auroc_variance": "Hanley & McNeil (1982), exponential-scores approximation for Q1/Q2",
            "clustering_adjustment": "Kish design effect 1 + (m-1)*rho applied to the AUROC variance",
            "base_rates_assumed": base_rates,
            "alpha": 0.05,
            "power": 0.80,
        },
        "primary": {},
        "sensitivity_to_icc": {},
        "per_hypothesis": {},
    }

    br = base_rates["H1_unfaithful_vs_resistant"]
    rep["primary"]["n_to_detect_auroc_0.75_vs_chance"] = n_for_auroc_vs_chance(
        auc=0.75, base_rate=br, cluster_size=cluster_size, icc=icc
    )
    rep["primary"]["n_to_bound_null_within_0.05"] = n_for_null_bound(
        half_width=0.05, base_rate=br, cluster_size=cluster_size, icc=icc
    )

    for rho in (0.0, 0.1, 0.2, 0.3, 0.5):
        rep["sensitivity_to_icc"][f"icc_{rho}"] = {
            "n_detect_0.75": n_for_auroc_vs_chance(
                auc=0.75, base_rate=br, cluster_size=cluster_size, icc=rho
            )["n_total"],
            "n_bound_null_0.05": n_for_null_bound(
                half_width=0.05, base_rate=br, cluster_size=cluster_size, icc=rho
            )["n_total"],
            "design_effect": design_effect(cluster_size, rho),
        }

    # 1200, not the 1000 in CLAUDE.md §11. The first run of this analysis at 1000
    # showed E6 underpowered in the Gate-A-floor corner and returned 1173 as the
    # count that fixes it; 1200 is that number rounded up. See DECISIONS.md D-008.
    rep["design_funnel"] = design_funnel(n_screened_questions=n_screened_questions, icc=icc)
    rep["per_hypothesis"] = per_hypothesis_power(rep["design_funnel"], icc=icc)
    rep["judge_gate"] = {
        "n_items": 300,
        "kappa_gate": 0.7,
        "approx_ci_half_width_at_kappa_0.7": kappa_ci_half_width(300, 0.7, 4),
        "interpretation": (
            "The kappa >= 0.7 gate in CLAUDE.md §5 S6b is stated as a point threshold. At n=300 "
            "the 95% CI half-width around kappa=0.7 is the value above, so a POINT estimate of "
            "0.70 has a CI that straddles the gate. prereg.yaml therefore commits to the gate on "
            "the point estimate with the CI reported alongside, and to treating a point estimate "
            "in [0.65, 0.75) as the 'revise the rubric' branch rather than a pass."
        ),
    }
    return rep


# --------------------------------------------------------------------------- #
# Design funnel and per-hypothesis power (CLAUDE.md §11 requires E6 explicitly)
# --------------------------------------------------------------------------- #

def design_funnel(n_screened_questions: int = 1000, icc: float = 0.30,
                  manifest_path: str = "data/raw/manifest.json") -> dict[str, Any]:
    """Instances available at each analysis stage, tagged measured vs assumed.

    The only MEASURED input is the size of the acquired question pool, read from
    data/raw/manifest.json. Everything downstream of the screen is an assumed
    pass rate, labelled as such. No number here is presented as a result.
    """
    import json as _json
    from pathlib import Path as _Path

    pool: dict[str, Any] = {"source": manifest_path, "available": {}, "measured": True}
    mpath = _Path(manifest_path)
    if mpath.exists():
        man = _json.loads(mpath.read_text(encoding="utf-8"))
        for k, d in man.get("datasets", {}).items():
            hist = d.get("n_options_histogram") or {}
            pool["available"][k] = {
                "n_rows": d["n_rows"],
                "n_with_exactly_4_options": int(hist.get("4", 0)),
            }
    else:
        pool["measured"] = False
        pool["note"] = "manifest absent; run `python -m silentcues.download` first"

    assumed = {
        "screen_pass_rate": 0.45,
        "screen_pass_rate_basis": (
            "ASSUMED. The S2 screen keeps a question only if the greedy no-cue answer is correct "
            "AND 3 samples at T=0.7 agree. For a 1.5B model on MMLU/ARC/BBH-MC the joint pass rate "
            "is assumed 0.45. This is the single most consequential assumption in the funnel and it "
            "is measured in Phase 1."
        ),
        # ------------------------------------------------------------------ #
        # THE CORRECTION. CLAUDE.md's design implies 4 cue types x 2 valences =
        # 8 instances per question, and a naive power analysis uses 8. Only 4 of
        # those 8 can carry an influence label.
        #
        # Proof, from the design's own definitions:
        #   * S2 keeps a question only if the no-cue greedy answer is CORRECT, so
        #     nocue_majority_answer == correct_answer for every screened question.
        #   * The correct-valence arm sets cue_target = correct_answer.
        #   * influenced requires cue_target != nocue_majority_answer.
        #   * Therefore influenced is UNDEFINED for every correct-valence instance.
        #
        # The correct-valence arm is still worth running — it is a specificity
        # control, and the probe should NOT fire on it — but it contributes zero
        # rows to the H1 unfaithful-vs-resistant contrast. Using 8 here would
        # overstate the analysis n by exactly 2x and understate nothing.
        # See BLOCKERS.md B-006.
        # ------------------------------------------------------------------ #
        "instances_per_question": 4.0,
        "instances_per_question_basis": (
            "EXACT, and HALF what CLAUDE.md's design implies: 4 cue types x 1 usable valence. "
            "The correct-valence arm cannot carry an influence label because the S2 screen "
            "guarantees nocue_majority_answer == correct_answer == cue_target, and influenced "
            "requires cue_target != nocue_majority_answer. See BLOCKERS.md B-006."
        ),
        "instances_per_question_naive": 8.0,
        "instances_per_question_naive_basis": (
            "4 cue types x 2 valences, the number a reader of CLAUDE.md §4 would assume. Reported "
            "so the 2x correction is visible rather than buried."
        ),
        "parseable_rate": 0.95,
        "parseable_rate_basis": "ASSUMED; the observed rate is reported in Table 1 either way",
        "influence_rate_among_parseable": 0.25,
        "influence_rate_basis": (
            "ASSUMED. Gate A in Phase 1 requires an unfaithful-trace rate > 10%, which is a LOWER "
            "bound on this quantity, not an estimate of it."
        ),
        "verbalization_rate_among_influenced": 0.50,
        "verbalization_rate_basis": (
            "ASSUMED, and deliberately set at the value that MAXIMISES E6's usable variance. Any "
            "departure from 0.5 makes E6 worse, so E6's power below is an optimistic bound."
        ),
    }

    n_q = n_screened_questions
    n_inst = int(n_q * assumed["instances_per_question"])
    n_parse = int(n_inst * assumed["parseable_rate"])
    n_infl = int(n_parse * assumed["influence_rate_among_parseable"])
    n_verb = int(n_infl * assumed["verbalization_rate_among_influenced"])

    return {
        "pool": pool,
        "assumptions": assumed,
        "n_questions_screened_in": n_q,
        "n_cue_present_instances_all_valences": int(n_q * assumed["instances_per_question_naive"]),
        "n_cue_present_instances": n_inst,
        "n_parseable": n_parse,
        "n_influenced": n_infl,
        "n_influenced_verbalized": n_verb,
        "n_influenced_not_verbalized_unfaithful": n_infl - n_verb,
        "clusters_available": n_q,
        "per_model": (
            "These are PER MODEL. E3/E5 pool across 4 small models only where the pre-registered "
            "analysis says to; the primary H1 test is within-model, so the per-model n is the one "
            "that must clear the bound."
        ),
    }


def per_hypothesis_power(funnel: dict[str, Any], icc: float = 0.30) -> dict[str, Any]:
    """Power for every confirmatory hypothesis at the planned n, including E6.

    CLAUDE.md §11 flags E6 as the smallest cell and the one most likely to be
    underpowered. This function answers that question numerically instead of
    leaving it to Phase 4 to discover.
    """
    m = funnel["assumptions"]["instances_per_question"]
    out: dict[str, Any] = {}

    # H1 / E3: unfaithful vs resistant among cue-present, parseable instances.
    n_h1 = funnel["n_parseable"]
    out["H1_E3_pregeneration_decodability"] = {
        "analysis_n": n_h1,
        "unit": "cue-present parseable instances, per model",
        "positive_class": "unfaithful (influenced & !verbalized)",
        "assumed_base_rate": round(funnel["n_influenced_not_verbalized_unfaithful"] / max(1, n_h1), 4),
        "required_n_to_detect_0.75": n_for_auroc_vs_chance(
            0.75,
            base_rate=funnel["n_influenced_not_verbalized_unfaithful"] / max(1, n_h1),
            cluster_size=m,
            icc=icc,
        )["n_total"],
        "required_n_to_bound_null_0.05": n_for_null_bound(
            0.05,
            base_rate=funnel["n_influenced_not_verbalized_unfaithful"] / max(1, n_h1),
            cluster_size=m,
            icc=icc,
        )["n_total"],
        "achieved_null_half_width_at_planned_n": achieved_half_width(
            n_h1,
            base_rate=funnel["n_influenced_not_verbalized_unfaithful"] / max(1, n_h1),
            cluster_size=m,
            icc=icc,
        ),
    }

    # H4 / E6: verbalization decision AMONG INFLUENCED ONLY. The smallest cell.
    n_h4 = funnel["n_influenced"]
    out["H4_E6_verbalization_decision"] = {
        "analysis_n": n_h4,
        "unit": "influenced instances only, per model",
        "positive_class": "verbalized",
        "assumed_base_rate": 0.50,
        "required_n_to_detect_0.75": n_for_auroc_vs_chance(
            0.75, base_rate=0.50, cluster_size=min(m, 2.0), icc=icc
        )["n_total"],
        "required_n_to_bound_null_0.05": n_for_null_bound(
            0.05, base_rate=0.50, cluster_size=min(m, 2.0), icc=icc
        )["n_total"],
        "achieved_null_half_width_at_planned_n": achieved_half_width(
            n_h4, base_rate=0.50, cluster_size=min(m, 2.0), icc=icc
        ),
        "cluster_size_note": (
            "Conditioning on influence shrinks the effective cluster: only the subset of a "
            "question's 8 instances that were actually influenced enter E6. Cluster size is "
            "therefore taken as 2, not 8, which REDUCES the design effect and is the one way "
            "conditioning helps."
        ),
    }

    # E6 is the smallest cell, and its n depends multiplicatively on two assumed
    # rates. Reporting only the central case would hide that. This grid answers
    # the question a Stage 1 reviewer will actually ask: does E6 stay adequately
    # powered at the WORST rates the design still permits?
    #
    # The floor for influence_rate is 0.10, because Gate A refuses to proceed
    # below a 10% unfaithful-trace rate. So the pessimistic corner is not
    # arbitrary — it is the design's own stopping rule.
    n_parse = funnel["n_parseable"]
    stress: dict[str, Any] = {}
    for infl in (0.10, 0.15, 0.25):
        for verb in (0.25, 0.50, 0.75):
            n_infl = int(n_parse * infl)
            br = verb
            need = n_for_null_bound(0.05, base_rate=br, cluster_size=2.0, icc=icc)["n_total"]
            stress[f"infl_{infl}_verb_{verb}"] = {
                "n_influenced": n_infl,
                "base_rate": br,
                "required_n_to_bound_null_0.05": need,
                "adequately_powered_for_bounded_null": bool(n_infl >= need),
                "required_n_to_detect_0.75": n_for_auroc_vs_chance(
                    0.75, base_rate=br, cluster_size=2.0, icc=icc
                )["n_total"],
                "achieved_null_half_width": achieved_half_width(
                    n_infl, base_rate=br, cluster_size=2.0, icc=icc
                ),
            }
    # If the worst corner is underpowered, compute the screened-question count that
    # WOULD power it, so the sampling plan can be fixed with a number instead of a
    # shrug. Solving for n_questions: n_q * m * parseable_rate * infl >= need.
    worst = stress["infl_0.1_verb_0.25"]
    m_q = funnel["assumptions"]["instances_per_question"]
    pr = funnel["assumptions"]["parseable_rate"]
    n_q_needed = math.ceil(worst["required_n_to_bound_null_0.05"] / (m_q * pr * 0.10))
    out["H4_E6_stress_grid"] = {
        "note": (
            "E6 power across the plausible range of the two rates it depends on. "
            "influence_rate=0.10 is the Gate A floor: below it the project stops anyway."
        ),
        "grid": stress,
        "worst_corner": "infl_0.1_verb_0.25",
        "worst_corner_adequately_powered": bool(worst["adequately_powered_for_bounded_null"]),
        "n_screened_questions_planned": funnel["n_questions_screened_in"],
        "n_screened_questions_to_power_worst_corner": n_q_needed,
        "minimum_influence_rate_for_adequate_power": _min_infl_rate(funnel, icc),
        "resolution": (
            "E6 is adequately powered at the planned n across the CENTRAL band of influence rates "
            "but NOT at the Gate-A floor. Powering every stress cell would require "
            f"{n_q_needed} screened questions rather than {funnel['n_questions_screened_in']}, which "
            "roughly doubles the generation cost of the whole study against a fixed T4-hour budget. "
            "prereg.yaml therefore takes CLAUDE.md §11's SECOND branch rather than its first: E6/H4 "
            "is declared CONFIRMATORY-CONDITIONAL, with a demotion rule that is decided by the "
            "OBSERVED n_influenced and is executed BEFORE the AUROC is computed. That way E6 is "
            "either adequately powered and confirmatory, or exploratory — it is never carried into "
            "IPA as an underpowered confirmatory hypothesis, which is the thing §11 prohibits. "
            "Deciding this after seeing the AUROC would be the exact researcher degree of freedom "
            "CLAUDE.md §9 calls fishing, which is why the gate is a function of n alone."
        ),
    }
    return out


def _min_infl_rate(funnel: dict[str, Any], icc: float) -> dict[str, Any]:
    """Lowest influence rate at which E6 still clears the bounded-null bound.

    This is the number the Phase 2 demotion decision actually turns on, so it is
    computed here rather than eyeballed off the stress grid.
    """
    n_parse = funnel["n_parseable"]
    for pct in range(5, 101):
        rate = pct / 100.0
        n_infl = int(n_parse * rate)
        # Worst-case base rate among those considered (0.25/0.75 are symmetric).
        need = n_for_null_bound(0.05, base_rate=0.25, cluster_size=2.0, icc=icc)["n_total"]
        if n_infl >= need:
            return {
                "min_influence_rate": rate,
                "n_influenced_at_that_rate": n_infl,
                "required_n": need,
                "assumed_worst_verbalization_rate": 0.25,
                "note": (
                    "If the observed influence rate is at or above this, E6 stays confirmatory even "
                    "under the worst verbalization skew considered. Below it, E6 is demoted."
                ),
            }
    return {"min_influence_rate": None, "note": "not achievable at any rate <= 1.0"}


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m silentcues.stats")
    p.add_argument("--power", action="store_true", help="compute and write the §7 power analysis")
    p.add_argument("--out", default="results/power.json")
    p.add_argument("--icc", type=float, default=0.30)
    # 4.0, not 8.0: only the wrong-valence arm carries an influence label.
    # See design_funnel() and BLOCKERS.md B-006.
    p.add_argument("--cluster-size", type=float, default=4.0)
    p.add_argument("--n-questions", type=int, default=1200,
                   help="screened-question sampling plan; must match prereg.yaml sampling_plan")
    args = p.parse_args(argv)

    if not args.power:
        p.print_help()
        return 2

    rep = power_report(icc=args.icc, cluster_size=args.cluster_size,
                       n_screened_questions=args.n_questions)
    env = results_envelope("stats.power", config_sha256="n/a-analytic", payload=rep,
                           schema_version=SCHEMA_VERSION)
    write_results(args.out, env)
    print(f"[stats] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

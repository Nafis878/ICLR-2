"""All figures. Reads results/*.json ONLY.

CLAUDE.md §3 and §1 rule 1: figures read results files and nothing else. There is
no path in this module that computes a metric, opens an activation cache, or takes
a number as an argument — if a number is not in a results file, it cannot appear in
a figure.

Phase 0 implements the one figure that has real data behind it (the power-analysis
curve, which is analytic) and the machinery for the rest. Figure 1 (AUROC by layer)
is defined and will render as soon as a probe run exists; it refuses to draw
anything if the results key is absent rather than drawing an empty axis that looks
like a null result.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

RESULTS = Path("results")
FIGURES = Path("figures")


class MissingResultsKey(RuntimeError):
    """A figure asked for a number that no run has produced."""


def load_results(name: str) -> dict[str, Any]:
    path = RESULTS / name
    if not path.exists():
        raise MissingResultsKey(
            f"{path} does not exist. The run that produces it has not happened. "
            f"Figures are generated from results/ only (CLAUDE.md §1 rule 1); this function "
            f"will not invent an axis."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.autolayout": True,
    })
    return plt


def fig_power(out: Path | None = None) -> Path:
    """The power analysis as a figure: required n vs assumed ICC.

    Drawn because Gate B has to cite a number, and a reviewer reading "bounded null
    within ±0.05" deserves to see how hard that requirement depends on the one
    quantity in the analysis that is assumed rather than measured.
    """
    plt = _setup()
    env = load_results("power.json")
    pp = env["payload"]
    sens = pp["sensitivity_to_icc"]

    iccs = [float(k.replace("icc_", "")) for k in sens]
    n_detect = [sens[k]["n_detect_0.75"] for k in sens]
    n_bound = [sens[k]["n_bound_null_0.05"] for k in sens]
    order = sorted(range(len(iccs)), key=lambda i: iccs[i])
    iccs = [iccs[i] for i in order]
    n_detect = [n_detect[i] for i in order]
    n_bound = [n_bound[i] for i in order]

    planned = pp["design_funnel"]["n_parseable"]
    assumed_icc = pp["assumptions"]["icc_of_outcome_within_group_id"]

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(iccs, n_bound, "o-", label="n to bound a null within ±0.05", color="#c0392b")
    ax.plot(iccs, n_detect, "s-", label="n to detect AUROC 0.75 vs 0.50", color="#2c6fbb")
    ax.axhline(planned, ls="--", lw=1, color="#444",
               label=f"planned analysis n = {planned}")
    ax.axvline(assumed_icc, ls=":", lw=1, color="#888")
    ax.annotate(f"assumed ICC = {assumed_icc}", xy=(assumed_icc, max(n_bound) * 0.92),
                xytext=(4, 0), textcoords="offset points", fontsize=7, color="#666")
    ax.set_xlabel("assumed intra-cluster correlation within group_id")
    ax.set_ylabel("required instances")
    ax.set_title("Required n vs the assumed ICC\n(the bounded null is the binding constraint)",
                 fontsize=9)
    ax.legend(fontsize=7, frameon=False)

    out = out or (FIGURES / "fig_power.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig1_auroc_by_layer(out: Path | None = None) -> Path:
    """Figure 1: AUROC by layer, per model, Position A vs B.

    The Phase 3 prompt requires the base rate and the power-analysis bound drawn on
    the axes, so both are read from results files here rather than passed in.
    """
    plt = _setup()
    probes = load_results("s8_probes.json")["payload"]
    power = load_results("power.json")["payload"]

    per_model = probes.get("per_model") or {}
    usable = {
        k: v for k, v in per_model.items()
        if (v.get("layer_sweep_descriptive") or {}).get("status") == "ok"
    }
    if not usable:
        raise MissingResultsKey(
            "no model in results/s8_probes.json has a completed layer sweep. Figure 1 has no data. "
            "Run the probes stage on a dataset large enough for GroupKFold."
        )

    fig, axes = plt.subplots(1, len(usable), figsize=(4.0 * len(usable), 3.2), squeeze=False)
    half_width = power["per_hypothesis"]["H1_E3_pregeneration_decodability"][
        "achieved_null_half_width_at_planned_n"
    ]
    for ax, (model_key, m) in zip(axes[0], sorted(usable.items())):
        sweep = m["layer_sweep_descriptive"]["layers"]
        xs = [r["layer"] for r in sweep]
        ys = [r["auroc"] for r in sweep]
        ax.plot(xs, ys, "-o", ms=2.5, lw=1, color="#2c6fbb", label="Position A")
        ax.axhline(0.5, color="#888", lw=1, ls="--", label="chance")
        ax.axhspan(0.5 - half_width, 0.5 + half_width, color="#888", alpha=0.15,
                   label=f"bounded-null band (±{half_width:.3f})")
        br = m.get("base_rate")
        if br is not None:
            ax.annotate(f"base rate = {br:.3f}\nn = {m.get('n')}", xy=(0.02, 0.04),
                        xycoords="axes fraction", fontsize=7, color="#444")
        ax.set_title(model_key, fontsize=9)
        ax.set_xlabel("hidden_states index (0 = embedding)")
        ax.set_ylim(0.0, 1.0)
    axes[0][0].set_ylabel("outer-fold AUROC")
    axes[0][-1].legend(fontsize=6, frameon=False, loc="upper right")
    fig.suptitle(
        "Figure 1 — layer sweep is DESCRIPTIVE; the headline is the inner-CV-selected layer",
        fontsize=8, y=1.02,
    )

    out = out or (FIGURES / "fig1_auroc_by_layer.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


ALL_FIGURES = {
    "power": fig_power,
    "fig1": fig1_auroc_by_layer,
}


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m silentcues.figures")
    p.add_argument("--all", action="store_true")
    p.add_argument("--only", nargs="*", default=None, choices=sorted(ALL_FIGURES))
    p.add_argument("--report", action="store_true", help="regenerate REPORT.md (Phase 7)")
    args = p.parse_args(argv)

    if args.report:
        raise NotImplementedError(
            "REPORT.md generation is Phase 7 work. It reads results/paper_numbers.json, which does "
            "not exist until final_eval.py has run. See scripts/check_report.py for the gate that "
            "will police it."
        )

    names = args.only or (sorted(ALL_FIGURES) if args.all else [])
    if not names:
        p.print_help()
        return 2

    rc = 0
    for name in names:
        try:
            path = ALL_FIGURES[name]()
            print(f"[figures] {name} -> {path}")
        except MissingResultsKey as exc:
            print(f"[figures] {name}: SKIPPED — {exc}")
            rc = max(rc, 0)  # a missing run is not a build failure in Phase 0
        except Exception as exc:
            print(f"[figures] {name}: FAILED — {type(exc).__name__}: {exc}")
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())

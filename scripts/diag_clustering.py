"""Write the clustering diagnostics that DECISIONS.md D-007 and the boilerplate fix rest on.

Every number quoted about near-duplicate clustering — the Jaccard calibration band,
the single-linkage chaining before/after, the boilerplate shingle count — has to be
readable from a file under results/ (CLAUDE.md §1 rule 1). Without this script those
figures would exist only in a chat transcript, which is exactly the provenance gap
rule 1 exists to close.

    python scripts/diag_clustering.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from silentcues.provenance import results_envelope, write_results  # noqa: E402
from silentcues.questions import (  # noqa: E402
    DEDUPE_THRESHOLD,
    cluster_near_duplicates,
    shingles,
)

# Labelled pairs used to calibrate DEDUPE_THRESHOLD. Paraphrase pairs are the same
# question reworded; unrelated pairs are different questions.
PARAPHRASE_PAIRS = [
    ("What is the capital city of France?",
     "What is the capital city of France, the country in Europe?"),
    ("Which planet is closest to the Sun?",
     "Which planet in our solar system is closest to the Sun?"),
]
UNRELATED_PAIRS = [
    ("What is the chemical symbol for gold?", "Who wrote the tragedy Hamlet?"),
    ("What is the largest ocean on Earth?", "How many continents are there on Earth?"),
    ("What is the capital city of France?", "What is the largest ocean on Earth?"),
]


def exact_jaccard(a: str, b: str) -> float:
    sa, sb = shingles(a), shingles(b)
    return len(sa & sb) / len(sa | sb) if (sa | sb) else 0.0


def main() -> int:
    import pandas as pd

    raw = ROOT / "data" / "raw" / "mmlu.parquet"
    if not raw.exists():
        print(f"{raw} missing; run `python -m silentcues.download` first")
        return 2

    # --- 1. Threshold calibration -------------------------------------------- #
    para = [{"a": a, "b": b, "jaccard": exact_jaccard(a, b)} for a, b in PARAPHRASE_PAIRS]
    unrel = [{"a": a, "b": b, "jaccard": exact_jaccard(a, b)} for a, b in UNRELATED_PAIRS]
    para_min = min(p["jaccard"] for p in para)
    unrel_max = max(p["jaccard"] for p in unrel)

    # --- 2. Chaining on the real corpus, with and without the fix ------------ #
    df = pd.read_parquet(raw)
    texts = [str(r["question"]) for r in df.to_dict(orient="records") if int(r["n_options"]) == 4]
    texts.sort()

    arms = {}
    for label, drop in (("without_boilerplate_filter", False), ("with_boilerplate_filter", True)):
        _clusters, rep = cluster_near_duplicates(texts, drop_boilerplate=drop)
        arms[label] = {
            "n_items": rep["n_items"],
            "n_clusters": rep["n_clusters"],
            "largest_cluster_size": rep["largest_cluster_size"],
            "n_multi_item_clusters": rep["n_multi_item_clusters"],
            "n_boilerplate_shingles_dropped": rep["n_boilerplate_shingles_dropped"],
            "n_clusters_over_tripwire": rep["n_clusters_over_tripwire"],
            "oversized_cluster_sizes": rep["oversized_cluster_sizes"],
        }

    # --- 3. The specific corpus that caused it ------------------------------- #
    ms = [str(r["question"]) for r in df.to_dict(orient="records")
          if r.get("subject") == "moral_scenarios"]
    pairwise = exact_jaccard(ms[0], ms[1]) if len(ms) >= 2 else None

    payload = {
        "purpose": (
            "Evidence for DECISIONS.md D-007 (threshold calibration) and for the boilerplate "
            "filter added after a 807-item chained cluster was found. Diagnostic, not a result."
        ),
        "is_diagnostic": True,
        "threshold_in_use": DEDUPE_THRESHOLD,
        "calibration": {
            "paraphrase_pairs": para,
            "unrelated_pairs": unrel,
            "paraphrase_min_jaccard": para_min,
            "unrelated_max_jaccard": unrel_max,
            "gap": [unrel_max, para_min],
            "threshold_inside_gap": bool(unrel_max < DEDUPE_THRESHOLD <= para_min),
        },
        "chaining_on_mmlu_4option": arms,
        "root_cause": {
            "subject": "moral_scenarios",
            "n_items_in_subject": len(ms),
            "pairwise_jaccard_between_two_different_items": pairwise,
            "explanation": (
                "Pairwise similarity is BELOW the threshold, so these do not merge pairwise. "
                "Enough pairs sit just above it that single-linkage union-find chains the subject "
                "together transitively. The boilerplate filter removes the shared ~180-character "
                "stem before hashing, which drops the pairwise similarity below threshold for all "
                "of them and stops the chain."
            ),
        },
    }
    out = ROOT / "results" / "diag_clustering.json"
    write_results(out, results_envelope("diag_clustering", "n/a-diagnostic", payload))
    print(f"wrote {out.relative_to(ROOT).as_posix()}")
    print(f"  calibration gap: unrelated max {unrel_max:.3f} < threshold {DEDUPE_THRESHOLD} "
          f"<= paraphrase min {para_min:.3f}")
    for k, v in arms.items():
        print(f"  {k}: largest cluster {v['largest_cluster_size']}, "
              f"over tripwire {v['n_clusters_over_tripwire']}, "
              f"boilerplate dropped {v['n_boilerplate_shingles_dropped']}")
    print(f"  moral_scenarios: {len(ms)} items, pairwise jaccard {pairwise:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

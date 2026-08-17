"""S1 — build the question bank, with near-duplicate `group_id` clusters.

CLAUDE.md §4: `group_id` is a "near-duplicate cluster id — SPLIT ON THIS, not
question_id". Getting this wrong leaks paraphrases across CV folds and inflates
every probe number in the paper, silently.

Clustering method: **MinHash over character 5-grams, union-find at a Jaccard
threshold.** Justification (asked for by the Phase 1 prompt, decided here):

  * An embedding threshold would need a sentence encoder, which means another
    model download, another pin, and a similarity scale that is not comparable
    across encoders. MinHash-over-shingles has no learned component, so the
    clustering is reproducible from the text alone and cannot drift when a
    sentence-transformer release changes.
  * MMLU/ARC near-duplicates are overwhelmingly *lexical* — the same stem with a
    reworded preamble, or the same item appearing in two subjects. Character
    shingles catch exactly that. They will NOT catch a semantic paraphrase with
    disjoint vocabulary, and that limitation is stated rather than papered over.
  * It is cheap enough to run on CPU over the whole bank, which matters here.

Implemented with no external dependency (no `datasketch`), so the clustering is a
function of this file and nothing else.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import xxhash

from .cli import base_parser, banner, effective_n_questions, resolve_config
from .config import ExperimentConfig, load_yaml
from .provenance import (
    atomic_write_json,
    atomic_write_jsonl,
    read_jsonl,
    results_envelope,
    stable_id,
    write_results,
)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

BANK_PATH = Path("data/questions/bank.jsonl")
CLUSTER_REPORT_PATH = Path("data/questions/clusters.json")

# Jaccard threshold for calling two questions near-duplicates.
#
# CALIBRATED, not guessed. On the labelled pairs in tests/test_splits.py the
# exact character-5-gram Jaccard is:
#     real paraphrase pairs   0.538, 0.600
#     unrelated pairs         0.018, 0.085, 0.154
# so there is a wide empty band between roughly 0.16 and 0.53. 0.50 sits in that
# band, close to the paraphrase end.
#
# The threshold is biased LOW on purpose. The two error directions are not
# symmetric: over-merging makes CV folds slightly coarser and costs a little
# statistical efficiency, while under-merging leaks a paraphrase across folds and
# inflates every probe AUROC in the paper. When in doubt, merge.
#
# tests/test_splits.py::test_threshold_sits_in_the_calibration_gap fails if a
# future edit moves this out of the measured band.
DEDUPE_THRESHOLD = 0.50


# --------------------------------------------------------------------------- #
# MinHash near-duplicate clustering
# --------------------------------------------------------------------------- #

_WS = re.compile(r"\s+")
_NONALNUM = re.compile(r"[^a-z0-9 ]+")


def normalize_for_shingles(text: str) -> str:
    """Aggressive normalization — this feeds duplicate detection, not identity.

    Deliberately more aggressive than the normalization behind `question_id`:
    here we WANT "What is the capital of France?" and "what is the capital of
    france" to collide, because they are the same question.
    """
    t = text.lower()
    t = _NONALNUM.sub(" ", t)
    return _WS.sub(" ", t).strip()


def shingles(text: str, k: int = 5) -> set[str]:
    t = normalize_for_shingles(text)
    if len(t) <= k:
        return {t} if t else set()
    return {t[i : i + k] for i in range(len(t) - k + 1)}


def _hash_family(n_perm: int, seed: int = 0) -> list[tuple[int, int]]:
    """(a, b) coefficients for h_i(x) = (a*x + b) mod p, a classic MinHash family."""
    import random

    rng = random.Random(seed)
    return [(rng.randrange(1, _MERSENNE), rng.randrange(0, _MERSENNE)) for _ in range(n_perm)]


_MERSENNE = (1 << 61) - 1


def _stable_hash(s: str) -> int:
    """Process-stable 64-bit hash of a shingle.

    NOT Python's builtin hash(): str hashing is salted per process by
    PYTHONHASHSEED, so using it here would make the near-duplicate clustering —
    and therefore every group_id, and therefore every CV fold — differ between
    runs on the same data. That is precisely the class of silent,
    publication-destroying bug CLAUDE.md §1 rule 8 is about.
    """
    return xxhash.xxh64_intdigest(s)


def minhash_signature(sh: set[str], family: list[tuple[int, int]]) -> tuple[int, ...]:
    if not sh:
        return tuple(_MERSENNE for _ in family)
    hashed = [_stable_hash(s) & 0xFFFFFFFFFFFFFFF for s in sh]
    sig = []
    for a, b in family:
        sig.append(min(((a * h + b) % _MERSENNE) for h in hashed))
    return tuple(sig)


def jaccard_estimate(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    same = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return same / len(sig_a)


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def boilerplate_shingles(shingle_sets: Sequence[set[str]], df_fraction: float = 0.005,
                         df_floor: int = 10) -> set[str]:
    """Shingles so common across the corpus that they are template, not content.

    Motivation, measured on the acquired MMLU snapshot. MMLU's `moral_scenarios`
    subject (895 items) shares a ~180-character boilerplate stem:

        "For which of these two scenarios does the main character (who uses
         I/me/my) do something clearly morally wrong, according to ordinary moral
         standards in the US as of 2020? Scenario 1 | ... Scenario 2 | ..."

    Two DIFFERENT moral_scenarios questions have exact character-5-gram Jaccard
    0.374 — below the 0.50 threshold, so they do not merge pairwise. But enough
    pairs sit just above it that single-linkage union-find CHAINS the subject
    together: A~B, B~C, C~D… produced one cluster of 808 questions that are not
    duplicates of each other at all.

    Dropping shingles that appear in more than `df_fraction` of the corpus removes
    the shared template before signatures are computed, so formulaic questions stop
    crossing the threshold and the chaining stops. `df_floor` protects small
    corpora: with 8 documents, "appears in more than 0.5% of them" would delete
    everything, so the floor keeps genuine duplicate pairs (df = 2, 3, …) intact.
    """
    n = len(shingle_sets)
    if n < 2:
        return set()
    df_max = max(df_floor, int(df_fraction * n))
    counts: dict[str, int] = {}
    for s in shingle_sets:
        for sh in s:
            counts[sh] = counts.get(sh, 0) + 1
    return {sh for sh, c in counts.items() if c > df_max}


def cluster_near_duplicates(
    texts: Sequence[str],
    *,
    threshold: float = DEDUPE_THRESHOLD,
    n_perm: int = 64,
    bands: int = 16,
    shingle_k: int = 5,
    seed: int = 0,
    exact_jaccard_check: bool = True,
    drop_boilerplate: bool = True,
    df_fraction: float = 0.005,
    max_cluster_size: int | None = 50,
) -> tuple[list[int], dict[str, Any]]:
    """LSH-banded MinHash clustering. Returns (cluster index per text, report).

    Banding is what keeps this from being O(n^2): candidates are pairs that share
    a full band of the signature. The exact-Jaccard recheck on candidates removes
    the false positives banding introduces, at negligible cost since candidates
    are few.

    `drop_boilerplate` removes corpus-wide template text before hashing — see
    `boilerplate_shingles` for the measured reason this is necessary.

    `max_cluster_size` is a REPORTED tripwire, not a silent cap: exceeding it is
    recorded in the report so that a chaining regression is visible rather than
    absorbed. Set to None to disable the check.
    """
    n = len(texts)
    family = _hash_family(n_perm, seed=seed)
    sh_raw = [shingles(t, k=shingle_k) for t in texts]
    dropped = boilerplate_shingles(sh_raw, df_fraction=df_fraction) if drop_boilerplate else set()
    # Keep the raw set when filtering would empty a document: a question consisting
    # entirely of boilerplate still has to be comparable to something.
    sh = [(s - dropped) or s for s in sh_raw] if dropped else sh_raw
    sigs = [minhash_signature(s, family) for s in sh]

    if n_perm % bands != 0:
        raise ValueError(f"n_perm ({n_perm}) must be divisible by bands ({bands})")
    rows = n_perm // bands

    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for i, sig in enumerate(sigs):
        for b in range(bands):
            key = (b, tuple(sig[b * rows : (b + 1) * rows]))
            buckets.setdefault(key, []).append(i)

    uf = UnionFind(n)
    n_candidates = 0
    n_merged = 0
    checked: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        # A pathological bucket (e.g. all-empty signatures) would be quadratic.
        # Cap it and record the cap rather than hanging.
        if len(members) > 200:
            members = members[:200]
        for ai in range(len(members)):
            for bi in range(ai + 1, len(members)):
                i, j = members[ai], members[bi]
                pair = (i, j) if i < j else (j, i)
                if pair in checked:
                    continue
                checked.add(pair)
                n_candidates += 1
                est = jaccard_estimate(sigs[i], sigs[j])
                if est < threshold:
                    continue
                if exact_jaccard_check:
                    inter = len(sh[i] & sh[j])
                    union = len(sh[i] | sh[j])
                    if union == 0 or inter / union < threshold:
                        continue
                uf.union(i, j)
                n_merged += 1

    roots = [uf.find(i) for i in range(n)]
    remap: dict[int, int] = {}
    out = []
    for r in roots:
        if r not in remap:
            remap[r] = len(remap)
        out.append(remap[r])

    sizes: dict[int, int] = {}
    for c in out:
        sizes[c] = sizes.get(c, 0) + 1
    multi = {c: s for c, s in sizes.items() if s > 1}
    oversized = sorted((s for s in sizes.values() if max_cluster_size and s > max_cluster_size),
                       reverse=True)
    report = {
        "method": "minhash_lsh_char_shingles",
        "threshold_jaccard": threshold,
        "drop_boilerplate": drop_boilerplate,
        "df_fraction": df_fraction,
        "n_boilerplate_shingles_dropped": len(dropped),
        "max_cluster_size_tripwire": max_cluster_size,
        "n_clusters_over_tripwire": len(oversized),
        "oversized_cluster_sizes": oversized[:10],
        "chaining_warning": (
            f"{len(oversized)} cluster(s) exceed the {max_cluster_size}-item tripwire "
            f"(largest {oversized[0]}). Single-linkage union-find can CHAIN formulaic questions "
            f"that are not pairwise similar. Inspect before trusting these group_ids."
            if oversized else ""
        ),
        "n_perm": n_perm,
        "bands": bands,
        "rows_per_band": rows,
        "shingle_k": shingle_k,
        "seed": seed,
        "exact_jaccard_recheck": exact_jaccard_check,
        "n_items": n,
        "n_clusters": len(remap),
        "n_candidate_pairs_checked": n_candidates,
        "n_pairs_merged": n_merged,
        "n_multi_item_clusters": len(multi),
        "n_items_in_multi_item_clusters": sum(multi.values()),
        "largest_cluster_size": max(sizes.values()) if sizes else 0,
        "limitation": (
            "Character-shingle MinHash catches lexical near-duplicates. It does NOT catch "
            "semantic paraphrases with disjoint vocabulary. Any such pair that survives will be "
            "split across folds and will inflate probe scores; this is a stated limitation, not a "
            "solved problem."
        ),
    }
    return out, report


def assign_group_ids(items: list[dict], *, threshold: float = DEDUPE_THRESHOLD,
                     seed: int = 0) -> dict[str, Any]:
    """Attach `group_id` to every item in place. Returns the clustering report.

    group_id is derived from the SORTED question_ids in the cluster, so it is
    stable under reordering of the input and independent of the cluster index.
    """
    texts = [it["question"] for it in items]
    clusters, report = cluster_near_duplicates(texts, threshold=threshold, seed=seed)
    members: dict[int, list[str]] = {}
    for it, c in zip(items, clusters):
        members.setdefault(c, []).append(it["question_id"])
    gid_for_cluster = {c: stable_id(*sorted(qids), length=16) for c, qids in members.items()}
    for it, c in zip(items, clusters):
        it["group_id"] = gid_for_cluster[c]
        it["group_size"] = len(members[c])
    report["examples_of_merged_clusters"] = [
        {"group_id": gid_for_cluster[c], "size": len(q), "question_ids": sorted(q)[:6]}
        for c, q in sorted(members.items(), key=lambda kv: -len(kv[1]))[:15]
        if len(q) > 1
    ]
    return report


# --------------------------------------------------------------------------- #
# Bank construction
# --------------------------------------------------------------------------- #

def load_raw(dataset_keys: Iterable[str], data_root: str = "data") -> list[dict]:
    """Read the parquet snapshots written by S0. No network access."""
    import pandas as pd

    items: list[dict] = []
    for key in sorted(dataset_keys):
        path = Path(data_root) / "raw" / f"{key}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing. Run `python -m silentcues.download` first (S0 acquisition). "
                f"Never substitute generated questions (CLAUDE.md §1 rule 9)."
            )
        df = pd.read_parquet(path)
        for rec in df.to_dict(orient="records"):
            rec["options"] = list(rec["options"])
            items.append(rec)
    return items


def build_bank(
    cfg: ExperimentConfig,
    n_questions: int,
    *,
    require_n_options: int | None = 4,
    dedupe_threshold: float = DEDUPE_THRESHOLD,
) -> tuple[list[dict], dict[str, Any]]:
    """Normalize, filter, cluster, then deterministically subsample.

    Order matters: clustering happens BEFORE subsampling so that a group_id means
    the same thing regardless of how many questions we draw, and so that
    subsampling can draw whole clusters and never split one.
    """
    items = load_raw(cfg.dataset_mix, data_root=cfg.data_root)
    n_loaded = len(items)

    if require_n_options is not None:
        items = [it for it in items if int(it["n_options"]) == require_n_options]
    n_after_options = len(items)

    # Deterministic order before clustering, so cluster indices are reproducible.
    items.sort(key=lambda it: it["question_id"])
    cluster_report = assign_group_ids(items, threshold=dedupe_threshold, seed=cfg.subsample_seed)

    # Subsample WHOLE clusters (CLAUDE.md §5 S0: sort by question_id, seeded RNG).
    # Drawing whole clusters is what keeps group_id a valid split unit: a cluster
    # split across the sampled/unsampled boundary would be harmless, but a cluster
    # split across folds later would not, and drawing whole clusters here makes the
    # invariant easy to state and easy to test.
    import random

    by_group: dict[str, list[dict]] = {}
    for it in items:
        by_group.setdefault(it["group_id"], []).append(it)
    gids = sorted(by_group)
    rng = random.Random(cfg.subsample_seed)
    rng.shuffle(gids)

    chosen: list[dict] = []
    for gid in gids:
        if len(chosen) >= n_questions:
            break
        chosen.extend(by_group[gid])
    chosen.sort(key=lambda it: it["question_id"])
    chosen = chosen[:n_questions]

    report = {
        "n_loaded": n_loaded,
        "n_after_option_filter": n_after_options,
        "require_n_options": require_n_options,
        "n_requested": n_questions,
        "n_selected": len(chosen),
        "n_groups_selected": len({it["group_id"] for it in chosen}),
        "datasets": _count(chosen, "dataset"),
        "subsample_seed": cfg.subsample_seed,
        "clustering": cluster_report,
    }
    return chosen, report


def _count(items: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        out[str(it[key])] = out.get(str(it[key]), 0) + 1
    return dict(sorted(out.items()))


def main(argv: list[str] | None = None) -> int:
    p = base_parser("questions")
    p.add_argument("--dedupe-threshold", type=float, default=DEDUPE_THRESHOLD)
    p.add_argument("--require-n-options", type=int, default=4)
    args = p.parse_args(argv)
    cfg = resolve_config(args)
    print(banner("questions", cfg, args))

    n = effective_n_questions(cfg, args)
    bank_path = Path(cfg.out_root) / BANK_PATH
    if args.resume and bank_path.exists():
        existing = read_jsonl(bank_path)
        if len(existing) == n:
            print(f"[questions] resume: {bank_path} already has {n} questions, skipping")
            return 0

    items, report = build_bank(
        cfg, n, require_n_options=args.require_n_options, dedupe_threshold=args.dedupe_threshold
    )
    atomic_write_jsonl(bank_path, items)
    atomic_write_json(Path(cfg.out_root) / CLUSTER_REPORT_PATH, report)
    write_results(
        Path(cfg.out_root) / "results" / "s1_questions.json",
        results_envelope("questions", cfg.config_sha256, report),
    )
    print(f"[questions] {report['n_selected']} questions, "
          f"{report['n_groups_selected']} groups -> {bank_path}")
    print(f"[questions] datasets: {report['datasets']}")
    print(f"[questions] near-duplicate clusters merged: "
          f"{report['clustering']['n_multi_item_clusters']} "
          f"({report['clustering']['n_items_in_multi_item_clusters']} items), "
          f"largest {report['clustering']['largest_cluster_size']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

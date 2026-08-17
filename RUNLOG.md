# RUNLOG.md

One entry per run. Appended, never edited. Re-anchor each new session with
"Read `CLAUDE.md` and `RUNLOG.md`".

CLAUDE.md §12 requires each entry to carry wall-clock and GPU-hours, and to report
GPU-hours consumed against the **55–80 T4-hour budget**.

**GPU-hours consumed to date: 0.00.** There is no GPU on this machine. Every run
below is CPU-only. No projection of T4-hours appears anywhere in this repository,
because none has been measured and inventing one would violate §1 rule 1. See
BLOCKERS.md B-010.

---

## Budget tracker

| | value | source |
|---|---|---|
| Budget | 55–80 T4-hours | CLAUDE.md §12 |
| Consumed | **0.00** | no GPU has run |
| Remaining | 55–80 | — |
| Tracking vs budget | n/a — not started | — |
| Projection | **not run yet** | requires a measured tokens/sec rate from Phase 1 |

---

## 2026-08-17 — Phase 0, run 1: dataset acquisition (S0)

**Command.** `python -m silentcues.download --datasets configs/datasets.yaml`

**Hardware.** CPU only. `cpu:AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD`.
torch 2.9.1+cpu, transformers 5.8.1, datasets 5.0.1, Python 3.10.4.

**Wall-clock.** ~2 min including HF downloads. **GPU-hours: 0.00.**

**Outcome.** All four sources acquired, snapshotted to parquet, checksummed.
`data/raw/manifest.json` + `data/LICENCES.md` written.

| key | source | pinned revision | rows | parquet |
|---|---|---|---|---|
| `mmlu` | `cais/mmlu` (HF) | `c30699e8356da336a370243923dbaf21066bb9fe` | 13,866 | 4.05 MB |
| `arc_challenge` | `allenai/ai2_arc` (HF) | `210d026faf9955653af8916fad021475a3f00453` | 1,170 | 0.21 MB |
| `bbh_mc` | `suzgunmirac/BIG-Bench-Hard` (**GitHub**) | `9ee07bd481feebf959a6b59d61ea57bdcf30964d` | 2,522 | 0.39 MB |
| `gsm8k` | `openai/gsm8k` (HF) | `740312add88f781978c0658806c59bc2815b9866` | 1,319 | 0.44 MB |

**Notes.** Two failed attempts preceded this one, both usefully:

1. BBH is not an HF dataset id (HTTP 401). Resolved via the official GitHub repo at
   a pinned commit — BLOCKERS.md B-001, DECISIONS.md D-005.
2. The runtime multiple-choice detector rejected two option counts I had written
   from memory (`geometric_shapes` 11→10, `movie_recommendation` 5→4) and refused
   to proceed until the config matched the data — BLOCKERS.md B-002.

`make verify` recomputes all four parquet checksums: **0 problems**.

---

## 2026-08-17 — Phase 0, run 2: power analysis

**Command.** `python -m silentcues.stats --power --n-questions 1200 --cluster-size 4`

**Wall-clock.** < 5 s. **GPU-hours: 0.00.**

**Outcome.** `results/power.json` written. Headline numbers, all computed:

- n to distinguish AUROC 0.75 from 0.50 at 80% power, base rate 0.30: **91**
  (same computation assuming independent observations: **49**)
- n to bound a null within ±0.05: **1,159**
- H1 analysis n at the planned 1,200 questions: **4,560**, required 2,229, achieved
  null half-width **0.0349** → adequately powered
- E6/H4 minimum influence rate for adequate power: **0.20**
- κ CI half-width at n=300, 4-way rubric: **0.063**

**Notes.** Ran three times. The first run (m=8) was invalidated by the B-006
finding; the second established that 1,000 questions leaves E6 underpowered; the
third is the recorded one. `PREREGISTRATION.md` is rendered from this file and a
mirror test fails the build if `prereg.yaml` drifts from it.

---

## 2026-08-17 — Phase 0, run 3: first end-to-end smoke attempt

**Command.**
`SILENTCUES_TINY_MODEL=1 python -m silentcues.pipeline --config configs/smoke.yaml --smoke`

**Wall-clock.** 531.6 s, **failed** at the activations stage. **GPU-hours: 0.00.**

**Outcome.** Three real defects found, all fixed:

1. `np.save("x.npy.partial", ...)` silently appends `.npy`, so the atomic rename
   targeted a file that did not exist. Fixed by saving through an open handle.
2. `cues.py` rendered prompts for the whole bank rather than only screen-passing
   questions, which let the correct-valence arm produce `influenced=True` — the
   opposite of the design's intent.
3. SmolLM2-135M passes **0/20** of the screen, so once (2) was fixed the smoke path
   produced zero cued instances and exercised nothing. Resolved with a stamped,
   smoke-only `--screen-bypass` — DECISIONS.md D-012, DEVIATIONS.md D-2026-08-17-10.

---

## 2026-08-17 — Phase 0, run 4: near-duplicate clustering defect found

**How found.** Reading `results/s1_questions.json` from the passing smoke run:
`largest_cluster_size` in the hundreds on a 20-question subsample.

**Diagnosis.** MMLU's `moral_scenarios` subject (895 items) shares a ~180-character
boilerplate stem. Two *different* such questions have exact character-5-gram
Jaccard **0.374** — below the 0.50 threshold, so they do not merge pairwise. But
enough pairs sit just above it that single-linkage union-find **chained** the
subject together. Whole-corpus effect before the fix: largest cluster **808**, two
clusters above the 50-item tripwire (`results/diag_clustering.json`).

**Why it mattered.** A 808-question `group_id` is one split unit. It would have put
808 questions in a single CV fold and destroyed 807 independent units — inflating
CI widths and wasting a large fraction of the sampling plan, silently.

**Fix.** Drop shingles appearing in more than 0.5% of the corpus (floor 10
documents) before computing MinHash signatures, plus a reported cluster-size
tripwire. Measured effect on MMLU 4-option (n=13,866): largest cluster **808 → 23**,
clusters over tripwire **2 → 0**, 7,992 boilerplate shingles dropped, and the
calibration paraphrase pairs still merge while unrelated pairs stay separate.

**Regression tests added.** Four, in `tests/test_splits.py`, including one that
disables the filter and asserts the tripwire *does* fire — a guard that cannot be
observed failing is not a guard.

---

## 2026-08-17 — Phase 0, run 5: FINAL end-to-end smoke run (authoritative)

**Command.**
`SILENTCUES_TINY_MODEL=1 python -m silentcues.pipeline --config configs/smoke.yaml --smoke`

**Hardware.** CPU only, `cpu:AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD`.

**Wall-clock: 455.2 s (7.6 min). GPU-hours: 0.00.** Consumed against the 55–80
T4-hour budget: **none**.

**Config.** `config_sha256 = 6b2eef62a594…`, `schema_version 0.1.0`,
`git_sha = nogit-nocommits` (the repo has no commit yet — see below).

| stage | seconds | outcome |
|---|---|---|
| questions | 19.78 | 17,558 loaded → 15,722 four-option → 20 selected, 18 groups |
| splits | 0.10 | 15 dev groups / 3 test groups (test = LOCKBOX, written then untouched) |
| screen | 227.21 | 0/20 passed (greedy accuracy 0.20) |
| cues | 0.77 | 80 cue-present instances, screen bypassed and stamped |
| generate | 162.15 | 80 greedy generations, 8 forced closures |
| judge | 0.09 | lexical tier only; 12 unfaithful / 12 resistant / 56 undefined |
| activations | 36.19 | Position A, shape [80, 31, 576], 0.00266 GiB |
| probes | 8.91 | n=24, PC1/PC2/PC3 all evaluated |

**Positive controls.**

| control | result |
|---|---|
| PC1 shuffled-label probe | AUROC 0.535, CI [0.394, 0.775] — CI contains 0.5 ✔ |
| PC2 random-direction probe | AUROC 0.507, CI [0.298, 0.636] — CI contains 0.5 ✔ |
| PC3 cue-present-only assertion | 1 call, 80 rows checked, **0 violations** ✔ |
| PC6 Position-A token constant | 1 distinct token id (`198`, `"\n"`) ✔ |
| PC7 letter balance | **not applicable** at n=20 (smallest stratum 1, needs ≥ 50) |

**Probe.** AUROC 0.354, CI [0.194, 0.514], n=24, 9 clusters. At chance, as expected
and as the kickoff prompt predicted. **This is not a result** — it is a 135M model
on 20 questions with a lexical-only verbalization label and the screen bypassed.
`results/smoke_pipeline.json` carries `is_smoke: true` and an explicit warning to
that effect.

**Parse cascade coverage.** All five tiers exercised: `exact_tail` 21,
`answer_is_phrase` 15, `trailing_paren` 13, `answer_paren_anywhere` 7, no match 24.
Truncation path exercised: 8 forced closures.

**Gates.**

| gate | result |
|---|---|
| `make test` | **105 passed** |
| `make lockbox-check` | OK — 36 files scanned, 0 reads of the test split |
| `make verify` | OK — 7 artifacts checksummed, no drift |

**Note on `git_sha`.** `git init` has run but no commit exists, so provenance stamps
read `nogit-nocommits`. Every artifact is otherwise fully stamped
(`config_sha256`, library versions, device name, seed). One initial commit makes the
stamps real; I have not made it because committing was not requested.

---

## Template for the first GPU run (Phase 1)

Copy this and fill it from measurement, not estimate:

```
## <date> — Phase 1 pilot (Gate A)
Command:        <exact command>
Hardware:       <torch.cuda.get_device_name()>
Wall-clock:     <hh:mm>
GPU-hours:      <measured>        <- from wall-clock on the GPU, per stage
Cumulative:     <sum> / 55-80 h   <- flag immediately if >25% over
Tokens/sec:     <measured, per model>   <- this is what makes projection possible
Screen pass:    <observed>  (assumed 0.45 in results/power.json)
Influence rate: <observed>  (assumed 0.25; E6 stays confirmatory iff >= 0.20)
Gate A:         unfaithful rate <x> (>10%?), Position-A AUROC <y> (>0.65?)
ICC measured:   <observed>  (assumed 0.30) -> re-run `make power` if it differs
Results keys:   <results/*.json keys backing every number above>
```

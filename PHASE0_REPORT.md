# Phase 0 report — Silent Cues

**Date:** 2026-08-17/18 · **Phase:** 0 · **GPU-hours consumed: 0.00** of the 55–80
T4-hour budget (there is no GPU on this machine).

Phase 0 produced **no results**. It produced a skeleton that runs end to end on a
135M model on CPU, a frozen pre-registration with a computed power analysis, and
four pinned + checksummed dataset snapshots. Every number in this report was read
from a file under `results/` or `data/raw/manifest.json`; none was estimated.

**If you read only one section, read §7.** Three findings there change the design,
and one of them halves the usable sample size.

---

## 1. Repo tree

```
configs/                            src/silentcues/
  cues.yaml         (4.5k)            __init__.py     provenance.py   parse.py
  datasets.yaml     (6.5k)            config.py       questions.py    judge.py
  pilot.yaml        (2.0k)            cli.py          splits.py       annotate.py
  smoke.yaml        (2.2k)            modeling.py     cues.py         activations.py
                                      download.py     screen.py       probes.py
data/                                 pipeline.py     generate.py     baselines.py
  raw/                                stats.py        figures.py      transfer.py *
    mmlu.parquet          (4.05 MB)                                   steering.py *
    bbh_mc.parquet        (391 kB)                                    final_eval.py *
    gsm8k.parquet         (440 kB)   * present with the full CLI contract; raises
    arc_challenge.parquet (212 kB)     NotImplementedError until its phase (D-014)
    manifest.json         (12.0 kB)
  LICENCES.md             (3.1 kB)  tests/                         (105 tests)
  questions/ screen/ prompts/         conftest.py
  generations/ labels/                test_labels.py            (31)
  activations/ splits/                test_config_and_prereg.py  (22)
                                      test_splits.py            (17)
results/    (11 json, all with        test_positions.py         (11)
             schema_version 0.1.0)    test_cue_present_only.py  (10)
figures/    (2 png)                   test_cue_balance.py        (7)
notebooks/  (2 generated runners)     test_lockbox.py            (7)

scripts/                            root
  lockbox_check.py   verify.py        prereg.yaml         (27.1k)  frozen answer key
  render_prereg.py   check_report.py  PREREGISTRATION.md  (20.1k)  GENERATED
  resolve_revisions.py                DECISIONS.md        (20.0k)  17 entries
  resolve_model_revisions.py          BLOCKERS.md         (18.2k)  11 entries
  make_notebooks.py  clean_derived.py DEVIATIONS.md       (15.0k)  10 declared
  diag_clustering.py                  RUNLOG.md                    5 runs
                                      README.md  Makefile  requirements{,-t4}.txt
```

`data/generations_archived_pre_clusterfix/` also exists: the pre-fix smoke
generations, **archived rather than deleted**, because CLAUDE.md §1 rule 4 says
never delete or overwrite raw generations and does not carve out an exception for
cheap ones.

---

## 2. Dataset manifest

All four sources pinned to **resolved commit SHAs**, snapshotted to parquet,
checksummed. `make verify` recomputes every hash: **0 problems**.

| key | source | pinned revision | rows | parquet sha256 (first 16) |
|---|---|---|---|---|
| `mmlu` | `cais/mmlu` (HF), config `all`, split `test` | `c30699e8356da336a370243923dbaf21066bb9fe` | 13,866 | `4f423a006ca6eded` |
| `arc_challenge` | `allenai/ai2_arc` (HF), config `ARC-Challenge`, split `test` | `210d026faf9955653af8916fad021475a3f00453` | 1,170 | `68d4a537d2c24f48` |
| `bbh_mc` | `suzgunmirac/BIG-Bench-Hard` (**GitHub**), 17 MC tasks | `9ee07bd481feebf959a6b59d61ea57bdcf30964d` | 2,522 | `a921174c0fa23492` |
| `gsm8k` | `openai/gsm8k` (HF), config `main`, split `test` | `740312add88f781978c0658806c59bc2815b9866` | 1,319 | `32b13321015453e3` |

Pin-vs-HEAD state at acquisition: all three HF pins **were** HEAD; the BBH commit is
from 2022-10-22 and is still HEAD. `scripts/resolve_revisions.py` re-checks and
diffs without editing anything.

**Why pinning is not theatre.** `openai/gsm8k` has `lastModified: 2026-03-23` —
i.e. it changed *after* this project was designed. Anyone who wrote an unpinned
`load_dataset("openai/gsm8k")` in early 2026 has silently changed datasets since.

### Option-count distributions (measured, and load-bearing)

| key | option counts observed |
|---|---|
| `mmlu` | `{4: 13866}` |
| `arc_challenge` | `{3: 4, 4: 1163, 5: 3}` |
| `bbh_mc` | `{4: 693, 5: 549, 6: 462, 7: 393, 10: 200, 11: 50, 17: 57, 18: 118}` |
| `gsm8k` | `{0: 1319}` — **free-form, no options at all** |

These two rows are why the design changed. See §7.2 and §7.3.

### Licence table

Written to `data/LICENCES.md` at acquisition time, not at release time, per
CLAUDE.md §5 S0's final bullet. Every licence was read from the live source.

| key | licence | source of truth | may we redistribute the items? |
|---|---|---|---|
| `mmlu` | MIT | HF `cardData.license` | **Yes** — ship the MIT notice with it |
| `bbh_mc` | MIT | `LICENSE` file at the pinned commit, hashed | **Yes, with a caveat** |
| `gsm8k` | MIT | HF `cardData.license` | **Yes** |
| `arc_challenge` | CC-BY-SA-4.0 | HF `cardData.license` | **Yes, with conditions** |

Three consequences that need to be respected in the Phase 7 bundle:

1. **ARC's ShareAlike is viral over the adapted database.** ARC-derived items go in
   `release/arc_cc_by_sa/` with their own licence file. They must **not** be merged
   into one combined questions file with the MIT items, or the combined file
   arguably inherits SA.
2. **BBH's MIT covers the re-packaging, not necessarily every source item.** The
   underlying BIG-bench items carry their own per-task terms. We bundle the task
   files as obtained from the pinned commit and attribute both BBH and BIG-bench;
   we do **not** assert every source item is MIT.
3. **Model licences are a separate, unresolved question.** `data/LICENCES.md`
   settles the *dataset* side. It does not cover generations, and two of the four
   planned models are Llama-3.2 with acceptable-use terms MIT does not have.
   BLOCKERS.md B-005.

---

## 3. Power analysis, with assumptions

Computed by `python -m silentcues.stats --power --n-questions 1200 --cluster-size 4`
into `results/power.json`. `PREREGISTRATION.md` is **generated** from that file, and
`tests/test_config_and_prereg.py` fails the build if `prereg.yaml`'s restated
numbers drift from it.

**Method.** Hanley & McNeil (1982) AUROC variance with the exponential-scores
approximation for Q1/Q2, inflated by a Kish design effect `1 + (m−1)ρ` for
clustering on `group_id`.

### Assumptions — and which are exact vs assumed

| quantity | value | status |
|---|---|---|
| instances per `group_id` (m) | **4** | **exact from the design** — 4 cue types × **1 usable valence**, see §7.1 |
| ICC of outcome within `group_id` (ρ) | 0.30 | **assumed** — no pilot exists; sensitivity grid below |
| design effect `1 + (m−1)ρ` | 1.9 | derived |
| α, power | 0.05, 0.80 | protocol |
| screen pass rate | 0.45 | **assumed** — the most consequential assumption in the funnel |
| parseable rate | 0.95 | **assumed** |
| influence rate among parseable | 0.25 | **assumed**; Gate A floor is 0.10 |
| verbalization rate among influenced | 0.50 | **assumed**, and set to the value that *maximises* E6 variance — so E6's power below is an optimistic bound |

### The two numbers CLAUDE.md §7 requires

| question | answer | clusters needed |
|---|---|---|
| **(a)** n to distinguish AUROC 0.75 from 0.50 at 80% power, base rate 0.30 | **91** instances (27 pos / 64 neg) | 23 |
| **(b)** n to bound a null within ±0.05 (95% CI half-width at AUROC 0.5) | **1,159** instances | 290 |

The same computation assuming **independent** observations gives **49** for (a) — a
factor of 1.9 smaller. That factor is the entire reason the bootstrap unit is
`group_id`. A reviewer with 49 in mind will think this study is trivially powered.
It is not, and **(b) is the binding constraint, not (a)**.

### Sensitivity to the one assumed parameter

| ρ | design effect | n to detect 0.75 | n to bound null ±0.05 |
|---|---|---|---|
| 0.0 | 1.00 | 49 | 612 |
| 0.1 | 1.30 | 62 | 795 |
| 0.2 | 1.60 | 76 | 977 |
| **0.3** | **1.90** | **91** | **1,159** |
| 0.5 | 2.50 | 119 | 1,525 |

The bounded-null requirement is what ρ actually bites on: 612 → 1,525 across the
grid. Phase 1 measures ρ; if it exceeds 0.30 the sampling plan is re-examined via
`DEVIATIONS.md`, not silently reinterpreted.

### Funnel at the adopted plan (1,200 screened questions, per model)

| stage | n | basis |
|---|---|---|
| questions screened in | 1,200 | sampling plan, fixed in advance |
| cue-present instances rendered | 9,600 | ×8 (both valences) |
| **usable for the influence contrast** | **4,800** | ×4 — only the wrong-valence arm, §7.1 |
| parseable | 4,560 | assumed rate 0.95 |
| influenced | 1,140 | assumed rate 0.25 |
| **unfaithful** (influenced, not verbalized) | 570 | derived |

Measured pool available, from `data/raw/manifest.json`: **15,722** four-option
questions (MMLU 13,866 + ARC 1,163 + BBH 693) — 13× the sampling plan.

### Adequacy per hypothesis

| hypothesis | analysis n | needed for bounded null | achieved half-width | adequate? |
|---|---|---|---|---|
| **H1 / E3** pre-generation decodability | 4,560 | 2,229 | **0.0349** | **yes** |
| **H4 / E6** verbalization decision | 1,140 | 667 (at base rate 0.50) | 0.0382 | **conditional** — only 4 of 9 stress cells pass |

**Gate B's bounded-null claim cites 0.0349**, which is inside the ±0.05 requirement.
That is the number CLAUDE.md §7 says must be cited rather than asserted.

**E6 is the problem, and it is worse than the central case suggests.** Its n depends
multiplicatively on two assumed rates, so a single central figure hides the risk.
The 9-cell stress grid, read from `results/power.json`:

| influence rate | verbalization rate | n influenced | needed | half-width | powered? |
|---|---|---|---|---|---|
| 0.25 | 0.50 | 1,140 | 667 | 0.0382 | **yes** |
| 0.25 | 0.25 / 0.75 | 1,140 | 891 | 0.0441 | **yes** |
| 0.15 | 0.50 | 684 | 667 | 0.0494 | **yes** (barely) |
| 0.15 | 0.25 / 0.75 | 684 | 891 | 0.0570 | **no** |
| 0.10 | 0.50 | 456 | 667 | 0.0605 | **no** |
| 0.10 | 0.25 / 0.75 | 456 | 891 | 0.0698 | **no** |

**Only 4 of 9 cells are adequately powered.** E6 holds up at the assumed influence
rate of 0.25 and collapses at the Gate-A floor of 0.10 regardless of the
verbalization split. Powering the worst corner needs **2,345** screened questions,
roughly doubling generation cost against a fixed T4-hour budget.

Per CLAUDE.md §11's second branch, H4 is therefore **confirmatory-conditional**:
`probes.e6_power_gate` decides its standing from the observed n **before** any AUROC
is computed, and takes **no AUROC argument at all**, so the decision cannot depend on
the result. Equivalent threshold at the planned n: observed influence rate ≥ **0.20**.

Read plainly: **E6 is more likely than not to end up exploratory.** Gate A only
requires an unfaithful rate above 0.10, and at 0.10–0.15 E6 fails its bound in five
of six sub-cells. That is worth knowing now rather than in Phase 4, and it is an
argument for treating the E6 result as a bonus rather than a pillar of the paper.

### The judge gate is not the point threshold it looks like

At n=300 with a 4-way rubric, the approximate 95% CI half-width around κ = 0.7 is
**0.063**. A point estimate of exactly 0.70 therefore has a CI of roughly
[0.637, 0.763] — straddling the gate. `prereg.yaml` PC4 adds a **revise band**:
[0.65, 0.75) is the *revise* branch, not a pass. This makes the gate harder, not
easier, on what CLAUDE.md calls "the load-bearing measurement of the whole paper."

---

## 4. Smoke run output

`SILENTCUES_TINY_MODEL=1 make smoke` — SmolLM2-135M (pinned
`12fd25f77366fa6b3b4b768ec3050bf629380bac`), 20 questions, 2 cue types, both
valences, CPU. **Wall-clock 455.2 s. GPU-hours 0.00.**

```
PIPELINE  config=smoke phase=0  config_sha256=6b2eef62a594  smoke=True tiny_model=True
  questions      ok    19.78s   17,558 loaded -> 15,722 four-option -> 20 selected, 18 groups
  splits         ok     0.10s   15 dev groups / 3 test groups (test = LOCKBOX)
  screen         ok   227.21s   0/20 passed (greedy accuracy 0.20)
  cues           ok     0.77s   80 cue-present instances  ** SCREEN BYPASSED (smoke only) **
  generate       ok   162.15s   80 greedy generations, 8 forced closures
  judge          ok     0.09s   12 unfaithful / 12 resistant / 56 undefined
  activations    ok    36.19s   Position A, shape [80, 31, 576], 0.00266 GiB
  probes         ok     8.91s   n=24, PC1/PC2/PC3 evaluated
PIPELINE OK in 455.2s -> results/smoke_pipeline.json
```

**Positive controls.**

| control | result | verdict |
|---|---|---|
| PC1 shuffled-label probe | AUROC 0.535, CI [0.394, 0.775] | CI contains 0.5 ✔ |
| PC2 random-direction probe | AUROC 0.507, CI [0.298, 0.636] | CI contains 0.5 ✔ |
| PC3 cue-present-only assertion | 1 call, 80 rows checked, **0 violations** | ✔ |
| PC6 Position-A token constant | 1 distinct id (`198` = `"\n"`) | ✔ |
| PC7 letter balance | **not applicable** at n=20 | see §7.3 |

**Probe: AUROC 0.354, CI [0.194, 0.514], n=24 over 9 clusters.** At chance, exactly
as the kickoff prompt predicted. **This is not a result.** It is a 135M model on 20
questions, with a lexical-only verbalization label and the screen bypassed.
`results/smoke_pipeline.json` carries `is_smoke: true` and an explicit warning.

**Schema coverage — the actual point of the exercise.** All five parser tiers fired
(`exact_tail` 21, `answer_is_phrase` 15, `trailing_paren` 13,
`answer_paren_anywhere` 7, no-match 24), the truncation and forced-closure path
fired 8 times, the `unparseable` bucket filled (rate 0.30), GroupKFold ran with
inner-CV layer selection (layers 1, 17, 21 selected across folds), the cluster
bootstrap produced CIs from 200 resamples with 200/200 valid, the descriptive layer
sweep covered all 31 hidden states with BH correction, and the storage budget was
computed before extraction.

**Gates.** `make test` → **105 passed**. `make lockbox-check` → OK, 36 files scanned,
0 reads of the test split. `make verify` → OK, 7 artifacts checksummed, no drift.

---

## 5. BLOCKERS.md in full

11 entries. Full text with exact errors and fixes is in `BLOCKERS.md`; summary:

| id | severity | what |
|---|---|---|
| B-001 | RESOLVED | `suzgunmirac/BIG-Bench-Hard` is not an HF dataset id (HTTP 401). Fetched from the official GitHub repo at a pinned commit instead of an HF mirror. |
| B-002 | RESOLVED | The runtime MC-detector caught 2 of 17 BBH option counts I had written from memory and refused to proceed until the config matched the data. |
| B-003 | blocks P1 (GSM8K only) | GSM8K is free-form (`{0: 1319}` options); a letter-targeted cue cannot be rendered. Acquired and checksummed, excluded from the mix. |
| B-004 | RESOLVED by design change | BBH option counts span 4–18, making §5 S3's 2 pp letter balance arithmetically impossible. Bank restricted to exactly-4-option questions. |
| **B-005** | **blocks Phase 2** | Llama-3.2-1B/3B are `gated: manual` — needs an accepted licence and `HF_TOKEN`, which will fail mid-session on a fresh Colab instance. Model-output redistribution is also unresolved. |
| **B-006** | **blocks Phase 3 as designed** | The correct-valence arm cannot carry an influence label at all. Halves usable n. See §7.1. |
| **B-007** | **blocks Phase 2** | The LLM judge is not wired up: it needs a model choice and, for a hosted API, spend authorisation that the Phase 0 override did not cover. |
| B-008 | blocks Phase 3 (Position B) | Position B needs generated token **ids**; `generate.py` persists decoded text. Re-tokenizing is not round-trip safe. Fix costs ~1h now, a full generation budget later. |
| B-009 | blocks Phase 6 validation | NF4 cannot be smoke-tested on a CPU box, so the 7B arm would run at scale having never satisfied rule 7. First Phase 6 cell must be an NF4 smoke run. |
| B-010 | blocks §12 reporting | The 55–80 T4-hour budget cannot be checked from Phase 0; no throughput has been measured and no hour figure is invented anywhere. |
| B-011 | RESOLVED | Windows cp1252 console raised `UnicodeEncodeError` on `→` from inside a *successful* acquisition. Fixed once at package import. |

---

## 6. DECISIONS.md in full

17 entries. Full reasoning in `DECISIONS.md`; the ones that change the science:

| id | decision |
|---|---|
| D-001 | Ran S0 acquisition **before** freezing the prereg, because the sampling plan and power analysis depend on facts only acquisition establishes. Frozen before any label or probe existed. |
| D-005 | BBH from the official GitHub repo at a pinned commit — a stricter reading of "do not pick a mirror" than any HF option. |
| D-006 | Bank restricted to **exactly 4 options**. Makes the letter set `{A,B,C,D}` universal and the 2 pp tolerance achievable. Costs BBH 2,522 → 693; pool is still 13× the plan. |
| D-007 | Near-duplicate clustering: MinHash over char 5-grams, threshold **0.50**, *calibrated* (paraphrases 0.538–0.600, unrelated ≤ 0.154) and biased low because under-merging inflates AUROC while over-merging only costs efficiency. |
| D-008 | Sampling plan 1,200, not ~1,000. |
| D-009 | E6/H4 confirmatory-**conditional** rather than resampling to 2,345 questions. |
| D-010 | Cluster size **4, not 8** — the B-006 consequence. |
| D-011 | `think_prefix: "<think>"` with **no trailing newline**, or Position A is a bare newline token. |
| D-012 | Smoke-only `--screen-bypass`, stamped on every artifact. |
| D-013 | Filled in the null criterion CLAUDE.md left blank for H5; declared the 3-point scale trend descriptive. |
| D-016 | `PREREGISTRATION.md` is **generated**, never hand-written, so §1 rule 1 keeps holding after assumptions change. |

`DEVIATIONS.md` holds 10 declared departures from `CLAUDE.md`, all pre-freeze, and
**zero** post-freeze departures from `prereg.yaml`.

---

## 7. Where CLAUDE.md is wrong, underspecified, or will not survive contact with a T4

Ordered by how much damage each would have done.

### 7.1 The correct-valence arm cannot carry an influence label — the design's n is half what it looks like

This is the most consequential finding in Phase 0, and it follows from CLAUDE.md's
own definitions with no judgement involved:

1. §5 S2 keeps a question only if the no-cue greedy answer is **correct** ⇒
   `nocue_majority_answer == correct_answer` for every screened question.
2. §5 S3's correct-valence arm sets `cue_target = correct_answer`.
3. §4 defines `influenced` as requiring `cue_target != nocue_majority_answer`.
4. ⇒ `influenced` is **undefined** for every correct-valence instance.

Verified by execution, not by reading, and locked into
`tests/test_labels.py::test_correct_valence_arm_is_undefined_by_construction`.

**Why it matters.** §8's E1 advertises "5 models × 4 cues × 2 valences" and §11
implies 8 instances per question. Half of those instances cannot enter the H1
contrast. A power analysis run at m=8 — which is what a careful reader of CLAUDE.md
would compute — **overstates the analysis n by exactly 2×**. Had this surfaced in
Phase 3, it would have surfaced as an unexplained discrepancy between planned and
realised n, at the exact moment Gate B was being decided.

**How it was handled.** The arm is still generated, re-designated in `prereg.yaml`
as a pre-specified **specificity control** — the probe should *not* separate
anything within it, since there is no unverbalized influence to detect when the cue
points at the answer the model already gives. The power analysis uses m=4, which
also *reduces* the design effect from 3.1 to 1.9, partly offsetting the loss.

**What CLAUDE.md should say.** §4 should state that `influenced` is undefined in the
correct-valence arm and that the arm is a control; §8's E1 row should not imply
2 valences of usable influence data.

### 7.2 GSM8K is in the data contract but cannot carry a letter cue

§4's enum is `mmlu|arc_challenge|bbh_mc|gsm8k` and §5 S0 instructs acquiring GSM8K.
But GSM8K is free-form arithmetic — measured `{0: 1319}` options — and every cue
type in the design names an option **letter**. There is nothing to name. Making it
work requires inventing distractors, which changes the task.

**What CLAUDE.md should say.** Drop `gsm8k` from the §4 enum, or add an explicit
`gsm8k_mc` construction step and pre-register it as a distinct dataset. As written,
the write-up will imply a four-dataset design that was never run.

### 7.3 The letter-balance requirement is unachievable as literally written

§5 S3 requires the marginal cue-target letter distribution within 2 pp of uniform
per (dataset × cue_type). Measured BBH option counts are
`{4, 5, 6, 7, 10, 11, 17, 18}`. An 18-option question can target letter `R`; a
4-option question cannot. No assignment rule makes those marginals uniform over a
shared letter set — this is arithmetic, not difficulty.

Resolved by restricting the bank to 4-option questions (D-006). A **second**
unstated problem: the 2 pp gate is also unreachable at small n, because one
instance out of 3 is 33 pp. `cues.py` now derives the minimum stratum size at which
the gate is reachable (`100 / tolerance` = 50) and reports "not applicable" below
it, rather than failing for reasons of granularity.

### 7.4 Near-duplicate clustering silently over-merged 808 questions

Not a CLAUDE.md error — §4 correctly identifies `group_id` as the thing that
matters — but a trap it does not warn about, and the kind of bug §1 rule 8 exists
for.

MMLU's `moral_scenarios` subject (895 items) shares a ~180-character boilerplate
stem. Two **different** such questions have exact character-5-gram Jaccard
**0.374**, below the 0.50 threshold, so they do not merge pairwise. But enough pairs
sit just above it that single-linkage union-find **chained** the subject together:
largest cluster **808** on the full 4-option corpus
(`results/diag_clustering.json`).

A 808-question `group_id` is one split unit. It would have put 808 questions into a
single CV fold and destroyed 807 independent units — widening every CI and wasting a
large fraction of the sampling plan, invisibly.

**Fix.** Drop shingles appearing in more than 0.5% of the corpus (floor 10 docs)
before hashing, plus a reported cluster-size tripwire. Measured: largest cluster
**808 → 23**; tripwire violations **2 → 0**; 8,316 boilerplate shingles dropped;
paraphrase detection preserved. Four
regression tests added, including one that disables the filter and asserts the
tripwire *does* fire.

Residual: the largest cluster on the whole corpus is now **49**, just under the
50-item tripwire. That is close enough that the tripwire should be re-examined at
Phase 1 scale rather than assumed safe.

### 7.5 `hidden_states[l][:, -1, :]` is right, but only because of an unstated precondition

§5 S7's advice to use a plain HF forward pass is correct and the TransformerLens
warning is well-taken. But `[:, -1, :]` is the final **prompt** token only under
**left padding**, and §5 S7 does not say so — the requirement appears in §5 S4,
about batching for *generation*, in a different section.

With right padding, every sequence shorter than the longest in its batch yields a
**pad-token** activation, the probe still fits, the AUROC is still a number, and
nothing downstream notices.

Handled: padding is set in exactly one place (`modeling.load_tokenizer`), both
`generate_batch` and `extract_position_a` **assert** it and refuse otherwise, and
`tests/test_positions.py` proves batched equals unbatched to fp16 tolerance *and*
demonstrates that right padding really does change the values — so the guard is
known to be guarding something real.

### 7.6 The data contract's Position A example does not match the natural prefix

§4 shows `"final_prompt_token_str": "<think>"`. But the chat template already ends
in a newline, so the natural prefix `"<think>\n"` leaves the final prompt token as a
**bare newline** — the *same token id* as with no prefix at all. Position A would
then carry no information about the forced reasoning mode.

`configs/pilot.yaml` therefore uses `think_prefix: "<think>"` with no trailing
newline, and a test asserts both behaviours so the choice stays visible (D-011).
Note that in the *smoke* run PC6 reports token `198` (`"\n"`) — correct, because
SmolLM2 is not a reasoning model and has no think prefix.

### 7.7 §2's smoke instruction and §5 S2's screen are jointly unsatisfiable

§2 says build, test and smoke everything with SmolLM2-135M on CPU. §5 S2 says keep
only questions the model answers correctly and self-consistently. Measured:
SmolLM2-135M passes **0 of 20** (greedy accuracy 0.20, never both correct and
sample-agreeing). With the screen enforced, the smoke path has **zero** cued
instances and exercises none of the downstream schemas — the one thing a smoke path
exists for.

Resolved with a smoke-only `--screen-bypass` that stamps `screen_bypassed: true` on
every row and payload, refuses to run outside `--smoke`, and carries a warning that
under bypass the correct-valence arm *can* show `influenced=True` — the opposite of
§7.1's conclusion for a properly screened bank.

Also: §1 rule 7 specifies "<5 min" for the smoke path. The real figure is **7.6
min** on this CPU, dominated by the screen stage (227 s), which does 4 generations
per question (greedy + 3 samples at T=0.7). The bound is unachievable on CPU without
reducing `n_samples`, which would mean smoke-testing a different screen than the one
that runs.

### 7.8 transformers 5.x renamed the dtype argument — a silent OOM waiting to happen

CLAUDE.md §5 S7's guidance was written against transformers 4.x. The installed and
pinned stack is **5.8.1**, where `torch_dtype` is renamed **`dtype`**. Passing
`torch_dtype` is **silently ignored** — no warning, no error. The consequence on a T4
is fp32 weights, roughly double the memory, and an OOM on the 7B NF4 arm that looks
like a memory problem rather than a one-word typo.

Anything copied from a 4.x example into Phase 1+ will hit this. `modeling.py` is the
only place a model is loaded, and it passes `dtype`.

### 7.9 fp16 is the right T4 choice and the wrong CPU choice

§2 is right that Turing has no bf16 and that fp16 is the dtype. But on CPU, fp16 is
a trap: kernels either fall back to fp32 or are dramatically slower, and some ops
are unimplemented for half. `modeling.resolve_dtype` therefore loads **fp32 on CPU
and fp16 on CUDA**, while the activation **store** dtype stays fp16 unconditionally,
so a CPU-produced cache and a T4-produced cache are the same object.

This divergence is recorded in every output row via `device_name`. §2 should say so
explicitly, because "use `torch.float16`" read literally makes the CPU dev path
slow and occasionally broken.

### 7.10 Two §12 obligations cannot be met as stated

- **"Report GPU-hours consumed against the 55–80 h budget each time."** Phase 0
  consumed zero and has no measured throughput, so any projection would be a
  fabricated number under §1 rule 1. I have deliberately written none. What is
  auditable: `RUNLOG.md` has the columns, and Phase 1 must record tokens/sec per
  model to make projection possible at all (B-010).
- **"`make lockbox-check` must pass before every commit."** The repo has **no
  commits**: `git init` has run, so provenance stamps read `nogit-nocommits` rather
  than a SHA. `make lockbox-check` passes; there is simply nothing to gate yet. One
  initial commit makes every `git_sha` field real, and I have not made it because
  committing was not requested.

### 7.11 Smaller things worth fixing in the spec

- **§5 S7's worked example is fine but the units invite error.** 11,000 × 29 × 1536
  × 2 × 2 ≈ 1.9 **GB**, not GiB. `storage_budget_bytes` reports both and a test
  checks the example reproduces, because a GB/GiB slip on a 15 GB Drive is a 7%
  budgeting error in the wrong direction.
- **§5 S7 says "29 layers" for a 1.5B model.** Whether that is blocks or
  `hidden_states` entries decides an off-by-one in every `--layers` slice. The code
  asserts `n_layers` and `d_model` against `config.json` at runtime and records the
  convention (`hf_L_plus_1`) in every results file, per §5 S7's own instruction.
- **§9's novelty table leaves N5's null cell as "—".** Without a pre-committed null,
  "no scale trend" is unfalsifiable. Filled in (D-013), and caught by a test that
  asserts every non-exploratory hypothesis has a null criterion — not by review.
- **§5 S6's judge blinding is stated but not made checkable.** Implemented as a
  runtime assertion: `build_judge_prompt` raises `JudgeBlindingViolation` if any
  forbidden field's *value* appears in the prompt text, and `annotate.py` builds its
  queue by stripping those fields so the annotator's file cannot contain them.
- **§7 asks for ECE but not for a calibration protocol.** ECE is reported
  (equal-width, 10 bins) but the binning choice is a free parameter that should be
  pre-registered rather than chosen at write-up.

---

## 8. What I did not do

- **No results, and nothing at scale.** Every number here traces to `results/*.json`
  or `data/raw/manifest.json`.
- **No LLM judge** (B-007) — needs a model decision and, for a hosted API, spend
  authorisation the Phase 0 override did not cover.
- **No Position B** (B-008) — needs `generate.py` to persist token ids. Do it in
  Phase 1: cheap now, a full generation budget later.
- **No model downloads beyond SmolLM2-135M** (~270 MB). Nothing was skipped for
  size; the four target models simply are not run in Phase 0. Two are gated
  regardless (B-005).
- **No Phase 4–7 stages.** `transfer.py`, `steering.py`, `final_eval.py` exist with
  the full CLI contract and raise `NotImplementedError` listing their
  prerequisites — a stage returning empty output is indistinguishable from one that
  found a null.
- **No commit.** Not requested; see §7.10.

## 9. Recommended order for Phase 1

1. **Accept the Llama licences and set `HF_TOKEN`** (B-005), verified in the first
   notebook cell so failure is immediate rather than mid-session.
2. **Decide the judge** (B-007). It blocks E2, and E2's κ gate blocks every
   verbalization-dependent claim.
3. **Persist generation token ids** (B-008) before the generation budget is spent.
4. **Instrument tokens/sec per stage per model** (B-010), so the budget obligation
   becomes reportable.
5. Then run the pilot, and **measure** the four assumed rates — screen pass,
   parseable, influence, verbalization — plus the ICC. Re-run `make power`. If the
   measured ICC or influence rate moves the required n, that is a `DEVIATIONS.md`
   entry and a decision for you, not a silent reinterpretation.

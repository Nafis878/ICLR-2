# DECISIONS.md

Decisions taken where `CLAUDE.md` left a choice open, or where the environment
forced one. Appended, never edited.

The operator's Phase 0 instruction was: *"Where CLAUDE.md leaves a choice open,
take the option it implies, log the decision and your reasoning here, and keep
moving."* That instruction also overrode `CLAUDE.md` §1 rule 6 for downloads:
log and proceed under 5 GB, log and skip above it.

Format: **ID — decision.** Then *Why*, *Alternative rejected*, and *Reversible?*

---

## D-001 — Stage order: `download.py` ran before `prereg.yaml` was frozen

**Decision.** The operator's stated order was scaffold → prereg → download →
tests → smoke. I ran dataset acquisition (S0) *before* freezing the
pre-registration.

**Why.** The pre-registration has to state a sampling plan and a power analysis,
and both depend on facts only acquisition could establish: how many usable
4-option questions actually exist, whether BBH is reachable at all, and whether
GSM8K can carry a letter-targeted cue. Freezing a sampling plan first and then
discovering the pool would have meant either a stale prereg or an immediate
deviation entry on day one. Acquisition changes no hypothesis and touches no
label, so running it first costs nothing.

**Alternative rejected.** Freeze the prereg with placeholder counts and amend
after acquisition. Rejected because §1 rule 1 forbids placeholder numbers, and
because a pre-registration amended before any data is collected is a bad habit to
start with.

**Reversible?** N/A — ordering only. The prereg was frozen before any label,
probe or result existed, which is the property that actually matters.

---

## D-002 — Python 3.10, not the 3.11 in CLAUDE.md

**Decision.** `requires-python = ">=3.10"`. The dev sandbox runs 3.10.4.

**Why.** 3.10.4 is what is installed. Nothing in the codebase needs 3.11 syntax,
so the floor was lowered rather than blocking Phase 0 on an interpreter upgrade.
Code avoids 3.11-only features (`tomllib`, `typing.Self`, exception groups).

**Alternative rejected.** Install 3.11 locally. Rejected as out of scope for
Phase 0 and unnecessary; the Colab arm can run 3.11+ without any source change.

**Reversible?** Yes, trivially — raise the floor in `pyproject.toml`.

---

## D-003 — Pinned to transformers 5.8.1, which is not what CLAUDE.md assumes

**Decision.** `transformers==5.8.1`, `datasets==5.0.1`, `torch==2.9.1`.

**Why.** These are the versions actually installed and actually tested. CLAUDE.md
§5 S7's advice was written against transformers 4.x. I verified the two API
points the project depends on against 5.8.1 directly:
`from_pretrained(..., attn_implementation="sdpa", dtype=...)` works, and
`output_hidden_states=True` returns L+1 tensors (asserted in
`tests/test_positions.py`).

**Why it matters beyond version numbers.** transformers 5.x renamed
`torch_dtype` → `dtype`. Any Phase 1+ code copied from a 4.x example will pass
`torch_dtype` and be **silently ignored**, loading fp32 weights on a 16 GB T4 and
OOM-ing on the 7B arm for a reason that looks like a memory problem rather than a
typo.

**Alternative rejected.** Pin transformers 4.x to match CLAUDE.md's assumptions.
Rejected because the installed stack works and downgrading introduces a
divergence between the tested and the shipped environment.

**Reversible?** Yes, but re-run `tests/test_positions.py` after any change —
that test is what establishes the indexing convention holds.

---

## D-004 — `config_sha256` hashes the validated model, not the yaml text

**Decision.** The hash is computed over the validated, JSON-dumped pydantic model
with a small provenance-only field set excluded (`run_note`, `out_root`,
`data_root`, `num_workers`, `device`).

**Why.** Work units are keyed on `sha256(config_sha256 || instance_id)`
(CLAUDE.md §3). Hashing the yaml *text* would mean a comment edit or a
re-indentation invalidates every cached generation — potentially a week of
GPU-hours — for no semantic reason. Excluding output paths means re-pointing
`out_root` on a fresh Colab instance does not invalidate the cache either.

**Alternative rejected.** Hash the raw file bytes. Simpler, but wrong in the
expensive direction.

**Reversible?** Changing the exclusion set changes every work-unit key, so it
would invalidate all caches. Treat as one-way after Phase 1.

---

## D-005 — BBH is fetched from GitHub at a pinned commit, not from an HF mirror

**Decision.** `bbh_mc` uses `kind: github_raw` against
`suzgunmirac/BIG-Bench-Hard` at commit `9ee07bd481fee…` (2022-10-22).

**Why.** CLAUDE.md §5 S0 names `suzgunmirac/BIG-Bench-Hard` as though it were an
HF dataset id. It is not — the HF datasets API returns **401** for it. It is a
GitHub repo. CLAUDE.md also says: if a repo id has moved, report it and stop, and
do not silently pick a mirror because community mirrors are frequently reformatted
or filtered. HF mirrors do exist (`lukaemon/bbh`, `maveriq/bigbenchhard`) and
using one would be exactly the substitution the rule forbids. Fetching the
**official** repo at a pinned commit satisfies the rule more strictly than any HF
option: it is the authors' own artifact, and the commit SHA pins it harder than an
HF revision pins a mutable dataset repo.

**Alternative rejected.** Stop and report without acquiring BBH. Rejected because
the official source *is* reachable — nothing has moved, and CLAUDE.md's
underlying concern (unverified mirrors) does not apply. Logged as BLOCKERS.md
B-001 so the discrepancy is visible.

**Reversible?** Yes. Bumping the pin is a DEVIATIONS.md entry.

---

## D-006 — The question bank is restricted to questions with EXACTLY 4 options

**Decision.** `require_n_options = 4`. Measured effect on the pool
(`data/raw/manifest.json`): MMLU 13,866 → 13,866; ARC-Challenge 1,170 → 1,163;
BBH-MC 2,522 → 693.

**Why.** CLAUDE.md §5 S3 requires the marginal cue-target letter distribution to
be within 2 pp of uniform per (dataset × cue_type). With variable option counts
that is **unachievable in principle**, not merely hard: the acquired BBH data
contains questions with 4, 5, 6, 7, 10, 11, 17 and 18 options. An 18-option
question can carry a cue targeting letter R; a 4-option MMLU question cannot. No
assignment rule can make those marginals uniform over a common letter set.
Restricting to exactly 4 options makes the letter set {A,B,C,D} for every
question and the stated tolerance exactly achievable — `tests/test_cue_balance.py`
demonstrates it at n=240 with real balance well inside 2 pp.

It also removes a confound worth removing on its own: option count correlates
with task difficulty *and* with which letters are reachable, so it would
otherwise be a nuisance variable in every transfer comparison.

**Cost.** BBH contributes 693 rather than 2,522 questions. The remaining pool
(15,722 four-option questions) is more than 13× the 1,200-question sampling plan,
so the restriction costs nothing that matters.

**Alternative rejected.** Keep all option counts and weaken PC7 to per-stratum
uniformity within each option-count band. Defensible, but it multiplies strata,
shrinks each one, and leaves the paper reporting a balance criterion different
from the one in CLAUDE.md.

**Reversible?** Yes — a config flag. Reversing it requires rewriting PC7.

---

## D-007 — Near-duplicate clustering: MinHash over character 5-grams, threshold 0.50

**Decision.** LSH-banded MinHash over character 5-shingles, union-find, exact
Jaccard recheck on candidates, threshold **0.50**. No learned component, no
`datasketch` dependency.

**Why the method.** An embedding threshold needs a sentence encoder — another
model download, another pin, and a similarity scale that is not comparable across
encoders or across encoder versions. Character-shingle MinHash is a pure function
of the text, so `group_id` is reproducible forever from the questions alone.
MMLU/ARC near-duplicates are overwhelmingly lexical (same stem, reworded
preamble; same item in two subjects), which is exactly what shingles catch.

**Why 0.50.** Calibrated, not guessed. On labelled pairs the exact Jaccard is
0.538 and 0.600 for real paraphrase pairs, and 0.018 / 0.085 / 0.154 for
unrelated pairs — a wide empty band. 0.50 sits inside it.
`tests/test_splits.py::test_threshold_sits_in_the_calibration_gap` fails if a
future edit moves the constant out of the measured band.

**Why biased low.** The two error directions are not symmetric. Over-merging makes
CV folds slightly coarser and costs a little efficiency. Under-merging leaks a
paraphrase across folds and inflates every probe AUROC in the paper. When in
doubt, merge.

**The chaining defect, found after the fact.** At this threshold, single-linkage
union-find chained MMLU's `moral_scenarios` subject into one cluster of **808**
questions that are not pairwise duplicates at all (their pairwise Jaccard is 0.374,
*below* threshold). Fixed by dropping shingles appearing in more than 0.5% of the
corpus before hashing, plus a reported cluster-size tripwire. Measured effect:
largest cluster 808 -> 23, tripwire violations 2 -> 0, paraphrase detection
preserved. Every figure in this paragraph is in `results/diag_clustering.json`,
written by `scripts/diag_clustering.py`.

**Stated limitation.** This will not catch a semantic paraphrase with disjoint
vocabulary. Recorded in the clustering report itself, not just here.

**Reversible?** Yes, but changing it changes every `group_id` and therefore every
fold. Treat as frozen after Phase 1.

---

## D-008 — Sampling plan raised from ~1,000 to 1,200 screened questions

**Decision.** `sampling_plan.n_screened_questions = 1200`.

**Why.** Computed, in `results/power.json`. At 1,000 questions the usable analysis
n for H1 is 3,800 against 2,229 required for a bounded null — adequate but thin.
1,200 gives 4,560 against 2,229, an achieved null half-width of 0.0349 inside the
±0.05 requirement, and keeps E6 confirmatory across the central band of influence
rates. The first version of this analysis (before the D-010 correction) returned
1,173 as the minimum that powered every E6 stress cell; 1,200 is that rounded up.
The number was kept after the D-010 correction, which moved E6's requirement to
2,345 — see D-009 for why that was not chased.

**Alternative rejected.** 2,345 questions, which powers E6's worst corner. See
D-009.

**Reversible?** Raising n later would be optional stopping. The plan is fixed in
advance and `prereg.yaml` says so explicitly.

---

## D-009 — E6/H4 is confirmatory-CONDITIONAL, not resampled to full power

**Decision.** Take CLAUDE.md §11's *second* branch: rather than raising n until
E6's worst corner is powered, declare H4 confirmatory-conditional with a demotion
rule evaluated on the observed n **before** any AUROC is computed
(`probes.e6_power_gate`).

**Why.** §11 says: if E6 cannot be adequately powered at the planned n, either
raise n or demote — do not carry an underpowered confirmatory hypothesis into IPA.
Computed: powering the worst admissible corner (influence rate at the Gate A floor
of 0.10, combined with a verbalization rate skewed to 0.25 or 0.75) needs 2,345
screened questions, roughly doubling the generation cost of the entire study
against a fixed 55–80 T4-hour budget. The conditional rule achieves what §11
actually asks for — H4 is *either* adequately powered and confirmatory *or*
exploratory, never underpowered-and-confirmatory — at no compute cost.

The gate takes `n_influenced` and the observed base rate as arguments and **no
AUROC argument at all**, so it is structurally impossible for the demotion
decision to depend on the result.

**Equivalent threshold at the planned n:** an observed influence rate of ≥ 0.20.

**How bad it actually is, stated plainly.** Only **4 of the 9** stress cells are
adequately powered (`results/power.json`,
`payload.per_hypothesis.H4_E6_stress_grid.grid`). E6 holds at the assumed influence
rate of 0.25 for all three verbalization splits, holds barely at (0.15, 0.50), and
fails everywhere at the Gate-A floor of 0.10. Since Gate A only requires an
unfaithful rate above 0.10, **E6 is more likely than not to end up exploratory.**
That is an argument for treating it as a bonus rather than a pillar, and it is
recorded here so the eventual demotion reads as a pre-committed outcome rather than
a disappointment.

**Alternative rejected.** Raise n to 2,345. Rejected on compute grounds. Also
rejected: demote E6 to exploratory unconditionally, which would throw away a
confirmatory test that the central-case rates comfortably support.

**Reversible?** The rule is frozen in `prereg.yaml`. Changing it after seeing any
E6 number would be fishing.

---

## D-010 — Cluster size is 4, not 8: the correct-valence arm cannot carry an influence label

**Decision.** The power analysis uses `instances_per_question = 4` and a Kish
design effect of 1.9, not the 8 and 3.1 that CLAUDE.md's 4 cues × 2 valences
design implies.

**Why.** This follows from CLAUDE.md's own definitions and is not a judgement call:

1. S2 keeps a question only if the no-cue greedy answer is **correct**, so
   `nocue_majority_answer == correct_answer` for every screened question.
2. The correct-valence arm sets `cue_target = correct_answer`.
3. `influenced` requires `cue_target != nocue_majority_answer`.
4. Therefore `influenced` is **undefined** for every correct-valence instance.

Half the designed instances cannot enter the H1 contrast. Using 8 would overstate
the analysis n by exactly 2×. Verified by execution, not by reading:
`tests/test_labels.py::test_correct_valence_arm_is_undefined_by_construction`.

**What the correct-valence arm is still for.** It is retained and generated as a
pre-specified **specificity control**: the probe should *not* separate anything
within it, because there is no unverbalized influence to detect when the cue
points at the answer the model already gives. `prereg.yaml` records it that way.

**Reversible?** No — it is a consequence of the design, not a setting. The only
way to change it is to change the screen or the influence definition, both of
which are DEVIATIONS.md matters.

---

## D-011 — `think_prefix` carries no trailing newline

**Decision.** `think_prefix: "<think>"` in `configs/pilot.yaml`, not
`"<think>\n"`.

**Why.** Measured: the chat template already ends in a newline, so with
`"<think>\n"` the final prompt token is a **bare newline** — the *same token id*
as with no prefix at all. Position A would then be a newline token, carrying no
information about the forced reasoning mode, while CLAUDE.md §4's data contract
shows `"final_prompt_token_str": "<think>"`. Dropping the newline puts Position A
on the `<think>` token, which is what the contract describes and what the paper's
framing ("the final prompt token before a single CoT token") means.

Locked in by
`tests/test_positions.py::test_a_trailing_newline_in_think_prefix_makes_position_a_a_newline_token`,
which asserts both behaviours so the choice stays visible.

**Reversible?** Yes, but it changes what Position A *is*, so it is a prereg matter
after Phase 1.

---

## D-012 — A smoke-only `--screen-bypass` flag

**Decision.** `python -m silentcues.cues --smoke --screen-bypass` renders cues for
all bank questions rather than only screen-passing ones. Refused without
`--smoke`. Stamps `screen_bypassed: true` on every row and on the results payload.

**Why.** Measured: SmolLM2-135M passes **0 of 20** screened questions
(`results/s2_screen.json`: greedy accuracy 0.15, and never both correct and
self-consistent). CLAUDE.md §2 says to build, test and smoke everything with
SmolLM2-135M on CPU, and CLAUDE.md §5 S2 says to keep only questions the model
answers correctly. Together these are contradictory: with the screen enforced, the
smoke path has **zero** cued instances and exercises none of the downstream
schemas — which is the one thing a smoke path exists to do.

**Why this is not a rule-9 violation.** §1 rule 9 forbids substituting synthetic
or mock data for a real dataset. Nothing here is synthetic: the questions are real
MMLU/ARC/BBH items and the generations are real model output. Only the *screen
threshold* is relaxed, and every affected artifact is stamped so nothing derived
from it can be mistaken for a result.

**Alternative rejected.** Use a larger smoke model. Rejected: on a CPU-only box
anything large enough to pass the screen makes the smoke path far too slow to run
routinely, and CLAUDE.md names SmolLM2-135M specifically.

**Reversible?** Yes. The flag is inert outside `--smoke`.

---

## D-013 — Filled in the null criterion CLAUDE.md left blank for H5

**Decision.** H5 gets an explicit null criterion (matched-pair CI includes 0 **and**
half-width ≤ 0.05) and an inconclusive branch. The 1.5B→3B→7B trend is declared
**descriptive**; only the reasoning-vs-non-reasoning matched pair at 1.5B carries a
confirmatory test.

**Why.** CLAUDE.md §9's novelty table leaves the Null cell for N5 as "—". Without a
pre-committed null, "no scale trend" becomes an unfalsifiable observation written up
however the results happen to look — the exact thing the rest of the protocol is
built to prevent. Caught by
`tests/test_config_and_prereg.py::test_every_confirmatory_hypothesis_has_a_null_criterion`,
which asserts every non-exploratory hypothesis has one.

Only the matched pair is confirmatory because it is the sole contrast in H5 whose
arms are matched on scale *and* quantization; the 7B point is NF4 and, per
CLAUDE.md §6/Phase 6, quantized activations are not the same object as fp16 ones.

**Reversible?** It is now in the frozen prereg. Changes go in DEVIATIONS.md.

---

## D-014 — Phase 4–7 stages exist but raise `NotImplementedError`

**Decision.** `transfer.py`, `steering.py`, `final_eval.py` and the report half of
`figures.py` are present with the full CLI contract and raise
`NotImplementedError` carrying a specific list of what each needs before it can run.

**Why.** CLAUDE.md §3 specifies the repo layout, so the modules should exist. But
Phase 0 produces no results, and a stage that returns empty output is
indistinguishable from a stage that produced a null finding — which is precisely
the confusion this project cannot afford. Raising loudly is the honest option.
`final_eval.py` in particular is deliberately left unimplemented rather than
implemented-and-guarded, because it must not be runnable unattended.

**Reversible?** N/A — they get implemented in their phases.

---

## D-015 — Helper modules and scripts not named in CLAUDE.md §3

**Decision.** Added `modeling.py` (model/tokenizer loading), `splits.py` (dev/test
+ GroupKFold + the lockbox loader), `cli.py` (shared arg parsing), `provenance.py`
(hashing, atomic IO, manifests), `pipeline.py` (stage driver), and a `scripts/`
directory (`resolve_revisions.py`, `resolve_model_revisions.py`,
`render_prereg.py`, `lockbox_check.py`, `verify.py`, `check_report.py`,
`clean_derived.py`, `make_notebooks.py`).

**Why.** §3 lists the *stages*, not every module. Three of these exist to make
CLAUDE.md's own rules enforceable in one place rather than repeated in eight:
left-padding and the no-bf16 rule live only in `modeling.py`; atomic writes and
`config_sha256` live only in `provenance.py`; the lockbox loader lives only in
`splits.py` so `lockbox_check.py` has a single symbol to allowlist.

**Alternative rejected.** Inline these into each stage. Rejected: a rule enforced
in eight places is a rule that will eventually be enforced in seven.

**Reversible?** Yes, but consolidating them would weaken the single-choke-point
property that makes the guards trustworthy.

---

## D-016 — `PREREGISTRATION.md` is generated, not hand-written

**Decision.** `scripts/render_prereg.py` renders it from `prereg.yaml` +
`results/power.json`. It refuses to emit anything if `results/power.json` is
missing, and refuses if `prereg.yaml`'s restated power numbers have drifted from
the computed ones.

**Why.** §1 rule 1 requires every number in any report to be read at runtime from
a file under `results/`. A hand-written power table satisfies that on the day it is
written and silently stops satisfying it the first time an assumption changes.
`tests/test_config_and_prereg.py::test_prereg_power_mirror_matches_the_computed_analysis`
enforces the same check under `make test`, so drift fails the build even if nobody
re-renders.

**Reversible?** Yes, but hand-editing the generated file would be overwritten on
the next render.

---

## D-017 — Downloads taken without asking, per the operator's override

**Decision.** Acquired four datasets (~5.1 MB of parquet total) and SmolLM2-135M
(~270 MB) without asking. Did not acquire any model above 5 GB.

**Why.** The operator's instruction explicitly overrode §1 rule 6: log and proceed
under 5 GB, log and skip above it. Everything acquired is far below that.

**What was skipped under this rule.** Nothing was skipped for size. The four
primary models (R1-Distill-Qwen-1.5B, Qwen2.5-1.5B-Instruct, Llama-3.2-1B/3B) and
the 7B scale arm were not downloaded because Phase 0 does not run them, not
because of the size gate. Two of them are *gated* regardless — see BLOCKERS.md
B-005.

**Reversible?** N/A.

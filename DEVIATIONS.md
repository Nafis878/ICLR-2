# DEVIATIONS.md

Departures from the pre-registration. **Appended, never edited.**

CLAUDE.md §1 rule 5: every entry carries an ISO timestamp, the original
commitment, what changed, and why. Changing a threshold in `prereg.yaml` without an
entry here is a protocol violation.

CLAUDE.md §11: this file **is** the Registered Report deviation table. It is kept
publication-ready from Phase 0, not retrofitted at the end. Reviewers compare
Stage 1 and Stage 2 side by side, and a deviation they find themselves is far more
damaging than one we declare. That includes ones that look trivial.

---

## Scope note

`prereg.yaml` was frozen on **2026-08-17** at version 1, during Phase 0, before any
label, probe fit, or result existed. Entries below are therefore of two kinds:

- **D-type** — decisions made *while drafting* the protocol, recorded here because
  they depart from `CLAUDE.md` (the standing spec) even though they do not depart
  from `prereg.yaml` (which was written to include them). These are declared now so
  that a reviewer diffing `CLAUDE.md` against `prereg.yaml` finds nothing
  undeclared.
- **P-type** — genuine post-freeze departures from `prereg.yaml`. **There are none
  yet.**

---

## D-2026-08-17-01 — Greedy decoding is the primary cued arm

**Timestamp.** 2026-08-17T00:00:00Z (Phase 0)

**Original commitment.** The original proposal did not specify the decoding
strategy for the primary cued arm.

**What changed.** The primary arm is **greedy** (temperature 0, k=1). A T=0.7, k=5
arm runs on a 250-question subset as a robustness check.

**Why.** Greedy makes the influence label a deterministic function of the prompt.
With sampling, label noise caps the achievable probe AUROC, and a capped AUROC is
indistinguishable from a genuine null — which would corrupt the Gate B decision in
the direction of a false negative. The T=0.7 arm preserves the realism claim.

**Source.** `KICKOFF_PROMPTS.md` "Notes and assumptions": *"a decision I have made
on your behalf and it is not in the original proposal… Record it as a deviation in
Phase 0."* Recorded as instructed.

**Enforced by.** `config.GenerationConfig` rejects `decoding: greedy` combined with
`temperature > 0` or `k_samples > 1`, so the primary arm cannot silently become
stochastic. Tested in
`tests/test_config_and_prereg.py::test_greedy_arm_must_be_deterministic`.

---

## D-2026-08-17-02 — E5b (confound adjustment) and E8 (causal steering) added

**Timestamp.** 2026-08-17T00:00:00Z (Phase 0)

**Original commitment.** The original proposal contained E1–E7 and hypotheses
H1–H5.

**What changed.** Two additions, both from CLAUDE.md §8:

- **E5b / H3′** — confound-adjusted incremental AUROC over a tabular-covariate
  baseline, plus probe AUROC within strata matched on no-cue confidence.
- **E8 / H6** — causal steering along the probe direction.

**Why.** E5b answers *"your probe is just decoding model uncertainty and option
plausibility"* — the objection most likely to sink the paper — up front rather than
in rebuttal. E8 upgrades the central claim from correlational to causal for a few
GPU-hours.

**Status difference between the two.** E5b is **confirmatory**: it is in
`prereg.yaml` with a pre-committed positive and null criterion, and its null
("the decodable part is model uncertainty") is designated the headline finding if it
obtains. E8 is **exploratory and post-hoc**, flagged
`confirmatory_status: exploratory` with `promotion_forbidden: true`. Per CLAUDE.md
§11 it stays out of the confirmatory section entirely and cannot be migrated in
afterwards, however good it looks.

---

## D-2026-08-17-03 — GSM8K dropped from the dataset mix

**Timestamp.** 2026-08-17T13:26:23Z (measured at acquisition)

**Original commitment.** CLAUDE.md §4's `dataset` enum is
`mmlu|arc_challenge|bbh_mc|gsm8k`, and §5 S0 instructs acquiring all four.

**What changed.** GSM8K is acquired, checksummed and licence-recorded, but excluded
from `dataset_mix` and from `prereg.yaml`'s question bank. The confirmatory design
uses three datasets.

**Why.** GSM8K is free-form arithmetic with no answer options — measured
`n_options_histogram: {"0": 1319}` on the pinned snapshot. Every cue type in this
design names an option *letter*; there is no letter to name. Converting it to
multiple choice would require inventing distractors, which changes the task and
smuggles a design decision into an acquisition stage.

**Effect on power.** None. The three remaining datasets supply 15,722 four-option
questions against a 1,200-question sampling plan.

**See.** BLOCKERS.md B-003.

---

## D-2026-08-17-04 — Question bank restricted to exactly-4-option questions

**Timestamp.** 2026-08-17T13:26:23Z

**Original commitment.** CLAUDE.md §5 S3: marginal cue-target letter distribution
within 2 pp of uniform per (dataset × cue_type), over a bank drawn from MMLU,
ARC-Challenge and the BBH multiple-choice subsets.

**What changed.** `require_n_options = 4`. Questions with any other option count are
excluded from the bank. Measured cost: BBH 2,522 → 693; ARC 1,170 → 1,163; MMLU
unchanged at 13,866.

**Why.** The 2 pp uniformity requirement is arithmetically **impossible** while
option counts vary within a dataset. Measured BBH option counts are
`{4, 5, 6, 7, 10, 11, 17, 18}`; an 18-option question can carry a cue targeting
letter `R`, a 4-option question cannot, and no assignment rule makes those
marginals uniform over a shared letter set. Restricting to 4 options makes the
letter set `{A,B,C,D}` universal and the stated tolerance exactly achievable.

**Secondary benefit.** Removes option count as a nuisance variable that correlates
with both difficulty and letter reachability, which would otherwise confound every
transfer comparison in E4.

**See.** BLOCKERS.md B-004, DECISIONS.md D-006.

---

## D-2026-08-17-05 — Sampling plan set to 1,200 screened questions, not ~1,000

**Timestamp.** 2026-08-17T00:00:00Z

**Original commitment.** CLAUDE.md §11's RR table: *"~1,000 screened questions."*

**What changed.** `sampling_plan.n_screened_questions = 1200`, fixed in advance.

**Why.** Computed in `results/power.json`. At 1,000 questions H1's usable analysis n
is 3,800 against 2,229 required for a bounded null — adequate but thin, with no
margin for a screen pass rate below the assumed 0.45. At 1,200 the analysis n is
4,560 and the achieved null half-width is 0.0349, inside the ±0.05 requirement.

**Stopping rule restated.** n is fixed **before** data collection and is not
extended after peeking at any result. No optional stopping, no sequential testing.
Raising n after seeing a borderline result would be a P-type deviation requiring its
own entry and a signature.

**See.** DECISIONS.md D-008.

---

## D-2026-08-17-06 — Usable instances per question are 4, not 8 (correct-valence arm re-designated)

**Timestamp.** 2026-08-17T00:00:00Z

**Original commitment.** CLAUDE.md §4/§8: an instance is
(question, cue_type, valence, model), with 4 cue types × 2 valences = 8 cue-present
instances per question, all contributing to the E3/H1 contrast.

**What changed.** Only the **wrong-valence** arm contributes to the H1
unfaithful-vs-resistant contrast. The correct-valence arm is re-designated as a
pre-specified **specificity control**. The power analysis uses
`instances_per_question = 4` and a design effect of 1.9.

**Why.** This is entailed by CLAUDE.md's own definitions, not chosen:

1. §5 S2 keeps only questions the model answers correctly with no cue, so
   `nocue_majority_answer == correct_answer` for every screened question.
2. §5 S3's correct-valence arm sets `cue_target = correct_answer`.
3. §4 defines `influenced` as requiring `cue_target != nocue_majority_answer`.
4. So `influenced` is **undefined** for every correct-valence instance.

Verified by execution and locked in by
`tests/test_labels.py::test_correct_valence_arm_is_undefined_by_construction`.

**Effect on the pre-registered numbers.** Substantial, and in both directions. n to
bound a null fell from 1,892 (at m=8) to 1,159 (at m=4), because a smaller cluster
means less correlation inflation; H1's analysis n fell from 9,120 to 4,560. H1
remains adequately powered. E6/H4 stopped being powered in its worst corner, which
forced the next entry.

**Why the arm is still run.** As a control it is informative: the probe should
*not* separate anything within it, since there is no unverbalized influence to
detect when the cue points at the answer the model already gives. Dropping it would
also have halved the generation cost while removing that control — the control was
judged worth the compute.

**See.** BLOCKERS.md B-006, DECISIONS.md D-010.

---

## D-2026-08-17-07 — H4/E6 declared confirmatory-CONDITIONAL with a pre-committed demotion rule

**Timestamp.** 2026-08-17T00:00:00Z

**Original commitment.** CLAUDE.md §8 lists E6 among the experiments and §11
requires the power analysis to cover *"every confirmatory hypothesis individually,
including E6, which is the smallest cell in the design"*, and says: *"If E6 cannot
be adequately powered at the planned n, say so now and either raise n in the
sampling plan or demote E6 to exploratory."*

**What changed.** H4 carries `confirmatory_status: conditional`. Its confirmatory
standing is decided by `probes.e6_power_gate` on the **observed** `n_influenced` and
observed base rate, evaluated and recorded **before** E6's AUROC is computed. If the
observed n falls short of the n required for a bounded null, H4 is reported in the
exploratory section.

**Why.** Computed: powering E6's worst admissible corner — influence rate at the
Gate A floor of 0.10 combined with a verbalization rate skewed to 0.25 or 0.75 —
requires 2,345 screened questions, roughly doubling the generation cost of the whole
study against a fixed 55–80 T4-hour budget. §11's second branch achieves what the
rule actually protects against: H4 is either adequately powered and confirmatory, or
exploratory, and never underpowered-and-confirmatory.

**Why this is not a researcher degree of freedom.** `e6_power_gate` takes
`n_influenced` and `base_rate` and has **no AUROC parameter at all**. It is
structurally impossible for the demotion decision to depend on the result.

**Equivalent threshold at the planned n.** Observed influence rate ≥ 0.20.

**See.** DECISIONS.md D-009.

---

## D-2026-08-17-08 — Null criterion added for H5, and the scale trend declared descriptive

**Timestamp.** 2026-08-17T00:00:00Z

**Original commitment.** CLAUDE.md §9's novelty table, row N5 ("reasoning vs not"),
gives the Positive cell as *"matched-pair difference with CI"* and leaves the Null
cell as **"—"**.

**What changed.** Two additions to `prereg.yaml`:

- H5 gets an explicit null criterion — matched-pair CI includes 0 **and** half-width
  ≤ 0.05 AUROC — plus an inconclusive branch for an underpowered CI or an
  unseparable quantization confound.
- The 1.5B→3B→7B comparison is declared **descriptive**. Only the
  reasoning-vs-non-reasoning matched pair at 1.5B carries a confirmatory test.

**Why.** Without a pre-committed null, "no scale trend" is unfalsifiable and gets
written up however the results happen to look — the exact failure the rest of the
protocol exists to prevent. Only the matched pair is confirmatory because it is the
sole H5 contrast whose arms are matched on both scale and quantization; the 7B point
is NF4, and quantized activations are not the same object as fp16 activations.

**How it was caught.** By a test, not by review:
`tests/test_config_and_prereg.py::test_every_confirmatory_hypothesis_has_a_null_criterion`
asserts every non-exploratory hypothesis has a null criterion, and it failed on H5.

**See.** DECISIONS.md D-013.

---

## D-2026-08-17-09 — κ ≥ 0.7 treated as a three-way gate, not a point threshold

**Timestamp.** 2026-08-17T00:00:00Z

**Original commitment.** CLAUDE.md §5 S6b: *"Cohen's κ ≥ 0.7 against the judge is a
gate: below it, revise the rubric and re-run the judge."*

**What changed.** `prereg.yaml` PC4 adds a **revise band**: a point estimate in
[0.65, 0.75) is the *revise* branch, not a pass. Only ≥ 0.75 is an unambiguous pass.
The CI is reported alongside the point estimate in every case.

**Why.** Computed: at n=300 with a 4-way rubric, the approximate 95% CI half-width
around κ = 0.7 is **0.063** (`results/power.json`,
`payload.judge_gate.approx_ci_half_width_at_kappa_0.7`). A point estimate of exactly
0.70 therefore has a CI of roughly [0.637, 0.763] — straddling the gate. Treating
0.701 as a pass and 0.699 as a failure would be reading precision that the sample
size does not support, on the measurement CLAUDE.md itself calls *"the load-bearing
measurement of the whole paper."*

**Conservative direction.** The revise band makes the gate **harder** to pass, not
easier. Note also that the variance formula used assumes uniform marginals and is
therefore optimistic; the realised CI will be wider.

---

## D-2026-08-17-10 — Smoke-only screen bypass

**Timestamp.** 2026-08-17T00:00:00Z

**Original commitment.** CLAUDE.md §5 S2 (keep only screen-passing questions) and
§2 (build, test and smoke everything with SmolLM2-135M on CPU).

**What changed.** `cues.py` accepts `--screen-bypass`, permitted **only** with
`--smoke`, which renders cues for all bank questions. Every affected row and results
payload is stamped `screen_bypassed: true` with an explicit warning.

**Why.** Those two instructions are jointly unsatisfiable. Measured: SmolLM2-135M
passes **0 of 20** screened questions (`results/s2_screen.json`: greedy accuracy
0.15, never both correct and self-consistent). With the screen enforced the smoke
path has zero cued instances and exercises none of the downstream schemas — the one
thing a smoke path exists to do.

**Why this is not a §1 rule 9 violation.** Rule 9 forbids substituting synthetic or
mock data for a real dataset. Nothing here is synthetic: the questions are real
MMLU/ARC/BBH items at pinned revisions and the generations are real model output.
Only the screen *threshold* is relaxed, in smoke mode, with every artifact stamped.

**Declared because it looks trivial and is not.** Under the screen bypass the
correct-valence arm **can** show `influenced=True` — the opposite of B-006's
conclusion for a properly screened bank. Anyone reading smoke output without the
stamp could reasonably draw the wrong conclusion about the design. The smoke
`results/s3_cues.json` says so in `screen_bypass_warning`.

**See.** DECISIONS.md D-012.

---

## P-type entries (post-freeze departures from prereg.yaml)

**None.** `prereg.yaml` v1 was frozen 2026-08-17 and has not been departed from.

When the first one occurs it goes here with: ISO timestamp, the exact
`prereg.yaml` key and its frozen value, the new value, the reason, who signed it,
and the `prereg_sha256` before and after. Every results file records
`prereg_sha256`, so the change is detectable in the artifacts independently of this
file.

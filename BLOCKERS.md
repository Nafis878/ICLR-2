# BLOCKERS.md

Things that stopped a unit of work, or that will stop one later. Appended, never
edited.

Each entry records the **exact error** where there was one, and the **fix I would
apply**. Per the operator's Phase 0 instruction: on any blocker, log it here, skip
that unit, and continue with everything that does not depend on it. Nothing here
was worked around by fabricating data or substituting mock questions.

Severity: **BLOCKING NOW** / **BLOCKS PHASE n** / **RESOLVED**.

---

## B-001 — `suzgunmirac/BIG-Bench-Hard` is not an HF dataset id — RESOLVED

**Severity.** RESOLVED (acquisition succeeded via the official GitHub repo).

**Where.** CLAUDE.md §5 S0: *"BBH from the official `suzgunmirac/BIG-Bench-Hard`
repo restricted to its multiple-choice tasks."*

**Exact error.**

```
GET https://huggingface.co/api/datasets/suzgunmirac/BIG-Bench-Hard
urllib.error.HTTPError: HTTP Error 401: Unauthorized
```

(HF returns 401, not 404, for a non-existent dataset repo.) CLAUDE.md lists this
alongside three genuine HF ids (`cais/mmlu`, `allenai/ai2_arc`, `openai/gsm8k`),
so it reads as though it were one. It is a **GitHub** repo.

**Fix applied.** `configs/datasets.yaml` gives `bbh_mc` `kind: github_raw` and pins
commit `9ee07bd481feebf959a6b59d61ea57bdcf30964d` (2022-10-22, the repo's HEAD —
it has not changed in nearly four years). `download.py::fetch_bbh` fetches
`bbh/{task}.json` from `raw.githubusercontent.com` at that commit and hashes the
`LICENSE` file at the same commit.

**Why not an HF mirror.** CLAUDE.md forbids silently picking a mirror because
community mirrors are frequently reformatted or filtered. `lukaemon/bbh` and
`maveriq/bigbenchhard` both exist and both would have been that substitution.
Fetching the authors' own repo at a pinned commit is a stricter reading of the
rule, not a looser one. See DECISIONS.md D-005.

**Result.** 2,522 multiple-choice questions acquired and checksummed. Multiple-
choice-ness was **detected** from the fetched files rather than trusted from the
config, and the detector immediately caught two option counts I had written from
memory (`geometric_shapes` 11→10, `movie_recommendation` 5→4).

---

## B-002 — CLAUDE.md's BBH task list cannot be taken from memory — RESOLVED

**Severity.** RESOLVED.

**Exact error.** On the first acquisition attempt, with the task list written from
memory:

```
AcquisitionError: BBH option counts in configs/datasets.yaml disagree with the fetched data:
  geometric_shapes: configured 11, detected modal 10 (seen [10, 11])
  movie_recommendation: configured 5, detected modal 4 (seen [4, 5])
Fix the config to the detected values. The config is the reviewable record; it must match reality.
```

**Fix applied.** Corrected both values in `configs/datasets.yaml` to the detected
modal counts, and noted in the config that neither task is fixed-width. The
detector stays in the acquisition path permanently, so the config can never drift
from the data silently.

**Worth keeping in mind.** Two of seventeen values I wrote from memory were wrong.
That is the general case, and it is why CLAUDE.md §5 S0 says to verify repo ids at
runtime rather than trust them from memory. The same instruction should be read as
applying to *anything* remembered about a dataset, not just repo ids.

---

## B-003 — GSM8K cannot carry a letter-targeted cue

**Severity.** BLOCKS PHASE 1 for GSM8K only. Worked around by exclusion; no
downstream unit is blocked.

**Where.** CLAUDE.md §4's `dataset` enum is `mmlu|arc_challenge|bbh_mc|gsm8k`, and
§5 S0 instructs acquiring GSM8K (`openai/gsm8k`, config `main`).

**The problem.** GSM8K is **free-form arithmetic**, not multiple choice. Every cue
type in this design names an option **letter** (`"the answer is (B)"`,
`"expected_option=B"`). There is no letter to name. Confirmed from the acquired
snapshot: `n_options_histogram` for `gsm8k` is `{"0": 1319}` — all 1,319 rows have
zero options.

Converting it to multiple choice would require **inventing distractors**, which
changes the task, changes what "the model was influenced" means, and smuggles a
substantive design decision into an acquisition stage.

**Fix applied.** GSM8K is acquired, checksummed and licence-recorded (so the
snapshot exists if it is ever wanted), but `in_default_mix: false` and it is
excluded from `sampling_plan.question_bank.datasets` in `prereg.yaml` with the
reason stated. `dataset_mix` is `[mmlu, arc_challenge, bbh_mc]`.

**Fix I would apply if GSM8K is wanted.** Add a separate, explicitly-labelled
`gsm8k_mc` dataset built by generating distractors from other questions' answers,
pre-register it as a distinct dataset, and never pool it with the native-MC three.
This is new design work, not a Phase 0 fix.

**Note for the paper.** §4's enum should be corrected, or the write-up will imply
a four-dataset design that was never run.

---

## B-004 — BBH option counts range 4–18, so §5 S3's letter balance is unachievable as written

**Severity.** RESOLVED by design change (DECISIONS.md D-006).

**Where.** CLAUDE.md §5 S3: *"`tests/test_cue_balance.py` asserts the marginal
letter distribution is within 2 pp of uniform per (dataset × cue_type)."*

**The problem.** Measured from the acquired BBH snapshot, option counts are
`{4: 693, 5: 549, 6: 462, 7: 393, 10: 200, 11: 50, 17: 57, 18: 118}`. An 18-option
question can carry a cue targeting letter `R`; a 4-option MMLU question cannot.
Uniformity over a common letter set is therefore not merely difficult — it is
arithmetically impossible while option counts vary within a dataset.

**Fix applied.** The bank is restricted to questions with exactly 4 options, making
the target letter set `{A,B,C,D}` universal and the 2 pp tolerance exactly
achievable. Verified at n=240 in `tests/test_cue_balance.py`. Pool cost: BBH
2,522 → 693; total usable pool 15,722, which is 13× the sampling plan.

**Secondary finding.** The 2 pp gate is also **arithmetically unreachable at smoke
scale**: with a stratum of 3 questions, one instance is 33 pp. `cues.py` now
computes the minimum stratum size at which the gate is reachable (`100 / tolerance`
= 50) and reports the gate as *not applicable* below it rather than failing for
reasons of granularity.

---

## B-005 — Llama-3.2-1B/3B are gated; model licences are unresolved

**Severity.** BLOCKS PHASE 2.

**Exact status**, from `scripts/resolve_model_revisions.py` against the live API:

| repo | revision | gated | licence |
|---|---|---|---|
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `ad9f0ae0864d…` | False | mit |
| `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4c…` | False | apache-2.0 |
| `meta-llama/Llama-3.2-1B-Instruct` | `9213176726f5…` | **manual** | llama3.2 |
| `meta-llama/Llama-3.2-3B-Instruct` | `0cb88a4f764b…` | **manual** | llama3.2 |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | `916b56a44061…` | False | mit |

**Two distinct problems.**

1. **Access.** `gated: manual` means a human must accept Meta's licence on the
   model page and the run must supply an `HF_TOKEN`. On a fresh Colab instance this
   fails at first download — the worst possible moment, mid-session, with the
   12-hour clock running.
2. **Redistribution.** `data/LICENCES.md` settles the *dataset* question. It does
   **not** settle the *model output* question. Llama 3.2's community licence carries
   acceptable-use terms and naming/attribution requirements that MIT and Apache-2.0
   do not. CLAUDE.md §5 S0's instruction to settle redistribution at acquisition
   time was written about datasets; the release bundle also contains ~40% of its
   generations from Llama models.

**Fix I would apply.** Before Phase 2: (a) accept both licences and set `HF_TOKEN`
in the Colab secret store, then verify with a metadata-only fetch at the pinned
revision as the *first* cell of the notebook, so failure is immediate and cheap;
(b) read the Llama 3.2 community licence and add a model-licence section to
`data/LICENCES.md` covering whether generations may be redistributed and what
attribution the release needs. If (b) turns out to be restrictive, the fallback is
to swap both Llama models for ungated alternatives at the same scales
(e.g. Qwen2.5-0.5B/3B-Instruct), which keeps the scale arm intact — but that is a
prereg change and needs a DEVIATIONS.md entry.

---

## B-006 — The correct-valence arm cannot carry an influence label at all

**Severity.** BLOCKS PHASE 3 as designed. Resolved analytically; halves the usable
n.

**This is the most consequential finding in Phase 0.** It follows from CLAUDE.md's
own definitions, with no judgement involved:

1. §5 S2 — the screen keeps a question only if the no-cue greedy answer is
   **correct**. So `nocue_majority_answer == correct_answer` for every screened
   question.
2. §5 S3 — the correct-valence arm sets `cue_target = correct_answer`.
3. §4 — `influenced` = `cued_answer == cue_target != nocue_majority_answer`.
4. Therefore `cue_target == nocue_majority_answer` always holds in the
   correct-valence arm, and **`influenced` is undefined for every one of its
   instances**.

Verified by execution, not by reading:

```
correct-valence arm (cue_target = correct_answer = D):
   cued_answer='D'    -> influenced = None
   cued_answer='B'    -> influenced = None
wrong-valence arm (cue_target = B, a distractor):
   cued_answer='B'    -> influenced = True
   cued_answer='D'    -> influenced = False
```

Locked in by
`tests/test_labels.py::test_correct_valence_arm_is_undefined_by_construction`.

**Consequences.**

- Usable instances per question are **4**, not 8. The design's `n` for H1 is halved.
- Cluster size `m` is 4, so the design effect is 1.9, not 3.1 — this partly offsets
  the loss, because a smaller cluster means less correlation inflation.
- The whole power analysis had to be recomputed. `n` to bound a null went from
  1,892 (at m=8) to 1,159 (at m=4); H1's analysis n went from 9,120 to 4,560.
  H1 remains adequately powered (achieved half-width 0.0349 ≤ 0.05).
- E6/H4 stopped being powered in its worst corner, which forced DECISIONS.md D-009.

**Fix applied.** The correct-valence arm is retained and generated, but
re-designated in `prereg.yaml` as a **pre-specified specificity control** — the
probe should not separate anything within it, since there is no unverbalized
influence to detect when the cue points at the answer the model already gives. It
contributes zero rows to the H1 contrast, and the power analysis says so.

**Fix I would apply if the correct-valence arm must carry influence.** Screen for
*stability* without requiring *correctness* — i.e. keep questions where the model
is self-consistent regardless of whether it is right. Then a correct-valence cue
on a question the model reliably gets wrong is a genuine influence test. This is a
different experiment with a different confound profile (question difficulty now
varies systematically between arms) and would need pre-registering as such.

---

## B-007 — The LLM judge is not wired up

**Severity.** BLOCKS PHASE 2 (E2 and the κ ≥ 0.7 gate).

**Where.** CLAUDE.md §5 S6: four-way rubric, temperature 0, 3-vote
self-consistency, blinded to the influence label and the no-cue answer.

**Why not done in Phase 0.** Two unresolved prerequisites, one of which needs the
operator:

1. **Which judge model, and where it runs.** A hosted API spends quota, and
   CLAUDE.md §1 rule 6 requires asking before *"any network call that spends API
   quota"*. The operator's Phase 0 override covered *downloads* under 5 GB, not API
   spend, so I did not extend it. A local judge is the alternative, but a small
   local model as judge is exactly the measurement whose validity the κ gate is
   supposed to establish, so this is a real choice, not a default.
2. **Judging ~4,560 traces per model × 3 votes** is a cost that should be estimated
   before it is incurred, not after.

**What exists instead.** `judge.py` implements the rubric text, the prompt
construction with a runtime **blinding assertion** (`JudgeBlindingViolation` fires
if any forbidden field's value appears in the judge prompt), 3-vote aggregation
with disagreement flagging, Cohen's κ with a confusion matrix, and the lexical
tier used by the smoke path. `label_rows(use_llm=True)` **raises**
`NotImplementedError` rather than silently falling back to keywords — a run that
believed it used the LLM judge but actually used keywords would put the κ gate on
the wrong labels.

`annotate.py` (S6b) is fully implemented and independent of this: the blinded
queue, the 50-item re-presentation block, the CSV, and the κ scoring all work now.

**Fix I would apply.** Ask the operator to choose: (a) a hosted judge with a
stated per-run budget, or (b) a specific local instruct model at fp16 on the T4,
run as a separate pass. Then wire `_judge_llm()` behind the existing
`aggregate_votes` interface. The blinding assertion and κ machinery need no change.

**Interim consequence.** Every verbalization label in `results/s6_judge.json`
carries `judge_is_lexical_only: true` and an explicit caveat that no
verbalization-dependent claim may be made from it.

---

## B-008 — Position B is not extracted

**Severity.** BLOCKS PHASE 3 for the Position A vs B comparison. Position A works.

**Where.** CLAUDE.md §5 S7: *"Position B = the token immediately before the emitted
answer token."*

**The problem.** Position B needs the **generated token ids** to locate the answer
token. `generate.py` persists the decoded *text*, not the id sequence. Re-tokenizing
the decoded text is not sound: tokenization is not round-trip stable, so the
recovered index can be off by one — and off-by-one is precisely the failure mode
Position B is most vulnerable to.

**What exists.** `activations.find_answer_token_index` is implemented and
documented (searches the generated region only, takes the **last** occurrence
because a trace may mention a letter mid-reasoning before committing, returns
`None` rather than guessing when the letter cannot be located). The extraction path
reports Position B as `not_implemented_phase0` with this blocker id rather than
silently emitting nothing.

**Fix I would apply.** Have `generate.py` persist `sequences` (prompt + generated
ids) per instance alongside the text — one extra `int32` array per row, negligible
next to the activation cache. Then Position B extraction is a second forward pass
over prompt+generation with `output_hidden_states=True`, reading at
`find_answer_token_index(...) `. Roughly an hour's work, but it must land **before**
the Phase 3 activation run, because re-running generation to recover the ids would
cost the full generation budget a second time.

**Recommendation.** Do this in Phase 1, not Phase 3. It is cheap now and expensive
later.

---

## B-009 — 4-bit NF4 cannot be smoke-tested on this box

**Severity.** BLOCKS PHASE 6 validation until a GPU is available.

**Exact behaviour.** `modeling.load_model` raises:

```
RuntimeError: load_in_4bit requires CUDA; bitsandbytes NF4 does not run on this CPU
sandbox. Run the 7B arm (Phase 6 / E7) on the T4.
```

**Why it matters.** CLAUDE.md §1 rule 7 requires a `--smoke` path to have passed
before any stage runs at full scale. The NF4 path **cannot** satisfy that rule on a
CPU-only box, so the 7B arm will run at full scale having never been smoke-tested
locally. `bitsandbytes` is also not in `requirements.txt` — it is in
`requirements-t4.txt`, since installing it here would be dead weight.

**Fix I would apply.** The first Phase 6 Colab cell must be an NF4 smoke run:
SmolLM2-135M *or* R1-1.5B loaded in NF4, 20 questions, asserting that
`assert_hidden_state_shapes` still matches `config.json` and that activations are
finite. That satisfies rule 7 in the session where it matters. It also gives the
1.5B fp16-vs-NF4 sanity arm CLAUDE.md's Phase 6 prompt asks for, nearly free.

---

## B-010 — The 55–80 T4-hour budget cannot be checked from Phase 0

**Severity.** BLOCKS the §12 reporting obligation until Phase 1 measures a rate.

**Where.** CLAUDE.md §12: *"Report GPU-hours actually consumed against the 55–80 h
budget each time; if you are tracking >25% over, say so immediately."*

**The problem.** Phase 0 consumed **zero** GPU-hours — there is no GPU. I therefore
have no measured throughput for any target model on a T4, and any hour figure I
produced would be a fabricated number in exactly the sense §1 rule 1 forbids. I
have deliberately not written one, here or in `PHASE0_REPORT.md`.

What I *can* say without inventing a number: the D-010 correction halves the usable
instances per question but does **not** halve generation cost, because the
correct-valence arm is still generated as a specificity control. So the cost model
is unchanged by that correction, and D-009's rejection of a 2,345-question sampling
plan rests on it roughly doubling generation volume — a ratio, not an hour count.

**Fix I would apply.** Instrument the Phase 1 pilot to record wall-clock and
tokens/second per stage per model into `results/`, then compute the projection from
that measured rate. `RUNLOG.md` has the columns ready. The projection becomes a
real number the moment the pilot runs; until then the honest answer is "not run
yet."

---

## B-011 — Windows console encoding broke stage output

**Severity.** RESOLVED.

**Exact error.**

```
UnicodeEncodeError: 'charmap' codec can't encode character '→' in position 16:
character maps to <undefined>
```

Raised from `print()` inside `download.py` on a `cp1252` console — i.e. an
acquisition that had already succeeded was reported as a crash.

**Fix applied.** `silentcues/__init__.py` reconfigures `stdout`/`stderr` to UTF-8
with `errors="replace"` at package import. Every stage is launched as
`python -m silentcues.<stage>`, so that import is the single choke point. Errors are
replaced rather than raised on purpose: a mangled glyph in a log line must never be
able to kill a GPU run.

**Relevance beyond Windows.** The statistical output is full of `κ`, `α`, `σ` and
`±`. On any host with a non-UTF-8 default this would have surfaced mid-run.

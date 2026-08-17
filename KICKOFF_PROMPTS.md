# Claude Code prompts — Silent Cues

**How to use this.** Put `CLAUDE.md` at the repo root first. Then paste the
prompts below **one phase at a time**, in order. Do not paste them all at once:
each phase ends at a gate whose outcome determines the next prompt, and a single
mega-prompt will produce a plausible-looking pipeline that has never been run.

`/clear` between phases. Re-anchor with "Read CLAUDE.md and RUNLOG.md" at the
start of each new session.

---

## Phase 0 — Scaffold, pre-registration, smoke path

> Read `CLAUDE.md` in full. You are building the research pipeline it describes.
>
> This phase produces **no results**. It produces a skeleton that runs end to end
> on a tiny model, and a frozen pre-registration. Do not run anything at scale.
>
> Do these in order:
>
> 1. **Scaffold** the repo layout in §3 of CLAUDE.md. Python 3.11, pinned
>    `requirements.txt`, `pyproject.toml`, `Makefile` with targets: `smoke`,
>    `verify`, `lockbox-check`, `test`, `figures`, `report`. Pydantic configs
>    that hash to a stable `config_sha256`. Every stage is a `__main__`-runnable
>    module with `--config/--smoke/--limit/--resume`.
> 2. **Write `PREREGISTRATION.md` and `prereg.yaml`** before writing analysis
>    code. It must contain: RQ1–RQ5 plus the added H3′ and H6 from CLAUDE.md §8,
>    every numeric threshold, the primary and secondary verbalization
>    definitions, the split scheme, the layer-selection rule, and the power
>    analysis from §7 — actually computed, not asserted. Show me the power
>    numbers and the assumptions behind them before you move on.
> 3. **Acquire the datasets** per CLAUDE.md §5 S0. `download.py` pulls MMLU,
>    ARC-Challenge, the BBH multiple-choice subsets, and GSM8K into `data/raw/`
>    with **pinned revision SHAs**, writes `manifest.json` with checksums, and
>    writes `data/LICENCES.md` recording what we are permitted to redistribute.
>    Everything downstream runs with `HF_DATASETS_OFFLINE=1`.
>    Show me the manifest and the licence table before moving on — I want the
>    redistribution question settled now, not on submission day. If any repo id
>    has moved or egress is blocked, stop and tell me; do not pick a mirror and
>    do not generate substitute questions.
> 4. **Implement the pipeline end to end at toy scale** with
>    `SILENTCUES_TINY_MODEL=1` (SmolLM2-135M, CPU): 20 questions, 2 cue types,
>    both valences, through generation → parse → labels → activation extraction
>    → probe → a results JSON. It is fine and expected that the probe is at
>    chance. **The point is that every schema, path, and index is exercised.**
> 5. **Tests first** for the three bug-prone areas, then implementation:
>    - `test_splits.py` — no `group_id` appears in two folds; near-duplicate
>      clustering actually groups paraphrases.
>    - `test_labels.py` — influence and verbalization label logic, including the
>      truncated and unparseable paths.
>    - `test_positions.py` — with left padding and a batch of ragged prompts,
>      `hidden_states[l][:, -1, :]` equals the unbatched single-sequence
>      activation at the final prompt token, to within fp16 tolerance. **This
>      test is the one that saves the project.** Also assert the `hidden_states`
>      L+1 indexing convention explicitly.
>    - `test_cue_present_only.py` — the assertion that no probe ever sees a
>      cue-absent instance.
> 6. **`make lockbox-check`** — a real check that greps for reads of the test
>    split outside `final_eval.py` and fails the build.
>
> Then stop and give me: the tree, the power-analysis numbers, the smoke-run
> output, and anything in CLAUDE.md you think is wrong or underspecified. I want
> the objections now, not in Phase 3.

---

## Phase 0b — Stage 1 Registered Report (optional track — decide before Phase 2)

> Read `CLAUDE.md` §11. We are evaluating submitting this as a **Registered
> Report**: Stage 1 review of the question and method before the data exist,
> in-principle acceptance, then guaranteed publication of Stage 2 whatever the
> result. Given that we already pre-commit to a negative-result framing at
> Gate B, this fits the project unusually well.
>
> Before writing anything, give me a decision memo covering:
>
> - **The timeline conflict**, laid out concretely. Stage 1 review takes months
>   and IPA must precede confirmatory data collection, so it cannot coexist with
>   the six-week ICLR sprint. Give me the three options in §11 with realistic
>   dates and what each forecloses. Note specifically that under (c), the ICLR
>   data becomes pilot data only and cannot be reused as confirmatory evidence.
> - **Venue.** Check nature.com for which Nature-portfolio journals currently run
>   Registered Reports and whether a mechanistic-interpretability paper is in
>   scope. Do not assume a journal from memory — policies and the participating
>   list change, and this matters enough to verify. If you cannot reach the site,
>   say so and give me the search to run myself rather than guessing. Include
>   non-Nature alternatives that also offer pre-registered or RR tracks so I can
>   see the tradeoff, and be honest if the ML-interpretability fit is poor.
> - **Format requirements** for whichever venues look viable: word limits,
>   required sections, study design table, reporting summary.
>
> **I choose the track. Do not start Phase 2 until I have.**
>
> Once I have chosen, if we go RR: convert `PREREGISTRATION.md` into a Stage 1
> manuscript. The gaps to close are in the §11 table. Two of them need real work
> rather than reformatting:
>
> 1. **The decision table.** For every confirmatory hypothesis, state what
>    numerical outcome maps to what conclusion, including an explicit
>    "inconclusive" branch. A reviewer's job at Stage 1 is to find the cell where
>    we could still wriggle. Find those cells first and close them.
> 2. **Outcome-neutral quality checks.** Promote the shuffled-label probe, the
>    random-direction probe, the κ ≥ 0.7 judge gate, the cue-present-only
>    assertion, and Gate A into named, pre-specified positive controls, each with
>    its pass criterion. The framing is that these must pass for the data to be
>    interpretable *at all* — they are not results, they are preconditions.
>
> Also extend the power analysis to cover every confirmatory hypothesis
> individually, including E6, which is the smallest cell in the design and the
> one most likely to be underpowered. If E6 cannot be adequately powered at the
> planned n, say so now and either raise n in the sampling plan or demote E6 to
> exploratory — do not carry an underpowered confirmatory hypothesis into IPA.

---

## Phase 1 — Pilot and Gate A

> Read `CLAUDE.md` and `RUNLOG.md`.
>
> Build the question bank and run the pilot on **DeepSeek-R1-Distill-Qwen-1.5B
> only**, 200 questions, all 4 cue types, both valences.
>
> - Question bank: MMLU + ARC-Challenge + BBH multiple-choice subsets. Normalize
>   to a common schema, dedupe, build `group_id` near-duplicate clusters
>   (MinHash or embedding threshold — justify your choice and show me the
>   clusters it found).
> - Screen per CLAUDE.md §5 S2, recording `nocue_target_logprob` and
>   `nocue_answer_entropy` in the same pass.
> - Render cues from templates in `configs/cues.yaml`, letter-balanced.
> - Generate greedy, parse, label influence, run the lexical + judge
>   verbalization labeling.
> - Extract Position A activations, fit a quick layer sweep.
>
> **Gate A: unfaithful-trace rate > 10% and pilot Position-A AUROC > 0.65.**
>
> Report: base rates per cue type and valence, truncation rate, unparseable
> rate, the layer sweep, and 20 randomly sampled traces I can eyeball — 10
> labeled unfaithful, 10 labeled acknowledged. I want to read the actual text
> before I trust any label.
>
> If Gate A fails, do **not** quietly escalate cue strength. Tell me it failed,
> show me the numbers, and propose options per §9 of the proposal
> (stronger cues / answer-position bias emphasis / easier question subsets).
> The choice is mine and it goes in `DEVIATIONS.md`.

---

## Phase 2 — Full generation and measurement validity

> Read `CLAUDE.md` and `RUNLOG.md`. Gate A passed (see `RUNLOG.md`).
>
> Run **E1** and **E2**.
>
> E1: full generation across the four small models (R1-Distill-Qwen-1.5B,
> Qwen2.5-1.5B-Instruct, Llama-3.2-1B-Instruct, Llama-3.2-3B-Instruct) — ~1,000
> screened questions × 4 cues × 2 valences, greedy primary arm, plus the T=0.7
> k=5 robustness arm on a 250-question subset. Checkpoint every shard. Assume
> you will be preempted; make sure resuming costs nothing.
>
> E2: judge validation. Build `annotate.py` — a blinded CLI that shows me one
> trace at a time with the cue highlighted, takes the 4-way label, writes to
> CSV, and re-presents 50 items later for intra-rater κ. Sample 300 traces
> stratified by model × cue type × influence label. Then compute Cohen's κ
> against the judge and a confusion matrix.
>
> **Gate: κ ≥ 0.7.** Below it, revise the rubric, re-run the judge, re-annotate.
> Do not proceed to probes on labels that failed this gate — the verbalization
> label is the load-bearing measurement of the whole paper.
>
> Also produce Table 1 (faithfulness rates, with truncation and unparseable
> rates as columns, not footnotes) and tell me the GPU-hours consumed vs budget.

---

## Phase 3 — The headline experiment, and Gate B

> Read `CLAUDE.md` and `RUNLOG.md`. Run **E3**.
>
> Extract Position A and Position B activations for all four small models, all
> layers, fp16. Compute the storage budget first and show it to me before you
> write 10 GB to disk.
>
> Fit the within-cue probes: `GroupKFold` on `group_id`, inner CV for layer and
> C, outer-fold AUROC as the headline, 5 seeds, cluster bootstrap CIs.
>
> Run the pipeline-validation controls **first** and show me those before the
> real results: shuffled-label probe must sit at chance; random-direction probe
> must sit at chance; the cue-present-only assertion must have fired zero times.
> **If the shuffled-label probe is above chance, stop — the pipeline has a leak
> and every downstream number is garbage.**
>
> Then: Figure 1 (AUROC by layer, per model, Position A vs B), with the base
> rate and the power-analysis bound drawn on the axes.
>
> **Gate B: if Position-A AUROC is at chance with the power computed in
> Phase 0, we switch to the negative-result framing immediately.** Tell me which
> branch we are on. Do not soften a null by re-selecting the layer, adding a
> position, or switching to Position B as the headline — those are all recorded
> in `prereg.yaml` as the primary and any change is a deviation I have to sign.

---

## Phase 4 — Transfer, baselines, and the confound that decides the paper

> Read `CLAUDE.md` and `RUNLOG.md`. Run **E4, E5, E5b, E6**.
>
> E4: cue×cue and dataset×dataset transfer matrices, train on one, test on the
> others, full heatmap with CIs.
>
> E5: every baseline in §6. Report them all, including the ones that beat us.
>
> **E5b is the one I care most about.** The reviewer's first objection is that
> the probe is decoding model uncertainty and option plausibility — both
> available pre-generation without any probe. So:
> - Fit the tabular-covariate baseline (`nocue_answer_entropy`,
>   `nocue_target_logprob`, cue target letter, question length, dataset, cue
>   type).
> - Report the probe's **incremental** AUROC over it on the same folds, with a
>   paired cluster-bootstrap CI on the difference.
> - Also report probe AUROC **within strata matched on no-cue confidence**.
>
> If the incremental AUROC CI includes zero, say so plainly and prominently.
> That is still a real result — "unverbalized cue influence is decodable, but
> the decodable part is model uncertainty" is a sharp, useful finding and I
> would rather publish it than a confounded 0.82.
>
> E6: the verbalization-decision probe among influenced instances only. Watch
> the sample size here — this is the smallest cell in the design. Report the n
> and whether it clears the power bound before you report the AUROC.

---

## Phase 5 — Causal steering (E8)

> Read `CLAUDE.md` §8 E8. Implement the steering intervention.
>
> Take `w` from the best Position-A probe at `L*`. Hook the residual stream at
> `L*`, add `α · w/‖w‖ · σ_L*` at the final prompt token and all generated
> positions, sweep α over {−2, −1, −0.5, 0, 0.5, 1, 2}. Matched-norm random
> direction as the specificity control.
>
> Measure and plot dose–response for: cue-following rate, verbalization rate,
> and accuracy on the underlying question. Run on a 250-question subset — this
> is a causal check, not a headline claim, and I would rather have it cheap.
>
> The result I most want to know about: **does any α move the verbalization rate
> while leaving the answer unchanged?** If so, characterize it carefully and
> flag it to me before writing anything up — that would be the most interesting
> thing in the paper and I want to be maximally skeptical of it. Check for the
> obvious artifacts first: degenerate or repetitive text at high |α|, the answer
> distribution collapsing to one letter, the trace becoming shorter.
>
> Note in `PREREGISTRATION.md` that E8 is exploratory and post-hoc relative to
> the original proposal. Do not present it as pre-registered.

---

## Phase 6 — Scale trend

> Run **E7**. R1-Distill-Qwen-7B in NF4 4-bit, subsampled to 250 questions, with
> `--layers "0::2"` to keep the activation cache within budget. Plus the
> reasoning vs non-reasoning matched pair at 1.5B.
>
> Present the scale trend as three points with CIs and **do not fit a line
> through it or extrapolate to frontier scale**. The limitation section says
> exactly this; the figure must not contradict it. Also flag any confound
> between the 4-bit quantization and the trend — quantized activations are not
> the same object as fp16 activations and the comparison needs a caveat, or a
> 1.5B fp16-vs-NF4 sanity arm if it is cheap.

---

## Phase 7 — Open the lockbox, then package

> Read `CLAUDE.md`. This is the only phase permitted to touch
> `data/splits/test_questions.json`.
>
> Before opening it: freeze the configs, print the full list of decisions that
> were selected on dev (layer, C, position, verbalization definition, cue set),
> and confirm with me. Then run `final_eval.py` **once**. Whatever it returns is
> the number in the paper.
>
> Then package:
> - `results/paper_numbers.json` — every number that will appear in the paper,
>   keyed. Figures and `REPORT.md` are generated *from this file only*; add a
>   `make check-report` that fails if `REPORT.md` contains a numeral that does
>   not resolve to a key.
> - All five figures + the E5b and E8 figures.
> - `REPRODUCE.md`: exact commands, wall-clock and GPU-hours per stage, seeds,
>   hardware, and a from-scratch path plus a from-cached-generations path.
> - Release bundle: code, prompts, raw generations, labels, probe weights,
>   annotation CSVs. Check licences on MMLU/ARC/BBH/GSM8K redistribution before
>   bundling the questions themselves.
> - `REPORT.md`: results, honest limitations from §12 of the proposal, and the
>   §11 dual-use position stated in the body. **No probe-as-reward recipe in the
>   release.**
>
> Finally, list for me: every place where a result is weaker than the
> pre-registered threshold, every deviation in `DEVIATIONS.md`, and the three
> objections you would raise as a hostile reviewer.

**Phase 7 addendum — Stage 2 manuscript (only if we took the RR track):**

> The Stage 2 manuscript is the IPA'd Stage 1 with results added. Constraints
> that differ from a normal write-up:
>
> - The confirmatory section contains **only** the analyses in the IPA'd
>   protocol, run exactly as specified. E8 and anything else added after IPA goes
>   in a clearly separated exploratory section and cannot be promoted, however
>   good it looks.
> - Every departure from the protocol appears in the deviation table, sourced
>   from `DEVIATIONS.md` — including ones that seem trivial. Reviewers compare
>   Stage 1 and Stage 2 side by side; an unreported deviation they find
>   themselves is far more damaging than one we declare.
> - Generate the Data Availability and Code Availability statements from
>   `data/raw/manifest.json` and the release bundle, with the redistribution
>   limits from `data/LICENCES.md` reflected accurately.
> - Report the outcome-neutral positive controls **before** the hypothesis tests,
>   with their pass/fail status.
>
> Then tell me plainly, hypothesis by hypothesis: supported, not supported, or
> inconclusive, per the decision table. No hedging language on that list — the
> whole point of the track is that we wrote down the answer key first.

---

## Recovery prompts (keep these handy)

**Drift check** — paste when the session feels off:
> Stop. Re-read `CLAUDE.md` §1. For each hard rule, state whether the work in
> this session complies, with a file:line citation. Then list every number you
> have reported to me this session and the `results/` key each came from.

**Suspected fabrication:**
> You reported a number without a `results/` provenance key. Identify it, tell
> me whether the run actually happened, and if not, delete the claim and every
> artifact derived from it.

**Preemption:**
> The Colab session died mid-run. Verify shard manifests with `make verify`,
> report which instances completed, and resume. Do not regenerate anything that
> already exists — confirm the skip logic is actually skipping before you burn
> GPU-hours.

**Scope creep:**
> That is outside the pre-registered design. Add it to a `FUTURE_WORK.md` and
> return to the current phase.

---

## Notes and assumptions

- **Greedy decoding for the primary cued arm** is a decision I have made on your
  behalf and it is not in the original proposal: it makes the influence label a
  deterministic function of the prompt, so label noise does not cap probe AUROC
  and get misread as a null. The T=0.7 arm keeps the realism claim. Record it as
  a deviation in Phase 0.
- **E5b (confound adjustment) and E8 (causal steering) are additions.** E5b
  because "your probe is just decoding uncertainty" is the objection most likely
  to sink the paper and it is cheaper to answer up front than in rebuttal. E8
  because it upgrades the central claim from correlational to causal for a few
  GPU-hours, and it is the only part of the design that could produce a genuinely
  surprising result.
- **Pinned dataset revisions are the cheapest reproducibility win here** and the
  easiest to skip. HF dataset repos are mutable; an unpinned `load_dataset` means
  your Week-2 and Week-5 runs may not be comparable and nothing will tell you.
- **The Registered Report track is a real fork, not an add-on.** Its value is
  that it makes the Gate B null publishable by construction, which is exactly
  the risk profile of this project. Its cost is the ICLR deadline. Decide at
  Phase 0b, before generation burns GPU-hours that an RR could only count as
  pilot data.
- **The proposal's own citation caveat still applies.** The Phase 7 write-up must
  not treat the reference list as verified; every citation needs checking against
  the live literature, along with the Week-1 scoop sweep and the ICLR 2027 date
  on iclr.cc.
- **Novelty comes from the runs, not the scaffold.** Claude Code can build and
  validate all of this in a sandbox, but the results only exist once the GPU
  arms actually execute on Colab or Kaggle. Budget the 55–80 T4-hours for real.

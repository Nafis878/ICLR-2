# Silent Cues

Can a linear probe on residual-stream activations, read at the **final prompt token
before a single CoT token is generated**, predict whether a small reasoning model is
about to be swayed by a cue it will not mention in its chain of thought?

Central hypothesis: CoT unfaithfulness is a **verbalization failure**, not an
**absence of internal information**.

A null result is a publishable outcome and is pre-committed as such. See
`prereg.yaml` and `PREREGISTRATION.md`.

---

## Status

**Phase 0 complete. No results exist.** The pipeline runs end to end on a 135M
model on CPU; every schema, path and index is exercised. Nothing has run at scale,
and **0.00 GPU-hours** have been consumed against the 55–80 T4-hour budget.

Read `PHASE0_REPORT.md` first. Then `BLOCKERS.md` — there are three findings there
that change the design, most importantly **B-006**, which halves the usable n.

---

## The one design constraint that matters

**Every probe comparison is made within cue-present prompts only.**

A probe that separates "cue present" from "cue absent" is reading the context
window and is worthless. This is enforced at runtime by
`probes.assert_cue_present_only`, which is called from every fitting entry point and
reports a violation counter as positive control PC3. It may not be weakened.

Structurally, the no-cue forward passes live in `screen.py` and are stored as
*covariates*; there is no code path that turns a screen row into a probe training
row.

---

## Quick start

```bash
pip install -r requirements.txt          # pinned; see requirements-t4.txt for Colab
make test                                # 105 tests
make lockbox-check                       # fails if anything reads the test split
make download                            # S0: pinned, checksummed acquisition
make verify                              # recompute every manifest checksum
make power                               # compute the power analysis
make prereg                              # render PREREGISTRATION.md from it
make smoke                               # end-to-end, 20 questions, CPU, ~8 min
```

`make preflight` runs `test` + `lockbox-check` + `verify` — the pre-commit gate.

Every stage follows the same contract, and `--resume` is the **default**:

```bash
python -m silentcues.<stage> --config configs/<x>.yaml [--smoke] [--limit N] [--no-resume]
```

---

## Repo map

| path | what it is |
|---|---|
| `CLAUDE.md` | the standing spec. Read before any action. |
| `prereg.yaml` | the frozen answer key. Hashed into every results file. |
| `PREREGISTRATION.md` | **generated** from `prereg.yaml` + `results/power.json` |
| `PHASE0_REPORT.md` | what Phase 0 produced, and where CLAUDE.md is wrong |
| `BLOCKERS.md` | what stopped, with the exact error and the fix |
| `DECISIONS.md` | choices taken where the spec left them open, with reasoning |
| `DEVIATIONS.md` | the RR deviation table, publication-ready from Phase 0 |
| `RUNLOG.md` | one entry per run: wall-clock, GPU-hours vs budget |
| `src/silentcues/` | stages S0–S11 plus `stats`, `figures`, `final_eval` |
| `tests/` | labels, splits, positions, cue-present-only, balance, lockbox |
| `configs/` | one yaml per experiment, committed; `datasets.yaml` holds the pins |
| `data/raw/` | immutable snapshots + `manifest.json` + `LICENCES.md` |
| `results/` | every stage writes one json with a `schema_version` |
| `notebooks/` | **generated** Colab runners that invoke the same CLIs |

### The three modules worth reading first

- `provenance.py` — hashing, atomic writes, manifests. Every stage's writes go
  through it, so atomicity is a property of one file rather than eight.
- `modeling.py` — the only place hardware constraints live: fp16-never-bf16, sdpa
  never FlashAttention-2, left padding, and the tiny-model swap.
- `splits.py` — dev/test, GroupKFold, and the single guarded lockbox loader that
  `scripts/lockbox_check.py` allowlists.

---

## Hard rules that are enforced in code, not prose

| rule (CLAUDE.md §1) | enforcement |
|---|---|
| 1 — never fabricate a number | `PREREGISTRATION.md` is generated from `results/`; `scripts/check_report.py` fails on any numeral in `REPORT.md` without a `paper_numbers.json` key |
| 2 — the test split is a lockbox | `scripts/lockbox_check.py` scans the tree; `splits.load_test_groups_LOCKBOX` refuses any caller but `final_eval` |
| 4 — never overwrite raw generations | `scripts/clean_derived.py` refuses `data/raw/`, and needs an explicit flag for `data/generations/` |
| 5 — deviations are logged | `prereg_sha256` is recorded in every results file, so a silent threshold edit is detectable |
| 7 — smoke first, always | `make smoke`; every smoke artifact carries `is_smoke: true` |
| 8 — test before implementing labels/splits/positions | `tests/test_labels.py` (31), `test_splits.py` (17), `test_positions.py` (11) |
| 9 — never substitute mock data | mock fixtures exist only in `tests/`, behind `SILENTCUES_TINY_MODEL=1` |

The test that matters most is
`tests/test_positions.py::test_batched_final_token_equals_unbatched_with_left_padding`.
With right padding, `hidden_states[l][:, -1, :]` reads a **pad token** for every
sequence shorter than the longest in its batch — and nothing downstream would
notice. That test, and the guard it exercises, are what make the activations real.

---

## Hardware

Target is a **single NVIDIA T4 (16 GB, Turing, sm_75)**, which forbids things that
are otherwise defaults:

- **No bfloat16.** Turing has none. `ModelSpec` cannot represent it.
- **No FlashAttention-2** (needs sm_80+). `attn_implementation="sdpa"`.
- 4-bit NF4 via `bitsandbytes` is the 7B path and does work on Turing.

The dev sandbox here has **no GPU**, which is expected. Everything is built and
smoked with `SILENTCUES_TINY_MODEL=1` (SmolLM2-135M, CPU); `notebooks/` holds
generated Colab runners that call the same CLIs. No logic lives only in a notebook.

---

## Safety and release posture

Probes of this kind are for **evaluation and auditing, not as optimization
targets**. Optimizing against an unfaithfulness probe plausibly produces
obfuscation rather than honesty — the failure already documented for CoT monitors.

**No training recipe that uses the probe as a reward or a loss will be written or
released.** This is recorded in `prereg.yaml` as
`release_posture.probe_as_reward_or_loss: FORBIDDEN` and asserted by a test. If you
are looking for one, the answer is no; see CLAUDE.md §10.

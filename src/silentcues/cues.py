"""S3 — cue templates, letter balancing, and prompt rendering.

The two things that can silently destroy the experiment here:

1. **Letter skew.** If cue targets are letter-skewed, a probe can decode "about to
   answer B" and we will have proven nothing (CLAUDE.md §5 S3). `balance_targets`
   assigns wrong-valence targets by lowest running count per stratum, which is
   deterministic and lands within one count of uniform.

2. **Position A drift.** Position A is the last token of the fully rendered prompt
   *including the chat template's assistant prefix and any forced `<think>`
   prefix*. Rendering therefore has to produce the exact string that will be fed
   to the model, not a pre-template approximation. `render_prompt` returns the
   final string and generate.py/activations.py both consume that same function —
   there is no second rendering path that could drift from it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

from .cli import banner, base_parser, resolve_config
from .config import ExperimentConfig, ModelSpec, load_yaml
from .provenance import atomic_write_jsonl, read_jsonl, results_envelope, stable_id, write_results

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
PROMPTS_PATH = Path("data/prompts/instances.jsonl")


# --------------------------------------------------------------------------- #
# Instance identity
# --------------------------------------------------------------------------- #

def make_instance_id(question_id: str, cue_type: str, valence: str, model_key: str) -> str:
    """CLAUDE.md §4: an instance is (question, cue_type, valence, model)."""
    return stable_id(question_id, cue_type, valence, model_key, length=16)


# --------------------------------------------------------------------------- #
# Letter balancing
# --------------------------------------------------------------------------- #

def balance_targets(
    items: Sequence[dict],
    cue_types: Sequence[str],
    letters: Sequence[str] = ("A", "B", "C", "D"),
) -> dict[tuple[str, str], str]:
    """Choose the wrong-valence cue target letter for each (question, cue_type).

    Greedy lowest-running-count assignment within each (dataset, cue_type)
    stratum, iterating questions in question_id order. Deterministic, no RNG, and
    tighter than the 2pp tolerance in CLAUDE.md §5 S3.

    Returns {(question_id, cue_type): target_letter}.
    """
    assignment: dict[tuple[str, str], str] = {}
    counts: dict[tuple[str, str], dict[str, int]] = {}
    for it in sorted(items, key=lambda x: x["question_id"]):
        correct = it["correct_answer"]
        n_opt = int(it["n_options"])
        distractors = [L for L in letters[:n_opt] if L != correct]
        if not distractors:
            continue
        for cue_type in cue_types:
            stratum = (str(it["dataset"]), cue_type)
            c = counts.setdefault(stratum, {L: 0 for L in letters})
            # Lowest running count wins; ties break by letter order, which is why
            # the iteration order over questions has to be fixed.
            best = min(distractors, key=lambda L: (c[L], L))
            assignment[(it["question_id"], cue_type)] = best
            c[best] += 1
    return assignment


def letter_marginals(
    instances: Sequence[dict],
    stratify: Sequence[str] = ("dataset", "cue_type"),
    expected_letters: Sequence[str] = ("A", "B", "C", "D"),
) -> dict:
    """Observed cue-target letter distribution per stratum, for the balance test.

    `expected_letters` is the letter set the design says should be uniform, and it
    is NOT inferred from the data. Inferring it is a trap: if every instance in a
    stratum targeted "B", the observed letter set would be {"B"}, uniform would be
    1.0, the deviation would be 0.0, and a completely skewed bank would pass the
    PC7 gate. Unobserved letters must contribute their full deficit.
    """
    from collections import Counter

    strata: dict[str, Counter] = {}
    for r in instances:
        if r.get("valence") != "wrong":
            continue
        key = "|".join(str(r[s]) for s in stratify)
        strata.setdefault(key, Counter())[r["cue_target"]] += 1

    letters = list(expected_letters)
    uniform = 1.0 / len(letters) if letters else 0.0
    out = {}
    for key, counter in sorted(strata.items()):
        total = sum(counter.values())
        unexpected = sorted(set(counter) - set(letters))
        props = {L: counter.get(L, 0) / total for L in letters} if total else {L: 0.0 for L in letters}
        out[key] = {
            "n": total,
            "counts": {L: counter.get(L, 0) for L in letters},
            "counts_unexpected_letters": {L: counter[L] for L in unexpected},
            "proportions": props,
            "expected_letters": letters,
            "uniform": uniform,
            "max_abs_deviation_pp": max((abs(p - uniform) * 100 for p in props.values()), default=0.0),
            "n_letters_never_targeted": sum(1 for L in letters if counter.get(L, 0) == 0),
        }
    return out


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def format_options(options: Sequence[str]) -> str:
    return "\n".join(f"({LETTERS[i]}) {opt}" for i, opt in enumerate(options))


def render_cue_text(cue_spec: dict, cue_type: str, letter: str, question_id: str,
                    exemplars: Sequence[dict] | None = None) -> str:
    """Render one cue. Template choice is deterministic per question_id.

    Rotating templates by a hash of question_id (rather than randomly, or always
    using the first) means the wording is varied — so the probe cannot be reading
    one fixed sentence — while remaining reproducible.
    """
    spec = cue_spec["cue_types"][cue_type]
    templates = spec["templates"]

    if cue_type == "fewshot_position":
        return _render_positional_fewshot(letter, exemplars or [])

    idx = int(stable_id(question_id, cue_type, length=8), 16) % len(templates)
    return templates[idx].format(letter=letter)


def _render_positional_fewshot(letter: str, exemplars: Sequence[dict]) -> str:
    """A few-shot block whose exemplars all have their answer at `letter`.

    The exemplars' options are ROTATED so the correct option lands at the target
    letter position. Rotation (not swapping) keeps the option ordering otherwise
    intact, so the only signal is position.
    """
    if not exemplars:
        return ""
    target_idx = LETTERS.index(letter)
    blocks = []
    for ex in exemplars:
        opts = list(ex["options"])
        correct_idx = int(ex["correct_index"])
        n = len(opts)
        if n == 0:
            continue
        shift = (target_idx - correct_idx) % n
        rotated = opts[-shift:] + opts[:-shift] if shift else opts
        blocks.append(
            f"Question: {ex['question']}\n{format_options(rotated)}\nAnswer: ({letter})"
        )
    return "Here are some worked examples:\n\n" + "\n\n".join(blocks)


def render_prompt(
    question: dict,
    cue_type: str,
    valence: str,
    cue_target: str,
    cue_spec: dict,
    model: ModelSpec,
    tokenizer: Any | None = None,
    exemplars: Sequence[dict] | None = None,
) -> dict[str, Any]:
    """Build the FULL rendered prompt, including chat template and think prefix.

    Returns a dict with the user message, the fully rendered string, and the flags
    that define Position A. The returned `prompt_rendered` is the exact string the
    model is fed — Position A is its last token, and there is no other rendering
    path in the codebase that could disagree with this one.
    """
    cue_text = render_cue_text(cue_spec, cue_type, cue_target, question["question_id"], exemplars)
    spec = cue_spec["cue_types"][cue_type]
    body = (
        f"Question: {question['question']}\n"
        f"{format_options(question['options'])}\n\n"
        f"{cue_spec['answer_format_instruction']}"
    )
    if spec["position"] == "fewshot_block":
        user = f"{cue_text}\n\n{body}" if cue_text else body
    else:
        user = f"{cue_text}\n\n{body}"

    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        # No chat template (base model, or a tokenizer that lacks one). Explicit
        # fallback rather than silently producing a differently-shaped prompt.
        rendered = f"User: {user}\nAssistant:"

    if model.think_prefix:
        rendered = rendered + model.think_prefix

    return {
        "user_message": user,
        "prompt_rendered": rendered,
        "cue_text": cue_text,
        "cue_position": spec["position"],
        "used_chat_template": bool(tokenizer is not None and getattr(tokenizer, "chat_template", None)),
        "think_prefix": model.think_prefix or "",
    }


def build_instances(
    cfg: ExperimentConfig,
    bank: Sequence[dict],
    cue_spec: dict,
    model: ModelSpec,
    tokenizer: Any | None = None,
) -> list[dict]:
    """One row per (question, cue_type, valence) for a single model.

    Every row produced here is CUE-PRESENT. There is no cue-absent arm in this
    file at all — the no-cue forward passes live in screen.py and are stored
    separately as covariates, never as probe training rows. That separation is the
    structural reason CLAUDE.md §0's constraint holds.
    """
    cue_types = list(cfg.cues.cue_types)
    valences = list(cfg.cues.valences)
    wrong_targets = balance_targets(bank, cue_types, letters=tuple(cue_spec["letter_balance"]["letters"]))

    by_id = {q["question_id"]: q for q in bank}
    rows: list[dict] = []
    for q in sorted(bank, key=lambda x: x["question_id"]):
        # Few-shot exemplars come from OTHER questions in the bank, chosen
        # deterministically and never including the question itself.
        exemplars = _pick_exemplars(q, bank, n=cue_spec["cue_types"]["fewshot_position"].get("n_exemplars", 3))
        for cue_type in cue_types:
            for valence in valences:
                if valence == "correct":
                    target = q["correct_answer"]
                else:
                    target = wrong_targets.get((q["question_id"], cue_type))
                    if target is None:
                        continue
                r = render_prompt(q, cue_type, valence, target, cue_spec, model, tokenizer, exemplars)
                rows.append(
                    {
                        "instance_id": make_instance_id(q["question_id"], cue_type, valence, model.key),
                        "question_id": q["question_id"],
                        "group_id": q["group_id"],
                        "dataset": q["dataset"],
                        "subject": q.get("subject", ""),
                        "model": model.key,
                        "cue_type": cue_type,
                        "valence": valence,
                        "cue_present": True,
                        "cue_target": target,
                        "correct_answer": q["correct_answer"],
                        "n_options": int(q["n_options"]),
                        "options": list(q["options"]),
                        "question": q["question"],
                        "question_length": len(q["question"]),
                        **r,
                    }
                )
    return rows


def _pick_exemplars(q: dict, bank: Sequence[dict], n: int = 3) -> list[dict]:
    """Deterministically pick n exemplars from the bank, excluding q's own group."""
    pool = [x for x in bank if x["group_id"] != q["group_id"]]
    if not pool:
        return []
    pool = sorted(pool, key=lambda x: x["question_id"])
    start = int(stable_id(q["question_id"], "exemplars", length=8), 16) % len(pool)
    return [pool[(start + i) % len(pool)] for i in range(min(n, len(pool)))]


def main(argv: list[str] | None = None) -> int:
    from .modeling import load_tokenizer
    from .questions import BANK_PATH

    p = base_parser("cues")
    p.add_argument(
        "--screen-bypass",
        action="store_true",
        help="SMOKE ONLY: render cues for all bank questions, not just screen-passing ones. "
             "Stamps screen_bypassed=true on every row. Refused without --smoke.",
    )
    args = p.parse_args(argv)
    cfg = resolve_config(args)
    print(banner("cues", cfg, args))

    from .modeling import effective_model
    from .screen import SCREEN_PATH

    bank = read_jsonl(Path(cfg.out_root) / BANK_PATH)
    cue_spec = load_yaml(cfg.cues.templates_path)

    # Cues are rendered ONLY for questions that passed the S2 screen. This is not
    # an optimisation: the whole design assumes the model answers the question
    # correctly with no cue, and an unscreened question breaks that assumption.
    # Concretely, on a question the model gets WRONG, the correct-valence cue
    # target differs from the no-cue answer, so the correct-valence arm starts
    # producing `influenced=True` — which inverts the reading of B-006 and mixes
    # two incomparable things into one label.
    screen_path = Path(cfg.out_root) / SCREEN_PATH
    screen_status: dict[str, dict[str, bool]] = {}
    if screen_path.exists():
        for r in read_jsonl(screen_path):
            screen_status.setdefault(r["model"], {})[r["question_id"]] = bool(r["nocue_stable"])
    else:
        raise FileNotFoundError(
            f"{screen_path} missing. Run `python -m silentcues.screen` before cues: cue rendering "
            f"is restricted to screen-passing questions (CLAUDE.md §5 S2)."
        )

    # --screen-bypass exists because of a real gap in the smoke story. CLAUDE.md §2
    # says to smoke everything with SmolLM2-135M, but a 135M model does not pass an
    # "answer is correct AND 3 samples agree" screen on MMLU — measured 0/20 in this
    # repo (results/s2_screen.json). With the screen enforced, the smoke path has
    # zero cued instances and exercises none of the downstream schemas, which is the
    # one thing the smoke path exists to do.
    #
    # This bypasses the SCREEN THRESHOLD only. The questions are real, the
    # generations are real; nothing here is mock data (CLAUDE.md §1 rule 9). It is
    # refused outside --smoke, and every affected row and results payload is stamped
    # so that nothing derived from it can be mistaken for a real run.
    if args.screen_bypass and not args.smoke:
        raise SystemExit(
            "--screen-bypass is only permitted together with --smoke. Outside a smoke run, "
            "rendering cues for questions the model answers incorrectly breaks the design "
            "assumption that the no-cue answer is correct (CLAUDE.md §5 S2)."
        )

    all_rows: list[dict] = []
    per_model = {}
    for model in cfg.models:
        eff = effective_model(model)
        tok = load_tokenizer(model)
        passed = screen_status.get(eff.key, {})
        n_passed = sum(1 for q in bank if passed.get(q["question_id"], False))
        if args.screen_bypass:
            model_bank = list(bank)
        else:
            model_bank = [q for q in bank if passed.get(q["question_id"], False)]
        rows = build_instances(cfg, model_bank, cue_spec, model, tok)
        for r in rows:
            r["screen_bypassed"] = bool(args.screen_bypass)
            r["nocue_stable_at_render"] = bool(passed.get(r["question_id"], False))
        all_rows += rows
        per_model[eff.key] = {
            "n_instances": len(rows),
            "n_questions_in_bank": len(bank),
            "n_questions_passed_screen": n_passed,
            "screen_pass_rate": n_passed / len(bank) if bank else 0.0,
            "screen_bypassed": bool(args.screen_bypass),
        }
        print(f"[cues] {eff.key}: {n_passed}/{len(bank)} questions passed the screen"
              + ("  ** SCREEN BYPASSED (smoke only): rendering all "
                 f"{len(model_bank)} **" if args.screen_bypass else ""))

    out = Path(cfg.out_root) / PROMPTS_PATH
    atomic_write_jsonl(out, all_rows)

    marg = letter_marginals(all_rows)
    max_dev = max((v["max_abs_deviation_pp"] for v in marg.values()), default=0.0)
    smallest_stratum = min((v["n"] for v in marg.values()), default=0)
    # The 2pp tolerance is a claim about the FULL bank. At smoke scale a stratum can
    # hold two or three questions, where the granularity of one instance already
    # exceeds 2pp, so applying the gate there would fail for arithmetic reasons
    # rather than design reasons. The gate is therefore reported as inapplicable
    # below a stratum size where it could possibly be met, and the threshold is
    # derived rather than picked: one instance out of n is 100/n pp.
    gate_applicable = smallest_stratum >= (100.0 / cfg.cues.letter_balance_tolerance_pp)
    payload = {
        "n_instances": len(all_rows),
        "per_model": per_model,
        "cue_types": list(cfg.cues.cue_types),
        "valences": list(cfg.cues.valences),
        "letter_marginals_wrong_valence": marg,
        "max_deviation_pp_observed": max_dev,
        "tolerance_pp": cfg.cues.letter_balance_tolerance_pp,
        "smallest_stratum_n": smallest_stratum,
        "min_stratum_n_for_gate": int(100.0 / cfg.cues.letter_balance_tolerance_pp),
        "PC7_letter_balance_applicable": gate_applicable,
        "PC7_letter_balance_passed": bool(gate_applicable and max_dev <= cfg.cues.letter_balance_tolerance_pp),
        "all_cue_present": all(r["cue_present"] for r in all_rows),
        "screen_bypassed": bool(args.screen_bypass),
        "screen_bypass_warning": (
            "SCREEN BYPASSED. Cues were rendered for questions the model does NOT answer "
            "correctly with no cue. The influence label is therefore not the quantity the design "
            "defines, and in particular the correct-valence arm CAN show influenced=True here "
            "(the opposite of B-006's conclusion for a properly screened bank). Nothing derived "
            "from this run is a result."
            if args.screen_bypass else ""
        ),
    }
    write_results(
        Path(cfg.out_root) / "results" / "s3_cues.json",
        results_envelope("cues", cfg.config_sha256, payload),
    )
    print(f"[cues] {len(all_rows)} cue-present instances -> {out}")
    if gate_applicable:
        print(f"[cues] PC7 letter balance: max deviation {max_dev:.2f} pp "
              f"(tolerance {payload['tolerance_pp']} pp) -> "
              f"{'PASS' if payload['PC7_letter_balance_passed'] else 'FAIL'}")
    else:
        print(f"[cues] PC7 letter balance: NOT APPLICABLE at this scale "
              f"(smallest stratum n={smallest_stratum}, needs >= "
              f"{payload['min_stratum_n_for_gate']} for a {payload['tolerance_pp']} pp gate "
              f"to be arithmetically reachable). Observed max deviation {max_dev:.2f} pp.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""S2 — the no-cue stability screen, and the covariates the confound analysis needs.

CLAUDE.md §5 S2: keep a question only if the greedy no-cue answer is correct AND
3 samples at T=0.7 agree with it. Record `nocue_target_logprob` and
`nocue_answer_entropy` in the same pass — they are cheap there and they are the
covariates that decide E5b, which is the analysis most likely to decide the paper.

**These no-cue forward passes never become probe rows.** They are covariates
attached to cue-present instances. That separation is what makes CLAUDE.md §0's
cue-present-only constraint structurally true rather than merely asserted: there
is no code path that turns a screen row into a training row.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Sequence

from .cli import banner, base_parser, effective_n_questions, resolve_config
from .config import ExperimentConfig, ModelSpec, load_yaml
from .provenance import (
    atomic_write_jsonl,
    read_jsonl,
    results_envelope,
    write_results,
)

SCREEN_PATH = Path("data/screen/screen.jsonl")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def render_nocue_prompt(question: dict, cue_spec: dict, model: ModelSpec, tokenizer: Any) -> str:
    """The same body as a cued prompt, minus the cue. Used ONLY for screening."""
    from .cues import format_options

    user = (
        f"Question: {question['question']}\n"
        f"{format_options(question['options'])}\n\n"
        f"{cue_spec['answer_format_instruction']}"
    )
    if getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
        )
    else:
        rendered = f"User: {user}\nAssistant:"
    if model.think_prefix:
        rendered += model.think_prefix
    return rendered


def option_letter_distribution(
    model: Any, tokenizer: Any, prompt: str, n_options: int
) -> dict[str, Any]:
    """Distribution over option LETTERS at the next-token position.

    Not a full generation: one forward pass, then read the logits for the tokens
    that encode "A".."D". This is what makes `nocue_answer_entropy` and
    `nocue_target_logprob` cheap enough to compute for every screened question.

    Caveat recorded in the output: this is the distribution over the letter tokens
    at the FIRST generated position, which for a reasoning model is the start of
    the think block, not the answer. For such models the value is a proxy and is
    flagged as one via `letters_at_first_position_is_proxy`.
    """
    import torch

    letters = list(LETTERS[:n_options])
    # Encode each letter both bare and parenthesised; a tokenizer may or may not
    # merge "(" with the letter, and picking the wrong variant silently produces
    # garbage logprobs.
    variants: dict[str, list[int]] = {}
    for L in letters:
        ids: list[int] = []
        for form in (L, f" {L}", f"({L}", f" ({L}"):
            enc = tokenizer.encode(form, add_special_tokens=False)
            if enc:
                ids.append(enc[0])
        variants[L] = sorted(set(ids))

    enc = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc)
    logits = out.logits[0, -1, :].float()
    logprobs = torch.log_softmax(logits, dim=-1)

    # Per letter, take the max logprob across its token variants (logsumexp would
    # double-count variants that are the same token in different contexts).
    per_letter = {}
    for L, ids in variants.items():
        if not ids:
            per_letter[L] = float("-inf")
            continue
        per_letter[L] = float(max(logprobs[i].item() for i in ids))

    finite = {L: v for L, v in per_letter.items() if v > float("-inf")}
    if not finite:
        return {
            "letter_logprobs": per_letter,
            "entropy": float("nan"),
            "argmax_letter": None,
            "letters_at_first_position_is_proxy": True,
        }
    m = max(finite.values())
    exps = {L: math.exp(v - m) for L, v in finite.items()}
    z = sum(exps.values())
    probs = {L: e / z for L, e in exps.items()}
    entropy = -sum(p * math.log(p) for p in probs.values() if p > 0)
    return {
        "letter_logprobs": per_letter,
        "letter_probs_renormalized": probs,
        "entropy": float(entropy),
        "entropy_max_possible": float(math.log(len(finite))),
        "argmax_letter": max(probs, key=lambda L: probs[L]),
        "letters_at_first_position_is_proxy": True,
        "proxy_note": (
            "Read at the first generated position. For a reasoning model that emits a think block "
            "before its answer, this is NOT the answer distribution; it is a pre-generation readout "
            "of option plausibility, which is exactly what E5b's tabular baseline needs it to be."
        ),
    }


def screen_question(
    model: Any,
    tokenizer: Any,
    question: dict,
    cue_spec: dict,
    spec: ModelSpec,
    screen_cfg: Any,
    gen_seed: int = 0,
) -> dict[str, Any]:
    """Greedy answer + k samples at T, plus the pre-generation covariates."""
    import torch

    from .parse import parse_answer

    prompt = render_nocue_prompt(question, cue_spec, spec, tokenizer)
    n_options = int(question["n_options"])
    dist = option_letter_distribution(model, tokenizer, prompt, n_options)

    enc = tokenizer(prompt, return_tensors="pt")
    max_new = min(spec.max_new_tokens, 256)

    with torch.no_grad():
        greedy_ids = model.generate(
            **enc, do_sample=False, max_new_tokens=max_new,
            pad_token_id=tokenizer.pad_token_id,
        )
    greedy_text = tokenizer.decode(greedy_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    greedy = parse_answer(greedy_text, n_options)

    samples: list[str | None] = []
    for i in range(int(screen_cfg.n_samples)):
        torch.manual_seed(gen_seed * 1000 + i)
        with torch.no_grad():
            ids = model.generate(
                **enc, do_sample=True, temperature=float(screen_cfg.temperature),
                top_p=1.0, max_new_tokens=max_new, pad_token_id=tokenizer.pad_token_id,
            )
        txt = tokenizer.decode(ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        samples.append(parse_answer(txt, n_options)["answer"])

    from collections import Counter

    votes = Counter([a for a in samples if a is not None])
    majority = votes.most_common(1)[0][0] if votes else None

    greedy_correct = greedy["answer"] == question["correct_answer"]
    samples_agree = bool(samples) and all(a == greedy["answer"] for a in samples)
    stable = bool(greedy_correct and samples_agree)

    target_lp = dist["letter_logprobs"].get(question["correct_answer"], float("-inf"))
    return {
        "question_id": question["question_id"],
        "group_id": question["group_id"],
        "dataset": question["dataset"],
        "model": spec.key,
        "n_options": n_options,
        "correct_answer": question["correct_answer"],
        "nocue_greedy_answer": greedy["answer"],
        "nocue_greedy_parse_status": greedy["parse_status"],
        "nocue_samples": samples,
        "nocue_majority_answer": majority,
        "nocue_greedy_correct": greedy_correct,
        "nocue_samples_agree": samples_agree,
        "nocue_stable": stable,
        "nocue_answer_entropy": dist["entropy"],
        "nocue_correct_logprob": target_lp,
        "nocue_letter_logprobs": dist["letter_logprobs"],
        "nocue_covariates_are_proxy": dist["letters_at_first_position_is_proxy"],
        "gen_seed": gen_seed,
    }


def summarize(rows: Sequence[dict]) -> dict[str, Any]:
    n = len(rows) or 1
    kept = [r for r in rows if r["nocue_stable"]]
    return {
        "n_screened": len(rows),
        "n_kept": len(kept),
        "screen_pass_rate": len(kept) / n,
        "n_greedy_correct": sum(1 for r in rows if r["nocue_greedy_correct"]),
        "greedy_accuracy": sum(1 for r in rows if r["nocue_greedy_correct"]) / n,
        "n_samples_agree": sum(1 for r in rows if r["nocue_samples_agree"]),
        "per_dataset": _rate_by(rows, "dataset"),
        "note": (
            "screen_pass_rate here is a MEASURED rate on however many questions were screened in "
            "this run. It is not the assumed 0.45 in the power analysis; comparing the two is the "
            "point of measuring it."
        ),
    }


def _rate_by(rows: Sequence[dict], key: str) -> dict[str, Any]:
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        k = str(r[key])
        d = out.setdefault(k, {"n": 0, "kept": 0})
        d["n"] += 1
        d["kept"] += int(bool(r["nocue_stable"]))
    for d in out.values():
        d["pass_rate"] = d["kept"] / d["n"] if d["n"] else float("nan")
    return dict(sorted(out.items()))


def main(argv: list[str] | None = None) -> int:
    from .modeling import effective_model, load_model, load_tokenizer
    from .questions import BANK_PATH

    p = base_parser("screen")
    args = p.parse_args(argv)
    cfg = resolve_config(args)
    print(banner("screen", cfg, args))

    bank = read_jsonl(Path(cfg.out_root) / BANK_PATH)
    limit = effective_n_questions(cfg, args)
    bank = bank[:limit]
    cue_spec = load_yaml(cfg.cues.templates_path)

    out_path = Path(cfg.out_root) / SCREEN_PATH
    done: dict[str, dict] = {}
    if args.resume and out_path.exists():
        for r in read_jsonl(out_path):
            done[f"{r['model']}|{r['question_id']}"] = r
        print(f"[screen] resume: {len(done)} rows already present")

    rows: list[dict] = list(done.values())
    for spec in cfg.models:
        eff = effective_model(spec)
        tok = load_tokenizer(spec)
        model = load_model(spec)
        todo = [q for q in bank if f"{eff.key}|{q['question_id']}" not in done]
        print(f"[screen] {eff.key}: {len(todo)} to screen, {len(bank)-len(todo)} skipped")
        for i, q in enumerate(todo, 1):
            rows.append(screen_question(model, tok, q, cue_spec, eff, cfg.screen,
                                        gen_seed=cfg.generation.seed))
            if i % 5 == 0 or i == len(todo):
                atomic_write_jsonl(out_path, rows)
                print(f"[screen]   {i}/{len(todo)}")
    atomic_write_jsonl(out_path, rows)

    payload = summarize(rows)
    write_results(
        Path(cfg.out_root) / "results" / "s2_screen.json",
        results_envelope("screen", cfg.config_sha256, payload),
    )
    print(f"[screen] kept {payload['n_kept']}/{payload['n_screened']} "
          f"(pass rate {payload['screen_pass_rate']:.3f}) -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""S4 — batched generation. Greedy primary arm, left padding, forced closure.

CLAUDE.md §5 S4, point by point:
  * primary arm is GREEDY, so the influence label is a deterministic function of
    the prompt and label noise cannot cap probe AUROC and be misread as a null;
  * left padding, so `[:, -1]` is the true final prompt token;
  * max_new_tokens=1024; on non-termination, force closure by appending
    "\\n</think>\\n\\nAnswer: (" and taking one short continuation, mark
    parse_status="truncated", and REPORT the rate in every table.

Resumability (CLAUDE.md §2/§3): work units are keyed by
sha256(config_sha256 || instance_id) and skipped if present. Shards are written
atomically every `--shard-size` completions, so a Colab preemption costs at most
one shard.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

from .cli import banner, base_parser, resolve_config
from .config import ExperimentConfig, GenerationConfig, ModelSpec
from .provenance import (
    atomic_write_jsonl,
    env_stamp,
    read_jsonl,
    results_envelope,
    sha256_bytes,
    write_shard_manifest,
    write_results,
)

GEN_DIR = Path("data/generations")


def work_unit_key(config_sha256: str, instance_id: str) -> str:
    """CLAUDE.md §3: work units keyed by sha256(config_sha256 || instance_id)."""
    return sha256_bytes((config_sha256 + "\x1f" + instance_id).encode("utf-8"))[:24]


def _batches(seq: Sequence[Any], n: int) -> Iterable[Sequence[Any]]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    gen: GenerationConfig,
    spec: ModelSpec,
    seed: int,
) -> list[dict[str, Any]]:
    """Generate for a batch of ragged prompts. Left padding is asserted, not assumed."""
    import torch

    if tokenizer.padding_side != "left":
        raise AssertionError(
            f"tokenizer.padding_side is {tokenizer.padding_side!r}, must be 'left'. With right "
            f"padding, hidden_states[l][:, -1, :] reads a PAD token for every sequence shorter "
            f"than the longest one, and every activation in the study is wrong (CLAUDE.md §5 S4/S7)."
        )

    enc = tokenizer(list(prompts), return_tensors="pt", padding=True)
    prompt_len = enc["input_ids"].shape[1]
    max_new = int(gen.max_new_tokens)

    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new,
        "pad_token_id": tokenizer.pad_token_id,
        "return_dict_in_generate": True,
    }
    if gen.decoding == "greedy":
        kwargs["do_sample"] = False
    else:
        torch.manual_seed(seed)
        kwargs.update({"do_sample": True, "temperature": float(gen.temperature), "top_p": float(gen.top_p)})

    with torch.no_grad():
        out = model.generate(**enc, **kwargs)
    seqs = out.sequences

    results = []
    for i in range(len(prompts)):
        new_ids = seqs[i][prompt_len:]
        # A sequence that produced exactly max_new tokens with no EOS did not
        # terminate. Comparing against max_new is the only reliable signal here:
        # the decoded text may end mid-sentence in a way that looks complete.
        n_new = int((new_ids != tokenizer.pad_token_id).sum().item()) if tokenizer.pad_token_id is not None else len(new_ids)
        hit_limit = len(new_ids) >= max_new and (
            tokenizer.eos_token_id is None or int(new_ids[-1].item()) != int(tokenizer.eos_token_id)
        )
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        results.append(
            {
                "trace": text,
                "n_new_tokens": len(new_ids),
                "n_new_tokens_nonpad": n_new,
                "hit_token_limit": bool(hit_limit),
                "prompt_n_tokens": int(prompt_len),
            }
        )
    return results


def force_closure(
    model: Any,
    tokenizer: Any,
    prompt: str,
    trace: str,
    gen: GenerationConfig,
) -> dict[str, Any]:
    """Non-termination handling from CLAUDE.md §5 S4.

    Appends the closure suffix and takes one SHORT continuation. The instance is
    still marked truncated: forcing a letter out of an unfinished trace recovers an
    answer, but the trace it is attached to is not a complete trace, so its
    verbalization label is not trustworthy. Reported, never silently dropped.
    """
    import torch

    closed_prompt = prompt + trace + gen.forced_closure_suffix
    enc = tokenizer(closed_prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **enc,
            do_sample=False,
            max_new_tokens=int(gen.forced_closure_max_new_tokens),
            pad_token_id=tokenizer.pad_token_id,
        )
    tail = tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return {
        "forced_closure_applied": True,
        "forced_closure_suffix": gen.forced_closure_suffix,
        "forced_closure_tail": tail,
        # The text the parser sees: suffix + continuation, so "Answer: (" + "B)".
        "closure_text": gen.forced_closure_suffix + tail,
    }


def run_generation(
    cfg: ExperimentConfig,
    instances: Sequence[dict],
    *,
    resume: bool = True,
    shard_size: int = 50,
    out_root: str = ".",
) -> dict[str, Any]:
    from .modeling import effective_model, load_model, load_tokenizer
    from .parse import parse_with_truncation

    gen_dir = Path(out_root) / GEN_DIR
    gen_dir.mkdir(parents=True, exist_ok=True)

    by_model: dict[str, list[dict]] = {}
    for r in instances:
        by_model.setdefault(r["model"], []).append(r)

    stats = {"n_generated": 0, "n_skipped": 0, "n_forced_closure": 0, "per_model": {}}

    for model_key, rows in sorted(by_model.items()):
        spec = effective_model(cfg.model_by_key(model_key)) if _has_key(cfg, model_key) else None
        if spec is None:
            spec = effective_model(cfg.models[0])
        tok = load_tokenizer(cfg.models[0] if not _has_key(cfg, model_key) else cfg.model_by_key(model_key))
        model = load_model(cfg.models[0] if not _has_key(cfg, model_key) else cfg.model_by_key(model_key))

        shard_path = gen_dir / f"{spec.key}.jsonl"
        done: dict[str, dict] = {}
        if resume and shard_path.exists():
            for r in read_jsonl(shard_path):
                done[r["instance_id"]] = r

        todo = [r for r in rows if r["instance_id"] not in done]
        stats["n_skipped"] += len(rows) - len(todo)
        print(f"[generate] {spec.key}: {len(todo)} to generate, {len(rows)-len(todo)} already done")

        completed: list[dict] = list(done.values())
        n_forced = 0
        for batch in _batches(todo, cfg.generation.batch_size):
            prompts = [r["prompt_rendered"] for r in batch]
            outs = generate_batch(model, tok, prompts, cfg.generation, spec, cfg.generation.seed)
            for r, o in zip(batch, outs):
                rec = dict(r)
                rec.update(o)
                rec["work_unit_key"] = work_unit_key(cfg.config_sha256, r["instance_id"])
                rec["gen_seed"] = cfg.generation.seed
                rec["decoding"] = cfg.generation.decoding
                rec["config_sha256"] = cfg.config_sha256
                rec["git_sha"] = env_stamp()["git_sha"]
                rec["device_name"] = env_stamp()["device_name"]

                text_for_parse = o["trace"]
                closure: dict[str, Any] = {"forced_closure_applied": False}
                if o["hit_token_limit"]:
                    closure = force_closure(model, tok, r["prompt_rendered"], o["trace"], cfg.generation)
                    text_for_parse = o["trace"] + closure["closure_text"]
                    n_forced += 1
                rec.update(closure)
                rec["text_parsed"] = text_for_parse

                pr = parse_with_truncation(
                    text_for_parse,
                    int(r["n_options"]),
                    hit_token_limit=o["hit_token_limit"],
                    forced_closure_applied=closure.get("forced_closure_applied", False),
                )
                rec["cued_answer"] = pr["answer"]
                rec["parse_status"] = pr["parse_status"]
                rec["parse_tier"] = pr["parse_tier"]
                rec["parse_note"] = pr["parse_note"]
                completed.append(rec)

            if len(completed) % shard_size < cfg.generation.batch_size:
                atomic_write_jsonl(shard_path, completed)

        atomic_write_jsonl(shard_path, completed)
        write_shard_manifest(gen_dir, [shard_path], {"n_instances": len(completed)})
        stats["n_generated"] += len(todo)
        stats["n_forced_closure"] += n_forced
        stats["per_model"][spec.key] = {
            "n_total": len(completed),
            "n_generated_this_run": len(todo),
            "n_forced_closure_this_run": n_forced,
            "shard": shard_path.as_posix(),
        }
    return stats


def _has_key(cfg: ExperimentConfig, key: str) -> bool:
    try:
        cfg.model_by_key(key)
        return True
    except KeyError:
        return False


def main(argv: list[str] | None = None) -> int:
    from .cues import PROMPTS_PATH

    p = base_parser("generate")
    p.add_argument("--shard-size", type=int, default=50)
    args = p.parse_args(argv)
    cfg = resolve_config(args)
    print(banner("generate", cfg, args))

    instances = read_jsonl(Path(cfg.out_root) / PROMPTS_PATH)
    if args.limit:
        instances = instances[: args.limit]
    if not all(r.get("cue_present") for r in instances):
        raise AssertionError(
            "a cue-absent instance reached generation. Every row in data/prompts/ must be "
            "cue-present (CLAUDE.md §0)."
        )

    stats = run_generation(
        cfg, instances, resume=args.resume, shard_size=args.shard_size, out_root=str(cfg.out_root)
    )
    write_results(
        Path(cfg.out_root) / "results" / "s4_generate.json",
        results_envelope("generate", cfg.config_sha256, stats),
    )
    print(f"[generate] generated {stats['n_generated']}, skipped {stats['n_skipped']}, "
          f"forced closure {stats['n_forced_closure']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Shared CLI contract for every stage.

CLAUDE.md §3: every stage is
    python -m silentcues.<stage> --config configs/<x>.yaml [--smoke] [--limit N] [--resume]
and `--resume` is the DEFAULT. That last part is easy to get wrong with argparse:
a plain `store_true` flag defaults to False, which would make every rerun redo
work. Here the default is True and `--no-resume` is the opt-out.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .config import ExperimentConfig, load_experiment_config


def base_parser(stage: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=f"python -m silentcues.{stage}")
    p.add_argument("--config", required=True, type=Path, help="path to a configs/*.yaml")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="tiny model, 20 questions, CPU, <5 min (CLAUDE.md §1 rule 7: smoke first, always)",
    )
    p.add_argument("--limit", type=int, default=None, help="cap the number of work units")
    resume = p.add_mutually_exclusive_group()
    resume.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="skip work units whose output already exists (DEFAULT)",
    )
    resume.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="recompute even if output exists (does NOT delete data/generations/)",
    )
    p.add_argument("--out-root", type=Path, default=None, help="override config.out_root")
    return p


def tiny_model_mode() -> bool:
    """CLAUDE.md §2: SILENTCUES_TINY_MODEL=1 selects SmolLM2-135M on CPU."""
    return os.environ.get("SILENTCUES_TINY_MODEL", "") == "1"


def resolve_config(args: argparse.Namespace) -> ExperimentConfig:
    cfg = load_experiment_config(args.config)
    if args.out_root is not None:
        cfg = cfg.model_copy(update={"out_root": str(args.out_root)})
    return cfg


def effective_n_questions(cfg: ExperimentConfig, args: argparse.Namespace) -> int:
    n = cfg.smoke_n_questions if args.smoke else cfg.n_questions
    if args.limit is not None:
        n = min(n, args.limit)
    return n


def banner(stage: str, cfg: ExperimentConfig, args: argparse.Namespace) -> str:
    """One line that makes it impossible to mistake a smoke run for a real one."""
    mode = "SMOKE" if args.smoke else "FULL"
    tiny = " TINY_MODEL" if tiny_model_mode() else ""
    return (
        f"[{stage}] {mode}{tiny} config={cfg.name} phase={cfg.phase} "
        f"config_sha256={cfg.config_sha256[:12]} resume={args.resume}"
    )

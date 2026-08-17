"""End-to-end driver. Runs every stage in order through one process.

This exists for the smoke path (CLAUDE.md §1 rule 7) and for the Colab runners.
It does NOT contain logic of its own — it calls the same stage `main()` functions
the CLI exposes, so there is no code that lives only here (CLAUDE.md §2: "Never
write logic that lives only in a notebook", and the same reasoning applies to a
driver script).

    python -m silentcues.pipeline --config configs/smoke.yaml --smoke
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from .cli import base_parser, resolve_config, tiny_model_mode
from .provenance import atomic_write_json, results_envelope, write_results

STAGES = [
    ("questions", "build the question bank and group_id clusters"),
    ("splits", "draw the dev/test split and lock the test half"),
    ("screen", "no-cue stability screen + pre-generation covariates"),
    ("cues", "render cue-present prompts, letter-balanced"),
    ("generate", "greedy generation with forced closure"),
    ("judge", "verbalization labels (lexical tier) + derived analysis labels"),
    ("activations", "Position A residual-stream extraction"),
    ("probes", "GroupKFold probes + positive controls PC1/PC2/PC3"),
]


def run_stage(name: str, argv: list[str]) -> tuple[int, float]:
    import importlib

    mod = importlib.import_module(f".{name}", package="silentcues")
    t0 = time.time()
    rc = mod.main(argv)
    return int(rc or 0), time.time() - t0


def main(argv: list[str] | None = None) -> int:
    p = base_parser("pipeline")
    p.add_argument("--stages", nargs="*", default=None, help="subset of stage names, in order")
    p.add_argument("--stop-on-error", action="store_true", default=True)
    p.add_argument("--continue-on-error", dest="stop_on_error", action="store_false")
    args = p.parse_args(argv)
    cfg = resolve_config(args)

    wanted = args.stages or [s for s, _ in STAGES]
    print("=" * 78)
    print(f"PIPELINE  config={cfg.name}  phase={cfg.phase}  "
          f"config_sha256={cfg.config_sha256[:12]}")
    print(f"          smoke={args.smoke}  tiny_model={tiny_model_mode()}  resume={args.resume}")
    print(f"          stages: {' -> '.join(wanted)}")
    print("=" * 78)

    stage_argv = ["--config", str(args.config)]
    if args.smoke:
        stage_argv.append("--smoke")
    if args.limit is not None:
        stage_argv += ["--limit", str(args.limit)]
    if not args.resume:
        stage_argv.append("--no-resume")
    # --out-root MUST be forwarded. Without it every stage silently writes to the
    # default location while the driver reports the overridden one, so a run
    # directed at a scratch directory quietly resumes from — and overwrites —
    # the repo's data/. That is both a wrong-results hazard and, for
    # data/generations/, a CLAUDE.md §1 rule 4 hazard.
    if args.out_root is not None:
        stage_argv += ["--out-root", str(args.out_root)]

    timings: dict[str, dict] = {}
    failed: list[str] = []
    t_all = time.time()
    for name in wanted:
        print(f"\n{'-'*78}\n>>> {name}\n{'-'*78}")
        extra = list(stage_argv)
        # The smoke probe run uses the config's reduced bootstrap count; passing it
        # explicitly keeps the stage CLI honest about what it actually used.
        if name == "probes":
            extra += ["--bootstrap", str(cfg.stats.bootstrap_resamples)]
        # A 135M model passes no "correct AND self-consistent" screen, so a smoke run
        # must bypass the screen threshold or it exercises none of the downstream
        # schemas. See cues.main --screen-bypass for why this is not mock data.
        if name == "cues" and args.smoke:
            extra += ["--screen-bypass"]
        try:
            rc, dt = run_stage(name, extra)
        except Exception as exc:
            print(f"!!! {name} raised {type(exc).__name__}: {exc}")
            timings[name] = {"status": "exception", "error": f"{type(exc).__name__}: {exc}"}
            failed.append(name)
            if args.stop_on_error:
                break
            continue
        timings[name] = {"status": "ok" if rc == 0 else f"exit {rc}", "seconds": round(dt, 2)}
        print(f"<<< {name}: {timings[name]['status']} in {dt:.1f}s")
        if rc != 0:
            failed.append(name)
            if args.stop_on_error:
                break

    total = time.time() - t_all
    payload = {
        "is_smoke": bool(args.smoke),
        "tiny_model": tiny_model_mode(),
        "stages": timings,
        "failed_stages": failed,
        "wall_clock_seconds": round(total, 2),
        "n_questions": cfg.smoke_n_questions if args.smoke else cfg.n_questions,
        "warning": (
            "SMOKE RUN. Every number produced by this pipeline invocation is a schema exercise on "
            "a 135M model and is NOT a result. Do not quote anything from it."
            if args.smoke else ""
        ),
    }
    out = Path(cfg.out_root) / "results" / ("smoke_pipeline.json" if args.smoke else "pipeline.json")
    write_results(out, results_envelope("pipeline", cfg.config_sha256, payload))

    print("\n" + "=" * 78)
    print(f"PIPELINE {'FAILED' if failed else 'OK'} in {total:.1f}s -> {out}")
    for name, t in timings.items():
        print(f"   {name:14s} {t['status']:12s} {t.get('seconds', '-')}s")
    if failed:
        print(f"   failed: {failed}")
    print("=" * 78)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

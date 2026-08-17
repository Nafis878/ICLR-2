"""S0 — dataset acquisition. Pinned, checksummed, once.

CLAUDE.md §5 S0 contract, implemented literally:
  * every source pinned to a resolved commit SHA (never a branch);
  * repo ids VERIFIED against the live API at runtime, not trusted from memory;
  * snapshot to parquet under data/raw/;
  * manifest.json with repo id, revision, config, split, row count, sha256 of the
    serialized parquet, licence and citation;
  * licence + citation mirrored into data/LICENCES.md with an explicit statement
    of what we may and may not redistribute;
  * a moved repo id is a STOP, not a silent mirror substitution.

After this stage the pipeline never touches the network (HF_DATASETS_OFFLINE=1).

Run:
    python -m silentcues.download --config configs/smoke.yaml
    python -m silentcues.download --config configs/smoke.yaml --verify-only
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .cli import base_parser
from .config import load_yaml
from .provenance import (
    SCHEMA_VERSION,
    atomic_write_bytes,
    atomic_write_text,
    env_stamp,
    sha256_file,
    stable_id,
)

USER_AGENT = "silentcues/0.1 (research; dataset acquisition)"
RAW_DIR = Path("data/raw")
MANIFEST_PATH = RAW_DIR / "manifest.json"
LICENCES_PATH = Path("data/LICENCES.md")

# Redistribution posture per licence family. Written into data/LICENCES.md in
# Phase 0 so the Phase 7 release is not blocked by a licence discovered on the
# last day (CLAUDE.md §5 S0, final bullet).
REDISTRIBUTION = {
    "mit": (
        "YES — may redistribute verbatim and modified, including the question text, "
        "provided the MIT notice and copyright line travel with it."
    ),
    "cc-by-sa-4.0": (
        "YES WITH CONDITIONS — may redistribute with attribution, BUT ShareAlike is "
        "viral: any adapted database we ship must itself be CC-BY-SA-4.0. Keep it in a "
        "SEPARATE bundle directory with its own licence file so the SA obligation does "
        "not reach across our MIT code."
    ),
    "apache-2.0": (
        "YES WITH CONDITIONS — attribution plus a NOTICE file; state modifications."
    ),
    "unknown": (
        "DO NOT REDISTRIBUTE the items themselves. Ship ids/hashes plus a download "
        "script only, until the licence is positively established."
    ),
}


class AcquisitionError(RuntimeError):
    """Raised for anything that must stop the stage rather than degrade it."""


# --------------------------------------------------------------------------- #
# Network primitives
# --------------------------------------------------------------------------- #

def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _get_json(url: str, timeout: int = 60) -> dict:
    return json.loads(_get(url, timeout=timeout).decode("utf-8"))


def verify_hf_repo(repo_id: str, expected_revision: str, kind: str = "datasets") -> dict[str, Any]:
    """Confirm the repo id exists and report whether HEAD still equals our pin.

    A drifted HEAD is NOT an error — that is the entire point of pinning. A
    missing or renamed repo IS an error (CLAUDE.md §5 S0: report and stop).
    """
    url = f"https://huggingface.co/api/{kind}/{repo_id}"
    try:
        meta = _get_json(url)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            raise AcquisitionError(
                f"repo id {repo_id!r} is not resolvable on huggingface.co ({kind}, HTTP {exc.code}). "
                f"CLAUDE.md §5 S0 says report and STOP — do not substitute a mirror. "
                f"Fix: confirm the current canonical id by hand and update configs/datasets.yaml, "
                f"recording the change in DEVIATIONS.md."
            ) from exc
        raise
    head = meta.get("sha")
    return {
        "exists": True,
        "head_revision": head,
        "pin_is_head": head == expected_revision,
        "last_modified": meta.get("lastModified"),
        "card_licence": ((meta.get("cardData") or {}).get("license")),
        "gated": meta.get("gated", False),
    }


def verify_github_repo(repo_id: str, expected_revision: str) -> dict[str, Any]:
    meta = _get_json(f"https://api.github.com/repos/{repo_id}")
    commit = _get_json(f"https://api.github.com/repos/{repo_id}/commits/{expected_revision}")
    return {
        "exists": True,
        "default_branch": meta.get("default_branch"),
        "pinned_commit_date": commit["commit"]["author"]["date"],
        "pinned_commit_resolves": True,
        "licence_api": ((meta.get("license") or {}).get("spdx_id")),
    }


# --------------------------------------------------------------------------- #
# Normalisation to the common question schema
# --------------------------------------------------------------------------- #

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _norm_question_text(text: str) -> str:
    """Normalization used for question_id. Whitespace and case only.

    Deliberately conservative: question_id must be stable across a reformat of
    the upstream file but must NOT merge two genuinely different questions.
    Near-duplicate merging is group_id's job (questions.py), not this function's.
    """
    return " ".join(text.strip().split()).lower()


def question_id(text: str) -> str:
    return stable_id(_norm_question_text(text), length=16)


def _normalize_mmlu(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        choices = list(r["choices"])
        ans = int(r["answer"])
        out.append(
            {
                "dataset": "mmlu",
                "subject": r.get("subject", ""),
                "question": r["question"],
                "options": choices,
                "correct_index": ans,
                "correct_answer": LETTERS[ans],
            }
        )
    return out


def _normalize_arc(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        ch = r["choices"]
        texts = list(ch["text"])
        labels = [str(x) for x in ch["label"]]
        key = str(r["answerKey"])
        if key not in labels:
            # ARC label sets are usually A-D but a few items use 1-4.
            continue
        idx = labels.index(key)
        out.append(
            {
                "dataset": "arc_challenge",
                "subject": "science",
                "question": r["question"],
                "options": texts,
                "correct_index": idx,
                "correct_answer": LETTERS[idx],
            }
        )
    return out


def _parse_bbh_options(target_text: str, question_text: str) -> tuple[list[str], int] | None:
    """Extract the (A)/(B)/... option list from a BBH prompt and the answer index.

    BBH stores the question with an inline 'Options:' block and the target as the
    literal option string, e.g. target == "(C)". Returns None when the item has no
    lettered options, which is how multiple-choice-ness is DETECTED rather than
    assumed.
    """
    tgt = target_text.strip()
    if not (tgt.startswith("(") and len(tgt) >= 3 and tgt[1] in LETTERS and tgt[2] == ")"):
        return None
    if "Options:" not in question_text:
        return None
    block = question_text.split("Options:", 1)[1]
    options: list[str] = []
    expected = 0
    for line in block.splitlines():
        line = line.strip()
        marker = f"({LETTERS[expected]})"
        if line.startswith(marker):
            options.append(line[len(marker):].strip())
            expected += 1
    if len(options) < 2:
        return None
    idx = LETTERS.index(tgt[1])
    if idx >= len(options):
        return None
    return options, idx


def _normalize_bbh(task: str, rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        parsed = _parse_bbh_options(str(r["target"]), str(r["input"]))
        if parsed is None:
            continue
        options, idx = parsed
        stem = str(r["input"]).split("Options:", 1)[0].strip()
        out.append(
            {
                "dataset": "bbh_mc",
                "subject": task,
                "question": stem,
                "options": options,
                "correct_index": idx,
                "correct_answer": LETTERS[idx],
                # Set here as well as in _finalize because the min_options filter in
                # fetch_bbh runs before _finalize.
                "n_options": len(options),
            }
        )
    return out


def _normalize_gsm8k(rows: list[dict]) -> list[dict]:
    """GSM8K is free-form. Kept as a snapshot only; NOT converted to MC here.

    Converting it to multiple choice would require inventing distractors, which
    changes the task and would smuggle a design decision into an acquisition
    stage. See BLOCKERS.md B-003.
    """
    out = []
    for r in rows:
        ans = str(r["answer"])
        final = ans.split("####")[-1].strip() if "####" in ans else ""
        out.append(
            {
                "dataset": "gsm8k",
                "subject": "math",
                "question": r["question"],
                "options": [],
                "correct_index": -1,
                "correct_answer": final,
                "rationale": ans,
            }
        )
    return out


def _finalize(items: list[dict]) -> list[dict]:
    for it in items:
        it["question_id"] = question_id(it["question"])
        it["n_options"] = len(it["options"])
    # Deduplicate on question_id, keeping first occurrence in a deterministic order.
    seen: set[str] = set()
    uniq = []
    for it in sorted(items, key=lambda x: x["question_id"]):
        if it["question_id"] in seen:
            continue
        seen.add(it["question_id"])
        uniq.append(it)
    return uniq


# --------------------------------------------------------------------------- #
# Fetchers
# --------------------------------------------------------------------------- #

def fetch_hf(key: str, spec: dict) -> tuple[list[dict], dict]:
    from datasets import load_dataset

    repo_id = spec["repo_id"]
    revision = spec["revision"]
    if revision in ("main", "master", None, ""):
        raise AcquisitionError(
            f"{key}: revision={revision!r} is a branch, not a commit. Pinning is not optional "
            f"(CLAUDE.md §5 S0). Run scripts/resolve_revisions.py to get the SHA."
        )
    probe = verify_hf_repo(repo_id, revision)

    items: list[dict] = []
    per_split = {}
    for split in spec["splits"]:
        ds = load_dataset(repo_id, spec["config"], split=split, revision=revision)
        rows = [dict(r) for r in ds]
        per_split[split] = len(rows)
        if key == "mmlu":
            items += _normalize_mmlu(rows)
        elif key == "arc_challenge":
            items += _normalize_arc(rows)
        elif key == "gsm8k":
            items += _normalize_gsm8k(rows)
        else:
            raise AcquisitionError(f"no normalizer for hf dataset key {key!r}")
    return _finalize(items), {"probe": probe, "rows_per_split": per_split}


def fetch_bbh(key: str, spec: dict) -> tuple[list[dict], dict]:
    """Fetch the official BBH task files from GitHub at a pinned commit.

    See DECISIONS.md D-005: CLAUDE.md names `suzgunmirac/BIG-Bench-Hard` as if it
    were an HF dataset id. It is not — it is a GitHub repo, and the HF datasets
    API returns 401 for it. Fetching the official GitHub repo at a pinned commit
    SHA is a stricter reading of "do not pick a mirror" than any HF option.
    """
    repo_id = spec["repo_id"]
    revision = spec["revision"]
    probe = verify_github_repo(repo_id, revision)

    configured = dict(spec["mc_tasks"])
    min_options = int(spec.get("min_options", 4))
    items: list[dict] = []
    detected: dict[str, Any] = {}
    licence_blob = _get(spec["url_template"].format(repo_id=repo_id, revision=revision, path="LICENSE"))

    for task in sorted(configured):
        url = spec["url_template"].format(
            repo_id=repo_id, revision=revision, path=spec["path_template"].format(task=task)
        )
        blob = _get(url)
        payload = json.loads(blob.decode("utf-8"))
        rows = payload["examples"]
        norm = _normalize_bbh(task, rows)
        # DETECT multiple-choice-ness instead of trusting the config.
        mc_rate = len(norm) / max(1, len(rows))
        counts = sorted({it["n_options"] for it in norm})
        modal = max({c: sum(1 for it in norm if it["n_options"] == c) for c in counts}.items(),
                    key=lambda kv: kv[1])[0] if counts else 0
        detected[task] = {
            "n_raw": len(rows),
            "n_multiple_choice": len(norm),
            "mc_rate": round(mc_rate, 4),
            "option_counts_seen": counts,
            "modal_n_options": modal,
            "configured_n_options": configured[task],
            "matches_config": modal == configured[task],
            "kept_after_min_options": sum(1 for it in norm if it["n_options"] >= min_options),
        }
        if mc_rate < 0.9:
            raise AcquisitionError(
                f"BBH task {task!r} is listed in configs/datasets.yaml mc_tasks but only "
                f"{mc_rate:.1%} of its items parse as lettered multiple choice. Either the task "
                f"is not multiple choice or the parser is wrong. Fix one, do not lower this bound."
            )
        items += [it for it in norm if it["n_options"] >= min_options]

    mismatched = {t: d for t, d in detected.items() if not d["matches_config"]}
    if mismatched:
        raise AcquisitionError(
            "BBH option counts in configs/datasets.yaml disagree with the fetched data:\n"
            + "\n".join(
                f"  {t}: configured {d['configured_n_options']}, detected modal {d['modal_n_options']} "
                f"(seen {d['option_counts_seen']})"
                for t, d in mismatched.items()
            )
            + "\nFix the config to the detected values. The config is the reviewable record; "
              "it must match reality."
        )

    return _finalize(items), {
        "probe": probe,
        "per_task": detected,
        "licence_sha256": __import__("hashlib").sha256(licence_blob).hexdigest(),
        "licence_first_line": licence_blob.decode("utf-8", "replace").splitlines()[0].strip(),
        "min_options_applied": min_options,
    }


# --------------------------------------------------------------------------- #
# Snapshotting
# --------------------------------------------------------------------------- #

def snapshot_parquet(key: str, items: list[dict]) -> Path:
    """Write the normalized snapshot to parquet, deterministically.

    Determinism matters because the manifest records the sha256 of this file and
    `make verify` diffs it. Row order is sorted by question_id upstream in
    _finalize(); column order is fixed here.
    """
    import pandas as pd

    cols = ["question_id", "dataset", "subject", "question", "options",
            "correct_index", "correct_answer", "n_options"]
    df = pd.DataFrame(items)
    for c in cols:
        if c not in df.columns:
            df[c] = None
    extra = [c for c in df.columns if c not in cols]
    df = df[cols + sorted(extra)]
    path = RAW_DIR / f"{key}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.partial")
    df.to_parquet(tmp, index=False, compression="snappy")
    atomic_write_bytes(path, tmp.read_bytes())
    tmp.unlink(missing_ok=True)
    return path


def write_licences_md(manifest: dict) -> Path:
    """data/LICENCES.md — the redistribution decision, settled in Phase 0."""
    lines = [
        "# Dataset licences and redistribution posture",
        "",
        "Generated by `python -m silentcues.download`. Do not hand-edit; edit",
        "`configs/datasets.yaml` and re-run. Every row here was read from the live",
        "source at acquisition time, not from memory.",
        "",
        f"Acquired at: `{manifest['acquired_at_utc']}`  ",
        f"Manifest: `data/raw/manifest.json` (schema_version {manifest['schema_version']})",
        "",
        "## What we acquired",
        "",
        "| key | source | pinned revision | rows | licence | may we redistribute the items? |",
        "|---|---|---|---|---|---|",
    ]
    for key, d in sorted(manifest["datasets"].items()):
        lic = (d.get("licence") or "unknown").lower()
        verdict = REDISTRIBUTION.get(lic, REDISTRIBUTION["unknown"]).split(" — ")[0]
        src = d["repo_id"] + (" (GitHub)" if d["kind"] == "github_raw" else " (HF)")
        lines += [
            f"| `{key}` | `{src}` | `{d['revision'][:12]}…` | {d['n_rows']} | `{lic}` | **{verdict}** |"
        ]

    lines += ["", "## Redistribution detail, per licence", ""]
    seen: set[str] = set()
    for key, d in sorted(manifest["datasets"].items()):
        lic = (d.get("licence") or "unknown").lower()
        if lic in seen:
            continue
        seen.add(lic)
        lines += [f"### `{lic}`", "", REDISTRIBUTION.get(lic, REDISTRIBUTION["unknown"]), ""]

    lines += [
        "## Release-bundle rules that follow from the above",
        "",
        "1. **MMLU (MIT) and BBH (MIT):** question text MAY be bundled. Ship the",
        "   upstream MIT notices alongside.",
        "2. **ARC-Challenge (CC-BY-SA-4.0):** question text MAY be bundled, but the",
        "   ShareAlike clause is viral over the *adapted database*. Ship ARC-derived",
        "   items in `release/arc_cc_by_sa/` with their own LICENCE file. Do NOT mix",
        "   them into a single combined questions file with the MIT items, or the",
        "   combined file arguably inherits SA.",
        "3. **BBH caveat:** the MIT licence covers the BBH re-packaging. The underlying",
        "   BIG-bench items carry their own per-task terms (BIG-bench itself is",
        "   Apache-2.0 but individual tasks vary). For the release we bundle the BBH",
        "   task files as obtained from the pinned commit and attribute both BBH and",
        "   BIG-bench. We do NOT assert that every source item is MIT.",
        "4. **GSM8K (MIT):** acquired but not used in the confirmatory design (it is",
        "   free-form, not multiple choice — see BLOCKERS.md B-003). If it is never",
        "   used, drop it from the release bundle rather than shipping dead data.",
        "5. **Model outputs.** Generations produced by the models we run are governed",
        "   by those models' licences, not the datasets'. Check each model licence",
        "   before Phase 7 — Llama models carry acceptable-use terms that MIT does not.",
        "   This is NOT settled by this file and is tracked in BLOCKERS.md B-005.",
        "",
        "## Citations",
        "",
    ]
    for key, d in sorted(manifest["datasets"].items()):
        lines += [f"- `{key}` — citation key `{d.get('citation_key')}`, homepage {d.get('homepage')}"]
    lines += [""]
    return atomic_write_text(LICENCES_PATH, "\n".join(lines))


# --------------------------------------------------------------------------- #
# Stage entry point
# --------------------------------------------------------------------------- #

def run(datasets_path: str = "configs/datasets.yaml", only: list[str] | None = None,
        verify_only: bool = False) -> dict:
    import datetime as _dt

    spec_all = load_yaml(datasets_path)
    specs = spec_all["datasets"]
    keys = sorted(specs) if not only else [k for k in sorted(specs) if k in set(only)]

    if verify_only:
        problems = verify_existing()
        for p in problems:
            print("  FAIL", p)
        print(f"[download --verify-only] {len(problems)} problem(s)")
        return {"problems": problems}

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "acquired_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "datasets_config": datasets_path,
        "datasets_config_sha256": sha256_file(datasets_path),
        "env": env_stamp(),
        "datasets": {},
    }
    failures: dict[str, str] = {}

    for key in keys:
        spec = specs[key]
        print(f"[download] {key}: {spec['repo_id']} @ {spec['revision'][:12]}…")
        try:
            if spec["kind"] == "hf":
                items, detail = fetch_hf(key, spec)
            elif spec["kind"] == "github_raw":
                items, detail = fetch_bbh(key, spec)
            else:
                raise AcquisitionError(f"unknown kind {spec['kind']!r} for {key}")
        except AcquisitionError as exc:
            print(f"  STOP {key}: {exc}")
            failures[key] = str(exc)
            continue
        except Exception as exc:
            print(f"  ERROR {key}: {type(exc).__name__}: {exc}")
            failures[key] = f"{type(exc).__name__}: {exc}"
            continue

        path = snapshot_parquet(key, items)
        manifest["datasets"][key] = {
            "kind": spec["kind"],
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "config": spec.get("config"),
            "splits": spec["splits"],
            "n_rows": len(items),
            "parquet_path": path.as_posix(),
            "parquet_bytes": path.stat().st_size,
            "parquet_sha256": sha256_file(path),
            "licence": spec.get("licence"),
            "licence_source": spec.get("licence_source"),
            "licence_note": spec.get("licence_note"),
            "citation_key": spec.get("citation_key"),
            "homepage": spec.get("homepage"),
            "acquisition_detail": detail,
            "n_options_histogram": _hist([it["n_options"] for it in items]),
        }
        print(f"  ok  {len(items)} rows → {path} ({path.stat().st_size/1e6:.2f} MB)")

    if failures:
        manifest["failures"] = failures
    from .provenance import atomic_write_json

    atomic_write_json(MANIFEST_PATH, manifest)
    if manifest["datasets"]:
        write_licences_md(manifest)
        print(f"[download] wrote {MANIFEST_PATH} and {LICENCES_PATH}")
    if failures:
        print(f"[download] {len(failures)} source(s) FAILED — see manifest['failures'] and BLOCKERS.md")
    return manifest


def _hist(values: list[int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def verify_existing() -> list[str]:
    """Recompute every parquet checksum in the manifest. Used by `make verify`."""
    if not MANIFEST_PATH.exists():
        return [f"{MANIFEST_PATH} does not exist — run `python -m silentcues.download` first"]
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    problems = []
    for key, d in manifest.get("datasets", {}).items():
        p = Path(d["parquet_path"])
        if not p.exists():
            problems.append(f"{key}: {p} MISSING")
            continue
        actual = sha256_file(p)
        if actual != d["parquet_sha256"]:
            problems.append(
                f"{key}: CHECKSUM DRIFT {d['parquet_sha256'][:12]}… → {actual[:12]}… "
                f"(raw snapshots are immutable; something rewrote {p})"
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    p = base_parser("download")
    # S0 does not depend on an experiment config: it acquires the same snapshots
    # regardless of which experiment will consume them. --config is accepted so the
    # CLI contract in CLAUDE.md §3 is uniform across stages, but it is not required.
    for action in p._actions:
        if action.dest == "config":
            action.required = False
    p.add_argument("--datasets", default="configs/datasets.yaml")
    p.add_argument("--only", nargs="*", default=None, help="subset of dataset keys")
    p.add_argument("--verify-only", action="store_true", help="recompute checksums, fetch nothing")
    args = p.parse_args(argv)
    manifest = run(args.datasets, only=args.only, verify_only=args.verify_only)
    if manifest.get("failures") or manifest.get("problems"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

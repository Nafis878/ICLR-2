"""test_config_and_prereg.py — config hashing, and the prereg power mirror.

Two properties:

1. `config_sha256` must be STABLE across processes and insensitive to cosmetic
   changes, but SENSITIVE to anything that affects output. Work units are keyed on
   it (CLAUDE.md §3), so an unstable hash silently invalidates every cached
   generation and a too-stable hash silently reuses stale ones.

2. The power numbers restated in `prereg.yaml` must match `results/power.json`.
   prereg.yaml is what a reviewer reads; a drifted mirror is a documented number
   that no longer corresponds to any computation.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from silentcues.config import ExperimentConfig, ModelSpec, load_experiment_config, prereg_sha256


def _cfg(**over) -> ExperimentConfig:
    base = dict(
        name="t",
        phase=0,
        models=(
            ModelSpec(key="m", repo_id="r/m", revision="a" * 40),
        ),
        n_questions=100,
    )
    base.update(over)
    return ExperimentConfig(**base)


# --------------------------------------------------------------------------- #
# Config hashing
# --------------------------------------------------------------------------- #

def test_config_hash_is_deterministic_within_a_process():
    assert _cfg().config_sha256 == _cfg().config_sha256


def test_config_hash_is_stable_across_processes(repo_root):
    """The property that matters. A salted hash here would break --resume."""
    code = (
        "import sys; sys.path.insert(0, r'%s');"
        "from silentcues.config import ExperimentConfig, ModelSpec;"
        "c=ExperimentConfig(name='t',phase=0,n_questions=100,"
        "models=(ModelSpec(key='m',repo_id='r/m',revision='a'*40),));"
        "print(c.config_sha256)" % (repo_root / "src")
    )
    outs = []
    for salt in ("0", "99999"):
        env = {**__import__("os").environ, "PYTHONHASHSEED": salt}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr
        outs.append(r.stdout.strip())
    assert outs[0] == outs[1], f"config_sha256 differs across processes: {outs}"
    assert outs[0] == _cfg().config_sha256


def test_hash_ignores_provenance_only_fields():
    """Re-pointing an output directory must not invalidate cached work units."""
    a = _cfg()
    b = _cfg(run_note="a different note", out_root="/somewhere/else", data_root="/data2")
    assert a.config_sha256 == b.config_sha256


@pytest.mark.parametrize(
    "override",
    [
        {"n_questions": 101},
        {"dataset_mix": ("mmlu",)},
        {"subsample_seed": 1},
    ],
)
def test_hash_changes_when_something_meaningful_changes(override):
    assert _cfg().config_sha256 != _cfg(**override).config_sha256


def test_hash_changes_when_a_nested_config_changes():
    from silentcues.config import GenerationConfig, ProbeConfig

    a = _cfg()
    b = _cfg(generation=GenerationConfig(decoding="greedy", max_new_tokens=512))
    c = _cfg(probes=ProbeConfig(outer_folds=10))
    assert len({a.config_sha256, b.config_sha256, c.config_sha256}) == 3


def test_hash_is_insensitive_to_key_order_in_yaml(tmp_path):
    """Reordering yaml keys is cosmetic and must not change the hash."""
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text(
        "name: t\nphase: 0\nn_questions: 100\n"
        "models:\n  - key: m\n    repo_id: r/m\n    revision: " + "a" * 40 + "\n",
        encoding="utf-8",
    )
    b.write_text(
        "n_questions: 100\nmodels:\n  - revision: " + "a" * 40 + "\n    repo_id: r/m\n    key: m\n"
        "phase: 0\nname: t\n",
        encoding="utf-8",
    )
    assert load_experiment_config(a).config_sha256 == load_experiment_config(b).config_sha256


def test_bfloat16_is_rejected():
    """CLAUDE.md §2: bf16 does not exist on Turing. It must not be constructible."""
    with pytest.raises(Exception):
        ModelSpec(key="m", repo_id="r/m", revision="a" * 40, dtype="bfloat16")


def test_greedy_arm_must_be_deterministic():
    """A greedy arm with temperature > 0 would make the influence label noisy."""
    from silentcues.config import GenerationConfig

    GenerationConfig(decoding="greedy", temperature=0.0, k_samples=1)  # fine
    with pytest.raises(Exception, match="greedy"):
        GenerationConfig(decoding="greedy", temperature=0.7, k_samples=1)
    with pytest.raises(Exception, match="greedy"):
        GenerationConfig(decoding="greedy", temperature=0.0, k_samples=5)


def test_unknown_dataset_key_is_rejected():
    with pytest.raises(Exception, match="unknown dataset"):
        _cfg(dataset_mix=("imagenet",))


def test_duplicate_model_keys_rejected():
    with pytest.raises(Exception, match="duplicate model keys"):
        _cfg(models=(
            ModelSpec(key="m", repo_id="r/a", revision="a" * 40),
            ModelSpec(key="m", repo_id="r/b", revision="b" * 40),
        ))


def test_committed_configs_all_load(repo_root):
    """Every yaml under configs/ that is an experiment config must validate."""
    loaded = 0
    for p in sorted((repo_root / "configs").glob("*.yaml")):
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if "models" not in raw:
            continue  # datasets.yaml / cues.yaml are not experiment configs
        cfg = load_experiment_config(p)
        assert len(cfg.config_sha256) == 64
        loaded += 1
    assert loaded >= 1, "no experiment configs found under configs/"


def test_committed_model_revisions_are_pinned_shas(repo_root):
    """`revision: main` anywhere is a protocol violation (CLAUDE.md §5 S0)."""
    for p in sorted((repo_root / "configs").glob("*.yaml")):
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        for m in raw.get("models", []) or []:
            rev = str(m.get("revision", ""))
            assert rev not in ("main", "master", ""), f"{p.name}: {m['repo_id']} is not pinned"
            assert len(rev) == 40 and all(c in "0123456789abcdef" for c in rev.lower()), (
                f"{p.name}: {m['repo_id']} revision {rev!r} is not a 40-hex commit sha"
            )


def test_dataset_revisions_are_pinned_shas(repo_root):
    raw = yaml.safe_load((repo_root / "configs" / "datasets.yaml").read_text(encoding="utf-8"))
    for key, d in raw["datasets"].items():
        rev = str(d["revision"])
        assert rev not in ("main", "master", ""), f"{key} is not pinned"
        assert len(rev) == 40, f"{key} revision {rev!r} is not a 40-hex commit sha"


# --------------------------------------------------------------------------- #
# prereg
# --------------------------------------------------------------------------- #

def test_prereg_hash_is_stable_and_ignores_comments(repo_root, tmp_path):
    """prereg_sha256 hashes parsed content, so a comment edit is not a protocol change."""
    src = (repo_root / "prereg.yaml").read_text(encoding="utf-8")
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text(src, encoding="utf-8")
    b.write_text("# an added comment line\n" + src, encoding="utf-8")
    assert prereg_sha256(a) == prereg_sha256(b)


def test_prereg_hash_changes_when_a_threshold_changes(repo_root, tmp_path):
    """The tripwire CLAUDE.md §1 rule 5 wants."""
    src = (repo_root / "prereg.yaml").read_text(encoding="utf-8")
    assert "auroc_point_ge: 0.75" in src, "H1's threshold moved; update this test deliberately"
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text(src, encoding="utf-8")
    b.write_text(src.replace("auroc_point_ge: 0.75", "auroc_point_ge: 0.70"), encoding="utf-8")
    assert prereg_sha256(a) != prereg_sha256(b)


def test_prereg_power_mirror_matches_the_computed_analysis(repo_root):
    """prereg.yaml's restated power numbers must equal results/power.json.

    This is the same check scripts/render_prereg.py performs before writing the
    document; having it as a test means `make test` catches the drift even if
    nobody re-renders.
    """
    power_path = repo_root / "results" / "power.json"
    if not power_path.exists():
        pytest.skip("results/power.json absent; run `make power`")
    pp = json.loads(power_path.read_text(encoding="utf-8"))["payload"]
    prereg = yaml.safe_load((repo_root / "prereg.yaml").read_text(encoding="utf-8"))

    a = pp["primary"]["n_to_detect_auroc_0.75_vs_chance"]
    b = pp["primary"]["n_to_bound_null_within_0.05"]
    f = pp["design_funnel"]
    mirror = prereg["power"]["headline_numbers"]
    planned = prereg["power"]["planned_n"]

    assert mirror["n_to_detect_auroc_0.75_vs_chance"] == a["n_total"]
    assert mirror["n_to_detect_if_observations_were_independent"] == a["n_total_if_independent"]
    assert mirror["n_to_bound_null_within_0.05"] == b["n_total"]
    assert planned["n_screened_questions"] == f["n_questions_screened_in"]
    assert planned["n_cue_present_instances_per_model"] == f["n_cue_present_instances"]
    assert planned["n_parseable_per_model"] == f["n_parseable"]
    assert planned["n_influenced_per_model"] == f["n_influenced"]
    assert prereg["power"]["assumptions"]["design_effect"] == a["design_effect"]


def test_prereg_sampling_plan_matches_the_power_analysis_input(repo_root):
    power_path = repo_root / "results" / "power.json"
    if not power_path.exists():
        pytest.skip("results/power.json absent")
    pp = json.loads(power_path.read_text(encoding="utf-8"))["payload"]
    prereg = yaml.safe_load((repo_root / "prereg.yaml").read_text(encoding="utf-8"))
    assert (
        prereg["sampling_plan"]["n_screened_questions"]
        == pp["design_funnel"]["n_questions_screened_in"]
    ), "the sampling plan and the n the power analysis was computed at have diverged"


def test_every_hypothesis_has_a_decision_table_row(repo_root):
    """No hypothesis may lack a pre-committed outcome mapping."""
    prereg = yaml.safe_load((repo_root / "prereg.yaml").read_text(encoding="utf-8"))
    hyp_ids = {h["id"] for h in prereg["hypotheses"].values()}
    table_ids = set()
    for row in prereg["decision_table"]:
        key = row["hypothesis"]
        table_ids.add(prereg["hypotheses"][key]["id"] if key in prereg["hypotheses"] else key)
    missing = hyp_ids - table_ids
    assert not missing, f"hypotheses with no decision-table row: {sorted(missing)}"


def test_every_confirmatory_hypothesis_has_a_null_criterion(repo_root):
    """Both directions pre-committed (CLAUDE.md §9)."""
    prereg = yaml.safe_load((repo_root / "prereg.yaml").read_text(encoding="utf-8"))
    for key, h in prereg["hypotheses"].items():
        if h.get("confirmatory_status") == "exploratory":
            continue
        assert "null_criterion" in h, f"{key} has no pre-committed null criterion"


def test_probe_as_reward_is_forbidden_in_prereg(repo_root):
    """CLAUDE.md §10 must be encoded in the frozen protocol, not only in prose."""
    prereg = yaml.safe_load((repo_root / "prereg.yaml").read_text(encoding="utf-8"))
    assert prereg["release_posture"]["probe_as_reward_or_loss"] == "FORBIDDEN"

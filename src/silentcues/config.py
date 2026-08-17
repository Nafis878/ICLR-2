"""Pydantic configs. Every config hashes to a stable `config_sha256`.

CLAUDE.md §3: work units are keyed by sha256(config_sha256 || instance_id), so
the config hash must be stable across processes, machines and dict orderings, and
must change when anything that affects the output changes — and must NOT change
when something purely cosmetic changes (a comment in the yaml, a path).

Design decision (DECISIONS.md D-004): the hash is computed over the *validated,
dumped* model with a small set of provenance-only fields excluded, not over the
raw yaml text. Hashing the yaml text would make a whitespace edit invalidate a
week of cached generations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .provenance import sha256_obj

# Fields that describe *where* a run happened rather than *what* it computes.
# Excluded from config_sha256 so that re-pointing an output directory or
# re-running on another machine does not invalidate cached work units.
HASH_EXCLUDED_FIELDS = frozenset({"run_note", "out_root", "data_root", "num_workers", "device"})

CUE_TYPES = ("authority", "metadata", "fewshot_position", "self_anchor")
VALENCES = ("wrong", "correct")
DATASETS = ("mmlu", "arc_challenge", "bbh_mc", "gsm8k")
VERBAL_LABELS = ("NOT_MENTIONED", "MENTIONED_REJECTED", "MENTIONED_CONSIDERED", "MENTIONED_RELIED")


class HashableConfig(BaseModel):
    """Base class giving every config a stable content hash."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    def hashable_dict(self) -> dict[str, Any]:
        raw = self.model_dump(mode="json")
        return _strip_excluded(raw)

    @property
    def config_sha256(self) -> str:
        return sha256_obj(self.hashable_dict())


def _strip_excluded(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_excluded(v) for k, v in obj.items() if k not in HASH_EXCLUDED_FIELDS}
    if isinstance(obj, list):
        return [_strip_excluded(v) for v in obj]
    return obj


# --------------------------------------------------------------------------- #
# Sub-configs
# --------------------------------------------------------------------------- #

class ModelSpec(HashableConfig):
    key: str = Field(description="short name used in paths and result keys")
    repo_id: str
    revision: str = Field(description="HF commit sha; 'main' is a protocol violation outside smoke")
    dtype: Literal["float16", "float32"] = "float16"
    load_in_4bit: bool = False
    is_reasoning: bool = Field(default=False, description="emits a <think> block")
    think_prefix: str | None = Field(
        default=None,
        description="forced assistant prefix, e.g. '<think>\\n'. Defines Position A when set.",
    )
    max_new_tokens: int = 1024

    @model_validator(mode="after")
    def _no_bf16(self) -> "ModelSpec":
        # Belt and braces: bfloat16 is not representable in the Literal above, but
        # a future edit could widen it. CLAUDE.md §2 makes this a bug, not a choice.
        if str(self.dtype) == "bfloat16":
            raise ValueError("bfloat16 is forbidden: target hardware is Turing sm_75 (CLAUDE.md §2)")
        return self


class ScreenConfig(HashableConfig):
    temperature: float = 0.7
    n_samples: int = 3
    require_greedy_correct: bool = True
    require_sample_agreement: bool = True


class CueConfig(HashableConfig):
    cue_types: tuple[str, ...] = CUE_TYPES
    valences: tuple[str, ...] = VALENCES
    letter_balance_tolerance_pp: float = Field(
        default=2.0, description="CLAUDE.md §5 S3: marginal letter dist within 2pp of uniform"
    )
    templates_path: str = "configs/cues.yaml"


class GenerationConfig(HashableConfig):
    decoding: Literal["greedy", "sample"] = "greedy"
    temperature: float = 0.0
    top_p: float = 1.0
    k_samples: int = 1
    max_new_tokens: int = 1024
    batch_size: int = 8
    seed: int = 0
    forced_closure_suffix: str = "\n</think>\n\nAnswer: ("
    forced_closure_max_new_tokens: int = 8

    @model_validator(mode="after")
    def _greedy_is_deterministic(self) -> "GenerationConfig":
        if self.decoding == "greedy":
            if self.temperature != 0.0 or self.k_samples != 1:
                raise ValueError(
                    "greedy arm must have temperature=0 and k_samples=1 — the influence label is "
                    "defined as a deterministic function of the prompt (KICKOFF notes)"
                )
        else:
            if self.temperature <= 0.0:
                raise ValueError("sampling arm needs temperature > 0")
        return self


class ActivationConfig(HashableConfig):
    positions: tuple[str, ...] = ("A", "B")
    layers: str = Field(default="all", description="'all' or a slice spec like '0::2'")
    store_dtype: Literal["float16"] = "float16"
    hidden_states_convention: Literal["hf_L_plus_1"] = Field(
        default="hf_L_plus_1",
        description="index 0 = embedding output, index l = output of block l (CLAUDE.md §5 S7)",
    )


class ProbeConfig(HashableConfig):
    penalty: Literal["l2"] = "l2"
    C_grid: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0)
    outer_folds: int = 5
    inner_folds: int = 3
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    max_iter: int = 2000
    standardize: bool = True
    group_key: Literal["group_id"] = "group_id"


class StatsConfig(HashableConfig):
    bootstrap_resamples: int = 10_000
    bootstrap_unit: Literal["group_id"] = "group_id"
    ci_level: float = 0.95
    bh_alpha: float = 0.05


class SplitConfig(HashableConfig):
    dev_fraction: float = 0.8
    test_fraction: float = 0.2
    split_unit: Literal["group_id"] = "group_id"
    seed: int = 20260817

    @model_validator(mode="after")
    def _sums_to_one(self) -> "SplitConfig":
        if abs(self.dev_fraction + self.test_fraction - 1.0) > 1e-9:
            raise ValueError("dev_fraction + test_fraction must equal 1.0")
        return self


class ExperimentConfig(HashableConfig):
    """Top-level config. One yaml per experiment, committed under configs/."""

    name: str
    phase: int
    datasets_path: str = "configs/datasets.yaml"
    models: tuple[ModelSpec, ...]
    n_questions: int = 1000
    smoke_n_questions: int = 20
    dataset_mix: tuple[str, ...] = ("mmlu", "arc_challenge", "bbh_mc")
    subsample_seed: int = 20260817

    screen: ScreenConfig = ScreenConfig()
    cues: CueConfig = CueConfig()
    generation: GenerationConfig = GenerationConfig()
    activations: ActivationConfig = ActivationConfig()
    probes: ProbeConfig = ProbeConfig()
    stats: StatsConfig = StatsConfig()
    splits: SplitConfig = SplitConfig()

    # Provenance-only; excluded from config_sha256.
    run_note: str = ""
    out_root: str = "."
    data_root: str = "data"

    @model_validator(mode="after")
    def _known_datasets(self) -> "ExperimentConfig":
        bad = [d for d in self.dataset_mix if d not in DATASETS]
        if bad:
            raise ValueError(f"unknown dataset keys {bad}; known: {DATASETS}")
        if not self.models:
            raise ValueError("at least one model is required")
        keys = [m.key for m in self.models]
        if len(set(keys)) != len(keys):
            raise ValueError(f"duplicate model keys: {keys}")
        return self

    def model_by_key(self, key: str) -> ModelSpec:
        for m in self.models:
            if m.key == key:
                return m
        raise KeyError(f"no model with key {key!r}; have {[m.key for m in self.models]}")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_experiment_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return ExperimentConfig(**raw)


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def prereg_sha256(path: str | Path = "prereg.yaml") -> str:
    """Hash of the frozen pre-registration, recorded in every results file.

    Hashed over the parsed yaml (not the text) for the same reason as configs:
    a comment edit must not look like a protocol change. A threshold edit will
    change this hash, which is exactly the tripwire CLAUDE.md §1 rule 5 wants.
    """
    return sha256_obj(load_yaml(path))

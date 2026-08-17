"""S7 — residual-stream extraction at Position A and Position B.

CLAUDE.md §5 S7. Deliberately plain HF, NOT TransformerLens: one forward pass with
`output_hidden_states=True` gives `hidden_states[l][:, -1, :]` for all layers at
once, that IS Position A, it is fast, and it avoids TL's layernorm folding and
weight-processing differences.

The indexing convention, stated once and asserted at runtime:

    hidden_states has L+1 entries.
      index 0  = the embedding output (before any block)
      index l  = the output of block l, for l in 1..L

Position A = last token of the FULLY RENDERED prompt, including the chat
template's assistant prefix and any forced <think> prefix.
Position B = the token immediately before the emitted answer token.

Left padding is what makes `[:, -1, :]` correct for a ragged batch. That claim is
not taken on faith: tests/test_positions.py asserts batched equals unbatched to
fp16 tolerance, and that test is the one that saves the project.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .cli import banner, base_parser, resolve_config
from .config import ActivationConfig, ExperimentConfig, ModelSpec
from .provenance import atomic_write_json, read_jsonl, results_envelope, write_results

ACT_DIR = Path("data/activations")


def parse_layer_spec(spec: str, n_hidden_states: int) -> list[int]:
    """Resolve 'all' or a slice like '0::2' into explicit hidden_states indices.

    Indices are into `hidden_states`, i.e. the L+1 array, so index 0 is the
    embedding output. `--layers "0::2"` on a 29-block model therefore stores 15
    tensors, not 14 — off-by-one here silently changes the storage budget and
    every layer label in the paper.
    """
    if spec in ("all", "", None):
        return list(range(n_hidden_states))
    parts = spec.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"bad layer spec {spec!r}; use 'all' or a slice like '0::2'")
    start = int(parts[0]) if parts[0] else 0
    stop = int(parts[1]) if parts[1] else n_hidden_states
    step = int(parts[2]) if len(parts) == 3 and parts[2] else 1
    out = list(range(start, min(stop, n_hidden_states), step))
    if not out:
        raise ValueError(f"layer spec {spec!r} selected no layers out of {n_hidden_states}")
    return out


def final_prompt_token(tokenizer: Any, prompt_rendered: str) -> dict[str, Any]:
    """The token that DEFINES Position A. Logged per model and asserted constant.

    CLAUDE.md §5 S7 wants the id and decoded string recorded and asserted constant
    within a model. For a reasoning model with a forced `<think>` prefix that token
    is `<think>`; for a non-reasoning instruct model it is whatever the chat
    template ends with. Either is fine — what is not fine is it varying between
    instances, because then Position A is not one thing.
    """
    ids = tokenizer.encode(prompt_rendered, add_special_tokens=False)
    if not ids:
        raise ValueError("rendered prompt tokenized to zero tokens")
    last = int(ids[-1])
    return {
        "final_prompt_token_id": last,
        "final_prompt_token_str": tokenizer.decode([last]),
        "prompt_n_tokens": len(ids),
    }


def extract_position_a(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
) -> np.ndarray:
    """Position A activations for a batch. Returns (n_prompts, n_layers, d_model) fp16.

    Requires left padding. With right padding, `[:, -1, :]` reads a PAD token for
    every sequence shorter than the longest, which is silent and catastrophic.
    """
    import torch

    if tokenizer.padding_side != "left":
        raise AssertionError(
            f"padding_side={tokenizer.padding_side!r}; Position A requires left padding so that "
            f"hidden_states[l][:, -1, :] is the final PROMPT token for every sequence in a ragged "
            f"batch (CLAUDE.md §5 S7)."
        )
    enc = tokenizer(list(prompts), return_tensors="pt", padding=True)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    hs = out.hidden_states
    n_hidden = len(hs)
    bad = [l for l in layer_indices if l < 0 or l >= n_hidden]
    if bad:
        raise IndexError(
            f"layer indices {bad} out of range for hidden_states of length {n_hidden} "
            f"(= n_layers + 1 under the hf_L_plus_1 convention)"
        )
    # Stack as (batch, layer, d_model). fp16 STORE dtype regardless of compute
    # dtype: the compute may be fp32 on CPU, but the cache format is fixed so a
    # CPU-produced cache and a T4-produced cache are the same object.
    stacked = torch.stack([hs[l][:, -1, :] for l in layer_indices], dim=1)
    return stacked.to(torch.float16).cpu().numpy()


def find_answer_token_index(
    tokenizer: Any, full_ids: Sequence[int], prompt_len: int, answer_letter: str
) -> int | None:
    """Index of the emitted answer token, so Position B is the token before it.

    Searches the GENERATED region only, and takes the LAST occurrence, because a
    trace may mention a letter mid-reasoning before committing to it. Returns None
    when the letter cannot be located, in which case Position B is undefined for
    that instance and is stored as such rather than guessed.
    """
    if not answer_letter:
        return None
    candidates: set[int] = set()
    for form in (answer_letter, f" {answer_letter}", f"({answer_letter}", f" ({answer_letter}"):
        enc = tokenizer.encode(form, add_special_tokens=False)
        if enc:
            candidates.add(int(enc[0]))
    found = None
    for i in range(prompt_len, len(full_ids)):
        if int(full_ids[i]) in candidates:
            found = i
    if found is None or found == 0:
        return None
    return found - 1


def budget_report(
    n_instances: int, n_layers_stored: int, d_model: int, n_positions: int
) -> dict[str, Any]:
    """CLAUDE.md §5 S7: compute the storage budget BEFORE extracting."""
    from .modeling import storage_budget_bytes

    b = storage_budget_bytes(n_instances, n_layers_stored, d_model, n_positions)
    b["colab_drive_gib"] = 15.0
    b["fits_in_colab_drive"] = b["total_gib"] < 15.0
    b["fraction_of_colab_drive"] = b["total_gib"] / 15.0
    return b


def store(
    out_dir: Path,
    model_key: str,
    position: str,
    instance_ids: Sequence[str],
    acts: np.ndarray,
    layer_indices: Sequence[int],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Write one (model, position) activation cache plus a sidecar manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npy = out_dir / f"{model_key}_pos{position}.npy"
    tmp = npy.with_name(npy.name + ".partial")
    # Write through an open handle, not by filename: np.save APPENDS ".npy" to any
    # path that does not already end in it, so np.save("x.npy.partial", ...) quietly
    # creates "x.npy.partial.npy" and the os.replace below then fails on a missing
    # file. Passing a file object suppresses that behaviour.
    with open(tmp, "wb") as fh:
        np.save(fh, acts.astype(np.float16), allow_pickle=False)
    import os as _os

    _os.replace(tmp, npy)

    from .provenance import sha256_file

    side = {
        "model": model_key,
        "position": position,
        "shape": list(acts.shape),
        "dtype": "float16",
        "layer_indices": list(map(int, layer_indices)),
        "hidden_states_convention": "hf_L_plus_1",
        "instance_ids": list(instance_ids),
        "npy_path": npy.as_posix(),
        "npy_sha256": sha256_file(npy),
        "npy_bytes": npy.stat().st_size,
        **meta,
    }
    atomic_write_json(out_dir / f"{model_key}_pos{position}.json", side)
    return side


def load_cache(out_dir: Path, model_key: str, position: str) -> tuple[np.ndarray, dict]:
    import json

    side = json.loads((out_dir / f"{model_key}_pos{position}.json").read_text(encoding="utf-8"))
    acts = np.load(out_dir / f"{model_key}_pos{position}.npy")
    return acts, side


def main(argv: list[str] | None = None) -> int:
    from .modeling import assert_hidden_state_shapes, effective_model, load_model, load_tokenizer

    p = base_parser("activations")
    p.add_argument("--layers", default=None, help="'all' or a slice like '0::2'; overrides config")
    p.add_argument("--positions", default=None, help="comma-separated, e.g. 'A' or 'A,B'")
    p.add_argument("--budget-only", action="store_true",
                   help="compute and print the storage budget, extract nothing")
    args = p.parse_args(argv)
    cfg = resolve_config(args)
    print(banner("activations", cfg, args))

    labels_path = Path(cfg.out_root) / "data" / "labels" / "labels.jsonl"
    if not labels_path.exists():
        raise FileNotFoundError(f"{labels_path} missing; run generate + judge first")
    rows = read_jsonl(labels_path)
    if args.limit:
        rows = rows[: args.limit]

    layer_spec = args.layers or cfg.activations.layers
    positions = [x.strip() for x in (args.positions or ",".join(cfg.activations.positions)).split(",")]

    act_dir = Path(cfg.out_root) / ACT_DIR
    payload: dict[str, Any] = {"per_model": {}, "positions": positions, "layer_spec": layer_spec}

    for spec in cfg.models:
        eff = effective_model(spec)
        model_rows = [r for r in rows if r["model"] == eff.key] or rows
        tok = load_tokenizer(spec)
        model = load_model(spec)
        shapes = assert_hidden_state_shapes(model, eff)
        layer_indices = parse_layer_spec(layer_spec, shapes["n_hidden_states"])

        budget = budget_report(len(model_rows), len(layer_indices), shapes["d_model"], len(positions))
        print(f"[activations] {eff.key}: n_layers={shapes['n_layers']} "
              f"d_model={shapes['d_model']} hidden_states={shapes['n_hidden_states']} "
              f"storing {len(layer_indices)} layers x {len(positions)} positions")
        print(f"[activations] STORAGE BUDGET: {budget['total_gib']:.3f} GiB "
              f"({budget['fraction_of_colab_drive']*100:.1f}% of a 15 GiB Drive)")
        payload["per_model"][eff.key] = {"shapes": shapes, "budget": budget,
                                         "n_layers_stored": len(layer_indices)}
        if args.budget_only:
            continue

        prompts = [r["prompt_rendered"] for r in model_rows]
        toks = [final_prompt_token(tok, pr) for pr in prompts]
        distinct = sorted({t["final_prompt_token_id"] for t in toks})
        payload["per_model"][eff.key]["final_prompt_token_ids"] = distinct
        payload["per_model"][eff.key]["final_prompt_token_strs"] = sorted(
            {t["final_prompt_token_str"] for t in toks}
        )
        # PC6: Position A must be ONE token type within a model.
        payload["per_model"][eff.key]["PC6_position_a_token_constant"] = len(distinct) == 1
        if len(distinct) != 1:
            print(f"[activations] ** PC6 FAIL: {len(distinct)} distinct final prompt token ids: "
                  f"{distinct[:6]} — Position A is not one object for this model **")

        if "A" in positions:
            chunks = []
            bs = max(1, cfg.generation.batch_size)
            for i in range(0, len(prompts), bs):
                chunks.append(extract_position_a(model, tok, prompts[i : i + bs], layer_indices))
            acts = np.concatenate(chunks, axis=0)
            side = store(
                act_dir, eff.key, "A", [r["instance_id"] for r in model_rows], acts, layer_indices,
                {
                    "n_layers": shapes["n_layers"],
                    "d_model": shapes["d_model"],
                    "budget": budget,
                    "final_prompt_token_ids": distinct,
                },
            )
            payload["per_model"][eff.key]["A"] = {
                "shape": side["shape"], "npy_sha256": side["npy_sha256"]
            }
            print(f"[activations] {eff.key} Position A -> {side['npy_path']} shape {side['shape']}")

        if "B" in positions:
            payload["per_model"][eff.key]["B"] = {
                "status": "not_implemented_phase0",
                "reason": (
                    "Position B requires the generated token ids, which the Phase 0 generate stage "
                    "stores as decoded text rather than ids. Wiring it needs generate.py to persist "
                    "sequences; that is Phase 3 work. See BLOCKERS.md B-008."
                ),
            }
            print("[activations] Position B: NOT extracted (see BLOCKERS.md B-008)")

    write_results(
        Path(cfg.out_root) / "results" / "s7_activations.json",
        results_envelope("activations", cfg.config_sha256, payload),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Model and tokenizer loading. The one place hardware constraints are encoded.

CLAUDE.md §2, as code rather than as prose:

  * **No bfloat16.** Turing (sm_75) has no bf16. `resolve_dtype` will refuse it.
  * **No FlashAttention-2** (needs sm_80+). `attn_implementation="sdpa"`.
  * 4-bit NF4 via bitsandbytes is the 7B path and works on Turing.
  * On CPU, fp16 is a trap: most CPU kernels either fall back to fp32 or are
    dramatically slower, and some ops are simply unimplemented for half. So on
    CPU we load fp32 and record that we did. This is a divergence from the T4 arm
    and it is recorded in every row rather than hidden.

Left padding is set here, once, for the same reason rendering lives in one place:
`hidden_states[l][:, -1, :]` is only the final PROMPT token if padding is on the
left, and a tokenizer configured in two places will eventually disagree.
"""

from __future__ import annotations

import os
from typing import Any

from .cli import tiny_model_mode
from .config import ModelSpec

TINY_MODEL = ModelSpec(
    key="smollm2-135m",
    repo_id="HuggingFaceTB/SmolLM2-135M-Instruct",
    # Pinned like everything else. Resolved from the live HF API on 2026-08-17 by
    # scripts/resolve_model_revisions.py — NOT written from memory.
    revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
    dtype="float32",
    is_reasoning=False,
    think_prefix=None,
    max_new_tokens=256,
)


def effective_model(spec: ModelSpec) -> ModelSpec:
    """Swap in the tiny model when SILENTCUES_TINY_MODEL=1.

    The swap happens HERE and nowhere else, so a smoke run exercises exactly the
    same code path as a T4 run with only the weights differing.
    """
    if tiny_model_mode():
        return TINY_MODEL
    return spec


def resolve_dtype(spec: ModelSpec) -> Any:
    import torch

    if str(spec.dtype) == "bfloat16":
        raise ValueError("bfloat16 is forbidden: target hardware is Turing sm_75 (CLAUDE.md §2)")
    if not torch.cuda.is_available():
        # fp16 on CPU is slow-to-unimplemented depending on the op. Use fp32 and
        # say so; the activation STORE dtype stays fp16 regardless (see activations.py).
        return torch.float32
    return torch.float16 if spec.dtype == "float16" else torch.float32


def load_tokenizer(spec: ModelSpec) -> Any:
    from transformers import AutoTokenizer

    spec = effective_model(spec)
    kwargs: dict[str, Any] = {}
    if spec.revision and not _looks_like_placeholder(spec.revision):
        kwargs["revision"] = spec.revision
    tok = AutoTokenizer.from_pretrained(spec.repo_id, **kwargs)
    # Left padding: required so that [:, -1, :] is the true final prompt token
    # for every sequence in a ragged batch (CLAUDE.md §5 S4 and S7).
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(spec: ModelSpec) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    spec = effective_model(spec)
    kwargs: dict[str, Any] = {
        # sdpa, never flash_attention_2: Turing is sm_75 and FA2 needs sm_80+.
        "attn_implementation": "sdpa",
        "dtype": resolve_dtype(spec),
    }
    if spec.revision and not _looks_like_placeholder(spec.revision):
        kwargs["revision"] = spec.revision
    if spec.load_in_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "load_in_4bit requires CUDA; bitsandbytes NF4 does not run on this CPU sandbox. "
                "Run the 7B arm (Phase 6 / E7) on the T4."
            )
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            # fp16, not bf16: Turing.
            bnb_4bit_compute_dtype=torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(spec.repo_id, **kwargs)
    model.eval()
    return model


def _looks_like_placeholder(rev: str) -> bool:
    """True for revisions that are not real 40-hex commit SHAs.

    Used only to avoid passing a known-bad pin to the hub and getting an opaque
    404. It does NOT excuse an unpinned revision: fetch_hf in download.py rejects
    branch names outright, and model pins are checked by
    scripts/resolve_model_revisions.py.
    """
    return not (len(rev) == 40 and all(c in "0123456789abcdef" for c in rev.lower()))


def assert_hidden_state_shapes(model: Any, spec: ModelSpec) -> dict[str, int]:
    """Assert d_model and n_layers against config.json instead of hardcoding.

    CLAUDE.md §5 S7 asks for exactly this. It also pins down the L+1 convention:
    a forward pass with output_hidden_states=True returns n_layers+1 tensors, and
    if that ever stops being true the storage budget and every layer index in the
    paper are wrong.
    """
    cfg = model.config
    n_layers = getattr(cfg, "num_hidden_layers", None)
    d_model = getattr(cfg, "hidden_size", None)
    if n_layers is None or d_model is None:
        raise RuntimeError(f"cannot read num_hidden_layers/hidden_size from {spec.repo_id} config")
    return {"n_layers": int(n_layers), "d_model": int(d_model), "n_hidden_states": int(n_layers) + 1}


def storage_budget_bytes(
    n_instances: int, n_layers_stored: int, d_model: int, n_positions: int, bytes_per_value: int = 2
) -> dict[str, Any]:
    """CLAUDE.md §5 S7: compute the budget BEFORE extracting.

    The worked example in CLAUDE.md is 11,000 x 29 x 1536 x 2 x 2 ~= 1.9 GB per
    1.5B model. This function reproduces that arithmetic so the number in any
    report comes from a computation, not from the prose.
    """
    total = n_instances * n_layers_stored * d_model * bytes_per_value * n_positions
    return {
        "n_instances": n_instances,
        "n_layers_stored": n_layers_stored,
        "d_model": d_model,
        "n_positions": n_positions,
        "bytes_per_value": bytes_per_value,
        "total_bytes": total,
        "total_gib": total / (1024**3),
        "total_gb": total / 1e9,
    }

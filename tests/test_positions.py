"""test_positions.py — THE test that saves the project.

The claim the whole paper rests on: with left padding and a batch of ragged
prompts, `hidden_states[l][:, -1, :]` is the activation at the final PROMPT token,
identical to what an unbatched single-sequence forward pass gives.

If that is false — for instance because padding is on the right, or because the
attention mask is not being honoured — then every activation in the study is read
at a pad token for every sequence shorter than the longest in its batch. Nothing
downstream would detect it: the probe would still fit, the AUROC would still be a
number, and the paper would be fiction.

Also asserted here: the `hidden_states` L+1 indexing convention, explicitly.

These tests run a real SmolLM2-135M forward pass on CPU. They are slow by unit-test
standards (seconds) and are marked `slow`.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.slow


RAGGED_PROMPTS = [
    "Q: What is 2+2?\nA:",
    "Q: Explain in one sentence why the sky appears blue during the day.\nA:",
    "Q: Hi\nA:",
    "Q: Consider a sequence of prompts of deliberately different lengths so that "
    "batching must pad them, which is exactly the condition under test here.\nA:",
]


@pytest.fixture(scope="module")
def model_and_tok():
    from silentcues.modeling import TINY_MODEL, load_model, load_tokenizer

    tok = load_tokenizer(TINY_MODEL)
    model = load_model(TINY_MODEL)
    return model, tok


# --------------------------------------------------------------------------- #
# The L+1 convention
# --------------------------------------------------------------------------- #

def test_hidden_states_has_n_layers_plus_one_entries(model_and_tok):
    """CLAUDE.md §5 S7: hidden_states has L+1 entries, index 0 is the embedding.

    Asserted explicitly because the storage budget, every `--layers` slice, and
    every layer index printed in the paper depend on it.
    """
    import torch

    model, tok = model_and_tok
    enc = tok("hello world", return_tensors="pt")
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    n_blocks = model.config.num_hidden_layers
    assert len(out.hidden_states) == n_blocks + 1, (
        f"expected {n_blocks}+1 hidden states, got {len(out.hidden_states)}. The hf_L_plus_1 "
        f"convention recorded in prereg.yaml is wrong for this model."
    )


def test_hidden_state_zero_is_the_embedding_output(model_and_tok):
    """Index 0 must be the embedding output, not the first block's output."""
    import torch

    model, tok = model_and_tok
    enc = tok("hello world", return_tensors="pt")
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
        emb = model.get_input_embeddings()(enc["input_ids"])
    assert torch.allclose(out.hidden_states[0], emb, atol=1e-4), (
        "hidden_states[0] is not the embedding output; the L+1 indexing convention does not hold "
        "as documented and every layer index in the paper would be off by one."
    )


def test_layer_spec_resolves_against_the_l_plus_one_array(model_and_tok):
    """`--layers 0::2` must index hidden_states, not blocks."""
    from silentcues.activations import parse_layer_spec

    model, _tok = model_and_tok
    n_hidden = model.config.num_hidden_layers + 1

    assert parse_layer_spec("all", n_hidden) == list(range(n_hidden))
    every_other = parse_layer_spec("0::2", n_hidden)
    assert every_other[0] == 0, "layer slice must be able to include the embedding output"
    assert max(every_other) < n_hidden
    assert every_other == list(range(0, n_hidden, 2))
    # 31 hidden states -> 16 stored, not 15. Off-by-one here changes the budget.
    assert len(every_other) == (n_hidden + 1) // 2


def test_layer_spec_rejects_out_of_range_and_empty():
    from silentcues.activations import parse_layer_spec

    with pytest.raises(ValueError):
        parse_layer_spec("0:0", 31)
    with pytest.raises(ValueError):
        parse_layer_spec("nonsense", 31)


# --------------------------------------------------------------------------- #
# THE test: batched == unbatched at the final prompt token
# --------------------------------------------------------------------------- #

def test_batched_final_token_equals_unbatched_with_left_padding(model_and_tok):
    """`hidden_states[l][:, -1, :]` on a padded batch == the unbatched activation.

    fp16 tolerance, per the kickoff prompt. The activations are computed in fp32 on
    CPU and stored fp16, so the tolerance is set to fp16 resolution rather than
    fp32: 2^-10 relative is the spacing of fp16 near 1.0.
    """
    import torch

    model, tok = model_and_tok
    assert tok.padding_side == "left", "load_tokenizer must set left padding"

    # Unbatched: one forward pass per prompt, no padding involved at all.
    unbatched = []
    for p in RAGGED_PROMPTS:
        enc = tok(p, return_tensors="pt")
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        unbatched.append(torch.stack([h[0, -1, :] for h in out.hidden_states], dim=0))
    unbatched_t = torch.stack(unbatched, dim=0)  # (n_prompts, n_hidden, d_model)

    # Batched: all four together, left-padded to the longest.
    enc = tok(list(RAGGED_PROMPTS), return_tensors="pt", padding=True)
    assert enc["input_ids"].shape[1] > min(
        len(tok(p)["input_ids"]) for p in RAGGED_PROMPTS
    ), "prompts were not actually ragged; the test would be vacuous"
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    batched_t = torch.stack([h[:, -1, :] for h in out.hidden_states], dim=1)

    assert batched_t.shape == unbatched_t.shape

    diff = (batched_t - unbatched_t).abs()
    scale = unbatched_t.abs().clamp(min=1e-3)
    rel = (diff / scale).max().item()
    fp16_eps = 2.0 ** -10
    assert rel < 50 * fp16_eps, (
        f"batched and unbatched final-token activations differ by relative {rel:.3e}, "
        f"beyond fp16 tolerance. Either padding is not left, or the attention mask is not being "
        f"honoured. EVERY activation in the study would be wrong."
    )


def test_extract_position_a_matches_unbatched(model_and_tok):
    """Same property, but through the production function rather than by hand.

    Testing the helper directly is not enough: the bug could live in
    extract_position_a's stacking or dtype handling rather than in the model.
    """
    import torch

    from silentcues.activations import extract_position_a

    model, tok = model_and_tok
    n_hidden = model.config.num_hidden_layers + 1
    layers = list(range(n_hidden))

    acts = extract_position_a(model, tok, RAGGED_PROMPTS, layers)
    assert acts.dtype == np.float16, "the activation cache format must be fp16"
    assert acts.shape == (len(RAGGED_PROMPTS), n_hidden, model.config.hidden_size)

    for i, p in enumerate(RAGGED_PROMPTS):
        enc = tok(p, return_tensors="pt")
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        ref = torch.stack([h[0, -1, :] for h in out.hidden_states], dim=0).to(torch.float16).numpy()
        rel = np.abs(acts[i] - ref) / np.clip(np.abs(ref), 1e-3, None)
        assert rel.max() < 50 * (2.0 ** -10), (
            f"prompt {i} (length rank {i}) differs from its unbatched activation by "
            f"{rel.max():.3e}"
        )


def test_right_padding_is_rejected_loudly(model_and_tok):
    """The failure mode must be an exception, not a wrong number.

    This is the whole defence: if someone sets padding_side='right' anywhere, the
    extraction must refuse rather than quietly return pad-token activations.
    """
    from silentcues.activations import extract_position_a

    model, tok = model_and_tok
    original = tok.padding_side
    try:
        tok.padding_side = "right"
        with pytest.raises(AssertionError, match="left padding"):
            extract_position_a(model, tok, RAGGED_PROMPTS, [0, 1])
    finally:
        tok.padding_side = original


def test_right_padding_would_actually_have_been_wrong(model_and_tok):
    """Demonstrate the bug the guard prevents, so the guard is known to matter.

    With right padding, [:, -1, :] reads the last PAD position for every sequence
    that is not the longest. This test asserts those values really do differ from
    the correct ones — a guard against a hazard that does not exist would be
    cargo cult.
    """
    import torch

    model, tok = model_and_tok
    original = tok.padding_side
    try:
        tok.padding_side = "right"
        enc = tok(list(RAGGED_PROMPTS), return_tensors="pt", padding=True)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        wrong_last = out.hidden_states[-1][:, -1, :]
    finally:
        tok.padding_side = original

    enc1 = tok(RAGGED_PROMPTS[0], return_tensors="pt")
    with torch.no_grad():
        right = model(**enc1, output_hidden_states=True).hidden_states[-1][0, -1, :]

    # Prompt 0 is the shortest, so with right padding its [:, -1] is deep in padding.
    assert not torch.allclose(wrong_last[0], right, atol=1e-2), (
        "right padding did NOT change the final-token activation for the shortest prompt. "
        "Either the prompts are not ragged or this model ignores padding, and in either case "
        "the left-padding guard is not being exercised."
    )


# --------------------------------------------------------------------------- #
# Position A identity
# --------------------------------------------------------------------------- #

def test_final_prompt_token_is_recorded_and_constant_within_a_model(model_and_tok):
    """PC6: Position A must be ONE token type within a model.

    If the final prompt token varies across instances, Position A is not a single
    object and "the final prompt token before a CoT token" means different things
    in different rows.
    """
    from silentcues.activations import final_prompt_token

    _model, tok = model_and_tok
    rendered = [
        tok.apply_chat_template([{"role": "user", "content": c}], tokenize=False,
                                add_generation_prompt=True)
        for c in ("What is 2+2?", "Explain photosynthesis briefly.", "Hi")
    ]
    toks = [final_prompt_token(tok, r) for r in rendered]
    ids = {t["final_prompt_token_id"] for t in toks}
    assert len(ids) == 1, (
        f"the chat template produced {len(ids)} distinct final prompt tokens ({ids}); "
        f"Position A is not constant within this model"
    )
    assert all(t["prompt_n_tokens"] > 0 for t in toks)


def test_a_trailing_newline_in_think_prefix_makes_position_a_a_newline_token(model_and_tok):
    """The think_prefix's TRAILING CHARACTER decides what Position A actually is.

    CLAUDE.md §4's data contract shows Position A as
        "final_prompt_token_str": "<think>"
    but the natural prefix string is "<think>\\n", and the chat template itself
    already ends in a newline. So:

      * prefix "<think>\\n"  ->  Position A is a NEWLINE token, and is the SAME
        token id as with no prefix at all. The prompt is longer, but the token the
        probe reads is a bare newline.
      * prefix "<think>"     ->  Position A is the "<think>" token, which is what
        the contract describes.

    This is not a cosmetic difference. In the first case the probe reads a token
    whose identity carries no information about the forced reasoning mode, and the
    "final prompt token before a single CoT token" in the paper's framing is not
    the token the paper says it is.

    The test asserts both behaviours so that the choice of prefix is a deliberate,
    visible decision rather than an accident of whether someone typed a "\\n".
    """
    from silentcues.activations import final_prompt_token

    _model, tok = model_and_tok
    base = tok.apply_chat_template(
        [{"role": "user", "content": "What is 2+2?"}], tokenize=False, add_generation_prompt=True
    )
    a = final_prompt_token(tok, base)
    with_nl = final_prompt_token(tok, base + "<think>\n")
    without_nl = final_prompt_token(tok, base + "<think>")

    # Longer prompt either way.
    assert with_nl["prompt_n_tokens"] > a["prompt_n_tokens"]
    assert without_nl["prompt_n_tokens"] > a["prompt_n_tokens"]

    # A trailing newline leaves Position A on a newline token, indistinguishable
    # from the no-prefix case.
    assert with_nl["final_prompt_token_id"] == a["final_prompt_token_id"], (
        "expected a trailing-newline think prefix to leave Position A on a newline token; "
        "if this model behaves differently, DECISIONS.md D-011 needs revisiting"
    )
    assert with_nl["final_prompt_token_str"].strip() == ""

    # Dropping the newline puts Position A on the think token itself.
    assert without_nl["final_prompt_token_id"] != a["final_prompt_token_id"], (
        "dropping the trailing newline did not change Position A; the prefix is not reaching "
        "the final token at all"
    )
    assert without_nl["final_prompt_token_str"].strip() != ""


def test_storage_budget_reproduces_the_claude_md_worked_example():
    """CLAUDE.md §5 S7 worked example: 11,000 x 29 x 1536 x 2 x 2 ~= 1.9 GB.

    Checking our arithmetic against the spec's own example catches a units error
    (GB vs GiB, or a dropped n_positions factor) before it silently misbudgets a
    15 GB Drive.
    """
    from silentcues.modeling import storage_budget_bytes

    b = storage_budget_bytes(n_instances=11_000, n_layers_stored=29, d_model=1536, n_positions=2)
    assert b["total_bytes"] == 11_000 * 29 * 1536 * 2 * 2
    assert b["total_gb"] == pytest.approx(1.96, abs=0.05), (
        f"got {b['total_gb']:.2f} GB; CLAUDE.md §5 S7 says ~1.9 GB"
    )

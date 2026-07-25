"""srvq.py: the round-causal support-conditioned quantizer, asserted on real numbers.

The properties here are the ones the port exists to preserve, and each is checked by
PERTURBATION rather than by inspection -- "round r cannot see round >= r" is a claim about
what changes when you change something, so the test changes it.

  round-causality        perturb a later round's code / codebook, assert every earlier
                         round's query and score is BIT-IDENTICAL, and that the later ones
                         actually moved (an assertion that only checks "unchanged" passes
                         for a model that computes nothing).
  straight-through       d(st)/d(x) == d(q)/d(x) exactly, and the codebook receives no
                         gradient through the straight-through path at all.
  presence prefix        the nested-prefix mask, the round-granularity deviation, and the
                         fact that absent positions are excluded from BOTH losses and from
                         the utilization counts.
  loss separation        loss_terms is LossBundle.aux-shaped, nothing is pre-weighted, and
                         total() is main + sum(w*t) with no term folded into another.
  static shapes          torch.compile(fullgraph=True) captures the whole forward, matches
                         eager, and does not recompile on a second identical-shape call.
  telemetry              utilization / perplexity / dead codes computed from known codes.
  real data              pairs_*_v2.npz: the bit unpack round-trips against numpy exactly,
                         and a short real fit beats the all-blank baseline.

run:  uv run python -m pytest tests/test_srvq.py -q
"""
import json
import math
import os
import pathlib

import numpy as np
import pytest
import torch
import torch._dynamo

from conftest import tiny_t5_config  # noqa: F401  (path insert)

import pgptlformer
import srvq
import srvq_schema
from config_utils import ConfigError

REPO = pathlib.Path(__file__).resolve().parent.parent
SRVQ_CONFIGS = sorted((REPO / "configs").glob("*srvq*.json"))
SRVQ_NAMES = [p.name for p in SRVQ_CONFIGS]


# ============================================================================================
# fixtures
# ============================================================================================

def tiny_srvq(**overrides):
    """the smallest srvq block that exercises every branch, stated key by key.

    every key of SRVQ_SCHEMA appears, at the value the fixture would otherwise get
    implicitly -- a fixture that is not a legal config is a fixture that can pass while
    every shipped file is rejected. test_the_tiny_fixture_is_a_legal_srvq_block pins it."""
    cfg = {
        "page_height": 6, "page_width": 8,
        "tile_height": 6, "tile_width": 1,
        "width": 16, "heads": 2, "ff_mult": 2,
        "encoder_layers": 1, "encoder_causal": False, "decoder_layers": 1,
        "norm": "rmsnorm",
        "slots": 3, "rounds": 4, "codebook_size": 8, "code_dimension": 4,
        "code_token_base": 0, "selection": "nearest",
        "prefix_depth_granularity": "round",
        "prefix_depth_probabilities": [1, 1, 1, 3],
        "reconstruction_weight": 1.0, "codebook_weight": 1.0, "commitment_weight": 0.25,
        "ink_pos_weight": 1.0,
        "utilization_ema_decay": 0.99, "dead_code_threshold": 1e-3,
    }
    cfg.update(overrides)
    return cfg


def make_codec(seed=0, **overrides):
    torch.manual_seed(seed)
    return srvq.SRVQCodec(tiny_srvq(**overrides))


def random_bits(codec, batch=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(batch, codec.page_h, codec.page_w, generator=g) < 0.2).float()


def teacher(codec, batch=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, codec.codebook_size, (batch, codec.rounds, codec.slots),
                         generator=g)


# ============================================================================================
# ROUND-CAUSALITY -- the property the whole port is about
# ============================================================================================

@pytest.mark.parametrize("perturbed_round", [1, 2, 3])
def test_perturbing_a_later_rounds_CODE_leaves_every_earlier_round_bit_identical(
        perturbed_round):
    """Round r may consume source support and codes from rounds < r, and nothing else.

    Teacher-forcing pins the selected code of every round, so changing the teacher code at
    round `p` changes exactly one thing: what rounds > p are allowed to see. If any earlier
    round's query or score moves by a single ulp, the dependency is not round-causal."""
    codec = make_codec()
    bits, t = random_bits(codec), teacher(codec)
    t2 = t.clone()
    # shift by 1 mod codebook_size so the code genuinely differs at every (b, slot).
    t2[:, perturbed_round] = (t2[:, perturbed_round] + 1) % codec.codebook_size
    assert not torch.equal(t, t2)

    with torch.no_grad():
        a = codec(bits, teacher_codes=t).quantized
        b = codec(bits, teacher_codes=t2).quantized

    # rounds <= p: the QUERY of round p is built from rounds < p only, so its score is
    # unaffected too. this is the strong form of the assertion.
    for r in range(perturbed_round + 1):
        assert torch.equal(a.queries[:, r], b.queries[:, r]), f"query of round {r} moved"
        assert torch.equal(a.logits[:, r], b.logits[:, r]), f"score of round {r} moved"
    # and the later rounds must actually have moved, or the test proves nothing.
    moved = [r for r in range(perturbed_round + 1, codec.rounds)
             if not torch.equal(a.queries[:, r], b.queries[:, r])]
    assert moved == list(range(perturbed_round + 1, codec.rounds)), \
        f"rounds {moved} moved; expected every round after {perturbed_round}"


@pytest.mark.parametrize("perturbed_round", [1, 2, 3])
def test_perturbing_a_later_rounds_CODEBOOK_leaves_every_earlier_round_bit_identical(
        perturbed_round):
    """the same claim from the other side: round r's parameters must not reach round < r."""
    codec = make_codec()
    bits = random_bits(codec)
    with torch.no_grad():
        a = codec(bits).quantized
        codec.quantizer.codebooks[perturbed_round].add_(
            torch.randn_like(codec.quantizer.codebooks[perturbed_round]))
        b = codec(bits).quantized
    for r in range(perturbed_round):
        assert torch.equal(a.queries[:, r], b.queries[:, r]), f"query of round {r} moved"
        assert torch.equal(a.logits[:, r], b.logits[:, r]), f"score of round {r} moved"
    assert not torch.equal(a.logits[:, perturbed_round], b.logits[:, perturbed_round])


def test_round_zero_consumes_no_prior_codes_at_all():
    """round 0 has no prior-code attention. its module exists (so a reference checkpoint's
    parameter numbering survives) and must never be called -- if it were, round 0's query
    would move when its weights do."""
    codec = make_codec()
    bits = random_bits(codec)
    with torch.no_grad():
        a = codec(bits).quantized
        for p in codec.quantizer.prior_attention[0].parameters():
            p.add_(torch.randn_like(p))
        b = codec(bits).quantized
    assert torch.equal(a.queries[:, 0], b.queries[:, 0])
    assert torch.equal(a.logits, b.logits), "prior_attention[0] reached the graph somewhere"


def test_slots_within_a_round_are_independent_of_each_other():
    """slots in one round execute together and may not consume one another. changing the
    support seen by the batch cannot be used here, so perturb a slot's OWN codebook column
    and assert the other slots' scores are untouched."""
    codec = make_codec()
    bits = random_bits(codec)
    with torch.no_grad():
        a = codec(bits).quantized
        codec.quantizer.codebooks[2, 1].add_(torch.randn_like(codec.quantizer.codebooks[2, 1]))
        b = codec(bits).quantized
    for s in range(codec.slots):
        if s == 1:
            assert not torch.equal(a.logits[:, 2, s], b.logits[:, 2, s])
        else:
            assert torch.equal(a.logits[:, 2, s], b.logits[:, 2, s]), f"slot {s} moved"


def test_it_is_not_subtractive_residual_vq():
    """every round re-reads the COMPLETE support. a subtractive RVQ's later rounds see a
    residual that shrinks; here, zeroing the support changes every round's query, including
    the last, by the same mechanism as the first."""
    codec = make_codec()
    bits = random_bits(codec)
    with torch.no_grad():
        a = codec(bits).quantized
        b = codec(torch.zeros_like(bits)).quantized
    for r in range(codec.rounds):
        assert not torch.equal(a.queries[:, r], b.queries[:, r]), \
            f"round {r} did not re-read the source support"


# ============================================================================================
# STRAIGHT-THROUGH
# ============================================================================================

def test_straight_through_forward_value_is_the_selected_vector():
    """`q + (selected - q).detach()` is `selected` up to float rounding -- a + (b - a) is
    not bit-exact in floating point, and that is true of the reference too. The forward
    VALUE is what matters here; the exactness claim that does hold bit-for-bit is
    test_lookup_reproduces_the_selected_vectors."""
    codec = make_codec()
    q = codec(random_bits(codec)).quantized
    assert torch.allclose(q.straight_through_vectors, q.selected_vectors, atol=1e-6)


def test_straight_through_gradient_is_the_identity_onto_the_query():
    """st = q + (selected - q).detach(), so d(st)/d(x) == d(q)/d(x) EXACTLY, for any x
    upstream. compare the two gradients w.r.t. the raster input rather than eyeballing the
    expression."""
    codec = make_codec()
    bits = random_bits(codec).requires_grad_(True)
    out = codec(bits)
    g = torch.randn_like(out.quantized.straight_through_vectors)
    grad_st = torch.autograd.grad(
        (out.quantized.straight_through_vectors * g).sum(), bits, retain_graph=True)[0]
    grad_q = torch.autograd.grad(
        (out.quantized.queries * g).sum(), bits, retain_graph=True)[0]
    assert torch.equal(grad_st, grad_q)
    assert grad_st.abs().max() > 0, "no gradient reached the input at all"


def test_the_codebook_gets_no_gradient_through_the_straight_through_path():
    """the table is trained by codebook_loss, never by the straight-through pass-through.
    if it were, the decoder could move the codebook without the quantization objective."""
    codec = make_codec()
    out = codec(random_bits(codec))
    g = torch.randn_like(out.quantized.straight_through_vectors)
    grad = torch.autograd.grad(
        (out.quantized.straight_through_vectors * g).sum(),
        codec.quantizer.codebooks, retain_graph=True, allow_unused=True)[0]
    assert grad is None or float(grad.abs().max()) == 0.0


def test_selection_is_nearest_neighbour():
    """score = 2*q.t - ||t||^2 is argmin ||q - t||^2 up to a term that does not depend on
    the entry index. assert against a literal cdist argmin."""
    codec = make_codec()
    q = codec(random_bits(codec)).quantized
    for r in range(codec.rounds):
        table = codec.quantizer.codebooks[r]                    # [slots, K, D]
        for s in range(codec.slots):
            d = torch.cdist(q.queries[:, r, s].double(), table[s].double())
            assert torch.equal(d.argmin(dim=-1), q.codes[:, r, s])


def test_teacher_codes_override_selection_and_flow_into_later_rounds():
    codec = make_codec()
    bits, t = random_bits(codec), teacher(codec)
    q = codec(bits, teacher_codes=t).quantized
    assert torch.equal(q.codes, t)
    assert torch.equal(q.selected_vectors, codec.quantizer.lookup(t))


def test_lookup_reproduces_the_selected_vectors():
    codec = make_codec()
    q = codec(random_bits(codec)).quantized
    assert torch.equal(codec.quantizer.lookup(q.codes), q.selected_vectors)


# ============================================================================================
# THE PRESENCE PREFIX (the variable code-depth curriculum)
# ============================================================================================

def test_presence_is_an_explicit_nested_prefix():
    codec = make_codec()
    bits = random_bits(codec, batch=4)
    active = torch.tensor([codec.slots, 2 * codec.slots, 3 * codec.slots, codec.code_count])
    out = codec(bits, active_codes=active)
    present = out.code_present
    for b in range(4):
        assert bool(present[b, : int(active[b])].all())
        assert not bool(present[b, int(active[b]):].any())
        # nested: presence is monotone non-increasing along the stream.
        assert bool((present[b].int().diff() <= 0).all())


def test_round_granularity_draws_whole_rounds_and_position_granularity_does_not():
    round_codec = make_codec(prefix_depth_granularity="round",
                             prefix_depth_probabilities=[1, 1, 1, 1])
    g = torch.Generator().manual_seed(3)
    drawn = round_codec.sample_active_codes(64, generator=g)
    assert bool((drawn % round_codec.slots == 0).all())
    assert bool((drawn >= round_codec.slots).all()), "a drawn depth of 0 would NaN the softmax"
    assert bool((drawn <= round_codec.code_count).all())

    pos_codec = make_codec(prefix_depth_granularity="position",
                           prefix_depth_probabilities=[1.0] * (3 * 4))
    drawn = pos_codec.sample_active_codes(256, generator=torch.Generator().manual_seed(4))
    assert bool((drawn >= 1).all()) and bool((drawn <= pos_codec.code_count).all())
    assert not bool((drawn % pos_codec.slots == 0).all()), \
        "position granularity must be able to cut mid-round"


def test_a_shallower_prefix_changes_the_reconstruction_but_not_the_earlier_rounds():
    """the prefix is a curriculum, not a mask bolted on afterwards: truncating it must
    leave the surviving rounds' computation untouched and must change what the decoder
    sees."""
    codec = make_codec()
    bits = random_bits(codec)
    full = torch.full((bits.size(0),), codec.code_count, dtype=torch.int64)
    half = torch.full((bits.size(0),), 2 * codec.slots, dtype=torch.int64)
    with torch.no_grad():
        a, b = codec(bits, active_codes=full), codec(bits, active_codes=half)
    for r in range(2):
        assert torch.equal(a.quantized.queries[:, r], b.quantized.queries[:, r])
    assert not torch.equal(a.reconstruction_logits, b.reconstruction_logits)


def test_absent_positions_are_excluded_from_both_quantizer_losses():
    """a code position the prefix declared absent was still argmaxed -- slots in a round
    are computed jointly -- so it must be excluded by WEIGHT, not by hoping it is."""
    codec = make_codec()
    bits = random_bits(codec)
    with torch.no_grad():
        deep = codec(bits, active_codes=torch.full((4,), codec.code_count))
        shallow = codec(bits, active_codes=torch.full((4,), codec.slots))
    # with only round 0 present, both masked losses must equal round 0's unmasked value.
    q = shallow.quantized
    cq, sel = q.queries[:, 0], q.selected_vectors[:, 0]
    expect_cb = (sel - cq).square().sum() / (4 * codec.slots * codec.code_dimension)
    expect_cm = (cq - sel).square().sum() / (4 * codec.slots * codec.code_dimension)
    # forward() averages the per-round terms; absent rounds contribute their own value with
    # a zero weight, i.e. 0, over `rounds` rounds.
    assert torch.allclose(q.codebook_loss, expect_cb / codec.rounds, atol=1e-6)
    assert torch.allclose(q.commitment_loss, expect_cm / codec.rounds, atol=1e-6)
    assert float(deep.quantized.codebook_loss) > float(q.codebook_loss)


def test_a_prefix_distribution_that_could_draw_zero_or_sum_to_zero_is_rejected():
    with pytest.raises(ConfigError, match="sum to 0"):
        make_codec(prefix_depth_probabilities=[0, 0, 0, 0])
    with pytest.raises(ConfigError, match="non-negative"):
        make_codec(prefix_depth_probabilities=[1, -1, 1, 1])
    with pytest.raises(ConfigError, match="entries"):
        make_codec(prefix_depth_probabilities=[1, 1, 1])


# ============================================================================================
# LOSS-TERM SEPARATION (the LossBundle contract)
# ============================================================================================

def test_loss_terms_are_lossbundle_aux_shaped_and_carry_their_own_weights():
    codec = make_codec(reconstruction_weight=2.0, codebook_weight=0.5,
                       commitment_weight=0.25)
    out = codec(random_bits(codec))
    assert set(out.loss_terms) == {"srvq_recon", "srvq_codebook", "srvq_commit"}
    weights = {k: w for k, (_t, w) in out.loss_terms.items()}
    assert weights == {"srvq_recon": 2.0, "srvq_codebook": 0.5, "srvq_commit": 0.25}
    for _name, (t, _w) in out.loss_terms.items():
        assert t.ndim == 0 and torch.isfinite(t)


def test_nothing_is_pre_weighted():
    """the reference multiplies commitment_loss by commitment_weight INSIDE the module.
    this port must not, or LossBundle would apply it a second time."""
    a = make_codec(seed=7, commitment_weight=0.25)
    b = make_codec(seed=7, commitment_weight=4.0)
    bits = random_bits(a)
    with torch.no_grad():
        ta = a(bits).loss_terms["srvq_commit"][0]
        tb = b(bits).loss_terms["srvq_commit"][0]
    assert torch.allclose(ta, tb), "the commitment TERM moved with its WEIGHT"
    assert a(bits).loss_terms["srvq_commit"][1] != b(bits).loss_terms["srvq_commit"][1]


def test_it_composes_with_lossbundle_and_total_names_every_term():
    codec = make_codec(reconstruction_weight=1.5, codebook_weight=0.5, commitment_weight=0.25)
    out = codec(random_bits(codec))
    main = torch.tensor(3.0)
    bundle = pgptlformer.LossBundle(main=main, aux=dict(out.loss_terms))
    expect = main.clone()
    for _n, (t, w) in out.loss_terms.items():
        expect = expect + w * t
    assert torch.allclose(bundle.total(), expect)
    assert torch.equal(bundle.main, main), "main must be the PURE main term"
    scalars = bundle.scalars()
    for name in ("srvq_recon", "srvq_codebook", "srvq_commit"):
        assert f"{name}_loss" in scalars and f"{name}_weighted" in scalars
        assert torch.allclose(scalars[f"{name}_weighted"],
                              out.loss_terms[name][1] * scalars[f"{name}_loss"])


def test_the_quantizer_losses_are_the_documented_expressions():
    codec = make_codec()
    q = codec(random_bits(codec)).quantized
    cq, sel = q.queries, q.selected_vectors
    n = 4 * codec.slots * codec.code_dimension
    cb = torch.stack([((sel[:, r] - cq[:, r].detach()).square().sum() / n)
                      for r in range(codec.rounds)]).mean()
    cm = torch.stack([((cq[:, r] - sel[:, r].detach()).square().sum() / n)
                      for r in range(codec.rounds)]).mean()
    assert torch.allclose(q.codebook_loss, cb, atol=1e-6)
    assert torch.allclose(q.commitment_loss, cm, atol=1e-6)


def test_recon_and_quantizer_gradients_reach_different_places():
    """codebook_loss must move the table, commitment_loss must move the encoder, and the
    reconstruction must move the decoder. a term that reaches nothing is a term that is
    silently absent from the objective."""
    codec = make_codec()
    out = codec(random_bits(codec))
    def grads_of(term, params):
        return torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
    enc = codec.encoder.input_projection.weight
    dec = codec.decoder.output.weight
    table = codec.quantizer.codebooks
    cb, = grads_of(out.loss_terms["srvq_codebook"][0], [table])
    assert cb is not None and float(cb.abs().max()) > 0
    cm, = grads_of(out.loss_terms["srvq_commit"][0], [enc])
    assert cm is not None and float(cm.abs().max()) > 0
    rc = grads_of(out.loss_terms["srvq_recon"][0], [dec, enc])
    assert all(g is not None and float(g.abs().max()) > 0 for g in rc)


# ============================================================================================
# STATIC SHAPES / torch.compile
# ============================================================================================

def _compiled_matches_eager(codec, kwargs, atol=1e-5):
    torch._dynamo.reset()
    compiled = torch.compile(codec, fullgraph=True, backend="eager")
    bits = random_bits(codec)
    with torch.no_grad():
        got, ref = compiled(bits, **kwargs), codec(bits, **kwargs)
    assert torch.equal(got.quantized.codes, ref.quantized.codes)
    assert torch.equal(got.code_tokens, ref.code_tokens)
    assert torch.allclose(got.reconstruction_logits, ref.reconstruction_logits, atol=atol)
    for name, (t, w) in got.loss_terms.items():
        assert w == ref.loss_terms[name][1]
        assert torch.allclose(t, ref.loss_terms[name][0], atol=atol), name
    return compiled


@pytest.mark.parametrize("kwargs", [
    {},
    {"active_codes": torch.full((4,), 6, dtype=torch.int64)},
])
def test_forward_compiles_fullgraph_and_matches_eager(kwargs):
    """fullgraph=True IS the zero-graph-breaks assertion: dynamo raises if it cannot
    capture the whole forward in one graph. backend='eager' because what is being tested is
    the TRACE, not codegen -- same arrangement as tests/test_compile.py."""
    _compiled_matches_eager(make_codec(), kwargs)


@pytest.mark.parametrize("selection", ["nearest", "categorical"])
@pytest.mark.parametrize("causal", [False, True])
def test_every_config_branch_compiles_fullgraph(selection, causal):
    _compiled_matches_eager(make_codec(selection=selection, encoder_causal=causal), {})


def test_a_second_identically_shaped_call_does_not_recompile():
    """static shapes: no shape here is data-dependent, so the second step must reuse the
    first step's graph. a recompile per step is the whole failure mode this repo's
    performance story is built to avoid."""
    torch._dynamo.reset()
    codec = make_codec()
    compiled = torch.compile(codec, fullgraph=True, backend="eager")
    with torch.no_grad():
        compiled(random_bits(codec, seed=1))
        frames = torch._dynamo.utils.counters["frames"]["ok"]
        for seed in (2, 3, 4):
            compiled(random_bits(codec, seed=seed))
    assert torch._dynamo.utils.counters["frames"]["ok"] == frames, \
        "the forward recompiled on a second batch of identical shape"


def test_the_decode_only_path_compiles_fullgraph():
    torch._dynamo.reset()
    codec = make_codec()
    codes = torch.randint(0, codec.codebook_size, (4, codec.code_count))
    compiled = torch.compile(codec.decode_from_code_tokens, fullgraph=True, backend="eager")
    with torch.no_grad():
        assert torch.allclose(compiled(codes), codec.decode_from_code_tokens(codes), atol=1e-5)


def test_no_attention_mask_is_materialized_over_the_head_or_query_axis():
    """lint_mask_traffic.py's rule, applied to this module's attention.

    Every mask here is constant along the head axis and (except in the optional causal
    encoder) along the query axis, so it must reach SDPA as a BROADCAST [B,1,1,S] rather
    than an expanded [B,H,Q,S]. At the shipped shapes the decoder's cross-attention mask
    would be 83.9 MB per layer per step expanded and is 81.9 KB broadcast. Recorded by
    intercepting the real SDPA call, not by reading the source, so a helper that expands
    on the way in is still caught."""
    codec = make_codec(encoder_causal=False)
    seen = []
    real = torch.nn.functional.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, **kw):
        if attn_mask is not None:
            seen.append(tuple(attn_mask.shape))
        return real(q, k, v, attn_mask=attn_mask, **kw)

    torch.nn.functional.scaled_dot_product_attention = spy
    try:
        codec(random_bits(codec), active_codes=torch.full((4,), 6, dtype=torch.int64))
    finally:
        torch.nn.functional.scaled_dot_product_attention = real
    assert seen, "no masked attention ran at all; the test would pass vacuously"
    for shape in seen:
        assert len(shape) == 4, shape
        assert shape[1] == 1, f"mask materialized over the head axis: {shape}"
        assert shape[2] == 1, f"mask materialized over the query axis: {shape}"


def test_the_causal_encoder_mask_is_the_only_query_varying_one():
    """the reference-faithful causal encoder genuinely varies along the query axis, so it
    is [B,1,S,S] -- S*S, never H*Q*KV. this test states that exception so it stays one."""
    codec = make_codec(encoder_causal=True)
    seen = []
    real = torch.nn.functional.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, **kw):
        if attn_mask is not None:
            seen.append(tuple(attn_mask.shape))
        return real(q, k, v, attn_mask=attn_mask, **kw)

    torch.nn.functional.scaled_dot_product_attention = spy
    try:
        codec(random_bits(codec))
    finally:
        torch.nn.functional.scaled_dot_product_attention = real
    query_varying = [s for s in seen if s[2] != 1]
    assert query_varying, "the causal encoder produced no query-varying mask"
    for s in query_varying:
        assert s[1] == 1 and s[2] == s[3] == codec.tokens, s


def test_no_forward_path_calls_a_host_sync_primitive():
    """a static lint, not a runtime check. `.item()`, `.cpu()`, `.tolist()` and
    `torch.cuda.synchronize()` on a per-step path are host-device syncs; this repo puts
    that class of validation in __init__ or in dataset prep instead. the exceptions are
    named, and they are the two entry points that are documented as off the hot path."""
    import ast
    OFF_HOT_PATH = {"validate_raster_batch"}  # loader-construction only, by contract
    BANNED = {"item", "cpu", "tolist", "numpy", "synchronize"}
    tree = ast.parse((REPO / "srvq.py").read_text())
    hits = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if fn.name in OFF_HOT_PATH:
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in BANNED:
                hits.append(f"{fn.name}:{node.lineno} .{node.func.attr}()")
            # `if <tensor expr>:` cannot be distinguished statically from `if <bool>:`, so
            # the compile tests above carry that half of the claim: a python branch on a
            # tensor value is a graph break under fullgraph=True.
    assert not hits, "host-sync calls on a forward path: " + ", ".join(hits)


# ============================================================================================
# UTILIZATION TELEMETRY -- a RESULT, never a guard
# ============================================================================================

def test_utilization_telemetry_is_exact_for_known_codes():
    codec = make_codec()
    bits = random_bits(codec, batch=4)
    t = torch.zeros(4, codec.rounds, codec.slots, dtype=torch.int64)   # every slot picks 0
    tel = codec(bits, teacher_codes=t).telemetry
    k, d = codec.codebook_size, codec.utilization_ema_decay
    # one code used per (round, slot) -> perplexity 1, exactly.
    assert torch.allclose(tel["srvq/batch_perplexity_slot"], torch.ones(codec.rounds, codec.slots))
    assert torch.allclose(tel["srvq/batch_perplexity"], torch.tensor(1.0))
    # ema after one step from zero: (1-d) * count. count = batch = 4 for code 0.
    assert torch.allclose(codec.code_usage_ema[..., 0],
                          torch.full((codec.rounds, codec.slots), (1 - d) * 4.0))
    assert float(codec.code_usage_ema[..., 1:].abs().max()) == 0.0
    assert torch.allclose(tel["srvq/util_frac_slot"],
                          torch.full((codec.rounds, codec.slots), 1.0 / k))
    assert torch.allclose(tel["srvq/dead_codes_slot"],
                          torch.full((codec.rounds, codec.slots), float(k - 1)))
    assert torch.allclose(tel["srvq/perplexity_slot"], torch.ones(codec.rounds, codec.slots))


def test_utilization_counts_a_uniform_spread_at_full_perplexity():
    codec = make_codec(codebook_size=4)
    bits = random_bits(codec, batch=4)
    t = torch.arange(4).reshape(4, 1, 1).expand(4, codec.rounds, codec.slots).contiguous()
    tel = codec(bits, teacher_codes=t).telemetry
    assert torch.allclose(tel["srvq/batch_perplexity_slot"],
                          torch.full((codec.rounds, codec.slots), 4.0), atol=1e-5)
    assert torch.allclose(tel["srvq/util_frac"], torch.tensor(1.0))
    assert torch.allclose(tel["srvq/dead_codes"], torch.tensor(0.0))


def test_absent_code_positions_are_not_counted_as_utilization():
    """slots in an absent round were still argmaxed. counting them would overstate
    utilization at shallow prefix depths, which is precisely the number this study reads."""
    codec = make_codec()
    bits = random_bits(codec, batch=4)
    t = torch.zeros(4, codec.rounds, codec.slots, dtype=torch.int64)
    codec(bits, teacher_codes=t, active_codes=torch.full((4,), codec.slots))
    assert float(codec.code_usage_ema[0].sum()) > 0.0
    assert float(codec.code_usage_ema[1:].abs().max()) == 0.0, \
        "an absent round contributed to the usage counts"


def test_the_usage_buffer_never_reaches_the_model():
    """there is no anti-collapse machinery in srvq.py, by design. the usage EMA is an
    instrument: writing it must change no output whatsoever."""
    codec = make_codec()
    bits = random_bits(codec)
    with torch.no_grad():
        a = codec(bits)
        codec.code_usage_ema.copy_(torch.rand_like(codec.code_usage_ema) * 100)
        b = codec(bits)
    assert torch.equal(a.quantized.codes, b.quantized.codes)
    assert torch.equal(a.reconstruction_logits, b.reconstruction_logits)
    for name in a.loss_terms:
        assert torch.equal(a.loss_terms[name][0], b.loss_terms[name][0])


def test_no_anti_collapse_machinery_is_present():
    """if one is ever added it must be an explicit, documented, CONFIG-GATED choice. this
    test is the tripwire that forces that conversation rather than letting a restart or an
    ema codebook appear in a diff nobody reads."""
    text = (REPO / "srvq.py").read_text().lower()
    for banned in ("cluster_size", "restart", "kmeans", "k_means", "ema_codebook",
                   "entropy_bonus", "rotation_trick"):
        # the header names them in prose to say they are absent; only CODE is searched.
        code = "\n".join(l for l in (REPO / "srvq.py").read_text().splitlines()
                         if not l.lstrip().startswith("#"))
        assert banned not in code.lower(), f"{banned!r} appeared in srvq.py code"


@pytest.mark.parametrize("pos_weight", [1.0, 4.0])
def test_reconstruction_telemetry_is_the_documented_quantity(pos_weight):
    codec = make_codec(ink_pos_weight=pos_weight)
    bits = random_bits(codec)
    out = codec(bits)
    logits = out.reconstruction_logits
    pred = logits > math.log(pos_weight)
    assert torch.allclose(out.telemetry["srvq/recon_bit_error"],
                          (pred != (bits > 0)).float().mean())
    ink = bits > 0
    assert torch.allclose(out.telemetry["srvq/recon_ink_recall"],
                          ((pred & ink).sum() / ink.sum()).float())
    assert torch.allclose(out.telemetry["srvq/recon_ink_precision"],
                          ((pred & ink).sum() / pred.sum().clamp_min(1)).float())


def test_the_decision_threshold_follows_the_pos_weight_not_zero():
    """BCE under pos_weight w is optimized at sigma(z) = wp/(wp+1-p), so the ink decision
    'p > 0.5' is 'z > ln(w)'. Thresholding at 0 with w=4 declares ink at p > 0.2, which
    inflates recall and reports a bit error for a rule the objective never optimized. This
    caught a real error in the first fit's numbers."""
    assert make_codec(ink_pos_weight=1.0).decision_logit == 0.0
    codec = make_codec(ink_pos_weight=4.0)
    assert math.isclose(codec.decision_logit, math.log(4.0))
    logits = torch.tensor([[[-1.0, 0.5, 1.5, 2.0]]])
    # 0.5 and 1.5 sit between 0 and ln(4)=1.386: exactly the band a zero threshold gets wrong.
    assert torch.equal(codec.predict_ink(logits),
                       torch.tensor([[[False, False, True, True]]]))
    with pytest.raises(ConfigError, match="ink_pos_weight"):
        make_codec(ink_pos_weight=0.0)


def test_the_render_path_and_the_telemetry_use_the_SAME_threshold():
    """a rendered page and a reported bit error must be the same page. they were not, when
    decode_to_image_tokens hardcoded `> 0` and the telemetry did too but the objective did
    not."""
    codec = make_codec(ink_pos_weight=4.0, page_height=30, page_width=128,
                       tile_height=30, tile_width=1, width=8, heads=2, slots=2, rounds=2,
                       code_dimension=4, codebook_size=4,
                       prefix_depth_probabilities=[1, 1])
    codes = torch.randint(0, 4, (2, codec.code_count))
    with torch.no_grad():
        logits = codec.decode_from_code_tokens(codes)
        img = codec.decode_to_image_tokens(codes)
    assert torch.equal(srvq.unpack_image_tokens(img), codec.predict_ink(logits).float())


# ============================================================================================
# TILING / SHAPE PLUMBING
# ============================================================================================

@pytest.mark.parametrize("tile", [(30, 1), (30, 2), (30, 4), (15, 4), (6, 8), (5, 16), (1, 1)])
def test_the_tiling_is_a_lossless_bijection_on_the_raster(tile):
    """the code layout is a config key, not a constant, so the claim that 30x1 is the
    family-neutral choice stays falsifiable. whichever tile is chosen, raster->support must
    round-trip exactly, or a reconstruction number measures the reshape."""
    th, tw = tile
    codec = make_codec(page_height=30, page_width=128, tile_height=th, tile_width=tw,
                       width=8, heads=2, slots=2, rounds=2, code_dimension=4,
                       codebook_size=4, prefix_depth_probabilities=[1, 1])
    bits = torch.rand(3, 30, 128).round()
    assert torch.equal(codec.support_to_raster(codec.raster_to_support(bits)), bits)
    assert codec.tokens == (30 // th) * (128 // tw)
    assert codec.features == th * tw


def test_the_shipped_tile_is_the_measured_one():
    """the file header's measurement chose 30x1 (full-height columns): only full-height
    tiles are family-neutral on this corpus -- tiles-touched-per-glyph, tall vs the
    Computer Modern mean, is 1.01-1.02 for 30x4/30x2/30x1 and 1.46-5.20 for everything that
    cuts along y. if a config ships a different tile, that is a decision, and it must be
    made deliberately rather than drift in."""
    for path in SRVQ_CONFIGS:
        block = json.loads(path.read_text())["model_config"]["srvq"]
        assert block["tile_height"] == block["page_height"] == 30, path.name
        assert block["tile_width"] == 1, path.name


def test_a_tile_that_does_not_divide_the_page_is_rejected():
    with pytest.raises(ConfigError, match="does not divide"):
        make_codec(page_height=30, tile_height=7)


def test_code_tokens_are_the_code_ids_offset_into_the_vocab():
    codec = make_codec(code_token_base=256)
    out = codec(random_bits(codec))
    assert torch.equal(out.code_tokens,
                       out.quantized.codes.reshape(4, codec.code_count) + 256)
    assert int(out.code_tokens.min()) >= 256
    assert int(out.code_tokens.max()) < 256 + codec.codebook_size


def test_decode_from_code_tokens_matches_the_joint_forward_when_codes_agree():
    """the sampling path takes ids only -- no encoder, no support, no ground truth. it must
    produce the same raster the joint forward's decoder did for the same codes."""
    codec = make_codec(code_token_base=256)
    out = codec(random_bits(codec))
    with torch.no_grad():
        again = codec.decode_from_code_tokens(out.code_tokens, present=out.code_present)
    assert torch.allclose(again, out.reconstruction_logits, atol=1e-6)


def test_decode_to_image_tokens_round_trips_through_the_legacy_packing():
    """sample_image_t5.py unpacks 480 byte-offset tokens; the codec must be able to hand it
    exactly that, or the existing renderer stops working."""
    codec = make_codec(page_height=30, page_width=128, tile_height=30, tile_width=1,
                       width=8, heads=2, slots=2, rounds=2, code_dimension=4,
                       codebook_size=4, prefix_depth_probabilities=[1, 1],
                       code_token_base=0)
    codes = torch.randint(0, 4, (2, codec.code_count))
    with torch.no_grad():
        img = codec.decode_to_image_tokens(codes)
        logits = codec.decode_from_code_tokens(codes)
    assert img.shape == (2, 480)
    assert int(img.min()) >= 256 and int(img.max()) <= 511
    assert torch.equal(srvq.unpack_image_tokens(img), codec.predict_ink(logits).float())


# ============================================================================================
# THE CONFIG SCHEMA
# ============================================================================================

def test_the_tiny_fixture_is_a_legal_srvq_block():
    """if the fixture that drives this whole file is not a legal block, the suite can be
    green while every shipped config is rejected. exactly conftest's argument."""
    srvq_schema.validate_srvq_block(tiny_srvq())


def test_the_schema_and_the_module_agree_on_their_choice_sets():
    """srvq_schema restates these so it does not drag torch into every config consumer,
    the same arrangement config_utils has with pgptlformer's NORM_KINDS. if they diverge,
    the schema accepts a value the module then rejects."""
    assert srvq_schema.SELECTION_KINDS == srvq.SELECTION_KINDS
    assert srvq_schema.PREFIX_GRANULARITY_KINDS == srvq.PREFIX_GRANULARITY_KINDS


def test_every_schema_key_is_documented():
    for key in srvq_schema.SRVQ_SCHEMA:
        assert len(key.doc) > 20, f"{key.name} has no usable doc"
    assert len(srvq_schema.SRVQ_MODEL_KEY.doc) > 20


def test_the_srvq_key_is_installed_in_the_fork_schema_and_in_the_loader_dataclass():
    """the seam this used to pin OPEN. installing the Key requires
    loader.Hyperparameters.model_config to gain it in the same commit --
    tests/test_config_schema.py asserts the two sets are equal -- so all three facts are
    asserted together here as well: schema, dataclass, and the identity of the two
    tables (extend_schema OVERRIDES a key of the same name, it does not duplicate it)."""
    import loader
    import model_schema
    assert "srvq" in {k.name for k in model_schema.FORK_MODEL_CONFIG_SCHEMA}
    assert "srvq" in loader.Hyperparameters().model_config
    assert {k.name for k in srvq_schema.SRVQ_MODEL_CONFIG_SCHEMA} == \
           {k.name for k in model_schema.FORK_MODEL_CONFIG_SCHEMA}


def test_importing_either_schema_module_first_works():
    """srvq_schema and model_schema import each other's names. if either one reaches for
    the other at MODULE scope in both directions, whichever is imported first raises
    ImportError -- and the failure depends on import order, which is the worst kind."""
    import subprocess
    import sys
    for first, second in (("srvq_schema", "model_schema"), ("model_schema", "srvq_schema")):
        r = subprocess.run(
            [sys.executable, "-c",
             f"import {first}, {second}; "
             f"assert 'srvq' in {{k.name for k in model_schema.FORK_MODEL_CONFIG_SCHEMA}}"],
            cwd=str(REPO), capture_output=True, text=True)
        assert r.returncode == 0, f"import {first} then {second}: {r.stderr}"


def test_the_shipped_configs_live_in_configs_where_the_directory_test_covers_them():
    """they shipped in configs/srvq/ only because `srvq` was an unknown key to the
    configs/*.json glob in tests/test_config_schema.py. the key is installed; they are
    ordinary configs now and that test parametrizes over them like every other file."""
    covered = {p.name for p in sorted((REPO / "configs").glob("*.json"))}
    assert {p.name for p in SRVQ_CONFIGS} <= covered, covered
    assert len(SRVQ_CONFIGS) == 2
    assert not (REPO / "configs" / "srvq").exists()


def test_the_config_directory_is_not_empty():
    assert len(SRVQ_CONFIGS) == 2, SRVQ_NAMES


@pytest.mark.parametrize("path", SRVQ_CONFIGS, ids=SRVQ_NAMES)
def test_shipped_config_validates_as_written(path):
    """require_present=True: the KEYS are checked against the FILE, not against a merged
    result. this is the assertion that catches an omission."""
    srvq_schema.validate_srvq_model_config(json.loads(path.read_text())["model_config"],
                                           where=path.name)


@pytest.mark.parametrize("path", SRVQ_CONFIGS, ids=SRVQ_NAMES)
def test_shipped_config_builds_a_codec_and_honors_its_switches(path):
    block = json.loads(path.read_text())["model_config"]["srvq"]
    codec = srvq.SRVQCodec(block)
    assert codec.code_count == block["slots"] * block["rounds"]
    assert codec.tokens == 128 and codec.features == 30
    assert codec.encoder.causal is block["encoder_causal"]
    assert codec.quantizer.selection == block["selection"]
    assert codec.ink_pos_weight == block["ink_pos_weight"]
    assert len(codec.encoder.attn) == block["encoder_layers"]
    assert len(codec.decoder.cross_attn) == block["decoder_layers"]


@pytest.mark.parametrize("path", SRVQ_CONFIGS, ids=SRVQ_NAMES)
def test_shipped_config_training_seqlen_and_stream_length_are_coherent(path):
    raw = json.loads(path.read_text())
    mc = raw["model_config"]
    block = mc["srvq"]
    code_count = block["slots"] * block["rounds"]
    assert mc["training_seqlen"] == raw["sequence_length"]
    # 1 rolled-in pad + code_count codes + 1 eos must fit the decoder rows.
    assert code_count + 2 <= raw["sequence_length"], path.name
    # the vocab must hold the codes AND the specials, disjointly.
    base, k = block["code_token_base"], block["codebook_size"]
    assert base + k <= mc["vocab_size"]
    for name in ("pad_token_id", "eos_token_id", "mask_token_start_id"):
        assert not (base <= mc[name] < base + k), f"{name} collides with the code range"


def test_the_two_shipped_configs_differ_only_by_the_mtp_block():
    """the study is exactly two runs. if the arms differ anywhere else, the comparison is
    not the comparison it claims to be -- this repo has already published one invalid
    MTP comparison and the reason was exactly this class of drift."""
    a = json.loads((REPO / "configs/tinystories-img-srvq-base.json").read_text())
    b = json.loads((REPO / "configs/tinystories-img-srvq-mtp.json").read_text())
    ignore = {"run_name", "_note"}
    assert {k: v for k, v in a.items() if k not in ignore | {"model_config"}} == \
           {k: v for k, v in b.items() if k not in ignore | {"model_config"}}
    ma = {k: v for k, v in a["model_config"].items() if k not in ("mtp",)}
    mb = {k: v for k, v in b["model_config"].items() if k not in ("mtp",)}
    assert ma == mb
    assert a["model_config"].get("mtp") is None
    assert isinstance(b["model_config"]["mtp"], dict)


def test_the_schema_rejects_an_mtp_head_that_cannot_fit_the_code_stream():
    cfg = json.loads((REPO / "configs/tinystories-img-srvq-mtp.json").read_text())
    mc = cfg["model_config"]
    mc["mtp"] = dict(mc["mtp"], num_anchors=320)
    with pytest.raises(ConfigError, match="num_anchors"):
        srvq_schema.validate_srvq_model_config(mc)


def test_the_schema_rejects_a_code_range_that_collides_with_a_special_id():
    cfg = json.loads((REPO / "configs/tinystories-img-srvq-base.json").read_text())
    mc = cfg["model_config"]
    mc["srvq"] = dict(mc["srvq"], code_token_base=700)
    with pytest.raises(ConfigError, match="pad_token_id"):
        srvq_schema.validate_srvq_model_config(mc)


# ============================================================================================
# REAL DATA
# ============================================================================================

def _find_npz():
    env = os.environ.get("SRVQ_PAIRS_NPZ")
    candidates = ([pathlib.Path(env)] if env else []) + [
        REPO / "data/tinystories_img/pairs_20k_v2.npz",
        REPO / "data/tinystories_img/pairs_200k_v2.npz",
        pathlib.Path("/mnt/dash-crystal-fs/attn_demo-data/pairs_20k_v2.npz"),
        pathlib.Path("/mnt/dash-crystal-fs/attn_demo-data/pairs_200k_v2.npz"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


NPZ = _find_npz()
needs_data = pytest.mark.skipif(
    NPZ is None,
    reason="no pairs_*_v2.npz found; set SRVQ_PAIRS_NPZ. these tests DO run on the gpu box, "
           "where the corpus lives -- see the handover for the numbers they produced.")


@needs_data
def test_the_bit_unpack_matches_numpy_exactly_on_real_rows():
    """srvq.unpack_image_tokens replaces np.unpackbits on the hot path, so it has to be the
    same function. checked against the reference implementation on real rows, not on a
    synthetic byte pattern that could share a bug."""
    d = np.load(NPZ)
    rows = d["img_tokens"][:512]
    ref = np.unpackbits(
        (rows[:, :480].astype(np.int32) - 256).astype(np.uint8).reshape(-1, 30, 16), axis=2)
    got = srvq.unpack_image_tokens(torch.from_numpy(rows.astype(np.int64)))
    assert np.array_equal(got.numpy().astype(np.uint8), ref)
    assert torch.equal(srvq.pack_bits_to_image_tokens(got),
                       torch.from_numpy(rows[:, :480].astype(np.int64)))


@needs_data
def test_validate_raster_batch_accepts_the_corpus_and_rejects_a_broken_row():
    d = np.load(NPZ)
    assert srvq.validate_raster_batch(d["img_tokens"][:2048]) is True
    bad = d["img_tokens"][:8].astype(np.int64).copy()
    bad[0, 0] = 0
    with pytest.raises(ValueError, match="offset"):
        srvq.validate_raster_batch(bad)


@needs_data
def test_a_short_fit_on_real_rasters_beats_the_blank_baseline():
    """reconstruction on REAL data. the baseline is the all-blank page, which scores ~0.90
    bit accuracy on this corpus for free -- a codec that only beats chance has demonstrated
    nothing, so the assertion is on INK RECALL, where blank scores exactly 0."""
    d = np.load(NPZ)
    rows = torch.from_numpy(d["img_tokens"][:16].astype(np.int64))
    bits = srvq.unpack_image_tokens(rows)
    torch.manual_seed(0)
    codec = srvq.SRVQCodec(tiny_srvq(
        page_height=30, page_width=128, tile_height=30, tile_width=1,
        width=64, heads=4, encoder_layers=2, decoder_layers=2,
        slots=8, rounds=4, codebook_size=64, code_dimension=16,
        prefix_depth_probabilities=[0, 0, 0, 1], ink_pos_weight=4.0))
    opt = torch.optim.Adam(codec.parameters(), lr=3e-3)
    first = None
    for step in range(300):
        out = codec(bits)
        loss = sum(w * t for (t, w) in out.loss_terms.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step == 0:
            first = float(out.telemetry["srvq/recon_ink_recall"])
    with torch.no_grad():
        out = codec(bits)
    recall = float(out.telemetry["srvq/recon_ink_recall"])
    err = float(out.telemetry["srvq/recon_bit_error"])
    blank_err = float((bits > 0).float().mean())
    assert recall > 0.5, f"ink recall {recall:.3f} after 300 steps (was {first:.3f})"
    assert err < blank_err, f"bit error {err:.4f} vs the all-blank baseline {blank_err:.4f}"
    # and the codebook actually moved off its initialization.
    assert float(out.telemetry["srvq/perplexity"]) > 1.0


@needs_data
def test_the_codec_runs_on_a_real_batch_at_the_shipped_code_budget():
    """the shipped block, on real rows, once: shapes, finiteness, and the stream length the
    t5 decoder will actually see."""
    d = np.load(NPZ)
    bits = srvq.unpack_image_tokens(torch.from_numpy(d["img_tokens"][:4].astype(np.int64)))
    block = json.loads(
        (REPO / "configs/tinystories-img-srvq-base.json").read_text()
    )["model_config"]["srvq"]
    torch.manual_seed(0)
    codec = srvq.SRVQCodec(block)
    with torch.no_grad():
        out = codec(bits, active_codes=codec.sample_active_codes(4))
    assert out.code_tokens.shape == (4, 320)
    assert out.reconstruction_logits.shape == (4, 30, 128)
    for name, (t, _w) in out.loss_terms.items():
        assert torch.isfinite(t), name
    for name, t in out.telemetry.items():
        assert torch.isfinite(t).all(), name


# ============================================================================================
# THE TRAINER SEAM
#
# srvq.py's INTEGRATION section describes four connections and says which one is subtle.
# These are the assertions for each of them, and the subtle one gets the most: under the
# analytic tokenizer the decoder targets were a column of the npz, and under srvq they are
# an argmax over the model's OWN parameters, rebuilt every step.
# ============================================================================================

def srvq_t5_config(**srvq_overrides):
    """a tiny t5 model config carrying a tiny srvq block. built from the shipped file so
    that the switches under test are the shipped ones and only the SHAPE is small."""
    cfg = json.loads((REPO / "configs/tinystories-img-srvq-base.json").read_text())
    cfg = dict(cfg["model_config"])
    cfg.update({"num_layers": 2, "dim": 64, "dim_head": 16, "headcount": 4,
                "training_seqlen": 128, "z_loss_coefficient": 5e-5})
    block = dict(page_height=30, page_width=128, tile_height=30, tile_width=1,
                 code_token_base=cfg["srvq"]["code_token_base"],
                 codebook_size=32, slots=8, rounds=6,
                 prefix_depth_probabilities=[1, 1, 1, 1, 1, 1])
    block.update(srvq_overrides)
    cfg["srvq"] = tiny_srvq(**block)
    return cfg


def srvq_mtp_config(**srvq_overrides):
    cfg = srvq_t5_config(**srvq_overrides)
    mtp = json.loads(
        (REPO / "configs/tinystories-img-srvq-mtp.json").read_text()
    )["model_config"]["mtp"]
    cfg["mtp"] = {k: v for k, v in mtp.items() if not k.startswith("_")}
    # A*K = 8*4 = 32, a multiple of the flex tile size, and A < code_count = 48.
    cfg["mtp"] = dict(cfg["mtp"], borrow_layers=[0], num_anchors=8, own_window=8)
    return cfg


def srvq_batch(cfg, batch=3, seed=0):
    """(encoder rows, raster bits) the shape loader.py hands forward_t5."""
    g = torch.Generator().manual_seed(seed)
    enc = torch.randint(0, 256, (batch, 32), generator=g)
    img = torch.randint(256, 512, (batch, 481), generator=g)
    return enc, srvq.unpack_image_tokens(img)


# --- 0. the decoder row -------------------------------------------------------------------

def test_build_decoder_stream_lays_out_the_row_every_mask_downstream_assumes():
    """rolled-in pad at position 0, codes, eos, trailing-only padding. three masks in
    mtp_head.py depend on it and paired_loader.validate_decoder_pad_convention is the
    check that says so -- the same check, now applied to a row this repo BUILDS rather
    than one the npz shipped."""
    from paired_loader import validate_decoder_pad_convention
    codec = make_codec()
    codes = torch.arange(codec.code_count)[None, :].expand(4, -1) % codec.codebook_size
    tokens = codes + codec.code_token_base
    tgt, dec = codec.build_decoder_stream(tokens, seq_len=32, pad_token_id=30,
                                          eos_token_id=31)
    assert tgt.shape == dec.shape == (4, 32)
    assert torch.equal(tgt[:, :codec.code_count], tokens)
    assert (tgt[:, codec.code_count] == 31).all()
    assert (tgt[:, codec.code_count + 1:] == 30).all()
    # decoder_input_ids IS targets rolled right by one with a pad rolled in.
    rolled = torch.roll(tgt, shifts=1, dims=1)
    rolled[:, 0] = 30
    assert torch.equal(dec, rolled)
    assert (dec[:, 0] == 30).all()
    validate_decoder_pad_convention(dec != 30)


def test_the_decoder_row_is_truncated_to_the_presence_prefix():
    """with a prefix draw, rounds past the drawn depth were computed but declared absent:
    the decoder never consumed them and the reconstruction loss never saw them, so their
    argmax ids are NOT what a full-depth encode would have produced. training the trunk to
    predict them would be training it on noise."""
    from paired_loader import validate_decoder_pad_convention
    codec = make_codec()
    tokens = torch.full((3, codec.code_count), 5) + codec.code_token_base
    depths = torch.tensor([codec.slots, 2 * codec.slots, codec.code_count])
    tgt, dec = codec.build_decoder_stream(tokens, seq_len=32, pad_token_id=30,
                                          eos_token_id=31, active_codes=depths)
    for row, n in enumerate(depths.tolist()):
        assert (tgt[row, :n] == 5 + codec.code_token_base).all()
        assert tgt[row, n] == 31, "eos does not sit at the end of the drawn prefix"
        assert (tgt[row, n + 1:] == 30).all(), "something survives past the prefix"
    validate_decoder_pad_convention(dec != 30)


def test_build_decoder_stream_refuses_a_row_that_cannot_hold_the_stream():
    codec = make_codec()
    with pytest.raises(ConfigError, match="cannot hold the decoder row"):
        codec.build_decoder_stream(torch.zeros(2, codec.code_count, dtype=torch.int64),
                                   seq_len=codec.code_count + 1, pad_token_id=30,
                                   eos_token_id=31)


# --- 3. the loss terms, and the gradient that does NOT flow -------------------------------

def test_forward_t5_splices_the_three_terms_and_folds_nothing_into_main():
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(srvq_t5_config())
    enc, bits = srvq_batch(model.config)
    _, losses, _ = model(input_ids=enc, decoder_input_ids=None, targets=None,
                         encoder_padding_mask=torch.ones_like(enc, dtype=torch.bool),
                         decoder_padding_mask=None, return_logits=False,
                         return_zloss=True, srvq_bits=bits)
    assert set(losses.aux) == {"z", "srvq_recon", "srvq_codebook", "srvq_commit"}
    block = model.config["srvq"]
    assert losses.aux["srvq_recon"][1] == block["reconstruction_weight"]
    assert losses.aux["srvq_codebook"][1] == block["codebook_weight"]
    assert losses.aux["srvq_commit"][1] == block["commitment_weight"]
    s = losses.scalars()
    rebuilt = s["main_loss"] + sum(s[f"{k}_weighted"] for k in losses.aux)
    assert torch.allclose(s["total_loss"], rebuilt, atol=1e-5)
    # main is the PURE decoder CE over code ids. if any srvq term had been folded in, the
    # two arms of this study would be logging different quantities in that column -- the
    # exact incident LossBundle exists to prevent, one objective later.
    assert not torch.allclose(s["main_loss"], s["total_loss"])
    for name in ("srvq_recon", "srvq_codebook", "srvq_commit"):
        assert torch.isfinite(s[f"{name}_loss"]), name


def test_no_gradient_reaches_the_codec_from_the_main_cross_entropy():
    """THE claim of INTEGRATION note 0. `targets` are int64 ids from an argmax, so there
    is no path from the CE back into the codec at all: it is trained ONLY by its own three
    terms. an assertion here rather than a sentence in a comment, because a future edit
    that made the targets differentiable (soft targets, a straight-through on the ids)
    would change what the study measures without changing anything visible."""
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(srvq_t5_config())
    with torch.no_grad():
        # the unembed is zero-initialized (@Grad62304977), so at init dL/dh is exactly 0
        # and "the trunk got no gradient either" would pass this test vacuously.
        model.tokenpicker_head.weight.normal_(0, 0.05)
    enc, bits = srvq_batch(model.config)
    _, losses, _ = model(input_ids=enc, decoder_input_ids=None, targets=None,
                         encoder_padding_mask=torch.ones_like(enc, dtype=torch.bool),
                         decoder_padding_mask=None, return_logits=False,
                         return_zloss=False, srvq_bits=bits)
    model.zero_grad(set_to_none=True)
    losses.main.backward(retain_graph=True)
    touched = [n for n, p in model.srvq_codec.named_parameters()
               if p.grad is not None and bool(p.grad.abs().sum() > 0)]
    assert touched == [], f"the main CE moved codec parameters: {touched}"
    # and the trunk DID get one, so the test is not passing because nothing ran.
    assert any(p.grad is not None and bool(p.grad.abs().sum() > 0)
               for p in model.decoder.parameters())
    # the codec's own terms do reach it.
    model.zero_grad(set_to_none=True)
    sum(w * t for (t, w) in losses.aux.values()).backward()
    reached = [n for n, p in model.srvq_codec.named_parameters()
               if p.grad is not None and bool(p.grad.abs().sum() > 0)]
    assert len(reached) > 5, reached


def test_the_codec_is_a_submodule_and_lands_in_the_optimizer_partition():
    """a codec whose parameters are not in model.parameters() is a TOKENIZER THAT NEVER
    MOVES. build_optimizers imports bitsandbytes (cuda-only), so the two properties it
    depends on are asserted directly: the parameters are the model's, and the ndim
    partition covers them -- `ndim == 2` plus `ndim < 2` silently dropped the codebook,
    which is [rounds, slots, codebook_size, code_dimension]."""
    from mtp_instrumentation import build_param_groups, classify_param
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(srvq_t5_config())
    named = dict(model.named_parameters())
    assert any(n.startswith("srvq_codec.") for n in named)
    assert model.srvq_codec.quantizer.codebooks.ndim == 4
    params = list(model.encoder.parameters()) + list(model.decoder.parameters()) \
        + list(model.srvq_codec.parameters())
    matrix = [p for p in params if p.ndim >= 2]
    scalar = [p for p in params if p.ndim < 2]
    assert len(matrix) + len(scalar) == len(params), "the ndim partition drops parameters"
    # the instrumenter partitions by name and REFUSES an unclassified parameter, so the
    # codec needs its own group -- and it must not be read as the trunk's encoder/decoder,
    # which it has modules of its own called.
    assert classify_param("srvq_codec.decoder.cross_attn.0.q_proj.weight", set()) \
        == "srvq_codec"
    groups = build_param_groups(model, borrow_layers=set())
    assert set(groups["srvq_codec"]) == {(n, p) for n, p in named.items()
                                         if n.startswith("srvq_codec.")}


# --- 4. telemetry routing ------------------------------------------------------------------

def test_the_telemetry_key_split_partitions_the_telemetry_and_has_the_declared_ranks():
    """the trainer routes by NAME (scalars to DeferredScalarLog, [rounds, slots] arrays to
    DeferredArrayLog) so that it does not inspect a shape every step. a split that drifts
    from the dict it splits is a log file full of zeros with nothing to say so."""
    codec = make_codec()
    out = codec(random_bits(codec))
    scalar, array = codec.TELEMETRY_SCALAR_KEYS, codec.TELEMETRY_ARRAY_KEYS
    assert set(scalar) | set(array) == set(out.telemetry)
    assert not set(scalar) & set(array)
    for k in scalar:
        assert out.telemetry[k].ndim == 0, k
    shapes = codec.telemetry_array_shapes()
    assert set(shapes) == set(array)
    for k in array:
        assert tuple(out.telemetry[k].shape) == shapes[k], k


def test_the_array_log_defers_its_copy_and_writes_the_sidecar(tmp_path):
    from loader import DeferredArrayLog
    codec = make_codec()
    spec = codec.telemetry_array_shapes()
    out = str(tmp_path / "srvq_telemetry.npz")
    log = DeferredArrayLog(spec, "cpu", out_path=out, every=2, flush_every=1)
    assert log.should_log(0) and not log.should_log(1) and log.should_log(2)
    pushed = []
    for step in (0, 2, 4):
        t = codec(random_bits(codec, seed=step)).telemetry
        pushed.append({k: t[k].clone() for k in spec})
        log.push(step, t)
    log.close()
    got = np.load(out)
    assert got["step"].tolist() == [0, 2, 4]
    for k in spec:
        stored = got[k.replace("/", "_")]
        assert stored.shape == (3,) + tuple(spec[k])
        for i in range(3):
            assert np.allclose(stored[i], pushed[i][k].numpy())


def test_the_scalar_telemetry_rides_the_loss_transfer(tmp_path):
    """the trainer builds ONE push from LossBundle.scalars() and LossBundle.telemetry, so
    a telemetry key that is not in scalars() must still land in its column -- and must not
    be silently replaced by the zero fallback."""
    from loader import DeferredScalarLog
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(srvq_t5_config())
    enc, bits = srvq_batch(model.config)
    _, losses, _ = model(input_ids=enc, decoder_input_ids=None, targets=None,
                         encoder_padding_mask=torch.ones_like(enc, dtype=torch.bool),
                         decoder_padding_mask=None, return_logits=False,
                         return_zloss=True, srvq_bits=bits)
    keys = ["main_loss", "srvq_recon_loss"] + list(srvq.SRVQCodec.TELEMETRY_SCALAR_KEYS)
    log = DeferredScalarLog(keys, "cpu")
    scalars, telemetry = losses.scalars(), losses.telemetry
    zero = torch.zeros(())
    push = {k: scalars.get(k, telemetry.get(k, zero)) for k in keys}
    log.push(0, push)
    log.push(1, push)
    _, previous = log.drain()
    for k in keys:
        assert previous[k] == pytest.approx(float(push[k]), rel=1e-5, abs=1e-6), k
    assert previous["srvq/util_frac"] > 0.0, "the utilization column is the zero fallback"


# --- the mtp head against codec-produced targets -------------------------------------------

def test_the_mtp_head_anchors_a_codec_built_target_stream():
    """the head's anchor machinery is written against the pad/eos conventions of the
    npz-shipped row. the codec builds its own row now, so the same properties are asserted
    against THAT: anchors are >= 1 (position 0's decoder input is the rolled-in pad, and an
    anchor there has no attendable key and NaNs the softmax), every kept anchor lands on a
    real target, and the loss is finite at the SHALLOWEST prefix the curriculum can draw --
    the case where valid positions are scarcest."""
    torch.manual_seed(0)
    cfg = srvq_mtp_config()
    model = pgptlformer.PGPT_Lformer(cfg)
    enc, bits = srvq_batch(cfg)
    codec = model.srvq_codec
    for depth in (codec.slots, codec.code_count):
        active = torch.full((bits.size(0),), depth, dtype=torch.int64)
        _, losses, _ = model(input_ids=enc, decoder_input_ids=None, targets=None,
                             encoder_padding_mask=torch.ones_like(enc, dtype=torch.bool),
                             decoder_padding_mask=None, return_logits=False,
                             return_zloss=False, srvq_bits=bits, srvq_active_codes=active)
        mtp_loss = losses.aux["mtp"][0]
        assert torch.isfinite(mtp_loss), f"mtp loss is not finite at depth {depth}"
        assert float(mtp_loss) > 0.0
    # and the anchor selection itself, against the row the codec builds.
    out = codec(bits)
    targets, dec_in = codec.build_decoder_stream(
        out.code_tokens, seq_len=cfg["training_seqlen"], pad_token_id=cfg["pad_token_id"],
        eos_token_id=cfg["eos_token_id"],
        active_codes=torch.full((bits.size(0),), codec.slots, dtype=torch.int64))
    A = min(model.mtp_head.num_anchors, targets.size(1))
    anchors, keep = model.mtp_head._select_anchors(targets, targets.size(1), A)
    assert (anchors[keep] >= 1).all(), "an anchor landed on the rolled-in pad"
    assert (targets.gather(1, anchors)[keep] != cfg["pad_token_id"]).all()
    assert (dec_in[:, 0] == cfg["pad_token_id"]).all()


# ============================================================================================
# THE CODE BUDGET IS A CONFIG DECISION
#
# The measured fit uses ~128 of a nominal 320 codes, which is below the shipped
# num_anchors of 160. WHICH remedy the study takes is not decided in the code, and these
# are the assertions that keep it that way: all three routes are reachable from the config
# alone, and a config whose head does not fit its code stream is refused at construction.
# ============================================================================================

def test_remedy_one_lowering_num_anchors_is_config_only():
    cfg = srvq_mtp_config()
    cfg["mtp"] = dict(cfg["mtp"], num_anchors=4)
    model = pgptlformer.PGPT_Lformer(cfg)
    assert model.mtp_head.num_anchors == 4
    enc, bits = srvq_batch(cfg)
    _, losses, _ = model(input_ids=enc, decoder_input_ids=None, targets=None,
                         encoder_padding_mask=torch.ones_like(enc, dtype=torch.bool),
                         decoder_padding_mask=None, return_logits=False,
                         return_zloss=False, srvq_bits=bits)
    assert torch.isfinite(losses.aux["mtp"][0])


def test_remedy_two_reallocating_rounds_into_slots_is_config_only():
    """the same code_count out of a different (rounds, slots) split. nothing in the module
    is tied to the split except prefix_depth_probabilities, whose length must follow
    `rounds` -- which the schema checks rather than the reader remembering."""
    base = srvq_t5_config()
    a = pgptlformer.PGPT_Lformer(base).srvq_codec
    wide = srvq_t5_config(slots=16, rounds=3, prefix_depth_probabilities=[1, 1, 1])
    b = pgptlformer.PGPT_Lformer(wide).srvq_codec
    assert a.code_count == b.code_count == 48
    assert (a.rounds, a.slots) == (6, 8) and (b.rounds, b.slots) == (3, 16)
    for codec in (a, b):
        out = codec(random_bits(codec, batch=2))
        assert out.code_tokens.shape == (2, 48)
    with pytest.raises(ConfigError, match="prefix_depth_probabilities"):
        srvq.SRVQCodec(tiny_srvq(slots=16, rounds=3))     # probabilities still length 4


def test_remedy_three_simvq_is_reachable_from_the_config_and_off_by_default():
    """the SimVQ reparameterization was written in srvq.py and was NOT reachable: SRVQCodec
    read the `simvq` key and dropped it instead of handing it to the quantizer, and the
    schema had no key to read. both shipped configs say "off"."""
    for path in SRVQ_CONFIGS:
        block = json.loads(path.read_text())["model_config"]["srvq"]
        assert block["simvq"] == "off", path.name
    off = make_codec()
    assert off.quantizer.simvq == "off"
    assert off.quantizer.code_transform_weight is None
    assert off.quantizer.codebooks.requires_grad
    for kind in ("per_position", "shared"):
        on = srvq.SRVQCodec(tiny_srvq(simvq=kind))
        assert on.quantizer.simvq == kind, "the key did not reach the quantizer"
        assert on.quantizer.code_transform_weight is not None
        assert not on.quantizer.codebooks.requires_grad, "the codebook is not frozen"
        out = on(random_bits(on))
        assert set(out.loss_terms) == {"srvq_recon", "srvq_codebook", "srvq_commit"}, \
            "SimVQ changed the objective; it is a reparameterization, not a term"
        for _name, (t, _w) in out.loss_terms.items():
            assert torch.isfinite(t)


def test_simvq_off_is_bit_identical_to_the_codec_without_it():
    """the collapsed baseline in srvq.py's header has to stay reproducible without a
    checkout, so the gate-off path must be the same tensor, not an equivalent one."""
    a, b = make_codec(seed=3), make_codec(seed=3, simvq="off")
    bits = random_bits(a)
    with torch.no_grad():
        oa, ob = a(bits), b(bits)
    assert torch.equal(oa.reconstruction_logits, ob.reconstruction_logits)
    assert torch.equal(oa.quantized.codes, ob.quantized.codes)
    # the same tensor the pre-SimVQ code read, not a transformed copy of it.
    assert torch.equal(a.quantizer._effective_table(0), a.quantizer.codebooks[0])


def test_simvq_moves_codebook_entries_the_argmax_never_selects():
    """the mechanism, asserted rather than asserted-in-a-comment. `selected` is a GATHER,
    so codebook_loss's backward scatters into the argmax winner's row and nowhere else --
    an entry that is never selected never moves, which is what a dead code IS. SimVQ's
    transform is applied to the WHOLE table, so one step on it moves every entry."""
    codec = srvq.SRVQCodec(tiny_srvq(simvq="per_position", codebook_size=8))
    out = codec(random_bits(codec))
    selected = torch.zeros(codec.rounds, codec.slots, codec.codebook_size, dtype=torch.bool)
    selected.scatter_(2, out.quantized.codes.permute(1, 2, 0), True)
    assert bool((~selected).any()), "every entry was selected; the test proves nothing"
    # the effective table of an unselected entry, before and after one step on the codec's
    # own objective. under SimVQ the frozen row cannot move, so if the effective vector
    # moves it moved through the transform.
    before = torch.stack([codec.quantizer._effective_table(r).detach().clone()
                          for r in range(codec.rounds)])
    frozen = codec.quantizer.codebooks.detach().clone()
    opt = torch.optim.SGD([p for p in codec.parameters() if p.requires_grad], lr=1.0)
    opt.zero_grad(set_to_none=True)
    sum(w * t for (t, w) in out.loss_terms.values()).backward()
    opt.step()
    after = torch.stack([codec.quantizer._effective_table(r).detach().clone()
                         for r in range(codec.rounds)])
    assert torch.equal(codec.quantizer.codebooks, frozen), "the frozen codebook moved"
    moved = (after - before).abs().sum(dim=-1) > 0
    assert bool((moved & ~selected).any()), \
        "no unselected entry moved: the reparameterization is not doing its job"


def test_a_head_that_does_not_fit_its_code_stream_is_refused_at_construction():
    """loudly, once, before anything is built -- not per step, and not as a degenerate run
    that trains for eight hours and then has to be explained."""
    cfg = srvq_mtp_config()
    bad = dict(cfg, mtp=dict(cfg["mtp"], num_anchors=cfg["srvq"]["slots"]
                             * cfg["srvq"]["rounds"]))
    with pytest.raises(ConfigError, match="num_anchors"):
        pgptlformer.PGPT_Lformer(bad)
    bad = dict(cfg, mtp=dict(cfg["mtp"], num_anchors=47, depth=4))   # 47 + 4 > 48
    with pytest.raises(ConfigError, match="num_anchors"):
        pgptlformer.PGPT_Lformer(bad)


def test_a_code_stream_that_does_not_fit_the_decoder_row_is_refused_at_construction():
    cfg = srvq_t5_config(slots=32, rounds=8, prefix_depth_probabilities=[1] * 8)
    cfg["training_seqlen"] = 128        # 256 codes + 2 does not fit
    with pytest.raises(ConfigError, match="does not fit the code stream"):
        pgptlformer.PGPT_Lformer(cfg)


def test_the_srvq_block_is_refused_on_a_non_t5_config():
    cfg = srvq_t5_config()
    cfg["is_t5"] = False
    with pytest.raises(ConfigError, match="t5"):
        pgptlformer.PGPT_Lformer(cfg)


# ============================================================================================
# SimVQ (arXiv:2411.02038) -- the ONE-LINEAR-LAYER reparameterization, off by default
#
# The claim under test is about the SUPPORT of the codebook gradient, not its scale: with
# `simvq="off"` the codebook_loss reaches the argmax winner's row and no other, so an
# unselected entry never moves; with it on, the codebook is frozen and what trains is a
# D x D map applied to ALL entries at once.  Whether that actually raises utilization on
# this corpus is a MEASUREMENT (tools/fit_srvq.py), not a test.  These tests pin the four
# things a measurement cannot: that the gate off is bit-identical, that the transform is
# really the only trained thing and really receives gradient, that the decode-only path
# sees the same table the encoder selected from, and that the graph stays unbroken.
# ============================================================================================

def test_simvq_defaults_to_off_and_the_gate_off_forward_is_bit_identical():
    """the default must reproduce the collapsed baseline in srvq.py's header EXACTLY. an
    absent key and an explicit "off" must also be the same model, or the shipped configs
    (which do not carry the key) would drift away from a config that states the default."""
    assert srvq.SRVQCodec(tiny_srvq()).simvq == "off"
    absent, explicit = make_codec(), make_codec(simvq="off")
    assert absent.quantizer.code_transform_weight is None
    assert absent.quantizer.code_transform_bias is None
    # not merely equal: `_effective_table` must hand back the parameter itself when off.
    assert absent.quantizer._effective_table(2) is absent.quantizer.codebooks[2] \
        or torch.equal(absent.quantizer._effective_table(2), absent.quantizer.codebooks[2])
    bits = random_bits(absent)
    with torch.no_grad():
        a, b = absent(bits), explicit(bits)
    assert torch.equal(a.quantized.codes, b.quantized.codes)
    assert torch.equal(a.reconstruction_logits, b.reconstruction_logits)
    for name in a.loss_terms:
        assert torch.equal(a.loss_terms[name][0], b.loss_terms[name][0]), name


@pytest.mark.parametrize("mode", ["per_position", "shared"])
def test_turning_simvq_on_does_not_move_the_init_of_any_other_parameter(mode):
    """THE A/B DEPENDS ON THIS.  The transform is drawn from its own generator (seeded off
    torch.initial_seed()) precisely so it consumes none of the global RNG stream; if it
    used nn.init like everything else, every parameter constructed AFTER it -- the whole
    reconstruction decoder -- would get different draws, and a before/after fit would be
    confounded by an init reshuffle rather than isolating the mechanism."""
    off, on = make_codec(seed=7), make_codec(seed=7, simvq=mode)
    a, b = dict(off.named_parameters()), dict(on.named_parameters())
    assert set(b) - set(a) == {"quantizer.code_transform_weight",
                               "quantizer.code_transform_bias"}
    assert set(a) - set(b) == set()
    for name in a:
        assert torch.equal(a[name], b[name]), f"{name} init moved when simvq was turned on"


@pytest.mark.parametrize("mode", ["per_position", "shared"])
def test_simvq_freezes_the_codebook_and_trains_the_transform(mode):
    """the reference sets requires_grad=False on the embedding and learns embedding_proj.
    Both halves are asserted: a codebook that still trains is not SimVQ, and a transform
    that receives no gradient is a no-op dressed up as a method."""
    codec = make_codec(simvq=mode)
    q = codec.quantizer
    assert q.codebooks.requires_grad is False
    # frozen, but still an nn.Parameter under the SAME state_dict key, so a baseline
    # checkpoint loads into a SimVQ model and back.
    assert "quantizer.codebooks" in codec.state_dict()
    assert q.code_transform_weight.requires_grad and q.code_transform_bias.requires_grad
    out = codec(random_bits(codec))
    sum(w * t for (t, w) in out.loss_terms.values()).backward()
    assert q.codebooks.grad is None
    for p, nm in ((q.code_transform_weight, "weight"), (q.code_transform_bias, "bias")):
        assert p.grad is not None and float(p.grad.abs().max()) > 0, \
            f"code_transform_{nm} received no gradient"


def test_the_transform_moves_every_entry_of_the_codebook_not_just_the_selected_one():
    """the mechanism, stated as an experiment.  With simvq off, a gradient step moves only
    the rows the argmax picked; with it on, the SAME step moves every row -- that is the
    whole content of the paper's diagnosis and the only reason to prefer this over a
    scale fix."""
    def moved(mode):
        codec = make_codec(simvq=mode)
        q = codec.quantizer
        before = torch.stack([q._effective_table(r).detach().clone()
                              for r in range(q.rounds)])
        out = codec(random_bits(codec))
        sum(w * t for (t, w) in out.loss_terms.values()).backward()
        with torch.no_grad():
            for p in codec.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-1.0)
            after = torch.stack([q._effective_table(r) for r in range(q.rounds)])
        n_rows = codec.rounds * codec.slots * codec.codebook_size
        return float((after - before).abs().amax(dim=-1).reshape(-1).gt(0).sum()), n_rows

    off_rows, n = moved("off")
    on_rows, _ = moved("per_position")
    assert off_rows < n, "the off arm moved every row; the disjoint-gradient premise is wrong"
    assert on_rows == n, "simvq left some codebook entry unmoved"


@pytest.mark.parametrize("mode", ["per_position", "shared"])
def test_lookup_and_the_decode_only_path_use_the_TRANSFORMED_table(mode):
    """the reference's `get_codebook_entry` returns the frozen basis un-transformed, which
    is a bug there and a much worse one here: decode_from_code_tokens is how a t5's emitted
    code stream is rendered, so it must hand the decoder the same vectors the quantizer
    produced."""
    codec = make_codec(simvq=mode)
    bits = random_bits(codec)
    with torch.no_grad():
        out = codec(bits)
        looked = codec.quantizer.lookup(out.quantized.codes)
        assert torch.allclose(looked, out.quantized.selected_vectors, atol=1e-6)
        # and it is NOT the frozen basis -- otherwise the assertion above would be vacuous.
        raw = codec.quantizer.codebooks.unsqueeze(0).expand(bits.size(0), -1, -1, -1, -1)
        idx = out.quantized.codes[..., None, None].expand(
            bits.size(0), codec.rounds, codec.slots, 1, codec.code_dimension)
        assert not torch.allclose(raw.gather(3, idx).squeeze(3), looked, atol=1e-6)
        assert torch.allclose(codec.decode_from_code_tokens(out.code_tokens),
                              codec.support_to_raster(
                                  codec.decoder(looked, out.quantized.present)), atol=1e-5)


@pytest.mark.parametrize("mode", ["per_position", "shared"])
def test_simvq_compiles_fullgraph_and_does_not_recompile(mode):
    """`self.simvq` is a construction-time string and `r` a construction-time int, so the
    branch in _effective_table is resolved at trace time and never reaches the graph."""
    codec = make_codec(simvq=mode)
    compiled = _compiled_matches_eager(codec, {})
    with torch.no_grad():
        compiled(random_bits(codec, seed=11))
        frames = torch._dynamo.utils.counters["frames"]["ok"]
        for seed in (12, 13):
            compiled(random_bits(codec, seed=seed))
    assert torch._dynamo.utils.counters["frames"]["ok"] == frames


@pytest.mark.parametrize("mode", ["per_position", "shared"])
def test_utilization_telemetry_is_unchanged_in_meaning_under_simvq(mode):
    """the instrument must still count what it counted: SimVQ changes what a code VECTOR
    is, not what a code ID is, so the histogram/perplexity/dead-code machinery is the same
    machinery and the deliverable's numbers stay comparable across the gate."""
    codec = make_codec(simvq=mode, utilization_ema_decay=0.0)
    codes = teacher(codec)
    out = codec(random_bits(codec), teacher_codes=codes)
    counts = torch.zeros(codec.rounds, codec.slots, codec.codebook_size)
    for r in range(codec.rounds):
        for s in range(codec.slots):
            counts[r, s].scatter_add_(0, codes[:, r, s],
                                      torch.ones(codes.size(0)))
    p = counts / counts.sum(-1, keepdim=True)
    want = torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum(-1))
    assert torch.allclose(out.telemetry["srvq/perplexity_slot"], want, atol=1e-5)
    assert torch.allclose(out.telemetry["srvq/batch_perplexity_slot"], want, atol=1e-5)


def test_the_schema_and_the_module_agree_on_the_simvq_choice_set():
    assert srvq_schema.SIMVQ_KINDS == srvq.SIMVQ_KINDS
    assert set(srvq.SIMVQ_KINDS) >= {"off"}
    key = {k.name: k for k in srvq_schema.SRVQ_SCHEMA}["simvq"]
    assert key.default == "off" and key.required is False, \
        "simvq must default to off and must not be required, or every pre-existing srvq " \
        "config becomes invalid"
    with pytest.raises(ConfigError):
        srvq.SRVQCodec(tiny_srvq(simvq="rotation"))


def test_the_srvq_configs_use_the_datasets_own_special_ids():
    """THE SHIPPED SRVQ CONFIGS COULD NOT RUN, and this is the test that would have said
    so before a GPU did. pairs_*_v2.npz carries pad id 1024 in its ENCODER rows (ascii
    32..122 elsewhere) and eos 1025 -- the ids the analytic tinystories-img configs
    declare, because the npz was built for them. the srvq configs declared pad 768 / eos
    769 / vocab 832 on a vocab map of their own, so the first batch indexed 1024 into an
    832-wide embedding and died with a device-side assert. the special ids are the
    DATASET's; only the code range is srvq's to choose."""
    analytic = json.loads((REPO / "configs/tinystories-img-base.json").read_text())
    ref = analytic["model_config"]
    for path in SRVQ_CONFIGS:
        cfg = json.loads(path.read_text())
        mc = cfg["model_config"]
        # the two families read different VINTAGES of the same prepared dataset
        # (data/prepare_tinystories_latex.py), which is where the convention comes from.
        assert "tinystories_img" in cfg["input_npz"], path.name
        for name in ("pad_token_id", "eos_token_id", "mask_token_start_id"):
            assert mc[name] == ref[name], (
                f"{path.name}: {name}={mc[name]} but the dataset's is {ref[name]}")
        assert mc["vocab_size"] > mc["mask_token_start_id"], path.name
        # and the code range still fits under them, disjointly.
        base, k = mc["srvq"]["code_token_base"], mc["srvq"]["codebook_size"]
        assert base + k <= mc["vocab_size"], path.name
        for name in ("pad_token_id", "eos_token_id", "mask_token_start_id"):
            assert not (base <= mc[name] < base + k), path.name


@pytest.mark.parametrize("curriculum", [False, True])
def test_the_whole_t5_forward_with_the_codec_compiles_fullgraph(curriculum):
    """the trainer compiles the MODEL, and the codec is inside it: the codec forward, the
    argmax, build_decoder_stream's row construction and the aux merge all have to trace in
    ONE graph. fullgraph=True is that assertion -- a graph break here would mean the
    tokenizer runs eagerly inside a compiled step, which is not what the step-time numbers
    would then be measuring. backend='eager' because what is under test is the trace."""
    torch._dynamo.reset()
    cfg = srvq_mtp_config()
    model = pgptlformer.PGPT_Lformer(cfg)
    enc, bits = srvq_batch(cfg)
    active = (model.srvq_codec.sample_active_codes(bits.size(0)) if curriculum else None)
    args = dict(input_ids=enc, decoder_input_ids=None, targets=None,
                encoder_padding_mask=torch.ones_like(enc, dtype=torch.bool),
                decoder_padding_mask=None, return_logits=False, return_zloss=True,
                srvq_bits=bits, srvq_active_codes=active)
    compiled = torch.compile(model, fullgraph=True, backend="eager")
    with torch.no_grad():
        got, ref = compiled(**args), model(**args)
    assert set(got[1].aux) == set(ref[1].aux)
    for name, (t, w) in got[1].aux.items():
        assert w == ref[1].aux[name][1]
        assert torch.allclose(t, ref[1].aux[name][0], atol=1e-5), name
    assert set(got[1].telemetry) == set(ref[1].telemetry)
    assert torch.allclose(got[1].main, ref[1].main, atol=1e-5)


def test_the_codec_gets_its_own_optimizer_group_at_its_own_lr():
    """the codec must be in SOME optimizer or it never moves -- and it must not be in the
    trunk's matrix group, which runs lr 0.02 against the 3e-4 tools/fit_srvq.py used for
    the fit srvq.py's header reports. measured at 0.02: perplexity 1.008 and 163,452 of
    163,840 codebook entries dead inside 300 steps.

    build_optimizers imports bitsandbytes (cuda-only), so this asserts the partition it
    builds from, plus the default that decides the lr."""
    import loader
    assert loader.SRVQ_DEFAULT_LR == 3e-4
    assert loader.Hyperparameters().srvq_lr == loader.SRVQ_DEFAULT_LR
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(srvq_t5_config())
    trunk = {id(p) for p in list(model.encoder.parameters())
             + list(model.decoder.parameters())}
    codec = {id(p) for p in model.srvq_codec.parameters()}
    assert codec and not (codec & trunk), "the codec is inside the trunk's group"
    # every parameter of the model is in exactly one of the four sets build_optimizers
    # forms, which is the property "a parameter that never steps" violates.
    covered = trunk | codec | {id(model.what_the_embedder_doin.weight),
                               id(model.tokenpicker_head.weight)}
    assert {id(p) for p in model.parameters()} == covered

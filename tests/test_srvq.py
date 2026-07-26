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
  real data              the corpus, when it is present: the codec runs on real q90
                         decodes at the shipped code budget.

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
SRVQ_CONFIGS = sorted((REPO / "configs").glob("study-*.json"))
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
        "page_height": 6, "page_width": 8, "channels": 3, "patch": 2,
        "width": 16, "heads": 2, "ff_mult": 2,
        "encoder_layers": 1, "decoder_layers": 1,
        "norm": "rmsnorm",
        "slots": 3, "rounds": 4, "codebook_size": 8, "code_dimension": 4,
        "code_token_base": 0, "selection": "nearest",
        "prefix_depth_probabilities": [1, 1, 1, 3],
        "reconstruction_weight": 1.0, "codebook_weight": 1.0, "commitment_weight": 0.25,
        "utilization_ema_decay": 0.99, "dead_code_threshold": 1e-3,
    }
    cfg.update(overrides)
    return cfg


def make_codec(seed=0, **overrides):
    torch.manual_seed(seed)
    return srvq.SRVQCodec(tiny_srvq(**overrides))


def random_samples(codec, batch=4, seed=0):
    """continuous-tone samples in [0, 1], the shape and the range the q90 decode has."""
    g = torch.Generator().manual_seed(seed)
    return torch.rand(batch, codec.page_h, codec.page_w, codec.channels, generator=g)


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
    samples, t = random_samples(codec), teacher(codec)
    t2 = t.clone()
    # shift by 1 mod codebook_size so the code genuinely differs at every (b, slot).
    t2[:, perturbed_round] = (t2[:, perturbed_round] + 1) % codec.codebook_size
    assert not torch.equal(t, t2)

    with torch.no_grad():
        a = codec(samples, teacher_codes=t).quantized
        b = codec(samples, teacher_codes=t2).quantized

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
    samples = random_samples(codec)
    with torch.no_grad():
        a = codec(samples).quantized
        codec.quantizer.codebooks[perturbed_round].add_(
            torch.randn_like(codec.quantizer.codebooks[perturbed_round]))
        b = codec(samples).quantized
    for r in range(perturbed_round):
        assert torch.equal(a.queries[:, r], b.queries[:, r]), f"query of round {r} moved"
        assert torch.equal(a.logits[:, r], b.logits[:, r]), f"score of round {r} moved"
    assert not torch.equal(a.logits[:, perturbed_round], b.logits[:, perturbed_round])


def test_round_zero_consumes_no_prior_codes_at_all():
    """round 0 has no prior-code attention. its module exists (so a reference checkpoint's
    parameter numbering survives) and must never be called -- if it were, round 0's query
    would move when its weights do."""
    codec = make_codec()
    samples = random_samples(codec)
    with torch.no_grad():
        a = codec(samples).quantized
        for p in codec.quantizer.prior_attention[0].parameters():
            p.add_(torch.randn_like(p))
        b = codec(samples).quantized
    assert torch.equal(a.queries[:, 0], b.queries[:, 0])
    assert torch.equal(a.logits, b.logits), "prior_attention[0] reached the graph somewhere"


def test_slots_within_a_round_are_independent_of_each_other():
    """slots in one round execute together and may not consume one another. changing the
    support seen by the batch cannot be used here, so perturb a slot's OWN codebook column
    and assert the other slots' scores are untouched."""
    codec = make_codec()
    samples = random_samples(codec)
    with torch.no_grad():
        a = codec(samples).quantized
        codec.quantizer.codebooks[2, 1].add_(torch.randn_like(codec.quantizer.codebooks[2, 1]))
        b = codec(samples).quantized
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
    samples = random_samples(codec)
    with torch.no_grad():
        a = codec(samples).quantized
        b = codec(torch.zeros_like(samples)).quantized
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
    q = codec(random_samples(codec)).quantized
    assert torch.allclose(q.straight_through_vectors, q.selected_vectors, atol=1e-6)


def test_straight_through_gradient_is_the_identity_onto_the_query():
    """st = q + (selected - q).detach(), so d(st)/d(x) == d(q)/d(x) EXACTLY, for any x
    upstream. compare the two gradients w.r.t. the raster input rather than eyeballing the
    expression."""
    codec = make_codec()
    samples = random_samples(codec).requires_grad_(True)
    out = codec(samples)
    g = torch.randn_like(out.quantized.straight_through_vectors)
    grad_st = torch.autograd.grad(
        (out.quantized.straight_through_vectors * g).sum(), samples, retain_graph=True)[0]
    grad_q = torch.autograd.grad(
        (out.quantized.queries * g).sum(), samples, retain_graph=True)[0]
    assert torch.equal(grad_st, grad_q)
    assert grad_st.abs().max() > 0, "no gradient reached the input at all"


def test_the_codebook_gets_no_gradient_through_the_straight_through_path():
    """the table is trained by codebook_loss, never by the straight-through pass-through.
    if it were, the decoder could move the codebook without the quantization objective."""
    codec = make_codec()
    out = codec(random_samples(codec))
    g = torch.randn_like(out.quantized.straight_through_vectors)
    grad = torch.autograd.grad(
        (out.quantized.straight_through_vectors * g).sum(),
        codec.quantizer.codebooks, retain_graph=True, allow_unused=True)[0]
    assert grad is None or float(grad.abs().max()) == 0.0


def test_selection_is_nearest_neighbour():
    """score = 2*q.t - ||t||^2 is argmin ||q - t||^2 up to a term that does not depend on
    the entry index. assert against a literal cdist argmin."""
    codec = make_codec()
    q = codec(random_samples(codec)).quantized
    for r in range(codec.rounds):
        table = codec.quantizer.codebooks[r]                    # [slots, K, D]
        for s in range(codec.slots):
            d = torch.cdist(q.queries[:, r, s].double(), table[s].double())
            assert torch.equal(d.argmin(dim=-1), q.codes[:, r, s])


def test_teacher_codes_override_selection_and_flow_into_later_rounds():
    codec = make_codec()
    samples, t = random_samples(codec), teacher(codec)
    q = codec(samples, teacher_codes=t).quantized
    assert torch.equal(q.codes, t)
    assert torch.equal(q.selected_vectors, codec.quantizer.lookup(t))


def test_lookup_reproduces_the_selected_vectors():
    codec = make_codec()
    q = codec(random_samples(codec)).quantized
    assert torch.equal(codec.quantizer.lookup(q.codes), q.selected_vectors)


# ============================================================================================
# THE PRESENCE PREFIX (the variable code-depth curriculum)
# ============================================================================================

def test_presence_is_an_explicit_nested_prefix():
    codec = make_codec()
    samples = random_samples(codec, batch=4)
    active = torch.tensor([codec.slots, 2 * codec.slots, 3 * codec.slots, codec.code_count])
    out = codec(samples, active_codes=active)
    present = out.code_present
    for b in range(4):
        assert bool(present[b, : int(active[b])].all())
        assert not bool(present[b, int(active[b]):].any())
        # nested: presence is monotone non-increasing along the stream.
        assert bool((present[b].int().diff() <= 0).all())


def test_the_prefix_is_always_cut_at_a_round_boundary():
    """there is no `prefix_depth_granularity`. the reference's position granularity is
    DELETED, not defaulted-off: slots within a round are computed jointly, so a mid-round
    cut declares absent some slots produced by the same op as the slots kept, which is not
    a variant of this codec but an inconsistent one."""
    codec = make_codec(prefix_depth_probabilities=[1, 1, 1, 1])
    g = torch.Generator().manual_seed(3)
    drawn = codec.sample_active_codes(64, generator=g)
    assert bool((drawn % codec.slots == 0).all()), "a cut landed mid-round"
    assert bool((drawn >= codec.slots).all()), "a drawn depth of 0 would NaN the softmax"
    assert bool((drawn <= codec.code_count).all())
    # the distribution is one weight PER ROUND, and a position-length one is refused.
    assert len(codec.prefix_depth_probabilities) == codec.rounds
    with pytest.raises(ConfigError, match="one per round"):
        make_codec(prefix_depth_probabilities=[1.0] * codec.code_count)


def test_a_shallower_prefix_changes_the_reconstruction_but_not_the_earlier_rounds():
    """the prefix is a curriculum, not a mask bolted on afterwards: truncating it must
    leave the surviving rounds' computation untouched and must change what the decoder
    sees."""
    codec = make_codec()
    samples = random_samples(codec)
    full = torch.full((samples.size(0),), codec.code_count, dtype=torch.int64)
    half = torch.full((samples.size(0),), 2 * codec.slots, dtype=torch.int64)
    with torch.no_grad():
        a, b = codec(samples, active_codes=full), codec(samples, active_codes=half)
    for r in range(2):
        assert torch.equal(a.quantized.queries[:, r], b.quantized.queries[:, r])
    assert not torch.equal(a.reconstruction, b.reconstruction)


def test_absent_positions_are_excluded_from_both_quantizer_losses():
    """a code position the prefix declared absent was still argmaxed -- slots in a round
    are computed jointly -- so it must be excluded by WEIGHT, not by hoping it is."""
    codec = make_codec()
    samples = random_samples(codec)
    with torch.no_grad():
        deep = codec(samples, active_codes=torch.full((4,), codec.code_count))
        shallow = codec(samples, active_codes=torch.full((4,), codec.slots))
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
    out = codec(random_samples(codec))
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
    samples = random_samples(a)
    with torch.no_grad():
        ta = a(samples).loss_terms["srvq_commit"][0]
        tb = b(samples).loss_terms["srvq_commit"][0]
    assert torch.allclose(ta, tb), "the commitment TERM moved with its WEIGHT"
    assert a(samples).loss_terms["srvq_commit"][1] != b(samples).loss_terms["srvq_commit"][1]


def test_it_composes_with_lossbundle_and_total_names_every_term():
    codec = make_codec(reconstruction_weight=1.5, codebook_weight=0.5, commitment_weight=0.25)
    out = codec(random_samples(codec))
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
    q = codec(random_samples(codec)).quantized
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
    out = codec(random_samples(codec))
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
    samples = random_samples(codec)
    with torch.no_grad():
        got, ref = compiled(samples, **kwargs), codec(samples, **kwargs)
    assert torch.equal(got.quantized.codes, ref.quantized.codes)
    assert torch.equal(got.code_tokens, ref.code_tokens)
    assert torch.allclose(got.reconstruction, ref.reconstruction, atol=atol)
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
def test_every_config_branch_compiles_fullgraph(selection):
    _compiled_matches_eager(make_codec(selection=selection), {})


def test_a_second_identically_shaped_call_does_not_recompile():
    """static shapes: no shape here is data-dependent, so the second step must reuse the
    first step's graph. a recompile per step is the whole failure mode this repo's
    performance story is built to avoid."""
    torch._dynamo.reset()
    codec = make_codec()
    compiled = torch.compile(codec, fullgraph=True, backend="eager")
    with torch.no_grad():
        compiled(random_samples(codec, seed=1))
        frames = torch._dynamo.utils.counters["frames"]["ok"]
        for seed in (2, 3, 4):
            compiled(random_samples(codec, seed=seed))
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
    codec = make_codec()
    seen = []
    real = torch.nn.functional.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, **kw):
        if attn_mask is not None:
            seen.append(tuple(attn_mask.shape))
        return real(q, k, v, attn_mask=attn_mask, **kw)

    torch.nn.functional.scaled_dot_product_attention = spy
    try:
        codec(random_samples(codec), active_codes=torch.full((4,), 6, dtype=torch.int64))
    finally:
        torch.nn.functional.scaled_dot_product_attention = real
    assert seen, "no masked attention ran at all; the test would pass vacuously"
    for shape in seen:
        assert len(shape) == 4, shape
        assert shape[1] == 1, f"mask materialized over the head axis: {shape}"
        assert shape[2] == 1, f"mask materialized over the query axis: {shape}"


def test_NO_mask_in_the_codec_varies_along_the_query_axis():
    """there used to be an exception here: `encoder_causal: true` gave the reference's
    strict-causal support encoder a [B,1,S,S] mask, and this test existed to state that
    exception so it stayed one. the flag is DELETED -- an image is not a streamed time
    series -- so the exception is gone and the rule is unconditional."""
    codec = make_codec()
    seen = []
    real = torch.nn.functional.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, **kw):
        if attn_mask is not None:
            seen.append(tuple(attn_mask.shape))
        return real(q, k, v, attn_mask=attn_mask, **kw)

    torch.nn.functional.scaled_dot_product_attention = spy
    try:
        codec(random_samples(codec))
    finally:
        torch.nn.functional.scaled_dot_product_attention = real
    assert seen, "no masked attention ran; the test would prove nothing"
    assert all(s[1] == 1 and s[2] == 1 for s in seen), seen
    assert not hasattr(codec.encoder, "causal")
    assert not hasattr(codec.encoder, "causal_mask")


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
    samples = random_samples(codec, batch=4)
    t = torch.zeros(4, codec.rounds, codec.slots, dtype=torch.int64)   # every slot picks 0
    tel = codec(samples, teacher_codes=t).telemetry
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
    samples = random_samples(codec, batch=4)
    t = torch.arange(4).reshape(4, 1, 1).expand(4, codec.rounds, codec.slots).contiguous()
    tel = codec(samples, teacher_codes=t).telemetry
    assert torch.allclose(tel["srvq/batch_perplexity_slot"],
                          torch.full((codec.rounds, codec.slots), 4.0), atol=1e-5)
    assert torch.allclose(tel["srvq/util_frac"], torch.tensor(1.0))
    assert torch.allclose(tel["srvq/dead_codes"], torch.tensor(0.0))


def test_absent_code_positions_are_not_counted_as_utilization():
    """slots in an absent round were still argmaxed. counting them would overstate
    utilization at shallow prefix depths, which is precisely the number this study reads."""
    codec = make_codec()
    samples = random_samples(codec, batch=4)
    t = torch.zeros(4, codec.rounds, codec.slots, dtype=torch.int64)
    codec(samples, teacher_codes=t, active_codes=torch.full((4,), codec.slots))
    assert float(codec.code_usage_ema[0].sum()) > 0.0
    assert float(codec.code_usage_ema[1:].abs().max()) == 0.0, \
        "an absent round contributed to the usage counts"


def test_the_usage_buffer_never_reaches_the_model():
    """there is no anti-collapse machinery in srvq.py, by design. the usage EMA is an
    instrument: writing it must change no output whatsoever."""
    codec = make_codec()
    samples = random_samples(codec)
    with torch.no_grad():
        a = codec(samples)
        codec.code_usage_ema.copy_(torch.rand_like(codec.code_usage_ema) * 100)
        b = codec(samples)
    assert torch.equal(a.quantized.codes, b.quantized.codes)
    assert torch.equal(a.reconstruction, b.reconstruction)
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


def test_reconstruction_telemetry_is_the_documented_quantity():
    """srvq/recon_rmse8 and srvq/recon_psnr, recomputed from the reconstruction.

    THE DEFINITION IS image_arms' q90_rmse / q90_psnr, deliberately: the codec and the
    reference codec it is supposed to match a rate with must be quoted on ONE scale, or
    "matched rate" cannot be checked by arithmetic. RMSE is in 8-bit code values.

    the ink family this replaces -- bit-error rate, ink recall, ink precision, and the
    ln(ink_pos_weight) threshold that made them mean anything -- is deleted with the 1-bit
    raster it measured. there is no threshold here because there is no binary decision."""
    codec = make_codec()
    samples = random_samples(codec)
    out = codec(samples)
    tel = out.telemetry
    err8 = (out.reconstruction.clamp(0.0, 1.0) - samples) * 255.0
    mse8 = (err8 ** 2).mean()
    assert torch.allclose(tel["srvq/recon_rmse8"], mse8.sqrt(), atol=1e-4)
    assert torch.allclose(tel["srvq/recon_psnr"],
                          10.0 * torch.log10(255.0 ** 2 / mse8), atol=1e-3)
    assert 0.0 <= float(tel["srvq/recon_rmse8"]) <= 255.0
    assert torch.isfinite(tel["srvq/recon_psnr"])


def test_the_metric_clamps_but_the_objective_does_not():
    """a metric quoted against 8-bit sRGB may not credit or charge a model for predicting
    a sample that could not be stored, so the metric clamps. the OBJECTIVE must not: a
    clamp would zero the gradient outside [0, 1] and strand a patch that starts on the
    wrong side of the range."""
    codec = make_codec()
    samples = random_samples(codec)
    out = codec(samples)
    recon = out.reconstruction.detach()
    assert bool((recon < 0).any() or (recon > 1).any()), \
        "the fixture produced no out-of-range prediction; the test would prove nothing"
    manual = torch.nn.functional.mse_loss(recon.float(), samples.float())
    assert torch.allclose(out.loss_terms["srvq_recon"][0], manual)
    clamped = torch.nn.functional.mse_loss(recon.clamp(0, 1).float(), samples.float())
    assert not torch.allclose(out.loss_terms["srvq_recon"][0], clamped), \
        "the objective clamped; it must not"


def test_there_is_no_binary_decision_anywhere_in_the_codec():
    """predict_ink / decision_logit / ink_pos_weight are deleted, not defaulted-off, and
    so is every symbol of the 1-bit bit-packing lineage."""
    codec = make_codec()
    for gone in ("predict_ink", "decision_logit", "ink_pos_weight",
                 "decode_to_image_tokens", "raster_to_support", "support_to_raster"):
        assert not hasattr(codec, gone), gone
    for gone in ("unpack_image_tokens", "pack_bits_to_image_tokens",
                 "validate_raster_batch", "PAGE_H", "PAGE_W", "ROW_BYTES",
                 "IMG_TOKEN_OFFSET", "SIMVQ_KINDS", "PREFIX_GRANULARITY_KINDS"):
        assert not hasattr(srvq, gone), gone


# ============================================================================================
# TILING / SHAPE PLUMBING
# ============================================================================================

@pytest.mark.parametrize("patch", [1, 2, 4, 8, 16])
def test_the_patch_tiling_is_a_lossless_bijection_on_the_image(patch):
    """whichever patch is chosen, image->support must round-trip EXACTLY, or a
    reconstruction number is measuring the reshape."""
    codec = make_codec(page_height=32, page_width=64, channels=3, patch=patch,
                       width=8, heads=2, slots=2, rounds=2, code_dimension=4,
                       codebook_size=4, prefix_depth_probabilities=[1, 1])
    samples = torch.rand(3, 32, 64, 3)
    assert torch.equal(codec.support_to_image(codec.image_to_support(samples)), samples)
    assert codec.tokens == (32 // patch) * (64 // patch)
    assert codec.features == patch * patch * 3


def test_the_shipped_patch_is_the_renderers_patch():
    """the patch is NOT a codec choice: image_arms.PATCH fixes it, and the page geometry
    with it. a config that disagrees with the corpus models a different image."""
    for path in SRVQ_CONFIGS:
        block = json.loads(path.read_text())["model_config"]["srvq"]
        assert block["patch"] == 16, path.name
        assert [block["page_height"], block["page_width"], block["channels"]] == \
            [128, 256, 3], path.name
        assert "tile_height" not in block and "tile_width" not in block, path.name


def test_a_patch_that_does_not_divide_the_page_is_rejected():
    with pytest.raises(ConfigError, match="does not divide"):
        make_codec(page_height=30, patch=7)


def test_code_tokens_are_the_code_ids_offset_into_the_vocab():
    codec = make_codec(code_token_base=256)
    out = codec(random_samples(codec))
    assert torch.equal(out.code_tokens,
                       out.quantized.codes.reshape(4, codec.code_count) + 256)
    assert int(out.code_tokens.min()) >= 256
    assert int(out.code_tokens.max()) < 256 + codec.codebook_size


def test_decode_from_code_tokens_matches_the_joint_forward_when_codes_agree():
    """the sampling path takes ids only -- no encoder, no support, no ground truth. it must
    produce the same image the joint forward's decoder did for the same codes.

    THERE IS NO SECOND DECODE PATH. decode_to_image_tokens, which thresholded and packed
    the result back into the 480-token bit-packing for sample_image_t5.py, is deleted with
    the bit-packing and with sample_image_t5.py."""
    codec = make_codec(code_token_base=256)
    out = codec(random_samples(codec))
    with torch.no_grad():
        again = codec.decode_from_code_tokens(out.code_tokens, present=out.code_present)
    assert torch.allclose(again, out.reconstruction, atol=1e-6)
    assert not hasattr(codec, "decode_to_image_tokens")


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
    # and there is only ONE such set left. simvq and prefix granularity were the other
    # two and are deleted; the schema names them in DEAD_SRVQ_KEYS so a config carrying
    # one is refused rather than told it has a typo.
    for gone in ("SIMVQ_KINDS", "PREFIX_GRANULARITY_KINDS"):
        assert not hasattr(srvq, gone) and not hasattr(srvq_schema, gone), gone
    assert set(srvq_schema.DEAD_SRVQ_KEYS) >= {"simvq", "prefix_depth_granularity",
                                               "encoder_causal", "ink_pos_weight",
                                               "tile_height", "tile_width"}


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
    assert codec.tokens == 128 and codec.features == 768
    assert codec.quantizer.selection == block["selection"]
    assert codec.rate_bits_per_page() == codec.code_count * 9.0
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
    a = json.loads((REPO / "configs/study-base.json").read_text())
    b = json.loads((REPO / "configs/study-mtp.json").read_text())
    ignore = {"run_name", "_note", "_study"}
    assert {k: v for k, v in a.items() if k not in ignore | {"model_config"}} == \
           {k: v for k, v in b.items() if k not in ignore | {"model_config"}}
    ma = {k: v for k, v in a["model_config"].items() if k not in ("mtp",)}
    mb = {k: v for k, v in b["model_config"].items() if k not in ("mtp",)}
    assert ma == mb
    assert a["model_config"].get("mtp") is None
    assert isinstance(b["model_config"]["mtp"], dict)


def test_the_schema_rejects_an_mtp_head_that_cannot_fit_the_code_stream():
    cfg = json.loads((REPO / "configs/study-mtp.json").read_text())
    mc = cfg["model_config"]
    mc["mtp"] = dict(mc["mtp"], num_anchors=320)
    with pytest.raises(ConfigError, match="num_anchors"):
        srvq_schema.validate_srvq_model_config(mc)


def test_the_schema_rejects_a_code_range_that_collides_with_a_special_id():
    cfg = json.loads((REPO / "configs/study-base.json").read_text())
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


# THE SHORT-FIT QUALITY TEST IS DELETED. it asserted `ink_recall > 0.5` and
# `bit_error < blank_baseline` after 300 steps on real 1-bit rasters -- the only
# end-to-end quality assertion the codec had, and it was phrased entirely in the binary
# metrics, against a LOSSLESS RASTER, on a corpus that no longer exists. its continuous
# replacement is a RMSE/PSNR floor against the q90 decode, and that floor is a
# MEASUREMENT on the new corpus, not a number this agent may invent. FLAGGED FOR REVIEW:
# the codec currently has no end-to-end quality assertion at all.


@needs_data
def test_the_codec_runs_on_a_real_batch_at_the_shipped_code_budget():
    """the shipped block, on real q90 decodes, once: shapes, finiteness, and the stream
    length the t5 decoder will actually see."""
    d = np.load(NPZ)
    samples = srvq.samples_from_uint8(torch.from_numpy(d["img"][:4]))
    block = json.loads(
        (REPO / "configs/study-base.json").read_text()
    )["model_config"]["srvq"]
    torch.manual_seed(0)
    codec = srvq.SRVQCodec(block)
    with torch.no_grad():
        out = codec(samples, active_codes=codec.sample_active_codes(4))
    assert out.code_tokens.shape == (4, 320)
    assert out.reconstruction.shape == (4, 128, 256, 3)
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
    cfg = json.loads((REPO / "configs/study-base.json").read_text())
    cfg = dict(cfg["model_config"])
    cfg.update({"num_layers": 2, "dim": 64, "dim_head": 16, "headcount": 4,
                "training_seqlen": 128, "z_loss_coefficient": 5e-5})
    block = dict(page_height=32, page_width=64, channels=3, patch=16,
                 code_token_base=cfg["srvq"]["code_token_base"],
                 codebook_size=32, slots=8, rounds=6,
                 prefix_depth_probabilities=[1, 1, 1, 1, 1, 1])
    block.update(srvq_overrides)
    cfg["srvq"] = tiny_srvq(**block)
    return cfg


def srvq_mtp_config(**srvq_overrides):
    cfg = srvq_t5_config(**srvq_overrides)
    mtp = json.loads(
        (REPO / "configs/study-mtp.json").read_text()
    )["model_config"]["mtp"]
    cfg["mtp"] = {k: v for k, v in mtp.items() if not k.startswith("_")}
    # A*K = 8*4 = 32 and A < code_count = 48.
    cfg["mtp"] = dict(cfg["mtp"], borrow_layers=[0], num_anchors=8, own_window=8)
    return cfg


def srvq_batch(cfg, batch=3, seed=0):
    """(encoder rows, image samples) the shape loader.py hands forward_t5."""
    g = torch.Generator().manual_seed(seed)
    b = cfg["srvq"]
    enc = torch.randint(0, 256, (batch, 32), generator=g)
    img = torch.randint(0, 256, (batch, b["page_height"], b["page_width"], b["channels"]),
                        generator=g, dtype=torch.uint8)
    return enc, srvq.samples_from_uint8(img)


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
    enc, samples = srvq_batch(model.config)
    _, losses, _ = model(input_ids=enc, decoder_input_ids=None, targets=None,
                         encoder_padding_mask=torch.ones_like(enc, dtype=torch.bool),
                         decoder_padding_mask=None, return_logits=False,
                         return_zloss=True, srvq_samples=samples)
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
    enc, samples = srvq_batch(model.config)
    _, losses, _ = model(input_ids=enc, decoder_input_ids=None, targets=None,
                         encoder_padding_mask=torch.ones_like(enc, dtype=torch.bool),
                         decoder_padding_mask=None, return_logits=False,
                         return_zloss=False, srvq_samples=samples)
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
    out = codec(random_samples(codec))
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
        t = codec(random_samples(codec, seed=step)).telemetry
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
    enc, samples = srvq_batch(model.config)
    _, losses, _ = model(input_ids=enc, decoder_input_ids=None, targets=None,
                         encoder_padding_mask=torch.ones_like(enc, dtype=torch.bool),
                         decoder_padding_mask=None, return_logits=False,
                         return_zloss=True, srvq_samples=samples)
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
    enc, samples = srvq_batch(cfg)
    codec = model.srvq_codec
    for depth in (codec.slots, codec.code_count):
        active = torch.full((samples.size(0),), depth, dtype=torch.int64)
        _, losses, _ = model(input_ids=enc, decoder_input_ids=None, targets=None,
                             encoder_padding_mask=torch.ones_like(enc, dtype=torch.bool),
                             decoder_padding_mask=None, return_logits=False,
                             return_zloss=False, srvq_samples=samples, srvq_active_codes=active)
        mtp_loss = losses.aux["mtp"][0]
        assert torch.isfinite(mtp_loss), f"mtp loss is not finite at depth {depth}"
        assert float(mtp_loss) > 0.0
    # and the anchor selection itself, against the row the codec builds.
    out = codec(samples)
    targets, dec_in = codec.build_decoder_stream(
        out.code_tokens, seq_len=cfg["training_seqlen"], pad_token_id=cfg["pad_token_id"],
        eos_token_id=cfg["eos_token_id"],
        active_codes=torch.full((samples.size(0),), codec.slots, dtype=torch.int64))
    A = min(model.mtp_head.num_anchors, targets.size(1))
    anchors, keep = model.mtp_head._select_anchors(targets, targets.size(1), A)
    assert (anchors[keep] >= 1).all(), "an anchor landed on the rolled-in pad"
    assert (targets.gather(1, anchors)[keep] != cfg["pad_token_id"]).all()
    assert (dec_in[:, 0] == cfg["pad_token_id"]).all()


# ============================================================================================
# THE CODE BUDGET IS A CONFIG DECISION, AND THE THREE "REMEDIES" FRAMING IS GONE
#
# There used to be a block here asserting that all three "code-budget remedies" -- lower
# num_anchors, reallocate rounds into slots, turn on simvq -- were reachable from the
# config alone, plus a nine-test SimVQ suite.  All of it is deleted, 2026-07-25, for two
# independent reasons: `simvq` is deleted outright (it was a three-way alternative, and
# every number that motivated and measured it was taken on the retired 1-bit corpus), and
# the framing itself presented a menu.  There is no menu.  The code layout is a config
# decision made once in configs/study-*.json; what survives is the CONSTRUCTION-TIME
# REFUSAL of a layout that does not fit, which is a property of the code and not of any
# corpus, and which is what the two tests below pin.
# ============================================================================================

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


def test_the_study_configs_use_the_datasets_own_special_ids():
    """THE SHIPPED SRVQ CONFIGS ONCE COULD NOT RUN, and this is the test that would have
    said so before a GPU did. the corpus carries pad id 1024 in its ENCODER rows (ascii
    elsewhere) and eos 1025; a config declaring pad 768 / vocab 832 indexed 1024 into an
    832-wide embedding and died with a device-side assert on the first batch. THE SPECIAL
    IDS ARE THE DATASET'S; only the code range is the codec's to choose.

    the reference is now data/prepare_tinystories_jxl.py's own constant rather than a
    sibling config, because the analytic-tokenizer configs that used to hold it are
    deleted along with the tokenizer."""
    DATASET_PAD = 1024          # data/prepare_tinystories_jxl.PAD_ID
    for path in SRVQ_CONFIGS:
        cfg = json.loads(path.read_text())
        mc = cfg["model_config"]
        assert "tinystories_img" in cfg["input_npz"], path.name
        assert mc["pad_token_id"] == DATASET_PAD, (
            f"{path.name}: pad_token_id={mc['pad_token_id']} but the corpus writes "
            f"{DATASET_PAD} into its encoder rows verbatim")
        assert mc["eos_token_id"] > mc["pad_token_id"], path.name
        assert mc["vocab_size"] > mc["mask_token_start_id"], path.name
        # and the code range fits under them, disjointly.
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
    enc, samples = srvq_batch(cfg)
    active = (model.srvq_codec.sample_active_codes(samples.size(0)) if curriculum else None)
    args = dict(input_ids=enc, decoder_input_ids=None, targets=None,
                encoder_padding_mask=torch.ones_like(enc, dtype=torch.bool),
                decoder_padding_mask=None, return_logits=False, return_zloss=True,
                srvq_samples=samples, srvq_active_codes=active)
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

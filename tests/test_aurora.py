"""aurora.py: the port is checked against the released reference, not against a paraphrase.

Four things are asserted here and they are not the same kind of thing.

  1. NUMERICAL FIDELITY. tests/reference/aurora_upstream.py is the upstream implementation,
     vendored verbatim (MIT). our optimizer's parameter trajectory is compared to it
     element by element. the tolerance is ZERO -- see test_matches_the_reference_exactly
     for why that is a legitimate thing to demand of this particular port and what would
     have to change for it not to be.
  2. THE SPLIT IS A PARTITION. every parameter of the model is governed by exactly one
     optimizer, under both settings of the `optimizer` key. this is the property whose
     violation produced a 4-D codebook that never stepped; narrowing the matrix group from
     `ndim >= 2` to `ndim == 2` for aurora is exactly the kind of edit that reintroduces it.
  3. DEFAULT-OFF IS BIT-IDENTICAL. optimizer="adam8bit" must produce the ensemble the
     trainer produced before this file existed, parameter for parameter and lr for lr.
  4. THE MECHANISM IS REAL, AND OUR TELEMETRY'S VIEW OF IT. Aurora's whole claim is about
     the ROW NORMS of the update on a tall matrix. test_muon_starves_rows_and_aurora_does_not
     measures that directly; test_the_group_instrumenter_cannot_see_row_death records what
     the existing per-group instrument does and does not show, which is a fact about our
     instrument rather than about Aurora.

bitsandbytes is cuda-only, so build_optimizers cannot be called on a cpu box without help.
`fake_bnb` below substitutes torch.optim.Adam for bnb.optim.Adam8bit for the duration of a
test. that is test infrastructure, not a shim in the trainer: it changes which Adam gets
constructed, which is precisely the axis these tests do not assert on (they assert on WHICH
PARAMETERS land in WHICH GROUP at WHICH lr).
"""
import contextlib
import math
import sys
import types

import pytest
import torch

from conftest import build, tiny_config

import loader
from aurora import Aurora, aurora_direction, polar

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent / "reference"))
import aurora_upstream  # noqa: E402  the vendored oracle


# --- infrastructure ----------------------------------------------------------------------

@contextlib.contextmanager
def fake_bnb():
    """bnb.optim.Adam8bit -> torch.optim.Adam, so build_optimizers runs without cuda."""
    mod = types.ModuleType("bitsandbytes")
    mod.optim = types.SimpleNamespace(Adam8bit=torch.optim.Adam)
    saved = sys.modules.get("bitsandbytes")
    sys.modules["bitsandbytes"] = mod
    try:
        yield
    finally:
        if saved is None:
            sys.modules.pop("bitsandbytes", None)
        else:
            sys.modules["bitsandbytes"] = saved


def leverage_skewed_grad(shape, seed, dead_stride=7, dead_scale=1e-4):
    """a gradient with a deliberately starved row population.

    the pathology Aurora is about is not exotic: it is what a momentum buffer looks like
    once some rows have stopped receiving signal. rather than wait for it to emerge, it is
    constructed, so the test measures the update rule and not the luck of a seed.
    """
    g = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
    g[::dead_stride] *= dead_scale
    return g


# --- 1. numerical fidelity ---------------------------------------------------------------

@pytest.mark.parametrize("shape", [(1024, 128), (512, 128), (128, 128), (128, 512),
                                   (96, 32), (2048, 256)])
@pytest.mark.parametrize("pp_iterations", [1, 2, 3])
@pytest.mark.parametrize("weight_decay", [0.0, 0.025])
def test_matches_the_reference_exactly(shape, pp_iterations, weight_decay):
    """our Aurora.step and upstream aurora() move the weight to the SAME BITS.

    the tolerance is exactly zero, and that is a deliberate choice rather than luck. the
    port keeps upstream's operation order, its dtypes, its fp32 polar, its in-place
    lerp arithmetic and its CANS-12 constants; the three documented deviations (no
    isfinite sync, no clobbering of p.grad, the guarded no-op weight-decay multiply by
    1.0) are all provably value-preserving. so any nonzero difference here is a REAL
    divergence in the update rule, not floating-point weather, and an atol would only
    hide it. if this ever fails on a new device, the thing to check first is whether the
    matmul backend changed -- and then to say so in the failure, not to loosen the bound.
    """
    W0 = torch.randn(shape, generator=torch.Generator().manual_seed(11)) * 0.02
    ours, ref = W0.clone(), W0.clone()
    ref_buf = torch.zeros_like(W0)
    opt = Aurora([ours], lr=0.05, weight_decay=weight_decay,
                 pp_iterations=pp_iterations)
    for t in range(6):
        g = leverage_skewed_grad(shape, seed=100 + t) * (0.1 if t % 2 else 1.0)
        ours.grad = g.clone()
        opt.step()
        aurora_upstream.aurora(ref, g.clone(), ref_buf, eta=0.05,
                               weight_decay=weight_decay, pp_iterations=pp_iterations)
        assert torch.equal(ours, ref), (
            f"step {t}: max |ours - reference| = {(ours - ref).abs().max().item():.3e}")
    # and the weight actually moved, so the equality above is not two frozen tensors.
    assert (ours - W0).abs().max() > 1e-4


def test_our_polar_is_the_references_polar():
    for shape in [(64, 16), (16, 64), (32, 32)]:
        G = torch.randn(shape, generator=torch.Generator().manual_seed(5))
        assert torch.equal(polar(G), aurora_upstream.polar(G))


def test_the_momentum_buffer_is_not_the_gradient_and_the_gradient_survives():
    """upstream computes the Nesterov combine INTO p.grad. we do not, and the
    instrumenter reads p.grad after the step, so this is load-bearing."""
    W = torch.randn(64, 16)
    g = torch.randn(64, 16)
    W.grad = g.clone()
    Aurora([W], lr=0.01).step()
    assert torch.equal(W.grad, g), "Aurora overwrote p.grad"


# --- the paper's equations, checked directly ---------------------------------------------

def test_polar_maps_singular_values_to_one():
    """polar(G) = U V^T means every nonzero singular value becomes 1. CANS-12 is an
    approximation, so this is the accuracy claim of the Newton-Schulz schedule."""
    for shape in [(256, 64), (64, 256), (128, 128)]:
        G = torch.randn(shape, generator=torch.Generator().manual_seed(7))
        s = torch.linalg.svdvals(polar(G))
        assert (s - 1.0).abs().max() < 2e-3, (shape, s.min().item(), s.max().item())


def test_aurora_solves_its_stated_constraints_on_a_tall_matrix():
    """max <G,U> s.t. U^T U = I_n and ||U_i,:||^2 = n/m.

    both constraints are checked on the returned direction, with the aspect-ratio scale
    (sqrt(m/n), the last line of aurora_direction) divided back out. this is the test
    that validates against the paper's equation rather than against upstream's code.
    """
    m, n = 1024, 128
    M = leverage_skewed_grad((m, n), seed=3)
    U = aurora_direction(M, pp_iterations=3) / math.sqrt(m / n)
    # Stiefel: U^T U = I_n.
    gram = U.mT @ U
    assert (gram - torch.eye(n)).abs().max() < 5e-3
    # row-oblique: every row norm is sqrt(n/m).
    rows = U.norm(dim=-1)
    target = math.sqrt(n / m)
    assert (rows / target - 1.0).abs().max() < 0.05, (rows.min().item(), rows.max().item())


def test_more_iterations_move_the_row_norms_toward_the_target():
    """pp_iterations is the knob the paper says converges by about 3. it must actually
    be a knob: one round should be measurably less uniform than three."""
    m, n = 1024, 128
    M = leverage_skewed_grad((m, n), seed=4)
    spread = []
    for k in (1, 2, 3):
        U = aurora_direction(M, pp_iterations=k) / math.sqrt(m / n)
        r = U.norm(dim=-1) / math.sqrt(n / m)
        spread.append((r.max() - r.min()).item())
    assert spread[0] > spread[1] > spread[2], spread


def test_square_and_wide_matrices_get_plain_muon():
    """the m <= n branch must be the polar factor and nothing else -- no row balancing,
    no aspect scale (max(1, m/n) is 1 there)."""
    for shape in [(128, 128), (64, 256)]:
        M = torch.randn(shape, generator=torch.Generator().manual_seed(9))
        assert torch.equal(aurora_direction(M), polar(M))


# --- 2. the split is a partition ---------------------------------------------------------

def _governance(ensemble):
    """param id -> list of optimizers that own it."""
    owners = {}
    for opt in ensemble:
        for pg in opt.param_groups:
            for p in pg["params"]:
                owners.setdefault(id(p), []).append(opt)
    return owners


@pytest.mark.parametrize("optimizer", ["adam8bit", "aurora", "muon"])
def test_every_parameter_is_governed_exactly_once(optimizer):
    """no parameter ungoverned (it would accumulate gradient and never step) and none
    double-governed (it would take two steps a step, at two learning rates)."""
    model = build(tiny_config())
    with fake_bnb():
        ensemble = loader.build_optimizers(model, is_t5_model=False, optimizer=optimizer)
    owners = _governance(ensemble)
    params = dict(model.named_parameters())
    ungoverned = sorted(n for n, p in params.items() if id(p) not in owners)
    doubled = sorted(n for n, p in params.items() if len(owners.get(id(p), [])) > 1)
    assert not ungoverned, f"never step: {ungoverned}"
    assert not doubled, f"stepped twice: {doubled}"
    assert set(owners) == {id(p) for p in params.values()}, \
        "an optimizer owns a tensor that is not a parameter of the model"


@pytest.mark.parametrize("optimizer", ["adam8bit", "aurora", "muon"])
def test_the_partition_holds_with_the_srvq_codec_and_its_4d_codebook(optimizer):
    """the codebook is [rounds, slots, codebook_size, code_dimension]. it must be in an
    optimizer -- a codec that never steps is a tokenizer that never moves -- and it must
    NOT be in aurora's: there is no polar factor of a 4-D tensor, and the codec runs at
    its own lr for reasons loader.build_optimizers documents at length.

    this is the shape that broke the ORIGINAL `ndim == 2` / `ndim < 2` split. narrowing
    the matrix group back to `ndim == 2` for the aurora path is the same edit, so the
    same tensor is checked again from the other side.
    """
    from test_srvq import srvq_t5_config
    import pgptlformer
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(srvq_t5_config())
    codebooks = model.srvq_codec.quantizer.codebooks
    assert codebooks.ndim == 4
    with fake_bnb():
        ensemble = loader.build_optimizers(model, is_t5_model=True, optimizer=optimizer)
    owners = _governance(ensemble)
    params = dict(model.named_parameters())
    assert not [n for n, p in params.items() if id(p) not in owners], "ungoverned"
    assert not [n for n, p in params.items() if len(owners[id(p)]) > 1], "double-governed"
    # the codebook is owned, and by something that is not Aurora.
    assert len(owners[id(codebooks)]) == 1
    assert not isinstance(owners[id(codebooks)][0], Aurora)
    assert owners[id(codebooks)][0].param_groups[0]["lr"] == loader.SRVQ_DEFAULT_LR
    if optimizer != "adam8bit":
        aur = [o for o in ensemble if isinstance(o, Aurora)]
        assert len(aur) == 1
        owned = {id(p) for pg in aur[0].param_groups for p in pg["params"]}
        assert all(params[n].ndim == 2 for n in params if id(params[n]) in owned)
        # and no part of the codec is in it at all: it is trained by a disjoint objective.
        assert not (owned & {id(p) for p in model.srvq_codec.parameters()})


@pytest.mark.parametrize("optimizer", ["adam8bit", "aurora", "muon"])
def test_the_split_sends_matrices_to_aurora_and_everything_else_to_adam(optimizer):
    """WHICH parameters Aurora governs, stated as an assertion rather than a comment.

    Aurora: the 2-D weight matrices of the trunk blocks -- attention q/k/v/out and the
    MLP's fused_denseproj_in (tall, [ff_mult*2*dim, dim]) and denseproj_out (wide).
    AdamW: the embedding (its own group at lr 0.3), the unembedding (0.002), every bias,
    every norm weight, every learned scalar, and anything with ndim != 2.
    """
    model = build(tiny_config())
    with fake_bnb():
        ensemble = loader.build_optimizers(model, is_t5_model=False, optimizer=optimizer)
    auroras = [o for o in ensemble if isinstance(o, Aurora)]
    by_id = {id(p): n for n, p in model.named_parameters()}
    if optimizer == "adam8bit":
        assert not auroras, "the default must not construct an Aurora"
        return
    assert len(auroras) == 1
    # "muon" is the same class with the leverage correction off, and nothing else.
    assert auroras[0].param_groups[0]["row_balance"] is (optimizer == "aurora")
    governed = {by_id[id(p)] for pg in auroras[0].param_groups for p in pg["params"]}
    expected = {n for n, p in model.named_parameters()
                if p.ndim == 2 and n.startswith("lambdaformer.")}
    assert governed == expected, sorted(governed ^ expected)
    # the two shapes the paper cares about are both present and on the tall side of the
    # branch for the up/gate projection.
    tall = {n for n, p in model.named_parameters()
            if n in governed and p.shape[0] > p.shape[1]}
    assert any("fused_denseproj_in" in n for n in tall), sorted(tall)
    # and the embedding/unembedding did NOT go to aurora: their rows are tokens.
    assert not any("embedder" in n or "tokenpicker" in n for n in governed)


def test_aurora_refuses_a_non_2d_parameter_at_construction():
    """not per step -- at construction, once. a hot path here does not inspect shapes."""
    with pytest.raises(ValueError, match="2-D"):
        Aurora([torch.zeros(4)], lr=0.01)
    with pytest.raises(ValueError, match="2-D"):
        Aurora([torch.zeros(2, 3, 4)], lr=0.01)


def test_the_hyperparameter_table_is_plumbed():
    """loader.AURORA_HPARAMS names a real dataclass field and a real Aurora argument for
    every entry: a knob that exists in the config and is not passed through is a setting
    you think you changed."""
    import inspect
    fields = {f.name for f in __import__("dataclasses").fields(loader.Hyperparameters)}
    sig = inspect.signature(Aurora.__init__).parameters
    for kw, field in loader.AURORA_HPARAMS.items():
        assert field in fields, f"{field} is not a Hyperparameters field"
        assert kw in sig, f"{kw} is not an Aurora argument"
    args = loader.Hyperparameters()
    kwargs = loader.aurora_kwargs_from_args(args)
    assert kwargs["lr"] == args.aurora_lr and kwargs["pp_beta"] == args.aurora_pp_beta
    # the reference's defaults, except weight_decay -- see the loader comment.
    assert kwargs["momentum"] == 0.95 and kwargs["nesterov"] is True
    assert kwargs["pp_iterations"] == 2 and kwargs["pp_beta"] == 0.5
    assert kwargs["weight_decay"] == 0.0, \
        "upstream defaults to 0.025; this fork defaults to 0 on purpose, see loader.py"


# --- 3. default-off is bit-identical -----------------------------------------------------

def test_the_default_is_the_ensemble_the_trainer_had_before():
    """optimizer defaults to adam8bit and adam8bit is the pre-existing code path.

    asserted structurally (four groups, the pre-existing lrs, the ndim >= 2 / ndim < 2
    split as it was) rather than by string-comparing source, because the property that
    matters is what each parameter is stepped BY and AT.
    """
    assert loader.Hyperparameters().optimizer == "adam8bit"
    model = build(tiny_config())
    with fake_bnb():
        ensemble = loader.build_optimizers(model, is_t5_model=False)
        explicit = loader.build_optimizers(model, is_t5_model=False, optimizer="adam8bit")
    for ens in (ensemble, explicit):
        assert len(ens) == 4
        assert [pg["lr"] for o in ens for pg in o.param_groups] == [0.3, 0.002, 0.02, 0.02]
        assert not any(isinstance(o, Aurora) for o in ens)
        blocks = list(model.lambdaformer.blocks.parameters())
        assert {id(p) for p in ens[2].param_groups[0]["params"]} == \
            {id(p) for p in blocks if p.ndim >= 2}
        assert {id(p) for p in ens[3].param_groups[0]["params"]} == \
            {id(p) for p in blocks if p.ndim < 2}


def test_the_default_path_steps_to_the_same_bits_as_the_old_hand_built_ensemble():
    """the strong form: run the default ensemble and a literal transcription of the
    pre-change construction on two copies of the same model and demand equality."""
    torch.manual_seed(2)
    a, b = build(tiny_config()), build(tiny_config())
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
    with fake_bnb():
        ens_a = loader.build_optimizers(a, is_t5_model=False)
    blocks = list(b.lambdaformer.blocks.parameters())
    ens_b = [torch.optim.Adam([b.what_the_embedder_doin.weight], lr=0.3, betas=(0.9, 0.95)),
             torch.optim.Adam([b.tokenpicker_head.weight], lr=0.002, betas=(0.9, 0.95)),
             torch.optim.Adam([p for p in blocks if p.ndim >= 2], lr=0.02, betas=(0.9, 0.95)),
             torch.optim.Adam([p for p in blocks if p.ndim < 2], lr=0.02, betas=(0.9, 0.95))]
    for step in range(3):
        g = torch.Generator().manual_seed(step)
        for pa, pb in zip(a.parameters(), b.parameters()):
            grad = torch.randn(pa.shape, generator=g)
            pa.grad, pb.grad = grad.clone(), grad.clone()
        for o in ens_a:
            o.step()
        for o in ens_b:
            o.step()
        for (n, pa), pb in zip(a.named_parameters(), b.parameters()):
            assert torch.equal(pa, pb), f"step {step}: {n} diverged from the old ensemble"


def test_an_unknown_optimizer_name_is_a_startup_error_not_a_silent_default():
    from config_utils import ConfigError
    args = loader.Hyperparameters()
    with pytest.raises(ConfigError, match="optimizer must be one of"):
        loader.merge_config(args, {"optimizer": "adamw"})
    with pytest.raises(ConfigError, match="optimizer must be one of"):
        loader.merge_config(loader.Hyperparameters(), {"optimizer": "Aurora"})
    # and the two legal values pass.
    for name in loader.OPTIMIZER_CHOICES:
        assert loader.merge_config(loader.Hyperparameters(),
                                   {"optimizer": name}).optimizer == name


# --- 4. it optimizes, and the mechanism is real ------------------------------------------

def test_it_converges_on_a_convex_problem():
    """least squares in a tall matrix variable: f(W) = 0.5||X W - Y||_F^2, strictly
    convex in W for full-rank X. a spectral optimizer takes unit-RMS steps, so it
    converges to an O(lr) neighbourhood and then oscillates -- the lr is annealed to zero
    (the trainer's own release schedule does the same) so the limit is the minimizer.
    """
    torch.manual_seed(0)
    m, n, b = 512, 64, 256
    Wstar = torch.randn(m, n)
    X = torch.randn(b, m)
    Y = X @ Wstar
    W = torch.zeros(m, n, requires_grad=True)
    steps = 400
    opt = Aurora([W], lr=0.5)
    losses = []
    for t in range(steps):
        for pg in opt.param_groups:
            pg["lr"] = 0.5 * (1 - t / steps)
        loss = 0.5 * (X @ W - Y).pow(2).sum()
        W.grad = None
        loss.backward()
        losses.append(loss.item())
        opt.step()
    assert losses[-1] < losses[0] * 1e-4, (losses[0], losses[-1])
    assert losses[-1] < losses[len(losses) // 2], "it stopped making progress"
    assert all(math.isfinite(v) for v in losses)


def test_muon_starves_rows_and_aurora_does_not():
    """THE CENTRAL CLAIM, measured on one update.

    Muon's update on a tall matrix is polar(M), whose row norms are the square roots of
    M's leverage scores and are free to be anything. Aurora's are sqrt(n/m) by
    construction. with a momentum buffer whose every 7th row has been starved, this is
    the difference between rows that get ~1e-2 of the mean update and rows that get ~1.
    """
    m, n = 1024, 128
    M = leverage_skewed_grad((m, n), seed=13)
    dead = slice(None, None, 7)
    muon = polar(M) * math.sqrt(m / n)
    aur = aurora_direction(M, pp_iterations=3)

    def row_ratio(U):
        r = U.norm(dim=-1)
        return (r[dead].mean() / r.mean()).item(), (r.max() / r.min()).item()

    muon_share, muon_spread = row_ratio(muon)
    aur_share, aur_spread = row_ratio(aur)
    # Muon: the starved rows get a small fraction of the average row's update ...
    assert muon_share < 0.1, muon_share
    # ... and the whole matrix's row norms span orders of magnitude.
    assert muon_spread > 20, muon_spread
    # Aurora: the starved rows get their share, and every row norm is the same.
    assert aur_share > 0.95, aur_share
    assert aur_spread < 1.2, aur_spread


def test_the_starvation_is_self_reinforcing_under_muon_over_many_steps():
    """one update is a snapshot; the paper's claim is a FEEDBACK LOOP. a linear model
    whose targets carry no signal for a subset of neurons is trained under both rules and
    the cumulative movement of those rows is compared. under Muon they stay where they
    started; under Aurora they move."""
    torch.manual_seed(0)
    m, n, b = 256, 32, 128
    X = torch.randn(b, n)
    Wstar = torch.randn(m, n)
    weight = torch.ones(m)
    weight[::7] = 1e-3      # these output units carry almost no loss

    def run(direction):
        W = torch.zeros(m, n)
        buf = torch.zeros_like(W)
        for t in range(150):
            R = (X @ W.mT - X @ Wstar.mT) * weight       # [b, m]
            G = R.mT @ X                                  # dL/dW, [m, n]
            buf.lerp_(G, 0.05)
            W -= 0.02 * direction(G.lerp(buf, 0.95))
        return W.norm(dim=-1)

    muon_rows = run(lambda M: polar(M) * math.sqrt(m / n))
    aur_rows = run(lambda M: aurora_direction(M, pp_iterations=2))
    starved = slice(None, None, 7)
    muon_share = (muon_rows[starved].mean() / muon_rows.mean()).item()
    aur_share = (aur_rows[starved].mean() / aur_rows.mean()).item()
    assert muon_share < 0.35, muon_share
    assert aur_share > 0.9, aur_share
    assert aur_share > muon_share * 2


# --- the instrument, looked at rather than trusted ---------------------------------------

def test_the_group_instrumenter_reads_aurora_without_inventing_a_second_moment():
    """Aurora has no exp_avg_sq, and record_optimizer_state used to be able to read
    nothing else.

    the eager path forms the reported update as m/sqrt(v), so it asked
    dequantize_optimizer_moment for moment 2 -- which, faced with a state dict holding
    only a momentum buffer, RAISES rather than inventing a plausible number (that refusal
    is the right behaviour and is why the module is trustworthy). so a Muon-family
    optimizer had to bring its own answer: Aurora(track_update=True) caches the
    orthogonalized direction it actually steps along, and the instrumenter reports that.
    both halves are pinned here -- the raise when the direction is absent, and the real
    number when it is there -- because a change that removed either would be silent.
    """
    from mtp_instrumentation import GroupInstrumenter
    import json
    import os
    import tempfile
    model = build(tiny_config())
    for p in model.parameters():
        p.grad = torch.randn_like(p)

    # (a) an Aurora that does NOT track its update is unreadable, loudly.
    blind = Aurora([p for p in model.lambdaformer.parameters() if p.ndim == 2], lr=0.05)
    blind.step()
    with pytest.raises(NotImplementedError, match="cannot read moment 2"):
        from mtp_instrumentation import dequantize_optimizer_moment
        dequantize_optimizer_moment(blind.state[next(iter(blind.state))], 2)

    # (b) the ensemble the loader builds under instrumentation does track it.
    with fake_bnb():
        ensemble = loader.build_optimizers(model, is_t5_model=False, optimizer="aurora",
                                           instrument_fp32_adam=True)
    assert any(isinstance(o, Aurora) and o.track_update for o in ensemble), \
        "build_optimizers must switch track_update on when instrumentation is on"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "g.jsonl")
        inst = GroupInstrumenter(model, ensemble, out_path=path, every=1,
                                 borrow_layers=set())
        for o in ensemble:
            o.step()
        inst.record_optimizer_state(0)
        rec = inst.emit(0)
        inst.close()
        assert [json.loads(l) for l in open(path)][1]["step"] == 0
    entry = rec["groups"]["decoder_other"]
    assert math.isfinite(entry["update_l2"]) and entry["update_l2"] > 0
    assert math.isfinite(entry["exp_avg_l2"]) and entry["exp_avg_l2"] > 0
    # the reported update is the ORTHOGONALIZED one, not m/sqrt(v). a polar factor of an
    # [m, n] matrix has Frobenius norm sqrt(min(m, n)), scaled by sqrt(max(1, m/n)); the
    # group also contains Adam-stepped biases and scalars, so this is a range and not an
    # identity -- but m/(sqrt(v)+1e-8) on a zero v would be ~1e8 per element and is what
    # the range excludes.
    n_aurora = sum(p.numel() for p in model.lambdaformer.parameters() if p.ndim == 2)
    assert 0.1 < entry["update_l2"] / math.sqrt(n_aurora) < 10, entry["update_l2"]
    # and the decoder_other group MIXES aurora matrices with Adam-stepped biases and
    # learned scalars, so exp_avg_sq_l2 there is the Adam half's second moment alone.
    # THIS IS A CAVEAT FOR ANY AURORA-VS-ADAM READING OF THAT COLUMN: it is not
    # comparable across the two arms, because in one arm it covers the whole group and
    # in the other it covers only the parameters that are not matrices.
    assert entry["exp_avg_sq_l2"] >= 0.0


def test_the_group_instrumenter_sees_row_death_now_and_the_elementwise_columns_still_do_not():
    """WHAT THIS TEST USED TO SAY, AND WHY IT CHANGED.

    it used to be called ...cannot_see_row_death_and_that_is_worth_knowing, and it pinned
    a GAP: mtp_instrumentation aggregated ELEMENTWISE -- per-group L2 norms and log2
    histograms over every element -- and every one of those reductions is invariant to a
    permutation of the elements. a dead-row population is structure in the ROW index, so
    it was invisible by construction rather than by tuning, and the measured consequence
    is in evidence/aurora-neuron-death/RESULTS.md: ground-truth row spread differed 15-25x
    between Muon and Aurora while the only telemetry column that moved at all,
    exp_avg_abs_p99/p50, differed 2.0-2.5x and only after step 125.

    the gap is now closed by a per-tensor row reduction (mtp_instrumentation._row_reduce,
    instrument_rows), so this test asserts the CAPABILITY instead of the absence of it.
    the first half is kept exactly as it was -- the elementwise histogram is still blind,
    that was never a bug in it -- and the second half is the new measurement, on the same
    Muon update the old test built.
    """
    from mtp_instrumentation import (_log_hist, _row_reduce, _hist_quantiles,
                                     _hist_frac_below, HIST_LO, HIST_HI, HIST_BINS,
                                     ROW_HIST_LO, ROW_HIST_HI, ROW_MAX, ROW_MIN,
                                     ROW_STARVED_FRACTION)
    m, n = 512, 64
    M = leverage_skewed_grad((m, n), seed=17)
    muon = polar(M) * math.sqrt(m / n)
    lo, hi = HIST_LO[2], HIST_HI[2]          # the |update| histogram's range
    h_real = _log_hist(muon.reshape(-1), lo, hi, HIST_BINS)
    shuffled = muon.reshape(-1)[torch.randperm(muon.numel())]
    h_shuf = _log_hist(shuffled, lo, hi, HIST_BINS)
    assert torch.equal(h_real.sum(0), h_shuf.sum(0)), \
        "if these ever differ, the histogram has become order-sensitive and this test is stale"
    # -- and now the row reduction, which is what the instrument emits.
    rows = muon.norm(dim=-1)
    acc, hist = _row_reduce(muon)
    assert abs(float(acc[ROW_MAX]) - float(rows.max())) <= 1e-6 * float(rows.max())
    assert abs(float(acc[ROW_MIN]) - float(rows.min())) <= 1e-6 * float(rows.min())
    spread = float(acc[ROW_MAX] / acc[ROW_MIN])
    assert spread > 20, spread
    # the same statistic on the SHUFFLED tensor -- the one the elementwise histogram
    # cannot tell apart from the real one -- is a couple of percent, not 20x.
    shuf_acc, _ = _row_reduce(shuffled.reshape(m, n))
    assert float(shuf_acc[ROW_MAX] / shuf_acc[ROW_MIN]) < spread / 10
    # and the starved population is reported as a population, from the row histogram
    counts = hist.tolist()
    med = _hist_quantiles(counts, ROW_HIST_LO, ROW_HIST_HI, (0.5,))[0]
    frac = _hist_frac_below(counts, ROW_HIST_LO, ROW_HIST_HI, ROW_STARVED_FRACTION * med)
    exact = float((rows < ROW_STARVED_FRACTION * rows.median()).float().mean())
    assert abs(frac - exact) <= 0.02, f"starved {frac} vs exact {exact}"
    assert exact > 0.1, "the constructed pathology should starve ~1/7 of the rows"


def test_an_aurora_run_takes_the_eager_path_and_the_row_family_works_there():
    """THE PATH THE MEASUREMENT ACTUALLY RUNS ON, AND THE CONTRAST IT HAS TO SHOW.

    build_optimizers puts the 2-D matrices on Aurora, so the ensemble is not
    all-FusedInstrumentedAdam and GroupInstrumenter falls back to its eager path -- which
    is where the aurora-probe runs in evidence/aurora-neuron-death were instrumented. a
    row family that lived only inside the fused optimizer would be a row family that never
    runs on the runs it was built for.

    the assertion is the paper's claim, measured THROUGH the instrument on the two arms
    that differ only in row_balance: on a leverage-skewed momentum buffer, the plain polar
    update (muon) has strongly non-uniform row norms on a tall matrix and the row-oblique
    one (aurora) does not."""
    from mtp_instrumentation import (GroupInstrumenter, load_run, ROW_STATS, ROW_MAX,
                                     ROW_MIN, ROW_N)
    import tempfile, os as _os
    spread = {}
    for arm, balance in (("muon", False), ("aurora", True)):
        torch.manual_seed(0)
        model = build(tiny_config())
        # a REAL gradient with a starved row population, so the row columns have something
        # to be right about rather than gaussian noise.
        for _, q in model.named_parameters():
            g = torch.randn_like(q)
            if q.ndim == 2:
                g.reshape(-1, q.shape[-1])[::7] *= 1e-4
            q.grad = g
        mats = [q for q in model.lambdaformer.parameters() if q.ndim == 2]
        rest = [q for q in model.parameters() if id(q) not in {id(x) for x in mats}]
        opts = [Aurora(mats, lr=0.05, track_update=True, row_balance=balance),
                torch.optim.Adam(rest, lr=0.02)]
        tall = {id(q) for q in mats if q.shape[0] > q.shape[1]}
        assert tall, "the fixture has no tall matrix and the claim lives on tall matrices"
        with tempfile.TemporaryDirectory() as d:
            path = _os.path.join(d, "g.jsonl")
            inst = GroupInstrumenter(model, opts, out_path=path, every=1, drift=True,
                                     rows=True, borrow_layers=set())
            assert inst._sink is None, "an Aurora ensemble must not take the fused path"
            inst.record_gradients(0)
            for o in opts:
                o.step()
            inst.record_optimizer_state(0)
            rec = inst.emit(0)
            inst.close()
            header, steps, arr = load_run(path)
        j = ROW_STATS.index("update")
        names = dict(model.named_parameters())
        live = [t for t, n in enumerate(header["arrays"]["tensor_names"])
                if arr["row_acc"][-1, t, j, ROW_N] > 0 and id(names[n]) in tall]
        assert live, "no tall tensor reported update rows on the eager path"
        spread[arm] = max(
            float(arr["row_acc"][-1, t, j, ROW_MAX] / arr["row_acc"][-1, t, j, ROW_MIN])
            for t in live)
        for g, e in rec["groups"].items():
            assert "row_spread_update" in e and "row_starved_drift" in e
    print(f"\nupdate row spread on tall matrices: muon {spread['muon']:.1f}, "
          f"aurora {spread['aurora']:.2f}")
    assert spread["aurora"] < 2.0, spread
    assert spread["muon"] > 5 * spread["aurora"], spread


# --- 5. compile --------------------------------------------------------------------------

def test_the_orthogonalization_compiles_fullgraph_with_static_shapes():
    """WHETHER A MUON-FAMILY UPDATE CAN BE COMPILED, answered rather than assumed.

    IT CAN, WITH dynamic=False. aurora_direction has no data-dependent control flow --
    `m <= n` and the pp_iterations loop are python branches on shapes and a static int,
    which dynamo specializes and unrolls, and CANS-12 is a fixed tuple of python floats.
    so fullgraph=True holds and there is no graph break, and the compiled output is
    bit-equal to eager (asserted below).

    IT CANNOT ONCE DYNAMO GOES DYNAMIC, and the reason is one line rather than anything
    deep: the trailing Muon aspect-ratio scale sqrt(max(1, m/n)) is a SymFloat when the
    sizes are symbolic, and torch 2.5.1's dynamo raises "torch.* op returned non-Tensor
    float" on it under fullgraph=True (for `** 0.5` and for math.sqrt alike).

    the timing of that failure is the trap and is why it is pinned here. the FIRST
    compile specializes on concrete sizes and succeeds. the failure arrives on the
    SECOND DISTINCT MATRIX SHAPE, when automatic-dynamic kicks in on recompile -- which
    on any real model is immediate, since one trunk block has square attention
    projections, a tall MLP in and a wide MLP out. dynamic=False is therefore mandatory
    and not a preference, and Aurora(compile=...) passes it.

    WHAT COMPILING COSTS AND BUYS: the iteration is 24 matmuls per polar call and so is
    matmul-bound; inductor has only the scalar multiply-adds between them to fuse. so
    `Aurora(compile=True)` exists and is OFF by default -- the win is small, and the
    price is one compiled graph per distinct matrix shape (three, for this trunk) plus
    the recompile if a shape ever changes.

    the ONE construct that would have broken fullgraph outright is upstream's
    `if not update.isfinite().all()` -- a python branch on a tensor value, which is both
    a graph break and a per-step device-to-host sync. it is off by default here for
    exactly that reason.
    """
    for shape in [(256, 32), (32, 256), (64, 64)]:
        M = torch.randn(shape, generator=torch.Generator().manual_seed(1))
        compiled = torch.compile(aurora_direction, fullgraph=True, backend="eager",
                                 dynamic=False)
        assert torch.equal(compiled(M, pp_iterations=2), aurora_direction(M, pp_iterations=2))
    # and the documented failure, so the claim above is a measurement rather than a
    # recollection: three shapes through one compiled callable, no dynamic= override.
    torch._dynamo.reset()
    with pytest.raises(torch._dynamo.exc.Unsupported, match="non-Tensor float"):
        for shape in [(256, 32), (32, 256), (64, 64)]:
            torch.compile(aurora_direction, fullgraph=True,
                          backend="eager")(torch.randn(shape), pp_iterations=2)
    torch._dynamo.reset()


def test_the_optimizers_compile_flag_actually_compiles_and_agrees_with_eager():
    # backend="eager" because this suite runs on cpu boxes with no inductor toolchain;
    # the axis under test is dynamo tracing the update rule, not codegen.
    W_c = torch.randn(128, 32)
    W_e = W_c.clone()
    oc = Aurora([W_c], lr=0.05, compile={"backend": "eager"})
    oe = Aurora([W_e], lr=0.05)
    assert oc._direction is not aurora_direction, "compile=True did not wrap anything"
    for t in range(3):
        g = leverage_skewed_grad((128, 32), seed=50 + t)
        W_c.grad, W_e.grad = g.clone(), g.clone()
        oc.step()
        oe.step()
    assert torch.allclose(W_c, W_e, atol=1e-6), (W_c - W_e).abs().max().item()


def test_check_finite_is_off_by_default_because_it_syncs():
    opt = Aurora([torch.zeros(8, 4)], lr=0.01)
    assert opt.check_finite is False
    assert opt.track_update is False
    W = torch.zeros(8, 4)
    W.grad = torch.full((8, 4), float("nan"))
    loud = Aurora([W], lr=0.01, check_finite=True)
    with pytest.raises(RuntimeError, match="non-finite"):
        loud.step()


def test_row_balance_false_is_exactly_muon():
    """optimizer="muon" must be the plain polar update -- the same momentum, the same
    aspect scale, and no leverage correction -- so that the arm it provides is the thing
    the paper names and not an approximation of it."""
    for shape in [(1024, 128), (128, 1024), (256, 256)]:
        M = leverage_skewed_grad(shape, seed=21)
        muon = aurora_direction(M, row_balance=False)
        assert torch.equal(muon, polar(M) * math.sqrt(max(1, shape[0] / shape[1])))
        if shape[0] > shape[1]:
            assert not torch.equal(muon, aurora_direction(M)), \
                "row_balance made no difference on a tall matrix"
        else:
            # square and wide are identical either way: there is nothing to correct.
            assert torch.equal(muon, aurora_direction(M))


def test_muon_and_aurora_differ_only_in_the_tall_branch_end_to_end():
    """the same two optimizers, the same gradients, and the DRIFT compared -- not the
    weight, whose row norms after five steps are still dominated by the initialization
    and would hide the whole effect behind it (the first version of this test did
    exactly that and passed for the wrong reason)."""
    W0 = torch.randn(512, 64)
    W_m, W_a = W0.clone(), W0.clone()
    om = Aurora([W_m], lr=0.05, row_balance=False)
    oa = Aurora([W_a], lr=0.05)
    for t in range(20):
        g = leverage_skewed_grad((512, 64), seed=60 + t)
        W_m.grad, W_a.grad = g.clone(), g.clone()
        om.step()
        oa.step()
    assert (W_m - W_a).abs().max().item() > 1e-3
    dm, da = (W_m - W0).norm(dim=-1), (W_a - W0).norm(dim=-1)
    starved = slice(None, None, 7)
    assert (dm[starved].mean() / dm.mean()) < 0.2
    assert (da[starved].mean() / da.mean()) > 0.9
    assert (dm.max() / dm.min()) > 5 * (da.max() / da.min())

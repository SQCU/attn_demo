# per-group gradient / Adam-state instrumentation, validated on cpu with a tiny model
# and real fp32 Adam. the bnb 8-bit branch cannot run on this machine (bitsandbytes has
# no macos wheel) so its DECODER is tested against a synthetic quantized state instead,
# and the refusal-to-guess path is tested for real.

import json
import math

import pytest
import torch

from conftest import tiny_mtp_config, tiny_mtp_batch
import pgptlformer
from loader import DeferredScalarLog
from mtp_instrumentation import (GroupInstrumenter, build_param_groups,
                                 classify_param, dequantize_optimizer_moment, load_jsonl,
                                 GROUP_ORDER)


def _model_and_opts(impl="dense"):
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(tiny_mtp_config(impl))
    # tokenpicker_head and the head's attn_gate are zero-init, so at step 0 every
    # gradient behind them is exactly zero and a norm test would pass vacuously.
    with torch.no_grad():
        model.tokenpicker_head.weight.normal_(0, 0.05)
        model.mtp_head.own_layer.attn_gate.fill_(0.7)
        for layer in model.mtp_head.borrowed:
            layer.attn_gate.fill_(0.5)
    params = list(model.encoder.parameters()) + list(model.decoder.parameters()) \
        + list(model.mtp_head.parameters())
    opts = [torch.optim.Adam([model.what_the_embedder_doin.weight], lr=0.3, betas=(0.9, 0.95)),
            torch.optim.Adam([model.tokenpicker_head.weight], lr=0.002, betas=(0.9, 0.95)),
            torch.optim.Adam([p for p in params if p.ndim == 2], lr=0.02, betas=(0.9, 0.95)),
            torch.optim.Adam([p for p in params if p.ndim < 2], lr=0.02, betas=(0.9, 0.95))]
    return model, opts


def _step(model, opts, seed=0):
    enc, targets, dec_in, enc_mask, dec_mask = tiny_mtp_batch(B=2, seed=seed, real_len=200)
    torch.manual_seed(100 + seed)
    _, losses, _ = model(input_ids=enc, decoder_input_ids=dec_in, targets=targets,
                         encoder_padding_mask=enc_mask, decoder_padding_mask=dec_mask,
                         return_logits=False, return_zloss=True)
    losses.total().backward()
    return losses


# ---------------------------------------------------------------------------------
# the partition
# ---------------------------------------------------------------------------------

def test_groups_partition_the_model_exactly():
    model, _ = _model_and_opts()
    groups = build_param_groups(model)
    names = [n for n, _ in model.named_parameters()]
    grouped = [n for v in groups.values() for n, _ in v]
    assert sorted(grouped) == sorted(names), "groups do not cover the parameters exactly"
    assert len(grouped) == len(set(grouped)), "a parameter appears in two groups"
    numels = {g: sum(p.numel() for _, p in v) for g, v in groups.items()}
    total = sum(p.numel() for p in model.parameters())
    assert sum(numels.values()) == total
    print("\ngroups:", {g: f"{n} params / {numels[g]} elems" for g, (n) in
                        ((g, len(v)) for g, v in groups.items())})
    print("numels:", numels)


def test_borrowed_and_non_borrowed_decoder_blocks_are_separated():
    """the contrast the whole experiment turns on: MTP gradient reaches the trunk's
    attention ONLY through the borrowed blocks, so they cannot share a group with the
    others."""
    model, _ = _model_and_opts()
    groups = build_param_groups(model)
    borrowed = {int(n.split(".")[1]) for n, _ in groups["decoder_borrowed"]}
    other = {int(n.split(".")[1]) for n, _ in groups["decoder_other"]}
    assert borrowed == set(model.mtp_head.borrow_layers) == {1, 3}
    assert other == {0, 2}
    assert not (borrowed & other)


def test_unknown_parameter_name_raises_rather_than_vanishing():
    with pytest.raises(KeyError, match="unclassified"):
        classify_param("some_new_module.weight", borrow_layers={1})


def test_ddp_and_compile_prefixes_are_stripped():
    assert classify_param("module._orig_mod.decoder.3.queryproj.weight", {3}) == "decoder_borrowed"
    assert classify_param("_orig_mod.mtp_head.own_layer.attn_gate", {3}) == "mtp_head"


# ---------------------------------------------------------------------------------
# the numbers
# ---------------------------------------------------------------------------------

def test_grad_norms_match_a_naive_recomputation(tmp_path):
    model, opts = _model_and_opts()
    _step(model, opts)
    inst = GroupInstrumenter(model, opts, out_path=str(tmp_path / "g.jsonl"), every=1,
                             run_name="test")
    inst.record_gradients(0)
    rec = inst.emit(0)
    groups = build_param_groups(model)
    for g, entry in rec["groups"].items():
        naive = math.sqrt(sum(float(p.grad.double().pow(2).sum())
                              for _, p in groups[g] if p.grad is not None))
        assert math.isfinite(entry["grad_l2"])
        assert abs(entry["grad_l2"] - naive) <= 1e-5 * max(naive, 1e-6), \
            f"{g}: instrument {entry['grad_l2']} vs naive {naive}"
    # shares are a partition of the total, in the L2 sense
    total = math.sqrt(sum(e["grad_l2"] ** 2 for e in rec["groups"].values()))
    assert abs(total - rec["grad_total_l2"]) < 1e-5 * max(total, 1e-6)
    assert abs(sum(e["grad_share"] ** 2 for e in rec["groups"].values()) - 1.0) < 1e-6
    print("\nper-group grad L2:",
          {g: round(e["grad_l2"], 6) for g, e in rec["groups"].items()})
    print("per-group share :",
          {g: round(e["grad_share"], 4) for g, e in rec["groups"].items()})


def test_adam_state_stats_match_a_naive_recomputation(tmp_path):
    model, opts = _model_and_opts()
    for s in range(3):
        model.zero_grad(set_to_none=True)
        _step(model, opts, seed=s)
        for o in opts:
            o.step()
    inst = GroupInstrumenter(model, opts, out_path=str(tmp_path / "g.jsonl"), every=1)
    inst.record_optimizer_state(3)
    rec = inst.emit(3)
    groups = build_param_groups(model)
    param_opt = {id(p): o for o in opts for pg in o.param_groups for p in pg["params"]}
    for g, entry in rec["groups"].items():
        m_sq = v_sq = u_sq = snr = 0.0
        n = 0
        for _, p in groups[g]:
            st = param_opt[id(p)].state[p]
            m, v = st["exp_avg"].double(), st["exp_avg_sq"].double()
            u = m / (v.sqrt() + 1e-8)
            m_sq += float(m.pow(2).sum()); v_sq += float(v.pow(2).sum())
            u_sq += float(u.pow(2).sum()); snr += float(u.abs().sum()); n += p.numel()
        for key, naive in (("exp_avg_l2", math.sqrt(m_sq)), ("exp_avg_sq_l2", math.sqrt(v_sq)),
                           ("update_l2", math.sqrt(u_sq)), ("snr_mean", snr / n)):
            assert math.isfinite(entry[key])
            assert abs(entry[key] - naive) <= 1e-4 * max(naive, 1e-6), \
                f"{g}.{key}: {entry[key]} vs {naive}"
    print("\nper-group Adam SNR (|m|/(sqrt(v)+eps)):",
          {g: round(e["snr_mean"], 4) for g, e in rec["groups"].items()})


def test_jsonl_round_trips(tmp_path):
    model, opts = _model_and_opts()
    path = str(tmp_path / "g.jsonl")
    inst = GroupInstrumenter(model, opts, out_path=path, every=2, run_name="rt",
                            meta={"has_mtp": True})
    emitted = []
    for step in range(6):
        model.zero_grad(set_to_none=True)
        losses = _step(model, opts, seed=step)
        if inst.should_record(step):
            inst.record_gradients(step)
        for o in opts:
            o.step()
        if inst.should_record(step):
            inst.record_optimizer_state(step)
            emitted.append(inst.emit(step, extra=losses.scalars()))
    assert [r["step"] for r in emitted] == [0, 2, 4], "interval gating did not gate"
    header, steps = load_jsonl(path)
    assert header["run"] == "rt" and header["has_mtp"] is True
    assert header["group_order"] == [g for g in GROUP_ORDER]
    assert len(steps) == 3
    for got, want in zip(steps, emitted):
        assert json.loads(json.dumps(want)) == got
    for rec in steps:
        assert set(rec["losses"]) >= {"main_loss", "mtp_loss", "total_loss"}
        assert rec["losses"]["main_loss"] != rec["losses"]["total_loss"], \
            "main and total are the same number -- the contamination is back"
        for e in rec["groups"].values():
            for v in e.values():
                assert math.isfinite(v)


def test_disabled_instrumentation_costs_nothing():
    """the trainer holds None when grad_instrument_every == 0, so every call site is an
    identity test. constructing one with every=0 is a programming error, not a mode."""
    with pytest.raises(AssertionError):
        GroupInstrumenter(*_model_and_opts(), out_path="/dev/null", every=0)


# ---------------------------------------------------------------------------------
# bitsandbytes 8-bit state: decode it or refuse, never guess
# ---------------------------------------------------------------------------------

def test_fp32_moments_are_read_directly():
    st = {"exp_avg": torch.arange(4.0), "exp_avg_sq": torch.arange(4.0) ** 2}
    assert torch.equal(dequantize_optimizer_moment(st, 1), st["exp_avg"])
    assert torch.equal(dequantize_optimizer_moment(st, 2), st["exp_avg_sq"])


def test_quantized_state_without_a_codebook_refuses_instead_of_lying():
    """8-bit bytes read as values look like plausible numbers. the instrument must not
    produce them."""
    st = {"state1": torch.randint(0, 255, (16,), dtype=torch.uint8)}
    with pytest.raises(NotImplementedError, match="non-blockwise|instrument_fp32_adam"):
        dequantize_optimizer_moment(st, 1)
    with pytest.raises(NotImplementedError, match="refusing to interpret"):
        dequantize_optimizer_moment({"nothing": 1}, 1)
    # ...but a FLOAT state1 is not quantized at all: bnb leaves parameters below
    # min_8bit_size (4096 elements) in fp32 under the same key. refusing THAT killed a
    # real instrumented run on the first norm weight it met. uint8 is the discriminator.
    plain = torch.randn(16)
    assert dequantize_optimizer_moment({"state1": plain}, 1) is plain


def test_blockwise_dequant_is_routed_to_bitsandbytes(monkeypatch):
    """bitsandbytes will not install on macos, so what is tested here is that the
    blockwise branch calls bnb's own dequantize_blockwise with the optimizer's stored
    absmax and qmap -- not a reimplementation of its codebook. the real call is
    exercised on the H200."""
    import sys
    import types
    seen = {}

    def fake_dequantize_blockwise(A, absmax=None, code=None):
        seen.update(A=A, absmax=absmax, code=code)
        return code[A.long()] * absmax[0]

    mod = types.ModuleType("bitsandbytes.functional")
    mod.dequantize_blockwise = fake_dequantize_blockwise
    pkg = types.ModuleType("bitsandbytes")
    pkg.functional = mod
    monkeypatch.setitem(sys.modules, "bitsandbytes", pkg)
    monkeypatch.setitem(sys.modules, "bitsandbytes.functional", mod)

    # bnb stores the quantized moment as UINT8 (verified against bitsandbytes 0.49.2
    # Adam8bit on an H200: state1 dtype=torch.uint8, qmap1 [256], absmax1 [nblocks]).
    st = {"state1": torch.tensor([0, 128, 255], dtype=torch.uint8),
          "absmax1": torch.tensor([2.0]),
          "qmap1": torch.linspace(-1, 1, 256)}
    out = dequantize_optimizer_moment(st, 1)
    assert seen["A"] is st["state1"] and seen["absmax"] is st["absmax1"]
    assert seen["code"] is st["qmap1"]
    assert torch.allclose(out, torch.tensor([-2.0, 0.0, 2.0]), atol=1e-2)


# ---------------------------------------------------------------------------------
# the deferred (sync-free) scalar log
# ---------------------------------------------------------------------------------

def test_deferred_scalar_log_reports_one_step_late():
    log = DeferredScalarLog(["main_loss", "mtp_loss"], "cpu")
    assert log.push(1, {"main_loss": torch.tensor(1.5), "mtp_loss": torch.tensor(2.5)}) \
        == (None, None)
    step, vals = log.push(2, {"main_loss": torch.tensor(1.0), "mtp_loss": torch.tensor(2.0)})
    assert step == 1 and vals == {"main_loss": 1.5, "mtp_loss": 2.5}
    step, vals = log.drain()
    assert step == 2 and vals == {"main_loss": 1.0, "mtp_loss": 2.0}
    assert log.drain() == (None, None)

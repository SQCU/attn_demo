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


def _forward(model, seed=0):
    enc, targets, dec_in, enc_mask, dec_mask = tiny_mtp_batch(B=2, seed=seed, real_len=200)
    torch.manual_seed(100 + seed)
    _, losses, _ = model(input_ids=enc, decoder_input_ids=dec_in, targets=targets,
                         encoder_padding_mask=enc_mask, decoder_padding_mask=dec_mask,
                         return_logits=False, return_zloss=True)
    return losses


def _step(model, opts, seed=0):
    losses = _forward(model, seed)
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
    # the header records the groups this model ACTUALLY has, in GROUP_ORDER order.
    # build_param_groups drops empty ones, and GROUP_ORDER carries groups a given run may
    # not build at all (srvq_codec here, mtp_head on a baseline arm) -- so the assertion
    # is "a GROUP_ORDER-ordered subset, and exactly the model's own groups", not equality
    # with the whole table.
    assert header["group_order"] == [g for g in GROUP_ORDER if g in inst.groups]
    assert set(header["group_order"]) == set(inst.groups)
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


# ---------------------------------------------------------------------------------
# (a) parameter drift
# ---------------------------------------------------------------------------------

def test_parameter_drift_matches_a_naive_recomputation(tmp_path):
    model, opts = _model_and_opts()
    inst = GroupInstrumenter(model, opts, out_path=str(tmp_path / "g.jsonl"), every=1,
                             drift=True)
    theta0 = {n: p.detach().clone() for n, p in model.named_parameters()}
    header0, _ = load_jsonl(str(tmp_path / "g.jsonl"))
    for s in range(3):
        model.zero_grad(set_to_none=True)
        _step(model, opts, seed=s)
        for o in opts:
            o.step()
    inst.record_optimizer_state(3)
    rec = inst.emit(3)
    groups = build_param_groups(model)
    for g, entry in rec["groups"].items():
        naive = math.sqrt(sum(float((p.detach().double() - theta0[n].double()).pow(2).sum())
                              for n, p in groups[g]))
        n0 = math.sqrt(sum(float(theta0[n].double().pow(2).sum()) for n, _ in groups[g]))
        assert naive > 0, f"{g} did not move at all; the drift test would pass vacuously"
        assert abs(entry["drift_l2"] - naive) <= 1e-5 * max(naive, 1e-6), \
            f"{g}: instrument {entry['drift_l2']} vs naive {naive}"
        assert abs(entry["drift_rel"] - naive / n0) <= 1e-5 * max(naive / n0, 1e-6)
        # the header carries ||theta_0|| so drift_rel is reconstructible from the file
        assert abs(header0["theta0_l2"][g] - n0) <= 1e-5 * n0
    print("\ndrift after 3 steps  :",
          {g: round(e["drift_l2"], 6) for g, e in rec["groups"].items()})
    print("drift relative       :",
          {g: round(e["drift_rel"], 6) for g, e in rec["groups"].items()})


# ---------------------------------------------------------------------------------
# (b) gradient alignment: cos(grad_main, grad_mtp)
# ---------------------------------------------------------------------------------

def test_alignment_backward_matches_plain_total_backward(tmp_path):
    """if the instrumented step trains differently from the uninstrumented one, the whole
    with/without comparison is void. two backwards summed must equal one backward of the
    sum, and two grad-accumulation micro-steps must accumulate the same way."""
    ref_model, ref_opts = _model_and_opts()
    for micro in range(2):
        _step(ref_model, ref_opts, seed=micro)

    model, opts = _model_and_opts()
    inst = GroupInstrumenter(model, opts, out_path=str(tmp_path / "g.jsonl"), every=1,
                             alignment=True, grad_accum_steps=2)
    for micro in range(2):
        took_split = inst.backward_with_alignment(_forward(model, seed=micro))
        assert took_split, "the mtp term was not found; the split never happened"

    # ONE tolerance, on the whole gradient vector, which is the only thing the question
    # "does the instrumented arm train the same way" is about. a per-parameter assertion
    # used to sit here too and it was chasing fp32 reassociation: "backward of a sum" and
    # "sum of two backwards" summate in different orders, and a scalar fed by an enormous
    # sum-reduction (decoder.N.learnedlambda) lands ~1e-5 apart for that reason and no
    # other. that is not a finding and it is not worth a tolerance to defend.
    dsq = gsq = 0.0
    for (n, p), (_, q) in zip(model.named_parameters(), ref_model.named_parameters()):
        assert (p.grad is None) == (q.grad is None), f"{n}: grad presence differs"
        if p.grad is None:
            continue
        dsq += float((p.grad.double() - q.grad.double()).pow(2).sum())
        gsq += float(q.grad.double().pow(2).sum())
    rel_l2 = math.sqrt(dsq) / math.sqrt(gsq)
    assert rel_l2 < 1e-5, f"split backward differs by {rel_l2:.3e} in relative L2"
    print(f"\nsplit-vs-plain backward: relative L2 {rel_l2:.3e}")

    # the component norms are summed over micro-steps, so grad_accum_steps puts them on
    # the same scale as grad_l2, which the trainer records AFTER p.grad /= accum. with
    # both on one scale the triangle inequality is a real check; without it, it fails.
    for p in model.parameters():
        if p.grad is not None:
            p.grad /= 2
    inst.record_gradients(0)
    rec = inst.emit(0)
    for g, e in rec["groups"].items():
        a, b, c = e["grad_main_l2"], e["grad_mtp_l2"], e["grad_l2"]
        assert c <= a + b + 1e-6, f"{g}: ||g|| {c} > ||g_main|| {a} + ||g_mtp|| {b}"
        assert c >= abs(a - b) - 1e-6, f"{g}: ||g|| {c} < | {a} - {b} |"
    print("scale check (accum=2): ",
          {g: (round(e["grad_main_l2"], 5), round(e["grad_mtp_l2"], 5),
               round(e["grad_l2"], 5)) for g, e in rec["groups"].items()})


def test_alignment_matches_a_naive_recomputation(tmp_path):
    model, opts = _model_and_opts()
    inst = GroupInstrumenter(model, opts, out_path=str(tmp_path / "g.jsonl"), every=1,
                             alignment=True)
    losses = _forward(model, seed=0)
    # the naive side: the same two grads, computed by hand, before the instrument runs
    groups = build_param_groups(model)
    params = [p for g in inst.group_names for _, p in groups[g] if p.requires_grad]
    main_side = losses.main + sum(w * t for k, (t, w) in losses.aux.items()
                                  if k != "mtp" and t is not None and w)
    mtp_side = losses.aux["mtp"][1] * losses.aux["mtp"][0]
    gm = torch.autograd.grad(main_side, params, retain_graph=True, allow_unused=True)
    gt = torch.autograd.grad(mtp_side, params, retain_graph=True, allow_unused=True)
    naive = {}
    off = 0
    for g in inst.group_names:
        n = sum(1 for _, p in groups[g] if p.requires_grad)
        dot = msq = tsq = 0.0
        for a, b in zip(gm[off:off + n], gt[off:off + n]):
            if a is not None:
                msq += float(a.double().pow(2).sum())
            if b is not None:
                tsq += float(b.double().pow(2).sum())
            if a is not None and b is not None:
                dot += float((a.double() * b.double()).sum())
        naive[g] = (dot, math.sqrt(msq), math.sqrt(tsq))
        off += n

    inst.backward_with_alignment(losses)
    inst.record_gradients(0)
    rec = inst.emit(0)
    for g, (dot, mn, tn) in naive.items():
        e = rec["groups"][g]
        assert abs(e["grad_main_l2"] - mn) <= 1e-4 * max(mn, 1e-6), f"{g} main norm"
        assert abs(e["grad_mtp_l2"] - tn) <= 1e-4 * max(tn, 1e-6), f"{g} mtp norm"
        cos = dot / (mn * tn + 1e-8)
        assert abs(e["grad_cos_main_mtp"] - cos) <= 1e-4 * max(abs(cos), 1e-3), \
            f"{g}: cos {e['grad_cos_main_mtp']} vs naive {cos}"
        assert abs(e["grad_ratio_mtp_main"] - tn / (mn + 1e-8)) <= 1e-4 * max(tn / (mn + 1e-8), 1e-6)
        assert math.isfinite(e["grad_cos_main_mtp"])
    assert naive["decoder_borrowed"][2] > 0.0, \
        "the borrowed blocks got no MTP gradient; the experiment has no signal"
    # NOTE, and this contradicts the readme's "the only trunk blocks the head's gradient
    # reaches": decoder_other is NOT zero. borrow_layers is {1, 3} and block 0 is BELOW
    # block 1, so the head's gradient reaches blocks 0 and 2 through the residual stream
    # that feeds the borrowed blocks' K/V. "reaches directly" is right, "only trunk blocks
    # it reaches" is not -- which is exactly the kind of thing the ratio column is for.
    print("\n||grad_mtp|| per group:", {g: round(v[2], 6) for g, v in naive.items()})
    print("\ncos(grad_main, grad_mtp):",
          {g: round(e["grad_cos_main_mtp"], 5) for g, e in rec["groups"].items()})
    print("||grad_mtp||/||grad_main||:",
          {g: round(e["grad_ratio_mtp_main"], 5) for g, e in rec["groups"].items()})


def test_alignment_reports_zero_not_nan_when_a_group_has_no_mtp_gradient(tmp_path):
    """a group the auxiliary gradient never reaches has ||grad_mtp|| == 0, and 0/0 would
    be nan -- which would poison every plot and every is-finite assertion downstream. the
    eps guard turns it into an honest 0.0 sitting next to a 0.0 norm."""
    model, opts = _model_and_opts()
    inst = GroupInstrumenter(model, opts, out_path=str(tmp_path / "g.jsonl"), every=1,
                             alignment=True)
    _step(model, opts, seed=0)
    # a group the auxiliary gradient never reached: its stored mtp component is all zero
    # while the main gradient is not, plus one group where both are zero.
    inst._align = {id(p): torch.zeros_like(p) for _, p in model.named_parameters()}
    for _, p in build_param_groups(model)["embedding"]:
        p.grad = torch.zeros_like(p)
    inst.record_gradients(0)
    rec = inst.emit(0)
    for g, e in rec["groups"].items():
        assert e["grad_cos_main_mtp"] == 0.0 and e["grad_ratio_mtp_main"] == 0.0
        assert math.isfinite(e["grad_cos_main_mtp"])


def test_alignment_on_a_bundle_with_no_mtp_term_falls_back(tmp_path):
    """the BASELINE arm has no mtp head. it must take a plain backward and emit no
    alignment columns, rather than crashing or inventing a cosine."""
    model, opts = _model_and_opts()
    inst = GroupInstrumenter(model, opts, out_path=str(tmp_path / "g.jsonl"), every=1,
                             alignment=True)
    losses = _forward(model, seed=0)
    bare = pgptlformer.LossBundle(main=losses.main,
                                  aux={k: v for k, v in losses.aux.items() if k != "mtp"})
    assert inst.backward_with_alignment(bare) is False
    assert model.tokenpicker_head.weight.grad is not None
    inst.record_gradients(0)
    rec = inst.emit(0)
    for e in rec["groups"].values():
        assert not any(k.startswith("grad_cos") or k.startswith("grad_ratio") for k in e)


# ---------------------------------------------------------------------------------
# (c) m / v distribution quantiles
# ---------------------------------------------------------------------------------

def _train_a_few(model, opts, n=3):
    for s in range(n):
        model.zero_grad(set_to_none=True)
        _step(model, opts, seed=s)
        for o in opts:
            o.step()


@pytest.mark.parametrize("max_elems,expect_stride", [(1 << 23, False), (2048, True)])
def test_moment_quantiles_match_a_naive_recomputation(tmp_path, max_elems, expect_stride):
    """both paths: the exact one, and the fixed-stride subsample that keeps a group above
    torch.quantile's 2**24-element limit computable."""
    model, opts = _model_and_opts()
    _train_a_few(model, opts)
    path = str(tmp_path / f"g{max_elems}.jsonl")
    inst = GroupInstrumenter(model, opts, out_path=path, every=1, quantiles=True,
                             quantile_max_elems=max_elems)
    header, _ = load_jsonl(path)
    strides = header["quantile_stride"]
    assert (max(strides.values()) > 1) == expect_stride, \
        f"strides {strides} did not exercise the intended path"
    inst.record_optimizer_state(3)
    rec = inst.emit(3)
    groups = build_param_groups(model)
    param_opt = {id(p): o for o in opts for pg in o.param_groups for p in pg["params"]}
    for g, entry in rec["groups"].items():
        stride = strides[g]
        ms, vs = [], []
        for _, p in groups[g]:
            st = param_opt[id(p)].state[p]
            ms.append(st["exp_avg"].reshape(-1)[::stride].abs())
            vs.append(st["exp_avg_sq"].reshape(-1)[::stride])
        qs = torch.tensor([0.5, 0.9, 0.99])
        qm = torch.quantile(torch.cat(ms), qs)
        qv = torch.quantile(torch.cat(vs), qs)
        for j, tag in enumerate(("p50", "p90", "p99")):
            for key, naive in ((f"exp_avg_abs_{tag}", float(qm[j])),
                               (f"exp_avg_sq_{tag}", float(qv[j]))):
                assert abs(entry[key] - naive) <= 1e-5 * max(abs(naive), 1e-9), \
                    f"{g}.{key}: {entry[key]} vs {naive}"
        assert entry["exp_avg_abs_p50"] <= entry["exp_avg_abs_p90"] <= entry["exp_avg_abs_p99"]
    print(f"\nstrides={strides}")
    print("|exp_avg| p50/p90/p99:",
          {g: (round(e["exp_avg_abs_p50"], 6), round(e["exp_avg_abs_p90"], 6),
               round(e["exp_avg_abs_p99"], 6)) for g, e in rec["groups"].items()})


# ---------------------------------------------------------------------------------
# (d) effective step size, with the lr read per param_group
# ---------------------------------------------------------------------------------

def test_effective_step_uses_the_per_param_group_lr(tmp_path):
    model, opts = _model_and_opts()
    _train_a_few(model, opts)
    # this trainer runs four optimizers at four different lrs and a scheduler rewrites
    # pg["lr"] in place every step. move one of them AFTER construction: a cached lr, or
    # a single global lr, gets this wrong by 4x on the groups that straddle two.
    opts[3].param_groups[0]["lr"] = 0.005
    inst = GroupInstrumenter(model, opts, out_path=str(tmp_path / "g.jsonl"), every=1,
                             effective_step=True)
    inst.record_optimizer_state(3)
    rec = inst.emit(3)
    groups = build_param_groups(model)
    param_lr = {id(p): pg["lr"] for o in opts for pg in o.param_groups for p in pg["params"]}
    param_opt = {id(p): o for o in opts for pg in o.param_groups for p in pg["params"]}
    for g, entry in rec["groups"].items():
        lru_sq = t_sq = 0.0
        lrw = n = 0.0
        for _, p in groups[g]:
            st = param_opt[id(p)].state[p]
            u = st["exp_avg"].double() / (st["exp_avg_sq"].double().sqrt() + 1e-8)
            lr = param_lr[id(p)]
            lru_sq += lr * lr * float(u.pow(2).sum())
            t_sq += float(p.detach().double().pow(2).sum())
            lrw += lr * p.numel(); n += p.numel()
        naive = math.sqrt(lru_sq) / (math.sqrt(t_sq) + 1e-8)
        assert abs(entry["eff_step"] - naive) <= 1e-4 * max(naive, 1e-9), \
            f"{g}: eff_step {entry['eff_step']} vs naive {naive}"
        assert abs(entry["param_l2"] - math.sqrt(t_sq)) <= 1e-4 * math.sqrt(t_sq)
        assert abs(entry["lr_mean"] - lrw / n) <= 1e-6 * max(lrw / n, 1e-9)
    lrs = {g: rec["groups"][g]["lr_mean"] for g in rec["groups"]}
    assert len({round(v, 6) for v in lrs.values()}) > 1, \
        "every group reported the same lr; the per-param-group read is not being made"
    mixed = rec["groups"]["decoder_borrowed"]["lr_mean"]
    assert 0.005 < mixed < 0.02, \
        f"decoder_borrowed straddles two optimizers (0.02 and 0.005); got {mixed}"
    print("\nper-group lr_mean:", {g: round(v, 6) for g, v in lrs.items()})
    print("per-group eff_step:",
          {g: round(e["eff_step"], 8) for g, e in rec["groups"].items()})


def test_optional_metrics_are_absent_and_cost_nothing_when_off(tmp_path):
    """off means no key in the jsonl, no snapshot allocated, no accumulator, and no
    second backward -- not 'cheap'."""
    model, opts = _model_and_opts()
    _train_a_few(model, opts)
    path = str(tmp_path / "g.jsonl")
    inst = GroupInstrumenter(model, opts, out_path=path, every=1)
    assert inst._theta0 is None and inst._align is None and inst._q_stride == {}
    with pytest.raises(AssertionError, match="alignment is switched off"):
        inst.backward_with_alignment(_forward(model, seed=0))
    inst.record_gradients(0)
    inst.record_optimizer_state(0)
    assert not [k for k in inst._pending if k.split("::")[0] in ("drift", "align", "quant", "eff")]
    rec = inst.emit(0)
    from mtp_instrumentation import (DRIFT_METRICS, ALIGN_METRICS, QUANTILE_METRICS,
                                     EFFSTEP_METRICS)
    optional = set(DRIFT_METRICS + ALIGN_METRICS + QUANTILE_METRICS + EFFSTEP_METRICS)
    for g, e in rec["groups"].items():
        assert set(e) & optional == set(), f"{g} emitted {set(e) & optional} while disabled"
        assert set(e) == {"grad_l2", "grad_share", *("exp_avg_l2", "exp_avg_sq_l2",
                                                     "update_l2", "snr_mean")}
    header, _ = load_jsonl(path)
    assert all(v == [] for v in header["optional_metrics"].values())
    assert "theta0_l2" not in header and "quantile_stride" not in header


def test_every_optional_family_can_be_switched_on_alone(tmp_path):
    """drift without alignment, quantiles without either: the families are independent."""
    from mtp_instrumentation import (DRIFT_METRICS, QUANTILE_METRICS, EFFSTEP_METRICS)
    for flag, expected in (("drift", DRIFT_METRICS), ("quantiles", QUANTILE_METRICS),
                           ("effective_step", EFFSTEP_METRICS)):
        model, opts = _model_and_opts()
        inst = GroupInstrumenter(model, opts, out_path=str(tmp_path / f"{flag}.jsonl"),
                                 every=1, **{flag: True})
        _train_a_few(model, opts)
        inst.record_optimizer_state(3)
        rec = inst.emit(3)
        others = set(DRIFT_METRICS + QUANTILE_METRICS + EFFSTEP_METRICS) - set(expected)
        for g, e in rec["groups"].items():
            assert set(expected) <= set(e), f"{flag}: {g} missing {set(expected) - set(e)}"
            assert not (set(e) & others), f"{flag}: {g} leaked {set(e) & others}"


def test_disabled_instrumentation_costs_nothing():
    """the trainer holds None when grad_instrument_every == 0, so every call site is an
    identity test. constructing one with every=0 is a programming error, not a mode."""
    with pytest.raises(AssertionError):
        GroupInstrumenter(*_model_and_opts(), out_path="/dev/null", every=0)


def test_a_baseline_with_no_head_must_be_told_the_borrow_layers(tmp_path):
    """the base arm has no mtp_head to read borrow_layers off, so by default EVERY
    decoder block lands in decoder_other and the two arms do not share a partition --
    the one contrast the instrument exists to draw cannot be drawn. passing them
    explicitly (loader.py: instrument_borrow_layers) is the fix, and the header records
    what was used so the analysis can refuse a mismatched pair."""
    cfg = {k: v for k, v in tiny_mtp_config("dense").items() if k != "mtp"}
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(cfg)
    assert getattr(model, "mtp_head", None) is None
    opts = [torch.optim.Adam(list(model.parameters()), lr=0.01)]

    naive = GroupInstrumenter(model, opts, out_path=str(tmp_path / "a.jsonl"), every=1)
    assert "decoder_borrowed" not in naive.groups, \
        "the base arm silently partitioned every block into decoder_other"

    told = GroupInstrumenter(model, opts, out_path=str(tmp_path / "b.jsonl"), every=1,
                             borrow_layers=[1, 3])
    assert {int(n.split(".")[1]) for n, _ in told.groups["decoder_borrowed"]} == {1, 3}
    assert {int(n.split(".")[1]) for n, _ in told.groups["decoder_other"]} == {0, 2}
    assert "mtp_head" not in told.groups, "a model with no head grew a head group"
    header, _ = load_jsonl(str(tmp_path / "b.jsonl"))
    assert header["borrow_layers"] == [1, 3]
    # and the treatment arm reads them off the head, unchanged
    mtp_model, mtp_opts = _model_and_opts()
    inst = GroupInstrumenter(mtp_model, mtp_opts, out_path=str(tmp_path / "c.jsonl"),
                             every=1)
    assert inst.borrow_layers == [1, 3]


# ---------------------------------------------------------------------------------
# the figures
# ---------------------------------------------------------------------------------

def _synthetic_jsonl(path, run, steps=8, with_mtp=True):
    """a jsonl in the emitted shape, written by hand. the point of generating it here
    rather than committing a fixture blob is that the plotter must survive a BASELINE
    that legitimately lacks the mtp-only series -- no mtp_head group, no alignment
    columns -- and a fixture would freeze one shape of that."""
    groups = ["embedding", "unembed", "encoder", "decoder_borrowed", "decoder_other"]
    if with_mtp:
        groups.append("mtp_head")
    header = {"record": "header", "run": run, "group_order": groups,
              "borrow_layers": [1, 3], "has_mtp": with_mtp, "fp32_adam": True,
              "theta0_l2": {g: 1.0 + i for i, g in enumerate(groups)}}
    with open(path, "w") as fh:
        fh.write(json.dumps(header) + "\n")
        for s in range(steps):
            rec = {"record": "step", "step": s * 4, "run": run, "groups": {},
                   "losses": {"main_loss": 2.0 - 0.01 * s}}
            for i, g in enumerate(groups):
                base = (i + 1) * math.exp(-0.05 * s)
                e = {"grad_l2": base, "grad_share": base / 21.0,
                     "exp_avg_l2": base * 0.5, "exp_avg_sq_l2": base * 0.01,
                     "update_l2": base * 2, "snr_mean": 0.3 + 0.01 * i,
                     "drift_l2": 0.1 * s * (i + 1), "drift_rel": 0.01 * s,
                     "exp_avg_abs_p50": base * 1e-3, "exp_avg_abs_p90": base * 5e-3,
                     "exp_avg_abs_p99": base * 2e-2,
                     "exp_avg_sq_p50": base * 1e-6, "exp_avg_sq_p90": base * 5e-6,
                     "exp_avg_sq_p99": base * 2e-5,
                     "eff_step": 1e-3 * base, "param_l2": 10.0 + i, "lr_mean": 0.02}
                if with_mtp:
                    # the head has no main gradient at all: the guarded columns the
                    # plotter has to drop rather than draw as 0 and 5e6.
                    head = (g == "mtp_head")
                    e["grad_main_l2"] = 0.0 if head else base
                    e["grad_mtp_l2"] = base * 0.2
                    e["grad_cos_main_mtp"] = 0.0 if head else math.sin(s + i) * 0.4
                    e["grad_ratio_mtp_main"] = 1e8 if head else 0.2
                rec["groups"][g] = e
            fh.write(json.dumps(rec) + "\n")
    return str(path)


def _require_mpl():
    """per-test, never module-level: a module-level importorskip would take the other
    twenty-odd tests in this file down with it."""
    return pytest.importorskip(
        "matplotlib",
        reason="the --figures path needs matplotlib: `uv pip install matplotlib`. it is "
               "deliberately NOT in pyproject.toml -- adding ANY dependency there "
               "currently makes `uv lock` fail on a pre-existing win32/py3.12 triton pin "
               "that has nothing to do with plotting, and a broken lock is worse than an "
               "explicit install line. fix the pin and this becomes a real dependency.")


def test_figures_render_end_to_end_and_are_deterministic(tmp_path):
    _require_mpl()
    from analyze_grad_groups import write_figures, FIGURES
    base = _synthetic_jsonl(tmp_path / "base.jsonl", "base", with_mtp=False)
    mtp = _synthetic_jsonl(tmp_path / "mtp.jsonl", "mtp", with_mtp=True)
    out = tmp_path / "figs"
    written = write_figures(base, mtp, str(out), labels=("no MTP", "with MTP"))
    assert len(written) == len(FIGURES), \
        f"expected one png per figure, got {[str(p) for p in written]}"
    first = {}
    for p in written:
        blob = open(p, "rb").read()
        assert blob[:8] == b"\x89PNG\r\n\x1a\n", f"{p} is not a png"
        assert len(blob) > 20_000, f"{p} is {len(blob)} bytes -- an empty or blank figure"
        first[p] = blob
    # deterministic: no timestamp in the image or its metadata, so regenerating the
    # committed figures does not produce a diff.
    for p in write_figures(base, mtp, str(out), labels=("no MTP", "with MTP")):
        assert open(p, "rb").read() == first[p], f"{p} is not byte-reproducible"
    print("\nfigures:", {p.rsplit("/", 1)[-1]: f"{len(b)//1024} KiB"
                         for p, b in first.items()})


def test_figures_survive_a_baseline_with_no_mtp_series(tmp_path):
    """the base arm has no mtp_head group and no alignment columns. that must not crash,
    and must not draw an empty axes either."""
    _require_mpl()
    from analyze_grad_groups import write_figures, _series
    base = _synthetic_jsonl(tmp_path / "base.jsonl", "base", with_mtp=False)
    mtp = _synthetic_jsonl(tmp_path / "mtp.jsonl", "mtp", with_mtp=True)
    _, sb = load_jsonl(base)
    _, st = load_jsonl(mtp)
    assert _series(sb, "mtp_head", "grad_l2") == ([], [], 0), "fixture is not a baseline"
    assert _series(sb, "decoder_borrowed", "grad_cos_main_mtp") == ([], [], 0)
    # the guarded columns: every mtp_head point is dropped, not drawn
    xs, ys, dropped = _series(st, "mtp_head", "grad_ratio_mtp_main")
    assert xs == [] and dropped == 8, f"kept {len(xs)} undefined ratio points"
    written = write_figures(base, mtp, str(tmp_path / "figs"))
    assert any("05_alignment" in p for p in written), \
        "the mtp-only figure was dropped when only one run had the column"


def test_figures_skip_a_metric_neither_run_recorded(tmp_path):
    """a run pair with none of the optional families writes the two core figures and no
    empty files for the rest."""
    _require_mpl()
    from analyze_grad_groups import write_figures
    for name in ("a", "b"):
        p = tmp_path / f"{name}.jsonl"
        with open(p, "w") as fh:
            fh.write(json.dumps({"record": "header", "run": name,
                                 "group_order": ["encoder", "decoder_borrowed",
                                                 "decoder_other"]}) + "\n")
            for s in range(4):
                fh.write(json.dumps({
                    "record": "step", "step": s, "run": name, "losses": {},
                    "groups": {g: {"grad_l2": 1.0 + s, "grad_share": 0.3}
                               for g in ("encoder", "decoder_borrowed",
                                         "decoder_other")}}) + "\n")
    written = write_figures(str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"),
                            str(tmp_path / "figs"))
    names = sorted(p.rsplit("/", 1)[-1] for p in written)
    assert names == ["01_grad_l2.png", "02_grad_share.png"], names
    assert not any("03_drift" in n for n in names), "drew a figure with no data in it"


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


# ---------------------------------------------------------------------------------
# the fused optimizer: Adam in source, with the telemetry folded into its own kernel
# ---------------------------------------------------------------------------------

def _fused_opts(model, compile=False):
    """the same four-optimizer ensemble as _model_and_opts, but FusedInstrumentedAdam.
    an instrumented run uses THIS optimizer; see the readme's note on which optimizer an
    instrumented run is actually running."""
    from mtp_instrumentation import FusedInstrumentedAdam as F
    params = list(model.encoder.parameters()) + list(model.decoder.parameters()) \
        + list(model.mtp_head.parameters())
    return [F([model.what_the_embedder_doin.weight], lr=0.3, betas=(0.9, 0.95), compile=compile),
            F([model.tokenpicker_head.weight], lr=0.002, betas=(0.9, 0.95), compile=compile),
            F([p for p in params if p.ndim == 2], lr=0.02, betas=(0.9, 0.95), compile=compile),
            F([p for p in params if p.ndim < 2], lr=0.02, betas=(0.9, 0.95), compile=compile)]


def test_fused_adam_matches_torch_adam_trajectory():
    """correctness is not negotiable for speed: the optimizer the instrumented run uses
    must put the parameters where torch.optim.Adam would have, step after step. if it did
    not, every instrumented number would describe a run nobody asked for."""
    ref_model, ref_opts = _model_and_opts()
    model, _ = _model_and_opts()
    model.load_state_dict(ref_model.state_dict())
    opts = _fused_opts(model)
    worst = 0.0
    for s in range(5):
        for m, os_ in ((ref_model, ref_opts), (model, opts)):
            m.zero_grad(set_to_none=True)
            _step(m, os_, seed=s)
            for o in os_:
                o.step()
        num = den = 0.0
        for (n, p), (_, q) in zip(model.named_parameters(), ref_model.named_parameters()):
            num += float((p.double() - q.double()).pow(2).sum())
            den += float(q.double().pow(2).sum())
        worst = max(worst, (num / max(den, 1e-30)) ** 0.5)
    assert worst < 1e-6, f"fused Adam drifted from torch.optim.Adam by {worst:.3e} relative"
    print(f"\nfused vs torch.optim.Adam over 5 steps: worst relative L2 {worst:.3e}")


def _run_fused(model, opts, path, steps=3, **kw):
    from mtp_instrumentation import GroupInstrumenter
    inst = GroupInstrumenter(model, opts, out_path=path, every=1, **kw)
    rec = None
    for s in range(steps):
        model.zero_grad(set_to_none=True)
        _step(model, opts, seed=s)
        inst.record_gradients(s)
        for o in opts:
            o.step()
        inst.record_optimizer_state(s)
        rec = inst.emit(s)
    inst.close()
    return inst, rec


def test_fused_path_reproduces_the_eager_instrument(tmp_path):
    """the fusion is a rearrangement of the arithmetic, not a different measurement. the
    same run instrumented eagerly (torch.optim.Adam + a second pass) and fused (the
    reductions taken inside the optimizer kernel) must report the same per-group numbers."""
    ref_model, ref_opts = _model_and_opts()
    model, _ = _model_and_opts()
    model.load_state_dict(ref_model.state_dict())
    opts = _fused_opts(model)
    fam = dict(drift=True, quantiles=True, effective_step=True)
    _, eager = _run_fused(ref_model, ref_opts, str(tmp_path / "eager.jsonl"), **fam)
    inst, fused = _run_fused(model, opts, str(tmp_path / "fused.jsonl"), **fam)
    assert inst._sink is not None, "the fused path did not engage"
    for g in eager["groups"]:
        a, b = eager["groups"][g], fused["groups"][g]
        for key in ("grad_l2", "exp_avg_l2", "exp_avg_sq_l2", "update_l2", "snr_mean",
                    "drift_l2", "param_l2", "eff_step", "lr_mean"):
            assert abs(a[key] - b[key]) <= 2e-4 * max(abs(a[key]), 1e-9), \
                f"{g}.{key}: eager {a[key]} vs fused {b[key]}"
    print("\nfused vs eager, decoder_borrowed:",
          {k: (round(eager['groups']['decoder_borrowed'][k], 6),
               round(fused['groups']['decoder_borrowed'][k], 6))
           for k in ("grad_l2", "update_l2", "drift_l2", "eff_step")})


def test_per_tensor_rows_sum_to_the_group_totals_and_the_npz_is_self_describing(tmp_path):
    """the sidecar is the primary record and the JSONL group scalars are a rollup of it.
    if the two disagreed there would be two measurements of one thing, which is the failure
    mode this whole module exists to avoid."""
    import numpy as np
    from mtp_instrumentation import load_run, ACC_COLUMNS, N_ACC, HIST_BINS, SKETCH_DIM
    model, _ = _model_and_opts()
    opts = _fused_opts(model)
    path = str(tmp_path / "g.jsonl")
    _, rec = _run_fused(model, opts, path, drift=True, quantiles=True,
                        effective_step=True, sketch=True)
    header, steps, arr = load_run(path)
    T = len(header["arrays"]["tensor_names"])
    assert arr["tensor_acc"].shape == (len(steps), T, N_ACC)
    assert arr["hist"].shape == (len(steps), len(header["group_order"]), 4, HIST_BINS)
    assert arr["sketch"].shape == (len(steps), len(header["group_order"]), 3, SKETCH_DIM)
    assert list(arr["acc_columns"]) == list(ACC_COLUMNS)
    # the layout is documented in the header, not left to be guessed
    for k in ("tensor_names", "tensor_group", "tensor_numel", "tensor_shape",
              "tensor_acc_columns", "hist_stats", "hist_log2_lo", "sketch_stats",
              "sketch_dim"):
        assert k in header["arrays"], f"header does not document {k}"
    # and the rollup is the sum of the rows
    A = arr["tensor_acc"][-1]
    grp = np.asarray(arr["tensor_group"])
    for gi, g in enumerate(header["group_order"]):
        s = A[grp == gi].sum(0)
        assert abs(float(np.sqrt(s[0])) - rec["groups"][g]["grad_l2"]) \
            <= 1e-4 * max(rec["groups"][g]["grad_l2"], 1e-9)
        assert abs(float(np.sqrt(s[3])) - rec["groups"][g]["update_l2"]) \
            <= 1e-4 * max(rec["groups"][g]["update_l2"], 1e-9)
    # a depth x step field is what this buys: encoder is many tensors, not one number
    assert int((grp == header["group_order"].index("encoder")).sum()) > 5
    print(f"\nper-tensor accumulator {arr['tensor_acc'].shape}, "
          f"hist {arr['hist'].shape}, sketch {arr['sketch'].shape}")


def test_histogram_quantiles_track_torch_quantile_within_the_bin_resolution(tmp_path):
    """the histogram REPLACES a sort. it is allowed to be coarser than torch.quantile --
    it is not allowed to be wrong -- and the coarseness is exactly the bin width, which is
    stated rather than discovered."""
    from mtp_instrumentation import load_run, HIST_LO, HIST_HI, HIST_BINS, _hist_quantiles
    model, _ = _model_and_opts()
    opts = _fused_opts(model)
    path = str(tmp_path / "g.jsonl")
    _, rec = _run_fused(model, opts, path, quantiles=True, steps=4)
    header, _, arr = load_run(path)
    groups = build_param_groups(model)
    param_opt = {id(p): o for o in opts for pg in o.param_groups for p in pg["params"]}
    for gi, g in enumerate(header["group_order"]):
        ms = torch.cat([param_opt[id(p)].state[p]["exp_avg"].reshape(-1).abs()
                        for _, p in groups[g]])
        exact = torch.quantile(ms, torch.tensor([0.5, 0.9, 0.99]))
        got = _hist_quantiles(list(arr["hist"][-1, gi, 0]), HIST_LO[0], HIST_HI[0])
        for j, tag in enumerate(("p50", "p90", "p99")):
            e, a = float(exact[j]), got[j]
            assert abs(a - rec["groups"][g][f"exp_avg_abs_{tag}"]) <= 1e-5 * a, \
                "the JSONL quantile is not the one recovered from the emitted histogram"
            # one bin is 2**0.75 = 1.68x; log-interpolation inside the bin does better,
            # and 2x is the honest bound to assert against
            assert e / 2.0 <= a <= e * 2.0, f"{g}.{tag}: hist {a} vs exact {e}"
    print(f"\nhistogram bins {HIST_BINS} over log2 [{HIST_LO[0]}, {HIST_HI[0]}) "
          f"= {(HIST_HI[0] - HIST_LO[0]) / HIST_BINS:.2f} log2/bin "
          f"= {2 ** ((HIST_HI[0] - HIST_LO[0]) / HIST_BINS):.3f}x resolution")


def test_sketch_basis_is_name_seeded_and_preserves_cosine(tmp_path):
    """the sketch's whole value is that two runs land in the SAME low-dimensional space.
    that requires the basis to come from the parameter name and nothing else -- not a run
    seed, not an enumeration order, not the device."""
    import numpy as np
    from mtp_instrumentation import MetricSink, _sketch, SKETCH_DIM
    a = torch.nn.Parameter(torch.randn(64, 32))
    b = torch.nn.Parameter(torch.randn(64, 32))
    s1 = MetricSink([("enc.0.w", a, 0)], 1, torch.device("cpu"), sketch=True)
    s2 = MetricSink([("enc.0.w", b, 0)], 1, torch.device("cpu"), sketch=True)
    assert torch.equal(s1.signs[id(a)], s2.signs[id(b)]), \
        "two runs got different sketch bases for the same parameter name"
    s3 = MetricSink([("enc.1.w", b, 0)], 1, torch.device("cpu"), sketch=True)
    assert not torch.equal(s1.signs[id(a)], s3.signs[id(b)]), \
        "two different parameters got the same basis"
    # Johnson-Lindenstrauss: sketch-space cosine approximates the true cosine
    sg = s1.signs[id(a)]
    errs = []
    for t in range(24):
        torch.manual_seed(t)
        x, y = torch.randn(2048), torch.randn(2048)
        y = y + 0.6 * x
        sig = MetricSink([("p", torch.nn.Parameter(torch.zeros(2048)), 0)], 1,
                         torch.device("cpu"), sketch=True).signs
        sgn = list(sig.values())[0]
        cx = _sketch(x, sgn, SKETCH_DIM)
        cy = _sketch(y, sgn, SKETCH_DIM)
        true = float(torch.nn.functional.cosine_similarity(x, y, dim=0))
        got = float(torch.nn.functional.cosine_similarity(cx, cy, dim=0))
        errs.append(abs(true - got))
    print(f"\nsketch cosine error over 24 draws (k={SKETCH_DIM}, n=2048): "
          f"mean {np.mean(errs):.3f} max {np.max(errs):.3f}")
    assert np.mean(errs) < 0.15, f"sketch cosine is not tracking: mean error {np.mean(errs)}"
    assert len(sg) == a.numel()


def test_stable_rank_matches_a_real_svd(tmp_path):
    """one power iteration per step against a persisted iterate. it is an ESTIMATE and is
    labelled one; this bounds how far off it is on a matrix whose spectrum is known."""
    from mtp_instrumentation import _power_sigma
    torch.manual_seed(0)
    A = torch.randn(128, 64) @ torch.diag(torch.linspace(4.0, 0.1, 64))
    v = torch.randn(64)
    v = v / v.norm()
    for _ in range(40):
        sigma, v = _power_sigma(A, v)
    true = float(torch.linalg.matrix_norm(A, 2))
    sr_est = float(A.pow(2).sum()) / float(sigma) ** 2
    sr_true = float(A.pow(2).sum()) / true ** 2
    assert abs(float(sigma) - true) < 0.02 * true, f"sigma {sigma} vs {true}"
    print(f"\nstable rank: power-iteration {sr_est:.3f} vs svd {sr_true:.3f} "
          f"(sigma {float(sigma):.4f} vs {true:.4f})")
    assert abs(sr_est - sr_true) < 0.05 * sr_true


def test_alignment_has_its_own_interval(tmp_path):
    """the one family fusion cannot help is the second backward. it gets its own knob so
    the cheap metrics can run every step while the cosine runs every k-th."""
    model, _ = _model_and_opts()
    opts = _fused_opts(model)
    inst = GroupInstrumenter(model, opts, out_path=str(tmp_path / "g.jsonl"), every=2,
                             alignment=True, align_every=3)
    on = [s for s in range(0, 25) if inst.should_align(s)]
    assert on == [0, 6, 12, 18, 24], on
    assert all(inst.should_record(s) for s in on)
    # and every recorded step is not an aligned step
    rec = [s for s in range(0, 25) if inst.should_record(s)]
    assert len(rec) > len(on)


def test_families_that_need_the_fused_optimizer_say_so(tmp_path):
    model, opts = _model_and_opts()      # plain torch.optim.Adam
    with pytest.raises(AssertionError, match="fused optimizer path"):
        GroupInstrumenter(model, opts, out_path=str(tmp_path / "g.jsonl"), every=1,
                          sketch=True)


def test_privatized_histogram_is_identical_to_the_naive_scatter():
    """the privatization exists for speed (145x the cost of a bare read, down to 8x, on
    the H200) and it is only allowed to buy that if the counts do not move."""
    from mtp_instrumentation import _log_hist, HIST_BINS, HIST_LO, HIST_HI
    torch.manual_seed(0)
    for n in (7, 1024, HIST_BINS * 1000 + 13):
        x = torch.randn(n) * 1e-3
        priv = _log_hist(x, HIST_LO[0], HIST_HI[0], HIST_BINS)
        naive = _log_hist(x, HIST_LO[0], HIST_HI[0], HIST_BINS, rows=1)
        assert torch.equal(priv, naive), f"n={n}: privatized counts differ"
        assert float(priv.sum()) == n, f"n={n}: {float(priv.sum())} counted"


# ---------------------------------------------------------------------------------
# the per-ROW reduction: the one family that is not elementwise
# ---------------------------------------------------------------------------------
#
# WHY IT IS TESTED AGAINST norm(dim=-1) AND NOT AGAINST ITSELF. the whole claim of this
# family is that it measures a structure every other column is blind to, and the evidence
# it has to reproduce (evidence/aurora-neuron-death/RESULTS.md) was produced by exactly
# `(W_400 - W_0).norm(dim=-1)` on checkpoints. so the reference here is that expression,
# recomputed naively, and not a golden number.

def test_row_reduction_is_norm_dim_minus_one_and_nothing_cleverer():
    """max/min/sum/sumsq/n_rows of _row_reduce ARE the row norms, exactly."""
    from mtp_instrumentation import _row_reduce, ROW_MAX, ROW_MIN, ROW_SUM, ROW_SUMSQ, \
        ROW_STARVED, ROW_N, ROW_STARVED_FRACTION
    torch.manual_seed(3)
    for shape in [(64, 16), (16, 64), (33, 33), (4, 2, 8, 6)]:
        x = torch.randn(*shape)
        x.reshape(-1, shape[-1])[::5] *= 1e-3          # a starved row population
        r = x.reshape(-1, shape[-1]).norm(dim=-1)
        acc, hist = _row_reduce(x)
        assert float(acc[ROW_N]) == r.numel(), f"{shape}: wrong row count"
        assert abs(float(acc[ROW_MAX]) - float(r.max())) <= 1e-6 * float(r.max())
        assert abs(float(acc[ROW_MIN]) - float(r.min())) <= 1e-6 * float(r.min())
        assert abs(float(acc[ROW_SUM]) - float(r.sum())) <= 1e-5 * float(r.sum())
        assert abs(float(acc[ROW_SUMSQ]) - float(r.pow(2).sum())) \
            <= 1e-5 * float(r.pow(2).sum())
        rms = r.pow(2).mean().sqrt()
        assert float(acc[ROW_STARVED]) == float((r < ROW_STARVED_FRACTION * rms).sum())
        assert float(hist.sum()) == r.numel(), "a row fell out of the histogram"


def test_row_histogram_recovers_the_starved_fraction_within_the_bin_resolution():
    """the row histogram replaces a SORT, so it is allowed to be coarser than the exact
    fraction -- by the bin width, 2**0.375 = 1.30x -- and it is not allowed to be wrong.

    the input is the pathology itself: a leverage-skewed matrix whose rows span four
    orders of magnitude, which is what a starved neuron population looks like."""
    from mtp_instrumentation import (_row_reduce, _hist_quantiles, _hist_frac_below,
                                     ROW_HIST_LO, ROW_HIST_HI, ROW_STARVED_FRACTION)
    torch.manual_seed(5)
    for dead_stride, dead_scale in ((7, 1e-4), (3, 0.05), (101, 1e-2)):
        x = torch.randn(4096, 512)
        x[::dead_stride] *= dead_scale
        r = x.norm(dim=-1)
        exact_med = float(r.median())
        exact_frac = float((r < ROW_STARVED_FRACTION * exact_med).float().mean())
        _, hist = _row_reduce(x)
        counts = hist.tolist()
        rms = float(r.pow(2).mean().sqrt())
        got_med = _hist_quantiles(counts, ROW_HIST_LO, ROW_HIST_HI, (0.5,))[0] * rms
        got_frac = _hist_frac_below(counts, ROW_HIST_LO, ROW_HIST_HI,
                                    ROW_STARVED_FRACTION * got_med / rms)
        assert abs(math.log2(got_med / exact_med)) <= 0.375, \
            f"median off by more than one bin: {got_med} vs {exact_med}"
        assert abs(got_frac - exact_frac) <= 0.02 + 0.1 * exact_frac, \
            f"starved fraction {got_frac} vs exact {exact_frac}"


def test_the_row_family_sees_a_permutation_the_elementwise_family_cannot():
    """the measured blind spot, closed. shuffling the elements of a tensor leaves every
    elementwise statistic bit-identical and destroys the row structure; the row reduction
    reports the difference."""
    from mtp_instrumentation import _log_hist, _row_reduce, HIST_LO, HIST_HI, HIST_BINS, \
        ROW_MAX, ROW_MIN
    torch.manual_seed(11)
    x = torch.randn(512, 64)
    x[::7] *= 1e-4
    y = x.reshape(-1)[torch.randperm(x.numel())].reshape(x.shape)
    hx = _log_hist(x.reshape(-1), HIST_LO[2], HIST_HI[2], HIST_BINS)
    hy = _log_hist(y.reshape(-1), HIST_LO[2], HIST_HI[2], HIST_BINS)
    assert torch.equal(hx, hy), "the elementwise histogram is supposed to be blind here"
    ax, _ = _row_reduce(x)
    ay, _ = _row_reduce(y)
    sx = float(ax[ROW_MAX] / ax[ROW_MIN])
    sy = float(ay[ROW_MAX] / ay[ROW_MIN])
    assert sx > 20 * sy, f"row spread {sx} vs shuffled {sy}: the structure is not visible"


@pytest.mark.parametrize("fused", [False, True])
def test_row_stats_match_a_naive_recomputation_on_both_paths(tmp_path, fused):
    """end to end: the npz row columns are norm(dim=-1) of the drift and of the moments
    the optimizer actually holds, on the fused path AND on the eager one (which is the
    path an Aurora or Muon run takes -- see build_optimizers -- and therefore the path
    the neuron-death measurement has to work on)."""
    from mtp_instrumentation import load_run, ROW_STATS, ROW_MAX, ROW_MIN, ROW_N, N_ROW_ACC
    model, opts = _model_and_opts()
    if fused:
        opts = _fused_opts(model)
    path = str(tmp_path / "g.jsonl")
    inst, rec = _run_fused(model, opts, path, steps=3, drift=True, rows=True)
    assert (inst._sink is not None) == fused
    header, steps, arr = load_run(path)
    T = len(header["arrays"]["tensor_names"])
    assert arr["row_acc"].shape == (len(steps), T, len(ROW_STATS), N_ROW_ACC)
    assert list(arr["row_stats"]) == list(ROW_STATS)
    theta0 = inst._theta0_by_id
    checked = 0
    for t, name in enumerate(header["arrays"]["tensor_names"]):
        p = dict(model.named_parameters())[name]
        if p.dim() < 2:
            assert arr["row_acc"][-1, t, :, ROW_N].sum() == 0, \
                f"{name} is 1-D and has no row axis, but rows were reported"
            continue
        checked += 1
        d = (p.detach().float() - theta0[id(p)]).reshape(-1, p.shape[-1])
        r = d.norm(dim=-1)
        j = ROW_STATS.index("drift")
        assert arr["row_acc"][-1, t, j, ROW_N] == r.numel()
        assert abs(float(arr["row_acc"][-1, t, j, ROW_MAX]) - float(r.max())) \
            <= 1e-5 * float(r.max()), f"{name}: row max"
        assert abs(float(arr["row_acc"][-1, t, j, ROW_MIN]) - float(r.min())) \
            <= 1e-5 * float(r.min()), f"{name}: row min"
        m = opts[2].state.get(p, {}).get("exp_avg")
        if m is not None:
            jm = ROW_STATS.index("exp_avg")
            rm = m.float().reshape(-1, p.shape[-1]).norm(dim=-1)
            assert abs(float(arr["row_acc"][-1, t, jm, ROW_MAX]) - float(rm.max())) \
                <= 1e-5 * float(rm.max()), f"{name}: exp_avg row max"
    assert checked > 5
    # and the group rollup in the jsonl is the worst tensor's spread
    for g, e in rec["groups"].items():
        assert e["row_spread_drift"] >= 1.0
        assert 0.0 <= e["row_starved_drift"] <= 1.0


def test_row_family_is_absent_when_off_and_alone_when_on(tmp_path):
    from mtp_instrumentation import ROW_METRICS
    model, opts = _model_and_opts()
    _, rec = _run_fused(model, opts, str(tmp_path / "off.jsonl"), steps=1)
    for g, e in rec["groups"].items():
        assert not (set(e) & set(ROW_METRICS))
    inst, rec = _run_fused(model, opts, str(tmp_path / "on.jsonl"), steps=1, rows=True)
    assert inst._sink is None or inst._sink.row_acc is not None
    for g, e in rec["groups"].items():
        assert set(ROW_METRICS) <= set(e), f"{g} missing {set(ROW_METRICS) - set(e)}"
    header, _ = load_jsonl(str(tmp_path / "on.jsonl"))
    a = header["arrays"]
    for k in ("row_stats", "row_acc_columns", "row_acc_shape", "row_hist_shape",
              "row_hist_log2_lo", "row_hist_relative_to", "row_axis",
              "row_starved_fraction", "row_spread_unbounded", "record_index"):
        assert k in a, f"the header does not document {k}"


# ---------------------------------------------------------------------------------
# the gradient noise scale (McCandlish et al. 2018, arXiv:1812.06162)
# ---------------------------------------------------------------------------------

def _microbatch_grads(model, seeds):
    """the per-microbatch gradients, materialized the expensive way (one zero_grad per
    micro-step) so the instrument's differencing trick has something to be right about."""
    out = []
    for s in seeds:
        model.zero_grad(set_to_none=True)
        _step(model, None, seed=s)
        out.append({n: (p.grad.detach().clone() if p.grad is not None else None)
                    for n, p in model.named_parameters()})
    model.zero_grad(set_to_none=True)
    return out


def test_noise_scale_matches_the_two_batch_estimator_computed_the_expensive_way(tmp_path):
    """the estimator is eq A.2 of the paper, and the microbatch squared norms it needs are
    recovered here by DIFFERENCING p.grad against a snapshot rather than by materializing
    each microbatch gradient. this test does it both ways and demands they agree."""
    from mtp_instrumentation import GroupInstrumenter, build_param_groups
    model, opts = _model_and_opts()
    seeds = [1, 2, 3, 4]
    k, B = len(seeds), 8
    ref = _microbatch_grads(model, seeds)
    path = str(tmp_path / "g.jsonl")
    inst = GroupInstrumenter(model, opts, out_path=path, every=1, noise_scale=True,
                             grad_accum_steps=k, micro_batch_size=B)
    model.zero_grad(set_to_none=True)
    for i, s in enumerate(seeds, start=1):
        losses = _forward(model, seed=s)
        losses.total().backward()
        inst.observe_microbatch(i)
    for p in model.parameters():
        if p.grad is not None:
            p.grad /= k
    inst.record_gradients(0)
    inst.record_optimizer_state(0)
    rec = inst.emit(0)
    inst.close()
    groups = build_param_groups(model)
    for g, entry in rec["groups"].items():
        names = [n for n, _ in groups[g]]
        # |G_small|^2 as the mean of the k microbatch squared norms, and |G_big|^2 as the
        # squared norm of their mean -- both from the separately materialized gradients.
        small = sum(sum(float(r[n].pow(2).sum()) for n in names if r[n] is not None)
                    for r in ref) / k
        big = sum(float(sum(r[n] for r in ref if r[n] is not None).div(k).pow(2).sum())
                  for n in names
                  if any(r[n] is not None for r in ref))
        g2 = (k * big - small) / (k - 1)
        trs = (small - big) * k * B / (k - 1)
        assert abs(entry["noise_grad_sq_micro"] - small) <= 1e-4 * abs(small), \
            f"{g}: |G_small|^2 {entry['noise_grad_sq_micro']} vs {small}"
        assert abs(entry["noise_grad_sq_full"] - big) <= 1e-4 * abs(big), \
            f"{g}: |G_big|^2 {entry['noise_grad_sq_full']} vs {big}"
        assert abs(entry["noise_g2"] - g2) <= 1e-3 * abs(g2), f"{g}: |G|^2"
        assert abs(entry["noise_tr_sigma"] - trs) <= 1e-3 * abs(trs), f"{g}: tr(Sigma)"
    print("\nB_simple per group:",
          {g: round(e["noise_b_simple"], 1) for g, e in rec["groups"].items()})


def test_noise_scale_is_additive_over_the_group_partition(tmp_path):
    """|G|^2 and tr(Sigma) are sums over any partition of the parameters, which is what
    makes a per-group column meaningful and what makes the whole-model B_simple the ratio
    of the SUMS rather than any average of the per-group ratios."""
    from mtp_instrumentation import load_run
    model, opts = _model_and_opts()
    path = str(tmp_path / "g.jsonl")
    inst = GroupInstrumenter(model, opts, out_path=path, every=1, noise_scale=True,
                             grad_accum_steps=2, micro_batch_size=16)
    model.zero_grad(set_to_none=True)
    for i, s in enumerate((7, 8), start=1):
        _forward(model, seed=s).total().backward()
        inst.observe_microbatch(i)
    for p in model.parameters():
        if p.grad is not None:
            p.grad /= 2
    inst.record_gradients(0)
    rec = inst.emit(0)
    inst.close()
    _, _, arr = load_run(path)
    tot_small = float(arr["noise"][-1, :, 0].sum()) / 2
    tot_big = float(arr["noise"][-1, :, 1].sum())
    assert abs(sum(e["noise_grad_sq_micro"] for e in rec["groups"].values()) - tot_small) \
        <= 1e-4 * tot_small
    assert abs(sum(e["noise_grad_sq_full"] for e in rec["groups"].values()) - tot_big) \
        <= 1e-4 * tot_big


def test_noise_scale_refuses_a_trainer_that_has_only_one_batch_size(tmp_path):
    """one micro-step means one batch size means no estimator. saying so is the only
    honest option: tr(Sigma)/|G|^2 from a single draw is not an estimate of anything."""
    model, opts = _model_and_opts()
    with pytest.raises(AssertionError, match="TWO batch sizes"):
        GroupInstrumenter(model, opts, out_path=str(tmp_path / "g.jsonl"), every=1,
                          noise_scale=True, grad_accum_steps=1, micro_batch_size=8)
    with pytest.raises(AssertionError, match="micro_batch_size"):
        GroupInstrumenter(model, opts, out_path=str(tmp_path / "g.jsonl"), every=1,
                          noise_scale=True, grad_accum_steps=4)


def test_noise_scale_recovers_a_known_noise_scale_on_a_synthetic_quadratic():
    """A CALIBRATION, not a round trip. for a loss whose per-example gradient is
    G + noise with iid N(0, sigma^2) components in D dimensions, tr(Sigma) = D sigma^2 and
    B_simple = D sigma^2 / |G|^2 exactly. the estimator is run on samples drawn from that
    distribution and has to land on it."""
    torch.manual_seed(0)
    D, sigma, B, k, trials = 4096, 0.5, 16, 4, 400
    Gtrue = torch.full((D,), 0.05)
    tr_sigma = D * sigma ** 2
    want = tr_sigma / float(Gtrue.pow(2).sum())
    num, den = 0.0, 0.0
    for _ in range(trials):
        # k microbatch gradients, each the mean of B per-example gradients
        gs = [Gtrue + torch.randn(D) * sigma / math.sqrt(B) for _ in range(k)]
        small = sum(float(g.pow(2).sum()) for g in gs) / k
        big = float((sum(gs) / k).pow(2).sum())
        num += (small - big) * k * B / (k - 1)
        den += (k * big - small) / (k - 1)
    got = num / den
    assert abs(math.log(got / want)) < 0.15, \
        f"B_simple {got:.1f} vs the constructed {want:.1f}"
    print(f"\nsynthetic B_simple: got {got:.1f}, constructed {want:.1f} "
          f"(ratio of means over {trials} steps)")


def test_analyze_loads_and_diffs_the_new_series(tmp_path):
    """the consumer contract: analyze_grad_groups must load the row and noise series out
    of two real emitted runs and diff them, without the viz layer existing yet."""
    import analyze_grad_groups as A
    paths = []
    for arm in ("a", "b"):
        model, opts = _model_and_opts()
        path = str(tmp_path / f"{arm}.jsonl")
        inst = GroupInstrumenter(model, opts, out_path=path, every=1, drift=True,
                                 rows=True, noise_scale=True, grad_accum_steps=2,
                                 micro_batch_size=8, run_name=arm)
        for s in range(3):
            model.zero_grad(set_to_none=True)
            for micro in (1, 2):
                _forward(model, seed=10 * s + micro + (100 if arm == "b" else 0)) \
                    .total().backward()
                inst.observe_microbatch(micro)
            for p in model.parameters():
                if p.grad is not None:
                    p.grad /= 2
            inst.record_gradients(s)
            for o in opts:
                o.step()
            inst.record_optimizer_state(s)
            inst.emit(s)
        inst.close()
        paths.append(path)
    hb, sb = load_jsonl(paths[0])
    ht, st = load_jsonl(paths[1])
    common = sorted({r["step"] for r in sb} & {r["step"] for r in st})
    nrows = A.noise_report(hb, sb, ht, st, common, ("a", "b"))
    assert nrows and all(r["metric"] == "noise_b_simple" for r in nrows)
    # B_simple is the ratio of the MEANS, not the mean of the ratios: check one group
    # against a recomputation, because getting that backwards is the whole footnote.
    g = nrows[0]["group"]
    mg = sum(A.series(sb, g, "noise_g2")[s] for s in common) / len(common)
    mt = sum(A.series(sb, g, "noise_tr_sigma")[s] for s in common) / len(common)
    assert abs(nrows[0]["baseline"] - mt / mg) <= 1e-9 * abs(mt / mg)
    rrows = A.rows_report(paths[0], paths[1], ("a", "b"), top=3)
    assert rrows and any(r["metric"].startswith("row_spread_") for r in rrows)
    # and the row family is reachable through the ordinary metric table too
    assert any(m in e for m in A.ROW_METRICS for r in sb
               for e in r.get("groups", {}).values())

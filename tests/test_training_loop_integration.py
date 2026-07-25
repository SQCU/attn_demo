# the trainer's inner loop, reproduced on cpu with the tiny model.
#
# loader.py is a module-scope script that needs a GPU, an npz and a config, so it cannot
# be imported here. this test reproduces the exact sequence loader.py performs around
# the pieces this audit changed -- forward -> LossBundle -> total() -> backward ->
# grad-accum normalise -> instrument -> step -> deferred log -- so that the composition
# is checked even though the script is not.
#
# the thing it exists to prevent: the logged "main loss" silently becoming
# main + alpha*mtp again.

import torch

from conftest import tiny_mtp_config, tiny_mtp_batch
import pgptlformer
from loader import DeferredScalarLog
from mtp_instrumentation import GroupInstrumenter

Z_COEF = 5e-5


def _forward(model, seed):
    enc, targets, dec_in, enc_mask, dec_mask = tiny_mtp_batch(B=2, seed=seed, real_len=200)
    return model(input_ids=enc, decoder_input_ids=dec_in, targets=targets,
                 encoder_padding_mask=enc_mask, decoder_padding_mask=dec_mask,
                 return_logits=False, return_zloss=True)


def test_logged_main_is_pure_main_and_backward_saw_the_total():
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(tiny_mtp_config("dense"))
    with torch.no_grad():
        model.tokenpicker_head.weight.normal_(0, 0.05)
        model.mtp_head.own_layer.attn_gate.fill_(0.7)
    _, losses, _ = _forward(model, 0)
    s = losses.scalars()
    alpha = model.mtp_head.alpha

    # the exact arithmetic the old code collapsed into one number
    assert torch.allclose(s["mtp_weighted"], alpha * s["mtp_loss"])
    rebuilt = s["main_loss"] + s["mtp_weighted"] + s["z_weighted"]
    assert torch.allclose(s["total_loss"], rebuilt, atol=1e-5), \
        f"total {s['total_loss']} != main+alpha*mtp+coef*z {rebuilt}"
    assert not torch.allclose(s["main_loss"], s["total_loss"]), \
        "main and total are equal -- either alpha is 0 or the contamination is back"
    # and the base arm's main column is the same quantity: no mtp term at all. the
    # trunk weights are COPIED across so this compares the statistic, not two inits --
    # constructing the head consumes the rng stream, which is precisely the "residual
    # per-run differences are init-seed variance" caveat in the readme.
    cfg = tiny_mtp_config("dense"); cfg.pop("mtp")
    base = pgptlformer.PGPT_Lformer(cfg)
    missing, unexpected = base.load_state_dict(
        {k: v for k, v in model.state_dict().items() if not k.startswith("mtp_head.")},
        strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    _, blosses, _ = _forward(base, 0)
    bs = blosses.scalars()
    assert "mtp_loss" not in bs
    assert torch.allclose(bs["main_loss"], bs["total_loss"] - bs["z_weighted"], atol=1e-6)
    # the two arms' main columns are the SAME statistic (identical trunk init and batch)
    assert torch.allclose(s["main_loss"], bs["main_loss"], atol=1e-5), \
        "the with-MTP and without-MTP main columns are not measuring the same thing"


def test_every_microbatch_contributes_gradient():
    """the ddp no_sync gate read a loop variable the curriculum loop rebinds and had no
    else-branch, so under ddp_run the LAST microbatch never called backward. this is the
    single-process shape of that check: N microbatches must scale the accumulated
    gradient like N, not like N-1."""
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(tiny_mtp_config("dense"))
    with torch.no_grad():
        model.tokenpicker_head.weight.normal_(0, 0.05)
    accum = 4
    ref = None
    for micro in range(1, accum + 1):
        torch.manual_seed(11)   # same batch AND the same random anchor subsample
        _, losses, _ = _forward(model, 0)
        losses.total().backward()
        if micro == 1:
            ref = model.tokenpicker_head.weight.grad.detach().clone()
    got = model.tokenpicker_head.weight.grad
    assert torch.allclose(got, accum * ref, atol=1e-5), \
        f"accumulated {got.norm():.6f} vs {accum}x single-microbatch {(accum*ref).norm():.6f}"


def test_full_step_with_instrumentation_and_deferred_log(tmp_path):
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(tiny_mtp_config("flex"))
    with torch.no_grad():
        model.tokenpicker_head.weight.normal_(0, 0.05)
        model.mtp_head.own_layer.attn_gate.fill_(0.7)
    params = list(model.encoder.parameters()) + list(model.decoder.parameters()) \
        + list(model.mtp_head.parameters())
    opts = [torch.optim.Adam([model.what_the_embedder_doin.weight], lr=0.3),
            torch.optim.Adam([model.tokenpicker_head.weight], lr=0.002),
            torch.optim.Adam([p for p in params if p.ndim == 2], lr=0.02),
            torch.optim.Adam([p for p in params if p.ndim < 2], lr=0.02)]
    path = str(tmp_path / "grad_groups.jsonl")
    inst = GroupInstrumenter(model, opts, out_path=path, every=2, run_name="itest",
                             meta={"has_mtp": True, "fp32_adam": True, "attn_impl": "flex"})
    keys = ["main_loss", "total_loss", "z_weighted", "mtp_loss", "mtp_weighted"]
    dlog = DeferredScalarLog(keys, "cpu")
    accum = 2
    printed = []
    for step in range(4):
        for micro in range(1, accum + 1):
            _, losses, _ = _forward(model, step * accum + micro)
            train_scalars = losses.scalars()
            losses.total().backward()
        for p in model.parameters():
            if p.grad is not None:
                p.grad /= accum
        if inst.should_record(step):
            inst.record_gradients(step, phase="pre_clip")
        for o in opts:
            o.step()
        if inst.should_record(step):
            inst.record_optimizer_state(step)
            inst.emit(step, extra=train_scalars)
        model.zero_grad(set_to_none=True)
        st, vals = dlog.push(step + 1, {k: train_scalars[k] for k in keys})
        if vals is not None:
            printed.append((st, vals))
    st, vals = dlog.drain()
    printed.append((st, vals))

    assert [s for s, _ in printed] == [1, 2, 3, 4], "the deferred log lost or reordered a step"
    for _, v in printed:
        assert abs(v["total_loss"] - (v["main_loss"] + v["mtp_weighted"] + v["z_weighted"])) < 1e-4

    from mtp_instrumentation import load_jsonl
    header, steps = load_jsonl(path)
    assert header["attn_impl"] == "flex"
    assert [r["step"] for r in steps] == [0, 2]
    for rec in steps:
        assert rec["groups"]["decoder_borrowed"]["grad_l2"] > 0
        assert rec["groups"]["mtp_head"]["grad_l2"] > 0
        assert rec["groups"]["decoder_borrowed"]["snr_mean"] > 0
        assert rec["losses"]["main_loss"] != rec["losses"]["total_loss"]


def test_full_step_with_every_optional_family_and_grad_accumulation(tmp_path):
    """the whole loop as loader.py runs it on a RECORDED step with all four optional
    families on: the alignment split replaces backward() inside the micro-step loop, the
    grads are then normalised by the accumulation count, and everything -- grad, drift,
    alignment, quantiles, effective step, the row reduction and the noise scale -- leaves
    in ONE emit. what this catches that the unit tests do not is composition: an alignment
    buffer that survived across steps, a drift snapshot read after the optimizer moved the
    parameters, or a noise-scale snapshot that was not reset at the start of the next
    accumulation loop, only show up here.
    """
    import math
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(tiny_mtp_config("dense"))
    with torch.no_grad():
        model.tokenpicker_head.weight.normal_(0, 0.05)
        model.mtp_head.own_layer.attn_gate.fill_(0.7)
        for layer in model.mtp_head.borrowed:
            layer.attn_gate.fill_(0.5)
    params = list(model.encoder.parameters()) + list(model.decoder.parameters()) \
        + list(model.mtp_head.parameters())
    opts = [torch.optim.Adam([model.what_the_embedder_doin.weight], lr=0.02),
            torch.optim.Adam([model.tokenpicker_head.weight], lr=0.002),
            torch.optim.Adam([p for p in params if p.ndim == 2], lr=0.004),
            torch.optim.Adam([p for p in params if p.ndim < 2], lr=0.001)]
    path = str(tmp_path / "grad_groups.jsonl")
    accum = 2
    inst = GroupInstrumenter(model, opts, out_path=path, every=2, run_name="all-on",
                             borrow_layers=[1, 3], drift=True, alignment=True,
                             quantiles=True, effective_step=True, rows=True,
                             noise_scale=True, micro_batch_size=4,
                             grad_accum_steps=accum,
                             meta={"has_mtp": True, "fp32_adam": True})
    theta0 = {n: p.detach().clone() for n, p in model.named_parameters()}
    # three steps, recorded every 2, so the LAST recorded step is also the last step the
    # optimizer took -- the drift recomputation below is then against the parameters the
    # instrument actually read, not against two further updates.
    for step in range(3):
        rec_now = inst.should_record(step)
        for micro in range(1, accum + 1):
            _, losses, _ = _forward(model, step * accum + micro)
            train_scalars = losses.scalars()
            if rec_now:
                inst.backward_with_alignment(losses)
            else:
                losses.total().backward()
            if rec_now:
                # loader.py calls this here, after the backward and before the next
                # micro-step's, because that is the only point at which p.grad holds
                # exactly the first `micro` microbatch gradients.
                inst.observe_microbatch(micro)
        for p in model.parameters():
            if p.grad is not None:
                p.grad /= accum
        if rec_now:
            inst.record_gradients(step, phase="pre_clip")
        for o in opts:
            o.step()
        if rec_now:
            inst.record_optimizer_state(step)
            inst.emit(step, extra=train_scalars)
        model.zero_grad(set_to_none=True)
        assert inst._align is None, \
            "the alignment gradient buffer outlived the step that allocated it"
    inst.close()          # the final flush of the sidecar arrays, as loader.py does

    from mtp_instrumentation import (load_jsonl, load_run, build_param_groups,
                                     DRIFT_METRICS, ALIGN_METRICS, QUANTILE_METRICS,
                                     EFFSTEP_METRICS, ROW_METRICS, ROW_STATS, ROW_N)
    header, steps = load_jsonl(path)
    assert [r["step"] for r in steps] == [0, 2]
    wanted = set(DRIFT_METRICS + ALIGN_METRICS + QUANTILE_METRICS + EFFSTEP_METRICS
                 + ROW_METRICS + ("noise_g2", "noise_tr_sigma", "noise_b_simple"))
    for rec in steps:
        for g, e in rec["groups"].items():
            assert wanted <= set(e), f"{g} is missing {wanted - set(e)}"
            for k, v in e.items():
                assert math.isfinite(v), f"{g}.{k} is {v}"
            assert -1.0001 <= e["grad_cos_main_mtp"] <= 1.0001, \
                f"{g}: cosine {e['grad_cos_main_mtp']} is not a cosine"
    # drift is measured against theta_0, not against the previous record: it must be
    # monotone-ish and, at the last record, equal a fresh recomputation.
    groups = build_param_groups(model, borrow_layers={1, 3})
    last = steps[-1]["groups"]
    for g, entry in last.items():
        naive = math.sqrt(sum(float((p.detach().double() - theta0[n].double()).pow(2).sum())
                              for n, p in groups[g]))
        assert abs(entry["drift_l2"] - naive) <= 1e-4 * max(naive, 1e-6), \
            f"{g}: drift {entry['drift_l2']} vs {naive} recomputed after 3 real steps"
        assert entry["drift_l2"] > steps[0]["groups"][g]["drift_l2"] > 0
    print("\ndrift at step 2:", {g: round(e["drift_l2"], 5) for g, e in last.items()})
    print("cos(main,mtp)  :", {g: round(e["grad_cos_main_mtp"], 4) for g, e in last.items()})
    print("eff_step       :", {g: round(e["eff_step"], 6) for g, e in last.items()})
    print("B_simple       :", {g: round(e["noise_b_simple"], 2) for g, e in last.items()})
    # the sidecar carries the per-tensor row arrays for both recorded steps, and every
    # 2-D parameter reports its rows on this path (which is the eager one -- these are
    # plain torch.optim.Adam optimizers, exactly like an Aurora run's ensemble).
    _, _, arr = load_run(path)
    assert arr["row_acc"].shape[0] == 2 and list(arr["row_acc_step"]) == [0, 2]
    names = list(arr["tensor_names"])
    j = ROW_STATS.index("drift")
    got = {n: int(arr["row_acc"][-1, i, j, ROW_N]) for i, n in enumerate(names)}
    for n, p in model.named_parameters():
        want = p.numel() // p.shape[-1] if p.dim() >= 2 else 0
        assert got[n] == want, f"{n}: {got[n]} rows reported, {want} expected"

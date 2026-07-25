#!/usr/bin/env python
"""regenerate figures/ -- the committed PNGs for the with-MTP vs without-MTP telemetry.

    uv run python tools/make_grad_group_figures.py

WHAT THESE FIGURES ARE. two arms of the TINY CPU MODEL from tests/conftest.py (4 decoder
blocks, dim 32, vocab 512), trained for a few dozen steps on the synthetic batch, with
every optional metric family switched on. they exist to show what the instrument produces
and to prove the plotting path end to end on a machine with no gpu -- they are NOT the
research result, and every figure says so in its footer: the run names are `base-demo(cpu)`
and `mtp-demo(cpu)`. the real comparison is two H200 runs of loader.py; the figures are
regenerated from those the same way, by pointing analyze_grad_groups.py --figures at their
two grad_groups.jsonl files.

WHY IT IS A SCRIPT AND NOT A TEST FIXTURE. the test suite proves the plotter runs and
writes non-empty PNGs from synthetic JSONL (tests/test_instrumentation.py). this writes
the ones that are committed, deterministically: same seed, same steps, no timestamp in
the image or its metadata, so re-running it produces no diff.

BASELINE ARM PARTITION. the base model has no MTP head, so it has no borrow_layers to
read and would put every decoder block in decoder_other -- the two runs would not share
a partition and the one contrast the experiment is about could not be drawn. it is
therefore TOLD the treatment arm's borrow_layers explicitly. loader.py has the same knob
(`instrument_borrow_layers`) for exactly this reason.
"""
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))

from conftest import tiny_mtp_config, tiny_mtp_batch          # noqa: E402
import pgptlformer                                            # noqa: E402
from mtp_instrumentation import GroupInstrumenter             # noqa: E402
from analyze_grad_groups import write_figures                 # noqa: E402

BORROW = [1, 3]
STEPS = 60
EVERY = 4


def build(with_mtp):
    cfg = tiny_mtp_config("dense")
    if not with_mtp:
        cfg = {k: v for k, v in cfg.items() if k != "mtp"}
    torch.manual_seed(0)
    model = pgptlformer.PGPT_Lformer(cfg)
    with torch.no_grad():
        model.tokenpicker_head.weight.normal_(0, 0.05)
        if with_mtp:
            model.mtp_head.own_layer.attn_gate.fill_(0.7)
            for layer in model.mtp_head.borrowed:
                layer.attn_gate.fill_(0.5)
    rest = list(model.encoder.parameters()) + list(model.decoder.parameters()) \
        + ([] if not with_mtp else list(model.mtp_head.parameters()))
    opts = [torch.optim.Adam([model.what_the_embedder_doin.weight], lr=0.02, betas=(0.9, 0.95)),
            torch.optim.Adam([model.tokenpicker_head.weight], lr=0.002, betas=(0.9, 0.95)),
            torch.optim.Adam([p for p in rest if p.ndim == 2], lr=0.004, betas=(0.9, 0.95)),
            torch.optim.Adam([p for p in rest if p.ndim < 2], lr=0.001, betas=(0.9, 0.95))]
    return model, opts


def run(with_mtp, out_path):
    model, opts = build(with_mtp)
    inst = GroupInstrumenter(
        model, opts, out_path=out_path, every=EVERY,
        run_name=("mtp-demo(cpu)" if with_mtp else "base-demo(cpu)"),
        borrow_layers=BORROW, drift=True, alignment=with_mtp, quantiles=True,
        effective_step=True,
        meta={"has_mtp": with_mtp, "fp32_adam": True, "attn_impl": "dense",
              "note": "tiny cpu demo model, not the research run"})
    for step in range(STEPS + 1):
        model.zero_grad(set_to_none=True)
        enc, targets, dec_in, enc_mask, dec_mask = tiny_mtp_batch(B=2, seed=step,
                                                                 real_len=200)
        torch.manual_seed(1000 + step)
        _, losses, _ = model(input_ids=enc, decoder_input_ids=dec_in, targets=targets,
                             encoder_padding_mask=enc_mask, decoder_padding_mask=dec_mask,
                             return_logits=False, return_zloss=True)
        rec = inst.should_record(step)
        if rec and with_mtp:
            inst.backward_with_alignment(losses)
        else:
            losses.total().backward()
        if rec:
            inst.record_gradients(step, phase="pre_clip")
        for o in opts:
            o.step()
        if rec:
            inst.record_optimizer_state(step)
            inst.emit(step, extra=losses.scalars())
    return out_path


def main():
    outdir = os.path.join(REPO, "figures")
    os.makedirs(outdir, exist_ok=True)
    base = run(False, os.path.join(outdir, "demo_base.jsonl"))
    mtp = run(True, os.path.join(outdir, "demo_mtp.jsonl"))
    for p in write_figures(base, mtp, outdir, theme="light",
                           labels=("no MTP", "with MTP")):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()

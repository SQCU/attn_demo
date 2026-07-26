#!/usr/bin/env python
"""make_mtp_capacity_configs.py -- generate the (capacity x arm) config grid for the
MTP early-acceleration study.

WHAT IS BEING MEASURED
    configs/study-{base,mtp}.json differ by the `mtp` block and nothing
    else, and n=1 per arm showed the MTP arm ~10-12% lower main_loss at steps 200-600
    with the advantage gone by step 800. This grid asks two questions: (Stage 1) does
    that survive a seed band, and (Stage 2) does it shrink with trunk capacity (an
    OPTIMIZATION effect) or persist/grow (a REPRESENTATIONAL one).

WHAT IS VARIED, AND WHAT IS DELIBERATELY HELD
    MODEL SIZE IS A DECLARED SEARCH DIMENSION (lint_study_choices.SEARCH), not an arm:
    this grid sweeps it deliberately, and the generated files inherit every PINNED value
    from the two study configs unchanged.

    varied:  model_config.dim in {192, 384, 768, 1536}, i.e. an 8x span, with
             headcount = dim / 64 so the enforced dim_head*headcount == dim holds and
             dim_head stays 64 at every capacity (heads get more numerous, not wider).
             plus the `mtp` block, present or absent. that is the whole grid.

             the ladder runs DOWN from the measured capacity as well as up. dim 192 is
             nearly free to run and it is the end of the ladder where an optimization
             effect should be LARGEST, so it does more to determine the trend's slope
             than a fourth point at the top would. see the memory note below for why
             the top of the ladder is the expensive end.

    held:    num_layers 6, ff_mult 4, every norm/rotary/attention flag, batch_size 128,
             device_batch_size 32, sequence_length 384, all optimizer lrs, and --
             the load-bearing one -- THE ENTIRE `srvq` BLOCK, bit for bit.

             holding the codec fixed is not tidiness. the codec is co-trained and it
             GENERATES THE DECODER TARGETS, so main_loss is a CE against a moving
             target distribution. letting codec capacity track trunk capacity would
             confound "bigger trunk predicts better" with "bigger codec emits an
             easier stream", and there would be no way to separate them afterwards.
             fixed codec => the target-stream generator has identical capacity at
             every trunk capacity, and any residual difference in stream entropy is
             an EFFECT of the trunk/MTP gradients rather than of the sweep.

    consequences that CANNOT be held and must be read as confounds:
      * parameter count scales ~dim^2. that IS the treatment; it is not removable.
        it also makes memory scale ~dim^2: the instrumented run uses fp32 Adam (16
        bytes/param of state), so dim 1536 is ~18 GiB against dim 768's measured 7.9
        GiB. device_batch_size is NOT reduced to compensate, deliberately --
        srvq/batch_perplexity, which normalises the moving-target confound, is computed
        per MICRO-batch, so halving device_batch_size would shift the normaliser at one
        capacity only and break the cross-capacity comparison it exists to enable.
      * every Adam lr is a constant (0.3 / 0.002 / 0.02 / 0.02 / srvq 3e-4) and does
        not scale with dim, so effective per-layer step size is not matched across
        capacities. matching it would mean choosing a scaling rule, which is a second
        uncontrolled decision; the constant-lr recipe is at least the one the base
        result was measured under.
      * the MTP head's own width tracks the trunk (it reads trunk hidden states).
        holding the head's parameter count fixed would require inserting projections,
        i.e. a different architecture at each capacity. the head's RECIPE is held
        (depth 4, alpha 0.2, own_window 64, num_anchors 160, borrow_layers [2,5]);
        its width is not, and cannot be.

WHY 900 ITERATIONS AND NOT 800
    loader.get_ASR_env is attack/flat/release: lr ramps over `attack`=40 steps, sits at
    1.0, then decays linearly over the last `release`=100 steps -- and the release is
    measured from num_iterations. num_iterations=800 would put the decay at steps
    700-800, i.e. INSIDE the window the effect is supposed to dissolve in, and the
    curves would no longer be comparable to the 2000-step pair that produced the
    finding. num_iterations=900 with release=100 keeps lr flat through step 800, so
    steps 0..800 see exactly the schedule the 2000-step runs saw. all summary
    statistics are computed on steps <= 800; steps 800-900 are decay and are discarded.

    save_every 0 = checkpoint only at the last step (the sweep driver deletes it).
    srvq_array_log_every 10 (up from 50) so the per-(round,slot) code-stream entropy --
    the normaliser for the moving-target confound -- is sampled as densely as the
    gradient instrument.

usage:  python tools/make_mtp_capacity_configs.py [--out-dir configs/mtp-capacity]
"""

import argparse
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

BASE_SRC = os.path.join(REPO, "configs", "study-base.json")
MTP_SRC = os.path.join(REPO, "configs", "study-mtp.json")

DIMS = (192, 384, 768, 1536)
NUM_ITERATIONS = 900
DIM_HEAD = 64

STUDY_NOTE = (
    "GENERATED by tools/make_mtp_capacity_configs.py -- do not hand-edit; regenerate. "
    "cell ({dim}, {arm}) of the MTP early-acceleration capacity grid. its pair is "
    "{pair}, from which it differs by the `mtp` block and run_name and NOTHING else. "
    "the seed is not in this file: loader.py pins no torch seed, so it is supplied "
    "from outside by tools/seeded_run.py --seed."
)


def build(dim, arm):
    src = BASE_SRC if arm == "base" else MTP_SRC
    with open(src) as f:
        cfg = json.load(f)
    cfg = copy.deepcopy(cfg)

    other = "mtp" if arm == "base" else "base"
    cfg["_note"] = STUDY_NOTE.format(
        dim=dim, arm=arm, pair=f"mtp-cap-d{dim}-{other}.json")
    cfg["run_name"] = f"mtp-cap-d{dim}-{arm}"
    cfg["num_iterations"] = NUM_ITERATIONS
    cfg["save_every"] = 0
    cfg["srvq_array_log_every"] = 10
    cfg["grad_instrument_every"] = 10

    mc = cfg["model_config"]
    assert dim % DIM_HEAD == 0, dim
    mc["dim"] = dim
    mc["dim_head"] = DIM_HEAD
    mc["headcount"] = dim // DIM_HEAD
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(REPO, "configs", "mtp-capacity"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    written = []
    for dim in DIMS:
        for arm in ("base", "mtp"):
            cfg = build(dim, arm)
            path = os.path.join(args.out_dir, f"mtp-cap-d{dim}-{arm}.json")
            with open(path, "w") as f:
                json.dump(cfg, f, indent=4)
                f.write("\n")
            written.append(path)

    # the invariant this whole study rests on, asserted rather than trusted: within a
    # capacity the two files differ by exactly {_note, run_name, model_config.mtp}.
    for dim in DIMS:
        with open(os.path.join(args.out_dir, f"mtp-cap-d{dim}-base.json")) as f:
            b = json.load(f)
        with open(os.path.join(args.out_dir, f"mtp-cap-d{dim}-mtp.json")) as f:
            m = json.load(f)
        assert "mtp" in m["model_config"] and "mtp" not in b["model_config"]
        b2, m2 = copy.deepcopy(b), copy.deepcopy(m)
        for d in (b2, m2):
            d.pop("_note"), d.pop("run_name")
            # prose keys inherited from the two study configs, which say which arm they are
            for k in [k for k in d if k.startswith("_")]:
                d.pop(k)
        m2["model_config"].pop("mtp")
        assert b2 == m2, f"d{dim} arms differ by more than the mtp block"

    for p in written:
        print(os.path.relpath(p, REPO))


if __name__ == "__main__":
    main()

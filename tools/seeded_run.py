#!/usr/bin/env python
"""seeded_run.py -- run loader.main() with a PINNED, REPRODUCIBLE seed, without
touching loader.py.

WHY THIS EXISTS
---------------
loader.py pins no torch seed. `grep -n seed loader.py` finds exactly one hit and it is
a comment. So the two sources of run-to-run variation in a
configs/tinystories-img-srvq-{base,mtp}.json pair are:

  1. PARAMETER INIT. torch's default generator is seeded from OS entropy at first use,
     so every process gets a different init.
  2. GPU NONDETERMINISM. cuBLAS/atomic reductions under torch_compile are not
     bit-reproducible. This one is NOT controllable by a seed and stays in the noise.

and NOT data order: paired_loader.PairedT5DataLoader hardcodes
`np.random.default_rng(1234 + process_rank + ...)`, so every run of every config walks
the training shard in the SAME permutation. A "seed band" built on init alone would
therefore understate the noise floor, because the single largest stochastic input to a
short run -- which 800*128 of the 196k pairs the model sees, and in what order -- would
be held constant across the whole band.

This wrapper makes both (1) and the data order seed-settable, from the outside, by
monkeypatching in THIS process only. Nothing under version control changes shape.

THE THREE PATCHES, and why each is the honest thing to do
--------------------------------------------------------
  A. torch.manual_seed(seed) / torch.cuda.manual_seed_all(seed) before loader.main().
     Pins parameter init.

  B. PairedT5DataLoader.__init__ is wrapped so `self.rng` is re-derived as
     default_rng(1234 + process_rank + 7919*is_val + 1_000_003*seed) and reset() is
     re-run. Pins data order TO THE SEED, identically in both arms. The split itself
     (paired_loader.SPLIT_SEED) is untouched -- membership of train/val must not move.

  C. MTPBlockHead.__init__ is wrapped to SAVE AND RESTORE the global RNG state around
     itself, so the MTP head consumes zero draws from the global stream.

     (C) is the one that is easy to get wrong and it matters more than it looks.
     PGPT_Lformer.__init__ builds, in order: embedder -> encoder -> decoder ->
     tokenpicker -> [mtp_head] -> [srvq_codec]. Without (C), the MTP arm's extra head
     advances the generator, so the SRVQ CODEC gets a different init in the two arms.
     The codec is not a bystander: it GENERATES THE DECODER TARGETS
     (SRVQCodec.build_decoder_stream). A differently-initialised codec means the two
     arms are not predicting the same token stream at step 1, and "seed-matched" would
     be a word rather than a fact. With (C), at seed s the base and mtp arms start from
     a bit-identical trunk AND a bit-identical codec, and differ only by the presence of
     the MTP head -- which is the study.

WHAT IS STILL NOT CONTROLLED
----------------------------
GPU kernel nondeterminism (see 2 above). torch.use_deterministic_algorithms(True) is
deliberately NOT set: it would change which kernels run, which changes the step times
this study also reports, and it does not survive several of the compiled paths here.
Residual nondeterminism is left in the measurement and shows up in the seed band as a
floor, which is the correct place for it.

USAGE
    python -u tools/seeded_run.py --config_file configs/... --seed 0 --run_suffix s0
"""

import argparse
import os
import sys

# `python tools/seeded_run.py` puts tools/ on sys.path, not the repo root, so the
# modules this wraps (loader, mtp_head, paired_loader) are not importable without this.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch


def _patch_mtp_head_rng_neutral():
    """(C) make MTPBlockHead.__init__ consume no global RNG draws."""
    from mtp_head import MTPBlockHead
    if getattr(MTPBlockHead.__init__, "_rng_neutral", False):
        return
    orig = MTPBlockHead.__init__

    def wrapped(self, *a, **k):
        cpu_state = torch.get_rng_state()
        cuda_state = (torch.cuda.get_rng_state_all()
                      if torch.cuda.is_available() else None)
        try:
            orig(self, *a, **k)
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)

    wrapped._rng_neutral = True
    MTPBlockHead.__init__ = wrapped


def derive_order_seed(seed, process_rank, want_val):
    """paired_loader's own rng seed, displaced by the run seed.

    the 1234 / +process_rank / +7919-for-val part is copied from
    PairedT5DataLoader.__init__ so the family is the same shape as the one it replaces.
    the displacement is 1_000_003 * (seed + 1), not * seed: at * seed, seed 0 would land
    on exactly 1234 -- the hardcoded default -- and seed 0 would be a privileged member
    of the band, the one run that happens to see the same data order every unseeded run
    in this repo's history has seen. +1 makes every seed, including 0, an ordinary draw.
    1_000_003 is a prime well clear of the rank and val offsets, so no (seed, rank,
    split) triple can collide with another."""
    return 1234 + process_rank + (7919 if want_val else 0) + 1_000_003 * (seed + 1)


def reseed_loader(loader_obj, seed):
    """re-derive an already-constructed PairedT5DataLoader's order rng and re-permute."""
    want_val = (loader_obj.split == "val")
    loader_obj.rng = np.random.default_rng(
        derive_order_seed(seed, loader_obj.process_rank, want_val))
    loader_obj.reset()
    return loader_obj


def _patch_loader_seed(seed):
    """(B) make the training-shard permutation a function of the seed."""
    from paired_loader import PairedT5DataLoader
    if getattr(PairedT5DataLoader.__init__, "_seeded", False):
        return
    orig = PairedT5DataLoader.__init__

    def wrapped(self, *a, **k):
        orig(self, *a, **k)
        reseed_loader(self, seed)

    wrapped._seeded = True
    PairedT5DataLoader.__init__ = wrapped


def _patch_run_name(suffix):
    """append a suffix to run_name so logs/<run_name>-<uuid>.txt identifies the run."""
    import loader
    orig = loader.load_config

    def wrapped(argv=None):
        args = orig(argv)
        if getattr(args, "run_name", None):
            args.run_name = f"{args.run_name}-{suffix}"
        return args

    loader.load_config = wrapped


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config_file", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run_suffix", default="",
                    help="appended to run_name; usually 's<seed>'")
    args = ap.parse_args()

    suffix = args.run_suffix or f"s{args.seed}"

    # order matters: patch the classes before loader.main() constructs anything.
    _patch_mtp_head_rng_neutral()
    _patch_loader_seed(args.seed)
    _patch_run_name(suffix)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"[seeded_run] config={args.config_file} seed={args.seed} suffix={suffix}",
          flush=True)

    import loader
    loader.main(["--config_file", args.config_file])


if __name__ == "__main__":
    sys.exit(main())

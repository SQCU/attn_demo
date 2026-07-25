#!/usr/bin/env python
# does the per-row instrument (mtp_instrumentation, instrument_rows) reproduce the table
# in RESULTS.md, which was produced by reading `(W_400 - W_0).norm(dim=-1)` straight off
# the checkpoints?
#
# this is the verification that matters for that family: the row reduction exists because
# the numbers in RESULTS.md were invisible to every other column, so the thing to check is
# not that it runs but that it lands on THOSE numbers. the reference here is the naive
# expression, recomputed on the same checkpoints, not a golden constant -- if the
# checkpoints are ever regenerated this script still checks the right thing.
#
#   python verify_row_instrument.py [LOGDIR]
#
# LOGDIR defaults to the aurora_probe log root on nkcut2, which is where the three runs'
# state_step000000.pt / state_step000400.pt live. the checkpoints are NOT in this repo (a
# few hundred MB each); the tables below are, and tests/test_instrumentation.py checks the
# same equivalence on synthetic tensors on any machine.

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from mtp_instrumentation import (_row_reduce, _hist_quantiles, _hist_frac_below,  # noqa: E402
                                 ROW_HIST_LO, ROW_HIST_HI, ROW_STARVED_FRACTION,
                                 ROW_MAX, ROW_MIN, ROW_STARVED, ROW_N)

R = sys.argv[1] if len(sys.argv) > 1 else \
    "/mnt/dash-crystal-fs/attn_demo-gpu/aurora_probe/repo/logs/"
ARMS = ("adam", "muon", "aurora")


def main():
    runs = {}
    for arm in ARMS:
        d = [p for p in os.listdir(R)
             if p.startswith(f"aurora-probe-{arm}-") and os.path.isdir(os.path.join(R, p))]
        assert d, f"no {arm} run under {R}"
        runs[arm] = os.path.join(R, d[0]) + "/"
    tab = {}
    for arm, p in runs.items():
        a = torch.load(p + "state_step000000.pt", map_location="cpu",
                       weights_only=False)["model"]
        b = torch.load(p + "state_step000400.pt", map_location="cpu",
                       weights_only=False)["model"]
        tab[arm] = {}
        for k in a:
            if not k.endswith(".weight") or a[k].ndim != 2:
                continue
            m, n = a[k].shape
            if m <= n:
                continue                      # tall matrices only -- where the claim lives
            D = b[k].float() - a[k].float()
            r = D.norm(dim=-1)                # THE REFERENCE, as analyze.py computed it
            exact_spread = float(r.max() / r.min())
            exact_starved = float((r < ROW_STARVED_FRACTION * r.median()).float().mean())
            acc, hist = _row_reduce(D)        # THE INSTRUMENT
            counts = hist.tolist()
            med_rel = _hist_quantiles(counts, ROW_HIST_LO, ROW_HIST_HI, (0.5,))[0]
            tab[arm][k] = (exact_spread, float(acc[ROW_MAX] / acc[ROW_MIN]),
                           exact_starved,
                           _hist_frac_below(counts, ROW_HIST_LO, ROW_HIST_HI,
                                            ROW_STARVED_FRACTION * med_rel),
                           float(acc[ROW_STARVED] / acc[ROW_N]))
    keys = sorted(tab[ARMS[0]])
    print("per-row drift ||W_400 - W_0||: exact `norm(dim=-1)` vs the instrument's "
          "row_acc\n")
    print(f"{'layer':<42}" + "".join(f"{a:>26}" for a in ARMS))
    print(f"{'':<42}" + "".join(f"{'max/min e | i':>26}" for _ in ARMS))
    worst = 0.0
    for k in keys:
        line = f"  {k.replace('_orig_mod.', ''):<40}"
        for arm in ARMS:
            es, isp = tab[arm][k][:2]
            line += f"{es:>13.1f}{isp:>13.1f}"
            if es and es < 1e30:
                worst = max(worst, abs(isp / es - 1.0))
        print(line)
    print(f"\nlargest relative disagreement on max/min: {worst:.2e}\n")
    print("starved population, rows below 0.2 x the layer MEDIAN: exact vs recovered "
          "from the row histogram (and, last, the exact count against 0.2 x the RMS row "
          "norm, which is a DIFFERENT statistic and much larger on a right-skewed "
          "population)\n")
    print(f"{'layer':<42}" + "".join(f"{a:>30}" for a in ARMS))
    for k in keys:
        line = f"  {k.replace('_orig_mod.', ''):<40}"
        for arm in ARMS:
            _, _, est, ist, irms = tab[arm][k]
            line += f"{est:>10.4f}{ist:>10.4f}{irms:>10.4f}"
        print(line)


if __name__ == "__main__":
    main()

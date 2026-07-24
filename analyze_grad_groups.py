#!/usr/bin/env python
# analyze_grad_groups.py -- diff two grad_groups.jsonl runs, e.g. with-MTP vs without.
#
# the question this exists to answer: does joint MTP change HOW the trunk trains, and
# where? loss alone cannot say -- that is what let the contaminated-main-loss bug hide
# for four commits. per-group gradient norms and Adam state can, and the group that
# matters is decoder_borrowed: blocks 2 and 5 are the only trunk blocks the MTP head's
# attention gradient reaches directly, so a with/without difference concentrated there
# is the mechanism working, and a difference spread evenly across decoder_other too is
# the shared embedder/unembed doing it instead.
#
# usage:
#   uv run python analyze_grad_groups.py logs/base/grad_groups.jsonl logs/mtp/grad_groups.jsonl
#   uv run python analyze_grad_groups.py a.jsonl b.jsonl --metric snr_mean --csv out.csv

import argparse
import csv
import sys

from mtp_instrumentation import load_jsonl, GROUP_ORDER

METRICS = ("grad_l2", "grad_share", "exp_avg_l2", "exp_avg_sq_l2", "update_l2", "snr_mean")


def series(steps, group, metric):
    out = {}
    for rec in steps:
        e = rec.get("groups", {}).get(group)
        if e is not None and metric in e:
            out[rec["step"]] = e[metric]
    return out


def geomean(xs):
    import math
    xs = [x for x in xs if x > 0]
    if not xs:
        return float("nan")
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("treatment")
    ap.add_argument("--metric", default=None,
                    help=f"one of {METRICS}; default: report all present")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    hb, sb = load_jsonl(a.baseline)
    ht, st = load_jsonl(a.treatment)
    if not sb or not st:
        sys.exit("one of the files has no step records")
    common = sorted(set(r["step"] for r in sb) & set(r["step"] for r in st))
    if not common:
        sys.exit("the two runs share no recorded steps -- were they run at the same "
                 "grad_instrument_every?")
    print(f"baseline   : {a.baseline}  run={hb.get('run')} has_mtp={hb.get('has_mtp')} "
          f"fp32_adam={hb.get('fp32_adam')} attn_impl={hb.get('attn_impl')}")
    print(f"treatment  : {a.treatment}  run={ht.get('run')} has_mtp={ht.get('has_mtp')} "
          f"fp32_adam={ht.get('fp32_adam')} attn_impl={ht.get('attn_impl')}")
    if hb.get("fp32_adam") != ht.get("fp32_adam"):
        print("!! the two runs used DIFFERENT optimizer state precision. the gradient "
              "columns are still comparable; the exp_avg/exp_avg_sq/snr columns are not "
              "-- one side is 8-bit-quantized.")
    print(f"steps      : {len(common)} in common, {common[0]}..{common[-1]}\n")

    metrics = [a.metric] if a.metric else [
        m for m in METRICS
        if any(m in e for r in sb for e in r.get("groups", {}).values())]

    rows = []
    for metric in metrics:
        print(f"=== {metric} : treatment / baseline (geometric mean over common steps) ===")
        print(f"{'group':<20} {'baseline':>12} {'treatment':>12} {'ratio':>8}")
        for g in GROUP_ORDER:
            b, t = series(sb, g, metric), series(st, g, metric)
            pairs = [(b[s], t[s]) for s in common if s in b and s in t]
            if not pairs:
                continue
            gb = geomean([p[0] for p in pairs])
            gt = geomean([p[1] for p in pairs])
            ratio = gt / gb if gb else float("nan")
            flag = "  <-- borrowed trunk blocks" if g == "decoder_borrowed" else ""
            print(f"{g:<20} {gb:>12.6g} {gt:>12.6g} {ratio:>8.3f}{flag}")
            rows.append({"metric": metric, "group": g, "baseline": gb,
                         "treatment": gt, "ratio": ratio})
        print()

    # the loss columns, which are only trustworthy now that main is not main+alpha*mtp
    lb = [r["losses"].get("main_loss") for r in sb if r["step"] in common]
    lt = [r["losses"].get("main_loss") for r in st if r["step"] in common]
    if lb and lt and lb[-1] is not None and lt[-1] is not None:
        print(f"main_loss at step {common[-1]}: baseline {lb[-1]:.6f}  treatment {lt[-1]:.6f}")
        mt = [r["losses"].get("mtp_loss") for r in st if r["step"] in common]
        if mt and mt[-1] is not None:
            print(f"mtp_loss  at step {common[-1]}: treatment {mt[-1]:.6f}")
        print("(main_loss is the PURE main CE in both runs; if one of these files predates "
              "2026-07-24 its main column is main + alpha*mtp and is not comparable.)")

    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["metric", "group", "baseline", "treatment", "ratio"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {a.csv}")


if __name__ == "__main__":
    main()

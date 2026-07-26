#!/usr/bin/env python
"""analyze_mtp_sweep.py -- read a run of tools/run_mtp_sweep.py and answer:
is the MTP arm's early-training advantage real beyond the seed band, and does it
shrink or grow with trunk capacity.

THE SUMMARY STATISTIC, AND WHY IT IS NOT A LOSS GAP
---------------------------------------------------
The obvious statistic is L_base(t) - L_mtp(t) at some t. It is a bad one:

  * it is a difference of two noisy curves, so its variance is the SUM of theirs, and
    a training curve's per-step variance is large next to the effect;
  * its units are nats-at-step-t, which are not comparable across steps (the curve is
    steep at 200 and flat at 800) and not comparable across capacities (a bigger model
    sits at a different loss level entirely). "0.24 nats" means something different in
    every cell of the grid;
  * "the MTP arm is ahead" is a claim about POSITION ALONG the curve, and measuring it
    as a vertical distance measures the curve's slope as much as the effect.

So the primary statistic here is a STEP-EQUIVALENT SPEEDUP, which is the same claim
measured horizontally:

    R_A(t)   = running-min over u <= t of a centred moving average of A's main_loss.
               monotone by construction, so it is invertible; it reads "the best loss
               arm A had achieved by step t".
    tau(t)   = the step at which BASE first reaches R_mtp(t), linearly interpolated
               between the two bracketing steps.
    speedup  = geomean over t in the window of tau(t) / t.

speedup = 1.30 reads "base needs 30% more steps to get where MTP is". It is
dimensionless, comparable across steps and across capacities, and -- because it is an
inverse-CDF-style quantity on a MONOTONE envelope -- it is far less sensitive to
per-step jitter than a vertical difference. Both are reported; the vertical mean gap
is kept as a secondary because it is what the original n=1 table showed.

The window defaults to steps 200-600, which is where the n=1 finding put the effect.
It is a PRE-REGISTERED window taken from the finding being tested, not one chosen after
seeing these curves; --window changes it and any such change should be reported as
exploratory.

THE MOVING-TARGET CONFOUND, AND THE CORRECTION FOR IT
-----------------------------------------------------
main_loss is CE over SRVQ code ids, and the SRVQ codec is CO-TRAINED: it generates the
targets it is being scored against. A lower main_loss can therefore mean "the trunk
predicts better" OR "the codec emitted a lower-entropy, easier code stream". The n=1
pair already shows this is not hypothetical -- at step 400 the base arm's
srvq/batch_perplexity was 16.98 and the MTP arm's 14.77, and log(16.98) - log(14.77) =
0.14 nats against a main_loss gap of 0.245.

So every statistic is computed twice:

    main_loss                     as logged, and
    excess CE = main_loss - H_marg

where H_marg = mean over (round, slot) of log(srvq/batch_perplexity_slot) is the
entropy, in nats, of the per-position MARGINAL code distribution in that batch -- i.e.
exactly the CE a position-wise unigram model would pay on the stream the codec is
currently emitting. excess CE is what the trunk earned above knowing nothing but the
marginal. If the speedup survives on excess CE it is not an artefact of the codec.

(H_marg comes from the srvq_telemetry.npz array log, which is why the sweep configs
set srvq_array_log_every 10. The scalar srvq/batch_perplexity in the text log is
mean-of-exp rather than exp-of-mean, so log() of it is only an upper bound on H_marg;
the array is the exact quantity and is used wherever it exists.)

usage:
    python tools/analyze_mtp_sweep.py --manifest /tmp/mtp_sweep_stage1/manifest.json \
        [--manifest /tmp/mtp_sweep_stage2/manifest.json] \
        --logs-dir logs --figures figures/mtp-capacity --csv /tmp/mtp_sweep.csv
"""

import argparse
import json
import math
import os
import re

import numpy as np

STEP_RE = re.compile(r"^step:(\d+)/(\d+)\s+(.*)$")
KV_RE = re.compile(r"([A-Za-z0-9_/]+):(-?[0-9.]+(?:[eE][-+]?\d+)?)")


# ---------------------------------------------------------------- parsing


def parse_logfile(path):
    """logs/<run>.txt -> {key: np.ndarray}, plus 'step'.

    the file begins with a dump of loader.py's own source and the active
    hyperparameters, so lines are matched rather than counted."""
    steps, rows = [], []
    with open(path, errors="replace") as f:
        for line in f:
            m = STEP_RE.match(line.strip())
            if not m:
                continue
            steps.append(int(m.group(1)))
            rows.append({k: float(v) for k, v in KV_RE.findall(m.group(3))})
    if not steps:
        raise ValueError(f"no step lines in {path}")
    keys = set().union(*(r.keys() for r in rows))
    out = {"step": np.asarray(steps, dtype=float)}
    for k in keys:
        out[k] = np.asarray([r.get(k, np.nan) for r in rows], dtype=float)
    return out


def parse_grad_groups(run_dir):
    """logs/<run>/grad_groups.jsonl -> {group: {metric: (steps, values)}}.

    read as plain jsonl rather than through mtp_instrumentation.load_jsonl on purpose:
    this analysis has to run wherever the LOGS are, including a machine with no torch,
    and the file format is a flat record per step."""
    p = os.path.join(run_dir, "grad_groups.jsonl")
    if not os.path.exists(p):
        return None
    steps, per = [], {}
    with open(p) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("record") != "step":
                continue
            steps.append(rec["step"])
            for g, m in rec["groups"].items():
                for k, v in m.items():
                    per.setdefault(g, {}).setdefault(k, []).append(v)
    if not steps:
        return None
    s = np.asarray(steps, dtype=float)
    return {g: {k: (s, np.asarray(v, dtype=float)) for k, v in m.items()}
            for g, m in per.items()}


def marginal_entropy(run_dir):
    """H_marg(step) in nats from srvq_telemetry.npz, or None if absent."""
    p = os.path.join(run_dir, "srvq_telemetry.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p)
    if "srvq_batch_perplexity_slot" not in d.files:
        return None
    bp = d["srvq_batch_perplexity_slot"].astype(np.float64)   # [n, rounds, slots]
    h = np.log(np.clip(bp, 1e-12, None)).reshape(bp.shape[0], -1).mean(axis=1)
    return d["step"].astype(float), h


# ---------------------------------------------------------------- statistics


def moving_average(y, w):
    """centred moving average, edge-shrunk (no padding with fabricated values)."""
    n = len(y)
    out = np.empty(n)
    half = w // 2
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out[i] = np.nanmean(y[lo:hi])
    return out


def envelope(steps, y, smooth_w):
    """monotone non-increasing 'best so far' curve on a smoothed series."""
    return steps, np.minimum.accumulate(moving_average(y, smooth_w))


def invert_envelope(steps, env, level):
    """first (interpolated) step at which the monotone envelope reaches `level`.

    returns (tau, censored). censored=True means the envelope never got there inside
    the run; tau is then the last step, i.e. a LOWER BOUND on the true crossing, and
    the caller must not report it as a point estimate."""
    idx = np.nonzero(env <= level)[0]
    if idx.size == 0:
        return float(steps[-1]), True
    i = int(idx[0])
    if i == 0:
        return float(steps[0]), False
    y0, y1 = env[i - 1], env[i]
    t0, t1 = steps[i - 1], steps[i]
    if y0 == y1:
        return float(t1), False
    frac = (y0 - level) / (y0 - y1)
    return float(t0 + frac * (t1 - t0)), False


def pair_stats(base, mtp, window, smooth_w):
    """one (base, mtp) seed-matched pair -> the statistics dict."""
    lo, hi = window
    sb, eb = envelope(base["step"], base["y"], smooth_w)
    sm, em = envelope(mtp["step"], mtp["y"], smooth_w)

    sel = (sm >= lo) & (sm <= hi)
    ts = sm[sel]
    ratios, censored = [], 0
    for t in ts:
        level = em[np.nonzero(sm == t)[0][0]]
        tau, cens = invert_envelope(sb, eb, level)
        censored += int(cens)
        ratios.append(tau / t)
    ratios = np.asarray(ratios)

    # secondary: the vertical gap, on the smoothed (not envelope) curves.
    mb = moving_average(base["y"], smooth_w)
    mm = moving_average(mtp["y"], smooth_w)
    gsel = (base["step"] >= lo) & (base["step"] <= hi)
    common = min(len(mb), len(mm))
    gap = (mb[:common] - mm[:common])[gsel[:common]]

    return dict(
        speedup=float(np.exp(np.mean(np.log(ratios)))),
        speedup_min=float(ratios.min()),
        speedup_max=float(ratios.max()),
        censored_frac=censored / max(1, len(ratios)),
        mean_gap=float(np.mean(gap)),
        max_gap=float(np.max(gap)),
        end_gap=float(mb[min(common, len(mb)) - 1] - mm[min(common, len(mm)) - 1]),
    )


def band(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return dict(n=0, mean=float("nan"), sd=float("nan"), sem=float("nan"))
    return dict(n=int(v.size), mean=float(v.mean()),
                sd=float(v.std(ddof=1)) if v.size > 1 else float("nan"),
                sem=float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1
                else float("nan"))


# ---------------------------------------------------------------- loading


def load_runs(manifests, logs_dir):
    runs = {}
    for mp in manifests:
        with open(mp) as f:
            recs = json.load(f)
        for r in recs:
            if not r.get("ok") or not r.get("logfile"):
                continue
            # the harness control (stage 3) reuses the d768 CONFIG, so it would collide
            # with stage 1's d768 cell key for key and silently overwrite three of its
            # seeds. it is a different population -- unseeded init, hardcoded data order
            # -- so it gets its own cell.
            cap = r["cap"] + ("ctl" if r.get("unpatched") else "")
            log = parse_logfile(os.path.join(logs_dir, r["logfile"]))
            entry = dict(rec=r, log=log, hmarg=None, grad=None)
            if r.get("run_dir"):
                rd = os.path.join(logs_dir, r["run_dir"])
                he = marginal_entropy(rd)
                if he is not None:
                    entry["hmarg"] = he
                entry["grad"] = parse_grad_groups(rd)
            runs[(cap, r["arm"], r["seed"])] = entry
    return runs


def series(entry, metric):
    log = entry["log"]
    steps, y = log["step"], log["main_loss"]
    if metric == "main_loss":
        return dict(step=steps, y=y)
    if metric == "excess_ce":
        if entry["hmarg"] is None:
            return None
        hs, h = entry["hmarg"]
        # H_marg is sampled every srvq_array_log_every steps; interpolate onto the
        # dense per-step loss grid. linear interpolation of an entropy that moves
        # smoothly over hundreds of steps is safe; extrapolation is not, so the
        # endpoints are clipped to the sampled range.
        ok = (steps >= hs.min()) & (steps <= hs.max())
        return dict(step=steps[ok], y=y[ok] - np.interp(steps[ok], hs, h))
    raise ValueError(metric)


# ---------------------------------------------------------------- figures


def write_figures(runs, caps, window, smooth_w, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(outdir, exist_ok=True)
    written = []
    lo, hi = window

    for metric in ("main_loss", "excess_ce"):
        fig, axes = plt.subplots(1, len(caps), figsize=(5 * len(caps), 4), squeeze=False)
        for ax, cap in zip(axes[0], caps):
            for arm, color in (("base", "#4c72b0"), ("mtp", "#c44e52")):
                seeds = sorted(s for (c, a, s) in runs if c == cap and a == arm)
                for i, s in enumerate(seeds):
                    ser = series(runs[(cap, arm, s)], metric)
                    if ser is None:
                        continue
                    ax.plot(ser["step"], moving_average(ser["y"], smooth_w),
                            color=color, alpha=0.55, lw=1.1,
                            label=arm if i == 0 else None)
            ax.axvspan(lo, hi, color="0.85", zorder=0)
            ax.set_title(f"{cap}  ({metric})")
            ax.set_xlabel("step")
            ax.set_ylabel(metric)
            ax.set_yscale("log")
            ax.legend(fontsize=8)
        fig.tight_layout()
        p = os.path.join(outdir, f"curves_{metric}.png")
        fig.savefig(p, dpi=140)
        plt.close(fig)
        written.append(p)

    # capacity trend, with the seed band
    fig, ax = plt.subplots(figsize=(6, 4))
    for metric, color in (("main_loss", "#4c72b0"), ("excess_ce", "#c44e52")):
        xs, ys, es = [], [], []
        for cap in caps:
            vals = []
            for s in sorted({s for (c, a, s) in runs if c == cap}):
                b, m = runs.get((cap, "base", s)), runs.get((cap, "mtp", s))
                if not b or not m:
                    continue
                sb, sm = series(b, metric), series(m, metric)
                if sb is None or sm is None:
                    continue
                vals.append(pair_stats(sb, sm, window, smooth_w)["speedup"])
            if not vals:
                continue
            bd = band(vals)
            if cap.endswith("ctl"):
                continue          # a different population, not a capacity point
            xs.append(int(re.sub(r"\D", "", cap)))
            ys.append(bd["mean"])
            es.append(0.0 if not np.isfinite(bd["sem"]) else bd["sem"])
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker="o", capsize=4, color=color,
                        label=metric)
    ax.axhline(1.0, color="0.4", ls="--", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks([384, 768, 1536])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("model dim")
    ax.set_ylabel(f"step-equivalent speedup, steps {lo}-{hi}")
    ax.set_title("MTP early-training speedup vs capacity (mean +/- sem over seeds)")
    ax.legend()
    fig.tight_layout()
    p = os.path.join(outdir, "speedup_vs_capacity.png")
    fig.savefig(p, dpi=140)
    plt.close(fig)
    written.append(p)
    return written


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", action="append", required=True)
    ap.add_argument("--logs-dir", default="logs")
    ap.add_argument("--window", default="200,600")
    ap.add_argument("--smooth", type=int, default=21)
    ap.add_argument("--figures", default=None)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    lo, hi = (int(x) for x in a.window.split(","))
    window = (lo, hi)
    runs = load_runs(a.manifest, a.logs_dir)
    caps = sorted({c for (c, _, _) in runs},
                  key=lambda c: (int(re.sub(r"\D", "", c)), c))

    print(f"loaded {len(runs)} runs across caps {caps}")
    rows, summary = [], {}

    for cap in caps:
        seeds = sorted({s for (c, _, s) in runs if c == cap})
        for metric in ("main_loss", "excess_ce"):
            per_seed = {}
            for s in seeds:
                b, m = runs.get((cap, "base", s)), runs.get((cap, "mtp", s))
                if not b or not m:
                    continue
                sb, sm = series(b, metric), series(m, metric)
                if sb is None or sm is None:
                    continue
                st = pair_stats(sb, sm, window, a.smooth)
                per_seed[s] = st
                rows.append(dict(cap=cap, metric=metric, seed=s, **st))
            if not per_seed:
                continue
            sp = band([v["speedup"] for v in per_seed.values()])
            gp = band([v["mean_gap"] for v in per_seed.values()])
            summary[f"{cap}/{metric}"] = dict(speedup=sp, mean_gap=gp,
                                              seeds=sorted(per_seed))
            print(f"\n== {cap}  {metric}  (n={sp['n']} seed-matched pairs, "
                  f"window {lo}-{hi})")
            print(f"   step-equivalent speedup  {sp['mean']:.4f} "
                  f"+/- {sp['sem']:.4f} (sem)  sd {sp['sd']:.4f}")
            print(f"   mean loss gap (nats)     {gp['mean']:+.4f} "
                  f"+/- {gp['sem']:.4f} (sem)  sd {gp['sd']:.4f}")
            print("   per seed: " + "  ".join(
                f"s{s}:{v['speedup']:.3f}/{v['mean_gap']:+.3f}"
                for s, v in sorted(per_seed.items())))
            cens = max(v["censored_frac"] for v in per_seed.values())
            if cens > 0:
                print(f"   WARNING: up to {cens:.0%} of window steps CENSORED "
                      f"(base never reached the level inside the run); "
                      f"those speedups are lower bounds")

    # THE PAIRED DIFFERENCE AT FIXED STEPS, with a sign test.
    #
    # the speedup statistic integrates over the window, which is what makes it stable,
    # but it also hides WHEN in the window the arms differ -- and the original finding
    # was a claim about specific steps. this is the same table the finding was reported
    # as, except paired within seed and with all seeds shown. the sign test is used
    # rather than a t-test because with n=6 the distribution of a loss difference is
    # not something to assume: it asks only "do the pairs agree on the SIGN", which is
    # exactly the claim, and its p-value is exact.
    print("\n== paired difference mtp - base at fixed steps (nats), per seed")
    for cap in caps:
        seeds = sorted({s for (c, _, s) in runs
                        if c == cap and (c, "mtp", s) in runs and (c, "base", s) in runs})
        if not seeds:
            continue
        print(f"   -- {cap}   " + "  ".join(f"s{s:<6d}" for s in seeds)
              + "   mean    sign-test")
        for t in (100, 200, 300, 400, 500, 600, 700, 800):
            diffs = []
            for s in seeds:
                d = []
                for arm in ("base", "mtp"):
                    log = runs[(cap, arm, s)]["log"]
                    i = int(np.argmin(np.abs(log["step"] - t)))
                    lo_i, hi_i = max(0, i - a.smooth // 2), i + a.smooth // 2 + 1
                    d.append(float(np.nanmean(log["main_loss"][lo_i:hi_i])))
                diffs.append(d[1] - d[0])
            v = np.asarray(diffs)
            k = int((v > 0).sum())
            n = len(v)
            # exact two-sided sign test
            from math import comb
            tail = min(k, n - k)
            p = 2 * sum(comb(n, i) for i in range(tail + 1)) / 2 ** n
            p = min(1.0, p)
            mark = "  <-- all seeds agree" if k in (0, n) else ""
            print(f"   {t:5d}   " + "  ".join(f"{x:+7.3f} " for x in v)
                  + f"  {v.mean():+6.3f}  {k}/{n} worse  p={p:.3f}{mark}")

    # THE NULL. every base-vs-base seed pair run through the exact same statistic. this
    # is what "speedup" reads on two runs that differ by nothing but the seed, so it is
    # the only honest yardstick for the base-vs-mtp number above -- an effect is real
    # to the extent it sits outside this distribution, not to the extent it differs
    # from 1.0. free: it uses runs the sweep already produced.
    print("\n== NULL distribution: base-vs-base seed pairs, same statistic")
    null = {}
    for cap in caps:
        seeds = sorted(s for (c, ar, s) in runs if c == cap and ar == "base")
        for metric in ("main_loss", "excess_ce"):
            vals = []
            for i, s1 in enumerate(seeds):
                for s2 in seeds[i + 1:]:
                    x = series(runs[(cap, "base", s1)], metric)
                    y = series(runs[(cap, "base", s2)], metric)
                    if x is None or y is None:
                        continue
                    # both orderings: the statistic is not symmetric, and a null that
                    # only ever asks "is s2 faster than s1" is half a null.
                    vals.append(pair_stats(x, y, window, a.smooth)["speedup"])
                    vals.append(pair_stats(y, x, window, a.smooth)["speedup"])
            if len(vals) < 2:
                continue
            bd = band(vals)
            null[f"{cap}/{metric}"] = bd
            v = np.asarray(vals)
            print(f"   {cap} {metric}: n={bd['n']} pairs  mean {bd['mean']:.4f}  "
                  f"sd {bd['sd']:.4f}  range [{v.min():.3f}, {v.max():.3f}]")
            key = f"{cap}/{metric}"
            if key in summary:
                obs = summary[key]["speedup"]["mean"]
                z = (obs - 1.0) / bd["sd"] if bd["sd"] > 0 else float("nan")
                exceed = float(np.mean(v >= obs))
                summary[key]["null"] = bd
                summary[key]["null_z"] = z
                summary[key]["null_exceedance"] = exceed
                print(f"      observed MTP speedup {obs:.4f}  =>  {z:+.2f} null sd; "
                      f"{exceed:.0%} of null pairs reach it")

    # the within-arm seed band: how much do same-arm runs differ from each other?
    # this is the honest noise floor for the vertical-gap statistic.
    print("\n== within-arm seed spread (sd of smoothed main_loss across seeds)")
    for cap in caps:
        for arm in ("base", "mtp"):
            seeds = sorted(s for (c, ar, s) in runs if c == cap and ar == arm)
            if len(seeds) < 2:
                continue
            curves = []
            for s in seeds:
                ser = series(runs[(cap, arm, s)], "main_loss")
                curves.append(moving_average(ser["y"], a.smooth))
            n = min(len(c) for c in curves)
            M = np.stack([c[:n] for c in curves])
            st = runs[(cap, arm, seeds[0])]["log"]["step"][:n]
            sel = (st >= lo) & (st <= hi)
            print(f"   {cap} {arm}: n={len(seeds)} "
                  f"mean sd in window {M[:, sel].std(axis=0, ddof=1).mean():.4f}  "
                  f"max sd {M[:, sel].std(axis=0, ddof=1).max():.4f}")

    # WHERE the two arms' training differs, per parameter group, inside the window.
    # decoder_borrowed (blocks 2 and 5) is the only trunk group the MTP head's attention
    # gradient reaches directly; a difference concentrated there is the head's mechanism,
    # and a difference spread evenly over decoder_other as well is the shared
    # embedder/unembed doing it instead. reported as a log-ratio so it is symmetric, and
    # banded over seeds so a one-seed excursion cannot carry it.
    print("\n== per-group telemetry, mtp/base ratio in the window "
          f"({lo}-{hi}), mean over seeds")
    grad_summary = {}
    for cap in caps:
        seeds = sorted({s for (c, _, s) in runs if c == cap})
        rows_g = {}
        for s in seeds:
            b, m = runs.get((cap, "base", s)), runs.get((cap, "mtp", s))
            if not b or not m or not b["grad"] or not m["grad"]:
                continue
            for g in sorted(set(b["grad"]) & set(m["grad"])):
                for metric in ("grad_l2", "grad_share", "snr_mean", "update_l2"):
                    if metric not in b["grad"][g] or metric not in m["grad"][g]:
                        continue
                    sb, vb = b["grad"][g][metric]
                    sm, vm = m["grad"][g][metric]
                    selb = (sb >= lo) & (sb <= hi)
                    selm = (sm >= lo) & (sm <= hi)
                    if not selb.any() or not selm.any():
                        continue
                    xb, xm = vb[selb], vm[selm]
                    n = min(len(xb), len(xm))
                    xb, xm = xb[:n], xm[:n]
                    ok = (xb > 0) & (xm > 0)
                    if ok.sum() < 3:
                        continue
                    rows_g.setdefault((g, metric), []).append(
                        float(np.mean(np.log(xm[ok] / xb[ok]))))
        if not rows_g:
            continue
        print(f"   -- {cap}")
        for (g, metric), vals in sorted(rows_g.items()):
            bd = band(vals)
            ratio = math.exp(bd["mean"])
            # sem of the log-ratio, expressed as a multiplicative band
            sem = bd["sem"] if np.isfinite(bd["sem"]) else 0.0
            flag = "  *" if abs(bd["mean"]) > 2 * sem and sem > 0 else ""
            grad_summary[f"{cap}/{g}/{metric}"] = dict(
                log_ratio=bd["mean"], sem=sem, n=bd["n"], ratio=ratio)
            print(f"      {g:18s} {metric:11s} x{ratio:7.3f}  "
                  f"(log {bd['mean']:+.3f} +/- {sem:.3f}, n={bd['n']}){flag}")

    # wall-clock cost of the head
    # the last logged line carries no step_avg (loader drains it without one) and the
    # first eleven are nan by construction, so this is a nanmedian over the run, not a
    # read of one line.
    print("\n== wall-clock (median of step_avg over each run)")
    wall = {}
    for cap in caps:
        for arm in ("base", "mtp"):
            vals = []
            for k in runs:
                if k[0] != cap or k[1] != arm:
                    continue
                sa = runs[k]["log"].get("step_avg")
                if sa is None:
                    continue
                sa = sa[np.isfinite(sa)]
                if sa.size:
                    vals.append(float(np.median(sa)))
            if vals:
                wall[f"{cap}/{arm}"] = float(np.median(vals))
                print(f"   {cap} {arm}: {np.median(vals):.1f} ms/step (n={len(vals)})")
        b, m = wall.get(f"{cap}/base"), wall.get(f"{cap}/mtp")
        if b and m:
            print(f"   {cap} mtp overhead: {100 * (m / b - 1):+.1f}%")
            # what the speedup has to beat to be worth the wall clock: an
            # early-training speedup of k for a per-step cost of c is only a real
            # time win if k > 1 + c.
            key = f"{cap}/main_loss"
            if key in summary:
                need = m / b
                got = summary[key]["speedup"]["mean"]
                print(f"   {cap} WALL-CLOCK-ADJUSTED: speedup {got:.3f} vs "
                      f"break-even {need:.3f} -> "
                      f"{'net win' if got > need else 'net LOSS'} in time-to-loss")

    # how much of the apparent advantage is the co-trained tokenizer rather than the
    # trunk. stated as a fraction so it is not buried in two speedup numbers.
    print("\n== moving-target attribution")
    for cap in caps:
        a_main = summary.get(f"{cap}/main_loss")
        a_exc = summary.get(f"{cap}/excess_ce")
        if not a_main or not a_exc:
            continue
        num = a_main["speedup"]["mean"] - 1.0
        den = a_exc["speedup"]["mean"] - 1.0
        if abs(num) < 1e-9:
            continue
        print(f"   {cap}: {100 * (1 - den / num):.0f}% of the raw speedup disappears "
              f"once the code stream's marginal entropy is subtracted "
              f"({a_main['speedup']['mean']:.3f} -> {a_exc['speedup']['mean']:.3f})")

    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {a.csv}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(dict(window=window, smooth=a.smooth, summary=summary,
                           grad_groups=grad_summary, rows=rows), f, indent=2)
        print(f"wrote {a.json}")
    if a.figures:
        for p in write_figures(runs, caps, window, a.smooth, a.figures):
            print(f"wrote {p}")


if __name__ == "__main__":
    main()

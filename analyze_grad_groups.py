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
#   uv run python analyze_grad_groups.py a.jsonl b.jsonl --figures figures/
#
# --figures writes PNG FILES TO DISK and nothing else: no html, no browser, no window.
# matplotlib with the Agg backend, deterministic output (no timestamp anywhere in the
# image or its metadata) so re-running does not produce a spurious diff.

import argparse
import csv
import math
import os
import sys

from mtp_instrumentation import (load_jsonl, load_run, GROUP_ORDER, ROW_METRICS,
                                 ROW_STATS, ROW_MAX, ROW_MIN, ROW_N, ROW_STARVED,
                                 ROW_SPREAD_UNBOUNDED, ROW_STARVED_FRACTION)

METRICS = ("grad_l2", "grad_share", "exp_avg_l2", "exp_avg_sq_l2", "update_l2", "snr_mean",
           # the four opt-in families (mtp_instrumentation.py); absent from a run that did
           # not enable them, which every reader here treats as "no series", not as zero.
           "drift_l2", "drift_rel",
           "grad_cos_main_mtp", "grad_ratio_mtp_main", "grad_main_l2", "grad_mtp_l2",
           "exp_avg_abs_p50", "exp_avg_abs_p90", "exp_avg_abs_p99",
           "exp_avg_sq_p50", "exp_avg_sq_p90", "exp_avg_sq_p99",
           "eff_step", "param_l2", "lr_mean",
           # structural rather than magnitude: mean ||A||_F^2/||A||_2^2 over the group's 2D
           # weights. the PER-TENSOR values, the full histograms and the direction sketches
           # live in the sidecar <run>_arrays.npz (mtp_instrumentation.load_run) -- this
           # script reads only the JSONL rollup.
           "stable_rank_update", "stable_rank_drift",
           # the ROW family: not elementwise, and therefore the only columns here that can
           # see a starved-neuron population. row_spread_* is a max/min ratio and
           # row_starved_* a fraction, both per group, both summarizing the per-TENSOR
           # arrays in <run>_arrays.npz (--rows reads those directly).
           *ROW_METRICS)

# the NOISE-SCALE family is deliberately NOT in METRICS. |G|^2 and tr(Sigma) are unbiased
# per-step estimates formed by SUBTRACTING two noisy squared norms, so either can come out
# negative on a single step -- a geometric mean over them would silently drop exactly the
# steps where the estimator is working hardest, and a mean of the per-step ratios is a
# biased estimate of the noise scale (E[x/y] >= E[x]/E[y]; the paper says so in a
# footnote). the ratio of the time-averaged numerator and denominator is the estimator the
# paper prescribes, and it gets its own section below.
NOISE_METRICS = ("noise_g2", "noise_tr_sigma", "noise_grad_sq_micro",
                 "noise_grad_sq_full", "noise_b_simple")

# ---------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------
#
# FORM. every figure is the same small-multiple: one panel per parameter group, with
# decoder_borrowed and decoder_other given the whole top row at ~1.5x the height of the
# rest and a SHARED y axis. that pairing IS the experiment -- MTP gradient reaches the
# trunk's attention only through the borrowed blocks -- and a reader must not have to
# hunt for it or mentally rescale one panel against the other. the remaining four groups
# are context, drawn smaller underneath.
#
# COLOR. two categorical series and no more: baseline (slot 1, blue) and treatment
# (slot 2, orange), assigned to the RUN, never to rank, so a metric one run lacks does
# not repaint the other. validated with the skill's checker in both modes:
#   light #2a78d6/#eb6834 -- adjacent CVD dE 24.7, normal-vision 33.6, contrast >= 3:1
#   dark  #3987e5/#d95926 -- adjacent CVD dE 26.8, normal-vision 31.8, contrast >= 3:1
# all six checks PASS in both. identity is never carried by color alone: the legend is
# always present and the emphasized panel direct-labels each line at its endpoint.
#
# NO DUAL AXES anywhere. where two quantities of different scale belong in one story
# (drift absolute vs relative, cosine vs magnitude ratio) they are separate figures.

THEMES = {
    "light": dict(surface="#fcfcfb", page="#f9f9f7", ink="#0b0b0b", ink2="#52514e",
                  muted="#898781", grid="#e1e0d9", axis="#c3c2b7",
                  series=("#2a78d6", "#eb6834")),
    "dark": dict(surface="#1a1a19", page="#0d0d0d", ink="#ffffff", ink2="#c3c2b7",
                 muted="#898781", grid="#2c2c2a", axis="#383835",
                 series=("#3987e5", "#d95926")),
}

TOP_ROW = ("decoder_borrowed", "decoder_other")
BOTTOM_ROW = tuple(g for g in GROUP_ORDER if g not in TOP_ROW)

PANEL_NOTE = {
    "decoder_borrowed": "the borrowed blocks -- the only trunk blocks the MTP head's\n"
                        "attention gradient reaches directly",
    "decoder_other": "the control -- same architecture, no borrow",
}

# metric -> (figure basename, title, subtitle, y label, log?)
FIGURES = (
    ("01_grad_l2", ("grad_l2",), "gradient L2 per parameter group",
     "how much gradient each part of the model receives", "||grad||", True),
    ("02_grad_share", ("grad_share",), "share of the total gradient norm",
     "where the gradient goes, normalized -- shares are an L2 partition and sum in "
     "quadrature to 1", "share of ||grad||", False),
    ("03_drift_abs", ("drift_l2",), "parameter drift from initialization",
     "||theta_t - theta_0||: how far each group has actually MOVED. a large gradient "
     "that keeps reversing moves nothing", "||theta_t - theta_0||", True),
    ("04_drift_rel", ("drift_rel",), "relative parameter drift",
     "||theta_t - theta_0|| / ||theta_0||: drift in units of the group's own scale, so "
     "groups of different size are comparable", "drift / ||theta_0||", True),
    ("05_alignment", ("grad_cos_main_mtp",), "cos(grad_main, grad_mtp) per group",
     "above zero the auxiliary task pulls WITH the main objective, below it they fight. "
     "only the MTP arm has this column", "cosine", False),
    ("06_alignment_ratio", ("grad_ratio_mtp_main",), "||grad_mtp|| / ||grad_main||",
     "how large the auxiliary gradient is beside the main one. points where "
     "||grad_main|| is exactly 0 (the head itself) are dropped, not plotted as "
     "infinity", "ratio", True),
    ("07_mv_quantiles", ("exp_avg_abs_p50", "exp_avg_abs_p90", "exp_avg_abs_p99"),
     "|exp_avg| distribution per group (p50 / p90 / p99)",
     "band = p50..p99, line = p90. a norm collapses exactly this: whether MTP changes "
     "WHICH parameters adapt, not how much in aggregate", "|exp_avg|", True),
    ("08_eff_step", ("eff_step",), "effective step size  lr * ||update|| / ||theta||",
     "the fraction of itself each group moves per step, with the lr read from the "
     "owning param_group", "lr*||u||/||theta||", True),
)


def _mpl(theme):
    import matplotlib
    matplotlib.use("Agg")          # file writer, never a window
    import matplotlib.pyplot as plt
    t = THEMES[theme]
    plt.rcParams.update({
        "figure.facecolor": t["page"], "axes.facecolor": t["surface"],
        "savefig.facecolor": t["page"],
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "text.color": t["ink"], "axes.labelcolor": t["ink2"],
        "xtick.color": t["muted"], "ytick.color": t["muted"],
        "axes.edgecolor": t["axis"], "axes.linewidth": 0.8,
        "grid.color": t["grid"], "grid.linewidth": 0.8, "grid.linestyle": "-",
        "legend.frameon": False, "figure.dpi": 130,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    return plt, t


def _clean(ax, t):
    ax.grid(True, axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.margins(x=0.03)
    ax.tick_params(length=3, labelsize=7)


def _compact_log_ticks(ax):
    """matplotlib's default log ticks put `6 x 10^-2` on every panel, which is four
    glyphs of chrome per tick on a chart whose subject is a shape, not a value. one
    decade of 1/2/5 steps, formatted plainly."""
    from matplotlib import ticker
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, subs=(1.0, 2.0, 5.0),
                                                 numticks=8))
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.3g}"))


def _dead_panel(ax, t, msg):
    """a group neither run recorded. an EMPTY AXES is a lie shaped like a chart -- strip
    it to a note instead."""
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_facecolor("none")
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=7, color=t["muted"],
            transform=ax.transAxes)


UNDEFINED_WITHOUT_MAIN = ("grad_cos_main_mtp", "grad_ratio_mtp_main")


def _series(steps, group, metric):
    """(steps, values, n_dropped). both alignment columns are UNDEFINED where the main
    gradient is exactly zero -- mtp_head, which the main CE never reaches: the cosine is
    0/0 (emitted as an eps-guarded 0.0) and the ratio is 1/EPS garbage. neither is a
    measurement, so both are dropped rather than drawn as a flat zero line or a spike to
    5e6, and the panel says why."""
    xs, ys, dropped = [], [], 0
    for rec in steps:
        e = rec.get("groups", {}).get(group)
        if e is None or metric not in e:
            continue
        v = e[metric]
        if v is None or not math.isfinite(v):
            continue
        if metric in UNDEFINED_WITHOUT_MAIN and e.get("grad_main_l2", 1.0) == 0.0:
            dropped += 1
            continue
        xs.append(rec["step"]); ys.append(v)
    return xs, ys, dropped


def _panels(fig, plt):
    # the bottom row is one panel per non-decoder group, so its width is len(BOTTOM_ROW)
    # rather than the 4 it happened to be when GROUP_ORDER had six entries -- adding a
    # seventh (srvq_codec) walked straight off the end of a hardcoded gridspec. laid out
    # in HALF columns so the two decoder panels can each span exactly half the figure
    # whatever that number is; at len(BOTTOM_ROW) == 4 the geometry is unchanged.
    n = len(BOTTOM_ROW)
    gs = fig.add_gridspec(2, 2 * n, height_ratios=[1.6, 1.0], hspace=0.55, wspace=0.34,
                          left=0.075, right=0.985, top=0.775, bottom=0.10)
    axes = {"decoder_borrowed": fig.add_subplot(gs[0, 0:n])}
    axes["decoder_other"] = fig.add_subplot(gs[0, n:2 * n], sharey=axes["decoder_borrowed"])
    for i, g in enumerate(BOTTOM_ROW):
        axes[g] = fig.add_subplot(gs[1, 2 * i:2 * i + 2])
    return axes


def _draw_metric(ax, runs, group, metrics, t, log, emphasized):
    """one panel. `runs` is [(label, steps, color)]; `metrics` is 1 metric (a line) or 3
    (a p50..p99 band with the p90 as the line)."""
    drew, notes, dropped = False, [], 0
    positives, ends = [], []
    for label, steps, color in runs:
        if len(metrics) == 3:
            lo = _series(steps, group, metrics[0])
            mid = _series(steps, group, metrics[1])
            hi = _series(steps, group, metrics[2])
            if not mid[0]:
                notes.append(label)
                continue
            ax.fill_between(lo[0], lo[1], hi[1], color=color, alpha=0.16, linewidth=0)
            ax.plot(mid[0], mid[1], color=color, linewidth=2.0, solid_capstyle="round")
            xs, ys = mid[0], mid[1]
            positives += [v for v in lo[1] + hi[1] if v > 0]
        else:
            xs, ys, drop = _series(steps, group, metrics[0])
            dropped += drop
            if not xs:
                notes.append(label)
                continue
            ax.plot(xs, ys, color=color, linewidth=2.0, solid_capstyle="round")
            positives += [v for v in ys if v > 0]
        drew = True
        ends.append((label, color, xs[-1], ys[-1]))
    if not drew:
        return False, notes, dropped
    # log only where it earns its keep. under one decade of span, matplotlib falls back to
    # labelling the 1..9 subdivisions and the panel grows nine tick labels where the
    # linear scale needs four -- and a log axis over 0.18..0.26 is not telling anyone
    # anything a linear one does not.
    if log and positives and min(positives) > 0 and max(positives) / min(positives) >= 10:
        ax.set_yscale("log")
        _compact_log_ticks(ax)
    if emphasized:
        # selective direct labels -- the endpoint of each line, in the EMPHASIZED panel
        # only, never a number on every point. a colored dot carries identity; the text
        # stays in ink, so nobody has to resolve a color to read a word. the higher line's
        # label goes above and the lower one's below, so two endpoints that finish close
        # together cannot overlap.
        order = sorted(ends, key=lambda e: e[3])
        for i, (label, color, x, y) in enumerate(order):
            dy = 11 if i == len(order) - 1 else -15
            ax.plot([x], [y], marker="o", markersize=5, color=color,
                    markeredgecolor=t["surface"], markeredgewidth=2, zorder=5)
            ax.annotate(label, (x, y), textcoords="offset points", xytext=(0, dy),
                        fontsize=7.5, color=t["ink2"], va="center", ha="right",
                        annotation_clip=False)
    return True, notes, dropped


def write_figures(baseline, treatment, outdir, theme="light", labels=("baseline", "MTP")):
    """every figure this module can draw, as PNG files. returns the paths written.

    a metric neither run recorded is SKIPPED (no file), and a metric only one run
    recorded -- alignment, and every mtp_head series in a baseline that has no head --
    draws the run that has it and says so in the panel. neither case raises and neither
    draws an empty axes."""
    plt, t = _mpl(theme)
    hb, sb = load_jsonl(baseline)
    ht, st = load_jsonl(treatment)
    os.makedirs(outdir, exist_ok=True)
    runs = [(labels[0], sb, t["series"][0]), (labels[1], st, t["series"][1])]
    written = []
    for name, metrics, title, subtitle, ylabel, log in FIGURES:
        present = any(m in e for _, steps, _ in runs for r in steps
                      for e in r.get("groups", {}).values() for m in metrics)
        if not present:
            continue
        fig = plt.figure(figsize=(11.5, 6.4))
        axes = _panels(fig, plt)
        any_panel, drew_runs, panel_notes = False, set(), {}
        for g in GROUP_ORDER:
            ax = axes[g]
            emph = (g == "decoder_borrowed")
            drew, notes, dropped = _draw_metric(ax, runs, g, metrics, t, log, emph)
            if not drew:
                _dead_panel(ax, t, f"{g}\n"
                            + ("undefined here: ||grad_main|| is exactly 0"
                               if dropped else "not recorded by either run"))
                continue
            any_panel = True
            panel_notes[g] = notes
            # a run counts as drawn for the legend if it appears in ANY panel: the base
            # arm has no mtp_head group, and that must not delete it from the legend of a
            # figure whose other five panels are half its.
            drew_runs.update(lab for lab, _, _ in runs if lab not in notes)
            _clean(ax, t)
            head = 10 if g in TOP_ROW else 8
            ax.set_title(g, fontsize=head, color=t["ink"] if emph else t["ink2"],
                         fontweight="bold" if emph else "normal", loc="left",
                         pad=26 if g in PANEL_NOTE else 8)
            if g in PANEL_NOTE:
                ax.text(0, 1.02, PANEL_NOTE[g], transform=ax.transAxes, fontsize=7,
                        color=t["muted"], va="bottom", ha="left")
            if metrics[0] == "grad_cos_main_mtp":
                ax.axhline(0.0, color=t["axis"], linewidth=0.8, zorder=1)
            if g in ("decoder_borrowed", BOTTOM_ROW[0]):
                ax.set_ylabel(ylabel, fontsize=8)
            if g in BOTTOM_ROW:
                ax.set_xlabel("step", fontsize=7.5)
        if not any_panel:
            plt.close(fig)
            continue
        # a run missing from EVERY panel is one fact about the figure, not six about its
        # panels: say it once, under the subtitle. a run missing from only some panels
        # (the base arm has no mtp_head) is said in those panels, where it is news.
        everywhere = [lab for lab, _, _ in runs
                      if panel_notes and all(lab in n for n in panel_notes.values())]
        for g, notes in panel_notes.items():
            local = [n for n in notes if n not in everywhere]
            if local:
                axes[g].text(0.5, 0.05, " / ".join(local) + ": no series here",
                             transform=axes[g].transAxes, fontsize=6.5,
                             color=t["muted"], ha="center")
        fig.text(0.075, 0.955, title, fontsize=13.5, color=t["ink"], fontweight="bold",
                 va="top")
        if everywhere:
            fig.text(0.075, 0.888, " / ".join(everywhere) + ": this run does not record "
                     "these columns at all -- one series is the whole figure",
                     fontsize=8, color=t["muted"], va="top")
        fig.text(0.075, 0.913, subtitle, fontsize=8.5, color=t["ink2"], va="top",
                 wrap=True)
        # provenance, on the image, because a figure that does not say what it is made of
        # gets read as the real result. no date in it -- see the metadata note below.
        fig.text(0.075, 0.022,
                 f"source  {hb.get('run')}  ({os.path.basename(baseline)})   vs   "
                 f"{ht.get('run')}  ({os.path.basename(treatment)})"
                 f"   |   borrow_layers {ht.get('borrow_layers')}",
                 fontsize=6.5, color=t["muted"], va="bottom")
        drawn = [(lab, col) for lab, steps, col in runs if lab in drew_runs]
        if len(drawn) >= 2:
            handles = [plt.Line2D([], [], color=c, linewidth=2.4, label=l)
                       for l, c in drawn]
            fig.legend(handles=handles, loc="upper right", ncol=2, fontsize=8.5,
                       labelcolor=t["ink2"], bbox_to_anchor=(0.985, 0.985))
        path = os.path.join(outdir, f"{name}.png" if theme == "light"
                            else f"{name}.{theme}.png")
        # metadata pinned: matplotlib would otherwise stamp its own version string, and
        # nothing here may carry a date, or every regeneration is a diff.
        fig.savefig(path, metadata={"Software": "analyze_grad_groups.py"})
        plt.close(fig)
        written.append(path)
    return written


def series(steps, group, metric):
    out = {}
    for rec in steps:
        e = rec.get("groups", {}).get(group)
        if e is not None and metric in e:
            out[rec["step"]] = e[metric]
    return out


def noise_report(hb, sb, ht, st, common, labels):
    """critical batch size per group, the way McCandlish et al. 2018 prescribe it.

    B_simple = tr(Sigma) / |G|^2, formed as the ratio of the TIME AVERAGES of the two
    unbiased per-step estimates and not as any average of the per-step ratios. the
    per-step |G|^2 is a difference of two noisy squared norms and goes negative when the
    two batch sizes disagree by less than their own noise; that is the estimator working
    correctly, and it is reported as a diagnostic rather than filtered away.

    THE COMPARISON THIS EXISTS FOR: two architectural variants at the same compute have
    different critical batch sizes, so the batch size that is right for one is wrong for
    the other. this table is what says by how much and where."""
    print("=== gradient noise scale  (McCandlish et al. 2018, arXiv:1812.06162) ===")
    for h, lab in ((hb, labels[0]), (ht, labels[1])):
        a = (h or {}).get("arrays", {})
        if "noise_micro_batch_size" in a:
            print(f"  {lab}: B_small {a['noise_micro_batch_size']} x "
                  f"{a['noise_microbatches']} micro-steps = B_big "
                  f"{a['noise_big_batch_size']} sequences")
    rows = []
    tot = {0: [0.0, 0.0], 1: [0.0, 0.0]}
    print(f"{'group':<20} {'B_simple ' + labels[0][:6]:>16} "
          f"{'B_simple ' + labels[1][:6]:>16} {'ratio':>8} {'neg |G|^2':>12}")
    for g in GROUP_ORDER:
        cells, negs = [], []
        for steps in (sb, st):
            g2 = series(steps, g, "noise_g2")
            ts = series(steps, g, "noise_tr_sigma")
            pairs = [(g2[s], ts[s]) for s in common if s in g2 and s in ts]
            if not pairs:
                cells.append(None)
                negs.append(None)
                continue
            mg = sum(p[0] for p in pairs) / len(pairs)
            mt = sum(p[1] for p in pairs) / len(pairs)
            cells.append(mt / mg if mg > 0 else float("nan"))
            negs.append(sum(1 for p in pairs if p[0] <= 0) / len(pairs))
            tot[len(cells) - 1][0] += mg
            tot[len(cells) - 1][1] += mt
        if cells[0] is None and cells[1] is None:
            continue
        b, t = cells
        ratio = (t / b) if (b and t and b > 0) else float("nan")
        neg = "/".join("-" if n is None else f"{n:.0%}" for n in negs)
        print(f"{g:<20} {_fmt(b):>16} {_fmt(t):>16} {ratio:>8.3f} {neg:>12}")
        rows.append({"metric": "noise_b_simple", "group": g, "baseline": b,
                     "treatment": t, "ratio": ratio})
    # the whole-model number is the ratio of the SUMS, because |G|^2 and tr(Sigma) are
    # both additive over the group partition. it is NOT the mean of the column above.
    whole = []
    for i in (0, 1):
        whole.append(tot[i][1] / tot[i][0] if tot[i][0] > 0 else float("nan"))
    print(f"{'WHOLE MODEL':<20} {_fmt(whole[0]):>16} {_fmt(whole[1]):>16} "
          f"{(whole[1] / whole[0] if whole[0] else float('nan')):>8.3f}")
    print("  B_simple is in SEQUENCES and is the ratio of time-averaged tr(Sigma) and\n"
          "  |G|^2 over the common steps; a large 'neg |G|^2' column means the two batch\n"
          "  sizes are too close together at that point in training for this estimator\n"
          "  and the average is carrying it. B_simple assumes H is a multiple of the\n"
          "  identity; B_noise = tr(H Sigma)/(G'HG) is NOT computed -- see the module\n"
          "  header in mtp_instrumentation.py for why it cannot be, from what a trainer\n"
          "  that keeps no graph past its backward already has.\n")
    return rows


def _fmt(v):
    if v is None:
        return "-"
    if v != v:
        return "nan"
    return f"{v:,.1f}" if abs(v) < 1e7 else f"{v:.3g}"


def _spread(v):
    """a max/min row ratio, printed so the unbounded case reads as a fact and not as a
    36-digit number: a zero row (an untouched neuron, or a zero-init tensor that has not
    moved yet) makes the ratio infinite and that is worth seeing as a word."""
    if v >= ROW_SPREAD_UNBOUNDED:
        return "unbounded"
    return f"{v:,.1f}" if v < 1e6 else f"{v:.3e}"


def rows_report(baseline, treatment, labels, top=12):
    """the PER-TENSOR row structure, from the sidecar arrays, diffed between two runs.

    the JSONL carries a group summary; this reads the primary record. it is the table that
    answers "which layer's neurons died", which is a question about a tensor and not about
    a group, and the ordering is by the ratio between the arms so that the biggest
    disagreement is the first line rather than the deepest layer."""
    out = []
    runs = {}
    for path, lab in ((baseline, labels[0]), (treatment, labels[1])):
        h, s, arr = load_run(path)
        if "row_acc" not in arr:
            print(f"(no row arrays in {os.path.basename(path)}: run it with "
                  f"instrument_rows to get them)\n")
            return out
        runs[lab] = (h, arr)
    names = {lab: list(arr["tensor_names"]) for lab, (_, arr) in runs.items()}
    shared = [n for n in names[labels[0]] if n in set(names[labels[1]])]
    if not shared:
        print("the two runs share no tensor names -- different architectures?\n")
        return out
    for stat in ROW_STATS:
        j = ROW_STATS.index(stat)
        lines = []
        for n in shared:
            cell = []
            for lab in labels:
                _, arr = runs[lab]
                t = names[lab].index(n)
                a = arr["row_acc"][-1, t, j]
                if a[ROW_N] <= 0:
                    cell.append(None)
                    continue
                spread = (ROW_SPREAD_UNBOUNDED if a[ROW_MIN] <= 0
                          else float(a[ROW_MAX] / a[ROW_MIN]))
                cell.append((spread, float(a[ROW_STARVED] / a[ROW_N]), int(a[ROW_N])))
            if cell[0] is None or cell[1] is None:
                continue
            lines.append((n, cell[0], cell[1]))
        if not lines:
            continue
        lines.sort(key=lambda r: -(max(r[1][0], r[2][0]) / max(min(r[1][0], r[2][0]), 1e-9)))
        print(f"=== row structure of `{stat}`, last common record, worst {top} tensors ===")
        print(f"{'tensor':<46}{'rows':>7}{'  max/min ' + labels[0][:8]:>20}"
              f"{'  max/min ' + labels[1][:8]:>20}{'  starved b/t':>16}")
        for n, b, t in lines[:top]:
            print(f"{n[-46:]:<46}{b[2]:>7}{_spread(b[0]):>20}{_spread(t[0]):>20}"
                  f"{b[1]:>8.4f}{t[1]:>8.4f}")
            out.append({"metric": f"row_spread_{stat}", "group": n, "baseline": b[0],
                        "treatment": t[0], "ratio": t[0] / b[0] if b[0] else float("nan")})
        print(f"  (max/min is over rows of one tensor; 'starved' is the exact fraction "
              f"below {ROW_STARVED_FRACTION} x the tensor's RMS row norm.\n"
              f"   'unbounded' means the tensor has an exactly-zero row -- an untouched "
              f"neuron, or a zero-init weight that has not moved yet.)\n")
    return out


def geomean(xs):
    import math
    xs = [x for x in xs if x > 0]
    if not xs:
        return float("nan")
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


# ---------------------------------------------------------------------------------
# TAU: the position-resolved per-slot field (mtp_instrumentation.TauProbe)
# ---------------------------------------------------------------------------------
#
# WHAT CONFIRMS AND WHAT FALSIFIES, in code rather than in a paragraph. the hypothesis is
#
#     later anchors in a rollout have better tau, because a later anchor's residual
#     stream has accumulated more self-coordination through the attention projections.
#
# CONFIRMING requires all three of:
#   (a) slope_k < 0 for CE (or > 0 for accuracy): prediction quality improves with the
#       anchor's position;
#   (b) d(slope)/d(tau) < 0 for CE: the improvement is LARGER for distant slots. this is
#       the load-bearing one. a mechanism that accumulates coordination in the residual
#       stream must help a far prediction more than an adjacent one;
#   (c) the trunk's own main-CE slope over the same bins does not reproduce it.
#
# FALSIFYING is any of: slope_k ~ 0; slope_k the same at every k (that is "later positions
# are easier", which is true of the NEXT token too and is not the claim); or a main-CE
# slope of the same relative size (the data, not the mechanism).
#
# every number below is computed PER RECORD (one eval batch = one record = one independent
# draw of sequences) and then averaged, so the standard error is over records and the
# sensitivity statement is a real one: an effect smaller than 2 s.e. is an effect this run
# could not have resolved, and that is printed whether or not anything was found.

TAU_POP_READ = "common"     # the population a CROSS-TAU slope may be read off; see below


def _tau_wls_slope(x, y, w):
    """weighted least-squares slope of y on x. NaN cells carry weight 0 and are dropped;
    a fit with fewer than 3 live points is NaN rather than a number."""
    import numpy as np
    ok = np.isfinite(y) & np.isfinite(w) & (w > 0)
    if ok.sum() < 3:
        return float("nan")
    x, y, w = x[ok], y[ok], w[ok]
    sw = w.sum()
    mx, my = (w * x).sum() / sw, (w * y).sum() / sw
    den = (w * (x - mx) ** 2).sum()
    if den <= 0:
        return float("nan")
    return float((w * (x - mx) * (y - my)).sum() / den)


def _tau_contrast(field, n, live, frac=3):
    """LATE minus EARLY, pooled over the first and last third of the live bins.

    a WLS slope summarizes a curve as a line, and there is no reason for the curve to be
    one: a per-position CE profile can fall steeply over the first part of a row, flatten,
    and turn back up at the end-of-sequence token, and a line fit through that reports a
    number that is arithmetic rather than a description. the early/late contrast makes no
    linearity assumption at all -- it is two pooled means -- so it is the number to
    believe when the two disagree, and the disagreement itself is worth seeing."""
    import numpy as np
    idx = np.nonzero(live)[0]
    if idx.size < 2 * frac:
        return np.nan
    cut = max(1, idx.size // frac)
    early, late = idx[:cut], idx[-cut:]
    def pooled(bins):
        num = np.nansum(np.where(n[bins] > 0, field[bins] * n[bins], 0.0), axis=0)
        den = np.nansum(np.where(n[bins] > 0, n[bins], 0.0), axis=0)
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)
    return pooled(late) - pooled(early)


def _tau_series(path, label_name="position"):
    """per-record slopes and levels for one arm's tau npz.

    returns a dict with, per population and per slot, the per-record WLS slope of the
    cell mean against the bin's centre position (in tokens), plus the pooled level. the
    trunk control is the same fit over `main_ce`."""
    import numpy as np
    import mtp_instrumentation as mi
    d = mi.load_tau(path)
    lab = d["labels"][label_name]
    raw = d["raw"]
    nb = lab["n_bins"]
    seq_len = int(raw["seq_len"])
    # bin CENTRES in the label's own units. for the position labeling that is tokens
    # (fixed width seq_len/nb); for any other labeling a bin IS one label value, so the
    # centre is the value itself and a "slope" is per unit of that label.
    centres = ((np.arange(nb) + 0.5) * (seq_len / nb) if label_name == "position"
               else np.arange(nb).astype(float))
    pops = [str(x) for x in raw["populations"]]
    K = int(raw["depth"])
    R = lab["mtp_ce"].shape[0]

    out = {"path": path, "n_records": R, "n_bins": nb, "seq_len": seq_len,
           "all_labels": list(d["labels"]),
           "depth": K, "centres": centres, "pops": pops,
           "ckpt_step": int(raw["meta_ckpt_step"][0]) if "meta_ckpt_step" in raw else None}
    for pi, pop in enumerate(pops):
        for quant in ("ce", "acc"):
            key = "mtp_ce" if quant == "ce" else "mtp_acc"
            field, n = lab[key][:, pi], lab["mtp_n"][:, pi]      # [R, nb, K]
            sl = np.full((R, K), np.nan)
            for r in range(R):
                for k in range(K):
                    sl[r, k] = _tau_wls_slope(centres, field[r, :, k], n[r, :, k])
            out[f"mtp_{quant}_slope_{pop}"] = sl
            live = (np.nansum(n, axis=(0, 2)) > 0)
            out[f"mtp_{quant}_contrast_{pop}"] = np.array(
                [_tau_contrast(field[r], n[r], live) for r in range(R)])
            with np.errstate(invalid="ignore"):
                num = np.nansum(np.where(n > 0, field * n, 0.0), axis=(0, 1))
                den = np.nansum(np.where(n > 0, n, 0.0), axis=(0, 1))
                out[f"mtp_{quant}_level_{pop}"] = np.where(den > 0, num / np.maximum(den, 1), np.nan)
            out[f"mtp_n_{pop}"] = n
            out[f"mtp_{quant}_field_{pop}"] = field
    for quant, key in (("ce", "main_ce"), ("acc", "main_acc")):
        field, n = lab[key], lab["main_n"]                        # [R, nb]
        sl = np.array([_tau_wls_slope(centres, field[r], n[r]) for r in range(R)])
        out[f"main_{quant}_slope"] = sl
        mlive = (np.nansum(n, axis=0) > 0)
        out[f"main_{quant}_contrast"] = np.array(
            [_tau_contrast(field[r][:, None], n[r][:, None], mlive)[0] for r in range(R)])
        num = np.nansum(np.where(n > 0, field * n, 0.0))
        den = np.nansum(np.where(n > 0, n, 0.0))
        out[f"main_{quant}_level"] = num / den if den > 0 else float("nan")
        out[f"main_{quant}_field"] = field
    out["main_n"] = lab["main_n"]
    return out


def _mean_se(x, axis=0):
    import numpy as np
    m = np.nanmean(x, axis=axis)
    n = np.sum(np.isfinite(x), axis=axis)
    sd = np.nanstd(x, axis=axis, ddof=1)
    return m, sd / np.sqrt(np.maximum(n, 1))


def _tau_print_field(s, pop):
    """the pooled [n_bins, K] field itself, alongside the trunk control on the same bins.
    slopes are a summary; a reader who wants to see whether the shape is a line, a step or
    a tail artifact needs the cells."""
    import numpy as np
    n = s[f"mtp_n_{pop}"]
    f = s[f"mtp_ce_field_{pop}"]
    num = np.nansum(np.where(n > 0, f * n, 0.0), axis=0)
    den = np.nansum(np.where(n > 0, n, 0.0), axis=0)
    with np.errstate(invalid="ignore"):
        cell = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    mn = s["main_n"]
    mnum = np.nansum(np.where(mn > 0, s["main_ce_field"] * mn, 0.0), axis=0)
    mden = np.nansum(np.where(mn > 0, mn, 0.0), axis=0)
    with np.errstate(invalid="ignore"):
        mcell = np.where(mden > 0, mnum / np.maximum(mden, 1), np.nan)
    K = s["depth"]
    print(f"  [field:{pop}] pooled mean CE per (position bin, tau). '.' = no valid cell.")
    print("    " + f"{'bin':>4} {'centre':>7} " + " ".join(f"{'k='+str(k+1):>9}" for k in range(K))
          + f" {'main':>9} {'n(k=1)':>9}")
    for b in range(cell.shape[0]):
        cells = " ".join(("        ." if not np.isfinite(cell[b, k]) else f"{cell[b,k]:>9.4f}")
                         for k in range(K))
        m = "        ." if not np.isfinite(mcell[b]) else f"{mcell[b]:>9.4f}"
        print(f"    {b:>4} {s['centres'][b]:>7.1f} {cells} {m} {den[b,0]:>9.0f}")


def tau_report(paths, labels, label_name="position", show_field=False):
    """print the whole answer for one or two arms. `paths` are tau npz files.

    `label_name` selects the binning axis; the file may carry several. position is always
    there; anything else was supplied by whoever drove the probe (modality of the anchor,
    modality of the target, segment id, distance since the last modality switch, or a
    stream-geometry label that exists to be a confound control for a position slope). the
    available names are printed so a run's axes are discoverable from its own file."""
    import numpy as np
    series = [_tau_series(p, label_name) for p in paths]
    rows = []
    print("=" * 78)
    print("TAU vs ANCHOR POSITION")
    print("=" * 78)
    s0 = series[0]
    print(f"label axis  : {label_name}, {s0['n_bins']} bins"
          + (f" of fixed width {s0['seq_len']/s0['n_bins']:.1f} tokens over "
             f"[0, {s0['seq_len']})" if label_name == "position" else ""))
    print(f"also in file: {', '.join(s0['all_labels'])}  (--tau-label to switch)")
    print(f"records     : " + ", ".join(f"{l}={s['n_records']}" for l, s in zip(labels, series)))
    unit = "100 TOKENS" if label_name == "position" else f"100 {label_name} BINS"
    U = "100tok" if label_name == "position" else "100bin"
    print(f"slopes are d(quantity)/d({label_name}), reported PER {unit}, fit by "
          "weighted\nleast squares against the bin centre with the cell's own valid count "
          "as the weight.\nan empty cell is NaN and carries weight 0; it is never a zero.")
    print(f"population  : {TAU_POP_READ} (anchors all K of whose targets are valid, so "
          f"every slot\n              sees the identical anchor set in every bin -- the "
          f"only population a\n              CROSS-TAU comparison may be read off). "
          f"'slotwise' is printed below it.\n")

    for lbl, s in zip(labels, series):
        if s["ckpt_step"] is not None:
            print(f"--- {lbl} (checkpoint step {s['ckpt_step']}) ---")
        else:
            print(f"--- {lbl} ---")
        for pop in s["pops"]:
            sl = s[f"mtp_ce_slope_{pop}"]
            if not np.isfinite(sl).any():
                print(f"  [{pop}] no MTP cells in this file (an arm with no head)")
                break
            m, se = _mean_se(sl)
            am, ase = _mean_se(s[f"mtp_acc_slope_{pop}"])
            lev = s[f"mtp_ce_level_{pop}"]
            alev = s[f"mtp_acc_level_{pop}"]
            tag = "  <== read this one" if pop == TAU_POP_READ else ""
            print(f"  [{pop}]{tag}")
            print(f"    {'tau=k':>6} {'CE level':>10} {'dCE/'+U:>12} {'+-':>8} "
                  f"{'acc level':>10} {'dacc/'+U:>12} {'+-':>8}")
            for k in range(s["depth"]):
                print(f"    {k+1:>6} {lev[k]:>10.4f} {100*m[k]:>12.5f} {100*se[k]:>8.5f} "
                      f"{alev[k]:>10.4f} {100*am[k]:>12.5f} {100*ase[k]:>8.5f}")
                rows.append({"metric": f"tau_ce_slope_per100[{pop}]", "group": f"k={k+1}",
                             "baseline": float(lev[k]), "treatment": float(100 * m[k]),
                             "ratio": float(100 * se[k])})
            # (b) THE LOAD-BEARING TEST: does the slope steepen with tau?
            # fit slope_k on k PER RECORD, so the error bar is over records and the
            # correlation between slots within a record is carried rather than assumed away.
            kk = np.arange(1, s["depth"] + 1, dtype=float)
            per_rec = np.array([_tau_wls_slope(kk, sl[r], np.ones_like(kk))
                                for r in range(sl.shape[0])])
            dm, dse = _mean_se(per_rec)
            ctr = s[f"mtp_ce_contrast_{pop}"]
            actr = s[f"mtp_acc_contrast_{pop}"]
            cm_, cse_ = _mean_se(ctr)
            am_, ase_ = _mean_se(actr)
            print(f"    -- assumption-free: LATE third minus EARLY third of the live bins --")
            print(f"    {'tau=k':>6} {'dCE':>12} {'+-':>8} {'dacc':>12} {'+-':>8}")
            for k in range(s["depth"]):
                print(f"    {k+1:>6} {cm_[k]:>12.5f} {cse_[k]:>8.5f} "
                      f"{am_[k]:>12.5f} {ase_[k]:>8.5f}")
            cper = np.array([_tau_wls_slope(np.arange(1., s["depth"] + 1), ctr[r],
                                            np.ones(s["depth"]))
                             for r in range(ctr.shape[0])])
            cpm, cpse = _mean_se(cper)
            print(f"    d(late-early CE)/d(tau) = {cpm:+.5f} +- {cpse:.5f} per slot"
                  + ("   <- steepens" if cpm + 2 * cpse < 0 else
                     "   <- flattens" if cpm - 2 * cpse > 0 else "   <- NOT RESOLVED"))
            rows.append({"metric": f"tau_ce_lateminusearly_vs_tau[{pop}]", "group": lbl,
                         "baseline": float(cpm), "treatment": float(cpse),
                         "ratio": float("nan")})
            print(f"    d(dCE/d{label_name})/d(tau) = {100*dm:+.5f} +- {100*dse:.5f} per {U} per slot")
            # a zero error bar is NOT infinite confidence. an untrained model has a
            # zero-init unembed, every logit is equal, every record gives byte-identical
            # numbers and the s.e. is exactly 0 -- which would otherwise let a -0.0
            # effect print as a confirmation. no variance across records means no error
            # estimate, so it means no verdict.
            if not (np.isfinite(dm) and np.isfinite(dse)):
                verdict = "NOT RESOLVED: the fit did not produce a number"
            elif dse <= 0:
                verdict = ("DEGENERATE: every record gave the identical slope and the "
                           "estimator has no variance, so there is no error bar to test "
                           "against (an untrained arm looks exactly like this)")
            elif dm + 2 * dse < 0:
                verdict = "STEEPENS with tau (consistent with the mechanism)"
            elif dm - 2 * dse > 0:
                verdict = "FLATTENS with tau (opposite of the mechanism)"
            else:
                verdict = "NOT RESOLVED: |effect| < 2 s.e."
            print(f"      -> {verdict}")
            print(f"      sensitivity: this run resolves |d(slope)/d(tau)| >= "
                  f"{2*100*dse:.5f} per {U} per slot")
            rows.append({"metric": f"tau_slope_vs_tau_per100[{pop}]", "group": lbl,
                         "baseline": float(100 * dm), "treatment": float(100 * dse),
                         "ratio": float("nan")})
        # (c) THE CONTROL
        cm, cse = _mean_se(s["main_ce_slope"])
        clev = s["main_ce_level"]
        acm, acse = _mean_se(s["main_acc_slope"])
        c_rel, c_rel_se = 1e4 * cm / clev, 1e4 * cse / clev
        print(f"  [control] trunk main CE over the same bins: level {clev:.4f}, "
              f"slope {100*cm:+.5f} +- {100*cse:.5f} /{U} "
              f"= {c_rel:+.4f} +- {c_rel_se:.4f} % of level /{U}")
        print(f"            trunk main accuracy: level {s['main_acc_level']:.4f}, "
              f"slope {100*acm:+.5f} +- {100*acse:.5f} /{U}")
        kcm, kcse = _mean_se(s["main_ce_contrast"])
        kam, kase = _mean_se(s["main_acc_contrast"])
        print(f"            assumption-free late-early: CE {kcm:+.5f} +- {kcse:.5f}, "
              f"acc {kam:+.5f} +- {kase:.5f}")
        rows.append({"metric": "main_ce_lateminusearly", "group": lbl,
                     "baseline": float(kcm), "treatment": float(kcse),
                     "ratio": float("nan")})
        rows.append({"metric": "main_ce_slope_per100", "group": lbl,
                     "baseline": float(clev), "treatment": float(100 * cm),
                     "ratio": float(100 * cse)})
        sl = s.get(f"mtp_ce_slope_{TAU_POP_READ}")
        if sl is not None and np.isfinite(sl).any():
            m, se = _mean_se(sl)
            lev = s[f"mtp_ce_level_{TAU_POP_READ}"]
            # THE CONTROL COMPARISON. CE levels differ between the head and the trunk,
            # so absolute slopes are not comparable; the fraction of a quantity's OWN
            # level that it moves per 100 tokens is. if the MTP number is within error of
            # the trunk number, the MTP slope is the data being easier later, not the
            # head coordinating better later.
            print("  [control comparison] RELATIVE slope, % of that quantity's own level "
                  f"per {U}:")
            print(f"    {'tau=k':>6} {'MTP':>12} {'+-':>8}   trunk main = "
                  f"{c_rel:+.4f} +- {c_rel_se:.4f}")
            for k in range(s["depth"]):
                rel = 1e4 * m[k] / lev[k]
                rse = 1e4 * se[k] / lev[k]
                note = ("  (indistinguishable from the trunk control)"
                        if abs(rel - c_rel) < 2 * float(np.hypot(rse, c_rel_se)) else "")
                print(f"    {k+1:>6} {rel:>12.4f} {rse:>8.4f}{note}")
                rows.append({"metric": "tau_ce_relslope_pct_per100", "group": f"{lbl} k={k+1}",
                             "baseline": float(c_rel), "treatment": float(rel),
                             "ratio": float(rse)})
            if show_field:
                _tau_print_field(s, TAU_POP_READ)
        elif show_field:
            _tau_print_field(s, s["pops"][0])
        print()

    if len(series) == 2:
        print(f"--- file difference ({labels[1]} - {labels[0]}), trunk main CE slope ---")
        a, b = series[0], series[1]
        am_, ase_ = _mean_se(a["main_ce_slope"])
        bm_, bse_ = _mean_se(b["main_ce_slope"])
        d = bm_ - am_
        dse_ = float(np.hypot(ase_, bse_))
        print(f"  {labels[0]} {100*am_:+.5f} +- {100*ase_:.5f} | "
              f"{labels[1]} {100*bm_:+.5f} +- {100*bse_:.5f} | "
              f"difference {100*d:+.5f} +- {100*dse_:.5f} /{U}")
        print(f"  -> the two trunks are {'' if abs(d) > 2*dse_ else 'NOT '}"
              f"measurably different in how their main loss varies with {label_name}; "
              f"this run resolves a difference of {2*100*dse_:.5f} /{U}")
        print()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", nargs="?")
    ap.add_argument("treatment", nargs="?")
    ap.add_argument("--tau-label", default="position",
                    help="which binning axis in the tau file to report (default position; "
                         "the file names the axes it carries and the report prints them)")
    ap.add_argument("--tau-field", action="store_true",
                    help="also print the pooled [position bin, tau] cells themselves, "
                         "not only the slopes fit through them")
    ap.add_argument("--tau", nargs="+", metavar="NPZ", default=None,
                    help="tau npz files written by measure_tau.py (one per arm). reports "
                         "the position-resolved per-slot field, its tau-dependence, the "
                         "trunk main-loss control on the same bins, and the effect size "
                         "this run could have resolved. see the TAU block above.")
    ap.add_argument("--metric", default=None,
                    help=f"one of {METRICS}; default: report all present")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--figures", default=None, metavar="DIR",
                    help="write PNG figures into DIR (matplotlib, files only, no window)")
    ap.add_argument("--theme", default="light", choices=("light", "dark", "both"),
                    help="figure theme; 'dark' writes <name>.dark.png beside the light set")
    ap.add_argument("--rows", action="store_true",
                    help="per-TENSOR row-structure table from the sidecar .npz arrays "
                         "(needs runs recorded with instrument_rows)")
    ap.add_argument("--rows-top", type=int, default=12)
    ap.add_argument("--labels", default="baseline,MTP",
                    help="two comma-separated series labels for the figures")
    a = ap.parse_args()

    if a.tau:
        labels = [x.strip() for x in a.labels.split(",")]
        if len(labels) < len(a.tau):
            labels += [os.path.splitext(os.path.basename(p))[0]
                       for p in a.tau[len(labels):]]
        rows = tau_report(a.tau, labels[:len(a.tau)], label_name=a.tau_label,
                          show_field=a.tau_field)
        if a.csv:
            with open(a.csv, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["metric", "group", "baseline",
                                                   "treatment", "ratio"])
                w.writeheader()
                w.writerows(rows)
            print(f"wrote {a.csv}")
        return

    if not a.baseline or not a.treatment:
        ap.error("two grad_groups.jsonl paths are required unless --tau is given")
    hb, sb = load_jsonl(a.baseline)
    ht, st = load_jsonl(a.treatment)
    if not sb or not st:
        sys.exit("one of the files has no step records")
    common = sorted(set(r["step"] for r in sb) & set(r["step"] for r in st))
    if not common:
        sys.exit("the two runs share no recorded steps -- were they run at the same "
                 "grad_instrument_every?")
    print(f"baseline   : {a.baseline}  run={hb.get('run')} has_mtp={hb.get('has_mtp')} "
          f"fp32_adam={hb.get('fp32_adam')} optimizer={hb.get('optimizer')}")
    print(f"treatment  : {a.treatment}  run={ht.get('run')} has_mtp={ht.get('has_mtp')} "
          f"fp32_adam={ht.get('fp32_adam')} optimizer={ht.get('optimizer')}")
    # the base arm has no mtp head to read borrow_layers off, so unless it was TOLD
    # (instrument_borrow_layers) it has no decoder_borrowed group at all and the two files
    # do not share a partition. that is not a comparison, so say so first and loudly.
    bb, bt = hb.get("borrow_layers"), ht.get("borrow_layers")
    if bb != bt:
        print(f"!! the runs used DIFFERENT borrow_layers: baseline {bb}, treatment {bt}. "
              f"decoder_borrowed/decoder_other do not mean the same thing in the two "
              f"files -- re-run the base arm with instrument_borrow_layers={bt}.")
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

    labels = tuple(x.strip() for x in a.labels.split(","))
    assert len(labels) == 2, "--labels takes exactly two comma-separated names"
    if any("noise_g2" in e for r in sb + st for e in r.get("groups", {}).values()):
        rows += noise_report(hb, sb, ht, st, common, labels)
    if a.rows:
        rows += rows_report(a.baseline, a.treatment, labels, top=a.rows_top)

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

    if a.figures:
        for theme in (("light", "dark") if a.theme == "both" else (a.theme,)):
            for p in write_figures(a.baseline, a.treatment, a.figures, theme=theme,
                                   labels=labels):
                print(f"wrote {p}")


if __name__ == "__main__":
    main()

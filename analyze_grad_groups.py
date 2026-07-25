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

from mtp_instrumentation import load_jsonl, GROUP_ORDER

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
           "stable_rank_update", "stable_rank_drift")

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
    ap.add_argument("--figures", default=None, metavar="DIR",
                    help="write PNG figures into DIR (matplotlib, files only, no window)")
    ap.add_argument("--theme", default="light", choices=("light", "dark", "both"),
                    help="figure theme; 'dark' writes <name>.dark.png beside the light set")
    ap.add_argument("--labels", default="baseline,MTP",
                    help="two comma-separated series labels for the figures")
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
        labels = tuple(x.strip() for x in a.labels.split(","))
        assert len(labels) == 2, "--labels takes exactly two comma-separated names"
        for theme in (("light", "dark") if a.theme == "both" else (a.theme,)):
            for p in write_figures(a.baseline, a.treatment, a.figures, theme=theme,
                                   labels=labels):
                print(f"wrote {p}")


if __name__ == "__main__":
    main()

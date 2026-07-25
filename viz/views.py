"""The views.  RunTelemetry in, Field (or line geometry) out.

Ordering rule, applied everywhere: decoder_borrowed first, decoder_other
immediately under it.  Those two groups ARE the experiment and they belong where
the eye lands.  Note the framing carefully: the MTP gradient reaches the
non-borrowed decoder blocks too, through the residual stream -- the borrowed
blocks are where it arrives DIRECTLY.  So decoder_other is a control, not a
null: a difference there is expected, and the question is its size relative to
the borrowed blocks.
"""

import math
from dataclasses import dataclass

import numpy as np

from . import treemap
from .field import (Field, Norm, diverging_norm, difference, resample_area,
                    sequential_norm)
from .loader import (FOCUS_GROUPS, ROW_HIST_BINS, ROW_HIST_LOG2_HI,
                     ROW_HIST_LOG2_LO)
from .shader import MODE_SEQUENTIAL

# every group, focus first, the rest in the emitter's declared order
def ordered_groups(run):
    rest = [g for g in run.group_order if g not in FOCUS_GROUPS]
    return list(FOCUS_GROUPS) + rest


# ==================================================================================
#  view 1 -- depth x step, one row per TENSOR
# ==================================================================================
def depth_step_field(run, metric, groups=None):
    """[n_tensors, n_steps] for one metric, rows in (focus-first, network) order."""
    groups = list(groups) if groups else ordered_groups(run)
    rows = run.rows_in(groups)
    assert rows, f"no tensors in groups {groups}"
    m = run.metric(metric)[rows]
    return Field(values=m,
                 row_labels=tuple(run.tensor_names[i] for i in rows),
                 row_groups=tuple(run.group_of(i) for i in rows),
                 col_values=run.step,
                 title=f"{run.name} · {metric}", metric=metric)


# ==================================================================================
#  view 4 (the headline) -- the difference triptych
# ==================================================================================
def triptych(a, b, metric, groups=None, dark=1, contour=0):
    """(with, without, with-minus-without) + the two norms that make them readable.

    The two magnitude panels SHARE one sequential norm, so their colours are
    comparable; the difference panel gets its own symmetric diverging norm, so
    that a small signed difference on top of two large magnitudes is still
    visible.  Using one norm for all three would render the difference panel
    uniformly neutral, which is the failure mode this view exists to avoid.
    """
    fa = depth_step_field(a, metric, groups)
    fb = depth_step_field(b, metric, groups)
    fd = difference(fa, fb, title=f"{a.name} - {b.name} · {metric}", metric=metric)
    seq = sequential_norm([fa, fb], dark=dark)
    div = diverging_norm([fd], dark=dark, contour=contour)
    return (fa, fb, fd), seq, div


def group_row_spans(fieldobj):
    """[(group, first_row, last_row)] for drawing separators / labels in the chrome."""
    spans, cur, start = [], None, 0
    for i, g in enumerate(fieldobj.row_groups):
        if g != cur:
            if cur is not None:
                spans.append((cur, start, i - 1))
            cur, start = g, i
    if cur is not None:
        spans.append((cur, start, len(fieldobj.row_groups) - 1))
    return spans


# ==================================================================================
#  view 2 -- distribution over time
# ==================================================================================
def hist_field(run, group, stat):
    """[n_bins, n_steps] normalised density.  Row 0 = the LARGEST magnitude bin,
    so the plot reads like a log-y axis: big values at the top."""
    dens = run.hist_field(group, stat)
    edges = run.hist_bin_edges(stat)
    centres = 0.5 * (edges[:-1] + edges[1:])[::-1]
    return Field(values=dens,
                 row_labels=tuple(f"2^{c:+.0f}" for c in centres),
                 row_groups=tuple(group for _ in centres),
                 col_values=run.step,
                 title=f"{run.name} · {group} · |{stat}|", metric=f"hist:{stat}")


def hist_triptych(a, b, group, stat, dark=1, contour=0):
    fa = hist_field(a, group, stat)
    fb = hist_field(b, group, stat)
    fd = difference(fa, fb, title=f"{a.name} - {b.name} · {group} · |{stat}|",
                    metric=f"hist:{stat}")
    return (fa, fb, fd), sequential_norm([fa, fb], dark=dark), \
        diverging_norm([fd], dark=dark, contour=contour)


# ==================================================================================
#  view 3 -- sketch-space trajectory (LINE GEOMETRY, not a field)
# ==================================================================================
def sketch_basis(k, seed=20260724):
    """A fixed, seeded, orthonormal k -> 2 projection.

    Fixed and seeded, not fitted: if the projection were re-fitted per run the two
    arms would be drawn in different coordinate systems and their apparent
    divergence would be an artifact of the fitting.  The sketch basis itself is
    already seeded from the parameter name upstream, so the k-space is shared;
    this keeps the 2D view shared too.
    """
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(k, 2)))
    # deterministic sign convention, so a numpy version bump cannot mirror the plot
    for c in range(2):
        if q[np.argmax(np.abs(q[:, c])), c] < 0:
            q[:, c] *= -1.0
    return q


def sketch_trajectory(a, b, group, stat, seed=20260724):
    """-> dict with both arms' 2D paths in the SAME coordinates.

    Divergence over training is then literally the geometric gap between two
    curves, which is the thing the owner asked to see.
    """
    sa = a.sketch_series(group, stat)
    sb = b.sketch_series(group, stat)
    assert sa.shape[1] == sb.shape[1], "the two arms' sketches must share k"
    q = sketch_basis(sa.shape[1], seed=seed)
    pa, pb = sa @ q, sb @ q
    allp = np.vstack([pa, pb])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    pad = 0.06 * np.maximum(hi - lo, 1e-12)
    n = min(len(a.step), len(b.step))
    return {
        "group": group, "stat": stat,
        "with": {"name": a.name, "xy": pa, "step": a.step},
        "without": {"name": b.name, "xy": pb, "step": b.step},
        "bounds": (float(lo[0] - pad[0]), float(lo[1] - pad[1]),
                   float(hi[0] + pad[0]), float(hi[1] + pad[1])),
        # the scalar summary of the picture, so the conclusion survives a
        # colourblind reader, a print-out, and a terminal that cannot draw
        "separation": float(np.linalg.norm(pa[:n] - pb[:n], axis=1)[-1]),
        "separation_series": np.linalg.norm(pa[:n] - pb[:n], axis=1).tolist(),
    }


# ==================================================================================
#  view 5 (the one the owner asked for) -- the AREA-PROPORTIONAL treemap
# ==================================================================================
#  "a literal low rank and visually compressed representation of each parameter
#   group ... projections of parameter groups with visual div area proportioned to
#   the size of these tensors"
#
#  Layout: viz/treemap.py, cell area == parameter count.
#  Interior: ONE field, ONE shader, one viewport per cell.  Every cell is a BAND of
#  `band_rows` rows in a single [n_cells * band_rows, n_cols] field, and the cell's
#  viewport selects its band.  Nothing decides a cell's internal resolution: the
#  shader's exact area-average takes whatever the cell's pixels afford.
#
#  Two payloads, never mixed in one picture, because they have different units:
#
#    ROW mode ("rows:<stat>")   band_rows = 64.  The row-norm distribution,
#        log2(r / rms row norm), which is scale-free by construction and therefore
#        the one quantity that is directly comparable between arms, layers and
#        steps.  This is the payload: a starved-row population is a mass at the low
#        end, i.e. neuron death, visible per tensor and proportioned by size.
#    SCALAR mode ("<metric>")   band_rows = 1.  One per-tensor accumulator metric
#        over training.  Works on any run, including one recorded before the row
#        family existed.
#
#  BOTH ARMS SHARE THE LAYOUT AND THE NORM, and NO cross-run difference is computed.
#  theta_mtp_drift and theta_nomtp_drift are each their own object; they are drawn
#  adjacently and the reader compares structure.  Under different initialisations
#  the learned features permute, so an elementwise theta_A - theta_B is not a
#  meaningful object even where it is computable.
# ==================================================================================

TREEMAP_ROW_PREFIX = "rows:"


@dataclass
class TreemapView:
    cells: tuple                 # [Cell] with .band assigned, shared by both arms
    panels: tuple                # [(run_name, Field)] in draw order
    norm: object                 # ONE norm, shared: the arms must be comparable
    band_rows: int
    spec: str
    group_order: tuple
    min_area_frac: float
    n_pooled: int
    total_numel: int

    @property
    def is_rows(self):
        return self.spec.startswith(TREEMAP_ROW_PREFIX)

    def band_view(self, cell, x0=0.0, x1=1.0):
        """The cell's viewport into the shared field, in normalised field coords."""
        n = len(self.cells)
        return (float(x0), cell.band / n, float(x1), (cell.band + 1) / n)


def _pool_rows(run, cell, stat):
    """[n_bins, n_records] CUMULATIVE row fraction for one cell, or (None, reason).

    Pooling is a SUM OVER COUNTS and then one division.  That is exact: the bins are
    already per-tensor rms-relative, so the pooled histogram is literally the
    distribution over all the rows of the pooled tensors.  Normalising each tensor
    first and averaging the densities would weight a 4-row tensor like a 3072-row one.

    THE CELL CARRIES THE CDF, NOT THE DENSITY, and that is the one place where this
    view changed the encoding rather than the layout.  A density over 64 bins sums to
    1 by construction, so its AREA-AVERAGE OVER THE WHOLE BAND IS 1/64 FOR EVERY CELL
    IN THE MODEL: at the resolution where a cell is one or two pixels -- which is most
    of a treemap, and all of one in a terminal -- every cell would converge to exactly
    the same colour and the picture would say nothing.  That is a failure of the
    encoding, not of the terminal, so the encoding changed.

    The cumulative fraction from the starved end has the property the density lacks:
    the area-average of a CDF is an affine function of the distribution's MEAN, so a
    cell crushed to a single pixel still reads as "how far down these rows sit" --
    brighter means more of the population is starved.  At full resolution the picture
    is the same information: the height of the step edge is where the rows are, its
    sharpness is the spread, and an intermediate plateau is a starved subpopulation
    whose luminance is its size.  Bin 0 is the emitter's underflow bin, so the very
    bottom row of a cell is the exactly-dead fraction.
    """
    idx = {n: i for i, n in enumerate(run.tensor_names)}
    counts = run.row_counts(stat)                 # [n_ten, bins, n_rec]
    present = run.row_axis_present(stat)          # [n_ten, n_rec]
    nrows = run.row_stat_column(stat, "n_rows")   # [n_ten, n_rec]
    members = [idx[m] for m in cell.members if m in idx]
    if not members:
        return None, "absent from this arm"
    members = [m for m in members if np.any(present[m])]
    if not members:
        return None, "no row axis (1-D parameter)"
    c = counts[members].sum(axis=0)               # [bins, n_rec]
    tot = np.where(present[members], nrows[members], 0.0).sum(axis=0)   # [n_rec]
    cum = np.cumsum(c, axis=0)                    # from bin 0, the starved end
    with np.errstate(invalid="ignore", divide="ignore"):
        cdf = np.where(tot > 0, cum / np.where(tot > 0, tot, 1.0), np.nan)
    return cdf[::-1], None        # bin 63 (the largest rows) at the TOP


def _pool_scalar(run, cell, metric):
    """[1, n_records] for one cell, or (None, reason).

    A pooled cell's value is the PARAMETER-COUNT-WEIGHTED GEOMETRIC MEAN of its
    members.  Geometric because the quantity is positive and displayed on a log2
    ramp -- an arithmetic mean there is dominated by the largest member and is not
    the centre of the drawn distribution; parameter-weighted because the cell's area
    is parameter count and its colour should answer to the same weighting.
    """
    idx = {n: i for i, n in enumerate(run.tensor_names)}
    members = [idx[m] for m in cell.members if m in idx]
    if not members:
        return None, "absent from this arm"
    m = run.metric(metric)[members]               # [k, n_rec]
    w = run.numel()[members].astype(np.float64)[:, None]
    ok = np.isfinite(m) & (m > 0)
    if not ok.any():
        return None, "no positive samples"
    lg = np.where(ok, np.log(np.where(ok, m, 1.0)), 0.0)
    wsum = (w * ok).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(wsum > 0, np.exp((w * lg).sum(axis=0)
                                        / np.where(wsum > 0, wsum, 1.0)), np.nan)
    return out[None, :], None


def _cap_columns(values, mask, max_cols):
    """Area-average the time axis down to `max_cols`.

    The SAME box filter the shader runs, applied ahead of time for one reason: the
    HTML target inlines the field as base64, and n_cells x 64 bins x every recorded
    step is tens of megabytes in a file that is supposed to open from a thumb drive.
    Area-averaging is what the shader would do to those columns anyway.
    """
    if values.shape[1] <= max_cols:
        return values, mask
    return resample_area(values, mask, values.shape[0], max_cols)


#  A cell's band is `band_rows` rows of ONE texture, so the field is n_cells *
#  band_rows tall.  GL guarantees only 2048 and this machine allows 16384; a 298-
#  tensor model at 64 bins a cell is 19072 rows, which silently renders as an
#  unbound texture (a black page) rather than as an error.  MAX_FIELD_ROWS is the
#  budget, and the pooling floor is raised until the field fits -- so an oversized
#  model summarises further instead of failing to draw.
MAX_FIELD_ROWS = 8192


def treemap_view(runs, spec, group_order=None, min_area_frac=1.0 / 400.0,
                 dark=1, max_cols=128, max_field_rows=MAX_FIELD_ROWS):
    """-> TreemapView.  `runs` is one or more arms; the layout is shared.

    `spec` is either a metric name (scalar mode) or "rows:<row stat>" (row mode).
    """
    runs = list(runs)
    assert runs, "a treemap needs at least one run"
    order = list(group_order or ordered_groups(runs[0]))
    for r in runs:
        for g in r.group_order:
            if g not in order:
                order.append(g)
    names, groups, numel = treemap.union_tensors(runs)

    rows = spec.startswith(TREEMAP_ROW_PREFIX)
    stat = spec[len(TREEMAP_ROW_PREFIX):] if rows else spec
    band_rows = ROW_HIST_BINS if rows else 1

    min_area_frac = float(min_area_frac)
    while True:
        cells = treemap.plan(names, groups, numel, order,
                             min_area_frac=min_area_frac)
        if len(cells) * band_rows <= max_field_rows or min_area_frac >= 1.0:
            break
        min_area_frac *= 1.5
    assert len(cells) * band_rows <= max_field_rows, (
        f"{len(cells)} cells x {band_rows} rows exceeds the {max_field_rows}-row "
        f"texture budget even with everything pooled")

    panels = []
    for run in runs:
        cols = run.row_step if rows else run.step
        n_cols = len(cols)
        vals = np.full((len(cells) * band_rows, n_cols), np.nan)
        mask = np.zeros_like(vals, dtype=bool)
        reasons = []
        for c in cells:
            block, why = (_pool_rows(run, c, stat) if rows
                          else _pool_scalar(run, c, stat))
            reasons.append(why or "")
            if block is None:
                continue
            y0 = c.band * band_rows
            vals[y0:y0 + band_rows] = block
            mask[y0:y0 + band_rows] = np.isfinite(block)
        v, m = _cap_columns(vals, mask, max_cols)
        cv = np.asarray(cols, dtype=float)
        if v.shape[1] != n_cols:                     # columns were pooled
            e = np.linspace(0, n_cols, v.shape[1] + 1)
            cv = np.array([cv[int(min(n_cols - 1, math.floor(0.5 * (e[i] + e[i + 1]))))]
                           for i in range(v.shape[1])])
        panels.append((run.name, Field(
            values=v, mask=m,
            row_labels=tuple(f"{c.key}#{b}" for c in cells for b in range(band_rows)),
            row_groups=tuple(c.group for c in cells for _ in range(band_rows)),
            col_values=cv, title=f"{run.name} · {spec}", metric=spec),
            tuple(reasons)))

    if rows:
        # A DENSITY HAS A KNOWN FLOOR and a percentile must not be allowed to invent
        # one.  The smallest density that means anything is ONE ROW out of the
        # largest cell's row count; below that a bin is empty, not faint.  Letting
        # sequential_norm pick the 1st percentile of a Gaussian tail put the low end
        # at 2^-126 and crushed the entire visible range into the top two ramp steps.
        max_rows = 1.0
        for run in runs:
            nr = run.row_stat_column(stat, "n_rows")
            for c in cells:
                mi = {n: i for i, n in enumerate(run.tensor_names)}
                idxs = [mi[m] for m in c.members if m in mi]
                if idxs:
                    max_rows = max(max_rows, float(nr[idxs].sum(axis=0).max()))
        # A CUMULATIVE FRACTION HAS BOTH ENDS KNOWN, so neither is a percentile: the
        # top is 1 (every row) and the bottom is one row out of the largest cell,
        # floored at 2^-12 so a 160k-row cell does not spend twelve ramp steps on
        # populations of one.
        lo = max(math.log2(1.0 / max_rows), -12.0)
        norm = Norm(mode=MODE_SEQUENTIAL, lo=lo, hi=0.0, floor=2.0 ** (lo - 1.0),
                    dark=dark)
    else:
        norm = sequential_norm([f for _, f, _ in panels], dark=dark)
    return TreemapView(
        cells=cells, panels=tuple((n, f) for n, f, _ in panels), norm=norm,
        band_rows=band_rows, spec=spec, group_order=tuple(order),
        min_area_frac=float(min_area_frac),
        n_pooled=sum(1 for c in cells if c.pooled),
        total_numel=int(sum(numel)))


def treemap_cell_table(view, run_index=0):
    """The table view: every cell's identity, size and last-step value, so the
    picture is never the only way to read the number."""
    name, f = view.panels[run_index]
    out = []
    for c in view.cells:
        y0 = c.band * view.band_rows
        block = f.values[y0:y0 + view.band_rows]
        bm = f.mask[y0:y0 + view.band_rows]
        col = block[:, -1] if block.shape[1] else np.array([])
        cm = bm[:, -1] if bm.shape[1] else np.array([], dtype=bool)
        if view.is_rows:
            # the number the row histogram is FOR: the fraction of rows below
            # 0.2x the tensor's rms row norm -- the starved population.  The field
            # already holds the cumulative fraction, so this is one texel of it, at
            # the bin edge nearest that threshold.
            edges = np.linspace(ROW_HIST_LOG2_LO, ROW_HIST_LOG2_HI, view.band_rows + 1)
            b = int(np.argmin(np.abs(edges[1:] - math.log2(0.2))))
            r = view.band_rows - 1 - b                 # bin -> row (top = last bin)
            val = float(col[r]) if col.size > r and cm[r] else float("nan")
            label = "starved row fraction"
        else:
            val = float(col[0]) if col.size and cm[0] else float("nan")
            label = view.spec
        out.append({"key": c.key, "group": c.group, "numel": c.numel,
                    "pooled": len(c.members), "area_frac": c.numel / view.total_numel,
                    "value": val, "value_label": label})
    return out

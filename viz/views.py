"""The views.  RunTelemetry in, Field (or line geometry) out.

Ordering rule, applied everywhere: decoder_borrowed first, decoder_other
immediately under it.  Those two groups ARE the experiment and they belong where
the eye lands.  Note the framing carefully: the MTP gradient reaches the
non-borrowed decoder blocks too, through the residual stream -- the borrowed
blocks are where it arrives DIRECTLY.  So decoder_other is a control, not a
null: a difference there is expected, and the question is its size relative to
the borrowed blocks.
"""

import numpy as np

from .field import Field, diverging_norm, difference, sequential_norm
from .loader import FOCUS_GROUPS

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

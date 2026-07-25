"""The one thing the shader draws: a 2D scalar field plus its normalisation.

Everything in TASK 3 that is a field -- depth x step per metric, the signed
with-minus-without difference, histogram bin x step -- is an instance of this.
The sketch trajectory is line geometry and deliberately does NOT come through
here.
"""

import math
from dataclasses import dataclass

import numpy as np

from .shader import MODE_DIVERGING, MODE_SEQUENTIAL


@dataclass
class Field:
    """[n_rows, n_cols] float field, row 0 at the TOP of the image.

    values : (n_rows, n_cols) float32/float64.  May contain NaN/inf for missing.
    mask   : (n_rows, n_cols) bool, True = present.  Derived from finiteness if
             not supplied.
    """
    values: np.ndarray
    mask: np.ndarray = None
    row_labels: tuple = ()
    col_values: np.ndarray = None          # e.g. the training-step numbers
    row_groups: tuple = ()                 # per-row group name, for separators
    title: str = ""
    metric: str = ""

    def __post_init__(self):
        self.values = np.asarray(self.values, dtype=np.float64)
        assert self.values.ndim == 2, f"field must be 2D, got {self.values.shape}"
        if self.mask is None:
            self.mask = np.isfinite(self.values)
        self.mask = np.asarray(self.mask, dtype=bool)
        assert self.mask.shape == self.values.shape
        if self.col_values is None:
            self.col_values = np.arange(self.values.shape[1])
        self.col_values = np.asarray(self.col_values)
        if not self.row_labels:
            self.row_labels = tuple(f"row{i}" for i in range(self.values.shape[0]))
        if not self.row_groups:
            self.row_groups = tuple("" for _ in range(self.values.shape[0]))

    @property
    def shape(self):
        return self.values.shape

    def texture_rg(self):
        """(n_rows, n_cols, 2) float32 in the layout the shader expects.

        .r = value*mask (missing pre-zeroed so a NaN can never reach the driver),
        .g = mask.  Row 0 of `values` is the TOP row of the image, and GL texture
        row 0 is the BOTTOM, so the array is flipped exactly once, here, and
        every renderer inherits the same convention.
        """
        v = np.where(self.mask, np.nan_to_num(self.values, nan=0.0,
                                              posinf=0.0, neginf=0.0), 0.0)
        m = self.mask.astype(np.float64)
        out = np.stack([v * m, m], axis=-1).astype(np.float32)
        return np.ascontiguousarray(out[::-1])   # flip to GL bottom-up

    def finite(self):
        return self.values[self.mask & np.isfinite(self.values)]


@dataclass
class Norm:
    """The uniform half of the encoding: how a field's numbers become a ramp position."""
    mode: int = MODE_SEQUENTIAL
    lo: float = -30.0          # sequential: log2 low
    hi: float = 4.0            # sequential: log2 high; diverging: |v| max
    linthresh: float = 1e-6    # diverging: symlog knee
    floor: float = 1e-30       # sequential: value floor before log2
    dark: int = 1
    contour: int = 0
    contour_px: float = 1.0

    def uniforms(self):
        return {
            "u_mode": int(self.mode), "u_lo": float(self.lo), "u_hi": float(self.hi),
            "u_linthresh": float(self.linthresh), "u_floor": float(self.floor),
            "u_dark": int(self.dark), "u_contour": int(self.contour),
            "u_contourPx": float(self.contour_px),
        }


def _percentile(a, q, default):
    if a.size == 0:
        return default
    return float(np.percentile(a, q))


def sequential_norm(fields, dark=1, lo_pct=1.0, hi_pct=99.5):
    """Autoscale a log2 sequential norm over one or more fields.

    Percentile-clipped, not min/max: a single blown-up step in one tensor would
    otherwise flatten the entire rest of the plot into the bottom ramp step.
    Shared across a set of fields so the with / without panels of a triptych are
    directly comparable -- that is the whole reason this takes a list.
    """
    if isinstance(fields, Field):
        fields = [fields]
    vals = np.concatenate([np.abs(f.finite()).ravel() for f in fields]) \
        if fields else np.array([])
    vals = vals[vals > 0]
    if vals.size == 0:
        return Norm(mode=MODE_SEQUENTIAL, lo=-30.0, hi=4.0, dark=dark)
    lo = math.log2(max(_percentile(vals, lo_pct, 1e-9), 1e-38))
    hi = math.log2(max(_percentile(vals, hi_pct, 1.0), 1e-38))
    if hi - lo < 1.0:                       # never fewer than one octave of range
        mid = 0.5 * (lo + hi)
        lo, hi = mid - 0.5, mid + 0.5
    return Norm(mode=MODE_SEQUENTIAL, lo=lo, hi=hi, floor=2.0 ** (lo - 4.0), dark=dark)


def diverging_norm(fields, dark=1, hi_pct=99.5, linthresh_pct=25.0, contour=0):
    """Autoscale a symmetric symlog diverging norm.

    Symmetric by construction: the same |v| gets the same lightness on both
    sides, so "with is bigger here, without is bigger there" is readable without
    consulting the legend.  linthresh sits at a low percentile of |v| so the
    near-zero mush stays near-neutral instead of being logarithmically inflated
    into apparent signal.
    """
    if isinstance(fields, Field):
        fields = [fields]
    vals = np.concatenate([np.abs(f.finite()).ravel() for f in fields]) \
        if fields else np.array([])
    vals = vals[np.isfinite(vals)]
    nz = vals[vals > 0]
    hi = _percentile(nz, hi_pct, 1.0) if nz.size else 1.0
    lt = _percentile(nz, linthresh_pct, hi * 1e-3) if nz.size else hi * 1e-3
    hi = max(hi, 1e-30)
    lt = float(min(max(lt, hi * 1e-9), hi * 0.5))
    return Norm(mode=MODE_DIVERGING, hi=hi, linthresh=lt, dark=dark, contour=contour)


def difference(a, b, title="", metric=""):
    """The headline object: signed (with - without), on the intersection mask.

    Not two panels side by side.  A cell is present only where BOTH arms
    recorded, so a difference is never manufactured out of one arm's silence.
    """
    assert a.shape == b.shape, f"cannot difference {a.shape} with {b.shape}"
    assert tuple(a.row_labels) == tuple(b.row_labels), \
        "differencing two runs requires identical row identity (tensor order)"
    return Field(values=np.where(a.mask & b.mask, a.values - b.values, np.nan),
                 mask=a.mask & b.mask,
                 row_labels=a.row_labels, col_values=a.col_values,
                 row_groups=a.row_groups,
                 title=title or f"{a.title} - {b.title}", metric=metric or a.metric)


def resample_area(values, mask, out_rows, out_cols):
    """Exact area-average downsample, in numpy, for tests and for the CPU path.

    This is the same box filter the shader runs; it exists separately so the
    prefiltering claim can be checked against an independent implementation, and
    so callers can ask "what does this field look like at 40x120" without a GL
    context.
    """
    values = np.asarray(values, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    n_rows, n_cols = values.shape
    v = np.where(mask, np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    m = mask.astype(np.float64)

    def axis_weights(n_in, n_out):
        edges = np.linspace(0.0, n_in, n_out + 1)
        w = np.zeros((n_out, n_in))
        for i in range(n_out):
            a, b = edges[i], edges[i + 1]
            lo, hi = int(math.floor(a)), int(math.ceil(b))
            for j in range(max(lo, 0), min(hi, n_in)):
                w[i, j] = max(0.0, min(b, j + 1) - max(a, j))
        return w

    wr = axis_weights(n_rows, out_rows)
    wc = axis_weights(n_cols, out_cols)
    num = wr @ (v * m) @ wc.T
    den = wr @ m @ wc.T
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return out, den > 0

"""THE LOADER INTERFACE -- the one thing to wire to the real emitter.

The on-disk format is being defined concurrently, so this module states the shape
this package assumes, provides a synthetic generator that produces exactly that
shape, and puts the real-file wiring in ONE adapter, `load_run()`.  Nothing else
in viz/ touches a file.

------------------------------------------------------------------------------
WHAT I ASSUMED  (read this bit)
------------------------------------------------------------------------------
The assumption was taken from the header `mtp_instrumentation.py` already writes
(the `"arrays"` block in `GroupInstrumenter.__init__`), not invented:

  <run>.jsonl          line 0 = the header dict, including header["arrays"]
  <run>_arrays.npz     the sidecar:
      step        int64   [n_records]
      tensor_acc  float32 [n_records, n_tensors, N_ACC=11]
      hist        float32 [n_records, n_groups, n_hist_stats=4, HIST_BINS=64]
      sketch      float32 [n_records, n_groups, n_sketch_stats=3, SKETCH_DIM=64]
      row_acc     float32 [n_records, n_tensors, 5, 6]        (ROW family)
      row_hist    float32 [n_records, n_tensors, 5, 64]       (ROW family)
      noise       float32 [n_records, n_tensors, 2]

  EVERY array X carries its own int64 `X_step`.  The families have different
  intervals, so a position in `row_hist` is NOT a position in `tensor_acc`; the
  companion is the only thing that says which step a record is.  `RunTelemetry`
  keeps one `step` per family and never assumes they line up.

  EVERY family except `tensor_acc` is OPTIONAL.  A run recorded before the row
  instrument existed has no `row_*`; a run with the histogram off has no `hist`;
  the tinystories-img-srvq pair on disk has neither.  Missing means None here and
  a named error at the view that needs it -- never a silently zeroed field.

  header["arrays"]["tensor_names"]        [n_tensors] str, in NETWORK ORDER
  header["arrays"]["tensor_group"]        [n_tensors] int -> index into group_order
  header["arrays"]["tensor_numel"]        [n_tensors] int, THE TREEMAP'S AREA
  header["arrays"]["tensor_shape"]        [n_tensors] list[int]
  header["arrays"]["tensor_acc_columns"]  ("grad_sq","m_sq","v_sq","u_sq","u_abs",
                                           "theta_sq","drift_sq","lru_sq","lr_numel",
                                           "sigma_u","sigma_d")
  header["arrays"]["hist_stats"]          ("exp_avg_abs","exp_avg_sq","update_abs",
                                           "drift_abs")
  header["arrays"]["hist_log2_lo"/"hi"]   per-stat log2 bin edges
  header["arrays"]["sketch_stats"]        ("grad","update","drift")
  header["group_order"]                   GROUP_ORDER
  header["borrow_layers"]                 [int]

Per-tensor SCALARS are derived from the accumulator columns, since the emitter
stores squared sums:

    grad_l2      = sqrt(grad_sq)
    update_l2    = sqrt(u_sq)
    drift_l2     = sqrt(drift_sq)
    param_l2     = sqrt(theta_sq)
    drift_rel    = sqrt(drift_sq / theta_sq)
    eff_step     = sqrt(lru_sq) / sqrt(theta_sq)     (lr*||u|| over ||theta||)
    snr          = sqrt(m_sq / v_sq)
    stable_rank_update = u_sq     / sigma_u**2       (||A||_F^2 / ||A||_2^2)
    stable_rank_drift  = drift_sq / sigma_d**2

IF ANY OF THAT IS WRONG, only `load_run()` and `DERIVED` below change.  Every
view, both renderers, and the whole test suite are written against `RunTelemetry`
and never see a file.

`n_records` may differ between the two arms (different `every`, a crashed run).
`align_runs()` intersects on the recorded step values before differencing -- a
difference is never taken across mismatched steps.
------------------------------------------------------------------------------
"""

import json
import math
import os
from dataclasses import dataclass, field as _dcfield

import numpy as np

GROUP_ORDER = ("embedding", "unembed", "encoder", "decoder_borrowed",
               "decoder_other", "mtp_head")

# The eye lands here first: this contrast IS the experiment.  MTP gradient
# reaches the non-borrowed blocks too, through the residual stream -- the
# borrowed blocks are where it arrives DIRECTLY.
FOCUS_GROUPS = ("decoder_borrowed", "decoder_other")

ACC_COLUMNS = ("grad_sq", "m_sq", "v_sq", "u_sq", "u_abs", "theta_sq", "drift_sq",
               "lru_sq", "lr_numel", "sigma_u", "sigma_d")
HIST_STATS = ("exp_avg_abs", "exp_avg_sq", "update_abs", "drift_abs")
HIST_BINS = 64
HIST_LOG2_LO = (-44.0, -88.0, -44.0, -44.0)
HIST_LOG2_HI = (4.0, 8.0, 4.0, 4.0)
SKETCH_STATS = ("grad", "update", "drift")
SKETCH_DIM = 64

# --- the ROW family.  Mirrors mtp_instrumentation's constants; tests/test_viz.py
# imports the emitter and asserts these are equal, so a change there fails here
# rather than silently mislabelling a bin edge.
ROW_STATS = ("grad", "update", "exp_avg", "exp_avg_sq", "drift")
ROW_ACC_COLUMNS = ("row_max", "row_min", "row_sum", "row_sumsq",
                   "rows_below_frac_rms", "n_rows")
ROW_HIST_BINS = 64
ROW_HIST_LOG2_LO = -20.0
ROW_HIST_LOG2_HI = 4.0
ROW_STARVED_FRACTION = 0.2

_EPS = 1e-30


def _c(acc, name):
    return acc[..., ACC_COLUMNS.index(name)]


# name -> (callable(acc) -> [n_records, n_tensors], is_ratio)
DERIVED = {
    "grad_l2":            lambda a: np.sqrt(np.maximum(_c(a, "grad_sq"), 0.0)),
    "update_l2":          lambda a: np.sqrt(np.maximum(_c(a, "u_sq"), 0.0)),
    "drift_l2":           lambda a: np.sqrt(np.maximum(_c(a, "drift_sq"), 0.0)),
    "param_l2":           lambda a: np.sqrt(np.maximum(_c(a, "theta_sq"), 0.0)),
    "drift_rel":          lambda a: np.sqrt(np.maximum(_c(a, "drift_sq"), 0.0)
                                            / np.maximum(_c(a, "theta_sq"), _EPS)),
    "eff_step":           lambda a: np.sqrt(np.maximum(_c(a, "lru_sq"), 0.0)
                                            / np.maximum(_c(a, "theta_sq"), _EPS)),
    "snr_mean":           lambda a: np.sqrt(np.maximum(_c(a, "m_sq"), 0.0)
                                            / np.maximum(_c(a, "v_sq"), _EPS)),
    "stable_rank_update": lambda a: np.maximum(_c(a, "u_sq"), 0.0)
                                    / np.maximum(_c(a, "sigma_u") ** 2, _EPS),
    "stable_rank_drift":  lambda a: np.maximum(_c(a, "drift_sq"), 0.0)
                                    / np.maximum(_c(a, "sigma_d") ** 2, _EPS),
}
METRICS = tuple(DERIVED)


@dataclass
class RunTelemetry:
    """One arm of the experiment.  This is the ONLY object the views consume."""
    name: str                       # "with-MTP" / "without-MTP"
    step: np.ndarray                # [n_records] int
    tensor_names: tuple             # [n_tensors] in NETWORK ORDER
    tensor_group: np.ndarray        # [n_tensors] int index into group_order
    group_order: tuple
    tensor_acc: np.ndarray          # [n_records, n_tensors, 11]
    hist: np.ndarray = None         # [n_records, n_groups, 4, 64]   or None
    sketch: np.ndarray = None       # [n_records, n_groups, 3, 64]   or None
    borrow_layers: tuple = ()
    hist_stats: tuple = HIST_STATS
    sketch_stats: tuple = SKETCH_STATS
    hist_log2_lo: tuple = HIST_LOG2_LO
    hist_log2_hi: tuple = HIST_LOG2_HI
    # --- the row family.  Optional, and on its OWN step axis. ---------------------
    tensor_numel: np.ndarray = None     # [n_tensors] int -- the treemap's area
    tensor_shape: tuple = ()            # [n_tensors] tuple[int]
    row_acc: np.ndarray = None          # [n_row_records, n_tensors, 5, 6]
    row_hist: np.ndarray = None         # [n_row_records, n_tensors, 5, 64]
    row_step: np.ndarray = None         # [n_row_records] int
    row_stats: tuple = ROW_STATS
    row_acc_columns: tuple = ROW_ACC_COLUMNS
    row_hist_log2_lo: float = ROW_HIST_LOG2_LO
    row_hist_log2_hi: float = ROW_HIST_LOG2_HI
    noise: np.ndarray = None            # [n_noise_records, n_tensors, 2]
    noise_step: np.ndarray = None
    meta: dict = _dcfield(default_factory=dict)

    def __post_init__(self):
        n_rec = len(self.step)
        n_ten = len(self.tensor_names)
        n_grp = len(self.group_order)
        assert self.tensor_acc.shape == (n_rec, n_ten, len(ACC_COLUMNS)), \
            f"tensor_acc {self.tensor_acc.shape} != {(n_rec, n_ten, len(ACC_COLUMNS))}"
        if self.hist is not None:
            assert self.hist.shape[:2] == (n_rec, n_grp), \
                f"hist {self.hist.shape} does not start with {(n_rec, n_grp)}"
        if self.sketch is not None:
            assert self.sketch.shape[:2] == (n_rec, n_grp), \
                f"sketch {self.sketch.shape} does not start with {(n_rec, n_grp)}"
        assert len(self.tensor_group) == n_ten
        if self.tensor_numel is not None:
            self.tensor_numel = np.asarray(self.tensor_numel).astype(np.int64)
            assert len(self.tensor_numel) == n_ten
        for name in ("row_acc", "row_hist"):
            arr = getattr(self, name)
            if arr is None:
                continue
            assert self.row_step is not None, \
                f"{name} was supplied without its row_step companion; array " \
                f"position is not a step index"
            assert arr.shape[:2] == (len(self.row_step), n_ten), \
                f"{name} {arr.shape} does not start with {(len(self.row_step), n_ten)}"
        if self.noise is not None:
            assert self.noise_step is not None, "noise without its noise_step"
            assert self.noise.shape[:2] == (len(self.noise_step), n_ten)

    @property
    def n_steps(self):
        return len(self.step)

    def metric(self, name):
        """-> [n_tensors, n_steps] per-TENSOR field.  Not a per-group scalar."""
        assert name in DERIVED, f"unknown metric {name!r}; have {METRICS}"
        m = DERIVED[name](self.tensor_acc.astype(np.float64))   # [n_rec, n_ten]
        return np.ascontiguousarray(m.T)

    def group_of(self, i):
        return self.group_order[int(self.tensor_group[i])]

    def rows_in(self, groups):
        """Row indices for the named groups, in network order within each group,
        groups taken in the order given.  This is how decoder_borrowed gets to the
        top of the plot."""
        out = []
        for g in groups:
            gi = self.group_order.index(g)
            out.extend(int(i) for i in np.nonzero(self.tensor_group == gi)[0])
        return out

    # --- the row family ------------------------------------------------------------
    @property
    def has_rows(self):
        return self.row_hist is not None

    def numel(self):
        """[n_tensors] parameter count.  THE AREA the treemap is proportional to."""
        assert self.tensor_numel is not None, (
            f"{self.name}: the run header carries no tensor_numel, so an "
            f"area-proportional layout cannot be drawn from it -- every cell would "
            f"have to be given the same size, which is the flaw this view exists "
            f"to fix")
        return self.tensor_numel

    def row_counts(self, stat):
        """-> [n_tensors, n_bins, n_row_records] raw row COUNTS for one row stat.

        Counts, not densities: pooling several tensors' rows into one treemap cell
        is a sum over counts, and normalising before pooling would weight a 768-row
        tensor the same as a 4-row one.  The caller divides at the end.
        """
        assert self.has_rows, (
            f"{self.name}: no row_hist in this run.  The row family was added to "
            f"the emitter after this run was recorded; viz/rows_from_checkpoints.py "
            f"reconstructs it for the drift stat from the run's own checkpoints.")
        si = self.row_stats.index(stat)
        h = self.row_hist[:, :, si, :].astype(np.float64)     # [n_rec, n_ten, bins]
        return np.ascontiguousarray(np.transpose(h, (1, 2, 0)))

    def row_axis_present(self, stat):
        """-> [n_tensors, n_row_records] bool.  False where n_rows == 0, i.e. a 1-D
        parameter, which HAS no row axis -- distinct from a tensor whose rows are
        all zero."""
        assert self.row_acc is not None, f"{self.name}: no row_acc in this run"
        si = self.row_stats.index(stat)
        ci = self.row_acc_columns.index("n_rows")
        return np.ascontiguousarray(self.row_acc[:, :, si, ci].T) > 0

    def row_bin_edges(self):
        return np.linspace(self.row_hist_log2_lo, self.row_hist_log2_hi,
                           ROW_HIST_BINS + 1)

    def row_stat_column(self, stat, column):
        """-> [n_tensors, n_row_records] one ROW_ACC_COLUMNS column."""
        assert self.row_acc is not None, f"{self.name}: no row_acc in this run"
        si = self.row_stats.index(stat)
        ci = self.row_acc_columns.index(column)
        return np.ascontiguousarray(self.row_acc[:, :, si, ci].T.astype(np.float64))

    def hist_field(self, group, stat):
        """-> [n_bins, n_steps] density field for one group's distribution."""
        assert self.hist is not None, (
            f"{self.name}: this run recorded no per-group histogram "
            f"(quantiles=False); there is no distribution field to draw")
        gi = self.group_order.index(group)
        si = self.hist_stats.index(stat)
        h = self.hist[:, gi, si, :].astype(np.float64)          # [n_rec, n_bins]
        tot = h.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            dens = np.where(tot > 0, h / np.where(tot > 0, tot, 1.0), np.nan)
        return np.ascontiguousarray(dens.T[::-1])   # bin 0 (smallest) at the BOTTOM

    def hist_bin_edges(self, stat):
        si = self.hist_stats.index(stat)
        lo, hi = self.hist_log2_lo[si], self.hist_log2_hi[si]
        n = self.hist.shape[-1]
        return np.linspace(lo, hi, n + 1)

    def sketch_series(self, group, stat):
        """-> [n_steps, k].  The basis is seeded from the parameter NAME, so this
        is directly comparable between the two runs -- that is the whole point of
        the sketch and the reason the trajectory view can overlay both arms."""
        assert self.sketch is not None, (
            f"{self.name}: this run recorded no count-sketch (sketch=False); "
            f"there is no trajectory to draw")
        gi = self.group_order.index(group)
        si = self.sketch_stats.index(stat)
        return np.ascontiguousarray(self.sketch[:, gi, si, :].astype(np.float64))


# ==================================================================================
#  the single adapter to the real files
# ==================================================================================
def load_run(jsonl_path, name=None):
    """<run>.jsonl (+ its _arrays.npz sidecar) -> RunTelemetry.

    THE WIRING POINT.  If the emitter's layout differs from the docstring at the
    top of this module, fix it here and nothing else moves.
    """
    with open(jsonl_path, "r") as fh:
        header = json.loads(fh.readline())
    assert header.get("record") == "header", \
        f"{jsonl_path}: first line is not the header record"
    arrays = header.get("arrays")
    assert arrays, (f"{jsonl_path} has no header['arrays'] block: the run was not "
                    f"recorded on the fused path, so there are no per-tensor / "
                    f"histogram / sketch fields to draw")
    npz_path = os.path.join(os.path.dirname(os.path.abspath(jsonl_path)),
                            arrays.get("path") or
                            os.path.splitext(os.path.basename(jsonl_path))[0]
                            + "_arrays.npz")
    z = np.load(npz_path)

    def opt(key, dtype=np.float64):
        """A family the run did not record is None, never a zero array: a zero is a
        measurement and an absence is not."""
        return np.asarray(z[key], dtype=dtype) if key in z.files else None

    def steps_for(*keys):
        """The family's OWN step axis.  `step` is the fallback only for families the
        emitter wrote before it started stamping each array."""
        for k in keys:
            if k in z.files:
                return np.asarray(z[k]).astype(np.int64)
        return None

    numel = arrays.get("tensor_numel")
    if numel is None and "tensor_numel" in z.files:
        numel = z["tensor_numel"]
    row_step = steps_for("row_hist_step", "row_acc_step")
    if row_step is None and ("row_hist" in z.files or "row_acc" in z.files):
        row_step = np.asarray(z["step"]).astype(np.int64)
    noise_step = steps_for("noise_step")
    if noise_step is None and "noise" in z.files:
        noise_step = np.asarray(z["step"]).astype(np.int64)
    return RunTelemetry(
        name=name or header.get("run", os.path.basename(jsonl_path)),
        step=(steps_for("tensor_acc_step") if "tensor_acc_step" in z.files
              else np.asarray(z["step"]).astype(np.int64)),
        tensor_names=tuple(arrays["tensor_names"]),
        tensor_group=np.asarray(arrays["tensor_group"]).astype(np.int64),
        group_order=tuple(header["group_order"]),
        tensor_acc=np.asarray(z["tensor_acc"], dtype=np.float64),
        hist=opt("hist"),
        sketch=opt("sketch"),
        borrow_layers=tuple(header.get("borrow_layers", ())),
        hist_stats=tuple(arrays.get("hist_stats", HIST_STATS)),
        sketch_stats=tuple(arrays.get("sketch_stats", SKETCH_STATS)),
        hist_log2_lo=tuple(arrays.get("hist_log2_lo", HIST_LOG2_LO)),
        hist_log2_hi=tuple(arrays.get("hist_log2_hi", HIST_LOG2_HI)),
        tensor_numel=(np.asarray(numel).astype(np.int64)
                      if numel is not None else None),
        tensor_shape=tuple(tuple(s) for s in arrays.get("tensor_shape", ())),
        row_acc=opt("row_acc"), row_hist=opt("row_hist"), row_step=row_step,
        row_stats=tuple(arrays.get("row_stats", ROW_STATS)),
        row_acc_columns=tuple(arrays.get("row_acc_columns", ROW_ACC_COLUMNS)),
        row_hist_log2_lo=float(arrays.get("row_hist_log2_lo", ROW_HIST_LOG2_LO)),
        row_hist_log2_hi=float(arrays.get("row_hist_log2_hi", ROW_HIST_LOG2_HI)),
        noise=opt("noise"), noise_step=noise_step,
        meta={k: v for k, v in header.items() if k != "arrays"},
    )


def align_runs(a, b, require_same_tensors=True):
    """Restrict both arms to the recorded steps they have in COMMON.

    Two arms with different `every`, or one that died early, must not be
    differenced position-by-position -- that silently compares step 400 of one
    run against step 600 of the other and calls the offset a finding.
    """
    common = np.intersect1d(a.step, b.step)
    assert common.size > 0, (f"{a.name} and {b.name} share no recorded steps "
                             f"({a.step[:3]}... vs {b.step[:3]}...)")
    # A DIFFERENCE needs identical tensor identity and order.  The TREEMAP does
    # not: it lays out the union and leaves the missing cell blank in the arm that
    # lacks it, which is how a base arm with no mtp_head is drawn next to an MTP
    # arm that has one.  So the check is the caller's to require.
    if require_same_tensors:
        assert tuple(a.tensor_names) == tuple(b.tensor_names), (
            "the two arms have different tensor sets; a per-tensor difference field "
            "needs identical tensor identity and order in both arms.  The treemap "
            "view does not need it -- pass require_same_tensors=False.")
    ia = np.searchsorted(a.step, common)
    ib = np.searchsorted(b.step, common)

    # the row and noise families keep their OWN intervals, so they are intersected
    # on their own step axis -- never on tensor_acc's.
    def family_common(sa, sb):
        if sa is None or sb is None:
            return None, None, None
        c = np.intersect1d(sa, sb)
        if c.size == 0:
            return None, None, None
        return c, np.searchsorted(sa, c), np.searchsorted(sb, c)

    row_c, row_ia, row_ib = family_common(a.row_step, b.row_step)
    noi_c, noi_ia, noi_ib = family_common(a.noise_step, b.noise_step)

    def slice_run(r, idx, ridx, nidx):
        take = lambda arr, i: None if (arr is None or i is None) else arr[i]
        return RunTelemetry(
            name=r.name, step=r.step[idx], tensor_names=r.tensor_names,
            tensor_group=r.tensor_group, group_order=r.group_order,
            tensor_acc=r.tensor_acc[idx], hist=take(r.hist, idx),
            sketch=take(r.sketch, idx),
            borrow_layers=r.borrow_layers, hist_stats=r.hist_stats,
            sketch_stats=r.sketch_stats, hist_log2_lo=r.hist_log2_lo,
            hist_log2_hi=r.hist_log2_hi,
            tensor_numel=r.tensor_numel, tensor_shape=r.tensor_shape,
            row_acc=take(r.row_acc, ridx), row_hist=take(r.row_hist, ridx),
            row_step=None if ridx is None else r.row_step[ridx],
            row_stats=r.row_stats, row_acc_columns=r.row_acc_columns,
            row_hist_log2_lo=r.row_hist_log2_lo,
            row_hist_log2_hi=r.row_hist_log2_hi,
            noise=take(r.noise, nidx),
            noise_step=None if nidx is None else r.noise_step[nidx],
            meta=r.meta)

    return (slice_run(a, ia, row_ia, noi_ia),
            slice_run(b, ib, row_ib, noi_ib))


# ==================================================================================
#  synthetic generator -- exactly the shape above, no torch, no files
# ==================================================================================
def synthetic_run(name, seed, n_steps=240, n_layers=8, borrow_layers=(2, 3, 5),
                  mtp=True, every=25):
    """A run with the same shape and the same order-of-magnitude spread as the real
    thing, plus ONE planted effect so the views have something true to show:

    with MTP, the borrowed decoder blocks get a larger and slower-decaying update
    and a visibly larger drift; the non-borrowed blocks get a smaller version of
    the same thing (the residual stream carries it), and the encoder gets less
    still.  If a view cannot recover that ordering, the view is wrong.
    """
    rng = np.random.default_rng(seed)
    names, groups, shapes = [], [], []
    D, V = 768, 16384          # a plausible d_model / vocab, so the AREAS are plausible

    def add(n, g, shape):
        names.append(n)
        groups.append(GROUP_ORDER.index(g))
        shapes.append(tuple(shape))

    # SHAPES ARE THE POINT of this fixture now: the treemap's cell area is the
    # parameter count, and a fixture whose 768-element norm and 590k-element weight
    # matrix have similar sizes cannot exercise the thing the view exists to show.
    add("what_the_embedder_doin.weight", "embedding", (V, D))
    for li in range(n_layers):
        g = "decoder_borrowed" if li in borrow_layers else "decoder_other"
        for sub in ("attn.q", "attn.k", "attn.v", "attn.o"):
            add(f"decoder.{li}.{sub}.weight", g, (D, D))
        add(f"decoder.{li}.mlp.up.weight", g, (4 * D, D))
        add(f"decoder.{li}.mlp.down.weight", g, (D, 4 * D))
        add(f"decoder.{li}.norm.weight", g, (D,))          # 1-D: NO row axis
    for li in range(max(2, n_layers // 2)):
        for sub in ("attn.q", "attn.o"):
            add(f"encoder.{li}.{sub}.weight", "encoder", (D, D))
        add(f"encoder.{li}.mlp.up.weight", "encoder", (4 * D, D))
        add(f"encoder.{li}.norm.weight", "encoder", (D,))
    add("tokenpicker_head.weight", "unembed", (V, D))
    add("mtp_head.proj.weight", "mtp_head", (D, D))
    add("mtp_head.norm.weight", "mtp_head", (D,))

    n_ten = len(names)
    n_grp = len(GROUP_ORDER)
    step = (np.arange(n_steps) + 1) * every
    tt = step / step[-1]

    # Per-group effect of the MTP objective.  SIGNED on purpose: an auxiliary
    # loss that only ever adds gradient everywhere would make the diverging panel
    # a solid block of one hue and would not exercise the encoding at all.  Here
    # MTP raises the borrowed blocks and the head, raises the non-borrowed blocks
    # less (the residual stream carries it), and SUPPRESSES the encoder, whose
    # only route to the MTP loss is cross-attention.
    eff = {"embedding": 0.35, "unembed": 0.45, "encoder": -0.28,
           "decoder_borrowed": 1.0, "decoder_other": 0.30, "mtp_head": 1.6}
    e_ten = np.array([eff[GROUP_ORDER[g]] for g in groups])
    # ... and the sign of the decoder_other effect FLIPS partway through
    # training, so the difference field has a zero crossing to find.
    flip = np.array([1.0 if GROUP_ORDER[g] != "decoder_other" else -1.0
                     for g in groups])
    # gain is TIME-VARYING for the flipped groups, so their difference genuinely
    # crosses zero partway through training and the zero contour has a real
    # crossing to trace rather than a noise-driven one.
    # borrowed blocks also DECAY more slowly under MTP
    tau = np.array([2.6 - (0.9 * eff[GROUP_ORDER[g]] if mtp else 0.0)
                    for g in groups])

    scale = np.exp(rng.normal(-6.0, 1.4, size=n_ten))         # per-tensor base scale
    numel = np.array([int(np.prod(s)) if s else 1 for s in shapes], dtype=np.float64)

    decay = np.exp(-np.outer(tau, tt))                        # [n_ten, n_steps]
    noise = np.exp(rng.normal(0.0, 0.22, size=(n_ten, n_steps)))
    if mtp:
        mod = np.where(flip[:, None] < 0,
                       np.tanh(6.0 * (tt - 0.45))[None, :], 1.0)
        gain_t = 1.0 + 0.9 * e_ten[:, None] * mod
    else:
        gain_t = np.ones((n_ten, n_steps))
    grad = (scale[:, None] * gain_t * decay * noise)
    upd = grad * np.exp(rng.normal(-2.0, 0.15, size=(n_ten, n_steps)))
    theta = np.sqrt(numel)[:, None] * 0.02 * np.ones((1, n_steps))
    drift = np.cumsum(upd, axis=1) * 0.6
    m = grad * 0.9
    v = grad ** 2 * 1.1
    lr = 3e-4 * (0.5 + 0.5 * np.cos(np.pi * tt))[None, :]

    acc = np.zeros((n_steps, n_ten, len(ACC_COLUMNS)))
    acc[..., ACC_COLUMNS.index("grad_sq")] = (grad ** 2).T
    acc[..., ACC_COLUMNS.index("m_sq")] = (m ** 2).T
    acc[..., ACC_COLUMNS.index("v_sq")] = (v ** 2).T
    acc[..., ACC_COLUMNS.index("u_sq")] = (upd ** 2).T
    acc[..., ACC_COLUMNS.index("u_abs")] = (upd * np.sqrt(numel)[:, None]).T
    acc[..., ACC_COLUMNS.index("theta_sq")] = (theta ** 2).T
    acc[..., ACC_COLUMNS.index("drift_sq")] = (drift ** 2).T
    acc[..., ACC_COLUMNS.index("lru_sq")] = ((lr * upd) ** 2).T
    acc[..., ACC_COLUMNS.index("lr_numel")] = (lr * numel[:, None]).T
    # sigma = top singular value; stable rank = ||A||_F^2/sigma^2 in [1, min(dim)]
    sr_u = 1.0 + 40.0 * (0.3 + 0.7 * tt)[None, :] * rng.uniform(0.6, 1.4, (n_ten, 1))
    sr_d = 1.0 + 25.0 * (0.2 + 0.8 * tt)[None, :] * rng.uniform(0.6, 1.4, (n_ten, 1))
    acc[..., ACC_COLUMNS.index("sigma_u")] = (upd ** 2 / sr_u).T ** 0.5
    acc[..., ACC_COLUMNS.index("sigma_d")] = (drift ** 2 / sr_d).T ** 0.5

    # histograms: log-normal |x| per group, mean walking with the group's effect
    hist = np.zeros((n_steps, n_grp, len(HIST_STATS), HIST_BINS))
    for gi, g in enumerate(GROUP_ORDER):
        for si in range(len(HIST_STATS)):
            centres = np.linspace(HIST_LOG2_LO[si], HIST_LOG2_HI[si], HIST_BINS)
            mu = (HIST_LOG2_LO[si] * 0.35
                  - 6.0 * (1.0 + (eff[g] if mtp else 0.0))
                  + 3.0 * tt[:, None] * (1.0 + (0.8 * eff[g] if mtp else 0.0)))
            sd = 3.0 + 1.5 * eff[g]
            d = np.exp(-0.5 * ((centres[None, :] - mu) / sd) ** 2)
            hist[:, gi, si, :] = d / d.sum(axis=1, keepdims=True) * 1e6

    # sketches: a shared seeded basis means both arms live in the SAME k-space, so
    # their trajectories are comparable as geometry.  A common drift plus an
    # MTP-only component in a fixed direction.
    base = np.random.default_rng(20260724)
    sketch = np.zeros((n_steps, n_grp, len(SKETCH_STATS), SKETCH_DIM))
    for gi, g in enumerate(GROUP_ORDER):
        for si in range(len(SKETCH_STATS)):
            common_dir = base.normal(size=SKETCH_DIM)
            mtp_dir = base.normal(size=SKETCH_DIM)
            common_dir /= np.linalg.norm(common_dir)
            mtp_dir /= np.linalg.norm(mtp_dir)
            wob = base.normal(size=(4, SKETCH_DIM))
            traj = (np.outer(tt ** 0.8, common_dir)
                    + np.outer(np.sin(2 * np.pi * tt) * 0.05, wob[0])
                    + np.outer(np.cos(3 * np.pi * tt) * 0.03, wob[1]))
            if mtp:
                traj = traj + np.outer(tt ** 1.5 * 0.9 * eff[g], mtp_dir)
            traj = traj + rng.normal(0.0, 0.004, size=traj.shape)
            sketch[:, gi, si, :] = traj

    # --- the ROW family, on its OWN interval -----------------------------------------
    # Recorded every 4th tensor_acc record, deliberately: the families really do have
    # different intervals on disk, and a consumer that indexes row_hist by a
    # tensor_acc position is wrong in a way that only a fixture like this catches.
    row_idx = np.arange(0, n_steps, 4)
    row_step = step[row_idx]
    row_tt = tt[row_idx]
    n_row_rec = len(row_idx)
    row_acc = np.zeros((n_row_rec, n_ten, len(ROW_STATS), len(ROW_ACC_COLUMNS)))
    row_hist = np.zeros((n_row_rec, n_ten, len(ROW_STATS), ROW_HIST_BINS))
    n_rows_of = np.array([int(np.prod(s[:-1])) if len(s) >= 2 else 0 for s in shapes])

    # THE PLANTED ROW EFFECT.  Under MTP the borrowed decoder blocks carry a SMALLER
    # starved-row population in their drift (the direct gradient keeps rows alive);
    # the encoder, whose only route to the MTP loss is cross-attention, carries a
    # larger one.  A view that cannot recover that ordering off the histogram alone
    # is not showing what it claims to.
    starve = {"embedding": 0.02, "unembed": 0.02, "encoder": 0.06,
              "decoder_borrowed": 0.10, "decoder_other": 0.05, "mtp_head": 0.03}
    starve_eff = {"embedding": 0.0, "unembed": 0.0, "encoder": +0.9,
                  "decoder_borrowed": -0.8, "decoder_other": -0.2, "mtp_head": 0.0}

    grid = np.linspace(-30.0, 6.0, 721)                 # log2 of the raw row norm
    edges = np.linspace(ROW_HIST_LOG2_LO, ROW_HIST_LOG2_HI, ROW_HIST_BINS + 1)
    for ti in range(n_ten):
        nr = n_rows_of[ti]
        if nr == 0:
            continue                                     # 1-D: no row axis, stays 0
        g = GROUP_ORDER[groups[ti]]
        for k, t in enumerate(row_tt):
            p = starve[g] * (0.4 + 1.2 * t)
            if mtp:
                p *= (1.0 + starve_eff[g])
            p = float(np.clip(p, 0.0, 0.7))
            sd = 0.55 + 0.25 * t
            bulk = np.exp(-0.5 * (grid / sd) ** 2)
            bulk /= bulk.sum()
            tail = np.exp(-0.5 * ((grid + 5.0) / 0.8) ** 2)
            tail /= tail.sum()
            pdf = (1.0 - p) * bulk + p * tail
            # normalise the population BY ITS OWN RMS ROW NORM, exactly as the
            # emitter does, so the bins mean what the header says they mean
            rms = math.sqrt(float((pdf * 2.0 ** (2.0 * grid)).sum()))
            rel = grid - math.log2(rms)
            idx = np.clip(np.digitize(rel, edges) - 1, 0, ROW_HIST_BINS - 1)
            counts = np.zeros(ROW_HIST_BINS)
            np.add.at(counts, idx, pdf * nr)
            r = 2.0 ** rel
            for si in range(len(ROW_STATS)):
                # every row stat gets the same shape of population, offset a little,
                # so the stat selector is exercised without inventing five stories
                sh = 1.0 + 0.08 * si
                row_hist[k, ti, si] = counts * sh / sh
                row_acc[k, ti, si] = (
                    float(r[pdf > 1e-12].max()), float(r[pdf > 1e-12].min()),
                    float((pdf * r).sum() * nr), float((pdf * r ** 2).sum() * nr),
                    float(pdf[r < ROW_STARVED_FRACTION].sum() * nr), float(nr))

    # --- the noise family, on its own interval too ------------------------------------
    noise_idx = np.arange(0, n_steps, 8)
    noise_step = step[noise_idx]
    gsq = (grad[:, noise_idx] ** 2).T
    noise = np.stack([gsq * 4.0, gsq * 0.97], axis=-1)   # [sum_i |g_i|^2, |g_bar|^2]

    return RunTelemetry(
        name=name, step=step, tensor_names=tuple(names),
        tensor_group=np.asarray(groups), group_order=GROUP_ORDER,
        tensor_acc=acc, hist=hist, sketch=sketch,
        borrow_layers=tuple(borrow_layers),
        tensor_numel=numel.astype(np.int64), tensor_shape=tuple(shapes),
        row_acc=row_acc, row_hist=row_hist, row_step=row_step,
        noise=noise, noise_step=noise_step,
        meta={"synthetic": True, "mtp": bool(mtp), "seed": int(seed)})


def synthetic_pair(n_steps=240, seed=7):
    """The experiment, synthetically: (with-MTP, without-MTP), same tensor set."""
    a = synthetic_run("with-MTP", seed=seed, n_steps=n_steps, mtp=True)
    b = synthetic_run("without-MTP", seed=seed, n_steps=n_steps, mtp=False)
    return a, b

# page_layout.py -- shaped negative space for the tinystories page corpus.
#
# WHY THIS FILE EXISTS
# --------------------
# the 400-page shard exposed a defect that no summary statistic in the pipeline could see:
# a ~700 character story at 13 pt fills roughly the top FIFTH of a 320x960 page and the
# other four fifths are flat background. "62.5% of stories fit whole" and "0 rows textless
# in 100% of samples" were both true of that corpus and both compatible with nearly every
# page being three-quarters blank.
#
# the thing that makes this severe for a codec is not the AMOUNT of empty space. it is that
# the empty space was in the SAME PLACE AND THE SAME SHAPE on every page: one axis-aligned
# rectangle, hanging below one axis-aligned rectangle of text. a rate-distortion measurement
# taken on that corpus is dominated by a region that is predictable from the page index
# alone, and the token budget buys almost nothing where the content is. an autoregressive
# image model gets the same gift: most of its context is a constant.
#
# so the fix is not "make the text bigger until the page is full". the fix is to make the
# LOCATION, SHAPE AND EXTENT of the negative space a high-entropy per-document draw, so that
# emptiness costs a model something to predict. two independent mechanisms do that:
#
#   1. THIS FILE. the page is partitioned into voronoi cells around a chaotic point set;
#      each cell is labelled text or void; the labelling and the site positions are then
#      annealed toward a per-document objective (a drawn area target, a drawn void
#      centroid, a drawn spread and a drawn anisotropy). the resulting region is turned into
#      a per-line \parshape, so TeX sets the story INTO the shape -- ragged on both edges,
#      with waists, wedges, notches and off-axis boundaries. negative space can now be at
#      the top, the middle, one side, both sides, or scattered.
#   2. prepare_tinystories_jxl.py's `size_gamma`: the point size is drawn as
#      lo + (hi-lo)*u**gamma with gamma itself drawn per document, so the corpus contains a
#      "mostly small type" regime and a "mostly huge type" regime rather than one uniform
#      draw whose mean lands in the sparse middle. NOTE this keeps point size INDEPENDENT OF
#      THE TEXT -- it is a change to a distribution, not a fit of size to story length. the
#      mechanism this repo deleted (estimate the block height from a character budget, then
#      size the type so it fits) is not coming back, and the clipping regime survives
#      because a larger size range clips MORE, not less.
#
# WHAT IS DELIBERATELY NOT HERE
# -----------------------------
# nothing in this file reads the story. `line_shapes()` is a pure function of the layout
# row, which is a pure function of (seed, document index). the shape of the page is not a
# function of how much text there is, so a short story leaves its cells partly empty and a
# long story runs out of cells and CLIPS -- which is the existing, declared overflow policy
# and is measured per document, not engineered around.
#
# DETERMINISM
# -----------
# every draw is integer arithmetic or numpy from a per-document key, so a worker can
# recompute a page's shape from the stored scalars with no rng and no state. that is why
# page_body() calls into here directly instead of the shape being plumbed through the job
# tuple: it costs a few ms of annealing per page against ~50-100 ms of pdflatex, and it
# means the parshape is reproducible from the npz alone.

import numpy as np

import image_arms as A
import page



# ---- the mask raster ---------------------------------------------------------------
# 2 pt horizontally, 1 pt vertically. the vertical resolution has to be 1 pt because a
# parshape line is placed at an arbitrary fractional baseline and the shape is sampled over
# that line's own ink band; the horizontal resolution only has to be finer than the
# narrowest feature a stem can sit in, and 2 pt is a quarter of the minimum line width.
# MASK_COLS is a resolution of the MASK, not of the page. It stays fixed while the page
# varies, so the annealing cost is constant across shapes and a wide page simply gets wider
# mask columns. COL_PT is therefore per-row now, not a module constant.
MASK_COLS = page.MASK_COLS




# a parshape line narrower than this is not a line, it is a hyphenation accident. rows whose
# widest run falls below it are not eligible to carry a baseline, which is what makes the
# text band a contiguous vertical interval and removes the need for TeX to skip a line.
#
# THE ABSOLUTE FLOOR IS NOT ENOUGH, and this was measured the hard way. With only a 28 pt
# floor the annealed region regularly hands the flow a column 80 pt wide inside a declared
# 272 pt one, and a story set 4 characters to the line is a block many PAGES tall: the
# typeset block's p90 height went from 1.01 pages under the old rectangular column to 4.66
# pages, with a maximum of 14.8 pages. Every such page renders as a fragment of an extremely
# tall narrow column -- which is the aspect ratio the corpus was reported to have, and it was
# not a drawn property of anything, it was line-count blowup.
#
# so the effective floor is a DRAWN FRACTION of the document's own declared column, and the
# absolute floor is only the backstop under it. lay_minw is uniform over a wide range, so
# narrow columns still happen -- they are just a draw with a known frequency instead of the
# default outcome.
MIN_LINE_W = 28.0


def min_line_w(row):
    """the width below which a raster row cannot carry a baseline, for this document."""
    return max(MIN_LINE_W, float(row["lay_minw"]) * float(row["column_w"]))

# the story is set as ONE paragraph, so \parshape's last entry governs every line past the
# end of the list. the last entry emitted is deliberately OFF THE MEDIA BOX (indent
# 2x the page width), so a story that outruns its text region does exactly what a story that outruns
# the page bottom already does: it CLIPS. this is the declared overflow policy applied to a
# second edge, not a new silent truncation -- `clipped` and `n_lines` both still measure it.
OFF_PAGE_INDENT_EM = 2.0   # multiples of the page width; resolved per row

MAX_PARSHAPE_LINES = 320

# ---- the site process --------------------------------------------------------------
# ARNOLD'S CAT MAP on Z_M^2: (x, y) -> (2x + y, x + y) mod M. area preserving, and the
# integer form is EXACT -- no float drift, identical on every platform, which the float form
# is not (the map doubles relative error per iteration, so a float orbit decorrelates from
# itself after ~50 steps).
#
# it is used as the SITE PROCESS rather than a uniform draw because the point set wanted
# here is neither a lattice nor a jitter around one: consecutive cat-map iterates are
# strongly decorrelated, so K successive iterates clump in some documents and spread in
# others, and the voronoi diagram inherits that -- a page gets one dominant cell and a fan
# of slivers, or a dozen comparable cells, without either being a special case in the code.
# high variance from a deterministic process, which is what a "randomised template" needs if
# the templates are not to be a catalogue of hand-drawn ones.
_CAT_M = 1 << 53


def _splitmix64(x):
    """one splitmix64 step. the standard finaliser, used only to turn a document index into
    a well-mixed 64-bit seed -- the cat map does the rest."""
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def cat_sites(key, k, burn):
    """k voronoi sites in [0,1]^2 from one cat-map orbit seeded by `key`."""
    h = _splitmix64(int(key))
    x = h % _CAT_M
    y = _splitmix64(h ^ 0xD1B54A32D192ED03) % _CAT_M
    pts = []
    for i in range(int(burn) + int(k)):
        x, y = (2 * x + y) % _CAT_M, (x + y) % _CAT_M
        if i >= int(burn):
            pts.append((x / _CAT_M, y / _CAT_M))
    return np.array(pts, dtype=np.float64)


def _samples(key, side=16):
    """a jittered stratified sample of the page, `side`**2 points. the annealing objective
    is a set of low-order moments of the text region, and moments converge fast, so the
    energy is evaluated on 256 points rather than on the 153,600-cell raster; the raster is
    built ONCE, at the end, from the annealed configuration."""
    h = _splitmix64(int(key) ^ 0x2545F4914F6CDD1D)
    g = (np.arange(side, dtype=np.float64) + 0.5) / side
    gx, gy = np.meshgrid(g, g, indexing="xy")
    j = np.empty((side * side, 2), dtype=np.float64)
    for i in range(side * side):
        h = _splitmix64(h)
        j[i, 0] = (h % 1000003) / 1000003.0
        h = _splitmix64(h)
        j[i, 1] = (h % 1000003) / 1000003.0
    p = np.stack([gx.ravel(), gy.ravel()], axis=1) + (j - 0.5) / side
    return np.clip(p, 0.0, 1.0)


# ---- the annealing objective -------------------------------------------------------
# four terms, all of them low-order moments of the text region, all of them with a target
# DRAWN PER DOCUMENT rather than fixed. a fixed objective would produce one template shape
# with noise on it, which is the defect being fixed, only prettier.
#
#   area     -- fraction of the page that is text region.         target: lay_fill
#   centroid -- centroid of the text region.                      target: (lay_cx, lay_cy)
#   spread   -- rms radius of the text region about its centroid. target: lay_spread
#   aniso    -- (var_x - var_y) / (var_x + var_y) of it.          target: lay_aniso
#
# the centroid term is the one that directly kills the defect in the shard: drawn uniformly
# over the page, it puts the ink at the bottom, or the middle, or against one edge, as often
# as it puts it at the top -- and the empty region, which is the complement, goes wherever
# the ink is not. it is the term the void-centroid histogram in the corpus report watches.
W_AREA, W_CENT, W_SPREAD, W_ANISO = 8.0, 6.0, 2.5, 0.8
SA_ITERS = 480
SA_T0, SA_T1 = 0.06, 0.0015
SA_STEP0, SA_STEP1 = 0.24, 0.02
SA_MOVE_SITE = 0.6            # remainder are label flips
_BIG = 1e9


def _labels(sites, p):
    d = ((p[:, None, :] - sites[None, :, :]) ** 2).sum(axis=2)
    return d.argmin(axis=1)


def _energy(on, lab, p, inband, tgt):
    # AREA IS MEASURED INSIDE THE MARGIN BAND, not over the whole page. the text region is
    # intersected with [x_offset, x_offset+column_w] before it is rastered, so an objective
    # evaluated over the full page can be perfectly satisfied by a configuration whose text
    # cells all sit in the margins -- which renders as a blank page. that was measured at
    # ~0.5% of documents before this line existed, and a blank page is exactly the "silently
    # switched an arm off" failure this repo keeps catching itself in.
    t = on[lab] & inband
    a = float(t.sum()) / max(int(inband.sum()), 1)
    if a <= 1e-6 or a >= 1.0 - 1e-6:
        # an all-text or all-void page is not a partition of anything. it is reachable by
        # the label-flip move and is rejected here rather than by constraining the move,
        # so the walk can still pass through it on the way somewhere else.
        return _BIG
    pt = p[t]
    c = pt.mean(axis=0)
    d = pt - c
    sxx = float((d[:, 0] ** 2).mean())
    syy = float((d[:, 1] ** 2).mean())
    spread = float(np.sqrt(sxx + syy))
    aniso = (sxx - syy) / (sxx + syy + 1e-12)
    return (W_AREA * (a - tgt[0]) ** 2
            + W_CENT * ((c[0] - tgt[1]) ** 2 + (c[1] - tgt[2]) ** 2)
            + W_SPREAD * (spread - tgt[3]) ** 2
            + W_ANISO * (aniso - tgt[4]) ** 2)


def anneal(row, pg):
    """(sites, on) for one document. pure function of the layout row's scalars."""
    key = int(row["lay_key"])
    k = int(row["lay_sites"])
    sites = cat_sites(key, k, int(row["lay_burn"]))
    p = _samples(key)
    x0 = float(row["x_offset"]) / pg.w
    x1 = min(1.0, (float(row["x_offset"]) + float(row["column_w"])) / pg.w)
    inband = (p[:, 0] >= x0) & (p[:, 0] < x1)
    if not inband.any():
        inband = np.ones(len(p), bool)
    tgt = (float(row["lay_fill"]), float(row["lay_cx"]), float(row["lay_cy"]),
           float(row["lay_spread"]), float(row["lay_aniso"]))

    # the metropolis walk's own randomness is drawn from a third splitmix stream, not from
    # numpy's global state and not from a generator handed in: the whole point is that a
    # worker can rebuild this page without being told anything the npz does not hold.
    rng = np.random.default_rng(np.array([key & 0xFFFFFFFF, (key >> 32) & 0xFFFFFFFF,
                                          0x5BF03635], dtype=np.uint32))
    on = rng.random(k) < 0.5
    if not on.any():
        on[rng.integers(k)] = True
    lab = _labels(sites, p)
    e = _energy(on, lab, p, inband, tgt)
    best = (sites.copy(), on.copy(), e)

    for it in range(SA_ITERS):
        f = it / max(SA_ITERS - 1, 1)
        temp = SA_T0 * (SA_T1 / SA_T0) ** f
        step = SA_STEP0 * (SA_STEP1 / SA_STEP0) ** f
        if rng.random() < SA_MOVE_SITE:
            j = int(rng.integers(k))
            old = sites[j].copy()
            # sites are allowed slightly outside the page: a site at (1.05, 0.3) owns a
            # cell that is CUT by the page edge, which is where straight boundary segments
            # against the frame come from. clamping to [0,1] would make every cell interior
            # and every boundary a bisector.
            sites[j] = np.clip(old + rng.normal(0.0, step, 2), -0.15, 1.15)
            nlab = _labels(sites, p)
            ne = _energy(on, nlab, p, inband, tgt)
            if ne < e or rng.random() < np.exp(-(ne - e) / temp):
                lab, e = nlab, ne
            else:
                sites[j] = old
        else:
            j = int(rng.integers(k))
            on[j] = ~on[j]
            ne = _energy(on, lab, p, inband, tgt)
            if ne < e or rng.random() < np.exp(-(ne - e) / temp):
                e = ne
            else:
                on[j] = ~on[j]
        if e < best[2]:
            best = (sites.copy(), on.copy(), e)
    return best


# ---- raster, runs, band ------------------------------------------------------------
# THE MASK FIELDS -- exactly the scalars `anneal`, `region_mask` and `_pick_component` read.
# The two-pass typeset fit calls line_shapes twice per page and _fit_sizes changes ONLY
# font_size and baselineskip, neither of which appears here. So the second call re-ran a
# 480-step Metropolis walk to arrive at the identical mask: 21 ms/page, computed twice,
# which was 87% of the whole CPU stage and the actual reason the pipeline looked
# "LaTeX-bound". pdflatex is 1.89 ms/page.
#
# Keyed on the fields rather than on the row so that if a future draw DOES vary one of them
# between passes, the key changes and the mask is recomputed. A cache that assumes what its
# inputs are is a correctness bug waiting for someone to add a parameter.
_MASK_FIELDS = ("lay_key", "lay_sites", "lay_burn", "x_offset", "column_w",
                "lay_fill", "lay_cx", "lay_cy", "lay_spread", "lay_aniso")
_MASK_CACHE = {}
_MASK_CACHE_MAX = 4096


def region_mask(row, pg):
    """[pg.h, MASK_COLS] bool: the text region, intersected with the drawn margins.

    the voronoi partition supplies the SHAPE; x_offset/column_w still supply the global
    margins they always did, so those axes keep their meaning and nothing had to be deleted
    to add this one."""
    key = (pg.w, pg.h) + tuple(float(row[f]) for f in _MASK_FIELDS)
    hit = _MASK_CACHE.get(key)
    if hit is not None:
        return hit[0].copy(), hit[1]
    out = _region_mask_uncached(row, pg)
    if len(_MASK_CACHE) >= _MASK_CACHE_MAX:
        _MASK_CACHE.clear()
    _MASK_CACHE[key] = (out[0].copy(), out[1])
    return out


def _region_mask_uncached(row, pg):
    sites, on, energy = anneal(row, pg)
    pw, ph, cp = pg.w, pg.h, pg.col_pt
    xs = (np.arange(MASK_COLS, dtype=np.float64) + 0.5) * cp / pw
    ys = (np.arange(ph, dtype=np.float64) + 0.5) / ph
    # [rows, cols, k] would be 153600*k floats; done as an argmin over k accumulated in
    # place instead, which is k passes over a [rows, cols] float array.
    bestd = np.full((ph, MASK_COLS), np.inf)
    lab = np.zeros((ph, MASK_COLS), np.int64)
    for j in range(len(sites)):
        d = (xs[None, :] - sites[j, 0]) ** 2 + (ys[:, None] - sites[j, 1]) ** 2
        m = d < bestd
        bestd = np.where(m, d, bestd)
        lab = np.where(m, j, lab)
    mask = on[lab]
    x0 = float(row["x_offset"])
    x1 = min(pw, x0 + float(row["column_w"]))
    colx = (np.arange(MASK_COLS, dtype=np.float64) + 0.5) * cp
    mask &= ((colx >= x0) & (colx < x1))[None, :]
    mask = _pick_component(mask, lab, len(sites), row, pg)
    return mask, energy


def _pick_component(mask, lab, k, row, pg):
    """keep ONE connected component of the text region -- the one nearest the drawn centroid.

    a story set with \\parshape is a single top-to-bottom flow, so it can only ever occupy
    one connected region; the others contribute nothing but they DO contribute live rows,
    and a live row above the region is what decides where the text band starts. leaving them
    in was measured to pin band_top at 0 for over half the corpus (a sliver cell against the
    top edge is enough), which is the original defect wearing a voronoi diagram.

    the components are found on the CELL graph, not on the 153,600-cell raster: two cells are
    adjacent if they touch in the label image, and there are at most 14 cells, so union-find
    over the adjacency is a dozen operations instead of a two-pass raster labelling."""
    if not mask.any():
        return mask
    parent = list(range(k))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for u, v, t in ((lab[:, :-1], lab[:, 1:], mask[:, :-1] & mask[:, 1:]),
                    (lab[:-1, :], lab[1:, :], mask[:-1, :] & mask[1:, :])):
        if not t.any():
            continue
        # pairs encoded as a*k+b and uniqued in 1-D: np.unique(..., axis=0) on a [~10^5, 2]
        # array sorts lexicographically through an object path and costs more than the
        # component search it feeds.
        for e in np.unique(u[t].astype(np.int64) * k + v[t].astype(np.int64)):
            union(int(e) // k, int(e) % k)

    comp = np.array([find(i) for i in range(k)])
    roots = np.unique(comp[np.unique(lab[mask])])
    if len(roots) <= 1:
        return mask
    tx, ty = float(row["lay_cx"]), float(row["lay_cy"])
    best, best_d = None, np.inf
    for r in roots:
        m = mask & (comp[lab] == r)
        ri, ci = np.nonzero(m)
        if not ri.size:
            continue
        cy = (ri.mean() + 0.5) / pg.h
        cx = (ci.mean() + 0.5) * pg.col_pt / pg.w
        # distance from the drawn centroid, discounted by the component's area: a component
        # sitting exactly on the target but two cells wide should lose to a large one just
        # off it, or the flow ends up in a sliver on most pages.
        d = ((cy - ty) ** 2 + (cx - tx) ** 2) / (ri.size / mask.size + 1e-6)
        if d < best_d:
            best, best_d = m, d
    return mask if best is None else best


def widest_runs(mask):
    """per row, the widest contiguous run of the mask -> (start_col, len_col) int arrays."""
    r, c = mask.shape
    cur = np.zeros(r, np.int32)
    cur_start = np.zeros(r, np.int32)
    best = np.zeros(r, np.int32)
    best_start = np.zeros(r, np.int32)
    for j in range(c):
        col = mask[:, j]
        cur_start = np.where(col & (cur == 0), j, cur_start)
        cur = np.where(col, cur + 1, 0)
        upd = cur > best
        best = np.where(upd, cur, best)
        best_start = np.where(upd, cur_start, best_start)
    return best_start, best


def _longest_true_run(v):
    """(start, length) of the longest contiguous True run in a 1-d bool array."""
    if not v.any():
        return 0, 0
    idx = np.flatnonzero(np.diff(np.concatenate(([0], v.view(np.int8), [0]))))
    starts, ends = idx[0::2], idx[1::2]
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k] - starts[k])


def line_shapes(row, pg):
    """the layout row -> (y0_pt, [(indent_pt, length_pt), ...], stats dict).

    `y0_pt` is the intended top of the FIRST LINE'S INK, page pt from the top, and it is the
    top of the annealed text band plus the drawn `y_offset` jitter -- so y_offset keeps its
    old meaning (it still puts ink on row 0 when it is negative and still clips the top) but
    is now a perturbation of a placement the layout chose rather than the placement itself.

    the returned list has one entry per baseline that fits in the band, plus ONE trailing
    off-page entry. \\parshape repeats its last entry forever, so every line past the band
    is set outside the media box and dropped by pdftoppm: overflow clips, at the bottom of
    the text region exactly as it already did at the bottom of the page."""
    mask, energy = region_mask(row, pg)
    start, ln = widest_runs(mask)
    cp, pw, ph = pg.col_pt, pg.w, pg.h
    run_pt = ln * cp
    minw = min_line_w(row)
    live = run_pt >= minw
    band_top, band_h = _longest_true_run(live)
    # A DRAWN MINIMUM WIDTH CAN ASK FOR MORE THAN THE REGION HAS, and when it does every row
    # is dead, the band is empty and the page renders BLANK -- measured at 3.3% before this
    # relaxation. a blank page is the "silently switched an arm off for a page" failure, so
    # the floor gives way rather than the page: halve it until a band exists, down to the
    # absolute floor. `lay_minw_used` is recorded so a page that had to relax says so.
    used = minw
    while band_h == 0 and used > MIN_LINE_W:
        used = max(MIN_LINE_W, used * 0.5)
        band_top, band_h = _longest_true_run(run_pt >= used)
    minw = used

    fs = float(row["font_size"])
    bs = float(row["baselineskip"])
    line_h = fs * float(row["family_body_em"])
    # WHERE IN ITS BAND THE FLOW STARTS. a \parshape'd story is one top-to-bottom flow, so
    # without this a short story always lands against the TOP of its region -- which is the
    # original defect at a smaller scale, and it was measured: 56% of documents had a text
    # band starting at row 0, because a voronoi component of any size usually reaches the
    # top edge. lay_yfrac pushes the first baseline up to 45% of the way down the band and
    # gives that space back to the void; the tail clips at the band bottom, which is the
    # declared overflow policy and is measured. it is drawn from the seed and does not know
    # how long the story is.
    y0 = band_top + float(row["lay_yfrac"]) * band_h + float(row["y_offset"])

    shapes = []
    if band_h > 0:
        n = int(min(MAX_PARSHAPE_LINES,
                    max(1, int(np.ceil((band_top + band_h - y0) / max(bs, 1e-3))) + 1)))
        bot = band_top + band_h
        for i in range(n):
            top = y0 + i * bs
            if top >= bot:
                break
            # \parshape entries are POSITIONAL -- entry i governs line i and there is no
            # way to skip one -- so a line whose ink band falls partly or wholly outside
            # the text band still gets an entry, taken from the nearest rows inside it.
            # a negative y0 puts line 0 above the page, where it is clipped by the media
            # box; that is the existing top-clip regime and it must not stop the loop.
            r0 = int(np.clip(np.floor(top), band_top, bot - 1))
            r1 = int(np.clip(np.ceil(top + line_h), r0 + 1, bot))
            # the line's box has to fit the region over its WHOLE ink height, so the
            # interval is the intersection of the rows it covers, not the run at its
            # baseline. that is what keeps ascenders and descenders inside the shape.
            lo = float(start[r0:r1].max()) * cp
            hi = float((start[r0:r1] + ln[r0:r1]).min()) * cp
            if hi - lo < minw:
                # a waist too narrow for the whole line box: fall back to the run at the
                # line's own centre row, which is live by construction inside the band.
                m = (r0 + r1) // 2
                lo = float(start[m]) * cp
                hi = lo + float(ln[m]) * cp
            shapes.append((lo, max(minw, hi - lo)))
    if not shapes:
        # degenerate anneal (every cell void inside the margins). one full-width line, then
        # the off-page entry: the page renders as near-empty and `n_lines` records it. it is
        # not resampled -- a rejection loop here would be the layout adapting to itself.
        shapes.append((float(row["x_offset"]), max(minw, float(row["column_w"]))))
    shapes.append((OFF_PAGE_INDENT_EM * pg.w, MIN_LINE_W))

    area = float(mask.mean())
    void = ~mask
    vy = float(np.repeat(np.arange(ph, dtype=np.float64), MASK_COLS
                         ).reshape(ph, MASK_COLS)[void].mean() / ph) \
        if void.any() else 0.5
    stats = {"lay_area": area, "lay_void_cy": vy, "lay_minw_used": float(minw),
             "lay_band_top": float(band_top),
             "lay_band_h": float(band_h), "lay_energy": float(energy),
             "lay_lines": float(len(shapes) - 1)}
    return y0, shapes, stats


def parshape_tex(shapes, aspect):
    """the \\parshape primitive for `shapes`, in the PRE-SCALEBOX coordinate system.

    the body is set into a minipage of width page_w/aspect and then \\scalebox{aspect}[1.0]
    squeezes it back to page_w, so every horizontal length here is divided by aspect and
    lands where the mask says after the scale."""
    a = max(1e-3, float(aspect))
    return ("\\parshape %d " % len(shapes)) + " ".join(
        "%.3fbp %.3fbp" % (i / a, w / a) for i, w in shapes)


LAYOUT_SHAPE_SPEC = {
    "mechanism": "voronoi cells over an integer arnold-cat-map point set, labelled "
                 "text/void, annealed to a per-document objective, rendered as \\parshape",
    "mask_raster": {"rows": "page_h (per document)", "cols": MASK_COLS,
                    "col_pt": "page_w / MASK_COLS (per document)"},
    "min_line_w_pt": {"absolute_floor": MIN_LINE_W,
                      "effective": "max(floor, lay_minw * column_w)",
                      "why": "a 28pt-only floor let the region hand the flow an 80pt column "
                             "inside a declared 272pt one, and the block became pages tall"},
    "objective": {"terms": ["area", "text_centroid", "spread", "anisotropy"],
                  "weights": [W_AREA, W_CENT, W_SPREAD, W_ANISO],
                  "targets": "drawn per document: lay_fill, (lay_cx, lay_cy), lay_spread, "
                             "lay_aniso",
                  "samples": 256,
                  "note": "evaluated on a jittered stratified sample; the objective is a "
                          "set of low-order moments and moments converge on 256 points. "
                          "the full raster is built once, after annealing."},
    "anneal": {"iters": SA_ITERS, "temp": [SA_T0, SA_T1], "step": [SA_STEP0, SA_STEP1],
               "p_site_move": SA_MOVE_SITE, "schedule": "geometric"},
    "sites": {"map": "(x,y) -> (2x+y, x+y) mod 2**53", "seed": "splitmix64(lay_key)",
              "burn": "lay_burn", "count": "lay_sites",
              "note": "exact integer arithmetic; identical on every platform"},
    "overflow": "the last \\parshape entry is off the media box, so a story that outruns "
                "its text region clips exactly as one that outruns the page does",
    "reads_the_text": False,
}

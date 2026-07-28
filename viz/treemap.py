"""AREA-PROPORTIONAL LAYOUT.  One cell per parameter tensor, area == parameter count.

Why this view exists
--------------------
The depth x step field gives every tensor a row of identical height, so a 768-element
norm and a 590k-element weight matrix occupy the same ink.  That is a lie about the
model: it is the flaw this module fixes.  Here the AREA of a cell is the tensor's
parameter count, so what dominates the picture is what dominates the parameter vector.

What is laid out
----------------
Two levels, both squarified (Bruls, Huizing & van Wijk 2000):

  * the OUTER level is the parameter GROUP, area = the group's total parameter count,
    laid out IN THE GIVEN GROUP ORDER rather than sorted by size.  Position is
    semantic at this level -- decoder_borrowed and decoder_other go first because
    they are the experiment -- and the cost is a worse aspect ratio for the groups,
    which is the right trade for a fixed, learnable arrangement.  Sorting groups by
    size would move them between runs.
  * the INNER level is the tensor, sorted by parameter count descending (ties broken
    by name, so the layout is a pure function of the tensor set).  Position within a
    group is NOT semantic, so it is free to be sorted for aspect ratio.

Tiny tensors
------------
A cell smaller than `min_area_frac` of the whole is not drawn on its own: below some
size a cell is fewer pixels than its own border and is worse than nothing.  Those
tensors are POOLED into one "n small tensors" cell per group, whose area is their
combined parameter count, so no parameter ever leaves the picture -- the areas still
sum to the whole model.  What happens to the pooled cell's DATA is a question for the
view that builds the field (see viz/views.py: row histograms pool as counts, which is
exact; scalars pool as a parameter-count-weighted geometric mean, which is the right
average for a quantity displayed on a log ramp).

The layout is resolution-independent.  A cell's INTERNAL resolution is not decided
here and is not decided by any caller: the treemap hands the shader a viewport, and
the shader's exact in-fragment area-average decides how much of the cell's field
survives into however many pixels the cell got.  A cell 64 px tall shows all 64
histogram bins; a cell 3 px tall shows their area-average in 3 bands; a 1 px cell
shows the band mean.  That degradation is the encoding's, not a special case.
"""

import math
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Cell:
    """One drawn rectangle.

    rect  : (x0, y0, x1, y1) in [0, 1]^2 of the panel, y measured from the TOP.
    band  : the cell's index; the field's rows for this cell are
            [band * band_rows, (band + 1) * band_rows).
    """
    key: str
    label: str
    group: str
    numel: int
    members: tuple          # tensor NAMES pooled into this cell (1, or many)
    rect: tuple
    band: int = -1

    @property
    def pooled(self):
        return len(self.members) > 1

    def px_rect(self, width, height):
        """-> (x0, y0, x1, y1) integer pixels, half-open, never empty.

        HALF-UP, not python's round().  Python rounds a tie to even and JavaScript's
        Math.round rounds a tie up, and a treemap edge lands on an exact .5 often
        enough that the two targets disagreed on ~4% of pixels -- a whole column of
        one cell painted as its neighbour.  The two targets must pick the same
        pixel, so both use floor(x + 0.5).
        """
        x0 = int(math.floor(self.rect[0] * width + 0.5))
        y0 = int(math.floor(self.rect[1] * height + 0.5))
        x1 = max(x0 + 1, int(math.floor(self.rect[2] * width + 0.5)))
        y1 = max(y0 + 1, int(math.floor(self.rect[3] * height + 0.5)))
        return (min(x0, width - 1), min(y0, height - 1),
                min(x1, width), min(y1, height))


def _worst(row, side):
    """The worst aspect ratio in a row of already-area-scaled cells."""
    s = math.fsum(row)
    if s <= 0:
        return float("inf")
    mx, mn = max(row), min(row)
    if mn <= 0:
        return float("inf")
    s2 = s * s
    return max(side * side * mx / s2, s2 / (side * side * mn))


def squarify(areas, rect):
    """Squarified treemap.  -> [(x0, y0, x1, y1)] in the ORDER GIVEN.

    Areas are proportional, not absolute: they are scaled to fill `rect` exactly.
    The returned rectangles tile `rect` with no gaps and no overlaps (up to float
    rounding), which is what makes "area is the parameter count" a true statement
    about the picture rather than an approximate one.
    """
    areas = [float(a) for a in areas]
    assert areas, "squarify needs at least one area"
    assert all(a > 0 for a in areas), \
        f"every treemap area must be positive; got min {min(areas)}"
    x0, y0, x1, y1 = (float(v) for v in rect)
    w, h = x1 - x0, y1 - y0
    assert w > 0 and h > 0, f"degenerate treemap rect {rect}"
    total = math.fsum(areas)
    scaled = [a * w * h / total for a in areas]

    out = [None] * len(scaled)
    i = 0
    while i < len(scaled):
        side = min(w, h)
        row = [scaled[i]]
        j = i + 1
        while j < len(scaled) and _worst(row + [scaled[j]], side) <= _worst(row, side):
            row.append(scaled[j])
            j += 1
        rs = math.fsum(row)
        if w >= h:
            dx = rs / h
            yy = y0
            for k, a in enumerate(row):
                dy = a / dx if dx > 0 else 0.0
                out[i + k] = (x0, yy, x0 + dx, yy + dy)
                yy += dy
            out[i + len(row) - 1] = (out[i + len(row) - 1][0],
                                     out[i + len(row) - 1][1],
                                     out[i + len(row) - 1][2], y0 + h)
            x0, w = x0 + dx, w - dx
        else:
            dy = rs / w
            xx = x0
            for k, a in enumerate(row):
                dx2 = a / dy if dy > 0 else 0.0
                out[i + k] = (xx, y0, xx + dx2, y0 + dy)
                xx += dx2
            out[i + len(row) - 1] = (out[i + len(row) - 1][0],
                                     out[i + len(row) - 1][1],
                                     x0 + w, out[i + len(row) - 1][3])
            y0, h = y0 + dy, h - dy
        i = j
    return out


REST_KEY = "::rest"


def min_area_frac_for(out_w, out_h, min_px=16):
    """The pooling floor that gives every drawn cell at least `min_px` pixels.

    THE LAYOUT IS RESOLUTION-INDEPENDENT; THE POOLING FLOOR IS NOT, deliberately.
    At a 118x50 terminal budget a cell holding 0.01% of the parameters is a fifth
    of a pixel: drawing it is a rounding artifact, and drawing it at a forced
    minimum size would overstate it.  So the terminal target summarises the model
    more coarsely than the browser does, by pooling more.  Both targets state the
    floor they used, and a pooled cell never drops a parameter -- the areas still
    sum to the whole model.
    """
    return float(min_px) / max(float(out_w) * float(out_h), 1.0)


def plan(names, groups, numel, group_order, min_area_frac=1.0 / 400.0,
         rect=(0.0, 0.0, 1.0, 1.0)):
    """The layout.  -> [Cell], in draw order, bands assigned.

    `names`/`groups`/`numel` are parallel per-tensor sequences; `group_order` fixes
    the outer arrangement (focus groups first).  A group with no tensors is skipped
    entirely rather than drawn empty -- that is how an arm with no mtp_head, or a
    run with no srvq codec, lays out without a hole.
    """
    assert len(names) == len(groups) == len(numel), "parallel sequences must match"
    total = float(sum(int(n) for n in numel))
    assert total > 0, "every tensor has zero parameters; nothing to lay out"

    per_group = {}
    for nm, g, ne in zip(names, groups, numel):
        per_group.setdefault(g, []).append((str(nm), int(ne)))
    present = [g for g in group_order if per_group.get(g)]
    assert present, f"none of {list(group_order)} contains a tensor"

    outer = squarify([sum(ne for _, ne in per_group[g]) for g in present], rect)

    cells = []
    for g, grect in zip(present, outer):
        items = sorted(per_group[g], key=lambda t: (-t[1], t[0]))
        big = [it for it in items if it[1] / total >= min_area_frac]
        small = [it for it in items if it[1] / total < min_area_frac]
        entries = [(nm, ne, (nm,)) for nm, ne in big]
        if small:
            entries.append((f"{g}{REST_KEY}", sum(ne for _, ne in small),
                            tuple(nm for nm, _ in small)))
        if not entries:                       # the whole group is below the floor
            entries = [(f"{g}{REST_KEY}", sum(ne for _, ne in items),
                        tuple(nm for nm, _ in items))]
        inner = squarify([e[1] for e in entries], grect)
        for (key, ne, members), r in zip(entries, inner):
            label = (f"{len(members)} small tensors" if len(members) > 1 else key)
            cells.append(Cell(key=key, label=label, group=g, numel=int(ne),
                              members=members, rect=tuple(float(v) for v in r)))
    return tuple(replace(c, band=i) for i, c in enumerate(cells))


def group_rects(cells):
    """-> [(group, (x0, y0, x1, y1))] the bounding box of each group's cells, in
    layout order.  The chrome draws its separators on these, never inside a cell."""
    out, seen = [], {}
    for c in cells:
        if c.group not in seen:
            seen[c.group] = len(out)
            out.append([c.group, list(c.rect)])
        r = out[seen[c.group]][1]
        r[0] = min(r[0], c.rect[0])
        r[1] = min(r[1], c.rect[1])
        r[2] = max(r[2], c.rect[2])
        r[3] = max(r[3], c.rect[3])
    return [(g, tuple(r)) for g, r in out]


def union_tensors(runs):
    """The tensor set to lay out, over one or more arms.  -> (names, groups, numel)

    The layout is computed ONCE from the union and reused for every arm, so a cell
    is in the SAME PLACE in every panel.  That is the whole basis of the comparison:
    two runs' drift are two objects drawn adjacently, and the reader's eye does the
    differencing.  An elementwise difference is deliberately not offered -- under
    different initialisations the learned features permute, so theta_A - theta_B is
    not a meaningful object even where it is computable.
    """
    names, groups, numel = [], [], []
    seen = {}
    for r in runs:
        ne = r.numel()
        for i, nm in enumerate(r.tensor_names):
            g = r.group_of(i)
            if nm in seen:
                j = seen[nm]
                assert groups[j] == g, \
                    f"{nm} is in group {groups[j]} in one arm and {g} in another"
                assert numel[j] == int(ne[i]), \
                    f"{nm} has {numel[j]} parameters in one arm and {int(ne[i])} " \
                    f"in another; the layout cannot be shared"
                continue
            seen[nm] = len(names)
            names.append(nm)
            groups.append(g)
            numel.append(int(ne[i]))
    return tuple(names), tuple(groups), tuple(numel)

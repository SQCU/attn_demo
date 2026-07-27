#!/usr/bin/env python
# page.py -- the page, as a value. Geometry lives here and nowhere else.
#
# WHY THIS MODULE EXISTS. `PAGE_W, PAGE_H = 320, 960` were module globals in image_arms,
# re-exported by page_layout and by the corpus builder, and read from 59 places across the
# three. Everything derived from them -- the 3x subpixel render width, the mask column
# width, the LaTeX geometry line, the pdftoppm scale arguments -- was recomputed inline at
# each site. That arrangement has exactly one page size in it, and the only way to add a
# second was to thread two more scalars through 59 call sites, which is the same design
# defect one size larger.
#
# So the page is an object with its derived quantities on it, and it is passed. A function
# that needs to know how wide the page is takes a Page; there is no global to read and no
# default to fall back to, because a default page size is what made every render 320x960
# while the specification said the shapes were drawn.
#
# THE DRAW. Shapes are SAMPLEABLE -- a distribution, not a table. The span runs 1:4 through
# 4:1 and reaches the integer ratios; it also produces non-integer ones, which one draw does
# because the ratio is continuous. Nominal area stays 320x960 = 307,200 px with +/-75% of
# room, and nothing falls below 32x32, which is one coefficient block and the floor at which
# an image stops being an image and becomes a sparse pad.
#
# NOTHING IS SNAPPED -- not to 64, not to 16, not to 8. An earlier draft rounded every side
# to a multiple of 64 "so wavelet levels=6 and patch=16 both divide", which is a size
# requirement wearing the costume of a convenience: a codec that needs it cannot encode an
# image and that same image with a three-pixel border. wavelets.py is critically sampled at
# every level for any h and w, and arbfield tokenises by Morton runs whose final run is
# simply short, so nothing downstream wants divisibility.
#
# WHY LOG-UNIFORM IN THE RATIO. Aspect is a ratio, so its natural measure is multiplicative:
# uniform on [1/4, 4] would put three quarters of the mass on landscape. Uniform in log r
# makes 2:1 and 1:2 equally likely and 4:1 and 1:4 equally rare.

import math
from dataclasses import dataclass

import numpy as np

SUBPX = 3                 # horizontal subpixel samples per pixel: the R, G, B emitters
MASK_COLS = 160           # resolution of the LAYOUT MASK, not of the page. Fixed while the
                          # page varies, so the annealing cost does not depend on the draw
                          # and a wider page simply gets wider mask columns.

NOMINAL_W, NOMINAL_H = 320, 960
NOMINAL_AREA = NOMINAL_W * NOMINAL_H          # 307,200 px, the operating point
AREA_LO, AREA_HI = 0.25, 1.75                 # +/-75% of nominal AREA
RATIO_LO, RATIO_HI = 0.25, 4.0                # 1:4 .. 4:1, as w/h
MIN_SIDE = 32                                 # one 32x32 coefficient block
SHAPE_SALT = 0x9E3779B97F4A7C15


@dataclass(frozen=True)
class Page:
    """One document's page geometry, in pt -- which is px, because the corpus renders at
    72 dpi and the two units coincide. Hashable and frozen so it can key a render batch:
    LaTeX's `geometry` sets one media box per document, so pages of different sizes cannot
    share a multipage run and must be grouped."""

    w: int
    h: int

    @property
    def render_w(self):
        """width of the coverage raster: SUBPX samples per pixel across."""
        return self.w * SUBPX

    @property
    def render_h(self):
        return self.h

    @property
    def col_pt(self):
        """width of one layout-mask column, in pt."""
        return self.w / MASK_COLS

    @property
    def shape(self):
        return (self.h, self.w)

    @property
    def area(self):
        return self.w * self.h

    @property
    def ratio(self):
        return self.w / self.h

    @property
    def short_side(self):
        return min(self.w, self.h)

    def latex_geometry(self):
        return f"paperwidth={self.w}bp,paperheight={self.h}bp,margin=0pt"

    @classmethod
    def from_row(cls, row):
        """the page recorded in a layout row. The draw is stored in the npz as two int32
        columns so a shard is self-describing, and rebuilt here wherever a Page is wanted."""
        return cls(int(row["page_w"]), int(row["page_h"]))

    def __str__(self):
        return f"{self.w}x{self.h}"


NOMINAL = Page(NOMINAL_W, NOMINAL_H)


def sample(n, seed):
    """n draws -> [Page]. Pure function of (n, seed), like every other draw in the corpus."""
    rng = np.random.default_rng((int(seed) ^ SHAPE_SALT) & 0xFFFFFFFFFFFFFFFF)
    ratio = np.exp(rng.uniform(math.log(RATIO_LO), math.log(RATIO_HI), n))
    area = NOMINAL_AREA * rng.uniform(AREA_LO, AREA_HI, n)
    w = np.rint(np.sqrt(area * ratio)).astype(np.int64)
    h = np.rint(np.sqrt(area / ratio)).astype(np.int64)
    # The floor binds only at the extreme corner (smallest area x hardest ratio); raising a
    # side there moves that page off its drawn ratio rather than off the page-ness of being
    # a page, which is the correct thing to give up.
    w = np.maximum(w, MIN_SIDE)
    h = np.maximum(h, MIN_SIDE)
    return [Page(int(a), int(b)) for a, b in zip(w, h)]


if __name__ == "__main__":
    pages = sample(200000, seed=1)
    r = np.array([p.ratio for p in pages])
    a = np.array([p.area for p in pages]) / NOMINAL_AREA
    sides = np.array([[p.w, p.h] for p in pages])
    print(f"  {len(pages):,} draws, nominal {NOMINAL}")
    print(f"  ratio w:h   {r.min():.3f} .. {r.max():.3f}   median {np.median(r):.3f}"
          f"   (spec 0.25 .. 4.0)")
    print(f"  area/nom    {a.min():.3f} .. {a.max():.3f}   median {np.median(a):.3f}"
          f"   (spec 0.25 .. 1.75)")
    print(f"  sides       {sides.min()} .. {sides.max()}   (floor {MIN_SIDE}, "
          f"below it: {int((sides < MIN_SIDE).sum())})")
    for lo, hi, name in ((3.5, 4.01, "near 4:1"), (0.24, 0.29, "near 1:4"),
                         (0.98, 1.02, "near 1:1")):
        print(f"  {name:<9} {int(((r >= lo) & (r <= hi)).sum()):>7} draws")
    div = ((sides[:, 0] % 64 == 0) & (sides[:, 1] % 64 == 0)).mean()
    print(f"  both sides divisible by 64: {100 * div:.3f}%  (nothing is snapped)")
    print(f"  distinct shapes: {len({p.shape for p in pages}):,}")

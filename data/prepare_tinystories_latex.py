# prepare_tinystories_latex.py -- tinystories text -> latex-rendered raster pairs
#
# the task: encoder reads a story snippet as raw ascii tokens, decoder must EMIT THE
# PICTURE of that text -- 128x30 px, 1-bit, rendered by actual pdflatex like civilized
# people. each row of 128 px packs into 16 bytes; 30 rows = 480 image tokens per page,
# each token a byte value 0..255 offset by +256 into the shared vocab (ascii 0-255,
# image patches 256-511, pad 1024, eos 1025 -- mk2 special ids untouched).
#
# pipeline: download TinyStories-train.txt (hf hub) -> snippet + latex-escape ->
# batched pdflatex/lualatex (one page per snippet, ~1000 pages/doc) -> pdftoppm -mono ->
# P4 PBM parse (pure numpy) -> pairs.npz {enc_tokens [N,96] int16, img_tokens [N,481]
# int16, split [N] int8, plus the per-document layout draws described below}.
#
# ---- LAYOUT IS SAMPLED PER DOCUMENT -----------------------------------------------
# the first version of this script rendered every snippet with ONE rigid layout: 6pt
# cmtt, 7pt leading, 1pt margin, origin pinned to the top of the page. measured over
# 4000 samples that produced a target stream where rows 0-5, 11-12, 18-19 and 25-29
# were blank in 100% of samples, the ink sat on a fixed 7-row pitch, and 76.7% of all
# 480 image tokens were the single byte value 0. a downstream auxiliary-objective study
# anchored on rows that are blank in every sample and therefore measured nothing.
#
# the ENGINEERING invariants are load-bearing and unchanged: the page is still 128x30,
# the decoder row is still exactly 480 image tokens + EOS, dtypes and shapes are fixed,
# nothing about the output is data-dependent (this codebase's performance story is
# static shapes and no recompiles).
#
# the STATISTICAL invariants inside that fixed frame are gone. every document draws its
# own font family/series/shape, font size, leading, horizontal condensation (aspect),
# vertical origin, horizontal margins and snippet length from the documented
# distributions in LAYOUT_SPEC below, seeded off --seed so a run is reproducible from
# the recorded seed alone. the draws are recorded in the npz (one compact fixed-width
# array per parameter) so downstream analysis can condition on them -- e.g. a
# rate-distortion sweep asking whether error concentrates at small font sizes, which is
# impossible if the draws are not recorded.
#
# ---- THE TALL FAMILY IS AN ADVERSARY, NOT A DECORATION -----------------------------
# measuring the OLD corpus invites a conclusion like "glyphs are 4-5px tall and 4-6px
# wide, so the natural tokenizer tile is about one character cell". that is a
# hand-designed inductive bias fitted to one font at one size. rather than argue about
# tile size, the mixture contains data that makes the assumption false:
#
#   * family "tall" is a synthesized TrueType face (built here, in this file, by
#     fontTools -- see build_tall_font) whose entire alphabet is drawn on a 5:1-or-taller
#     grid: an x-height glyph's bounding box is 2000 x 357 font units (5.6:1) and an
#     ascender+descender glyph is ~3900 x 250 (15:1). it is a DIFFERENT STROKE TOPOLOGY,
#     not
#     a squashed Computer Modern.
#   * a continuous per-document `aspect_scale` anisotropically condenses EVERY family
#     horizontally (typeset at column_w/aspect, then \scalebox{aspect}[1.0]) so aspect
#     ratio is a sweepable knob rather than a binary normal/weird switch.
#
# if a tiling scheme only works for squat 4-5px glyphs, this mixture breaks it visibly
# in training instead of the limitation living unstated inside a constant.
#
# needs on the render box: texlive-latex-base texlive-latex-extra texlive-fonts-recommended
# texlive-luatex (lualatex + luaotfload) texlive-xetex (fontspec) poppler-utils, and
# fonttools in the python env.
# usage: uv run python data/prepare_tinystories_latex.py --num_stories 200000 --workers 14

import argparse
import json
import math
import os
import re
import subprocess
import tempfile

import numpy as np

# ---- geometry / token space ------------------------------------------------------
PAGE_W, PAGE_H = 128, 30          # px at 72dpi == pt
ROW_BYTES = PAGE_W // 8           # 16
IMG_TOKENS = ROW_BYTES * PAGE_H   # 480
IMG_TOKEN_BASE = 256
ENC_LEN = 96
SNIPPET_CHARS = 96                # hard cap: the encoder row is ENC_LEN wide, and the
                                  # encoder must see EXACTLY the text that was drawn.
PAD_ID = 1024
EOS_ID = 1025
BATCH_PAGES = 1000

# ==================================================================================
# the tall-narrow typeface, synthesized here so the corpus does not depend on a font
# that happens to be installed. skeleton strokes in a unit box, stroked to a fixed
# width, emitted as TrueType contours.
#
#   unit box: x in [0,1] -> [TALL_X0, TALL_X1] font units
#             y in [0,1] -> [0, TALL_BODY]  (x-height band; 0 is the baseline)
#             y = 1.55   -> ascender top,  y = -0.45 -> descender bottom
# ==================================================================================
TALL_UPM = 1000
TALL_X0, TALL_X1 = 20, 220        # ink box: 200 units wide
TALL_ADV = 320                    # advance width (monospaced). the 120-unit sidebearing
                                  # is deliberate: with a tight sidebearing adjacent
                                  # glyphs TOUCH at these point sizes and merge into one
                                  # wide connected component, which drags the MEASURED
                                  # component aspect of the family down even though every
                                  # glyph is drawn tall. wide sidebearings keep the
                                  # letterforms separable in the raster, which is the
                                  # property the family exists for.
TALL_BODY = 1900                  # x-height band, font units
TALL_STEM = 100                   # stroke width, font units
TALL_SLANT = 0.03                 # italic shear.
# THE ARITHMETIC THAT FIXES THESE NUMBERS, because getting it wrong is easy and silent:
# a glyph's BOUNDING BOX is the ink box plus the stroke width plus the shear, not the
# ink box. an x-height glyph such as 'o' measures
#     h = TALL_BODY + TALL_STEM                     = 2000
#     w = (TALL_X1-TALL_X0) + TALL_STEM + TALL_SLANT*TALL_BODY = 357
# i.e. 5.6 : 1, and an ascender+descender glyph such as 'f' is (2995+905)/~250 = 15 : 1.
# an earlier cut of this face used TALL_BODY=1100 and measured 3.1:1 -- it looked right
# in the ink box and was wrong in the bbox. the unit test asserts the bbox, not the box.
#
# JUDGEMENT CALL 1, worth reviewing: a steep italic slant is geometrically INCOMPATIBLE
# with a 5:1 bounding box. shearing by s widens a glyph's bbox by s*height, so a slant
# of 0.35 on a 2995-unit ascender adds 1048 units of width and drags the measured aspect
# of 'l' from ~15:1 to ~3:1 -- it would defeat the entire purpose of the family. the
# aspect target wins: slant is 0.03, and the "long flowing f/l" character comes from
# exaggerated extenders and terminal curls instead of from shear.
#
# JUDGEMENT CALL 2: 5:1 at a 30px page raster forces the point size UP, not down. a
# counter (the hole in an 'o') needs ~1px and each stem needs ~1px, so a glyph is at
# least 3px wide, so 5:1 needs >=15px of height -- half the page for one lowercase
# letter. that is why the tall family is set 7-12pt while the CM families are 5-9pt, and
# it is exactly the geometry that a "one tile per character cell" tokenizer cannot
# represent.
TALL_ASC, TALL_DESC = 2995, -905   # 1.55*BODY+50, -0.45*BODY-50

# stroke DSL: "L x1 y1 x2 y2" line | "A cx cy rx ry a0 a1" elliptical arc (degrees)
# | "D x y" dot. semicolon separated. coordinates in the unit box above.
_TALL_GLYPHS = {
    # --- lowercase: x-height band 0..1, ascenders to 1.55, descenders to -0.45 ------
    "a": "A .5 .5 .42 .5 0 360; L .92 0 .92 1",
    "b": "L .08 0 .08 1.55; A .5 .5 .42 .5 0 360",
    "c": "A .5 .5 .42 .5 40 320",
    "d": "A .5 .5 .42 .5 0 360; L .92 0 .92 1.55",
    "e": "A .5 .5 .42 .5 -15 300; L .08 .5 .92 .5",
    "f": "L .5 -.45 .5 1.4; A .72 1.4 .22 .15 90 190; L .15 .7 .85 .7",
    "g": "A .5 .5 .42 .5 0 360; L .92 1 .92 -.25; A .6 -.25 .32 .2 180 360",
    "h": "L .08 0 .08 1.55; A .5 .65 .42 .35 0 180; L .92 0 .92 .65",
    "i": "L .5 0 .5 1; D .5 1.35",
    "j": "L .5 1 .5 -.25; A .25 -.25 .25 .2 180 360; D .5 1.35",
    "k": "L .08 0 .08 1.55; L .92 1 .08 .4; L .4 .6 .92 0",
    "l": "L .5 0 .5 1.55; A .72 .12 .22 .12 180 270",
    "m": "L .05 0 .05 1; A .3 .65 .25 .35 0 180; L .55 0 .55 .65;"
         " A .77 .65 .22 .35 0 180; L .98 0 .98 .65",
    "n": "L .08 0 .08 1; A .5 .65 .42 .35 0 180; L .92 0 .92 .65",
    "o": "A .5 .5 .42 .5 0 360",
    "p": "L .08 -.45 .08 1; A .5 .5 .42 .5 0 360",
    "q": "A .5 .5 .42 .5 0 360; L .92 -.45 .92 1",
    "r": "L .08 0 .08 1; A .5 .65 .42 .35 60 180",
    "s": "A .5 .72 .4 .28 -30 190; A .5 .28 .4 .28 150 370",
    "t": "L .5 0 .5 1.45; L .12 1 .88 1",
    "u": "L .08 1 .08 .35; A .5 .35 .42 .35 180 360; L .92 0 .92 1",
    "v": "L .05 1 .5 0; L .5 0 .95 1",
    "w": "L .02 1 .26 0; L .26 0 .5 .7; L .5 .7 .74 0; L .74 0 .98 1",
    "x": "L .05 1 .95 0; L .05 0 .95 1",
    "y": "L .05 1 .5 0; L .95 1 .2 -.45",
    "z": "L .05 1 .95 1; L .95 1 .05 0; L .05 0 .95 0",
    # --- uppercase: full 0..1.55 band ---------------------------------------------
    "A": "L .5 1.55 .05 0; L .5 1.55 .95 0; L .2 .5 .8 .5",
    "B": "L .08 0 .08 1.55; A .45 1.16 .45 .39 -90 90; A .45 .39 .5 .39 -90 90",
    "C": "A .5 .775 .42 .775 40 320",
    "D": "L .08 0 .08 1.55; A .45 .775 .47 .775 -90 90",
    "E": "L .08 0 .08 1.55; L .08 1.55 .9 1.55; L .08 .78 .75 .78; L .08 0 .9 0",
    "F": "L .08 0 .08 1.55; L .08 1.55 .9 1.55; L .08 .78 .75 .78",
    "G": "A .5 .775 .42 .775 40 320; L .5 .55 .92 .55; L .92 .55 .92 .2",
    "H": "L .08 0 .08 1.55; L .92 0 .92 1.55; L .08 .78 .92 .78",
    "I": "L .5 0 .5 1.55",
    "J": "L .8 1.55 .8 .35; A .45 .35 .35 .3 180 360",
    "K": "L .08 0 .08 1.55; L .92 1.55 .08 .6; L .35 .85 .92 0",
    "L": "L .08 0 .08 1.55; L .08 0 .92 0",
    "M": "L .05 0 .05 1.55; L .05 1.55 .5 .5; L .5 .5 .95 1.55; L .95 0 .95 1.55",
    "N": "L .08 0 .08 1.55; L .08 1.55 .92 0; L .92 0 .92 1.55",
    "O": "A .5 .775 .42 .775 0 360",
    "P": "L .08 0 .08 1.55; A .45 1.16 .47 .39 -90 90",
    "Q": "A .5 .775 .42 .775 0 360; L .6 .4 .95 -.15",
    "R": "L .08 0 .08 1.55; A .45 1.16 .47 .39 -90 90; L .4 .78 .92 0",
    "S": "A .5 1.16 .4 .39 -30 190; A .5 .39 .4 .39 150 370",
    "T": "L .5 0 .5 1.55; L .05 1.55 .95 1.55",
    "U": "L .08 1.55 .08 .45; A .5 .45 .42 .45 180 360; L .92 .45 .92 1.55",
    "V": "L .05 1.55 .5 0; L .5 0 .95 1.55",
    "W": "L .02 1.55 .26 0; L .26 0 .5 1; L .5 1 .74 0; L .74 0 .98 1.55",
    "X": "L .05 1.55 .95 0; L .05 0 .95 1.55",
    "Y": "L .05 1.55 .5 .75; L .95 1.55 .5 .75; L .5 .75 .5 0",
    "Z": "L .05 1.55 .95 1.55; L .95 1.55 .05 0; L .05 0 .95 0",
    # --- digits: 0..1.4 ------------------------------------------------------------
    "0": "A .5 .7 .42 .7 0 360",
    "1": "L .5 0 .5 1.4; L .2 1.1 .5 1.4",
    "2": "A .5 1.05 .42 .35 200 -20; L .9 1 .05 0; L .05 0 .95 0",
    "3": "A .5 1.05 .4 .35 200 -30; A .5 .35 .4 .35 90 -160",
    "4": "L .85 0 .85 1.4; L .85 1.4 .05 .4; L .05 .4 .95 .4",
    "5": "L .9 1.4 .15 1.4; L .15 1.4 .12 .75; A .5 .4 .42 .4 90 -140",
    "6": "A .5 .4 .42 .4 0 360; A .5 1 .42 .4 90 180",
    "7": "L .05 1.4 .95 1.4; L .95 1.4 .35 0",
    "8": "A .5 1.05 .36 .35 0 360; A .5 .35 .42 .35 0 360",
    "9": "A .5 1 .42 .4 0 360; L .92 1 .92 .3; A .5 .3 .42 .3 180 360",
    # --- punctuation ---------------------------------------------------------------
    ".": "D .5 .1", ",": "D .5 .1; L .5 .1 .35 -.25",
    "'": "L .5 1.55 .42 1.2", '"': "L .32 1.55 .24 1.2; L .68 1.55 .6 1.2",
    "-": "L .15 .55 .85 .55", "_": "L .05 -.3 .95 -.3",
    "!": "L .5 .3 .5 1.55; D .5 .06", "?": "A .5 1.25 .4 .3 200 -30; L .5 .95 .5 .4; D .5 .06",
    ":": "D .5 .1; D .5 .8", ";": "D .5 .8; D .5 .1; L .5 .1 .35 -.25",
    "(": "A .95 .6 .78 .95 120 240", ")": "A .05 .6 .78 .95 -60 60",
    "[": "L .3 -.35 .3 1.55; L .3 1.55 .8 1.55; L .3 -.35 .8 -.35",
    "]": "L .7 -.35 .7 1.55; L .2 1.55 .7 1.55; L .2 -.35 .7 -.35",
    "/": "L .05 -.2 .95 1.55", "\\": "L .05 1.55 .95 -.2",
    "*": "L .5 .9 .5 1.5; L .2 1 .8 1.4; L .2 1.4 .8 1",
    "+": "L .5 .3 .5 1; L .15 .65 .85 .65", "=": "L .15 .45 .85 .45; L .15 .85 .85 .85",
    "<": "L .9 1 .1 .5; L .1 .5 .9 0", ">": "L .1 1 .9 .5; L .9 .5 .1 0",
    "@": "A .5 .5 .42 .5 0 360; A .5 .5 .18 .22 0 360",
    "#": "L .25 0 .35 1.2; L .65 0 .75 1.2; L .1 .4 .9 .4; L .1 .85 .9 .85",
    "$": "A .5 .72 .4 .28 -30 190; A .5 .28 .4 .28 150 370; L .5 -.15 .5 1.3",
    "&": "A .5 1 .35 .35 0 360; L .1 .5 .9 0; L .1 .5 .9 1",
    "%": "A .3 1.1 .22 .28 0 360; A .7 .3 .22 .28 0 360; L .1 0 .9 1.4",
    "^": "L .1 1 .5 1.5; L .5 1.5 .9 1", "~": "L .1 .5 .35 .75; L .35 .75 .65 .45;"
    " L .65 .45 .9 .7",
    "`": "L .35 1.55 .55 1.2", "|": "L .5 -.35 .5 1.55",
    "{": "L .55 -.35 .45 .4; L .45 .4 .2 .6; L .2 .6 .45 .8; L .45 .8 .55 1.55",
    "}": "L .45 -.35 .55 .4; L .55 .4 .8 .6; L .8 .6 .55 .8; L .55 .8 .45 1.55",
}
TALL_CHARS = sorted(_TALL_GLYPHS)   # every printable ascii except space is covered:
                                    # 26+26+10 + the 28 punctuation marks above = 118,
                                    # i.e. all of 33..126. space is a blank advance.


def _stroke_points(spec):
    """stroke DSL -> list of (polyline, closed_dot) in unit coords."""
    polys = []
    for part in spec.split(";"):
        t = part.split()
        if not t:
            continue
        kind, v = t[0], [float(x) for x in t[1:]]
        if kind == "L":
            polys.append([(v[0], v[1]), (v[2], v[3])])
        elif kind == "D":
            polys.append([(v[0], v[1])])          # degenerate: a dot
        elif kind == "A":
            cx, cy, rx, ry, a0, a1 = v
            n = max(6, int(abs(a1 - a0) / 18))
            polys.append([(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
                           cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n)))
                          for i in range(n + 1)])
        else:
            raise ValueError(f"bad stroke op {kind!r}")
    return polys


def _to_units(x, y):
    """unit box -> font units, with the italic shear applied about the baseline."""
    fx = TALL_X0 + x * (TALL_X1 - TALL_X0)
    fy = y * TALL_BODY
    return fx + TALL_SLANT * fy, fy


def build_tall_font(path):
    """draw the tall-narrow face and write a TTF to `path`. deterministic.

    every stroke becomes an axis-independent quadrilateral of width TALL_STEM, plus a
    square cap at each vertex so joints do not open up. all contours are emitted with
    the same winding, so the nonzero fill rule unions them -- no boolean geometry
    needed, which is why this is ~40 lines instead of a font editor."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    def quad(pen, p0, p1, w):
        (x0, y0), (x1, y1) = p0, p1
        dx, dy = x1 - x0, y1 - y0
        ln = math.hypot(dx, dy)
        if ln < 1e-6:
            return
        nx, ny = -dy / ln * w / 2, dx / ln * w / 2
        pen.moveTo((x0 + nx, y0 + ny))
        pen.lineTo((x1 + nx, y1 + ny))
        pen.lineTo((x1 - nx, y1 - ny))
        pen.lineTo((x0 - nx, y0 - ny))
        pen.closePath()

    def cap(pen, p, w):
        x, y = p
        h = w / 2
        pen.moveTo((x - h, y - h))
        pen.lineTo((x - h, y + h))
        pen.lineTo((x + h, y + h))
        pen.lineTo((x + h, y - h))
        pen.closePath()

    names = [".notdef", "space"] + [f"c{i:03d}" for i in range(len(TALL_CHARS))]
    glyphs, metrics = {}, {}
    pen = TTGlyphPen(None)
    glyphs[".notdef"] = pen.glyph()
    metrics[".notdef"] = (TALL_ADV, 0)
    pen = TTGlyphPen(None)
    glyphs["space"] = pen.glyph()
    metrics["space"] = (TALL_ADV, 0)
    cmap = {32: "space"}
    for i, ch in enumerate(TALL_CHARS):
        pen = TTGlyphPen(None)
        for poly in _stroke_points(_TALL_GLYPHS[ch]):
            pts = [_to_units(x, y) for x, y in poly]
            if len(pts) == 1:
                cap(pen, pts[0], TALL_STEM * 1.7)
                continue
            for a, b in zip(pts, pts[1:]):
                quad(pen, a, b, TALL_STEM)
            for p in pts:
                cap(pen, p, TALL_STEM)
        glyphs[names[2 + i]] = pen.glyph()
        metrics[names[2 + i]] = (TALL_ADV, 0)
        cmap[ord(ch)] = names[2 + i]

    fb = FontBuilder(TALL_UPM, isTTF=True)
    fb.setupGlyphOrder(names)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=TALL_ASC, descent=TALL_DESC)
    fb.setupNameTable({"familyName": "TallNarrow", "styleName": "Regular",
                       "psName": "TallNarrow-Regular",
                       "uniqueFontIdentifier": "TallNarrow-Regular-1.0",
                       "fullName": "TallNarrow Regular", "version": "Version 1.0"})
    fb.setupOS2(sTypoAscender=TALL_ASC, sTypoDescender=TALL_DESC, sTypoLineGap=0,
                usWinAscent=TALL_ASC, usWinDescent=-TALL_DESC, sxHeight=TALL_BODY,
                sCapHeight=int(1.55 * TALL_BODY))
    fb.setupPost()
    tmp = path + ".tmp"
    fb.save(tmp)
    os.replace(tmp, path)
    return path


# ---- per-document layout distribution --------------------------------------------
# every field here is drawn independently per document unless noted. the whole block is
# serialised into the npz (key "layout_spec", a json string) so a reader can reconstruct
# the sampling distribution without this file.
#
# CM families are Computer Modern (texlive-fonts-recommended): cmr serif, cmss sans,
# cmtt typewriter, rendered by pdflatex. arbitrary point sizes are legal because of
# \usepackage{fix-cm}; the stock .fd files only ship discrete design sizes and would
# silently substitute (ask for 5pt cmss, get 8pt), which would make the RECORDED
# font_size a lie.
#
# series/shape are drawn per family from the combinations that actually exist in CM, so
# no draw ever triggers a font substitution:
#   cmr : m/n m/it bx/n bx/it   (cmr, cmti, cmbx, cmbxti)
#   cmss: m/n m/sl bx/n         (cmss, cmssi, cmssbx -- OT1 sans has a SLANTED shape,
#                                not an italic one; asking for m/it silently gets m/sl,
#                                which would make the recorded font_shape a lie, so the
#                                draw asks for sl directly. no bold italic sans exists.)
#   cmtt: m/n m/it              (cmtt, cmitt -- CM typewriter has no bold)
#   tall: m/n                   (one synthesized face, rendered by lualatex+fontspec)
FAMILIES = ["cmr", "cmss", "cmtt", "tall"]
# MIXTURE WEIGHTS. tall gets 0.25 -- a quarter of the corpus, deliberately the same
# order as each CM family and not a token 2-5%. the point of the family is that anything
# downstream which assumes character-cell-sized glyphs fails on a QUARTER of the data,
# which shows up in a training curve; at 3% it would sit inside the noise and the
# assumption would survive. it is not larger than a CM family because the CM families
# are what the encoder-side task is actually about, and lualatex costs ~5x pdflatex per
# page (see the timing note in the report), so 0.25 also bounds the render budget.
FAMILY_P = [0.27, 0.24, 0.24, 0.25]
FAMILY_VARIANTS = {                      # (series, shape) -> weight
    "cmr":  [("m", "n", 0.55), ("m", "it", 0.2), ("bx", "n", 0.15), ("bx", "it", 0.1)],
    "cmss": [("m", "n", 0.6), ("m", "sl", 0.2), ("bx", "n", 0.2)],
    "cmtt": [("m", "n", 0.75), ("m", "it", 0.25)],
    "tall": [("m", "n", 1.0)],
}
FAMILY_ENGINE = {"cmr": "pdflatex", "cmss": "pdflatex", "cmtt": "pdflatex",
                 "tall": "lualatex"}
# 5pt is the smallest size whose CM strokes survive the 1-bit 72dpi threshold as
# glyphs rather than dropout; 9pt cmtt is ~27 characters per 128pt line, so a 96-char
# snippet needs 4 lines -- at 9pt+ leading that is 36pt+ on a 30pt page, i.e. the
# largest CM sizes are the ones that fill and overflow the raster. half-point steps
# give 9 distinct CM sizes.
# the tall face is set 7-12pt instead, because its glyph box is 2.0-3.9 em TALL and only
# 0.36 em wide: at 10pt a tall stem is 1.0px, an x-height glyph is 20px and an ascender
# glyph is 30px -- the whole page height for ONE character, which is precisely the
# geometry that a character-cell tile cannot represent. below 7pt the 100-unit stem falls
# under 0.7px and thresholds away.
FONT_SIZES = {"cmr": [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0],
              "cmss": [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0],
              "cmtt": [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0],
              "tall": [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]}
# vertical extent of the first line's ink above its baseline, in em, per family. used to
# turn the drawn "top of ink" into the TeX baseline lift, so y_offset means the same
# thing for a 6pt cmr line and a 14pt tall line.
FAMILY_ASCENT_EM = {"cmr": 0.75, "cmss": 0.75, "cmtt": 0.75,
                    "tall": (1.55 * TALL_BODY) / TALL_UPM}
LEADING_LO, LEADING_HI = 0.95, 1.60      # baselineskip = leading_ratio * font_size.
                                         # <1 lets consecutive lines' ink touch/merge,
                                         # which is what kills the fixed 7-row pitch.
# VERTICAL PLACEMENT. y_offset is the intended top of the first line's ink, pt from the
# top of the page; negative means the first line is partly clipped off the top, which is
# what puts ink on row 0. it is drawn RELATIVE TO THE BLOCK'S OWN ESTIMATED HEIGHT h:
#     y ~ U(-Y_OVERHANG*h, PAGE_H - (1-Y_OVERHANG)*h)
# a short block can therefore land anywhere on the page (so every row is reachable),
# while a block taller than the page is placed near-centred instead of being pushed off
# the bottom. drawing y uniformly over a FIXED range regardless of block height was
# measured to be strictly worse: it clipped tall blocks away and cost real ink.
Y_OVERHANG = 0.22
X_LEFT_LO, X_LEFT_HI = 0.0, 11.0         # left margin, pt
X_RIGHT_LO, X_RIGHT_HI = 0.0, 9.0        # right margin, pt
# TEXT BLOCK WIDTH, drawn as a fraction of what the margins leave.
# MEASURED, not assumed: for a fixed amount of text, the number of 8px BYTE cells the
# ink touches is ~ 0.7*size*(text_width)/8 and is independent of how that text is
# broken into lines -- so column width does not buy fill, it only trades width for line
# count. what it does change is CLIPPING: at column_frac 0.28 a 96-char snippet wraps to
# 6 lines, four of which fall off the 30pt page, and the blank-token fraction went UP to
# 0.837. hence a moderate range.
COLUMN_FRAC_LO, COLUMN_FRAC_HI = 0.55, 1.0
MIN_COLUMN_W = 30.0                      # pt; floor on the text column width
# SNIPPET LENGTH. skewed toward the 96-char cap rather than uniform: the encoder row is
# ENC_LEN=96 wide and the image must show exactly what the encoder read, so 96 characters
# is a HARD ceiling on how much ink can exist on a page. a uniform draw over 20..96 has
# mean 58 and spends 40% of the corpus' available ink; the skew below (n = HI - (HI-LO)*u^2)
# has mean ~71 while still reaching 20, so short sparse pages still occur.
N_CHARS_LO, N_CHARS_HI = 20, SNIPPET_CHARS   # inclusive, per-document snippet budget
N_CHARS_SKEW = 2.0
# ANISOTROPIC CONDENSATION. the page body is typeset into a column of width
# column_w/aspect and then \scalebox{aspect}[1.0]-ed back down, so glyphs are squeezed
# horizontally while their height and the leading are untouched: a continuous aspect
# knob that composes with the tall family. the lower bound is size-dependent
# (max(ASPECT_FLOOR, ASPECT_MIN_PT/font_size)) because a condensed stem narrower than
# ~0.4px thresholds away to a blank page -- i.e. the joint draw is constrained so the
# extreme corner is empty rather than silently degenerate.
ASPECT_FLOOR = 0.35
ASPECT_MIN_PT = {"cmr": 3.0, "cmss": 3.0, "cmtt": 3.0, "tall": 6.0}
# aspect = 1 - (1-lo)*u^ASPECT_SKEW. the whole [lo,1] range still occurs (so the axis is
# sweepable), but density is higher near 1 because condensation multiplies the ink area
# by `aspect` and a uniform draw (mean 0.68) throws away a third of the corpus' ink.
ASPECT_SKEW = 2.0
# mean advance width per character, em, per family. only used to PLACE the text block
# (see y_offset below); it is an estimate, and nothing downstream depends on it being
# exact.
FAMILY_ADV_EM = {"cmr": 0.46, "cmss": 0.46, "cmtt": 0.525, "tall": TALL_ADV / TALL_UPM}

LAYOUT_SPEC = {
    "note": "per-document layout draws; all independent given --seed unless noted",
    "families": FAMILIES,
    "family_p": FAMILY_P,
    "family_engine": FAMILY_ENGINE,
    "family_variants": {k: [[s, sh, w] for s, sh, w in v] for k, v in FAMILY_VARIANTS.items()},
    "font_sizes_pt": FONT_SIZES,
    "font_size_dist": "uniform over font_sizes_pt[family]",
    "tall_face": {"upm": TALL_UPM, "ink_box_units": [TALL_X0, TALL_X1],
                  "advance_units": TALL_ADV, "x_height_units": TALL_BODY,
                  "stem_units": TALL_STEM, "slant": TALL_SLANT,
                  "ascender_units": TALL_ASC, "descender_units": TALL_DESC,
                  "design_bbox_aspect_x_height":
                      (TALL_BODY + TALL_STEM) / ((TALL_X1 - TALL_X0) + TALL_STEM
                                                 + TALL_SLANT * TALL_BODY),
                  "note": "synthesized in build_tall_font(); glyph coverage = all of "
                          "ascii 33..126 plus space"},
    "leading_ratio": {"dist": "uniform", "lo": LEADING_LO, "hi": LEADING_HI,
                      "note": "baselineskip_pt = leading_ratio * font_size_pt"},
    "aspect_scale": {"dist": "1 - (1-lo)*u^%.1f, u~U(0,1)" % ASPECT_SKEW,
        "lo": "max(%.2f, %s[family]/font_size)" % (ASPECT_FLOOR, ASPECT_MIN_PT),
        "hi": 1.0,
        "note": "horizontal-only scale; text is set at column_w/aspect then "
                "\\scalebox{aspect}[1.0]"},
    "y_offset_pt": {"dist": "uniform, block-relative",
                    "lo": "-%.2f*block_h_est" % Y_OVERHANG,
                    "hi": "%d - %.2f*block_h_est" % (PAGE_H, 1 - Y_OVERHANG),
                    "note": "intended top of first line ink, pt from page top; "
                            "tex baseline lift = y_offset + FAMILY_ASCENT_EM*font_size"},
    "block_h_est": {"formula":
                    "lines = max(1, ceil(n_chars*FAMILY_ADV_EM*font_size*aspect/column_w)); "
                    "h = (lines-1)*baselineskip + (FAMILY_ASCENT_EM+0.25)*font_size",
                    "family_adv_em": FAMILY_ADV_EM,
                    "note": "an ESTIMATE used only to place the block; recorded so the "
                            "placement rule is reconstructible"},
    "family_ascent_em": FAMILY_ASCENT_EM,
    "x_offset_pt": {"dist": "uniform", "lo": X_LEFT_LO, "hi": X_LEFT_HI},
    "right_margin_pt": {"dist": "uniform", "lo": X_RIGHT_LO, "hi": X_RIGHT_HI},
    "column_frac": {"dist": "uniform", "lo": COLUMN_FRAC_LO, "hi": COLUMN_FRAC_HI},
    "column_w_pt": {"formula": "max(%.1f, column_frac * (%d - x_offset - right_margin))"
                    % (MIN_COLUMN_W, PAGE_W)},
    "n_chars": {"dist": "hi - (hi-lo)*u^%.1f, u~U(0,1), rounded" % N_CHARS_SKEW,
                "lo": N_CHARS_LO, "hi": N_CHARS_HI,
                "note": "snippet is cut to n_chars at a word boundary; the encoder row "
                        "holds EXACTLY the cut text, so enc and image always agree"},
    "overflow_policy": "clip",
    "overflow_note":
        "the joint draw deliberately includes combinations that do not fit (9pt cmtt + "
        "tight leading + 96 chars is ~4 lines * ~11pt = 44pt on a 30pt page; a 16pt tall "
        "ascender is 27px on a 30px page). they are NOT resampled: the page body is "
        "emitted inside a \\raisebox{..}[0pt][0pt]{} of DECLARED zero height and depth, "
        "so TeX's page builder always accepts it and emits exactly one page per snippet "
        "(this is also what keeps the strict page-count check meaningful), and everything "
        "outside the 128x30pt media box is dropped by pdftoppm. overflow is therefore "
        "silent in the tex log but VISIBLE in the recorded per-document measurements: "
        "last_ink_row == 29 together with a high ink_fraction marks a clipped page.",
    "page_w_pt": PAGE_W, "page_h_pt": PAGE_H,
}

_LEN_SETUP = r"""\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0pt}
\setlength{\topskip}{0pt}
\lineskiplimit=-1000pt
\lineskip=0pt
\hbadness=10000 \vbadness=10000 \hfuzz=500pt \vfuzz=500pt
"""

LATEX_HEAD_PDF = (r"""\documentclass{article}
\usepackage[paperwidth=%dpt,paperheight=%dpt,margin=0pt]{geometry}
\usepackage{fix-cm}
\usepackage{graphicx}
""" % (PAGE_W, PAGE_H)) + _LEN_SETUP + "\\begin{document}\n"

LATEX_HEAD_LUA = (r"""\documentclass{article}
\usepackage[paperwidth=%dpt,paperheight=%dpt,margin=0pt]{geometry}
\usepackage{fontspec}
\usepackage{graphicx}
\setmainfont[Path=%%s]{tallface.ttf}
""" % (PAGE_W, PAGE_H)) + _LEN_SETUP + "\\begin{document}\n"

LATEX_TAIL = "\n\\end{document}\n"

_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}

# ---- per-document parameter record -------------------------------------------------
# compact fixed-width arrays, one row per document. family/series/shape are stored as
# small integer codes plus the code->name tables, so the npz stays fixed-width.
SERIES_CODES = ["m", "bx"]
SHAPE_CODES = ["n", "it", "sl"]

PARAM_DTYPES = {
    "font_family": np.int8,     # index into FAMILIES
    "font_series": np.int8,     # index into SERIES_CODES
    "font_shape": np.int8,      # index into SHAPE_CODES
    "font_size": np.float32,    # pt
    "baselineskip": np.float32, # pt
    "leading_ratio": np.float32,
    "aspect_scale": np.float32, # horizontal-only condensation, 1.0 = none
    "block_h_est": np.float32,  # estimated typeset height, pt (drives y_offset)
    "y_offset": np.float32,     # intended top of first line ink, pt from page top
    "x_offset": np.float32,     # pt
    "right_margin": np.float32, # pt
    "column_frac": np.float32,  # drawn fraction of the available width
    "column_w": np.float32,     # pt
    "n_chars": np.int16,        # requested budget (pre word-boundary cut)
}
# measured from the raster after rendering, same fixed-width discipline
MEASURED_DTYPES = {
    "ink_fraction": np.float32,
    "n_lines": np.int8,         # count of maximal runs of non-blank rows (adjacent text
                                # lines MERGE into one run at tight leading; this is a
                                # measurement of the raster, not of TeX's line count)
    "first_ink_row": np.int8,   # -1 if the page is blank
    "last_ink_row": np.int8,    # -1 if the page is blank
    "n_ink_rows": np.int8,
}


def sanitize(text):
    """unicode-quote fixes + printable-ascii clamp; the ENCODER sees this string."""
    text = (text.replace("“", '"').replace("”", '"')
                .replace("‘", "'").replace("’", "'")
                .replace("—", "-").replace("–", "-"))
    text = "".join(c if 32 <= ord(c) < 127 else " " for c in text)
    return re.sub(r"\s+", " ", text).strip()


def cut_to(s, n_chars):
    """cut to n_chars at a word boundary (unless that costs more than half the text)."""
    s = s[:n_chars]
    cut = s.rfind(" ")
    if cut > n_chars // 2:
        s = s[:cut]
    return s.strip()


def snippet_of(story):
    """the full-length candidate; the per-document budget cuts it further."""
    return cut_to(sanitize(story), SNIPPET_CHARS)


def latex_escape(s):
    return "".join(_ESCAPES.get(c, c) for c in s)


LAYOUT_RNG_SALT = 1013904223


def sample_layout(n, seed):
    """draw n independent layouts. pure function of (n, seed) -- workers never draw, so
    the layout of document i does not depend on batching, worker count, or which batches
    were restored from a checkpoint."""
    rng = np.random.default_rng([seed, LAYOUT_RNG_SALT])
    fam = rng.choice(len(FAMILIES), size=n, p=FAMILY_P)
    ser = np.zeros(n, dtype=np.int8)
    shp = np.zeros(n, dtype=np.int8)
    size = np.zeros(n, dtype=np.float32)
    aspect = np.zeros(n, dtype=np.float32)
    for fi, fname in enumerate(FAMILIES):
        m = fam == fi
        k = int(m.sum())
        if not k:
            continue
        variants = FAMILY_VARIANTS[fname]
        w = np.array([v[2] for v in variants], dtype=np.float64)
        pick = rng.choice(len(variants), size=k, p=w / w.sum())
        ser[m] = np.array([SERIES_CODES.index(variants[j][0]) for j in pick], np.int8)
        shp[m] = np.array([SHAPE_CODES.index(variants[j][1]) for j in pick], np.int8)
        sizes = np.array(FONT_SIZES[fname], dtype=np.float32)
        s = sizes[rng.integers(0, len(sizes), size=k)]
        size[m] = s
        lo = np.maximum(ASPECT_FLOOR, ASPECT_MIN_PT[fname] / s)
        aspect[m] = 1.0 - (1.0 - lo) * rng.random(k) ** ASPECT_SKEW
    lead = rng.uniform(LEADING_LO, LEADING_HI, size=n).astype(np.float32)
    x = rng.uniform(X_LEFT_LO, X_LEFT_HI, size=n).astype(np.float32)
    rm = rng.uniform(X_RIGHT_LO, X_RIGHT_HI, size=n).astype(np.float32)
    cfrac = rng.uniform(COLUMN_FRAC_LO, COLUMN_FRAC_HI, size=n).astype(np.float32)
    n_chars = np.rint(N_CHARS_HI - (N_CHARS_HI - N_CHARS_LO)
                      * rng.random(n) ** N_CHARS_SKEW).astype(np.int16)
    col_w = np.maximum(MIN_COLUMN_W, cfrac * (PAGE_W - x - rm)).astype(np.float32)
    baseline = (size * lead).astype(np.float32)
    # block height estimate -> block-relative vertical placement (see Y_OVERHANG).
    adv = np.array([FAMILY_ADV_EM[FAMILIES[i]] for i in fam], dtype=np.float32)
    asc = np.array([FAMILY_ASCENT_EM[FAMILIES[i]] for i in fam], dtype=np.float32)
    lines = np.maximum(1.0, np.ceil(n_chars * adv * size * aspect / col_w))
    h = ((lines - 1.0) * baseline + (asc + 0.25) * size).astype(np.float32)
    y_lo = -Y_OVERHANG * h
    y_hi = np.maximum(y_lo + 0.5, PAGE_H - (1.0 - Y_OVERHANG) * h)
    y = (y_lo + (y_hi - y_lo) * rng.random(n)).astype(np.float32)
    return {
        "font_family": fam.astype(np.int8),
        "font_series": ser,
        "font_shape": shp,
        "font_size": size,
        "leading_ratio": lead,
        "baselineskip": baseline,
        "aspect_scale": aspect.astype(np.float32),
        "block_h_est": h,
        "y_offset": y,
        "x_offset": x,
        "right_margin": rm,
        "column_frac": cfrac,
        "column_w": col_w,
        "n_chars": n_chars,
    }


def page_body(text, row):
    """one page of latex for `text` under the layout dict `row` (python scalars).

    the whole body is a \\raisebox{-lift}[0pt][0pt]{} -- a box that DECLARES zero height
    and zero depth. that is deliberate: TeX's page builder then always accepts it, so a
    snippet that typesets taller than the 30pt page can never spill onto a second page.
    exactly one page per snippet, always, which is what makes the strict page-count check
    a real check instead of a coin flip. content past the media box is clipped by
    pdftoppm."""
    fam = FAMILIES[row["font_family"]]
    lift = row["y_offset"] + FAMILY_ASCENT_EM[fam] * row["font_size"]
    asp = max(1e-3, float(row["aspect_scale"]))
    font = "" if fam == "tall" else (
        "\\fontfamily{%s}\\fontseries{%s}\\fontshape{%s}\\selectfont" % (
            fam, SERIES_CODES[row["font_series"]], SHAPE_CODES[row["font_shape"]]))
    return (
        "\\noindent\\hspace*{%.3fpt}\\raisebox{-%.3fpt}[0pt][0pt]{%%\n"
        "\\scalebox{%.4f}[1.0]{%%\n"
        "\\begin{minipage}[t]{%.3fpt}%%\n"
        "%s\\fontsize{%.2f}{%.2f}\\selectfont\\raggedright\n"
        "%s%%\n\\end{minipage}}}"
    ) % (row["x_offset"], lift, asp, row["column_w"] / asp, font,
         row["font_size"], row["baselineskip"],
         latex_escape(text) if text else "~")


def parse_pbm(path):
    """P4 pbm -> [PAGE_H, ROW_BYTES] uint8 (1-bit packed rows, 1 = ink)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    # header: b'P4' <ws> width <ws> height <ws> then packed bits
    m = re.match(rb"P4\s+(?:#[^\n]*\n\s*)?(\d+)\s+(\d+)\s", raw)
    assert m, f"not a P4 pbm: {path}"
    w, h = int(m.group(1)), int(m.group(2))
    bits = np.frombuffer(raw[m.end():], dtype=np.uint8)
    rb = (w + 7) // 8
    bits = bits[: h * rb].reshape(h, rb)
    # crop/pad to exactly PAGE_H x ROW_BYTES (pdftoppm rounding drift)
    out = np.zeros((PAGE_H, ROW_BYTES), dtype=np.uint8)
    out[: min(h, PAGE_H), : min(rb, ROW_BYTES)] = bits[:PAGE_H, :ROW_BYTES]
    return out


def measure_pages(img):
    """[n, IMG_TOKENS] uint8 -> dict of the MEASURED_DTYPES arrays. pure numpy."""
    n = img.shape[0]
    bits = np.unpackbits(img.reshape(n, PAGE_H, ROW_BYTES), axis=2)   # [n, H, W]
    row_ink = bits.sum(axis=2) > 0                                    # [n, H]
    out = {"ink_fraction": bits.reshape(n, -1).mean(axis=1).astype(np.float32)}
    pad = np.concatenate([np.zeros((n, 1), bool), row_ink], axis=1)
    out["n_lines"] = ((pad[:, 1:] & ~pad[:, :-1]).sum(axis=1)).astype(np.int8)
    out["n_ink_rows"] = row_ink.sum(axis=1).astype(np.int8)
    any_ink = row_ink.any(axis=1)
    idx = np.arange(PAGE_H)[None, :]
    out["first_ink_row"] = np.where(
        any_ink, np.where(row_ink, idx, PAGE_H).min(axis=1), -1).astype(np.int8)
    out["last_ink_row"] = np.where(
        any_ink, np.where(row_ink, idx, -1).max(axis=1), -1).astype(np.int8)
    return out


def _render_pages(items, td, tag, engine, font_dir):
    """items = [(text, layout_row_dict)], ALL of the same engine -> [n, IMG_TOKENS]
    uint8. raises on any failure; callers decide policy."""
    tex = os.path.join(td, "b.tex")
    head = (LATEX_HEAD_PDF if engine == "pdflatex"
            else LATEX_HEAD_LUA % (font_dir.rstrip("/") + "/"))
    with open(tex, "w") as fh:
        fh.write(head)
        fh.write("\n\\newpage\n".join(page_body(t, r) for t, r in items))
        fh.write(LATEX_TAIL)
    r = subprocess.run([engine, "-interaction=batchmode", "-halt-on-error",
                        "-output-directory", td, tex],
                       capture_output=True, timeout=1200,
                       env={**os.environ, "TEXMFVAR": os.path.join(font_dir, "texmfvar")})
    pdf = os.path.join(td, "b.pdf")
    if r.returncode != 0 or not os.path.exists(pdf):
        raise RuntimeError(f"{engine} failed for {tag}: "
                           f"{r.stdout[-500:].decode(errors='replace')}")
    subprocess.run(["pdftoppm", "-mono", "-r", "72", pdf, os.path.join(td, "p")],
                   check=True, timeout=1200)
    pages = sorted(f for f in os.listdir(td) if f.startswith("p") and f.endswith(".pbm"))
    if len(pages) != len(items):
        # with the zero-height page body this should be unreachable; it is kept because
        # it is the only thing standing between a silent one-page slip and a dataset in
        # which every image after the slip is paired with the wrong text.
        raise RuntimeError(f"{tag}: {len(pages)} pages != {len(items)} snippets "
                           f"(a snippet overflowed to a second page)")
    return np.stack([parse_pbm(os.path.join(td, p)).reshape(-1) for p in pages])


def render_batch(job):
    """one worker: (text, layout) items -> tex -> pdftoppm -> [n, IMG_TOKENS] uint8
    bytes, plus a per-row ok mask.

    the batch is PARTITIONED BY ENGINE first (CM families go through pdflatex, the tall
    family through lualatex+fontspec) and each partition is rendered as its own multipage
    document, then scattered back to the original row order. one lualatex run for a whole
    batch's tall pages instead of one per page is what keeps the tall family affordable.

    FAULT TOLERANCE: a single bad snippet anywhere in 200 batches used to raise out of
    imap_unordered and destroy hours of rendering with no checkpoint and no retry -- and
    the strict page-count assert made that a LIKELY path, since any snippet that
    overflows to a second page trips it. now a failed group is bisected down to the
    offending rows: halves are retried independently, and only the individual snippets
    that genuinely cannot render are dropped (marked not-ok and excluded from the npz).
    the caller checkpoints, so a killed run resumes instead of restarting."""
    batch_idx, items, font_dir = job
    n = len(items)
    img = np.zeros((n, IMG_TOKENS), dtype=np.uint8)
    ok = np.zeros(n, dtype=bool)

    groups = {}
    for i, (_, row) in enumerate(items):
        groups.setdefault(FAMILY_ENGINE[FAMILIES[row["font_family"]]], []).append(i)

    def attempt(engine, idx):
        if not idx:
            return
        try:
            with tempfile.TemporaryDirectory(prefix=f"tsimg_{batch_idx}_") as td:
                arr = _render_pages([items[i] for i in idx], td,
                                    f"batch {batch_idx} {engine}[{idx[0]}..{idx[-1]}]",
                                    engine, font_dir)
            img[idx] = arr
            ok[idx] = True
            return
        except Exception as exc:
            if len(idx) == 1:
                # one irreducible bad snippet. drop it, keep the other 999.
                print(f"  [batch {batch_idx}] dropping snippet {idx[0]}: {exc}",
                      flush=True)
                return
            mid = len(idx) // 2
            attempt(engine, idx[:mid])
            attempt(engine, idx[mid:])

    for engine, idx in groups.items():
        attempt(engine, idx)
    return batch_idx, img, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_stories", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=str, default="data/tinystories_img/pairs.npz")
    ap.add_argument("--seed", type=int, default=20260724,
                    help="recorded in the npz; drives the layout draws AND the split")
    ap.add_argument("--val_fraction", type=float, default=0.02,
                    help="held out and recorded in the npz as 'split' (0=train, 1=val)")
    ap.add_argument("--checkpoint_dir", type=str, default=None,
                    help="default <out>.parts; completed batches land here and are "
                         "reused, so a killed run resumes instead of restarting")
    ap.add_argument("--restart", action="store_true", help="ignore existing checkpoints")
    args = ap.parse_args()
    ckpt_dir = args.checkpoint_dir or (args.out + ".parts")
    os.makedirs(ckpt_dir, exist_ok=True)

    # the tall face is BUILT, not shipped: deterministic, no binary in the repo, and the
    # design lives next to the mixture weights that reference it.
    font_dir = os.path.join(ckpt_dir, "font")
    os.makedirs(font_dir, exist_ok=True)
    build_tall_font(os.path.join(font_dir, "tallface.ttf"))
    _xh_aspect = ((TALL_BODY + TALL_STEM)
                  / ((TALL_X1 - TALL_X0) + TALL_STEM + TALL_SLANT * TALL_BODY))
    print(f"built tall face -> {font_dir}/tallface.ttf "
          f"(x-height bbox aspect {_xh_aspect:.1f}:1)")

    from huggingface_hub import hf_hub_download
    print("downloading TinyStories-train.txt ...")
    path = hf_hub_download(repo_id="roneneldan/TinyStories", repo_type="dataset",
                           filename="TinyStories-train.txt")
    print("parsing stories ...")
    stories = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        buf = []
        for line in fh:
            if "<|endoftext|>" in line:
                snip = snippet_of(" ".join(buf))
                if len(snip) >= 20:
                    stories.append(snip)
                buf = []
                if len(stories) >= args.num_stories:
                    break
            else:
                buf.append(line.strip())
    print(f"{len(stories)} snippets, e.g.: {stories[0]!r}")

    # LAYOUT DRAWS. done once, up front, from (seed) alone -- so they are identical
    # whether the run is fresh, resumed from checkpoints, or run at a different worker
    # count. workers never touch an rng.
    params = sample_layout(len(stories), args.seed)
    rows = [{k: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in params.items()}
            for i in range(len(stories))]
    # the encoder must see EXACTLY the text that was rendered: cut first, encode the cut.
    stories = [cut_to(s, rows[i]["n_chars"]) for i, s in enumerate(stories)]
    fam_counts = np.bincount(params["font_family"], minlength=len(FAMILIES))
    print("layout drawn: " + ", ".join(f"{f}={c}" for f, c in zip(FAMILIES, fam_counts))
          + f"; aspect {params['aspect_scale'].min():.2f}..1.00; "
            f"n_chars {params['n_chars'].min()}..{params['n_chars'].max()}")

    n_batches = (len(stories) + BATCH_PAGES - 1) // BATCH_PAGES
    img = np.zeros((len(stories), IMG_TOKENS), dtype=np.uint8)
    ok = np.zeros(len(stories), dtype=bool)

    # RESUMABILITY: each completed batch is checkpointed to its own .npz. a killed run
    # (or a crashed worker, or a machine reboot four hours in) re-reads them and only
    # renders what is missing. previously there was no checkpoint at all.
    todo = []
    for bi in range(n_batches):
        part = os.path.join(ckpt_dir, f"part_{bi:05d}.npz")
        lo = bi * BATCH_PAGES
        if not args.restart and os.path.exists(part):
            try:
                d = np.load(part)
                img[lo:lo + d['img'].shape[0]] = d['img']
                ok[lo:lo + d['ok'].shape[0]] = d['ok']
                continue
            except Exception as exc:
                print(f"checkpoint {part} unreadable ({exc}); re-rendering batch {bi}")
        todo.append((bi, list(zip(stories[lo:lo + BATCH_PAGES],
                                  rows[lo:lo + BATCH_PAGES])), font_dir))
    print(f"{n_batches - len(todo)}/{n_batches} batches restored from {ckpt_dir}, "
          f"{len(todo)} to render")

    from multiprocessing import Pool
    if todo:
        # PRE-WARM the luaotfload font cache single-threaded. the first lualatex run that
        # sees a new ttf builds a cache under TEXMFVAR; 14 workers doing that
        # concurrently race on the same file and some of them fail.
        with tempfile.TemporaryDirectory(prefix="tsimg_warm_") as td:
            warm = [it for it in todo[0][1]
                    if FAMILY_ENGINE[FAMILIES[it[1]["font_family"]]] == "lualatex"][:1]
            if warm:
                _render_pages(warm, td, "warmup", "lualatex", font_dir)
                print("luaotfload cache warmed")
        with Pool(args.workers) as pool:
            done = 0
            for bi, arr, bok in pool.imap_unordered(render_batch, todo):
                lo = bi * BATCH_PAGES
                img[lo:lo + len(arr)] = arr
                ok[lo:lo + len(bok)] = bok
                np.savez_compressed(os.path.join(ckpt_dir, f"part_{bi:05d}.npz"),
                                    img=arr, ok=bok)
                done += 1
                if done % 10 == 0 or done == len(todo):
                    print(f"rendered {done}/{len(todo)} batches "
                          f"({int(ok.sum())} good rows so far)")

    dropped = int((~ok).sum())
    print(f"dropped {dropped} of {len(stories)} snippets that would not render "
          f"({dropped / max(len(stories), 1):.3%})")
    assert ok.sum() > 0.9 * len(stories), \
        f"only {int(ok.sum())}/{len(stories)} snippets rendered; something is broken"
    keep = np.nonzero(ok)[0]
    img = img[keep]
    stories = [stories[i] for i in keep]
    params = {k: v[keep] for k, v in params.items()}

    measured = measure_pages(img)
    ink = float(measured["ink_fraction"].mean())
    print(f"mean ink fraction: {ink:.4f} "
          f"(p05 {np.percentile(measured['ink_fraction'], 5):.4f} "
          f"p95 {np.percentile(measured['ink_fraction'], 95):.4f})")
    assert 0.005 < ink < 0.5, "renders look wrong (all-white or all-black?)"
    blank = (img.sum(axis=1) == 0).sum()
    print(f"blank pages: {blank} ({blank / len(img):.2%})")

    # DEGENERACY REPORT -- the thing this script previously got wrong in silence. also
    # broken out per family, because a pooled number can hide a per-family template.
    bits = np.unpackbits(img.reshape(len(img), PAGE_H, ROW_BYTES), axis=2)
    row_blank = bits.sum(axis=2) == 0
    print(f"fraction of image tokens == byte 0: {float((img == 0).mean()):.4f}")
    for fi, fname in enumerate(FAMILIES + ["ALL"]):
        m = np.ones(len(img), bool) if fname == "ALL" else (params["font_family"] == fi)
        if not m.any():
            continue
        rbf = row_blank[m].mean(axis=0)
        print(f"  {fname:5s} n={int(m.sum()):6d} zero_tok={float((img[m] == 0).mean()):.4f} "
              f"ink={float(measured['ink_fraction'][m].mean()):.4f} "
              f"max_row_blank={rbf.max():.4f}@row{int(rbf.argmax())}")

    enc = np.full((len(stories), ENC_LEN), PAD_ID, dtype=np.int16)
    for i, s in enumerate(stories):
        ids = [ord(c) for c in s[:ENC_LEN]]
        enc[i, : len(ids)] = ids
    img_tok = np.concatenate([img.astype(np.int16) + IMG_TOKEN_BASE,
                              np.full((len(stories), 1), EOS_ID, dtype=np.int16)], axis=1)

    # HELD-OUT SPLIT, recorded here rather than re-derived by every consumer: the
    # trainer used to alias val_loader = train_loader and "validate" on training data.
    # 0 = train, 1 = val. the seed is recorded so the split is reproducible from the
    # file alone.
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(stories))
    split = np.zeros(len(stories), dtype=np.int8)
    split[perm[:int(round(len(stories) * args.val_fraction))]] = 1
    print(f"split: {int((split == 0).sum())} train / {int((split == 1).sum())} val "
          f"(seed {args.seed}, val_fraction {args.val_fraction})")

    extra = {k: v.astype(PARAM_DTYPES[k]) for k, v in params.items()}
    extra.update({k: v.astype(MEASURED_DTYPES[k]) for k, v in measured.items()})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, enc_tokens=enc, img_tokens=img_tok, split=split,
                        seed=np.int64(args.seed),
                        val_fraction=np.float64(args.val_fraction),
                        num_dropped=np.int64(dropped),
                        # code -> name tables for the integer-coded layout draws, and
                        # the sampling distribution itself, so the npz is self-describing
                        font_family_names=np.array(FAMILIES),
                        font_series_names=np.array(SERIES_CODES),
                        font_shape_names=np.array(SHAPE_CODES),
                        layout_spec=np.array(json.dumps(LAYOUT_SPEC)),
                        **extra)
    print(f"wrote {args.out}: enc {enc.shape} img {img_tok.shape} split {split.shape}")
    print("layout params recorded: " + ", ".join(sorted(extra)))
    print(f"checkpoints kept in {ckpt_dir} -- delete when you are happy with the npz")


if __name__ == "__main__":
    main()

# prepare_tinystories_jxl.py -- tinystories text -> continuous-tone JPEG XL image pairs
#
# THE DATA IS IMAGES. the encoder reads a story snippet as raw ascii; the decoder target
# is a 256x128 RGB PAGE, JPEG XL encoded at quality 90, and THE q90 DECODE IS THE IMAGE.
# there is exactly one codec and its version is recorded in the npz, because the codec is
# part of the specification of the data.
#
# WHAT THIS REPLACED, AND WHY IT WAS DELETED RATHER THAN DEPRECATED
# -----------------------------------------------------------------
# data/prepare_tinystories_latex.py rendered 1-bit PBM via `pdftoppm -mono` and bit-packed
# 16 bytes/row x 30 rows into 480 image tokens at ids 256..511. that is a LOSSLESS RASTER
# ENCODING of a thresholded page, and everything downstream of it -- `ink_pos_weight`,
# binary BCE, bit-error rate, ink recall, "exact reconstruction" -- was a metric against a
# lossless raster, i.e. wrong by construction. there is no ablation against it and no
# compatibility path: the file is gone.
#
# THE PIPELINE
# ------------
#   TinyStories-train.txt (hf hub)
#     -> snippet + latex-escape
#     -> batched pdflatex / lualatex, ONE PAGE PER SNIPPET on a 256x128 pt media box
#     -> pdftoppm -gray -scale-to-x 768 -scale-to-y 128   (3x horizontal, 1x vertical:
#        the anisotropic sampling an RGB-stripe subpixel renderer wants; poppler already
#        antialiases, so no vertical supersampling is needed)
#     -> image_arms.render_page: one of three drawn augmentation arms, composited in
#        linear light, encoded to 8-bit sRGB, handed to cjxl -q 90, decoded by djxl
#     -> pairs.npz {enc_tokens [N,96] int16, jxl_data/jxl_offsets (the bitstreams),
#        img [N,128,256,3] uint8 (the q90 decode), split [N] int8, the ~19 layout draws,
#        the ~30 arm draws, and the codec version string}
#
# THE THREE ARMS live in image_arms.py; see its module docstring. they are a PARTITION --
# one arm per document -- so that "per-arm statistics" is a clean stratification and the
# three effects can never be confounded with one another.
#
# WHAT IS *NOT* STORED: the pre-encode float buffer. it is a local inside
# image_arms.render_page and dies when it returns. that is deliberate and structural: it
# is the only way to guarantee no downstream metric can ever be pointed at a lossless
# raster of the pre-codec page. the ONE legitimate use of that buffer is characterising
# the codec itself, which happens inside render_page and leaves only summary scalars
# (q90_rmse / q90_max_abs / q90_psnr) behind.
#
# ---- LAYOUT IS SAMPLED PER DOCUMENT ------------------------------------------------
# inherited unchanged in spirit from the renderer this replaces, and for the same reason.
# the first version of that script rendered every snippet with ONE rigid layout: measured
# over 4000 samples, half the raster rows were blank in 100% of samples, the ink sat on a
# fixed 7-row pitch, and 76.7% of the target was the single byte 0. a downstream
# auxiliary-objective study anchored on rows that are blank in every sample and therefore
# measured nothing. every document therefore draws its own font family/series/shape, size,
# leading, horizontal condensation, vertical origin, margins and snippet length, seeded
# off --seed, and every draw is recorded in the npz.
#
# the tall family (see build_tall_font) is likewise inherited: a synthesized 5.6:1
# TrueType face that makes "a glyph is about one character cell" false on a quarter of the
# corpus.
#
# needs on the render box: texlive-latex-base texlive-latex-extra texlive-fonts-recommended
# texlive-luatex texlive-xetex poppler-utils, fonttools in the python env, and libjxl's
# cjxl/djxl on PATH (v0.12.0 -- see image_arms.codec_version, recorded into the npz).
# usage: uv run python data/prepare_tinystories_jxl.py --num_stories 200000 --workers 14

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import image_arms as A                                                    # noqa: E402

# ---- geometry / token space ------------------------------------------------------
PAGE_W, PAGE_H = A.PAGE_W, A.PAGE_H       # 256 x 128 px at 72dpi == pt
RENDER_W, RENDER_H = A.RENDER_W, A.RENDER_H   # 768 x 128 grayscale coverage
ENC_LEN = 96
SNIPPET_CHARS = 96                # hard cap: the encoder row is ENC_LEN wide, and the
                                  # encoder must see EXACTLY the text that was drawn.
PAD_ID = 1024
BATCH_PAGES = 500                 # 500 x 98 KB of PGM is a ~50 MB scratch dir per worker

# ==================================================================================
# THE TALL-NARROW TYPEFACE, synthesized here so the corpus does not depend on a font
# that happens to be installed. inherited verbatim from the renderer this file replaces:
# it is a DIFFERENT STROKE TOPOLOGY, not a squashed Computer Modern, and it exists to
# make "a glyph is about one character cell" false on a quarter of the corpus.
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
# MIXTURE WEIGHTS. tall gets 0.25 -- a quarter of the corpus, deliberately the same order
# as each CM family and not a token 2-5%. the point of the family is that anything
# downstream which assumes character-cell-sized glyphs fails on a QUARTER of the data,
# which shows up in a training curve; at 3% it would sit inside the noise.
FAMILY_P = [0.27, 0.24, 0.24, 0.25]
FAMILY_VARIANTS = {                      # (series, shape) -> weight
    "cmr":  [("m", "n", 0.55), ("m", "it", 0.2), ("bx", "n", 0.15), ("bx", "it", 0.1)],
    "cmss": [("m", "n", 0.6), ("m", "sl", 0.2), ("bx", "n", 0.2)],
    "cmtt": [("m", "n", 0.75), ("m", "it", 0.25)],
    "tall": [("m", "n", 1.0)],
}
FAMILY_ENGINE = {"cmr": "pdflatex", "cmss": "pdflatex", "cmtt": "pdflatex",
                 "tall": "lualatex"}
# POINT SIZES, rescaled for the 256x128 page. the old page was 128x30 pt and the CM
# families were set 5-9 pt. the new page has 8.53x the area, and for a FIXED character
# budget (SNIPPET_CHARS = 96, which the encoder row pins) the ink area of a page scales as
# size^2 -- so holding the ink FRACTION roughly where it was means scaling point sizes by
# sqrt(8.53) = 2.92. that lands CM on 14-26 pt and the tall face on 20-36 pt, which is
# what is used here. the range is kept wide for the same reason it was wide before: the
# largest sizes overflow the page and clip, the smallest leave a small block that the
# vertical-origin draw can put anywhere, and the two together are what stop any raster row
# from being blank in every sample.
FONT_SIZES = {"cmr": list(range(14, 27)),
              "cmss": list(range(14, 27)),
              "cmtt": list(range(14, 27)),
              "tall": list(range(20, 38, 2))}
# vertical extent of the first line's ink above its baseline, in em, per family. used to
# turn the drawn "top of ink" into the TeX baseline lift, so y_offset means the same thing
# for a 16pt cmr line and a 34pt tall line.
FAMILY_ASCENT_EM = {"cmr": 0.75, "cmss": 0.75, "cmtt": 0.75,
                    "tall": (1.55 * TALL_BODY) / TALL_UPM}
LEADING_LO, LEADING_HI = 0.95, 1.60      # baselineskip = leading_ratio * font_size.
                                         # <1 lets consecutive lines' ink touch/merge,
                                         # which is what kills a fixed row pitch.
# VERTICAL PLACEMENT. y_offset is the intended top of the first line's ink, pt from the
# top of the page; negative means the first line is partly clipped off the top, which is
# what puts ink on row 0. it is drawn RELATIVE TO THE BLOCK'S OWN ESTIMATED HEIGHT h:
#     y ~ U(-Y_OVERHANG*h, PAGE_H - (1-Y_OVERHANG)*h)
# a short block can therefore land anywhere on the page (so every row is reachable), while
# a block taller than the page is placed near-centred instead of being pushed off the
# bottom. drawing y uniformly over a FIXED range regardless of block height was measured
# to be strictly worse: it clipped tall blocks away and cost real ink.
Y_OVERHANG = 0.22
X_LEFT_LO, X_LEFT_HI = 0.0, 22.0         # left margin, pt (2x the old page's, as is the
X_RIGHT_LO, X_RIGHT_HI = 0.0, 18.0       # page width)
COLUMN_FRAC_LO, COLUMN_FRAC_HI = 0.55, 1.0
MIN_COLUMN_W = 60.0                      # pt; floor on the text column width
# SNIPPET LENGTH. skewed toward the 96-char cap rather than uniform: the encoder row is
# ENC_LEN=96 wide and the image must show exactly what the encoder read, so 96 characters
# is a HARD ceiling on how much ink can exist on a page. a uniform draw over 20..96 has
# mean 58; the skew below (n = HI - (HI-LO)*u^2) has mean ~71 while still reaching 20, so
# short sparse pages still occur.
N_CHARS_LO, N_CHARS_HI = 20, SNIPPET_CHARS
N_CHARS_SKEW = 2.0
# ANISOTROPIC CONDENSATION. the page body is typeset into a column of width
# column_w/aspect and then \scalebox{aspect}[1.0]-ed back down, so glyphs are squeezed
# horizontally while their height and the leading are untouched.
#
# NOTE ON WHY THE FLOOR MOVED. under the old 1-bit pipeline the floor existed because a
# condensed stem narrower than ~0.4 px THRESHOLDED AWAY to a blank page. there is no
# threshold any more -- a 0.2 px stem renders as a faint grey -- so the constraint is now
# only that a stem stay above about one code value of coverage, which is a good deal
# looser. ASPECT_MIN_PT is therefore 6.0 pt rather than the 8.75 that a pure 2.92x rescale
# of the old 3.0 would give.
ASPECT_FLOOR = 0.35
ASPECT_MIN_PT = {"cmr": 6.0, "cmss": 6.0, "cmtt": 6.0, "tall": 13.0}
# aspect = 1 - (1-lo)*u^ASPECT_SKEW. the whole [lo,1] range still occurs (so the axis is
# sweepable), but density is higher near 1 because condensation multiplies the ink area by
# `aspect` and a uniform draw (mean 0.68) throws away a third of the corpus' ink.
ASPECT_SKEW = 2.0
# mean advance width per character, em, per family. only used to PLACE the text block; it
# is an estimate, and nothing downstream depends on it being exact.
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
        "the joint draw deliberately includes combinations that do not fit. they are NOT "
        "resampled: the page body is emitted inside a \\raisebox{..}[0pt][0pt]{} of "
        "DECLARED zero height and depth, so TeX's page builder always accepts it and emits "
        "exactly one page per snippet (this is also what keeps the strict page-count check "
        "meaningful), and everything outside the media box is dropped by pdftoppm. "
        "overflow is silent in the tex log but VISIBLE in the recorded per-document "
        "measurements: last_ink_row == PAGE_H-1 with a high ink_fraction marks a clip.",
    "page_w_px": PAGE_W, "page_h_px": PAGE_H,
    "coverage_render": {"w": RENDER_W, "h": RENDER_H,
                        "cmd": "pdftoppm -gray -scale-to-x %d -scale-to-y %d"
                               % (RENDER_W, RENDER_H),
                        "note": "3x horizontal / 1x vertical: the RGB-stripe sampling arm "
                                "2 needs. poppler antialiases its own grayscale output."},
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
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

# ---- per-document parameter record -------------------------------------------------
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
# measured from the COVERAGE map (i.e. from the glyphs, before any arm is composited and
# before the codec sees anything). this is the layout-degeneracy instrumentation and it
# must stay a property of the text, not of the background: with a full-bleed checkerboard
# under the text every raster row carries signal trivially, and a row-variance check on
# the final image would have no teeth on that arm.
TEXT_ROW_THRESH = 0.05      # peak coverage in a row, above which the row "has text"
MEASURED_DTYPES = {
    "ink_fraction": np.float32,  # mean glyph coverage over the page
    "n_lines": np.int8,          # maximal runs of text-bearing rows (adjacent lines MERGE
                                 # at tight leading; a measurement, not TeX's line count)
    "first_ink_row": np.int16,   # -1 if the page has no text
    "last_ink_row": np.int16,
    "n_ink_rows": np.int16,
}


def sanitize(text):
    """unicode-quote fixes + printable-ascii clamp; the ENCODER sees this string."""
    text = (text.replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u2018", "'").replace("\u2019", "'")
                .replace("\u2014", "-").replace("\u2013", "-"))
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
    snippet that typesets taller than the page can never spill onto a second page. exactly
    one page per snippet, always, which is what makes the strict page-count check a real
    check instead of a coin flip. content past the media box is clipped by pdftoppm."""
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


def coverage_of(path):
    """a poppler grayscale page -> [RENDER_H, RENDER_W] float32 glyph coverage in [0,1].

    the page is black text on white paper, so coverage = 1 - grey. this is the ONLY thing
    TeX contributes: colour, background and anti-aliasing style are all decided by the
    arm, not by the typesetter."""
    with open(path, "rb") as fh:
        g = A.parse_pnm(fh.read())
    if g.ndim != 2:
        raise ValueError(f"expected grayscale PGM, got shape {g.shape}")
    out = np.zeros((RENDER_H, RENDER_W), np.float32)
    h, w = min(g.shape[0], RENDER_H), min(g.shape[1], RENDER_W)
    out[:h, :w] = 1.0 - g[:h, :w].astype(np.float32) / 255.0
    return out


def measure_coverage(cov_page):
    """[n, PAGE_H, PAGE_W] page-resolution coverage -> dict of MEASURED_DTYPES arrays,
    plus the [n, PAGE_H] bool row-ink map the degeneracy guard is built on."""
    n = cov_page.shape[0]
    row_ink = cov_page.max(axis=2) > TEXT_ROW_THRESH                # [n, H]
    out = {"ink_fraction": cov_page.reshape(n, -1).mean(axis=1).astype(np.float32)}
    pad = np.concatenate([np.zeros((n, 1), bool), row_ink], axis=1)
    out["n_lines"] = np.minimum((pad[:, 1:] & ~pad[:, :-1]).sum(axis=1), 127).astype(np.int8)
    out["n_ink_rows"] = row_ink.sum(axis=1).astype(np.int16)
    any_ink = row_ink.any(axis=1)
    idx = np.arange(PAGE_H)[None, :]
    out["first_ink_row"] = np.where(
        any_ink, np.where(row_ink, idx, PAGE_H).min(axis=1), -1).astype(np.int16)
    out["last_ink_row"] = np.where(
        any_ink, np.where(row_ink, idx, -1).max(axis=1), -1).astype(np.int16)
    return out, row_ink


def _render_pages(items, td, tag, engine, font_dir):
    """items = [(text, layout_row, arm_row)], ALL of the same engine -> a list of
    [RENDER_H, RENDER_W] float32 coverage maps. raises on any failure; callers set policy.

    -scale-to-x/-scale-to-y rather than -r: `geometry` shaves the media box by a fraction
    of a point, so `-r 216` returns 766 px some of the time and 768 others, and a silent
    2 px crop would shift every glyph by a subpixel and corrupt arm 2's stripe phase."""
    tex = os.path.join(td, "b.tex")
    head = (LATEX_HEAD_PDF if engine == "pdflatex"
            else LATEX_HEAD_LUA % (font_dir.rstrip("/") + "/"))
    with open(tex, "w") as fh:
        fh.write(head)
        fh.write("\n\\newpage\n".join(page_body(t, r) for t, r, _ in items))
        fh.write(LATEX_TAIL)
    r = subprocess.run([engine, "-interaction=batchmode", "-halt-on-error",
                        "-output-directory", td, tex],
                       capture_output=True, timeout=1800,
                       env={**os.environ, "TEXMFVAR": os.path.join(font_dir, "texmfvar")})
    pdf = os.path.join(td, "b.pdf")
    if r.returncode != 0 or not os.path.exists(pdf):
        raise RuntimeError(f"{engine} failed for {tag}: "
                           f"{r.stdout[-500:].decode(errors='replace')}")
    subprocess.run(["pdftoppm", "-gray",
                    "-scale-to-x", str(RENDER_W), "-scale-to-y", str(RENDER_H),
                    pdf, os.path.join(td, "p")], check=True, timeout=1800)
    pages = sorted(f for f in os.listdir(td) if f.startswith("p") and f.endswith(".pgm"))
    if len(pages) != len(items):
        # with the zero-height page body this should be unreachable; it is kept because it
        # is the only thing standing between a silent one-page slip and a dataset in which
        # every image after the slip is paired with the wrong text.
        raise RuntimeError(f"{tag}: {len(pages)} pages != {len(items)} snippets "
                           f"(a snippet overflowed to a second page)")
    return [coverage_of(os.path.join(td, p)) for p in pages]


def render_batch(job):
    """one worker: (text, layout, arm) items -> tex -> pdftoppm -> compose -> cjxl/djxl.

    the batch is PARTITIONED BY ENGINE first (CM families go through pdflatex, the tall
    family through lualatex+fontspec) and each partition is rendered as its own multipage
    document, then scattered back to the original row order. one lualatex run for a whole
    batch's tall pages instead of one per page is what keeps the tall family affordable.

    FAULT TOLERANCE: a single bad snippet anywhere in 400 batches used to raise out of
    imap_unordered and destroy hours of rendering with no checkpoint and no retry -- and
    the strict page-count assert made that a LIKELY path. now a failed group is bisected
    down to the offending rows: halves are retried independently, and only the individual
    snippets that genuinely cannot render are dropped. the caller checkpoints, so a killed
    run resumes instead of restarting."""
    batch_idx, items, font_dir = job
    n = len(items)
    cov_page = np.zeros((n, PAGE_H, PAGE_W), np.float32)
    blobs = [b""] * n
    meas = {k: np.zeros(n, v) for k, v in A.ARM_MEASURED_DTYPES.items()}
    ok = np.zeros(n, dtype=bool)

    groups = {}
    for i, (_, row, _) in enumerate(items):
        groups.setdefault(FAMILY_ENGINE[FAMILIES[row["font_family"]]], []).append(i)

    def attempt(engine, idx):
        if not idx:
            return
        try:
            with tempfile.TemporaryDirectory(prefix=f"tsjxl_{batch_idx}_") as td:
                covs = _render_pages([items[i] for i in idx], td,
                                     f"batch {batch_idx} {engine}[{idx[0]}..{idx[-1]}]",
                                     engine, font_dir)
            for i, cov in zip(idx, covs):
                arm_row = items[i][2]
                dec, blob, m = A.render_page(cov, arm_row)
                del dec                     # the decode is reproduced from the bitstream
                blobs[i] = blob
                for k, v in m.items():
                    meas[k][i] = v
                cov_page[i] = cov.reshape(PAGE_H, PAGE_W, A.SUBPX).mean(axis=2)
                ok[i] = True
            return
        except Exception as exc:
            if len(idx) == 1:
                print(f"  [batch {batch_idx}] dropping snippet {idx[0]}: {exc}", flush=True)
                return
            mid = len(idx) // 2
            attempt(engine, idx[:mid])
            attempt(engine, idx[mid:])

    for engine, idx in groups.items():
        attempt(engine, idx)
    md, row_ink = measure_coverage(cov_page)
    md = {k: v.astype(MEASURED_DTYPES[k]) for k, v in md.items()}
    return batch_idx, blobs, meas, md, row_ink, ok


def _pack_blobs(blobs):
    off = np.zeros(len(blobs) + 1, np.int64)
    off[1:] = np.cumsum([len(b) for b in blobs])
    return np.frombuffer(b"".join(blobs), np.uint8), off


def _unpack_blobs(data, off):
    raw = data.tobytes()
    return [raw[off[i]:off[i + 1]] for i in range(len(off) - 1)]


def decode_corpus(data, off, workers=1):
    """(jxl_data, jxl_offsets) -> [N, PAGE_H, PAGE_W, 3] uint8.

    the bitstream is the canonical artifact; this is how a consumer materialises the q90
    decode when the npz was written without pixels. JPEG XL 8-bit decode is deterministic,
    so this reproduces byte-for-byte what --store_pixels would have written."""
    blobs = _unpack_blobs(data, off)
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as p:
            return np.stack(p.map(A.jxl_decode, blobs, chunksize=64))
    return np.stack([A.jxl_decode(b) for b in blobs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_stories", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", type=str, default="data/tinystories_jxl/pairs.npz")
    ap.add_argument("--seed", type=int, default=20260725,
                    help="recorded in the npz; drives the layout AND arm draws AND the split")
    ap.add_argument("--val_fraction", type=float, default=0.02,
                    help="held out and recorded in the npz as 'split' (0=train, 1=val)")
    ap.add_argument("--checkpoint_dir", type=str, default=None,
                    help="default <out>.parts; completed batches land here and are reused, "
                         "so a killed run resumes instead of restarting")
    ap.add_argument("--restart", action="store_true", help="ignore existing checkpoints")
    ap.add_argument("--store_pixels", choices=["auto", "yes", "no"], default="auto",
                    help="auto: store the decoded q90 pixels when they fit in "
                         "--pixel_budget_gb, otherwise store bitstreams only "
                         "(decode_corpus() reproduces them exactly)")
    ap.add_argument("--pixel_budget_gb", type=float, default=6.0)
    args = ap.parse_args()
    ckpt_dir = args.checkpoint_dir or (args.out + ".parts")
    os.makedirs(ckpt_dir, exist_ok=True)

    codec = A.codec_version()
    print(f"codec: {codec}  (quality {A.JXL_QUALITY}, effort {A.JXL_EFFORT})")

    # the tall face is BUILT, not shipped: deterministic, no binary in the repo, and the
    # design lives next to the mixture weights that reference it.
    font_dir = os.path.join(ckpt_dir, "font")
    os.makedirs(font_dir, exist_ok=True)
    build_tall_font(os.path.join(font_dir, "tallface.ttf"))
    _xh = ((TALL_BODY + TALL_STEM)
           / ((TALL_X1 - TALL_X0) + TALL_STEM + TALL_SLANT * TALL_BODY))
    print(f"built tall face -> {font_dir}/tallface.ttf (x-height bbox aspect {_xh:.1f}:1)")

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

    # LAYOUT AND ARM DRAWS. done once, up front, from (seed) alone -- so they are identical
    # whether the run is fresh, resumed from checkpoints, or run at a different worker
    # count. workers never touch an rng.
    n = len(stories)
    params = sample_layout(n, args.seed)
    arms = A.sample_arms(n, args.seed)
    lrows = [{k: v[i].item() for k, v in params.items()} for i in range(n)]
    arows = [{k: v[i].item() for k, v in arms.items()} for i in range(n)]
    stories = [cut_to(s, lrows[i]["n_chars"]) for i, s in enumerate(stories)]
    fam_counts = np.bincount(params["font_family"], minlength=len(FAMILIES))
    arm_counts = np.bincount(arms["arm"], minlength=len(A.ARMS))
    print("layout drawn: " + ", ".join(f"{f}={c}" for f, c in zip(FAMILIES, fam_counts))
          + f"; aspect {params['aspect_scale'].min():.2f}..1.00; "
            f"n_chars {params['n_chars'].min()}..{params['n_chars'].max()}")
    print("arms drawn:   " + ", ".join(f"{a}={c}" for a, c in zip(A.ARMS, arm_counts)))

    n_batches = (n + BATCH_PAGES - 1) // BATCH_PAGES
    blobs = [b""] * n
    ok = np.zeros(n, dtype=bool)
    row_ink = np.zeros((n, PAGE_H), bool)
    meas = {k: np.zeros(n, v) for k, v in A.ARM_MEASURED_DTYPES.items()}
    measured = {k: np.zeros(n, v) for k, v in MEASURED_DTYPES.items()}

    def absorb(bi, bl, me, md, ri, bok):
        lo = bi * BATCH_PAGES
        blobs[lo:lo + len(bl)] = bl
        ok[lo:lo + len(bok)] = bok
        row_ink[lo:lo + len(ri)] = ri
        for k in meas:
            meas[k][lo:lo + len(me[k])] = me[k]
        for k in measured:
            measured[k][lo:lo + len(md[k])] = md[k]

    todo = []
    for bi in range(n_batches):
        part = os.path.join(ckpt_dir, f"part_{bi:05d}.npz")
        lo = bi * BATCH_PAGES
        if not args.restart and os.path.exists(part):
            try:
                d = np.load(part)
                absorb(bi, _unpack_blobs(d["jxl_data"], d["jxl_off"]),
                       {k: d["m_" + k] for k in meas}, {k: d["t_" + k] for k in measured},
                       d["row_ink"], d["ok"])
                continue
            except Exception as exc:
                print(f"checkpoint {part} unreadable ({exc}); re-rendering batch {bi}")
        todo.append((bi, list(zip(stories[lo:lo + BATCH_PAGES],
                                  lrows[lo:lo + BATCH_PAGES],
                                  arows[lo:lo + BATCH_PAGES])), font_dir))
    print(f"{n_batches - len(todo)}/{n_batches} batches restored from {ckpt_dir}, "
          f"{len(todo)} to render")

    t0 = time.time()
    if todo:
        # PRE-WARM the luaotfload font cache single-threaded. the first lualatex run that
        # sees a new ttf builds a cache under TEXMFVAR; N workers doing that concurrently
        # race on the same file and some of them fail.
        with tempfile.TemporaryDirectory(prefix="tsjxl_warm_") as td:
            warm = [it for it in todo[0][1]
                    if FAMILY_ENGINE[FAMILIES[it[1]["font_family"]]] == "lualatex"][:1]
            if warm:
                _render_pages(warm, td, "warmup", "lualatex", font_dir)
                print("luaotfload cache warmed")
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            done = 0
            for bi, bl, me, md, ri, bok in pool.imap_unordered(render_batch, todo):
                absorb(bi, bl, me, md, ri, bok)
                data, off = _pack_blobs(bl)
                np.savez_compressed(
                    os.path.join(ckpt_dir, f"part_{bi:05d}.npz"),
                    jxl_data=data, jxl_off=off, row_ink=ri, ok=bok,
                    **{"m_" + k: v for k, v in me.items()},
                    **{"t_" + k: v for k, v in md.items()})
                done += 1
                if done % 10 == 0 or done == len(todo):
                    el = time.time() - t0
                    # flush: this script is meant to be launched detached with its stdout
                    # redirected to a log, and python block-buffers a redirected stdout --
                    # so without this the progress of a multi-hour run is invisible until
                    # it finishes, which is precisely when you no longer need it.
                    print(f"rendered {done}/{len(todo)} batches ({int(ok.sum())} good rows, "
                          f"{done * BATCH_PAGES / max(el, 1e-9):.0f} pages/s)", flush=True)
    render_s = time.time() - t0

    dropped = int((~ok).sum())
    print(f"dropped {dropped} of {n} snippets that would not render "
          f"({dropped / max(n, 1):.3%})")
    assert ok.sum() > 0.9 * n, f"only {int(ok.sum())}/{n} rendered; something is broken"
    keep = np.nonzero(ok)[0]
    blobs = [blobs[i] for i in keep]
    stories = [stories[i] for i in keep]
    params = {k: v[keep] for k, v in params.items()}
    arms = {k: v[keep] for k, v in arms.items()}
    meas = {k: v[keep] for k, v in meas.items()}
    measured = {k: v[keep] for k, v in measured.items()}
    row_ink = row_ink[keep]
    nk = len(blobs)

    # ---- the report ----------------------------------------------------------------
    print(report(params, arms, meas, measured, row_ink, render_s, nk))

    enc = np.full((nk, ENC_LEN), PAD_ID, dtype=np.int16)
    for i, s in enumerate(stories):
        ids = [ord(c) for c in s[:ENC_LEN]]
        enc[i, : len(ids)] = ids

    # HELD-OUT SPLIT, recorded here rather than re-derived by every consumer. 0 = train,
    # 1 = val; the seed is recorded so the split is reproducible from the file alone.
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(nk)
    split = np.zeros(nk, dtype=np.int8)
    split[perm[:int(round(nk * args.val_fraction))]] = 1
    print(f"split: {int((split == 0).sum())} train / {int((split == 1).sum())} val "
          f"(seed {args.seed}, val_fraction {args.val_fraction})")

    data, off = _pack_blobs(blobs)
    px_gb = nk * PAGE_H * PAGE_W * 3 / 2 ** 30
    store_px = (args.store_pixels == "yes"
                or (args.store_pixels == "auto" and px_gb <= args.pixel_budget_gb))
    payload = {}
    if store_px:
        print(f"decoding {nk} bitstreams to pixels ({px_gb:.2f} GiB) ...")
        payload["img"] = decode_corpus(data, off, workers=args.workers)
    else:
        print(f"NOT storing pixels ({px_gb:.2f} GiB > budget {args.pixel_budget_gb} GiB); "
              f"use decode_corpus(d['jxl_data'], d['jxl_offsets']) -- the decode is "
              f"deterministic, so nothing is lost")

    extra = {k: v.astype(PARAM_DTYPES[k]) for k, v in params.items()}
    extra.update({k: v.astype(A.ARM_DTYPES[k]) for k, v in arms.items()})
    extra.update({k: v.astype(A.ARM_MEASURED_DTYPES[k]) for k, v in meas.items()})
    extra.update({k: v.astype(MEASURED_DTYPES[k]) for k, v in measured.items()})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(
        args.out, enc_tokens=enc, split=split,
        jxl_data=data, jxl_offsets=off, text_row_ink=row_ink,
        seed=np.int64(args.seed), val_fraction=np.float64(args.val_fraction),
        num_dropped=np.int64(dropped),
        codec_version=np.array(codec), jxl_quality=np.int32(A.JXL_QUALITY),
        jxl_effort=np.int32(A.JXL_EFFORT),
        page_shape=np.array([PAGE_H, PAGE_W, 3], np.int32),
        font_family_names=np.array(FAMILIES),
        font_series_names=np.array(SERIES_CODES),
        font_shape_names=np.array(SHAPE_CODES),
        arm_names=np.array(A.ARMS),
        layout_spec=np.array(json.dumps(LAYOUT_SPEC)),
        arm_spec=np.array(A.spec_json()),
        **payload, **extra)
    print(f"wrote {args.out}: enc {enc.shape} jxl {data.nbytes / 2**20:.1f} MiB"
          + (f" img {payload['img'].shape}" if store_px else ""))
    print("params recorded: " + ", ".join(sorted(extra)))
    print(f"checkpoints kept in {ckpt_dir} -- delete when you are happy with the npz")


def report(params, arms, meas, measured, row_ink, render_s, nk):
    """the numbers the specification asks for, printed at the end of every run.

    per-arm AND per-typeface, never pooled-only: a pooled row-blankness number cannot see
    a stratum that is itself rigid, which is exactly the defect the previous corpus had."""
    L = []
    a = np.asarray
    L.append("\n==== corpus report ====")
    L.append(f"n = {nk}   render wall time {render_s:.1f}s  "
             f"({nk / max(render_s, 1e-9):.1f} pages/s aggregate)")
    b, bpp = meas["jxl_bytes"].astype(float), meas["jxl_bpp"].astype(float)
    q = np.percentile(b, [5, 25, 50, 75, 95])
    L.append(f"\n-- q90 encoded size --\n  bytes  mean {b.mean():.0f}  "
             f"p05/p25/p50/p75/p95 {q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f}/{q[4]:.0f}"
             f"  max {b.max():.0f}\n  bpp    mean {bpp.mean():.3f}  "
             f"p50 {np.median(bpp):.3f}  max {bpp.max():.3f}")
    r = meas["q90_rmse"].astype(float)
    p = meas["q90_psnr"].astype(float)
    L.append("\n-- q90 decode error vs the PRE-ENCODE buffer --")
    L.append("  (a CHARACTERISATION OF THE CODEC. it is not a reconstruction target and "
             "nothing\n   downstream may use it as one: the pre-encode buffer is never "
             "stored.)")
    qq = np.percentile(r, [5, 50, 95])
    L.append(f"  rmse (8-bit code values)  mean {r.mean():.3f}  "
             f"p05/p50/p95 {qq[0]:.3f}/{qq[1]:.3f}/{qq[2]:.3f}  max {r.max():.3f}")
    L.append(f"  max |err| per page        mean {meas['q90_max_abs'].mean():.2f}  "
             f"max {meas['q90_max_abs'].max():.0f}")
    L.append(f"  psnr (dB)                 mean {p.mean():.2f}  min {p.min():.2f}  "
             f"max {p.max():.2f}")
    L.append(f"\n-- tokens --\n  {A.TOKENS_PER_IMAGE} tokens/image at a "
             f"{A.PATCH}x{A.PATCH} patch tokenizer ({A.PAGE_W}x{A.PAGE_H} RGB); "
             f"{(A.PAGE_W // 8) * (A.PAGE_H // 8)} at 8x8.\n"
             f"  the encoder row is {ENC_LEN} ascii tokens, so the image costs "
             f"{A.TOKENS_PER_IMAGE / ENC_LEN:.2f}x the text it depicts\n"
             f"  (the deleted pipeline spent 480 tokens on <= 96 characters: 5.0x).")

    def strat(name, codes, labels):
        L.append(f"\n-- per {name} --")
        L.append(f"  {'':10s} {'n':>7s} {'blank@':>7s} {'worst':>6s} {'always':>6s} "
                 f"{'ink':>7s} {'inkstd':>7s} {'bytes':>7s} {'rmse':>6s}")
        for ci, lab in enumerate(labels):
            m = a(codes) == ci
            if not m.any():
                continue
            rb = row_ink[m].mean(axis=0)
            blank = 1.0 - rb
            L.append(f"  {lab:10s} {int(m.sum()):7d} {int(blank.argmax()):7d} "
                     f"{blank.max():6.3f} {int((blank == 1.0).sum()):6d} "
                     f"{measured['ink_fraction'][m].mean():7.4f} "
                     f"{measured['ink_fraction'][m].std():7.4f} "
                     f"{b[m].mean():7.0f} {r[m].mean():6.3f}")
    strat("arm", arms["arm"], A.ARMS)
    strat("typeface", params["font_family"], FAMILIES)
    L.append("\n  blank@ = the raster row that is textless in the largest fraction of that")
    L.append("  stratum's samples; worst = that fraction; always = rows textless in 100%.")
    L.append("  the requirement is always == 0 in EVERY stratum, not merely pooled.")

    pooled_blank = 1.0 - row_ink.mean(axis=0)
    L.append(f"\n  pooled: worst row {int(pooled_blank.argmax())} textless in "
             f"{pooled_blank.max():.3f} of samples; "
             f"{int((pooled_blank == 1.0).sum())} rows textless in 100%")

    L.append("\n-- arm parameter distributions (drawn, then realised) --")
    d = arms["arm"] == 0
    if d.any():
        occ = meas["d_occupancy"][d].astype(float)
        L.append(f"  dragon   n={int(d.sum())}  order {arms['d_order'][d].min()}"
                 f"..{arms['d_order'][d].max()}  "
                 f"amp_frac {arms['d_amp_frac'][d].min():.3f}"
                 f"..{arms['d_amp_frac'][d].max():.3f} (cap {A.MAX_AMP_FRAC})  "
                 f"occupancy mean {occ.mean():.3f} max {occ.max():.3f} "
                 f"(cap {A.MAX_OCCUPANCY})")
    c = arms["arm"] == 1
    if c.any():
        L.append(f"  checker  n={int(c.sum())}  period {arms['c_period'][c].min():.2f}"
                 f"..{arms['c_period'][c].max():.2f} px  theta 0..pi/2  "
                 f"min contrast vs text {arms['c_contrast_min'][c].min():.2f} "
                 f"(floor {A.CHECK_MIN_CONTRAST})  "
                 f"pair separation >= {arms['c_separation'][c].min():.3f}")
    s = arms["arm"] == 2
    if s.any():
        L.append(f"  subpixel n={int(s.sum())}  alpha {arms['s_alpha'][s].min():.2f}"
                 f"..{arms['s_alpha'][s].max():.2f}  "
                 f"fir {arms['s_fir'][s].min():.2f}..{arms['s_fir'][s].max():.2f} subpx  "
                 f"gamma {arms['s_gamma'][s].min():.2f}..{arms['s_gamma'][s].max():.2f}  "
                 f"bgr {float((arms['s_order'][s] == 1).mean()):.2f}")
    return "\n".join(L)


if __name__ == "__main__":
    main()

# prepare_tinystories_jxl.py -- tinystories text -> continuous-tone JPEG XL image pairs
#
# THE DATA IS IMAGES. the encoder reads ONE WHOLE STORY as raw ascii; the decoder target is
# a 320x960 RGB PAGE, JPEG XL encoded at quality 90, and THE q90 DECODE IS THE IMAGE. there
# is exactly one codec and its version is recorded in the npz, because the codec is part of
# the specification of the data.
#
# ONE WHOLE TINYSTORY PER PAGE
# ----------------------------
# there is no snippet. the previous cut of this file cut every story to SNIPPET_CHARS = 96
# characters at a word boundary, drew a per-document `n_chars` budget in [20, 96], and used
# that budget to ESTIMATE the typeset height of the block so it could place it -- so the
# page geometry, the point size range and the vertical placement were all functions of a
# character budget rather than of the text. all of it is gone: SNIPPET_CHARS, N_CHARS_LO/HI,
# the n_chars draw, cut_to(), snippet_of(), and block_h_est with the block-relative
# y_offset it fed. a story goes on a page. the median TinyStory is 784 printable characters
# and the longest in the first 300k is 5495; at the drawn point sizes most fit, and one
# that does not CLIPS at the media box. the clip is the render, not a defect to engineer
# around, and the fraction of clipped pages is REPORTED rather than controlled.
#
# THE PIPELINE
# ------------
#   TinyStories-train.txt (huggingface CDN over urllib -- no `datasets`, no
#     `huggingface_hub`; the file is a flat utf-8 stream split on <|endoftext|>)
#     -> sanitize to printable ascii + latex-escape. NO truncation anywhere.
#     -> batched pdflatex / lualatex, ONE PAGE PER STORY on a 320x960 pt media box
#     -> pdftoppm -gray -scale-to-x 960 -scale-to-y 960   (3x horizontal, 1x vertical:
#        the anisotropic sampling an RGB-stripe subpixel renderer wants; poppler already
#        antialiases, so no vertical supersampling is needed)
#     -> image_arms.render_page: one of three drawn augmentation arms, composited in
#        linear light, encoded to 8-bit sRGB, handed to cjxl -q 90, decoded by djxl
#     -> pairs.npz {enc_data/enc_offsets (the ascii, PACKED -- stories are 100..5500
#        characters and a rectangular array padded to the longest is mostly padding;
#        enc_matrix() materialises the [N, max_len] view for consumers), jxl_data/
#        jxl_offsets (the bitstreams), img [N,960,320,3] uint8 (the q90 decode),
#        split [N] int8, the layout draws, the arm draws, and the codec version string}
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
# leading, horizontal condensation, vertical origin and margins, seeded off --seed, and
# every draw is recorded in the npz. what is NOT drawn any more is the amount of text:
# that is the story's, and the story is not negotiable.
#
# the tall family (see build_tall_font) is likewise inherited: a synthesized 5.6:1
# TrueType face that makes "a glyph is about one character cell" false on a quarter of the
# corpus.
#
# needs on the render box: a LaTeX distribution providing BOTH pdflatex and lualatex, with
# geometry / fix-cm / graphicx / fontspec and the Computer Modern Type1 fonts; poppler's
# pdftoppm; fonttools in the python env; and libjxl's cjxl/djxl on PATH (v0.12.0 -- see
# image_arms.codec_version, recorded into the npz).
#
# ON DEBIAN THAT IS: texlive-latex-base texlive-latex-extra texlive-fonts-recommended
# texlive-luatex texlive-xetex poppler-utils.
#
# ON A MACHINE WITHOUT ROOT (a laptop, a shared box) it is TinyTeX, which installs entirely
# under $HOME:
#     curl -sL https://yihui.org/tinytex/install-bin-unix.sh | sh
#     ~/Library/TinyTeX/bin/universal-darwin/tlmgr install cm-super luatexbase ctablestack
#     brew install poppler        # /opt/homebrew is user-owned; pdftoppm, pdffonts
# the TinyTeX installer's last step wants root to symlink its binaries into /usr/local/bin
# and is EXPECTED to fail without it; the distribution itself is complete either way, and
# _ensure_tex_on_path() below finds it, so nothing needs a shell profile edited.
#
# WHY NOT tectonic, since it is one self-contained binary and the obvious choice here: it
# is XeTeX-only, and under XeLaTeX this preamble runs in TU encoding, where \fontfamily{cmss}
# and \fontfamily{cmtt} are UNDEFINED SHAPES and LaTeX silently substitutes Latin Modern
# Roman for both -- measured: a two-page probe embedded LMRoman9 and LMRoman12 where cmssi9
# and cmitt10 were asked for, with the substitution confined to a font warning in the log.
# Latin Modern is Computer Modern's lookalike, so the pages would have looked right and two
# of the four typeface strata would have been the SAME FACE as the third. adding
# \usepackage[OT1]{fontenc} does fix it (the same probe then embeds genuine CMSSI9/CMITT10
# and reports identical \ht/\dp), but the fix is a preamble change made to accommodate an
# engine the corpus was not specified against, so the engines the spec names are used
# instead. tectonic is not a supported path here.
#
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
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import image_arms as A
import page                                                    # noqa: E402
import page_layout as PL                                                  # noqa: E402


# ---- finding the typesetter ------------------------------------------------------
# a system-wide texlive puts pdflatex on PATH and none of this does anything. a rootless
# TinyTeX does not: its installer's final step symlinks the binaries into /usr/local/bin
# and that step needs root, so on a machine where it was declined the distribution is
# complete and invisible. PATH is repaired HERE, in the process that shells out to the
# engine, rather than in a shell profile, because the workers are spawned and a profile is
# not a property of the corpus build.
#
# $TEXBINDIR overrides everything, for a distribution in none of these places.
TEX_BIN_GLOBS = [
    "~/Library/TinyTeX/bin/*",      # TinyTeX on macOS
    "~/.TinyTeX/bin/*",             # TinyTeX on linux
    "/usr/local/texlive/*/bin/*",   # a manual texlive install
]
TEX_BINARIES = ["pdflatex", "lualatex"]


def _ensure_tex_on_path():
    """prepend the first directory that holds ALL of TEX_BINARIES to os.environ['PATH'].

    all of them, not any: a distribution with pdflatex but no lualatex renders the three CM
    families and drops the entire tall stratum through render_batch's per-story fallback,
    which is a quarter of the corpus disappearing into a drop count."""
    import glob
    have = [b for b in TEX_BINARIES
            if any(os.access(os.path.join(d, b), os.X_OK)
                   for d in os.environ.get("PATH", "").split(os.pathsep) if d)]
    if len(have) == len(TEX_BINARIES):
        return None
    cands = ([os.environ["TEXBINDIR"]] if os.environ.get("TEXBINDIR") else [])
    for pat in TEX_BIN_GLOBS:
        cands += sorted(glob.glob(os.path.expanduser(pat)))
    for d in cands:
        if all(os.access(os.path.join(d, b), os.X_OK) for b in TEX_BINARIES):
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            return d
    return None


TEX_BIN_DIR = _ensure_tex_on_path()

# ---- geometry / token space ------------------------------------------------------
# NO PAGE CONSTANTS. Geometry is a Page, drawn per document, passed explicitly -- see
# page.py for why the globals had to go rather than gain a second value.
PAD_ID = 1024
BATCH_PAGES = 100                 # 100 x 0.92 MB of PGM is a ~92 MB scratch dir per
                                  # worker. the page is 22x the pixels it was, so the
                                  # 500-page batch that was 50 MB would now be 460 MB per
                                  # worker and 6.4 GB across 14 of them.

# ---- the corpus ------------------------------------------------------------------
# urllib and a split on <|endoftext|>. `datasets` / `huggingface_hub` / `transformers` are
# not dependencies of this repo and are not going to become one to read a text file.
HF_BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
CORPUS_FILES = {"train": "TinyStories-train.txt", "valid": "TinyStories-valid.txt"}
CORPUS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
STORY_SEP = "<|endoftext|>"
MIN_STORY_CHARS = 20              # a "story" of under 20 printable characters is a parse
                                  # artifact of the separator, not a story. there is no
                                  # upper bound: that would be the snippet cap again.


def fetch_corpus(split="train", root=CORPUS_DIR, quiet=False):
    """download CORPUS_FILES[split] into `root` if it is not already complete; return the
    path. resumable via HTTP Range, because the train file is 1.9 GB and a killed transfer
    that restarts from zero is how corpus prep becomes an afternoon.

    completeness is decided by Content-Length, never by existence: a truncated file from an
    interrupted run is the failure mode that silently produces a short corpus."""
    os.makedirs(root, exist_ok=True)
    url = HF_BASE + CORPUS_FILES[split]
    path = os.path.join(root, CORPUS_FILES[split])
    part = path + ".part"
    ua = {"User-Agent": "attn_demo-corpus-fetch/1 (urllib)"}
    with urllib.request.urlopen(
            urllib.request.Request(url, method="HEAD", headers=ua)) as r:
        total = int(r.headers["Content-Length"])
    if os.path.exists(path) and os.path.getsize(path) == total:
        return path
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have >= total:
        have = 0
    hdrs = dict(ua, **({"Range": f"bytes={have}-"} if have else {}))
    with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs)) as r, \
            open(part, "ab" if have else "wb") as fh:
        got = have
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            fh.write(chunk)
            got += len(chunk)
            if not quiet:
                print(f"\r  {CORPUS_FILES[split]}  {got / 2**20:8.1f} / "
                      f"{total / 2**20:.1f} MiB", end="", flush=True)
    if not quiet:
        print()
    if os.path.getsize(part) != total:
        raise RuntimeError(f"short download: {os.path.getsize(part)} != {total}")
    os.replace(part, path)
    return path


def iter_stories(path, limit=None, skip=0):
    """yield WHOLE sanitized stories. streamed, because the caller only ever wants the
    first --num_stories of a 1.9 GB file and there is no reason to hold the rest."""
    n, seen, buf = 0, 0, ""
    with open(path, encoding="utf-8", errors="replace") as fh:
        while True:
            block = fh.read(1 << 22)
            if not block:
                break
            buf += block
            while True:
                i = buf.find(STORY_SEP)
                if i < 0:
                    break
                s, buf = sanitize(buf[:i]), buf[i + len(STORY_SEP):]
                if len(s) >= MIN_STORY_CHARS:
                    # SKIP IS COUNTED IN STORIES THAT WOULD HAVE BEEN YIELDED, not in bytes
                    # or in separators, so two machines given disjoint [skip, skip+limit)
                    # windows render disjoint TEXT. Splitting by seed instead would render
                    # the same stories twice under different layouts -- more fields, but a
                    # corpus whose text side is duplicated.
                    if seen < skip:
                        seen += 1
                        continue
                    yield s
                    n += 1
                    if limit is not None and n >= limit:
                        return
    s = sanitize(buf)
    if len(s) >= MIN_STORY_CHARS and seen >= skip:
        yield s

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
# POINT SIZES. the page is 320x960 pt at 1 pt == 1 px, so a point size IS a pixel size.
#
# PROVENANCE, since this is a constant an architecture depends on: the range is FORCED to
# span the regime, not fitted to the corpus. it is NOT chosen so that a story of the median
# length fits -- choosing it that way is exactly the "size the font against the measured
# story length" mechanism this rewrite deletes, and it would also hide the clipping regime
# that the arms and the codec have to survive. what is asserted is only the two ends:
#   * at the SMALL end a glyph must still be a glyph. cmr's x-height is ~0.43 em, so 8 pt
#     is a 3.4 px x-height and a ~0.6 px stem -- faint grey rather than black, which is
#     legal here because nothing thresholds any more, and below that the letterforms stop
#     being distinguishable at all rather than merely being hard.
#   * at the LARGE end the page must be able to overflow. 24 pt cmr in a 280 pt column is
#     ~25 characters a line and ~33 lines, i.e. ~830 characters -- around the median story,
#     so the top of the size range clips the top half of the corpus.
# the tall face is set SMALLER, not larger, and the reason is arithmetic: its x-height band
# is TALL_BODY/TALL_UPM = 1.9 em (against cmr's 0.43) and its ascender is 3.0 em, so one
# tall line at 16 pt is already 62 px of ink. its range 5..16 pt puts its x-height in
# 9.5..30 px -- comparable to or larger than the CM families at the same nominal size,
# which is the point of the family, while leaving room for more than three lines on a page.
#
# THE RANGE IS UNCHANGED AND THE DRAW IS NO LONGER UNIFORM. the reason is not "so the median
# story fits":
#
# MEASURED, and it is why the range did not move: raising the top of the range to 32 pt was
# tried in the same change as the shaped text region, and the two together took the fraction
# of stories that fit whole from 62.5% to 26.5% on a 120-page build -- the typeset block ran
# a median 2772 pt against a 960 pt page and only 43% of it was visible. the clip is the
# render and it is not a defect, but a corpus in which three quarters of every encoder row
# describes ink that is not on the page is a corpus whose PAIRING has been degraded to buy
# density, and that is the same trade as the greyscale one. the shaped region already moved
# the ink; the size range did not need to.
#   * uniform over 8..24 has mean 16, and at 16 pt a median story covers about a fifth of
#     the page. the CENTRE of the old draw was the sparse regime, so the sparse regime was
#     the corpus and the dense one was a tail. that is a statement about the distribution,
#     not about any individual page.
#   * `size_gamma` is drawn per document and the size is picked at u**gamma through the
#     family's list. gamma < 1 pushes a document's draw toward the top of the range, gamma >
#     1 toward the bottom. so the corpus contains a "mostly small type" population and a
#     "mostly huge type" population instead of one uniform smear, and BOTH ends are dense.
# the point size is still INDEPENDENT OF THE TEXT: gamma is drawn from the seed, nothing
# measures the story, and a bigger range clips MORE pages rather than fewer. the deleted
# mechanism (estimate block height from a character budget, choose the size so it fits) is
# not what this is.
FONT_SIZES = {"cmr": list(range(8, 25)),
              "cmss": list(range(8, 25)),
              "cmtt": list(range(8, 25)),
              "tall": list(range(5, 17))}
# log-uniform, straddling 1: the median document draws close to uniform and the tails are a
# factor of ~2.2 in either direction. drawn per document and RECORDED, so a consumer can
# stratify on it.
SIZE_GAMMA_LO, SIZE_GAMMA_HI = 0.45, 2.20
# vertical extent of the first line's ink above its baseline, in em, per family. used to
# turn the drawn "top of ink" into the TeX baseline lift, so y_offset means the same thing
# for a 16pt cmr line and a 12pt tall line.
FAMILY_ASCENT_EM = {"cmr": 0.75, "cmss": 0.75, "cmtt": 0.75,
                    "tall": (1.55 * TALL_BODY) / TALL_UPM}
# the vertical extent of ONE LINE of the family, in em: ascender + descender. leading is
# expressed as a multiple of THIS rather than of the point size, because the tall face's
# line is 3.9 em and the CM families' is 1.0 em -- a leading_ratio that means "lines just
# touch" for cmr means "lines overlap by 300%" for tall, and the previous file, which
# multiplied the point size directly, had exactly that defect: at leading 1.2 and 20 pt the
# tall family's 78 px lines sat on a 24 px pitch and the page was solid ink. MEASURED from
# the face's own metrics (TALL_ASC - TALL_DESC) / TALL_UPM, not eyeballed.
FAMILY_BODY_EM = {"cmr": 1.0, "cmss": 1.0, "cmtt": 1.0,
                  "tall": (TALL_ASC - TALL_DESC) / TALL_UPM}
LEADING_LO, LEADING_HI = 0.95, 1.60      # baselineskip = leading_ratio * font_size *
                                         # FAMILY_BODY_EM. <1 lets consecutive lines' ink
                                         # touch/merge, which is what kills a fixed row
                                         # pitch.
# VERTICAL PLACEMENT. y_offset is now a JITTER on the top of the annealed text band rather
# than an absolute page coordinate: the first line's ink is intended at
# `lay_band_top + y_offset`, so the layout chooses where the block goes and this draw
# perturbs it. it keeps both of its old properties -- a negative draw puts ink on row 0 and
# clips the top of the first line, and the draw is INDEPENDENT OF THE TEXT (there is still
# no block-height estimate and still no character budget for one to be estimated from). the
# range is symmetric now, because a band top is a two-sided thing in a way that a page top
# is not.
Y_TOP_LO, Y_TOP_HI = -12.0, 30.0
# ---- SHAPED NEGATIVE SPACE ---------------------------------------------------------
# see page_layout.py for the mechanism and for why it exists. these are the per-document
# draws its objective is annealed against. all of them are drawn from the seed alone.
#   lay_key    -- 63-bit key; seeds the cat-map site process and the metropolis walk
#   lay_sites  -- number of voronoi cells
#   lay_burn   -- cat-map iterations discarded before the sites are read off
#   lay_fill   -- target text-region area as a fraction of the page
#   lay_cx/cy  -- target centroid of the text region, in page fractions. THIS is the draw
#                 that stops the empty space from always being the bottom four fifths: it
#                 is uniform over the page, so ink sits low as often as it sits high.
#   lay_spread -- target rms radius of the text region about its centroid. 0.408 is the
#                 value for a region covering the whole page uniformly, so the top of the
#                 range is "spans the page" and the bottom is "one compact blob".
#   lay_aniso  -- target (var_x - var_y)/(var_x + var_y): -1 is a tall column, +1 a wide
#                 band, 0 isotropic.
LAY_SITES_LO, LAY_SITES_HI = 3, 14
LAY_BURN_LO, LAY_BURN_HI = 4, 20
LAY_FILL_LO, LAY_FILL_HI = 0.34, 0.97
LAY_CENTRE_LO, LAY_CENTRE_HI = 0.12, 0.88
LAY_SPREAD_LO, LAY_SPREAD_HI = 0.11, 0.40
LAY_ANISO_LO, LAY_ANISO_HI = -0.85, 0.85
#   lay_yfrac  -- how far down its own band the flow starts, as a fraction of the band
#                 height. see page_layout.line_shapes(): without it a short story always
#                 lands against the top of its region, which is the defect at a smaller
#                 scale. text-independent, and the tail clips.
LAY_YFRAC_LO, LAY_YFRAC_HI = 0.0, 0.22
#   lay_minw   -- the narrowest line the flow may be given, as a fraction of this
#                 document's own column_w. see page_layout.min_line_w(): a 28 pt absolute
#                 floor alone let the annealed region hand the flow an 80 pt column inside a
#                 declared 272 pt one, and a story set four characters to the line is a
#                 block many PAGES tall. narrow columns are meant to be a DRAW, not the
#                 default outcome of the region search.
LAY_MINW_LO, LAY_MINW_HI = 0.24, 0.62
#                 NOTE the range came DOWN once the two-pass size fit existed. minw was
#                 first set at 0.38..0.85 as the sole guard against line-count blowup, and
#                 at that setting it killed too many raster rows: the text band's median
#                 height fell to 488 pt and the window the block was fitted into to 406 pt,
#                 so the fit dutifully shrank the type to the 8 pt floor on 64% of documents
#                 and the corpus came out sparser than the one it replaced. the fit is the primary guard now; minw only has to
#                 stop a column so narrow it sets four characters to the line.
# PROVENANCE for those two numbers, because they trade one measured quantity against
# another and the trade is the whole content of the choice. capacity is estimated as
# sum(parshape lengths)/(0.5 em) over 400 drawn layouts; placement spread is the sd of the
# first baseline in page fractions. MEASURED, on the layouts, not on a hunch:
#   lay_yfrac<=0.00  fill>=0.26   capacity 689 chars   placement sd 0.163
#   lay_yfrac<=0.20  fill>=0.26   capacity 634         placement sd 0.159
#   lay_yfrac<=0.45  fill>=0.26   capacity 562         placement sd 0.177
#   lay_yfrac<=0.30  fill>=0.35   capacity 619         placement sd 0.162
# the top of the yfrac range buys very little spread for a lot of capacity, because
# lay_band_top already moves the flow; what yfrac buys that band_top does not is moving a
# SHORT story off the top of a tall band, which no aggregate over all story lengths shows
# well.
#
# the top of the range then came DOWN again, 0.30 -> 0.22, when the two-pass size fit
# arrived: yfrac eats the window the fit aims the block at, so every point of it is paid for
# twice, once in capacity and once in a smaller fitted point size. at 0.22 with the fit in
# place a 300-page build reads "fit on the page whole" 70.2% against the old
# rectangle-column corpus's 67.8% -- so the shaped region costs no pairing at all any more.
X_LEFT_LO, X_LEFT_HI = 0.0, 22.0         # left margin, pt (2x the old page's, as is the
X_RIGHT_LO, X_RIGHT_HI = 0.0, 18.0       # page width)
COLUMN_FRAC_LO, COLUMN_FRAC_HI = 0.55, 1.0
MIN_COLUMN_W = 60.0                      # pt; floor on the text column width
# ANISOTROPIC CONDENSATION. the page body is typeset into a column of width
# column_w/aspect and then \scalebox{aspect}[1.0]-ed back down, so glyphs are squeezed
# horizontally while their height and the leading are untouched.
#
# NOTE ON WHY THE FLOOR MOVED. under the old 1-bit pipeline the floor existed because a
# condensed stem narrower than ~0.4 px THRESHOLDED AWAY to a blank page. there is no
# threshold any more -- a 0.2 px stem renders as a faint grey -- so the constraint is now
# only that a stem stay above about one code value of coverage, which is a good deal
# looser.
ASPECT_FLOOR = 0.35
ASPECT_MIN_PT = {"cmr": 5.0, "cmss": 5.0, "cmtt": 5.0, "tall": 4.0}
# aspect = 1 - (1-lo)*u^ASPECT_SKEW. the whole [lo,1] range still occurs (so the axis is
# sweepable), but density is higher near 1 because condensation multiplies the ink area by
# `aspect` and a uniform draw (mean 0.68) throws away a third of the corpus' ink.
ASPECT_SKEW = 2.0
# FAMILY_ADV_EM (mean advance width per character, per family) is GONE with the block
# height estimate it fed. it existed only to guess how many lines a character budget would
# make, and there is no character budget.

LAYOUT_SPEC = {
    "note": "per-document layout draws; all independent given --seed unless noted",
    "families": FAMILIES,
    "family_p": FAMILY_P,
    "family_engine": FAMILY_ENGINE,
    "family_variants": {k: [[s, sh, w] for s, sh, w in v] for k, v in FAMILY_VARIANTS.items()},
    "font_sizes_pt": FONT_SIZES,
    "font_size_dist": "font_sizes_pt[family][int(u**size_gamma * len)], u ~ U(0,1); "
                      "size_gamma ~ logU(%.2f, %.2f) per document. NOT uniform, and NOT a "
                      "function of the text: gamma is drawn from the seed."
                      % (SIZE_GAMMA_LO, SIZE_GAMMA_HI),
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
                      "note": "baselineskip_pt = leading_ratio * font_size_pt * "
                              "family_body_em",
                      "family_body_em": FAMILY_BODY_EM},
    "aspect_scale": {"dist": "1 - (1-lo)*u^%.1f, u~U(0,1)" % ASPECT_SKEW,
                     "lo": "max(%.2f, %s[family]/font_size)" % (ASPECT_FLOOR, ASPECT_MIN_PT),
                     "hi": 1.0,
                     "note": "horizontal-only scale; text is set at column_w/aspect then "
                             "\\scalebox{aspect}[1.0]"},
    "y_offset_pt": {"dist": "uniform", "lo": Y_TOP_LO, "hi": Y_TOP_HI,
                    "note": "JITTER on the annealed text band's top. intended top of first "
                            "line ink = lay_band_top + y_offset, and the tex baseline lift "
                            "= that + FAMILY_ASCENT_EM*font_size. INDEPENDENT OF THE TEXT: "
                            "there is no block-height estimate and no character budget for "
                            "one to be estimated from."},
    "negative_space": dict(
        PL.LAYOUT_SHAPE_SPEC,
        draws={"lay_sites": [LAY_SITES_LO, LAY_SITES_HI],
               "lay_burn": [LAY_BURN_LO, LAY_BURN_HI],
               "lay_fill": [LAY_FILL_LO, LAY_FILL_HI],
               "lay_cx": [LAY_CENTRE_LO, LAY_CENTRE_HI],
               "lay_cy": [LAY_CENTRE_LO, LAY_CENTRE_HI],
               "lay_spread": [LAY_SPREAD_LO, LAY_SPREAD_HI],
               "lay_aniso": [LAY_ANISO_LO, LAY_ANISO_HI],
               "lay_yfrac": [LAY_YFRAC_LO, LAY_YFRAC_HI],
               "lay_minw": [LAY_MINW_LO, LAY_MINW_HI],
               "dist": "uniform, independent, from the seed"},
        why="a 700-char story at 13pt filled the top fifth of the page and the other four "
            "fifths were the same flat rectangle on every page. the amount of empty space "
            "was never the problem -- its being in the same PLACE and the same SHAPE every "
            "time was, because a region predictable from the page index alone dominates "
            "any distortion measurement taken over it."),
    "family_ascent_em": FAMILY_ASCENT_EM,
    "x_offset_pt": {"dist": "uniform", "lo": X_LEFT_LO, "hi": X_LEFT_HI},
    "right_margin_pt": {"dist": "uniform", "lo": X_RIGHT_LO, "hi": X_RIGHT_HI},
    "column_frac": {"dist": "uniform", "lo": COLUMN_FRAC_LO, "hi": COLUMN_FRAC_HI},
    "column_w_pt": {"formula": "max(%.1f, column_frac * (%d - x_offset - right_margin))"
                    % (MIN_COLUMN_W, page.NOMINAL_W)},
    "text": {"unit": "ONE WHOLE STORY per page",
             "min_chars": MIN_STORY_CHARS, "max_chars": None,
             "note": "there is no snippet, no character budget and no truncation. the "
                     "encoder row holds exactly the story that was typeset."},
    "overflow_policy": "clip",
    "overflow_note":
        "a story that does not fit CLIPS. it is not resampled, not cut, and not reset to a "
        "smaller point size: the page body is emitted inside a \\raisebox{..}[0pt][0pt]{} "
        "of DECLARED zero height and depth, so TeX's page builder always accepts it and "
        "emits exactly one page per story (this is also what keeps the strict page-count "
        "check meaningful), and everything outside the media box is dropped by pdftoppm. "
        "the clip is silent in the tex log but MEASURED per document from TeX's own \\ht "
        "and \\dp of the box: `clipped` is 1 when the block's extent left the bottom of "
        "the media box and 2 when it left the top.",
    "page": {"drawn_per_document": True, "nominal_px": [page.NOMINAL_W, page.NOMINAL_H],
             "area_x_nominal": [page.AREA_LO, page.AREA_HI],
             "ratio_w_over_h": [page.RATIO_LO, page.RATIO_HI], "ratio_dist": "log-uniform",
             "min_side_px": page.MIN_SIDE, "snapped_to": None},
    "coverage_render": {"w": "page_w * %d" % page.SUBPX, "h": "page_h",
                        "cmd": "pdftoppm -gray -scale-to-x (page_w * %d) -scale-to-y page_h"
                               % page.SUBPX,
                        "note": "%dx horizontal / 1x vertical: the RGB-stripe sampling arm "
                                "2 needs. poppler antialiases its own grayscale output."
                                % page.SUBPX},
}

_LEN_SETUP = r"""\newsavebox{\pgbox}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0pt}
\setlength{\topskip}{0pt}
\lineskiplimit=-1000pt
\lineskip=0pt
\hbadness=10000 \vbadness=10000 \hfuzz=500pt \vfuzz=500pt
"""

_HEAD_PDF = r"""\documentclass{article}
\usepackage[%s]{geometry}
\usepackage{fix-cm}
\usepackage{graphicx}
"""

_HEAD_LUA = r"""\documentclass{article}
\usepackage[%s]{geometry}
\usepackage{fontspec}
\usepackage{graphicx}
\setmainfont[Path=%s]{tallface.ttf}
"""


def latex_head(engine, font_dir):
    """the preamble. `geometry` sets the INITIAL media box; each page then overrides it.

    Partitioning a render batch by page size was the obvious reading of "geometry sets one
    media box per document" and it cost a factor of fourteen: with the shape drawn per
    document, every group held exactly one page, so a 100-page multipage run became 100
    single-page pdflatex invocations and throughput fell from 326 pages/s to 22.5. The media
    box is not actually fixed per document -- pdfTeX exposes \\pdfpagewidth/\\pdfpageheight
    and LuaTeX \\pagewidth/\\pageheight as per-page primitives -- so one run holds every
    shape and the batch survives."""
    if engine == "pdflatex":
        head = _HEAD_PDF % page.NOMINAL.latex_geometry()
    else:
        head = _HEAD_LUA % (page.NOMINAL.latex_geometry(), font_dir.rstrip("/") + "/")
    return head + _LEN_SETUP + "\\begin{document}\n"


def page_size_directive(engine, pg):
    """set THIS page's media box. pdfTeX and LuaTeX spell the primitives differently."""
    if engine == "pdflatex":
        return f"\\pdfpagewidth={pg.w}bp\\relax\\pdfpageheight={pg.h}bp\\relax\n"
    return f"\\pagewidth={pg.w}bp\\relax\\pageheight={pg.h}bp\\relax\n"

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
    "y_offset": np.float32,     # intended top of first line ink, pt from page top
    "x_offset": np.float32,     # pt
    "right_margin": np.float32, # pt
    "column_frac": np.float32,  # drawn fraction of the available width
    "column_w": np.float32,     # pt
    "size_gamma": np.float32,   # point size = sizes[u**gamma * len], u ~ U(0,1)
    "family_body_em": np.float32,
    "lay_key": np.int64,        # seeds the cat-map site process AND the metropolis walk;
                                # the page's shape is reproducible from this row alone
    "lay_sites": np.int8, "lay_burn": np.int8,
    "lay_fill": np.float32,     # annealing targets, see page_layout.py
    "lay_cx": np.float32, "lay_cy": np.float32,
    "lay_spread": np.float32, "lay_aniso": np.float32, "lay_yfrac": np.float32,
    "lay_minw": np.float32, "blk_fill": np.float32,
    "story_chars": np.int32,    # length of the WHOLE story that was typeset. a
                                # measurement of the corpus, not a budget: nothing is
                                # drawn from it and nothing is cut to it.
}
# measured from the COVERAGE map (i.e. from the glyphs, before any arm is composited and
# before the codec sees anything). this is the layout-degeneracy instrumentation and it
# must stay a property of the text, not of the background: with a full-bleed checkerboard
# under the text every raster row carries signal trivially, and a row-variance check on
# the final image would have no teeth on that arm.
MEASURED_DTYPES = {
    "block_top": np.float32,     # pt from page top to the top of the typeset block, from
    "block_bottom": np.float32,  # TeX's own \ht/\dp. negative top / a bottom past page_h
                                 # is the story running off the media box.
    "clipped": np.int8,          # bitmask: 1 = ran off the bottom, 2 = ran off the top.
                                 # MEASURED and reported; nothing acts on it.
}
# measured by page_layout while it builds the shape, so they describe the REGION rather than
# the realised ink: the difference between the two is exactly "how much of its region did
# this story actually fill", which is the quantity the codec's rate ladder has to be set
# against. float32 across the board; the keys are page_layout's stats dict.
LAYOUT_MEASURED = ("lay_y0", "lay_area", "lay_void_cy", "lay_band_top", "lay_band_h",
                   "lay_energy", "lay_lines", "lay_minw_used",
                   # the two-pass size fit. `font_size` in the params is the DRAWN size;
                   # `size_final` is what was actually set, and the pair is what makes the
                   # fit auditable rather than a silent rewrite of a recorded draw.
                   "size_drawn", "size_final",
                   "blk_h_drawn",    # block height at the drawn size, from TeX (pass 1)
                   "blk_h_target",   # what blk_fill asked for
                   "blk_h_final")    # what pass 2 actually produced
MEASURED_DTYPES.update({k: np.float32 for k in LAYOUT_MEASURED})


def toolchain_version():
    """the engines and the rasteriser, as one line, RESOLVED -- absolute paths and version
    banners, not names. printed at the top of every run and reproduced in the sample-page
    figures, because "which pdflatex was this" is the first question about a corpus whose
    typesetter can come from three different places on one machine."""
    import shutil
    out = []
    for b, flag in [(t, "--version") for t in TEX_BINARIES] + [("pdftoppm", "-v")]:
        p = shutil.which(b)
        if p is None:
            out.append(f"{b}=MISSING")
            continue
        try:
            r = subprocess.run([p, flag], capture_output=True, timeout=60)
            v = (r.stdout + r.stderr).decode(errors="replace").splitlines()
            v = next((ln.strip() for ln in v if ln.strip()), "?")
        except Exception as exc:
            v = f"(version query failed: {exc})"
        out.append(f"{b}={v} [{p}]")
    if TEX_BIN_DIR:
        out.append(f"(tex bin dir prepended to PATH: {TEX_BIN_DIR})")
    return "\n            ".join(out)


def sanitize(text):
    """unicode-quote fixes + printable-ascii clamp; the ENCODER sees this string."""
    text = (text.replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u2018", "'").replace("\u2019", "'")
                .replace("\u2014", "-").replace("\u2013", "-"))
    text = "".join(c if 32 <= ord(c) < 127 else " " for c in text)
    return re.sub(r"\s+", " ", text).strip()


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
    gamma = np.exp(rng.uniform(math.log(SIZE_GAMMA_LO), math.log(SIZE_GAMMA_HI), size=n))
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
        u = rng.random(k) ** gamma[m]
        s = sizes[np.minimum((u * len(sizes)).astype(np.int64), len(sizes) - 1)]
        size[m] = s
        lo = np.maximum(ASPECT_FLOOR, ASPECT_MIN_PT[fname] / s)
        aspect[m] = 1.0 - (1.0 - lo) * rng.random(k) ** ASPECT_SKEW
    lead = rng.uniform(LEADING_LO, LEADING_HI, size=n).astype(np.float32)
    x = rng.uniform(X_LEFT_LO, X_LEFT_HI, size=n).astype(np.float32)
    rm = rng.uniform(X_RIGHT_LO, X_RIGHT_HI, size=n).astype(np.float32)
    cfrac = rng.uniform(COLUMN_FRAC_LO, COLUMN_FRAC_HI, size=n).astype(np.float32)
    pages = page.sample(n, seed)
    pg_w = np.array([p.w for p in pages], np.int32)
    pg_h = np.array([p.h for p in pages], np.int32)
    col_w = np.maximum(MIN_COLUMN_W, cfrac * (pg_w - x - rm)).astype(np.float32)
    body = np.array([FAMILY_BODY_EM[FAMILIES[i]] for i in fam], dtype=np.float32)
    baseline = (size * lead * body).astype(np.float32)
    y = rng.uniform(Y_TOP_LO, Y_TOP_HI, size=n).astype(np.float32)
    # SHAPED NEGATIVE SPACE. lay_key is the only one page_layout needs to reproduce a page's
    # site process and metropolis walk; the rest are its objective's targets. int64 because
    # the cat map is seeded through splitmix64 and a 32-bit key would collide across a
    # multi-million-document corpus.
    lay_key = rng.integers(1, 2 ** 62, size=n).astype(np.int64)
    lay_sites = rng.integers(LAY_SITES_LO, LAY_SITES_HI + 1, size=n).astype(np.int8)
    lay_burn = rng.integers(LAY_BURN_LO, LAY_BURN_HI + 1, size=n).astype(np.int8)
    lay_fill = rng.uniform(LAY_FILL_LO, LAY_FILL_HI, size=n).astype(np.float32)
    lay_cx = rng.uniform(LAY_CENTRE_LO, LAY_CENTRE_HI, size=n).astype(np.float32)
    lay_cy = rng.uniform(LAY_CENTRE_LO, LAY_CENTRE_HI, size=n).astype(np.float32)
    lay_spread = rng.uniform(LAY_SPREAD_LO, LAY_SPREAD_HI, size=n).astype(np.float32)
    lay_aniso = rng.uniform(LAY_ANISO_LO, LAY_ANISO_HI, size=n).astype(np.float32)
    lay_yfrac = rng.uniform(LAY_YFRAC_LO, LAY_YFRAC_HI, size=n).astype(np.float32)
    lay_minw = rng.uniform(LAY_MINW_LO, LAY_MINW_HI, size=n).astype(np.float32)
    # the block height this document ASKS for, as a fraction of its own window. log-uniform
    # and straddling 1: a third of the corpus asks to overflow. see _fit_sizes().
    blk_fill = np.exp(rng.uniform(math.log(BLK_FILL_LO), math.log(BLK_FILL_HI),
                                  size=n)).astype(np.float32)
    return {
        "font_family": fam.astype(np.int8),
        "font_series": ser,
        "font_shape": shp,
        "font_size": size,
        "leading_ratio": lead,
        "baselineskip": baseline,
        "page_w": pg_w, "page_h": pg_h,
        "aspect_scale": aspect.astype(np.float32),
        "y_offset": y,
        "x_offset": x,
        "right_margin": rm,
        "column_frac": cfrac,
        "column_w": col_w,
        "size_gamma": gamma.astype(np.float32),
        # RECORDED DERIVED, not re-derived downstream: page_layout needs the family's line
        # height in em to know which raster rows a baseline's ink covers, and it must not
        # import this file to get it (that is a cycle, and it would make the shape depend on
        # the corpus builder rather than on the row).
        "family_body_em": body.astype(np.float32),
        "lay_key": lay_key, "lay_sites": lay_sites, "lay_burn": lay_burn,
        "lay_fill": lay_fill, "lay_cx": lay_cx, "lay_cy": lay_cy,
        "lay_spread": lay_spread, "lay_aniso": lay_aniso, "lay_yfrac": lay_yfrac,
        "lay_minw": lay_minw, "blk_fill": blk_fill,
    }


def page_body(text, row, shape, pg):
    """one page of latex for `text` under the layout dict `row` (python scalars) and the
    (y0_pt, [(indent, length), ...]) shape page_layout drew for it.

    the whole body is a \\raisebox{-lift}[0pt][0pt]{} -- a box that DECLARES zero height
    and zero depth. that is deliberate: TeX's page builder then always accepts it, so a
    story that typesets taller than the page can never spill onto a second page. exactly
    one page per story, always, which is what makes the strict page-count check a real
    check instead of a coin flip -- and it is what lets a long story simply CLIP: content
    past the media box is dropped by pdftoppm and that is the render.

    THE COLUMN IS NOT A RECTANGLE ANY MORE. the minipage is the full page width and the
    per-line indents and lengths come from \\parshape, so the left AND right edges of the
    text are functions of the annealed voronoi region. x_offset and column_w survive
    unchanged -- page_layout intersects the region with them -- so the global margins are
    still the axes they were, with a shape inside them."""
    fam = FAMILIES[row["font_family"]]
    y0, shapes = shape
    lift = y0 + FAMILY_ASCENT_EM[fam] * row["font_size"]
    asp = max(1e-3, float(row["aspect_scale"]))
    font = "" if fam == "tall" else (
        "\\fontfamily{%s}\\fontseries{%s}\\fontshape{%s}\\selectfont" % (
            fam, SERIES_CODES[row["font_series"]], SHAPE_CODES[row["font_shape"]]))
    # the block is set into a NAMED BOX first and its natural height and depth are written
    # to the tex log (\typeout) before it is placed. that is the exact typeset extent of
    # the story, from TeX, and it is what "does the story fit on the page" is decided by --
    # ink in the last raster row is a proxy that misses the common case, a story whose last
    # baseline lands above the bottom edge with the rest of it below.
    #
    # IT IS ALSO THE MEASUREMENT THE SIZE FIT READS. see _fit_sizes(): this same \typeout is
    # what the first of the two passes collects.
    return (
        "\\sbox\\pgbox{%%\n"
        "\\scalebox{%.4f}[1.0]{%%\n"
        "\\begin{minipage}[t]{%.3fbp}%%\n"
        "%s\\fontsize{%.2f}{%.2f}\\selectfont\\raggedright\n"
        "%s\n"
        "%s%%\n\\end{minipage}}}%%\n"
        "\\typeout{TSHT \\the\\ht\\pgbox\\space\\the\\dp\\pgbox}%%\n"
        "\\noindent\\raisebox{-%.3fbp}[0pt][0pt]{\\usebox\\pgbox}"
    ) % (asp, pg.w / asp, font,
         row["font_size"], row["baselineskip"],
         PL.parshape_tex(shapes, asp),
         latex_escape(text) if text else "~",
         lift)


def coverage_of(path, pg):
    """a poppler grayscale page -> [pg.render_h, pg.render_w] float32 coverage in [0,1].

    the page is black text on white paper, so coverage = 1 - grey. this is the ONLY thing
    TeX contributes: colour, background and anti-aliasing style are all decided by the
    arm, not by the typesetter."""
    with open(path, "rb") as fh:
        g = A.parse_pnm(fh.read())
    if g.ndim != 2:
        raise ValueError(f"expected grayscale PGM, got shape {g.shape}")
    # poppler rasterises at SUBPX x SUBPX (isotropic, because -r is a scale). The horizontal
    # 3x IS the subpixel grid and stays; the vertical 3x is box-filtered back down, which is
    # supersampling the fixed-size path never did.
    k = A.SUBPX
    out = np.zeros((pg.render_h * k, pg.render_w), np.float32)
    h, w = min(g.shape[0], pg.render_h * k), min(g.shape[1], pg.render_w)
    out[:h, :w] = 1.0 - g[:h, :w].astype(np.float32) / 255.0
    return out.reshape(pg.render_h, k, pg.render_w).mean(axis=1)


def measure_block(extent, lifts, page_h):
    """TeX's (height, depth) per story + the baseline lift it was placed at -> the block's
    extent on the page, and whether it left it.

    A minipage[t]'s reference point is its FIRST BASELINE, so the block occupies
    [lift - height, lift + depth] and fits exactly when that interval is inside [0, page_h].
    This is TeX's own measurement of its own box; nothing here looks at the raster."""
    top = lifts - extent[:, 0]
    bot = lifts + extent[:, 1]
    return {"block_top": top.astype(np.float32),
            "block_bottom": bot.astype(np.float32),
            "clipped": ((bot > page_h).astype(np.int8)        # bit 0: off the bottom
                        + 2 * (top < 0.0).astype(np.int8))}   # bit 1: off the top


_TSHT_RE = re.compile(rb"TSHT ([-\d.]+)pt ([-\d.]+)pt")


# ---- fitting the block to the window -------------------------------------------------
# THE DEFECT THIS EXISTS FOR. nothing anywhere constrained the TEXT DIV to the page. the
# recorded `clipped` bit measures the block against the media box, and the report prints the
# fraction that clips -- but neither is a constraint, and with the shaped column the block
# ran away: MEASURED over 300 pages, the typeset block's p90 height was 4.66 PAGES and its
# maximum was 14.8, against 1.01 and 2.5 under the old rectangular column. A story whose
# galley is 7,470 pt behind a 960 pt window is not a page with a clipped tail. It is a
# fragment of an extremely tall narrow column, and every page being one is an aspect ratio
# nobody drew -- the corpus reads as far more vertical than its own 1:3 media box.
#
# WHY A MEASUREMENT AND NOT AN ESTIMATE. the deleted mechanism this repo is careful about
# was: estimate the block height from a character budget, then choose the point size so it
# fits. The estimate needed FAMILY_ADV_EM, it was wrong for hyphenation and \raggedright,
# and with \parshape it would be much worse still -- every line has a different width now,
# so "chars per line" is not a number. So the size is not estimated. It is MEASURED: pass 1
# typesets the story at the drawn size and reads TeX's own \ht+\dp out of the log, pass 2
# re-typesets at the size that measurement implies. Block height goes as roughly the SQUARE
# of the point size (lines get taller AND there are more of them), hence the sqrt.
#
# WHY THIS IS NOT "SIZE THE FONT TO THE STORY". the target is DRAWN, not satisfied:
# `blk_fill` is the block height the document wants as a fraction of its own available
# window, drawn log-uniform over a range that STRADDLES 1. Half the corpus asks to overflow.
# And the fitted size is clamped into the family's own range, so a 5,000-character story at
# the 8 pt floor still clips and a 200-character one at the 24 pt ceiling still cannot fill.
# The clipping regime is preserved by construction and is still measured and reported; what
# is removed is the 15x tail that no draw asked for.
BLK_FILL_LO, BLK_FILL_HI = 0.65, 1.90


def _fit_sizes(items, shapes, heights):
    """(rows, shapes, measured block heights) -> new rows at the fitted point size.

    returns (rows2, shapes2, fitstats) -- rows2 are COPIES; the drawn row is never mutated,
    because it is what the npz records as the draw."""
    rows2, fit = [], []
    for (_, row, _), (y0, _, st), (h, d) in zip(items, shapes, heights):
        pg = page.Page.from_row(row)
        fam = FAMILIES[row["font_family"]]
        sizes = FONT_SIZES[fam]
        s1 = float(row["font_size"])
        h1 = float(h) + float(d)
        # the window the block is aimed at: from its own first line down to whichever comes
        # first, the bottom of its text band or the bottom of the page. floored at 60 pt so
        # a band that starts near the bottom edge asks for a small size rather than a zero.
        room = max(60.0, min(float(pg.h), st["lay_band_top"] + st["lay_band_h"]) - y0)
        target = float(row["blk_fill"]) * room
        s2 = s1 * math.sqrt(target / max(h1, 1e-3)) if h1 > 1e-3 else s1
        s2 = float(min(max(s2, sizes[0]), sizes[-1]))
        r2 = dict(row)
        r2["font_size"] = s2
        r2["baselineskip"] = s2 * float(row["leading_ratio"]) * float(row["family_body_em"])
        rows2.append(r2)
        fit.append((s1, s2, h1, target))
    shapes2 = [PL.line_shapes(r, page.Page.from_row(r)) for r in rows2]
    return rows2, shapes2, fit


def _render_pages(items, td, tag, engine, font_dir):
    """items = [(text, layout_row, arm_row)], ALL of the same engine -> a list of
    ([pg.render_h, pg.render_w] float32 coverage map, typeset (h, d) in pt, layout stats
    dict). raises on any failure; callers set policy.

    THE SHAPE IS RECOMPUTED HERE, in the worker, rather than plumbed in with the row. it is
    a pure function of the row's recorded scalars, so recomputing it cannot disagree with
    what the npz says, and it costs ~17 ms against pdflatex's ~50-100 ms per page. the
    alternative -- carrying a few hundred float pairs per document through the job tuple and
    the checkpoint -- would put the layout in two places and make one of them authoritative
    for no gain.

    -scale-to-x/-scale-to-y rather than -r: `geometry` shaves the media box by a fraction
    of a point, so `-r 216` returns 766 px some of the time and 768 others, and a silent
    2 px crop would shift every glyph by a subpixel and corrupt arm 2's stripe phase."""
    head = latex_head(engine, font_dir)

    def typeset(rows, shapes, name, raster):
        """write one multipage document, run the engine, return TeX's per-story (ht, dp).
        rasterises only when asked -- pass 1 wants the log, not the pixels."""
        tex = os.path.join(td, name + ".tex")
        with open(tex, "w") as fh:
            fh.write(head)
            fh.write("\n\\newpage\n".join(
                page_size_directive(engine, page.Page.from_row(r))
                + page_body(t, r, (y0, sh), page.Page.from_row(r))
                for (t, _, _), r, (y0, sh, _) in zip(items, rows, shapes)))
            fh.write(LATEX_TAIL)
        r = subprocess.run([engine, "-interaction=batchmode", "-halt-on-error",
                            "-output-directory", td, tex],
                           capture_output=True, timeout=1800,
                           env={**os.environ,
                                "TEXMFVAR": os.path.join(font_dir, "texmfvar")})
        pdf = os.path.join(td, name + ".pdf")
        if r.returncode != 0 or not os.path.exists(pdf):
            raise RuntimeError(f"{engine} failed for {tag} ({name}): "
                               f"{r.stdout[-500:].decode(errors='replace')}")
        with open(os.path.join(td, name + ".log"), "rb") as fh:
            hts = _TSHT_RE.findall(fh.read())
        if len(hts) != len(items):
            raise RuntimeError(f"{tag} ({name}): {len(hts)} TSHT lines != {len(items)} "
                               f"stories; the typeset-extent measurement and the pages "
                               f"have desynchronised")
        if raster:
            # UNIFORM RESOLUTION, ONE CALL. -scale-to-x/-scale-to-y force one output size,
            # which cannot serve a run whose pages differ. -r is a SCALE, so it serves every
            # shape at once: at 3*72 dpi a w x h pt page rasterises to exactly 3w x 3h px,
            # and coverage_of box-filters the vertical 3x back down. That is 3x vertical
            # supersampling the old path did not have -- more work, better antialiasing, and
            # one subprocess instead of one per distinct shape.
            subprocess.run(["pdftoppm", "-gray", "-r", str(72 * page.SUBPX),
                            pdf, os.path.join(td, name + "p")],
                           check=True, timeout=1800)
        return [(float(h), float(d)) for h, d in hts]

    # PASS 1 -- measure. the engine runs, the rasteriser does not; this pass exists only to
    # read TeX's own \ht+\dp for each story at the DRAWN point size.
    rows1 = [r for _, r, _ in items]
    shapes1 = [PL.line_shapes(r, page.Page.from_row(r)) for r in rows1]
    h1 = typeset(rows1, shapes1, "m", raster=False)

    # PASS 2 -- render at the size that measurement implies.
    rows2, shapes2, fit = _fit_sizes(items, shapes1, h1)
    hts = typeset(rows2, shapes2, "b", raster=True)

    pages = sorted(f for f in os.listdir(td) if f.startswith("bp") and f.endswith(".pgm"))
    if len(pages) != len(items):
        # with the zero-height page body this should be unreachable; it is kept because it
        # is the only thing standing between a silent one-page slip and a dataset in which
        # every image after the slip is paired with the wrong text.
        raise RuntimeError(f"{tag}: {len(pages)} pages != {len(items)} stories "
                           f"(a story overflowed to a second page)")
    return [(coverage_of(os.path.join(td, p), page.Page.from_row(r)), hd,
             dict(st, lay_y0=y0, size_drawn=f[0], size_final=f[1],
                  blk_h_drawn=f[2], blk_h_target=f[3], blk_h_final=hd[0] + hd[1]))
            for p, hd, (y0, _, st), f, (_, r, _) in zip(pages, hts, shapes2, fit, items)]


def render_batch(job):
    """one worker: (text, layout, arm) items -> tex -> pdftoppm -> compose -> cjxl/djxl.

    the batch is PARTITIONED BY ENGINE first (CM families go through pdflatex, the tall
    family through lualatex+fontspec) and each partition is rendered as its own multipage
    document, then scattered back to the original row order. one lualatex run for a whole
    batch's tall pages instead of one per page is what keeps the tall family affordable.

    FAULT TOLERANCE: a single bad story anywhere in 400 batches used to raise out of
    imap_unordered and destroy hours of rendering with no checkpoint and no retry -- and
    the strict page-count assert made that a LIKELY path. now a failed group is bisected
    down to the offending rows: halves are retried independently, and only the individual
    stories that genuinely cannot render are dropped. the caller checkpoints, so a killed
    run resumes instead of restarting."""
    batch_idx, items, font_dir = job
    n = len(items)
    extent = np.zeros((n, 2), np.float32)      # TeX's (height, depth) of the story's box
    blobs = [b""] * n
    meas = {k: np.zeros(n, v) for k, v in A.ARM_MEASURED_DTYPES.items()}
    lay = {k: np.zeros(n, np.float32) for k in LAYOUT_MEASURED}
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
            for i, (cov, hd, st) in zip(idx, covs):
                arm_row = items[i][2]
                extent[i] = hd
                for k in lay:
                    lay[k][i] = st[k]
                dec, blob, m = A.render_page(cov, arm_row, st["size_final"],
                                             FAMILIES[items[i][1]["font_family"]])
                del dec                     # the decode is reproduced from the bitstream
                blobs[i] = blob
                for k, v in m.items():
                    meas[k][i] = v
                ok[i] = True
            return
        except Exception as exc:
            if len(idx) == 1:
                print(f"  [batch {batch_idx}] dropping story {idx[0]}: {exc}", flush=True)
                return
            mid = len(idx) // 2
            attempt(engine, idx[:mid])
            attempt(engine, idx[mid:])

    for engine, idx in groups.items():
        attempt(engine, idx)
    # the lift is measured from the shape's OWN y0 (band top + the y_offset jitter), not
    # from y_offset alone -- otherwise `block_top`/`block_bottom`/`clipped` would all be
    # computed against a placement the page was not typeset at.
    # the ascent term uses the FITTED size, because that is the size the page was set at.
    # using the drawn size here would put block_top/block_bottom/clipped in a different
    # coordinate system from the render, which is exactly the class of bug this batch of
    # work exists to remove.
    lifts = np.array([lay["lay_y0"][i]
                      + FAMILY_ASCENT_EM[FAMILIES[r["font_family"]]] * lay["size_final"][i]
                      for i, (_, r, _) in enumerate(items)], np.float32)
    md = measure_block(extent, lifts, np.array([r["page_h"] for _, r, _ in items], np.float32))
    md = {k: v.astype(MEASURED_DTYPES[k]) for k, v in md.items()}
    md.update({k: v.astype(MEASURED_DTYPES[k]) for k, v in lay.items()})
    return batch_idx, blobs, meas, md, ok


def _pack_enc(stories):
    """[str] -> (flat int16 ascii ids, int64 offsets).

    PACKED, not padded. stories run 100..5500 characters; a rectangular [N, max_len] array
    is 85% PAD_ID by volume, and at 200k documents that is 2 GB of padding held in memory
    to be written to disk. the rectangular view is a CONSUMER's choice, so it is built by
    enc_matrix() on demand -- and it is built from the whole story, because nothing here
    truncates one."""
    ids = np.concatenate([np.frombuffer(s.encode("ascii"), np.uint8).astype(np.int16)
                          for s in stories]) if stories else np.zeros(0, np.int16)
    off = np.zeros(len(stories) + 1, np.int64)
    off[1:] = np.cumsum([len(s) for s in stories])
    return ids, off


def enc_matrix(enc_data, enc_offsets, pad_id=PAD_ID, max_len=None):
    """(packed ascii) -> [N, L] int16 right-padded, L = the longest story unless capped.

    `max_len` exists for a consumer whose encoder has a fixed width; it is NOT used when
    the corpus is built, and a corpus is never written truncated. if you pass it, you are
    the one throwing text away and the returned matrix no longer shows what was drawn."""
    n = len(enc_offsets) - 1
    lens = np.diff(enc_offsets)
    L = int(lens.max()) if max_len is None else int(max_len)
    out = np.full((n, L), pad_id, np.int16)
    for i in range(n):
        row = enc_data[enc_offsets[i]:enc_offsets[i + 1]][:L]
        out[i, :len(row)] = row
    return out


# THE JXL CORPUS BUILDER USED TO CONTINUE HERE -- main(), the bitstream packing, the decode
# helpers and ~340 lines of reporting. It is gone, not disabled. data/build_fields.py is the
# builder now and the stored artifact is a coefficient support, so nothing downstream reads
# a jxl blob; keeping a second builder alive would mean two definitions of the corpus and
# one of them silently wrong. What remains in this file is the TYPESETTING: the layout draw,
# the tall face, the story reader, and _render_pages.

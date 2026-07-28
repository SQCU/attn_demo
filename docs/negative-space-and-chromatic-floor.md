# Shaped negative space, and a chromatic floor for arm 2 — 2026-07-26

This closes the two items in `docs/handoff-2026-07-25.md` §4, the pair that were visible
only by opening a page in `figures/pages_real/` and were invisible in every summary
statistic the pipeline computed. Where this document records a number, it says how the
number was obtained; the ones from the layout draw are from 400 drawn layouts, the ones
from a corpus are from a 300-page build (`--num_stories 300 --seed 99`).

---

## 1. The page is mostly empty — and the emptiness was always in the same place

**The diagnosis was one step short.** A ~700-char story at 13 pt filling the top fifth of a
320×960 page is not, on its own, the defect. The defect is that the other four fifths were
*the same axis-aligned rectangle on every page*, hanging below *the same axis-aligned
rectangle* of text. A region predictable from the page index alone dominates any distortion
measured over it, and an autoregressive image model gets most of its context for free.

So the fix is not "make the type bigger until the page is full". It is to make the
**location, shape and extent of the negative space a high-entropy per-document draw**.

### The mechanism — `page_layout.py`

1. **Sites.** *k* ∈ [3, 14] Voronoi sites from one orbit of the **integer Arnold cat map**
   `(x, y) → (2x + y, x + y) mod 2⁵³`, seeded by splitmix64 of a per-document key. Exact
   integer arithmetic, so it is identical on every platform — the float form doubles its
   relative error per iteration and an orbit decorrelates from itself after ~50 steps.
   Consecutive iterates are strongly decorrelated, so *k* successive ones **clump on some
   pages and spread on others**: one dominant cell with a fan of slivers, or a dozen
   comparable cells, with neither a special case in the code. That is the "high variance from
   a deterministic process" the randomised template needs if the templates are not to be a
   catalogue of hand-drawn ones.

2. **Labels + annealing.** Each cell is text or void. Site positions and labels are annealed
   by Metropolis (480 iterations, geometric cooling) against a **per-document objective**,
   never a fixed one — a fixed objective produces one template shape with noise on it, which
   is the original defect wearing a Voronoi diagram:

   | term | target | drawn from |
   |---|---|---|
   | text-region area (**inside the margin band**) | `lay_fill` | U(0.34, 0.97) |
   | text-region centroid | `lay_cx`, `lay_cy` | U(0.12, 0.88)² |
   | rms radius about that centroid | `lay_spread` | U(0.11, 0.40) |
   | (var_x − var_y)/(var_x + var_y) | `lay_aniso` | U(−0.85, 0.85) |

   The **centroid** term is the one that kills the defect: drawn uniformly over the page, it
   puts ink low as often as high, and the void — the complement — goes wherever the ink is
   not. The energy is evaluated on a 256-point jittered stratified sample (the objective is a
   set of low-order moments, and moments converge fast); the 153,600-cell raster is built
   once, after annealing.

3. **`\parshape`.** The region is rasterised, reduced to the widest run per raster row, and
   emitted as a per-line indent/length pair. TeX sets the story **into the shape** — ragged
   on both edges, with waists, wedges, notches and off-axis boundaries. `x_offset` and
   `column_w` survive unchanged as the global margin band the region is intersected with, so
   no existing axis had to be deleted to add this one.

Two things fell out of building it that are worth keeping written down:

- **The area target must be measured inside the margin band.** Evaluated over the whole page,
  the objective is perfectly satisfiable by a configuration whose text cells all sit in the
  margins — which renders blank. Measured at ~0.5% of documents before the fix. A blank page
  is exactly the "silently switched an arm off for a page" failure this repo keeps catching.
- **Only one connected component can be used.** A `\parshape`d story is a single
  top-to-bottom flow, so it can occupy exactly one connected region — but the others still
  contribute *live rows*, and a live row above the region is what decides where the text band
  starts. Leaving them in pinned the band top at row 0 for **56%** of the corpus. Components
  are found on the cell graph (≤14 nodes, union-find), not on the raster.

### Two knobs that trade against each other, and the measurement behind the choice

`lay_yfrac` (how far down its own band the flow starts) buys placement spread and costs
capacity. Capacity is estimated as Σ(parshape lengths)/(0.5 em) over 400 drawn layouts;
placement spread is the sd of the first baseline in page fractions.

| `lay_yfrac ≤` | `lay_fill ≥` | capacity (chars) | placement sd |
|---|---|---|---|
| 0.00 | 0.26 | 689 | 0.163 |
| 0.20 | 0.26 | 634 | 0.159 |
| 0.45 | 0.26 | 562 | 0.177 |
| **0.30** | **0.35** | **619** | **0.162** | ← chosen

The top of the yfrac range buys very little aggregate spread, because `lay_band_top` already
moves the flow. What it buys that `band_top` does not is moving a **short** story off the top
of a tall band, which no aggregate over all story lengths shows well.

### Result

New instrumentation, because none of this was measurable before: `ink_cy`, `ink_cx`,
`ink_spread_y` (coverage-weighted first moments of the glyph map) and `lay_*` (the region's
own area, band, energy and line count). All reported per run.

| | old shard400 | after |
|---|---|---|
| `ink_cy` p05 / p50 / p95 | a spike near the top | **0.17 / 0.45 / 0.81** |
| `ink_cy` sd | ~0 | **0.204** |
| text-region area, median | ~1 (the whole column) | 0.40 of the page |
| stories that fit whole | 67.8% | **70.2%** |

An intermediate cut also raised the point-size range to 32 pt on the theory that bigger type
fills more page; the two together took fit-whole to **26.5%**, with the typeset block running
a median 2772 pt against a 960 pt page and only 43% of it visible. A corpus in which three
quarters of every encoder row describes ink that is not on the page has had its **pairing**
degraded to buy density, which is the same trade as the greyscale one. **The size range was
reverted.** What survives from that attempt is `size_gamma`: the size is drawn at `u**gamma`
through the family's list with `gamma ~ logU(0.45, 2.2)` per document, so the corpus holds a
mostly-small population and a mostly-large one instead of one uniform smear whose mean lands
in the sparse middle. Point size remains **independent of the text**.

Sample pages: `figures/pages_shaped/` (20 pages, 4 per arm + 2 per typeface, decoded from
the stored JXL bitstream).

---

## 1b. The text div was never constrained to the window — 2026-07-26, second pass

**Found by looking at renders, not at statistics.** The pages read as far more vertical than
the media box's own 1:3, on every page rather than on a rare one. The page canvas was fine
(320×960 exactly, verified); what was extreme was the **typeset block** — the text div —
which nothing anywhere constrained to the page. `clipped` measures the block against the
media box and the report prints how often it overflows, but neither is a *constraint*.

`tools/diag_block_geometry.py` renders real pages and compares, per document, the declared
box against the ink that landed. First run:

| | old shard400 | shaped, before this fix |
|---|---|---|
| typeset block height, p90 | 1.01 pages | **4.66 pages** |
| max | 2.47 pages | **14.8 pages** |
| blocks off the bottom | — | 43.3% (max 7470 pt of galley) |
| blocks off the top | — | 11.7% |
| blank pages (no ink) | — | 3.3% |

A story whose galley is 7470 pt behind a 960 pt window is not a page with a clipped tail; it
is a fragment of a 1:37 column. **Every page being one is an aspect ratio nobody drew** — it
was line-count blowup from the shaped column, which is narrower than the rectangle it
replaced. Horizontal containment was never the problem: ink escaped the `\parshape` box by at
most 3–4 pt anywhere, which is antialiasing and italic overhang.

Three fixes, in the order they were found:

1. **`lay_minw`** — the region was handing the flow an 80 pt column inside a declared 272 pt
   one. The minimum line width is now a drawn *fraction* of the document's own `column_w`,
   with the 28 pt absolute value as a backstop. Narrow columns become a draw with a known
   frequency instead of the default outcome. (Range later relaxed to 0.24–0.62 — see 3.)
2. **The band relaxes rather than the page going blank.** A drawn minimum can ask for more
   than the region has; when it does, every row is dead and the page renders blank — 3.3% of
   documents. The floor now halves until a band exists, and `lay_minw_used` records the page
   that had to relax. A blank page is the "silently switched an arm off" failure.
3. **A two-pass measured size fit.** The size is **not estimated** — the deleted mechanism
   this repo is careful about estimated block height from a character budget, and with
   `\parshape` that would be much worse still, because every line now has a different width
   and "chars per line" is not a number. Instead: **pass 1 typesets the story at the drawn
   size and reads TeX's own `\ht`+`\dp` out of the log** (the `\typeout` that was already
   there for `block_top`/`block_bottom`); **pass 2 re-typesets at the size that measurement
   implies.** Block height goes as roughly the *square* of the point size — taller lines and
   more of them — hence a `sqrt`. The rasteriser does not run in pass 1, so the cost is one
   extra engine run, not a doubling.

**This is not "size the font to the story".** The target is *drawn*, not satisfied:
`blk_fill ~ logU(0.65, 1.90)` is the block height the document wants as a fraction of its own
window, and it **straddles 1** — a third of the corpus asks to overflow. The fitted size is
then clamped into the family's own range, so a 5000-character story at the 8 pt floor still
clips and a short one at the 24 pt ceiling still cannot fill. `font_size` in the npz remains
the **drawn** size; `size_final` is what was set, and `blk_h_drawn` / `blk_h_target` /
`blk_h_final` make the fit auditable rather than a silent rewrite of a recorded draw.

### After

| | old shard400 | now |
|---|---|---|
| **visible ink aspect** p50 / p95 / max | — | **2.10 / 4.41 / 5.84** (page is 3.00) |
| more extreme than 5:1 | — | 5.0% |
| more extreme than 7:1 | — | **0.0%** |
| block height p50 / p90 | 0.42 / 1.01 pages | 0.43 / 1.87 pages |
| block > 2 / > 4 pages | — | 8.7% / 1.3% |
| blocks off the bottom | 32.2% | 30.0% |
| blocks off the top | — | 5.0%, max 6 pt (sub-line) |
| blank pages | — | **0.0%** |
| stories that fit whole | 67.8% | **70.2%** |

Which is the shape asked for: centred near the page's own aspect, with extremes rare rather
than universal.

**One honest residual.** 22% of documents have `size_final` pinned at their family's floor —
the fit wanted smaller type than "a glyph is still a glyph" allows, so those pages overflow
more than their `blk_fill` asked for. It is worst on the `tall` family (35%), whose 3.9 em
line box hits the 5 pt floor first. This is a *clamp*, recorded per document in
`size_final`; it is not a silent truncation, and it is the reason `block > 4 pages` is 1.3%
rather than zero. Two intermediate settings that made it worse are recorded in the constants:
`lay_minw` at 0.38–0.85 drove the floor pile-up to 64% and made the corpus **sparser** than
the one it replaced (`ink_fraction` 0.024 against 0.042), and `blk_fill` at 0.42–1.55 left it
at 34.8%.

---

## 2. Arm 2's ink — legible in colour, absent in luminance

Arm 1 carries WCAG ≥ 4.5 against the text; arm 0 has its 15% relative-luminance floor; **arm
2 had nothing.** Its ink came from the same dark-text pool as everything else and was then
washed, and the result was faint ink on a near-identical ground. The chromatic wash was
working correctly. It was washing over text that was barely there.

**Copying arm 1's WCAG floor over would have been the wrong fix.** A luminance-contrast floor
makes the text survive a luma projection, and the entire claim of this arm is that it is a
*chromatic* effect — subpixel stripes, per-channel displacement, per-channel echo. So arm 2
gets the opposite contract, two constraints on the same pair of colours:

```
dE00(ink, ground) >= 20.0     the ink is unmistakably a different colour
WCAG(ink, ground) <=  1.60    ...at essentially the same lightness
```

**Isoluminant and far apart.** Drawn in CIELAB at a common L\* with opposed hue, gamut-mapped
with chroma giving way (L\* held exactly), then measured *after* the mapping and resampled on
failure — because the gamut map is what decides whether a hue can hold the chroma the draw
asked for, and hue is drawn uniformly. Realised over 1283 arm-2 draws: dE00 **21.4** min /
38.9 median, WCAG max **1.16**.

CIEDE2000 rather than Euclidean ΔE\*ab because the floor has to mean the same thing at every
hue and the hue is uniform; ΔE\*ab's blue-yellow and red-green steps are not equally visible
at equal length, so a floor stated in it is a different floor at different hues. The
transcription is checked against the **34 Sharma–Wu–Dalal (2005) reference pairs** in
`lint_chromatic_floor.py` — max |err| **4.95e-5**, i.e. exact to their published precision. A
hand-typed ΔE00 missing the RT rotation term is wrong by about a unit and nothing else in the
file would notice.

### The nonzero loss term, priced per document

Two numbers recorded on the **decoded q90 page** (not the float buffer — a bound computed on
a buffer nobody stores is a bound on nothing):

- **`gloss_grey`** — mean squared residual of `v → v − (LUMA·v)(1,1,1)` over the page's total
  variance. The fraction of the stored page that **no greyscale reconstruction can represent
  at all**, whatever else it gets right.
- **`gloss_patch`** — the same projection after the per-16×16-patch mean is removed: the
  chroma detail no model whose token is one colour per patch can carry, on the exact grid this
  repo tokenises on (`PATCH = 16`, 1200 tokens/image).

These are lower bounds on the relative squared error of two specific wrong implementations.
Measured over 300 pages:

| arm | dE00 (med) | WCAG (med) | `gloss_grey` | `gloss_patch` |
|---|---|---|---|---|
| dragon | 63.9 | 9.59 | 0.152 | 0.027 |
| checker | 60.9 | 9.14 | 0.467 | 0.436 |
| **subpixel** | 36.3 | **1.06** | **0.973** | 0.485 |

A greyscale consumer of an arm-2 page is modelling a blank page with some noise on it. That
is the guarantee, and it is now a per-document number rather than a claim in a comment.

`gloss_grey` is **not bounded by 1** (observed up to 1.37) and that is deliberate: `P` is the
*oblique* projection, because taking luma and replicating it into three channels is literally
what a greyscale pipeline computes. An oblique projection can lengthen a vector, so a
saturated page's luma-replicated reconstruction can be further from the page than the page's
own mean is. An orthogonal projection would be bounded and would be the residual of a
reconstruction nobody writes.

### `lint_chromatic_floor.py`

Checks the ΔE00 transcription against Sharma, the draw against its own contract, and — given
`--npz` — a built corpus against floors that are **stated in the lint as well as in the code**,
because a floor asserted only inside the code that produces it cannot catch a corpus built
before the floor existed, and there are npz files on disk that predate all of them.

**Its first run against a real corpus found two of its own constants wrong**, which is the
useful thing to record here:

- `MIN_GLOSS_PATCH_ARM2` was 0.40, taken from the compositor's stand-in coverage map. Real
  pages measure 0.187 min / 0.455 median, because real pages are mostly empty of ink at 16 px
  scale and empty is where a patch mean is exact. Floor moved to 0.12 — clear of the observed
  minimum, because a floor's job is to catch a regression, not to sit on the current value and
  fire on noise.
- A `gloss_grey ≤ 0.60` **ceiling** on arms 0 and 1, on the theory that a non-isoluminant arm
  should survive a luma projection. It fired on 31 of 199 documents and **the lint was the
  thing that was wrong**: arms 0 and 1 have chromatic *backgrounds* — a trichromatic CIELAB
  ramp, a pair of bright colours — so a greyscale consumer loses a great deal of those pages
  too, while their *text* survives fine. Replaced with the property that actually
  distinguishes them: their ink clears WCAG AA against its ground.

---

## What this does not do

- It does not touch the codec, the token budget, or `docs/handoff-2026-07-25.md` §5. The
  budget ladder still wants re-deriving against real rendered pages — that was gated on §4
  and §4 is now settled, so it is unblocked, not done.
- It does not fix `tools/describe_study.py:238`, the stale `log2(C(n,k))` argument, or
  `SELECTION_KINDS`. Those are §3 and still open.
- **There is still no test suite and none was added.** The two new checks are lints:
  a static pass and a pass over a built corpus, in the same family as
  `lint_attention_dtypes.py` and `lint_mask_traffic.py`.

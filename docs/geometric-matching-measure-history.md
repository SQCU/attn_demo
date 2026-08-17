# Geometric matching measure history

## Finding

The codec evaluator has never computed a convex hull of a decoded image or of
coefficient support. No committed evaluation revision imports or calls
Qhull/`scipy.spatial.ConvexHull`, Shapely, OpenCV, scikit-image contours,
alpha-shape code, or a polygon hull implementation.

The only literal convex-hull language in the repository belongs to unrelated
3-D renderer culling and attention-bound supersets. The reconstruction metric
called “SDF/SVG” instead developed the following terminal data flow:

```text
decoded coefficient document
  -> terminal raster export
  -> optional metric-only box downsample
  -> selected scalar image fields
  -> target-derived scalar thresholds
  -> target/reconstruction binary support masks
  -> signed distance fields
  -> axis-aligned raster-boundary segments
  -> contour, filled-volume, perimeter, area, and SDF distances
```

The later “texture envelope,” “texture region,” and “texture partition” names
are hull-like only in an informal sense. They are pointwise scale-space unions
and morphological closings of local-variance fields. They are neither convex
hulls nor fitted polygons.

This is not an argument against using an accurately fitted SDF as an estimator
of rendered geometry. That is a sound strategy for written characters over
noise, a spiral curve over a gradient, and arbitrary unseen geometry when one
source-agnostic fitter, selection rule, and calibration procedure are correct.
The current code does not perform that fit. It computes an SDF exactly or
approximately *after* a hand-selected scalar threshold has already decided the
mask. A geometrically accurate distance transform of a background gradient
band or checkerboard cell is still the wrong hull.

A strict Euclidean convex hull alone would erase glyph holes and spiral
concavities, but an SDF-derived component or level-set hull need not. The
useful target is a fitted SDF/level-set object whose connected support can also
be summarized by convex hull, component envelope, holes, or rings as the
comparison requires. The present contour statistic retains none of those
objects explicitly because it compares unordered boundary-segment measures.

## Committed lineage

### Before and alongside SDF geometry: raster and edge measures

The first strict suite, committed in parallel as `343f4b2df` and `0330cbb37`
on 2026-07-28, already included pointwise MSE/SSIM, centered correlation,
coarse pooled agreement, gradient direction and energy, spectral coherence,
color transport, spatial-`xyRGB` sliced transport, and an edge-mass transport
measure.

The edge measure converted the RGB raster into gradient magnitude at each
pixel and compared the resulting spatial mass by sliced W1. This was the first
contour-like approximation, but it represented a textured area as an
unordered cloud of internal edge mass. It had no region closure, component
identity, or filled support. A flat image received an infinitesimal uniform
mass merely to make the balanced transport defined. It remains a useful local
edge diagnostic, but it was explicitly not named an SDF or SVG measure.

### Metric version 1: target-defined level-set geometry

The same 2026-07-28 commits added `codec/sdf_svg_metrics.py`. For each target
image it constructed four scalar fields:

- Euclidean RGB distance from the median target border color;
- luminance;
- red-green opponency; and
- blue-yellow opponency.

The 2nd and 98th percentiles of each target field defined a range. Fractions
`0.25`, `0.5`, and `0.75` of that range supplied absolute thresholds which
were then applied unchanged to the reconstruction. Each threshold produced a
binary filled region and a signed distance field.

The numeric comparison for each region was:

- sliced W1 over boundary-segment midpoints, weighted by segment length;
- normalized perimeter mismatch;
- sliced W1 over all occupied raster-cell centers;
- occupied-area mismatch; and
- mean absolute signed-distance error.

The headline transport averaged contour transport, volume transport, and SDF
error. Coordinates were divided by the longest raster side. Empty support and
empty contours received explicit penalties. A wrong-image reconstruction,
channel mean, black image, and 8x8 oracle thumbnail supplied reference nulls.

The initial evaluator first downsampled a rectangular stacked tensor on the
accelerator using Torch `interpolate(mode="area")`, transferred it once, then
used CPU workers for the geometry. The default longest side was only 64
pixels. That made the evaluator cheap, but thin glyph strokes, small holes,
and narrow concavities could disappear before geometry was measured.

### Metric version 2: terminal coefficient export

Commit `b2ce81962` on 2026-07-29 made coefficient documents the codec data
boundary and moved geometry after terminal CPU NumPy export. It replaced the
accelerator resize with Pillow float-image `BOX` resampling and used Pillow
`BILINEAR` for the 8x8 thumbnail null.

This was an important boundary correction: raster geometry could no longer
feed back into the codec. It was not yet a fully ragged evaluator, however;
the retained dense entry point still expected rectangular arrays and explicit
rate/image axes.

### Metric version 3: native-shape ragged terminal images

Parallel commits `a21e29299` and `3fab847ce` on 2026-07-29 added the
coefficient-native checkpoint evaluator and `evaluate_geometry_ragged`.
Documents retained native aspect ratios through decoding and were resized
individually only at the terminal metric boundary. Wrong-image controls were
resized to the paired target shape.

This removed the fixed-shape batching bias from the codec path. It did not
remove rasterization or metric downsampling, and it still immediately averaged
the per-image geometry rows into rate-level report rows.

### Evidence compaction and target reuse

Commit `7148ceb8b` on 2026-07-31 reduced SVG evidence from every scalar slice
to one target-selected “representative” slice and rounded its already-grid
aligned segment coordinates to integers. This bounded artifact size, but it
made the SVG evidence less complete: numeric scores still averaged all
configured fields and thresholds while the adjacent vector file displayed
only one comparatively non-degenerate target slice.

Commit `dd92824f4` cached target fields, masks, SDFs, and segments and reused
them across reconstruction rates. That was a sound execution optimization and
did not intentionally change the measure.

### Metric version 4: independently normalized local boundaries

Commit `a719e2db4` on 2026-08-01 added `boundary_*` geometry. It took local RGB
differences, assigned every edge to both adjacent cells, divided each image's
field by its own 98th-percentile edge strength, then sent that scalar field
through the same target-threshold/SDF/segment pipeline.

This corrected a real blind spot: a visibly aligned but low-contrast boundary
could fail to cross an absolute target color threshold. Its deliberate cost is
that amplitude is discarded. A barely visible reconstruction can therefore
look geometrically good to this family if its normalized edges occupy the
right places. The color and support metrics must remain coequal for the score
to be meaningful.

### Metric version 5: multiscale texture support

Commit `cc836bda1` on 2026-08-01 added local RGB second-central-moment fields
at radii `[1, 2, 4, 8]`. Each field was independently normalized before
thresholding. This converted a textured patch from a cloud of internal edges
into a filled local-variance support region.

It solved region closure only at each chosen carrier scale. A fine target
texture and a coarse block lattice legitimately occupied different
per-radius fields, so the averaged score convolved two questions: where is
texture present, and at what spatial frequency is it rendered?

### Metric version 6: texture envelope

Commit `324403f18` on 2026-08-02 retained the carrier-sensitive fields and
added their pointwise maximum as `texture_envelope_*`. This scale-space union
asked whether any configured scale had texture at a location.

The envelope was a useful first approximation to a support wrapper, but it
was phase-sensitive. Large constant interiors of blocky reconstructed cells
created periodic holes because no local-variance field marked them. Calling
this an envelope must not be mistaken for polygon closure or convexification.

### Metric version 7: morphologically closed texture region

Commit `19da75186` on 2026-08-02 grey-closed every per-radius texture field by
its own analysis-window size before taking their union. This filled carrier
phase holes within the represented range.

Grey closing is a deliberately tolerant heuristic, not a neutral geometry
recovery. On arbitrary shapes it can fill genuine holes, connect nearby
components, move curved boundaries, and erase negative space whose width is
below the structuring element. The original claim that it preserves a
straight smooth/textured boundary does not generalize to text or multiply
connected shapes.

### Metric version 8: image-relative texture partition

Commit `ca57c5c11` on 2026-08-02 extended the closing radii dyadically through
one quarter of the shorter metric-image side. This fixed a known failure when
the block carrier was wider than every configured `[1,2,4,8]` window.

The resulting score is explicitly image-scale and resampling dependent. Very
large windows can merge distinct regions and destroy small holes. It is a
coarse texture-versus-smooth partition measure, not a general object parser.

### Metric version 9: coarse texture orientation fields

Commit `6307518b7` on 2026-08-02 added two signed fields from a large-window
RGB gradient structure tensor:

```text
axis     = (E[dx^2] - E[dy^2]) / E[dx^2 + dy^2]
diagonal = 2 E[dx dy] / E[dx^2 + dy^2]
```

Energy gating mapped smooth regions to zero. These fields distinguished, for
example, vertical from horizontal texture regions that had equal local
variance and therefore identical occupancy masks.

They still discard phase, carrier identity, many isotropic texture
differences, component identity, and orientation modulo 180 degrees. A
thresholded scalar coordinate is again only one projection of image geometry.

### Unversioned SciPy-to-Torch semantic replacement

Commit `2b97f7de2` on 2026-08-05 removed SciPy while retaining metric version
9. The replacements were:

| SciPy operation | replacement |
|---|---|
| `scipy.ndimage.distance_transform_edt` | custom Torch jump-flood estimate |
| `scipy.ndimage.uniform_filter` | reflected padding plus `avg_pool2d` |
| `scipy.ndimage.grey_closing` | reflected `max_pool2d` dilation/erosion |
| `scipy.stats.wasserstein_distance` | Torch sort/cumulative-mass exact 1-D W1 |

The W1 replacement is an exact empirical one-dimensional computation. The
distance-transform replacement is not exact: its own documentation calls it
an estimate, runs a logarithmic jump-flood schedule, and adds two unit-stride
refinements to reduce survivor error. This changed SDF values and therefore
SDF L1 without incrementing the metric version. Historical version-9 numbers
on opposite sides of `2b97f7de2` are not strictly the same ruler.

The replacement also introduced an inefficient CPU execution shape. NumPy
arrays are repeatedly wrapped as Torch CPU tensors and converted back; the
jump flood constructs nine shifted full-image coordinate candidates per
stride. It removed a dependency, but it was not a superior exact geometric
kernel.

### Current statistical relation

Commits `bf5655cf8` and `34c6b92a4` on 2026-08-17 moved terminal evaluation to
a shared columnar `[rate, document]` relation and stopped the outer evaluator
from immediately reducing document distributions to one scalar.

One important pre-reduction remains inside the geometry leaf. For each image,
`analyze_prepared_image_geometry` averages all fields and thresholds belonging
to a family before returning the document row. The current report can retain
the distribution over images, but not the distribution over foreground,
luma, opponent-color, threshold, texture radius, or structure-coordinate
slices. The representative SVG is still only one selected slice.

## Libraries and what they actually supplied

| library or mechanism | historical role | limitation |
|---|---|---|
| NumPy | scalar fields, quantiles, binary masks, grid coordinates, segment extraction, reductions | eager dense terminal rasters and masks; no sparse coefficient geometry |
| SciPy `ndimage` | exact EDT, box filtering, grey closing through 2026-08-05 | CPU dependency and dense raster work, but its EDT was more exact than its replacement |
| SciPy `stats` | weighted one-dimensional Wasserstein distance through 2026-08-05 | invoked once per sliced direction; balanced transport discards total mass |
| Torch | initial area downsample and raster statistics; later pooling, sort/W1, and jump flooding | current geometry path mainly uses Torch as CPU array middleware and returns to NumPy |
| Pillow | terminal float-image BOX resize, thumbnail resize, and evidence panels | resampling can erase or create thin level-set topology before measurement |
| `ThreadPoolExecutor` | parallel CPU work over rate/image pairs | Python scheduling around dense per-image work; no batched geometry kernel |
| handwritten SVG XML | line-path evidence export | no SVG fitting, topology library, path joining, winding, holes, or polygon semantics |

No geometry package ever supplied hulls or contours. In particular, the code
did not use Qhull, Shapely/GEOS, OpenCV, `skimage.measure.find_contours`,
CairoSVG, or `svgwrite`.

## Persistent mathematical limitations

### “Marching squares” is a misleading name

The committed `marching_squares_segments` implementation thresholds the SDF
back to a Boolean mask and emits every horizontal and vertical sign-change
edge. It performs no bilinear interpolation, resolves no ambiguous marching
squares cases, and never joins edges into rings. Its source comment refers to
an earlier interpolating implementation, but no such implementation appears
in committed history.

The result is a segment soup. Contour W1 compares segment midpoints with
length weights. It does not know which segments form one component, which
ring is a hole, the winding order, curvature, or whether two loops were
spliced into one. Filled-mask volume and SDF terms recover some information,
but describing the contour statistic as strictly topological overstates it.

### Scalar projections decide which geometry exists

Every region is induced by a hand-selected scalar field. Geometry absent from
foreground distance, luma, two opponent coordinates, normalized edge energy,
local variance, or two structure-tensor coordinates is invisible. The robust
border-color assumption is especially brittle when foreground reaches the
border or the background itself has spatially varying color.

Target thresholds are a sound way to keep target and reconstruction in one
coordinate system, but three interior quantiles are a coarse sampling of a
continuous level-set filtration. Small threshold changes can create or delete
components and holes. Averaging thresholds hides which topological event
caused an error.

More importantly, thresholding is currently being mistaken for fitting. The
evaluator contains no general fit objective, no source-agnostic model
selection criterion, no arbitrary-cardinality geometric output, and no
calibration residual. `representative_slice` selects a target mask by
occupancy, not by explanatory fit quality.

The failures are visible even in the project's intentionally simple source
families:

- On a spiral over a gradient, distance from one median border color can turn
  the gradient itself into nested foreground bands.
- On text over a gradient, the same border-color heuristic can join glyphs to
  background iso-bands or delete low-contrast strokes.
- On text over a checkerboard, local variance and raw edge fields primarily
  describe the checker carrier rather than the character geometry.

The data sources make this calibration unusually tractable. The analytic
dragon renderer owns the pre-compositing field/alpha geometry, and the text
renderer owns positioned glyph coverage and its scene BVH. Those values can
serve as external calibration truth while the fitter still consumes only the
rendered coefficient or raster observation. They may never be operands,
configuration selectors, object-count hints, named candidate models, or
control-flow branches inside the fitter. Identity and independently generated
geometry controls can then separate fitter error from autoencoder error
without teaching the fitter what a dragon, glyph, gradient, or checkerboard
is.

### The fitter must be universal with respect to scene content

The admissible interface is conceptually:

```text
fit_geometry(observed_field)
  -> ragged fitted field / level-set relation
```

It is not:

```text
fit_text(...), fit_dragon(...), fit_gradient_background(...),
fit_checkerboard_background(...)
```

The result must support an arbitrary data-dependent number of connected
components, nested regions, holes, textures, and level sets without a fixed
object-slot count. The same operation must consume every source arm and
holdout image. No source identity, renderer provenance, semantic class,
background type, or expected geometry may change the operation. There is no
finite candidate family whose names encode scene content and no preferred
number, topology, or kind of fitted region.

Calibration is downstream comparison, not upstream induction: procedural
sources may tell the evaluator whether the generic fit recovered their known
geometry, but they cannot tell the fitter which geometry to recover. A useful
result is therefore a ragged relation over fitted fields and components, not a
closed vocabulary of object hypotheses.

### Source distributions are counterexample generators, not fitter classes

The procedural source arms deliberately make architectural shortcuts fail.
They do not license matching source-specific branches in the evaluator.

The dragon family is not merely a convenient planar spiral. It begins with
three-dimensional geometry that may be rotated or revolved and intersected
with two-dimensional geometry deformed into three-dimensional space-filling
arrangements. Consequently, an estimator which assumes a planar curve, one
view, one component grammar, fixed orientation, simple foreground/background
separation, or one preferred topology can be defeated without changing the
evaluation interface.

Rendered text supplies counterexamples to other shortcuts: fixed connected
component counts, simple negative space, one carrier texture, one spatial
frequency, one foreground scale, or a shape prior learned from the dragon
arm. Text is likewise not a semantic hint to the fitter. It is evidence that
the same general operation survives a qualitatively different distribution.

This establishes an admission rule for geometric evaluation code:

1. A source-conditioned or topology-conditioned shortcut is an invalid
   implementation even when it improves the current aggregate score.
2. The appropriate review response is to extend the procedural distribution
   with cases that collapse the shortcut and compare it against the unchanged
   general-purpose functional.
3. A biased implementation which then scores below the general operation has
   exposed its own inadmissibility; the distribution has not become an
   exceptional case requiring another branch.
4. New source arms may add calibration evidence but may not add fitter
   operands, dispatch keys, preferred geometries, object slots, or loss terms.

The data distribution therefore functions as an expanding constructive proof
against hidden inductive bias. Generality is demonstrated by leaving the
fitter unchanged while the counterexample family grows.

### Sliced W1 is not correspondence or topology

Sixteen fixed one-dimensional projections approximate transport in the image
plane. Different two-dimensional measures can share very similar projected
distributions, and balanced W1 normalizes away total contour/volume mass.
Separate perimeter and area penalties were correctly added for that reason,
but neither restores component correspondence or nesting.

### The terminal raster is a lossy view of coefficient geometry

No revision maps sampled Morton coefficient support directly into a hull or
level-set complex. Coefficients are decoded and exported as a raster first.
Metric-only BOX downsampling then changes the field again. The statistic
therefore measures the rendered, optionally resampled image—not coefficient
support topology, route-tree geometry, or sparse publication fidelity.

This separation is correct for image reconstruction evaluation, but route
tree and coefficient-support geometry require their own measures and must not
be inferred from SDF/SVG scores.

### Evidence and aggregation can conceal the hard cases

Since `7148ceb8b`, one representative slice is chosen from target occupancy
for SVG output. Since version 4, nearly identical selector methods were copied
for every geometry family. The current source-shape scan identifies these as
`BEHAVIOR_COSPLAY` and a `NOUN_VERB_SPREADSHEET`; the 1,094-line metric module
also triggers `MEGAFILE_GRAVITY`.

Those structural findings correspond to a statistical defect, not merely
style: adding a family duplicates selection and aggregation control, while
the public document row discards the underlying slice relation. The required
quotient is one scalar-field program applied to named field operands, with
the full `[rate, document, field, threshold]` relation retained until a
terminal summary or evidence selector consumes it.

## Interpretation

The useful core should be retained: target-defined common coordinates,
explicit filled masks, contour/volume/SDF components, wrong-image and collapse
nulls, per-document distributions, and literal evidence renders. These
instruments do detect geometric failures that histogram or MSE cannot. One
source-agnostic, arbitrary-cardinality, calibrated SDF fitter should supersede
the current threshold-only mask constructor while exposing the same downstream
comparison relation.

The obsolete claims and practices are:

- calling the current threshold-plus-distance-transform operation a fitted SDF
  or calibrated hull estimator;
- treating raster edge segments as polygon topology;
- comparing pre- and post-`2b97f7de2` version-9 SDF values as identical;
- treating one representative contour as evidence for every field and level;
- using independently normalized boundary/texture scores without coequal
  color-amplitude measures;
- interpreting grey-closed support as literal object geometry; and
- reducing the field/threshold relation inside the leaf evaluator.

The missing fix is an actual fitted SDF relation, not another name for the
existing threshold masks. It must retain fit family and calibration
provenance, connected components, rings, holes, and level-set coordinates;
convex-hull or envelope summaries can then be derived from those objects where
they answer the desired comparison. For sparse coefficient questions, a
second and distinct object is needed: the spatial measure induced by the
explicitly named retained coefficient or route support. Neither should be
collapsed into the other.

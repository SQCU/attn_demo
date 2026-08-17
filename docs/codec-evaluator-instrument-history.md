# Codec evaluator instrument history and distribution contract

Review date: 2026-08-17. This note records what each evaluator in this
repository was built to observe, which instruments survived later rewrites,
and how their measurements must be reported. It does not define a new scalar
quality score.

## Rate has several exact units

The raw storage arithmetic is not ambiguous:

- `64 * 512 bytes = 32,768 bytes = 32 KiB`;
- `128 * 512 bytes = 65,536 bytes = 64 KiB`.

If `512` denotes coordinates rather than bytes, the element format supplies
the remaining factor. For example, 64 and 128 width-512 BF16 embeddings are
respectively 64 KiB and 128 KiB. Width-512 packed FP4 values are respectively
16 KiB and 32 KiB before scales and framing.

The repository uses several related rate axes, and each report must name the
one it measures:

1. coefficient rate: retained coefficient blocks or scalar coefficients;
2. context rate: embeddings supplied to the transformer;
3. raw latent payload: context count times width times stored element size;
4. categorical metadata rate: token count times `log2(vocabulary_size)`;
5. framed or entropy-coded rate: the bytes in a specified external coding.

A continuous latent tensor therefore has an exact raw payload rate once its
dtype is named. What it lacks before quantization or entropy coding is a
claimed compressed-file rate. `complete_content_scales` is a scale-prefix
operand; it is neither a byte count nor, by itself, a rate. The evaluator must
also report the realized coefficient, context, and payload counts.

## Historical instrument sequence

### 2026-07-27: first transmission battery

The first codec runs did not rely on reconstruction MSE alone. Commit
`bad4f1a54` added rendered input/reconstruction evidence, error against the
continuous parametric source with a rasterization floor, token unigram and
bigram statistics, latent ridge probes against source parameters, and decoder
transport improvement over an empty latent. Commit `8cc60f13c` added error by
causal prefix. These instruments distinguished three failures that a terminal
MSE could conflate:

- a constant code stream;
- a code that carries a global summary but gains nothing with more prefix;
- a decoder that ignores its code and emits its unconditional mean.

### 2026-07-28: original strict image battery

The original `codec/image_metrics.py` and `codec/color_transport.py` supplied
a deliberately redundant family of image-space quotients and nulls:

- MSE, centered R2, spatial correlation, SSIM, and multiscale SSIM;
- coarse R2 and correlation at 8, 16, and 32 pixels;
- marginal histogram W1, sliced joint-RGB W1, and sliced spatial-`xyRGB` W1;
- edge-mass transport in the image plane;
- gradient direction and energy;
- chroma covariance and spatial correlation;
- low-, mid-, and high-band luma/chroma Fourier coherence and energy error;
- paired-versus-mismatched histogram conditioning, descriptor CKA, and
  output-spread error;
- per-image channel-mean and oracle 8x8-thumbnail null reconstructions.

This was the most complete direct answer the repository has had to the joint
question “are the right colors present, and are they in the right places?”

### 2026-07-29: coefficient-boundary rewrite and evaluator regression

Commit `b2ce81962` correctly made coefficient documents the codec data
boundary, but it deleted both original image metric modules and recreated only
a subset in `codec/export_metrics.py`. The rewrite retained MSE, centered R2,
spatial correlation, marginal histogram W1, gradients, and chroma covariance.
It dropped SSIM/MS-SSIM, coarse-scale scores, joint-RGB transport, spatial
`xyRGB` transport, edge transport, and Fourier-band measures.

Those deletions were not a theoretical rejection of the instruments. They
were lost evaluator behavior during a data-boundary refactor. In particular,
their absence must not be mistaken for evidence that marginal histograms or
MSE answer the spatial-color and frequency-band questions.

### 2026-07-30 through 2026-08-04: explanatory models and task probes

Later work rebuilt important, complementary instruments:

- `951721fe4`: spatial covariance of reconstruction and absolute error,
  interpreted against monochrome and white-noise analytic nulls;
- `b5ac5120a`: ground-truth Morton branching, support, run-length, depth, and
  energy-retention distributions;
- `251ab1631`: exact held-out coefficient reconstruction by rate;
- `11430deeb`: conditional color-support KL against black and wrong-image
  controls;
- `7148ceb8b` and the 2026-08-01/02 sequence: target-defined level sets,
  signed-distance fields, vector contours, filled volumes, boundaries, and
  several texture-support abstractions;
- `39082ae21` and `c3ffe7e38`: OCR recovery by causal image prefix and then by
  framed byte rate, including paired parse distributions.

### 2026-08-07 onward: epsilon fields and sparse interventions

The epsilon-ZTC work added held-out continuous-field fit, A/B agreement and
distillation measures, route-mode ablations, exact sparse coefficient joins,
metadata program length, and per-mode evidence. The 2026-08-13 review in
`docs/sparse-eval-review.md` identified several route statistics whose names
did not match their denominators or targets. Those statistics remain
unfit for scientific claims until repaired as field calibration, tree
transport, join coverage, and implied rate-versus-epsilon curves.

The route-diff figure had a separate presentation defect: matching routes
were painted green, so a nominal “difference” panel was dominated by correct
support. Commit `e32148684` made matches transparent and retained only false
admissions and false prunes. A route visualization is not an image-quality
score in either form.

## What each surviving instrument can and cannot establish

| Instrument | Information it retains | Detects | Blind to or weak on |
| --- | --- | --- | --- |
| MSE/PSNR | pointwise value agreement | broad numerical error | sparse-object topology; perceptual importance; unconditional means |
| centered R2/correlation | centered spatial agreement | whether variation follows the target | absolute color and amplitude |
| marginal histogram W1 | per-channel color mass | gross palette/proportion error | location and joint RGB dependence |
| color-support KL | target-occupied luminance/chroma support | missing rare colors; low-bit palette collapse; all-dark/all-bright collapse | spatial arrangement; unstable mean under rare hard views |
| histogram conditioning | paired versus wrong-image color descriptors | input-specific color use | geometry when two images share a palette |
| covariance/null distances | lagged second-order spatial structure | constant, noise-like, or wrongly correlated output | exact topology and phase |
| gradient metrics | local edge direction and energy | blur, missing or excess edge energy | region identity and global placement |
| SDF/SVG families | target-defined scalar level-set geometry | bulk support, boundary, texture region, contour and volume displacement | colors outside selected scalar fields; fitter error; semantics not represented by the fields |
| exact coefficient error | value error on an explicitly named support | coefficient fidelity, missing and excess sparse values | whether the selected support or rate is appropriate |
| OCR distributions | rendered text content and ordering | glyph/word preservation and causal prefix utility | non-text image quality; OCR policy ceiling |
| epsilon-field calibration | support probability over epsilon and tree coordinates | whether the estimator predicts coefficient survival | decoded coefficient values and image fidelity |
| route tree transport | spatial support-selection error | routing tax and false prune/admit geometry | value reconstruction on retained support |

The current SDF/SVG implementation is not a convex-hull fitter. It builds
target-defined scalar fields, thresholds them, derives binary volumes and
signed-distance fields, extracts marching-squares contours, and compares
contour and volume measures. This is already a useful explanatory model of
spatial preservation. If literal convex hulls over coefficient support are
desired, that is a distinct absent instrument, not a property to attribute to
the present score.

## Hard metrics are not bad metrics

A useful hard metric may have a broad, skewed, or multimodal distribution
because a few images contain rare colors, thin contours, small glyphs, or
fine texture whose loss is scientifically important. Color-support KL is such
a metric. Its volatility is a reason to retain its distribution, not a reason
to replace it with MSE.

A vacuous easy metric is smooth because it averages away the distinction of
interest or admits a low-information solution. Examples include uncentered
pixel error on negative-space-heavy pages, a corpus-average histogram, or any
single score on which all-black, all-grey, one-bit dark/bright, shuffled-input,
and channel-mean decoders appear competitive.

An instrument is admissible only when its identity point, relevant nulls, and
known failure modes are visible. No one instrument is a verdict. Histogram
and SDF results can legitimately disagree: one measures color mass without
location; the other measures selected geometry while discarding much color
information. Their disagreement localizes an error rather than invalidating
either measurement.

## Required distributional report

The current ragged evaluator computes per-image image, covariance, and
geometry rows and then immediately reduces most of them to a mean. OCR is the
notable exception: it retains per-document values and summary statistics.
Future reports must retain the raw per-document rows for every metric, keyed
by sample identity, source arm, route draw, epsilon, scale prefix, realized
coefficient count, context count, and payload format.

Every metric-rate cell must publish at least:

- count and undefined/fitter-failure count;
- mean, median, standard deviation, and median absolute deviation;
- minimum, 5th, 25th, 75th, 95th percentiles, and maximum;
- the empirical CDF or histogram used to inspect multimodality;
- paired per-document deltas against the comparison run or lower rate;
- the same summaries stratified by source arm and realized-rate octave.

Confidence intervals should be computed from paired document-level resamples,
not by pretending metric rows are independent pixels. A mean may remain in a
table, but it may not be the only retained statistic.

## Reading scale and context ablations

For one fixed source document, a complete-scale prefix defines a target
coefficient truncation. The evaluator must separate three questions:

1. **Rate:** how many coefficient blocks, embeddings, raw payload bytes, and
   metadata bits were actually used?
2. **Adherence:** do histogram, joint spatial-color, covariance, SDF/contour,
   frequency, OCR, and exact coefficient distributions approach the target as
   the prefix or budget grows?
3. **Conditioning:** at fixed route, query addresses, and rate, does pairing
   each decoder latent with its own input outperform a permuted latent on
   image, histogram, geometry, and OCR distributions?

The third question requires an intervention on decoder context. A mismatched
target in a post-hoc histogram score is useful but is not a substitute for
permuting the actual latent context while holding output queries fixed.

Scaling is doing useful work only when matched-document distributional curves
move in the expected directions beyond their null and fitter floors. A flat
curve means added scale/context is unused. Improvement only in MSE means added
values may be photometric without improving color support, geometry, text, or
frequency detail. Improvement only in a route statistic says nothing about
image reconstruction.

## Evaluator restoration priorities

1. Preserve raw per-document rows from the existing image, covariance,
   geometry, collapse, coefficient, route, field, and OCR functionals.
2. Restore the deleted sliced joint-RGB, spatial-`xyRGB`, edge-transport,
   coarse-scale, and Fourier-band instruments at the terminal export boundary.
3. Calibrate every SDF family on identity, wrong-image, black, channel-mean,
   thumbnail, and known analytic-contour cases; report fitter failures.
4. Add the fixed-query latent-permutation intervention for decoder context
   conditioning.
5. Plot every ablation against realized coefficient/context/payload rate, with
   matched-document paired deltas and representative figures.

These are evaluator responsibilities. None changes the autoencoder task,
training loss, routing policy, or coefficient representation.

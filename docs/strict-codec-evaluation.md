# Strict image-codec evaluation

The codec evaluation contract is distributional and geometric. A raster error
such as MSE, RMSE, PSNR, or SSIM may appear in a report only when that same
report also contains:

1. per-image colour-histogram transport and cross-image histogram conditioning;
2. target-conditioned signed-distance, filled-volume, and vector-contour
   transport;
3. rendered input/reconstruction/histogram/SDF/contour evidence under the
   report's figure directory; and
4. null reconstructions that put every score on an interpretable scale.

This contract rejects a black output, an unconditional corpus-colour output,
and a grey or chromatic smear even when a pointwise average makes one of those
outputs look superficially competitive.

## Spatial covariance nulls

The evaluator measures the centered spatial lag covariance of both the
reconstruction and `abs(target - reconstruction)`. It compares each field with
two analytically defined null families:

- every spatially constant monochrome/channel-colour field has exactly zero
  centered covariance;
- a unit white-Gaussian field has a unit impulse covariance: one at zero lag
  and zero at every nonzero lag.

`*_covariance_distance_monochrome` is the RMS norm of the unnormalized lag
covariance. A reconstruction approaching zero on this metric is losing all
spatial variation. `*_covariance_distance_unit_gaussian` first divides by the
zero-lag variance, then takes Frobenius distance from the unit impulse. A field
approaching zero on that metric is becoming white-noise-like rather than
acquiring structured covariance. Keeping amplitude and covariance shape
separate prevents a small-amplitude noise field from masquerading as either
useful structure or a constant field.

Each evidence PNG plots the normalized reconstruction covariance and absolute
error covariance as signed heatmaps. The report also records the target
distribution's corresponding distances, so checkpoint trajectories can be
interpreted relative to the actual held-out fields without a vision model.

## Token and rate contract

The rate axis counts public categorical IDs, not implementation-private
embedding factors. In the IV/V/IV codec, one selected continuous vector is
quantized to one scalar integer token. Intercode V may resolve that row
through several variable-support private slices, but those slices are read in
parallel inside the embedding operator and never appear as additional stream
positions.

For vocabulary size `V`, the evaluator derives the ideal categorical rate
rather than charging the in-memory `int64` container:

```text
nominal bits/token = log2(V)
nominal bits/image = token_budget * log2(V)
nominal bytes/image = token_budget * log2(V) / 8
nominal bits/pixel = nominal bits/image / (height * width)
```

`tokens.rate_by_budget` records these values for every evaluated prefix,
including the byte-aligned ceiling. It also reports the observed zero-order
unigram entropy of the token IDs and its implied bits and bytes per image.
That empirical unigram number is an entropy-coding diagnostic, not a claim
that a file format with a learned prior, headers, shape metadata, and framing
has already been implemented. Conversely, the byte width of a PyTorch tensor
is not the codec bitrate.

The report retains `tokens.vocabulary_size`, `tokens.bits_per_token`,
`tokens.log2_vocab`, stream shape, token concentration, and private-factor
usage diagnostics. Factor diagnostics do not multiply the public token count.
For the checked-in `dragon_views_codex_iv_xl.json`, the factorized vocabulary
has `513^4` rows, so one token is approximately `36.0113` ideal bits, or
`4.5014` ideal bytes. Those numbers are computed from the loaded model at
runtime; changing the vocabulary automatically changes the exchange rate.
At the configuration's default `128x128` evaluation shape, the reported
nominal rates are:

| Tokens | Ideal bytes/image | Byte-aligned bytes | Bits/pixel |
| ---: | ---: | ---: | ---: |
| 7 | 31.5099 | 32 | 0.015386 |
| 27 | 121.5380 | 122 | 0.059345 |
| 108 | 486.1520 | 487 | 0.237379 |
| 727 | 3272.5233 | 3273 | 1.597912 |

These are vocabulary exchange rates, not measured compressed-file sizes.

## Colour distribution and conditioning

`codec/export_metrics.py` constructs one normalized RGB histogram per exported
CPU array. For equal-width bins on `[0, 1]`, its one-dimensional
Wasserstein-1 distance is the mean absolute difference between cumulative
distributions, divided by the bin count.

The original 2026-07-28 image-statistics module also reported exact
equal-mass per-channel histogram W1, sliced joint-RGB W1, and sliced
spatial-`xyRGB` W1. Those joint and spatial transports were deleted during the
2026-07-29 coefficient-boundary rewrite and are not present in the current
export module. They remain required restoration work; current reports must not
claim that marginal histogram W1 measures color placement.

A marginal histogram match is not enough. For a set of paired targets
`y_i` and reconstructions `r_i`, the evaluator compares

```
paired     = mean_i W1(hist(r_i), hist(y_i))
mismatched = mean_i W1(hist(r_i), hist(y_(i+N/2)))
conditioning = (mismatched - paired) / mismatched
```

An exact autoencoder approaches one, an output independent of its own input
approaches zero, and a systematically wrong pairing may become negative.
Linear CKA between the complete per-image histogram descriptor matrices and a
histogram-spread error provide separate conditioning and collapse checks.

`color_histogram_recovery_fraction` normalizes the exact histogram W1 against
the per-image channel-mean reconstruction:

```
1 - codec_distance / channel_mean_distance
```

One is exact, zero matches that null, and a negative score is worse than the
null.

## SDF to SVG transport

`codec/sdf_svg_metrics.py` evaluates geometry without feeding this
representation into the codec. The target defines four scalar colour fields:

- distance from the target's robust border colour;
- luminance;
- red-green opponency; and
- blue-yellow opponency.

The target's 2nd-to-98th-percentile range defines three absolute iso-values per
field. Those same values are applied to the reconstruction. Each binary
sublevel volume is converted to a signed distance field and its zero boundary
is polygonized into actual SVG line paths.

For each iso-surface, the evaluator reports:

- sliced Wasserstein-1 between arclength-weighted vector-contour measures;
- normalized perimeter mismatch;
- sliced Wasserstein-1 between filled-volume measures;
- filled-area mismatch; and
- signed-distance L1.

Coordinates are normalized by the image's longest side. Empty contours and
volumes receive explicit penalties. The combined
`sdf_svg_transport_distance` is the mean of contour transport, volume
transport, and SDF L1. Identity is exactly zero; lower is better.

`sdf_svg_recovery_fraction` and its contour/volume variants use the
wrong-image reconstruction as the null:

```
1 - codec_distance / wrong_image_distance
```

The evaluator also records black, per-image channel-mean, and oracle 8x8
thumbnail geometry nulls.

This is a contour-and-volume diagnostic, not a reference image-to-SVG
autoencoder and not a sufficient description of semantic reconstruction. In
particular, a reconstruction can preserve a locally correct colour mean and
context-conditioned spatial covariance while disagreeing with the four chosen
scalar iso-surface families. The rendered image, colour-histogram evidence,
and spatial covariance evidence therefore remain coequal; the SVG score may
not overrule them.

## Evidence artifacts

Every evaluated render contains twenty-six panels:

1. target;
2. reconstruction;
3. target and reconstruction RGB histograms;
4. target signed-distance field;
5. reconstruction signed-distance field; and
6. target/reconstruction vector contours in cyan/magenta;
7. target normalized local-edge SDF;
8. reconstruction normalized local-edge SDF;
9. target/reconstruction local-edge contours;
10. target multiscale local-texture-support SDF;
11. reconstruction multiscale local-texture-support SDF;
12. target/reconstruction texture-support contours;
13. target carrier-scale-invariant texture-envelope SDF;
14. reconstruction carrier-scale-invariant texture-envelope SDF;
15. target/reconstruction texture-envelope contours;
16. target carrier-period-tolerant texture-region SDF;
17. reconstruction carrier-period-tolerant texture-region SDF;
18. target/reconstruction texture-region contours;
19. target image-scale-adaptive texture-partition SDF;
20. reconstruction image-scale-adaptive texture-partition SDF;
21. target/reconstruction texture-partition contours;
22. target coarse texture-structure-coordinate SDF;
23. reconstruction coarse texture-structure-coordinate SDF;
24. target/reconstruction texture-structure contours;
25. reconstruction spatial covariance; and
26. absolute-error spatial covariance.

The panels are written as a six-column grid rather than a single compressed
strip.  Aggregate reports also retain the raw per-view absolute, local-edge,
per-radius texture, joint texture-envelope, and carrier-tolerant texture-region
distances, so a parser failure can be localized to one reconstruction without
reading it back from the aggregate mean.

The texture-support field complements rather than replaces the raw-edge
field. At configured radii it computes local RGB second central moments,
normalizes their aggregate energy robustly, and contours thresholded support.
Thus a checkerboard-like region becomes one textured volume with an enclosing
boundary instead of an unordered cloud of internal pixel edges. Exact
monochrome remains zero support. Independent normalization deliberately makes
this a location/shape measure; histogram and chroma-support metrics retain
amplitude and colour-proportion accountability.

The per-radius texture score deliberately remains sensitive to carrier scale:
fine target texture and a coarse block lattice occupy different local-variance
fields.  That makes it useful for measuring detail acquisition, but it is a
poor parser for the simpler question of whether both fields put a textured
region in the same place.  The additional `texture_envelope_*` family takes a
pointwise maximum over the independently normalized radius fields before
thresholding.  This is a scale-space union, not another image feature supplied
to the codec.  It allows fine and blocky carriers to define the same filled
support envelope while retaining the original per-radius score as the penalty
for their frequency mismatch.  Constant output remains an empty field, and
texture placed everywhere or in the wrong region still receives contour,
area, volume, and signed-distance penalties.

The raw envelope can still contain carrier-phase holes in an especially
blocky reconstruction. `texture_region_*` applies grey closing to each
normalized local-variance field with that field's own analysis window, then
takes the scale-space union. This fills constant interiors no wider than the
represented carrier scale without dilating a straight smooth/textured
boundary. It is therefore the least carrier-sensitive answer to “where is
texture present?” while `texture_*` continues to answer “at which scale is it
present?” and `texture_envelope_*` exposes the unclosed multiscale support.
The configured maximum radius remains an explicit resolution limit: carriers
substantially wider than its analysis window are not silently declared
equivalent.

That explicit limit makes `texture_region_*` historically comparable but also
makes it an unreliable parser for the earliest, blockiest reconstructions.
Metric version 8 therefore adds `texture_partition_*` without changing any
preceding statistic. The partition field retains the configured radii and
extends them dyadically through one quarter of each metric image's shorter
side before applying the same per-scale closing and scale-space union. This
new field asks whether the boundary between smooth and textured regions is in
the right place across the resolvable carrier range. The fixed-range region
field retains the old analysis contract, while the per-radius field remains
the frequency/detail-acquisition measure.

The controlled metric-space demonstration can be reproduced with:

```sh
uv run python tools/study_sdf_texture_boundaries.py \
  --out figures/training_evidence/texture_boundary_parser
```

### Texture-to-texture partitions

The adaptive partition field fixes a specific texture-versus-smooth parsing
failure, but it is intentionally a scalar occupancy field. Two adjacent
textures can have equal local variance and therefore identical occupancy even
when their boundary is obvious. A checkerboard, vertical hatching, and
horizontal hatching can all fill the entire partition mask.

Metric version 9 retains every preceding statistic and adds the
`texture_structure_sdf_svg_*` family. At a window spanning one quarter of the
shorter metric dimension, it constructs the RGB gradient structure tensor and
exports its two signed, energy-gated coordinates:

```text
axis     = (E[dx²] - E[dy²]) / E[dx² + dy²]
diagonal = 2 E[dx dy] / E[dx² + dy²]
```

These are scalar fields in the terminal evaluator, not features supplied to a
codec. The large averaging window removes most carrier phase and period, so a
fine and a blocky rendering of the same oriented texture have comparable
coordinates. Smooth regions map to zero. Swapping two texture regions changes
the signed fields even though their scalar texture occupancy and global colour
histograms can remain unchanged.

The controlled study now contains two independent suites. The first retains
the textured-versus-smooth support controls, including aligned coarse carriers,
shifted support, texture everywhere, and monochrome output. The second places
vertical and horizontal textures on opposite halves and compares identity,
coarser aligned carriers, swapped halves, erased partitions, and monochrome.
The rendered target/reconstruction structure SDFs expose whether a reported
distance follows the visible partition. This additional family does not
replace carrier-sensitive texture transport, adaptive occupancy transport,
histograms, or literal reconstruction evidence.

The adjacent `.svg` file contains the actual vector paths for the same
representative scalar slice displayed in the evidence panel. Numeric geometry
statistics continue to aggregate every configured field and threshold. The
evidence header includes the token budget or source configuration and both
headline distances.

## Current evaluation boundary

The trained MPSAE evaluator consumes the `mpsae_training_v1` checkpoint
envelope, reconstructs the codec and source from its embedded configuration,
and strictly loads `model_state`:

```sh
python tools/eval_mpsae_checkpoint.py \
  --checkpoint runs/mpsae_sm120_training/<checkpoint>.pt \
  --device cuda
```

Continuous SIT checkpoints can restrict an expensive native-resolution detail
pass to the complete prefixes and geometry controls relevant to that question.
The codec still reconstructs coefficient-native ragged documents; selection
only reduces terminal CPU metric work:

```sh
uv run --no-sync python tools/eval_sit_continuous_checkpoint.py \
  --checkpoint runs/<run>/final_inference.pt \
  --device cuda:0 \
  --geometry-side 512 \
  --geometry-views 4 \
  --evidence-side 512 \
  --evidence-views 4 \
  --last-complete-scales 2 \
  --geometry-null wrong_image \
  --geometry-field foreground \
  --geometry-field boundary_rgb \
  --geometry-field texture_rgb_radius1 \
  --geometry-field texture_envelope_rgb \
  --geometry-field texture_region_rgb \
  --geometry-field texture_partition_rgb \
  --geometry-field texture_structure_axis \
  --output-suffix detail512
```

The report records the selected complete-scale ordinals, scalar field names,
nulls, views, and geometry shapes. `wrong_image` remains present whenever a
restricted null list is supplied because every recovery fraction is defined
relative to that null. The seven-field detail pass retains one member of every
published geometry family while avoiding dozens of unrelated SDF/transport
constructions at every omitted rate and null.

Sample identities, token budgets, metric resolution, geometry thresholds,
worker count, evidence count, and output location all come from the
checkpoint's `configuration.evaluation` mapping. The evaluator begins with an
imported heterogeneous `CoefficientBatch`, runs encode/decode entirely in
coefficient space, and gives the decoder only categorical IDs, packed token
offsets, and public coefficient geometry.

Each document is exported to its native-shape CPU NumPy array only after
decoding. The ragged metric path keeps these arrays separate while aggregating
colour and SDF/SVG statistics. Metric-only geometry downsampling and
wrong-image-null alignment happen after this terminal export; no resized,
padded, or raster-shaped value re-enters the codec.

The retained render-strip evaluator is only for terminal exported evidence:

```sh
python tools/eval_render_strips.py \
  --strip-glob 'figures/old_run/view*.png' \
  --out figures/strict_eval_baselines/old_run
```

Compare reports without promoting MSE or SSIM to headline metrics:

```sh
python tools/compare_strict_codec_evals.py \
  --report figures/strict_eval_baselines/reference/eval.json \
  --report figures/strict_eval_baselines/failed_run/eval.json \
  --out figures/strict_eval_baselines/comparison
```

No executable trainer exists in the repository. A future training system must
define its data semantics by consuming the same imported coefficient source;
it cannot make metric computation the back door through which raster tensors
re-enter the model path.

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

## Colour distribution and conditioning

`codec/color_transport.py` constructs one normalized RGB histogram per image.
For equal-width bins on `[0, 1]`, its one-dimensional Wasserstein-1 distance is
the mean absolute difference between cumulative distributions, divided by the
bin count. The broader image-statistics module also reports exact equal-mass
per-channel histogram W1, sliced joint-RGB W1, and sliced spatial-`xyRGB` W1.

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

The older edge-mass sliced-W1 statistic in `codec/image_metrics.py` is retained
as a diagnostic. It is not called an SDF or SVG metric.

## Evidence artifacts

Every evaluated render contains six panels:

1. target;
2. reconstruction;
3. target and reconstruction RGB histograms;
4. target signed-distance field;
5. reconstruction signed-distance field; and
6. target/reconstruction vector contours in cyan/magenta.

The adjacent `.svg` file contains the actual vector paths. The evidence header
includes the token budget or source configuration and both headline
distances.

## Commands

Evaluate one checkpoint at every configured token budget:

```sh
python tools/eval_codex_codecs.py \
  --scheme codex_iii \
  --config configs/dragon_views_codex_iii_xl.json \
  --ckpt runs/codex_iii.pt \
  --out figures/codex_iii_eval \
  --device cuda:0
```

Evaluate at least three retained optimization snapshots:

```sh
python tools/eval_codec_trajectory.py \
  --scheme codex_iii \
  --config configs/dragon_views_codex_iii_xl.json \
  --checkpoint-glob 'runs/codex_iii.pt.trajectory/*.pt' \
  --out figures/codex_iii_trajectory \
  --device cuda:0
```

Apply the same suite to old render strips:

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

## Execution design

`StrictImageAccumulator` is shared by the checkpoint, legacy, and render-strip
evaluators. During decoding it keeps histogram descriptors, image statistics,
and downsampled geometry views on the accelerator. Prefixes are decoded in one
enlarged batch where the codec supports it. After all decoder batches finish,
the accumulator performs one stacked device-to-host geometry transfer; CPU
workers then compute distance transforms, vector contours, and transport.
Rendered views are likewise transferred in one tensor. No CPU geometry work or
per-metric scalar conversion serializes the accelerator hot loop.

# Graphic-animation epsilon/ZTC benchmark

This benchmark asks two questions which must not be conflated with image
autoencoding:

1. Does an epsilon/ZTC field estimator fitted on several naturally occurring
   graphic-animation distributions generalize to a held-out distribution?
2. If its sampled field is used only to truncate the held-out image's exact
   ground-truth coefficients, how much distortion does that routing decision
   cause before an autoencoder is involved?

The second question is a property of coefficient support prediction.  It uses
ground-truth coefficient values on every retained row.  An autoencoder value
error cannot improve or worsen its score.

## Corpus boundary

The initial title families are:

- the first approximately 100 hours of *Dragon Ball Z*;
- *Revolutionary Girl Utena*;
- *Mawaru Penguindrum*;
- *Yuri Kuma Arashi*; and
- *Mononoke* (2007), chosen for its unusually strong flat-colour, patterned,
  line-art, and composited-paper design language.

The data module consumes local media paths and records the source checksum,
stream identifier, presentation timestamp, coded colour metadata, decoded
geometry, and coefficient-functional version.  Acquisition is not part of the
model, coefficient, or benchmark implementation.

These are empirical images of graphic design, not images selected because they
compress well under Haar/ZTC.  Their useful mixture includes flat painted
fields, narrow line work, text and symbols, held cels, panning backgrounds,
photographic or painted textures, compositing grain, hard cuts, repeated
motifs, and codec damage.  In particular, compression ringing and mosquito
noise may create real fine-scale coefficients in the decoded source.  The
benchmark measures those coefficients rather than silently prefiltering them
away.

The primary population is title-balanced:

```text
title ~ Uniform(titles)
episode ~ Uniform(episodes(title))
timestamp ~ Uniform(valid presentation time(episode))
```

A second report weights frames by presentation time across the complete
corpus.  It is reported separately because otherwise the much longer DBZ arm
defines the answer by construction.  Adjacent frames are not split randomly
between train and evaluation.  Generalization folds hold out an entire title;
episode-held-out results within a title are a secondary, easier measurement.

Every decoded frame enters the same generic-frame sparse Haar functional.  The
benchmark does not own a second transform, Morton ordering, coefficient
normalization, or epsilon target implementation.

## Ground-truth field

For frame `x`, visited coefficient-tree edge `e`, and document-normalized
coefficient magnitude, the authoritative field is

```text
tau_x(e) = log(maximum descendant magnitude below e / RMS(x)).
```

At `u = log(epsilon)`, exact support is

```text
S_x(e, u) = 1[tau_x(e) > u].
```

The benchmark samples the historical epsilon anchors and continuous values
from the configured log-epsilon distribution.  A and B invoke the same field
estimator and field-to-route functional used by training.  They differ only in
their causal residual-stream operands.  Results are reported for the direct
continuous estimate and for every retained RVQ prefix length.

## Leave-one-title-out experiment

For each title `h`:

1. Fit the estimator heads on all titles except `h`.
2. Freeze every estimator and RVQ parameter.
3. Evaluate complete episodes from `h` without adapting normalization or code
   statistics to the held-out title.
4. Bootstrap confidence intervals over episodes, not individual frames.

A frozen transfer of the current synthetic/text/dragon-trained estimator is a
useful additional zero-shot row, but it is not a substitute for the
leave-one-title-out experiment.

Field reporting includes:

- integrated proper NLL over the configured log-epsilon distribution;
- critical-field location MAE and quantiles;
- unquantized and RVQ-decoded successor accuracy;
- calibration error and Brier score over epsilon;
- false-negative mass weighted by descendant row count;
- false-negative mass weighted by omitted coefficient energy;
- retained-row and retained-successor count bias;
- per-scale support occupancy;
- occupied-row, successor, and conditional-arity JS/Wasserstein distances;
- RVQ rate/distortion versus active token count; and
- all metrics by title, episode, coefficient scale, and epsilon.

Raw edge accuracy is not a sufficient headline result.  A wrong coarse edge
can suppress an entire subtree, while many wrong threshold-adjacent fine edges
can have negligible coefficient energy.

## Autoencoder-free truncation experiment

Let `C_x` be the exact sparse coefficient document for one held-out frame.  For
each sampled epsilon/budget operand, construct four routes:

1. the exact ground-truth epsilon route;
2. an energy-optimal ancestor-closed route at the same retained-row count;
3. a route sampled from A's estimated field; and
4. a route sampled from B's estimated field.

The estimator routes use the production higher-order rejection-sampling
functional, its configured budget weighting function, and its transmitted RNG
operand.  No argmax route, estimator-specific truncator, or materialized dense
mask is permitted.

For route `R`, the reconstruction is simply

```text
C_truncated[a] = C_x[a] if a is retained by R else 0.
```

It is formed by a sparse address join and rendered through the ordinary sparse
coefficient viewer.  The autoencoder is never called.  This gives three useful
distinctions:

```text
coefficient-basis truncation floor = D(C_x, ground_truth_epsilon_route)
tree-budget opportunity cost       = D(C_x, optimal_same_count_route)
estimator routing regret           = D(C_x, estimated_route)
                                     - D(C_x, optimal_same_count_route)
```

The distortion battery is the same one used for strict codec evaluation:

- retained coefficient energy and relative error by scale;
- support-preserving coefficient loss and document covariance;
- colour-histogram Wasserstein distance;
- reconstruction and absolute-error spatial covariance;
- multiscale gradient/contour energy and spatial correlation; and
- secondary PSNR/SSIM-style raster summaries only for interoperability.

Every curve is plotted against retained coefficient rows, retained scalar
coefficients, support-code tokens/bits, and implied dense raster pixels.  This
separates a bad field estimator from an intrinsically bad rate point in the
chosen coefficient basis.

## Expected qualitative result, not an acceptance assumption

Flat fields and held cels should generate broad zero subtrees.  Thin line art
should generate deep but spatially narrow branches.  Painted backgrounds,
paper textures, compositing grain, and damaged transcodes should increase
fine-scale occupancy.  The field estimator should therefore transfer much of
its coarse occupancy law while exposing style-specific error in line density,
texture, and compression-artifact bands.

Those statements are hypotheses.  Success means that held-title NLL,
subtree/energy-weighted false negatives, and same-budget routing regret remain
close to in-domain episode bootstrap intervals.  Merely producing a sparse
route or a visually plausible frame is not success.


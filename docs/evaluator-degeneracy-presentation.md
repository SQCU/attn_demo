# Evaluator degeneracy presentation

## Purpose

The geometric evaluator repair plan produces one retained statistical relation
over `(sample, rate, control, ...)` coordinates. This document specifies the
layer *above* that relation: the derivations that make an improvement legible
when an autoencoder becomes more context-conditioned and reconstructs literal
image features, and that show no improvement or malimprovement when it emits a
degenerate output.

Nothing here is a new leaf measure. Every derivation below is a terminal
composition over columns the repair plan already retains: image, colour,
covariance, geometry, OCR, coefficient, and route columns for every document,
rate, and control. This layer is where tickets 6 and 7 of the repair plan
acquire their semantics.

## Degenerate outputs are named controls, not adjectives

A degenerate reconstruction is defined operationally as a control value on the
control axis that is run through the same measurement leaves as the codec.
The evaluator never asserts "blurry" or "unconditional"; it reports whether the
codec is separable from the control that embodies that failure.

| degenerate mode | control(s) that embody it |
|---|---|
| black / constant output | `black`, per-image `channel_mean` |
| corpus-colour or rate-unconditional blurry mean | `thumbnail` (oracle low-pass at fixed side), corpus mean image |
| context-unconditional output | `wrong_image` (permuted pairing) |
| marginal-context-unconditional output | histogram-matched control: target's own colour histogram resampled with shuffled spatial positions |
| temporal frame-hold | zero-delta control: previous frame carried forward |
| temporal extrapolation only | constant-velocity carry of the previous delta |
| temporally unconditional | time-shuffled delta pairing |

Adding a mode is adding one control value; it does not change any leaf or the
traversal. Controls with no meaning for a metric use no column, not a padded
value.

## Three derivations

### 1. Null dominance

For each `(rate, metric, control)`, join reconstruction and control rows on
sample key and form the per-document delta

```text
delta_i = metric(recon_i) - metric(control_i)
```

Retain the delta column. Summarize with the ordinary distribution reducer plus
a paired sign statistic and a bootstrap interval over documents. The
publishable statement is "the codec dominates control C on family F at rate R
with interval [a, b]," never "the codec scores 0.31."

Recovery fractions of the form `1 - codec / null` remain available as a
normalized view of the same delta but are not the primary claim, because they
collapse the document distribution.

### 2. Rate elasticity

A rate-unconditional output has a flat metric profile across the rate axis
even when its absolute values are non-trivial. For adjacent rate coordinates
`r_k < r_{k+1}` on the same documents, retain

```text
elasticity_i = metric(recon_i, r_{k+1}) - metric(recon_i, r_k)
```

as a paired column and summarize it per family. Rate is reported on globally
retained embeddings and continuous payload bytes. Candidate hierarchy depth
is image geometry, not another sparsity mechanism. Payload is called a bitrate
only once the content representation is discrete.

For across-checkpoint or across-configuration comparison, the rate-distortion
profile of each family is compared by Bjøntegaard-style delta over the common
rate range. This is the codec literature's standard legible cross-rate
summary and applies unchanged to any monotone family column.

### 3. Conditioning ladder

Context conditioning is measured, as now, by paired versus permuted pairing.
The single histogram-conditioning scalar is generalized into a ladder of
families ordered by how much of the input they require:

```text
rung 0  marginal colour       histogram W1, colour-support KL
rung 1  spatial colour        joint-RGB and xyRGB sliced transport,
                              spatial covariance
rung 2  geometry              fitted-field/level-set/component columns
rung 3  text                  OCR agreement
rung 4  coefficient / route   per-band coefficient error, route/support
                              geometry
```

For each rung and rate:

```text
conditioning_i = metric(recon_i, wrong_target_i) - metric(recon_i, target_i)
```

is retained per document; the family conditioning coefficient is the paired
summary. The permuted pairing is a permutation test of dependence between
reconstruction and input, so the ladder can also carry a permutation p-value
per rung rather than only a normalized ratio.

The **conditioning profile** of a checkpoint is the vector of rung
coefficients. It is the direct presentation of the three degeneracies:

- context-unconditional: every rung is near zero;
- marginal-context-unconditional: rung 0 is positive, rungs 1–4 are near zero;
- literal feature reconstruction: rungs climb together and rung 2/3 exceed
  the histogram-matched control.

Improvement across training is a profile that lengthens, not a scalar that
falls.

## Report shape

For each checkpoint the terminal report emits, per rate:

1. the null-dominance table: family × control → paired delta summary;
2. the elasticity table: family → paired adjacent-rate delta summary and
   BD-style delta against the comparison baseline;
3. the conditioning profile: rung → paired conditioning summary and
   permutation p-value;
4. evidence manifests pointing at the exact relation coordinates displayed.

Every table row is a view; the retained relation and paired delta columns are
the result. A summary may be deleted and recomputed without rerunning the
codec.

## Temporal extension

Delta frames are sparser and topologically concentrated on moving boundaries,
so the still-image battery is applied at query times (endpoint, interpolation,
extrapolation) and the following delta-native columns join the same relation:

- component motion: with component IDs retained from the geometry leaf,
  per-component displacement/deformation of the target versus the
  reconstruction between `t` and `t + Δ`;
- changed-support agreement: precision, recall, and energy-weighted transport
  over which coefficients changed, sharing the epsilon-ZTC innovation columns;
- explicit mass columns beside every transport column, because balanced
  transport normalizes away total mass and for a delta the mass is the signal.

The temporal controls in the first table enter the same three derivations.
Frame-hold and constant-velocity carry supply null dominance; time-shuffled
delta supplies the temporal rung of the conditioning ladder.

## What this layer does not do

- It does not compute a combined headline score. A named terminal derivation
  may compose columns; the leaves and the relation do not.
- It does not compare a new value against a stored historical scalar. All
  members of a comparison are rerun through the selected evaluator.
- It does not consult a vision model, a learned perceptual metric, or a
  handwritten plausibility judgement.
- It does not add tensors, guards, or asserts to network or training code.

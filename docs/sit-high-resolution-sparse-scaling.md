# Open-resolution sparse SIT execution contract

Status: implementation contract, 2026-08-09. The dense continuous SIT codec is
the reference baseline. This document describes the distinct sparse multi-LOD
codec; it does not redefine or wrap the reference codec.

## Resolution is data, not model shape

For maximum image edge `D` and coarsest working edge `C`, the sampled Haar
depth is

```
L(D, C) = max(0, ceil(log2(D / C))).
```

Adding an octave changes document geometry only. It must not add an embedding
matrix, a learned absolute-scale table, or a Python tuple slot. Approximation
rows use one projection family and every detail octave uses a second shared
family. A relative octave coordinate and the public geometry header identify
where a row lives.

Scale-dependent magnitude is removed at the representation boundary. The
codec transports one learned, fixed-width normalization descriptor per image,
decoded as a smooth log-gain function over any admitted depth. The intended
relationship is

```
z_s = x_s / sigma_s
x_hat_s = sigma_hat_s * decode(z_s).
```

The exact image extent is not predicted. A five-word device-resident geometry
header carries height, width, full transform depth, brick width, and admitted
scale count. Learned normalization mistakes receive reconstruction gradient;
they cannot alter tensor extents.

## The only sparse coefficient ABI

`PackedSparseHaarCoefficients` is a flat counted tensor program. Its physical
row slabs have a retained-row high-water capacity `Kcap`; a device scalar gives
the logical row count `K`. Rows carry document ID, scale ID, scale-local Morton
ordinal, coefficient values, valid scalar count, significance, and successor
mask. Scale/document offsets cost `O(document_count * depth)`.

`Kcap` is not the dense address capacity. It bounds already retained rows so a
compiled accelerator call has stable storage. No tensor has one entry per
possible coefficient, quadtree node, or absent child. No validity mask covers
the finest raster. Increasing the addressable depth is therefore cheap until
the source actually emits more significant rows.

Source analysis and rendering publish this ABI directly. A generic analyzer
may hold a bounded tile, an `O(depth)` traversal stack, and `O(Kcap)` output
storage. A procedural constant-region oracle may prune an arbitrarily large
empty subtree without visiting its leaves. Raster export exists only at the
explicit evidence boundary; it is not a training data type.

## One routing task, two causal observation sites

There is one target law: the epsilon-significant successor mask of each visited
coefficient-tree row. The encoder-side estimator and public decoder route are
two causal observations of that same law, not separate A and B task
definitions.

- The encoder-side head observes the causally available coefficient prefix and
  predicts the next successor mask.
- The public route decodes a fixed number of image-level RVQ IDs into a
  high-dimensional field and evaluates a 16-way successor-mask distribution at
  each row it visits.
- Per-document estimator/ground-truth meta-sampling is selected on device from
  estimator perplexity. Ground-truth sampling may protect early optimization,
  while the RVQ route is still optimized against the counterfactual decision.
- The decoder executes exactly the sampled public topology. A false positive
  becomes an ordinary zero-target operand. A false negative omits coefficient
  energy and is charged by the route and reconstruction objectives.

There is no exception row, exact-prefix repair, teacher-forced suffix,
post-route correction stream, or alternate categorical successor codec. A DNN
must make route mistakes in the forward task for the corresponding
mistake-related gradient to exist.

Rows absent from the encoder-side execution but requested by the decoder-side
route receive the formal additive-identity latent. Counted ordered joins align
the two sparse row sets directly; they do not allocate a dense destination or
host-visible mask.

## Constant public metadata

The normalization descriptor uses a fixed number of metadata RVQ tokens per
image. The route uses a fixed number of document-global RVQ IDs per image.
Their decoded vectors may be high dimensional and may define a complex field;
RVQ stage count is not tied to hierarchy depth or tree node count.

An arbitrary exact tree cannot generally be losslessly described in
`O(log node_count)` bits. The compact route is instead a learned distribution
model. It stays short by being allowed to be wrong, and its errors are the task
and gradient. Every rate report therefore separates:

1. executed coefficient rows;
2. learned metadata tokens;
3. learned route IDs; and
4. exact non-context geometry words.

Nothing may hide in an uncharged repair channel.

## Ground-truth sparsity curriculum

The curriculum controls only the largest admitted scale count. It never
prefilters the corpus into a preferred compression law. For document/scale bin
`i`, let `G_i` be ground-truth retained rows and `S_i` the sampled execution.
The readiness statistic uses sparse intersection and union plus all public
learned context overhead:

```
sum_i intersection(G_i, S_i)
---------------------------------------------
sum_i union(G_i, S_i) + metadata_ids + route_ids
```

The next octave is admitted only after this statistic and the independent
estimator-perplexity gate meet their configured thresholds for enough
observations. False positives cannot cancel false negatives across bins. Dense
address capacity never appears in the equation.

Dragon SDF and rendered TinyStories are reproducible programs. Text is sampled
from the local mirror and rewrite variants and rendered on demand; there is no
coefficient archive. Both modalities must publish the same flat coefficient
ABI, and separate evaluation profiles remain mandatory so mixture aggregates
cannot conceal a broken renderer.

## Evidence required from a candidate run

At initialization, the first structured checkpoint, ten minutes, and final
evaluation, report:

- coefficient reconstruction and route cross-entropy;
- encoder-side and public-route accuracy, entropy, perplexity, and codebook
  utilization;
- per-image ground-truth and decoded row counts;
- scale-mass, successor-mask, branching-arity, and maximum-depth
  distributions;
- Jensen-Shannon divergence for categorical laws, Wasserstein distance for
  log row counts, and normalized depth error;
- coefficient rows/s, images/s, context-length quantiles, and separately
  charged metadata/route tokens; and
- separate dragon and rendered-text visual/evaluation gates, including the
  initial untrained checkpoint.

All statistics reduce over counted rows. No evidence path may reconstruct a
dense coefficient universe merely to count its zeros.

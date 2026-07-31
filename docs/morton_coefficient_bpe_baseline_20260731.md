# Upstream Morton coefficient codec to literal BPE baseline

This experiment asks whether the failed learned codecs are being harmed by
Morton serialization itself, or by the learned map placed around that
serialization.  It removes the transformer, attention router, predictive
decoder, variational objective, commitment objective, EMA, and independent
decoder embedding.

The source document is the existing coefficient data type without a second
implementation of its order.  `src/data/coefficients.py` constructs the CDF
9/7 Mallat plane and stores it as consecutive Morton coefficient bricks.  The
baseline imports those physical rows verbatim.  For each configured
granularity `g` it performs:

```text
consecutive g-brick Morton patches
  -> nearest tied centroid ID
  -> document-bounded adjacent-pair BPE
  -> fused scalar IDs
  -> exact recursive BPE expansion
  -> the same centroid table
  -> consecutive g-brick Morton patches
```

BPE is reconstruction-neutral: every strict evaluation reported zero expanded
ID mismatches.  The only lossy operation is nearest-centroid vector
quantization.  Centroids initialize from actual training patches, so
checkpoint zero already decodes data-supported coefficient structures rather
than a black or unconditional learned field.

Source and configurations:

- `codec/morton_bpe.py`
- `tools/train_morton_bpe.py`
- `codec/morton_bpe_checkpoint_evaluation.py`
- `configs/morton_coefficient_bpe_baseline.json`
- `configs/morton_coefficient_bpe_baseline_10min.json`

Generated evidence is under:

- `figures/training_evidence/morton_coefficient_bpe_baseline/`
- `figures/training_evidence/morton_coefficient_bpe_baseline_10min/`
- `figures/training_evidence/morton_bpe_short_vs_logsnrcat/`
- `figures/training_evidence/morton_bpe_10min_vs_logsnrcat/`

The checkpoints and telemetry are synchronized locally under the matching
`runs/` directories.  Rates below describe the same 5% value-blind Morton
prefix task used by the matched LogSNRCat experiment, not a full-resolution
encoding of every coefficient in the source field.

## Ten-minute loss fit

The scaled run used 6,144 independently generated ragged fields, a 16,384-row
base vocabulary for each of three patch granularities, BF16 assignment
matmuls with FP32 centroid updates, and 600.039 active seconds.  It processed
7,783,340 one-brick patches, 1,947,303 four-brick patches, and 488,851
sixteen-brick patches per Lloyd pass.

| bricks per base token | Lloyd passes | first MSE/coordinate | final MSE/coordinate | reduction | mean pass time |
|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 0.209647 | 0.165277 | 21.17% | 3.205 s |
| 4 | 62 | 0.351524 | 0.278294 | 20.83% | 0.814 s |
| 16 | 195 | 0.516532 | 0.392065 | 24.09% | 0.257 s |

The different pass rates are the expected matmul-shape effect: every
granularity contains approximately 374 million scalar patch coordinates, but
larger patches expose a more favorable matrix geometry.  A full pass
corresponds to 6,144 image examples, giving approximately 1,917, 7,546, and
23,870 image examples/s during the 1-, 4-, and 16-brick Lloyd phases.

Held-out strict evaluation also improved rather than merely fitting the
training corpus:

| granularity | checkpoint | bytes | coefficient bundle | histogram W1 | SDF transport | spatial correlation |
|---:|---|---:|---:|---:|---:|---:|
| 1 | data-supported init | 2,381 | 0.057401 | 0.042730 | 0.063105 | 0.616543 |
| 1 | final | 2,549 | 0.053493 | 0.041290 | 0.049589 | 0.701933 |
| 4 | data-supported init | 600 | 0.078976 | 0.067935 | 0.098525 | 0.413137 |
| 4 | final | 629 | 0.072776 | 0.060307 | 0.098054 | 0.479499 |
| 16 | data-supported init | 156 | 0.091773 | 0.083928 | 0.134400 | 0.247233 |
| 16 | final | 122 | 0.090097 | 0.083362 | 0.192960 | 0.282925 |

The 16-brick SDF metric worsens despite improvements in coefficient loss,
histogram distance, and spatial correlation.  Literal evidence shows why: at
122 bytes the reconstruction preserves broad conditional colors and some
large spatial partitions, but one token replaces 768 scalar coefficients and
its block boundaries are too coarse for reliable contour topology.  It is a
real low-rate reconstruction, not an all-black null, but contour transport is
the first quality dimension sacrificed by this granularity.

## What literal BPE did

The 16,384-row vocabulary makes base IDs expensive but highly specific.  Pair
reuse becomes sparse:

| granularity | learned merges | training IDs before | after | ID reduction | held-out base bytes | held-out BPE bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 60 | 7,783,340 | 7,748,443 | 0.45% | 2,381 | 2,549 |
| 4 | 327 | 1,947,303 | 1,900,703 | 2.39% | 600 | 629 |
| 16 | 1,443 | 488,851 | 360,186 | 26.32% | 156 | 122 |

Adding any merge raises fixed-width IDs from 14 to 15 bits.  Therefore BPE is
a net rate regression for 1- and 4-brick atoms in the large-vocabulary run.
Only the sixteen-brick stream has enough pair reuse to pay for the wider
vocabulary.

The 2,048-row bring-up establishes the other side of this tradeoff.  Its 512
merges reduced training token counts by 51.55%, 47.31%, and 35.76%.  On held
out documents it simultaneously improved centroid fit and changed rates from
1,873 to 951 bytes, 473 to 273 bytes, and 123 to 86 bytes.  Final strict
metrics were:

| granularity | bytes | coefficient bundle | histogram W1 | SDF transport | spatial correlation |
|---:|---:|---:|---:|---:|---:|
| 1 | 951 | 0.068395 | 0.060680 | 0.072576 | 0.561090 |
| 4 | 273 | 0.084183 | 0.075815 | 0.130547 | 0.366430 |
| 16 | 86 | 0.103007 | 0.083692 | 0.181819 | 0.186164 |

This is the firm BPE baseline: a smaller atomic vocabulary gives up some
centroid fidelity but creates a much more compressible symbolic language.
The appropriate vocabulary and block granularity must be selected on the
joint distortion and encoded-byte curve; “more codebook rows” is not
monotonically better once literal pair statistics are charged.

## Comparison with Morton LogSNRCat

Morton LogSNRCat trained for 600.520 active seconds on the same source/task and
was evaluated at a representative 5,731-byte rate.  Its final metrics were a
0.801558 coefficient bundle, 0.496568 histogram W1, 0.466214 SDF transport,
and -0.000950 spatial correlation.  It remained an essentially unconditional
near-black chromatic texture.

The ten-minute one-brick BPE result uses 2,549 bytes, 55.52% fewer than
LogSNRCat, while reducing coefficient error by 93.33%, histogram distance by
91.69%, and SDF transport by 89.36%; spatial correlation rises from
approximately zero to 0.702.  Even the 122-byte sixteen-brick result is much
better on coefficient, histogram, and spatial-correlation metrics while using
97.87% fewer bytes.

The literal render comparison confirms the numerical result.  BPE outputs are
blocky and incomplete, as expected for a 5% Morton prefix and centroid
quantizer, but foreground/background color, large conditional structures,
and input-dependent covariance are visible.  LogSNRCat emits nearly black
noise with no matching spatial structure.

## Conclusion

This baseline falsifies “Morton serialization is simply implemented wrong”
as the proximate explanation for the learned codec collapse.  The same
authoritative Morton brick documents support immediate, stable, conditional
reconstruction through an ordinary tied vector quantizer, and their discrete
sequences admit measurable BPE fusion.  The separate Morton-versus-plane
LogSNRCat audit also found an exact permutation/inverse and only minuscule,
mixed differences between the two failed variants.

The urgent learned-codec regression is therefore the optimized mapping from
coefficient patches to center tokens and back—not Morton order.  Any successor
must first dominate this baseline at equal framed bytes and on histogram,
SDF/contour, covariance, and literal render evidence.  A model that cannot
beat the 86/273/951-byte small-vocabulary curve is not yet earning attention,
routing, or transformer complexity.

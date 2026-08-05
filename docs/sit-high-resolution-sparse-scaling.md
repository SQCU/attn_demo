# SIT high-resolution sparse scaling

## What the paper scales

The Spectral Image Tokenizer paper fixes a number of token positions `N` per
wavelet scale.  Increasing resolution adds scale frames, so transformer context
grows by `N` rather than by four times whenever both spatial dimensions double.
The paper's examples move from four scales at 256x256 to as many as six scales
at 512x512.  Its literal patchifiers `P_s`, however, have different learned
parameters at every scale because later patches contain more coefficients.

That is a useful reconstruction baseline, but it is not the parameterization we
want for open-ended resolution.  Adding a resolvable frequency octave must not
require adding another learned embedding and unembedding matrix.  Resolution is
a property of the coefficient document, not a request to enlarge the model.

## Resolution-extensible projection contract

The coefficient-native Morton-chunk data path already separates vector width
from document length.  It will be configured so every detail scale uses the
same coefficient-cell count per row.  For a fixed channel grammar, every
detail row therefore has the same vector width; the approximation row type may
retain its own width because it has one orientation rather than three.

The encoder and decoder projection banks are tied by semantic row type:

```
all approximation rows -- one approximation affine map --> residual rows
all detail rows        -- one detail affine map        --> residual rows

residual rows -- the same two algebraically dual output maps --> coefficient rows
```

Rows from every live scale in a type are concatenated before the projection.
One matrix is streamed once for all detail scales, and outputs are returned to
their existing packed sequence indices.  Adding another detail scale changes
only the ragged row descriptors and the causal sequence.  It creates no new
parameter tensor and no scale-specific launch.  Scale and layout remain
literal document metadata plus ordinary Morton-causal sequence position; they
are not injected through a learned per-scale side channel.

This is a named projection-sharing ablation.  It is not silently substituted
for the accepted continuous SIT reference.  Its admission gates are exact
coefficient reconstruction typing, lower projection latency, and non-regressed
wallclock reconstruction descent.

## Why fixed chunks are not the final rate model

Fixed-width chunks remove parameter growth but a dense coefficient document can
still grow context in proportion to coefficient count.  The high-resolution
study deliberately makes that problem visible.  The intended rate mechanism
is learned support selection over the Morton coefficient tree:

- the ordinary encoder consumes the complete configured training prefix;
- the online epsilon/ZTP head predicts which successor tree sections contain
  coefficients significant at the sampled epsilon;
- later experiments can serialize only selected live sections plus explicit
  skip decisions;
- no dense support mask, dense destination matrix, or same-shape batch is
  materialized to represent absence.

Until learned support serialization clears its reconstruction gate, dense
Morton chunks remain the correctness reference and maximum context is an
explicit model configuration.  Prefix truncation is a bitrate decision, never
an instruction to reconstruct unseen target coefficients.

## Public high-resolution stress distribution

The third-party NDA corpus is out of scope for this bring-up.  Public generated
data will first cover 512x512 through 4096x4096 raster-equivalent layouts with
independent aspect ratios and ragged coefficient counts.

The dragon arm retains projected dragon-curve SDF geometry at higher lattice
resolutions.  It concentrates effectively unbounded contour detail in a narrow
frequency-bearing region instead of filling the image with indiscriminate
noise.

The rendered-text arm samples three independently named stress features, which
may be composed in one rendition:

1. sparse procedural text layouts over broad empty regions;
2. either dragon-SDF or rotated checkerboard backgrounds;
3. chromatic-aberration text, formed from subpixel channel-delayed glyph
   coverage with enough foreground/background contrast to remain visibly and
   OCR recoverably distinct in the source rendition.

The offline renderer is the only raster boundary.  It writes self-describing
Haar coefficient archives; trainers receive only `CoefficientBatch` documents
through the standard data module.  A build configuration owns resolution,
aspect ratio, shader probabilities, checkerboard frequencies and rotations,
glyph sizes, channel delays, and contrast.  None of those sampling axes enters
trainer or model source.

## Measurement agenda

Encoder performance is reported with compilation isolated from steady state.
The first comparisons are:

1. independent per-scale projection launches;
2. one tied approximation projection plus one tied detail projection;
3. tied projections using the selected SM120 exact-2:4 compressed bank;
4. the full encoder after removing repeated index packing and coefficient-type
   scatter traffic.

Projection results must state whether they measure only embeddings or the full
encoder.  Full-encoder reports include live coefficient rows/s, documents/s,
context-length distribution, attention/FFN/projection time, and achieved device
utilization.  The currently measured structured bank is expected to matter
more on Blackwell+ tensor cores: RTX 5090/SM120 gains 40--48% in projection
forward and 6--7% in publication-inclusive projection training, while H200/SM90
is approximately parity after construction-time algorithm search.

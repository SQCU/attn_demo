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

The source renderer is the only raster boundary. It runs on demand and returns
self-describing Haar coefficient documents through the standard data module;
it does not build or sample a coefficient archive. The text source samples
uniformly from the local TinyStories mirror and its variant rewrites before
rendering, just as the dragon source reproducibly evaluates a parametric
program. Source configuration owns resolution, aspect ratio, shader
probabilities, checkerboard frequencies and rotations, glyph sizes, channel
delays, and contrast. None of those sampling axes enters trainer or model
source.

The open-depth representation is not the fixed-depth dense Morton reference.
For each scale it stores only a scale-local physical Morton-brick ordinal, the
retained coefficient brick, one valid scalar count, one significance bit, and
a four-bit successor mask. Physical brick width is fixed across scales by the
model serialization, which makes `4r + {0,1,2,3}` the exact child addresses.
Every retained physical brick is exactly one content token. Approximation
bricks use one shared projection and every detail scale uses a second shared
projection; neither projection count nor row width grows with hierarchy depth.
Scale capacity remains a Python geometry integer. Absent rows have no value or
mask allocation, and absent-child supervision is enumerated
only beneath visited parents, so target work is at most four times the retained
event count rather than proportional to the finest address space. The generic
Haar analyzer holds a bounded raster tile, an `O(depth)` traversal stack, and
the retained `K` events. Procedural sources may additionally provide a
constant-region oracle, allowing an arbitrarily large empty subtree to be
collapsed without visiting its leaves.

## Ground-truth-support-gated resolution curriculum

The lazy mixed-resolution curriculum does not admit every available detail
scale at step zero. It begins with a configured number of complete scales and
samples ragged completed-scale counts only within that admitted prefix. Let
`D` be the candidate rows in the admitted scales, `G` the rows whose
ground-truth epsilon successor mask is nonempty, `S` the rows selected by the
private A route, `R` the route-prefix tokens, and `M` the semantic metadata
tokens. The admission statistic is

```
(D - S - R - M) / (D - G).
```

The next finer scale enters the sampler only after an EMA of this statistic
reaches the configured fraction, presently `0.5`. The denominator is the input
corpus's measured sparsity opportunity. It is not a compressed target and
supplies no router label or model feature. The gate therefore prevents a
hyperresolution tail from reaching the tokenizer before A can realize a
material fraction of the sparsity already present at the current frontier.
When a sampled frontier is ground-truth dense, its available sparsity is zero
and the condition is vacuously satisfied; it cannot deadlock the curriculum
before the sampler reaches a finer sparse scale. A batch containing no sample
at the frontier is not an observation and does not advance the EMA.

The same frontier now applies before procedural rendering. Each configured
shape derives its natural hierarchy from the largest spatial dimension and a
configured target coarsest dimension. Shapes requiring more scale groups than
the active frontier are absent from that draw, so a 4096x4096 program is not
evaluated merely to throw away its fine bands at step zero. After a shape is
admitted, completed-prefix sampling may still choose any shallower prefix for
that document. Total available depth and streamed completed depth are distinct
ragged quantities.

Curriculum accounting consumes those same integer capacities and event counts.
It does not materialize a candidate-row tensor to learn that a scale contains
`D` possible rows, and it does not create ground-truth masks over those rows.
Thus admitting a much deeper spatial address space changes geometry metadata
immediately but changes training storage only when the source actually emits
new epsilon-support events.

## Epsilon-tree distribution telemetry

The same coefficient-native successor law now measures the input and the
reconstruction at every optimizer step. Per image it records occupied-row
fraction, occupied-successor fraction, conditional live arity, deepest
occupied scale, and scale-local occupancy. Fixed histograms make the records
additive across ragged microbatches. Telemetry reports Jensen-Shannon
divergence, histogram Wasserstein distance, and scale-occupancy L1 between the
target and reconstructed distributions, both for the complete mixture and for
each source-owned opaque mixture name. Computing these statistics reuses
Morton patch rows and validity already present for the loss; it never exports
a raster or constructs a dense support plane.

Semantic field metadata and route topology are reported separately. A field
descriptor serializes a fixed graph plus arrays indexed by scale, so its token
length is `O(scale_count) = O(log tree_node_count)` for a dyadic hierarchy. An
exact arbitrary occupied topology cannot in general have an
`O(log tree_node_count)` code: its information content can be linear in its
occupied nodes. The ZTP route RVQ therefore remains an entropy-bearing sparse
program. Every training record now reports dense context rows, selected
coefficient rows, semantic metadata tokens, route-program tokens, net sequence
reduction, and route tokens per removed row. A sparse route has succeeded only
when the reported net sequence reduction is positive; metadata and route
prefixes cannot hide as uncharged overhead.

The named six-scale curriculum run uses a 64-coordinate metadata descriptor.
Its longest canonical graph row occupies 60 integers, so the document's five
logical rows remain five physical RVQ rows instead of ten width-16 chunks.
The former tokenizer forced two random learned atoms onto every row. Random
nonzero atom coordinates turned the descriptor's zero padding into nonzero
exact residuals; the literal fallback then paid a coordinate varint and signed
value varint for nearly every artificial residual. The resulting 739 tokens
were initialization pollution, not the metadata entropy or a sensible RVQ
expectation.

The named run now seeds the first-stage vocabulary with the unique canonical
rows from its initial prepared pack and zeros all remaining atoms. For every
subsequent row it evaluates zero through two learned stages and emits the
shortest exact stream. A stage therefore cannot increase public sequence
length merely to receive a fit gradient. On 32 held-out TinyStories metadata
documents at the initial two-scale cap, this changes the observed mean from
roughly 739 tokens to 23.53 tokens per image, with a 22--29 range: more than a
31x reduction. After admitting all six scales, the same seeded vocabulary
averages 26.03 tokens with a 22--36 range, still a 28.4x reduction. Every
measured row chooses exactly one stage. The common exact-residual-free case
costs 22 tokens per image, or 3.67 tokens per scale. Telemetry separately
reports fixed framing, selected stage tokens, and exact residual tokens.

That semantic-header measurement is separate from the epsilon-tree route. The
first route codec grouped sixteen live-node records and consequently paid RVQ
stage tokens per group. Group count still grew with the topology, so calling
that stream an image-level RVQ was misleading even when it beat a literal
tree walk.

The curriculum run now names a `document_global` route ablation. Each of its
six 256-way RVQ IDs selects a 64-dimensional latent, not a scale or a node
record. The decoder projects each selected latent against binary Morton-
ordinal features to synthesize four successor-mask logits at every candidate
row, then adds the six residual fields and thresholds once. Thus the ordinary
route prefix is six tokens for a two-scale, six-scale, or future high-resolution
image. Six 8-bit choices address a compositional 48-bit latent code space;
scale count is not part of the sequence-length equation.

Lossless transport still has an information-theoretic escape hatch. Any row
where the projected field differs from the sampled ZTP field emits one token
containing its Morton gap and four-bit XOR innovation. Route length is therefore

```
6 + exact_projection_exception_rows,
```

not six times the number of scales and not proportional to occupied nodes when
the learned whole-image projection fits. The intended trained regime is zero
to two innovations, hence six to eight route tokens per image. That is a
measured target rather than an assumption: A and B telemetry now splits the
fixed RVQ stage tokens from exact residual tokens. At initialization the sparse
zero-biased projection costs six tokens plus actual live-row innovations; it
does not serialize random padding or every candidate row. The projection's
parameter count is independent of image node count, and the named run's
20-bit Morton features cover 1,048,576 row ordinals without enlarging its six-
token vocabulary.

## Concrete 16K call admission

The open-depth implementation has a durable resource evaluator at
`tools/eval_sit_sparse_multilod_16k.py`. Its inductive document declares a
16,384 by 16,384 RGB field, a 16 by 16 coarsest plane, ten Haar levels, and
sixteen coefficient cells per physical brick. The corresponding dense
geometry contains 5,592,416 possible brick addresses. That number is never a
tensor dimension.

The retained event profile used by the evaluator is

```
(16, 16, 64, 256, 512, 512, 256, 128, 64, 32, 16),
```

or `K = 1,872`. On one ws-1 accelerator, committed revision `0a4ca69`
completed both encoder/decoder inference and a full backward pass. The
attention document contained 1,872 content rows plus 37 semantic metadata
rows, hence 1,909 rows. The separate whole-document route used six learned
IDs. At the zero-exception training limit, public transport is therefore

```
K + semantic metadata + route IDs = 1,872 + 37 + 6 = 1,915 tokens.
```

The largest materialized coefficient-event axis was 512, not 5,592,416.
Peak CUDA allocation was 297,180,672 bytes for inference and 1,092,748,800
bytes for the backward call. The sparse-zero route initialization predicted
74.57 percent of this deliberately simple tree's masks and required 476 exact
exception records. That initialization statistic is not a trained sparsity
claim; the route loss trains those exception records toward zero while exact
records preserve the source tree during training.

Normalization is also counted transport. Each scale's reciprocal RMS is
log2-quantized into ordinary semantic-metadata rows, together with the root
brick capacity. Synthesis reconstructs these values by decoding the public
metadata IDs. No floating scale statistics, root capacities, scale-local
validity masks, or dense geometry cross the public encoder/decoder boundary as
an uncounted side channel.

This evaluator establishes call representability for a ground-truth sparse
16K tree. It intentionally does not estimate the natural-image distribution
of `K`, claim that every 16K image fits 2,048 rows, or validate renderer and
curriculum throughput. Those are separate data-mixture and training
measurements.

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

## SM120 encoder receipts, 2026-08-05

All timings below isolate data preparation, compilation, and the first call
from CUDA-graph steady state.  Each document contains a complete 1,408-row
coefficient prefix in the uniform-64 comparison.  Literal metadata
tokenization is reported separately rather than hidden inside the transformer
number.

The first optimization series retained the existing 1,472-row documents:

| implementation | documents | encoder ms | images/s | coefficient rows/s |
| --- | ---: | ---: | ---: | ---: |
| prepared metadata reference | 16 | 25.497 | 627.5 | 923,718 |
| one projection scatter | 16 | 24.605 | 650.3 | 957,209 |
| fused typed scatters | 16 | 23.813 | 671.9 | 988,255 |

The uniform-64 projection comparison then held the 1,408-row document geometry
fixed:

| implementation | documents | encoder ms | images/s | coefficient rows/s |
| --- | ---: | ---: | ---: | ---: |
| independent scale maps | 16 | 22.138 | 722.7 | 1,017,629 |
| prepared causal layout | 16 | 22.091 | 724.3 | 1,019,760 |
| disjoint direct row copies | 16 | 17.245 | 927.8 | 1,306,360 |

The last change is algebraically exact.  Approximation and detail indices form
disjoint partitions, so allocating zero tensors and using atomic
`index_add` was unnecessary.  Direct `index_copy` removes those atomics and
their zero-fill traffic.  The final microbatch sweep reaches 894.3, 927.8, and
891.2 images/s at 8, 16, and 32 documents respectively.  Microbatch 16 is the
current fastest measured encoder point.  Its separately measured literal
metadata tokenizer costs 1.303 ms, so the complete tokenizer-plus-encoder path
is about 862.7 images/s without overlapping the two operations.

The scale-tied projection bank removes 590,848 scale-specific encoder
parameters, but the generic implementation measured 707.0 images/s versus
722.7 for independent projections.  It therefore remains the open-resolution
parameterization ablation, not a claimed latency win.  Its next optimization
is a single grouped typed projection body rather than concatenation plus
generic GEMMs.

The generated public stress viewer is written to
`figures/training_evidence/high_resolution_spectral_stress`.  Across its first
12 documents, exact nonzero coefficient fractions range from 0.64% to 20.58%.
At epsilon 0.05 they range from 0.51% to 15.48%.  The 4096x4096 example contains
50,331,648 coefficient scalars while only 2.23% are exactly live.  These are
the intended conditions for learning sparse Morton-tree serialization: image
resolution can grow dramatically without requiring either a scale-specific
matrix or a dense token for every absent coefficient region.

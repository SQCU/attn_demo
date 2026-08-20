# Gauged space-time coefficient trees

The temporal notes already fix two constructions: the shared-carrier
finite-difference codec of `docs/temporal-coefficient-path-codec.md` and the
transport-plus-innovation factorization of
`docs/temporal-sparsity-and-basis-limits.md`.  This note identifies them as
one transform family.  A delta frame is the temporal Haar detail of a
two-child time tree under the identity gauge.  Motion compensation is the
same analysis under a nontrivial gauge carried by the parent-to-child
transition map.  The carrier, critical field, estimator, RVQ representation,
rejection sampler, and reconstruction functional are shared with the still
codec; only operands grow.

## The problem transformation

A dense sequence model of an image time series poses an unanswerable
question: which of the many query/key pairs across densely materialized
frames need to interact.  No ground truth for that interaction structure
exists, so model selection degrades into unbounded comparison of
architectures against downstream scores.

The still codec avoided the spatial version of that question by
construction.  The coefficient tree defines exact sparse ground-truth
supports; the continuous critical field is a computable statistic of each
document; the field objective is a proper score against that statistic; and
reconstruction is an ordinary prediction task on a defined support.

The gauged space-time tree performs the same transformation for time:

1. Given a gauge, the twisted temporal coefficients are exact and computable
   from source frames at preparation time.
2. Their critical field is again a document statistic with a proper
   objective.
3. Which rows exist, which ancestors each row depends on, and what the
   decoder must emit are derived from the product poset and transmitted
   operands, not learned from a dense cross-frame product.

The remaining learned problems are the two well-posed ones the repository
already optimizes: fit a defined field law, and predict coefficient values
on its support.  Ill-posed interaction discovery is replaced by posed
distribution matching plus prediction, while the task remains
predict-the-thing throughout.

## One product poset

Time is a two-child refinement tree over the sampled knot sequence; space
remains the four-child Morton tree.  A row address is the pair of a spatial
cell and a temporal cell, ordered by joint refinement.  Ancestor closure,
deletion-only sampling, and grow-and-replay semantics carry over unchanged
because they are properties of the refinement order, not of the spatial
case.

Sampled knots are not dyadically spaced.  The temporal tree is built over
the knot sequence itself, and exact signed presentation-time gaps are
transmitted operands.  Frame ordinal remains provenance, not the time
coordinate.

Coarse-to-fine causal serialization is a choice of linear extension of the
product order.  Any extension in which every ancestor precedes its
descendants preserves the causal-computability induction of
`docs/continuous-epsilon-ztc-field.md`.

## The gauge is a transition-map operand

Untwisted temporal Haar analysis of one temporal cell produces the average
and difference of its two half-span fields: keyframe plus delta frame.  The
existing additive baseline is therefore this transform under the identity
gauge.

The gauged analysis inserts a warp into the lifting predict step: the
parent half-span field is transported along the gauge before the difference
is taken, so the temporal detail becomes the motion-compensated residual.
The audio analogue replaces motion with chirp rate and is otherwise the
identical construction on a two-child time tree.

Lifting supplies the load-bearing guarantee: any predictor placed inside a
lifting step preserves exact invertibility, including non-invertible warps,
because synthesis applies the warp rather than inverting it.  A wrong gauge
cannot break reconstruction; it fails only by leaving temporal detail
energy large.  Occlusion, disocclusion, and novel texture land in detail
coefficients as explicit innovation.  There is no correction stream, and
truncation by deletion keeps its exact meaning because the twisted
transform remains a basis, not a redundant frame.

## Critical field over the product poset

Define the temporal critical field exactly as the spatial one: the log
ratio of maximum descendant compensated-residual magnitude to document RMS,
evaluated on temporal edges.  It is monotone along refinement by
construction, so epsilon superlevel supports are ancestor-closed without
any new mechanism.

Consequences that previously required special vocabulary are structural:

- A held cel gives near-zero compensated residual over its whole span, so
  the temporal subtree is rejected at almost every epsilon: holds cost no
  rows.
- A cut concentrates residual energy in the finest temporal cell containing
  it, so the epsilon support localizes the cut: no event vocabulary is
  introduced.
- Terse paths appear as few retained temporal cells, exactly as sparse
  images appear as few retained spatial rows.

A and B apply the unchanged continuous estimator, RVQ representation, and
external rejection sampler to the product carrier.  No temporal mask type,
motion module, or second estimator exists.

## Coarse motion precedes fine imagery

The chosen linear extension serializes each document as geometry and
temporal header operands, gauge program rows for coarse temporal cells,
field program rows, then content rows in joint coarse-to-fine order.  Every
compensated residual is preceded in sequence by the gauge operand that
compensates it, so header-first causality is preserved.  Motion refinement
obeys ancestor closure: a temporal cell's gauge may refine only where its
parent span was retained.

This ordering makes coarse motion the earliest transmitted description of a
sequence, ahead of fine image detail, without a loss term requesting that
priority.

## Gauge quality is measurable without the autoencoder

For ground-truth coefficients, the merit of a gauge is the temporal detail
energy remaining after compensation.  The autoencoder-free decomposition
mirrors the truncation experiment of
`docs/graphic-animation-epsilon-ztc-benchmark.md`:

```text
identity-gauge residual energy   (finite-difference floor)
oracle-gauge residual energy     (known program, synthetic controls)
estimated-gauge residual energy
gauge regret = estimated - oracle
```

All quantities are computed by exact analysis and deletion; the decoder is
never called.  Residual energy versus gauge program length is a
rate-distortion-style curve available before any value model exists.

## Variable-rate representation precedes quantization

Rate per temporal cell is retained rows under the epsilon and
admitted-depth operands, with exact deletion semantics, before any
quantizer.  The existing scale-admission curriculum extends to the temporal
axis: admitting temporal depth is a frame-rate curriculum, and sampling
admitted temporal depth is prefix dropout over time.  The dense-limit
anchor extends accordingly: temporal depth zero with no gauge rows is the
still codec exactly, and the identity gauge at depth one is the additive
baseline exactly.

Document-level FSQ/RVQ of content latents remains a later, stalk-level
experiment as specified in
`docs/universal-decoder-and-latent-program-rate.md`.  Structure-aware
truncation lives in the refinement order; quantization never competes with
it.

## Tree discipline

Each temporal cell has one parent, and every compensation source is that
unique parent span.  Chain prediction from the previous frame and
multi-parent prediction are excluded: they create multiple derivation paths
for one row, and consistency between paths then requires correction
transport, drift control, or a second codec.  On a tree, every locally
consistent assignment globalizes; that property is what the existing
no-correction-transport rules already rely on, and the temporal extension
keeps it by construction.

## Equivalence and acceptance

1. Temporal depth zero executes the still codec exactly: losses, outputs,
   and throughput distribution.
2. The identity gauge at depth one reproduces the additive
   finite-difference baseline exactly.
3. Exact analysis followed by inverse lifting reproduces ground-truth
   endpoint frames bit-exactly before any learned component is evaluated.
4. Synthetic controls with known gauges (translations, bounces, affine
   glyphs, particles, cuts, holds, IID noise) report the residual-energy
   decomposition above.
5. Estimated gauges enter only as named ablations under the architecture
   admission gate, compared against the identity-gauge reference at matched
   conditions.

The execution mapping onto the existing sparse multi-LOD implementation is
specified in `docs/gauged-temporal-execution-entailment.md`.

The modality-generic schema generalizing this construction is specified
in `docs/refinement-poset-codec-schema.md`.

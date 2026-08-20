# Refinement-poset codec schema

The still-image codec, the gauged space-time extension of
`docs/gauged-spacetime-coefficient-trees.md`, and the chirp-gauged audio
construction are instances of one schema.  This note fixes that schema so
that a new domain is covered by configuration and per-modality boundary
modules, never by duplicated functional machinery.  The shared machine is
written once; an instance supplies five operands.

## The five instance operands

1. **Axis trees.**  A finite product of per-axis refinement trees with
   constant arity.  Space is two interleaved binary axes presented as the
   four-child Morton tree; time is one binary tree over the sampled knot
   sequence.  Ancestor closure, deletion-only sampling, and
   grow-and-replay are properties of the product order and transfer to
   every instance unchanged.
2. **Gauge vocabulary per axis.**  Transition-map operands twisting the
   lifting predict step: identity always; dyadic address transforms;
   motion on temporal edges of image axes; chirp on audio time axes.
   Gauges are transmitted as charged causal prefix tokens and consumed
   through group-flat position planes, per
   `docs/gauged-temporal-execution-entailment.md`.  Lifting preserves
   exact invertibility under any gauge, so a wrong gauge costs detail
   energy, never reconstruction.
3. **Stalk.**  Physical brick width, channel count, and the per-cell
   normalization metric.  The stalk metric is a declared operand: epsilon,
   the critical field, and every energy-weighted measurement are relative
   to it.
4. **Filtration.**  One schema-wide definition: the log ratio of maximum
   twisted descendant magnitude to document RMS, per axis edge.  Monotone
   along refinement by construction, so epsilon superlevel supports are
   ancestor-closed in every instance without a new mechanism.
5. **Linear extension.**  Serialization in descending rent order, where
   rent is resolved domain decisions per token: headers, gauge rows
   coarse-first, field program rows, then content rows in joint
   coarse-to-fine order.

## Shared machinery, never duplicated

- The causal backbone, projections, and workspaces: unchanged across
  instances.
- `EpsilonZTCFieldEstimator`, the RVQ field representation, and the
  external rejection sampler: successor span widths become the per-axis
  arity vector, kept separate per axis; the edge and document-rate laws
  are already higher-order function objects and accept arity as an
  operand, not a code path.
- Counted carriers and offset tables: axis-typed int64 address words;
  document/scale offset tables gain one dimension per axis.
- Prefix composition: an ordered span list per document, already
  composable; instances add spans, not packers.
- The coefficient reconstruction functional and field objectives: keyed
  address joins are axis-generic; zero targets by deletion and excess-row
  energy transfer unchanged.
- Public route elaboration: frontier waves gain per-axis child
  dimensions; depth remains a device predicate on every axis.
- Terminal export: inverse lifting streamed per modality producer.

## Instances on equal terms

```text
instance                    poset                          gauges
static image                4-tree                         identity
image time series           4-tree x 2-tree(t)             motion
audio time series           2-tree(t)                      chirp
synchronized audio+video    (4-tree x 2-tree(t)) glued     motion; chirp
                            with 2-tree(t) on shared t
still image + audio track   4-tree and 2-tree(t) sharing   identity; chirp
                            only the document root
```

Each instance beyond the first adds only its boundary modules: a source
producer, a gauge span, and where needed one warp-join key transform.
Synchronized multi-modal instances add nothing beyond their components.

## Multi-modal gluing

A multi-modal document is the disjoint union of per-modality posets
sharing the document root and, where synchronized, the temporal tree
coordinates.  There are no cross-modal refinement edges: the union remains
a forest, every locally consistent assignment still globalizes, and no
correction transport can arise from modality composition.

Cross-modal coupling is in-sequence only.  All modalities' header, gauge,
field, and content rows share one causal sequence, so attention may
condition either modality's field or values on the other's earlier rows
with no new mechanism, no cross-modal estimator, and no fusion module.
Serialization interleaves modalities by rent: coarse rows of every
modality precede fine rows of any.

## Embedding and unembedding extrapolation

The admitted inductive-bias boundary remains the encoder embedding and
decoder unembedding with respect to the model-owned serialization.  The
schema parameterizes exactly that boundary: one embedding projection and
one approximation/detail unembedding pair per brick signature (arity
vector, cells per brick, channel count), plus group-flat position planes
per axis.  Every other parameter is shared.  Adding a modality adds one
signature row and its projections; it never adds a backbone, estimator,
sampler, loss, or route variant.

`model.coefficient_serialization`, `model.tokens_per_scale`, and
`model.cells_per_patch` generalize to one per-modality signature table
under the same single authority.  Coefficient archives remain
self-describing and may establish compatibility, never override the
signature.

## Per-instance obligations

- a source-owned producer emitting twisted sparse coefficient documents,
  with bounded transient analysis confined to the source boundary;
- signature and gauge configuration only, per the sampling mandate: a new
  axis requires configuration and local dataset-module changes and
  nothing else;
- degenerate anchors: depth-zero and identity-gauge configurations must
  reproduce the containing instance exactly, as the still codec is
  reproduced inside the video instance;
- the autoencoder-free measurements: truncation floor and routing regret
  per axis, residual energy versus gauge program length, and the rent
  audit of resolved domain decisions per token class.

## The fractal control

Fractal boundaries defeat coefficient-count sparsity: retained rows scale
with the box dimension and subtree rejection rarely fires along the set.
They do not necessarily defeat description-length sparsity, because
self-similar support admits a short field program.  The fractal
distribution is frontloaded exactly to keep these claims separate: an
instance may pass its support-rent audit through the field program while
paying full coefficient rent, and both outcomes are measurements rather
than failures of the schema.

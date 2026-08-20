# Gauged temporal execution entailment

This note maps `docs/gauged-spacetime-coefficient-trees.md` onto the
existing sparse multi-LOD implementation.  It names the exact seams that
change and the structures that carry the new operands.  It authorizes
nothing by itself: every learned or structural addition beyond the
depth-zero identity remains a named ablation under the architecture
admission gate.

## Row key and successor law

`src.data.PackedSparseHaarCoefficients` row storage gains two int64 fields:
temporal scale and temporal-scale-local cell ordinal.  The spatial
four-child law is untouched.  Temporal refinement adds a separate two-wide
successor mask; the spatial and temporal masks are not merged into one
eight-wide product mask, so per-axis supervision and per-axis admission
gates remain independently measurable.  Negative successor supervision
stays bounded by (four spatial plus two temporal) times logical stored
rows.  Offsets become document/spatial-scale/temporal-scale tables, still
int64 tensor operands with no host loops and no coefficient-capacity masks.

## Geometry and time operands

`SparseMultiLODGeometryHeader` gains temporal words: knot count, admitted
temporal scale count, and the signed presentation-time gaps of the knot
sequence.  Exact gaps are serialized words for the estimator's header
projection, mirroring the existing geometry words; interval descriptors
also appear as causal prefix tokens per
`docs/temporal-coefficient-path-codec.md`.  Frame ordinal is never a model
operand.

## Gauge operand stream

The encoder and decoder sequence composition gains one literal prefix
span: per-temporal-cell gauge program rows between the metadata span and
the route span.  `pack_causal_route_prefix` and `prepend_metadata_prefix`
extend by one composed span with matched logical terminals on both encoder
and decoder sides (the two existing seams in
`src/dnn/modules/sparse_multilod_model.py`).  Storage is a counted
capacity-backed carrier with per-document offsets.  The identity gauge is
zero rows, which makes depth-zero equivalence a byte-level statement
rather than a special case.

## Source-owned twisted coefficient production

The data module owns gauge application.  Compensated temporal details are
computed at preparation time inside the configured coefficient producer.
Dyadic gauges (integer translations, axis flips, quarter turns, dyadic
rescale) transform Morton addresses arithmetically.  General warps may use
the already-sanctioned bounded transient raster tile inside the source
boundary and expose only sparse coefficient documents across the
data-module interface.  The model never warps rasters.  No dense frame
stack or per-frame rectangular batch axis exists; temporal examples remain
ragged concatenated documents under the existing pack rules.

## Warp join

One new keyed kernel joins parent-span rows to gauge-transported
addresses: a sibling of `sparse_route_latent_join` whose key transform is
the gauge.  For dyadic gauges the transform is integer Morton arithmetic;
general gauges are resolved to address maps at preparation time.  Work is
proportional to retained rows.  No coefficient-capacity mask and no dense
warp field is materialized.

## Estimator, routes, and public decoding

`EpsilonZTCFieldEstimator` is unchanged in type and role.  Its operand
gains temporal position terms in the counted position embedding, and its
field output gains the temporal successor span.
`sample_counted_epsilon_ztc_carrier` keeps its deletion-only law over the
product carrier: policy operations remove rows or successor edges and
cannot invent addresses on either axis.  Public decoding extends
`decode_counted_epsilon_ztc_public_route` frontier waves with a temporal
child dimension; depth remains a device predicate on both axes, never a
host loop or compilation key.

## Decoder queries and synthesis

B query rows carry spatial address, temporal cell, and the normalized
interval coordinate.  Synthesis replaces `sparse_integral` with inverse
lifting over the temporal tree: apply the transmitted gauge to the parent
span, add the decoded detail, as keyed segmented operations over emitted
rows.  Query times are evaluated from the root and absolute time, not by
recursive stepping.

The gauge consumption decision is resolved by the finite-dictionary
endgame.  The gauge is transmitted only as causal sequence tokens:
charged to the document, quantizable by the same RVQ machinery, and
truncatable by prefix dropout.  Once transmitted, the decoder consumes it
structurally by applying the in-context gauge to query position operands,
the same class of operation as rotary position application.  The
side-channel prohibition bans untransmitted numerical operands; it does
not ban structural consumption of transmitted symbols, and the geometry
header words already instantiate this rule: exact, charged as serialized
words, and consumed through a projection rather than attention.
Token-only consumption is rejected because it entangles pose with content
codes: a finite dictionary would then have to span the orbit of every
template under the transform group, which is the negation of dictionary
reuse.  Coordinate consumption keeps content codes pose-invariant and
reusable and keeps decoder transport a shallow resampling circuit.

Coordinate consumption carries one substrate requirement.  Attention can
synthesize context-programmed offset addressing only for transforms that
act linearly on the exposed positional coordinates, and softly even then;
the raw Morton ordinal linearizes none of the transform group, because
bit interleaving makes spatial translation a carry-propagating
permutation of the ordinal.  The counted position embedding therefore
exposes deinterleaved group-flat rotary planes: x and y at matched
frequencies, log scale, and the normalized interval coordinate.  On that
basis the transmitted gauge applies exactly and compositionally, and
residual transport outside the gauge vocabulary remains representable by
ordinary content-controlled attention on the same coordinates.
Deinterleaving is integer address arithmetic already used by the sparse
kernels; it introduces no raster, mask, or host loop.

## Losses

The coefficient reconstruction functional applies to twisted coefficients
unchanged, including zero targets by deletion and excess-row energy; the
`src/losses/sparse_coefficient_triton.py` semantics carry over.  Field
objectives apply per document over the product carrier.  There is no
motion loss: gauge quality is measured by the autoencoder-free
residual-energy decomposition, and unexplained energy is absorbed as
innovation detail.

## Exclusions

Not built, per the tree discipline and existing prohibitions: dense frame
stacks; a per-frame rectangular batch axis; chain prediction from the
previous frame; multi-parent compensation; a second decoder or temporal
estimator; a motion loss; dense warp masks; correction transport.

## Sequencing

1. Carrier and type extension with temporal depth zero: byte-identical
   still-codec behavior is the acceptance statement.
2. Identity gauge at depth one: exact reproduction of the additive
   finite-difference baseline.
3. Synthetic dyadic-gauge controls: exact analysis, inverse-lifting
   round trip, and the residual-energy decomposition, all decoder-free.
4. Estimated gauges and learned value models: named ablations under the
   admission gate against the identity-gauge reference at matched
   iso-FLOP or iso-wallclock conditions.

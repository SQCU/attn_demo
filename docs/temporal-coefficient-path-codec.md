# Temporal coefficient-path codec

The temporal task is an operand-level extension of the sparse still-image
codec.  It does not introduce a `TemporalEncoder`, a second decoder, or a new
coefficient loss.  A one-knot path with no increments executes the existing
still-image operation exactly.

The shared-carrier finite-difference construction below is the universal
alignment/control case, not a claim of optimal temporal description length.
Long translations and other coherent dynamics can have sparse spatial frames
but a large swept support tube.  The transport-plus-innovation representation
and its rate limits are specified in
`docs/temporal-sparsity-and-basis-limits.md`.
The finite-difference construction is also the identity-gauge case of a
lifted temporal wavelet family.  The motion-gauged generalization and its
product-poset carrier are specified in
`docs/gauged-spacetime-coefficient-trees.md`.

## What the data can identify

Let `C(t)` be an image represented as a sparse keyed coefficient field.  From
two observations at `t_i` and `t_j`, the identifiable target is the coefficient
increment

```text
Delta_C_ij = C(t_j) - C(t_i)
```

or its interval-average derivative

```text
V_ij = Delta_C_ij / (t_j - t_i).
```

It is not possible to identify the instantaneous derivative between two
noncontiguous observations without an additional path assumption or
intermediate observations.  The first implementation therefore defines the
ground-truth path to be piecewise linear between sampled knots.  Additional
held-out frames test that approximation rather than being smuggled into its
definition.

Animation cuts also matter.  The natural coefficient path is better regarded
as a vector-valued measure: smooth or held spans contribute an ordinary
velocity and cuts contribute jump increments.  Finite `Delta_C` represents
both.  Dividing a jump by a tiny `Delta_t` and calling it a smooth velocity does
not.

All times are presentation timestamps in seconds.  Frame ordinal is provenance,
not the time coordinate.

## One shared sparse coordinate space

Existing content latents are ragged and indexed by sparse coefficient-tree
rows.  Subtracting two independently routed latent arrays is meaningless: row
17 may name different coefficient blocks or may be absent from one endpoint.

For one sampled knot group `t_0 .. t_(k-1)`, construct the sparse support tube

```text
U = ancestor_closure(union_i support(C(t_i))).
```

`U` is a flat Morton-keyed carrier, not a dense mask.  Every endpoint is joined
onto `U`; missing coefficient rows have the ordinary zero target.  The same
externally supplied sparsity operand is used when encoding every root in the
group, so root content latents have identical address semantics:

```text
Z_i = encode(U, C(t_i)).content_latents
D_ij = (Z_j - Z_i) / (t_j - t_i).
```

This makes a delta embedding a literal tangent/secant in one shared latent
vector space.  It also gives an exact algebraic proof object for any three
knots encoded on the same `U`:

```text
(t_k - t_i) D_ik
  = (t_j - t_i) D_ij + (t_k - t_j) D_jk.
```

No learned cycle-consistency loss is required to manufacture this identity.
If it fails numerically, carrier alignment or the implementation is wrong.

The identity does not imply that literal subtraction is compact.  It is the
additive baseline against which a learned, composable transport operator must
demonstrate lower temporal rate at matched coefficient-path distortion.

The support tube need contain only the coefficient rows required by the sampled
temporal task.  It may be a ground-truth union, a budgeted union, or a route
sampled from the same epsilon/ZTC field operation.  Those are configuration
operands, not different model types.

## Decoding and integration

The temporal decoder consumes:

```text
base root encoding
zero or more delta embeddings
their signed Delta_t values
query time(s)
sparsity/rejection operands for the requested coefficient path
```

Time and interval descriptors are causal prefix tokens in the sequence.  They
are not numerical side channels injected into projections.

For the piecewise-constant derivative base case, the same decoder/unembedding
functional maps each delta embedding to sparse coefficient velocity rows:

```text
V_hat_i = decode(sparsity_i, D_i, Delta_t_i)
C_hat(t) = C_hat(t_0)
           + sparse_integral({V_hat_i, Delta_t_i}, t).
```

`sparse_integral` is a keyed segmented `axpy`/reduction over the union of rows
actually emitted by the decoder.  It does not allocate the coefficient
universe, a time-by-coefficient tensor, or a mask at any image resolution.
For a jump knot it adds the decoded increment directly.  Later path bases can
emit more than one velocity sample per interval without changing the carrier
or model interface.

At `k = 1`, the delta sequence is empty and the integral is zero.  Encode and
decode are then exactly the current still-image codec, including its A/B field
objectives, reconstruction functional, and sparsity operand.  This is the
mandatory equivalence test for the temporal extension.

## Epsilon/ZTC semantics in time

There are two ordinary coefficient documents:

- the base field `C(t_0)`; and
- each increment or average-derivative field `Delta_C`/`V`.

The same continuous epsilon/ZTC estimator module is applied to both.  Its
operand is still a Morton-ordered coefficient prefix and its output is still a
critical support field over successor embeddings.  The HOF rejection sampler
then converts a sampled field and budget operand into executed rows.  It does
not ask A or B to request data and it does not introduce a temporal mask type.

An RVQ program may describe support over a temporal coefficient tube, but the
program length is data conditional.  A held cel may need almost no increment
support; a cut or highly articulated motion may need substantially more.  No
fixed relationship between frame count, scale count, and route-token count is
assumed.

## Training task distribution

The data/task sampler independently chooses, from configuration:

- number of knots `k`;
- title/episode and starting timestamp;
- signed timestamp gaps, including noncontiguous observations;
- whether intermediate observations are exposed as knots or held out as path
  queries;
- coefficient-depth and row-budget operands;
- ground-truth versus A/B-sampled support; and
- RVQ prefix length/dropout.

It then emits one ragged batch containing still-image and path examples in
whatever proportions the configured sampling functions assign.  There is no
requirement that every NFE contain a hand-balanced mixture.

Training uses only existing proper tasks:

1. the ordinary coefficient reconstruction functional on base fields,
   derivative/increment fields, and integrated query fields; and
2. the ordinary continuous epsilon/ZTC field objectives on each coefficient
   document presented to A or B.

An observed frame used as an integration query supplies the authoritative
coefficient target.  For a query with no observed intermediate frame, the
piecewise-linear coefficient path supplies the explicitly declared surrogate
target.  No adversarial, cycle, optical-flow, or perceptual side objective is
implied.

## Evaluation

Evaluation samples entire held-out episodes and reports separately for
within-shot spans and cut-crossing spans:

- coefficient increment/velocity error by scale;
- integrated endpoint reconstruction error versus the still-image codec;
- held-intermediate-frame reconstruction versus temporal gap;
- accumulated drift versus integrated path duration;
- exact latent telescoping residual on shared carriers;
- path composition error after coefficient decoding;
- time-reversal error for signed intervals;
- epsilon/ZTC field NLL and energy-weighted missed support on increments;
- route churn, retained rows, support bits, and coefficient payload bits per
  second; and
- the strict colour, contour, covariance, and spatial-correlation battery on
  integrated frames.

The first acceptance condition is boring and strong: a one-knot temporal batch
must return the same losses, outputs, and throughput distribution as the
current still-image configuration.  The second is that two-knot coefficient
increments integrate to their exact ground-truth endpoint before asking the
autoencoder to compress them.  Only after those identities pass does learned
delta-code quality become a meaningful result.

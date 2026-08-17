# Unsupervised sparse delta-flow decoder

This note specifies how the ordinary causal decoder can learn a terse latent
update for multiple independently moving cels without optical-flow, layer, or
motion-parameter labels.  It applies before document-level latent FSQ/RVQ.  The
unquantized dense feature vectors over ragged sparse rows remain the control.

## The task, not a semantic cel decomposition

Suppose observed coefficient fields are

```text
C(t_0), C(t_1), ..., C(t_k)
```

and two flattened cels move in different directions.  The model is not required
to recover named objects or the author's layer graph.  It is required to encode
the observed path with few delta-latent rows and reconstruct coefficient fields
at sampled query times.  Any internal factorization with the same rate,
distortion, and generalization is acceptable.

The data module supplies only:

- sparse coefficient documents at presentation timestamps;
- actual `Delta_t` values;
- coefficient geometry/Morton coordinates;
- sampled coefficient-depth and latent-row budgets; and
- which observations are exposed to the encoder versus withheld as decoder
  queries.

No optical flow, segmentation, sprite identity, affine transform, or physics
label appears in the target.

## Root, delta program, and query rows

For interval `j`, the encoder emits a short unquantized delta program `d_j`.
The causal decoder evaluates a shared flow map

```text
P_theta(C_hat_j, d_j, u, q) -> coefficient value at address q,
u = (t - t_j) / (t_(j+1) - t_j).
```

Equivalently, its sparse update is

```text
Delta_C_hat_j(u, q)
    = P_theta(C_hat_j, d_j, u, q) - C_hat_j(q).
```

The next integrated root is

```text
C_hat_(j+1)(q) = P_theta(C_hat_j, d_j, 1, q).
```

For a query inside the interval,

```text
C_hat(t, q) = P_theta(C_hat_j, d_j, u, q).
```

This is the directly evaluated integral/flow map.  It avoids numerically
applying hundreds of tiny approximate Euler updates.  When the learned path is
smooth it is equivalent to integrating a latent/coefficient vector field; when
the interval contains a jump it represents the finite transition directly.

Multiple intervals compose by feeding the integrated endpoint root into the
next interval.  Random training tasks also restart directly from later observed
roots, so accumulated drift and one-step reconstruction are separately
measurable.

## One ordinary causal sequence

The decoder presentation is

```text
[root route/metadata prefix]
[root content-latent span]
[Delta_t_0, delta route RVQ_0, delta-latent span_0]
...
[Delta_t_j, delta route RVQ_j, delta-latent span_j]
[query time and Morton/scale output rows].
```

Everything is in the sequence dimension.  Time, support, and geometry are not
numeric values injected into QKV or output projections.  The same ordinary
causal self-attention and FFN parameters process root, delta, and query spans.

At a query time, output rows attend the root and every delta span whose program
is required to reach that time.  The query row supplies a Morton/scale address
and normalized interval coordinate.  It need not carry a transmitted 512-wide
content latent of its own.

This last point is the concrete decoder-boundary change.  The current still
codec joins B's output addresses to A-produced content latents one-for-one.
That is correct for the unquantized still-image control but couples public value
code length to output coefficient rows.  Delta-program decoding instead makes

```text
short transmitted root/delta program rows
    !=
potentially many decoder coefficient-query rows.
```

B's sampled route creates the sparse output query carrier.  The query rows are
ordinary device-resident coordinates in that carrier.  They attend the short
program prefix and are projected to coefficient values.  No dense coefficient
mask or alternative attention implementation is introduced.

This separates transmitted/context rate from output work.  A global
checkerboard may require many output coefficient queries even when its path
program is tiny.  A local moving cel may require few of both.

## How sparse updates integrate

For an explicitly additive update carrier, use the ancestor-closed union of
old and new support.  A coefficient removed from the old location receives a
negative update; one appearing at a new location receives a positive update.
The integrated field is a sparse keyed segmented sum:

```text
C_hat_next = sparse_keyed_sum(C_hat_previous, Delta_C_hat).
```

No row universe or dense validity mask is constructed.  The update route must
cover both cancellation and creation addresses.

The flow-map presentation can be more compact internally.  For a transform
`g_j(u)`, the decoder can learn

```text
P_theta(C_j, d_j, u) ~= T(g_j(u)) C_j + innovation_j(u)
```

and emit the requested new coefficients directly.  The additive update remains
the exact observable difference `P_theta(...) - C_j`; it need not force the
latent program itself to contain two boundary copies.

For two cels panning in opposite directions, attention may learn two local
transport components, a distributed motion basis, or another equivalent
factorization.  Sparse delta rows can cover the independently changing regions
while coarse delta rows communicate image-wide motion/context.  The evaluator
cares that the same short program reconstructs several query times, not whether
one hidden row can be named "cel one."

## Why reconstruction gradients can discover transport

One delta program is reused for several randomly sampled times inside its
interval.  It is therefore inefficient to encode only one endpoint appearance:
the decoder must explain a path.  Training samples different numbers of exposed
knots, withheld queries, time gaps, spatial depths, and delta-row budgets.

For every query, the existing coefficient reconstruction functional compares

```text
P_theta(C_hat_j, d_j, u, queried_addresses)
```

with the authoritative sparse coefficient document at that presentation time.
The gradient flows through output queries, the causal decoder, every used delta
span, and the delta encoder.  No additional motion loss is necessary.

The continuous epsilon/ZTC objectives remain proper independent tasks:

- A estimates support from the causally available input/delta embeddings;
- B estimates support of coefficient rows emitted at the queried time; and
- the sampled field/budget functional determines which rows are executed.

The route metadata prefix explicitly tells the decoder which support sample was
used.  A and B return fields; neither requests frames or controls the temporal
scheduler.

Unsupervised reconstruction alone would not prefer a terse program if the
encoder could transmit an unconstrained new frame.  The task therefore samples
a small delta-row budget and requires one code to serve multiple query times.
This is the pre-FSQ structural bottleneck.  It tests whether the network can use
nonlinear shared decoder weights and prior-frame side information before
testing finite latent bit rate.

## What the model can and cannot infer

If the observed fields determine a motion up to the training distribution, a
wide nonlinear decoder can learn the corresponding transform-to-Haar map.  A
short delta can then describe two independent cel pans even though many
coefficient values move.

If frames are separated by hours and a periodic pattern admits several winding
counts, the true path is not identifiable.  Reconstruction gradients can learn
a prior over plausible paths but cannot recover an unobserved winding number.
The code or observations must disambiguate it.  This is an information limit,
not a lack of nonlinear expressivity.

Likewise, disoccluded texture absent from every causal root cannot be obtained
from a transport program.  It appears as explicit innovation rows.  Hard cuts
produce a new root/jump.  These cases are measured rather than hidden by a
semantic scene prior.

## Training sampling functional

One temporal example is produced functionally as

```text
sample clip and timestamp window
sample exposed knot timestamps
sample withheld query timestamps
prepare sparse coefficient documents at all selected times
sample root/delta coefficient-depth budgets
sample root/delta latent-row budgets
sample GT/A/B route operands
pack root, delta programs, and queries into one causal document
evaluate ordinary coefficient and field objectives.
```

There is no required per-NFE mixture.  The probabilities of still-image,
single-delta, multi-delta, sparse-route, and ground-truth-route tasks are
configuration-supplied sampling functions.

The still-image limit is one root, no delta spans, and queries at the root time.
It must execute the current reconstruction and epsilon/ZTC functionals exactly.

## Pre-FSQ acceptance measurements

Before latent tokenization, report:

- materialized root and delta latent rows;
- affected ground-truth coefficient rows;
- ratio of affected coefficient rows to delta latent rows;
- reconstruction versus number of delta rows and exposed knots;
- held-query error versus temporal gap;
- direct root-to-query versus recursively integrated error;
- endpoint and path-composition drift;
- A/B field NLL and energy-weighted missed update support;
- decoder query rows and compute separately from transmitted latent rows; and
- latent covariance, repetition, intrinsic-rank estimates, and predictability
  conditioned on prior roots and time.

The last measurements define the target for the later document-level FSQ/RVQ
module.  A successful pre-FSQ result is a large and systematic gap between
coefficient/output-query rows and the number/intrinsic complexity of delta
latents, with stable held-time reconstruction.  The subsequent tokenizer must
turn that measured latent regularity into an actual finite short code without
changing the temporal task.


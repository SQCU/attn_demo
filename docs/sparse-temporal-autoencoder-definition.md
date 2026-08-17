# Sparse temporal autoencoder definition

## The object being defined

There is one production coefficient autoencoder.  Its semantic operations are

```text
encode(sparsity_operand, coefficient_document, causal_prefix)
    -> public_encoding

decode(sparsity_operand, public_encoding, coefficient_query)
    -> sparse_coefficient_document
```

Still images, sparsely executed still images, roots, finite increments, and
temporally queried paths are values supplied to these two functions.  They are
not different encoder/decoder classes.  In particular, this proposal does not
define `TemporalEncoder`, `TemporalDecoder`, `decode_learned`, a cel branch, a
motion head, or a cross-attention path.

The current `ContinuousSpectralImageTokenizer` remains the parameter owner.
The extension changes the values accepted by its sequence preparation and the
relationship between transmitted program rows and decoder query rows.  It does
not change the transformer block type.

## Semantic values versus physical storage

### Sparse coefficient document

A coefficient document is a finite, ancestor-closed set of visited rows keyed
by flat device tensors:

```text
(document id,
 scale,
 scale-local Morton brick ordinal,
 valid scalar count,
 coefficient brick,
 successor support)
```

Its logical row count is a device scalar.  The image has no required dense
raster extent in memory and no tensor with one entry per possible coefficient.
An image with a billion-pixel edge and 42 represented rows is still a 42-row
operand.

### Sparsity operand

The sparsity operand is a higher-order device operation, or the tensor operands
which fully select such an operation.  Conceptually it has the form

```text
sample_support(
    candidate_sparse_carrier,
    continuous_epsilon_ztc_field,
    epsilon,
    sample_weighting_function,
    row_budget,
    rng_state,
) -> retained_sparse_carrier.
```

It is never a materialized mask over the coefficient universe.  The
`sample_weighting_function` is the same kind of abstraction as a FlexAttention
`mask_mod`: callers supply behaviour, while the upstream device sampling ABI
owns parallel execution.  Adding more weighting operands does not change that
ABI or require a new sampling kernel signature.

The dense limit is the sparsity functional which retains every row in the
represented input carrier.  It does not enumerate every possible row of an
exabyte-sized image.  Therefore

```text
new_model(dense_over_represented_rows, x)
    == trusted_still_model(x)
```

is meaningful at every finite represented carrier size without constructing
an all-true tensor.

### Workspace

Capacity arenas, CUDA graphs, block masks, pinned transfer slots, and temporary
scan storage are physical execution resources.  They do not appear in the
mathematical function signature and may not select a task, loss, route source,
or temporal behaviour.  Their physical capacities bound one call; device
logical counts identify the values present in that call.

## Exact A and B definition

A and B are two evaluations of one field-estimator function:

```text
estimate_epsilon_ztc_field(causal_states, sparse_parent_coordinates)
    -> continuous critical-epsilon field
    -> variable-rate RVQ field program.
```

A receives shallow coefficient embeddings before the encoder backbone.  Its
sampled field determines which represented coefficient rows execute through
that backbone.  B receives the encoder output residual stream.  Its sampled
field determines which coefficient query rows execute through the decoder.

Neither estimator requests a descendant, a scale, a frame, or an allocation.
Each returns values.  The external sparsity functional consumes those values
and produces a retained carrier.  A and B share estimator parameters only when
configured to do so, but they always share the estimator implementation,
field/RVQ types, sampler, and probability semantics.

For every training example, direct ground truth remains available:

```text
A target = critical field of the pre-A coefficient document
B target = critical field of the coefficient document represented at the
           queried decoder time after the sampled A context is fixed
```

Sampling a route changes execution and coefficient-value target addresses; it
does not replace either proper field objective with reconstruction credit or a
policy-gradient surrogate.

## One causal sequence grammar

The sequence is a concatenation of ordinary causal spans:

```text
still:
    [root metadata and A-field program]
    [retained root coefficient embeddings]
    [B-field program]
    [root-time coefficient queries]

temporal:
    [root metadata and A-field program]
    [retained root coefficient embeddings]
    [signed Delta_t_0]
    [delta A-field program_0]
    [retained delta coefficient embeddings_0]
    ...
    [query time]
    [query B-field program]
    [queried Morton coefficient rows]
```

Metadata, time, and field programs occupy the sequence dimension before the
content/query spans they describe.  They are not additive projection biases or
side channels.  Every span is processed by the same causal self-attention,
normalization, projection, and FFN modules.

Morton coordinates provide parallel addresses and causal order.  They do not
imply autoregressive traversal through scales or neighbouring coefficients.
All represented rows of one frontier are embedded and transformed in parallel.

## Temporal data value

One ragged path document contains flat tensor operands for:

```text
path document offsets
knot offsets by path
presentation timestamps by knot
span kind by knot: root, finite increment, or jump
sparse coefficient carrier offsets by knot
coefficient rows and Morton keys
exposed-knot and held-query sampling operands
```

There is no Python object per frame, no stacked equal-shape frame tensor, and no
time-by-coefficient mask.  Different paths and knots may contain different row
counts and coefficient depths inside one NFE.

For observed endpoints `C_i` and `C_j`, the exact additive control is built on
the ancestor-closed keyed union:

```text
U_ij       = ancestor_closure(support(C_i) union support(C_j))
Delta_C_ij = sparse_keyed_subtract(U_ij, C_j, C_i)
```

Missing rows have the ordinary zero coefficient value.  The corresponding
aligned latent control is

```text
Z_i  = encode(sparsity, C_i on U_ij, prefix_i)
Z_j  = encode(sparsity, C_j on U_ij, prefix_j)
D_ij = (Z_j - Z_i) / (t_j - t_i).
```

This literal secant is a diagnostic and an unquantized rate point.  The learned
delta program may be much shorter, but it must beat this observable control at
matched coefficient-path distortion.

## Decoder flow and query ABI

For interval `j`, the shared decoder evaluates

```text
P_theta(root_and_prior_path, delta_program_j, normalized_time_u, Morton_q)
    -> coefficient value at q.
```

The endpoint and intermediate queries are

```text
C_hat(t_(j+1), q) = P_theta(..., u=1, q)
C_hat(t, q)       = P_theta(..., u, q).
```

The decoder evaluates the integrated flow directly.  It does not recursively
apply hundreds of approximate small steps.  Multiple intervals compose by
placing prior delta spans in the causal prefix and using an integrated endpoint
as the next root when recursive evaluation is explicitly requested.

The essential public-rate change is

```text
number of transmitted root/delta program rows
    independent of
number of sparse coefficient query rows emitted by B's route.
```

The current still control joins one A-produced content latent to one B output
address.  Temporal program decoding removes that one-to-one requirement:
device-resident query rows carry a Morton/scale/time address and attend the
short transmitted program prefix.  This is ordinary causal self-attention, not
cross-attention.  A small motion program may consequently generate many
changed coefficients without retransmitting one latent for each output row.

Output work remains real.  A procedural full-field checkerboard may have a tiny
program and many genuinely nonzero output coefficients.  If the consumer asks
for all coefficients, the decoder must stream all of them even though the
transmitted code is short.

## Required change to the current counted decoder ABI

The current still implementation gives `SparseMultiLODEncoding.content_latents`
two meanings at once: they are the transmitted content program and, after the
A-to-B address join, one latent is aligned to each B-selected output row.  Its
decoder consequently has one counted terminal for both the latent carrier and
the coefficient-query carrier.  That coincidence is a still-image control, not
the public type of an autoencoder code.

The shared decoder operation must instead receive three independently counted
flat carriers:

```text
decode(
    sparsity_operand,
    public_encoding = metadata + route program + content program,
    coefficient_query = time + sparse Morton addresses,
) -> values aligned to coefficient_query
```

The physical sequence construction is

```text
[metadata and route literals]
[program latents]
[time/query literals]
[Morton coefficient-query embeddings]
```

and therefore carries distinct device terminals and position maps for program
rows and query rows.  The existing decoder backbone runs once over their
concatenation.  Only query positions are gathered for coefficient unembedding.
Program rows and query rows are neither copied nor joined one-to-one.

For the still control, the supplied operands may name the same finite row set
for program and query geometry.  This recovers the present row-aligned case as
a value of the general function; it does not select a separate decoder method.
For a temporal delta program, a short program carrier may govern a much larger
query carrier.  In either case B returns its ordinary continuous field, and the
external sparsity functional filters the candidate query carrier before the
decoder NFE.  B still does not allocate or request query rows.

Concretely, the present `_decode_backbone` boundary must stop deriving its
output positions from the extent of `content_latents`.  Its inputs become:

```text
program_latents, program_document_offsets, program_terminal
query_document_ids, query_scale_ids, query_ordinals, query_times,
query_document_offsets, query_terminal
```

All are tensor operands or device scalars.  The output projection and
coefficient target join consume the query addresses and `query_terminal`.
Workspace capacity remains a caller-owned physical bound over the composed
sequence and never becomes either terminal.

## Training task functional

The dataset/task sampler draws, according to configuration-supplied probability
functions:

```text
media/path identity and timestamp window
exposed knot count and timestamps
held coefficient-query timestamps
coefficient depth and represented-row budgets
delta-program row budgets
ground-truth, A-sampled, or B-sampled sparsity operands
epsilon and route weighting operands
RVQ prefix length/dropout
```

These are probabilities over examples.  They do not require a prescribed
mixture inside every NFE.  The prepared values are concatenated into one
ragged causal batch and passed through one encoder/decoder NFE.

Only established objectives are evaluated:

1. the ordinary support-preserving coefficient reconstruction functional on
   the coefficient query rows;
2. the ordinary continuous epsilon/ZTC field objectives for A and B; and
3. the established RVQ field-program fit objective.

An observed held frame supplies the exact reconstruction target at its PTS.  A
declared piecewise-linear coefficient path may supply a surrogate at a time for
which no observed frame exists, but that surrogate is reported separately.
There is no slot, flow, segmentation, cycle, adversarial, perceptual, actor-
critic, or motion-classification objective.

The row budget is necessary for the pre-FSQ temporal experiment.  Without it,
the encoder can transmit an unconstrained new-frame latent field and no result
tests terse temporal factorization.  Budget sampling changes input/task data;
it does not add a model architecture.

## Exact still-image collapse

The collapsed temporal case is represented by

```text
one root knot
zero delta spans
zero temporal prefix tokens
root-time coefficient queries
the existing still-image sparsity operand.
```

No zero-valued time token is inserted.  Sequence packing, encoder, A/B field
objectives, decoder, and reconstruction loss then call the same existing
functionals with the same operands as the trusted still-image configuration.
This establishes

```text
temporal_codec(k=1, no deltas) == still_codec
```

as an end-to-end output/loss/throughput comparison, not as a separate reference
implementation maintained indefinitely.

## Implementation boundaries

The implementation extends four existing functional boundaries:

1. sparse data preparation authors aligned root/increment/query carriers and
   their flat timestamp/span operands;
2. causal sequence preparation places root, delta, time, route, and query spans
   into the existing packed attention geometry;
3. the existing codec `encode` and `decode` consume those operands without a
   temporal model branch; and
4. the existing reconstruction and field-loss functionals consume query-
   aligned outputs and targets.

The first milestone implements exact sparse union, subtraction, and integration
without changing the DNN.  The second admits delta spans while retaining the
one-row-per-latent control.  The third decouples transmitted program rows from
output query rows.  Only after held-time rate/distortion demonstrates useful
latent repetition does the document-level FSQ/RVQ latent-program ablation enter.

## Acceptance measurements

The temporal extension is ready for a learned run only when end-to-end evidence
shows:

- exact sparse coefficient endpoint integration for ground-truth increments;
- still-image collapse parity in values, established losses, and throughput;
- one shared A/B estimator and external sampler in still and temporal calls;
- improving A/B NLL on both root and increment fields;
- held-query error versus time gap and delta-program row budget;
- endpoint, interpolation, extrapolation, time-reversal, and composition error;
- coefficient error by spatial scale and temporal frequency;
- transmitted program rows/bits separated from decoder query rows/work;
- no tensor allocation proportional to dense raster pixels, coefficient
  universe, or time-by-coefficient extent; and
- one ragged NFE per configured batch, with no scale/frame serialization that
  restreams model weights.

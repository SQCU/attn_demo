# Scheduled sparse-codec task and data distributions

## The dense limit is the task anchor

The sparse codec is the dense codec when neither A nor B is sampled.  A and B
continue to fit their existing epsilon/ZTC objectives, but the coefficient
encoder and decoder execute the ground-truth coefficient presentation.  This
limit is not a separate trainer, model, loss, or batch kind.  It is one outcome
of the configured sampling distribution.

Retaining nonzero probability on shallow, unsampled configurations throughout
training makes task drift observable.  It does not require any prescribed
composition inside an NFE.  A physical batch is only a ragged concatenation of
independent samples.

## The sampling object

At training coordinate `t`, every sample identity draws a task/data tuple from
a configured probability law:

```
(source configuration, admitted scale depth, epsilon, use A, use B,
 RVQ sampling temperature, active RVQ prefix length) ~ p_t
```

The configuration gives endpoint weights and the data module linearly
interpolates them at `t`.  Normalizing those weights defines the PDF.  Changing
the weights changes only the relative density of samples with those
properties.  It never installs requirements such as one example of each kind
per batch.

The online scale-support curriculum controls the largest admitted scale depth.
The scheduled data PDF controls how probability is distributed over that
frontier and its shallower prefixes, while scheduled member masses control the
source-type law in the mixture's configured order.  The existing mixed
anchor/continuous epsilon sampler is likewise parameterized by the scheduled
anchor mass.  A new scale is admitted only after the existing corpus-sparsity
measurements pass their configured gate.  Thus total scale depth can grow while
expected retained coefficient rows remain constant or decrease.

## The sampler is a function, not a mask vocabulary

The policy boundary follows the same intensional representation used by
FlexAttention.  A dense attention mask is an extensional table containing one
answer for every query/key pair.  A `mask_mod` is the law which computes the
answer for the tile and indices currently being visited.  Keeping that law and
its captured tensor leaves visible to the compiler permits tile elimination,
partial evaluation, and fusion without allocating or streaming the Cartesian
product mask.

An epsilon/ZTC sample-weighting function has the identical status.  It is a
compiler-consumed object with two operations:

```text
edge_weight(field coordinate, RNG, captured operands) -> successor mask
document_rate(document, RNG, captured operands) -> retained-row budget
```

The shared CuTe traversal knows only these operation signatures.  It never
names epsilon weights, count bounds, schedules, or a fixed number of captured
operands.  A rate law capturing two device tensors and a learned law capturing
120 device tensors instantiate the same traversal without changing its source
or hardware ABI.  Concrete operand products are constructed by the codec's
configured function object, not expanded into trainer arguments.

This is also the useful lesson from Grassmann's treatment of functions: retain
the transformation as the object being composed rather than prematurely
replacing it with a collection of evaluated values.  The laws used here are
closed under the required composition because each transforms the same sparse
carrier/scheduling state into another valid state for the next law.  This is
not a wedge-product claim; it is the ordinary higher-order organization needed
to keep specialization at the leaves instead of multiplying whole programs.

The only materialized rate state is one scalar per document.  Public decoding
must carry that scalar across device-side frontier waves so one total budget is
not restarted at every scale.  This O(documents) state is categorically unlike
an O(tree domain) edge mask and never grows with virtual image extent.

The log-uniform count experiment draws a continuous integer count, not a
closed vocabulary of powers of two:

```text
u ~ Uniform(log2 minimum_count, log2 maximum_count)
total_count = round(2**u)
successor_budget = max(total_count - mandatory_root_rows, 0)
```

Thus equal logarithmic intervals receive equal probability mass while every
integer in the configured range remains possible.  Mandatory roots remain
present when their count exceeds a draw.  This law is selected only by
`sit_sparse_multilod_humansand_log_uniform_64_1024_10min.json`; historical
configurations retain their supplied-count law.

For a dyadic two-dimensional hierarchy, a newly admitted level has at most
four times as many spatial cells as its parent.  The candidate distribution
therefore keeps the per-document depth-continuation probability below `1/4`.
If `p` is that probability, the dense worst-case contribution of successively
deeper optional levels is proportional to `sum_d (4p)^d`, which is finite for
`p < 1/4`; actual ZTC sparsity reduces it further.  The probability rises over
training, so higher-depth documents become more common without turning a new
maximum depth into a requirement that every document occupy it.

## One mask defines execution and the coefficient task

For dense oracle coefficients `C` and a sampled epsilon/ZTC code `z`, let
`M_z` be the sparse tree selected by evaluating the decoded continuous field.
The coefficient-value target is not the unsampled dense image with missing
inputs.  It is the sampled sparse presentation itself:

```
C_z(q) = C(q), q in M_z
```

The existing coefficient reconstruction loss is evaluated on `C_z`.  An
over-retaining sample must transport the real values of the additional
coefficients.  A pruning sample does not ask FFN biases to hallucinate values
which its own input and metadata declare absent.  Whether pruning was correct
is already answered by the epsilon/ZTC field objective: B is supervised by the
ZTC of A's sampled coefficient presentation, and A is distilled from B.  When
A is not sampled, that presentation and B target reduce exactly to the corpus
ground-truth tree.

The implementation consequently uses the same counted route/address join for
decoder execution and reconstruction targets.  It must not reconstruct a
second target mask in the loss module, enumerate rejected coefficient space,
or add a new reconstruction objective.

## Learned RVQ sampling

The epsilon/ZTC RVQ codebooks are learned parameters.  Estimator-authored
routes sample indices from the learned residual score distribution at positive
configured temperature; evaluation and deployment do not substitute a greedy
A+B path.  There is no top-k filter, handcrafted plausibility predicate,
independent edge-noise process, or extra notion of coherent codes.  Lower
epsilon/ZTC estimation and RVQ fit error directly make samples lower-error.

## SoundStream-style prefix dropout

An RVQ program is an ordered sequence.  Training samples an active prefix
length `k` and reconstructs the field using only its first `k` indices.  The
prefix-length law is scheduled and parametric, with `k=1` and `k=2` remaining
ordinary outcomes.  The same field fit objective is applied to the truncated
program, so optimization makes early tokens carry the best coarse description
and later tokens refine its residual.

The storage carrier retains its configured maximum capacity, as every other
sparse arena does, but device offsets contain only the active prefix.  The
attention layout therefore receives exactly `k` logical route rows; dropout is
not implemented as zero-valued placeholder tokens.

This is description-length pressure at the data/task boundary, not a new
encoder architecture or a new loss.  Inactive suffix atoms contribute neither
to the public field nor to its fit.  The full-prefix configuration remains the
existing RVQ behavior.

### Why the ordered code learns the dataset's shortest useful descriptions

Let `z_1, ..., z_m` be the learned residual indices and let `D_k(x)` be the
ordinary field-fit distortion after decoding the first `k` indices for sample
`x`.  If the task sampler draws prefix length `K` with probabilities `pi_k`,
the RVQ term already being optimized is

```
R = E_x E_K[D_K(x)] = E_x sum_k pi_k D_k(x).
```

No auxiliary rate objective is required.  Whenever `pi_1` and `pi_2` are
positive, a parameter change which improves the one- or two-token
reconstruction without worsening the other sampled prefixes strictly improves
`R`.  Equivalently, writing each prefix distortion as its full-code distortion
plus successive residual improvements weights stage `j` by the survival mass
`P(K >= j)`.  Earlier stages therefore receive every gradient from every
longer prefix, while later stages receive only the examples on which they are
present.  This is precisely the ordered coarse-to-fine pressure wanted here.

The optimum is distribution-relative.  The first token minimizes expected
field error under the configured image/task law; later tokens spend capacity on
the residual cases that remain common under that same law.  Rare or
off-distribution fields can consequently require longer descriptions.  Given
enough stages and decoder capacity, however, the full-prefix endpoint remains
free to reproduce them: prefix dropout changes where useful information is
placed in the code, not the definition of exact full-rate reconstruction.

Positive-temperature sampling has full support over the learned residual
scores.  It therefore exercises nonmodal code sequences rather than allowing
an argmax path to monopolize training.  Combined with the finite scalar
indexing of every RVQ stage and per-stage usage entropy telemetry, this removes
codebook collapse as an excuse for replacing learned sampling with a
handwritten support prior.  The trainable route and field atoms remain the
representation; finite scalar codes are their discrete public coordinates.

## Required measurements

Training telemetry reports the sampling PDF coordinate, selected A/B rates,
scale-depth distribution, RVQ temperature, active-token count, sampled-prefix
field-fit error, and the already defined coefficient and field losses.
Evaluation retains the unsampled shallow dense limit alongside sampled A,
sampled B, and sampled A+B draws from the same configured distribution.

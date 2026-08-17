# Sparse codec training transaction

The sparse codec is the ordinary spectral autoencoder evaluated on a
function-valued sparsity operand.  Dense execution is the identity value of
that operand.  Sparse execution is not a different data task, reconstruction
functional, estimator, decoder, or trainer.

## Exact data flow

1. A source publishes an authoritative counted carrier of sparse coefficient
   blocks in coarse-to-fine, Morton-indexed order.
2. A applies the shared epsilon/ZTC field estimator to shallow coefficient
   embeddings.  It returns a continuous successor-support field; it does not
   request addresses, allocate a route, or control the loader.
3. The external task scheduler supplies epsilon, RNG, sampling enablement, RVQ
   rate, and a row-budget functional as ordinary device operands.
4. The shared rejection sampler consumes the field and those operands.  Its
   sampled mask is used by the shared counted-selection functional to derive
   both the encoder carrier and the coefficient-value target represented by
   that carrier.
5. B calls the same field-estimator and sampler operations on the encoder
   residual stream.  The difference from A is the provenance of supervision,
   not its forward interface or routing algorithm.
6. The sampled field program is transported as causal prefix tokens before
   the content embeddings.  It describes which portions of the coefficient
   tree are absent; it is not an injected numerical reconstruction value.
7. The decoder reconstructs exactly the coefficients selected by the sampled
   task operand.  The support-preserving reconstruction functional and the
   epsilon/ZTC field functional are the same functions used by the dense
   identity case.

## Capacity is not task authority

Physical carrier capacity is storage.  The device logical terminal is the
number of published rows.  Neither a performance profile nor a workspace
shape may become an implicit pruning threshold.  If a counted publication
does not fit, that training transaction is incomplete: it cannot update model
parameters, field-quality EMAs, the scale curriculum, or accepted-throughput
counters.  An outer caller may reschedule it with more storage; it may not
reinterpret overflow as a sampled mask.

This distinction is especially important for streaming images.  The static
allocation is proportional to the configured batch and streaming window, not
to a dense raster, dense coefficient tree, or per-document maximum padded
across the batch.  Deeper frontiers remain device operands and are handled by
the same scale-parallel scatter/gather operations.

## Scheduling authority

Sampling probabilities, epsilon distribution, coefficient budget distribution,
source distribution, admitted scale depth, and RVQ token dropout are selected
outside the estimator and model forward.  They may vary per sampled task/data
tuple.  No estimator head, renderer, capacity helper, trainer default, or
evaluator is allowed to substitute a second schedule.

The curriculum observes only complete accepted transactions.  In particular,
overflowed or nonfinite work cannot make estimator loss appear better, admit a
new scale, or change future sampling probabilities.

## Reporting contract

Training reports distinguish:

- presented images from images belonging to accepted optimizer updates;
- numerical finiteness from complete route publication;
- published row counts from required row capacity;
- zero loss on a present scale from an absent scale with zero target scalars;
- continuous-field NLL/location error from binary threshold accuracy or a
  token-perplexity interpretation.

The unqualified `images_per_second` value counts accepted complete optimizer
updates.  `presented_images_per_second` measures loader/model attempts.  An
incomplete or nonfinite transaction publishes no reconstruction, field, or
tree-distribution objective as scientific evidence; its status, required
capacity, and published counts remain available as diagnostics.

Evaluation uses the same codec, sparsity operands, estimator modules, and
reconstruction functionals.  Route-mode comparisons vary only those operands.
Representative image, histogram, covariance, error-covariance, spatial/SVG,
and scale-band evidence remains the dispositive reconstruction output.

## Performance consequence

The bandwidth budget depends on this composition.  One batch performs one
autoencoder NFE.  Morton indexing is parallel indexing, not a per-scale
autoregression.  A/B are field evaluations followed by device sampling and
counted compaction, not Python control-flow callbacks.  Compact HumanSand
activation tapes and whole-block replay reduce retained memory; they do not
authorize smaller semantic carriers.  A 500--1000+ image/s backend receipt is
meaningful only when the reported transaction is complete under these rules.

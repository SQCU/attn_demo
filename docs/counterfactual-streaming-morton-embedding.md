# Counterfactual: streaming Morton embedding with subtree early stop

## Status

Hypothetical feature request. Explicitly out of scope for the first A/B
epsilon-ZTP sparsity run.

The accepted A intervention projects every coefficient row, runs the shallow
epsilon-ZTP estimator on those embeddings, and compacts only the rows entering
the encoder backbone. Projecting all candidate rows is the ordinary prerequisite
for making that decision; it is not a defect or an unclaimed source of backbone
sparsity.

## Counterfactual feature

A future encoder could consume the coefficient serialization as a streaming
coarse-to-fine Morton traversal instead of first materializing every coefficient
embedding. At an interior subtree edge it would:

1. read enough coarse coefficient bytes and traversal state to embed the edge;
2. predict or measure the edge's epsilon-ZTP successor mask;
3. enqueue only live successors in canonical Morton order; and
4. never load, project, or materialize coefficient rows below a dead edge.

This would make embedding work itself proportional to the visited k-tree rather
than to the dense coefficient-row capacity. It is qualitatively different from
A: the current A route is a packed subsequence selected *after* ordinary dense
coefficient projection, whereas the counterfactual fuses parsing, tree traversal,
projection, and early termination.

## Why it is deferred

The implementation would require a specialized streaming kernel and a new
execution contract. The kernel would have to maintain a ragged per-document
Morton frontier, decode variable-width coefficient blocks, issue scale-specific
projection operations, and stop descendant reads without constructing a dense
support plane or a same-shape batch. It would also have to preserve exact
ordering and positions for the surviving rows and make its backward dataflow
well-defined for the visited subgraph.

Those concerns confound the first A/B question, which is whether sampled
epsilon-ZTP row selection reduces encoder and decoder backbone context while
retaining reconstruction quality. The first run therefore keeps coefficient
projection dense and varies only A and B.

## Admission conditions for a later experiment

This feature should return only after the ordinary A/B runs establish a useful
ground-truth retention regime. A later named ablation would need:

- the same model, data distribution, epsilon, and sampled route law as A;
- identical selected backbone rows and Morton positions to ordinary A;
- a measured reduction in coefficient reads and projection work;
- an end-to-end wall-clock speedup, not merely fewer nominal projection MACs;
- no dense subtree mask, padded document frontier, or alternate coefficient
  loader; and
- a separately reported cost for the streaming traversal and decision kernel.

Until those conditions are met, “embedding sparsity” means only this
counterfactual feature. The implemented A mechanism claims encoder-backbone
context sparsity, not sparse acquisition or sparse coefficient projection.

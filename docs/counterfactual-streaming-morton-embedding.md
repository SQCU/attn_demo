# Counterfactual: streaming Morton embedding with subtree early stop

## Status

Historical hypothetical feature request. The current counted sparse source and
routed projection path implements the important retained-row behavior without
turning raw byte decoding into a learned stopping kernel. What remains out of
scope is a codec that incrementally reads a serialized byte stream and decides
whether even to parse the next subtree edge.

## Counterfactual feature

A future encoder could consume raw coefficient bytes as a streaming
coarse-to-fine Morton traversal. At an interior subtree edge it would:

1. read enough coarse coefficient bytes and traversal state to embed the edge;
2. predict or measure the edge's epsilon-ZTP successor mask;
3. enqueue only live successors in canonical Morton order; and
4. never load, project, or materialize coefficient rows below a dead edge.

This would make parsing and embedding work proportional to the learned visited
k-tree even when the storage format itself is dense or only partially indexed.
The current implementation instead asks coefficient-native sources to publish
flat retained rows and performs projection only for routed rows. The
counterfactual goes further by fusing byte parsing, tree traversal, projection,
and learned early termination.

## Why it is deferred

The implementation would require a specialized streaming kernel and a new
execution contract. The kernel would have to maintain a ragged per-document
Morton frontier, decode variable-width coefficient blocks, issue scale-specific
projection operations, and stop descendant reads without constructing a dense
support plane or a same-shape batch. It would also have to preserve exact
ordering and positions for the surviving rows and make its backward dataflow
well-defined for the visited subgraph.

Those concerns are a different experiment from learning the shared
successor-mask law and matching the corpus sparsity distribution. They should
not be introduced into the first counted sparse candidate run.

## Admission conditions for a later experiment

This feature should return only after the counted sparse route establishes a
useful ground-truth retention regime. A later named ablation would need:

- the same model, data distribution, epsilon, and sampled route law;
- identical selected backbone rows and Morton positions to the counted source;
- a measured reduction in coefficient reads and projection work;
- an end-to-end wall-clock speedup, not merely fewer nominal projection MACs;
- no dense subtree mask, padded document frontier, or alternate coefficient
  loader; and
- a separately reported cost for the streaming traversal and decision kernel.

Until those conditions are met, the active codec claims counted sparse
coefficient acquisition and routed projection from coefficient-native sources.
It does not claim learned early stopping while parsing an otherwise dense byte
stream.

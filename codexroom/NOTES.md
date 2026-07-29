# Codex room

`codexroom` is a coefficient-stream assembly independent of the image codec
package. It consumes `SparseField.bricks` in their existing Morton order and
never accepts an RGB or sampled-image tensor.

Its public data flow is:

```text
coefficient documents
  -> ragged Morton stream
  -> causal encoder
  -> residual categorical IDs
  -> causal rate model
  -> causal coefficient decoder
```

Documents are concatenated and identified by integer document IDs. A single
block-multiple padding suffix follows the concatenated stream; documents are
not padded to a shared per-document maximum.

The model reports codelength sums:

```text
L_E  diagonal-Gaussian bits for x under [BOS ; x]
L_R  categorical bits for active residual IDs
L_D  diagonal-Gaussian bits for x under [BOS ; z ; x]

transmitted_bits = L_R + L_D
```

A base z token is one residual-quantized vector. Residual IDs are serialized
token-major and stage-minor, so a token retained at `s` stages costs `s`
categorical symbols. The decoder receives the straight-through sum of those
selected stage vectors.

`MortonTreePosition` groups interleaved ordinal bits by tree level. On
non-power-of-two grids the public ordinals are ranks in the restricted Morton
walk, so this remains an ordinal-tree approximation at missing-cell seams.

The package contains no trainer, smoke program, or test fixture. Historical
execution notes and numerical outputs are intentionally excluded from future
codec decisions.

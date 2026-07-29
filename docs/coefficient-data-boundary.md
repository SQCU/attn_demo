# Coefficient data source contract

Every codec data source is a Python import reference:

```json
{
  "data": {
    "source": "src.data.sources.dragon:prepare",
    "config": {
      "mesh_pool_size": 64,
      "mesh_seed": 20260729,
      "crinkle_resolution": 1024,
      "channels": 3,
      "levels": 4,
      "cells_per_brick": 64,
      "sampling_seed": 20260729,
      "geometry": {
        "minimum_coefficients": 4096,
        "maximum_coefficients": 65536,
        "minimum_aspect_ratio": 0.25,
        "maximum_aspect_ratio": 4.0,
        "dimension_quantum": 8
      }
    }
  }
}
```

The contents of `data.config` are opaque to the shared loader. Only the dragon
source knows these names. A different source may define unrelated dimensions
without changing `src.data`, a trainer, or the codec.

Opening the source binds source-owned reusable state. The resulting callable
maps an independent sample identity to one typed coefficient document.
`prepare_batch` concatenates any collection of identities without inspecting
or grouping their shapes:

```python
from src.data import open_source, prepare_batch

prepare = open_source(
    spec.data.source,
    config=spec.data.config,
    device=device,
)
documents = prepare_batch(
    prepare,
    independently_drawn_sample_ids,
)
```

The return value is `CoefficientBatch`:

- `bricks`: every document concatenated into one model-ready
  `[total_bricks, brick_feature]` tensor;
- `document_offsets`: half-open document spans, equivalent to packed-attention
  `cu_seqlens`;
- `layouts`: one public transform and shape description per span;
- `source_parameters`: one source-owned metadata value per span for
  definition-space evaluation, not a decoder side channel.

Local Morton rank is implicit in each document span. There is no redundant
ordinal buffer, rectangular document axis, same-shape batch, shape bucket, or
common-length padding.

The dragon source starts from an analytic point-sampling function. It draws
coefficient count and aspect ratio independently for each sample identity from
its local configuration. It never constructs
`[batch, channel, height, width]` samples. A row is sampled, immediately split
by horizontal CDF 9/7 lifting, and only those coefficient rows are retained for
the remaining transform.

For width \(w\), height \(h\), and aspect \(a=w/h\), its normalized view plane
is scaled by:

\[
(x,y)\mapsto(\sqrt{a}\,x,\;y/\sqrt{a}).
\]

This keeps view-plane area constant and gives equal physical sample pitch in
both axes. A landscape or portrait document changes the camera gate around the
same three-dimensional view; it does not stretch a square projection.

Display is an explicit terminal transcode:

```python
from src.data.export import encode_png, export_array, write_png
```

`export_array` returns a CPU NumPy array. `encode_png` and `write_png` return
or write encoded display files. The inverse transform yields one temporary
torch scanline at a time; no raster-shaped torch tensor crosses the boundary.

Arbitrary rectangular shapes are represented independently by each
`CoefficientLayout`; Morton order is the full enclosing-code order restricted
to existing cells. Padding exists only inside an individual document's final
coefficient brick and is dropped by that document's inverse layout.

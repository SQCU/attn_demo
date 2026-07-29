# Coefficient data source contract

Every codec data source is a Python import reference:

```json
{
  "data": {
    "source": "src.data.sources.dragon:prepare",
    "channels": 3
  }
}
```

Opening the source binds source-owned reusable state. Preparing a request
returns a typed coefficient document:

```python
from src.data import CoefficientRequest, open_source

prepare = open_source(
    spec.data.source,
    device=device,
    seed=source_seed,
    pool_size=pool_size,
)
documents = prepare(
    CoefficientRequest(
        batch=batch,
        height=height,
        width=width,
        channels=spec.data.channels,
        levels=spec.field.levels,
        cells_per_brick=spec.width.brick // spec.data.channels,
        seed=batch_seed,
        phases=phases,
        device=device,
    )
)
```

The return value is `CoefficientBatch`:

- `bricks`: model-ready, coarse-to-fine Morton coefficient bricks;
- `ordinals`: the coefficient-rank names consumed by the codec;
- `layout`: public transform and shape metadata needed for interpretation or
  export;
- `source_parameters`: source metadata for definition-space evaluation, not a
  decoder side channel.

The dragon source starts from an analytic point-sampling function. It never
constructs `[batch, channel, height, width]` samples. A row is sampled,
immediately split by horizontal CDF 9/7 lifting, and only those coefficient
rows are retained for the remaining transform.

Display is an explicit terminal transcode:

```python
from src.data.export import encode_png, export_array, write_png
```

`export_array` returns a CPU NumPy array. `encode_png` and `write_png` return
or write encoded display files. The inverse transform yields one temporary
torch scanline at a time; no raster-shaped torch tensor crosses the boundary.

Arbitrary rectangular shapes are represented by `CoefficientLayout`; Morton
order is the full enclosing-code order restricted to existing cells. Padding
exists only in the final coefficient brick and is dropped by the inverse
layout.

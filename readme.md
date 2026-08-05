# attn_demo

Research modules for causal sequence models and coefficient-native field
codecs.

## Current codec boundary

The codec stack does not accept RGB tensors or sampled image grids. A
configured import in `data.source` prepares independent coefficient documents
from a continuous source, then concatenates arbitrary document lengths into a
packed `src.data.CoefficientBatch`:

```text
continuous field
  -> streaming CDF 9/7 analysis
  -> coarse-to-fine Morton coefficient bricks
  -> learned encoder
  -> scalar categorical token stream
  -> learned decoder
  -> coarse-to-fine Morton coefficient bricks'
```

The in-process data type is the packed coefficient document stream. It has no
rectangular document axis and does not shape-bucket examples. Raster-shaped
torch tensors are not part of the data interface. Display output is a terminal
transcode through `src.data.export`, which yields CPU arrays or encoded PNG
bytes.

See:

- `docs/coefficient-data-boundary.md`
- `docs/codec-experiment-series.md`
- `docs/strict-codec-evaluation.md`
- `docs/mouse-trajectory-codec-gpt.md`

## Source layout

- `src/data/`: authoritative imported coefficient sources, layouts, Morton
  packing, streaming CDF 9/7 analysis, and explicit display export.
- `src/dnn/modules/`: admitted reusable neural-network mechanisms.
- `codec/`: coefficient encoder, intercode/vocabulary, and decoder
  compositions plus terminal evaluation metrics.
- `dragonviews.py`: point-sampled analytic source definition; it has no
  sampled-grid API.
- `wavelets.py`: CDF 9/7 lifting algebra.
- `mortcoder.py`: Morton ordering primitives.

Historical RGB codecs, RGB-backed dataset builders, and executable training
loops have been deleted. No trainer is currently shipped. A future trainer
must consume the imported `CoefficientBatch` interface; it may not define a
second data loader or reintroduce RGB-first preprocessing.

## Evaluation

Colour histogram transport and SDF/SVG geometry transport remain the required
terminal quality spaces for exported reconstructions. Pointwise error may be
reported only alongside those rendered, distributional, and geometric
measures.

## Repository policy

Pytest is never invoked. No test may be added without an exact later
user-authored authorization recorded in `TEST_AUTHORIZATIONS.md`. End-to-end
evaluation and metric-space examples are the validation path.

## License notice

No license or warranty is granted by the presence of this source.

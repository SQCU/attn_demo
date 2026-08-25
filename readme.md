# attn_demo

Research modules for spectral embeddings, coefficient-native autoencoders, and
the data-preparation pipelines that feed them.

The repository boundary is spectral embeddings, coefficient-native
autoencoders, and their data preparation and evaluation pipelines.  Sparse H3
models, Gemma/vLLM serving, speculative decoding, online draft training,
campaign execution, and their artifacts live in
[`../dff_sparsify`](../dff_sparsify); they are not optional subsystems of this
project.

The historical PGPT/T5 multi-token-prediction, audio-serving, intervention,
and rollout stack moved to `../dff_sparsify/legacy/pgpt`. Generic tensor and
signal utilities shared by spectral data preparation remain here; language-
model owners do not.

The causal mouse-trajectory token-model probe likewise moved to
`../dff_sparsify/legacy/mouse-gpt`; its Haar coefficient codec remains here.

Before interpreting a source, loss, metric, or rendered artifact, read
[`docs/representation-ontology-and-metric-authority.md`](docs/representation-ontology-and-metric-authority.md).
Raster amplitudes are coefficients of a declared picture representation, not
canonical reality; primary error belongs to the representation the task is
trained to emit.

Before adding a basis, modality, source program, embedding, unembedding, or
evaluation path, read
[`docs/chirplet-basis-integration-rewrite.md`](docs/chirplet-basis-integration-rewrite.md)
and its executable specification
[`docs/chirplet-basis-integration-program.sml`](docs/chirplet-basis-integration-program.sml).
The shared SiT autoencoder and invariant task-relation evaluator are the only
admitted path; source-local substitute models and evaluators are rejected.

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

- `docs/representation-ontology-and-metric-authority.md`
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

Incorrect RGB-first and inferred-basis codec paths are unsupported.  The
literal task-basis trainer consumes source-authored coefficient documents and
the one shared H-rank SiT embedding/unembedding.  Correct Haar remains a
first-class basis alongside chirplets; neither basis is a compatibility path
for an incorrect lowering of the other.

## Evaluation

Evaluation first measures support, values, and rate in the source-authoritative
coefficient representation. A bounded renderer may additionally produce
colour, geometry, waveform, or other presentation relations, but those are
errors after a named synthesis functional and are not canonical model error.
For video and audio represented by chirplet documents, chirplet support and
coefficient error remain primary; raster-frame or waveform metrics are
secondary explanatory projections.

The first literal audio-chirplet autoembedding execution and its complete
initial/middle/final task distributions are recorded in
[`reports/audio_chirplet_autoembedding_20260824.md`](reports/audio_chirplet_autoembedding_20260824.md).

## Repository policy

Pytest is never invoked. No test may be added without an exact later
user-authored authorization recorded in `TEST_AUTHORIZATIONS.md`. End-to-end
evaluation and metric-space examples are the validation path.

## License notice

No license or warranty is granted by the presence of this source.

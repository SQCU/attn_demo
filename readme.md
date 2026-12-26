# attn_demo

Research modules for spectral embeddings, coefficient-native autoencoders, and
the data-preparation pipelines that feed them.

For **canonical byte serialization**, start with [ccctok and clodtok](docs/ccctok-clodtok.md).
`ccctok` writes the causal closure bytes. `clodtok` fits and applies one
vocabulary across the disclosed structure and values. The [replay report](reports/2026-12-26-ccctok-clodtok.md)
includes trained dictionaries and counts on the same documents.

The earlier [CL3 guide](docs/ccc-tokenizer.md), [grammar](docs/metadata-file-tokenizer.md)
and [interactive comparison](cmux-assets/main/closure-atlas/ccc/index.html)
document the earlier value-only dictionary.
[Physical file recoveries](reports/2026-12-21-ccc.md) cover coded media,
runtime histories and LLVM. The two next investigations concern
[conditional residual spellings](docs/metadata-pervasive-residual.md) and
[inducing enclosures from bytes](docs/metadata-induced-enclosures.md).
The [CL2 measurements](reports/2026-12-21-closure-bytes.md) are archival.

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

The causal mouse-trajectory token-model probe and its standalone Haar codec
likewise moved to the archived `../dff_sparsify/legacy/mouse-gpt` subtree.

Before interpreting a source, loss, metric, or rendered artifact, read
[`docs/representation-ontology-and-metric-authority.md`](docs/representation-ontology-and-metric-authority.md).
Raster amplitudes are coefficients of a declared picture representation, not
canonical reality; primary error belongs to the representation the task is
trained to emit.

Before adding a basis, modality, source, embedding, unembedding, or
evaluation path, read
[`docs/literal-metadata-coefficient-sequence-revision-plan.md`](docs/literal-metadata-coefficient-sequence-revision-plan.md)
and its executable specification
[`docs/literal-metadata-coefficient-sequence.sml`](docs/literal-metadata-coefficient-sequence.sml).
The transcript-backed history connecting complete chirplet targets, codec-rate
conditioning, epsilon-ZTC, population normalization, production
autoembedding, and retained source-form evidence is
[`docs/chirplet-rate-autoembedding-authority-history.md`](docs/chirplet-rate-autoembedding-authority-history.md).
The shared SiT autoencoder and invariant task-relation evaluator are the only
admitted path; source-local substitute models and evaluators are rejected.
Those specifications also define the continuous model's generalized-Morton
lowering for Haar, audio chirplets and motion chirplets. A source may
declare any number of refinable axes; it may not introduce a basis-local graph,
ordering, embedding, or epsilon-ZTC head.

The [sparse serialization analysis](docs/metadata-access-relations.md)
derives when an inherited rule can eliminate metadata and coefficient
occurrences, how a plain causal LM can decode the remaining events, and
what a prefix reveals. [Ragged arrivals and bytecode](docs/metadata-streaming-and-bytecode.md)
compares two schedules for the same source and shows which program,
coefficient and offset observations survive literal tail cuts.
The [selective detail analysis](docs/metadata-beams-and-engram.md)
traces two requests through sparse placement, typed values and Engram
addresses for images, audio, motion and bytecode.
The [OCaml pseudocode](docs/metadata-bidirectional-ocaml.md)
expresses reading and writing with one typed program.
The earlier [closure atlas](cmux-assets/main/closure-atlas/index.html) shows ten
JPEGs and ten films with stereo audio alongside two selections per scene.
The [28.8-second reel](cmux-assets/main/closure-atlas/closures.mp4) and
[measurements](reports/2026-12-21-closure-atlas.md) cover the same sources.
The [analysis of Engram neighborhoods](docs/metadata-engram-neighborhoods.md)
derives when a short suffix can recover a distant dependency
and when separate parent and suffix lookups determine an unseen pair.
The [streaming demonstration plan](docs/metadata-live-demonstration.md)
derives bytecode, debugger, audio and image changes from a family of
recurrent programs. The [tokenization analysis](docs/metadata-streaming-tokenization.md)
works through canonical generated prefixes, compactness and a plain
GPT comparison.
The [reading map](docs/metadata-access-AGENDA.md)
connects the user questions, historical methods, closed-form costs and
separate vocabulary analysis. These are research notes alongside the
production contract.

Datasets are content-addressed services rather than checkout contents. Read
[`docs/dataset-service-and-replica-authority.md`](docs/dataset-service-and-replica-authority.md)
before adding a corpus or deployment path. A trainer discovers any reachable
verified replica and reports only a replica-count warning when redundancy is
below the configured target.

The prospective discrete chirplet vocabulary and canonical DeepSeek Engram
literature is collected in
[`docs/multimodal-chirplet-engram-literature-review.md`](docs/multimodal-chirplet-engram-literature-review.md).
The review maps citations to claims and distinguishes published results,
derived gradient paths, and proposed serialization/coarsening strategies.
The first [natural-image chirplet codec measurement](reports/2026-09-29-natural-image-chirplet-codec.md)
retains uniform native media samples, finite FSQ descriptions, reconstructions,
and comparisons of byte cost, scalar-symbol count, and synthesis error before
sequence modeling.
The [implementation audit](reports/2026-09-30-chirplet-implementation-audit.md)
records cost scaling, byte-compatible packing, the replacement of dense
amplitude initialization, and the repeated natural-frame quality measurements.

## Current model boundary

There is one executable SiT autoencoder path.  A source-authored task basis
lowers metadata and coefficient rows into the literal sequence

```text
[metadata_img RVQ tokens]
[intrinsic metadata_sparsity RVQ tokens]
[realized metadata_sparsity RVQ tokens]
[ordinary basis coefficient embeddings]
```

and the shared H-rank embedding, encoder trunk, latent projection, decoder
trunk, and unembedding operate on that sequence without modality inference or
an alternate fixed/open-depth model.  Source preparation may use Haar,
chirplets, or another declared basis, but a source module does not own a neural
projection, decoder, or evaluator.

The geometry span contains an exact prologue followed by ragged axis and
refinement-schedule records. An audio source can declare time and signed
frequency; a motion source can declare spatial-y, spatial-x, and time; an
incoming source can declare two temporal plus two non-temporal support axes.
These are `R=2,T=1`, `R=3,T=1`, and `R=4,T=2` operands of the same mixed-radix
Morton ordering and present-edge relation. None selects a different model
path. Every rank enters the same production coefficient embedding/unembedding
and epsilon-ZTC estimator.

Refinement axes describe the source domain/support; channels describe the
coefficient codomain/value lanes. For example, three time axes plus 24 space
axes and 14 real channels is a 27-axis refinement with scalar width 14, not a
41-axis tree. Interleaved complex values have scalar width 28 without changing
the 27-axis refinement.

The executable boundary is deliberately small:

- `tools/remote_experiment.py`
- `tools/run_sit_task_basis_training.py`
- `tools/eval_sit_task_basis_checkpoint.py`
- `configs/sit_joint_haar_audio_motion_pulse_chirplet_autoencoding_10min_h200.json`
- `configs/sit_joint_task_basis_production_autoembedding_10min_h200.json`
- `configs/training/sit_task_basis_10min.json`
- `configs/sit_continuous_model_default.json`

Each run configuration is a shallow composition root. The same ordered
`imports: [{"merge": "..."}]` fold imports the model default and separately
authored dataset, source, population, evaluation, and presentation fragments.
Those fragments live under `configs/data/`, `configs/evaluation/`, and
`configs/presentation/`; trainers, evaluators, and dataset services all consume
the resolved mapping through that one loader.

The last filename is retained as the repository-wide default-model authority;
it does not name a second continuous-image architecture.  Former fixed-depth,
open-depth, A/B/public-route, and substitute probe-autoembedding entrypoints and
their experiment configurations are unsupported and absent rather than
maintained as aliases. Production autoembedding is the separate backbone-free
policy over the shared model's actual embedding and unembedding modules.

See:

- `docs/representation-ontology-and-metric-authority.md`
- `docs/literal-metadata-coefficient-sequence-revision-plan.md`
- `docs/chirplet-rate-autoembedding-authority-history.md`
- `docs/coefficient-normalization-authority-history.md`
- `docs/joint-source-acceptance-revision-plan.md`
- `docs/remote-experiment-evidence-durability.md`
- `docs/dataset-service-and-replica-authority.md`

## Source layout

- `src/data/`: authoritative imported coefficient sources, layouts, archival
  packing, orthonormal Haar analysis, and explicit display export.
- `src/dnn/modules/`: admitted reusable neural-network mechanisms.
- `codec/`: task-basis configuration, invariant metric reduction, checkpoint
  evaluation, training-trajectory reporting, and selected artifact arrivals.
- `src/data/sources/`: source-owned analytic field definitions with no shared
  sampled-grid or coefficient-processing API.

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

Training evidence is reportable only when the complete task-basis autoencoder
has initial, middle, and final checkpoint evaluations with per-policy metric
distributions and selected explanatory artifacts.  Embedding-only receipts do
not constitute autoencoder evidence. Standalone production-autoembedding
evidence is labeled as that separate policy and is never presented as an
autoencoder run.

## Repository policy

Pytest is never invoked. No test may be added without an exact later
user-authored authorization recorded in `TEST_AUTHORIZATIONS.md`. End-to-end
evaluation and metric-space examples are the validation path.

## License notice

No license or warranty is granted by the presence of this source.

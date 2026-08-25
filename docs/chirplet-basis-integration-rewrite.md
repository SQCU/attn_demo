# Chirplet basis integration rewrite

This is the blocking integration plan for any further chirplet training or
evaluation.  Its normative operation graph is
[`chirplet-basis-integration-program.sml`](chirplet-basis-integration-program.sml).
The SML is executable pseudocode for the accelerator implementation: Python
types, constructors, and function signatures do not supersede its reductions,
ordering, or ownership laws.

## Rejected implementation

The spinning-checkerboard lineage was not a chirplet integration of the shared
SiT autoencoder.  It was a separate implementation island.

- `render_modeltrue_spinner.py` called the coefficient projection and output
  banks directly for its `autoembed` mode.  It did not run the shared encoder
  backbone, latent bottleneck, decoder backbone, metadata prefix, or learned
  route machinery.
- The span-pack helper inspected integer header fields to choose a projection
  table class.  That was type inference inside data/model preparation, not the
  literal concatenation grammar in the specification.
- The spinner and gauged probes independently implemented transforms, support
  selection, coefficient reductions, display relations, frame iteration, and
  evidence export.  Consequently a metric could exist for one script, vanish
  in another, or change meaning when the source became temporal.
- The source fixed a procedurally unlimited program family to isolated points
  such as one chirp period or one active level.  Those values became hidden
  transform authority rather than independently sampled source-program
  operands.

This code and its figures are rejected architecture artifacts, not adverse or
positive experimental evidence.  They must not be used as a baseline, a
compatibility target, or a reason to preserve an API.

## 1. One shared autoencoder

There is one learned encoder and one learned decoder.  Chirplet, audio,
wavelet, raster-amplitude, and mixed-basis documents enter that same model as
literal contiguous spans:

```text
[header A][field/route program A][basis-A coefficient embeddings]
[header B][field/route program B][basis-B coefficient embeddings]
...
```

The source/configuration selects the exact basis program before execution.
That program supplies analysis, synthesis, explicit coefficient addresses,
H-rank row lowering, the primary task relation, and the rate relation.  The
one shared SiT supplies the learned H-to-H embedding and unembedding.  The
model receives an ordered H-rank sequence; it does not inspect a modality
integer, a tensor width, an orientation count, or coefficient statistics to
infer which operation to run.

Span structure is positional data, not a decoded-value classification.  The
first header row explicitly carries the following program-span counts; block
and route rows are recovered by document offsets plus those counts.  Neither
the model nor the source decoder scans tag values to infer row presence or
type.

Autoembedding uses the same shared production embedding and unembedding
modules and weights as the full autoencoder.  No source-selected projection,
tool-local linear layer, projection bank, identity transform, or substitute
encoder/decoder is an autoembedding measurement.

### Coefficient row law

Every neural coefficient row is H-rank at the model boundary.  Basis
orientation is an explicit coefficient address/row coordinate; orientations
are not concatenated into a wider `3 * cells_per_brick` feature and then
silently projected as one token.  Channels are runtime value geometry, not an
attention-context multiplier, a fixed model dimension, a channel table, or a
learned recurrent "channel binder".  The ordinary shared coefficient
embedding/unembedding must lower the declared runtime coefficient vector to
and from H without adding a new architectural inductive bias.  The exact
accelerator lowering is admitted only after the shared autoembedding relation
has been measured on independently sampled inputs.

Morton order remains an admitted positional/order bias.  It determines the
literal order of explicit coefficient rows; it does not authorize packing
different semantic coefficient types into one embedding vector.

## 2. Source programs are data, not source-wide switches

A procedural source declares a distribution over complete programs.  For a
checkerboard-like source this includes, at minimum, independently varying
colour tuples, spatial phase, spatial frequency, orientation, shear and
rotation magnitudes, transform periods and relative phases, temporal start and
stop points, duration, chirp family, chirp rate, envelope, and boundary law.
Audio and video use the same opaque source-program boundary; adding a new
source-specific axis changes only that source and its configuration.

There is no source-wide `active_level`, fixed period, fixed colour pair, or
magic scale.  Level and scale are coordinates of the declared basis and rate
policy, not knobs by which a source chooses which parts of a transform exist.
The analysis functional consumes the sampled program; the exact same recovered
program drives synthesis.  A different decoded program may not be applied to
coefficients produced under a hidden fixed program.

Sources publish sparse coefficient documents only.  Dense frame or waveform
materialization is permitted solely at a bounded terminal artifact boundary.
Temporal documents remain ordered coefficient streams, not stacked batches of
same-shaped frames.

## 3. Metrics have the same authority as losses

Each task basis owns one primary relation program.  Every loss-bearing output
and every evaluated policy output is passed through that same program.  Metric
selection is not a trainer option and cannot be reimplemented by a source,
probe, or artifact script.

For chirplet documents the retained relation includes:

- missed and invented support by time, frequency, scale, orientation, phase,
  and spatial support;
- value error on matched support and on the declared support union;
- retained rows, valid scalars, program tokens, and serialized bits per unit
  presentation time;
- mean, variance, and population columns before reduction; and
- sample/program, policy, rate, and training-step axes.

No rate study may be scale-truncation-only.  Rate policies must include
non-scale support selection and must be sampled on-policy during training if
their outputs are presented as autoencoder performance.  `public` does not
mean "drop almost everything": that evaluator-only divergence is deleted.
Former A/B labels are replaced by explicit policy operands and are meaningful
only when the receipt proves that the same parameterized policy family was
used in training.

Images, videos, waveforms, histograms, and kymographs are secondary relations
after a named synthesis functional.  They are produced for representative
population quantiles and rates so a change in the primary metric can be seen.
A temporal presentation carries per-time task error and named secondary
relations alongside the rendered video.  It is never reduced to a directory
of unrelated still comparison grids.

## 4. One evaluation pipeline

The shared evaluator owns this reduction:

```text
checkpoint x sampled source programs x trained policy operands x rates
  -> task-basis relation columns on device
  -> retained population axes
  -> mean/variance and training-time trajectories
  -> selected representative task documents
  -> optional named synthesis
  -> video/audio/image artifacts plus metric-over-time figures
```

All modalities enter this pipeline through basis-program functionals.  A
source may define its task relation and synthesis, but it may not define when
metrics run, choose a different report schema, or write its own evaluator.
Artifact selection is a bounded terminal consumer of already-computed relation
columns.  It does not recompute quality on CPU and does not define a second
metric space by accident.

The training trajectory retains checkpoints or scheduled evaluation arrivals
sufficient to compute `d(performance)/d(training time)` without emitting every
training example.  The same explicitly configured held-out programs are
rendered at initial, middle, and final checkpoints and at multiple
non-scale-degenerate rates, so a training-time change cannot be manufactured
by changing the input.  Full population columns retain the distribution and
tails.  Each figure, video, or audio artifact names the task relation, policy
operands, rate operands, checkpoint, and synthesis functional.

Training telemetry is emitted only as complete policy cycles.  A sampling
cadence may reduce the number of retained cycles, but it may not alias onto a
subset of policy/rate cases by coincidence with their ordering.

## 5. Rewrite order and execution gate

No chirplet source, trainer, benchmark, or evaluation may execute until all of
the following are one committed implementation:

1. Delete the alternate spinner/span-frame model, projection, type-inference,
   evaluator, and evidence island.
2. Make the shared SiT embedding/unembedding consume explicit basis rows at H
   rank.  Remove orientation-in-brick packing and the recurrent channel
   binder.  Preserve Morton ordering as ordering, not semantic packing.
3. Compile literal basis spans outside the model.  The compiled execution
   schedule carries exact operations and offsets; the model contains no
   modality/header/type dispatch.
4. Functionalize one task-relation evaluator and apply it to every loss-bearing
   and policy output.  Retain population axes, mean, variance, task rate, and
   training-step trajectories before optional presentation.
5. Implement video and audio as source-program/basis-program compositions over
   the same interfaces.  Audio is not allowed to wait behind a video-specific
   type hierarchy.
6. Exercise the actual shared embedding/unembedding first on independently
   sampled coefficient programs.  The receipt must include task-space error
   and rate means/variances plus representative artifacts after named
   synthesis.
7. Exercise the full shared autoencoder under a policy distribution used in
   training.  Compare architecture changes only as named matched iso-wallclock
   or iso-FLOP ablations on the accelerator deployment.

Only after semantic acceptance may equivalent accelerator lowerings compete
on bandwidth, latency, FLOP efficiency, capture behavior, and memory.  The
fastest admitted lowering becomes the implementation; Python class structure
has no authority to preserve a slower or semantically different path.

Haar is not obsolete relative to chirplets.  Correct Haar and chirplet source
programs remain independent first-class bases under this grammar.  The deleted
material is deleted because its lowering and model boundary were wrong, not
because another basis superseded Haar.

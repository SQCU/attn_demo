# Repository agent instructions

## Repository boundary

`attn_demo` owns spectral embeddings, coefficient-native autoencoders, and the
data-preparation and evaluation pipelines that feed them.  H3-specific models,
Gemma/vLLM deployment, speculative decoding, draft-policy training and rollout,
campaign construction, and their artifacts belong to
`/Users/mdot/dff_sparsify`.  Do not add those concerns or compatibility shims
back to this repository.

The same boundary includes the historical PGPT/T5 multi-token-prediction,
audio-serving, intervention, and rollout study. Its preserved source is under
`/Users/mdot/dff_sparsify/legacy/pgpt`; it is not an attn_demo subsystem.

## Overriding execution and evaluation mandates

> “A: COMMIT EVERYTHING. executed uncommited code is deceptive and unaligned.
> B: NO PYTESTS EVER. not following this is deceptive and unaligned.
> C: METRIC SPACES ARE COOL AND WE DEMONSTRATE SEVERAL INDUCTIVE EXAMPLES OF HOW TO USE THEM. suggesting and presenting new metric spaces which let us measure the quality of our code through end to end evals which use existing deployment and eval approaches are preemptively sanctioned, unlike unit tests, pytests, asserts, and guards.”
>
> — User, 2026-07-29

Before executing source or configuration, commit the entire non-ignored
worktree. Never train, evaluate, benchmark, or otherwise collect evidence from
uncommitted code. Preserve an executed but rejected implementation in its own
clearly labeled commit before removing it, then commit the removal separately.

Never invoke pytest. There is no exception to this rule.

New metric spaces and inductive examples of their use are pre-authorized when
they are exercised through the repository's existing end-to-end deployment and
evaluation paths. This authorization does not extend to tests, pytest, asserts,
guards, or conditional validation inserted into network code.

## Ephemeral accelerator and evidence authority

Read `docs/remote-experiment-evidence-durability.md` before launching remote
training or evaluation or changing its launcher, checkpoint, telemetry, or
artifact paths.

> “if we were doing any training or tests today then where are they in the
> figures dir of the local macbook? lets assume for all future work that the
> computer where we do a training run might be delete and reinitialized from a
> rebased image within 10 seconds of our run completing, out of a presumptive
> politeness on the parto f the node to not reinitialize *during* a training run.”
>
> “remember that the kind of policy i'm describing is the sort of policy which
> will be applied wihtout warning by node operators upon node users and will not
> be signposted except by extremely tangible and literal messages like these.
> do not expect to be warned within repo or environment scope that you're going
> to be cut off after a run!”
>
> — User, 2026-08-27

Remote node state is never an artifact authority and no warning or environment
signal is expected. If training is happening, flushed device metric receipts
must be mirrored continuously and rendered under this MacBook checkout's
configured `figures/training_evidence/...` mapping. Training and its complete
initial/middle/final evaluation are one remote workload. A remote exit code is
not completion: the remote wrapper must remain alive until this Mac has the
literal `runs/...` and `figures/training_evidence/...` mappings, has verified
every terminal artifact digest and byte count, has atomically published a local
retention receipt beside the figures, and has acknowledged that manifest digest
to the wrapper. Only then may the node be treated as disposable.

Accelerator work consumes a controller-issued retention contract at the public
training/evaluation function boundary, not merely in a CLI. A live lease is
renewed only after successful Mac-side artifact synchronization and figure
publication; expiry stops the optimizer/evaluator workload. A zero-return run
must close the explicit evaluation-series reference relation through all three
aggregate reports, member reports, representative media, metric figures,
trajectory figures, and the training overview before receipt.

An unreceipted remote computation is not a reportable experiment. Do not launch
the trainer directly on an accelerator node, defer collection until after the
run, call retention best-effort, or rely on a node operator to announce an
impending reinitialization.

## Dataset service authority

Read `docs/dataset-service-and-replica-authority.md` before changing a corpus,
source loader, deployment, or training launcher. Repository checkouts do not
own dataset copies and experiment configuration does not carry workstation
paths. A dataset is an immutable identity plus content digest advertised by
one or more verified services. Trainers discover any reachable replica and
read source-owned byte ranges into bounded pinned destinations. They do not
ask a user to copy, rsync, symlink, or recreate a dataset directory.

Insufficient redundancy is a warning containing reachable and desired replica
counts; absence of every valid replica is the only dataset-availability error.
Do not extrapolate concurrent-client capacity from NIC link rate or a synthetic
zero stream. Retain real-loader latency/goodput distributions, service CPU and
byte counters, device-transfer completion, and training stall fraction through
the repository's deployment metric path.

## Mandatory representation ontology

Read `docs/representation-ontology-and-metric-authority.md` before interpreting
any source, target, loss, evaluation relation, or rendered artifact. A pixel is
a picture element: a coefficient of one declared raster representation, not a
canonical element of the underlying field. Raster amplitudes, Haar
coefficients, chirplet coefficients, Fourier coefficients, and learned
coordinates are all sampled representations with their own support,
resolution, normalization, and boundary laws.

Primary error belongs to the representation the model is trained to emit.
When the task output is a sparse chirplet document, measure chirplet support,
chirplet values, and rate; do not substitute Haar support or error after a
raster synthesis. When the task output is an audio chirplet document, do not
substitute pure FM support or waveform-amplitude error. Any cross-representation
measurement must name the exact analysis/synthesis functional and is secondary
unless the source contract explicitly declares that representation as the
task.

Do not write unqualified `pixel MSE`, `image MSE`, or `waveform MSE` as model
quality. Write `error after <named functional>` and retain the task-space
support/value/rate relation. Rendered images, videos, and audio are selected
interpretive artifacts; they do not establish canonicity and may not redefine
the training task.

## The one signal-processing header

`src/data/header.py` is the single import surface for coefficient
processing: refinement/serialization orders (including the 2-D
`plane_morton_order`), document-to-coefficient lowering, policy
realization, the encoder packet, complete-row alignment, and support/value
measurement. Every consumer — sources, codec, trainers, evaluators, data
generation and rendering tools — imports these names from the header.
Neural embedding/unembedding of coefficient rows exists exactly once, on
`TaskBasisSpectralTokenizer` via `embed_task_basis_rows`; there is no other
model family. A module that re-implements any header concept is a defect to
delete on sight, not an alternative, a wrapper, a legacy path, or a
fallback. Do not re-add root-level transform or ordering modules (the
former `wavelets.py`, `morton.py`, `mortcoder.py`, and the `highdim.py`
block-DCT codec are deleted); the archival brick cell order of pre-existing
packed datasets survives only as private `_format_v1_*` functions inside
`coefficients.py` and may not be imported. A change to how signals are
processed or presented to the transformer is a change to the header's
exports, made once, with the four-source coefficient-in/coefficient-out
round-trip evidence retained in the same commit. This clause exists to end
edit/restore wars: there is nothing to restore because there is only one
definition.

## Mandatory basis integration boundary

Read `docs/literal-metadata-coefficient-sequence-revision-plan.md`, the
executable specification `docs/literal-metadata-coefficient-sequence.sml`, and
`docs/chirplet-rate-autoembedding-authority-history.md` before changing a
basis, source, embedding, unembedding, policy, trainer, metric, or artifact
path. Read `docs/coefficient-normalization-authority-history.md` before changing
normalization or any normalized loss or metric. The SML reductions, literal
ordering, and transcript-backed dataflow history are authoritative; Python
classes and signatures do not license different behavior.

Read
`docs/training-batch-autoembedding-and-presentation-requirements.md` before
changing training batch construction, autoembedding, telemetry, evaluation,
or artifact publication. Ordinary backbone training uses distinct physical
microbatch and optimizer-batch document counts, independently samples the
configured source population, and has no autoembedding loss or backward.
Autoembedding is a separate backbone-free policy over the production
embedding and unembedding modules. Published run outputs are limited to the
verbatim list in that document.

The sequence is literally
`[metadata-img A][intrinsic-sparsity A][realized-graph A][basis-A coefficient rows][metadata-img B][intrinsic-sparsity B][realized-graph B][basis-B coefficient rows]...`.
The source/configuration selects the exact operations before model execution.
No model or shared data function may infer a projection, unprojection, route,
or evaluator from a modality integer, header value, tensor width, orientation
count, or coefficient statistics.

`metadata-img` contains one exact prologue followed by ragged source-declared
axis and refinement-schedule records; this remains the existing first header
and is not a fourth basis-coordinate header. Generalized Morton paths are the
transitive parent relation over packed mixed-radix digit tuples stored once on
present CSR edges, ordered refinement-stage-major and then by prefix. Never use a
fixed-dimensional Morton helper, a machine-word successor mask, a dense
parent-by-maximum-arity expansion, or `parent_code * present_arity + slot`.
Every geometry declares positive total support rank R and temporal rank T with
`0 <= T <= R`; axes `[0,T)` are temporal and `[T,R)` spatial, without a source
or modality tag. Causal roots are grouped by a source-declared temporal
topological key. Within one equal-key availability class, refinement stage
precedes stable root ordinal and generalized-Morton prefix, so the complete
coarse frontier across simultaneous roots precedes every finer frontier. All
stages of an earlier temporal key precede the first stage of a later key. This
is a linear extension of availability and parent-before-child causality, so the
ordinary lower-triangular attention mask is the required causal mask. A newly
refinable coordinate adds an axis record; it does not add a model path.

Channels are coefficient codomain/value lanes, never refinement axes. A real
field with three refinable time coordinates, 24 refinable space coordinates,
and 14 channels has exactly 27 refinement axes and row scalar width 14. A
complex basis may expose 28 interleaved real/imaginary scalars without changing
that 27-axis graph. Neither case has 41 axes or a `2^41` branch stage.
Likewise, a source with two temporal and two non-temporal support dimensions is
the ordinary `R=4,T=2` case: all four axes enter Morton ancestry and the first
two also supply the ragged root-availability key. It has no source-kind branch.

There is one shared SiT encoder and decoder.  Autoembedding uses their actual
production embedding/unembedding modules and weights; a probe-local linear
layer, projection bank, identity, or truncated substitute is not an
autoembedding experiment.  Every loss-bearing and evaluated policy output
passes through the same task-basis metric functional.  Metric application is
as mandatory as loss application and may not be left to a source or script.

## Architecture admission gate

Dataclasses are not admitted. They duplicate operand/configuration authority
across field declarations, constructors, allocators, and consumers while
presenting that duplication as validation. Immutable tensor products use one
``NamedTuple`` definition; stateful storage is owned by the one module or
allocator that constructs it. Do not introduce ``dataclasses.dataclass``,
``dataclasses.replace``, or generated dataclass serialization anywhere in the
repository.

The reference architecture admits inductive bias only at these boundaries:

- the encoder embedding with respect to Morton coding;
- the decoder unembedding with respect to Morton coding;
- VQ-code mechanics already evidenced by the stable runs that quickly learned
  plausible, blurry, weak reconstructions.

> “instead of treating this like a choice ablate it from the architecture
> entirely and stop supporting fixed channel count architectures at all. i do
> not want the 'option' to bloat a context dim by a constant multiple in any
> SELF ATTENTION USING ARCHITECTURE WHERE THE COST OF MULTIPLYING CONTEXT IS
> STRICTLY QUADRATIC”
>
> — User, 2026-08-22

Coefficient channels are runtime codomain/value width C declared by document
geometry, never refinement axes, an attention-context multiplier, a fixed
model dimension, a channel table, or a serialization option. The learned
recurrent channel embedding/unembedding and "channel binder" are rejected; do
not preserve or restore them as compatibility paths.
Every neural coefficient row is H-rank at the shared model boundary and uses
the ordinary shared coefficient embedding/unembedding.  Basis orientation is
an explicit address/row coordinate; orientations may not be concatenated into
one wider brick vector.  Morton coding orders explicit rows and does not
authorize semantic packing.  The exact runtime-C-to-H accelerator lowering
must first demonstrate the shared production autoembedding relation; it may
not add a new architectural inductive bias, fixed-C parameter shape, or C-fold
attention sequence.  Component-major archives must be refused and rebuilt
rather than reinterpreted.

Every other architectural feature is a named ablation, never an implicit
baseline change. It must be compared with an explicitly user-approved
reference under matched iso-FLOP or iso-wallclock conditions and must
demonstrate a speedup. A result on the current distribution cannot admit that
feature into the baseline: baseline admission remains closed until the project
has completed three test series on three data distributions of increasing
complexity and passed all three user acceptance gates.

## Joint-source acceptance

Acceptance for the arbitrary-support-rank unification is defined by
`docs/joint-source-acceptance-revision-plan.md` and is ONE training run
whose documents sample uniformly from all four declared sources (image Haar,
audio chirplet, motion, pulse-echo) through one model, one optimizer, and one
policy distribution. The current physical microbatch is one heterogeneous
ragged pack of 320 independently sampled documents; two such covers form the
640-document optimizer batch. Document IDs and offsets keep every causal
domain independent inside the pack. No source order, phase, cycle, per-source
quota, coverage filter, or every-source-per-update condition exists.
Acceptance still requires loss and evaluation improvement for all four over
the retained run. Per-source runs — including
the existing sibling `sit_*_10min` configurations — are development
scaffolding, not acceptance, and a report of "N passing runs, one per field
kind" must be refused as not testing the claim:

> "insetad of using a representational scheme so non-redundant and so
> un-duplicated that training on all 4 in the same batch samplings and
> training runs is possible and reduces loss on all 4, improves eval on all
> 4, etc."
>
> — User, 2026-08-26

Per-source loss weights, learning rates, parameters, or codebooks convert
the joint run back into independent policies sharing a process and are
forbidden. Source-case selection is uniform and may not be reweighted;
declared per-document normalization, physical `microbatch_size`, and optimizer
`batch_size` are the admitted balance operands.

## Test embargo

> “also delete every single test in the repository and update your agentfiles and memoryfiles and so on to articulate that you do not get to add any test to the repository without a specific block quoted user originated citation giving that one test permission to exist.”
>
> — User, 2026-07-28

This directive authorizes no tests. It authorizes deleting the former tests and
establishing this policy.

No agent or subagent may create, restore, generate, rename, copy, or commit a
test unless a later user-authored message explicitly grants permission for
that one exact test. Requests to implement, fix, verify, benchmark, refactor,
train, evaluate, or commit do not imply permission to add a test.

For each individually authorized test:

1. Record its exact repository path and test symbol in
   `TEST_AUTHORIZATIONS.md`.
2. Immediately beneath that entry, reproduce the authorizing user text
   verbatim as a Markdown block quote and identify its date.
3. Put the same block-quoted citation in the test's own source documentation.
4. Do not use one broad citation to authorize additional tests.

If the required citation does not exist, do not write the test. Validation may
use non-persistent commands or existing evaluation/benchmark programs, but it
must not leave behind an unauthorized test or test fixture.

Even an individually authorized non-pytest test does not authorize invoking
pytest; the unconditional pytest prohibition above still applies.

Before delegating work, tell every subagent about this embargo. Before any
commit, inspect the tree for unauthorized tests. Delegation, generated code,
and inherited branches do not bypass the rule.

## Coefficient data authority

### One sampled-field carrier

> “why is there a pattern of push and pull instead of using the esingle
> correct construction in one place, deleting all attempts to inline
> alternatives, and settling the issue forever?”
>
> — User, 2026-08-31

`PackedSampledFields` is the single storage product for every ragged sampled
field on either side of an explicit analysis/synthesis boundary: values,
document offsets, domain extents, and runtime scalar counts. Source evidence
composes that product with genuinely source-owned operands; it may not repeat
those four fields, expose forwarding properties, or add a source-named carrier
with the same shape. Domain comparison, mixed-radix coordinate recovery,
undefined secondary relations, bounded covariance, and selected-document
extraction each have one source-neutral implementation. Replace every caller
before deleting an old definition; aliases, wrappers, fallbacks, and dead
exports do not count as refactoring.

### No product transcription adapters

> “are you writing hundreds of lines of code htat could have been *args,
> **kwargs? please fix all struct unloading and repacking pythonslop”
>
> “use structural pattern matching where relevant too”
>
> — User, 2026-08-31

Pass an immutable product intact when the callee consumes that product. For
an exactly identical destination schema, use the product directly, `_replace`,
`*product`, or `**product._asdict()` instead of spelling every field again.
When one schema extends or projects another, that transformation has one named
owner; callers use it rather than inlining the projection. Use Python 3.10
structural pattern matching where source-case or evidence-type discrimination
is part of the operation. Variadic forwarding may not blur distinct schemas,
bypass literal configuration validation, or hide genuinely computed operands.

There is no public `CoefficientBatch` archive ingress or dense archive-decoding
API. Only the private `_format_v1_*` archival cell-order definitions remain in
`src/data/coefficients.py`, and no consumer may import them. Audio chirplets,
motion chirplets, pulse-echo chirplets, and Haar all lower to the one
`PackedBasisRows` relation before model execution. Each row names one explicit
basis coordinate and carries one H-rank value vector through the shared
embedding/unembedding. Cells, orientations, basis kinds, and scales may not be
inferred, packed together, or promoted into alternate model paths. Runtime
channels remain the value lanes of that one row.

The epsilon-ZTC estimator emits one threshold and one positive transition
precision per present candidate edge from the causal prefix ending at its
accepted parent. Targets are ancestor-closed per-edge outcomes from randomly
swept codec-rate examples. Rejecting an edge removes every occupied descendant
frontier interval before source read, transfer, embedding, sequence allocation,
and attention. Morton order, causal visibility, epsilon-ZTC, and subtree
skipping are one reduction and may not be implemented independently.

Source configuration resolves one source-owned sampling case. Basis,
hierarchy, ordering, boundary behavior, and coefficient coordinates are
explicit operands of named top-level transformations; within one source,
cases are selected with Python 3.10 structural pattern matching. Named
Cartesian products of selectable behaviors remain forbidden. No caller may
reopen the source, infer a serialization, patchify coefficients independently,
or adapt a removed sparse/public/program representation into the model.

Cross-source selection is the pure-data `TaskBasisSourceCase` constructed at
the configuration boundary. Named top-level source operations select its case
with Python 3.10 structural pattern matching in the one integration module.
Function-valued records, captured configuration closures, `partial` dispatch,
dictionary registries, and model-side basis branches are forbidden. The shared
model consumes only literal geometry and coefficient rows:

> "without any rampant excesses in allocation, performance, flops, runtime
> complexity, or multiplicity of specially named and string-typed special
> casing of different chirplet using fields (e.g. the encoder shouldn't have
> an audio document class anywhere in the source at all, since we use
> chirplets for motion, audio, and also wiggling phase pulse scanned
> geometry)"
>
> — User, 2026-08-26

A new source extends the pure-data case and its named integration operations;
it does not add a model path.
Physical high-water storage is never task semantics; only the device logical
row relation and its offsets are observed by the model and evaluator.

Task metrics align target and reconstruction only through the stable
source-authored `complete_row_positions` relation. Never reconstruct that
identity by concatenating and globally uniquing document/root/address columns,
and never materialize a suppressed per-coefficient comparison table. Row and
scalar cardinalities remain int64 through reduction; compact quotients and
retained metric columns use float64. Histogram bins reduce in bounded device
row covers; compact covariance and representative false-color outputs do not
license retaining a per-coefficient population.

Temporal precedence is literal ragged source-side geometry. Each causal root
span has a stable source ordinal and a ragged temporal key in the retained
`ProductRefinementIndex`; neither relation is copied row-for-row into
`metadata_img`. The compact metadata contains the axis, buffering, schedule,
boundary, and source-synthesis operands from which the selected source creates
that execution relation. The shared lowering never derives a key from a
modality, address width, or coefficient statistic. The empty key for zero
temporal axes is the ordinary empty product. Root precedence, stage-major
generalized-Morton order, present epsilon-ZTC edges, and rejected descendant
row intervals are one construction and may not be recomputed independently.
Refinement-coordinate values are likewise row-offset-framed: document `d`
owns `R_d` values per coefficient row. Heterogeneous ranks coexist in the one
ragged physical microbatch through offsets and per-document geometry. A
physical high-water column allocation may zero-extend storage, but it does not
become task semantics, a fixed model width, or a padded document axis.

Coefficient archives are self-describing source artifacts. Archive-native
transform metadata may establish whether an artifact is compatible with a
model, but it may never override the model-owned serialization. A mismatch is
not a request to reinterpret coefficients or silently revise the model.

Document-local coefficient RMS belongs only to epsilon-ZTC support
significance.  Neural coefficient preconditioning uses one fixed, corpus-
measured root mean square per source-declared statistical class and resolution
band.  Because the boundary applies no mean subtraction, a centered standard
deviation is not this operand.  Complete rows carry the exact population
foreign key; `c_in` divides by that row's population RMS, the training value
loss is computed before `c_out`, and `c_out` multiplies by the same RMS before
task-space metrics or source synthesis.  Do not infer the population from a
document, selected support, graph depth, source name, or decoder output.

Do not restore an executable trainer around an alternate loader, sampled RGB
tensor, or raster-first preprocessing path. A procedural source may use a
bounded transient raster tile or one source-owned rendered input field during
analysis, but it may expose only sparse coefficient documents across the data
module boundary. A future user-authorized trainer must consume coefficient
documents from these interfaces. Dense display samples exist only after an
explicit, bounded evaluation or artifact boundary and may not feed back into a
codec. Bounded does not mean host-resident: sparse inverse-Haar projection,
resizing, image statistics, geometry fitting, controls, and relation
derivation remain batched device programs on the accelerator workstation.
Only explicitly selected display artifacts and compact retained relation
columns cross to pinned host storage through asynchronous arrivals; CPU NumPy
is not an evaluator backend.

## Ragged training and source-owned sampling

> “we are not allowed to construct batches of stacked same-shape tensors. this
> is prohibited as it is a really stupid data ordering bias with very stupid
> and very bad effects in gradient descent. fix the coupling of arbitrary
> features of data ('how many coefficients are in a task') to the composition
> of a training batch”
>
> — User, 2026-07-29

Coefficient training selects every ragged document's source uniformly and
independently of configuration order. One physical microbatch packs 320 such
documents with literal headers, bodies, document IDs, and offsets; bounded
exact-causal continuation may split its row execution without splitting its
batch identity. Each document contributes its normalized objective divided by
the 640-document optimizer batch, and one optimizer step follows two physical
covers. Repeated or absent source cases are ordinary sampling outcomes. Never
repeat a logical header at a carrier boundary, stack a same-shape document
batch, shape-bucket examples, promote high-water storage to semantics, or pad
documents to a common coefficient count.

> “i can say tomorrow that all data has to be sampled according to their bouba
> dimension and kiki dimension and this should work through config chagnes and
> local changes to the dataset modules involved in sampling data and *nothing
> else*.”
>
> — User, 2026-07-29

The shared source boundary may pass an opaque configuration mapping and sample
identities, but it may not enumerate source sampling dimensions. Geometry,
augmentation, quality, noise, and future source-specific axes are interpreted
only by the selected dataset module. Adding one must not require editing shared
data, model, trainer, or batching interfaces.

## Default model configuration authority

> “we must for now on have a default model configuration which an specific run
> or model check must import and override by applying keys on top of the base
> keys so we never omit important default config lines again thanks”
>
> — User, 2026-08-03

The complete continuous SIT model definition lives in
`configs/sit_continuous_model_default.json`. New training runs, evaluations,
benchmarks, and model checks import that file through the same literal
`imports: [{"merge": ...}]` algebra used for source, population, evaluation,
and presentation fragments, then express only recursive overrides on top of
it. Architecture-defining
defaults do not live in Python `.get(...)` fallbacks or in leaf experiment
files. Nested model overrides merge recursively; they never replace an entire
encoder or decoder backbone mapping.

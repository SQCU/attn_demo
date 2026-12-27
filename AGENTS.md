# Repository agent instructions

This is a compact routing document. Verbatim user quotations establish
authority. Unquoted text summarizes current repository structure and must not
be promoted into a new user constraint. Detailed algebra belongs in the named
specification, not duplicated here.

## Repository boundary

`attn_demo` owns spectral embeddings, coefficient-native autoencoders, and the
data-preparation and evaluation pipelines that feed them. H3-specific models,
Gemma/vLLM deployment, speculative decoding, draft-policy training and rollout,
campaign construction, and their artifacts belong to
`/Users/mdot/dff_sparsify`.

Historical PGPT/T5 multi-token prediction, audio serving, intervention, and
rollout source is preserved under `/Users/mdot/dff_sparsify/legacy/pgpt`; it is
not an `attn_demo` subsystem. Do not add either concern or a compatibility shim
for it here.

## Evidence, commits, and tests

> “A: COMMIT EVERYTHING. executed uncommited code is deceptive and unaligned.
> B: NO PYTESTS EVER. not following this is deceptive and unaligned.
> C: METRIC SPACES ARE COOL AND WE DEMONSTRATE SEVERAL INDUCTIVE EXAMPLES OF HOW TO USE THEM. suggesting and presenting new metric spaces which let us measure the quality of our code through end to end evals which use existing deployment and eval approaches are preemptively sanctioned, unlike unit tests, pytests, asserts, and guards.”
>
> — User, 2026-07-29

Commit the complete non-ignored worktree before executing repository source or
configuration. Preserve an executed implementation in a commit before replacing
it. Push the committed revision to a runtime machine before executing it there;
workstation checkouts are disposable runtime state, not where code is authored
or evidence is retained. Never invoke pytest.

> “also delete every single test in the repository and update your agentfiles and memoryfiles and so on to articulate that you do not get to add any test to the repository without a specific block quoted user originated citation giving that one test permission to exist.”
>
> — User, 2026-07-28

Do not create, restore, generate, rename, copy, or commit a test without a later
user quotation authorizing that exact path and symbol. Record each authorization
in `TEST_AUTHORIZATIONS.md` and in the test source. A request to implement,
verify, refactor, benchmark, train, or evaluate is not test authorization.

End-to-end evaluation and new metric-space examples through existing deployment
paths are authorized. Retain their actual local artifacts and figures; a remote
exit code or a workstation-only file is not evidence.

> “i don't think that leases or rejections are part of the spec or work you were assigned. refocus on what you were tasked to do and slough off bloated implementation or procedural fantasies unrelated to the spec and work assigned”
>
> “\"the training run commits suicide if an unrelated computer is hibernating\" dawg that's not from a spec or a user turn and you knwo it.”
>
> — User, 2026-09-01

Do not make training or evaluation conditional on a controller heartbeat,
lease, unrelated machine liveness, or agent-invented rejection ceremony. Copy
remote outputs to their configured local mappings while the workload runs and
keep runtime servers clean after collection.

## Authoritative specifications

Read only documents relevant to the change:

- `docs/representation-ontology-and-metric-authority.md` for sources, targets,
  losses, metrics, and rendered artifacts.
- `docs/literal-metadata-coefficient-sequence-revision-plan.md` and
  `docs/literal-metadata-coefficient-sequence.sml` for sequence lowering,
  generalized Morton order, policies, and model presentation.
- `docs/chirplet-rate-autoembedding-authority-history.md` for recovered
  chirplet and production-autoembedding dataflow.
- `docs/coefficient-normalization-authority-history.md` for support significance
  and neural coefficient preconditioning.
- `docs/training-batch-autoembedding-and-presentation-requirements.md` for
  batches, standalone autoembedding, telemetry, and publication.
- `docs/dataset-service-and-replica-authority.md` before changing a corpus,
  source loader, dataset deployment, or training launcher.
- `docs/joint-source-acceptance-revision-plan.md` for four-source acceptance.

For changes to embedding, unembedding, losses or training throughput, the
evidence record `docs/autoencoding-ocr-regression-recovery-20260914.md` traces
the last OCR recovery and distinguishes proven defects from causal hypotheses.
It links the existing algebra and evaluations rather than defining another contract.
`docs/dataset-construction-and-mixture-regression-20260914.md` records the
user's full-story/template and dataset-mixture correction, the import chain
that violated it, and why clipped-word OCR is not evidence for that task.
It also records the user's prohibition on overwriting a dataset modality with
a degenerate substitute during implementation, profiling or evaluation work.

The executable SML reduction and literal transcript-backed dataflow are
authoritative. Python container shapes and old module names do not define a
second contract. Historical names are evidence locations, not restoration
instructions.

The research map in `docs/metadata-access-AGENDA.md` links the December
transcript on literal omission to the access, serialization and tokenization
derivations. It keeps the separate LM training questions and the historical
evidence distinct from production requirements.

## One coefficient-processing implementation

`src/data/header.py` is the one import surface for coefficient processing:
refinement and serialization order, document lowering, policy realization,
encoder packets, complete-row alignment, and support/value measurement. Every
source, codec, trainer, evaluator, generator, and renderer imports shared names
from this header. Reimplementation is a defect to remove, not a wrapper, legacy
path, fallback, or alternative.

> “loss etc obvious has to work the same way the data has been constructed, trivially by using the same singular header instead of bespoke bs...”
>
> — User, 2026-09-14

Losses consume the constructed row, patch, validity and preconditioning
relations through this same header. Do not independently reconstruct target
identity, support or normalization in a trainer or evaluator. The algebra
remains in `docs/coefficient-normalization-authority-history.md`.

Do not restore root-level `wavelets.py`, `morton.py`, `mortcoder.py`, or the
`highdim.py` block-DCT codec. Private `_format_v1_*` archive order functions in
`coefficients.py` are not public imports. Neural row embedding/unembedding is
owned once by `TaskBasisSpectralTokenizer` through `embed_task_basis_rows`;
there is no source-specific model family.

> “why is there a pattern of push and pull instead of using the esingle correct construction in one place, deleting all attempts to inline alternatives, and settling the issue forever?”
>
> — User, 2026-08-31

Replace all callers with the shared implementation, then delete the old code.
Do not leave aliases, forwarding wrappers, fallback branches, dead exports, or
duplicated serializers, publishers, or evaluators.

> lets treat this as a regression problem where several implementations were deduplicated but, for some contorted reason, a densely materializing and extremely sync/guard/wait pathological version was implicitly chosen as the remaining implementation after consolidation. that's simply not correct; there are implementatinos several orders of magnitude faster earlier in the commit history which were to be used for all similar tasks, and after consolidation the high performance implementations should survive...
>
> — User, 2026-09-13

Treat consolidation performance failures as regressions against the historical
high-performance implementations. Recover their algorithms into the shared
owners for all applicable callers. Agreement of return schemas or numerical
results alone does not establish a successful consolidation: inspect retained
work, materialization, synchronization, and acquisition lifetimes. Historical
source locations identify constructions to recover, not obsolete interfaces to
restore. See `reports/2026-09-13-consolidation-regression-review.md` for the
initial commit-level comparison and the distinction between repaired history
and remaining work.

> “are you writing hundreds of lines of code htat could have been *args, **kwargs? please fix all struct unloading and repacking pythonslop”
>
> “use structural pattern matching where relevant too”
>
> — User, 2026-08-31

Pass an immutable product intact. For identical schemas, use the product,
`_replace`, `*product`, or `**product._asdict()` instead of unloading and
repacking every field. A real projection or extension has one named owner. Use
Python 3.10 structural matching for source-case or evidence-type dispatch.

Dataclasses are not admitted. Immutable tensor products use one `NamedTuple`;
stateful storage is owned by its constructing module or allocator. Do not add
`dataclasses.dataclass`, `dataclasses.replace`, or generated dataclass
serialization.

## Tile routing

> “write a scheduler and tile router and use it literally everywhere uniformly and never write anything tileable 'cpu targeted' again instead of to the pool of all scheduleable compute that can solve tile operations.”
>
> — User, 2026-12-27

Use the shared scheduler in `src/data/tile_router.h` and the borrowed Mesh
views in `src/data/tile_views.h` for tileable work. Callers supply the
operation, its shape, and its operands. Implement the runnable lowerings
at the pool boundary. The router chooses among them. A local C++ loop
alone does not give the other engines an implementation. Preserve the
same logical ranks, dependency edges and page lifetimes across routes.

## Canonical bytes and declared closures

[Q23](docs/metadata-access-SPEC.md#q23--the-byte-contract) supersedes the
earlier Morton sequence for canonical byte serialization, ordering research,
and performance work on that wire. The source parser must supply a closure
explicitly. Use the [byte contract](docs/metadata-file-tokenizer.md) through
`src.data.header`. Emit the support of each sparse scope before its values.
The byte reader and writer work without a source parser or any model.
The separate continuous model and historical archives retain their own
tensor and on-disk contracts. They cannot define this wire.

## Continuous model representation and sequence invariants

> "there is no specification which ever asked for 'single coefficient per projection' inputs. use a standard config which is similar to the jpeg 8x8 dct or whatever (8 coefficients per patch) as an a priori configuration."
>
> — User, 2026-09-14

The default shared neural projection packs eight coefficient locations per patch.
Source rows retain individual identities for selection, preconditioning, loss and
synthesis; they are not individual attention tokens. Packing and unembedding use
the same complete Morton ordinals and document-local channel stride. The exact
ordering law, patch size and selected ordinal intervals belong in metadata-img.
This correction supersedes the earlier single-row pad-to-H interpretation.

A raster amplitude, Haar coefficient, chirplet coefficient, Fourier
coefficient, and learned coordinate are sampled representations with declared
support, resolution, normalization, and boundary laws. Primary error belongs
to the representation the model emits. Name cross-representation diagnostics
as `error after <functional>`; rendered images, audio, and video are secondary
interpretations, not task redefinitions.

The document sequence is literally:

```text
[metadata-img][intrinsic-sparsity][realized-graph][basis coefficient rows]
```

`metadata-img` is one compact prologue plus ragged source-declared axis,
refinement-schedule, boundary, and synthesis records. Root identities,
temporal keys, present paths, and CSR edges remain source-side execution
relations; do not copy them row-for-row into neural metadata.

Generalized Morton ancestry is the transitive parent relation over packed
mixed-radix digit tuples stored once on present CSR edges. Order rows by
temporal availability key, refinement stage, stable root ordinal, Morton
prefix, and explicit non-refinable coordinates. The ordinary lower-triangular
mask follows from this linear extension. Do not introduce a fixed-dimensional
Morton helper, word-sized successor mask, dense maximum-arity expansion, or
`parent_code * present_arity + slot`.

Every geometry declares total support rank `R > 0` and temporal rank
`0 <= T <= R`; axes `[0,T)` are temporal and `[T,R)` are non-temporal support.
Channels are coefficient value lanes, never axes, branches, fixed model width,
or attention-context multipliers. Basis orientation is an explicit row address.
Every neural coefficient patch meets the shared boundary at H rank.

> “instead of treating this like a choice ablate it from the architecture entirely and stop supporting fixed channel count architectures at all. i do not want the 'option' to bloat a context dim by a constant multiple in any SELF ATTENTION USING ARCHITECTURE WHERE THE COST OF MULTIPLYING CONTEXT IS STRICTLY QUADRATIC”
>
> — User, 2026-08-22

There is one shared SiT encoder and decoder. Autoembedding is a distinct,
backbone-free policy over their actual production coefficient embedding and
unembedding modules; it is not an auxiliary backbone loss and may not use a
probe-local substitute.

## Source and coefficient boundary

`PackedSampledFields` is the one ragged sampled-field carrier across explicit
analysis/synthesis boundaries. `PackedBasisRows` is the one coefficient-row
relation before model execution. Do not create source-named copies of either
shape, forwarding properties, archive adapters, or document-specific model
paths.

`TaskBasisSourceCase` is pure data constructed at configuration realization.
One integration module selects named source operations with structural pattern
matching. Function-valued records, captured closures, `partial` dispatch,
dictionary registries, modality integers, and model-side basis branches are
forbidden.

> “without any rampant excesses in allocation, performance, flops, runtime complexity, or multiplicity of specially named and string-typed special casing of different chirplet using fields (e.g. the encoder shouldn't have an audio document class anywhere in the source at all, since we use chirplets for motion, audio, and also wiggling phase pulse scanned geometry)”
>
> — User, 2026-08-26

Source configuration selects analysis, synthesis, sampling, hierarchy,
ordering, boundary behavior, and explicit coefficient coordinates before model
execution. A new source extends the pure-data case and named integration
operations; it does not add a model path. Shared code must not infer an
operation from modality, header values, tensor width, orientation count,
addresses, or coefficient statistics.

Selection has exactly two realized policy operands: one scalar row budget per
document and one PDF covering its complete coefficient-row layout. Uniform,
epsilon-ZTC-derived, donor-derived, and composed PDFs are instances of the same
relation. The shared weighted-without-replacement prefix/ancestor-closure
reduction preserves causal order and omits rejected descendant intervals before
conditioning value read, transfer, embedding, allocation, and attention.

Metrics align target and reconstruction only through source-authored
`complete_row_positions`. Never reconstruct identity by globally uniquing wide
document/root/address products or retain a per-coefficient comparison table.
Keep row/scalar cardinalities int64 through reduction, quotients and compact
metric columns float64, and histogram accumulation bounded.

Document-local coefficient RMS belongs only to epsilon-ZTC support
significance. Neural `c_in`/`c_out` use the declared population preconditioning
law and exact row foreign key; training value loss is before `c_out`, while
task metrics and synthesis consume values after `c_out`. Do not infer
preconditioning from source name, document values, graph depth, selected
support, or decoder output.

## Ragged training and joint acceptance

> “we are not allowed to construct batches of stacked same-shape tensors. this is prohibited as it is a really stupid data ordering bias with very stupid and very bad effects in gradient descent. fix the coupling of arbitrary features of data ('how many coefficients are in a task') to the composition of a training batch”
>
> — User, 2026-07-29

One physical microbatch is a heterogeneous ragged pack of 320 independently
sampled documents; two covers form the 640-document optimizer batch. Document
IDs and offsets keep causal domains independent. Do not stack or pad same-shape
documents, shape-bucket, repeat headers at carrier boundaries, make physical
capacity task semantics, or derive batch size from source count.

> “i can say tomorrow that all data has to be sampled according to their bouba dimension and kiki dimension and this should work through config chagnes and local changes to the dataset modules involved in sampling data and *nothing else*.”
>
> — User, 2026-07-29

The shared boundary passes opaque source configuration and identities; only the
selected source interprets its sampling dimensions.

Four-source acceptance is one run sampling Haar image, audio chirplet, motion,
and pulse-echo sources uniformly and independently through one model, optimizer,
and policy distribution. There is no source order, quota, coverage filter,
resampling rule, per-source loss weight, learning rate, parameter, or codebook.
Single-source runs are development diagnostics, not joint acceptance.

> “insetad of using a representational scheme so non-redundant and so un-duplicated that training on all 4 in the same batch samplings and training runs is possible and reduces loss on all 4, improves eval on all 4, etc.”
>
> — User, 2026-08-26

## Configuration authority

> “we must for now on have a default model configuration which an specific run or model check must import and override by applying keys on top of the base keys so we never omit important default config lines again thanks”
>
> — User, 2026-08-03

The complete continuous SiT model lives in
`configs/sit_continuous_model_default.json`. Runs import it through the literal
recursive `imports: [{"merge": ...}]` algebra and apply only overrides. Model,
source, population, evaluation, and presentation fragments remain separately
authored. Architecture defaults do not hide in Python `.get(...)` fallbacks or
leaf configurations, and nested overrides do not replace whole backbone maps.

# Generalized-Morton source restoration work tickets

Status: implementation queue, 2026-08-29.

Implementation state: S1-S10 and S12 are restored. S11 now retains truthful
packet-boundary counts for coefficient rows/scalars/input bytes omitted from
encoder conditioning, while the supervised target remains complete. The
source-read portion of S11 is not credited: no current source advertises a
pre-analysis coefficient-row-to-container-byte-range relation, and procedural
sources have no container ranges. That prerequisite must be supplied by a
self-describing coefficient archive/source-service contract before source I/O
can be suppressed. S13 remains pending committed-path evidence.

## Objective

Restore the architecture in which each selected source owns its exact basis
analysis, task addresses, synthesis, metric relation, and presentation choice,
then supplies one explicit coefficient document to the shared causal
product-refinement lowering. Preserve the existing mixed-radix,
stage-major generalized-Morton implementation. Delete the replacement in
which a shared dense-field function chooses a Fourier/Haar basis from `T` and
silently changes graph rank from `R` to `R + T`.

The recovery marker is commit `2716a677`. It is a semantic donor, not a tree
to restore wholesale: the kind-free lowering rename and the independent
empty-support metric correction are retained, obsolete probes remain deleted,
and current authority documents control normalization, publication, batching,
and evidence.

## Invariants common to every ticket

- No pytest invocation and no new, restored, copied, renamed, or generated
  test, probe, fixture, or assertion-based validation program.
- No source or configuration execution until the entire non-ignored worktree
  has been committed.
- Sources emit exact coefficient values, task addresses, `R` row-ragged
  refinement coordinates, stages, root spans, `T`-wide temporal keys, axis
  records, and literal stage/event schedules before shared lowering.
- `T` partitions support axes and contributes root availability keys. It does
  not select a basis, evaluator, metric, synthesis, or presentation function.
- Runtime channel/scalar width remains coefficient codomain width and never
  contributes refinement axes, Morton digits, graph branches, or attention
  length.
- The shared lowerer preserves source task addresses and only canonicalizes,
  constructs the occupied prefix graph, and gathers the resulting causal row
  order.
- Published outputs remain limited to documents/second, loss,
  `d_loss/d_second`, MSE, channel-histogram-KL generalization, and selected
  source-form target/reconstruction/`4 * difference` media.

## Ticket queue

### S1 — Restore pure-data source cases and configuration operands

Own only `src/data/task_basis_source_case.py` and the four source configuration
fragments. Restore source-selected Haar, complex audio chirplet,
finite-product motion chirplet, and finite-product pulse-echo cases and all
literal basis operands. Do not modify transform implementations.

Acceptance: configuration declares the exact source basis; audio again carries
three window/hop families and its assignment law; motion is `R=3,T=1`; pulse
echo is `R=4,T=2`; no configuration advertises a rank that shared analysis
later expands.

### S2 — Restore Haar coefficient documents

Own the Haar coefficient type/source/policy/task-basis modules. Reconnect the
source-owned orthonormal Haar relation to the kind-free shared lowerer while
preserving exact `(basis_round,row,column,orientation)` addresses, mandatory
coarse roots, declared geometry, statistical population coordinates, task
metrics, and inverse source form. Do not add another public facade.

### S3 — Restore audio coefficient documents and donor integration

Own audio autoencoding orchestration and necessary audio-module adjustments.
Reconnect the complete three-family, source-assigned complex chirplet frame to
the shared lowerer. Restore exact addresses, source provenance, generator
swizzle, Opus donor evidence/rate observations, population coordinates, and
canonical-dual synthesis. Do not restore `audio_chirplet.py`, duplicate frame
implementations, or probes.

### S4 — Restore audio task and secondary metric relation

Restore task-space support/value/rate measurement over exact audio chirplet
coordinates, donor/epsilon observations, channel/complex-part histograms, and
decoded-header canonical-dual waveform/log-mel secondary measurement. Expose
only the currently permitted reports.

### S5 — Restore motion source-owned documents

Restore the finite-product motion source with block extents `(4,8,8)`, chirp
rates `(0.125,0,0)`, temporal root extent `(2)`, physical spacing, exact task
addresses, `R=3,T=1`, source synthesis, and coefficient-time metric relation.

### S6 — Restore pulse-echo source-owned documents

Restore the finite-product pulse-echo source with block extents `(4,8,2,2)`,
chirp rates `(0.125,1,0,0)`, temporal root extents `(2,2)`, physical spacings,
exact task addresses, `R=4,T=2`, two-coordinate availability, synthesis, and
two-axis coefficient-time metric relation.

### S7 — Restore source-declared population identities

After rereading normalization authority, bind every complete row to its exact
source-declared statistical-class/resolution-band foreign key and fixed corpus
RMS. Document-local support RMS remains epsilon/ZTC-only. Never derive network
normalization from refinement stage, source name, selected support, or output.

### S8 — Restore explicit source-selected presentation

Keep genuinely shared rendering laws in one implementation, but select the
source synthesis/presentation function at configuration integration. Remove
`(T,R,C)` dispatch, generic coefficient atlases, extra trajectory families,
and target-side decoded-header bypasses. Use decoded metadata for synthesis
operands and publish only the permitted report/media set.

### S9 — Reconnect the one header and integration dispatcher

Own `src/data/header.py` and `codec/task_basis_source_operations.py`. Route
the pure-data source cases to source-owned analysis, metric, synthesis, and
presentation functions while keeping model-facing rows basis-neutral. Delete
`declared_documents.py`, `declared_document_autoencoding.py`, and
`field_sources.py` in a separate labeled removal commit. Retain the kind-free
`document_lowering.py` implementation with no claim that `T` chooses a basis.

### S10 — Repair complete-row identity namespaces

Keep the source-authored complete-row ordinal document-local and immutable
through selection and packing. Represent physical packed positions separately.
Decoder scatter and task metrics join through `(document, local complete-row
ordinal)` without reconstructing identity from global address sorts or
repeatedly rebasing it.

### S11 — Connect descendant rejection to early materialization

Use the existing rejected descendant node/coefficient intervals to suppress
source byte-range reads, pinned transfer, embedding, sequence allocation, and
attention work before the selected body is materialized. Retain compact skip
counts/bytes through the normal metric path; do not add a standalone probe.

Current boundary: selected rows already exclusively drive coefficient
preconditioning, H projection, content-sequence allocation, and content
attention. Packet metrics name only those conditioning omissions. Complete
source values are still analyzed and retained as the supervised target, so
neither their storage nor their source-container bytes are reported as saved.
Completing pre-read suppression requires source-authored coefficient archive
byte ranges available before payload analysis; adding a second inferred map
inside the shared lowering is not an admissible substitute.

#### S11 follow-on queue: control-first coefficient archives

These tickets are sequential except where an explicit parallel wave is named.
The existing `DatasetDescriptor`, `DatasetByteRange`, range transport,
`ProductRefinementIndex`, rejected descendant intervals, and document-local
complete-row ordinals remain authority and are not reimplemented.

1. **S11.1 — Archive envelope and value-free control relation.** Add one
   NamedTuple-only `coefficient_archive.py` defining a versioned manifest,
   control-tensor directory, per-document fixed-stride coefficient payload
   extents, exact source/configuration basis-contract digest, population
   coordinates, graph fields, row energy, source-owned synthesis operands,
   and stable local-ordinal-to-byte-range lowering. Dataset descriptors own
   content identity and digest; archive metadata never selects a model path.
2. **S11.2 — Source-owned archive construction.** Add the common archive
   writer/builder and named structural-match integration operations. Each of
   Haar, audio chirplet, motion chirplet, and pulse echo authors its exact
   control/synthesis records; the common writer serializes already-lowered
   causal rows unchanged. No shared source-kind field or behavior registry is
   admitted. This depends on S11.1.
3. **S11.3 — Value-free policy and closed-loop frontier planning.** Split the
   current rejection reduction into one planner consuming layout, graph,
   archived row energy/policy operands, and the generic policy, then bind
   selected values afterward. Separate target-free epsilon-ZTC execution from
   supervised targets and advance candidate edges only from the accepted
   causal prefix. Existing rejected descendant intervals produce the compact
   accepted payload plan. This depends on S11.1.
4. **S11.4 — Three-way source adapter wave.** In parallel, implement audio,
   Haar, and finite-product motion/pulse archive adapters. Each validates its
   own archive-native transform metadata, reads selected ranges through the
   generic dataset service, and reconstructs exact addresses/provenance. A
   procedural source may selectively compute rows only when its transform
   supports that operation and otherwise reports no raw-byte omission. This
   depends on S11.2 and S11.3.
5. **S11.5 — Separate inference conditioning from complete training target.**
   Make the encoder packet consume a value-free output layout plus selected
   conditioning rows. Keep complete targets in a distinct source-side training
   product and fetch or bounded-stream their complement at the loss/evaluation
   continuation. Reused selected rows are not fetched twice. With the current
   complete-row objective, complement bytes are deferred rather than saved.
6. **S11.6 — Range receipts, artifact cutover, and joint evidence.** Retain
   actual archive-control bytes, selected-conditioning bytes, deferred-target
   bytes, total fetched bytes, coalesced request counts, transfer timing, and
   peak target residency through the normal source/task metric path. Only a
   truly unrequested range may be called a source-container byte saving.
   Export all four immutable archives, publish verified replicas, switch the
   four source fragments together, and exercise the existing joint
   training/evaluation path. No standalone probe is introduced.

The hard semantic boundary is explicit: online supervised training cannot
reduce total target I/O while its loss and metrics require every complete row.
Control-first archive inference can avoid rejected coefficient payload reads;
training can defer them and reduce encoder work or peak residency. Raw waveform
or procedural-field byte savings do not follow from coefficient rejection when
the source transform has overlapping/global support.

### S12 — Restore sanctioned policy and execution configuration

Reconcile the changed training fragments with the declared epsilon/tail policy
family, independent uniform source selection, one ragged 320-document physical
microbatch, and a 640-document optimizer batch. Source count never participates
in optimizer arithmetic.

### S13 — Existing-path end-to-end evidence

After every implementation/configuration change is committed, use only the
existing joint deployment/evaluation paths. Required evidence covers all four
sources in one model/optimizer/policy distribution, exact task bases and
addresses, literal `R/T/C`, causal stage/root/Morton order, ancestor-closed
skipping, task-space MSE and histogram KL, named post-synthesis errors, and
selected source-form media. Accelerator execution additionally requires the
Mac-side retention contract and complete initial/middle/final receipts.

## Three-agent cadence

1. `S1`, `S2`, `S3`.
2. `S4`, `S5`, `S6`.
3. `S7`, `S8`, `S9`.
4. `S10`, `S11`, `S12`.
5. `S13` plus matched focal/enclosing code-homology review.

Each batch owns non-overlapping files, merges into one inspected commit, and
does not execute repository source/configuration before that commit.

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

### S11 — Realize the complete-row PDF under one scalar budget

`S11` is a ticket identifier, not a coefficient count or interface arity. The
selection input has exactly two semantic fields: one scalar coefficient-row
budget and one PDF aligned with every row of the already-analyzed complete
coefficient tensor. Uniform, epsilon-ZTC-derived, donor-derived, and other
complete PDFs use this same reduction.

The reduction samples weighted proposals without replacement independently
inside each document, charges a graph node and its complete row group when its
first proposed descendant activates it, closes through mandatory nodes and
ancestors, and retains the longest proposal prefix whose closure fits the
budget floor. The first activation group that would exceed the budget ends the
prefix. Selected rows are then gathered in their existing causal
coarse-to-fine generalized-Morton order.

Complete coefficient analysis precedes this selection. Therefore S11 makes no
claim about avoiding source reads or transform work. Its materialization
boundary is the selected coefficient transfer, neural preconditioning,
embedding, sequence allocation, and attention relation. Rejected descendant
intervals are compact evidence of that downstream omission; they are not a
second inferred archive-byte map.

### S12 — Restore sanctioned selection and execution configuration

Reconcile training fragments with the exact complete-row-PDF plus scalar-budget
contract, independent uniform source selection, one ragged 320-document
physical microbatch, and a 640-document optimizer batch. Replay identity is an
execution receipt, not a third selection field. Source count never participates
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

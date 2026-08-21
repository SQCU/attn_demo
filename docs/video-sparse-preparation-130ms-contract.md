# Sparse video preparation: 130 ms contract

## Target relation

One planned horizon contains 16,384 requested frames.  It must become bounded,
rejection-sampled `PackedSparseHaarCoefficients` in at most 130 ms on one RTX
5090-class preparation accelerator.  The coefficient budget is at most 767
physical Morton bricks per document.

The execution grain is eight 2,048-document superwindows.  A 128-document
trainer batch is a zero-copy range of one completed superwindow; it is not a
decoder launch or allocation grain.  With double buffering, every pipeline
leaf must accept a new superwindow within 12 ms.  Pipeline fill and drain have
at most 34 ms total, giving an eight-window makespan of at most 130 ms.

The contracts below describe implementation admission.  A leaf that has the
right output but violates its service time, storage, synchronization, or
composition contract is unfinished.

## Admission rule

Every independently callable leaf is reviewed against the same five-line
rubric before its implementation is admitted:

1. **Relation:** exact input tensors, exact returned tensors, and which device
   logical terminal owns liveness.
2. **Necessary work:** the scans, scatters, reductions, lookups, or codec
   dependencies that the mathematical result actually requires.
3. **Forbidden work:** materializations, traversals, copies, synchronization,
   specialization, or source-specific behavior which does not affect that
   result.
4. **Roofline:** bytes moved, useful operations, minimum resident width, and a
   latency/throughput bound derived from the selected accelerator.
5. **Acceptance:** the one complete source-to-coefficient execution which must
   meet both the semantic relation and the roofline.  A build, import, syntax
   check, isolated microbenchmark, or correct partial relation is not this
   acceptance.

The status of a composition is the minimum status of its leaves.  A faster
packet reader does not make an unprepared publication path complete; a correct
sample relation does not make a batch-triggered decoder a superwindow source.
No partial receipt is promoted to the complete-path bandwidth number.

Current implementation review, before the next end-to-end execution:

| independent function | relation/storage review | complete-path admission |
|---|---|---|
| `compile_direct_video_source_plan` | tensor relation; no sample loop | pending |
| `read_access_unit_demand_out` | coalesced async extent relation | pending |
| `stage_access_unit_demand` | counted syntax ring | pending |
| `compile_avc_sample_demand_out` | compact keys/hash; no quadrant carrier | pending |
| `reconstruct_avc_sparse_sample_program_out` | rejected: materialized residual/sample carriers plus serial packet-depth × spatial-wave execution | rejected |
| `compile_avc_moment_demand_out` | batch-local moment contributions | pending |
| `publish_avc_sparse_coefficients_from_samples_out` | shared Haar/ZTC/rejection | pending |
| `prepare_video_sparse_publication` | one logical batch into one of two borrowed arenas | pending |
| `issue_sample_superwindow` | rejected transitively by sample reconstruction | rejected |
| `stage_batch` / `retire_batch` | issues one publication and waits by stream event | pending |

“Pending” means the source code has the required relation but has not passed
the sole complete 16,384-frame execution below.  A future “rejected” entry
means the calling context violates the rubric and must be changed before that
run; it cannot be hidden by a locally successful leaf.

The 2026-08-21 execution at commit `2d3fa579a` passed AOT loading, configured
dtype construction, bounded publication ownership, and causal-span program
allocation, then exceeded 90 seconds inside source execution without a
complete-horizon receipt. It was terminated and supplies no bandwidth number.
Static inspection identifies the rejected leaf above: reconstruction retains
capacity-sized residual and sample relations and advances each demand through
packet depth and every spatial wave serially. No downstream leaf can compensate
for that program structure.

The implementation may not promote a locally timed leaf to “accepted.”  The
only promotion event is the complete execution below.  In particular,
construction of a reusable slot and successful AOT loading are implementation
prerequisites rather than performance receipts.

## 1. Future relation compiler

Function: `compile_direct_video_source_plan`.

- Input: the complete future sample-identity tensor, coefficient budgets, the
  media index, and measured machine properties.
- Output: one tensor relation containing sample-to-access-unit,
  access-unit-to-program, superwindow, encoded-extent, and final-presentation
  permutations.
- Work: vectorized sort, scan, segmented reduction, and indexing.  There is no
  Python iteration over samples, access units, programs, or superwindows.
- Presentation: a resident program key is `(bounded future window, media)`.
  Causal decode-span starts are demand coordinates inside that program, so the
  independent spans in one 2,048-document future window execute together and
  fill the accelerator. Trainer rows sharing a span reuse one demand; spans do
  not merge their dependency closures merely because they share a resident
  program. Decode sorting may reorder transport work, but it may not assign one
  trainer batch to an unrelated media program or substitute decode order for
  presentation order.
- Storage: O(samples + distinct access units + superwindows).  The horizon is
  never copied into a physical decode or coefficient arena.
- Synchronization: host-only planning over host operands; no device scalar
  read and no accelerator synchronization.
- Budget: at most 3 ms per 16,384-sample horizon.

## 2. Encoded extent submission

Function: `read_access_unit_demand_out`.

- Input: the compiler's coalesced encoded extents and one borrowed pinned-byte
  slot.
- Output: one deferred arrival containing exact byte and packet terminals.
- Work: one native batched positioned-read submission per coalesced extent
  relation, not one call per packet and not one call per trainer batch.
- Storage: exactly two reusable pinned byte/offset slots.  No temporary files,
  archives, decoded RGB surfaces, or per-packet Python objects.
- Synchronization: submission never waits.  Slot completion is consumed only
  by the dependent H2D stage.
- Budget: one 2,048-frame superwindow every 8 ms, including H2D.  Effective
  bandwidth is limited only by the measured storage or PCIe roofline.

## 3. Syntax-program lowering

Functions: `stage_access_unit_demand` and `lower_avc_serial_program_out`.

- Input: one encoded-byte arrival plus the compiled access-unit relation.
- Output: a counted AVC syntax/topology program in one resident ring slot.
- Work: one device work queue over all ready slices/access units.  CABAC order
  remains serial within a slice; independent slices are resident together and
  processed in parallel.
- Storage: two grow-only program slots sized from the two program operands
  being executed, never from the entire horizon.
- Synchronization: CUDA event dependencies only.  Ordinary claiming cannot
  call `synchronize`, `item`, or copy a status scalar to the host.
- Budget: one 2,048-frame superwindow every 12 ms.

## 4. Moment-query relation

Function: `compile_avc_moment_demand_out`.

- Input: queried Morton bricks, image geometry, and the resident program's
  packet identities.
- Output: counted query-to-macroblock contributions and unique macroblock
  keys.
- Work: parallel count, segmented scan, scatter, and radix unique.  No thread
  serially traverses all macroblocks intersecting a query.
- Storage: O(queried quadrants + actual contributions + unique macroblocks).
  There is no `documents * scales * image_macroblocks` allocation.
- Synchronization: device logical terminals remain authoritative.
- Budget: at least 300 million contribution rows/s and no more than 6 ms per
  superwindow.

## 5. Dependency and sparse sample reconstruction

Function: `reconstruct_avc_sparse_sample_program_out`.

- Input: the counted unique macroblock relation and the resident syntax
  program.
- Output: counted residual/sample rows needed by those queries.
- Work: keyed dependency closure, segmented wave ordering, residual assembly,
  and sample reconstruction over live rows only.
- Storage: O(actual dependency rows).  A
  `packet_capacity * macroblocks_per_packet` sample-row tensor is forbidden.
- Synchronization: no host terminal read between closure waves or before
  moment evaluation.
- Budget: no more than 10 ms per superwindow.

## 6. Haar, ZTC, and rejection publication

Function: `publish_avc_sparse_coefficients_from_samples_out`.

- Input: counted sample rows, the shared Haar functional, and the caller's
  compiled rejection predicate/measure operands.
- Output: one `PackedSparseHaarCoefficients` relation with at most 767 rows per
  document and one device logical terminal.
- Work: moment evaluation, sparse Haar production, ground-truth ZTC, and
  rejection sampling are composed public functionals.  No source-specific
  transform or rejection implementation is admitted.
- Storage: at most 1,570,816 coefficient rows per 2,048-document slot.  Two
  float32 slots occupy at most 1.81 GB at the current 576-byte physical row
  width; unused capacity has no semantics.
- Numerics: coefficient dtype is selected once from source configuration at
  source construction and carried explicitly into the publication arena.  An
  address, topology, or control tensor may select a device but never a
  coefficient dtype.
- Synchronization: device-to-host movement is limited to asynchronous compact
  reporting arrivals after publication.
- Budget: at least 200 million coefficient rows/s and no more than 8 ms per
  superwindow.

## 7. Source presentation

Functions: `stage_batch`, `retire_batch`, and `release_batch`.

- Input: a compiled superwindow and its completed coefficient arrival.
- Output: zero-copy 128-document ranges in the compiler's requested order.
- Work: tensor views and event ownership only.  The source presentation layer
  does not search, allocate, decode, reconstruct, compact, or inspect status.
- Storage: two superwindow slots plus O(superwindows) compact descriptors.
- Synchronization: `stage_batch` and `retire_batch` contain no host wait.
  Consumers return ownership by recording one event.
- Budget: less than 1 ms of total CPU dispatch per 16,384-frame horizon.

## 8. Publication issuance

Function: `prepare_video_sparse_publication`.

- Input: one logical trainer publication, one resident sparse-sample program,
  and one optional prior arena of the same physical signature.
- Output: one counted coefficient relation in the borrowed arena.
- Work: invoke the imported query, moment, Haar, ZTC, and rejection leaves once
  for the requested publication. No source behavior is reimplemented here.
- Storage: exactly two 128-document physical publication arenas for the source,
  selected by consumer parity. The sixteen publications associated with one
  2,048-document sample program never coexist as coefficient tensors.
- Forbidden: publication-program unrolling, storing every future coefficient
  result, a runtime loop inside the leaf, inline source-specific transforms, or
  allocation caused by a changing logical count within the physical bound.
- Budget: less than 1 ms per 128-document publication after overlap.

## 9. Physical slot issuance

Function: `issue_sample_superwindow`.

- Input: one compiled resident-program ordinal and one of two physical ring
  parities.
- Output: the complete keyed sample relation for that program plus one
  readiness event. Coefficient publications remain downstream borrowed views.
- Work: reuse the prior parity's query, sample, moment, Haar, ZTC, and rejection
  arenas whenever the plan-derived physical signature is unchanged.  Packet
  capacity comes from the exact maximum future demand for that parity, not the
  current logical packet count.
- Storage: exactly two grow-only physical slots.  Program ordering is compiled
  from global media/decode order across the whole future horizon, rather than
  restarting grouping at every trainer-window boundary.
- Forbidden: allocation at trainer-batch grain, reconstruction at presentation
  time, speculative horizon-sized coefficient storage, or changing program
  identity to suit an allocation.
- Budget: one complete program must enter the pipeline every 12 ms; ordinary
  same-signature reuse performs no device allocation.

## Composition acceptance

The public source path is complete only when it performs, by import and call:

```
compile future relation
-> submit coalesced encoded extents
-> lower counted syntax program
-> compile counted moment relation
-> reconstruct counted sparse samples
-> shared Haar/ZTC/rejection publication
-> zero-copy trainer ranges
```

There is one implementation of every arrow.  A benchmark-only producer,
publication-only shortcut, resident full-sample cache, RGB detour, or alternate
source-specific Haar path is a different task and does not satisfy this
contract.

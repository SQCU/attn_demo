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

## Reverse roofline from a 128-document consumer

The consumer cadence supplies a useful lower-bound construction independently
of any particular video-codec implementation.  At 30,000 documents/s, one
128-document publication is due every 4.267 ms and one 2,048-document
superwindow lasts 68.267 ms.  The superwindow therefore feeds exactly sixteen
publications.  It is a scheduling and dependency-reuse interval, not a tensor
containing 2,048 decoded frames.

For the current sparse coefficient ABI, a typical 548-row document with a
384-byte physical row produces 25.69 MiB per 128-document publication, or
6.31 GB/s.  The admitted maximum of 767 rows with a 576-byte physical row
produces 53.93 MiB per publication, or 13.25 GB/s.  These are respectively
0.35% and 0.74% of the RTX 5090's 1,792 GB/s memory-bandwidth roof.  Charging
eight times the output bytes for input reads, moment accumulation, ZTC
measures, rejection, compaction, and output stores still consumes less than
6% of that roof.

The same bound in SM work is also small.  The RTX 5090 has 170 SMs and a peak
FP32 rate of approximately 104.8 TFLOP/s.  Eight SM-equivalents provide about
21 billion peak operations during one 4.267 ms interval; sixteen provide
about 42 billion.  At the maximum 98,176 coefficient rows per publication,
even eight SM-equivalents leave approximately 214,000 peak operations per
row.  Direct address calculation, moment accumulation, sparse-tree measures,
segmented reduction, sampling, and compaction are far below that allowance.
They do not require tensor-core generation instructions.

Consequently, a credible first resource envelope for the publication service
is 8--16 SM-equivalents, or 4.7--9.4% of the SM array, with less than 1% raw
output bandwidth and less than 6% conservatively charged memory traffic.  This
is a scheduling resource bound, not a requirement to pin named physical SMs.
A bounded persistent grid may be distributed across the die while imposing
the same occupancy burden.  It must not use a cooperative launch that reserves
the whole GPU.

The 30,000-document/s calculation is a feasibility lower bound.  The complete
16,384-document/130-ms contract above is stricter: after fill and drain it asks
the pipeline to initiate a superwindow approximately every 12 ms.  Both rates
use the same program decomposition; the latter merely removes most of the
available slack.

## The two asynchronous functions

The upstream operation compiles compressed temporal state and future demand:

```
prepare_superwindow_2048(
    encoded_extent_arrival,
    frame_queries[2048],
    coefficient_budgets,
    rejection_measure,
    rejection_predicate,
    rng_state,
) -> Deferred[SuperwindowProgram]
```

`SuperwindowProgram` is a counted device relation containing shared packet and
syntax state, temporal dependency closure, presentation-to-program
permutations, 2,048 query descriptors, sixteen publication descriptors, and
device progress terminals.  It may retain reconstructed sample or moment rows
that are actually shared by live queries.  It never contains 2,048 RGB
surfaces, 2,048 coefficient tensors, sixteen simultaneous publication
carriers, Python frame objects, or a dense frame-capacity validity mask.

The downstream operation borrows one of two stable physical coefficient arenas:

```
publish_next_128(
    superwindow_program,
    publication_ordinal,
    output_slot,
) -> DeferredArrival[PackedSparseHaarCoefficients]
```

Its body resolves the next 128 query descriptors against already resident
state, accumulates their requested moments, invokes the shared sparse Haar,
ground-truth ZTC, and compiled rejection functionals, compacts at the caller's
budget, and publishes the device logical terminal.  The consumer waits on the
ready event in its own device stream, takes a zero-copy view, and records a
reuse event when finished.  No host thread waits for either event.

The steady composition is:

```
superwindow A:  publish A0 A1 ... A15
superwindow B:       read -> lower -> dependency/query preparation
output slots:    fill 0 / consume 0 / fill 1 / consume 1 / ...
```

Superwindow B must be ready before publication A15 retires.  At the
30,000-document/s cadence, a 50-ms preparation target leaves approximately
18 ms of superwindow-switch slack.  A 3-ms publication target leaves
approximately 1.27 ms of slack inside each 4.267-ms consumer interval.

## What is and is not difficult

The 128-document publisher is mechanically narrow once its operands are
correct.  Its real implementation obligations are:

- keep physical arena capacity separate from the device logical row terminal;
- distribute ragged rows and documents without serial per-document work;
- preserve stable document/scale/Morton order through sampled compaction;
- carry counter-based sampling state without a host read or alternate argmax
  path;
- make ready/reuse ownership and backpressure device-event relations; and
- keep dependency reconstruction, entropy parsing, allocation, and source
  dispatch outside the publication body.

None of these obligations implies a large computation.  A publisher that
misses 4.267 ms because it parses video syntax, walks reference graphs,
allocates by logical count, launches per document or per scale, or waits on
the host has absorbed an upstream responsibility and is wrongly composed.

The superwindow producer contains the substantive decoder work:

1. Entropy syntax has true serial order within a codec slice or equivalent
   coding partition.  The implementation must expose parallelism across all
   independent partitions, access units, streams, and future queries rather
   than serialize the complete superwindow.
2. Random presentation queries must be converted into a shared temporal
   reference closure.  Decode order and trainer presentation order differ;
   the compiler must execute in dependency order and return descriptors in the
   sampled order without copying the results.
3. Motion compensation, interpolation, chroma rules, edge extension, and
   in-loop filters enlarge a spatial query into exact neighboring sample
   dependencies.  These rows must be counted, deduplicated, and shared before
   reconstruction rather than discovered separately for every output frame.
4. Encoded byte extents must be coalesced and prefetched far enough ahead that
   storage and PCIe latency are hidden by the current superwindow.  This is an
   asynchronous extent relation, not a sequence of per-frame reads.
5. Irregular dependency DAGs and slice sizes require a persistent device work
   queue or equivalent wide scheduling relation.  One CTA, warp, or Python
   object per video is not sufficient load balancing.
6. Worst-case inter prediction can expand a sparse output query into a broad
   reference closure.  Compression alone does not prove that every requested
   frame admits sparse decode work.  The 2,048-query window makes shared work
   visible and amortizable; it does not license dropping required reference
   samples or pretending the closure is sparse.

Thus the hard boundary is exact, shared, future-aware dependency resolution.
The superwindow producer turns an irregular compressed temporal program into a
counted resident relation.  The publisher turns a range of that relation into
the already-standard sparse coefficient ABI.  Conflating them recreates the
batch-triggered decoder whose serialization and materialization made the
earlier source a sham trainer.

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

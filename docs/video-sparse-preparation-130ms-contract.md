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

The first version of this contract called the remaining work "genuinely
difficult" and placed random-query scheduling inside the superwindow producer.
That assigns authority too late.  The media files and their seek indices live
on the host side of the storage boundary.  A long-horizon host planner must
choose physical retrieval and decode order before compressed work is submitted
to the accelerator.  The device is not asked to discover filenames, issue
seeks, or decide which video should be read next.

### Host future-schedule compiler

The sampler first emits a long future relation in the trainer's required
presentation order.  The host planner joins that relation against a media
index and emits a different physical execution order:

```
future sampled identity
-> (media, presentation time, consumer batch, output ordinal, deadline)
-> indexed seek anchor and compressed byte extents
-> sort/coalesce by (media, anchor, decode position)
-> deadline-constrained decode programs
-> inverse permutation back to (consumer batch, output ordinal)
```

Everything except each 128-document consumer deadline may be reordered to
maximize contiguous reads, shared seek anchors, reference reuse, and large
device submissions.  The sixteen batches represented by a 2,048-query window
need not appear contiguously in decode order.  Their results become visible in
consumer order only through the inverse permutation and readiness terminals.

The scheduling objective is locality subject to deadlines, rather than either
pure trainer order or pure file order.  One useful form is an earliest-deadline
frontier whose candidates are scored by additional seek distance, encoded
extent contiguity, already-resident media program, and reference-anchor reuse.
It may pull later-batch work forward whenever doing so cannot delay an earlier
128-document publication beyond its due time.

### Lazy persistent seek IR

Containers and bitstreams already contain much of the information needed to
locate samples, but the useful query relation may not initially exist in the
form required by this scheduler.  Index construction is therefore lazy and
asynchronous.  Encountering an unindexed extent schedules index work without
blocking the current consumer; completed index rows are retained for later
queries of the same media.

The retained IR contains only seek and decode structure: presentation/decode
timestamps, byte extents, random-access or recovery anchors, coding-partition
offsets, reference identifiers available before sample reconstruction, and
codec/geometry parameters.  It is neither a coefficient archive nor a decoded
frame cache.  Sorted tensor columns permit `searchsorted`- or tree-shaped
anchor lookup rather than rescanning the video for every future sample.  Index
updates append or merge complete relations; they do not create one host object
per frame.

### Accelerator program

After host planning, the accelerator receives only:

- one pinned/device compressed-byte arena and counted extent offsets;
- counted coding-partition descriptors and preselected seek anchors;
- output query, budget, deadline, and consumer-slot relations;
- the inverse presentation permutation; and
- stable scratch arenas and device logical terminals.

Most device work is ordinary parallel data movement and linear algebra over
those relations:

1. Entropy states advance independently across all available coding
   partitions.  Prefix state within one entropy partition is a real
   dependency, but it is hidden behind breadth from many partitions, media,
   anchors, and future queries.
2. Reference edges are joined, uniqued, counted, scanned, and evaluated in
   topological waves.  A wave is a scatter/gather and segmented-reduction
   program; it is not a Python traversal or one launch per frame.
3. Motion and filter neighborhoods are generated as contribution rows, radix
   joined to resident reference tiles, and reduced.  Query expansion is a
   tensor relation, not an object graph.
4. Reconstructed contributions are scattered directly into the moment/Haar
   interface and then through the shared ZTC/rejection publisher.  Batch order
   is restored only by indexed output placement.

The remaining constraints are concrete rather than mysterious:

- **Width:** each submission must contain enough independent entropy states
  and dependency rows to keep the assigned SM fraction occupied.  The
  long-horizon schedule provides that width.
- **Dependency depth:** a referenced sample cannot be evaluated before its
  reference.  Breadth hides this latency, while a counted device frontier
  advances the ready waves.
- **Exact closure growth:** a sparse requested output can require a broad set
  of reference tiles.  The union is measured after syntax lowering.  Dense
  regions of that union may be processed as contiguous tiles without changing
  the output task; sparse regions remain gathered.  This is a physical
  execution choice over one relation, not a second decoder.
- **Lifetime:** reference tiles live only until their last compiled consumer.
  The program carries last-use ordinals so a fixed arena can be recycled
  without retaining a 2,048-frame tensor.
- **Head-of-line freedom:** programs execute out of presentation order, but
  every 128-document slot has a deadline and a readiness counter.  One slow
  media span may not prevent unrelated completed slots from being consumed.
- **Bounded residency:** two encoded/program superwindow slots and two
  128-document publication slots are sufficient.  The future schedule and
  lazy index may be much larger because they are compact host relations rather
  than decoded device data.

The hard part, insofar as there is one, is maintaining these ownership,
deadline, and dependency relations without collapsing them into per-frame
control flow.  The arithmetic itself is scans, joins, scatter/gather,
interpolation, segmented reductions, and compaction.  Conflating host media
scheduling, device dependency evaluation, and 128-document publication
recreates the batch-triggered decoder whose serialization and materialization
made the earlier source a sham trainer.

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

The acceptance of a composition is the minimum acceptance of its leaves.  A faster
packet reader does not make an unprepared publication path complete; a correct
sample relation does not make a batch-triggered decoder a superwindow source.
No partial receipt is promoted to the complete-path bandwidth number.

Current implementation review, before the next end-to-end execution:

| independent function | relation/storage review | complete-path admission |
|---|---|---|
| `compile_direct_video_source_plan` | tensor relation; no sample loop | pending |
| `read_access_unit_demand_out` | coalesced async extent relation | pending |
| `stage_access_unit_demand` | counted syntax ring | pending |
| `compile_avc_sample_demand_out` | compact query-root keys/hash; no quadrant carrier | pending |
| `close_avc_prediction_dependencies_out` | typed device closure over intra/inter/deblock requirements | pending |
| `reconstruct_avc_sparse_samples_out` | compact keyed samples; CTA-local residuals; one execution per superwindow | pending |
| `compile_avc_moment_demand_out` | batch-local moment contributions | pending |
| `publish_avc_sparse_coefficients` | shared Haar/ZTC/rejection | admitted composition |
| `prepare_video_sparse_publication` | one logical batch into one of two borrowed arenas | pending |
| `issue_sample_superwindow` | one compact causal sample program reused by sixteen publications | pending |
| `stage_batch` / `retire_batch` | issues one publication and waits by stream event | pending |

“Pending” means the source code has the required relation but has not passed
the sole complete 16,384-frame execution below.  A future “rejected” entry
means the calling context violates the rubric and must be changed before that
run; it cannot be hidden by a locally successful leaf.

The 2026-08-21 execution at commit `2d3fa579a` passed AOT loading, configured
dtype construction, bounded publication ownership, and causal-span program
allocation, then exceeded 90 seconds inside source execution without a
complete-horizon receipt. It was terminated and supplies no bandwidth number.
That implementation retained capacity-sized residual/sample relations and
replayed causal reconstruction at publication grain.  The current composition
replaces it with query roots, a device dependency closure, CTA-local residuals,
and one compact keyed sample program shared by the superwindow.  It remains
pending until the same complete public-source execution reports a result.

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
  call `synchronize`, `item`, or copy a device scalar to the host.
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

Functions: `close_avc_prediction_dependencies_out`,
`compile_avc_sample_schedule_out`, and
`reconstruct_avc_sparse_samples_out`.

- Input: counted coefficient-query roots and the resident syntax/reference
  program.
- Output: one compact keyed sample relation shared by every publication in the
  superwindow.
- Work: query-root closure through intra, motion/interpolation, and deblocking
  dependencies; count/scan/scatter into packet/spatial waves; exact prediction,
  inverse transform, and deblocking over the selected rows.
- Storage: O(actual dependency closure).  Values are 384 bytes per selected
  macroblock, residuals are CTA-local, and a causal packet without a selected
  dependency owns no sample row.
- Synchronization: no host terminal read between closure waves or before
  moment evaluation.
- Budget: no more than 10 ms per superwindow, amortized across its sixteen
  publications.

## 6. Haar, ZTC, and rejection publication

Function: `publish_avc_sparse_coefficients`.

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
  does not search, allocate, decode, reconstruct, compact, or inspect device
  diagnostics.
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

# Device-resident AVC-to-sparse-coefficient compiler

## Service contract

The source consumes a host-planned future relation of encoded AVC access units
and returns counted sparse Haar/ZTC coefficient documents.  Its scheduling
grain is a 2,048-document superwindow; its consumer grain is a zero-copy
128-document publication.  The target cadence is one publication every
4.267 ms and one new superwindow every 12 ms.  Neither grain is a decoded
frame tensor.

There is one composition:

```
future sample identities
-> coalesced container extents and access-unit order
-> pinned bytes -> resident encoded-byte arena
-> slice headers and typed AVC syntax program
-> bounded Haar child-region queries
-> prediction/residual/filter transition compiler
-> batch-local child moments plus exact nonlinear correction rows
-> shared Haar -> ground-truth ZTC -> compiled rejection
-> counted coefficient documents in presentation order
```

There is no SDK decoder, scalar reference path, RGB surface, coefficient
archive, batch-triggered decode, or full-frame sample ring in this data flow.

## Algebraic program surface

The implementation is a closed transition algebra, not a family of callbacks
whose caller decides what a codec state means.  In ML notation its device
work value is:

```ocaml
type rectangle = { packet : i64; plane : u8; y0 : i32; x0 : i32;
                   y1 : i32; x1 : i32 }

type work =
  | Entropy of cabac_state * slice_address
  | Reference of dpb_state * access_unit_address
  | Moment of query_address * rectangle * weight_program
  | Residual of query_address * transform_address * overlap
  | Predict of query_address * prediction_address * weight_program
  | Correct of query_address * correction_tile_address
  | Reduce of query_address * contribution_span
  | Retire of owned_address

type effect = {
  contributions : counted contribution_relation;
  successors : counted work_relation;
  retired : counted owned_address_relation;
}

val transition : work -> immutable_relations -> arenas -> effect
```

`weight_program` is an algebraic rectangle/stencil operand carried in tensor
columns.  It is not a materialized raster mask.  Prediction applies the
transpose of the admitted interpolation/intra operator to that operand;
inverse transform consumes its overlap; integer rounding, clipping, and
deblocking emit only their exact correction support.  Every constructor has
one implementation and one device tag.  CABAC, reference resolution, moment
propagation, correction evaluation, reduction, and retirement compose by the
returned counted relations rather than calling one another through hidden
control flow.

The six independently reviewable leaves are therefore:

1. container/index extent planning and asynchronous byte arrival;
2. NAL/RBSP/slice/CABAC lowering into immutable syntax relations;
3. DPB/reference-list transition lowering;
4. rectangle-valued prediction/residual adjoint propagation;
5. exact nonlinear correction-tile evaluation and last-use retirement; and
6. source-neutral Haar/ZTC/rejection publication.

Each leaf is an out-variant over caller-owned device relations.  The public
source composes those leaves.  A codec-specific entropy parser cannot own a
Haar sampler; a Haar query cannot own a decoder; and the orchestration layer
cannot substitute an SDK surface, explicit graph, or host traversal.

## Two schedulers, two kinds of order

The host scheduler owns information already available before device work:
media identity, persistent seek rows, recovery anchors, compressed byte
extents, consumer deadlines, and the inverse permutation into trainer order.
It reorders future work to coalesce reads and share causal decode spans.  It
does not parse CABAC, discover device dependencies, construct images, or
choose coefficient support.

The host bitstream artifact has the same narrow boundary.  It owns Matroska
index construction, AVC decoder-configuration parsing, and asynchronous
submission of already-scheduled encoded extents.  NAL indexing, RBSP
extraction, slice parsing, CABAC syntax lowering, reference resolution,
prediction, correction, moments, and sparse publication exist only in the
device transition artifact.  There is no scalar CPU decoder or synchronous
packet-reader ABI beside that path.

The device transition executors own data-dependent codec progress.  Entropy,
reference-list resolution, and closure discovery use a counted MPMC work
relation with device head, tail, outstanding, completion, and status tensors.
A transition is the ordinary typed function

```
transition(state_address, immutable_relations, output_arenas)
-> (emitted_rows, successor_state_addresses, retired_ownership)
```

Device state is numeric tensor data.  Image depth, frame count, slice count,
bit positions, dependency depth, logical terminals, and pointer values are
never Python loop bounds or specialization keys.  Physical queue capacity is
only storage high-water.  Logical liveness is the device terminal.

Reconstruction is not an MPMC *retry* queue.  Its dependencies are already
known after syntax/reference lowering.  The compiler maps every task to
`(demand, codec_rank)`, radix-orders that numeric relation once, and emits one
counted segment per independent demand.  Only the first rank of each demand is
seeded.  Resident warp cohorts execute those ready tasks across all demands;
the last completion in one rank publishes the next rank as successor work.
Each task enters the queue exactly once.  Thus local prediction/filter order
is retained while demand and within-rank spatial width are both exposed,
without global epochs, host launches, busy-waiting warps, or unresolved tasks
circulating behind the whole work relation.

## CABAC and syntax lowering

`lower_avc_serial_program_out` runs one transition state per independent
slice.  The state retains the arithmetic decoder `(bit, range, offset)`, its
460 probability contexts, current QP, preceding macroblock state, motion
state, output reservations, and error position.  One slice advances in true
bitstream order; all admitted slices, media, and decode spans provide the
parallel width.  CABAC's serial dependency is therefore preserved locally
without turning slice or macroblock progress into host control flow.

The persistent CABAC, DPB, and sparse-dependency executors obtain their
resident block counts from CUDA occupancy over their actual compiled kernels
and the selected device.
Worker width is a construction operand retained by the caller-owned workspace;
it is the smaller of the occupancy roof and the blocks needed by the physical
work relation, not a fixed count hidden in a transition program.  Thus adding
independent slices or decode spans can fill the accelerator without launching
idle cohorts or changing CABAC order inside a slice or DPB order inside a span.

The current device syntax program covers progressive, 8-bit, 4:2:0 AVC with
CABAC, one slice group, POC type 0, and the standard scaling matrices,
including:

- I/P/B and skip/direct macroblock syntax;
- 4x4 and 8x8 transforms, intra4/intra8/intra16, and PCM;
- reference indices, motion-vector differences, weighted prediction, and
  spatial direct prediction;
- coded-block patterns, QP deltas, chroma QP, and CABAC residual levels; and
- deblocking parameters and per-macroblock entropy positions.

Streams outside that admitted codec profile fail the single public lowering
operation.  They do not select an alternate decoder.

This boundary is enforced while the decoder configuration is parsed.  A
custom scaling matrix or another POC derivation is not silently skipped and
then interpreted with default inverse-quantization or reference order.  Adding
one of those profiles requires extending the parameter relation consumed by
the same syntax, reference, residual, and publication functionals.

The syntax output is relation-shaped: macroblock topology, prediction rows,
transform rows, coefficient positions/values, slice metadata, reference
metadata, and device logical counts.  Syntax lowering never emits pixels.

## Reference and moment-transition programs

`resolve_avc_reference_program_out` evaluates decoded-picture-buffer state and
reference-list modification as another device transition program.  It emits
resolved slice reference IDs, frame POC/long-term metadata, and reference
lifetimes.  It does not allocate reconstructed pictures.

The coefficient query remains a counted relation of
`(document, scale, Morton ordinal, child rectangle)`.  Morton coordinates are
computed independently and in parallel.  Scale is an operand column, not a
loop or program variant.  A rectangle is never eagerly expanded to one row per
intersecting macroblock merely because downstream code happens to be written
around macroblock objects.

The first moment transition is therefore rectangle-valued.  One cooperative
group consumes one queried rectangle, inspects all syntax rows intersecting
that rectangle in parallel, and returns another rectangle.  If every
intersected syntax row denotes the same exact integral, unweighted,
zero-residual, filter-identity translation, the transition changes only
`(packet, y0, x0, y1, x1)` and continues through the referenced packet.  It
does not publish macroblock work, reconstruct samples, or allocate a surface.
At the first mixed or nonlinear packet it returns the remaining rectangle to
the correction compiler, which alone may scatter the actually intersected
correction tiles.  Long skip/translation spans consequently cost one compact
rectangle transition per reference hop rather than one sample row per covered
macroblock per frame.

This is the executable distinction between `Moment` and `Correct` in the work
algebra.  CABAC lowering describes prediction, residual, weighting, and filter
programs; it never decides that those programs must be evaluated as pixels.
The adjoint compiler decides which portions remain algebraic.  The correction
evaluator is a terminal leaf for the irreducibly nonlinear support, not a
second decoder selected by a caller.

The transition compiler joins each child rectangle to the already-lowered
syntax relation and emits typed contributions for:

- inverse-transform residual moments;
- intra boundary-sample and constant/planar prediction moments;
- inter motion/interpolation rectangles against resolved references;
- weighted-prediction, rounding, clipping, and deblocking correction terms;
- document square-energy terms; and
- successor transition addresses plus last-use ownership.

The concrete relation ownership is singular:

```
length-prefixed NAL index + RBSP compaction
  -> slice-header relation
  -> CABAC macroblock/prediction/transform/coefficient relations
  -> DPB and resolved-reference relation
  -> rectangle prediction adjoint
  -> counted correction-tile relation
  -> four-child moment relation
  -> shared sparse Haar/ZTC/rejection publication
```

No later leaf reparses entropy syntax, invents a reference identity, chooses a
coefficient address, or interprets a capacity row as live.  The public source
owns the composition and the scheduler owns only deadlines, byte extents, and
presentation permutation.

Program, publication, and presentation ordinals are distinct tensor
relations.  The source consumes the compiler-authored publication ordinal for
each presentation span; it never reconstructs that ordinal from a trainer row
number after media/program reordering.  This is what keeps the selected CABAC
and reference program joined to the samples it actually lowered.

Transform, motion, and rectangular moment terms remain algebraic rows.  Only
the support on which codec rounding, clipping, or edge-filter predicates must
be evaluated becomes sample-valued tile work.  Those correction tiles are
counted by their actual support and retired at their compiled last consumer;
they are not a dense frame, one 384-byte row per rectangle-intersecting
macroblock, or a CSR edge for every predecessor/successor pair.

The relation uses three explicit sample states wherever exact filter samples
are required:

1. `reconstructed`: prediction plus residual before in-loop filtering;
2. `filter-applied`: the row has applied the internal and owned left/top
   edges in AVC order; and
3. `final`: right/bottom edge owners have also retired, so the row is safe as
   an inter-picture reference.

The distinction is program semantics, not a scheduler hint.  Publishing state
`final` directly from the left/top filter task races the right/bottom owners
and is forbidden.  Completion remains `outstanding == 0` on device; a late
requirement atomically requeues its address without a host frontier.

One compiled transition program is constructed once per 2,048-document
superwindow and reused by all sixteen publications.  There is no HBM residual
tensor, per-output-frame surface, `causal_frames * frame_macroblocks` logical
relation, explicit predecessor/successor CSR graph, or publication-time
reconstruction of the same causal span.

The public 2,048-document receipt that produced 13,742,180 unique macroblocks,
226,496,628 graph edges, and 27,203,462 reconstruction tasks is a rejection
receipt for the former rectangle-to-macroblock expansion.  Successful CABAC
completion in that receipt validates syntax lowering; it does not validate
that work decomposition.

The first structural removal after that receipt deletes the explicit
predecessor/successor CSR relation.  Exact dependencies are queried from the
one shared codec dependency functional while closure is compiled.  The final
sample work is then ranked by `(demand, local packet, phase, spatial wave)`;
the rank is a proof of the same dependency order, not a runtime readiness
poll.  This removes the `226,496,628`-edge carrier and its host-visible
grow/replay boundary.  It does not by itself satisfy this document:
rectangle-to-macroblock demand expansion and capacity-sized sample rows remain
until the `Moment`/`Residual`/`Predict`/`Correct` constructors above replace
them.

## Moment and coefficient publication

Each 128-document publication compiles its coefficient addresses into
query-to-macroblock contributions, joins those contributions to the resident
compact sample relation, applies the configured color transform, and reduces
four child moments.  The result is passed by import and call to the same
source-neutral functionals used by every other modality:

```
produce_moment_sparse_haar_candidates
-> stream_sparse_haar_ground_truth_ztc
-> reject_sparse_coefficients
```

The rejection operand owns the complete row budget.  Scale truncation and
epsilon/ZTC truncation are not separate ontology or control paths; both are
ways the compiled predicate assigns survival probability to coefficient
addresses before one counted compaction.

The publication allocator derives its contribution capacity from the literal
budgeted Morton bricks and their power-of-two quadrant spans.  A half-span
smaller than one macroblock intersects at most one macroblock per axis; a
larger aligned half-span intersects exactly `half_span / 16`.  Summing that
bound over the selected bricks replaces the former hand-authored
rows-per-macroblock-scale multiplier.  The same configured row budget is used
to compile candidates and to reject them; there is no hidden half-budget
prefix.

Two coefficient arenas and two encoded/program/sample superwindow slots are
double buffered.  Ready and reuse ownership is carried by CUDA events.  The
consumer receives a zero-copy counted coefficient relation and never observes
capacity padding.

## Allocation and failure boundaries

Every device leaf is an out-variant over caller-owned tensors.  Required
capacity and status are device relations.  Ordinary execution neither calls
`item()` nor synchronizes.  A physical slot may grow and replay only at the
outer superwindow/publication allocation boundary after an actual overflow;
that exceptional event cannot change codec, sampling, or coefficient
semantics.

No function may allocate by dense raster area merely because that is an easy
upper bound.  Required storage is proportional to encoded program rows,
queried coefficient rows, actual dependency closure, compact samples, and the
bounded output budget.  Runtime media depth and scale depth remain data.

## Acceptance

An import, AOT build, leaf timing, or isolated decoded frame is only a build
receipt.  The implementation is accepted through the complete public source:

```
plan future identities
-> submit encoded extents
-> lower CABAC/syntax
-> resolve references
-> compile child-region moment transitions
-> evaluate algebraic contributions and counted nonlinear corrections
-> publish all 128-document coefficient ranges
-> consume them through the ordinary source ABI
```

The receipt must report end-to-end documents/s, rows/s, per-publication
latency distribution, superwindow preparation latency, physical/logical
high-water, and failure status.  Only that receipt can be compared with the
12 ms / 4.267 ms service contract.

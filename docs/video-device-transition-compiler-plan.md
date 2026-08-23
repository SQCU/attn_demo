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
-> query roots -> prediction/deblock dependency closure
-> compact keyed reconstructed macroblocks
-> batch-local child moments
-> shared Haar -> ground-truth ZTC -> compiled rejection
-> counted coefficient documents in presentation order
```

There is no SDK decoder, scalar reference path, RGB surface, coefficient
archive, batch-triggered decode, or full-frame sample ring in this data flow.

## Two schedulers, two kinds of order

The host scheduler owns information already available before device work:
media identity, persistent seek rows, recovery anchors, compressed byte
extents, consumer deadlines, and the inverse permutation into trainer order.
It reorders future work to coalesce reads and share causal decode spans.  It
does not parse CABAC, discover device dependencies, construct images, or
choose coefficient support.

The device transition executor owns data-dependent codec progress.  It is a
counted MPMC work relation with device head, tail, outstanding, completion,
and status tensors.  A transition is the ordinary typed function

```
transition(state_address, immutable_relations, output_arenas)
-> (emitted_rows, successor_state_addresses, retired_ownership)
```

Device state is numeric tensor data.  Image depth, frame count, slice count,
bit positions, dependency depth, logical terminals, and pointer values are
never Python loop bounds or specialization keys.  Physical queue capacity is
only storage high-water.  Logical liveness is the device terminal.

## CABAC and syntax lowering

`lower_avc_serial_program_out` runs one transition state per independent
slice.  The state retains the arithmetic decoder `(bit, range, offset)`, its
460 probability contexts, current QP, preceding macroblock state, motion
state, output reservations, and error position.  One slice advances in true
bitstream order; all admitted slices, media, and decode spans provide the
parallel width.  CABAC's serial dependency is therefore preserved locally
without turning slice or macroblock progress into host control flow.

The current device syntax program covers progressive, 8-bit, 4:2:0 AVC with
CABAC and one slice group, including:

- I/P/B and skip/direct macroblock syntax;
- 4x4 and 8x8 transforms, intra4/intra8/intra16, and PCM;
- reference indices, motion-vector differences, weighted prediction, and
  spatial direct prediction;
- coded-block patterns, QP deltas, chroma QP, and CABAC residual levels; and
- deblocking parameters and per-macroblock entropy positions.

Streams outside that admitted codec profile fail the single public lowering
operation.  They do not select an alternate decoder.

The syntax output is relation-shaped: macroblock topology, prediction rows,
transform rows, coefficient positions/values, slice metadata, reference
metadata, and device logical counts.  Syntax lowering never emits pixels.

## Reference and dependency programs

`resolve_avc_reference_program_out` evaluates decoded-picture-buffer state and
reference-list modification as another device transition program.  It emits
resolved slice reference IDs, frame POC/long-term metadata, and reference
lifetimes.  It does not allocate reconstructed pictures.

`compile_avc_sample_demand_out` maps the complete future coefficient-query
relation to unique `(packet, macroblock)` roots.  Morton coordinates are
computed independently and in parallel.  Scale is an operand column, not a
loop or program variant.

`close_avc_prediction_dependencies_out` expands those roots through exactly
the samples required by:

- intra left/top/top-left/top-right prediction;
- inter motion/interpolation footprints and resolved reference pictures; and
- deblocking neighbors.

The closure is a compact keyed relation.  A late requirement atomically
requeues an existing row; no dependency is lost at the processing/retirement
boundary.  Completion is `outstanding == 0` on device.  No host frontier loop
or device scalar read participates.

## Compact sample reconstruction

The closure is bucketed into packet/spatial waves by one count, scan, and
scatter composition.  `reconstruct_avc_sparse_samples_out` reconstructs only
those keyed macroblocks.  For each live row it:

1. gathers the syntax, reference, and already-ready sample operands;
2. forms inverse-transform residuals in CTA-local shared storage;
3. applies intra/inter prediction and weighted interpolation;
4. performs the required deblocking transition; and
5. publishes 256 luma plus 64+64 chroma samples to the compact key row.

There is no HBM residual tensor and no `causal_frames * frame_macroblocks`
logical relation.  One compact sample program is constructed once per
2,048-document superwindow and reused by all sixteen publications.  The
publication path never reconstructs the same causal span again.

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
-> compile roots and close dependencies
-> reconstruct one compact superwindow sample relation
-> publish all 128-document coefficient ranges
-> consume them through the ordinary source ABI
```

The receipt must report end-to-end documents/s, rows/s, per-publication
latency distribution, superwindow preparation latency, physical/logical
high-water, and failure status.  Only that receipt can be compared with the
12 ms / 4.267 ms service contract.

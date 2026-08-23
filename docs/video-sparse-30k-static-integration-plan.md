# Static admission plan for 30 kHz sparse video publication

## Decision

The next video source implementation is admitted by source-level work and
traffic bounds before it is made runnable.  The current query-expanded path is
not a baseline to tune.  It is an incorrect work decomposition whose public
entry point happens to have the desired return type.

The retained semantic boundary is:

```text
scheduled encoded extents
-> exact AVC syntax and reference relations
-> sparse child moments for budgeted coefficient bricks
-> HaarCoefficientMomentRelation
-> produce_moment_sparse_haar_candidates
-> stream_sparse_haar_ground_truth_ztc
-> reject_sparse_coefficients
-> counted coefficient documents
```

The target is 128 documents every 4.267 ms, or 30,000 documents/s.  A
2,048-document producer superwindow consequently has 68.267 ms to replace
itself while the other slot is consumed.  The earlier 12 ms superwindow target
is useful extra headroom, not a reason to confuse producer and publication
latency.

No isolated frame, scalar decoder, SDK surface, dense raster, archive, or
capacity-padded carrier is an intermediate acceptance target.  The first
runtime worth invoking is the one public composition above after every stage
has passed the static ledger below.

## The static roofline

The current forward-looking configuration has:

```text
D = 128 documents/publication
B = 767 retained coefficient bricks/document
C = 16 cells/brick
R = D * B = 98,176 coefficient bricks/publication
```

The source-neutral coefficient carrier has 3 orientations, 3 channels, and
16 cells per physical row, so its FP32 value payload is:

```text
R * 3 * 3 * C * 4 bytes = 56,549,376 bytes/publication
```

The four-child moment relation is:

```text
R * C * 4 children * 3 channels * 4 bytes
= 75,399,168 bytes/publication
```

At 234.375 publications/s these two useful relations consume only 30.9 GB/s.
Even charging one complete 384-byte sample tile for every macroblock of every
1920x800 requested frame adds 294.9 MB/publication.  Together with addresses,
normalization spans, and several counted compaction passes, a conservative
500 MB/publication envelope is 117.2 GB/s.  This remains a small fraction of a
1 TB/s memory-bandwidth floor.  The service contract is not bounded by HBM
traffic.

The launch geometry is equally permissive.  For `S` SMs at clock `f`, one
publication has `0.004267 * S * f` aggregate SM cycles.  At 170 SMs and
2.4 GHz this is about 1.74 billion SM cycles, or about 17,700 cycles for each
of the 98,176 coefficient-brick CTAs.  A CTA can comfortably evaluate 64
child regions and reduce their moments in that budget when samples are loaded
by tile and reused locally.

The current decomposition instead creates:

```text
R * C * 4 = 6,283,264 query CTAs/publication
6,283,264 + 8,388,608 = 14,671,872 transition rows/publication
```

That leaves roughly 277 aggregate SM cycles per query CTA and 119 per
transition row before doing any actual codec math.  It then loops over packet
depth inside each query, scans physical capacity, sorts physical capacity, and
uses global atomics for the child moments.  No kernel tuning can make that
decomposition satisfy the target.

## Existing leaves that are retained by import and call

The kernel review found the required sparse representation already factored
at the correct boundary:

1. `sparse_haar_moment_relation.py` owns
   `HaarCoefficientMomentRelation`.  It is a zero-copy tuple of child sums,
   normalization spans, document energy/RMS, status, and literal layout
   constants.  Its continuation aliases the same tensors.

2. `sparse_haar_moment_publication_cute.py` owns the shared CuTe projection
   from four child moments to Haar coefficient bricks.  Its useful launch
   geometry is one 256-thread CTA per work brick, not one CTA per pixel or
   query-to-macroblock intersection.

3. `sparse_frame_transcoder.py` owns
   `produce_moment_sparse_haar_candidates`.  Video supplies its moment
   relation to this function; it does not copy or inline its coefficient,
   addressing, keyed reduction, or ancestor-closure math.

4. `sparse_haar_ztc_stream.py` owns the one ground-truth ZTC functional:
   epsilon support, ancestor closure, critical-epsilon measurement, and
   counted publication.

5. `sparse_coefficient_rejection.py` owns the higher-order
   `predicate(measure(coefficients), operands)` composition.  A caller may
   supply a 2-operand or 120-operand weighting program without changing the
   source, Haar, or sampling kernels.  Scale truncation and within-scale
   epsilon rejection remain one budgeted coefficient predicate, not separate
   ontologies.

6. `video_sparse_coefficient_publication.py` already composes the preceding
   three public functionals.  That file remains the sole video-to-common-
   coefficient boundary.

7. Existing AVC exact-math leaves remain authoritative:
   `avc_cabac_cuda.cuh`, `avc_macroblock_prediction_cuda.cuh`,
   `avc_inverse_transform_cuda.cuh`, `avc_macroblock_deblocking_cuda.cuh`, and
   `avc_moment_prediction_adjoint_cuda.cuh`.  Their math may be called from a
   new work layout; it is not copied into a new decoder.

`image_pattern_synthesis.py` is the composition precedent: source functions
are compiled once into a straight-line callable, while source kind and values
remain tensor operands.  Video uses the same arrangement rather than switches,
callbacks, or Python media objects in the publication path.

The source-graph review found no missing Python wrapper extraction that could
repair the focal video call graph.  The salient duplicate behavior was already
inside the shared moment/packed transform leaves.  The video defect is a
semantic CUDA work-expansion path beside those leaves, not a shortage of
helpers.  Therefore this integration removes an alternate execution graph; it
does not add a third one.

## Current work decompositions that are not migrated

The following behavior is deleted from the production composition rather than
incrementally revised:

| Current behavior | Static reason for rejection |
| --- | --- |
| One child-query object and CTA for every brick cell and quadrant | Expands 98,176 budgeted bricks into 6.28M independently scheduled objects before work begins. |
| `for hop < packet_capacity` inside each query | Multiplies temporal reference depth by spatial query count; reference composition is superwindow work, not query work. |
| Query and transition arenas sized from physical high-water | Converts storage slack into executed scans, zeroing, and sort traffic. |
| CUB scan/radix sort over the entire physical relation | Charges rejected and nonexistent work the same as live work. |
| Per-contribution pixel traversal followed by five global atomics | Reloads the same sample tile for many scales and serializes moment accumulation at the destination. |
| A `[unique_macroblock_capacity, 384]` sample carrier for every publication | Materializes correction samples before establishing whether algebraic moment propagation already answered the query. |
| Program identity split by `(future_window, media)` | Leaves independent slices from other media unavailable to the same resident executor and repeats superwindow work. |
| Publication-local temporal/reference reconstruction | Recomputes the same 2,048-frame program for each of its sixteen 128-document consumers. |

Physical capacity remains a caller-owned storage bound.  Only device logical
counts determine tiles, scans, compactions, and retirement.  A kernel may not
touch the unused tail merely because it exists.

## The admitted program

In ML notation the integration is:

```sml
type encoded_window
type syntax_relation
type temporal_relation
type moment_work_relation
type correction_relation
type coefficient_relation

type 'a counted = {values : 'a, count : device_i64}

val plan_extents :
  sample_schedule * media_index -> encoded_window * presentation_permutation

val lower_syntax :
  encoded_window * syntax_arenas -> syntax_relation counted

val compose_temporal :
  syntax_relation counted * temporal_arenas -> temporal_relation counted

val compile_moment_work :
  publication_operands * temporal_relation counted * moment_arenas
  -> moment_work_relation counted * correction_relation counted

val resolve_moments :
  moment_work_relation counted * correction_relation counted * moment_arenas
  -> HaarCoefficientMomentRelation

val publish_coefficients :
  HaarCoefficientMomentRelation * compiled_coefficient_rejection
  -> coefficient_relation counted
```

Every arrow returns tensor relations and ownership continuations.  There is no
callback from a coefficient query into a decoder, no decoder callback into a
sampler, and no hidden scheduler inside a leaf.

### 1. Host extent planning

The host already knows sample identities, media identities, requested
presentation times, recovery anchors, container extents, and the inverse
presentation permutation.  It plans a future horizon, groups reads by media
and contiguous byte extent, and submits those extents through double-buffered
pinned storage.  It does not decode, typeset a device program, or wait for one
publication before planning the next.

The device superwindow is one relation containing all media.  Media identity
is a tensor column.  It is never a Python loop or a reason to compile or launch
another program.

### 2. Syntax and reference lowering

CABAC retains one truly serial state per independent slice.  All slices from
all media and decode spans in the 2,048-document superwindow share one
resident MPMC executor.  Scalar order exists only inside a slice; it is not
allowed to spread into frame, media, publication, scale, or coefficient
control flow.

Syntax lowering emits compact macroblock, prediction, residual, filter, and
reference columns once.  Reference resolution then produces a temporal
program over those rows.  Translation/uniform affine chains are composed by
parallel pointer doubling or segmented scans across the superwindow.  A chain
of depth `T` therefore takes `ceil(log2(T))` device rounds once, not `T` rounds
for every coefficient query.

Rows whose rounding, clipping, intra-boundary, weighted-prediction, or
deblocking behavior cannot be represented by that algebraic program carry a
correction predicate and exact codec operand addresses.  They do not force
all rows through sample reconstruction.

### 3. Coefficient-brick moment compilation

The scheduling atom is one retained coefficient brick, not one child
rectangle and not one intersecting macroblock.  One CTA owns a brick's 16
cells and 64 child regions.  Morton coordinates, scale, document, and child
bounds are computed independently in lanes.  Fine regions are evaluated by
warp lanes; large regions are tiled cooperatively.  Scale is a tensor column,
never a serial loop.

The CTA joins its regions to the already composed temporal program.  Pure
translation/affine support is integrated algebraically.  Correction tile keys
are emitted only for genuinely nonlinear support.  Queries sharing a source
tile are grouped before sample evaluation so that the tile is loaded once and
reused from shared memory/registers across every relevant child moment.

Moment accumulation is tile-local.  A reduced child moment is written once;
there is no global atomic per query-to-macroblock contribution.  The output is
the existing `HaarCoefficientMomentRelation`, including the source energy/RMS
values required by the common ZTC functional.

### 4. Counted nonlinear correction

Correction keys are compiled across the superwindow and retained until their
last publication consumer.  The key is numeric tensor data such as
`(packet, macroblock, sample_state, codec_rank)`.  Tile-local live counts feed
a counted prefix and a segmented/radix operation over live tiles only.  The
physical arena tail is neither sorted nor zeroed.

Exact reconstruction calls the existing prediction, inverse-transform, and
deblocking math.  It may materialize one counted correction tile because that
tile is the irreducible nonlinear operand; it may not materialize a frame or a
query-expanded macroblock relation.  The resulting correction moments are
scattered into their brick owners and locally reduced.

### 5. Shared coefficient publication

The video-specific path ends at `HaarCoefficientMomentRelation`.  Publication
then calls, by import and without specialization:

```python
publish_avc_sparse_coefficients(
    moments,
    publication_operands,
    haar_workspace,
    compiled_rejection,
    rejection_arena,
)
```

This preserves the exact Haar, ground-truth ZTC, continuous epsilon field, and
rejection behavior used by text, analytic, and generic frame sources.  The
return is a borrowed counted coefficient carrier in presentation order.

## Construction compiler and compiled properties

The compiler is a higher-order construction function, not a runtime checker:

```text
compile_video_sparse_program(bounds, operations)
-> (compiled_properties, lower_superwindow, publish_window)
```

`operations` contains the exact function values for syntax lowering,
reference composition, moment compilation, correction evaluation, and the
already compiled coefficient rejection program.  A new predicate changes a
function operand; it does not change a core kernel signature or dependency
revision.

`compiled_properties` is the arithmetic used to choose layouts:

- document, coefficient-brick, live correction-tile, slice, and syntax-row
  bounds;
- bytes read and written by each stage;
- CTA count, threads/CTA, shared storage, register target, and minimum waves/SM;
- the only permitted serial span: maximum symbols per independently scheduled
  CABAC slice state;
- publication and superwindow deadlines; and
- the selected tile ownership and persistent executor width.

These properties do not add asserts, wrappers, logging, or a second runtime.
They are inputs to program construction.  A layout whose arithmetic misses a
deadline is not emitted.  The compiler changes tile ownership, superwindow
width, or resident executor width before source is integrated; it does not run
a slow program to discover that one CTA per scalar object was a bad idea.

## Stage ledger for the 4.267 ms publication

Syntax/reference production is double buffered at superwindow scope and is
not placed on the publication critical path.  It must replace 2,048 documents
within 68.267 ms; the 12 ms stretch target remains desirable.

The publication half of the program is admitted with this initial ledger:

| Stage | Deadline | Static admission |
| --- | ---: | --- |
| Brick-address and temporal-program join | 0.45 ms | At most one CTA per retained brick; no per-child launch and no temporal-depth loop. |
| Algebraic plus exact-correction child moments | 0.90 ms | At most one global load of each live correction tile per local consumer group; one reduced write per child moment. |
| Moment-to-Haar candidates | 0.40 ms | Existing 256-thread brick CuTe operation; work bounded by `R`, not raster area or arena capacity. |
| Ground-truth ZTC and compiled rejection | 0.65 ms | Counted keyed operations over live coefficient/ancestor rows only; no scale loop and no materialized dense tree. |
| Presentation permutation and zero-copy handoff | 0.10 ms | Address permutation plus event publication; no coefficient copy. |
| Unassigned headroom | 1.767 ms | Covers launch, imbalance, codec-mix variance, and overlap loss. |

The total assigned critical work is 2.50 ms, leaving 41% of the service period
unassigned.  This is intentional.  A source path with no static headroom is
not eligible for integration with the trainer.

The correction compiler also reports its worst-case live tile traffic.  For
the current raster dimensions, even the deliberately pessimistic whole-frame
macroblock envelope keeps total publication traffic below about 500 MB.  A
candidate that exceeds that envelope by duplicating tiles fails composition;
it does not receive a larger capacity multiplier.

## Static admission rules

Before any end-to-end execution, the complete call graph must satisfy all of
the following by inspection and compiled properties:

1. Every global relation has cardinality
   `O(coefficient_bricks + syntax_rows + live_correction_tiles + slices)`.
   No relation has cardinality `coefficient_bricks * cells * quadrants *
   reference_depth`.

2. There is no Python or host loop over media, frames, packets, scales,
   coefficient rows, correction tiles, or publications in the device hot
   path.

3. There is no device loop over reference depth inside coefficient work.
   Temporal composition is performed once per superwindow.

4. No scan, sort, memset, or launch grid is sized from an unused physical
   high-water tail.  A logical tile-count relation controls work.

5. No dense RGB/YUV frame, dense coefficient plane, dense ZTC mask, or full
   query-to-macroblock relation is materialized.

6. No global atomic is issued per query contribution.  Local reductions emit
   one value per owned child moment or one counted relation row.

7. Every CTA owns enough work to amortize scheduling: coefficient work is
   brick-tiled, correction work is sample-tiled, and CABAC work spans one
   independently progressing slice state.

8. Media, depth, liveness, budgets, predicates, and presentation order are
   device operands.  None is a specialization key or a program-selection
   switch.

9. Every source-neutral coefficient operation is reached by importing its one
   existing public functional.  No video file contains Haar, ZTC, critical-
   epsilon, or rejection math.

10. The public source has one implementation.  Unsupported AVC syntax fails
    that implementation; it does not select an SDK, CPU, scalar, raster, or
    archive fallback.

## Integration sequence

This work is cut over in functional slices, but no slow partial composition is
treated as a performance result:

1. Keep the existing host future-schedule and encoded-extent transport.  Make
   its output one multi-media superwindow relation and retain the inverse
   presentation permutation.

2. Keep the existing AVC syntax and exact-math headers.  Replace the
   `(future_window, media)` program split with one resident multi-media slice
   relation.

3. Add one temporal-program composition leaf.  It consumes syntax/reference
   columns and emits composed transforms plus counted correction predicates.
   It is reviewed against the `O(syntax_rows log reference_depth)`
   superwindow bound before being connected.

4. Replace query expansion, query-local transition traversal, and
   contribution atomics together with one brick-tiled moment leaf.  It returns
   `HaarCoefficientMomentRelation` directly.

5. Replace capacity-wide sample scheduling with one counted correction-tile
   leaf that reuses the existing exact prediction/residual/deblocking headers
   and the superwindow's last-use relation.

6. Compose the returned moment relation through the existing
   `publish_avc_sparse_coefficients` call.  Do not introduce another Haar,
   ZTC, or rejection entry point.

7. Remove the old query-expanded production path and its workspace allocators
   from the public call graph.  It remains available in Git history, not as a
   fallback, oracle, ablation, or hidden configuration.

8. Re-run source-shape and call-graph analysis on the complete composition.
   The expected delta is deletion of capacity-derived schedulers and fewer
   live call edges, not new wrappers or ledgers.

9. Only then build and invoke the single public end-to-end source.  Runtime
   measurement confirms the already admitted plan; it is not used to discover
   its algorithm or its asymptotic work.

This sequence prevents the recurring failure mode: a locally runnable scalar
or query-expanded surrogate cannot enter the production graph and then become
the object of weeks of incremental tuning.  The first integrated program has
the same sparse coefficient semantics as the other modalities and a work
decomposition whose useful rows, bytes, and vector width fit the service
period before it is executed.

# 30 kHz sparse-video coefficient integration

## Required public composition

Video is one source of the same counted coefficient relation produced by the
analytic text and geometry sources. The integration preserves the exact AVC
syntax, prediction, inverse-transform, and deblocking leaves and changes only
the unit of scheduled work between the coefficient budget and those leaves.

```text
future sample schedule
  -> resident encoded extents and exact AVC syntax relations
  -> budgeted coefficient-brick relation
  -> counted target-macroblock demand
  -> exact reference-dependency closure
  -> exact sparse macroblock reconstruction
  -> coefficient-brick child moments
  -> HaarCoefficientMomentRelation
  -> produce_moment_sparse_haar_candidates
  -> stream_sparse_haar_ground_truth_ztc
  -> reject_sparse_coefficients
  -> PackedSparseHaarCoefficients
```

Each arrow is an imported function over tensor relations. No source leaf owns
the Haar transform, ZTC closure, rejection policy, publication scheduler, or
another source's rendering rules. The sole shared source boundary remains
`HaarCoefficientMomentRelation` followed by the ordinary sparse Haar/ZTC/
rejection composition.

## Service envelope

The immediate service target is 128 documents every 4.267 ms, or 30,000
documents/s. A 2,048-document producer slot therefore has 68.267 ms to refill
while the other slot is consumed.

For the forward configuration:

```text
documents/publication       D = 128
coefficient bricks/document B = 767
cells/brick                 C = 16
coefficient bricks          R = D * B = 98,176
```

The FP32 coefficient payload is 56.55 MB/publication and the four-child moment
payload is 75.40 MB/publication. At 234.375 publications/s, both useful
relations together require 30.9 GB/s. Even a conservative 500 MB total traffic
envelope is 117.2 GB/s, well below the accelerator HBM roofline. The program is
therefore launch, occupancy, and redundant-work sensitive rather than
bandwidth limited.

At 170 SMs and 2.4 GHz, the 4.267 ms deadline provides about 1.74 billion
aggregate SM cycles, or about 17,700 aggregate cycles for each retained
coefficient-brick CTA. That is the scheduling scale used below.

## Tensor relations and ownership

### Budgeted coefficient bricks

`compile_budgeted_video_coefficient_bricks` maps image geometry and a caller-
owned coefficient-row budget to one `RasterWorkRelation`. Scale is encoded in
`group_ids`; Morton brick ordinal is encoded in `local_units`. Scale truncation
and within-scale selection are not separate source types. They are two results
of applying the caller's one coefficient budget and later rejection predicate
to the same address space.

### Counted sample demand

`compile_avc_sparse_brick_program_out` launches one CTA per retained brick.
The CTA derives its cells, quadrants, spatial bounds, and intersecting target
macroblocks in parallel. It emits:

- one counted contribution range per brick;
- `(local child, target macroblock row, clipped bounds)` per live join;
- one deduplicated keyed target-macroblock relation.

There is no materialized child-query relation and no temporal traversal per
child. Target macroblocks are inserted once; `close_avc_prediction_dependencies_out`
then expands the exact codec dependency closure once over that keyed relation.

### Exact codec leaves

The existing reference-program, dependency-closure, sample-schedule, inverse
prediction/transform, and deblocking functions retain their public tensor
interfaces. The brick program supplies their counted demand relation directly.
These functions own codec semantics; the source orchestrator only composes
them.

### Coefficient-brick moments

`avc_sparse_brick_moments_out` launches one CTA per retained coefficient brick.
Warps consume only that brick's counted macroblock joins, convert reconstructed
YUV samples through the existing document color transform, reduce child sums
in shared storage, and publish one `HaarCoefficientMomentRelation` row per
brick. It does not create a per-child moment carrier or perform global atomics
for every pixel contribution.

### Common coefficient publication

`publish_avc_sparse_coefficients` remains unchanged. It calls, by reference:

1. `produce_moment_sparse_haar_candidates`;
2. `stream_sparse_haar_ground_truth_ztc`;
3. `reject_sparse_coefficients`.

The video source consequently has no private Haar, ZTC, route, scale-pruning,
or coefficient-budget implementation.

## Runtime control

The future sample schedule is resolved before publication and may reorder
storage reads and decode work independently of the consumer's final sample
order. Publication slots are retained double buffers. Device logical counts
are the authority for demand closure, reconstruction, moment reduction, and
coefficient publication.  Exact compiled AVC program storage is part of the
input schema and is not a grow-and-replay boundary.

The configuration owns:

- coefficient rows per document;
- admitted scale depth;
- publication and superwindow sizes;
- exact correction/demand high-water storage;
- epsilon and higher-order rejection operands.

The source, codec leaves, and model do not reinterpret those controls or add
defaults. A rejection weighting program is a compiled function consumed by
the common rejection ABI, just as a Flex Attention mask function is consumed
by the attention ABI; its arity does not change upstream source or kernel
interfaces.

## Static work accounting

The superseded live path expanded `98,176 * 16 * 4 = 6,283,264` child objects,
then provided a transition arena of 8,388,608 more rows. It scheduled about
14.7 million rows before codec work. The integrated path schedules 98,176
brick CTAs, deduplicates target macroblocks before dependency expansion, and
retains no child-query or transition carrier.

The exact target sample set is bounded by requested target macroblocks plus
their true prediction/filter dependency closure. Its 384-byte reconstructed
sample carrier is indexed by that counted demand relation. Repeated coefficient
scales reuse those sample rows; they do not reconstruct another frame or walk
another temporal chain.

## Implementation boundary

The production source graph contains exactly these video-specific owners:

- `video_budgeted_coefficient_bricks.py`: caller-budget to brick work;
- `video_sparse_brick_program.py`: brick work to counted sample demand;
- `video_prediction_dependency.py`: exact dependency closure;
- `video_sample_schedule.py`: codec rank schedule;
- `video_sample_reconstruction.py`: exact sparse macroblock values;
- `video_sparse_brick_moments.py`: sample joins to shared child moments;
- `video_sparse_decode.py`: straight-line composition only.

The CUDA build includes the brick-program and brick-moment leaves and no
child-query geometry, per-query temporal transition, or per-query moment
backend. The previous implementation remains available through repository
history for diffing, not as a runtime fallback.

## Evidence sequence

After committing the complete source state, validation proceeds without an
alternate benchmark implementation:

1. Build the production video CUDA artifact on an accelerator workstation.
2. Execute the ordinary public source composition over its real scheduled
   encoded inputs.
3. Record device logical brick, contribution, unique-demand, dependency-task,
   and coefficient-row columns through the existing asynchronous
   reporting boundary.
4. Report publication latency distribution, documents/s, rows/s, bytes/s, and
   SM-active/tensor-memory-active intervals.
5. Feed the resulting coefficient documents through the ordinary autoencoder
   train/eval composition; render and score outputs through the established
   device-side image metric relations.

No scalar decoder, dense raster, private source adapter, archive, temp file,
or syntax-only smoke is an evidence path for this integration.

# Remaining signal embedding waste

Audit of clean revision `66b8abbe`, using the retained resident-run profile
(executed implementation `ecfe4251`). No implementation was changed or executed
for this audit. Percentages below are shares of measured GPU kernel duration,
not end-to-end wall time; CUDA API wait durations overlap device work.

## 1. Tiling still repeats the support integral

`src/data/text_requested_haar.py:298` counts tiles from the union of native ROW
intersections. It does not establish occupied two-dimensional intersections.
At line 349, every selected coefficient revisits these rows, across scales and
orientations. Each occupied Haar column piece makes two binary searches per
row/channel (`_text_column_integral_tl`, line 274), recalculating transformed
cell endpoints and optical-density exponentials. Row weights are recomputed;
`piece_live` does not exclude zero row weights. Tiles reload coefficient and
scene operands and atomically accumulate into the same coefficient output.

The column prefix removed repeated interior CELL sums. The remaining algorithm
still costs the sum of selected-coefficient/native-row intersections, with
search work inside each intersection. Parallelizing that sum did not remove
its multiplicity. This kernel accounts for **45.1%** of GPU time (2,307 calls).

Recover the historical sparse retained-child-moment construction: accumulate
shared source contributions once over the required ancestor closure and form
requested coefficients from retained moments. Historical evidence is
`59fce01b:src/data/sparse_haar_functional.py`,
`haar_coefficients_from_child_moments`, and the matching relation implementation.
The current exact shifted, clipped, odd-tail Haar law must survive; restoring
obsolete bricks or building a dense coefficient-by-cell relation is not a fix.
The evidence does not yet establish the optimal retained sparse construction
for the present selected workload.

## 2. Native reduction still sorts three full-width keys

The pinned native reducer's `sparse_keyed_segmented_reduce.cu:214` performs
three stable 64-bit SortPairs passes, gathering another key between passes.
The native CUB onesweep kernel alone accounts for **13.0%**, with 53,424 calls.
Fixing global count atomic contention left this ordering machinery intact.

Overlap reduction is required; treating every key as an unrelated full-width
integer is the excess to examine. Authored document partitions and declared
coordinate bounds provide structure before emission. Use that structure to
reduce sort domains/work, preserving exact lexicographic identity and overlap
sums. Do not replace arbitrary-rank identity with a fixed word-sized packed key.
The attainable reduction has not been measured.

## 3. Morton ranking executes 63 rounds regardless of realized depth

`src/data/product_refinement.py:1170` counts digits in a 63-iteration loop and
then executes another 63-round, per-axis ranking loop. Even inactive digit
rounds perform axis reductions and integer arithmetic before masked updates.
The launch at line 1322 hardcodes `MAXIMUM_DIGIT_COUNT=63`.
`src/data/haar_coefficient_source.py:927` also materializes per-row axis-stage,
dyadic-extent, clipped-extent, and masked-coordinate tensors before ranking.

The rank kernel accounts for **6.5%**, 147 calls. Bound traversal by the
source-declared realized schedule and consume its operands directly. Reuse an
ordering only where the same immutable geometry actually recurs. This must
retain generalized product order; a fixed-dimensional Morton shortcut would
violate the shared contract. The profile does not demonstrate that all 147
calls have identical geometry or are removable.

## 4. Acquisition intervals rebuild immutable operands

`src/data/tinystories_source.py:756` slices the schedule, transfers query sizes
and depths, and regenerates/transfers background colors for every acquisition
interval. These are already determined by the full source plan. Stage them
once with that plan and project interval views.

`src/data/text_native_coverage_triton.py:396` allocates rebased GPU prefix arrays
and reconstructs CPU offset tuples on every interval projection. Base offsets
can instead remain explicit execution operands.

The same module's emitter around line 301 rounds atlas alpha, applies the
configuration-fixed contrast, and evaluates a logarithm for every glyph-cell
occurrence. That exact integer optical-density lookup belongs to the realized
atlas/configuration pair. This is distinct from the post-overlap exponential
in the query kernel. The emitter's total share is **2.1%**; removing its
logarithms cannot save more than the whole emitter's measured duration.

`src/data/basis_rows.py:232` rebuilds a full-group document-offset tensor with
zeros, subtraction, full, and cat for each interval slice. The active Haar
request path subsequently projects addresses and document IDs. Remove the
intermediate full product where the consumer needs only that projection,
through one named shared owner.

These are concrete repeated operations, but their individual wall-time costs
have not been isolated.

## 5. Host routing and an unattributed gather remain

`codec/task_basis_source_operations.py:2375`, `_source_interval_requests`,
computes GPU searchsorted boundaries and immediately copies them to CPU/list
to drive a Python interval loop. Related complete-cover routing at line 2108
also reads device search results back to the host. Retaining execution
relations or using counted device work can avoid repeated boundary discovery;
bounded acquisition storage still has to be respected.

The profile contains **15,010 cudaStreamSynchronize calls** and **29,238
cudaMemcpyAsync calls**. The former occupy 77.4% of CUDA API duration; that is
not 77.4% removable CPU overhead. It includes waiting for GPU work and the
documented competing VLLM workload. No Python-stack attribution was established
for every synchronization.

The 64-bit vectorized gather consumes **10.7%** across 843 calls. Its exact
caller remains unresolved. A generic kernel name is insufficient evidence to
blame a particular layout or model operation. Attribute this from the retained
trace before selecting a replacement.

## Implication for the requested remaining 10x

The affine neural projection is not the dominant residual cost. The first
three named kernels account for 64.6% of measured GPU duration. Even deleting
all three would cap that GPU-duration speedup at approximately 2.82x; deleting
only row integration caps it at 1.82x. Thus the profile does not substantiate
another 10x from a single kernel edit. The next recovery needs shared sparse
moments together with reduced ordering, metadata movement, and host routing;
an uncontended end-to-end evaluation must establish the actual gain.

Evidence: [GPU profile](2026-09-13-text-resident-kernels.csv),
[CUDA API profile](2026-09-13-text-resident-cuda-api.csv),
[retained recovery measurements](2026-09-13-text-kernel-recovery.md).

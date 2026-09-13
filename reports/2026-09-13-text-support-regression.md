# Text support reduction regression

Baseline source inspection: `c2b54afe`. This inventory precedes intervention.

The affine dispatch experiment did not address the dominant historical source
algorithm. The September 2 profile retained in the coefficient history assigns
81.6% of r18 GPU kernel time to selected text acquisition. The current
`_text_haar_rows_kernel` traverses the native row/cell support of every selected
coefficient again, serially over rows and cell blocks inside that coefficient's
program. The lane-fusion commit reduced duplication across RGB but retained
this repeated support reduction.

## Historical constructions to recover

At `59fce01b`, `src/data/sparse_haar_functional.py` has
`_scatter_sparse_point_haar_kernel`: sparse contributions and scale work are
parallel accelerator operands with device-owned logical counts.
`haar_coefficients_from_child_moments` and
`src/data/sparse_haar_moment_relation.py::haar_coefficient_from_child_moments`
form coefficients by reading retained child moments, not by evaluating the
source again for each requested coefficient. Their obsolete bricks, packed
channel/orientation rows, and fixed-dimensional address helper are not the
construction to restore.

The historical `docs/coefficient-preparation-throughput.md` at the same object
records exact retained-layout gathering at 12,972.91 images/s versus 100.35
for inverse-plane/repeated-Morton preparation, and online mixed-source
preparation at 1,177 images/s. Those workloads are specified in that document;
they are algorithmic evidence, not a measured 1000x ratio for the current
unbounded authored-text workload. The later history's roughly 9,000 text/s
statement has not yet been independently located in its raw timing artifact.

## Live algorithmic defects

1. **TEXT-REPEATED-SUPPORT-REDUCTION.** Native optical densities are already
   spatially reduced, but every selected coefficient repeats their exponential
   conversion, shifted interval geometry, Haar weights, and support sum. Retain
   source-owned sparse moments once and query them at coefficient boundaries.
   A dense query raster or native-cell-by-coefficient incidence table is not
   required. Chromatic translations must remain three distinct value lanes.
2. **TEXT-SERIAL-ROW-SUPPORT.** One program owns a selected coefficient's entire
   native-row traversal, including mandatory coarse roots. Independent native
   rows must become packed accelerator work, with bounded partial reduction.
3. **HAAR-INACTIVE-PREFIX-RECURRENCE.** The shared interval functional performs
   its maximum-depth recurrence even on complete dyadic subtrees, exhausted
   prefixes, and inactive lanes. The complete subtree's normalized prefix is
   directly `prefix / sqrt(2**depth)`; the remaining unary/odd-tail path must
   keep the exact declared law in the same shared owner.

A CUDA/NVTX capture is now an optional deployment argument on the existing
remote experiment controller. It wraps the unchanged workload, writes under
the existing retained run mapping, and participates in command provenance and
receipt recovery. Both comparison configurations use the same text source,
320/640 ragged batches, optimizer, policy, and 120-second training window.
Profiling overhead must not be presented as unprofiled throughput.

## Source intervention before candidate execution

The native cells now own three distinct shifted column-integral lanes. One
persistent kernel computes each native row's prefix in FP64, with storage
proportional to authored native coverage, independent of query raster area.
An interval query reads prefix endpoints and corrects its last partially
covered native cell; it no longer reads every interior cell. Only endpoint
cells repeat optical-density conversion. The existing conservative source
working-set charge includes the additional 24 bytes per native cell.

The shared Haar owner emits its occupied constant-weight intervals, including
the exact odd-tail continuation. Both ordinary interval integration and text
moment integration consume that one construction. Complete dyadic subtrees
emit directly; the fixed maximum-depth prefix loops were deleted. The two
private prefix implementations and their now-unneeded maximum-depth argument
are absent.

Requested coefficients reduce 32 native rows concurrently, partitioned among
eight disjoint row-stride programs. Their fixed small FP64 partials are reduced
once into the existing three coefficient lanes. No native-cell-by-coefficient
incidence relation, coefficient-owned source reread, or query raster is
materialized. This recovers the historical retained-moment construction in the
current source geometry; it is not a claim that the historical source file was
restored verbatim or that its old workload rate has already been attained.

The first candidate (`5561dcad`) stopped before an optimizer update: Triton
does not treat an annotated Python global as a compile-time scalar. The shared
numeric Haar constant now supplies an explicit `tl.constexpr` binding, as
required by the installed compiler. Its failed invocation and source revision
remain retained; the corrected execution uses a fresh r2 output mapping.

The actual baseline capture assigns 88.5% of GPU kernel time to text interval
traversal (62.291 seconds over 8,422 calls). It records 8,365 native text
authoring/reduction calls for 8,320 training documents plus evaluation, 578,904
CUDA runtime kernel launches, and 15,872 stream synchronizations. The
source-authored byte charge currently partitions practically every text
document into its own acquisition interval. This singleton-acquisition
regression remains a separate live defect after changing the interval kernel.

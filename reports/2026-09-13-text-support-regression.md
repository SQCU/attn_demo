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

The r2 execution completed at `4046176d`, with its independent local receipt.
The selected text query averaged 0.360 ms versus 7.396 ms (20.5x); aggregate
training improved from 66.3 to about 140 documents/s. Initial coefficient MSE
changed by 1.47e-9; coefficient histogram KL changed from 3.9371 to 3.8690 and
must not be described as identical. All raw profiles and checkpoint figures
are retained.

**TEXT-CAPACITY-STAGE-CONFLATION.** The preselection source measure charges
raw bytes at the largest atlas coverage count and uses that bound to partition
both compact text authoring and expanded native-cell reduction. Authoring the
selected packed records is small; native coverage is a different allocation
stage. The actual emitted glyph/phase counts already exist on device but the
allocator ignores them. Recovery will retain one authored scene and counted
glyph relation per active source plan, transfer one compact document-offset
relation per group, and bind native acquisition intervals to actual coverage.
No source is read before its selection (or complete epsilon estimator demand).
The shared physical byte capacity and 320-document model cover remain intact.

**TEXT-REDUCER-KEY-ORDER.** The first counted-group run (`bef76c21`) exposes
incorrect multi-document values (large, unstable training loss), hidden by the
previous singleton partition. Inspection of pinned dc_attention
`sparse_keyed_segmented_reduce.cu` shows stable sorts in ordinal, document,
then scale order: its output is scale-major, despite the Python docstring.
Text passes native row as scale, but its row index assumes document-major
cells. Recovery must bind native document as the primary/scale operand and
native row as the secondary/document operand, with corresponding output
projection and the same inactive sentinel law. No different reduction kernel
or post-hoc global sort is needed. This finding precedes the correction.

**TEXT-OPAQUE-SCRATCH-CHARGE.** Actual coverage counting removes the all-font
bound, but the arbitrary 1024-byte charge still yields about three documents
per native acquisition in the first counted capture. The pinned reducer exposes
its exact CUB workspace byte query. Bind an arena capacity once using that
query plus the actual candidate, reduced-cell, index, and moment storage;
partition occurrences against this realized capacity, keeping the configured
byte budget. Repeated allocator doubling must not inflate this bound.

**PREFIX-HOST-SCALAR-COPY.** The shared exclusive-prefix constructor initializes
its CUDA boundary with Python indexed scalar assignment (`offsets[0] = 0`).
This admits a host scalar copy in a repeatedly invoked construction. Use the
existing device fill operation on its one-element view. Capture counts, rather
than a source-only claim, will establish the synchronization reduction.

**TEXT-LINE-PREFIX-ORIGIN.** Correcting native key order restores stable loss,
but initial MSE still differs by 2.82e-4. Comparing retained source target PNGs
localizes the difference to line-initial glyphs. Both glyph measurement and
publication subtract the global prefix before a line while masking the prefix
before its first character to zero. Thus its first glyph receives a negative
global coordinate, depending on preceding packed records. The defect also
exists in recovered `e2f3a8c7` and affects later lines even in singleton mode.
Use one shared prefix-difference functional with the global zero boundary;
line-initial characters must have x=0 independent of preceding documents.
This is a source correctness recovery, so the old faulty raster is not a
numerically authoritative target for affected glyphs.

**NATIVE-REDUCTION-GLOBAL-ATOMIC-TAIL.** The retained corrected profile assigns
21.5% of GPU time to `publish_runs` and 14.1% to `reduce_runs`. The pinned native
publisher performs `atomicMax` against one shared scalar for every live input
row, although radix order already places the inactive tail contiguously. The
reducer then allocates an entire warp to each scalar run, wasting 31 lanes on
singleton runs and rewriting keys already published by the boundary kernel.
Recover counted segmented publication: publish keys/count at their known
boundaries, scan contiguous sorted input tiles in parallel, and accumulate only
tile-terminal segment sums. Delete the global-tail atomic and redundant run
start/count/terminal passes. The sole native dependency implementation will be
fixed in an isolated worktree from the pinned revision, then repinned here;
installed shared runtime packages will not be edited.

**TEXT-FIXED-EMPTY-COHORTS.** The allocator-derived profile reduces acquisitions
to 1,427 for 28,160 training documents plus evaluation, but the moment query
now owns 54.3% of GPU time (21.852 seconds). Its fixed eight programs per
selected coefficient and 192-byte partial relation launch/allocate work even
for empty or single-native-row intersections. Replace them with a selected-row
count/prefix construction, persistent execution of only nonempty native-row
tiles, and one FP64 coefficient accumulator. This preserves the recovered
column moments while removing the padded work introduced by the first repair.

The segmented native dependency is committed and published as
`a8d33a4acf26cbdb085b804698ea7a33be7d4e13` on
`Dash-Crystal/dc-attention:attn-text-segmented-20260913`; `pyproject.toml` and
`uv.lock` pin that object. It is installed in a separate runtime environment;
other packages are inherited read-only from the existing runtime. Its retained
installed direct-URL metadata records the actual source object. The complete
run reproduces allocator-baseline initial coefficient MSE to 2.3e-15 and
exactly reproduces its initial coefficient histogram KL. Compilation consumed
part of this cold run's training window; aggregate throughput is not a fair
steady-state comparison for that intervention.

**TEXT-DECODED-CACHE-OMISSION.** Configuration already realizes one shared
8-GiB `DecodedTensorCache` for source acquisition. Raster catalog opening
receives it, but text opening drops that operand and rereads, decodes, and
rehashes immutable selected records on every cover. Restore the same bounded
cache for canonical text bytes, keyed by immutable dataset/blob/span/content
and decoder authority. Selection and batch membership remain unchanged; cache
misses use the same dataset service and canonical decoder.

The H200 timing environment is shared: a live `VLLM::EngineCore` (PID 1373615)
was observed at 88% SM utilization while this workload used 11%. The engine is
not owned by this task. ws-1/ws-2 were reachable but their four RTX 5090s had
approximately 29--32 GiB allocated; ws-3/ws-4 timed out. An idle runtime has been
requested for clean final timing. These captures identify kernels but cannot
establish an uncontended absolute throughput baseline. The native publisher's
median fell from 4.565 ms to 0.054 ms (about 84x) in the allocator/segmented
captures; mean time includes large shared-device outliers.

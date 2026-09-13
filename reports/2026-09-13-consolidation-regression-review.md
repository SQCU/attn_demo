# Consolidation regression review

Review baseline: `2c61630f933782b6ab7039016ab37517cc097050`.
This is a source/history review, not a new execution or performance receipt.

## Diagnosis

The September 13 user quotation in `AGENTS.md` establishes the direction:
recover the high-performance implementations as the shared implementations.
The task is regression repair. Starting with the slow surviving implementation
and incrementally optimizing it can preserve the very execution structure that
consolidation should have removed.

The commit diffs establish concrete cases of a previously recovered fast
construction being deleted during another consolidation. They do not establish
one universal root cause for every remaining cost or a measured speedup for the
current revision.

## Confirmed implementation lineage

| Operation | Earlier construction | Regression | Correction present at review baseline |
| --- | --- | --- | --- |
| Uniform coefficient selection | The parent of `6d7b0a76` contains `uniform_compact_coefficient_row_race_prefix`, using a direct arbitrary-domain swap-or-not permutation on the needed document prefix. | `6d7b0a76`, titled "Unify complete PDF and Haar lowering", deletes that function and its kernel. Uniform weights enter block races, multiplying proposal work by the block partition before merging back to the document prefix. | `c753645f` restores structured `UniformPDF` dispatch inside the one `race_prefix` owner. At baseline both compact and explicit domains use `_uniform_race_prefix`. Do not repair this already-restored regression again. |
| Immutable raster acquisition | The parent of `0c75b097` retains decoded members in `_RasterCatalogAcquisitionStorage`; staging is also reused. | `0c75b097`, titled "Unify coefficient acquisition and restore bounded execution", deletes member retention. Its replacement explicitly makes decoded tensors request-local, so later acquisitions fetch, hash, and decode again. | `e6f65e19` restores decoded retention under the shared dataset service with an explicit byte capacity. The reusable principle is immutable acquisition lifetime; the old catalog-owned storage is not another implementation to restore. |
| Production standalone autoembedding | `b7b20b50` and `59fce01b` retain direct execution on logical coefficient rows. The recovered historical algebra uses live input/output lanes of the production projections. | The task-basis execution came to materialize H-rank rows and execute full projections in many backward spans. The deleted loop in `856cb2f3` directly exhibits per-span projection, repeated loss bookkeeping, and backward. | `856cb2f3` recovers compact production affine composition and one backward per physical microbatch. At baseline `execute_task_basis_autoembedding` calls `autoembed_coefficient_row_live_prefixes` on the production parameters. |

The first two rows are direct consolidation regressions visible in deletion
diffs. The third is a recovered execution regression; this review does not
attribute its entire introduction to one consolidation commit.

## What has to survive consolidation

An operation includes its execution properties, not only the shape of its
returned product. For each historical/current pair, compare:

- Logical population versus physically realized rows: a compact domain must
  not become a complete address table merely to satisfy a shared interface.
- Proposal and ancestor work: document budget must not silently become a
  per-block budget, or present ancestry a maximum-depth rectangle.
- Value lifetime: source acquisition, analysis, PDF inference, selection, and
  metric folding must consume retained values where the same values are
  already required and available.
- Host decisions: construction-owned lengths, boundaries, and identities must
  not be rediscovered repeatedly from GPU tensors inside execution.
- Differentiable work: standalone composition must retain the actual production
  parameters without materializing an unused N-by-H carrier or fragmenting
  one physical microbatch into unnecessary backward calls.

One shared owner can implement the exact reduction for structured uniform,
block, and dense PDF operands. Erasing an operand's useful structure to force
every caller through the most materializing case is the regression, not a
requirement of deduplication.

## Remaining review frontier

The September 3 ledger records static repairs for epsilon complete-value
reacquisition/repacking (`72a4220c`), optimizer-cover planning (`9fb59645`), and
text lane traversal (`5f46be46`). Those commits postdate the retained r24
training execution. Their existence does not establish recovered throughput.

Two explicitly unresolved sites remain visible in the baseline:

1. `_source_interval_bounds` and `_source_interval_requests` in
   `codec/task_basis_source_operations.py` perform device `searchsorted` and
   copy the results to Python for sparse source dispatch. Recover or generalize
   the historical counted/segmented request construction at this shared seam;
   moving the same readbacks into another helper is not a repair.
2. The ledger's Opus prior item 276 reports repeated plan-invariant PDF
   acquisition and folding across evaluation coordinates. Trace the earlier
   retained-prior lifetime and the current evaluation owner before changing
   it; this review has not independently established its full current call
   frequency.

Also compare current dynamic compaction/allocation in present-parent closure
with the historical counted execution. Removing an explicit `.item()` while
retaining an equivalent exact-size allocation synchronization does not recover
the earlier execution behavior. A counted physical arena must still represent
the required heterogeneous ragged documents and their actual logical lengths.

Source inspection finds explicit synchronization in the standalone trainer at
initialization and telemetry publication; it does not justify describing every
such call as an inner-loop regression. Likewise, controller polling is not
automatically a training dependency. Trace the dependency and frequency rather
than deleting all textual occurrences of wait, guard, or synchronize.

## Evidence interpretation

The retained r24 report records 14 updates and 8,960 documents in 608.782
training seconds on a contended H200. Its poor reconstruction and limited
optimization progress remain observations to explain. Insufficient optimizer
updates describes a consequence of the throughput regression; it is not a
reason to accept that regression or compensate by changing the prescribed
batch or learning objective.

Historical rates need their original workloads and denominators attached.
The reported 1,695.5 documents/s used a smaller dense 128-square workload;
the 2,059-update diagnostic used four-document microbatches. Neither alone is
a matched benchmark for current 640-document optimizer batches. Their source
still supplies recoverable algorithms. The r24 ledger separately reports r17
warm throughput of 123–145 documents/s and explicitly records H200 contention
for r24. No clean current-versus-historical timing was produced in this review.

The exact first analysis of an arbitrary dense raster must read its native
samples to form mandatory roots. Preserve the shared linear transform;
eliminate repeated analysis and support-incidence expansion. A required linear
read does not justify the surrounding duplicated work.

Next execution evidence must compare committed recovered shared owners through
the existing training/evaluation path, retain local artifacts, and report work,
memory, throughput, and coefficient/source-form quality together. A smaller
schema, a successful import, or a static "resolved" entry is not performance
recovery evidence.

References: `docs/chirplet-rate-autoembedding-authority-history.md`, sections
"2026-09-02 coefficient-autoembedding execution RCA" and "2026-09-03 r24
retained checkpoint evaluation"; the commit diffs named above; current
`src/data/basis_rejection.py`, `src/dnn/modules/task_basis_operations.py`, and
`codec/task_basis_source_operations.py`.

## Packed affine kernel replacement

The next intervention targets an actual surviving hot-path compaction inside
`autoembed_coefficient_row_live_prefixes`. The recovered affine algebra in
`856cb2f3` still builds `arange(N)`, boolean-selects two family position arrays,
gathers both value subsets, and scatters both results. Exact-size CUDA boolean
indexing makes the family counts host-visible even though no consumer needs
them. Its backward also traverses these gathered/scattered intermediates.

The historical `59fce01b` counted projection scatter and gradient gather keep
row ownership on the accelerator. The new kernel applies that device-resident
ownership principle directly to the existing packed row family foreign key;
the old counted source carrier and its scatter wrappers are unnecessary here.
Each row reads its production C-by-(C+1) composed affine in place. One forward
kernel writes the packed result without family position lists or value copies.
Backward computes input gradients in packed order when needed and reduces
disjoint row tiles into the small FP32 affine gradient. Ordinary autograd then
propagates through composition to the same encoder/decoder weights and biases.
No source branch, fixed channel width, H-wide activation, alternate parameter
bank, or device-to-host count is introduced. Atomic FP32 parameter accumulation
changes reduction order; this is not a bitwise trajectory-equivalence claim.

The matched 120-second Dragon configurations retain the prescribed 320/640
ragged batches, source population, policy, normalization, and optimizer. They
are development diagnostics of the shared production operation, not four-source
acceptance or a benchmark of acquisition-route improvements. The baseline
source revision is `20b4c6fa`; measured results belong below only after local
artifact receipt.

The baseline launch additionally exposed a controller import regression:
`task_basis_evidence_receipt` imported the accelerator presentation module only
to read the difference-color product. `20b4c6fa` moves that single definition
and its constants to the existing pure format module and updates every caller;
the old presentation exports are deleted. The first failed launch imported no
Triton on the Mac and started no accelerator workload.

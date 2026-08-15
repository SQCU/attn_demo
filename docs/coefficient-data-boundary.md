# Sparse coefficient data boundary

The open-depth codec passes borrowed tensor storage, not Python image objects,
between data preparation, coefficient traversal, token framing, and the model.
The contract is DLPack-style in the precise ownership sense: a producer owns
each allocation and a consumer receives tensor handles, offsets, and device
counts that refer to the same storage. Calling `to_dlpack` and `from_dlpack`
inside one PyTorch process would only add capsule and wrapper work, so the
in-process ABI passes the tensors directly. An external runtime may export the
same individual tensors through DLPack without changing the schema.

## Ownership and publication

`AnalyticSparseMultiLODSource` owns independently reusable slots. Each slot contains:

- one pinned sample-identity and source-staging arena;
- one device source-program arena;
- one growable sparse traversal workspace;
- CUDA events for operand readiness, status retirement, and consumer release.

The caller acquires a free slot and fills its borrowed sample-id span in place.
Staging writes source operands into that slot and launches traversal on the
source stream. Retirement inserts an event dependency into the consuming
stream; it never synchronizes the host to inspect a live tensor. A successful
retirement lends the slot's fixed-capacity coefficient
publication to the caller. Release records the consumer stream, and only that
event authorizes slot reuse.

Capacity is an explicit outer allocation contract, not a sampled task limit.
Kernels publish required capacity and a status tensor. On overflow every
physical access is bounded and a device-side failure terminates the transaction;
there is no growth, replay, or truncation path in the training loop.

## Flat numerical ABI

The data path is split at three numerical boundaries:

1. `sparse_document_renderer` authors source-specific analytic scene operands
   in flat caller-owned slabs. Complete-story typesetting, negative-space divs,
   chromatic glyph transforms, checker fields, and Dragon programs end here.
2. `sparse_document_synthesizer` pairs one `PackedSparseDocumentScene` with a
   `SparseCoefficientSynthesisRequest` containing scale-depth and epsilon
   operands, then applies the shared sparse-region scatter, radix segmented
   reduction, Haar, and ZTC publication. It contains no viewer-specific path.
3. `sparse_document_viewer` consumes counted coefficient rows and evaluates a
   bounded terminal view directly. It cannot feed a raster back into data
   preparation or model execution.

The authored scene contains no coefficient-query depth or epsilon. Those first
appear in the synthesis request, which binds the query to the scene once. The
active source does not pass those parts separately or unpack the synthesizer's
tensor ABI itself. The former `sparse_dataset_renderer` and `sparse_export`
names are compatibility imports only; neither owns an alternate implementation.

The authoritative coefficient publication consists of source-owned slabs for:

- coefficient values, document ids, scale ids, Morton ordinals, valid counts,
  significance bits, and successor masks;
- a device `logical_row_count` and status/required-capacity scalars;
- scale offsets and scale-by-document offsets;
- document geometry, scale capacities, scale counts, RMS, and ground-truth
  scale statistics;
- epsilon, source-kind, and exact source-provenance tensors.

Offsets and the logical count are the only row-presence authority. There is no
coefficient-capacity-sized validity mask. Numerical operations take these
tensors as explicit arguments. Internal typed views may name a set of borrowed
slabs, but tuple conversion, reconstruction, `.cpu()`, `.item()`, payload
concatenation, and copying adapters are not part of the boundary.

`execute_packed_analytic_field` is one registered operation with explicit
tensor arguments and caller-owned outputs. The scale traversal calls it
without constructing per-scale query or output objects. Dragon SDF and rendered
TinyStories differ only while their source program is produced; source kind is
device data after that point, so traversal, coefficient publication, framing,
and model execution have no modality branch.

## Legitimate source construction

Zero-copy responsibility boundaries do not mean that a procedural value can
appear without being computed or that pageable corpus bytes can be consumed by
CUDA without staging. TinyStories selection gathers chosen mmap records into a
persistent pinned byte arena, its native layout operation writes a persistent
pinned sparse page arena, and asynchronous DMA fills the source-owned device
arena. Dragon parameters are drawn directly into caller-owned pinned output and
transferred asynchronously. These are the defining source operations and one
host-to-device transfer, not conversions between representations at module
boundaries.

Immutable Dragon field tables and TinyStories corpus/glyph tables are opened
once. Steady-state batches reuse pinned record/page publications and coefficient
slot publications; they are rebound only when document shape or a high-water
allocation changes.

## Model framing

The caller allocates one `SparseCoefficientTokenWorkspace` per independently
live source slot. `SparseMultiLODDataModule.prepare_ground_truth_batch(
coefficients, token_workspace)` leaves the source publication borrowed as
estimator supervision and copies only its sparse live prefix into the
independently sized NFE arena with one bounded device kernel. This capacity
boundary is essential: a publisher may reserve 65,536 rows without forcing a
two-image transformer call to allocate 65,536-row QKV and FFN carriers. The
device terminal rejects overflow; neither the host nor a dense validity mask
selects the copied rows.

One document-layout kernel writes quantized scale normalization, scale prefixes,
and document terminals; one row kernel writes the two required source/sequence
address maps under that device count. There is no eager concatenation,
contiguous conversion, repeat-interleave map, coefficient mask, or per-call
allocation. Per-document GT/estimator choice remains a device operand of the
sole model forward, while the original source slabs remain independently
available as borrowed supervision.

Sparse raster primitives use Morton-keyed point indexes. An aligned quadtree
square is therefore one exact key interval. Row-major bounding intervals are
not admissible: over a million- or billion-pixel edge they turn a few points on
intermediate rows into false-positive support across unrelated columns and
force an area-sized traversal despite sparse input storage.

Display is a terminal sparse transcode. It must consume the same counted
coefficient representation and stream encoded output; rendering evidence is
not permission to materialize a dense image or a dense coefficient mask in the
training path.

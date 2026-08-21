# Open-source sparse codec source audit

## Decision

The video coefficient source is not missing another decoder program.  Its
canonical implementation is the composition already exposed by these public
operations:

1. `stage_access_unit_demand`
2. `compile_avc_sample_demand_out`
3. `close_avc_prediction_dependencies_out`
4. `compile_avc_sample_schedule_out`
5. `assemble_avc_macroblock_residuals_out`
6. `reconstruct_avc_sparse_samples_out`
7. `avc_query_child_moments_out`
8. `publish_avc_sparse_coefficients`

The last operation already composes the ordinary moment-to-Haar transform,
ground-truth ZTC construction, and compiled rejection functional used by every
other source.  AVC parsing, dependency closure, reconstruction, Haar analysis,
and rejection therefore remain calls to the existing kernels.  An upstream
source is admissible only at a boundary where it has a concrete stronger ABI
or avoids work the local implementation necessarily performs.

No retrieved source was built, imported, or executed during this audit.

## Retrieved source snapshots

The source is available for static review under
`/Users/mdot/dox/open_source_literature/sparse_codec_pipeline`.  Each checkout
is detached at the recorded commit and uses sparse checkout to omit unrelated
applications and test trees.

| Source | Commit | Retrieved surface | License | Admissible boundary |
|---|---|---|---|---|
| liburing | `d41bf9220ec39277ff235379e9089d9e0fd6c2a5` (`liburing-2.15`) | `src` | MIT/LGPL | encoded extent reads into the existing pinned packet ring |
| DLPack | `94485e23519bc30e22a18397a9c8ff1ea6b2b81e` | `include`, `docs` | Apache-2.0 | tensor borrowing across framework/language boundaries |
| NVIDIA cuCollections | `4b26118c99866221f99f35f4e3bc74afdbe063bc` | `include`, `examples`, `doxygen` | Apache-2.0 | arbitrary device keyed relations only |
| frames-sg J2K | `b197f01ab4b9271f1cbc36921755a5b9d588bd5a` (`v0.9.0`) | codec math/core/types, native codec, CUDA, CUDA transcode, docs | MIT/Apache-2.0 | a distinct JPEG-2000/HTJ2K coefficient source |

These are literature/source locks.  They are not core DFT/DCA dependency pins,
and this audit changes no runtime dependency revision.

## 1. Encoded extent submission

### Current operation

`native/video/video_packet_submission_cuda.cu` currently implements
`enqueue_packet_descriptors_out` as:

```text
CUDA host callback
-> ATen CPU parallel_for over extents
-> blocking pread loop per extent
-> existing pinned packet-byte arena
```

The caller has already compiled exactly the useful relation:

```text
(descriptor, file_offset, byte_count, output_offset)*
```

The payload is not missing a scheduling abstraction.  It is already a batch of
independent positioned reads.

### Strictly stronger upstream surface

liburing exposes the exact lower operation that this relation wants:

- `io_uring_register_files`
- `io_uring_register_buffers`
- `io_uring_prep_read_fixed`
- `io_uring_submit_and_wait`

Registered files and buffers remove repeated per-read registration work.  A
batch of SQEs represents the entire extent relation, and CQEs represent the
completion relation.  This is strictly stronger than entering a host callback,
dispatching a CPU thread-pool loop, and issuing blocking `pread` calls one
extent at a time.

The implementation intervention is correspondingly small: replace the body
behind `enqueue_packet_descriptors_out` with one resident io_uring owner that
submits the already-compiled extent relation into the same pinned ring slot.
Do not change the Python caller, decoded-program ABI, or coefficient producer.
The build configuration may select the Linux implementation; the operation
must not contain a runtime fallback to the old blocking algorithm.

Relevant retrieved source:

- `liburing/src/include/liburing.h`
- `liburing/src/register.c`
- `liburing/src/queue.c`

## 2. Tensor exchange

### Strictly stronger upstream surface

The current DLPack C ABI contains the functionality that local Python wrapper
objects must not reimplement:

- `DLPackDLTensorFromPyObjectNoSync`
- `DLPackManagedTensorFromPyObjectNoSync`
- `DLPackManagedTensorToPyObjectNoSync`
- `DLPackCurrentWorkStream`
- `DLManagedTensorVersioned`
- explicit CUDA, pinned-CUDA-host, FP4, FP6, and FP8 type/device codes

The no-sync borrowed-tensor call and current-stream query are stronger than a
Python payload conversion because they neither copy storage nor impose an
implicit stream synchronization.  Internal codec functions continue to pass
ordinary device tensors/views.  DLPack belongs only at a cross-framework or
cross-language ownership boundary.

Relevant retrieved source:

- `dlpack/include/dlpack/dlpack.h`
- `dlpack/docs/source/c_api.rst`
- `dlpack/docs/source/python_spec.rst`

## 3. Device keyed relations

### Admissible use

cuCollections exposes both asynchronous bulk APIs and trivially copyable
device references over caller-selected storage:

- `cuco::static_map::insert_and_find_async`
- `cuco::static_map::contains`
- `cuco::static_map::find`
- `cuco::static_map::retrieve_all`
- `cuco::static_map_ref`
- construction over preallocated device memory

This surface dominates another hand-written generic open-addressed map when
the operation really is arbitrary key insertion or lookup.  The device-ref API
also allows lookup to remain inside a larger kernel without a host round trip.

It does **not** dominate a direct geometric operation.  Morton addressing,
radix grouping, segmented reduction, ancestor closure, and counted compaction
must continue to use their direct scatter/gather or CUB primitives.  Replacing
one of those with a hash table would discard known ordering and geometry.

Relevant retrieved source:

- `cuCollections/include/cuco/static_map.cuh`
- `cuCollections/include/cuco/static_map_ref.cuh`
- `cuCollections/include/cuco/operator.hpp`
- `cuCollections/examples/static_map/preallocated_memory_example.cu`
- `cuCollections/examples/static_map/device_ref_example.cu`

## 4. JPEG-2000 and HTJ2K sources

### Strictly stronger source boundary

For a JPEG-2000/HTJ2K input, decoding a dense raster and then applying Haar is
unnecessary.  The retrieved J2K source exposes:

- region and reduced-resolution decoding;
- retained tiled batch plans;
- explicit CUDA device paths;
- resident coefficient/code-block batches;
- reversible 5/3 and irreversible 9/7 wavelet stages;
- coefficient-domain JPEG-to-HTJ2K transcoding.

Those operations are strictly more informative than a dense-frame decoder for
this project because they preserve the encoded multiresolution/code-block
structure and can avoid whole-image work.  A future J2K source should consume
the explicit low-level resident CUDA/code-block interfaces and project their
coefficient relation into the existing packed sparse Haar/ZTC publication
boundary.

The high-level `Auto` route, environment-variable disabling, CPU recovery, and
host-output adapters are not admissible runtime control flow here.  They are
not required to use the explicit resident CUDA stages.

Relevant retrieved source:

- `j2k/crates/j2k/src/lib.rs`
- `j2k/crates/j2k-native`
- `j2k/crates/j2k-cuda`
- `j2k/crates/j2k-transcode-cuda`
- `j2k/crates/j2k-transcode`
- `j2k/docs/public-support.md`

This is a new dataset-source producer for J2K content.  It does not replace the
AVC source or create a second autoencoder/data task.

## Existing implementations retained

### CUB/CCCL

The local AVC query and schedule kernels already call
`cub::DeviceScan::ExclusiveSum`.  CCCL is therefore already the upstream
parallel prefix implementation in the active source.  Importing a second scan
or compaction library would add no behavior.

### AVC reconstruction

No surveyed open source exposes the required combination of:

```text
batched random sample demand
+ device-resident AVC syntax relations
+ transitive reference closure
+ sparse macroblock/sample reconstruction
+ direct coefficient-moment queries
+ counted sparse coefficient publication
```

FFmpeg, OpenH264, edge264, Decord, and hardware decoder wrappers all terminate
at a dense frame or host-oriented decoder boundary.  Their semantic coverage
can inform codec parsing, but none statically dominates the local sparse output
ABI.  The existing AVC kernels remain canonical.

### Haar, ZTC, and rejection

The shared source-independent composition is already:

```text
coefficient moments
-> stream_sparse_haar_ground_truth_ztc
-> reject_sparse_coefficients
-> PackedSparseHaarCoefficients
```

Video, text, procedural geometry, and future coefficient-native sources must
call this composition.  None receives an inlined transform, tree traversal, or
source-specific rejection implementation.

## Surveyed but not retrieved as runtime sources

| Project | Useful partial result | Reason it does not dominate the active ABI |
|---|---|---|
| Decord | batch random access, duplicate-index elimination, DLPack bridge | returns dense frame batches; public examples cross through NumPy |
| CoViAR | exposes I-frames, motion vectors, and residuals from compressed video | returns NumPy arrays and targets an older host/FFmpeg data path |
| FFmpeg | broad AVC syntax/reference semantics and motion-vector side data | dense `AVFrame` is the decoder boundary; no sparse coefficient query ABI |
| OpenH264 / edge264 | compact and optimized CPU AVC decoders | dense YUV output and CPU execution |
| KvikIO | nonblocking host/device file I/O and cuFile/GDS bindings | core direct-storage behavior depends on the closed cuFile runtime; fallback path is a thread pool |
| nvImageCodec | variable-shape codec batching and zero-copy framework adapters | codec implementations are plugins/binaries and the framework is explicitly fallback-oriented |
| nvCOMP | batched GPU decompression API | compression/decompression source has not been published since version 2.3 |
| OpenJPEG | mature JPEG-2000 reference codec and region/resolution controls | unmaintained CPU implementation; J2K offers the relevant explicit GPU/coefficient surfaces under a more usable license |
| Grok | HTJ2K, packet-level transcode, random-access sub-images | AGPL and host-oriented codec boundary; useful algorithm literature, not a runtime dependency |

## Integration rule

Every admitted upstream source has exactly one role:

```text
liburing  : storage extents -> existing pinned packet relation
DLPack    : external tensor owner <-> borrowed tensor/current stream
cuco      : arbitrary keyed device relation -> existing caller-owned storage
J2K CUDA  : J2K codeblocks/wavelet coefficients -> existing sparse publication
```

They do not own scheduling policy, image budgets, epsilon sampling, model
configuration, autoencoder construction, evaluation, or logging.  Those
operands remain controlled by the existing calling context.  An integration
which requires a new decoder wrapper, a new source-specific Haar function, a
new rejection loop, a dense frame, or a second task definition has crossed the
wrong boundary.

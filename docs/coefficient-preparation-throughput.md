# Coefficient preparation throughput

The optimizer critical path consumes coefficient documents. Procedural field
rendering, text rasterization, Haar analysis, and archive decompression are
corpus-construction operations, not training operations. The runtime data
module therefore retains coefficient archive parts in page-locked host memory
and publishes selected ragged spans into one accelerator allocation.

The former Morton patchifier inverted every stored Morton document into Mallat
subband planes and then independently Morton-sorted every plane again. The
current patchifier constructs that exact permutation once for each public
layout and directly gathers all later documents. Padding is represented by the
zeroth entry of the immutable gather plan, so the optimized operation is
algebraically identical for partial final chunks as well as complete chunks.

On one RTX 5090, eight-document, 262,144-cell Haar documents with scale rows
`[64, 128, 256, 1024]` measured:

| preparation | images/second | relative |
|---|---:|---:|
| inverse-plane and repeated Morton reference | 100.35 | 1.00x |
| cached exact Morton gather | 12,972.91 | 129.28x |

All four scale tensors had zero maximum and zero RMS difference from the
reference. End-to-end resident text preparation measured 2,886 images/second.
The online procedural dragon path measured 264 images/second after the gather
change, while publication of an equivalent FP16 coefficient archive measured
2,865 images/second. The archive and online dragon fields differed only by the
declared FP16 storage rounding: scale RMS errors were `0.00574`, `0.000249`,
`0.0000977`, and `0.0000455` against reference RMS values `4.60`, `0.183`,
`0.0653`, and `0.0251`.

`tools/build_dragon_coefficient_archive.py` is the explicit offline producer.
It records the source sample identity, coefficient layout, source parameters,
transform, ordering, and brick width in every uncompressed part. The runtime
source validates the archive against model-owned serialization and cycles the
configured sample-key interval without replacing sample identities by archive
row ordinals.

The archive is a comparison path, not the runtime data policy. The runtime
dragon source draws every sample from its configured sample key, evaluates the
continuous field online, and coefficientifies that field while the model is
processing earlier microbatches. Its fused three-level Haar/Morton tile kernel
is also a generic coefficientifier for flat channel-sample streams: a decoded
video frame can enter as one flat span plus its layout without becoming an
image-shaped DNN input.

The live mixed dragon/text configuration uses archive-native FP16 values all
the way through publication. Loss reductions remain FP32. No image raster,
Haar lifting operation, per-document page-lock allocation, or device-side
concatenation remains in the training critical path.

A two-GPU, fixed-two-microbatch integration probe of the accepted
support-preserving epsilon/ZTP training configuration reached 150--152
images/second. Its immediately preceding online-preparation probe reached
94.21 images/second. The sum of coefficient-preparation CUDA event intervals
fell from 1.412 seconds to 0.062--0.066 seconds per optimizer step, while
forward/backward occupied about 0.179 seconds. Those preparation events run on
prefetch streams concurrently with the model and therefore measure contended
event span rather than additive step latency. The step itself fell from 0.340
seconds to about 0.211 seconds; coefficient preparation is no longer the
throughput boundary.

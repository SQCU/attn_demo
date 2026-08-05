# Coefficient preparation throughput

The optimizer critical path consumes coefficient documents. Runtime data
sources may construct them online from procedural fields, text layouts, or
decoded media streams. Online generation is pipelined with model execution;
resident coefficient archives remain an explicit comparison and replay option,
not the training policy or a substitute for a sufficiently fast generator.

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

On one RTX 5090, the fused online dragon renderer and coefficientifier reaches
2,719 images/second. The same online Triton field renderer followed by the old
packed lifting path reaches 264 images/second, making the runtime path 10.29x
faster. The corresponding two-GPU training probe reaches 149.85 images/second,
within 1.3% of the 151.76 images/second resident-archive comparison. Its terminal
coefficient-prefetch event span is 63.3 ms, versus 65.8 ms for the archive path.

`src.data.sources.live_video` applies that coefficientifier to a configurable
decoded byte stream. A background decoder fills a retained page-locked flat
frame ring; asynchronous host-to-device copies feed one flat accelerator span;
the fused Haar/Morton kernel publishes coefficient documents directly. Decoder
command, stream dimensions, channel count, ring depth, end-of-stream policy,
and coefficient serialization are data configuration. The trainer and DNN do
not know whether a coefficient document originated in a procedural field, a
corpus, or a live stream.

With FFmpeg's 512x512 RGB `testsrc2` generator standing in for a live decoded
stream, the complete data-module path—including pipe input, pinned-ring reuse,
asynchronous transfer, coefficientification, metadata token preparation, and
epsilon/ZTP targets—reaches 2,552 images/second on one RTX 5090. The configured
`dragon_text_live_video_haar_levels3_equal` mixture injects this source beside
online dragon and text documents without model or trainer changes. Preparing
that three-way mixture reaches 1,177 images/second on one RTX 5090; the sources
are currently prepared one member at a time within each requested ragged
microbatch, so this number includes mixture dispatch rather than merely timing
the video kernel.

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

The same two-GPU trainer with the equal-weight online dragon, text, and live
video mixture completed 4,384 documents and 137 finite optimizer updates in
30.14 training seconds. Terminal steady-state throughput was 149--150
images/second, with a 59.6--63.9 ms coefficient-prefetch event span and about
180 ms in model forward/backward. At equal source weight, the optimizer
therefore consumes roughly 50 newly decoded live frames/second while the live
source has more than 50x preparation headroom. Live ingestion did not reduce
the established online trainer throughput.

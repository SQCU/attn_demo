# What reaches the tokenizer, what is omitted, and what did it cost?

22 December 2026 · [Interactive record](../cmux-assets/main/closure-atlas/ccc/actions/index.html) · [Wire and decisions](../docs/metadata-dictionary-actions.md) · [Bricken and omission](../docs/metadata-virtual-insertion.md) · [Source requirements](../docs/metadata-access-SPEC.md#q35--separate-ingress-from-tokenization)

The physical source, the canonical serialization and its spelling in a vocabulary
are three different strings. Acquisition is a fourth cost. A comparison can time
each operation, start a new operation while the last one is still in flight, or
measure the complete round trip. This record keeps the clocks separate.

## What crosses each boundary

1. A manifest declares physical ranges and any conventions needed to parse
   the bytes. Staging reads a concatenation of the original documents.
   No precomputed syntax, dense frame, patch summary, token sequence or
   prefiltered list of coefficients accompanies the ranges. The bytecode
   corpus has a separate, explicit backend chart on input.
2. An adapter parses one document. JPEG exposes markers, quantized DCT
   coefficients and the choices needed to spell its scans exactly. MPEG
   exposes the mux, video and Layer II fields, including motion differences,
   signed coded levels and exceptional escapes. These file adapters perform
   no RGB analysis. A raw RGB24 and PCM recording is a separate source with
   spatial wavelets and temporal chirplets, including changes of spatial
   coefficients. Conventional pixel and sample data cross that interface.
3. `CCC.canonical` uses the ordinary CL3 writer. The declaration fixes the
   product order and stage cuts. At each stage transmit the support choices
   that remain, then values at the admitted sites. Earlier header bindings
   and forced terminal digits require no further decision. In particular a
   legitimate zero byte can be indispensable. Neither a different SIMD width
   nor a change of arrival time *within the declared release* changes the order.
4. `CCC.pack` uses literal atoms for controls. One PathPiece-L dictionary
   spells each exposed value interval separately. All complete ID tapes here
   use unsigned 32-bit storage. A 1,024-entry action alphabet does not make
   these arrays packed 10-bit files. In particular the MPEG example produces
   27.877 GB of materialized IDs from 2.923 GB of original source bytes.
5. The inverse receives the dictionary and the IDs alone. It expands the
   words, reads the declarations and support, proves the selected spelling,
   and reconstructs the source. SHA-256 digests in the evidence compare
   the actual bytes and the actual ID buffers. They are outside the timing
   regions. They are never used to answer a decoding question.

A parseable can have sparse semantics without a sparse file system
representation. To establish a skipped run from a JPEG entropy prefix one
must read that prefix. One can then omit the absent coefficient reads,
writes and later token decisions. A stack difference needs the actual
changed bytes. A value inherited from an earlier invocation need not be
supplied a second time. The derivation is in
[virtual insertion](../docs/metadata-virtual-insertion.md).

## Sources and identity

Every row below is a cohort of 1,024 different files, each at least 1 MiB.
Lengths and hashes identify the exact version. A file is the unit of
independent scheduling. Several files share constituents, so the count of
distinct files does not certify independent observations for a training study.

| Source and manifest | Minimum bytes | Bytes in queue | Canonical IDs and file receipts |
|---|---:|---:|---:|
| [UTF-8 modules][text] | 1,310,815 | 1,381,832,842 | [800,413,639][text-tapes] |
| [JPEG][jpeg] | 2,335,988 | 2,715,613,859 | [4,858,688,020][jpeg-tapes] |
| [Mixed JPEG scans][scanmix] | 1,463,147 | 2,021,847,020 | [3,664,073,666][scanmix-tapes] |
| [MPEG program streams][mpeg] | 1,798,144 | 2,922,739,712 | [6,969,151,476][mpeg-tapes] |
| [Stereo WAVE][wav] | 1,105,998 | 1,132,541,952 | [3,003,675,802][wav-tapes] |
| [RGB24 and PCM][video] | 1,486,080 | 2,525,840,640 | [2,558,416,382][video-tapes] |
| [LLVM bitcode][llvm-bc] | 1,351,600 | 1,513,613,824 | [1,700,568,821][llvm-bc-tapes] |
| [Stack histories][stack] | 2,340,000 | 2,624,299,560 | [334,114,359][stack-tapes] |

[Corpus preparation](../tools/closure_atlas/ccc_corpus.py) ran separately.
The text corpus concatenates complete [modules][modules] from revision
`4d7a8e14`. The JPEGs are 2,560 × 1,280 sheets of 20 RGB scenes rendered
with `scene.cpp`. The first cohort is 4:4:4 at quality 98. The second rotates
sequential 4:4:4, sequential 4:2:0, progressive 4:2:2 and progressive 4:2:0.
The MPEG generator uses 512 × 320 at 50 Hz and 48 kHz stereo, with three
closed-GOP segments per document. The WAVE files combine four half-phrases
of those performances. The [independent FFmpeg readout][ffmpeg] covers the
first JPEG, MPEG and WAVE cohorts. For uncompressed video, 213, 194, 222,
191 and 204 recordings respectively have 3, 4, 5, 6 and 7 frames, with
matching samples, in their own half-open release. The number of frames
places no requirement on how many motion IDs survive.

[Program generation](../tools/closure_atlas/ccc_programs.cc) uses LLVM to
write and verify bitcode, accompanied by its parsed spans. The associated
histories have 90-byte records. These data distinguish the meaning of a
physical byte from its position in a closure. A shared grammar permits
identical support tokens for equal changes of address with unequal data.
It does not imply equal predictions, gradients or mutual information.

## Evidence for the dictionary

The [live action experiment][live2] and [device experiment][air2] predate
the larger timing cohorts. The uniformly offered IDs form disjoint branches
of a prefix language. For 83,053 decisions, [host][agreement2] and
[device][agreementair2] compared 85,046,272 candidate branches each. The
[Lean record][proofs] covers the formal claims in the
[decision note](../docs/metadata-dictionary-actions.md). These claims do
not certify the hardware implementation or every possible file.

The 1,024-word model has 5,109 enumerated live states. A sealed inverse
only needs to decide whether the remaining words are legal. Partition
refinement gives 2,660 classes and a rejecting row, or 5,449,728 bytes
of 16-bit destinations. [All 5,231,616 single-word edges][quotient]
agreed with the full machine. The additional index introduced at
`6f2ad245` takes one native offset per 128 IDs and an end offset. It
belongs to one immutable expansion and the same model and ID slice.

If the IDs have widths $w_i \ge 1$, let $B(j)=\sum_{i<j} w_i$.
Every observed cut $c$ must have a preimage under $B$. Binary search
the sampled offsets, then examine at most 127 remaining widths to find
that preimage. At a literal control spanning $m$ bytes, exactly $m$
IDs imply that every width is one. Uniqueness of byte atoms proves the
spelling there. For a value section use the accepting-word automaton
from its start. No side index is stored in the tape. A caller supplying
just an arbitrary expanded string gets the full spelling comparison.
The generated-prefix language is stronger than an expansion that happens
to yield the right bytes. Only the unmarked PathPiece-L action machine
is qualified for these live decisions.

## Ingress

[Metal I/O](https://developer.apple.com/documentation/metal/mtliocommandbuffer)
submits file extents on a concurrent queue. A view owns its shared Metal
buffer. The front end preposts several extents and waits only on the
extent demanded next. `pool.feed` keeps the channels available while new
ranges arrive. Within each availability schedule, document completion
order is independent of the order of IDs in a document.

For remote ingress the [native fabric client](../src/data/enclosure_fabric.h)
attaches to the already running Mesh bridge and exchanges endpoint indices.
The file queue loads directly into its contiguous send pages. A return
credit releases a reusable slot. Neither SSH nor a Python byte loop carries
the experimental payload. The paired service on m6v3 and m6v5 identified
its path as `direct-nhi`. This uses its existing registered-page transport.
[Apple's RDMA over Thunderbolt description](https://developer.apple.com/documentation/technotes/tn3205-low-latency-communication-with-rdma-over-thunderbolt)
describes the platform option. These results do not establish that the
bridge used the Apple verbs provider, that the other ten hosts had direct
peers, or that the operating system bypassed its filesystem cache.

The first [single pass][direct0] included startup delay. The following
experiments use an eight-slot ring, 4 MiB target, 266 actual extents
and 337,496 page transfers per pass, preserving document boundaries.
Each row gives receiver medians over three 1,024-document passes. For
the overlapped rows the last column is measured within each trial.

| Direction | Timed interval | Median ms | Source GB/s | Last arrival to all IDs |
|---|---|---:|---:|---:|
| m6v3 → m6v5 | [transport][direct2] | 353.64 | 3.91 | — |
| m6v3 → m6v5 | [transport and tokenize][direct1] | 347.06 | 3.98 | 2.87 ms |
| m6v5 → m6v3 | [transport][direct4] | 345.56 | 4.00 | — |
| m6v5 → m6v3 | [transport and tokenize][direct3] | 328.69 | 4.20 | 2.92 ms |

The trials are separate. The small difference in elapsed time between
transport-only and overlapping rows is compatible with run-to-run variation.
A [repeat with persistent consumer tasks][direct5] gave 346.94 ms on
m6v3 → m6v5. In these runs the receiver copied the scattered pages once
into a contiguous parser buffer. The receive interval includes waiting
for arrivals and copying. The copy cost alone cannot be inferred from it.
Each trial has corresponding `-receipts.tsv.gz` source, ID and inverse digests
in the [evidence directory][files]. No measurements here give the physical
uncached bandwidth of the internal SSD.

## How to read the timers

- [Resident phases](../tools/closure_atlas/ccc_stream.py) first time all
  the loads, then enter a warm pool. `--split` holds the output of each
  phase until the next one begins. `parse` acquires a description,
  `canonical` writes its CL3 bytes and `spell` emits the IDs. A regular
  `forward` combines these phases. `--overlap` starts an independent
  `stream` clock before the first Metal submission and stops after the last
  ID. The inverse interval begins with the actual tapes. It ends with
  reconstructed conventional bytes. Timed intervals exclude evidence
  hashing, interpreter import, table preparation and pool warmup.
- Holding all output arrays for a whole cohort can exceed node memory.
  The harness charges $2 \times \text{source bytes} + 4 \times \text{ID count}$
  to a window and sums active wall times across windows. This is a limit
  on retained observations for measurement, independent of legal sequence
  length and the grammar. It does not include temporary decoder workspace.
  The raw rows retain window counts, peak process RSS and major faults.
- [Whole queues](../tools/closure_atlas/ccc_queue.py) start before the
  per-document open, release each returned object after the comparisons
  and keep submitting work. CPU seconds divided by wall seconds is the
  mean number of occupied CPU cores, including helper threads. A plan
  `12x1@2` has 12 independent request channels, one host worker per
  operation, with two channels also using the GPU. The expansion column
  describes *inverse* placement. Device requests still use forward
  kernels when that column says `cpu`. A GPU request and the host can
  work concurrently.
- [Phase attribution](../tools/closure_atlas/ccc_flow.py) uses thread
  CPU clocks and monitoring callbacks on actual codec calls. Its CPU
  columns add across workers. The sum of simultaneous request durations
  cannot be substituted for the queue wall time. [Controller counters](../tools/closure_atlas/ccc_traffic.py)
  include all system traffic during the window, including other users.
  Neither controller bins nor command times measure tensor-core utilization.
  GB/s uses decimal bytes. MiB uses powers of two.

## Named comparisons

The text run at [quietBase][quietBase] used `de229dc2` and the same
queue harness as [quiet1][quiet1]. The matched `12x1@12` placement with
a 256-row ANE tile on m6v1, m6v4 and m6v10 took 3.430 s and 0.561 s
respectively, medians of nine queues. The 6.11× ratio covers files, all IDs,
canonical replay and returned bytes. It is not a time for spelling alone.

The [resident run][resident1] then swept 8, 12, 16 and 24 requests, two
repetitions each on eight machines, with only the forward using Metal.
At 12 requests, median forward time was 167.75 ms, 8.24 GB/s or 4.77
billion IDs/s. The inverse took 248.74 ms. CPU occupancy was about 7.8
and 11.4 cores respectively. The 16 and 24 request forward medians were
166.83 and 168.96 ms. The small gain at 16 came with worse time to the
first completed document. The [initial stage breakdown][resident0] on
m6v10 was 35.89 ms to parse, 30.98 ms to write CL3 and 135.01 ms to
spell. The machine column is copied from the actual source host, including
when hosts produced different numbers of stage rows.

An [eight-host run][local0] during an unrelated concurrent workload took
566 ms for overlapped local staging and text tokenization, median of 24.
Major page faults and process concurrency differed from the earlier sweep.
The [paired resident][paired0] and [paired overlapping][duplex0] runs on
m6v3 and m6v5 with 2,048 MiB retention windows took 230 and 253 ms.
The corresponding source rates were 6.00 and 5.47 GB/s. These are separate
observations. Shared-machine numbers should be compared with their
placement, active services and storage policy in view.

The initial [split media phases][separate0] at `ee48ecee` are medians
over three hosts per kind, with 3,072 MiB retention windows. An 8 MiB
I/O request target keeps each member whole.

| Cohort | Metal I/O ms | Parse ms | Write CL3 ms | Spell IDs ms | Inverse ms |
|---|---:|---:|---:|---:|---:|
| JPEG | 407.70 | 3,424.35 | 1,387.90 | 2,933.32 | 4,797.01 |
| MPEG | 77.79 | 3,882.13 | 1,682.91 | 3,159.11 | 5,136.43 |
| WAVE | 337.22 | 3,286.83 | 510.15 | 2,236.82 | 4,518.81 |

These rows precede the in-place fold, indexed replay and entropy reader
changes. Standalone stages can have different memory costs from a
pipeline. For example, a process retaining all parsed descriptions for
one measurement window can put much more pressure on memory than one
that releases each description as soon as the corresponding tape is ready.

[text]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/text.tsv
[text-tapes]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/text-tapes.tsv
[jpeg]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/jpeg.tsv
[jpeg-tapes]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/jpeg-tapes.tsv
[scanmix]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/scanmix.tsv
[scanmix-tapes]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/scanmix-tapes.tsv
[mpeg]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/mpeg.tsv
[mpeg-tapes]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/mpeg-tapes.tsv
[wav]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/wav.tsv
[wav-tapes]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/wav-tapes.tsv
[video]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/video.tsv
[video-tapes]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/video-tapes.tsv
[llvm-bc]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvm-bc.tsv
[llvm-bc-tapes]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvm-bc-tapes.tsv
[stack]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stack.tsv
[stack-tapes]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stack-tapes.tsv
[modules]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/modules.tsv
[ffmpeg]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/ffmpeg.tsv
[live2]: ../cmux-assets/main/closure-atlas/ccc/actions/live2.tsv
[air2]: ../cmux-assets/main/closure-atlas/ccc/actions/air2.tsv
[agreement2]: ../cmux-assets/main/closure-atlas/ccc/actions/agreement2.tsv
[agreementair2]: ../cmux-assets/main/closure-atlas/ccc/actions/agreementair2.tsv
[proofs]: ../cmux-assets/main/closure-atlas/ccc/actions/proofs.txt
[quotient]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/quotient.tsv
[direct0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct0.tsv
[direct2]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct2.tsv
[direct1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct1.tsv
[direct4]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct4.tsv
[direct3]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct3.tsv
[direct5]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct5.tsv
[files]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/
[quietBase]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/quietBase.tsv
[quiet1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/quiet1.tsv
[resident1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/resident1.tsv
[resident0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/resident0.tsv
[local0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/local0.tsv
[paired0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/paired0.tsv
[duplex0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/duplex0.tsv
[separate0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/separate0.tsv

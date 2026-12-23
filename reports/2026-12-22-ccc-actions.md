# What reaches the tokenizer, what is omitted, and what did it cost?

The [shared reader](../src/data/ccc_reader.h) and [Mesh transport](../src/data/ccc_mesh.mm)
supersede these measurement drivers. The Python commands and source
references below belong to revision `36aa6890`. For example, use
`git show 36aa6890:tools/closure_atlas/ccc_fabric.py` to read the previous
driver. See the [CCC guide](../docs/ccc-tokenizer.md) for the current build.

For the source bytes needed per second at a given model budget, use the
[CCC MinGram capacity calculation](2026-12-22-ccc-throughput.md).
It uses a standalone native reader. The Python measurement adapters below
belong to the earlier ingress and tokenizer comparisons.

22 December 2026 · [Interactive record](../cmux-assets/main/closure-atlas/ccc/actions/index.html) · [Wire and decisions](../docs/metadata-dictionary-actions.md) · [Bricken and omission](../docs/metadata-virtual-insertion.md) · [Source requirements](../docs/metadata-access-SPEC.md#q35--separate-ingress-from-tokenization)

The physical source, the canonical serialization and its spelling in a vocabulary
are three different strings. Acquisition is a fourth cost. A comparison can time
each operation, start a new operation while the last one is still in flight, or
measure the complete round trip. This record keeps the clocks separate.

For 1,024 different UTF-8 source bundles, **1.382 GB of bytes became
800,413,639 canonical IDs in 99.76 ms** from shared memory. The
continuous forward including local file reads took 126.05 ms. Reading
through a second Mac and delivering all IDs took 336.80 ms in one
direction and 348.59 ms in the other. The local queue through the
checked inverse took 271.83 ms. These are different measurements.
The text result uses a 1,024-entry PathPiece-L dictionary and
16-bit ID storage. It describes this particular corpus and vocabulary.
With the source already in sender memory the receiving Mac got
all IDs in 322.81 and 341.27 ms in a later five-pass series.

- [Compare isolated costs and end-to-end service](#from-source-to-tokens-on-one-mac)
- [Follow actual documents over the direct link](#continuous-tokens-from-a-second-mac)
- [Start from a resident producer](#starting-the-sender-with-bytes-in-memory)
- [Which requested ranges actually cross the link?](#reading-only-requested-documents)
- [Read the earlier independent measurements](#separate-clocks-for-the-same-bytes)
- [Inspect continuous queues](#one-stream-through-the-verified-inverse)
- [Inspect the uninterrupted forward and first tape](#uninterrupted-delivery)
- [Compare the two ID widths](#one-token-sequence-two-storage-widths)
- [Read the matched comparison](#full-queues-on-matched-inputs)
- [See the dedicated transfer runs](#what-still-runs-after-the-last-page)
- [Examine byte and support lookup costs](#when-the-parser-knows-a-literal-basis)
- [Reproduce the measurements](#reproducing-the-measurements)

## From source to tokens on one Mac

Each number below is a **single Mac** median for 1,024 different
documents, each at least one MiB. Every run uses the same per-source
manifest and PathPiece-L dictionary. The primary measurement uses
`9f807fc5` and 16-bit ID storage. The [complete timing sheet][phases]
names the individual runs, their sample counts and their first arrivals.
The narrative after this summary follows the implementation history.
Earlier timings use their own builds and schedules.

### Isolated costs

All times are milliseconds. A and B are separate submissions of the
same bytes through Metal I/O before the split and resident runs,
respectively. Each load has one observation per participating host.
Caching is uncontrolled. The two load columns for raw video, LLVM
and stack histories differ by factors of six to eleven. A claim
about physical disk bandwidth would require additional evidence.

| Source | Channels | Load A | Load B | Parse A | Write CL3 A | Spell IDs A |
|---|---:|---:|---:|---:|---:|---:|
| [Text][pieceSplitText] | 12 | 36.99 | 36.69 | 18.33 | 10.63 | 103.07 |
| [JPEG][pieceSplitAV] | 16 | 68.82 | 70.43 | 2,283.22 | 926.89 | 304.89 |
| [MPEG + MP2][pieceSplitAV] | 16 | 74.16 | 73.17 | 3,250.93 | 1,260.50 | 383.69 |
| [WAVE][pieceSplitWav] | 8 | 28.41 | 29.68 | 1,013.37 | 418.14 | 356.12 |
| [RGB24 + PCM][pieceSplitVideo] | 8 | 691.07 | 63.80 | 3,230.19 | 561.27 | 222.03 |
| [LLVM bitcode][pieceSplitLLVM] | 12 | 231.16 | 38.79 | 165.36 | 167.70 | 122.19 |
| [Stack histories][pieceSplitStack] | 12 | 735.93 | 67.28 | 58.08 | 23.72 | 21.97 |

For A, each operation receives the preceding operation's complete
output in memory, one measurement window at a time. The isolated
dictionary path may therefore cost more than the entire resident
forward. It loses the integrated writer's reuse of source views
and brings a different working set through memory. Adding these
times would describe neither the resident nor the streaming path.

### Combined forward and independent inverse

Resident throughput counts **source bytes or ID positions per second**
starting with the original bytes in shared storage. File times start at
submission. The retained pass keeps the tapes for a separately timed
inverse and digest comparison. The releasing pass hands them off
continuously, checks each header prefix and counts the IDs. The inverse
column starts with the retained resident tapes and ends with ordinary
source bytes. All time columns are in ms.

| Source | Resident | GB/s | Billion IDs/s | File retained | File released | Inverse |
|---|---:|---:|---:|---:|---:|---:|
| Text | [99.76][shortColumns] | 13.85 | 8.02 | 141.81 | [126.05][shortColumnFile] | 132.74 |
| JPEG | [2,835.54][pieceReadyAV] | 0.96 | 1.71 | 2,840.52 | [2,714.48][shortColumnAV] | 2,818.00 |
| MPEG + MP2 | [4,022.39][pieceReadyAV] | 0.73 | 1.73 | 4,028.38 | [3,677.24][shortColumnAV] | 3,532.28 |
| WAVE | [1,775.14][pieceReadyWav] | 0.64 | 1.69 | 1,815.87 | [1,818.69][shortColumnWav] | 1,387.84 |
| RGB24 + PCM | [4,064.42][pieceReadyVideo] | 0.62 | 0.63 | 4,121.18 | [4,109.68][shortColumnVideo] | 3,750.18 |
| LLVM bitcode | [370.81][pieceReadyLLVM] | 4.08 | 4.59 | 407.06 | [405.63][shortColumnLLVM] | 604.37 |
| Stack histories | [106.43][pieceReadyStack] | 24.66 | 3.14 | 151.85 | [155.06][shortColumnStack] | 121.33 |

Text used 36 passes on 12 hosts for each operation after the loads.
The two program sources each used nine passes on three hosts.
Each other source used six passes on three hosts. The split, resident
and overlapped runs gave **239,616 retained reconstructions** in all.
Their source, normalized ID and inverse digests agreed. There were also
79,872 uninterrupted file deliveries with matching prefixes and counts.
See the [text receipts][shortColumnFile-receipts.tsv.gz] and [media
receipts][shortColumnAV-receipts.tsv.gz] for the distinction between
observations at publication and at verification.

Text illustrates the difference between latency and bandwidth.
With resident bytes, the first declaration arrived at **57 μs** and
the first complete tape at **594 μs**. The resident forward used
2.73 CPU cores on average plus the GPU. With streaming file reads,
those milestones were **1.183 and 2.705 ms**, and the delivered rate
was 10.96 GB/s or 6.35 billion IDs/s using 5.48 CPU cores plus the
GPU. Early metadata gives the decoder a legal prefix. A consumer
that needs the entire sample must wait for the rest of the tape.

### Complete local queues

These clocks cover the first file submission through the last
reconstructed source, including the byte and prefix comparisons.
The table selects the lowest median drain time for each input
among the measured 16-bit plans. The three latency columns are ms
from queue start. Prefix and first return need not be the same file.

| Source | Channels | Passes | All returned | CPU cores | Prefix | First return |
|---|---:|---:|---:|---:|---:|---:|
| [Text][wordText] | 12 | 36 | 271.83 | 7.06 | 0.47 | 3.51 |
| [JPEG][wordMedia] | 16 | 6 | 5,308.68 | 11.43 | 23.82 | 62.50 |
| [MPEG + MP2][wordMedia] | 16 | 6 | 6,948.28 | 11.51 | 29.49 | 75.22 |
| [WAVE][wordMedia] | 12 | 6 | 3,053.10 | 10.69 | 0.53 | 30.28 |
| [RGB24 + PCM][wordField] | 8 | 6 | 7,824.47 | 6.89 | 0.67 | 35.44 |
| [LLVM bitcode][wordLLVM] | 8 | 9 | 938.03 | 3.93 | 0.85 | 6.85 |
| [Stack histories][wordStack] | 8 | 9 | 291.79 | 6.36 | 0.46 | 2.94 |

The 22 new schedules in the [queue sheet][summary] give 270 complete
passes. All **276,480** returned sources and all early prefixes
agreed, covering 478,048,841,550 source bytes and 483,214,780,116
logical IDs counted once. The same distinct objects are visited
multiple times. The counts measure repeated service of a fixed corpus.

For text, eight channels returned the first source at 2.76 ms
and finished at 274 ms, using 5.62 CPU cores. Sixteen returned it at
4.21 ms and finished at 275 ms, using 7.36 cores. For JPEG and MPEG
the larger number of channels helped total throughput. WAVE took
3,061 ms at eight channels and 3,053 ms at twelve. The former gave
the first restored file in 22.53 ms and used 7.32 cores, an attractive
choice if CPU availability matters. The [text trace][wordText-trace.tsv.gz]
and [media trace][wordMedia-trace.tsv.gz] give the per-document times.

A separate [ten-channel series][shortPass] gave 273.26 ms across
48 passes on the twelve machines. Restricting it to m6v1/4/10 gave
268.71 ms, compared to [561 ms][quiet1] on the original three.
That 2.09× difference includes the file route, inverse placement,
channel count and ID storage changes. For an experiment holding the
queue plan fixed, see the [per-file comparison](#full-queues-on-matched-inputs).

## Continuous tokens from a second Mac

The sender reads **the original source bytes** into registered pages
and sends them through the existing Mesh `direct-nhi` bridge. The
receiving Mac gathers each scattered extent once into an owned Metal
buffer. It can release the incoming pages while the parser or GPU
still uses that buffer. Only m6v3 and m6v5 were paired. A direction
of 3 → 5 means m6v3 read the file and m6v5 ran the tokenizer. The
IDs and the recovered bytes remain on m6v5. Channel count refers to
the receiver. There is no layer of remote procedure calls per token.

### Isolate the operations on actual received pages

For each window, the ingress clock starts with receiver readiness
and ends after all its bytes have arrived. It includes file loading,
transport and the receive copy. Then the receiver (`ccc_fabric.py`)
calls the same isolated operations (`ccc_stream.py`)
as the local path on exactly those views. Each column sums its own
elapsed time across windows before taking a median. All times are ms
per 1,024 documents. The storage width is 16 bits. Text used three
passes per direction and every other source used two.

| Source | Direction | Channels | Windows | Ingress | Parse | CL3 | Spell | Inverse |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Text | 3 → 5 | 12 | 1 | [364.01][direct118] | [25.15][direct118-phases] | 15.31 | 107.02 | 192.41 |
| Text | 5 → 3 | 12 | 1 | [324.87][direct119] | [30.46][direct119-phases] | 16.48 | 114.91 | 209.26 |
| WAVE | 3 → 5 | 8 | 7 | [319.97][direct120] | [1,198.20][direct120-phases] | 431.74 | 297.64 | 1,895.48 |
| JPEG | 5 → 3 | 12 | 12 | [799.60][direct121] | [3,615.54][direct121-phases] | 1,010.34 | 365.00 | 4,472.28 |
| MPEG + MP2 | 5 → 3 | 12 | 16 | [841.28][direct122] | [5,248.49][direct122-phases] | 1,396.01 | 468.15 | 5,637.94 |
| LLVM bitcode | 3 → 5 | 12 | 5 | [419.92][direct123] | [264.12][direct123-phases] | 251.37 | 125.22 | 1,022.42 |
| Stack histories | 3 → 5 | 12 | 4 | [700.93][direct124] | [84.08][direct124-phases] | 36.31 | 36.04 | 154.80 |
| RGB24 + PCM | 5 → 3 | 8 | 8 | [759.19][direct125] | [4,865.56][direct125-phases] | 630.09 | 285.33 | 6,067.40 |

For example, the [MPEG ingress][direct122], [isolated work][direct122-phases]
and [MPEG receipts][direct122-receipts.tsv.gz] describe the same two
queues. The sender does not send the source again for the inverse.
The receiver gets its inverse exclusively from the IDs. All 18,432
source, normalized ID and returned-byte digests agreed in this series.

### Overlap loading with processing

These are four separate jobs on the same host pairs. The retained
forward and the continuous inverse use 16-bit IDs. The retained run
keeps each window of IDs for a later independent inverse. Both
released runs hand off each tape on completion and check its early
prefix and length. The final column measures the interval after the
last extent arrived **within the continuous 16-bit forward run**.
It includes queue drainage. All times are ms.

| Source | Direction | Retained | Released 16 | Released 32 | Through inverse | After last arrival |
|---|---|---:|---:|---:|---:|---:|
| Text | 3 → 5 | [334.49][direct86] | [336.80][direct102] | [335.81][direct110] | [340.68][direct88] | 0.673 |
| Text | 5 → 3 | [356.11][direct87] | [348.59][direct103] | [350.86][direct111] | [362.62][direct89] | 0.600 |
| WAVE | 3 → 5 | [1,975.40][direct90] | [1,937.40][direct104] | [1,994.81][direct112] | [3,773.63][direct96] | 44.308 |
| JPEG | 5 → 3 | [4,341.16][direct91] | [4,051.38][direct105] | [3,995.28][direct113] | [8,163.03][direct97] | 139.841 |
| MPEG + MP2 | 5 → 3 | [6,401.20][direct92] | [5,611.80][direct106] | [5,596.62][direct114] | [10,941.94][direct98] | 209.918 |
| LLVM bitcode | 3 → 5 | [573.90][direct93] | [515.69][direct107] | [521.35][direct115] | [1,525.72][direct99] | 3.470 |
| Stack histories | 3 → 5 | [720.96][direct94] | [636.59][direct108] | [638.60][direct116] | [637.09][direct100] | 0.829 |
| RGB24 + PCM | 5 → 3 | [5,693.35][direct95] | [5,346.32][direct109] | [5,371.65][direct117] | [11,246.15][direct101] | 132.719 |

For text the arriving byte rate effectively sets the throughput here.
In the faster direction 1.382 GB in 336.80 ms gives **4.10 GB/s** and
**2.38 billion IDs/s** at the receiver. The individual 16-bit passes
took 410.1, 336.8 and 332.6 ms. The first pass in the other direction
also took longer. The width of IDs created at the destination does
not change the volume sent. A difference of a millisecond between
independent runs would be weak evidence for choosing an ID width.
Use the [resident comparison](#one-token-sequence-two-storage-widths)
for the local cost of the representation.

For MPEG the single uninterrupted pass took 5.61 s compared with
6.40 s across 16 retained windows. In the latter, the intervals
between each last arrival and the last ID sum to 3.83 s. With a
bounded continuous queue, the arrival of the last extent can itself
be delayed by a busy consumer. The 210 ms final drain in the table
cannot be subtracted from 3.83 s to estimate work avoided. Whole
queue time is the relevant observation.

Each column of jobs includes 18,432 documents. The [released
receipts][direct102-receipts.tsv.gz] record counts and prefix
comparisons. The [retained receipts][direct86-receipts.tsv.gz]
record the independent tape and inverse comparisons. The [continuous
inverse receipts][direct88-receipts.tsv.gz] record direct byte
equality after restoration. All the recorded comparisons agreed.
The physical storage path, process load and window sizes differ
between these hosts and the local grid. Use the isolated receiver timings to separate these effects.

## Starting the sender with bytes in memory

The receiver can now measure delivery from a **resident producer**.
`FabricInput.publish(buffers)` accepts ordinary contiguous byte spans.
The producer retains the buffers and copies each span once into
registered pages as credits permit. The same ring issues the same page writes as
the direct file route. The receiver gathers the scattered pages once.
The memory route includes both copies, descriptor submission, the
existing bridge and receiver work. File reads have stopped before
this clock starts. The file producer `FabricInput.pump` issues Metal I/O
straight into registered pages while previous transfers are active.

The runner (`ccc_fabric.py`) preloads each corpus
to supply real bytes to this resident source. The first two time
columns refer to the split job. Its prior load has one observation. The copy column
sums the sender copy intervals per pass, already inside the transport
measurement. The other three times
are elapsed **receiver** milliseconds, for separately run queues on
the same original 1,024 documents. Ingress stops before any parsing.
Release runs through the final ID. Inverse queue runs from the first
request through the final checked reconstruction. Each text direction
has three split passes and five each for release and inverse. The other
rows have two per mode. The benchmark holds an entire input set for
repeatability. A live application only needs the next submitted batch.
The two selection rows use the [disjoint intervals](#reading-only-requested-documents).

| Source | Direction | Prior load ms | Copy ms | Ingress ms | Ingress GB/s | Release ms | Inverse queue ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Text | 3 → 5 | [410.484][direct136-resident] | 52.904 | [342.03][direct136] | 4.040 | [322.81][direct138] | [340.08][direct146] |
| Text | 5 → 3 | [409.679][direct137-resident] | 52.743 | [357.35][direct137] | 3.867 | [341.27][direct139] | [367.49][direct147] |
| WAVE | 3 → 5 | [337.457][direct152-resident] | 43.547 | [282.92][direct152] | 4.003 | [1,942.58][direct158] | [3,662.25][direct164] |
| JPEG | 5 → 3 | [805.021][direct153-resident] | 126.616 | [686.52][direct153] | 3.956 | [4,216.83][direct159] | [8,402.96][direct165] |
| MPEG + MP2 | 5 → 3 | [906.585][direct154-resident] | 127.000 | [744.64][direct154] | 3.925 | [5,746.10][direct160] | [11,190.37][direct166] |
| LLVM bitcode | 3 → 5 | [445.243][direct155-resident] | 58.297 | [376.54][direct155] | 4.020 | [505.65][direct161] | [1,373.69][direct167] |
| Stack | 3 → 5 | [776.987][direct156-resident] | 93.326 | [630.24][direct156] | 4.164 | [615.43][direct162] | [633.34][direct168] |
| RGB24 + PCM | 5 → 3 | [816.172][direct157-resident] | 113.593 | [653.65][direct157] | 3.864 | [5,496.23][direct163] | [11,604.54][direct169] |
| First selection | 3 → 5 | [210.609][direct142-resident] | 64.970 | [422.65][direct142] | 3.944 | [680.82][direct144] | [1,407.48][direct148] |
| Second selection | 5 → 3 | [79.436][direct143-resident] | 113.121 | [612.29][direct143] | 3.892 | [3,562.43][direct145] | [7,083.37][direct149] |

The file route can hide its reads behind delivery. With the same
`3b16ceab` build and five more file passes per direction, text took
[324.51 ms][direct140] and [347.56 ms][direct141] to the last ID.
The resident route took [322.81 ms][direct138] and [341.27 ms][direct139].
In the first direction that means 4.28 GB of source or 2.48 billion
IDs per second, with a median interval of 0.707 ms from the last
received extent to the last ID. The independently run [file ingress][direct150]
and [reverse ingress][direct151] measured 324.48 and 365.48 ms.
Separate runs can give a shorter release time than ingress alone.
They have different host load and may group extents differently at
window boundaries. The earlier 336.80 and 348.59 ms remain in the original
grid. Variation in load time limits the conclusions we can draw about
small differences. The prior text load varied from [39.72 ms][direct147-resident]
to [410.48 ms][direct136-resident] with no change to the file.

The split receiver called the actual operations in order after obtaining
each window's bytes. For [text][direct136-phases], parse, CL3 write,
spelling and inverse took 25.14, 16.59, 107.56 and 203.62 ms. For
[MPEG][direct154-phases] the values were 5,214.90, 1,389.88, 469.92
and 5,706.17 ms. The [reverse text][direct137-phases],
[WAVE][direct152-phases], [JPEG][direct153-phases],
[LLVM][direct155-phases], [stack][direct156-phases] and
[raw video][direct157-phases] records have the same columns.
Rate differences on the complete forward mainly reflect what the
receiver does with those bytes.

The eight single-kind rows gave 18,432 matching source, normalized ID
and inverse digests in the split jobs, 22,528 prefix and count matches
at release, and 22,528 matching prefixes and returns in the continuous
inverse jobs. The two disjoint [selections](#reading-only-requested-documents)
added 4,096 per mode. Independent file runs added 6,144 split records
and 10,240 releases. Every observed comparison agreed. The per-file
receipts share each run's stem with suffix `-receipts.tsv.gz`. See
[split][direct136-receipts.tsv.gz], [release][direct138-receipts.tsv.gz]
and [through inverse][direct146-receipts.tsv.gz] for the exact
measurements at each handoff.

To reproduce, add `--resident "$D/send-times.tsv"` on both sides of
the [direct invocation](#reproducing-the-measurements), with a separate
path per invocation. The sender writes the prior load and copy ledger.
It keeps each requested span intact regardless of completion order. The
receiver writes the same receipts as before. For an actual live
producer, submit the in-memory buffers themselves, as described in
[the physical interface](../docs/metadata-dictionary-actions.md#14-physical-arrival-and-semantic-release).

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
4. `CCC.pack` uses literal atoms for controls. In the main experiments one PathPiece-L dictionary
   spells each exposed value interval separately. Each ID uses 16 or 32 bits of
   physical storage. For example the same 6,969,151,476 ID positions
   from 2.923 GB of MPEG occupy 13.94 GB at 16 bits and 27.88 GB at
   32 bits. The vocabulary has 1,024 entries. No bit packing is implied.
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

Each row below is a cohort of 1,024 different files, each at least 1 MiB.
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

Corpus preparation (`ccc_corpus.py`) ran separately.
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
buffer. The front end preposts several extents and releases the first
independent completion. `pool.feed` keeps the channels available while
new ranges arrive. The [lifetime rule](../docs/metadata-dictionary-actions.md#14-physical-arrival-and-semantic-release)
keeps pending parser views valid. Within each availability schedule, document completion
order is independent of the order of IDs in a document.

For remote ingress the native fabric client (`enclosure_fabric.h`)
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

- Resident phases (`ccc_stream.py`) first time all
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
- Whole queues (`ccc_queue.py`) start before the
  per-document open or the first request to an open Metal file, release each returned object after the comparisons
  and keep submitting work. CPU seconds divided by wall seconds is the
  mean number of occupied CPU cores, including helper threads. A plan
  `12x1@2` has 12 independent request channels, one host worker per
  operation, with two channels also using the GPU. The expansion column
  describes *inverse* placement. Device requests still use forward
  kernels when that column says `cpu`. A GPU request and the host can
  work concurrently.
- Phase attribution (`ccc_flow.py`) uses thread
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

## Spending work only on outstanding decisions

Suppose a stage has declared $k$ surviving sites in $N$ possibilities.
Before a run, $b$ is the first admissible site, $r$ is the remaining
occupied count and $f=N-b-r$ is the number of free sites. A maximal run
$(s,c)$ can owe two decisions.

- $g=s-b$ lies in $[0,f]$. Emit nothing when $f=0$.
- When $g=f$, the suffix is forced. When $r=1$, the run length is forced.
  Otherwise encode $c-1$ in $[0,r-1]$. If more sites remain, set
  $b=s+c+1$ and $r\gets r-c$. The separator is already entailed.

The number of maximal gaps determines work. A distance of a billion
sites can require more digits per gap. It cannot cause a billion visits
to missing values. A first pass over previously unknown raw bytes still
has to discover the differences. The physical octets or a bitstream are
real inputs, even when their parsed contribution will be void. When a
parser supplies an already sparse relation, the writer starts at those
survivors. See the [virtual insertion derivation](../docs/metadata-virtual-insertion.md)
and [executable run algebra](../src/data/enclosure_changes.h).

### How the same omission rule becomes parallel work

For an occupied sequence $s_i$, all sites in one run have the same
displacement $s_i-i$. This is monotone and its jumps are exactly the
heads. A lane at a head knows $r=k-i$ without a scan over earlier run
counts. It knows $b$ from the preceding occupied site plus two, or zero
at the root. Seven binary probes of the displacement establish a short
length when the site at distance 128 is outside the run. Work is assigned
by the head. A workgroup edge never becomes a semantic boundary.

An integer $x$ with upper bound $h$ can require an explicit digit at
position $j>0$ only if the previous digits have not already forced its
quotient. Write $m=128^j$. The remaining positive quotients after the
lower digits start at 1, so the conditions for another explicit digit are

$$
x\ge m,\qquad h \ge (x\bmod m)+2m .
$$

For example, over $[0,255]$, the first byte `80` in hexadecimal fixes the
quotient to 1. It already spells 128. A decoder consuming another byte
here would steal a decision from a different site. [AIR](../tools/ccc_air.py)
uses this condition for both gaps and ranks. A SIMD group prefix sum
locates each emitted string within one bounded fragment. A gap requiring
more than three digits, a run longer than 128 or more than 64 support
bytes in a group can send its support through the general run writer.
Quantization, dictionary size and available workgroup width have no say
in the canonical order.

On input, for 16 terminal pairs $(g_i,e_i)$ with all high bits clear,
let $A=\sum_i(g_i+1)$ and $B=\sum_i(e_i+1)$. When $A\le f$ and $B<r$,
nonnegative costs imply every intermediate gap and length really was
owed. The strict inequality leaves at least one occupied site after
the batch. Keep the 32 input bytes until the value walk. If the proof
fails, resume the ordinary bounded reader at that position. This works
for octet columns as well as signed coordinates. In particular there is
no reconstructed Boolean plane between a sequence of terminal pairs and
a sequence of present values.

### Placement of transforms

- [JPEG](../src/data/jpeg_fields.cc) consumes quantized coefficients
  from the selected scan. A sequential block can pass a transient
  occupancy word and its occupied coefficients directly to the declared
  spectral sections. The scan reader uses a 12-bit lookup for complete
  short codewords, the writer builds a small run/level table from the
  source Huffman table. Progressive scans can depend on earlier levels
  in the same block and retain that state. [Mixed scan receipts][scanmix-tapes]
  cover the separate scan cohort.
- [MPEG](../src/data/mpeg_syntax.cc) reads the physical frequency index
  when decoding the run. Only exceptional escapes require a second look
  at the scan to decide whether spelling the original level would have
  been possible through a shorter entry. The bit writer carries the
  partial byte in a register. It replaces that byte plus its uncommitted
  successors on each deposit. Only the exact length is returned.
- [PCM and motion](../src/data/enclosure_temporal.py) use the same time
  lattice. A permutation of a full FFT's bins and channels commutes with
  the linear fold applied to those bins across windows. The sparse walker
  can therefore address the native FFT output through the declared
  permutation. A ragged tail has its own valid rectangles. For short
  motion windows through four observations, the [small DFTs](../src/data/enclosure_short.h)
  apply the same phase, normalized carrier and signed indices directly
  to those rectangles. Only the placement of scratch arrays changed.
- [LLVM and stack data](../src/data/enclosure_module.cc) use byte
  intervals. The former takes the backend chart as supplied. Successive
  snapshots inherit a byte from the same lane of the preceding record,
  so changing a byte from one to zero produces an explicit residual.
  Maximal changed intervals enter the column at discovery time. The
  requested conventional output is the only place the inverse has to
  materialize the inherited records.

## Which changes affected the complete queue?

Each of the following is a full 1,024-document attribution, including
the conventional inverse. CPU seconds below refer to the named callback
summed over workers, independent of wall time. Each row uses the same
document set before and after. Several of the intermediate commits
include changes to more than one operation. These comparisons locate
the work and do not isolate every instruction.

| Work and placement | Earlier | Later | Observed change |
|---|---|---|---|
| RGB and PCM, m6v1/4/10 | [before native spatial][videoFlow4] | [native spatial][videoFlow6] | 26.71 → 15.72 s wall |
| Same | [native spatial][videoFlow6] | [short chirplets][videoFlow7] | 15.72 → 9.07 s wall |
| Same | [32 MiB strips][videoFlow8] | [4 MiB and sparse merge][videoFlow9] | 8.64 → 8.43 s wall, 64.94 → 57.96 CPU s |
| WAVE, m6v6/12 | [permuted FFT][pcm0] | [native FFT order][pcm1] | 4.34 → 3.78 s wall |
| MPEG, m6v1/4/10 | [physical coordinates][freq0] | [native compiler target][freq1] | 8.33 → 8.34 s wall, indistinguishable here |
| Same | [ordinary bit flush][freq1] | [overlapping word deposits][freq2] | 25.40 → 22.26 CPU s in reconstruction |
| Same | [one-digit gaps][freq2] | [multibyte gaps][gaps0] | 11.76 → 7.34 CPU s in CL3 body |
| Same | [string appends][gaps0] | [bounded stores][gaps1] | 7.34 → 5.85 CPU s in CL3 body |
| Stack, m6v2/6/11 | [separate runs][stackFlow4] | [compact replay][stackFlow6] | 0.65 → 0.28 CPU s in reconstruction |
| LLVM, m6v2/6/11 | [before chart reuse][llvm-bcFlow4] | [chart reuse][llvm-bcFlow5] | 1.89 → 1.37 s wall |
| Same | [chart reuse][llvm-bcFlow5] | [compact replay][llvm-bcFlow6] | 1.37 → 1.33 s wall |
| Stack, m6v2/6/11 | [scalar heads][stackFlow6] | [four heads][stackFlow7] | 0.480 → 0.145 CPU s in CL3 body |
| LLVM, same hosts | [scalar heads][llvm-bcFlow6] | [four heads][llvm-bcFlow7] | 1.629 → 0.762 CPU s in CL3 body |
| Stack | [one slice][stackFlow7] | [eight slices][stackFlow8] | 0.231 → 0.107 CPU s reading CL3 |
| LLVM | [one slice][llvm-bcFlow7] | [eight slices][llvm-bcFlow8] | 0.524 → 0.206 CPU s reading CL3 |
| JPEG, m6v2/11 | [single run][fourBefore] | [four short runs][four0] | 8.32 → 7.74 CPU s reading CL3, 5.59 → 5.50 s wall |
| MPEG, m6v4/10 | [single run][fourBefore] | [four short runs][four0] | 11.59 → 9.58 CPU s reading CL3, 7.44 → 7.19 s wall |
| WAVE, m6v6/12 | [single run][fourBefore] | [four short runs][four0] | 3.21 → 3.13 CPU s reading CL3, 3.63 → 3.57 s wall |

The last three comparisons held the device and dictionary builds fixed.
They include removal of the redundant initialization of the destination
array. A 256-row table of 32 shuffle bytes per row covers the four
lengths in $[1,4]$. Each four-run address comes from the cumulative sum of
the gaps and separators, selected by a shuffle, plus the output ordinal.
This step is independent of sign decoding. [The text profile][hot2-calls]
also motivated widening the concurrent inverse transition walk and
checking a batch of 16 dictionary indices against the largest observed ID.
The result was essentially flat. Median resident inverse time at 12
requests was [162.74 ms][pin2] before and [162.82 ms][pin3] after.

The [native stack samples][hot0-calls] and [LLVM samples][hot1-calls]
record three seconds of collapsed leaf counts at a requested 1 ms
interval during a subsequent full queue, after at least one measured
pass. These include blocked system threads. They are neither CPU cycle
counts nor percentages of application work. Sampling can slow the
[instrumented runs][hot0]. The corresponding [LLVM runs][hot1] use
the same method. JPEG scan parsing and Huffman writing, MPEG slice
parsing and syntax packing, and the signed rank reader all appear in
the active samples. These dependencies explain why a peak integer
matrix product rate alone cannot predict these times.

## Separate clocks for the same bytes

Every number in the table is milliseconds per 1,024 documents. The two
load columns are the separately timed Metal I/O calls at the start of the
split and resident experiments. Each uses whole documents in requests
of at least 8 MiB except at the end, with up to 12 in flight. An earlier
read may have warmed some or all pages. The operating system's cache was
left intact. These are observed times to resident input, including buffer
allocation. The large differences between the two columns make it
particularly important to identify the load in any timing claim.

| Input | Load A | Load B | Parse | CL3 | Spell | Resident forward | Load + forward | Inverse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Text | 36.00 | 36.36 | [18.02][inkParse] | 8.97 | 105.13 | [110.78][inkReady] | [141.89][inkThrough] | [155.35][inkReady] |
| JPEG | 503.35 | 69.62 | [2,342.80][syntax] | 938.50 | 427.48 | [3,012.82][encode] | [3,083.29][pipe] | [2,829.50][encode] |
| MPEG | 640.83 | 74.62 | [3,348.40][syntax] | 1,244.46 | 590.28 | [4,305.79][encode] | [4,316.06][pipe] | [3,517.83][encode] |
| WAVE | 29.04 | 30.27 | [1,032.03][syntax] | 417.68 | 367.70 | [1,813.65][encode] | [1,845.06][pipe] | [1,485.32][encode] |
| RGB24 and PCM | 747.77 | 62.64 | [3,237.66][fieldAvParse] | 558.66 | 270.63 | [4,117.06][fieldAvReady] | [4,161.56][fieldAvThrough] | [3,929.24][fieldAvReady] |
| LLVM bitcode | 423.64 | 38.41 | [257.23][fieldModParse] | 168.36 | 148.18 | [471.19][fieldModReady] | [501.82][fieldModThrough] | [654.30][fieldModReady] |
| Stack histories | 774.90 | 65.75 | [67.21][fieldStkParse] | 24.89 | 31.65 | [119.08][fieldStkReady] | [167.88][fieldStkThrough] | [118.50][fieldStkReady] |

Load A, parse, CL3 and spell are from the first link in each row.
Load B, forward and inverse are from the second. The third times the
forward path starting at the first file request in each window. It uses
2 MiB extents and up to six in flight. Its inverse has its own clock
and is excluded from that column. The peak size of an individual ID
buffer and the total number of IDs can both change across sources.
None of the runs admits ID-only input on the forward side.

The [ready text receipts][inkReady-receipts.tsv.gz] include a source digest,
ID tape, reconstructed source and a prefix observation for each delivery.
The media and text rows use `95c577d7`. The other rows use `06286ae2`,
which delays strip storage until the first real strip. Each load column
has one observation per host. The text rows use m6v1/2/4/6/10/11/12,
four passes per host. Each other row has two passes per host. JPEG uses
m6v2/5/11 and the two program sources use m6v2/6/11. MPEG and uncompressed
video use m6v1/4/10. WAVE uses m6v3/6/12. Each machine processes the whole
cohort. These are single-machine medians. All requests use GPU-assisted
spelling and CPU expansion, with eight channels for WAVE and raw video,
twelve for the rest. The retention budget for these measurements was
1,536 MiB, except for the one-window isolated text runs at 6,144 MiB.
The streamed text run used four windows.

| Input | Forward cores | First prefix ms | First tape ms | With I/O prefix ms | With I/O tape ms | Inverse cores | Source GB/s | Billion IDs/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Text | 4.88 | 0.09 | 1.17 | 0.46 | 1.80 | 10.44 | 12.474 | 7.226 |
| JPEG | 10.28 | 19.80 | 30.19 | 24.46 | 34.24 | 10.96 | 0.901 | 1.613 |
| MPEG | 10.00 | 23.54 | 30.19 | 28.80 | 38.82 | 10.66 | 0.679 | 1.619 |
| WAVE | 6.69 | 0.12 | 11.76 | 0.52 | 15.99 | 7.74 | 0.624 | 1.656 |
| RGB24 and PCM | 6.58 | 0.15 | 17.86 | 0.68 | 25.92 | 7.10 | 0.614 | 0.621 |
| LLVM bitcode | 6.67 | 0.30 | 3.76 | 0.61 | 5.32 | 4.24 | 3.212 | 3.609 |
| Stack histories | 8.20 | 0.06 | 1.26 | 0.49 | 2.17 | 5.71 | 22.066 | 2.809 |

The rates divide original bytes or materialized IDs by resident forward
time. The first prefix includes the declaration. It does not imply that
the first entire document is ready. The text inverse returned the same
1,381,832,842 bytes at **8.89 GB/s** from 800,413,639 IDs. No ID file
was reused as a source for a forward measurement. In the other direction,
the inverse had no access to the original file or its parsed spans.
A warm file path can have an expensive load and still finish near the
resident forward time when other work hides it. A new source with a
different extent layout or cache state need not reproduce this result.

## One stream through the verified inverse

The earlier 32-bit series in the [atlas summary][summary] has 91
combinations of corpus, schedule and route. The rows below select the smallest median drain time among
the measured local Metal stream plans at `06286ae2`. All of them
start before the first read and include the inverse plus direct byte
and prefix comparisons. GPU channels are per-process submission slots
on one GPU. Stack uses CPU spelling in this table. All use CPU expansion.
A request includes one host worker. A pass is 1,024 documents on a
single machine. Times to early results are measured from queue start.

| Source | Requests | Passes | Elapsed ms | CPU cores | Prefix ms | First MiB of IDs ms | First return ms | Billion IDs/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Text][queueText] | 12 | 36 | 319.97 | 7.81 | 0.496 | 1.94 | 3.84 | 2.502 |
| [JPEG][queueMedia] | 16 | 9 | 5,463.50 | 11.39 | 29.92 | 42.39 | 76.55 | 0.889 |
| [MPEG][queueMedia] | 16 | 9 | 7,014.37 | 11.46 | 35.28 | 45.72 | 87.53 | 0.994 |
| [WAVE][queueMedia] | 8 | 9 | 3,228.54 | 7.36 | 0.765 | 15.49 | 28.31 | 0.930 |
| [RGB24 and PCM][queueFilm] | 8 | 6 | 7,934.13 | 6.92 | 0.680 | 20.42 | 37.00 | 0.322 |
| [LLVM bitcode][queueLLVM] | 12 | 9 | 1,138.40 | 5.26 | 0.979 | 5.69 | 11.65 | 1.494 |
| [Stack histories][stackFeed] | 12 | 9 | 302.89 | 6.89 | 0.472 | 2.06 | 3.29 | 1.103 |

These rates count each ID once, with forward and inverse both charged.
The [per-document evidence for text][queueText-trace.tsv.gz] and
[media][queueMedia-trace.tsv.gz] includes first prefix, tape and return
times. For example, text p95 encode and decode service were 1.99 and
3.02 ms at 12 channels. Eight gave an earlier first return (3.17 ms)
and a longer drain (332 ms). For JPEG this trade was 60.18 ms and
7.22 s at eight, compared to 76.55 ms and 5.46 s at sixteen.
MPEG gave 67.61 ms and 9.17 s at eight. For WAVE medians were within
1% across all three schedules. These are scheduling measurements. A
queue of one thousand tiny files presents a different workload.

The complete three-plan series for these seven inputs gave **267,264
deliveries** covering 489,240,918,945 source bytes and 587,883,526,794
IDs. Every prefix and returned source compared equal. There were 12,717
out-of-position completions among 178,437 file reads. All 149,211,668,700
GPU input bytes on text were supplied through the existing Metal allocation.
This last count spans all 108 passes on the twelve hosts. It excludes the
host tails and the separate operations that write or read the ID arrays.

The text comparison closest to the original 0.561 s used m6v1/4/10
and gave [0.488 s][quiet2] with the same 12 requests, individual files
and 256 ANE rows. Changing both the placement and file route gave
the 320 ms median above on all twelve hosts. The 111 ms resident
forward alone excludes reading, inverse and comparison and cannot
serve as the numerator or denominator for those full-queue ratios.


## Full queues on matched inputs

The reference here is `de229dc2` with the same timing boundaries,
source manifests, PathPiece-L entries and numbers of requests. These
runs start before opening the individual files. They finish after IDs,
verified inverse, prefix comparison and source comparison. They use
the same per-host plan rotation across three trials on each of three
machines per source. The table uses medians over those nine runs.
The ratio is the earlier median divided by the later median. The last
four columns describe the later run. Times to the first declaration
and first complete reconstruction are queue milestones and may refer
to different requests.

| Source | Plan | [Reference s][bulk4] | [Later s][bulk6] | Ratio | CPU cores | First prefix ms | First return ms | Forward and inverse open |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| JPEG | 12×1 @ 12 | 13.003 | 5.664 | 2.30× | 11.21 | 25.27 | 67.70 | 98.67% |
| MPEG | 12×1 @ 12 | 16.018 | 7.369 | 2.17× | 11.26 | 33.56 | 80.27 | 98.91% |
| WAVE | 8×1 @ 8 | 8.433 | 3.265 | 2.58× | 7.26 | 0.72 | 26.88 | 96.67% |
| Text | 8×1 @ 8 | 6.151 | 0.833 | 7.38× | 4.24 | 0.77 | 5.12 | 46.63% |

These medians use `060d4343` on the accelerated path, all request
channels able to send forward work to Metal, CPU expansion on both
sides of the comparison. The text hosts in this grid were m6v7/8/9.
Two of these machines also had high system GPU residency. The isolated
timing table above uses different text hosts. There is substantial
variation here. The text prefix actually arrived later despite much
earlier completion. Neither file opens nor ratios from this grid are
a measurement of the isolated dictionary kernel.

An [earlier][bulk5] and [later][bulk7] run with two device channels
and GPU expansion assisted by up to 256 ANE rows per request gave
12.984 → 7.099 s for JPEG, 15.883 → 9.084 s for MPEG, 8.591 → 3.650 s
for WAVE and 5.129 → 1.715 s for text. Across all seven placements,
each side delivered **258,048 full round trips** and 984,811,523,031
IDs, with every prefix and source comparison equal. These are repeated
deliveries of 4,096 distinct objects. A separate [three-way][expansion0]
[rotation of][expansion1] [expansion devices][expansion2] on continuous
queues informed the CPU choice. Device availability alone does not
make a small inverse job faster.

A [link-time optimized build][fusion0] yielded no convincing advantage
over [ordinary optimization][four0]. The subsequent [MPEG pass][vlc0]
at `5779fcd8` compiled the two run/level tables from FFmpeg within
its once-only initialization. If the first or second complete signed
word fits the 12-bit prefix, the fast path can consume it. The ordinary
reader retains responsibility for end markers, long codes and escapes.
On m6v1/4/10, parsing fell from 35.88 to 33.67 median CPU seconds.
The measured whole queue moved from 7.20 to 7.07 seconds in the
instrumented configuration. All three ID tables matched. This last
comparison is separate from the file grid above.

### What would ten times the source rate require?

On m6v1 the [controller observations][bulk6-pmp] for MPEG at 12
requests gave a median 74.6–78.6 GB/s over the three runs. On m6v2
JPEG gave 76.3–80.3 GB/s. On m6v6 WAVE gave 114.8–118.8 GB/s.
These are bounds of time-weighted controller histogram bins. Concurrent
apps and background traffic contribute. Neither the number of useful
matrix operations nor GPU occupancy can be deduced from them.
The short m6v7 text passes had no complete bins for the all-device
plan. They are missing observations.

For example, $B=2.923$ GB of MPEG leads to $K=6.969$ billion IDs,
each occupying four bytes. Entry and exit plus a write and read of
the complete ID array account for $2B+8K=61.60$ GB of logical access.
This does not count parsing state, sparse lists, assembly, dictionary
walks, comparison or cache reuse. A tenfold increase over the earlier
16.018 s measurement would require about 38.46 GB/s for those logical
endpoints. A tenfold increase over the later 7.369 s would require
83.59 GB/s there. Simply scaling today's *measured system traffic*
at fixed traffic per document by ten would ask for over 740 GB/s,
far above the [published interface](https://support.apple.com/en-us/128108).
The endpoint calculation alone proves no impossibility. Further gains
require eliminating intermediate traffic or moving more of it into
on-chip reuse as well as shortening the serial bit-reader dependency.



## Bytecode, histories and the original fields

The additional queues use the same public calls and the same comparisons.
The reference has one trial per machine and the later individual-file
runs have three. Medians pool the trials for each setting. The reference and later
columns compare matching requests and GPU expansion with up to 256 ANE
rows per request. The last column shows the separately measured continuous
file queue with CPU expansion. The latter also changes the placement.

| Input | Plan | Reference s | Later s | Speedup | Streaming plan, seconds |
|---|---|---:|---:|---:|---|
| RGB24 and PCM | 8×1 @ 8 | [34.428][videoRef] | [8.147][videoFinal] | 4.23× | 8×1 @ 8, [7.907][videoDMA] |
| LLVM bitcode | 12×1 @ 12 | [3.444][llvmRef] | [1.204][llvmFinal] | 2.86× | 8×1 @ 8, [1.119][llvmDMA] |
| Stack histories | 12×1 @ 12 | [0.645][stackRef] | [0.397][stackPair] | 1.62× | 12×1 CPU, [0.306][stackDMA] |

The timings start with known backend spans for LLVM. The [span
declarations](../src/data/enclosure_frames.py) are parsed before the
queue starts. The inverse does not have that input. The table cannot be
used to price producing a debug chart from a previously unseen program.

The 90-byte histories have many isolated changes. An isolated bit
of a non-touching witness word is a complete run if no predecessor
is open and the next word cannot extend the bit. That shortcut changed
the observed [stack acquisition][stackFlow9] from about 0.70 CPU s to
[0.58 CPU s][stackFlow10]. The [earlier][stackFinal] and
[later][stackPair] whole runs took about 401 and 397 ms. On the CPU-only
12-request plan, individual files took [320 ms][stackDirect] compared
with 612 ms earlier. The twofold gain did not hold for stack histories
at a fixed placement.

The [mixture of JPEG scan conventions][scanFinal] took 6.45 s on
m6v2/11 with 12 channels and CPU expansion. The sequential implementation
can pass one block and its exact occupancy onward immediately. A progressive
scan can refine earlier blocks. Its adapter retains Brunsli's coefficient
storage. Both paths publish the same kind of signed coefficient field.
The [controls][scanmix-tapes] are for that mixture, independent of the
4:4:4 source in the primary grid.

## What a literal vocabulary changes

For this comparison clocks include the inverse. The same CL3 data can be
spelled directly as byte IDs. In [literal mode][wordsFinal] even the
storage width changes, from four bytes to one. The [other leaves][altFinal]
keep 32-bit IDs. Below are total positions for 1,024 files. PathPiece
uses the [same vocabulary](../cmux-assets/main/closure-atlas/ccc/pathpiece.ccv)
as the primary experiment. The reference implementations are documented
in the [value tokenizer note](../docs/ccc-tokenizer.md).

| Source | Literal | PathPiece-L | MinGram | Land | Land 47 |
|---|---:|---:|---:|---:|---:|
| Text | 1,381,901,447 | 800,413,639 | 788,810,880 | 389,214,596 | 525,588,511 |
| JPEG | 4,994,888,806 | 4,858,688,020 | 4,853,102,059 | 4,973,239,288 | 4,982,797,543 |
| MPEG | 7,013,325,242 | 6,969,151,476 | 6,968,007,289 | 7,000,020,954 | 7,003,190,595 |
| WAVE | 3,271,334,819 | 3,003,675,802 | 2,991,132,596 | 3,213,128,191 | 3,213,791,692 |

Each of these additional runs had 12 CPU requests, with the alternative
leaves assigned one per machine and source. All 24,576 deliveries
returned the original bytes and prefix. This shows how expensive it
would be to compare time per ID without also specifying the IDs. These
models have different fitted entries, marker conventions and training
data. The numbers are neither an equal-vocabulary competition nor a
qualification of the other leaves for incremental policy actions.


## Source queues and backpressure

### Single-host continuous file stream

A local file (`enclosure_ingress.mm`) stays open. On arrival,
a read-only slab owns the loaded bytes. The next submission can start
before a parser consumes this slab. A consumer that needs a
borrowed value column pins the slab and returns it to the idle pool only
after the final alias disappears. The capacity limit below applies to idle
storage. Each extent can overshoot its target to include the last whole
document. A discontinuity in the requested file order forces a break.

The [first][pipe0], [second][pipe1], [third][pipe2] and [fourth][pipe3]
rotations ran every setting on all twelve hosts, three passes per setting
per host. These are medians of 24 warm queues after the first pass from
each host. All include extraction, writing, spelling, verification, inverse
and a direct comparison to the arriving source. The first four rows
measure the buffer policy. The last three come from a later build with
three request sizes rotated in the same way in [pass A][prefetch0], [pass B][prefetch1] and [pass C][prefetch2]. Compare rows within their respective groups.

| Target MiB | Depth | Idle MiB | New / reused slabs | Prefix ms | Queue ms | Peak RSS MB | CPU cores |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8 | 0 | 266 / 0 | 0.865 | 406.92 | 347 | 9.09 |
| 4 | 8 | 192 | 0 / 266 | 0.767 | 390.10 | 401 | 9.51 |
| 8 | 12 | 0 | 148 / 0 | 1.288 | 403.95 | 421 | 9.10 |
| 8 | 12 | 256 | 1 / 147 | 1.232 | 390.03 | 540 | 9.51 |
| 1 | 6 | 128 | 0 / 1,024 | 0.298 | 362.35 | 316 | 8.70 |
| 2 | 6 | 128 | 0 / 512 | 0.456 | 352.12 | 341 | 8.81 |
| 4 | 8 | 192 | 0 / 266 | 0.707 | 356.76 | 403 | 8.84 |

The 2 MiB setting is the queue default for these inputs. The 1 MiB
choice publishes the first declaration sooner. A declaration tells us a
prefix that can already be passed on. It provides no guarantee that all
values in that document have arrived or that the remaining document will
parse. At 2 MiB the producer spent a median 65.46 ms in acquisition and
replenishment. Some forward request and some inverse request were
simultaneously open for a median 98.94% of elapsed wall time. Both
figures count overlapping work. Neither measures intervals where every
worker was stalled.

At `b03baae0`, [native completion delivery][pipe4] released 1,532
extents in a different position from their submission order, out of
24,576 in 48 passes. An extent can contain multiple independent records.
All 49,152 records matched. With the same 2 MiB, six-slot policy, the
36 warm queues gave 348 ms, 8.47 cores and 341 MB peak RSS, with the
first prefix at 0.486 ms and the first reconstruction at 4.24 ms.
The step removes an ordering constraint. Its measured throughput gain
is small.

### Two-host continuous file stream

Here a single bounded feed extends through the inverse. An input flies
over Mesh once. The receiver assembles scattered 4 KiB pages into a
contiguous parser view and returns the slot credit. It can still be
processing earlier views. No second transfer supplies the answers.
Each trial reconstructs the source on the receiving Mac, compares it
and the offered prefix, and releases the output. For each cohort the
receiver had the manifest, the public options, the model-free dictionary
and the reference table used by the harness. No local file data was
needed on the receiver. Timers start after endpoint exchange and
warmup. These trials use 2 MiB, six slots, 12 requests except WAVE
and video at eight. The receiver wall time is the end-to-end measure.
The table gives medians over three text passes in each direction,
two for every other row.

| Source | Send → receive | Wall s | Physical GB/s | Sender CPU cores | Receiver CPU cores | In receive call ms | First prefix ms |
|---|---|---:|---:|---:|---:|---:|---:|
| [Text][direct16] | 3 → 5 | 0.433 | 3.193 | 0.32 | 8.22 | 197 | 1.42 |
| [Text][direct17] | 5 → 3 | 0.459 | 3.011 | 0.31 | 7.64 | 173 | 1.42 |
| [WAVE][direct18] | 3 → 5 | 3.957 | 0.286 | 0.06 | 7.46 | 193 | 1.46 |
| [JPEG][direct19] | 5 → 3 | 8.413 | 0.323 | 0.07 | 8.78 | 571 | 27.14 |
| [MPEG][direct20] | 5 → 3 | 11.506 | 0.254 | 0.06 | 8.83 | 487 | 39.67 |
| [LLVM][direct21] | 3 → 5 | 1.670 | 0.906 | 0.11 | 4.67 | 134 | 1.85 |
| [Stack][direct22] | 3 → 5 | 0.645 | 4.071 | 0.31 | 3.78 | 633 | 1.43 |
| [RGB24 and PCM][direct23] | 5 → 3 | 11.433 | 0.221 | 0.06 | 6.80 | 338 | 2.33 |

The receiver can spend most of the stack experiment taking deliveries.
For MPEG the sender spends about 11.06 s waiting for credits while the
receiver consumes compute. Quoting 0.254 GB/s as the speed of the link
would confound these two effects.

With active polling, [MPEG][direct12] occupied 1.00 sender core and
finished in 11.496 s. Bounded backoff and recycling receiver storage
reduced that use to 0.06 cores. [Text][direct8] took 419 ms with active
polling and 433 ms after the change. The [reverse direction][direct9]
went from 467 to 459 ms. The other early rows record [WAVE][direct10],
[JPEG][direct11], [LLVM][direct13], [stack][direct14] and [video][direct15].

At twelve slots, [text][direct24], [WAVE][direct25] and [MPEG][direct27]
ran, but the stack sender could not reserve the entire ring contiguously.
That attempt produced no observations. Only individual file loads require
contiguity. After splitting the reservation, both [stack passes][direct28]
finished in 631 ms. The matching [forward text][direct29],
[WAVE][direct30], [reverse text][direct31] and [JPEG][direct32]
measurements gave no consistent case for doubling the ring depth.



### What still runs after the last page

The three-way comparison at `06286ae2` separates receipt of the final input from
the final ID and the final reconstructed document. A forward run retains
the real IDs for an independent comparison with the earlier table and
for a fresh inverse outside that clock. A continuous run releases each
result and compares both its prefix and physical bytes inside the queue.
Timings start at receiver readiness with the direct path already warm.
The ingress clock includes the Metal source, transport and gathering the
arriving pages into contiguous parser inputs. That run starts parsing
only after stopping the ingress clock. All three timings use separate
runs. Their differences do not measure the inverse.

| Source | Send → receive | Windows | Ingress ms | Ingress GB/s | Sum after last pages, ms | Receive + forward, ms | Through inverse, ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Text | 3 → 5 | 1 | [358.17][direct78] | 3.858 | 0.79 | [360.07][direct61] | [416.21][direct53] |
| Text | 5 → 3 | 1 | [372.01][direct79] | 3.714 | 0.92 | [365.74][direct62] | [416.11][direct54] |
| WAVE | 3 → 5 | 7 | [282.02][direct71] | 4.016 | 1,714.65 | [2,057.64][direct63] | [3,890.03][direct55] |
| JPEG | 5 → 3 | 12 | [736.46][direct77] | 3.687 | 2,300.20 | [4,503.57][direct64] | [8,269.38][direct56] |
| MPEG | 5 → 3 | 16 | [868.70][direct73] | 3.365 | 4,134.17 | [6,449.78][direct65] | [10,800.89][direct57] |
| LLVM bitcode | 3 → 5 | 5 | [413.80][direct74] | 3.658 | 135.88 | [731.04][direct66] | [1,695.25][direct58] |
| Stack histories | 3 → 5 | 4 | [671.21][direct75] | 3.910 | 4.50 | [676.00][direct67] | [709.01][direct59] |
| RGB24 and PCM | 5 → 3 | 8 | [727.54][direct76] | 3.472 | 4,987.38 | [5,749.63][direct68] | [11,450.53][direct60] |

The window count refers to the ingress and forward measurements. The table
sums durations and residual durations across those windows. The
continuous path has one window for the full corpus. Text gives three
passes per direction, reported by median. Each other source gives two
passes of each kind. Every [ingress digest][direct78-receipts.tsv.gz], [forward tape][direct61-receipts.tsv.gz]
comparison and every [continuous return][direct53-receipts.tsv.gz] agreed,
18,432 documents per mode across the eight rows. The larger observed
post-arrival times for physical media are a reason to keep the
format-specific clocks visible when comparing transports.

On m6v3 → m6v5, the last ID followed the last page by 0.79 ms for
text. Reverse traffic took 0.92 ms from the last page. In both cases
almost all processing fit within the arrival interval. Summed over 16
MPEG windows this gap was 4,134 ms. A faster link need not significantly
shorten the latter. The timing of the forward window includes consuming
pages concurrently and backpressure on arrival. Increasing the number
of independent slots can move the last page *earlier* without bringing
the last ID forward.

The [preceding forward][direct41] and [continuous][direct33]
runs used the prior input binding. Those results, all retained alongside
the changed implementation, also show the same difference between
[text][direct42] and [MPEG][direct45].
The [first][direct69] and [second][direct70] preliminary text
measurements retained three windows. The two reported use the same
single window as the forward runs. An initial attempt for JPEG
(`direct72`) could not reserve its receive indices. The sender timed
out before exchanging any source data. A fresh pair of clients on
the same running bridge completed [both trials][direct77].


## Can a page be the dictionary input?

There are three independent decisions.

1. Has the physical read completed, including any transformation required
   by its transport? The local Metal resource is now available. The Mesh
   receiver has placed its scattered pages into one contiguous resource.
2. Is a surviving CL3 octet interval already that exact byte string?
   The parser can pin this region directly. For instance, a byte column
   with zero as its default and no actual zeroes has that property.
   The same cannot in general be assumed of quantized frequency levels
   or support gaps.
3. Do all the GPU intervals of a dispatch fit a shared buffer with
   representable offsets? [The packer](../src/data/piece_mesh_pack.h)
   rebases the first resource on a 16 KiB boundary. The 23 high bits
   of each descriptor are its relative source address. The nine low bits
   hold length minus one. Otherwise it gathers the eligible value
   intervals into a reusable buffer. In both cases the declared string
   order and control bytes are unchanged.

The retained owner spans all device accesses through completion. An
allocation can then rejoin the idle pool once its final user releases it.
This rule also applies when a single read holds two or more records.
The [command resources](../src/data/piece_commands.h) track binding
changes per argument. The allocation, issue and completion event are
distinct from dictionary decisions.

The [first direct run][viewQueue] avoided 66,315,597,168 bytes of input
copying in 48 passes, equal to every GPU value byte in that run. It
still materializes IDs and handles the CPU tails. The result is not a
zero-copy round trip. Comparing [the previous input][bookReady] with
[direct binding][viewReady] over the same seven machines, resident
time fell from 132.21 to 121.62 ms. The separate [spelling phase][viewParse]
fell to 107.16 ms. The initial [streaming result][viewThrough] was
159.94 ms. Its median first prefix took an unexpectedly long 14.38 ms.

### Retention explains why the clocks diverge

In the independent timing run the harness retains *all* inputs, IDs
and reconstructed outputs for each window. It checks them after both
timed regions. A production queue can release the first input far
earlier. The next table varies the measurement window and the idle
pool. Numbers cover the same text cohort with 12 request channels.
The first three rows pool four passes each on seven hosts, the last
three pool three passes each. Peak RSS is a process high water mark.
The read target and depth are held at 2 MiB and six throughout.

| Held budget MiB | Idle pool MiB | Windows | Load + forward ms | First prefix ms | Peak GB |
|---:|---:|---:|---:|---:|---:|
| 6,144 | 0 | 1 | [161.06][idle0] | 17.198 | 6.26 |
| 6,144 | 128 | 1 | [159.21][idle128] | 14.054 | 6.26 |
| 6,144 | 1,536 | 1 | [148.60][idle1536] | 0.564 | 6.25 |
| 384 | 128 | 15 | [160.57][window384] | 0.429 | 0.57 |
| 1,536 | 384 | 4 | [150.14][window1536] | 0.446 | 1.81 |
| 3,072 | 768 | 2 | [148.07][window3072] | 0.493 | 3.44 |

Reusing a working set removed the large repeated first-prefix cost.
This observation does not identify a specific allocator or kernel
event. The four-window setting is within 1.5% of the two-window
result and uses about half its memory. It became the default for
`ccc_stream --overlap`. The [continuous queue][viewLaunch] uses the
128 MiB idle pool. Across 36 warm passes on 12 hosts it returned every
byte in 332 ms with a 0.475 ms first prefix and a 310 MB peak. These
numbers include the inverse and comparisons.

[Direct Mesh][direct51] gave a 355 ms receive and forward median
in one direction and [370 ms][direct52] in reverse. The corresponding
continuous figures were [437 ms][direct49] and [458 ms][direct50].
This change helped resident processing. It had little effect on
delivery over the physical link.

### What was left for the dictionary

Any word crossing a cut would have to contain the two bytes adjacent
to the cut. Absence from the word-interior pair table proves independence
in one lookup. Presence only indicates that the question is outstanding.
The packer now seeks a clean pair up to 16 bytes earlier before searching
the trie. A cut is a physical split, never a new symbol. The public
dictionary has a 16-byte limit. Its longest fitted word here is 15 bytes.
At that width, a vector load can fetch the displacement to the next word
in its last lane. The inverse uses this only for overlapping stores that
own enough trailing bytes. A true 16-byte word retains all 16 bytes and
uses a separate width lookup. Tails always write their exact length.

Across [the boundary trial][pin4] and the [width trial][pin5], there
were 43,008 documents **per trial set** with source and tape receipts.
At 12 requests the former took 112.57 ms forward and 162.73 ms inverse.
The latter took 112.93 ms forward and 156.04 ms inverse. Separate
[continuous queues][cuts0] and [their repeats][cuts1] took 321 and
314 ms after the first pass. These are small differences. The retained
result is an implementation measurement, with no conclusion about
perplexity, model capacity or saturation of a concurrent trainer.


## When the parser knows a literal basis

Physical byte positions can be the value domain itself, as in an
executable region or a stack history. In a history the previous snapshot
defines the environment. At an address its residual is the XOR with
that environment. In a plain byte span it is the byte itself, with
zero inherited. The special case of a completely unchanged span still
has its declared extent. It owes no value action. An explicit new zero
in a changed register can owe a nonzero action.

For a group of up to 64 residuals let $w$ have bit $j$ set exactly
when residual $j$ is present. Let $p$ be the preceding high bit, $b$ the
group's base address and $a$ the cumulative number of survivors before
that group. In the native [input path](../src/data/enclosure_module.cc)
the word containing every maximal interval start is

$$
h=w\mathbin{\mathrm{AND}}\mathord{\sim}((w\ll 1)\mathbin{\mathrm{OR}}p).
$$

A single bit $d$ of $h$ names the pair

$$
\left(b+\operatorname{ctz}(d),\
a+\operatorname{popcount}(w\mathbin{\mathrm{AND}}(d-1))\right).
$$

The second coordinate names the first byte of the run in the compact
value column. The next coordinate, or the final total, implicitly
closes the run. This makes two work boundaries invisible, the machine
register edge and the change from an initial to an inherited environment.
If $h=w$, every set bit starts a run. Increasing the compact rank by
one at each set bit also gathers the correct byte. A last bit continued
in the next word has exactly one head.

A table of 256 eight-byte selectors costs 2 KiB. One selector lists
the live positions of a byte mask. Use it to shuffle the corresponding
eight residuals to the left. The next store advances by the number
of set bits, so uncommitted lanes never enter a value string. The
destination owns a 64-byte write window for all eight stores. The
implementation walks set bits for short tails and very sparse words.
The input witness uses unsigned matrix products where the target
supports them, with bit weights and unit weights as its two columns.
[The occupancy algebra](../src/data/enclosure_block.h) produces
an exact set and count. No floating-point multiply or threshold is
involved.

Below are median CPU milliseconds in each named operation, summed over
workers during a complete 1,024-document run on each of m6v2/6/11.
The launcher uses 12 channels with device expansion and 256 ANE rows.
Attribution includes monitoring overhead.

| Operation | Acquisition, stack | Acquisition, LLVM | Render, stack | Render, LLVM |
|---|---:|---:|---:|---:|
| Discover and append each run | [584][stackFlow10] | [1,833][llvm-bcFlow10] | 275 | 1,012 |
| Rank then gather | [524][stackFlow11] | [1,560][llvm-bcFlow11] | 273 | 999 |
| Gather by selectors | [590][stackFlow12] | [835][llvm-bcFlow12] | 274 | 990 |
| Fuse isolated witnesses | [499][stackFlow13] | [836][llvm-bcFlow13] | 273 | 1,001 |
| Copy each inherited row then apply changes | [500][stackFlow14] | — | 396 | — |
| Masked short deposits and vector recurrence | [501][stackFlow15] | [832][llvm-bcFlow15] | 281 | 388 |

The row-copy experiment lost time on these histories. The retained
implementation reconstructs in the final destination and uses the
original vector recurrence. For independent byte spans a short run
can use a 16-byte store if **both** the input and output have 16 bytes
left. The unselected lanes receive zero, the exact inherited value.
Every later change overwrites its own site. This proof needs the
canonical order of disjoint runs. Applying those stores concurrently
to adjacent ranges would introduce a write race.

The [complete placement ledger][placements] hashes the files produced
by `ccc_flow --receipts`, including source and ID digests, header
consistency and the returned byte comparison. In the first 439
entries, 432 complete 1,024-file tables matched their original table.
Seven attempts generated no complete table. Six of these belong to
`dig6`, where an empty-lane case in the AIR writer was subsequently
corrected (`8071c37d`). One belongs to `bands0-id`, after which the
syntax decoder's initialization was made thread safe (`66e0f316`).
The empty entries remain visible. They contribute no successful pass.


## What changes when all reads use the same queue settings?

At `79fcae28` we repeated the separate operations with the same **2 MiB
read target and six slots** as the local continuous stream. Parse,
CL3 and spell refer to consecutive **isolated** operations. The units
are milliseconds for all 1,024 records. Every receipt checked the
ID array against the original. The preloaded experiment reads the
whole file before beginning its first operation. The continuous
experiment can start computing once any complete record arrives.

| Source | Load | Parse | Write CL3 | Spell IDs |
|---|---:|---:|---:|---:|
| Text | 407.26 | [17.02][seekText] | 8.93 | 103.26 |
| JPEG | 76.15 | [2,343.69][seekCodec] | 943.17 | 432.14 |
| MPEG | 77.80 | [3,312.91][seekCodec] | 1,251.85 | 559.41 |
| WAVE | 32.02 | [1,045.17][seekCodec] | 422.64 | 381.56 |
| RGB24 and PCM | 751.72 | [3,218.04][seekVideo] | 560.77 | 285.82 |
| LLVM bitcode | 447.93 | [166.65][seekModParse] | 165.95 | 146.62 |
| Stack histories | 779.68 | [58.43][seekStkParse] | 25.11 | 31.17 |

For the text row the acquisition took over ten times the previous
36 ms. That is a read of the complete source, with no tokenizer on
the clock. We did not evict pages, measure device-level misses, or
isolate a causal effect of extent size from cache state. In the other
direction, one cannot expect a first read to sustain the rate seen in
a warm RAM-resident run. A pure read, a CPU-to-CPU copy and an entire
file-to-tape queue describe different work.

With the ranked byte gather and masked inverse, [resident LLVM][seekModReady]
took 396.35 ms forward and 605.48 ms inverse, and its
[overlapping forward][seekModThrough] took 437.86 ms. The
[resident history][seekStkReady] took 113.77 and 118.19 ms,
and [its file forward][seekStkThrough] took 164.06 ms. The widths of the
fields and all the dictionary IDs stayed fixed.

### Spending six vector lookups on 16 widths

To size the inverse, write $w_i=1+e_i$. The base byte comes from the
fact that all words are nonempty. The first 256 IDs have $e_i=0$.
For a vocabulary up through 1,024 IDs with maximum length 16, each
extra width occupies four bits. All other widths then fit in **384
bytes**. Separate the low two ID bytes from the two higher planes.
The second byte selects one of three 256-entry pages or the implicit
literal page. The low byte selects a packed pair and its low or high
nibble. Two 64-byte table lookups cover each page. The range predicate
still sees all four bytes of the ID. The ordinary width reader covers
the tail and dictionaries outside this domain.

[The width trial][pin6] on seven Macs delivered 43,008 completely
checked documents across 12 and 16 channels. At 12 the median inverse
was 152.71 ms. A [separate verifier walk][pin7] yielded 152.30 ms,
insufficient change to keep that second implementation. [JPEG, MPEG
and WAVE][widthA] used 2,809.79, 3,503.21 and 1,452.80 ms for their
inverse. [Video][widthB] took 3,755.33 ms. [History][widthC] took
121.31 ms and [LLVM][widthD] 604.63 ms. These last six measurements
use the common verifier at `96a06393`, with two passes per host and
three hosts per source. They include the change of input placement
back to 8 MiB and twelve requests for the independent load. The
register table did not improve all six inputs. The differences for
programs are small in comparison with the earlier change of residual
gather and placement.

## Uninterrupted delivery

The earlier split and overlapped forward runs keep all of a window's
tapes alive through an independent inverse. MPEG has 22 such windows
at 1,536 MiB. What does it cost to release the tapes as soon as they
are ready? At `28849d45` we added a `delivery` pass to
the same runner (`ccc_stream.py`). It hands off
**complete** tapes, observes their lengths and checks each early prefix.
On the file path the first timed operation is starting the consumers and
the first submission. On the resident path all source bytes are ready.
The last timed operation returns from the workers after the last handoff.
There is no per-window stop, hashing or inverse on this clock.

A separate pass on that same cohort retains real tapes for digest and
reconstruction comparisons. The two passes share the codec, content,
storage width and pool. The retained pass also checks that its ID count
equals the amount delivered. Its complete hashes apply to that pass
alone. The releasing pass logs whether its prefix compared equal, how
many IDs it handed off and when. It does not establish a complete tape
digest by checking the prefix. Each file pass processes the manifest
from the beginning and can benefit from the system cache.

[Text][passText], [media][passMedia], [raw recording][passVideo],
[bitcode][passLLVM] and [histories][passStack] first delivered 79,872
documents. At `89cba3eb` the feed uses a credit on **dequeue**, with
no per-request condition-variable accounting. At most two waiting
items per worker are permitted, in addition to the active workers,
the producer's current item and the read window. Metal views which
are already complete avoid a second thread handoff. A subsequent
series gave the following medians, still using 32-bit ID storage.
GB/s counts conventional source bytes. ID rates are decimal. Prefix, first tape and all tapes are times in ms
since the start of the queue. They can refer to different documents.

| Input | Passes | Channels | CPU cores | Prefix | First tape | All tapes | GB/s | Billion IDs/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Text in memory][lastText] | 36 | 12 | 2.88 | 0.089 | 1.158 | 105.49 | 13.10 | 7.59 |
| [Text from file][dequeueText] | 36 | 12 | 5.96 | 1.287 | 2.835 | 134.51 | 10.27 | 5.95 |
| [JPEG][lastMedia] | 6 | 12 | 10.80 | 23.473 | 33.659 | 2,883.64 | 0.94 | 1.68 |
| [MPEG][lastMedia] | 6 | 12 | 10.99 | 28.432 | 37.739 | 3,882.58 | 0.75 | 1.80 |
| [WAVE][lastMedia] | 6 | 8 | 6.90 | 0.611 | 14.225 | 1,845.07 | 0.61 | 1.63 |
| [RGB24 and PCM][lastVideo] | 6 | 8 | 6.81 | 0.676 | 20.027 | 4,134.01 | 0.61 | 0.62 |
| [LLVM bitcode][dequeueLLVM] | 9 | 12 | 5.46 | 0.776 | 4.629 | 423.90 | 3.57 | 4.01 |
| [Stack histories][dequeueStack] | 9 | 12 | 8.48 | 0.516 | 2.194 | 162.18 | 16.18 | 2.06 |

All but the resident row start with file ingress. Text runs three
passes per host on all 12 Minis. Programs use three passes on each
of m6v2/6/11. The other inputs use two passes on each of the same
three hosts per source as the earlier split table. The [resident
text comparison][lastText-receipts.tsv.gz] gave 105.22 ms holding
the entire result, 159.85 ms for its inverse and 36.72 ms for
the prior load. Throughput and first delivery answer different
questions. A [one-MiB read target][edgeText] gave 137.29 ms
and 1.332 ms to the first prefix. [Sixteen channels][edgeCast]
gave JPEG 2,791.42 ms and MPEG 3,799.13 ms, with later first
tapes at 35.565 and 46.457 ms.

The [full mixed queue][finalRound] returned 49,152 of 49,152
sources and agreed with every prefix, across four passes on each
Mini. Its median wall time was 315 ms, first prefix 0.484 ms,
first return 3.71 ms and process CPU time 7.79 cores. This queue
does its byte and prefix comparisons inside the clock and rotates
the input order. Restricting it to the original m6v1/4/10 gives
310 ms, about 1.81× relative to the earlier 561 ms. This comparison
changes file routing and inverse placement. The matched per-file
comparisons above have their own reference.

On m6v3 → m6v5, [the receive clock][direct84] gave 342.66 ms,
[receive and forward][direct80] 339.92 ms and [complete
replay][direct82] 404.18 ms. On m6v5 → m6v3 the corresponding
results were [347.22][direct85], [359.16][direct81] and
[406.25 ms][direct83]. All medians use three passes. The final
forward tape followed the final incoming extent by 1.057 and
0.771 ms, respectively. These are within-pass differences.
Subtracting the separately measured medians would, in one
direction, give an impossible negative duration.

## One token sequence, two storage widths

At `0d4e94f4` the same writer and reader can exchange immutable native
unsigned 16-bit views. For $V \le 65536$, the inclusion of the alphabet
$\{0,\ldots,V-1\}$ into either integer type is injective. The two logical
sequences coincide *index by index*. Converting to physical storage at
each ID commutes with concatenation, prefix restriction and the action
transition on a complete ID. For a cut in expanded bytes, the function
$B(j)$ above still uses exactly the same word widths. Offsets in ID
**storage bytes** are now $2j$ rather than $4j$. Breaking a word of
storage in half does not publish a new ID. A hash over physical tape
bytes must include the representation or normalize the typed values
before hashing.

- `CCC(leaf, id_bytes=2)` requests that layout. `CCC(leaf)` still uses
  four bytes per dictionary ID. The direct literal mode uses one byte.
  Headers, structural decisions and value words agree in storage width
  within a tape. The vocabulary must fit completely. Nothing changes
  in the support, value, metadata or source grammar.
- The AIR packer already emits 16-bit words on independent spans.
  The final gather can now keep their native size. Host tails and
  controls write the same size directly. For a short input the two
  absent high planes of a NEON width lookup are zero. The ordinary
  32-bit range decision still reads all four planes. Verification binds
  an expansion witness to the width as well as the dictionary, address
  and byte length.
- The host inverse and action cursor accept the typed view directly.
  `CCC.ids32(ids)` normalizes the tape for consumers that require the
  old format, including historical hash comparisons, the optional
  device inverse and the byte accumulator for mixed fragments. The
  default host inverse has no such conversion. Retain the element
  width when passing a bare buffer between processes.
- A measured receipt names the physical digest, the width and the
  digest after exact widening. Only the last is compared to the
  original ID hashes. Conversion and digest computation take place
  after timed reconstruction. The same fixed windows are charged
  against four bytes per ID for both widths. This keeps the request
  boundaries identical when measuring the effect of storage.

[Short IDs][shortReady] and [wide IDs][wordReady] both used three
passes on each of 12 machines, 1,024 documents per pass, 12 channels,
8 MiB source reads and one retention window. The preloaded comparison
holds the entire real tape for the independent inverse.

| Text | Forward ms | GB/s | Billion IDs/s | Inverse ms | Forward CPU cores | Inverse CPU cores |
|---|---:|---:|---:|---:|---:|---:|
| 32 bits | 104.79 | 13.19 | 7.64 | 161.13 | 5.17 | 10.35 |
| 16 bits | 98.96 | 13.96 | 8.09 | 145.35 | 2.79 | 10.02 |

The text tape went from 3,201,654,556 to 1,600,827,278 bytes. A complete
write and read saves 3.20 GB of logical access. The 6,969,151,476 MPEG
IDs similarly save 27.88 GB. Logical access is not a hardware traffic
counter. Most of the syntax walk, CL3 decisions and dictionary lookup
still occur. These operations explain why the wall-time gains are far
smaller than the change in storage.

### Across all seven file cohorts

The 16-bit run used identical channel counts and physical read settings
to the uninterrupted 32-bit run. The two file rows for a source were
recorded on the same hosts at different times. Timings are medians
in ms. The inverse column starts with the complete tapes of the retained
pass. It uses the independent clock described above. This is a total
of 79,872 handoffs plus 79,872 checked replays.

| Input | First prefix | First tape | File to tapes | GB/s | Billion IDs/s | Inverse |
|---|---:|---:|---:|---:|---:|---:|
| [Text][shortStream] | 1.245 | 2.801 | 128.04 | 10.79 | 6.25 | 143.17 |
| [JPEG][shortMedia] | 22.777 | 34.037 | 2,788.32 | 0.97 | 1.74 | 2,771.30 |
| [MPEG][shortMedia] | 27.935 | 34.904 | 3,763.93 | 0.78 | 1.85 | 3,403.65 |
| [WAVE][shortMedia] | 0.627 | 13.962 | 1,818.71 | 0.62 | 1.65 | 1,363.33 |
| [RGB24 and PCM][shortVideo] | 0.730 | 19.002 | 4,111.87 | 0.61 | 0.62 | 3,688.22 |
| [LLVM bitcode][shortLLVM] | 0.876 | 3.961 | 406.98 | 3.72 | 4.18 | 592.95 |
| [Stack histories][shortStack] | 0.505 | 2.082 | 156.09 | 16.81 | 2.14 | 128.55 |

The [retained text ledger][shortStream-receipts.tsv.gz] includes
the observed prefix agreement, timing and normalized tape comparison. The
[continuous round trip][shortRound] consumed all 800,413,639 IDs and
checked the return of every byte on each of 48 passes.
Its median was 288 ms, compared with 315 ms on the earlier wide run.
Restricting the two to m6v1/4/10 gives 282 and 310 ms. Document
identity and rotations are matched. Run order and background activity
remain uncontrolled. In particular the median on m6v8 was 604 ms
with short IDs and 632 ms with wide IDs.

### Where the CPUs were busy

Run `ccc_flow` with `--stream "$D/text.bin" --host-expand --id-bytes 2`
to attribute the fast path. These are **exclusive thread milliseconds
summed across workers** in 1,024-document queues on each host. This is
a selection of operations. It excludes the GPU's own execution time
and is affected by monitoring overhead. The median for each column
is independent. Syntax and transforms occur in analysis and render.
CL3 body emission and reading are measured by different hooks.
The reader also performs operations outside the measured read hook.

| Source | Analyze | Body | Spell | Expand | Verify | Read | Render |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Text][shortProse] | 59 | 31 | 251 | 601 | 597 | 53 | 54 |
| [JPEG][shortCosts] | 23,873 | 3,334 | 979 | 3,065 | 1,057 | 8,149 | 18,187 |
| [MPEG][shortCosts] | 32,747 | 5,594 | 1,330 | 3,714 | 1,183 | 10,045 | 21,757 |
| [WAVE][shortCosts] | 7,853 | 1,724 | 904 | 1,965 | 903 | 3,077 | 5,612 |
| [RGB24 and PCM][shortFields] | 22,296 | 2,226 | 731 | 1,921 | 788 | 6,766 | 16,407 |
| [LLVM bitcode][shortModules] | 756 | 710 | 309 | 695 | 311 | 186 | 386 |
| [Stack histories][shortEvents] | 521 | 149 | 92 | 139 | 43 | 110 | 292 |

Text here uses two passes on each of m6v1/2/4/6/10/11/12. The
[additional text sample][shortCosts] used one pass each on m6v7/8/9.
All other rows use one pass on each of the three hosts for that source.
All 35,840 reconstructed documents and prefixes agreed. The important
consequence for throughput is that even eliminating all of the **host**
spelling work would recover very little of the MPEG CPU time.

## Placing the verifier table

[The layout argument](../docs/metadata-dictionary-actions.md#15-separate-storage-from-action-choice)
explains the small change at `9f807fc5`. The known ID now locates
the column of the transition table. Only the last offset into that
column depends on the previous verifier state. The table holds the
same 5,449,728 bytes. The [expanded machine comparison][columns-edges]
found **zero differences** on all 5,231,616 state and action pairs,
including 5,190,372 accepted transitions and 41,244 rejections.
This covers the compiled PathPiece-L vocabulary used here. The
[document observations][columns-tapes] exercise the full reader.

Measured verification cost on text fell from [597][shortProse] to
[385][wordColumns] median CPU milliseconds across all workers per
1,024 documents. These were 14 passes per layout, two per host on
m6v1/2/4/6/10/11/12. The corresponding instrumented wall times were
329 and 316 ms. The [earlier text grid][shortSlots] and [media
grid][shortGrid] retain the preceding short-ID schedules. The
[unmonitored grid](#complete-local-queues) measures the whole queue
after the change.

Two frequency-list allocation changes were evaluated on the same
JPEG and MPEG input. The [occupancy count][bandsCost1] and
[speculative reservation][bandsCost2] runs took 5.43 and 5.34 s
on JPEG, 6.98 and 6.87 s on MPEG. The [simpler version][shortCosts]
had taken 5.33 and 6.88 s. There was no consistent benefit across
the two formats. The simpler writer is the one in the reported build.

### Storage equivalence beyond the fast path

Here each cell links a ledger with the source and normalized tape
identity of every file. On 1,024 text documents per row, the
host implementations produced identical ordered IDs at both widths.
The last row uses the separate JPEG corpus with sequential and
progressive scans and 4:4:4, 4:2:2 and 4:2:0 sampling. All early
declarations and returned source bytes agreed. These are identity
measurements. They say nothing about the live action language of a
different dictionary objective.

| Leaf and input | IDs per cohort | Short storage | Wide storage |
|---|---:|---|---|
| PathPiece-L text | 800,413,639 | [16-bit][leaf-pathpiece-2] | [32-bit][leaf-pathpiece-4] |
| MinGram text | 788,810,880 | [16-bit][leaf-mingram-2] | [32-bit][leaf-mingram-4] |
| Land text | 389,214,596 | [16-bit][leaf-land-2] | [32-bit][leaf-land-4] |
| Land 47 text | 525,588,511 | [16-bit][leaf-land47-2] | [32-bit][leaf-land47-4] |
| PathPiece-L mixed JPEG | 3,664,073,666 | [16-bit][leaf-mix-2] | [32-bit][leaf-mix-4] |

### Paired AIR trace comparison

The AIR kernel at `d2523a04` used a spare nibble to record the
predecessor's width. Its [resident run][widthFast1] reached 96.08 ms
on text with [the same IDs][widthFast1-receipts.tsv.gz]. The relevant
question for the file queue was whether this gain survived sustained
load. On each of the twelve Macs the simpler implementation A and the
candidate B ran in ABBA or BAAB order, reversing the order of channel
counts on the second pair. Each of [A][traceQA0], [B][traceQB0],
[the second A][traceQA1] and [the second B][traceQB1] includes three
rotations per channel count per machine. Pair by machine, plan,
rotation and visit. Each build returned 147,456 sources and prefixes
with no discrepancies.

| Channels | A median ms | B median ms | Pairs with B faster |
|---|---:|---:|---:|
| 12 | 273.855 | 273.093 | 36 / 72 |
| 8 | 275.599 | 277.374 | 37 / 72 |

The gain in the isolated observation did not reliably carry into the
queue. `41230add` restores A. The paired runs remain available so that
future changes can be compared with both.

## Reading only requested documents

A single release can ask for documents whose physical addresses jump
back and forth between different file formats. At `4f10967e` the
manifest reader (`ccc_ingress.py`) uses each
member's declared byte interval, kind and chart. It can batch adjacent
intervals from that order. A gap ends a request before either the local
Metal submission or the remote page list is constructed. The reader
never fills the gap with placeholder bytes. The parser sees a view of
the requested bytes. Neither the file offset nor the preceding document
is an input to its spelling. This is a selection of complete independent
objects. A restriction *inside* an object needs its own valid evidence
about the requested closures.

The [selection tool](../tools/closure_atlas/ccc_selection.py) uses
manifest rows alone. Physically concatenate four 1,024-document
bundles. For bundle $j$ in $0,1,2,3$, request its members numbered
$4i+j$ for $0\le i<256$, with $i$ the outer loop. Thus each release
has 1,024 distinct documents and **1,023 nonadjacent transitions**.
The text subset appears in both releases. An offset becomes useful
only because the directory already establishes the extent. In particular
we gained no authority to skip arbitrary unread entropy-coded symbols
inside a selected JPEG.

| Selection in release order | File bytes | Selected bytes | Bytes omitted | Mesh payload pages | IDs |
|---|---:|---:|---:|---:|---:|
| [Text, WAVE, LLVM, stack][logic] | [6,652,288,178][logic-layout] | 1,667,030,624 | 4,985,257,554 | 407,634 | [1,460,612,470][logic-tapes] |
| [Text, JPEG, MPEG, RGB24 + PCM][screen] | [9,546,027,053][screen-layout] | 2,383,245,074 | 7,162,781,979 | 582,248 | [3,767,253,735][screen-tapes] |

Per pair of releases the application requested 4,050,275,698 bytes.
**12,148,039,533 bytes** of the two physical files never entered the
requested ranges. Sender and receiver each counted exactly the selected
bytes and 1,024 extents per pass in all four remote modes. The page
column counts the sum of the ceilings of the individual lengths divided
by 4,096. Headers, credits, padding and filesystem read-ahead are outside
this payload ledger. The stored manifests and LLVM charts are prepared
before timing. In particular the sender does not transfer the LLVM
chart with each receipt.

### Clocks for the same selection

The first selection is local on m6v3 or sent to m6v5. The second is
local on m6v5 or sent to m6v3. Each uses 12 worker channels, 16-bit
ID storage and PathPiece-L. Times are ms per 1,024 documents, medians
of two full passes except for the single local load observation. The
isolated load column includes the receive copy for a remote source.
Each operation column has its own clock. The release column covers
load to last ID continuously. The last column covers a separate queue
running through the checked inverse.

| Selection and route | Load | Parse | CL3 | Spell | Inverse | Release | Through inverse |
|---|---:|---:|---:|---:|---:|---:|---:|
| First, local | [50.27][mixedSplit] | 414.02 | 159.40 | 164.20 | 828.81 | [710.18][mixedRead] | [1,457.99][mixedQ] |
| First, 3 → 5 | [450.29][direct132] | [393.43][direct132-phases] | 140.20 | 132.21 | 801.89 | [698.11][direct134] | [1,375.80][direct128] |
| Second, local | [75.92][mixedSplit] | 3,025.21 | 818.91 | 370.15 | 3,618.73 | [3,174.01][mixedRead] | [6,332.73][mixedQ] |
| Second, 5 → 3 | [648.51][direct133] | [3,131.23][direct133-phases] | 806.04 | 360.42 | 3,845.49 | [3,475.95][direct135] | [7,060.04][direct129] |

The uninterrupted receiver accepted the first selection in 698.11 ms
including transfers which took 450.29 ms on their own. Summing the
columns misses the overlap. The receiver and source hosts also change
roles, so the small apparent gain over the local time is weak evidence
for a placement preference. In the second selection the parser alone
took nearly five times as long as the remote ingress. A faster link
can only help the part still on the critical path.

For the [local split][mixedSplit-receipts.tsv.gz] and [retained local
forward][mixedRead-receipts.tsv.gz] all 8,192 comparisons of source,
normalized tape and inverse digests agreed with the original objects
and the independently recorded single-format tapes. Another 8,192
matched in the [first][direct132-receipts.tsv.gz] and
[second][direct133-receipts.tsv.gz] remote splits and the two retained
forwards. The first took [716.19 ms][direct130] over five windows
([first receipts][direct130-receipts.tsv.gz]). The second took
[3,781.30 ms][direct131] over ten windows ([second receipts][direct131-receipts.tsv.gz]).
Both handoffs checked prefix and count ([first][direct134-receipts.tsv.gz],
[second][direct135-receipts.tsv.gz]). Both continuous inverse runs
compared recovered bytes directly ([first][direct128-receipts.tsv.gz],
[second][direct129-receipts.tsv.gz]). The [rotated local queues][mixedQ-trace.tsv.gz]
include both selections and ten single-kind workers, for 24,576 byte
and prefix matches. All 12,288 also matched in the separate
[CPU attribution run][mixRevision]. These are repeated observations.

To reproduce, start with the original concatenations, sidecars and
environment [below](#reproducing-the-measurements). The concatenation
is a one-time layout for the measurement. The loader needs only a file
and an index of the desired regions. Run the indexer at both endpoints
and place the LLVM chart directory at `"$D/logic/charts"` on the reader.

```sh
cat "$D/text.bin" "$D/wav.bin" "$D/llvm-bc.bin" "$D/stack.bin" > "$D/logic.bin"
cat "$D/text.bin" "$D/jpeg.bin" "$D/mpeg.bin" "$D/video.bin" > "$D/screen.bin"
"$PY" -m tools.closure_atlas.ccc_selection "$S" "$D/logic" text wav llvm-bc stack
"$PY" -m tools.closure_atlas.ccc_selection "$S" "$D/screen" text jpeg mpeg video
for set in logic screen
do
    "$PY" -m tools.closure_atlas.ccc_stream "$D/$set" "$set" "$D/$set.bin" \
        "$D/$set/tapes.tsv" "$V" "$D/$set-receipts.tsv" --library "$G" \
        --plans 12x1@12 --repeat 2 --overlap --delivery --reuse 128 \
        --id-bytes 2 > "$D/$set.tsv"
done
```

Use `--split --budget 1536` in place of `--overlap --delivery --reuse 128`
for the local breakdown. The same five input arguments work for the
direct service below. Use the pair's own exchange and output paths,
`--plan 12x1@12 --budget 2048 --repeat 2` and a fresh exchange for each
mode. `ccc_queue` takes `mixed` for the kind when using these manifests.
`ad17377f` moves the mandatory kind to the last TSV column. All field
values and addresses are the same as in the first local runs.

## Reproducing the measurements

Use a worker checkout with CPython 3.12, the same Python dependencies
as the [atlas](../tools/closure_atlas), and the Apple compiler with
Metal 4 support. The compiler for the AIR library came from Mesh revision
`08fcbca71eace57aacc5f12c9739f6b1a4ae8431`. `MESH_ROOT` locates the
compiler, while `MESH_CLIENT_ROOT` locates the installed bridge client
when building the fabric variant. Use the existing paired service for
that variant. The local measurement needs only `--ingress`. The
[build](../tools/build_enclosure.sh) pins Brunsli and Brotli and the
[syntax build](../tools/build_mpeg_syntax.sh) pins FFmpeg 7.1.1.

For example, use a fresh worker output directory `D` and the worker
interpreter `PY`. The following produces the text corpus and measures
the full queue, with no LLVM or media generator in that loop.

```sh
export PY
export CCC_CPU_FLAGS=-mcpu=native
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$D/build:$PWD${PYTHONPATH:+:$PYTHONPATH}"
A=cmux-assets/main/closure-atlas
S="$A/ccc/actions/documents"
V="$A/ccc/pathpiece.ccv"
G="$D/build/ccc.metallib"
mkdir -p "$D/modules"
sh tools/build_enclosure.sh "$D/build"
sh tools/build_enclosure.sh "$D/build" --mesh
sh tools/build_enclosure.sh "$D/build" --ingress
set --
while IFS="$(printf '\t')" read -r index module
do
    set -- "$@" "$module"
done < "$S/modules.tsv"
git archive 4d7a8e14 "$@" | tar -xf - -C "$D/modules"
"$PY" -m tools.closure_atlas.ccc_corpus "$A" text "$D/text" --text "$D/modules"
LC_ALL=C cat "$D"/text/*.txt > "$D/text.bin"
"$PY" -m tools.closure_atlas.ccc_queue "$D/text" text "$D/services.tsv" \
    --stream "$D/text.bin" --dictionary "$V" --library "$G" \
    --plans 8x1@8 10x1@10 12x1@12 16x1@16 --id-bytes 2 --repeat 3 > "$D/queues.tsv"
```

The numbered file names sort in manifest order. General inputs can have
different order, so concatenate them using the manifest. For the other
cohorts substitute the corresponding input folder, source kind, packed
source file and reference table. Build the MPEG adapter with
`sh tools/build_mpeg_syntax.sh "$D/build"`. The program data use
[the LLVM builders](../tools/closure_atlas/build_programs.sh). Generated
files and their source manifests precede any timing. Compiler, encoder
or source differences can change the corpus. The per-document hashes
make that distinction visible.

```sh
"$PY" -m tools.closure_atlas.ccc_flow "$D/text" text "$V" \
    --plans 12x1@12 --library "$G" --receipts > "$D/identity.tsv"
for mode in split ready16 stream16
do
    set -- --budget 6144
    case "$mode" in
        split) set -- "$@" --split --id-bytes 2 ;;
        ready16) set -- --delivery --id-bytes 2 --budget 6144 ;;
        stream16) set -- --delivery --overlap --id-bytes 2 --budget 1536 --reuse 128 ;;
    esac
    "$PY" -m tools.closure_atlas.ccc_stream "$D/text" text "$D/text.bin" \
        "$S/text-tapes.tsv" "$V" "$D/$mode-receipts.tsv" --library "$G" \
        --plans 12x1@12 --repeat 3 "$@" > "$D/$mode.tsv"
done
```

These are the commands for the short-ID text grid and phase figures.
Pass `--receipts --automaton "$D/check.tsv" --host-expand --id-bytes 2`
to `ccc_flow` for a document ledger and the completed verifier comparison.
In the latest series the split and ready commands use the default
8 MiB target and depth twelve. For the earlier 2 MiB split measurements, pass `--extent 2 --depth 6`
when loading into memory. The other non-text cohorts used `--budget 1536`
in every local phase. Use `--id-bytes 4` to repeat the delivery
protocol with the original dictionary storage width. For the file
queue the same option selects ID storage for both directions.

`ccc_flow --receipts` emits the reference format with no rates. To use
a new corpus, generate that table from a known revision and keep it
fixed across candidates. It identifies which experiment ran. Its digest
does not reach the codec. `ccc_stream` uses counts only to size the
measurement windows, and applies the digest comparison outside the
clocks. The continuous consumer (`ccc_queue.py`)
takes no reference tape or count. Rotating the plan order and the
starting item spreads file and placement effects across repeated runs.
The [dashboard generator](../tools/closure_atlas/ccc_dashboard.py)
combines the retained TSVs, with links to the underlying observations.

For a direct pair, use the same `build_enclosure.sh` with `--fabric` in
place of `--ingress` on both hosts. Build the ingress extension on
each host. Its executable search path refers to that host’s installed
Mesh client. Copying the first host’s extension to the second caused
one loader error before timing. The second host was built locally
before recording its results. The receiver reads the manifest,
options, dictionary and reference ledger. Only the sender opens the
source file. Run the following on each host with corresponding
paths, setting `role=--send` on the sender and `role=` on the receiver.
`exchange` is a fresh, absent directory on each host. During startup
copy each `local.bin` to a temporary file on its peer and atomically
rename the delivered file to `peer.bin`. Only the endpoint descriptors
travel this way.

```sh
"$PY" -m tools.closure_atlas.ccc_fabric "$D/text" text "$D/text.bin" \
    "$S/text-tapes.tsv" "$V" "$D/remote-receipts.tsv" --library "$G" \
    --exchange "$exchange" --repeat 3 --budget 6144 --plan 12x1@12 \
    --extent 2 --depth 6 --id-bytes 2 --delivery $role > "$D/remote.tsv"
```

Omit `--delivery` for ingress alone. To time the isolated operations
on the received views, replace it with `--split "$D/remote-phases.tsv"`
on both sides. Only the receiver opens the phase file. Select `--overlap`
for retained tapes and `--continuous` for the full inverse queue. For
other sources use `--budget 2048 --repeat 2` with the channel counts
[above](#isolate-the-operations-on-actual-received-pages).
The paired delivery measurements used `70a310b5`. The isolated
receiver clocks used `205b3e0d`. Both use the tokenizer from `9f807fc5`. The ordinary library API and its physical lifetime
rules are in [section 14](../docs/metadata-dictionary-actions.md#14-physical-arrival-and-semantic-release).

## Scope of the observations

All timings are for particular documents, queue plans and machines.
The software uses registered Mesh pages and shared Metal I/O resources.
It does not observe each physical DMA transaction. The separate reads
can hit the operating system cache. No step here shows a cold disk
bandwidth, a hardware ceiling, a stall-free kernel or sufficient delivery
for a particular concurrent trainer. No model was trained in this work.
The observed throughput is for the exact CL3 spelling and inverse.
Neither cross-modal transfer nor a comparison of language-model quality
follows from this measurement.

[phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/phases.tsv
[pieceSplitText]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pieceSplitText.tsv
[pieceSplitAV]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pieceSplitAV.tsv
[pieceSplitWav]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pieceSplitWav.tsv
[pieceSplitVideo]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pieceSplitVideo.tsv
[pieceSplitLLVM]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pieceSplitLLVM.tsv
[pieceSplitStack]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pieceSplitStack.tsv
[shortColumns]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortColumns.tsv
[shortColumnFile]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortColumnFile.tsv
[pieceReadyAV]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pieceReadyAV.tsv
[shortColumnAV]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortColumnAV.tsv
[pieceReadyWav]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pieceReadyWav.tsv
[shortColumnWav]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortColumnWav.tsv
[pieceReadyVideo]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pieceReadyVideo.tsv
[shortColumnVideo]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortColumnVideo.tsv
[pieceReadyLLVM]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pieceReadyLLVM.tsv
[shortColumnLLVM]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortColumnLLVM.tsv
[pieceReadyStack]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pieceReadyStack.tsv
[shortColumnStack]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortColumnStack.tsv
[shortColumnFile-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortColumnFile-receipts.tsv.gz
[shortColumnAV-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortColumnAV-receipts.tsv.gz
[wordText]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/wordText.tsv
[wordMedia]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/wordMedia.tsv
[wordField]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/wordField.tsv
[wordLLVM]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/wordLLVM.tsv
[wordStack]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/wordStack.tsv
[summary]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/summary.tsv
[wordText-trace.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/wordText-trace.tsv.gz
[wordMedia-trace.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/wordMedia-trace.tsv.gz
[shortPass]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortPass.tsv
[quiet1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/quiet1.tsv
[direct118]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct118.tsv
[direct118-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct118-phases.tsv
[direct119]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct119.tsv
[direct119-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct119-phases.tsv
[direct120]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct120.tsv
[direct120-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct120-phases.tsv
[direct121]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct121.tsv
[direct121-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct121-phases.tsv
[direct122]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct122.tsv
[direct122-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct122-phases.tsv
[direct123]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct123.tsv
[direct123-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct123-phases.tsv
[direct124]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct124.tsv
[direct124-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct124-phases.tsv
[direct125]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct125.tsv
[direct125-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct125-phases.tsv
[direct122-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct122-receipts.tsv.gz
[direct86]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct86.tsv
[direct102]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct102.tsv
[direct110]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct110.tsv
[direct88]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct88.tsv
[direct87]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct87.tsv
[direct103]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct103.tsv
[direct111]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct111.tsv
[direct89]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct89.tsv
[direct90]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct90.tsv
[direct104]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct104.tsv
[direct112]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct112.tsv
[direct96]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct96.tsv
[direct91]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct91.tsv
[direct105]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct105.tsv
[direct113]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct113.tsv
[direct97]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct97.tsv
[direct92]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct92.tsv
[direct106]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct106.tsv
[direct114]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct114.tsv
[direct98]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct98.tsv
[direct93]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct93.tsv
[direct107]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct107.tsv
[direct115]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct115.tsv
[direct99]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct99.tsv
[direct94]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct94.tsv
[direct108]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct108.tsv
[direct116]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct116.tsv
[direct100]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct100.tsv
[direct95]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct95.tsv
[direct109]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct109.tsv
[direct117]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct117.tsv
[direct101]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct101.tsv
[direct102-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct102-receipts.tsv.gz
[direct86-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct86-receipts.tsv.gz
[direct88-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct88-receipts.tsv.gz
[direct136-resident]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct136-resident.tsv
[direct136]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct136.tsv
[direct138]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct138.tsv
[direct146]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct146.tsv
[direct137-resident]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct137-resident.tsv
[direct137]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct137.tsv
[direct139]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct139.tsv
[direct147]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct147.tsv
[direct152-resident]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct152-resident.tsv
[direct152]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct152.tsv
[direct158]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct158.tsv
[direct164]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct164.tsv
[direct153-resident]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct153-resident.tsv
[direct153]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct153.tsv
[direct159]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct159.tsv
[direct165]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct165.tsv
[direct154-resident]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct154-resident.tsv
[direct154]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct154.tsv
[direct160]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct160.tsv
[direct166]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct166.tsv
[direct155-resident]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct155-resident.tsv
[direct155]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct155.tsv
[direct161]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct161.tsv
[direct167]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct167.tsv
[direct156-resident]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct156-resident.tsv
[direct156]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct156.tsv
[direct162]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct162.tsv
[direct168]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct168.tsv
[direct157-resident]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct157-resident.tsv
[direct157]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct157.tsv
[direct163]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct163.tsv
[direct169]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct169.tsv
[direct142-resident]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct142-resident.tsv
[direct142]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct142.tsv
[direct144]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct144.tsv
[direct148]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct148.tsv
[direct143-resident]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct143-resident.tsv
[direct143]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct143.tsv
[direct145]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct145.tsv
[direct149]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct149.tsv
[direct140]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct140.tsv
[direct141]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct141.tsv
[direct150]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct150.tsv
[direct151]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct151.tsv
[direct147-resident]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct147-resident.tsv
[direct136-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct136-phases.tsv
[direct154-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct154-phases.tsv
[direct137-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct137-phases.tsv
[direct152-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct152-phases.tsv
[direct153-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct153-phases.tsv
[direct155-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct155-phases.tsv
[direct156-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct156-phases.tsv
[direct157-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct157-phases.tsv
[direct136-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct136-receipts.tsv.gz
[direct138-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct138-receipts.tsv.gz
[direct146-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct146-receipts.tsv.gz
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
[resident1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/resident1.tsv
[resident0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/resident0.tsv
[local0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/local0.tsv
[paired0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/paired0.tsv
[duplex0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/duplex0.tsv
[separate0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/separate0.tsv
[videoFlow4]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/videoFlow4.tsv
[videoFlow6]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/videoFlow6.tsv
[videoFlow7]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/videoFlow7.tsv
[videoFlow8]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/videoFlow8.tsv
[videoFlow9]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/videoFlow9.tsv
[pcm0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pcm0.tsv
[pcm1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pcm1.tsv
[freq0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/freq0.tsv
[freq1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/freq1.tsv
[freq2]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/freq2.tsv
[gaps0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/gaps0.tsv
[gaps1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/gaps1.tsv
[stackFlow4]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackFlow4.tsv
[stackFlow6]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackFlow6.tsv
[llvm-bcFlow4]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvm-bcFlow4.tsv
[llvm-bcFlow5]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvm-bcFlow5.tsv
[llvm-bcFlow6]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvm-bcFlow6.tsv
[stackFlow7]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackFlow7.tsv
[llvm-bcFlow7]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvm-bcFlow7.tsv
[stackFlow8]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackFlow8.tsv
[llvm-bcFlow8]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvm-bcFlow8.tsv
[fourBefore]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/fourBefore.tsv
[four0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/four0.tsv
[hot2-calls]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/hot2-calls.tsv
[pin2]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pin2.tsv
[pin3]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pin3.tsv
[hot0-calls]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/hot0-calls.tsv
[hot1-calls]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/hot1-calls.tsv
[hot0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/hot0.tsv
[hot1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/hot1.tsv
[inkParse]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/inkParse.tsv
[inkReady]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/inkReady.tsv
[inkThrough]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/inkThrough.tsv
[syntax]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/syntax.tsv
[encode]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/encode.tsv
[pipe]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pipe.tsv
[fieldAvParse]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/fieldAvParse.tsv
[fieldAvReady]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/fieldAvReady.tsv
[fieldAvThrough]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/fieldAvThrough.tsv
[fieldModParse]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/fieldModParse.tsv
[fieldModReady]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/fieldModReady.tsv
[fieldModThrough]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/fieldModThrough.tsv
[fieldStkParse]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/fieldStkParse.tsv
[fieldStkReady]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/fieldStkReady.tsv
[fieldStkThrough]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/fieldStkThrough.tsv
[inkReady-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/inkReady-receipts.tsv.gz
[queueText]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/queueText.tsv
[queueMedia]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/queueMedia.tsv
[queueFilm]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/queueFilm.tsv
[queueLLVM]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/queueLLVM.tsv
[stackFeed]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackFeed.tsv
[queueText-trace.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/queueText-trace.tsv.gz
[queueMedia-trace.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/queueMedia-trace.tsv.gz
[quiet2]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/quiet2.tsv
[bulk4]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/bulk4.tsv
[bulk6]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/bulk6.tsv
[bulk5]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/bulk5.tsv
[bulk7]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/bulk7.tsv
[expansion0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/expansion0.tsv
[expansion1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/expansion1.tsv
[expansion2]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/expansion2.tsv
[fusion0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/fusion0.tsv
[vlc0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/vlc0.tsv
[bulk6-pmp]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/bulk6-pmp.tsv
[videoRef]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/videoRef.tsv
[videoFinal]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/videoFinal.tsv
[videoDMA]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/videoDMA.tsv
[llvmRef]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvmRef.tsv
[llvmFinal]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvmFinal.tsv
[llvmDMA]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvmDMA.tsv
[stackRef]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackRef.tsv
[stackPair]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackPair.tsv
[stackDMA]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackDMA.tsv
[stackFlow9]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackFlow9.tsv
[stackFlow10]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackFlow10.tsv
[stackFinal]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackFinal.tsv
[stackDirect]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackDirect.tsv
[scanFinal]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/scanFinal.tsv
[wordsFinal]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/wordsFinal.tsv
[altFinal]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/altFinal.tsv
[pipe0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pipe0.tsv
[pipe1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pipe1.tsv
[pipe2]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pipe2.tsv
[pipe3]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pipe3.tsv
[prefetch0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/prefetch0.tsv
[prefetch1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/prefetch1.tsv
[prefetch2]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/prefetch2.tsv
[pipe4]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pipe4.tsv
[direct16]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct16.tsv
[direct17]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct17.tsv
[direct18]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct18.tsv
[direct19]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct19.tsv
[direct20]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct20.tsv
[direct21]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct21.tsv
[direct22]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct22.tsv
[direct23]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct23.tsv
[direct12]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct12.tsv
[direct8]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct8.tsv
[direct9]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct9.tsv
[direct10]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct10.tsv
[direct11]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct11.tsv
[direct13]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct13.tsv
[direct14]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct14.tsv
[direct15]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct15.tsv
[direct24]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct24.tsv
[direct25]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct25.tsv
[direct27]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct27.tsv
[direct28]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct28.tsv
[direct29]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct29.tsv
[direct30]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct30.tsv
[direct31]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct31.tsv
[direct32]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct32.tsv
[direct78]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct78.tsv
[direct61]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct61.tsv
[direct53]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct53.tsv
[direct79]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct79.tsv
[direct62]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct62.tsv
[direct54]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct54.tsv
[direct71]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct71.tsv
[direct63]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct63.tsv
[direct55]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct55.tsv
[direct77]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct77.tsv
[direct64]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct64.tsv
[direct56]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct56.tsv
[direct73]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct73.tsv
[direct65]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct65.tsv
[direct57]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct57.tsv
[direct74]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct74.tsv
[direct66]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct66.tsv
[direct58]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct58.tsv
[direct75]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct75.tsv
[direct67]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct67.tsv
[direct59]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct59.tsv
[direct76]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct76.tsv
[direct68]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct68.tsv
[direct60]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct60.tsv
[direct78-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct78-receipts.tsv.gz
[direct61-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct61-receipts.tsv.gz
[direct53-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct53-receipts.tsv.gz
[direct41]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct41.tsv
[direct33]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct33.tsv
[direct42]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct42.tsv
[direct45]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct45.tsv
[direct69]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct69.tsv
[direct70]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct70.tsv
[viewQueue]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/viewQueue.tsv
[bookReady]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/bookReady.tsv
[viewReady]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/viewReady.tsv
[viewParse]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/viewParse.tsv
[viewThrough]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/viewThrough.tsv
[idle0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/idle0.tsv
[idle128]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/idle128.tsv
[idle1536]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/idle1536.tsv
[window384]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/window384.tsv
[window1536]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/window1536.tsv
[window3072]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/window3072.tsv
[viewLaunch]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/viewLaunch.tsv
[direct51]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct51.tsv
[direct52]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct52.tsv
[direct49]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct49.tsv
[direct50]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct50.tsv
[pin4]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pin4.tsv
[pin5]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pin5.tsv
[cuts0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/cuts0.tsv
[cuts1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/cuts1.tsv
[llvm-bcFlow10]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvm-bcFlow10.tsv
[stackFlow11]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackFlow11.tsv
[llvm-bcFlow11]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvm-bcFlow11.tsv
[stackFlow12]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackFlow12.tsv
[llvm-bcFlow12]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvm-bcFlow12.tsv
[stackFlow13]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackFlow13.tsv
[llvm-bcFlow13]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvm-bcFlow13.tsv
[stackFlow14]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackFlow14.tsv
[stackFlow15]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/stackFlow15.tsv
[llvm-bcFlow15]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/llvm-bcFlow15.tsv
[placements]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/placements.tsv
[seekText]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/seekText.tsv
[seekCodec]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/seekCodec.tsv
[seekVideo]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/seekVideo.tsv
[seekModParse]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/seekModParse.tsv
[seekStkParse]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/seekStkParse.tsv
[seekModReady]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/seekModReady.tsv
[seekModThrough]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/seekModThrough.tsv
[seekStkReady]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/seekStkReady.tsv
[seekStkThrough]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/seekStkThrough.tsv
[pin6]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pin6.tsv
[pin7]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/pin7.tsv
[widthA]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/widthA.tsv
[widthB]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/widthB.tsv
[widthC]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/widthC.tsv
[widthD]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/widthD.tsv
[passText]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/passText.tsv
[passMedia]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/passMedia.tsv
[passVideo]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/passVideo.tsv
[passLLVM]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/passLLVM.tsv
[passStack]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/passStack.tsv
[lastText]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/lastText.tsv
[dequeueText]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/dequeueText.tsv
[lastMedia]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/lastMedia.tsv
[lastVideo]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/lastVideo.tsv
[dequeueLLVM]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/dequeueLLVM.tsv
[dequeueStack]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/dequeueStack.tsv
[lastText-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/lastText-receipts.tsv.gz
[edgeText]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/edgeText.tsv
[edgeCast]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/edgeCast.tsv
[finalRound]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/finalRound.tsv
[direct84]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct84.tsv
[direct80]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct80.tsv
[direct82]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct82.tsv
[direct85]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct85.tsv
[direct81]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct81.tsv
[direct83]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct83.tsv
[shortReady]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortReady.tsv
[wordReady]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/wordReady.tsv
[shortStream]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortStream.tsv
[shortMedia]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortMedia.tsv
[shortVideo]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortVideo.tsv
[shortLLVM]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortLLVM.tsv
[shortStack]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortStack.tsv
[shortStream-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortStream-receipts.tsv.gz
[shortRound]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortRound.tsv
[shortProse]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortProse.tsv
[shortCosts]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortCosts.tsv
[shortFields]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortFields.tsv
[shortModules]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortModules.tsv
[shortEvents]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortEvents.tsv
[columns-edges]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/columns-edges.tsv
[columns-tapes]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/columns-tapes.tsv
[wordColumns]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/wordColumns.tsv
[shortSlots]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortSlots.tsv
[shortGrid]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/shortGrid.tsv
[bandsCost1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/bandsCost1.tsv
[bandsCost2]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/bandsCost2.tsv
[leaf-pathpiece-2]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/leaf-pathpiece-2.tsv
[leaf-pathpiece-4]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/leaf-pathpiece-4.tsv
[leaf-mingram-2]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/leaf-mingram-2.tsv
[leaf-mingram-4]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/leaf-mingram-4.tsv
[leaf-land-2]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/leaf-land-2.tsv
[leaf-land-4]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/leaf-land-4.tsv
[leaf-land47-2]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/leaf-land47-2.tsv
[leaf-land47-4]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/leaf-land47-4.tsv
[leaf-mix-2]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/leaf-mix-2.tsv
[leaf-mix-4]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/leaf-mix-4.tsv
[widthFast1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/widthFast1.tsv
[widthFast1-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/widthFast1-receipts.tsv.gz
[traceQA0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/traceQA0.tsv
[traceQB0]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/traceQB0.tsv
[traceQA1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/traceQA1.tsv
[traceQB1]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/traceQB1.tsv
[logic]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/logic.tsv
[logic-layout]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/logic-layout.tsv
[logic-tapes]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/logic-tapes.tsv
[screen]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/screen.tsv
[screen-layout]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/screen-layout.tsv
[screen-tapes]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/screen-tapes.tsv
[mixedSplit]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/mixedSplit.tsv
[mixedRead]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/mixedRead.tsv
[mixedQ]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/mixedQ.tsv
[direct132]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct132.tsv
[direct132-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct132-phases.tsv
[direct134]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct134.tsv
[direct128]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct128.tsv
[direct133]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct133.tsv
[direct133-phases]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct133-phases.tsv
[direct135]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct135.tsv
[direct129]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct129.tsv
[mixedSplit-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/mixedSplit-receipts.tsv.gz
[mixedRead-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/mixedRead-receipts.tsv.gz
[direct132-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct132-receipts.tsv.gz
[direct133-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct133-receipts.tsv.gz
[direct130]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct130.tsv
[direct130-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct130-receipts.tsv.gz
[direct131]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct131.tsv
[direct131-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct131-receipts.tsv.gz
[direct134-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct134-receipts.tsv.gz
[direct135-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct135-receipts.tsv.gz
[direct128-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct128-receipts.tsv.gz
[direct129-receipts.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/direct129-receipts.tsv.gz
[mixedQ-trace.tsv.gz]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/mixedQ-trace.tsv.gz
[mixRevision]: ../cmux-assets/main/closure-atlas/ccc/actions/documents/mixRevision.tsv

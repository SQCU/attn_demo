# File observations on the M6 workers

21 December 2026 · `62da1b9250cf3308d042c514d5ef8842be6cb9f8` · [Algorithm and API](../docs/metadata-file-tokenizer.md)

These observations use independent system assets, newly generated mathematical
fields, the repository's OCaml note and sparse pairs. The Mac workstation was
used for authoring, version control and dispatch. The twelve M6 workers ran
the transforms, native traversal and inverses. No network parameters were
used or produced. The measurements below apply only to this tokenizer.

## Exact observations

The [file observer](../tools/enclosure_observe.py) read each description from
packed bytes and separately from uint16 IDs. All twelve rows recovered the
source bytes and the complete finite description, re-encoded to identical
IDs and produced the same facts when the recovered source was analyzed
again. The last column counts byte prefixes continued with token IDs at
publication cuts. All three additional byte fragments per input resumed
successfully. The [worker excerpts](2026-12-21-enclosure-worker-output.txt)
include the input digests and the numbers of partial digits encountered.

**Changed** counts emitted header fields over available fields. **Edits**
counts byte differences over the logical metadata octets, including
derived layouts. These octets can differ in number from physical file
headers. **Header B** counts actual packed bytes through the header cut.
**Sites** counts occupied coefficient lanes or literal text bytes.
**IDs** excludes the single input-only start. **Wire B** includes all
metadata, decisions, closures and alignment. Saving the IDs themselves
takes $2(\text{IDs}+1)$ bytes on these nodes.

| Node | Observation | Input B | Changed | Edits | Header B | Sites | IDs | Wire B | Cuts |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Stock JPEG | 279,531 | 6/11 | 598/4,672 | 1,015 | 400,611 | 499,268 | 450,739 | 5/5 |
| 2 | Q75 sequential | 33,547 | 1/14 | 4/595 | 9 | 46,772 | 71,028 | 60,673 | 5/5 |
| 3 | Q87 progressive | 51,102 | 24/47 | 519/640 | 836 | 78,812 | 109,977 | 97,939 | 5/5 |
| 4 | Glass raw 16-bit, stereo | 291,076 | 2/4 | 4/16 | 8 | 282,396 | 761,172 | 594,545 | 10/10 |
| 5 | Gray optimized | 26,067 | 5/11 | 76/194 | 130 | 40,010 | 57,998 | 50,502 | 5/5 |
| 6 | 4:4:4 restart every 7 blocks | 91,446 | 5/15 | 137/598 | 249 | 128,015 | 185,558 | 163,188 | 5/5 |
| 7 | Q75 and comment | 33,569 | 3/15 | 28/614 | 54 | 46,772 | 71,078 | 60,718 | 5/5 |
| 8 | Sosumi raw 24-bit, mono | 221,649 | 3/4 | 6/16 | 13 | 147,447 | 545,349 | 450,200 | 10/10 |
| 9 | Pop WAVE (PCM16) | 312,516 | 3/10 | 6/40 | 13 | 44,517 | 139,100 | 107,079 | 10/10 |
| 10 | 1,000,003 silent samples | 2,000,006 | 1/4 | 3/16 | 8 | 0 | 11 | 9 | 1/1 |
| 11 | OCaml note UTF-8 | 26,448 | 1/1 | 2/8 | 6 | 26,448 | 26,455 | 26,454 | 1/1 |
| 12 | Funk raw 32-bit, stereo | 830,768 | 4/4 | 7/16 | 15 | 415,375 | 1,942,683 | 1,669,639 | 10/10 |

The first row is the unmodified 800×551 JPEG. Rows 2, 3, 5, 6 and 7 are
separate JPEG exports from its pixels. Exactness compares each file with
its **own** input bytes. Rows 2 and 7 exhibit the same 46,772 occupied
DCT coefficients. Adding a comment changes the metadata cost. With the
public tables, only the dimension field changes. Progressive scans and
optimized tables show why counting omitted defaults gives no general
bound on header compression.

Raw sound rows use 44.1 kHz for Glass and 48 kHz for Sosumi and Funk.
A 32-bit integer observation of Funk has 415,375 occupied quadrature lanes
and costs more bytes than the samples. The million-sample silent observation
needs just one body digit sealing all bands. A sparse syntax does not imply
a sparse signal.

## Token meanings

These examples come from `inspect --events 1` after a fresh-process
decode. Offsets index the ID file, including its start. Each interval
is half open. The values are integers in the declared coefficient units.

| Observation | Span | Digits | Decoded meaning |
|---|---|---|---|
| Stock JPEG | [1034,1037) | 782 775 862 | Component 0, block (0,0), DC = −118 |
| Stock JPEG | [94481,94482) | 775 | Component 0, block (0,0), frequency (0,2) = −4 |
| Five-frame video | [30,35) | 782 788 781 907 769 | Image Haar (0,0), lane 0 = 552032 |
| Five-frame video | [45,49) | 782 777 871 769 | Motion at the same row, bin −2 real = 367 |
| Five-frame video | [146,149) | 782 776 862 | Audio block 0, channel 0, bin 0 real = −182 |
| Five-frame video | [2180559,2180560) | 775 | Motion Haar (0,192), lane 0, bin −2 real = −4 |

The [worked walks](../tools/enclosure_walk.py) reproduced `94 3d`,
`3d` under a shared route, `41 e0` with two pending bits after `41`
and `20 0a 00 04 20 00 d8 00 20` for the bounded arithmetic tree.
The actual IN01 and permuted EX01 files occupied 21 and 73 input bytes
and round-tripped through 16 and 21 wire bytes. The billion-site example
recovered all four pairs from 16 IDs or 14 packed bytes including the
header. No billion-element source buffer existed.

## Preserving a region

Each video consisted of raw 8-bit RGB Mandelbrot images at 50 Hz and
48 kHz stereo 16-bit PCM from Glass. Each unmodified interval round-tripped
byte for byte and resumed at all 30 cuts. For the projected descriptions
the decoder received only the new IDs. The protected scopes are half-open
`(y0,x0,y1,x1)` rectangles over **all** instants and stereo sample-frame
intervals. All rows kept the coarsest stage globally.

| Input | Rectangle | Sound | Outside detail | Full IDs | Projected IDs | Projected B | Changed protected RGB lanes | Changed protected PCM bytes |
|---|---|---|---|---:|---:|---:|---:|---:|
| 333×211 × 3 | (13,21,59,76) | [408,815) | Omit | 1,319,761 | 62,565 | 51,036 | 0 / 22,770 | 0 / 1,628 |
| 384×240 × 5 | (65,103,97,150) | [1100,2150) | Omit | 3,531,326 | 128,203 | 101,751 | 0 / 22,560 | 0 / 4,200 |
| 387×241 × 7 | (165,97,238,384) | [422,2068) | Clear 12 low bits | 5,412,827 | 1,598,220 | 1,270,228 | 0 / 439,971 | 0 / 6,584 |

For five frames the complete inverse carried 1,382,400 RGB bytes and
19,200 PCM bytes. Projection changed 1,213,173 image lanes and 11,312
sound bytes elsewhere. This makes the comparison nontrivial. On the Q75
JPEG the same rectangle retained 4,512 of 4,512 RGB lanes under Pillow's
inverse while 991,161 lanes changed elsewhere. This result concerns this
decoder and its chroma interpolation.

## When the next samples become available

[Release observation](../tools/enclosure_releases.py) used seed 42 to
partition each input into groups of 3–7 image instants. The other traversal
received all instants together. Each run had one start, one final horizon
seal and no total count offered to the stream grammar. Each receiver
started with a byte fragment, switched to IDs and re-encoded each recovered
release with its own independently reconstructed prior. The two schedules
had identical ordered RGB and PCM digests for each source.

| RGB with sound | Releases | Occupied values | IDs | Wire B |
|---|---:|---:|---:|---:|
| Color bars 385×243, 83 instants | 19 | 458,275 | 1,311,248 | 1,026,409 |
| Same source | 1 | 315,557 | 814,055 | 638,113 |
| Moving fractal 384×240, 67 instants | 16 | 27,354,729 | 62,388,018 | 48,558,184 |
| Same source | 1 | 35,383,504 | 104,038,343 | 80,005,669 |

An unchanged header took three digits in the stream. The repeated static
image has no motion residual. The moving source occupies many temporal
quadratures, and the conservative integer recovery scale can increase
with the available duration. This comparison changes the finite basis
and precision together. It establishes neither an optimal basis nor a
universal ordering of rates. Worker process peak RSS was 384,516,096 bytes
for the static comparison and 2,923,249,664 bytes for the moving comparison.
Those peaks cover analysis, inverse, token and wire buffers and canonical
replay. They exclude the separate source generators.

### Inverse memory

Revision `220b16ea` stopped retaining the two spellings during an ordinary
inverse, removed full-array slices on transfer and used one native pass for
byte histories. On the same workers, all twelve file observations and all
four beam observations reproduced their earlier printed measurements.
Fresh processes decoded each of twelve CLI inputs separately from the IDs
and from the wire. Both outputs matched the input in every case. The
additional unsigned 8-bit PCM observation recovered all 72,073 bytes.

| Same command on worker | Earlier peak RSS in bytes | Revised peak RSS in bytes |
|---|---:|---:|
| v4, 83 static instants with sound | 384,516,096 | 384,827,392 |
| v8, 67 moving instants with sound | 2,923,249,664 | 2,331,803,648 |

The moving comparison used about 20% less peak memory. The static case
was effectively unchanged. Both runs produced the same source digests,
occupancies, token counts and byte counts for both arrival schedules.
These are observations of whole processes. The writer still materializes
the requested spellings and the transform visits the entire released input.

## Loaded code and interpreter snapshots

At `b8022e00`, [the capture command](../tools/enclosure_history.py) on v11
encoded a five-instruction guest and fed the decoded program to each
[C interpreter](../src/data/live_guest/interpreter.c). Each tick computes
$(x+3+x)-(x+1)$, starting from $-7$. At the return boundary it copied
five 30-byte activation records and the 4-byte returned register. Each
record includes its path, PC, parent, input, both outlets, opcode and ready
bits. This is the guest's own stack representation. It excludes C tail
padding and host processor state.

| Dispatch | Program input B | Program wire B | History input B | Changed byte sites | One history wire B | 54 releases wire B |
|---|---:|---:|---:|---:|---:|---:|
| Implicit FIFO | 21 | 14 | 39,578 | 2,676 | 4,371 | 6,921 |
| Explicit LIFO | 73 | 19 | 39,578 | 2,664 | 4,359 | 6,273 |

Both programs and both histories round-tripped byte for byte. The
different PC representations produced distinct snapshot digests. All
257 returned registers agreed across dispatch orders, from $-5$ through
$507$. The last column counts the stack publications alone, excluding
the preceding program and final horizon seal. Each new group of 3–7 ticks
must supply its first snapshot again. Metadata inheritance can still save
the stride and repeated extents. See the
[worker excerpts](2026-12-21-enclosure-worker-output.txt) for both traces.

## Reproduce on a runtime node

Use a committed checkout with the Python environment containing CPU
PyTorch and Pillow. The native builder requires C++20, Python development
headers, Git and curl. It verifies pinned Brunsli and Brotli archives and
uses pybind11 headers from the package or PyTorch. The source commands
below use macOS assets. Point `PY` and `ff` at the worker's Python and
FFmpeg. Run from the repository root.

```sh
export PY="$HOME/.venv-mesh-uv/bin/python"
export JOB="$HOME/attn-m6-20261221"
export PYTHONPATH="$JOB/vendor:$PWD"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
ff="$JOB/vendor/ffmpeg"
sh tools/build_enclosure.sh "$JOB/vendor"
"$PY" -m tools.enclosure_walk
"$PY" -m tools.enclosure_history
jpg="/System/Library/CoreServices/StageManagerOnboarding.app/Contents/Resources/StageManager_LT.ca/assets/wallpaper.jpg"
"$PY" -m tools.enclosure_observe jpeg "$jpg"
"$PY" -m tools.enclosure_observe jpeg "$jpg" --jpeg progressive
"$PY" -m tools.enclosure_observe jpeg "$jpg" --jpeg default --rectangle 65 103 97 150
head -c 2000006 /dev/zero | "$PY" -m tools.enclosure_observe pcm -
"$PY" -m tools.enclosure_observe text docs/metadata-bidirectional-ocaml.md
```

For independent decoders, give the decode process only the ID or wire
path. `cmp` runs downstream of each inverse. Substitute `wav` and a PCM
WAVE input for the same procedure on a sound file.

```sh
d=$(mktemp -d "$JOB/observation.XXXXXX")
trap 'rm -r -- "$d"' EXIT
"$PY" -m tools.enclosure encode jpeg "$jpg" "$d/file.u16" --wire "$d/file.wire"
"$PY" -m tools.enclosure decode "$d/file.u16" - | cmp - "$jpg"
"$PY" -m tools.enclosure decode --wire "$d/file.wire" - | cmp - "$jpg"
"$PY" -m tools.enclosure inspect "$d/file.u16" --events 1
```

For the five-instant interval the source supplies every RGB byte, then
exactly 4,800 stereo sample frames. The release comparison uses the same
sources with a longer duration. Change `n` to 83 and the filter to
`smptehdbars=size=385x243:rate=50` for the other comparison. Supply
`--width 385 --height 243` to the reader.

```sh
{
  "$ff" -nostdin -loglevel error -f lavfi -i mandelbrot=s=384x240:r=50 \
    -frames:v 5 -pix_fmt rgb24 -f rawvideo -
  "$ff" -nostdin -loglevel error -i /System/Library/Sounds/Glass.aiff \
    -af aresample=48000,atrim=end_sample=4800 -ac 2 -c:a pcm_s16le -f s16le -
} | "$PY" -m tools.enclosure_observe video - --width 384 --height 240 \
    --frames 5 --channels 2 --rate 48000 --fps 50 \
    --rectangle 65 103 97 150 --sound 1100 2150

n=67
"$ff" -nostdin -loglevel error -f lavfi -i mandelbrot=size=384x240:rate=50 \
  -frames:v "$n" -pix_fmt rgb24 -f rawvideo "$d/rgb"
"$ff" -nostdin -loglevel error -stream_loop -1 -i /System/Library/Sounds/Glass.aiff \
  -af "aresample=48000,atrim=end_sample=$((n*960))" -ac 2 -c:a pcm_s16le -f s16le "$d/pcm"
"$PY" -m tools.enclosure_releases "$d/rgb" "$d/pcm" --frames "$n"
```

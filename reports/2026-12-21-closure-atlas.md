# Ten JPEGs and ten films through the sparse tokenizer

The [joint refinement viewer](../cmux-assets/main/closure-atlas/frontiers/index.html)
and [current measurements](2026-12-21-canonical-frontiers.md) reuse these
sources. This report describes the earlier untagged tapes, readable at `f5266903`.

[Open the viewer](../cmux-assets/main/closure-atlas/index.html) ·
[Play the 28.8 s comparison reel](../cmux-assets/main/closure-atlas/closures.mp4) ·
[See all ten JPEG comparisons](../cmux-assets/main/closure-atlas/contact.jpg)

The [ordering analysis](2026-12-21-token-order.md) separates the simulated
live schedule in these movies from the fully available case. The motion
levels here refine space. They expose the full temporal bin range at every
spatial level. The [interactive comparison](../cmux-assets/main/closure-atlas/order/index.html)
shows what that means for a coarse cut, KV reuse and Engram addresses.

In **Glasshouse**, watch the hummingbird's feathers and the dahlia's petals.
Select A and the bird keeps its detail. Select B and the flower keeps its
detail. The inverse receives just the selected token sequence. It never
receives a rectangle, the original media, or a call to the scene renderer.

![Full JPEG, hummingbird selected, dahlia selected](../cmux-assets/main/closure-atlas/06/triptych.png)

The corresponding MPEG-2 files are [full](../cmux-assets/main/closure-atlas/06/full.mpg),
[A](../cmux-assets/main/closure-atlas/06/a.mpg) and
[B](../cmux-assets/main/closure-atlas/06/b.mpg). The reel synchronizes all
three views and uses the full soundtrack. In the viewer each selection has
its own soundtrack. Press M for sound, 1/2/3 to switch views, and the arrow
keys to step through frames. The JPEG tab also has a union of A and B and
four global frequency cuts.

## Did it make a visible difference?

Hold one rectangle fixed. On exactly those pixels, compute the mean absolute
difference from the full render for the selection that keeps the rectangle
and for the selection that keeps the other subject. Each comparison uses a
full render decoded in the **same file format**. Every frame contributes.
The final column takes the minimum, over individual rectangles and frames,
of the error with the other subject selected minus the error with this
subject selected. Units are 8-bit RGB levels per channel.

| Playback | Closer with the requested detail | Mean error, kept | Mean error, other | Smallest improvement |
|---|---:|---:|---:|---:|
| JPEG | 20 / 20 | 0.00 | 18.62 | 10.10 |
| H.264 in MP4 | 2,880 / 2,880 | 1.29 | 23.76 | 12.80 |
| MPEG-2 in MPG | 2,880 / 2,880 | 0.30 | 23.81 | 13.78 |

Each of the 20 named regions has equal weight in the means. For example,
on the dahlia in [Glasshouse](../cmux-assets/main/closure-atlas/06/playback.tsv)
the MPEG-2 errors are 0.31 and 22.09. For the hummingbird they are 0.29
and 15.98. These numbers measure the visible effect of the selection after
transcoding. They do not rank encoders at equal bitrate.

Between different scenes, the [45 pairwise comparisons](../cmux-assets/main/closure-atlas/between.tsv)
of full renders span 47.67–116.07 for JPEG, 49.66–115.74 for MP4 and
49.71–115.68 for MPEG-2. For movies, this includes all 144 aligned instants
per pair. A pixel distance measures visible separation. It gives no estimate
of semantic quality or mutual information.

## Which bytes went through which inverse?

The [native program](../tools/closure_atlas/scene.cpp) drew ten scenes and
synthesized their stereo scores on the M6 workers. Each performance spans
144 RGB8 frames of 512 × 320 at 50 Hz and 138,240 signed 16-bit stereo
sample pairs at 48 kHz. A lossless RGB H.264 and ALAC movie carried those
fields to the tokenizer. The decoded inputs matched the renderer's output
byte for byte. A separate quality 92, 4:4:4 JPEG came from frame 28 of each
scene. The tokenizer received that JPEG file and the complete decoded
movie fields. No generator state, weights or model predictions entered
either token sequence.

1. The [publisher](../tools/closure_atlas/encode.py) calls the
   [public interface](../src/data/header.py) for analysis, projection and
   serialization. The JPEG path reads quantized DCT values, structure and
   reconstruction exceptions. The movie path transforms the original
   spatial samples into Haar coefficients, describes their time dependence
   with temporal chirplets on those same spatial supports, and analyzes
   integer PCM in chirplet blocks of up to 256 stereo frames.
2. The full sequence preserves all occupied coefficients. Two other
   sequences use the [declared selections](../tools/closure_atlas/subjects.py).
   For JPEG, keep DC globally and the complete frequency square on every
   intersecting block. For video, keep levels 0–5 everywhere and all
   higher levels on intersecting supports. A keeps full audio blocks
   intersecting the first 1.44 s, B the second 1.44 s. A spanning support
   can belong to both. These choices illustrate a visible contrast and
   carry no claim of optimal rate or quality.
3. A [separate receiver](../tools/closure_atlas/decode.py) reads just the
   unsigned 16-bit IDs. Gzip is storage around the movie IDs. The grammar
   itself determines release boundaries. The receiver emits JPEG files or
   raw RGB and PCM. It also independently reserializes the description.
   All 40 complete JPEG sequences and 30 movie sequences reproduced the
   same IDs, including the 10 JPEG unions.
4. [Playback encoding](../tools/closure_atlas/players.sh) uses the
   receiver's fields. MP4 uses H.264 and AAC. MPG uses MPEG-2 and MP2.
   WAV preserves the exact decoded PCM. The [field measurements](../tools/closure_atlas/measure.py)
   also take the full MPG files through a second round trip starting with
   the actual MPEG-2 decoder output. All 283 releases recovered those
   decoded RGB and PCM bytes exactly. The bitstream of the MPEG container
   itself is outside the inverse.

All **10 original JPEG files** were recovered byte for byte. Every full
movie recovered its input RGB and PCM exactly before playback encoding.
Across the A and B projections there were **zero changed pixels inside
the protected rectangle** on every frame. The other rectangle changed at
26,576 to 56,333 pixels per frame. The corresponding JPEG comparisons
changed at least 20,701 pixels in the other rectangle. Both rectangles
were exact in all ten JPEG unions. Of 1,382,400 protected stereo pairs,
zero changed. Outside the selected halves, 1,355,276 pairs changed.

## What was actually omitted?

In a section, an occupied site has an ordinal and a signed value. A gap
advances directly to the next occupied site. Inherited metadata works
the same way over changed fields and edits within a field. The next
release inherits its public header from the preceding release. In these
283 releases, 506 of 2,830 field occurrences changed, with 732 byte edits
over 11,320 possible positions. Fifty releases inherited all fields.
For example [Aphelion](../cmux-assets/main/closure-atlas/01/a.tsv) starts
with 6, 6, 7, 6 and 4 frames. Its first two releases cost 27 and 3 header
IDs respectively. A release boundary and the decision that nothing else
changed can still cost IDs.

The [support comparison](../tools/closure_atlas/relations.py) rereads each
sequence and merges the sorted occupied ordinals. Across 8,247 sections
it found zero missing sites relative to the requested projections, zero
invented sites and zero changed retained values. The headings partition
the occupied sites of the full descriptions. Neither counts actual
omissions, without allocating a full grid of empty positions.

| Family | Full | Both | Only A | Only B | Neither |
|---|---:|---:|---:|---:|---:|
| JPEG DCT | 858,580 | 76,561 | 255,116 | 229,597 | 297,306 |
| Spatial Haar | 90,516,397 | 909,736 | 25,346,780 | 23,223,936 | 41,035,945 |
| Motion chirplet | 398,610,489 | 7,354,005 | 123,149,287 | 147,577,566 | 120,529,631 |
| Sound chirplet | 5,526,415 | 711,529 | 2,408,625 | 2,406,261 | 0 |

The two audio halves cover the complete score between them. Their shared
sites include global coarse coefficients and supports crossing the split.
Keeping a coefficient can preserve some detail outside the rectangle too.

### Follow ID 787 into six frames

In Aphelion select A, click the first release bar, choose the last
level 9 motion coefficient and enable the support overlay. The
[receiver trace](../cmux-assets/main/closure-atlas/01/a.events.tsv) reports
section 28 and the interval `[2243550,2243551)`. Positions are zero-based
in the ID file including its input-only start. Read the two bytes from
the [standalone first release](../cmux-assets/main/closure-atlas/01/first/a.u16.gz)
on a little-endian worker.

```sh
gzip -dc a.u16.gz | od -An -j 4487100 -N 2 -tu2
```

The ID is 787. Its value digit is 787 − 768 = 19. At this cursor,
19 = 1 + 1 × 15 + 3. The first 1 allows an optional seal, the gap is
one site and signed alternative 3 is −2. This commits section-local
site 3,588,023. The public geometry resolves that site to channel 2,
the imaginary component of temporal bin +2, Haar row 269, column 391.
It contributes over x ∈ [270,272), y ∈ [218,220) across the six frames.
The cursor and inherited geometry make that interpretation possible.

In [this one section](../cmux-assets/main/closure-atlas/01/occupancy.tsv)
12,805 sites appear in both selections, 485,489 only in A, 290,584 only
in B, and 90,883 in neither. Coefficients are compared by their decoded
addresses. Once a site is removed, the next gap can change, so matching
token strings position by position would give the wrong comparison.

### Prefix cuts and spatial selections are different operations

The JPEG prefix buttons consume the original full IDs up to the indicated
[cut](../cmux-assets/main/closure-atlas/01/full.jpeg.tsv). DC, 2 × 2,
4 × 4 and 8 × 8 apply across all component blocks. In Aphelion these
cost 23,189, 43,884, 83,706 and 129,158 predicted IDs. A partial preview
uses inherited values for the unresolved suffix. A and B instead
re-encode different subsets of the occupied sites. Arbitrary byte cuts
need not finish a coefficient or publish a new view.

Movies use a sequence of ragged releases of 3–7 frames. Each release
refines the whole available interval. Cutting a movie at a release
boundary drops later time. It does not coarsen the entire movie.
The packaged first release preserves the original prefix exactly and
adds one explicit horizon seal so the receiver can finish.

| All ten sources combined | Predicted IDs | Header IDs | Packed wire bytes |
|---|---:|---:|---:|
| JPEG full | 1,402,367 | 2,510 | 1,153,173 |
| JPEG A | 630,042 | 2,510 | 504,170 |
| JPEG B | 591,448 | 2,510 | 471,704 |
| JPEG A ∪ B | 988,456 | 2,510 | 799,747 |
| Movie full | 1,335,864,905 | 2,692 | 1,030,496,172 |
| Movie A | 444,171,191 | 2,692 | 342,710,158 |
| Movie B | 512,088,073 | 2,692 | 394,361,170 |

These counts exclude the input-only start. Packed wire bytes measure
the grammar's alternative spelling, separate from uint16 storage and
gzip. Even the full packed movie descriptions exceed the combined
713,318,400 raw RGB and PCM bytes. This is evidence for selective
omission and exact inversion. It establishes neither a compression
advantage over production codecs nor language model performance.

## Reproduce from the published files

The ten scene workers each produced one film. Two more workers compared
the outputs and assembled the reel. The viewer uses local assets and
bounded receiver excerpts. All transforms and field measurements ran on
the M6 hosts. Run these commands at the committed repository root on a
media worker with the project environment, Pillow, Torch and FFmpeg 7.1.
The source renderer and plate typography use macOS frameworks and fonts.

```sh
export JOB="$HOME/attn-m6-20261221" PY="$HOME/.venv-mesh-uv/bin/python"
export FFMPEG="$JOB/vendor/ffmpeg" PYTHONPATH="$JOB/vendor:$PWD"
export OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
sh tools/build_enclosure.sh "$JOB/vendor"
scene="$PWD/cmux-assets/main/closure-atlas/01"
out="$JOB/aphelion-replay"

# Decode the published JPEG and the first release. No original media needed.
"$PY" -m tools.closure_atlas.decode "$scene/a.u16" "$out/photo"
"$PY" -m tools.closure_atlas.decode "$scene/first/a.u16.gz" "$out/start"

# Derive all complete tapes again from just input.jpg and input.mp4.
sh tools/closure_atlas/replay.sh 1 "$out" "$scene"
```

On a sparse worker checkout, copy the indicated scene files into a
worker directory and set `scene` to that directory. Omit the third
argument to run the source generator as well. The [replay script](../tools/closure_atlas/replay.sh)
writes IDs under `pub` and independent reconstructions and measurements
under `decoded`. The [gallery tool](../tools/closure_atlas/gallery.py)
takes the assembled 01–10 directories to measure playback and produce
the browser tables.

Git tracks the original inputs, all playable views, complete JPEG IDs,
all 30 independently decodable first releases, their
[prefix digests](../cmux-assets/main/closure-atlas/01/first/prefix.tsv)
and the receiver measurements. The 30 complete movie ID files occupy
about 1.7 GiB and live alongside the tracked files in this workspace.
Replaying from each pair of published inputs on the ten scene workers
reproduced all 70 complete token sequences, all 30 first releases and
all decoded JPEG, RGB and PCM outputs byte for byte. The field, frame,
occupancy, MPEG-2 and first-release ledgers matched the archived tables
in all ten directories. The [tokenizer note](../docs/metadata-file-tokenizer.md)
describes the rank rule, inherited fields and inverse in detail.

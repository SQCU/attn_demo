# One refinement order for fields and programs

> Earlier wire at `4d96daa1`. [CL2 measurements](2026-12-21-closure-bytes.md) supersede these byte costs, token counts and cache comparisons.

21 December 2026 · [Review checklist](../docs/metadata-canonicalization-checklist.md) · [Joint refinement viewer](../cmux-assets/main/closure-atlas/frontiers/index.html) · [File API and inverse bounds](../docs/metadata-file-tokenizer-history.md) · [Receiver logs from the 12 M6 workers](../cmux-assets/main/closure-atlas/frontiers/verification.txt)

**A coefficient at a very fine temporal coordinate cannot enter the coarse
pass by hiding in a channel of a coarse spatial coefficient.** In Aphelion,
the first 56 bytes now give a view of all 144 images and the entire
soundtrack. There are ten occupied scalars in that view. By byte 5,065,
the motion field has admitted three of nine time coordinates and seven
of sixteen signed bins across a spatial grid of three by four. These are
[literal prefixes](../cmux-assets/main/closure-atlas/frontiers/01/cut2.wire) of one release.

## What determines the sequence

The [September order](../docs/literal-metadata-coefficient-sequence-revision-plan.md#L320)
places stage before root within one availability class. The
[coefficient requirement](../docs/literal-metadata-coefficient-sequence-revision-plan.md#L988)
calls for actual values at the coarse stages. The
[bidirectional reader](../docs/metadata-bidirectional-ocaml.md#one-interpreter)
reconstructs absent fields and values from the public environment.
The [two kinds of neighborhood](../docs/metadata-engram-neighborhoods.md#three-ways-to-read-one-committed-event)
then refer to the same committed observation.

The implementation goes through [`src.data.header`](../src/data/header.py).
[`document_order`](../src/data/enclosure_files.py) obtains the operands,
[`order`](../src/data/enclosure_order.py) plans one release, and a
[counted cursor](../src/data/enclosure_order.h) executes the shared
[finite schedule](../src/data/finite_schedule.py). The
[reader and writer](../src/data/enclosure.py) use that plan in both
directions. The actual sorting key is

```text
release → joint stage → declared root ordinal → generalized Morton → component → channel
```

For each product take the maximum of the entry depths of its support
coordinates. Equivalently at depth $d$ take the current box minus the
previous one. A coordinate whose axis ends early remains available as
the others grow. The final two axes of a transfer are strictly component
and channel. The transfer checks the rank and the declared lane extents.
A source strip, a transport packet and an output poll have no effect on
the key. The old volume traversal and the second guest serializer were removed.

| Observation | Support or dependency supplied to the same walk | Meaning of an omitted value |
|---|---|---|
| Still or appearance | Folded y, x | No additional spatial contribution |
| Motion | Folded window coordinate, signed bin, folded y, x | No additional time contribution to that spatial row |
| PCM or WAVE | Folded window coordinate, signed bin | No additional contribution to the signal |
| Video with sound | All three declarations in one release | Inherit missing terms in each field |
| JPEG | Block y, x and nested vertical and horizontal DCT indices per component | Zero quantized amplitude |
| Fixed CHP1 chart | Precision, slot, parameter coordinate | Zero refinement in that interval |
| IN01 or EX01 | Ports opened by committed instructions | Unopened ports have no instruction. Open ports must be answered. |
| PC01 | Tick and linked operand | No command at that address |
| Debugger | Snapshot and byte | Keep the previous byte of that lane |

A clockless image is accepted directly. A motion-only projection uses
`doc.select(families=("M",))` on the original geometry, so it has a
meaningful time support and an inherited neutral appearance. A requested
interval of **visible** motion uses `Beam(motion=((53,91),))` and keeps
the appearance too. These operations answer different questions.
For audio and motion the same [local chirp transform and across-window
folds](../src/data/enclosure_temporal.py) supply the time coordinates.
The [layout note](../docs/metadata-file-tokenizer.md#integer-sound-and-full-image-motion)
gives the true tail lengths, pivot, scale and reconstruction error bound.

Opening a region incurs a choice only when the receiver needs one. A
gap and a nondefault value can settle together. The route skips empty
sections. The header follows the same rule over changed fields and
changed bytes. No map of selected leaves is sent. Every *joint* cut
follows all occupied sections of one stage. Empty stages can have the
same byte offset. A missing suffix on an open transport leaves the
continuation live. The receiver explicitly asks for inherited values
when rendering a preview.

## What the prefix actually does

[Aphelion, stage ledger](../cmux-assets/main/closure-atlas/frontiers/01/stages.tsv) · [All motion and audio cuts](../cmux-assets/main/closure-atlas/frontiers/index.html#shape) · [JPEG ledger](../cmux-assets/main/closure-atlas/frontiers/01/full.jpeg.tsv)

| Stage | Packed bytes | Predicted IDs | Motion time × bin | Spatial y × x | Occupied scalars across all fields | RGB pixels changed | Stereo instants changed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 56 | 76 | 1 × 1 | 1 × 1 | 10 | 23,592,960 | 138,240 |
| 2 | 5,065 | 6,347 | 3 × 7 | 3 × 4 | 1,596 | 23,592,642 | 138,240 |
| 4 | 392,902 | 500,105 | 9 × 16 | 10 × 16 | 136,412 | 22,147,735 | 138,240 |
| 5 | 1,418,974 | 1,816,683 | 9 × 16 | 20 × 32 | 517,398 | 21,403,618 | 138,240 |
| 9 | 115,031,691 | 148,917,604 | 9 × 16 | 320 × 512 | 42,155,669 | 0 | 138,240 |
| 10 | 116,080,736 | 150,154,568 | 9 × 16 | 320 × 512 | 42,432,146 | 0 | 0 |

A changed pixel or stereo instant has at least one differing byte.
The table counts the header and excludes the input-only start and the
one-byte horizon seal. Stage zero comprises three appearance, three
motion and four audio scalars. Here it produces one distinct frame
across the interval. The temporal axes reach their full extents at
stage four. Later stages can still refine motion at finer spatial
locations. The number of differing samples need not decrease at every
step. The order guarantees containment. It supplies no distortion or
mutual information optimum.

[Ten different recordings](../cmux-assets/main/closure-atlas/index.html)
each provide 512 × 320 RGB at 50 Hz for 144 instants, with 138,240 stereo
16-bit PCM instants at 48 kHz. The reader received just the serialized
description. All 30 [original byte comparisons](../cmux-assets/main/closure-atlas/frontiers/01/sources.tsv) across
ten JPEGs and the ten RGB and PCM pairs were exact. All 110 wire cuts
matched independently projecting the decoded description through the
same depth. The ten readers resumed through completion. All 980 sampled
[addresses](../cmux-assets/main/closure-atlas/frontiers/01/addresses.tsv) inverted to the same section and site.
At stage two the separate wire and ID readers produced the same
71,331,840 bytes for each film. Forty JPEG and forty movie tapes
reproduced their IDs, including the edited versions.

For JPEG the four passes visit 1 × 1, 2 × 2, 4 × 4 and 8 × 8 frequency
squares over **all** blocks. Exact file recovery includes the original
marker metadata. A display scan of edited DCT values can require fresh
Huffman tables. The [field observations](../cmux-assets/main/closure-atlas/frontiers/operands/field-inverses.txt)
include progressive, grayscale and restart-marker JPEGs, WAVE, and
8/16/24/32-bit PCM. The ten [MPEG-2 comparisons](../cmux-assets/main/closure-atlas/frontiers/01/mpeg.tsv) use
RGB and PCM decoded from the container as input. The viewer uses
H.264/AAC copies for playback. All byte counts and errors above precede
that conversion. The viewer shows tokenizer inverses and projections.
No GPT was trained or sampled.

## What survives an edit

The [subject requests](../tools/closure_atlas/subjects.py) keep two
different rectangles and corresponding halves of the sound in separate
projections. In [610 section comparisons](../cmux-assets/main/closure-atlas/frontiers/01/occupancy.tsv) the
projected support and values agree with the independently selected
source relations. The [inside errors](../cmux-assets/main/closure-atlas/frontiers/01/fields.tsv) are zero for
40 protected rectangles and 20 protected soundtrack halves.
A separate [time request](../cmux-assets/main/closure-atlas/frontiers/01/time.tsv) keeps frames $[53,91)$ and
all sound. Both endpoints fall inside transform windows. Across the ten
films all 62,259,200 protected pixels and every audio instant survived.
25,204,955 pixels changed outside. A basis function can span the cut,
so a request for exact samples may also preserve nearby samples.

For an edited stream with common prefix length $L$, a 16-ID prefix
cache can address $16\lfloor L/16\rfloor$ leading IDs with identical
prior context. The denominator here is the size of the requested tapes
including their start. Pooling counts across scenes gives

| Requested projection | Eligible IDs | Requested IDs | Fraction |
|---|---:|---:|---:|
| JPEG, A or B | 455,904 | 1,218,725 | 37.4083% |
| Video, A or B with sound | 38,054,528 | 1,628,130,524 | 2.3373% |
| Video, frames 53 through 90 protected | 803,200 | 1,955,201,551 | 0.0411% |

All 20 subject movie edits first differed in the appearance section at
stage six. [Changing only Aphelion motion](../cmux-assets/main/closure-atlas/frontiers/01/isolated.tsv) preserved
1,835,205 leading IDs. Restricting that edit to motion at stage nine
preserved 50,562,049. The two edits remove different sets of values.
A matching later region cannot repair an earlier prefix mismatch.

At a common committed address after that split, compare the actual
three-ID suffix $S$, the structural parent and local role plus last
digit $E$, and parent plus second lag plus last digit $M$. Replacing
the last digit in $E$ by the committed value gives $E_v$. These keys
are available for the **following** prediction. [Exact joins](../src/data/enclosure_neighborhoods.h)
use the same layout, section and site on both sides. Therefore parent
and role are already equal, and the remaining comparison for $E$ is
the last digit. Each column subtracts prefix commitments before pooling.

| A or B against full | Shared sites after split | S | E | M | Eᵥ |
|---|---:|---:|---:|---:|---:|
| JPEG DCT | 484,713 | 88.7705% | 95.3220% | 89.0746% | 100% |
| Appearance | 1,971,874 | 98.5976% | 99.6932% | 98.6094% | 100% |
| Motion | 426,159,774 | 99.7596% | 99.9806% | 99.7602% | 100% |
| Sound | 5,573,967 | 99.9987% | 100% | 99.9987% | 100% |

These are [pre-hash matches at retained sites](../cmux-assets/main/closure-atlas/frontiers/01/key-matches.tsv).
$E_v$ equality follows from preserving values at shared addresses.
Deleted sites are excluded. These numbers measure neither learned
utility nor cache speed. The [time edit](../cmux-assets/main/closure-atlas/frontiers/01/common.tsv) has
536,030,440 shared motion sites after divergence, with 99.9991% serial
trigram agreement.

There is a small [worked example](../cmux-assets/main/closure-atlas/frontiers/01/key-examples.tsv). The full
JPEG and its A selection both commit −1 at section 3, site 44. The full
stream uses `770`, the other uses `994 772 782` because its gap changed.
At site 45 both use `770` but their trigrams still differ. At site 47,
both commit −11 with `783 771 768`. Their trigrams have converged while
their offsets still differ by 50 IDs.

The [incremental observations](../cmux-assets/main/closure-atlas/frontiers/operands/observed.tsv) recovered
319 of 319 sampled keys across [15 operands and projections](../cmux-assets/main/closure-atlas/frontiers/operands/operands.tsv).
In [paired observations](../cmux-assets/main/closure-atlas/frontiers/operands/paired.tsv) all 56 sampled motion
events moved when the rest of the movie was removed. All 56 kept their
four keys. The same occurred for 20 audio events between PCM and movie
and 20 appearance events between a still and a held sequence. The
13-frame hold contained no motion occurrences.

### Byte-only arrival and different neighborhoods

The opposite direction also occurs. In the [still](../cmux-assets/main/closure-atlas/frontiers/operands/observed.tsv#L39)
and the [movie](../cmux-assets/main/closure-atlas/frontiers/operands/observed.tsv#L187),
`782 774 787` ends in the value +49. The first address refines appearance
at y=160, x=0. The second refines motion at time coordinate 1, bin 0,
y=5, x=0. A serial head sees the same trigram. An enclosure head sees a
different parent and role. The JPEG at site 45 above shows the converse.

The [byte-only reader](../docs/metadata-file-tokenizer.md#live-lookup-without-the-tape)
records the last three IDs at the instant of commitment and drains
observations as it consumes fragments. It has no saved tape. The
[observer](../tools/closure_atlas/operands.py) uses the recorded tape
separately to score each suffix. The receiver then repeats the read using
ID chunks. The digest covers the release ordinal, global end position
and full key record, including the address and the committed value.

| Input | Releases | Wire fragment | ID fragment | Wire observations with a partial digit | Commitments scored | Wrong trigrams | Matching digest pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whole journals | 12 | 1 B | 31 | 18,847 | 18,432 | 0 | 12/12 |
| 63–128 ticks per release | 181 | 1 B | 31 | 19,194 | 18,432 | 0 | 12/12 |
| 3–7 ticks per release | 3,485 | 1 B | 31 | 17,826 | 18,432 | 0 | 12/12 |
| [Mixed operands](../cmux-assets/main/closure-atlas/frontiers/operands/mixed.wire) | 15 | 65,521 B | 65,537 | 258 | 319 | 0 | 1/1 |

[Per-stream measurements](../cmux-assets/main/closure-atlas/frontiers/operands/live.tsv)
cover all non-forced instruction commitments. For the mixed data, the
observer samples each section's endpoints in the order of the
[operand ledger](../cmux-assets/main/closure-atlas/frontiers/operands/operands.tsv).
The mixed wire is 20,097,722 bytes. Its 25,919,420 stored uint16 IDs
remain local. Agreement is within each history. Changing the actual
release schedule changes the digest. Additional [file observations](../cmux-assets/main/closure-atlas/frontiers/operands/formats.txt)
include the same UTF-8 source under both the literal and zero-prior byte
profiles, the silent PCM case, sparse pairs, two loaded program tables,
the PC01 guest and its debugger state.

## One buffer and two kinds of deadline

The caller decides when information is available. With all frames
available, one release is the default. With the same [144 images and
sound](../cmux-assets/main/closure-atlas/frontiers/operands/11-availability.log), the three schedules produced

| Frames per release | Releases | Occupied scalars | Predicted IDs including stream close | Packed bytes |
|---|---:|---:|---:|---:|
| 144 | 1 | 42,432,146 | 150,154,569 | 116,080,737 |
| 66, 78 | 2 | 42,283,869 | 142,777,819 | 109,981,091 |
| 3–7 | 31 | 38,997,788 | 109,008,676 | 83,413,286 |

Every release was canonical after crossing from bytes to IDs mid-record.
The three reconstructed recordings had identical RGB and PCM hashes.
The [137-frame recording](../cmux-assets/main/closure-atlas/frontiers/operands/12-availability.log) also survived
one, two and 29 releases. In these examples longer availability **cost
more**. Releasing more samples together changes transform extents, the
number of appearance pivots, rounding scales, support and digit gaps.
The experiment varies all of them together. It does not identify any
one as the cause. A common ordering law does not imply commutativity
under refitting or a rate advantage.

[One synthetic motion coefficient](../cmux-assets/main/closure-atlas/frontiers/operands/atom.log) uses time root
zero, bin +2, spatial root (0,0), real component, channel zero. Its whole
record costs 22 predicted IDs. The same description produced 72 and
144 output queries with exact agreement at coincident instants. Analyzing
its rounded RGB samples again cost 467 IDs. All source instants agree
and [5,079,040 pixels differ between them](../cmux-assets/main/closure-atlas/frontiers/operands/one-atom.tsv).
Canonical replay of a coefficient description is a different property
from recovering the continuous trajectory from rounded integer samples.

## Program and parameter examples

The [port ledger](../cmux-assets/main/closure-atlas/frontiers/operands/ports.tsv) gives the same five reachable
instructions for implicit IN01 and shuffled EX01. Both have ports 4
and 5 pending at byte 12. Both have all instructions at byte 17. EX01
requires five further bytes for the physical table order. Until an open
port is answered no instruction can be inferred there. The live
[debugger recording](../cmux-assets/main/closure-atlas/frontiers/operands/history.log) agrees on the returned
register at all 257 ticks over 54 ragged releases per program.

For [12 PC01 programs](../cmux-assets/main/closure-atlas/frontiers/programs/replay.tsv) and three schedules, all
36 replays reproduced both spellings and the source register and
command histories. With seed 816, [LLVM 21.1.8](../cmux-assets/main/closure-atlas/frontiers/programs/llvm-score/aot/replay.log)
recovered the same guest from one, 15, or 294 releases. The
[module, program and trace digests](../cmux-assets/main/closure-atlas/frontiers/programs/llvm-score/hashes.txt)
agree across all three. The tokenized object is the guest journal.
The 35,360-byte LLVM module contains the detectable interpreter and the
9,421-byte guest. It was built from the reconstructed guest.

Standalone cuts of that same journal give executable projections.
All run for 1,440 ticks. Each tick has six 32-bit registers and sixteen
device bytes. Compare each projection to the complete execution.

| Standalone wire prefix | Commands | Changed register bytes / 34,560 | Changed device bytes / 23,040 | Complete bytes after sealing |
|---:|---:|---:|---:|---:|
| [968](../cmux-assets/main/closure-atlas/frontiers/programs/llvm-score/stage0/observations.log) | 735 | 0 | 831 | 969 |
| [1,709](../cmux-assets/main/closure-atlas/frontiers/programs/llvm-score/stage1/observations.log) | 1,339 | 0 | 227 | 1,710 |
| [1,947](../cmux-assets/main/closure-atlas/frontiers/programs/llvm-score/stage2/observations.log) | 1,566 | 0 | 0 | 1,947 |

The [fixed-slot case](../docs/metadata-live-demonstration.md#when-only-the-media-arrive)
uses [64 existing CHP1 charts](../cmux-assets/main/closure-atlas/frontiers/parameters/parameters.tsv) from the
September corpus, 16 still, 32 audio and 16 motion. The source owns
the slot order. High nibbles across all slots precede any low nibble.
All 73,728 parameters round-tripped. There were 72,867 high and 66,926
low nondefault values. In 836 cases only the low nibble was present.
Keeping low bits only at the two end slots preserved every high-pass
byte and ID in every file. The containment here is precision of a
parameter, with no claim that fitted atoms nest in physical space.

These dense tables give 149,796 stored IDs versus 83,136 historically.
The high cut alone takes 82,473 and the selective spelling takes
85,230. These counts include the stored start. The historical files
also store an end ID. The new full spelling includes the grammar's
own termination decisions. Rates are for standalone files. The
separate stream header column uses 12 strided readers. The September
inputs remain unchanged.

## Replay from a committed checkout on a media worker

Use a Python environment with the repository dependencies, a C++20
compiler and FFmpeg. Run at the repository root. The first commands
consume committed, small prefixes without reading any originals.

```sh
export PY=python3
export FFMPEG=$(command -v ffmpeg)
work=$(mktemp -d)
sh tools/build_enclosure.sh "$work/ext"
export PYTHONPATH="$work/ext:$PWD"
atlas=cmux-assets/main/closure-atlas
cuts=$atlas/frontiers

"$PY" -m tools.enclosure prefix "$cuts/01/cut2.wire" "$work/from-wire" --release --wire
"$PY" -m tools.enclosure prefix "$cuts/01/cut2.u16" "$work/from-ids" --release
cmp "$work/from-wire" "$work/from-ids"
"$PY" -m tools.enclosure decode "$cuts/01/full.u16" "$work/scene.jpg"
cmp "$atlas/01/input.jpg" "$work/scene.jpg"
"$PY" -m tools.enclosure inspect "$cuts/operands/shuffled.u16" --keys --events 3
"$PY" -m tools.enclosure decode "$cuts/parameters/0.u16" "$work/slots.chp" --slot 0 1 --slot 63 64
"$PY" -m tools.enclosure prefix "$cuts/programs/llvm-score/stage0/prefix.wire" "$work/short.pc01" --wire
"$PY" -m tools.enclosure decode "$cuts/programs/llvm-score/score.u16" "$work/projected.pc01" --through 0
cmp "$work/short.pc01" "$work/projected.pc01"
```

For the complete playback and key tables, the example below selects
scene 1. The run used one scene per M6 worker for 1–10 and the other
two workers for arrival and operand measurements. The input movie
uses lossless RGB and ALAC. The large gzip files are outer storage
for uint16 tapes. The 40 full and projected movie tapes are present
in the local atlas and ignored by Git. The prefixes, playback,
measurements, source recordings and smaller tapes are tracked.

```sh
run=$work/film
AVAILABILITY=aot sh tools/closure_atlas/replay.sh 1 "$run" "$atlas/01"
"$PY" -m tools.closure_atlas.frontiers 1 "$run"
mkdir "$run/keys"
ln -s "$run"/pub/*.u16 "$run"/pub/*.u16.gz "$run"/decoded/*.tsv "$run/keys/"
"$PY" -m tools.closure_atlas.neighborhoods 1 "$run/keys"
"$PY" -m tools.closure_atlas.branch 1 "$run/keys"
"$PY" -m tools.closure_atlas.gallery "$run" --frontiers 1
"$PY" -m tools.enclosure_releases "$run/recovered.rgb" "$run/recovered.s16" --width 512 --height 320 --frames 144
"$PY" -m tools.closure_atlas.time_support 1 "$work" --atom
mkdir "$work/operands"
ln -s "$run/recovered.rgb" "$work/operands/input.rgb"
ln -s "$run/recovered.s16" "$work/operands/input.s16"
ln -s "$run/pub/input.jpg" "$run/decoded/full.wav" "$work/operands/"
"$PY" -m tools.closure_atlas.operands "$work/operands" "$work/mix" --stream mixed
```

For timed programs use `LLVM_CONFIG` pointing at LLVM 21's `llvm-config`.
For the original parameter tables use an existing read-only mount of
`ghost_chirplet_gpt_20260930_v1` with its catalog and binary files.

```sh
make -C src/data/live_guest build/stage.so build/score.so
"$PY" -m tools.render_prism "$work/score" --seed 816 --score-only
"$PY" -m tools.closure_atlas.operands "$work/score" "$work/journals" --stream journals
"$PY" -m tools.perform_score_module "$work/score/aot.wire" "$work/module"
"$PY" -m tools.perform_score_module "$cuts/programs/llvm-score/stage0/canonical.wire" "$work/low" --standalone
"$PY" -m tools.closure_atlas.parameters "$HOME/datasets/ghost_chirplet_gpt_20260930_v1" "$work/parameters"
```

The archive records collection at `a0280f23`, key observations at
`c91fe291`, cuts at `cfad6109`, isolated edits at `2f7d791d`,
LLVM at `76b8f260`, parameter tables at `f08d1942`, full 80-tape
replays at `0edcf652` and `1a0c6e72` and live observation at
`b478cfc6`. The format tags separate current files
and releases from [earlier untagged tapes](2026-12-21-token-order.md).
Use `f5266903` for those. The [research index](../docs/metadata-access-AGENDA.md)
separates these representation results from the training questions.

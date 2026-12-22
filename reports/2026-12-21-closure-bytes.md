# Closure bytes in the order a receiver learns them

This is the CL2 archive. Use revision `e570d351` for its recorded
offsets and reproduction commands. The [CL3 report](2026-12-21-cl3.md)
and [viewer](../cmux-assets/main/closure-atlas/cl3/index.html) use the
current grammar.

21 December 2026 · [Interactive atlas](../cmux-assets/main/closure-atlas/bytes/index.html) · [Wire grammar](../docs/metadata-file-tokenizer.md) · [Review checklist](../docs/metadata-canonicalization-checklist.md) · [Assignment](../docs/metadata-access-SPEC.md#q23--the-byte-contract)

**At 101 bytes the receiver can name all four readings. It has received
none of their values.** Changing the first reading from 3 to 240,000
changes neither that prefix nor where it ends. That is the difference
between knowing the order of a set of coordinates and actually sending
the set before the values.

[![Byte viewer at the first body value](../cmux-assets/main/closure-atlas/bytes/views/support.png)](../cmux-assets/main/closure-atlas/bytes/index.html#wire)

## What counts as evidence of canonicity

The subsequent [algebraic validation](2026-12-21-closure-laws.md) checks
the two inverse directions and expands the single reversal below into
3,213 presentations under each of two priors. It also gives the exact
limits of omission, progress and byte-only truncation.

**Report the number of distinct byte strings per declared observation and
the number of distinct observations per byte string. Both must be one.**
Fix the grammar, shared prior, parser's closure declaration and ordered
release boundaries in time and resolution. Specify independently which
source differences the receiver must recover. Two presentations belong
to the same class when they promise the same observable facts at each cut
and the same future obligations. For example, reversing unordered pairs
preserves that class. Changing a required program counter mapping changes it.

For this fixed contract $A$, write $x\sim_A y$ for that equivalence.
The requirement on the encoder is

$$
E_A(x)=E_A(y)\quad\Longleftrightarrow\quad x\sim_A y.
$$

Count **splits** (one class, multiple spellings) and **merges** (one
spelling, multiple classes) per operand, history and transformation.
Give the number of classes with multiple presentations actually compared.
Check the inverse against the promised observation independently. Check
that decoding and writing each admitted stream again reproduces its bytes.
A writer that preserves every incidental input ordering can pass this last
check while splitting a single class. The [uniqueness argument](../docs/metadata-file-tokenizer.md#canonicality-and-continuation)
starts with a normalized declaration. Each parser must justify how its
source presentations produce that declaration.

| Question | Evidence in this collection | Scope of the result |
|---|---|---|
| Do equivalent presentations converge? | [Two physical inputs](#which-permutations-disappear) reverse metadata and body pairs together. One class, one spelling, zero splits. | One paired permutation case. Independent swaps and other operand classes need their own comparisons. |
| Do required distinctions survive? | [Absence and measured zero](#three-different-meanings-of-no-value) share 97 header bytes. Two distinct bodies decode to two distinct observations. | Zero merges for this pair. Pending input is a separate receiver state. |
| Does the wire replay? | [315 of 315 releases](#arrival-is-distinct-from-transport) recovered RGB and PCM and repeated the publication. All 30 histories closed. | Ten movies under three schedules. These are inverse and replay observations. They give no additional permutation cases. |
| What is known before a value? | [Both program traces](../cmux-assets/main/closure-atlas/bytes/operands/ports.tsv) have five paths known and five values pending at the support cut. The [meter](#before-the-next-byte) settles header edit support at byte count 34, its header at 95 and all four addresses at 101, before any readings. | Count values received before their address or prerequisites are known, separately for the header and body. |
| Do local omissions preserve the requested support and values? | [Section comparisons](../cmux-assets/main/closure-atlas/bytes/01/occupancy.tsv) across ten scenes found zero missing, invented or changed entries in 120 JPEG, 100 appearance, 280 motion and 110 audio section rows. | [Compare the decoded selections](../tools/closure_atlas/relations.py) with the requested projections and with one another on their intersection. This checks what survived. Forced fields require the separate audit below. |
| Does a cut recover the requested facts? | [110 of 110 film stages](../cmux-assets/main/closure-atlas/bytes/scenes.tsv) matched the expected rows. The two publication choices agreed on RGB and PCM at [40 of 40 paired cuts](#what-a-cut-discloses). | Report missing, invented and changed facts separately from early disclosure. Whole publication reveals fine occupancy before coarse values. |
| Does transport change replay? | [One-byte and 31-byte reads](../cmux-assets/main/closure-atlas/bytes/journals/live.tsv) yielded the same digest of the 1,465 event keys within each of three journal schedules. | A fragmentation comparison keeps the published bytes fixed. It cannot establish independence from a future release. |
| Do the two neighborhoods differ? | In [by-level film edits](#neighborhoods), 2,030,670 of 201,559,988 aligned retained sites kept the enclosure key while the three-byte suffix changed. | Compare the actual operands before hashing. Count agreement of both, either alone and neither. Record common prefix length separately. |

For a live source, also compare continuations with identical admitted
history through release $i$ and different futures. All bytes committed
through $i$ must agree. Varying transport fragments must preserve the
receiver state at the same byte offset. Changing the release schedule
defines another $A$. Compare the promised observations at shared cuts.
For every failure give the input pair, release, first differing byte or
first disputed address, and the question pending at the receiver.

### Can a canonical stream repeat an already known fact?

Yes. Audit metadata and values separately. For each emitted semantic
field, ask which two answers a receiver with the **preceding** bytes
could still legally need to distinguish. Count forced fields separately
from missing exceptions and from framing. A forced field has only one
legal answer. A zero octet alone tells us nothing about this.

The [implicit program](../cmux-assets/main/closure-atlas/bytes/operands/implicit.wire)
at offsets 74–79 and [shuffled program](../cmux-assets/main/closure-atlas/bytes/operands/shuffled.wire)
at 84–89 both contain `03 01 02 02 00 01`. Offsets start at zero.
The [declared tree](../src/data/enclosure_files.py) has three sections
of capacities 1, 2 and 4. The `03` declares all three occupied. The
[reader](../src/data/enclosure_fields.h) requires each occupied section
to be nonempty. The first section therefore has exactly one occupied
site before the receiver reads `01` at offset 75 or 85.

That is **one forced count in each of these two traces**. The
[CL2 support rule](../src/data/enclosure_changes.h) requires a count
for every positive extent. Deleting the byte from an existing stream
would break the reader. The evidence establishes a counterexample to
omission of every entailed decision even with unique, reversible bytes.
It gives no estimate of how often this occurs in other operands.

## What crosses the boundary

The source parser hands over a header, a declared closure and sparse
assignments. It owns the observation, basis, dependencies, stable tie
order, source layout and any meaningful permutation. The writer sees the
same data type for every source. It knows how to order the declared facts,
where they occur and how to spell the surviving choices. It never inspects
the kind label to infer a transform or a dependency.

The [source frame transport](../src/data/enclosure_frames.py) and
[CL2 reader and writer](../src/data/enclosure.py) provide a literal
bytes-to-bytes interface. An ordinary stream has a version, records
and a close byte. Each record gives the support of edits to the inherited
header, their XOR octets, the occupied sections and sites of this body,
then the values in that order. The record can use a different data type
from its predecessor. The declaration itself travels on the wire.
There is one token per octet. Diagnostic names, typed coordinates,
hash operands and the parser's internal objects contribute no extra tokens.

The [fifteen input frames](../cmux-assets/main/closure-atlas/bytes/records/mixed.frames) occupy 33,632,577 bytes,
including explicit 16-byte address/value pairs. The [wire](../cmux-assets/main/closure-atlas/bytes/records/mixed.cl)
occupies 3,358,689 bytes, including one stream close. Both [source and wire
hashes](../cmux-assets/main/closure-atlas/bytes/records/hashes.txt) repeat after inversion. The [per-record
ledger](../cmux-assets/main/closure-atlas/bytes/records/records.tsv) gives standalone and inherited costs.
For example the first meter takes 105 bytes alone. The repeated meter takes
13 more bytes in the stream, including three bytes of header.
Neither figure predicts compression relative to a source JPEG or MP4.

The [loaded modules](../cmux-assets/main/closure-atlas/bytes/records/loaded.txt) and [final pipe](../cmux-assets/main/closure-atlas/bytes/replay/receiver-12.txt)
show what an ordinary `python -S` receiver uses. The core needs the
native extension and standard library. Source reconstruction can have
additional dependencies. No learned component participates in these results.

### Which permutations disappear?

The [sorted frame](../cmux-assets/main/closure-atlas/bytes/publication/sorted.frames) and [reversed frame](../cmux-assets/main/closure-atlas/bytes/publication/reversed.frames)
are 203 bytes each. We reversed the two metadata pairs and the four body
pairs in the physical input. Their source hashes differ. Both produce the
same [106-byte stream](../cmux-assets/main/closure-atlas/bytes/publication/sorted.cl). Unpacking yields the
sorted input. The [paired hashes](../cmux-assets/main/closure-atlas/bytes/publication/replay.txt) show both
equivalences. Repeating an assignment to a single site is invalid.

Ordering can itself be information. EX01 preserves a shuffled program
counter table. A file partition into spans preserves the permutation back
to the actual file. Metadata must carry that distinction when the inverse
promises to reproduce it.

### Three different meanings of no value

* An unoccupied position in a settled support has no value event.
* A measured zero is an occupied position with a legitimate value. With
  the very same 97 header bytes, [absence](../cmux-assets/main/closure-atlas/bytes/publication/absent.cl) has
  body `00`. [A measured zero at site 5](../cmux-assets/main/closure-atlas/bytes/records/measured.cl) has body
  `01 01 05 00`. The first three octets put it at site 5.
* An unfinished support or integer leaves an obligation. Its eventual
  value is unknown. Only an explicit display projection can supply a
  temporary baseline.

A singleton value alphabet has a fourth useful case. Occupancy alone
settles the value. There is no fresh byte for it.

### Before the next byte

The [cursor](../src/data/enclosure_cursor.h) exposes its suspended instruction directly.
The [214 receiver states](../cmux-assets/main/closure-atlas/bytes/steps.tsv) include both empty prefixes and
both completed records. Each row was recorded after feeding exactly the
indicated number of bytes. Here is part of the [wider reading](../cmux-assets/main/closure-atlas/bytes/records/changed.cl).

| Bytes received | Last three in hex | Next operation | Known values |
|---:|---|---|---:|
| 94 | `01 56 2B` | XOR for metadata field 5 at 999,999,999 | 0 |
| 95 | `56 2B F9` | Count occupied sections | 0 |
| 97 | `F9 01 04` | Gap starting from site 0 | 0 |
| 100 | `00 01 02` | Length of the run starting at site 5 | 0 |
| 101 | `01 02 01` | First rank byte for section 0, site 0 | 0 |
| 103 | `01 FE A5` | Third rank byte for the same site | 0 |
| 104 | `FE A5 1D` | First rank byte for site 1 | 1 |
| 107 | `01 03 00` | End of record | 4 |

A gap is described by its lower bound until the gap arrives. A length is
described by the now known run start. A value gets its exact site from the
already settled support. These are distinct, causal contexts available
without a second parser or a side channel.

## What is the observation?

| Input | Result of the inverse | Evidence |
|---|---|---|
| Ten JPEGs | File bytes from marker information, scan reconstruction facts and quantized DCT coefficients | [Ten source receipts](../cmux-assets/main/closure-atlas/bytes/scenes.tsv) · [Aphelion JPEG](../cmux-assets/main/closure-atlas/bytes/01/photo/full.jpg) |
| PCM and integer WAVE | Samples, with ancillary file bytes for WAVE | [Stereo excerpt](../cmux-assets/main/closure-atlas/bytes/short/short.pcm) · [WAVE receipt](../cmux-assets/main/closure-atlas/bytes/01/stills.log) |
| RGB, motion and soundtrack | Full decoded picture and PCM bytes at source resolution and rate | [Five-picture source](../cmux-assets/main/closure-atlas/bytes/short/short.av) · [Field hashes](../cmux-assets/main/closure-atlas/bytes/short/field-hashes.txt) · [Real playback](../cmux-assets/main/closure-atlas/bytes/03/film/full.mp4) |
| Encoded tracks inside MP4 | Complete file including interleaving, sample bytes and bytes outside the samples | [All ten containers](../cmux-assets/main/closure-atlas/bytes/tracks.tsv) · [Sample ranges](../cmux-assets/main/closure-atlas/bytes/01/track/spans.tsv) |
| MPEG-2 program stream observed as sampled fields | Decoded RGB and PCM at the input to analysis | [Program-stream observation](../cmux-assets/main/closure-atlas/bytes/01/mpeg.tsv) |
| Fixed chirplet parameters | Sixty-four supported eight-bit CHP1 charts including high and low parts | [Precision ledger](../cmux-assets/main/closure-atlas/bytes/parameters/parameters.tsv) |
| Text and binary | Original octets, with extent and occupancy restoring NULs | [Source text](../cmux-assets/main/closure-atlas/bytes/short/source.txt) · [Encoded text](../cmux-assets/main/closure-atlas/bytes/short/text.cl) |
| Implicit and explicit machines | Guest bytes and live child paths, even with a shuffled physical layout | [Port cuts](../cmux-assets/main/closure-atlas/bytes/operands/ports.tsv) · [Guest reconstructions](../cmux-assets/main/closure-atlas/bytes/operands/guests.log) |
| Timed commands and snapshots | PC01 commands and stack/register bytes including sparse lane changes | [Journal replay](../cmux-assets/main/closure-atlas/bytes/journals/prism.log) · [Partial final snapshot](../cmux-assets/main/closure-atlas/bytes/operands/interrupted.wire) |
| LLVM assembly | The precise printed IR bytes, with source-supplied span prerequisites | [Dump](../cmux-assets/main/closure-atlas/bytes/llvm/score.ll) · [Spans](../cmux-assets/main/closure-atlas/bytes/llvm/spans.tsv) · [Hashes](../cmux-assets/main/closure-atlas/bytes/llvm/ir.log) |

**One movie gives two different partition problems.** The sampled field
has 144 instants of 512 × 320 RGB24 at 50 Hz plus 138,240 stereo sample
pairs at 48 kHz, signed 16-bit. Appearance, temporal motion of the same
spatial coefficients and sound share one joint stage. A [held 13-picture
observation](../cmux-assets/main/closure-atlas/bytes/operands/operands.tsv) needs zero motion values. The
moving example at that length needs 3,195,190. The polling rate cannot
tell us the count of occupied motion coefficients.

The separate [container adapter](../tools/closure_atlas/sample_spans.mm)
asks AVFoundation for contiguous ranges in each track's decode order.
Outside spans precede the first samples. Each track declares its own
predecessor chain. In [Aphelion](../cmux-assets/main/closure-atlas/bytes/01/track/spans.tsv) the first 2,536
bytes precede video sample 1, then the physical file interleaves sound.
The declaration lists all the video ranges together and all the audio
ranges together. The common writer interleaves their ready stages. The
inverse puts the bytes back in physical order. This worked on 144 video
and 34 audio ranges per file. 66,044,250 source bytes became 66,532,103
CL2 bytes across ten files. [One full wire](../cmux-assets/main/closure-atlas/bytes/01/track/input.cl) and
[its original](../cmux-assets/main/closure-atlas/01/input.mp4) are directly
comparable. This adapter requires nonoverlapping in-file ranges. Encoded
sample bytes play no role in the coefficient reconstructions.

**LLVM supplied the boundaries.** The [annotation writer](../tools/closure_atlas/llvm_spans.cc)
emitted 1,137 spans over 113,162 assembly bytes from a module with 1,116
instructions. There were 2,088 structural and non-PHI value prerequisites.
197 PHI operands referencing instructions remain explicit references in
the dump. Ready ties use source order. This graph describes disclosure
of a printed object. It makes no claim about safe execution reordering,
alias analysis or the executability of a truncated dump. The header cost
10,913 bytes and body support cost 1,257 more. All 113,162 octets happened
to be nonzero. Their positions were known before the first octet was
sent. The [125,332-byte record](../cmux-assets/main/closure-atlas/bytes/llvm/score.cl) restored the exact dump.
LLVM accepted it on reassembly. [The bitcode sizes](../cmux-assets/main/closure-atlas/bytes/replay/11.txt)
were 35,360 and 35,424 bytes. Bitcode identity was outside this observation.

## What a cut discloses

[![Tide pool at joint level 8](../cmux-assets/main/closure-atlas/bytes/views/film.png)](../cmux-assets/main/closure-atlas/bytes/index.html#cuts)

A single release discloses **all its support** before even the coarsest
values. Its first image can look coarse while already revealing detailed
occupancy. To withhold those decisions, publish the joint levels separately.
Each release gives support before values for precisely its interval. This
changes the availability history. Both presentations use the same reader.

| Aphelion cut | Occupied sites through cut | Value bytes | Whole release prefix | Level release prefix |
|---|---:|---:|---:|---:|
| JPEG DC | 7,667 | 12,093 | 62,885 | 12,864 |
| Complete JPEG | 80,685 | 85,784 | 136,576 | 136,611 |
| Film level 0 | 10 | 30 | 3,099,498 | 365 |
| Film level 5 | 517,398 | 999,260 | 4,098,728 | 1,012,390 |
| Film level 8 | 14,133,906 | 26,611,364 | 29,710,832 | 27,832,937 |
| Complete film | 42,432,146 | 79,675,537 | 82,775,005 | 82,775,110 |

The numbers exclude a final close byte. The [365-byte first release](../cmux-assets/main/closure-atlas/bytes/01/film/level-0.cl)
has 331 header bytes, four support bytes and 30 value bytes. It identifies
three appearance, three motion and four sound values. At that same byte count the [whole-release receiver](../cmux-assets/main/closure-atlas/bytes/replay/receiver-01.txt)
is still reading a run length in section 16. The complete set
of eleven releases costs 105 more bytes than the whole record for this
film. [All 150 cuts](../cmux-assets/main/closure-atlas/bytes/cuts.tsv) account for the value bytes exactly.
Across the ten films, first-level releases ranged from 365 to 368 bytes.
We compared the two RGB-plus-PCM reconstructions at levels 0, 5, 8 and 10
of each film. All forty [paired hashes](../cmux-assets/main/closure-atlas/bytes/01/film/prefixes.txt) agreed.
The [scene summary](../cmux-assets/main/closure-atlas/bytes/scenes.tsv) reports all 110 full-film level
comparisons to the corresponding row projections.

A separate [temporal selection](../cmux-assets/main/closure-atlas/bytes/01/film/time.tsv) protects the pictures
in $[53,91)$. All ten reconstructions had zero pixel differences inside
that interval and zero PCM differences. Picture changes occurred on both
sides. Compare the [full film](../cmux-assets/main/closure-atlas/bytes/01/film/full.mp4), [subject detail](../cmux-assets/main/closure-atlas/bytes/01/film/a.mp4)
and [time selection](../cmux-assets/main/closure-atlas/bytes/01/film/time.mp4). The MP4s are viewing copies.
The equality observations precede playback encoding.

## Arrival is distinct from transport

The same ten sampled movies were each supplied in three ways. The parser
analyzes only the material released on that call. All counts below include
stream close. The [arrival ledger](../cmux-assets/main/closure-atlas/bytes/histories.tsv) includes the actual
lengths' extrema, byte totals, inverse equality and close state.

| Availability per movie | Actual lengths in pictures | Exact inverse and replay | Header bytes | Stream bytes |
|---|---:|---:|---:|---:|
| Whole | 144 | 10 / 10 | 3,260 | 1,338,641,165 |
| Long intervals | 63–81 | 20 / 20 | 4,554 | 1,206,228,571 |
| Short intervals | 3–7 | 285 / 285 | 53,299 | 769,334,758 |

The long driver permits 63–128 and leaves at least 63 pictures for the
last call. With 144 pictures that constrains both pieces to at most 81.
For example [Aphelion](../cmux-assets/main/closure-atlas/bytes/01/releases.log) splits into 77 and 67, or 29
short groups. All thirty histories restored the original RGB and PCM.
Shorter observations cost fewer bytes here despite their larger cumulative
headers. Their transforms, scales, integer ranks and support sets can all
change. The data do not support a monotone rate law with buffer length.

This experiment changes time availability. The preceding experiment
held the fit fixed and changed disclosure by refinement. Arbitrary network
fragments change neither one. A physical read ending in the middle of a
rank is a suspended operation under the same prior.

Two named observations can also remain open together. The [interleaved
JPEG wire](../cmux-assets/main/closure-atlas/bytes/01/photo/interleaved.cl), [film receipt](../cmux-assets/main/closure-atlas/bytes/01/film/motion-passes.log),
[LLVM receipt](../cmux-assets/main/closure-atlas/bytes/llvm/staged.log) and [five-picture receipt](../cmux-assets/main/closure-atlas/bytes/short/staged.log)
cover this case. For each key the source supplies a consecutive extension
of the committed section prefix. General overlapping updates need a
declared version or ownership rule. A refit of an old window cannot
quietly replace a committed definition.

## Neighborhoods

A structural address can survive a changed byte history. Conversely, two
different addresses can yield the same byte history. Both are useful facts
about access. Neither requires a learned embedding to observe.

* At the [first JPEG site](../cmux-assets/main/closure-atlas/bytes/01/key-examples.tsv) both versions commit
  −238 with bytes `219 3` in decimal. Their three-byte windows are
  `7 219 3` and `1 219 3` because the preceding support has changed.
* Two [JPEG detail observations](../cmux-assets/main/closure-atlas/bytes/operands/observed.tsv) have suffix
  `0 0 0` at frequency coordinates $(3,2)$ and $(6,2)$ in the same block. Their parent or role
  separates them.
* The last byte of a completed value can inform the next prediction.
  For a prediction **of** this value use the earlier suffix and the
  suspended question. The [exact native join](../src/data/enclosure_neighborhoods.h)
  reports both windows.

For each subject edit, align common sites by the declared section and
site under identical headers. An enclosure match uses parent, role and
last byte. A serial match uses the last three bytes through the value.
The mixed match uses parent, the byte two places back and the last one.

| Ten full films against ten edited films | Whole | By level |
|---|---:|---:|
| Shared sites with identical value and exact spelling | 201,559,988 | 201,559,988 |
| Enclosure matches | 201,559,988 | 201,559,988 |
| Serial matches | 199,529,316 | 199,529,318 |
| Mixed matches | 199,533,694 | 199,533,696 |
| Identical three-byte suffixes immediately before the value | 197,527,128 | 197,527,140 |
| Values completed within the exact common prefix | 0 | 4,971,462 |
| Exact common prefix bytes, summed over pairs | 129,308 | 11,171,231 |
| Reusable bytes after rounding each pair down to 16 | 129,264 | 11,171,168 |

The [forty comparisons](../cmux-assets/main/closure-atlas/bytes/matches.tsv) include both JPEG and film pairs.
On [Aphelion](../cmux-assets/main/closure-atlas/bytes/01/film/records.tsv) the subject edit shares 13,075
bytes when sent whole and 1,012,400 when sent by level. The first six
levels account for 1,012,390 of the latter. The next ten bytes also match.
The exact common prefix ends at the first changed byte. A later identical
suffix can yield the same lookup operand without authorizing reuse of a
different attention history. A 16-byte block is an accounting choice here.
Actual reuse also depends on identical positions, masks and other visible
state. No serving cache was timed.

The [1,440-tick journal](../cmux-assets/main/closure-atlas/bytes/journals/prism.log) has zero command and
state discrepancies at one, fifteen and 294 releases. It has 1,465
byte-bearing command events per schedule. [Reading at 1 or 31 bytes](../cmux-assets/main/closure-atlas/bytes/journals/live.tsv)
gives identical key digests within each schedule and different digests
between schedules. A separate [mixed operand stream](../cmux-assets/main/closure-atlas/bytes/operands/live.tsv)
gave the same 160 sampled event keys at 65,521 and 65,537 bytes per read.
These are equality counts before hashing. They do not estimate conditional
mutual information, hash collisions, perplexity or a model advantage.

## Price of explicit placement

[Costs per observation](../cmux-assets/main/closure-atlas/bytes/costs.tsv) compare the same source hashes
and occupied counts at the final record boundary, before a stream close.
The archive is the [earlier wire](2026-12-21-canonical-frontiers.md) at
`4d96daa1`. Its joint placement and value spelling, packing and order all
differ. This comparison cannot attribute a rate difference to just one
of those decisions.

| Across ten records | JPEG | Film fields |
|---|---:|---:|
| Possible sites | 4,915,200 | 1,421,107,200 |
| Occupied sites | 858,580 | 681,181,508 |
| Occupied runs | 284,976 | 16,758,275 |
| Header support including framing, bytes | 800 | 650 |
| Header XOR bytes | 6,470 | 2,610 |
| Body support bytes | 575,276 | 35,923,518 |
| Body value bytes | 909,784 | 1,302,714,377 |
| CL2 total bytes | 1,492,330 | 1,338,641,155 |
| Archived bytes | 1,150,509 | 1,893,947,755 |

JPEG gained 341,821 bytes. Even free headers would leave a 334,551-byte
difference. The support has many short runs, averaging about three sites
each. Movie supports average about 41 sites per run. The film records
saved 555,306,600 bytes. These data establish neither universal compactness
nor universal speed.

For an explicit accounting reference, fix the section size $N$ and
occupancy $K$. There are $\binom NK$ supports. If the number of maximal
runs $R$ is also fixed and $K>0$, there are

$$
\binom{K-1}{R-1}\binom{N-K+1}{R}.
$$

The first factor composes the occupied sites into positive lengths.
Reserve one missing position between consecutive runs. Distributing the
remaining free sites before, between and after the runs gives the second
factor. For $K=0$ there is one empty support. The [accounting pass](../tools/closure_atlas/wire_cost.py)
sums base-two logs over the [declared sections](../cmux-assets/main/closure-atlas/bytes/01/populations.tsv).
Dividing by eight gives the following byte equivalents.

| Population assumed uniform within each section | JPEG | Film fields |
|---|---:|---:|
| Given $N,K$ | 316,477 | 152,865,652 |
| Given $N,K,R$ | 253,353 | 27,375,685 |

These references give the conditioning counts for free. They describe
uniform populations, with no claim about the probability of a particular
support. CL2 pays for counts and uses byte-aligned integers. It benefits
from long contiguous runs. Its commitment to separate, directly readable
occupancy has a measurable price on fragmented supports. A claim about
the shortest possible encoding would also have to specify the permitted
prior, cuts, addressability and population.

## How to reproduce the observations

The [recorded reproduction](../cmux-assets/main/closure-atlas/bytes/replay/reproduce.txt)
ran the following commands on M6v11 at `747ac256`, including fresh core
and JPEG builds. It regenerated both span tables, the Aphelion byte costs
and the first-level RGB and PCM digest. The receipt shortens the temporary
directory and home directory to `$work` and `$HOME`.

Start in `attn_demo`. The [build script](../tools/build_enclosure.sh)
uses a C++20 compiler, Python development headers and pybind11 headers.
The following pipe needs no source adapter.

```sh
export PY=python3
work=$(mktemp -d)
sh tools/build_enclosure.sh "$work/core" --core
export PYTHONPATH="$work/core:$PWD"
atlas=cmux-assets/main/closure-atlas
root="$atlas/bytes"
"$PY" -S -m tools.enclosure pack "$root/records/mixed.frames" "$work/mixed.cl"
"$PY" -S -m tools.enclosure unpack "$work/mixed.cl" "$work/mixed.frames"
cmp "$root/records/mixed.cl" "$work/mixed.cl"
cmp "$root/records/mixed.frames" "$work/mixed.frames"
"$PY" -S -m tools.enclosure pack "$root/publication/reversed.frames" - |
    "$PY" -S -m tools.enclosure unpack - "$work/sorted"
cmp "$work/sorted" "$root/publication/sorted.frames"
head -c 103 "$root/records/changed.cl" | "$PY" -S -m tools.enclosure prefix -
"$PY" -S -m tools.enclosure inspect "$root/records/meter.cl" --events 4 --keys
```

Any byte partition can supply its own stable ordinal, explicit ranges
and earlier prerequisites. The `--spans` TSV is headerless with columns
`role first stop [prerequisite ...]`, tab separated, zero based with
exclusive stop. Physical ranges must partition the input. The receiver
needs only the wire to reproduce the physical file.

```sh
"$PY" -S -m tools.enclosure encode llvm-ir "$root/llvm/score.ll" "$work/ir.cl" \
    --spans "$root/llvm/spans.tsv"
"$PY" -S -m tools.enclosure decode "$work/ir.cl" "$work/dump.ll" --spans
cmp "$root/llvm/score.ll" "$work/dump.ll"
"$PY" -S -m tools.enclosure encode samples "$atlas/01/input.mp4" "$work/track.cl" \
    --spans "$root/01/track/spans.tsv"
"$PY" -S -m tools.enclosure decode "$work/track.cl" "$work/movie.mp4" --spans
cmp "$atlas/01/input.mp4" "$work/movie.mp4"
```

To regenerate the input ranges on macOS, use AVFoundation for the
container. LLVM 21.1.8 supplied the assembly observation. The command
below assumes LLVM is installed under `$LLVM` and exports `libLLVM`.
Keep the input basename when comparing LLVM's printed module identifier.

```sh
clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -framework AVFoundation \
    tools/closure_atlas/sample_spans.mm -o "$work/sample-spans"
"$work/sample-spans" "$atlas/01/input.mp4" > "$work/track.tsv"
clang++ -O3 -std=c++20 -I"$LLVM/include" -L"$LLVM/lib" \
    tools/closure_atlas/llvm_spans.cc -lLLVM -o "$work/llvm-spans"
(cd "$root/llvm" && DYLD_LIBRARY_PATH="$LLVM/lib" "$work/llvm-spans" \
    score.bc "$work/score.ll" "$work/llvm.tsv")
```

The next commands include field analysis and synthesis. Use the media
runtime with its existing tensor and playback dependencies. If these
live in an additional site directory, append it to `PYTHONPATH` here.
The recorded run included the M6 vendor directory at this step. Building
without `--core` also builds the JPEG adapter. The level comparison
operates directly on the resulting CL2 bytes.

```sh
sh tools/build_enclosure.sh "$work/core"
export FFMPEG=$(command -v ffmpeg)
AVAILABILITY=aot sh tools/closure_atlas/replay.sh 1 "$work/film" "$atlas/01"
p="$work/film/pub"
"$PY" -S -m tools.closure_atlas.publications "$p/full.cl" "$p/a.cl" "$work/photo"
"$PY" -S -m tools.closure_atlas.publications "$p/full.cl.gz" "$p/a.cl.gz" "$work/levels"
"$PY" -S -m tools.closure_atlas.wire_cost "$work/photo/full-whole.cl" \
    "$work/levels/full-whole.cl" "$atlas/frontiers/01" "$work"
"$PY" -m tools.enclosure_releases "$work/film/recovered.rgb" "$work/film/recovered.s16" \
    --frames 144 --width 512 --height 320 --seed 103
"$PY" -m tools.enclosure prefix "$root/01/film/level-0.cl" "$work/coarse.av" --key x
```

The measurement used all twelve M6 workers. Workers 1–10 took one scene
each with seed $102+i$, worker 11 the LLVM dump and worker 12 the mixed
records. Each scene replayed all three availability schedules serially.
The [field replays](../cmux-assets/main/closure-atlas/bytes/replay/01.txt) took 8.86–28.79 seconds per worker,
with a maximum resident set of 2.60–6.27 GB across those processes.
These elapsed times include transform and inverse work. The [comparison
timings](../cmux-assets/main/closure-atlas/bytes/scenes.tsv) include both publications, both edits, interleaving,
recovery and the neighborhood join. Their largest resident set was
9.04 GB. These measurements do not imply a device roofline.

The final [receiver receipts](../cmux-assets/main/closure-atlas/bytes/replay/receiver-01.txt) at `26b527b6`
record the exact byte pipeline `unpack → pack → SHA-256` on ten by-level
movies, the [interleaved IR records](../cmux-assets/main/closure-atlas/bytes/replay/receiver-11.txt) and the
[mixed stream](../cmux-assets/main/closure-atlas/bytes/replay/receiver-12.txt). All twelve digests matched.
The final timing in each receipt wraps a shell pipeline. Its memory
counters describe the shell and cannot be used for decoder peak memory.

The [viewer reducer](../tools/closure_atlas/receipts.py) reads the saved
ledgers and runs only the two small records through the live cursor, one
byte at a time. The offline viewer displays those observations and the
already rendered inverse files. To refresh its local tables run
`"$PY" -S -m tools.closure_atlas.receipts "$root"` with the core present.

# CCC on real files, held-out windows and arbitrary ID prefixes

22 December 2026, Pacific time · [Question 38](../docs/metadata-access-SPEC.md#q38--reachability-historical-retrieval-and-two-way-rates) · [Build and run](../docs/ccc-tokenizer.md#native-reader-and-writer) · [Replay the video][play]

**One decoder recovered 14,368 presentations from 50,643,161,569 CCC–MinGram IDs.**
It took the same ordinary IDs for the declaration, the sparsity and the
values. The original sources occupied 48,264,247,502 bytes. The flat
MinGram comparison recovered the same bytes. Replacing the value
dictionary with the 256 byte atoms also recovered them. No GPT was
trained or sampled.

The [MPEG inputs](#which-mpegs) all came from ten generated performances.
The [historical films](#reusing-the-historical-data) entered this run as
stills, short observation windows and archived coefficient tables.

There are two different senses of “can generate”. Every legal finite
publication has an autoregressive path through this vocabulary, including
after any ID prefix of that publication. An arbitrary draw can still go
off that path. Predictive accuracy on unseen inputs remains unmeasured.

| Question | Result | Direct evidence |
|---|---|---|
| 1. Speed for architecture work | Yes for full-pass studies at the stated budgets. Paying for an entire fresh file per short window can exhaust one reader. | [Time per pass][rates] · [model curve][budget] |
| 2. Flat MinGram | A shortest covering for the fixed dictionary, with both tie decisions observable. | [Actual comparisons][decisions] |
| 3. Sparse canonical form | One declaration, one placement and value grammar. Joint depths for wavelets and chirplets. Explicit prerequisites and physical inverses for programs. | [Grammar counts][grammar] · [alternate charts][mapping] |
| 4. Training-scale round trips | Two independently materialized inverses and a third, one-ID reader. | [Byte comparisons][equal] · [literal control][atoms] |
| 5. Historical retrieval | Complete permutations plus independent draws with replacement over the recovered catalogues. | [New encodes][reorder] · [new decodes][redraw] |
| 6. Truncation | A numerical prefix at a completed joint layer, or a new publication with selected enclosures protected. | [Cuts][cuts] · [regions][beams] · [motion and sound][signals] |
| 7. Engram inputs | Both ends reconstruct serialization and enclosure addresses and can use the same two embedding tables. | [Schedules][streams] · [matched coordinates][contact] |
| 8. Autoregressive reachability | A conditional law on the IDs, a proof of resumption, and actual branching continuations. No external type or boundary token. | [Lean][proof] · [splits][resume] · [branches][conditional] |

## A concrete next-token decision

Open [the seven-poll replay][play]. Each view is the native inverse of
a saved sequence of IDs, including the sound. The page plays the saved
outputs locally. Download the [recording][recording], [region selection][selection]
and [dictionary][dict] to perform the inversion independently.

The release is 512 × 320 RGB24 at 50 Hz, then 6,720 pairs of signed PCM
samples at 48 kHz. Its length is 140 ms. The declaration consumes 333 IDs.
Depth 5 ends after 57,623 IDs, with 31,106 occupied sites so far. Both
publications now emit `7`. All seven sections at depth 6 are occupied.
The section positions follow for free. The reader next needs the count
in the first section, the spatial image frontier.

| After the same 57,624 IDs | Next two IDs | Count | Final IDs |
|---|---|---:|---:|
| Complete capture | `154 41` | $(154-128)+128\cdot 41=5,274$ | 3,892,592 |
| Center protected | `185 12` | $(185-128)+128\cdot 12=1,593$ | 1,371,738 |

These are two possible answers to **the same pending question**.
The [branch ledger][pair] shows scope 2, body placement, at that
prefix for both. Only later will the reader consume the values at the
selected sites. Either continuation ends in a valid publication. With
16-ID prefix-cache blocks the first 3,601 complete blocks are reusable,
plus eight IDs if the cache permits a partial block. Reuse assumes the
same preceding context and model state.

The center is $128\le x<384$, $80\le y<240$. Across all seven polls the
protected version changes **zero** channel values inside, 2,030,784
outside and zero PCM samples. The uniform depth-8 prefix costs 1,376,145
IDs, 4,407 more. It changes 198,879 channel values inside, 584,839
outside and zero PCM samples. Choosing where to spend the distinctions
has observable consequences even at very similar counts. The
[output identities][clip] include every depth. The C++ scene renderer
supplied the original capture.

## Which bytes and how many

Every row uses the same frozen [1,024-piece table][dict] on the two
MinGram paths. The flat path treats each physical document as a single
leaf. CCC uses literal controls and separately spells the outstanding
value strings. The literal column counts every CL3 octet once, with no
compound pieces. These are **ID counts**. The volume transport uses two
bytes per ID. No entropy coder is included.

| Presentation | Documents | Source bytes | Flat MinGram | CCC literals | CCC–MinGram |
|---|---:|---:|---:|---:|---:|
| UTF-8 module bundles | 1,024 | 1,381,832,842 | 788,742,275 | 1,381,901,447 | 788,810,880 |
| LLVM bitcode | 1,024 | 1,513,613,824 | 1,484,136,485 | 1,737,736,760 | 1,694,699,047 |
| Interpreter snapshots | 1,024 | 2,624,299,560 | 2,624,185,398 | 334,696,806 | 334,095,273 |
| RGB8 | 1,024 | 2,013,265,920 | 2,010,297,054 | 2,094,257,672 | 1,901,687,761 |
| JPEG | 1,024 | 2,715,613,859 | 2,702,735,678 | 4,994,888,806 | 4,853,102,059 |
| WAVE | 1,024 | 1,132,541,952 | 1,090,424,522 | 3,271,334,819 | 2,991,132,596 |
| RGB video with PCM | 1,024 | 2,525,840,640 | 2,520,610,472 | 2,815,998,016 | 2,539,278,920 |
| MPEG program streams | 1,024 | 2,922,739,712 | 2,870,106,223 | 7,013,325,242 | 6,968,007,289 |
| **Current packs** | **8,192** | **16,829,748,309** | **16,091,238,107** | **23,644,139,568** | **22,070,813,825** |
| **Historical presentations** | **6,176** | **31,434,499,193** | **31,182,121,854** | **30,360,257,451** | **28,572,347,744** |
| **Total** | **14,368** | **48,264,247,502** | **47,273,359,961** | **54,004,397,019** | **50,643,161,569** |

[Per-pack counts][volumes] keep alternate LLVM and stack declarations
separate. The total excludes these repeat analyses, the motion-only
projection, region edits, redraws and arrival comparisons. Some catalogue
images are represented as both a file and a numerical field. Some source
bytes recur across documents. The counts measure workload and coverage.
They cannot be used as counts of independent underlying works.

For the current packs, 13,610,961,994 of 98,759,260,813 declared sites
are occupied. Controls still account for 6,279,265,584 IDs. The stack
predictor omits extensive repeated state. Nearly all WAVE coefficients
have values, and exposing JPEG and MPEG coefficients plus the coding
syntax can cost more positions than spelling the compressed file as a
string. There is no uniform compression win.

### Which MPEGs

The [source manifest](../cmux-assets/main/closure-atlas/ccc/actions/documents/mpeg.tsv)
has 1,024 distinct hashes and 1,024 distinct ordered triples. All draw
on the same **30 segments from ten performances**, 28.8 seconds of
underlying animation. The [scene renderer](../tools/closure_atlas/scene.cpp)
performs each 144-poll loop at 50 Hz with stereo sound at 48 kHz.
The [publisher](../tools/closure_atlas/ccc_publish.cc) makes three
0.96-second segments per performance with MPEG-2 video and Layer II
audio. It remuxes each ordered triple into a program stream by packet
copy. “Original” here is that file, including systems bytes, immediately
before tokenization. The comparison says nothing about reversing the
initial conversion of the RGB and PCM into MPEG.

Five edits draw on one performance each, 215 on two and 804 on three.
Both halves of the manifest contain all 30 segments. A split at file 512
can hold out an edit while exposing every one of its segments. A study
of transfer to new footage must separate the underlying works before
any cutting or composition.

[00000.mpg](../cmux-assets/main/closure-atlas/ccc/reachability/mpeg-example/00000.mpg) plays the first
third of *Facet drive*, the last third of *Daybreak local*, then its
first third. The [7,350,507 IDs](../cmux-assets/main/closure-atlas/ccc/reachability/mpeg-example/00000.u16)
decode to [the recovered program stream](../cmux-assets/main/closure-atlas/ccc/reachability/mpeg-example/recovered.mpg).
The two bulk inverses and the one-ID reader all match the same
3,225,600 input bytes by direct comparison and [SHA-256](../cmux-assets/main/closure-atlas/ccc/reachability/mpeg-example/identity.tsv).
FFmpeg decoded [144 pictures and 138,240 stereo sample pairs](../cmux-assets/main/closure-atlas/ccc/reachability/mpeg-example/streams.framehash)
from the recovered file. The [browser preview](../cmux-assets/main/closure-atlas/ccc/reachability/mpeg-example/preview.mp4)
is a separate H.264/AAC transcode of this recovery.

```sh
M=cmux-assets/main/closure-atlas/ccc/reachability/mpeg-example
"$B/ccc_codec" --u16 live "$D" - "$B/recovered.mpg" < "$M/00000.u16"
cmp "$M/00000.mpg" "$B/recovered.mpg"
```

### What the comparison actually did

1. The native publisher read each pack in a seeded permutation. It
   persisted the IDs and an index containing an ordinal, a physical
   offset and a byte count. These offsets only serve random access.
2. Separate decoder invocations read the ID packs in fresh permutations.
   The flat inverse expanded and checked the shortest spelling. The CCC
   inverse recovered the declared object, re-encoded it, compared the
   original IDs and reconstructed the physical source. Both wrote actual
   output byte packs. [Direct range comparisons][equal] against the
   originals succeeded for every ordinal in both paths.
3. The incremental run asked the reader for its role before pushing each
   ID. The restored source and ID digests and the three address
   fingerprints agree with the publisher. A separate [literal pass][atoms]
   did this with the 256-atom table. Its number of IDs equals the expanded
   wire length in every case. The literal pass checked identities and
   discarded the recovered files after hashing.
4. The [per-document receipts][volume] retain SHA-256 identifiers of
   source bytes and of IDs normalized to little-endian u32 for comparisons
   across transports. The [individual CLI runs][cli] additionally start
   again from the restored physical bytes. The [final build reruns][verify]
   check all sixteen primary packs on the optimized inverse.

The [worked example][play] and the [MPEG edit](#which-mpegs) ship
actual ID files. The large temporary pack files stay outside the repository.
The retained catalogues, hashes, per-layer offsets and observations allow
the reductions to be repeated without moving the source media.

## The two algorithms

### MinGram selects a path in a string

The [same trie and suffix table](../src/data/piece_engine.h) run on
physical strings and on CCC value leaves. If piece $j$ with length $l_j$
matches at byte $i$, compare
$(1+N_{i+l_j}, s_j+S_{i+l_j}, l_j)$, starting from $(0,0)$ at the end.
Prefer fewer IDs, then greater summed score, then the longer first piece.
The remaining suffix has already been resolved by the same rule. Emit
the selected edge and advance by its length. The inverse concatenates
the nonempty expansions and canonical acceptance checks the original IDs.

The table contains each octet once as a singleton. At every nonempty
suffix at least that edge exists. The selected path covers the entire
string. Its length is bounded above by the cost of **each** first edge
and its best suffix, so induction also bounds it by the length of any
complete tiling. This is the scope of the optimum. The [table's fitting
history](2026-12-21-ccc.md#reproduce-on-workers) used two notes at
`895ee4d3` and the archived short sound. The seeding, two hard-EM
recounts and pruning with protected atoms are described in the
[algorithm note](../docs/ccc-tokenizer.md#three-string-algorithms-and-the-literal-reference).
These runs did no dictionary fitting, global vocabulary optimization or
text-specific preprocessing.

[The observer](../tools/closure_atlas/ccc_rules.cc) visits the actual
scored edges and checks their expansion against the source string.
Here are comparisons from [text document zero][trace]. The counts
include the remaining suffix. The listed candidate can be beaten later
in the same search.

| Byte offset | Current → candidate | Suffix ID count | Decision |
|---:|---|---|---|
| 1,315,760 | `i` → `in` | 5 → 4 | Take fewer pieces |
| 1,315,620 | `e` → `ec` | 105 → 106 | Keep the shorter path |
| 1,315,729 | `i` → `if` | 26 → 26 | Score rises from −168.2242 to −166.8436 |
| 1,315,735 | `a` → `am` | 22 → 22 | Score falls from −140.9176 to −141.4910 |
| 1,315,726 | `0a` → `0a0a` in hex | 28 → 28 | Equal score −179.19467517364112, take two leading bytes |

All five comparisons occur on the current packs. The final tie occurred
767,718 times on physical strings and 9,549,923 times on value strings.
A tie is equality in the stored binary64 scoring convention. Leaf
boundaries matter. A piece cannot borrow bytes from the next control,
section or release. A score change can alter a piece without changing
its expansion or shortest count.

### CCC first determines which questions are still open

The [parser](../src/data/ccc_catalog.h) supplies the physical contract,
fields, axes, prerequisite edges, address convention and sparse values.
One [declaration compiler](../src/data/enclosure_declaration.h) and
[bidirectional cursor](../src/data/enclosure_fields.h) handle those
products. A reader receives no parser arguments. The choice of what
is a meaningful distinction is explicit at acquisition.

1. **Header.** Carry forward the previous header where the release
   convention allows it. Encode the new field extent, which fields
   change, any needed lengths, and the changed byte positions. Only
   then write the corresponding XOR bytes. The new chart is available
   before its body. Within the composed stream, the second adjacent
   same-layout RGB document and the second JPEG each used three header
   IDs, including zero header value IDs. The preceding publication established
   the reusable fields.
2. **Joint refinement.** For root $r$, form the nested products
   $B_r(d)=\prod_a [l_a,e_a(d))$ clipped to the declared axis intervals.
   Emit $B_r(d)\setminus B_r(d-1)$, taking $B_r(-1)$ empty. Omit empty
   differences. The global depth is $d$ plus one more than the latest
   prerequisite's final depth, or $d$ for an independent root. Stable
   root order and the declared coordinate traversal resolve ties.
   Space, time and frequency all participate in the same operation.
   A finer point along any axis waits for that joint depth.
3. **Placement.** Identify the occupied sections in a stage, then the
   sites within each. A single publicly named section needs only its own
   count. An already occupied section has positive count. With $r$
   positions remaining and $k$ of them occupied, the first gap ranges
   from zero through $r-k$. A gap of $r-k$ forces the entire remaining
   occupied run. Otherwise encode length minus one if it is variable,
   then account for the required separator before the next run.
   [The run reader](../src/data/enclosure_changes.h) can work from
   sparse runs or compact pairs. It requires no array of absent sites.
4. **Choices and values.** A singleton domain consumes no digit. The
   [integer reader](../src/data/enclosure_cursor.h) ends a continuing
   base-128 answer as soon as its remaining quotient is determined.
   A literal byte uses its byte value. A scalar uses its rank in the
   declared alphabet. An observed zero may be a genuine choice. `00`
   can also be rank zero for `+1`. An absent site, a determined value,
   an unresolved future site and an explicit scalar zero are different.
5. **Spelling and reversal.** Transmit each outstanding control octet
   as its own ordinary byte ID. Spell each nonempty body value interval
   with the chosen leaf dictionary. The receiver can determine the
   question from the prefix, including the address of a value carried
   without an explicit address ID. At closure it verifies the exact
   original IDs. A physical inverse then applies the declared bindings,
   including any schedule permutation needed to reconstruct the file.

The [grammar ledger][grammar] identifies empty sections, changed fields,
exception sites and body control counts. Natural data here had no
occupied scalar whose entire alphabet was a singleton. To isolate that
rule, [`ccc_locality`](../tools/closure_atlas/ccc_locality.cc) projected
the same 25 actual declarations onto support alone. Every occupied site
then means `+1`. The result kept all 35,245,508 occupied sites, had
**zero value IDs**, and matched the original placement strings for
685 of 685 stages. It recovered those presence relations exactly.
The projection intentionally discards the original amplitudes.
[Original and projected counts][contact] are separate.

### What the parser promises

| Source | Declared distinctions and inverse |
|---|---|
| Text and arbitrary bytes | Literal sites, including NUL. The physical document is a single unstructured value string when fully occupied. |
| JPEG | [Quantized transform coefficients and original coding syntax](../src/data/jpeg_fields.cc). The inverse returns the compressed file itself. |
| MPEG | [MPEG-1/2 syntax](../src/data/mpeg_syntax.cc), including the supported picture, block, stream and sound layout. The cohort uses MPEG-2 video with MP2 audio. Native codec motion syntax and the numerical motion field below have different meanings. |
| Numerical fields | [Spatial wavelets and temporal chirplet analysis](../src/data/enclosure_spectral.cc). Raw RGB8 stills are 1,024 × 640. Video is 512 × 320 RGB24 at 50 Hz with stereo PCM at 48 kHz. WAVE supplies its header and integer samples. |
| LLVM | [The backend](../tools/closure_atlas/llvm_bitcode_spans.cc) supplies a partition of physical bitcode plus prerequisites. Every byte is recoverable. This declares bitstream dependencies, without claiming complete dynamic program dependence. |
| Interpreter | [PC01 captures](../tools/closure_atlas/ccc_programs.cc) expose bytes of completed dispatch snapshots, with XOR relative to the preceding snapshot. The alternate chart also supplies instance containment. |

Numerical analysis uses finite precision. The observed source matches
are exact at the declared integer resolution. The formal reversal law
concerns the emitted discrete representation. A new numerical adapter
must establish its own error and recovery contract. A source with
unknown structure is always expressible as bytes. That alone does not
establish a useful spectral or program order for it.

### Same bytes, different declared closures

[The chart builder](../tools/closure_atlas/ccc_charts.cc) made two
alternate presentations of existing inputs. Each one has another
1,024 complete observations in the tables.

* In LLVM, 114,908 of 120,564 spans changed ordinal, preserving 233,204
  declared prerequisite links. The inverse maps the traversal back to
  physical spans. The declaration costs 9,894 more IDs in aggregate,
  from 1,694,699,047 to 1,694,708,941 over ten depths.
* Each of 29,158,884 interpreter snapshots contains three 30-byte
  activation records. The capture supplies parent codes `0,1,1`.
  The outer activation now precedes its two children. The 111,509,904
  occupied byte differences stay fixed. ID count changes from 334,095,273
  to 334,571,024. In [the first publication][tree], the 113-ID header
  precedes 70,391 outer occupied sites through ID 209,316 and 55,126
  child sites through ID 374,448. This order describes containment of
  a recorded snapshot. It makes no claim about the order of returns.

A direct sparse byte walk exposed a cursor defect during this work.
In `246b826f` postfix advance left the previous run active on bulk
inversion of the reordered stack. All 1,024 stack outputs from that
intermediate path disagreed. `7f8e3f90` uses the same advance for
prefix and postfix. [Repeated comparisons][mapping] now match the
reference IDs, both returned byte digests, physical comparisons and
scope fingerprints on all 2,048 alternate declarations. The corrected
stack path took 0.308 s to encode and 0.451 s to bulk decode 2.624 GB on
one worker. The generic gather took 1.313 s and 3.172 s. The rates
table uses the corrected path.

## Reusing the historical data

The [archive publisher](../tools/closure_atlas/ccc_archive.mm) reads the
original catalogue and blob identities before publishing ranges. It
uses the supplied member boundaries, checks member digests and separates
the following presentations. Retrieval addresses an original ordinal,
including when two ordinals have identical bytes. The manifest and
physical file position need never agree with the order of draws.

| Recovered source | Presentations | What each one reconstructs |
|---|---:|---|
| [Animatrix v3][animatrix] | 1,152 × 2 | The PNG bytes and 1,918 × 798 RGB8. There are 1,148 distinct hashes in each view. |
| [Utena v3][utena] | 1,248 × 3 | The PNG bytes, native 1,440 × 1,080 RGB16 big endian, and the old high-byte RGB8 presentation. All 1,248 full fields are distinct. Only 1,246 high-byte fields are distinct. |
| [Ghost in the Shell stills][ghost] | 16 × 2 | The PNG bytes and 1,920 × 1,080 RGB8. |
| [Ghost acquisition catalogue][windows] | 96 | 64 CHP1 single-stage FSQ8 parameter tables, 16 eight-poll 96 × 54 RGB24 windows at 12 Hz, and 16 two-part float32 stereo byte windows. |

The PNG chart carries a signature, physical chunks and IDAT prerequisites.
It does not confer a spectral interpretation on compressed chunk bytes.
Field cuts belong to the separate numerical RGB presentations. RGB16
preserves 11,645,337,600 bytes. The high-byte view alone loses
distinctions. The [CHP1 chart](../src/data/enclosure_atoms.h) places the
high nibble before the low nibble with a declared link, and retains
calibration and header fields. The float32 windows use two explicitly
annotated physical spans. The WAVE and video soundtracks exercise the
audio chirplet transform.

The archive sweep used all recovered members, then 10,624 new raw
draws with replacement and 10,624 new ID-pack draws with replacement.
Each [raw draw][reorder] recovered the same published ID identity,
source identity and address fingerprints. Each [ID draw][redraw]
recovered the original source and keys. The [recorded validation
partition][splits] accounts for 12 parameter tables, three sound windows
and three video windows. All 18 replayed with the same fixed dictionary.
The sampling unit here is a stored presentation. Correlated windows,
duplicated bytes and multiple views of a still do not establish
statistical independence.

### What replaces the coefficient truncation experiment

Use the source declaration, occupied coefficient rows and exact
published order as the representation. Choose a completed depth or
a closed set of retained supports. Decode the retained relation and
compare with the full-resolution source. This exercises the earlier
encode → remove detail → synthesize function without a second learned
autoencoder. It does not reconstruct a particular earlier network's
latent vectors or reproduce its significance ranking.

* **Uniform prefix.** End on the exclusive `stop` ID of a complete
  staged layer. The next layer's occupancy is absent from this prefix.
  The live reader can resume. A numerical view temporarily supplies the
  declared baseline in the unresolved sections. In the middle of a
  digit, a run or a leaf, buffer the current state instead. There is
  no general promise of a playable partial MPEG or executable partial
  bitcode file.
* **Region selection.** Retain every site through a base depth, then
  retain the spatial supports intersecting the requested rectangle and
  the temporal refinements of those supports. The [selection
  operator](../src/data/enclosure_region.h) writes the changed relation
  through the ordinary writer. The affected gaps, leaf boundaries and
  later IDs can change. The base prefix survives exactly.

The [observed cuts][cuts] cover 2,190,471 complete frontiers in the 16
primary packs. The reader recorded each cut in order and checked it
against the canonical positions at strict close. Numerical errors come
from synthesis at the cuts. Syntax and span cuts report structure alone.

| Numerical observation | Cumulative ID count | Mean squared error |
|---|---:|---:|
| Animatrix RGB8, depth 0 | 138,285 | 3,111.354 |
| Animatrix RGB8, depth 8 | 225,840,040 | 122.673 |
| Animatrix RGB8, depth 10 | 2,267,828,711 | 8.302 |
| Animatrix RGB8, depth 11 | 3,858,257,422 | 0 |
| Utena RGB8, depth 10 | 1,623,127,512 | 14.712 |
| Utena RGB8, depth 11 | 5,495,044,344 | 0 |
| Video, depth 8 | 869,408,489 | RGB 192.473, change 51.466, PCM 0 |
| Video, depth 9 | 2,539,278,920 | RGB 0, change 0, PCM 0 |
| WAVE, depth 10 | 1,489,134,963 | 3,602,304.787 |
| WAVE, depth 11 | 2,991,132,596 | 0 |

Each row sums costs over its own pack. RGB errors use channel levels,
PCM errors use signed integer amplitudes, and change errors compare
successive-poll first differences of the reconstructed and original
channels. The [audio and motion ledger][signals] includes 566,231,040
WAVE samples and 2,002,944,000 successive channel pairs in the video
pack. Video audio is already exact at depth 7. Closure order alone
does not guarantee monotone distortion. Change MSE rises from 148.680
to 148.709 at the first step.

All [5,728 region selections][beams] retained the base prefix and
1,356,483,462 protected channel values exactly. Across these observations
17,130,538,780 exterior channel values changed. Four selections, three
Animatrix and one Utena RGB8, had no exterior difference. All video
soundtracks stayed exact.

### Acquisition time and serialization time

The [numerical adapter](../src/data/enclosure_spectral.cc) applies the
folded spatial transform, then operates along the temporal traces of
those same spatial coefficients. The chirp multiplies an input at
$x=(j+1/2)/n-1/2$ by $\exp(-2\pi i\alpha x^2)$ before the orthonormal
Fourier transform. Here $\alpha=1$ for motion and $1/2$ for audio.
The plan explicitly represents a short final window. The image root,
motion products and audio products enter the same joint depths. The
number of physical polls fixes the time base. Occupancy, ranks and
piece choices determine the ID count.

On [1,024 recordings][motion], acquiring the motion product alone gave
the same 2,015,001,203 IDs as retaining only the motion rows from the
full declaration and reserializing it. These represent 1,329,747,420
occupied motion sites. Restoring the original video requires its
appearance and soundtrack too.

The [paired experiment][arrivals] sampled ten scene lengths in the
inclusive range 63–128. It captured each performance **once** and
released the same channels in two ways. The short schedule chooses
lengths of 3–7 while reserving enough for a final legal release.
Every output was read as IDs, joined and compared separately to the
original RGB and sample streams.

| Availability | Polls | Releases | Occupied motion sites | Control IDs before final closes | IDs including closes | RGB and PCM matches |
|---|---:|---:|---:|---:|---:|---:|
| Whole capture, observed 64–127 | 908 | 10 | 411,155,914 | 24,280,567 | 707,838,749 | 10/10 |
| Ragged 3–7 | 908 | 184 | 215,034,927 | 49,873,220 | 421,104,030 | 10/10 |

The [physical input][channels] is 449,786,880 bytes in either case.
Whole-capture coding cost more IDs on all ten. It saved control IDs
while changing the analysis windows and the number of retained motion
sites. This is a counterexample to a universal savings claim for
longer releases. The same canonicalization depends on the declaration,
prior and release schedule. Equal reconstructed channels impose no
commutation law on changing that schedule.

## What a plain autoregressive decoder can do

Fix a dictionary, an initial environment, a productive byte grammar and
a deterministic parser plus release convention. Let $x$ include any
choices of initial state, physical order or timing the contract promises
to recover. Otherwise work on the declared equivalence classes. Write
$T(x)$ for one complete publication in that environment.

**The entire alphabet is shared.** Control byte $b$ is the ordinary
singleton ID for $b$. A value ID can be that exact same ID or a
nonempty expansion from the dictionary. A kind name, an interval key,
a header change, a run length, a scalar and a close all travel in-band.
A consumer needs the format and vocabulary. The decoder obtains the kind, shape, support and leaf boundaries
from the ID stream. It needs no external routing signal, per-example
dictionary selector or side tensor. A renderer naturally
needs to know how to interpret the recovered declaration. The general
reader can deliver the sparse object before any rendering.

### Proof and scope

Take successive public controls and value leaves $(c_j,v_j)$. Let $w$
expand one ID and let $w^*$ concatenate expansions. For each leaf use the
fixed canonical segmentation $\tau$.

$$
T(x)=\mathop{\Vert}_j \bigl(\mathrm{atoms}(c_j)\,\Vert\,\tau(v_j)\bigr),
\qquad w^*(T(x))=\mathop{\Vert}_j(c_j\,\Vert\,v_j).
$$

1. [`Bellman` and `book`][proof] derive coverage, shortest piece count
   and the singleton length bound from the local matching recurrence.
   [`literals` and `undo`][reach] construct the 256-ID case and lift a
   covering dictionary to the entire dialogue. The scoring convention
   picks one path even when several have minimum length.
2. [`lift_read` and `separate`][reach] use byte reversal and nonempty
   expansions. In a fixed environment no complete canonical publication
   is a proper ID prefix of another complete publication. The stream
   has its own in-band close. A flat unconstrained string alone still
   needs a transport boundary.
3. For every split $T(x)=u\,\Vert\,v$, [`resume`][reach] proves that a
   state machine folding $w$ one ID at a time over $v$ after prefill $u$
   reaches the same state as the complete byte walk. At a completed
   leaf the spelling is stable under further releases. An unfinished
   leaf can have a different minimum tiling if the *source bytes*
   themselves are extended.
4. [`reachable` and `witness`][reach] quantify over all legal finite
   publications and splits. Define $A(u)=\{i:\exists x,\ ui\preceq
   T(x)\}$. Every next ID of the original suffix is in $A(u)$, with
   $x$ itself a witness. Every member of $A(u)$ has a finite continuation.
   Any policy support containing these actions retains the path.

For the distribution question let $C(u)=\{x:u\preceq T(x)\}$ and
$m(u)=P(C(u))$, for **any** distribution on the declared observations.
At a nonterminal prefix the nonempty $C(ui)$ partition $C(u)$.
At a complete publication $C(T(x))=\{x\}$ when the facts determine $x$.
Therefore, for $m(u)>0$, the induced autoregressive law is

$$
q(i\mid u)=\frac{m(ui)}{m(u)},\qquad
\prod_{j=1}^{|v|} q(v_j\mid u v_{<j})
  =\frac{m(uv)}{m(u)}=\frac{P(X=x)}{m(u)}
  \quad (uv=T(x),\ P(X=x)>0).
$$

[`terminal`, `partition`, `positive` and `conditional`][proof] prove
the prefix event, unique child, positivity and telescoping steps. The
numeric Lean lemmas use exact rational masses. The same cancellation
works for positive real masses. For IID draws with a reset environment,
the pushforward of each draw under the fixed tokenizer is again IID.
With header inheritance use the conditional law at each realized prior.
The encoded records can then be dependent even when the sources are IID.
No part of the argument depends on observing a particular document
during vocabulary fitting or learning.

In exact arithmetic a conventional softmax over the shared alphabet
with finite logits gives positive probability to every finite path if
allowed enough steps. Under a uniform policy the probability of a
particular suffix of length $k$ is already $V^{-k}$. This illustrates
how little useful prediction follows from positive support. Top-k
filters, finite stopping rules and rounded zeros can remove that
support. A bounded-context model may also lack the information to
represent the true conditional law.

These [Lean 4.34 kernel results][kernel] establish algebraic statements
under the indicated hypotheses. They leave native implementation,
numerical transforms and new parser inverses to separate evidence.
[`Receiver::finish`](../src/data/ccc_codec.cc) demands exact agreement
with the chosen spelling. It never silently replaces the submitted IDs.
It can reject a noncanonical path at close. An efficient **online**
oracle for every feasible MinGram action under arbitrary open headers
is a stronger problem. The earlier
[enumerated action machine](2026-12-22-ccc-actions.md#evidence-for-the-dictionary)
covers a bounded PathPiece-L setting.

### Observed continuations

* A nonempty random prefill in each primary document consumed
  25,450,986,346 IDs. The receiver consumed 25,192,175,223 subsequent
  IDs individually. The first resumed action was a compound in 1,223
  cases and a control in 2,683. All [14,368 resumes][resume] recovered
  the source and exact IDs, including the suffix role sequence.
* [The empirical prefix trees][conditional] give each ordinal equal
  mass within its pack. They omit unary runs from the observation table.
  At every fork the source count after choosing an ID divided by the
  prior count is its empirical conditional probability. The reader
  observes its pending role independently of these counts. Across the
  primary packs there were 3,420 MinGram forks with 17,762 edges.
  Of these forks, 2,167 were controls and 1,253 values. There were 103
  outgoing compound edges. All 41,216 pre-action role observations
  agreed within their respective prefixes. The literal version had
  3,424 forks and 41,225 role observations with zero disagreement.
* The product of empirical probabilities reaches the final multiplicity
  divided by the pack size. The largest observed absolute log discrepancy
  was under $2\times10^{-15}$ bits. An equal-weight pack with 1,024
  different tapes therefore costs exactly ten bits of **document
  identity** under this finite lookup distribution. This statistic says
  nothing about the perplexity a GPT would achieve on new material.
* In the [mixed set][mixed] the first four IDs admit seven observed next
  IDs across 25 files. The two [video answers][pair] share 57,624 IDs.
  The [edge lists][forks] include prefix length, scope, witness ordinal,
  next ID, prior and remaining multiplicity. The observation table
  describes possibilities represented by those files. Other valid
  continuations may exist.

### The receiver without a file index

[`ccc_releases`](../tools/closure_atlas/ccc_releases.cc) wrote a single
stream of 25 heterogeneous publications with header inheritance. It
also took the next complete joint depth of each open document in turn.
The [receiver](../src/data/ccc_releases.h) only saw a dictionary and
a pipe of little-endian 16-bit IDs, including reads split inside IDs.
The key, section interval, declaration changes and stream close were
ordinary choices inside the vocabulary.

| Order | Releases | Header controls | Header value IDs | Total IDs | Physical recoveries |
|---|---:|---:|---:|---:|---:|
| Whole documents | 25 | 952 | 8,566 | 53,491,468 | 25/25 |
| Interleaved depths | 685 | 10,465 | 78,048 | 53,570,463 | 25/25 |

[Both input transports][streams] reproduced every release and all
physical sources by identity. A [separate stream][bridge] mixes the
explicit activation tree, bitcode, JPEG, audiovisual and text records.
The file index in the throughput measurement is dispensable for
semantic decoding.

## Engrams read two different neighborhoods

The [consumer](../src/data/ccc_neighborhood.h) forms keys for the
prediction **after** receiving ID $i$. The serial key contains up to
three actual IDs plus the available length. The coarse enclosure key
uses $i$ and the role available **before** $i$. For a value this role
summarizes the family, axes, laws, components, encoding and depth.
A mixed key uses the role and the last pair. Everything needed is
derivable from the ID prefix.

For the mixed streams both endpoints ran the same two 4,096-row,
width-four tables of fixed dyadic values, adding the serial and enclosure
rows. [The row digests and mixed fingerprints][streams] agree between
publisher and receiver in each schedule. These fixed numbers make an
arithmetic comparison reproducible. There were no learned weights.

[The finer address](../src/data/ccc_contact.h) uses the declared parent
and branch at the first unresolved site and scalar digit of a value ID.
For a compound, that is the first question it answers. The
[paired observations][contact] align by section, site and digit and then
compare **equal IDs**. This separates a different payload from a
different neighborhood.

| Intervention | Matched same-ID starts | Same serial | Same enclosure | Same mixed |
|---|---:|---:|---:|---:|
| All support first versus staged, 25 documents | 40,326,148 | 40,324,798 | 40,326,148 | 40,325,479 |
| Region selection, seven fields | 4,872,349 | 4,798,937 | 4,872,349 | 4,836,115 |

The second intervention changed the serial history at 73,412 retained
value starts. A later matching key cannot restore an invalidated prefix
KV state. Hash collisions are possible. Equal keys alone say nothing
about equality of operands, gradients or cross-modal transfer.

## Does it feed an architecture study?

The [native measurement](../tools/closure_atlas/ccc_volume.cc) uses
range reads on persistent Metal I/O lanes and CPU workers. The M6s
processed different source volumes concurrently. Each row reports one
worker. No Python interpreter, trainer, network collective or tensor
parallel speedup is included. An input pack can be warm. A lane is an
in-flight worker, and CPU equivalents are measured separately in the
[rates ledger][rates]. Only runs with at least 1,000 documents and
one MiB appear there.

| Source | Lanes | Flat encode / decode | CCC encode / decode | CCC one ID at a time | Useful targets/s with one fresh 1,024-target window |
|---|---:|---:|---:|---:|---:|
| Text | 12 | 644 / 596 | 582 / 593 | 186 | 773,714 |
| LLVM | 12 | 2,825 / 2,234 | 2,509 / 2,068 | 325 | 1,552,680 |
| Snapshots | 12 | 3,254 / 2,021 | 1,820 / 1,902 | 320 | 5,711,940 |
| RGB8 | 8 | 3,601 / 2,209 | 566 / 516 | 218 | 312,349 |
| JPEG | 12 | 3,306 / 1,643 | 875 / 755 | 274 | 189,078 |
| WAVE | 8 | 3,185 / 2,408 | 961 / 824 | 295 | 336,842 |
| Video with PCM | 8 | 3,517 / 1,658 | 516 / 462 | 217 | 213,141 |
| MPEG | 12 | 3,242 / 1,734 | 925 / 851 | 265 | 139,150 |
| Animatrix RGB8 | 8 | 2,360 / 1,681 | 396 / 377 | 150 | 120,960 |
| Utena RGB8 | 8 | 2,955 / 1,640 | 514 / 533 | 208 | 119,560 |
| Utena RGB16 | 6 | 2,529 / 1,631 | 678 / 596 | 214 | 81,956 |

The three ID-rate columns are **million IDs per second**. The final column
is in individual useful predictions per second and assumes CCC.
`write` includes reads, parsing, transforms, spelling and a CRC.
`read` includes reads, strict canonical verification, physical synthesis
and CRC. These do not persist the outputs. `live` includes per-ID reads,
fingerprints, hashes and reversal. All rates exclude one-time catalogue
and lane setup. They are aggregate service rates over many documents.
Per-token latency on a single interactive connection is a different
quantity.

[`pack` and `unpack`][rates] also pay for writing output packs, identity
digests and observation. On the eight current packs they achieved
448–1,176 and 447–1,636 million CCC IDs/s. The 11.65 GB Utena RGB16
case shows why the distinction matters. Encoding took 15.59 s with a
checksum and 75.52 s when persisting the output. The inverse took
17.75 s and 44.81 s respectively. These timed writes measure what the
OS accepted. They include no explicit durable flush.

### The inequality

Let $F$ be effective model FLOP/s and $P_a$ active parameters. For the
[existing approximation](../src/data/ccc_capacity.h), a dataset with
$N$ documents and $K$ emitted IDs in $s$ seconds keeps up on average if

$$
\frac{Y}{s} \ge \frac{F}{\kappa P_a},\qquad
Y=K-N\quad\text{or}\quad
Y=\sum_{i=1}^N\min(K_i-1,wL).
$$

The first choice drains all available targets. The second takes up to
$w$ windows of length $L$ per document. The fresh-file rows use $w=1$
and full-length windows. The [scenario table](../configs/ccc_capacity.tsv)
sets the normalized length, peak performance and assumed utilization.
The [complete curves][budget] give both spellings. The model batch is
a linear workload projection from 524,288 targets at 123,532,032 total
parameters, rounded to complete contexts. A critical batch measurement
would require gradient noise data.

For 1B active and total parameters and $F=600$ TFLOP/s, 4,244,480
predictions cost 14.15 s at $\kappa=2$ for forward and 42.44 s at
$\kappa=6$ for an update. Those are 300,000 and 100,000 targets/s.
Using every target clears this average demand on each timed input.
If the entire document must be opened each time, the minimum constant integer
reuse for forward is two windows for JPEG and video, three for MPEG,
Animatrix and Utena RGB8, and four for Utena RGB16. Even the update
case takes two on Utena RGB16. Multiple independent readers can also
supply those rates if their resource budgets permit.

These are average-rate conditions. [Replayable prefetch](2026-12-22-ccc-prefetch.md)
addresses variance and ordered deadlines. Its counter-based plan can
increase the lookahead without changing draws. A deeper queue cannot
sustain a long-run deficit. Credit the unused portion of a tape only
if the data policy actually consumes it. The [throughput analysis](2026-12-22-ccc-throughput.md)
gives the mixture and deadline formulas.

## Reproduce

The [native guide](../docs/ccc-tokenizer.md#native-reader-and-writer)
builds the tools on an Apple silicon worker and uses existing repository
assets for both file modes, the mixed stdin example, the video, an
individual still, a prefix and a selection. A fresh build with
`PY=does-not-exist` produced [these output hashes][example] and
[these native dependencies][libs].

With `B` the build directory and `D` the dictionary from that guide,
regenerate the report tables from the receipts, rerun the video example
and inspect the Lean dependencies. The [publication script](../tools/closure_atlas/ccc_exhibit.sh)
writes the actual ten cumulative cuts and the edited publication.
The Lean build uses the version pinned in `formal/closure/lean-toolchain`.

```sh
R=cmux-assets/main/closure-atlas/ccc/reachability
"$B/ccc_receipts" "$R" "$B/reduced" configs/ccc_capacity.tsv
sh tools/closure_atlas/ccc_exhibit.sh "$B" "$D" "$R/clip/recording.u16" "$B/replay"
sh formal/closure/build.sh
```

For fresh volumes follow the [pack publisher](2026-12-22-ccc-throughput.md#reproduce-or-change-the-curve).
`KIND`, `INDEX` and `BLOB` identify the source declaration, manifest
and source bytes. Set `J` to the row's lane count. Use fresh output
paths. The following commands materialize both directions, observe
actual choices, and resume from interior IDs.

```sh
O=$(mktemp -d)
V="$B/ccc_volume"
"$V" flat-pack "$KIND" "$D" "$INDEX" "$BLOB" "$O/flat-pack" "$J" 20261223000
"$V" flat-unpack - "$D" "$O/flat-pack/index.tsv" "$O/flat-pack/tapes.u16" "$O/flat-unpack" "$J" 20261223001
"$V" pack "$KIND" "$D" "$INDEX" "$BLOB" "$O/pack" "$J" 20261223002
P="$O/pack"
"$V" unpack - "$D" "$P/index.tsv" "$P/tapes.u16" "$O/unpack" "$J" 20261223003
"$V" live - "$D" "$P/index.tsv" "$P/tapes.u16" "$O/live" "$J" 20261223004
"$V" resume - "$D" "$P/index.tsv" "$P/tapes.u16" "$O/seam" "$J" 2519921823
"$B/ccc_views" compare "$INDEX" "$BLOB" "$O" "$J" > "$O/equality.tsv"
"$B/ccc_views" cuts "$D" "$O" "$J" 153681 > "$O/views.tsv"
"$B/ccc_views" forks "$D" "$O" "$J" > "$O/forks.tsv"
"$B/ccc_rules" "$D" "$KIND" "$INDEX" "$BLOB" "$J" > "$O/rules.tsv"
```

* For `pack` and `live` with only the atoms, put `-` in the dictionary
  position and use a separate directory. For checksum time use
  `flat-write`, `flat-read`, `write` and `read` with the same inputs
  as their respective pack and unpack commands. The primary seeds
  end in 005, 006, 007 and 008. Each receipt gives its actual seed.
* `ccc_volume audit KIND DICT INDEX BLOB OUT J 797594253 [DRAWS]`
  reacquires documents in a new order. For the historical redraws pass
  2,048 for each large catalogue view and 128 for each small one.
  The same optional draw count after `live` with seed 81298127 selects
  ID ranges with replacement.
* For numerical changes use `ccc_views fields DICT O J` on video or
  WAVE. Append the separate motion volume directory to `cuts` for
  the motion projection comparison. For the availability study,
  for scene $i=1,\ldots,10$ use `ccc_arrivals length` with seed
  $2399410+i$, render once at that length, and send the same buffers
  with `whole` and $499101+1024i$. [The arrival tool](../tools/closure_atlas/ccc_arrivals.cc)
  consumes the output directory of `ccc_releases read` in `compare` mode.
* Use `ccc_charts stack` or `ccc_charts llvm-bc` followed by
  `INDEX BLOB OUT J` to publish the alternate declarations over the same
  physical buffer. [The two ledgers][charts] retain the chart counts.
* For the original archives, provide libpng via `PNG_INCLUDE` and
  `PNG_LIBRARY` and run `sh tools/build_ccc_archive.sh "$B"`.
  `ccc_archive raster ROOT OUT J` takes an immutable v3 dataset root.
  Use `OUT/image.tsv` and `OUT/image.bin`, the analogous `full` pair
  for RGB16, or `OUT/png.tsv` with the original `raster_payload.bin`.
  `ccc_archive acquisitions ROOT OUT WINDOWS` produces the declared
  acquisition pack. Original media and their native catalogue roots
  are necessary for re-acquisition. The reduced [source manifests][sources]
  preserve identities, without redistributing the archive media.

[play]: ../cmux-assets/main/closure-atlas/ccc/reachability/index.html
[rates]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/rates.tsv
[budget]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/budget.tsv
[decisions]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/decisions.tsv
[grammar]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/grammar.tsv
[mapping]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/mapping.tsv
[equal]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/equality.tsv
[atoms]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/atoms.tsv
[reorder]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/reordered.tsv
[redraw]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/redraws.tsv
[cuts]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/cuts.tsv
[beams]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/beams.tsv
[signals]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/signals.tsv
[streams]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/streams.tsv
[contact]: ../cmux-assets/main/closure-atlas/ccc/reachability/commands/contact.tsv
[proof]: ../formal/closure/Continuations.lean
[resume]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/continuations.tsv
[conditional]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/conditional.tsv
[recording]: ../cmux-assets/main/closure-atlas/ccc/reachability/clip/recording.u16
[selection]: ../cmux-assets/main/closure-atlas/ccc/reachability/clip/selection.u16
[dict]: ../cmux-assets/main/closure-atlas/ccc/mingram.ccv
[pair]: ../cmux-assets/main/closure-atlas/ccc/reachability/forks/pair.tsv
[clip]: ../cmux-assets/main/closure-atlas/ccc/reachability/clip/clip.tsv
[volumes]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/volumes.tsv
[volume]: ../cmux-assets/main/closure-atlas/ccc/reachability/volume
[cli]: ../cmux-assets/main/closure-atlas/ccc/reachability/commands/command.tsv
[verify]: ../cmux-assets/main/closure-atlas/ccc/reachability/verify
[trace]: ../cmux-assets/main/closure-atlas/ccc/reachability/measure/text/rules.tsv.gz
[tree]: ../cmux-assets/main/closure-atlas/ccc/reachability/bridge/tree.tsv
[animatrix]: ../cmux-assets/main/closure-atlas/ccc/reachability/sources/animatrix/identity.tsv
[utena]: ../cmux-assets/main/closure-atlas/ccc/reachability/sources/utena/identity.tsv
[ghost]: ../cmux-assets/main/closure-atlas/ccc/reachability/sources/ghost/identity.tsv
[windows]: ../cmux-assets/main/closure-atlas/ccc/reachability/sources/windows/acquisitions.tsv
[splits]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/windows.tsv
[motion]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/motion.tsv
[arrivals]: ../cmux-assets/main/closure-atlas/ccc/reachability/summary/arrivals.tsv
[channels]: ../cmux-assets/main/closure-atlas/ccc/reachability/arrivals/channels.tsv
[reach]: ../formal/closure/Reachability.lean
[kernel]: ../cmux-assets/main/closure-atlas/ccc/reachability/proof.log
[mixed]: ../cmux-assets/main/closure-atlas/ccc/reachability/forks/mixed.tsv
[forks]: ../cmux-assets/main/closure-atlas/ccc/reachability/forks
[bridge]: ../cmux-assets/main/closure-atlas/ccc/reachability/bridge/read.tsv
[example]: ../cmux-assets/main/closure-atlas/ccc/reachability/examples/hashes.sha256
[libs]: ../cmux-assets/main/closure-atlas/ccc/reachability/examples/native-libs.txt
[charts]: ../cmux-assets/main/closure-atlas/ccc/reachability/measure
[sources]: ../cmux-assets/main/closure-atlas/ccc/reachability/sources

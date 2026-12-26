# CCC · Closure collapsing codec

**Current modules.** [ccctok and clodtok](ccctok-clodtok.md) implement CCA3 and the shared
dictionary. The [replay report](../reports/2026-12-26-ccctok-clodtok.md) includes all
five grammar roles. The CL3 examples below describe the earlier value-only design.

[Verbatim data flow and ML-like pseudocode](../CCC.md) · [What can be frozen?](ccc-freeze.md)

[Same words, live choices and both inverse laws](../reports/2026-12-22-ccc-retie.md) · [Native longest-last example](#inspect-the-live-value-choices)

[Byte recovery, literal omission and causal replay](../reports/2026-12-22-ccc-laws.md) · [How to reproduce the measurements](../reports/2026-12-22-ccc-laws.md#reproduction)

[Reference equations](metadata-correctness-coverage.md) · [Earlier finite languages and frozen adapters](../reports/2026-12-22-ccc-observations.md)

[Inspect two spellings side by side](../cmux-assets/main/closure-atlas/ccc/index.html) · [File and stream results](../reports/2026-12-21-ccc.md) · [CL3 byte grammar](metadata-file-tokenizer.md)

[Native build and examples](#native-reader-and-writer) · [Reachability and historical volumes](../reports/2026-12-22-ccc-reachability.md)

[Thousand-document queues and live actions](../reports/2026-12-22-ccc-actions.md) · [Compare schedules and inspect legal IDs](../cmux-assets/main/closure-atlas/ccc/actions/index.html)

The assignment of 21 December 2026, Pacific time, gave the construction
its name and the location of the interchangeable part.

> if there's three candidate 'inner tokenizers' or 'value tokenizers' suggested we can implement three stringtokenizers as a leaf tokenizer within the metatokenizer implied by the posthegelian tokenizer (we can call it a closure collapsing codec or ccc-tokenizer for an abbreviatable form less ambiguous than 'posthegelian')

**A leaf tokenizer receives the bytes still owed for one declared value
section.** By the time it runs the source parser has supplied the
enclosures, the CL3 writer has ordered them and the receiver can locate
the occupied sites from the preceding support. A leaf can span many
coefficients and holes. A hole takes no place in the string.

Two follow-ups have separate scopes. [Pervasive residual MinGram](metadata-pervasive-residual.md)
asks how to use inherited context to choose a spelling. [Inducing enclosures](metadata-induced-enclosures.md)
asks how a source adapter can learn a declaration from bytes. Both
preserve the [explicit parser boundary](metadata-access-SPEC.md#q23--the-byte-contract).

## The part that stays fixed

A parser gives `Description` a type, physical layout, metadata fields,
roots with axes and prerequisites, sparse payload, optional release
interval and disclosure schedule. Use the source's declaration of which
physical differences matter. For example, permuting input groups of
already addressed pairs preserves the relation. Reordering bytes in a
bitcode file changes the physical file. The latter needs its inverse
permutation if canonical traversal visits the spans in another order.

The [one order](metadata-file-tokenizer.md#one-declaration-and-one-order)
uses joint refinement depth and the declared prerequisite stages.
Within a stage the declared ordinals and coordinates break ties. A
decoder can rely on that order for addresses. It supplies no evidence
that two consecutive operations caused each other.

The [existing writer and reader](../src/data/enclosure.py) execute the
same traversal. [CCC](../src/data/ccc.py) observes the cuts it produces.

| Cursor role | What the receiver can settle | Spelling |
|---|---|---|
| `header_support` | Framing, disclosure, field changes, typed extents and locations of exceptions | Literal octets |
| `header_values` | XOR exceptions to the inherited header, hence the complete declaration | Literal octets |
| `support` | Occupied sections and sites for this stage | Literal octets |
| `value` | Outstanding choices at those sites in the declared order | One string per nonempty wire interval |
| `close` | End of a stream | Literal octets |

Role names and cut offsets appear in the observer. They occupy no extra
positions. The staged schedule repeats the last support/value step at
successive joint depths. Whole disclosure settles all body support
before the first body value. A forced choice can take zero bytes. An
empty body may still require the choice that it is empty.

In Bricken's terms the enclosing context pervades the interior. Here
the literal rule is that a fact entailed by the current environment adds
no decision. An unchanged field inherits its prior, and a changed
field pays for the locations of its exceptions before their XOR values.
Resetting an inherited nonzero byte to zero can require an exception.
A missing coefficient takes its declared baseline. An observed zero
and a yet-unread coefficient can each be distinguished from absence
when the declaration needs that distinction. See [the sparse example](../cmux-assets/main/closure-atlas/ccc/sparse.tsv).
The byte `00` there spells the rank of **+1**. Dropping the site removes
the entire value. Scanning for zero bytes would destroy information.

### Who consumes the metadata?

The format fixes the [questions and their continuations](metadata-bidirectional-ocaml.md#a-question-determines-its-answer-type).
A declaration specializes those questions to a particular chart. A
placement answer determines which value questions exist. Both are
ordinary evidence on the tape. The reader can use an inherited answer
even when that answer took no new ID.

| Consumer | What it uses |
|---|---|
| [CL3 reader and writer](../src/data/enclosure_fields.h#L570-L599) | The chart orders stages. Counts, gaps and lengths assign values to addresses and determine when to advance. |
| [MinGram within CCC](../src/data/piece_spelling.h) | CCC supplies each nonempty string of outstanding value bytes separately. MinGram sees bytes and the section boundary. Header and placement bytes stay literal. |
| [Serial Engram](../src/data/ccc_neighborhood.h) | The actual suffix of IDs, including any explicit metadata in that suffix. |
| [Enclosure and mixed Engrams](../src/data/ccc_contact.h) | A role, parent or branch recovered from the prefix, optionally combined with recent IDs. A key incorporating ID $t$ can serve the prediction after $t$. |
| [Views, beams and replay](metadata-query-evidence.md#writing-both-support-and-values-from-the-same-view) | Which facts are available, which prerequisites have to accompany them, and where a projection must rewrite support. |
| [Physical inverse](../src/data/enclosure_restore.h) | How to interpret a typed record as the requested bytes, including any inverse permutation. |
| [Plain GPT and policy replay](metadata-token-policy-replay.md#three-distinct-equalities) | The prompt and actual ID history. Predict metadata alongside payload. Replay any restrictions that affected the behavior probabilities. |

An [enclosure key](metadata-engram-neighborhoods.md) derived from the
prefix adds no information conditional on that full prefix. It can
recover a binding that has fallen outside the short serial suffix.

Literal prefixes form a chain. In the [JPEG chart](../src/data/enclosure_declaration.h#L457-L459),
the four cumulative DCT regions are $1\times1$, $2\times2$, $4\times4$ and
$8\times8$ in each block. Under staged disclosure each completed stage
exposes that view. A beam toward a specific function may need to select
prerequisites and serialize them again.
The [LLVM adapter](../tools/closure_atlas/llvm_bitcode_spans.cc)
supplies lexical bitstream prerequisites. A call path requires a source
that declares those edges. A partial view can be useful before a valid
external file exists.

### A wrong answer or a broken continuation?

In the [five-site octet example](metadata-file-tokenizer.md#a-five-byte-llvm-span),
after `03 00 01` the occupied sites so far are 0 and 1. Site 2 separates
runs. Exactly one further site is owed. The next byte is a gap.

| Next byte in hex | Effect with suffix `35 14 05` |
|---|---|
| `00` | Legal, reconstructs `35 14 00 05 00` |
| `01` | Legal, reconstructs `35 14 00 00 05` |
| `02` | Impossible, would address site 5 in a five-site span |

All three are ordinary byte IDs. A pause before the gap leaves the
question open. The validity of an external LLVM module is a separate
question again.

Let $p$ be the full-vocabulary next-ID distribution at that gap and
$Z=p(0)+p(1)$. For a legal target $i$ with positive probability,

$$
-\log_2 p(i) = -\log_2 Z - \log_2\big(p(i)/Z\big).
$$

The first term prices how much probability the model put on legal
placements. The second prices its choice between them. Full-vocabulary
training includes both automatically. Renormalizing over the two legal
IDs leaves only the second term. See [the earlier loss
analysis](metadata-streaming-tokenization.md#training-and-decoding).

A plain GPT can score the next ID after a malformed sequence inside its
context window. A model that consults a live structural address needs a
defined response when that address no longer exists, or its domain ends
there. The strict CCC reader can reject a path independently of the GPT.
The [total byte reader](metadata-total-decoding.md) preserves the literal
pair and resumes at the next independent question when the gap is `02`.

### Exactly what is equal

Fix the version, prior, type, chart, header, release schedule and occupied
sites. Then every control string is fixed. For each nonempty body
string $b_j$, let $\tau_{d,j}$ be the deterministic leaf map for
dictionary $d$ and the declared role. Write $c_j$ for the literal
controls between consecutive strings, allowing empty strings. The tape is

$$
T_d(X) = c_0\,\tau_{d,1}(b_1)\,c_1\cdots\tau_{d,m}(b_m)\,c_m.
$$

1. Replacing values at fixed support leaves the controls unchanged.
   The *offsets* of later controls can move. Compare them by role and
   section. Changing only a dictionary has the same control invariant.
2. If a support changes, its location choices can change too. Independent
   equal leaves retain their spellings under the same dictionary. A
   restriction can require a freshly written support, including new gaps.
3. Two types with the same section domains, stage grouping and occupancy
   use identical **body placement** instructions. Header names, physical
   bindings, scalar alphabets and values can differ. Graph shape alone
   determines neither the occupied set nor all the metadata bytes.
4. A serial Engram can observe a changed suffix of prior IDs. A key made
   from stable enclosing addresses can survive a different traversal.
   Including value bytes in either key adds a separate equality condition.
   The two cases need no assumption about shared targets, gradients or
   cross-modal transfer. [The credit calculation](metadata-engram-credit.md)
   explains why repeated addresses alone give no such implication.

The decoder expands the IDs with the agreed dictionary. The ordinary
cursor identifies support and value positions. For a marked text leaf
it knows the required number of unmarked octets from the support.
It consumes the reversible markers up to that boundary and resumes the
same cursor. No side list of leaf lengths, original files, private
headers or range tables is supplied. The dictionary is shared input to
both endpoints. A plain CL3 publication needs no dictionary at all.

Each literal maps to itself. Each accepted leaf has an exact expansion.
Induction over the cuts therefore gives the same cursor state after
each segment, and finally the same typed record. The receiver checks
the ID spelling against the deterministic encoder section by section.
A compound piece posing as control bytes, an alternative tiling and a
piece straddling two sections cannot pass this comparison just by
expanding to the same wire. For an accepted complete tape, retokenizing
the decoded record reproduces the IDs. Recovering an external file also
requires its declared source inverse.

## Three string algorithms and the literal reference

All use the same 256 literal octets. Control positions use those same
symbols. The cursor determines the role. The [native trie and path
recurrences](../src/data/reference_pieces.cc) operate on a single string.
[Dictionary construction](../src/data/reference_tokenizers.py) replays
separate leaves. BPE seeding maps each byte bijectively to one Latin-1
alphabet symbol in the Rust trainer, with no textual normalization.
The examples use a minimum pair frequency of two. An exhausted seed
may contain fewer entries than the requested budget.

* **Literal.** `CCC()` is CL3 itself. `pack` returns the physical bytes.
* **Land.** [Sander Land's analysis](https://tokencontributions.substack.com/p/on-the-biology-of-claudes-tokenizer)
  and [ctok](https://github.com/sanderland/ctok) describe a reconstruction
  from observed counts. `land` and `land47` import its two measured
  vocabularies. The [reversible text path](../src/data/land_markers.h)
  encodes word boundaries, inferrable spaces, contractions, invertible
  case shifts and right-grouped digit ties. The earlier family also
  marks all-caps runs of at least four. Internal octets `f5`–`f8` carry
  markers, and `f9` escapes collisions. Binary leaves bypass marking.
  CCC keeps original Unicode composition, quotes, private-use characters
  and all bytes. `land_message` exposes the separate, unmodified count
  reconstruction with chat framing. IDs are local. Exact private Claude
  segmentation and lossless CCC serve different purposes.
* **[MinGram](https://arxiv.org/abs/2606.27019), Algorithm 1.** Minimize
  the number of pieces, maximize summed log frequency among ties, then
  prefer the longest leading piece recursively. Seed at $1.15V$, take
  two hard-EM recounts and prune once by score with the atoms protected.
  Zero counts use a finite floor of $10^{-30}$ before division. The
  comparison is lexicographic, so no high score can buy an extra piece.
* **[PathPiece](https://arxiv.org/abs/2402.18376), Algorithm 1 and
  equations 2–5.** Use the deterministic longest **last** piece among
  shortest paths (PathPiece-L), a maximum width of 16 bytes, BPE seed
  budget $8V$ and rounds removing up to the next 10% batch until $V$.
  Score an occurrence by the least extra pieces needed to omit that
  occurrence. Consider both an internal break and a strict covering
  piece using prefix and suffix distances. Aggregate across occurrences.
  This approximates the cost of removing a vocabulary entry everywhere.

On `abc` with extra pieces `ab` and `bc` and equal scores, MinGram
chooses `ab | c` and PathPiece chooses `a | bc`. A change in the MinGram
scores can select the latter too. The [path ledger](../cmux-assets/main/closure-atlas/ccc/paths.tsv)
also contains a covering-piece case. Segmentation uses one choice per
input byte plus a bounded ring of scores. For leaf length $n$ and maximum
piece width $L$, the fixed-alphabet search takes $O(nL)$ time. The
PathPiece removal pass uses $O(n)$ distances and $O(nL^2)$ time.

## What can be committed online

An arrival schedule determines the publications. A transport fragment
can split a publication, a multibyte scalar, or even a physical ID in the
file CLI. These cuts have different meanings. `encode_many` commits one
ID slice per publication and a literal stream close. `decode_many`
takes any fragmentation into whole IDs and commits each record once
the canonical spelling is known. It retains the open publication and
the incoming fragment. It needs no release offsets from the sender.

At fixed prior and dictionary, later releases cannot retile an earlier
closed leaf. The close itself must stay off the wire until the stream
ends. Inside an unfinished leaf, `ab` can become `a | bc` after the
arrival of `c`. Minimum-path tokenization in general does not promise an
online, irrevocable token per arriving byte. The
[CL3 cursor](metadata-file-tokenizer.md#live-lookup-without-the-tape)
exposes literal choices. For an announced unmarked value section,
`CCC.actions(reader)` takes the product of this cursor with the
[PathPiece-L spelling state](metadata-dictionary-actions.md). It exposes
only choices with an admissible completion. Connecting a literal verifier
to an unconstrained dictionary sampler would still admit dead prefixes.
The scored and marked dictionaries currently check complete spellings.
See [canonical generation](metadata-canonical-actions.md) for the
exact residual predicate and [token-in, token-out](metadata-token-policy-replay.md) for the
consequence at an actor/environment handoff and the distinction between
a token path's likelihood and a decoded answer's likelihood.

The [stream observations](../cmux-assets/main/closure-atlas/ccc/streams.tsv)
use the same known IR chart with three release schedules. Recovery and
canonical replay hold within each schedule. Equality across schedules
is unnecessary. Unknown future declarations cannot be supplied as
context to a live decoder.

## Native reader and writer

[The volume report](../reports/2026-12-22-ccc-reachability.md) covers
raw bytes, the same dictionary inside CL3, the 256-atom case, historical
catalogues, physical recovery and the precise autoregressive statement.

Build from a committed checkout on an Apple silicon worker. Use Apple
Clang with C++20, Metal I/O, Foundation, zlib and the ATen distribution
installed on the worker. `ATEN_ROOT` names the directory containing
`include` and `lib`. The native build downloads, checks and caches the
pinned Brunsli, Brotli and FFmpeg archives on first use. The binaries
link `libtorch_cpu` and `libc10` and use no Python interpreter. Set
`XDG_CACHE_HOME` to choose the cache. Use a full build after changing headers.

```sh
B=$(mktemp -d)
A=cmux-assets/main/closure-atlas
D="$A/ccc/mingram.ccv"
export ATEN_ROOT="$HOME/.venv-mesh-uv/lib/python3.12/site-packages/torch"
export DYLD_LIBRARY_PATH="$ATEN_ROOT/lib"
sh tools/build_ccc_native.sh "$B"
C="$B/ccc_codec"

"$C" flat "$D" "$A/01/a.mpg" "$B/flat.ids"
"$C" unflat "$D" "$B/flat.ids" "$B/flat.mpg"
cmp "$A/01/a.mpg" "$B/flat.mpg"

"$C" encode "$D" "$A/01/a.mpg" "$B/film.ids" mpeg
"$C" live "$D" - "$B/film.mpg" < "$B/film.ids"
cmp "$A/01/a.mpg" "$B/film.mpg"

"$C" encode - "$A/01/input.jpg" "$B/literal.ids" jpeg
"$C" decode - "$B/literal.ids" "$B/literal.jpg"
cmp "$A/01/input.jpg" "$B/literal.jpg"
```

`flat` applies the selected dictionary rule to the whole physical file. `encode` runs the
declared source adapter and places literal controls before value leaves.
`-` in the dictionary slot restricts the same dialogue to 256 literal
octets. `live` pushes one ID at a time. `decode` feeds a bulk span.
Both demand the exact chosen ID path at close. The output file of a
successful physical inverse is ready for the original application.

### Inspect the live value choices

The native reader accepts unmarked CCV1 method 2 (scored MinGram)
and method 1 (longest-last, up to 16 octets per word). Use the
[retied dictionary](../cmux-assets/main/closure-atlas/ccc/mingram-last.ccv)
or reproduce it below. The method byte changes. All word IDs, stored
scores and expansions stay fixed. Longest-last ignores the scores.
Keep the dictionary with any IDs you intend to replay.

```sh
L="$B/mingram-last.ccv"
"$C" retie "$D" "$L"
printf '\200\002' > "$B/pair"
"$C" --u16 encode "$L" "$B/pair" "$B/pair.ids" bytes > "$B/offsets"
K=$(awk 'NR==4 {print $5}' "$B/offsets")
dd if="$B/pair.ids" bs=2 count="$((K+1))" 2>/dev/null |
    "$C" --u16 choices "$L" - "$B/next.ids"
od -An -tu2 -N12 "$B/next.ids"
"$C" --u16 live "$L" "$B/pair.ids" "$B/pair.out"
cmp "$B/pair" "$B/pair.out"
```

The emitted list has 253 IDs. It begins with `2 4 5 6 7 8`.
After atom 128, the atoms 1 and 3 would both complete losing paths.
In a longer leaf a compound starting with 1 can still be legal.

In C++, `Receiver::value_choices()` and `ReleaseReader::value_choices()`
return a borrowed bitset. For ID `k`, read bit `k % 64` of word
`k / 64` before the next receiver call. An empty span means that this
question is outside the longest-last free-value interface. Check
`done()` separately. The scope and anchor at this point belong to the
next action. Both `push` and `feed` check a value action before
committing it. A rejected value leaves the already accepted prefix
intact, including the earlier valid IDs of the same `feed` call.
The literal control grammar and the final canonical check still apply.
The [generation example](../tools/closure_atlas/ccc_retie.cc) draws from
these rows and compares the complete choice sets on replay.

### Stream more than one kind

Use `--u16` for the same little-endian ID transport as the range reader,
`ccc_releases` and `ccc_locality`. The default single-file transport is
little-endian u32 for compatibility with the earlier CLI. Neither width
changes the vocabulary. A width is part of the transport convention.

```sh
"$C" --u16 encode "$D" "$A/bytes/llvm/score.bc" "$B/code.u16" llvm-bc "$A/ccc/bitcode.tsv"
"$C" --u16 encode "$D" "$A/01/input.jpg" "$B/photo.u16" jpeg
"$B/ccc_releases" compose "$D" "$B/mix.u16" "$B/code.u16" "$B/photo.u16"
"$B/ccc_releases" read "$D" - "$B/files" < "$B/mix.u16"
cmp "$A/bytes/llvm/score.bc" "$B/files/0.bin"
cmp "$A/01/input.jpg" "$B/files/1.bin"
"$B/ccc_locality" "$D" "$B/code.u16" "$B/photo.u16"
```

`compose` inherits each header from the preceding publication and emits
the stream close. Concatenating independent files would repeat signatures
and lose that inheritance. `interleave` publishes the next complete joint
depth of each open object in turn. The key and interval are in the
ordinary bytes. The file number counts completions. Use the `file` row's
key to associate an interleaved completion with its input.

### Describe a source once

Arguments after `encode DICT INPUT OUTPUT` belong to the source parser.
The receiver never takes them.

| Parser arguments | Source at this boundary |
|---|---|
| `text` or `bytes` | Arbitrary octets, including NUL and the empty string |
| `jpeg` or `mpeg` | A supported JPEG or MPEG-1/2 publication with its coding syntax and coefficients |
| `wav` or `pcm CHANNELS BITS HZ` | RIFF integer PCM, or interleaved raw 8/16/24/32-bit PCM with the WAVE sample convention |
| `image W H [8 or 16]` | Interleaved RGB, 8-bit by default, 16-bit big endian when specified |
| `video W H FRAMES FPS HZ` | Contiguous RGB24 frames followed by optional interleaved stereo signed 16-bit little-endian samples for the release |
| `motion W H FRAMES FPS HZ` | The projection of that video on its motion products. It discards the other values |
| `chp TEMPORAL_RANK LAW` | A CHP1 single-stage FSQ8 parameter table, including its original header and calibration fields |
| `stack STRIDE [PARENTS]` | Snapshot dumps. Optional comma-separated parent codes in activation order, zero for roots and one plus the parent's ordinal otherwise. For PC01 use `stack 90 0,1,1` |
| `llvm-bc SPANS` or `NAME SPANS` | A partition of the original bytes with explicit earlier prerequisites. Each TSV row holds the name, byte start, exclusive stop and zero or more earlier ordinals |

Declared stack activations have equal widths within a snapshot. The
source adapter must start a new declaration when their shape changes.
Arbitrary dumps can use spans. A new kind can also supply its own
explicit product and physical inverse to the
[native interface](../src/data/ccc_codec.h). The reader derives the
declaration and emits sparse rows even if the recipient lacks a renderer.

### Inspect a numerical cut or write another complete tape

The encoding report gives exclusive ID offsets `start`, `values` and
`stop` for each joint depth. A prefix through `stop` retains the exact
earlier IDs. Supply an image, an audiovisual field or PCM for numerical
synthesis at a cut. Syntax fragments of a compressed file may require
the rest of the transmission before they can be opened as a file.

```sh
R="$A/ccc/reachability"
"$C" --u16 live "$D" "$R/clip/recording.u16" "$B/seven.av"
"$B/ccc_views" branches "$D" 2 "$R/clip/recording.u16" "$R/clip/selection.u16"
dd if="$B/seven.av" of="$B/still.rgb" bs=491520 count=1 2>/dev/null
"$C" --u16 encode "$D" "$B/still.rgb" "$B/image.u16" image 512 320 > "$B/layers.tsv"
K=$(awk '$1==5 && NF==9 {print $6}' "$B/layers.tsv")
dd if="$B/image.u16" bs=2 count="$K" 2>/dev/null | "$C" --u16 prefix "$D" - "$B/coarse.rgb"
"$C" --u16 beam "$D" "$B/image.u16" "$B/selection.u16" 2 42 72 143 192
"$C" --u16 decode "$D" "$B/selection.u16" "$B/selection.rgb"
```

This uses the first complete RGB poll in the [seven-poll replay](../cmux-assets/main/closure-atlas/ccc/reachability/index.html).
[Native output hashes](../cmux-assets/main/closure-atlas/ccc/reachability/examples/hashes.sha256) and the
[two observed continuations](../cmux-assets/main/closure-atlas/ccc/reachability/examples/fork.tsv)
come from these commands. The first divergent question asks about the
depth-6 support after 57,624 shared IDs. The following `beam` operation
on the individual still has its own base depth and rectangle.

`beam` keeps a full base through the requested depth, then retains the
spatial supports intersecting the half-open rectangle `Y0 X0 Y1 X1`.
By default exterior detail is omitted. Supplying the optional bit count
rounds exterior magnitudes down to that precision instead. All
temporal coordinates of the protected cell remain eligible. The writer
recomputes affected occupancy, runs and leaf choices. At an arbitrary
interior ID, retain the live `Receiver` and continue pushing. A missing
tail at that point is an outstanding question.

## Use the implementation

The earlier reference interfaces below share the same CL3 grammar. The
[native route above](#native-reader-and-writer) handles the measured volumes.

For the resident channel API, declaration callbacks, source recovery and
policy actions see [the worked calls](metadata-dictionary-actions.md#12-calling-ccc).

Run on a worker from the repository root. The environment needs Python
3.12, a C++20 compiler and pybind11 headers (also available through
PyTorch). The `reference-tokenizers` extra pins the reference data and
trainer through `uv.lock`. Reading the committed fitted dictionaries
requires only the native extensions. The full first build fetches pinned
Brunsli and FFmpeg sources.

```sh
export PY=python3
B=$(mktemp -d)
export PYTHONPATH="$B:$PWD"
sh tools/build_enclosure.sh "$B"
sh tools/build_enclosure.sh "$B" --references
sh tools/build_mpeg_syntax.sh "$B"
A=cmux-assets/main/closure-atlas
D=$A/ccc

"$PY" -m tools.enclosure encode jpeg "$A/01/input.jpg" "$B/photo.cl"
"$PY" -m tools.enclosure decode "$B/photo.cl" "$B/out.jpg"
cmp "$A/01/input.jpg" "$B/out.jpg"

"$PY" -m tools.enclosure encode mpeg "$A/01/a.mpg" "$B/film.ids" --leaf "$D/mingram.ccv"
"$PY" -m tools.enclosure decode "$B/film.ids" "$B/out.mpg" --leaf "$D/mingram.ccv"
cmp "$A/01/a.mpg" "$B/out.mpg"

"$PY" -m tools.enclosure encode llvm-bc "$A/bytes/llvm/score.bc" "$B/code.ids" \
    --spans "$D/bitcode.tsv" --leaf "$D/pathpiece.ccv"
"$PY" -m tools.enclosure decode "$B/code.ids" "$B/out.bc" --leaf "$D/pathpiece.ccv"
cmp "$A/bytes/llvm/score.bc" "$B/out.bc"

"$PY" -m tools.enclosure pack "$D/example.frames" "$B/stream.ids" --leaf "$D/mingram.ccv"
"$PY" -m tools.enclosure unpack "$B/stream.ids" "$B/out.frames" --leaf "$D/mingram.ccv"
cmp "$D/example.frames" "$B/out.frames"
```

The CLI stores optional IDs as little-endian unsigned 32-bit integers.
This convenient buffer width measures neither entropy nor a storage gain.
`inspect --leaf` validates the ID tape and reports coefficient offsets
in expanded wire bytes. The Python interface accepts integer IDs.

```python
from pathlib import Path
from src.data.header import CCC, LeafTokenizer, analyze_file, tokenize, detokenize

atlas = Path("cmux-assets/main/closure-atlas")
with (atlas / "ccc/mingram.ccv").open("rb") as f:
    leaf = LeafTokenizer.load(f)
source = (atlas / "01/input.jpg").read_bytes()
ids = tokenize(source, "jpeg", leaf=leaf)
same_file = detokenize(ids, leaf=leaf).render()
record = analyze_file(source, "jpeg").encode()
for piece in CCC(leaf).segments(record):
    print(piece.role, piece.ordinal, piece.first, piece.stop, len(piece.ids))
```

For custom dumps, supply `Span(role, first, stop, requires)` in stable
prerequisite order. The half-open spans partition the input bytes.
`requires` lists earlier ordinals. The source inverse uses the transmitted
physical permutation relative to identity. The two-field layout beginning
with the single byte `01` selects this inverse. Old single-field span
publications can still request `--spans` on decode. Only the source
parser can decide whether a lexical block, stack activation or dependency
is meaningful. The shared traversal never guesses at a file type.

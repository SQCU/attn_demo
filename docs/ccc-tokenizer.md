# CCC · Closure collapsing codec

[Inspect two spellings side by side](../cmux-assets/main/closure-atlas/ccc/index.html) · [File and stream results](../reports/2026-12-21-ccc.md) · [CL3 byte grammar](metadata-file-tokenizer.md)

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
See [token-in, token-out](metadata-token-policy-replay.md) for the
consequence at an actor/environment handoff and the distinction between
a token path's likelihood and a decoded answer's likelihood.

The [stream observations](../cmux-assets/main/closure-atlas/ccc/streams.tsv)
use the same known IR chart with three release schedules. Recovery and
canonical replay hold within each schedule. Equality across schedules
is unnecessary. Unknown future declarations cannot be supplied as
context to a live decoder.

## Use the implementation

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
same_file = detokenize(ids, leaf=leaf)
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

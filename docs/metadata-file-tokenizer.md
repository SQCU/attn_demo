# A byte stream for explicitly declared closures

[Q23, verbatim](metadata-access-SPEC.md#q23--the-byte-contract) · [Review checklist](metadata-canonicalization-checklist.md) · [Measured byte sequences](../reports/2026-12-21-closure-bytes.md) · [Interactive records](../cmux-assets/main/closure-atlas/bytes/index.html)

**A publication tells the receiver what exists before supplying what it
contains.** This applies twice. Give the support of metadata edits before
the edited octets. Use the resulting declaration to give the support of
the body before any body values. On the wire a token is one ordinary
octet. Concatenating the tokens reproduces the wire exactly.

```text
source bytes → source parser → explicit header, closure and sparse rows
                                      ↓
                             canonical byte writer
                                      ↓
           metadata support | metadata values | body support | body values
                                      ↓
                               byte reader
                                      ↓
         same declaration and rows → optional source synthesis or lookup
```

CL2 supersedes the Morton ordering and joint gap/value spellings for this
task. [The old implementation note](metadata-file-tokenizer-history.md)
and [old viewer](../cmux-assets/main/closure-atlas/frontiers/index.html)
are pinned to `4d96daa1`. The continuous model's patch order and saved
archives are separate interfaces.

## One declaration and one order

The source supplies `Description(kind, layout, fields, roots, payload, part)`.
The first three items preserve the literal source label and two ordered
vectors of header fields. A field can be a byte string or a declared
`SparseBytes(extent, bindings)`. The latter stores only nonzero signed
octets at their unsigned offsets. A type change starts a new field prior.
A parser can preserve the physical order of its source explicitly.

The [source adapters](../src/data/enclosure_files.py) produce the roots
before entering the [writer](../src/data/enclosure.py). Its inverse obtains
them from the [declaration on the wire](../src/data/enclosure_schema.py).
An unknown source label works. The reader can expose the exact typed
rows and serialize them again without knowing what the label means.
Only recovering a source-specific object such as a JPEG from DCT coefficients
requires the corresponding source renderer.

A root declares its stable family and instance, ordered axes, channels,
components, scalar bounds, temporal rank, earlier prerequisite roots and
scalar interpretation. Each axis declares a name, its increasing prefix
ends, the active half-open interval and a parent law. An explicit `linked`
axis also gives the parent ordinal of each coordinate. `fixed` is a single
level. `chain` carries the predecessor within a fixed axis. `fold`, `band`,
`signed` and `tree` bind nested contrasts, frequency magnitude, signed bins
and port paths respectively. A source supplies all level boundaries even
for a familiar shape.

For root $p$, let $B_p(d)$ be the product of the declared prefixes at local
depth $d$ clipped to the active intervals. Let $B_p(-1)$ be empty. Its
nonempty sections are $B_p(d)\setminus B_p(d-1)$, each at stage

$$
s(p,d)=d+1+\max_{q\in\operatorname{requires}(p)}s_{\rm last}(q),
\qquad\max\varnothing=-1.
$$

Visit stage, declared root ordinal, coordinates in declared axis order,
component, then channel. A joint product enters at the maximum of its
axis depths. A whole time axis therefore cannot silently become the
innermost refinement of a spatial pass. There is no sorting by sample
clock, worker completion, coefficient value or Morton code. A source
declares any required chronological relation, as in a snapshot chain.

The [native cursor](../src/data/enclosure_order.h) counts suffixes.
Within the previous box a child contributes the larger suffix product
minus the old one. Outside it the full suffix product applies. Subtracting
these counts selects a child by rank. Summing the same counts before a
coordinate gives its rank in $O(R)$ for rank $R$. Empty intervals cost no
visits. A point's identity refers to its declared coordinates, independently
of how many earlier sites survived. A channel is a lane.

This is a linear extension provided that the source supplies genuine
prerequisites, stable ordinals and consistent parents, including any
cross-root links. Earlier roots named as prerequisites finish first.
For an intra-product parent, lowering each newly admitted coordinate to
its declared enclosing coordinate reaches an earlier stage. Ordered
chain predecessors within one level precede their dependents. Ties between
independent facts are settled by the declaration. A graph with recurrence
needs explicit bindings or a versioned history at the source boundary.
The writer cannot discover program effects, choose a transform, or infer
a missing edge by inspecting a value.

## Two byte interfaces

**Source frames.** [`parse_frames` and `frame_parts`](../src/data/enclosure_frames.py)
are the transport for a sequence of already parsed objects. Integers marked
`u64` or `i64` use eight bytes, little endian. `U` is minimal unsigned LEB128,
at most 64 bits. `blob` is `U(byte length)` followed by those bytes.

```text
source stream  = frame* EOF
frame          = u64(header size) u64(body size) header body
header         = field*                          up to header size
field          = blob | U(2^63 + extent) U(n) (u64(site) i64(octet))^n
body           = group*                          up to body size
group          = u64(section) u64(n) (u64(site) i64(value))^n
```

The top length bit distinguishes indexed metadata. Each nonempty body
section has one group with $n>0$. Group ordinals are local to the given
interval. Physical group and pair order are free. The inverse emits
ascending groups and ascending sites. Repeated assignments to one site
are invalid. If an external permutation is observable, its inverse
belongs in the source header or address declaration.

**Canonical wire.** These are the bytes of `serialize_many`. The three
initial bytes `43 4c 02` identify the grammar. They occur once. A standalone
`serialize(doc)` contains the magic and one record, with its extent fixed
by that record. A stream adds a separate close byte. No total count, future
value width, model vocabulary, input-only start or hidden alignment is used.

```text
stream      = 43 4c 02 record* 00
record      = 01 U(field count)
              support(changed header field ordinals)
              [ U(typed extent) support(changed octets) ] for changed fields
              [ nonzero XOR octets ] in the above order
              support(occupied section ordinals)
              [ support(occupied sites) ] for occupied sections
              [ value ] for those sites in the above order
```

Use the same typed extent convention as the source frames. The previous
header is the shared prior, initially empty. Truncate or extend the field
vector to its declared count. A changed field inherits the overlapping
prior bytes of its own type, with a zero prior for an extension. Its length
can change without emitting an octet. Reverting a byte to zero against
a nonzero prior is an XOR exception. A repeated header with fewer than
128 fields needs only `01 count 00`. No carried body row is silently
inherited from the preceding record.

The field vector is `UTF8(kind), chart, U(layout count), interval,
*layout, *fields`. Empty interval bytes mean an independent whole
observation. Otherwise they are `blob(key) U(first section) U(stop section)`.
The key is nonempty. The header itself tells the reader which source
fields must be read before it can place body sites. No kind switch is
in this grammar.

### The four uses of support

[One native operation](../src/data/enclosure_changes.h) describes a subset
of $[0,N)$ at all four occurrences of `support`. Emit nothing for $N=0$.
Otherwise emit `U(K)` for its cardinality. Carry `next=0` and `left=K`.
For each maximal occupied run in order, let `free=N-next-left`.

1. When `free` is positive, write the run's gap from `next` as `U`.
   Otherwise the gap is forced to zero.
2. When `gap < free` and `left > 1`, write `U(run length − 1)`. Otherwise
   all remaining live sites are forced into this run.
3. Decrement `left` by the run length. If more remain, set `next` to the
   run's exclusive end plus one. The mandatory unoccupied separator has
   already been paid for.

No binary mask, dense coordinate list or token per absent site is made.
For $r$ runs, placement uses at most $1+2r$ integers. A fully occupied
interval costs one count, as does the empty subset of a nonempty interval.
An unoccupied section never gets a body record. A count can repeat a
fact already known from the enclosing support. If an occupied section
has capacity one, `K=1` is forced, and CL2 still writes `01`. The
[bytecode examples](../reports/2026-12-21-closure-bytes.md#can-a-canonical-stream-repeat-an-already-known-fact)
identify the exact offsets.

### Values

A `signed` site uses the rank of its value in `+1, −1, +2, −2, …` with
alternatives outside the declared positive and negative bounds removed.
Write that rank as `U`. An `observed` site admits a measured zero first and
shifts the remaining ranks by one. If only one alternative is legal, its
value needs no bytes. An `octet` site is a nonzero signed byte written
verbatim. Literal zero octets are recovered by the address and extent.
A byte `00` can be a perfectly informative rank. It is never needed to
fill an unoccupied address.

[The annotated 105-byte example](../cmux-assets/main/closure-atlas/bytes/records/meter.txt)
declares one billion metadata addresses and one billion reading sites.
The four occupied readings are $(0,3),(1,-1),(5,-2),(6,1)$.

| Byte interval | Information then available |
|---|---|
| $[0,34)$ | Header edit support, including metadata sites 3 and 999,999,999 |
| $[34,95)$ | Header XOR values and the complete domain declaration |
| $[95,101)$ | `01 04 00 01 02 01` gives section 0, four sites, runs $[0,2)$ and $[5,7)$ |
| $[101,105)$ | `04 01 03 00` gives the four values in that order |

A second version changes the first reading to 240,000. Its 107 bytes agree
through byte offset 101 exclusive. Reversing the input pairs changes no byte.
Removing a site changes the support. Silence before its list has finished
makes no assertion about the missing data.

The [physical source frames](../cmux-assets/main/closure-atlas/bytes/publication/replay.txt)
reverse the indexed header pairs as well as body pairs. Another pair uses an
identical 97-byte `observed` header. An empty body support costs `00`.
Recording zero at site 5 costs `01 01 05 00`. Three of those bytes
establish placement. The last one chooses the value.

### Declaration encoding

The chart starts with `U(root count)` followed by one change mask byte per
root, then the indicated fields in order. Bits from low to high cover
family, instance, prerequisites, scalar law with bounds, channels,
components, temporal rank, axes. Inherit the preceding root's fields.
Instance defaults to the current zero-based ordinal. The initial fields
are empty family and lists, signed bounds $(0,0)$, one channel and temporal
rank zero. Names are UTF-8 blobs. Counts and scalars are `U`. Prerequisites
are counted backwards distances from this root, listed in increasing
parent ordinal order. The scalar law is a name followed by both unsigned
bounds. Component names form a counted list.

Changed axes carry one mask per successive axis followed immediately by
its indicated values. Bits 0 through 5 cover name, law, first, stop, ends
and links. Bit 6 marks the last axis. Bit 7 marks multiple ends. A single
end is one integer. Otherwise write a counted list. Links are counted
parent ordinals plus one, so zero names a root. Inherit from the same
axis of the preceding product or from empty names, lists and zero bounds.
A zero stop means the full endpoint. The inverse checks the minimal
declaration spelling. All contexts arise from earlier bytes in this record
or its public prior.

## Canonicality and continuation

The [checked laws and native examples](../reports/2026-12-21-closure-laws.md)
specify the domain of each claim below. A valid completion preserves all
earlier bytes on replay. A pending question alone cannot guarantee that
such a completion exists. The [normal form derivation](../reports/2026-12-21-closure-normal-forms.md)
shows how a changed grammar could infer entailed counts, exclude dead
prefixes and withhold later occupancy. CL2 retains its existing spelling.

For a fixed source equivalence, declaration, named grouping and prior,
maximal runs and the forced-step rule give exactly one sequence of supports.
Each remaining value has a unique spelling. Induction on changed fields,
then sections, then publications proves uniqueness and the round trip

$$
D(E(F))=C(F),\qquad E(D(W))=W
$$

for valid source frames $F$ and canonical streams $W$. $C$ sorts the
unobservable physical permutations. Canonical input frames round-trip
literally. The inverse of a projected source is the stated projection.
These claims do not make independent refits of different windows commute.

A `ReleaseWriter` appends the record for the newly released facts. Its
`ReleaseReader` accepts arbitrary transport fragments, including a cut
inside a varint. Only complete publications advance the inherited header.
A complete release exposes all support before any of its values. A
single-release coarse value cut therefore already discloses the finer
support. Use separate `Part` intervals when those decisions should themselves
remain in the future. Active keys can interleave. Within a key intervals
start at zero and extend the known prefix exactly, with an unchanged
declaration. A stream can close only when all named observations finish.

`Assembly.publish` returns the lower set received so far. Rendering a
baseline is an explicit choice to fill still-unsupplied detail for display.
`assemble` yields completed objects. The renderer never receives a
partially read integer. Arbitrary overlapping revisions need the parser to
supply a new version or a canonical ownership decision.

Several levels may share a physical cut when placement entails their
values. The [port presence example](../reports/2026-12-21-closure-laws.md#a-cut-can-have-more-than-one-meaning)
has three views at one offset. Pass a level to the projection when the
receiver may know more. Use separate publications when later support
must remain undisclosed.

## Live lookup without the tape

The first lookup can happen **before** a byte arrives. `reader.serial`
is the actual preceding suffix, up to three octets without padding.
`reader.question` reports the suspended instruction in the same native
cursor that consumes the next byte. Accessing it on a fresh reader starts
the read. It returns `None` at the end of the current record. On a live
stream inspect `stream.current.question` for the next record while open.

| Scope | Operation | Owner and anchor available so far |
|---|---|---|
| `stream` | `signature` or `publication` | Magic byte offset or the choice of record versus close |
| `header` | `count` or `xor` | Number of fields pending, or a known changed field and byte position |
| `fields` | `count`, `gap` or `length` | Support of changed field ordinals |
| `edits` | `extent`, `count`, `gap` or `length` | Changed field ordinal, then the support within that field |
| `sections` | `count`, `gap` or `length` | Support of occupied section ordinals |
| `sites` | `count`, `gap` or `length` | Known section and support within it |
| `value` | `rank` or `octet` | Known section and occupied site |

The anchor on a gap is the first candidate. On a length it is the known
run start. `digit` counts bytes already taken within this integer. Missing
ordinals are `None`. For a value, `reader.header.sections[q.owner]`
resolves a record-local ordinal through the declared interval to its
original product. Its `context(q.anchor)` is available before reading
the rank. The [two prefix traces](../cmux-assets/main/closure-atlas/bytes/steps.tsv)
give every question before and after the first differing byte. These
diagnostic names are derived from the prefix and never enter the wire.

At each committed value the [observer](../src/data/enclosure_neighborhoods.py)
can report the three actual bytes ending at the completion byte,
the structural parent and role with the last byte, their mixed key, or
the exact typed value at that role. Ordered support already fixes the
site. A forced value has no fresh byte event. To score the current value,
use the prefix before it. A suffix ending at its last byte is available for
the next prediction. Actual matching is measured before hashing. Equality
of an address after a divergence does not make its earlier cached state
reusable. The safe ordinary prefix ends at the first different byte.

## Use the reader

```sh
work=$(mktemp -d)
export PY=python3
sh tools/build_enclosure.sh "$work/core" --core
export PYTHONPATH="$work/core:$PWD"
root=cmux-assets/main/closure-atlas/bytes/records
"$PY" -S -m tools.enclosure unpack "$root/mixed.cl" "$work/decoded.frames"
"$PY" -S -m tools.enclosure pack "$work/decoded.frames" "$work/again.cl"
cmp "$root/mixed.cl" "$work/again.cl"
"$PY" -S -m tools.enclosure inspect "$root/meter.cl" --keys
head -c 101 "$root/meter.cl" | "$PY" -S -m tools.enclosure prefix -
head -c 103 "$root/changed.cl" | "$PY" -S -m tools.enclosure prefix -
```

The core build needs a C++20 compiler, Python headers and pybind11 headers.
The general reader runs with standard Python and the core extension alone.
Omit `--core` to build the separate JPEG adapter. Source-specific sampled
field analysis and synthesis use the existing tensor transforms. These do
not participate in the canonical byte grammar.

The [reproduction](../reports/2026-12-21-closure-bytes.md#how-to-reproduce-the-observations)
also shows how to provide an independently parsed span table. The [MP4
sample ranges](../cmux-assets/main/closure-atlas/bytes/01/track/spans.tsv)
and [LLVM spans](../cmux-assets/main/closure-atlas/bytes/llvm/spans.tsv)
use exactly the same format. A receiver can recover the original
physical order with `decode --spans` and the standalone publication alone.

```python
from src.data.header import (
    Assembly, ReleaseReader, ReleaseWriter, analyze_file, decode_tokens,
    detokenize, file_prefix, file_reader, parse_spans, restore_spans, serialize,
)

doc = analyze_file(jpeg_bytes, "jpeg")
record = doc.encode()
wire = record.wire
support = file_reader().read(wire[:record.support_end])
occupied = support.runs(0)
pending = support.question
counts = support.support_counts(0)
original = detokenize(wire)

ir = parse_spans(assembly_dump, "llvm-ir", declared_spans)
same_dump = restore_spans(decode_tokens(serialize(ir)))

tx, rx, view = ReleaseWriter(), ReleaseReader(), Assembly()
for first, stop in released_sections:
    part = doc.interval(b"photo", first, stop)
    received, = rx.read(tx.publish(part).wire)
    prefix = view.publish(received)
    coarse = prefix.baseline()
list(rx.read(tx.finish().wire))
```

[Reproduction commands, byte ledgers and measured limitations](../reports/2026-12-21-closure-bytes.md)

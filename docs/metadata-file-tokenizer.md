# A byte stream for explicitly declared closures

[Q23, verbatim](metadata-access-SPEC.md#q23--the-byte-contract) · [Review checklist](metadata-canonicalization-checklist.md) · [Validation](../reports/2026-12-21-cl3.md) · [Move the cut](../cmux-assets/main/closure-atlas/cl3/index.html)

[CCC and its optional leaf tokenizers](ccc-tokenizer.md) use the cuts in
this grammar. The literal mode gives exactly the following bytes.

**A receiver first learns which facts occur in a scope. It then learns
their values.** Publish the locations of metadata edits before their XOR
octets. Decode the resulting declaration. For each promised body view,
publish its placements before its values. A token is one ordinary wire
octet. Bind any forced answer and execute its continuation without adding
a token. A single byte can consequently commit several values.

```text
source bytes → source parser → declared chart, fields and sparse rows
                                           ↓
             metadata placement | XOR | (placement | values)*
                                           ↓
                     same chart, fields and sparse rows
                                           ↓
                  optional source inverse or projection
```

CL3 defaults to one placement pass per joint refinement level in a
publication. A caller can instead declare one pass for the whole
publication. The [CL2 record](../reports/2026-12-21-closure-bytes.md)
is pinned to the older grammar. The [prior file proposal](metadata-file-tokenizer-history.md)
and [prior viewer](../cmux-assets/main/closure-atlas/frontiers/index.html)
are historical. The continuous model's patch order has its own contract.

## One declaration and one order

The source supplies `Description(kind, layout, fields, roots, payload, part, disclosure)`.
The last two arguments default to `None` and `"staged"`. The grouping is
public. Choose it before examining private occupancy.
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
frame          = u64(header size + whole·2^63) u64(body size) header body
header         = field*                          up to header size
field          = blob | U(2^63 + extent) U(n) (u64(site) i64(octet))^n
body           = group*                          up to body size
group          = u64(section) u64(n) (u64(site) i64(value))^n
```

In the **frame** length, `whole=0` requests staged disclosure and `whole=1`
requests whole support. Original unflagged frames use staged disclosure.
In a **field** length bit 63 distinguishes indexed metadata. Each nonempty body
section has one group with $n>0$. Group ordinals are local to the given
interval. Physical group and pair order are free. The inverse emits
ascending groups and ascending sites. Repeated assignments to one site
are invalid. If an external permutation is observable, its inverse
belongs in the source header or address declaration.

**Canonical wire.** The public format identifier `43 4c 03` occurs once.
`serialize(doc)` writes that identifier and one record. A stream written
by `serialize_many` adds a separate close. Record boundaries follow from
the fields. There is no advance body length, total release count, padding
or learned vocabulary. The sizes on **source frames** stay off this wire.

```text
stream     = 43 4c 03 record* 00
record     = schedule B(field count)
             support(changed field ordinals)
             [ B(typed extent) support(changed octets) ] per changed field
             [ nonzero XOR octets ] in placement order
             stage* according to the declared schedule
schedule   = 02 staged | 01 whole
stage      = placement [ value ] per occupied site in placement order
placement  = support(sites)                                  if staged and one section
           | support(occupied sections) [ support(sites) ]   otherwise
```

The previous header is the shared prior, initially empty. Truncate or
extend the field vector to its new count. A field inherits overlapping
prior octets of the same storage type, with a zero prior for an extension
or a type change. Reverting an inherited nonzero octet to zero takes an
XOR exception. A new length can require zero edits. A repeated six-field
header uses `02 06 00` under staged disclosure. Body rows have the
defaults in the current declaration, independent of the preceding body.

The field vector is `UTF8(kind), chart, U(layout count), interval,
*layout, *fields`. An empty interval means a standalone observation.
Otherwise the field is `blob(key) U(first section) U(stop section)`,
with a nonempty key. The first four fields are ordinary byte strings.
The grammar of the chart and interval still uses `U` inside those
strings. The envelope does not reinterpret their contents as more
wire-level choices.

**Grouping.** Under `staged` each maximal consecutive group of equal
`Section.depth` in the published interval forms a stage. All component
roots at that level share the placement pass. One publicly named section
can signal absence with its site count. For multiple sections the occupied
section list uses ordinals relative to the stage start. Under `whole` the
entire published interval forms one group with an outer occupied-section
list. Every selected section then has at least one site. An empty chart
has one empty pass and no body bytes.

### Bounded integers

`B` uses the low digits of minimal unsigned base 128 in a public inclusive
residual interval $[L,H]$. Start with the domain below. If $L=H$, bind
that integer without reading or writing anything. If $L>H$, the path
is impossible. Otherwise a final digit $d<128$ is legal exactly when
$L\le d\le H$. A continuation byte $128+d$ denotes $d+128q$ with $q>0$.
The remaining quotient has the bounds

$$
L'=\max(1,\lceil(L-d)/128\rceil),\qquad H'=\lfloor(H-d)/128\rfloor.
$$

Reject the byte if the quotient interval is empty. Otherwise repeat the
same step on that interval, including singleton elimination. Never inspect
the next field to finish this one. In $[0,128]$ the integer 128 ends at
`80`. In $[0,256]$ that same byte leaves the live choices `01` and `02`.
In $[1,2]$ it is impossible. The [common cursor](../src/data/enclosure_cursor.h)
stores two bounds, a partial answer and a shift. It never enumerates
the possible integers. See the [proof for one field](../formal/closure/Bounded.lean)
and [composition for dependent questions](../formal/closure/Composition.lean).

| Question | Initial bounds |
|---|---|
| Number of fields | $4$ to $2^{64}-1$ |
| Typed extent at ordinal $j$ | Upper bound $2^{63}-1$ for $j<4$, otherwise $2^{64}-1$. Lower bound 1 for a zero prior tag or $j=1,2$, otherwise 0 |
| Exception count in a domain of size $N$ | $L$ to $N$, with $L$ below |
| Gap | 0 to the available slack |
| Run length minus one | 0 to the remaining live count minus one when there is a choice |
| Value rank | 0 to the declared alphabet size minus one |

The fixed signature, version, publication/close tag, nonzero XOR and raw
octets are literal bytes. The full tag of an indexed field is $2^{63}$
plus its extent. The first four strings, the chart and any source-specific
syntax must still be valid. In particular, interval viability on a header
digit alone cannot certify a valid UTF-8 name or a consistent chart.

### The four uses of support

[One native operation](../src/data/enclosure_changes.h) describes an
ordered subset of $[0,N)$. Start with `B(L,N,K)` for its cardinality.
The lower bound depends on what the receiver already knows.

| Support | $L$ |
|---|---|
| Changed fields | 0 |
| Edited octets of a selected field | 1 when its complete typed extent is unchanged, otherwise 0 |
| Occupied sections in a group | 0 |
| Occupied sites in a section | 1 if selected by the outer list, 0 if named directly by the schedule |

Carry `next=0` and `left=K`. For each maximal occupied run in order,
let `free=N-next-left`.

1. Write the gap from `next` using `B(0, free, gap)`.
2. If `gap < free` and `left > 1`, write `B(0, left-1, run length − 1)`.
   Otherwise the entire remaining count falls in this run.
3. Decrease `left` by the run length. If more remain, set `next` to the
   exclusive end plus one. The mandatory separator is already accounted for.

There are at most $1+2r$ integer questions for $r$ runs. No binary mask
or entry per absent site is made. The selected singleton's count is
silent. An optional singleton still requires `00` or `01`. For a
[one-byte field changing from V to W](../cmux-assets/main/closure-atlas/cl3/metadata.tsv),
the second header after its schedule tag is `06 01 04 01 | 01`.
The final `01` is the XOR. A second copy of the count would have repeated
a known fact.

### Values

A `signed` site uses the zero-based rank of its value in
`+1, −1, +2, −2, …` with alternatives outside its asymmetric bounds
removed. An `observed` site admits a measured zero first. Write the
rank as `B`. A one-element alphabet commits the value on placement
without a digit. An `octet` site is a nonzero signed byte written verbatim.
An absent position in that byte relation has its declared default.
The byte `00` may be an informative gap, count or value rank.

[The annotated CL3 meter](../cmux-assets/main/closure-atlas/cl3/meters/meter.txt)
declares one billion metadata addresses and one billion reading sites.
Its four occupied readings are $(0,3),(1,-1),(5,-2),(6,1)$.

| Byte interval | Information then available |
|---|---|
| $[0,33)$ | Metadata support, including indexed sites 3 and 999,999,999 |
| $[33,94)$ | XOR values and complete declaration |
| $[94,99)$ | `04 00 01 02 01` places runs $[0,2)$ and $[5,7)$ |
| $[99,103)$ | `04 01 03 00` gives the four values |

[Reversing the input pairs](../cmux-assets/main/closure-atlas/cl3/meters/records.tsv)
leaves the spelling unchanged. Changing the first value to 240,000
preserves the prefix through byte 99 exclusive. On the `observed`
chart a measurement of zero at site 5 has body `01 05 00`. Absence
everywhere would have body `00`. A pause before the last rank leaves
that measurement unresolved.

### A five-byte LLVM span

The [span adapter](../src/data/ccc_catalog.h#L95-L100) gives a span of
extent five the addresses $0,1,2,3,4$. Its [octet source](../src/data/ccc_catalog.h#L162-L168)
uses a zero baseline. Suppose it is the sole section of a staged group.
Count only the CL3 body after the declaration, before any dictionary.

| Nonzero sites $K$ | Placement bytes including $K$ | Value bytes | Total body bytes |
|---:|---:|---:|---:|
| 0 | 1 | 0 | 1 |
| 1 | 2 | 1 | 3 |
| 2 | 2–4 | 2 | 4–6 |
| 3 | 2–5 | 3 | 5–8 |
| 4 | 2–3 | 4 | 6–7 |
| 5 | 1 | 5 | 6 |

The extent bounds the possible support. Reading $K$ fixes the exact
payload length. Reading the runs binds each payload byte to its address.
Every unforced count, gap and length fits in one byte here. For $K>0$,
at most $2K-1$ gap and length bytes can occur, since there are at most
$K$ runs and the last singleton needs no length. At most $2(5-K)$ can
occur, since each run with explicit placement needs at least one free
site and each nonfinal run consumes at least one separator. The tighter
bound gives the maxima above. For example, offsets $0,2,4$ attain eight
bytes with `03 00 00 00 00 | 11 22 33` for source `11 00 22 00 33` in hex.
The bar marks the boundary for the reader of this note and costs no byte.

Take the first five octets of [block 13](metadata-virtual-insertion.md#llvm-bitcode)
as a hypothetical span. The source `35 14 00 00 05` gives
`03 00 01 01 | 35 14 05`. The real chart extends this span by three
trailing zeros. Its eight-site section has exactly the same local
placement and values. The declaration tells the reader which extent to
reconstruct. Neither case requires a terminator after `05`.

When several sections share a stage, the [outer support](../src/data/enclosure_fields.h#L299-L313)
can omit this section entirely. Otherwise its placement can be separated
from its values by other placements. Shared controls, later uses of the
span and the physical distance between its bytes have separate costs.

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

Fix a public state $\Gamma$ including the grammar, prior, chart,
arrival groups, schedule, tie breaks and promised observations. Let
$C$ normalize physical presentation, $E$ encode and $D$ decode. For
legal normalized CL3 documents $x$, an arbitrary following tape $r$
and an admitted CL3 word $w$ the two directions are

$$
D_\Gamma(E_\Gamma(x)\Vert r)=(x,r),\qquad
D_\Gamma(w)=(x,r)\ \Longrightarrow\ w=E_\Gamma(x)\Vert r.
$$

On source frames the recovered presentation is $C(x)$. Thus physical
permutations of independent pairs converge while distinct declared
observations stay distinct. For any valid completion, replay preserves
every earlier byte, even a prefix ending inside an integer. The
[composition theorem](../formal/closure/Composition.lean) proves this
for live finite question programs. The [native evidence](../reports/2026-12-21-cl3.md)
checks the implementation separately. CL2 imports carry `"whole"` and
re-encode as CL3. Preserving the original CL2 file requires retaining
its own bytes.

For exact disclosure of $U_d$, the observation through level $d$, the
complete visible prefix $P_d$ must satisfy

$$
P_d(x)=P_d(y)\quad\Longleftrightarrow\quad U_d(x)=U_d(y).
$$

Under `staged` and the fixed public declaration the levels through $d$
can be parsed independently of any later choices. Repeating the same
observations yields the same bytes through that cut. The [cut theorem](../formal/closure/Cuts.lean)
relates stopping a live program to its literal byte prefix. It gives a
criterion for any proposed view. Equality of that view must coincide
with equality of all the facts bound by the cut. Include the header,
external lengths, timing and all other available side information in a
source-level claim. A header that reports private future occupancy can
defeat the property even with a correct staged body.

With `whole`, projection through an earlier level remains available.
Independent finer placements can already be known. In the
[seven-port language](../cmux-assets/main/closure-atlas/cl3/partitions.tsv)
the two possible root observations give two staged prefixes and 128
whole-support prefixes at the first level. Readability alone would miss
that difference. Logical cuts can coincide if every fact between them
is forced. Use a view index for a projection within a disclosed group.

### Three boundaries

The [Aphelion resolution study](../reports/2026-12-21-closure-resolution.md)
separates spatial grid size, temporal extent, actual byte allocation
and the signed action of a single coefficient at a cut.

* **Acquisition.** An analysis can fit all available samples together.
  A subsequent release may use a different chart from a single joint
  fit. Neither commutation of fits nor one token per sample is assumed.
* **Publication.** `ReleaseWriter.publish` commits an observation or
  `Part`. Within its interval the schedule still determines the groups.
  Named intervals start at zero and continue from the previous stop
  without a gap, overlap or chart change. Independent keys can interleave.
  Only complete records advance the inherited header. Close is possible
  once every active key has finished.
* **Transport.** `ReleaseReader.read` accepts arbitrary fragments. A
  pause inside a field has no semantic effect. `Assembly.publish` gives
  the visible prefix for a key. `assemble` yields finished observations.
  `baseline()` explicitly fills unresolved sections for a display. The
  live reader itself keeps pending support distinct from an empty set.

## Live lookup without the tape

The first lookup can happen **before** a byte arrives. `reader.serial`
is the actual preceding suffix, up to three octets without padding.
`reader.question` reports the suspended instruction in the same native
cursor that consumes the next byte. Accessing it on a fresh reader starts
the read. It returns `None` at the end of the current record. On a live
stream inspect `stream.current.question` for the next record while open.

`reader.next_bytes` is the set of viable next octets of this primitive.
It is empty at a completed record. It is exact for the free sparse body
under a valid chart. A source adapter may impose additional restrictions,
for example a valid guest opcode or an allowed parent relationship.
Those restrictions and header syntax need their own continuation language.
The compact bounds are used directly in the hot path. The cursor enumerates
octets only when an observer asks for this property.

`reader.stages` includes every group whose placements are public. Each
`Stage(first,stop,start,support_end,end)` records half-open section and
byte ranges relative to this publication. `end` stays `None` until the
values commit. `support_end` on the reader names the first group only.
Use `known_sections` for the extent visible to `runs` and `support_counts`.
`value_spans()` iterates committed section intervals without placement bytes.
The default release reader discards its input tape. For an observer that
needs the exact received digits, `ReleaseReader(retain=True)` lets a saved
reference to the current cursor expose that publication's `wire`.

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
the rank. The [prefix traces](../cmux-assets/main/closure-atlas/cl3/suspensions.tsv)
give the question and number of choices at each byte. These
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

For a request that excludes a sibling's location, see [two full bodies
and their common restricted spelling](metadata-query-evidence.md#a-one-bit-distinction-in-eight-bytes).
The prior, placement and lookup history used for an independent question
must be justified by that question's admitted evidence.

## Use the reader

From a checkout on a worker with Python headers and C++20, build the
core. The binding uses pybind11 headers, including those supplied by
Torch when present. After the build, the general byte reader runs with
standard Python and the core extension alone.

```sh
work=$(mktemp -d)
export PY=python3
sh tools/build_enclosure.sh "$work/core" --core
export PYTHONPATH="$work/core:$PWD"
root=cmux-assets/main/closure-atlas
"$PY" -S -m tools.enclosure pack "$root/bytes/records/mixed.frames" "$work/mixed.cl"
"$PY" -S -m tools.enclosure unpack "$work/mixed.cl" "$work/returned.frames"
cmp "$root/bytes/records/mixed.frames" "$work/returned.frames"
"$PY" -S -m tools.enclosure pack "$work/returned.frames" "$work/again.cl"
cmp "$work/mixed.cl" "$work/again.cl"
"$PY" -S -m tools.enclosure inspect "$root/cl3/meters/meter.cl" --keys
head -c 69 "$root/cl3/presence-31-staged.cl" | "$PY" -S -m tools.enclosure prefix -
head -c 75 "$root/cl3/implicit-whole.cl" | "$PY" -S -m tools.enclosure prefix -
```

The first prefix has two committed levels and asks for a count from
zero to four. The second prefix has already selected three occupied
sections. It skips the singleton root count, so the next question is
the site count for section 1 with choices `01` and `02`.

For source bytes, omit `--core` to build the JPEG adapter too.
Sampled-field analysis and synthesis use the existing tensor transforms.
All source-specific parsing, synthesis and span definitions stay outside
the common writer. The CLI accepts `encode KIND SOURCE OUTPUT` with
`--disclosure staged` or `--disclosure whole` and the source parameters.
`decode INPUT OUTPUT` applies the corresponding inverse.

```python
from src.data.header import (
    Assembly, ReleaseReader, ReleaseWriter, analyze_file, detokenize,
    file_prefix, file_reader, serialize, tokenize,
)

wire = tokenize(jpeg_bytes, "jpeg")
original = detokenize(wire).render()
pcm_wire = tokenize(raw_pcm, "pcm", bits=16, channels=2, rate=48000)
restored_pcm = detokenize(pcm_wire).render()
ir_wire = tokenize(assembly_dump, "llvm-ir", spans=declared_spans)
same_dump = detokenize(ir_wire).render()

doc = analyze_file(jpeg_bytes, "jpeg")
tx = doc.encode()
first = tx.stages[0]
rx = file_reader().read(tx.wire[:first.support_end])
occupied = rx.runs(first.first)
pending = rx.question, rx.next_bytes
rx.read(tx.wire[first.support_end:first.end])
outer = file_prefix(rx)
recovered = rx.read(tx.wire[first.end:]).complete()
replayed = serialize(recovered)
```

`decode_tokens` returns the declared description. The exact wire inverse
re-encodes that description. Rendering a projection and independently
analyzing its samples can yield new coefficients. A span source supplies
its ordered semantic partitions at parse time. `--spans FILE` on encode
selects a tagged physical permutation inverse. The receiver needs no
range table. Use `--spans` on decode for older untagged records. See the
[MP4 sample ranges](../cmux-assets/main/closure-atlas/bytes/01/track/spans.tsv)
and [LLVM ranges](../cmux-assets/main/closure-atlas/bytes/llvm/spans.tsv).

A release transports only the new interval. This example publishes the
same chart by joint level. A transport fragment can end at any digit.

```python
writer, receiver, assembly = ReleaseWriter(), ReleaseReader(), Assembly()
for stage in tx.stages:
    part = doc.interval(b"photo", stage.first, stage.stop)
    chunk = writer.publish(part).wire
    received, = receiver.read(chunk)
    visible = assembly.publish(received)
list(receiver.read(writer.finish().wire))
```

[Validation cases, proof scope and replay commands](../reports/2026-12-21-cl3.md)

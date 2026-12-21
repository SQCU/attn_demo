# Historical file tokenization at `4d96daa1`

**Archived.** The [current byte format](metadata-file-tokenizer.md) supersedes
this grammar. Use `4d96daa1` to read the old files, commands and rate
measurements. Names referring to the reader below are historical.

21 December 2026 · [User request](metadata-access-SPEC.md#q20--concrete-tokenization) · [Review checklist](metadata-canonicalization-checklist.md) · [Contemporaneous measurements](../reports/2026-12-21-canonical-frontiers.md)

Take a billion ordered sites. Supply just `(0,+3), (1,−1), (5,−2), (6,+1)`.
The complete body has six tokens. One opens the only occupied section. Four
each settle an address **and** a value. One closes the untouched suffix.
The decoder can return the original four pairs in order without allocating
the other 999,999,996 sites.

This is the [receiver-equivalence criterion](metadata-access-relations.md#the-receivers-equivalence)
applied twice. The receiver asks which inherited **metadata** fields change.
Those answers determine the geometry and the legal choices for **values**.
In both traversals, an unvisited region has no private representation in the
sequence. A seal is a decision about the remaining region. Silence on an
open transport makes no such decision.

The [joint refinement viewer](../cmux-assets/main/closure-atlas/frontiers/index.html)
shows ten films and ten JPEGs, the original cuts, spatial and temporal
selections, bytecode, and Engram addresses. The [earlier ordering
measurements](../reports/2026-12-21-token-order.md) record the superseded
grammar at `f5266903`. Use that revision to read its tapes.

## One declaration and one order

[The file grammar](../src/data/enclosure_files.py) resolves the declared
geometry on each side of the same reader. A source supplies `Product`
records. The [shared traversal](../src/data/enclosure_order.py) and
[its native cursor](../src/data/enclosure_order.h) own the order, rank,
inverse rank, acquisition strips, cuts and interval requests. The input to
a strip has the type `(*support, component, channel)`. Time support
coordinates lead the support tuple. An image has no temporal axis. A
motion row has four support coordinates even when it has only one
component and one channel.

For one release and product $p$, let $B_p(d)$ be the product of the axes'
declared prefixes at depth $d$, intersected with its actual domain. Start
with $B_p(-1)=\varnothing$. Emit the occupied entries of

$$
 B_p(d)\setminus B_p(d-1)
$$

in stable root order within stage $d$. Within each difference use the
[existing generalized Morton schedule](../src/data/finite_schedule.py),
then explicit component and channel. For a cursor box $R$, its population
is the number of lanes times $|R\cap B_p(d)|-|R\cap B_p(d-1)|$, with the
subtraction performed before multiplication. Advancing past the left
child adds its population. Inverse rank makes the same split by comparing
with that count. No Morton code per leaf is needed.

The stage of an address is the maximum of its axis entry depths.
Consequently replacing every coordinate newly admitted at $d$ by its
declared parent leaves only coordinates already available by $d-1$.
This is an ancestry relation over **addresses**. An inherited parent can
be absent from the wire. A declared operand can be fixed, e.g. a JPEG
block location. A program fork can activate ports dynamically.

Only publishing another release advances the availability key. A buffer
already available to the producer is one release by default. Neither a
transform window, an output clock, an acquisition strip nor a transport
fragment advances it. A live source may require many releases. Their
coarse passes cover the material available to that release.

## Use the reader

The [public header](../src/data/header.py) exposes the three distinct maps.
`analyze_file` produces a finite `Description`. Its `encode` method yields
token IDs, packed wire bytes and publication cuts. `decode_tokens` recovers
the description. `render` applies the source inverse. `tokenize` and
`detokenize` compose these operations for a complete file.

```python
from src.data.header import (
    Beam, analyze_file, decode_tokens, detokenize, file_prefix, file_reader,
    restrict_file, tokenize, video_fields,
)

ids = tokenize(jpeg_bytes, "jpeg")
original_jpeg = detokenize(ids)
doc = decode_tokens(ids)
same_ids = doc.encode().tokens

pcm = analyze_file(raw_s16le, "pcm", channels=2, bits=16, rate=48000)
sent = pcm.encode()
depth, cut = next(pcm.plan.cuts(pcm.payload, sent.cuts))
receiver = file_reader().read(sent.wire[:cut.octets])
view = file_prefix(receiver)
coarse_pcm = view.baseline().render()
full_pcm = receiver.consume(sent.tokens[cut.ids:]).complete().render()
```

`plan.cuts` gives **joint** boundaries. `sent.cuts` also contains boundaries
between roots at the same depth. When a stage changes nothing the joint
cut may repeat the earlier byte offset. Silence alone does not certify an
empty next stage. The receiver can render the inherited view without
closing the stream. `doc.select(through=d)` makes that projection an
independently sealable description.

An unfinished reader retains the grammar continuation, the unresolved
rank interval and any high bits already received. `legal()` intersects
the current digit domain with those bits. `push(id)` accepts one generated
digit. `complete()` requires the end of the document. `file_prefix` exposes
only published sections. Calling `baseline` explicitly supplies inherited
detail for a preview and leaves the receiver untouched.

Use `file_reader(retain=False)` for a pure inverse. It counts the consumed
digits and packed octets without keeping either sequence. The partial
digit, publication cuts, decoded fields and sparse entries remain available.
`decode_tokens`, `detokenize` and `ReleaseReader` use that mode. The default
standalone reader keeps both spellings for prefix inspection.

### Live lookup without the tape

For every traced commitment the cursor remembers the three most recent
actual IDs in one word. This includes any metadata and routes that really
occurred. An unfinished digit is absent until it commits. The register
passes across a release boundary without injecting another start. A
sampled last entry can be reported at its section seal, but its saved
suffix ends at the value. The same rule handles a committed instruction.

```python
from src.data.header import ReleaseReader, engram_keys

stream = ReleaseReader(trace=None)
record = stream.current
for fragment in byte_fragments:
    for doc in stream.read(fragment):
        for event, key in engram_keys(record, drain=True):
            observe(event.stop, key.serial, key.enclosure, key.mixed)
        display(doc)
        record = stream.current
    if record is not None:
        for event, key in engram_keys(record, drain=True):
            observe(event.stop, key.serial, key.enclosure, key.mixed)
```

Here `trace=None` observes all commitments. Feed bounded fragments and
drain between them. `trace=0` disables tracing. `trace=1, trace_last=True`
samples the first and last event per section. The trace is bounded by the
unconsumed observations. The inverse still holds the decoded sparse data.
`event.stop` counts local digits including a virtual start. Add the count
of actual preceding predicted IDs for a stream position. The key is usable
for predictions after the commitment. In online prediction, drain before
requesting the next ID. The [live records](../cmux-assets/main/closure-atlas/frontiers/operands/live.tsv)
compare actual byte feeds with separate ID feeds.

## The decision made by a token

The [OCaml derivation](metadata-bidirectional-ocaml.md#one-interpreter)
uses `Ask`, `Cut` and a continuation. The [outer program](../src/data/enclosure.py)
poses typed questions. A [native cursor](../src/data/enclosure_cursor.h)
executes the same rank partition in both directions. The
[repeated traversal](../src/data/enclosure_changes.h) runs in C++ with
the interpreter lock released. The writer supplies the source to the
current question. The reader receives its answer from successive digits.
Only the resulting public answer can select the following question.

At a cursor $i$ with $N$ sites left and $w$ nondefault alternatives per site,
the [elementary rank](metadata-live-demonstration.md#one-sparse-operation-for-both-passes)
of site $j$, alternative $a$, is

$$r=1+(j-i)w+a.$$

Rank zero seals the suffix. After a site, advance to $j+1$. At the end,
there is no trailing seal. When a parent has already promised a nonempty
section, the first choice excludes the seal and the offset 1 disappears.
A singleton runs its continuation without a token. An empty required domain
is inconsistent. An irrelevant question never runs.

For a direct choice that fits in 256 alternatives the rank above is the
digit. For a larger product, put $g=\min(N,16)$ and $v=\min(w,15)$.
The first digit is

$$
\mathbf 1_{\rm optional}+\min(j-i,g-1)v+\min(a,v-1).
$$

The last class in each direction is an interval. Refine the gap first
and the alternative second when those intervals have more than one member.
Up to 256 possibilities take one digit. For a wider tail of size $m$,
send the class $k=\lfloor\log_2(x+1)\rfloor$ of the local offset $x$,
then its offset inside $[2^k-1,\min(2^{k+1}-1,m))$. Large remaining
intervals use the [balanced split](metadata-streaming-tokenization.md#one-tree-two-spellings).
These choices spend at most 241 first-digit alternatives on the larger
product. The thresholds are a spelling choice. The underlying ordered
relation does not require them.

Signed alternatives proceed $+1,-1,+2,-2,\ldots$ while both signs are
available, then continue with the remaining sign. The first four entries
in the example above fit the small classes. Their actual body is

| Token | What became known |
|---:|---|
| 513 | The sole section opens. Its first entry is required. |
| 772 | Gap 0 and alternative 4 commit site 0 to +3. |
| 770 | Gap 0 and alternative 1 commit site 1 to −1. |
| 817 | Gap 3 and alternative 3 commit site 5 to −2. |
| 769 | Gap 0 and alternative 0 commit site 6 to +1. |
| 768 | The rest inherits zero. |

The same traversal chooses changed header fields, their changed byte
positions and modular byte differences. Fixed lengths require no question.
A changed field of unchanged length must have at least one changed byte.
A length change alone can distinguish the new field. A byte can be explicitly
changed **to** zero. The [`41 e0` example](metadata-bidirectional-ocaml.md#one-metadata-choice-changes-the-value-domain)
also shows a required measured value of zero and a forced metadata value
of one. The former costs an occurrence and the latter costs none.

For $K$ occupied entries in a section there are at most $K+1$ primary
questions, plus refinements of the selected intervals. The same bound holds
for changed fields and edits inside changed fields. A sorted pair source
needs $O(K)$ entries and a constant-size cursor per active scope. This
excludes the requested output and the cost of analyzing a real sampled
source. Reading a raw movie necessarily visits its pixels. JPEG parsing
also uses the library's block arrays. Neither path builds a token-length
array of absent coefficients or a pairwise attention mask.

## What is recovered

| Input kind | Public interpretation and inverse |
|---|---|
| `coefficients` | Sorted pairs `<Qq` of unsigned site and signed nonzero value, little endian. Give `sites`, `positive` and `negative`. The latter two default to 127 and 128. |
| `text` | Literal bytes after the length. A string is encoded as UTF-8 without normalization. NUL and arbitrary byte sequences survive. The inverse returns bytes. |
| `bytes` | A byte field inheriting zero. Nonzero signed byte differences identify their own positions. |
| `stack` | A byte history with a declared stride. Each lane inherits its last value. XOR changes invert by a prefix XOR within the lane. |
| `in01`, `ex01` | The [guest bytecode](../src/data/live_guest/wire.py) with implicit paths or explicit PCs. A fork opens only the indicated ports. The frontier fixes the operand addresses. The explicit form preserves the physical permutation through a final metadata difference from frontier order. These formats describe the guest within the LLVM experiment. |
| `pc01` | A timed instruction journal with its IN01 guest. Each operand has the finite alphabet of the interpreter. The declared trigger graph orders the ten base operands, five dependent operands and the last dependent operand. |
| `image` | A single row-major unsigned byte image with explicit width, height and lanes. It has no frame clock and no audio layout. |
| `chp` | An eight-bit CHP1 parameter chart without residual quantization, with `temporal_rank` and `presentation_law`. Frozen slots receive high then low nibbles. The inverse is the finite description. |
| `jpeg` | Actual quantized DCT coefficients, component geometry, marker fields and reconstruction exceptions. The default observation is the JPEG file itself. |
| `pcm`, `wav` | Unsigned 8-bit or signed little-endian 16-, 24- or 32-bit interleaved integer samples. RIFF WAVE preserves ancillary chunks, padding and format fields. |
| `video` | An interval of uncompressed, row-major 8-bit image lanes followed by optional interleaved integer PCM. Width, height, lane count, frame count, rational frame rate and audio layout are explicit or inherited. `video_fields` returns the two byte strings separately. |

For a byte history with stride $s$, the first snapshot inherits zero.
Each subsequent byte at $j$ inherits the reconstructed byte at $j-s$.
Only a nonzero XOR creates an occurrence. Snapshot and byte are separate
coordinates. A short final snapshot contributes only its actual byte range.
The same inverse ranks recover sparse source offsets, then one forward pass
reads the sparse entries and the output already written.
The [native guest observation](../tools/enclosure_history.py) records the
activations and returned register at the interpreter's return boundary.
Each release starts its own history. Only the last public header crosses
the boundary between releases.

A standalone record starts with the existing input-only start token.
The first predicted ID distinguishes a standalone kind (`480 + kind`)
from a release (`496 + choice`, where zero closes the stream). The
corresponding first packed octet is `0xE0 + kind` or `0xF0 + choice`.
This prevents silent interpretation of the old, untagged order.
The 1,024 predicted IDs cover literal bytes, layout digits, routes and
value-bearing choices. Token storage on the M6 hosts uses little-endian
uint16. A wire digit costs $\lceil\log_2 q\rceil$ bits for $q$ legal
alternatives. Cuts align with zero padding. Padding never answers a
question. Counts of IDs, packed bytes and logical decisions are different
measurements.

### JPEG

The [adapter](../src/data/jpeg_fields.cc) uses the
[Brunsli JPEGData interface](https://github.com/google/brunsli/blob/c18b9625ef045b0b89ebb4439ae2339e2160df71/c/include/brunsli/jpeg_data.h).
A [small reader change](../src/data/jpeg_markers.patch) records only the
header portion of each start-of-scan marker. On synthesis it parses the
headers into a fresh structure with empty coefficient arrays. The decoder
fills these from decoded ordinals and calls the
[JPEG writer](https://github.com/google/brunsli/blob/c18b9625ef045b0b89ebb4439ae2339e2160df71/c/include/brunsli/jpeg_data_writer.h).
There is no saved entropy scan, compressed fallback, source filename,
generator seed or retrieval key in the description.

The [public defaults](../src/data/jpeg_defaults.py) come from
[standard Q75, 4:2:0 settings](../tools/jpeg_defaults.py) with both
dimensions erased. Marker type and occurrence choose a prior, so inserting
a comment leaves unrelated tables in scope. The order, marker bodies,
nonstandard pad bits, reset points, extra zero runs, inter-marker bytes and
trailing data are recoverable. An unfamiliar metadata payload can be costly.

The [DCT layout](../src/data/enclosure_media.py) visits the nested low
frequency squares of side 1, 2, 4 and 8 over **all** component blocks.
Each stage covers only the newly admitted orientations. Spatial block
positions use the [rectangular product schedule](../src/data/finite_schedule.py).
A cut removes high-frequency refinements throughout the image. This
ordering uses frequency extent within a block. It makes no claim that the
physical support of a JPEG basis function shrinks as frequency increases.

### Integer sound and full image motion

A [single time analysis](../src/data/enclosure_temporal.py) handles the
[image coefficient trajectories](../src/data/enclosure_video.py) and
[PCM](../src/data/enclosure_pcm.py). For $N>0$ time samples the chosen
local span and window count are

$$
B=\min(N,256,2^{\lceil\log_2(N)/2\rceil}),\qquad
W=\lceil N/B\rceil.
$$

This choice roughly balances window and frequency depths before the
local FFT ceiling. It is a design choice, with no claim of rate optimality.
Within each window use the declared unitary chirp-modulated transform at
the actual length. Motion uses rate 1 and sound uses rate 1/2 in the
[finite analysis convention](../src/data/finite_axes.py). Admit signed
bins $0,-1,+1,-2,+2,\ldots$ in widths $1,3,7,15,\ldots$ capped by the
domain. A lone Nyquist bin of an even transform has no positive partner.
For each available bin, apply the orthogonal Haar folds across windows.
A pair of subtrees of sizes $l,r$ uses weights
$\sqrt{l/(l+r)},\sqrt{r/(l+r)}$. A carried odd child has no invented sibling.
If the last window is short, only the ranks that it supplies enter the
longer time tree. The two rectangles have exactly $N$ temporal locations
in total.

A still is the separable, unpadded spatial Haar analysis of the samples
centered at 128. For motion, analyze that **same spatial row** across
time. In each window let $C=FDx$, $g=FD\mathbf1$ and
$a=\Re C_0/\Re g_0$. The residual $b=C-ga$ has $\Re b_0=0$. Use that
real pivot to hold $a$ during the across-window fold. Store its smooth
root divided by $\sqrt W$ as the appearance. Its contrasts, the imaginary
pivot and all other quadratures belong to motion. The domain contains
one appearance and $2N-1$ possible motion scalars per spatial row and
channel when $N>1$. Window and frequency ranks participate in refinement.
Only the real/imaginary part and channel are lanes. A still, a one-frame
movie and a sequence of identical frames need no motion values.

For $s$ the smallest power of two strictly above $\sqrt{2BW}$, the
integer scales are $s$ for sound, 16 for appearance and $16s$ for
motion. A real output of the unitary time inverse has absolute row
sum at most $\sqrt{2BW}$ on the quadratures, by Cauchy–Schwarz.
Rounding the sound coefficients therefore costs less than half a sample
unit in exact arithmetic. For motion allow another $\sqrt W$ for the
real pivot contrasts. The normalized appearance contributes its own
rounding error. The spatial inverse in one dimension has row sum at
most $1+\sqrt2$ by $L'=(L+1)/\sqrt2$, with carried tails unchanged.
With $B\ge2$, the two-dimensional sample error is bounded by

$$
 \frac{6}{32}\left(1+\frac{\sqrt{2BW}+\sqrt W}{s}\right)
 < \frac{6}{32}(1+1+1/2) < 1/2.
$$

For the still only the first term applies. This bound concerns a complete
observation and exact arithmetic. The [actual replay](../reports/2026-12-21-canonical-frontiers.md)
compares bytes including floating-point computation. A prefix can have
large error. Integer sampling and subsequent analysis can identify a
different continuous trajectory.

### Frozen chirplet tables

For the [already fitted case](metadata-live-demonstration.md#when-only-the-media-arrive)
a scalar $q$ belongs to an ordered slot in a public chart. The same plan
uses two precision coordinates. The first contributes $q\gg4$, the
second $q\bmod16$, each relative to zero. A low nibble may occur even
when the high nibble was omitted. A partial reconstruction uses
$16\lfloor q/16\rfloor$. The slot count, presentation, physical extents
and chart bounds are recoverable from the sparse prologue. The fitted
atoms can overlap physically. The nesting here concerns parameter
intervals in fixed slots. The empirical cost can exceed that of an
unsplit scalar. The [64-record comparison](../cmux-assets/main/closure-atlas/frontiers/parameters/parameters.tsv)
uses the immutable September files.

## Selective precision, arrivals and limits

```python
from src.data.header import Beam, ReleaseReader, ReleaseWriter, restrict_file

beam = Beam(rectangles=((65,103,97,150),), sound=((1100,2150),))
selected = restrict_file(video, beam, base=0)
coarse_elsewhere = selected.encode()
images, sound = video_fields(decode_tokens(coarse_elsewhere.tokens))

tx, rx = ReleaseWriter(), ReleaseReader()
for doc in available_documents:
    publication = tx.publish(doc)
    for received in rx.read(publication.wire):
        display(received)
list(rx.read(tx.finish().wire))
```

`restrict_file` retains all levels through `base`, every intersecting
spatial ancestor and every contributing time quadrature. `motion=((53,91),)`
keeps the supports needed by those frames, including the appearance. A
six-coordinate request adds a spatial rectangle. `sound` retains the
intersecting window ancestors and local bins. `slots` keeps the selected
parameter slots. `snapshots` preserves the inherited byte history needed
at specific debugger observations. Outside
the union it omits detail or clears `drop` low magnitude bits. The
projected description uses the ordinary writer. No beam bitmap is sent.
A JPEG projection can require symbols absent from a customized Huffman
table. The file inverse is guaranteed only for representable descriptions.
In particular, reproducing an input JPEG differs from promising that every
altered coefficient set can be emitted with that file's original tables.
Use `jpeg_preview(doc)` for an edited display scan with fresh Huffman
tables over the selected DCT coefficients.

`ReleaseWriter` keeps the last decoded header as public context. Each
release has its own finite transform support. `ReleaseReader` accepts
wire fragments or token chunks. The stream has a single start and a
separate final choice to close the horizon. The receiver waits when no
new bytes are present. Chunking a fixed spelling preserves its digits.
Changing when source material becomes available may change the basis,
the sparse supports and the token cost.

For a fixed grammar and prior, each decision partitions its possibilities
into disjoint nonempty intervals. A complete alternative has one path.
Applying it once removes that site and all preceding defaults. By induction
a valid completion re-encodes with the supplied token prefix intact.
This is a property of the finite description. File-format constraints
still apply to generated metadata, and an arbitrary generated complex
spectrum can lie outside the image of analysis of an integer signal.
Consequently the round trip through rendered samples has a narrower
domain. The implementation covers the JPEG forms accepted by its pinned
reader, single-data-chunk integer WAVE and the explicit layouts above.
It supplies no learned prior, likelihood, model output or policy score.

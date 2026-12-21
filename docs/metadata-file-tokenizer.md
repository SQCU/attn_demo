# Sparse file tokenization and its inverse

21 December 2026 · [User request](metadata-access-SPEC.md#q20--concrete-tokenization) · [Worked measurements](../reports/2026-12-21-enclosure-files.md)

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

The [closure atlas](../cmux-assets/main/closure-atlas/index.html) shows
ten examples with published IDs, video, sound, JPEG refinement cuts and
selected spatial supports. The [measurement note](../reports/2026-12-21-closure-atlas.md)
follows a single motion ID into a 2 × 2 support.
The [ordering analysis](../reports/2026-12-21-token-order.md) measures
how much of each ID stream survives edits. It also shows why the current
video schedule has no independent temporal refinement cut.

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
cut = sent.cuts[1]
receiver = file_reader().read(sent.wire[:cut.octets])
view = file_prefix(receiver)
coarse_pcm = view.baseline().render()
full_pcm = receiver.consume(sent.tokens[cut.ids:]).complete().render()
```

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
| `jpeg` | Actual quantized DCT coefficients, component geometry, marker fields and reconstruction exceptions. The default observation is the JPEG file itself. |
| `pcm`, `wav` | Unsigned 8-bit or signed little-endian 16-, 24- or 32-bit interleaved integer samples. RIFF WAVE preserves ancillary chunks, padding and format fields. |
| `video` | An interval of uncompressed, row-major 8-bit image lanes followed by optional interleaved integer PCM. Width, height, lane count, frame count, rational frame rate and audio layout are explicit or inherited. `video_fields` returns the two byte strings separately. |

For a byte history with stride $s$, the first snapshot inherits zero.
Each subsequent byte at $j$ inherits the reconstructed byte at $j-s$.
Only a nonzero XOR creates an occurrence. During synthesis one forward
pass reads the sparse entries and the output already written. Apart from
the requested byte array and the entries, that pass needs constant space.
The [native guest observation](../tools/enclosure_history.py) records the
activations and returned register at the interpreter's return boundary.
Each release starts its own history. Only the last public header crosses
the boundary between releases.

A standalone record starts with the existing input-only start token.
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

[PCM analysis](../src/data/enclosure_pcm.py) applies the existing unitary
temporal transform to blocks of at most 256 sample frames with the actual
final length. The chirp rate is the shared half-cycle rate. A real or
imaginary component is rounded after multiplication by 32. At one
reconstructed sample, Cauchy–Schwarz bounds the error by
$\sqrt{2n}/64 \le 0.354$ sample units in exact arithmetic. Rounding at
synthesis recovers the integer. The frequency order is $0,-1,+1,-2,+2,\ldots$
across blocks and channels. A longer input need not have more occupied
coefficients, and real broadband audio can occupy nearly every lane.

[Video analysis](../src/data/enclosure_video.py) centers physical image
lanes at 128 and applies the real separable Haar transform at the actual
height and width. An unpaired sample carries through a fold. For every
spatial row, the [same temporal decomposition](../src/data/field_volume.py)
uses $C=FDHx$, $g=FD\mathbf1$, $a=\Re C[0]/\Re g[0]$ and $b=C-ga$.
The zero frequency here is the shifted pivot. The real pivot of $b$ is
forced to zero. The motion section has $2T-1$ possible quadrature lanes
per channel at the **same spatial locations** as the appearance section.
For one frame motion is entirely implied. A constant interval needs a
single spatial analysis and no motion values.

For the full inverse the one-axis absolute row sum of inverse Haar is
bounded by $1+\sqrt2$ by the recursion $L'=(L+1)/\sqrt2$ with untouched
tails. The two-axis bound is below 6. For rounding scale $S$, the pointwise
error is at most $6(1+\sqrt{2T-1})/(2S)$ including the appearance term.
The implementation chooses a power of two above that requirement and
omits the motion term for a still. This explains the precision choice.
The stated bounds describe the mathematical transforms. The
[measurements](../reports/2026-12-21-enclosure-files.md) compare actual
reconstructed bytes, including floating-point effects.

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
spatial ancestor and every contributing time quadrature. A requested
sound interval retains complete intersecting transform blocks. Outside
the union it omits detail or clears `drop` low magnitude bits. The
projected description uses the ordinary writer. No beam bitmap is sent.
A JPEG projection can require symbols absent from a customized Huffman
table. The file inverse is guaranteed only for representable descriptions.
In particular, reproducing an input JPEG differs from promising that every
altered coefficient set can be emitted with that file's original tables.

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

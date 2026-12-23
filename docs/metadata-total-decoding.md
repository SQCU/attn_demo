# Total CCC detokenization

[Q49 and Q50](metadata-access-SPEC.md#q49--should-any-sequence-be-fatal-to-detokenization) ·
[Five-site body](metadata-file-tokenizer.md#a-five-byte-llvm-span) ·
[Unary reductions](metadata-virtual-insertion.md#read-the-reductions-in-both-directions)

**Specification, 22 December 2026.** [Implementation](../src/data/ccc_tokenizer.h) ·
[End-to-end results](../reports/2026-12-22-ccc-total.md)

Let $V=\{0,\ldots,255\}$. The input to `tokenize` is an untyped byte
string with its supplied closure description. The default description
is one byte field, or no products for the empty source. The output
is a CL3 byte string. The inverse takes those bytes alone.

$
D:V^*\longrightarrow \mathrm{StructuredObservations}
$

`detokenize` returns the recovered data and surviving closure information
for every finite byte string, including the empty string and prefixes.
The observation keeps physical output separate from literal replay.
For ordinary bytes and declared spans, `outer` exposes the untyped bytes
and half-open closure ranges. Bytes outside surviving ranges are literal.
For coefficient sources the observation holds the chart and sparse rows.
The caller can request synthesis of the corresponding file separately.

## What a boundary can authorize

A closure is a relation between *these* address bytes and *these* value
bytes under the already disclosed declaration. Knowledge of a field's
extent, knowledge of a value's address and permission to use the value
are separable. The wire can contain a pointer even when that pointer
has no referent. Reading it never grants permission to dereference it.

This is the application of unary logic to the questions in the
[bidirectional reader](metadata-bidirectional-ocaml.md). It acts on
the uses of a distinction. It cannot erase the occurrence of an input.

| Situation | What survives |
|---|---|
| Inheritance or a forced answer | The outer binding entails the use. Emit no repeated interior term. |
| Established absence | The relevant support closes empty. Descendants ask no questions and cost no zero rows or filler IDs. |
| An admitted value of zero | An observation at an occupied address when the section admits it. |
| An unanswered question | A live continuation. A pause, including a pause inside a digit sequence, leaves the binding open. |
| A failed local claim | Its literal input survives. Withdraw the use for which a premise failed. Lift the unbound material to the enclosing context. |
| A different spelling of admitted bytes | The same byte interpretation can have a different action history. Preserve that history. |

In particular the last two cases prove no absence. A missing binding
does not inherit the semantics of a successfully closed empty subtree.
A serial observer can read the literal action. An enclosure observer
can use only established bindings. A consumer that executes bytecode or
reconstructs a file decides separately whether it has a suitable object.

## Read and unenclose

1. Keep an exact tape and expose its expansion. Advance the existing
   declaration, support and payload questions in their usual order.
   Run forced consequences before asking for another digit. A fragment
   boundary supplies no answer.
2. For a supported address retain the binding. For a failed address
   retain the literal pointer, its origin and independently delimited
   payload, if any. Do no write. In particular, neither clipping nor
   wrapping the address is allowed. A failed value loses only that
   value's interpretation when its end is determined.
3. An impossible digit ends that attempted question immediately. Lift
   its literal term one enclosure. No future byte extends the failed
   digit or satisfies a debt invented from it. A parent skips uses
   whose premises the child failed to establish. Its next independent
   question gets the **next** input. If this too is incompatible, apply
   the same rule again. Never try the same byte at successively shallower
   depths. At the exterior concatenate literals. No search for a
   signature, replacement length, candidate tree or intended address
   is permitted.
4. Independently supplied frames start fresh. Preserve earlier releases
   and facts whose premises remain established. A closed stream can
   have a literal tail. A genuine live prefix stays resumable. In every
   case replay includes all bytes through the end of the supplied tape.

The scope of a failed claim ends where an enclosing rule can proceed
without it. If no such rule survives, the failed claim has **zero**
authority over subsequent bytes. Returning those bytes as a literal
span takes no claim about their type. A declaration alone never funds
allocation or iteration over an arbitrary alleged extent. Represent
an unsupported expansion literally and keep the original input.

Count these steps at the CCC question that failed. A question can
span multiple bytes. The caller can split the input after any byte
without supplying an enclosure boundary.

For example, withdrawing a site count leaves no payload to ask for at
that section. A sibling already named by its parent can still ask for
its own count. A failed declaration leaves no body. The surrounding
stream can still ask for its next publication tag using its last
committed environment. A failed tag discharges that stream. A literal
tail cannot start a new stream by accidentally spelling a signature.
This predicts shallow structure on uniform random input. It imposes
no distribution on bytes inside an already admitted document.

### One failed address

In the five-site body, the bytes in hexadecimal are

```text
03 00 01 02 | 35 14 05
         ^^
```

Three values are due. The first two have sites 0 and 1. Site 2 is a
separator. The last gap is relative to 3. The literal tuple
`(base 3, gap 02, payload 05)` survives. It licenses no write to site
5 or to either of sites 3 and 4. The next question starts at offset 7.
An input ending before `05` has an outstanding payload. The reader
never substitutes `00` or `01` for the gap. The sparse rows remain
`(0,35)` and `(1,14)`.

### Where an independent boundary matters

Two staged octet sections of extents five and four admit both of these
bodies. Bars and slashes are annotations outside the wire.

```text
03 00 01 01 | 35 02 01 / 01 01    | aa
03 02       | 01 01 35 / 02 01 01 | 01 aa
```

The change at offset 1 is legal. It forces the remaining support in
the first section of the second line. The next section now starts two
bytes earlier. There is no intrinsic section delimiter to recover by
guessing. A valid changed claim has its ordinary meaning. For an
impossible count, there may be no justified next section at all.
An external frame boundary can still delimit that literal region.

## The two inverses

For writer $E$, projection $P$ to a complete supported object and
literal replay $W$, require

$$
P(D(E(x)))=x,\qquad W(D(t))=t\quad(t\in V^*).
$$

The second equation replays the actual bytes. An optional dictionary
outside this interface can preserve its original spelling too. In the
[retied book](metadata-action-factorization.md#follow-three-physical-bytes)
`[518]` and `[128, 1]` expand to the same two bytes. Only the first is
the canonical spelling for that value section. Each must replay as
itself. Re-encoding the projected bytes can replace the second spelling
and therefore cannot implement replay. Strict canonical verification
remains a separate operation.

A sequence of fragments and their concatenation give the same
observation under the same framing and prior. A read of a shorter
prefix can leave outstanding questions. Additional bytes can settle
them without rewriting committed bindings. A literal suffix has no
unbounded continuation. Physical rendering, external syntax and
executable semantics have separate domains. No extra markers are added
to a canonical tape.


## Calling the byte pair

The C++ [header](../src/data/ccc_tokenizer.h) defines `tokenize` and
`detokenize` together. `outer_bytes(detokenize(wire))` requests a flat
byte source and its surviving closures. Python uses the same native
reader via [src.data.header](../src/data/header.py).

```python
from src.data.header import tokenize, detokenize, Detokenizer

wire = tokenize(b"A\x00B")
seen = detokenize(wire)
outer = seen.outer()
data, closures = outer.data, outer.closures
again = Detokenizer().feed(wire[:5]).feed(wire[5:]).finish()
```

`seen.replay()` returns the input. `seen.records` holds the surviving
declarations, sparse rows and lifted terms. `seen.pending` is the next
open question. A complete publication can still be followed by another
publication. `seen.project()` asks for a complete declared record.
`seen.render()` requests physical bytes. This explicit projection replaces
the earlier implicit file rendering by the Python `detokenize` call.

The reader starts with 64 MiB of declaration expansion credit by default,
configurable with `credit`. It accounts for header and chart expansion,
including inherited products and their levels. Overall process memory
also includes the supplied tape and observed rows. Exhausting the allowance lifts the affected
declaration. A sparse field’s site extent incurs no such expansion.
`outer(limit=...)` separately bounds dense byte output, defaulting to
64 MiB. It returns `None` for other bases or larger requests. A forced
value is represented by its support runs and a constant until an explicit
row projection asks to expand it.

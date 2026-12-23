# When a metadata byte has no local interpretation

[Q49](metadata-access-SPEC.md#q49--should-any-sequence-be-fatal-to-detokenization) ·
[Five-site example](metadata-file-tokenizer.md#a-five-byte-llvm-span) ·
[Unary reductions and residuals](metadata-virtual-insertion.md#read-the-reductions-in-both-directions)

**Proposed behavior, 22 December 2026.** Every finite string of CCC
bytes should have a readable result. Every sequence of IDs from the
agreed dictionary should have one too. The strict question “did the
canonical writer produce this?” can still have the answer no.

## Where the current reader stops

For in-vocabulary IDs, [word expansion](../src/data/ccc_codec.cc#L18-L23)
can concatenate their bytes. The [CL3 cursor](../src/data/enclosure_cursor.h#L201-L216)
can throw when an octet falls outside the current question's domain.
The [ID receiver](../src/data/ccc_codec.cc#L156-L188) also checks word
boundaries and, for longest-last value sections, canonical continuations.
At [close](../src/data/ccc_codec.cc#L212-L221) it checks that the writer
would produce the exact IDs it received. The [file CLI](../tools/closure_atlas/ccc_codec.cc#L144-L164)
catches exceptions and returns failure before writing a new decoded file
if parsing fails. A previously delivered [publication](../src/data/ccc_releases.h#L64-L92)
remains available to its recipient. These interfaces do not supply a
general partial interpretation of a damaged publication.

## Keep the term and discharge only the uses it settles

In the [OCaml dialogue](metadata-bidirectional-ocaml.md#a-question-determines-its-answer-type),
a successful answer to `Ask(slot, domain, k)` determines how to apply
`k`. A byte outside the domain gives no such answer. It still occurred.
Retain it at this question and apply the rules whose premises are known.
This is a proposed interpretation of Bricken's distinction between a
surviving form, an irrelevant use and an unbound input. It gives no
license to invent a binding, erase the enclosure or declare all of its
contents absent.

Consider a single five-site octet section in the literal byte grammar.
Change only the last gap of the example. Hexadecimal bytes follow.

```text
03 00 01 02 | 35 14 05
         ^^
```

The first three bytes settle three occupied positions, a run at sites
0 and 1, and a mandatory separator at site 2. The last gap has two
possible answers. Both take exactly one byte. The supplied `02` would
put the last value at site 5, outside the extent. The strict parse stops.

Under the explicit assumption that this gap alone was substituted,
forget just its proposed binding. The two legal interpretations are

| Gap | Reconstructed bytes |
|---|---|
| `00` | `35 14 00 05 00` |
| `01` | `35 14 00 00 05` |

The common result is stronger than an intact prefix. Sites 0 and 1
receive `35` and `14`, site 2 inherits zero, and exactly one of sites
3 and 4 receives `05` while the other inherits zero. The literal gap
`02` survives. Both alternatives put the next question at the same
byte offset. The reader can advance without choosing a replacement.
One interval and one outstanding placement suffice here. No array of
candidate files is needed.

The same distinction applies to downstream consumers. A serial Engram
can observe the actual `02`. A value count remains available. A key
requiring the precise address of `05` has no established address.
Omit just that lookup or use a coarser key whose arguments are known.
A transport pause before the gap leaves a pending question. An
inherited site requires no answer. The three situations differ.

## What the inverse should preserve

Let $E$ be the unchanged canonical writer, $R$ the proposed total
reader, $W$ literal replay of its result, and $P$ the projection to a
complete typed record when one exists. At a fixed declaration and prior,
require

$$
P(R(E(x)))=x,\qquad W(R(s))=s.
$$

The first law ranges over supported records. The second ranges over
every input string, in its original alphabet. Byte replay preserves
bytes. ID replay preserves the actual word boundaries. In a two-octet
section, `[518]` and `[128, 1]` expand to the same two bytes in the
[retied book](metadata-action-factorization.md#follow-three-physical-bytes).
Only the first spelling is canonical. The second can convey both
values without losing the fact that two actions were sampled.
Use references into the original tape or retain exceptional material
where reconstruction would otherwise lose it. A canonical stream owes
no new transmitted markers.

Requiring $E(P(R(s)))=s$ on **all** strings would force every string
to be in the image of $E$. In the gap example there are 256 possible
octets for two placements at a fixed boundary. Mapping all of them to
one of those placements and forgetting the original octet loses the
second inverse. A literal remainder preserves the distinction.

## Totality and locality are separate promises

* A read can always return committed facts, unresolved questions and
  literal material in its enclosing scope. Splitting input across reads
  must preserve that result. Forced omissions stay silent. An impossible
  address must never cause a write outside the declared domain.
* For a specified damage model, retain facts shared by every feasible
  interpretation. Require a nonempty set of interpretations before using
  this rule. A failed premise establishes no arbitrary facts. If none
  survive, retain the affected bytes and already independent observations.
  While the next field boundary is uncertain, consume new input as a
  literal span until the reader has enough evidence to resume. This
  always makes progress without guessing an extent or allocating its
  alleged contents.
* Resume a consumer when the surviving interpretations agree on the
  cursor and the state it will need. A corrupt count can change the end
  offset. A corrupt inherited header can affect a later closure even at
  a known offset. Guaranteed recovery after either needs enough
  independent framing and bindings to restart that consumer. Current
  CL3 has no universal restart guarantee at each closure.
* Completeness of an external JPEG or a runnable LLVM module is a
  separate property of the physical projection. A sparse view can
  survive without a usable external file.

The [earlier full binary decision tree](metadata-access-relations.md#two-ordinary-next-token-presentations)
shows how to make every next bit meaningful for a productive question.
For the gap, one bit suffices. Using the other seven bits for later
decisions changes the packing and has to respect disclosure cuts.
Completeness of the bit code alone guarantees neither completion at
every stopping point nor recovery of alignment after damage.

Two useful precedents illustrate different goals. [Roslyn's syntax
trees](https://learn.microsoft.com/en-us/dotnet/csharp/roslyn-sdk/work-with-syntax#errors)
retain source material through missing and skipped tokens.
[SELFIES](https://arxiv.org/abs/1905.13741) designs an alphabet whose
strings denote molecules under its rules. CCC can adopt lossless
interpretation of arbitrary input while preserving the distinction
between a useful partial observation and a valid external file.

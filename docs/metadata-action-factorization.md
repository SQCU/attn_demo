# From a sparse placement to a next-ID decision

[Question 44](metadata-access-SPEC.md#q44--what-data-flows-through-the-decision) ·
[Native run](../reports/2026-12-22-ccc-retie.md) ·
[Transition census](../cmux-assets/main/closure-atlas/ccc/retie/factor.tsv) ·
[Threshold comparison](../cmux-assets/main/closure-atlas/ccc/retie/threshold.tsv)

**For the retied 1,024-word book, the exact next-ID mask for an
unmarked CL3 value section is the intersection of two bitsets.**
One depends on the committed spelling. One depends on the value
grammar and remaining count. A known ID only needs its own entry.
No suffix samples, recursive search or scan over absent sites are
needed for this decision.

## Follow three physical bytes

Take the file `128 0 1` with the ordinary byte declaration. At this
source boundary a missing site inherits zero. The site relation is
`{0 ↦ 128, 2 ↦ 1}`. The following are the actual
[body IDs](../cmux-assets/main/closure-atlas/ccc/retie/witnesses.tsv).
The declaration itself is also on the tape.

| ID | How the cursor reads it | Result |
|---:|---|---|
| 2 | Number of occupied sites | Two of the three sites have values |
| 0 | Gap before the first run | Start at site 0 |
| 0 | Length of first run minus one | Site 0 alone. A separator follows. Only site 2 remains possible |
| 518 | Word `128 1` | Place 128 at site 0 and 1 at site 2 |

The two zeros are answers to placement questions. Neither stands for
the unoccupied site. The [placement reader](../src/data/enclosure_changes.h)
can keep two runs. It need not materialize the file until asked for
the physical inverse.

The writer sees the value string `128 1`. Its shortest-path counts at
byte boundaries are `0 1 1`. The last edge is the single word 518.
The receiver sees an ID at a time. With two outstanding values,
the first answer may be 518. If the first answer was instead the
atom 128, the remaining site admits the 255 nonzero atoms except
1 and 3. The two excluded pairs are words 518 and 781.

For this particular two-value declaration the mask after the first
atom `a` is `nonzero AND NOT pairs[a]` on the low 256 IDs. The
other 768 bits are zero. A row of `pairs` is 32 bytes. Using just the
previous atom for arbitrary longer fields would change the language.

For a three-site example, `128 1 168` has counts `0 1 1 2`. Two
final edges attain 2. Word 399 (`1 168`) is longer than atom 168, so
the IDs are `128 399`. A receiver considering 399 must check the
winner **at its end**. Checking the private byte boundary after its
first byte as if the actor had chosen atom 1 would wrongly discard 399.

## Three different operations

1. **Tokenize a sealed leaf.** The writer knows the actual bytes.
   [`Pieces::path`](../src/data/piece_engine.h) advances one byte end
   at a time, compares matching word widths up to 12 here, and records
   the winner. [`Trace::walk`](../src/data/piece_trace.h) walks only
   the selected path backwards. Control spans are literal. No word
   crosses a declared section.
2. **Receive or prefill a known ID.** The native
   [`Receiver`](../src/data/ccc_codec.cc#L156) binds
   [`Actions`](../src/data/piece_actions.h) to the CL3 value cursor.
   It advances the proposed word on a temporary spelling and digit
   state. Only success deposits the bytes on that same cursor and
   appends the ID. The caller need not construct a row of alternatives.
   The current longest-last `feed` visits IDs in order. The strict
   publication close separately re-encodes the received facts to
   compare all controls and IDs.
3. **Obtain choices for generation.** The receiver has no target
   suffix. [`value_choices`](../src/data/ccc_codec.cc#L121) exposes a
   vocabulary bitset. The caller can sample from it, then submit one
   ID through step 2. The observer deliberately tried every excluded
   ID on small domains. A normal caller has no reason to do that.

The general reference in [`piece_actions.h`](../src/data/piece_actions.h)
uses cached rows, easy completion witnesses and, for harder cases,
a finite graph with periodic sets of lengths. It never constructs a
suffix of length equal to the remaining site count. The following
factorization was evaluated alongside that reader. It leaves the
production implementation unchanged.

## The equivalent lookup

At a free value action, hold the following state.

| Name | Meaning |
|---|---|
| `q` | Class of the canonical spelling prefix within this leaf |
| `H` | Declared grammar, either nonzero octets or ranks in $[0,H]$ |
| `h` | Outstanding digit interval, initially the whole declared interval |
| `m` | Occupied values still to complete, including a partially written one |

The address cursor also knows which occupied site comes next, plus
any low digits already deposited for that site's actual scalar. Those
facts are needed to reconstruct data. The four quantities above
suffice for the **choice set**. A section changes the spelling problem.
A transport pause preserves it.

Compile the [longest-last recurrence](metadata-dictionary-actions.md#3-compile-the-count-recurrence)
into `next[q,i]`, the destination class after word `i` or a reject
state when the winning last edge is another ID. Equality of all future
spelling continuations permits the existing [state quotient](../src/data/piece_check.h).
For the digit side apply [`consume_word`](../src/data/piece_choices.h)
once per distinct grammar state and word. It returns invalid or
`(paid,h')`, the number of completed values and the next digit interval.
The parent of a forced quotient supplies that quotient implicitly.

Let `f[z]` be the smallest positive literal digit that can follow
a canonical word ending in continuation byte `z`. For this dictionary
it depends solely on `z`. Define the threshold for a valid word by

$$
\mathrm{need} =
\mathrm{paid} +
\begin{cases}
0 & \text{at a value boundary},\\
1 & \text{partway through a rank with }h'=[1,u],\ u\ge f[z],\\
2 & \text{partway through a rank with }h'=[1,u],\ u<f[z].
\end{cases}
$$

An invalid digit transition clears the corresponding fit bit for every
count. In ML-style pseudocode the complete decision is

```ocaml
let proposal q grammar h m id =
  match next.(q).(id), digit grammar h id with
  | Reject, _ | _, Invalid -> None
  | State q', Step (paid, h', need) ->
      if m < need then None else Some (q', h', m - paid)

let choices q grammar h m =
  bitwise_and spelling.(q) (fits grammar h (min m 12))
```

`spelling[q]` marks IDs with a destination. `fits` marks valid digit
steps whose threshold is at most its count argument. The reader
subtracts **paid**, never **need**. The extra budget is evidence that
some later answer is possible. It consumes no bytes. After acceptance
the existing sparse value cursor still deposits the expansion once.

## Why the threshold is sufficient and necessary

The following finite checks use the [actual word table](../cmux-assets/main/closure-atlas/ccc/mingram-last.ccv).
They are properties of this book.

* Every spelling state admits raw atom 7 and rank atom 0. Thus any
  number of fresh values can be supplied one at a time. A forced rank
  alphabet already requires zero value actions.
* For each last high byte `z`, look up the first missing pair
  `z y` for positive `y`. This gave `f=2` for 115 high bytes,
  `f=3` for seven and `f=4` for six. The observer separately computed
  the first accepted positive literal from every destination state.
  **All 224,981 legal high-ending edges** of the quotient agreed with
  that byte-indexed table, irrespective of prior spelling.
* From every class, word 399 (`1 168`) is available and its destination
  accepts atom 2. These facts are about the spelling automaton. The
  next paragraph checks the digit grammar.

A partial CL3 rank has a remaining quotient interval $[1,u]$ with
$u\ge2$. Smaller quotients have already been inferred. If $u\ge f[z]$,
one literal can finish the rank. If $u<f[z]$, then $u\le3$. With only
one outstanding value, the only possible suffixes are single terminals
$1,\ldots,u$. Each loses on spelling, so completion is impossible.

With one more value there is a witness. A partial rank implies the
original upper bound $H\ge256$. Word 399 finishes the pending rank
with 1 and starts the next with 168. Its low seven bits are 40.
The next quotient runs from 1 to $\lfloor(H-40)/128\rfloor$.
If forced, that second value is complete. Otherwise atom 2 is valid
and completes it. Arbitrary further values can use rank zero. This
constructs a completion for all larger counts. **No witness is
inserted into the data.**

For example, take $H=269$. Starting with atom 141 leaves a quotient
in $[1,2]$. With one value left, `141 1` and `141 2` would be single
words 393 and 489. With two left, `141 399` spells ranks 141 and 168.
The first action therefore costs zero completed values and requires
at least two outstanding ones. The [native rows](../cmux-assets/main/closure-atlas/ccc/retie/threshold.tsv)
show the change between one and two.

No word here exceeds 12 bytes. Every word ending in a high byte has
width at most two, so an unfinished final digit needs a threshold of
at most three. Complete words pay at most 12. This proves that capping
the **row index** at 12 is exact. Keep the actual `m` for updates.

## Size and scope

The [native census](../cmux-assets/main/closure-atlas/ccc/retie/factor.tsv)
compared 1,624,064 spelling edges from 1,586 states against 724 classes
and one reject state. It found zero disagreements in acceptance or
destination class. Ten bits identify a class. A 16-bit destination
table including the absorbing row has 1,484,800 bytes. A separate
allowed-ID bitset for each accepting class would occupy 92,672 bytes.
A set of twelve fit masks costs 1,536 bytes per digit state. These
are table dimensions, independent of file length.

The mask needs 16 independent 64-bit intersections, or eight 128-bit
intersections, after the two rows are available. The known-ID transition
needs two addressed entries and a comparison. This counts the admission
decision only. Physical parsing, constructing tables, emitting actual
values, sampling and checking an entire closed publication have their
own costs.

The [comparison](../tools/closure_atlas/ccc_retie.cc#L561) also visited
237 open prefix cases with 242,688 candidate IDs, from octets and ten
rank ceilings at lengths through $2^{48}$. Both the whole-row and
single-ID interfaces agreed on all candidates. The argument for
arbitrary lengths rests on the finite transition facts and the
completion construction above.

A different word table needs its own evidence. For the auxiliary
binary all-pairs book, a first literal works for odd outstanding counts
and fails for even counts. No monotone threshold can represent that
case. The general finite-state product remains applicable.

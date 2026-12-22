# Learning a declaration from bytes

21 December 2026, Pacific time · [Supplied report II](metadata-reports/inducing-enclosures.txt) · [Report I on residual spellings](metadata-pervasive-residual.md) · [CCC](ccc-tokenizer.md)

**Two byte positions can share a binding even when the substring between
them never repeats.** The second report proposes learning that relation
on an earlier buffer. Its output belongs at the source boundary. It can
be sent to a receiver, expanded and checked without knowing whether a
record is an image, a stack frame or anything else.

This note distinguishes the observations supplied in the report, a
conditional counting proof, an independent constructive bound and the
next implementation work. The current serializer continues to require
an explicit declaration. A source with an authoritative JPEG, MPEG,
LLVM or interpreter parser keeps that authority.

## What the report supplies

One GiB is $D=2^{21}$ records of $W=512$ bytes. In the shared-alphabet
case a record consists of 128 copies of $(R,G,B,A_i)$ with one triple
per record and a varying fourth coordinate. All values are in
$\{0,\ldots,127\}$. The learner saw only bytes, fit on one MiB, then
froze its map. The fixed swizzle applies the **same** permutation of
all 512 offsets to every record.

| Input in the supplied report | Repeated classes | Reported positions per 512 bytes | Reported inverse |
|---|---|---:|---|
| Original construction | Three of size 128 | 67.0003 | Exact |
| Shared alphabet | Three of size 128 | 67.0003 | Exact |
| Fixed random swizzle | Three of size 128 | 67.0003 | Exact |
| Independent bytes over 128 symbols | None | 256.0001 | Exact |

The reported structured cost includes 645 global positions. A literal
pair dictionary used all 16,384 pairs and the supplied median effective
enclosure count was 8,152.1. The source generator, map bytes, raw
ledgers, fitted alphabet, aggregation formula and seeds did not accompany
the text. These figures are **transcribed observations**. The repository's
[CCC evidence](../reports/2026-12-21-ccc.md) covers different inputs.
The table makes no claim of a local GiB reproduction or of measured
MinGram performance.

## Where induction enters

Use a declared fit prefix $P$, an origin and a public candidate set.
For width $w$ consider its $n_w=\lfloor |P|/w\rfloor$ complete rows.
The candidate equivalence relation is

$$
i\sim_w j\quad\Longleftrightarrow\quad
\forall\,0\le r<n_w,\quad P[rw+i]=P[rw+j].
$$

Start with one class. For each complete row refine the class of column
$i$ by the pair (previous class, current octet). Renumber in order of
first physical occurrence. By induction two columns remain together
exactly when their entire observed prefixes agree. Once every class
is a singleton, more rows cannot coalesce them. This computation needs
one row and $O(w)$ class state per candidate, plus an accessible fit
prefix or an external replay. It needs no dense equality mask or
separate reshaped copy. An alternative using fingerprints must refine
collisions by actual byte equality.

```text
fit(prefix, public widths, cost rule)
  for w in 1..2048 with at least one complete row
    refine equality classes on complete fit rows
    build the reconstruction map in first-occurrence order
    charge framing, map, representatives, exceptions and partial tail
    record the complete cost and the tie order
  compare against the identity representation
  freeze the selected descriptor before the evaluation suffix

parse(frozen descriptor, next available bytes)
  start each complete row with its representative values
  derive the sites constrained by those values
  report exception support and the residual values needed there
  preserve any terminal incomplete row in the declared tail convention
  supply an explicit chart and sparse rows to the shared writer
```

The representative of a class is its first physical site. An interior
site inherits that byte unless an exception changes it. A change to
zero is a live exception when the representative is nonzero. A source
adapter can represent the residual by XOR. It must supply the inverse
scatter map, row/tail convention, predictor scope and prerequisites.
A decoder needs only this versioned declaration and the emitted choices.
If a map is learned on a buffered prefix, either buffer that prefix
until the map is sent, or transmit it under an earlier public law.
Never retroactively change committed IDs or give a prefix reader a
map fitted on its future.

Width selection is an actual part of the claim. Multiples 1,024 and
2,048 can preserve the same equalities for separate underlying records.
A per-record flag may make an alias cheaper. On the first MiB a width
of 512 gives 2,048 rows with 131 representatives each. At one flag
plus pairs rounded up per row, that is 137,216 positions before the map.
Grouping two rows gives 1,024 rows with 262 representatives, costing
135,168. Whether 512 wins depends on the **actual** map costs, residual
packing, ties, origin and candidate law. A smallest primitive width can
be a separate objective if declared. Equality of columns alone does not
prove selection of that width. Retain the cost of each candidate.

## The four-byte counting argument

Assume the physical unswizzled stream consists of the records above.
The sharp numerical version requires that each ordered triple occurs
once. Record order can be arbitrary. Neither random order nor $D=128^3$
by itself guarantees distinctness. An IID draw with replacement has
collisions. The fourth bytes need no probabilistic assumption.

Take a byte BPE vocabulary built by $R$ binary concatenations beginning
with literal bytes. For each merge $u,v\mapsto uv$, a new length-four
substring has to cross that join. There are only three possibilities,
taking one, two or three bytes from the end of $u$. Consequently the
set of length-four substrings **internal to pieces** has size at most
$3R$. The argument applies even to unbounded piece lengths and to a
better segmentation than the training procedure uses. Count actual
merge rules, including discarded intermediates. For ordinary retained
byte merges $R\le V-256$.

Each internal four-byte window of an unswizzled record fixes its RGB
triple once its starting phase is given. Across phases the possibilities
are as follows.

| Observed four bytes | Recovered triple using zero-based window indices |
|---|---|
| $R,G,B,A_i$ | $0,1,2$ |
| $G,B,A_i,R$ | $3,0,1$ |
| $B,A_i,R,G$ | $2,3,0$ |
| $A_i,R,G,B$ | $1,2,3$ |

Thus at most $E=\min(D,12R)$ records can contain a fragment of length
at least four inside one piece. Cut the **continuous** tokenization
at every record boundary. This adds at most $D-1$ fragments, even when
one piece crosses many records. Each uncovered record needs at least
$\lceil512/3\rceil=171$ fragments. Each covered record still needs one.
For the original number of positions $T$,

$$
T+(D-1)\ \ge\ 171(D-E)+E,\qquad T\ \ge\ 170(D-E)+1.
$$

At $V=32{,}768$, $R\le32{,}512$, at most 97,536 four-byte windows can
occur inside pieces. At most 390,144 records are covered. This gives
**290,191,361 positions**, or **138.374023914** per record. If each
triple occurs at most $r$ times use $E\le\min(D,12Rr)$.
A genuinely different starting alphabet, arbitrary strings injected
directly, special tokens with expansion rules, or a larger hidden
merge grammar needs a revised count.

Two related bounds do not require a merge genealogy. For independently
segmented records the first four bytes of each long literal piece
cover at most four distinct triples. Taking the loose cap $4V$ gives
$171-170(4V/D)=160.375$ positions per record. For continuous encoding
with pieces at most 512 bytes long, a piece can intersect at most two
records. Its first or last four bytes see each long fragment. With
$8V$ covered records the bound is $170(1-8V/D)+1/D$, or at least
148.750. A flat arbitrary dictionary with **unbounded** width can put
an entire known corpus in one entry. A vocabulary count alone says
nothing about that dictionary's byte cost.

### A certificate when the simple phase argument fails

For any chosen window length $q>1$ count, for each distinct window $z$,
the number $d_z$ of **different records** containing it internally.
The number of records touched by any $R$-merge byte vocabulary through
such windows is bounded by the sum of the largest $(q-1)R$ such counts,
capped at $D$. This follows by the same join argument and a union bound.
Use this $E_q$ in

$$
T\ge \big(\lceil W/(q-1)\rceil-1\big)(D-E_q)+1.
$$

This works with repeated triples and arbitrary fixed swizzles. It may
be vacuous. A swizzle can create long monochannel runs, letting one
four-byte string occur in many different records. The width-512 binding
construction survives a common swizzle. The numerical 138.374 proof
does **not** automatically survive it. Estimating a lower bound can
use the auditor's record boundaries even when the learner is blind to
them. Keep the evidence channels separate.

## A complete upper bound with an explicit inverse

Here is an independent mathematical witness. It makes no assumptions
about the unprovided format behind the 645 positions. It also isolates
the **existence** of an economical declaration from the question of
whether a particular learner selects it.

Allow a global vocabulary budget of 32,768. Reserve the 256 literal
bytes and include all $128^2$ ordered pairs of the low alphabet.
The pair $(a,b)$ has ID $256+128a+b$. This uses 16,640 IDs, so the
same budget suffices. Context identifies when a literal is a flag or
a header digit. No fitted pair table has to be transmitted.

For this fixed family write one mode byte, two little-endian width
bytes, eight little-endian total-length bytes and a byte for each of
the 512 positions giving its class in first-occurrence order. There are
$3+128=131$ classes. This costs 523 positions. The mode specifies this
reconstruction law. For a conforming row emit a literal flag, 65 pair
IDs and one final literal. Recover the 131 representatives and scatter
them by the map. For any violation, including an out-of-alphabet
representative, the other flag precedes the complete 512 literal bytes.
The length specifies the number of complete rows and any raw tail.
A general fallback mode can always carry the input literally.

For a conforming full corpus,

$$
T_{\rm bind}=523+67D=140{,}509{,}707.
$$

Consequently under the distinct-triple premise **every retained-merge
BPE takes at least 2.06527 times as many positions** as this particular
code. Even charging the first MiB literally before applying the map to
the rest, a mode with this fixed public fit length costs
$2^{20}+523+67(D-2048)=141{,}421{,}067$ positions. For $e$ escape rows,
add $446e$ to the corresponding expression. This simple whole-row
escape gives a transparent proof. The CCC proposal should also compare
sparse local exceptions for the same violations.

This is a counting construction, separate from the current CL3
instruction costs and from the supplied measurement. It relies on
the fixed reconstruction algorithm, pays for the data-dependent map
and keeps the original record order. It establishes a separation in
**token positions** for a specified family. It gives no universal
separation in entropy, compressed file bytes, memory, training FLOPs
or prediction accuracy.

### Machine-checked scope

The [dictionary proof](../formal/closure/Dictionary.lean) starts from
singletons, allows arbitrary binary concatenations and permits **any**
exact tiling from the resulting grammar. It proves the three-window
budget, an arbitrary interior cut, the four possible phase readings,
the distinct-triple charge and the resulting continuous lower bound.
The [binding proof](../formal/closure/Bindings.lean) constructs the
header, map and pair tape for the unswizzled conforming family. It
reads the map back and scatters each decoded group of representatives.
`family_exists` enumerates the triples for any admissible sequence of
fourth coordinates. `separation` proves, with $B$ the binding tape
and $T$ the BPE position count,

$$
\operatorname{decode}(B)=\operatorname{concat}(\text{BPE pieces}),\quad
\max B<16{,}640,\quad |B|=140{,}509{,}707,\quad
206527\,|B| < 100000\,T.
$$

The Lean reader specializes to the stated one-GiB mode, its fixed
header length and flag-zero rows. The escape path, swizzled variants,
data-dependent induction and generalized window certificate above
are outside this theorem. The proof is symbolic. It does not allocate
one GiB or exercise a learned compressor. The
[Lean 4.34.0 dependency log](../cmux-assets/main/closure-atlas/ccc/proofs.txt)
contains the complete build. Reproduce on a worker with
`sh formal/closure/build.sh`. The comparison uses the ordinary Lean
foundations `propext`, `Classical.choice` and `Quot.sound`.

## What can and cannot be identified

With exchangeable independent fourth coordinates, all $128!$ coordinate
orders have the same sampling law. A physical inverse still remembers
their exact offsets. A description-length optimizer alone has no
statistical basis to prefer one spatial interpretation. Compare a
correlated generator under the same frozen swizzle to separate
recovering bindings from recovering an order useful for prediction.

Keep three objectives with separate units. Let $n_{ut}$ count occurrences
of piece $t$ in independently defined source unit $u$, for example a
program draw or a recording. For $n_t>0$ set $p(u\mid t)=n_{ut}/n_t$.
A **proposed** effective count for the next run is

$$
N_{\rm eff}(t)=2^{-\sum_{u:p(u\mid t)>0}p(u\mid t)\log_2 p(u\mid t)}.
$$

1. Minimize total positions at a fixed inverse, including declarations,
   map changes, escapes, tails and closure. Also report physical bytes
   and dictionary/table costs.
2. Maximize a declared weighted mean of $\log_2 N_{\rm eff}(t)$. Give
   the weights, median across used IDs and unused count. Splitting one
   recording into many sensor frames cannot manufacture new independent
   units.
3. Minimize held-out log loss under bounded, causally available serial
   and enclosing histories. Keep the control/value split, matched memory
   and [per-byte denominator](metadata-pervasive-residual.md#conditional-bits-per-source-byte).

The reported 8,152.1 cannot be attributed to this choice of effective
count without the original formula and source units. Show the trade-offs
before assigning any scalar weights.

## Near-term order of work

* **Identify the data law.** Record whether triples are enumerated or
  sampled, the maximum multiplicity, the construction of the fourth
  coordinate, the fixed swizzle, start offset, fit length and row tail.
  Keep generator labels out of the fit routine. Account for the prefix
  exactly once.
* **Identify the learner.** Give the candidate costs at widths 1–2,048,
  including divisors and multiples, the selected map and the no-binding
  result on independent bytes. Include held-out violations, broken
  equalities, a partial last row and a new permutation on each row.
  The inverse must recover the exact tape in every case.
* **Identify the source of a saving.** Freeze a map, compare literal,
  pair and [reference leaves](ccc-tokenizer.md#three-string-algorithms-and-the-literal-reference),
  then compare with raw BPE and minimum paths at matched budgets.
  Record counted positions, true map size and applicable counting
  certificates. Give a weak or vacuous certificate its actual value.
* **Identify useful order.** Vary only the ordering of unbound sites
  on exchangeable and correlated sources. Measure independent reuse,
  [conditional bits, edit behavior and target exposure](metadata-pervasive-residual.md).
  Check the release prefix, including the map's own availability, before
  considering any model comparison.

For related methods, [Abel's record preprocessing](https://ieeexplore.ieee.org/document/1281497/)
exploits record structure before compression. [Montanari and Weiner](https://proceedings.mlr.press/v202/montanari23a.html)
estimate row and column structure and partition a table for sequential
compression. [SEQUITUR](https://arxiv.org/abs/cs/9709102) induces a
hierarchy from repeated sequences. The present relation identifies
equal **columns across records** and transmits a scatter rule. A
[ConvexTok certificate](https://arxiv.org/abs/2605.22821) also has
to be read with the vocabulary and segmentation objective it bounds.

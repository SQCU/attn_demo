# What can disappear before a load?

[Question 34](metadata-access-SPEC.md#q34--deletion-before-allocation) ·
[Equivalence at the receiver](metadata-access-relations.md#the-receivers-equivalence) ·
[CL3](metadata-file-tokenizer.md) · [Measurements](../reports/2026-12-22-ccc-actions.md)

A call has returned with the value zero. A call has no return value by
definition. A call has yet to return. These can all leave the same empty
buffer on the producer. A reader that merges them cannot resume correctly.

## Read the reductions in both directions

William Bricken, *Unary Logic I*, figure 1-1 on p. 16, pp. 38–39, the
supplied photographs of chapter 3 pp. 68–71, pp. 151–152 and pp. 364–367
are relevant together. The [sampler](https://iconicmath.com/wordpress/wp-content/mymedia/UnaryLogicSampler.pdf)
includes chapters 1, 2, 7 and 14. The photographs supply the intervening
discussion. Bricken separates an observer's interpretation from computation
within a boundary. A surviving empty boundary can be seen from outside.
Void has no occurrence to see. Typographical sibling order and the two
delimiters of a parenthesis are properties of a transcription.

Here `ε` denotes blank space in an equation. It does not denote a
token in the system. `…` in the pervasion row admits arbitrary inward
depth within the host. These are patterns, with no temporal ordering of
the contents implied by the typography.

| Rule | Reduction | What disappears |
|---|---|---|
| Crossing | `(()) → ε` | The nested pair |
| Void calling | `(()()) → ε` | The container with two empty marks |
| Occlusion | `(A ()) → ε` | The context containing the empty mark, including A |
| Involution | `((A)) → A` | Two boundaries around the same interior |
| Pervasion | `(A …A…) → (A … …)` | The inner occurrence of the host |

The older [boundary algebra, pp. 10–11](https://iconicmath.com/mypdfs/bl-the-difference.080830.pdf#page=10)
makes the asymmetry especially clear. An outside fact can operate at
depth. A fact found only inside does not acquire authority outside.
For instance, removing the repeated `A` from `(A (A B))` leaves `(A (B))`.
If the inner form contained only `A` the result would instead be `(A ())`,
which occludes. Erasing the replica, leaving a mark, and erasing the
context of a mark are different operations.

The most useful implementation instruction comes from
[virtual insertion, p. 20](https://wbricken.com/pdfs/01bm/02logic/03complexity/00complexity.pdf#page=20).
One can compute the consequences of an insertion without copying the
inserted form. A trial may vanish with no effect, reduce to a mark which
occludes its context, or have a residual containing variables. Only the
second of these has proved absorption. In
[*Distinction Networks*, pp. 9–12](https://wbricken.com/pdfs/01bm/05arch/01dnets/04distinction-networks.pdf#page=9)
removing an upper link can disconnect an entire branch. The exception
for an unbound input with no lower links is essential. It must remain
available to receive its binding. Depth independence of the equation
also leaves real communication latency between the host and replica.

## The codec needs an interpretation of each deletion

These equations by themselves specify neither a byte grammar nor a test
for equality of observations. In particular, applying occlusion to a
literal syntax tree just because one child is empty would corrupt it.
Apply the rules to *outstanding demands for information* after defining
their observer. Let $\Gamma$ consist of the declared chart, inherited
bindings, arrival frontier and committed prefix. For a use $q$, compare
both the required observation and the residual state at every promised
cut, under **all** permitted continuations. A deletion is valid for this
use when these observations and continuations agree before and after
deletion. This is the [right congruence](metadata-access-relations.md#the-receivers-equivalence)
already required for replay.

* Pervasion discharges a request to repeat an inherited binding. Scope,
  identity, lifetime and version must match. Two equal bytes in separate
  activations do not establish such a binding.
* Occlusion discharges the whole dependent demand when a witness shows
  that none of its alternatives can affect this reader. On a DAG remove
  the use. Another reader may still require the very same definition.
* Involution can remove an administrative map immediately followed by
  its inverse if there is no observer in between. A call and return
  may have observable effects. Two equal XOR deltas can cancel at the
  endpoint while a debugger still needs the intermediate state.
* In the reverse direction the decoder evaluates the inherited rule on
  demand. It can recover the original bytes only if the surviving
  distinctions determine them. Arbitrary reintroduction of a logically
  equivalent form cannot recover an arbitrary physical spelling.

A **silent action** can still advance a cursor or bind a value. A
**discharged use** asks no further question. A **pending use** cannot
yet be discharged or answered. An **exception** requires a carrier.
These are outcomes for an implementation. No four-way opcode follows.

### The smallest local computation

For one finite tile of candidate uses write $D$ for demands, $K$ for
positions whose answers are settled, and $E$ for those settled answers
requiring an exception to inheritance. A certified exclusion can remove a
whole group from $D$ before reading it. For the remainder compute

$$
P=D\setminus K,\qquad L=D\cap K\cap E,\qquad
F=(D\cap K)\setminus E .
$$

$P$ is pending, $L$ needs representation and $F$ follows from context.
Do this for metadata as well as values. Compute `any(L)` and `any(P)`
separately over a region. If both vanish, no exceptional interior remains.
The existence of the region, a transition at its boundary or a choice
of its support may still need a carrier. If just `any(L)` vanishes, the
region can still acquire a distinction. A zero-length input read never
proves closure. If just `any(P)` vanishes, the support is settled even
when the values themselves have not arrived.

Here $K$ answers the **support** question. A later value question has
its own $D,K,E$. For example, a parser may supply a nonzero bitmap
before supplying levels. A field allowing observed zeros needs a
presence witness independent of its magnitude. If two children are
possible and exactly one is present, their count settles the second as
soon as the first is known. That consequence is a local evaluation of
the grammar. It need not be transmitted or predicted.

For a release, close all forced consequences before charging the next
choice. Independent closed groups can reduce in any order. Publish in
the declared order with the public stage's placement before its bodies.
An outstanding total count or earlier variable-length segment can delay
a particular byte address. This is a reason to compute counts early or
to hold compact unplaced extents. It gives no reason to construct every
potential address. An acquisition that allows later amendments has to
close a smaller release or defer the affected commitment. It cannot
retract a published byte. See [ragged arrivals](metadata-streaming-and-bytecode.md).

## Three literal readings

### A coefficient

A signed section of extent eight with values $+3,-1,-2$ at ranks
$0,1,4$ has occupancy `0x13`. In CL3, after a public choice of this
section, the count is three. Its first run begins immediately and has
one extra site. Rank 2 is the required separator. The last run begins
one site beyond the next candidate rank 3. The site count forces its
length. With at least three positive and two negative alternatives the
rank bytes of the three levels are `04 01 03`. A signed level of zero
is inherited here. A zero DC value has no power to close all AC uses.
A signed section and an observed section with the same zero can have
different supports.

### LLVM bitcode

The [real bytes of score.bc](../cmux-assets/main/closure-atlas/bytes/llvm/score.bc)
at `[24,32)` are `35 14 00 00 05 00 00 00`. The source's
[partition](../cmux-assets/main/closure-atlas/ccc/bitcode.tsv) names it
`block-13` and gives it predecessor 0. Its section has exactly the
preceding example's occupancy, with zero as the inherited octet.
The two **local** placement strings are both `03 00 01 01`. The octet
values are `35 14 05`. The scalar law, roles, prerequisites, actual
declaration and other sections can differ. `00` in that placement is
an immediate gap answer, never one of the five omitted payloads. A
dictionary can change the spelling of the value string alone.

The same chart gives `block-17` two predecessors, 4 and 5. Closing a
use of 5 from this block cannot delete 5 for `block-10`. A disjoint
reader of `block-10` need not inspect the body of `block-17`. The
original-file observer still needs all the bytes, including any physical
order that differs from the chart's order. The [span adapter](../src/data/enclosure_frames.py)
keeps that permutation. Identical graph shape alone entails no equality
of those bytes or of their support.

### A machine state and its pending return

In [score.states](../cmux-assets/main/closure-atlas/bytes/llvm/score.states)
each record is 40 bytes. Three lanes of the first transition suffice.

| Lane | Earlier | Later | XOR to emit |
|---:|---:|---:|---:|
| 0 | `23` | `23` | absent |
| 4 | `08` | `0c` | `04` |
| 27 | `01` | `00` | `01` |

The event giving a literal zero in lane 27 is mandatory. The unchanged
nonzero lane 0 needs no value. The source of the rule is the declared
snapshot stride. A debugger with reuse of frame slots must specify
where the prior binding ends or preserve the raw differences.

The interpreter's [activation chart](../cmux-assets/main/closure-atlas/ccc/guest/add.in01.spans)
is a different declaration over [actual bytes](../cmux-assets/main/closure-atlas/ccc/guest/add.in01.stack).
The first entry is at `[0,20)` and dispatch at `[28,29)`. The outlet
at `[50,58)` requires events 3, 11 and 13. Before the last of them
arrives, two ready prerequisites and an empty destination mean pending.
For the declaration as given, each span inherits zero bytes, with a
separate dynamic dependency on earlier spans. No shared snapshot stride
is implied. The playback and [source of this chart](../src/data/live_guest/history.py)
do not require an invented common instruction format.

## Spending arithmetic to remove transfers

Write $X_{ti}$ for a settled residual witness at lane $i$ of tile $t$.
For repeated maps, let $A_{is}$ be one if $i$ belongs to section $s$.
Only the little local incidence rule is needed. A batch of ordinary
nonnegative integer products

$$
C_{ts}=\sum_i X_{ti} A_{is}
$$

gives both the support count and a certificate for omitting all loads
of an excluded output group when the witness is available separately.
Use the same operator on pending uses. For a set of prerequisites the
count of *missing* predecessors must be zero. Duplicate routes to a
shared ancestor require union before distinct counting. Propagating
membership by GF(2) would erase two identical witnesses. XOR belongs
on the differential values. Existence uses OR, counts use integer
addition and placement uses prefix sums. In an incidence product a
positive integer count implements OR of nonnegative terms. A permutation
with one source per destination also works over GF(2).

For eight lanes form the two columns $A_{i0}=2^i$, $A_{i1}=1$. Two
rows of eight binary indicators times this $8\times2$ matrix give two
eight-bit membership words and two counts, exactly, with unsigned
8-bit inputs and 32-bit accumulators. The largest mask is 255. There
is no carry between unrelated predicates. Broadcast fixed columns
from registers. We can instead intersect a precomputed section word
with the source word and count set bits. Both compute the same map.
For a repeated permutation use small tables of partial words combined
by OR. The outside map is an operand shared over all tiles.

For each surviving lane,

$$
o(t,i,s)=\sum_{u<t} C_{us}
+\mathrm{popcount}\bigl(L_{ts}\mathbin{\&}(2^{r_s(i)}-1)\bigr).
$$

Here $L_{ts}$ is the live word **in section order**, and $r_s(i)$ the
lane's local rank. The offset $o$ places the payload in packed memory.
Its logical address remains the section's declared address. At a tile
edge, the last occupied rank and the first of the next tile determine
whether a run continues. Tile widths are invisible on the wire.
[Direct placement](metadata-dictionary-actions.md#sparse-runs-as-an-independent-map)
spells those runs with the same forced-quotient rule.

One implication for memory planning is decisive. When a source presents
literal bytes with no additional witness, any byte could be the single
exception. An exact algorithm must inspect every such candidate at
least once in the worst case. If the source offers a trusted run, a
parser bitset, an already occupied list or an inherited binding settling
the answer, work can start there. Reading a dense input to discover its
support never saved that input read. It can save every intermediate
write and reread that would have followed. An all-zero exterior with
a certified empty support should cause no proportional allocation even
when its declared cardinality exceeds the physical address space.

A useful performance quantity is the traffic saved per certificate.
If an additional $f$ exact integer operations avoid $b$ bytes at a
resource with usable throughput $P$ and bandwidth $B$, the independent
work estimate favors the substitution when $f/P < b/B$. With perfect
overlap compare $\max((F+f)/P,(M-b)/B)$ to $\max(F/P,M/B)$ for the
whole tile. Include table traffic, packing, unaligned tails, waits and
the output itself. A large matrix rate helps only if useful independent
questions share that contraction. It confers no throughput on dependent
Huffman cursor loads. Nor is an empty output by itself evidence that a
single load was avoided.

# One enclosure under different arrival schedules

[User questions Q12 and Q13](metadata-access-SPEC.md#q12--availability-and-levels-of-detail-in-bytecode) · [Omission and causal decoding](metadata-access-relations.md) · [Reading map](metadata-access-AGENDA.md)

**An arrival says what the encoder has just learned. An enclosure says
which question the receiver can answer as a whole.** One arrival can
finish several enclosures and leave another open. One enclosure can
depend on many arrivals. A refinement adds distinctions inside an
answer whose meaning has already been fixed.

For a concrete example, the same five instructions occur twice in
[one ragged sequence](#one-sequence-two-partitions). A small arrival cuts
the first occurrence in two. A large arrival cuts the second in two.
[The literal instruction bytes](#what-the-existing-bytes-settle) and
[an alternative that transmits the transition first](#an-executable-transition-before-its-instructions)
show exactly what each cut establishes. The latter is a paper construction.
The [eight width changes](#sparsity-in-the-changes-of-a-relation) show
how the same metadata can leave 47 entire arrivals without a change to
encode, and [what the framing costs](#eight-changes-on-the-wire).

## The same representation

Take one region with a boundary observation $F$, a local rule $O$ and
child observations $L,R$. The shared object is the constraint
$F=J_O(L,R)$. It specifies possible completions in any admissible order.
It need not admit a unique inverse in every direction.

| Region | Boundary observation | What a refinement can add | What follows without another occurrence |
|---|---|---|---|
| Equal-sized Haar halves | Mean $m=(l+r)/2$ | Half-difference $d=(l-r)/2$ | $l=m+d$ and $r=m-d$ |
| Interval of variable-width records | Count $m$ of records with operands | Count $l$ in the left subinterval | Right count $m-l$ |
| Arithmetic expression with ordered ports | Return function $F=L-R$ | The split is a difference, and the right function is $R$ | $L=F+R$ |
| Sparse coefficient frontier | Inherited order and the next legal address | A relative gap, exceptional binding or value | All addresses and bindings fixed by the new prefix |

In the first three rows, seeing both children first determines the parent
too. The last row is a more general interpreter relation. Information
can propagate only in the directions the particular relation justifies.
For example, a product and one factor equal to zero usually leave the
other factor undetermined.

For discrete observations and a shared context $C$, if $F$ follows
from $(O,L,R)$ and $L$ follows from $(F,O,R)$, there is a bijection
on the admissible tuples. Then

$$
\begin{aligned}
H(O,L,R\mid C)
 &= H(F\mid C)+H(O,R\mid F,C)\\
 &= H(O,L\mid C)+H(R\mid O,L,C).
\end{aligned}
$$

These are the costs of two ideal factorizations of the same observations.
Include every extra distinction, such as whether a boundary has children,
that belongs to the object. Where the inverse is ambiguous keep the
residual $H(L\mid F,O,R,C)$ as well. A different quantizer, support choice
or fitted representation changes the random object. Finite alphabets,
framing, imperfect prediction and different deadlines change actual rates.

This is the [Bricken reading](metadata-access-relations.md#1-which-occurrences-can-disappear)
at work. A fact supplied by the outside has an effect in the interior.
There need be no inner occurrence of it. A question whose domain never
opens has no local outcome. An answer still owed by an open port is
something else again.

## What a frame means here

The original 64 was an illustrative number of source frames. Here a
**frame** is the group of events newly available at one encoder decision.
Neither the population of a group nor the information carried by one event
is fixed. A source may separately have literal video frames.

| Coordinate | What advances it in the example |
|---|---|
| Event ordinal | A new instruction definition arrives once |
| Arrival index | The source releases a group of such definitions |
| Program clock | A completed root return becomes the next register state |
| Refinement level | A boundary is opened to expose more internal distinctions |
| Byte or token offset | The serializer or tokenizer emits more of its chosen spelling |

A loop iteration can instead be the source event when the object being
encoded is a trace. It may disclose no new program text. Here the
five-instruction example runs three ticks and opens five definitions
in the source description. No factor of three enters the event counts.

### Encoder state and decoder state

Write $B_j$ for the newly arrived group, $P_{j-1}$ for previously committed
codes, and $\Gamma_{j-1}$ for the state the receiver can reconstruct from
those codes and $C$. Under the strict high-streaming assumption the encoder
can use $(C,P_{j-1},B_j)$, including any state **derivable** from them.
It cannot consult discarded raw observations. Low streaming supplies a
larger joint $B_j$. Full ahead-of-time availability is the limiting case.
The clock of a program being described can be unrelated to either schedule.

For a proposed commitment $U_j$ the exact feasibility criterion is

$$
(C,P_{j-1},B_j)(x)=(C,P_{j-1},B_j)(x')
\ \Longrightarrow\ U_j(x)=U_j(x').
$$

Fix any public randomness. Necessity follows because the encoder must act
on identical inputs. Sufficiency as a statement about information follows
by defining the map on each equivalence class. Efficient evaluation and
deadlines are further obligations. The commitment includes the choice to
speak, its type, support, length and any visible ordering decisions.

The receiver has a separate criterion. A new event must be placeable
and interpretable from the shared state and the arriving spelling by its
commit point. If an address follows from a queue, omit it. If two open
ports can receive the same type and the next port is unspecified, transmit
a distinction or wait for the canonical port. An arriving fact can settle
several equations. Do that work without emitting the implied consequences.

### One algorithm, two opportunities

1. **Establish the available view.** Reconstruct the prefix state, admit
   the new group and determine which observations are now decidable.
   Some new groups begin in the middle of a previous enclosure.
2. **Choose a commitment that meets its deadline.** A known parent effect
   can be emitted before its explanation. While the effect is undetermined,
   a known local rule, child value or continuation may be the best complete
   observation available. If the deadline demands the undetermined effect,
   the contract is infeasible for that schedule.
3. **Emit only the remaining distinction.** Use the shared frontier to
   place it. Signal a choice of port, observation or order only where the
   receiver cannot derive it. Perform the same deterministic deductions
   on both sides. A processed arrival boundary does not, by itself, seal
   the enclosed program.
4. **Preserve prior commitments.** New facts can resolve a hole or open
   another interior. Retaining the ability to replay a prior view is
   different from retaining the original source. Any restart state or
   external timing used by the decoder belongs in the accounting.

The algorithm permits a coarse description of one region, a fine
distinction in another and then a new coarse region. A shared grammar of
facts can express either direction. A sender selecting between otherwise
indistinguishable spellings has to communicate that choice.

## One sequence, two partitions

Here is a way to separate the availability question from the choice of
source. Use independent integer arrival sizes from 3 through 7 for
**highstreaminguine** and 63 through 128 for **lowstreaminguine**, with
uniform laws in the analysis. The first partitions are recorded below so
the example is reproducible without a random seed. They were drawn with
the system's integer sampler. Place the events in the same order in both
readings. Event numbers here are one-based and ranges include both ends.

| Arrivals | Counts | Cumulative end |
|---|---|---:|
| Small 1–10 | 7, 6, 7, 3, 5, 7, 4, 5, 3, 4 | 51 |
| Small 11–20 | 4, 3, 4, 7, 5, 7, 6, 6, 5, 4 | 102 |
| Small 21–30 | 5, 7, 4, 3, 5, 7, 5, 3, 4, 7 | 152 |
| Small 31–35 | 7, 7, 3, 4, 4 | 177 |
| Small 36–45 | 5, 6, 3, 5, 6, 6, 4, 7, 6, 6 | 231 |
| Small 46–53 | 3, 3, 5, 3, 7, 4, 4, 5 | 265 |
| Large 1 | 111 | 111 |
| Large 2 | 66 | 177 |
| Large 3 | 88 | 265 |

We chose the common endpoint **after** drawing these partitions. Nothing
in the definition calls for a shared endpoint or a power of two. The
example below was arranged to exhibit both directions of crossing.
It supplies no estimate of their frequency.

Concatenate descriptions of these existing examples, counting one source
event per instruction definition in canonical opening order. Each program's
header arrives with its root. Its ten bytes are accounted separately.
Names below are annotations for the reader. They are not announced templates
that give away unreceived operands.

| Source events | Guest description | Definitions | Body bytes | Definitions with an immediate |
|---|---|---:|---:|---:|
| 1–2 | Haar with the right subtree omitted | 2 | 6 | 2 |
| 3–5 | Full Haar | 3 | 9 | 3 |
| 6–10 | Diamond A | 5 | 11 | 3 |
| 11–109 | Ragged arithmetic tree | 99 | 173 | 37 |
| 110–114 | Diamond B | 5 | 11 | 3 |
| 115–163 | One deep path | 49 | 147 | 49 |
| 164–166 | Full Haar | 3 | 9 | 3 |
| 167–265 | Ragged arithmetic tree | 99 | 173 | 37 |
| **Total** | **Eight programs** | **265** | **539** | **137** |

The guest stream with headers is 619 bytes. Body widths are one or three
bytes. Even the first two small groups, of seven and six events, contain
17 and 12 body bytes respectively. The three large groups contain 201,
176 and 162 body bytes. These are lengths. The information contributed
by one operand can be zero, one bit or much more depending on the context.

### A crossing in each direction

| Enclosure | Small arrivals | Large arrivals |
|---|---|---|
| A, events 6–10 | First group ends at 7 with two openings. The other three arrive in 8–13. | All five are in 1–111. |
| B, events 110–114 | All five are in 108–114. | First group ends at 111 with two openings. The other three arrive in 112–177. |

Both partial views have exactly the same structure. A difference is open.
Its left sum is open. The receiver is waiting for the right argument of
the difference and the two arguments of the sum. There is no such thing
as an intrinsically “streaming instruction”. The same instruction has a
different role relative to a particular commitment.

For a sharp information witness, hold every other field fixed and let
the last multiplier of each diamond independently be 2 or 3 with equal
probability. A two-opening prefix knows zero bits about that choice. The
whole transition on seed 10 reveals the bit through 22 or 32. A receiver
cannot truthfully publish that result at the split. It can publish the
open expression. The two multipliers are a counterfactual pair for this
proof. The retained example uses 2.

### How often can a whole span be seen at once?

For an independently chosen start in a long stationary renewal stream,
a group of $n$ events has $(n-k+1)_+$ starts fitting a full span of length
$k$. Divide the total eligible starts by the total starts. The limiting
fraction for iid positive group sizes $N$ is

$$
p_{\rm fit}(k)
=\frac{\mathbb E[(N-k+1)_+]}{\mathbb E[N]}.
$$

For the integer uniform law on $a,\ldots,b$, let $u=\max(a,k)$.
The fraction is zero for $u>b$. Otherwise it is

$$
p_{\rm fit}(k)=
\frac{(b-u+1)(u+b-2k+2)}{(b-a+1)(a+b)}.
$$

For five events the small schedule gives $6/25=24\%$ and the large
schedule $183/191\simeq95.8\%$. Counting starts this way weights a group
by its length. Uniform sampling over groups would answer another
question. If root placement or cuts depend on content, use their joint
law. This calculation measures opportunity for a joint observation.
It says nothing by itself about distortion, compressibility, or the
sufficiency of previously emitted codes.

## What the existing bytes settle

The [evidence record](metadata-access-RECORD.md#bytecode-and-arrivals)
identifies the guest language, its two interpreters and the stored
observations. These are the bytes of the program **read by** the
interpreter. They do not include the LLVM module that contains it. Offsets
below are local byte counts from the start of one program. Vertical bars
mark boundaries for the reader and occupy no wire space.

### A program cut after any of its five definitions

For either diamond the existing implicit spelling (`IN01`) is

```text
49 4e 30 31 0a 00 00 00 03 00 | 17 | 13 | 04 01 00 | 04 03 00 | 08 02 00
```

The header gives the format, seed 10 and three ticks. The decoder starts
with the root on a queue. The low two tag bits request left and right
children. The rest identify the operation. An immediate takes two
little-endian bytes. Each complete record takes the next address from
the queue and appends its requested children in port order. In the table
a letter such as $R(x)$ means the function still owed at that port.
Every leaf here sees the same input $x$.

| Bytes received | Last complete fact | Queue after that fact | Root return determined up to the remaining functions |
|---:|---|---|---|
| 10 | Header | root | $F(x)$ unknown |
| 11 | Root `DIFF` | L, R | $L(x)-R(x)$ |
| 12 | L is `SUM` | R, LL, LR | $LL(x)+LR(x)-R(x)$ |
| 15 | R is `ADD 1` | LL, LR | $LL(x)+LR(x)-(x+1)$ |
| 18 | LL is `ADD 3` | LR | $LR(x)+2$ |
| 21 | LR is `MUL 2` | empty | $2x+2$ |

The first small arrival stops A at byte 12. The first large arrival
stops B at byte 12. The next arrival in each case can complete the
expression from that prefix and the new records alone. The state
sequence is $10\to22\to46\to94$. A visible `08` at byte 19 already
suggests multiplication to a raw-byte observer. Neither 19 nor 20
completes the record. The committed queue stays where it was at 18.

There are three possible stopping rules here.

* A **parse prefix** retains completed records plus any fragment.
* A **whole depth** of program structure ends at 11, 15 or 21. Count the
  entries in the queue on entering a depth and consume just those entries.
  To display only whole depths at byte 12, keep the view from 11.
* A **fully specified guest** requires an empty queue and no fragment.
  Finalizing an open `IN01` prefix fails. A residual expression can be an
  exact description of a partial program without yet producing a number.

### Which absence has meaning?

The first five source events give another cut on the very same stream.
Each Haar instruction propagates its inherited mean $x$ as $x+d,x-d$.
Here are the two existing programs with their common header factored out.

```text
header       49 4e 30 31 04 00 00 00 01 00
events 1–2   19 00 00 | 18 02 00
events 3–5   1b 00 00 | 18 02 00 | 18 01 00
```

| Local byte count | First program | Second program |
|---:|---|---|
| 10 | Mean 4 covers all four sites | Same |
| 13 | Zero root detail, left owed, right inherited | Zero root detail, left and right owed |
| 16 | $(6,2,4,4)$, complete | $(6,2,4,4)$, right still owed |
| 19 | No more bytes in this program | $(6,2,5,3)$, complete |

In the first program the right interval inherits 4 through an identity
outlet. No right instruction or value occurs. In the second the right
interval **currently displays** 4 because the pending input is available.
The receiver must still accept an instruction there. Both root details
are explicit numerical zeros. Neither zero makes the left subtree vanish.

Three facts that can look the same in a rendering therefore have different
consequences for the next legal event. The root mask pays for a routing
decision. Its missing branch eliminates a whole question. The live branch
admits a later answer. The coefficient value 0 is itself an answer. Even
before the root record commits at 13, byte 11 distinguishes the two support
patterns. A coarse display alone cannot establish how much fine information
the receiver has already obtained.

### Parallel work, explicit PCs and a token spelling

An opening enables child openings. Returns go the other way. Two enabled
independent interactions can commute while the ports of a difference
remain ordered. One root return enables the next clock tick. The stored
first-tick enumeration for this diamond has 21 reduction schedules,
eight opening orders, one canonical byte string and one result, 22.
It quotients out scheduling only for the observation that ignores it.

The explicit `EX01` representation occupies 73 bytes for the same tree.
A table can list the program counters in any physical order. Following
ordered links recovers the tree. Recovering the original table also
requires the layout permutation. Cutting an arbitrary table after a set
number of bytes has no general depth interpretation. Likewise,
normalizing an arbitrary execution trace to canonical queue order can
require holding later records. The arrival example supplies definitions
in canonical order, so this buffer is unnecessary there.

A separate existing tokenization of the implicit diamond is

```text
0 26 16 16 16 19 16 | 6 11 | 5 11 | 2 17 16 | 2 19 16 | 3 18 16 | 1
```

Byte 12 corresponds to 11 complete tokens here. The last token `1`
is legal only after the queue empties. The diamond happens to cost
21 tokens and 21 bytes. The full Haar program takes 20 tokens and 19
bytes. This spelling is one way of presenting the guest to an ordinary
next-token model. No property of its training is assumed.

## An executable transition before its instructions

Change the first promised observation to **the register transition**.
For a concrete derivation, take the pure arithmetic part of the guest
language, with both ports present on each `SUM` and `DIFF`. Leaves are
canonical `ADD`, `MUL` or `CONST`. Each subtree denotes

$$
F(x)=a x+b,\qquad F\equiv(a,b).
$$

Use exact arithmetic in the derivation. To compare with the checked
guest, restrict to runs for which all original intermediate results are
in range and evaluate the summary in sufficiently wide arithmetic.
The root transition alone makes no promise about intermediate traps,
leaf observations, memory effects, PCs or cost. An observer requiring
any of those needs more facts. An arbitrary LLVM function need not have
a short summary of this kind.

There is a particularly inexpensive inverse. All sums and differences
below operate componentwise on pairs.

| Opening a known $F$ | One child function given | Other child function forced |
|---|---|---|
| `DIFF` | $R$ | $L=F+R$ |
| `SUM` | $R$ | $L=F-R$ |

Consequently the root and one child per split carry **all** the subtree
functions. At each split the two child functions already agree with the
coarser answer. Induction gives the same return at every depth. For a
finite full tree with $s$ splits there are $s+1$ leaves. There are also
$s+1$ function descriptions in this presentation, including the root.
The count does not imply equal bit lengths. Internal sums can have wider
ranges, and the shape and operation choices still have to be conveyed.

### A complete paper spelling for the diamond

Assume the format is shared. This restricted illustration uses signed
one-byte coefficients throughout, a little-endian signed four-byte seed,
and a positive little-endian two-byte tick count. A header contains the
seed, tick count and root pair. The frontier starts with the root. At a
depth visit functions in left-to-right order.

* `05` opens a difference and `04` opens a sum at the next function.
  Send the right **function** immediately after the opcode. Derive the
  left function, consume the parent, then enqueue the two functions in
  port order for the next depth.
* The canonical spellings for a function are `01 k` for $x+k$, `03 k`
  for a constant $k$, `02 k` for $kx$ with $k\ne0,1$, and `06 a b`
  otherwise. They describe effects. A function of the form $x+k$ can
  still have an internal implementation.
* `7e g` skips a positive one-byte count of consecutive terminal functions
  **before a split**. Restrict this illustration to runs fitting that
  count. `7f` seals the entire nonempty remainder of the current depth
  as terminal. A terminal must have a canonical leaf spelling. Its
  operation and immediate follow from the function already on the
  frontier. No copy of either is sent.
* Exhausting a depth advances to the queued children automatically.
  With no children left the tree is complete. No depth count, path,
  list of nonexistent grandchildren or separate end mark is required.

The leaf convention chooses `ADD 0` over `MUL 1` and `CONST 0` over
`MUL 0`. To preserve both original spellings, code the choice on that
ambiguous subset. If both formats are possible on one channel, the
receiver must also know which grammar to use.

Here is the entire description. The order of the two seals matters.

```text
0a 00 00 00 03 00 02 02 | 05 01 01 | 04 02 02 7f | 7f
```

| Bytes | New observation | Consequence without another value |
|---:|---|---|
| 8 | Seed 10, three ticks, $F=2x+2$ | Already runs $10\to22\to46\to94$ |
| 11 | Root is `DIFF`, $R=x+1$ | $L=3x+3$ |
| 14 | L is `SUM`, $LR=2x$ | $LL=x+3$. R could still open. |
| 15 | Remaining R is terminal | R is `ADD 1`. Next frontier is LL, LR. |
| 16 | Both remaining functions are terminal | LL is `ADD 3` and LR is `MUL 2`. The entire ordered tree is fixed. |

The whole-depth cuts are 8, 11, 15 and 16. Between them a receiver can
retain the last completed depth and a fragment of the next one. With
cuts at 8 or 11 an executable **summary** survives even though a complete
tree cannot yet be reconstructed. This is a proposed description of the
same arithmetic example. The existing guest parser does not read it.
Its 16 bytes and the guest's 21 use different domains and shared context.
They do not establish a compression ratio.

### What information did the tail carry?

Let $Z$ be the seed, tick count and root function, $Y$ the register
trajectory, $D$ the ordered definition tree, and $T$ the remaining
bytes. With the profile known,

$$
I(Y;T\mid Z)=0,\qquad I(D;T\mid Z)=H(D\mid Z).
$$

The first equality follows from evaluating the root. The second follows
from exact reconstruction. For example, `SUM(MUL 2, CONST 2)` and the
diamond have the same root function. If they are equiprobable and the
rest of the header is fixed, the tail carries one bit about which tree
was used and zero additional bits about that trajectory. The byte
count measures the cost of a particular spelling.

Contrast this with the earlier two-multiplier ensemble. There the root
function alone distinguishes the two programs. In that context even the
last instruction is inferable from the coarse observation. Deferring its
literal spelling cannot hide the multiplier. A useful claim about late
information must name the source law and the observation it is late for.

## A level of detail for metadata itself

Consider a receiver advancing a byte cursor through the **bodies** of
the eight implicit programs. Remove the eight fixed headers from this
address space. Give each instruction a bit $w_i$ equal to 1 when its
operand occupies two bytes. On an interval with $n$ instructions and
$m=\sum_i w_i$ operands, the exact effect on a cursor is

$$
s\longmapsto s+n+2m.
$$

Composing effects adds $(n,m)$ componentwise. This is a small state
machine in its own right. It can skip the whole interval without
enumerating one instruction. If the operation tags have already been
read, they determine the widths. Charging separately for the width
pattern then would count the same information twice. Here the observer
wants offsets **before** reading the operations.

### What literal tail cuts preserve

For this example send $n,m$ once. Split an interval after
$n_L=\lfloor n/2\rfloor$ positions, with $n_R=n-n_L$. Given the parent
count, the complete range of possible left counts is

$$
l_{\min}=\max(0,m-n_R),\qquad l_{\max}=\min(n_L,m).
$$

Transmit the rank $l-l_{\min}$ if there is a choice. The right count is
$m-l$. If the interval is entirely short or entirely long, every offset
inside follows by arithmetic. Emit **nothing** below it. For all other
intervals continue by depth, left to right, until no choices remain.

To see actual cuts, spell each nonnegative integer in minimal groups of
seven bits, low group first, with the high bit set for continuation.

```text
89 02 89 01 | 3e | 08 1e | …
```

| Bytes | Newly known counts | End offsets in the body address space |
|---:|---|---|
| 4 | 137 of 265 | 539 |
| 5 | 66 of 132 and 71 of 133 | 264, 539 |
| 7 | 8 of 66, 58 of 66, 34 of 66, 37 of 67 | 82, 264, 398, 539 |

The first split costs a rank of $66-4=62$ (`3e`). The next two cost
$8-0=8$ and $34-4=30$. The ellipsis denotes further refinements. No
new cut revises an earlier offset. At the finest level the receiver has
all record boundaries, still without any immediate values. A callback
that reads a coefficient interval can use the same counts to advance
over packed live values instead of immediate bytes.

This root description requires knowledge of the totals. At the first
small deadline the available effect is $(7,5)$, advancing by 17. The
second adds $(6,3)$, advancing by 12. At the three large deadlines the
increments are $(111,45),(66,55),(88,37)$. The prefix effects are then
201, 377 and 539 bytes. Once known, these summaries alone suffice for
the total. In general they do **not** suffice to split at a new boundary
inside an old group. Two equal-count arrangements can put the next
operand on opposite sides of that boundary.

### Sparsity in the changes of a relation

Here is the entire width pattern, using exponents for repetition.

$$
1^5\,0^2\,1^3\,0^{62}\,1^{37}\,0^2\,1^{55}\,0^{62}\,1^{37}.
$$

The relation is true 137 times and **changes eight times**. Given only
$n,m$, the uniform support law has $\log_2\binom{265}{137}\simeq 260.43$
bits of entropy. With the additional observations that the first bit is 1
and there are nine runs, there are five nonempty runs of ones and four
of zeros. Splitting each total into positive lengths gives

$$
\binom{137-1}{5-1}\binom{128-1}{4-1}
=13\,633\,830\cdot333\,375
$$

possibilities, about 42.05 bits under the conditional uniform law.
A fixed-length rank needs 43 bits. The starting bit, run count and
choice of model must be shared or signaled. The two counts describe
different conditional populations. Neither is a measured byte length
for the depth-ordered spelling above.

A global rank need not expose useful offsets early. To preserve the cuts,
extend each interval summary by first bit, last bit and run count. Joining
two intervals adds their counts and subtracts one run exactly when the
touching bits agree. The other endpoints pass through. At a split visit
only child summaries consistent with that join. A unique possibility
costs zero events. Multiple possibilities can be ranked by the numbers
of completions below them, using the same positive-composition counts.
This also gives a live alternative. Carry the last bit over the arrival
boundary and send a change only when the next bit differs, accounting
for its location and the end of the covered range. Splitting one long
run across several arrivals need not create any new change.

Place each change at the first record with the new width, including
changes that coincide with an arrival boundary.

| Event | 6 | 8 | 11 | 73 | 110 | 112 | 167 | 229 |
|---|---|---|---|---|---|---|---|---|
| Small arrival | 1 | 2 | 2 | 15 | 22 | 22 | 33 | 45 |
| Large arrival | 1 | 1 | 1 | 1 | 1 | 2 | 2 | 3 |

Thus **47 of the 53 small arrivals contain no change event**. This is
literal omission of a metadata occurrence. To commit an unchanged span
immediately the receiver still needs to know how far the change list is
complete. A shared packet extent and a recognizable end of its change
list can supply that fact. Otherwise a later gap, a seal or an external
deadline must establish it. Silence on an unframed stream by itself
cannot distinguish inheritance from a delayed change.

### Eight changes on the wire

For a joint description, use the same seven-bit integer spelling as
above. Send length 265, initial width bit 1, change count 8 and positive
gaps between change positions, beginning at position 0.

```text
89 02 01 08 | 06 02 03 3e 25 02 37 3e
```

The gaps accumulate to 6, 8, 11, 73, 110, 112, 167 and 229. Each toggles
the width. After the eighth, the last width continues through 265. Those
12 bytes specify the entire width pattern. They do not provide the same
early random access as the [progressive counts](#what-literal-tail-cuts-preserve).

For live commitments, carry the last change position and width across
arrivals. The eight gap bytes above still work in that order. If the
receiver already knows the arrival extents **and** can identify the end
of each list, the first three small arrivals carry the following fields.

| Newly covered records | Initial width, if needed | Gap bytes | New width changes |
|---|---|---|---|
| 1–7 | `01` | `06` | 6 |
| 8–13 | | `02 03` | 8 and 11 |
| 14–20 | | | None |

The third arrival has no width payload. The next gap at event 73 is
still measured from 11. If extents alone are shared and the stream is
otherwise unframed, one possible replacement for the list boundaries
is a count per arrival. On these draws a one-byte count suffices. The
width stream then costs $1+8+53=62$ bytes for the small arrivals and
$1+8+3=12$ for the large ones. The 47 empty lists would now have 47
explicit count fields. This is a cost of that framing decision. The
joint example instead includes the total length, and these conditional
live totals exclude the shared arrival extents. A comparison of complete
systems must account for who provided each boundary and when.

### What the partition alone costs

For the model uniform over all $m$-subsets of $n$ positions, the exact
conditional distribution of a left count is

$$
p(l\mid n,m)=
\frac{\binom{n_L}{l}\binom{n_R}{m-l}}{\binom{n}{m}}.
$$

Multiply over a complete refinement. Each nontrivial child count's
binomial factor cancels at the next split. The remaining factors at
homogeneous leaves equal 1. Every final support thus has probability
$1/\binom{n}{m}$. For arbitrary known ragged group lengths $n_j$,
the allocation $(m_j)_j$ has probability

$$
\frac{\prod_j\binom{n_j}{m_j}}{\binom{n}{m}},\qquad
\sum_j n_j=n,\quad\sum_j m_j=m .
$$

Coding that allocation and then each local subset gives the same ideal
total. The analogous cancellation holds for run summaries when each
compatible split is weighted by its number of completions. This argument
fixes the source law, final observation and shared side information.
A live encoder has no license to condition on an unreleased $m$. Byte
rounding, transmitted boundaries, different fitted supports or an early
commitment that a later fit would change can all change the cost.

## Which cuts can coexist?

Let $X$ describe the source, $C$ the shared context, $U_i=f_i(X,C)$ a
requested view, and $P_i$ everything visible by cut $i$. Include any
observable boundary, length and timing decisions. Say the cut gives
**exactly** this view when

$$
H(U_i\mid P_i,C)=0,\qquad I(X;P_i\mid U_i,C)=0.
$$

The receiver recovers the view, and the prefix distinguishes nothing
further about the source given that view. If earlier cuts are identifiable
from later prefixes, $P_i$ is a function of $(P_j,C)$ for $i<j$. Hence

$$
H(U_i\mid U_j,C)=I(U_i;P_j\mid U_j,C)
\ \leq\ I(X;P_j\mid U_j,C)=0 .
$$

**Exact views along one append-only stream must be nested in information.**
Conversely, for finite observations with this nesting, fix a shared order
of possible first views and of possible refinements of each view. Encode
a choice within the current set at each step. Skip singleton choices.
With recognizable cuts and no other source-dependent disclosures, a prefix
is determined by the latest view and conversely. This proves existence
of such a spelling, subject to the encoder being able to make each choice
by its deadline. It promises neither short descriptions nor cheap search.

Apply this to a source law admitting both diamonds and the smaller
`SUM(MUL 2, CONST 2)` tree. The first two operations and the root
transition are incomparable observations.

* The diamonds share those operations and differ in their transitions.
* The multiplier-2 diamond and the smaller tree share their transition
  and differ in their first two operations.

If the first arrival must expose the two operations, no later cut can
give **only** the root effect. A later cut can give the joint observation.
Conversely an effect-first stream cannot later expose just the openings
while forgetting the effect. This is why two legal traversals of a common
relation may require different physical prefixes.

The practical options are to delay the first commitment, keep the joint
view, or provide separately selectable descriptions with their own
dependencies and costs. An index can help a new reader select a view.
It cannot make an existing reader forget bytes. A late coarse fact about
a newly available region can follow an early fine fact about another.
A cut of that log gives the settled observations so far. Global removal
of all finer facts by one tail cut needs a global depth order and suitable
headers, or an equivalent nesting of the promised observations.

## What can be joined after a release?

Raggedness matters even for averages. Let two child intervals have
populations $n_L,n_R$, means $l,r$, total $n=n_L+n_R$, and contrast
$d=l-r$. Then

$$
m=\frac{n_L l+n_R r}{n},\qquad
l=m+\frac{n_R}{n}d,\qquad r=m-\frac{n_L}{n}d.
$$

The first two small groups have operand densities $5/7$ and $3/6$.
Their joint density is $8/13$. An equally weighted average of the two
densities would give $17/28$. Carrying counts and sums lets the receiver
join an arbitrary series of such intervals exactly. If only the total
was committed, the contrast generally needs a later occurrence. If both
children were committed first, neither the mean nor the contrast needs a
new occurrence for this exact arithmetic.

This distinguishes three claims about the high and low schedules.

1. **Delivering an existing spelling in pieces.** Carry the frontier,
   any incomplete symbol and all inherited state. Repartitioning input
   bytes leaves the parse invariant. Restarting the grammar or the
   tokenizer at each arrival would be an additional rule.
2. **Describing the same fixed observations.** A known root can precede
   child explanations, or complete children can imply the root. A common
   decoder can admit either choice when the next kind of fact is determined
   or signaled. The exemplars above show two physical spellings. A live
   sender cannot replace a previously committed first byte with another.
3. **Choosing the observations to preserve.** A larger fit may use atoms
   spanning old boundaries, a different support or a different allocation
   of distortion. If two raw histories give the same retained codes but
   require different joint fits with the same new input, the encoder
   criterion fails. Exact recomputation then requires additional retained
   information. There is no general commutation law for lossy fits.

For the two diamonds a mixed schedule is immediate. In the small groups
describe A as a partial expression followed by its remaining operands,
and B by its known effect and subsequent explanation. In the large groups
exchange those roles. A common channel must derive or declare the
presentation at each root. The direct cost of an unconstrained choice
between two formats can be one bit per root. The arrival sizes alone
do not tell a receiver the future extent of every tree.

### One grammar also suffices

To see the common algorithm without either byte format, maintain a
queue of ports with partially known functions. At each port allow a
boundary assertion, an opening, or a terminal. An assertion refines
what is known at the same port. An opening replaces it with the two
ordered child obligations at the back of the queue. A terminal closes
it. Attach the right function to an opening of an already summarized
parent when the inverse applies. Supply a terminal function only if it
is still unknown. Propagate determined functions through pending joins.
In this restricted language these are the two transcripts of A or B.

| What was knowable at the root deadline | Ordered facts, with implied functions omitted |
|---|---|
| First two definitions only | Open difference, open sum, **pause**, terminal $x+1$, terminal $x+3$, terminal $2x$ |
| Whole transition | Assert $2x+2$, open difference with right $x+1$, open sum with right $2x$, close the three known terminals |

The pause is an arrival boundary, with no occurrence in the grammar
unless the receiver needs to observe it. Paths in both readings are
root, L, R, LL, LR. An initial assertion leaves the root at the head.
The three final closures can be grouped if their extent is known.
The initial choice between assertion and opening is visible in the
first fact itself. No separate per-arrival mode field is essential.

In an ordinary [causal LM presentation](metadata-access-relations.md#5-an-exact-grammar-for-an-ordinary-causal-lm)
the parser consumes the chosen token spelling, derives all forced
consequences, then asks for the next unresolved choice. The user of the
grammar must decide which state a restarted reader has. An invisible
arrival boundary cannot silently change the meaning of its next token.
A split inside a token requires a fragment buffer or an earlier legal
cut. Neither the legality of a transcript nor its predictable length
settles how well a trained model will predict it.

## Correspondence with the coefficient order

The [coefficient contract](literal-metadata-coefficient-sequence-revision-plan.md#single-causal-product-refinement-reduction)
uses the same distinction between availability and local refinement.
In one temporal dimension with block extent $b$, effective buffering of
$E$ blocks per root and source extent $N$, the [root construction](../src/data/finite_product_chirplet_documents.py#L1146)
assigns zero-based root $j$ the exclusive availability endpoint

$$
t_j=\min((j+1)Eb,N).
$$

The [product order](../src/data/product_refinement.py#L789) compares
temporal keys before stage, stable root ordinal and generalized Morton
order inside a document. Coarse answers can precede finer ones across
simultaneously available roots. An earlier key can already contain fine
detail when the next key first appears. Reordering existing rows cannot
by itself create an atom fitted across two formerly separate supports.

The random arrival sizes above describe **knowledge at the encoder**.
They do not modify these grid extents or supply values for $b$ or $E$.
To infer when a live header can be sent, apply the same availability
criterion to every one of its operands. For example, the documented
whole-document support RMS and selected intervals need to be available
when promised. Otherwise a live design must defer them, supply them as
shared facts, or define a different scope and an explicit update rule.
A causal ordering of the body alone gives no such guarantee.

The useful invariant is what the receiver can **derive, skip, execute or
refine** at each promised cut. How many arrivals it took to make that
answer available is a separate property of the source and the deadline.

The [audiovisual demonstration](metadata-live-demonstration.md#three-releases-of-the-same-source)
uses these release sizes on ticks of a randomly sampled recurrent
program. Its [two complete messages](metadata-live-demonstration.md#a-ten-tick-message)
illustrate how the scope of a playable coarse cut changes with availability.

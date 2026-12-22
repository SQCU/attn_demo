# Serialization and enclosure neighborhoods for Engram

[Q16 from the conversation](metadata-access-SPEC.md#q16--serialization-and-enclosure-neighborhoods) · [Shared reader](metadata-bidirectional-ocaml.md) · [Two beams](metadata-beams-and-engram.md#two-overlapping-requests-through-the-same-vocabulary) · [Reading map](metadata-access-AGENDA.md)

**Keep the actual suffix.** A sparse serialization decides which distant
facts become neighbors. The decoder also knows which earlier facts give
the current occurrence its meaning. Read both from one prefix. The first
is useful precisely because it changes with the traversal. The second
can survive a traversal change if its inputs are chosen accordingly.

* **Order.** [Keep every coarse field first](#what-if-the-coarse-cut-is-mandatory)
  and reorder only refinements. In a simple independent-pair model,
  a suffix of length $n$ can carry exactly $\min(m,n)$ of $m$ parents
  across that cut. The reader can still address the other parents.
* **Reuse.** [Three known sums can determine a fourth](#which-unseen-pairs-are-determined).
  The deciding fact is whether a path connects the two keys. With
  [several hashed heads](#what-survives-hashing) this becomes a question
  of linear dependence among sparse rows.
* **Omission.** [A binding can affect an address without a token](#the-change-to-the-ocaml-description).
  [Eliminating the read itself](#when-could-the-lookup-itself-disappear)
  requires an equivalence at a different interface.

The results are derivations. The [proposed comparison](#isolating-the-tokenizer-contribution)
distinguishes the value of order alone from that of adding new heads.
No training was run.

[Byte measurements on the ten atlas scenes](../reports/2026-12-21-closure-bytes.md#neighborhoods)
compare the actual serial suffix, enclosing role, committed coefficient
and mixed keys after the first differing byte. The [earlier release order](../reports/2026-12-21-token-order.md)
has a separate record.

The [review checklist](metadata-canonicalization-checklist.md#what-an-ordinary-causal-gpt-can-rely-on)
gives two observed examples in which the neighborhoods disagree in
opposite directions. [Live lookup](metadata-file-tokenizer.md#live-lookup-without-the-tape)
reads both from the same committed prefix without retaining the full tape.

## Which question is the key allowed to answer?

The [CL3 endpoint example](metadata-query-evidence.md#a-one-bit-distinction-in-eight-bytes)
shows why a pre-value and a post-value comparison can disagree on the
same bytes. The [frequency calculation](metadata-engram-credit.md)
separates hot keys, compatible target laws and aligned updates.

In the [million-position example](metadata-access-relations.md#one-million-positions-four-data-occurrences)
the entire stream is

```text
V(+3)  V(-1)  Skip(3)  Change(j,δ)  V(-2)  V(+1)  Seal
```

The surviving values are at original positions 0, 1, 5 and 6. For this
table assume one fine ID per event and a field change local to position 5.

| Moment | Legal information | What can now be predicted |
|---|---|---|
| Immediately before `V(-2)` | The suffix `V(-1), Skip(3), Change(j,δ)`, the inherited scope and the current field binding | The next answer, including the still unknown value |
| Just after `V(-2)` | The suffix `Skip(3), Change(j,δ), V(-2)` and the scope in which the value was interpreted | The following choice, which happens to be `V(+1)` |
| Just after `V(+1)` | The suffix now contains adjacent values. The local override has expired. | The following choice, here `Seal` |

A key ending in `V(-2)` cannot be used to score `V(-2)` itself.
The scope used to interpret it can also differ from the scope of the
next question. If the next operation's kind is itself undecided, expose
the available question and its alternatives, never the future answer.

There is a further distinction in this particular spelling. The last
two **values** at position 5 are `V(-1), V(-2)`. A conventional bigram
there is `Change(j,δ), V(-2)`. Remembering the last two values across
intervening metadata is a filtered subsequence. It is a possible extra
observer with its own cost. It does not describe the conventional head.

A short suffix can bridge large source distances whenever the intervening
description is short. The seal closes 999,993 trailing sites in this
example. The gap between positions 1 and 5 is only three omitted
sites. For an unbounded gap, a finite vocabulary
may need several digits. Measure distance in the **actual IDs consumed**
as well as the source coordinates. A one-event gap need not cost one ID.

### How far can a suffix reach?

For a separate calculation, let the $m$ retained sites be a uniform
subset of $N$ ordered candidates. Suppose placement is already known
and each surviving value costs one ID. Write $X_j$ for the position of
the $j$th retained site. The $m+1$ gaps, including the ends, are a
uniform weak composition of $N-m$. Each composition names exactly one
subset. By symmetry the mean gap is $(N-m)/(m+1)$. Thus for any valid
run of $k$ values,

$$
\mathbb E[X_{j+k-1}-X_j]=(k-1)\frac{N+1}{m+1}.
$$

For $N=10^6$, $m=4$, $k=3$ the expected span is 400,000.4 source
steps. The two triples of values in the actual example each span five.
Neither distance implies a particular predictive gain. If the receiver
lacks the support and knows only $N,m$, the uniform support alone
carries $\log_2\binom Nm$ bits. Moving that information into a separate
prefix can make value trigrams ordinary suffixes again, at the cost
of earlier placement decisions. Interleaving it can make a gap or
override the most informative neighbor of the next value.

## Three ways to read one committed event

Write $t_i$ for the fine ID already consumed, $z_i=P(t_i)$ for the
canonical lookup symbol and $Y_i=t_{i+1}$ for the usual prediction
target. Let $p_i$ name a public description of the parent scope and
$r_i$ a public role such as the original child digit together with its
field kind. Here are three possible order-three keys before hashing.

$$
S_i=(z_{i-2},z_{i-1},z_i),\qquad
E_i=(p_i,r_i,z_i),\qquad
M_i=(p_i,z_{i-2},z_i).
$$

$S$ reads the actual serialization. $E$ reads the interpretation of
that occurrence. This particular mixed key $M$ keeps the second lag
to retain the pair choice in the example below. Other fixed templates,
including the immediately previous symbol, are possible. Specify each
template in advance. The symbol namespaces and the address tables
must be unambiguous.

| Description | Serial $S$ at `213=AD` | Enclosure $E$ | Mixed $M$ |
|---|---|---|---|
| `94 3d` | $(376,346,346)$ | $(21,\mathrm{amp}_3,346)$ | $(21,376,346)$ |
| `98 7d` | $(378,346,346)$ | $(21,\mathrm{amp}_3,346)$ | $(21,378,346)$ |

Here `21` denotes the named parent path in the shared context. The
parent and original child digit agree. The other selected sibling
differs. The [earlier beam calculation](metadata-beams-and-engram.md#two-overlapping-requests-through-the-same-vocabulary)
gives the literal fine IDs and projection. This comparison changes the
request, which is stronger than simply permuting the same two answers.
The example ends at the common value, so the table establishes key
identity only. It supplies no loss measurement.

Had $p_i$ included the entire sibling-selection record, even $E_i$
would differ. If a public request supplies the route, the three explicit
choices disappear and the serial suffix reaches further back. A stable
enclosure key can still be reconstructed from that request and the
current answer. Its public operands must be present at both ends.

The [same two bytes](metadata-beams-and-engram.md#the-same-two-bytes-in-four-readers)
can even have the **same** serial key under several interpretations.
The choice of which binding to project decides where sharing stops.

| Common choice | Possible enclosing fact already known | Possible role |
|---|---|---|
| Image coefficient digit | Parent spatial tile, inherited band | Quadrant, amplitude digit |
| Audio coefficient digit | Time and signed-frequency cell, inherited window | Child cell, amplitude digit |
| Motion refinement | Known temporal branch and parent region | Spatial child, coordinate digit |
| Bytecode immediate | Region with an established return and operand contract | Ordered port path, immediate digit |

For instance a head using only an inherited high nibble and the low
digit's place can share across all four. A head using the binding of
an operand can distinguish equal digits in different positions of a
subtraction. Every distinction requires an available field. The
observer cannot infer a binding from a coincident numeric payload.

## The change to the OCaml description

The [interpreter](metadata-bidirectional-ocaml.md#one-interpreter)
knows more than its emitted `Choice` list. A singleton has a semantic
effect without an occurrence. In [the bytes `41 e0`](metadata-bidirectional-ocaml.md#one-metadata-choice-changes-the-value-domain),
naming field 0 forces its only override, $h=1$. No token for that 1
appears. The following payload rank 2 means 6 in the new domain.
The active binding can participate in an enclosure address **without
becoming a serialized token**.

Expose a small, immutable observation of the binding at the question.
A continuation can compute this as it constructs `Ask`. Preserve it
until the answer has been interpreted, even if advancing the grammar
immediately restores an outer binding. This observation is available
from public decoder state. The writer's private facts are excluded.

```ocaml
type binding = { parent : symbol; role : symbol }
type occurrence = Chosen : binding * 'x slot * 'x * int -> occurrence

(* Annotate the Ask constructor in the existing program type. *)
| Ask : binding * 'x slot * 'x domain * ('x -> 'a program) -> 'a program

(* In bind, keep the annotation with its question. *)
| Ask (b,q,d,k) -> Ask (b,q,d,fun x -> bind (k x) f)

(* In advance, match Ask (binding_at_question,q,d,k).
   Only the existing successful transfer case changes its occurrence. *)
let x = d.at i in
let event = Chosen (binding_at_question, q, x, i) in
Choice (event, (io', k x))
```

The following observer uses two prior IDs from the **same document**.
It illustrates the one-ID-per-choice case.

```ocaml
let observe (older,previous) (Chosen (f,q,x,i)) =
  let z = project (fine_id q x i) in
  let serial    = (older, previous, z) in
  let enclosure = (f.parent, f.role, z) in
  let mixed     = (f.parent, older, z) in
  ((previous,z), (serial,enclosure,mixed))
```

Update the serial history once per consumed fine ID. A forced
continuation can change the next binding without moving that history.
Padding, a publication and a suspended question produce no extra ID.
A transmitted boundary token does. An observer for order four keeps
three previous symbols. Reset at declared document boundaries, carry
through arbitrary chunks, and specify which history a restart supplies.
Use reserved start symbols for missing lags if the chosen head requires
a fixed width at the beginning of a document.

For a key about the *next question*, observe the binding of the next
non-singleton `Ask` immediately before `transfer`. By then the same
interpreter has taken the forced steps. A partially read rank supplies
no answer to this observer. Repeated waits at that question keep its
address fixed and never append another occurrence.

If one event takes several IDs, advance $S$ at each ID and use only
the partial question state available at that point. For a token spanning
multiple choices, fix one causal summary for that token. In either case
the observer must match the actual tokenizer. A typed slot is available
to the parser even when the plain LM would otherwise have no access to
it. Feeding such a slot into $E$ adds an explicit route from decoder
state to memory. Keep that route visible in the architecture comparison.

In particular, a parent and a payload can select a joint memory row
while the payload keeps its original fine ID. This adds no entry to
the [output vocabulary](metadata-vocabulary-gradients.md#two-directions-through-the-same-head),
no occurrence to the suffix and no new prediction target. The learned
rows, their addressing and the decoder state have their own costs.
An unknown parent choice must still be conveyed or inferred in time.

A shared parent description can be a relative role or inherited code.
A unique document address and a deliberately reusable role have
different sharing behavior. Keep exact identities for placement even
if the memory projection coarsens them. Cache only the bindings needed
by the live frontier. With bounded templates and direct access to those
bindings, the cost per occurrence scales with the number of selected
fields and heads. Walking an entire parent chain at every lookup would
require separate accounting.

## Causality and replay

Let $C$ be public information at the decision deadline, $P_i$ the
consumed prefix, and $D_i$ the labeled prerequisites and current fact
for occurrence $i$. A deterministic address is available for ordinary
next-ID prediction when $H(K_i\mid C,P_i)=0$. For invariance to all
legal traversals of the same prerequisites, require the stronger
factorization

$$
K_i^E=f(C,D_i).
$$

In particular, the result must agree whenever $(C,D_i)$ agrees.
This rules out accidental use of visit number, packed offset or
unrelated preceding siblings. The distinction applies to the chosen
observation. An inherited value that really depends on another branch
must include that dependency. If the objective is to predict $i$,
remove its answer from the admissible facts.

| Desired behavior | What must be reproducible |
|---|---|
| Predict the next token of a chosen traversal | Any earlier visible token, including a preceding sibling, may contribute. |
| Reproduce the selected enclosure row | Reconstruct the same projected operands, head, table version and hash. |
| Reproduce a gated contribution | Also reproduce the hidden query, every key component influencing its gate, normalization and any temporal context. |
| Reproduce a full conditional distribution on a closure alone | All paths into the logits must respect the allowed history, including positions, residuals, attention, memory, convolution and the legal output set. |

For example, two equal enclosure rows multiplied by different gates
can give different vectors. A gate computed from an unrestricted
hidden state can carry a sibling's influence even when the serial
memory contribution is later zeroed. A strictly local replay must
recompute from the restricted history or receive a sufficient state
whose dependencies are permitted. The [ordinary replay law](metadata-access-relations.md#partial-order-and-replay)
for facts alone does not imply equality of learned conditionals.

### What changes under one legal swap?

Take a fixed finite prerequisite order and exchange adjacent incomparable
events $a,b$. Suppose both orders are legal at this cut, the transitions
commute, and each event keeps its single ID and labeled prerequisites.
Every enclosure key of the form $f(C,D_i)$ stays attached to its event.
For ordinary suffixes of length $n$, only the two exchanged events and
the next $n-1$ events can change their keys. Once the suffix starts
after the swap, it agrees again. For example, exchanging two sibling
refinements can affect at most four trigram addresses per head.

Such swaps connect the linear extensions of a fixed finite partial
order. To reach another extension, move its first event left across
the events preceding it, which must all be incomparable with it.
Repeat on the remainder. This gives a local criterion for a proposed
invariant key. Check agreement under each legal adjacent exchange.
Extra scheduling constraints can restrict which exchanges are legal
and disconnect the set of orders. A different lossy fit, new arrival,
state-dependent recoding of subsequent IDs or changed prerequisite
graph falls outside this argument. Hidden-state effects can persist
long after the last changed lookup.

## How much can order alone buy?

Fix the selected object $X$, the shared context $C$, and a reversible,
deterministic spelling $T^\tau$ for each permissible traversal $\tau$.
Include framing and termination. Use a finite horizon with a deterministic
continuation after termination for this identity. Give a restricted
predictor a question label $Q_i$ and a key $K_i$ derived from $C$ and
the prefix $T^\tau_{<i}$. In this section $i$ indexes the **target**.
Both observations stop before it.

With base-two log loss, the best possible restricted predictor pays

$$
\begin{aligned}
L_\tau^*(K)
&=\sum_i H(T^\tau_i\mid C,Q_i,K_i)\\
&= H(X\mid C)
 + \sum_i I(T^\tau_i;T^\tau_{<i}\mid C,Q_i,K_i).
\end{aligned}
$$

Subtract the full-history conditional entropy at each step. The subtracted
terms sum to the same joint entropy for every reversible order. If the
sender privately chooses a traversal, include its description and account
for any extra randomness.

This gives a definition of useful locality. **Move predictive distinctions
into a cheap observation so that less relevant information remains outside
it.** A key computed from the entire admitted prefix contributes zero new
information given that prefix. It can make a large difference to the
computation required to exploit it. A deterministic projection of the same
suffix can only discard information for an unrestricted estimator. Finite
data, pooled updates, parametric restrictions and actual hash collisions
change the learned comparison.

### An exact ragged example

A release provides $m$ independent records. Each has two binary fields
$A_j,B_j$ with $A_j$ fair and $B_j=A_j\oplus N_j$, where the noises are
independent Bernoulli variables with $0<\epsilon=\Pr(N_j=1)<1/2$.
The receiver knows the order and sizes. Both fields occupy one ID,
the projection preserves the signs, and the only prerequisite per pair
is $A_j$ before $B_j$. Consider two legal orders of these same records.

```text
Separated       A1 A2 … Am B1 B2 … Bm
Interleaved     A1 B1 A2 B2 … Am Bm
```

This example declares both orders legal. A production schedule promising
all coarse answers first might permit only the first. A permutation must
preserve the observation promised by each cut.

In either order the full description has $m(1+h_2(\epsilon))$ bits
of entropy. Give the predictor the schedule, record index and field
kind but only the last $n$ IDs for the values. In the separated order
the useful field is exactly $m$ IDs back. If $m>n$ the visible suffix
is independent of $B_j$. In the interleaved order $A_j$ is one ID back.
The loss difference per $B$ is exactly

$$
\Delta_n(m)=(1-h_2(\epsilon))\,\mathbf 1\{m>n\}.
$$

Use the [ragged ranges](metadata-streaming-and-bytecode.md#one-sequence-two-partitions)
again. Here one newly available source record carries two fields.
For integer-uniform release size $M$, the fraction of **targets** with
their paired field out of reach is
$\rho_n=\mathbb E[M\,\mathbf 1\{M>n\}]/\mathbb E[M]$.
Weighting releases equally would be a different question.

| Previous IDs $n$ | $\rho_n$, 3–7 records | $\rho_n$, 63–128 records | Small-release gain at $\epsilon=1/8$ | Large-release gain |
|---:|---:|---:|---:|---:|
| 2 | 1 | 1 | 0.4564 | 0.4564 |
| 3 | $22/25$ | 1 | 0.4017 | 0.4564 |
| 4 | $18/25$ | 1 | 0.3286 | 0.4564 |

For $n=3$, the numerator is proportional to $4+5+6+7$ and the
denominator to $3+4+5+6+7$. Values are bits saved per $B$ target
for this restricted observer. Divide by two for bits per field.
Actual Engram gains remain an empirical question.

An enclosure query for the **next declared obligation** $B_j$ can
supply $A_j$ directly in either traversal, recovering the same gain
where the suffix missed it. This requires an already known slot and its
binding. An enclosure key attached to the preceding, unrelated event
need not supply that parent. In the interleaved order the two routes
can be redundant. Better serialization can increase the value of $S$
alone and **decrease** the marginal benefit of adding $E$.

### What if the coarse cut is mandatory?

Now require **every** $A$ before **any** $B$. Keep both the coarse
prefix and the complete description recoverable at exactly the same
cuts. Assume fixed one-ID fields, a known boundary costing no ID,
a value-independent schedule, and freedom to order siblings within the
fine pass. Here is a legal change with $m=7$ and $n=3$.

```text
Original       A1 A2 A3 A4 A5 A6 A7 | B1 B2 B3 B4 B5 B6 B7
Rotated        A1 A2 A3 A4 A5 A6 A7 | B5 B6 B7 B1 B2 B3 B4
```

At $B_5$ the last three IDs are $A_5,A_6,A_7$. At $B_6$ they are
$A_6,A_7,B_5$. At $B_7$ they are $A_7,B_5,B_6$. The oldest parent
gets its turn just before it disappears. The other four parents were
already out of reach at the cut.

In general at most $r=\min(m,n)$ parents remain in this suffix at
the cut. Each earlier parent is independent of every accessible field
until its own child is revealed. No allowed ordering can give a pure
suffix predictor that parent's information in time to predict its
child. Starting the fine pass with the last $r$ parents' children in
the same order attains the bound. Each such parent is exactly $r$ IDs
back. If $d$ fixed, uninformative delimiter IDs intervene, replace
$n$ by $\max(0,n-d)$ in the bound and the rotation.

For the optimal rotation with no delimiter, the remaining excess loss
over full history, per fine target, is exactly

$$
(1-h_2(\epsilon))\,
\frac{\mathbb E[(M-n)_+]}{\mathbb E[M]}.
$$

For $n=3$ and $\epsilon=1/8$ the two sources of gain separate as follows.

| Records per release | Original excess | Recovered by rotation | Still available from the parent |
|---|---:|---:|---:|
| 3–7 | 0.4017 | 0.2191 | 0.1826 |
| 63–128 | 0.4564 | 0.0143 | 0.4421 |

The small range leaves $0+1+2+3+4=10$ missed children out of 25.
The large range leaves $6303-3\cdot66=6105$ out of 6303. The units
are bits per fine target, weighted by the number of targets. A larger
release can improve the source fit while reducing the fraction of
parent information a short suffix can carry across this particular
cut. Those effects belong to different stages of the construction.

To recover the last column, the reader must already know the next
obligation. For example, after closing the $A$ pass it can derive
that $B_5$ is next and address a row with its inherited $A_5$, the
role of the upcoming field and the last consumed ID. This is a
different template from $E_i$ describing the just-completed $A_7$.
It uses no part of $B_5$. If the next child is itself undecided,
predict its selection first. A hidden state with access to the whole
prefix can also carry the parent. The bound concerns the specified
suffix observer alone.

### A case where both observations are essential

Let another independent fair sign $H_j$ be inherited from a public
ancestor outside the suffix. Take $B_j=A_j\oplus H_j\oplus N_j$.
Let the serial key reveal $A_j$ and the structural key reveal $H_j$,
with neither revealing the other sign. The base predictor knows the
question type, without access to either sign. Then

$$
I(B_j;S)=I(B_j;E)=0,\qquad
I(B_j;S,E)=1-h_2(\epsilon).
$$

The parent sign is present in the full history. It is withheld only from
the restricted observers that lack its route. A raw mixed key $M=f(S,E)$
adds no information given both intact keys. A mixed row can still make an
interaction cheap to represent, or separate pairs aliased by the two
other hashes. A mixed template reading an additional fact beyond $S,E$
changes the information available and needs a separate comparison.

## Which unseen pairs are determined?

Consider one vector before the contextual gate, at fixed parameters,
with raw serial key $s$ and enclosure key $e$. Ignore mixed heads for
the moment. Splitting the columns of the linear projection gives

$$
v_{se}=W_V^S u_s + W_V^E w_e = a_s+b_e.
$$

The same algebra holds for keys before normalization. The $|S|+|E|$
versus $|S||E|$ comparison is between ideal full dictionaries of
factors and unconstrained pairs. Actual Engram tables have a fixed
number of hashed rows. Changing the address rule at fixed table sizes
changes sharing and collisions. It does not shrink a deployed table.

Suppose we know the additive vectors on a collection of pairs. Form a
bipartite graph with a vertex for each serial key and each enclosure
key, and one edge per observed pair. Then **the vector for an unseen
pair is uniquely determined by the observed sums exactly when its
endpoints lie in the same connected component**, assuming consistent
additive observations and otherwise free factors.

For example, three observed corners determine the fourth.

| | Parent $e_1$ | Parent $e_2$ |
|---|---:|---:|
| Suffix $s_1$ | 2 | 5 |
| Suffix $s_2$ | 7 | $7-2+5=10$ |

On a longer connecting path, alternately add and subtract its edge
vectors. Every internal factor cancels. Conversely, add a vector $d$ to
every serial factor in one component and subtract $d$ from every
enclosure factor there. Every observed sum stays fixed. Any pair with
exactly one endpoint in that component changes. Exposure to both factors
separately is therefore insufficient to identify a cross-component sum.

A trained model of course returns **some** vector on every pair.
The calculation concerns identification from sums alone. Shared hashes,
low-dimensional projections, regularization and gradients from other
tasks add constraints. Learning from final token losses provides no
guarantee that the pre-gate vectors have been recovered.

### What could justify a mixed row?

For any four corners, measure

$$
R=v_{22}-v_{21}-v_{12}+v_{11}.
$$

An additive table requires $R=0$. If the observed fourth corner above
is 14, the discrepancy is 4. More generally every alternating cycle
sum must vanish. Choose a spanning forest and fit the factors along its
edges. Each edge outside the forest closes one cycle. Its discrepancy
is precisely the additional correction required on that edge for this
choice of forest. This proves sufficiency of the cycle conditions too.

With $m$ distinct observed pairs, $s$ serial vertices, $e$ enclosure
vertices and $c$ components, the additive space has $s+e-c$ degrees of
freedom per scalar coordinate. The remaining $m-s-e+c$ are independent
cycle discrepancies. On the full product the count is $(s-1)(e-1)$.
A forest supplies no evidence of a departure from additivity. The
cycle count does not predict how many discrepancies will be nonzero.

This is another application of [inherited defaults and exceptions](metadata-access-relations.md#how-the-same-construction-applies-to-metadata).
Given a shared forest and its edge values, a pair in one component can
inherit its alternating path sum. Compute the vertex factors once by
setting a root factor to zero and propagating along each tree. A query
then needs two factor reads and an addition before any correction.
An exact correction list needs only nonzero discrepancies and a way
to identify them. The forest choice, locations, precision and access
to the sparse list have costs. This construction specifies an exact
table representation. Learned mixed heads have different semantics.
An ordinary mixed head still reads a row at every active position.
A learned near-zero row has not eliminated that read.

The feasible graph can be much smaller than the Cartesian product.
For the trigrams above, $S_i$ and $E_i$ share $z_i$. Vertices ending
in different symbols cannot be paired under this grammar. A useful
holdout reserves a **legal** edge but leaves a connecting path. Report
cases spanning disconnected components separately and check whether a
hash collision has exposed the nominally held-out conjunction.

### What survives hashing?

There is a sparse linear operator behind the lookup. Give each
head its own range of columns. The row $r_i$ for occurrence $i$
selects one entry per active head. In particular its coordinates
are pairs of a head and a bucket, even when two heads use the same
bucket number. Let $W$ list the effective value vectors, each
embedding already multiplied by its block of the value projection.
For the linear part,

$$
V=RW,\qquad
(\nabla_W L)_b=\sum_{i:\,r_{ib}=1}(\nabla_V L)_i.
$$

Here $r_{ib}=1$ means a selected column. The parser and the suffix
generate its integer address. Forward evaluation gathers and adds,
and the transpose accumulates into selected rows. One can project
after gathering the smaller embeddings as usual. Neither the incidence
matrix nor a table of full projected vectors needs to be built.

For unrestricted effective vectors a proposed row $r_*$ has a uniquely
determined value given the observed sums exactly when

$$
r_* \in \operatorname{rowspan}(R_{\rm observed}).
$$

If $r_*=\lambda^\top R_{\rm observed}$, then
$v_*=\lambda^\top V_{\rm observed}$. Otherwise there is a column
vector $d$ killed by the observed rows with $r_* d\ne 0$. Adding
$d u^\top$ to $W$ for a nonzero vector $u$ preserves all observations
and changes the answer. Shared low-dimensional projections may rule
out that perturbation. The sufficient condition always holds for the
specified linear part. The two-table path argument is the special case
with one serial and one enclosure column per row.

This makes a concrete prediction about a mixed head. On the four
corners form the signed row

$$
q=r_{22}-r_{21}-r_{12}+r_{11}.
$$

Every head using only one family cancels, including after arbitrary
within-family collisions. A mixed head permits a nonzero discrepancy
exactly when its contribution to $q$ survives and the projection can
carry it. For example, two buckets suffice for the binary interaction
above. Send equal signs to one bucket and unequal signs to another.
Then $q$ has a $+2$ and a $-2$ in those columns. If both buckets
collide, it vanishes. The statistic concerns which interactions the
addresses **can** express before gating. A trained table can always
choose to ignore them.

### When could the lookup itself disappear?

Apply [the receiver's equivalence](metadata-access-relations.md#the-receivers-equivalence)
again, this time to a frozen memory. Let $F(s,e)$ be all projected
keys and values the next computation needs, including any mixed
contribution. Let $\mathcal E(s)$ contain the bindings possible for
the chosen serial observation $s$. There exists a replacement using
only $s$ at this interface exactly when

$$
F(s,e)=F(s,e')\qquad\text{for every } e,e'\in\mathcal E(s).
$$

Necessity follows because the replacement receives equal input.
For sufficiency take the common value on each nonempty set. In the
rotation above, let $s$ include the known question. For the first
three children the suffix then supplies the relevant parent bit.
A second lookup for that bit could be folded into the first if the
resulting function fits the chosen storage. The statistical statement
$I(Y;E\mid S)=0$ concerns the ideal next answer. It permits
two different internal vectors that happen to give the same prediction.

For an almost constant set, fix a public default $e_0(s)$ and use

$$
F(s,e)=F(s,e_0(s))+\delta(s,e).
$$

Store corrections only where $\delta\ne 0$. To skip a read, the
decoder must recognize the default cheaply from its bindings or an
index. Looking up a zero correction for every pair still incurs a
read. With a fixed selection matrix $R_S$, fitting the default into
existing additive heads also requires every output column of the
default table to lie in the column space of $R_S$ under the free
vector model. Otherwise extra capacity or computation is required.

These are exact-arithmetic statements at a named interface. A folded
table can use more storage and change rounding and gradient sharing.
Two equal frozen rows need not stay equal after an update. Omitting a
wire event, supplying a key without an extra token, skipping a memory
read and tying trainable parameters each require their own argument.

## Where the published architecture fits

[DeepSeek Engram, sections 2.2–2.4](https://arxiv.org/html/2601.07372v2#S2.SS2)
concatenates the retrieved heads, projects keys and values, and gates
with the hidden query. [V4.1-Flash, section 2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2)
reports orders 2, 3 and 4 with eight heads and 2,048 retrieved
dimensions **per order**, and omits the original short causal convolution.
The proposed reassignment below changes some address inputs. The cited
models use token suffixes.

| Order | Serial | Enclosure | Mixed | Total |
|---|---:|---:|---:|---:|
| 2 | 4 | 4 | 0 | 8 |
| 3 | 4 | 2 | 2 | 8 |
| 4 | 4 | 2 | 2 | 8 |
| All | 12 | 8 | 4 | 24 |

With equal head widths this is 256 coordinates per head and 6,144
per module per position. Retaining the original head shapes and tables
preserves lookup count, retrieved width, table capacity and sizes of
the original linear projections. It leaves open the distribution of
distinct rows, collisions, cache hits, inter-device traffic, prefetch
lead time and address construction cost. Keys computed from a known
description can be prepared before the model uses them. During
generation only the certified prefix is available. A parser-dependent
key can become ready later than a token-only suffix.

### A shared gate already couples the neighborhoods

For a single residual branch, split the projected keys and values
into two contributions. Suppressing the mixed contribution for clarity,

$$
k=k_S+k_E,\qquad v=v_S+v_E,\qquad
u=\alpha(h,k)(v_S+v_E).
$$

Even with the hidden query $h$ held fixed, normalizing the summed key
involves $\|k_S\|^2+\|k_E\|^2+2\langle k_S,k_E\rangle$.
The shared scalar gate can create an interaction. The additive cycle
law applies **before** this gate. A nonzero cycle measured at final
logits cannot by itself establish that mixed table capacity is needed.

Independent gates allow one family to be suppressed while the other
passes. If $h$ is fixed and each gate sees only its own key, their
summed output is again additive in the two families, now with transformed
factors. If $h$ itself depends on both, this restriction disappears.
Separate gates require their own normalization and projection accounting.
Gates per residual branch in the paper and gates per address family
are different axes.

The same coupling matters in the backward pass. For upstream gradient
$g$ at $u$ and fixed $h$, the serial embedding receives the local gradient

$$
\nabla_{u_s}L=(W_V^S)^\top(\alpha g)
 +(W_K^S)^\top \nabla_k\alpha\,
   \langle g,v_S+v_E\rangle .
$$

Thus enclosure values can affect a serial row's update even when no
mixed hash is used. Sum over the row's occurrences, including collisions.
This is a local derivative of the gating block. It is independent of
any derivative through the integer address itself.

## Isolating the tokenizer contribution

The first question needs only two serializations and a conventional
Engram. For each admissible order $\tau$, let $L_\tau(F)$ be held-out
total negative log likelihood in bits per common source unit, with the
active memory families $F$. Define

$$
G_S(\tau)=L_\tau(\varnothing)-L_\tau(S),\qquad
D=G_S(\tau_{\rm enclosure})-G_S(\tau_{\rm reference}).
$$

A positive $D$ means the conventional suffix memory helps more under
the enclosure serialization in that comparison. Also report the four
absolute losses. A poor no-memory baseline can inflate the gain.
There are **no enclosure or mixed heads** in these four cells.

1. **Order first.** Freeze the source objects, observation at each
   promised cut, fine events, vocabulary, projection, target masks and
   public side information. Compare two legal orders of the same facts.
   If placement needs additional information, disclose and charge it.
   If the production order is compulsory, use an analytical population
   admitting two orders and label the comparison accordingly.
2. **Omission separately.** Hold the interpreted facts fixed while
   substituting inherited rules for explicit repetitions. This changes
   sequence lengths and suffixes. Charge all header, routing and
   termination choices and distinguish total positions from bits.
   If a rank depends on order, compare the semantic events as well as
   the IDs. Never count an unmodeled request as free extra evidence.
3. **Address families next.** Compare $S$, $E$, $S+E$, and $S+E+M$
   with the no-memory arm. $L_\tau(S+E)-L_\tau(S+E+M)$ measures the
   conditional value of the chosen mixed allocation. The five proposed
   cells make a useful staged comparison. A full three-factor design
   also includes $M$, $S+M$ and $E+M$ if those templates are meaningful
   alone.
4. **Separate resource questions.** At fixed capacity, reassign the same
   head slots. A mixed slot then displaces another slot. Under expansion,
   hold existing heads fixed in shape and add the new family. Report
   extra weights, output width, projection work and traffic. Treat the
   no-memory arm as an explicit control. An inactive head and a head
   reassigned to another key answer different questions.

Use paired source splits and matched training exposure. Report total
loss at matched source exposure and separately at matched elapsed work.
Include metadata and value losses, exact replay at named cuts, distortion
where the target is lossy, source distance spanned per actual suffix,
pre-hash frequencies, post-hash occupancy, unique rows and bytes moved.
For reuse, split **legal combinations** into seen, connected but unseen,
and disconnected. Keep the same source item and its alternate traversals
on the same side of a train/validation split.

The [September result](metadata-access-RECORD.md#selective-detail-and-engram)
varied the address projection on one atom ordering. It cannot estimate
$D$. The formulas and comparisons here specify a question for future
evidence. They supply no claim of a measured gain on a new serialization.

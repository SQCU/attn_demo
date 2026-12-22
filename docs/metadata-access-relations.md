# Sparse serialization of metadata and values

[Verbatim questions](metadata-access-SPEC.md) · [Analysis backlog](metadata-access-AGENDA.md) · [Methods and evidence](metadata-access-RECORD.md) · [Optional vocabulary and training analysis](metadata-vocabulary-gradients.md)

**An enclosure can supply a rule to every record inside it without a copy of
the rule at any of those records.** A value can use that rule to locate
itself and can establish a more specific rule for its own interior. Only
distinctions that remain unresolved need a carrier. Sometimes the next value
is already that carrier.

This note develops the December 2026 [literal omission question](metadata-access-SPEC.md#q11--scope-and-literal-omission).
The constructions below are mathematical examples. The [literal sequence
contract](literal-metadata-coefficient-sequence-revision-plan.md) and
[executable SML](literal-metadata-coefficient-sequence.sml) continue to
describe the production path. In particular a header-before-body contract
and a language that interleaves local changes with values give the decoder
different facts at different times.

**Main result.** Fix a discrete representation with finitely many choices
at each decision, using digit sequences for unbounded integers. Suppose
the decoder can determine its next legal events from the shared state
and the committed prefix. Suppose all silent actions
terminate in a unique observable state, and every alternative that can
change a required result is distinguished by the time it is used. Then
there is a prefix-decodable serialization with no occurrence for a forced
action or for an inapplicable question. Use a prefix code on each genuine
choice. Conversely, two indistinguishable prefixes requiring different
commitments at the same deadline rule out exact causal decoding. The
[construction and proof](#5-an-exact-grammar-for-an-ordinary-causal-lm)
give a binary alphabet even when the semantic events have varying arity.

**Guide.** [Worked stream](#one-million-positions-four-data-occurrences) ·
[Counts](#3-exact-counts-and-the-cost-of-omission) ·
[Information in time](#4-enclosures-and-directed-information) ·
[Replay](#6-what-the-sparse-form-must-preserve) ·
[Forests](#7-counting-and-selecting-a-live-forest) ·
[Linear actions](#8-from-marks-to-linear-actions-and-register-words)

## 1. Which occurrences can disappear?

For the distinction between deletion, a surviving empty mark and an
unbound input in a running machine, see [virtual insertion](metadata-virtual-insertion.md).

Use the four pages supplied from William Bricken's *Distinction*, pp. 68–71,
as a guide to the following interpretation.

* **Inside.** An inherited fact can act everywhere in scope. Copying it
  into each child adds no distinction. See also Bricken's
  [Pervasion diagrams](https://wbricken.com/pdfs/01bm/03notate/visual/022diag06-present-2per.pdf#page=20)
  and [virtual insertion](https://wbricken.com/pdfs/01bm/02logic/03complexity/00complexity.pdf#page=20).
* **Outside.** An enclosure can be visible and consequential even when
  nothing inside it is serialized. A connector can open descendants while
  having no coefficient of its own.
* **Crossing the boundary.** The same detail can be exactly irrelevant
  to a mean, essential to a contrast, and unavailable to a predictor.
  A Boolean read predicate at an interface is one way of asking a question
  about this configuration. Sibling order and arity come from the codec.
  The book supplies no byte order.

### The receiver's equivalence

Fix shared conventions $C$ and an admitted state $\Gamma$ containing the
geometry, inherited bindings, available roots, committed records and any
public replay state. Let $\Omega_\Gamma$ be the legal completions. For an
operation $q$, specify the observation $R_q$ that must be preserved. It may
include an ordered placement, a read set, a numeric result, a stop, or a
continuation. Write

$$
x\sim_{\Gamma,q}x'\quad\Longleftrightarrow\quad R_q(x)=R_q(x').
$$

If all completions agree, the operation can be performed without another
distinction, provided its result is computable from the admitted state.
If they disagree, defer the commitment or communicate enough to separate
the classes. If this operation never arises, remove the question itself.
This is an exact statement over legal objects. A high-probability guess
requires a correction mechanism if the exceptions still matter.

**For a continuing decoder**, two states can be identified only when they
admit the same future strings and give equivalent observations at every
promised cut of those strings. Equivalence must survive appending each
legal symbol. Otherwise equal current renderings can conceal different
future obligations. This right congruence is the reason a local omission
can be sound under composition.

| Situation | What survives at this interface |
|---|---|
| A structural child is outside the declared geometry | No candidate and no label |
| A real child of an accepted parent is rejected | One decision, possibly implied by a later event |
| A descendant lies below that rejected child | No local decision is requested in this traversal |
| A valid scope is open and the input ends temporarily | The next event is pending |
| A value is selected and measures zero | Its presence, address and measured value, if distinguished |
| A selected detail cancels in one observer's sum | Its use can disappear for that sum |

For example, $(6,2,5,3)$ and $(6,2,3,5)$ have the same global mean, the
same two half means and the same left contrast. The sign of the right
contrast is irrelevant to all three observations. For the question of which
of the last two samples is larger it supplies one bit under a fair choice.
Replacing the missing detail with zero for display is a synthesis
convention. A route-only connector, an omitted detail and a measured zero
have different continuations.

## 2. A sparse language at both levels

Let a scope have an ordered candidate domain with a way to advance by
rank. The cursor names the next eligible address. Its inherited environment
supplies the ordinary metadata fields and the default successor rule.
The following is an example of a grammar stated in terms of effects.

| Event | Effect on the state |
|---|---|
| Value | Place one value at the cursor under the active bindings, make its declared successors available, advance |
| Positive gap | Cross a nonempty run of unselected candidates before the next live record |
| Local change | Supply a nondefault field or stage for the upcoming record |
| Open | Preserve a structural boundary or connector when its existence cannot be inferred from other events |
| Seal | Finish the scope when completion cannot be inferred from a count or the enclosing grammar |

An address is relative to the source's declared logical order. Physical
compaction cannot renumber a child. A gap can be advanced by endpoint
arithmetic, rank/select, or an index of live subtrees. Which is cheap
depends on geometry. A short gap code alone gives no bound on discovery
work.

### One million positions, four data occurrences

Take a single scope whose inherited order has one million potential
positions starting at 0. Only positions 0, 1, 5 and 6 have records. One
field $j$ differs from its inherited value at position 5. An event sequence is

$$
V(+3)\quad V(-1)\quad G(3)\quad D(j,\delta)\quad V(-2)\quad V(+1)\quad Z.
$$

The first two values occupy 0 and 1. The gap passes 2, 3 and 4. The change
modifies the upcoming record only. Its value commits at 5, the binding
expires, and the next value occupies 6. The final seal closes the remainder.
If the receiver already knows four values finish this scope, the seal
disappears too. Before a promised seal arrives, truncation means pending.

There are four data occurrences, one gap, one metadata change and, when
needed, one boundary. No placeholder represents a skipped coefficient, an
unchanged field or a skipped stage. These are counts of events. Large
operands can take several tokens. Changing a selected amplitude to zero
can leave its occurrence essential to placement and future access.

### How the same construction applies to metadata

A field descriptor can itself have an inherited set of possible fields.
Serialize only changed field identities and their payloads in canonical
order. A field requiring refinement can have a further ordered domain of
stages. Emit only the active stage identities and codes. Use positive gaps
between changes, or explicitly declared counts and subset ranks. A new
record type or the following value can delimit the preceding list. If the
stage is prescribed by state, its identity is free too.

An all-zero RVQ atom is still an occurrence. Its ID consumes a position,
participates in attention if passed to the model, and is a possible
prediction target. **Omission consumes zero positions at that site.**
It is sound when applying the inherited action gives the same required
effects, including future state. A numeric zero that changes the scale,
entropy state or next admissible address is an event unless those effects
follow some other way. A rule for omitting stages must specify how later
stage numbers and predictor state are recovered.

If a decoder requires the next explicit record to know which defaults were
taken, only commit the implied prefix once that record is sufficiently
decoded. In a canonical variant allow at most one gap before a record,
strictly increasing distinct changes, and no trailing gap or dangling
change before a seal. For a ragged forest one can apply this per frontier
with the same ordered child generator at both ends. Empty subtrees produce
no descendants. Parent choices that create the next frontier become
available before any event that depends on them.

## 3. Exact counts and the cost of omission

Fix a domain of $N$ candidates, $K$ live values from an alphabet of size
$A$, and $E$ exceptional records with $R$ nondefault choices each. Suppose
every indicated choice is independent in the sense that all combinations
are admissible. With the counts known, the number of distinguishable
objects is

$$
|\mathcal X|=\binom NK A^K\binom KE R^E.
$$

Choose the live subset, its values, the subset of **live** records with
changes, then their changes. Ranking these choices in the same order is
an inverse construction. A fixed-width index needs exactly
$\lceil\log_2|\mathcal X|\rceil$ bits in the worst case. A uniform law
has entropy $\log_2|\mathcal X|$. For nonuniform sources use the actual
conditional law. Transmit counts, termination and changing conventions
when they are not shared.

If only $F$ of the $E$ changes need qualification, the next support factor
is $\binom EF$. More generally, for nested subsets of sizes
$N=k_0\ge k_1\ge\cdots\ge k_m$ with $a_i$ payload choices per live occurrence,

$$
\log_2|\mathcal X|
=\sum_{i=1}^m \left[\log_2\binom{k_{i-1}}{k_i}+k_i\log_2 a_i\right].
$$

The binomial factors telescope to the multinomial count of the disjoint
exit classes of the nesting. Every layer inherits the previous layer's
domain. If a sparse field has an independent domain, such as a descriptor
that may create a connector with no value, give it that domain instead.
A shared cause or an inherited deterministic choice restricts the count
further.

For $0<k\le n$,

$$
k\log_2(n/k)\ \le\ \log_2\binom nk\ \le\ k\log_2(en/k).
$$

The lower bound follows from the product of $(n-i)/(k-i)$ and the upper
from $k!\ge(k/e)^k$. Thus positions of rare exceptions can cost on the
order of $k\log(n/k)$ bits. A million zero fields need no million-symbol
carrier. For $k=0$ the subset index is empty when the count is known.

### Two meanings of sparse metadata

Fix the observer, inherited grammar and family of growing domains. Call
metadata **sparse in occurrences** when the number of explicit metadata
events is sublinear in the number of sites at which they might be needed.
Call its **description sparse** when the incremental bit cost, including
any widening of shared symbols, is sublinear in that same domain. Name
the domain separately for each layer. These definitions concern a family
of representations. For a single object report the actual counts and
lengths relative to the stated comparison.

For fixed alphabets, $K=o(N)$ live values and $E=o(K)$ exceptions among
them, the fixed-count formula has

$$
\log_2\binom NK+K\log_2 A=o(N),\qquad
\log_2\binom KE+E\log_2 R=o(K).
$$

Divide the upper bounds by the respective domain sizes and use
$x\log(1/x)\to0$ as $x\downarrow0$. Counts cost at most logarithmic
additional bits when the surrounding sizes are known. This proof assumes
shared rules or comparably small overhead. It does not assume that all
patterns of a given density need the same code length.

A fixed change flag attached to every value would still cost $K$ bits,
even with no separate metadata token. One way to avoid that cost is to
transmit $E$ once, then positive distances between successive exceptions
in **live-record rank**, with rank $-1$ before the first record. The
distances sum to at most $K$. The digit bound below gives at most
$E+2E\log_2(K/E)$ bits for the distances when $E>0$. Interleave each
new distance when the previous exception has been processed. This works
when the count and the next exception distance can be disclosed in time.
Revealing the distance in advance can violate a stricter disclosure cut.
An encoder with only streaming access can instead use scoped event tags
with a causal entropy code, charging its framing and flushes.

### A sequential alternative to a global rank

In the gap language let $g_i\ge0$ count the omitted candidates before live
value $i$. The number of positive gap events is $J\le K$. If $K>0$ and
the $K$-subset is uniform, $\mathbb E J=K(N-K)/N$. The $K+1$ gaps,
including the tail, form a uniform weak composition of $N-K$. Each has
probability $K/N$ of being zero. Only the first $K$ can require an event.
With one local change per exception and a required seal, the event count
is exactly $K+J+E+1$.

A self-delimiting positive gap can use $2\lfloor\log_2 g\rfloor+1$ binary
digits by giving the length of its binary representation in unary followed
by its lower digits. The sum for $J>0$ is at most
$J+2J\log_2((N-K)/J)$ by concavity when the gaps are positive.
Event tags, values, changes and boundaries still cost bits. This language
can release each address as it arrives. A global rank may require buffering
and can expose all future occupancy before the first amplitude.

### A probability law with no occurrence for absence

Fix a live prefix and its ordered remaining eligible candidates. Let $h_i$
be the conditional probability that candidate $i$ is the next live one
given that the search reached it. This probability can depend on everything
in the permitted prefix, including the preceding run of omissions. Let
$q_i$ describe the payload given that event. Then

$$
\Pr(\mathrm{next}=i,V=v)=\left[\prod_{j<i}(1-h_j)\right]h_i q_i(v),
\qquad
\Pr(\mathrm{seal})=\prod_j(1-h_j).
$$

If $s_i$ is the probability of reaching $i$, the mass of a live event at
$i$ is $s_i-s_{i+1}$. The sum telescopes to one including the seal. In the
other direction, divide the mass of event $i$ by the remaining probability
of reaching it to recover $h_i$ on every reachable prefix. No independence
assumption was used. No hazard need be assigned to a nonexistent child.
The product proves equivalence. A model can predict the gap to the next
live event and its payload directly, with no dense list of decisions.

For an illustrative source with $N$ eligible independent sites, live
probability $p$, one possible local change of incidence $q$ per live site,
conditional value entropy $H_V$ and conditional change entropy $H_D$, the
expected counts and whole-object entropy are

$$
\mathbb E[K]=Np,\qquad \mathbb E[E]=Npq,\qquad
H=N h_2(p)+Np\,[H_V+h_2(q)+q H_D].
$$

Here the live value and change decision are conditionally independent,
and the mark payloads have the stated entropies. This is a source law for
counting, independent of the repository's proposal selector. Applying the
same gap construction to the ordered changes preserves the law. The term
$Np\,h_2(q)$ survives even with **zero explicit unchanged-field events**.
At $q=0$ by shared rule the term and all change occurrences disappear.
If there is a change only because of information in $V$, replace the
marginal metadata entropy by the appropriate conditional entropy below.

## 4. Enclosures and directed information

Give $V_i$ the payload newly available at step $i$ and $M_i$ the decision
about the refinements it licenses. This choice of index assumes the
address of $V_i$ is settled before that decision. Include metadata that
places the first value in $C$ or charge it first. Fix a finite horizon or
account for the stop in the sequence. A mathematical decision need never
occupy a standalone token.

By the chain rule the joint entropy in the order $V_1,M_1,V_2,M_2,\ldots$
is

$$
H(V^n,M^n\mid C)=
\sum_i H(V_i\mid C,V^{i-1},M^{i-1})+
\underbrace{\sum_i H(M_i\mid C,M^{i-1},V^i)}_{L_M}.
$$

The second term is the ideal cost of the structural decisions given
the values available **in time**. Two exact differences isolate ordering.

$$
H(M^n\mid C)-L_M=\sum_i I(M_i;V^i\mid C,M^{i-1}),
$$

$$
L_M-H(M^n\mid C,V^n)
=\sum_i I(M_i;V_{i+1:n}\mid C,M^{i-1},V^i).
$$

The first is directed information from the values, conditional on $C$.
The second is how much additional help a noncausal view of future values
would offer. Each identity follows by subtracting chain rules term by term.
See [Permuter, Kim and Weissman, section II](https://www.ee.bgu.ac.il/~haimp/it_kim_weissman_interpertation_of_directed_information.pdf#page=2)
for causal conditioning and the conservation law.

If placement must precede the current value, use $V^{i-1}$ at that decision.
If a mask admits only an enclosing subhistory $A_i$ of the full prefix
$P_i$, the additional ideal cost for this prediction is
$H(M_i\mid A_i)-H(M_i\mid P_i)=I(M_i;P_i\mid A_i)$, with shared context
included. The ordinary directed-information name applies to the ordered
histories above. An arbitrary partial order needs its actual read sets.

For example, if a required placement bit is a future independent fair sign,
the all-values conditional entropy is zero. Its causal cost is one bit if
placement must be known before the sign can be decoded. A grammar that
makes the sign self-identifying has changed that deadline. A selection
seed independent of source amplitudes can also have zero mutual information
with the signal and still be essential for replay. Charge all side
information at the boundary that supplies it.

### Closed example with both streams sparse

Consider a binary tree of depth $d$, known to have exactly one live path.
There are $2^{d+1}-1$ possible nodes and $d+1$ live values. Each node has
a fair independent sign $V_i$. At each split $i=1,\ldots,d$ the inherited
rule selects the child named by that sign, except when an independent
exception $Z_i$ flips it. Write $M_i=V_i\oplus Z_i$ with
$\Pr(Z_i=1)=\epsilon$. The signs here are coded as bits.

* **Up front.** All paths are equiprobable for every $\epsilon$. The
  address map alone has entropy $d$. The first $d$ signs given that map
  cost $d\,h_2(\epsilon)$ and the last sign costs one bit.
* **Interleaved.** Send the root sign. At each split a value alone means
  the inherited child. A switch followed by a value means the other child.
  The signs cost $d+1$ ideal bits and $L_M=d\,h_2(\epsilon)$, where
  $h_2(p)=-p\log_2 p-(1-p)\log_2(1-p)$ with continuous endpoints.
* **Counted.** With exactly $e$ flips there are $d+1$ value and $e$
  instruction occurrences. For $d=64,e=1$ this is 66 occurrences against
  129 with an explicit decision at every split. Given $e$, an index into
  the possible exception positions costs $\lceil\log_2\binom de\rceil$
  bits, six for this example. In the interleaving the *location* of the
  switch carries that information.

The two ideal joint totals agree. Reducing header occurrences need not
reduce joint entropy. The distribution of occupancy alone says nothing
about the residual cost. At $\epsilon=0$ a shared law can eliminate every
route occurrence. At $\epsilon=1/2$ there are $d$ bits of independent
choices left. A rare switch is still an exact positive event.

## 5. An exact grammar for an ordinary causal LM

The serialized object, its token boundaries and its learned probabilities
are three separate decisions.

### High-level encoding and decoding algorithm

1. Share the interpreter and transmit changing geometry, root availability,
   precision, inherited rules and any needed vocabulary identity. Fix a
   canonical order for siblings if one spelling is required.
2. At the prefix state take the **closure of forced consequences**. Apply
   deterministic actions, derive names, discard irrelevant subdomains and
   identify the next genuine choice. Require a unique result and finite
   progress before the next consumed symbol or stop. Compute the closure
   by a formula when possible.
3. Offer only legal next *occurrences*. An ordinary value can itself choose
   the inherited interpretation. An exception changes a binding or the
   next address. A boundary completes a scope when its end is not already
   determined. Keep enough state to determine the next legal alphabet
   from the received prefix alone.
4. Give the choices a deterministic prefix code at that state. Decode a
   complete event, apply it, and repeat. The encoder follows the identical
   state changes using the intended event. A predictor supplies
   probabilities over the emitted symbols. No probability threshold is
   needed to decide the meaning of silence.

**Why no placeholder is needed.** If a state has one possible transition,
the empty string is a valid code for it. With any other alternative,
the empty string is a prefix of every other codeword. It cannot by
itself select one branch of an instantaneous code. Factor the choice
differently. At a common boundary either a value follows directly, a
typed exception precedes it, or the scope ends. A positive value is a
witness that no optional change was emitted at that boundary. Another
possibility is to supply a count, rank, or enclosing scope length. An
unannounced pause on a transport is never evidence of a closed branch.

**Prefix proof.** Start both sides in the same state. The closure gives
the same next choices. A prefix-free assignment makes each complete
codeword unambiguous. Applying it restores the induction hypothesis and
commits the same logical event at the same address. A partial word retains
a parse state and cannot revoke a commitment. If a multi-event record
has pending changes, define the commit point at its value or explicit
boundary. The next prefix extends that result. Termination is addressed
by known extents or distinguishable end signals. If a decoder also needs
an entropy-coder state, that state participates in the proof.

### Two ordinary next-token presentations

One can use a finite union of disjoint event and operand alphabets with a
decoder-determined legal subset at each step. The grammar can renormalize a
model's probabilities over that subset. A plain unconstrained softmax on a
union vocabulary can assign mass to invalid strings. Grammar recognition
and learning a likely continuation are separate guarantees.

There is also a construction for a GPT with **only two output symbols and
no illegal next bit**. Use a finite full binary decision tree at each
nontrivial state. Label its leaves with the possible events. An internal
node always has two children. A unique leaf without a split takes no
symbol. This is an existence construction. Large sets can use arithmetic
partitions of ranks without enumerating all leaves. Require finite descent
to a completed object or an explicit stopping law for indefinite streams.

For the path above, send the initial sign as one bit. Then at each split

| Word | Committed action |
|---|---|
| `0` | Value 0 on the inherited side |
| `10` | Value 1 on the inherited side |
| `110` | Value 0 on the other side |
| `111` | Value 1 on the other side |

The Kraft sum is $1/2+1/4+1/8+1/8=1$. Both children of every internal
decision exist. With fair new signs this particular spelling costs
$1.5+1.5\epsilon$ bits per split, versus an ideal $1+h_2(\epsilon)$.
When exceptions are excluded by law the two inherited values take one
bit each. This explicit bit construction and the value/switch alphabet
above are different tokenizations of the same sparse semantic decisions.

For a finite code tree with conditional branch probabilities $p_\theta$,
a leaf has the product of the probabilities along its path. Summing over
leaves gives one by induction on the tree. A forced transition contributes
probability one and zero log loss. With a fixed known decoder state,
a standard causal LM can therefore score, teacher-force and sample the
emitted sequence via ordinary next-token conditionals. The parser enforces
meaning. A finite-context model may still predict poorly when a relevant
outer fact is too far away. Independent random access requires a restart
state or replay from a known boundary.

### Codes, tokens and bytes

Identity on the binary symbols is one lossless tokenization. Byte packing
requires a known length, an end code or unambiguous padding. Truncation
inside a record retains only earlier completed commitments. A truncated
entropy-coded suffix may need independently terminated segments for
those same cuts to stay decodable. A reversible BPE merge can remove a
legal stop or reveal a future distinction through its segmentation. Keep
the promised boundaries or give the merged spelling a suitable internal
decoder. The [separate vocabulary analysis](metadata-vocabulary-gradients.md)
derives the consequences for prediction and the output head. No training
assumption enters the prefix proof.

## 6. What the sparse form must preserve

Write $D$ for complete descriptions, $S$ for canonical sparse strings,
$\pi:D\to S$ for omission and $R$ for the promised observation. Exact
preservation means $R=\bar R\circ\pi$ for some interpreter $\bar R$.
Equivalently $R$ is constant on each fibre of $\pi$. To prove sufficiency
choose any representative of a fibre. Constancy makes the answer
independent of that choice. Necessity follows by substitution.

If the omitted facts are entailed, expand them and recover the whole
description. If they are irrelevant, the sparse string can recover a
canonical representative. For exact recovery of a schedule or an original
metadata spelling, those differences must be included in $R$.

| Algebra | Preservation law |
|---|---|
| Concatenation | Reading $uv$ from $\Gamma$ equals reading $u$ then $v$ from the resulting state, with pending operands retained |
| Identity | A removed occurrence acts as the identity on the required observations, or its deterministic effect has moved into the inherited state |
| Scope | A local binding reaches precisely its declared interior. Leaving the scope restores the enclosing binding |
| Placement | A compacted record keeps its document, address, stage, patch slot and value interpretation under the inverse map |
| Information | Every advertised prefix settles its promised view. If early disclosure is restricted, all visible lengths and control events are part of that view |
| Probability | For a law $p$ on dense histories, $p_S(s)=\sum_{x:\pi(x)=s}p(x)$. This reduces to a single term for a bijection |
| Arithmetic | Removing a use preserves the requested sum, contraction or other observation for all admissible inputs, or its distortion is part of the specification |

For an ancestral selection, closing a region removes its dependent
occurrences. It need not alter an independent branch. Repeated inheritance
of permission is idempotent. Repetition of a numerical contribution in a
sum or of a key in softmax can change the result. The observer determines
which algebra applies.

### Partial order and replay

Let $a\preceq b$ mean that committing $b$ requires $a$. Include availability,
header, opening, read, state and termination dependencies. For one fixed
compatible plan a set $I$ of commitments is legal when it is downward
closed. Unions and intersections of these ideals are ideals. Removing an
event requires removing its dependents as well, or changing their
prerequisites. For a finite ideal $I=\downarrow\max I$. Its maximal marks
plus the shared order suffice to describe membership. Sending them first
can reveal the fine support early.

For $I\subseteq J$, the replay law is

$$
\mathrm{decode}(J)|_I=\mathrm{decode}(I).
$$

Use the same versioned commitments on both sides. The final raster
may improve even while the earlier coarse observation remains recoverable.
If two incomparable enabled events can be performed in either order with
the same admissible continuations and labeled results, they form a
commuting square. Any two linear extensions of a finite partial order
are joined by adjacent swaps of incomparables. Move each desired next
event left across events it does not depend on. The local squares thus
give schedule-independent observations. A canonical order can give
identical bytes too. A shared adaptive entropy state, sibling read or side
effect can add an actual dependency.

A triangular GPT mask on a canonical order lets a later sibling condition
on an earlier sibling. If one requires the **learned probabilities** to
be independent of scheduling, fixing a single canonical order resolves
the comparison for that spelling. Equivalence under every order needs a
stronger property. A sufficient local condition is

$$
p(a\mid\Gamma)p(b\mid\Gamma a)
=p(b\mid\Gamma)p(a\mid\Gamma b)
$$

together with equal continuation laws after the square. Commuting
operations alone do not prove this. Batching sibling predictions with
no cross-read is exact for the joint probability only given the relevant
conditional independence or a joint predictor.

For compatible local descriptions on overlapping ideals, agreement on
shared events lets ordinary assignments glue uniquely by union if all
constraints are local and the union is admissible. This is the useful
part of the sheaf analogy. A global bit budget, joint fit, or exclusive
alternative can obstruct it. For example, take two disjoint blocks,
each with a nonzero detail. A best one-detail fit to each block keeps
both when joined. A best one-detail fit to their union must discard one.
Even matching budgets per sample do not force separately optimized bases
or quantizers to commute with restriction.

### How much did truncation actually remove?

Let $X$ be the source, $C$ shared context, $U=f(X,C)$ the named outer
answer, $P$ the observable prefix, and $T$ the tail. For discrete variables,

$$
I(X;T\mid P,C)=I(U;T\mid P,C)+I(X;T\mid U,P,C).
$$

Outer completeness $H(U\mid P,C)=0$ makes the first term zero. The
stronger absence of early fine disclosure requires
$I(X;P\mid U,C)=0$. A header can locate every active fine region while
the rendered image still shows only a mean. The number of adjustments,
a lexical segmentation decision or the length of the first packet can
already reveal one of those distinctions. A legal ancestor order by itself
proves neither property. For lossy output name the intended coarse view or
a distortion condition. For linear nested projections, $P_iP_j=P_i$ for
$i\le j$ is a concrete persistence law. A linear query $A$ is unchanged
by a discarded detail space $W$ exactly when $AW=0$.

A raster order for a complete image is a prediction convention. A
bidirectional calculation over an already decoded scope can read all of
it. An entropy decoder must reconstruct its next conditional from received
facts. A live source cannot supply an unreleased future frame. The
[production ordering](literal-metadata-coefficient-sequence-revision-plan.md#single-causal-product-refinement-reduction)
prioritizes temporal availability, then stage across simultaneous roots,
then stable root and generalized Morton order. Its scale guarantee is local
to an availability class. [The same events under two ragged schedules](metadata-streaming-and-bytecode.md#one-sequence-two-partitions)
can use one interpreter. Their independently chosen fits may differ.
[Exact views at successive cuts](metadata-streaming-and-bytecode.md#which-cuts-can-coexist)
must be nested even when the different possible release schedules are not.
A future change must leave a claimed online prefix unchanged, including
lengths, selection and metadata, with shared randomness fixed.

## 7. Counting and selecting a live forest

Suppose the geometry enumerates each present child with its original
digit, the $r$ roots are accepted, and the selection $S$ is ancestor
closed. Then

$$
E=\sum_{p\in S}\deg_{\rm present}(p),\qquad J=|S|-r.
$$

Here $E$ counts **asked edge questions**, $J$ counts positive answers.
Each selected nonroot has one incoming edge. The other $E-J$ edges are
the negative boundary. A negative answer eliminates the interior from
this traversal. A known generator and an agreed frontier order recover
the next addresses by retaining positives. Induction on the frontier
proves sufficiency. The selected node set determines coefficient positions
only with the node-to-row ownership, connector, validity and ordering laws.
$J$ is generally different from the number of coefficients.

### Exact indexes

For a regular $b$-ary tree, given the level counts $n_j$, there are

$$
\prod_{j=0}^{d-1}\binom{b n_j}{n_{j+1}}
$$

ancestor-closed selections with that profile. Choose the next frontier
from the present children of the current frontier. Each choice admits
the same number of subsequent choices by regularity. Transmit the profile
or derive it. A rank can replace all decisions at one level, while a
stream of local events permits earlier commits.

For a ragged tree, let $Z_v$ count possible selections under node $v$
given its selected parent. With independent subtree choices,
$Z_v=1+\prod_{c}Z_c$. Closing the entire enclosure contributes **one**
alternative. Opening it exposes the product. A mandatory node and its
mandatory ancestors drop the leading one. An empty product is one.
To count selections by row cost $w_v$, use

$$
Z_v(z)=1+z^{w_v}\prod_{c}Z_c(z).
$$

Multiply forced-root polynomials for a forest and extract the coefficient
of $z^k$ for exact cost $k$, or sum through the budget. Distinguishable
zero-cost connectors count here. If empty optional connectors are
observationally identical to absence, identify them before counting.
These are counts for the specified family of choices. Any coupling or
selector that admits fewer alternatives needs its own count. A polynomial
description alone gives no cheap execution guarantee.

### Parallel closure under a proposal budget

For a fixed exogenous proposal order, number proposal ranks from one.
Let $F$ be the forced ancestor closure and $w_v\ge0$ the number of
coefficient rows owned by a node. Define $a_v$ to be the minimum rank of
any proposal in its subtree, including itself, or infinity. For a prefix
of length $t$,

$$
S_t=F\cup\{v:a_v\le t\},\qquad
C_t=\sum_{v\in F}w_v+\sum_{j=1}^t\sum_{v\notin F:a_v=j}w_v.
$$

A node appears exactly when some proposal below it first needs it.
A subtree minimum and a prefix sum therefore charge it once. Choose the
largest $t$ with $C_t\le\max(B,C_0)$ under the forced-floor rule.
This also handles simultaneous activation of several ancestors. The
[selection record](epsilon-ztc-RECORD.md#r3--2026-08-30--parallel-complete-row-pdf-selection-unattended-to-partial)
gives the repository precedent. The proposal order, activation rank and
serialization order have distinct purposes. If a producer requires the
very selection it will choose, this exogenous-order derivation alone
cannot resolve the fixed point.

## 8. From marks to linear actions and register words

The same admitted relation has several interfaces. Membership asks if
$q$ can read $k$. Enumeration yields the addressed keys or spans.
Contraction asks directly for

$$
y_q=\sum_{k:\,\Gamma\vdash q\gets k} w(q,k)x_k.
$$

The transpose accumulates into $k$ from the same incidences. A short rule
can be cheap for one interface and expensive for another. Separate the
logical domain, the number of live records, description length including
tables and corrections, work to find or combine the records, and peak
storage including saved states and reorder buffers.

### Factored ancestor sums

For reads of all ancestors including self with $w(q,k)=u_qv_k$, let

$$
a_q=a_{\mathrm{parent}(q)}+v_q x_q,\qquad y_q=u_q a_q.
$$

Use zero above a root. Expanding by induction gives the desired sum.
For incoming adjoints $b_q$, form $s_k=u_k b_k+\sum_{j:\mathrm{parent}(j)=k}s_j$
in the reverse direction, then return $v_k s_k$ for real scalars.
A forest of $n$ nodes and $r$ roots takes $n-r$ inter-node additions
per direction. A chain represents $n(n+1)/2$ incidences. This uses the
ancestry algebra independent of whether rows have any rectangular
locality in storage. General query-dependent weights need their own
factorization. In a product order, summing over immediate parents
without handling overlaps can count a shared ancestor twice.

### Batched questions in one register

Take $W$ lane questions whose class is their lane number modulo $r$,
where $r$ divides $W$. The inherited permissions $c$ fit in $r$ bits.
With a query-specific validity word $Q$,

$$
M(c)=c\sum_{j=0}^{W/r-1}2^{rj}
=c\,\frac{2^W-1}{2^r-1},\qquad L=Q\mathbin{\&}M(c).
$$

The copies occupy disjoint bit positions, so the multiplication has no
carries between them. With $r=4$, $W=32$ and $c=0101_2$ the word is
`0x55555555`. A lookup table for these 16 patterns takes 64 bytes.
A different lane swizzle needs its own class map. More generally, if
$B_i$ names the queried lanes of class $i$, take the bitwise union of
$B_i$ for the set bits of $c$. The masks can be generated, looked up,
or inherited when the layout is known.

Population count of $L$ gives the number of witnesses. At a live lane $j$,
$\mathrm{popcount}(L\mathbin{\&}(2^j-1))$ gives its rank in the packed
word. Add earlier word counts for a global rank. A zero word can authorize
skipping a corresponding load only if it is known before the load. A lane
word is a temporary projection of queries. The [ragged present-edge
contract](literal-metadata-coefficient-sequence-revision-plan.md#single-causal-product-refinement-reduction)
keeps original digit tuples and unbounded logical arity. A register's
width sets no limit on the number of distinct children.

### Analytic traffic comparison

For $m$ groups compare a packed mask, one bit per lane, with $r$ explicit
bits per group. With $B$ common bits read per group and $T$ extra bits
of table traffic over the whole operation, the logical input ratio is

$$
\frac{m(B+W)}{m(B+r)+T}.
$$

The compact form saves logical input when $T<m(W-r)$. With $B=W=32$,
$r=4$ and a single 512-bit table load, this takes 19 groups. For large
$m$ the ratio approaches $64/36$. With arithmetic expansion the table
term disappears. If the permission bits are already part of a necessary
parent read, their incremental $r$ term disappears too. A table that
must be transmitted also has a description cost.

These are operand counts, before alignment, cache effects, coalescing,
unpacking, register pressure and output traffic. For a simple bound with
bytes $B'$ and sustained bandwidth $\beta$, integer work $I$ and throughput
$\rho_I$, floating work $F$ and throughput $\rho_F$, time is at least
$\max(B'/\beta,I/\rho_I,F/\rho_F)$ under the respective resource ceilings.
A comparison of lower bounds alone cannot rank two actual runtimes. A
mask expansion uses integer instructions. Floating-point work falls
when a contraction factors or an unnecessary numerical operation disappears.
No device speedup is asserted.

## 9. Choosing the representation of the remaining distinctions

For a fixed fidelity and promised sequence of observations, compare a
literal, a relative instruction, a shared table entry, and an entry plus
correction. For a method $m$ over $n$ uses an accounting identity is

$$
L_m=L_{\rm shared,m}+\sum_{i=1}^n
\bigl(L_{\rm choice,i}+L_{\rm operands,i}+L_{\rm exceptions,i}
+L_{\rm framing,i}\bigr).
$$

A method name can be inherited too. A data-dependent choice between
methods must be inferable or signaled. A table built from this document
is part of its cost. A shared table may be amortized over the uses that
actually share it. A learned residual vector quantizer can describe rows
of a table once. Exact address recovery then needs identical reconstructed
entries or a residual that repairs the required effects. A zero-stage
choice can still pay row framing. Section 2 eliminates the occurrence
when the inherited semantics suffice.

A small wire representation expanded to the same long neural presentation
saves transfer. To reduce context length as well, the prediction interface
must consume the short sequence or an equivalent sparse action. Compare
bits, token positions, state and work at their own boundaries. The
[historical accounting](metadata-access-RECORD.md) fixes the units for the
September example.

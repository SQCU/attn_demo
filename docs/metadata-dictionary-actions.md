# Dictionary tokens as actions in CCC

[The retied 1,024-word book](metadata-action-factorization.md) admits a
simpler exact decision than the general construction in section 4.
The derivation follows one file through sparse placement and proves
when a lookup and a count comparison suffice.

The [shared native reader](../src/data/ccc_reader.h) and its
[Mesh transport](../src/data/ccc_mesh.mm) supersede the Python input
drivers in this historical record. The original measurement commands
and their sources belong to revision `36aa6890`. For example, use
`git show 36aa6890:tools/closure_atlas/ccc_ingress.py` to inspect the
old manifest reader. Current instructions are in the [CCC guide](../docs/ccc-tokenizer.md).

21 December 2026, Pacific time · [Q29](metadata-access-SPEC.md#q29--dictionary-actions) · [CCC](ccc-tokenizer.md) · [Token-in, token-out](metadata-token-policy-replay.md) · [Residual MinGram](metadata-pervasive-residual.md)

**At a decision, a token names a disjoint class of possible complete
answers.** Its expansion can settle several outstanding byte questions.
It also incurs a commitment about how the rest can be spelled. Keeping
only the expanded bytes can lose that commitment.

## 1. What crosses the interface

Fix the public disclosure, current chart, prior, decisions already
admitted, dictionary version, numerical conventions and whose turn it is.
The CL3 reader has already exposed a role. A literal control advances
that reader. A value leaf consists of the bytes still required for
the occupied sites of **one** announced section. A pair of adjacent
digits in this string can describe sites millions of addresses apart.
No symbol, hidden position or gradient is needed for the intervening
absence. A digit `00` can itself be a real choice. There is no zero filter.

Let $X_g$ be the set of allowed complete byte answers for this leaf
from grammar state $g$. Let $e(v)$ be the nonempty expansion of ID
$v$ and extend $e$ by concatenation. For now these are plain, unmarked
bytes. All 256 atoms are present and piece expansions are distinct.
Let $T$ select exactly one tiling of every answer, with $e(T(x))=x$.
A paused state after the emitted IDs $p$ denotes

$$
C_g(p)=\{x\in X_g:p\preceq T(x)\}.
$$

Partition this set by the next ID, with a terminal branch for
$T(x)=p$. Admit exactly the nonempty branches. The following are
immediate by induction.

1. Each step preserves **every** possible completion of the chosen
   branch, including its earlier IDs. Every legal complete answer has
   one path. Every admitted finite prefix has a completion.
2. Sealing is legal exactly on the terminal branch. A forced end of a
   section takes no policy action. A stop sampled among alternatives
   does. A pause in a transport fragment does neither.
3. Expansion and taking the ordinary forced consequences recovers the
   same CL state at the end of each ID as reading those literal digits.
   A piece cannot swallow a closure, role, publication, visibility or
   actor/environment handoff. A handoff inside an otherwise open string
   needs an agreed cut or retained pending state at both ends.
4. For finite declared lengths there is progress since every ID consumes
   at least one byte. If the application adds a bound on **actions**,
   carry the remaining bound too. With unconstrained stopping, nonempty
   branches alone do not imply almost-sure termination.

Even $e(p)$ plus an ordinary literal cursor may allow too much. With
`ab` in the dictionary and $p=[a]$, literal bytes `ab` are feasible
while `[a,b]` loses to `[ab]`. The distinction belongs to the residual
language of the spelling. This is the compound version of
[the digit partition](metadata-streaming-tokenization.md#what-must-be-stable-under-generation).
A public local permutation of the live outgoing labels can follow it.

For a physically restricted beam construct the residuals **from the
admitted view**. A removed sibling can change a gap, an inherited
prediction or a compound boundary. A compound spanning two decisions
of different visibility cannot be selectively unmasked inside a logit.
Split at the disclosure or resynthesize the restricted spelling. Use
the serial ID history of the chosen traversal and the enclosing state
before each decision for the two different Engram keys. A cache of
*legal choices* may identify two histories that have quite different
model keys, latents and next probabilities.

## 2. Why the obvious checks disagree

Take atoms, `ab` and `bc`. In [PathPiece-L](https://arxiv.org/abs/2402.18376)
the minimum count for `abc` is two and the longest last piece wins,
so `a | bc` wins. With equal scores and a longest leading tie,
`ab | c` wins. Both recover `abc`. These are different action spaces
on exactly the same vocabulary. For atoms plus `abc`, each adjacent
pair of `a | b | c` is canonical on its own. The triple loses. A
pair-validity rule for a particular [BPE construction](https://arxiv.org/abs/2506.07956)
does not transfer to an arbitrary piece table.

### The splice lemma

Call a preference stable under a common right extension if a strictly
better tiling of the same bytes still wins when both append the same
sequence of pieces. Assume all segmentations have the same admissible
byte continuations. Count first, then exact additive unigram cost, then
either lexicographic width order from the left or from the right has
this property. Replacing an aligned prefix by a better one would
improve the whole answer. Therefore every **token-aligned** prefix of
a canonical answer is canonical for its own expansion.

For a canonical $p$ spelling $x$ of length $n$ bytes and a proposed
piece $v$, every challenger strictly better than $p\,v$ must have a
piece crossing $n$. Indeed a challenger cutting at $n$ cannot improve
the prefix, and on the right a single piece is strictly count-optimal
and unique. A crossing has the form $s\,t$ in the dictionary, with
$s$ a nonempty suffix of $x$ and $t$ a nonempty prefix of $e(v)$.
For count first, the best challenger using this crossing costs

$$
d(n-|s|)+1+d(e(v)[|t|:]),
$$

where $d$ is the fewest pieces on the indicated prefix or substring.
Compare to $d(n)+1$. Under longest-last order an equal count defeats
$v$ precisely when $t=e(v)$, since the crossing then ends with a
strictly longer piece. Otherwise the last piece is shorter. Thus
**only unfinished matches can impose an additional constraint**.
This is also a proof that a cut crossed by no matching piece divides
two independent tilings for these orders.

### Three missing premises

* A canonical prefix may have no legal continuation. Require exactly
  two bytes in $\{a,b\}$ and include all four pairs. Each first
  literal is canonical on its own and can never be the first action.
  Only the pairs are live. For a free string allowed to end now the
  very same literal is live.
* A previous-piece score can reverse a preference at a cut. In the
  [`abcx` example](metadata-token-policy-replay.md#canonical-admission-is-a-continuation-question)
  the two tied paths have weights .30 and .20. Appending the same
  `x` changes them to .03 and .18. The second path can continue but
  cannot close at `abc`. A score assigned only by the sampler does
  not create this problem. A score used by the *tiler* can.
* Prefix membership of generated IDs says nothing about output delay
  when **encoding incoming bytes**. With atoms and `aa`, longest-last
  emits a leading `a` on an odd run and a leading `aa` on an even
  run. There is no finite worst-case lookahead for the first ID.
  Sealing one available interval removes this uncertainty and may
  change the answer relative to one larger offline interval. Requiring
  equality across these two release schedules would contradict the
  chosen spelling rule.

## 3. Compile the count recurrence

For PathPiece-L let $D_i$ be the optimum count through byte $i$,
$D_0=0$. Let $E_i$ be the winning last piece. At position $i$ retain
only the nonempty suffixes $s$ that are **proper** prefixes of some
dictionary word. With each retain

$$
a_s=D_{i-|s|}-D_i.
$$

Include the empty prefix with offset zero. On byte $b$ use

$$
(\Delta,-|E_{i+1}|)
 = \min_{s\,b\in D}^{\rm lex}(a_s+1,-|s\,b|).
$$

Here $D$ without a subscript denotes the dictionary. Return the
winning ID. Retain $s\,b$ with new offset $a_s-\Delta$ if it is still
a proper prefix, and reinsert the empty prefix. A word can be both
terminal and a proper prefix. Doing both operations is essential.

**Proof.** Cutting off the last piece gives exactly the enumerated
predecessors. Among equal minimum counts, longer last wins. Equal
last widths identify the same piece and predecessor. Subtraction
reestablishes the invariant, so the transition returns the very
predecessor of the usual dynamic program. No absolute position enters
the state.

At most $L-1$ nonempty suffixes survive for maximum width $L$. Their
offsets are between $-(L-1)$ and $L-1$. Appending $|s|$ atoms proves
the lower bound. For the upper bound, cut an optimal path at the
start of $s$, replacing the fragment of any straddling piece by at
most $L-1$ atoms. The state is finite even for an unbounded open
string. The number of possible *states* can still be large. A bound
on the number of words in a single state cannot bound a transition
table by $O(|D|)$.

**Dominance.** Tabulate $U_s=\max_{st\in D,\,|t|>0}d(t)$ for
each proper prefix. Drop a pending $s$ when $a_s\ge U_s$. Every
future completion $st$ from that old start costs $D_i+a_s+1$.
Cutting now and spelling $t$ freshly costs at most $D_i+U_s$.
The former loses strictly. Dropping it can never affect a future
winner. This also makes the no-continuation certificate below valid
on the pruned frontier, where a geometrically crossing word may
exist but can never win.

Let `run(q,v)` advance the transition through $e(v)$ and return the
final state and last winner. From a canonical actor prefix the new
path is canonical iff that winner is $v$. Necessity follows from
the recurrence. For sufficiency the chosen edge returns to the
previous token boundary, where induction supplies the unique prefix.
A forced token of more than one byte still makes exactly one
transition at the policy interface.

This recurrence can serve three directions.

* **Bytes to IDs.** Save the winning width or ID at each byte end,
  then walk backwards from the end of the sealed string. The winners
  at other byte boundaries need never be emitted.
* **IDs to bytes.** Look up the literal expansion, update the same
  state and check the final winner. It is unnecessary to retile the
  prefix or store the winners. At the scope boundary start a fresh
  state, preserving the CL reader.
* **Next choices.** Compile the effect of a proposed word from each
  reachable state. Prefixes of dictionary words share work. If no
  retained suffix can consume a particular first byte, the row for
  every word beginning with that byte is the empty-state row. Keep
  only the exceptions where useful. The result is a function of a
  few integers, independent of the ambient extent of the source.

### Which tie orders admit which shortcut

| Rule after count | What settles the comparison |
|---|---|
| Longest last | One preceding state and the winning last ID |
| Lexicographic from the left | At the first disagreement, compare the two actions in their **common** prior state |
| Additive unigram cost | Also compare exact total costs on tied counts |
| Sum of directed bigram costs | Keep best paths per previous ID until their continuation state agrees |
| Content markers | Include the image of the reversible marker transform in the legal language |

One can choose a **new** order among shortest paths by preferring
at the *first* disagreement the action with greater $q_c(v\mid u)$,
then longer, then a fixed ID order. Here $u$ is the last **shared**
piece and $c$ is public. Later terms cannot reverse this comparison.
Offline, compute suffix counts, then pick the preferred action among
those attaining the next count. This costs $O(nL)$ with direct scores,
has the [same token count](../formal/closure/Dictionary.lean) and
preserves the splice lemma. It optimizes a different secondary objective
from [summing all bigram costs](metadata-pervasive-residual.md#2-conditional-tie-breaking-at-fixed-vocabulary).
A dictionary version must say which.

For left priorities one streaming verifier can compare alternate paths
to the **given** actor path. Keep the best count at each pending start,
and among count ties whether an alternative has already won, is still
identical, or has lost at the first differing action. When equal so far,
the actor gives both $u$ and its next choice at that boundary. Resolve
an extension at its first disagreement. Once different the flag is
inherited. At equal count maximize this three-way flag. Appending any
common suffix preserves its order, which proves this reduction by
induction. If using exact additive unigram costs minimize those between
count and the flag. Unlike a count difference, differences of cumulative
costs on competing phases need not fit in a small fixed table. The old
binary64 reverse sums also need their specified evaluation order.
Reassociation can collapse a strict comparison to a tie. Switching to
fixed point, reversing a reduction or using an approximation requires
a separate compatibility argument or a different version.

### A general exact construction, including a sum of bigrams

Here is a way to retain the original **backward** spelling law even
when the splice lemma fails. Use the backward DP as a transducer.
A right state $r(y)$ records the suffix information needed to prepend
a byte to $y$. For the directed recurrence it suffices to retain the
bounded matching fringe and the cost vectors $F(i,u)$ at the needed
boundaries, with the specified addition order. Include enough input
bytes to determine matches. Define $B_v(r(y))=r(e(v)y)$ and let
$W_v(u,r(y))$ be the winner at that new beginning for incoming $u$.

Compute $R(g)$, the set of right states attainable by **some** complete
suffix allowed from grammar state $g$. For a bounded field this can
always be defined by backward reachability on bytes, starting at the
empty suffix at legal ends. For a generated path keep the set $P$ of
right states consistent with its earlier decisions. Initially $P=R(g)$.
For an ID $v$ that consumes a valid grammar path $g\to g'$ take

$$
P'=\{r\in R(g'):\ B_v(r)\in P,\ W_v(u,r)=v\}.
$$

Accept iff $P'$ is nonempty. Update $P,g,u$ to $P',g',v$. To close,
require the actual empty right state in $P$ and a legal grammar end.
For an action budget also bound the suffix's winning count for the
appropriate incoming state.

**Proof.** For each actual admissible suffix $y$, membership of $r(y)$
in $P$ means exactly that prepending the previous expansions to $y$
selects the previous IDs at their cuts. Prepending $v$ satisfies the
old predicate iff $B_v(r(y))\in P$. The winner check is precisely the
new condition. Conversely each retained state has a witness in $R(g')$,
and both checks hold for that witness. This proves the equivalence
without ever requiring the prefix to be a legal end. For marked content,
the grammar must also express valid marker placement, unescaping and
the required count of unmarked bytes. Invertibility of a completed
marker string alone is insufficient.

The [suffix proof](../formal/closure/Canonical.lean) specializes this
argument to unmarked dictionaries using the Bellman writer. The
[worked example and state bound](metadata-canonical-actions.md) give
the precise two-octet choices and distinguish one binary64 suffix
summary from the set needed in forward generation.

A finite horizon makes this a construction, with potentially enormous
sets. An unbounded real score does not promise a small finite automaton.
The construction distinguishes an exact specification from an economical
implementation. It explains which information a purported faster
approximation would have to preserve.

## 4. Intersect with the actual outstanding choices

Let $q$ be a canonical prefix state, $h$ the pending scalar interval
and $m$ the count of occupied values still to finish, including any
partial value. A plain octet is in $[1,255]$. A rank uses the
[CL3 digit operation](../src/data/enclosure_cursor.h) with the
declared bound and the same forced quotient. If the original domain
is a singleton, all those values take zero ID positions. Otherwise
a legal piece advances $j$ complete values, may leave part of the next
one and may never consume beyond $m$.

An exact recurrence for the free body is

$$
A(q,h,m)=
\begin{cases}
\mathrm{true} &m=0,\ h=h_0,\\
\bigvee_{v:q,h,m\ \longrightarrow\ q',h',m-j}
 A(q',h',m-j)&m>0,\\
\mathrm{false}&\text{otherwise}.
\end{cases}
$$

An edge must pass the spelling transition, fit the literal grammar
and leave no partial tail at $m=j$. The legal row keeps the individual
terms with true successors. Each consumes a byte. Even a zero-completion
edge strictly advances a bounded integer. A monotone measure is the
maximum number of remaining bytes in any completion. Building only
reached pairs and memoizing equal suffix problems is exact. The
grammar does not need an array over sites.

**A certificate that avoids horizon search.** Suppose a valid next
byte $z$ cannot continue *any* unfinished match in $q$. Then the
current spelling is viable. Pick $z$ and any completion of the
remaining free digits. No winning piece can cross the cut, so the
canonical tiling on the right appends without changing the left.
This witness is never emitted, forced or shown to the model. An
even cheaper sufficient condition is an allowed $z$ absent from
all noninitial positions in the dictionary. A state-dependent
certificate can succeed when this dictionary-wide one fails.
If the certificate fails, retain the existential recurrence. Simply
assuming no extension or assuming every extension would both change
the policy. A separate action deadline needs a witness within budget.

Grammar transitions for fixed $h$ can be compiled once per ID as
$(j,h')$. Except for the end comparison against $m$, they do not
depend on $m$. In particular saturation at $m>L$ is legitimate for
**local fit**. It need not work for productivity. For one letter and
the dictionary `a,aa` the first literal is live at arbitrarily large
odd lengths and dead at even lengths. For a finite grammar the sets
of productive states for exact counts are eventually periodic. Close
zero-completion edges at a fixed count. Positive advances use only
the last $L$ such sets, so a repeated window implies repetition from
then on. This supplies another exact way to skip long runs.

This contract concerns the free CL3 field under a valid declaration.
A valid rank is not a guarantee that the edited pixels, packet syntax
or program execute under some external specification. A stricter source
language enters the product explicitly. Arbitrary generated file headers
need the declaration grammar too.

## 5. Policy gradient and locality

For sampled decisions only, write $\ell_t=z_{a_t}-\log\sum_{v\in
L_t}\exp z_v$ using the logits **after** the specified sampling
transforms. Retain $(a_t,\ell_t)$, the ordered external insertions,
positions, stop reason and immutable configuration sufficient to replay
every $L_t$. Replay the original IDs. Every coefficient, subfield or
byte within one ID receives the consequence of that one action. No
additional actor log probabilities are created by expansion. With
fixed parameters and the same numerics the replay ratio at each
decision is one. For reward on a common decoded answer the sampled
score is $\sum_t \nabla\ell_t$. A bijection transports the complete
answer probability and KL exactly. Per-action clipping, position
budgets, timeouts and per-token averaging still depend on the
factorization. See [the alias calculation](metadata-token-policy-replay.md#when-a-token-ratio-is-a-byte-ratio)
and [token-in, token-out](https://huggingface.co/blog/huggingface/tito).

There is an important stronger option when a **literal byte policy**
itself must be preserved. Let $P$ be its complete answer law. Then
the only compatible dictionary policy on live prefixes of positive
mass is

$$
q(v\mid p)=\frac{P(C_g(pv))}{P(C_g(p))}.
$$

Include terminal mass. Products telescope. The log gradient on a
compound is the difference of the conditional expected full-answer
scores on those two cylinders. It need not equal a sum of local
byte log probabilities over $e(v)$ alone. For `a, b, ab`, allow
just `a` and `ab`, each with probability one half. The first byte
is surely `a`. The first ID is `a` only half the time. The other
half belongs to `ab`. Treating the first ID's probability as that
of the first byte would overcount. An ordinary masked ID policy
instead **defines** its own byte law via the inverse. As in
[grammar-aligned decoding](https://arxiv.org/abs/2405.21047), local
renormalization has no general equivalence to conditioning a preexisting
policy on successful completion.

The likelihood normalizer needs the **whole** live set even on replay.
A checked recorded ID establishes membership only. Keep a key to
a reusable predicate or an immutable compressed row. Apply it during
the log-sum-exp reduction and include the same allowed alternatives
in the backward pass. A dense history-by-vocabulary tensor is
unnecessary. Different beams may share a predicate row while assigning
different probabilities to it. To compare beams evaluate the same
physical answer under each admitted naming state. Never replace the
collected path with that comparison spelling.

## 6. Work, traffic and latency

Let $n$ be outstanding leaf bytes, $k$ emitted IDs, $c$ literal control
bytes and $b$ bytes per ID. The dictionary default is $b=4$.
[Section 15](#15-separate-storage-from-action-choice) gives the $b=2$ case.
Writing that tape from a resident CL stream moves at least
$(n+c)+b(k+c)$ logical input/output bytes. Expanding it has the same
bound. This excludes table reads, intermediate copies, allocator and
cache traffic, output ownership and the source adapter. At a measured
bandwidth $B$, this traffic divided by $B$ is a lower bound when those
bytes traverse that interface. A warm-cache scan is not a DRAM result.

* At one autoregressive decision use a resident state and an indexed
  legality description. Reading $V$ logits may already dominate.
  A full row materialization costs $\lceil V/8\rceil$ bytes even if
  each branch lookup takes constant time. Keep a pointer or sparse
  difference when possible. Reuse across compatible hypotheses.
* On a sealed leaf, drive a compact table in one byte pass, then follow
  $k$ predecessors. For long independent leaves schedule disjoint jobs
  by observed bytes. For a single long leaf exact internal cuts are
  possible wherever no matching piece crosses. A byte pair that never
  occurs at adjacent positions inside a piece certifies such a cut.
  Do not silently create tokenizer boundaries at thread offsets.
* For an unweighted finite machine, a chunk defines a map of incoming
  states to outgoing states. Function composition is associative.
  A parallel prefix scan of these maps resolves all incoming states,
  followed by a local replay. The extra work to tabulate a large state
  space can exceed the serial cost. Matching the true state after an
  independently computed prefix is also a certificate for reusing
  its remaining transitions. Traceback still needs real boundaries.
* Plain expansion has no recurrence. For bulk work sum piece lengths
  per run of IDs, prefix-sum those totals, then write disjoint output
  ranges from contiguous bytes. The cost is $O(k+n)$ with constant
  lookup. An exact inverse of *untrusted* IDs must also check the
  spelling, roles and boundaries. Measure this separately.
* A table and a shared literal cursor can bypass rescanning, heap
  allocations per token and interpreter callbacks. Cold construction,
  warm single-stream latency, throughput across actual independent
  releases and the complete file path answer different questions.

[Finite-state transduction](https://arxiv.org/abs/2410.15696) and
[precomputing context-independent choices in XGrammar](https://arxiv.org/abs/2411.15100)
are useful precedents. The offset recurrence, its splice argument,
the CL3 product and the measurement scope above concern this particular
dictionary objective. No absolute fastest hardware claim follows
from these bounds.

## 7. Placing the same transition

[Q30](metadata-access-SPEC.md#q30--residency-and-concurrent-execution)
asks what should stay in registers, what can live in a shared lookup
table and how to separate useful concurrency from a high thread count.

### Sealed input

For the count-only recurrence with widths at most 16, set $S_i=i-D_i$.
An atom keeps $S$ constant. A match of width $w$ offers
$S_{i-w}+w-1$. Thus $S$ never falls. For $0\le j\le15$ the earlier
cut argument gives

$$
  0\le S_i-S_{i-j}\le j+15\le30 .
$$

Sixteen low bytes would suffice. [The implementation](../src/data/piece_trace.h)
uses one 64-bit register for sixteen consecutive gains. Each single gain
$S_i-S_{i-1}$ is nonnegative since an atom is available. A winning
width $w$ can improve on that atom by at most $w-1\le15$, since
$S_{i-w}\le S_{i-1}$. Thus one nibble per gain suffices. The improvement
at a new match is $w-1$ minus the sum of the last $w-1$ gains.
The sum of up to fifteen gains fits in a byte. Pair the nibbles, then
multiply by a word of byte ones to collect the required sum in the
high byte. Keep the absolute count separately. A tie still has to record the
longer edge even when the saving is zero. This history settles the
**next winner**. It cannot replace the traceback or eliminate the
parity obstruction in section 2. An optional traceback stores only
non-atom winners and widens literal runs directly between them.
A second-byte presence map needs $256^2$ bits. An absent pair can end
the match search even if the actual node IDs would occupy far more
than the L1 data cache. None of these reductions authorizes rounding
a scored objective.

### Live choice

For a closed set of compiled states $Q$, an alternative realization of
the same recurrence is

$$
 J[q,v]=
 \begin{cases}
 q' & \operatorname{run}(q,e(v))=(q',v),\\
 \bot & \text{otherwise}.
 \end{cases}
$$

Only edges out of already canonical prefixes use this table. Its
nonempty columns give the lexical bit mask. The candidate still owes
a valid and productive CL3 transition. On a 1,024-piece dictionary
with 5,109 states, $5109\cdot256\cdot8=5109\cdot1024\cdot2$
bytes. Changing the unit of access from one byte to **one ID** keeps
that particular budget. The word table can use a 16-bit destination
and a reserved impossible state. It is constant across every source
and rollout using the same spelling law. A dense table over observations
would have a different size and lifetime. The conditions change with
a larger dictionary or an uncompiled fringe.

There is a second exact saving. If the first-byte edge of $q$ agrees
with the first-byte edge at the empty state, every longer word with
that first byte also agrees. The empty state admits every single
dictionary word. A sparse representation can inherit this whole set and
store overrides, exactly as in the wire grammar. For one known action a
packed destination lookup suffices. For a normalization use the bitset,
intersect with the current scalar fit and settle the residual horizon
exceptions. Equal predicates can share memory without sharing logits.

A GPU can compile these rows cooperatively, one lane per ID. Only the
current state and winner of the short walk are needed by each lane.
The device table is shared across dispatches. Its size says nothing
about the [threadgroup-local memory limit](https://developer.apple.com/documentation/metal/mtldevice/maxthreadgroupmemorylength).
Measure the [execution width](https://developer.apple.com/documentation/metal/mtlcomputepipelinestate/threadexecutionwidth)
on the loaded pipeline. Direct AIR generation removes a shader-source
translation step. It still uses the Metal runtime to submit work.
[MPS](https://developer.apple.com/documentation/metalperformanceshaders)
and a directly emitted GPU program use the same GPU resource here.

### Plain expansion

For blocks of 16 IDs write $d_j=|e(v_j)|-1$. If every ID is an atom,
the four byte planes of the uint32 IDs give both the certificate and
the literal output in one SIMD deinterleave. In a mixed block the
$j$th output begins at

$$
 o_j=o_0+j+\sum_{k<j}d_k .
$$

The block total is enough for outer allocation. Its interior offsets
can be recovered by four shuffle exchanges on the GPU or a triangular
product on the ANE. With widths 1 through 16 and binary triangular
weights, inputs, products and all partial sums are integers in
$[0,240]$. These are representable in both binary16 and bfloat16.
This argument relies on using the unscaled operation. It does not
apply to arbitrary learned logits. A scratch tile boundary changes
no decision. Even a completely empty scratch lane is unrelated to
the policy's treatment of a real zero.

Distribute distinct work to the three devices. Charge gathering, launch,
completion, merging and all preparation against the same resident CPU
implementation. If the serial prefix and join cost $P$ and $F$ and
the disjoint bodies cost $C,G,A$, even perfect overlap takes at least
$P+\max(C,G,A)+F$. Include contention in measurements. A submitted
command and an outstanding ANE call establish scheduling. Only timestamps
on the same clock can support claims of overlapping intervals. A host
call around an ANE evaluation includes its input and output conversion.
There is no inference of engine occupancy from a host thread count.

## 8. Useful work in flight

[Q31](metadata-access-SPEC.md#q31--time-to-first-ids-and-recovered-bytes)
changes the unit of the placement decision. Count independent publications
actually being processed. A large dataset can still expose only one
dependent prefix at a time. Conversely twelve independent records can
drive the same machine concurrently, each with a different position,
header, byte length, number of values, actor and eventual result length.
There is no cross-record cut or waiting rule in the spelling algebra.

### Earliest handoff

For a complete file, the source adapter first has to produce a declaration.
Once the CL3 envelope has been written, every one of its bytes is a
literal control. Its spelling is independent of the first payload byte.
Issue the complete source-specific declaration at that instant. Count
this as one useful first fragment, even when the next value leaf cannot
be settled yet. Timing a constant signature would answer a much easier
question. A source parser needing a complete input still incurs its
whole parse latency. On a retained publication the declaration is
already ready. Returning it need not copy any later byte.

After the declaration, any cut between control bytes, at a leaf
boundary, or certified by the splice lemma for a value leaf, gives an
exact fragment. Even the concatenation of fragments used for independent
jobs must spell exactly the same IDs. For an uncommitted run of `aa`,
the unknown endpoint still matters. Predicting a legal ID and inferring
the canonical ID from an open byte string are different operations.

The inverse has three endpoints. Literal piece expansion returns the
spelling, the verified reader returns declared relations, and source
synthesis returns the ordinary file or field bytes. The last step can
include inverse traversal, complement bits and packet reconstruction.
Issue each completed answer to its consumer as soon as it is ready.
If consumers need a particular order, key completions by request and
order only within the dependent stream.

### A parallel forward pass

A cut between adjacent bytes `a,b` is certainly safe if the pair
`ab` occurs nowhere inside any dictionary piece. This is an 8 KiB
negative certificate. A hit says only **unknown**. A host can use
the exact crossing check at the edge of a cooperative tile. Inside
the tile, lanes seek a certified gap near each nominal cut. If a
tile cannot certify every cut, leave that whole tile to the same
unsplit recurrence. In particular, neither a register limit nor the
end of a SIMD lane can introduce a new boundary in the token language.

For a closed byte machine, one forward lookup per byte gives the
winner and next state. Keep the state in a register and winners for
just the lane's bounded interval in threadgroup storage. In reverse,
write the winners back to the **right** of the same interval. The
unread endpoint moves left by the piece width and the write cursor
by one, so this cannot overwrite a future read. Sum the final lane
counts by a shuffle scan to compact the selected IDs, then widen into
the final tape, interleaved with the literal controls. No new ID is
assigned to a tile. The position of every later piece is determined
by preceding counts. Padding of a device buffer never becomes data.

### Concurrency and the crossover

For a work-conserving stream of independent records let $L$ be the
mean service time with no queue, $p$ the maximum number of outstanding
requests and $d_r$ the service demand per record at resource $r$ with
capacity $c_r$. The idealized stationary rate satisfies

$$
 \lambda \le \min\{p/L,\ \min_r c_r/d_r\}.
$$

Use the actual mean in-flight latency in the first term for Little's
law. The no-queue value is an optimistic bound only when concurrency
cannot reduce mean service time. Include shared memory traffic,
command preparation, unavoidably serial parser state, retained output
and consumer handoff. Increasing $p$ can hide command latency, or make
allocator and bandwidth costs worse. It cannot reduce the service
demand of a fixed algorithm by itself.

For two paths with up-front costs $A_i$, pipeline fills $F_i$ and
stationary completion rates $r_i$, an approximate makespan is
$A_i+F_i+(n-1)/r_i$. If path 2 has the higher stationary rate,
it overtakes path 1 when

$$
 n>1+\frac{A_2+F_2-A_1-F_1}{1/r_1-1/r_2}.
$$

A slower stationary rate has no such amortization argument.
Measure the fastest useful schedule of each path separately. Publish
the arrival, first fragment, completion and last drain observations.
A pointwise minimum over a sweep is a selection estimate. Confirm a
promising operating point on another run. Avoid equating a high device
busy fraction with a short queue or a fast first answer.

## 9. Moving a declaration earlier

Write a parse result as $(H,V)$. Whenever the parser can finish $H$
before it lowers $V$, it can hand the header to the **same** CL3
writer at that point. Header emission uses only the declaration, prior
and release law. Later lowering and spelling of the body cannot
change those IDs. This does not allow guessing an unknown layout.
For PCM the dimensions and RIFF metadata can be available before
any transform. For compressed scans, the syntax and its complement
may have to be read to the end first. A cancelled or invalid input
can leave a fragment incomplete. Commit only on ordinary reader
completion.

There is an algebraic shortcut in the lowering step as well. Consider
a plane whose declared disjoint sections have a common full product
prefix. Suppose membership of each suffix coordinate is the same on
each repetition $g$ of that prefix. Let $B$ be the physical stride,
including lanes, and $b_j$ the number of ranks contributed per
repetition to section $j$. Then

$$
  gB+i \longleftrightarrow (j,gb_j+r_j(i)).
$$

This follows by counting the earlier identical repetitions in the
ordinary section rank. Compute the local map once with the declared
frontier's own inverse on the first repetition. Full identity needs
no map. If $B\le64$, a single 64-bit mask can merge **occupied** local
slots of multiple sections on export. Visit only repetitions actually
present, and empty that mask by clearing its low set bit. For the
standard $8\times8$ spectral square the successive widths per block
are $1,3,12,48$. No other dimensions of the file occur in that
lookup table. For larger, overlapping or irregular local charts use
the original general rank walk. This changes neither the parser's
choice of products nor the order of the serialized wire.

## 10. Finishing the inverse

For a free rank in $[0,H]$, write $B=128^k$ and $a$ for the low $k$
digits already seen, with every continuation bit set. For $k>0$ the
remaining interval is

$$
 1\le q\le\left\lfloor (H-a)/B\right\rfloor.
$$

The lower endpoint follows from requiring a continued integer to have a
nonzero upper part. At upper endpoint one, CL3 **must stop here**. The
quotient is entailed and the next byte may belong to a different rank.
For a final explicit digit $d>0$, a candidate assembled in a register
is therefore legal exactly when $a+dB\le H$ and $H-a\ge 2B$. The latter
condition also establishes that no shorter prefix had a forced quotient.
Older explicit-tail streams omit this second check. A single terminal
low digit has only the ordinary bound. This permits a fast path for
short complete words in the current fragment. Every other case, including
a cut, goes through the same resumable interval reader. In the other
direction write the same digits to a contiguous output span, retaining
the last three emitted octets for history at its exit. No observer can
suspend inside a fully supplied untraced write.

A second shortcut applies equally to time, space and other strip axes.
After clipping to the requested strip the last frontier axis has constant
stride equal to its lane width. Its overlapping inner interval has zero
new width. A remaining nonempty span of $m$ coordinates has exactly the
same rank and storage offsets as a single run of $m$ times the lane
width. This coalesces memory operations without adding a site. For sparse
export, seek the first occupied rank once and copy only the entries in
that run. In particular an arbitrarily large gap in rank space costs no
loop through its individual coordinates.

## 11. Document queues

The measurement unit here is a warm queue of at least 1,024 documents.
Use at least a MiB of physical source per document as well. Supply
independent documents immediately. In each request the source declaration
can be observed before the rest of the ID tape. Keep it as a view of the
prefix when a consumer needs one complete ID buffer. Offer that buffer
directly to the inverse when ready. Different requests can be at any
of those stages at the same time. The inverse receives the dictionary
and IDs alone. Compare the recovered physical bytes to the input after
the return. The entire corpus need never fit in RAM as tokens.

For document $i$ let $s_i$ be the time its source bytes are available
to a worker, $h_i$ its first published declaration, $b_i$ its complete
ID tape and $e_i$ its ordinary output bytes. The individual service
intervals are $h_i-s_i$, $b_i-s_i$ and $e_i-b_i$. Report their
distributions over the full workload. With common starting time $t_0$,
report the actual first answer, first MiB delivered, completion quantiles
and final drain. Time to the first MiB is the first event time such that
the cumulative delivered bytes reach $2^{20}$. Count each ID exactly
once, even when the complete tape also contains the early declaration.
ID storage bytes, physical source bytes and occupied token counts use
different units. Include I/O and scheduling in the queue stopwatch,
isolating the parser, transform and reader service intervals from file
acquisition. Initialization and the warmup are outside the stopwatch.

Let $S_i=[s_i,b_i)$, $D_i=[b_i,e_i)$. Overlap is measured by the
length of the intersection of their **unions** across documents.
The integrals of the two instantaneous active request counts instead
give $\sum_i|S_i|$ and $\sum_i|D_i|$. Neither sum is elapsed time.
This distinction matters when many decoded documents are already
available before the last input has been tokenized.

## 12. Calling CCC

Use one vocabulary per stream. Literal mode is `CCC()`. The public
entry point is `src.data.header`. The optional native builds and corpus
commands are in the [measurement note](../reports/2026-12-22-ccc-actions.md).

```python
from pathlib import Path
from src.data.header import CCC, LeafTokenizer, file_reader

atlas = Path("cmux-assets/main/closure-atlas")
with (atlas / "ccc/pathpiece.ccv").open("rb") as f:
    codec = CCC(LeafTokenizer.load(f), workers=1)

prefixes = []
data = (atlas / "01/full.mpg").read_bytes()
ids = codec.tokenize(data, "mpeg", on_header=prefixes.append)
original = codec.detokenize(ids)
```

`prefixes[0]` is already the beginning of `ids`. Send only the remaining
suffix after the callback. With a fragment sink use
`codec.tokenize_into(data, "mpeg", sink)` instead. It delivers the
declaration and any remaining body as disjoint fragments. Acquisition
is speculative until the observation is complete. An error can leave a
consumer with an open declaration to discard. A header is meaningful
metadata. It is too early to claim any coefficient value from that
handoff alone.

For an already acquired description use `encode` or `encode_into`.
For an already written publication use `pack` or `pack_into`. On return,
`expand` gives the raw dictionary spelling, which can still have text
markers and lacks a canonicality check. `unpack` verifies the spelling
and retains the reader. `decode` returns the typed description.
`detokenize` returns the ordinary physical bytes. Where no marker
inversion is needed the latter two can compare with the immutable
expansion directly, without a second retained wire.

### Independent arrivals

The inner worker count concerns *one* spelling or expansion. The pool
size concerns independent open observations. Here each worker can pass
its answer to the next consumer immediately. No result waits for an
earlier unrelated index. Supply separate sinks or make `accept` safe
for simultaneous calls.

```python
def serve(channel, request):
    raw, kind, options = request
    return channel.tokenize(raw, kind, **options)

def process_available(requests, accept):
    with codec.pool(12) as pool:
        pool.consume(serve, requests, accept)  # accept(index, ids)
```

`consume` takes a ready, indexable sequence. It queues small indices
and launches one draining task per active channel. A consumer needing
individually arriving requests can use `pool.submit(CCC.detokenize, ids)`
and consume each future on completion. A release that inherits a prior
still needs **its own** committed prior. Use `encode_many` and
`decode_many` for that ordered stream. No worker limit is part of a
source declaration.

With the optional Mesh build call
`codec.prepare_mesh(library_bytes, pack=True)` once, before making the
pool. This uses direct AIR on eligible forward tiles, with the CPU
handling ordinary expansion. Passing `ane_rows=0` enables GPU-assisted
expansion too. A positive multiple of 64 adds the optional ANE scan.
`codec.pool(12, device_requests=4)` gives four channels device queues
and leaves eight on the CPU. Every channel owns its scratch. Immutable
dictionary tables are shared. Only the compiled library is executable
input. The documents and their IDs remain data.

### Actions and their probability

Here is the small exact example used by the [sign observer](../tools/closure_atlas/ccc_cylinders.py).
For each occupied site, rank byte `00` means positive and `01` means
negative. The four new IDs name every pair in lexicographic order.

```python
atoms = LeafTokenizer().pieces
pairs = (b"\x00\x00", b"\x00\x01", b"\x01\x00", b"\x01\x01")
leaf = LeafTokenizer("pathpiece", atoms + pairs)
state = leaf.actions(3, alphabet=(0, 1))
before = state.bits()
state.take(1)
after = state.bits()
state.take(256)
```

With three ranks, the first live set is `{0, 1}`. After ID 1 it is
`{256, 257, 258, 259}`. The answer `01 | 00 00` is exactly the path
`[1, 256]`. With two ranks, the first live set contains only the four
pairs. The same phenomenon persists for orders $2^{48}-1$ and $2^{48}$
in the [direct observations](../cmux-assets/main/closure-atlas/ccc/actions/signs2.tsv).
There is no buffer of that length. The sparse CL3 example uses a domain
of $2^{48}$ and just three occupied sites. These are different sizes.

For a real value section use the existing reader, with its declaration
and support already delivered. `reader.take(wire, 0, stop_before=0)`
can stop an available unmarked tape at its first free value. Call
`field = codec.actions(reader)` there. Bit `k % 8` of byte `k // 8`
in `field.bits()` says whether ID `k` is live. `field.take(k)` consumes
one chosen ID on **that same reader**. `field.read(packed_ids)` commits
an already selected run of whole native uint32 IDs. Continue with
ordinary controls or the next field when `field.complete` holds.
Never feed the same expansion to the reader twice. The profiling
observer also exposes the size of each live set, with no model logits.

Suppose positive ranks are independent with probability $p$.
Under the induced **byte law** the two policy factors for this example
are $1-p$ and $p^2$. Changing $p$ from $1/2$ to $3/4$ gives likelihood
ratio $(1/2)(9/4)=9/8$. The derivative of the log path probability
with respect to the shared Bernoulli logit at $p=3/4$ is
$2-3p=-1/4$. Three signs, two actions, no factor for the skipped sites.
If a model assigns its own next-ID probabilities, log those actual
normalized probabilities. The example makes no assertion that its
logits are a product of Bernoulli probabilities.

## 13. What can still serialize

A high average number of busy CPU threads leaves the critical path of
one document open. For each return, partition its service interval by
the innermost active operation. Keep the CPU time of that calling thread
separate. Waiting for the GIL, native workers, I/O, a device or a turn
on a core all contribute to elapsed time. A helper's CPU time contributes
to process CPU time and falls outside that of its caller.

Over a full queue of documents define $A_j$ as the sum of exclusive
elapsed times in operation $j$. Then $A_j / T$ is the time average of
the number of requests in this operation over queue wall time $T$.
The sum of device command durations divided by $T$ is an upper bound
on the fraction of time within any of those command intervals, since
overlapping intervals can count twice. Neither this nor the number of
SIMD groups measures execution unit utilization. Measure the public
tokenize and detokenize calls, keeping diagnostic instrumentation out of
the latency comparison. Attribute spelling verification, source syntax,
physical reconstruction and the closure traversal independently.

The splice lemma gives a second way to do strict inverse verification.
The receiver already has a complete path. At each proposed ID edge check
that its ending winner is the proposed ID in the state reached from the
current **leaf** start. If the preceding path was canonical, the winning
last edge points back to its end and extends that canonical path. Induct
over the IDs. The converse follows by replacing a losing aligned prefix.
There is no need to retain a second traceback. Literal control runs still
require literal equality. No edge may overrun a control or a leaf end.
A word transition without a legal spelling is a failure even if the
decoded bytes match. Sufficient data for this check are the reader's
exact span boundaries, the dictionary, the validated expansion widths
and an integer state. This equivalence applies to unmarked PathPiece-L.
A scored or marked leaf keeps its own order and inverse.

### Sparse runs as an independent map

Let the sealed rows be $(s_i,v_i)$, $0\le i<k$, strictly increasing
sites in $[0,N)$. Run starts are exactly $i=0$ and $s_i>s_{i-1}+1$.
Set $b_0=0$ and $b_i=s_{i-1}+2$ at later starts. The count $k$ is
written once in its usual interval. At each start, the remaining count,
free slots, gap and extra length are

$$
 m=k-i,\quad f=N-b_i-m,\quad g=s_i-b_i,\quad
 a=\max\{j-i:j\ge i,\ s_j-j=s_i-i\}.
$$

The last set is a single interval because the displacement is
nondecreasing. Emit $g$ in $[0,f]$ if $f>0$. Emit $a$ in $[0,m-1]$
only if $g<f$ and $m>1$. This is precisely the state that the
resumable run cursor reaches by consuming previous runs. No previous
encoded digit, accumulated run length, dense bitmap or chosen tile
width is an argument. Concatenate the results in start order. Values
are another independent map, joined at the offsets given by the same
disclosure schedule. CL3 rank continuations still omit the forced top
quotient. This is a way of executing the existing wire law in parallel,
including a run crossing any number of compute tiles. A cut in the
work never inserts an extra run. On incremental input the receiver
still needs enough bytes to determine its next interval.

The physical data path can omit the intermediate run vector on write.
The caller already owns the sorted rows and an observer can recover
any requested runs from those rows. The live and tracing paths retain
their complete cursor state. Compare to the reference using exact
per-file ID digests, prefix lengths, physical restoration and actual
queue times on the same manifests.

### Local storage and bandwidth

A site can range over a 64-bit domain and its signed value can require
64 bits. Neither fact implies that each present pair needs two 64-bit
lanes throughout execution. For a relation storing $k$ active pairs,
the interleaved representation with a 32-bit unsigned site and 32-bit
signed value occupies $8k$ bytes when every pair fits. Exact widening
of the present pairs at the first exception changes this to $16k$.
The decision belongs to this allocation alone. No changes to the
external pair representation, the wire, the ID width or the publicly
declared site extent follow. In particular a single site near $2^{48}$
promotes only the small occupied list that contains it.

The occupancy and rate questions are distinct. Compare the process's
CPU time divided by wall time, the union or sum of command intervals,
and system-wide memory controller read and write histogram bounds over
the same queues. A nominal 153 GB/s interface would spend at least
$16k/(153\cdot10^9)$ seconds on a single 16-byte stream of $k$ entries
if those bytes all crossed that interface. A source with several such
walks can be limited by memory while delivering a much smaller rate
of physical file bytes. A lower observed bandwidth at equal or lower
elapsed time can be an improvement. An integer search, prefix scan,
conditional store or Huffman read is not an FP4 matrix multiply. The
peak tensor operations rate supplies no meaningful utilization fraction
for those operations.

## 14. Physical arrival and semantic release

A read addresses a physical interval $[o,o+n)$. A release identifies
an observation, its declared past and the part of the observation now
available. A dictionary action selects the next string permitted by the
current reader. These are different indices. In particular, a Metal I/O
buffer can contain several complete documents. Neither its length nor
its completion order changes a logical enclosure or a token.

For independent documents with immutable byte spans, let $a_j$ be the
time the read for range $j$ finishes. The earliest time an in-order
consumer can see it is bounded below by $\max_{i\le j}a_i$. Retain
the physical range index, release by completion, and that input bound
falls to $a_j$. The potential head-of-line wait removed for that range
is $(\max_{i\le j} a_i)-a_j$. This difference need not translate into
time saved at the end of a busy queue. For a release with prerequisites
$P(j)$, readiness still requires

$$
  t_j \ge \max\left(a_j,\;\max_{i\in P(j)} c_i\right),
$$

where $c_i$ is the time at which prerequisite $i$ was committed. A source
whose header or prior is still missing must wait. An independent JPEG
elsewhere in the same extent can proceed. The caller assigns readiness
using the declared graph. A reader of physical extents alone has no
authority to infer dependencies from file positions.

### Supplying a native window

With the Metal I/O build, the same pool used in section 12 can take a bounded
iterable. In this example `regions` is a sequence of physical
`(offset,size)` pairs for **independent complete** records and
`descriptions[index]` supplies the corresponding source kind and
the parser's options. Gaps between requested extents cost no loads
from the reader. The parser still has to examine the syntax that tells
it an interior is empty. A partially received value cannot be treated
as an absent value.

```python
from src.data.header import FileInput

file = FileInput(path, cache_bytes=128 << 20)

def arrived():
    for index, page, age_ns in file.read(regions, depth=6):
        kind, options = descriptions[index]
        yield index, (memoryview(page), kind, options)

with codec.pool(12) as pool:
    pool.feed(serve, arrived(), accept, pending=24)
```

`file.read` issues an initial window and issues a replacement as each
completed page is taken. The handler only pushes a slot number into a
preallocated native queue. The consumer waits for any completion while
the Python lock is released. `age_ns` measures time since issuing that
request, including time spent waiting for a consumer. It is not device
service time. Slabs remain pinned until the last alias is released, so
a reader may safely retain a view after reusing the request slot. The
cache limit accounts for idle allocations. Live input storage also
depends on the number of pending, active and externally retained views.
A caller that retains all outputs can exceed memory at any queue depth.

The measurement adapter (`ccc_ingress.py`, revision `36aa6890`)
groups neighboring records into complete extents, then provides
slices identified by the original manifest. A single source can also
arrive over a paired Mesh connection (`enclosure_fabric.h`, revision `36aa6890`).
Only the endpoints and page indices travel on the control path.
`FileInput` places a file request in contiguous send pages. Each slot
has its own reservation. The sender issues page descriptors and reuses
a slot only after its sequence credit returns. The receiver linearizes
scattered arrivals into an owned slab before crediting the slot.
These page numbers and credits never enter the CL3 wire. The receiver
can call the same `serve` on the result.

`FabricInput.publish(buffers)` serves an existing source in memory.
The caller supplies a sequence of nonempty contiguous byte spans and
keeps the contents stable through return. For example, a running
interpreter can supply buffers containing the releases it just closed.
The caller need not open a file. The sender retains the buffers through
the last credit in that batch. Each occupied extent takes one copy
directly into a free registered slot. The result is the sum of timed
copy intervals in ns. The method releases the Python lock during
copying, submission and credit waits. It shares the same endpoint,
page descriptors, credits and receiver as `pump(file,regions)`, which
can load into registered storage directly.

The endpoints agree on the ordered lengths of the transport extents
before each batch. In the working example (`ccc_fabric.py`, revision `36aa6890`)
each side has the manifest, calls `ready()`, and runs its side of the
exchange concurrently. The sender calls `publish(buffers)` once. The
receiver calls `take(n)` once per agreed length. Each returned slab can
outlive the slot credit. A round trip can finish on the receiver with
only its IDs after the last source alias goes away. A producer with
bounded memory can issue successive batches of independent records,
releasing each group of source buffers after its own credits return.
The [measured example](../reports/2026-12-22-ccc-actions.md#starting-the-sender-with-bytes-in-memory)
holds a repeatable corpus on the sender to isolate transfer costs.
The [disjoint selection](../reports/2026-12-22-ccc-actions.md#reading-only-requested-documents)
gives explicit offsets and kinds to exercise one queue across formats.

### What is actually measured

Let $B$ be the physical bytes in completed requests, $W$ the complete
CL3 bytes, $K$ the number of IDs, $t_L$ the separate load time and
$t_F$ the resident forward time. Report $B/t_L$, $B/t_F$ and $K/t_F$
with their distinct units. A forward with prefetch can overlap
acquisition with syntax and spelling. Its latency depends on the actual
release times, finite buffers, CPU and memory contention. The sum of
the isolated stage times is not a throughput prediction. For a
consumer of $r$ IDs per second, the locally observed necessary rate is
$K/t\ge r$ on the same tape mix and across the same workers. A
concurrent trainer can change that rate. A file queue alone cannot
establish trainer saturation.

The [measurement record](../reports/2026-12-22-ccc-actions.md)
retains separate runs for acquisition, syntax, canonicalization,
spelling, inverse, overlapping forward and the continuous round trip.

## 15. Separate storage from action choice

The wire grammar, the vocabulary and the integer used to hold one
identifier are three parameters. The same native GPU pack and host
inverse can now exchange two bytes per ID, including controls, when
the full dictionary fits. Literal mode still uses one byte. A dictionary
defaults to four. Select the shorter representation explicitly.

```python
from src.data.header import CCC, LeafTokenizer

with dictionary.open("rb") as f:
    codec = CCC(LeafTokenizer.load(f), workers=1, id_bytes=2)

ids = codec.tokenize(page, kind, **options)
raw = codec.detokenize(ids)
```

Here `page` is the original source view and `options` supplies the
adapter's declared conventions. Keep `ids` as its native typed view.
If raw storage is persisted, the endpoint convention must name
integer width and byte order. Neither can be inferred by counting
payload bytes. A receiver consuming several fragments must align
the byte stream on complete ID boundaries before offering the IDs.

Write $J$ for a logical sequence and $S_b$ for fixed-width storage of
that sequence. For $V\le 2^{8b}$, reading a complete stored element is
an inverse on the vocabulary. For every prefix of $j$ **elements**,

$$
 S_b(J_{<j}) = S_b(J)_{<bj}, \qquad
 S_b(J \mathbin\Vert K) = S_b(J)\mathbin\Vert S_b(K).
$$

Consequently the first $j$ actions present the same sequence of
choices to the reader. Induction on $j$ preserves the inherited state,
support, decoded values, legal action set and all contexts built from
those logical actions. The policy's decision count, probability and
score gradient are unchanged at fixed logits. A byte hash over ID
storage is representation dependent. Normalize to a declared width
and byte order for comparing logical identities. A cache that stores
arbitrary byte blocks must account for the layout explicitly.

`CCC.ids32` widens typed short IDs when a consumer requires native
32-bit elements. The ordinary host inverse reads either typed view
directly. The optional device expansion and the pending byte buffer
in `decode_many` use the wide convention. Comparing digests in the
measurement tools also uses the wide convention, after the timers.
A short tape with $K$ elements saves $2K$ bytes of storage and $4K$
logical bytes for one complete write followed by one complete read.
These are endpoint counts. Repeated reads, caches and conversions
change traffic at a particular memory interface.

### Place the observed action before the dependent state

In [the completed spelling verifier](../src/data/piece_check.h), let
$q$ be one of $C$ continuation classes and reserve $q=C$ as an
absorbing reject state. Each observed ID $i$ has exactly one successor
$J(q,i)$. An array of 16-bit successors has two equivalent addresses,

$$
 A_{\rm state}(q,i) = 2(qV+i),\qquad
 A_{\rm action}(q,i) = 2\big(i(C+1)+q\big).
$$

Both layouts store $2(C+1)V$ bytes. In the second layout the base
of the entire column is computable from $i$ while the previous lookup
is still producing $q$. Only the final indexed access depends on $q$.
Moving the cell does not change the successor. The same induction
therefore proves identical acceptance up to and including reject.
This argument removes dependent arithmetic. It gives no permission
to guess a state, change the order or start at a worker boundary.
An independent restart still needs a certified cut from section 6.
The quotient suffices to verify a completed spelling. The live cursor
needs the full problem of which actions can extend the current prefix.

For $C=2,660$ and $V=1,024$ this is 5,449,728 bytes. The
[edge comparison](../cmux-assets/main/closure-atlas/ccc/actions/documents/columns-edges.tsv)
covers 5,231,616 transitions from the unquotiented states. The
[measurement record](../reports/2026-12-22-ccc-actions.md#placing-the-verifier-table)
covers the corresponding time, complete tapes and source comparisons.

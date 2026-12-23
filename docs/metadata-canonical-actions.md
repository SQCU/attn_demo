# Which token paths must a CCC sampler admit?

[Q42](metadata-access-SPEC.md#q42--can-every-canonical-continuation-survive-incremental-filtering) ·
[Two-byte observations](../cmux-assets/main/closure-atlas/ccc/laws/mingram/short.tsv) ·
[Formal argument](../formal/closure/Canonical.lean) ·
[Action probabilities](metadata-token-policy-replay.md)

[Q43 constructs the count-preserving alternative](../reports/2026-12-22-ccc-retie.md)
on the actual MinGram word entries. Both scored and longest-last
spellings remain available. Select one rule before starting a tape.

**A chosen token makes a commitment about the remaining answers.**
The commitment can be an exclusion even when that token expands to
just one byte. This is the same question as deciding which support
positions are still possible after a gap.

## The 513 alternatives

**All 513 two-atom aliases can be eliminated locally, at any length.**
If two adjacent atomic IDs within one free leaf expand to a single
dictionary word, replacing both by that word leaves exactly the same
bytes and saves one ID. No completion can make that run minimum-count.
The same argument rules out any strictly shorter replacement of any
aligned run. [`Bellman.local_minimum`](../formal/closure/Canonical.lean)
proves this independently of scores and of the surrounding path.

The predicate can be as small as the previous atom (if any), the
candidate atom and a pair lookup. Reset it at a leaf boundary. Keep
literal controls outside this calculation. The predicate by itself
cannot detect equal-count losers, longer shortcuts or an earlier choice
for which every possible continuation will eventually be rejected.

Take a fresh unmarked octet leaf. Placement has already announced
exactly two occupied sites. Each owes an octet in $1,\ldots,255$.
The [published book](../cmux-assets/main/closure-atlas/ccc/mingram.ccv)
has 513 two-byte words, all with nonzero bytes. Define $B_a$ to be the
set of octets $b$ for which $ab$ is a word.

* Offer every pair ID. It finishes the leaf.
* Offer the atom $a$ when its residual set $\{1,\ldots,255\}\setminus B_a$
  is nonempty. After it, offer exactly the atoms in that residual set.

The largest $B_a$ contains 116 octets. Thus all 255 first atoms are
live. There are 768 initial choices and exactly
$513+\sum_a(255-|B_a|)=65,025$ completed paths, one per possible pair.
This is an exact incremental filter for this field. The rule needs
only a lookup in the pair relation and the remaining count. Every pair
shortcut removes exactly one longer spelling.

For $a=128$, the two entries are `518 → 128 1` and `781 → 128 3`.
Choosing the atom `128` implicitly excludes 1 and 3. It leaves **253**
continuations. With the first byte fixed at 128 and a uniformly
distributed second byte $Y$, the first ID $A$ already conveys
$I(Y;A)=h_2(2/255)+2/255\simeq0.074$ bits. Here $h_2$ denotes binary
entropy in bits. The only three outcomes of
$A$ have probabilities $253/255,1/255,1/255$. No extra ID represents
the exclusions.

Now announce **three** occupied sites. For `128 1 168` there is no
three-byte word. The only minimum-count alternatives have the following
scores, obtained by adding the two stored log scores.

| IDs | Expansion by piece | Score |
|---|---|---:|
| `128 399` | `128` then `1 168` | −13.387395 |
| `518 168` | `128 1` then `168` | −13.571008 |

The first wins. Both paths survive the adjacent-atom check. After
`128`, forbidding every ID whose expansion begins
with 1 would discard `399`. The two-byte restriction depended on the
remaining extent. All these calculations use the actual word entries
and the [writer's comparison](../src/data/piece_engine.h). They are
distinct from the [measured reader behavior](../reports/2026-12-22-ccc-laws.md#what-happens-on-a-generated-alternative).
The scored reader consumed the 513 alternate two-atom paths. Its
strict close rejected every one. Both raw ID sequences expand to the
same bytes. Only one survives the strict decoder. The
[longest-last reader](../cmux-assets/main/closure-atlas/ccc/retie/longest/short.tsv)
now excludes all 513 before consuming the second atom.

## The second inverse fixes the complete language

Fix the public state $\gamma$. It includes the declaration convention,
prior, releases, visibility, handoffs, dictionary and numerical rule.
Include any additional distinctions that must round trip in the object
$x$. The [same snapshot bytes](../reports/2026-12-22-ccc-laws.md#did-the-omitted-occurrences-occupy-memory-first)
can have different encodings as an ordinary byte field and a stack.
If both choices are legal, the file bytes alone cannot identify which
one was used. Either condition on that distinction or retain it in $x$.

Write $E:X\to V^*$ for the deterministic encoder and $D$ for the
possibly partial expansion and parse. Given $D(E(x))=x$, define
$N=E\circ D$ where defined. Then $N^2=N$ and

$$
N(a)=a\quad\Longleftrightarrow\quad a\in E(X).
$$

In one direction take $x=D(a)$. In the other use the file inverse.
For a sampler language $A$, coverage asks for $E(X)\subseteq A$.
The second inverse on every admitted answer asks for $A\subseteq E(X)$.
Together they force **exactly** $A=E(X)$. On the image alone the
second inverse is automatic. Requiring it on every concatenation of
arbitrary dictionary IDs is impossible wherever an admissible compound
and its component atoms both denote the same answer. See [`admission_iff`](../formal/closure/Canonical.lean).

## Which prefixes are live?

For the committed IDs $p$, retain

$$
C(p)=\{x\in X:p\preceq E(x)\}.
$$

Offer ID $v$ iff $C(pv)$ is nonempty. Allow termination iff $p\in E(X)$.
The next-ID classes and the terminal case partition $C(p)$. Each legal
complete answer supplies a witness for every one of its prefixes. Every
offered action has a witness. This is the unique mask on reachable
prefixes if we require coverage and forbid dead ends. For unbounded
streams, finite extendibility alone gives no guarantee of eventual stop.

A prefix need not be closable. With a two-byte field and a book
containing **all** pairs, every one-byte literal spells itself correctly
in isolation, yet no literal is a viable first action. A verifier that
can only re-encode what it has received so far solves a different problem.
The [earlier derivation](metadata-dictionary-actions.md#2-why-the-obvious-checks-disagree)
also gives a previous-piece tie score for which later material changes
the best earlier tiling without a word crossing the cut.

## A backward writer supports a forward filter

For one unmarked leaf let $T(y)$ be its exact winning path, $w(v)$ a
word, and $r(y)$ a summary of a possible future byte suffix $y$.
A sufficient summary supports two operations.

$$
B_v(r(y))=r(w(v)y),\qquad
W_v(r(y))=[\operatorname{head}T(w(v)y)=v].
$$

Start with $P_\epsilon(s)$ true and update by

$$
P_{pv}(s)=P_p(B_v(s))\land W_v(s).
$$

[`RightState.split`](../formal/closure/Canonical.lean) proves the invariant

$$
P_p(r(y))\land T(y)=q
\quad\Longleftrightarrow\quad
T(w(p)y)=p\,q.
$$

The proof follows the writer's actual winning suffix. It never scores
an unfinished prefix as though it ended there. For grammar state $g$
let $R(g)$ be the set of summaries of all suffixes legal from $g$.
Simulate the candidate expansion on the outstanding sparse questions.
If it fits and leaves $g'$, offer it precisely when

$$
\exists s\in R(g')\; P_{pv}(s).
$$

At a legal end ask $P_p(r(\epsilon))$. These are `live_iff` and
`close_iff`. The only information about the future here is quantified
possibility under the admitted state. Supplying the actual training
suffix would leak its answer. At a CL3 cut the state carries any pending
digit, the remaining occupied count and its legal alphabet. Nothing
requires iterating over vacant coordinates. If the task requires
executable programs or valid reconstructed media, those additional
restrictions must be in the grammar. A legal scalar alone supplies
no such guarantee.

### How big is a sufficient summary?

There is a concrete bound for the current [unmarked backward recurrence](../src/data/piece_engine.h),
which minimizes count and uses a stored binary64 score and then leading
width on ties. [MinGram](https://arxiv.org/abs/2606.27019) uses the same
primary and secondary objectives. Let $L$ be maximum word width. At the
front of $y$, store the first $L-1$ octets or the available shorter
length, together with the winning counts and scores for $y[j:]$ at
$0\le j\le\min(L-1,|y|)$. To prepend one octet, every matching word
looks up one of these suffixes. Compute the new front by the original
comparison, shift the remaining entries, and discard the oldest.
Prepend the bytes of $w(v)$ from right to left. The last winning ID
settles $W_v$.

Only count differences $d(y[j:])-d(y)$ matter. They lie in
$[-j,L-1]$. Prepending $j$ atoms proves the lower bound. For the upper
bound cut the winning path at $j$ and replace the fragment of a crossing
word by at most $L-1$ atoms. All future comparisons use the same count
offset, so it may be subtracted again after the update. Keep **absolute**
score bit patterns and the writer's evaluation order. Floating point
addition need not preserve the ordering of two nearly tied sums under
reassociation.

For the actual $L=12$ book a sufficient representation uses 11 octets,
4 bits for the truncated length, 11 signed differences encoded in
5 bits each, and 12 binary64 scores. That is at most **915 bits for
one possible suffix summary** before alignment. This calculation assumes
the fixed numerical convention and representable input lengths. It is
a representation bound, with no estimate of the number of reachable
summaries, the set $P$, or the size of its intersection with the grammar.

The distinction matters. Starting with the empty summary, one can run
the writer backward over proposed IDs, rejecting each losing head.
Reversing this finite recognizer and tracking sets of states gives
an exact forward recognizer. A bounded grammar also permits exhaustive
backward reachability. Either construction can be expensive. Lean checks
the equivalence **given** the summary operations and the suffix law.
The arithmetic bound above is a separate derivation. A compact compiled
filter for this scored book has not been demonstrated.

## What is optional and what is forced?

1. **Require canonical answers.** Use the exact residual language.
   Literal digits already partition possible answers. The
   [PathPiece-L machine](metadata-dictionary-actions.md#3-compile-the-count-recurrence)
   gives a compiled option for declared unmarked value fields.
   Keeping the **same words and boundaries** and changing only the
   minimum-count tie rule [preserves the optimal count](../formal/closure/Dictionary.lean) on every leaf.
   Some action IDs, local frequencies and Engram keys can change.
   Version that choice. Two separately trained vocabularies need not
   have the same counts.
2. **Require causal disclosure.** Decide spelling inside each admitted
   disclosure. Even an atom can reveal information about other bytes
   through the alternatives it excludes. Give a later release, a private
   refinement or an external reply a separate spelling problem wherever
   the earlier choice must be independent of it. An ordinary transport
   pause keeps the unfinished state. Requiring immediate, immutable
   output for **every** raw byte prefix would force one ID per byte in a
   plain concatenative dictionary with nonempty expansions. Each added
   byte must add at least one ID. CCC commits at declared cuts instead.
3. **Require faithful policy replay.** Store the sampled IDs, pre-action
   context, actor ownership, behavior log probabilities and the rule
   for all legal alternatives, including termination. If the actor
   contributes `a` and a tool contributes `b`, re-encoding the joined
   bytes as `ab` destroys the boundary even if that joined spelling is
   canonical. See [Token-In, Token-Out](https://huggingface.co/blog/huggingface/tito).
   Replay can be exact for an explicitly alias-tolerant policy too.
   With aliases the probability of the decoded answer sums over paths.
   Under both inverses the sum reduces to one product. An actual policy
   ratio and a decoded-answer ratio can otherwise differ, as in the
   [worked example](metadata-token-policy-replay.md#when-a-token-ratio-is-a-byte-ratio).

A mask defines which transitions exist. A masked softmax also assigns
probabilities, and those normalizers must match on replay. Local masking
generally changes the probability law relative to conditioning an
unconstrained model on eventual success. See [Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047).
Neither law needs to inspect hidden training labels to compute the
canonical support.

## Proof record

[Lean 4.34.0 output](../cmux-assets/main/closure-atlas/ccc/laws/canonical-proof.txt)
from `sh formal/closure/build.sh` at `46457dc1` includes the eight
declarations from `Canonical.lean`. The parameterized result concerns
the [suffix recurrence](../formal/closure/Continuations.lean) on a
fixed unmarked dictionary. A previous-piece score requires the previous
piece as additional state, as in the [general construction](metadata-dictionary-actions.md#a-general-exact-construction-including-a-sum-of-bigrams).
No change to the native reader or its admission policy is implied.

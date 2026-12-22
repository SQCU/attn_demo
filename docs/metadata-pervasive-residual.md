# Pervasive residual MinGram and the cost of a prediction

21 December 2026, Pacific time · [Supplied report I](metadata-reports/pervasive-residual-mingram.txt) · [CCC as implemented](ccc-tokenizer.md) · [Report II on learning the declaration](metadata-induced-enclosures.md)

**What should a dictionary learn once a receiver can supply inherited
facts for free?** The first report proposes fitting MinGram only on
outstanding bytes, then using the enclosing environment and predecessor
to choose among equally short paths. The immediate comparison fixes
the source, the declaration, the disclosure schedule and the dictionary.
That isolates a change of spelling at identical token count.

The supplied text is preserved separately, including its strong claims.
Here the algorithm, implications and proposed measurements have separate
status. The [December implementation](../reports/2026-12-21-ccc.md)
already fits MinGram on CL value intervals. It does not yet estimate
contextual transition tables or choose a new latent chart. No downstream
learner was fitted for these reports.

## 1. Specify the inverse before pricing a gain

Let $A$ be the public information available by the deadline. Let $C$
be the declaration and common bindings, $R_m$ the local residuals
(including choices of support), and $\Pi$ the remaining physical order
or presentation information. Given $A$, suppose these are a deterministic
invertible factorization of the promised object $X$. The chain rule gives

$$
H(X\mid A)=H(C\mid A)+
\sum_m H(R_m\mid A,C,R_{<m})+
H(\Pi\mid A,C,R_{1:M}).
$$

The final term disappears when the promised object is the addressed
relation modulo the permitted reschedulings, or when the order follows
from the preceding facts. For a byte-exact file it must be paid whenever
the physical ordering is otherwise lost. If a representation choice is
random or the selector uses private side information, account for that
choice too. The grouping itself can leak a hidden sibling. Use the
[admitted-evidence criterion](metadata-query-evidence.md) at each cut.

Pervasion is literal. At the scope $C$, bind the common fact once.
Inside $m$, compare to the inherited fact, send only the exceptional
locations, then the changes at those locations. Write a nonempty local
value string only if choices remain. Presence of an independently
observed zero follows the source law. Never infer absence from an
integer's numerical value. In CL3, support can be a count and runs,
and the next position can be forced. `Skip`, `Change` and `Seal` name
decisions in the supplied argument. They need no separate reserved IDs.

The following distinctions matter for the reported lower bound.

* For a uniquely decodable $V$-ary code of complete messages conditional
  on $A$, $\mathbb E K\log_2 V\ge H(X\mid A)$. Include termination,
  supplied lengths and the map in that contract. With a free external
  length, the basic general inequality includes $H(K\mid A)$ on the
  capacity side. Correlated records can share information in any joint
  code. A sum of marginal entropies prices separately modeled records
  under additional restrictions.
* A difference between two lower bounds cannot prove an achievable
  saving. At $w=64$ and maximum token width 16 the length argument alone
  gives 4,000 positions for 1,000 records. Four aligned pieces per row
  suffice when one 16-byte piece covers every one of a small set of
  field variants and the other three are fixed. The reported 5,000
  requires extra restrictions. A contiguous token can memorize a
  variant. It cannot treat a hole as a variable binding.
* $k!$ entries are needed if each permutation is to be a **single**
  independent literal entry. Smaller pieces can compose permutations.
  The price of a uniformly random observable schedule given an
  unordered set of $k$ distinct operations is $\log_2(k!)$ bits. More
  generally it is the conditional entropy of the schedule given the
  completed object and public context. Sorting erases only incidental
  presentation when the inverse permits it.
* On one fixed segmentation,
  $\mathbb E_C D_{\rm KL}(p(S\mid C)\Vert p(S))=I(S;C)$.
  With an already used history $H$ the analogous gain is $I(S;C\mid H)$.
  These identities price ideal probability assignments in bits. A
  frequency tie-break or pruning heuristic has no automatic penalty of
  that many **positions**. Changing the segmentation changes the random
  variable being scored.

A valid separation has the form
$K_{\rm actual\ binding}(x)<L_{\rm flat}(x)\le\inf_d K_d(x)$
under the same budget, source and inverse. [Report II](metadata-induced-enclosures.md#the-four-byte-counting-argument)
exhibits such a construction with explicit premises. A stream of
independent bytes gives no general strict advantage.

## 2. Conditional tie-breaking at fixed vocabulary

Use [MinGram's objective and training loop](https://arxiv.org/abs/2606.27019)
as the reference. Let $b$ be **one sealed residual string** of $n$
bytes, $D$ the global dictionary, $L$ its maximum piece width and $c$
a context already reconstructible before this leaf. Begin with a
distinguished start state $\bot$ internal to the algorithm. Define
$q_c(v\mid u)>0$ on dictionary pieces, with a specified backoff for
unseen types and pairs. The normalized table, keying rule, rounding
and tie order are frozen before evaluation.

Minimize, in order, piece count, negative log probability, and the
sequence of negated widths in reading order. An exact recurrence for
the first two costs is

$$
F(n,u)=(0,0),\qquad
F(i,u)=\min_{\rm lex}^{v=b[i:j]\in D}
\left((1,-\log_2 q_c(v\mid u))+F(j,v)\right).
$$

On equal cost choose the longest next piece, then use the canonical
continuation stored at its endpoint. The preceding piece at boundary
$i$ is determined by $i$ and its width because a substring has one
dictionary identity. At most $L$ incoming and $L$ outgoing widths
meet there. This proves an $O(nL^2)$ bound with constant-time scores
and an indexed match list, and $O(nL)$ stored choices for traceback.
A mutable environment that depends on further decisions in this same
tiling may require additional state. Merely giving it a short name
does not give that bound.

The [policy replay example](metadata-token-policy-replay.md#canonical-admission-is-a-continuation-question)
shows why a tied prefix scored in isolation can change when the next
piece arrives. Closing a leaf and pausing an action stream impose
different constraints on the scorer.

For a fixed dictionary every state minimizes the count *first*.
Backward induction shows that it attains exactly the ordinary shortest
path count. The possible new benefit concerns **which** equal-length
prediction sequence recurs. A count change requires changing the
dictionary, the available source factorization or the admissible cuts.

The Lean theorems [`tie_length` and `same_count`](../formal/closure/Dictionary.lean)
show the invariant for arbitrary secondary preferences on a common
legal language, then compose it across a tape with fixed cuts. A
control interval has one spelling. A leaf can have many. The proof
assumes optimal choices and leaves the implementation of the search
open. See the [kernel dependencies](../cmux-assets/main/closure-atlas/ccc/proofs.txt).

```text
training documents only
  parse with the declared source algorithm and public prior
  emit ordinary CCC metadata and supports
  collect nonempty value intervals separately with their initial contexts
  seed one byte-complete dictionary from those intervals
  repeat a stated number of rounds
    take the best path of each interval under the frozen current scores
    recount global pieces and sparse (context, previous, next) events
    fit normalized transition scores with declared backoff
  optionally prune with an explicitly named objective, protecting 256 bytes
  freeze dictionary, scoring state, tie order and disclosure rules

held-out document
  advance the ordinary reader and writer
  spell each value interval under the state available at its start
  charge every transmitted decision, including control and termination
  decode the original object and replay the complete canonical ID slices
```

The reference dictionary already excludes unchanged header material,
support runs and voids from its fitting corpus. Its remaining strings
can still contain low-entropy structure. The 256 literals remain
obligatory. The number of discretionary entries is at most $V-256$.
A transition table can consume much more memory than a vocabulary. Count
the stored contexts, occupied pairs, bytes, lookups, construction cost
and any transmitted state separately.

If pruning is changed, name the objective. Hard counts and one final
prune reproduce the reference strategy. An experimental prediction-aware
prune can estimate held-out code-length change after removal and retiling
on an inner validation split, subject to a position budget. Use a final
untouched split. An occurrence deletion score from
[PathPiece](https://arxiv.org/abs/2402.18376) concerns the number of
pieces. It is a distinct comparator.

## 3. Four diagnostics, each with a failure case

[PathPiece](https://arxiv.org/abs/2402.18376) found that minimizing
corpus token count did not reliably select the best downstream models.
[Cognetta et al.](https://aclanthology.org/2024.lrec-main.1469/) give
counterexamples to selection by unigram Rényi efficiency. Each proposed
replacement also has limits. Keep all observations linked to the same
source draws and the same promised inverse.

### Conditional bits per source byte

Fit bounded histories on training sources. Give $S_t$ the preceding
serial suffix of at most $N-1$ emitted IDs and a separately bounded
description of available enclosing facts. A suitable reference uses
[smoothed n-grams](https://aclanthology.org/P96-1041/) with positive byte
backoff and a declared cap on stored entries. Score a unigram baseline,
serial alone, enclosure alone, an interpolated sum and a joint key. Keep
the total table budget and reset policy explicit. A learned
[Engram](https://arxiv.org/abs/2601.07372) is a separate downstream model.

For $B$ original bytes, evaluate a **held-out** code cost

$$
\widehat b(q)=
\frac{L_{\rm side}+\sum_{t=1}^{K}-\log_2 q(S_t\mid H_t)}{B}.
$$

$K$ includes metadata, support, values and termination. $L_{\rm side}$
includes any message-specific facts outside those positions, exactly
once. Specify whether a frozen shared model is amortized. Report the
contributions by role as well as the total. On an identical tape the
difference $\widehat b(q_{\rm ser})-\widehat b(q_{\rm joint})$
is a paired predictive gain. Only the true conditional laws turn that
gain into conditional mutual information per byte. The two fitted
estimators can have different errors. A signal in the difference can
also come from a header that disclosed the answer too early.

An ideal compressed bitstream grouped into $V$-ary digits can have almost
$\log_2 V$ bits per digit and very few digits. The product can be near
the source entropy. A low per-byte code cost therefore gives no guarantee
about the computational ease of predicting any digit. Count a predictor
lookup as constant work only under explicit key, memory and access bounds.
Keep the [credit and collision analysis](metadata-engram-credit.md)
separate from this score.

### Resynchronization after an edit

For an equal-length substitution at source index $j$, define $B(x)$ as
the set of token boundaries in a common coordinate system, including
the terminal boundary $n$. Put

$$
\lambda^+(x,x',j)=
\min\{k-(j+1):j+1\le k\le n,\ k\in B(x)\cap B(x'),\
 B(x)\cap[k,n]=B(x')\cap[k,n]\}.
$$

An isolated coincident boundary before another disagreement is
insufficient. Measure backward disturbance too, since a shortest path
can change to the left. For variable-length edits align surviving
addresses or the unchanged suffix first. For noncontiguous bindings
use the leaf's decoded byte coordinates, record the affected source
sites separately and report that a raw-byte distance can be undefined.
Measure both first ID divergence and stable later boundaries. Only
the common prefix can be taken for granted by a prefix KV cache.

A sealed leaf bounds retokenization damage if the edit stays inside it,
its support and header stay fixed, and later leaf initial states agree.
A changed length, support, template, inherited predictor or scoring
state can propagate. There is no universal one-field mean distance.

### Defect under a declared equivalence

Let $P$ project to the promised observation, $x'=\pi x$ for a **declared**
symmetry and $a=P T(x), b=P T(x')$. Use unit-cost Levenshtein distance

$$
\Delta_P=\mathbb E\frac{d(a,b)}{\max(1,|a|,|b|)}.
$$

The denominator bounds the result by one even when lengths change.
Show full tape and projected results together. Reordering already
addressed pairs should give identical canonical IDs. A rescheduled
physical file can change permutation bytes while leaving a semantic
projection fixed. Alpha-renaming requires a stated binding law.
An added import can have effects. Reject it as a symmetry unless the
source establishes equivalence for this observation.

A constant representation could score perfectly on this statistic.
Pair it with exact recovery and **separating** observations for changes
that must remain visible. Gradient cancellation depends on actual
updates in a shared parameter space and cannot be inferred from edit
distance.

### Output geometry and batch exposure

For a live alphabet of size $m>1$ and a $m\times D$ output matrix $W$,
let $P_m$ project onto zero-sum logit errors. The available rank is
$\mathrm{rank}(P_m W)\le\min(D,m-1)$. The ratio
$\min(1,D/(m-1))$ is a capacity bound. The actual spectrum, conditioning
and distribution of gradients matter. For a single allowed choice
there is no categorical gradient to transport. See
[Godey and Artzi](https://arxiv.org/abs/2603.10145) and the
[repository derivation](metadata-vocabulary-gradients.md#two-directions-through-the-same-head).

Given supervised target frequencies $p_v$ and $B_t$ positions per batch,
retain the report's statistic and an independent-draw comparator

$$
\phi_{<1}=\frac1V\sum_v {\bf1}\{B_t p_v<1\},\qquad
\phi_0^{\rm iid}=\frac1V\sum_v (1-p_v)^{B_t}.
$$

At $B_t=V$ with uniform targets the first statistic is zero, but the
second is $(1-1/V)^V$, close to 37% for large $V$. Report actual
absence across the ragged batch sampler and distinct independent
source counts as well. A zero output matrix with arbitrarily large
$D$ transmits zero hidden gradient. Conversely dense softmax can
update an output row even in a batch with no positive target for it.
Neither statistic certifies optimizer conditioning or the absence of
[under-trained tokens](https://arxiv.org/abs/2405.05417).

## 4. Next comparisons in order

1. Freeze the same source cases, inverse, arrival laws and disclosure
   policy for literal CCC, the three reference families and a flat
   byte baseline. Retain the source bytes, controls, positions and
   side-information costs separately. Count multiple views of one
   recording as one source for splitting.
2. With a common frozen dictionary compare frequency, serial, enclosing
   and joint transition scores **only on ties**. Record the fraction
   of ambiguous leaves, changed paths and paired out-of-sample bit
   costs. An empty tie set gives an exact null comparison.
3. Refit under the same global vocabulary and a separately held table
   budget. Compare residual-only and raw fitting, then compare pruning
   objectives. Resynchronization and equivalence observations accompany
   each candidate. Keep the code for source declarations fixed here.
4. Let [the second agenda](metadata-induced-enclosures.md) vary the
   declaration. Keep external units fixed for reuse and prediction.
   Any claim about training speed, gradients or transfer requires its
   own paired model observations later.

A lower diagnostic value can select a hypothesis for the next comparison.
No diagnostic in this report substitutes for the byte inverse or a
measurement of a trained model.

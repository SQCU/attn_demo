# Which evidence survives a change of enclosure?

[Question 24](metadata-access-SPEC.md#q24--what-the-serialization-is-for) · [The receiver's equivalence](metadata-access-relations.md#the-receivers-equivalence) · [Byte grammar](metadata-file-tokenizer.md) · [Engram frequencies and gradients](metadata-engram-credit.md)

**Can two sources which differ only outside a requested enclosure give
the reader different evidence about its next unknown?** A single changed
run length can do it. We can decide the question on existing bytes,
without a renderer, a learned model or a choice of image transform.

This note derives a criterion and a construction. The example is a reading
of the committed CL3 data. The general construction is a proposal.

## A one-bit distinction in eight bytes

Use the `measured` chart of [the finite enumeration](../formal/closure/Atlas.lean).
There are three groups of 1, 2 and 4 sites. In these records the first
two are empty. Number the four remaining sites 0 through 3. All present
sites measure +1. Keep 0 and 3. A third measurement is at 1 or 2.
Assume a fixed public chart, prior and schedule. The query permits the
endpoints and their prerequisites. It excludes both interior sites,
including **where** a measurement occurred.

These are the actual `staged` bodies in [atlas.tsv](../cmux-assets/main/closure-atlas/cl3/atlas.tsv).
The columns split one contiguous body. The [inverse ledger](../cmux-assets/main/closure-atlas/cl3/inverse.tsv)
records a single header for all 2,187 staged measurements.

| Ordinal | Occupied sites | Empty groups | Placement | Value ranks | Last three bytes **before** rank at 3 |
|---:|---|---|---|---|---|
| 1674 | 0, 1, 3 | `00 00` | `03 00 01` | `01 01 01` | `01 01 01` |
| 1998 | 0, 2, 3 | `00 00` | `03 00 00` | `01 01 01` | `00 01 01` |
| 1512 | 0, 3 | `00 00` | `02 00 00 01` | `01 01` | `00 01 01` |

The placement writes the count, initial gap and, when needed, the
first run length minus one. At count three there is one free site. A
mandatory separator consumes it, so the rest is forced. The first run
has length two or one. At count two there are two free sites. After
the separator there is still a gap of one to reach site 3. This is
[the same support grammar](metadata-file-tokenizer.md#the-four-uses-of-support)
in every row.

Three consequences follow.

1. Give the two locations equal probability. The full suffix reveals
   **one bit** about the hidden location given the endpoint evidence.
   All body lengths, value ranks, endpoint addresses and the position
   of the last value agree across the two full rows. Even suppressing
   the hidden rank leaves the run length visible.
2. Re-express either endpoint view and the body is row 1512. The
   restricted suffix reveals **zero bits** about the hidden location.
   Deleting bytes cannot produce this body. Neither full body contains
   `02`. All three bodies even have the same length.
3. The trigram **ending at** the last value is `01 01 01` in both full
   rows. A comparison after commitment can miss a distinction available
   during prediction. [The native matcher](../src/data/enclosure_neighborhoods.h)
   counts both `prior3` and `serial3` in [the locality ledger](../cmux-assets/main/closure-atlas/cl3/locality.tsv).
   [The event observer](../src/data/enclosure_neighborhoods.py) records
   committed values. [The suspended reader](metadata-file-tokenizer.md#live-lookup-without-the-tape)
   supplies the earlier history.

To leave the target genuinely open, change only the last value to a
measured zero. The corresponding ordinals are 945, 1269 and 783. Only
the final rank changes to `00`. One can now choose the location and
target independently, or correlate them. If the target is the location
bit, the unauthorized suffix predicts it perfectly and the endpoint
history still costs one bit. The **same grammar** can look wonderfully
predictive for the wrong reason. The uniform probabilities and coupling
are stipulated examples, separate from the recorded bytes.

Row 1512 spells the answer **given the request**. At the two excluded
coordinates it asserts nothing about the source. To distinguish an
unasked site from one observed to be absent, the receiver must know the
query or get its description. A bare standalone reading of row 1512
cannot supply that distinction. Charging for a query is necessary when
it is chosen privately.

### The same issue arises before the first coefficient

The [metadata ledger](../cmux-assets/main/closure-atlas/cl3/metadata.tsv)
records a one-byte field changing from `V` to `W` as
`06 01 04 01 | 01` after the schedule tag. Consider a request for
the current field `W` with the preceding private field excluded.
Changing that preceding value to `U` would give the same placement
and the XOR `02`, since `55 xor 57 = 02` in hexadecimal. If the prior
were already `W`, the edit itself would disappear. Those alternatives
are deductions from the grammar. The permitted observation is identical
in all three cases. Rebasing on the same public prior, for example
`V`, makes both the metadata support and the XOR identical. A
subscriber who already received the prior in a full stream is a
different observer from a fresh reader of this view.

## What the parser has to settle

Bricken's [discussion of ordering, pp. 38–39](https://iconicmath.com/wordpress/wp-content/mymedia/UnaryLogicSampler.pdf#page=68)
and [distinction networks, chapter 14](https://iconicmath.com/wordpress/wp-content/mymedia/UnaryLogicSampler.pdf#page=99)
give an economical starting point. There need never have been an order
between two contents of the same space. The supplied *Distinction*
pages 68–71 explain how the enclosing context can still govern both.
These are three different relations in the proposed application.

| Relation | Who provides it | What it decides |
|---|---|---|
| Direct containment or binding | Source parser | Which environment applies. A binding may serve many occurrences. |
| Prerequisites of an observation | Source semantics and the query | What must be settled before a particular fact can be read, replayed or refined. Include effects, ordered ports and inherited operands. |
| Order of emission | Canonical writer for the declared release history | Which available independent fact goes first, and therefore which facts become adjacent in a particular byte stream. |

Construct the prerequisite order on **occurrences**. For a finite
acyclic graph of required edges take reflexive transitive reachability.
A direct container link alone does not give this order. A loop in a
machine may require invocation identities, versions of a register, or
a joint observation of a cycle. Distinct repeated operations can have
the same value and still be different occurrences.

[Lafont's proof-net motivation](https://doi.org/10.1017/CBO9780511629150.012)
is a question about which distinctions syntax introduces and which
ones semantics loses. [Mazurkiewicz traces](https://link.springer.com/chapter/10.1007/3-540-17906-2_30)
give a way to check an ordered account against declared independent
exchanges. If there was never a sibling order, start with the dependency
object. If physical order was observed, preserve it wherever promised.
Neither construction licenses exchanging two writes to one location
on the sole evidence that they share a parent.

For a source byte string $X$, let the parser report observation $O$ and
remainder $W$. For a reversible split and public context $C$,

$$
H(X\mid C)=H(O\mid C)+H(W\mid O,C).
$$

Physical replay needs every unresolved distinction in $W$. A query
about $O$ may omit it. With 64 distinct independent operations and a
uniform schedule, a required schedule alone costs $\log_2(64!)\simeq
296$ bits given the operations. If there is no schedule in the
observation, choosing a canonical order incurs no such obligation.
A distribution concentrated on one schedule has zero conditional cost
even for literal replay if that schedule is derivable.

| Source | Typical retained fact | What can make a difference |
|---|---|---|
| JPEG | A quantized coefficient at a declared component, block and frequency | A marker or scan choice can matter for original file bytes even when the coefficient agrees. |
| Video with sound | A spatial, motion or sound coefficient on a declared support | Temporal extent, phase, reference dependencies and release time belong to the source description. A preview level is a disclosure choice. |
| Debugger | This invocation's read of this version of a binding | A completed call or another thread may have written it. [Dynamic slicing](https://www.sciencedirect.com/science/article/pii/0020019088900543) asks about a specified computation on a particular execution. Stack membership alone need not suffice. |
| Source, IR or proof | An occurrence with its binding, ordered operands or inference premises | Two independent deductions may be exchanged. A source span, address, effect or proof identity can be requested separately. |
| Text | Exact byte occurrences | Spelling and order generally survive. An optional segmentation has its own boundaries. |

**The source adapter is replaceable.** JPEG already defines progressive
spectral selection and successive approximation in [T.81, Annex G](https://www.w3.org/Graphics/JPEG/itu-t81.pdf#page=123).
[libjpeg-turbo](https://raw.githubusercontent.com/libjpeg-turbo/libjpeg-turbo/main/doc/libjpeg.txt)
exposes quantized DCT blocks. The [repository's JPEG adapter](../src/data/jpeg_fields.cc)
uses [Brunsli](https://github.com/google/brunsli) and carries additional
facts for byte recovery. The [reported MP4 inverse](../reports/2026-12-21-cl3.md#literal-files-fields-and-arrival-histories)
preserves physical spans. Decoded video fields are a separate input.
The [movie display](../reports/2026-12-21-closure-resolution.md)
shows every joint cut, starting at one spatial root per channel.
That explains its early previews. This schedule is a choice for
illustrating disclosure. It gives no evidence about which ordering
makes useful Engram keys recur.

## An exact view and a sparse way to obtain it

Fix an admission policy, public conventions, the visible release
history and the next question $q$. Include any public choice of $q$ in
$C$. Let $R_q X$ be the facts admitted for this question, with its
continuation obligations. Let $Z_q(X)$ be **everything the consumer
can observe**. For a predictor it ends immediately before the target.
For a complete answer it includes the stop. Fix $C$ throughout.
If the choice of query is itself part of a prediction, evaluate
that choice against the earlier history before conditioning on it.

$$
\boxed{\quad R_q X = R_q X' \quad\Longleftrightarrow\quad
                   Z_q(X)=Z_q(X') .\quad}
$$

* Left to right is noninterference. Holding the admitted view fixed,
  vary any excluded facts. No visible distinction can change. This is
  a relation between runs, in the sense of [Clarkson and Schneider](https://www.cs.cornell.edu/fbs/publications/1813-9480.pdf).
* Right to left is sufficiency for exact replay. The consumer recovers
  every distinction promised in this view. An individual Engram key
  ordinarily needs only the first direction. The entire reader has the
  second obligation.

For discrete deterministic observations the two directions say
$I(X;Z_q\mid R_q X,C)=0$ and $H(R_q X\mid Z_q,C)=0$ for all input
laws. Any violating pair supplies a two-point witness. Dependence
already implied by authorized facts is permissible. Requiring
unconditional independence of a child and parent would defeat the aim.

A prescribed canonical spelling strengthens the equality of partitions.
With $E$ the full encoder and $E_q$ the encoder under the projected
environment, require on legal inputs

$$
P_q E(X)=E_q(R_q X).
$$

If a reversible normalization is allowed, specify it on the **permitted
side** of the interface. A normalization after a model has seen extra
bits cannot take them back. Compare with the projection theorem for
[faceted execution](https://doi.org/10.1145/2103656.2103677).
Here the observation includes the serialization itself.

### Why the square is insufficient on its own

On a reversible tape there is always a mathematical projection
$P_q=E_q R_q E^{-1}$ on the image. It can read the entire file. If
restrictions compose on typed facts and their priors, then their
canonical projections compose on that image too. For $J\subseteq I$,

$$
P_{J\leftarrow I}P_I E(X)=E_J R_{J\leftarrow I} R_I X=P_J E(X).
$$

This says nothing about the bytes which must be touched. Suppose
$A_q(E(X))$ is all the input an implementation may read, including
the index, retained prior and side information it really uses.
An exact deterministic function of that input exists precisely when

$$
 A_q(E(X))=A_q(E(X'))\ \Longrightarrow\ R_q X=R_q X'.
$$

Necessity follows by substitution. For sufficiency assign each observed
input the encoding of its unique admitted answer. This set-theoretic
criterion alone supplies no fast algorithm. If the reader itself can
observe $A_q$, impose the reverse implication on $A_q$ as well. If a
trusted projector can inspect a wider index, the external consumer may
see only its result. Name that boundary and account for the work and
storage inside it.

Separate three claims in a report.

| Claim | Evidence needed |
|---|---|
| Same answer | Invert the selected bytes with the specified prior and compare typed facts and outstanding questions. |
| Same admissible evidence | Vary excluded facts in pairs. Include every observable path through the computation. A general claim needs a factorization or proof. |
| Sparse access | Give the permitted reads, the index or summary used to find them, and work, space and bytes touched including construction or maintenance. A whole-tape rescan can give exactly the right answer. |

Observable paths can include header edits, total counts, a change of
alphabet, run lengths, a skipped question, a frame or completion
signal, the selected beam, offsets, segmentation decisions, positions,
hash inputs, cached states and gates. Include timing or storage accesses
when the consumer sees them. An attention mask on the final read does
not change where an earlier key or state obtained its information.

## A constructive rule for the order

Take a fixed finite prerequisite order on logical occurrences. A beam
is a lower set $I$ whenever it includes all prerequisites of each
retained occurrence. Give ready occurrences a strict total priority
computed from stable public labels and admitted prerequisites. Require
this priority to agree between each complete and restricted history
on the surviving ready occurrences. Repeatedly choose the first ready
occurrence. Then

$$
\operatorname{filter}_I(\operatorname{order}(X))
    =\operatorname{order}(X|_I).
$$

**Proof.** After the same retained occurrences have been chosen, a
remaining member of $I$ is ready inside $I$ exactly when it is ready
in the full walk. All its prerequisites are in $I$. Deleting steps
outside $I$ leaves this set unchanged. The first full step belonging
to $I$ must therefore be the first ready member under the same priority.
Induct on the retained steps.

Three qualifications determine whether this is usable.

* This is an order on **facts**. A global count, gap, code width or
  metadata delta can have a larger dependency set than the fact it
  helps name. The eight-byte example shows why the corresponding byte
  subsequence theorem fails.
* Public priorities might use a fixed refinement class and a stable
  labeled port. Sorting siblings by subtree size, a full-object hash
  or an ordinal among all occupied siblings can transmit hidden facts.
  Learn a fixed priority on separate data if useful. A source-dependent
  choice must itself be recoverable at the relevant cut. Unlabeled
  symmetric occurrences require an explicit equivalence or a separate
  canonical labeling argument.
* Existence of a topological order does not establish that two legal
  orders have identical effects. The [replay condition](metadata-access-relations.md#partial-order-and-replay)
  includes updates, emitted observations and future legality. Ordered
  operands, writes, exceptions and dynamically selected branches need
  their actual dependencies.

### Writing both support and values from the same view

1. The parser supplies typed facts, addresses, containment, prerequisites
   and the observation that requires them. Determine the admitted prior,
   the available lower set and the schedule of **promised** cuts. If a
   prerequisite is missing, defer, admit it, or use an authorized
   sufficient summary. The writer does not guess the graph.
2. On the admitted metadata, recompute changed fields and changed
   positions relative to that prior. Emit their support, then their
   exceptions. Inherit only what the reader can derive. Repeating a
   private prior and revealing only the XOR can expose that prior.
3. Within each promised stage, enumerate admitted sites in canonical
   order. Compute counts, runs and any implied steps **on those sites**.
   Emit placement and then the unresolved value ranks. An unasked
   branch produces no filler. A measured zero, a known default, an
   unasked coordinate and a question still awaiting a digit can have
   four different meanings.
4. Run the same finite questions in reverse. For every pending question
   derive serial and structural context from the resulting authorized
   history. A new beam may require a different prefix. Ordinary KV
   reuse ends at the first difference in the model's effective inputs
   or state, even when later short keys recur.

This is a sufficient procedure when the admitted facts can be obtained.
A count before values needs a completed support, a maintained summary
or a bounded buffer for that stage. An index over declared sparse
sections or independent pages can support selective reads, with a
real routing and update cost. A decoder with only a sequential tape
may have to traverse unrelated runs. The wire inverse by itself gives
no bound on those reads.

### Availability, cuts and changes of question

A large ready buffer and a sequence of ragged arrivals can use the same
rule. Fix the available facts, release boundaries, public defaults and
allowed earlier decisions. Apply the order to the new eligible facts at
each release. A later release cannot insert a symbol into a committed
prefix. A fresh whole-buffer encoding may take advantage of facts that
were unavailable earlier. Apply the order proof inside corresponding
releases with stable labels. A private arrival boundary or an empty
release can itself reveal an excluded event. Either make that clock
public or define the restricted clock and reframe the answer.

A fixed sequence of public cuts gives a chain of increasingly fine
partitions. For independent left and right bits, knowing only the left
and knowing only the right give incomparable partitions. Both cannot
be exact views at two fixed ordered cuts of the same tape. An arbitrary
beam needs a projection, a separate presentation, or an appropriate
indexed store. A prefix may serve a larger admitted view if that is
what the question promises. See [which cuts can coexist](metadata-streaming-and-bytecode.md#which-cuts-can-coexist).

If a subsequent tokenizer fuses bytes, a fusion crossing the boundary
can turn a future choice into an earlier distinction. Compare the
tokenizer run on the admitted view with the actual exposed token
prefix, including any pending suffix and stop rule. A stable byte
prefix alone proves nothing about an optional BPE pass.

### A change of names that does preserve prefixes

There is a precise way to assign local meanings without changing the
number or boundaries of decisions. At each live reader state $\gamma$
choose a public bijection $\phi_\gamma$ of its outgoing labels onto
the new labels. For a path, spell the next edge $a$ as $\phi_\gamma(a)$.
The reader inverts it **in the current state**, takes the original
transition and repeats. Both start in the same state. Induction gives
the same state after every edge, including forced transitions.

This preserves the prefix tree up to edge relabeling. Each legal
generated prefix decodes and re-encodes to itself if the decoder
retains the pending distinctions too. For byte edges this includes
the digits of an unfinished word. Edge counts are preserved.
Alphabet or byte costs stay equal only if the relabeling respects
the chosen unit. The prior and the bijection at a restricted decision
must themselves be available from its admitted past. A permutation
chosen after seeing the target would fail this condition. The
[two-port calculation](metadata-engram-credit.md#the-same-zipf-law-can-give-zero-or-positive-credit)
uses exactly this operation. The shared wire can stay fixed while a
separately specified tokenizer applies the relabeling.

## What is already established

* [Views.lean](../formal/closure/Views.lean) proves restriction and
  combination laws on facts. [Cuts.lean](../formal/closure/Cuts.lean)
  proves that for a live finite question program the bytes through
  a fixed public cut distinguish exactly the facts through that cut.
  The question remains whether those facts coincide with the desired
  view. It is possible to prove the byte theorem for a cut that
  deliberately reveals the entire support.
* [The meter ledger](../cmux-assets/main/closure-atlas/cl3/restrictions.tsv)
  records 4,096 ordered pairs in each of two families, with zero
  meet or join spelling discrepancies. [The procedure](../tools/closure_atlas/restrictions.py)
  selects from decoded sparse facts, including metadata, and serializes
  again. [The field selector](../src/data/enclosure_focus.py) retains
  the declaration and rewrites payload rows. This is appropriate where
  the declaration is public. Neither is a general proof of selective
  access to an arbitrary compressed source.
* The example above refutes a particular shortcut under a particular
  policy. A full-stream next-byte predictor may legitimately use all
  preceding placements. The endpoint-only predictor has a different
  question. The distinction must be decided before a [frequency or
  credit comparison](metadata-engram-credit.md).

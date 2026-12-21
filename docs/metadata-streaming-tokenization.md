# Autoregressive stability for a sparse multimodal description

[Program and worked bytes](metadata-live-demonstration.md) · [Typed reader](metadata-bidirectional-ocaml.md#one-interpreter) · [Transcript](metadata-access-SPEC.md#q17--a-streaming-audiovisual-and-debugger-demonstration) · [Reading map](metadata-access-AGENDA.md)

**A generated token must still be the canonical next token after any
legal continuation.** A complete round trip alone would miss that
requirement. This note gives an incremental construction, what it costs
on the proposed population and how to assess a plain next-ID model.
All rates below are analytical unless explicitly attributed to an
earlier run.

## One tree, two spellings

The [common sparse operation](metadata-live-demonstration.md#one-sparse-operation-for-both-passes)
chooses one of $d$ answers. Its semantic rank, the bits that travel
on a wire and the IDs scored by a GPT have different types. A given
choice can jointly specify an omitted interval, the type of a changed
field and its new value.

An empty required domain signals an impossible description. A singleton
takes its sole continuation immediately. Start with $n=d>1$ and
partition the current interval into $q=\min(256,n)$ nonempty consecutive
intervals. Each interval is a child. The receiver already knows the
partition from the question. For $n\le256$ every child is one rank.
For larger domains the following choices serve different purposes.

**Short gaps first.** For the two sparse live passes, give $j=0$
through 254 the singleton intervals $[j,j+1)$. Child 255 takes
$[255,n)$. Its effect is to narrow the outstanding choice, without
installing an event. Subtract 255 from the relative rank and repeat.
Only use this split when $n>256$. With exactly 256 alternatives digit
255 is the last possible answer. The same digit cannot mean both
things in the same state. The [bound on total escapes](#expected-sparse-length-with-recurrent-inputs)
is the reason for this choice.

**Balanced intervals.** Use these for general domains, including the
dense block comparison, where ranks can be large without covering
earlier sites. Relative to the lower bound, child $j$ has endpoints

$$
l_j=\lfloor jn/q\rfloor,\qquad h_j=\lfloor(j+1)n/q\rfloor,\qquad
0\le j<q.
$$

For this split the writer computes $j=\lfloor((r+1)q-1)/n\rfloor$
for relative rank $l_j\le r<h_j$. Either split supplies the same
interface. The writer selects the child containing the answer. The
receiver reads $j$. Both narrow the interval until one answer remains.
Fix the split by the public profile and question role. Never grant
the writer two spellings for a single choice.

**Wire.** Write each $j$ in $\lceil\log_2 q\rceil$ bits, most
significant first. Unused bit patterns are invalid. A publication
finishes its byte with the unique all-zero padding. Check it before
publishing. Align after the guest header and after each completed
pass. Lengths are already byte aligned. A partial word or missing
alignment suspends the reader. An end-of-input claim with a partial
word is incomplete.

**Fine token.** At each internal node emit $256k+j$. The parser
already knows the bank $k$. Use the following assignment for the live
guest profile. The bank is a role in the description, independent of
sampling rate, channel count or model branch.

| $k$ | ID range | Question |
|---:|---|---|
| 0 | 0–255 | Next release length, length extension or end |
| 1 | 256–511 | Guest header fields in order. The domains have sizes 16, 2, 4, 2. `SUM` precedes `DIFF`. |
| 2 | 512–767 | One digit of the coarse change question |
| 3 | 768–1023 | One digit of the detail change question |

Use 1024 as the initial input, with no wire bits or target of its own.
Subsequent digit banks follow from the current question. For a pending
rank keep the same bank until it resolves. A level with no genuine
choices supplies no token. A four-bank assignment can also use bank 1
for program declarations, 2 for structural changes and 3 for numeric
details under a declared alternative profile. The inverse always knows
the profile before using it.

**Release framing.** At the length question use a full octet. Zero ends
the document, 1 through 254 give that many ticks, and 255 requests one
more full octet $j$ for length $255+j$. The second octet zero is legal
and means 255 ticks. This example supports 1 to 510 ticks per release.
Larger live recordings can consist of many releases. An application
requiring one global cut over a larger span needs a larger declared
length domain. No final document length is consulted during parsing.

The [worked example](metadata-live-demonstration.md#a-ten-tick-message)
takes one digit per question. A 265-tick release starts with length IDs
`255 10`. Its first coarse question has $d=1061$. Take rank 263 for
the first change, the negative write at tick 65. The short-gap policy
emits `767 520`, digits 255 and 8. After `767` the possible ranks
are $[255,1061)$. No particular write has yet been selected. In this
state `512` would select rank 255, while at the beginning of a new
question `512` would close it. A narrowed interval can even bisect
the two signs of a site. Keep the interval until a leaf is reached.

For comparison, rank 8 takes one ID `520` with short gaps first.
In an ablation using the balanced split it would take `514 512`,
first child 2 for $[8,12)$ and then child 0 of four. The ten-tick
example is identical under either protocol because all domains fit
in a single digit.

### The small change to the shared reader

In the [OCaml pseudocode](metadata-bidirectional-ocaml.md#where-direction-matters)
retain `Ask`, `Cut`, `Return`, the same domain and its continuation.
Factor the transfer of an unresolved rank into the following observation.
Each such observation is a chance to suspend, resume or supply a model
sample. This is a sketch of an internal state, independent of any
particular vocabulary implementation.

```ocaml
type span = { base : int; size : int }
type step = Answer of int | Need of int * (int -> span)

let inspect split {base; size = n} =
  if n = 1 then Answer base
  else
    let q = min n 256 in                  (* n >= 2 *)
    let refine j =
      let lo, hi = split n q j in        (* 0 <= j < q *)
      { base = base + lo; size = hi - lo }
    in Need (q, refine)

let balanced n q j = (j * n / q, (j + 1) * n / q)
let short_gaps n q j =
  if j + 1 = q then (j,n) else (j,j+1)
```

Use nonnegative integer arithmetic wide enough for the products.
On `Need`, writing looks up the source answer only for the current
question and finds its child. Byte input obtains the digit from the
bit cursor. Token input checks the bank and obtains the same digit by
subtraction. The same `refine` follows in all cases. On `Answer i`
continue once with `k (d.at i)`. Nothing is emitted for this last
deduction. A consumer that needs a fine ID on every model step listens
to **digits**, while a consumer that needs an installed register change
listens to **completed answers**. No second source grammar is needed.

Every branch has a nonempty set of possible completions. For the
balanced split child size is at most $\lceil n/256\rceil$ for $n>256$.
Its depth is at most $\lceil\log_{256}d\rceil$ and its bit cost at most
$\lceil\log_2 d\rceil$ before padding. After $a$ full digits the
remaining size is at most $\lceil d/256^a\rceil$, proving the bit bound.
Short gaps first favors small ranks and can cost more for an individual
long gap. Use the bound on the *whole pass* below. A three-way node
still uses two bits. No dense vector of possible
site addresses or dictionary of every possible compound token is
required.

## What must be stable under generation?

Fix the observation contract $C$, the release and publication choices
visible in it and the finite profile. Let $x$ be a complete **observer
description**, including the timing and changes that have to survive.
Let $T(x)$ and $W(x)$ be its fine IDs and wire bytes. Suppress the
fixed initial model input in these equations.

* **Complete inverse.** $D_T(T(x))=D_W(W(x))=x$.
  Every accepted complete ID string $p$ satisfies $T(D_T(p))=p$.
  Every accepted complete byte string has the corresponding byte law.
* **Generated prefixes.** For every admitted digit prefix $p$, keep
  the parser history, including its unfinished question. Let
  $\mathcal X(p)$ be all complete descriptions still consistent with
  those observations and partial decisions. Then
  $p\preceq T(x)$ for **every** $x\in\mathcal X(p)$. Here $\preceq$
  means is a prefix of. In particular any valid generated continuation
  retokenizes with exactly the same prompt and generated tokens.
* **Streaming input.** Feeding a fixed bitstream in any chunking gives
  exactly the same digit sequence and cuts. The same applies to
  feeding the ID stream in parts. A live encoder appends digits only
  from the admitted history and the new release.
* **Physical cuts.** For a digit prefix $p$ let $B(p)$ include exactly
  the bits emitted so far, including any completed alignments. Parsing
  $B(p)$ with its valid bit count produces exactly $p$. When only
  whole bytes are transmitted, the last 0–7 pending bits stay in
  the writer. At each aligned cut $B(p)$ is a literal byte prefix
  independent of the continuation.

**Proof.** Before the first decision the two readers have equal public
state. Forced transitions have no alternative and preserve that equality.
At a digit the partition is determined by the current state. Two
different digits lead to disjoint nonempty rank intervals. Every completion
of the selected interval therefore re-emits that digit. At a leaf the
ordered domain fixes one answer and one continuation. In the sparse pass
the next nondefault site or the absence of any remaining change is
unique. A length has one spelling and an alignment has one padding.
Induction gives both inverses and the prefix property. A byte fragment
or a paused read changes none of the completed decisions.

In this language the proof also gives progress. Unfinished rank intervals
strictly shrink. A nonempty change advances past a site. A zero closes
the pass. There are finitely many sites per announced release and each
release boundary permits an end. Every accepted prefix can be completed
to a finite observation by resolving its current questions and eventually
choosing end. A sampler can keep asking for more releases indefinitely.
For a fixed-duration demonstration supply lengths as public prompts or
constrain the remaining legal lengths and end at the requested horizon.
Charge what was provided and label a stopped partial sample as pending.

**One useful limit.** A grammar-valid generated episode plays under
the visible guest contract. A particular hidden controller might never
produce that episode. Demanding a witness controller for every generated
sample changes the language. Generate the recipe and run it for that
stronger objective. The observation model does not need to solve an
inverse program inference problem to decide which digit is syntactically
legal.

### Three ways to accidentally lose a prefix

1. A tokenizer with both `a b` and the merged `ab` can re-encode a
   generated pair differently after the second answer arrives. A
   learned merge needs its own canonical segmentation and legal
   continuation rule. The rank construction fixes each boundary from
   the current question. It can combine a gap, role and value in one
   choice without scanning the next event.
2. Rendering a pending message loses distinctions. In the example
   `767` has changed the candidate interval while installing no
   particular write. Rebuilding from a picture or just the last
   register cannot reconstruct that digit. Keep the accepted history
   or a lossless description of the earlier choices as well as the
   unfinished rank. A compact checkpoint can suffice to resume *future*
   decisions while being unable to reproduce the past.
3. Padding or terminating a truncated prefix fabricates answers.
   An unaligned digit cut requires its residual bits or a bit count.
   A transport requiring a complete byte after **every** model digit
   can instead use one octet per digit with the bank supplied by the
   reader. This keeps the same IDs, at 17 bytes for the live example
   in place of 12. Do not silently alternate the two wire conventions.

There is no requirement that concatenating encodings of small releases
give the canonical encoding of a single bigger release. That operation
changes the available questions and the declared cuts. Nor does
retokenization entail that synthesis followed by a fresh lossy analysis
recovers the old atoms. Only the exact ordered finite description has
the inverse stated here.

### Causality at each boundary

| Boundary | Admissible dependency | Evidence to retain |
|---|---|---|
| Live capture | Current release plus previously committed information. The source simulator alone holds private future state. | Actual availability and commit times, peak retained raw span and any late observations |
| Execution | An installed program version, earlier steps, and inputs on the ordered ports. | Version, openings, terminal responses, pre-write and post-write registers |
| Enclosure | A child has a known address, precision rule and prerequisite observations. | The earliest cut giving each requested view, including remaining unknowns |
| Byte and ID | Length, domain, role and prefix decide the next permitted digit. | Bit cursor, rank interval, binding and publication frontier |
| Prediction | Each logit uses IDs strictly preceding its target, with no future labels in a prompt, parser state or address. | Prefix input, legal support before each answer, original and regenerated continuation |
| Independent replay | Every required dependency is supplied or reconstructible under the requested observation. | Restart contents and costs, permitted predecessor IDs and any model state |

An ordinary GPT can exploit a preceding sibling in one traversal.
Exact replay of the same conditional distribution from a closure alone
requires the [stronger dependency restriction](metadata-engram-neighborhoods.md#causality-and-replay).
Decoder restart and model restart are distinct. Resetting a language
model at each transport read changes the predictor.

At a named coarse cut let $U$ contain the guest header, released lengths,
previously published history and current edits and writes, with time
and completion information. In the constructed receiver $U$ determines
the raw prefix and the raw prefix determines $U$. Thus for source $X$
both $H(U\mid P,C)=0$ and $I(X;P\mid U,C)=0$. This statement uses $U$
as defined. A rendered low-resolution picture alone can forget writes,
and a content-dependent packet length or arrival time can disclose a
fine decision. Include such observations or weaken the promise. On
cutting away the detail pass the loss of source information is the
conditional entropy of the omitted descriptions given what remains.
It need not equal the number of bits on the wire.

## Compactness on the same observations

### Three ways to spell ten ticks

Compare the [worked trace](metadata-live-demonstration.md#a-ten-tick-message)
at the same cuts. Keep the header, release tags, final end and alignment
rules fixed for all three. Count predicted IDs, excluding the input-only
start. There is no entropy coder.

* **Per-tick tuples.** The coarse tuple has $2\cdot2\cdot3=12$ states
  and the detail tuple has $3\cdot3=9$. Spend four bits and one ID on
  each tuple, even when every site inherits its default.
* **Dense block ranks.** For a release of $m$ ticks give the two ordered
  tuple sequences lexicographic ranks in $12^m$ and $9^m$. Apply the
  same digit rule and align each pass. This works directly for these
  short examples. Chunking or different arithmetic would be needed for
  long ranks.
* **Sparse changes.** Send the next nondefault site and its value as
  one rank, including an explicit close only if the tail remains open.

| Spelling | 7 then 3, bytes | 7 then 3, IDs | 10 together, bytes | 10 together, IDs |
|---|---:|---:|---:|---:|
| Per-tick tuples | 16 | 27 | 13 | 26 |
| Dense block ranks | 15 | 18 | 12 | 15 |
| Sparse changes | 12 | 17 | 11 | 16 |

For the live version the per-tick bodies occupy $4+4+2+2=12$ bytes.
The dense block ranks take $4+3+2+2=11$ bytes. The sparse bodies use
$3+3+1+1=8$ bytes. All three add four framing bytes and seven framing
IDs. For ten together the dense ranks take five and four digits and
as many bytes after alignment. The sparse passes each take five digits
but only four bytes. Add three bytes and six IDs for framing.

**The shortest wire loses the buffered token-count comparison by one.**
The objectives can disagree even with the same source, legal cuts,
alphabet and exact inverse. Comparing these figures to the expansion
into PCM and pixels answers a different question. The host interpreter
and rendering rules are shared across all three rows. Account for
transmitting them if they are private.

### Expected sparse length with recurrent inputs

Under the [uniform initial state](metadata-live-demonstration.md#how-much-memory-does-this-actually-create)
each tapped word is marginally uniform at every tick, even for a fixed
instruction table. Write $p_Z$ for the probability that site $Z$ changes.
From the [control fields](metadata-live-demonstration.md#reading-a-control-word),

$$
p_P=p_G=1/32,\quad p_R=1/8,\qquad
f(p)=\tfrac78p+\tfrac1{32}(1-p),\quad
p_A=f(p_R)=35/256,\quad p_V=f(p_A)=1201/8192.
$$

There are on average $\lambda=\sum_Zp_Z=0.4708251953125$ actual
changes per tick. A pass needs a closing answer exactly when its final
site did not change. For a release of $m$ ticks the mean number of
unresolved body questions answered is therefore

$$
Q(m)=m\lambda+2-p_R-p_V
    =m\lambda+1.7283935546875.
$$

This expectation uses only the marginals and an externally selected
schedule. It holds even when the sequence is strongly predictable.
An update producing no events in either pass can still cost two
closing choices, in addition to its length. If all remaining actions
are instead entailed by a known program and history, those questions
do not arise.

Here the order of the alternatives buys a bound on actual ID count.
In one pass let $r_i$ be the successive positive ranks. The cursor
advances by at least $r_i$ at every chosen site. The total weight is
$4m$, so $\sum_i r_i\le4m$. Each escape accounts for 255 units of
this advance. A closing zero has no escape. Consequently

$$
\sum_i \operatorname{escapes}(r_i)
\le \sum_i\left\lfloor r_i/255\right\rfloor
\le \left\lfloor4m/255\right\rfloor.
$$

This is a deterministic bound for **all the changes together**. The
same advance cannot be charged to a later event. For $m\le63$ each
answer takes exactly one ID. Even with 265 ticks the two passes together
need at most eight extra IDs. This argument relies on a fixed ordered
site domain within the pass. A growing frontier needs a bound on the
total weight introduced, and an enormous domain with very few
events may favor balanced ranks or another self-delimiting gap code.

Add four guest header IDs, the length digits and one end. The following
figures concern the mean over random programs and histories at the
indicated schedule. Endpoints are rounded.

| Schedule | Framing IDs | Mean or bounds on mean predicted IDs |
|---|---:|---:|
| 53 small releases | 58 | 274.37 |
| 111, 66, 88 | 8 | 137.95 to 143.95 |
| One release of 265 | 7 | 133.50 to 141.50 |

For comparison, a balanced split on the same 265-tick sparse passes
requires at least 200.03 predicted IDs in expectation. Every question
with at least 512 alternatives forces a second digit. The initial
question of each pass qualifies, as does the question following every
change whose site ends at or before $1060-511=549$. This includes
137 full ticks and one more possible patch. The corresponding lower
bound is $133.4971+2+137\lambda+p_P$. The choice of digit partition
matters even with identical semantic ranks. It has no effect on the
ten-tick comparison above.

Counts include prompts before any removal from scoring. Each pass
also needs at most as many aligned bytes as digits, since no digit
uses more than eight bits and alignment adds at most seven. The
figures give a scale for a 512-position causal window. Long messages
can exceed it. Report actual length percentiles
and the fraction of decisions whose relevant earlier facts fall
outside the model's visible context. The incremental parser may retain
facts a short-context GPT cannot infer from its current suffix.

### The information that a predictor can actually use

For the first $L$ output words of a hidden uniformly initialized
controller, the bits tapped at different ticks are independent.
At fixed $W,L$ the law of these words is identical for every choice
of $B,D$ and instructions. Let $C$ contain the fixed guest header
and schedule. Then

$$
I(\theta;Y_{1:k}\mid W,L,C)=0\qquad (k\le L),
$$

where $Y_{1:k}$ is the first $k$ ticks of visible changes. A classifier
cannot infer the hidden rule from those observations better than its
prior. The statement concerns exactly those ticks. A rank that leaps
past tick $k$ or a pass over later ticks is already more evidence.

The presentation bit $g$ is tracked from prior toggles and the current
one. For a detail whose preceding site is active with probability
$p$, define

$$
J(p)=
p\,h_2(7/8)+(1-p)h_2(1/32)
+p\,\tfrac78 h_2(1/8)+(1-p)\tfrac1{32}.
$$

The first two terms price presence. When present, the sign copies a
known sign up to a possible known inversion and independent flip, or is
fair when that sign is unavailable at the source. These give the last
two terms. With $h_2$ in bits the conditional entropy per early tick of
the five observations given earlier ticks, the guest header and the
rules, with the initial delay line hidden, is

$$
H_0=2h_2(1/32)+h_2(1/8)+1/8+J(p_R)+J(p_A)
    \simeq 1.73961.
$$

Holding $g$ available, the ideal gain on the audio variable from
knowing the write is $h_2(p_A)+p_A-J(p_R)\simeq0.38201$ bits per
early tick. Knowing audio gives $h_2(p_V)+p_V-J(p_A)\simeq0.40838$
bits per early tick on the picture detail. These are statements about
the underlying variables with and without the named inputs. A next-rank
target can jointly name the next field and its sign. Token loss need
not split into these numbers. For a matched active pair, knowing the
sign to be copied and the inversion rule saves $1-h_2(1/8)$ bits on
its sign alone.

For a longer run the same one-tick cost cannot simply be multiplied
by duration to obtain entropy. For fixed $\theta$,

$$
H(Y_{1:n}\mid C,\theta)\le\min(nH_0,\,8WL).
$$

The second bound follows from deterministic execution. For the first,
undo the known presentation inversion on each active copied visual
sign. That transformation is invertible on the whole change sequence.
Each transformed tick has entropy $H_0$ and subadditivity gives the
bound. With rules also hidden, the state bound gains at most the
conditional entropy of the rules, including shape. No permanent
source of fresh randomness is needed.

For example $265H_0\simeq461.0$ bits while a four-lane, two-vector
machine has only 64 bits of initial state at known rules. That gap
is an **opportunity** to exploit recurrence. It says nothing yet
about the complexity of doing so from partial observations. The
[paired depths](metadata-live-demonstration.md#two-depths-one-visible-prefix)
also show exactly when a hidden rule makes two different answers
consistent with an identical prefix.

## The first GPT

Start with the existing dense causal LM, no Engram, no expert routing,
no controller simulator inside the model and no extra tokens for
defaults. The prior [evidence](metadata-access-RECORD.md#recurrent-programs-and-live-observations)
includes a small grammar model and the September signal GPT. Neither
already measures this program population.

### Corpus and compute scale

An illustrative balanced panel has 16 rule-table draws per shape and
four independent initial histories per rule table. Reserve the nine
shapes with $(L,D)=(16,4)$ jointly for a composition holdout. All four
individual axes still occur in training. In each other shape propose
12 tables for training, two for development and two for unseen-program
evaluation. For each training table reserve the fourth initial history
as a distinct **seen-program** evaluation. Keep the guest header
fixed across histories of one program. Use a separate group of
matched-prefix pairs for the causal comparison.

Split by actual rules before expanding into observations. Group identical
effective instruction tables, all traversals of the same run, alternate
representations of a run and duplicate captured messages. Distinguish
deliberate sharing of a program in the seen-program panel from any
accidental overlap. If draws coincide, report the resulting independent
group counts. The nominal arithmetic below precedes any deduplication.

For sizing, take 265 ticks and the three fixed partitions above. This
gives $99\cdot12\cdot3=3564$ training histories, 944,460 distinct tick
positions and approximately 978,000 predicted IDs in one high-streaming
pass in expectation. Across all three schedules the expected number
is approximately 1.95 to 2.00 million. At two bytes per stored ID,
budget about 4 MB for these token arrays including one start per
document. Keep catalog, offsets, reference media and training activations
in separate accounts. Count the same source three times
for compute, once for independent evidence. Vary horizons and release
draws in the generalization panel. These numbers scope a data path.
They establish no throughput or learned result.

Archive one source record with program and run identity, code versions,
register and timing observations, reference media or reproducible
capture, and the declared receiver. Store immutable byte and fine-ID
streams, cut offsets and role attribution separately. Keep private
rules, future labels, exact tick annotations and diagnostic columns
out of the model input. An episode is one causal document. A transport
chunk, a pass or a release need not reset it.

### Training and decoding

1. Use the existing four-layer, width-128, four-head, 512-position
   causal-window scale as a baseline. Read the vocabulary size from
   the grammar. Shift inputs and targets by one within each document.
   Pack ragged episodes with independent document boundaries and no
   prediction from the end of one to the start of another. For long
   episodes carry or reconstruct the stated context, preserve positions
   and score each target once.
2. Train ordinary full-vocabulary next-ID cross-entropy on the actual
   sequence. Report total loss with framing. For conditional tasks,
   identify externally supplied fields in advance and separately
   report the loss on the remaining answers. Giving the true length
   at a live deadline is legitimate. Giving the final support, number
   of changes or final token count would supply a future answer.
3. Decode from the current parser, using only the preceding IDs. At
   `Need(q,...)` the legal next range is $[256k,256k+q)$, even if
   the implied site domain contains millions of alternatives. Take
   the selected branch, recompute forced consequences and ask again.
   This can be a contiguous logit slice. The network receives ordinary
   previous tokens. Neither a dense history-by-site mask nor a
   per-source output head is required.
4. Free-run the body from an announced duration, and separately let
   the model choose lengths and termination. Reparse and re-emit the
   continuations, resume selected prefixes at all digit positions
   including inside multi-digit answers, and render their observations.
   Compare a generated episode to what **its own** codes require.
   Report reference prediction error separately. Many distinct valid
   continuations can share a prompt.
5. In a chronological prediction task stop before an unreleased group.
   In a coarse-to-detail task supply the coarse pass of an already
   released group. The latter can include later source times than the
   first detail being predicted. Report the two tasks separately.

For raw softmax $p$, legal set $\mathcal A$ determined before the
target, and $Z=\sum_{j\in\mathcal A}p(j)$, report both log losses and
the mass assigned to invalid IDs. For a valid digit,

$$
-\log_2 p(j)=-\log_2(p(j)/Z)-\log_2 Z .
$$

A decoder constrained to the legal interval can be perfectly well
formed even when the model puts almost all mass outside it. The
grammar guarantees replay. Learning must earn its likelihood.

### Separating support from value when one token contains both

Use the legal digit conditionals to assign a probability to a complete
rank by multiplying down its path. At a changed site $j$, sum the
probabilities of the ranks for its alternatives to obtain $p(j)$.
A seal is a site-free outcome. For a selected alternative $a$,

$$
-\log_2 p(j,a)=-\log_2 p(j)-\log_2 p(a\mid j).
$$

The first term includes the gap and field identity. The second prices
the choice left at that field. For a toggle the second term is zero.
For a signed detail evaluate exactly the two candidate paths, sharing
their common prefix. A branch crossing a digit boundary needs its
own partial prefix to obtain its probability. No table of probabilities
for every possible address is necessary. This decomposition diagnoses
support and value behavior while training on the original IDs.

### How to tell whether the GPT used recurrence

First measure the exact source law that retains the one-tick
dependencies above and replaces the controller words with independent
uniform words. This is a null distribution for analysis. Both sources
share the early law and the same expected event counts. The running
presentation bit remains part of both. A local model can learn a lot
about sign and occupancy under either source.

At fixed guest and release schedule, let $P$ be the actual distribution
of a complete $n$-tick body and $Q_0$ this independent-word reference.
It assigns every observed message the probability obtained by scoring
the recovered changes in tick order with the known five-field law.
The spelling is bijective. Its expected negative log likelihood on
the recurrent source is exactly $nH_0$, including the information in
the closing choices. No probability needs to be charged a second time
for an implied omission.

For a normalized model $Q$ on bodies with the same public inputs,

$$
nH_0-\mathbb E_P[-\log_2 Q]
=D_{\rm KL}(P\Vert Q_0)-D_{\rm KL}(P\Vert Q).
$$

Thus a positive held-out advantage in **bits per run**, with uncertainty
estimated over independent programs, is evidence for structure beyond
the planted within-tick relationships. For $n\le L$ at fixed shape the
population advantage cannot be positive. A strong result on that
interval would warrant checking for extra conditioning or leakage.
For the conditional comparison supply the same guest header and length
tags to both scorers, then score every body digit including seals.
The model can receive a tag at the point where it occurs. Architecture,
extra supplied inputs and visibility of the rules must match the claim.

Report the following comparisons separately.

| Question | Matched comparison |
|---|---|
| Is the representation stable? | Equal source and profile across byte splits, digit splits, replay and regenerated canonical descriptions. Count pending and invalid inputs separately. |
| Does omission help? | Sparse choices, dense tuples and dense block ranks on the same captured changes and publication cuts. Include actual bytes, predicted IDs and framing. |
| Is the model using another observation? | Compare access to preceding register and audio information with paired conditional models lacking that information. Preserve target semantics. A fused rank may require an explicit conditional factorization for this comparison. |
| Can it predict beyond the local law? | Compare with $Q_0$, an order-limited empirical model and the independent-word population. Separate histories of known programs, new rule tables and unseen shapes. |
| Is the amount of recurrence material? | Plot results by $W,L,B,D$, context in **source ticks** and actual ID distance. Include the matched prefixes and the full-vector observer with its exact $8W$-bit change. |
| What does it cost? | Record fit time separately, peak retained raw data, time to first playable cut, sustained decode rate, memory, training positions per second, held-out bits per tick and elapsed time at equal source exposure. |

For the direct spectral arm add exact description replay, distortion
at each promised cut after the chosen synthesis, coefficient support
and parameter error, and synchronization on the original guest clock.
Cost all source-specific side information. A method that loses detail
requires a rate versus fidelity comparison.

Only after this baseline is interpretable does the [suffix and
enclosure comparison](metadata-engram-neighborhoods.md#isolating-the-tokenizer-contribution)
have a clear role. Keep the fine targets fixed. A binding available at
the next question can serve memory without being appended to the
token stream. Retaining that possibility is independent of training
the initial plain GPT.

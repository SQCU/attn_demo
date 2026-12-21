# Review checklist for canonical streams

21 December 2026 · [Request and clarification](metadata-access-SPEC.md#q22--canonicalization-given-arrival-order) · [Current implementation](metadata-file-tokenizer.md) · [Measured examples](../reports/2026-12-21-canonical-frontiers.md) · [Viewer](../cmux-assets/main/closure-atlas/frontiers/index.html)

**For a given medium, observation and ordered history of availability,
there should be one representation.** For the chosen vocabulary there
should then be one token sequence, with an exact causal inverse at every
promised cut. The same movie made available differently can have a
different basis, order, length and likelihood.

The main outstanding case is a release carrying **more resolution for a
previously published region**. Reading more of an existing tape works
today. Sending a newly acquired band for an earlier interval and joining
it into that interval's still-open coefficient description needs an
explicit rule for identity, ownership, inheritance and completion.

## What to put on a review

- [ ] **1 · Canonicalize.** Name the observation. Write down which differences
  disappear and which survive. Give each surviving fact a stable address
  and a deterministic way to normalize equivalent inputs.
- [ ] **2 · Serialize.** Recover that observation and its future obligations
  from actual bytes and, separately, from actual IDs. Name the shared prior.
  A tensor layout, an address order or a rendered preview alone cannot do this.
- [ ] **3 · Rearrange.** Specify which header facts and contents can trade
  places. Give the dependencies and one deterministic choice among legal
  orders for the arriving material. Decide whether an original physical
  permutation is observable.
- [ ] **3a · All available.** Show which header, support and value distinctions
  disappear under the shared rules when the complete object is available.
  Demonstrate a complete coarse pass over the whole object.
- [ ] **3b · Arriving in parts.** Do the same using exactly the committed
  prefix and the new material. Give a unique result for each history,
  including the slicing by time **and** resolution. Append without replacing
  earlier decisions. Show a live decoder can continue.

Fill these out per **observation**, even when several rows use the same
file type. The table records the intended coverage and the present boundary.
“Open” means the named operation still needs a representation or evidence.
A demonstrated spelling does not certify minimum bit length.

## Operand inventory

| Medium or operand | 1 · Canonical identity | 2 · Literal inverse today | 3a · What can move or disappear together | 3b · Live coverage and open work |
|---|---|---|---|---|
| Sparse metadata, support and signed values | Schema, inherited environment, legal sites and ordered exceptions | `coefficients` restores sorted site/value pairs. Header changes use the same sparse operation | A value can imply its gap and address. A seal can settle an entire remaining domain | The reader continues partial choices. Open for arbitrary sparse inputs arriving out of site order and for independently observed zero versus absence |
| Uncompressed still | Extents, lanes and the actual pixel bytes, with no clock | `image` restores the sampled field | Folded y/x refinement, all coarse rows then selected rectangles. Unneeded detail has no occurrence | One complete image or successive cuts work. Open for independently arriving tiles or higher bands of an existing still |
| JPEG as a file | Component blocks, quantized DCT, tables, markers, scan and reconstruction details | `jpeg` restores accepted file bytes | Transmit marker exceptions, then nested DCT squares across all blocks. Preserve material required to reconstruct the original scan | An existing file can be read progressively. Open for mapping arbitrary arriving scans to newly committed refinements |
| Sound and sampled time series | Sample type, rate, channels, actual temporal extent, optional container details | `pcm` and integer `wav` restore samples and, for WAVE, ancillary bytes | Window and signed frequency refine jointly. Silence and unused supports cost no per-site event | Independent ragged PCM intervals work. Open for adding newly supplied subbands to a prior interval, and for arbitrary non-PCM numeric series |
| Image motion | The trajectory of each spatial coefficient, including the clock, temporal support, frequency, quadrature and lane | `M` in `video`. Its projection retains the original geometry. Store the appearance once for visible reconstruction | Folded time, signed bin, y and x are support axes. A held field requires no motion values | Joint cuts and fresh time spans work. Open for an independent feed of sparse motion refinements bound to a previous appearance |
| Video with sound | Full image samples at their stated times, plus the associated PCM and clocks | `video` restores RGB or other declared byte lanes and PCM. MPEG comparisons start at decoded fields | Appearance, motion and audio share one stage across all available roots. Any field can be selected without renumbering the others | Whole and ragged AV releases work. Open for asynchronous tracks or bands of one persistent scene. Exact MPEG container and coded picture syntax would be a separate file observer |
| Fitted chirplet parameters | Fixed chart bounds, slot identity, parameter values and precision | `chp` restores supported eight-bit CHP1 charts | High nibbles for every slot first. Low-only changes survive an omitted high nibble | A cut of a fixed table and successive tables work. Open for later precision changes on persistent slots and any rule identifying atoms across refits |
| Loaded instructions and ports | Entry point, reachable operations, ordered ports, immediates and any observable layout | `in01`, `ex01` recover guest bytes, including shuffled explicit PCs | An opcode licenses successors. The original table permutation can come last | Outstanding ports are visible. Open for versioned loads, relocations and general LLVM graphs. The current LLVM demonstration transports the guest |
| Timed machine commands | Guest, duration, tick, operand identity and command | `pc01` restores the journal. Its execution yields register and device observations | Independent commands can be grouped by operand prerequisites before physical replay in tick order | Whole and ragged journals work. Open for a change of loaded code version within a persistent execution |
| Runtime stack, register and debugger bytes | Snapshot, lane, width, stride, state version and partial final row | `stack` restores bytes with a declared stride | Keep only XOR transitions in each lane. Preserve transitions needed by a requested observation | Ragged histories work, with a fresh baseline per release. Carrying predecessor bytes between releases and changing the schema in place remain open |
| Arbitrary text and binary | Exact bytes, including NUL. UTF-8 spelling is significant | `text` uses literal bytes. `bytes` uses a zero prior | Omit inherited length and byte information where applicable. Character sequence remains observable | Successive byte records work. Open for canonical cross-release BPE fusions or a text address hierarchy beyond literal order |
| Mixed sequence | Ordered releases, their kinds, prior scope, clocks, identities and stop | The same release reader accepts heterogeneous records | Stable types and inherited metadata allow interleaving without a dense side map | A [15-record stream](../cmux-assets/main/closure-atlas/frontiers/operands/mixed.wire) works. Open for shared ownership across independently arriving, overlapping records |

The [pulse-echo source](joint-source-acceptance-revision-plan.md) is a useful
extension of the same support question. Its production coefficient
geometry exists. This file grammar does not yet promise a pulse-echo file
inverse. Likewise the examples using LLVM do not establish an arbitrary
LLVM bitcode inverse. Preserving an opaque file as bytes is possible
without exposing any of its internal dependencies.

## Give the arrival history a precise meaning

Let $m$ select the fixed public rules for the medium. Let $X$ be the
observation and $A=(a_1,\ldots,a_n)$ the ordered groups of facts made
available together, including their declared publication boundaries.
A group can cover a ragged time span, any specified refinement interval,
a set of spatial supports, a code load, or a combination. The contents
of a group are facts of $X$. When the grouping is part of the observation,
encode its non-inferable parts or state exactly how the receiver gets them.

Fix the basis, integer or finite chart, default law, version rules,
grammar and tie breaks once. A plan is derived from the admitted history.
It is not another free choice left to each writer. For the same $m,X,A$,
arrival within a simultaneous group, physical strides, worker completion
order and packet sizes must all yield identical committed bytes and IDs.

Write $P_i$ for the committed stream after group $i$, before end of
stream. The online requirement is

$$
(\Gamma_i,\Delta_i)=F_m(\Gamma_{i-1},a_i),\qquad
P_i=P_{i-1}\Vert\Delta_i.
$$

The state needed for subsequent public decisions must be recoverable
from the prefix and shared conventions. Any two inputs with the same
admitted history through $i$ have the same $P_i$, whatever happens next.
A final close is a separate decision. Published bytes end at aligned
cuts. A partial digit stays in the continuation.

- [ ] Distinguish **acquisition** of new facts, **publication** of a view,
  **polling** the inverse at a requested time and **fragmentation** of a
  fixed byte or ID string. Only the first two determine the declared history.
- [ ] For the same history, permute independent acquisition strips and
  fragment the wire differently. Compare the full descriptions, exact
  IDs, bytes, recovery of each cut and pending obligations.
- [ ] For a different history, compare like observations at like coordinates.
  When two lossless schedules end on the same sample field, compare its
  bytes. Never require the same fitted coefficients from two different
  temporal windows. When the underlying coefficients **are** fixed, retain
  their identities across the join.
- [ ] Keep the source's real time and resolution extents. A short final
  interval, an interval containing no exceptions and an interval still
  awaiting data have distinct meanings.

### An example with both time and resolution

[Move the cut across these three histories in the viewer](../cmux-assets/main/closure-atlas/frontiers/index.html#arrivals).

Use two disjoint spans $L=[0,4)$ and $R=[4,11)$ in one declared chart.
Write $L_0,L_1$ for two successive bands of the first span and similarly
for $R$. Assume the supports in this example stay inside their spans.
Each cell can contain a different number of nondefault facts.

| What became available | Required canonical publication for this example | What a cut after the first two cells preserves |
|---|---|---|
| All four cells together | $L_0,R_0,L_1,R_1$ | Coarse information over both spans |
| All of L, then all of R | $L_0,L_1,R_0,R_1$ | Both levels of L, R still pending |
| Both coarse cells, then R detail, then L detail | $L_0,R_0,R_1,L_1$ | Coarse information over both spans |
| Same bytes as the first case delivered one byte at a time | $L_0,R_0,L_1,R_1$ | Exactly the first case |

The table lists logical cells using L before R for simultaneous peers.
It gives no cell a mandatory token. The third row needs late refinement
of a known scope. The existing stream of complete releases alone cannot
express that obligation. A transform over all eleven instants could also
choose a different chart entirely. Holding the chart fixed here isolates
the effect of order.

## 3 · Review a proposed permutation

A swizzle acts on **typed facts**. Gap ranks, delta bindings, alignments
and seals are then determined in that order. Moving already packed bytes
can change the meaning of everything that follows.

- [ ] Give each fact its source identity, scope and version, actual support,
  refinement coordinate, interpretation and prerequisites. A channel or
  real/imaginary part cannot hide a refinable axis.
- [ ] Supply the minimal interpreting information before first use, or
  settle it in the same unambiguous choice. Examples include geometry,
  channel interpretation, a parameter bound, opcode arity and address space.
- [ ] Permit an observable layout difference to follow the content when
  the decoder can already interpret the content. In EX01 the fork opens
  ports before its children, while the original physical table order
  follows the instructions.
- [ ] Swap two ready facts on paper. Do the same labeled observations,
  public state and legal continuations result? If a use, write, side
  effect, branch choice or inherited binding changes, record that dependency.
  Choose one order for the commuting alternatives.
- [ ] Within one availability class, visit joint stage, stable root,
  generalized Morton position, then explicit component and channel.
  Dynamic program ports use their opening depth and actual port labels.
  A sibling's rank among survivors is never its identity.
- [ ] For overlapping slices, identify the same fact by the same address,
  precision and version. Emit it once under a deterministic ownership
  rule. Agree on overlaps, or represent an explicit correction or new
  version. If the composition **adds** contributions, preserve multiplicity
  and define arithmetic and rounding order. Identical numbers can be two
  distinct summands.
- [ ] If a basis support crosses a slice, establish how it becomes known.
  Wait, provide a recoverable summary, or declare a different local basis.
  A previously published value cannot silently change meaning. A truncated
  projection sealed as complete differs from a pending continuation.

For general instruction graphs, dependency order constrains the choices
but rarely resolves ties. A loop requires a way to name back references,
such as block identities and later definitions. A proposed order must
handle effects, control flow, operand roles and any observed physical
layout. A stable tie break can use an already public identity. Depending
on arbitrary allocator names would forfeit invariance to renaming if the
observer declares those names irrelevant. The same review applies to a
spectral support graph. Neither problem forces a raster order or
bidirectional attention. Execution order, serial disclosure and the
history a predictor is allowed to use are three separate relations.

## 3a and 3b · What would justify “maximally sparse”?

Use [receiver equivalence](metadata-access-relations.md#the-receivers-equivalence).
At a decision, two possible states are interchangeable only if they give
the same promised observations and admit equivalent future continuations.
An inherited fact can act at many sites without an occurrence at any one
of them. A necessary distinction can be carried by a subsequent gap,
a value-bearing choice or a seal. A temporary pause carries no such answer.

- [ ] State the inherited environment separately for metadata and values.
  Remove unchanged fields, implied placements, untouched subtrees and
  forced actions. Keep a measured zero distinguishable from absence
  whenever the observer needs that distinction.
- [ ] Account for every remaining boundary, route and override. Give two
  legal completions that the receiver must distinguish by the relevant
  deadline, or identify the decision elsewhere that already separates
  them. Include the cost of changes to the default itself.
- [ ] For **3a**, allow the writer to inspect the whole admitted object.
  Verify each promised coarse view is recoverable. If it must also reveal
  only that view, include early lengths, occupancy, tables and timing in
  the disclosure review. A preview can look coarse while its header
  already gives away the entire fine support.
- [ ] For **3b**, repeat the argument with the actual admitted prefix at
  each deadline. No later count, fit, future dictionary choice or future
  extent can justify today's omission. Give a meaning to empty releases,
  pending scopes, explicit closure, interrupted digits and restarts.
- [ ] Report exceptional metadata fields and edits, occupied addresses,
  joint choices, wire bits including alignment and framing, and model IDs
  separately. Count the shared side information once at its real boundary.
  A sparse source should not require a dense coordinate or mask table.

**Three different claims need different evidence.** In a fixed
default-and-exception representation the nondefault set is unique.
Removing any one of its entries without transferring its effect changes
the result. A smaller representation may exist after changing the
binding, grouping or order. Minimum wire bits or minimum model IDs needs
a specified admissible family, cost and lower bound or optimization
argument. For an online policy the comparison must also respect shared
prefixes. If the first release must choose a default for the next one,
two possible futures can favor opposite defaults. No single decision
can attain both hindsight optima. A fixed causal policy can still be
canonical. The [measurements](../cmux-assets/main/closure-atlas/frontiers/operands/formats.txt) include
1,000,003 silent PCM samples in nine bytes with no coefficient occurrences,
and 26,448 source bytes of text costing 26,454 bytes literally versus
52,900 under a sparse zero prior.

## What an ordinary causal GPT can rely on

- [ ] **Canonical segmentation.** Specify the vocabulary and the one
  spelling of each legal choice. Require $D(T(x))=x$ on the chosen
  description and $T(D(s))=s$ for every admitted complete ID string.
  For every admitted prefix $p$, every completion retokenizes with $p$
  intact. Keep unfinished parser state. A unique set of facts by itself
  cannot resolve two legal BPE segmentations.
- [ ] **Two distinct neighborhoods.** At a commitment ending at $i$, use
  the actual suffix $S=(t_{i-2},t_{i-1},t_i)$ and the structural key
  $E=(\mathrm{parent},\mathrm{role},t_i)$. A mixed key can use parent
  and selected lags. Compute all of them from the admitted prefix for
  predicting $t_{i+1}$. Check both directions of disagreement below.
- [ ] **KV reuse.** Appending a legal continuation must leave the existing
  IDs, positions, mask and any model-visible side inputs for that prefix
  fixed. Preserve the exact grammar state for resumption. Ordinary
  prefix caching can use full equal blocks under identical model and
  cache context. A changed earlier ID can end that reuse even when
  later Engram addresses match. A new release need not reset the context.
- [ ] **Pretraining and perplexity.** State the modeled choices, available
  context, stop and predicted-ID denominator. With those fixed, one
  next-ID loss gives $\mathrm{PPL}=\exp(-\sum_i\log p(t_i\mid t_{<i},C_i)/N)$
  over $N$ scored IDs. Include arrivals and headers if predicted. If
  supplied, report conditional likelihood given them. Across segmentations
  also report total negative log likelihood in bits per common source
  unit. Per-ID perplexities with different denominators are insufficient.

| Concrete observation | Serial trigram | Enclosure key | What a lookup can distinguish |
|---|---|---|---|
| [Still row 39 and movie row 187](../cmux-assets/main/closure-atlas/frontiers/operands/observed.tsv) | Both `782 774 787` | Different | Both end in +49. One refines y=160, x=0 in the still. The other refines time=1, bin=0, y=5, x=0 in motion |
| [JPEG section 3, site 45](../cmux-assets/main/closure-atlas/frontiers/01/key-examples.tsv) | `770 770 770` and `772 782 770` | Same | Both commit −1 at the same role. The serial history reveals a changed preceding gap |

The [live trace](../cmux-assets/main/closure-atlas/frontiers/operands/live.tsv) compares each fixed history under
two transport fragmentations. It includes 55,296 timed instruction
commitments across 36 streams plus 319 sampled events in a mixed stream.
Matching keys establish addressability. Whether one key predicts the
next decision better, conditional on the other, is a separate learned
or statistical question. For a common population of scored commitments
with next digit $Y$ and shared conditioning $C$, the two ideal quantities
are $I(Y;S\mid E,C)$ and $I(Y;E\mid S,C)$. The examples show that the
keys induce different partitions. They establish neither quantity as
positive. With an exact full prefix already in $C$, both keys are
deterministic functions of it. Measure the value of each restricted
history, or the gain for a fixed capacity predictor, accordingly.

## Current review decision

**Demonstrated** · Fixed-description inverses, inherited header and value
omission, joint cuts, selected projections, ragged complete releases,
incremental key extraction and canonical replay on the cited inputs.

**Open** · The same persistent object receiving independently arriving
time and resolution slices, including overlaps and later detail, with
one reproducible ownership rule. A useful next evidence set is the
four-cell example above under all three histories, plus an empty slice,
a crossing support and two equivalent orders of acquiring siblings.
Report each history's tokens and wire bytes, the recovered commitments
after each group, and the two kinds of key agreement separately.

[Original omission argument](metadata-access-relations.md#6-what-the-sparse-form-must-preserve) · [Which cuts can coexist](metadata-streaming-and-bytecode.md#which-cuts-can-coexist) · [Prefix stability](metadata-streaming-tokenization.md#what-must-be-stable-under-generation) · [Engram neighborhoods](metadata-engram-neighborhoods.md) · [Research index](metadata-access-AGENDA.md)

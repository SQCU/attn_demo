# Metadata access record

[Questions in the user's words](metadata-access-SPEC.md) · [Derivations](metadata-access-relations.md) · [Open questions](metadata-access-AGENDA.md)

## 20 December 2026 · Five methods to carry forward

Historical references are Git objects in `attn_demo` unless otherwise
specified. Paths at an old revision are given in `revision:path` form.
The source reading is anchored at `2def40b8`. This record extracts
methods from earlier work. The December formulas are deductions, with
no new codec or training run.

### 1. Promote a repeated string to a name

[Q9](metadata-access-SPEC.md#q9--byte-pair-encoding).
In `0a533813:docs/morton_coefficient_bpe_baseline_20260731.md` the order
is already defined by the coefficient representation. Centroid assignment
produces categorical IDs. Adjacent pairs are learned within documents,
then recursively expanded before the same centroid lookup. See
`0a533813:codec/morton_bpe.py`, `learn_bpe_merges` and `expand_bpe_ids`.
The historical report records zero ID discrepancies after expansion.
That equality is relative to the quantized input to BPE.

| Bricks per base ID | Training ID reduction | Held-out mean base bytes | Held-out mean BPE bytes |
|---:|---:|---:|---:|
| 1 | 0.45% | 2,381 | 2,549 |
| 4 | 2.39% | 600 | 629 |
| 16 | 26.32% | 156 | 122 |

The ten-minute fit used 16,384 base IDs and the 5% Morton prefix task.
The evaluator `0a533813:codec/morton_bpe_checkpoint_evaluation.py` counts
fixed-width payloads with frame headers. Going from 14 to 15 bits needs
a reduction above $1/15$ for a strict win before rounding at equal framing.
Training ID percentages and held-out bytes describe different populations.
The useful comparison is between spelling length and bit cost at identical
decoded IDs. [Vocabularization](metadata-vocabulary-gradients.md) also
changes which event can be predicted directly.

### 2. Compare complete exact representations of the same row

[Q6](metadata-access-SPEC.md#q6--what-was-paid-for).
`fbc5f2ef:docs/sit-high-resolution-sparse-scaling.md`, lines 132–165, separates
a rule indexed by scale from an arbitrary occupied topology. Its TinyStories
example uses width 64, seeds the first dictionary from prepared rows and
chooses the shortest exact row among zero, one and two learned stages.
The named 32 held-out examples at the two-scale cap averaged 23.53 tokens
versus roughly 739 previously, and the six-scale account gives 26.03.
The report says every measured row chose one stage. The candidate with
zero stages was available. It is distinct from eliding the row.
The method is in `fbc5f2ef:src/dnn/modules/spectral_image_tokenizer_encoder.py`,
lines 305–351. This was a different semantic field and task from September.
The reusable principle is to charge the whole exact representation,
including residuals, controls and any shared table.

### 3. Give a local instruction its address through inheritance

[Q2–Q4](metadata-access-SPEC.md#q2--what-does-a-missing-relation-mean).
In `ca66a90b:src/data/sparse_multilod.py`, `SparseCoefficientRows`
allows a structural connector with no significant amplitude and a nonempty
successor set. `sparse_tree_route_from_coefficients` and
`expand_sparse_tree_route` preserve current ordinals by executing only
the frontier instruction. The root-to-first-detail step retains the
ordinal. Thereafter the historical four-way law sends $(m,j)$ to $4m+j$.
Thus the low and third bits active under 5 open 20 and 22.

In `ca66a90b:src/dnn/modules/sparse_tree_route_codec.py`, lines 305–348
and `decode_next_scale`, a document code supplies a predicted route. Only
disagreements get override records. Shared prediction, masks and explicitly
located corrections are the historical mechanism. The [sparse event
language](metadata-access-relations.md#2-a-sparse-language-at-both-levels)
asks when position in the traversal can supply even the exception address.
The transferable idea is a named child generator and its exact corrections.
The present mixed-radix grammar uses original digit tuples on present edges.

`9d51b50f:src/data/sparse_frontier_sampling.py` also uses a coefficient
prefix to inform future reads. When a source-side procedure has access to
target values, a receiver can reproduce its decisions only from corresponding
admitted information or explicit decisions.

### 4. Put the explanation of absence in the enclosing context

The August 21 user-dictated document
`926b091c:docs/dual-metadata-header-design.md` states

> THE CONTEXT IS AN EXPLANATION OF OMITTED TOKENS.

Its geometry establishes how the sequence maps into the domain. The
sparsity description explains the retained structure. A later application
in [the edge record](epsilon-ztc-RECORD.md#r2--2026-08-30--present-edge-identity-and-causal-visibility-unattended-to-partial)
separates a structural target from a candidate question with an accepted
parent. The [packet projection](../src/data/model_tensor_packets.py#L228)
keeps the immediate frontier, including negative decisions. The
[censored estimator](../src/data/epsilon_ztc_estimator_relation.py#L144)
uses a different view from a receiver placing an already selected packet.
This provides a concrete example of context-dependent relevance.

The [September frontier report](../reports/2026-09-14-restored-joint-profiling.md#rejected-descendants-in-neural-graph-field-metadata)
gives 5,633,680 structural edges and 1,173 frontier queries in the audio
case. A structural edge can remain a target while contributing no question
to this particular pass. These counts describe different domains of
observation.

### 5. Charge each inherited dependency once

[Q3 and Q5](metadata-access-SPEC.md#q3--what-counts-as-sparse).
The [August 30 activation-rank construction](epsilon-ztc-RECORD.md#r3--2026-08-30--parallel-complete-row-pdf-selection-unattended-to-partial)
and [budget reduction](../src/data/basis_rejection.py#L1194) charge
each node at its earliest activation. For the same realized proposal
order, subtree minima followed by one prefix sum implement closure-cost
admission. In the other direction, [attention intervals and their
transpose](../src/dnn/modules/epsilon_ztc_estimator.py#L85) use endpoint
order and searches. Original induced positions and physical rows are
different coordinates, as defined by
[the SML visibility relation](literal-metadata-coefficient-sequence.sml#L624).
Both methods expose operations richer than membership testing.

## September accounting

This is arithmetic on the existing
[comparison](../figures/training_evidence/interval_gaps_20260915/comparison.json)
and [population records](../figures/training_evidence/interval_gaps_20260915/context-sensitivity.json).
There is one recorded observation for each of seven source members. All
used the initial checkpoint, a uniform proposal law, budget 4,096 and
replay seed 92,756. The [historical run account](../reports/2026-09-14-restored-joint-profiling.md#exact-interval-gaps-remove-repeated-absolute-address-context)
identifies `244b783f` and runtime `ca8066ed`. A rate aggregated below is a
ratio of totals over these observations.

| Source | Complete rows | Selected rows | Body patches | Metadata | Geometry | Censored geometry | Asked edges | Positive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dragon Haar | 24,576 | 4,095 | 3,376 | 11,037 | 10,877 | 329 | 9,936 | 2,559 |
| TinyStories Haar | 98,304 | 4,095 | 2,874 | 16,771 | 16,571 | 450 | 12,484 | 3,711 |
| Animatrix | 1,530,564 | 4,335 | 4,335 | 650 | 570 | 530 | 4,860 | 0 |
| Utena | 1,555,200 | 4,092 | 3,998 | 14,644 | 14,428 | 529 | 13,336 | 2,134 |
| Audio chirplet | 4,608,000 | 4,069 | 717 | 3,976 | 3,952 | 1,377 | 1,173 | 158 |
| Motion chirplet | 12,288 | 4,096 | 512 | 665 | 657 | 537 | 34 | 16 |
| Pulse echo | 2,304 | 2,304 | 288 | 662 | 654 | 618 | 18 | 18 |
| **Combined** | **7,831,236** | **27,086** | **16,100** | **48,405** | **47,709** | **4,370** | **41,841** | **8,596** |

**Derivation and units.** Use each population's `complete_row_counts`,
`selected_patch_counts`, `metadata_token_counts` and `geometry_token_counts`.
The correspondence record gives `transmitted_selected_row_count` and
`frontier_edge_count`. The first dimension of
`censored_sequence_geometry_key_positions` gives censored geometry positions.
For the positive count take `rate_target_realized_present` in the reference
arm. Its [Boolean target](../src/data/epsilon_ztc_estimator_relation.py#L198)
has squared norm equal to the number of true entries. Round the recorded
[full squared norm](../tools/measure_task_basis_conditioning.py#L87)
to the nearest integer to remove floating arithmetic error. The norm is
over the whole vector even when the sample count is smaller. Positive
edges count nonroot nodes. They are not selected rows or patches.

The [placement comparison](../tools/measure_task_basis_conditioning.py#L554)
reported zero ordinal and document distance in all seven observations.
The neural presentation used 3.0065 metadata positions per body patch.
The two graph fields together accounted for $48{,}405-47{,}709=696$
positions. The gap between the two geometry views was 43,339 positions.
[Packet geometry](../src/dnn/modules/task_basis_operations.py#L115) includes
selection intervals and updates summary counts, while [censored geometry](../src/dnn/modules/task_basis_operations.py#L652)
uses empty selections. The difference includes changed summaries, so it
does not isolate interval cost exactly.

### Three different reductions in the same example

1. **Express a relative address.** The change from absolute starts to
   [gaps from the preceding end and count minus one](../src/data/basis_geometry.py#L224)
   changed metadata positions from 72,546 to 48,405 in the recorded
   comparison. The inverse is a document-local prefix sum. Selected
   ordinals 1, 2 and 5 yield pairs $(1,1)$ and $(2,0)$. At patch width
   eight their slots remain 1, 2 and 5 when the other patch keys agree.
2. **Choose a spelling.** With the pinned `de-fault-transformer` revision
   `401707ffd9043257d8af50fc27628d7dcee1c948`, file
   `src/de_fault_transformer/integer_metadata_rvq.py`, lines 291–440,
   an exact row in this case has three control tokens, a token per active
   learned stage, and coordinate and signed value digits for nonzero
   residuals. The [September call](../src/dnn/modules/task_basis_operations.py#L629)
   supplies a common stage count. With no learned stage the ordinary
   width-16 [ordering record](../src/data/basis_geometry.py#L268) beginning
   $(5,1,8,1,3)$ has five one-digit coordinates and six signed base-16
   value digits including the extra digit for positive eight. That is
   $3+5+6=14$ positions in that spelling.
3. **Omit an occurrence.** If a different grammar has already fixed that
   exact ordering and patch declaration, the local copy contributes zero
   positions. Any variation still needs an identifying distinction. This
   is a conditional example. The existing contract transmits the record.
   Neither dropping a learned stage nor choosing an all-zero atom makes
   the row itself disappear.

**A literal omission already present inside the row.** In the pinned
dependency, `_exact_residual_tokens` at lines 326–368 selects residual
coordinates with nonzero entries. Write their positions $i_1<i_2<\cdots$
with $i_0=-1$. The next coordinate argument is $i_j-i_{j-1}-1$.
Only those arguments and their associated residual values appear inside
the frame. A row with live residuals at 0, 1 and 5 carries gaps 0, 0 and
3. The zero gap means “immediately next”. It spends no token on absent
coordinates 2, 3 or 4. The exact-residual marker and row boundary remain.
The generalization in the [main note](metadata-access-relations.md#how-the-same-construction-applies-to-metadata)
iterates this rule at the level of stage, field or record whenever the
enclosing law supplies the next domain and its end.

### Conditional bounds for the selection information

For document $i$ write $N_i,K_i,E_i,J_i$ for the complete rows, selected
rows, asked edges and positive edges in the table. Assume a shared, ordered
geometry, the exact frontier generator, roots, node-to-row ownership,
mandatory rules and stopping convention whenever the description needs
them. These alternatives bound the cost of **identifying selected support**
under those assumptions. They do not price an entire header or preserve the
neural processing of differently spelled inputs.

| Description | Selection bits summed by document | Additional information required |
|---|---:|---|
| Arbitrary selected-row subset | $\sum_i\lceil\log_2\binom{N_i}{K_i}\rceil=182{,}825$ | Counts and complete order |
| One bit per asked edge | $\sum_i E_i=41{,}841$ | Reproducible frontier and its end |
| Rank of the frontier answer string | $\sum_i\lceil\log_2\binom{E_i}{J_i}\rceil=28{,}273$ | $E_i,J_i$ and the same frontier |
| Exactly reproducible selection | Zero extra outcome bits once every operand is admitted | Entire selection law and its varying inputs |

A subset index is a fixed-length upper bound for these selected sets.
It is a worst-case counting bound if every combination is allowed.
Some binary answer strings with the given counts may be unreachable.
The frontier rank is then an upper bound too. Raw bits round to 5,233
bytes for the second row when each document is byte-aligned. A whole
rank can require a buffer or earlier disclosure of a count. The
[uniform proposal construction](../src/data/basis_rejection.py#L742)
uses source identity, seed, counts and mandatory floors. Receiver-side
deterministic replay would also need the exact order, topology, row costs,
closure and tie conventions. Count any source-specific operands the
receiver has to acquire. The [synthesis boundary](literal-metadata-coefficient-sequence-revision-plan.md#decoded-header-execution-authority)
separates source provenance from transmitted geometry. No replay of all seven documents from a short
header alone is claimed.

For scale only, suppose a **new** phase-specific symbol can carry 12 bits,
and take $4{,}370+696=5{,}066$ positions as a common allowance for the other
terms. Round each document's selection bits separately to 12-bit symbols.
A subset rank adds 15,239 symbols and five framing words per document
(mode and two 24-bit counts). The direct frontier adds 3,489 and three
words per document (mode and a 24-bit count). The ranked frontier adds
2,358 and four words per document (16 bits each for version and two
counts). The corresponding totals would be 20,340, 8,576 and 7,452
positions, or 1.26, 0.53 and 0.46 times the body count. These are
**illustrative budgets** for a chosen alphabet and framing. They have
no measured replacement codec behind them. They assume the common allowance
suffices, preserve a separate allowance for the graph fields, and do not
specify how a trained model would use the new symbols.

## The September language model

[Q10](metadata-access-SPEC.md#q10--what-supervision-does-the-vocabulary-create).
The [scalar grammar](../src/data/chirplet_token_grammar.py) is an independent
vocabulary example. The following pinned sources in the sibling repositories
fix the dimensions used in the [output-head derivation](metadata-vocabulary-gradients.md#september-scalar-chirplet-grammar).

| Repository and revision | Evidence location | Fact used |
|---|---|---|
| `dff_sparsify`, `d7acfe59e9dfadaa74e17dfa4b6880c9efe7aead` | `configs/chirplet_engram_gpt_20260930.json`, model | Width 128 and 512-position window |
| Same | `src/dnn/modules/chirplet_engram.py`, lines 94–142 | Untied vocabulary of 2,050 and a separate memory projection |
| Same | `tools/run_chirplet_engram_gpt.py`, lines 118 and 288–289 | Full next-ID cross-entropy for scoring and training |
| Same | `tools/decode_chirplet_gpt_continuations.py`, lines 77–82 | 256-way typed continuation at temperature 0.7 |
| Same | `docs/chirplet_engram_gpt_20260930.md`, “Actual autoregressive decoding” | Generation and evaluation conditioning |
| `de-fault-transformer`, `536dd276a6a9bf79992f07e14d41d52167429018` | `src/de_fault_transformer/causal_lm.py`, lines 382–432 | Bias-free linear head in the untied case |

These source locations establish the presentation and model dimensions.
The projection percentages in the [linked paper](https://arxiv.org/abs/2603.10145v2)
belong to the paper's experiments. The sparse grammars, binary decision
examples and analytical comparisons here require no new model results.

## Bytecode and arrivals

[Q12 and Q13](metadata-access-SPEC.md#q12--availability-and-levels-of-detail-in-bytecode)
ask how a single representation can expose different levels of detail
under different release schedules. [The derivation](metadata-streaming-and-bytecode.md)
uses two separately versioned sources.

* In `attn_demo` at `043f4745bd1f4d2e2a565753ba6281384079796c`,
  [root construction](../src/data/finite_product_chirplet_documents.py#L1146)
  and [product ordering](../src/data/product_refinement.py#L789) separate
  when a root becomes available from how its interior is refined.
* In the separate `closure-bytecode` repository at
  `7ae3b48fecd05831ad77e90f0a1c60f6342e2b08` the following locations
  identify the reusable examples. The guest formats and observations
  predate this analysis.

| Location in `closure-bytecode` | What it establishes |
|---|---|
| `FORMAT.md`, `machines.py` lines 7–97, `interpreter.c`, `llvmwrap.py` | Finite guest semantics, five selected program shapes, implicit and explicit interpreters |
| `wire.py` lines 139–249, `layout.py`, `tokens.py` | Prefix queue, canonical release, physical PC residual and separate token spelling |
| `net.py` line 51, `observations.py` lines 13–115 | Active-pair reduction, exhaustive order enumeration for the diamond and the two Haar prefix observations |
| `evidence/observations.json` lines 3–90, 356–669 | First-tick order counts and literal prefix views |
| Same file, `machines` entries beginning at lines 824, 943, 1048, 1141 and 1271 | Instruction and byte counts for `diamond`, `haar`, `hole`, `spine` and `ragged`. The first three include literal hex at lines 867, 980 and 1083. |

The [arrival table](metadata-streaming-and-bytecode.md#one-sequence-two-partitions)
retains the integer draws used from `jot -r 64 3 7` and `jot -r 6 63 128`.
The sample pool lengths play no role in the analysis. The common endpoint
at event 265 and the arrangement of the example programs were chosen
after the draws. The independent uniform renewal calculation is separate
from this constructed illustration.

For each program subtract ten header bytes. A body with $n$ definitions
and $b$ bytes contains $(b-n)/2$ immediates. In `ragged` all the
immediate-bearing leaves are at the last depth. In queue order its
173-byte body therefore starts with 62 short records followed by 37
long ones. Combining the eight bodies gives the displayed 539 bytes,
137 immediates and eight changes of width. The 80 header bytes remain
outside the cursor calculation.

Only arrival sizes were newly sampled. The arithmetic transition spelling,
the progressively refined offset spelling and the alternate source laws
are analytical constructions. No new parser, encoder run or model result
is behind them.

## Selective detail and Engram

[Q14](metadata-access-SPEC.md#q14--one-representation-for-selective-detail-and-engram)
connects the [September demonstration plan](chirplet-engram-demonstration-plan.md)
to [selective detail](metadata-beams-and-engram.md). The September 29
session *Assess Engram tokens for signals* asked about recurring two-
and three-token suffixes in a common discrete interface. Its October 1
follow-up distinguished sharing memory updates with text from fitting
the original signals. The new examples preserve that separation.

### Evidence at the two interfaces

At `7d7d32c005bcb08eda2d73f96828806d017e0913` in `attn_demo` the
[shared header](../src/data/header.py#L64) exposes both the finite
parametric grammar and the [coefficient packet](../src/data/model_tensor_packets.py#L210).
The latter uses selected rows plus geometry and two graph fields.
The former uses signed and unsigned parameter ranges represented by
typed scalar digits. Being exported together does not give a reader a
conversion between them.

The [current selector](../src/data/basis_rejection.py#L1194) consumes
activation ranks, indivisible costs, an unavoidable floor and budgets.
[Critical significance and Boolean closure](../src/data/basis_refinement_graph.py#L88)
use a common subtree maximum. [Compact row segments](../src/data/basis_rejection.py#L50)
and [requested paths](../src/data/product_refinement.py#L830) are two
existing ways to avoid spelling a full domain. The [earlier address
generator](#3-give-a-local-instruction-its-address-through-inheritance)
and [program evidence](#bytecode-and-arrivals) establish additional
instances of locally determined placement.

The separate `dff_sparsify` repository at
`d7acfe59e9dfadaa74e17dfa4b6880c9efe7aead` contains the following
observations.

| Location | Fact used |
|---|---|
| `docs/chirplet_engram_gpt_20260930.md`, “Real-media pilot and its limits” | 16 stills, 32 audio windows and 16 motion descriptions, split into 52 training and 12 validation documents |
| `src/dnn/modules/chirplet_engram.py` lines 16–84 | Projected suffixes, boundary handling, two heads per order, contextual gate and causal convolution |
| `tools/run_chirplet_engram_gpt.py` lines 230–259 and 288–290 | Imports the projection from the spectral header and trains against the fine target |
| `artifacts/chirplet_engram_comparison_20260930/summary.json` | Two-seed, step-160 held-out payload loss at matched parameter count, below |

| Fine MoE and Engram, 2,341,056 parameters | All | Still | Audio | Motion |
|---|---:|---:|---:|---:|
| Identity address projection | 7.108 | 7.795 | 7.039 | 6.741 |
| Discard four low bits per parameter for addresses | 6.310 | 6.680 | 6.435 | 5.895 |

Units are bits per **fine payload token**. The 0.798 difference in the
first column is a held-out likelihood comparison on the original atom
order. It gives no estimate for a changed sequence, text transfer, or
the storage cost of a beam. The proposed paths, two-byte refinements
and extended ID tables are deductions on a stipulated small domain.
No model or codec was run for Q14.

## Serialization and enclosure neighborhoods

[Q16](metadata-access-SPEC.md#q16--serialization-and-enclosure-neighborhoods)
proposes retaining the actual suffix alongside addresses computed from
the binding of an occurrence. The [analysis](metadata-engram-neighborhoods.md)
uses the following distinctions.

| Evidence | Scope |
|---|---|
| [Engram, sections 2.2–2.4](https://arxiv.org/html/2601.07372v2#S2.SS2) | Equations 1 through 5 specify suffix retrieval, concatenation, the key and value projections, contextual gating and the short causal convolution. |
| [DeepSeek-V4.1-Flash, section 2.4.2](https://arxiv.org/html/2609.19969v1#S2.SS4.SSS2) | Each of two modules has eight heads and 2,048 retrieved dimensions per order for orders 2 to 4. The convolution is omitted. The report describes prefetch using deterministic addresses. |
| [September pilot](#selective-detail-and-engram) | The two address projections used a fixed atom order. Both used serial suffixes. |
| [Proposed extension](metadata-engram-neighborhoods.md#where-the-published-architecture-fits) | Assigning 12, 8 and 4 heads to serial, enclosure and mixed inputs is the supplied example. The two published architectures do not report this allocation. |

The source spans, conditional entropies, alternating sums and sparse
lookup identities are calculations on stated assumptions. The
[comparison of orders](metadata-engram-neighborhoods.md#isolating-the-tokenizer-contribution)
is a design for distinguishing effects. There are no new measurements.

## Recurrent programs and live observations

[Q17](metadata-access-SPEC.md#q17--a-streaming-audiovisual-and-debugger-demonstration)
asks what to build. [Q18](metadata-access-SPEC.md#q18--a-distribution-over-recurrent-programs)
makes the sampled family of programs central. The [source and capture
plan](metadata-live-demonstration.md) and [token and GPT calculations](metadata-streaming-tokenization.md)
are proposed work. They draw on four existing interfaces.

| Source | Existing capability | Remaining distinction |
|---|---|---|
| `Documents/closure-bytecode` at `7ae3b48fecd05831ad77e90f0a1c60f6342e2b08` | `wire.py` lines 139–249, `layout.py` and `tokens.py` lines 17–67 handle canonical records, partial delivery, PC placement and reversible tokens. `interpreter.c` lines 72–170 read a completed program and report openings, terminal observations and guest state. | A timed loader, post-step debugger writes, controller family and shared AV clock still need a host. The new controller opcodes are distinct from the original six guest opcodes. |
| `attn_demo` at `769a3c61412d4297c6de4fff1434fcf6d7e9d9fd` | [Header](../src/data/header.py#L64), [parameter bytes](../src/data/parametric_chirplet_codec.py#L255), [scalar vocabulary](../src/data/chirplet_token_grammar.py#L27) and [corpus publisher](../tools/publish_chirplet_gpt_corpus.py#L53) contain bounded-coordinate fitting, chart metadata, typed digits, ordering and synthesis. | The new direct-media profile needs declared release-local operands, inherited field changes and an inverse over stable ordered slots. |
| `dff_sparsify` at `d7acfe59e9dfadaa74e17dfa4b6880c9efe7aead` | `tools/run_chirplet_engram_gpt.py` lines 37–84 and 112–121 implement corpus reading, document-isolated shifted examples and loss. `src/dnn/modules/chirplet_engram.py` lines 94–142 wrap the causal LM and permit the no-memory case. | The current wrapper sets a 2,050-ID vocabulary. The pilot's source labels, payload ranges and fixed continuation slots in `tools/decode_chirplet_gpt_continuations.py` lines 53–84 depend on that grammar. New roles and legal choices must come from the shared reader. |
| `de-fault-transformer` at `6872a5780c675251dd206a39e678a5f1d2a23a54` | `src/de_fault_transformer/causal_lm.py` lines 140–191 and 215 onward expose vocabulary and embedding configuration. | The proposed plain model can consume the new IDs without a second transformer implementation. No compatibility or speed result is inferred from inspection. |

### Prior ordinary GPT over sparse events

The separate, unversioned `/Users/mdot/Documents/Chirplet-causal-language`
directory contains a useful smaller precedent. `prefix_gpt.py` lines
24–134 present positive or zero gaps, typed amplitudes, level seals and
a prefix reader. Lines 231–305 use a width-32, two-block model, ordinary
shifted targets, separate support and value accounting and legal sampling
with re-encoding of complete generated strings. Its 17 output symbols
include a start symbol. The gap at an immediately present site can
itself be an occurrence. The new joint event can include that placement
in the value choice.

The retained JSON lines give the following **previously recorded**
validation results in bits per symbol, all targets. Both populations
use 2,048 training and 512 validation examples and 320 training steps.
The last two columns replace inputs while keeping the original targets.

| Population | Seed | Both visible | Values hidden | Location digits hidden |
|---|---:|---:|---:|---:|
| Synthetic | 23 | 1.11744 | 1.39824 | 1.43710 |
| Synthetic | 67 | 1.07644 | 1.36198 | 1.36696 |
| Analytic chirped fields | 23 | 1.52877 | 1.54541 | 1.59222 |
| Analytic chirped fields | 67 | 1.51952 | 1.54464 | 1.60802 |

Each full-input row records 12 generated round trips. The analytic fields
were transformed and quantized before modeling. The small precedent
establishes experience with training and sampling a sparse language.
It provides no performance estimate for the new recurrent family, no
measurement of live latency and no proof of arbitrary-prefix stability.

The inspected files have these SHA-256 digests.

| File | Digest |
|---|---|
| `prefix_gpt.py` | `4c4c0242c81181d3d69a5360ab57debd30436291d681b1e11ada77ab75af852b` |
| `gpt-results.jsonl` | `5683d898acc0e72a475dd7f57209469ef73d5229d2c1a7b096ce602711a1db3b` |
| `spectral_fields.py` | `e84f2c90df563f5c45f2b5af856c3a00822754bf47ffa70f012385e644c3ce5d` |
| `spectral-results.jsonl` | `a732274e86e06eef86f98d235a3cd0bdf67a46509ecef691c8858c38daaec331` |

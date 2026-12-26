# Sparse metadata analysis · reading map and open questions

20–21 December 2026. The [transcript](metadata-access-SPEC.md) preserves the
questions. The [main note](metadata-access-relations.md) gives the algorithms
and proofs. The [record](metadata-access-RECORD.md) identifies the reusable
methods in earlier revisions. The [vocabulary note](metadata-vocabulary-gradients.md)
is downstream of the coding problem. This agenda indexes research questions.
It does not replace the [production sequence contract](literal-metadata-coefficient-sequence-revision-plan.md)
or schedule implementation work.

## Where to resume

[ccctok and clodtok](ccctok-clodtok.md) specify the two modules, the protected
cuts and what a smaller output head changes. The [M6 replay](../reports/2026-12-26-ccctok-clodtok.md)
measures how often a single dictionary entry serves both structure and values.

[Constraints for one streaming CCC implementation](metadata-register-execution.md)
works through the archived billion-site example, derives the exact digit
count in registers and states what the reader must keep across a pause.

[CCC qualification](../reports/2026-12-22-ccc-total.md) records the
literal byte pair, the midpoint edits, and the results for omission,
causal order and actual source coverage.

[Q49–50 · Total detokenization](metadata-total-decoding.md)
specifies bounded authority, local unenclosure and literal replay.

[Q48 · Metadata consumers](ccc-tokenizer.md#who-consumes-the-metadata)
traces two valid placements and one impossible gap through the same
next-ID distribution.

[Q47 · Five source octets](metadata-file-tokenizer.md#a-five-byte-llvm-span)
derives the exact CL3 body lengths before dictionary tokenization.

[Q46 · Where does the next value get its address?](metadata-access-SPEC.md#q46--where-does-the-next-value-get-its-address)
connects the dependent questions to the native placement cursor,
dictionary spelling and sampling.

[Q45 · What can be frozen?](ccc-freeze.md) separates typed replay,
whole-document generation and recovery of a generated file.

[Q44 · Follow a value through the reader](metadata-action-factorization.md)
derives an exact intersection of two bitsets for the retied word table.
A known ID needs just its own transition and a remaining-count threshold.

[Q43 · Keep the words and change the tie rule](../reports/2026-12-22-ccc-retie.md)
connects the longest-last recognizer to the native CCC receiver. It
compares the live choices with every completing witness in finite
domains, then checks the same interface on files and separate releases.

[Q42 · Which token paths must a sampler admit?](metadata-canonical-actions.md)
uses the 513 alternate spellings to derive the exact live set. The
[Lean argument](../formal/closure/Canonical.lean) separates the two
inverses, prefix viability and legal closure for a scored suffix writer.

[Q41 · Three tokenizer properties](metadata-access-SPEC.md#q41--three-tokenizer-properties)
asks whether a file survives, which metadata and values disappear before
dictionary spelling, and whether the prefix alone supplies the state used
in prefill. The [physical examples and mixed panel](../reports/2026-12-22-ccc-laws.md)
measure all three on the same path. Start with the two coefficient bytes
and the change to an inherited stack snapshot.

[Q40 · Correctness and coverage](metadata-correctness-coverage.md)
defines the expected spelling, promised view, live alternatives and
independent population for each comparison. The [worked cases](../reports/2026-12-22-ccc-observations.md)
show how a finite chart can exercise every support alternative and
miss every compound in the published vocabulary.

[Q38 · Native inverse and reachability](../reports/2026-12-22-ccc-reachability.md)
tracks the two spellings on physical files, shuffled archive reads,
numerical cuts and the shared serial and enclosing memories. The
[command examples](ccc-tokenizer.md#native-reader-and-writer) start
from an actual MPEG file. The [Lean argument](../formal/closure/Reachability.lean)
covers arbitrary ID cuts and identifies what a next-ID policy must admit.

[Q37 · Replayable prefetch](../reports/2026-12-22-ccc-prefetch.md) compares
double buffering, scheduling a finite forward burst, and sharing one parse
among independent window draws. The [page clocks](../cmux-assets/main/closure-atlas/ccc/prefetch/index.html)
show how advance notice changes readiness at a fixed draw sequence.

[Q36 · Batch supply and critical batch size](../reports/2026-12-22-ccc-throughput.md)
derives the required source bytes per second from a counterfactual compute
budget, a normalized context and measured CCC MinGram yields. It separates
the average rate from the input reserve needed at each batch deadline.

[Q34 · Deletion before allocation](metadata-virtual-insertion.md) connects the
rules of unary logic to a streaming implementation. It follows a literal
LLVM block, an activation, a changed register and a spectral coefficient
through the same local question about support.

Start at [Q25 and CCC](ccc-tokenizer.md). The [actual file and stream
observations](../reports/2026-12-21-ccc.md) and [interactive comparison](../cmux-assets/main/closure-atlas/ccc/index.html)
locate the boundary between support and each replaceable value string.
The two reports supplied on 21 December set separate near-term agendas.

| Work | Keep fixed | Next distinction to isolate |
|---|---|---|
| [Q26 · Pervasive residual MinGram](metadata-pervasive-residual.md) | Parsed source, disclosure and first the dictionary | Among shortest paths, does a causal enclosing key improve held-out prediction over a serial key? Then allow refitting. |
| [Q27 · Learning the enclosure](metadata-induced-enclosures.md) | Physical inverse and learner-visible fit prefix | Which equality classes and record widths can be recovered, at what total cost, and which orders remain unidentifiable? |

[Q28 · Token-in, token-out](metadata-token-policy-replay.md) applies
to both agendas. Preserve the actor's actual sampled decisions and
reader state. Compare beams on the same decoded answer. A new spelling
or learned map must respect those two distinct requirements.

[Q29 · Dictionary actions](metadata-dictionary-actions.md) derives
the exact legal branches, the finite state for minimum count with
longest-last ties and the additional state required by directed scores.
It also gives the probability transport if a byte policy must be held fixed.

[Q30–32 · Execution](metadata-dictionary-actions.md#7-placing-the-same-transition)
follow the same rule through a register, a device table and independent
requests. [The measurements](../reports/2026-12-22-ccc-actions.md) use
queues of 1,024 distinct sources per format and end at ordinary file bytes.

[Q33–35 · Physical arrival and semantic release](metadata-dictionary-actions.md#14-physical-arrival-and-semantic-release)
separate file extents, readiness, canonical support and value decisions.
The [interactive timings](../cmux-assets/main/closure-atlas/ccc/actions/index.html)
show the independent loading, parsing, CL3, dictionary, inverse and Mesh
clocks. The [matched comparisons](../reports/2026-12-22-ccc-actions.md#full-queues-on-matched-inputs)
keep the earlier sources, dictionary and placement fixed.
The [storage argument](metadata-dictionary-actions.md#15-separate-storage-from-action-choice)
shows why a different in-memory ID width leaves the action law alone.
The [paired receiver measurements](../reports/2026-12-22-ccc-actions.md#continuous-tokens-from-a-second-mac)
time each operation on actual incoming bytes before comparing continuous
delivery and reconstruction.

The [first supplied text](metadata-reports/pervasive-residual-mingram.txt)
and [second supplied text](metadata-reports/inducing-enclosures.txt)
are archived in their own words. The analyses state the hypotheses
behind each bound and keep reported measurements separate from local runs.

[Q24](metadata-access-SPEC.md#q24--what-the-serialization-is-for) identifies
the research question. **Which legitimate choices of order and local names
make useful predictions recur?** Begin with the [eight-byte example](metadata-query-evidence.md#a-one-bit-distinction-in-eight-bytes).
It distinguishes preserving a fact, hiding an excluded sibling and reading
only admitted inputs. A [fixed priority on ready facts](metadata-query-evidence.md#a-constructive-rule-for-the-order)
can preserve the order of surviving facts while their placement bytes
change. Then compare [two orders with identical suffix frequencies](metadata-engram-credit.md#what-order-alone-can-do-at-the-same-frequencies)
and [two reversible ways of naming the answer](metadata-engram-credit.md#the-same-zipf-law-can-give-zero-or-positive-credit).
The supervised gradients can differ even with the same source facts,
alphabet, frequency curve and number of decisions.

### Existing implementation and evidence

[CCC](../src/data/ccc.py) applies [one of three string algorithms](../src/data/reference_tokenizers.py)
or the literal identity to completed value sections. The source parser
alone supplies a chart. A future learned parser would have to publish a
frozen declaration on this same interface.

[Q23](metadata-access-SPEC.md#q23--the-byte-contract) sets the current
serialization contract. Start with [the CL3 byte grammar](metadata-file-tokenizer.md)
and [the implemented reversals](../reports/2026-12-21-cl3.md).
[Move the byte boundary](../cmux-assets/main/closure-atlas/cl3/index.html)
to compare staged and whole disclosure, inspect the next live choices
and play the same movie at eleven joint cuts. The
[field composition theorem](../formal/closure/Composition.lean) explains
when a local choice has exactly the meaning of a global language branch.
The [cut theorem](../formal/closure/Cuts.lean) relates a logical disclosure
to a byte prefix and the observations recoverable from it.

Trace the design through [the CL2 counterexamples](../reports/2026-12-21-closure-laws.md),
[normal forms for those witnesses](../reports/2026-12-21-closure-normal-forms.md)
and [the archived CL2 publications](../reports/2026-12-21-closure-bytes.md).
Older notes below explain the derivation. Their token IDs, cost examples,
joint gap/value choices and Morton order are historical.

Start with the [review checklist for canonical streams](metadata-canonicalization-checklist.md)
for [Q21](metadata-access-SPEC.md#q21--one-processing-module) and
[Q22](metadata-access-SPEC.md#q22--canonicalization-given-arrival-order).
It separates literal inverses, legal permutations, whole-buffer omission
and the unique continuation for a given time and resolution history.

The earlier [joint refinement implementation and measurements](../reports/2026-12-21-canonical-frontiers.md)
apply the [historical file grammar](metadata-file-tokenizer-history.md) to image, motion, sound,
program and parameter supports. The [viewer](../cmux-assets/main/closure-atlas/frontiers/index.html)
shows the same film at every complete stage and the Engram keys in both
neighborhoods after an edit.

[Bricken beam policy gradients](metadata-beam-policy-gradient.md) derive
the shared rollout law, conditional information scores, AI feedback,
ragged group loader and the conditions for equal expected training FLOPs.
See [Q19](metadata-access-SPEC.md#q19--bricken-beams-and-rollout-groups).

Start with [receiver equivalence](metadata-access-relations.md#the-receivers-equivalence)
and the [single interpreter](metadata-bidirectional-ocaml.md#one-interpreter).
Trace `41 e0` for a metadata change and `94 3d` for a sparse beam.
Then apply [the same rule to the next exceptional site and its value](metadata-live-demonstration.md#one-sparse-operation-for-both-passes).
The [historical file implementation](metadata-file-tokenizer-history.md) follows these
questions through JPEG, PCM, text, state, programs and audiovisual releases.
The [independent file observations](../reports/2026-12-21-enclosure-files.md)
answer [Q20](metadata-access-SPEC.md#q20--concrete-tokenization). The user
withdrew the December model runs and closed causal scale qualification.
Do not repeat those measurements.

For [Q17](metadata-access-SPEC.md#q17--a-streaming-audiovisual-and-debugger-demonstration)
and [Q18](metadata-access-SPEC.md#q18--a-distribution-over-recurrent-programs),
start with the [implementation order](metadata-live-demonstration.md#implementation-order).
[Two different programs](metadata-live-demonstration.md#two-depths-one-visible-prefix)
agree until the third tick. [One ten-tick show](metadata-live-demonstration.md#a-ten-tick-message)
has two exact messages under different release deadlines. Follow
[a generated digit](metadata-streaming-tokenization.md#what-must-be-stable-under-generation)
from partial decision through canonical replay, then see
[how to distinguish local patterns from recurrence](metadata-streaming-tokenization.md#how-to-tell-whether-the-gpt-used-recurrence).

For [Q16](metadata-access-SPEC.md#q16--serialization-and-enclosure-neighborhoods),
follow [one occurrence into three addresses](metadata-engram-neighborhoods.md#three-ways-to-read-one-committed-event).
The [ragged calculation](metadata-engram-neighborhoods.md#an-exact-ragged-example)
isolates what changing the order can buy a short suffix, including
[a sharp bound at a required coarse cut](metadata-engram-neighborhoods.md#what-if-the-coarse-cut-is-mandatory).
The [additive calculation](metadata-engram-neighborhoods.md#which-unseen-pairs-are-determined)
asks which missing combinations can be reconstructed from other sums
and [what survives hashing](metadata-engram-neighborhoods.md#what-survives-hashing).
Apply the original omission rule to [the memory read itself](metadata-engram-neighborhoods.md#when-could-the-lookup-itself-disappear).

For [Q15](metadata-access-SPEC.md#q15--a-bidirectional-reader-and-writer),
read the [OCaml description](metadata-bidirectional-ocaml.md).
The [beam](metadata-bidirectional-ocaml.md#the-two-byte-beam), [sparse fields](metadata-bidirectional-ocaml.md#sparse-metadata-and-sparse-values-use-the-same-loop)
and [arithmetic program](metadata-bidirectional-ocaml.md#a-bytecode-grammar-with-the-same-interpreter)
all use the same typed interpreter. The examples are pseudocode.

For [Q14](metadata-access-SPEC.md#q14--one-representation-for-selective-detail-and-engram),
start with [one beam down to the bits](metadata-beams-and-engram.md#one-beam-down-to-the-bits).
Follow [the same two bytes in four readers](metadata-beams-and-engram.md#the-same-two-bytes-in-four-readers)
and [two requests through Engram](metadata-beams-and-engram.md#two-overlapping-requests-through-the-same-vocabulary).
The [remaining work](metadata-beams-and-engram.md#what-remains-to-specify-in-the-repositories)
distinguishes an independent reader from the existing conditioning path.

For [Q12 and Q13](metadata-access-SPEC.md#q12--availability-and-levels-of-detail-in-bytecode),
start with [one sequence under two ragged schedules](metadata-streaming-and-bytecode.md#one-sequence-two-partitions).
The same program straddles a small arrival in one place and a large
arrival in another. Compare the [literal cuts](metadata-streaming-and-bytecode.md#what-the-existing-bytes-settle)
with [an executable summary](metadata-streaming-and-bytecode.md#an-executable-transition-before-its-instructions)
and [progressive access to offsets](metadata-streaming-and-bytecode.md#a-level-of-detail-for-metadata-itself).

The starting point for both is [Q11, literal omission](metadata-access-SPEC.md#q11--scope-and-literal-omission).
Specify a receiver, the observation it must recover, and the earliest point
at which that observation is required. Establish the **smallest domain on
which a question actually arises** before pricing a code for its answers.

For example, coefficient records live on a selection of addresses. Changed
metadata fields can live on a selection of those records. Active refinement
stages can live on a selection of the changed fields. A shared rule can make
an entire one of these sets unnecessary to signal. A separate routing mark
may still be needed to reach descendants of a connector with no amplitude.

## Map from questions to results

| User passage | Established in the analysis | Remaining question for a specific codec |
|---|---|---|
| [Q24](metadata-access-SPEC.md#q24--what-the-serialization-is-for) | [Exact evidence](metadata-query-evidence.md) and [address pooling](metadata-engram-credit.md#the-cost-of-merging-two-addresses) connect legitimate views to reuse, loss and gradient alignment. | Which inputs must a beam reader actually touch? Which admissible keys share a conditional law, and which merely share an address? |
| [Q1](metadata-access-SPEC.md#q1--what-should-truncation-remove), [Q5](metadata-access-SPEC.md#q5--how-do-the-different-senses-of-causality-compare) | [Replay and truncation](metadata-access-relations.md#6-what-the-sparse-form-must-preserve) separate a settled coarse answer from a prefix free of premature fine distinctions. | Which observations should be available after each cut, including cuts inside a header or a word? Which facts may an ahead-of-time root share with a later streaming root? |
| [Q2](metadata-access-SPEC.md#q2--what-does-a-missing-relation-mean), [Q11](metadata-access-SPEC.md#q11--scope-and-literal-omission) | [Receiver equivalence](metadata-access-relations.md#1-which-occurrences-can-disappear) and [sparse event grammar](metadata-access-relations.md#2-a-sparse-language-at-both-levels) give conditions for removing occurrences with no placeholder. | Which future observations distinguish two apparently identical current scopes? Which bindings are inherited, expire, or create new choices? |
| [Q3](metadata-access-SPEC.md#q3--what-counts-as-sparse), [Q7](metadata-access-SPEC.md#q7--could-the-relation-itself-fit-in-registers) | [Factored actions and register words](metadata-access-relations.md#8-from-marks-to-linear-actions-and-register-words) separate description length, discovery, contraction, transpose and operand traffic. | Which source geometries admit direct rank/select, interval or factored actions on the original coordinates? What does reconstruction of those operands cost? |
| [Q4](metadata-access-SPEC.md#q4--can-structure-and-values-share-a-causal-presentation) | [Causal conditioning](metadata-access-relations.md#4-enclosures-and-directed-information) prices only the information available by the decision deadline. [Prefix decoding](metadata-access-relations.md#5-an-exact-grammar-for-an-ordinary-causal-lm) constructs a grammar for an ordinary next-token LM. | Does the current value settle its own placement, only its successors, or neither? What state must accompany a restart? |
| [Q6](metadata-access-SPEC.md#q6--what-was-paid-for) | [Exact counts](metadata-access-relations.md#3-exact-counts-and-the-cost-of-omission), [forest counts](metadata-access-relations.md#7-counting-and-selecting-a-live-forest) and [September accounting](metadata-access-RECORD.md#september-accounting) distinguish a rule, its corrections, and their physical spelling. | Which geometry, selection and row-ownership operands can an independent receiver derive without the source? Which fields are observed in their own right? |
| [Q8](metadata-access-SPEC.md#q8--analysis-and-durable-documentation) | Transcript, derivations and evidence have separate locations in version control. | Further analysis can extend the definitions with a stated observer, causal order and units. |
| [Q9](metadata-access-SPEC.md#q9--byte-pair-encoding) | [String substitution and actions](metadata-vocabulary-gradients.md#one-substitution-three-different-effects) distinguish a literal repeated spelling from an inherited operation. | Which admissible adjacent occurrences can be merged without changing promised cuts or requiring unreleased input? |
| [Q10](metadata-access-SPEC.md#q10--what-supervision-does-the-vocabulary-create) | [The vocabulary note](metadata-vocabulary-gradients.md#two-directions-through-the-same-head) derives the contrast rank at the output interface and gives an exact correlation example. | After the grammar is fixed, which legal conditional alternatives require separate predictive contrasts? |
| [Q12](metadata-access-SPEC.md#q12--availability-and-levels-of-detail-in-bytecode) | [One grammar](metadata-streaming-and-bytecode.md#one-grammar-also-suffices) allows an effect or its construction to arrive first. [Nesting of exact views](metadata-streaming-and-bytecode.md#which-cuts-can-coexist) limits which cuts can coexist. | Which register, outlet, trap or layout observations belong at each level? What summaries preserve them economically? |
| [Q13](metadata-access-SPEC.md#q13--ragged-arrivals) | [Ragged arrival sizes](metadata-streaming-and-bytecode.md#how-often-can-a-whole-span-be-seen-at-once) change the opportunity to commit a whole observation. [Joining summaries](metadata-streaming-and-bytecode.md#what-can-be-joined-after-a-release) requires enough retained information. | Which support, scale and header facts are decidable by each actual release deadline? |
| [Q14](metadata-access-SPEC.md#q14--one-representation-for-selective-detail-and-engram) | [Output dependencies and address closure](metadata-beams-and-engram.md#two-closures-precede-emission) separate what influences an answer from how to reach it. [Engram suffixes](metadata-beams-and-engram.md#conditional-memory) can change under omission at fixed logical addresses. | Which baseline and precision rules are recoverable at each cut? Which request facts also need to appear in model context? |
| [Q15](metadata-access-SPEC.md#q15--a-bidirectional-reader-and-writer) | [One interpreter](metadata-bidirectional-ocaml.md#one-interpreter) takes the same continuation in both directions. [The inverse law](metadata-bidirectional-ocaml.md#why-one-program-is-enough) applies to the selected observations. | Which contextual domains can be ranked cheaply? Which publication cuts preserve every fact needed when the current arrival expires? |
| [Q16](metadata-access-SPEC.md#q16--serialization-and-enclosure-neighborhoods) | [Serial and enclosure keys](metadata-engram-neighborhoods.md#causality-and-replay) can use the same prefix with different replay guarantees. [Four conditions](metadata-engram-neighborhoods.md#isolating-the-tokenizer-contribution) isolate the change in usefulness of conventional memory. | Which legal traversal makes a short suffix useful? Which inherited facts still add information? Which mixed interactions survive collisions? |
| [Q17](metadata-access-SPEC.md#q17--a-streaming-audiovisual-and-debugger-demonstration) | [One sparse operation](metadata-live-demonstration.md#one-sparse-operation-for-both-passes) encodes metadata and values. [Prefix stability](metadata-streaming-tokenization.md#what-must-be-stable-under-generation) applies to partial decisions and complete messages. | Which observations are supplied? Which cuts must be byte aligned? What needs a timed load record? |
| [Q18](metadata-access-SPEC.md#q18--a-distribution-over-recurrent-programs) | A [random program family](metadata-live-demonstration.md#a-distribution-over-machines) has an exact full-state memory calculation and a [matched local probability law](metadata-streaming-tokenization.md#the-information-that-a-predictor-can-actually-use). | Which regularities can a finite-context GPT use on unseen programs? How much of the state survives the observation projection? |

## Three distinctions to retain across revisions

1. **Serialization** establishes a causal inverse for the declared observation.
   A decoder-side zero stage can still have an explicit event. Inheritance
   can remove the event altogether.
2. **Tokenization** assigns a spelling and stopping points to the remaining
   events. Fewer positions, fewer bits and cheaper operations are distinct
   outcomes.
3. **Training** concerns the distribution a learner can fit on that alphabet
   with the admitted history. A learned distribution can favor a sparse
   grammar without establishing which omissions are sound.

A complete derivation can answer these questions without writing code or
running an experiment. A hardware performance claim or a trained likelihood
claim would need evidence beyond this analysis.

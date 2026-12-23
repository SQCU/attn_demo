# Which distinctions does CCC preserve, and where did we look?

[Q41 · Physical files, void and causal replay](../reports/2026-12-22-ccc-laws.md)

[Q40](metadata-access-SPEC.md#q40--correctness-and-coverage) · [Lean statements](../formal/closure/Observations.lean) · [Observed cases and limits](../reports/2026-12-22-ccc-observations.md)

**A correct outcome needs an independent expected answer. Coverage needs
an independent set of opportunities to get it wrong.** For example, a
literal-only writer would get the published MinGram answer on every
nonempty value string in the original seven-site atlas. There are 27,648
such strings across its two schedules. None admits a dictionary compound.
That population is useful for answering a different question about
support, omission and disclosure.

## Fix the question before looking at the output

Fix the public environment $\Gamma$ at a receiver. It includes the agreed
grammar and dictionary, the visible prior and the release and disclosure
conventions. The source supplies a declaration. A private fact in that
declaration must be paid for before the receiver can use it. Two sources
can differ there. Freezing a private header by accident can remove the
very distinction under study.

Let $X_\Gamma$ be the declared domain, $x$ a legal observation, $U_q(x)$
the facts required at a particular question or cut, and $Z_q(x)$ what
the consumer has actually received or can derive there. For next-ID
prediction stop immediately **before** the decision. Include observable
framing, placements, stopping, reusable state and any visible positions.
An enclosure key and a serial key can intentionally observe different
projections. State which consumer is being measured.

The independent unit depends on the claim. An original JPEG byte string,
a set of quantized DCT levels, and one restricted group of levels have
different equality relations. So do an LLVM bitstream, an activation
and a register history. If the promise is literal file replay, keep any
original layout or syntax needed for that inverse. If the promise is a
typed view, compare the declared facts including which occurrences exist.

The [physical measurements](../reports/2026-12-22-ccc-laws.md) start from this file inverse.
The following comparisons isolate specific questions about the spelling,
evidence at a cut, and available continuations. They can also be applied
to a finite fragment of the language.

### 1. Was the prescribed thing written?

From the source facts derive the expected trace of questions, answers
and cuts. Compare it with the writer and with a reader started on the
reference spelling. A trace includes bindings that cost no bytes.

| Receiver situation | What is owed |
|---|---|
| A child is outside the requested view | No question about it |
| A required question has no viable answer | No such legal transition |
| Only one answer has a legal continuation | Bind it silently and execute its consequences |
| Several distinguishable answers remain | The specified choice, including any placement needed before a value |
| The source observed a zero | The declared representation of a measured zero |
| A fragment ends at an open choice | Retain the pending question |
| A publication is complete | Its facts and precisely the unread suffix |

This is [the omission rule](metadata-access-relations.md#1-which-occurrences-can-disappear)
and the [reversal law](../formal/closure/Composition.lean). In particular,
a changed one-byte field of unchanged type and extent has an entailed
edit count. Its nonzero XOR can still be due. Clearing a nonzero prior
costs an edit. An absent child and a forced binding can both take zero
bytes and change the next question differently.

Compare **literal canonical words**, including the locations of support,
before interpreting values. Under staged disclosure, public joint
depth and prerequisites govern each support pass. Apply the leaf rule
only inside each announced value interval. For MinGram compare count,
then summed log score, then longest leading piece recursively. With
equal scores and pieces `ab` and `bc` in addition to the atoms, both
`ab | c` and `a | bc` recover `abc` in two IDs. The former is the
MinGram spelling. Equality of information or of length cannot select it.

For longer strings the local certificate for suffix cost is

$$
C(n)=0,\qquad C(i)\le 1+C(i+|w|)\quad\text{for every matching }w.
$$

Require equality along each selected edge, exact expansion and the
declared ordering of all tied competitors. Telescoping along any path
gives a lower bound and the selected path attains it. The score and width
comparisons need the winning suffix at each candidate endpoint. Keep
the arithmetic and summation order explicit. A count proof alone does
not settle an implementation's floating-point ties.

### 2. Was exactly the promised information visible?

The [existing Lean definition](../formal/closure/Stages.lean) is

$$
\mathrm{ExactView}(U,Z)\iff
    \forall x,y,\quad Z(x)=Z(y)\ \Longleftrightarrow\ U(x)=U(y).
$$

A **split** occurs when two identical promised views yield different
evidence. A **merge** occurs when two different promised views yield
the same evidence. Save the actual pair, cut and first differing fact.
For deterministic discrete evidence the corresponding information
quantities are $I(X;Z\mid U,\Gamma)$ and $H(U\mid Z,\Gamma)$. Each
violation has a two-point distribution on which the relevant error is
one bit. A uniform law over a larger population generally gives a
different number. If every sampled outer view is unique, an encoder
that discloses the whole source can appear to have zero split error.

**There is no need for a quadratic comparison matrix.** Choose one
legal representative $r(x)$ per promised view. Require
$U(r(x))=U(x)$ and identical representatives for identical views. Then

$$
\mathrm{ExactView}(U,Z)\iff
\begin{cases}
Z(x)=Z(r(x)) & \text{for every }x,\\
Z(r(x))=Z(r(y))\Rightarrow U(x)=U(y)&\text{for every }x,y.
\end{cases}
$$

The first comparison detects splits. A reverse map from exact
representative evidence to its view detects merges. A member and its
representative, or two representatives, are sufficient witnesses.
This uses one pass over the observed members and two maps. For a finite
sample it says exactly what happened on that sample. The
[proof](../formal/closure/Observations.lean) applies to any domain with
such representatives. Its `at_cut` theorem uses [`cut_iff`](../formal/closure/Cuts.lean)
to move the comparison to the facts bound by a live dialogue. The
`Emits` premise remains an obligation for concrete output.

At a genuine level cut ask for a literal prefix. For a non-prefix beam
compare $P_q E_\Gamma(x)$ to $E_{\Gamma_q}(R_q x)$ with the projected
prior. The [two interior sites](metadata-query-evidence.md#a-one-bit-distinction-in-eight-bytes)
show why a gap can require rewriting even after an excluded value is
removed. Reaching a different release schedule can change an optimal
spelling. Future releases must preserve already committed publications
under the schedule actually used. Repartitioning transport fragments
alone must leave all commitments intact.

### 3. Could an autoregressive reader make exactly the right choices?

For a fixed reference spelling $T$ define

$$
B(p)=\{a:\exists x\in X_\Gamma,\ pa\preceq T(x)\},\qquad
F(p)=[\exists x\in X_\Gamma,\ T(x)=p].
$$

At each reference prefix, compare the offered set with $B(p)$ in **both**
directions. Count omitted legal IDs, offered IDs with no completion,
early stops and missing stops separately. Include the empty prefix,
terminal prefixes and states with no observed row. A missing row
contributes to uncovered cases. An observed row with no children can
be a valid terminal. Stopping is a predicate here, with no extra token.

[`paths_iff` and `terminals_iff`](../formal/closure/Observations.lean)
show why all reference prefixes suffice for a nonempty language and a
machine whose state is determined by the committed history. Every legal
path is followed by induction. A first spurious transition must depart
from a reference prefix, where it is observable. Stop agreement then
identifies the terminal language exactly. Suspension and resumption must
actually preserve the same state. The theorem gives no probability of a
good sample and no guarantee of almost-sure termination on an infinite
language.

A corpus $S\subseteq X_\Gamma$ supplies $B_S(p)\subseteq B(p)$.
A witnessed continuation that cannot be taken demonstrates a defect.
An ID absent from the corpus can still be legal. Even complete equality
of the two **encoder images** does not measure the actions offered by
a suspended decoder. For compound pieces the spelling can impose
additional obligations beyond the expanded byte cursor. See
[the action derivation](metadata-dictionary-actions.md#1-what-crosses-the-interface).

## Coverage has a denominator for each claim

For each source declaration, schedule and rule, determine the
opportunities $D$ from the independent description. Record the cases
$M\subseteq D$ where both sides of the comparison were available and
the disagreements $E\subseteq M$. Report $|M|/|D|$ and the actual
failures with denominator $|M|$. If $D$ is empty the rule had no
opportunity. If $D$ is nonempty and $M$ is empty, coverage is zero
and correctness is unknown. Keep unsuccessful parses in the source
population. Their internal section counts can be unknown.

In a finite chart count both the control distinctions and the value
distinctions at fixed control. Hold the outer view fixed and change
future support, then change future values at fixed support. Do the
corresponding edits inside the view. A changed placement and a changed
value have different expected effects on the control projection.
Single-site interventions explain *which* distinction failed. The two
maps above still matter because collisions can involve several sites.

Count source families, declarations, independent inputs, repeated
presentations, visited choices and competing spellings separately.
A million resamplings of the same file can increase occurrence counts
without adding one possible counterexample. Sampled sources give evidence
about that population. An unrestricted assertion needs a general argument
covering the actual source adapter and machine.

The [worked measurement](../reports/2026-12-22-ccc-observations.md)
retains all three denominators. Any later efficiency measurement can
refer to these facts only where the same implementation, route, public
conventions, vocabulary and source population were actually observed.

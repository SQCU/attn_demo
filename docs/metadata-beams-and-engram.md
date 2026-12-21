# Selective detail across images, audio, motion and bytecode

For the current implementation see [the shared traversal](metadata-file-tokenizer.md)
and [measurements of projected fields and programs](../reports/2026-12-21-canonical-frontiers.md).
The earlier implementation references here describe the work through `f5266903`.

[Q14 in the transcript](metadata-access-SPEC.md#q14--one-representation-for-selective-detail-and-engram) · [Earlier methods and measurements](metadata-access-RECORD.md#selective-detail-and-engram) · [Research map](metadata-access-AGENDA.md)

**The missing operation is to turn a request for detail into a description
that another machine can read without the source.** The reader should know
the coarse answer, which interior questions are open, how to place the next
answer, and what it may skip. The same fine IDs can drive generation and a
separate projection for Engram. This is an analytical proposal.

Here **beam** means the requested refinements together with everything
needed to interpret them, over a minimally described whole. There may be
several disjoint tips. The [Bricken connection](metadata-access-relations.md#1-which-occurrences-can-disappear)
is the inheritance rule. A fact established outside an enclosure can
govern its entire interior without an occurrence at each inner site.

For the concrete mechanism, see [a digit that is also an address](#when-the-parameter-digit-is-already-the-address),
[two bytes shared by four readers](#the-same-two-bytes-in-four-readers)
and [the two resulting Engram contexts](#two-overlapping-requests-through-the-same-vocabulary).
The [remaining work by owner](#what-remains-to-specify-in-the-repositories)
separates those proposals from existing functionality.

## What is already shared

| Existing work | Reusable operation | Remaining distinction |
|---|---|---|
| [Product refinement](../src/data/product_refinement.py#L31) and [selection](literal-metadata-coefficient-sequence-revision-plan.md#single-causal-product-refinement-reduction) | Name present children, close requests over ancestors, charge shared ancestors once and gather in causal order. | A selected conditioning layout still has a complete decoder target. It does not specify what an independent reader may infer about omitted details. |
| [Earlier sparse routes](metadata-access-RECORD.md#3-give-a-local-instruction-its-address-through-inheritance) and [current geometry](literal-metadata-coefficient-sequence-revision-plan.md#geometry-header) | Derive addresses from a frontier, send exceptions, place rows by exact intervals. | An upfront map of all exceptions can disclose fine support before a coarse cut. A progressive reader needs a deadline for each placement fact. |
| [Typed chirplet vocabulary](../src/data/chirplet_token_grammar.py#L33) and [GPT corpus](../tools/publish_chirplet_gpt_corpus.py#L76) | The same finite grammar already carries still, audio and motion atom fields into a causal LM. | The corpus orders atoms by an amplitude and volume score. A high score implies neither ancestry nor a request for a particular region. |
| [Guest programs](metadata-streaming-and-bytecode.md#what-the-existing-bytes-settle) | A queue supplies the instruction address. An opening changes which ports can be filled next. | A program prefix can be structurally exact while its return is still unknown. Executable coarse views require a justified summary. |

The production image source uses Haar. The [finite product](../src/data/finite_product_chirplet.py#L21)
can combine temporal chirp-modulated Fourier axes with spatial Haar axes.
The [parametric atom study](../src/data/parametric_chirplet_codec.py#L88)
uses chirplets on all support axes. These can share an address and event
algebra while retaining their declared mathematical meanings. An
all-chirplet experiment would still have to assign the fitted atoms to
stable enclosures and say how the coarse description is refined.

## Two closures precede emission

### Which coefficients can affect the answer?

A request may name coefficient cells directly. A request for pixels,
waveform samples, or observable machine behavior is different. First
trace the answer back through the synthesis or execution rule. Then
add the prerequisites for representing that answer.

Let $S$ synthesize from fixed coefficients $c$, and $Q$ select an output
observation. For linear $S,Q$, if each coefficient can vary independently,
the exact set of potentially relevant scalar positions is

$$
D_Q=\{j: Q S e_j\ne 0\}.
$$

Omitting any other coordinate leaves the answer unchanged. Necessity
follows by varying a single relevant coordinate and holding the rest
fixed. With constrained coefficients the corresponding condition is
$QS\Delta c=0$ for every admissible difference invisible to the reader.
For an approximate answer with residual bounds $|\Delta c_j|\le b_j$,

$$
\|QS\Delta c\|\le\sum_j b_j\|QS e_j\|.
$$

This bound can license an omission when exact support would be too
large. It does not select the cheapest set. Neither formula requires
materializing a synthesis matrix. Propagate intervals, filter supports
or analytic envelope bounds through the declared functional. With
variable atom locations, widths or phase, account for changes to those
parameters too. A column with fixed parameters covers only amplitude
changes.

Two promises are easily confused. Let $P_D$ retain the refined
coordinates, and let $Q_{\rm out}$ select output outside the requested
region. For arbitrary independent coefficient changes,

| Promise | Required identity |
|---|---|
| The requested output matches full refinement | $QS(I-P_D)=0$ |
| Refinement leaves the outside presentation exactly as it was | $Q_{\rm out}SP_D=0$ |

A coefficient beam guarantees neither identity by its address alone.
For example, a Haar contrast can change two siblings in opposite
directions. It can be necessary for the left answer while changing the
right one. If only the left sample may change, an allowed *combination*
of corrections must cancel on the right, or the request is infeasible
under the chosen constraints.

| Request | How the source establishes the relevant set |
|---|---|
| Image | Resolve a dyadic coefficient cell directly, or trace the requested pixels through the synthesis filters and boundary rules. [Progressive JPEG, Annex G](https://www.w3.org/Graphics/JPEG/itu-t81.pdf#page=123) illustrates frequency and precision progression. [JPEG 2000 region coding, section 3](https://www.autex.spb.ru/download/wavelet/jpeg2000/jpeg2000_askelof.pdf#page=5) gives the closer example of tracing output dependencies. |
| Audio | For spectral detail, fix time and signed-frequency coordinates plus any window and chirp operands. For waveform detail include the [overlapping synthesis windows](../src/data/audio_chirplet_synthesis.py#L382). An [inverse STFT](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ShortTimeFFT.html) adds shifted, windowed inverse transforms. A time interval can depend on many bins and on windows centered elsewhere. |
| Image motion | A tracked region can give a different spatial set at each release. Pull it back through temporal and spatial support, then union shared prerequisites. A three-axis simultaneous binary split has eight children. A stage with only two active axes has four. |
| Guest bytecode | Work backward from the selected return, output ports, branch decisions or effects. Preserve ordered operands and state dependencies. A summary is valid only for the promised observations. A first-class address, alias, trap or external write can make internal structure observable. |

The [audio configuration](../configs/data/sources/audio_chirplet_ghost_in_shell.json#L14)
gives a useful concrete case. The largest window is 4,096 samples.
The [common time quantum](../src/data/audio_chirplet_analysis.py#L263)
is the gcd of the lengths and hops, 128 samples. The declared time
extent per root is therefore 32. The [two-axis schedule](../src/data/audio_chirplet_analysis.py#L1505)
has extents $(32,4096)$ and one temporal axis. Its [synchronized digits](../src/data/product_refinement.py#L1071)
give five four-way stages followed by seven binary frequency stages.
This counts admissible digit tuples. Present children can be fewer.
The [time coordinate](../src/data/audio_chirplet_frame.py#L142) is based
on when a window ends. A window, an arrival and a refinement stage
measure different things.

### When can a whole group of chirplets be skipped?

Consider the [Gaussian envelope used in the parametric study](../src/data/parametric_chirplet_codec.py#L99).
Let $\mu_j$ be an atom center, $A_j$ the inverse-scale and shear map,
and $\Delta a_j$ the complex amplitude change in one output lane.
For a requested set of sample points $W$, define

$$
d_j(W)=\inf_{s\in W}\|A_j(s-\mu_j)\|_2 .
$$

With geometry and phase fixed, taking real parts cannot increase
magnitude. The oscillatory factor has unit magnitude. If a node $v$
bounds a group of atoms with
$M_v\ge\sum_{j\in v}|\Delta a_j|$ and
$d_v\le\min_{j\in v}d_j(W)$, $d_v\ge0$, then

$$
\sup_{s\in W}|\Delta x_v(s)|
\le\sum_{j\in v}|\Delta a_j|e^{-d_j(W)^2/2}
\le M_v e^{-d_v^2/2}.
$$

One way to obtain $d_v$ is to enclose the centers in a box $C_v$ and
multiply the distance from $W$ to that box by a common nonnegative lower
bound on the smallest singular value of the $A_j$. These bounds can be
loose but are safe. At $d_v=4$ and $M_v=0.8$, the entire group changes
the requested samples by at most $0.8 e^{-8}<0.000269$ in that lane.

An encoder with such summaries can skip the whole group against a
budget of 0.0003 for this contribution. Sum bounds over disjoint skipped
groups to respect a global tolerance. Charge the work of constructing
the summaries. If the receiver must independently derive the route, it
needs shared bounds or equivalent operands. Otherwise convey the route.
The maximum of individual amplitude magnitudes alone cannot certify
the sum, since many small contributions can align.

This is why center containment alone cannot confer exact waveform or
image locality on a Gaussian atom. It is also a way to give a useful
approximate guarantee without generating a dense coefficient-to-sample
mask. Allowing geometry or phase changes requires a bound on both the
old and new atoms or a tighter bound on their difference.

### What does the decoder need to reach those coefficients?

Let $G$ supply the ordered present children, $M$ the mandatory floor,
and $D$ the direct requests. In a tree let $\downarrow$ include each
node and all its ancestors. The smallest admissible route is

$$
B(D)=\downarrow(M\cup D).
$$

For general effects, close under all declared prerequisites, including
cross-links. A program with a shared value needs a binding and references
if duplicating the producer would change the answer. Containment alone
does not encode these extra edges.

One existing [subtree reduction](../src/data/product_refinement.py#L176)
already does two jobs. For a local mark $a_v$ it computes

$$
A_v=\max\left(a_v,\max_{u\text{ child of }v} A_u\right).
$$

With Boolean membership in $M\cup D$ this gives the route. With local
log significance it gives the [critical epsilon field](../src/data/basis_refinement_graph.py#L88).
Thresholding that maximum is equivalent to asking whether any descendant
meets the threshold. The earliest proposal rank has the analogous
minimum law. Disjoint subtrees reduce in parallel. A linear sequence
is needed for the message, independent of the order of these reductions.

For a few tips on an indexed tree the [requested-path operation](../src/data/product_refinement.py#L830)
walks actual parents with scratch proportional to the sum of requested
path lengths before coalescing. With known path digits one can instead
merge their sorted prefixes. For distinct lexicographically sorted paths
$p_1,\ldots,p_k$ in a single root, the route size including the root is

$$
1+\sum_{i=1}^{k}(|p_i|-\operatorname{lcp}(p_{i-1},p_i)),
\qquad p_0=\varnothing .
$$

Here $\operatorname{lcp}$ counts shared **stages**. All paths sharing
a prefix are consecutive, so exactly the common prefix with the previous
path has already been charged. Include extra mandatory paths when needed.
This counts route nodes. It gives no bound on the cost of discovering
the tips or of acquiring all source samples needed to evaluate them.

**How far the production selector already goes.** Suppose the requested
tips each own at least one eligible row. Give positive proposal mass to
one such row per tip and zero elsewhere. If the scalar row budget covers
the sum of indivisible node costs on $B(D)$, every proposal prefix costs
at most that sum. All tips fit regardless of proposal order. This is a
special case of the [existing PDF and budget rule](literal-metadata-coefficient-sequence.sml#L807).
Below that budget the rule admits an affordable prefix and need not
satisfy the request. A route-only tip with no row requires a structural
description. A compact way of specifying a PDF also needs an evaluator
that can consume it without expanding the domain.

**The missing degree of freedom is precision.** Let $b_v$ be the
baseline precision of a value, and $p_v\ge b_v$ its requested precision.
Separate the route fact $v\in B(D)$ from the ordered value refinements
$b_v<i\le p_v$. A parent may be required for placement while $p_v=b_v$.
Where a child residual actually uses a parent digit, include that digit
as an explicit prerequisite. Metadata fields, including a local change
of quantizer, can have the same dependency on a scope and earlier digits.
The existing row budget charges owned rows. It says nothing about how
many extra bits to spend on one row.

A progressively refined digit needs a consistent restriction map.
For an eight-bit scalar $q$, keeping its top $p$ bits gives
$q_p=\lfloor q/2^{8-p}\rfloor$. Removing the last $p-r$ bits returns
$q_r$. Separately rounding a float onto $2^p-1$ and $2^r-1$ intervals
has no such general guarantee. For example, 0.06 rounds to 15 at eight
bits and to 1 at four bits, while the top four bits of 15 are 0.
The [existing quantizer](../src/data/parametric_chirplet_codec.py#L115)
and its optional residual stage need an explicit reconstruction
convention for every promised cut.

### When the parameter digit is already the address

One possible attachment of the fitted atoms to this hierarchy uses
their own nested parameter digits. Fix the chart, a root, the ordered
fields used for placement and a stable way of naming a record in its
parent. For a normalized eight-bit coordinate $q$ the prefix at depth
$d$ is $u_d=\lfloor q/2^{8-d}\rfloor$. The next bit $b$ gives

$$
u_{d+1}=2u_d+b.
$$

Use the tuple of next bits of the active fields as the child digit.
The emitted digit simultaneously narrows the parameter interval and
selects the next enclosure. If the request already fixed that child,
the corresponding parameter bits need no second occurrence. In the
other direction, once the bits arrive the child address is forced.
Thus a pair of independent-looking metadata and value fields can
represent one choice.

Spatial center digits could locate an image atom. For an audio atom
the time-center and frequency parameters could locate a cell. That
second construction explicitly declares a parameter grid, separate
from the one-dimensional sampled waveform and from the production
window lattice. For motion retain time where the declared schedule
refines it. A chirped ridge can cross many cells. Its ownership address
and its influence on output samples answer different questions.

Three qualifications matter. The chart and root must be known before
using the digits. Several atoms can share the same prefix, so a count,
relative ordinal or other binding is still needed wherever identity
affects continuation. Finally, freeze committed prefixes under later
fitting or explicitly transmit a revision. Sorting each new fit by
amplitude cannot in general preserve that identity. If the placement
digits have not yet arrived, a receiver can defer placement or require
a route mark. It cannot deduce them from future low bits.

## One beam down to the bits

Assume three complete four-way stages with child digit $2a+b$, where
$a,b$ are the next two axis bits, most significant first. The public
task asks for exactly two siblings at depth three in one root. It fixes
the baseline and the refinable field. The actual paths are `210` and
`213`. The addresses on this illustrative $8\times8$ grid are $(4,2)$
and $(5,3)$. Read the axes as $(y,x)$ or as (time, signed-frequency
index). This example assumes both paths exist. In a ragged domain the
source's present edges determine admissibility and original digits.

| Stage | New route facts | Effect |
|---|---|---|
| 0 | Baseline at root | Entire domain has a coarse interpretation |
| 1 | `2` | Only this quarter can require further detail |
| 2 | `21` | The two requested tips have this parent |
| 3 | `210` and `213` | Bind the two refinements in their declared order |

There are $1+4+16+64=85$ possible nodes. The two paths need five
including the root, with two fine values. The other 80 need no local
occurrence. This count assumes a shared baseline and a single compulsory
root. General containers may own values that also need refinement.

If the requester supplies the paths to both parties, the route is
entailed. Otherwise there are $16\binom42=96$ possible sibling pairs.
A fixed-width route needs seven bits. Under a uniform choice its entropy
is $\log_2 96$. With arbitrary pairs of depth-three tips the corresponding
count is $\binom{64}{2}=2016$, requiring eleven fixed-width bits.
Changing the family of legal requests changes what has to be distinguished.

Suppose the shared baseline supplies high nibble `A` for the field in
question. A coarse bin can be displayed by an agreed representative.
The low nibbles of the two requested values are `3` and `D`. Rank the
child pairs lexicographically from zero, so $(0,3)$ has rank 2. Here is
one **proposed** two-byte refinement, conditional on the shared facts.

```text
2      1      pair rank   pad       low at 210    low at 213
10     01     010         0         0011          1101
            94 hex                          3d hex
```

At zero extra bytes the baseline remains. At one byte the reader knows
both locations and still awaits both low nibbles. At two bytes it has
`A3` and `AD`. With a shared request only `3d` is necessary. The pad is
one alignment bit. No token stands in for an unrequested coefficient.
The shape constraint, baseline, request if separately sent, and any
framing or version choices belong in a full accounting. This is an
example of a suffix, independent of the number of events in an arrival.

This particular first byte **discloses the full route at once**. If the
first cut must disclose only the chosen quarter, stop after the first two
bits, or independently frame the quarter. Coarse values on the display
cannot make already disclosed support secret. For a shared request $Q$
and context $C$, distinguish the ideal costs of route $B$ and refinements $R$,

$$
H(B,R\mid Q,C)=H(B\mid Q,C)+H(R\mid B,Q,C).
$$

A deterministic request can make the first term vanish. Where the sender
chooses which details are worth sending from private observations, even
a known spatial query need not determine $B$. A value can settle part
of the route. In that order charge the value first and only the remaining
conditional route uncertainty.

### The same two bytes in four readers

There is a stronger claim here than a common file header. The same
address reader can take `94 3d` and produce exactly the same ordered
bindings in four settings. Fix the common schedule and field precision
above. The source supplies the following meanings.

| Enclosing context already known | What the two refinements bind |
|---|---|
| Image, two spatial axes | One field of the two selected coefficient cells. Other orientations and channels keep their own bindings. |
| Audio, time and signed-frequency axes | One field at each of two occupied spectral cells in a known window and rate context. |
| Motion, temporal path already specified | Two spatial fields at that temporal choice. A free temporal digit would require the corresponding larger child alphabet. |
| Ordered binary program, six port choices already licensed | Take two binary choices per digit. `210` becomes `100100` and `213` becomes `100111`, with 0 left and 1 right. These addresses select two enclosed operands. |

For the program let each addressed region be a known difference of
constants $(k+5)-k$. Its return is already 5. Supply the remaining
bits of the positive immediate $k$ at the two selected sites. The
reader learns $(168,163)$ and $(178,173)$ respectively. The additions
fit the guest's signed immediate range. Both differences still return
5. Neither occurrence of $k+5$ needs another code. This is an
[effect-preserving expansion](metadata-streaming-and-bytecode.md#an-executable-transition-before-its-instructions)
with real internal information. A reader observing the leaf values
distinguishes these expansions. A reader observing only the two returns
does not.

Grouping two port choices here is licensed by the known tree. If the
first operation determines whether a second port even exists, the
reader must open that operation first. Emit any unknown shapes and
contracts, or keep the program partial. The example is a proposed
refinement of known context. The existing guest interpreter and
coefficient readers do not accept `94 3d` by themselves.

## One shared operation

The [OCaml pseudocode](metadata-bidirectional-ocaml.md) gives the
bidirectional interpreter and [walks this example in both directions](metadata-bidirectional-ocaml.md#walk-both-directions).

The common work is to interpret a choice in an inherited environment.
A source declares the geometry or ports, availability, address order,
type and range of each field, how to derive any forced fields, and
the observation available at a cut. These are the operands that vary.
The following operations should have one owner across sources.

1. **Resolve demand.** Start with the agreed baseline. Take the closure
   of the requested observations, including the precision prerequisites.
   Keep one shared copy of every dependency. Preserve the source's
   original row, digit or port identity even when a sibling disappears.
2. **Enumerate actual choices.** At the current frontier, advance over
   implied intervals, apply inherited bindings and derive all forced
   consequences. Use the declared availability order and canonical
   linear extension. No step requires a dense mask of possible leaves.
3. **Read or write one distinction.** Both directions use the same
   ordered legal alternatives. The writer chooses a rank. The reader
   takes that rank to the same alternative. A binding can name a value,
   grant a child, or do both. A singleton costs no occurrence. Each forced
   step must make progress toward a finite frontier or a new input.
4. **Commit and resume.** Separate a branch outside this request, a
   reported numerical zero, a fully supplied answer and an outstanding
   obligation. Supply a count or seal when completion is ambiguous.
   A seal closes its declared scope. A later request may refine an old
   cell only under a contract that permits that extension.

The inverse follows by induction. Equal initial environments give the
same forced consequences and the same next choice set. A common rank
gives equal updated environments. This also identifies a missing
metadata operand precisely. If two source histories have the same
public prefix but disagree on the next legal set, supply the
disambiguating fact, postpone the decision or use a shared larger
alphabet that includes the distinction. No prediction can repair an
ambiguous inverse.

### Can independently requested beams be joined?

Fix one underlying fine description and shared definitions. Represent an
answer by its committed facts on a dependency-closed set $I$. If omitted
facts remain refinable, restriction $R_I$ and compatible union obey

$$
R_I R_J x=R_{I\cap J}x,\qquad
R_I x\ \cup\ R_J x=R_{I\cup J}x .
$$

Intersection keeps facts visible in both views. Union takes the common
baseline once and the more precise consistent value at a shared site.
These equalities concern **facts**, before rendering defaults or
repacking bytes. Independently fitting atoms, asserting a permanent
zero outside a beam, or changing a shared codebook can defeat the
premise. An adaptive refinement learned later can append to an old
prefix without retroactively turning it into a depth-major stream.

A high-streaming sender can use prior codes and its next ragged arrival.
A larger release may expose the whole region. Either can apply this
operation as soon as the selected answer and its routing facts are
decidable. One arrival can contain several beam updates or no update.
A new reader can pick arbitrary beams from an indexed description.
Only a nested chain of [exact views](metadata-streaming-and-bytecode.md#which-cuts-can-coexist)
can be obtained by literal tail cuts of a single linear stream. Two
independently selectable sibling regions already violate that chain.

For a concrete live rule, fix a description and its prerequisite order.
Let $J$ be the desired closed set of facts and $A_t$ the facts decidable
from the committed codes and new observations by release $t$. Include
the facts needed to interpret framing, scope and placement. The largest
currently justified part of $J$ is

$$
I_t=\{v\in J:\downarrow v\subseteq A_t\}.
$$

Every predecessor of an included fact satisfies the same condition.
Conversely every admissible closed subset of $J\cap A_t$ is contained
in $I_t$. If the same request persists and prior facts remain replayable,
only $I_t\setminus I_{t-1}$ is new. Some of this difference can itself
be forced. A fixed byte order may further require waiting for an earlier
slot, or explicitly naming which ready slot came next. This rule makes
no assumption about the [number of events in a release](metadata-streaming-and-bytecode.md#one-sequence-two-partitions).

## What Engram actually receives

### Serialization

Fix an exact inverse for the **chosen description**, which may itself
be lossy relative to the original signal. A decoder must place a
refinement after the same prior facts as the encoder. A private request
or codebook version that influences parsing must be signaled or already
shared. A mask known only to the encoder is information.

### Tokenization

One possible spelling of `94 3d` has five decisions. Two child choices
each have four alternatives, the pair has six, and the two low digits
each have sixteen. The fixed alignment bit has no prediction target.
With a public request only the last two decisions remain. The choice
count, bit count and number of attention positions can all differ.

An inherited high digit need not take another model position. For example,
let the scalar be a real amplitude in the [pilot grammar](../src/data/chirplet_token_grammar.py#L27),
kind $k=6$. From the known high nibble and incoming low digit the
tokenizer can form the full ID $256k+q$. At generation time the reader
already knows which 16 full labels are legal and can recover the wire
nibble from the sampled label. A prefix-dependent legal set is compatible
with an ordinary next-token head.

| Wire digit | Recovered eight-bit $q$ | Fine ID | [Address symbol](../src/data/chirplet_token_grammar.py#L67) at $r=4$ |
|---|---:|---:|---:|
| `3` | 163 | 1699 | 346 |
| `D` | 173 | 1709 | 346 |

Here $P_r(256k+q)=256+(k-1)2^{8-r}+\lfloor q/2^r\rfloor$.
The two fine IDs are existing labels. The new route choices need a
disjoint, invertible spelling in the combined language. The old 2,050
IDs alone do not define that extension. A typed token can use what
the **preceding** state already implies. It cannot borrow an unreceived
field to complete its own ID.

The production [patch convention](../src/data/coefficient_patches.py#L27)
groups live rows by document, projection family, root, stage and complete
ordinal block. A hole in an eight-location projection does not force a
GPT placeholder. Conversely, predicting a packed patch autoregressively
requires a joint symbol or a conditional factorization of the choices
inside. If a patch embedding includes a future member, it cannot be used
to predict that member.

### Conditional memory

In [DeepSeek Engram, sections 2.2–2.3](https://arxiv.org/html/2601.07372v2#S2.SS2),
a deterministic token projection precedes suffix lookup. Retrieved
vectors are gated using the hidden state. For fine input IDs $t_i$,
the pilot's memory key before hashing is

$$
g_{i,n}=(P(t_{i-n+1}),\ldots,P(t_i)),\qquad n\in\{2,3\}.
$$

Keep the fine ID for reconstruction, input embedding and the next-ID
target. Lookup at $i$ uses the already consumed $t_i$ when predicting
$t_{i+1}$. An omitted site has no suffix position. If the
tokenizer emits only a local digit with no kind, a fixed ID projection
cannot recover its kind from parser state. Give the ID its type during
tokenization if that distinction should survive in the key.

**Omission changes neighbors.** Suppose a detailed description contains
$A,X,B,C,D$ and a restricted one contains $A,B,C,D$, retaining the same
IDs on the common events. At $B$ the bigrams are $(P(X),P(B))$ and
$(P(A),P(B))$. Keeping them equal for arbitrary deletions forces
$P(X)=P(A)$ for every such interchangeable predecessor. A projection
that collapses all those distinctions can lose most of its utility.

For one contiguous deletion, at most the next $n-1$ surviving suffixes
of order $n$ change, provided the surviving IDs and document boundaries
stay fixed. At $D$ both trigrams are again $(P(B),P(C),P(D))$. The
bound does not extend to hidden states, the contextual gate, or a
tokenizer that changes subsequent IDs. Equal projected symbols also
need not give equal table rows when their preceding symbols differ.

Thus the natural promise is **equal facts at equal logical addresses**.
Hash the suffix of the stream that was actually supplied. If ancestry
should be visible in a short suffix, expose it through the order or a
causally typed label and account for that decision. An invisible parser
stack is unavailable to a plain LM. Reading the parent's memory address
in place of the preceding token's would change the lookup rule.

The [two neighborhoods](metadata-engram-neighborhoods.md) can coexist.
Keep ordinary heads on the actual suffix. Its sensitivity to order can
make a distant correlation locally accessible. Other heads can read
selected bindings from the decoder. The [comparison below](#two-overlapping-requests-through-the-same-vocabulary)
supplies the two different suffixes for [one common enclosure key](metadata-engram-neighborhoods.md#three-ways-to-read-one-committed-event).

### Two overlapping requests through the same vocabulary

Here is one complete paper example of the extension for this **fixed
sibling-pair grammar**. Retain the pilot IDs and add 2050–2053 for
child digits and 2054–2059 for pair ranks. Give these ten new tokens
their own distinct address symbols 370–379 in the same order. The public
contract fixes the baseline, high nibble, field and arity. The two bytes
in each row are the refinement only.

| Observation | First request | Second request |
|---|---|---|
| Requested cells | `210`, `213` | `211`, `213` |
| Choices | 2, 1, pair rank 2, 3, 13 | 2, 1, pair rank 4, 7, 13 |
| Bytes | `94 3d` | `98 7d` |
| Facts after byte 1 | Paths `210`, `213` open | Paths `211`, `213` open |
| Facts after byte 2 | `210=A3`, `213=AD` | `211=A7`, `213=AD` |
| Fine IDs | 2052, 2051, 2056, 1699, 1709 | 2052, 2051, 2058, 1703, 1709 |
| Projected IDs | 372, 371, 376, 346, 346 | 372, 371, 378, 346, 346 |
| Bigram ending at `213` | 346, 346 | 346, 346 |
| Trigram ending at `213` | 376, 346, 346 | 378, 346, 346 |

The common cell has the same address, fine ID and projected bigram.
Its trigrams differ before hashing. The earlier choice of siblings is
still in range. Putting the two beams together gives one copy each of
`210=A3`, `211=A7` and `213=AD` under the shared prefix `21`. Restrict
to either pair and the indicated choices and bytes return. The union
itself needs a three-tip grammar or a sequence of scoped updates.
Concatenating two pair bodies cannot declare a three-tip scope.

If both requests are supplied to the reader before decoding, the first
three choices in each row disappear. Only the two fine value IDs
remain. The trigram at the second value then reaches into the preceding
context or a document-start sentinel. The query may still be available
to the reader while being invisible to the LM. To have the LM condition
on it, make its relevant distinctions visible in the model input and
charge that presentation.

For example, fix the underlying three values from the table and choose
one of the two requests uniformly. With the same preceding context $C$
and no route tokens, the first low digit is 3 or 7. Knowledge of the
request $Q$ determines which. For the reply $R$ the ideal difference is

$$
H(R\mid C)-H(R\mid C,Q)=I(R;Q\mid C)=1\ {\rm bit}.
$$

This is information about which answer was requested. The two projected
value sequences are identical. A request in a visible prompt can supply
the bit once. Its omission from the reply does not require its omission
from the conversation.

### What the earlier gradient question still asks

The [September pilot](metadata-access-RECORD.md#selective-detail-and-engram)
held the 2,050 fine labels fixed. Mapping to 370 address symbols improved
held-out payload loss in that comparison. The route events, selectively
absent fields, bytecode and mixed text contexts here were outside that
measurement.

Fine IDs need an unambiguous interpretation at the decoder. Address
symbols can be deliberately shared across types, and different suffixes
can also collide after hashing. Those are three different equivalence
relations. A shared table with disjoint projected alphabets does not
by itself give text and signal tokens intentionally shared keys.

For one memory row $j$, sum the gradients of its retrieved occurrences
separately by source group $a$, giving $g_j^a$. Their combined squared
norm is

$$
\left\|\sum_a g_j^a\right\|^2
=\sum_a\|g_j^a\|^2+
2\sum_{a<b}\langle g_j^a,g_j^b\rangle .
$$

A common lookup implementation supplies the same gradient mechanism.
It does not determine the signs of the cross terms, the outlier rates
or how often two groups share a row. The [previous vocabulary analysis](metadata-vocabulary-gradients.md#which-alternatives-are-live)
also shows why a smaller address vocabulary does not reduce the output
head. The separate empirical question is whether the new sequence gives
useful sharing at fixed fine observations and comparable total work.
Training need not be chosen to settle the representation.

## What remains to specify in the repositories

| Owner | What carries over | What is still missing |
|---|---|---|
| Source description | Declared axes, window laws, synthesis, ordered program ports and observable state | A mapping from requests to coefficient or effect dependencies, a recoverable baseline, precision restrictions and the legal later refinements. For fitted atoms this includes stable identity when more details arrive. |
| [Shared coefficient boundary](../src/data/header.py#L14) | Original addresses, present edges, weighted selection, ordered spans, row and patch alignment | One representation of the selected **facts** and remaining obligations, with a sparse order and a compositional inverse. The production interval header can stay where the contract requires it. A stronger progressive disclosure contract needs different placement of those facts. |
| [Finite description and vocabulary](../src/data/chirplet_token_grammar.py#L33) | Exact reconstruction of the declared scalar payload and full-ID projection | A common reversible spelling of scope choices, structural exceptions, typed refinements and termination. Decide which choices are forced by the prefix and which are trained as choices. |
| Guest language | Ordered openings, canonical ports and return dependencies | A way to supply the same reader with typed obligations, stable identities and justified summaries, without treating an effect as a floating-point coefficient. |
| Causal LM and memory in `dff_sparsify` | Fine targets, projected suffixes, per-document resets and contextual gates | The vocabulary and projection for the combined language, including the boundary with text. A restart needs the promised grammar and model context. An arrival alone need not reset either. |

The [paired transcript](#two-overlapping-requests-through-the-same-vocabulary)
settles this small case. Extending it to real sources requires the actual
baseline, placement operands and observations above. The same arithmetic
can then be checked before any model is trained.

# What a vocabulary makes predictable in one step

[User questions Q9–Q10](metadata-access-SPEC.md#q9--byte-pair-encoding) ·
[Access relations](metadata-access-relations.md) ·
[Historical evidence](metadata-access-RECORD.md) ·
[Open questions](metadata-access-AGENDA.md)

**A vocabulary decides which distinctions compete for one prediction and
which distinctions can condition a later prediction.** A grammar can describe
a trillion legal objects with a small alphabet. Giving each object its own
class changes the statistical task even when the decoder recovers exactly
the same objects.

This is a derivation for a discrete language model. The production SiT
coefficient patches are continuous embeddings. The September scalar chirplet
grammar is a separate example. No experiment or architecture change is
reported here.

[ccctok and clodtok](ccctok-clodtok.md) apply the contrast-space calculation
below to a 768-wide output head. The [dictionary comparison](../reports/2026-12-26-ccctok-clodtok.md)
measures positions and reuse at 768 and 2,048 entries.

## One substitution, three different effects

[Philip Gage's byte pair encoding](https://jacobfilipp.com/DrDobbs/articles/CUJ/1994/9402/gage/gage.htm)
assigns a fresh symbol to a recurrent adjacent pair and communicates the
substitution table. [Sennrich, Haddow and Birch, §3.2](https://aclanthology.org/P16-1162.pdf#page=3)
learn a reusable segmentation vocabulary. The [July coefficient baseline](metadata-access-RECORD.md)
applied the same idea to categorical IDs.

1. **String.** A shared rule $z\mapsto ab$ determines the names, number and
   order of its children. The rule is a small enclosure. For a deterministic
   lossless tokenizer $T$ and a known dictionary $D$, the whole token string
   determines the whole base string and conversely. Thus
   $H(T(X)\mid D)=H(X\mid D)$, with length and termination included.
   Position count, fixed-width bytes and imperfect model loss can all change.
2. **Action.** If $a$ and $b$ have partial decoder actions, the action of $z$
   is $F_b\circ F_a$ on precisely the states where both steps are valid.
   A rule can inherit the current parent and use its address. In a four-child
   illustration the same instruction opens 20 and 22 under parent 5, or 36
   and 38 under parent 9. The two absolute strings differ. The shared relative
   operation works on first use. BPE can compress a serialization of relative
   operations once somebody has supplied their semantics.
3. **Learning.** In a conventional LM with dedicated rows, $z$ gains its own
   input embedding and output classifier row. Occurrences of the merged
   phrase pool direct supervision. Its score need not be composed from the
   scores of $a$ and $b$. The prediction of $b$ after observing $a$ disappears
   at those occurrences. A rule evaluated outside the model has no dedicated
   target or gradient. A LUT or RVQ ID acquires the same learning role if
   promoted to a predicted class. BPE specifically learns which **adjacent
   strings** to promote and where to segment them.

The input string and its intended action have different equivalences. If two
independent openings commute, a canonical description may forget which
happened first. Lossless BPE of the historical log must preserve that order.
If the goal includes replaying the exact schedule, the canonical description
must pay to restore it too.

### A boundary can carry information

Take one merge $ab\mapsto z$ and two equiprobable strings $ab,ac$. Both
share the same first base symbol. The first token is now either $z$ or $a$.
It reveals the entire one-bit choice. Even the unmerged $a$ gives evidence
against the continuation $b$.

The complete encoding remains invertible. An online encoder cannot commit
the canonical first token at the arrival of $a$ alone. A promised stop after
the outer event needs a merge boundary there, a deferred commitment, or an
independently decodable interior with the required disclosure properties.
Inspect the raw bytes as well as the parser's published outputs.

For a *prescribed* pair of events, the identity

$$
H(A,B\mid C)=H(A\mid C)+H(B\mid A,C)
$$

says the ideal joint information stays fixed. Predicting both in parallel
with independent optimal marginals costs an extra $I(A;B\mid C)$. A fused
class and two correctly conditioned steps can both represent a joint law.
A BPE segmentation can itself depend on the suffix, so equivalence of
complete strings does not imply equality of per-step conditionals.

For $n$ base IDs of width $w$ and $m$ fused IDs of width $w'$, let $B$ be
incremental dictionary and framing bits. The fixed-width saving is
$nw-mw'-B$. A full dense output projection changes from approximately
$ndV$ to $mdV'$ multiply-accumulates at hidden width $d$. These break-even
conditions differ. The attention term, parameter count, rare-class sample
counts and the number of serial decisions change too.

## Which uncertainty is left?

Let $C$ be the permitted prediction history, $Y$ the next target, and $H=f(C)$
the model state. With data law $q$ and readout $p$, in bits,

$$
\mathbb E[-\log_2 p(Y\mid H)]
=H_q(Y\mid C)+I_q(Y;C\mid H)
+\mathbb E_H D_{\mathrm{KL},2}\big(q(Y\mid H)\,\|\,p(Y\mid H)\big).
$$

Insert the true law conditioned on $H$ into the log loss and use that $H$
is determined by $C$. The terms are uncertainty given the permitted history,
predictive information missing from the state, and mismatch of the readout
given that state. The last term can include finite data and optimization
error. This identity alone cannot diagnose which mechanism produced the
mismatch. A randomized state needs the corresponding conditional
independence $Y\perp H\mid C$.

A context reduction $U=f(C)$ is lossless for the ideal next-target law
exactly when $I(Y;C\mid U)=0$ on the data distribution. An exact decoder's
requirement is stronger in another sense. Its decisions must agree on
**every legal completion**, including rare cases omitted from a corpus.
A BPE pair can have high frequency because its continuation is mechanical.
Its frequency gives neither a proof of decoder entailment nor a measure of
how much the remote context helps predict it.

## Two directions through the same head

Write $V$ for the output vocabulary, $d$ for the dimension presented to the
head, $W\in\mathbb R^{V\times d}$ for its rows $w_i^\top$, and
$z=Wh+b,\ p=\mathrm{softmax}(z)$. The following gradients use natural
logarithms. Bits scale them by $1/\ln 2$.

**Forward.** At fixed parameters,
$\log(p_i/p_j)=(w_i-w_j)^\top h+b_i-b_j$.
With $P=I-\mathbf1\mathbf1^\top/V$, the space of changes in centered log
probabilities has dimension $\mathrm{rank}(PW)\le\min(d,V-1)$. This is
the relevant form of the [softmax expressivity bound of Yang et al.](https://openreview.net/pdf?id=HkwZSG-CZ#page=3)
for this linear head. An arbitrary collection of probability vectors can
require more independent contrasts. Many different labels can still win
top-1 in a low-dimensional space.

**Backward.** For an observation $y$,

$$
g_z=p-e_y,\qquad g_h=W^\top g_z=\sum_i p_i w_i-w_y,\qquad
\nabla_{w_i}\ell=(p_i-\mathbf1_{i=y})h.
$$

The output rows see their own signed coefficients. The backbone receives
their weighted sum through this path. A dense softmax updates even
non-target rows when $h$ is nonzero. Input lookup, shared memory writes,
tied parameters and other losses are separate paths.

Since $\mathbf1^\top g_z=0$, precisely $V-1-\mathrm{rank}(PW)$ independent
directions of the zero-sum error space are invisible through this fixed
map. For two target distributions at a common prediction state,

$$
\mathbb E_{q_1} g_h-\mathbb E_{q_2} g_h=W^\top(q_2-q_1).
$$

For a subspace $U$ of relevant contrasts, arbitrary linear combinations
survive exactly when $U\cap\ker W^\top=\{0\}$. A tiny minimum singular value
of the restriction can still attenuate some contrasts. For a finite family
it suffices to separate the actual pairwise differences. Requiring
injectivity on their whole span is stronger.

**What is lost?** With $h,p,W$ given, a single noiseless $g_h$ identifies
$y$ exactly whenever the rows are distinct, since it determines $w_y$.
Then $I(Y;g_h\mid h,W)=H(Y\mid h,W)$ even when $d$ is tiny. An average
over targets gives only the mean of their rows. A small projected norm,
an indistinguishable distributional contrast and a missing bit of label
identity are different properties. Rounding, aggregation and a downstream
optimizer can lose information that is recoverable from an isolated exact
vector.

## Reading the gradient bottleneck paper

[Godey and Artzi, *Lost in Backpropagation*, v2, section 2](https://arxiv.org/pdf/2603.10145v2#page=3)
separate learning dynamics from forward representability. Stack hidden
states in a matrix $H$ and logit errors in $G$ with one row per position.
For the bias-free head the changes are

$$
Z=HW^\top,\quad \nabla_H\ell=GW,\quad \nabla_W\ell=G^\top H,\quad
\delta Z=\delta H\,W^\top+H\,\delta W^\top.
$$

The last expression has rank at most $2d$. For any step size $\eta$,
the squared Frobenius error in matching a desired logit step $-\eta G$
is at least $\eta^2\sum_{i>2d}\sigma_i(G)^2$ by best low-rank approximation.
This can be a weak bound. The gradient matrix itself has rank at most the
smaller of the number of rows and $V-1$. Its spectrum and alignment matter.
For a nonlinear head the local Jacobian still sends one position's error
through at most $d$ dimensions, but its visible subspace can depend on
context. The global linear factorization need no longer hold.

[Equation 1 and Figure 4](https://arxiv.org/pdf/2603.10145v2#page=7)
measure the orthogonal component in the kernel. With $\Pi=WW^+$ the
projector onto the column space of $W$,

$$
r_{\rm lost}=\frac{\|G(I-\Pi)\|_F}{\|G\|_F},\qquad
\frac{\|G\Pi\|_F^2}{\|G\|_F^2}=1-r_{\rm lost}^2.
$$

The paper reports roughly 0.95–0.99 for the **first** ratio across several
pretrained model families on FineWeb. That range would leave roughly
9.75% down to 1.99% of the squared norm. Orthogonal components combine by
squares. Neither ratio measures Shannon information or the absolute
magnitude of $GW$, which also depends on singular values. The paper uses the
raw $W$ for this projection. The exact nullity count above restricts the
map to zero-sum errors. These are closely related diagnostics with different
denominators and domains.

With a frozen head, direct gradient descent on an isolated $h$ induces
$\delta z=-\eta WW^\top g_z$. Its inner product with $g_z$ is
$-\eta\|W^\top g_z\|^2$. This is the exact gradient path for the given
parameterization. A desired change of logits can still be unreachable or
badly scaled. For a real backbone, hidden states share parameters and
their updates can interact across contexts. The authors compare equal
logit-step norms in [Figure 6](https://arxiv.org/pdf/2603.10145v2#page=8).
Their results do not measure this repository's coefficients.

### A closed reference calculation

For an isotropic error in the $(V-1)$-dimensional contrast space, the
expected *squared fraction* in any fixed $r$-dimensional subspace of that
space is $r/(V-1)$. In an orthonormal basis each squared component of a
unit direction has equal expectation and their sum is one. This reference
requires no fitted model. For structured errors with second moment
$M=\mathbb E[g_z g_z^\top]$ the actual fraction of expected energy in a
projector $P_U$ is $\mathrm{tr}(P_U M)/\mathrm{tr}(M)$.
A task can put almost all its mass into one visible direction or one
invisible direction at the same $V,d$. Applying the isotropic estimate
to a trained model without measuring alignment would assume the answer.

## A bit hidden in a correlation

See also [the two-port example](metadata-engram-credit.md#the-same-zipf-law-can-give-zero-or-positive-credit)
for an inherited permutation that changes the initial gradient at fixed
vocabulary, target histogram, length and key frequencies.

The following is an analytical example, independent of the paper's
experiments. Let $C,S$ be independent uniform signs. Let $N$ be an
independent sign with $\Pr(N=-1)=\epsilon$, and $T=CSN$. A token names
one of four ordered pairs $Y=(S,T)$. Both marginal signs are fair given
either context. The product is a noisy copy of $C$, so

$$
I(C;S)=I(C;T)=0,\qquad
I(C;S,T)=I(C;T\mid S)=1-h_2(\epsilon).
$$

Take $w_{s,t}=(s,t)$, no bias, and $h=0$. The softmax is uniform. One
example gives $g_h=(-s,-t)$, sufficient to recover the whole label.
But $\mathbb E[g_h\mid C=c]=(0,0)$ for either $c$. In fact,

$$
q_c(s,t)=\frac{1+(1-2\epsilon)cst}{4},\qquad
(p-q_c)_{s,t}=-\frac{(1-2\epsilon)cst}{4}.
$$

The products $st$ sum to zero against both columns of $W$. **Every bit of
the predictable difference between the two conditional laws lies in a
contrast this head discards in the mean.** The off-diagonal second moment
of the per-example hidden gradient still equals $(1-2\epsilon)c$.
The example proves a limitation of the fixed mean update, with no claim
that all learning paths fail or the head cannot rotate.

Three ways to expose the distinction illustrate different obligations.

* **Joint class.** A head feature with output coefficient $st$ directly
  addresses the missing contrast. Even one such scalar suffices for this
  family of conditional laws since the logits can be proportional to $cst$.
  A separate row for each pair permits such a geometry. A frequency-based
  merge does not enforce it.
* **Two conditional steps.** Emit $S$, then model the log-odds of $T=+1$
  as $\theta CS$. At $\theta=0$ the score derivative of the negative log
  likelihood is $-CST/2=-N/2$. Its expectation is $-(1-2\epsilon)/2$.
  For $\epsilon=0$ every update agrees. This assumes the model can form
  $CS$ from permitted inputs. Serialization supplies $S$ in time.
* **Entailment.** If the exact law $T=CS$ is part of the decoder contract,
  omit $T$. With noise, transmit the exception $N$ or pay distortion.
  Observing no exceptions in training data alone cannot authorize deletion.

A good vocabulary might expose a correlation in one class. A good ordering
might expose the same correlation as an easy conditional. A good decoder
rule might settle it without a target. These claims concern different maps.

## Which alternatives are live?

Suppose the receiver knows the exact legal set $A(C)$ from the prefix,
including any permitted stop. For $y\in A$ at one temperature,

$$
-\log_2 p(y\mid C)=-\log_2 p(A\mid C)-\log_2 p(y\mid A,C).
$$

Grammar legality and the distribution *inside* the legal set have separate
costs. For natural logs the gradient of the first term is $p-p_A$, with
$p_A$ renormalized on $A$ and extended by zeros. The second gives $p_A-e_y$.
If grammar discovery is itself part of the task, removing the first loss
changes the task. A set manufactured from the answer leaks it.

Conditional on a fixed legal set of size $k$, the space of possible
zero-sum errors internal to that set has dimension $k-1$. The local
contrast rank is $\mathrm{rank}((I-\mathbf1\mathbf1^\top/k)W_A)$.
When $k=1$ there is no decision. When $k\le d+1$ full local rank is
possible, subject to the row geometry and reachable hidden states. Many
different local sets can reuse the same dimensions. A global vocabulary
size alone cannot settle which distinctions survive.

### September scalar chirplet grammar

[The typed scalar grammar](../src/data/chirplet_token_grammar.py#L1)
uses 256 metadata bytes, seven types of 256 scalar digits, and two
sentinels. The [pilot source references](metadata-access-RECORD.md#the-september-language-model)
give $V=2050,d=128$ and an untied linear output head. Training and
perplexity used the full head. Continuation sampling restricted each
parameter to its known kind's 256 digits, at temperature 0.7. These are
different distributions.

| Presentation for one parameter | Competing classes | Error dimensions | At least this many directions invisible at width 128 |
|---|---:|---:|---:|
| Full pilot output | 2,050 | 2,049 | 1,921 |
| Known kind, conditionally normalized digit | 256 | 255 | 127 |
| Each of two ordered hexadecimal decisions | 16 | 15 | 0 |
| Digit entailed by the admitted state | 1 | 0 | 0 |

The last two rows are analytical alternatives. Zero forced nullity gives
no guarantee of good conditioning. At uniform full logits the penalty for
the known kind alone is $\log_2(2050/256)\simeq3.0014$ bits. The trained
penalty would require matched logits and temperature. A kind derived from
metadata can be missing from a model's finite context even when the parser
knows it.

Two hexadecimal decisions still have $15+16\cdot15=255$ independent
parameters in the unrestricted probability tree. The model gets a new
conditioning state between them. Parallel independent heads lose the
conditional mutual information between the digits unless their conditioning
already removes it. Interleaving decisions costs positions or internal
computation. With a fully expanded ordered tree and $K$ leaves, the sum
of $\mathrm{arity}(v)-1$ over internal vertices is exactly $K-1$ by counting
edges. Refactoring changes **where** distinctions are made.

[Engram address projection](../src/data/chirplet_token_grammar.py#L47)
with four discarded bits gives $256+7\cdot16+2=370$ lookup symbols.
The 2,050 input and output labels persist. A smaller lookup address space
affects which contexts share memory updates. It does not shrink the output
head. The distinction is also separate from [gradients into a learned
analysis and into selected memory rows](multimodal-chirplet-engram-literature-review.md#4-two-distinct-gradient-questions).

For comparisons, keep the reconstructed object, disclosure schedule and
conditioning contract explicit. Charge the complete message including
metadata and termination. Compare held-out summed log loss per source
unit, distortion, positions, head work and total work separately. Two
different segmentations can reverse a ranking based on perplexity per token.

# Bricken beam policy gradients for a multimodal “post-Hegelian tokenizer”

21 December 2026 · [Research map](metadata-access-AGENDA.md) · [Beam algebra](metadata-beams-and-engram.md) · [Shared reader](metadata-bidirectional-ocaml.md) · [PAL measurements](stream-m6-grid.md)

**One source draw can supply an entire rollout group.** Choose a question about
that draw. Hold its answer, its coordinate system and its deadline fixed.
Supply different lawful disclosures of the evidence. Give the policy the same
kind of action at every open question, a legal rank in the reader's current
domain. A frozen AI evaluator scores completed answers. The trainer only needs
packed histories, sampled actions, their probabilities, group membership and
scalar feedback. The unit of comparison is a source and a question.

This is a design for a shared RLAIF update. The 24-update PAL checkpoint
was trained with next-ID cross-entropy. Its conditional draws can be used
for measurement without claiming a policy update was made. The derivation
below applies equally when the judge inspects a decoded field, a checked
machine observation, or a canonical event stream.

## 1. What the tokenizer contributes

In the supplied *Distinction* pages (Bricken, chapter 3, pp. 68–71), an
enclosing distinction can set the environment for every inner occurrence.
The “post-Hegelian” label here refers to Varela's nesting of levels as
discussed there. An unrequested refinement can disappear while the outer
description remains meaningful. An absent fact, an explicit observed zero,
a deterministic consequence, an unfinished digit and an unavailable future
are different states. A codec may assign them the same displayed amplitude
at a cut. A reader or judge must preserve any distinction the task needs.

There are three maps.

1. **Serialization** yields the admitted sparse facts and canonical wire.
   The policy changes support and precision upstream of emission. It can
   omit a whole unrequested interior including its placement metadata.
2. **Tokenization** converts outstanding finite decisions into legal ranks.
   One decision can change the admissible decisions downstream. An inherited
   default or forced singleton can require no token. Byte alignment, an
   explicit decision to close, and stopping at a byte limit have different
   semantics.
3. **Learning** assigns probabilities to decisions and credit to sampled
   decisions. The model receives only the reader-visible environment.
   Evaluation can retain the paired source and withheld answer privately.

A beam is the closure of requested refinements over a minimally described
whole. It has no connection to keeping the top hypotheses during search.
Let $X$ be a captured document, $a$ its available information at the deadline,
$T$ a held-out question, $Y^*=T(X)$ its answer, and $P$ the prerequisites
for interpreting the question. Remove answer-only facts and their revealing
descendants from the candidates for disclosure. If $D_b$ is a set of tips,
let

$$
C_b = \operatorname{close}(P\cup D_b)\cap a,\qquad
U_b=\operatorname{encode}(\operatorname{restrict}(X,C_b,p_b)).
$$

Choose $a$ downward closed and tips whose prerequisites are available.
$p_b$ is a per-coordinate precision policy. Include any precision or
omission indicators required to interpret $U_b$ in the cost of $U_b$.
A hidden selector chosen with access to the answer can itself be a side
channel. For an information-acquisition policy, sample the selector from
permitted history alone.

At a fixed deadline, comparable beams satisfy a stronger property than a
length inequality. A deterministic coarsening of the richer representation
recovers the poorer one, including its interpreted metadata. Thus
$\sigma(U_0)\subseteq\sigma(U_1)$ for a nested pair. This is a special case
of [Blackwell's comparison of experiments](https://www.math.cm.is.nagoya-u.ac.jp/~buscemi/slides/buscemi_aqis2016_tutorial.pdf).
Two disjoint tips can be incomparable. Use their common base and union to
measure them. For independent lossy refits or different arrival deadlines
there need be no such projection. Record those as distinct channels.

The same enclosure order works on one large preavailable interval or on
ragged arrivals. In the latter case, freeze the bytes already emitted, then
condition the next extension on the committed frontier. Match deadlines
across comparisons. Never assume refitting a union reproduces a concatenation.
Within a closure, order freely commuting operations by the same canonical
rule before asking for a probability. A different legal order may change
the serialization-local Engram neighborhood.

## 2. One question, several modalities

Each row below instantiates the same operation. Keep a minimal common base,
then open selected prerequisites, then all available prerequisites. Use the
same answer space across the rows of a comparison group. When a query itself
requires a subtree, close that subtree first. Remove the target from the
**evidence**, even if the acquisition representation holds both.

| Field | Evidence the beam may vary | Fixed question and decoded observation |
|---|---|---|
| Program or bytecode | Enclosing block, operand bindings, incoming ports, allowable instruction refinements | Fill an omitted operand or block. Compare decoded bytes or an independently specified return. |
| Stack machine and debugger | Prior stack writes, call scope, register lanes and producer closures | Predict the next transition, top of stack or return under the same inputs. A syntactically legal instruction can give the wrong transition. |
| Ragged time series | Prior event intervals, trend coefficients and selected innovations through the arrival boundary | Predict the same withheld interval or event. Keep timestamps and inherited missingness meaningful. |
| Audio | Coarse chirplets, selected time–frequency tips, earlier synthesizer state | Predict the same quadratures or sparse acoustic packet. Synthesize the same time interval for listening. |
| Image | Broad appearance, parent wavelets, selected spatial paths | Predict the same finer shell or tile. Compare coordinates before applying the display inverse. |
| Image motion | Appearance and selected temporal chirplet ancestry | Predict the same motion packet for a fixed space–time region. Decode with an identical display base when isolating motion. |
| Text | Enclosing document, visible byte spans, earlier bindings or program caption data | Recover the same omitted string, preserving literal spaces, byte offsets and the end decision. |

The PAL experiment contains native 6510 program bytes and snapshots
including the stack page. The general bytecode and stack-machine rows
also describe other possible sources. A decoded machine transition needs
its own specified interpreter or verifier to earn a semantic score.

## 3. Three different information measurements

### Truth on fresh independent sources

Choose two comparable observations $U_0$ and $U_1$ with $U_0=f(U_1)$.
Under the true source law and log loss in bits,

$$
H(Y^*\mid U_0)-H(Y^*\mid U_1)
= I(Y^*;U_1\mid U_0)
= \mathbb E\,D_{\mathrm{KL},2}\big(p(\cdot\mid U_1)\Vert p(\cdot\mid U_0)\big).
$$

For the fixed decoder, evaluate **the very same true answer** under both
contexts. The paired score is $\delta=\log_2 q_1(Y^*)-\log_2 q_0(Y^*)$.
Writing $e_b=\mathbb E D_{\mathrm{KL},2}(p(\cdot\mid U_b)\Vert q_b)$ gives

$$
\mathbb E\delta = I(Y^*;U_1\mid U_0)+e_0-e_1.
$$

It can be negative. An observation may displace more useful history from
a finite KV window. Predictive [usable information](https://arxiv.org/abs/2002.10689)
formalizes a restriction to a family of observers. A single fitted
checkpoint gives a paired code-length difference. Even a family optimum
is a different estimand from unrestricted Shannon information.

For a chain of disclosures, the gains telescope on a shared answer. For
two pieces of evidence $A,B$ and a common base $C$, compare the gain of
$A$ given $C$ with its gain given $(C,B)$. Their difference can have
either sign. Two separately unhelpful bits can determine an XOR together.
Do not sum single-beam gains as if their evidence were disjoint.

An ordinary perplexity is $2^{\sum_i -\log_2 p_\theta(y_i\mid h_i)/N}$
on a specified population of target IDs. A grammar-conditioned perplexity
uses the probability restricted to legal actions at each step. Neither
replaces a sampled rollout. Report total bits on the same target as well
when comparing different segmentations. An independent sample is a source
program or trajectory. Keep its windows and counterfactual beams together
when estimating uncertainty.

### A randomized disclosure on one specific datum

Now freeze $X=x$ and the question. The true answer is constant. Randomize
$B\sim\rho(\cdot\mid x)$ over allowed beams, then sample
$Y\sim q_{\theta,B}$ from the decoder. For this paragraph the conditioning
on the fixed datum and question is implicit. Set
$m(y)=\sum_b\rho_b q_{\theta,b}(y)$. Then

$$
I(B;Y\mid X=x)=
\sum_b\rho_b D_{\mathrm{KL},2}(q_{\theta,b}\Vert m)
=\mathbb E\left[\log_2\frac{q_{\theta,B}(Y)}{m(Y)}\right]
\le H(B\mid X=x).
$$

This is the weighted [Jensen–Shannon divergence](https://pdodds.w3.uvm.edu/research/papers/others/1991/lin1991a.pdf).
It is finite even when different choices close a subtree at different
times. Sample a beam once per sequence. Sum its component log probabilities
over the entire stopped sequence **before** the log-sum-exp over beams.
A product of fixed-weight per-token mixtures would resample the beam at
each position. The equivalent sequential computation updates the posterior
on the beam after each action.

If $Y$ is a canonical ID continuation, score it from each reader state
with its own regenerated serial and enclosure bindings. This requires
a common query grammar. When segmentations differ, map to a common answer
and sum over its possible encodings, or use a common decoded observation
and an observer. If $F$ is the same deterministic observation for every
beam, $I(B;F(Y))\le I(B;Y)$. A renderer supplied with the beam's own
background can reveal the beam even for an empty completion. Hold the
background fixed when measuring information in the generated contribution.

### Accuracy or useful dependence

High separation is compatible with consistently wrong answers. A fair
program bit selecting one of two pictures gives three useful references.
A correct copier has one bit of dependence and zero error, an independent
fair coin has zero bits and half error, and a systematic swap has one bit
and unit error. All three marginal picture laws agree. Keep a matched
truth score or a blinded task judge beside the information score. A
cross-modal check can compare a true paired continuation with another
program's continuation under a fixed geometry and disclosure. A shuffled
control measures association under the specified pairing law.

Randomizing the beam identifies the effect of what information was
shown to this decoder. Editing a display coefficient does not by itself
intervene on the 6510 process that produced the display.

## 4. The common rollout law

Write $d=(x,a,T)$ for the private group record, $h_t$ for the model-visible
history and $L(h_t)$ for the legal set after deterministic closure. A
physical rank may encode metadata, a support jump, a sign, a value, a
literal byte or a stop. It is still a single action in that set. For
logits $z_\theta$ and inverse temperature $\beta$,

$$
q_\theta(k\mid h_t)=
\frac{\mathbf 1_{\{k\in L(h_t)\}}\exp(\beta z_{\theta,k})}
{\sum_{j\in L(h_t)}\exp(\beta z_{\theta,j})},\qquad
q_{\theta,b}(y)=\prod_{t\in A(y)}q_\theta(y_t\mid h_t).
$$

$A(y)$ contains actual stochastic decisions up to the declared stopping
rule. Charge a sampled close. A forced advance has probability one, and
external truncation contributes no fictional stop. A prompt token may
be attended to without being an action. If deployment changes temperature,
filters the support or uses unmasked sampling, store the actual behavior
law. Its denominator must also be used when scoring those decisions.

This is the likelihood calculation in [GPT‑1 section 3.1](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
and [GPT‑2, section 2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
applied to a stateful finite alphabet. A model trained on complete strings
need not marginalize erased facts when it sees a rewritten string. The
beam algebra, the observation policy and the question supply additional
structure.

For one optional beam policy $\rho_\phi(b\mid d_{\rm visible})$, the joint
law is $\rho_\phi(b\mid d_{\rm visible})q_{\theta,b}(y)$. A fixed experimental
assignment can replace $\rho_\phi$. A frozen judge $J_\psi$ may observe the
original item, a declared reference and the decoded answer. The judge can
estimate usefulness, consistency or preference as a scalar. An example is

$$
R = J_\psi(T,x,F(y))-\lambda\,\mathrm{bits}(U_b)
                         -\gamma\,\mathrm{bits}(y).
$$

Use a common rubric across beams. A supervised correctness signal, the
wire bill and a signal from an AI judge have different provenance. In
[RLAIF](https://arxiv.org/abs/2309.00267), AI feedback can supply preferences
for a learned reward model or a direct evaluation. An analytic distance
alone is a useful measured reward. Call the run RLAIF only when it uses
AI feedback. If the observer is trained online, freeze and version it
during an update.

### Two score-function gradients

For a scalar return independent of the policy parameters given the sample,
differentiating the joint law gives

$$
\nabla_\theta \mathbb E R =
\mathbb E\left[\sum_{t\in A(Y)}(G_t-c_t)
           \nabla_\theta\ln q_\theta(Y_t\mid h_t)\right],\qquad
\nabla_\phi \mathbb E R =
\mathbb E\left[(R-c_0)\nabla_\phi\ln\rho_\phi(B\mid d_{\rm visible})\right].
$$

Here $G_t$ includes only rewards still affected by action $t$. Each baseline
is independent of that action conditional on its pre-action history.
Reward units may be bits. The score function uses a natural logarithm.
A fixed schedule of beams has no learned selector gradient. If the same
network chooses disclosures sequentially, apply the same rule at each
choice with its own action mask. For shared parameters add both terms.
Selector costs already determined at prompt time cannot teach the decoder
to choose a cheaper prompt.

For the decoder the gradient at a sampled softmax is
$\beta(G_t-c_t)(e_{Y_t}-q_\theta)$ on legal logits. This is the ordinary
weighted log-probability update. No derivative of the discrete inverse
transform, interpreter, sparse address or judge is required. An explicit
parameter-dependent reward generally also has a direct derivative. For
example, take care when reusing an actor as its own evaluator.

### An information reward with an exact cancellation

For the beam information in section 3 let
$r_b(y)=\log_2 q_{\theta,b}(y)-\log_2 m(y)$. The explicit derivative in
$\sum_b\rho_b\mathbb E_{q_b}r_b$ cancels. In natural-log units the
component terms are $\sum_b\rho_b\sum_y\nabla q_b(y)=0$, and the mixture
term is $\sum_y\nabla m(y)=0$. The same normalization argument works for
the selector. With fixed support and $D_b=D_{\mathrm{KL},2}(q_b\Vert m)$,

$$
\nabla_\theta I = \mathbb E[r_B(Y)\nabla_\theta\ln q_{\theta,B}(Y)],
\qquad
\frac{\partial I}{\partial \alpha_b} = \rho_b(D_b-I),
\quad \rho=\operatorname{softmax}\alpha .
$$

Thus an on-policy score-function implementation may stop the gradient
through this particular reward. With a frozen decoder one can already
measure a genuine policy derivative by differentiating the inverse
temperature of **every** action. The score of a sampled trajectory is

$$
s_\beta(b,y)=\sum_t\left(z_{t,y_t}-\sum_{j\in L_t}q_{\theta,\beta}(j\mid h_t)z_{t,j}\right),
\qquad \partial_\beta I=\mathbb E[r_B(Y)s_\beta(B,Y)] .
$$

This direction says how sharpening the policy changes beam dependence.
It does not predict the change in answer accuracy. For a concrete
one-action example take equiprobable beams and binary probabilities
$(3/4,1/4)$ and $(1/4,3/4)$. The mixture is uniform and information is
$1-H_2(1/4)=0.188722$ bits. The two selector derivatives vanish by
symmetry. With logits $(\ln 3,0)$ and $(0,\ln 3)$ the inverse-temperature
derivative at one is $3(\ln 3)^2/(16\ln 2)$ bits. The first-action
information is directly enumerable. The sequence measure uses samples.

[Variational Intrinsic Control](https://arxiv.org/abs/1611.07507) learns
options distinguishable by their termination states. Here a disclosure
choice and its generated answer are the corresponding channel variables.
A frozen classifier $s_\psi$ reading a common decoded observation gives
an alternative return,

$$
r_\psi=\log_2 s_\psi(B\mid F(Y),x,T)-\log_2\rho(B\mid x,T).
$$

The mean is a lower bound on information in the observation, with gap
equal to expected posterior KL. This is the variational construction
used by [InfoGAN](https://arxiv.org/abs/1606.03657). A judge that can
read the beam label, branch-specific padding, an unshared prompt or a
copied background can solve the wrong task. Mask those side channels.
The variational form needs one classifier evaluation per answer. The
exact mixture may need a score under every beam.

For a useful-information objective, let a blind observer identify a
**source property** from a generated answer given shared context $C$.
Reward a log-posterior improvement over a calibrated prior on the same
property. This asks how much of that property survived generation.
[Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) supplies
a related density-ratio objective when negatives follow the specified
noise law. Sibling beams of one datum are dependent. Treating them as
independent draws from the marginal would invalidate the usual InfoNCE
interpretation. For the choice of evidence itself, [EDDI](https://arxiv.org/abs/1809.11142)
and [Deep Adaptive Design](https://arxiv.org/abs/2103.02438) connect the
policy to conditional information gain and the cost of acquiring evidence.

## 5. The rollout group and the exact estimator

Use a single record $(d,b,j)$ for draw $j$ at disclosure $b$. Let
$S_{bj}=\sum_t\nabla_\theta\ln q_{\theta,b}(Y_{bjt}\mid h_{bjt})$ and
allocate $K_b$ independent completions to each stratum. An unbiased
on-policy estimate for a fixed scalar judge is

$$
\widehat g=\sum_b \frac{\rho_b}{K_b}
   \sum_{j=1}^{K_b}(R_{bj}-c_{bj})S_{bj}.
$$

Use a baseline independent of the focal actions given the prompt. A
within-beam leave-one-out mean works for $K_b>1$. With one draw per beam,
the independent other branches can furnish a baseline for the decoder.
If draws share random numbers, an action can be predictable from the
other branch. Then use a separate baseline or independent replicas.
A selector baseline cannot depend on the chosen beam if that beam is
the action being scored. A single shared beam per group gives one
selector score multiplied by the group's mean return.

There are two economical implementations.

* **Ordinary shared prompt.** Sample one beam per group from the specified
  law. Run the ordinary $G$ continuations of this single prompt and the
  standard RLAIF evaluator. Over source repeats, assign the other beams by
  the same law. This preserves prefix caching. For paired reporting, retain
  the source key across groups.
* **Stratified group.** Assign each slot a beam before decoding. The
  common group key is the same private source and question. Each row
  carries its actual prefix and action probabilities. Pick $K_b$ proportional
  to $\rho_b$ or supply the weights above. A fixed total of $G$ responses
  replaces the ordinary $G$ responses. Taking $G$ responses *per beam*
  multiplies the volume. Cache reuse ends where committed histories differ.

[REINFORCE leave-one-out](https://arxiv.org/abs/2402.14740) gives the
simple unbiased estimator above. Including the focal reward in an ordinary
group mean scales its expectation by $(G-1)/G$ for independent identically
distributed draws. Dividing by the observed group standard deviation,
clipping importance ratios and normalizing by each sampled length change
the update. [DeepSeekMath, section 4](https://arxiv.org/abs/2402.03300) gives an
explicit group-relative surrogate. It can use the identical data interface.
It does not supply the unbiasedness proof for the preceding equation.

For replay of a behavior policy keep the prefix fixed, and score
$r_{it}=\exp(\ell^{\rm new}_{it}-\ell^{\rm old}_{it})$ using natural
log probabilities on the same legal sets. A clipped group update can use
$\min(r_{it}A_i,\operatorname{clip}(r_{it},1-\epsilon,1+\epsilon)A_i)$
at sampled positions with the chosen reference penalty. The exact
importance weight of a complete path is a product over sampled actions
and includes the selector ratio if its sampling law changed. Common
support is required. Rows collected under another prompt cannot be
relabeled as on-policy completions of this one.

If an AI judge ranks the **whole set jointly**, the resulting rewards may
depend on the focal output even in other slots. For a common group utility
$U(Y_1,\ldots,Y_G)$ use $U\sum_i S_i$ and baselines that omit the focal
answer entirely, or define an explicit preference surrogate. A sum of
individual scores from an independent per-answer judge has no cross terms.

## 6. One loader, one trainer

A source compiler supplies the same immutable descriptor to the existing
[binary range service](dataset-service-and-replica-authority.md). Keep
the source, the withheld answer and the question definition once per group.
The reader produces [ragged token documents](../src/dnn/modules/packed_token_documents.py)
and [prefix-derived bindings](../src/data/enclosure_documents.py). The
following ML sketch is the trainer-facing contract. Arrays represent
packed columns or compact range references. An existing single-prompt
record is the special case of one beam with unit probability.

```ocaml
type group = { source : range; question : range; withheld : range;
               deadline : frontier; judge : version; policy : version }
type branch = { group : int; beam : range; prompt : range;
                prefix_state : range; weight : float; stop : stop_reason }
type packed = { groups : group array; rows : branch array;
                offsets : int64 array; ids : uint16 array;
                parent : uint16 array; role : uint16 array;
                legal_start : uint16 array; legal_count : uint16 array;
                actions : int64 array; old_logp : float array;
                returns : float array; baseline : float array }

let rollout group plan =
  plan |> map (fun slot ->
    let r = restrict_then_read group.source group.deadline slot.beam in
    let y, actions, old_logp = sample_cached group.policy r group.question in
    let score = judge group.judge group.question group.withheld (observe r y) in
    attach slot r y actions old_logp score)

let loss packed theta =
  let logp = logprob_of_recorded_actions theta packed in
  let credit = stop_gradient (packed.returns - packed.baseline) in
  negate (group_mean (sum_by_group (row_weight packed * credit * logp)))
```

Broadcast each row weight $\rho_b/K_b$ onto its action indices, sum the
actions within the group, then average **groups**. For a learned selector
store its own action rows, history, return and behavior log probability.
A critic or reference model can add aligned columns without changing the
source reader. Keep group and beam labels out of the actor unless the
task does disclose them. The same batched reader works with any interleaving
of fields. Only the source projection and the requested observation know
whether a terminal value was sound, motion or a byte.

The complete reader frontier includes bindings outside the neural window.
Sharing a prefix in a KV cache is valid only up to the last identical model
input, position, binding and cache policy at the same weights. Restoring a
different beam can alter both support gaps and serialized predecessors.
Regenerate the suffix from the reader. Never copy stale serial hashes.

## 7. Expected training FLOPs

Count the work of the chosen rollout trainer on **emitted positions**.
For width $d$, $L$ layers, causal window $W$, $P$ active linear weights
per position, $V$ output classes, and $m$ scored logits rows, define
$A_W(n)=\sum_{i=1}^n\min(i,W)$. The useful forward products for a
ragged pack of independently masked lengths $n_i$ are approximately

$$
C_{\rm fwd}=2P\sum_i n_i+4Ld\sum_i A_W(n_i)+2dVm .
$$

$P$ excludes the final head and inactive table capacity. The attention
term counts query–key and value products separately. Charge normalization,
routing, hash lookups, memory traffic, collectives and ragged kernel effects
separately. For a shared prefill of length $p$ followed by $G$ independent
paths of lengths $k_i$, charge the prefill once plus the incremental work
$A_W(p+k_i)-A_W(p)$ for each path, with the corresponding incremental
linear and classifier rows. Count actual calls when the final sampled ID
does not require another forward. With multiple prompt branches charge
the shared prefix once and the remaining prefill on each distinct path.

A complete ledger adds rollout generation, judge, reference, actor replay
and optimizer. A dense differentiable training pass costs about three
forward product counts plus rematerialization. Use the same pass counts
and precision in both comparisons. A fixed decoder budget and matched
distribution of prompt lengths, stopping times, attention pairs, active
expert counts, classifier rows, prefix reuse, judge inputs and replay
passes give the **same expected transformer FLOPs** as ordinary group
RLAIF. This follows by taking expectations of the same cost function.
There is no multiplicative modality factor or cost proportional to
implicit zero positions.

Equal mean lengths alone do not suffice. Below the window limit
$A_W(n)=n(n+1)/2$, so variance matters. A common token cap is an upper
bound, not a guarantee of equal expected work. Packing more independent
rows into a freed budget is possible without inventing zero tokens.
Report the realized ledger and the length law. Source synthesis and
interpreter or judge costs can differ even at matched actor FLOPs.

For example, fix a 4,096-ID prefill and eight 48-decision draws. Sharing
one prompt uses 4,096 prefix positions. Four beams with two draws each
and a common 3,072-ID trunk use $3072+4(4096-3072)=7168$ prefix
positions with ideal branching. Both spend 384 sampled decisions. A
single beam per group preserves the ordinary prefill budget. A comparison
with four distinct prompts pays the extra 3,072 prefix positions or
matches that sharing pattern in its control. The saved weights, shared
grammar and input packing need no change.

There is another real cost. Evaluating $G$ generated answers under every
one of $B$ beams can cost $BG$ conditional scores. This is a measurement
option. The ordinary RLAIF path uses one judge score per rollout or a
fixed-cost group judge. A posterior classifier can replace the mixture
with the bound above. Claim equal compute only for a matched judge and
rollout design. Preserve the difference between measured information,
a variational bound and a task reward.

## 8. Practical reading order

Start with the [actual question](metadata-access-SPEC.md#q19--bricken-beams-and-rollout-groups).
Use the [sparse rank law](../src/data/sparse_enclosure.py) and the
[volume reader and beam restriction](../src/data/field_volume.py) to
construct the group. The [KV sampler](../src/dnn/stream_generation.py)
shows the autoregressive decision loop. The [motion film](../figures/training_evidence/enclosures_20261221/conditional/motion/motion.mp4)
and its [sampled IDs and trajectories](../figures/training_evidence/enclosures_20261221/conditional/motion/curves.json)
show what a sampled temporal quadrature means. The standing question for
an experiment is which disclosure makes a fixed answer more useful, at
which rate and compute budget.

# Token-in, token-out for CCC policy gradients

21 December 2026, Pacific time · [Q28](metadata-access-SPEC.md#q28--token-in-token-out) · [Rollout law](metadata-beam-policy-gradient.md#4-the-common-rollout-law) · [Residual spelling](metadata-pervasive-residual.md#2-conditional-tie-breaking-at-fixed-vocabulary)

**Keep the exact decisions that earned the reward.** Give the judge a
decoded observation. Give the trainer the sampled IDs at the histories
that produced them. Append a new external observation under the committed
reader state. Do not regenerate the actor's past from the observation.

[Exact admission for a scored leaf](metadata-canonical-actions.md)
derives the language imposed by the second inverse and works through
the 513 alternative two-byte spellings in the published book.
[The dictionary derivation](metadata-dictionary-actions.md) constructs
the live set below and gives a finite-state specialization for PathPiece-L.

This is the [token-in, token-out rule for multi-turn RL](https://huggingface.co/blog/huggingface/tito)
applied to a sparse, stateful byte language. A debugger return, a new
audio interval and a tool result all enter as new evidence. An earlier
actor action remains a sampled action even if the environment later
makes its outcome completely predictable.

## Three distinct equalities

Fix a reader state $\gamma$, including the chart, prior, release
boundary, public bindings, dictionary, marker rules and scoring convention.
Let $x$ be the exact answer bytes promised at this interface, $T_\gamma$
the encoder and $D_\gamma$ the corresponding decoder. Take the observation
before any many-to-one display or execution map.

| Promise | Equality or condition |
|---|---|
| Source recovery | $D_\gamma(T_\gamma(x))=x$ |
| Canonical actor language | $T_\gamma(D_\gamma(a))=a$ for every complete action string admitted by the sampler |
| Policy replay | Each sampled ID, its pre-action history, legal choices and behavior distribution are those of the actual rollout |

A vocabulary can recover every source while admitting multiple paths to
one byte string. A training loop can replay any of those paths exactly
if it keeps the original history. Conversely, a unique spelling of each
complete answer cannot recover a change of chart, missing prompt boundary,
external interruption or the provenance of a digit. Canonicality and
faithful replay are separate obligations.

## The prompt and response seam

Suppose the dictionary includes `ab`. An actor emits `a`, then the
environment supplies `b`. Tokenizing the concatenated bytes could yield
one ID `ab`. No action mask on that ID recovers the split between the
policy and the environment. Commit an actor boundary at the handoff.
Tokenize only the new material with the inherited state. For a pause
inside a pending decision, retain that decision and its partial digits.
A transport pause by itself introduces no close or new actor boundary.

```text
visible IDs     prompt   a₁ a₂   external reply   a₃  stop
actor mask        0       1  1         0          1    1
```

The last column assumes that the actor chose to stop. A forced stop
has zero log score. A timeout preserves the unfinished prefix. Any
metadata, support, beam or value choice actually sampled by the actor
gets a score. An inherited fact can change the next legal set and the
enclosure Engram key with no sampled action of its own.

## Canonical admission is a continuation question

Let $\mathcal X_\gamma$ contain the legal answers for the fixed query,
including its permitted stopping conditions. At generated prefix $p$
the continuations of interest are

$$
\mathcal X_\gamma(p)=\{x\in\mathcal X_\gamma:p\preceq T_\gamma(x)\},
\qquad
L_\gamma(p)=\{v:\mathcal X_\gamma(pv)\ne\varnothing\}.
$$

A close is legal only at a complete canonical answer. A prefix must
retain both the reader state and the outstanding spelling constraints.
Appending a legal ID refines the surviving set. If the policy must also
finish by a fixed horizon, that horizon enters the surviving set. This
is a specification of viability, with no claim that enumeration is a
practical implementation.

The [digit argument](metadata-streaming-tokenization.md#what-must-be-stable-under-generation)
works because every live choice partitions the possible answers into
disjoint, nonempty classes. A public bijection of outgoing labels,
chosen from the admitted history before that decision, preserves this
property by [induction on the prefix](metadata-query-evidence.md#a-change-of-names-that-does-preserve-prefixes).
This is the simplest construction for enclosure-relative policy IDs.

A compound dictionary needs additional reasoning. Consider the
[recorded](../cmux-assets/main/closure-atlas/ccc/paths.tsv) alternatives
`ab | c` and `a | bc`. For ordinary additive **unigram** costs with a
consistent lexicographic tie order, a better tiling of an aligned prefix
would give a better complete path by substituting it and keeping the
suffix. This argument assumes unmarked bytes, independent edge costs,
unchanged legal continuations and a genuine token boundary. A partial
byte prefix can end inside a piece. Source constraints can also leave a
canonical fragment with no valid extension.

**The proposed previous-piece score changes this argument.** Consider
a single open leaf and only the extra pieces `ab` and `bc`. Let the
two paths for `abc` have transition products $0.30$ and $0.20$
respectively. For instance use start probabilities $0.5$ and $0.4$ for
`ab` and `a`, then conditional probabilities $0.6$ and $0.5$ for `c`
and `bc`. There is no end cost. Give the next literal `x` probabilities
$0.1$ after `c` and $0.9$ after `bc`. Distribute remaining mass over the
other pieces. Both paths minimize count.

| Available leaf | First path | Second path | Canonical winner |
|---|---:|---:|---|
| `abc` | 0.30 | 0.20 | `ab · c` |
| `abcx` | 0.03 | 0.18 | `a · bc · x` |

No piece crossed the boundary before `x`. Rejecting `a · bc` because
`abc` alone would be spelled differently would lose the eventual
canonical answer for `abcx`. The DP must retain the previous-piece
state. A pending prefix can permit continuation while forbidding a
close. If `abc` was **sealed** before `x` arrived, it is a different
problem. Later leaves have no permission to change it.

The [CCC verifier](../src/data/ccc.py) compares complete records
against their canonical spelling. The existing [literal cursor](metadata-file-tokenizer.md#live-lookup-without-the-tape)
exposes live byte choices under a valid declaration. Neither the file
round trips nor the [count theorem](../formal/closure/Dictionary.lean)
establish an online viability oracle for arbitrary compound pieces.
[Canonical generation](https://arxiv.org/abs/2506.06446) addresses
the related multiplicity problem. A local legal mask defines a policy
of its own. In general its normalization differs from globally
conditioning an unconstrained policy on eventual acceptance, as shown
in [Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047).
An offline rejection or repair step must be included in the sampling
law if used.

For an already declared free body, CCC can use literal CL3 digits or
the [PathPiece-L action cursor](metadata-dictionary-actions.md#12-calling-ccc)
at prefill, sampling and replay. Keep the same vocabulary and tie law
across all three uses. At each decision take the live set from the
pre-action state. Advance by the actual ID, including every forced
consequence, before sampling again. A sealed scored dictionary still
needs an implementation of its own residual language to make that promise.
An unconstrained sampler can instead preserve the original ID path as
its action record, with explicit semantics for aliases or invalid
outputs. It cannot feed unverified alternative paths to the strict CCC
inverse and assume they are accepted. Whichever policy is chosen, a
mid-episode switch of tokenizers changes its history.

The probabilities in the tiling example belong to the tokenizer. They
settle a deterministic choice of spelling. Only probabilities under the
actual sampling law go into the policy ratio below.

## When a token ratio is a byte ratio

For one fixed prompt and answer law, let $q_\theta(a)$ be the product
of the actual normalized probabilities of all sampled actions on path
$a$. Include sampled termination. Freeze the decoder throughout the
comparison. The probability of a decoded answer is

$$
P_\theta(x)=\sum_{a:D_\gamma(a)=x}q_\theta(a).
$$

Under a common bijection between **supported** paths and answers the
sum has one term. Complete-path log probabilities, importance ratios
and KL between two policies then carry over exactly to the decoded
byte law. This is the benefit of canonical actor outputs for policy
gradients. Per-token clipping, per-length averaging and credit assigned
inside a compound action still depend on the chosen factorization.

With aliases, consider this hypothetical unconstrained actor. Allocate
the remaining probability to other outputs.

| Outcome | Behavior | Updated | Updated / behavior |
|---|---:|---:|---:|
| `ab · c` | 0.30 | 0.10 | 1/3 |
| `a · bc` | 0.20 | 0.40 | 2 |
| Decoded `abc` | 0.50 | 0.50 | 1 |

If the sampled path was `a · bc`, its ratio is 2. Re-encoding it as
`ab · c` assigns 1/3. If the objective explicitly calls for the
probability ratio of the decoded bytes, it is 1. Correct token-in,
token-out replay is enough for the ordinary sampled-path estimator.
It does not require computing the potentially costly
[sum over tokenizations](https://arxiv.org/abs/2408.08541).

For a fixed, parameter-independent judge reward $R(x)$, differentiating
the sum gives

$$
\nabla_\theta \log P_\theta(x)=
\mathbb E_{q_\theta}\!\left[
\sum_{t\in\mathrm{actor}}\nabla_\theta\log q_\theta(a_t\mid h_t)
\;\middle|\;D_\gamma(A)=x\right].
$$

Thus weighting the actual sampled score by $R(D_\gamma(A))$ gives the
correct on-policy gradient in expectation, even with aliases. Replacing
that score by a favorite path's score is generally biased. For the same
decoder and common support, the KL chain rule also gives

$$
D_{\rm KL}(q_0\Vert q_1)=D_{\rm KL}(P_0\Vert P_1)+
\mathbb E_{x\sim P_0}D_{\rm KL}(q_0(A\mid x)\Vert q_1(A\mid x)).
$$

A token-path penalty can therefore spend its entire budget on how an
unchanged answer was spelled. A shared canonical bijection makes the
second term vanish. For a multi-turn interaction, include intervening
observations in the trajectory. The actor's likelihood ratio multiplies
only its action factors when the environment law is unchanged.

## Which equality the Bricken beam comparison needs

Within each beam, keep the sampled path for the [policy update](metadata-beam-policy-gradient.md#5-the-rollout-group-and-the-exact-estimator).
Across beams, name a common answer $x$ and score it in each admitted
state. With one canonical path per answer this means evaluating
$q_{\theta,b}(T_{\gamma_b}(x))$ separately. This cross-scoring operation
never replaces the action history of the originating rollout.

For example, let a fair beam bit $B$ reverse two public port labels,
$a=x\mathbin{\mathrm{xor}} B$. The actor always returns physical port
$x=0$. Both conditional encodings are unique. Yet $I(B;A)=1$ bit
and $I(B;X)=0$. An information reward computed on local IDs alone
would pay for a naming convention. Use a common physical answer or a
common semantic observation for the beam mixture. If identical target
IDs across beams are required, fix the answer's naming state across
beams and vary only the conditioning evidence.

## What to retain at collection

* Keep the immutable prompt and subsequent ID slices, actor positions,
  inserted observations, stop reason and per-action behavior log
  probabilities. Record the selected beam and any sampled selector
  decisions separately.
* Freeze or version the vocabulary, context tables, release cuts, initial
  reader state and sampling transforms. Reproduce the same action history,
  positions, serial suffixes, enclosure bindings and structural legal sets
  when rescoring. A sparse transition descriptor can replace an explicit
  mask. An interval alone is insufficient for arbitrary compound IDs.
* For [PPO](https://arxiv.org/abs/1707.06347) compute
  $\exp(\ell^{\rm new}_t-\ell^{\rm behavior}_t)$ at each recorded action
  using the specified policies and their actual normalizers. If a filter
  depends on logits, track support changes. An incompatible tokenizer
  update starts a different action space unless an exact transport has
  been established.
* Measure ID and state agreement, replayed behavior log-probability
  differences and complete-answer equality separately. With frozen
  parameters and matching numerics, same-action replay yields unit ratios.
  A file inverse alone cannot establish this.

These are research and interface requirements for [the common loader](metadata-beam-policy-gradient.md#6-one-loader-one-trainer).
No policy rollout or neural training result is reported here.

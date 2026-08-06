# Epsilon-conditioned coefficient-support probability

This note distinguishes three probability spaces that appear in MPSAE and
defines a possible two-sided coefficient-support objective. It is a research
proposal, not a silent change to the V1 baseline. In particular, the current
V1 specification says that sparse output routing receives supervision through
end-to-end reconstruction rather than target-derived support labels. Admitting
the objective below into a baseline therefore requires an explicit
configuration and comparison.

## Three probability spaces

The following objects can interact, but they are not interchangeable.

| Probability space | Random variable | Operational meaning |
| --- | --- | --- |
| Coefficient-support model | Which quadtree successors are live at epsilon | Reconstruction geometry |
| Token router | Which coefficient nodes a token writes to | Computational and representational sparsity |
| Token entropy model | Which public token ID occurs next | Compressed bitrate |

For coefficient document \(X\), quadtree edge \(e\), and magnitude threshold
\(\epsilon\), define

\[
L_e(X,\epsilon)
=
\mathbf 1[M_e(X)>\epsilon],
\]

where \(M_e\) is the maximum absolute coefficient below edge \(e\). Across the
data distribution,

\[
p_e(\epsilon)
=
P_X(L_e(X,\epsilon)=1)
=
P_X(M_e(X)>\epsilon).
\]

This is a survival function over coefficient magnitude with the same graph
shape as the coefficient quadtree. For the four successors of one parent, the
faithful categorical object has 16 outcomes:

\[
P(m\mid d,m_{\mathrm{previous}},\epsilon),
\qquad
m\in\{0,\ldots,15\}.
\]

A four-way softmax is not adequate because multiple successors can be live at
the same time. A 16-way softmax assigns probability to one observed four-bit
mask; four Bernoulli child marginals can then be derived from it.

Sampling epsilon makes a support loss a Monte Carlo estimate over magnitude
scales:

\[
\mathcal L_{\mathrm{support}}
=
\mathbb E_{\epsilon}
\left[
-\sum_e
L_e\log\hat p_e
+
(1-L_e)\log(1-\hat p_e)
\right].
\]

This objective measures output support geometry. It does not by itself charge
for token count, token entropy, or routing FLOPs.

## Softmax is a probability mass function, but not necessarily a code

Every finite softmax defines a probability mass function:

\[
a_j
=
\frac{\exp z_j}{\sum_k\exp z_k}.
\]

An attention head therefore admits the mathematical interpretation

\[
P(J=j\mid q,K)=a_j.
\]

Ordinary attention nevertheless uses these values deterministically:

\[
y=\sum_j a_jv_j.
\]

Usually no index is sampled, selected, transmitted, or scored against an
observed routing event. Consequently an attention softmax is a normalized
measure over keys, but it is not automatically a calibrated data likelihood,
a sparse execution policy, or an entropy code.

The operational distinctions are:

- a weighted sum uses a probability simplex as barycentric coordinates;
- sampling or hard selection turns it into a routing policy;
- scoring an observed selection with cross-entropy makes it a supervised
  conditional probability model;
- serializing the selection under the same probability law gives
  \(-\log_2 p\) an actual bitrate interpretation.

The same distinction applies to a softmax over VQ centers. A relaxed assignment
distribution is not yet a rate model. Once public token IDs are scored by

\[
P(t_i\mid t_{<i},\mathrm{header}),
\]

their ideal coded length is

\[
-\log_2 P(t_i\mid t_{<i},\mathrm{header}).
\]

No variational latent objective is required.

## Connecting support probability to token routing

Let \(r_{te}\) be a relaxed probability that token \(t\) writes to coefficient
edge \(e\). One possible differentiable union is

\[
\hat p_e
=
1-\prod_t(1-r_{te}).
\]

An epsilon-support objective can then pressure the router:

- missed live support requires some token to route to that edge;
- falsely predicted live support pressures tokens to stop writing there;
- dead subtrees can receive exact zero update after hard routing;
- live subtrees require sufficient routed coefficient magnitude.

This still does not make the representation terse. A decoder could match the
support field with many overlapping tokens. Terseness requires a separate rate
term or externally sampled budget:

\[
\mathcal L_{\mathrm{rate}}
=
\lambda
\left[
-\log_2 P(t_1,\ldots,t_B\mid\mathrm{header})
\right].
\]

Therefore

\[
\text{support likelihood}
\ne
\text{routing sparsity}
\ne
\text{bitrate}.
\]

They become coordinated only when token-induced writes generate the measured
support and the public token sequence is charged for its coded length.

## Operational codec meaning: a shared Morton-tree cursor

For MPSAE, the coefficient-support model becomes a codec only when it drives a
public serialization grammar shared by encoder and decoder. The missing state
is a deterministic Morton-tree cursor with an ordered traversal frontier.

The stream after its literal variable-length metadata prefix alternates between two event
types:

1. an interior-node event names the 4-bit liveness mask of the node's ordered
   successors at the selected epsilon or rate;
2. a live-leaf event carries the quantized coefficient-block payload.

A zero mask skips the complete subtree. Other masks append their live children
to the canonical Morton frontier. The decoder advances the identical state
machine, so a leaf payload has an implicit, unambiguous coefficient address.
No payload token has to encode an absolute destination, and no learned writer
has to expand one token over a dense document. Missing leaves synthesize as
exact zero.

The 16-way epsilon-conditioned mask distribution can entropy-code the branch
events. Its negative log likelihood then has a literal bit-length meaning.
Changing epsilon or terminating after a completed event prefix produces a
coarser or finer traversal of the same tree, which is the source of VBR and
progressive reconstruction. Merely predicting this distribution as an
auxiliary head does not save rate: compression begins only when the support
events control which leaf payloads exist in the public stream.

## Measuring the field before the encoder

For a causal coefficient prefix \(X_{\le i}\), an encoder-side support model can
predict a future or current graph:

\[
q_E(G_\epsilon\mid X_{\le i},\mathrm{layout}),
\]

where \(G_\epsilon\) is the ordered collection of successor masks at epsilon.
The target masks may come from later coefficients in the training document in
the same way next-token targets come from later text. This does not violate
causality provided target values never enter the encoder features or attention
mask.

This model answers:

> Given the coefficient document observed so far, how sparse and where should
> the remaining coefficient graph be at this magnitude scale?

It can be trained by ordinary held-out mask likelihood. Epsilon, depth,
previous mask, layout, and the causal coefficient state are conditioning
variables.

## Online ZTP policy and optional early-exit student

The codec never loads, reuses, transfers, or initializes from a support PDF
fitted on another dataset. Any offline coefficient-graph fit is evidence about
a dataset only and has no role in the codec policy. During optimization, the
authoritative zero-tree predictor is fitted online on the same coefficient
documents and mixture as the reconstruction policy.

At causal frontier position \(i\), the authoritative head reads the final
encoder hidden state and predicts the complete ordered successor-mask law:

\[
q_{\mathrm{deep}}
\left(
  m_i
  \mid
  h^{E,L}_{\le i},
  \epsilon,
  \mathrm{layout},
  \mathrm{rate}
\right),
\qquad m_i\in\{0,\ldots,15\}.
\]

Its target is the next successor mask computed from the current training
document at the sampled epsilon. Its likelihood is optimized jointly with the
codec. This is a conditional prediction head on the encoder backbone, not a
reference policy or a corpus-calibrated preprocessing rule.

An optional shallow student can be decoded at the encoder entrance:

\[
q_{\mathrm{shallow}}
\left(
  m_i
  \mid
  \operatorname{CausalAttention}
  (e^{E}_{\le i}),
  \epsilon,
  \mathrm{layout},
  \mathrm{rate}
\right).
\]

It is one causal attention head and one linear projection over the encoder
embedding stream. It is trained by a meta-loss against the stopped prediction
of the authoritative head, for example

\[
\mathcal L_{\mathrm{early}}
=
D_{\mathrm{KL}}
\left(
  \operatorname{sg}(q_{\mathrm{deep}})
  \;\|\;
  q_{\mathrm{shallow}}
\right).
\]

The stop-gradient prevents the full encoder from making its prediction worse
to accommodate the shallow student. The student first exists only as a
measured prediction. Once it is demonstrably calibrated, its sampled or hard
successor decisions may replace input chunks with public skip events before
the expensive encoder backbone, or prevent those chunks from receiving full
feature embeddings at all. The public frontier grammar still determines
addresses; neither head creates a dense support mask or a rectangular list of
all possible descendants.

This produces two separately measurable acquisition curves: how quickly the
full encoder learns the online support law, and how much of that law can be
recovered immediately from the embedding stream. Dataset changes simply
change the examples supplying both losses. They never select or transfer a
different fitted policy.

The first A/B experiment still projects every candidate coefficient row before
the shallow student makes this decision. Preventing dead descendants from being
read or projected would require a distinct streaming Morton traversal and fused
early-stop projection kernel. That counterfactual is intentionally deferred in
[`counterfactual-streaming-morton-embedding.md`](counterfactual-streaming-morton-embedding.md)
so sparse acquisition cannot be confused with the implemented encoder-backbone
context sparsity.

## Measuring the field after tokenization

The decoder has less information. Given header \(H\) and token prefix
\(T_{\le b}\), it can predict

\[
q_D(G_\epsilon\mid T_{\le b},H).
\]

There are two decoder-side graph objects worth separating.

### Cumulative reconstructed support

\[
G^{\hat X^{(b)}}_\epsilon
\]

is derived from the coefficient reconstruction after the first \(b\) tokens.
Comparing this with the input graph measures whether token prefix \(b\)
recovers the correct support geometry.

### Token-effect support

Define the coefficient effect of token \(b\) by

\[
\Delta_b
=
\hat X^{(b)}-\hat X^{(b-1)}.
\]

Its graph

\[
G^{\Delta_b}_\epsilon
\]

measures where that token actually changed the coefficient field at scale
epsilon. This is not recoverable from commitment loss, and final
reconstruction can hide it through dense cancellation between token effects.

Measuring both cumulative support and per-token effect support exposes:

- which target branches each token explains;
- whether tokens repeatedly overwrite the same support;
- whether dense token effects cancel into a sparse final result;
- whether early token prefixes recover consequential structure;
- whether later tokens add detail or redefine earlier semantics.

## A non-tautological consistency definition

Because \(T=E(X)\), the decoder token prefix is a compression of the encoder's
information. The correct relationship is not generally

\[
q_E(G\mid X_{\le i})=q_D(G\mid T_{\le b}).
\]

The two sides condition on different sigma-algebras. Under the induced joint
distribution, the decoder law is the information projection

\[
q_D(G\mid T)
\approx
\mathbb E[
q_E(G\mid X_{\le i})
\mid T
].
\]

Forcing samplewise equality can pressure the encoder to discard information
merely because the token stream cannot carry it. A more meaningful quantity is
the conditional-entropy gap

\[
\Delta H_\epsilon
=
H(G_\epsilon\mid T,H)
-
H(G_\epsilon\mid X_{\le i},\mathrm{layout}).
\]

Since the token stream is computed from the coefficient document, data
processing gives

\[
I(G_\epsilon;T\mid H)
\le
I(G_\epsilon;X_{\le i}\mid\mathrm{layout}).
\]

The gap measures support information discarded by tokenization at a stated
rate. Commitment loss only keeps a continuous latent near a quantized center.
Reconstruction loss only scores the final coefficient field. Neither directly
measures this retained conditional support information.

A practical two-sided score can report:

1. encoder-oracle negative log likelihood,
   \(-\log q_E(G_\epsilon\mid X_{\le i})\);
2. decoder-token negative log likelihood,
   \(-\log q_D(G_\epsilon\mid T_{\le b},H)\);
3. their excess cross-entropy;
4. cumulative reconstructed-support mismatch;
5. token-effect support coverage and excess.

The excess is rate-dependent and prefix-dependent. It can therefore answer
whether additional tokens actually transmit previously available support
information.

## When the objective is only a reparameterized reconstruction loss

For nonnegative scalars \(a\) and \(b\),

\[
\int_0^\infty
\left|
\mathbf 1[a>\epsilon]
-
\mathbf 1[b>\epsilon]
\right|
\,d\epsilon
=
|a-b|.
\]

Because the integrand is binary, its square gives the same integral. Thus a
uniformly integrated deterministic threshold mismatch between source and
final reconstructed subtree maxima is exactly an absolute-error loss on those
maxima. It has a different gradient presentation, but it is not a new
information-theoretic objective.

The construction becomes more than that identity when it models:

- conditional mask distributions rather than only deterministic maxima;
- sibling correlations through the 16-way mask law;
- encoder-prefix versus token-prefix conditional entropy;
- cumulative token-prefix recovery;
- per-token effect support and cancellation;
- entropy-coded public decisions.

These objects are not determined by final coefficient error alone.

## Gradient construction

Hard thresholding and hard maximum have discontinuous or sparse derivatives.
The source target can remain hard because it does not require gradient. A
decoder-side relaxation may use

\[
\widetilde M_e
=
\tau_M
\log
\sum_{j\in e}
\exp(|\hat x_j|/\tau_M)
\]

and

\[
\widetilde L_e(\epsilon)
=
\sigma
\left(
\frac{\widetilde M_e-\epsilon}{\tau_\epsilon}
\right).
\]

Cross-entropy, Brier score, or a sampled CDF score then supplies gradient to
the decoder coefficients and, through them, token embeddings and routers.
Sampling epsilon gives an unbiased Monte Carlo estimate of the configured
epsilon measure. Sampling depth and graph sections can similarly control
cost.

For an explicitly probabilistic decoder head, the model can emit 16-way mask
logits directly. Monotonicity across epsilon should come from one shared
magnitude or hazard parameterization; unrelated per-epsilon heads can predict
incoherent survival curves.

## Reasons not to install it indiscriminately

The objective is trainable, but several failure modes matter.

1. **Redundancy.** Final deterministic support mismatch integrated uniformly
   over epsilon reduces to subtree-maximum magnitude error.
2. **Shortcut noise.** Support alone ignores sign, phase, color, and exact
   magnitude. A decoder can place threshold-hugging coefficients in the right
   regions without reconstructing the field.
3. **Class imbalance.** Fine sections contain many dead edges. An unqualified
   Bernoulli average can learn an always-dead predictor.
4. **Threshold gaming.** Fixed epsilons invite coefficients immediately above
   or below those thresholds. Sampling and jittering epsilon reduces this.
5. **Cancellation ambiguity.** Dense per-token effects can cancel into a
   sparse final field. Whether this is bad must be stated rather than assumed.
6. **Teacher/student information mismatch.** The encoder coefficient prefix
   contains more information than the decoder token prefix. Symmetric
   samplewise KL can punish the encoder for knowing more.
7. **Rate omission.** Support agreement alone does not make tokens short or
   entropy-codeable.
8. **Routing admission.** Using target support as direct router supervision is
   an objective change relative to the current V1 contract and must be a named
   configuration rather than an implicit baseline mutation.

The support field is therefore best treated as a proper, coefficient-native
measurement and as a candidate auxiliary objective. Its strongest
non-tautological use is the rate-conditioned information gap between a causal
coefficient-prefix predictor and a token-prefix decoder, together with direct
measurement of the sparse effects produced by individual tokens.

## Implemented reusable auxiliary

The implementation is no longer owned by MPSAE and does not define a codec,
router, or token boundary. DFT supplies a generic packed causal auxiliary head
whose operands are residual states, document offsets, sequence positions,
selected query rows, and caller-defined conditioning tensors. It applies one
ordinary causal self-attention layer and a shared affine classification
projection. No coefficient or epsilon semantics exist in that DNN module.

The implemented auxiliary protocol exposes three causally aligned estimates:

- the final encoder residual predicts the 16-way successor mask;
- an optional encoder-embedding student distills that online estimate for a
  future early-exit policy;
- the decoder residual predicts the same target from the transmitted content
  prefix.

For completed scale rate \(r\), training records

\[
\Delta H_{\epsilon,r}
=
H(G_\epsilon\mid D_{\le r},H)
-
\operatorname{stopgrad}
H(G_\epsilon\mid E_{\le r},H).
\]

The decoder term and this stopped encoder-to-decoder information gap are
separately weighted. The latter cannot improve itself by degrading the encoder
estimate. Neither estimate currently changes which coefficient rows are
embedded or emitted; routed pruning remains a later, explicit ablation.

The spectral data module supplies the task semantics. Every packed Morton
coefficient chunk is treated as one local quadtree node. Its four contiguous
Morton subspans are the ordered successors. For document RMS \(s_X\), relative
threshold \(\epsilon_j\), row \(i\), and child \(c\), the observed bit is

\[
b_{ijc}
=
\mathbf 1
\left[
\max_{k\in\operatorname{child}(i,c)} |x_k|
>
s_X\epsilon_j
\right].
\]

The four ordered bits become one categorical target

\[
m_{ij}
=
\sum_{c=0}^{3} 2^c b_{ijc}
\in\{0,\ldots,15\}.
\]

These targets are scattered into the exact packed content-row order already
used by the encoder. The adjacent training context carries mask IDs,
validity, log-relative-epsilon conditions, document offsets, and positions.
It carries no raster, dense support plane, or padded descendant table.

The authoritative attachment reads final encoder residual states. An optional
second instance reads the encoder's packed input-embedding states and has the
identical output contract. The teacher is trained by categorical mask NLL:

\[
\mathcal L_{\mathrm{deep}}
=
-\log q_{\mathrm{deep}}(m_{ij}),
\]

and the early student is trained by

\[
\mathcal L_{\mathrm{early}}
=
D_{\mathrm{KL}}
\left(
\operatorname{sg}(q_{\mathrm{deep}})
\;\|\;
q_{\mathrm{early}}
\right).
\]

The loss lives in `src/losses`, independently of either model. SIT is one
configured consumer in
`sit_continuous_dragon_haar_morton_1472_epsilon_ztp_10min.json`; another model
can attach the same head and import the same loss without importing SIT or any
MPSAE source.

This first attachment is diagnostic and auxiliary. It does not yet delete
input rows, emit public frontier events, route sparse decoder writes, or claim
a decoder-side information-gap measurement. Those changes remain separate
named interventions after the online teacher and early student demonstrate
calibrated support prediction without reconstruction regression.

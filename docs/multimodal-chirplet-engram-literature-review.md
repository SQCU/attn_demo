# Multimodal chirplet vocabularies and DeepSeek Engram: literature and claims

Reviewed through **2026-09-29**. This is a research review and proposed
composition, not an implementation receipt or a replacement for this
repository's sequence specification. Citations refer to primary papers;
section and table locators identify the evidence supporting each claim.

The object under study is a **learned, sparse chirplet description with a
compact discrete vocabulary**, an autoregressive probability model over its
serialization, and **canonical DeepSeek Engram** lookup and contextual gating.
Generated descriptions reconstruct a surrogate through declared parametric
chirplet synthesis. Learning belongs in analysis, discretization, input
embedding, the sequence model, and the Engram tables. A bank of frozen
pretrained modality encoders or neural signal decoders is not a requirement.

The reviewed literature establishes several ingredients separately. It does
not establish an end-to-end scaling result for this entire chirplet-only
composition. Below, **reported** means a result or mechanism in a cited paper;
**derived** means an algebraic consequence worked out here; **proposed** means
an extension to investigate. An n-gram address need not have a prescribed
semantic interpretation: the questions are useful forward embeddings, useful
gradient updates, rate, loss, and elapsed time.

## 1. Claim-to-citation ledger

### Conditional memory and sparse signal descriptions

| Claim | Evidence and locator | What transfers, and what remains open |
| --- | --- | --- |
| **C01 — Reported.** Engram uses a surjective vocabulary projection, hashed suffix n-grams, and contextual gating. Its text projection reduces the effective 128k vocabulary by 23%. | **E1:** [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/html/2601.07372v2), Cheng et al., 2026; §§2.2–2.3, Appendix C. | Integer chirplet descriptions can supply the same interface. A multimodal coarsener is proposed here; the paper's measured projection is textual normalization. |
| **C02 — Reported.** Chirplets parameterize localized amplitude and phase, including frequency variation; adaptive decompositions approximate signals using weighted atoms. Projective chirplet constructions also address image structure. | **E2:** Mann and Haykin, [The Chirplet Transform: Physical Considerations](https://ieeexplore.ieee.org/document/482123/), 1995, DOI `10.1109/78.482123`; [authors' abstract and projective example](https://genesis.eecg.toronto.edu/chirplet/chirplet.html). | Supports a parametric atom family across signal domains. Does not establish a learned discrete multimodal vocabulary, natural-image compression frontier, or Engram gain. |
| **C03 — Reported.** A recent adaptive chirplet implementation combines normalized residual projection, parameter refinement, and GPU acceleration; it reports up to 7.38× acceleration over its CPU baseline. | **E3:** Kumar and Mann, [Toward a Stable and Deployable Adaptive Chirplet Transform: Residual Projection, Hybrid GPU Acceleration, and Multi-Channel Scalability](https://arxiv.org/html/2607.16629v1), 2026; reconstruction study and Table VI. | Supplies evidence on EEG, EMG, and radar examples. Table VI excludes atom-generation time; this is not an end-to-end analysis or pretraining speedup. Its search pipeline is a comparator, not a requirement to freeze a bank or abandon learned analysis. |
| **C04 — Reported.** Parametric signal synthesis can participate in neural training through automatic differentiation. | **E4:** Engel et al., [DDSP: Differentiable Digital Signal Processing](https://arxiv.org/abs/2001.04643), 2020; differentiable synthesis modules. **E5:** Mitcheltree et al., [SCRAPL: Scattering Transform with Random Paths for Machine Learning](https://arxiv.org/html/2602.11145v1), 2026; §§4.2–4.3, §5.2. | DDSP supplies the general gradient construction; SCRAPL includes chirplet synthesis examples. Neither supplies this discrete Engram codec. Citing DDSP does not adopt its harmonic/noise representation; citing SCRAPL does not add a wavelet atom bank to the proposed chirplet representation. |

### Learned discretization, serialization, and joint training

| Claim | Evidence and locator | What transfers, and what remains open |
| --- | --- | --- |
| **C05 — Reported.** FSQ bounds and rounds a few scalar coordinates into a finite Cartesian product of levels, using straight-through rounding and a reversible mixed-radix index. It requires no learned vector codebook. | **E6:** Mentzer et al., [Finite Scalar Quantization: VQ-VAE Made Simple](https://arxiv.org/html/2309.15505v1), 2023 / ICLR 2024; §2 and Appendix A. | Learned analysis can choose the partition while the output alphabet remains discrete. FSQ alone does not specify chirplet parameter charts, sparse atom selection, likelihood, or a gradient through a subsequent integer table index. |
| **C06 — Reported.** A straight-through estimator propagates a surrogate gradient through a hard decision. | **E7:** Bengio, Léonard, and Courville, [Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation](https://arxiv.org/abs/1308.3432), 2013; straight-through estimator discussion. | Enables a practical training construction. It is a biased estimator, not the ordinary derivative of rounding, hashing, sorting, or categorical sampling. |
| **C07 — Reported.** A discrete procedural description can be modeled autoregressively and decoded by its command semantics. | **E8:** Wu et al., [IconShop: Text-Guided Vector Icon Synthesis with Autoregressive Transformers](https://arxiv.org/abs/2304.14400), 2023; §§3.1–3.5. | SVG command serialization is a precedent for a decodable parameter language. It does not learn bitmap-to-chirplet analysis or demonstrate this memory architecture. |
| **C08 — Reported.** FSQ, causal register tokens, and nested dropout learn an ordered image description with usable prefixes from 1 to 256 tokens. | **E9:** [FlexTok: Resampling Images into 1D Token Sequences of Flexible Length](https://arxiv.org/html/2502.13967v1), 2025; §3. | Motivates learned progressive descriptions and prefix training. The published VAE and rectified-flow decoder are external codec components; they are not part of the proposed analytic chirplet decoder. Short prefixes need not preserve all image detail. |
| **C09 — Reported.** Motion can be quantized with FSQ and modeled autoregressively; model size, vocabulary size, and training data have a measured joint scaling relationship. | **E10:** Lu et al., [ScaMo: Exploring the Scaling Law in Autoregressive Motion Generation Model](https://arxiv.org/pdf/2412.14559), CVPR 2025; §4, especially §4.3 and Eq. 8. | Directly relevant to vocabulary–backbone–data allocation. Its motion VAE and frozen T5 conditioning are not required here. Its fitted loss is normalized against a reference distribution, not raw perplexity; its coefficients do not transfer automatically to chirplets or Engram. |
| **C10 — Reported.** Text, vision, and audio can be represented as discrete vocabularies inside a shared autoregressive framework, including factorized code inputs and outputs. | **E11:** Meituan LongCat Team, [LongCat-Next: Lexicalizing Modalities as Discrete Tokens](https://arxiv.org/html/2603.27538v1), 2026; discrete-native framework and vision/audio tokenizer sections. | Demonstrates a multimodal discrete interface. Its hierarchical RVQ and paired neural codec components differ from the proposed chirplet-only representation and analytic synthesis. It is not evidence of canonical Engram gains on chirplet codes. |
| **C11 — Reported.** Joint speech tokenizer/LM training carries both integer FSQ IDs and quantized floating-point vectors; the latter permit gradients into tokenization. | **E12:** [End-to-End Training for Discrete Token LLM based TTS System](https://arxiv.org/html/2606.09234v1), 2026; §2.1, §3.1.2, Table 4. | A concrete precedent for the two carriers in §4 below. Joint training occurs in stage 1; later stages freeze components. Table 4 reports token entropy 11.363 bits and adjacent-token mutual information 2.55 bits for RM+FM+LM on LibriTTS: useful evidence of learnable local dependence, not an Engram measurement. Its speech decoder stack is not adopted. |
| **C12 — Reported.** Naive joint tokenizer/AR optimization can improve prediction accuracy while degrading reconstruction and code utilization; reconstruction from AR predictions can repair this behavior. | **E13:** [End-to-End Autoregressive Image Generation with 1D Semantic Tokenizer](https://arxiv.org/pdf/2605.00503), 2026; §3.2 and Table 1. | In the reported L model comparison, vanilla joint training moves AR accuracy from 11.8% to 30.2% while rFID worsens from 1.09 to 4.92; APR gives rFID 1.02. Motivates measuring representation fidelity alongside predictability. This is not proof that FSQ inevitably collapses; the paper uses a different neural tokenizer/decoder. |

### Native multimodal learning and scaling

| Claim | Evidence and locator | What transfers, and what remains open |
| --- | --- | --- |
| **C13 — Reported.** Gemma 4 12B trains from scratch without separate vision/audio encoders, projecting RGB patches and raw audio chunks into the backbone. | **E14:** [Gemma 4 Technical Report](https://arxiv.org/html/2607.02770v1), 2026; §2.3 and Table 1. | Supports learning the input transform with the sequence model. Its 48×48×3 image patches and 40 ms, 16 kHz audio chunks are continuous inputs, not a reported generative discrete chirplet vocabulary. Per-layer embeddings in the smaller E2B/E4B variants are not a 12B Engram analogue. |
| **C14 — Reported.** Removing a pretrained visual encoder changes compute-optimal model/data allocation; a fitted frontier predicts eventual crossover. | **E15:** Chen et al., [How Far Are We from Removing the Visual Encoder? Scaling Laws for Encoder-Free Multimodal Pretraining](https://arxiv.org/html/2609.35457v1), 2026; §§2–3, Appendices B–C. | Eleven MoE sizes compare continuous patch projection with a fixed-size, pretrained, jointly trained ~400M SigLIP2 encoder. The 6.1×10²¹ FLOP crossover is extrapolated beyond measured budgets, conditional on the fit, fixed encoder size, and shared irreducible-loss assumptions. The objective is image-conditioned text loss, not image-code generation. |
| **C15 — Reported.** Native early fusion and late fusion trained from scratch have similar loss–compute frontiers; early fusion also has measured runtime/memory advantages in the studied settings. | **E16:** Shukor et al., [Scaling Laws for Native Multimodal Models](https://arxiv.org/pdf/2504.07951), ICCV 2025; scaling study, Fig. 4, and Fig. 11. | Evidence across 457 models supports trainable native inputs and learned routing rather than prescribing which expert a modality must use. Different encoder initialization and compute accounting distinguish this comparison from E15. Neither study demonstrates discrete multimodal Engram. |

## 2. The proposed chirplet description language

**Proposed composition, not a reported system.** Let a learned analysis
transform produce a variable-size description of a declared input field:

$$
A_\theta(X)=\{(\eta_j,a_j)\}_{j=1}^{K}.
$$

One illustrative, dimension-generic complex chirplet family is

$$
\chi_{\eta_j}(r)=
\exp\!\left[-\tfrac12(r-\mu_j)^T A_j(r-\mu_j)\right]
\exp\!\left[i\left(\omega_j^T(r-\mu_j)
 +\tfrac12(r-\mu_j)^T C_j(r-\mu_j)\right)\right],
$$

$$
X'(r)=\operatorname{Re}\sum_{j=1}^{K}a_j\chi_{\eta_j}(r).
$$

Here `r` contains declared support coordinates, `A_j` is positive definite,
`C_j` is symmetric, and complex `a_j` supplies the value lanes. Learned
parameter charts can enforce these constraints, for example by a Cholesky
parameterization of `A_j`. Complex phase supplies oscillatory primitives;
the support rank still has to be declared. The imaginary component does not
make a high-dimensional domain disappear.

Analysis and parameter discretization can be trained jointly with the
backbone. Synthesis evaluates the parameterized atoms; it need not be a
separately pretrained neural decoder. This is the gradient-through-synthesis
ingredient supported by C04, composed with learned quantization in C05.
Extreme sparsity at a specified fidelity is a measured objective, not a
guarantee for every field.

### Still images as a rendered-time limit

Distinguish **support coordinates**, **serialization position**, and
**displayed time**. For a still image, a declared `t_func` can integrate the
analysis-time coordinate and assign every contribution to one displayed
time `tau_0`. For example,

$$
I(s;\tau_0)=\operatorname{Re}\sum_j a_j
\int w(u)\chi_{\eta_j}(s,u)\,du.
$$

The integral is a declared synthesis functional, not an additional learned
image decoder. A separable, normalized temporal Gaussian approaching a point
mass gives a distributional limit of the same construction. Ordinary still
rendering can use finite parameters without taking this limit. A looping
sequence instead declares a periodic displayed-time law; audio declares its
sample-time law. None equates token position with physical time.

Graph signals require declared graph support and a coordinate chart or
evaluation operator. This proposal does not assume that a Euclidean chirplet
automatically respects arbitrary graph topology. The common object is the
serialized atom description plus its declared synthesis semantics.

### Compact alphabets without enormous whole-atom IDs

An atom need not be one ID from the Cartesian product of every location,
scale, orientation, chirp, phase, amplitude, and precision. Factorized fields
and progressive digits can keep the elementary alphabet small:

```text
header(support, boundary, parameter charts, synthesis law, ordering)
atom(coarse placement, envelope, phase/chirp, complex amplitude)
atom(...)
refinement(atom reference, parameter field, precision digits)
...
EOS
```

This is a grammar sketch, not an alternate repository serializer. Parameter
fields refer to chirplets throughout; no second atom family is introduced.
Exact structural operands and references must remain decodable. Quantized
value fields can be progressively refined. Every header, reference, length,
digit, and residual required for reconstruction counts toward rate.

FSQ can quantize bounded parameter coordinates in small groups. If group
levels are `L_1,...,L_d`, its packed alphabet has size

$$|V_{\mathrm{group}}|=\prod_{i=1}^{d}L_i.$$

Group factorization trades a smaller output alphabet against more prediction
positions. A learned input embedding may combine a hard code's coordinates
without materializing a huge independent embedding matrix for whole atoms.
Prediction can likewise factorize fields, provided the declared conditional
factorization accounts for every field and gives a normalized probability.

Parameter decoding and synthesis reconstruct `X'` deterministically from
the description. Lossy quantization does not give a bijection back to `X`.
Overlapping chirplets can also give different descriptions of the same
rendered field. Canonical syntax/order avoids gratuitous code aliases; it
does not prove that the atom decomposition is unique.

## 3. Coarsening and serialization for Engram addresses

**Proposed.** Separate the full reconstruction vocabulary `V` from the address
vocabulary `V'`. A deterministic surjection `P: V -> V'` can discard some
precision for memory lookup while preserving full IDs in the emitted
description. For a field-tagged digit, one possible map is

$$
P(f,\ell,b)=(f,\ell,\lfloor b/2^r\rfloor).
$$

The field tag `f` and precision level `ell` identify parameter semantics;
they are not a modality selector. Structural opcodes may map identically.
The codomain is the image of the map, making surjectivity explicit. Learned
analysis determines which signals land in these quantization cells; this
does not require deciding which cell represents the same event across
speakers or camera trajectories.

```text
full IDs C ──> parse parameters ──> chirplet synthesis ──> X'
        └──> P(C) ──> 2/3-gram hashes ──> Engram rows ──> contextual gate
```

Only the address branch is coarsened. Fine reconstruction information and
fine output labels remain available. Coarsening changes parameter sharing,
hash load, and empirical address frequencies; it is not free compression
of the emitted description. Joint learning of discrete `P` would need its
own surrogate or discrete optimization mechanism. The initial composition
can use a deterministic map while learning the analysis that feeds it.

Serialization determines which dependencies a 2-gram or 3-gram table can
represent directly. Atom-adjacent fields expose within-atom structure;
aligned refinement digits expose precision transitions; spatial/temporal
linear extensions expose nearby support. These are hypotheses about loss
and speed, not requirements for a human-interpretable lookup entry.

C08 motivates progressive training at **valid description prefixes**:
complete atom records or refinement boundaries, not arbitrary truncation
inside an undecodable field. Learned ordered slots can acquire useful prefix
structure. Their selection/permutation gradients are separate from FSQ
rounding gradients. Prefix order also need not restrict support selection
to depth truncation: sparse support and ancestry closure are distinct
operands.

Within this repository, experiments must use the existing temporal
availability/refinement/Morton linear extension and its declared metadata.
The alternatives above identify literature questions, not permission to
introduce a competing ordering implementation.

## 4. Two distinct gradient questions

### Engram table gradients: the same mechanism as text IDs

For discrete description IDs `c_t`, canonical input-ID lookup has

$$
g_{t,n}=(P(c_{t-n+1}),\ldots,P(c_t)),\qquad
j_{t,n,k}=\varphi_{n,k}(g_{t,n}),\qquad
e_{t,n,k}=E_{n,k}[j_{t,n,k}].
$$

The retrieved heads are concatenated. E1's gate uses the current hidden
state as query, projected memory as key/value, normalized similarity, and
a sigmoid; a short causal depthwise convolution refines its contribution:

$$
k_t=W_K e_t,\quad v_t=W_V e_t,\quad
\alpha_t=\sigma\!\left(
\frac{\operatorname{RMSNorm}(h_t)^T\operatorname{RMSNorm}(k_t)}{\sqrt d}
\right),\qquad \widetilde v_t=\alpha_t v_t.
$$

This uses the input description IDs at selected backbone layers, retaining
the paper's addressing interface and contextual fusion. Integer hidden-state
codes are not substituted for those IDs.

**Derived.** The gradient into a particular table row is simply

$$
\frac{\partial\mathcal L}{\partial E_{n,k}[r]}
=\sum_{t:j_{t,n,k}=r}
\frac{\partial\mathcal L}{\partial e_{t,n,k}}.
$$

Repeated addresses, including hash collisions, accumulate row updates. This
is the same gather/scatter-add derivative used with character or BPE IDs.
There is no derivative of the integer hash in this calculation. “Only
selected rows receive a data gradient” does not by itself imply sparse
optimizer state or zero update cost for all other rows; those depend on the
optimizer and implementation.

For the gated contribution `y = alpha(h,e) W_V e`, with upstream gradient
`g = partial L / partial y`, the local derivative is

$$
\frac{\partial\mathcal L}{\partial e}
=\alpha W_V^T g
 +(g^T W_V e)\nabla_e\alpha.
$$

The gate trains through both value and key paths, and through the query into
`h`. Subsequent convolution/residual operations contribute ordinary chain
rule terms. Gating makes retrieved values trainable and contextual; it does
not supply a derivative with respect to an integer address.

### Learned analysis gradients: retain a quantized vector carrier

Let `u` be learned bounded scalar coordinates. The FSQ-style estimator is

$$
q=u+\operatorname{stopgrad}(\operatorname{round}(u)-u),\qquad
c=\operatorname{pack}(\operatorname{round}(u)).
$$

`q` has hard rounded values in the forward pass and a surrogate gradient
into `u`. `c` is the integer grammar/lookup carrier. A trainable input map
`F_psi(q)` and parameter decoding/synthesis from `q` provide paths back into
analysis. C11 is a concrete two-carrier precedent. Floating-point storage
of a hard quantized vector is not a soft prompt or a distribution over IDs.

An ordinary `Embedding(c)` updates its table but does **not** propagate into
the network that produced `c`. Casting the ID to floating point does not
repair this. A differentiable quantized-coordinate embedding or an explicitly
specified surrogate embedding path is required for that upstream objective.
The Engram address can remain hard throughout: its table gradient remains
exact for the selected rows, while analysis receives a surrogate gradient
through its other paths.

Similarly, cross-entropy with a detached integer target does not differentiate
through target selection. Reconstruction from generated categorical tokens
requires an estimator or relaxation through the sampling decision before
parameter synthesis; C11/C12 supply precedents. Hard atom counts, inclusion,
permutations, and discrete coarsener updates each need explicit treatment if
they are to be learned. A scalar loss expression alone does not establish
those gradient paths.

## 5. Autoregressive decoding, perplexity, and rate

The [sparse grammar analysis](metadata-access-relations.md#5-an-exact-grammar-for-an-ordinary-causal-lm)
derives causal decodability before fitting a model. The separate
[vocabulary analysis](metadata-vocabulary-gradients.md) treats BPE,
conditional legal alphabets and gradients through the LM output head.

**Derived.** For a complete grammatical description `C=(c_1,...,c_L)`,

$$
p_\phi(C)=\prod_{t=1}^{L}p_\phi(c_t\mid c_{<t}),\qquad
\operatorname{PPL}(C)=
\exp\!\left[-\frac1L\sum_{t=1}^{L}\ln p_\phi(c_t\mid c_{<t})\right].
$$

Header operands, references, refinements, and EOS participate. If illegal
continuations are masked, probability must be normalized over the permitted
continuations; termination also needs a defined policy. These requirements
allow AR generation, procedural decoding, and a calculable description
likelihood without a learned neural signal decoder.

This is probability of a **discrete description**, not a density over raw
continuous tensors. Code aliases can synthesize the same field; a field
likelihood would sum their probabilities and specify any residual or
observation law. A distribution over quantized reconstruction cells is also
possible, with its cell semantics declared. Neither is obtained merely by
calling token perplexity “signal perplexity.”

The ideal entropy-coded description length is

$$R(C)=-\log_2 p_\phi(C).$$

Compare vocabularies using total bits, actual serialized bytes, prediction
positions, and fidelity at a fixed declared task. Raw token perplexities are
not directly comparable when digit grouping, atom grammar, or precision
changes. An output vocabulary and an Engram address vocabulary have different
costs: the former affects prediction heads and sequence length; the latter
affects table sharing and lookup traffic.

A small alphabet alone does not imply greater information density. A
physically stored byte carries at most eight bits; “more bits per byte of
token” should mean better use of that capacity, or fewer bytes/positions for
the same declared fidelity. Compact atom descriptions can improve this
quantity, but every synthesis operand and side channel must be counted.
Adjacent-token mutual information, such as C11's measurement, describes
local dependence; it does not by itself predict an Engram speed or quality
gain.

### Joint learning must retain the declared task

A proposed objective can combine model likelihood, coefficient fidelity,
rate/support cost, and optional progressive synthesis diagnostics:

$$
\mathcal L=
\lambda_{\mathrm{AR}}[-\log p_\phi(C)]
+\lambda_{\mathrm{coef}}D_{\mathrm{declared\ coefficients}}
+\lambda_{\mathrm{sparse}}R_{\mathrm{support}}
+\lambda_{\mathrm{synth}}\mathbb E_m
 D_{\mathrm{after}\ S}(X,S(C_{\leq m})).
$$

This is an objective template, not a claim that all discrete choices have
exact derivatives. When analysis also changes the description, decreasing
NTP loss alone can make the target easier by throwing information away; C12
is an empirical warning. Retain support/value fidelity and compression
fidelity independently of predictability. Prefixes `m` must remain valid
and use the declared support-selection law.

For `attn_demo`, primary model error belongs to the source-authoritative
coefficient representation, with support, values, and rate measured there.
An analysis or quantization comparison to a supplied field can report
**error after chirplet synthesis** against that declared acquisition
representation. This does not promote raster pixels or waveform samples
into universal ground truth. Nonorthogonal chirplet dictionaries do not
inherit Parseval equivalence from an orthonormal transform.

## 6. Scaling evidence and the remaining empirical question

**Reported for text, E1 §§3 and 6.4:** the fixed-budget MoE/Engram allocation
curve is U-shaped; the studied optimum assigns roughly 20–25% of inactive
capacity to Engram. A separate memory-size sweep improves validation loss.
The 100B-table host-offload result is **inference**: Table 4 reports an H800
throughput penalty up to 2.8%. Training instead uses GPU-sharded tables and
all-to-all row/gradient exchange. These observations are not a chirplet
training-time law.

The model/data/vocabulary frontier in C09, native-input comparisons in
C13–C15, and text memory allocation address different budget questions.
No published coefficient or optimum cited here can be multiplied into a
law for the combined system. In particular, encoder-removal crossover is
not evidence of a chirplet-code or Engram crossover.

**Proposed research questions:** at fixed declared coefficient fidelity and
full description rate, does allocating memory to 2/3-gram tables improve
loss reached per second? How does this depend on code factorization,
coarsening, progressive precision, table size/head count, active backbone
capacity, data, and sequence length? The comparison holds the complete
task and decoding functional fixed; it does not select an architecture
because lookup entries look semantically correct.

For speedrun-style evidence, the elapsed-time boundary must include the
learned analysis/quantization path when it runs in training, packing,
embedding, hash/gather, gradient accumulation and optimizer work,
communication, the prediction head, and required synthesis losses.
Precomputed analysis is a different cost regime and must disclose its cost.
Report time to a fixed quality/rate target, descriptions or documents per
second, and held-out code loss with its tokenizer version. Token/s alone
rewards vocabulary choices that create more positions.

Deterministic input IDs make teacher-forced addresses available ahead of
backbone execution. AR generation only knows an address once its new input
ID exists; learned on-the-fly analysis likewise precedes address availability.
For fixed maximum order/head count, each position retrieves a bounded
number of rows, but optimizer memory, collisions, bandwidth, and access
distribution remain empirical costs. Text's access distribution need not
match a chirplet grammar's distribution.

The missing result in this reviewed set is therefore specific: **a jointly
learned chirplet-only description language, analytic reconstruction,
normalized AR likelihood, and canonical Engram, evaluated with complete
gradient and elapsed-time accounting across vocabulary and memory scales**.
The absence of that result in these papers is not a claim that the separate
ingredients are unavailable or that an external pretrained codec is needed.

## 7. Relationship to the current repository

The current production path uses metadata RVQ tokens and continuous basis
coefficient embeddings through the shared SiT model. Its default neural
patch contains **eight coefficient locations**; a coefficient row or a
digit in the proposed grammar is not automatically an attention token.
Current joint acceptance includes Haar images alongside chirplet sources.
This note's chirplet-only discrete AR research scope does not relabel that
implementation as already discrete, autoregressive, or Engram-equipped.

Any future realization belongs behind the existing shared coefficient
boundary in `src/data/header.py` and production embedding owner
`TaskBasisSpectralTokenizer`. Field semantics and synthesis are declared
operands, not inferred modality routes or source-specific neural models.
This document introduces no alternative serializer, evaluator, model, or
production telemetry contract.

The governing local documents are:

- [Representation ontology and metric authority](representation-ontology-and-metric-authority.md).
- [Literal metadata/coefficient sequence specification](literal-metadata-coefficient-sequence-revision-plan.md).
- [Chirplet rate and autoembedding authority history](chirplet-rate-autoembedding-authority-history.md).

The ledger's **E1–E16** identifiers are stable citation keys for this review;
**C01–C15** identify corresponding claims. Later evidence can extend the
ledger without turning the derived or proposed composition into a reported
result.

The proposed code samples and corresponding figures are specified in the
[chirplet–Engram demonstration plan](chirplet-engram-demonstration-plan.md).
The first local [natural-image codec measurement](../reports/2026-09-29-natural-image-chirplet-codec.md)
now supplies empirical evidence for learned spatial chirplet descriptions and
finite scalar-code rate/fidelity on uniformly sampled media frames. It measures
the codec prerequisite before Engram or autoregressive sequence learning.

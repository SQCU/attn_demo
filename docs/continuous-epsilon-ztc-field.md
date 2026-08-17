# Continuous epsilon/ZTC field contract

This note is the theorem and review contract for the epsilon/ZTC field used by
the sparse multi-LOD tokenizer. It is not a probe-only proposal. The selected
model configuration controls both analysis-side A routing and synthesis-side B
routing.

## The conjecture, stated correctly

Let `x` be an image represented by an ancestor-closed Morton coefficient tree.
For every visited row `r` and ordered child span `j`, define

```text
tau_x(r,j) = log(max_{c in child(r,j)} |c| / RMS(x)).
```

Then the exact epsilon/ZTC decision is

```text
S_x(r,j; epsilon) = 1[tau_x(r,j) > log(epsilon)].
```

On the target image distribution, a common causal estimator applied at A and B
can learn the critical field `tau_x`, encode its image-wide regularities in a
short RVQ program, and consequently generate ancestor-closed routes whose
sparsity distribution converges to the ground-truth coefficient sparsity
distribution.

This entails three different claims:

1. The field is causally computable.
2. Field accuracy implies route and sparsity accuracy.
3. The field distribution admits a short code and can be found by optimization.

Morton serialization nearly proves the first. The second has ordinary error
bounds. Only the rate-distortion and SGD portions remain genuinely statistical.

## Lemma 1: Morton causal serialization

The header supplies image geometry, hierarchy depth, coefficient serialization,
document scale statistics, and the mapping from parent ordinal to child
ordinals. The coefficient stream is ordered coarse-to-fine and Morton-minor.
It is therefore a topological ordering of the tree dependency graph.

Inductively:

1. Root geometry is known from the header.
2. Every visited parent is encountered before any descendants it might admit.
3. Its four child spans are contiguous and have deterministic ordinals.
4. The routing decision can be evaluated before loading the next scale's child
   blocks.
5. Rejected children and their descendants require no values, addresses,
   embeddings, or masks.
6. Accepted child addresses can be generated arithmetically and remain Morton
   ordered.

Thus sparse traversal uses `O(K)` stored or visited rows even when dense
capacity `D` is inexpressibly large. Random arrival plus a footer destroys this
property: it requires buffering, a second pass, or an `O(D)`/`O(K)` permutation
description before anything can be safely skipped.

## Lemma 2: the critical field is a sufficient statistic

A binary ZTC classifier trained at one trainer-selected `epsilon_0` observes
only

```text
1[tau > log(epsilon_0)].
```

That discards where `tau` lies on either side of the threshold. Edges with
`tau=1` and `tau=10` have identical labels at `log(epsilon_0)=0`, but differ at
every requested threshold between 1 and 10. No amount of optimization at the
single binary task distinguishes them.

The continuous critical value `tau` determines every possible binary decision.
It is therefore a sufficient representation of the complete threshold-indexed
deterministic support law. The positive precision term adds calibrated
uncertainty:

```text
logit(r,j; epsilon) = p_rj * (predicted_tau_rj - log(epsilon)), p_rj > 0.
```

This is analytically monotone in epsilon. Independent binary heads do not
guarantee monotonicity or mutual consistency.

## Lemma 3: the field is available to the pre-encoder

The row operand contains the four contiguous coefficient spans used to define
its target. Document RMS and scale normalization are header or prefix
quantities. If the coefficient embedding has full column rank, and its hidden
width is at least its fixed physical brick width, then the embedding has a left
inverse on coefficient space. Consequently absolute value, child-span maximum,
normalization, and `tau` remain deterministic functions of the embedding.

A shallow network can constructively approximate these functions:

```text
|a| ~= GELU(a) + GELU(-a)
max(a,b) = (a + b + |a-b|) / 2.
```

Repeated pairwise maxima recover each child-span maximum. The causal head is
not being asked to hallucinate unseen future pixels; it learns a compact
approximation to a statistic already present in the ordered operand. This is
why Morton ordering provides roughly 80 percent of the realizability argument.

## Lemma 4: exact fields produce exact sparse trees

Assume A or B emits the exact field. The root route is known from the header
and root field. Inductively, assume the generated route equals the ground-truth
route through depth `d`. Every active depth-`d` row is then the correct row with
the correct ordinal and prefix. Evaluating its exact four-child field produces
the correct depth-`d+1` successor mask. Rejected descendants are absent on both
sides; accepted children receive identical generated ordinals. Therefore the
complete generated ancestor-closed tree equals the ground-truth epsilon/ZTC
tree at every depth.

Because A and B invoke the same estimator function and field-to-mask lowering,
this proof applies identically to encoder and decoder routing. Their different
losses do not alter the induction.

## Lemma 5: approximate field error bounds sparsity error

Let `u = log(epsilon)`. For any `delta > 0`, a support disagreement requires
either

```text
|predicted_tau - tau| > delta
```

or

```text
|tau - u| <= delta.
```

Therefore

```text
P(predicted_S != S)
  <= P(|predicted_tau - tau| > delta) + P(|tau-u| <= delta).
```

The first term is estimator error. The second is the ground-truth epsilon-margin
mass. If the density of critical values near `u` is bounded by `C`, the margin
contribution is at most approximately `2*C*delta`.

For flat edge counts, the absolute retained-count error is bounded by the
number of edge disagreements. Trees require a stronger weighted version: a
false-negative parent may suppress an entire descendant subtree, so its cost
must be weighted by descendant row count or coefficient energy:

```text
E_FN = sum_{e in false negatives} W_e.
```

This is why 95 percent raw edge accuracy can still be catastrophic. The proof
object includes subtree-weighted false-negative error, not only average
classification accuracy. For naturally sparse fine-scale branching, expected
descendant amplification is bounded. The dragon's detailed regions make this
bound less favorable locally, which is precisely why it is a useful exotic
case.

## Lemma 6: sampled continuous loss has the right population optimum

Binary cross-entropy is a proper scoring rule. Sampling all historical anchors
plus continuous log-uniform epsilon values estimates the integrated field risk:

```text
E_{x,r,j} E_{u~q(u)} BCE(p*(predicted_tau-u), 1[tau>u]).
```

Unlike single-threshold supervision, every critical location affects a range
of sampled epsilon values, contradictory nonmonotone labels cannot arise from
the parameterization, A and B outputs occupy the same metric space, and B
supervision can be detached and applied to A without translating
representations. At the realizable population optimum, the estimator reproduces
the field up to calibrated transition precision.

This does not prove that arbitrary SGD reaches the optimum. Stable optimization
still requires corpus-supported initialization, codebook use without collapse,
bounded gradients, and empirical descent. Serialization proves realizability
and coherent supervision; it cannot prove a nonconvex optimizer theorem.

## The genuinely statistical short-code lemma

Morton ordering proves that the field can be decoded causally. It does not
prove that every possible field fits in six tokens. Six 256-way RVQ stages
provide 48 nominal bits and can select among `256^6 = 2^48` field programs.
Arbitrary four-edge fields over `N` rows number roughly `2^(4N)`. A fixed
six-token codec cannot represent them universally.

The necessary distributional premise is

```text
R_D(delta) <= 48 bits,
```

where `R_D` is the rate-distortion function of image support fields under a
subtree- or energy-weighted distortion. This is measurable through an RVQ
stage-count/rate sweep. It is not implied by JPEG size.

## Three different kinds of compression

There are at least three distinct description lengths:

1. File-format description length.
2. Neural coefficient-value description length.
3. ZTC support-field description length.

They need not correlate. A tiny procedural seed can generate pseudorandom
fine-scale support. The file is short, but unless the seed or its consequences
are available in the causal header or prefix, a bounded neural estimator may
find the support unpredictable. A JPEG may be short because JPEG's DCT basis,
quantization, and entropy coder match it. That does not imply that its
Haar/Morton critical field has a short neural code.

Conversely, coefficient amplitudes may be difficult to encode in a small
autoencoder latent while their support geometry is trivial: unpredictable
values confined to one compact family of Morton subtrees. The neural latent
must preserve the values; the ZTC code only describes where significant values
occur across epsilon. The field estimator compresses the geometry of
significance, not the image content.

## Difference from mid-residual sparse attention

A mid-stream sparse-attention mechanism assumes all `N` tokens already exist.
It may reduce attention from `O(N^2)` to approximately `O(N*k)`, but ordinarily
retains all input embeddings, `N` residual rows, Q/K/V projections, per-row
normalization, FFN or MoE routing, activation storage, and the decoder's output
topology. It sparsifies interaction edges.

The epsilon/ZTC mechanism sparsifies represented data objects after the
necessary shallow A pass. Every retained ground-truth sparse coefficient row
is projected once so A can decide its causal successors; this cannot itself be
skipped without a streaming coarse-to-fine embedding kernel. Rejected rows do
not enter the expensive encoder backbone, latent sequence, B decoder backbone,
or output projection, and absent output subtrees never become tensors. It
sparsifies backbone sequence cardinality and topology without pretending that
the decision can precede its own input embedding.

A naive token-pruning mechanism sits between those cases: it may reduce later
residual length, but only after paying to produce the tokens, and it usually
lacks a decodable coefficient-tree address program. The mechanisms are
complementary:

```text
ZTC sequence reduction
  + sparse attention among retained rows
  + sparse MoE FFNs.
```

Only the first solves the case where dense `N=D` cannot be materialized at all.

## Configuration and execution authority

The authority is one `epsilon_ztc_field` model selection:

```text
configs/sit_continuous_model_default.json
  -> codec/sit_continuous_configuration.py:
       epsilon_ztc_field_config_from_mapping
  -> src/dnn/modules/spectral_image_tokenizer_config.py:
       ContinuousSITConfig.epsilon_ztc_field
  -> src/dnn/modules/sparse_multilod_sit.py:
       two EpsilonZTCFieldEstimator instances built from the same config
```

Both exact sites invoke `EpsilonZTCFieldEstimator.forward_counted` with a
`PackedEpsilonZTCSequence` and lower its quantized continuous field through
the same stable counted route operation:

- A operates before the encoder backbone over the geometry-header-first
  coefficient embedding stream. Its selected counted rows are the only rows
  admitted to the encoder backbone.
- B operates after the encoder over the same geometry-header-first causal
  latent stream. Its selected counted rows are the only rows admitted to the
  decoder backbone and public reconstruction.

The estimator forward has no A/B role flag and no role-specific branch. A and B
may own separate parameters, but their architecture, config, operand, result,
RVQ program, and field-to-mask operation are identical. Roles exist only in
loss construction. The five-minute probe calls the same module twice by
replacing only `sequence.states` from embedding states to final states.

Sparse multi-LOD construction requires this selection. The retained categorical
epsilon-successor probes remain independently measurable auxiliary objectives;
they are not allowed to author A or B routes, replace the continuous field, or
change the coefficient reconstruction target. There is no exact-prefix teacher
forcing, exception row, dense validity mask, or correction stream.
Perplexity-controlled GT/model meta-sampling remains the declared curriculum:
when model decisions are selected, their mistakes define the visited tree and
receive missed/excess support and coefficient gradients. Deeper detail is
withheld by data-resolution admission, not by silently replacing early model
decisions with ground truth.

## Estimation, sampling, publication, and scheduling are separate verbs

The executable contract is the following composition:

```text
source carrier
  -> shallow coefficient projection
  -> estimator(states, coordinates) = continuous critical-epsilon field
  -> RVQ(field) = sampled compact field program
  -> sample(field PDF, epsilon, RNG, cap operands) = successor selections
  -> compact(source carrier, selections) = executed carrier
  -> [field-program prefix, executed content rows]
  -> ordinary causal transformer
```

`sample` is a higher-order hardware operation.  The configured edge law and
document-rate law are function objects; their device tensor operands are an
opaque captured product.  As with a FlexAttention `mask_mod`, the compiler
evaluates the law only at visited sparse coordinates.  The implementation
never materializes a mask over possible Morton addresses and never changes the
traversal ABI when another rate law captures more operands.

The rate law is evaluated once into one scalar per document.  Training uses
that scalar while compacting the supplied carrier; public decoding carries the
same scalar as remaining budget across its device-side frontier waves.  This
is the minimum state required to make a total count mean the same thing in
both contexts, and it is independent of virtual tree size.

The estimator is a tensor function. It returns field locations, precisions,
and an RVQ program. It does not request coefficients, generate Morton
addresses, advance a scale frontier, choose a capacity, allocate a workspace,
or replay a model call. In particular, the phrase “A requests a child” is an
implementation error: the task sampler consumes A's returned probability law
and the data scheduler may subsequently consume the sampled mask.

For training, the coefficient source has already supplied one finite sparse
carrier. The A and B policy operation may only delete rows or successor edges
from that carrier. It cannot increase its logical row count. A is evaluated on
the shallow embeddings of that carrier; B is evaluated on the corresponding
encoder residual rows. Both sites call the same estimator, RVQ, sampler, and
carrier compaction functions. Their names denote graph positions and loss
relationships, not different module types or execution algorithms.

For an image whose potential depth is too large to supply in one carrier, the
outer data scheduler may repeat a bounded transaction:

```text
load one existing coarse/frontier carrier
  -> project it in parallel
  -> evaluate A in parallel
  -> sample A's returned field
  -> use the sampled addresses as operands to the next sparse source fetch
```

This is not permission to place traversal inside A. The scheduler owns the
decision to fetch another carrier; A remains the same pure estimator call at
every iteration. The eager and streamed cases differ only in how much existing
source carrier is presented per transaction. The crossover is an external
bandwidth/latency decision, not a model branch.

Public decoding has no source coefficient carrier. It therefore has one
distinct publication boundary which elaborates the compact field program into
an address carrier. Parent selection is the only genuine sequential
dependency: a selected child address cannot exist before its parent selection.
One fixed device-controlled loop consequently composes the ordinary RVQ field
evaluation, shared sampler, and shared parallel frontier append once per live
frontier. Depth is a device predicate. It is never a Python loop, host launch
count, compilation key, private RVQ evaluator, or alternate decoder.

All remaining control belongs outside the network forward:

- the task distribution chooses epsilon, A/B sampling probability, RVQ
  temperature, RVQ prefix dropout, RNG counter/seed, and rejection budget;
- the data module stages those choices as device tensor operands with the
  corresponding coefficient carrier;
- the source scheduler chooses eager versus incremental carrier presentation;
- the workspace owner chooses a finite physical high-water capacity from the
  presented batch, independently of the inexpressible dense image domain;
- the model consumes those operands exactly once and returns values and counted
  carriers. It does not synchronize status to the host or grow-and-replay its
  own NFE.

The field program is in-channel metadata. Its embedded RVQ indices precede the
coefficient or latent rows in the same causal sequence, allowing ordinary
self-attention to observe the sampled support description. It is not a side
channel, callback, exception stream, or hidden routing object.

### Bandwidth and memory invariants

The scientific task is only implemented when its physical program preserves
all of these properties:

- one configured physical batch causes one encoder/decoder NFE and one
  backward; scale count and sparse row count never split it into serial model
  calls;
- no host/Python loop visits documents, scales, coefficient rows, experts, or
  RVQ stages in the hot path;
- image depth and device tensor pointers do not specialize kernels or CUDA
  graphs;
- A/B sampling performs work proportional to the supplied sparse carrier and
  cannot materialize the rejected address domain;
- executed transformer rows are bounded by the sampled subset and its external
  cap, never by estimator confidence or speculative dense capacity;
- HumanSand forwards and backwards retain compressed numerical tapes bounded
  by the caller's counted high-water carrier. They do not retain BF16
  capacity-shaped inputs, gate/up fields, or expert outputs across layers, and
  no arithmetic visits the unused physical suffix;
- reporting, checkpoint publication, and evaluation consume asynchronous
  arrivals outside the synchronous training step.

These are not optional optimizations. Violating them changes the algorithm:
it turns a context-sparsity estimator into a tree interpreter, makes sparse
images allocate as dense ones, or adds extra full weight streams through extra
NFEs. The end-to-end proof object is therefore the ordinary trainer itself:
matched dense-limit losses, sampled route statistics, one model call per
update, warmed phase latency, allocator peak above the resident baseline, and
reconstruction/evaluation outputs. Runtime asserts or a second verifier do not
substitute for that evidence.

### August 2026 estimator-to-carrier incident

The observed regression was a violation of this composition, not an inherent
cost of sparse routing. A had been allowed to elaborate topology and increase
the executed carrier instead of returning a field consumed by an external
rejection sampler. The expanded physical carrier was then retained by every
encoder and decoder layer, so HumanSand capacity-shaped tapes amplified the
semantic error into an out-of-memory failure.

Restoring the exact field -> sampled mask -> existing-carrier compaction flow
moved the real batch-128 trainer from approximately 73 images/s to the
500--650 images/s band with exactly one model call per update. On the final
tiled shared-frontier revision, the warmed median was 645.9 images/s; median
per-update forward, backward, and optimizer times were 100.0, 57.9, and
32.0 ms. The same public checkpoint evaluator completed eight stochastic
public-route draws through the compact RVQ field program and transmitted RNG,
without a row-address carrier or host scale loop.

The complementary HumanSand tape repair retained compact FP4 operands for
both gate/up and exact down-output replay. The final matched model-call
allocation delta was 5.621 GB, versus 6.894 GB before the two tape repairs,
while the one-NFE trainer remained at 633.4 images/s. This is a measured 1.273
GB reduction before replay. Exact whole-transformer-block replay then retained
only the counted block boundary and recomputed the identical LayerNorm,
HumanSand, RoPE/Flex-attention, and expert operations during backward. In a
matched batch-128 receipt, live allocations at the end of forward fell from
4.659 GiB to 0.676 GiB while throughput remained 571.6 images/s. Relative to
the original 6.894 GiB HumanSand forward-retention receipt, this is a 10.2x
reduction in live activation state. Forward latency was unchanged at about
101 ms; backward increased from 59.6 to 82.1 ms. The larger 1.998 GiB complete
training-transaction peak also includes loss workspaces, gradients, and the
optimizer and is therefore not an activation-memory measurement.

Replay initially failed because the HumanSand workspace accessor returned its
entire grow-only arena. A later preflight enlarged that arena, so checkpoint
replay saw the same storage pointer with different tensor metadata. The repair
returns a zero-copy view of exactly the requested byte extent. This stabilizes
the ordinary public block forward under replay without adding an alternate
kernel, numerical path, or model definition.

### Training accounting and early-descent contract

The August estimator incident also exposed an experimental-accounting error.
One 30-second run processed 16,896 images while every gradient norm was
non-finite and every optimizer call was skipped. The trainer nevertheless
incremented a host counter named `optimizer_updates`. No estimator can descend
in a run that applies zero parameter updates, regardless of how many images
were presented. That result was a failed backward-numerics experiment, not
evidence for slow epsilon/ZTC learning.

After exact HumanSand dequantization was restored, the unchanged six-stage
FSQ/RVQ field model descended immediately. In the matched repaired receipt, B
target NLL fell from 6.163 to 0.758, the A ground-truth diagnostic fell from
2.740 to 0.574, and the complete field objective fell from 6.637 to 1.496.
At 5,120 images the corresponding B/A-target/objective values were
1.915/1.017/2.284; at 10,240 images they were 1.145/0.697/1.641. The empirical
conclusion is narrow but decisive: the released estimator, continuous epsilon
schedule, and RVQ representation are learnable on this timescale when an
optimizer update actually reaches their parameters.

Future training receipts therefore keep six quantities separate:

1. The scientific objective remains the one shared field functional: B is
   supervised from the exact coefficient field, A is distilled from detached
   B, and the RVQ fit term keeps its configured weight. No replacement
   classifier, route loss, or estimator-specific reconstruction objective is
   introduced.
2. The scientific ten-minute curriculum starts from the declared two-percent
   estimator-sampling floor and raises sampling probability from field fit. A
   100-percent-estimator configuration is a stress ablation, not the candidate
   training distribution. The recomputation candidate inherits the former
   configuration directly; recomputation changes only activation retention.
3. Field supervision is evaluated on every model call from the available
   coefficient topology. A/B selector operands choose the executed context;
   they do not gate B target supervision, A distillation, or RVQ fitting. The
   report records the actual valid edges and epsilon-expanded supervised event
   counts for A and B.
4. Image count, NFE/update attempts, genuinely applied optimizer updates, B
   target NLL, A target diagnostic NLL, A-to-B distillation NLL, and RVQ fit
   are different axes. At batch 128, 10,000 images are only about 78 update
   attempts. A moving B can make A-to-B distillation temporarily harder while
   both A and B improve against ground truth, so the distillation curve is not
   a substitute for either target diagnostic.
5. A run with no clear field descent after 5,000--10,000 images is treated as
   a failed numerical or dataflow experiment first. Its proof object is finite
   per-parameter gradients, a growing device-owned applied-update counter, and
   matched BF16/HumanSand gradient behavior. It is not explained away as an
   intrinsically slow estimator before those facts hold.
6. Attempted and applied updates are never conflated. The optimizer's device
   step counter advances only on a finite applied update and is the authority
   reported as `applied_optimizer_updates`; `optimizer_update_attempts` names
   NFE/optimizer invocations. Both, together with field values and supervision
   counts, travel through the existing double-buffered asynchronous arrival.
   Reporting introduces no hot-loop scalar read or host/device synchronization.

The learning-rate and DiLoCo wall-clock schedules remain attempt-indexed. A
non-finite attempt therefore consumes experimental wall clock but does not
advance Adam bias correction or the applied-update counter. Any nonzero skipped
count invalidates an estimator-learning receipt rather than being silently
renamed as training progress.

The paired candidate configurations are
`sit_sparse_multilod_candidate_humansand_recompute_10min.json` and
`sit_sparse_multilod_candidate_bf16_recompute_10min.json`. They inherit one
scientific model, data distribution, two-percent sampling floor, objective,
schedule, batch, and evaluation definition. Only the execution recipe differs,
so their early field curves and reported estimator-gradient statistics measure
the HumanSand numerical lowering rather than two different training tasks.

This incident fixes the attribution rule for future reviews: estimator quality
may change which supplied rows survive, but it cannot change the type of the
estimator, give it allocation authority, or make image depth part of program
structure. Any implementation that does so is a different algorithm even when
its class and configuration names still contain `epsilon_ztc`.

Resolution admission consumes only the documents whose A or B selector chose
the estimator. GT-authored documents remain valid coefficient and field-loss
training examples, but they are not evidence that a predictor has reproduced
the corpus sparsity law. A and B carry their corresponding GT row counts and
analytic capacities separately because their per-document selectors are
independent. A new scale is admitted only after both estimator-authored sample
sets meet the literal half-of-ground-truth-sparsity floor, occupied-row
similarity, distribution-divergence, and public-overhead gates.
The public-overhead gate counts actual route and metadata sequence rows. Exact
geometry and epsilon header scalars are reported separately as serialized
words; they are not transformer context rows.

One `[document]` device operand selects GT or estimator lowering
independently for A and B and independently for every document in the same
model call. A second device operand selects the learned RVQ sampling temperature
and active prefix length. Estimator-authored evaluation and deployment routes
sample the learned code law at positive temperature. These operands change route
values, not the encoder or decoder graph, kernel shapes, or NFE count. The
compact B field program plus its two-word counter/seed sample operand is
therefore the complete public route transport. There is no per-row address
metadata, second route codec, or correction transport.

## Physical numerics have one authority

Precision and backend choice are properties of an execution recipe, not of
individual scientific modules. A run selects one named recipe and that recipe
lowers the unchanged model graph onto projections, FFNs, attention, and the
explicitly distinct structured coefficient-embedding role. A model, head, or
trainer configuration is not permitted to nominate itself for BF16, FP4,
HumanSand, QuACK, SM120, or a private fallback.

This restriction is corrective, not stylistic. Granular configurations that
let arbitrary submodules pick unrelated precisions create an unreviewable mixed
numerics experiment, let an auxiliary head silently choose the backend for the
whole process, prevent dense/sparse parity, and make a checkpoint name cease to
describe the program that ran. Historical model files may retain such keys so
old checkpoints can be read, but selecting an execution recipe overwrites the
entire physical-numerics surface. New candidate configurations name only the
recipe. Adding a module-local precision switch is an architectural regression.

A mixed-policy training forward is not itself an exported bitstream: a
GT-selected B document has latents aligned to GT topology, which is deliberately
absent from the public payload. Public encode and evaluation call the identical
forward with every B selector set to estimator, so its latents and compact B
field code lower to the same deterministic topology. This is an operand value,
not another encoder, decoder, graph, or fallback.

## Required empirical proof object

A credible empirical proof records, for every held-out source family and
epsilon schedule:

- exact critical fields;
- A and B decoded fields from the same estimator operation;
- exact and predicted ancestor-closed routes;
- field-location and calibration error;
- epsilon-margin histograms;
- raw and subtree-energy-weighted false negatives;
- per-scale ground-truth and reconstructed occupancy distributions;
- divergence between those distributions;
- A/B disagreement;
- RVQ rate, entropy, utilization, and rate-distortion curves;
- total route and metadata tokens;
- total retained encoder and decoder rows;
- maximum physical allocation versus integer dense capacity;
- reconstruction metrics and visual evidence;
- training descent and codebook utilization.

The induction proves exact correctness at zero field error. The margin and
subtree measurements bound the approximate case. The allocation trace proves
the sparse complexity class. The rate-distortion curve supplies the remaining
corpus-dependent short-code premise.

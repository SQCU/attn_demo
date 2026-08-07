# Variable-depth SIT scale statistics and paper audit

Status: design and evidence review, 2026-08-05. This note does not admit a new
baseline and does not claim that the next training candidate is ready.

## Bottom line

The project has worked out most of the theory needed to remove the Spectral
Image Tokenizer's fixed-depth and fixed-rate assumptions. It has not yet
answered the numerical problem in full.

In particular, we already have measurements and mechanisms for coefficient
scale imbalance, coefficient-type normalization, zero-tree support telemetry,
compact image-level routing, and factorized or tied scale projections. Those
pieces are not yet composed into one variable-depth model whose active
configuration:

1. derives hierarchy depth from image geometry;
2. normalizes every octave without target-only information leaking into the
   decoder contract;
3. shares detail operators across an unbounded number of octaves;
4. avoids allocating dense coefficient rows before support selection; and
5. demonstrates, on the corrected procedural dragon and rendered-text sources,
   that learned occupancy matches ground-truth occupancy with positive net
   sequence reduction.

The correct review conclusion is therefore **theory substantially answered,
implementation partially assembled, numerical closure still open**.

## What “five levels” means

For a dyadic Haar hierarchy, five levels means applying the recursive spatial
decomposition five times. There is one coarsest approximation field and five
detail octaves, each containing horizontal, vertical, and diagonal detail
coefficients. Depending on whether a caller counts decompositions or serialized
scale groups, the same document may be described as five levels or six groups.

Five is not an intrinsic image property. For a maximum image dimension `D` and
a chosen coarsest working dimension `C`, the hierarchy depth should be

```
L(D, C) = max(0, ceil(log2(D / C))).
```

For `C = 16`, dimensions 256, 512, 1024, 2048, and 4096 require respectively
4, 5, 6, 7, and 8 recursive levels. Non-square images use the source geometry
and validity metadata rather than being resized or padded into a same-shape
batch. The online curriculum controls the largest admitted `L`; it does not
change the source definition or establish a permanent architectural maximum.

This is stronger than property P.2 in the paper. The paper accepts any number
of scales only **up to the trained maximum**. Our stated goal is to add an
octave without adding scale-specific model parameters and eventually to admit
resolutions beyond those explicitly exercised during training.

## 1. Have we already solved scale-statistics mismatch elsewhere?

Partly, and for more than one functional reason.

`src/data/scale_preconditioning.py` measures valid coefficient RMS by document
and band. It exposes an inverse-RMS input scale and derives companding scales
from a discrete-Laplace model. The measurements that motivated it found about
two orders of magnitude of RMS variation across bands and material
image-to-image variation.

`src/data/spectral_autoencoding.py` can feed measured companding scales into the
factorized-FSQ likelihood. `src/losses/spectral_support_preserving.py` also
normalizes prefix objectives by expected RMS and evaluates band-relative and
marginal gradient geometry. The open-depth path normalizes coefficients before
its two embedding families, then uses one shared normalization throughout the
transformer trunk.

The zero-initialized position experiment solved another instance of the same
problem. A default learned-position table with RMS near one overwhelmed fine
projected coefficients whose RMS was roughly `0.01` to `0.04`, while coarse
coefficients were roughly `3` to `5`. Starting position embeddings at exactly
zero allowed the model to acquire the fine bands. The matched ten-minute run
reported fine-band errors of `0.302`, `0.471`, and `0.567` instead of the prior
approximately `0.98` plateau, with histogram W1 `0.01997`, spatial correlation
`0.90018`, and SDF error `0.02637`.

That does **not** mean the problem is closed. The current six-scale candidate
still configures `measured_companding: false`, and `input_scale` is computed but
is not part of the encoder/decoder representation contract. Loss normalization
can improve gradients without making the embeddings themselves
scale-stationary. A target-derived RMS cannot simply be applied at the encoder
unless the decoder receives or predicts the inverse gain causally.

The minimal representation-level contract is:

```
z_s = x_s / sigma_s
x_hat_s = sigma_hat_s * decode(z_s)
```

where scale zero has its own embedding grammar, detail octaves share one
normalized embedding grammar, and `sigma_hat_s` is available from already
decoded information. This is an embedding-boundary distinction, not a reason
to fork normalization, attention, or FFN parameters inside the transformer. A
compact gain law is plausible:

```
log sigma_s = a + b*s + r_s.
```

Natural-image wavelet energy is approximately power-law in frequency, so log
RMS is approximately affine in octave. Image-level `a` and `b` can be predicted
from the approximation/coarse prefix, while a small bounded residual `r_s` can
be quantized or predicted causally. The decoder must never require the unseen
target detail band to obtain its gain.

## 2. Have we done the analytic work needed for a solution?

Yes for the basic solution; no for its final empirical calibration.

The factorized-FSQ bin mismatch, the fine-detail learning plateau, and the
parameter growth of per-scale projections forced the relevant analysis:

- coefficient distributions differ primarily in scale and sparsity, not in the
  semantic grammar of every detail octave;
- scale-zero approximation coefficients need a separate embedding map because
  their one-plane Haar grammar differs from the three-orientation detail
  grammar;
- detail energy is more nearly stationary after octave-aware normalization;
- a relative octave coordinate is sufficient model input once raw magnitude is
  normalized;
- the transformer trunk should share LayerNorm, Q/K/V, attention output, and
  sparse MoE FFN parameters across all coefficient rows;
- absence is a support event and should not consume a dense embedding merely
  because the finest possible raster is large; and
- any normalization used by the encoder must have a causal decoder inverse.

The remaining analytic choice is deliberately small: fit the gain model and
decide whether `r_s` is unnecessary, predicted, or transported in the compact
image header. That should be decided from logged conditional residual entropy,
not by creating a different unconstrained projection for every scale.

## 3. How much can scale embeddings share?

Nearly all of the detail operator can be shared when coefficient rows use a
uniform semantic width.

Haar detail octaves all have the same local grammar: RGB (or the configured
channels) times horizontal, vertical, and diagonal orientation. The coarsest
approximation has one orientation and should retain its own map. The preferred
factorization is therefore one approximation family and one detail family:

```
e_approx = E_A(normalize_A(x), position)
e_detail = E_D(normalize_s(x), relative_octave, position)

x_hat_approx = denormalize_A(D_A(h))
x_hat_detail = denormalize_s(D_D(h)).
```

The repository already contains both useful approximations to this design:

- a fully tied input/output projection bank, with scale groups such as
  `[0, 1, 1, 1]`; and
- an active low-rank grouped form, `W_s = A_g B_s`, where `g` distinguishes
  approximation from detail but each scale retains a small strip.

The full tied bank removed 590,848 encoder parameters in the measured
uniform-64 case. Its generic concatenation/GEMM implementation was slightly
slower (`707.0` versus `722.7` images/s), so it remains an ablation rather than
an admitted speed result. That timing does not reject semantic sharing; it
rejects that particular generic launch structure.

Under a pure scale change `x_s = sigma_s z`, the optimal linear maps have the
simple relation

```
W_encoder,s ~= W_encoder,detail / sigma_s
W_decoder,s ~= sigma_s * W_decoder,detail.
```

Because `log sigma_s` is approximately linear in octave, the scale law is
log-linear, not linear in raw octave index. If normalization plus a fully shared
map is insufficient, use a small structured residual such as

```
W_s = W_detail + A R(s) B,
```

with low-dimensional `R(s)`, rather than one free matrix per scale.

There is not yet evidence that independently trained raw projection tensors are
linearly related entry by entry. Neural weights have basis/gauge freedom, so
that comparison would be poorly posed. The meaningful numerical comparison is
between normalized operator subspaces or a matched full-tie versus low-rank
residual ablation.

## Statistical protocol for normalized detail-operator sharing

The sharing decision uses effect sizes and held-out functional behavior, not a
null-hypothesis test whose result becomes inevitable with millions of
coefficients. Every statistic is reported separately for dragon and rendered
text, by orientation, and by octave; mixture aggregates never replace those
strata. Document bootstrap intervals are used so individual coefficients from
one image are not miscounted as independent samples.

The normalization model is fit only from the causal prefix. For each detail
octave it predicts `log sigma_s = a + b*s + r_s`, normalizes coefficients by
that prediction, and records the following measures:

| Question | Measure | Admission gate |
| --- | --- | --- |
| Did normalization remove the magnitude law? | Median and 95th percentile of `abs(log2(RMS(normalized band)))`; Spearman correlation of residual log RMS with octave | median at most `0.25` octave, 95th percentile at most `0.75`, and `abs(rho)` at most `0.10` in each source |
| Are normalized coefficient laws scale-commensurate? | Sliced Wasserstein distance between octaves, divided by the same statistic between two document-bootstrap halves of one octave; a balanced octave-classifier macro AUC is a diagnostic | distance ratio at most `1.25`; AUC at most `0.60` |
| Do scales use the same input geometry? | Covariance eigenspace overlap over the smallest subspace containing 95% of normalized input energy, measured by mean squared canonical correlation/principal-angle cosine | lower 95% bootstrap bound at least `0.90` |
| Are independently fitted operators the same modulo hidden-space gauge? | Orthogonal-Procrustes-aligned linear CKA and normalized Frobenius residual; singular-value curve of the aligned residual operators | CKA at least `0.95`; residual at most `0.15`; any residual needed for 95% energy has rank at most 10% of hidden width |
| Does sharing actually preserve the codec function? | Leave-one-octave-out swap: replace an independent detail map with the shared normalized map and measure coefficient NLL, reconstruction metrics, epsilon-tree occupancy divergence, and ten-minute descent | no more than 2% relative regression in NLL or reconstruction loss, no more than `0.005` absolute JS-divergence regression, and the held-out octave remains inside the matched-run bootstrap interval |

The first two rows decide whether the proposed normalization is adequate. The
third and fourth decide whether a single linear detail family is statistically
reasonable or needs a small low-rank `R(s)`. The fifth is authoritative: a
beautifully aligned weight space does not admit sharing if the held-out codec
function regresses. Conversely, harmless raw-weight differences do not reject
sharing when the normalized function is interchangeable.

The comparison requires three named model arms under the same sampled
documents and wallclock: independent per-octave maps, one fully shared detail
map, and the shared map plus the smallest residual rank selected by the
singular-value curve. Approximation remains separate in every arm. Statistics
are taken at initialization, the first structured-statistics checkpoint, ten
minutes, and final evaluation so we can distinguish an invalid shared optimum
from a valid optimum that merely learns at a different rate.

## What the paper actually establishes

The motivating paper is Carlos Esteves, Mohammed Suhail, and Ameesh Makadia,
[*Spectral Image Tokenizer*](https://arxiv.org/abs/2412.09607), ICCV 2025. The
[conference paper](https://openaccess.thecvf.com/content/ICCV2025/html/Esteves_Spectral_Image_Tokenizer_ICCV_2025_paper.html)
and
[supplement](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Esteves_Spectral_Image_Tokenizer_ICCV_2025_supplemental.pdf)
are the sources for the audit below.

SIT applies a Haar DWT, serializes an approximation followed by coarse-to-fine
detail scales, and fixes `N` tokens at every scale. Later patches contain more
coefficients, so the construction imposes progressively greater uniform
compression on higher frequencies. Because patch dimensions differ, the paper
uses different linear input and output maps at each scale. It separates
approximation and detail LayerNorm/MLP/QKV parameters and uses separate VQ
codebooks for those two types. Scale-causal attention permits partial decoding
and coarse-to-fine autoregression.

The key numerical evidence is not evidence of adaptive spectral sparsity:

| tokenizer | scales | sequence | LPIPS | PSNR | rFID |
| --- | ---: | ---: | ---: | ---: | ---: |
| SIT-2 | 2 | 2048 | 0.097 | 26.21 | 0.77 |
| SIT-4 | 4 | 1024 | 0.143 | 24.01 | 1.20 |
| SIT-5 | 5 | 1280 | 0.135 | 24.48 | 0.97 |
| SIT-3, low rate | 3 | 768 | 0.186 | 23.12 | 2.04 |
| SIT-2, aggressive | 2 | 512 | 0.244 | 20.93 | 4.30 |
| SIT-6, aggressive | 6 | 384 | 0.273 | 20.72 | 6.25 |
| SIT-5, aggressive | 5 | 320 | 0.283 | 20.51 | 7.76 |

The paper demonstrates that its chosen fixed allocation can reconstruct and
generate well. It also demonstrates that uniformly forcing very small `N`
fails sharply. It does not measure zero-tree occupancy, learn a per-image rate,
compare learned support with corpus support, charge a route program, or show
that natural-image sparsity makes high resolution cheap. Its claim that high
frequencies are more compressible is used as an architectural prior, not closed
as a distributional or information-rate result.

The paper's strongest resolution statement is also bounded: lower-resolution
prefixes and resolution changes are supported up to the maximum scale count
used in training. Four scales at 256x256 and four to six scales at 512x512 are
examples, not an open-depth parameterization.

Finally, the paper explicitly reports that improved tokenizer reconstruction
did not improve every generative setting: its text-to-image metrics were
similar to the fair baseline. Tokenizer quality and downstream generation
quality are separate numerical questions.

## Claim-by-claim project audit

| Problem left by the paper | What exists here | Status |
| --- | --- | --- |
| Fine and coarse coefficients have different magnitude/statistics | Per-band RMS measurement, discrete-Laplace companding, band-relative loss, scale-zero/detail embedding split, zero-position evidence | Partial: mechanisms exist but representation preconditioning is not active end to end |
| Per-scale patch dimensions require per-scale maps | Uniform semantic coefficient rows, grouped low-rank maps, and fully tied approximation/detail projection banks | Partial: fixed tuples remain and the fully tied quality gate is unevaluated |
| More image scales increase fixed context by `N` each | Epsilon/ZTP support selection, Morton-tree routing, and a six-to-eight-token image-level route target | Partial: corrected-data trained exception rate and net reduction are pending |
| Natural-image high-frequency compressibility is assumed rather than measured | Target/reconstruction occupancy histograms, conditional arity, depth, Jensen-Shannon, Wasserstein, and scale-local divergence telemetry | Mechanism closed; candidate numerical result open |
| A fixed token budget is not distribution-commensurate | Curriculum admission based on realized fraction of ground-truth sparsity opportunity | Partial: policy exists, corrected variable-depth run does not |
| Metadata can erase sparse-rate gains | Seeded compact metadata RVQ and separate accounting for fixed route IDs, exceptions, and removed rows | Mechanism closed; trained high-resolution rate open |
| Fixed trained maximum resolution | Proposed `ceil(log2(D/C))` hierarchy and type-shared operators | Open: current model/data shapes still encode a maximum tuple |
| Dense patch creation precedes selection | Dense coefficient projection remains the correctness reference | Open: high-resolution execution still needs selection before expensive backbone allocation |
| Decoder needs scale information after encoder normalization | Causal affine log-RMS law identified | Open: not implemented and calibrated |
| Better tokenizer implies better generation | We keep reconstruction, sparsity, routing rate, and downstream quality as separate gates | Correct experimental framing; no matched ImageNet generation result |

## What is numerically answered already

The existing evidence answers several narrower questions:

- zero position initialization materially fixes fine-band acquisition at the
  tested fixed depth;
- generated stress documents exhibit real coefficient sparsity: the first
  twelve ranged from `0.64%` to `20.58%` exactly nonzero and `0.51%` to `15.48%`
  at epsilon `0.05`;
- the 4096x4096 stress example had 50,331,648 coefficient scalars and only
  `2.23%` exactly live;
- canonical metadata initialization reduced observed metadata length from
  about 739 to 23.53 tokens at two scales and 26.03 at six scales;
- the document-global route has a constant six RVQ IDs plus exact projection
  exceptions, so it can reach six to eight tokens if training drives exceptions
  to zero to two; and
- the fully tied projection bank removes scale-specific parameters, although
  its current generic kernel is not faster.

These figures establish plausibility and expose overhead correctly. They do
not establish the final expected token count of the target data mixture. The
4096x4096 statistic is a source example, not a trained expected rate, and the
six-to-eight route length is a target until exception telemetry demonstrates
it on held-out corrected data.

## Candidate admission work

Before another candidate training run is used as evidence for open-resolution
sparsity, the implementation must satisfy all of the following in one committed
configuration:

1. The dragon and rendered-text modules generate coefficient documents on
   demand. Text is sampled uniformly from the local TinyStories mirror and its
   variant rewrites and passed through the renderer; there is no TinyStories
   coefficient archive.
2. Hierarchy depth is derived from sampled source geometry and a configured
   coarsest dimension. The data pack and model accept ragged scale counts.
3. Approximation and detail use semantic type-shared projections; adding a
   scale adds neither a matrix nor a learned absolute-scale table.
4. Encoder inputs use the same causal, invertible scale-statistics contract as
   decoder outputs. The active configuration cannot leave measured
   preconditioning disabled while claiming the mismatch is solved.
5. Ground-truth epsilon-tree support is measured before routing and is never
   replaced by a compression-prefiltered data source.
6. Early training may meta-sample ground-truth/ZTP routes according to estimator
   perplexity while the RVQ codec is optimized on the counterfactual route. The
   randomly initialized router is not allowed to corrupt the tokenizer's first
   batches.
7. Dense coefficient projection remains measurable as a reference but is not
   the high-resolution execution path. Selected rows alone enter the expensive
   encoder backbone.
8. Every report includes ground-truth and reconstruction occupancy
   distributions, their divergence, estimator accuracy/perplexity, selected
   coefficient rows, metadata tokens, route IDs, route exceptions, total
   post-reduction sequence, and net reduction.
9. Visual and numeric evaluation starts at step zero and keeps separate dragon
   and text profiles, matching the last endorsed evaluation protocol.
10. The curriculum admits the next detail octave only after the learned path
    realizes the configured fraction (initially 50%) of the sparsity opportunity
    present at the current frontier.

The variable-depth sparse data implementation gives the model-owned
serialization a maximum hierarchy rather than forcing every document to use
it. A source shape selects its natural depth with
`ceil(log2(max(height, width) / target_coarsest_dimension))`, capped by the
dyadic divisibility of both dimensions and the model maximum. The online scale
frontier is carried in the opaque sample identity, allowing procedural sources
to exclude not-yet-admitted resolutions before rendering. Within the admitted
set, every document independently samples its geometry and completed prefix.
Consequently a batch may contain different image shapes, total hierarchy
depths, completed depths, and coefficient counts without padding or
shape-conditioned batch composition.

The dense Morton implementation remains a bounded fixed-depth numerical
reference, not the open-depth data representation. Open-depth documents store
only `K` ancestor-closed coefficient-row events and their scale-local ordinals;
the dense capacity `D` is an integer derived from layout. There is no `[D, W]`
coefficient allocation and no `[D]` support or validity allocation. The former
variable-depth source configurations that fed a dense packer were removed in
favor of sparse multi-LOD producers. This distinction is necessary for the
paper's asymptotic promise to mean anything: `D` may be inexpressibly large
while `K` remains a trainable context.

## Final answer to the paper audit

We have gone beyond the paper's theoretical treatment of spectral sparsity.
The paper uses a fixed token count per scale and assumes high-frequency
compressibility; this project defines the missing target distribution, route
code, overhead accounting, and online curriculum. We have also identified a
clean resolution-independent projection law and the causal constraint on
scale normalization.

We have **not** answered the paper's theoretical and numeric problems in full.
The theory is incomplete only at the calibration boundary: the exact causal
gain residual model and whether a low-rank scale residual is required. The
numerics are incomplete in the important sense: no endorsed run on the
corrected on-demand data path has yet demonstrated variable-depth,
distribution-commensurate support, low route exceptions, positive net token
reduction, and reconstruction quality together. Nor have we run the paper's
ImageNet protocol, so our metrics cannot be presented as a direct replacement
for its reconstruction or generation tables.

The next useful artifact is therefore not another fixed-five-level run. It is
the composed variable-depth candidate above, followed by a short descent check
and then the same incremental/final evaluation gates used by the last endorsed
dragon/text run.

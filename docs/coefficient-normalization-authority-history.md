# Coefficient normalization authority and recovered history

Status: binding correction, 2026-08-28.

Dated source, configuration, and evidence paths below identify historical
revisions only. A deleted name is not a live import, fallback, or restoration
instruction. Current coefficient-processing ownership is exposed through
`src/data/header.py`; this history supplies the recovered normalization law,
not a second module map.

This note records the normalization contract recovered from the user
transcripts and the former repository source.  It distinguishes the statistic
used to define epsilon-ZTC significance from the statistic used to condition
the shared neural coefficient boundary.  They are different quantities with
different scopes.  No implementation may collapse them into one scale.

Normalization does not couple the two training policies. Ordinary backbone
training uses `microbatch_size = 320`, `batch_size = 640`, and independent
uniform source draws; its objective and backward contain no autoembedding
term. Autoembedding is a separate trunk-free policy over the production
`c_in`, coefficient embedding, coefficient unembedding, and `c_out`. Either
policy may publish only documents/second, loss, `d_loss/d_second`, MSE,
channel-histogram-KL generalization, and full source-form
target/reconstruction/`4 * (target - reconstruction)` artifacts for selected
representative documents.

## User authority

On 2026-08-06 the user identified the original within-representation problem:

> "the current sit module and paper note that different scales/resolutions end
> up having magnitude mismatches and other variance problems that come from
> fine coeffiients and coarse coefficients having literally different
> statistical properties."

The same turn asked how much the embeddings for those resolutions could share.
The contemporaneous repository analysis measured approximately `4.4`, `0.17`,
`0.060`, and `0.023` RMS across the coarsest and three Haar resolution bands.
The user then directed that the conclusions be written and that variable-depth
data preparation use them.

On 2026-08-20 the user generalized the requirement across source
representations:

> "look at using EDM paper style normalization of data (even though we aren't
> injecting noise lol) so that we can have something more consistent in scale
> and so on between audio, motion, image wavelet"

The exact `c_in = 1 / sigma`, `c_out = sigma`, normalized-loss reduction was
written by the assistant in the immediately following response, not by the
user. The user then ordered a ten-minute run "while using the edm style input
normalization" on 2026-08-21. That sequence authorizes the EDM-style direction;
it does not turn every operand in the assistant response into a verbatim user
statement. The later user correction below supplies the decisive additional
constraint: a complete-document statistic cannot replace distinct
within-media resolution-band factors. The fixed population-sigma relation and
the separation of document-local support RMS are the source-evidenced
implementation reduction of those two requirements.

On 2026-08-28 the user rejected the later complete-document interpretation and
then restated the within-document requirement:

> "the eps ztc structure clearly demonstrated that different coefficeint
> resolution bands in the same media need different rms scale nromalization
> factors"

The transcript records are:

- `/Users/mdot/.codex/sessions/2026/08/05/rollout-2026-08-05T17-17-07-019fd46e-5057-7942-aab3-c94575fab836.jsonl`, beginning at
  `2026-08-06T06:05:11.618Z`;
- `/Users/mdot/.claude-personal/projects/-Users-mdot-attn-demo/dac5ee8f-5640-44cf-8383-ec5f8ff00479.jsonl`, beginning at
  `2026-08-20T23:47:19.196Z`; the user request is JSONL line 868, the
  assistant-derived algebra is line 871, and the later run direction is line
  897;
- `/Users/mdot/.codex/sessions/2026/08/22/rollout-2026-08-22T16-10-39-01a02bbd-919c-7b33-a3b8-ff0aaf76cb26.jsonl`, JSONL lines 74245 and
  74290, timestamps `2026-08-28T09:32:42.903Z` and
  `2026-08-28T09:33:38.045Z`, for the original complete-document rejection and
  resolution-band restatement;
- `/Users/mdot/.codex/sessions/2026/08/28/rollout-2026-08-28T04-21-18-01a0481a-4d21-7431-8de5-a92e3b88d5a9.jsonl`, JSONL line 5,
  timestamp `2026-08-28T11:21:18.414Z`, for the continued resolution-band
  direction in the present session.

## Recovered implementation history

The repository contained two successive, compatible pieces of normalization
work.

First, `docs/coefficient-normalization.md` and
`src/data/scale_preconditioning.py` measured RMS per document and per Haar
resolution band for a discrete likelihood/companding experiment.  That work
established the within-document magnitude mismatch and showed why one fixed
ladder or one document-wide constant could not describe every band.  It did
not yet define the later cross-source network metric.

Second, the cross-source EDM work replaced the network-side statistic with a
fixed population statistic while retaining the document statistic for support.
The former files were:

- `src/data/span_class_preconditioning.py`;
- `tools/measure_span_class_statistics.py`;
- `docs/span-class-preconditioning-receipt-20260820.md`;
- `docs/span-frame-functional-losses-receipt-20260820.md`; and
- `figures/training_evidence/span_class_statistics/receipt.json`.

The source applied `rows / sigma[:, None]` before embedding and
`rows * sigma[:, None]` after unembedding.  The measuring program estimated
sigma over a declared corpus per `(coefficient table class, resolution band)`.
The retained receipt reported population sigmas spanning approximately `29.6`
to `0.19`, and a cross-class MSE spread reduced from approximately `17735x` to
`10.9x` after preconditioning.  It stated explicitly that document RMS remained
the epsilon/ZTC support metric and that normalized-coordinate training loss was
reported separately from raw-coordinate evaluation after `c_out`.

Those files were later deleted.  Subsequent prose and source assigned one
complete-document `coefficient_row_l2_rms_v1` value all of the following jobs:

1. epsilon/ZTC row significance;
2. encoder input normalization;
3. decoder output restoration;
4. normalized autoembedding evidence; and
5. cross-source loss balancing.

That collapse is the regression.  A selected audio band can be nearly ten
times the complete-document RMS even when its own population scale is ordinary;
squaring that ratio manufactures an approximately hundred-fold normalized MSE.
It does not diagnose the shared affine pair until normalization is restored to
the declared resolution-band relation.

Historical Git objects are cited only as content locations, not as semantic
authority derived from commit names:

- `074ca57b4add40aca87b89af1d18cc6b4a1be474` contains the former
  `docs/coefficient-normalization.md`;
- `c9ed982` contains the former
  `docs/sit-variable-depth-scale-statistics-paper-audit.md`;
- `6f7de0544ab6893021828379adafef04fedec846` contains the former
  `src/data/span_class_preconditioning.py` and statistics program;
- `d4c606d5e8474e925deb215eedf71d0767000fa8` contains the former
  cross-source receipt; and
- `749ceb3180dc499dff19d448db2c3fec5ae3a5e4` is the tree state in which those
  cross-source files disappeared.

## Structural regressions exposed by the restored run

Restoring population-coordinate normalization made two independent data-path
errors visible before a second optimizer update could complete.

First, the geometry header copied every causal-root identity and every root's
temporal-key digits into `metadata_img`. The exact integer RVQ then correctly
expanded that noncompact relation: one observed Haar document produced 1,303
geometry rows and 124,122 exact metadata tokens, of which 117,605 were residual
tokens. These rows had no synthesis consumer; their only use was assigning
metadata-loss ownership to physical covers. The underlying false premise was
that the already explicit `complete_layout` coefficient addresses were a
side-channel and root placement had to be retransmitted in the header. The
shared decoder contract says the opposite: metadata is compact generative
geometry, while the complete coefficient layout is the declared output
relation. The corrected header has `1 + axis rows + schedule-event rows +
source rows`; full root/key/edge relations remain in `ProductRefinementIndex`.
For the observed Haar case this is eight geometry rows, independent of root
population.

Second, graph construction materialized all generalized-Morton digits for all
complete coefficient rows as a dense `N x E` integer tensor, together with
same-sized quotient/remainder scratch and `N x R` divisors. The audio source
reached roughly 20.7 million complete rows and 17 schedule events, causing a
single 5.25 GiB allocation after model and optimizer state already occupied
the accelerator. Morton is the causal sequence swizzle and refinement-parent
relation, not a transmitted code object. Construction must therefore advance
one refinement stage at a time from parent identity plus that stage's digit
tuple, retaining only present CSR edge digits and the final row permutation.

## Derived and source-evidenced two-scale algebra

The following exact algebra is the recovered implementation reduction, not a
user-verbatim quotation. It combines the user-authorized EDM-style boundary
and per-resolution requirement with the former population measurement source,
the retained four-source population relation, and the present shared model
boundary.

Let document `d` contain complete coefficient rows `v[d,r]`, with each norm
restricted to the row's live scalar lanes.

The content-adaptive support statistic is

```text
support_rms[d]
  = sqrt((1 / row_count[d]) * sum_r ||v[d,r]||_2^2)

support_log_epsilon[d,r]
  = log(max(||v[d,r]||_2 / support_rms[d], tiny)).
```

`support_rms` belongs only to coefficient significance, epsilon calibration,
and the exact metadata needed to interpret that support law.  It is computed
from the complete coefficient document before selection.  It is not `c_in`,
`c_out`, or a loss-balancing operand.

Let `band(d,r)` be the source-declared coefficient statistical class and
resolution band for row `r`, and let `sigma[band]` be its positive population
root mean square measured from a declared corpus or materialized by its
declared complete-domain population functional:

```text
normalized[d,r]       = v[d,r] / sigma[band(d,r)]
normalized_hat[d,r]   = shared_model(normalized[d,r])
v_hat[d,r]            = sigma[band(d,r)] * normalized_hat[d,r]

training_value_loss
  = mean_live((normalized_hat - normalized_target)^2).
```

The backbone loss compares `normalized_hat` with `normalized_target` before
`c_out`. The published task-coefficient MSE, named source-form MSE,
channel-histogram-KL generalization, and source synthesis consume `v_hat` after
the exact matching `c_out`, never the normalized rows.

The sigma relation is fixed for a declared source population and retained in the
resolved source configuration and checkpoint contract.  It is never estimated
from a selected document, selected support, continuation span, decoder output,
or evaluation sample.  Changing the population statistic creates a new
training and comparison series.

An open-resolution source cannot encode this relation as an observed finite
band table. Its source boundary instead supplies a positive scale-covariant
factor `s[d,r]`, and configuration supplies one finite Chebyshev coefficient
vector `theta[class]`. For every detail band `b >= 1`, including bands never
enumerated during population measurement, the exact realized sigma is

```text
x(b) = 2 ** (2 - b) - 1
log rho(class,b) = sum_k theta[class,k] * T_k(x(b))
sigma[d,r] = s[d,r] * exp(log rho(class,b))
```

Because `x(b)` belongs to `(-1, 1]` and approaches `-1` as `b` increases,
the basis remains bounded and has a finite algebraic fine-scale limit. There
is no maximum band, missing-band fallback, nearest-band lookup, or tail
extrapolation branch. Binding materializes only distinct realized
`(class, band, s)` sigmas in the existing population relation; the existing
row foreign key addresses them, so no row-aligned floating carrier is added.

For two-dimensional orthonormal Haar on an `H x W` query grid, the source
declares `s = sqrt(HW)` for the approximation row and
`s = sqrt(HW) * 2 ** (1-b)` for detail band `b`. The first factor is the
document-global quadrature correction: refining both query axes doubles a
discrete orthonormal coefficient and also doubles `sqrt(HW)`. The second is
the independent two-dimensional Haar dilation coordinate; it is not a
row-support substitute for quadrature.

## Resolution band is explicit data, not model inference

A normalization band is a source-declared statistical grouping of coefficient
rows.  It need not equal product-refinement graph depth.

- Haar configuration explicitly declares its population-class projection.
  Immutable raster populations retain their measured approximation/detail
  classes; the open-resolution text population uses its separately measured
  approximation and three orientation classes. The continuous Dragon sheet
  population requires its own measurement, rather than inheriting statistics
  from the deleted discrete sheet population. The one shared boundary performs
  this pure-data projection before model execution. Every Haar source still
  uses the coarsest approximation band and each declared detail octave.
- Multi-window audio chirplets use window family as a resolution-band operand:
  different window lengths have different time/frequency resolution even
  though the shared containment graph places their coefficient atoms on one
  common finest product lattice.
- A finite-product chirplet analysis with one block-resolution family has one
  band.  If its analysis later declares multiple block-resolution families,
  those become additional explicit bands without adding a model path.

The shared model must not infer a band from source name, modality, address
width, tensor width, coefficient values, or graph depth.  Source configuration
selects the analysis and its measured sigma table before execution.  Source
lowering carries the exact row-to-band relation and the resulting per-row
`c_in/c_out` scale beside the coefficient layout.  The scale is an affine
boundary operand, not a token, refinement axis, attention row, embedding-table
selector, or architectural branch.

The old term `table class` denoted a coefficient statistical class in a former
packet representation.  It does not authorize restoring source-kind tables or
alternate model embedders.  The current implementation has one shared
coefficient path and two already-admitted affine families selected only by
coarsest versus refined row scatter/gather.  Normalization does not add another
family.

The population band is also independent of the admitted two-family projection
scatter. By the user-authored 2026-08-27 instruction at JSONL line 39976 of
the Codex transcript cited above, `refinement_stage == 0` selects the coarsest
embedding/unembedding matrix and every positive graph stage selects the other
matrix. The shared packet boundary derives that exact scatter from literal
Morton-tree metadata for every basis. A Haar basis-round address and an audio
window-family address remain population coordinates only; neither may select
an architectural projection family.

## Retained population measurement

The source-side population program was executed from revision
`7ff2fcc743a1410b197f4b187612786e58abb2ac` on `ws-1`, and its complete
device-produced relation was retained on the local Mac at
`figures/data_evidence/sit_joint_coefficient_resolution_band_population_20260828_ws1_streamed/`.
That v2 receipt retained `mean` and centered population standard deviation
from the same `sum(x)` and `sum(x^2)` sufficient statistics.  The neural
boundary does not subtract the mean, so using the centered deviation as
`sigma` fails to unit-condition the second moment.  The required uncentered
population RMS is exactly `sqrt(mean^2 + standard_deviation^2)`.  Applying
that reduction to the retained sufficient statistics gives:

| source | statistical class | resolution band | population RMS |
| --- | ---: | ---: | ---: |
| Haar | 0 | 0 | 4.189556610675744 |
| Haar | 1 | 1 | 0.28626069999139975 |
| Haar | 1 | 2 | 0.11547247806291219 |
| Haar | 1 | 3 | 0.04785037752987594 |
| audio chirplet | 0 | 0 | 0.0601632202941713 |
| audio chirplet | 0 | 1 | 0.060138531080130044 |
| audio chirplet | 0 | 2 | 0.060045278966540314 |
| motion chirplet | 0 | 0 | 0.11395574093823253 |
| pulse echo chirplet | 0 | 0 | 0.00904259036076719 |

These rows are corpus measurements over complete raw coefficient relations,
not values estimated from a training example, selected support, or decoder
output. The resolved source fragments carry these exact sparse tables.  The
v3 population program now retains this RMS directly; its fresh receipt must
use a new output mapping before another training result is admitted.

The four Haar rows above are historical measurements of the rejected discrete
Dragon-sheet population in `procedural_dragon_v1`. They are not valid
preconditioning authority for `procedural_dragon_continuous_sheet_v2`, whose
source identities draw turns and amplitude from continuous configured interval
laws.

The replacement source received a six-document diagnostic pilot on the H200
from clean pushed revision
`834b0b0be87d522e89eba9e5d1331b39f1c02e40`. The retained receipt is
`figures/data_evidence/dragon_continuous_sheet_pilot_834b0b0b/coefficient_population.json`.
Its complete raw coefficient relation covers source identities 5,000,000
through 5,000,005 and reports:

| source | statistical class | resolution band | population RMS |
| --- | ---: | ---: | ---: |
| continuous Dragon sheet | 0 | 0 | 3.923266652495121 |
| continuous Dragon sheet | 1 | 1 | 0.2604480815427298 |
| continuous Dragon sheet | 1 | 2 | 0.09878336366318555 |
| continuous Dragon sheet | 1 | 3 | 0.04080264540322054 |

Six evaluator-selected identities do not establish the population moments of
the unbounded continuous source law. These rows are diagnostic pilot values,
not active preconditioning authority.

The population-scale measurement then executed source identities 5,000,000
through 5,000,511 from clean pushed revision
`eb73c820d00e188357bda829e4542a9f70a28b68`. Its retained receipt is
`figures/data_evidence/dragon_continuous_sheet_population_eb73c820/coefficient_population.json`.
It records cumulative sufficient statistics at identity counts 1, 2, 4, ...,
512. The 256-to-512 relative raw-RMS changes are 1.05135%, 1.46011%,
1.30921%, and 1.27577% for bands zero through three. The final measured table
is:

| source | statistical class | resolution band | population RMS |
| --- | ---: | ---: | ---: |
| continuous Dragon sheet | 0 | 0 | 4.476907119483739 |
| continuous Dragon sheet | 1 | 1 | 0.27194335227744065 |
| continuous Dragon sheet | 1 | 2 | 0.1062520718685909 |
| continuous Dragon sheet | 1 | 3 | 0.044935617752554745 |

These are explicit empirical moments of the declared 512-identity measurement,
not a claim of exact integration over the continuous law. They supply the
active Dragon preconditioning operand. Checkpoints and evaluations carrying an
older source identity or table remain historical.

### Open-resolution text population

The exact TinyStories replica with immutable dataset digest
`56d83264beed8f059972e7ea8ab807c76713e58c44b1ed8ee5ac831a2eb9b8e5`
was measured over source identities 0 through 511 from pushed revision
`20df7bba60a0bd02cb430521bbccff5df20a36ab`. The retained orientation receipt
is
`figures/data_evidence/tinystories_orientation_20df7bba/coefficient_population-512.json`.
It contains 72,016 approximation rows and 59,638,480 detail rows through band
11. After dividing by `sqrt(HW) * 2 ** (1-b)`, orientation classes 1 and 2
approach approximately `0.0113` RMS while diagonal class 3 approaches
approximately `0.0035`; coarse bands retain distinct measured transients.
Orientation 2 divided by orientation 1 is `1.38`, `1.85`, and `1.30` at bands
1, 2, and 3, so combining the two axis orientations would erase a measured
within-source scale difference.

The admitted degree-four Chebyshev derivation is retained at
`figures/data_evidence/tinystories_orientation_20df7bba/scale-function-chebyshev-degree-4.json`.
Maximum relative fit error / RMS log error is `8.64% / 4.30%` for orientation
1, `6.59% / 3.25%` for orientation 2, and `16.67% / 9.03%` for orientation 3.
Its coefficients have magnitude below `0.87`; the unbounded-band evaluator
uses the float64 Clenshaw recurrence on the bounded coordinate rather than
ill-conditioned monomials.

## Implemented source correction

The regressed single `coefficient_rms` authority is replaced without a legacy
branch. The binding correction is present as follows:

1. `src/data/haar_coefficient_source.py`,
   `src/data/audio_chirplet_analysis.py`, and the shared finite-product source
   preparation retain complete-document `support_rms` only for epsilon/ZTC
   significance and its compact metadata summary.
2. Three source boundary functions cover the four source cases and declare each
   complete row's statistical class and resolution band:
   `haar_coefficient_row_boundary` in `src/data/haar_task_basis.py`,
   `audio_chirplet_coefficient_row_boundary` in
   `src/data/audio_chirplet_autoencoding.py`, and the shared
   `finite_product_chirplet_coefficient_row_boundary` in
   `src/data/finite_product_chirplet_documents.py` for motion and pulse echo.
   `src/data/coefficient_population_preconditioning.py` binds those coordinates
   to one positive configured population RMS with no identity or inferred
   fallback.
3. `src/data/basis_rows.py`, `src/data/model_tensor_packets.py`,
   `src/dnn/modules/task_basis_operations.py`, and
   `src/data/task_basis_document_execution.py` carry population-sigma positions
   through the same selected/complete layouts and owned continuation spans as
   stable row identities.
4. `src/dnn/modules/task_basis_operations.py` applies `c_in` before the shared
   production embedding and matching `c_out` immediately after production
   unembedding. `tools/train_sit_task_basis.py` computes only the ordinary
   backbone coefficient objective from normalized decoder rows. The separate
   trunk-free autoembedding policy owns its own objective, optimizer, and
   backward.
5. `src/data/task_metric_relation.py` and the source-owned task relations reduce
   complete-target task-coefficient MSE, named source-form MSE, and
   channel-histogram-KL generalization after `c_out`. Autoembedding uses the
   same permitted report types through its separate policy.
6. The source configuration fragments carry the measured sparse population
   tables retained under
   `figures/data_evidence/sit_joint_coefficient_resolution_band_population_20260828_ws1_streamed/`;
   no identity placeholder is part of the joint configuration.
7. `src/data/basis_geometry.py` and
   `src/data/chirplet_source_documents.py` keep the neural header compact:
   generated root/key/edge relations remain in the refinement index rather
   than being retransmitted as metadata tokens.
8. `src/data/product_refinement.py` constructs generalized-Morton ancestry one
   refinement stage at a time and retains present CSR edge digits and the final
   row permutation instead of allocating a dense `N x E` code object.
9. The standalone bounded autoembedding reduction uses additive squared-error
   and live-scalar counts to derive its permitted MSE report. Those sufficient
   statistics remain device-local except for the compact report. Its own
   bounded trainer releases each `C -> H -> C` span after backward. Ordinary
   backbone training neither invokes this reduction nor retains an
   autoembedding objective, backward pass, receipt, or artifact page.

After this migration, an autoembedding failure means that the shared production
affine pair failed to transport normalized coefficient signal.  A raw
coefficient, audio, motion, or pulse-echo synthesis failure then has a named
location after the exact inverse scale.  The former hundred-fold audio number
has no evidentiary status under the corrected contract and must not be carried
forward as a baseline.

## 2026-09-14 estimator-gradient isolation and recovered loss weighting

> "then put a stopgrad and a ste and then a loss magnitude normalization on the pre-embedding distilled field estimator head on the first embedding layer. then a stopgrad and a ste and a loss magnitude normalization on the other one too until we better understand what we're working with. finally look up the loss weighting scheme based on the rms of the ztc field of each coefficient patch that was used in previous implementatinos and somehow regressed or dropped from this one."
>
> — User, 2026-09-14

Both instances of `EpsilonZTCEstimator` stop gradients at their incoming
production states. Their numerical RMS normalization keeps its normalized
forward value and uses an identity straight-through derivative inside the head.
Shallow distillation keeps detached deep targets. Feature production for these
heads runs without autograd; reconstruction still differentiates through the
production embedding/backbone on its own path.

Each head's combined candidate loss is divided by its detached magnitude,
floored at one, before the existing candidate/document averages. This is a
provisional isolation and loss-magnitude treatment, not gradient balancing
between reconstruction and the estimator. No candidate-span size enters the
normalization. The one floor is the fixed unit-loss normalization law, not a
source-dependent parameter. The reported normalized objective saturates at one
per candidate; it is not a raw support-error quality metric.

Historical `500b9353` introduced `epsilon_energy_balanced_band_distortion` in
`codec/sit_continuous_experiment.py`. At successful-era `b524ee5c`, it computes
complete-document coefficient RMS to define epsilon-relative live gates, then
aggregates target and error energy over each document/resolution band:

```
g_i = sigmoid((abs(target_i) - epsilon) / temperature)
N = sum_i g_i * target_i**2
E = sum_i g_i * (prediction_i-target_i)**2
relative = E / (stopgrad(N) + delta)
surrogate = E / sqrt(stopgrad(N) + delta)
loss = surrogate + stopgrad(relative-surrogate)
```

Thus the displayed value is relative squared error while the backward uses
inverse square-root target-energy weighting. Its output derivative is
`2*g_i*(prediction_i-target_i)/sqrt(N+delta)`. For binary support and negligible
delta, the zero-predictor gradient norm is two independently of target energy;
soft gates give a norm at most two. Plain relative squared error instead has a
zero-predictor gradient norm proportional to `1/sqrt(N)`.

This recovered scope is document-by-resolution-band over packed coefficients,
not a separate RMS of predicted log-ZTC values in each neural patch. The
support RMS defines gates; gated target energy defines the derivative weight.
Neither quantity replaces the neural population `c_in/c_out` relation.

The codec version was removed by `f92df3ae` on August 3. `de7c23ec` restored the
construction in `src/losses/spectral_support_preserving.py` on August 4;
`410433d7` unified its dense/counted reduction on August 11. It remains in
`749ceb31`, immediately before the shared task-basis port, and was deleted in
`9d2b8d55` on August 26. The current plain normalized coefficient MSE does not
carry that target-energy STE. This section recovers the exact history and
algebra; the estimator-isolation change does not silently substitute a new
reconstruction objective.

> "unremove the construciton which previous waves of chuds were trying to get rid of. we will undoubtedly need it"
>
> — User, 2026-09-14

The recovered energy STE is now active in backbone training through
`header.task_basis_support_energy_span_objective`. Its domain is the current
complete neural patch, following the current request's patch scope, rather
than the historical entire document/resolution band. Patch RMS in raw source
coefficient units defines the epsilon gate; gated target/error energies are
measured in the declared population-normalized neural coordinates. This is an
explicit adaptation of scope and coordinates, not a claim of bitwise recovery
of the old experiment. No predicted estimator field supplies a loss weight.

The base model configuration authors the four recovered relative epsilons
(.001, .003, .01, .03), temperature .25, denominator epsilon 1e-8, and weight
one. Each document averages over its complete patch count, independently of
physical continuation sizes and sparsity selection. Full normalized MSE remains
alongside the restored term to supply pressure outside epsilon support. The
standalone affine policy and published coefficient MSE keep their original
metric. Decoder-owned patch membership is passed intact to the shared loss;
there is no reconstruction of wide row identities, duplicate target acquisition,
second model forward, host scalar read, or epsilon-by-coefficient materialization.

The first patch-domain execution exposed the historical unbounded surrogate's
prediction-excursion problem on zero-energy patches: its encoder-backbone
coefficient gradient norm was 22,706, versus 7.67 for ordinary MSE. That exact
executed revision and evidence remain retained. The active construction therefore
uses the historical `epsilon_prediction_bounded_band_distortion` surrogate,
also present at `b524ee5c:codec/sit_continuous_experiment.py`:

```
relative = E / (stopgrad(N) + delta)
surrogate = sqrt(2) * E / sqrt(stopgrad(N + E) + delta)
loss = stopgrad(relative) + surrogate - stopgrad(surrogate)
```

For fixed gates in [0,1], its per-patch, per-epsilon output-gradient norm is
at most `2*sqrt(2)`, before patch/document averaging. At a zero predictor with
nonzero target energy it agrees with the original energy-balanced derivative
(up to denominator stabilization). Its denominator cannot disappear merely
because the target patch is zero while prediction is nonzero. Reported relative
error may still be large and is not the backward surrogate's magnitude. This
bounds the output derivative, not the shared network parameter Jacobian; the
estimator stop-gradient remains independently necessary.

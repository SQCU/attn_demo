# Embedding algebra and objective interference

Source reviewed: e1a710e6. This is source and retained-checkpoint analysis,
not a new training run. Numerical gradient reductions are retained beside this
report in `2026-09-14-embedding-gradient-algebra.json`.

## Actual linear maps

For a full RGB patch, K=8 locations and C=3 lanes give D=24. Let S be the
source-declared population standard deviation map and P the prepared patch
packing map. The input is x=P S^-1 c, with vacant slots masked. Each of the
coarsest/refined families owns E in R^(512 x D), U in R^(D x 512), and biases.
These are live slices of separately initialized 512 x 512 parameters.

Standalone production autoembedding is

    h = E x + bE
    y = U h + bU = U E x + U bE + bU.

Unpacking and the declared c_out recover coefficient units. Full backbone
training instead uses y = U F_theta(E x + bE, metadata) + bU: F includes the
encoder, latent maps, decoder, positional attention and nonlinearities. UE
alone therefore does not describe full backbone reconstruction.

For L = sum_documents ||M(y-target)||² / (B n_document), with n the complete
coefficient scalar count and M the valid-lane restriction, write
r = 2 M(y-target)/(B n). Then dL/dU = r h^T and dL/dbU=r. Standalone gives
dL/dE = U^T r x^T; the full model gives
(dF/dh)^T U^T r x^T, summed over participating patches and their dependencies.
The source normalizes before neural prediction, trains before c_out, and
synthesizes after c_out; those are distinct spaces.

Inspection of the retained initial checkpoint's live RGB matrices gave:

| Family | E singular min/max | U singular min/max | ||UE||2 | ||UE-I||F/sqrt(24) |
| --- | --- | --- | --- | --- |
| coarsest | .461716 / .680607 | .464269 / .685608 | .153180 | 1.006220 |
| refined | .459312 / .681889 | .453042 / .680091 | .150421 | 1.000326 |

E has full column rank. Padding/slicing does NOT mathematically prevent a
consistent left inverse. U is independently initialized, not that inverse;
independent encoder/decoder projections also existed in the successful older
model. Their independence alone is not a regression.

A real remaining initialization mismatch is that E is initialized with
fan-in 512, then sliced to 24 inputs. Measured E standard deviations are
.02558276 and .02550892. Historical nn.Linear(patch_dimension, H) initializes
using the actual input dimension. Under matched independent unit-variance
inputs, the present projection's output variance is 24/(3*512)=1/64,
versus 1/3 for actual fan-in 24: a 4.62-fold amplitude difference. Sparse
vacancies reduce active input further. This identifies an initialization
regression, not a demonstrated isolated cause of trained collapse.

## What support estimation means and how it is normalized

The epsilon-ZTC estimator predicts critical log-epsilon and positive precision
for candidate refinement edges. At a sampled log-epsilon it predicts survival
with logit = precision * (predicted_log_critical_epsilon - sampled_log_epsilon).
It learns support selection, not coefficient reconstruction. The shallow
estimator fits the target and detached deep predictions with unit-Huber error;
the deep estimator fits the target and observed survival with Huber plus BCE.

`epsilon_ztc_estimator_relation.py` averages over candidate edges per document.
`train_sit_task_basis.py::_packed_training_cover_round` separately averages
coefficient squared error over complete scalar counts, then divides all task
contributions by optimizer batch size. Fixed task weights are applied before
backwards accumulate into shared parameters. This is cardinality normalization,
not adaptive task-gradient balancing. Global clipping cannot correct relative
weights or a conflicting direction.

Huber bounds the derivative with respect to its scalar prediction. It does
not bound the estimator/embedding Jacobian multiplying that derivative. Loss
value normalization is likewise not equivalent to shared-gradient normalization.
For example, a large log-target residual has a large Huber value but saturated
slope; BCE precision introduces its own multiplicative derivative.

The retained 16-document initial-checkpoint diagnostic measures:

| Shared group | Support/reconstruction gradient norm | Cosine |
| --- | --- | --- |
| coarsest embedding | 39.91 | -.002779 |
| refined embedding | 117.13 | -.057196 |
| encoder backbone | 5.47 | -.046716 |

Across measured disjoint parameter groups, ||g_reconstruction||²=397.645389
and g_reconstruction dot g_support=-566.741337. With equal weights,
g_reconstruction dot (g_reconstruction+g_support)=-169.095948. Thus a small
unpreconditioned descent step on their sum has positive first-order change in
reconstruction loss on this diagnostic. On the refined embedding alone that
dot product is -453.270083. Metadata RVQ objectives have zero measured gradient
on the coefficient embeddings/backbone, so they are not the interfering branch
identified here.

These are diagnostic BF16 gradients at initialization; production uses FP32
buckets and Adam. Actual optimizer interference depends on its moments and
preconditioner and must be measured through a real update. Equalizing raw
norms would address magnitude imbalance but does not establish compatible task
directions or equal influence after Adam. A detached, lagged task scale based
on shared-parameter gradient magnitudes is a plausible correction; it must be
realized once for the optimizer batch, without duplicate forwards, host syncs,
or replacing source preconditioning. No unmeasured balancing algorithm is
claimed implemented or successful in this review.

## Historical regression and lattice interpretation

At b524ee5c, the successful image encoder uses nn.Linear(patch_dimension,H)
for actual packed patch dimensions. Its trainer calls reconstruction_losses;
its control objective combines prefix Charbonnier, epsilon-conditioned relative
and marginal band terms and document statistics. This was not the current
plain coefficient MSE plus shared support-estimator objective.

The retained `docs/continuous_sit_scale_balancing_20260801.md` reports the
fine-1024 control's ten-minute spatial correlation .92784 and no unconditional
collapse in its compared runs. It also reports rejecting auxiliary inactive-
support penalties: baseline finest relative error .498 versus .781 and 1.635
at matched 170 seconds, despite a bounded output derivative. Its explicit
finding was that bounding the output derivative did not isolate shared decoder
parameters from objective conflict. The current Huber-only correction repeats
that incomplete remedy, albeit for a different support objective.

The old and new corpora, objectives and optimizer batch schedules differ; these
are architectural/history findings, not a matched causal ablation. Recent
retained text runs completed only two optimizer updates inside 600 seconds;
the third completed after approximately 791 seconds. Their OCR stayed empty
although coefficient MSE decreased. The current eight-location patch evidence
has no optimization updates and must not be presented as trained recovery.

Under squared error an input-independent decoder can improve loss by predicting
the conditional mean given metadata and patch slot. Near-zero mean detail
coefficients and common low-frequency content encourage average outputs. A
shared nonzero pattern across wavelet locations/orientations can synthesize a
periodic lattice. Biases and contextual outputs permit this without a broken
packing inverse. This is a concrete representable failure mechanism, not proof
that every displayed lattice has this cause. The measured adverse task-gradient
interaction, weak input initialization, lost older objective geometry, and very
few optimizer updates are tangible regressions/confounds to resolve. Exact
pack/unpack correspondence alone cannot resolve them.

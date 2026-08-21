# Eval-metric regression archaeology, 2026-08-21

Why current evaluation metrics are trash relative to the last endorsed
runs (which autoencoded text with trivially recoverable glyphs), traced
to dated configuration and source shifts with numbers.  The failure is
not primarily model quality: it is one constant that acquired three
meanings, plus an evaluation protocol that stopped measuring what the
endorsed protocol measured, all landed while the quality instrument was
broken.

## Correction (2026-08-21, user)

The budget was never legitimately a data-configuration key at any
value.  The endorsed law is a model-side sampling configuration:
`model.sparse_multilod.sample_weighting` with
`log_uniform_count_budget` and count bounds (approximately 64 to
1024), an OOM-normalized distribution in which draws of 64-128
embeddings carry the same expected mass as draws of 512-1024, with
epsilon/ZTC-estimation-ordered truncation (which may prune leaf to
trunk) preferred over scale truncation.  The in-tree witness is
`configs/sit_sparse_multilod_humansand_log_uniform_64_1024_10min.json`,
which pairs exactly that sample-weighting law with an UNBUDGETED data
configuration.  The `rejection.budget` field in the arms data configs
was inserted without instruction and retained despite repeated
noncompliance findings; the fixed value 128 was a point-mass collapse
of the endorsed distribution placed in the wrong layer.  The data
configs are restored to the inert null; no budget belongs in the data
layer at any value.

## The constant: rejection budget 128

- Pre-2026-08-15 the arms data configs carried `"budget": null` — the
  rejection family was inert; routes were epsilon-only; targets were
  full documents.  The endorsed dense render and the 2026-08-11
  campaign evaluated in that world (text glyphs recoverable because
  nothing truncated them).
- `5c6faec54` (08-15 21:35) set `"budget": 128`.  Meaning one: a
  route-sampling rate operand for the training curriculum.
- Evaluation inherits the training data configuration, so 128 silently
  became meaning two: the evaluation rate point.  Every strict eval
  since decodes at most ~128 rows per document, where full mid-anchor
  supports measure in the thousands (about 3 percent of support).
  Glyphs are categorically unrecoverable at that rate: the
  coefficient-basis truncation floor, not the model, caps OCR at zero
  and correlation at blur.
- `54188790f` (08-18 19:15) fused budgeted expansion into the analytic
  SOURCE and bound the same `device_rejection_integer_operands` tensor:
  meaning three — the ground-truth tree itself is now truncated to
  budget times cells-per-brick.  From then on training targets, tau
  fields, and both sides of every evaluation are 128-brick objects.
  The same commit family carries the eval-only illegal-memory crash.

`128` carries no provenance tag.  Under the no-undeclared-inductive-
biases resolution it is the binding constraint on every quality metric
in the repository.

## The epsilon protocol shift

Current data configs sample epsilon log-uniform on [0.001, 0.03] with
`anchor_probability: 0.0`, and evaluation samples it per view.  The
endorsed protocol evaluated at fixed anchors per rate point and
reported per-anchor curves (the strict-codec contract demands curves
against retained rows).  Sampled-epsilon single-point averaging mixes
rate points: high-epsilon draws are near-empty by construction — a
measured public draw decoded a FOUR-token route at ln eps -3.52 for a
4096-pixel document — and those views render all-black, then average
into the means.

## Numbers

| quantity | endorsed era | now (10-min arms) |
| --- | ---: | ---: |
| GT/dense-route MSE (dragon) | 0.0022 | 0.0216 (reference vs truncated GT) |
| GT/dense-route histogram W1 | 0.0141 | 0.104 |
| public spatial correlation | 0.63 (best sparse, 08-11) | 0.16-0.18 |
| public route retention | 8-21 percent | 40.5 percent (improved) |
| allblack_or_unconditional_collapse | n/a | 0.656 (null floor 0.625) |
| centered R2 (public) | n/a | -2.21 (null +0.40) |
| coefficient MSE, coarsest prefix, public vs GT-route | n/a | 6.96 vs 1.34 |
| B target NLL | 0.758 (08-16 receipt, 10k images) | 3.4-3.7 (1.8M images) |

Readings: route retention doubled while renders collapsed — the
collapse is rate-point and reference truncation first, transport
second.  The GT-route "healthy" control (corr 0.933) was itself scored
against the budget-truncated reference, which is why its MSE and W1
are 10x and 7x worse than endorsed despite similar correlation: the
metrics cannot see content that neither side possesses.  The B-NLL
regression carries a corpus caveat (dragon-only arms versus
dragon+text) and a supervision-density confound: 128-row carriers
supply far fewer field-supervision events per image than full
documents.

## Sequence of the blindness

Budget armed 08-15; HOF sampler 08-16; bounded-rejection evaluation
08-17; source truncation 08-18 — while the strict evaluator was broken
from 08-17 (scatter dtype, fixed 08-20 as `ebc1b10e`) and crashing from
08-18 (expansion-path illegal access, still open).  Every semantic
shift landed unmeasured.  The 08-20 ablation runs were the first
strict renders since and measured the composition of all of it.

## What restoration requires

1. Evaluation must decouple its rate point from the training
   curriculum: fixed anchor epsilons, unbudgeted (or explicitly
   rate-swept) reference documents, per-anchor reporting per the
   strict contract.  The budgeted-evaluation feature is a separate
   experiment, not the default eval.
2. The source expansion budget must be a distinct declared operand,
   not a rebinding of the route-sampling budget tensor: ground-truth
   extent and route rate are different quantities with different
   owners.
3. The expansion-path illegal access (its own receipt trail) blocks
   any of this being measured at HEAD and remains the open repair.
4. `128` needs a provenance tag or deletion per the binding
   resolution.

## Close-out, 2026-08-21

The strict evaluator now completes at HEAD on unbudgeted references.
Repair chain: scatter dtype cast (ebc1b10e), evaluator training-key
entitlement wall plus data-config restoration (b4e108c54), histogram
binning totality (968734e6), and one non-finite resolution at the
metric-battery entry.  The expansion-path illegal access remains open
but sits only on the budgeted-evaluation path, which is a named
experiment, not the default eval.

Honest unbudgeted public evaluation of the stub-trained reference
checkpoint: spatial correlation 0.0, histogram W1 0.486, coefficient
MSE non-finite (the checkpoint emits NaN coefficients on rows outside
its training distribution, and the coefficient ledger now reports that
truthfully while the image battery resolves it to charged black mass).

Why the models cannot encode images: they never saw one.  Telemetry
shows 29-30 retained rows per image from tick 5 through tick 897, four
scales throughout, scale admission never passing ("awaiting
estimator-authored A and B routes", zero A-estimator-authored documents
at the reference arm's final tick).  Training bandwidth in honest
units: about 93,000 rows/second; the nominal 3,123 images/second was
denominated in 30-row stubs.  No kernel or accelerator regression
exists: model+loss+backward held a flat 33.4 ms per 128-image update
(261 microseconds per image, consistent with the shrunken documents),
zero skipped updates, healthy phase distribution throughout.  The
machine was fine; the task was fake.

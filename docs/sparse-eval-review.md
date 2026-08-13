# Sparse-domain evaluation review — measures, ablations, instruments

Round-two review, 2026-08-13. Spec-first: no implementation until this
survives owner read. Companion to
`docs/implementation-supersession-equivalence-tickets.md` and
`SPARSE_DATA_PARITY_SPEC.md`. File:line citations refer to current main.

## 1. The thesis the successful runs actually encoded

The canon evaluation battery is not a generic codec quality suite. Each
instrument is a **measure on a quotient of image space, constructed to
vanish at perfect reconstruction, with nulls supplying its scale**:

- the SDF/SVG fitter is a *topological* instrument: fitted level-set
  contours compared as point sets/measures (transport and W1 distances
  over contour space) — not task-level, strictly topological;
- the color histogram is the pushforward measure of the image under the
  color map, compared by W1/EMD;
- covariance distances are second-moment measures;
- MSE is the deliberately included naive metric whose untrustworthiness
  on this content family (contours, glyphs, dragon curves — semantics
  carried by level-set topology, not pointwise intensity) is itself one
  of the demonstrations.

The `complete_content_scales` sweep is **scale-dropout ablation, not a
rate ladder**: block-scales are dropped from the same documents and the
measure battery is re-run. Canon's own numbers state the demonstrated
behavioral quality: `sdf_svg_recovery` is 0.93 at prefix 1 and the
topological measures saturate by prefix 2, while MSE keeps falling
through prefix 4 — **level-set topology is coarse-band-complete; fine
bands carry texture/photometric refinement**. That structural alignment
is what makes zero-tree sparsity semantically safe, and the specificity
of the measures is the hypothesis.

Consequence for the sparse/estimator domain: route sampling and
epsilon sampling are **new ablation axes of the same kind as scale
dropout**. The evaluation program extends by running the same measure
battery under the new ablations and by constructing new measures (with
the same vanish-at-identity, null-referenced discipline) for the new
objects: sampled route trees and predicted critical-epsilon fields.

### 1.1 The full program, stated plainly

The work trains on purely synthetic procedural data and evaluates on
natural images, at roughly nanogpt-speedrun scale — and the sakuga arm
already returned the first verdict on that grandiosity: the encoder
prior generalizes with excellent mediocrity. On unseen
off-distribution frames it **recovers coarse geometric structure with
fine-detail distortion** — the same band-ordering it exhibits
in-distribution — rather than recovering nothing; and the
epsilon-ZTC field retains accuracy at the canon epsilon magnitudes on
those frames. Those two facts jointly ground a measurable conjecture:
the rapidly trained prior can *compress unseen data*, at worse
distortion per unit rate than in-training data, with the gap
shrinking if training later admits the new data type. The 4.3 program
run on the sakuga arm through the sampled-epsilon source is the direct
test.

The hypothesis class under test is therefore not "no inductive bias":
it is the **measurement and comparison of inductive biases** —
architecture features, losses, encoding choices — under wallclock
descent and the measure battery, per the admission-gate discipline.
There is no external comparator in the literature for this regime
(no published generalizing neural codec demonstrates multi-band
feature recovery inside an hour of training), so the internally
constructed instruments carry the entire argument, and **figure
rendering is central to the experimental approach**, not reporting:
a measure without its rendered evidence and nulls is not yet an
instrument.

Practical note: most of what sections 4.1-4.3 require is **code review
and assemblage of pre-existing mechanisms** (see the half-built
inventory in section 2) — per-mode renders exist, the prefix machinery
compares one input at multiple scale budgets, the sampled-epsilon
source compares one input at multiple token budgets per scale, and the
tree renderer and matched-count kernels exist unwired. The assemblage
must carry its hypotheses: every figure states which ablation it
varies and which measures it reads.

## 2. Instrument inventory (verified against code)

Present and shared by both paths (`codec/terminal_codec_evaluation.py`,
`codec/eval_figures.py:232-320`, `codec/export_metrics.py`):
6-panel evidence strips (input, recon, histogram, |error|, recon
covariance, |error| covariance) + SDF contour SVGs, per view per
scale-prefix; image statistics; image-statistic nulls (2 nulls x 9
coordinates, `export_metrics.py:723-736`); geometry nulls (4 nulls:
wrong_image, channel-mean, black, oracle-thumbnail,
`export_metrics.py:801-808`).

Sparse path additionally (`codec/sit_sparse_multilod_checkpoint_evaluation.py`):
full artifact sets for **every** route mode and draw (17 report
directories per checkpoint at 3 modes x 8 draws) — renders for sampled
modes exist; what is missing is composition and aggregation, not
rendering. `route_matrix.json` aggregates exactly five routing scalars
across draws (:703-738, `count` = draws); image/coefficient metrics are
never aggregated across draws.

Half-built and unwired (the "partially implemented for the last phase"
inventory):

| capability | exists at | status |
| --- | --- | --- |
| SDF/contour panels in evidence strips | `eval_figures.py:133,163` (`_sdf_panel`, `_contour_panel`) | written, never called |
| trajectory montage | `eval_figures.py:322` | used only by `tools/compare_strict_codec_evals.py` |
| spatial route-tree render (observed/probability/signed-error) | `codec/morton_graph_visualization.py:167-207` | used only by `tools/measure_dragon_morton_graph_pdf.py` |
| OCR report in sparse eval | `sit_sparse_multilod_checkpoint_evaluation.py:453-457` | implemented, no config carries the `ocr` key |
| per-epsilon accuracy buckets | `tools/train_sit_epsilon_ztc_field.py:180-186` | probe trainer only; neither checkpoint eval |
| join-coverage denominator (`present`-gated `matched_count`) | `src/data/sparse_tree_statistics.py:236-281` | correct kernel exists; not used by either eval |
| rate-distortion data | `continuous_rates`, per-prefix statistics in every eval.json | data present; no R-D figure exists anywhere |

## 3. Broken or misdefined instruments (retire or repair before citing)

1. **Route "accuracy" is semantically misdefined**
   (`src/dnn/modules/counted_epsilon_ztc_route.py:438-529`):
   - compares predicted 4-bit masks against the epsilon-thresholded
     *field* mask, not the target tree; join-miss rows carry target
     mask 0 (loaded `other=-inf`) and still count as supervised;
   - denominator is all executed rows, so unmatched rows where the
     model emits mask 0 count as correct;
   - `b_accuracy`'s target is **A's sampled route**, not ground truth
     (`sparse_multilod_sit.py:1370-1385`) — it is an A-agreement
     statistic mislabeled as accuracy;
   - with fixed sample keys the denominator is checkpoint-invariant;
     the observed constant 0.140625 (= 9/64) across different
     checkpoints is consistent with a collapsed constant mask pattern.
   Disposition: retire from all arguments; replace per §4.2.
2. **`b_location_mae` (~29.7 nats) mixes clamped and unclamped
   supports** (`src/losses/epsilon_ztc_field.py:163-179`): the target
   is clamped into the ~3.4-nat anchor window, the prediction is
   unbounded, and dead children carry a −87.34-nat sentinel. The value
   is unnormalized by the anchor span and uninterpretable.
   `a_b_location_mae` is A-vs-B agreement, no ground truth; the sparse
   reduction divides both by the B edge count
   (`src/losses/sparse_multilod.py:505-506`).
3. **`compared_scalar_count` draws from two different count sources**
   (stored target valid counts vs the analytic `_valid_count` formula,
   `codec/sparse_coefficient_evaluation.py:72-108`), and the reference
   support is unnamed: under sampled routes and sampled-epsilon pruned
   inputs the metric is undefined until the reference support
   (GT-at-floor / GT-at-sampled-epsilon / realized) is part of the
   metric's name.
4. **Collapse-fraction black-reference gate** is blind on
   dark-majority content (sakuga row-8: visually collapsed
   reconstruction, metric 0.0).
5. **Figure provenance**: no strip header carries route mode, draw,
   sampled epsilon, or realized token count; same-sample-key reports
   from different distributions are visually indistinguishable (this
   has already caused one confusion in this project's history).
6. **SVG fitter validity is unaudited**: canon's own
   `boundary_sdf_svg_recovery` ceiling (~0.59) on strong
   reconstructions is consistent with fitter degeneracy rather than
   reconstruction failure. The fitter realizes the intended
   contour-measure only as well as it fits; instrument error and
   reconstruction error are currently confounded.

## 4. Required evaluation program (spec, in priority order)

### 4.1 Route-mode ablation battery (question 1)
- Run and REPORT the existing measure battery under
  ground_truth/a_only/b_only as a first-class comparison: per-measure
  tables and null-scaled deltas vs ground_truth routing, aggregated
  across draws (mean, spread, min/max envelope) — the renders exist,
  the aggregation and composition do not.
- Side-by-side strips (input | GT-routed | A-routed | B-routed) with
  provenance headers (mode, draw, sampled epsilon, realized
  tokens/pixel). Compose from existing per-mode renders.
- Spatial route-tree diff: false-admit and false-prune brick masks per
  scale over the input; wire the existing
  `morton_graph_visualization` renderer into the checkpoint eval.
- Error decomposition on support intersection vs symmetric difference:
  distortion attributable to mis-routing vs regression on correctly
  routed rows.

### 4.2 Estimator measures (question 2)
- **Tree transport measure**: admitted-brick sets as energy-weighted
  spatial measures per scale; GT-vs-sampled compared by transport/W1
  per scale, zero iff routing is perfect; nulls: wrong-epsilon oracle
  tree and shuffled-support. This replaces route "accuracy".
- **Join-coverage accounting**: export `present`/matched-row counts
  (the correct kernel exists in `sparse_tree_statistics.py`); every
  estimator statistic reports its matched denominator.
- **Calibration**: reliability diagrams for the over-threshold
  probability per scale and per epsilon bucket; the `precision` head
  is currently never audited.
- **Field distance**: predicted vs measured log-critical-epsilon field
  compared as a function restricted to the valid support (per-scale W1
  of the induced measures and sup-norm), rendered as images with error
  maps; nulls: constant-field and shuffled-field predictors. Replaces
  location-MAE.
- **Implied R(epsilon)**: admitted rows vs epsilon for each estimator
  against the oracle curve — the rate-control error, per arm.

### 4.3 Per-unit-token measures (question 3)
- The measure battery traced along the epsilon ablation: one curve per
  measure (null-scaled) vs realized tokens/pixel, per arm, with
  GT-routed and estimator-routed traces on shared axes; the vertical
  gap at matched rate is the routing tax.
- Iso-rate discipline: cross-arm and cross-run claims conditioned on
  matched epsilon or matched tokens/pixel (documents now vary 64x in
  area; raw token counts are incomparable).
- Bits accounting restored to the sparse path: route bits + RVQ
  metadata bits + coefficient payload bits per document; re-enable the
  implemented OCR report (config key only) and port the text-rate
  byte-anchored comparison (JPEG anchors, BPE recovery) whose sparse
  analogue currently does not exist.

### 4.4 Instrument calibration protocol
- Zero-point: evaluate identical-pair inputs through the full battery;
  every measure must reduce to ~0 (fitter degeneracies surface here).
- Null-point: evaluate the wrong-image null pair; every measure must
  sit at its null scale.
- Fitter audit: fit known synthetic contours (exact SDFs) and report
  fitter-only distance; separates instrument error from reconstruction
  error. These run through existing evaluation entry points as
  evaluations, not tests.

## 5. Explicit non-goals of this round
No implementation in this document's scope; the sequencing decision
(which of 4.1-4.4 lands first) is the owner's. Item 3 dispositions
(retire vs repair) take effect immediately in *interpretation*: no
argument in the ledger should cite route accuracy, b_location_mae, or
un-named-support coefficient MSE from existing reports.

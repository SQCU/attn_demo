# Geometric evaluator repair plan

## Outcome

The repaired evaluator will produce one retained statistical relation over
evaluation coordinates. Geometry fitting, image statistics, controls,
population comparisons, summaries, and evidence are compositions over that
relation. A leaf may reduce pixels, contour samples, or coefficient values for
one coordinate; it may not erase the document, rate, control, field, level, or
component coordinate that gives the result its statistical meaning.

The repair does not preserve historical scalar scores. When a comparison is
needed, every checkpoint, configuration, and data mixture participating in the
comparison is rerun through the same selected evaluator implementation.

## Decisions already fixed by the review

- Rendered-image reconstruction geometry is measured after a bounded
  device-resident inverse-Haar view. Route-tree and coefficient-support
  geometry are separate relations. "Terminal" describes the bounded
  evaluation coordinate, not a transfer to the host.
- Candidate hierarchy depth is source geometry, not a second rate mechanism.
  The rate relation retains the globally sampled coefficient-block count and
  continuous payload size. Neither is called a coded bitrate until the
  content representation is discrete.
- Per-document measurements and their experimental coordinates are primary
  outputs. Means, quantiles, plots, and report rows are terminal views.
- Geometry evidence consumes the measured relation. It does not prepare and
  measure the target and reconstruction a second time.
- Variable numbers of levels, contours, components, and holes use flat counted
  columns with coordinate IDs and offsets. They are not padded into fixed
  object slots.
- Target and reconstruction pass through the same geometry-description
  functional. A target-derived threshold may be an operand of the historical
  baseline, but target data does not privately choose a different
  reconstruction algorithm.
- The current threshold masks, approximate distance transform, axis-aligned
  segment soup, family averages, and representative-slice selectors are not a
  fitted SDF or polygon topology.

The exact fitted-SDF algorithm and its execution backend are not fixed by the
history review. They are selected by direct behavior and performance on the
current evaluation distributions after the dataflow repair makes candidates
interchangeable at one leaf boundary.

## Functional dataflow

The existing evaluator algebra in
`codec/evaluator_statistical_dataflow.sml` remains the outer program. Geometry
adds descriptors and ragged measurements without changing that algebra:

```sml
type coordinate =
  { sampleKey : sampleKey
  , rate : rate
  , control : control
  }

type rate =
  { retainedEmbeddings : int
  , continuousPayloadBytes : int
  }

type observation =
  { coordinate : coordinate
  , target : deviceImageView
  , reconstruction : deviceImageView
  }

type geometryDescription =
  { coordinateIds : int vector
  , descriptorIds : int vector
  , levelIds : int vector
  , componentOffsets : int vector
  , contourOffsets : int vector
  , values : real vector
  }

val rasterView : countedCoefficientCarrier * rate -> deviceImageView
val describeGeometry : deviceImageView -> geometryDescription
val compareGeometry :
  geometryDescription * geometryDescription -> measurementRelation

val observations = tabulate sampleKeys rates controls pairAt
val images = liftMany imageMeasures observations
val targetGeometry = memoizedMap describeGeometry targets
val reconstructionGeometry = map describeGeometry reconstructions
val geometry = lift compareGeometry (targetGeometry, reconstructionGeometry)
val complete = derive populationMeasures (concatenate #[images, geometry])

val summaries = summarize distributionReducer complete
val evidence = selectEvidence evidenceSelector complete
```

The device lowering is columnar. Scalar metric columns remain contiguous
device tensors. Ragged geometry uses flat device arrays plus document/rate/
control/descriptor/level/component IDs and offsets. Names are host-side schema
metadata, not one Python record per measurement. Only explicitly selected
artifact tensors and compact relation columns are published through
double-buffered asynchronous arrivals after all evaluator work is complete.

## Module boundary after repair

The target is four narrowly scoped functional units rather than another
parallel evaluator:

1. `codec/statistical_relation.py` owns coordinate columns, concatenation,
   joins, paired/permuted derivations, ragged offsets, and explicit terminal
   reductions.
2. A geometry-description leaf under `src/data/` maps one bounded device image
   relation to fitted fields and ragged level-set/component data. It owns no
   rate traversal, controls, evidence selection, or reporting.
3. A geometry-comparison leaf under `src/data/` maps two descriptions to raw
   per-descriptor/per-level/per-component measurement columns. It owns no
   document reduction.
4. `codec/geometry_statistical_program.py` lifts those leaves over the shared
   coordinate relation, constructs controls through the same path, and caches
   target descriptions. `codec/terminal_codec_evaluation.py` only composes
   the statistical program with terminal log and evidence consumers.

`codec/eval_figures.py` remains an artifact encoder on the accelerator
workstation. It receives explicitly selected tensors after asynchronous
arrival plus retained descriptor payloads; it contains no measurement code or
geometry-family decision tree. The MacBook is neither an evaluator nor a data
processing epilogue.

## Work tickets

### 1. Make experimental coordinates honest

- Replace the overloaded integer `rate_values` interpretation with explicit
  scale-depth, retained-embedding-count, and continuous-payload columns.
- Give controls their own axis. Stop passing controls through the rate-shaped
  argument of `evaluate_geometry_ragged`.
- Replace `expand_document_subset` NaN padding with explicit sample-key and
  defined-coordinate columns. A metric evaluated on a selected document set
  remains a selected relation rather than pretending it measured every row.
- Keep source/rate/evaluation sampling in configuration composition, not in a
  metric leaf.

### 2. Remove the first information-loss boundary

- Change the geometry leaf to return every measured descriptor and level for
  each document and rate.
- Remove the per-image family means in
  `analyze_prepared_image_geometry`. Family summaries become ordinary
  terminal group-by reductions.
- Retain fit residuals, defined counts, component counts, and empty-support
  status as columns rather than substituting a plausible scalar.
- Replace the duplicate dense and ragged traversal functions with one lift
  over coordinate arrays.

This ticket is behavior-preserving for the existing threshold-based leaf:
grouping the new raw relation by the old prefixes and applying the old mean
must reproduce the old document rows on the same literal terminal images.

### 3. Establish one geometry-description call

- Extract field construction, threshold-baseline description, SDF creation,
  and contour extraction from the 1,094-line
  `src/data/sdf_svg_metrics.py` into one callable description boundary.
- Resolve the callable once from the evaluation configuration. Do not branch
  by source family inside the leaf.
- Batch device image views and remain in the accelerator tensor backend
  throughout the leaf. Remove NumPy, repeated backend conversions, host scalar
  reads, and per-slice worker dispatch.
- Prepare each target description once and share it across all rates and
  controls.

At this boundary the current threshold implementation is only a temporary
reference implementation used to complete ticket 2. It is not a second
production evaluator.

### 4. Replace thresholding with fitted geometry

- Implement the selected continuous geometry fitter behind the same
  `describeGeometry` call.
- Return the fitted field together with calibration/fit residuals so a poor
  description is visible rather than silently converted into confident
  geometry.
- Extract continuous level sets with interpolation and explicit ambiguous-cell
  handling, then assemble segments into rings and components with hole/nesting
  metadata.
- Derive any convex-hull or envelope summaries from those retained components.
  The hull implementation is an interchangeable numeric leaf; it does not
  alter traversal or reporting.
- Fit target and reconstruction independently with the same callable, then
  compare them in common normalized image coordinates.

The concrete fitter/backend is chosen only after candidate calls expose the
same outputs and can be run over the same relation. This avoids encoding a
premature algorithm choice into the evaluator orchestration.

### 5. Return geometry measurements, not a headline score

The comparison leaf returns separate raw columns for the quantities it can
actually compute, including:

- fitted-field and SDF disagreement;
- contour transport and contour mass/perimeter disagreement;
- filled-support transport and area disagreement;
- component count, component correspondence, and hole/nesting disagreement;
- component-hull area, perimeter, centroid, and covariance disagreement; and
- fit/calibration residuals for target and reconstruction.

A combined score, if useful, is a named terminal derivation over these columns.
It is not computed inside the leaf and does not replace them.

### 6. Apply the same relation to controls and context conditioning

The derivations this ticket must expose (null dominance, rate elasticity,
conditioning ladder) are specified in
[`evaluator-degeneracy-presentation.md`](evaluator-degeneracy-presentation.md).

- Construct identity, wrong-image, black, per-image-channel-mean, and
  thumbnail controls as ordinary coordinate values and pass them through the
  same image and geometry leaves.
- Implement correct-pair versus permuted-pair context conditioning as a
  population derivation over retained document descriptors. Preserve the
  paired and permuted columns used to derive it.
- Join reconstruction metrics by sample key before calculating paired deltas.
- Keep histogram, covariance, OCR, geometry, coefficient, and route measures
  as separate columns that share coordinates. Geometry does not stand in for
  any of the others.

### 7. Make evidence a terminal selection

- Delete `ImageGeometry.representative_*` and the matching conditional chain
  in `_contour_panel`.
- Select evidence rows by an explicit predicate over coordinate and metric
  columns. Record the selected descriptor/level/component IDs in the artifact
  manifest.
- Make `write_evidence_png` and contour/vector export consume already-measured
  image, covariance, histogram, and geometry data. Remove the second geometry
  preparation/analysis loop from `evaluate_terminal_reconstructions`.
- Preserve the existing input, reconstruction, color-histogram, absolute-error,
  and covariance panels. Add fitted-field/level-set overlays from the selected
  retained rows rather than from hidden family preference methods.
- Every evaluation run emits representative figures and the raw relation from
  which they were selected.

### 8. Lower the program once and retire the superseded code

- Project sparse Haar coefficients to the bounded device view once per
  document/rate and share the result across metrics which request that
  evaluation size.
- Use one batched geometry call over the selected coordinate set; remove
  `ThreadPoolExecutor` scheduling around individual field/level pairs.
- Keep dense materialization confined to the explicitly bounded device metric
  raster. No dense coefficient tree, native-size raster, or route mask is
  introduced.
- Delete the old family aggregators, selector methods, fake
  `marching_squares_segments`, approximate jump-flood distance transform if it
  has no remaining caller, handwritten representative-only SVG path, duplicate
  terminal evidence measurement, `evaluate_geometry_batch`, and
  `mean_geometry_statistics`.
- Remove compatibility shims after the paired behavior-preserving refactor has
  been rerun. There is one production evaluator call graph at the end.

## Evaluation sequence for the repair

### A. Information-preserving refactor

Run the old threshold leaf and the newly lifted threshold leaf on the same
fresh terminal exports. Compare raw old document rows with the exact group-by
view of the new relation. This comparison concerns ticket 2 only; it does not
make the old metric scientifically authoritative.

### B. Selected-evaluator comparisons

After the fitted leaf replaces the threshold leaf, rerun all artifacts in a
comparison through that selected implementation. At minimum, use:

- the endorsed dense checkpoint/configuration;
- the sparse candidate checkpoint/configuration;
- every requested rate/scale truncation for the same sample keys; and
- the same identity and collapse/context controls.

Do not compare a newly computed value with a stored historical scalar from a
different evaluator.

### C. Required outputs

For every rate and control, retain:

- per-document histogram, covariance, OCR, geometry, and reconstruction
  columns;
- per-descriptor/per-level/per-component geometry columns and fit residuals;
- empirical distributions and paired deltas;
- candidate hierarchy depth as geometry, plus globally retained embeddings
  and continuous payload bytes as rate; and
- evidence manifests pointing to the exact relation coordinates displayed.

The resulting report must let a reader inspect rate behavior, image adherence,
and input-context conditioning without inferring them from one pre-averaged
number.

### D. Execution evidence

Record sparse inverse-Haar view, geometry description, geometry comparison,
population derivation, asynchronous publication, serialization, and artifact
encoding times separately.
The geometry repair must not add work to training or the codec NFE. Within
evaluation it should eliminate duplicate preparation and the current
per-field/per-level dispatch shape rather than hiding it behind fewer logged
events.

## Change discipline

Each ticket changes one functional boundary and its direct callers. A ticket
does not edit kernel dependency pins or sweep unrelated run configurations.
Configuration migration, if required, is a separate mechanical change using
one updater rather than repeated manual edits. Source-shape comparison is used
after the implementation to confirm that the megafile, copied selectors,
positional call surface, and duplicate traversal edges were actually removed;
it is not a runtime verifier or a substitute for rerunning the evaluator.

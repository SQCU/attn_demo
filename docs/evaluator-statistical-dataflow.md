# Higher-order statistical evaluator dataflow

The evaluator is a map over experimental coordinates followed by optional
derivations and explicit terminal folds. Pixel, coefficient, contour, or text
reduction within one sample is part of a measure. Reduction across samples is
not.

The reference algebra is
[`codec/evaluator_statistical_dataflow.sml`](../codec/evaluator_statistical_dataflow.sml).
It makes the important authority boundary syntactic: a leaf measure receives
one `(sample, rate, control, target, reconstruction)` pair. It never receives
the dataset, so it cannot average the dataset to avoid returning values.

## Program

```sml
val pairs = tabulate sourceIdentities rates controls pairAt
val scalars = liftMany measures pairs
val descriptors = retainDescriptors descriptorMeasures pairs
val complete = derive populationMeasures (concatenate #[scalars, descriptors])

logRelation complete
logSummaries (summarize distributionReducer complete)
selectEvidence evidenceSelector complete
```

The primary result is `complete`, not its summary. A summary is a materialized
view over the relation and may be deleted and recomputed without running the
codec or any leaf measure again.

Task-basis evaluation applies this same rule to coefficient-primary and
named-synthesis-secondary measurements. Both are `TaskMetricRelation` values
containing explicit tables and axes. A reduced one-row secondary carrier is
forbidden because it discards mel time, video time, channel, and spatial-error
coordinates before the terminal evaluator can retain or visualize them.

The device relation and its host receipt are distinct storage phases of that
same grammar. Tables named in `retained_population_tables` cross with their
coordinates and columns. Every other table—including the full coefficient
union—remains on device; only per-column finite count, undefined count, sum,
square-sum, minimum, and maximum cross the host boundary. Receipts combine
those sufficient statistics before serialization, so population mean and
variance remain exact without materializing suppressed rows on CPU. A later
serializer may not recreate the omitted population from a dense list.

The crossing is two typed CUDA arrivals, not a direct tensor migration. Axis
coordinates and finite/undefined counts occupy an exact `int64` double buffer;
retained metric columns and the four floating sufficient statistics occupy an
exact `float64` double buffer. Evaluation retains at most two live relation
arrivals per result stream. A third publication consumes the oldest arrival,
and a ragged layout change drains both leased slots before allocating the next
fixed layout. Suppressed populations are reduced one column at a time in
bounded device chunks, so `coefficient_union` never acquires a population-sized
`float64` widening or a table-sized finite mask merely to produce its compact
receipt. Only the terminal consumer clones completed pinned slabs into the
long-lived host relation.

## Columnar lowering

The Python carrier is a set of shared axes plus columns:

```text
axes
  source_identity[D]
  rate[R]
  control[C]

scalar columns
  metric_name -> float64[C, R, D]

descriptor columns
  descriptor_name -> numeric[C, R, D, ...]

defined/count columns
  metric_name -> numeric[C, R, D]
```

The names are schema metadata, not one Python object per row. Every numerical
column is contiguous and can be sliced, paired, serialized, or segmented
without reconstructing dictionaries for individual documents. Metrics absent
for one control use no column for that control; they are not padded with a
plausible value.

Variable numbers of contour or coefficient components use a counted flat
column plus coordinate IDs. They do not force a padded dense tensor. The
ordinary per-image result remains a `[control, rate, document]` scalar column.

## Three distinct function classes

### Pair measures

These map one experimental pair to values and preserve the outer axes:

- image error and correlation;
- marginal, joint-color, and spatial-color transport;
- color-support KL and black-null distance;
- spatial covariance and its analytic-null distances;
- SDF/contour/volume/texture-family distances;
- exact coefficient numerators and denominators;
- OCR agreement;
- epsilon-field and route-tree distances.

### Population measures

Some statistics genuinely use several documents: histogram-descriptor CKA,
output-spread error, calibration curves, and paired-versus-permuted context
conditioning. They consume retained scalar or descriptor columns and append a
population column. Their input columns remain in the result.

### Reductions

Reducers alone may remove a dataset axis. The standard distribution reducer
emits count, undefined count, mean, median, standard deviation, MAD, extrema,
quantiles, and an empirical distribution representation. Paired experiment
comparisons first join on source identity and then summarize document-level deltas.

## Why the present flow is wrong

The superseded `strict_export_statistics_ragged` performed all of these roles
in one body:

1. constructs the experimental traversal;
2. calls leaf metrics;
3. constructs controls;
4. reduces documents;
5. derives null-normalized values;
6. rounds results;
7. writes the report schema.

Consequently, its caller receives no relation to log. Evidence code then
recomputes geometry, covariance, and histogram values for a small view subset.
The problem is not that a per-image statistic reduces pixels or contour
samples. The problem is that a leaf or metric bundle is given authority over
the document collection and returns only its preferred report.

## Python transcription

The transcription follows the algebra literally:

```text
measure_image_rates(...) -> image measurement columns + population columns
measure_image_controls(...) -> image null and covariance columns
measure_geometry_relation(...) -> geometry measurement and null columns
evaluate_statistical_relation(...) -> retained relation + derived summaries
```

The imported population fragment owns opaque source identities; the terminal
evaluator traverses that fixed relation and therefore owns the outer composition.
Leaf modules export pair functionals. `codec/terminal_statistical_program.py`
composes those functionals from one evaluation configuration;
`codec/statistical_relation.py` alone supplies column concatenation,
distribution reduction, and serialization. The export-metric leaf no longer
owns rate traversal, evidence selection, or report formatting.

## Resource consequences

This representation is both richer and cheaper than the current report-first
flow:

- target histograms, target geometry, and covariance references are prepared
  once and reused across rates and controls;
- geometry and covariance values used in figures come from the same relation
  used for dataset statistics rather than being recomputed;
- one array operation replaces Python dictionaries appended per document;
- rounding happens only at a serialization boundary;
- summaries can be changed without rerunning metric kernels;
- raw values can be streamed columnwise rather than retained as rendered
  images or nested Python records.

The relation adds no training-time tensor, network wrapper, assertion, or
alternate evaluator. It is the one evaluator result before information-lossy
views are applied.

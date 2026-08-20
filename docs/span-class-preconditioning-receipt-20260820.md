# Span-class preconditioning receipt, 2026-08-20

The cross-modality loss-weighting question is dissolved rather than
searched: EDM-style analytic preconditioning (REFERENCE: Karras et al.,
arXiv:2206.00364 preconditioning; arXiv:2312.02696 magnitude control)
in its no-noise degenerate form.  Per-(table-class, scale) population
standard deviations, measured by the committed script
`tools/measure_span_class_statistics.py` over the declared pilot corpus
(spinner video, all six synthetic audio families, four still poses,
mid-anchor route), act as the loss/embedding stalk metric:
`src/data/span_class_preconditioning.py` applies c_in = 1/sigma before
the embedding slot and c_out = sigma after unembedding, both at the
data boundary, never inside the network.  Evidence:
`figures/training_evidence/span_class_statistics/receipt.json`.

## Two metrics, two roles

Document RMS remains the support metric of the epsilon/ZTC machinery:
content-adaptive, per document, unchanged.  The sigma table is the
population loss/embedding metric: fixed, MEASURED, scoped to its corpus
and retiring with it.  Training losses are evaluated in normalized
coordinates, where the unweighted functional carries uniform effective
weight across classes and scales; the strict evaluation battery stays
in raw signal coordinates after export denormalization, so the Parseval
identity remains the reporting ledger.

## Measurements

- Sigma spans 29.6 (spatial approximation) down to 0.19 (finest spatial
  detail): a 155x scale range inside one causal stream, with the
  expected coarse-to-fine amplitude decay per class.
- Kurtosis is 3.8-9.7 everywhere: every class and scale is
  heavy-tailed, recorded for later finite-code design; second-moment
  matching is all this preconditioning claims, exactly as in EDM.
- Preconditioning round trip is exact to 7.1e-15 across every class.
- Uninitialized-sandwich cross-class MSE spread collapses from
  17,735x raw to 10.9x normalized: three orders of magnitude of
  cross-class imbalance removed by the measured table alone.  The
  residual O(10) spread is a property of the probe's random square
  composites, whose expected distortion depends on brick width, not a
  property of the data metric.

The production sigma table must be re-measured on the declared
production corpus by the same script before any multi-modal training
receipt cites it.  Of the two open declarations in
`docs/span-frame-functional-losses-receipt-20260820.md`, cross-modality
weighting is closed by this mechanism; the stalk-metric choice for
increment-document tau normalization remains open.

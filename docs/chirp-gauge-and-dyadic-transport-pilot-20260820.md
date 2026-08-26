# Chirp-gauge and dyadic-transport pilot receipt, 2026-08-20

Historical mechanics-only audio and motion measurements from the deleted
rent-interleaving schema.  They are autoencoder-free: no model is called, and
every number is produced by exact analysis, address arithmetic, and deletion.
They are not evidence for the literal task-basis autoencoder. Producing scripts:
`tools/evaluate_chirp_gauge_residual.py` and
`tools/evaluate_dyadic_gauge_transport.py`; evidence JSON lives under
`figures/training_evidence/chirp_gauge_audio_pilot/` and
`figures/training_evidence/dyadic_gauge_transport_pilot/`.

## Chirp-gauged lifting (audio instance)

Four documents per family, 4096 samples, six scales, float64, seed 0.
Worst round-trip max-abs error across every family and both gauges was
1.06e-13: lifting invertibility holds for the identity gauge, the oracle
gauge, and deliberately wrong gauges alike.

| family | identity detail energy | oracle detail energy | ratio |
| --- | ---: | ---: | ---: |
| silence | 0.0 | 0.0 | — |
| tone | 552.28 | 5.89 | 0.0107 |
| chirp | 1889.13 | 54.36 | 0.0288 |
| two_tone | 792.58 | 646209.19 | 815.3 |
| clicks | 1.51 | 3.05 | 2.01 |
| noise | 4083.09 | 8091.68 | 1.98 |

Readings:

- The two-tap sinusoid recurrence annihilates matched tones (94x detail
  reduction) and tracks chirps (35x) exactly as the transition-map
  construction predicts.
- The negative controls are honestly negative.  A single-tone gauge
  applied to a two-tone mixture is far worse than the identity gauge,
  because the mismatched predictor amplifies the unmodelled tone while
  the identity high-pass barely excites smooth content.  Clicks and
  noise cost about 2x under a zero-frequency gauge.
- Consequence for the schema, stated at the exact function: the gauge is
  an operand of the analysis/synthesis lifting pair at the data boundary
  (`chirp_gauged_lifting._predict` and its inverse recurrence in
  synthesis/export), never of the embedding, encoder, latent, or decoder
  backbone.  The pilot applied one document-wide gauge track to every
  predict step, so mismatched content passed through the annihilator
  transfer with gain while the identity high-pass barely excites smooth
  tones.  The predict step must therefore accept per-cell gauge selection
  operands, which lifting permits with invertibility unchanged.  Per-cell
  on/off routing repairs temporally disjoint mismatch and floors the cost
  at the identity gauge; superposed content requires cascaded predict
  steps whose composed annihilator carries one root per tracked
  component, the linear-predictive lineage.  Selection and cascade depth
  are per-cell transmitted program content; the estimator that eventually
  emits them is analysis-side amortized inference, with the oracle
  standing in today.
- Identity-gauge Parseval residuals in the receipt JSON are at rounding
  scale, so truncation-by-deletion distortion equals dropped detail
  energy for the identity gauge, and the recorded truncation curves are
  exact rate points.

## Dyadic Morton gauge (motion instance)

Over 65,536 Morton round trips, 32 gauge draws by 8 ancestor-closed
address sets, and 102,679 composition-comparable rows: zero Morton
mismatches, quarter-turn order four, flip involution, and zero
composition mismatches on rows where every stage is exact and in
bounds.

Coefficient transport is exact end to end: separable orthonormal Haar
analysis of an image translated by one coarsest-cell offset equals the
address-transported analysis of the original on the interior region,
with max-abs error exactly 0.0 in all six detail subbands across two
levels.  The exactly-transportable subgroup of
`docs/gauged-temporal-execution-entailment.md` is therefore a measured
fact, not only a lemma.

One design finding: 27,958 of 119,158 transported rows violated
ancestor closure under the per-row exactness predicate, because
translation divisibility tightens with coarseness, so a fine row can
transport exactly while its parent does not.  The warp-join exactness
predicate must therefore be ancestor-closed itself: a row is
transportable only when every retained ancestor is, equivalently when
the offset is divisible by the cell size of the document's coarsest
retained scale.  Rows failing the closed predicate are charged to
innovation.  This constraint belongs in the warp-join contract before
any model consumes transported carriers.

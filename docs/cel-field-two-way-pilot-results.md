# Superseded field-only cel diagnostic

This result is not autoencoder training evidence.  The executed probe omitted
the decoder and coefficient reconstruction objective, then optimized the
encoder only for epsilon/ZTC field prediction.  It is retained solely as a
record of the rejected lesion.  The first attempted replacement,
`configs/sit_sparse_multilod_cel_two_way_5min.json`, did restore the ordinary
autoencoder graph, but inherited the invalid compact-capacity profile described
below.  It is retained as a failed receipt, not as evidence.

## Retracted coupled-autoencoder receipt

The Utena-to-Animatrix fold was rerun through that replacement on 2026-08-16.
It retained the decoder, coefficient reconstruction objective, A/B continuous
field objectives, categorical epsilon-successor objectives, and sampled sparse
routes in one nominal autoencoder update.  It is not a valid autoencoder
training receipt.

The compact performance profile allocated only 128 A rows and 96 B rows per
document.  At the final observation the source contained 24,469 rows, while A
required 24,226 rows in a 16,384-row arena and B required 16,338 rows in a
12,288-row arena.  Both publications reported overflow.  Training nevertheless
optimized their truncated outputs, while evaluation grew its arenas and
replayed the complete task.  The logged 46,080 presented images and 360
optimizer updates therefore describe a mutated partial transaction, not the
task evaluated by the reconstruction figures.

The reported reconstruction value of 0.08168 is additionally retracted.  Its
two-scale vector was approximately `[0.163368, 0]`; the second scale contained
no reconstruction targets, but the reporter averaged the absent zero into the
first scale.  Current training rejects incomplete route publications, averages
only scales with target scalars, reports the presence/count denominator, and
separates presented from accepted image bandwidth.  The replacement scientific
configuration is `configs/sit_sparse_multilod_cel_two_way_10min.json`: ten
wall-clock minutes, four initial scales, full counted transaction capacity,
and the same reconstruction and epsilon/ZTC objectives as the trusted base.

The attempted coupled run also exposed an empty-target initialization bug:
when a shallow sparse prefix had no geometrically valid observations for three
child slots, two duplicated initializers wrote `median(empty)` into A and B.
The production run uses the one shared finite target-statistics functional;
absent slots inherit the global observed median and contribute no fabricated
target or spread statistic.

## Scope

This is the two-title static-image pilot defined in
`causal-epsilon-ztc-image-path-proposal.md`.  It measures field fitting and
title-held transfer before temporal delta programs or autoencoder
reconstruction are introduced.

The two folds use the same 512-pixel, three-level Haar coefficient functional,
continuous epsilon/ZTC estimator, six-stage learned RVQ, field losses, and BF16
QuACK encoder.  Every evaluation frame is visited exactly once:

| Fold | Five-minute fitting stream | Held population | Held images |
| --- | --- | --- | ---: |
| Utena to Animatrix | 39 complete Utena episodes | 9 complete Animatrix segments | 1,152 |
| Animatrix to Utena | 9 complete Animatrix segments | 39 complete Utena episodes | 1,248 |

The fitting stream samples the authored frame cache cyclically.  Utena fitting
processed 3,696 images at 12.32 images/s; Animatrix fitting processed 7,832 at
26.10 images/s.  These fixed-depth PIL probe rates are not sparse-autoencoder
throughput measurements.

## One-minute behaviour

The following values average the observations reported from 40 through 80
seconds, rather than selecting one unusually easy or hard frame batch.

| Fitting population | B target NLL | A direct target NLL | A-to-B distillation NLL | B/A accuracy |
| --- | ---: | ---: | ---: | ---: |
| Utena | 0.4652 | 0.5173 | 0.1706 | 0.9374 |
| Animatrix | 0.0750 | 0.1177 | 0.1390 | 0.9945 |

Animatrix therefore gives the expected clear one-minute fit.  Utena is more
heterogeneous: its target-aware initialization already begins at B NLL 0.213,
and the minute-one window includes substantially harder episode draws.  The
run is not monotone batch by batch.

## Opposite-title evaluation

| Metric | Utena to Animatrix | Animatrix to Utena |
| --- | ---: | ---: |
| total configured field objective | 0.9198 | 7.0250 |
| B direct target NLL | 0.3058 | 0.3326 |
| A direct target NLL | 0.6235 | 1.3050 |
| A-to-B distillation NLL | 0.5784 | 6.6586 |
| B RVQ-decoded accuracy | 0.9591 | 0.9341 |
| A RVQ-decoded accuracy | 0.9612 | 0.9677 |
| B unquantized accuracy | 0.7681 | 0.5839 |
| A unquantized accuracy | 0.9612 | 0.9677 |
| B critical-location MAE in log epsilon | 3.6213 | 3.7970 |
| A-to-B critical-location MAE | 2.3837 | 3.4075 |
| RVQ fit loss | 0.7121 | 0.6764 |
| evaluation images/s | 27.38 | 12.92 |

Accuracy by configured epsilon is:

| Fold/head | 0.001 | 0.003 | 0.01 | 0.03 |
| --- | ---: | ---: | ---: | ---: |
| Utena to Animatrix, B | 0.9685 | 0.9684 | 0.9643 | 0.9152 |
| Utena to Animatrix, A | 0.9685 | 0.9684 | 0.9643 | 0.9341 |
| Animatrix to Utena, B | 0.9775 | 0.9773 | 0.9658 | 0.7293 |
| Animatrix to Utena, A | 0.9775 | 0.9773 | 0.9723 | 0.9265 |

Both folds use all six configured RVQ stages, or 48 nominal index bits per
image.  This pilot did not ablate variable-rate stage selection or prefix
dropout.

## Interpretation

The B field's direct target NLL transfers nearly symmetrically across the two
titles.  The shallow A field does not: fitting Animatrix and holding Utena
produces a large A-to-B distillation failure even though A's thresholded target
accuracy remains high.  This is a representation/calibration failure, not
evidence that coefficient support itself is unpredictable.

Binary threshold accuracy is also not a sufficient sampling certificate here.
Both folds retain critical-location errors of roughly 3.6--3.8 natural-log
epsilon units, and the B unquantized accuracies are much lower than the
RVQ-decoded threshold accuracies.  Aggressive A/B-authored pruning is therefore
not justified by this pilot alone.  The next independent measurement is the
autoencoder-free ground-truth versus sampled truncation curve described as A2
in the proposal.

## Integration defects exposed before the pilot

The pilot also caught four shared integration regressions before optimization:

1. a newly required null RoPE backend operand was absent from the inherited
   field-probe construction;
2. counted static metadata-RVQ capacity was passed to an uncounted literal
   prefix consumer, making inactive capacity appear to be tokens;
3. dense/reference execution storage was not bound by the field trainer and
   then used the per-document attention window as aggregate batch capacity; and
4. held evaluation computed but did not name A-to-B distillation NLL.

The repairs preserve one estimator, one field objective, and one coefficient
encoder.  They add no cel-specific model path or loss.

## Evidence

- `figures/training_evidence/sit_continuous_epsilon_ztc_field_cel_utena_to_animatrix_5min/evaluation.json`
- `figures/training_evidence/sit_continuous_epsilon_ztc_field_cel_animatrix_to_utena_5min/evaluation.json`
- `runs/sit_continuous_epsilon_ztc_field_cel_utena_to_animatrix_5min/training.jsonl`
- `runs/sit_continuous_epsilon_ztc_field_cel_animatrix_to_utena_5min/training.jsonl`

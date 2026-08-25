# Audio chirplet autoembedding receipt — 2026-08-24

## Verdict

The literal H-rank production embedding/unembedding can represent the selected
audio-chirplet coefficient rows.  Across both trained non-scale support
policies and all three row budgets, held-out coefficient-union MSE fell by
more than 231,000x.  Final mean coefficient MSE is between `2.4360e-6` and
`6.0481e-6` over 18 held-out documents per case.

This is an autoembedding result, not a support-prediction result.  Target and
reconstruction use the same explicit coefficient addresses, so support recall
and precision are exactly one by construction.  The experiment answers whether
the ordinary shared coefficient embedding/unembedding can carry the selected
chirplet values.  It does not claim that the transformer has learned to select
those addresses.

The named waveform synthesis exposes the remaining, rate-policy error.  Final
normalized waveform MSE remains `0.3212–0.6132`; the 64/128/256 rows-per-second
budgets, rather than the learned coefficient map, now dominate audible loss.

## Execution identity

- Training source/config commit: `7f4b2ff02d2eee76e52b4421f523f1e7e5271c69`.
- Evaluation/synthesis repair commit: `160f3eefa7afe5573ff584f1ca403b9acbf4117f`.
- Accelerator: ws-2, NVIDIA GeForce RTX 5090.
- Configuration: [`configs/sit_audio_chirplet_autoembedding_10min.json`](../configs/sit_audio_chirplet_autoembedding_10min.json).
- Source: six normalized 48 kHz stereo Ghost in the Shell episode audio
  streams, sampled uniformly over every valid start within uniform 2/8/16
  second duration classes.
- Training: 49,686 steps, 149,058 independently scheduled clips,
  600.0007893 training seconds.
- Held-out relation: 18 fixed identities; duration counts are 7x2 seconds,
  5x8 seconds, and 6x16 seconds.
- Policies trained and evaluated on-policy:
  `global_magnitude_rows_per_second_v1` and
  `time_balanced_magnitude_rows_per_second_v1`, each at 64, 128, and 256
  rows per second.

The first evaluator attempt on `7f4b2ff0` is rejected because named synthesis
passed BF16 real storage to `torch.view_as_complex`.  Commit `160f3eef`
promotes only the bounded synthesis input to FP32.  It does not change the
trained weights or primary task relation.  The same commit also follows
`716d4def` in making future training telemetry emit complete policy cycles;
the executed training JSONL sampled only three cases because its four-step
cadence aliased with the six-case schedule.  Initial/middle/final evaluation
below measures all six cases and is not affected by that telemetry defect.

## Held-out task and synthesis distributions

All variances are population variances over the 18 retained held-out document
values.  `Coefficient MSE` is the primary chirplet-basis task relation.
`Waveform NMSE` and SNR are secondary relations after the named inverse
chirplet synthesis.

| Policy | Rows/s | Initial coefficient MSE | Middle coefficient MSE | Final coefficient MSE | Final coefficient variance | Initial/final | Final waveform NMSE | Waveform NMSE variance | Final SNR dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| global | 64 | 1.4771995 | 4.4878845e-6 | 6.0480876e-6 | 1.8546311e-11 | 244242x | 0.5613252 | 0.00845713 | 2.5740 |
| global | 128 | 0.9735940 | 2.9779109e-6 | 4.0851685e-6 | 8.7012869e-12 | 238324x | 0.4397738 | 0.00912641 | 3.6855 |
| global | 256 | 0.6080375 | 1.8553141e-6 | 2.6139565e-6 | 3.6638553e-12 | 232612x | 0.3211580 | 0.00837049 | 5.1324 |
| time-balanced | 64 | 1.1354948 | 3.4582955e-6 | 4.6752873e-6 | 1.1117354e-11 | 242872x | 0.6131814 | 0.00526267 | 2.1567 |
| time-balanced | 128 | 0.8200863 | 2.5042055e-6 | 3.4600183e-6 | 6.3544794e-12 | 237018x | 0.4937939 | 0.00682408 | 3.1308 |
| time-balanced | 256 | 0.5635882 | 1.7165669e-6 | 2.4360110e-6 | 3.2173793e-12 | 231357x | 0.3698781 | 0.00739613 | 4.4491 |

Middle-checkpoint coefficient error is lower than final error in every case,
while waveform error is effectively unchanged.  The coefficient map reaches
the BF16-scale regime before 300 seconds and then drifts slightly; later
optimizer/precision work should optimize time-to-middle and prevent that
late drift rather than treating 600 seconds as automatically better.

The difference between the two policy families is also real.  At matched
row budgets the global-magnitude policy produces lower waveform NMSE than the
time-balanced policy in this population.  This is evidence about support
selection, not about embedding accuracy: final coefficient error is tiny for
both.

## Evidence mapping

- Complete checkpoint series: [`evaluation_series.json`](../figures/training_evidence/sit_audio_chirplet_autoembedding_10min/evaluation_series.json).
- Retained trajectory columns and figure index: [`training_trajectory.json`](../figures/training_evidence/sit_audio_chirplet_autoembedding_10min/training_trajectory.json).
- Raw reports: [`initial/eval.json`](../figures/training_evidence/sit_audio_chirplet_autoembedding_10min/initial/eval.json), [`middle/eval.json`](../figures/training_evidence/sit_audio_chirplet_autoembedding_10min/middle/eval.json), and [`final/eval.json`](../figures/training_evidence/sit_audio_chirplet_autoembedding_10min/final/eval.json).
- Example training trajectory: [`global 256 coefficient MSE`](../figures/training_evidence/sit_audio_chirplet_autoembedding_10min/global_magnitude_rows_per_second_v1_rate_256_coefficient_union_mse_by_training_time.png).
- Fixed 16-second example at final global 256: [`target.wav`](../figures/training_evidence/sit_audio_chirplet_autoembedding_10min/final/audio/sample_6000000_global_magnitude_rows_per_second_v1_rate_256_target.wav), [`reconstruction.wav`](../figures/training_evidence/sit_audio_chirplet_autoembedding_10min/final/audio/sample_6000000_global_magnitude_rows_per_second_v1_rate_256_reconstruction.wav), and [`coefficient MSE by time block`](../figures/training_evidence/sit_audio_chirplet_autoembedding_10min/final/audio/sample_6000000_global_magnitude_rows_per_second_v1_rate_256_coefficient_union_mse_vs_time.png).
- The same four held-out identities are rendered at every checkpoint and every
  policy/rate case.  They span 16, 2, 2, and 8 seconds.  The mapping contains
  144 WAV files, 432 per-time-block task plots, and 66 mean-plus-population-SD
  training trajectory plots; it does not contain per-training-example dumps.

## Next optimization target

Do not train the full transformer yet.  The next measured tranche should use
the already-retained coefficient relation to optimize the shared
embedding/unembedding for time-to-error under matched wallclock, with the
middle checkpoint as the current winner.  Separately, the explicit support
policies should be improved against waveform NMSE/SNR at fixed rows per second.
Those are two different objectives and must not be conflated by translating
the primary chirplet coefficient error into an assumed canonical waveform
metric.

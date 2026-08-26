# Audio chirplet graph-field intervention — 2026-08-26

## Scope

This report covers the literal audio chirplet SiT task at commits
``aa4bffda`` and ``2f790261``.  The coefficient basis, 2/8/16-second source
population, epsilon/child-tail policy family, standard H-by-H coefficient
embedding and unembedding, ordinary training objective, and eighteen fixed
evaluation identities were held fixed.  The intervention removed a separate
64-rank graph-coordinate bottleneck, made the graph position feature H-rank
with a GELU coordinate map, and lowered path accumulation through a flat
ragged ``embedding_bag`` relation.

The first committed lowering, ``aa4bffda``, is rejected execution evidence. It
materialized ``[node, path-depth, H]`` and failed before the first update while
requesting 17.6 GiB for one graph field.  ``2f790261`` preserved the same
algebra and gradients without that product materialization.

## Completed training

The ``2f790261`` run completed 228 updates, presented 684 independently
sampled documents in approximately 600 seconds, remained numerically finite,
and reported zero dataset range retries.  The checkpoint and telemetry remain
on ws-2 under
``runs/sit_audio_chirplet_h_rank_graph_field_packed_path_10min``.  The complete
initial/middle/final evaluation was migrated to the normal local mapping:

``figures/training_evidence/sit_audio_chirplet_h_rank_graph_field_packed_path_10min``

That directory contains 1,613 files: the three retained evaluation relations,
training-trajectory figures, representative target/reconstruction WAVs,
chirplet coefficient atlases, magnified coefficient-error views, and
per-time coefficient/support/histogram and secondary mel metric videos.

## Fixed-set result at epsilon 24, child tail 0

All values below are population means over the same eighteen documents.  The
receipt retains each underlying value and the population variance.

| measure | initial | middle | final |
|---|---:|---:|---:|
| exact coefficient support recall | 0.0000388 | 0.002464 | 0.003231 |
| exact coefficient support precision | 0.000192 | 0.002798 | 0.003244 |
| selected coefficient MSE | 3.5751 | 2.2789 | 2.1713 |
| total full-reference coefficient MSE | 0.00533549 | 0.00533546 | 0.00533464 |
| selected direct-autoembedding coefficient MSE | 4.1676 | 0.06752 | 0.04144 |
| direct-autoembedding relative squared error | 0.97516 | 0.01709 | 0.01057 |
| secondary log-mel MSE | 171.19 | 167.75 | 170.52 |
| secondary mel-energy symmetric KL | 7.6789 | 4.8019 | 6.1608 |
| secondary waveform normalized MSE | 1.00000 | 1.00000 | 0.99969 |
| recovered coefficient rows | 371.3 | 2148.5 | 2409.8 |
| source coefficient rows | 2431.0 | 2431.0 | 2431.0 |

The final support-recall variance is ``3.7586e-5`` and the final selected
coefficient-MSE variance is ``2.70345``.  The apparent epsilon-32 recall near
``0.111`` is dominated by two documents whose selected source relation is
empty; it is not evidence of nonempty support recovery.

## Algorithmic conclusion

The standard production coefficient maps learned: their direct autoembedding
has exact support and reduced selected coefficient MSE by two orders of
magnitude.  The graph path-coordinate mismatch hypothesis is also rejected:
training increased exact support overlap and recovered approximately the
right row population.  What it did not recover was the coefficient identity.

Every document still uses exactly four realized-graph RVQ tokens.  At the
epsilon-24 point those four tokens describe a mean 81,983 realized edge
decisions, or roughly 20,496 decisions per token.  The fixed carrier learned
row count and a weak support prior while transmitting too little
document-specific graph information to identify the retained coordinates.
That is why selected and total coefficient errors remain effectively at the
zero-reconstruction control even though coefficient autoembedding succeeds.

The next experiment must not tune a mel loss or another coefficient
projection.  It must first retain the realized-edge learning distribution in
training/evaluation, then replace the fixed four-token graph carrier with the
specified measured variable RVQ prefix.  Graph rate, edge BCE/accuracy/recall,
exact leaf support, coefficient error, and the secondary synthesis relations
must be compared together at every trained epsilon/tail point.


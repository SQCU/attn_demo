# Registered predictions: spinner ZTC replication on the revised scheme

Registered BEFORE rendering/replication, 2026-08-21. Baseline: the
2026-08-20 spinner ZTC probe (shared-pair untrained sandwich; support
IoU 0.506 flat over anchors 1e-4..1e-1; x264 gt 963,635 / nonsense
1,200,446; GT keep fractions 0.1779 flat then 0.1561/0.0866; pose rows
428-507 / ~2,740 / ~4,200-4,400). Expectations over >=4 seeds.

P1. Per-scale matrix-bank sandwich: support IoU rises to 0.55-0.65,
    remains flat over 1e-4..1e-1, and seed-to-seed std SHRINKS
    (block-diagonal per-scale maps cannot cross-contaminate scales).
P2. Nonsense video bytes drop from 1.246x gt to <=1.12x gt
    (per-scale energy preservation keeps the pyramid envelope).
P3. GT control series reproduce to the digit (analysis unchanged;
    norm-statistic == old statistic at C=1). Drift = replication bug.
P4. Random-init transformer arm (purged payload, RoPE-only): no
    axis-aligned brick-lattice periodicity peak in output error
    spectra (any periodicity must rotate/shear with the content);
    high cross-position output correlation for identical patches.
P5. Colored spinner arm (C=3): norm-form statistic retains
    isoluminant chroma-edge support that channel-amax drops
    (near-binary separation on pure-chroma edge cells); hist-W1 of
    truncated reconstructions lower under norm-form.

Also recorded: the just-completed speedruns used the replacement
metadata_sparsity standard (continuous prefix embeddings under
dropout) but NOT the full metadata_img header standard (geometry +
ordering law + recipe operands as tokens) — still pre-existing
integer-metadata RVQ. The replication is transformer-random-init and
sandwich-only; no trained-model claims.

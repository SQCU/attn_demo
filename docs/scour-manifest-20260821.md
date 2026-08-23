# Scour manifest: the autoembed lie's artifacts

User directive, 2026-08-21: once the non-lie version (real AE module
code exercised, demonstrated with correctly-typed video evidence) is
implemented and demonstrated, the lie's scripts and results are
deleted — and scoured from git history, because their presence looks
too much like permission.

## Precondition (gate)

The real-AE campaign delivers and demonstrates: actual encoder
brick-projection and unembedding modules exercised at init, full-
schedule videos (grayscale + isoluminant) rendered, kymographs viewed,
receipt committed. Until then nothing is deleted (the comparison
target must exist first).

## Delete from working tree

- The randn "autoembed" machinery in tools/render_spinner_ztc_probe.py
  (sandwich(), shared/perscale banks, autoembed videos/flags). The
  honest analytic parts REMAIN: board rendering, local Haar analysis
  for GT, the exact ZTC statistic, truncation videos — those were
  never the lie.
- tools/spinner_random_transformer_arm.py manual RGB embed/unembed mode
  (retired with the source-less real-AE probe)
  (keep only the real-module mode that supersedes it) and its local
  packing duplicates.
- tools/spinner_sandwich_spectrum.py and toy-bank aggregation in
  tools/aggregate_spinner_sweep.py.
- Result blobs: autoembed*.mp4 everywhere (training_evidence
  spinner dirs, figures/spinner_replication on ws-2, evidence
  mirrors), P1/P2 figures scored on the toys
  (figures/evidence_mirror/spinner_replication/{p1_iou,p2_bytes}.png),
  and the toy rows of reports/spinner_replication_20260821.md (report
  amended to point at the archaeology, not silently rewritten).

## Scour from git history

git filter-repo removing the blob paths above across all history;
force-push main (explicitly authorized by the user for this scour);
re-clone/reset ws-2 ~/attn_demo-edm and notify any concurrent
sessions (the repo has known concurrent writers). Tags/receipt docs
that TEXTUALLY describe the lie are NOT scoured:
docs/spinner-autoembed-lie-archaeology-20260821.md and the genealogy
docs are the tombstone — prose accountability stays, executable
permission goes.

## What must exist afterward

- The real-AE probe as the only "autoembed/autoencode" in the tree.
- P1/P2 verdicts re-scored against the real modules or explicitly
  voided in the replication report.
- The archaeology doc as the only reference to the deleted machinery.

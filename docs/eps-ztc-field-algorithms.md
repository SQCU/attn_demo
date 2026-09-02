# Archived epsilon-ZTC algorithm draft

This file is a tombstone for a rejected algorithm family. It does not define
the current epsilon-ZTC estimator, selector, decoder, or execution law.

The removed presentation combined a fixed 2-D Haar quadtree, Bernoulli density
sampling, a log-uniform budget, post-hoc fine-end budget capping, A/B-side
truncation, and a public-decode sparsifier. Those operations are not retained
as alternatives or compatibility paths.

Current documentary authority is separated into:

- `docs/epsilon-ztc-SPEC.md` — immutable verbatim user-authored requirements;
- `docs/epsilon-ztc-AGENDA.md` — mutable frontier state;
- `docs/epsilon-ztc-RECORD.md` — append-only quoted evidence;
- `docs/literal-metadata-coefficient-sequence.sml` — algorithmic relation;
- `docs/literal-metadata-coefficient-sequence-revision-plan.md` — integration
  and representation design.

The sole coefficient selector is exported through `src/data/header.py`. It
consumes one complete coefficient-row PDF and one scalar per-document row
budget; replay state is operational and separate. The epsilon-ZTC estimator is
a rank-generic ragged accepted-parent candidate-edge measurement relation.
Producer availability, estimator integration state, and retained execution
evidence belong only to the current AGENDA and append-only RECORD. This
tombstone makes no claim that a producer is absent, future, cyclic, or current.

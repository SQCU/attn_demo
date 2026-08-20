# Span-frame grammar pilot receipt, 2026-08-20

First executed evidence for `docs/causal-span-frame-grammar.md`.  Five
data-preparation modules were built in parallel against the frozen
contract `src/data/span_frame_types.py` by a reviewed multi-agent
workflow, integrated by `tools/evaluate_span_frame_grammar.py`, and run
once after commit.  Evidence JSON:
`figures/training_evidence/span_frame_grammar_pilot/receipt.json`.

## Modules

`span_frame_composer` (canonical ordering, packing, accounting),
`audio_span_producer` (500ms-capped root spans, 1-D identity-gauge
tree), `video_span_producer` (500ms temporal blocks, coefficient-wise
temporal Haar), `span_pack_tables` (embedding-table-class routing),
`span_frame_export` (block-causal terminal reconstruction).  All source
or export side; the model graph is untouched.

## Measurements

| quantity | value |
| --- | ---: |
| still-image round-trip max-abs | 2.33e-15 |
| audio round-trip max-abs (3 root spans, 48 kHz chirp) | 8.88e-16 |
| video round-trip max-abs (72 frames, 9 blocks) | 3.33e-15 |
| canonical-order violations, both documents | 0 |
| holds control: temporal-detail rows, 8 identical frames | 0 |
| holds control: temporal-approximation rows | 507 |
| spinner mid-anchor rows, 72 frames (scales 0/1/2/3) | 125k/138k/189k/229k |

The grammar round-trips at machine epsilon through compose, pack, and
export for all three modalities in one causal stream.  The holds
control confirms the structural claim: a held block costs its
temporal-approximation document plus headers only, with exactly zero
temporal-detail rows before any learning.  The spinner's mid-anchor
total (681k rows for three seconds) is the honest dumb cost anticipated
by the grammar note; its compression is the learned prior's job.

## Review findings and repairs

Adversarial review surfaced one critical bug (video cells carried cell
PTS, fragmenting blocks at export and deviating from the grammar's
presentation-time-block ordering; every cell of a block now carries the
block PTS), one major contract defect (square-grid assumptions in the
shared 2-D helpers; both are now rectangular), and one interface defect
(audio synthesis took a caller depth that could disagree with the span
header; the header is now authoritative).

## Worktree hygiene finding

Review also surfaced post-embargo test remnants invisible to git:
compiled bytecode of a deleted `tests/test_sparse_endorsed_objective_
configuration.py` and a `.pytest_cache` recording a pytest invocation
dated 2026-08-11, both after the 2026-07-28 embargo and the
unconditional pytest prohibition.  The artifacts (`tests/__pycache__`,
`.pytest_cache`, `tools/lint_fixtures` bytecode) were deleted.  The
historical invocation itself cannot be undone and is recorded here.

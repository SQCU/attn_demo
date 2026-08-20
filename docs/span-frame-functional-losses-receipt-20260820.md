# Span-frame functional losses receipt, 2026-08-20

Answer to whether the packaged span-frame stream has well-defined
functional losses: yes, both repository functionals evaluate to finite
numbers on the packaged stream before any training exists, with the one
missing operand now published.  Producing script:
`tools/evaluate_span_frame_functional_losses.py`; field-target operand
publication: `src/data/span_frame_field_targets.py`; evidence under
`figures/training_evidence/span_frame_losses/`.

## Field-target publication

`field_targets` publishes, per span-frame, the exact critical value
log-tau per retained cell aligned to the coarsest-first support
serialization, plus arity-wide binary successor labels for retained
parents (4 spatial, 2 audio), bounded by arity times retained rows.
Truncated supports remain exact for the supervised set: a retained
cell's maximum descendant is itself retained, so retained-row maxima
equal true maxima wherever supervision exists.

## Measured loss values (uninitialized sandwich, seed 0)

At epsilon 0.0 the Parseval identity ties the coefficient functional to
signal error at machine precision: coefficient-domain SSE
9,439,168.17682066 versus signal-domain SSE with relative gap 1.8e-15.
Coefficient-domain MSE is signal-domain MSE per modality; the FORCED
within-modality weighting is the orthonormal identity.

At epsilon 0.03: 729,251 supervised cells, 290,753 successor rows,
zero bound violations, all tau finite.  Reconstruction MSE per table
class (2 temporal-approx spatial detail, 3 temporal detail, 5 audio
detail, 1 spatial approximation, 4 audio approximation) is finite and
dominated by the random scalar acting on the width-1 spatial
approximation class (MSE 7,171), exactly where an uninitialized gain
hurts most.  Field BCE at unit precision: uninformative baseline
(per-frame mean tau) 0.184 video / 0.142 audio; oracle field 0.129 /
0.104.  The narrow baseline-to-oracle interval is the flat-graphics
margin structure measured by the spinner probe: most cells sit far from
most anchors, so the estimator's headroom concentrates at supports'
edges, and training receipts should report descent within this interval
rather than against zero.

## Remaining declarations, not definitions

Two constants require provenance before multi-modal training: the stalk
metric for increment and audio documents (own-RMS versus base-RMS
normalization of tau), and the cross-modality loss weighting, which has
no Parseval answer and is a declared search dimension.  The functional
forms themselves are closed.

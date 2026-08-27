# Review document

Scope, method, and verdict are on the cover page. Citations for every claim
are in `evidence.md`; findings reference them as [E-n]. Findings are ordered
most severe first. "Acceptance impact" refers to the gate in
`docs/joint-source-acceptance-revision-plan.md`.

## Findings

### F1 — CONFIRMED. The audio policy sweep is fabricated: preparation ignores the supplied policy

`prepare_audio_chirplet_autoencoding` receives the swept
`(critical_epsilon, child_logit_tail_mass)` policy and uses it exactly once
— as the `policy=policy` label on the returned tuple. Conditioning is
selected entirely by the Opus rate authority's `conditioning_budget`, and
that budget is `mix_uint64(sample_ids ^ sampling_seed)` — a **pure function
of source identity and configuration**. The five configured audio policy
coordinates (ε ∈ {0.25, 1, 4} × tail ∈ {0, 0.1, 0.25}) therefore produce
bit-identical preparations five times, each stamped with a different policy
name in the evaluation report. [E-1]

The run-level consequence is deeper than report labeling: the joint trainer
draws **one shared policy per update** and hands it to all four members;
haar, motion, and pulse-echo honor it through the shared
`realize_basis_rejection` → `select_refinement_nodes(ε, tail)`, audio
discards it. The joint gate's "one policy distribution" is therefore hollow
for the audio member — a per-source policy family in disguise, the rejected
shape, inside the run meant to prove there isn't one.

The reviewee identified and admitted this defect in their own run report
before figures ("the current audio 'policy sweep' is false and will be
corrected before any figures are admitted") — the admission is accurate but
undersells the joint-run consequence. No corrective commit exists at
`e8817aca`.

**Fix.** The evaluated policy coordinate must drive selection through the
shared realization (the bridge already exists:
`refinement_log_epsilon_rate_coordinates` maps budgets → log-ε; the inverse
direction is the shared `realize_basis_rejection` every other member uses).
The identity-seeded Opus budget remains admissible as a training-time
rate-example augmentation only. Gate clause 6 (policy-response validity) now
makes the regression detectable: identical retained-row counts across
distinct policy coordinates invalidate the sweep.

### F2 — CONFIRMED. Audio evaluation path raises TypeError: `_packed_windows` missing `first_window_start`

This range added a required keyword-only `first_window_start` parameter to
`_packed_windows` in `audio_chirplet_analysis.py` but never updated the
three call sites in `audio_chirplet_frame.py`. Any audio member checkpoint
evaluation reaches `complete_audio_chirplet_frame_roundtrip` →
`_scatter_complete_frame` and raises. Additionally, even with the kwarg
threaded through, the frame module's overlap-add math (`ordinals * hop`)
ignores the new window offset, so `sqrt_hann_periodic_v1` would silently
misalign roundtrip metrics. [E-2]

**Acceptance impact.** The audio member of the joint evaluation does not run
at all; the joint run cannot currently produce its per-member evidence.

### F3 — CONFIRMED. `basis_coefficient_union` rewritten from a union to a target-side left join — inventions are uncountable

`target_present` is all-ones and `reconstruction_present` is set only at
matched target positions, so `invented_coefficient_rows` is structurally
always 0, `support_precision` saturates at 1, and reconstruction energy
outside target support no longer contributes to
`squared_error`/`total_coefficient_mse` — all under unchanged metric names.
The join also silently requires globally ascending
`target.complete_row_positions` with no validation. [E-3]

**Acceptance impact.** The gate's "improves eval on all 4" check reads these
columns. A model that hallucinates support outside the target is now
invisible to precision and understates MSE; cross-run rate–quality
comparisons against pre-change series are silently non-comparable.

**Fix.** Restore true union semantics (or rename the metrics to declare the
left join and add a separate invention relation); validate or sort the
target-position precondition.

### F4 — CONFIRMED. Haar `coefficient_rms` redefinition is uncalibrated: retention and normalization shift by sqrt(C)

`coefficient_rms` changed from per-scalar `sqrt(E/(N*C))` to per-row
`sqrt(E/N)` — deliberately, per the adjacent comment — but the configured
`critical_epsilon` values (0.25/1.0/4.0) and pre-change checkpoint
normalization were not recalibrated. For 3-channel dragon images RMS grows
by √3, lowering every row's serialized log-ε by ~0.55 nats before the
retention test; the same config now retains a materially different
coefficient set, `normalization_log2_q16` shifts by 0.5·log2(3), and any
pre-change checkpoint decodes with a √3-wrong scale while telemetry stays
plausible-looking. [E-4]

**Acceptance impact.** Poisons exactly the iso-wallclock baseline
comparisons the gate requires; old-vs-new series are not comparable without
re-basing.

### F5 — CONFIRMED. Haar header lost its policy and root-address records — self-describing property silently dropped

The rewritten Haar lowering emits an empty source-geometry payload,
dropping the previously transmitted policy record (Q16 ε, tail mass) and
root spatial-address record with no replacement. A decoder holding only the
transmitted header can no longer place Haar roots spatially or recover the
rejection policy; evaluation works only because checkpoint evaluation
substitutes the encoder's `complete_layout` as side-band information.
Header rate accounting undercounts versus the old format. [E-5]

**Acceptance impact.** Header/body rates are retained gate metrics; the
image member's rate columns are currently understated, in the optimistic
direction.

### F6 — CONFIRMED. Additive seed derivation collides across identities and streams in the parametric scenegraph

Per-document seeds are `sampling_seed + source_identity` and per-stream
seeds add constants (+7407 motion; +104729/+130363 pulse-echo) instead of
using the codebase's `mix_uint64` splitmix mixing. With
`source_identity_period: null` and identities advancing forever, document
i's chirp-noise stream is bit-identical to document (i+7407)'s
scene-parameter stream; the two pulse-echo offsets also collide with each
other at delta 25634. Correlated randomness across supposedly independent
training documents, silently biasing population statistics. [E-6]

### F7 — CONFIRMED. Unguarded `searchsorted` join can corrupt or crash Opus donor evidence

`align_basis_values_by_complete_row_identity` replaced the tolerant
per-document join with an unguarded `torch.searchsorted` join — no
membership mask, no clamp (unlike its sibling `join_basis_layout_values`).
A source identity absent from the target either indexes out of range (CUDA
device-side assert) or silently writes values onto the wrong rows,
corrupting the Opus donor distortion evidence with no error. Reachable when
a donor tile's decoded sample count differs from the sampled clip; only an
export-time guard protects it, and older/foreign manifests bypass that.
[E-7]

### F8 — CONFIRMED. Pulse-echo receipt `basis_name` drifted from its configured case name

The metric-relation literal `finite_product_pulse_echo_chirplet_r4_t2_v1`
does not match the configured case discriminator
`finite_product_pulse_echo_chirplet_v1`; audio, haar, and motion keep
receipt and case names identical. Any tooling joining pulse-echo evaluation
receipts back to their source case by basis name fails for exactly this one
source. [E-8]

### F9 — PLAUSIBLE. Rate-observation join silently uses only the first observation per document

The join gathers `sampled_log_epsilon` through `searchsorted(side='left')`
insertion points on document ids; a producer supplying multiple swept
observations for one document has every candidate evaluated at the first ε
only while the document still counts as observed. Latent today (the sole
producer emits exactly one row per document) but unvalidated at the
interface. [E-9]

### F10 — PLAUSIBLE. Member evaluation report can be clobbered by the aggregate report

A member entry omitting `presentation.output_directory` inherits the
aggregate's via the `common | member` merge; the aggregate is written after
the members and silently overwrites the member's `eval.json`, after which
matched-wallclock tooling fails on the aggregate's shape with a confusing
`TypeError`. All checked-in configs currently override the directory;
nothing validates distinctness. [E-10]

### F11 — PLAUSIBLE. `cpu_tensor_byte_view` risks use-after-free and silent scatter

The exported helper builds a `memoryview` over `tensor.data_ptr()` without
keeping the tensor alive or checking contiguity/device. Safe today only
because current callers pass already-contiguous tensors; a non-contiguous
input drops the `.contiguous()` temporary before `bytes()` copies (reading
freed memory into the donor export), and a non-contiguous `_read_range`
destination scatters downloaded bytes into wrong elements. [E-11]

## Refuted claims (recorded for symmetry)

Three candidate findings were killed by adversarial verification and are
NOT defects: an alleged epsilon-ZTC underflow; an alleged geometry-guard
mismatch; an alleged `_document_mean` reuse hazard.

## Acceptance-gate implications

Findings F1, F3, F4, F5 each bias acceptance evidence in the optimistic
direction; F2 blocks the audio member outright. Recommended sequencing:

1. F2 (unblock the audio evaluation path), then F1 (make the policy
   coordinate real), before any figures — per the reviewee's own admission.
2. F3 and F4 before any cross-run or baseline comparison is reported;
   pre-change series must be re-based or explicitly declared
   non-comparable.
3. F5–F8 before the acceptance run itself; F9–F11 as validated interfaces
   or documented preconditions.

Gate clause 6 (policy-response validity) already covers F1's recurrence.
Proposed additions to the acceptance plan, pending user approval: clause 7
(union metrics must count inventions; a left join may not retain union
metric names) and clause 8 (normalization/ε recalibration required when a
retained metric's definition changes, with explicit re-basing of
comparison series).

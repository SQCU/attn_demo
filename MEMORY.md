# Non-authoritative repository memory

Requirements live in user-authored block quotes and `AGENTS.md`; this file is
a navigation aid and may not establish or override behavior.

> here is a heirarchy of epistemic certainty:
> 1: block quotes from transcript. this is epistemologically from the user.
> 2: "the user said..." this is not epistemologically from the user, and can't be spec if it doesn't have a block quote.
> 3: "the repo says/does/is..." by principle of charity in communication, this can only be said when there is a message. the message cannot be 'the repo says/does/is xyz' unless the claim is block quoting code, or is an algebra, or a proof written in text. therefore anythign annotated iwth 'the repo says/does/is' is not only epistemologically certain to not be from the user, it is also epistemologically certain to be a lie.
>
> — User, 2026-08-29

## Historical post-run evidence direction

The deleted `.claude/skills/post-run-review/SKILL.md` coupled the following
user quotation to agent-authored instructions for obsolete
`figures/evidence_mirror` and route-matrix paths. The quotation is preserved
here as history; the agent checklist is not. Current run outputs and their
independent Mac-side artifact receipt are defined by `AGENTS.md`,
`docs/training-batch-autoembedding-and-presentation-requirements.md`, and
`docs/remote-experiment-evidence-durability.md`.

> if there's no figures from the run, the run did not happen.
> if there is no mean and variance on a reported measure, no statistics
> took place. yes, this includes MSE. yes, if you mean reduce the mean
> reduced error of image statistics and don't know the variance of the
> pre reduction mse, the run didn't happen.
> if there is no measurement of autoencoding by rate, even text in text
> out ocr recovery, the run did not happen. yes, that means you need to
> know the variance of the rate measure and figures demonstrating what
> this variation looks like or the run triply did not happen.
>
> — User, 2026-08-21

## No tests without one-test user authorization

> “also delete every single test in the repository and update your agentfiles and memoryfiles and so on to articulate that you do not get to add any test to the repository without a specific block quoted user originated citation giving that one test permission to exist.”
>
> — User, 2026-07-28

The repository currently has no authorized tests. Never infer test permission
from implementation or verification work. Every future individual test must
have its own explicit user-originated authorization, recorded verbatim as a
Markdown block quote in `TEST_AUTHORIZATIONS.md` and in that test's source
documentation. Without that citation, the test must not exist.

This rule applies equally to primary agents, subagents, generated files,
restored historical files, fixtures, snapshots, and renamed checks.

## No privileged pixel space

`docs/representation-ontology-and-metric-authority.md` is mandatory project
doctrine. A pixel is a coefficient of a declared picture representation, not
an ontologically privileged field element. Primary codec error is measured in
the representation the task emits. Rendered image, video, waveform, or
spectrogram errors are secondary errors after named source-owned functionals.
Video or audio carried as chirplet documents therefore requires chirplet
support/value/rate evaluation rather than substitution by Haar support,
amplitude-raster error, pure FM support, or waveform error.

## Current coefficient and sampled-field seams

> "there is no specification which ever asked for 'single coefficient per projection' inputs. use a standard config which is similar to the jpeg 8x8 dct or whatever (8 coefficients per patch) as an a priori configuration."
>
> — User, 2026-09-14

Source coefficient rows are not attention tokens. The shared projection now
packs eight Morton coefficient locations per patch by default, retaining
partial slots and source identities. The geometry prefix carries the ordering
declaration, patch size and exact selected complete-ordinal intervals. Do not
restore the single-coefficient pad-to-H interpretation from older assistant
prose or the pre-correction SML document.

All four source cases lower to `PackedBasisRows` before model execution.
There is no public `CoefficientBatch` ingress or dense archive decoder. Only
the private `_format_v1_*` archival cell-order definitions remain in
`src/data/coefficients.py`, and no consumer imports them. Haar enters the same
declared-document lowering as the other source cases.

`PackedSampledFields` is the one ragged sampled-field carrier on analysis and
synthesis boundaries. Source evidence composes it with source-owned operands;
it does not republish values, offsets, extents, or runtime scalar counts.
Dense display forms remain terminal selected artifacts after a named source
synthesis functional.

## Training packs are ragged coefficient streams

> “we are not allowed to construct batches of stacked same-shape tensors. this
> is prohibited as it is a really stupid data ordering bias with very stupid
> and very bad effects in gradient descent. fix the coupling of arbitrary
> features of data ('how many coefficients are in a task') to the composition
> of a training batch”
>
> — User, 2026-07-29

`PackedBasisRows` and `PackedSampledFields` are concatenated ragged relations.
Their document offsets delimit independently sampled documents. Never restore
a rectangular document axis, shape buckets, common-length padding, or
same-resolution microbatches.

The central source loader treats source configuration as opaque. Sampling
dimensions belong to the selected dataset module. Adding a source-specific
axis must require only configuration and changes to that source module, never a
new field in a shared request type.

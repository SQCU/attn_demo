# Durable repository memory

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

## Codec data defines training

Every executable trainer was removed while the codec data contract was
rewritten. `src.data.open_source()` now resolves an imported coefficient
producer. That producer emits independently shaped `CoefficientDocument`
objects and `prepare_batch()` forms the only admitted training representation:
a packed `CoefficientBatch`. Future training work must start from that
interface; it must not restore an RGB-first loader or materialize a
raster-shaped torch image.

Display conversion is terminal-only through `src.data.export`, which streams
inverse lifting scanlines into CPU arrays or encoded image files.

## Training packs are ragged coefficient streams

> “we are not allowed to construct batches of stacked same-shape tensors. this
> is prohibited as it is a really stupid data ordering bias with very stupid
> and very bad effects in gradient descent. fix the coupling of arbitrary
> features of data ('how many coefficients are in a task') to the composition
> of a training batch”
>
> — User, 2026-07-29

`CoefficientBatch.bricks` is one concatenated stream. Document offsets and
per-document layouts delimit independently sampled shapes. Never restore a
rectangular document axis, shape buckets, common-length padding, or
same-resolution microbatches.

The central source loader treats source configuration as opaque. Sampling
dimensions belong to the selected dataset module. Adding a source-specific
axis must require only configuration and changes to that source module, never a
new field in a shared request type.

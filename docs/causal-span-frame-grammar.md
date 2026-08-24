# Literal causal basis-span grammar

The normative operation graph is
[`chirplet-basis-integration-program.sml`](chirplet-basis-integration-program.sml).
This document states its serialization consequences.

The atomic serialized unit is literal and contiguous:

```text
basis-span = [span header] [field/route program] [coefficient rows]
document   = basis-span-A @ basis-span-B @ ...
```

Headers and programs are prefixes, never inferred tags for a model-side
branch.  The source/configuration has already selected the exact embedding,
unembedding, task relation, rate relation, and optional synthesis functional
before the sequence is lowered.  The model consumes one H-rank sequence and
does not inspect header integers, modality names, tensor widths, orientation
counts, or coefficient values to choose tables or behavior.

Coefficient rows are explicit basis coordinates in their declared order.
Morton coding can order spatial addresses.  Time, frequency, scale,
orientation, phase, channel geometry, and other basis coordinates remain
explicit operands; unrelated orientations or basis types are not packed into
one wider embedding row.  Document packs are ragged concatenations with
offsets, never same-shape stacks, buckets, or padded document grids.

Temporal preparation may use bounded block-local recurrence when required by
the declared analysis functional.  This preprocessing does not create a
temporal model class: image, video, audio, and mixed-basis spans all traverse
the same shared encoder and decoder.  Terminal synthesis may materialize a
bounded selected image, video, or waveform, but the model output remains the
declared coefficient document.

Every basis span carries the exact task-metric functional named by its basis
program.  The shared evaluator applies it to every loss-bearing and evaluated
policy output, retaining program, policy, rate, and training-step axes before
reduction.  Presentation metrics are secondary relations after a named
synthesis functional.

The deleted span-frame implementation violated this grammar by deriving table
classes from header values and by giving individual tools their own transforms
and evaluators.  It is not a compatibility surface.

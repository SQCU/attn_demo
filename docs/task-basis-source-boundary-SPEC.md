# Task-basis source boundary SPEC

## User, 2026-08-30 — eliminate specialized shared semantics

> why or how are there specialized types which exist only for audio and not for other data? what has been inlined or placed at the wrong site of responsibility in the codebase if this happened? who fucked around and what repo rules were violated? how is this to be handled and how are you going to eliminate all duplicated or 'specialized' (never allwoed) code?

## User, 2026-08-26 — no source-kind model path

> "without any rampant excesses in allocation, performance, flops, runtime
> complexity, or multiplicity of specially named and string-typed special
> casing of different chirplet using fields (e.g. the encoder shouldn't have
> an audio document class anywhere in the source at all, since we use
> chirplets for motion, audio, and also wiggling phase pulse scanned
> geometry)"

## User-supplied repository instruction, 2026-08-30 — one row boundary

> Audio chirplets, motion chirplets, pulse-echo chirplets,
> and Haar all lower to the one `PackedBasisRows` relation before model execution. Each row names one explicit
> basis coordinate and carries one H-rank value vector through the shared embedding/unembedding.

## User, 2026-08-30 — selection has two realized operands

> rejection smapling was specified in terms of two things: budget and pdf. a pdf that covers the entire coefficient tensor is complete. a budget which has a scalar value is compelte. that is two fields and if the serialization/morton lowering for representing causally ordered coarse-to-fine ordered coefficients was written at all, there is only one way to impose budgets on inputs. that way of imposing budgets could be a pdf drawn from converting the eps ztc field into a pdf, but any pdf would do, including a uniform pdf.

## User, 2026-08-30 — one parallel ragged edge field

> The epsilon-ZTC estimator should emit every present edge’s field in one ragged batched causal-attention evaluation.

# Data-dependent control and input-failure authority

This repository does not compute counterfactual outputs for operands outside a
public function's declared schema.  A schema violation is evidence about the
first defective producer or caller.  Execution therefore terminates at the
boundary that discovers it.  It does not return a sentinel relation, publish a
status column for a later stage, substitute an alternate parser, invent a
virtual output page, retry with a larger arena, or continue with a truncated or
empty result.

This policy comes directly from the user:

> “remove the entire system of closures which were introduced to handle
> counterfactual input errors. then write some project documentation that we
> don't care about counterfactual data input errors and write code which crashes
> on schema violations so we can RCA them, and that a special dispensation in
> the form of natural language prose block quoted from a user giving exact
> authorization is required in all situations where anyone wants to
> 'defensively program' or introduce data dependent control flow anywhere in
> attn_demo.”
>
> — User, 2026-08-24

## Required failure semantics

The supported operand schema is the domain of the function.  Host-visible
schema violations raise at the public boundary.  Violations discovered inside
a device program terminate that program immediately.  The failing operation is
then RCA evidence; it is not an alternate task result.

The following are forbidden without a later, exact authorization entry:

- a fallback, retry, repair, compatibility, or best-effort branch;
- a status/error tensor whose purpose is to let downstream computation survive
  an invalid input;
- a virtual page, sink row, clipped logical count, silently skipped invalid row,
  or successful empty result;
- grow-and-replay that reinterprets invalid syntax or an AVC program whose
  exact compiled storage contract was violated;
- missing-operand synthesis, including constructing a schedule inside a caller
  that was specified to consume a schedule;
- data-dependent orchestration that changes which functionals are called or
  changes the returned schema.

Tensor predicates, masks, scatter/gather addresses, and counted logical
terminals are ordinary operands.  They do not become control-flow authority by
being data-dependent: a fixed functional consumes them and returns its declared
codomain.  Turning one of those values into a host branch, alternate call graph,
retry, or different output type is data-dependent control flow and requires the
authorization below.

This document does not redefine the separately authorized high-water storage
protocol for valid counted sparse coefficient publications.  That protocol
reports required storage at its existing outer allocation boundary; it may not
be recruited to make malformed source syntax, missing operands, or an invalid
compiled AVC program look successful.

## Authorization format

An exception is admitted only when all of the following appear in this file
before the implementation lands:

1. the exact repository paths and symbols;
2. the exact behavior being authorized;
3. a verbatim Markdown block quote of natural-language user prose that
   explicitly authorizes that behavior; and
4. the date of that authorization.

A quote authorizes only the named behavior and symbols.  Similar code, another
backend, another dataset, or a broader error class requires another quote.
Implementation convenience, codec folklore, compatibility, resilience, tests,
and an agent's own prose are not authorization.

## Existing authorization: AVC entropy progress

Paths and symbols:

- `native/video/device_transition_program.cuh`: the device transition queue;
- `native/video/avc_program_cuda.cu`: CABAC entropy-lane progress;
- `native/video/avc_reference_program_cuda.cu`: reference-state progress.

Authorized behavior: valid AVC syntax has genuinely state-dependent bit
consumption and reference progress.  Those functions may advance device-live
state until the declared transition terminates.  This does not authorize error
status propagation, malformed-input recovery, virtual pages, host retries, or
grow-and-replay.

> “if we gave you ocaml and a hunger for revenge could you buddy cop movie your
> way into a lean4fbip style device resident kernel which handles the part that
> sounds like state dependent progress? jsut because the videos sound like data
> doesn't mean they aren't compileable or that the way the data turns into
> execution has to be a bad slow stinky static control flow”
>
> — User, 2026-08-24

No defensive-programming exception is currently authorized.

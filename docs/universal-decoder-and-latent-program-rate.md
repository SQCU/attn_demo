# Universal decoder, latent programs, and temporal rate

The shared decoder is a nonlinear program.  A short embedding sequence need
not be interpreted as a linear table of output coefficients.  Given the right
operands, the decoder may implement

```text
(previous coefficient/latent field,
 transform/path program,
 output Morton coordinate,
 query time)
    -> requested transformed Haar coefficient.
```

This note separates that expressivity claim from the current public latent ABI
and records why document-level FSQ/RVQ is deliberately deferred until the
delta-frame representation supplies the object it is meant to compress.

## Research sequence

The present sparse autoencoder milestone intentionally materializes one dense
feature vector for every retained row in a ragged sparse coefficient carrier.
It establishes:

1. exact coefficient-native data and reconstruction semantics;
2. A/B continuous-field supervision and sampled context knockout;
3. causal route/metadata prefixes;
4. sparse encoder and decoder tensor execution; and
5. the unquantized reconstruction and throughput control.

It is explicitly **not** the hypersparse tokenization result.  Dense feature
width over sparse ragged rows is the control representation from which the
later tokenization gain will be measured.

Delta frames precede latent tokenization for a substantive reason.  They expose
sequences in which a simple path changes many spatial coefficient blocks, so
the number of materialized coefficient-aligned latents and the true temporal
description length visibly diverge.  Without that experiment, an FSQ/RVQ
module could reduce scalar precision or memorize static-image regularities
without demonstrating the central claim: that a large structured latent field
can collapse to a few reusable path/content program tokens.

The intended progression is

```text
sparse coefficient carrier and A/B context execution
    -> unquantized delta-frame/path representation
    -> measured latent-field repetition and transform structure
    -> document-level FSQ/RVQ latent program
    -> hypersparse hyperresolution image/video tokenization.
```

The exact pre-FSQ causal decoder presentation, sparse update integration, and
unsupervised query-frame task are specified in
`docs/unsupervised-sparse-delta-flow-decoder.md`.

## What universal approximation supplies

Classical universal-approximation results show that sufficiently wide neural
networks approximate continuous finite-dimensional functions uniformly on
compact sets.  Transformer results extend this to continuous sequence-to-
sequence maps on compact domains when positional information is available.
Relevant statements include Hornik's [approximation theorem for multilayer
networks](https://www.sciencedirect.com/science/article/pii/089360809190009T)
and Yun et al.'s [Transformer sequence-to-sequence universality
result](https://research.google/pubs/are-transformers-universal-approximators-of-sequence-to-sequence-functions/).

For bounded coefficient depth, bounded sequence capacity, bounded transform
parameters, and bounded time coordinates, the desired map is therefore inside
the approximable function class.  The decoder is not restricted to XOR-free or
linear unembedding behavior.  It can condition every output coordinate on all
causally available root, route, and path tokens.

Rotation followed by Haar analysis is also constructively ordinary.  If

```text
I = sum_b c_b psi_b
```

and spatial transform `g` acts on the image, then the transformed coefficient
at output Haar address `a` is

```text
c'_a = sum_b T_ab(g) c_b,
T_ab(g) = inner_product(psi_b,
                        transformed_output_basis(g, psi_a)).
```

For a fixed transform, the map is linear in source coefficients and nonlinear
only in the small transform operand.  Compactly supported basis functions
interact only when their transformed supports overlap.  A coordinate-queried
attention decoder can therefore select relevant source rows and approximate
the transform-dependent overlap weights.  This is an efficient circuit to
learn, not merely an appeal to an arbitrarily huge generic MLP.

The epsilon threshold is discontinuous, so a continuous network cannot
uniformly approximate the exact hard route at its boundary.  The existing
design already resolves this correctly: the network predicts the continuous
critical-epsilon field and an analytic comparison/rejection functional applies
the discrete threshold and budget.

## What the theorem does not supply

Universal approximation is an existence result.  It does not prove:

- that SGD finds the transform program;
- that the approximating network is small or computationally efficient;
- that a short code identifies one trajectory among aliased possibilities;
- that behavior extrapolates outside the trained time/geometry domain;
- that repeated autoregressive application is numerically stable;
- that the representation obeys rotation/translation composition laws; or
- that a finite codebook has enough rate for the requested distortion.

These properties require the operand interface, task distribution, code-rate
bottleneck, and evaluation proof objects described elsewhere in this project.

## Conditional rate is the source of the extreme compression

For an arbitrary new texture, a motion code cannot contain the texture's
information.  The previous decoded/root field supplies that information as
causal side information.  The delta program need only specify a low-dimensional
group action:

```text
next field = decoder(previous field, transform code, output coordinate).
```

A translated/rotated copy of one known texture lies on a low-dimensional orbit
even though every rendered frame contains many pixels and may contain many
nonzero Haar coefficients.  At target error `delta`, its motion rate scales
with the precision required for pose/path parameters, not with raster area.

This is the same distinction expressed by conditional entropy:

```text
H(next field | previous field, motion family)
    << H(next field).
```

The network weights amortize the rule for applying motions.  The per-sequence
code selects the rule and its parameters.

## Current public latent control

The current implementation intentionally stops before the final latent-program
bottleneck.

`SparseMultiLODEncoding` explicitly carries one public content latent per
selected coefficient row.  The configured latent width is 512 scalars.  A and
B's short RVQ programs describe the continuous support field and are prepended
as causal route tokens, but they do not quantize or replace the coefficient-
value content latents.

At the current 16-bit transport accounting, one latent row costs

```text
512 * 16 = 8192 bits = 1024 bytes.
```

Consequently 2 coarse plus 16--32 fine rows cost 18--34 KiB for one root or
delta field before entropy coding.  Eight such delta fields cost 144--272 KiB,
plus the initialization field.  Calling these 18--34 "tokens" without charging
their 512 continuous scalars would not yet be a hypersparse compression result.
They are the deliberately unquantized control for that later result.

HumanSand four-over-six weights reduce model execution bandwidth; they do not
quantize the public latent transport.

In the current forward, B joins A-produced content latents onto B's selected
coefficient addresses before the decoder backbone.  Thus the decoder is
nonlinear and contextual, but the public value code still scales with selected
content rows.  The short route program can generate topology; it is not yet a
short program that reconstructs a much larger repeated content-latent field.

## The deferred document-level FSQ/RVQ module

After delta-frame behavior is established, the desired distinction is

```text
expanded structured latent field E[a]
    -- latent program encoder -->
short variable-length codes z_0 .. z_(m-1)
    -- shared decoder queried at address a -->
reconstructed E_hat[a].
```

FSQ supplies stable finite scalar codes without a learned-codebook-collapse
excuse.  Residual quantization supplies progressive refinements.  SoundStream-
style prefix dropout forces early tokens to explain dominant repeated or
transported structure while later tokens repair rare details.

The module must be document-level and address-conditioned.  Independently
quantizing every 512-wide row leaves one code per row.  That may reduce bits per
row but does not reduce transformer context length.  Likewise, entropy-coding a
long run of repeated row IDs reduces file bits but still leaves a long expanded
sequence if expansion happens before the expensive backbone.

The useful program is instead placed in the causal prefix and reconstructs
latent spans at their queried Morton/scale/time coordinates.  An expanded
field may be generated tilewise inside the decoder and need never exist as one
complete materialized tensor.

The current identity/no-quantization representation remains the base case:

```text
latent_program.encode(E) = E
latent_program.decode(E, addresses) = E
```

The FSQ/RVQ configuration is an ablatable representation of the same latent
field and must first match that base case at adequate rate.

## Bouncing texture and checkerboard consequences

### Local moving texture

For a textured square moving in a sparse field, a compact representation can
be

```text
initial texture/root latents
+ translation/rotation center
+ angular/linear velocity or path controls
+ sparse collision/events
+ small innovation code.
```

The decoder applies the learned transform to the root field when queried.  It
does not retransmit texture values at each new position.  A document-level
latent program may further compress repetitive expanded rows produced by this
operation.

Eight observations hours apart do not uniquely determine arbitrary angular
velocity.  Rotation symmetries and unknown winding counts produce identical
observations.  A deterministic encoder can choose a learned likely path, but
the true path requires additional observations or transmitted winding/event
information.  Universal approximation cannot recover information absent from
its operands.

### Full-field checkerboard

A full-resolution checkerboard can have a tiny procedural description while
having many genuinely nonzero Haar rows.  Epsilon/ZTC must retain those rows at
the requested fidelity; calling them zero would violate ground-truth support.

The **transmitted program** may nevertheless remain short:

```text
checkerboard/template identity
+ colours/frequency/phase
+ transform path.
```

The decoder must eventually evaluate every requested nonzero coefficient or
output pixel.  Compression length can be constant while output work is dense.
If the output ABI requires an explicit coefficient list, that list has an
unavoidable size even though it can be streamed from a tiny code.  Avoiding
that output work requires the downstream consumer to accept the procedural
program directly, as a shader would.

The current one-latent-per-selected-row public code couples transmitted latent
length to this output list.  The address-queried latent-program decoder is what
breaks that coupling.

## Minutes versus centuries

For an exactly periodic or closed-form transform, requested output-frame count
does not need to affect transmitted code length.  Querying one minute or one
century changes decoder invocations and the timestamp operand, not the texture
or motion program.

There are still precision limits.  To keep position error below `epsilon_x`
over duration `T`, an unconstrained velocity generally needs error

```text
epsilon_v <= epsilon_x / T.
```

The required parameter precision therefore grows approximately like
`log2(T)` unless velocity/period belongs to an exactly represented discrete or
rational family.  Recursive one-frame stepping also accumulates decoder error.
The stable implementation evaluates pose from the root and absolute/modular
time, or periodically transmits new roots, rather than integrating thousands
of approximate transforms merely to answer a late query.

For a pause-menu checkerboard with a learned exact periodic path, minutes and
centuries can therefore use essentially the same program tokens plus a wider
time/winding operand.  For an arbitrary observed path with unresolved events,
rate must grow with those events and with the precision needed to locate them.

## Acceptance sequence

The required proof sequence preserves the research dependency rather than
prematurely installing a tokenizer:

1. Train the unquantized decoder to transform a previous sparse coefficient field using
   explicit translation/rotation operands and output-address queries.
2. Verify direct root-to-time evaluation against recursive stepping and measure
   long-horizon drift.
3. Measure how materialized latent row count, latent covariance/repetition, and
   conditional description length vary relative to affected coefficient rows.
4. Only then compare one-latent-per-row transport with document-level FSQ/RVQ programs at
   matched coefficient distortion.
5. Sweep program prefix length and verify that rate follows transform/texture
   complexity rather than requested frame count.
6. Test aliased rotations with explicit winding controls so the evaluator can
   distinguish uncertainty from model failure.
7. Include local textured squares, sparse particles, global checkerboards,
   cuts, and IID innovations.

Success is not merely that a wide network can memorize the render.  It is that
held-out textures and paths reuse the shared transform program, that program
length stays nearly constant as query density increases, and that all remaining
error appears as measured FSQ/RVQ distortion or explicit innovation rate.

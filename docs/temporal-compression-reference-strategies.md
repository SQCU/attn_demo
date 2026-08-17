# Temporal compression reference strategies

This project should be compared against three qualitatively different
compression oracles:

1. authored object/display-list animation, exemplified by SWF/Flash;
2. executable generative animation, exemplified by shader programs; and
3. blind predictive coding of rendered samples, exemplified by AV2 and
   H.266/VVC.

They do not receive the same information.  A Flash file or shader begins with
the authoring program, objects, identities, parameters, and often procedural
seeds.  A video encoder and our learned encoder ordinarily begin with rendered
observations.  The former are privileged-source description-length oracles;
the latter must solve an inverse problem before they can exploit the same
factorization.

The comparison therefore has two gaps:

```text
program-inference regret
  = learned per-sequence rate - known source-program rate

raster-coding regret
  = learned per-sequence rate - reference video-codec rate
```

The first is measurable exactly on procedurally generated controls.  The second
is measurable on every video.  Neither number substitutes for the other.

## Common accounting

For a sequence `X` and distortion battery `D`, report a complete
rate-distortion-compute tuple:

```text
(per-sequence bits,
 amortized shared-decoder bits,
 decoded coefficient/raster distortion,
 encoder compute,
 decoder compute per queried timestamp,
 random-access dependency span).
```

Shared runtimes are treated symmetrically.  Flash Player or a shader compiler
is not charged to every file; correspondingly, fixed neural decoder weights
are reported separately and amortized over a declared corpus duration.  Source
textures, symbol dictionaries, clip-specific optimized weights, path tokens,
coefficient payloads, and entropy-model side information are charged to the
sequence that uses them unless an explicitly shared corpus dictionary is being
measured.

The neural codec does not yet earn a literal bit-rate claim merely by counting
embeddings.  Reports distinguish:

- token/row counts;
- cross-entropy-estimated bits;
- actual entropy-coded metadata/path bits; and
- actual coefficient payload bits.

All strategies are decoded to the same timestamped RGB/coefficient target and
scored with the strict coefficient, colour, contour, covariance, and spatial
metrics.  Chroma subsampling, colour transforms, frame-rate conversion, and
film-grain synthesis are disclosed rather than hidden inside encoder defaults.

## Flash/SWF: dictionary plus display-list evolution

The SWF format separates definition tags from control tags.  Shapes, text, and
sprites are stored as reusable dictionary characters; control tags place,
transform, recolour, clip, remove, and hierarchically compose those characters
on a display list.  `ShowFrame` renders the cumulative display-list state.
The same character may be instantiated at several depths with different
transform matrices and colour transforms.  These semantics are described in
Adobe's [SWF File Format Specification, version
19](https://open-flash.github.io/documentation/).

Its natural rate is approximately

```text
symbol/vector/bitmap dictionary
+ instance and layer graph
+ transform/morph timelines
+ event/action program
+ genuinely changing assets.
```

This is extraordinarily good for repeated cels, glyphs, vector shapes,
layered compositing, affine motion, and sparse event-driven changes.  Output
resolution need not increase the vector description.  Duration need not
increase rate during a procedural or repeated hold.

It is not universally small.  Painted raster backgrounds, unique drawings,
complex per-frame deformation, and unstructured texture must still be stored
as assets or detailed morph/timeline data.  More importantly, recovering a
clean symbol dictionary and layer identity from a flattened raster sequence is
not free merely because an original author could have supplied one.

The neural correspondence is:

| SWF object | Sparse temporal codec object |
|---|---|
| dictionary character | persistent root/template latent |
| placed character instance | sparse keyed carrier plus instance state |
| placement transform | transport/path morphism |
| hierarchical sprite | composable path/subfield program |
| colour transform | compact channel/operator parameters |
| morph/timeline | temporal operator and innovation controls |
| clipping/display depth | visibility/composition state |
| `ShowFrame` | requested path-evaluation timestamp |

The current codec has sparse roots and path operands but not yet an explicit
persistent learned template dictionary.  Repeated-cel tests will reveal whether
its RVQ/path programs discover equivalent reuse or keep paying for visually
identical content.

## Shader programs: code plus state

A shader is a compiled program evaluated across many invocations.  External
uniform values link application state such as time, transforms, seeds, and
lighting parameters into the program; GLSL specifies uniforms as read-only
values initialized externally and shared across the processed primitive.  See
the Khronos [GLSL 4.60
specification](https://registry.khronos.org/OpenGL/specs/gl/GLSLangSpec.4.60.html).

Its natural rate is

```text
program
+ static textures/buffers
+ initial state/seeds
+ parameter and event trajectory.
```

A few bytes of state can generate arbitrarily many output pixels and
timestamps.  A bouncing logo, deterministic particles, plasma field, or
pseudorandom texture may therefore have tiny program description length while
having dense or apparently unpredictable Haar coefficients at every frame.

This exposes two limits:

1. image-space sparsity is not program sparsity; and
2. a short source program does not imply that a bounded encoder can infer that
   program from a few rendered samples.

The neural analogue is not transmitting arbitrary GPU machine code.  A fixed,
shared decoder supplies a learned instruction family; variable-length RVQ/path
tokens select and parameterize a member of that family.  The higher-order
sparse operator ABI evaluates those tokens on sparse coefficient carriers.
Thus the per-sequence code can behave like a shader program while remaining a
bounded, auditable tensor program.

The transport-plus-innovation equation

```text
dC = A_theta[C] dt + eta dt + dJ
```

plays the role of program plus state.  `A_theta` is the learned operator,
`eta` is information the operator did not predict, and `dJ` contains events.
If a deterministic procedural seed is present in the causal prefix, the model
may learn a tiny code for its consequences.  If the seed/program is neither
present nor inferable, the output must correctly remain expensive.

## AV2 and VVC: robust predictive raster coding

Modern hybrid codecs are the strongest blind, nonsemantic reference.  They
partition decoded frames, predict blocks from spatial and temporal context,
signal motion/warp parameters, transform and quantize prediction residuals,
entropy-code syntax and coefficients, and maintain reference-frame state.

The current [AV2 1.0 specification](https://av2.aomedia.org/) was finalized on
28 May 2026.  Its normative tools include multiple reference frames,
translation/global and local-warp motion, optical-flow and motion-vector
refinement modes, compound prediction, adaptive partition/transform syntax,
and parametric film-grain models with seeds.  The official syntax browser
documents [global motion, local refinement, optical flow, and film-grain
signaling](https://av2.aomedia.org/v1.0.0/syntax_browser.html).

The January 2026 revision of [ITU-T
H.266/VVC](https://www.itu.int/rec/dologin_pub.asp?id=T-REC-H.266-202601-I%21%21PDF-E&lang=s&type=items)
likewise includes hierarchical coding-tree partitioning, translational and
affine inter prediction, geometric partitioning, reference-picture tools,
multiple transforms, quantization, entropy coding, and in-loop reconstruction
filters.

These codecs already mix the three strategies more than a simple
"motion-vector codec" description suggests:

- global/affine/warped motion is a small transport program;
- partitioning selects where different local programs apply;
- transformed residuals are sparse innovations;
- reference frames are a bounded persistent dictionary; and
- parametric film-grain synthesis replaces expensive signal samples with a
  model and seed.

Their great strength is robust rate-distortion over unseen raster video without
recovering objects, shaders, or scene graphs.  Their limitation is a finite,
hand-authored vocabulary applied to discrete pictures/GOP dependencies.  A
simple shader can still be far shorter than the corresponding optimal raster
bitstream, and arbitrarily dense query times ordinarily require transmitting
or synthesizing additional discrete pictures.

## Learned video-codec precedent

Existing neural video codecs validate only part of the proposed direction.
[DVC](https://openaccess.thecvf.com/content_CVPR_2019/html/Lu_DVC_An_End-To-End_Deep_Video_Compression_Framework_CVPR_2019_paper.html)
learns motion estimation/compression, compensation, residual compression, and
rate-distortion jointly, closely mirroring a conventional hybrid codec.
[Deep Contextual Video
Compression](https://proceedings.neurips.cc/paper_files/paper/2021/hash/96b250a90d3cf0868c83f8c965142d2a-Abstract.html)
argues that conditional feature coding can improve on literal residual
subtraction because `H(X-P) >= H(X|P)` in general.

Those results support learning a richer condition/operator than a fixed pixel
difference.  They do not establish that a generic frame-feature model will
recover Flash-like objects or shader-like programs.  Sparse attention after
dense featurization changes computation; it does not by itself reduce the
description length of the input, motion law, residual carrier, or output
topology.

## One neural factorization spanning all three

The intended per-sequence representation is

```text
root/template coefficient programs
+ composable transport/operator tokens
+ sparse innovation and jump programs
+ epsilon/ZTC support-field programs
+ exact retained coefficient payloads.
```

The correspondences are:

| Neural term | Flash reference | Shader reference | Video-codec reference |
|---|---|---|---|
| root/template | dictionary character | static texture/state | reference/key frame |
| operator token | instance transform/tween | program + uniform | motion/global-warp mode |
| innovation | changed asset/morph detail | updated buffer/emission | transformed residual |
| jump | timeline/event replacement | event/state discontinuity | scene cut/key frame |
| epsilon/ZTC route | sparse object presence | active invocation/support | partition/skip/significance |
| RVQ prefix | progressively richer timeline | program/control refinement | scalable syntax/rate point |

This is a sum of reusable components, not a switch among three decoder types.
A single anime frame may contain a transported painted background, repeated
cel/template layers, a shader-like particle overlay, stochastic grain, and
unpredictable hand-drawn innovations.  Each term pays rate only for the part it
explains.

## Why learning a useful factorization is plausible

It is plausible for reasons stronger than "transformers are expressive":

1. **The spatial ABI is already solved.** Morton keys, coefficient scales,
   sparse joins, and ancestor closure are not latent concepts the network must
   rediscover.
2. **Support has a proper supervised target.** The continuous epsilon/ZTC
   field supplies dense, calibrated supervision across thresholds, while
   sampled budgets expose the consequences of field error.
3. **The path algebra is explicit.** Shared carriers, identity paths,
   composition, signed time, and sparse integration give exact proof objects.
4. **Known procedural families provide identifiable curricula.** Logo motion,
   affine glyphs, particles, lighting modes, occlusion, and cuts have known
   source programs and exact program-rate controls.
5. **Variable-rate programs are optimized as such.** RVQ prefix dropout and
   data-conditional code length pressure early tokens to capture dominant
   reusable dynamics before innovations.
6. **Failure has somewhere honest to go.** Information unexplained by a compact
   operator becomes explicit sparse innovation rate rather than hidden dense
   activations or hallucinated decoder bias.

There is no theorem that SGD will infer the shortest program, and minimum
program discovery is not generally tractable.  The measurable claim is
narrower: on data generated by the implemented operator family, learned rate
should approach the known program-scale rate; on held-out natural animation,
the combined operator/innovation representation should approach or improve
the AV2/VVC rate-distortion envelope without sacrificing continuous-time query
ability.

## Reference cases and expected rate scaling

| Case | Flash/source oracle | Shader oracle | AV2/VVC | Required neural behavior |
|---|---|---|---|---|
| static/held cel | asset once | state once | reference + skips | root once; identity path |
| bouncing logo | symbol + motion/events | program + pose/velocity | reference + repeated prediction syntax | root + transport + bounce events |
| camera pan | layer transform | coordinate transform | global/affine motion + residual | global transport + disocclusion innovation |
| repeated cel layers | shared characters | textures + transforms | temporal references/blocks | persistent templates + instance paths |
| many particles | shared symbol + paths | emitter/seed/program | many local predictions/residuals | shared atoms/field operator + sparse events |
| deterministic grain | procedural filter/asset | seed + noise program | grain model + seed where supported | stochastic operator token + seed |
| hard cut | replacement display list | state jump | key/intra picture | jump/new root |
| IID novel frames | new assets every frame | only short if generator/seed is known | high residual/intra rate | high explicit innovation rate |

For a procedural case, increasing requested decoder samples from 4 to 160 must
not materially increase transmitted rate.  For a general raster case, decoder
queries cannot create untransmitted temporal information; rate must grow with
innovation entropy, path bandwidth, disocclusion, and random-access demands.

## Experimental envelope

Each synthetic source publishes its true authoring program, so the experiment
records:

```text
source-program bytes
SWF-like dictionary/timeline bytes
shader/SPIR-V-or-source bytes + assets/uniform trajectory
AV2 reference bitstream bytes
VVC reference bitstream bytes
neural actual/estimated bits by root, operator, support, and innovation
```

For natural animation, only the raster-codec and neural rows are fair blind
comparisons.  A separately reconstructed Flash-like scene graph or shader is
reported as an inferred neural/program representation, not mislabeled as the
unknown ground-truth source.

Success has three signatures:

1. procedural rate follows generator/path complexity rather than raster area
   or requested frame count;
2. held-title animation assigns reusable motion to operator/template rate and
   style-specific error to visible innovation rate; and
3. when no compact dynamics exist, rate degrades toward a strong predictive
   codec rather than producing brittle images or silently dense model state.


# Why the latent embedding strategy produces greyscale lattices and
# checkerboards instead of thumbnails

Ordered report. Claim to be explained: the failed run-945 exhibits —
mush "high-mode" reconstructions, red/green checkerboard "low-mode"
reconstructions, near-flat token thumbnails, and the lattice texture in
the decoded tau surface — are consequences of the latent embedding
strategy, not independent defects.

## 1. Greyscale is decided before any model runs

src/data/epsilon_ztc_field.py, prepare_epsilon_ztc_field_targets:

    child_magnitude = values.abs()
        .reshape(rows, groups, 4, cells // 4)
        .amax(dim=(1, 3))          # groups == channels: amax KILLS color

The field's four components are spatial quadrants whose per-channel
structure is max-collapsed at target-measurement time. The field object
is monochrome by construction; every decode of it — thumbnail included
— is necessarily greyscale. The trichromatic structure a thumbnail
exists to sketch (the dragon's yellow-on-cyan) is exactly the
information deleted here. Corrective: keep the channel axis — tau per
(child, channel), with channel joining epsilon as a conditioning query
operand of the field, per the repository's own operand pattern.

## 2. The lattice is the positional code made visible

The decode is bilinear: field(n) = latent . W . feat(n), where feat(n)
is the additive radix position basis (byte digits of the Morton
ordinal, each digit-place a learned vector). That basis is PERIODIC in
space by construction: the low byte's lanes cycle with periods 2, 4,
..., 256 across the lattice; a 2x2/4x4 grid texture is its Fourier
signature. The rendered field is therefore a sum of two parts:

    content part:   (content component of latent) . W . feat
    position part:  (position-pool component of latent) . W . feat

The second exists because document pooling sums position features into
the very latent the FSQ quantizes (the live violation recorded in
docs/positional-mechanisms.md). It is position x position — a
document-independent, spatially periodic pattern.

Whenever the content part is weak — content-starved low-budget draws,
channel-collapsed targets (Section 1), quantization noise landing on
the entangled sum (Q(c + a) != Q(c) + a) — the periodic part dominates
the output. What the renderer then shows is not the image's structure
but the addressing scheme's: a lattice in the tau surface, a
checkerboard in coefficient space. The run-945 exhibits are photographs
of the positional code.

## 3. Each exhibit, assigned

- tau-surface lattice (threshold-family probe, run 945): direct
  rendering of the periodic basis; content contrast near zero after the
  spatial std collapsed 0.046 -> 0.010 across the run.
- low-mode checkerboards (b_only draws 1, 5, 6, 7): with 64-256 rows
  retained, the coefficient decoder's conditional is content-starved;
  the superposed address component of the conditioning latents is the
  strongest remaining signal, and its byte-periodicity renders as
  brick-aligned red/green alternation. A decode defect in the sense
  that the architecture supplies the defective signal — not a rate
  effect, and not fixable by budgets.
- high-mode mush: content evidence present but carrying additive
  positional interference in every conditioning vector — broadband
  blur rather than periodic artifact.
- flat probability thumbnails: sigmoid of (weak content + strong
  periodic zero-mean texture) saturates toward its midpoint; the
  monochrome statistic (Section 1) guarantees there was no chroma
  axis to survive anyway.

## 4. Why 937 sketched structure and 945 did not

Run 937's thumbnail showed quadrant structure (sigma 0.044); 945's is
flat (0.010). The 945 changes (breadth publication, B_B redraw under
the b rng stream) shifted the training route distribution toward
budget-limited carriers — more content-starved conditioning — while
the positional basis is training-invariant. The ratio
content-signal : position-interference moved against content; the
lattice/flatness followed. The direction of the change confirms the
mechanism: interference from the embedding strategy sets the floor on
how content-starved the conditioning may become before the decode
renders addresses instead of images.

## 5. Prescription (already partially recorded)

1. Channel-resolved field targets: tau[child, channel]; channel as a
   query operand (Section 1 fix).
2. The positional purge of docs/positional-mechanisms.md: strip
   additive address vectors from encoder rows and pooling; Morton RoPE
   on Q/K; compressed tokenized metadata header; position as data only
   in query paths. This removes the periodic basis from every stream a
   codebook quantizes — the lattice and checkerboard sources.
3. Re-run the threshold-family probe after (1)+(2); the acceptance
   criterion is a trichromatic structure sketch whose per-epsilon
   panels show structure surviving longest where the image has content.

## Amendment: the 4*C widening is rejected; the norm statistic is the fix

Materializing channel as a field axis ([rows, 4*C] targets) is channel
special-casing — the amax crime in constructive form. The correct
statistic treats each cell as a vector-valued sample:

    child_significance = max over child's cells of ||cell||_2 over C

One line in prepare_epsilon_ztc_field_targets; field stays width 8; no
kernel or ABI changes; chroma energy fully retained (a blue-only edge
counts at full strength), so the recolorability fallacy is gone while
the field remains the WHERE object. Color content belongs to the
content stream and the metadata codes, never to the field axis.

Also recorded: the channel-planar brick layout (C sequential planes per
brick) is itself a wart — it fights cross-channel correlation (color is
near rank-1 at a cell), block-scaled fp4/fp8 numerics (per-plane scale
drift = hue artifacts), the 2:4 structured-sparsity constraint on
embed/unembed (local pruning patterns vs non-local redundancy), and it
invited the amax bug via reshape gymnastics. Archive-ABI-affecting;
flagged for a future data-layout revision, not touched now.

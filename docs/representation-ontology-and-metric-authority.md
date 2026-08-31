# Representation ontology and metric authority

This document is required introductory reading for work on `attn_demo`.
It defines what the repository means by a sample, a coefficient, a raster,
an output, and an error.  Its purpose is to prevent a conventional display
representation from being silently promoted to the ontology of the task.

## A pixel is already a coefficient

`Pixel` abbreviates *picture element*.  The word was introduced in the 1960s
for elements of digitally scanned pictures, including the mediated image data
handled by the Jet Propulsion Laboratory.  It does not mean *physical element*,
*scene element*, or *ground-truth element*.  See the
[Oxford word origin](https://www.oxfordlearnersdictionaries.com/definition/english/pixel),
[NASA's record of Billingsley's 1965 JPL work](https://ntrs.nasa.gov/citations/19660062387),
and Richard Lyon's
[history of the term](https://dicklyon.com/tech/Photography/Pixel-SPIE06-Lyon.pdf).

For a field `f`, a stored raster amplitude has the general form

```text
y_i = A_i(f),
```

where `A_i` is an acquisition functional: a point sample, a sensor footprint,
an area integral, a filter response, or some other declared observation.  The
raster vector `y` is therefore a coefficient vector for the selected family
`{A_i}`.  A Haar, Fourier, wavelet, chirplet, or learned coefficient has the
same form with a different family of functionals.

Both kinds of coordinates have sampling, support, resolution, normalization,
and boundary conventions.  A raster coordinate usually hides those choices
behind familiarity.  It is not more spatial, less transformed, or closer to
the field merely because it is called a pixel.

Accordingly, `pixel space` is not a neutral synonym for reality.  It is one
coefficient representation whose picture/display convention has been
naturalized.

## The task representation owns primary error

Every source must declare the representation that crosses the data-module
boundary.  That declaration includes its analysis family, sampling lattice,
ordering, normalization, gauge, boundary behavior, and coefficient-support
law.  The model's task is to reconstruct that declared document.

Primary evaluation therefore compares model output with its target in that
same declared representation.  For a sparse coefficient document this means,
at minimum, keeping distinct:

- support error: missed and invented coefficient coordinates;
- coefficient-value error on the relevant support relation;
- rate: retained rows, valid scalars, and serialized metadata/coefficient cost;
- errors resolved by the representation's own coordinates, such as refinement
  support, location, orientation, frequency, phase, or time support; and
- population means and variances across independently sampled documents, not
  merely repeated presentations of one source state.

No inverse renderer is required to define those quantities.

For a complete orthonormal change of coordinates, squared error is preserved
up to the declared normalization by Parseval's identity.  This is an
equivalence between two coordinate calculations, not a promotion of either
coordinate system to canonical form.  Truncation, sparse support selection,
redundancy, a nonorthogonal analysis, choice of dual, gauge fixing,
interpolation, clipping, and nonlinear display transfer can all destroy that
simple equivalence.

## Synthesis and display are named secondary functionals

A source may provide a bounded synthesis or presentation functional `R` for
inspection:

```text
coefficient document c -> R(c).
```

An error measured after this operation is **error after `R`**.  It is not an
unqualified image error and is not automatically model error.  A report must
name the functional, its sampling and normalization, and the target relation
to which it was applied.  For example:

```text
RGB raster-amplitude MSE after <named source synthesis functional>
```

is meaningful as a source-specific display diagnostic.  Calling it simply
`image MSE` falsely suggests that the resulting raster is the unique or
central form of the data.

Rendered videos, images, waveforms, spectrograms, kymographs, and histograms
are valuable evidence of what a measured coefficient error looks like.  They
do not replace the task-space measure and may not silently become its target.

## Video

A video task is not ontologically a stack of canonical raster frames.  It is
a sampled spatiotemporal field represented under the source's declared law.

When the transported and reconstructed document is a chirplet document, the
primary errors are chirplet support error, chirplet coefficient-value error,
and chirplet rate.  Haar support error is not a substitute.  An amplitude-raster
error after integrating and synthesizing the chirplet document is not a
substitute.  It is a secondary measurement after a named map.

Video evaluation should therefore report, as applicable:

- missed and invented chirplet support by time, frequency, refinement support,
  orientation, phase, and spatial support;
- coefficient error on matched or declared-union support;
- support/value/rate error under sampled document budgets and declared
  complete-row PDFs rather than one refinement-depth-only comparison;
- serialized coefficient and metadata rate per unit presentation time;
- recovered temporal or gauge metadata error; and
- population variation across independent source documents and trajectories.

Selected RGB videos and metric-over-time figures then demonstrate how those
errors present under a specific synthesis functional.  They do not establish
a privileged raster ontology.

## Audio

The same rule applies to audio.  If the source document is a chirplet or other
time-frequency coefficient document, its support and values define the primary
autoencoding relation.  Pure FM support error is not a substitute for chirplet
support error when the task representation includes time localization,
envelope, phase, or nested-resolution structure.  Waveform-amplitude error after an
inverse transform is also not the primary relation merely because a waveform
is familiar.

Forcing every comparison through waveform amplitudes can introduce an
integration-dependent, highly multi-resolution, dynamically ranged error whose
conditioning reflects the selected synthesis map as much as the codec.  Such
a measurement may be useful, but it must be named as error after that map and
reported alongside the task-basis error.

## Repository consequences

1. Do not use unqualified `pixel error`, `image error`, or `waveform error` as
   a model-quality claim.
2. Do not describe a raster as `ground truth` unless the source contract
   explicitly defines that raster observation as the task representation.
3. Treat every raster amplitude as a coefficient of a declared raster
   acquisition/reconstruction family.
4. Measure an autoencoder first in the representation it is trained to emit.
5. Keep support error separate from value error.  Zero-filling a missing
   coefficient is not the same event as reconstructing a present coefficient
   inaccurately.
6. Name every cross-representation operator used for secondary metrics and
   state whether it is complete, invertible, orthonormal, truncated,
   redundant, gauged, clipped, or resampled.
7. Use rendered artifacts to interpret representative task-space errors over
   training and rate.  Do not use them to manufacture a different task.
8. Never offer refinement-depth-only truncation as the complete rate study.
   Include independent support and rate operands appropriate to the represented
   basis.

For the coefficient-autoembedding path specifically, raw and normalized
coefficient relations are primary.  A bounded source rendering is explanatory
evidence only.  Any receipt field currently named generically as `image MSE`
must be interpreted and eventually renamed as an error after its exact
source-owned synthesis functional.

# Two-time, two-support pulse-echo source (jiggling volumetric content)

## Purpose

A non-vacuous `R = 4, T = 2` source that validates the generalized chirplet
support interface with no bespoke document typing. The document declares its
axis records (with their delta-ts), its refinement schedule, and its causal
root spans; thereafter it is perfectly serializable, Morton-codable, and
autoencodable through sparse or bitcrushed truncated supports. No code path
may branch on what the scene "is". The scene being an amongus-like volume is
a source-identity coordinate for reproducibility and presentation only —
never model metadata, never a document type.

## Scene content

Content is a static reflectivity field `rho(z, y, x) in [0, 1]` produced by a
declared generator module (`data/amongus_volumes/*.py`, independently authored
volumetric extrusions of bench SVG solutions). The generator is selected by
source configuration as an opaque source identity; the shared pipeline sees
only samples.

Motion is a periodic shear applied per pulse (slow time `p`):

```text
x' = x + s_x * sin(2*pi * p / P_x) * (y - y_pivot)
y' = y + s_y * |sin(2*pi * p / P_y)|            # bounce
z' = z + s_z * sin(2*pi * p / P_z) * (y - y_pivot)
```

Shear/bounce amplitudes, periods, and pivot are source sampling operands. The
volume literally bounces up-down, side-to-side, and front-to-back; the induced
per-voxel radial velocities and accelerations are what make the slow-time
axis spectrally non-trivial (Doppler lines and slow-time chirps), so the
two temporal axes carry genuinely different physics.

## Sensor and axes

A planar pulsed phased array observes the volume: E x A elements, LFM pulse
with declared slope, fast-time sampling of the demodulated receive window.

| ordinal | axis        | kind     | spacing operand    |
|---------|-------------|----------|--------------------|
| 0       | slow time p | temporal | pulse interval PRI |
| 1       | fast time τ | temporal | 1 / f_s            |
| 2       | elevation u | spatial  | element pitch d_y  |
| 3       | azimuth v   | spatial  | element pitch d_x  |

`R = 4`, `T = 2`. Codomain width `2C` carries interleaved real/imaginary
receive lanes, so quadrature neither becomes a support axis nor doubles the
attention sequence. The two temporal axes are
irreducible to one: the receive window is shorter than the PRI (dead time —
no reshape recovers a single time axis), their declared spacings differ by
orders of magnitude, and their conjugate variables (range vs Doppler) are
distinct physical measurements.

## Coefficient support

The document's coefficient support is the 4-D finite product chirplet family
(`src/data/finite_product_chirplet.py`) with block extents
`(B_p, B_tau, B_u, B_v)` and per-axis chirp rates:

- fast time: the transmit LFM slope (dechirp / matched filter);
- slow time: 0 or a declared acceleration hypothesis (slow-time chirp);
- spatial axes: 0 (block DFT = beamspace).

This is range–Doppler–beam processing expressed as one product chirplet
basis. Range migration (the `tau * p` cross term) is bounded sub-cell by the
choice of `B_p * PRI`; the residual lives in coefficient values or, when
literally constant per span, as a declared gauge operand — never a new axis.

## Causality and refinement

Root spans tile both temporal axes as explicitly buffered `2 x 2` products of
analysis blocks: two slow-time blocks crossed with two fast-time blocks.
Temporal precedence keys are the ragged pairs of exclusive source-sample
availability endpoints for those buffered products; lexicographic order equals
the source-declared acquisition order because the receive window does not
exceed the PRI. Within a root, each coefficient retains the two local temporal
block coordinates, so neither temporal axis disappears from Morton ancestry.
This is the first source exercising key length 2.

Within a span, `dyadic_product_schedule(extents, temporal_axis_count=2)`
gives synchronized MSB-first stages (16-ary while all four axes hold digits).
Stage-major + generalized-Morton-prefix serialization plus the ordinary
lower-triangular mask is the entire causal story; eps-ZTC target construction
and subtree skipping operate on the 4-D present-edge forest exactly as for
every other source. Because moving compact scatterers concentrate energy in
few range–Doppler–beam cells, rejected coarse prefixes remove large descendant
intervals across both temporal and both spatial digit ladders — this source
is the showcase for that claim.

## Validation semantics

Primary error remains in the emitted coefficient basis per
`docs/representation-ontology-and-metric-authority.md`. The named secondary
presentation for this source renders, per evaluation checkpoint:

- reconstructed range–Doppler–beam magnitude fields, and
- a slow-time animation of the reconstructed spatial support (maximum
  intensity projection or convex hull of the retained support) so the
  semantic check is legible: after autoencoding through sparse or bitcrushed
  truncated supports, does the reconstruction still show the amongus-like
  object bouncing with the declared periods?

The pass condition for the interface (as opposed to the model) is:

1. lowering, serialization, Morton coding, masking, eps-ZTC, and
   embedding/unembedding run unmodified on `R = 4, T = 2` documents;
2. no source-kind or modality value appears anywhere in the document;
3. truncating support (rate sweeps, bitcrush) degrades reconstruction
   smoothly with no information leakage across the causal order — a later
   burst may not sharpen an earlier one, and a rejected prefix's descendants
   are absent from read, transfer, sequence, and attention.

# Coefficient normalization for the reconstruction likelihood

## What was wrong

The finite-scalar likelihood companded every band through a fixed ladder of
constants:

```json
"companding_scales": [32.0, 8.0, 2.0, 1.0]
```

Measured against the dragon source, the coefficients those constants serve
look like this (16 documents, orthonormal Haar, three levels):

| band | unconditional RMS | max abs | share of total energy |
| ---- | ----------------- | ------- | --------------------- |
| 0    | 4.40177           | 7.934   | 99.1%                 |
| 1    | 0.16682           | 3.416   | 0.55%                 |
| 2    | 0.05988           | 1.876   | 0.27%                 |
| 3    | 0.02254           | 0.946   | 0.14%                 |

The ladder is roughly an order of magnitude larger than the band it companded
at every position, and its geometric spacing of four does not match the
measured spacing of the data, which falls by sixty from band zero to band one
and then by under three per level. The consequence is a bin-resolution
mismatch: with 257 levels one bin spans `1/128` in `tanh` units, so band three
at scale one occupied roughly three bins of the 257 available. Predicting a
bin correctly in that regime is nearly free and nearly worthless, which is
what a 10-minute probe run showed — band three's likelihood fell from 12.71
to 0.42 while the reconstruction it was supposed to serve improved by 0.78%
across a 23x token budget increase.

## Why better constants were not the fix

The normalizer that band magnitude actually requires varies from image to
image. Across eight dragon views:

| band | smallest input scale | largest | spread |
| ---- | -------------------- | ------- | ------ |
| 0    | 0.2000               | 0.3035  | 1.52x  |
| 1    | 5.5924               | 10.4154 | 1.86x  |
| 2    | 15.8608              | 27.0174 | 1.70x  |
| 3    | 43.6659              | 69.1620 | 1.58x  |

A single constant is wrong by most of a factor on any individual image even
after its ladder has been corrected. The quantity is a property of the image,
not of the corpus, so it has to be measured per document.

## What replaces it

`src/data/scale_preconditioning.py` measures each document's per-band root
mean square over valid coefficients and derives the companding scale from it.
The derivation introduces no constant of its own. The likelihood already
declares its family — a discrete Laplace over `levels` bins with scale
`temperature` — and requiring the companded coefficients to carry that
family's mean absolute deviation closes the system:

    E|tanh(x / s)| = temperature / half_range

The relation is applied where `tanh` is approximately linear, so the resulting
scale is a mild upper bound rather than an exact solution; the compressor's
curvature makes the realized deviation slightly smaller than requested.

Selection is by configuration:

```json
"loss": { "measured_companding": true }
```

With the flag unset the declared ladder is used unchanged, so no existing
experiment moves.

## What this does not address

Whitening equalizes the units a band is measured in. It does not change how
much weight a band receives once measured. The per-band loss remains a per-row
mean and the bands remain flat-averaged, so a coefficient in the 64-row
approximation band still carries sixteen times the weight of one in the
1024-row detail band. That is a separate decision from normalization and is
deliberately not bundled with it.

The significance split of band energy into live and floor parts was measured
and dropped from this path. At the epsilon thresholds in use the floor holds
about 0.02% of band energy, so the split was energetically trivial and the
preconditioning reduced in practice to whitening alone. Whether a more
aggressive threshold makes that split informative is a rate question, and it
cannot be answered before whitening alone has been shown to move the
reconstruction.

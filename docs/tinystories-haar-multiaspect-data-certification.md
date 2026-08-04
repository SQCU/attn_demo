# TinyStories Haar/Morton data certification

This certification asks whether the text task is recoverable from the exact
coefficient documents supplied by the data module before any DNN is involved.
It runs no encoder, decoder, optimizer, or learned sparsity policy. The
authoritative spectral-autoencoding data module loads each ragged Haar
document, exact scale-major/Morton-minor coefficient prefixes are inverted at
the export boundary, and OCR is compared with the text that was actually
rendered into that document.

The source is defined by
`configs/tinystories_haar_legible_multiaspect_build.json`. It contains 25
documents, five at each `(height, width)` shape:

* `(256, 1024)`
* `(384, 768)`
* `(512, 512)`
* `(768, 384)`
* `(1024, 256)`

These are width-to-height aspect ratios from 4:1 through 1:4 at approximately
equal sample area. Font family, font size, line spacing, margins, foreground,
and background are sampled from configuration. The offline corpus builder
renders the longest word-boundary prefix that fits at the selected native
glyph size and persists that exact rendered string and its render parameters
beside the FP16 Haar coefficients. The training configuration is
`configs/sit_continuous_tinystories_legible_multiaspect_haar_morton_chunks_704.json`.

## Result

All 25 full coefficient documents are independently OCR-legible. Source-BPE
recovery has minimum 0.961, median 1.000, and maximum 1.000. The previous
fixed 960-by-320 staging archive had only 9 of 25 pages above 0.5 recovery and
is therefore not a valid text-semantics source for the mixed training study.

The exact arbitrary-prefix crossings are:

| source-BPE recovery | minimum rows | median rows | maximum rows |
|---:|---:|---:|---:|
| 0.50 | 6 | 8 | 13 |
| 0.90 | 9 | 20 | 28 |

At completed Haar-scale boundaries, 23 of 25 documents first cross 0.50 at
depth 3 and two cross at depth 4. One document first crosses 0.90 at depth 3;
the other 24 cross at depth 4. Therefore depth 4 is the strict minimum
completed scale that makes every document recoverable at both thresholds.
The native depth-5 frame is not required to clear 0.90 on this deliberately
legible source.

The configured VBR capacities behave as follows:

| requested rows | effective rows | minimum recovery | median recovery | mean recovery |
|---:|---:|---:|---:|---:|
| 8 | 8 | 0.059 | 0.658 | 0.523 |
| 16 | 16 | 0.660 | 0.842 | 0.828 |
| 32 | 32 | 0.950 | 1.000 | 0.992 |
| 64 | 64 | 0.961 | 1.000 | 0.993 |
| 192 | 152--174 | 0.961 | 1.000 | 0.993 |
| 704 | 152--174 | 0.961 | 1.000 | 0.993 |

Thus 16 is the first configured rate at which every source clears 0.50, and
32 is the first at which every source clears 0.90. Requests 192 and 704 clamp
to each document's ragged length; they are not distinct effective text rates.

This establishes that the current text regression is not an unavoidable
consequence of the Haar basis, Morton serialization, aspect ratio, or the
configured 32-row and larger VBR tasks. It also defines a hard data gate: a
training or evaluation mixture must not claim text reconstruction from a
source whose exact full coefficient document fails the configured source-BPE
recovery threshold.

## Evidence

The executable configuration is
`configs/tinystories_haar_multiaspect_data_certification.json`, and the
coefficient-only evaluator is `tools/certify_text_coefficient_data.py`.
Gitignored evidence is stored in
`figures/data_evidence/tinystories_haar_multiaspect_data_certification`:

* `report.json` contains every exact full-document, scale-boundary, requested
  rate, and refined threshold crossing.
* `view_00_scale_and_rate.png` through `view_04_scale_and_rate.png` provide one
  native-reference/scale-prefix/rate-prefix sheet for every aspect ratio.

The figures label both requested and effective row counts. They show the
actual reconstruction produced by the serialized coefficients and contain no
network output.

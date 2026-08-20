# Span-frame packaged autoembed receipt, 2026-08-20

Bridge from the span-frame grammar to model consumption:
`src/data/span_frame_model_packets.py` flattens a span pack into the
counted flat-carrier shape the autoencoder convention consumes
(per-table-class row tensors, aligned int64 document/frame/scale/ordinal
operands, per-class frame offsets, stacked metadata words; approximation
bands carry the FORCED scale sentinel -1).  Producing script:
`tools/run_span_frame_packaged_autoembed.py`; evidence and videos under
`figures/training_evidence/span_frame_packaged_autoembed/`.

## Throughput discipline

Measured per frame-document (one video frame or one audio root span; 75
per pass; 3 timed passes; CPU float64), against the MEASURED production
bar of 3.53 ms per image full training step
(`docs/humansand_four_over_six_training_receipt_20260816.md`):

| stage | ms/frame-doc | frame-docs/s | fraction of bar |
| --- | ---: | ---: | ---: |
| source render | 1.317 | 759 | 0.373 |
| span production | 0.914 | 1,094 | 0.259 |
| compose + pack | 0.002 | 513,162 | 0.0006 |
| route tables | 0.024 | 42,291 | 0.0067 |
| packetize | 0.061 | 16,521 | 0.0171 |
| sandwich forward | 0.044 | 22,639 | 0.0125 |
| reassemble | 0.007 | 142,506 | 0.0020 |
| export | 1.160 | 862 | 0.328 |
| **new packaging total** | **0.093** | **10,736** | **0.026** |

The four genuinely new stages between producers and model total 0.093
ms per frame-document: 10.7k frame-documents/s on one CPU, five times
the 2k/s requirement and 2.6 percent of the production per-image model
budget.  No recurrent or quadratic data-processing feature entered the
path; every stage is bounded host loops per span-frame over vectorized
tensor views.  Source render and export, the transform-owning stages,
each stay under the bar even in CPU float64 and correspond to the
already-optimized production analysis paths.

## Packaged uninitialized autoencoder

Identity payloads pushed through the complete
packetize/reassemble/export path reproduce the sources at max-abs
3.33e-15: the model-facing packaging is lossless.  With seed-0
energy-preserving random embed/unembed projections per table class
(latent width 512), the rotating-shearing checkerboard autoencodes to
covarying nonsense exactly in the manner of the earlier quiescent
exercise, now through the full grammar-and-packets path:
`packaged_autoembed.mp4` beside `gt_ztc.mp4`, both streamed from
coefficients into x264 with no frame stack.

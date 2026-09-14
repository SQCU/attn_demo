# Log-support objective regression, 2026-09-14

> "it is very likely that some pedantic implementatino detail was misimplemented at some point in the haar-and-wavelet-single-encoding-strategy-megaport and we will have to find it in the data fwlo by source review..."
>
> — User, 2026-09-14

The confirmed defect is an unbounded squared log-support training penalty.
`complete_task_basis_documents_from_row_energy` represents zero support as
`log(dtype.tiny)`. The intrinsic header and shallow/deep estimator objectives
then squared their residual against that machine-limit coordinate. On the
retained sixteen-document text evaluation population, 84.91% of the intrinsic
edge targets equal -87.33655. Their target mean square is 6477.25.

The actual production training cover was differentiated separately by objective
on the same final checkpoint, without an optimizer update. All three arms use
the same prepared documents and production trainer; zero weights isolate the
named objective. This is a gradient diagnostic on evaluation documents, not a
new training batch policy or a learned reconstruction result. Diagnostic
parameter gradients accumulate in model dtype, unlike the production trainer's
FP32 buckets, so the values are numerical estimates of the objective balance.

| Quantity | Before | After |
| --- | ---: | ---: |
| Coefficient objective per document | 2.39253044 | 2.39253092 |
| Epsilon objective per document | 11065.0703 | 141.1953 |
| Metadata objective per document | 6463.7129 | 79.1501 |
| Coefficient gradient, encoder backbone L2 | 17.7575 | 17.7575 |
| Epsilon gradient, encoder backbone L2 | 2380.9506 | 12.889 |
| Epsilon gradient, coarsest embedding L2 | 29996.0425 | 349.063 |
| Epsilon gradient, refined embedding L2 | 54889.1304 | 653.561 |

The estimator formerly dominated the coefficient objective by 134x in the
shared encoder backbone and 434–579x in its coefficient projections. Gradient
clipping acts on the combined optimizer gradient; it cannot repair that relative
direction. The unit-Huber residual now bounds each log-field derivative. All
header and estimator log-field callers use `epsilon_ztc_log_field_error` once.
The log targets, complete-row identities, population preconditioning, model
embedding/unembedding, and coefficient reconstruction objective are unchanged.
Raw before/after training losses are not the same metric and must not be plotted
as a continuous improvement curve.

Historical source evidence:

- `765e375008db33c0e9746afa1f02d988d766260e` replaced the old coefficient codec
  and trainer with literal task-basis SiT on August 24.
- `e51ff1cc:src/dnn/modules/epsilon_ztc_estimator.py` already squared both exact
  log-field residuals in its August 27 joint-training implementation. Later
  consolidation retained the formula while factoring and streaming it.
- `765e3750^:docs/continuous_sit_scale_balancing_20260801.md` records an earlier
  normalization-induced collapse and recovery through controlled derivatives.
  Its later fine-1024 ten-minute result reports spatial correlation 0.92784.
  `7d04e223:codec/sit_continuous_experiment.py` retains the earlier Charbonnier
  coefficient reconstruction path. The current fix recovers bounded residual
  influence; unit Huber is not a verbatim restoration of that older objective.
- The earlier text prefix recoverability report at `7776acd3` is a codec
  roundtrip/OCR result, not proof of a trained network recovering text.

Evidence:

- [Before gradients](../runs/text_ocr_backbone_10min_r2_20260913/objective_gradients_before.json), executed source `bfc0bbe7`.
- [After gradients](../runs/text_ocr_backbone_10min_r2_20260913/objective_gradients_after.json), executed source `c3b69f74`.
- [Normal versus erased coefficient intervention](../runs/text_ocr_backbone_10min_r2_20260913/conditioning.json), executed source `dba3d9f0`.
- [Cross-document rendered variation](2026-09-14-ocr-cross-document-response.json).

The earlier output pages are near-collapsed, not bit-identical. Distinct inputs
reach the shared embedding and latent projection; this rules out total input
erasure, but not loss-induced loss of useful conditioning. Source review found
no confirmed wrong row join or Haar inverse in the single-source OCR path.
The hard-coded four-column Haar kernel stride is reached through source-local
layouts in this evaluator and has not been established as a live mixed-source
failure. It is not claimed as the explanation or changed speculatively.

The matched corrected ten-minute run is `text_ocr_backbone_10min_r3_20260914`,
executed from `4417a079b70fa1a3479b64b5f9188d468f6e37a8` on the same H200.
It retains the same model initialization, readable input identities, source,
physical/optimizer batches (320/640), and 600-second budget.

| Checkpoint | Model-state seconds | Updates / documents | Coefficient MSE | OCR normalized edit distance | Exact strings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 0 | 0 / 0 | 0.5656968893 | 1.0 | 0 / 8 |
| In budget | 519.7963 | 2 / 1280 | 0.4070120179 | 1.0 | 0 / 8 |
| Outside budget | 791.2331 | 3 / 1920 | 0.3186919166 | 1.0 | 0 / 8 |

All output OCR strings remain empty. In-budget MSE is essentially the same as
the earlier 0.4062677090. After the third, out-of-budget update, MSE is 14.49%
lower than the earlier 0.3727067994. That later improvement cannot be credited
to the strict ten-minute score. Update-completion telemetry reports 264.9288,
527.1975, and 791.2309 seconds; the last update rate is 2.42394 documents/s.
The checkpoint timestamp precedes its publication cost; the in-budget update
also completed before the 600-second deadline.

[Retained OCR trajectory](../figures/training_evidence/text_ocr_backbone_10min_r3_20260914/ocr_summary/ocr_wallclock.json)
and [in-budget output pages](../figures/training_evidence/text_ocr_backbone_10min_r3_20260914/ocr_summary/ocr_pages.png)
show that the repeated colored-grid failure persists. This corrects one measured
training pathology; it does not establish recovered text, recovered historical
throughput, or four-source acceptance. No additional source row-routing or
Haar inverse defect was confirmed in this review. The remaining reconstruction
failure must not be described as fixed.

All 116 manifested artifacts from this run, including its three checkpoints,
are retained and SHA-256 verified in the main worktree. Across the three OCR
runs, all 348 manifest entries match. Temporary runtime checkouts and local
transfer scratch were removed after verification; the independent dataset
service and unrelated VLLM process remain. See
[artifact verification](2026-09-14-ocr-artifact-verification.json) and
[runtime cleanup](2026-09-14-ocr-runtime-cleanup.json).

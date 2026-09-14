# Shared coefficient patches and exact Morton ordering context

## Correction and implementation

> "there is no specification which ever asked for 'single coefficient per projection' inputs. use a standard config which is similar to the jpeg 8x8 dct or whatever (8 coefficients per patch) as an a priori configuration."
>
> — User, 2026-09-14

The previous review incorrectly treated an assistant-authored single-row
interpretation as authority against this correction. `AGENTS.md`, `MEMORY.md`
and the executable reduction now retain the correction explicitly.

`configs/sit_continuous_model_default.json` declares
`coefficients_per_patch: 8`. Every source uses the shared
`src/data/coefficient_patches.py` implementation through `src/data/header.py`.
This changes neural packing, not the source analysis functional: Haar remains
Haar, and chirplet sources retain their declared analysis/synthesis.

The production dataflow is:

```text
source coefficient rows with complete Morton ordinals
  -> per-coefficient population c_in
  -> cell-major patch packing
  -> live K*C-to-H projection -> encoder -> decoder
  -> live H-to-K*C projection
  -> inverse patch packing into the same source rows
  -> normalized coefficient loss / c_out followed by source synthesis
```

Patch membership uses complete-order blocks of eight locations and stops at
document, root and refinement-stage boundaries. Slot is the complete ordinal
modulo eight; sparse selection retains vacant slots. A scalar's patch lane is
`slot * document_channel_count + channel`. It never uses the batch's maximum
channel width as semantic stride. RGB therefore uses a 24-lane patch vector.
Channels do not multiply attention length.

`CoefficientPatchProjection` operates on the live parameter rectangle. It
neither pads each RGB coefficient to 512 values nor computes 512 decoder output
lanes only to discard most of them. H remains the shared parameter capacity.
Encoder continuations reuse prepared membership and gather only their required
coefficient values, counts and population keys. They do not rebuild patch groups
or gather unused source addresses for each span.

Standalone autoembedding packs the same coefficient slots and composes the
actual production embedding/unembedding parameters through its existing fused
affine kernel. Source selection, coefficient identity, losses and synthesis
retain individual coefficient rows.

## What metadata was present, and what was missing

The earlier prefix audit established only that three token streams reached the
backbones. It was insufficient to establish that the required ordering
correspondence reached them.

Axis extents and the ordered mixed-radix refinement events were already in the
geometry prefix. The exact selected complete-row correspondence remained in
runtime routing; the learned graph RVQ did not supply an exact substitute.

The geometry prefix now additionally carries:

- Generalized Morton ordering version 1, referring to temporal key, refinement
  stage, stable root ordinal, Morton prefix and explicit remaining coordinates.
  Existing axis/event records supply the actual dimension-generic digit schedule.
- The configured patch size and packing version.
- Exact selected complete-ordinal intervals, decoded by
  `basis_geometry_selected_row_positions`.

Interval payload version 2 packs seven `(start, count)` pairs per 16-column
descriptor, with an explicit live-pair count. Integer RVQ residual framing
preserves these records exactly. Full encoder and decoder attention receive
them as literal prefix tokens. Expanded root/path/CSR tables are not duplicated
row-for-row into context.

The first interval encoding used one descriptor per pair. Sparse evaluation
exposed a 9,171-row dependency charge exceeding the existing 8,192-row physical
capacity. Packing multiple pairs per descriptor fixed this without increasing
that capacity. The failed invocation and subsequent successful evaluations are
retained.

The epsilon estimator retains its separate censored, edge-addressed stream.
Its available coefficient contributions use their actual production patch
matrix slots; aggregating future members into a key would leak censored input.
It receives the ordering declaration without the selected-interval labels.
This work does not reduce that internal stream to one key per eight coefficients.

## Executed evidence

Production source revision `5bb87f81` was evaluated on nkcut2/H200. Revision
`12738e10` adds the standalone-affine measurement to the same diagnostic;
production source is unchanged between those revisions. Main retains the
equivalent implementation beginning at `a5c7b506`, with the prepared-membership
correction in `23406430`.

The existing trainer created an initialization checkpoint with zero optimizer
updates. The training-series wrapper then correctly lacked a middle checkpoint;
subsequent measurements used the direct production evaluator. This is an
initialization/dataflow evaluation, not a ten-minute training result.

Sixteen real TinyStories documents were acquired through the existing dataset
service. No synthetic test fixtures or test files were introduced.

| Measure | Full budget 4096 | Sparse budget 512 |
|---|---:|---:|
| Selected coefficient rows | 56,320 | 8,187 |
| Encoder body patches | 11,440 | 7,049 |
| Packing/unpacking squared error | 0 | 0 |
| Selected ordinal distance after metadata decoding | 0 | 0 |
| Selected document-ID distance after metadata decoding | 0 | 0 |

The full body uses 4.92 times fewer attention tokens. Sparse occupancy and
root/stage boundaries explain why actual occupancy is below eight. This is a
token-count result, not an end-to-end speedup measurement.

Normal and coefficient-erased forward evaluations completed at both budgets.
Untrained full-budget coefficient MSE had mean **0.8568601905**, variance
**0.0013149792**; erasing coefficient inputs changed these to **0.8511202823**
and **0.0012650930**. Sparse means were **0.8652628946** and **0.8576201472**,
with variances **0.0012042151** and **0.0011517267**, respectively.
These establish input dependence, not useful reconstruction or OCR recovery.
Per-document values, histogram figures and source/decoded/difference images
are retained in the evaluator artifacts.

The production coefficient objective completed backward with finite nonzero
gradients in both patch embeddings, both unembeddings and the encoder backbone.
Encoder-backbone gradient L2 was **7.6733536615** for the coefficient objective.
The epsilon objective also completed backward, with backbone gradient L2
**42.0033046195**. Its continuing influence is material; this report does not
claim the earlier training-collapse problem is fully resolved.

The shared standalone affine path executed at both budgets. Its raw aggregate
normalized reconstruction errors are retained in the diagnostic artifacts.
They measure the learned affines at initialization, separately from reversible
packing, and are not presented as trained quality evidence.

Poly/ML executed the revised SML reduction successfully. Before doing so, it
exposed pre-existing reserved-word bindings (`signature`, `local`), incorrectly
scoped nested cases in the Morton comparator, and an untyped flexible record.
Those defects were corrected. Three pre-existing partial-pattern warnings for
valid-domain rank/population relations remain. These were SML defects; they
are not evidence that Python's Morton comparator had the same defect.

## Retention and limits

All **509** runtime artifact files, including both actual initialization-series
checkpoints, were copied locally and verified against remote SHA-256 digests.
The receipt is `reports/2026-09-14-patch-artifact-verification.json`.
Primary evidence is under
`figures/training_evidence/text_patch_correspondence_20260914/`, including
`final-conditioning.json`, `final-sparse-conditioning.json`,
`final-gradients.json`, `affine-conditioning.json` and
`affine-sparse-conditioning.json`. Logs and checkpoints are under the matching
`runs/` directory.

No new trained OCR recovery, training bandwidth, or four-source joint acceptance
is claimed. The patch and ordering corrections are implemented and exercised;
their effect on learned reconstruction quality still requires a training run.

The isolated runtime checkout, its environment, the temporary Poly/ML directory
and the local authoring worktree were removed after verification and evidence
commit `6a69a47e`. The committed source branch remains available. Cleanup is
recorded in `reports/2026-09-14-patch-runtime-cleanup.json`.

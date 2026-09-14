# Removed execution work and binary dataset transport

The five findings in `2026-09-13-remaining-execution-pathologies.md` now have shared-owner fixes. Further investigation removed dense head-mask incidence, an identity gather in owner expansion, and the dataset protocol's per-range JSON/control overhead. Real audio delivery also exposed and repaired source/manifest extra-field rejections.

## Implementation

- `625e949b`: flex attention no longer eagerly prepares the native backend's host-driven CSR; continuation uses the block-rounded live state extent; physical capacity determines shared backbone covers independently of query tile size; the estimator projects Q/K/V once per cover and tiles queries internally. Schedules retain compact intervals and expand only the executing cover.
- `4d5543a8`: learned-PDF inference acquires coefficient values for each exact dependency cover instead of retaining a complete C-lane packet. Complete topology, scalar support energy, and the complete PDF remain. Head masks publish conservative bands with the exact element predicate instead of a dense query-by-key-block incidence matrix.
- `13036e3f` and the int64 followup in `f9cd3f28`: the shared owner-index operation returns repeat-interleave indices directly, removing an identity array and its gather. Binary dataset requests batch ranges across bounded workers. Fixed-width control records replace JSON lines; raw payload goes from server `sendfile` into consumer tensor memory through `recv_into`, without an intermediate payload serialization or payload-sized Python byte buffer. Old singular range implementations were deleted.
- `de646a63`, `da37dcf9`: the audio loader consumes its fields from the intact source and immutable manifest, including manifests retaining corpus totals and source provenance.

The previous service already used raw payloads and `sendfile`. The newly removed cost is control serialization, unbuffered line parsing, and one connection per range. This is direct-buffer transport, not a claim of GPU-direct networking or zero physical copies across the entire pipeline. Immutable JSON manifests remain configuration/data descriptions, not the payload wire format.

## Executed evidence

| Workload | Before | After | Interpretation |
|---|---:|---:|---|
| Small Dragon learned evaluation, summed flex-attention kernel time | 18.345 s | 0.062913 s | About 292× less attention kernel time; not end-to-end speedup |
| Original text, mean documents/s, updates 6–24 | 395.37 | 851.20 | 2.15×, same source/model/batch |
| Original text, mean documents/s, updates 35–48 | 472.42 | 907.60 | 1.92× at a later matching interval |
| Audio real loader, four concurrent consumers | No matched old-protocol capture | 26.88 MB / 77.5 ms | 346.7 MB/s including CUDA delivery; zero retries |

The original text run completed 170 updates and 108,800 documents in 120.117 seconds, versus 57 updates in the preceding 120-second run. Cold start differs, so the update-count ratio is not reported as steady-state acceleration. Binary transport and the owner helper changed together; their individual contributions are not experimentally isolated.

The text initial checkpoint comparison has 32 byte-identical rendered PNGs, exact histogram columns, and maximum document coefficient-MSE difference 3.1308289294429414e-14. Small Dragon initial coefficient error agrees within approximately 1e-15. The full-size Dragon run also completed all three learned-PDF checkpoint evaluations using the original 16,384–65,536 coefficient geometry, capacity 65,536, and learned budget 4,096. This establishes successful execution, not a full-size speed ratio against the earlier interrupted run.

All runs retain heterogeneous 320-document microbatches and 640-document optimizer batches. These are single-source diagnostics, not four-source joint acceptance. The H200 also hosts an unrelated workload, which was left running.

Source revisions: `dragon_continuation_20260913` executed `625e949b`; `dragon_streaming_20260913` executed `02007952`; `dragon_streaming_full_20260913` executed `13036e3f`; `text_continuation_20260913` executed `ae3bca75`; `text_binary_ranges_20260913` executed `f9cd3f28`; successful audio delivery executed `da37dcf9`. Every implementation was committed and pushed before execution. The two preceding audio loader failures are retained alongside successful audio evidence. No tests were added or run.

Actual checkpoints, telemetry, CUDA captures, evaluation relations, figures, controller receipts and manifests are retained under each `runs/<name>`, `runs/remote_experiments/<name>-*`, and `figures/training_evidence/<name>`. All 513 manifest entries across the five runs match local byte sizes and SHA-256 digests. Numerical comparisons and integrity results are in `2026-09-13-pathology-removal-evidence.json`; exported kernel/API summaries accompany this report. Audio results and its figure are in `runs/dataset_binary_v2_20260913/audio_delivery`.

## Deployment and remaining measured work

The binary service is running on nkcut2 at TCP 49860, multicast discovery 49850, using committed service revision `13036e3f` in `/home/bigboi/attn_demo-dataset-v2-20260913`. It serves five verified immutable datasets. Deployment details are retained in `runs/dataset_binary_v2_20260913/deployment.json`. Existing legacy servers remain untouched. Other machines have not been deployed in this task. The audio report's two endpoints are two addresses of this same server, not independent replica machines.

The final text GPU profile attributes 43.9% of kernel time to `_text_haar_row_tiles_kernel`, 17.9% to radix-sort onesweep, and 12.8% to an int64 vectorized gather. The preceding profile has nearly the same proportions. Its gather time per optimizer update is approximately 40.1 ms versus 40.0 ms afterward; the helper simplification did not remove the dominant remaining gather. Total capture times cannot be compared directly because the runs completed different update counts.

Those source-construction, ordering and gather operations are the next measured investigation points. The exact causal compiler still has a compact host dispatch boundary, and native attention's general CSR lowerer still exists for actual native consumers. This work does not establish the requested overall 1,000× baseline or eliminate every synchronization. It removes identified wasted work and demonstrates the gains above without changing task semantics.

After artifact integrity verification, the temporary training checkout `/home/bigboi/attn_demo-runtime-continuation-20260913` and task-specific temporary profile exports were removed. The independently installed binary service remains running as PID 514451; its environment points to the preserved base installation, not the removed training checkout.

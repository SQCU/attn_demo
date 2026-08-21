# EDM c_out dragon 10-minute ablation receipt, 2026-08-20

Named ablation per the architecture admission gate, user-directed: the
image-only sparse autoencoder trained 600 iso-wallclock seconds per arm
on one RTX 5090 (sm_120), batch 128, dragon-only data
(`configs/data/dragon_sparse_multilod_arms.json`), activation
recomputation on, HumanSand 4-over-6 recipe.  Reference:
`configs/sit_sparse_multilod_dragon_edm_cout_reference_10min.json`.
Ablation adds `model.sparse_multilod.coefficient_output_denormalization`:
the analytic EDM c_out — decoded coefficient rows divided by the
transmitted per-(document, scale) input scale at the decoder output, so
the network emits in the same normalized magnitude space it consumes
(c_in has always existed in the embedding kernel; the asymmetry is what
this ablation removes).  Loss targets and export remain raw.  Telemetry:
`runs/<name>/training.jsonl` on ws-1 clone `~/attn_demo-edm`.

## Final-tick comparison (600 s each, zero skipped updates both arms)

| metric | reference | EDM c_out |
| --- | ---: | ---: |
| images/second | 3,123.4 | 3,198.6 |
| applied optimizer updates | 14,368 | 14,384 |
| skipped update attempts | 0 | 0 |
| reconstruction objective | 0.06345 | 0.06648 |
| coefficient MSE scale 0/1/2 | .0819/.00330/.00078 | .0907/.00356/.00064 |
| epsilon/ZTC field objective | 6.672 | **4.340** |
| A target NLL | 2.372 | **0.580** |
| B target NLL | 3.416 | 3.659 |
| normalization log2 RMSE by scale | .173/.170/.161 | .161/.195/.166 |

## Readings

- No throughput regression: the c_out gather-divide is free; both arms
  run above 3.1k images/second, threefold over the 1k requirement, with
  iso-wallclock update parity within 0.11 percent.
- Raw-space reconstruction is near parity with a scale redistribution:
  the ablation improves the finest scale and concedes slightly at the
  coarsest, consistent with the output-side sigma changing effective
  per-scale gradient weights under a raw-space loss.
- The unanticipated effect is the field estimator: total field objective
  falls 35 percent and the A target NLL falls 76 percent under c_out.
  Stated as hypothesis, not conclusion: without c_out the unembedding
  must learn per-scale magnitude re-inflation and those gradients shape
  the shared trunk A reads; the analytic c_out removes that burden.
  This is the magnitude-control mechanism of EDM2 surfacing in the
  sibling head's proper NLL.  One seed, ten minutes: replication is
  required before any admission conversation.
- B target NLL concedes 7 percent; the net field objective still falls.

## Path repairs made en route (all pushed)

Current main's training path had gone unexercised: a triton
scalar-pointer/block-mask store in the deterministic text correction
reduction (`a85f36555`) and an int-dtype scatter mismatch in checkpoint
evaluation (`ebc1b10e`) both blocked startup and are fixed on main.

## Strict evaluation battery: blocked by a HEAD regression

The public-route checkpoint evaluation crashes on BOTH arms, including
the reference whose c_out path is inert, so the regression pre-exists
this change.  CUDA_LAUNCH_BLOCKING localization: the illegal memory
access fires during CUDA graph replay in
`publish_counted_epsilon_ztc_program`
(`src/dnn/modules/counted_epsilon_ztc_publication.py:327`), the
workspace-owned public-route publication graph — the same
grown-arena/stale-captured-pointer failure class as the August
HumanSand replay incident, and adjacent to the current arena-residency
commits ("Keep video execution arenas resident across demand counts",
"Bound live video slots by publication batch").  Periodic live
evaluations fail identically.  The strict
MSE/correlation/histogram/KL comparison is pending that repair;
training-side reference metrics above are complete, and both arms'
telemetry is mirrored to
`figures/training_evidence/edm_cout_ablation_ws1/` locally.

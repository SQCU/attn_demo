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

UPDATE: the battery is no longer blocked.  Empirical narrowing proved
the eval-only publication path good at 04aaf97d5 (2026-08-17) once the
scatter dtype fix is overlaid, and good WITH the c_out change
cherry-picked on top — so the c_out ablation is fully exonerated and
the replay crash arises strictly inside (04aaf97d5, HEAD], among the
video/AVC arena and kernel-profiling commits.  Both arms' strict
public-route evaluations were completed on that known-good overlay
(identical eval code for both), and an automated bisect is narrowing
the exact culprit.

## Strict public-route battery (8 draws, means across draws)

| metric (scale 4) | reference | EDM c_out |
| --- | ---: | ---: |
| mse | 0.1315 | 0.2265 |
| spatial correlation | 0.1654 | 0.1821 |
| color histogram W1 | 0.2675 | 0.3071 |
| color-support KL | 25.14 | 22.95 |

The pattern holds at every complete-content-scales level: structural
and distributional metrics favor c_out (spatial correlation +8 to +10
percent, color-support KL 3 to 9 percent better), while point metrics
favor the reference (MSE +72 percent, W1 +15 percent under c_out).
This is coherent with the training telemetry: the c_out arm's far
better field estimator selects better public routes (structure), while
its coarse-band raw values are noisier because normalized-space output
error at the coarsest scale is multiplied by the largest sigma
(values).  At ten minutes both arms remain in the early public-route
regime — evidence panels show near-dark reconstructions for both — so
neither direction is an admission argument; the receipt records a
mixed, mechanism-consistent result.  Comparison figure:
`figures/training_evidence/edm_cout_ablation_ws1/edm_vs_reference_scale4_views01.png`;
aggregated numbers in `strict_comparison.json` beside it.

The original blocked-state note follows for the record.  The
public-route checkpoint evaluation crashes at HEAD on BOTH arms,
including the reference whose c_out path is inert, so the regression
pre-exists this change.  CUDA_LAUNCH_BLOCKING localization: the illegal memory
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

## Ground-truth-route control: the collapse is transport, not values

Decoding the same final checkpoints with `--route-mode ground_truth`
(the dense-limit regime that all pre-campaign "blurry but correct"
renders lived in) restores the historical property at ten minutes of
training, in both arms:

| GT-route metric (deepest rate point) | reference | EDM c_out |
| --- | ---: | ---: |
| mse | 0.0216 | 0.0270 |
| spatial correlation | 0.9330 | 0.9321 |
| color histogram W1 | 0.1041 | 0.1188 |
| color-support KL | 10.50 | 10.12 |

Against public-route corr 0.17 and public coefficient MSE 6.6 versus
on-policy training MSE 0.08, the attribution is closed: the value
pathway, scale-program decode, latent transport, and the c_out change
are all healthy (GT-route corr 0.93 approximately equals the endorsed
dense 0.948); the entire public-render collapse lives in the
estimator-authored route/program transport chain, shared identically by
both arms.  Historical context: renders that "matched coarse geometry
and histograms a month ago" were dense/GT-support-regime renders; the
strict public regime was already collapsed in the 2026-08-11 campaign
(8-21 percent retention), the continuous-field program exists to repair
it, and public quality has been UNMEASURABLE since 2026-08-17 because
the evaluation instrument itself was broken (scatter dtype), then
crashing (expansion-path illegal access), across nine days of
transport-chain refactoring.  These arms are the first strict public
renders since, and they measure that regression rather than any
property of the EDM ablation.  Evidence:
`figures/training_evidence/edm_cout_ablation_ws1/gtroute_ref_vs_edm_view0.png`
and `final_gtroute_ground_truth/` under each arm's strict directory.

# HumanSand Four-Over-Six backend receipt — 2026-08-16

This is a matched backend comparison, not an absolute sparse-autoencoder
throughput receipt.  Both sides used the same compact-capacity performance
profile, so the relative HumanSand/BF16 result remains informative.  That
profile also allowed overflowing A/B publications to become optimizer inputs;
its absolute images/s values must not be cited as throughput for the complete
scientific task.

The matched batch-128 sparse-codec measurement used
`configs/sit_sparse_multilod_candidate_humansand_batch128_exact_dequant_recompute_30s.json`
on one SM120 accelerator. It preserves the same model, data, estimator,
activation-recomputation, and training-step geometry as the BF16 positive
control. Only the configured projection/expert numerical backend differs. The
shared semantic defect therefore does not explain the measured relative delta,
but it does invalidate the claim that either number executed the complete
coefficient transaction.

After two warm-up observations, the final pinned HumanSand run produced:

- median 1,049.5 images/s and mean 1,015.2 images/s over 48 observations;
- median 452.0 ms for the combined model/loss/backward phase;
- median 25.3 ms for the optimizer;
- median 2.84 ms source production, 4.84 ms staging, and 0.482 ms sparse
  coefficient resolution.

The matched BF16 receipt produced median 821.9 images/s and 594.3 ms for the
combined model/loss/backward phase. HumanSand therefore increased steady image
bandwidth by 27.7% and reduced that phase latency by 23.9%.

The repair responsible for this result is a dataflow correction, not a lane
count or model specialization:

1. Forward publishes the exact E2M1 codes, E4M3 scales, and FP32 amax consumed
   by the FP4 tensor-core projection.
2. Activation checkpointing retains block boundaries rather than every
   capacity-sized per-layer carrier.
3. Backward dequantizes those exact forward operands into one shared replay
   arena and computes BF16 input/weight gradients.
4. Grouped row terminals remain CUDA-resident; no PyTorch grouped-MM CPU-offset
   path or pageable transfer participates in graph capture.
5. Weight repacking is an optimizer epilogue and publishes only the orientation
   requested by the next forward.

The gradient-accumulator stream warning occurs while capturing the second
resident-slot graph, not on each replay. A shared capture-stream intervention
was tested and rejected because it caused illegal device access when the second
slot activated; the resident graphs therefore remain stream-isolated.

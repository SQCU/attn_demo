# Restored joint training: execution record

Source revision `864aa341` removes the clipped-prefix/word source overrides
and restores all seven existing corpus members to the shared joint source,
population, evaluation and presentation composition. These are four Haar
corpora and the audio, motion and pulse-echo members. The unchanged sampler
is uniform over members; this differs from a four-member uniform run.

The GPU observer previously waited two updates, warmed up for one and recorded
the fourth. The retained `text_iteration_device_trace_20260914` attempt only
completed two updates and therefore produced no GPU trace. The observer now
exposes its warmup and active-update counts and records the second update by
default. These boundaries observe actual optimizer transactions; they do not
add training updates.

The first restored joint attempt used runtime commit `7d6841bd`, the normal
320/640-document full-backbone trainer, and explicit zero observer warmup to
retain the first interval even if cold compilation exhausted the time budget.
It stopped before training during audio donor initialization. Its retained
trace and log under
`figures/training_evidence/joint_iteration_device_trace_20260914/`
measure initialization, not training bandwidth.

The H200 dataset service advertises donor digest `02d79583…`, while the
configuration requests `47f059ae…`. Commit `c1d1695e` records that exact donor
rebuild on ws-2. The matching immutable replica remains there at
`/home/user/dataset-replicas/ghost_in_the_shell_audio_opus_donor_v1-20260828-rebuild`.
The correction copies that artifact without changing its identity and adds
its H200 service endpoint at port 49861. No corpus is removed to bypass the
initialization failure.

Commit `cc1e56d6` deletes the encoder/decoder replay loop and its dependency
scheduler. Each ragged microbatch executes one encoder and one decoder under
one connected graph. Complete decoder patch positions directly receive the
selected encoder latents; the loss consumer backpropagates once through that
graph. The two independent workspaces now follow the actual sequence extents
and remain owned through backward, removing the old per-span duplicate
workspace allocation. This is not activation checkpointing.

Commit `867f1b2e` also deletes censored-estimator replay and the unused
`local_causal_cones.py` scheduler. Each physical microbatch now executes one
ordinary encoder, one decoder and one label-censored encoder pass. Both
estimator heads share the latter pass and retain their stop-gradient and loss
normalization rules. No successful training update or subsecond performance
is established by source inspection.
Runtime revision `e6da4a5e` executes the deletion on the restored seven-member
workload, with the exact `47f059ae…` donor now served on H200 port 49861. Its
outputs are retained separately under `after_replay_deletion/` so they do not
overwrite the failed initialization trace.

The `e6da4a5e` run remained in source planning for more than nine minutes before
any update completed. A live stack and ten-second py-spy sample are retained
in that same directory. Of 999 main-thread samples, 994 ended at
`tensor_product.py:28`, the blocking per-tensor `tensor.to(device=target)` call
under `compile_audio_frame`. This is a sampled hotspot observation, not a
measurement of transformer execution or a completed optimizer update.

Commit `5f4da61b` replaces individual leaf transfers with one packed transfer
per source device/dtype and views reconstructing the original product. Tensor
identity sharing is retained. The following run uses the separate
`joint_iteration_no_replay_20260914` output mapping and CPU call profiling;
it does not record every initialization CUDA event. Runtime improvement and
complete-mixture reconstruction remain to be demonstrated.

The subsequent CPU-observed run still spent minutes constructing audio plans.
Its retained sample has 948/999 main-thread samples in reconstruction of views
from packed buffers. Coalescing transfers alone therefore does not establish
a fast source pipeline. The unprofiled `joint_iteration_compact_audio_20260914`
run also remained before its first update after four minutes.

Further source corrections remove work before transfer:

- `0c338799` replaces per-axis padding/concatenation with native ragged padding.
- `b68de07e` removes dense window-by-sample index and validity grids from the
  value-free audio plan. One source operation now constructs those operands
  only for requested acquisition windows or explicit synthesis.
- `ae0b2e2b` compiles each distinct window-coordinate pyramid once per support
  construction. Equal rate/pyramid patterns are made consecutive before
  affine-run compression, rather than constructing repeated per-epoch
  emissions whose intervening patterns prevent compression.

The last change reorders source storage while retaining every source window,
root epoch and coefficient coordinate. Shared causal ordering still determines
the neural sequence. A fixed random ordinal selection can consequently select
different coordinates; its uniform sampling law and full target are retained.
This is not an exact selected-input pairing with the former storage order.
The subsequent unprofiled run uses `joint_iteration_affine_audio_20260914`.
Runtime validation of the source compression and training remains outstanding.

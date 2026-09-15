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

The separate censored-estimator replay remains to be removed. No successful
training update or subsecond performance is established by source inspection.
Runtime revision `e6da4a5e` executes the deletion on the restored seven-member
workload, with the exact `47f059ae…` donor now served on H200 port 49861. Its
outputs are retained separately under `after_replay_deletion/` so they do not
overwrite the failed initialization trace.

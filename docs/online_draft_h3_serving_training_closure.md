# H3 online draft serving/training closure

This document is the implementation ledger for the 400,000-row H3 Gemma-4
campaign. It replaces the earlier collection of mutually exclusive deployment
ideas. The admitted system is one factorized architecture:

`Gemma4 target × Gemma4DSpark draft × native SM120 NVFP4 weights × BF16 activations/KV`

The rollout and training topology is `k=2` TP1 rollout processes on GPU 0 of
ws-1/ws-2 and `j=2` NCCL trainer ranks on GPU 1. The gateway routes requests by
randomized power-of-two choice with live waiting/KV/in-flight backpressure.
Prefill/decode disaggregation is not part of the output-bandwidth path: on this
two-host/two-GPU pod it removes a decoder and adds KV transfer to a decode-heavy
workload. Mooncake remains an independently measurable SLA/TTFT ablation.

## Materialized implementation

The serving/training implementation is published in
`Dash-Crystal/de-fault-transformer` through commit
`79f9f22b1b4d72c0c3a67fce07fc3d3145e031a7`.

- The external Gemma4DSpark architecture is selected independently from its
  numeric backend. The target remains the reference NVFP4 Gemma-4-12B model;
  the legitimate DeepSeek/Nazar DSpark checkpoint uses its dedicated Gemma4
  architecture rather than being reinterpreted as an MTP assistant.
- Every ordinary DSpark linear is factored through the shared native SM120
  Hsand NVFP4 projection bank. Mixed parameter groups support BF16, native
  NVFP4 rows, and sealed native NVFP4 residency. Sealed groups release their
  BF16 weights. Activations, output accumulation, and KV remain BF16.
- A request captures one immutable `root:version@precision-plan` adapter at
  admission. Fixed graph-resident slot buffers map context rows by scheduled
  token count and proposal rows by the seven-token DSpark block. The selected
  adapter applies to aux-hidden fusion, every attention/FFN projection, Markov
  bias, and the vocabulary head. Old slots remain pinned until their last
  request retires.
- Rollout servers retain exact target-support, proposal, acceptance, timing,
  policy, and precision identities. Policy-homogeneous shards and sampled real
  linear activations are copied to both trainer ranks through bounded
  asynchronous authenticated content-addressed transfer.
- Both trainers own the same BF16 master plus trainable group/head GLoRA bank.
  Gradients are weighted by live proposal tokens and all-reduced. The objective
  combines target-token NLL, target-support KL, differentiable expected
  acceptance length, global logit lattice KL, and one real-activation local
  quantized-function residual per step.
- Stable NVIDIA ModelOpt 0.45.0 PTQ runs online every eight optimizer steps
  after at least 32 activation artifacts. It measures group activation KL,
  relative output error, and row divergence; selects the least-sensitive rows
  under the configured parameter/KL budgets; and publishes a new immutable
  mixed-precision policy epoch.
- Adapter-only generations are copied into unused resident slots and activated
  for new requests without stopping inference. A precision-plan change is
  staged for a new CUDA-graph process epoch instead of mutating captured packed
  pointers.
- Trainer progress pauses at a staged precision epoch until rollout residency
  reports the new policy active at quorum. Publication quorum and activation
  quorum are separate measurements.

The reproducible deployment owner is published in
`Dash-Crystal/dc-inference-gateway` through commit `6be2128`.

- It pins the complete DFT revision, `dc-attention`, and
  `nvidia-modelopt==0.45.0`, installs them into each exact runtime environment,
  and carries the model/numeric/activation/KV formats independently.
- Its epoch controller removes one rollout replica from routing, waits for the
  real gateway in-flight count to reach zero, fsyncs the desired immutable
  manifest, restarts only that rollout process, checks authenticated residency
  for the exact active policy, and returns it to routing before advancing the
  next replica. Trainer processes remain live.
- Desired epochs are durable gateway state, so coordinator restart does not
  silently revert a rollout to the bootstrap policy.

## Remaining closure work

These items are not represented as completed evidence:

1. The online n-gram and naive SAGUARO shadow proposers must populate the
   existing comparison columns with target-verified accepted lengths and
   proposal time. Until then, regret metrics remain `null`; they must not be
   inferred from DSpark acceptance.
2. The published revisions must be staged on ws-1/ws-2 and exercised through
   the gateway bootstrap, multimodal proposal/verification, trainer fan-in,
   adapter update, ModelOpt epoch transition, and process-roll sequence.
3. The final bandwidth run must use a continuously replenished H3 population,
   raise global client concurrency until target output tokens/second stops
   increasing, and report aggregate tokens/second, tokens/second/GPU, accepted
   draft length, KV/wait/preemption, power, and durable effective rows. A
   one-wave or low-concurrency coordinate is not ceiling evidence.
4. The current ws-1 GPU processes are not owned by this campaign. They must not
   be killed or displaced without their owner releasing the devices. ws-2
   reachability and both trainer GPUs must be present before the literal
   two-host closure can run.

The closure is complete only when items 1–3 have durable end-to-end artifacts.
There is no alternate target-only, eager-mode, BF16-draft, TP2, or
prefill/decode fallback in this plan.

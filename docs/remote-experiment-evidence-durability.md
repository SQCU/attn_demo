# Remote experiment evidence durability

## External condition

An accelerator node may be deleted and restored from another image without any
repository-visible, scheduler-visible, or environment-visible warning. The only
assumption available to this project is that the producer may remain alive while
the run is active. Post-run access is not part of the execution contract; even a
ten-second interval after producer completion is already too late to begin
collection.

This is not a recoverable deployment warning. It determines what `complete`
means.

## Literal artifact mapping

Experiment configuration already owns the repository-relative destinations:

```text
runs/<experiment>/...
figures/training_evidence/<experiment>/...
```

The controller on the MacBook mirrors each remote path into that identical path
under `/Users/mdot/attn_demo`. Neither the node nor a leaf run configuration may
nominate another controller directory. A successful training workload retains:

```text
initial.pt
middle.pt
final.pt
training.jsonl
evaluation_series.json with status = complete
every JSON, PNG, MP4, and WAV named by the evaluation and trajectory relations
runs/remote_experiments/<experiment>-<invocation>/artifact_manifest.json
runs/remote_experiments/<experiment>-<invocation>/workload.log
remote_execution/retention_receipt.json
```

The configured presentation directory is populated during the run. Each newly
received newline-terminated telemetry prefix is rendered as the one bounded
`training_overview.png` and `training_telemetry_relation.json`. Those figures
plot device-produced loss, task metric, rate/policy, and data-transport receipts;
the Mac performs no substitute task evaluation. Full checkpoint evaluation then
publishes the representative coefficient-native reconstructions, secondary
synthesis interpretations, rate-quality figures, and initial/middle/final metric
relations into the same mapping.

Thus a day on which training produced metric receipts is also a day on which
figures from that training are present on the MacBook. Without that local
mapping, the computation is unreceipted and no experimental claim may cite it.

## One workload and two clocks

`tools/run_sit_task_basis_experiment.py` composes the existing production
trainer and production initial/middle/final evaluator into one workload. It does
not define another trainer, model, loader, metric, or presentation policy. The
remote workload stays active through evaluation and evidence materialization.
`tools/run_sit_task_basis_autoembedding_experiment.py` is the separate
production-autoembedding workload under the same controller and retention
barrier; it does not insert that policy into the ordinary backbone workload or
turn its checkpoints into autoencoder evidence.

Training time remains the configured optimizer wallclock. Artifact transport,
figure rendering, checkpoint evaluation, and the terminal receipt barrier are
outside that optimizer wallclock and may not be subtracted from it or used to
make a shorter run appear matched.

## Publication protocol

`tools/remote_experiment.py run` is the controller entry point. It admits only a
clean local revision and the identical clean revision on the verified remote
machine. It derives retained roots from the fully merged experiment
configuration and never accepts controller destinations from that configuration.
The invocation digest binds the committed revision, canonical merged
configuration, workload command, selected visible CUDA device, and retained
roots. Its prefix is part of the remote job identity; conflicting nonempty local
or remote output mappings are refused, not deleted or reinterpreted.

The controller is invoked on the MacBook; deployment operands remain outside
the experiment configuration:

```text
uv run --extra viz python tools/remote_experiment.py run <experiment-config> \
  --island <logical-machine> \
  --transport <reachable-address> \
  --expected-machine-id <machine-id> \
  --remote-project-directory <remote-attn-demo-checkout> \
  --cuda-visible-device 0
```

The trainer, complete-series evaluator, and their composition refuse execution
at their public function boundaries without the controller-issued retention
contract. The contract binds the invocation digest, source revision, remote job
directory, and live-receipt lease; setting an arbitrary environment string is
not an invocation.

The detached remote producer itself starts through `uv run --frozen python`,
not the workstation's system `python3`. The producer imports the evidence
closure before it launches the separately frozen workload, so both layers must
resolve the committed project environment. A missing system-wide `torch`
installation is not a license to bypass the producer or invoke the trainer
directly.

During `running`, the controller repeatedly performs these reductions:

```text
remote runs mapping
  -> atomic per-file MacBook publication at the identical runs mapping

remote figures mapping
  -> atomic per-file MacBook publication at the identical figures mapping

largest newline-terminated training telemetry prefix
  -> MacBook training_overview.png
  -> MacBook training_telemetry_relation.json
```

Each successful synchronization keeps a short remote lease alive. The
controller renews it concurrently with long checkpoint/media transfers and
again only after the local telemetry prefix renders successfully. If the Mac
controller dies or receipt transport stops, the producer terminates further
optimizer/evaluator work when that lease expires; it does not continue an
unobserved detached training run.

Checkpoint publication uses a flushed sibling followed by an atomic rename.
Metric figures and local JSON receipts use the same publish-last rule. Rsync
copies into delayed/partial siblings; a transfer error is a receipt failure, not
telemetry attached to an otherwise successful run.

After training and evaluation return, the remote producer hashes every ordinary
file under the retained roots and atomically publishes:

```text
runs/remote_experiments/<experiment>-<invocation>/artifact_manifest.json
runs/remote_experiments/<experiment>-<invocation>/awaiting_retention
```

The producer then waits indefinitely. It does not publish its terminal `exit`
state. The controller performs one terminal pull, verifies the manifest digest,
then verifies every artifact's repository-relative path, byte count, and SHA-256
on the MacBook. It also verifies the machine identity, invocation, workload
command, retained roots, and workload log. A zero-return producer additionally
requires the three checkpoints and telemetry, then walks the finite declared
evaluation relation: initial/middle/final aggregate reports, every member
report, every structurally declared representative PNG/MP4/WAV, trajectory and
rate-quality figures, and the final training overview. Every current-run
reference must be inside the configured presentation/run mapping, present in
the manifest, and byte-identical on this Mac. This is explicit schema traversal,
not recursive string inference or an extension-based directory scan.
Any received training telemetry requires its Mac-local overview even when the
producer failed later.

Only after verification does the controller atomically publish
`remote_execution/retention_receipt.json` and write the verified manifest digest
to the remote acknowledgement. The producer accepts only that exact digest,
publishes its terminal return code, and exits. The operator may destroy the node
at that point without changing the evidence relation.

The receipt also hashes the Mac-rendered live overview and telemetry relation.
The source revision is captured in the immutable invocation at launch; later
edits in this checkout cannot invalidate already received bytes or make a
completed remote run permanently unreceiptable.

## Failure semantics

The terminal states have literal meanings:

```text
running
    producer and continuous receipt are active

awaiting_retention
    producer has stopped changing declared artifacts but remains alive

exited
    a controller already acknowledged a verified local receipt

lost_without_receipt
    the node or producer disappeared before acknowledgement
```

A failed workload follows the same manifest and acknowledgement path so its
partial metric receipts, figures, log, and return code survive. It is labeled
`failed_evidence_retained`, never successful. `lost_without_receipt` is not
silently restarted under the same experiment identity and is not evidence. A
repeat requires a new configuration name and therefore new literal output
mappings.

No branch attempts to detect an operator's policy, impending cutoff, or grace
period. The receipt barrier is unconditional because no such warning channel is
assumed to exist.

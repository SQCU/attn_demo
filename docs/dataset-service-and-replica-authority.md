# Dataset service and replica authority

Repository checkouts do not own datasets. A training configuration names one
immutable dataset identity and content digest. Any reachable machine may own a
verified replica. Trainers discover those replicas, issue byte-range reads,
and place responses directly into bounded pinned host destinations before the
device transfer. Source modules continue to own sampling identities and range
selection; the service does not infer modalities, document shapes, or training
policies.

Configuration authority is factored before execution. Immutable dataset
descriptors, source sampling laws, source-identity populations, evaluation
policies, and presentation cases are separate repository fragments. Training,
evaluation, and deployment configurations compose those fragments only through
the literal `imports: [{"merge": "..."}]` reduction. Experiment files do not
inline transitive dataset definitions, source-identity ranges, evaluation
populations, or representative presentation selections. The same import fold
applies to model and execution fragments; there is no dataset-specific loader
or alternate merge behavior.

The transport product is literally:

```text
discover(dataset identity, digest)
  × read(blob, byte offset, byte count)
  × write(preallocated pinned destination)
  × retain(service and client metric relations)
```

Discovery is multicast within the data fabric, with optional stable fabric
seed endpoints for routed deployments. Discovery latency and byte-range I/O
timeouts are separate configuration operands: a short discovery interval must
not become the deadline for transferring a multi-megabyte training document.
Each range restarts from its declared byte offset after a transport failure and
rotates through the discovered replica relation; retry counts are retained as
source-data metrics rather than hidden by the trainer.
Dataset configuration and sampling remain unchanged across clients. A trainer
starts when at least one verified replica is reachable. Falling below the
configured desired replica count emits one warning containing the dataset
identity, digest, reachable count, and desired count; it does not initiate a
human staging procedure or depend on the lifetime of an interactive SSH
session.

The server verifies every declared blob against its byte count and SHA-256
before advertising it. Blob paths never cross the protocol boundary. The
client distributes concurrent range requests across the reachable replicas.
Audio schedules therefore transmit contiguous intervals of the normalized
sample corpus rather than a tensor-sized Python index relation.

A service is launched from the replica's own immutable descriptor, not from
an experiment or model configuration. For example:

```sh
python3 tools/serve_dataset_replicas.py \
  --dataset-descriptor <durable-replica>/dataset_descriptor.json \
  --replica-root <durable-replica> \
  --host 0.0.0.0 \
  --port 49751 \
  --workers 2 \
  --multicast-group 239.77.12.1 \
  --multicast-port 49750
```

The descriptor supplies dataset identity, digest, blob names, byte counts,
and blob digests. The deployment supplies only the replica root and network
listener operands; it has no source member, modality, sampling law, or model
dependency.

`tools/benchmark_audio_dataset_service.py` is the deployment metric path. It
uses the real duration scheduler, range client, pinned destinations, and device
transfer at configured client concurrency. Its retained relation includes
per-request latency and goodput distributions, aggregate goodput, client CPU
consumption, replica counts, device-consumed energy, and service counters. Its
SVG is written under `figures/data_evidence/`; it is not a unit test or a
synthetic socket extrapolation.

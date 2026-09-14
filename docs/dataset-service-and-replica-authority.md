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

The shared transport is binary v2 (`ATNDS002`). A fixed header identifies the
operation, immutable dataset digest and UTF-8 identity length. Range records
contain a descriptor-local blob ordinal and uint64 byte offset/length. Each
worker sends one batch of ranges per connection; the server streams their raw
payloads in order with `sendfile`, and the client uses `recv_into` directly on
its caller-owned pinned destinations. Payloads are neither serialized nor
concatenated into a Python response buffer. This avoids application payload
copies; it is not a claim that TCP reception, record decoding or host-to-device
transfer requires no physical copy. Discovery and metric records are binary too.

Current deployment fragments use multicast port 49850 and service port 49860.
Producer and consumer must run the same committed v2 implementation; there is
no JSON protocol fallback. The serving tool accepts repeated descriptor/root
pairs so one verified catalog can serve all sources. Immutable manifests and
configuration files remain JSON; they are not the bulk transport protocol.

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

An arbitrary native raster corpus is published through
`tools/export_immutable_raster_catalog.py`. Its explicit source manifest is an
`attn_demo_immutable_raster_source_manifest_v1` product containing a title,
nonempty corpus provenance, an exact member count, and an ordinally complete
member relation. Every member declares its publication-local path, byte count
and SHA-256, native height and width, Pillow format and mode, positive scalar
lane count, the `interleaved_uint8_divide_255_v1` amplitude law, an explicit
three-lane RGB presentation functional, and nonempty member provenance. The
publisher verifies all declarations against the native file, streams the
byte-identical members into one ranged payload, compacts distinct encoding and
presentation products into foreign-key tables, and publishes only the catalog
and payload blobs. The dedicated publication-local member path never enters
either immutable blob; source-authored provenance is preserved verbatim and
must itself be location-independent. The loader does not infer RGB, scalar
width, geometry, or provenance from a source name, corpus name, file suffix, or
model configuration.

The manifest schema is:

```json
{
  "format": "attn_demo_immutable_raster_source_manifest_v1",
  "title": "source-authored corpus title",
  "provenance": {"authority": "source-authored nonempty JSON object"},
  "member_count": 1,
  "members": [{
    "ordinal": 0,
    "path": "path relative to this manifest, or an absolute path",
    "sha256": "the exact 64-lowercase-hex file identity",
    "byte_length": 1,
    "height": 1,
    "width": 1,
    "encoding": {
      "case": "pillow_interleaved_uint8_v1",
      "image_format": "source-authored Pillow format",
      "image_mode": "source-authored Pillow mode",
      "amplitude_law": "interleaved_uint8_divide_255_v1",
      "runtime_scalar_count": 1
    },
    "rgb_presentation": {
      "case": "scalar_lane_positions_to_rgb_v1",
      "scalar_lane_positions": [0, 0, 0]
    },
    "provenance": {"identity": "source-authored nonempty JSON object"}
  }]
}
```

Grayscale can explicitly repeat lane zero for RGB presentation; LA can do the
same while retaining its second source lane; RGBA can select lanes zero, one,
and two while retaining alpha as a fourth source lane. Other direct uint8 lane
layouts are admitted by the same declared law. No mode conversion, palette
application, alpha deletion, RGB inference, resize, or crop occurs. Packed-bit
and wider-than-one-byte scalar modes do not satisfy this law and require a
different explicit encoding law rather than conversion or inference. Publish a
manifest with:

```sh
python3 tools/export_immutable_raster_catalog.py \
  --manifest <source-manifest.json> \
  --destination <new-durable-replica-directory> \
  --dataset-identity <immutable-dataset-identity>
```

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

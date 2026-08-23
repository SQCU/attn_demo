# Device-resident video transition compiler

## Objective

The video source must turn a long, host-planned future sample relation into
counted sparse coefficient documents without turning codec progress into host
control flow.  The immediate service target is one 2,048-query superwindow
every 12 ms and one 128-document coefficient publication every 4.267 ms.  The
complete 16,384-query horizon must finish within 130 ms.

The implementation is one decoder expressed at two compilation levels:

```
future sample PDF
-> host seek/read schedule
-> compressed byte and codec-state relations
-> compiled device transition programs
-> sparse moment contributions
-> shared Haar / ground-truth ZTC / rejection publication
-> consumer-order coefficient ranges
```

There is no scalar reference decoder, frame-surface decoder, archived
coefficient alternative, or batch-triggered fallback in this composition.

## Authority boundaries

### Host future scheduler

The host owns facts that are necessarily known before device submission:
media identity, persistent seek-index rows, key/recovery anchors, byte extents,
presentation deadlines, and the inverse permutation into trainer order.  It
may reorder the entire future horizon to coalesce reads and share reference
work.  It does not decode syntax, construct images, wait for one frame, or
select the coefficient support.

### Transition compiler

The compiler consumes a codec description plus already parsed stream-profile
operands and emits a finite collection of typed device transitions.  A state
has:

- one numeric tag/program counter;
- an address into an arena owned by the compiled superwindow;
- a bit cursor and codec context address where entropy order requires them;
- input relation addresses and an output reservation;
- a dependency/query identity; and
- no host object identity.

Each transition is a function from one state and immutable relations to three
explicit results:

```
transition(state, operands)
-> (emitted relation rows, successor states, retired ownership)
```

The compiler performs these lowerings before the artifact is built:

1. specialize codec-profile and syntax constants;
2. defunctionalize continuations into numeric state tags;
3. lower transition bodies to SSA-like owned reads, writes, and emissions;
4. derive state width, queue width, scratch width, and last-use ordinals;
5. choose structure-of-arrays layouts and register/shared/HBM placement;
6. group equal-tag ready states into warp/CTA work cohorts; and
7. instantiate one bounded persistent executor over those transitions.

The first admitted transition family is prediction-dependency closure.  Its
existing cooperative whole-device wave loop is replaced, not retained.  CABAC
partition progress is the next transition family and uses the same executor;
adding it does not add a second orchestration API.

### Device transition executor

The executor is a bounded ordinary CUDA grid, not a cooperative launch.  It
owns a counted MPMC work relation with one sequence number per physical slot,
monotonic head/tail counters, and an outstanding-work counter.  A transition
may publish successor work while it is executing.  Completion is the device
fact `outstanding == 0`; it is never discovered by a host scalar read or a
host/device frontier loop.

Queue capacity is a physical high-water bound, never logical semantics.  At
most one queued-or-executing entry exists for a logical dependency row.  A
late requirement uses an atomic clear/recheck handshake, so it cannot be lost
at the boundary between processing and retirement.  Overflow is published in
the existing device status relation and handled only by the source's outer
grow-and-replay boundary.

The executor is compiled from the transition program.  Runtime image depth,
dependency depth, frame count, pointer values, and logical terminals remain
tensor data; none is a specialization key or launch-loop bound.

### Sparse coefficient publisher

Codec transitions emit only reconstructed contributions needed by the moment
query relation.  The downstream publisher calls the existing shared sparse
Haar, ground-truth ZTC, compiled measure/predicate rejection, and counted
compaction functionals.  Video, text, analytic geometry, and raster ingress
therefore differ before the moment boundary, not in coefficient semantics.

## Public operand ABI

Python owns allocation and functional composition, but no codec progress.  A
transition workspace is one immutable tensor product:

```
TransitionWorkspace(
    queue_rows,
    queue_sequence,
    queue_head,
    queue_tail,
    outstanding,
    inserted_count,
    complete,
)
```

The public operation is an out-variant over caller-owned storage.  For the
first migrated family it is:

```
expand_avc_prediction_dependencies_out(
    topology,
    program,
    slices,
    query_relation,
    references,
    packet_geometry,
    transition_workspace,
) -> (query_relation, transition_workspace)
```

The Python call has no worker count, wave count, maximum dependency depth,
polling function, callback, or fallback operand.  Worker geometry is a
compiled property of the transition program.  Device logical terminals own
liveness throughout.

## Performance derivation

The publisher's worst current output rate is 98,176 rows per 128-document
interval.  Even when each row is charged several dependency and interpolation
transitions, the necessary traffic is a small fraction of 1,792 GB/s and the
necessary arithmetic is a small fraction of 104.8 TFLOP/s.  The dependency
executor therefore occupies a fixed 16-CTA grid (4,096 threads) on the target
SM120 preparation device.  It does not reserve all 170 SMs or require a global
barrier.

The transition compiler rejects performance by construction rather than by a
runtime benchmark switch:

- no per-frame, per-scale, per-wave, or per-state host launch;
- no cooperative whole-device residency;
- no dense frame, coefficient tree, or capacity validity tensor;
- no state-dependent allocation or host terminal read;
- no Python object per sample/state; and
- no duplicate codec, Haar, ZTC, or rejection implementation.

## Implementation sequence

1. Introduce the generic counted persistent transition executor as a native
   header and migrate prediction-dependency closure to it.
2. Rename the Python workspace operands to their actual queue semantics and
   remove caller-selected worker geometry.
3. Express CABAC slice progress as typed transition states and migrate the
   existing entropy body without changing its syntax publication ABI.
4. Lower reconstruction readiness and reference lifetime into the same state
   relation; retire the packet-depth and spatial-wave loops.
5. Make the host plan honor physical `decode_order`, coalesced extents,
   persistent seek anchors, deadlines, and inverse presentation order.
6. Compose the existing moment, sparse Haar, ZTC, and rejection functionals
   directly after transition completion.
7. Run the sole complete source-to-coefficient acceptance path on an SM120
   workstation after every source/config change has been committed.

The implementation is complete only when the production trainer consumes the
new composition.  A compiled artifact, an isolated transition timing, or a
partially lowered codec is not a throughput result.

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

The executor now carries two stateful codec families.  CABAC slice progress
retains its bit cursor, context row, macroblock state, and output-page
reservations in one transition state.  DPB/reference compilation retains its
short/long-term reference set and emits both resolved reference lists and the
33-slot sample-ring address assigned to each access unit.  Independent slices
and independent decode spans occupy the same counted executor; neither codec
order becomes a Python loop.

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
    complete,
)
```

Every public transition operation is an out-variant over caller-owned storage.
The reconstruction composition is:

```
reconstruct_avc_streaming_moments_out(
    demand_spans,
    packet_moment_schedule,
    frame_sample_slots,
    syntax_relations,
    references,
    query_relation,
    sample_ring,
    moment_relation,
    transition_workspace,
) -> (moment_relation, transition_workspace)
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

## Bounded reconstruction composition

The resident 2,048-query horizon owns compressed bytes and compact syntax,
reference, and query relations.  It does not own reconstructed frames.  One
publication composes these leaves:

```
lower_avc_serial_program_out              # CABAC -> syntax relations
resolve_avc_reference_program_out         # DPB -> refs + packet slot ids
compile_avc_moment_demand_out             # output coefficient queries
compile_avc_packet_moment_schedule_out    # packet-segmented query rows
reconstruct_avc_streaming_moments_out     # bounded sample ring -> moments
publish_avc_sparse_coefficients           # Haar -> ZTC -> rejection
```

`reconstruct_avc_streaming_moments_out` owns four independent demand lanes.
Each lane owns exactly 33 frame slots: at most 32 reference pictures and the
current picture.  A slot contains one macroblock sample plane for the current
spatial wave.  Reconstruction and deblocking execute every macroblock in a
wave in parallel; when the current packet is a requested output, its query
contributions are accumulated immediately into the caller's child-moment
relation.  The current slot may then be reused according to the compiled DPB
lifetime.  Physical sample storage is therefore

```
4 * 33 * macroblocks_per_frame * 384 bytes
```

and is independent of the number of causal packets in the horizon.  Residuals
exist only in CTA shared storage between inverse transform and prediction.
There is no HBM residual relation, dependency closure carrier, sampled-frame
hash, or `causal_packets * macroblocks_per_frame` allocation.

The device transition queue carries three reconstruction token kinds:
spatial prediction, deblocking, and target-moment consumption.  A fourth
control token advances a lane using only device counters.  Image dimensions,
packet terminals, DPB slots, query terminals, and lane ownership are tensor
operands.  Worker geometry and queue high-water are compiled properties:

```
demand_lanes = 4
sample_slots_per_lane = 33
queue_rows = 4 * max(max_macroblock_height, moment_chunks_per_wave) + 4
```

The active source allocates coefficient-query identities from requested output
documents only.  It no longer computes a union width over causal packet spans
or uses that width to allocate residual/sample/query carriers.  The host seek
plan may still sort and coalesce future byte reads, and the final presentation
relation restores trainer order; neither changes device reconstruction
storage.

The implementation is accepted only through the complete source-to-counted-
coefficient path on an accelerator workstation.  A compiled artifact or an
isolated transition timing is a build receipt, not a throughput result.

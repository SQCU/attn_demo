# Minimax H3 Gemma pool configuration failure

Date: 2026-08-21

The production query run was configured as four equal vLLM replicas with one
global client concurrency and an almost uniform salted-hash route.  The active
run assigns 128 requests to every replica and distributes the remaining
396,416 queries as 99,141 / 99,064 / 99,104 / 99,107.  This does not reflect
the server group's physical capacity: half of the servers have more than twice
the aggregate memory capacity of the other half.

This is a configuration and measurement failure.  I treated an API endpoint
as the unit of capacity, assigned the same lane count to every endpoint, and
optimized route-count equality.  I did not first describe the server group by
host-level accelerator count, aggregate memory, model residency, usable KV
capacity, and sustained decode bandwidth on the actual multimodal task.  I
also relied initially on a short, text-only, 192-token calibration whose
capacity result was not representative of two- or three-image prompts followed
by long sampled reasoning rollouts.

The current runner and deployment receipt cannot express the configuration
that should have been used:

- `--max-in-flight-per-replica` is one scalar rather than a per-replica or
  per-host lane vector.
- replica routing is an almost-uniform hash rather than a capacity-weighted,
  span-affine assignment.
- the pool receipt records a single admitted concurrency ceiling but does not
  record actual-task KV occupancy, decode-token bandwidth, or safe lane count
  per endpoint and host.
- routing does not account for multiple API replicas sharing one host's
  aggregate memory and bandwidth.

The correct follow-up is to calibrate every host with the actual request
population (two or three images, approximately 1,150 prompt tokens, sampled
thinking, and a 16,384-token completion allowance), then persist a per-replica
lane vector and host-level capacity weights.  Span-affine routing should assign
work in proportion to measured stable decode tokens/second subject to measured
KV and memory headroom, while preserving the statistical query coordinates.
The higher-memory half must receive correspondingly more resident work unless
actual-task bandwidth measurements demonstrate a different bottleneck.

There was no remaining intervention window to rebuild and re-admit that pool.
The detached production run therefore remains on the known-wrong equal route
and equal 128-lane client configuration.  Its results remain valid query
samples, but its wall-clock throughput must not be presented as the maximum
bandwidth of a correctly configured heterogeneous server group.

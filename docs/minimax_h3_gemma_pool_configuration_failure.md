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
thinking, and a 16,384-token completion allowance), then persist per-replica
and per-host capacity measurements.  A randomized, backpressure-driven router
should assign each next request among the replicas which are admissible at
that instant, with only a soft cache-locality preference.  The higher-memory
half must receive correspondingly more resident work while memory is binding;
it must not receive a fictitious compute weight after another bottleneck takes
over.

There was no remaining intervention window to rebuild and re-admit that pool.
The detached production run was therefore left on the known-wrong equal route
and equal 128-lane client configuration.  Its durable results remain valid
query samples, but its wall-clock throughput must not be presented as the
maximum bandwidth of a correctly configured heterogeneous server group.

## Corrective design

This section records how the group should have been described, started, and
controlled before spending the production accelerator budget.  It is a design
and configuration contract, not evidence that the corrected deployment was
executed.

The five material omissions were coupled:

| omission | consequence | required replacement |
| --- | --- | --- |
| no draft/speculator | the 12B target performed one memory-bound model step per emitted token | co-located Gemma-4 DSpark proposal and exact target verification |
| no speculative configuration | the locally installed draft checkpoint was unused | one versioned target/draft/acceptance configuration per service class |
| no asynchronous speculative execution | target output copying and proposal work could not overlap | vLLM asynchronous scheduling plus an admitted speculative configuration |
| one client lane scalar | the client prevented the backend from revealing different safe saturation points | live per-replica credits derived from memory, backlog, and marginal goodput |
| hash-selected replica ownership | a query could not spill from a busy or failed endpoint | randomized, work-conserving routing over currently admissible replicas |

### What is and is not known about the machines

The admitted receipt names only four API endpoints on two hosts:
`ws-3:{8100,8101}` and `ws-4:{8100,8101}`.  The statement that half of
the server group has more than twice the aggregate memory does not identify
the complete host population or which hosts belong to which capacity class.
Encoding a guessed high-memory host name would repeat the original error.

The deployment inventory must distinguish all of the following:

- host system RAM available to HTTP bodies, JPEGs, multimodal caches, output
  buffers, and process overhead;
- GPU HBM and measured usable KV-cache tokens per device;
- GPU count and the endpoint-to-device and endpoint-to-host mappings;
- target weights, draft weights, CUDA-graph workspace, and draft-logit
  workspace per replica;
- sustained target-output bandwidth and prefill GPU-seconds on this actual
  request distribution;
- local and cross-host network bandwidth/latency for any KV transfer; and
- disk headroom for durable raw reasoning and result parts.

These resources are not interchangeable.  More host RAM does not create more
GPU KV cache.  If a host has the same number and speed of GPUs as another,
extra host RAM buys larger shared image caches and safer buffering, not twice
the decode rate.  If it has more GPU slots, its capacity rises through the
additional measured replicas.  More HBM on an otherwise equal GPU permits more
live sequence state, but only until compute or HBM bandwidth, rather than KV
capacity, becomes the bottleneck.

For host `h`, the initial replica count is therefore

~~~
n_h = min(
  discovered_GPU_slots_h,
  floor((usable_host_memory_h - host_reserve_h) / target_host_overhead_h)
)
~~~

and is then constrained independently on every device by target weights,
optional draft weights, runtime workspace, and the measured KV allocation.
Neither host names nor request counts are capacity weights.

### The measured target-only boundary

The first 3,584 retained production queries used 4,124,160 prompt tokens and
7,918,371 completion tokens: approximately 1,151 prompt and 2,209 completion
tokens per request.  The audited 2,048-query cohort had completion p95 4,388
and maximum 9,504, well below the 16,384 allowance but far beyond the
192-token calibration.

At 128 active sequences per GPU, the actual image-and-reasoning workload
reached approximately 8.10--8.44k decoded target tokens/second across four
GPUs.  The original short text-only backend calibration reported 14.906k
tokens/second.  Thus the best observed actual-task target-only result was only
about 54--57 percent of that synthetic short-output number.  The difference is
expected: these calls contain two or three images and long autoregressive
rollouts whose attention work grows with the generated context.

The 8.44k number is the measured target-only result, not the absolute limit of
the group.  I left the speculative ceiling unmeasured even though a compatible
draft checkpoint was already installed on both serving hosts.  That was an
execution failure, not a missing-model or evidence prerequisite: the correct
action was to launch a bounded multimodal canary immediately, measure draft
acceptance and verification cost, and promote or reject it from those results.
Draft tokens are work, not output; the primary bandwidth metric counts only
target-distribution completion tokens.

The concurrency sweep also showed why zero backend waiting was misread.  Peak
KV occupancy rose from approximately 9.25 percent at 16 lanes to 18.13 percent
at 32, 35.13 percent at 64, and 66.67 percent at 128.  At the final rung the
client supplied exactly the server's `max-num-seqs=128`.  Zero waiting was
therefore largely imposed by the client and could not establish that 128 was
the throughput optimum.

### Target and draft placement

This is a dense 12B target which fits on one large device.  The initial
throughput topology should keep target tensor and pipeline parallelism at one
and use independent data-parallel replicas.  Tensor parallelism would spend
interconnect bandwidth to split a model which already fits; it is not a way to
exploit extra memory for aggregate serving bandwidth.

Both serving hosts already contain the one locally compatible speculative
checkpoint:

- target: `/data/models/google/gemma-4-12b-it`;
- target revision:
  `707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7`;
- draft: `/data/models/deepseek-ai/dspark_gemma4_12b_block7`;
- draft revision:
  `2fa72e765eec2965fc4d86a8663ce6769eba6218`; and
- draft architecture: `Gemma4DSparkModel`, 6,860,897,028 bytes of BF16
  weights, seven-token block, matching the target vocabulary and Gemma-4
  unified model type.

The coordinating Mac also contained trained 12B draft candidates under
`/Users/mdot/models/specdec`, including `dspark-dense-step3484` with the exact
74-tensor names, dtypes, and shapes expected by the installed Gemma-4 DSpark
loader.  Failing to inventory that directory earlier was another execution
failure; it was not evidence that a drafter needed to be invented or trained
before serving could improve.

For the installed vLLM 0.27.1 and the existing 128-sequence server, the exact
candidate delta is:

~~~sh
--speculative-config '{"method":"dspark","model":"/data/models/deepseek-ai/dspark_gemma4_12b_block7","num_speculative_tokens":7,"draft_tensor_parallel_size":1,"rejection_sample_method":"standard","draft_sample_method":"probabilistic"}'
--max-num-scheduled-tokens 31872
~~~

The existing `--async-scheduling`, prefix caching, chunked prefill,
multimodal limits, and `gemma4` reasoning parser remain.  There is no second
public “asynchronous speculative decoding” switch in this installation.
vLLM enables that path when asynchronous scheduling and speculative tokens are
both configured; DSpark forces the V2 runner and parallel drafting.

The seven-token depth is not a generic tuning suggestion.  It is the local
checkpoint's block size and must be pinned exactly for the first arm.  With
`max-num-batched-tokens=32768`, installed vLLM reserves seven scheduler slots
per live sequence for the DSpark-7 verification path:

~~~
max_num_scheduled_tokens = 32768 - 7 * max_num_seqs
~~~

so 31,872 is specific to 128 sequences.  Increasing the server sequence cap
requires recomputing this value and admitting the corresponding graph and
memory workspace.

`standard + probabilistic` is the on-policy choice.  It samples proposals and
uses target/draft probability-ratio rejection correction; `synthetic`
acceptance is prohibited for this population study.  At 128 sequences, seven
positions, and vocabulary 262,144, the full FP32 draft-logit buffer is about
896 MiB per GPU in addition to the 6.86 GB draft checkpoint.  A lower-memory
`standard + greedy` arm remains distribution-correct but may accept fewer
temperature-1 tokens.  Draft placement must be admitted by the end-to-end
inequality

~~~
target GPU-seconds saved per accepted token
  > draft GPU-seconds + verification/rejection overhead
~~~

and must not shrink target KV capacity enough to lower total goodput.
Target and draft belong on the same device; cross-host proposal/verification
would normally be dominated by communication.

There is one non-negotiable canary before promotion.  The installed DSpark
path is source-compatible with the Gemma-4 target and consumes target auxiliary
states, but its V2 speculator declares `supports_mm_inputs=False`.  It is not
startup-rejected, yet that is not evidence for correct two- and three-image
requests.  A retained, matched image cohort must establish:

- byte-identical request and target sampling policy;
- valid image-conditioned outputs and reasoning capture;
- zero new transport, finish, or parser failure class;
- draft tokens, accepted tokens, acceptance by position, and mean accepted
  length; and
- net target completion tokens/second after the reduced KV budget.

Only then should the high-headroom service class use DSpark broadly.  If the
draft cannot fit on the lower-memory class without destroying useful KV
capacity, that class remains target-only or becomes a measured prefill class;
the router treats these as different service configurations rather than
pretending they are equal replicas.

### Online request-size and work estimation

The 16,384 completion allowance is a correctness ceiling, not a reservation
for every request.  Conversely, a single population mean is not safe enough
for memory admission.  The controller needs conditional distributions which
are updated by the harness's own durable results.

Before dispatch, the observable feature tuple contains:

- rendered prompt tokens when locally available, otherwise prompt characters
  and bytes;
- two versus three images, JPEG bytes, presentation, and image soft-token
  count;
- output format and directive/semantic relation;
- descriptive and requesting sentence counts; and
- source collection and span identity for correlated-tail accounting.

Maintain decayed hierarchical quantile sketches for completion tokens and
hidden-reasoning tokens conditioned on those features, with fallback from a
sparse stratum to the global population.  Fit service work against observed
GPU-seconds, not token count alone.  A useful online form is

~~~
C = b0 + b1*P + b2*P^2 + b3*L + b4*(P*L + L^2/2) + b5*image_soft_tokens
~~~

where `P` is prompt length, `L` is completion length, and the coefficients
are updated from actual completed calls.  The cross and quadratic terms expose
attention work during a long rollout.  Retain `C50` for throughput accounting
and `C90` for queue placement.  Maintain completion p50/p90/p99 and variance
separately.  Length-stopped calls are right-censored observations; parse and
count deviations remain valid length observations; transport failures are
not.

Because the problem states that device FLOPs and bandwidth are uniform, the
per-replica service estimates should shrink strongly toward a common hardware
rate.  Host memory pressure and configuration class may differ; transient
queue noise must not be reinterpreted as a faster GPU.

Estimator quality is itself a deployment metric.  Report pinball loss and
empirical quantile coverage, and inflate the admission margin immediately when
the claimed p99 tail is exceeded more often than expected.

### Hierarchical memory admission

Admission is made against both a replica/device budget and a shared host
budget.  Let the remaining KV demand of active request `i` have online mean
`mu_i` and standard deviation `sigma_i`.  Requests from one span may have
correlated lengths, so for replica `s`

~~~
V_s = sum_i sigma_i^2
    + 2 * rho_span * sum_(i<j, same span) sigma_i*sigma_j
~~~

A new request is device-admissible only if

~~~
observed_KV_s
  + telemetry_lag_reserve_s
  + sum_i mu_i
  + mu_new
  + z_K * sqrt(V_s + sigma_new^2)
  <= usable_KV_budget_s
~~~

The telemetry-lag reserve covers requests admitted by the proxy but not yet
visible in the backend gauges.  An analogous portfolio constraint applies to
host HTTP bodies, images, multimodal caches, output buffers, and reasoning
text across every replica on that host.  It uses discovered host RAM, not GPU
names.

Hard gates remain: sequence slots, prefill tokens admitted during one telemetry
period, device/host low-water marks, stale telemetry, preemption, and transport
health.  Low/high-water hysteresis and a minimum dwell time prevent the lane
window from oscillating.  The higher-memory class consequently accepts more
aggregate resident work when memory is binding.  When compute is binding, the
extra memory receives no fictitious routing weight.

### Randomized, backpressure-driven routing

Replica must be removed from the logical query identity.  The logical sample
is the immutable query, prompt, model/sampling policy, provenance, and seed.
Replica, route epoch, and attempt ordinal are transport provenance.  This
separation permits an unavailable endpoint to spill without changing the
sample or turning the same query into a second logical result.

For locality, give every span a uniformly random *soft home* using weighted
rendezvous hashing.  The home is never ownership.  At each dispatch:

1. Exclude replicas which fail device or host admission, have stale
   telemetry, trip their circuit breaker, or are draining.
2. Draw two admissible replicas without replacement, weighted by smoothed
   service rate and device/host headroom.  Occasionally compare three or all
   replicas to maintain exploration.
3. With a configured probability, include the soft home when it remains
   admissible; give recent same-span work a bounded cache bonus.
4. Choose the lowest predicted completion score:

~~~
score_s =
    (virtual_work_s + C90_new) / shrunk_service_rate_s
  + lambda_K * KV_pressure_s
  + lambda_H * host_pressure_host(s)
  + lambda_W * server_wait_s
  - lambda_A * recent_span_locality_s
  + randomized_tie_break
~~~

Weighted sampling can use exponential clocks
`key_s = -log(U_s)/weight_s`; persisting `U_s`, candidate weights,
telemetry age, and the chosen set makes every stochastic decision auditable.
Exploration never bypasses memory or health gates.

The client keeps one global pending population and refills on completions.  It
does not pre-partition 100,000 queries per endpoint and it does not expose one
scalar lane ceiling.  Each backend receives a dynamic credit window.  The
window grows while marginal target-token goodput remains positive and memory,
waiting, and preemption stay below their low-water limits; it falls
multiplicatively on high-water pressure, preemption, retry bursts, or thermal
throttling.  A small bounded backend queue is useful to avoid refill bubbles.
Requiring waiting to remain identically zero simply reinstates client
pre-throttling.

Use cost/KV-quantile bins and span-cost deficit round robin rather than one
FIFO.  A predicted long request cannot block every smaller admissible request
behind it.  Reserve dispatch opportunities for old/heavy bins and force
service after a maximum age or bypass count.  Fairness is charged in predicted
GPU work, not request count.

On a retryable connection, 429, or 5xx failure, retain the model seed and
logical identity, fsync a new route attempt, and return the request to the
admissible population after jitter.  Parser, count, and schema deviations are
terminal experimental observations and are never resampled.  Without endpoint
idempotency, transport can only be at-least-once; durable attempt history plus
deterministic first-success reduction provides exactly one effective result.

### Prefill/decode and encoder disaggregation

Disaggregation must be separated from speculation.  Speculation accelerates
decode by using cheap proposals and block verification.  Prefill/decode
disaggregation moves the target KV cache between service instances so prefill
cannot interrupt decode.

The most plausible heterogeneous arm is:

- lower-HBM, target-only instances perform vision encoding and/or prefill;
- higher-HBM instances retain target KV and co-located DSpark state for long
  decode; and
- a backpressure proxy chooses both stages, records their identities, and
  transfers KV over an admitted low-latency link.

That is an arm to measure, not a free throughput win.  vLLM documents
disaggregated prefill primarily as a way to tune TTFT and ITL independently and
explicitly warns that it does not inherently improve throughput.  The current
NIXL compatibility table also leaves multimodal support unconfirmed.  For one
request, the approximate target-KV transfer is

~~~
B_KV =
  context_tokens * layers * 2 * KV_heads * head_dim * dtype_bytes
~~~

and the pipeline capacity is

~~~
mu_disaggregated =
  min(mu_prefill_stage, mu_decode_stage) - transfer_and_pipeline_bubbles
~~~

Promote this topology only when the measured decode-blocking prefill time saved
exceeds KV transfer, network, and extra-queue time, and when the partitioned
GPUs beat colocated chunked-prefill pooling on target output tokens/second.
The actual task pays two or three images once and then emits a much longer
reasoning-and-text stream, so decode-heavy behavior is the working hypothesis.
Estimate the prefill/decode GPU-second fraction online and choose the P:D
replica ratio from those service demands; do not assign half the GPUs to each
stage merely because there are two stages.

If prefill interference is already negligible, all-device colocated data
parallelism wins by preserving every GPU as a decode worker.  If low-memory
devices cannot retain useful decode KV alongside the draft but can execute
target prefill, the disaggregated arm can turn otherwise stranded compute into
prefill capacity.  Both conclusions require the actual image workload and the
actual interconnect.

### Configuration authority which was missing

The durable configuration needed a host inventory, service classes, and a
controller, not another global lane integer.  The following is a
YAML-shaped contract; numeric fractions are starting ablation points, not
admitted hardware facts:

~~~yaml
inventory:
  authority: explicit-discovery-receipt
  hosts: []       # required: RAM, GPUs, HBM, network, disk, reserves
  replicas: []    # required: replica->host/device, KV tokens, seq/prefill caps

service_classes:
  target_only:
    target_model: /data/models/google/gemma-4-12b-it
    tensor_parallel_size: 1
    pipeline_parallel_size: 1
  dspark_decode:
    target_model: /data/models/google/gemma-4-12b-it
    draft_model: /data/models/deepseek-ai/dspark_gemma4_12b_block7
    method: dspark
    speculative_tokens: 7
    rejection_sample_method: standard
    draft_sample_method: probabilistic
    async_scheduling: true

router:
  abi: weighted-power-k-backpressure/v1
  choices: 2
  soft_home_probability: 0.65
  exploration_initial: 0.08
  exploration_floor: 0.01
  estimator_half_life_completed: 8192
  estimator_minimum_stratum_samples: 64
  completion_quantiles: [0.50, 0.90, 0.99]
  telemetry_period_seconds: 1.0
  telemetry_stale_seconds: 3.0
  device_low_water: 0.55
  device_high_water: 0.72
  host_usable_fraction: 0.80
  old_heavy_dispatch_fraction: 0.10
  max_bypass: 32
  max_wait_seconds: 120

retry:
  logical_identity_excludes_replica: true
  backoff: decorrelated-jitter
  retryable: [connect, 429, 500, 502, 503, 504]
  durable_model_outcomes_are_terminal: true
~~~

The actual inventory arrays must be populated before launch and hashed into
the pool receipt.  The receipt must also bind target/draft revisions, server
arguments, service class, measured KV-token budget, draft workspace, sequence
and prefill caps, host memory reserve, and the exact router/controller ABI.

### End-to-end admission sequence and metric space

The correct sequence before the full campaign was:

1. Discover and receipt the whole heterogeneous group at host and device
   granularity.
2. Run retained actual-task target-only cohorts independently on every hardware
   class while expanding server sequence and batched-token limits.
3. Run a matched DSpark image canary on one high-headroom replica, followed by
   a lane sweep if semantic and distributional evidence passes.
4. Compare colocated serving with one NIXL prefill/decode arm only after
   measuring the interconnect and multimodal path.
5. Fit the length/work/memory estimators and replay their predicted p99
   coverage against the retained cohorts.
6. Admit the weighted power-of-two controller, then allow its windows to find
   each service class's saturation point.
7. Launch the finite population from a detached coordinator only after the
   selected configuration wins and its receipts can resume without static
   route ownership.

Randomize matched cohorts by span, because forty queries from one span share
images and correlated semantics.  Block comparisons on presentation, format,
directive, and requested sentence counts.  Report:

- target-distribution completion tokens/second and effective queries/second;
- prefill, draft, verification, and target-decode GPU-seconds;
- draft acceptance, accepted length by proposal position, and rejected work;
- p50/p95/p99 TTFT, inter-token latency, end-to-end latency, and
  latency divided by predicted work;
- per-device KV and per-host memory quantile coverage, waiting, preemption,
  retry, and circuit-breaker time;
- HBM bandwidth, SM utilization, power, temperature, and thermal throttling;
- route propensity, spill rate, cache locality, work imbalance, and controller
  oscillation; and
- the existing parser, sentence-count, semantic-relation, grounding, and
  distinct-population measures.

Select the maximum-goodput configuration only among arms with zero OOM and
preemption, no new transport-exhaustion or truncation class, calibrated memory
tails, and no degradation of the sampled-output measures.  Request count per
second alone is invalid because completion lengths vary by several multiples.

## Operational snapshot after the missed window

At 18:05 PDT on 2026-08-21, all four vLLM endpoints were refusing connections,
no serving processes remained on `ws-3` or `ws-4`, and the four GPUs were
idle.  The detached campaign client on `ws-4` was still marked active.  No
service mutation was made while preparing this analytical note.  This
transient outage is separate from the serving-design failure above, but it
also demonstrates why immutable replica ownership cannot be the future retry
model.

## External implementation references

- [vLLM speculative decoding](https://docs.vllm.ai/en/latest/features/spec_decode/)
- [vLLM disaggregated prefill](https://docs.vllm.ai/en/stable/features/disagg_prefill/)
- [vLLM NIXL compatibility matrix](https://docs.vllm.ai/en/latest/features/nixl_connector_compatibility/)
- [Gemma-4 DSpark implementation](https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/gemma4_dspark/)
- [local draft checkpoint upstream inventory](https://huggingface.co/deepseek-ai/dspark_gemma4_12b_block7/tree/main)

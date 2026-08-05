# Mouse trajectory codec and causal code model

This example turns raw pointing-device increments into an ordered residual-
quantization stream, trains a causal transformer over that stream, and measures
both code likelihood and decoded movement error. It does not consume or emit an
image stream.

## Representation

```text
mouse increments [chunk, tick, x/y]
  -> empirical rank link
  -> orthonormal Haar coefficients
  -> training-set coefficient normalization
  -> ordered, band-masked residual VQ stages
  -> stage-disjoint categorical token IDs
  -> causal transformer logits
  -> categorical code distributions
  -> sampled RVQ code path
  -> additive codebooks + inverse transforms
  -> sampled mouse-increment path
```

The reference configuration groups four 128 Hz ticks into one chunk and emits
16 ordered RVQ codes. Each stage has its own 256-entry vocabulary. The stored
global token ID is `stage_offset[stage] + local_code`; the transformer uses a
shared stage-local output head plus an explicit stage embedding.

The six source-state values attached to each chunk are its causal start state:
x/y position, velocity, and acceleration. They do not contain the target
increments. Sequence offsets keep independent recorded streams isolated.

All codec geometry, codebook sizes, fitting budgets, model dimensions, timing,
and optimizer values live in JSON configuration. The Python modules contain no
experiment profile.

## Build a token corpus

Run artifacts belong outside the checkout:

```sh
uv run python -m mouse_trajectory.codec \
  --config configs/mouse_trajectory_haar_rvq.json \
  --output /path/to/runs/mouse-codec \
  /path/to/recording.tard.zst
```

This writes:

- `mouse-token-corpus.npz`: codebooks, masks, rank link, normalization,
  train/validation codes, stage-disjoint tokens, source states, target chunks,
  and per-stream offsets.
- `report.json`: rate-distortion prefixes, epsilon-scaled cold-decoder
  equivalence, long-horizon path metrics, codebook health, and unigram/bigram
  token baselines.

The TARD reader extracts raw mouse x/y counts and view-angle diagnostics. To
use another recording format, construct the same `MouseStream` fields or feed
`[chunk, tick, component]` arrays through `FrozenMouseCodec` after fitting.

## Encode and decode with a frozen codec

The corpus is a self-contained codec artifact. Codebook masks are stored by new
artifacts and inferred from exact zero support when reading an older v2 corpus.

```python
import json
from pathlib import Path

import numpy as np

from mouse_trajectory import FrozenMouseCodec

configuration = json.loads(
    Path("configs/mouse_trajectory_haar_rvq.json").read_text()
)
codec = FrozenMouseCodec.load(Path("/path/to/mouse-token-corpus.npz"))
chunks = np.asarray(movement_chunks, dtype=np.float64)
codes = codec.encode(
    chunks,
    block_rows=configuration["rvq"]["assignment_block_rows"],
)
global_token_ids = codec.token_ids(codes)
reconstructed_chunks = codec.decode(codes)
coarse_reconstruction = codec.decode(codes, stages=prefix_stage_count)
```

`chunks` has shape `[chunks, chunk_ticks, components]`. `codes` has shape
`[chunks, stages]`. Prefix decoding is the codec's rate-distortion axis: later
stages add residual coefficient vectors without changing earlier codes.

## Train the causal model

For a local functional run on Apple Metal:

```sh
uv run python -m mouse_trajectory.gpt \
  --config configs/mouse_trajectory_gpt_metal_smoke.json \
  --corpus /path/to/mouse-token-corpus.npz \
  --codec-report /path/to/mouse-codec/report.json \
  --output /path/to/runs/mouse-gpt-metal
```

For loss descent, use the accelerator profile matching the machine:

```sh
uv run python -m mouse_trajectory.gpt \
  --config configs/mouse_trajectory_gpt_h200_5min.json \
  --corpus /path/to/mouse-token-corpus.npz \
  --codec-report /path/to/mouse-codec/report.json \
  --output /path/to/runs/mouse-gpt-h200
```

`configs/mouse_trajectory_gpt_sm120_5min.json` selects DCA native fwd-v3 for
SM120. The H200 profile selects the same operation for SM90. Metal selects the
exact portable streaming operation. Training windows and corpus arrays stay
on the selected accelerator; the loader does not export frames or make a
per-step CPU round trip.

The loss-descent profiles budget codec tokens, not seconds. Learning-rate
progress and termination therefore remain invariant when a kernel or machine
gets faster. The reference exposure is 284,164,096 tokens: about five minutes
on the original H200 stack and 216 seconds on the currently pinned stack. Use
wall-clock budgets only for throughput measurements, not reference-quality
comparisons.

The report contains per-stage held-out NLL, perplexity and accuracy, complete
validation coverage, accelerator throughput, and a decoded prefix frontier
against the codec's oracle codes and previous-same-stage bigram baseline.

## Codes induce a sampleable trajectory distribution

For stage `s`, the model defines

```text
p(c_s | history, source_state, c_0 ... c_(s-1)) = softmax(logits_s / temperature)
```

The factorized probability of a complete chunk code is the product of those 16
conditional probabilities. Sample one local code, add its stage offset before
appending it to the causal history, then predict the next stage. Decode only
after sampling the desired prefix or complete code path.

The helpers retain both the probability mass function and the draw:

```python
from mouse_trajectory.gpt import sample_categorical_codes

stage_pmf, sampled_local_code = sample_categorical_codes(
    stage_logits,
    temperature=sampling_temperature,
    generator=torch_generator,
)
```

This is precisely a categorical PMF over deterministic decoder paths, often
called a PDF informally. It becomes a continuous density only if an explicit
dequantization/noise kernel is placed around each decoded path. Do not average
RVQ IDs or independently choose every stage's marginal mode: both operations
discard the ordered conditional distribution. Autoregressive sampling, beam
search, or joint-path ranking preserve it.

For online policy use, the environment supplies the current six-value source
state, the model samples a four-tick code path, the frozen codec decodes it, and
the executed movement updates the next source state. For multimodal pretraining,
retain this target token order and source-state contract while adding preceding
or cross-attended modality context as a named ablation. Coefficient documents
from the rest of this repository must continue to use their source-owned ragged
packing and document offsets; do not turn them into a fixed-shape mouse batch.

## Reference validation, 2026-08-04

The initial Faceit control-only corpus contained 901,041 ticks from 10 streams:
180,202 training chunks and 45,055 temporally held-out chunks. The compressed
token artifact was 6,113,162 bytes (`sha256:b1d09e85...ff012`).

Cold decoding of the serialized artifact differed from the in-memory decoder
by 1.1181e-6 of the reference RMS, below the configured 2e-6 RMS-proportional
epsilon. The full-code oracle increment error was 0.05913 counts at p95. Its
long-horizon path error is much larger, so increment metrics never substitute
for endpoint and integrated-path metrics.

An 8-layer, width-256 DFT model (7,940,096 parameters) trained on one H200 using
the pinned DFT and DCA primitives. It processed 284,164,096 tokens in 8,672
steps and 216.13 training seconds, ending at 1,314,756 training tokens/s and
0.782 sampled training bits/token. Exhaustive teacher-forced evaluation covered
all 720,880 validation tokens in 1.04 seconds.

| RVQ prefix | Oracle p95 increment error | GPT greedy p95 | GPT bits/s | Bigram bits/s |
|---:|---:|---:|---:|---:|
| 1 | 10.2622 | 17.4677 | 110.97 | 100.63 |
| 2 | 6.8813 | 20.0429 | 184.99 | 217.46 |
| 4 | 3.9915 | 21.7647 | 367.67 | 445.63 |
| 8 | 0.9540 | 23.0694 | 742.88 | 890.26 |
| 12 | 0.2532 | 23.0855 | 1136.51 | 1319.39 |
| 16 | 0.0591 | 23.0785 | 1568.44 | 1776.49 |

Held-out stage perplexities ranged from 4.97 to 11.06. Across all stages the
transformer used 11.7% fewer held-out bits than the same-stage bigram baseline.
The greedy factor-by-factor decoded path was nevertheless poor and did not
improve with finer RVQ prefixes. This distinction is important: the experiment
establishes useful conditional code likelihood, not a high-fidelity greedy
policy. Sampling or joint path search must be assessed directly.

The retained H200 report hash is
`sha256:09a11c1b...a6f7`; its checkpoint is
`sha256:c629e5a2...9842`.

## Validation checklist for follow-on work

1. Require the cold serialized decoder to satisfy the configured RMS-scaled
   epsilon envelope.
2. Report codec prefix error in increment, endpoint, integrated-path, and jet
   spaces; do not select a codec using token rate alone.
3. Score every held-out token and report NLL/perplexity by RVQ stage against
   unigram and same-stage temporal baselines.
4. Evaluate sampled complete paths, not just teacher-forced marginals or greedy
   per-stage modes. Report calibration and distributional coverage alongside
   top-1 accuracy.
5. Keep temporal stream boundaries isolated and disclose whether the split is
   temporal, session-held-out, device-held-out, or user-held-out.
6. Compare any multimodal conditioning change under matched iso-wallclock or
   iso-FLOP conditions as a named architecture ablation.

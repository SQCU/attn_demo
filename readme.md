# attn_demo

## forenote:
this is the fourth major patch or so!
we went from 'something like a nanogpt' to 'something a lot weirder than a nanogpt' to 'what's the best way to sample from raw audio streams to train a model to play drum and bass on a thirty minute deadline?'. 
there are *many* nonstandard tools and assumptions in these architecture studies. most of them are immediately and contextually validated by using them. others are strange enough that they need some explanation.
1: attention-II is strange. if this was work done for an employer or a research lab, you would see a report before code.
instead, code before report. such is the way of the world.

2: the 'palm_network_architecture-gpt_loss-lambda_resnet_attenuation' pgptl initialization no longer traces most of the weirder features. linear projections aren't optimized to run faster because of it, but the network design uses parallel network subunits (self-attention, cross-attention, FFNs) to reduce the number of layernorms per 'layer' in a model. does this mean that at maximum tensor parallelism, these networks could run 3x faster per layer than a serial (s-attn,x-attn,ffn) t5 encoder-decoder model? yes! get in touch if you want to experiment with weird hyperscaling architectures like that. or if you want to float me hardware to try it and find out what can be done with those latency budgets.

3: also there's unusual training features, like options for online capture of rollouts of text (not single tokens for 'tokenwise eval loss') during generative pretraining of boring old generative text models. this is very similar to what you'd expect from a real training environment like primeintellect verifiers. however, this is a pedagogical / research training environment, so this code path exists mostly to do statistics supporting like, 'scaling' studies or hyperparameter sweeps on neural networks nobody has ever trained or sampled from before. it probably wouldn't be that hard to extend this for RL!

a closing remark: these models have been tested, and actually work! they have also been tested and found to be compilable. compiling makes the models run good. you can train more model per second, (or serve more batches of user inputs per second) if you compile your models good. get in touch (you can find this account's handle on the search engines) if you are interested in hosting such models but do not instantly figure out your integrations from pure gnosis and skimming provided code.

---

## WHAT WAS DELETED ON 2026-07-25, AND IS NOT COMING BACK

**Everything below this notice that describes one of these is HISTORY, not the current
code.** The study's scope is now fixed -- imageGPT, one stream of text and text-as-image,
MTP-on vs MTP-off as the only comparison, a hyperparameter search over fastest loss
descent per arm -- and an alternative left in a config is a claim that somebody might
reasonably pick it. None of these was ever the study. They are deleted, not deprecated:
every key below is **rejected** by the schema (`model_schema.DEAD_MTP_KEYS`,
`srvq_schema.DEAD_SRVQ_KEYS`), not defaulted to one value.

**The arms that were alternatives**

| gone | was | why it is not an arm |
|---|---|---|
| `mtp.attn_impl` | `dense` \| `flex` | flex TIED dense at the study's shapes. a tie does not justify two attention implementations, two mask definitions that must agree, a BlockMask builder and a 128-tile alignment constraint on `num_anchors`. `flex_masks.py` and its three test files went with it. `mtp_head.masks()` is now the ONE definition of what the head attends to. |
| `mtp.anchor_sampling` | `random` \| `topk` | topk over a 0/1 validity vector is deterministic and tie-breaks low, so the same A positions were anchored every step. a bug is not an arm. |
| `srvq.simvq` | `off` \| `per_position` \| `shared` | a three-way codebook reparameterization, and every number that motivated and measured it (the six-arm table, the utilization study, the init-std sweep) was taken on the retired 1-bit corpus. void as well as plural. |
| `srvq.prefix_depth_granularity` | `round` \| `position` | a mid-round cut declares absent some slots produced by the same op as the slots kept. that is not a variant of this codec, it is an inconsistent one. |
| `srvq.encoder_causal` | `false` \| `true` | an image is not a streamed time series. |
| the "three code-budget remedies" | prose + 3 tests | a menu. there is no menu. |

**The 1-bit lineage, and everything measured against it**

`pdftoppm -mono` -> 1-bit PBM -> 16 bytes/row x 30 rows -> 480 tokens at ids 256..511 is a
**lossless raster encoding**. Everything that hung off it was measuring a bit-packing and
not an image, so it is gone: `ink_pos_weight`, the BCE-with-logits reconstruction term and
its `ln(pos_weight)` decision threshold, `predict_ink`, bit-error rate, ink recall, ink
precision, ink F1, `unpack_image_tokens`, `pack_bits_to_image_tokens`,
`validate_raster_batch`, `decode_to_image_tokens`, the `tile_height`/`tile_width` pair and
the 30x1 tiling those measurements chose. Deleted with them: `sample_image_t5.py`,
`tools/fit_srvq.py`, `tools/measure_srvq_layout.py`, `tools/measure_wavelet_compaction.py`,
every `configs/tinystories-img-*.json`, and the figures and run logs rendered from those
runs. `wavelets.py` itself survives -- it is a tested transform library; only its
*compaction measurements taken on 1-bit rasters* are void.

**What replaces it.** One corpus: continuous-tone RGB pages, three drawn augmentation arms
(`image_arms.py`), JPEG XL at quality 90, and **the q90 decode IS the image**. The
pre-encode float buffer dies inside the compositor, so no metric can be pointed at a
lossless raster. One codec: SRVQ over 16x16 RGB patches of that decode. One reconstruction
objective: **mean squared error**, reported as RMSE in 8-bit code values and PSNR -- the
same two numbers `image_arms.render_page` quotes for the q90 round trip, so the codec and
the reference codec sit on one scale.

**What is still plural, deliberately**

* **MTP on/off** -- the ablation. `configs/study-base.json` vs `configs/study-mtp.json`,
  which differ by the `mtp` block and the run name. That diff IS the study.
* **the descent search** -- `optimizer` (Adam8bit / Muon / Aurora), batch size, model size.
  The design optimizes each arm for its OWN fastest loss descent and holds only compute
  constant, so the optimal optimizer may differ BETWEEN arms and **that difference is a
  result**, not a nuisance. Recorded in the run header so a comparison can state where each
  arm sat instead of assuming they matched.
* **instrument gating** -- measurement may distinguish anything; the objective may
  distinguish nothing.

**What is pinned rather than deleted.** `attn_gate`, `attention_deux` and its
normalization, the `qknorm` variants and the rotary base are era-1 trunk capabilities with
their own upstream measurements, and they live in `SQCU/attn_demo`. They are not deleted.
The study pins them to one value and does not exercise the alternatives.

**What stops this growing back.** `lint_study_choices.py` -- a static pass, same
discipline as `lint_attention_dtypes.py` and `lint_mask_traffic.py`. Every key in a study
config must be accounted for by name in one of four registries (PINNED / SEARCH / ARM /
FIXED), and a choice-shaped key that is not fails the suite. Adding an arm therefore
requires editing that file, and the edit shows up in the diff beside the config change.

**How to see the whole thing without training it.** `tools/describe_study.py` runs one
forward pass on one synthetic batch and prints the topology, the parameter counts by group,
every loss term by name with its shape and weight, the token stream, the codec's rate and
the optimizer partition. Read it and count: there should be exactly one of everything.

```
uv run python tools/describe_study.py
uv run python lint_study_choices.py
```

---

## Getting Started

### Installation

It is recommended to use a virtual environment. `uv` is a fast and effective choice.

```
# Using uv
uv sync
```
just kidding!
```
#using uv in a cuda context
uv venv --seed
uv sync --extra cuda
uv add flash-attn==2.7.2.post1 --no-build-isolation
#using uv in a cudaless context
uv venv --seed
uv sync
```

#### so you're running this on primeintellect for a live event...?
```
# in this demonstration i leak how i name my keys:
ssh -i ~/.ssh/primeintellect_ed25519 {user@node_ip} -p 22

#first: tmux or smth
tmux
# CONTROL+B %
#	this induces a vertical diptych
# thereon CONTROL+B left/right/up/down for terminal selection whatever. it's a modal interface.
# thereon CONTROL+B x to close the selected pane

# remote persistent t5 sequence->sequence inference server:
# ...write your remote node IP address INTO the project root config.yaml
# then transfer models, script, etc.
rsync -avz -e "ssh -i ~/.ssh/primeintellect_ed25519 -p 22" --exclude .git --exclude .venv mnt/c/dox/ai/attn_demo {user@node_ip}:~
# naively this can take a long time. like uh. well. it can take a while.

# redis support
sudo apt-get update
sudo apt-get install redis-server
sudo systemctl start redis-server
sudo systemctl status redis-server
# inferenceserv support
cd attn_demo
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --seed
uv sync --extra cuda
uv add flash-attn==2.7.2.post1 --no-build-isolation

# pane up server
    redis-cli ping (Make sure Redis is running; it should return PONG).
    Pane 1: uv run t5_service.py
    Pane 2: uv run encodec_service.py
    Pane 3: uv run serve_audio.py
# pane up client
	Terminal A: ssh -i ~/.ssh/primeintellect_ed25519 -L 6379:localhost:6379 {user@node_ip}
	Terminal B: uv run local_client.py fetch (to listen for results)
    Terminal C: uv run local_client.py monitor (to check the system)
    Terminal C: uv run local_client.py submit --seed 1337 (to kick off a job)
```

### Dry Run: Training a Text Model

1.  **Download a dataset**, such as [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/), and place the text files in the `./data/` directory.

2.  **Prepare the data.** This will tokenize the raw text and create efficient binary shards.
    ```bash
    cd data
    python prepare.py --trainfile TinyStoriesV2-GPT4-train.txt --valfile TinyStoriesV2-GPT4-valid.txt -p tinystories-gpt4
    cd ..
    ```

3.  **Train the model.** The default `loader.py` script is configured for this task.
    ```bash
    # Examine the source and comments of 'loader.py' first!
    uv run python loader.py
    ```

### Sampling from a Trained Model

You can generate text from your trained model using `sample.py`.

You will need to edit the simplistic hardcoded checkpoint path in `sample.py` to match your trained `pgpt_lformer` checkpoint. Edit the `prompt.txt` file to change the sampling cue. `sample.py` is more of an existence proof than a tool; if you can read this sentence, you can write a better one!

### Running the tests

```
uv run python -m pytest tests -q
```

there are tests now. this repo's recurring failure has never been the mechanism -- the
mechanisms are ambitious and mostly correct -- it is the **instrument**: something reading
the mechanism that was itself never checked. a presence test standing in for a value test,
a 3-unpack of a 4-tuple, a loss that deletes the token every sampler stops on, a pair of
transposes around a no-op. all of it survived because nothing in this repo could be imported
without a gpu, let alone run.

so: `loader.py`, `prompt_utils.py`, `t5_utils.py` and `sampler_utils.py` are now importable
on a laptop (heavy and cuda-only imports moved to their point of use; the training script
body lives in `main()`), and everything below runs on cpu in a few seconds.

- `test_forward_paths.py` -- every forward path x arity x z-loss x attention-II, plus a
  short real sampling loop, plus a model deliberately returning a **five**-tuple to prove
  the call sites cannot break that way again.
- `test_config_gating.py` -- every knob read by value; `"attention_deux": false` disables it;
  malformed and partial configs fail loudly; every shipped config in `configs/` builds.
- `test_model_internals.py` -- norms and scales against reference implementations.
- `test_attention_gate.py` -- gate-off bit-identity, gate-on init behaviour, gate coverage
  across all four attention schemas.
- `test_attention_ii_scaling.py` -- the S-scaling result, asserted.
- `test_t5_batch_processor.py` -- EOS survives into the loss and moves the number.
- `test_training_semantics.py` -- gradient accumulation semantics, the ddp micro-step fix,
  and the device-sync lint (which is itself tested against a planted offender).
- `test_audio_branch.py` -- the shared decode loop at batch 1 and batch 2, sync counts, and
  ast-level checks over the modules that need the audio stack to import.
- `test_compile.py` -- all 12 combinations of (gate x attention-II x qknorm), for both the
  AR and T5 forwards, traced with `torch.compile(fullgraph=True)`. `fullgraph` is the
  assertion: dynamo raises rather than silently falling back, so a graph break in a new knob
  fails the suite. backend is `eager`, because what is under test is the trace, not codegen
  -- inductor needs a c++ toolchain and this has to run on a laptop.
- `test_flex_masks.py` -- 37 tests over `flex_masks.py`, each one asserting one of the two
  safety directions of the block-mask contract against a dense reference built *in the
  test* at tiny shapes. see "BLOCK MASKS FROM BOUNDS" below.
- `test_lints.py` -- the two lints, each with a planted violation, because a lint that
  finds nothing because it is broken passes every test ever written.
- `test_config_schema.py` -- every file in `configs/` validates against the documented
  schema and then builds a model, plus the validator's own failure modes. see "THE MODEL
  CONFIG SCHEMA" below.

and the MTP research adds (see "MTP: joint multi-token-prediction pretraining" below):

- `test_mtp_head_correctness.py` -- anchor sampling, slot decay, borrow-layer validation.
- `test_flex_block_mask_equivalence.py` -- the MTP mask composition against a dense
  reference over 40 seeds crossed with a padding-boundary sweep.
- `test_dense_flex_parity.py` -- the two surviving arms agree to 3.166e-08 on gradients of
  magnitude 5.0e-02, across every parameter.
- `test_instrumentation.py` / `test_training_loop_integration.py` -- the per-group
  gradient/Adam telemetry, and one real accumulate-step-log cycle through it.
- `test_paired_loader.py` -- the held-out split and the rank sharding.
- `test_bench_harness.py` -- the benchmark harness itself, on cpu.

## Data Flow & Project Workflows

Understanding the flow of data from raw files to model outputs is key. Below are the primary workflows supported by this project.

### 1. Training & Sampling an Autoregressive Text Model (GPT-style)

This is the classic workflow for training a model to predict the next token.

#### Training Data Flow

```
1. Raw Text Files (.txt)
     │
     └─> data/prepare.py
           │
           ├─ Tokenizes text using tiktoken (GPT-2)
           └─ Creates sharded, memory-mapped binary files
     │
     └─> Sharded Dataset (.bin)
           │
           └─> loader.py (in autoregressive mode)
                 │
                 ├─ DistributedDataLoader reads token chunks
                 └─ Trains the PGPT-Lformer model
```

#### Inference Data Flow

```
1. Trained Model Checkpoint (.pt)
     │
     └─> sample.py
           │
           ├─ Loads the model and a text prompt
           └─ Generates a continuation autoregressively
     │
     └─> Generated Text (console output)
```

### 2. Training & Sampling a T5 Model on Neural Audio

This is the most complex and powerful workflow, designed for generative audio tasks.

#### Training Data Flow

This is a two-phase process to create a structurally-aware dataset.

```
PHASE 1: Tokenization
1. Raw Audio File (.wav, .mp3, etc.)
     │
     └─> encodec_index.py
           │
           ├─ Encodes audio into discrete neural codes (multi-stream)
           └─ Saves as a compressed NumPy array
     │
     └─> Tokenized Audio Artifact (.npz)

PHASE 2: Structural Analysis & Scoring
2. Tokenized Audio (.npz) + Raw Audio (.wav)
     │
     └─> mformer_dataset.py
           │
           ├─ Performs spectral analysis on the raw audio to get features (flux, RMS)
           ├─ Computes high-level signals (novelty, stability) from features
           └─ Generates a priority score for each audio chunk
     │
     └─> Priority Scores (.parquet)

PHASE 3: Training
3. Tokenized Audio (.npz) + Priority Scores (.parquet)
     │
     └─> loader.py (in T5 audio mode)
           │
           ├─ IntelligentAudioDataLoader samples high-priority audio chunks
           ├─ T5BatchProcessor creates denoising tasks (masked spans)
           ├─ AdaptiveCurriculumSampler adjusts task difficulty
           └─ Trains the T5 encoder-decoder model
```

#### Inference Data Flow (The OOD Pipeline)

This workflow allows you to test the model on any audio file, using the same structural analysis logic from training to generate interesting prompts.

```
1. User provides an arbitrary audio file (e.g., song.mp3)
     │
     └─> sample_audio_t5.py
           │
           ├─ Instantiates OODAudioPromptGenerator
           ├─ Runs the entire Tokenization + Structural Analysis pipeline in memory
           ├─ Samples high-priority sections to use as prompts (prefix/postfix)
           │
           ├─ For each iteration in the rollout:
           │    ├─ Dynamically chooses a strategy:
           │    │   - Continuation: Predict what comes next.
           │    │   - In-filling: Improvise between a prefix and a recurring postfix.
           │    └─ Stitches the newly generated tokens onto the main sequence tape
           │
           └─ Saves the final token sequence (.pt)
     │
     └─> decode_audio.py
           │
           ├─ Loads the token sequence and the Encodec model
           └─ Decodes the tokens back into an audible waveform
     │
     └─> Final Audio (.wav)
```

### 3. Training & Sampling a T5 Model on ASCII Text

This workflow demonstrates the T5 objective on an extremely obvious debugging dataset/task, focusing on architecture study over multiple choice examination benchmarks. this is 'rollout oriented ml research'.

#### Training Data Flow

```
1. Raw Text Files (.txt or .parquet)
     │
     └─> data/prepare_ascii.py
           │
           ├─ Converts all text to ASCII bytes (tokens 0-255)
           └─ Creates sharded, memory-mapped binary files
     │
     └─> Sharded ASCII Dataset (.bin)
           │
           └─> loader.py (in T5 ASCII mode via config file)
                 │
                 ├─ T5BatchProcessor creates denoising tasks
                 └─ Trains the T5 encoder-decoder model
```

#### Inference Data Flow

Similar to the audio workflow, but simpler. The model performs denoising/in-filling on ASCII character streams.

## Advanced Topics

### ATTENTION-II

[redacted]

...fine. [unredacted], because it turns out you cannot ablate a thing you cannot measure,
and this one has never been measurable.

**what it is.** a second QK pair (`queryBproj`/`keyBproj`) is projected and rotary-embedded
exactly like the first, its scores are computed with no softmax, and the result is matmul'd
against an all-ones V and added to the attention output *before* `attnoutproj`.

it is not a bias. V is all ones, so every row of `scores @ V` is one number repeated across
`dim_head` -- the row sum. push that through `attnoutproj` and the term is

```
Q · K_B^T · 1 · O   =   (per-head scalar) x (that head's column-sum of O)
```

a **context-conditioned scalar gain along a learned per-head direction in the residual
stream**. there is no information in the V slot at all; the entire content of the term is
"how much does this query agree with everything it can see", and the direction it writes
along is learned. that is a strange but perfectly legitimate member of the attention family.
`tests/test_attention_gate.py::test_attention_ii_is_a_scalar_gain_along_a_learned_direction`
asserts exactly this decomposition, so the framing above is checked rather than claimed.

**its one real defect: normalization.** the softmax path returns a convex combination, so
its magnitude does not care how many keys there are. attention-II returns a plain SUM over
up to S scored keys, so it does. the two get added together, and only one of them is
comparable with itself across sequence lengths. that is why every attention-II ablation this
repo has run is uninterpretable: the term's contribution at S=512 is not the same object as
its contribution at S=64.

#### the gate

`"attn_gate": "sigmoid"` adds a post-attention gate `g = sigmoid(W_g x)` with
`W_g : dim -> headcount`, broadcast over `dim_head` and multiplied into the attention output
before the out-projection.

it is applied **uniformly to every attention schema** -- standard SDPA self-attention,
cross-attention, the l2norm/cosine path, and attention-II each get their own gate, built by
the same factory from the same config key. this is the point: a gate that existed on one
path and not another would confound every A/B run against it.

- **default is `"none"`, and `"none"` is free.** no parameters, no ops, and the forward pass
  is *bit-identical* to the pre-gate model -- `torch.equal`, not `allclose`, over logits,
  loss, z-loss and per-sequence loss, for AR and T5, with and without attention-II, across
  three qknorm settings. existing checkpoints load `strict=True` and evaluate unchanged.
- **init is zero.** `W_g = 0`, `b_g = 0`, so `sigmoid(0) = 0.5` exactly: at step 0 every gate
  is a constant halving with no input dependence. this is deliberately *not* identity-at-init
  -- a gate that starts at 1.0 needs a large positive bias, which starts the sigmoid
  saturated and its gradient near zero. 0.5 is the sigmoid's maximum-derivative point, so
  the gate learns from the first step.
- **turning it on does not perturb the trunk.** constructing an `nn.Linear` draws from the
  global rng, so a naively-added gate would shift every parameter initialized after it and
  the ablation would be confounded by init noise. the gate is constructed inside a
  `fork_rng`, so gate-on and gate-off models at the same seed differ *only* by the gate
  tensors. paired A/B.
- **compile-friendly.** one `Linear`, one `sigmoid`, one broadcast multiply. the on/off
  choice is a python-level branch resolved at construction, so no data-dependent control
  flow reaches the traced graph.

#### the measurement: does the gate alone make attention-II commensurable?

no. measured, not argued. `uv run python tools/measure_attention_ii.py` reports the rms
magnitude of each term as it enters `attnoutproj`, at dim=768, 12 heads, dim_head=64,
causal mask, seed 1337:

| config | S=64 | S=128 | S=256 | S=512 | S=1024 | ratio growth |
|---|---|---|---|---|---|---|
| **as shipped** (gate none, no row norm) | 26.8 | 49.2 | 91.2 | 169.3 | **316.6** | **11.8x** |
| gate=sigmoid, no row norm | 26.8 | 49.2 | 91.2 | 169.3 | 316.6 | 11.8x |
| row norm = 1/sqrt(S) | 3.35 | 4.35 | 5.70 | 7.48 | 9.90 | 2.95x |
| **row norm = mean** | 1.26 | 1.29 | 1.26 | 1.18 | **1.19** | **0.95x** |
| gate=sigmoid + row norm = mean | 1.26 | 1.29 | 1.26 | 1.18 | 1.19 | 0.95x |

(the numbers are `rms(attention-II) / rms(softmax)`. underlying magnitudes: as shipped, the
softmax term falls 0.204 -> 0.071 as it averages over more keys while the attention-II term
climbs 5.47 -> 22.6.)

three findings:

1. **as shipped, attention-II is 27x the softmax term at S=64 and 317x at S=1024.** it does
   not merely dominate the residual contribution, it dominates it *increasingly*, so the
   architecture at one sequence length is not the architecture at another.
2. **the sigmoid gate alone changes the ratio by exactly nothing.** it halves both terms at
   init, because it is applied uniformly -- which is the correct design and also means it
   cannot, on its own, buy commensurability. a sigmoid multiplies by something in (0,1); it
   bounds a term, it cannot cancel an S-dependence. the gate gives the network a *learnable*
   knob, not a *structural* fix.
3. **the row sum needs an explicit normalization, and `mean` is the one that works.**
   dividing by the number of unmasked keys per query row -- the row-exact analogue of the
   softmax denominator, not a global 1/S, because under a causal mask row `i` sums `i+1`
   terms and not `S` -- holds the ratio flat at ~1.2 across a 16x span of sequence lengths.
   `1/sqrt(S)` makes the attention-II term itself S-invariant (0.684 -> 0.707) but leaves the
   ratio drifting 3x, because the softmax term is *itself* shrinking like 1/sqrt(S).

so the ablation you actually want is `"attention_deux_norm": "mean"` **and**
`"attn_gate": "sigmoid"`: `mean` makes the term commensurable with the softmax path across
S, and the gate bounds its output and lets the network learn how much of it it wants. with
qknorm bounding the score magnitude on the way in and both of those on the way out,
attention-II is hopelessly normalized and its distinct properties are finally the only thing
varying.

both default to the legacy values (`"none"` / `"none"`), so nothing about the existing
checkpoints or the existing numbers moves until you ask it to.

`tests/test_attention_ii_scaling.py` asserts all three findings.

### rotary base

`rotary_embedding_base` defaults to **1000**, not the usual 10000. this is deliberate
(`shhh don't tell anyone about the rotemb base`) and it has not been changed. it is now a
named config key with a documented default instead of a magic number buried in a keyword
argument, so it is possible to ablate it on purpose. do not "fix" it to 10000 without
rerunning something.

### norms, honestly

- `qknorm` normalizes over **`[dim_head]`** -- one head's worth. it used to be declared as
  `[headcount, dim_head]`, which makes `nn.RMSNorm`/`nn.LayerNorm` reduce over the head axis
  too, coupling every head to every other. that is not qk-norm. the `dynamic_shape_*` norms
  were never affected (they always reduced over the last axis only), and every config in
  `configs/` uses `dynamic_shape_rmsnorm`, so no shipped run changes. selecting
  `"qknorm": "layernorm"` now gets you the actual 2302.05442 spec the header comment has
  been describing since the first commit.
- `dynamic_shape_rmsnorm`/`dynamic_shape_layernorm` had a `transpose(1,2)` on the way in and
  another on the way out around a `size()[3:]`. for a `[B,T,H,D]` tensor that slice is `(D,)`
  in either layout, so the pair of transposes was a no-op: these are, and always were, plain
  norms over head_dim. simplified, with a bit-identity test against the old implementation.
  they keep the property that motivated them -- normalized_shape is read off the runtime
  tensor, so sampling can change B and T freely.
- the `l2norm` "bootleg cosine attention" path applied its learned scalar to the attention
  *output* with `scale=1` hardcoded. outside the softmax that is a per-block output rescale,
  not a temperature; it did nothing the name implies. the scalar is now folded into Q, which
  is exactly equivalent to passing it as `scale=` and keeps the parameter differentiable.
  that path also passed `is_causal=True` and discarded `attention_mask` entirely, which
  silently causal-masked the **bidirectional T5 encoder** and ignored padding in cross-
  attention. it honors the mask it is given now, and it is checked against an explicit
  softmax reference implementation.
- `cross_attn_norm` was constructed and never called, with the disabling line commented out
  (`nice try gemini 2.5! i won't surrender so easily`). **deleted, deliberately.** the entire
  premise of the pgptl parallel block is ONE pre-norm feeding self-attention, cross-attention
  and the FFN -- that is where the "3x fewer layernorms per layer" claim in the forenote
  comes from. a second norm in front of cross-attention is the serial design this
  architecture exists to avoid. it carried zero parameters under every config in `configs/`
  (`layerwisenorm: rmsnorm` -> `elementwise_affine=False`), so no shipped `state_dict` key
  changes; there is a test for that.

### The T5 target stream: what is in the loss

`T5BatchProcessor` used to build the loss labels by overwriting **sentinels and EOS** with
`pad_token_id` so `ignore_index` would skip them. the consequence is worth stating plainly:
**the model was never trained to emit EOS**, and every sampler in this repo -- `sample_t5.py`,
`sample_audio_t5.py`, `sample_audio_t5_skipdecode.py`, `t5_service.py` -- terminates on EOS.
generation could only ever stop by exhausting `max_new`, and has for a year. the sampler was
reading a stop signal the trainer had removed.

the treatment now:

- **EOS is in the loss.** it is the one token the samplers depend on.
- **sentinels are out of the loss, by default and on purpose.** the k-th sentinel in a target
  stream is always `mask_token_start_id + k` -- a deterministic counter carrying no
  information about the data. training on it buys nothing and deflates the reported loss by
  padding it with free tokens. `T5BatchProcessor(train_on_sentinels=True)` gives the
  T5-canonical treatment (original T5 trains on the whole target) if you want to ablate it.
- **the range is derived, not hardcoded.** it used to be `mask_token_start_id + 100`, while
  the masker's own guardrail permits `vocab_size - mask_token_start_id` sentinels -- 1022 for
  the audio configs. sentinels 100..1021 fell through and *were* trained on, so the real
  policy was "sentinels are excluded, except the ones that aren't", which is worse than
  either policy. one definition (`max_spans`) now serves both.
- the decoder's start-of-sequence slot is spelled with `pad_token_id`, so
  `(decoder_input_ids != pad_token_id)` marked the whole first **column** invisible: nothing
  could attend to the start of the sequence. it did not NaN (torch 2.5.1's safe-softmax
  returns an all-zero row), it just silently contributed nothing.

### BLOCK MASKS FROM BOUNDS

`flex_masks.py` builds `flex_attention` `BlockMask`es from cheap conservative bounds,
without ever materializing a dense `[B, H, Q, KV]` mask. it knows nothing about any model:
it is about mask STRUCTURE -- prefix bounds, sliding windows, block-diagonal groups, and
their unions, intersections and key-space concatenations. those are the shapes that show up
in padded batching, packed multi-user prefill, prefix-bidirectional attention,
sliding-window attention and grouped/block-parallel decoding alike.

#### the contract: full is a SUBSET, partial is a SUPERSET

this is the whole reason the module can be cheap and still be correct. a `BlockMask` carries
two block lists and **they have opposite safety directions**:

| list | requirement | what happens if you get it wrong |
| --- | --- | --- |
| `full_kv_num_blocks` / `full_kv_indices` | must be a **SUBSET** of the truly-all-allowed blocks | flex **skips `mask_mod` entirely** inside a full block, so over-claiming FULL silently attends forbidden keys. this is the unsafe direction. |
| `kv_num_blocks` / `kv_indices` (partial) | must be a **SUPERSET** of every block containing any allowed element | flex evaluates `mask_mod` inside these, so an over-listed block costs kernel time and nothing else. under-claiming silently drops attention. |

the corollary is the thing worth remembering:

> **demoting a would-be-full block to partial is always safe.** it costs speed, never
> correctness, because `mask_mod` runs inside it and filters exactly.

so a builder does not need exact block occupancy. it needs a cheap LOWER bound on full and a
cheap UPPER bound on live, and the `mask_mod` -- which runs in-kernel, on registers, and
never touches HBM -- makes up the difference. that is what lets every function in the module
be `O(n_q_blocks * n_kv_blocks)` instead of `O(Q * KV)`.

two consequences that look like bugs and are not:

- a **sliding window** claims no full blocks by default. a kv block is all-allowed only if
  it sits inside *every* query's window, which needs `window >= block + (hi - lo)`; with the
  usual `window < block` that is impossible. pass `allow_full=True` with `key_all` when you
  genuinely have wide windows.
- the per-q-block union of windows is **not contiguous** once the bounds inside a block are
  spaced further apart than the window. the convex hull `[lo - window + 1, hi]` over-lists,
  and that is legal: a superset is exactly what partial must be.
  `test_gapped_window_union_is_a_legal_superset_not_a_bug` asserts the gaps are real, the
  hull covers them, and the reconstruction is still exact.

#### why this is not optional: the traffic

the obvious way to derive block occupancy is `any()`/`all()` over a materialized dense mask.
exact, structurally impossible to get wrong -- and bandwidth-pessimized in precisely the way
`flex_attention` exists to avoid. at a representative training shape (B=128, H=12, Q=640,
KV=512, BLOCK=128):

| description | elements | bytes |
| --- | --- | --- |
| dense `[B, H, Q, KV]` bool mask | 128 x 12 x 640 x 512 = **503,316,480** | **503.3 MB** |
| block occupancy, H=1 (partial + full bools) | 2 x 128 x 5 x 4 = **5,120** | 5.1 KB |
| the int32 CSR flex actually consumes (both orientations, partial + full) | | 50.2 KB |
| **block total** | | **55.3 KB** |

**9,102x**, per layer, per step. against the occupancy alone the ratio is the asymptotic
`BLOCK^2 * H / 2 = 128*128*12/2 = 98,304`; the CSR is what costs the rest. masks are built
with `H=1` and broadcast across heads, because every pattern in the module is a function of
(batch, query position, key position) only.

`mask_traffic_report()` computes those numbers rather than asserting them by hand, and
`test_mask_traffic_report_matches_the_readme_arithmetic` pins this table.

#### enforcement

- `lint_mask_traffic.py` bans dense-mask materialization two ways, because neither alone is
  sufficient. **statically**, an AST pass flags `create_block_mask` / `create_mask` /
  `_ordered_to_dense` and any `mask_mod` that subscripts a tensor with both a query and a key
  index; it is cheap and it cannot see through helper functions. **dynamically**,
  `AllocationAudit` is a `TorchFunctionMode` that watches every tensor produced inside a
  block and fails the moment anything `Q*KV`-shaped appears, no matter how it was spelled.
- `lint_attention_dtypes.py` is an AST pass over dtype-widening sites on the attention path,
  checked against `lint_allowlist_attention_dtypes.json` -- a data file in which every entry
  carries a **numerical** justification. a new widening site with no recorded reason fails
  the suite. it is a static pass and not a runtime assertion on purpose: a runtime dtype
  check would cost a graph break and a device sync on every step of every run forever, to
  catch a mistake that is made in the source at edit time.

both lints take their file set and allowlist set as parameters and run standalone:

```
uv run python lint_mask_traffic.py
uv run python lint_attention_dtypes.py
```

#### `BlockMask` is constructed directly

not via `create_block_mask` (it evaluates `mask_mod` over the whole `Q*KV` grid, and is not
dynamo-traceable in torch 2.5.1 -- `inspect.signature`) and not via
`BlockMask.from_kv_blocks` (which round-trips the CSR back through a block-level dense tensor
via `_ordered_to_dense` purely to transpose it, and runs per-call validation -- by the same
rule that keeps checks out of hot paths, that validation belongs in the equivalence test).
the q-orientation lists flex's backward needs are the packing of the transposed occupancy,
asserted bit-identical to torch's `_transpose_ordered`. measured on torch 2.5.1, building a
`BlockMask` this way inside a `torch.compile` region produces **zero dynamo graph breaks**,
so the mask build does not need an eager island at all.

#### the obvious next step, deliberately not taken

**the T5 encoder and decoder still build their padding and causal masks densely, and they
should not.** both are pure block structure -- a padding mask is `key_block_validity()`, a
causal mask is `prefix_blocks()` with `bound = q_idx`, and encoder-decoder cross-attention is
`prefix_blocks()` with an unbounded prefix -- so the whole family is expressible in the
primitives above with no new mechanism.

it is not done here. moving the model's attention onto `flex_attention` changes the numerics
(a different kernel, a different reduction order), changes the compile surface, and needs its
own before/after on real checkpoints. that is a reviewed piece of work of its own, not a
rider on the module that makes it possible. `flex_masks.py` ships tested and unused by the
model, which is the honest state of it.

### THE MODEL CONFIG SCHEMA

three things converged on `configs/`: `config_utils.py` reads every key **by value** and
raises `ConfigError` on missing/mistyped/out-of-range; `loader.merge_config` became strict,
so an unknown key is an error rather than a warning printed into a wall of startup spam; and
the model grew knobs (`attn_gate`, `attention_deux_norm`) that default to legacy behavior.
each of those is individually correct. together they are a trap: a shipped config that omits
a key either gets **rejected at load** or silently inherits a default nobody chose.

and it is a *class* of bug rather than an incident, because no diff shows it. two configs in
the same directory that look like siblings can declare different key sets, and the only place
that difference becomes visible is eight hours into a training run.

so there is now exactly one documented answer to "what is a model config":
`MODEL_CONFIG_SCHEMA` in `config_utils.py`. print it with:

```
uv run python -m config_utils
```

| key | type / allowed | default | in file? | notes |
| --- | --- | --- | --- | --- |
| `vocab_size` | int >= 1 | 50304 | **yes** | must cover every special id below |
| `num_layers` | int >= 1 | 4 | **yes** | a t5 config builds this many *encoder* blocks AND this many decoder blocks |
| `dim` | int >= 1 | 768 | **yes** | residual stream width; must equal `dim_head*headcount` |
| `dim_head` | int >= 1 | 64 | **yes** | |
| `headcount` | int >= 1 | 12 | **yes** | |
| `ff_mult` | int >= 1 | 4 | **yes** | feed-forward hidden width as a multiple of `dim` |
| `training_seqlen` | int >= 1 | 512 | **yes** | `loader` OVERWRITES this from the top-level `sequence_length`; a file where the two disagree is a file whose stated shape is a lie, and the test rejects it |
| `layerwisenorm` | one of `NORM_KINDS` | `"rmsnorm"` | **yes** | |
| `qknorm` | one of `NORM_KINDS` | `"dynamic_shape_rmsnorm"` | **yes** | |
| `lambda` | bool | `true` | **yes** | weighted skip connections |
| `is_t5` | bool | `false` | **yes** | decides which forward path runs, and therefore which other keys mean anything |
| `attention_deux` | bool | `false` | **yes** | never allowed to be implicit again; see below |
| `attention_deux_norm` | `none` \| `mean` \| `inv_sqrt_s` | `"none"` | **yes** | `none` is legacy and is what every existing checkpoint was trained with |
| `attn_gate` | `none` \| `sigmoid` | `"none"` | **yes** | `none` is bit-identical to the pre-gate model |
| `rotary_embedding_base` | int/float >= 1 | 1000 | **yes** | 1000, not 10000. deliberate. stated in every file precisely because a reader will assume it is a typo |
| `pad_token_id` | int >= 0 or null | `null` | if `is_t5` | absent/null on an AR config: `.bin` streams are unpadded and the model substitutes torch's `ignore_index` sentinel |
| `eos_token_id` | int >= 0 or null | `null` | if `is_t5` | |
| `mask_token_start_id` | int >= 0 or null | `null` | if `is_t5` | first id of the sentinel range |

**"required" means required in the FILE**, not required at read time -- `Hyperparameters`
supplies a default for every key, so at read time they all exist. a key is required-in-file
when letting it default would silently change what the run means, i.e. every knob that moves
the numbers. `dim_head*headcount == dim` is the one cross-key invariant and is checked too.

`validate_model_config()` reports **every** problem at once, not the first: fixing a config
one exception at a time is how a config ends up half-migrated, which is worse than
unmigrated because it looks done. it runs once, at startup, from `merge_config` -- it touches
no tensor and no device and is nowhere near a forward pass.

json has no comment syntax, so keys beginning with `_` (`_comment`, `_note`) are
documentation: carried in the file, ignored by the schema, dropped by the merge, never seen
by the model.

a fork that adds a module with its own keys calls `extend_schema()` with its own `Key`
entries rather than editing the table, exactly as `lint_attention_dtypes.py` takes an
additional allowlist file.

#### the two void-ablation configs

`configs/ascii_eos_model.json` and `configs/ascii_eos_model_rollouttest.json` both declared
`"attention_deux": false` and both got attention-II anyway, because the key was read by
presence rather than by value. **the value stays `false`.** that is what the files always
asked for and it is what makes the ablation an ablation; flipping them to `true` to match
what the runs actually did would bake the bug in permanently and destroy the comparison. each
file now carries a `_note` recording that any checkpoint bearing its `run_name` predates the
fix, was trained with attention-II **ON**, and is therefore not comparable to a fresh run of
the file.

#### one key, one default

`attention_deux` had **two** defaults: `Hyperparameters.model_config` said `True` while
`pgptlformer`'s own `cfg_flag(..., default=False)` said `False`, so a config file that
omitted the key got attention-II and a dict built in code did not. aligned to the model's
`False`, which is the value that decides what actually gets constructed.
`test_schema_defaults_match_the_loader_dataclass_defaults` now pins every key's default
against the dataclass, so this cannot recur silently.

### WILDCARD CONFIGS: a declared distribution instead of a literal

`wildcard.py`. design: `docs/wildcard-configs-and-wavelet-srvq.md` part 1.

A sweep used to cost one JSON file per point. Any config value may instead be a **wildcard**
-- a JSON object carrying exactly one `$`-key -- and the loader **resolves** every wildcard
into a concrete value at startup, before the merge and before the schema validator ever sees
it:

```json
{"$choice": ["haar", "cdf53", "cdf97"]}          uniform over an explicit set
{"$choice": ["a", "b"], "$p": [0.7, 0.3]}        weighted
{"$uniform": [0.05, 0.5]}                        continuous
{"$loguniform": [1e-5, 1e-1]}                    log-spaced (learning rates)
{"$intuniform": [6, 12]}                         integer, inclusive at both ends
{"$ref": "model_config.srvq.rounds"}             copy another resolved value
```

Anything that is *not* an object with a `$`-key is a literal and is left alone, so every
config shipped today passes through byte-identically. Wildcards may appear at any depth,
including inside `model_config.srvq` and inside lists.

**The seed is a GROUP seed, not a run seed.** `wildcard_group_seed` is a top-level
hyperparameter (`--wildcard_group_seed` overrides it), and every arm of one comparison states
the same number, so both arms draw the same value for every shared key. That is **blocking**
-- a paired design that removes whatever variance the drawn nuisance explains from the
per-pair estimate. It is *not* bias prevention: drawing a nuisance independently of the
treatment does not confound the treatment, it marginalizes over it, and per-run draws would
give an unbiased estimate of the arm effect averaged over the nuisance distribution. Blocking
is the right default because it is never worse in expectation and costs nothing to arrange;
**how much it buys here is unmeasured**, and the one real arm pair we have run suggests the
tokenizer is only weakly coupled to the arm (utilization 0.3576 -> 0.0544 base, 0.3637 ->
0.0514 mtp). Its cost is that the nuisance x arm *interaction* becomes estimable only by
deliberately running all the blocks.

Draw order is canonical (depth-first, keys sorted), and each site's RNG is seeded from
`sha256(group_seed, pointer)` -- a `random.Random`, explicitly **not** torch's global
generator, which the trainer also consumes. Per-site seeding is what makes the arms agree
even when one of them wildcards something the other does not have (`mtp` sorts before
`srvq`, so a single shared stream would desync every later draw).

**Validated twice.** After resolution the concrete config goes through the ordinary
`validate_fork_model_config`. And at *declaration* time every value a wildcard can produce is
checked against the same `Key` table: each `$choice` candidate individually, and for the
continuous forms the range **endpoints** (every distribution here is supported on the closed
interval `[lo, hi]`, so endpoints in-schema is exactly every drawable value in-schema). So
`{"$choice": ["haar", "cdf53", "banana"]}` and `{"$uniform": [0.9, 1.0]}` on a key bounded at
`0.999999` both fail when the config is written, not on the unlucky run.

**Persistence.** A run whose config had wildcards writes two files into `logs/<run_id>/`:

```
resolved_config.json    the fully concrete config -- RUNNABLE AS IS, feed it back to
                        --config_file and it reproduces the run with nothing left to draw
resolution.json         {group_seed, source, resolutions: [{pointer, spec, value,
                        group_seed}, ...]} -- so "which value did run 7 get" is a grep and
                        "every run that drew cdf97" is a filter over runs, rather than a
                        filename convention nobody maintained
```

`tests/test_wildcard_configs.py` asserts the fixed point the design doc names as the
acceptance criterion: resolve -> write -> re-load -> resolve again is identical, with no
wildcards left.

This is **not** a scheduler, a search strategy, or a stopping rule. It draws values and
writes down what it drew; anything smarter would consume these logs and is a separate thing.

### MTP: joint multi-token-prediction pretraining (experimental)

`mtp_head.py` bolts a block-MTP head onto the T5 decoder for joint pretraining, transplanted from the KV-block MTP drafter in Dash-Crystal/SpeculativeDecoding and de-distilled (no frozen teacher: hard-label CE only, no centroid routing -- at vocab 2048 the shared dense `tokenpicker_head` IS the centroid table). at every anchored decoder position the head predicts targets t+1..t+K in one parallel forward: slot embeddings mark the future offset, one attention layer owns a small K/V window over recent decoder states (zero-init output gate, starts residual-neutral), and the remaining layers are Q-only -- they *borrow* the post-qknorm post-rotary K/V straight out of designated trunk decoder blocks. per-slot CE is decayed exp(-k/gamma) and added to the main loss with weight alpha, so the gradient flows into the trunk: deepseek-v3-style auxiliary densification, but on drum and bass. train it with `configs/mformer-t5-mk2-mtp.json`. the head is also shaped correctly to serve as a self-speculative drafter for `t5_service.py` decode later; that decode loop is not written yet. get in touch if you beat me to it.

#### the tinystories->latex experiment (2026-07-23, 1x H200)

to measure MTP on a real learnable task without waiting for audio data: `data/prepare_tinystories_latex.py` renders 200k tinystories snippets through actual pdflatex into 128x30 1-bit rasters (16 bytes/row = 480 image tokens, ids 256..511), and the T5 learns text -> picture-of-that-text (`data_format: "paired_npz"`, see `configs/tinystories-img-*.json`; `sample_image_t5.py` renders what the model draws -- it genuinely learns 6pt computer modern typography as pixels).

**THE LOSS NUMBERS BELOW ARE INVALIDATED. do not cite them.** (audit 2026-07-24.)

| run | step_avg | peak mem | "main loss" @2000 | mtp loss @2000 |
|---|---|---|---|---|
| base trunk | 173.8 ms | 7.4 GiB | ~~0.0091~~ | -- |
| + MTP head (dense masked SDPA) | 233.6 ms | 9.9 GiB | ~~0.0096~~ | 0.0356 |
| + MTP head (`attn_impl: "decomposed"`) | 416.4 ms | 18.3 GiB | ~~"loss-equivalent"~~ | 0.0421 |

why: `pgptlformer.py` folded `alpha * mtp_loss` into the returned `loss` before returning it, and the trainer detached *that* into the column labelled "main loss". the base run, having no MTP head, logged pure main CE. **the two columns were not the same quantity.** with alpha 0.2 and mtp 0.0356, `0.2 * 0.0356 = 0.00712`, so the MTP arm's true main CE was around 0.0025 against the base's 0.0091 -- if anything a large *improvement*, reported as "+0.0005, unharmed". the sign of the headline result was wrong and nobody could see it because loss was the only instrument.

the step_avg and peak-mem columns are unaffected by that bug and stand, with one caveat noted below: the 416.4 ms figure is not a like-for-like measurement (see the dtype confound).

these runs also carried two other handicaps, both fixed and neither re-measured:
* **anchor selection was frozen.** `torch.topk` over a 0/1 validity vector is deterministic, so the same 160 of ~480 valid positions were anchored on every step of every epoch, and 63 of the first 64 were the lowest indices -- the top third of the raster. the MTP objective never saw most of the picture. measured, at the tiny test shapes: 64 of 199 valid positions ever anchored, the same set every step. the fix is a static-shape random subsample; measured coverage after it is 199/199 positions with per-position counts 102..154 against 129 expected. "loss-equivalent" was measured under the old handicap.
* **validation ran on training data.** `val_loader = train_loader`, sharing the mutable permutation cursor.

**re-running these three arms with the corrected instrumentation is the outstanding work.** the tables are left in place, struck through, rather than replaced with invented corrections.

two hard-won footnotes from the original run, both still true: (1) `.float()` does NOT protect exact math inside an autocast region -- autocast re-downcasts matmul inputs, which silently degraded the logsumexp merge until it was wrapped in `autocast(enabled=False)`. (2) torch 2.5.1 inductor miscompiles the fused cast+matmul backward of the chunk-lse at batch 32 (CUDA illegal memory access); routing the lse through `torch.utils.checkpoint` dodges it.

#### the dtype confound in the 1.8x figure (2026-07-24)

"1.8x slower" was not a dense-vs-decomposed measurement. the dense arm ran under `autocast(bfloat16)`. the decomposed arm did `autocast(enabled=False)` + `.float()` and computed QK^T, softmax **and** PV in fp32 -- the entire own-layer path, which has no logsumexp merge and therefore no numerical reason to be upcast at all. the post-mortem charged ~10% of the gap to fp32; the actual exposure is the whole attention of both head paths.

so `233.6 ms vs 416.4 ms` is substantially bf16-vs-fp32 and should not be read as an architecture result. the requirement -- 16 bits per weight and 16 bits per activation on both sides of the comparison -- was violated on one side. `lint_attention_dtypes.py` now enforces it statically (see below), and `bench_mtp_arms.py` runs every arm under one autocast dtype and asserts it.

#### the flex_attention arm (2026-07-24, the RIGHT mechanism)

`attn_impl: "flex"` expresses both head masks directly to `torch.nn.attention.flex_attention` as block masks -- one fused block-sparse kernel per layer, no gathers, no merge, differentiable lse. fourth matched 2000-iter run:

| run | step_avg | peak mem | notes |
|---|---|---|---|
| base trunk | 173.8 ms | 7.4 GiB | |
| + MTP dense | 233.6 ms | 9.9 GiB | reference |
| + MTP decomposed | 416.4 ms | 18.3 GiB | hand-rolled trick; see the dtype confound above |
| + MTP **flex** | **242.2 ms** | **9.9 GiB** | ~even with dense (+3.7%), identical memory |

flex's first-batch loss was bit-identical to dense (9.34530258178711). the sibling repo's "FlexAttention: bwd crash via eager fallback" rejection does not reproduce here: compiled flex fwd+bwd is clean in torch 2.5.1 at these shapes. these step_avg numbers predate the block-mask rewrite and need re-measuring with `bench_mtp_arms.py`.

why flex only tied dense despite skipping blocks: `create_block_mask` is not dynamo-traceable in 2.5.1, so the data-dependent masks were rebuilt per microbatch in an eager island at ~7 ms -- the kernels won ~5 ms and the mask build spent it. an arithmetic `BlockMask` builder written to dodge that measured 10 ms instead (tiny-op launch overhead), and was wrong twice before it was fast enough to lose. **that whole cost structure no longer applies** -- see below; the arm needs re-measuring.

**what the block mask is built from now.** the two arithmetic builders failed in two different ways -- v1 declared blocks full across the pad boundary and silently attended padding; v2 assumed the per-q-block union of canonical windows is contiguous, which it is not once anchor spacing exceeds W. both were "verified" by a `to_dense` equivalence test that **did not exist in the repository**; the claim was prose.

the fix is not more careful arithmetic and it is certainly not deriving the block structure from a materialized dense mask (an earlier version of this audit did that -- exact, and bandwidth-pessimized in precisely the way flex exists to avoid; see the traffic table below). it is `BlockMask`'s **asymmetric safety property**, which is now stated in full in **[BLOCK MASKS FROM BOUNDS](#block-masks-from-bounds)** above and lives in the trunk: `full_kv_*` must be a SUBSET of truly-all-allowed blocks, `kv_*` a SUPERSET of any-allowed, and demoting full to partial is therefore always safe. read that section first; everything below assumes it.

under that contract **v2's non-contiguous own-window hull was not a bug at all**: a contiguous hull over a gapped union is a legal superset. the entire failure mode becomes unrepresentable rather than something a test has to catch.

`flex_masks.py` is that builder. it is **model-agnostic** -- it imports nothing from `mtp_head.py`, knows nothing about anchors or slots, and now lives in the public trunk precisely because it makes sense with no MTP anywhere in the picture. MTP's masks are then just a composition of its primitives:

```
borrow = prefix(bound=anchor_per_q, valid=dec_pad)
own    = window(bound=anchor_per_q, W, valid=dec_pad)  ++  block_diagonal(group=K)
```

anchors are already sorted ascending and each 128-row q block spans exactly 32 whole anchors, so the per-q-block bound range is a **strided gather**, not a reduction. total work is O(n_q_blocks · n_kv_blocks) per batch element plus one O(B·T) pass over the padding mask.

**the traffic, at the real shapes** (B=128, H=12, Q=A·K=640, T=512, computed by `flex_masks.mask_traffic_report`, asserted in `tests/test_flex_masks.py`, and printed by `bench_mtp_arms.py`):

| mask | tiles | dense `[B,H,Q,KV]` | dense `[B,Q,KV]` | block occupancy + CSR | ratio |
|---|---|---|---|---|---|
| borrow (Q=640, KV=512) | 5x4 | 503,316,480 B = 503.3 MB | 41.9 MB | 5,120 bools + 50,176 B = **55.3 KB** | 9,102x / 759x |
| own (Q=640, KV=1152) | 5x9 | 1,132,462,080 B = 1132.5 MB | 94.4 MB | 11,520 bools + 106,496 B = **118.0 KB** | 9,596x / 800x |
| both, per microbatch | | 1635.8 MB | 136.3 MB | **173.3 KB** | 9,438x / 787x |

the masks depend on anchors and padding, which are per-batch and not per-head, so they are built at H=1 and broadcast -- the `[B,Q,KV]` column is what a head-agnostic dense mask would actually have cost, the `[B,H,Q,KV]` column what a naive one would. either way it is the same traffic class the repo's own post-mortem blamed for killing the decomposed path (503M-element scatter-adds). the remaining non-block-scale work is the O(B·T) = 65,536-bool key-validity reduce and a 640-element bound gather. `lint_mask_traffic.py` enforces this mechanically, two ways: an AST pass that flags `create_block_mask`/`create_mask` and any `mask_mod` subscripting a tensor with both a query and a key index, and an `AllocationAudit` (`TorchFunctionMode`) that fails if any tensor built during the mask construction exceeds a block-scale budget. both have planted-violation tests. measured on the real head at test shapes: largest tensor during `block_masks()` is **512 elements**, against 262,144 for the dense own mask it replaces.

**the eager island is gone.** the ~7 ms island existed because `create_block_mask` is not dynamo-traceable in 2.5.1 (`inspect.signature`); direct construction traces with **zero dynamo graph breaks**, so the whole mask build now lives inside whatever compiled region the head is already in. why that works, and why `BlockMask.from_kv_blocks` is bypassed as well, is in the trunk section. what is MTP-specific: `mtp.flex_mask_build` and `mtp.flex_mask_compile` are **deleted**, and a config still carrying them is rejected by `model_schema.validate_fork_model_config` rather than silently ignored -- there is no eager island left to configure and no arithmetic-vs-`create_block_mask` choice left to make. both borrow layers share one `BlockMask` (same anchors, same padding), built once per step rather than once per layer.

**caveat i cannot close here.** inductor's `flex_attention` lowering is CUDA-only in torch 2.5.1 (`LoweringException: AssertionError: Torch not compiled with CUDA enabled`), so this machine can verify dynamo tracing and numerical equivalence but *not* that the fused kernel is produced or how fast it is. `bench_mtp_arms.py --preset h200` is what settles that.

the equivalence test exists now and passes on cpu in 0.4 s. the generic primitives are pinned by `tests/test_flex_masks.py` (37 tests: prefix, window, block-diagonal at eight group sizes including ones that do not divide the tile, union/intersection/concatenation, pad boundary, gapped union, ragged lengths, and both safety directions against a dense reference built *in the test*). the MTP composition is pinned by `tests/test_flex_block_mask_equivalence.py` over 40 seeds crossed with a `real_len` sweep that walks the padding boundary through every position inside a block -- measured over-listing across that sweep: **0 blocks**, i.e. the conservative bounds happen to be tight at these shapes. worth knowing: in torch 2.5.1 `BlockMask.to_dense()` is **block**-level, not element-level.

`tests/test_dense_flex_parity.py` pins the two surviving arms numerically: fp32 on cpu, max `|grad_dense - grad_flex|` = **3.166e-08** against gradients of magnitude 5.0e-02, across every parameter.

#### why the trick could not help here (2026-07-24, revised)

the earlier version of this section claimed "the trick can't help here" on three legs. that was over-generalized -- it is a claim about a family of shapes, argued from measurements at one. what the *code* shows is narrower and much stronger, and it does not need a benchmark at all:

**the decomposition saved literally zero attention FLOPs, by construction.** in the deleted `attn_borrowed_decomposed`, every query computed `o_c` and `lse_c` for **every** full chunk and then neutralised the non-qualifying rows *afterwards* with `torch.where(qual, lse_c, -inf)` -- static shapes, no data-dependent slicing, and therefore no work skipped. total key-work per query was `3 * 128` (full chunks) `+ 128` (partial chunk) `= 512`, which is exactly the dense key count at T=512. the trick traded away the sparsity it existed to exploit in return for static shapes, and then paid for gathers and an lse merge on top. that is not a shape-dependent result; it is what the loop does.

of the three original legs, only one carries weight:

* **leg 2 (Amdahl) stands and is the argument.** profiled compiled dense-MTP microbatch = 48.7 ms device time, all attention 13.7 ms (28%), the head's attention ~5.5 ms = 11%. a *free* head attention buys 1.13x. the sibling repo's bias+attention was 52% of their step, ceiling 2.1x. same trick, different denominator -- and their denominator is why it worked there.
* **leg 1 (backend) measures the sibling repo's problem, not ours.** math-backend + dense per-head bias = 234.9 ms, the same bias on the mem-efficient kernel = 61.8 ms, their decomposition = 55.2 ms. that is a real and useful finding *for them* -- in torch 2.5.1 the mem-efficient kernel serves their per-head float bias, and re-routing the bias is a bigger and simpler win than decomposing. it says nothing about whether decomposition helps a path that was never on the math backend.
* **leg 3 (scale) used a denominator no kernel reaches.** "a borrow layer is 32 GFLOP = 0.03 ms of H200 compute but measures 0.42 ms, therefore 93% overhead" divides by *peak* bf16 throughput, which no masked attention kernel at S=512 with these tile shapes comes near. the 0.42 ms measurement is real; the 0.03 ms it is compared against is not an achievable target, so the "93% overhead" figure is not meaningful. what survives is the unremarkable observation that at S=512 there is nothing O(S^2) large enough to be worth attacking.

post-mortem of the slowdown itself (profiled per component, eager isolation) -- the mask-free flash calls were never the problem (3 chunk SDPAs: 0.17 ms, against 0.42 ms for the whole dense masked layer). the cost was the gather-then-einsum machinery: per-anchor windows duplicated context K/V 40x (borrow) / 20x (own) into ~1 GiB gathers, doubled by `.float()`, doubled again by einsum's permute-to-bmm copies, and paid back in backward as 503M-element atomic scatter-adds. measured: piece-B 13.8 ms and decomposed-own 8.3 ms against sub-ms dense kernels. FLOP-right, bandwidth-catastrophic: fused attention kernels exist to avoid exactly that. **none of these numbers had a script behind them in the repo; `bench_mtp_arms.py` is that script now, and re-running it is outstanding work.** the aten flash kernel does return lse for free but marks it non-differentiable, so it cannot legally feed the merge weights -- which is why flex_attention, with its differentiable lse, is the right expression of the idea and the hand-rolled version is deleted.

#### measuring MTP by something other than loss (2026-07-24)

the contaminated-main-loss bug survived four commits because loss was the only instrument, and one scalar per step cannot say *where* an auxiliary objective's gradient went. `mtp_instrumentation.py` adds per-parameter-group gradient and Adam-state telemetry:

groups: `embedding` (shared), `unembed` (shared `tokenpicker_head`), `encoder`, **`decoder_borrowed`** (blocks 2 and 5), `decoder_other` (the control), `mtp_head`. the borrowed/non-borrowed split is the experiment: those are the only trunk blocks the head's attention gradient reaches directly, so a with/without difference concentrated there is the mechanism working, and a difference spread evenly is the shared embedder and unembed doing it instead. the groups are asserted to partition the parameters exactly -- per-group norms that do not sum to the total make the whole instrument useless.

per recorded step, per group: gradient L2 and its share of the total; `exp_avg` and `exp_avg_sq` norms; the effective update magnitude `||m / (sqrt(v) + eps)||` and the mean elementwise signal-to-noise ratio Adam actually steps on. output is JSONL; `analyze_grad_groups.py` diffs two runs.

**but a scalar per group per step is not the record.** two runs can carry identical `||grad||` while adapting completely different subspaces, and one number cannot tell them apart. because the reductions are fused into the optimizer's own kernel (below) they are nearly free, so they are not collapsed: the JSONL keeps the per-group scalars every existing figure reads, and a **sidecar `<run>_arrays.npz`** carries the vectors. `mtp_instrumentation.load_run(path)` returns `(header, steps, arrays)`, and the layout is written into the JSONL header under `"arrays"` so a consumer never has to guess it:

| array | shape | what it is |
| --- | --- | --- |
| `tensor_acc` | `(n_records, n_tensors, 11)` | **per TENSOR, not per group** -- the per-tensor reductions that the group totals are merely the sum of. `encoder` is ~40 tensors indexed by depth, so every series is a depth x step *field* rather than a line. columns in `acc_columns`; `tensor_names` / `tensor_group` / `tensor_numel` name the axis |
| `hist` | `(n_records, n_groups, 4, 64)` | full log2-spaced **bin counts** for `|m|`, `v`, `|u|`, `|theta-theta_0|` -- the distributions themselves, not three quantiles off them. edges in `hist_log2_lo` / `hist_log2_hi`; the JSONL's p50/p90/p99 are recovered from exactly these counts |
| `sketch` | `(n_records, n_groups, 3, 64)` | count-sketch of the `grad` / `update` / `drift` **direction**, into a basis seeded from the parameter NAME. identical architecture in both arms means an identical basis, so the two runs' directions live in one shared 64-dimensional space and their angle per group per step is directly measurable |
| `row_acc` | `(n_records, n_tensors, 5, 6)` | **the row axis** -- `norm(dim=-1)` of `grad` / `update` / `exp_avg` / `exp_avg_sq` / `drift` (`row_stats`), summarized per tensor by `row_acc_columns` = `row_max`, `row_min`, `row_sum`, `row_sumsq`, `rows_below_frac_rms`, `n_rows`. for a `[out, in]` weight a row is an **output neuron**; for the 4-D srvq codebook the leading axes are flattened in C order so a row is one **code vector**; a 1-D parameter has no row axis and reports `n_rows == 0` with zeroed columns |
| `row_hist` | `(n_records, n_tensors, 5, 64)` | the row-norm **distribution** per tensor, as log2 counts of `r_i / rms(r)` over `[-20, +4)`. relative to the tensor's own rms so the bins are scale-free and comparable across tensors, layers, arms and steps; bin 0 is the underflow bin and holds every exactly-zero row. any quantile and any relative-threshold starved fraction is recovered from these counts host-side |
| `noise` | `(n_records, n_tensors, 2)` | the gradient noise scale's two inputs: `sum_i |g_i|^2` over the gradient-accumulation micro-steps, and `|g_bar|^2` of the accumulated gradient. `noise_microbatches` records k per record |

every array `X` also carries an int64 `X_step` of the same length: the families have their own intervals (`instrument_row_every`, `instrument_noise_every`), so the record axes are not all the same length and **position is not an index** -- align on `X_step`.

that supports depth x step fields, distribution-over-time, and cross-run trajectory geometry. a few MB per run; nothing is thrown away to keep the file small.

**seven more families, each switchable on its own** (they do not cost the same thing, so one switch for all of them would be a lie):

| flag | columns | what it answers | cost when ON |
| --- | --- | --- | --- |
| `instrument_drift` | `drift_l2`, `drift_rel` | how far each group has actually *moved* from init -- parameter adaptation, which a gradient norm does not measure (a large gradient that keeps reversing moves nothing) | **4 bytes per parameter of device memory, permanently**: an fp32 `theta_0` snapshot, kept on the parameters' own device. pinned host would mean moving the snapshot across pcie every recorded step, which is the one thing this module exists not to do; bf16 would cancel catastrophically early, when `||theta_t - theta_0||` is small against `||theta_0||` and bf16's 8 mantissa bits are exactly the ones being subtracted. `||theta_0||` per group is in the JSONL **header**, so `drift_rel` is reconstructible without the snapshot. per step: one subtract and one square-sum on a `theta` the fused kernel has already loaded |
| `instrument_alignment` (+ `instrument_align_every`) | `grad_cos_main_mtp`, `grad_ratio_mtp_main`, `grad_main_l2`, `grad_mtp_l2` | the decisive one: is the auxiliary task *helping or fighting* the trunk, and most pointedly in `decoder_borrowed` | **a second backward.** the one family the fusion cannot help -- it is not a bandwidth problem -- so it gets its own interval knob and is reported separately below |
| `instrument_quantiles` | 4 log2 **histograms** per group (`|m|`, `v`, `|u|`, `|drift|`) in the npz; `exp_avg_abs_p50/p90/p99`, `exp_avg_sq_p50/p90/p99` recovered from them in the JSONL | whether MTP changes **which** parameters adapt rather than how much in aggregate -- a norm collapses exactly that, and three quantiles collapse most of what is left | one arithmetic bin index + one `scatter_add` per stat, in the same kernel. **this replaced `torch.quantile`, and it is both cheaper and more faithful than what it replaced**: the old path sorted (O(n log n), unfusable) *and* subsampled on a stride to stay under a 2\*\*24-element limit |
| `instrument_effective_step` | `eff_step`, `param_l2`, `lr_mean` | `lr * ||m/(sqrt(v)+eps)|| / ||theta||` -- the fraction of itself a group moves per step | one extra square-sum on values already in registers |
| `instrument_sketch` (+ `instrument_sketch_every`) | per-group count-sketch of the `grad` / `update` / `drift` direction, k=64, in the npz | **cross-run trajectory geometry.** two arms with the same architecture project onto the same name-seeded basis, so their directions are directly comparable in one 64-dimensional space: angle between arms per group per step, and how that diverges over training. a norm cannot express any of it | **1 byte per parameter of permanent device memory** (the int8 sign vector) plus one strided reduction per sketched quantity. the hash is `i mod k` precisely so the sketch is a reshape-and-sum rather than a scatter, and no index tensor is ever materialized or read |
| `instrument_rows` (+ `instrument_row_every`) | `row_spread_*`, `row_starved_*`, `row_starved_rms_*` per group in the JSONL (5 quantities each); the per-TENSOR `row_acc` / `row_hist` in the npz | **the only family here that is not elementwise.** every other column is invariant to permuting a tensor's elements, so a starved-NEURON population -- structure in the row index -- is invisible to them *in principle*. measured: `evidence/aurora-neuron-death/` records ground-truth row spread differing **15-25x** between Muon and Aurora while the only telemetry column that moved, `exp_avg_abs_p99/p50`, differed 2.0-2.5x and only after step 125 | one row sum-of-squares per quantity on values the update kernel has already loaded, then every summary and the histogram **batched across the five quantities at once** (they share the parameter's shape, so they stack into one `(5, n_rows)` matrix). taking them per quantity instead cost 1.16x a step at 198 tensors -- not arithmetic, kernel launches |
| `instrument_noise_scale` (+ `instrument_noise_every`) | `noise_g2`, `noise_tr_sigma`, `noise_b_simple`, `noise_grad_sq_micro`, `noise_grad_sq_full` per group | **critical batch size**, `B_simple = tr(Sigma)/|G|^2` (McCandlish et al. 2018, arXiv:1812.06162 eq A.2), from the two batch sizes this trainer already computes: the micro-step gradient (device batch) and their mean (the accumulated batch). this is what makes a compute-matched architecture comparison interpretable -- two arms with different noise scales want different batch sizes, so equal-batch is not equal-treatment | it needs the **microbatch** gradients, which the trainer never materializes (every backward adds into `p.grad`), so they are recovered by differencing `p.grad` against a snapshot: **4 bytes per parameter** of device memory and three passes over the gradient per micro-step, on recorded steps only. requires `batch_size > device_batch_size`; **refuses to start** otherwise |
| `instrument_stable_rank` (+ `instrument_rank_every`) | `stable_rank_update`, `stable_rank_drift` (JSONL: mean over the group's 2D weights; npz: per tensor) | `||A||_F^2 / ||A||_2^2` -- is the auxiliary objective causing **low-rank or high-rank** adaptation. a structural number, not a magnitude | two matvecs per 2D weight per step, against a power iterate **persisted across steps** so one iteration per step tracks rather than restarts. the priciest fused family; hence its own interval |

five things about those that are easy to get wrong and are therefore done explicitly:

* **the row axis is `dim=-1` and nothing is transposed.** for a `[out, in]` weight that makes a row an output neuron, which is the axis the neuron-death claim lives on: a Muon polar factor of a tall matrix is orthonormal in its *columns* and says nothing about its rows. every 2-D parameter here is an `nn.Linear`-style `[out, in]`, and the module does **not** guess an orientation from the shape (that would silently relabel every square weight) -- it records each tensor's shape in the header instead. the >2-D case is flattened to `(-1, shape[-1])`, so the srvq codebook's rows are its **code vectors** and a dead row there is a dead code, which is the collapse mode `srvq.py` already fights. 1-D parameters have no row axis and say so with `n_rows == 0`, rather than duplicating a norm `tensor_acc` already carries.
* **`B_simple` is not `B_noise`, and the difference is stated rather than approximated.** `B_noise = tr(H Sigma)/(G^T H G)` needs a Hessian-vector product against *each* microbatch gradient -- k retained graphs and k double-backwards per recorded step -- which this trainer cannot do without becoming a different trainer, so it **is not computed**. `B_simple` is what the paper itself reports for the same reason and equals `B_noise` exactly when `H` is a multiple of the identity. the per-step `|G|^2` and `tr(Sigma)` are unbiased and either can come out **negative** on one step (they are a difference of two noisy squared norms); the estimator is the ratio of the time-*averaged* numerator and denominator, which is what `analyze_grad_groups.py` forms, and never a mean of the per-step ratios -- `E[x/y] >= E[x]/E[y]`. what it is biased by: the derivation wants **independent** draws, and whether the micro-steps are depends on which loader is running. `paired_loader` takes disjoint slices of a fresh permutation, i.e. sampling without replacement from N=200k -- the paper's own footnote-6 case, a correction of order `B/N ~ 1e-4`, negligible. the **T5 curriculum** path draws one bucket distribution per optimizer step and shares it across the micro-steps, holding the span-corruption difficulty fixed within a step. the **AR `.bin`** loader hands out consecutive windows of one token stream, so micro-steps are adjacent text. in both of those the bias is one-signed: correlated micro-steps look more alike than independent ones, so `tr(Sigma)` and `B_simple` come out **low**, never high. it is the noise scale of the *total* training gradient (z-loss and MTP included) at *this* learning rate, and bf16 autocast noise inflates it slightly.

* **the alignment split must not change the training.** on a single-gpu recorded step the trainer calls `backward_with_alignment()` instead of `losses.total().backward()`; it takes `autograd.grad(main + z)` and `autograd.grad(alpha*mtp)` and puts their **sum** in `p.grad`. if that sum were not the gradient plain `backward()` produces, the instrumented arm would train differently from the uninstrumented one and the whole comparison would be void -- so it is asserted on the **whole gradient vector**, at `1e-5` relative L2 (it measures ~1.6e-7). a per-parameter assertion used to sit beside it and it was chasing fp32 reassociation: "backward of a sum" and "sum of two backwards" summate in different orders, and a scalar fed by an enormous sum-reduction (`decoder.N.learnedlambda`) lands ~1e-5 apart for that reason and no other. that is not a finding and it is no longer defended with a tolerance. the split is **two** backwards, not three, so any non-mtp auxiliary term (z-loss, coefficient 1e-4) rides with `main`; that is stated rather than hidden. under gradient accumulation the mtp component is accumulated **per parameter** across micro-steps, because `cos(sum a_i, sum b_i)` is not any function of the per-micro-step dots -- the first version summed squared norms and reported the cosine of a gradient no optimizer ever saw.
* **alignment is single-process only.** `autograd.grad()` does not fire the `AccumulateGrad` hooks DDP installs, so under ddp the all-reduce would simply not happen. the trainer detects `world_size > 1`, prints, and disables it rather than silently desyncing the ranks. a reconciled multi-rank cosine was built and then removed: `ddp_run` is `false` in all twelve shipped configs and every experiment here is a single H200, so it was carefully tested machinery over a path nothing runs -- and its only lasting product was one test that failed about one full-suite run in five.
* **the lr is read per `param_group`, at record time.** this trainer runs four optimizers at four different lrs (embedding 0.3 vs matrices 0.02 in the tests) and a scheduler rewrites `pg["lr"]` in place every step, so a single global lr would be wrong by more than an order of magnitude and a cached one would report the lr the run started with. the numerator is `|| lr .* u ||` -- each parameter's update scaled by *its own* lr -- and `lr_mean` (numel-weighted) is emitted beside it so a group straddling two optimizers is visible as such.

two results that fell out of the tests and contradict things said elsewhere in this readme: (1) `decoder_other` is **not** free of MTP gradient. `borrow_layers` is `{1, 3}` and block 0 sits *below* block 1, so the head's gradient reaches the non-borrowed blocks through the residual stream that feeds the borrowed blocks' K/V -- "the only trunk blocks it reaches **directly**" is right, "the only ones it reaches" is not. (2) `mtp_head` has `grad_main_l2 == 0` exactly (the main CE does not reach it), so its `grad_ratio_mtp_main` is EPS-limited garbage; read `grad_main_l2` beside it, and the plotter drops ratio points whose main norm is zero.

**bitsandbytes:** `Adam8bit`'s moments are 8-bit blockwise-quantized. reading those bytes as values yields plausible-looking garbage, so the module does not: it dequantizes via bitsandbytes' own `dequantize_blockwise` with the optimizer's stored absmax and qmap, and **raises** rather than guessing if the state is not the shape it expects. **an instrumented run does not hit this path at all** -- `grad_instrument_every > 0` builds `FusedInstrumentedAdam`, which is fp32 by construction, so the optimizer-state columns are already exact and `instrument_fp32_adam` only affects uninstrumented runs. bitsandbytes has no macos wheel, so the bnb branch is exercised on the H200 and the fp32 branch is what the cpu tests cover.

**cost, and how it got there.** the instrument used to make a *second* pass over `theta, grad, m, v` after the optimizer had already read them, and the quantiles made a third with a sort in it. every one of these metrics is **memory-bound, not compute-bound**, so that second pass was pure extra bandwidth buying arithmetic that is free once the values are loaded. so Adam is now written in source -- `FusedInstrumentedAdam`, a `torch.compile`d function, formula for formula `torch.optim.Adam` -- and **every reduction is taken inside the update kernel while the values are still in registers**. extra FLOPs replace extra traffic.

* **which optimizer an instrumented run uses**, stated rather than implied: `grad_instrument_every > 0` swaps all four optimizers to `FusedInstrumentedAdam`, which means fp32 optimizer state instead of bnb's 8-bit. **the price of the instrument being cheap is memory, not time.** an uninstrumented run is untouched and still gets `bnb.optim.Adam8bit`. the fused optimizer reproduces `torch.optim.Adam`'s parameter trajectory over five steps to `<1e-6` relative L2 (`test_fused_adam_matches_torch_adam_trajectory`) -- correctness is not negotiable for speed.
* disabled (`grad_instrument_every: 0`, the default) the trainer holds `None` and every call site is a python identity test -- zero tensor work, zero transfers.
* **zero host-device syncs in the enabled path**, and proven rather than asserted: every compiled arm of `bench_instrumentation.py` runs one step inside `torch.cuda.set_sync_debug_mode("error")`, which raises on any implicit synchronization -- `sync check [cheap_all]: clean`. and the "clean" is evidence rather than the absence of a check, because the same guard is immediately given a **positive control** (a deliberate `.item()`) and has to raise on it. `emit()` sits deliberately outside the region -- emit *is* the one transfer, by design.

**measured on the H200**, `bench_mtp_arms.py --preset h200` shapes (B=32, T=512, dim=768, 6 layers; **171,958,287 parameters in 198 tensors**), `every=1` so *every* step is recorded, cuda-event timed, median of 15 iterations after 4 warmups. **each arm runs in a fresh subprocess** -- measured in one process the `drift` arm read 1.96x while the optimizer step it was blamed for measured 20.3 ms against `core`'s 21.2 ms, i.e. the number was about the order the arms ran in, not the family.

| recorded step, `every=1` | compiled ms | vs base | **eager** ms | vs base |
| --- | --- | --- | --- | --- |
| uninstrumented (bnb Adam8bit -- the trainer's real baseline) | 148.10 | **1.00** | -- | -- |
| fused fp32 Adam, sink unarmed (no instrument) | 136.06 | **0.92** | -- | -- |
| core (grad + Adam state, per tensor) | 149.94 | **1.01** | 164.75 | 1.11 |
| + drift | 148.29 | **1.00** | -- | -- |
| + effective step | 145.21 | **0.98** | -- | -- |
| + histograms (4 x 64 log2 bins per group) | 164.86 | **1.11** | 216.56 | 1.46 |
| + direction sketch (k=64) | 155.74 | **1.05** | 182.14 | 1.23 |
| + stable rank (per 2D weight) | 154.38 | **1.04** | 178.38 | 1.20 |
| **all four cheap families at once** | **172.28** | **1.16** | 268.24 | 1.81 |
| + alignment (the second backward), every step | 232.67 | **1.57** | -- | -- |
| everything, alignment every step | 266.32 | **1.80** | 370.97 | 2.50 |

the row family was measured later, on the same shapes and the same script (a fresh baseline run, so its `core` is 146.81 rather than 149.94 -- read the ratios, not the milliseconds, across the two tables):

| recorded step, `every=1` | compiled ms | vs base | vs `core` |
| --- | --- | --- | --- |
| uninstrumented (bnb Adam8bit) | 145.89 | **1.00** | -- |
| core | 146.81 | 1.01 | **1.00** |
| + rows | 157.64 | 1.08 | **1.07** |
| + rows + drift (so the drift rows exist too) | 159.45 | 1.09 | **1.09** |
| all four cheap families | 170.90 | 1.17 | 1.16 |
| **all four cheap families + rows** | **184.75** | **1.27** | 1.26 |

* **the row reduction costs 7-8% of a recorded step**, whether it is added to `core` (+7.4%) or to a fully instrumented one (+8.1%). that is not free, and "it fuses into the pass `ACC_COLUMNS` already makes" is true of the *reduction* and not of everything around it -- see the kernel counts below. at the intervals these runs actually use (`grad_instrument_every: 50`) it is **+0.16% of training time**, and `instrument_row_every` moves it further.
* **it did fuse, and the kernel count is how we know.** for the 130-tensor matrix optimizer, inductor generates **97 triton kernels for `cheap_all` and 121 for `cheap_all_rows`** -- five row reductions per tensor across 130 tensors would be 650 new kernels if they had not fused into the reductions already there. what did *not* fuse is the histogram scatter and the small (5, n_rows) reductions around it: aten fallback calls go 1409 -> 1666, about two per tensor, and that is where the 8% is.
* **the first version cost twice that.** taking the max / min / sums / histogram per quantity instead of batching the five quantities into one `(5, n_rows)` matrix measured **1.16x** rather than 1.08x, with the same arithmetic in it. at 198 tensors the family is launch-bound, not flop-bound or bandwidth-bound.
* it also **doubles the inductor compile time** of the optimizer body (minutes, not seconds, for `cheap_all_rows` at 198 tensors). that is a one-off per process and it is why the arms are benchmarked in separate subprocesses.
* `sync check [rows]`, `[rows_drift]`, `[cheap_all_rows]`: **clean**, with the same positive control as every other arm.

**the gradient noise scale is timed separately**, because its cost is inside the gradient-accumulation loop rather than in the optimizer step -- so the unit is a whole k=4-micro-step optimizer step, with and without the observation and nothing else changed:

| k=4 micro-step optimizer step | ms |
| --- | --- |
| without `observe_microbatch` | 527.73 |
| with it | 550.93 (**1.044x**) |

+4.4% of a *recorded* step, sync clean; at `grad_instrument_every: 50` that is +0.09% of training. the snapshot is one fp32 gradient (688 MB at this size) and the difference is taken **in the snapshot itself** (`prev <- -prev; prev <- prev + cur`) so no second buffer of that size is ever allocated.

reading it honestly:

* **the target was ~15% and the cheap families land at 16%** -- per-tensor gradient and Adam-state reductions, drift, effective step, four full distributions and the direction sketch, on *every* step. that is the configuration this was built for, and it is cheap enough to leave on: real adaptation curves instead of a 1-in-50 sample.
* three of the families are **free or better** (drift 1.00, effective step 0.98, core 1.01) because the values were already in registers; two more cost 4-5% (sketch, stable rank). **the histogram is the one that costs anything at 11%**, and it is what dominates the 16%.
* `1.00` and `0.98` are below the baseline because the fused fp32 Adam is itself **8% faster than bnb's Adam8bit** at these shapes (0.92 unarmed). against the fused optimizer rather than against the trainer's baseline, the cheap families cost **+27%**. both denominators are given because they answer different questions: 1.16x is what a run costs you, 1.27x is what the instrument costs the optimizer.
* **the fusion is doing the work, not `torch.compile` in general**: the same code eager is 1.81x against 1.16x compiled. the compile is not free at build time -- an unrolled 130-tensor optimizer body takes minutes to compile, once.
* re-measured end to end on the final tree, `core` / `cheap_all` / `alignment` / `everything` came back **1.02 / 1.18 / 1.57 / 1.78** against the table's 1.01 / 1.16 / 1.57 / 1.80 -- so **run-to-run spread is about 2 points**, and no distinction below that is being claimed.

**the whole thing end to end**, two arms, real data, on the H200: 100 steps of `tinystories-img` at `batch_size 64 / device_batch_size 16` (so k=4 micro-steps), `grad_instrument_every: 20`, with drift + quantiles + rows + noise scale on. base peaked at **8.8 GiB**, MTP at **11.6 GiB**, and `analyze_grad_groups.py --rows` reads both files and diffs them. two things that table shows and that are worth knowing before anyone reads a number off it: at five records and k=4 the **`neg |G|^2` column runs 20-40%**, i.e. the two batch sizes are within their own noise at this point in training and the ratio-of-averages is doing all the work -- a real measurement wants hundreds of records, not five. and the **whole-model** `B_simple` is dominated by whichever group has the largest `|G|^2` (here `unembed`, by orders of magnitude), because it is a ratio of sums; the per-group column is the informative one.
* **alignment is the one irreducible cost** and it is reported separately for that reason: a second backward is a second backward and no amount of kernel fusion touches it. at `instrument_align_every: 10` it costs a tenth of the +57%, i.e. ~6% amortised, while the cheap metrics still run every step.

**did it actually fuse?** an unfused "fused" optimizer is the failure mode this whole change can have silently, so the generated code is counted rather than assumed. for the `cheap_all` configuration, inductor emitted:

| optimizer | tensors | triton kernels | `extern_kernels.` calls |
| --- | --- | --- | --- |
| embedding | 1 | 16 | 0 |
| unembed | 1 | 16 | 0 |
| matrices | 130 | **97** | 0 |
| scalars | 66 | **40** | 0 |

**fewer kernels than parameters** -- 0.75 per tensor for the matrix optimizer, covering the Adam update *and* five reductions *and* the drift *and* three histograms *and* two sketches per tensor -- which is inductor fusing horizontally across parameters as well as vertically through the reductions. no `extern_kernels` fallbacks.

**two things the H200 said that no cpu run could have**, both of which were bugs at the time:

* **the histogram `scatter_add` was 145x the cost of a bare read.** 64 bins means every thread on the device contending for one of 64 addresses: 8.7 ms for 2\*\*24 elements against 0.06 ms to merely read them, and it made the optimizer step 337 ms with histograms against 21 ms without. scattering into **1024 private rows** and summing them afterwards spreads the atomics over 65,536 addresses: **0.494 ms, 18x faster, bit-identical counts** (asserted in `test_privatized_histogram_is_identical_to_the_naive_scatter`). `torch.histc` is comparable at 0.451 ms but is an aten fallback with its own edge convention; `bincount` is 0.864 ms.
* **dynamo silently fell back to eager.** compiled variants are cached against the *function's code object*, which all four optimizers in the ensemble shared -- four optimizers x {collect, no collect} is exactly torch 2.5's default `cache_size_limit` of 8, and the ninth variant dropped to eager without failing anything. a fresh code object per optimizer instance, and the limit raised.

**a trap this uncovered, which applies to the base arm only.** `build_param_groups` reads `borrow_layers` off `model.mtp_head` -- and the base arm has no head. left to itself it puts **every** decoder block into `decoder_other`, emits no `decoder_borrowed` group at all, and the two JSONL files then do not share a partition: the one contrast the whole instrument exists to draw cannot be drawn, and nothing would have complained. the base arm must therefore be told the treatment arm's layers (`instrument_borrow_layers: "1,3"`); the header records what was used, and `analyze_grad_groups.py` prints a loud mismatch line if the two runs disagree.

run the comparison with:

```bash
uv run python loader.py --config_file configs/study-base.json
uv run python loader.py --config_file configs/study-mtp.json
uv run python analyze_grad_groups.py logs/<base>/grad_groups.jsonl logs/<mtp>/grad_groups.jsonl
uv run python analyze_grad_groups.py logs/<base>/grad_groups.jsonl logs/<mtp>/grad_groups.jsonl --figures figures/
```

#### the figures

`analyze_grad_groups.py --figures DIR` writes **PNG files to disk** with matplotlib on the Agg backend. no html, no browser, no window, no artifact link -- the deliverable is image files and their paths. output is deterministic (nothing in the image or its PNG metadata carries a date), so regenerating produces no diff.

every figure is the same small multiple: one panel per parameter group, with **`decoder_borrowed` and `decoder_other` given the entire top row at 1.6x the height of the rest and a shared y axis**. that pairing is the experiment, and a reader should not have to hunt for it or mentally rescale one panel against the other. two series and no more -- baseline (blue `#2a78d6`) and treatment (orange `#eb6834`), assigned to the *run* so a metric one run lacks never repaints the other; validated with the data-viz checker in both light and dark (worst adjacent CVD ΔE 24.7 light / 26.8 dark against a ≥8 target, normal-vision 33.6 / 31.8 against a ≥15 floor, both over 3:1 on their surface). no dual axes anywhere; where two quantities of different scale belong to one story they are two figures. `--theme dark` writes a dark-stepped set beside the light one.

the committed set under `figures/` is the **tiny cpu demo model**, not the research run -- 4 decoder blocks, dim 32, 60 steps -- and every figure says so in its footer, which names both source runs (`base-demo(cpu)` / `mtp-demo(cpu)`), both filenames and the `borrow_layers` used. they exist to show what the instrument produces and to prove the plotting path end to end on a machine with no gpu. regenerate with:

```bash
uv run python tools/make_grad_group_figures.py     # rewrites figures/ from a fresh 2-arm cpu run
```

| | |
| --- | --- |
| ![gradient L2 per group](figures/01_grad_l2.png) | ![share of the total gradient norm](figures/02_grad_share.png) |
| ![parameter drift](figures/03_drift_abs.png) | ![relative parameter drift](figures/04_drift_rel.png) |
| ![cos(grad_main, grad_mtp)](figures/05_alignment.png) | ![grad_mtp over grad_main](figures/06_alignment_ratio.png) |
| ![m/v quantiles](figures/07_mv_quantiles.png) | ![effective step size](figures/08_eff_step.png) |

things the plotter refuses to do, each of which it was caught doing first: draw an empty axes for a group neither run recorded (it strips the panel to a note); draw the eps-guarded `cos == 0` and `ratio == 1e8` that `mtp_head` produces because its main gradient is *exactly* zero (both are dropped, and the panel says `||grad_main|| is exactly 0`); repeat "this run has no series here" in all six panels when the run has no such column anywhere (said once, under the subtitle); and put a log axis on data spanning less than a decade, where matplotlib grows nine tick labels to say what four would.

#### the 16bpw/16bpa guarantee, and where it lives

not in the training loop. a runtime dtype assertion would cost a graph break and a device sync on every step forever, to protect against a mistake that is made in *source*, at edit time. `lint_attention_dtypes.py` walks the AST of `mtp_head.py` and `pgptlformer.py` for `.float()`, `.to(torch.float32)`, `dtype=torch.float32` kwargs and `autocast(enabled=False)` regions, and `tests/test_lints.py` pins the result against an allowlist carrying a written numerical justification per entry. a new widening site fails the suite; the deliberate ones (rotary table construction at `__init__`, and `logits.float()` before cross-entropy, which the trunk also does) pass. the lint has a planted-upcast test so it cannot pass by silently finding nothing.

the allowlist is **data, not code**, and it is split by scope: `lint_allowlist_attention_dtypes.json` covers the trunk and stands alone, `lint_allowlist_attention_dtypes_mtp.json` extends it with the head's entries. the lint takes the file set and the allowlist set as parameters, so it works with either or both. AST rather than a traced graph because `autocast(enabled=False)` -- the single most important thing to detect -- does not survive into an FX graph at all: by the time you have a graph, the region has already decided the dtypes and vanished.

after deleting the decomposed arms there are **zero** `autocast(enabled=False)` regions left. the dense and flex arms share their projection/rotary/dtype code (`_own_qkv`, `_borrow_q`) so they cannot drift apart. the head's rotary tables are bf16 *on purpose*: the trunk's rotarizer emits bf16 cos/sin and the borrowed K this head queries against was phased with those tables -- matching the trunk's rotary precision is a correctness constraint, not a dtype accident.

if a config declares `mtp.attn_dtype`, it is checked **once**, at construction, outside the compiled region, and warns on mismatch. if it does not declare one, nothing is checked and nothing costs anything.

#### the config schema, extended

`config_utils.MODEL_CONFIG_SCHEMA` is the trunk's table and is **not edited here**. `model_schema.py` extends it via `extend_schema()` with the two keys this fork adds:

* `z_loss_coefficient` -- the trunk keeps this a top-level `Hyperparameters` field and weights the z term in the trainer. here `loader.py` injects it into the model config, because the weight belongs next to its term in `LossBundle.aux` (see above: three call sites had come to disagree about what the objective was).
* `mtp` -- the head's block, with its own nested `MTP_SCHEMA` validated by the same machinery one level down. `borrow_layers` is cross-checked against `num_layers` there, so an out-of-range index is a config error rather than a head layer that silently never executes.

`tests/test_config_schema.py` walks every file in `configs/` against the extended schema and builds a model from each, exactly as upstream's does.

#### MEASURED ON THE H200 (2026-07-24): the flex arm now BEATS dense

everything above this line was reasoned on a laptop with no GPU. this section is the
first time any of it ran on the hardware the study is about. torch 2.5.1+cu124, one
H200 (sm_90), `bench_mtp_arms.py --preset h200 --iters 60 --warmup 12` (B=32, T=512,
dim=768, 6 layers, A=160, K=4, W=64 -- note B=32, NOT the B=128 of the 2026-07-23
table, so these are not directly comparable to it):

| arm | step (median of 60) | peak mem | vs base |
|---|---|---|---|
| base trunk | 37.18 ms | 6555 MiB | -- |
| + MTP dense | 51.16 ms | 8930 MiB | 1.376x |
| + MTP **flex** | **49.09 ms** | **8678 MiB** | **1.320x** |

flex is **1.042x faster than dense and uses less memory**. on 2026-07-24 the flex arm
was +3.7% SLOWER than dense (242.2 vs 233.6 ms) and the readme attributed that to
`create_block_mask`'s untraceable eager island costing ~7 ms per microbatch, spending
exactly what the block-sparse kernels saved. building the `BlockMask` directly from
bounds removed the island rather than shrinking it, and the sign flipped:

    mask build, BOTH BlockMasks, once per step (the two borrow layers share one): 1.014 ms

against ~7 ms for `create_block_mask` and ~10 ms for the arithmetic builder that was
written to dodge it. the block structure measured on the real head:

    borrow  128x128 tiles: 33.4% skipped, 12.5% full, 54.1% partial
            dense [B,H,Q,KV] would be 125.8 MB; block tensors are 13.8 KB  (9102x)
    own     128x128 tiles: 67.3% skipped,  0.0% full, 32.7% partial
            dense [B,H,Q,KV] would be 283.1 MB; block tensors are 29.5 KB  (9596x)

the 9102x/9596x ratios are the ones the cpu tests pin exactly, now confirmed against a
running kernel. also settled, and previously unsettleable on cpu because inductor's
`flex_attention` lowering is CUDA-only in 2.5.1: **compiled flex fwd+bwd runs clean on
an H200**, so the sibling repo's "FlexAttention bwd crash" rejection does not reproduce
here. 349/349 tests pass on the H200.

#### the contaminated-loss fix, confirmed on device

with the MTP head active, `main` is 4.134898; with the head removed entirely it is
4.134361 -- identical to init noise. under the pre-fix code the column labelled "main
loss" would have read `main + 0.2*mtp` = 4.965. `total()` reconstructs to the last
digit from the terms it names.

#### two things that only broke when the code actually ran

1. **`dequantize_optimizer_moment` raised on every small parameter.** bitsandbytes only
   QUANTIZES tensors above `min_8bit_size` (4096 elements); everything smaller -- every
   norm weight, gate, bias and learned scalar -- keeps ordinary fp32 state under the
   SAME `state1`/`state2` keys with no `absmax`/`qmap` beside it. the function read
   "state1 present, absmax1 absent" as bnb's non-blockwise path and refused, so an
   instrumented run died on the first norm it met. it now branches on DTYPE, which is
   what actually distinguishes them. both branches are now exercised against real bnb
   0.49.2 on an H200: the uint8 blockwise path agrees with fp32 Adam to 1.25% on
   `exp_avg` and 7.7% on `exp_avg_sq`, which is ordinary 8-bit state error. the two cpu
   tests covering this had ALSO encoded the wrong dtype (`int8`, where bnb stores
   `uint8`) -- a synthetic fixture agreeing with a wrong assumption is not evidence.

2. **`test_legacy_topk_anchors_are_frozen` asserted a non-portable tie-break.** it
   pinned the legacy anchor set to `arange(1, 64)`, which holds on cuda and on arm64
   cpu but not on x86 cpu (positions 101..197 there). all three cover exactly 64/199 and
   all three are FROZEN, so the defect is the freeze, not the addresses -- that is what
   it asserts now. on cuda, the hardware the study ran on, it really was the low indices:
   the head only ever saw the top of the image.

#### running the MTP tests

```bash
uv run python -m pytest tests/ -q          # 348 tests, ~12 s, cpu only
uv run python lint_attention_dtypes.py     # dtype widening report + allowlist check
uv run python lint_mask_traffic.py         # dense-mask materialization ban
uv run python bench_mtp_arms.py            # harness check on cpu; --preset h200 for real numbers
```

`flex_masks.py`, `lint_attention_dtypes.py`, `lint_mask_traffic.py`, `tests/test_flex_masks.py` and `tests/test_lints.py` carry no MTP dependency at all -- they are general attention infrastructure, and they now live upstream. what stays here is the allowlist extension (`lint_allowlist_attention_dtypes_mtp.json`) and the three lines of `DEFAULT_FILES` that point the two lints at `mtp_head.py`.


### SRVQ: the learned tokenizer, and the two runs of that study

`srvq.py` is a support-conditioned residual vector quantizer that REPLACES the analytic
480-token bit-packing for the tinystories->latex-raster task: instead of 16 bytes/row * 30
rows of raw pixels, the decoder's target stream is 320 learned code ids (32 slots x 10
rounds). read `srvq.py`'s header first -- the tiling, the code budget, and the codebook
utilization it measured are all argued there from measurements that ship with the file
(`tools/measure_srvq_layout.py`, `tools/fit_srvq.py`).

**the study is exactly two runs**, and the only difference between the two config files is
the `mtp` block:

```bash
uv run python loader.py --config_file configs/study-base.json   # arm 1: no head
uv run python loader.py --config_file configs/study-mtp.json    # arm 2: + MTP head
```

both read `data/tinystories_img/pairs_200k_v2.npz` and both write
`logs/<run_name>-<uuid>.txt` plus `logs/<run_name>-<uuid>/srvq_telemetry.npz` (the
per-(round, slot) codebook telemetry; the scalar half is log columns).

#### the comparability caveat, which is not optional reading

under the analytic tokenizer the decoder targets were a COLUMN OF THE NPZ. under SRVQ they
are **a function of the model's own parameters, recomputed every step**: the codec encodes
the raster, argmaxes, and those ids become `targets` and `decoder_input_ids`. three things
follow, and the third is the one that constrains what the numbers may be compared to.

1. **no gradient reaches the codec from the main CE.** the targets are int64 ids from an
   argmax; there is no path back. the codec is trained ONLY by its own three terms
   (`srvq_recon`, `srvq_codebook`, `srvq_commit`), which travel in `LossBundle.aux` with
   their own weights and are never folded into `main`. "joint end-to-end" here means "in
   the same optimizer step", not "the CE trains the tokenizer".
   (`tests/test_srvq.py::test_no_gradient_reaches_the_codec_from_the_main_cross_entropy`.)
2. **the label set drifts while the trunk learns to predict it.** the codebook moves every
   step, so the token an image column maps to at step 100 is not the token it maps to at
   step 2000. main CE is a moving target by construction.
3. therefore: **main CE is comparable BETWEEN THE TWO ARMS of this study and is not
   comparable to any analytic-tokenizer run.** both arms drift identically at a fixed seed
   -- same codec, same init, same data order -- so the with-MTP vs without-MTP contrast is
   sound. the number itself is a cross-entropy over a 512-way codebook that is still
   moving; it is not the 480-token bit-packing CE from the tables above, it is not on the
   same scale as it, and a table putting the two side by side would be meaningless. do not
   write one.

#### the code budget, and the decision that is NOT made in the code

after a 20,000-step fit only the first ~4 rounds (128 codes) carry information, against a
nominal 320 and against the shipped `mtp.num_anchors` of 160. that finding is recorded in
`srvq.py`'s header with the numbers behind it. **the remedy is a study decision and is not
taken here.** all three candidates are reachable from the config alone:

| remedy | key | note |
|---|---|---|
| lower the anchor count | `model_config.mtp.num_anchors` | validated against the stream at construction: `num_anchors >= code_count` and `num_anchors + depth > code_count` are refused, loudly, once, before anything is built |
| reallocate rounds into slots | `model_config.srvq.slots` / `.rounds` | a fixed product keeps `code_count`; `prefix_depth_probabilities` must then have `rounds` entries, which the schema checks |
| turn on anti-collapse machinery | `model_config.srvq.simvq` | `"off"` (shipped) / `"per_position"` / `"shared"`; SimVQ, arXiv:2411.02038. `"off"` is bit-identical to the codec without it |

#### a note on the SimVQ commit history

`bd2f12b`'s message says the SimVQ reparameterization was already present in
`srvq.py` but unreachable -- that `SRVQCodec` read the config key and never passed
it to the quantizer. **that is not what happened.** SimVQ was being written at that
moment by a concurrent effort, and the commit captured its in-flight, uncommitted
edits between two writes; there was never a committed state in which the code
existed-but-was-unreachable. the CODE is correct and the tests cover it. only the
commit's account of its own provenance is wrong, and it is left in place rather
than rewritten because 23 commits sit on top of it. recorded here because this
repository's whole recent history is an argument for records that say what actually
occurred.


so is the fourth thing that could be wrong: `1 rolled-in pad + code_count codes + 1 eos`
must fit `sequence_length`, and a config where it does not is refused at construction
rather than silently truncated.

#### what the wiring actually does per step

* the paired loader runs in `raster_mode`: `next_batch()` hands over the img row **as the
  raster**, unpadded, because it is the codec's input and not a decoder row.
* `forward_t5` runs the codec (a submodule -- same autocast region, same compiled graph,
  parameters in the optimizer and in the state dict), builds the decoder row with
  `SRVQCodec.build_decoder_stream`, and splices the three loss terms into `LossBundle.aux`
  with `aux.update(srvq_out.loss_terms)`.
* the row is `[pad, c_0 ... c_{n-1}, eos, pad ...]`, i.e. exactly the layout the MTP head's
  masks assume (rolled-in pad at position 0, trailing-only padding), and it is validated
  once at startup by the same `validate_decoder_pad_convention` the npz path uses -- now
  against a row this repo builds rather than one the data shipped.
* `n` is the **presence-prefix draw** (`srvq_prefix_curriculum`, default on): a per-row
  nested code-prefix depth, drawn once per step outside the compiled region. the target
  row is TRUNCATED to it, because rounds past the draw were computed but declared absent
  -- the reconstruction decoder never consumed them and neither loss saw them -- so their
  argmax ids are not what a full-depth encode would produce. validation always encodes at
  full depth.
* telemetry: the scalar half (`srvq/util_frac`, `srvq/perplexity`, `srvq/dead_codes`,
  `srvq/recon_bit_error`, `srvq/recon_ink_recall`, ...) rides the same single pinned
  transfer as the loss columns; the `[rounds, slots]` half goes to `DeferredArrayLog`,
  which is that discipline again -- one stacked pinned copy, read a step late behind a cuda
  Event -- writing an npz sidecar every `srvq_array_log_every` steps (0 = off). **no
  per-step device-host sync was added anywhere.**

#### the smoke runs (2026-07-25, 1x H200, 300 steps each)

both arms, the shipped configs, `num_iterations` 300 (this is a wiring check, not the
study). the box was shared with another 91 GiB job throughout, so the step times are
contended and are a floor on what the arms cost, not a clean measurement.

| arm | step_avg | peak mem | main CE @300 | mtp @300 | srvq_recon @300 | codebook perplexity | ink recall / precision |
|---|---|---|---|---|---|---|---|
| `srvq-base` | 577.1 ms | 6923 MiB | 2.874 | -- | 0.344 | 41.79 | 0.330 / 0.524 |
| `srvq-mtp` | 803.5 ms | 9389 MiB | 3.165 | 4.876 | 0.342 | 43.74 | 0.306 / 0.530 |

all six loss columns present and separate in both arms, telemetry emitting every step, the
`[rounds, slots]` sidecar written (6 records at `srvq_array_log_every` 50), no NaNs, and the
MTP head anchors the codec-built target stream without incident. first-step compile is
~65 s (base) / ~90 s (mtp); the codec's 10 unrolled rounds are most of it.

**do not read the main-CE column as a result.** 300 steps is a smoke test, the two arms'
codecs have diverged by then (the MTP arm's gradient reaches the trunk, not the codec, but
the trunk's outputs do not feed the codec either -- what differs is the RNG stream, since
constructing the head consumes it), and the label set is still moving under both. the study
is 2000 steps and the arms have to be seeded together.

**the learning rate is a knob you must look at.** the codec has its own optimizer group at
`srvq_lr` (default 3e-4, which is what `tools/fit_srvq.py` used). the first smoke run
folded it into the trunk's matrix group at lr 0.02 instead, and the result was unambiguous:
codebook perplexity **1.008**, 163,452 of 163,840 entries dead, ink recall 0.000, and main
CE 0.016 by step 300 -- the codec emitted a constant, so the trunk was predicting a constant
and looked like it was winning. a headline loss number cannot tell those two situations
apart; `srvq/perplexity` can, which is why it is a log column.

#### the special ids are the dataset's

both srvq configs originally declared a vocab map of their own (pad 768, eos 769, vocab
832). `pairs_*_v2.npz` carries **pad id 1024 in its encoder rows** and ends its rows with
eos 1025 -- the ids the analytic `tinystories-img-*` configs declare, because the npz was
built for them. the first batch of either arm therefore indexed 1024 into an 832-wide
embedding and died with a device-side assert on step 0; neither arm could ever have run.
the ids are now the dataset's (pad 1024, eos 1025, sentinels 1026, vocab 1088) and only the
code range is srvq's to choose (256..767). `tests/test_srvq.py::
test_the_srvq_configs_use_the_datasets_own_special_ids` is the version of that check that
does not need a GPU.


### Known-broken and left that way

`sample_audio_t5_skipdecode.py` is a janky mess and the author says so. it has not been
rewritten. one live `KeyError` in its fallback path was guarded, and that is all.

its nearest-neighbour matcher takes the **cosine similarity between sequences of integer
token IDs**, zero-padded to a common length. that is not a distance between sounds. encodec
codebook indices are categorical labels; index 300 is not "closer" to index 301 than to index
7, and their dot product means nothing. the mechanism is conceptually empty and no amount of
fixing the code around it changes that. it is written down here rather than repaired, because
repairing it means designing a real acoustic distance, and that is a different piece of work.

### Device-host synchronization: the inventory

every `.item()`, `.tolist()`, `.cpu()`, `.numpy()`, python-side `if` on a tensor value, and
`torch.cuda.synchronize()` is a pipeline drain: the gpu empties and the host waits. in a
training loop that is pure loss. this is the accounting, because you cannot fix what you
have not counted. **no speedup number appears here** -- the work was done and validated on a
cpu box, so there is nothing honest to report but the counts.

`B` is `device_batch_size`, `A` is `train_accumulation_steps`. the audio configs run B=32,
A=4.

#### removed

| where | what forced it | fired | now |
|---|---|---|---|
| `loader.py` per-sequence curriculum loop | `bucket_indices[i].item()` + `loss_per_seq[i].item()` | **2B per micro-step** = 256/step at B=32,A=4 | one batched drain per optimizer step (**1/step**), replaying the same updates in the same order |
| `t5_utils.create_curriculum_batch` | `bucket_indices[i].item()` + `batch_x[i].tolist()` inside the per-sequence loop | **2B per micro-step** = 256/step | 2 transfers per micro-step, hoisted out of the loop (**8/step**) |
| `loader.py` per-step log line | `train_loss.item()`, `train_aux_loss.item()` | 2/step | copied async into pinned host memory, consumed **one step late** (0 blocking) |
| `loader.py` curriculum log line | `format_tensor_log` iterating a device tensor | num_buckets/step = 8/step | distribution kept on host (where the sampler already lives), 0 |
| `loader.py` validation loop | `val_loss += loss.detach()` accumulated then `:.4f`-formatted | 2 per val micro-step | accumulated on device, **1 drain per validation pass** |
| `loader.py` rollout capture | `x[i].tolist()` per captured sequence | B per capture | 1 per capture |
| `sampler_utils.ar_sample` (was inlined ×3) | none -- no eos handling existed | 0 | 0, and eos support added without adding one |
| `sampler_utils.t5_decode` (was inlined ×5) | `if has_finished.all()` | **1 per generated token** | 1 per `stop_check_every` (32) tokens; `stop_check_every=0` never syncs |
| `sample_t5.py` | `if idx_next.item() == eos_id` | **1 per generated token** | same shared loop |

for a 512-token T5 rollout at batch 1, that last row alone is 512 drains -> 16.

#### kept, deliberately

| where | why | frequency |
|---|---|---|
| `loader.py` curriculum drain | `AdaptiveCurriculumSampler` runs `scipy.optimize.root_scalar` (brentq): a host-side scalar root find with a data-dependent iteration count. it **cannot** be made device-resident and pretending otherwise would mean contorting the code around a sync that still happens. the sampler's whole state is kept on cpu so the solver itself costs no transfer; the losses have to come to it. | 1 per optimizer step, batched |
| `loader.py` `torch.cuda.synchronize()` | bounding the timed region honestly. all four calls sit on an **interval boundary** (checkpoint save, validation, start/end of timing) and none are per-step. | on save/val intervals |
| `loader.py` validation drain | one `torch.stack([...]).cpu()` for the whole pass, on the validation interval | 1 per validation |
| `torch.cuda.max_memory_allocated()` | end of run | once |

#### identified, NOT changed

`DistributedDataLoader.next_batch` and `IntelligentAudioDataLoader.next_batch` build tensors
in unpinned host memory and copy them across blocking, once per micro-step. pinning plus
`non_blocking=True` is the standard fix and is semantics-identical, but it is a cuda-only
change that cannot be validated on this machine, so it is written down rather than shipped.

#### what changed in the output

the per-step training log line now prints the loss from **step N-1** on the line labelled
step N. that is the whole cost of the deferred-scalar trick, and it is a change to what is
*printed*, never to what is *computed*: the loss tensors are untouched and no optimizer ever
sees these values. the first line is skipped because there is no previous step, and the last
one is drained after the loop. validation lines are unaffected and still exact.

#### the guard

`tests/test_training_semantics.py` walks `loader.main()` and `sampler_utils.ar_sample` with
`ast` and fails if a `.item()`/`.tolist()`/`.cpu()`/`.numpy()`/`cuda.synchronize()` appears
inside an inner loop. the lint is itself checked against a planted offender, because a lint
that passes by finding nothing anywhere is exactly the kind of instrument this repo keeps
getting caught by. sync counts in the sampling loops are asserted directly, by patching
`Tensor.all`/`Tensor.item` and counting calls.

### Compilation (Triton / Torch Inductor)

if you enjoy compiling code, you will *love* running triton. expect a 4x reduction in gpu memory utilization and a 4x increase in training speed if you compile your models. however, compiling is literal; you must have a c++ compiler configured in your system. a lot of the project notes attached to this repository will guide you towards a combination of dependencies which *permit* compilation, but compilation is never a sure thing in contemporary computing.

edit the torch_compile flags in sample.py and loader.py to 'False' if configuring compilers isn't your jam.

## License Notice

All code presented *without* license :)
Do not construe the availability of this source code for authorization of any sort! Or in fact any warranty or guarantee to the behavior, meaning, appropriate deployment, or social value of the tools demonstrated herein.

Get in touch personally if you think that code licensing is something that matters in your folkway, and we can work out something, together, which is better than what you originally had in mind. peace out~ <3
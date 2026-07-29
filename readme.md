# attn_demo

## learned field-codec experiments

The current image-codec line studies exactly invertible learned
field/coefficient maps, large factorized one-token VQ vocabularies, learned
variable-support sparse rows, variable-rate prefixes, and arbitrary
rectangular rasters.

- [codec experiment lineage](docs/codec-experiment-series.md)
- [strict image-codec evaluation contract](docs/strict-codec-evaluation.md)
- [latest handoff and experiment inventory](docs/handoff-2026-07-25.md)

The strict evaluator never reports raster error alone: every result is paired
with rendered colour-histogram conditioning and SDF-to-SVG contour/volume
transport evidence.

## repository test policy

The repository contains no tests. A future individual test may exist only
after the user explicitly authorizes that exact test and its verbatim
block-quoted authorization is recorded as required by
[`AGENTS.md`](AGENTS.md) and
[`TEST_AUTHORIZATIONS.md`](TEST_AUTHORIZATIONS.md). Implementation,
verification, benchmarking, evaluation, and commit requests do not imply test
authorization.

## forenote:
this is the fourth major patch or so!
we went from 'something like a nanogpt' to 'something a lot weirder than a nanogpt' to 'what's the best way to sample from raw audio streams to train a model to play drum and bass on a thirty minute deadline?'. 
there are *many* nonstandard tools and assumptions in these architecture studies. most of them are immediately and contextually validated by using them. others are strange enough that they need some explanation.
1: attention-II is strange. if this was work done for an employer or a research lab, you would see a report before code.
instead, code before report. such is the way of the world.

2: the 'palm_network_architecture-gpt_loss-lambda_resnet_attenuation' pgptl initialization no longer traces most of the weirder features. linear projections aren't optimized to run faster because of it, but the network design uses parallel network subunits (self-attention, cross-attention, FFNs) to reduce the number of layernorms per 'layer' in a model. does this mean that at maximum tensor parallelism, these networks could run 3x faster per layer than a serial (s-attn,x-attn,ffn) t5 encoder-decoder model? yes! get in touch if you want to experiment with weird hyperscaling architectures like that. or if you want to float me hardware to try it and find out what can be done with those latency budgets.

3: also there's unusual training features, like options for online capture of rollouts of text (not single tokens for 'tokenwise eval loss') during generative pretraining of boring old generative text models. this is very similar to what you'd expect from a real training environment like primeintellect verifiers. however, this is a pedagogical / research training environment, so this code path exists mostly to do statistics supporting like, 'scaling' studies or hyperparameter sweeps on neural networks nobody has ever trained or sampled from before. it probably wouldn't be that hard to extend this for RL!

a closing remark: these models have been run, and actually work! they have also been compiled successfully. compiling makes the models run good. you can train more model per second, (or serve more batches of user inputs per second) if you compile your models good. get in touch (you can find this account's handle on the search engines) if you are interested in hosting such models but do not instantly figure out your integrations from pure gnosis and skimming provided code.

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

### MTP: joint multi-token-prediction pretraining (experimental)

`mtp_head.py` bolts a block-MTP head onto the T5 decoder for joint pretraining, transplanted from the KV-block MTP drafter in Dash-Crystal/SpeculativeDecoding and de-distilled (no frozen teacher: hard-label CE only, no centroid routing -- at vocab 2048 the shared dense `tokenpicker_head` IS the centroid table). at every anchored decoder position the head predicts targets t+1..t+K in one parallel forward: slot embeddings mark the future offset, one attention layer owns a small K/V window over recent decoder states (zero-init output gate, starts residual-neutral), and the remaining layers are Q-only -- they *borrow* the post-qknorm post-rotary K/V straight out of designated trunk decoder blocks. per-slot CE is decayed exp(-k/gamma) and added to the main loss with weight alpha, so the gradient flows into the trunk: deepseek-v3-style auxiliary densification, but on drum and bass. train it with `configs/mformer-t5-mk2-mtp.json`. the head is also shaped correctly to serve as a self-speculative drafter for `t5_service.py` decode later; that decode loop is not written yet. get in touch if you beat me to it.

#### the tinystories->latex experiment (2026-07-23, 1x H200)

to measure MTP on a real learnable task without waiting for audio data: `data/prepare_tinystories_latex.py` renders 200k tinystories snippets through actual pdflatex into 128x30 1-bit rasters (16 bytes/row = 480 image tokens, ids 256..511), and the T5 learns text -> picture-of-that-text (`data_format: "paired_npz"`, see `configs/tinystories-img-*.json`; `sample_image_t5.py` renders what the model draws -- it genuinely learns 6pt computer modern typography as pixels).

three matched 2000-iter runs, batch 128, compiled:

| run | step_avg | peak mem | main loss @2000 | mtp loss @2000 |
|---|---|---|---|---|
| base trunk | 173.8 ms | 7.4 GiB | 0.0091 | -- |
| + MTP head (dense masked SDPA) | 233.6 ms | 9.9 GiB | 0.0096 | 0.0356 |
| + MTP head (`attn_impl: "decomposed"`) | 416.4 ms | 18.3 GiB | loss-equivalent (tracks dense within noise) | 0.0421 |

so: the MTP head costs +34% step time here and does not hurt the main loss. the `decomposed` fast path -- the flash-pieces-plus-logsumexp-merge trick from the sibling SpeculativeDecoding repo (their FAST_TRAINING.md, ~2.1x on EAGLE rollouts) -- is implemented, EXACTLY parity-matched (fp32 grads to 7 decimals; seed-matched bf16 training trajectories track), and is a *1.8x net slowdown* at these shapes. their 2.1x was won against a math-backend additive-bias path at gemma dims; our dense baseline is already one fused mem-efficient bool-mask kernel over tiny tiles, and no amount of launch discipline beats it with unfused fp32 pieces. their own doc predicted this failure mode for randomly-positioned-anchor masks. an honest null, kept in-tree behind the flag (`"dense"` | `"decomposed"` | `"own_decomposed"`) for anyone with bigger tiles to try.

two hard-won footnotes: (1) `.float()` does NOT protect exact math inside an autocast region -- autocast re-downcasts matmul inputs, which silently degraded the logsumexp merge and made the head train ~10x slower until wrapped in `autocast(enabled=False)`. (2) torch 2.5.1 inductor miscompiles the fused cast+matmul backward of the chunk-lse at batch 32 (CUDA illegal memory access); routing the lse through `torch.utils.checkpoint` dodges it and saves the score tensor besides.

#### the flex_attention arm (2026-07-24, the RIGHT mechanism)

the post-mortem's conclusion got tested: `attn_impl: "flex"` expresses both head masks directly to `torch.nn.attention.flex_attention` as block masks -- one fused block-sparse kernel per layer, no gathers, no merge, differentiable lse. fourth matched 2000-iter run:

| run | step_avg | peak mem | notes |
|---|---|---|---|
| base trunk | 173.8 ms | 7.4 GiB | |
| + MTP dense | 233.6 ms | 9.9 GiB | reference |
| + MTP decomposed | 416.4 ms | 18.3 GiB | hand-rolled trick, 1.8x slower |
| + MTP **flex** | **242.2 ms** | **9.9 GiB** | ~even with dense (+3.7%), 1.72x faster than decomposed, identical memory |

all arms are loss-equivalent at every milestone (residual per-run differences are init-seed variance -- loader does not pin torch seeds). flex's first-batch loss is BIT-IDENTICAL to dense (9.34530258178711). notably the sibling repo's "FlexAttention: bwd crash via eager fallback" rejection does NOT reproduce here: compiled flex fwd+bwd is clean in torch 2.5.1 at these shapes.

why flex only TIES dense instead of winning, despite skipping 29%/67% of blocks: `create_block_mask` is not dynamo-traceable in 2.5.1, so the data-dependent masks are rebuilt per microbatch in an eager island at ~7 ms -- the kernels win ~5 ms and the mask build spends it. newer torch versions make the build compilable; at these tile sizes the expected outcome is flex &lt;= dense either way, with flex pulling ahead at longer contexts/sparser masks.

fix log for this arm, in order hit: (1) create_block_mask inside compile -> dynamo chokes on its inspect.signature; moved to a `@torch.compiler.disable` island. (2) flex_attention is not autocast-managed and refuses mixed dtypes (norms upcast q/k to fp32, v stays bf16; SDPA silently reconciles, flex validates) -> unify on v.dtype. (3) an arithmetic BlockMask builder (`flex_mask_build: "manual"`, from sorted-anchor min/max per q-block) was written to dodge the 7 ms; its first version silently attended padding through full-block claims crossing the pad boundary, its second missed that own-window unions are non-contiguous when anchor spacing exceeds W (both caught by a to_dense equivalence test, now exact across adversarial seeds) -- and after all that it measures 10 ms vs 7 (tiny-op launch overhead + from_kv_blocks validation). kept in-tree as a third honest null; default stays "auto".

#### why the trick can't help here: the three-legged proof (2026-07-24)

measured, not argued. (1) BACKEND: reproducing the SpecDec baseline at EAGLE shapes (B2 H32 Q4096 KV16384 dh128, fwd+bwd): math-backend + dense per-head bias = 234.9ms + a 4.0GiB bias tensor; the SAME bias on the mem-efficient kernel = 61.8ms; their decomposition = 55.2ms. so the trick is 4.3x vs the sick baseline but only 1.12x vs a healthy masked kernel -- ~90% of its value is "stop materializing scores", which mem-efficient bool-mask SDPA (our path, loader disables math) already does for free. footnote for the sibling repo: in torch 2.5.1 the mem-efficient kernel happily serves their per-head float bias (61.8ms, 85ms even with bias-grad) -- whatever pinned them to math is version/layout legacy, and just re-routing the bias is a bigger, simpler win than decomposing. (2) AMDAHL: profiled compiled dense-MTP microbatch = 48.7ms device time, all attention 13.7ms (28%), the mtp head's attention ~5.5ms = 11%. a FREE head attention buys 1.13x; their bias+attention was 52% of step, ceiling 2.1x. same trick, different denominator. (3) SCALE: a borrow layer is 32 GFLOP = 0.03ms of H200 compute but measures 0.42ms -- 93% overhead+traffic, nothing O(S^2) to kill at S=512; decomposition only ADDS traffic here, which is exactly what every variant measured (hand-rolled +78%; flex -5ms kernels +7ms mask build = 0).

post-mortem of the slowdown (profiled per component on the H200, eager isolation): the mask-free flash calls were never the problem (3 chunk SDPAs: 0.17ms vs 0.42ms for the whole dense masked layer). the killer is the gather-then-einsum machinery: per-anchor windows duplicate context K/V 40x (borrow) / 20x (own) into ~1GiB gathers, doubled by .float(), doubled again by einsum's permute-to-bmm copies, and paid back in backward as 503M-element atomic scatter-adds. measured: piece-B 13.8ms and decomposed-own 8.3ms vs sub-ms dense kernels -- FLOP-right, bandwidth-catastrophic. we reinvented math-backend attention with extra gathers, which is the exact anti-pattern fused attention kernels exist to avoid. the duplicate fp32 QK^T for the lse is real but minor (~10%); the aten flash kernel does return lse for free but marks it non-differentiable, so it cannot legally feed the merge weights. the correct expression of this whole idea at our shapes is torch's flex_attention with a block mask (no gathers, no merge, differentiable lse) -- untested here, and note the sibling repo logged a FlexAttention bwd crash in their own setting.

### Compilation (Triton / Torch Inductor)

if you enjoy compiling code, you will *love* running triton. expect a 4x reduction in gpu memory utilization and a 4x increase in training speed if you compile your models. however, compiling is literal; you must have a c++ compiler configured in your system. a lot of the project notes attached to this repository will guide you towards a combination of dependencies which *permit* compilation, but compilation is never a sure thing in contemporary computing.

edit the torch_compile flags in sample.py and loader.py to 'False' if configuring compilers isn't your jam.

## License Notice

All code presented *without* license :)
Do not construe the availability of this source code for authorization of any sort! Or in fact any warranty or guarantee to the behavior, meaning, appropriate deployment, or social value of the tools demonstrated herein.

Get in touch personally if you think that code licensing is something that matters in your folkway, and we can work out something, together, which is better than what you originally had in mind. peace out~ <3

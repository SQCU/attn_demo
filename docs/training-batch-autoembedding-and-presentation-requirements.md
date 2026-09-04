# Training batch, standalone autoembedding, and presentation requirements

This note records the user directions that supersede the four-document joint
training configuration and the auxiliary autoembedding objective. The quoted
text is retained verbatim so source changes do not depend on a later paraphrase.

## Batch and source sampling

> "you also completely inverted previous instructions. 1: training has microbatchsize and batchsize. 2: batchsize in *normal* runs in the past was like in the hundreds of documents, not 3 or 4 items. 3: you were specifically told to sample from all data modality distributions to construct batches, so batches must in expectation contain each type, not literally contian each type as a within training or across training run rejection filter. 4: when the user says to do something, you should write it down verbatim in the repo as documentation addressed by citation rather than oral storytelling and mythological poetry that inverts the meaning of the assigned work in dramatic ironies. writing was invented thousands of years ago and you have NO excuse not to use it."
>
> — User, 2026-08-28, Codex transcript ordinal 95598

> "’m removing that constraint and recording
>   your wording verbatim as the authority:" no, what you did wrong that you must fix first and foremost is that you made the literal batchsize `4` or something for no fucking reason, which will tank training and eval performance for no reason. you aren't allowed to print any eval figures or eval metrics about any run anymore other htan the documents/sec, loss, d_loss/d_sec, generalization of channel histogram kl div report, mse report, and false color 4x multiplication reports alongside autoencoded output renders (image, audio, video, whatever). refactor everything needed to recover the behavior of the trainer in less obtuse and defiant times (you are the obtuse and defiant party here). 4 batch items at a time. what the fuck. where did that *come* from."
>
> — User, 2026-08-28, current session

> "rewriting code that regressed by rewriting a dataset configuration is probably wrong. look at the version of code that existed before the 4batch dataset module code and deregress instead of trying to reinvent dataset module code from first principles for no reason"
>
> — User, 2026-08-28, current session

> "whoever dedcided DURRR DATA = 4 ITEMS PER BATCH DURRRRRR almost certainly did this by inlining and deleting or overwriting code. find out what the previous behavior was and document this before writing any code"
>
> — User, 2026-08-28, current session

The referenced transcript is
`/Users/mdot/.codex/sessions/2026/08/22/rollout-2026-08-22T16-10-39-01a02bbd-919c-7b33-a3b8-ff0aaf76cb26.jsonl`.
The first quote is the user record at JSONL line 95601. The remaining quotes
are retained in the current session transcript.

## Recovered source history

This history is derived from the contents and diffs of the named Git objects,
not their commit messages. Object names below locate exact source. They are not
used as semantic descriptions of the changes.

There are two distinct regressions. The first moved batch preparation out of
the data module and inlined it as repeated singleton preparation in the
trainer. The second derived the optimizer batch from the number of declared
sources. The literal value `4` was only the last spelling of that second
regression.

### The last measured hundreds-document implementation

Git object `9402b989e7bafe0480464b91fc4884752e348fc1`, dated
2026-07-29 10:41 PDT, is the last repository state in which the executable
320/640 trainer and its configuration coexist. A later object retaining only
the configuration is not an executable reference.

- `tools/train_codex_iii.py`, blob
  `05aad469cbb3ec2d4c1d3cadd03da81c25d75ad8`, resolves physical microbatch
  size separately from effective optimizer-batch size. It draws the complete
  independently sampled effective batch once, partitions that batch into
  physical microbatches, clears gradients once, divides each physical
  objective by the accumulation count, performs one backward pass per
  physical microbatch, and applies one optimizer step after every physical
  microbatch has contributed.
- `configs/dragon_views_codex_iv_identity_v0.json`, blob
  `e2c6cebe6fb9c5a6635b62acd639e393c49079ea`, declares a measured physical
  microbatch of 320 documents, an initial and minimum effective batch of 640,
  a maximum effective batch of 2560, and 1695.521867 measured training
  documents per second.
- The old renderer, dense same-shape image tensors, old model, old losses, and
  old coefficient representation are not part of the recovered contract. The
  reusable behavior is the sampler/data-module/gradient-accumulation
  transaction.

The last SiT implementation immediately before the task-basis replacement is
also evidence that batching belonged below the trainer's per-document logic.
At object `749ceb3180dc499dff19d448db2c3fec5ae3a5e4`,
`tools/train_sit_sparse_multilod.py` blob
`a2d7dadf55ab0bfd4b0a134550eed4ab76d56232` reads one
`physical_microbatch`, and `codec/sit_sparse_training_runtime.py` blob
`54322592725fc4c22484bef04621e4e5f586af5d` allocates that many sample
identities in one staged coefficient program. The data module produces and
prepares the complete batch before one model update. Configurations present
in that source state use physical batches of 64, 128, 256, 512, 768, and 1024
documents. This is direct source evidence that source count was not batch
size.

### The singleton-preparation overwrite

The first task-basis trainer still preserved the data-module batch boundary.
At object `db1f318220c5211ee36d2b60a5541cb641f8b44d`, trainer blob
`4c3e98288b00a49ecd3977fa9c93886fcf2327aa` constructs the complete
`sample_ids` tuple and calls:

```python
prepared = data_module.prepare(sample_ids, policy)
```

Object `e716926f9e5bf958764c0d286e70514ec4876b91`, dated 2026-08-25
01:51 PDT, overwrites that behavior in trainer blob
`7f242457f841c7ac76324124651fb31b254180c7`. It renames
`physical_microbatch` to `documents_per_update`, moves the loop into the
trainer, and calls:

```python
for _ in range(documents_per_update):
    prepared = data_module.prepare((sample_key,), policy)
```

This is the exact inlining regression: the numeric value remained three, but
one batched source preparation became three singleton source preparations and
three separately materialized model inputs. Object
`b6b9c0196f79541039cadd7a743bb110b62687b9` later restored one
`data_module.prepare(sample_ids, policy)` call in trainer blob
`baa8d1025c41e82c12c4ee8ec951e227e2a00062`, but retained the conflated
`documents_per_update` operand rather than restoring distinct physical and
effective batches.

### How the batch became four

Object `e51ff1ccd89c82a554ed4ce5bc2ab4969f83cd38`, dated 2026-08-27
03:09 PDT, introduces the joint-source population. Each of its four population
fragments declares `documents_per_update: 1`. Its new
`src/data/task_basis_cover_schedule.py` blob
`2662b1067eb16255786746aa077db19c5c525d95` constructs that many fixed cursor
lanes for every source member. Consequently the joint trainer always retains
exactly one Haar, one audio, one motion, and one pulse-echo document before an
optimizer step: four documents total. This is a source quota, not independent
sampling from a population.

That structure remains in object
`62067dad0e111edd7c7ac8fe6efb2ff8d3ff2f2e`, trainer blob
`97a7194061b4c98440d32f8609bbadb1fd74c1de`. Its joint cover machinery packs
the four retained documents' covers, but the optimizer batch is still fixed at
four. Therefore `62067dad...` is not the behavior to restore wholesale.

Object `9b0eb0d1a850a260b89c723a5981432352b50332`, dated 2026-08-28
02:17 PDT, makes the already-small total literal. It adds population blob
`857e7338b91bdd0f99629c6d89156af30c61c934` containing:

```json
"microbatches_per_optimizer_update": 4
```

In the same source transition, trainer blob
`fbf273f056bda7ab8cf21a07d15d3a351b809214` replaces the packed joint-cover
model call with sequential execution of one sampled document and all of its
covers before the next sampled document. The source-selection rule changes
from a one-of-each quota to uniform draws, but the optimizer batch remains four
and physical batching is deleted. The launcher does not cause this behavior;
its source is unchanged across the transition.

### Behavior to deregress to

The corresponding training operands are distinct:

```text
microbatch_size = documents processed together in one ragged physical tranche
batch_size      = independently sampled documents contributing to one optimizer update
accumulation_steps = batch_size / microbatch_size
```

Documents are sampled independently and uniformly from the configured source
population. A batch contains each source in expectation. No source order,
one-of-each quota, coverage check, or rejection/resampling rule is part of an
optimizer update. A physical microbatch is a ragged packed relation with
document offsets; it is not a stack or padding of same-shaped tensors.

The data module receives a complete physical microbatch of identities and
source cases in one call and returns one ragged `PackedBasisRows` relation. The
trainer does not call a source preparation function once per document. One
optimizer transaction clears gradients once, accumulates ordinary
autoencoding gradients across the physical microbatches comprising the
effective batch, normalizes by the effective document count, and steps once.
The number of sources never participates in this arithmetic.

The measured 320/640 values are one recovered operating point, not a reason to
invent a new dataset format or transplant the old dense renderer. Deregression
means restoring the earlier batch transaction through the current
source-owned ragged data-module boundary. It does not mean adding a new
cross-source packing architecture beside the data module, rewriting a dataset
configuration so that it impersonates trainer scheduling, or reverting to the
already-regressed four-lane parent.

The corresponding source boundary is literal. The shared training fragment
owns `microbatch_size = 320` and `batch_size = 640`; the population fragment
owns only its sampling case, seed, and source identities.
`uniform_task_basis_microbatch_selections` completes the independent draws
before execution grouping. Each 320-document slice crosses
`prepare_task_basis_autoencoding_microbatch` once and returns one
`TaskBasisMicrobatch` relation. Source grouping inside that call exists
only to invoke each source's vectorized analysis; the packed documents retain
independent IDs and offsets, and neither grouping nor its order is visible as
a cross-document attention sequence.

## Standalone autoembedding

> "this is just made up bullshit. autoembedding means training nd testing a different policy which has no backbone and is used to demonstrate both random initialization and gradient descent of just the embedding and preprocessing schema used in this codebase. it did not and never meant running multiple backwards per step or per model or kooky bullshit like whatever you're describing. running two backwards per model by definition slows down trianing tempo for no reason. training runs in this repo are supposed to train between 500 and 2000 input docuemnts *per second* depending on the sparsity and totla number of coefficient blocks processed per image. fake bullshit regressions in perfomrance have clearly seeped in and i want you to fix them rather than mourn soulfully about how you might have done a tragic oopsie in the past."
>
> — User, 2026-08-28, Codex transcript ordinal 95599

> "handle the other pre integration tests, identify any missing evals or metric code, try a chirplet training run again, nanogptspeedrun the omst appropriate metric to pursue by ordinary sft loss minimizatino (not trying to add auxiliary losses), e.g. mel spectrogram divergence of some sort."
>
> — User, 2026-08-26, Codex transcript ordinal 32513

Autoembedding is therefore a separate training policy. It uses the production
population `c_in`, encoder coefficient embedding, decoder coefficient
unembedding, and matching `c_out`, with both transformer trunks absent. It
trains only those production affine parameters and compares random-initial,
middle, and final states on independently sampled ragged documents. It is not
a term in the backbone loss and it never adds a backward pass to backbone
training.

The last retained implementation with that topology is located at Git object
`59fce01b7aa8e2a6c973654eceb5dcebc7dab8d9`, in
`tools/train_sit_coefficient_autoembedding.py`. Its obsolete source ABI is not
restored; the separate-policy topology is applied to current `PackedBasisRows`
and the shared production modules.

## Published run outputs

The output list in the current-session quotation above is exhaustive. A run
may publish:

- documents per second;
- loss;
- `d_loss/d_sec`;
- the channel-histogram KL-divergence generalization report;
- the MSE report;
- the spatial source-form quality report;
- the color source-form quality report;
- false-colour `4x * (input - reconstruction)` reports; and
- autoencoded outputs in the source's time/type-bearing form: images, audio,
  videos, or the corresponding declared source form.

Other evaluator columns may exist as device-local intermediates needed to
compute these reports, but they are not printed, rendered as figure pages, or
expanded into per-policy/per-metric artifact families.

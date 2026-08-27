# Audio Opus donor dataset

The Opus corpus is an immutable source-side allocation witness. It is not an
audio model path, a coefficient target, or an alternate task representation.
For every selected source identity the loader retrieves the exact original PCM
interval and one independently selected Opus refit of that same interval. Both
are analyzed by the unchanged complete chirplet functional. The autoencoder
target remains the complete original chirplet document.

## Artifact relation

One donor dataset contains exactly two descriptor-owned blobs:

```text
opus_donor_manifest.json
opus_donor_packets.bin
```

The packet blob is a concatenation of self-contained Ogg Opus containers. A
manifest tile row owns one exact half-open range in that blob and records:

```text
tile identity
source dataset identity and digest (manifest-global)
source media artifact identity and media-row ordinal
source-media and normalized-corpus sample starts
source and decoded sample counts
sample rate and channel count (manifest-global)
duration class and configured Opus bitrate
container byte offset, byte length, and SHA-256
decoded interleaved-float32 SHA-256
```

The manifest also records the exact ffmpeg executable, version-output, and
libopus-encoder-help digests used during construction, the encoder operands,
and the fixed Ogg-Opus-to-interleaved-float32 decoder law. The outer dataset
descriptor independently binds the complete manifest and packet-blob byte
counts and SHA-256 values. The source loader verifies the descriptor, source
dataset identity/digest, every declared interval, each fetched container
digest, decoded sample count, and decoded PCM digest.

Construction selects a fixed declared number `K` of source intervals for each
duration class. For a duration of `D` samples, media row `m` contributes
`max(source_sample_count[m] - D + 1, 0)` admissible interval starts. These
starts are concatenated in stable media-row and start-sample order. If their
total is `V`, interval ordinal `j` selects the deterministic stratum midpoint
`floor((2j + 1) * V / (2K))` for `0 <= j < K`. Mapping that ordinal back
through the per-media prefix counts gives an exact media-contained interval;
no interval crosses a media boundary. `K` must be positive and no larger than
`V`, so every selected interval is distinct. Every configured bitrate is
applied to those same `K` source intervals. Thus the artifact contains exactly
`K * duration-class-count * bitrate-count` rows while covering the complete
population uniformly by admissible start position rather than by media-file
identity.

No source path is serialized into this donor artifact. Experiment
configuration names the independently content-addressed original-media and
donor datasets; it never names a workstation directory.

## Sampling and coefficient evidence

Source identity deterministically selects a configured duration class, a
configured bitrate, and one actual manifest tile in that class. The loader
requests only that tile's container byte range. It retains configured bitrate,
actual container bits per decoded second, dataset range/retry/byte/time
counters, and decoder wall/CPU time.

Original and refit chirplet rows join through stable complete-row identity.
For complete coefficient row `i`, define

```text
E_zero[i] = ||C[i]||_2^2
E_opus[i] = ||C[i] - C_opus[i]||_2^2
D_pos[i]  = max(E_zero[i] - E_opus[i], 0)
priority[i] = log(D_pos[i] / sum_j E_zero[j])  when D_pos[i] > 0
              -infinity                       otherwise
```

The existing product-refinement reduction propagates those priorities through
the source graph. Positive-reduction coefficient nodes are ancestor-closed to
form the donor comparator support. The run's supplied
`(critical_epsilon, child_logit_tail_mass)` policy is first realized on the
complete intrinsic graph. Its attainable selected coefficient-row count is
the policy row budget. Donor priority density defines one global ordering of
the discretionary coefficient-bearing nodes. The conditioning support is the
longest prefix whose indivisible cumulative row cost fits beneath that budget;
an unaffordable node ends the prefix rather than allowing a later edge to enter
and then disappear at a higher rate. Only afterward is that coefficient support
ancestor-closed, so unselected connector branches never enter the realized
graph. Prefix nesting is the source-side monotonicity required by the positive-
precision epsilon-ZTC transition field. Thus Opus supplies the allocation
ordering, while the one shared run policy controls the rate ceiling for audio
exactly as it does for every other member. The retained
`policy_row_budgets` and `achieved_conditioning_rows` columns expose any
indivisibility gap. Neither the donor bitrate nor model context changes the
complete target.

The same policy row budget is mapped back into the complete source graph's
intrinsic epsilon coordinate for the swept epsilon-ZTC observation. The
inversion retains the roots and mandatory ancestor closure, charges all
coefficient rows on one node indivisibly, and charges connector-only nodes
zero. It chooses the largest attainable row count no greater than the budget
unless the mandatory floor itself is larger. The reported log epsilon is the
midpoint between adjacent distinct finite critical values; the empty
discretionary extreme is
`nextafter(max_finite, +infinity)`, and the all-finite extreme is the inclusive
minimum finite value. A document without a finite coefficient-bearing
transition retains an `observed = false` document slot; its aligned scalar is
storage-only and contributes no epsilon-ZTC target. For observed documents the
scalar is a same-rate coordinate for supervision. The realized target remains the
Opus-distortion-priority ancestor-closed support, not a threshold-generated
substitute.

## Authorized execution boundary

The builder must not run until the entire non-ignored worktree is committed.
After that clean commit, run the following on a machine that can discover the
existing PCM dataset service and has ffmpeg with libopus. The output argument
must be a fresh durable replica directory, not `/tmp`, `/private`, or a
repository checkout:

```sh
python3 tools/build_audio_opus_donor_population.py \
  --configuration configs/sit_audio_chirplet_autoencoding_10min_h200.json \
  --source-member audio_chirplet \
  --output-directory <fresh-durable-replica-directory> \
  --dataset-identity ghost_in_the_shell_audio_opus_donor_v1 \
  --duration-classes-seconds 2 8 16 \
  --source-intervals-per-duration 64 \
  --bitrates-bits-per-second 16000 32000 64000 128000 \
  --ffmpeg-timeout-seconds 120 \
  --maximum-pcm-bytes 6144000 \
  --maximum-packet-bytes 1048576
```

The builder writes the real `dataset_descriptor.json` last. Its printed digest
and exact blob records are then imported into a separately authored donor
dataset fragment and advertised by the normal dataset service. No digest or
experiment configuration is authored before this construction completes.

The completed artifact is advertised without reopening an experiment or
source configuration:

```sh
python3 tools/serve_dataset_replicas.py \
  --dataset-descriptor <fresh-durable-replica-directory>/dataset_descriptor.json \
  --replica-root <fresh-durable-replica-directory> \
  --port 49752 \
  --workers 2
```

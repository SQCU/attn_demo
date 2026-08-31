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

Source identity deterministically selects a configured duration class and one
actual manifest tile in that class. The loader joins every configured bitrate
to that same immutable tile identity and requests the resulting rate ladder.
It fetches the original PCM interval once, not once per bitrate. Rate-major
decoded refits and compact rate-by-document receipts retain configured bitrate,
actual container bits per decoded second, dataset range/retry/byte/time
counters, and decoder wall/CPU time.

Original and refit chirplet rows join through stable complete-row identity.
The join is a literal permutation, not a statistical correspondence.  Let
`C` have shape `N x W` in complete serialized-row order, let `Chat_generator`
have shape `K x N x W` in refit-generator order, and let `p(g)` be the retained
bijection from generator row `g` to complete serialized row `p(g)`.  Then

```text
Chat[k, p(g), lane] = Chat_generator[k, g, lane]
```

for every configured rate `k`.  Equivalently, if `P[g,i]` is the permutation
matrix whose only nonzero in generator row `g` is `P[g,p(g)] = 1`, then each
serialized refit matrix is `P^T Chat_generator[k]`.

Let `valid_count[i]` be the row's runtime coefficient width and define the live
lane mask `M[i,lane] = 1[lane < valid_count[i]]`.  For strictly increasing
configured rates `q[1] ... q[K]`, with `q[0] = 0`, the complete tensor
reduction is

```text
d[0,i] = sum_lane M[i,lane] * C[i,lane]^2
d[k,i] = sum_lane M[i,lane] * (C[i,lane] - Chat[k,i,lane])^2
m[k,i] = min(d[0,i], d[1,i], ..., d[k,i])
g[k,i] = m[k-1,i] - m[k,i]
delta_q[k] = q[k] - q[k-1]
w[i] = sum_(k=1..K) g[k,i] / delta_q[k]
```

The `cummin` is a coefficient-row oracle envelope over the observed rate
ladder.  It absorbs codec non-monotonicity without assuming that increasing an
Opus bitrate improves every chirplet row.  The following statements are
algebraic identities and bounds:

```text
g[k,i] >= 0
sum_(k=1..K) g[k,i] = d[0,i] - m[K,i]
0 <= d[0,i] - m[K,i] <= d[0,i]
```

Because the configured rates are strictly increasing, every
`delta_q[k] > 0`.  With
`delta_min = min_k delta_q[k]`, `delta_max = max_k delta_q[k]`, and
`G[i] = d[0,i] - m[K,i]`, the telescope weight obeys

```text
G[i] / delta_max <= w[i] <= G[i] / delta_min
0 <= w[i] <= d[0,i] / delta_min
```

These bounds concern configured bitrate increments; actual container bitrate
remains separately retained comparator evidence and does not silently replace
`q` in this producer.

For document `d`, let `R_d` be its complete serialized row set and
`Z[d] = sum_(i in R_d) w[i]`.  The producer passes

```text
w_tilde[i] = w[i]  when Z[d(i)] > 0
w_tilde[i] = 1     when Z[d(i)] = 0
```

to the shared selector.  The selector, not the Opus source, performs the
document normalization

```text
pdf[i] = w_tilde[i] / sum_(j in R_d(i)) w_tilde[j].
```

The all-zero-gain case is therefore exactly uniform over that document's
complete rows.  Every gain, producer weight, and normalized PDF entry is
nonnegative.  Rows recovered economically at earlier configured-rate
increments receive more mass.  This is a parallel tensor reduction over the
complete row/rate relation; it constructs no ancestor closure and no
donor-local conditioning support.

This telescope is a coefficientwise prior, not one global Opus operating
point.  Different rows may attain their envelope minima at different rates,
so the vector `m[K,:]` need not equal the chirplet analysis of any single Opus
decode, and the selected coefficient document is not claimed to be an Opus
bitstream.  The donor supplies rowwise evidence about where bitrate purchased
coefficient-space distortion reduction; the shared PDF/budget selector alone
realizes a causally ordered ancestor-closed coefficient document.  The
nonnegativity, telescope identity, and bounds above do not by themselves claim
better task-space support, values, rate, or rendered audio.  Those are
end-to-end evaluation claims and require retained execution evidence from the
immutable donor service.

## Tensor-algebra execution receipt

Revision `a051eaa5` established the tensor algebra now owned by
`complete_coefficient_rate_distortion_prior`; the later source-neutral rename
does not change that receipt's executed revision. The original revision was
pushed to `origin/main` and to workstation branch
`runtime/epsilon-opus-algebra` before execution. A clean
detached worktree at `/home/user/attn_demo-runtime-a051eaa5` compiled the source
and evaluated four configured rate rows over two ragged documents.  The first
document deliberately included rate-nonmonotone row distortions; the second had
no positive reduction at any rate.

Logged workstation result:

```text
OPUS_RAW_WEIGHTS tensor([
  0.0035625000, 0.0007812500, 0.0001054688,
  0.0000125000, 0.0000000000, 0.0000000000
])
OPUS_TELESCOPE_MAX_ABS_RESIDUAL tensor(0.)
OPUS_MIN_LOWER_BOUND_SLACK tensor(0.)
OPUS_MIN_UPPER_BOUND_SLACK tensor(0.)
OPUS_DOCUMENT_PROBABILITY_MASS tensor([1., 1.], dtype=torch.float64)
OPUS_NORMALIZED_PDF_WITH_ZERO_GAIN_FALLBACK tensor([
  0.7984591221, 0.1751006742, 0.0236385930,
  0.0028016107, 0.5000000000, 0.5000000000
], dtype=torch.float64)
```

Thus the production tensor operation, not a narrative extrapolation, exhibits
an exact telescope, nonnegative bound slacks, unit document probability mass,
and the exact uniform fallback for a zero-gain document.  This numerical
exercise used no test file or fixture and did not invoke pytest.  It does not
claim that a particular immutable donor population improves task metrics; that
claim still belongs to retained coefficient-native evaluation evidence.

Selection has exactly two policy operands for each document: one scalar
`coefficient_row_budget` and one nonnegative `complete_coefficient_pdf`
aligned with every row of the already analyzed complete coefficient relation.
Source preparation may realize that scalar from a declared inclusive-uniform
integer distribution for every document; a literal integer is
the point-mass case. The distribution and budget/PDF replay state are outside
the realized two-field policy relation. The uniform producer and the explicitly
configured `opus_rate_telescope_complete_coefficient_rows_v1` producer both
supply that same operand. The Opus producer uses the row-aligned telescope
above and still calls the one shared selector.

The shared selector normalizes the PDF per document and computes every
weighted-without-replacement exponential-race key, document-local rank, node
activation rank, and closure cost as packed tensor reductions. The scalar
budget admits the largest ranked cut before the first unaffordable activation
group. This is not a serial draw or a knapsack fill. Roots and source-mandatory
ancestor closure remain the unavoidable floor. Selected rows are finally
gathered in unchanged generalized-Morton causal order. No epsilon threshold,
child-tail mass, Bernoulli mask, donor-only selector, or post-hoc cap is another
policy path.

The retained audio relation reports `coefficient_row_budgets`, achieved
conditioning rows, mandatory row floors, and donor comparator counts. The
supplied budget is also mapped into the complete intrinsic graph's epsilon
coordinate for the swept epsilon-ZTC observation. This rate-coordinate
inversion retains roots and mandatory closure, charges every coefficient row
owned by a node indivisibly, and charges connector-only nodes zero. An interior
discrete rate interval uses the midpoint between adjacent distinct finite
critical values; the empty discretionary extreme uses
`nextafter(max_finite, +infinity)`, and the all-finite extreme uses the
inclusive minimum finite value. A document without a finite
coefficient-bearing transition retains an `observed = false` document slot;
its aligned scalar is storage-only and contributes no swept-rate target.
Neither donor bitrate nor model context changes the complete coefficient
target.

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

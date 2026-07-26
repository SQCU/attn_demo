# wildcard configs, and SRVQ's wavelet front end

status: both parts are BUILT. part 1 is `wildcard.py`; part 2 is `wavelets.py` +
`srvq.py`.

two things, written together because the second is the first one's first real user.

---

## part 1 — the wildcard configuration model

### the problem

a sweep currently costs one JSON file per point. `configs/` already carries twelve, the
two study arms are required to stay diff-minimal, and provenance is by filename. a
three-point sweep of any codec dimension across two arms means six more files that must
stay in lockstep on every field except the two that vary.

worse, the interesting sweeps are not grids. we want to sample.

### the model

a config value may be a **wildcard**: a declared distribution instead of a literal. at run
start the loader **resolves** every wildcard into a concrete value and persists the
resolved config beside the run, so what was chosen is discoverable after the fact from the
run itself rather than from a filename convention.

```
WILDCARD FORMS (a JSON object with exactly one $-key is a wildcard)

  {"$choice":     [v1, v2, ...]}          uniform over an explicit set
  {"$choice":     [v1, v2], "$p": [.7,.3]} weighted
  {"$uniform":    [lo, hi]}               continuous
  {"$loguniform": [lo, hi]}               continuous, log-spaced (learning rates)
  {"$intuniform": [lo, hi]}               integer, inclusive
  {"$ref":        "path.to.other.key"}    copy another resolved value

anything that is not an object with a single $-key is a literal and is left alone.
nesting: wildcards may appear at any depth, including inside model_config.srvq.
```

### resolution

```
resolve(config, group_seed):
    rng = deterministic_rng(group_seed)
    walk config depth-first in a CANONICAL order (sorted keys) so the sequence of
      draws does not depend on dict iteration order
    for each wildcard encountered, in that order:
        value = draw from its distribution using rng
        record (json_pointer, wildcard_spec, value) in a resolution log
    resolve $ref last, after everything it can point at is concrete
    return concrete_config, resolution_log
```

three properties this must have, in order of how badly they bite if missing:

1. **reproducible.** `resolve(spec, seed)` is a pure function. same spec + same seed →
   same config, on any machine, any torch version. the rng is seeded explicitly and is
   NOT `torch`'s global generator, which the trainer also uses.

2. **group-scoped, not run-scoped — this is BLOCKING, not confound prevention.** the seed
   is a **group seed** shared by every arm of a comparison, and the draw order is
   canonical, so both arms resolve identically for every shared key.

   the first version of this document said per-run draws would "confound" the two-arm
   comparison. that is wrong. **randomizing a nuisance variable independently of the
   treatment does not confound — it marginalizes.** confounding requires the nuisance to
   correlate with the arm. drawn independently of whether MTP is on, per-run families give
   an unbiased estimate of the MTP effect *averaged over the family distribution*, which is
   arguably a more general result than one conditioned on a single family. the cost is
   variance, not bias.

   so group-scoping is a paired-design variance reduction. **whether it buys anything is
   unmeasured** — it depends on how much variance the family actually explains, and no run
   on the current corpus has measured that.

   it also has a cost worth naming: holding the family fixed within a pair means the
   **family x MTP interaction** is estimable only by deliberately running all three blocks,
   not incidentally.

   an arm-varying opt-out is not built. unblocked draws would be a legitimate design
   (marginalize over families), not a mistake — so if the opt-out ever falls out for free,
   it should not be actively prevented.

3. **validated after resolution, not before.** the repo validates model configs by value
   against a declared schema (`config_utils.MODEL_CONFIG_SCHEMA`, extended by
   `model_schema` / `srvq_schema`). a wildcard is not a legal schema value. so:
   resolve first, then validate the concrete result, and additionally validate at
   *declaration* time that every value a wildcard can produce is in-schema — a
   `{"$choice": ["rmsnorm", "layernorm", "banana"]}` should fail when the config is
   written, not on the run that happens to draw `banana`.

### persistence

```
logs/<run_name>-<uuid>/
    resolved_config.json     the fully concrete config, exactly what ran
    resolution.json          [{pointer, spec, value, group_seed}, ...]
```

`resolved_config.json` must be **runnable as-is** — feeding it back reproduces the run
with no wildcards left. that is the test: resolve, write, re-load, assert the second
resolution is a fixed point.

`resolution.json` is what makes post-facto discovery work: "what did run 7 draw for this
key" is a grep, and "collect every run that drew a given value" is a filter over runs
rather than a naming convention nobody maintained.

### what this does NOT do

it is not a scheduler, a search strategy, or a stopping rule. it draws values and writes
down what it drew. anything smarter (bandits, successive halving) is a separate thing that
would consume these logs, and should not be smuggled in here.

---

## part 2 — the wavelet front end

### the specification

> given a pre-transformation into wavelet basis function coefficients, use an internal
> codebook which recovers a sparse subset of ground-truth wavelets, such that the most
> energy — and the most image-semantic content — is recovered at any level of imposed
> sparsity.

```
q90 decode  --W-->  coefficients  --SRVQ-->  sparse support  --W^-1-->  reconstruction
```

the codec's job is **"choose which coefficients survive"**.

### the transform

CDF 9/7, the JPEG 2000 lossy-mode filter, in `wavelets.py`, which implements that one
transform and takes no family argument.

ITU-T Rec. T.800 (08/2002) | ISO/IEC 15444-1:2002 offers exactly two transformations —
Table A.20 lists `9-7 irreversible filter` and `5-3 reversible filter`. clause 3.4 names
the 9-7 pair; clause 3.52 defines *irreversible* as a process that "disallows lossless
recovery … can only lead to lossy compression", and Annex G says the same on the colour
side ("one multiple component transformation is reversible and may be used for lossy or
lossless coding. the other is irreversible and may only be used for lossy coding"). the
corpus is `cjxl -q 90`, so we are lossy, so we take the lossy-mode filter. the forward
lifting steps are F.4.8.2 (`1D_FILTD 9-7I`) and the four lifting parameters plus the
scaling parameter K are Table F.4, verbatim.

boundary handling is JPEG 2000's whole-point symmetric extension, folded to edge
replication; the transform is critically sampled at every level (N samples in, N
coefficients out) and the round trip is exact in exact arithmetic, near-exact in float.

### rounds are scales

`rounds == levels + 1`. round 0 selects within LL_n; round r selects within the (LH, HL,
HH) triple at decomposition level r, coarse to fine. `wavelets.level_map` is that
addressing: `level_map == r` is the support round r may draw from, `level_map <= d` is the
sparsity level "keep levels 0..d".

this is what makes the depth curriculum mean something. truncating after round d **is** the
d-th sparsity level, so `prefix_depth_probabilities` is literally a distribution over
imposed sparsity levels rather than a truncation of an unordered set. the round-causal
structure is unchanged: round r draws fresh queries from the complete support and from
present codes of rounds < r, and nothing subtracts a rounded vector from a latent.

for the corpus's 128x256 page, `levels` is 7 — the structural limit, past which an axis
drops below 2 samples. that gives 8 rounds over sets of 6, 18, 72, 288, 1152, 4608, 18432
and 73728 coefficients, which is 98304 in total: the transform is a change of basis, not a
change of size.

### support, not value

the codebook selects **positions**; the ground-truth coefficient value at each selected
position is retained, unquantized. "recovers a sparse subset of ground-truth wavelets" is a
claim about which wavelets survive, not about what their amplitudes round to.

two things this costs, and neither is hidden:

- **the rate has two parts.** support bits are `code_count * log2(codebook_size)`; value
  bits are `code_count * 32`, because a retained value has to be transmitted and nothing
  quantizes it. a rate quoted as the support alone would describe a codec that cannot be
  decoded. on the shipped layout that is 2304 + 8192 = 10496 bits/page, and the value bits
  dominate.
- **a code stream alone is not an image.** `decode_from_code_tokens` takes the coefficient
  plane as an argument. the ids carry the support; the picture needs the values.

### how a code becomes a position

the selected codebook vector is matched against four small learned key tables — channel,
band (`approx | LH | HL | HH`), row, column — and the position is the argmax of the sum of
the four inner products. the score is additive over the axes, so the joint softmax over the
round's positions factorises into four independent softmaxes and the joint argmax into four
independent argmaxes: the finest round's 73728-way choice is a 3-, a 3-, a 64- and a
128-way one. any single position is still reachable, which is all a slot needs.

the support mask is straight-through — hard union forward, soft outer product backward, no
temperature — so every position in a round receives gradient in proportion to the
coefficient sitting on it. the map from a code id to a position is a function of the
parameters only, so a decoder holding the tables recovers the support from the ids.

there is no learned reconstruction decoder. the reconstruction is `W^-1` of the ground-truth
coefficients on the selected support.

### the null

**top-k by magnitude.** it is what a linear codec does, it is free, and a learned
sparsifier is only interesting if it beats it at equal sparsity — by keeping coefficients
that matter semantically rather than energetically. it is computed on every forward at the
same per-round budget the codec spent (`srvq/null_rmse8`, `srvq/null_psnr`,
`srvq/null_energy_frac`), and `tools/describe_study.py` reports the support size at which
it reaches q90's distortion. it is the zero of the scale, not an arm. if we cannot beat
magnitude-thresholding, the honest result is that we cannot beat magnitude-thresholding.

### matched distortion

the comparison against JPEG XL holds **q90's distortion** and counts the bits each codec
spends to reach it. rate is the result. both codecs are quoted as RMSE in 8-bit code values
against their own input — q90's is `image_arms.render_page`'s `q90_rmse`, the codec's is
`srvq/recon_rmse8` — which is the one scale they share.

`tools/describe_study.py` renders real q90 pages, measures q90's bits and RMSE on them, and
puts the codec's rate arithmetic and the null's matched-distortion support beside them. the
learned codec's place on that axis is what a fit settles and nothing stands in for it.

### the reconstruction domains, and what is actually available

the specification asks for a Wasserstein metric over pixels, an SDF fit and an SVG fit,
measured rather than trained. only the **pixel** domain is defined for the corpus as it
exists:

| arm | SDF ground truth | SVG ground truth |
|---|---|---|
| dragon | exists upstream (`image_arms.edt` builds the field from one) but is not retained | the dragon polyline is genuine vector data and is not retained |
| checker | none — a rotated checkerboard has no outline and no distance function | none |
| subpixel | none retained | real glyph outlines exist upstream in LaTeX; rasterisation throws them away |

so an SDF or SVG target here would be a fit to the reconstruction's own rasterisation
wearing a ground truth's name, and it is not built. what is built is the pixel-domain
Wasserstein-1 (`srvq/recon_w1_8`), exact because a 1-D W1 between two equal-size empirical
samples is the mean absolute difference of their sorted values. it is blind to where a
sample sits, which is why it is reported beside RMSE and not instead of it.

retaining the outlines is a change to `image_arms.render_page` and to the corpus format,
not to the codec.

### utilization is a result

per-round and per-slot utilization, perplexity and dead-code counts are emitted as
telemetry. never as a guard, never as an objective. there is no anti-collapse machinery in
`srvq.py` — no EMA codebook, no dead-code restarts, no rotation trick, no entropy bonus. if
the codebook collapses, that is the finding.

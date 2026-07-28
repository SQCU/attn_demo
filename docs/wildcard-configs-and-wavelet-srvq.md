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
structure is unchanged: at ENCODE time round r draws fresh queries from the complete support
and from present codes of rounds < r, and nothing subtracts a rounded vector from a latent.
at decode time no round attends to anything — see the decode invariant below.

`rounds == levels + 1` is forced: a `levels`-level separable decomposition has exactly
`levels` detail scales plus one approximation, every coefficient belongs to exactly one of
them, and any other count leaves a scale with no round or a round with no scale. `rounds` is
therefore not a config key.

`levels` **is** a config key and it is a declared **search dimension**, not a pin: it sets
the token count and therefore the rate, and the rate is what this study measures. its stated
default is 6, which is the deepest a 320x960 page admits with even axes at every level — the ceiling is a fact about the
shape, but sitting on it is a choice, and calling that choice `FORCED` by pointing at the
ceiling is exactly the laundering `docs/no-inductive-biases.md` §3.3 exists to catch. `slots`
and `codebook_size` are the other two factors of the rate and are declared the same way, in
`lint_study_choices.SEARCH`.

at the default, 8 rounds sit over sets of 6, 18, 72, 288, 1152, 4608, 18432 and 73728
coefficients — 98304 in total: the transform is a change of basis, not a change of size. the
deepest bands are shorter than the 9-tap filter, so their coefficients are mostly boundary;
that shows up in `srvq/support_energy_frac_round` rather than being hidden behind a
shallower cap.

### the bitstream is the code indices

that is the entire bitstream. a code is an **atom**: entry *k* of the (round, slot)
dictionary decodes to one coefficient **position** — (channel, band, row, column) inside
that round's bands — and one **amplitude** to place there, both readouts of that entry's
vector and of nothing else. not a vector of coefficients, not a region, not an offset.

nothing rides alongside. no values, no block exponents, no side channel of any kind. the
rate is `code_count * log2(codebook_size)` and `rate_bits_per_page` has no second term.

this is stated as the two traps it replaces, because both looked like careful engineering
and both were the same mistake:

**trap 1 — retain the ground-truth coefficient at each selected position.** "the values are
the true values" reads as faithful and is not. a float32 coefficient carries an 8-bit
exponent, so keeping it spends 8 bits of per-coefficient dynamic range that no rate
accounting ever charged for: a per-coefficient scale smuggled through a mantissa. it made
the magnitude side of the problem disappear instead of be learned; the values were 78% of
the rate; and the null it implied needed 31,642 *float32* coefficients to match q90, a
strawman because no codec stores float32 coefficients.

**trap 2 — delete the mantissa and add a shared-scale field.** quantize the amplitudes to
fp4 (E2M1) and put the dynamic range in per-block E8M0 exponents, MX-style. this is the same
side channel with better paperwork: **1,264 of 3,568 bits — 35% of the rate** — spent
re-supplying magnitude in parallel. two things make it wrong here rather than merely
expensive:

- MX's block exponent is the right design for a tensor with **no dictionary**. it is what
  nvfp4 is for — activations and weights, where nothing learned can absorb the range. this
  codec *has* a dictionary per `(round, slot)`; the round index already carries the band's
  characteristic magnitude, and the atom carries the rest. a large-amplitude atom and a
  small-amplitude atom are two different entries, and choosing between them is what the
  index already pays 9 bits for. the field expressed, in a per-image channel, what the
  codebook expresses for free — and codebook entries are model weights, amortized over the
  corpus, transmitted zero times.
- **which atom is chosen is learned; a block exponent is a fixed `amax` over 32 elements.**
  half the amplitude information in a supposedly learned sparse coding space would have been
  decided by a heuristic nobody chose.

quantizing the *stored* entries to fp4 was the same error one level down. fp4 binds what is
**transmitted**, and what is transmitted is an index — already discrete, already 9 bits.
constraining the stored values reduced the bitstream by exactly zero bits and then needed a
1,264-bit field to undo. codebook entries live at whatever precision the model trains in.

if the dictionary cannot span the range, **that is a capacity finding** and it is reported
as one. the remedies are more entries or per-round specialization — both declared search
dimensions — and not a side channel under a new name. a trap worth naming for whoever trains
this first: at initialisation every round's entries are drawn from one distribution while
LL₇ coefficients are orders of magnitude larger than the finest band's, so early descent is
dominated by the coarse rounds. per-round magnitude is a thing the dictionary has to
**learn**, which is the point; a data-dependent initialisation would be the side channel
again, wearing an init's clothes.

### the rate, and why the budget closes

```
256 tokens * log2(512)   =  2,304 bits/page   (0.070 bpp)
                                              and there is no second line
```

**2,304 bits is less than the 2,561 it costs to name an arbitrary 256 of 98,304 positions —
before any amplitude at all.** that is not an accounting error and it is not an uncounted
channel:

> there are `codebook_size^code_count` = 512²⁵⁶ = 2²³⁰⁴ distinct token streams, each
> decoding to exactly one reconstruction. so 2,304 bits is not an *estimate* of the
> addressing cost — it **is** the addressing cost, and the budget closes as an identity
> rather than as an inequality.

the 257-bit gap is the measure of the restriction: the codec reaches 2²³⁰⁴ of roughly 2²⁵⁶¹
supports, about one in 2²⁵⁷, and each one it reaches arrives with its amplitudes already
fixed by the dictionary.

what it buys is bounded, and the bound is the point. slot *s* of round *r* can place its
atom at one of at most `codebook_size` positions, so a round reaches at most
`slots * codebook_size` of its own and occupies at most `slots` of them at once:

| round | positions | reachable (ceiling) | realised at init | at once |
|---|---|---|---|---|
| 0 | 6 | 6 (100%) | 6 | 6 |
| 1 | 18 | 18 (100%) | 18 | 18 |
| 2–5 | 72 … 4,608 | all (100%) | 72 … 3,829 | 32 |
| 6 | 18,432 | 16,384 (89%) | 8,314 | 32 |
| 7 | 73,728 | 16,384 (22%) | 12,380 | 32 |

**this is a capacity ceiling and it is the interesting property of the whole approach.** a
learned dictionary buys cheap addressing by being able to point only where it has learned to
point, and the price is distortion. `SRVQCodec.addressing()` is the arithmetic;
`SRVQCodec.reachable_positions()` is how much of it the built model uses, because entries
collide on positions and at initialisation they collide a lot.
`tools/describe_study.py` prints both beside the rate so a reader checks the budget instead
of trusting a total.

### the decode invariant

> **the decoder reads the token stream and fixed shared parameters. it reads nothing derived
> from the image being decoded.**

shared parameters — the codebooks and the four key tables — are legitimate in exactly the
way a JPEG quantization table is: they ship with the decoder, they are identical for every
page, they cost nothing per page. anything computed *from this page* at decode time is an
oracle, and a codec with an oracle is a saliency map with a rate attached.

what enforces it:

- `decode_from_code_tokens(code_tokens)` takes the ids and nothing else. no coefficient
  plane, no scale plane, no encoder call, no ground truth — and nothing left that one could
  be smuggled in as.
- it reaches the codebook through `lookup`, a gather on the parameter table by id. the
  round-causal loop that cross-attends the complete source support is **encoder-side only** —
  it decides *which* id a slot emits. at decode time no round attends to anything, so "what
  do later rounds attend to when there is no source" does not arise.
- the straight-through is written `selected.detach() + (code_query - code_query.detach())`
  and not the reference's `code_query + (selected - code_query).detach()`. same gradient,
  same value in exact arithmetic — but in float `a + (b - a)` is not `b`, and the decoder
  reaches the table through `lookup`, which returns `b`. a load-bearing invariant checked
  with a tolerance is an invariant with an argument attached.
- `tools/describe_study.py` demonstrates it: decode the ids alone and check the
  reconstruction is identical. `tests/test_study_description.py` holds that check, because
  the failure mode is invisible in every rate and distortion number — they all look *better*.

### how a code becomes an atom

the selected codebook vector is matched against four small learned key tables — channel,
band (`approx | LH | HL | HH`), row, column — and the position is the argmax of the sum of
the four inner products. the score is additive over the axes, so the joint softmax over the
round's positions factorises into four independent softmaxes and the joint argmax into four
independent argmaxes: the finest round's 73,728-way choice is a 3-, a 3-, a 64- and a
128-way one. the amplitude is a linear readout of the same vector — a readout rather than a
second table so that an atom is one thing and there is no extra initialisation to justify.

one straight-through and nowhere else: the position field is hard forward and soft backward,
so every position in a round receives gradient in proportion to what sits there. the
amplitude is continuous and needs no relaxation. no temperature. slots landing on the same
position **add**, which is what a dictionary of atoms does.

### the null

**top-k by magnitude.** nothing quantizes it and nothing quantizes the codec's amplitudes,
so the two differ in exactly one thing: *which* coefficients each one keeps. it is computed
on every forward at the same per-round budget (`srvq/null_rmse8`, `srvq/null_psnr`,
`srvq/null_energy_frac`).

it is a **distortion** reference, not a rate reference. pricing it needs a value precision,
which is the question the dictionary answers by not asking it — so where a rate is quoted
for the null it is the **address-only** floor `log2 C(N, k)`, a lower bound on any codec that
transmits its support explicitly. it is the zero of the scale, not an arm. if we cannot beat
magnitude-thresholding, the honest result is that we cannot beat magnitude-thresholding.

### matched distortion

the comparison holds **q90's distortion** and counts the bits each codec spends to reach it.
rate is the result. both codecs are quoted as RMSE in 8-bit code values against their own
input — q90's is `image_arms.render_page`'s `q90_rmse`, the codec's is `srvq/recon_rmse8`.

`tools/describe_study.py` renders real q90 pages and measures. on that batch:

| | bits/page | bpp | at |
|---|---|---|---|
| JPEG XL q90 | 102,700 | 3.134 | RMSE 3.69 |
| SRVQ, whole stream | 2,304 | 0.070 | — untrained |
| top-k null, **address only** | 89,096 | 2.719 | RMSE 3.69, 31,642 of 98,304 coefficients |

the null number is the one to sit with. **naming the support alone — no values at all —
costs 87% of q90's entire budget** to reach q90's distortion in this basis. that is the bar
the dictionary's 2,304 bits has to clear by being restricted rather than by being cheap, and
whether it clears it is what a fit settles. nothing here stands in for that.

*(measured on `tools/describe_study.py`'s two-page batch and the CDF 9/7 basis at 7 levels;
retire the numbers with either.)*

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

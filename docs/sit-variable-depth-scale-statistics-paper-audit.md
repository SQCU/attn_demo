# Variable-depth scale statistics and Spectral Image Tokenizer audit

Status: theory and implementation review, 2026-08-09. The mechanisms below are
implemented as a flat counted sparse codec. Their numerical admission still
requires a corrected dragon/text candidate run.

## What the paper establishes

The motivating work is Carlos Esteves, Mohammed Suhail, and Ameesh Makadia,
[*Spectral Image Tokenizer*](https://arxiv.org/abs/2412.09607), ICCV 2025.
SIT applies a Haar transform, serializes approximation then coarse-to-fine
detail, and assigns a fixed token count to each trained scale. Its scale-causal
ordering supports partial reconstruction, but its learned patch projections
depend on scale shape and its demonstrated resolution range is bounded by the
maximum scale count used in training.

The paper shows that a useful fixed spectral allocation can reconstruct and
generate images. It does not:

- learn per-image epsilon-tree support;
- compare predicted support with corpus support;
- charge an image-level route program;
- establish an open-depth parameterization; or
- show that natural-image sparsity makes arbitrary spatial resolution cheap.

Those are the theoretical and numeric questions this repository adds. Better
tokenizer reconstruction also does not by itself establish better downstream
generation, so reconstruction, sparse rate, route fidelity, and generative
quality remain separate gates.

## Variable depth

Five levels means five recursive dyadic Haar decompositions, not a permanent
codec size. For maximum image edge `D` and target coarsest edge `C`, use

```
L(D, C) = max(0, ceil(log2(D / C))).
```

The curriculum controls the largest `L` sampled now. The data and model ABI
carry ragged scale counts; adding a detail octave adds no tuple member and no
learned scale-specific parameter. Non-square geometry remains explicit rather
than being resized into a same-shape batch.

## Scale-statistics problem

Coarse approximation and fine detail coefficients have different magnitude,
sparsity, and tail laws. Existing fixed-depth experiments already exposed the
practical consequence: order-one position embeddings could overwhelm fine
projected coefficients with RMS near `0.01` to `0.04`, while coarse values were
roughly `3` to `5`. Zero-position initialization fixed that particular
competition, and per-band RMS and support-preserving losses fixed related
gradient imbalance. Neither result alone creates a scale-stationary public
representation.

The representation contract is

```
z_s = x_s / sigma_s
x_hat_s = sigma_hat_s * decode(z_s).
```

`sigma_hat_s` must come from public causal information, never the unseen target
band. The sparse codec encodes one fixed-width normalization program per image
and reconstructs its log gain across the admitted scales. A useful analytic
prior is

```
log sigma_s = a + b*s + r_s,
```

because natural-image wavelet energy is approximately power-law in frequency.
The learned descriptor can represent departures from this affine law without
making metadata length proportional to scale count.

## Weight sharing across octaves

Approximation coefficients have a one-plane grammar. Haar detail octaves share
the same channel by horizontal/vertical/diagonal grammar. The principled
factorization is therefore one approximation projection family and one detail
projection family, shared across all depths:

```
e_A = E_A(normalize_A(x), position)
e_D = E_D(normalize_s(x), relative_octave, position)

x_hat_A = denormalize_A(D_A(h))
x_hat_D = denormalize_s(D_D(h)).
```

Under a pure scale change `x_s = sigma_s z`, independently written linear maps
would satisfy approximately

```
W_encoder,s = W_encoder,D / sigma_s
W_decoder,s = sigma_s * W_decoder,D.
```

After normalization, the shared map should be sufficient. If it is not, the
next admissible model is a small structured residual such as

```
W_s = W_D + A R(s) B,
```

not an unbounded bank of free per-scale matrices. Raw neural weights are not
meaningfully comparable entry by entry because hidden bases have gauge
freedom; compare normalized functions and aligned subspaces.

## Statistical protocol for sharing

Report every statistic by modality, octave, and detail orientation. Use
document bootstrap intervals so coefficients from one image are not treated as
independent samples.

| Question | Measure | Candidate gate |
| --- | --- | --- |
| Did normalization remove the magnitude law? | Median and 95th percentile absolute residual log2 RMS; Spearman residual correlation with octave | median <= 0.25 octave, p95 <= 0.75, absolute rho <= 0.10 |
| Are normalized laws scale-commensurate? | Sliced-Wasserstein distance between octaves divided by the within-octave bootstrap baseline; balanced octave-classifier macro AUC | ratio <= 1.25; AUC <= 0.60 |
| Is normalized input geometry shared? | 95%-energy covariance-subspace overlap using mean squared principal-angle cosine | lower 95% bootstrap bound >= 0.90 |
| Are fitted operators equivalent modulo gauge? | Orthogonal-Procrustes-aligned linear CKA, normalized Frobenius residual, residual singular-value curve | CKA >= 0.95; residual <= 0.15; 95%-energy residual rank <= 10% of width |
| Does sharing preserve the codec function? | Leave-one-octave-out coefficient NLL, reconstruction, epsilon-tree divergence, and matched-wallclock descent | <= 2% NLL/reconstruction regression; <= 0.005 absolute JS regression; held-out descent within matched bootstrap interval |

Compare independent per-octave maps, one shared detail map, and the shared map
plus the smallest residual rank selected by the singular-value curve. Keep the
approximation map separate in all arms. The functional holdout is
authoritative: aligned weights do not admit a regressed codec, and harmless raw
weight differences do not reject interchangeable normalized functions.

## Current sparse implementation

The open-depth codec now has one coefficient-native execution path:

- sources publish `PackedSparseHaarCoefficients` as flat retained-row slabs
  with a device logical count;
- stable physical capacity is `Kcap`, a high-water bound on retained rows, not
  dense coefficient address capacity;
- scale/document offsets are `O(document_count * depth)` and no dense support
  or validity mask is constructed;
- metadata is one fixed-width learned normalization row per image;
- the public route is a fixed number of image-level RVQ IDs whose decoded field
  emits a 16-way successor-mask distribution at visited rows;
- encoder-side and public-route predictions supervise the same successor law;
- per-document ground-truth/model meta-sampling is chosen on device from
  estimator readiness;
- sampled route mistakes remain in the forward task and receive route and
  reconstruction gradients; and
- reconstruction losses and tree-law telemetry reduce directly over counted
  sparse rows.

There are no scale tuples, dense candidate grids, exception rows, exact repair
streams, teacher-forced suffixes, or sparse-to-dense compatibility adapters in
this path. The fixed-depth dense codec remains separately available as a
reference and is not called as a fallback.

## What remains numeric

The implementation makes distribution-commensurate sparsity representable and
gives both mistake classes a task gradient. That is an algorithmic
precondition, not a result. A candidate run must still establish:

1. correct on-demand dragon and locally mirrored/rewrite TinyStories rendering;
2. loss descent and route-head improvement at the early structured checkpoint;
3. convergence of decoded row-count, scale-mass, successor-mask,
   branching-arity, and depth distributions toward the ground-truth mixture;
4. positive net context reduction after charging fixed metadata and route IDs;
5. stable detail-operator sharing under the protocol above; and
6. throughput in the same complexity class as the endorsed dense/reference
   run, with preparation, joins, projection, attention, optimizer, and DiLoCo
   time reported separately.

The candidate is rejected before training if any active path can replace a
learned mistake with ground truth, conceal it in a correction channel, allocate
storage proportional to the dense coefficient universe, or require a new
parameter tensor when one more octave is admitted.

# Sparse autoencoder semantic tire-kicking

## Claim boundary

No completed run currently demonstrates the research claim of a trained
sparse-embedding-support autoencoder.  The repository separately contains
evidence for a dense spectral autoencoder, learnable epsilon-ZTC estimators,
sparse coefficient carriers, and fast counted kernels.  A run that lesions
the decoder, changes the reconstruction task, evaluates an oracle route, or
only fits an estimator does not establish their composition.

The missing experiment is an autoencoder experiment: after ten minutes of
isowallclock optimization, does the same image task still acquire conditional
colour, geometry, covariance, text, and coefficient-band structure when
sparsity operands are progressively enabled?

## What is not evidence

The following are implementation diagnostics, not measurements of neural
learning:

- syntax or import success;
- finite tensors;
- bitwise equality or sensitivity to floating-point reduction order;
- isolated estimator loss without image reconstruction;
- isolated kernel latency;
- a reconstruction obtained through an oracle or ground-truth route; and
- agreement of one residual tensor, gradient tensor, or optimizer update.

In particular, no acceptance test may fire because floating-point reductions
were associated differently.  Reduction order is not a task operand.  An
algorithm whose route, task, or scheduling semantics intentionally depend on
it is not a candidate algorithm; measuring incidental last-bit drift is not a
substitute for training the autoencoder.

Low-level observations are useful only to localize a crash, OOM, corrupted
carrier, or throughput regression after a trained-AE comparison has exposed
one.  They do not certify a sparsity feature.

## One autoencoder relation

All experiments use the same relation:

```text
configured image source
  -> counted coefficient representation
  -> shared token preparation
  -> autoencoder(weights, sparsity operands)
  -> reconstructed coefficient field and epsilon-ZTC fields
  -> shared support-preserving reconstruction and epsilon-ZTC losses
  -> public decode of representative held-out images
```

Dense execution is the identity value of the sparsity operand.  Enabling A,
B, a coefficient budget, RVQ rate, RVQ dropout, or a deeper scale curriculum
changes an operand or its sampling distribution.  It does not select another
renderer, tokenizer, encoder, decoder, reconstruction functional, estimator
functional, trainer, or evaluator.

The dense-limit positive control therefore trains the current implementation
with identity sparsity.  Its purpose is not exact tensor parity with retired
code.  Its purpose is recovery of the endorsed dense run's loss descent and
held-out image distributions under the same ten-minute protocol.

## Dispositive measurements

Every shot publishes representative input/reconstruction panels and the
repository's strict held-out evaluation.  The primary evidence is the
distribution across held-out images and checkpoints of:

- support-preserving coefficient reconstruction loss, including each scale
  band's value error, recovered energy, and document covariance;
- colour-histogram Wasserstein distance, colour-support KL, histogram
  conditioning, recovery fraction, and collapse controls;
- centered spatial correlation, reconstruction covariance, and absolute-error
  covariance relative to the monochrome and white-noise nulls;
- SDF/SVG contour, filled-volume, boundary, texture-support, envelope, region,
  partition, and structure transport;
- multiscale gradient energy and gradient cosine;
- the distribution of complete-story OCR parses of reconstructions against
  OCR parses of their exact input renders: character and word recovery,
  parsed-length support, and paired-versus-mismatched agreement;
- reconstruction improvement as more coefficient scales and decoded rows are
  supplied;
- context conditioning, measured by paired versus deliberately mismatched
  image/latent assignments rather than by visual plausibility alone; and
- A and B continuous epsilon-ZTC loss, field calibration, sampled/ground-truth
  sparsity distributions, row-budget distributions, and per-scale occupied
  support alongside the image measures.

These measures are deliberately distributional and geometric.  A black image,
corpus-colour average, chromatic smear, white noise, unconditional decoder, or
coarse-only reconstruction cannot pass them by exploiting one scalar loss.
No newly invented scalar replaces this panel.

Throughput is reported for accepted full autoencoder updates and public
decode.  It is a performance requirement, not a proxy for reconstruction
quality.

## Feature interventions

Each row below is a complete ten-minute autoencoder intervention.  A feature
is not accepted by an isolated unit probe.

| Intervention | Single changed coordinate | Required evidence |
| --- | --- | --- |
| Current counted representation at dense identity | coefficient carrier implementation only | Recover the trusted dense loss trajectory and strict image distributions; representative dragon and complete-story text figures are mandatory. |
| A field training, no A-authored truncation | train the shared shallow field head while the A sparsity operand remains identity | Dense reconstruction remains intact and A field loss descends on the encoder's actual shallow embeddings. |
| Sampled A support | raise only the scheduled probability of sampling A, retaining its configured nonzero floor | Row counts fall according to the sampled field while reconstruction, band use, conditioning, and A field calibration remain visible. |
| B field training, no B-authored truncation | train the same field operation on encoder residuals while B remains identity | Dense reconstruction remains intact and B improves over the deliberately shallow A estimator without a role-specific forward. |
| Sampled B support | raise only the scheduled probability of sampling B | Public decode uses the sampled B support and preserves improving reconstruction distributions at the measured rate. |
| RVQ/FSQ field program | select the field representation and sampled token rate | Image and field trajectories are compared with the continuous-field control; full-prefix operation precedes any dropout ablation. |
| SoundStream prefix dropout | change only the token-prefix-length distribution | Partial programs acquire useful coarse field descriptions without changing coefficient targets or reconstruction formulas. |
| Coefficient-budget distribution | select the configured continuous/log-uniform budget sampler | The experienced row-count distribution matches the requested run and reconstruction quality is reported as a function of actual budget. |
| Scale-depth curriculum | change only the admitted-depth sampling distribution as estimator fit improves | Deeper draws increase fine-band use and image fidelity without changing the low-depth task. |
| Public encode/decode | evaluate the same learned operands outside the training call | Train and public evaluation report the same route statistics and the public reconstruction figures, never oracle-route substitutes. |
| Activation recomputation | select the backend-independent block checkpoint operand | The same full-AE learning distributions are recovered with lower memory and the measured bandwidth consequence. |
| HumanSand 4-over-6 | select the configured projection/FFN backend at construction | The same full-AE learning distributions are recovered while measuring the expected memory and throughput improvement. |

## Campaign order

1. Run the current implementation at identity sparsity for ten wall-clock
   minutes.  Do not proceed if it fails to recover the endorsed dense task.
2. Train A and B fields on that same autoencoder while routes remain identity.
3. Enable one sampled sparsity operand at a time, beginning at the configured
   nonzero sampling floor, and retain the complete strict image evaluation.
4. Ablate the RVQ field representation and its prefix dropout only after the
   continuous field composition learns.
5. Exercise the configured budget and scale-depth distributions, then compose
   A and B.
6. Run the final four-accelerator DiLoCo shot for ten wall-clock minutes and
   publish its incremental and terminal figures, strict metric distributions,
   route distributions, and accepted-update image bandwidth.

Only those trained autoencoder comparisons can establish sparse embedding
support.  Earlier estimator-only probes, route-only probes, malformed sparse
campaigns, and kernel receipts remain engineering history rather than positive
evidence for the claim.

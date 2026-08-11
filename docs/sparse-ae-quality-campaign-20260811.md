# Sparse AE quality campaign, 2026-08-11

## Outcome

The campaign completed 35 successful ten-minute accelerator shots (350 GPU
minutes) plus two five-minute continuous-field fits (10 GPU minutes): six
accelerator-hours of optimization in total. All reported comparisons use
terminal public decode, not teacher-forced or oracle routing.

The best effective sparse render checkpoint was
`sit_sparse_quality_shot12d_route_rvq_4_10min`. It substantially improved the
previous sparse checkpoint, but did not recover the endorsed dense render
quality. Later shots improved binary edge likelihood without improving image
quality because early route errors compounded into trees containing only
8--21% of the ground-truth rows.

| profile | checkpoint | MSE | spatial correlation | histogram W1 | color-support KL | OCR character recovery | OCR word support |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dragon | endorsed dense | 0.002168 | 0.947927 | 0.014052 | 1.2420 | n/a | n/a |
| dragon | previous sparse | 0.029728 | 0.3540 | 0.075107 | 9.6359 | n/a | n/a |
| dragon | shot12d | 0.015247 | 0.634408 | 0.043434 | 4.3816 | n/a | n/a |
| text | endorsed dense | 0.003067 | 0.979102 | 0.038087 | 3.0525 | 0.5613 | 0.4742 |
| text | previous sparse | 0.085848 | 0.3082 | 0.142369 | 10.0278 | 0.0701 | 0.0 |
| text | shot12d | 0.070892 | 0.561882 | 0.119358 | 6.8579 | 0.0722 | 0.0 |

Evidence is under
`figures/training_evidence/sit_sparse_quality_shot12d_route_rvq_4_10min/`.

## Numerical corrections

- DFT counted-linear carrier tails are now deterministically zeroed before
  fixed-capacity attention consumes them. This removed the initialization-time
  NaNs and made every campaign shot finite.
- The sampling controller now tracks an EMA of route NLL rather than an
  arithmetic EMA of perplexity. The old arithmetic value overflowed to
  infinity and permanently disabled on-policy sampling.
- Sparse trainer gradient clipping now matches the reference field probe, and
  optimizer parameter-prefix rate groups permit composable estimator/RVQ
  learning-rate sweeps without trainer-specific parameter hardcodes.

## Ablations

- Shot 12: RVQ loss weights 0.5, 1, 2, 4. Adam made the scalar mostly
  ineffective for RVQ-owned parameters.
- Shots 13--14: RVQ learning-rate multipliers 2 through 128. No stable route
  improvement.
- Shot 15: gradient norm limits 1, 2, 4, 8. Finite, but no joint A/B solution.
- Shot 16: full estimator learning-rate multipliers 2, 4, 8, 16. Rates above
  4 destabilized field likelihood.
- Shot 17: exact-field-pretrained A/B initialization with base, 2x, 4x, and
  clip-1 optimization. Useful initial structure was erased by sparse training.
- Shot 18: pretrained estimator rates 0, 0.1, 0.25, 0.5. The 0.25 arm put both
  instantaneous route perplexities below the 16-way uniform baseline, but
  public decoding retained only 11.5% of dragon rows and 20.9% of text rows.
- Shot 19: on-policy controller EMA weights 0.25, 0.5, 1.0. EMA-1 sustained
  A/B sampling on 15%/20% of documents, but occupied-row similarity at detail
  scales remained only 5--13%; held-out public decode became sparser and worse.

## Root cause exposed by the campaign

The successful continuous-field probe supervises each coefficient edge with
its literal critical epsilon over all nine historical anchors plus continuous
epsilon samples. The sparse trainer instead derives one binary successor mask
at one sampled epsilon per document. Those observations define the same field
only asymptotically, but they do not provide the same ten-minute learning
problem, especially after an early false-negative edge removes all descendant
training states from the on-policy stream.

Hyperparameter changes can improve edge BCE/NLL while worsening the decoded
tree. Recovering dense-equivalent quality now requires publishing the exact
sparse critical-epsilon edge field from coefficient preparation and applying
the existing continuous-field loss to A and B. The publication can remain
O(KL): scatter each retained coefficient magnitude to its ancestor edge and
perform a keyed segmented maximum. It does not require a dense image, dense
coefficient tree, epsilon grid, or coefficient-capacity mask.

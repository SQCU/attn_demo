# Estimator isolation and restored support-energy gradients

Both estimator heads now detach their production inputs. Their numerical RMS
conditioning uses an identity STE; their per-candidate combined Huber/BCE or
distillation error is divided by its detached magnitude, floored at one, before
candidate/document averaging. Shared feature computation for these heads runs
without an autograd graph. Deep teacher targets remain detached for shallow
training. These are shared implementations, not source-specific branches.

The historical reconstruction construction is active through
`src/data/header.py::task_basis_support_energy_span_objective`. It preserves
relative forward error E/(N+delta), with the recovered prediction-bounded
backward surrogate sqrt(2)*E/sqrt(stopgrad(N+E)+delta). N is gated target energy;
E is gated squared reconstruction error. The exact history and user quotation
are recorded in `docs/coefficient-normalization-authority-history.md`.

The present scope is complete neural patches, as requested, rather than the
historical document/resolution-band aggregation. Raw patch coefficient RMS
sets epsilon gates, while energies are in population-normalized coordinates.
This explicit adaptation leaves c_in/c_out and full coefficient MSE intact.
MSE remains alongside the recovered support term to penalize unsupported
outputs. Each document averages over its complete patch count; all physical
spans use the decoder's existing membership. No second target acquisition,
backbone forward, row-identity reconstruction, or dense epsilon expansion was
introduced. The estimator heads never supply target loss weights.

## Retained production measurements

The existing `tools/measure_task_basis_objective_gradients.py` executed the
production forward/backward on 16 fixed TinyStories evaluation documents on
nkcut2/H200. These are BF16 diagnostic gradients, not Adam updates or training
acceptance. No tests or pytest were added or run.

| Quantity | Isolated heads, MSE | Restored unbounded energy | Final bounded energy |
| --- | ---: | ---: | ---: |
| Reconstruction encoder-backbone gradient L2 | 7.67335 | 22706.29 | 19.20377 |
| Reconstruction coarsest embedding gradient L2 | 13.04657 | 40689.84 | 32.44137 |
| Reconstruction refined embedding gradient L2 | 8.91805 | 28486.39 | 21.75623 |
| Estimator gradient into either embedding/backbone | 0 | 0 | 0 |
| Shallow-head estimator gradient L2 | 2.06885 | 2.06885 | 2.06885 |
| Deep-head estimator gradient L2 | 1.22051 | 1.22051 | 1.22051 |

The head-isolation arm reproduces the earlier MSE loss 2.39510536 and its
embedding gradients. Its normalized estimator objective is 1.89250290 rather
than the earlier raw objective 148.25217. That reduction is intentional loss
scaling, not evidence of improved support prediction.

The unbounded patch-domain execution exposed strong amplification near zero
target energy, so its executed source/evidence were committed before replacing
it with the historical prediction-bounded surrogate. The final relative
forward objective remains approximately 6.844284 million: zero/near-zero target
patches make relative error large at random initialization. This value is not
raw coefficient MSE and not the magnitude of its backward surrogate. The final
output-gradient bound does not bound the entire network Jacobian; the measured
parameter gradients above are the relevant actual evidence.

Historical locations: `500b9353` introduced energy balancing; successful-era
`b524ee5c:codec/sit_continuous_experiment.py` contains both original and
prediction-bounded constructions. `f92df3ae` removed the codec objectives;
`de7c23ec` restored sparse support weighting; `410433d7` shared dense/counted
reductions; `9d2b8d55` deleted that implementation during consolidation.

## Provenance and limits

Head isolation ran at runtime revision dd5589bd against the retained original
patch checkpoint. The new loss changes the recorded configuration contract, so
the old-checkpoint attempt stopped before model execution. After admitting the
new loss configuration at model realization, the existing trainer created a
fresh zero-update initial/final checkpoint pair at d5d6845e. The bounded
measurement ran at f1815f31 with that same pair. Source/configuration under
`src`, `tools`, `codec`, and `configs` agrees between the runtime branch and
main after the final correction. Failed setup logs are retained and are not
successful evaluation evidence.

Checkpoint SHA256 values verified against the runtime originals:

- initial: 006d3c9614808fcaa0dacbd3a3461ca929fe9ee8cb182887a806957bfde086a7
- final: fbc36b12ae7cba170eba76caa2c1f42b86e1d8f9f62007388b7a25ef75a4018a

The adjacent artifact manifest records all retained files, sizes and hashes.
Checkpoint files are the actual runtime outputs; delta transfer reused local
historical checkpoint bytes as a transfer basis, followed by SHA256 verification
of the complete resulting files. No checkpoint metadata was fabricated locally.

No optimizer updates were made in this diagnostic. There is no new claim of
OCR recovery, improved image structure, training bandwidth, or four-source
acceptance. Those require optimization and source-form evaluation.

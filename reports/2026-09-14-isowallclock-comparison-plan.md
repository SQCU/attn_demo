# Ten-minute full-backbone text comparison

> "okay so ten minute isowallclock training comparison and demonstration of any recovery of any structural feature of images/audio/motion (you choose! at least ocr for text containing images!)"
>
> — User, 2026-09-14

Two sequential 600-second full-backbone runs use the same readable TinyStories
source, independent sampling law, initialization seeds, eight-location coefficient
patches, 320-document physical microbatch / 640-document optimizer batch, optimizer
schedule, and fixed evaluation identities. The baseline retains the pre-isolation
shared estimator gradients and coefficient MSE. The corrected arm uses isolated,
STE-conditioned, magnitude-normalized estimator heads and the restored
prediction-bounded epsilon support-energy reconstruction term alongside MSE.
This is a comparison of that combined correction, not attribution to one part.

Baseline runtime source: 15309e3a, derived from 12738e10.
Corrected runtime source: 51d3ec1f, derived from f1815f31; its added comparison
program does not alter model/training execution. Both have the same budget
checkpoint publication change. Every completed optimizer step is synchronized
and a `budget.pt` snapshot is retained only when its completion time is at most
600 seconds. Checkpoint I/O consumes wallclock in both arms. Final snapshots
may contain an over-budget update and are retained as evidence, but never used
as the ten-minute result. Initialization and publication of its snapshot occur
before the training timer, matching the existing trainer.

Hardware: nkcut2, one H200. An existing vLLM engine shares this GPU and was left
running. Per-process GPU utilization is recorded in the baseline artifact tree
across both arms. Thus the experiment is matched training wallclock on a shared
machine, not dedicated-device throughput or a statistically replicated causal
estimate. Initial observations show vLLM consuming about 59–74% of SM activity
and the baseline trainer about 24–39%.

Primary comparison: population mean and variance of complete-target coefficient
MSE over the 16 fixed evaluation documents. Secondary diagnostics after source
RGB synthesis: grayscale Pearson correlation, signed spatial-gradient cosine,
and RGB amplitude MSE on all eight fixed rendered representatives. OCR cohort
membership depends only on successful nonempty input OCR at initialization;
report normalized Levenshtein distance, aggregate character error rate, exact
matches, nonempty outputs and OCR runtime failures. Every representative is
shown side by side without choosing winners after evaluation.

No test files, pytest, source-specific model branches, batch-size changes or
learning-rate changes are part of this experiment. Finite gradient measurements
from the preceding turn do not establish recovery after optimization. Actual
OCR and structural outcomes will be reported even if they remain negative.

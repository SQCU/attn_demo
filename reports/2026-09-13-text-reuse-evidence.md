# Operand reuse execution evidence

Executed revision: `4f697e29`. The existing 320/640 ragged production
text autoembedding run completed 48 updates with initial/middle/final
checkpoints, evaluations, figures, and a verified local retention receipt.
No tests were created or executed.

Changes remove duplicated per-row/channel Haar piece state, reuse adjacent
boundary integrals in registers, skip zero row-weight column queries, replace
63-round digit counting with exact CLZ and active-depth Morton traversal,
stage query/background operands once per source plan, and project native
coverage using views and explicit base offsets. The schedule-copy helper was
deleted. No dense source representation or coefficient incidence table was added.

Initial coefficient MSE is 0.8227571922058243 versus 0.8227571922058325 before
(absolute difference about 8.2e-15). All 32 initial target PNGs matching the
artifact-name selection are byte-identical. This is single-source development
evidence, not four-source acceptance.

Morton median duration fell from 12,790,038 ns to 301,663 ns (42.4x).
Native-row integration median fell from 5,112,816 ns to 4,519,761 ns (1.13x).
These distributions cover different numbers of updates and a shared busy H200.
The first candidate update included approximately 40 seconds of compilation.
Whole-window candidate throughput is therefore not a clean speed comparison.
Matching post-compilation steps 6–24 average 360.10 versus 351.82 documents/s
(1.024x), which does not demonstrate the requested remaining order of magnitude.
The row integration, native sorting, and unattributed gather remain substantial.

[Comparison](2026-09-13-text-reuse-comparison.json),
[kernel profile](2026-09-13-text-reuse-kernels.csv),
[CUDA API profile](2026-09-13-text-reuse-cuda-api.csv),
[receipt](../figures/training_evidence/text_support_reuse_20260913/remote_execution/retention_receipt.json).

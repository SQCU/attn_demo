# Trainer memory bloat forensics, 2026-08-21

The endorsed unbudgeted task does not need larger accelerators.  Its
honest working set is under 2 GiB; the machinery inflated it past
31 GiB.  Measured chain, all on one RTX 5090:

- Honest input: 129.2-129.6 rows per image at batch 128 (about 16.6k
  rows, roughly 1.5 MB of coefficient payload per batch).  Model plus
  optimizer state is receipts-era small (about 2 GiB class).
- With one-graph training updates enabled, the trainer allocated
  27.7 GiB and died requesting 4.5 GiB more before its second telemetry
  tick.  Allocator snapshot at rest after the OOM: 30.5 GiB reserved,
  1.83 GiB live, including a 5.73 GiB CUDA-graph private pool holding
  zero live bytes.  Trace replay found 20.1 GiB live at peak across
  1,444 blocks allocated in C++ capture contexts with no Python frames.
- Identical configuration with `cuda_graph_training_update: false` and
  expandable segments trained the full 600 seconds at 15-17 GiB steady
  state, 619 images/second, honest documents throughout.

Diagnosis: each grow-and-replay capacity generation re-captures the
training-update graphs, and captured pools pin that generation's
workspaces; under the honest task's early capacity climb, several
generations stay resident simultaneously.  The per-row apparent cost of
about 1.4 MiB per 96-byte coefficient row is this multiplication, and
it is visible retroactively in the receipts era (5.6 GiB for 3.8k
stub rows) where small batches kept the absolute number unremarkable.

Defect filing for the execution machinery: on capacity growth, the
prior generation's captured graphs and their private pools must be
destroyed before re-capture, and pool reuse across captures should be
explicit.  Until then, graphless execution is the honest lowering for
capacity-growing tasks.

The first graphless 600-second run was invalidated by GPU cohabitation
(a concurrent 15 GiB process caused 2,475 skipped updates via failed
growth allocations); the rerun on an idle device is the pending receipt.

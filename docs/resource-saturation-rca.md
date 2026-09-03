# RCA: ws-1 resource saturation, 2026-08-13 evening

Status: historical incident analysis, not a launcher or current execution
contract. The commands and process topology described below explain the
2026-08-13 failure and do not authorize direct accelerator execution. Current
workloads enter through the committed detached runner and independent artifact
receipt protocol in
`docs/remote-experiment-evidence-durability.md`.

Observed (by a concurrent session): ~31.9 GiB on GPU 0, ~25.3 GiB on
GPU 1, swap fully consumed, nearly all system RAM used, on a box whose
active workload was nominally one ten-second data-path instrument.
Nothing in that task requires more than a few GiB on one device.

## Causal chain

1. **Double-launch of the instrument (direct cause).** The
   orchestrating session launched the instrument through an ssh
   command that combined the launch with an inline wait loop. The ssh
   observer hit a client-side timeout and was killed — but the remote
   `nohup` run it had started kept executing. The orchestrator,
   seeing only the dead observer, relaunched. Result: two concurrent
   trainer+evaluator quartets, each holding ~24 GiB of VRAM across
   both GPUs and ~20 GiB of host memory — matching the observed
   saturation, and explaining the CUDA OOM recorded inside one of the
   runs (they fought each other for GPU 0).
2. **Compile-worker amplification (undeclared ambient default).**
   Each trainer spawned 32 torch-inductor compile workers and each
   evaluator 16 — pools sized to `nproc` by framework default, each a
   forked full-torch process at ~0.7 GiB RSS. One quartet ≈ 33 GiB of
   host RAM in compile workers alone, for a ten-second probe.
   Nothing in any configuration declares this pool; it is exactly the
   runtime-surprise class this project has been eliminating.
3. **Stale kernel build lengthened the exposure window.** The venv
   carried a pre-restoration de-fault-transformer build (verified:
   the installed `ffn.py` retains the capacity-carrier body and lacks
   the counted-route machinery), so each run paid maximal compile
   time and maximal VRAM, widening the overlap window in which the
   double-launch could collide.
4. **Chronic debris.** An orphaned multiprocessing worker pool
   resident since Aug 07, ~17 GiB of shared segments, and swap filled
   by a week of serially relaunched runs that were never subject to a
   cleanup discipline.
5. **Category error upstream of everything.** The change under
   validation touched only data modules; the proportionate check is
   staging a handful of documents through the source and inspecting
   the published carrier — no trainer, no evaluator subprocess, no
   compile workers, no second GPU. Launching the full training
   instrument to validate a publication filter is what put a
   heavyweight workload on the box at all.

## Remedies

- **Single-flight launches**: a run may be launched only through a
  guard that refuses when the instrument's marker (or any
  training/eval process) is already live on the box; observer death
  must never imply run death, and relaunching without checking is
  prohibited practice.
- **Declare the compile pool**: the trainer/evaluator runtime
  configuration gains an explicit compile-worker count (small), set in
  the runtime section beside the existing cpu-affinity and
  intraop-thread declarations; the ambient nproc default is never
  relied upon.
- **Proportionate validation**: data-module changes are validated by
  exercising the data module (non-persistent commands per the test
  embargo); training instruments are for measuring training.
- **Pin closure** removes the stale-kernel amplifier: venvs return to
  lockfile-resolved builds of the merged mains.
- **Debris hygiene**: stray worker pools and stale swap from
  historical runs are cleared as part of normal operations, and any
  session that launches runs owns their termination.

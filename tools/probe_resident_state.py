"""P1: SM-resident linear state tracking — the foundational latency number.

Tier-3 novel machinery probe (licensed: no vendor ships an ownership/
state runtime for persistent kernels). Measures the cost of one STATE
STEP under three regimes:

  A. resident-linear: a persistent kernel holds a W=128 state vector and
     a (W,W) transition matrix resident; each step is s' = clamp(A@s)
     plus a predicated scatter — the proposed mechanism (refcount/
     readiness/reuse decisions as matvec + scatter-gather).
  B. atomic-flags: global-memory atomic increment + poll per step — the
     mechanism that previously ATE the persistence win (0.96x row).
  C. host-decision: per-step kernel launch with a host-side scalar read
     (.item()) between steps — the data-dependent-launch incumbent the
     roster censuses as scalar_structure_leak / host_sync_in_network.

If A << C and A < B, the qualitative class opens: data-dependent
launches become data-dependent gathers inside one persistent program.
Output: resident_state_probe.json (evidence artifact, identity-stamped).
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import time

import torch
import triton
import triton.language as tl

from direct_style import write_json_atomic

W = 128


@triton.jit
def resident_state_kernel(A_ptr, s_ptr, out_ptr, STEPS: tl.constexpr, W_: tl.constexpr):
    rows = tl.arange(0, W_)
    cols = tl.arange(0, W_)
    A = tl.load(A_ptr + rows[:, None] * W_ + cols[None, :])  # resident transition
    s = tl.load(s_ptr + cols)
    for _step in range(STEPS):
        # state step: matvec + saturation + predicated scatter (the
        # refcount/readiness/reuse decision as linear algebra)
        s_new = tl.sum(A * s[None, :], axis=1)
        s = tl.minimum(s_new, 1.0e6)
        mask = rows % 7 == (_step % 7)
        s = tl.where(mask, s + 1.0, s)
    tl.store(out_ptr + cols, s)


@triton.jit
def atomic_flag_kernel(flag_ptr, out_ptr, STEPS: tl.constexpr):
    v = 0.0
    for _step in range(STEPS):
        old = tl.atomic_add(flag_ptr, 1)
        # poll until the flag reflects our increment (self-satisfied here:
        # measures the atomic+fence cost floor without cross-block deadlock)
        while tl.atomic_add(flag_ptr, 0) < old + 1:
            pass
        v += old
    tl.store(out_ptr, v)


@triton.jit
def trivial_stage_kernel(x_ptr):
    tl.store(x_ptr, tl.load(x_ptr) + 1.0)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4096)
    arguments = parser.parse_args()
    steps = arguments.steps
    device = torch.device("cuda")
    report = {"device": torch.cuda.get_device_name(0), "unix": int(time.time()),
              "schema": 1, "state_width": W, "steps": steps}

    # A. resident-linear
    A = (torch.randn(W, W, device=device) * (0.9 / W)).contiguous()
    s = torch.rand(W, device=device)
    out = torch.empty(W, device=device)
    resident_state_kernel[(1,)](A, s, out, STEPS=steps, W_=W)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(10):
        resident_state_kernel[(1,)](A, s, out, STEPS=steps, W_=W)
    torch.cuda.synchronize()
    per_step_a = (time.perf_counter() - start) / 10 / steps
    report["resident_linear_us_per_step"] = round(per_step_a * 1e6, 4)

    # B. atomic-flag floor
    flag = torch.zeros(1, device=device)
    outb = torch.empty(1, device=device)
    atomic_flag_kernel[(1,)](flag, outb, STEPS=steps)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(10):
        atomic_flag_kernel[(1,)](flag, outb, STEPS=steps)
    torch.cuda.synchronize()
    per_step_b = (time.perf_counter() - start) / 10 / steps
    report["atomic_flag_us_per_step"] = round(per_step_b * 1e6, 4)

    # C. host-decision incumbent (fewer iterations: it is slow)
    # Native torch ops for the incumbent (triton's Python launch path
    # would inflate the ratio dishonestly): one device op + one host
    # scalar read per step — the scalar_structure_leak shape.
    x = torch.zeros(1, device=device)
    host_steps = 500
    for _ in range(20):
        x.add_(1.0); _ = x.item()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(host_steps):
        x.add_(1.0)
        _decision = x.item() > 0
    torch.cuda.synchronize()
    per_step_c = (time.perf_counter() - start) / host_steps
    report["host_decision_us_per_step"] = round(per_step_c * 1e6, 3)

    report["resident_vs_host"] = round(per_step_c / per_step_a, 1)
    report["resident_vs_atomic"] = round(per_step_b / per_step_a, 2)
    write_json_atomic(arguments.out, report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

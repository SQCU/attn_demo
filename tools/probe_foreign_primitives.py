"""Foreign-primitive catalog probe: what can the installed ecosystems bind?

Tier 1 of the lowering constitution: when an artifact class exists in a
foreign compiler ecosystem, we import it by structural matching and run
OUR checking machinery over it — never hand-write it. This probe maps
the reachable catalog surface on the measure host with device evidence:
which primitive instantiations construct, compile, run, and match a
torch reference, at what speed vs the incumbent. Failures are data
(they gate the matching rung closed for that shape class, by name).

Currently probed: the installed `cutlass` Python package (GEMM
instantiations across dtype combinations, including the mixed-input
w8a16 class torch's own binding refuses).

Output: foreign_primitives_probe.json — an evidence artifact consumed
the same way tile_intrinsic_probe.json is: loaded at a boundary,
identity-stamped, fail-closed.
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import time

import torch

from direct_style import attempt, error_string, write_json_atomic


def _timed(fn, iterations=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iterations


def probe_cutlass() -> dict:
    report: dict = {}
    try:
        import cutlass
        report["version"] = getattr(cutlass, "__version__", "unknown")
    except Exception as error:
        return {"importable": False, "error": error_string(error)}
    report["importable"] = True

    m, k, n = 1568, 1024, 4096
    torch.manual_seed(0)
    x_bf16 = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w_bf16 = torch.randn(k, n, device="cuda", dtype=torch.bfloat16) * 0.02
    reference = (x_bf16 @ w_bf16).float()
    incumbent_s = _timed(lambda: x_bf16 @ w_bf16)
    report["incumbent_cublas_us"] = round(incumbent_s * 1e6, 1)

    def gemm_case(name, a, b, out_dtype):
        def build_and_run():
            d = torch.zeros(m, n, device="cuda", dtype=out_dtype)
            c = torch.zeros_like(d)
            plan = cutlass.op.Gemm(element_A=a.dtype, element_B=b.dtype,
                                   element_C=out_dtype, element_D=out_dtype,
                                   element_accumulator=torch.float32,
                                   layout=cutlass.LayoutType.RowMajor)
            plan.run(a, b, c, d, print_module=False)
            torch.cuda.synchronize()
            rel = ((d.float() - reference).abs().max() / (reference.abs().max() + 1e-8)).item()
            speed = _timed(lambda: plan.run(a, b, c, d, print_module=False))
            return {"constructed": True, "max_rel": round(rel, 5),
                    "passed": rel < 0.05, "us": round(speed * 1e6, 1),
                    "vs_cublas": round(incumbent_s / speed, 3)}

        row, error = attempt(build_and_run)
        return row if row is not None else {"constructed": False, "error": error[:200]}

    report["bf16xbf16"] = gemm_case("bf16", x_bf16, w_bf16, torch.bfloat16)

    w8 = w_bf16.to(torch.float8_e4m3fn)
    x8 = x_bf16.to(torch.float8_e4m3fn)
    report["fp8xfp8"] = gemm_case("fp8", x8, w8, torch.bfloat16)
    # The mixed-input class torch._scaled_mm refuses — the w8a16 target:
    report["bf16xfp8_mixed"] = gemm_case("mixed", x_bf16, w8, torch.bfloat16)
    return report


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    dump = {
        "device": torch.cuda.get_device_name(0),
        "capability": ".".join(map(str, torch.cuda.get_device_capability(0))),
        "torch": torch.__version__,
        "unix": int(time.time()),
        "schema": 1,
        "cutlass": probe_cutlass(),
    }
    write_json_atomic(arguments.out, dump)
    print(json.dumps(dump, indent=1))


if __name__ == "__main__":
    main()

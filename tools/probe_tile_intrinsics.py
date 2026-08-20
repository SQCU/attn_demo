"""Device probe: prove cuTile intrinsics and vocabulary ops, dump the evidence.

The partnering mapper for tile_synthesis's rejection reasons: every
``intrinsic_unavailable`` names an intrinsic this probe tries ON DEVICE
(tiny elementwise kernels, compiled and launched, numerics checked
against torch references). The dump (tile_intrinsic_probe.json) is the
metadata the vocabulary resolver consumes — after a probe run, every op
whose intrinsics proved AND whose end-to-end numerics passed synthesizes;
rejection filters stay meaningful because this mapper keeps converting
their reject set into acceptances.

Two phases: (1) intrinsic probes (does ct.maximum exist / compile /
compute right?), (2) op probes — resolve the vocabulary against phase-1
evidence and prove each resolved op's full tile expression against its
torch.nn.functional reference. Ops that are expressible but device-wrong
are recorded refuted and stay out of the vocabulary: acceptance is
evidence-backed, never optimistic.
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import tempfile
import time

import torch

from direct_style import attempt, error_string, write_json_atomic
from tile_synthesis import (
    PROBE_DUMP,
    POINTWISE_CANDIDATES,
    PROVEN_BASELINE,
    resolve_vocabulary,
)

TM, TN = 128, 128
TOLERANCE = 0.03  # bf16 store rounding plus transcendental approximation slack

# intrinsic name -> (tile expression over x, input domain)
INTRINSIC_PROBES = {
    "tanh": ("ct.tanh(x)", "any"),
    "exp": ("ct.exp(x)", "any"),
    "maximum": ("ct.maximum(x, 0.0)", "any"),
    "minimum": ("ct.minimum(x, 0.5)", "any"),
    "where_compare": ("ct.where(x > 0.0, x, 0.0 * x)", "any"),
    "abs": ("ct.abs(x)", "any"),
    "sqrt": ("ct.sqrt(x)", "positive"),
    "log": ("ct.log(x)", "positive"),
    "erf": ("ct.erf(x)", "any"),
}

TORCH_INTRINSIC_REFERENCE = {
    "tanh": torch.tanh,
    "exp": torch.exp,
    "maximum": lambda x: torch.clamp(x, min=0.0),
    "minimum": lambda x: torch.clamp(x, max=0.5),
    "where_compare": lambda x: torch.where(x > 0, x, torch.zeros_like(x)),
    "abs": torch.abs,
    "sqrt": torch.sqrt,
    "log": torch.log,
    "erf": torch.erf,
}

TORCH_OP_REFERENCE = {
    "identity": lambda x: x,
    "gelu": lambda x: torch.nn.functional.gelu(x),
    "gelu_tanh": lambda x: torch.nn.functional.gelu(x, approximate="tanh"),
    "quick_gelu": lambda x: x * torch.sigmoid(1.702 * x),
    "silu": torch.nn.functional.silu,
    "swish": torch.nn.functional.silu,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "exp": torch.exp,
    "relu": torch.nn.functional.relu,
    "relu6": torch.nn.functional.relu6,
    "hardtanh": torch.nn.functional.hardtanh,
    "hardsigmoid": torch.nn.functional.hardsigmoid,
    "hardswish": torch.nn.functional.hardswish,
    "leaky_relu": lambda x: torch.nn.functional.leaky_relu(x, 0.01),
    "elu": torch.nn.functional.elu,
    "mish": torch.nn.functional.mish,
    "softplus": torch.nn.functional.softplus,
    "log_sigmoid": torch.nn.functional.logsigmoid,
    "abs": torch.abs,
    "sqrt": torch.sqrt,
    "erf": torch.erf,
}


def probe_expression(expr: str, domain: str, work_dir: Path, tag: str) -> dict:
    """Compile+launch one elementwise probe kernel; compare against torch."""

    import cuda.tile as ct

    source = "\n".join([
        "import cuda.tile as ct",
        "",
        "",
        "@ct.kernel",
        "def kernel(A, C, tm: ct.Constant, tn: ct.Constant):",
        "    bi = ct.bid(0)",
        "    bj = ct.bid(1)",
        "    x = ct.astype(ct.load(A, index=(bi, bj), shape=(tm, tn)), ct.float32)",
        f"    y = {expr}",
        "    ct.store(C, index=(bi, bj), tile=ct.astype(y, ct.bfloat16))",
        "",
    ])
    path = work_dir / f"probe_{tag}.py"
    path.write_text(source)

    def run() -> float:
        import importlib.util

        spec = importlib.util.spec_from_file_location(f"probe_{tag}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        torch.manual_seed(0)
        a = (torch.randn(TM, TN, device="cuda") * 3.0)
        if domain == "positive":
            a = a.abs() + 0.5
        a = a.to(torch.bfloat16)
        out = torch.empty(TM, TN, device="cuda", dtype=torch.bfloat16)
        ct.launch(torch.cuda.current_stream(), (1, 1, 1), module.kernel, (a, out, TM, TN))
        torch.cuda.synchronize()
        return out.float()

    result, error = attempt(run)
    if error is not None:
        return {"available": False, "error": error, "expr": expr}
    return {"available": None, "raw": result, "expr": expr}  # numerics judged by caller


def judge(row: dict, reference: torch.Tensor) -> dict:
    raw = row.pop("raw", None)
    if raw is None:
        return row
    reference_bf16 = reference.to(torch.bfloat16).float()
    max_rel = ((raw - reference_bf16).abs().max() / (reference_bf16.abs().max() + 1e-8)).item()
    row["max_rel"] = round(max_rel, 5)
    row["available"] = max_rel < TOLERANCE
    if not row["available"]:
        row["error"] = f"numerics refuted: max_rel {max_rel:.4f} >= {TOLERANCE}"
    return row


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROBE_DUMP)
    arguments = parser.parse_args()
    work_dir = Path(tempfile.mkdtemp(prefix="tile_probe_"))
    torch.manual_seed(0)
    base = torch.randn(TM, TN, device="cuda") * 3.0

    intrinsics = {}
    for name, (expr, domain) in INTRINSIC_PROBES.items():
        x = (base.abs() + 0.5) if domain == "positive" else base
        row = probe_expression(expr, domain, work_dir, name)
        row = judge(row, TORCH_INTRINSIC_REFERENCE[name](x.to(torch.bfloat16).float()))
        intrinsics[name] = row
        print(json.dumps({"intrinsic": name, "available": row["available"],
                          "max_rel": row.get("max_rel"), "error": row.get("error")}), flush=True)

    proven = set(PROVEN_BASELINE) | {k for k, r in intrinsics.items() if r["available"]}
    vocabulary = resolve_vocabulary(proven=proven)
    ops = {}
    for op, entry in vocabulary.items():
        reference_fn = TORCH_OP_REFERENCE.get(op)
        if reference_fn is None:
            ops[op] = {"passed": None, "error": "no torch reference registered"}
            continue
        domain = "positive" if op in ("sqrt", "log") else "any"
        x = (base.abs() + 0.5) if domain == "positive" else base
        row = probe_expression(entry["expr"].format(x="x"), domain, work_dir, f"op_{op}")
        row = judge(row, reference_fn(x.to(torch.bfloat16).float()))
        row["passed"] = row.pop("available")
        row["requires"] = entry["requires"]
        ops[op] = row
        print(json.dumps({"op": op, "passed": row["passed"],
                          "max_rel": row.get("max_rel"), "error": row.get("error")}), flush=True)

    # Phase 3: VENDOR epilogues — the intersection choice. Inductor's
    # decomposition is extern cuBLAS GEMM + separate pointwise kernel (the
    # open seam); ours was fused-but-naive GEMM. cuBLASLt's native GEMM
    # epilogues (torch._addmm_activation) are vendor GEMM AND closed seam.
    # Proven here with numerics AND a micro speed ratio vs the unfused
    # pair, so the lowering ladder prefers vendor only on evidence.
    vendor = {}
    for op_name, use_gelu, reference_fn in (
        ("relu", False, lambda z: torch.nn.functional.relu(z)),
        ("gelu", True, lambda z: torch.nn.functional.gelu(z)),
    ):
        def vendor_probe():
            # Multi-shape evidence (review: one shape was doing all-shapes
            # work): transformer-MLP, small-M tail, and conv-like M=N*H*W.
            shapes = ((1568, 768, 3072), (128, 768, 3072), (6272, 192, 768))
            worst_rel, ratios = 0.0, []
            def timed(fn):
                for _ in range(5):
                    fn()
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(50):
                    fn()
                torch.cuda.synchronize()
                return (time.perf_counter() - start) / 50

            per_shape = []
            for m, k, n in shapes:
                torch.manual_seed(0)
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
                b = torch.randn(n, device="cuda", dtype=torch.bfloat16)
                wt = w.t().contiguous()
                fused = torch._addmm_activation(b, x, wt, use_gelu=use_gelu)
                reference = reference_fn(torch.nn.functional.linear(x, w, b).float())
                max_rel = ((fused.float() - reference).abs().max() / (reference.abs().max() + 1e-8)).item()
                worst_rel = max(worst_rel, max_rel)
                fused_s = timed(lambda: torch._addmm_activation(b, x, wt, use_gelu=use_gelu))
                unfused_s = timed(lambda: reference_fn(torch.nn.functional.linear(x, w, b)))
                ratios.append(unfused_s / fused_s)
                per_shape.append({"shape": [m, k, n], "max_rel": round(max_rel, 5),
                                  "fused_us": round(fused_s * 1e6, 1),
                                  "speed_ratio": round(unfused_s / fused_s, 3)})
            # Vendor-vs-synthesis evidence at the tile-eligible shape (review:
            # the displaced alternative was never timed). Best-effort: cuTile
            # synthesis of the same single-op epilogue, bias variant.
            cutile_us = None
            try:
                from tile_synthesis import load_kernel as _lk, write_kernel as _wk
                from cutile_kernels import tile_epilogue_forward as _fwd
                import tempfile as _tf

                path_k, _sig, err = _wk((op_name if op_name != "gelu" else "gelu",), True,
                                        Path(_tf.mkdtemp(prefix="vendor_vs_")))
                if path_k is not None:
                    kern, load_err = _lk(path_k)
                    if kern is not None:
                        m, k, n = shapes[0]
                        torch.manual_seed(0)
                        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
                        b = torch.randn(n, device="cuda", dtype=torch.bfloat16)
                        wt = w.t().contiguous()
                        b2 = b.reshape(1, -1).contiguous()
                        _fwd(x, wt, b2, kern)  # compile before timing
                        cutile_s = timed(lambda: _fwd(x, wt, b2, kern))
                        cutile_us = round(cutile_s * 1e6, 1)
            except Exception as probe_error:
                cutile_us = f"unavailable: {error_string(probe_error)[:80]}"
            return {"max_rel": round(worst_rel, 5), "passed": worst_rel < TOLERANCE,
                    "speed_ratio": round(min(ratios), 3), "per_shape": per_shape,
                    "cutile_us_at_shape0": cutile_us}

        row, error = attempt(vendor_probe)
        if error is not None:
            row = {"passed": False, "error": error}
        vendor[op_name] = row
        print(json.dumps({"vendor_epilogue": op_name, **{k: v for k, v in row.items() if k != "raw"}}), flush=True)

    dump = {
        "device": torch.cuda.get_device_name(0),
        "unix": int(time.time()),
        "tolerance": TOLERANCE,
        "intrinsics": intrinsics,
        "ops": ops,
        "vendor_epilogues": vendor,
    }
    write_json_atomic(arguments.out, dump)
    proven_ops = sorted(k for k, r in ops.items() if r.get("passed"))
    print(json.dumps({"proven_intrinsics": sorted(proven), "proven_ops": proven_ops,
                      "out": str(arguments.out)}))


if __name__ == "__main__":
    main()

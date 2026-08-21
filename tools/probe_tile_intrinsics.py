"""Device probe: prove cuTile intrinsics and vendor epilogues, dump the evidence.

The partnering mapper for tile_synthesis's rejection reasons: every
``intrinsic_unavailable`` names an intrinsic this probe tries ON DEVICE
(tiny elementwise kernels, compiled and launched, numerics checked
against torch references). The dump (schema-stamped, consumed ONLY
through ``lowering_evidence.load_evidence``) is the evidence value the
synthesis and admission layers run on — after a probe run, every traced
chain whose required intrinsics proved synthesizes; rejection filters
stay meaningful because this mapper keeps converting their reject set
into acceptances.

Two phases: (1) intrinsic probes (does ct.maximum exist / compile /
compute right? — including the 3D tile-load forms tile_load_3d_index /
tile_load_3d_flat, the batched-contraction schema's enabling evidence) — the probe surface is checked against the union of
``PRIM_TILE`` requires, so a primitive the derived vocabulary can need
but this probe cannot prove is a LOUD coverage gap in the dump, never a
silent forever-unavailable; (2) vendor epilogues (torch._addmm_activation,
iterating the ONE ``lowering_evidence.VENDOR_FLAG`` table) proven with
numerics AND a micro speed ratio versus the unfused pair. There is no
op-vocabulary phase any more: op admission is derived per call site by
``lowering_semantics.trace_semantics`` against phase-1 intrinsic
evidence, so probing a hand-enumerated op list would re-create the
table this restructure deleted. The vendor-vs-cutile comparison builds
its transient Evidence from THIS run's phase-1 verdicts — never from a
previously dumped file (the old refuted-forever feedback loop).

``--out`` is REQUIRED: where the evidence lands is the caller's named
decision, echoed into round records — no layout-derived default for a
discovery pass to guess at later.
"""

from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import tempfile
import time

import torch

from direct_style import attempt, error_string, write_json_atomic
from lowering_evidence import Evidence, PROVEN_BASELINE, VENDOR_FLAG
from lowering_semantics import PRIM_TILE, trace_semantics
from tile_synthesis import load_kernel, write_kernel

PROBE_SCHEMA = 1  # stamped into the dump; load_evidence refuses unknown versions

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
    # fp8 tile load + in-register convert: the enabling evidence for
    # w8a16 (weight-only) synthesized GEMMs and batched fp8 map GEMMs.
    # torch's op bindings are irrelevant here — we launch what we prove.
    "fp8_load": ("x", "fp8"),
    # Row-reduce surface (derived layer_norm kernels): last-axis
    # reduction, rsqrt, and the (tm, 1) -> (tm, tn) row broadcast. The
    # probe template stores a (tm, tn) tile, so each reduction probe
    # re-enters the row through the SAME broadcast the derived kernels
    # emit: ct.sum(..., keepdims=True) keeps the reduced axis as (tm, 1)
    # so plain arithmetic broadcasts along rows. Without keepdims the
    # (tm,) result aligns to the LAST axis — the transposed broadcast —
    # which numerics refuted on device (max_rel ~0.087), never passed by
    # luck; expressions stay direction-sensitive.
    "sum": ("x - ct.sum(x, axis=1, keepdims=True) * (1.0 / tn)", "any"),
    "var": ("x / (ct.var(x, axis=1) + 1.0)", "any"),
    "rsqrt": ("ct.rsqrt(x)", "positive"),
    "row_broadcast": ("x * (0.001 * ct.sum(x, axis=1, keepdims=True) + 1.0)", "any"),
}

TORCH_INTRINSIC_REFERENCE = {
    "fp8_load": lambda x: x,
    "tanh": torch.tanh,
    "exp": torch.exp,
    "maximum": lambda x: torch.clamp(x, min=0.0),
    "minimum": lambda x: torch.clamp(x, max=0.5),
    "where_compare": lambda x: torch.where(x > 0, x, torch.zeros_like(x)),
    "abs": torch.abs,
    "sqrt": torch.sqrt,
    "log": torch.log,
    "erf": torch.erf,
    "sum": lambda x: x - x.sum(dim=1, keepdim=True) / x.shape[1],
    "var": lambda x: x / (torch.var(x, dim=1, correction=0, keepdim=True) + 1.0),
    "rsqrt": torch.rsqrt,
    "row_broadcast": lambda x: x * (0.001 * x.sum(dim=1, keepdim=True) + 1.0),
}

# 3D tile-load probes: the enabling evidence for the batched-contraction
# (bmm) schema in tile_synthesis. Two plausible forms, each its own
# named entry so the dump records which form the device actually
# accepts (an absence is a finding, exactly like erf's):
#   index — a 3D grid axis for batch (ct.bid(2)) with 3D ct.load /
#           ct.store indexing and (1, tm, tk) tiles feeding ct.mma;
#   flat  — already-proven 2D loads over batch-offset flattened
#           (B*M, K) / (B*K, N) views, the batch arithmetic riding
#           ct.bid(2) in tile-row units.
# Each probe is a miniature bmm judged against a torch.bmm slice
# reference — 3D-load evidence that never fed ct.mma would be too weak
# to license the synthesis schema that consumes it.
B3, M3, N3, K3 = 4, 128, 128, 128
TM3, TN3, TK3 = 64, 64, 64

LOAD_3D_EXPR = {
    "tile_load_3d_index": "ct.load(A, index=(bz, bi, k), shape=(1, tm, tk))",
    "tile_load_3d_flat": "ct.load(A2d, index=(bz * mt + bi, k), shape=(tm, tk))",
}

LOAD_3D_SOURCES = {
    "tile_load_3d_index": "\n".join([
        "import cuda.tile as ct",
        "",
        "",
        "@ct.kernel",
        "def kernel(A, B, C, tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):",
        "    bi = ct.bid(0)",
        "    bj = ct.bid(1)",
        "    bz = ct.bid(2)",
        "    acc = ct.zeros((1, tm, tn), dtype=ct.float32)",
        "    for k in range(ct.num_tiles(A, axis=2, shape=(1, tm, tk))):",
        "        a = ct.load(A, index=(bz, bi, k), shape=(1, tm, tk))",
        "        b = ct.load(B, index=(bz, k, bj), shape=(1, tk, tn))",
        "        acc = ct.mma(a, b, acc)",
        "    ct.store(C, index=(bz, bi, bj), tile=ct.astype(acc, ct.bfloat16))",
        "",
    ]),
    "tile_load_3d_flat": "\n".join([
        "import cuda.tile as ct",
        "",
        "",
        "@ct.kernel",
        "def kernel(A, B, C, mt: ct.Constant, kt: ct.Constant,",
        "           tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):",
        "    bi = ct.bid(0)",
        "    bj = ct.bid(1)",
        "    bz = ct.bid(2)",
        "    acc = ct.zeros((tm, tn), dtype=ct.float32)",
        "    for k in range(kt):",
        "        a = ct.load(A, index=(bz * mt + bi, k), shape=(tm, tk))",
        "        b = ct.load(B, index=(bz * kt + k, bj), shape=(tk, tn))",
        "        acc = ct.mma(a, b, acc)",
        "    ct.store(C, index=(bz * mt + bi, bj), tile=ct.astype(acc, ct.bfloat16))",
        "",
    ]),
}


def load_3d_operands() -> tuple:
    """Seeded (B, M, K) x (B, K, N) bf16 operands — one construction
    shared by every 3D probe form and by main's torch.bmm reference."""

    torch.manual_seed(0)
    a = (torch.randn(B3, M3, K3, device="cuda") * 0.5).to(torch.bfloat16)
    b = (torch.randn(B3, K3, N3, device="cuda") * 0.5).to(torch.bfloat16)
    return a, b


def probe_load_3d(name: str, work_dir: Path) -> dict:
    """Compile+launch one 3D tile-load probe form (a miniature bmm);
    numerics are judged by the caller against the torch.bmm reference."""

    import cuda.tile as ct

    path = work_dir / f"probe_{name}.py"
    path.write_text(LOAD_3D_SOURCES[name])

    def run():
        import importlib.util

        spec = importlib.util.spec_from_file_location(f"probe_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        a, b = load_3d_operands()
        # NaN-filled output: a form whose batch axis is dead leaves
        # foreign batches unwritten, and NaN refutes the numerics
        # instead of comparing against stale allocator bytes.
        out = torch.full((B3, M3, N3), float("nan"), device="cuda", dtype=torch.bfloat16)
        grid = (M3 // TM3, N3 // TN3, B3)
        if name == "tile_load_3d_flat":
            args = (a.view(B3 * M3, K3), b.view(B3 * K3, N3), out.view(B3 * M3, N3),
                    M3 // TM3, K3 // TK3, TM3, TN3, TK3)
        else:
            args = (a, b, out, TM3, TN3, TK3)
        ct.launch(torch.cuda.current_stream(), grid, module.kernel, args)
        torch.cuda.synchronize()
        return out.float()

    result, error = attempt(run)
    if error is not None:
        return {"available": False, "error": error, "expr": LOAD_3D_EXPR[name]}
    return {"available": None, "raw": result, "expr": LOAD_3D_EXPR[name]}


# torch references for the vendor epilogue ops named by VENDOR_FLAG (the
# API-surface table itself lives ONCE in lowering_evidence).
VENDOR_REFERENCE = {
    "relu": torch.nn.functional.relu,
    "gelu": torch.nn.functional.gelu,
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
        if domain == "fp8":
            a = a.to(torch.float8_e4m3fn)
        else:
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
    parser.add_argument("--out", type=Path, required=True,
                        help="where the evidence dump lands — a named boundary "
                             "decision, never a layout-derived default")
    arguments = parser.parse_args()
    work_dir = Path(tempfile.mkdtemp(prefix="tile_probe_"))
    device_name = torch.cuda.get_device_name(0)
    torch.manual_seed(0)
    base = torch.randn(TM, TN, device="cuda") * 3.0

    # Coverage check: the probe surface must contain every intrinsic any
    # PRIM_TILE primitive can require. A gap is recorded LOUDLY in the
    # dump — the affected primitives would otherwise be
    # 'intrinsic_unavailable' forever with a reject reason pointing at a
    # probe that never tries them.
    required = set()
    for entry in PRIM_TILE.values():
        required.update(entry.get("requires", ()))
    coverage_gap = sorted(required - set(INTRINSIC_PROBES))
    if coverage_gap:
        print(json.dumps({"probe_coverage_gap": coverage_gap,
                          "note": "PRIM_TILE requires intrinsics this probe has no expression for"}),
              flush=True)

    intrinsics = {}
    for name, (expr, domain) in INTRINSIC_PROBES.items():
        x = (base.abs() + 0.5) if domain == "positive" else base
        row = probe_expression(expr, domain, work_dir, name)
        if domain == "fp8":
            reference = TORCH_INTRINSIC_REFERENCE[name](x.to(torch.float8_e4m3fn).float())
        else:
            reference = TORCH_INTRINSIC_REFERENCE[name](x.to(torch.bfloat16).float())
        row = judge(row, reference)
        intrinsics[name] = row
        print(json.dumps({"intrinsic": name, "available": row["available"],
                          "max_rel": row.get("max_rel"), "error": row.get("error")}), flush=True)

    # 3D tile-load forms land in the SAME intrinsics table, so
    # load_evidence admits a proven form with no loader change; a
    # failing form is a recorded finding, never a silent absence.
    bmm_a, bmm_b = load_3d_operands()
    load_3d_reference = torch.bmm(bmm_a.float(), bmm_b.float())
    for name in LOAD_3D_SOURCES:
        row = judge(probe_load_3d(name, work_dir), load_3d_reference)
        intrinsics[name] = row
        print(json.dumps({"intrinsic": name, "available": row["available"],
                          "max_rel": row.get("max_rel"), "error": row.get("error")}), flush=True)

    proven = set(PROVEN_BASELINE) | {k for k, r in intrinsics.items() if r["available"]}

    # Phase 2: VENDOR epilogues — the intersection choice. Inductor's
    # decomposition is extern cuBLAS GEMM + separate pointwise kernel (the
    # open seam); ours was fused-but-naive GEMM. cuBLASLt's native GEMM
    # epilogues (torch._addmm_activation) are vendor GEMM AND closed seam.
    # Proven here with numerics AND a micro speed ratio vs the unfused
    # pair, so the lowering ladder prefers vendor only on evidence. The op
    # set iterates lowering_evidence.VENDOR_FLAG — the ONE declaration of
    # torch._addmm_activation's API surface.
    vendor = {}
    for op_name, use_gelu in VENDOR_FLAG.items():
        reference_fn = VENDOR_REFERENCE.get(op_name)
        if reference_fn is None:
            vendor[op_name] = {"passed": False,
                               "error": f"no torch reference registered for vendor op {op_name}"}
            print(json.dumps({"vendor_epilogue": op_name, **vendor[op_name]}), flush=True)
            continue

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
            # synthesis of the traced single-op epilogue, bias variant. The
            # transient Evidence is built from THIS run's phase-1 verdicts —
            # never from a previously dumped file (no refuted-forever loop).
            cutile_us = None
            try:
                from cutile_kernels import tile_epilogue_forward as _fwd

                traced, trace_reason = trace_semantics(reference_fn)
                if traced is None:
                    cutile_us = f"unavailable: {trace_reason[:80]}"
                else:
                    in_run_evidence = Evidence(
                        probe={},
                        identity={"path": "<in-run phase-1 evidence>", "sha256": None,
                                  "device": device_name, "unix": int(time.time()),
                                  "schema": PROBE_SCHEMA},
                        kernel_dir=Path(tempfile.mkdtemp(prefix="vendor_vs_")),
                        proven=set(proven), vendor={})
                    path_k, _sig, err = write_kernel([traced], True, in_run_evidence)
                    if path_k is not None:
                        kern, load_err = load_kernel(path_k)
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
                    else:
                        cutile_us = f"unavailable: {str(err)[:80]}"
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
        "schema": PROBE_SCHEMA,
        "device": device_name,
        "unix": int(time.time()),
        "tolerance": TOLERANCE,
        "probe_coverage_gap": coverage_gap,
        "intrinsics": intrinsics,
        "vendor_epilogues": vendor,
    }
    write_json_atomic(arguments.out, dump)
    print(json.dumps({"proven_intrinsics": sorted(proven),
                      "vendor_passed": sorted(k for k, r in vendor.items() if r.get("passed")),
                      "probe_coverage_gap": coverage_gap,
                      "out": str(arguments.out)}))


if __name__ == "__main__":
    main()

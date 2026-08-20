"""Capture Inductor's post-fusion plan as another representation of the pair.

Inductor's scheduler IS a lowering of the same program: its post-fusion
node partition, per-kernel byte traffic, and its own runtime estimates are
the counterfactual "what Inductor would do". Capturing it during the
baseline compile (the same JIT that produces the measured row — no extra
key) gives the third aligned representation, keyed back to source via
origin stack traces.

``capture()`` patches ``Scheduler.__init__`` for the duration of a
compile and records, per post-fusion node: constituent buffer names,
origin (file, line) set, read/write byte hints, and Inductor's estimated
runtime. ``predict_interventions(plan, snapshot)`` then applies the
composition rule: an intervention is authorized only when the cross-IR
analysis predicts a win —

* **fused region (cuTile)**: only if the chain's producer and consumer
  land in *different* Inductor kernels (Inductor failed to fuse the seam)
  and the intermediate write bytes exceed a threshold; if Inductor already
  fused them, the seam is closed and we must not reopen it.
* **fp8 GEMM**: only if the site's GEMM is compute-bound (arithmetic
  intensity above the device bf16 ridge with margin), so halving compute
  can pay for quantization traffic.

No prediction, no rewrite. ``restrict_plan`` is the enforcement of that
rule: the round harness restricts a plan to the authorized site sets
here, beside the predictor, instead of with inline copies.

Error-channel semantics: every per-kernel field is read through
``direct_style.attempt``. A failed read leaves the field ``None``
(unknown — never a fabricated 0 or a partial sum) and lands the labeled
error string in the kernel record's ``errors`` list.
``predict_interventions`` keeps *unknown* distinct from *measured
small*: a seam whose write bytes could not be captured is vetoed as
"seam bytes unknown (capture error: ...)", not "below threshold", and a
site with no runtime estimate because estimation raised is vetoed as
"no runtime estimate (capture error)", never "runtime too small".
``capture()`` yields a fresh snapshot list per invocation — data and
error records travel in the yielded value, not through a module global.
"""

from __future__ import annotations

import contextlib
import re

from cutile_kernels import FP8_RUNGS
# Device facts live in device_model; the ridge is re-exported here because
# typed_backend imports BF16_RIDGE_FLOPS_PER_BYTE from this module.
from device_model import BF16_RIDGE_FLOPS_PER_BYTE, RIDGE_MARGIN, HBM_BW_BYTES_PER_US, MIN_SEAM_SAVED_US, BOUNDARY_US
from direct_style import attempt, error_string

FILE_LINE = re.compile(r'File "([^"]+)", line (\d+)')

SEAM_BYTES_THRESHOLD = 1 << 20  # 1 MiB intermediate: below this a seam is noise


def _node_record(node) -> dict:
    """Record one post-fusion node, attempt() per field.

    Fields that could not be read stay ``None`` (byte counts are never a
    partial sum or a fabricated 0) and the labeled failure lands in
    ``record["errors"]`` so downstream vetoes can tell unknown from small.
    """

    record = {
        "name": node.get_name(),
        "buffers": sorted(node.get_buffer_names()) if hasattr(node, "get_buffer_names") else [],
        "origins": [],
        "read_bytes": None,
        "write_bytes": None,
        "estimated_runtime": None,
        "errors": [],
    }

    runtime, error = attempt(lambda: float(node.get_estimated_runtime()))
    if error is None:
        record["estimated_runtime"] = runtime
    else:
        record["errors"].append("estimated_runtime: " + error)

    def collect_origins():
        origins = []
        for sub in node.get_nodes():
            ir_node = getattr(sub, "node", None)
            for origin in getattr(ir_node, "origins", []) or []:
                trace = (origin.meta or {}).get("stack_trace") or ""
                origins.extend(FILE_LINE.findall(trace))
        return origins

    origins, error = attempt(collect_origins)
    if error is None:
        record["origins"] = sorted(set(origins))
    else:
        record["errors"].append("origins: " + error)

    def count_bytes(deps):
        return sum(int(dep.numbytes_hint()) for dep in deps)

    read_bytes, error = attempt(lambda: count_bytes(node.read_writes.reads))
    if error is None:
        record["read_bytes"] = read_bytes
    else:
        record["errors"].append("read_bytes: " + error)

    write_bytes, error = attempt(lambda: count_bytes(node.read_writes.writes))
    if error is None:
        record["write_bytes"] = write_bytes
    else:
        record["errors"].append("write_bytes: " + error)

    return record


@contextlib.contextmanager
def capture():
    """Snapshot Inductor's post-fusion plan into a fresh local list and
    yield it: ``with capture() as snapshots:``. One invocation, one list —
    nested or repeated captures never share state, and the module-global
    Error records
    (``{"error": ...}``) land in the same yielded list as data snapshots,
    so callers see capture failures instead of silently losing them.
    Forces cache-off within the scope: a warm FX-graph-cache compile
    constructs no Scheduler, which would otherwise yield an empty
    snapshot that downstream logic could misread as "nothing to do"
    (silent wrong science)."""

    import torch._inductor.config as inductor_config
    from torch._inductor.scheduler import Scheduler

    snapshots: list[dict] = []
    original = Scheduler.__init__
    saved_cache_flags = (
        getattr(inductor_config, "fx_graph_cache", None),
        getattr(inductor_config, "fx_graph_remote_cache", None),
    )
    if hasattr(inductor_config, "fx_graph_cache"):
        inductor_config.fx_graph_cache = False
    if hasattr(inductor_config, "fx_graph_remote_cache"):
        inductor_config.fx_graph_remote_cache = False

    def wrapped(self, nodes):
        original(self, nodes)
        try:
            snapshots.append({
                "kernels": [_node_record(n) for n in self.nodes],
            })
        except Exception as error:
            snapshots.append({"error": error_string(error)})

    Scheduler.__init__ = wrapped
    try:
        yield snapshots
    finally:
        Scheduler.__init__ = original
        if hasattr(inductor_config, "fx_graph_cache") and saved_cache_flags[0] is not None:
            inductor_config.fx_graph_cache = saved_cache_flags[0]
        if hasattr(inductor_config, "fx_graph_remote_cache") and saved_cache_flags[1] is not None:
            inductor_config.fx_graph_remote_cache = saved_cache_flags[1]


def site_location(site: str) -> tuple[str, str]:
    """Parse a plan site string ``module:Qual.fn@line`` to (file suffix, line).

    Single authority for the site micro-format written by
    infer_numeric_refinements; consumers import this instead of keeping
    their own copies.
    """

    function, _, line = site.rpartition("@")
    module = function.split(":")[0]
    return (module.replace(".", "/") + ".py", line)


_site_location = site_location  # compatibility alias for existing callers


def _kernels_at(snapshot: dict, location: tuple[str, str]) -> list[dict]:
    file_suffix, line = location
    hits = []
    for kernel in snapshot.get("kernels", []):
        for file_path, kernel_line in kernel["origins"]:
            if file_path.endswith(file_suffix) and kernel_line == line:
                hits.append(kernel)
                break
    return hits


def gemm_intensity(m: int, k: int, n: int) -> float:
    """MACs per element moved for an (m,k)x(k,n) GEMM.

    Compared against BF16_RIDGE_FLOPS_PER_BYTE (flops/byte): dimensionally
    consistent for bf16 only because 2 flops/MAC cancels 2 bytes/element.
    Revisit before feeding fp8/fp4 element sizes through the same gate.
    """

    return (m * k * n) / max(m * k + k * n + m * n, 1)


def ai_pays(m: int, k: int, n: int) -> bool:
    """True when the GEMM is compute-bound enough for fp8 to pay:
    intensity above RIDGE_MARGIN x the device bf16 ridge."""

    return gemm_intensity(m, k, n) > RIDGE_MARGIN * BF16_RIDGE_FLOPS_PER_BYTE


def restrict_plan(plan: dict, fp8_sites: set[str] | None = None, chain_sites: set[str] | None = None) -> dict:
    """Return a NEW plan restricted to the given site sets (no mutation).

    ``None`` on either axis means no restriction on that axis. The fp8
    restriction keeps every non-fp8-rung entry and filters entries whose
    rung is in FP8_RUNGS to ``fp8_sites``; the chain restriction filters
    ``fused_chains`` to ``chain_sites``. This is the composition rule's
    enforcement — no prediction, no rewrite — kept beside the predictor
    so the round harness and its bisection salvage cannot drift.
    """

    restricted = dict(plan)
    if chain_sites is not None:
        restricted["fused_chains"] = [
            chain for chain in plan.get("fused_chains", []) if chain.get("site") in chain_sites
        ]
    if fp8_sites is not None:
        restricted["plan"] = [
            entry for entry in plan.get("plan", [])
            if entry.get("rung") not in FP8_RUNGS or entry.get("site") in fp8_sites
        ]
    return restricted


def _capture_errors(kernels: list[dict], prefix: str = "") -> str:
    """Join the (optionally prefix-filtered) capture errors across kernels."""

    joined = "; ".join(
        error for kernel in kernels for error in kernel.get("errors", [])
        if error.startswith(prefix)
    )
    return joined[:200]


def predict_interventions(plan: dict, snapshot: dict, shapes: dict | None = None) -> dict:
    """Authorize interventions only where the composed analysis predicts a win."""

    authorized = {"cutile_chain": [], "fp8": [], "vetoed": []}
    origin_errors = sum(
        1 for kernel in snapshot.get("kernels", [])
        if any(error.startswith("origins:") for error in kernel.get("errors", []))
    )
    no_match_note = f"; {origin_errors} kernels had origin capture errors" if origin_errors else ""
    for chain in plan.get("fused_chains", []):
        if "site" not in chain:
            continue
        location = site_location(chain["site"])
        kernels = _kernels_at(snapshot, location)
        if not kernels:
            authorized["vetoed"].append({"kind": "chain", "site": chain["site"], "reason": "no inductor kernel matched (site not executed or provenance missing)" + no_match_note})
            continue
        # Per-INSTANCE certification: one source line matches every repeated
        # block's kernels, so kernel count says nothing. The seam is open in
        # an instance iff a kernel contains the producer line but not the
        # activation line; it is fused iff a kernel contains both.
        act_line = str(chain.get("act_line") or "")
        producer_only = []
        fused_instances = 0
        for kernel in kernels:
            lines = {line for _f, line in kernel["origins"]}
            if act_line and act_line in lines:
                fused_instances += 1
            else:
                producer_only.append(kernel)
        if act_line and not producer_only:
            authorized["vetoed"].append({"kind": "chain", "site": chain["site"], "reason": f"inductor fused the seam in all {fused_instances} instances"})
            continue
        open_kernels = producer_only if act_line else kernels
        unknown = [kernel for kernel in open_kernels if kernel.get("write_bytes") is None]
        if unknown:
            detail = _capture_errors(unknown, "write_bytes:") or "no byte hint recorded"
            authorized["vetoed"].append({"kind": "chain", "site": chain["site"], "reason": f"seam bytes unknown (capture error: {detail})"})
            continue
        # Profitability in TIME across ALL open instances (device_model):
        # each closed seam saves the intermediate's write+readback traffic
        # plus one launch boundary. The old per-instance byte threshold
        # vetoed many-small-seam chains whose TOTAL saving is real — the
        # 10-50ms window-attention regime the expectation ranking flags.
        total_bytes = sum(kernel["write_bytes"] for kernel in open_kernels)
        predicted_us = (2 * total_bytes) / HBM_BW_BYTES_PER_US + len(open_kernels) * BOUNDARY_US
        if predicted_us < MIN_SEAM_SAVED_US:
            authorized["vetoed"].append({"kind": "chain", "site": chain["site"], "reason": f"predicted {predicted_us:.1f}us saved below {MIN_SEAM_SAVED_US}us ({len(open_kernels)} open instances, {total_bytes} bytes)"})
            continue
        authorized["cutile_chain"].append({
            "site": chain["site"],
            "open_instances": len(open_kernels),
            "fused_instances": fused_instances,
            "predicted_seam_bytes_saved": total_bytes,
            "predicted_us_saved": round(predicted_us, 1),
        })
    for entry in plan.get("plan", []):
        if entry.get("rung") not in FP8_RUNGS:
            continue
        location = site_location(entry["site"])
        kernels = _kernels_at(snapshot, location)
        if not kernels:
            authorized["vetoed"].append({"kind": "fp8", "site": entry["site"], "reason": "no inductor kernel matched" + no_match_note})
            continue
        shape = (shapes or {}).get(entry["site"])
        if shape is None:
            # Without shapes, use Inductor's own estimate: only large GEMMs
            # (estimated runtime above 50us) can amortize dynamic quant.
            runtimes = [kernel["estimated_runtime"] for kernel in kernels if kernel.get("estimated_runtime") is not None]
            if not runtimes and any(kernel.get("errors") for kernel in kernels):
                detail = _capture_errors(kernels)
                authorized["vetoed"].append({"kind": "fp8", "site": entry["site"], "reason": f"no runtime estimate (capture error: {detail})"})
                continue
            runtime = max(runtimes) if runtimes else 0
            if runtime and runtime > 5e-5:
                authorized["fp8"].append({"site": entry["site"], "basis": f"inductor est {runtime:.2e}s"})
            else:
                authorized["vetoed"].append({"kind": "fp8", "site": entry["site"], "reason": f"inductor est runtime {runtime} too small to amortize quantization"})
            continue
        m, k, n = shape
        intensity = gemm_intensity(m, k, n)
        if ai_pays(m, k, n):
            authorized["fp8"].append({"site": entry["site"], "basis": f"AI {intensity:.0f} > {RIDGE_MARGIN:g}x ridge"})
        else:
            authorized["vetoed"].append({"kind": "fp8", "site": entry["site"], "reason": f"AI {intensity:.0f} below {RIDGE_MARGIN:g}x ridge (memory-bound; fp8 cannot pay)"})
    return authorized

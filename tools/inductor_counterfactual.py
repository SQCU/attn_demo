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

No prediction, no rewrite.
"""

from __future__ import annotations

import contextlib
import re
from collections import defaultdict
from direct_style import error_string

SNAPSHOTS: list[dict] = []

FILE_LINE = re.compile(r'File "([^"]+)", line (\d+)')


def _node_record(node) -> dict:
    record = {
        "name": node.get_name(),
        "buffers": sorted(node.get_buffer_names()) if hasattr(node, "get_buffer_names") else [],
        "origins": [],
        "read_bytes": 0,
        "write_bytes": 0,
        "estimated_runtime": None,
    }
    try:
        record["estimated_runtime"] = float(node.get_estimated_runtime())
    except Exception:
        pass
    try:
        for sub in node.get_nodes():
            ir_node = getattr(sub, "node", None)
            for origin in getattr(ir_node, "origins", []) or []:
                trace = (origin.meta or {}).get("stack_trace") or ""
                for file_path, line in FILE_LINE.findall(trace):
                    record["origins"].append((file_path, line))
    except Exception:
        pass
    try:
        for dep in node.read_writes.reads:
            record["read_bytes"] += int(dep.numbytes_hint())
        for dep in node.read_writes.writes:
            record["write_bytes"] += int(dep.numbytes_hint())
    except Exception:
        pass
    record["origins"] = sorted(set(record["origins"]))
    return record


@contextlib.contextmanager
def capture():
    """Snapshot Inductor's post-fusion plan. Forces cache-off within the
    scope: a warm FX-graph-cache compile constructs no Scheduler, which
    would otherwise yield an empty snapshot that downstream logic could
    misread as "nothing to do" (silent wrong science)."""

    import torch._inductor.config as inductor_config
    from torch._inductor.scheduler import Scheduler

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
            SNAPSHOTS.append({
                "kernels": [_node_record(n) for n in self.nodes],
            })
        except Exception as error:
            SNAPSHOTS.append({"error": error_string(error)})

    Scheduler.__init__ = wrapped
    try:
        yield SNAPSHOTS
    finally:
        Scheduler.__init__ = original
        if hasattr(inductor_config, "fx_graph_cache") and saved_cache_flags[0] is not None:
            inductor_config.fx_graph_cache = saved_cache_flags[0]
        if hasattr(inductor_config, "fx_graph_remote_cache") and saved_cache_flags[1] is not None:
            inductor_config.fx_graph_remote_cache = saved_cache_flags[1]


def _site_location(site: str) -> tuple[str, str]:
    function, _, line = site.rpartition("@")
    module = function.split(":")[0]
    return (module.replace(".", "/") + ".py", line)


def _kernels_at(snapshot: dict, location: tuple[str, str]) -> list[dict]:
    file_suffix, line = location
    hits = []
    for kernel in snapshot.get("kernels", []):
        for file_path, kernel_line in kernel["origins"]:
            if file_path.endswith(file_suffix) and kernel_line == line:
                hits.append(kernel)
                break
    return hits


BF16_RIDGE_FLOPS_PER_BYTE = 117.0  # ~209 TF/s over ~1.79 TB/s (device bf16 dense)
SEAM_BYTES_THRESHOLD = 1 << 20  # 1 MiB intermediate: below this a seam is noise


def predict_interventions(plan: dict, snapshot: dict, shapes: dict | None = None) -> dict:
    """Authorize interventions only where the composed analysis predicts a win."""

    authorized = {"cutile_chain": [], "fp8": [], "vetoed": []}
    for chain in plan.get("fused_chains", []):
        if "site" not in chain:
            continue
        location = _site_location(chain["site"])
        kernels = _kernels_at(snapshot, location)
        if not kernels:
            authorized["vetoed"].append({"kind": "chain", "site": chain["site"], "reason": "no inductor kernel matched (site not executed or provenance missing)"})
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
        seam_bytes = min(k["write_bytes"] for k in open_kernels) if open_kernels else 0
        if seam_bytes < SEAM_BYTES_THRESHOLD:
            authorized["vetoed"].append({"kind": "chain", "site": chain["site"], "reason": f"seam bytes {seam_bytes} below threshold ({len(open_kernels)} open instances)"})
            continue
        authorized["cutile_chain"].append({
            "site": chain["site"],
            "open_instances": len(open_kernels),
            "fused_instances": fused_instances,
            "predicted_seam_bytes_saved": seam_bytes,
        })
    for entry in plan.get("plan", []):
        if entry.get("rung") not in ("fp8_e4m3", "nvfp4"):
            continue
        location = _site_location(entry["site"])
        kernels = _kernels_at(snapshot, location)
        if not kernels:
            authorized["vetoed"].append({"kind": "fp8", "site": entry["site"], "reason": "no inductor kernel matched"})
            continue
        shape = (shapes or {}).get(entry["site"])
        if shape is None:
            # Without shapes, use Inductor's own estimate: only large GEMMs
            # (estimated runtime above 50us) can amortize dynamic quant.
            runtime = max((k["estimated_runtime"] or 0) for k in kernels)
            if runtime and runtime > 5e-5:
                authorized["fp8"].append({"site": entry["site"], "basis": f"inductor est {runtime:.2e}s"})
            else:
                authorized["vetoed"].append({"kind": "fp8", "site": entry["site"], "reason": f"inductor est runtime {runtime} too small to amortize quantization"})
            continue
        m, k, n = shape
        intensity = (m * k * n) / max(m * k + k * n + m * n, 1)
        if intensity > 2 * BF16_RIDGE_FLOPS_PER_BYTE:
            authorized["fp8"].append({"site": entry["site"], "basis": f"AI {intensity:.0f} > 2x ridge"})
        else:
            authorized["vetoed"].append({"kind": "fp8", "site": entry["site"], "reason": f"AI {intensity:.0f} below 2x ridge (memory-bound; fp8 cannot pay)"})
    return authorized

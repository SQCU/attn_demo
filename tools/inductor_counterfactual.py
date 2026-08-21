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

* **fused region (cuTile)**: only if at least one instance of the chain
  leaves the producer and the epilogue in *different* Inductor kernels
  (an open seam), and the predicted saving IN TIME across all open
  instances — write+readback traffic of the intermediates at device
  bandwidth plus one launch boundary per open instance — clears
  ``device_model.MIN_SEAM_SAVED_US``. That total-time rule IS the
  contract (an older per-seam byte threshold is gone); if Inductor
  already fused every instance, the seam is closed and we must not
  reopen it.
* **fp8 GEMM**: the documented contract is Inductor's own runtime
  estimate — a site is authorized iff the largest matched kernel's
  estimated runtime exceeds ``FP8_MIN_EST_RUNTIME_S`` (below that,
  dynamic quantization cannot amortize). A prior shape-evidence tier
  (arithmetic intensity over ``ai_pays``) was DEAD on the live path —
  no caller ever passed shapes — so the estimate rule is promoted to
  the contract instead of masquerading as a fallback. ``ai_pays``
  remains exported: it is the FX-time gate typed_backend applies with
  real dims.

No prediction, no rewrite. ``restrict_plan`` is the enforcement of that
rule: the round harness restricts a plan to the authorized site sets
here, beside the predictor, instead of with inline copies.

Decision records, not prose: every evaluated alternative lands in the
returned table — ``cutile_chain`` / ``fp8`` entries carry structured
``basis``/evidence fields, and every ``vetoed`` entry is
``{kind, site, code, detail}`` with a stable ``code`` from
``VETO_CODES`` (aggregation keys on the code; the detail is display).
Unknown stays distinct from measured-small: a seam whose bytes could
not be captured is ``seam_bytes_unknown``, never ``seam_below_threshold``;
a site with no runtime estimate is ``no_estimate``, never
``estimate_below_threshold``; a chain record arriving without an
``act_line`` (a plan-stage detection gap) is vetoed ``act_line_missing``
rather than silently treated as all-open; an empty or error-bearing
snapshot vetoes everything as ``snapshot_empty`` rather than letting
zero kernels read as "nothing matched".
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

# fp8 authorization threshold on Inductor's own runtime estimate (seconds).
# A device fact in spirit — it belongs beside BOUNDARY_US/MIN_SEAM_SAVED_US
# in device_model (cross-ownership; tracked) — but it is at least a NAMED
# constant here, not an inline literal buried in a comparison.
from device_model import FP8_MIN_EST_RUNTIME_S  # noqa: E402 — canonical home

# Version of the prediction/veto record vocabulary, stamped into the
# returned table so rows can be selected by the rule set that produced
# them when the contract evolves.
PREDICTION_SCHEMA = 2

# The closed veto vocabulary (aggregation keys on these, never on prose):
VETO_CODES = (
    "snapshot_empty",        # capture produced no kernels / only errors
    "site_identity_missing",  # plan record carries no site to match on
    "no_kernel_match",       # no inductor kernel carries the site's origin
    "act_line_missing",      # plan chain lacks act_line — detection gap, not all-open
    "seam_fused",            # inductor fused the seam in every instance
    "seam_bytes_unknown",    # write bytes uncapturable (unknown, not small)
    "seam_below_threshold",  # predicted total saving under MIN_SEAM_SAVED_US
    "no_estimate",           # no runtime estimate (unknown, not measured-zero)
    "estimate_below_threshold",  # estimated runtime under FP8_MIN_EST_RUNTIME_S
)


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


_ABSENT = object()  # sentinel: distinguishes "attribute absent" from "was None"


@contextlib.contextmanager
def capture(token=None):
    """Snapshot Inductor's post-fusion plan into a fresh local list and
    yield it: ``with capture(token=...) as snapshots:``. One invocation,
    one list — nested or repeated captures never share state. Error
    records (``{"error": ...}``) land in the same yielded list as data
    snapshots, so callers see capture failures instead of silently losing
    them. Each snapshot is identity-stamped with the caller's ``token``
    (the harness passes one per compile, so a snapshot from any OTHER
    compile that lands in the process during the scope is discernible)
    and ``torch_version``. Config save/restore goes through a sentinel so
    "attribute absent" and "was None" restore differently — an original
    ``None`` is put back, never abandoned. Forces cache-off within the
    scope: a warm FX-graph-cache compile constructs no Scheduler, which
    would otherwise yield an empty snapshot that downstream logic could
    misread as "nothing to do" (silent wrong science)."""

    import torch
    import torch._inductor.config as inductor_config
    from torch._inductor.scheduler import Scheduler

    snapshots: list[dict] = []
    original = Scheduler.__init__
    saved_cache_flags = (
        getattr(inductor_config, "fx_graph_cache", _ABSENT),
        getattr(inductor_config, "fx_graph_remote_cache", _ABSENT),
    )
    if saved_cache_flags[0] is not _ABSENT:
        inductor_config.fx_graph_cache = False
    if saved_cache_flags[1] is not _ABSENT:
        inductor_config.fx_graph_remote_cache = False
    torch_version = getattr(torch, "__version__", None)

    def wrapped(self, nodes):
        original(self, nodes)
        try:
            snapshots.append({
                "token": token,
                "torch_version": torch_version,
                "kernels": [_node_record(n) for n in self.nodes],
            })
        except Exception as error:
            snapshots.append({"token": token, "torch_version": torch_version,
                              "error": error_string(error)})

    Scheduler.__init__ = wrapped
    try:
        yield snapshots
    finally:
        Scheduler.__init__ = original
        if saved_cache_flags[0] is not _ABSENT:
            inductor_config.fx_graph_cache = saved_cache_flags[0]
        if saved_cache_flags[1] is not _ABSENT:
            inductor_config.fx_graph_remote_cache = saved_cache_flags[1]


def build_site(function, line) -> tuple:
    """The ONE builder of the site micro-format ``module:Qual.fn@line``.

    Returns ``(site, None)`` or ``(None, reason)`` — a missing function
    or line refuses loudly instead of minting ``"None@None"``, which
    ``site_location`` would happily parse into an identity that silently
    never matches any FX trace or Inductor origin.
    """

    if not function:
        return None, "site_unbuildable: node carries no function key"
    if line is None:
        return None, f"site_unbuildable: no source line for {function}"
    return f"{function}@{line}", None


def site_location(site: str) -> tuple[str, str]:
    """Parse a plan site string ``module:Qual.fn@line`` to (file suffix, line).

    Single authority for the site micro-format built by ``build_site``
    (written into plans by infer_numeric_refinements); consumers import
    this instead of keeping their own copies.
    """

    function, _, line = site.rpartition("@")
    module = function.split(":")[0]
    return (module.replace(".", "/") + ".py", line)


_site_location = site_location  # compatibility alias for existing callers


def site_matches(origins, location) -> bool:
    """Does this parsed origin set contain this plan site?

    The ONE spelling of the relation (previously duplicated between
    ``_kernels_at`` here and typed_backend's FX-trace matcher):
    ``origins`` is a list of ``(file_path, line)`` pairs as produced by
    ``FILE_LINE.findall``; ``location`` is ``site_location(site)``. Line
    values are coerced to strings on both sides here — the int/str
    regime lives inside this authority, not in each consumer's head.
    """

    file_suffix, line = location
    line = str(line)
    for file_path, origin_line in origins:
        if str(file_path).endswith(file_suffix) and str(origin_line) == line:
            return True
    return False


def _kernels_at(snapshot: dict, location) -> list[dict]:
    return [kernel for kernel in snapshot.get("kernels", [])
            if site_matches(kernel.get("origins", []), location)]


def gemm_intensity(m: int, k: int, n: int) -> float:
    """MACs per element moved for an (m,k)x(k,n) GEMM.

    Compared against BF16_RIDGE_FLOPS_PER_BYTE (flops/byte): dimensionally
    consistent for bf16 only because 2 flops/MAC cancels 2 bytes/element.
    Revisit before feeding fp8/fp4 element sizes through the same gate.
    """

    return (m * k * n) / max(m * k + k * n + m * n, 1)


def ai_pays(m: int, k: int, n: int) -> bool:
    """True when the GEMM is compute-bound enough for fp8 to pay:
    intensity above RIDGE_MARGIN x the device bf16 ridge. This is the
    FX-time gate (typed_backend applies it with real dims); the static
    predictor's contract is the Inductor-estimate rule."""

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


def _veto(table: dict, kind: str, site, code: str, detail: str) -> None:
    table["vetoed"].append({"kind": kind, "site": site, "code": code, "detail": detail})


def predict_interventions(plan: dict, snapshot: dict) -> dict:
    """Authorize interventions only where the composed analysis predicts a win.

    Returns the decision table::

        {"prediction_schema": 2,
         "cutile_chain": [{site, open_instances, fused_instances,
                           predicted_seam_bytes_saved, predicted_us_saved}],
         "fp8":          [{site, basis: {code, estimated_runtime_s, threshold_s}}],
         "vetoed":       [{kind, site, code, detail}]}

    Every chain and every fp8-rung plan entry lands in exactly one of
    the three lists; veto ``code`` values come from ``VETO_CODES`` so
    downstream histograms key on the code, never on prose.
    """

    table = {"prediction_schema": PREDICTION_SCHEMA,
             "cutile_chain": [], "fp8": [], "vetoed": []}
    chains = plan.get("fused_chains", [])
    fp8_entries = [entry for entry in plan.get("plan", [])
                   if entry.get("rung") in FP8_RUNGS]

    kernels_all = snapshot.get("kernels", [])
    if not kernels_all:
        # Deciding over a known-empty capture is the device-probe incident
        # class: veto everything with the CAPTURE named as the reason,
        # never "no kernel matched" (which blames the site).
        snapshot_errors = snapshot.get("errors") or snapshot.get("snapshot_errors") or []
        detail = ("capture produced zero kernels"
                  + (f"; capture errors: {str(snapshot_errors)[:160]}" if snapshot_errors else ""))
        for chain in chains:
            _veto(table, "chain", chain.get("site"), "snapshot_empty", detail)
        for entry in fp8_entries:
            _veto(table, "fp8", entry.get("site"), "snapshot_empty", detail)
        return table

    origin_errors = sum(
        1 for kernel in kernels_all
        if any(error.startswith("origins:") for error in kernel.get("errors", []))
    )
    no_match_note = f"; {origin_errors} kernels had origin capture errors" if origin_errors else ""

    for chain in chains:
        site = chain.get("site")
        if site is None:
            _veto(table, "chain", None, "site_identity_missing",
                  "chain record carries no site identity")
            continue
        location = site_location(site)
        kernels = _kernels_at(snapshot, location)
        if not kernels:
            _veto(table, "chain", site, "no_kernel_match",
                  "no inductor kernel matched (site not executed or provenance missing)" + no_match_note)
            continue
        # Per-INSTANCE certification: one source line matches every repeated
        # block's kernels, so kernel count says nothing. The seam is open in
        # an instance iff a kernel contains the producer line but not the
        # epilogue's first line; it is fused iff a kernel contains both.
        act_line = chain.get("act_line")
        if act_line is None:
            # Absent act_line is an EVIDENCE GAP (plan-stage detection),
            # not a license to treat every instance as an open seam.
            _veto(table, "chain", site, "act_line_missing",
                  "plan chain carries no act_line (detection gap); refusing the all-open assumption")
            continue
        act_line = str(act_line)
        producer_only = []
        fused_instances = 0
        for kernel in kernels:
            lines = {str(line) for _f, line in kernel.get("origins", [])}
            if act_line in lines:
                fused_instances += 1
            else:
                producer_only.append(kernel)
        if not producer_only:
            _veto(table, "chain", site, "seam_fused",
                  f"inductor fused the seam in all {fused_instances} instances")
            continue
        unknown = [kernel for kernel in producer_only if kernel.get("write_bytes") is None]
        if unknown:
            detail = _capture_errors(unknown, "write_bytes:") or "no byte hint recorded"
            _veto(table, "chain", site, "seam_bytes_unknown",
                  f"capture error: {detail}")
            continue
        # Profitability in TIME across ALL open instances (device_model):
        # each closed seam saves the intermediate's write+readback traffic
        # plus one launch boundary. The old per-instance byte threshold
        # vetoed many-small-seam chains whose TOTAL saving is real — the
        # 10-50ms window-attention regime the expectation ranking flags.
        total_bytes = sum(kernel["write_bytes"] for kernel in producer_only)
        predicted_us = (2 * total_bytes) / HBM_BW_BYTES_PER_US + len(producer_only) * BOUNDARY_US
        if predicted_us < MIN_SEAM_SAVED_US:
            _veto(table, "chain", site, "seam_below_threshold",
                  f"predicted {predicted_us:.1f}us saved below {MIN_SEAM_SAVED_US}us "
                  f"({len(producer_only)} open instances, {total_bytes} bytes)")
            continue
        table["cutile_chain"].append({
            "site": site,
            "open_instances": len(producer_only),
            "fused_instances": fused_instances,
            "predicted_seam_bytes_saved": total_bytes,
            "predicted_us_saved": round(predicted_us, 1),
        })

    for entry in fp8_entries:
        site = entry.get("site")
        if site is None:
            _veto(table, "fp8", None, "site_identity_missing",
                  "plan entry carries no site identity")
            continue
        location = site_location(site)
        kernels = _kernels_at(snapshot, location)
        if not kernels:
            _veto(table, "fp8", site, "no_kernel_match",
                  "no inductor kernel matched" + no_match_note)
            continue
        # THE contract (the former shape tier was dead — no caller ever
        # passed shapes — so the estimate rule is documented as the rule):
        # only sites whose largest matched kernel Inductor estimates above
        # FP8_MIN_EST_RUNTIME_S can amortize dynamic quantization.
        runtimes = [kernel["estimated_runtime"] for kernel in kernels
                    if kernel.get("estimated_runtime") is not None]
        if not runtimes:
            # Unknown stays unknown: never a fabricated 0 compared as
            # measured-small. With capture errors the detail names them;
            # without, the estimator simply produced nothing.
            detail = _capture_errors(kernels)
            _veto(table, "fp8", site, "no_estimate",
                  f"capture error: {detail}" if detail
                  else "matched kernels carry no runtime estimate and no capture error")
            continue
        runtime = max(runtimes)
        if runtime > FP8_MIN_EST_RUNTIME_S:
            table["fp8"].append({"site": site, "basis": {
                "code": "inductor_estimate",
                "estimated_runtime_s": runtime,
                "threshold_s": FP8_MIN_EST_RUNTIME_S,
            }})
        else:
            _veto(table, "fp8", site, "estimate_below_threshold",
                  f"inductor est runtime {runtime:.2e}s <= {FP8_MIN_EST_RUNTIME_S:.0e}s "
                  "too small to amortize quantization")
    return table

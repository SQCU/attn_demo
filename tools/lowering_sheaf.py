"""The sheaf of implementations: glue partial covers into macrokernel plans.

Base: the typed source graph. F(U) = typed implementations of region U
from EVERY provider — TRT's absorbed engine sections (a subsheaf, empty
where its compiler could not match), our derived/segment kernels, vendor
primitives, Inductor's lowering (the never-empty stalk that makes the
total sheaf SOFT: every local section extends, so global sections exist
and dominate any single provider's by construction).

Sections carry boundary INTERFACE data (dtype, layout, precision rung,
residence). GLUING: adjacent chosen sections merge over their union when
interfaces agree on the seam; where they disagree, a priced transition
morphism (cast / relayout / materialize) mediates — lax gluing in the
cost-enriched category. A macrokernel is a maximal glued section; the
obstructions (recurrence, layout contradiction, provider-empty overlap)
are the COMPUTED mandatory cut set, named per seam. The resident-state
machinery is a sheaf morphism to an execution model with more
compatible interfaces — it shrinks the obstruction set, it never needs
this file to change.

Output: per model, the glued section plan + obstruction ledger — the
megakernel construction blueprint in artifact form.
"""

from __future__ import annotations

import json
from pathlib import Path

from device_model import BOUNDARY_US, HBM_BW_BYTES_PER_US


def _interface_compatible(a: dict, b: dict) -> tuple:
    """``(compatible, transition_cost_us, reason)`` for one seam.

    Equal interfaces glue free. Dtype-only mismatch mediates by a cast
    (one pass over the seam bytes). Layout mismatch mediates by a
    relayout (two passes). Residence mismatch (HBM vs resident) is the
    materialization itself — the seam's full price.
    """

    seam_bytes = max(a.get("bytes") or 0, b.get("bytes") or 0)
    pass_us = seam_bytes / HBM_BW_BYTES_PER_US
    if a.get("dtype") == b.get("dtype") and a.get("layout") == b.get("layout"):
        return True, 0.0, "agree"
    if a.get("layout") == b.get("layout"):
        return True, pass_us, f"cast {a.get('dtype')}->{b.get('dtype')}"
    return True, 2 * pass_us, f"relayout {a.get('layout')}->{b.get('layout')}"


def glue(cover_sections: list) -> dict:
    """Maximal gluing over an ordered cover of the program.

    ``cover_sections``: [{provider, nodes, cost_us, interface_in,
    interface_out, obstruction (optional: a NAMED reason this section's
    outgoing seam can never internalize — recurrence, loop_carry,
    multi_consumer)}] in program order. Greedy maximal gluing: adjacent
    sections merge when the seam's transition cost is below the
    materialization + boundary it deletes; obstructed seams stay cuts,
    named. (Choice-of-section optimization is the k-cut layer; this is
    the colimit for a FIXED choice.)
    """

    from device_model import L2_BYTES

    CONTRACTION_PROVIDERS = ("trt:gemm", "trt:correlation")

    if not cover_sections:
        return {"macrokernels": [], "obstructions": [], "internalized_seams": 0}
    macrokernels = []
    obstructions = []
    current = {"providers": [cover_sections[0]["provider"]],
               "nodes": list(cover_sections[0]["nodes"]),
               "sections": 1, "transition_us": 0.0}
    internalized = 0
    staged_bytes = 0
    for left, right in zip(cover_sections, cover_sections[1:]):
        blocked = left.get("obstruction")
        # COCYCLES FROM THE TYPED LEG (the interface data alone glues
        # everything — the diagnostic that obstructions live in the
        # dependency structure, not the tensor formats):
        # 1. a seam ENTERING a contraction is a cross-tile K-boundary —
        #    every output element of the left section feeds every output
        #    element of the right; ungluable in host execution. This is
        #    precisely the obstruction the resident-state sheaf morphism
        #    exists to remove (P1: state step 1.16us), so it is named as
        #    relaxable, never as final.
        if not blocked and right.get("provider") in CONTRACTION_PROVIDERS:
            blocked = "k_boundary: cross-tile dependency into a contraction (relaxable by resident-state morphism)"
        # 2. staging capacity: a glued section's live seam bytes must fit
        #    residency; beyond L2 the gluing stops being locality, so cut.
        if not blocked:
            staged_bytes += (left.get("interface_out") or {}).get("bytes") or 0
            if staged_bytes > L2_BYTES:
                blocked = f"capacity: staged seam bytes {staged_bytes >> 20}MB exceed L2"
        if blocked and blocked.startswith("capacity"):
            staged_bytes = 0
        if blocked:
            obstructions.append({"after": left["provider"], "nodes_tail": left["nodes"][-1:],
                                 "reason": blocked})
            macrokernels.append(current)
            current = {"providers": [right["provider"]], "nodes": list(right["nodes"]),
                       "sections": 1, "transition_us": 0.0}
            staged_bytes = 0
            continue
        out_iface = left.get("interface_out") or {}
        in_iface = right.get("interface_in") or {}
        _ok, transition_us, how = _interface_compatible(out_iface, in_iface)
        seam_bytes = out_iface.get("bytes") or 0
        materialization_us = 2 * seam_bytes / HBM_BW_BYTES_PER_US + BOUNDARY_US
        if transition_us < materialization_us:
            internalized += 1
            current["providers"].append(right["provider"])
            current["nodes"] += list(right["nodes"])
            current["sections"] += 1
            current["transition_us"] += transition_us
            if how != "agree":
                current.setdefault("mediated_seams", []).append(how)
        else:
            obstructions.append({"after": left["provider"], "nodes_tail": left["nodes"][-1:],
                                 "reason": f"seam_cheaper_cut: transition {transition_us:.2f}us"
                                           f" >= materialization {materialization_us:.2f}us"})
            macrokernels.append(current)
            current = {"providers": [right["provider"]], "nodes": list(right["nodes"]),
                       "sections": 1, "transition_us": 0.0}
    macrokernels.append(current)
    for kernel in macrokernels:
        kernel["providers"] = sorted(set(kernel["providers"]))
        kernel["origins"] = list(kernel["nodes"])  # full — the emitter's addresses
        kernel["nodes"] = [len(kernel["nodes"]), kernel["nodes"][:3], kernel["nodes"][-3:]]
    return {"macrokernels": macrokernels,
            "obstructions": obstructions,
            "internalized_seams": internalized}


def sections_from_trt_absorption(plan: dict) -> list:
    """TRT's absorbed regions as cover sections with typed interfaces."""

    sections = []
    for region in plan.get("regions", []):
        outs = region.get("outputs") or []
        out0 = outs[0] if outs else {}
        dims = out0.get("dims") or []
        numel = 1
        for d in dims:
            numel *= int(d) if isinstance(d, int) else 1
        dtype = str(out0.get("dtype", "?"))
        itemsize = 2 if dtype in ("Half", "BFloat16") else 4
        interface = {"dtype": dtype, "layout": "linear",
                     "bytes": numel * itemsize, "residence": "HBM"}
        obstruction = None
        if region.get("type") in ("custom_layer",):
            obstruction = "provider_opaque: TRT custom layer (its stalk, not gluable by us)"
        sections.append({
            "provider": f"trt:{region.get('type')}",
            "nodes": region.get("origins") or [f"layer_{len(sections)}"],
            "cost_us": None,
            "interface_in": interface, "interface_out": interface,
            "obstruction": obstruction,
        })
    return sections

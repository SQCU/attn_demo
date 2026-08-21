"""Absorb TensorRT's structural transforms: parse its engine as an IR.

TRT is not a competitor to race — it is a compiler whose output we
parse, exactly as the Inductor scheduler was parsed. The EngineInspector
emits the compiled engine's full structural plan: which ONNX nodes were
FUSED into each layer, each layer's PRECISION and TACTIC, and the layer
BOUNDARIES (its cut set). Lifted onto the aligned graph, this plan is
the minimum transform set program' must dominate at every site:
reproduce each fusion through our lowering paths, exceed it where the
types see more (regions across its cuts, fp8 weights where it typed
fp16, whole-net composition it cannot express). Any site where we do
not dominate is a NAMED work item in steps 3-4 — never a verdict.

Artifact per model: fusion regions (member ops, origin FX/ONNX names),
precision assignment, tactic identity, boundary tensors — the absorbed
transform library.
"""

from __future__ import annotations

import json

from direct_style import error_string
from trt_native import build_engine, export_onnx


def inspect_engine(engine) -> tuple:
    """``(layers, None)`` or ``(None, reason)`` — the engine's own plan."""

    import tensorrt as trt

    try:
        inspector = engine.create_engine_inspector()
        raw = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
        return json.loads(raw), None
    except Exception as error:
        return None, f"inspector_failed: {error_string(error, 160)}"


def absorb(model, example) -> dict:
    """Model -> the absorbed TRT structural plan (or a labeled reason)."""

    import copy

    half = copy.deepcopy(model).half().eval()
    onnx_bytes, reason = export_onnx(half, example.half())
    if onnx_bytes is None:
        return {"status": "unavailable", "reason": reason}
    engine, config, build_reason = build_engine(onnx_bytes)
    if engine is None:
        return {"status": "unavailable", "reason": build_reason, "config": config}
    info, inspect_reason = inspect_engine(engine)
    if info is None:
        return {"status": "unavailable", "reason": inspect_reason, "config": config}

    regions = []
    precision_histogram: dict = {}
    for layer in info.get("Layers", []):
        if isinstance(layer, str):
            layer = {"Name": layer}
        name = layer.get("Name", "")
        members = [m.strip() for m in name.split("+")] if "+" in name else [name]
        precision = layer.get("Precision") or layer.get("LayerType", "?")
        precision_histogram[str(precision)] = precision_histogram.get(str(precision), 0) + 1
        outputs = layer.get("Outputs", [])
        boundary = []
        for out in outputs if isinstance(outputs, list) else []:
            if isinstance(out, dict):
                boundary.append({"name": out.get("Name"), "dims": out.get("Dimensions"),
                                 "format": out.get("Format/Datatype")})
        regions.append({
            "layer": name[:200],
            "fused_members": len(members),
            "members": [m[:120] for m in members[:24]],
            "type": layer.get("LayerType"),
            "precision": precision,
            "tactic": (layer.get("TacticValue") or layer.get("TacticName") or "")[:80],
            "outputs": boundary[:4],
        })
    return {
        "status": "ok", "config": config,
        "layers": len(regions),
        "fused_multi": sum(1 for r in regions if r["fused_members"] > 1),
        "max_fusion": max((r["fused_members"] for r in regions), default=0),
        "precision_histogram": precision_histogram,
        "regions": regions,
    }

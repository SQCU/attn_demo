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
    type_histogram: dict = {}
    for layer in info.get("Layers", []):
        if isinstance(layer, str):
            layer = {"Name": layer}
        # PROVENANCE: Metadata carries the absorbed ONNX node paths
        # ('[ONNX Layer: /blocks/blocks.0/attn/qkv/MatMul]', \x1f-sep);
        # ONNX paths encode the module hierarchy = our site grammar.
        metadata = layer.get("Metadata") or ""
        origins = []
        for chunk in metadata.split("\x1f" if "\x1f" in metadata else "\u001f")                 if False else metadata.split(chr(31)):
            chunk = chunk.strip()
            if chunk.startswith("[ONNX Layer:"):
                origins.append(chunk[len("[ONNX Layer:"):].rstrip("]").strip())
        layer_type = layer.get("LayerType", "?")
        type_histogram[str(layer_type)] = type_histogram.get(str(layer_type), 0) + 1
        def tensor_list(key):
            entries = layer.get(key, [])
            rows = []
            for item in entries if isinstance(entries, list) else []:
                if isinstance(item, dict):
                    rows.append({"name": item.get("Name"),
                                 "dims": item.get("Dimensions"),
                                 "dtype": item.get("Datatype")})
            return rows

        regions.append({
            "fused_members": len(origins) if origins else 1,
            "origins": origins[:32],
            "type": layer_type,
            "tactic": (layer.get("TacticName") or "")[:100],
            # FULL I/O tensor names: the dataflow of TRT's restructured
            # program — required to reconstruct its sourcegraph for the
            # Vine pipeline (types over TRT's plan, not beside it).
            "inputs": tensor_list("Inputs"),
            "outputs": tensor_list("Outputs"),
        })
    return {
        "status": "ok", "config": config,
        "layers": len(regions),
        "fused_multi": sum(1 for r in regions if r["fused_members"] > 1),
        "max_fusion": max((r["fused_members"] for r in regions), default=0),
        "type_histogram": type_histogram,
        "regions": regions,
    }

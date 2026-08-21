"""Well-configured native TensorRT: the honest baseline (and our candidate base).

The torch_tensorrt dynamo path measures TRT through a Python per-call
runtime with partitioner fallback seams — a sandbagged comparator. This
module builds TRT the way TRT is meant to be run: whole-network ONNX
(no partitioner), builder_optimization_level=5, FP16+BF16 flags, timing
cache reused across builds, device-staged buffers, enqueueV3 on the
torch stream, graph-capturable. Every configuration here strengthens
the baseline AND is inherited by the portfolio (best-TRT is a candidate
we compose over — dominance is structural, so the strongest baseline is
also our strongest component).

Failures are labeled rows (onnx_export_failed / parse_failed /
build_failed), never silent downgrades: when native TRT cannot be
built, the comparator says so instead of quietly measuring a weaker
path under the same name.
"""

from __future__ import annotations

import io
from pathlib import Path

import torch

from direct_style import error_string

TIMING_CACHE = Path("/tmp/trt_timing_cache.bin")
WORKSPACE_BYTES = 8 << 30


def export_onnx(model, example) -> tuple:
    """``(onnx_bytes, None)`` or ``(None, reason)`` — whole network, no partitioner."""

    buffer = io.BytesIO()
    try:
        torch.onnx.export(model, (example,), buffer, opset_version=18,
                          input_names=["x"], output_names=["y"], dynamo=False)
        return buffer.getvalue(), None
    except Exception as legacy_error:
        try:
            buffer = io.BytesIO()
            torch.onnx.export(model, (example,), buffer, dynamo=True)
            return buffer.getvalue(), None
        except Exception as dynamo_error:
            return None, ("onnx_export_failed: legacy=" + error_string(legacy_error, 120)
                          + " dynamo=" + error_string(dynamo_error, 120))


def build_engine(onnx_bytes: bytes) -> tuple:
    """``(engine, config_record, None)`` or ``(None, config_record, reason)``."""

    import tensorrt as trt

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    # TRT 11: networks are STRONGLY TYPED — precision comes from the
    # network's own dtypes (the fp16 export), not builder flags (FP16/
    # BF16 flags were removed from the API surface, introspected).
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_bytes):
        errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))[:300]
        return None, {}, f"onnx_parse_failed: {errors}"
    config = builder.create_builder_config()
    config.builder_optimization_level = 5
    # DETAILED profiling verbosity preserves original ONNX node names and
    # per-layer precision/tactic in the EngineInspector output — required
    # for absorption (default verbosity emits myelin-mangled symbols).
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if hasattr(trt.BuilderFlag, "TF32"):
        config.set_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_BYTES)
    cache_bytes = TIMING_CACHE.read_bytes() if TIMING_CACHE.exists() else b""
    cache = config.create_timing_cache(cache_bytes)
    config.set_timing_cache(cache, ignore_mismatch=True)
    record = {"optimization_level": 5, "precision": "fp16-strongly-typed",
              "workspace_gb": WORKSPACE_BYTES >> 30,
              "tensorrt": trt.__version__, "path": "native_onnx_whole_network"}
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        return None, record, "engine_build_failed"
    updated = config.get_timing_cache()
    if updated is not None:
        TIMING_CACHE.write_bytes(bytes(updated.serialize()))
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(bytes(serialized))
    if engine is None:
        return None, record, "engine_deserialize_failed"
    return engine, record, None


class NativeTrtRunner:
    """Device-staged enqueueV3 callable: ``runner(x) -> y`` on the torch
    stream — measurable by the same median_ms as every candidate and
    capturable by graphed_call (TRT enqueue records into CUDA graphs)."""

    def __init__(self, engine, example: torch.Tensor):
        import tensorrt as trt

        self.context = engine.create_execution_context()
        self.buffers = {}
        dtype_map = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16,
                     trt.DataType.BF16: torch.bfloat16, trt.DataType.INT32: torch.int32,
                     trt.DataType.INT64: torch.int64, trt.DataType.BOOL: torch.bool}
        self.input_name = None
        self.output_name = None
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            shape = tuple(engine.get_tensor_shape(name))
            dtype = dtype_map.get(engine.get_tensor_dtype(name), torch.float32)
            tensor = torch.empty(shape, dtype=dtype, device="cuda")
            self.buffers[name] = tensor
            self.context.set_tensor_address(name, tensor.data_ptr())
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_name = name

    def __call__(self, x: torch.Tensor):
        buffer = self.buffers[self.input_name]
        buffer.copy_(x.to(buffer.dtype))
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return self.buffers[self.output_name]


def native_trt_callable(model, example: torch.Tensor) -> tuple:
    """``(runner, config_record, None)`` or ``(None, record, labeled_reason)``."""

    # Strongly-typed TRT 11: reduced precision enters through the export.
    import copy

    half_model = copy.deepcopy(model).half().eval()
    half_example = example.half()
    onnx_bytes, export_reason = export_onnx(half_model, half_example)
    if onnx_bytes is None:
        return None, {"path": "native_onnx_whole_network"}, export_reason
    engine, record, build_reason = build_engine(onnx_bytes)
    if engine is None:
        return None, record, build_reason
    try:
        return NativeTrtRunner(engine, example), record, None
    except Exception as error:
        return None, record, f"runner_setup_failed: {error_string(error, 160)}"

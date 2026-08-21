"""cuTile region kernels + the single authority for tile/format numerics.

Kernels live in this real file because cuTile JIT reads their source via
``inspect.getsource``. Constants (FP8_MAX, rungs, eps clamps, tile shape)
and the torch-level numerics (rowwise fp8 quantization/forward, tile
eligibility) are importable even on hosts without cuda-tile; the kernels
themselves — and ``cutile_linear_gelu_forward``, which launches them —
require it.
"""

import torch

FP8_MAX = 448.0
FP8_RUNGS = ("fp8_e4m3", "nvfp4")  # plan rungs on the fp8 path; nvfp4 falls back to fp8 until a block-scaled kernel lands
FP8_WEIGHT_EPS = 1e-8  # static rowwise weight-amax clamp (per output channel)
FP8_ACT_EPS = 1e-6  # dynamic rowwise activation-amax clamp (per token row)
TM, TN, TK = 128, 128, 64

try:
    import cuda.tile as ct
except ImportError:  # constants/numerics stay importable on non-cuTile hosts
    ct = None

if ct is not None:
    @ct.kernel
    def gemm_bias_gelu(A, B, Bias, C, tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):
        bi = ct.bid(0)
        bj = ct.bid(1)
        acc = ct.zeros((tm, tn), dtype=ct.float32)
        for k in range(ct.num_tiles(A, axis=1, shape=(tm, tk))):
            a = ct.load(A, index=(bi, k), shape=(tm, tk))
            b = ct.load(B, index=(k, bj), shape=(tk, tn))
            acc = ct.mma(a, b, acc)
        bias = ct.astype(ct.load(Bias, index=(0, bj), shape=(1, tn)), ct.float32)
        x = ct.astype(acc, ct.float32) + bias
        g = 0.5 * x * (1.0 + ct.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
        ct.store(C, index=(bi, bj), tile=ct.astype(g, ct.bfloat16))

    @ct.kernel
    def gemm_gelu(A, B, C, tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):
        bi = ct.bid(0)
        bj = ct.bid(1)
        acc = ct.zeros((tm, tn), dtype=ct.float32)
        for k in range(ct.num_tiles(A, axis=1, shape=(tm, tk))):
            a = ct.load(A, index=(bi, k), shape=(tm, tk))
            b = ct.load(B, index=(k, bj), shape=(tk, tn))
            acc = ct.mma(a, b, acc)
        x = ct.astype(acc, ct.float32)
        g = 0.5 * x * (1.0 + ct.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
        ct.store(C, index=(bi, bj), tile=ct.astype(g, ct.bfloat16))
else:
    def gemm_bias_gelu(*_args, **_kwargs):
        raise RuntimeError("cuda-tile not installed on this host")

    def gemm_gelu(*_args, **_kwargs):
        raise RuntimeError("cuda-tile not installed on this host")


def tile_eligible(in_features: int, out_features: int) -> bool:
    """K and N must divide the tile shape exactly; M pads at the row axis."""

    return in_features % TK == 0 and out_features % TN == 0


def quantize_rowwise_fp8(weight):
    """Static rowwise weight quantization -> ``(w8, scale)``.

    Per-output-channel amax (the static range witness), clamped at
    ``FP8_WEIGHT_EPS``, ``scale = amax / FP8_MAX``, weights stored e4m3.
    """

    amax = weight.detach().abs().amax(dim=1, keepdim=True).clamp(min=FP8_WEIGHT_EPS).float()
    scale = amax / FP8_MAX
    return (weight.detach() / scale).to(torch.float8_e4m3fn), scale


def quantize_rowwise_act(x, dim: int = 1):
    """Dynamic activation quantization -> ``(quant, scale)``.

    Amax over ``dim`` (1 = per row, 0 = per column), clamped at
    ``FP8_ACT_EPS``, ``scale = amax / FP8_MAX``, values stored e4m3.
    The ONE spelling of the runtime range witness — census: the matmul
    op carried an inline copy that escaped this authority; every fp8
    consumer calls this instead.
    """

    amax = x.abs().amax(dim=dim, keepdim=True).clamp(min=FP8_ACT_EPS).float()
    scale = amax / FP8_MAX
    return (x / scale.to(x.dtype)).to(torch.float8_e4m3fn), scale


def fp8_rowwise_forward(x, w8, w_scale, bias):
    """Rowwise-scaled fp8 GEMM: dynamic act quant + ``torch._scaled_mm``.

    Activations quantize per row with dynamic scales (the runtime
    witness, ``quantize_rowwise_act``), accumulation in fp32, bias
    (optional) added after the mm.
    """

    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    quant, scale = quantize_rowwise_act(flat, dim=1)
    out = torch._scaled_mm(
        quant, w8.t(), scale_a=scale, scale_b=w_scale.t(),
        out_dtype=x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16,
    )
    if bias is not None:
        out = out + bias
    # Resolved divergence: apply_precision_plan.Fp8RowwiseLinear returned the
    # _scaled_mm/bias-promoted dtype as-is; typed_backend.fp8_linear (the live
    # measure_backend_round path) casts back to x.dtype — adopted here.
    return out.reshape(*shape[:-1], w8.shape[0]).to(x.dtype)


_CUTILE_RUNTIME = None


def _cutile_runtime():
    """The one lazy kernel cache: ``(ct, gemm_gelu, gemm_bias_gelu)``."""

    global _CUTILE_RUNTIME
    if _CUTILE_RUNTIME is None:
        import cuda.tile as ct_runtime

        _CUTILE_RUNTIME = (ct_runtime, gemm_gelu, gemm_bias_gelu)
    return _CUTILE_RUNTIME


def tile_epilogue_forward(x, weight_t, bias_2d, kernel):
    """Launch a SYNTHESIZED region kernel (tile_synthesis): GEMM + compiled
    pointwise epilogue, bf16 in/out, fp32 acc. Same capacity discipline as
    the fixed gelu kernels: pad rows to the TM multiple, slice the tail.
    ``kernel`` is the loaded ``@ct.kernel`` object whose signature (bias
    or not) must match ``bias_2d``'s presence — the synthesis layer
    content-addresses variants so callers pick the right one.
    """

    import cuda.tile as ct_runtime

    shape = x.shape
    flat = x.reshape(-1, shape[-1]).to(torch.bfloat16)
    rows = flat.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = flat.new_zeros((padded, flat.shape[1]))
        buffer[:rows] = flat
        flat = buffer
    out_features = weight_t.shape[1]
    out = torch.empty((padded, out_features), device=flat.device, dtype=torch.bfloat16)
    grid = (padded // TM, out_features // TN, 1)
    if bias_2d is None:
        ct_runtime.launch(torch.cuda.current_stream(), grid, kernel,
                          (flat, weight_t, out, TM, TN, TK))
    else:
        ct_runtime.launch(torch.cuda.current_stream(), grid, kernel,
                          (flat, weight_t, bias_2d, out, TM, TN, TK))
    return out[:rows].reshape(*shape[:-1], out_features).to(x.dtype)


def cutile_linear_gelu_forward(x, weight_t, bias_2d):
    """One tile-stage region kernel: Linear + GELU epilogue, bf16, fp32 acc.

    Capacity discipline at the row axis: M pads up to the tile multiple,
    the dead tail is sliced off after the kernel (rows are independent).
    ``bias_2d`` is a contiguous ``(1, N)`` bf16 tile, or None for the
    bias-free kernel.
    """

    ct_runtime, gelu_kernel, bias_gelu_kernel = _cutile_runtime()
    shape = x.shape
    flat = x.reshape(-1, shape[-1]).to(torch.bfloat16)
    rows = flat.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = flat.new_zeros((padded, flat.shape[1]))
        buffer[:rows] = flat
        flat = buffer
    out_features = weight_t.shape[1]
    out = torch.empty((padded, out_features), device=flat.device, dtype=torch.bfloat16)
    grid = (padded // TM, out_features // TN, 1)
    if bias_2d is None:
        ct_runtime.launch(torch.cuda.current_stream(), grid, gelu_kernel,
                          (flat, weight_t, out, TM, TN, TK))
    else:
        ct_runtime.launch(torch.cuda.current_stream(), grid, bias_gelu_kernel,
                          (flat, weight_t, bias_2d, out, TM, TN, TK))
    # Resolved divergence: apply_precision_plan.CuTileLinearGelu returned bf16
    # (and only it had the no-bias branch); typed_backend.linear_gelu (the live
    # measure_backend_round path) casts back to x.dtype — both unified here.
    return out[:rows].reshape(*shape[:-1], out_features).to(x.dtype)

"""cuTile region kernels + the single authority for tile/format constants.

Kernels live in this real file because cuTile JIT reads their source via
``inspect.getsource``. Constants (FP8_MAX, tile shape) are importable even
on hosts without cuda-tile; the kernels themselves require it.
"""

FP8_MAX = 448.0
TM, TN, TK = 128, 128, 64

try:
    import cuda.tile as ct
except ImportError:  # constants stay importable on non-cuTile hosts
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

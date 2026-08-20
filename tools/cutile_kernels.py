"""cuTile region kernels for the typed backend (real-file source for JIT)."""

import cuda.tile as ct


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

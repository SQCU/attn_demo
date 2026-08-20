"""AOT-synthesized cuTile region kernel — rollout rewrite candidate for sig cc91450bb4."""

import cuda.tile as ct

SIGNATURE = {'sig': 'cc91450bb4', 'bias': True, 'ops': ['silu'], 'vocabulary_version': 1}


@ct.kernel
def kernel(A, B, Bias, C, tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):
    bi = ct.bid(0)
    bj = ct.bid(1)
    bias = ct.astype(ct.load(Bias, index=(0, bj), shape=(1, tn)), ct.float32)
    acc = ct.zeros((tm, tn), dtype=ct.float32)
    for k in range(ct.num_tiles(A, axis=1, shape=(tm, tk))):
        a = ct.load(A, index=(bi, k), shape=(tm, tk))
        b = ct.load(B, index=(k, bj), shape=(tk, tn))
        acc = ct.mma(a, b, acc)
    x = acc + bias
    half_x = 0.5 * x
    y = half_x + half_x * ct.tanh(half_x)
    ct.store(C, index=(bi, bj), tile=ct.astype(y, ct.bfloat16))

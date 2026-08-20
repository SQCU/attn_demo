"""AOT-synthesized cuTile region kernel — rewrite proposal (bias-seeded dual-chain K loop)."""

import cuda.tile as ct

SIGNATURE = {'sig': 'cc91450bb4', 'bias': True, 'ops': ['silu'], 'vocabulary_version': 1}


@ct.kernel
def kernel(A, B, Bias, C, tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):
    bi = ct.bid(0)
    bj = ct.bid(1)
    # Bias is folded into accumulator chain 0's initial value: the (1, tn)
    # global load issues ahead of the k-loop (overlapped with the GEMM
    # prologue) and the broadcast add rides the fp32 accumulate, so the
    # store-side epilogue no longer carries a bias add or a bias load.
    acc0 = ct.zeros((tm, tn), dtype=ct.float32) + ct.astype(
        ct.load(Bias, index=(0, bj), shape=(1, tn)), ct.float32
    )
    acc1 = ct.zeros((tm, tn), dtype=ct.float32)
    # Two independent mma accumulator chains, two contiguous K-tiles per
    # iteration: breaks the single-accumulator serial dependence so mma
    # issue can overlap across chains; pairs (2k, 2k+1) keep A-row and
    # B-column tile traffic contiguous along K.
    for k in range(ct.num_tiles(A, axis=1, shape=(tm, 2 * tk))):
        a0 = ct.load(A, index=(bi, 2 * k), shape=(tm, tk))
        b0 = ct.load(B, index=(2 * k, bj), shape=(tk, tn))
        a1 = ct.load(A, index=(bi, 2 * k + 1), shape=(tm, tk))
        b1 = ct.load(B, index=(2 * k + 1, bj), shape=(tk, tn))
        acc0 = ct.mma(a0, b0, acc0)
        acc1 = ct.mma(a1, b1, acc1)
    x = acc0 + acc1
    # silu in division form: x / (1 + exp(-x)). One transcendental, one
    # add, one divide — drops the reciprocal-then-multiply pair and the
    # redundant fp32 astype of the current epilogue (acc is already fp32).
    y = x / (1.0 + ct.exp(-x))
    ct.store(C, index=(bi, bj), tile=ct.astype(y, ct.bfloat16))

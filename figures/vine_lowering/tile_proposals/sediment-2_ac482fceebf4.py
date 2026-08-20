"""AOT-synthesized cuTile region macro-kernel — sedimentation proposal for the full SwiGLU cell (timm.layers.mlp:SwiGLU.forward@158); generated as a compiler-campaign proposal; do not edit."""

import cuda.tile as ct

SIGNATURE = {
    'sig': 'cc91450bb4+swiglu_cell',
    'bias': True,
    'ops': ['silu', 'mul', 'identity.drop1', 'identity.norm', 'mma.fc2'],
    'vocabulary_version': 1,
    'stages': 2,
}


@ct.kernel
def kernel_swiglu_up(A, Bg, Bx, BiasG, BiasX, H, tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):
    bi = ct.bid(0)
    bj = ct.bid(1)
    acc_g = ct.zeros((tm, tn), dtype=ct.float32)
    acc_x = ct.zeros((tm, tn), dtype=ct.float32)
    for k in range(ct.num_tiles(A, axis=1, shape=(tm, tk))):
        a = ct.load(A, index=(bi, k), shape=(tm, tk))
        bg = ct.load(Bg, index=(k, bj), shape=(tk, tn))
        bx = ct.load(Bx, index=(k, bj), shape=(tk, tn))
        acc_g = ct.mma(a, bg, acc_g)
        acc_x = ct.mma(a, bx, acc_x)
    g = ct.astype(acc_g, ct.float32) + ct.astype(ct.load(BiasG, index=(0, bj), shape=(1, tn)), ct.float32)
    u = ct.astype(acc_x, ct.float32) + ct.astype(ct.load(BiasX, index=(0, bj), shape=(1, tn)), ct.float32)
    g = g * (1.0 / (1.0 + ct.exp(-g)))
    h = g * u
    ct.store(H, index=(bi, bj), tile=ct.astype(h, ct.bfloat16))


@ct.kernel
def kernel_down_proj(H, W2, Bias2, C, tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):
    bi = ct.bid(0)
    bj = ct.bid(1)
    acc = ct.zeros((tm, tn), dtype=ct.float32)
    for k in range(ct.num_tiles(H, axis=1, shape=(tm, tk))):
        h = ct.load(H, index=(bi, k), shape=(tm, tk))
        w = ct.load(W2, index=(k, bj), shape=(tk, tn))
        acc = ct.mma(h, w, acc)
    y = ct.astype(acc, ct.float32) + ct.astype(ct.load(Bias2, index=(0, bj), shape=(1, tn)), ct.float32)
    ct.store(C, index=(bi, bj), tile=ct.astype(y, ct.bfloat16))

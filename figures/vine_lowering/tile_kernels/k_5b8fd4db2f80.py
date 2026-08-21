"""DERIVED contraction kernel — assembled from a traced torch program; do not edit."""

import cuda.tile as ct

SIGNATURE = {'sig': '5b8fd4db2f80', 'derived': 'trace_contraction_program', 'semantics_version': 3, 'evidence': {'path': 'figures/vine_lowering/tile_intrinsic_probe.json', 'sha256': 'fc1f937e89ffd4779c95e9d56d81dfd642da9699454d58893e4eaf1858e17b71', 'device': 'NVIDIA GeForce RTX 5090', 'unix': 1787268671, 'schema': None}}


@ct.kernel
def kernel(ARG0_1, ARG1_1, ARG2_1, ARG3_1, ARG4_1, C, tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):
    bi = ct.bid(0)
    bj = ct.bid(1)
    s_arg2_1 = ct.astype(ct.load(ARG2_1, index=(0, bj), shape=(1, tn)), ct.float32)
    s_arg3_1 = ct.astype(ct.load(ARG3_1, index=(0, bj), shape=(1, tn)), ct.float32)
    s_arg4_1 = ct.astype(ct.load(ARG4_1, index=(bi, bj), shape=(tm, tn)), ct.float32)
    acc = ct.zeros((tm, tn), dtype=ct.float32)
    for k in range(ct.num_tiles(ARG0_1, axis=1, shape=(tm, tk))):
        a = ct.load(ARG0_1, index=(bi, k), shape=(tm, tk))
        b = ct.load(ARG1_1, index=(k, bj), shape=(tk, tn))
        acc = ct.mma(a, b, acc)
    e_mul = (acc * 1.0)
    e_mul_1 = (s_arg2_1 * 1.0)
    e_add = (e_mul + e_mul_1)
    e_mul_2 = (e_add * s_arg3_1)
    e_add_1 = (s_arg4_1 + e_mul_2)
    ct.store(C, index=(bi, bj), tile=ct.astype(e_add_1, ct.bfloat16))

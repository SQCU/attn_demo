"""DERIVED contraction kernel — assembled from a traced torch program; do not edit."""

import cuda.tile as ct

SIGNATURE = {'sig': 'cc75e2ec87cf', 'derived': 'trace_contraction_program', 'semantics_version': 3, 'evidence': {'path': 'figures/vine_lowering/tile_intrinsic_probe.json', 'sha256': 'fc1f937e89ffd4779c95e9d56d81dfd642da9699454d58893e4eaf1858e17b71', 'device': 'NVIDIA GeForce RTX 5090', 'unix': 1787268671, 'schema': None}, 'program': {'placeholders': ['arg0_1', 'arg1_1', 'arg2_1'], 'shapes': [[8, 257, 512], [2048, 512], [2048]], 'steps': {'collapse_view': {'prim': 'identity', 'from': 'arg0_1', 'transposed': False}, 'transpose': {'prim': 'identity', 'from': 'arg1_1', 'transposed': True}, 'mul': {'prim': 'identity', 'from': 'mm', 'transposed': False}, 'mul_1': {'prim': 'identity', 'from': 'arg2_1', 'transposed': False}, 'broadcast_in_dim': {'prim': 'identity', 'from': 'mul_1', 'transposed': False}, 'add': {'prim': 'add', 'args': ['mul', 'broadcast_in_dim']}, 'split_dim': {'prim': 'identity', 'from': 'add', 'transposed': False}, 'mul_2': {'prim': 'mul', 'args': ['split_dim', 0.5]}, 'mul_3': {'prim': 'mul', 'args': ['split_dim', 0.7071067811865476]}, 'erf': {'prim': 'erf', 'args': ['mul_3']}, 'add_1': {'prim': 'add', 'args': ['erf', 1.0]}, 'mul_4': {'prim': 'mul', 'args': ['mul_2', 'add_1']}}, 'contraction': {'prim': 'mm', 'carry': None, 'a': 'collapse_view', 'b': 'transpose', 'out': 'mm', 'batched': False}, 'roles': ['arg0_1', 'arg1_1', ['arg2_1']], 'bake_transpose_b': True, 'dtypes': ['float32', 'float32', 'float32'], 'wrapper_collapse': {'arg0_1': [2056, 512]}, 'out_dtype': 'float32', 'outputs': ['mul_4'], 'output_shapes': [[8, 257, 2048]]}}


@ct.kernel
def kernel(ARG0_1, ARG1_1, ARG2_1, C, tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):
    bi = ct.bid(0)
    bj = ct.bid(1)
    s_arg2_1 = ct.astype(ct.load(ARG2_1, index=(0, bj), shape=(1, tn)), ct.float32)
    acc = ct.zeros((tm, tn), dtype=ct.float32)
    for k in range(ct.num_tiles(ARG0_1, axis=1, shape=(tm, tk))):
        a = ct.load(ARG0_1, index=(bi, k), shape=(tm, tk))
        b = ct.load(ARG1_1, index=(k, bj), shape=(tk, tn))
        acc = ct.mma(a, b, acc)
    e_add = (acc + s_arg2_1)
    e_mul_2 = (e_add * 0.5)
    e_mul_3 = (e_add * 0.7071067811865476)
    e_erf = ct.tanh(1.1283791671 * e_mul_3 * (1.0 + 0.0898 * e_mul_3 * e_mul_3))
    e_add_1 = (e_erf + 1.0)
    e_mul_4 = (e_mul_2 * e_add_1)
    ct.store(C, index=(bi, bj), tile=ct.astype(e_mul_4, ct.float32))

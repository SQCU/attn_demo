"""DERIVED contraction kernel — assembled from a traced torch program; do not edit."""

import cuda.tile as ct

SIGNATURE = {'sig': 'b2a488658ca2', 'derived': 'trace_contraction_program', 'semantics_version': 4, 'evidence': {'path': 'figures/vine_lowering/tile_intrinsic_probe.json', 'sha256': 'fc1f937e89ffd4779c95e9d56d81dfd642da9699454d58893e4eaf1858e17b71', 'device': 'NVIDIA GeForce RTX 5090', 'unix': 1787268671, 'schema': None}, 'program': {'placeholders': ['arg0_1', 'arg1_1', 'arg2_1', 'arg3_1', 'arg4_1'], 'shapes': [[8, 257, 2048], [512, 2048], [512], [512], [8, 257, 512]], 'steps': {'collapse_view': {'prim': 'identity', 'from': 'arg0_1', 'transposed': False}, 'transpose': {'prim': 'identity', 'from': 'arg1_1', 'transposed': True}, 'mul': {'prim': 'identity', 'from': 'mm', 'transposed': False}, 'mul_1': {'prim': 'identity', 'from': 'arg2_1', 'transposed': False}, 'broadcast_in_dim': {'prim': 'identity', 'from': 'mul_1', 'transposed': False}, 'add': {'prim': 'add', 'args': ['mul', 'broadcast_in_dim']}, 'split_dim': {'prim': 'identity', 'from': 'add', 'transposed': False}, 'broadcast_in_dim_1': {'prim': 'identity', 'from': 'arg3_1', 'transposed': False}, 'mul_2': {'prim': 'mul', 'args': ['split_dim', 'broadcast_in_dim_1']}, 'add_1': {'prim': 'add', 'args': ['arg4_1', 'mul_2']}}, 'contraction': {'prim': 'mm', 'carry': None, 'a': 'collapse_view', 'b': 'transpose', 'out': 'mm', 'batched': False}, 'roles': ['arg0_1', 'arg1_1', ['arg2_1', 'arg3_1', 'arg4_1']], 'bake_transpose_b': True, 'dtypes': ['float32', 'float32', 'float32', 'float32', 'float32'], 'wrapper_collapse': {'arg0_1': [2056, 2048], 'arg4_1': [2056, 512]}, 'out_dtype': 'float32', 'outputs': ['add_1'], 'output_shapes': [[8, 257, 512]]}}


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
    e_add = (acc + s_arg2_1)
    e_mul_2 = (e_add * s_arg3_1)
    e_add_1 = (s_arg4_1 + e_mul_2)
    ct.store(C, index=(bi, bj), tile=ct.astype(e_add_1, ct.float32))

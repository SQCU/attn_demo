"""DERIVED contraction kernel — assembled from a traced torch program; do not edit."""

import cuda.tile as ct

SIGNATURE = {'sig': 'c95626e4bf34', 'derived': 'trace_contraction_program', 'semantics_version': 3, 'evidence': {'path': 'figures/vine_lowering/tile_intrinsic_probe.json', 'sha256': 'fc1f937e89ffd4779c95e9d56d81dfd642da9699454d58893e4eaf1858e17b71', 'device': 'NVIDIA GeForce RTX 5090', 'unix': 1787268671, 'schema': None}, 'program': {'placeholders': ['arg0_1', 'arg1_1', 'arg2_1'], 'shapes': [[8, 257, 512], [1536, 512], [1536]], 'steps': {'collapse_view': {'prim': 'identity', 'from': 'arg0_1', 'transposed': False}, 'transpose': {'prim': 'identity', 'from': 'arg1_1', 'transposed': True}, 'convert_element_type': {'prim': 'astype', 'args': ['arg2_1'], 'dtype': 'float32'}, 'convert_element_type_1': {'prim': 'astype', 'args': ['collapse_view'], 'dtype': 'float32'}, 'convert_element_type_2': {'prim': 'astype', 'args': ['transpose'], 'dtype': 'float32'}, 'mul': {'prim': 'identity', 'from': 'mm', 'transposed': False}, 'mul_1': {'prim': 'identity', 'from': 'convert_element_type', 'transposed': False}, 'broadcast_in_dim': {'prim': 'identity', 'from': 'mul_1', 'transposed': False}, 'add': {'prim': 'add', 'args': ['mul', 'broadcast_in_dim']}, 'convert_element_type_3': {'prim': 'astype', 'args': ['add'], 'dtype': 'bfloat16'}, 'split_dim': {'prim': 'identity', 'from': 'convert_element_type_3', 'transposed': False}, 'split_dim_1': {'prim': 'identity', 'from': 'split_dim', 'transposed': False}, 'split_dim_2': {'prim': 'identity', 'from': 'split_dim_1', 'transposed': False}, 'transpose_1': {'prim': 'identity', 'from': 'split_dim_2', 'transposed': True}, 'as_strided': {'prim': 'as_strided', 'args': ['transpose_1', [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 0.0]}, 'as_strided_1': {'prim': 'as_strided', 'args': ['transpose_1', [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 512.0]}, 'as_strided_2': {'prim': 'as_strided', 'args': ['transpose_1', [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 1024.0]}, 'squeeze': {'prim': 'identity', 'from': 'as_strided', 'transposed': False}, 'squeeze_1': {'prim': 'identity', 'from': 'as_strided_1', 'transposed': False}, 'squeeze_2': {'prim': 'identity', 'from': 'as_strided_2', 'transposed': False}}, 'contraction': {'prim': 'mm', 'carry': None, 'a': 'convert_element_type_1', 'b': 'convert_element_type_2', 'out': 'mm', 'batched': False}, 'roles': ['arg0_1', 'arg1_1', ['arg2_1']], 'bake_transpose_b': True, 'dtypes': ['bfloat16', 'bfloat16', 'bfloat16'], 'wrapper_collapse': {'arg0_1': [2056, 512]}, 'alias_tail': [{'name': 'as_strided', 'prim': 'as_strided', 'args': ['transpose_1', [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 0.0]}, {'name': 'as_strided_1', 'prim': 'as_strided', 'args': ['transpose_1', [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 512.0]}, {'name': 'as_strided_2', 'prim': 'as_strided', 'args': ['transpose_1', [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 1024.0]}], 'out_dtype': 'bfloat16', 'outputs': ['squeeze', 'squeeze_1', 'squeeze_2'], 'output_shapes': [[8, 8, 257, 64], [8, 8, 257, 64], [8, 8, 257, 64]]}}


@ct.kernel
def kernel(ARG0_1, ARG1_1, ARG2_1, C, tm: ct.Constant, tn: ct.Constant, tk: ct.Constant):
    bi = ct.bid(0)
    bj = ct.bid(1)
    s_arg2_1 = ct.astype(ct.load(ARG2_1, index=(0, bj), shape=(1, tn)), ct.float32)
    acc = ct.zeros((tm, tn), dtype=ct.float32)
    for k in range(ct.num_tiles(ARG0_1, axis=1, shape=(tm, tk))):
        a = ct.load(ARG0_1, index=(bi, k), shape=(tm, tk))
        a = ct.astype(a, ct.float32)
        b = ct.load(ARG1_1, index=(k, bj), shape=(tk, tn))
        b = ct.astype(__transposed_value_in_scalar_position__, ct.float32)
        acc = ct.mma(a, b, acc)
    e_add = (acc + convert_element_type)
    e_convert_element_type_3 = ct.astype(e_add, ct.bfloat16)
    ct.store(C, index=(bi, bj), tile=ct.astype(e_convert_element_type_3, ct.bfloat16))

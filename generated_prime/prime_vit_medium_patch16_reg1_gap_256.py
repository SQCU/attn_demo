"""program' — emitted by emit_program_prime; the restructured program AS SOURCE.

Derived tile kernels are launched inline; untransformed regions are the
reference program's own ops. ``build(model)`` binds weights and returns
the program as a callable.
"""

import importlib.util
from pathlib import Path

import cuda.tile as ct
import torch

TM, TN, TK = 128, 128, 64
_STORE = Path(__file__).resolve().parent.parent / "figures/vine_lowering/tile_kernels"


def _kernel(sig):
    path = _STORE / f"k_{sig}.py"
    spec = importlib.util.spec_from_file_location(f"k_{sig}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.kernel


_KERNELS = {'2200f2a91003': _kernel('2200f2a91003'), '99b853361326': _kernel('99b853361326'), 'd288cfb03acf': _kernel('d288cfb03acf'), 'f6fe0ac14dd4': _kernel('f6fe0ac14dd4')}

_PAD = {}

def section_0(P, v_layer_norm):
    kernel = _KERNELS['d288cfb03acf']
    a = v_layer_norm.view(-1, v_layer_norm.shape[-1])
    b = P['0:arg1_1']
    s_arg2_1 = P['0:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((0, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    t_as_strided = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 0)
    t_as_strided_1 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 512)
    t_as_strided_2 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 1024)
    return t_as_strided.reshape([8, 8, 257, 64]), t_as_strided_1.reshape([8, 8, 257, 64]), t_as_strided_2.reshape([8, 8, 257, 64])

def section_1(P, v_reshape_1, v_dropout):
    kernel = _KERNELS['2200f2a91003']
    a = v_reshape_1.view(-1, v_reshape_1.shape[-1])
    s_arg4_1 = v_dropout.view(-1, v_dropout.shape[-1])
    b = P['1:arg1_1']
    s_arg2_1 = P['1:arg2_1']
    s_arg3_1 = P['1:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((1, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((1, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_2(P, v_layer_norm_1):
    kernel = _KERNELS['f6fe0ac14dd4']
    a = v_layer_norm_1.view(-1, v_layer_norm_1.shape[-1])
    b = P['2:arg1_1']
    s_arg2_1 = P['2:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((2, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 2048])

def section_3(P, v_dropout_2, v_add_1):
    kernel = _KERNELS['99b853361326']
    a = v_dropout_2.view(-1, v_dropout_2.shape[-1])
    s_arg4_1 = v_add_1.view(-1, v_add_1.shape[-1])
    b = P['3:arg1_1']
    s_arg2_1 = P['3:arg2_1']
    s_arg3_1 = P['3:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((3, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((3, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_4(P, v_layer_norm_2):
    kernel = _KERNELS['d288cfb03acf']
    a = v_layer_norm_2.view(-1, v_layer_norm_2.shape[-1])
    b = P['4:arg1_1']
    s_arg2_1 = P['4:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((4, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    t_as_strided = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 0)
    t_as_strided_1 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 512)
    t_as_strided_2 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 1024)
    return t_as_strided.reshape([8, 8, 257, 64]), t_as_strided_1.reshape([8, 8, 257, 64]), t_as_strided_2.reshape([8, 8, 257, 64])

def section_5(P, v_reshape_3, v_add_2):
    kernel = _KERNELS['2200f2a91003']
    a = v_reshape_3.view(-1, v_reshape_3.shape[-1])
    s_arg4_1 = v_add_2.view(-1, v_add_2.shape[-1])
    b = P['5:arg1_1']
    s_arg2_1 = P['5:arg2_1']
    s_arg3_1 = P['5:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((5, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((5, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_6(P, v_layer_norm_3):
    kernel = _KERNELS['f6fe0ac14dd4']
    a = v_layer_norm_3.view(-1, v_layer_norm_3.shape[-1])
    b = P['6:arg1_1']
    s_arg2_1 = P['6:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((6, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 2048])

def section_7(P, v_dropout_5, v_add_3):
    kernel = _KERNELS['99b853361326']
    a = v_dropout_5.view(-1, v_dropout_5.shape[-1])
    s_arg4_1 = v_add_3.view(-1, v_add_3.shape[-1])
    b = P['7:arg1_1']
    s_arg2_1 = P['7:arg2_1']
    s_arg3_1 = P['7:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((7, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((7, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_8(P, v_layer_norm_4):
    kernel = _KERNELS['d288cfb03acf']
    a = v_layer_norm_4.view(-1, v_layer_norm_4.shape[-1])
    b = P['8:arg1_1']
    s_arg2_1 = P['8:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((8, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    t_as_strided = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 0)
    t_as_strided_1 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 512)
    t_as_strided_2 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 1024)
    return t_as_strided.reshape([8, 8, 257, 64]), t_as_strided_1.reshape([8, 8, 257, 64]), t_as_strided_2.reshape([8, 8, 257, 64])

def section_9(P, v_reshape_5, v_add_4):
    kernel = _KERNELS['2200f2a91003']
    a = v_reshape_5.view(-1, v_reshape_5.shape[-1])
    s_arg4_1 = v_add_4.view(-1, v_add_4.shape[-1])
    b = P['9:arg1_1']
    s_arg2_1 = P['9:arg2_1']
    s_arg3_1 = P['9:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((9, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((9, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_10(P, v_layer_norm_5):
    kernel = _KERNELS['f6fe0ac14dd4']
    a = v_layer_norm_5.view(-1, v_layer_norm_5.shape[-1])
    b = P['10:arg1_1']
    s_arg2_1 = P['10:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((10, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 2048])

def section_11(P, v_dropout_8, v_add_5):
    kernel = _KERNELS['99b853361326']
    a = v_dropout_8.view(-1, v_dropout_8.shape[-1])
    s_arg4_1 = v_add_5.view(-1, v_add_5.shape[-1])
    b = P['11:arg1_1']
    s_arg2_1 = P['11:arg2_1']
    s_arg3_1 = P['11:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((11, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((11, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_12(P, v_layer_norm_6):
    kernel = _KERNELS['d288cfb03acf']
    a = v_layer_norm_6.view(-1, v_layer_norm_6.shape[-1])
    b = P['12:arg1_1']
    s_arg2_1 = P['12:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((12, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    t_as_strided = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 0)
    t_as_strided_1 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 512)
    t_as_strided_2 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 1024)
    return t_as_strided.reshape([8, 8, 257, 64]), t_as_strided_1.reshape([8, 8, 257, 64]), t_as_strided_2.reshape([8, 8, 257, 64])

def section_13(P, v_reshape_7, v_add_6):
    kernel = _KERNELS['2200f2a91003']
    a = v_reshape_7.view(-1, v_reshape_7.shape[-1])
    s_arg4_1 = v_add_6.view(-1, v_add_6.shape[-1])
    b = P['13:arg1_1']
    s_arg2_1 = P['13:arg2_1']
    s_arg3_1 = P['13:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((13, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((13, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_14(P, v_layer_norm_7):
    kernel = _KERNELS['f6fe0ac14dd4']
    a = v_layer_norm_7.view(-1, v_layer_norm_7.shape[-1])
    b = P['14:arg1_1']
    s_arg2_1 = P['14:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((14, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 2048])

def section_15(P, v_dropout_11, v_add_7):
    kernel = _KERNELS['99b853361326']
    a = v_dropout_11.view(-1, v_dropout_11.shape[-1])
    s_arg4_1 = v_add_7.view(-1, v_add_7.shape[-1])
    b = P['15:arg1_1']
    s_arg2_1 = P['15:arg2_1']
    s_arg3_1 = P['15:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((15, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((15, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_16(P, v_layer_norm_8):
    kernel = _KERNELS['d288cfb03acf']
    a = v_layer_norm_8.view(-1, v_layer_norm_8.shape[-1])
    b = P['16:arg1_1']
    s_arg2_1 = P['16:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((16, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    t_as_strided = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 0)
    t_as_strided_1 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 512)
    t_as_strided_2 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 1024)
    return t_as_strided.reshape([8, 8, 257, 64]), t_as_strided_1.reshape([8, 8, 257, 64]), t_as_strided_2.reshape([8, 8, 257, 64])

def section_17(P, v_reshape_9, v_add_8):
    kernel = _KERNELS['2200f2a91003']
    a = v_reshape_9.view(-1, v_reshape_9.shape[-1])
    s_arg4_1 = v_add_8.view(-1, v_add_8.shape[-1])
    b = P['17:arg1_1']
    s_arg2_1 = P['17:arg2_1']
    s_arg3_1 = P['17:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((17, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((17, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_18(P, v_layer_norm_9):
    kernel = _KERNELS['f6fe0ac14dd4']
    a = v_layer_norm_9.view(-1, v_layer_norm_9.shape[-1])
    b = P['18:arg1_1']
    s_arg2_1 = P['18:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((18, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 2048])

def section_19(P, v_dropout_14, v_add_9):
    kernel = _KERNELS['99b853361326']
    a = v_dropout_14.view(-1, v_dropout_14.shape[-1])
    s_arg4_1 = v_add_9.view(-1, v_add_9.shape[-1])
    b = P['19:arg1_1']
    s_arg2_1 = P['19:arg2_1']
    s_arg3_1 = P['19:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((19, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((19, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_20(P, v_layer_norm_10):
    kernel = _KERNELS['d288cfb03acf']
    a = v_layer_norm_10.view(-1, v_layer_norm_10.shape[-1])
    b = P['20:arg1_1']
    s_arg2_1 = P['20:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((20, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    t_as_strided = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 0)
    t_as_strided_1 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 512)
    t_as_strided_2 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 1024)
    return t_as_strided.reshape([8, 8, 257, 64]), t_as_strided_1.reshape([8, 8, 257, 64]), t_as_strided_2.reshape([8, 8, 257, 64])

def section_21(P, v_reshape_11, v_add_10):
    kernel = _KERNELS['2200f2a91003']
    a = v_reshape_11.view(-1, v_reshape_11.shape[-1])
    s_arg4_1 = v_add_10.view(-1, v_add_10.shape[-1])
    b = P['21:arg1_1']
    s_arg2_1 = P['21:arg2_1']
    s_arg3_1 = P['21:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((21, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((21, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_22(P, v_layer_norm_11):
    kernel = _KERNELS['f6fe0ac14dd4']
    a = v_layer_norm_11.view(-1, v_layer_norm_11.shape[-1])
    b = P['22:arg1_1']
    s_arg2_1 = P['22:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((22, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 2048])

def section_23(P, v_dropout_17, v_add_11):
    kernel = _KERNELS['99b853361326']
    a = v_dropout_17.view(-1, v_dropout_17.shape[-1])
    s_arg4_1 = v_add_11.view(-1, v_add_11.shape[-1])
    b = P['23:arg1_1']
    s_arg2_1 = P['23:arg2_1']
    s_arg3_1 = P['23:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((23, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((23, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_24(P, v_layer_norm_12):
    kernel = _KERNELS['d288cfb03acf']
    a = v_layer_norm_12.view(-1, v_layer_norm_12.shape[-1])
    b = P['24:arg1_1']
    s_arg2_1 = P['24:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((24, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    t_as_strided = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 0)
    t_as_strided_1 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 512)
    t_as_strided_2 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 1024)
    return t_as_strided.reshape([8, 8, 257, 64]), t_as_strided_1.reshape([8, 8, 257, 64]), t_as_strided_2.reshape([8, 8, 257, 64])

def section_25(P, v_reshape_13, v_add_12):
    kernel = _KERNELS['2200f2a91003']
    a = v_reshape_13.view(-1, v_reshape_13.shape[-1])
    s_arg4_1 = v_add_12.view(-1, v_add_12.shape[-1])
    b = P['25:arg1_1']
    s_arg2_1 = P['25:arg2_1']
    s_arg3_1 = P['25:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((25, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((25, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_26(P, v_layer_norm_13):
    kernel = _KERNELS['f6fe0ac14dd4']
    a = v_layer_norm_13.view(-1, v_layer_norm_13.shape[-1])
    b = P['26:arg1_1']
    s_arg2_1 = P['26:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((26, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 2048])

def section_27(P, v_dropout_20, v_add_13):
    kernel = _KERNELS['99b853361326']
    a = v_dropout_20.view(-1, v_dropout_20.shape[-1])
    s_arg4_1 = v_add_13.view(-1, v_add_13.shape[-1])
    b = P['27:arg1_1']
    s_arg2_1 = P['27:arg2_1']
    s_arg3_1 = P['27:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((27, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((27, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_28(P, v_layer_norm_14):
    kernel = _KERNELS['d288cfb03acf']
    a = v_layer_norm_14.view(-1, v_layer_norm_14.shape[-1])
    b = P['28:arg1_1']
    s_arg2_1 = P['28:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((28, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    t_as_strided = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 0)
    t_as_strided_1 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 512)
    t_as_strided_2 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 1024)
    return t_as_strided.reshape([8, 8, 257, 64]), t_as_strided_1.reshape([8, 8, 257, 64]), t_as_strided_2.reshape([8, 8, 257, 64])

def section_29(P, v_reshape_15, v_add_14):
    kernel = _KERNELS['2200f2a91003']
    a = v_reshape_15.view(-1, v_reshape_15.shape[-1])
    s_arg4_1 = v_add_14.view(-1, v_add_14.shape[-1])
    b = P['29:arg1_1']
    s_arg2_1 = P['29:arg2_1']
    s_arg3_1 = P['29:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((29, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((29, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_30(P, v_layer_norm_15):
    kernel = _KERNELS['f6fe0ac14dd4']
    a = v_layer_norm_15.view(-1, v_layer_norm_15.shape[-1])
    b = P['30:arg1_1']
    s_arg2_1 = P['30:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((30, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 2048])

def section_31(P, v_dropout_23, v_add_15):
    kernel = _KERNELS['99b853361326']
    a = v_dropout_23.view(-1, v_dropout_23.shape[-1])
    s_arg4_1 = v_add_15.view(-1, v_add_15.shape[-1])
    b = P['31:arg1_1']
    s_arg2_1 = P['31:arg2_1']
    s_arg3_1 = P['31:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((31, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((31, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_32(P, v_layer_norm_16):
    kernel = _KERNELS['d288cfb03acf']
    a = v_layer_norm_16.view(-1, v_layer_norm_16.shape[-1])
    b = P['32:arg1_1']
    s_arg2_1 = P['32:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((32, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    t_as_strided = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 0)
    t_as_strided_1 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 512)
    t_as_strided_2 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 1024)
    return t_as_strided.reshape([8, 8, 257, 64]), t_as_strided_1.reshape([8, 8, 257, 64]), t_as_strided_2.reshape([8, 8, 257, 64])

def section_33(P, v_reshape_17, v_add_16):
    kernel = _KERNELS['2200f2a91003']
    a = v_reshape_17.view(-1, v_reshape_17.shape[-1])
    s_arg4_1 = v_add_16.view(-1, v_add_16.shape[-1])
    b = P['33:arg1_1']
    s_arg2_1 = P['33:arg2_1']
    s_arg3_1 = P['33:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((33, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((33, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_34(P, v_layer_norm_17):
    kernel = _KERNELS['f6fe0ac14dd4']
    a = v_layer_norm_17.view(-1, v_layer_norm_17.shape[-1])
    b = P['34:arg1_1']
    s_arg2_1 = P['34:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((34, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 2048])

def section_35(P, v_dropout_26, v_add_17):
    kernel = _KERNELS['99b853361326']
    a = v_dropout_26.view(-1, v_dropout_26.shape[-1])
    s_arg4_1 = v_add_17.view(-1, v_add_17.shape[-1])
    b = P['35:arg1_1']
    s_arg2_1 = P['35:arg2_1']
    s_arg3_1 = P['35:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((35, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((35, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_36(P, v_layer_norm_18):
    kernel = _KERNELS['d288cfb03acf']
    a = v_layer_norm_18.view(-1, v_layer_norm_18.shape[-1])
    b = P['36:arg1_1']
    s_arg2_1 = P['36:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((36, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    t_as_strided = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 0)
    t_as_strided_1 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 512)
    t_as_strided_2 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 1024)
    return t_as_strided.reshape([8, 8, 257, 64]), t_as_strided_1.reshape([8, 8, 257, 64]), t_as_strided_2.reshape([8, 8, 257, 64])

def section_37(P, v_reshape_19, v_add_18):
    kernel = _KERNELS['2200f2a91003']
    a = v_reshape_19.view(-1, v_reshape_19.shape[-1])
    s_arg4_1 = v_add_18.view(-1, v_add_18.shape[-1])
    b = P['37:arg1_1']
    s_arg2_1 = P['37:arg2_1']
    s_arg3_1 = P['37:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((37, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((37, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_38(P, v_layer_norm_19):
    kernel = _KERNELS['f6fe0ac14dd4']
    a = v_layer_norm_19.view(-1, v_layer_norm_19.shape[-1])
    b = P['38:arg1_1']
    s_arg2_1 = P['38:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((38, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 2048])

def section_39(P, v_dropout_29, v_add_19):
    kernel = _KERNELS['99b853361326']
    a = v_dropout_29.view(-1, v_dropout_29.shape[-1])
    s_arg4_1 = v_add_19.view(-1, v_add_19.shape[-1])
    b = P['39:arg1_1']
    s_arg2_1 = P['39:arg2_1']
    s_arg3_1 = P['39:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((39, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((39, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_40(P, v_layer_norm_20):
    kernel = _KERNELS['d288cfb03acf']
    a = v_layer_norm_20.view(-1, v_layer_norm_20.shape[-1])
    b = P['40:arg1_1']
    s_arg2_1 = P['40:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((40, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    t_as_strided = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 0)
    t_as_strided_1 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 512)
    t_as_strided_2 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 1024)
    return t_as_strided.reshape([8, 8, 257, 64]), t_as_strided_1.reshape([8, 8, 257, 64]), t_as_strided_2.reshape([8, 8, 257, 64])

def section_41(P, v_reshape_21, v_add_20):
    kernel = _KERNELS['2200f2a91003']
    a = v_reshape_21.view(-1, v_reshape_21.shape[-1])
    s_arg4_1 = v_add_20.view(-1, v_add_20.shape[-1])
    b = P['41:arg1_1']
    s_arg2_1 = P['41:arg2_1']
    s_arg3_1 = P['41:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((41, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((41, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_42(P, v_layer_norm_21):
    kernel = _KERNELS['f6fe0ac14dd4']
    a = v_layer_norm_21.view(-1, v_layer_norm_21.shape[-1])
    b = P['42:arg1_1']
    s_arg2_1 = P['42:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((42, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 2048])

def section_43(P, v_dropout_32, v_add_21):
    kernel = _KERNELS['99b853361326']
    a = v_dropout_32.view(-1, v_dropout_32.shape[-1])
    s_arg4_1 = v_add_21.view(-1, v_add_21.shape[-1])
    b = P['43:arg1_1']
    s_arg2_1 = P['43:arg2_1']
    s_arg3_1 = P['43:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((43, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((43, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_44(P, v_layer_norm_22):
    kernel = _KERNELS['d288cfb03acf']
    a = v_layer_norm_22.view(-1, v_layer_norm_22.shape[-1])
    b = P['44:arg1_1']
    s_arg2_1 = P['44:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((44, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    t_as_strided = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 0)
    t_as_strided_1 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 512)
    t_as_strided_2 = torch.as_strided(result, [1, 8, 8, 257, 64], [512, 394752, 64, 1536, 1], 1024)
    return t_as_strided.reshape([8, 8, 257, 64]), t_as_strided_1.reshape([8, 8, 257, 64]), t_as_strided_2.reshape([8, 8, 257, 64])

def section_45(P, v_reshape_23, v_add_22):
    kernel = _KERNELS['2200f2a91003']
    a = v_reshape_23.view(-1, v_reshape_23.shape[-1])
    s_arg4_1 = v_add_22.view(-1, v_add_22.shape[-1])
    b = P['45:arg1_1']
    s_arg2_1 = P['45:arg2_1']
    s_arg3_1 = P['45:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((45, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((45, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def section_46(P, v_layer_norm_23):
    kernel = _KERNELS['f6fe0ac14dd4']
    a = v_layer_norm_23.view(-1, v_layer_norm_23.shape[-1])
    b = P['46:arg1_1']
    s_arg2_1 = P['46:arg2_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((46, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 2048])

def section_47(P, v_dropout_35, v_add_23):
    kernel = _KERNELS['99b853361326']
    a = v_dropout_35.view(-1, v_dropout_35.shape[-1])
    s_arg4_1 = v_add_23.view(-1, v_add_23.shape[-1])
    b = P['47:arg1_1']
    s_arg2_1 = P['47:arg2_1']
    s_arg3_1 = P['47:arg3_1']
    rows = a.shape[0]
    padded = (rows + TM - 1) // TM * TM
    if padded != rows:
        buffer = _PAD.setdefault((47, 'a', padded), a.new_zeros((padded, a.shape[1])))
        buffer[:rows].copy_(a)
        a = buffer
    if padded != rows and s_arg4_1.dim() == 2 and s_arg4_1.shape[0] == rows:
        buffer = _PAD.setdefault((47, 'arg4_1', padded), s_arg4_1.new_zeros((padded, s_arg4_1.shape[1])))
        buffer[:rows].copy_(s_arg4_1)
        s_arg4_1 = buffer
    n = b.shape[1]
    out = torch.empty((padded, n), device=a.device, dtype=torch.bfloat16)
    args = []
    args.append(a)
    args.append(b)
    args.append(s_arg2_1)
    args.append(s_arg3_1)
    args.append(s_arg4_1)
    ct.launch(torch.cuda.current_stream(), (padded // TM, n // TN, 1), kernel,
              tuple(args) + (out, TM, TN, TK))
    result = out[:rows].contiguous()
    return result.view([8, 257, 512])

def forward(P, x):
    v_p_reg_token = P['reg_token']
    v_p_pos_embed = P['pos_embed']
    v_p_patch_embed_proj_weight = P['patch_embed.proj.weight']
    v_p_patch_embed_proj_bias = P['patch_embed.proj.bias']
    v_p_blocks_0_norm1_weight = P['blocks.0.norm1.weight']
    v_p_blocks_0_norm1_bias = P['blocks.0.norm1.bias']
    v_p_blocks_0_attn_qkv_weight = P['blocks.0.attn.qkv.weight']
    v_p_blocks_0_attn_qkv_bias = P['blocks.0.attn.qkv.bias']
    v_p_blocks_0_attn_proj_weight = P['blocks.0.attn.proj.weight']
    v_p_blocks_0_attn_proj_bias = P['blocks.0.attn.proj.bias']
    v_p_blocks_0_ls1_gamma = P['blocks.0.ls1.gamma']
    v_p_blocks_0_norm2_weight = P['blocks.0.norm2.weight']
    v_p_blocks_0_norm2_bias = P['blocks.0.norm2.bias']
    v_p_blocks_0_mlp_fc1_weight = P['blocks.0.mlp.fc1.weight']
    v_p_blocks_0_mlp_fc1_bias = P['blocks.0.mlp.fc1.bias']
    v_p_blocks_0_mlp_fc2_weight = P['blocks.0.mlp.fc2.weight']
    v_p_blocks_0_mlp_fc2_bias = P['blocks.0.mlp.fc2.bias']
    v_p_blocks_0_ls2_gamma = P['blocks.0.ls2.gamma']
    v_p_blocks_1_norm1_weight = P['blocks.1.norm1.weight']
    v_p_blocks_1_norm1_bias = P['blocks.1.norm1.bias']
    v_p_blocks_1_attn_qkv_weight = P['blocks.1.attn.qkv.weight']
    v_p_blocks_1_attn_qkv_bias = P['blocks.1.attn.qkv.bias']
    v_p_blocks_1_attn_proj_weight = P['blocks.1.attn.proj.weight']
    v_p_blocks_1_attn_proj_bias = P['blocks.1.attn.proj.bias']
    v_p_blocks_1_ls1_gamma = P['blocks.1.ls1.gamma']
    v_p_blocks_1_norm2_weight = P['blocks.1.norm2.weight']
    v_p_blocks_1_norm2_bias = P['blocks.1.norm2.bias']
    v_p_blocks_1_mlp_fc1_weight = P['blocks.1.mlp.fc1.weight']
    v_p_blocks_1_mlp_fc1_bias = P['blocks.1.mlp.fc1.bias']
    v_p_blocks_1_mlp_fc2_weight = P['blocks.1.mlp.fc2.weight']
    v_p_blocks_1_mlp_fc2_bias = P['blocks.1.mlp.fc2.bias']
    v_p_blocks_1_ls2_gamma = P['blocks.1.ls2.gamma']
    v_p_blocks_2_norm1_weight = P['blocks.2.norm1.weight']
    v_p_blocks_2_norm1_bias = P['blocks.2.norm1.bias']
    v_p_blocks_2_attn_qkv_weight = P['blocks.2.attn.qkv.weight']
    v_p_blocks_2_attn_qkv_bias = P['blocks.2.attn.qkv.bias']
    v_p_blocks_2_attn_proj_weight = P['blocks.2.attn.proj.weight']
    v_p_blocks_2_attn_proj_bias = P['blocks.2.attn.proj.bias']
    v_p_blocks_2_ls1_gamma = P['blocks.2.ls1.gamma']
    v_p_blocks_2_norm2_weight = P['blocks.2.norm2.weight']
    v_p_blocks_2_norm2_bias = P['blocks.2.norm2.bias']
    v_p_blocks_2_mlp_fc1_weight = P['blocks.2.mlp.fc1.weight']
    v_p_blocks_2_mlp_fc1_bias = P['blocks.2.mlp.fc1.bias']
    v_p_blocks_2_mlp_fc2_weight = P['blocks.2.mlp.fc2.weight']
    v_p_blocks_2_mlp_fc2_bias = P['blocks.2.mlp.fc2.bias']
    v_p_blocks_2_ls2_gamma = P['blocks.2.ls2.gamma']
    v_p_blocks_3_norm1_weight = P['blocks.3.norm1.weight']
    v_p_blocks_3_norm1_bias = P['blocks.3.norm1.bias']
    v_p_blocks_3_attn_qkv_weight = P['blocks.3.attn.qkv.weight']
    v_p_blocks_3_attn_qkv_bias = P['blocks.3.attn.qkv.bias']
    v_p_blocks_3_attn_proj_weight = P['blocks.3.attn.proj.weight']
    v_p_blocks_3_attn_proj_bias = P['blocks.3.attn.proj.bias']
    v_p_blocks_3_ls1_gamma = P['blocks.3.ls1.gamma']
    v_p_blocks_3_norm2_weight = P['blocks.3.norm2.weight']
    v_p_blocks_3_norm2_bias = P['blocks.3.norm2.bias']
    v_p_blocks_3_mlp_fc1_weight = P['blocks.3.mlp.fc1.weight']
    v_p_blocks_3_mlp_fc1_bias = P['blocks.3.mlp.fc1.bias']
    v_p_blocks_3_mlp_fc2_weight = P['blocks.3.mlp.fc2.weight']
    v_p_blocks_3_mlp_fc2_bias = P['blocks.3.mlp.fc2.bias']
    v_p_blocks_3_ls2_gamma = P['blocks.3.ls2.gamma']
    v_p_blocks_4_norm1_weight = P['blocks.4.norm1.weight']
    v_p_blocks_4_norm1_bias = P['blocks.4.norm1.bias']
    v_p_blocks_4_attn_qkv_weight = P['blocks.4.attn.qkv.weight']
    v_p_blocks_4_attn_qkv_bias = P['blocks.4.attn.qkv.bias']
    v_p_blocks_4_attn_proj_weight = P['blocks.4.attn.proj.weight']
    v_p_blocks_4_attn_proj_bias = P['blocks.4.attn.proj.bias']
    v_p_blocks_4_ls1_gamma = P['blocks.4.ls1.gamma']
    v_p_blocks_4_norm2_weight = P['blocks.4.norm2.weight']
    v_p_blocks_4_norm2_bias = P['blocks.4.norm2.bias']
    v_p_blocks_4_mlp_fc1_weight = P['blocks.4.mlp.fc1.weight']
    v_p_blocks_4_mlp_fc1_bias = P['blocks.4.mlp.fc1.bias']
    v_p_blocks_4_mlp_fc2_weight = P['blocks.4.mlp.fc2.weight']
    v_p_blocks_4_mlp_fc2_bias = P['blocks.4.mlp.fc2.bias']
    v_p_blocks_4_ls2_gamma = P['blocks.4.ls2.gamma']
    v_p_blocks_5_norm1_weight = P['blocks.5.norm1.weight']
    v_p_blocks_5_norm1_bias = P['blocks.5.norm1.bias']
    v_p_blocks_5_attn_qkv_weight = P['blocks.5.attn.qkv.weight']
    v_p_blocks_5_attn_qkv_bias = P['blocks.5.attn.qkv.bias']
    v_p_blocks_5_attn_proj_weight = P['blocks.5.attn.proj.weight']
    v_p_blocks_5_attn_proj_bias = P['blocks.5.attn.proj.bias']
    v_p_blocks_5_ls1_gamma = P['blocks.5.ls1.gamma']
    v_p_blocks_5_norm2_weight = P['blocks.5.norm2.weight']
    v_p_blocks_5_norm2_bias = P['blocks.5.norm2.bias']
    v_p_blocks_5_mlp_fc1_weight = P['blocks.5.mlp.fc1.weight']
    v_p_blocks_5_mlp_fc1_bias = P['blocks.5.mlp.fc1.bias']
    v_p_blocks_5_mlp_fc2_weight = P['blocks.5.mlp.fc2.weight']
    v_p_blocks_5_mlp_fc2_bias = P['blocks.5.mlp.fc2.bias']
    v_p_blocks_5_ls2_gamma = P['blocks.5.ls2.gamma']
    v_p_blocks_6_norm1_weight = P['blocks.6.norm1.weight']
    v_p_blocks_6_norm1_bias = P['blocks.6.norm1.bias']
    v_p_blocks_6_attn_qkv_weight = P['blocks.6.attn.qkv.weight']
    v_p_blocks_6_attn_qkv_bias = P['blocks.6.attn.qkv.bias']
    v_p_blocks_6_attn_proj_weight = P['blocks.6.attn.proj.weight']
    v_p_blocks_6_attn_proj_bias = P['blocks.6.attn.proj.bias']
    v_p_blocks_6_ls1_gamma = P['blocks.6.ls1.gamma']
    v_p_blocks_6_norm2_weight = P['blocks.6.norm2.weight']
    v_p_blocks_6_norm2_bias = P['blocks.6.norm2.bias']
    v_p_blocks_6_mlp_fc1_weight = P['blocks.6.mlp.fc1.weight']
    v_p_blocks_6_mlp_fc1_bias = P['blocks.6.mlp.fc1.bias']
    v_p_blocks_6_mlp_fc2_weight = P['blocks.6.mlp.fc2.weight']
    v_p_blocks_6_mlp_fc2_bias = P['blocks.6.mlp.fc2.bias']
    v_p_blocks_6_ls2_gamma = P['blocks.6.ls2.gamma']
    v_p_blocks_7_norm1_weight = P['blocks.7.norm1.weight']
    v_p_blocks_7_norm1_bias = P['blocks.7.norm1.bias']
    v_p_blocks_7_attn_qkv_weight = P['blocks.7.attn.qkv.weight']
    v_p_blocks_7_attn_qkv_bias = P['blocks.7.attn.qkv.bias']
    v_p_blocks_7_attn_proj_weight = P['blocks.7.attn.proj.weight']
    v_p_blocks_7_attn_proj_bias = P['blocks.7.attn.proj.bias']
    v_p_blocks_7_ls1_gamma = P['blocks.7.ls1.gamma']
    v_p_blocks_7_norm2_weight = P['blocks.7.norm2.weight']
    v_p_blocks_7_norm2_bias = P['blocks.7.norm2.bias']
    v_p_blocks_7_mlp_fc1_weight = P['blocks.7.mlp.fc1.weight']
    v_p_blocks_7_mlp_fc1_bias = P['blocks.7.mlp.fc1.bias']
    v_p_blocks_7_mlp_fc2_weight = P['blocks.7.mlp.fc2.weight']
    v_p_blocks_7_mlp_fc2_bias = P['blocks.7.mlp.fc2.bias']
    v_p_blocks_7_ls2_gamma = P['blocks.7.ls2.gamma']
    v_p_blocks_8_norm1_weight = P['blocks.8.norm1.weight']
    v_p_blocks_8_norm1_bias = P['blocks.8.norm1.bias']
    v_p_blocks_8_attn_qkv_weight = P['blocks.8.attn.qkv.weight']
    v_p_blocks_8_attn_qkv_bias = P['blocks.8.attn.qkv.bias']
    v_p_blocks_8_attn_proj_weight = P['blocks.8.attn.proj.weight']
    v_p_blocks_8_attn_proj_bias = P['blocks.8.attn.proj.bias']
    v_p_blocks_8_ls1_gamma = P['blocks.8.ls1.gamma']
    v_p_blocks_8_norm2_weight = P['blocks.8.norm2.weight']
    v_p_blocks_8_norm2_bias = P['blocks.8.norm2.bias']
    v_p_blocks_8_mlp_fc1_weight = P['blocks.8.mlp.fc1.weight']
    v_p_blocks_8_mlp_fc1_bias = P['blocks.8.mlp.fc1.bias']
    v_p_blocks_8_mlp_fc2_weight = P['blocks.8.mlp.fc2.weight']
    v_p_blocks_8_mlp_fc2_bias = P['blocks.8.mlp.fc2.bias']
    v_p_blocks_8_ls2_gamma = P['blocks.8.ls2.gamma']
    v_p_blocks_9_norm1_weight = P['blocks.9.norm1.weight']
    v_p_blocks_9_norm1_bias = P['blocks.9.norm1.bias']
    v_p_blocks_9_attn_qkv_weight = P['blocks.9.attn.qkv.weight']
    v_p_blocks_9_attn_qkv_bias = P['blocks.9.attn.qkv.bias']
    v_p_blocks_9_attn_proj_weight = P['blocks.9.attn.proj.weight']
    v_p_blocks_9_attn_proj_bias = P['blocks.9.attn.proj.bias']
    v_p_blocks_9_ls1_gamma = P['blocks.9.ls1.gamma']
    v_p_blocks_9_norm2_weight = P['blocks.9.norm2.weight']
    v_p_blocks_9_norm2_bias = P['blocks.9.norm2.bias']
    v_p_blocks_9_mlp_fc1_weight = P['blocks.9.mlp.fc1.weight']
    v_p_blocks_9_mlp_fc1_bias = P['blocks.9.mlp.fc1.bias']
    v_p_blocks_9_mlp_fc2_weight = P['blocks.9.mlp.fc2.weight']
    v_p_blocks_9_mlp_fc2_bias = P['blocks.9.mlp.fc2.bias']
    v_p_blocks_9_ls2_gamma = P['blocks.9.ls2.gamma']
    v_p_blocks_10_norm1_weight = P['blocks.10.norm1.weight']
    v_p_blocks_10_norm1_bias = P['blocks.10.norm1.bias']
    v_p_blocks_10_attn_qkv_weight = P['blocks.10.attn.qkv.weight']
    v_p_blocks_10_attn_qkv_bias = P['blocks.10.attn.qkv.bias']
    v_p_blocks_10_attn_proj_weight = P['blocks.10.attn.proj.weight']
    v_p_blocks_10_attn_proj_bias = P['blocks.10.attn.proj.bias']
    v_p_blocks_10_ls1_gamma = P['blocks.10.ls1.gamma']
    v_p_blocks_10_norm2_weight = P['blocks.10.norm2.weight']
    v_p_blocks_10_norm2_bias = P['blocks.10.norm2.bias']
    v_p_blocks_10_mlp_fc1_weight = P['blocks.10.mlp.fc1.weight']
    v_p_blocks_10_mlp_fc1_bias = P['blocks.10.mlp.fc1.bias']
    v_p_blocks_10_mlp_fc2_weight = P['blocks.10.mlp.fc2.weight']
    v_p_blocks_10_mlp_fc2_bias = P['blocks.10.mlp.fc2.bias']
    v_p_blocks_10_ls2_gamma = P['blocks.10.ls2.gamma']
    v_p_blocks_11_norm1_weight = P['blocks.11.norm1.weight']
    v_p_blocks_11_norm1_bias = P['blocks.11.norm1.bias']
    v_p_blocks_11_attn_qkv_weight = P['blocks.11.attn.qkv.weight']
    v_p_blocks_11_attn_qkv_bias = P['blocks.11.attn.qkv.bias']
    v_p_blocks_11_attn_proj_weight = P['blocks.11.attn.proj.weight']
    v_p_blocks_11_attn_proj_bias = P['blocks.11.attn.proj.bias']
    v_p_blocks_11_ls1_gamma = P['blocks.11.ls1.gamma']
    v_p_blocks_11_norm2_weight = P['blocks.11.norm2.weight']
    v_p_blocks_11_norm2_bias = P['blocks.11.norm2.bias']
    v_p_blocks_11_mlp_fc1_weight = P['blocks.11.mlp.fc1.weight']
    v_p_blocks_11_mlp_fc1_bias = P['blocks.11.mlp.fc1.bias']
    v_p_blocks_11_mlp_fc2_weight = P['blocks.11.mlp.fc2.weight']
    v_p_blocks_11_mlp_fc2_bias = P['blocks.11.mlp.fc2.bias']
    v_p_blocks_11_ls2_gamma = P['blocks.11.ls2.gamma']
    v_p_fc_norm_weight = P['fc_norm.weight']
    v_p_fc_norm_bias = P['fc_norm.bias']
    v_p_head_weight = P['head.weight']
    v_p_head_bias = P['head.bias']
    v_x = x
    v_conv2d = torch.ops.aten.conv2d.default(v_x, v_p_patch_embed_proj_weight, v_p_patch_embed_proj_bias, [16, 16])
    v_flatten = torch.ops.aten.flatten.using_ints(v_conv2d, 2)
    v_transpose = torch.ops.aten.transpose.int(v_flatten, 1, 2)
    v_expand = torch.ops.aten.expand.default(v_p_reg_token, [8, -1, -1])
    v_add = torch.ops.aten.add.Tensor(v_transpose, v_p_pos_embed)
    v_cat = torch.ops.aten.cat.default([v_expand, v_add], 1)
    v_dropout = torch.ops.aten.dropout.default(v_cat, 0.0, False)
    v_layer_norm = torch.ops.aten.layer_norm.default(v_dropout, [512], v_p_blocks_0_norm1_weight, v_p_blocks_0_norm1_bias, 1e-06, False)
    v_getitem, v_getitem_1, v_getitem_2 = section_0(P, v_layer_norm)
    v_scaled_dot_product_attention = torch.ops.aten.scaled_dot_product_attention.default(v_getitem, v_getitem_1, v_getitem_2)
    v_transpose_1 = torch.ops.aten.transpose.int(v_scaled_dot_product_attention, 1, 2)
    v_reshape_1 = torch.ops.aten.reshape.default(v_transpose_1, [8, 257, 512])
    v_add_1 = section_1(P, v_reshape_1, v_dropout)
    v_layer_norm_1 = torch.ops.aten.layer_norm.default(v_add_1, [512], v_p_blocks_0_norm2_weight, v_p_blocks_0_norm2_bias, 1e-06, False)
    v_dropout_2 = section_2(P, v_layer_norm_1)
    v_add_2 = section_3(P, v_dropout_2, v_add_1)
    v_layer_norm_2 = torch.ops.aten.layer_norm.default(v_add_2, [512], v_p_blocks_1_norm1_weight, v_p_blocks_1_norm1_bias, 1e-06, False)
    v_getitem_3, v_getitem_4, v_getitem_5 = section_4(P, v_layer_norm_2)
    v_scaled_dot_product_attention_1 = torch.ops.aten.scaled_dot_product_attention.default(v_getitem_3, v_getitem_4, v_getitem_5)
    v_transpose_2 = torch.ops.aten.transpose.int(v_scaled_dot_product_attention_1, 1, 2)
    v_reshape_3 = torch.ops.aten.reshape.default(v_transpose_2, [8, 257, 512])
    v_add_3 = section_5(P, v_reshape_3, v_add_2)
    v_layer_norm_3 = torch.ops.aten.layer_norm.default(v_add_3, [512], v_p_blocks_1_norm2_weight, v_p_blocks_1_norm2_bias, 1e-06, False)
    v_dropout_5 = section_6(P, v_layer_norm_3)
    v_add_4 = section_7(P, v_dropout_5, v_add_3)
    v_layer_norm_4 = torch.ops.aten.layer_norm.default(v_add_4, [512], v_p_blocks_2_norm1_weight, v_p_blocks_2_norm1_bias, 1e-06, False)
    v_getitem_6, v_getitem_7, v_getitem_8 = section_8(P, v_layer_norm_4)
    v_scaled_dot_product_attention_2 = torch.ops.aten.scaled_dot_product_attention.default(v_getitem_6, v_getitem_7, v_getitem_8)
    v_transpose_3 = torch.ops.aten.transpose.int(v_scaled_dot_product_attention_2, 1, 2)
    v_reshape_5 = torch.ops.aten.reshape.default(v_transpose_3, [8, 257, 512])
    v_add_5 = section_9(P, v_reshape_5, v_add_4)
    v_layer_norm_5 = torch.ops.aten.layer_norm.default(v_add_5, [512], v_p_blocks_2_norm2_weight, v_p_blocks_2_norm2_bias, 1e-06, False)
    v_dropout_8 = section_10(P, v_layer_norm_5)
    v_add_6 = section_11(P, v_dropout_8, v_add_5)
    v_layer_norm_6 = torch.ops.aten.layer_norm.default(v_add_6, [512], v_p_blocks_3_norm1_weight, v_p_blocks_3_norm1_bias, 1e-06, False)
    v_getitem_9, v_getitem_10, v_getitem_11 = section_12(P, v_layer_norm_6)
    v_scaled_dot_product_attention_3 = torch.ops.aten.scaled_dot_product_attention.default(v_getitem_9, v_getitem_10, v_getitem_11)
    v_transpose_4 = torch.ops.aten.transpose.int(v_scaled_dot_product_attention_3, 1, 2)
    v_reshape_7 = torch.ops.aten.reshape.default(v_transpose_4, [8, 257, 512])
    v_add_7 = section_13(P, v_reshape_7, v_add_6)
    v_layer_norm_7 = torch.ops.aten.layer_norm.default(v_add_7, [512], v_p_blocks_3_norm2_weight, v_p_blocks_3_norm2_bias, 1e-06, False)
    v_dropout_11 = section_14(P, v_layer_norm_7)
    v_add_8 = section_15(P, v_dropout_11, v_add_7)
    v_layer_norm_8 = torch.ops.aten.layer_norm.default(v_add_8, [512], v_p_blocks_4_norm1_weight, v_p_blocks_4_norm1_bias, 1e-06, False)
    v_getitem_12, v_getitem_13, v_getitem_14 = section_16(P, v_layer_norm_8)
    v_scaled_dot_product_attention_4 = torch.ops.aten.scaled_dot_product_attention.default(v_getitem_12, v_getitem_13, v_getitem_14)
    v_transpose_5 = torch.ops.aten.transpose.int(v_scaled_dot_product_attention_4, 1, 2)
    v_reshape_9 = torch.ops.aten.reshape.default(v_transpose_5, [8, 257, 512])
    v_add_9 = section_17(P, v_reshape_9, v_add_8)
    v_layer_norm_9 = torch.ops.aten.layer_norm.default(v_add_9, [512], v_p_blocks_4_norm2_weight, v_p_blocks_4_norm2_bias, 1e-06, False)
    v_dropout_14 = section_18(P, v_layer_norm_9)
    v_add_10 = section_19(P, v_dropout_14, v_add_9)
    v_layer_norm_10 = torch.ops.aten.layer_norm.default(v_add_10, [512], v_p_blocks_5_norm1_weight, v_p_blocks_5_norm1_bias, 1e-06, False)
    v_getitem_15, v_getitem_16, v_getitem_17 = section_20(P, v_layer_norm_10)
    v_scaled_dot_product_attention_5 = torch.ops.aten.scaled_dot_product_attention.default(v_getitem_15, v_getitem_16, v_getitem_17)
    v_transpose_6 = torch.ops.aten.transpose.int(v_scaled_dot_product_attention_5, 1, 2)
    v_reshape_11 = torch.ops.aten.reshape.default(v_transpose_6, [8, 257, 512])
    v_add_11 = section_21(P, v_reshape_11, v_add_10)
    v_layer_norm_11 = torch.ops.aten.layer_norm.default(v_add_11, [512], v_p_blocks_5_norm2_weight, v_p_blocks_5_norm2_bias, 1e-06, False)
    v_dropout_17 = section_22(P, v_layer_norm_11)
    v_add_12 = section_23(P, v_dropout_17, v_add_11)
    v_layer_norm_12 = torch.ops.aten.layer_norm.default(v_add_12, [512], v_p_blocks_6_norm1_weight, v_p_blocks_6_norm1_bias, 1e-06, False)
    v_getitem_18, v_getitem_19, v_getitem_20 = section_24(P, v_layer_norm_12)
    v_scaled_dot_product_attention_6 = torch.ops.aten.scaled_dot_product_attention.default(v_getitem_18, v_getitem_19, v_getitem_20)
    v_transpose_7 = torch.ops.aten.transpose.int(v_scaled_dot_product_attention_6, 1, 2)
    v_reshape_13 = torch.ops.aten.reshape.default(v_transpose_7, [8, 257, 512])
    v_add_13 = section_25(P, v_reshape_13, v_add_12)
    v_layer_norm_13 = torch.ops.aten.layer_norm.default(v_add_13, [512], v_p_blocks_6_norm2_weight, v_p_blocks_6_norm2_bias, 1e-06, False)
    v_dropout_20 = section_26(P, v_layer_norm_13)
    v_add_14 = section_27(P, v_dropout_20, v_add_13)
    v_layer_norm_14 = torch.ops.aten.layer_norm.default(v_add_14, [512], v_p_blocks_7_norm1_weight, v_p_blocks_7_norm1_bias, 1e-06, False)
    v_getitem_21, v_getitem_22, v_getitem_23 = section_28(P, v_layer_norm_14)
    v_scaled_dot_product_attention_7 = torch.ops.aten.scaled_dot_product_attention.default(v_getitem_21, v_getitem_22, v_getitem_23)
    v_transpose_8 = torch.ops.aten.transpose.int(v_scaled_dot_product_attention_7, 1, 2)
    v_reshape_15 = torch.ops.aten.reshape.default(v_transpose_8, [8, 257, 512])
    v_add_15 = section_29(P, v_reshape_15, v_add_14)
    v_layer_norm_15 = torch.ops.aten.layer_norm.default(v_add_15, [512], v_p_blocks_7_norm2_weight, v_p_blocks_7_norm2_bias, 1e-06, False)
    v_dropout_23 = section_30(P, v_layer_norm_15)
    v_add_16 = section_31(P, v_dropout_23, v_add_15)
    v_layer_norm_16 = torch.ops.aten.layer_norm.default(v_add_16, [512], v_p_blocks_8_norm1_weight, v_p_blocks_8_norm1_bias, 1e-06, False)
    v_getitem_24, v_getitem_25, v_getitem_26 = section_32(P, v_layer_norm_16)
    v_scaled_dot_product_attention_8 = torch.ops.aten.scaled_dot_product_attention.default(v_getitem_24, v_getitem_25, v_getitem_26)
    v_transpose_9 = torch.ops.aten.transpose.int(v_scaled_dot_product_attention_8, 1, 2)
    v_reshape_17 = torch.ops.aten.reshape.default(v_transpose_9, [8, 257, 512])
    v_add_17 = section_33(P, v_reshape_17, v_add_16)
    v_layer_norm_17 = torch.ops.aten.layer_norm.default(v_add_17, [512], v_p_blocks_8_norm2_weight, v_p_blocks_8_norm2_bias, 1e-06, False)
    v_dropout_26 = section_34(P, v_layer_norm_17)
    v_add_18 = section_35(P, v_dropout_26, v_add_17)
    v_layer_norm_18 = torch.ops.aten.layer_norm.default(v_add_18, [512], v_p_blocks_9_norm1_weight, v_p_blocks_9_norm1_bias, 1e-06, False)
    v_getitem_27, v_getitem_28, v_getitem_29 = section_36(P, v_layer_norm_18)
    v_scaled_dot_product_attention_9 = torch.ops.aten.scaled_dot_product_attention.default(v_getitem_27, v_getitem_28, v_getitem_29)
    v_transpose_10 = torch.ops.aten.transpose.int(v_scaled_dot_product_attention_9, 1, 2)
    v_reshape_19 = torch.ops.aten.reshape.default(v_transpose_10, [8, 257, 512])
    v_add_19 = section_37(P, v_reshape_19, v_add_18)
    v_layer_norm_19 = torch.ops.aten.layer_norm.default(v_add_19, [512], v_p_blocks_9_norm2_weight, v_p_blocks_9_norm2_bias, 1e-06, False)
    v_dropout_29 = section_38(P, v_layer_norm_19)
    v_add_20 = section_39(P, v_dropout_29, v_add_19)
    v_layer_norm_20 = torch.ops.aten.layer_norm.default(v_add_20, [512], v_p_blocks_10_norm1_weight, v_p_blocks_10_norm1_bias, 1e-06, False)
    v_getitem_30, v_getitem_31, v_getitem_32 = section_40(P, v_layer_norm_20)
    v_scaled_dot_product_attention_10 = torch.ops.aten.scaled_dot_product_attention.default(v_getitem_30, v_getitem_31, v_getitem_32)
    v_transpose_11 = torch.ops.aten.transpose.int(v_scaled_dot_product_attention_10, 1, 2)
    v_reshape_21 = torch.ops.aten.reshape.default(v_transpose_11, [8, 257, 512])
    v_add_21 = section_41(P, v_reshape_21, v_add_20)
    v_layer_norm_21 = torch.ops.aten.layer_norm.default(v_add_21, [512], v_p_blocks_10_norm2_weight, v_p_blocks_10_norm2_bias, 1e-06, False)
    v_dropout_32 = section_42(P, v_layer_norm_21)
    v_add_22 = section_43(P, v_dropout_32, v_add_21)
    v_layer_norm_22 = torch.ops.aten.layer_norm.default(v_add_22, [512], v_p_blocks_11_norm1_weight, v_p_blocks_11_norm1_bias, 1e-06, False)
    v_getitem_33, v_getitem_34, v_getitem_35 = section_44(P, v_layer_norm_22)
    v_scaled_dot_product_attention_11 = torch.ops.aten.scaled_dot_product_attention.default(v_getitem_33, v_getitem_34, v_getitem_35)
    v_transpose_12 = torch.ops.aten.transpose.int(v_scaled_dot_product_attention_11, 1, 2)
    v_reshape_23 = torch.ops.aten.reshape.default(v_transpose_12, [8, 257, 512])
    v_add_23 = section_45(P, v_reshape_23, v_add_22)
    v_layer_norm_23 = torch.ops.aten.layer_norm.default(v_add_23, [512], v_p_blocks_11_norm2_weight, v_p_blocks_11_norm2_bias, 1e-06, False)
    v_dropout_35 = section_46(P, v_layer_norm_23)
    v_add_24 = section_47(P, v_dropout_35, v_add_23)
    v_slice_1 = torch.ops.aten.slice.Tensor(v_add_24, 1, 1, 9223372036854775807)
    v_mean = torch.ops.aten.mean.dim(v_slice_1, [1])
    v_layer_norm_24 = torch.ops.aten.layer_norm.default(v_mean, [512], v_p_fc_norm_weight, v_p_fc_norm_bias, 1e-06, False)
    v_dropout_37 = torch.ops.aten.dropout.default(v_layer_norm_24, 0.0, False)
    v_linear_48 = torch.ops.aten.linear.default(v_dropout_37, v_p_head_weight, v_p_head_bias)
    return v_linear_48

def build(model, device="cuda"):
    state = dict(model.state_dict())
    P = {}
    for k, v in state.items():
        P[k] = v.to(device)
    P['0:arg1_1'] = state['blocks.0.attn.qkv.weight'].to(device, torch.bfloat16).t().contiguous()
    P['0:arg2_1'] = state['blocks.0.attn.qkv.bias'].to(device, torch.bfloat16).view(1, -1)
    P['1:arg1_1'] = state['blocks.0.attn.proj.weight'].to(device, torch.bfloat16).t().contiguous()
    P['1:arg2_1'] = state['blocks.0.attn.proj.bias'].to(device, torch.bfloat16).view(1, -1)
    P['1:arg3_1'] = state['blocks.0.ls1.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['2:arg1_1'] = state['blocks.0.mlp.fc1.weight'].to(device, torch.bfloat16).t().contiguous()
    P['2:arg2_1'] = state['blocks.0.mlp.fc1.bias'].to(device, torch.bfloat16).view(1, -1)
    P['3:arg1_1'] = state['blocks.0.mlp.fc2.weight'].to(device, torch.bfloat16).t().contiguous()
    P['3:arg2_1'] = state['blocks.0.mlp.fc2.bias'].to(device, torch.bfloat16).view(1, -1)
    P['3:arg3_1'] = state['blocks.0.ls2.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['4:arg1_1'] = state['blocks.1.attn.qkv.weight'].to(device, torch.bfloat16).t().contiguous()
    P['4:arg2_1'] = state['blocks.1.attn.qkv.bias'].to(device, torch.bfloat16).view(1, -1)
    P['5:arg1_1'] = state['blocks.1.attn.proj.weight'].to(device, torch.bfloat16).t().contiguous()
    P['5:arg2_1'] = state['blocks.1.attn.proj.bias'].to(device, torch.bfloat16).view(1, -1)
    P['5:arg3_1'] = state['blocks.1.ls1.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['6:arg1_1'] = state['blocks.1.mlp.fc1.weight'].to(device, torch.bfloat16).t().contiguous()
    P['6:arg2_1'] = state['blocks.1.mlp.fc1.bias'].to(device, torch.bfloat16).view(1, -1)
    P['7:arg1_1'] = state['blocks.1.mlp.fc2.weight'].to(device, torch.bfloat16).t().contiguous()
    P['7:arg2_1'] = state['blocks.1.mlp.fc2.bias'].to(device, torch.bfloat16).view(1, -1)
    P['7:arg3_1'] = state['blocks.1.ls2.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['8:arg1_1'] = state['blocks.2.attn.qkv.weight'].to(device, torch.bfloat16).t().contiguous()
    P['8:arg2_1'] = state['blocks.2.attn.qkv.bias'].to(device, torch.bfloat16).view(1, -1)
    P['9:arg1_1'] = state['blocks.2.attn.proj.weight'].to(device, torch.bfloat16).t().contiguous()
    P['9:arg2_1'] = state['blocks.2.attn.proj.bias'].to(device, torch.bfloat16).view(1, -1)
    P['9:arg3_1'] = state['blocks.2.ls1.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['10:arg1_1'] = state['blocks.2.mlp.fc1.weight'].to(device, torch.bfloat16).t().contiguous()
    P['10:arg2_1'] = state['blocks.2.mlp.fc1.bias'].to(device, torch.bfloat16).view(1, -1)
    P['11:arg1_1'] = state['blocks.2.mlp.fc2.weight'].to(device, torch.bfloat16).t().contiguous()
    P['11:arg2_1'] = state['blocks.2.mlp.fc2.bias'].to(device, torch.bfloat16).view(1, -1)
    P['11:arg3_1'] = state['blocks.2.ls2.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['12:arg1_1'] = state['blocks.3.attn.qkv.weight'].to(device, torch.bfloat16).t().contiguous()
    P['12:arg2_1'] = state['blocks.3.attn.qkv.bias'].to(device, torch.bfloat16).view(1, -1)
    P['13:arg1_1'] = state['blocks.3.attn.proj.weight'].to(device, torch.bfloat16).t().contiguous()
    P['13:arg2_1'] = state['blocks.3.attn.proj.bias'].to(device, torch.bfloat16).view(1, -1)
    P['13:arg3_1'] = state['blocks.3.ls1.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['14:arg1_1'] = state['blocks.3.mlp.fc1.weight'].to(device, torch.bfloat16).t().contiguous()
    P['14:arg2_1'] = state['blocks.3.mlp.fc1.bias'].to(device, torch.bfloat16).view(1, -1)
    P['15:arg1_1'] = state['blocks.3.mlp.fc2.weight'].to(device, torch.bfloat16).t().contiguous()
    P['15:arg2_1'] = state['blocks.3.mlp.fc2.bias'].to(device, torch.bfloat16).view(1, -1)
    P['15:arg3_1'] = state['blocks.3.ls2.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['16:arg1_1'] = state['blocks.4.attn.qkv.weight'].to(device, torch.bfloat16).t().contiguous()
    P['16:arg2_1'] = state['blocks.4.attn.qkv.bias'].to(device, torch.bfloat16).view(1, -1)
    P['17:arg1_1'] = state['blocks.4.attn.proj.weight'].to(device, torch.bfloat16).t().contiguous()
    P['17:arg2_1'] = state['blocks.4.attn.proj.bias'].to(device, torch.bfloat16).view(1, -1)
    P['17:arg3_1'] = state['blocks.4.ls1.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['18:arg1_1'] = state['blocks.4.mlp.fc1.weight'].to(device, torch.bfloat16).t().contiguous()
    P['18:arg2_1'] = state['blocks.4.mlp.fc1.bias'].to(device, torch.bfloat16).view(1, -1)
    P['19:arg1_1'] = state['blocks.4.mlp.fc2.weight'].to(device, torch.bfloat16).t().contiguous()
    P['19:arg2_1'] = state['blocks.4.mlp.fc2.bias'].to(device, torch.bfloat16).view(1, -1)
    P['19:arg3_1'] = state['blocks.4.ls2.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['20:arg1_1'] = state['blocks.5.attn.qkv.weight'].to(device, torch.bfloat16).t().contiguous()
    P['20:arg2_1'] = state['blocks.5.attn.qkv.bias'].to(device, torch.bfloat16).view(1, -1)
    P['21:arg1_1'] = state['blocks.5.attn.proj.weight'].to(device, torch.bfloat16).t().contiguous()
    P['21:arg2_1'] = state['blocks.5.attn.proj.bias'].to(device, torch.bfloat16).view(1, -1)
    P['21:arg3_1'] = state['blocks.5.ls1.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['22:arg1_1'] = state['blocks.5.mlp.fc1.weight'].to(device, torch.bfloat16).t().contiguous()
    P['22:arg2_1'] = state['blocks.5.mlp.fc1.bias'].to(device, torch.bfloat16).view(1, -1)
    P['23:arg1_1'] = state['blocks.5.mlp.fc2.weight'].to(device, torch.bfloat16).t().contiguous()
    P['23:arg2_1'] = state['blocks.5.mlp.fc2.bias'].to(device, torch.bfloat16).view(1, -1)
    P['23:arg3_1'] = state['blocks.5.ls2.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['24:arg1_1'] = state['blocks.6.attn.qkv.weight'].to(device, torch.bfloat16).t().contiguous()
    P['24:arg2_1'] = state['blocks.6.attn.qkv.bias'].to(device, torch.bfloat16).view(1, -1)
    P['25:arg1_1'] = state['blocks.6.attn.proj.weight'].to(device, torch.bfloat16).t().contiguous()
    P['25:arg2_1'] = state['blocks.6.attn.proj.bias'].to(device, torch.bfloat16).view(1, -1)
    P['25:arg3_1'] = state['blocks.6.ls1.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['26:arg1_1'] = state['blocks.6.mlp.fc1.weight'].to(device, torch.bfloat16).t().contiguous()
    P['26:arg2_1'] = state['blocks.6.mlp.fc1.bias'].to(device, torch.bfloat16).view(1, -1)
    P['27:arg1_1'] = state['blocks.6.mlp.fc2.weight'].to(device, torch.bfloat16).t().contiguous()
    P['27:arg2_1'] = state['blocks.6.mlp.fc2.bias'].to(device, torch.bfloat16).view(1, -1)
    P['27:arg3_1'] = state['blocks.6.ls2.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['28:arg1_1'] = state['blocks.7.attn.qkv.weight'].to(device, torch.bfloat16).t().contiguous()
    P['28:arg2_1'] = state['blocks.7.attn.qkv.bias'].to(device, torch.bfloat16).view(1, -1)
    P['29:arg1_1'] = state['blocks.7.attn.proj.weight'].to(device, torch.bfloat16).t().contiguous()
    P['29:arg2_1'] = state['blocks.7.attn.proj.bias'].to(device, torch.bfloat16).view(1, -1)
    P['29:arg3_1'] = state['blocks.7.ls1.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['30:arg1_1'] = state['blocks.7.mlp.fc1.weight'].to(device, torch.bfloat16).t().contiguous()
    P['30:arg2_1'] = state['blocks.7.mlp.fc1.bias'].to(device, torch.bfloat16).view(1, -1)
    P['31:arg1_1'] = state['blocks.7.mlp.fc2.weight'].to(device, torch.bfloat16).t().contiguous()
    P['31:arg2_1'] = state['blocks.7.mlp.fc2.bias'].to(device, torch.bfloat16).view(1, -1)
    P['31:arg3_1'] = state['blocks.7.ls2.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['32:arg1_1'] = state['blocks.8.attn.qkv.weight'].to(device, torch.bfloat16).t().contiguous()
    P['32:arg2_1'] = state['blocks.8.attn.qkv.bias'].to(device, torch.bfloat16).view(1, -1)
    P['33:arg1_1'] = state['blocks.8.attn.proj.weight'].to(device, torch.bfloat16).t().contiguous()
    P['33:arg2_1'] = state['blocks.8.attn.proj.bias'].to(device, torch.bfloat16).view(1, -1)
    P['33:arg3_1'] = state['blocks.8.ls1.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['34:arg1_1'] = state['blocks.8.mlp.fc1.weight'].to(device, torch.bfloat16).t().contiguous()
    P['34:arg2_1'] = state['blocks.8.mlp.fc1.bias'].to(device, torch.bfloat16).view(1, -1)
    P['35:arg1_1'] = state['blocks.8.mlp.fc2.weight'].to(device, torch.bfloat16).t().contiguous()
    P['35:arg2_1'] = state['blocks.8.mlp.fc2.bias'].to(device, torch.bfloat16).view(1, -1)
    P['35:arg3_1'] = state['blocks.8.ls2.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['36:arg1_1'] = state['blocks.9.attn.qkv.weight'].to(device, torch.bfloat16).t().contiguous()
    P['36:arg2_1'] = state['blocks.9.attn.qkv.bias'].to(device, torch.bfloat16).view(1, -1)
    P['37:arg1_1'] = state['blocks.9.attn.proj.weight'].to(device, torch.bfloat16).t().contiguous()
    P['37:arg2_1'] = state['blocks.9.attn.proj.bias'].to(device, torch.bfloat16).view(1, -1)
    P['37:arg3_1'] = state['blocks.9.ls1.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['38:arg1_1'] = state['blocks.9.mlp.fc1.weight'].to(device, torch.bfloat16).t().contiguous()
    P['38:arg2_1'] = state['blocks.9.mlp.fc1.bias'].to(device, torch.bfloat16).view(1, -1)
    P['39:arg1_1'] = state['blocks.9.mlp.fc2.weight'].to(device, torch.bfloat16).t().contiguous()
    P['39:arg2_1'] = state['blocks.9.mlp.fc2.bias'].to(device, torch.bfloat16).view(1, -1)
    P['39:arg3_1'] = state['blocks.9.ls2.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['40:arg1_1'] = state['blocks.10.attn.qkv.weight'].to(device, torch.bfloat16).t().contiguous()
    P['40:arg2_1'] = state['blocks.10.attn.qkv.bias'].to(device, torch.bfloat16).view(1, -1)
    P['41:arg1_1'] = state['blocks.10.attn.proj.weight'].to(device, torch.bfloat16).t().contiguous()
    P['41:arg2_1'] = state['blocks.10.attn.proj.bias'].to(device, torch.bfloat16).view(1, -1)
    P['41:arg3_1'] = state['blocks.10.ls1.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['42:arg1_1'] = state['blocks.10.mlp.fc1.weight'].to(device, torch.bfloat16).t().contiguous()
    P['42:arg2_1'] = state['blocks.10.mlp.fc1.bias'].to(device, torch.bfloat16).view(1, -1)
    P['43:arg1_1'] = state['blocks.10.mlp.fc2.weight'].to(device, torch.bfloat16).t().contiguous()
    P['43:arg2_1'] = state['blocks.10.mlp.fc2.bias'].to(device, torch.bfloat16).view(1, -1)
    P['43:arg3_1'] = state['blocks.10.ls2.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['44:arg1_1'] = state['blocks.11.attn.qkv.weight'].to(device, torch.bfloat16).t().contiguous()
    P['44:arg2_1'] = state['blocks.11.attn.qkv.bias'].to(device, torch.bfloat16).view(1, -1)
    P['45:arg1_1'] = state['blocks.11.attn.proj.weight'].to(device, torch.bfloat16).t().contiguous()
    P['45:arg2_1'] = state['blocks.11.attn.proj.bias'].to(device, torch.bfloat16).view(1, -1)
    P['45:arg3_1'] = state['blocks.11.ls1.gamma'].to(device, torch.bfloat16).view(1, -1)
    P['46:arg1_1'] = state['blocks.11.mlp.fc1.weight'].to(device, torch.bfloat16).t().contiguous()
    P['46:arg2_1'] = state['blocks.11.mlp.fc1.bias'].to(device, torch.bfloat16).view(1, -1)
    P['47:arg1_1'] = state['blocks.11.mlp.fc2.weight'].to(device, torch.bfloat16).t().contiguous()
    P['47:arg2_1'] = state['blocks.11.mlp.fc2.bias'].to(device, torch.bfloat16).view(1, -1)
    P['47:arg3_1'] = state['blocks.11.ls2.gamma'].to(device, torch.bfloat16).view(1, -1)
    return lambda x: forward(P, x)

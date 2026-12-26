"""Closure Codec Algebra (CCA2): shared IR_for_lower, AIR/SASS/CPU JIT, NumPy, PyTorch, bridge & eps-ZTC."""
from .ir_for_lower import Access, Block, Builder, Inst, Kernel, Op, Param, Scalar, cca_kernels
from .lower_air import emit_air_bitcode, emit_metallib
from .lower_cpu import compile_cpu_jit, lower_llvm_ir
from .lower_sass import lower_sass
from . import backend_numpy, backend_torch, epsilon_ztc_pass, loader, namespace, refinement_bridge

__all__ = [
    "Access", "Block", "Builder", "Inst", "Kernel", "Op", "Param", "Scalar", "cca_kernels",
    "emit_air_bitcode", "emit_metallib", "compile_cpu_jit", "lower_llvm_ir", "lower_sass",
    "backend_numpy", "backend_torch", "epsilon_ztc_pass", "loader", "namespace", "refinement_bridge",
]

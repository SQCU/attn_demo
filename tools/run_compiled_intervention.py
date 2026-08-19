"""Run the sparse trainer with whole-forward compilation after eager warmup.

Experiment runner for the "whole issued-forward compilation" intervention.
Two things stop `nn.Module.compile` from working on the sparse SIT model
today, and both live in the sibling libraries; this runner installs the
minimal Python-level shims so the compiler can be measured before those
fixes are upstreamed:

1. ``dc_attention::hsand_dequantize_grouped_*_out`` are registered as
   out-variant custom ops returning their alias (``Tensor(a!) output ->
   Tensor(a!)``), which inductor's functionalization rejects.  The shim
   re-exposes each as a mutating custom op that returns nothing
   (``mutates_args=("output",)``), which inductor auto-functionalizes.
2. Lazy binds inside the forward (``load_hsand_tensor_dispatcher`` reading
   the native artifact index, ``bind_selfopt_cuda_extension`` under an RLock)
   graph-break dynamo.  The shim makes both idempotent through plain
   module-global guards.

Compilation is deferred until ``--warmup-calls`` eager forwards have run so
one-time preflights (workspace reservation, weight packing) happen outside
the traced region.  Everything here is experiment scaffolding; the durable
fixes belong in dc_attention / de_fault_transformer.
"""

from __future__ import annotations

from argparse import ArgumentParser
import functools
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def install_functional_hsand_ops() -> None:
    import dc_attention.hsand_nvfp4_sm120 as hsand

    hsand.load_hsand_tensor_dispatcher()

    @torch.library.custom_op(
        "attn_demo_shim::hsand_dequantize_grouped_activation_out",
        mutates_args=("output",),
    )
    def activation_out(
        packed: torch.Tensor,
        scales: torch.Tensor,
        amax: torch.Tensor,
        terminal_offsets: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        torch.ops.dc_attention.hsand_dequantize_grouped_activation_out(
            packed, scales, amax, terminal_offsets, output
        )

    @activation_out.register_fake
    def _(packed, scales, amax, terminal_offsets, output) -> None:
        return None

    @torch.library.custom_op(
        "attn_demo_shim::hsand_dequantize_grouped_weight_out",
        mutates_args=("output",),
    )
    def weight_out(
        packed: torch.Tensor,
        scales: torch.Tensor,
        amax: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        torch.ops.dc_attention.hsand_dequantize_grouped_weight_out(
            packed, scales, amax, output
        )

    @weight_out.register_fake
    def _(packed, scales, amax, output) -> None:
        return None

    def dequantize_activation(activation_packed, activation_scales, activation_amax, terminal_offsets, output):
        torch.ops.attn_demo_shim.hsand_dequantize_grouped_activation_out(
            activation_packed, activation_scales, activation_amax, terminal_offsets, output
        )
        return output

    def dequantize_weight(weight_packed, weight_interleaved_scales, weight_amax, output):
        torch.ops.attn_demo_shim.hsand_dequantize_grouped_weight_out(
            weight_packed, weight_interleaved_scales, weight_amax, output
        )
        return output

    replace_everywhere(hsand, "hsand_nvfp4_dequantize_grouped_activation_out", dequantize_activation)
    replace_everywhere(hsand, "hsand_nvfp4_dequantize_grouped_weight_out", dequantize_weight)


def install_idempotent_binds() -> None:
    import dc_attention.hsand_nvfp4_sm120 as hsand

    original_load = hsand.load_hsand_tensor_dispatcher
    state = {"loaded": False}

    @functools.wraps(original_load)
    def load_once() -> None:
        if state["loaded"]:
            return
        original_load()
        state["loaded"] = True

    replace_everywhere(hsand, "load_hsand_tensor_dispatcher", load_once)

    try:
        import de_fault_transformer.selfopt_nvfp4.selfopt_cuda_ops as selfopt
    except ImportError:
        return
    original_bind = selfopt.bind_selfopt_cuda_extension
    bound: dict[int, object] = {}

    @functools.wraps(original_bind)
    def bind_once(device_index, *, extension=None):
        if extension is None and device_index in bound:
            return bound[device_index]
        result = original_bind(device_index, extension=extension)
        bound[device_index] = result
        return result

    replace_everywhere(selfopt, "bind_selfopt_cuda_extension", bind_once)


def replace_everywhere(module, name: str, replacement) -> None:
    """Rebind a module attribute and every `from module import name` alias."""
    original = getattr(module, name)
    setattr(module, name, replacement)
    for other in list(sys.modules.values()):
        if other is None or other is module:
            continue
        if getattr(other, name, None) is original:
            setattr(other, name, replacement)


class DeferredCompile:
    """Compile a module's forward after a number of eager calls.

    Compiled calls bind the varying operands (the positional ``prepared``
    batch and the ``sparsity_operands`` keyword) into fixed-capacity carriers
    exactly as ``TensorCudaGraphCall`` does for graph replay: a leaf whose
    leading extent is smaller than its carrier is copied into a leading slice
    (tail stale, ignored by the counted ABI), so per-step data-dependent
    extents do not become new static shapes.  A leaf that exceeds its carrier
    grows the carrier (with headroom) and lets dynamo specialize once more.
    Workspaces keep their identity (the model writes into them).
    """

    BOUND_KEYWORDS = ("sparsity_operands",)

    def __init__(self, model: torch.nn.Module, *, warmup_calls: int, backend: str, dynamic: bool, fullgraph: bool, options: dict, headroom: float, dynamic_leading: bool = False) -> None:
        self.model = model
        self.warmup_calls = warmup_calls
        self.calls = 0
        self.original_forward = model.forward
        self.compiled = None
        self.arguments = {"backend": backend, "dynamic": dynamic, "fullgraph": fullgraph, "options": options}
        self.headroom = headroom
        self.dynamic_leading = dynamic_leading
        self.carriers = None
        self.growths = 0
        self.carrier_warmed = False
        self.growth_log: list[str] = []
        self.diagnose = False
        model.forward = self

    @staticmethod
    def _slab_rows(tensor: torch.Tensor) -> int:
        """Leading-extent capacity of the slab a view narrows: counted inputs
        are views of capacity-sized arenas, and binding carriers to the arena
        capacity (not the observed extent) keeps every leading extent constant
        within a capacity epoch -- data changes values, never program shape."""
        if tensor.ndim == 0 or tensor.numel() == 0:
            return int(tensor.shape[0]) if tensor.ndim else 0
        row_stride = tensor.stride(0)
        if row_stride <= 0:
            return int(tensor.shape[0])
        capacity = tensor.untyped_storage().nbytes() // tensor.element_size() // row_stride
        return max(int(capacity), int(tensor.shape[0]))

    def _carrier(self, tensor: torch.Tensor) -> torch.Tensor:
        # Zero-filled: the tail beyond the bound extent must be sane data (zero
        # is a valid index / count / value) rather than allocator garbage.
        if tensor.ndim == 0:
            return torch.zeros_like(tensor)
        leading = self._slab_rows(tensor)
        if self.headroom > 1.0 and leading > 4096:
            # Headroom only on large row-like axes: small axes (documents,
            # scales) are exact arena capacities that downstream workspace
            # contracts are allocated against.
            leading = int(math.ceil(leading * self.headroom / 256.0) * 256)
        leading = max(leading, int(tensor.shape[0]))
        carrier = torch.zeros((leading, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)
        if self.dynamic_leading:
            # Only the leading (row / document / scale) extent is symbolic; the
            # trailing extents and every Python int stay specialized, so one
            # graph serves every high-water growth of the carriers.
            torch._dynamo.maybe_mark_dynamic(carrier, 0)
        return carrier

    def _bind_tree(self, static, value, destinations, sources, path="operands"):
        """Return the bound tree: carriers for tensors, current values otherwise."""
        if isinstance(value, torch.Tensor):
            if (
                isinstance(static, torch.Tensor)
                and static.dtype == value.dtype
                and static.device == value.device
                and static.ndim == value.ndim
                and (value.ndim == 0 or (static.shape[1:] == value.shape[1:] and value.shape[0] <= static.shape[0]))
            ):
                carrier = static
            else:
                carrier = self._carrier(value)
                self.growths += 1
                self.growth_log.append(
                    f"{path}: {tuple(static.shape) if isinstance(static, torch.Tensor) else None}"
                    f"/{static.dtype if isinstance(static, torch.Tensor) else None} -> {tuple(value.shape)}/{value.dtype}"
                )
            destination = carrier if value.ndim == 0 or value.shape[0] == carrier.shape[0] else carrier.narrow(0, 0, value.shape[0])
            destinations.append(destination)
            sources.append(value)
            return carrier
        if isinstance(value, tuple):
            static_items = static if isinstance(static, tuple) and len(static) == len(value) else (None,) * len(value)
            names = value._fields if hasattr(value, "_fields") else [str(i) for i in range(len(value))]
            bound = tuple(self._bind_tree(s_, v_, destinations, sources, f"{path}.{n}") for s_, v_, n in zip(static_items, value, names))
            return type(value)(*bound) if hasattr(value, "_fields") else bound
        if isinstance(value, list):
            static_items = static if isinstance(static, list) and len(static) == len(value) else [None] * len(value)
            return [self._bind_tree(s_, v_, destinations, sources, f"{path}[{i}]") for i, (s_, v_) in enumerate(zip(static_items, value))]
        if isinstance(value, dict):
            static_items = static if isinstance(static, dict) else {}
            return {k: self._bind_tree(static_items.get(k), v_, destinations, sources, f"{path}.{k}") for k, v_ in value.items()}
        return value

    def _bind(self, args, kwargs):
        before = self.growths
        destinations: list[torch.Tensor] = []
        sources: list[torch.Tensor] = []
        static_args, static_kwargs = self.carriers if self.carriers is not None else (None, {})
        bound_args = self._bind_tree(static_args, tuple(args), destinations, sources)
        bound_kwargs = dict(kwargs)
        for key in self.BOUND_KEYWORDS:
            if key in kwargs:
                bound_kwargs[key] = self._bind_tree(static_kwargs.get(key), kwargs[key], destinations, sources)
        self.carriers = (bound_args, {key: bound_kwargs[key] for key in self.BOUND_KEYWORDS if key in bound_kwargs})
        if self.growths != before:
            print(f"[deferred compile] carriers grown ({self.growths - before} leaves) at call {self.calls}", flush=True)
            for line in self.growth_log[-min(self.growths - before, 40):]:
                print(f"[deferred compile]   {line}", flush=True)
        if destinations:
            torch._foreach_copy_(destinations, sources)
        return bound_args, bound_kwargs

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.calls <= self.warmup_calls:
            if self.diagnose:
                self._bind(args, kwargs)
            return self.original_forward(*args, **kwargs)
        growths_before = self.growths
        bound_args, bound_kwargs = self._bind(args, kwargs)
        if self.growths != growths_before or not self.carrier_warmed:
            # Every capacity epoch gets one eager pass at carrier extents
            # before its trace: proves the counted ABI under the new
            # capacity shapes and registers every shape-derived context
            # (e.g. route sampler handles) so traces only perform lookups.
            self.carrier_warmed = True
            print(f"[deferred compile] carrier-extent eager pass at call {self.calls}", flush=True)
            return self.original_forward(*bound_args, **bound_kwargs)
        if self.compiled is None:
            print(f"[deferred compile] compiling forward at call {self.calls} with {self.arguments}", flush=True)
            self.compiled = torch.compile(self.original_forward, **self.arguments)
        return self.compiled(*bound_args, **bound_kwargs)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--warmup-calls", type=int, default=2)
    parser.add_argument("--backend", default="inductor")
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--fullgraph", action="store_true")
    parser.add_argument("--cudagraphs", action="store_true", help="inductor triton.cudagraphs (reduce-overhead style)")
    parser.add_argument(
        "--static",
        action="store_true",
        help="disable automatic dynamic shapes: specialize per shape and allow many recompiles "
        "(the sparse model's capacities are monotone high-water marks, so shapes settle)",
    )
    parser.add_argument("--cache-size-limit", type=int, default=64)
    parser.add_argument(
        "--dynamic-leading",
        action="store_true",
        help="mark dim 0 of every input carrier dynamic (torch._dynamo.maybe_mark_dynamic) so carrier growth "
        "does not recompile; combine with --static so trailing extents stay specialized",
    )
    parser.add_argument("--carrier-headroom", type=float, default=1.0, help="leading-extent headroom for input carriers (rounded to 256 rows); 1.0 = exact high-water like graph capture")
    parser.add_argument("--triton-layout", default="flexible_layout", help="torch._inductor.config.triton_kernel_default_layout_constraint (empty to keep default)")
    parser.add_argument("--diagnose-carriers", action="store_true", help="bind carriers during eager warmup too and log which operand leaves change shape")
    parser.add_argument(
        "--dynamo-precompile",
        action="store_true",
        help="also serialize dynamo bytecode/guards (torch._dynamo.config.caching_precompile); "
        "guards on Python objects may not serialize on this model, so it is off by default and the "
        "artifact bundle carries the FX-graph / AOTAutograd / Triton caches only",
    )
    parser.add_argument(
        "--precompile-artifacts",
        type=Path,
        default=None,
        help="path of a torch.compiler cache-artifact bundle: loaded before the run if it exists, "
        "saved at exit (dynamo caching_precompile + FX graph / AOTAutograd / Triton caches), so a "
        "fresh process replays compiled code instead of recompiling",
    )
    parser.add_argument(
        "--legacy-shims",
        action="store_true",
        help="install the pre-upstream Python shims (functional hsand out-ops, idempotent binds); "
        "off by default now that dc_attention/de_fault_transformer carry compile-visible paths",
    )
    arguments = parser.parse_args()

    if arguments.legacy_shims:
        install_functional_hsand_ops()
        install_idempotent_binds()

    if arguments.precompile_artifacts is not None:
        torch._dynamo.config.caching_precompile = arguments.dynamo_precompile
        if arguments.precompile_artifacts.exists():
            info = torch.compiler.load_cache_artifacts(arguments.precompile_artifacts.read_bytes())
            print(f"[precompile] loaded artifacts from {arguments.precompile_artifacts}: {info}", flush=True)
        import atexit

        def _save_artifacts() -> None:
            bundle = torch.compiler.save_cache_artifacts()
            if bundle is None:
                print("[precompile] no artifacts to save", flush=True)
                return
            data, info = bundle
            arguments.precompile_artifacts.parent.mkdir(parents=True, exist_ok=True)
            arguments.precompile_artifacts.write_bytes(data)
            print(f"[precompile] saved {len(data)} bytes to {arguments.precompile_artifacts}: {info}", flush=True)

        atexit.register(_save_artifacts)
    if arguments.static:
        torch._dynamo.config.automatic_dynamic_shapes = False
    if arguments.triton_layout:
        # Inductor's default "needs_fixed_stride_order" constraint re-derives
        # user-Triton-kernel operands through as_strided over the placeholder;
        # for sliced arena operands that read past the placeholder (illegal
        # address); the flexible constraint passes operands as they are.
        torch._inductor.config.triton_kernel_default_layout_constraint = arguments.triton_layout
    torch._dynamo.config.cache_size_limit = arguments.cache_size_limit
    torch._dynamo.config.accumulated_cache_size_limit = max(
        torch._dynamo.config.accumulated_cache_size_limit, 8 * arguments.cache_size_limit
    )
    options = {
        "max_autotune": False,
        "max_autotune_gemm": False,
        "coordinate_descent_tuning": False,
        "triton.cudagraphs": bool(arguments.cudagraphs),
    }
    import src.dnn.modules.sparse_multilod_model as sparse_multilod_model

    original_build = sparse_multilod_model.ContinuousSpectralImageTokenizer.__init__

    @functools.wraps(original_build)
    def build_and_defer(self, *args, **kwargs):
        original_build(self, *args, **kwargs)
        deferred = DeferredCompile(
            self,
            warmup_calls=arguments.warmup_calls,
            backend=arguments.backend,
            dynamic=arguments.dynamic,
            fullgraph=arguments.fullgraph,
            options=options,
            headroom=arguments.carrier_headroom,
            dynamic_leading=arguments.dynamic_leading,
        )
        deferred.diagnose = arguments.diagnose_carriers

    sparse_multilod_model.ContinuousSpectralImageTokenizer.__init__ = build_and_defer

    from train_sit_sparse_multilod import train  # noqa: E402

    train(
        arguments.configuration,
        fold_index=None,
        resume_path=None,
        deployment_path=None,
        island_name=None,
    )


if __name__ == "__main__":
    main()

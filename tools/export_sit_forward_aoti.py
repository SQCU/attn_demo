"""Export the public sparse codec forward through torch.export -> AOTInductor.

The forward is the encode path (public evaluation runs the identical
operation with every B selector true) and carries the decoder projection, so
one exported program is the whole codec NFE.  This tool

* builds the codec from a configuration (optionally a checkpoint's
  ``model_state``), stages coefficient programs the way the trainer does,
  allocates the execution workspace and the policy operand arena;
* runs ``--warmup-calls`` eager forwards (arena reservation, weight packing,
  lazy binds), then exports ``model.forward`` under ``torch.no_grad`` with
  the leading extent of every prepared / operand tensor marked ``Dim.AUTO``
  and the workspace static (the model writes into it: input mutation);
* compiles the exported program with ``torch._inductor.aoti_compile_and_package``
  into a ``.pt2``, reloads it through ``aoti_load_package`` and replays
  ``--replay-batches`` fresh batches through eager and the AOT package on
  separate but identically allocated workspaces, reporting per-leaf max
  |difference| and per-call milliseconds.

The AOT package needs no dynamo, no Inductor and no Triton JIT at load time,
so it is the "load and go" flavour of the compiled forward.  Runs on the
accelerator; not part of any training path.
"""

from __future__ import annotations

from argparse import ArgumentParser
import dataclasses
import json
from pathlib import Path
import sys
import time
from typing import NamedTuple

import torch
import torch.utils._pytree as pytree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codec.sit_continuous_experiment import (  # noqa: E402
    DTYPES,
    build_codec,
    load_configuration,
)
from src.data import (  # noqa: E402
    allocate_sparse_coefficient_token_workspace,
    allocate_sparse_policy_operand_arena,
    open_sparse_multilod_autoencoding_data_module,
    stage_sparse_policy_operand_arena,
)
from src.data.analytic_sparse_haar import (  # noqa: E402
    PackedSparseHaarCoefficients,
)
from src.data.sparse_multilod import (  # noqa: E402
    SparseCoefficientTokenWorkspace,
)
from src.data.sparse_multilod_autoencoding import (  # noqa: E402
    SparseCoefficientAutoencodingBatch,
    SparseCoefficientSourceStage,
    SparseMultiLODDataModule,
    acquire_sparse_coefficient_program,
    prepare_sparse_multilod_ground_truth_batch,
    release_sparse_coefficient_program,
    retire_sparse_coefficient_program,
    sparse_metadata_token_capacity_per_document,
    stage_sparse_coefficient_program,
)


PRIMITIVE_LEAVES = (torch.Tensor, int, float, bool, str, type(None), torch.device, torch.dtype)
BLOCK_MASK_TENSORS = (
    "kv_num_blocks", "kv_indices", "full_kv_num_blocks", "full_kv_indices",
    "q_num_blocks", "q_indices", "full_q_num_blocks", "full_q_indices",
)


def _block_mask_flatten(mask):
    return [getattr(mask, name) for name in BLOCK_MASK_TENSORS], (mask.seq_lengths, mask.BLOCK_SIZE, mask.mask_mod)


def _block_mask_unflatten(children, context):
    from torch.nn.attention.flex_attention import BlockMask

    seq_lengths, block_size, mask_mod = context
    return BlockMask(seq_lengths, *children, BLOCK_SIZE=block_size, mask_mod=mask_mod)


def register_pytree_types(*trees) -> list[str]:
    """Make the input trees export-flattenable.

    NamedTuple classes are registered so their treespecs serialise; frozen
    dataclasses (DFT layouts, counted route storage) through
    ``torch.export.register_dataclass``; flex-attention ``BlockMask`` as a
    node over its block tensors; any other non-primitive leaf (e.g. the
    publication workspace's CUDA-graph handle, which the forward never
    touches) as an opaque node with no children.
    """

    from torch.nn.attention.flex_attention import BlockMask

    names: list[str] = []

    def opaque(cls) -> None:
        pytree.register_pytree_node(
            cls,
            lambda value: ([], value),
            lambda children, context: context,
            serialized_type_name=f"{cls.__module__}.{cls.__qualname__}",
            to_dumpable_context=lambda context: None,
            from_dumpable_context=lambda dumpable: None,
            flatten_with_keys_fn=lambda value: ([], value),
        )

    def visit(value) -> None:
        if isinstance(value, tuple) and hasattr(value, "_fields"):
            cls = type(value)
            if cls not in pytree.SUPPORTED_NODES:
                name = f"{cls.__module__}.{cls.__qualname__}"
                pytree._register_namedtuple(cls, serialized_type_name=name)
                names.append(name)
            for item in value:
                visit(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, PRIMITIVE_LEAVES):
            return
        elif dataclasses.is_dataclass(value):
            cls = type(value)
            if cls not in pytree.SUPPORTED_NODES:
                torch.export.register_dataclass(cls, serialized_type_name=f"{cls.__module__}.{cls.__qualname__}")
                names.append(f"dataclass:{cls.__module__}.{cls.__qualname__}")
            for field in dataclasses.fields(value):
                visit(getattr(value, field.name))
        elif isinstance(value, BlockMask):
            if BlockMask not in pytree.SUPPORTED_NODES:
                pytree.register_pytree_node(
                    BlockMask,
                    _block_mask_flatten,
                    _block_mask_unflatten,
                    serialized_type_name="torch.nn.attention.flex_attention.BlockMask",
                    to_dumpable_context=lambda context: None,
                    from_dumpable_context=lambda dumpable: None,
                    flatten_with_keys_fn=lambda mask: (
                        [(pytree.GetAttrKey(name), getattr(mask, name)) for name in BLOCK_MASK_TENSORS],
                        (mask.seq_lengths, mask.BLOCK_SIZE, mask.mask_mod),
                    ),
                )
                names.append("blockmask:torch.nn.attention.flex_attention.BlockMask")
        else:
            cls = type(value)
            if cls not in pytree.SUPPORTED_NODES:
                opaque(cls)
                names.append(f"opaque:{cls.__module__}.{cls.__qualname__}")

    for tree in trees:
        visit(tree)
    return names


def leading_dynamic_spec(tree, dim):
    """dynamic_shapes mirror of ``tree``: {0: dim} for tensors with a row axis.

    torch.export always maps NamedTuples as the builtin ``namedtuple`` node
    (the spec keeps the NamedTuple types); every other registered class maps
    onto the list of its flattened children.
    """

    if isinstance(tree, torch.Tensor):
        return {0: dim} if dim is not None and tree.ndim >= 1 else None
    if isinstance(tree, tuple):
        items = [leading_dynamic_spec(item, dim) for item in tree]
        return type(tree)(*items) if hasattr(tree, "_fields") else tuple(items)
    if isinstance(tree, list):
        return [leading_dynamic_spec(item, dim) for item in tree]
    if isinstance(tree, dict):
        return {key: leading_dynamic_spec(item, dim) for key, item in tree.items()}
    if isinstance(tree, PRIMITIVE_LEAVES):
        return None
    if type(tree) in pytree.SUPPORTED_NODES:
        children, _context = pytree.SUPPORTED_NODES[type(tree)].flatten_fn(tree)
        return [leading_dynamic_spec(child, dim) for child in children]
    return []


def tensor_leaves(tree) -> list[torch.Tensor]:
    return [leaf for leaf in pytree.tree_leaves(tree) if isinstance(leaf, torch.Tensor)]


def _tree_tensors_with_paths(tree, path=()):
    if isinstance(tree, torch.Tensor):
        yield path, tree
    elif isinstance(tree, (tuple, list)):
        for index, item in enumerate(tree):
            yield from _tree_tensors_with_paths(item, (*path, index))
    elif isinstance(tree, dict):
        for key, item in tree.items():
            yield from _tree_tensors_with_paths(item, (*path, key))
    elif type(tree) in pytree.SUPPORTED_NODES and not isinstance(tree, PRIMITIVE_LEAVES):
        children, _context = pytree.SUPPORTED_NODES[type(tree)].flatten_fn(tree)
        for index, item in enumerate(children):
            yield from _tree_tensors_with_paths(item, (*path, index))


def slab_rows(tensor: torch.Tensor) -> int:
    """Leading-extent capacity of the arena a counted view narrows."""
    if tensor.ndim == 0 or tensor.numel() == 0:
        return int(tensor.shape[0]) if tensor.ndim else 0
    row_stride = tensor.stride(0)
    if row_stride <= 0:
        return int(tensor.shape[0])
    capacity = tensor.untyped_storage().nbytes() // tensor.element_size() // row_stride
    return max(int(capacity), int(tensor.shape[0]))


class CarrierSet:
    """Capacity-extent zero-filled carriers for one operand tree.

    Every leading extent is the slab capacity, so the exported graph sees
    only capacity constants; per-batch data is copied into the carriers and
    the counted prefix governs what the kernels read.
    """

    def __init__(self, template) -> None:
        def leaf(value):
            if not isinstance(value, torch.Tensor):
                return value
            if value.ndim == 0:
                return torch.zeros_like(value)
            # Round large row-like capacities up so routine slab growth (the
            # data module's early high-water ramp) stays inside one capacity
            # epoch.  Small axes (documents, scales) are exact arena
            # capacities that downstream workspaces are allocated against --
            # inflating them trips real capacity contracts.
            rows = slab_rows(value)
            if rows > 4096:
                rows = ((rows * 5 // 4) + 1023) // 1024 * 1024
            return torch.zeros((rows, *value.shape[1:]), dtype=value.dtype, device=value.device)

        self.carriers = pytree.tree_map(leaf, template)
        self.bind(template)

    def bind(self, tree) -> None:
        destinations, sources = [], []
        carrier_leaves = dict(_tree_tensors_with_paths(self.carriers))
        for path, value in _tree_tensors_with_paths(tree):
            carrier = carrier_leaves[path]
            if value.shape[0:1] != carrier.shape[0:1] and value.ndim:
                if value.shape[0] > carrier.shape[0]:
                    raise ValueError(f"capacity epoch changed at {path}: {tuple(value.shape)} > {tuple(carrier.shape)}")
                carrier = carrier.narrow(0, 0, value.shape[0])
            destinations.append(carrier)
            sources.append(value)
        if destinations:
            torch._foreach_copy_(destinations, sources)


class DealiasedForward(torch.nn.Module):
    """Export wrapper: unique storage slabs in, views rebuilt in-graph.

    The execution workspace reaches the model as hundreds of overlapping
    views of a few arenas; AOTAutograd refuses mutation through aliased
    *inputs*, but aliasing constructed inside the graph over unique bases is
    the supported shape of the same program.
    """

    def __init__(self, model: torch.nn.Module, prepared, sparsity_operands, workspace) -> None:
        super().__init__()
        self.model = model
        trees = (prepared, sparsity_operands, workspace)
        self.template = trees
        storages: dict[tuple[str, int], int] = {}
        self.slabs: list[torch.Tensor] = []
        self.recipes = []  # (path, slab index, size, stride, storage offset)
        for path, tensor in _tree_tensors_with_paths(trees):
            key = (str(tensor.device), tensor.untyped_storage().data_ptr())
            index = storages.get(key)
            if index is None:
                index = len(self.slabs)
                storages[key] = index
                self.slabs.append(tensor)
            self.recipes.append((path, index, tuple(tensor.shape), tuple(tensor.stride()), int(tensor.storage_offset())))

    def rebuild(self, slabs):
        leaves = {path: slabs[index].as_strided(size, stride, offset) for path, index, size, stride, offset in self.recipes}

        def rebuild_tree(tree, path=()):
            if isinstance(tree, torch.Tensor):
                return leaves[path]
            if isinstance(tree, tuple):
                items = [rebuild_tree(item, (*path, index)) for index, item in enumerate(tree)]
                return type(tree)(*items) if hasattr(tree, "_fields") else tuple(items)
            if isinstance(tree, list):
                return [rebuild_tree(item, (*path, index)) for index, item in enumerate(tree)]
            if isinstance(tree, dict):
                return {key: rebuild_tree(item, (*path, key)) for key, item in tree.items()}
            if type(tree) in pytree.SUPPORTED_NODES and not isinstance(tree, PRIMITIVE_LEAVES):
                node = pytree.SUPPORTED_NODES[type(tree)]
                children, context = node.flatten_fn(tree)
                rebuilt = [rebuild_tree(item, (*path, index)) for index, item in enumerate(children)]
                return node.unflatten_fn(rebuilt, context)
            return tree

        return rebuild_tree(self.template)

    def forward(self, slabs: list[torch.Tensor]):
        prepared, sparsity_operands, workspace = self.rebuild(slabs)
        result = self.model(prepared, workspace=workspace, sparsity_operands=sparsity_operands)
        # Materialize every output as dataflow: leaves that alias input
        # slabs would otherwise come back as the *unmutated* inputs from the
        # AOT package (functionalization internalizes arena writes and the
        # signature carries no input mutations).
        return [leaf.clone() for leaf in tensor_leaves(result)]


class BatchSource(NamedTuple):
    """Stage coefficient programs like the trainer, one slot at a time."""

    data_module: SparseMultiLODDataModule
    document_count: int
    scale_capacity: int
    descriptor_width: int
    token_workspace: SparseCoefficientTokenWorkspace | None
    token_capacity: tuple[int, int, int]
    offset: int


def open_batch_source(
    data_module: SparseMultiLODDataModule,
    *,
    document_count: int,
    scale_capacity: int,
    descriptor_width: int,
) -> BatchSource:
    return BatchSource(
        data_module=data_module,
        document_count=document_count,
        scale_capacity=scale_capacity,
        descriptor_width=descriptor_width,
        token_workspace=None,
        token_capacity=(0, 0, 0),
        offset=0,
    )


def next_batch_source(
    source: BatchSource,
) -> tuple[
    BatchSource,
    SparseCoefficientSourceStage,
    PackedSparseHaarCoefficients,
    SparseCoefficientAutoencodingBatch,
]:
    module, acquired = acquire_sparse_coefficient_program(
        source.data_module, source.document_count
    )
    torch.arange(
        source.offset,
        source.offset + source.document_count,
        out=acquired.sample_ids,
    )
    module, staged = stage_sparse_coefficient_program(
        module, acquired, source.scale_capacity
    )
    module, coefficients = retire_sparse_coefficient_program(module, staged)
    rows = int(coefficients.values.shape[0])
    documents = int(coefficients.field_geometry.shape[0])
    scales = max(
        int(coefficients.ground_truth_scale_squared_sums.shape[1]),
        source.scale_capacity,
    )
    required = (rows, documents, scales)
    capacity = tuple(
        max(required_extent, present_extent)
        for required_extent, present_extent in zip(
            required, source.token_capacity
        )
    )
    workspace = source.token_workspace
    if workspace is None or capacity != source.token_capacity:
        workspace = allocate_sparse_coefficient_token_workspace(
            coefficients.values,
            row_capacity=capacity[0],
            document_capacity=capacity[1],
            scale_capacity=capacity[2],
            metadata_descriptor_width=source.descriptor_width,
        )
    prepared = prepare_sparse_multilod_ground_truth_batch(
        module, coefficients, workspace
    )
    return (
        source._replace(
            data_module=module,
            token_workspace=workspace,
            token_capacity=capacity,
            offset=source.offset + source.document_count,
        ),
        staged,
        coefficients,
        prepared,
    )


def release_batch_source(
    source: BatchSource,
    staged: SparseCoefficientSourceStage,
) -> BatchSource:
    return source._replace(
        data_module=release_sparse_coefficient_program(
            source.data_module, staged, torch.cuda.current_stream()
        )
    )


def stage_operands(arena, *, model, prepared, document_count: int, scale_capacity: int, probability: float, rng_counter: int) -> None:
    stage_sparse_policy_operand_arena(
        arena,
        document_count=document_count,
        a_estimator_probability=probability,
        b_estimator_probability=probability,
        rvq_sampling_temperature=0.0,
        rvq_prefix_dropout_probability=0.0,
        minimum_rvq_prefix_tokens=model.config.epsilon_ztc_field.rvq_stage_count,
        maximum_rvq_prefix_tokens=model.config.epsilon_ztc_field.rvq_stage_count,
        active_scale_count=scale_capacity,
        minimum_threshold_scale=prepared.rejection_minimum_threshold_scale,
        budget_minimum_scale=prepared.rejection_budget_minimum_scale,
        rng_counter=rng_counter,
        seed=0,
    )


def rebuild_from_tensor_leaves(template, tensors):
    """Rebuild the result tree, substituting tensor leaves in path order."""

    leaves = dict(zip((path for path, _ in _tree_tensors_with_paths(template)), tensors))

    def rebuild(tree, path=()):
        if isinstance(tree, torch.Tensor):
            return leaves[path]
        if isinstance(tree, tuple):
            items = [rebuild(item, (*path, index)) for index, item in enumerate(tree)]
            return type(tree)(*items) if hasattr(tree, "_fields") else tuple(items)
        if isinstance(tree, list):
            return [rebuild(item, (*path, index)) for index, item in enumerate(tree)]
        if isinstance(tree, dict):
            return {key: rebuild(item, (*path, key)) for key, item in tree.items()}
        return tree

    return rebuild(template)


def counted_compare(eager, aot, path="result", diffs=None):
    """Max |difference| per leaf, sliced to counted prefixes.

    Any NamedTuple carrying ``logical_row_count`` is a counted publication:
    its array fields are live only up to that count, and rows past it are
    dead capacity tail that no consumer reads (the discipline the whole
    program follows), so the comparison slices them off.
    """

    if diffs is None:
        diffs = []
    if isinstance(eager, tuple) and hasattr(eager, "_fields"):
        count = None
        if "logical_row_count" in eager._fields:
            count = int(eager.logical_row_count.item()) if isinstance(eager.logical_row_count, torch.Tensor) else int(eager.logical_row_count)
        for name, e_item, a_item in zip(eager._fields, eager, aot):
            if count is not None and isinstance(e_item, torch.Tensor) and e_item.ndim >= 1 and e_item.shape[0] >= count and name != "logical_row_count":
                diffs.append((f"{path}.{name}[:{count}]", max_abs_diff(e_item[:count], a_item[:count])))
            else:
                counted_compare(e_item, a_item, f"{path}.{name}", diffs)
        return diffs
    if isinstance(eager, torch.Tensor):
        diffs.append((path, max_abs_diff(eager, aot)))
        return diffs
    if isinstance(eager, (tuple, list)):
        for index, (e_item, a_item) in enumerate(zip(eager, aot)):
            counted_compare(e_item, a_item, f"{path}[{index}]", diffs)
        return diffs
    return diffs


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape:
        return float("inf")
    if a.numel() == 0:
        return 0.0
    if a.dtype.is_floating_point or b.dtype.is_floating_point:
        return float((a.float() - b.float()).abs().max().item())
    return float((a.to(torch.int64) - b.to(torch.int64)).abs().max().item())


def timed(function, *args, **kwargs) -> tuple[object, float]:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = function(*args, **kwargs)
    end.record()
    torch.cuda.synchronize()
    return result, start.elapsed_time(end)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None, help="checkpoint whose model_state to load (else random init)")
    parser.add_argument("--package", type=Path, default=ROOT / "runs" / "aoti" / "sit_forward.pt2")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--warmup-calls", type=int, default=3)
    parser.add_argument("--replay-batches", type=int, default=8)
    parser.add_argument("--row-headroom", type=float, default=2.0, help="workspace row capacity relative to the first batch")
    parser.add_argument("--estimator-probability", type=float, default=1.0, help="A/B estimator probability (1.0 = public codec)")
    parser.add_argument("--strict", action="store_true", help="dynamo (strict) export; default non-strict")
    parser.add_argument("--static", action="store_true", help="no dynamic leading extents (specialize on the export batch)")
    parser.add_argument("--load-only", action="store_true", help="skip export; load --package and replay")
    parser.add_argument("--triton-layout", default="flexible_layout")
    arguments = parser.parse_args()

    torch._inductor.config.triton_kernel_default_layout_constraint = arguments.triton_layout
    configuration = load_configuration(arguments.configuration)
    model_values = configuration["model"]
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    dtype = DTYPES[str(model_values["dtype"])]
    model = build_codec(model_values, device=device, dtype=dtype).to(device).eval()
    if arguments.checkpoint is not None:
        envelope = torch.load(arguments.checkpoint, map_location="cpu", weights_only=False)
        if envelope["format"] != "sit_sparse_multilod_training_v8_channel_lanes":
            raise ValueError(
                "checkpoint predates mandatory runtime channel lanes"
            )
        model.load_state_dict(envelope["model_state"], strict=True)
    training = configuration["training"]
    document_count = int(training["physical_microbatch"])
    data_module = open_sparse_multilod_autoencoding_data_module(
        model_configuration=model_values,
        data_configuration=configuration["data"],
        device=device,
        policy_document_capacity=document_count,
    )
    scale_capacity = int(training["resolution_curriculum"]["initial_completed_scale_count"])
    descriptor_width = int(model_values["metadata_rvq"]["descriptor_width"])
    source = open_batch_source(
        data_module,
        document_count=document_count,
        scale_capacity=scale_capacity,
        descriptor_width=descriptor_width,
    )

    source, staged, coefficients, prepared = next_batch_source(source)
    row_capacity = int(coefficients.values.shape[0] * arguments.row_headroom)
    document_capacity = int(coefficients.field_geometry.shape[0])
    scales = max(int(coefficients.ground_truth_scale_squared_sums.shape[1]), scale_capacity)
    workspaces = {
        name: model.allocate_execution_workspace(
            coefficients.values,
            row_capacity=row_capacity,
            document_capacity=document_capacity,
            scale_capacity=scales,
            metadata_token_capacity_per_document=(
                sparse_metadata_token_capacity_per_document(
                    data_module,
                    model.encoder.maximum_single_row_metadata_token_count
                )
            ),
            channel_lane_capacity=model.channel_lane_capacity_for_reference(
                coefficients.values,
                row_capacity,
            ),
        )
        for name in ("eager", "aot")
    }
    arena = allocate_sparse_policy_operand_arena(
        coefficients.values.device, document_capacity=document_capacity
    )
    stage_operands(arena, model=model, prepared=prepared, document_count=document_capacity, scale_capacity=scale_capacity, probability=arguments.estimator_probability, rng_counter=0)
    operands = arena.operands
    registered = register_pytree_types(prepared, operands, workspaces["eager"])
    print(f"[export] registered {len(registered)} pytree node types: {registered}", flush=True)

    report = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(device),
        "document_count": document_count,
        "row_capacity": row_capacity,
        "strict": bool(arguments.strict),
        "static": bool(arguments.static),
        "package": str(arguments.package),
    }
    with torch.no_grad():
        for call in range(arguments.warmup_calls):
            # Both workspaces take every warmup call with identically staged
            # operands, so their arena and RNG state stay in lockstep and
            # the replay parity comparison is meaningful.
            for name in ("eager", "aot"):
                stage_operands(arena, model=model, prepared=prepared, document_count=document_capacity, scale_capacity=scale_capacity, probability=arguments.estimator_probability, rng_counter=1000 + call)
                _, milliseconds = timed(model, prepared, workspace=workspaces[name], sparsity_operands=arena.operands)
            print(f"[export] warmup {call}: {milliseconds:.1f} ms", flush=True)
            operands = arena.operands
        # Capacity carriers: every input leading extent becomes the slab
        # capacity, so the exported graph is fully static within a capacity
        # epoch.  Two carrier sets so eager and AOT replays cannot alias.
        stage_operands(arena, model=model, prepared=prepared, document_count=document_capacity, scale_capacity=scale_capacity, probability=arguments.estimator_probability, rng_counter=2000)
        result_template = model(prepared, workspace=workspaces["eager"], sparsity_operands=arena.operands)
        operands = arena.operands
        carrier_sets = {name: CarrierSet((prepared, operands)) for name in ("eager", "aot")}
        wrappers = {
            name: DealiasedForward(model, *carrier_sets[name].carriers, workspaces[name])
            for name in ("eager", "aot")
        }
        report["slabs"] = len(wrappers["aot"].slabs)
        report["view_leaves"] = len(wrappers["aot"].recipes)
        print(f"[export] de-aliased {report['view_leaves']} tensor views onto {report['slabs']} unique slabs", flush=True)
        # One eager pass through each wrapper proves the rebuilt trees are the program.
        for name in ("eager", "aot"):
            _, milliseconds = timed(wrappers[name], wrappers[name].slabs)
            print(f"[export] wrapper[{name}] eager pass: {milliseconds:.1f} ms", flush=True)
        wrapper = wrappers["aot"]
        if not arguments.load_only:
            started = time.perf_counter()
            exported = torch.export.export(
                wrapper,
                (wrapper.slabs,),
                strict=arguments.strict,
            )
            export_seconds = time.perf_counter() - started
            graph = exported.graph_module.graph
            report["export_seconds"] = export_seconds
            report["graph_nodes"] = len(graph.nodes)
            report["mutated_inputs"] = len(exported.graph_signature.user_inputs_to_mutate)
            report["input_symbols"] = sorted({str(s) for s in exported.range_constraints})
            print(f"[export] exported in {export_seconds:.1f} s: {len(graph.nodes)} nodes, {report['mutated_inputs']} mutated inputs, symbols {report['input_symbols']}", flush=True)
            arguments.package.parent.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            torch._inductor.aoti_compile_and_package(
                exported,
                package_path=str(arguments.package),
                inductor_configs={
                    "triton_kernel_default_layout_constraint": arguments.triton_layout,
                    "max_autotune": False,
                },
            )
            report["aoti_seconds"] = time.perf_counter() - started
            report["package_bytes"] = arguments.package.stat().st_size
            print(f"[export] AOTInductor package {arguments.package} ({report['package_bytes']} bytes) in {report['aoti_seconds']:.1f} s", flush=True)
        started = time.perf_counter()
        loaded = torch._inductor.aoti_load_package(str(arguments.package))
        report["load_seconds"] = time.perf_counter() - started
        print(f"[export] loaded package in {report['load_seconds']:.2f} s", flush=True)

        replays = []
        for index in range(arguments.replay_batches):
            if index > 0:
                source = release_batch_source(source, staged)
                source, staged, coefficients, prepared = next_batch_source(
                    source
                )
            rows = int(coefficients.values.shape[0])
            # Same operand rng state for both replays: the sampler mutates it, so re-stage before each.
            stage_operands(arena, model=model, prepared=prepared, document_count=document_capacity, scale_capacity=scale_capacity, probability=arguments.estimator_probability, rng_counter=index)
            carrier_sets["eager"].bind((prepared, arena.operands))
            eager_out, eager_ms = timed(wrappers["eager"], wrappers["eager"].slabs)
            if index == 0:
                # Determinism control: the same eager wrapper twice on the
                # same staged operands bounds the intrinsic nondeterminism
                # (atomics ordering) so AOT diffs can be judged against it.
                stage_operands(arena, model=model, prepared=prepared, document_count=document_capacity, scale_capacity=scale_capacity, probability=arguments.estimator_probability, rng_counter=index)
                carrier_sets["eager"].bind((prepared, arena.operands))
                eager_repeat, _ = timed(wrappers["eager"], wrappers["eager"].slabs)
                control = counted_compare(
                    rebuild_from_tensor_leaves(result_template, eager_out),
                    rebuild_from_tensor_leaves(result_template, eager_repeat),
                )
                control_worst = max((d for _, d in control), default=0.0)
                print(f"[replay 0 control] eager-vs-eager counted max|d|={control_worst:.3g} ({sum(1 for _, d in control if d > 0)}/{len(control)} live leaves differ)", flush=True)
                for name, d in sorted(control, key=lambda item: -item[1])[:5]:
                    if d > 0:
                        print(f"    control {name}: |d|={d:.3g}", flush=True)
                report["eager_control_max_abs_diff"] = control_worst
            stage_operands(arena, model=model, prepared=prepared, document_count=document_capacity, scale_capacity=scale_capacity, probability=arguments.estimator_probability, rng_counter=index)
            carrier_sets["aot"].bind((prepared, arena.operands))
            aot_out, aot_ms = timed(loaded, wrappers["aot"].slabs)
            named = counted_compare(
                rebuild_from_tensor_leaves(result_template, eager_out),
                rebuild_from_tensor_leaves(result_template, aot_out),
            )
            worst = max((d for _, d in named), default=0.0)
            mismatched = sum(1 for _, d in named if d > 0)
            for name, d in sorted(named, key=lambda item: -item[1])[:8]:
                if d > 0:
                    print(f"    {name}: |d|={d:.3g}", flush=True)
            replays.append({"batch": index, "rows": rows, "eager_ms": eager_ms, "aot_ms": aot_ms, "max_abs_diff": worst, "mismatched_leaves": mismatched, "leaves": len(named), "named": [(n, d) for n, d in named if d > 0][:40]})
            print(f"[replay {index}] rows={rows} eager {eager_ms:.1f} ms  aot {aot_ms:.1f} ms  counted max|d|={worst:.3g} ({mismatched}/{len(named)} live leaves differ)", flush=True)
        report["replays"] = replays
    if arguments.report is not None:
        arguments.report.parent.mkdir(parents=True, exist_ok=True)
        arguments.report.write_text(json.dumps(report, indent=1) + "\n")
        print(f"wrote {arguments.report}", flush=True)


if __name__ == "__main__":
    main()

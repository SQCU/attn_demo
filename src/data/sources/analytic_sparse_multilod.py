"""One ownership-safe tensor source for mixed open-depth image fields."""

from collections.abc import Mapping
from functools import partial
import math
from types import SimpleNamespace

import torch

from src.data.analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedSparseHaarWorkspace,
    PackedSparseHaarCoefficients,
    empty_source_metadata_program,
)
from src.data.analytic_sparse_source_transaction import (
    acquire_analytic_sparse_batch,
    allocate_analytic_sparse_workspace,
    bind_analytic_sparse_arena,
    install_analytic_sparse_arena,
    release_analytic_sparse_batch,
    retire_analytic_sparse_batch,
    stage_analytic_sparse_batch,
)
from src.data.analytic_field_triton import (
    analytic_dragon_field_node_moments,
    analytic_text_checkerboard_background_node_moments,
    analytic_text_dragon_background_node_moments,
    analytic_text_solid_background_node_moments,
)
from src.data.analytic_source_operands_triton import (
    finalize_mixed_source_operands,
)
from src.data.configuration import load_data_source_configuration
from src.data.dragon_field_artifact import load_dragon_field_artifact
from src.data.image_serialization import ImageCoefficientSerialization
from src.data.image_pattern_synthesis import (
    ImagePatternScene,
    ImagePatternShaderBinding,
    ImagePatternSynthesisContinuation,
    compose_image_pattern_shader,
    author_image_pattern_scene,
)
from src.data.source_sampling_aot import (
    assign_source_identities_out,
    draw_open_dyadic_geometry_by_kind_out,
    load_source_sampling_artifact,
)
from src.data.source_epsilon_sampling_triton import (
    fill_source_epsilon_schedule,
)
from src.data.analytic_sparse_haar_triton import (
    AnalyticSparseHaarTransformOperands,
)
from src.data.sparse_renderers import (
    checkerboard_binding,
    dragon_binding,
    lower_text_scene_artifact,
    solid_binding,
    text_binding,
)
from src.data.sparse_renderers.text_layout_workspace import (
    allocate_text_layout_workspace,
    text_layout_workspace_operands,
)
from src.data.text_scene_artifact import empty_text_scene_artifact
from src.data.tinystories_sparse_page_program import (
    PackedTinyStoriesSparsePages,
    TinyStoriesSparsePageSource,
    open_tinystories_sparse_page_source,
)
from src.data.triton_function_composition import (
    compose_analytic_moment_functionals,
)
from src.data.sparse_coefficient_rejection_kernels import (
    RejectionFamilyConfiguration,
    allocate_sampled_epsilon_publication_arena,
    draw_rejection_operands,
)
from src.data.ztc_budget_sampling import (
    LogUniformTotalCount,
    LogUniformTotalCountOperands,
)
from src.data.ztc_rejection import LOG_UNIFORM_COUNT_BUDGET
from quack.sparse_tree_document_budget import (
    sample_sparse_tree_document_budgets_out,
)


DRAGON_KIND = 1
TEXT_KIND = 2
KIND_COUNT = 3
KIND_DESCRIPTOR_WIDTH = 16
ASPECT_MODES = {"constant_long_side": 0, "constant_budget": 1}
DRAGON_PARAMETER_WIDTH = 27
PROVENANCE_WIDTH = DRAGON_PARAMETER_WIDTH * 4


_SourceSlot = SimpleNamespace


class StagedAnalyticSparseBatch:
    """One borrowed source slot from identity fill through consumer release."""

    def __init__(
        self,
        *,
        slot_index: int,
        sample_ids: torch.Tensor,
        document_count: int,
    ) -> None:
        self.slot_index = slot_index
        self.sample_ids = sample_ids
        self.document_count = document_count
        self.maximum_scale_count = 0
        self.pattern_scene: ImagePatternScene | None = None
        self.pattern_continuation: ImagePatternSynthesisContinuation | None = None
        self.haar_operands: AnalyticSparseHaarTransformOperands | None = None
        self.coefficients: PackedSparseHaarCoefficients | None = None
        self.coefficient_workspace: PackedSparseHaarWorkspace | None = None
        self.coefficient_document_count = 0
        self.coefficient_scale_count = 0
        self.pages: PackedTinyStoriesSparsePages | None = None
        self.reusing_slot = False


AnalyticSparseMultiLODSource = SimpleNamespace


def statistics(
    source: AnalyticSparseMultiLODSource,
    coefficients: PackedSparseHaarCoefficients,
    document_row_counts: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Reduce source-template occupancy without inspecting image space."""

    template = coefficients.source_artifact_ids.bitwise_and(3)
    text = coefficients.source_kind_ids.eq(TEXT_KIND)
    styles = torch.arange(3, dtype=torch.int64, device=template.device)
    membership = text[:, None] & template[:, None].eq(styles[None, :])
    counts = membership.sum(0)
    row_sums = (
        membership.to(document_row_counts.dtype)
        * document_row_counts[:, None]
    ).sum(0)
    return {
        "text_background_document_counts": counts,
        "text_background_mean_sparse_rows": (
            row_sums / counts.clamp_min(1).to(row_sums.dtype)
        ),
    }


def _mapping(values: object) -> Mapping[str, object]:
    return values if isinstance(values, Mapping) else vars(values)


def _coefficient_function_schedule(
    *,
    has_dragon: bool,
    text_background_styles: tuple[str, ...],
    device: torch.device,
) -> tuple[
    object,
    int,
    torch.Tensor,
    torch.Tensor,
]:
    """Compile renderer configuration into functions and segment lookups."""

    functionals = []
    kind_schedule = torch.full((KIND_COUNT, 3), -1, dtype=torch.int64)
    artifact_schedule = torch.full((4,), -1, dtype=torch.int64)
    if has_dragon:
        slot = len(functionals)
        functionals.append(analytic_dragon_field_node_moments)
        kind_schedule[DRAGON_KIND] = torch.tensor((0, slot, 0))
    if text_background_styles:
        kind_schedule[TEXT_KIND] = torch.tensor((1, 0, 3))
        definitions = {
            "solid": (0, analytic_text_solid_background_node_moments),
            "checkerboard": (
                1,
                analytic_text_checkerboard_background_node_moments,
            ),
            "dragon_sdf": (
                2,
                analytic_text_dragon_background_node_moments,
            ),
        }
        for name in text_background_styles:
            artifact, functional = definitions[name]
            slot = len(functionals)
            functionals.append(functional)
            artifact_schedule[artifact] = slot
    return (
        compose_analytic_moment_functionals(tuple(functionals)),
        len(functionals),
        kind_schedule.to(device, non_blocking=True),
        artifact_schedule.to(device, non_blocking=True),
    )


def _kind_values(
    values: Mapping[str, object],
) -> tuple[
    Mapping[str, object] | None,
    Mapping[str, object] | None,
    tuple[int, ...],
    tuple[int, ...],
    int,
    bool,
]:
    modality = str(values["modality"])
    if modality != "mixture":
        if modality == "dragon_sdf":
            kind = DRAGON_KIND
        elif modality == "tinystories_glyph_fields":
            kind = TEXT_KIND
        else:
            raise ValueError(f"unsupported analytic source kind: {modality}")
        return (
            values if kind == DRAGON_KIND else None,
            values if kind == TEXT_KIND else None,
            (kind,),
            (1,),
            0,
            False,
        )
    dragon = None
    text = None
    kinds = []
    weights = []
    for member in values["members"]:
        member_values = _mapping(member)
        configured = _mapping(
            load_data_source_configuration(
                str(member_values["configuration"])
            )["config"]
        )
        name = str(member_values["name"])
        if name == "dragon_sdf":
            dragon = configured
            kinds.append(DRAGON_KIND)
        elif name == "tinystories_glyph_fields":
            text = configured
            kinds.append(TEXT_KIND)
        else:
            raise ValueError(f"unsupported analytic source kind: {name}")
        weights.append(int(member_values["weight"]))
    return (
        dragon,
        text,
        tuple(kinds),
        tuple(weights),
        int(values["assignment_seed"]),
        True,
    )


def _empty_field_artifact(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    floats = torch.empty(0, dtype=torch.float32, device=device)
    integers = torch.empty(0, dtype=torch.int64, device=device)
    descriptor = torch.zeros(
        KIND_COUNT, KIND_DESCRIPTOR_WIDTH, dtype=torch.int64, device=device
    )
    return floats, integers, descriptor


def _empty_slot(
    source: AnalyticSparseMultiLODSource,
    document_capacity: int | None = None,
) -> _SourceSlot:
    host_i64 = dict(dtype=torch.int64, device="cpu", pin_memory=True)
    device = source.device
    documents = (
        source.initial_document_capacity
        if document_capacity is None
        else document_capacity
    )
    workspace = allocate_analytic_sparse_workspace(
        source,
        row_capacity=source.initial_row_capacity,
        work_capacity=source.initial_work_capacity,
        text_tile_capacity=max(source.initial_work_capacity // 256, 1),
        text_point_capacity=max(
            source.initial_row_capacity * source.initial_scale_capacity,
            1,
        ),
        document_capacity=documents,
        scale_capacity=source.initial_scale_capacity,
    )
    device_parameters = torch.empty(
        documents, DRAGON_PARAMETER_WIDTH, dtype=torch.float32, device=device
    )
    rejection_float_operands = torch.empty(
        3, documents, dtype=torch.float32, device=device
    )
    rejection_integer_operands = torch.empty(
        2, documents, dtype=torch.int64, device=device
    )
    return _SourceSlot(
        sample_ids=torch.empty(documents, **host_i64),
        kind_ids=torch.empty(documents, **host_i64),
        local_ids=torch.empty(documents, **host_i64),
        image_sizes=torch.empty(documents, 2, **host_i64),
        levels=torch.empty(documents, **host_i64),
        workspace=workspace,
        device_sample_ids=torch.empty(
            documents, dtype=torch.int64, device=device
        ),
        device_local_ids=torch.empty(
            documents, dtype=torch.int64, device=device
        ),
        device_kind_ids=torch.empty(documents, dtype=torch.int64, device=device),
        device_image_sizes=torch.empty(
            documents, 2, dtype=torch.int64, device=device
        ),
        device_levels=torch.empty(documents, dtype=torch.int64, device=device),
        device_parameters=device_parameters,
        device_source_bytes=torch.empty(
            source.initial_record_byte_capacity,
            dtype=torch.uint8,
            device=device,
        ),
        device_source_offsets=torch.empty(
            documents + 1, dtype=torch.int64, device=device
        ),
        device_source_family_ids=torch.empty(
            documents, dtype=torch.int64, device=device
        ),
        device_pattern_workspace=allocate_text_layout_workspace(
            source.initial_record_byte_capacity,
            documents,
            device,
        ),
        device_parameter_bytes=device_parameters.view(torch.uint8),
        device_float_offsets=(
            torch.arange(documents + 1, dtype=torch.int64, device=device)
            * DRAGON_PARAMETER_WIDTH
        ),
        device_integer_values=torch.empty(
            max(
                1,
                source.initial_page_integer_capacity
                * documents
                // source.initial_document_capacity,
            ),
            dtype=torch.int64,
            device=device,
        ),
        device_integer_offsets=torch.empty(
            documents + 1, dtype=torch.int64, device=device
        ),
        device_artifact_ids=torch.empty(
            documents, dtype=torch.int64, device=device
        ),
        device_document_producer_ids=torch.empty(
            documents, dtype=torch.int64, device=device
        ),
        device_text_identities=torch.empty(
            documents, 32, dtype=torch.uint8, device=device
        ),
        device_provenance=torch.empty(
            documents, PROVENANCE_WIDTH, dtype=torch.uint8, device=device
        ),
        device_provenance_offsets=(
            torch.arange(documents + 1, dtype=torch.int64, device=device)
            * PROVENANCE_WIDTH
        ),
        device_text_provenance_offsets=(
            torch.arange(documents + 1, dtype=torch.int64, device=device) * 32
        ),
        device_documents=torch.arange(documents, dtype=torch.int64, device=device),
        device_support_bounds=torch.empty(
            documents, 4, dtype=torch.int64, device=device
        ),
        device_relative_epsilon=torch.empty(
            documents, dtype=torch.float32, device=device
        ),
        device_analysis_relative_epsilon=torch.empty(
            documents, dtype=torch.float32, device=device
        ),
        device_log_relative_epsilon=torch.empty(
            documents, dtype=torch.float32, device=device
        ),
        device_rejection_float_operands=rejection_float_operands,
        device_rejection_integer_operands=rejection_integer_operands,
        device_rejection_w_own=rejection_float_operands[0],
        device_rejection_w_sibling_deviation=rejection_float_operands[1],
        device_rejection_w_concentration=rejection_float_operands[2],
        device_rejection_budget=rejection_integer_operands[0],
        device_rejection_tiebreak_seed=rejection_integer_operands[1],
        device_active_document_count=torch.zeros(
            1, dtype=torch.int64, device=device
        ),
        device_budget_rng_state=torch.zeros(
            2, dtype=torch.int64, device=device
        ),
        sampled=allocate_sampled_epsilon_publication_arena(
            workspace.values,
            row_capacity=workspace.row_capacity,
            scale_capacity=workspace.maximum_scale_count,
            document_capacity=documents,
        ),
        host_status=torch.empty((), dtype=torch.int32, pin_memory=True),
        host_logical_row_count=torch.empty(
            (), dtype=torch.int64, pin_memory=True
        ),
        host_required_row_capacity=torch.empty(
            (), dtype=torch.int64, pin_memory=True
        ),
        host_required_work_capacity=torch.empty(
            (), dtype=torch.int64, pin_memory=True
        ),
        host_required_text_tile_capacity=torch.empty(
            (), dtype=torch.int64, pin_memory=True
        ),
        host_required_text_point_capacity=torch.empty(
            (), dtype=torch.int64, pin_memory=True
        ),
        status_event=torch.cuda.Event(blocking=False),
        reuse_event=torch.cuda.Event(blocking=False),
        production_graph=None,
        production_graph_signature=None,
        production_graph_output=None,
        document_capacity=documents,
        integer_capacity=max(
            1,
            source.initial_page_integer_capacity
            * documents
            // source.initial_document_capacity,
        ),
        acquired=False,
    )


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
    rejection_configuration: RejectionFamilyConfiguration,
) -> AnalyticSparseMultiLODSource:
    """Open configured artifacts once and allocate two live tensor arenas."""

    values = _mapping(config)
    dragon, text, kinds, weights, assignment_seed, mixture = _kind_values(values)
    load_source_sampling_artifact()
    text_background_styles = (
        ()
        if text is None
        else tuple(str(style) for style in text["background_styles"])
    )
    dragon_background = (
        _mapping(text["dragon_background"])
        if "dragon_sdf" in text_background_styles
        else None
    )
    dragon_artifact_config = dragon if dragon is not None else dragon_background
    text_pages = (
        None if text is None else open_tinystories_sparse_page_source(text)
    )
    if dragon_artifact_config is None:
        artifact_float, artifact_integer, descriptors = (
            _empty_field_artifact(device)
        )
        dragon_sampling_seed = 0
        dragon_sheet_count = 1
    else:
        artifact = load_dragon_field_artifact(
            str(dragon_artifact_config["field_artifact_manifest"]),
            mesh_pool_size=int(dragon_artifact_config["mesh_pool_size"]),
            mesh_seed=int(dragon_artifact_config["mesh_seed"]),
            crinkle_resolution=int(dragon_artifact_config["crinkle_resolution"]),
            dtype=str(dragon_artifact_config["dtype"]),
            device=device,
        )
        artifact_float = artifact.float_values
        artifact_integer = artifact.integer_values
        descriptors = torch.zeros(
            KIND_COUNT,
            KIND_DESCRIPTOR_WIDTH,
            dtype=torch.int64,
            device=device,
        )
        descriptors[DRAGON_KIND].copy_(artifact.descriptor)
        dragon_sampling_seed = int(
            dragon["sampling_seed"]
            if dragon is not None
            else text["sampling_seed"]
        )
        dragon_sheet_count = artifact.turns.shape[0]
    reference = dragon if dragon is not None else text
    epsilon_schedule = _mapping(reference["relative_epsilon_schedule"])
    for configured in (dragon, text):
        if configured is not None and _mapping(
            configured["relative_epsilon_schedule"]
        ) != epsilon_schedule:
            raise ValueError(
                "mixed sources require one shared relative-epsilon schedule"
            )
    epsilon_anchors = tuple(float(value) for value in epsilon_schedule["anchors"])
    epsilon_minimum = float(epsilon_schedule["minimum"])
    epsilon_maximum = float(epsilon_schedule["maximum"])
    epsilon_anchor_probability = float(
        epsilon_schedule["anchor_probability"]
    )
    if not epsilon_anchors or any(value <= 0.0 for value in epsilon_anchors):
        raise ValueError("relative-epsilon anchors must be positive")
    if epsilon_minimum <= 0.0 or epsilon_maximum < epsilon_minimum:
        raise ValueError("relative-epsilon continuous bounds are invalid")
    if not 0.0 <= epsilon_anchor_probability <= 1.0:
        raise ValueError("relative-epsilon anchor probability is invalid")
    workspace_configurations = tuple(
        _mapping(configured["workspace"])
        for configured in (dragon, text)
        if configured is not None
    )
    workspace_values = {
        key: max(int(values[key]) for values in workspace_configurations)
        for key in (
            "initial_row_capacity",
            "initial_work_capacity",
            "initial_document_capacity",
            "initial_scale_capacity",
        )
    }
    budget_bounds = rejection_configuration.budget_bounds
    if budget_bounds is not None:
        document_capacity = workspace_values["initial_document_capacity"]
        maximum_budget = max(int(budget_bounds[1]), 1)
        budgeted_rows = document_capacity * maximum_budget
        budgeted_work = budgeted_rows * serialization.cells_per_brick
        row_capacity = 1 << max(budgeted_rows - 1, 0).bit_length()
        work_capacity = 1 << max(budgeted_work - 1, 0).bit_length()
        workspace_values["initial_row_capacity"] = min(
            workspace_values["initial_row_capacity"], row_capacity
        )
        workspace_values["initial_work_capacity"] = min(
            workspace_values["initial_work_capacity"], work_capacity
        )
    geometry_integer = torch.zeros(
        KIND_COUNT, 4, dtype=torch.int64, pin_memory=True
    )
    geometry_float = torch.zeros(
        KIND_COUNT, 3, dtype=torch.float64, pin_memory=True
    )
    target_coarsest_dimension = 0
    minimum_levels = 0
    for kind, configured in ((DRAGON_KIND, dragon), (TEXT_KIND, text)):
        if configured is None:
            continue
        scale = _mapping(configured["scale_depth"])
        geometry = _mapping(configured["geometry"])
        aspect_mode = str(geometry["aspect_mode"])
        if aspect_mode not in ASPECT_MODES:
            raise ValueError(
                f"unknown geometry aspect_mode {aspect_mode!r}"
            )
        geometry_integer[kind, 0] = int(configured["sampling_seed"])
        geometry_integer[kind, 1] = int(scale["target_coarsest_dimension"])
        geometry_integer[kind, 2] = int(scale["minimum_levels"])
        geometry_integer[kind, 3] = ASPECT_MODES[aspect_mode]
        geometry_float[kind, 0] = float(geometry["minimum_aspect_ratio"])
        geometry_float[kind, 1] = float(geometry["maximum_aspect_ratio"])
        geometry_float[kind, 2] = float(geometry["depth_step_probability"])
        target_coarsest_dimension = max(
            target_coarsest_dimension,
            int(scale["target_coarsest_dimension"]),
        )
        minimum_levels = max(minimum_levels, int(scale["minimum_levels"]))
    stream = torch.cuda.Stream(device=device)
    renderers = []
    text_scene_artifact = (
        empty_text_scene_artifact(device)
        if text_pages is None
        else lower_text_scene_artifact(device, text_pages)
    )
    if text_pages is not None:
        renderers.append(
            text_binding(text_scene_artifact, text_pages.sampling_seed)
        )
    renderers.append(
        dragon_binding(device, dragon_sheet_count, dragon_sampling_seed)
    )
    if text is not None:
        renderers.append(
            solid_binding(
                device,
                text["solid_background_rgb"],
                int(text["sampling_seed"]),
            )
        )
        if "checkerboard" in text_background_styles:
            renderers.append(
                checkerboard_binding(
                    device,
                    text["checkerboard_rgb"],
                    text["checkerboard_cycles"],
                    int(text["sampling_seed"]),
                )
            )
    (
        coefficient_functional,
        coefficient_producer_count,
        producer_kind_schedule,
        producer_artifact_schedule,
    ) = _coefficient_function_schedule(
        has_dragon=dragon is not None,
        text_background_styles=text_background_styles,
        device=device,
    )
    source = AnalyticSparseMultiLODSource(
        device=device,
        stream=stream,
        slots=(),
        stages=(),
        next_slot=0,
        member_kind_ids=torch.tensor(kinds, dtype=torch.int64, pin_memory=True),
        member_weights=torch.tensor(weights, dtype=torch.int64, pin_memory=True),
        geometry_integer_parameters=geometry_integer,
        geometry_float_parameters=geometry_float,
        assignment_seed=assignment_seed,
        mixture=mixture,
        has_dragon_kind=dragon is not None,
        has_dragon_artifact=dragon_artifact_config is not None,
        dragon_sampling_seed=dragon_sampling_seed,
        dragon_sheet_count=dragon_sheet_count,
        target_coarsest_dimension=target_coarsest_dimension,
        minimum_levels=minimum_levels,
        epsilon_sampling_seed=int(epsilon_schedule["sampling_seed"]),
        epsilon_anchor_probability=epsilon_anchor_probability,
        epsilon_minimum_log2=math.log2(epsilon_minimum),
        epsilon_maximum_log2=math.log2(epsilon_maximum),
        epsilon_anchors=torch.tensor(
            epsilon_anchors,
            dtype=torch.float32,
            device=device,
        ),
        rejection_family=rejection_configuration,
        budget_function=(
            LogUniformTotalCount()
            if rejection_configuration.budget_function
            == LOG_UNIFORM_COUNT_BUDGET
            else None
        ),
        budget_count_bounds=(
            None
            if rejection_configuration.budget_bounds is None
            else torch.tensor(
                rejection_configuration.budget_bounds,
                dtype=torch.int64,
                device=device,
            )
        ),
        budget_sampling_seed=torch.tensor(
            (rejection_configuration.sampling_seed,),
            dtype=torch.int64,
            device=device,
        ),
        channels=int(reference["channels"]),
        cells_per_brick=serialization.cells_per_brick,
        artifact_float_values=artifact_float,
        artifact_integer_values=artifact_integer,
        kind_artifact_descriptors=descriptors,
        pattern_shader=compose_image_pattern_shader(tuple(renderers)),
        coefficient_functional=coefficient_functional,
        coefficient_producer_count=coefficient_producer_count,
        producer_kind_schedule=producer_kind_schedule,
        producer_artifact_schedule=producer_artifact_schedule,
        text_pages=text_pages,
        text_scene_artifact=text_scene_artifact,
        initial_row_capacity=int(workspace_values["initial_row_capacity"]),
        initial_work_capacity=int(workspace_values["initial_work_capacity"]),
        initial_document_capacity=int(
            workspace_values["initial_document_capacity"]
        ),
        initial_scale_capacity=int(workspace_values["initial_scale_capacity"]),
        initial_record_byte_capacity=(
            1 if text is None else int(text["initial_record_byte_capacity"])
        ),
        initial_page_integer_capacity=(
            2 * int(workspace_values["initial_document_capacity"])
            if text is None
            else int(text["initial_page_integer_capacity"])
        ),
        maximum_public_metadata_rows_per_document=0,
    )
    source.slots = (_empty_slot(source), _empty_slot(source))
    source.stages = tuple(
        StagedAnalyticSparseBatch(
            slot_index=index,
            sample_ids=slot.sample_ids,
            document_count=0,
        )
        for index, slot in enumerate(source.slots)
    )
    source.stream.wait_stream(torch.cuda.current_stream(device))
    return source




def _reserve_source_bytes(
    slot: _SourceSlot,
    capacity: int,
    device: torch.device,
) -> None:
    if capacity <= slot.device_source_bytes.shape[0]:
        return
    slot.device_source_bytes = torch.empty(
        capacity, dtype=torch.uint8, device=device
    )
    slot.device_pattern_workspace = allocate_text_layout_workspace(
        capacity,
        slot.document_capacity,
        device,
    )


def _stage_operands(
    source: AnalyticSparseMultiLODSource,
    staged: StagedAnalyticSparseBatch,
) -> bool:
    slot = source.slots[staged.slot_index]
    count = staged.document_count
    scale_count = staged.maximum_scale_count
    sizes = slot.image_sizes[:count]
    levels = slot.levels[:count]
    kinds = slot.kind_ids[:count]
    local_ids = slot.local_ids[:count]
    assign_source_identities_out(
        staged.sample_ids,
        source.member_kind_ids,
        source.member_weights,
        kinds,
        local_ids,
        assignment_seed=source.assignment_seed,
        mixture=source.mixture,
    )
    draw_open_dyadic_geometry_by_kind_out(
        local_ids,
        kinds,
        source.geometry_integer_parameters,
        source.geometry_float_parameters,
        sizes,
        levels,
        maximum_scale_count=scale_count,
    )
    pages = (
        None
        if source.text_pages is None
        else source.text_pages.prepare(
            staged.slot_index,
            local_ids,
            kinds,
            sizes,
            text_kind=TEXT_KIND,
        )
    )
    staged.pages = pages
    if pages is not None and bool(pages.record_capacity_overflow):
        return False
    with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
        if pages is not None:
            _reserve_source_bytes(
                slot, pages.record_values.shape[0], source.device
            )
        device_kinds = slot.device_kind_ids[:count]
        device_sample_ids = slot.device_sample_ids[:count]
        device_local_ids = slot.device_local_ids[:count]
        device_sizes = slot.device_image_sizes[:count]
        device_levels = slot.device_levels[:count]
        device_parameters = slot.device_parameters[:count]
        device_offsets = slot.device_integer_offsets[: count + 1]
        device_sample_ids.copy_(staged.sample_ids, non_blocking=True)
        device_local_ids.copy_(local_ids, non_blocking=True)
        device_kinds.copy_(kinds, non_blocking=True)
        device_sizes.copy_(sizes, non_blocking=True)
        device_levels.copy_(levels, non_blocking=True)
        if pages is None:
            device_offsets.zero_()
            slot.device_source_offsets[: count + 1].zero_()
            slot.device_source_family_ids[:count].zero_()
            slot.device_integer_values[0] = 0
        else:
            slot.device_source_bytes[: pages.record_values.shape[0]].copy_(
                pages.record_values, non_blocking=True
            )
            slot.device_source_offsets[: count + 1].copy_(
                pages.record_offsets, non_blocking=True
            )
            slot.device_source_family_ids[:count].copy_(
                pages.family_ids, non_blocking=True
            )
            slot.device_text_identities[:count].copy_(
                pages.source_parameter_bytes.view(count, 32),
                non_blocking=True,
            )
        authored_scene, authored_continuation = author_image_pattern_scene(
            source.pattern_shader,
            source.coefficient_functional,
            source.coefficient_producer_count,
            device_local_ids,
            device_kinds,
            device_sizes,
            slot.device_source_bytes,
            slot.device_source_offsets[: count + 1],
            slot.device_source_family_ids[:count],
            slot.device_integer_values,
            device_offsets,
            text_layout_workspace_operands(slot.device_pattern_workspace),
            source.text_scene_artifact,
            slot.device_float_offsets[: count + 1],
            source.artifact_float_values,
            source.artifact_integer_values,
            source.kind_artifact_descriptors,
            source.producer_kind_schedule,
            source.producer_artifact_schedule,
            device_parameters,
            slot.device_artifact_ids[:count],
            slot.device_document_producer_ids[:count],
            dragon_kind=DRAGON_KIND,
            text_kind=TEXT_KIND,
        )
        staged.pattern_scene = authored_scene
        staged.pattern_continuation = authored_continuation
        finalize_mixed_source_operands(
            device_kinds,
            device_parameters,
            slot.device_parameter_bytes[:count],
            slot.device_text_identities[:count],
            slot.device_artifact_ids[:count],
            slot.device_provenance[:count],
            dragon_kind=DRAGON_KIND,
            text_kind=TEXT_KIND,
        )
        if source.mixture:
            provenance_values = slot.device_provenance[:count].view(-1)
            provenance_offsets = slot.device_provenance_offsets[: count + 1]
        elif source.has_dragon_kind:
            provenance_values = slot.device_parameter_bytes[:count].view(-1)
            provenance_offsets = slot.device_provenance_offsets[: count + 1]
        else:
            provenance_values = slot.device_text_identities[:count].view(-1)
            provenance_offsets = (
                slot.device_text_provenance_offsets[: count + 1]
            )
        bounds = slot.device_support_bounds[:count]
        bounds[:, :2].zero_()
        bounds[:, 2:].copy_(device_sizes)
        fill_source_epsilon_schedule(
            device_sample_ids,
            source.epsilon_anchors,
            slot.device_relative_epsilon[:count],
            slot.device_log_relative_epsilon[:count],
            sampling_seed=source.epsilon_sampling_seed,
            anchor_probability=source.epsilon_anchor_probability,
            minimum_log2=source.epsilon_minimum_log2,
            maximum_log2=source.epsilon_maximum_log2,
        )
        slot.device_analysis_relative_epsilon[:count].fill_(
            2.0**source.epsilon_minimum_log2
        )
        rejection = source.rejection_family
        (
            rejection_w_own,
            rejection_w_sibling_deviation,
            rejection_w_concentration,
            rejection_budget,
            rejection_tiebreak_seed,
        ) = draw_rejection_operands(
            device_sample_ids,
            sampling_seed=rejection.sampling_seed,
            w_own_bounds=rejection.w_own_bounds,
            w_sibling_deviation_bounds=(
                rejection.w_sibling_deviation_bounds
            ),
            w_concentration_bounds=rejection.w_concentration_bounds,
            budget_bounds=(
                None
                if rejection.budget_function == LOG_UNIFORM_COUNT_BUDGET
                else rejection.budget_bounds
            ),
        )
        slot.device_rejection_w_own[:count].copy_(
            rejection_w_own
        )
        slot.device_rejection_w_sibling_deviation[:count].copy_(
            rejection_w_sibling_deviation
        )
        slot.device_rejection_w_concentration[:count].copy_(
            rejection_w_concentration
        )
        if rejection.budget_function == LOG_UNIFORM_COUNT_BUDGET:
            slot.device_active_document_count.fill_(count)
            sample_sparse_tree_document_budgets_out(
                source.budget_function,
                LogUniformTotalCountOperands(
                    sample_ids=slot.device_sample_ids,
                    count_bounds=source.budget_count_bounds,
                    sampling_seed=source.budget_sampling_seed,
                ),
                slot.device_active_document_count,
                slot.device_budget_rng_state,
                slot.device_rejection_budget,
            )
        else:
            slot.device_rejection_budget[:count].copy_(rejection_budget)
        slot.device_rejection_tiebreak_seed[:count].copy_(
            rejection_tiebreak_seed
        )
        maximum_root_rows = (
            source.target_coarsest_dimension**2
            + source.cells_per_brick
            - 1
        ) // source.cells_per_brick
        geometry = PackedAnalyticFieldGeometry(
            image_sizes=device_sizes,
            levels=device_levels,
            relative_epsilon=slot.device_relative_epsilon[:count],
            analysis_relative_epsilon=(
                slot.device_analysis_relative_epsilon[:count]
            ),
            log_relative_epsilon=(
                slot.device_log_relative_epsilon[:count]
            ),
            support_document_ids=slot.device_documents[:count],
            support_bounds=bounds,
            source_kind_ids=device_kinds,
            source_artifact_ids=slot.device_artifact_ids[:count],
            source_parameter_bytes=provenance_values,
            source_parameter_offsets=provenance_offsets,
            public_metadata_program=empty_source_metadata_program(
                count, device=source.device
            ),
            maximum_scale_count=scale_count,
            maximum_morton_bit_count=(
                (source.target_coarsest_dimension - 1).bit_length()
                + max(scale_count - 2, 0)
            ),
            maximum_root_row_count=maximum_root_rows,
            channels=source.channels,
            cells_per_brick=source.cells_per_brick,
        )
        if (
            staged.coefficients is None
            or staged.coefficient_workspace is not slot.workspace
            or staged.coefficient_document_count != count
            or staged.coefficient_scale_count != scale_count
        ):
            install_analytic_sparse_arena(
                slot,
                staged,
                bind_analytic_sparse_arena(
                    source,
                    slot,
                    staged,
                    geometry,
                    slot.workspace,
                ),
            )
        staged.haar_operands = AnalyticSparseHaarTransformOperands(
            geometry=geometry,
            scene=authored_scene,
            expansion_integer_operands=(
                slot.device_rejection_integer_operands[:count]
            ),
            expansion_float_operands=(
                slot.device_rejection_float_operands[:count]
            ),
        )
    return True


def _grow_page_operands(
    source: AnalyticSparseMultiLODSource,
    staged: StagedAnalyticSparseBatch,
) -> None:
    pages = staged.pages
    record_overflow = bool(pages.record_capacity_overflow)
    source.text_pages.grow_slot(
        staged.slot_index,
        required_record_bytes=(
            int(pages.required_record_byte_capacity)
            if record_overflow
            else 0
        ),
    )


acquire_batch = partial(
    acquire_analytic_sparse_batch,
    empty_slot=_empty_slot,
)
stage_batch = partial(
    stage_analytic_sparse_batch,
    author_operands=_stage_operands,
    grow_author_operands=_grow_page_operands,
)
retire_batch = partial(
    retire_analytic_sparse_batch,
    author_operands=_stage_operands,
    grow_author_operands=_grow_page_operands,
)
release_batch = release_analytic_sparse_batch




__all__ = [
    "AnalyticSparseMultiLODSource",
    "StagedAnalyticSparseBatch",
    "acquire_batch",
    "open_source",
    "release_batch",
    "retire_batch",
    "stage_batch",
    "statistics",
]

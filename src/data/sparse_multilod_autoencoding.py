"""Data-module boundary for row-sparse spectral autoencoding."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import NamedTuple, cast

import torch
from de_fault_transformer.integer_metadata_rvq import (
    PackedIntegerDescriptorRows,
)

from src.representation_functionals import select_double_buffer

from .configuration import load_data_source_configuration
from .analytic_sparse_haar import PackedSparseHaarCoefficients
from .image_serialization import ImageCoefficientSerialization
from .sparse_metadata_triton import prepare_sparse_normalization_metadata_tensors
from .sparse_multilod import (
    SparseCoefficientTokenBatch,
    SparseCoefficientTokenWorkspace,
    SparseTreeRoute,
    SparseTreeExecution,
    prepare_sparse_coefficient_tokens,
    sparse_tree_route_from_coefficients,
)
from .sources.analytic_sparse_multilod import (
    AnalyticSparseMultiLODSource,
    StagedAnalyticSparseBatch,
    acquire_batch as acquire_analytic_sparse_batch,
    open_source as open_analytic_sparse_source,
    release_batch as release_analytic_sparse_batch,
    retire_batch as retire_analytic_sparse_batch,
    stage_batch as stage_analytic_sparse_batch,
    statistics as analytic_sparse_statistics,
)
from .sources.spinner_sparse_documents import (
    SpinnerBoardSource,
    StagedSpinnerBatch,
    acquire_batch as acquire_spinner_batch,
    open_source as open_spinner_source,
    plan_sample_ids as plan_spinner_sample_ids,
    release_batch as release_spinner_batch,
    retire_batch as retire_spinner_batch,
    stage_batch as stage_spinner_batch,
    statistics as spinner_statistics,
)
from .sources.sparse_ztc_chain import (
    SparseZTCChainSource,
    StagedSparseZTCChainBatch,
    open_source as open_sparse_ztc_chain_source,
)
from .sources.video_sparse_documents import (
    AcquiredVideoSparseBatch,
    StagedVideoSparseBatch,
    VideoSparseDocumentSource,
    VideoSparseSourceResources,
    acquire_batch as acquire_video_sparse_batch,
    open_source as open_video_sparse_source,
    plan_sample_ids as plan_video_sparse_sample_ids,
    release_batch as release_video_sparse_batch,
    retire_batch as retire_video_sparse_batch,
    stage_batch as stage_video_sparse_batch,
    statistics as video_sparse_statistics,
)
from .ztc_rejection import (
    RejectionFamilyConfiguration,
    parse_rejection_family,
)
from .sparse_policy_operands import (
    SparsityOperands,
    SparsePolicyOperandArena,
    allocate_sparse_policy_operand_arena,
    stage_sparse_policy_operand_arena,
)


SPARSE_SCALE_NORMALIZATION_ROW_TAG = 4097
SPARSE_SCALE_NORMALIZATION_PHYSICAL_HEADER_VALUES = 4
# metadata_img header rows (docs/dual-metadata-header-design.md delta 3):
# geometry+ordering-law and knockout-recipe rows framing every document,
# emitted with exact residual so the public decoder recovers them
# losslessly; selected sources may append opaque public program rows.
SPARSE_GEOMETRY_LAW_ROW_TAG = 4098
SPARSE_RECIPE_ROW_TAG = 4099
SPARSE_ORDERING_LAW_SCALE_MAJOR_MORTON_MINOR = 1


class SparseCoefficientAutoencodingBatch(NamedTuple):
    """A execution operands plus the sparse corpus target."""

    execution_coefficients: PackedSparseHaarCoefficients
    ground_truth_coefficients: PackedSparseHaarCoefficients
    coefficient_tokens: SparseCoefficientTokenBatch
    ground_truth_tree_route: SparseTreeRoute
    source_execution: SparseTreeExecution
    metadata_rvq_rows: PackedIntegerDescriptorRows
    metadata_residual_flags: torch.Tensor
    log_relative_epsilon: torch.Tensor
    rejection_w_own: torch.Tensor
    rejection_w_sibling_deviation: torch.Tensor
    rejection_w_concentration: torch.Tensor
    rejection_budget: torch.Tensor
    rejection_tiebreak_seed: torch.Tensor
    rejection_minimum_threshold_scale: int
    rejection_budget_minimum_scale: int


class SparseMultiLODCorpusInitialization(NamedTuple):
    """Corpus statistics needed before the first sparse model execution."""

    log_critical_epsilon: torch.Tensor
    field_validity: torch.Tensor
    metadata_rvq_rows: PackedIntegerDescriptorRows


type SparseCoefficientSource = (
    AnalyticSparseMultiLODSource
    | SparseZTCChainSource
    | SpinnerBoardSource
    | VideoSparseDocumentSource
    | VideoSparseSourceResources
)
type SparseCoefficientSourceBorrow = (
    StagedAnalyticSparseBatch
    | StagedSparseZTCChainBatch
    | StagedSpinnerBatch
    | AcquiredVideoSparseBatch
)
type SparseCoefficientSourceStage = (
    StagedAnalyticSparseBatch
    | StagedSparseZTCChainBatch
    | StagedSpinnerBatch
    | StagedVideoSparseBatch
)


type SparseCoefficientSourceFunctionals = tuple[
    Callable[
        [SparseCoefficientSource, int],
        tuple[SparseCoefficientSource, SparseCoefficientSourceBorrow],
    ],
    Callable[
        [SparseCoefficientSource, SparseCoefficientSourceBorrow, int],
        tuple[SparseCoefficientSource, SparseCoefficientSourceStage],
    ],
    Callable[
        [SparseCoefficientSource, SparseCoefficientSourceStage],
        tuple[SparseCoefficientSource, PackedSparseHaarCoefficients],
    ],
    Callable[
        [SparseCoefficientSource, SparseCoefficientSourceStage, torch.cuda.Stream],
        SparseCoefficientSource,
    ],
    Callable[
        [SparseCoefficientSource, PackedSparseHaarCoefficients, torch.Tensor],
        dict[str, torch.Tensor],
    ],
    Callable[
        [SparseCoefficientSource, torch.Tensor, int],
        SparseCoefficientSource,
    ],
]


def plan_random_access_sample_ids(
    source: SparseCoefficientSource,
    sample_ids: torch.Tensor,
    maximum_scale_count: int,
) -> SparseCoefficientSource:
    """Synthetic sources already admit every identity without transport work."""

    del sample_ids, maximum_scale_count
    return source


def sparse_epsilon_ztc_field_validity(
    coefficients: PackedSparseHaarCoefficients,
) -> torch.Tensor:
    """Enumerate the four geometrically valid children of each visited row."""

    return sparse_epsilon_ztc_execution_field_validity(
        coefficients.document_ids,
        coefficients.scale_ids,
        coefficients.ordinals,
        coefficients.logical_row_count,
        coefficients.coefficient_layout_geometry,
        coefficients.scale_count,
    )


type CountedSparseRowGeometry = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


def counted_sparse_row_geometry(
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    logical_row_count: torch.Tensor,
    coefficient_layout_geometry: torch.Tensor,
) -> CountedSparseRowGeometry:
    """Resolve one counted address relation to its dyadic row geometry."""

    rows = torch.arange(
        scale_ids.size(0), dtype=torch.int64, device=scale_ids.device
    )
    live = rows < logical_row_count
    documents = torch.where(
        live, document_ids, torch.zeros_like(document_ids)
    )
    scales = torch.where(live, scale_ids, torch.zeros_like(scale_ids))
    row_ordinals = torch.where(live, ordinals, torch.zeros_like(ordinals))
    geometry = coefficient_layout_geometry.index_select(0, documents)
    height, width, levels, cells_per_brick, channels = geometry.unbind(1)
    return (
        live,
        documents,
        scales,
        row_ordinals,
        height,
        width,
        levels,
        cells_per_brick,
        channels,
    )


def sparse_dyadic_cell_count(
    scales: torch.Tensor,
    height: torch.Tensor,
    width: torch.Tensor,
    levels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return dyadic span and spatial-cell count for each scale operand."""

    exponent = torch.where(
        scales <= 1,
        levels,
        levels - scales + 1,
    ).clamp_min(0)
    span = torch.ones_like(exponent).bitwise_left_shift(exponent)
    cells = torch.div(
        height + span - 1, span, rounding_mode="floor"
    ) * torch.div(width + span - 1, span, rounding_mode="floor")
    return span, cells


def sparse_epsilon_ztc_execution_field_validity(
    document: torch.Tensor,
    scale: torch.Tensor,
    ordinal: torch.Tensor,
    logical_row_count: torch.Tensor,
    coefficient_layout_geometry: torch.Tensor,
    scale_count: int,
) -> torch.Tensor:
    """Return field-event validity from counted coefficient addresses."""

    (
        row_live,
        _documents,
        scale,
        ordinal,
        height,
        width,
        level,
        cells_per_brick,
        _channels,
    ) = counted_sparse_row_geometry(
        document,
        scale,
        ordinal,
        logical_row_count,
        coefficient_layout_geometry,
    )
    child_scale = scale + 1
    admitted = torch.minimum(
        level + 1,
        torch.full_like(level, scale_count),
    )
    _child_span, child_cells = sparse_dyadic_cell_count(
        child_scale,
        height,
        width,
        level,
    )
    child_capacity = torch.div(
        child_cells + cells_per_brick - 1,
        cells_per_brick,
        rounding_mode="floor",
    )
    child = torch.arange(4, dtype=torch.int64, device=scale.device)
    child_ordinal = torch.where(
        scale[:, None] == 0,
        ordinal[:, None],
        ordinal[:, None] * 4 + child[None],
    )
    return (
        row_live[:, None]
        & (child_scale < admitted)[:, None]
        & ((scale != 0)[:, None] | child[None].eq(0))
        & child_ordinal.lt(child_capacity[:, None])
    )


def sparse_haar_row_valid_counts_from_geometry(
    document_ids: torch.Tensor,
    scale_ids: torch.Tensor,
    ordinals: torch.Tensor,
    logical_row_count: torch.Tensor,
    coefficient_layout_geometry: torch.Tensor,
) -> torch.Tensor:
    """Derive each counted row's scalar prefix from its exact geometry.

    The route owns row addresses; the model never predicts component extent.
    One fixed physical width remains storage, while this returned vector is the
    sole live scalar terminal for its rows.
    """

    (
        live,
        _documents,
        scales,
        row_ordinals,
        height,
        width,
        levels,
        cells_per_brick,
        channels,
    ) = counted_sparse_row_geometry(
        document_ids,
        scale_ids,
        ordinals,
        logical_row_count,
        coefficient_layout_geometry,
    )
    _span, cells = sparse_dyadic_cell_count(
        scales,
        height,
        width,
        levels,
    )
    live_cells = torch.minimum(
        (cells - row_ordinals * cells_per_brick).clamp_min(0),
        cells_per_brick,
    )
    components = channels * torch.where(
        scales == 0,
        torch.ones_like(scales),
        torch.full_like(scales, 3),
    )
    return torch.where(live, live_cells * components, torch.zeros_like(cells)).to(
        torch.int32
    )


def prepare_sparse_multilod_metadata(
    coefficient_tokens: SparseCoefficientTokenBatch,
    *,
    token_workspace: SparseCoefficientTokenWorkspace,
) -> PackedIntegerDescriptorRows:
    """Describe only per-image scale statistics absent from the model schema.

    The route already contains the entire sparse tree, while transform,
    channel, brick, and ordering semantics are fixed by this codec instance.
    Repeating that constant schema as per-image RVQ rows made metadata length
    proportional to schema node count. One high-dimensional row now describes
    the entire log-normalization function as a cosine series. The series is
    exact while scale count fits its basis and remains one learned RVQ row at
    arbitrary depth.
    """

    document_count = coefficient_tokens.document_scale_counts.size(0)
    physical_values = token_workspace.normalization_metadata.physical_values[
        :document_count
    ]
    document_row_offsets = (
        token_workspace.normalization_metadata.document_row_offsets[
            : document_count + 1
        ]
    )
    return PackedIntegerDescriptorRows(
        values=physical_values,
        document_row_offsets=document_row_offsets,
    )


def frame_sparse_multilod_header_rows(
    normalization_rows: PackedIntegerDescriptorRows,
    *,
    coefficients: PackedSparseHaarCoefficients,
    ground_truth: PackedSparseHaarCoefficients,
    fractional_bits: int,
) -> tuple[PackedIntegerDescriptorRows, torch.Tensor]:
    """Frame each document with the complete metadata_img header rows.

    Row plan per document, in order: the learned scale-normalization
    row (RVQ stages, lossy), then a geometry+ordering-law row and a
    knockout-recipe row (exact residual: the public decoder recovers
    them losslessly), then any opaque source-owned public rows.  Returns one
    ragged descriptor table and exact-residual flags aligned to its rows.
    """

    values = normalization_rows.values
    device = values.device
    width = values.size(1)
    documents = normalization_rows.document_row_offsets.size(0) - 1
    normalization = values[:documents]
    geometry = coefficients.coefficient_layout_geometry[:documents].to(
        torch.int64
    )
    scale = float(1 << fractional_bits)

    geometry_row = torch.zeros(
        documents, width, dtype=torch.int64, device=device
    )
    geometry_row[:, 0] = SPARSE_GEOMETRY_LAW_ROW_TAG
    geometry_row[:, 1:6] = geometry
    geometry_row[:, 6] = SPARSE_ORDERING_LAW_SCALE_MAJOR_MORTON_MINOR
    cells_per_brick = geometry[:, 3].clamp_min(1)
    geometry_row[:, 7] = coefficients.values.shape[-1] // cells_per_brick

    def quantized(operand: torch.Tensor) -> torch.Tensor:
        return (
            torch.broadcast_to(
                operand.reshape(-1)[:1]
                if operand.numel() == 1
                else operand.reshape(-1)[:documents],
                (documents,),
            ).to(torch.float64)
            * scale
        ).round().to(torch.int64)

    recipe_row = torch.zeros(
        documents, width, dtype=torch.int64, device=device
    )
    recipe_row[:, 0] = SPARSE_RECIPE_ROW_TAG
    recipe_row[:, 1] = quantized(ground_truth.log_relative_epsilon)
    recipe_row[:, 2] = torch.broadcast_to(
        ground_truth.rejection_budget.reshape(-1)[:1]
        if ground_truth.rejection_budget.numel() == 1
        else ground_truth.rejection_budget.reshape(-1)[:documents],
        (documents,),
    ).to(torch.int64)
    recipe_row[:, 3] = quantized(ground_truth.rejection_w_own)
    recipe_row[:, 4] = quantized(ground_truth.rejection_w_sibling_deviation)
    recipe_row[:, 5] = quantized(ground_truth.rejection_w_concentration)

    source_program = coefficients.public_metadata_program
    source_rows = source_program.row_tags.size(0)
    source_counts = source_program.document_row_offsets.diff()
    offsets = (
        torch.arange(documents + 1, dtype=torch.int64, device=device) * 3
        + source_program.document_row_offsets
    )
    framed = torch.zeros(
        documents * 3 + source_rows,
        width,
        dtype=torch.int64,
        device=device,
    )
    header_positions = (
        offsets[:-1, None]
        + torch.arange(3, dtype=torch.int64, device=device)[None, :]
    ).reshape(-1)
    framed[header_positions] = torch.stack(
        (normalization, geometry_row, recipe_row), dim=1
    ).reshape(-1, width)
    flags = torch.zeros(
        documents * 3 + source_rows, dtype=torch.bool, device=device
    )
    flags[header_positions.reshape(documents, 3)[:, 1:].reshape(-1)] = True
    source_documents = torch.repeat_interleave(
        torch.arange(documents, dtype=torch.int64, device=device),
        source_counts,
    )
    source_positions = (
        offsets[:-1].index_select(0, source_documents)
        + 3
        + torch.arange(source_rows, dtype=torch.int64, device=device)
        - source_program.document_row_offsets.index_select(
            0, source_documents
        )
    )
    source_framed = torch.zeros(
        source_rows, width, dtype=torch.int64, device=device
    )
    source_framed[:, 0] = source_program.row_tags
    source_framed[:, 1 : 1 + source_program.values.size(1)] = (
        source_program.values.to(torch.int64)
    )
    framed[source_positions] = source_framed
    flags[source_positions] = source_program.residual_flags
    return (
        PackedIntegerDescriptorRows(
            values=framed, document_row_offsets=offsets
        ),
        flags,
    )


def prepare_sparse_multilod_batch(
    coefficients: PackedSparseHaarCoefficients,
    token_workspace: SparseCoefficientTokenWorkspace,
    *,
    scale_normalization_fractional_bits: int,
    ground_truth_coefficients: PackedSparseHaarCoefficients,
) -> SparseCoefficientAutoencodingBatch:
    """Frame an already packed sampler batch without reconstructing documents."""

    coefficient_tokens = prepare_sparse_coefficient_tokens(
        coefficients,
        token_workspace,
        scale_normalization_fractional_bits=(
            scale_normalization_fractional_bits
        ),
        normalization_metadata_row_tag=SPARSE_SCALE_NORMALIZATION_ROW_TAG,
    )
    metadata_rvq_rows = prepare_sparse_multilod_metadata(
        coefficient_tokens,
        token_workspace=token_workspace,
    )
    ground_truth = ground_truth_coefficients
    metadata_rvq_rows, metadata_residual_flags = (
        frame_sparse_multilod_header_rows(
            metadata_rvq_rows,
            coefficients=coefficients,
            ground_truth=ground_truth,
            fractional_bits=scale_normalization_fractional_bits,
        )
    )
    source_execution = SparseTreeExecution(
        document_ids=coefficient_tokens.document_ids,
        scale_ids=coefficient_tokens.scale_ids,
        ordinals=coefficient_tokens.ordinals,
        logical_row_count=coefficient_tokens.logical_row_count,
        scale_offsets=coefficients.scale_offsets,
        scale_document_offsets=coefficient_tokens.scale_document_offsets,
        content_document_offsets=(
            coefficient_tokens.content_document_offsets
        ),
        source_to_sequence=coefficient_tokens.source_to_sequence,
        sequence_index_base=coefficient_tokens.sequence_index_base,
        sequence_scale_ids=coefficient_tokens.sequence_scale_ids,
        sequence_ordinals=coefficient_tokens.sequence_ordinals,
    )
    return SparseCoefficientAutoencodingBatch(
        execution_coefficients=coefficients,
        ground_truth_coefficients=ground_truth,
        coefficient_tokens=coefficient_tokens,
        ground_truth_tree_route=sparse_tree_route_from_coefficients(
            ground_truth
        ),
        source_execution=source_execution,
        metadata_rvq_rows=metadata_rvq_rows,
        metadata_residual_flags=metadata_residual_flags,
        log_relative_epsilon=ground_truth.log_relative_epsilon,
        rejection_w_own=ground_truth.rejection_w_own,
        rejection_w_sibling_deviation=(
            ground_truth.rejection_w_sibling_deviation
        ),
        rejection_w_concentration=ground_truth.rejection_w_concentration,
        rejection_budget=ground_truth.rejection_budget,
        rejection_tiebreak_seed=ground_truth.rejection_tiebreak_seed,
        rejection_minimum_threshold_scale=(
            ground_truth.rejection_minimum_threshold_scale
        ),
        rejection_budget_minimum_scale=(
            ground_truth.rejection_budget_minimum_scale
        ),
    )


class SparseMultiLODDataModule(NamedTuple):
    """Immutable operands for the source-to-model function composition."""

    source: SparseCoefficientSource
    source_functionals: SparseCoefficientSourceFunctionals
    serialization: ImageCoefficientSerialization
    metadata_descriptor_width: int
    scale_normalization_fractional_bits: int
    rejection_configuration: RejectionFamilyConfiguration
    sample_schedule_horizon_batches: int
    sample_schedule_begin: int
    sample_schedule_end: int
    sample_schedule_scale_count: int
    policy_arenas: tuple[
        SparsePolicyOperandArena, SparsePolicyOperandArena
    ]
    policy_events: tuple[torch.cuda.Event, torch.cuda.Event]


def maximum_sparse_metadata_rows_per_document(
    module: SparseMultiLODDataModule,
) -> int:
    """Return framing rows plus the sole source-declared public bound."""

    return 3 + int(module.source.maximum_public_metadata_rows_per_document)


def sparse_metadata_token_capacity_per_document(
    module: SparseMultiLODDataModule,
    maximum_single_row_metadata_token_count: int,
) -> int:
    """Convert the source-owned row bound into one workspace bound."""

    return 2 + maximum_sparse_metadata_rows_per_document(module) * (
        maximum_single_row_metadata_token_count - 2
    )


def prepare_sparse_multilod_ground_truth_batch(
    module: SparseMultiLODDataModule,
    coefficients: PackedSparseHaarCoefficients,
    token_workspace: SparseCoefficientTokenWorkspace,
) -> SparseCoefficientAutoencodingBatch:
    """Frame one borrowed GT publication as execution and supervision."""

    return prepare_sparse_multilod_batch(
        coefficients,
        token_workspace,
        scale_normalization_fractional_bits=(
            module.scale_normalization_fractional_bits
        ),
        ground_truth_coefficients=coefficients,
    )


def acquire_sparse_coefficient_program(
    module: SparseMultiLODDataModule,
    document_count: int,
) -> tuple[SparseMultiLODDataModule, SparseCoefficientSourceBorrow]:
    """Borrow one source-owned identity and tensor-program slot."""

    match module.source_functionals:
        case acquire, _, _, _, _, _:
            source, staged = acquire(module.source, document_count)
    return module._replace(source=source), staged


def plan_sparse_coefficient_programs(
    module: SparseMultiLODDataModule,
    sample_ids: torch.Tensor,
    maximum_scale_count: int,
) -> SparseMultiLODDataModule:
    """Compile a deterministic future identity relation for the source."""

    match module.source_functionals:
        case _, _, _, _, _, plan:
            source = plan(module.source, sample_ids, maximum_scale_count)
    return module._replace(source=source)


def stage_sparse_coefficient_program(
    module: SparseMultiLODDataModule,
    staged: SparseCoefficientSourceBorrow,
    maximum_scale_count: int,
) -> tuple[SparseMultiLODDataModule, SparseCoefficientSourceStage]:
    """Stage one borrowed program into its source-owned device arena."""

    match module.source_functionals:
        case _, stage, _, _, _, _:
            source, publication = stage(
                module.source,
                staged,
                maximum_scale_count,
            )
    return module._replace(source=source), publication


def stage_sparse_policy_operands(
    module: SparseMultiLODDataModule,
    staged: SparseCoefficientSourceStage,
    *,
    a_estimator_probability: float,
    b_estimator_probability: float,
    rvq_sampling_temperature: float,
    rvq_prefix_dropout_probability: float,
    minimum_rvq_prefix_tokens: int,
    maximum_rvq_prefix_tokens: int,
    active_scale_count: int,
    rng_counter: int,
    seed: int,
) -> SparseMultiLODDataModule:
    """Publish one policy operand product into its paired device slot."""

    arena = select_double_buffer(staged.slot_index, module.policy_arenas)
    event = select_double_buffer(staged.slot_index, module.policy_events)
    with torch.cuda.device(module.source.device), torch.cuda.stream(
        module.source.stream
    ):
        stage_sparse_policy_operand_arena(
            arena,
            document_count=staged.document_count,
            a_estimator_probability=a_estimator_probability,
            b_estimator_probability=b_estimator_probability,
            rvq_sampling_temperature=rvq_sampling_temperature,
            rvq_prefix_dropout_probability=rvq_prefix_dropout_probability,
            minimum_rvq_prefix_tokens=minimum_rvq_prefix_tokens,
            maximum_rvq_prefix_tokens=maximum_rvq_prefix_tokens,
            active_scale_count=active_scale_count,
            minimum_threshold_scale=(
                module.rejection_configuration.minimum_threshold_scale
            ),
            budget_minimum_scale=(
                module.rejection_configuration.budget_minimum_scale
            ),
            rng_counter=rng_counter,
            seed=seed,
        )
        event.record(module.source.stream)
    return module


def retire_sparse_coefficient_program(
    module: SparseMultiLODDataModule,
    staged: SparseCoefficientSourceStage,
) -> tuple[SparseMultiLODDataModule, PackedSparseHaarCoefficients]:
    """Retire one staged source program into its counted carrier."""

    match module.source_functionals:
        case _, _, retire, _, _, _:
            source, coefficients = retire(module.source, staged)
    event = select_double_buffer(staged.slot_index, module.policy_events)
    torch.cuda.current_stream(module.source.device).wait_event(event)
    return module._replace(source=source), coefficients


def staged_sparse_policy_operands(
    module: SparseMultiLODDataModule,
    staged: SparseCoefficientSourceStage,
) -> SparsityOperands:
    """Return the device operands paired with one staged source slot."""

    return select_double_buffer(staged.slot_index, module.policy_arenas).operands


def release_sparse_coefficient_program(
    module: SparseMultiLODDataModule,
    staged: SparseCoefficientSourceStage,
    consumer_stream: torch.cuda.Stream,
) -> SparseMultiLODDataModule:
    """Return source-slot authority after its consumer stream completes."""

    match module.source_functionals:
        case _, _, _, release, _, _:
            source = release(module.source, staged, consumer_stream)
    return module._replace(source=source)


def prepare_sparse_multilod_corpus_initialization(
    module: SparseMultiLODDataModule,
    coefficients: PackedSparseHaarCoefficients,
    token_workspace: SparseCoefficientTokenWorkspace,
) -> SparseMultiLODCorpusInitialization:
    """Derive initialization statistics from the flat resident program."""

    squared = coefficients.ground_truth_scale_squared_sums
    valid = coefficients.ground_truth_scale_nonzero_counts.to(squared.dtype)
    input_scales = torch.where(
        valid.gt(0) & squared.gt(0),
        (valid / squared.clamp_min(torch.finfo(squared.dtype).tiny)).sqrt(),
        torch.ones_like(squared),
    )
    physical, document_rows = prepare_sparse_normalization_metadata_tensors(
        input_scales,
        coefficients.document_scale_counts,
        descriptor_width=module.metadata_descriptor_width,
        row_tag=SPARSE_SCALE_NORMALIZATION_ROW_TAG,
        fractional_bits=module.scale_normalization_fractional_bits,
        workspace=token_workspace.normalization_metadata,
    )
    return SparseMultiLODCorpusInitialization(
        log_critical_epsilon=coefficients.log_critical_epsilon,
        field_validity=sparse_epsilon_ztc_field_validity(coefficients),
        metadata_rvq_rows=PackedIntegerDescriptorRows(
            values=physical,
            document_row_offsets=document_rows,
        ),
    )


def sparse_coefficient_source_statistics(
    module: SparseMultiLODDataModule,
    coefficients: PackedSparseHaarCoefficients,
    document_row_counts: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Publish source-owned sparse measures at report boundaries."""

    match module.source_functionals:
        case _, _, _, _, statistics, _:
            return statistics(module.source, coefficients, document_row_counts)


def open_sparse_multilod_data_module(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
    metadata_descriptor_width: int,
    scale_normalization_fractional_bits: int,
    policy_document_capacity: int,
) -> SparseMultiLODDataModule:
    """Bind one sparse coefficient producer without a dense adapter."""

    values = config if isinstance(config, Mapping) else vars(config)
    match values:
        case {"rejection": rejection_values, "modality": modality}:
            rejection_configuration = parse_rejection_family(rejection_values)
    analytic = (
        acquire_analytic_sparse_batch,
        stage_analytic_sparse_batch,
        retire_analytic_sparse_batch,
        release_analytic_sparse_batch,
        analytic_sparse_statistics,
        plan_random_access_sample_ids,
    )
    chain = (
        SparseZTCChainSource.acquire_batch,
        SparseZTCChainSource.stage_batch,
        SparseZTCChainSource.retire_batch,
        SparseZTCChainSource.release_batch,
        SparseZTCChainSource.statistics,
        plan_random_access_sample_ids,
    )
    spinner = (
        acquire_spinner_batch,
        stage_spinner_batch,
        retire_spinner_batch,
        release_spinner_batch,
        spinner_statistics,
        plan_spinner_sample_ids,
    )
    video = (
        acquire_video_sparse_batch,
        stage_video_sparse_batch,
        retire_video_sparse_batch,
        release_video_sparse_batch,
        video_sparse_statistics,
        plan_video_sparse_sample_ids,
    )
    match str(modality):
        case "sparse_ztc_chain":
            open_source, source_functionals = open_sparse_ztc_chain_source, chain
        case (
            "analytic_sparse_multilod"
            | "dragon_sdf"
            | "tinystories_glyph_fields"
            | "mixture"
        ):
            open_source, source_functionals = open_analytic_sparse_source, analytic
        case "video_sparse_documents":
            open_source, source_functionals = open_video_sparse_source, video
        case "spinner_boards":
            open_source, source_functionals = open_spinner_source, spinner
    state = open_source(
        config=config,
        device=device,
        serialization=serialization,
        rejection_configuration=rejection_configuration,
    )
    policy_arenas = (
        allocate_sparse_policy_operand_arena(
            device, document_capacity=policy_document_capacity
        ),
        allocate_sparse_policy_operand_arena(
            device, document_capacity=policy_document_capacity
        ),
    )
    policy_events = (
        torch.cuda.Event(blocking=False),
        torch.cuda.Event(blocking=False),
    )
    current_stream = torch.cuda.current_stream(device)
    first_policy_event, second_policy_event = policy_events
    first_policy_event.record(current_stream)
    second_policy_event.record(current_stream)
    module = SparseMultiLODDataModule(
        source=state,
        source_functionals=source_functionals,
        serialization=serialization,
        metadata_descriptor_width=metadata_descriptor_width,
        scale_normalization_fractional_bits=(
            scale_normalization_fractional_bits
        ),
        rejection_configuration=rejection_configuration,
        sample_schedule_horizon_batches=int(
            values.get("sample_schedule_horizon_batches", 1)
        ),
        sample_schedule_begin=0,
        sample_schedule_end=0,
        sample_schedule_scale_count=0,
        policy_arenas=policy_arenas,
        policy_events=policy_events,
    )
    return module


def open_sparse_multilod_autoencoding_data_module(
    *,
    model_configuration: Mapping[str, object],
    data_configuration: Mapping[str, object],
    device: torch.device,
    policy_document_capacity: int,
) -> SparseMultiLODDataModule:
    """Construct the sole open-depth source-to-model preparation path."""

    reference = data_configuration["configuration"]
    source_configuration = (
        dict(cast(Mapping[str, object], reference))
        if isinstance(reference, Mapping)
        else load_data_source_configuration(str(reference))
    )
    metadata_configuration = cast(
        Mapping[str, object],
        model_configuration["metadata_rvq"],
    )
    sparse_configuration = cast(
        Mapping[str, object], model_configuration["sparse_multilod"]
    )
    return open_sparse_multilod_data_module(
        config=source_configuration["config"],
        device=device,
        serialization=ImageCoefficientSerialization.from_mapping(
            model_configuration["coefficient_serialization"]
        ),
        metadata_descriptor_width=int(
            metadata_configuration["descriptor_width"]
        ),
        scale_normalization_fractional_bits=int(
            sparse_configuration["scale_normalization_fractional_bits"]
        ),
        policy_document_capacity=policy_document_capacity,
    )


__all__ = [
    "SparseCoefficientAutoencodingBatch",
    "SparseCoefficientSourceFunctionals",
    "SparseMultiLODCorpusInitialization",
    "SparseMultiLODDataModule",
    "acquire_sparse_coefficient_program",
    "maximum_sparse_metadata_rows_per_document",
    "open_sparse_multilod_data_module",
    "open_sparse_multilod_autoencoding_data_module",
    "plan_sparse_coefficient_programs",
    "prepare_sparse_multilod_corpus_initialization",
    "prepare_sparse_multilod_ground_truth_batch",
    "release_sparse_coefficient_program",
    "retire_sparse_coefficient_program",
    "sparse_coefficient_source_statistics",
    "sparse_haar_row_valid_counts_from_geometry",
    "sparse_metadata_token_capacity_per_document",
    "stage_sparse_coefficient_program",
    "stage_sparse_policy_operands",
    "staged_sparse_policy_operands",
    "prepare_sparse_multilod_metadata",
]

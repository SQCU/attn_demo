"""Random-access tensor source for persisted function-1 candidate streams."""

from collections.abc import Mapping
from types import SimpleNamespace

import torch

from src.data.analytic_sparse_haar import (
    PackedAnalyticFieldGeometry,
    PackedSparseHaarCoefficients,
    allocate_sparse_haar_workspace,
    bind_sparse_haar_producer_arena,
)
from src.data.image_serialization import ImageCoefficientSerialization
from src.data.source_epsilon_sampling_triton import fill_source_epsilon_schedule
from src.data.sparse_coefficient_rejection import (
    compile_ground_truth_epsilon_rejection,
    reject_sparse_coefficients,
)
from src.data.sparse_coefficient_rejection_kernels import (
    allocate_sampled_epsilon_publication_arena,
    compact_sampled_epsilon_publication,
)
from src.data.sparse_haar_candidate_corpus import (
    MappedSparseHaarCandidateCorpus,
    open_sparse_haar_candidate_corpus,
)
from src.data.sparse_haar_ztc_stream import (
    CompiledSparseHaarTransform,
    SparseHaarZTCInputStream,
    stream_sparse_haar_ground_truth_ztc,
)
from src.data.ztc_rejection import (
    RejectionFamilyConfiguration,
    draw_rejection_operands,
)


CandidateCorpusSource = SimpleNamespace
_CandidateSlot = SimpleNamespace


class StagedSparseHaarCandidateBatch:
    def __init__(self, slot_index: int, sample_ids: torch.Tensor) -> None:
        self.slot_index = slot_index
        self.sample_ids = sample_ids
        self.document_count = 0
        self.maximum_scale_count = 0
        self.coefficients: PackedSparseHaarCoefficients | None = None
        self.reusing_slot = False


def _resident_candidates(_operands: object, _workspace: object) -> None:
    """The transport already landed candidates in the function-1 arena."""


def _slot(source: CandidateCorpusSource, documents: int) -> _CandidateSlot:
    corpus = source.corpus
    rows = source.initial_row_capacity
    reference = torch.empty(0, dtype=corpus.dtype, device=source.device)
    workspace = allocate_sparse_haar_workspace(
        reference,
        row_capacity=rows,
        work_capacity=rows,
        text_point_capacity=1,
        document_capacity=documents,
        maximum_scale_count=corpus.scale_count,
        physical_row_width=corpus.row_width,
        cells_per_brick=corpus.cells_per_brick,
    )
    pinned = dict(device="cpu", pin_memory=True)
    host_rows = lambda dtype, *tail: torch.empty(
        rows, *tail, dtype=dtype, **pinned
    )
    sampled = allocate_sampled_epsilon_publication_arena(
        workspace.values,
        row_capacity=rows,
        scale_capacity=corpus.scale_count,
        document_capacity=documents,
    )
    parameter_width = corpus.parameter_width
    device_parameter_bytes = torch.empty(
        documents, parameter_width, dtype=torch.uint8, device=source.device
    )
    return _CandidateSlot(
        document_capacity=documents,
        row_capacity=rows,
        sample_ids=torch.empty(documents, dtype=torch.int64, **pinned),
        host_values=host_rows(corpus.dtype, corpus.row_width),
        host_scale_ids=host_rows(torch.int64),
        host_ordinals=host_rows(torch.int64),
        host_document_ids=host_rows(torch.int64),
        host_image_sizes=torch.empty(documents, 2, dtype=torch.int64, **pinned),
        host_levels=torch.empty(documents, dtype=torch.int64, **pinned),
        host_rms=torch.empty(documents, dtype=corpus.dtype, **pinned),
        host_kind_ids=torch.empty(documents, dtype=torch.int64, **pinned),
        host_artifact_ids=torch.empty(documents, dtype=torch.int64, **pinned),
        host_parameter_bytes=torch.empty(
            documents, parameter_width, dtype=torch.uint8, **pinned
        ),
        host_status=torch.empty((), dtype=torch.int32, **pinned),
        host_logical_count=torch.empty((), dtype=torch.int64, **pinned),
        image_sizes=torch.empty(documents, 2, dtype=torch.int64, device=source.device),
        device_sample_ids=torch.empty(documents, dtype=torch.int64, device=source.device),
        levels=torch.empty(documents, dtype=torch.int64, device=source.device),
        kind_ids=torch.empty(documents, dtype=torch.int64, device=source.device),
        artifact_ids=torch.empty(documents, dtype=torch.int64, device=source.device),
        parameter_bytes=device_parameter_bytes,
        parameter_offsets=torch.arange(
            documents + 1, dtype=torch.int64, device=source.device
        ).mul_(parameter_width),
        relative_epsilon=torch.empty(documents, dtype=torch.float32, device=source.device),
        log_relative_epsilon=torch.empty(documents, dtype=torch.float32, device=source.device),
        analysis_relative_epsilon=torch.full(
            (documents,), source.analysis_relative_epsilon,
            dtype=torch.float32, device=source.device,
        ),
        support_documents=torch.arange(documents, dtype=torch.int64, device=source.device),
        support_bounds=torch.empty(documents, 4, dtype=torch.int64, device=source.device),
        rejection_w_own=torch.empty(documents, dtype=torch.float32, device=source.device),
        rejection_w_sibling=torch.empty(documents, dtype=torch.float32, device=source.device),
        rejection_w_concentration=torch.empty(documents, dtype=torch.float32, device=source.device),
        rejection_budget=torch.empty(documents, dtype=torch.int64, device=source.device),
        rejection_seed=torch.empty(documents, dtype=torch.int64, device=source.device),
        workspace=workspace,
        sampled=sampled,
        completion=torch.cuda.Event(blocking=False),
        reuse=torch.cuda.Event(blocking=False),
        acquired=False,
    )


def open_source(
    *,
    config: object,
    device: torch.device,
    serialization: ImageCoefficientSerialization,
    rejection_configuration: RejectionFamilyConfiguration,
) -> CandidateCorpusSource:
    values = config if isinstance(config, Mapping) else vars(config)
    corpus = open_sparse_haar_candidate_corpus(values["candidate_manifest"])
    if (
        serialization.transform != "haar"
        or not serialization.variable_depth
        or serialization.cells_per_brick != corpus.cells_per_brick
    ):
        raise ValueError("candidate corpus and model serialization disagree")
    epsilon = values["relative_epsilon_schedule"]
    source = CandidateCorpusSource(
        device=device,
        stream=torch.cuda.Stream(device=device),
        corpus=corpus,
        rejection_family=rejection_configuration,
        population_stride=int(values["population_stride"]),
        epsilon_sampling_seed=int(epsilon["sampling_seed"]),
        epsilon_anchor_probability=float(epsilon["anchor_probability"]),
        epsilon_anchors=torch.tensor(
            epsilon["anchors"], dtype=torch.float32, device=device
        ),
        epsilon_minimum_log2=float(torch.tensor(float(epsilon["minimum"])).log2()),
        epsilon_maximum_log2=float(torch.tensor(float(epsilon["maximum"])).log2()),
        analysis_relative_epsilon=float(epsilon["minimum"]),
        initial_row_capacity=int(values["initial_row_capacity"]),
        next_slot=0,
    )
    documents = int(values["document_capacity"])
    source.slots = (_slot(source, documents), _slot(source, documents))
    source.stages = tuple(
        StagedSparseHaarCandidateBatch(index, slot.sample_ids[:0])
        for index, slot in enumerate(source.slots)
    )
    return source


def acquire_batch(source: CandidateCorpusSource, document_count: int):
    index = source.next_slot
    slot = source.slots[index]
    if slot.acquired:
        source.stream.wait_event(slot.reuse)
    if document_count > slot.document_capacity:
        slot.reuse.synchronize()
        slot = _slot(source, document_count)
        slots = list(source.slots)
        slots[index] = slot
        source.slots = tuple(slots)
    slot.acquired = True
    source.next_slot = (index + 1) % len(source.slots)
    staged = source.stages[index]
    staged.sample_ids = slot.sample_ids[:document_count]
    staged.document_count = document_count
    staged.coefficients = None
    staged.reusing_slot = slot.acquired
    return staged


def _document_indices(source: CandidateCorpusSource, ids: torch.Tensor):
    populations = torch.remainder(
        torch.div(ids, source.population_stride, rounding_mode="floor"),
        source.corpus.population_counts.shape[0],
    )
    counts = source.corpus.population_counts.index_select(0, populations)
    local = torch.remainder(torch.remainder(ids, source.population_stride), counts)
    return source.corpus.population_offsets.index_select(0, populations) + local


def _gather_candidate_rows(source, staged, slot, scale_count: int) -> int:
    corpus = source.corpus
    documents = staged.document_count
    indices = _document_indices(source, staged.sample_ids)
    offsets = corpus.document_scale_offsets.index_select(0, indices)[
        :, : scale_count + 1
    ]
    bases = offsets[:, :-1].T.reshape(-1)
    lengths = (offsets[:, 1:] - offsets[:, :-1]).T.reshape(-1)
    total = int(lengths.sum())
    if total > slot.row_capacity:
        raise RuntimeError(
            f"candidate corpus slot requires {total} rows; configured "
            f"capacity is {slot.row_capacity}"
        )
    groups = torch.repeat_interleave(torch.arange(lengths.numel()), lengths)
    starts = torch.cumsum(lengths, 0) - lengths
    local = torch.arange(total) - torch.repeat_interleave(starts, lengths)
    rows = bases.index_select(0, groups) + local
    slot.host_document_ids[:total].copy_(
        torch.repeat_interleave(
            torch.arange(lengths.numel()).remainder(documents), lengths
        )
    )
    torch.index_select(corpus.values, 0, rows, out=slot.host_values[:total])
    torch.index_select(corpus.scale_ids, 0, rows, out=slot.host_scale_ids[:total])
    torch.index_select(corpus.ordinals, 0, rows, out=slot.host_ordinals[:total])
    for source_values, output in (
        (corpus.image_sizes, slot.host_image_sizes),
        (corpus.levels, slot.host_levels),
        (corpus.document_rms, slot.host_rms),
        (corpus.source_kind_ids, slot.host_kind_ids),
        (corpus.source_artifact_ids, slot.host_artifact_ids),
        (corpus.source_parameter_bytes, slot.host_parameter_bytes),
    ):
        torch.index_select(source_values, 0, indices, out=output[:documents])
    return total


def stage_batch(source, staged, maximum_scale_count: int) -> None:
    if maximum_scale_count > source.corpus.scale_count:
        raise ValueError("requested scale depth exceeds persisted candidate stream")
    staged.maximum_scale_count = maximum_scale_count
    slot = source.slots[staged.slot_index]
    total = _gather_candidate_rows(
        source, staged, slot, maximum_scale_count
    )
    count = staged.document_count
    workspace = slot.workspace
    with torch.cuda.device(source.device), torch.cuda.stream(source.stream):
        workspace.status.zero_()
        workspace.required_row_capacity.zero_()
        workspace.required_work_capacity.zero_()
        workspace.candidate_values[:total].copy_(slot.host_values[:total], non_blocking=True)
        workspace.candidate_scale_ids[:total].copy_(slot.host_scale_ids[:total], non_blocking=True)
        workspace.candidate_ordinals[:total].copy_(slot.host_ordinals[:total], non_blocking=True)
        workspace.candidate_document_ids[:total].copy_(
            slot.host_document_ids[:total],
            non_blocking=True,
        )
        workspace.candidate_count.fill_(total)
        slot.image_sizes[:count].copy_(slot.host_image_sizes[:count], non_blocking=True)
        slot.levels[:count].copy_(slot.host_levels[:count], non_blocking=True)
        workspace.document_rms[:count].copy_(slot.host_rms[:count], non_blocking=True)
        slot.kind_ids[:count].copy_(slot.host_kind_ids[:count], non_blocking=True)
        slot.artifact_ids[:count].copy_(slot.host_artifact_ids[:count], non_blocking=True)
        slot.parameter_bytes[:count].copy_(slot.host_parameter_bytes[:count], non_blocking=True)
        slot.device_sample_ids[:count].copy_(staged.sample_ids, non_blocking=True)
        slot.support_bounds[:count, :2].zero_()
        slot.support_bounds[:count, 2:].copy_(slot.image_sizes[:count])
        fill_source_epsilon_schedule(
            slot.device_sample_ids[:count], source.epsilon_anchors,
            slot.relative_epsilon[:count], slot.log_relative_epsilon[:count],
            sampling_seed=source.epsilon_sampling_seed,
            anchor_probability=source.epsilon_anchor_probability,
            minimum_log2=source.epsilon_minimum_log2,
            maximum_log2=source.epsilon_maximum_log2,
        )
        rejection = source.rejection_family
        draws = draw_rejection_operands(
            slot.device_sample_ids[:count],
            sampling_seed=rejection.sampling_seed,
            w_own_bounds=rejection.w_own_bounds,
            w_sibling_deviation_bounds=rejection.w_sibling_deviation_bounds,
            w_concentration_bounds=rejection.w_concentration_bounds,
            budget_bounds=rejection.budget_bounds,
        )
        slot.rejection_w_own[:count].copy_(draws[0])
        slot.rejection_w_sibling[:count].copy_(draws[1])
        slot.rejection_w_concentration[:count].copy_(draws[2])
        slot.rejection_budget[:count].copy_(draws[3])
        slot.rejection_seed[:count].copy_(draws[4])
        geometry = PackedAnalyticFieldGeometry(
            image_sizes=slot.image_sizes[:count], levels=slot.levels[:count],
            relative_epsilon=slot.relative_epsilon[:count],
            analysis_relative_epsilon=slot.analysis_relative_epsilon[:count],
            log_relative_epsilon=slot.log_relative_epsilon[:count],
            support_document_ids=slot.support_documents[:count],
            support_bounds=slot.support_bounds[:count], source_kind_ids=slot.kind_ids[:count],
            source_artifact_ids=slot.artifact_ids[:count],
            source_parameter_bytes=slot.parameter_bytes[:count].reshape(-1),
            source_parameter_offsets=slot.parameter_offsets[:count + 1],
            maximum_scale_count=maximum_scale_count, maximum_morton_bit_count=31,
            maximum_root_row_count=workspace.row_capacity,
            channels=source.corpus.channels, cells_per_brick=source.corpus.cells_per_brick,
        )
        output = bind_sparse_haar_producer_arena(
            geometry, workspace, rejection_w_own=slot.rejection_w_own[:count],
            rejection_w_sibling_deviation=slot.rejection_w_sibling[:count],
            rejection_w_concentration=slot.rejection_w_concentration[:count],
            rejection_budget=slot.rejection_budget[:count],
            rejection_tiebreak_seed=slot.rejection_seed[:count],
            rejection_minimum_threshold_scale=rejection.minimum_threshold_scale,
            rejection_budget_minimum_scale=rejection.budget_minimum_scale,
        )
        stream = SparseHaarZTCInputStream(
            CompiledSparseHaarTransform(_resident_candidates, ()), geometry, output
        )
        ground_truth, _continuation = stream_sparse_haar_ground_truth_ztc(stream, workspace)
        staged.coefficients, _continuation = reject_sparse_coefficients(
            ground_truth,
            compile_ground_truth_epsilon_rejection(
                row_count=workspace.row_capacity, document_count=count,
                scale_count=maximum_scale_count,
                minimum_threshold_scale=rejection.minimum_threshold_scale,
            ),
            slot.sampled,
        )
        slot.host_status.copy_(workspace.status, non_blocking=True)
        slot.host_logical_count.copy_(staged.coefficients.logical_row_count, non_blocking=True)
        slot.completion.record(source.stream)


def retire_batch(source, staged):
    slot = source.slots[staged.slot_index]
    slot.completion.synchronize()
    status = int(slot.host_status)
    if status != 0:
        raise RuntimeError(f"persisted candidate publication failed: status={status}")
    staged.coefficients = compact_sampled_epsilon_publication(
        staged.coefficients, int(slot.host_logical_count)
    )
    return staged.coefficients


def release_batch(source, staged, consumer_stream):
    source.slots[staged.slot_index].reuse.record(consumer_stream)


def statistics(_source, _coefficients, document_row_counts):
    return {"candidate_corpus_rows": document_row_counts}


__all__ = [
    "CandidateCorpusSource", "StagedSparseHaarCandidateBatch", "acquire_batch",
    "open_source", "release_batch", "retire_batch", "stage_batch", "statistics",
]

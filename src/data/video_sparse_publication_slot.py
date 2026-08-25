"""One allocation-free sparse-video coefficient publication leaf."""

from .video_sparse_brick_schedule import select_publication_group_offsets
from .video_sparse_brick_workspace import (
    bind_video_sparse_brick_workspace,
    stage_video_sparse_brick_workspace_out,
)
from .video_sparse_decode import (
    AvcSparsePublicationOutput,
    AvcSparsePublicationWorkspace,
    bind_avc_sparse_publication_scratch,
)
from .video_sparse_prepared_types import (
    VideoSparsePreparedPublication,
    VideoSparsePublicationArena,
    VideoSparsePublicationOperands,
)
from .video_sparse_publication_batch import (
    publish_video_sparse_batch_out,
    stage_video_sparse_publication_operands_out,
)
from .video_sparse_publication_workspace import (
    bind_video_sparse_publication_batch_workspace,
)


def prepare_video_sparse_publication_slot_out(
    arena: VideoSparsePublicationArena,
    operands: VideoSparsePublicationOperands,
) -> VideoSparsePreparedPublication:
    """Fill one physical arena from exact planned relations and publish it."""

    publication_id = operands.publication_id
    begin = int(
        operands.decoding.publication_sample_offsets[publication_id]
    )
    terminal = int(
        operands.decoding.publication_sample_offsets[publication_id + 1]
    )
    documents = terminal - begin
    publication = operands.publication
    sample_ids = publication.sample_ids.narrow(0, begin, documents)
    levels = publication.levels.narrow(0, begin, documents)
    program_rows = publication.program_rows.narrow(0, begin, documents)
    document_packet_ids = publication.document_packet_ids.narrow(
        0, begin, documents
    )
    sampled_packet_ids = publication.sampled_packet_ids.narrow(
        0, begin, documents
    )
    work_count = int(
        operands.brick_schedule.publication_work_counts[publication_id]
    )
    row_capacity = int(
        operands.decoding.publication_properties.coefficient_counts[
            publication_id
        ]
    )
    group_offsets = select_publication_group_offsets(
        operands.brick_schedule, publication_id
    )
    media_id = operands.resident.plan.media_id
    image_height = int(operands.corpus.image_sizes[media_id, 0])
    image_width = int(operands.corpus.image_sizes[media_id, 1])
    bricks = bind_video_sparse_brick_workspace(
        arena.batch.bricks,
        operands.program.samples.demand,
        document_count=documents,
        scale_count=operands.scale_count,
        work_count=work_count,
    )
    stage_video_sparse_brick_workspace_out(
        bricks,
        sample_ids=sample_ids,
        levels=levels,
        group_offsets=group_offsets,
        document_packet_ids=document_packet_ids,
        image_height=image_height,
        image_width=image_width,
        scale_count=operands.scale_count,
    )
    batch = bind_video_sparse_publication_batch_workspace(
        arena.batch,
        bricks,
        row_capacity=row_capacity,
    )
    stage_video_sparse_publication_operands_out(
        batch,
        sampled_packet_ids=sampled_packet_ids,
        program_rows=program_rows,
        program_color_transforms=operands.program.color.transforms,
        image_height=image_height,
        image_width=image_width,
        media_id=media_id,
        artifact_id=operands.corpus.records[media_id].artifact_id,
        epsilon_anchors=operands.epsilon_anchors,
        epsilon_sampling_seed=operands.epsilon_sampling_seed,
        epsilon_anchor_probability=operands.epsilon_anchor_probability,
        epsilon_minimum_log2=operands.epsilon_minimum_log2,
        epsilon_maximum_log2=operands.epsilon_maximum_log2,
        rejection_w_own=publication.rejection_w_own.narrow(
            0, begin, documents
        ),
        rejection_w_sibling_deviation=(
            publication.rejection_w_sibling_deviation.narrow(
                0, begin, documents
            )
        ),
        rejection_w_concentration=(
            publication.rejection_w_concentration.narrow(
                0, begin, documents
            )
        ),
        rejection_budget=publication.rejection_budget.narrow(
            0, begin, documents
        ),
        rejection_tiebreak_seed=(
            publication.rejection_tiebreak_seed.narrow(
                0, begin, documents
            )
        ),
    )
    execution = AvcSparsePublicationWorkspace(
        scratch=bind_avc_sparse_publication_scratch(
            arena.execution.scratch, bricks
        ),
        output=AvcSparsePublicationOutput(
            publication=batch.publication,
            haar=arena.execution.output.haar,
            rejection=arena.execution.output.rejection,
            rejection_arena=arena.execution.output.rejection_arena,
        ),
    )
    return VideoSparsePreparedPublication(
        publication_id=publication_id,
        arena=arena,
        batch=batch,
        execution=execution,
        result=publish_video_sparse_batch_out(
            operands.resident,
            operands.program,
            batch,
            execution,
        ),
    )


__all__ = ["prepare_video_sparse_publication_slot_out"]

"""One allocation-free sparse-video coefficient publication leaf."""

from .video_sparse_brick_selection import select_video_sparse_brick_operands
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
    plan = operands.plan
    (
        publication,
        group_offsets,
        work_count,
        row_capacity,
        documents,
        _program_slot,
        media_id,
        image_height,
        image_width,
    ) = select_video_sparse_brick_operands(
        plan,
        operands.corpus,
        publication_id,
    )
    bricks = bind_video_sparse_brick_workspace(
        arena.batch.bricks,
        document_count=documents,
        scale_count=operands.scale_count,
        work_count=work_count,
    )
    stage_video_sparse_brick_workspace_out(
        bricks,
        sample_ids=publication.sample_ids,
        levels=publication.levels,
        group_offsets=group_offsets,
        document_packet_ids=publication.document_packet_ids,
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
        sampled_packet_ids=publication.sampled_packet_ids,
        image_height=image_height,
        image_width=image_width,
        media_id=media_id,
        artifact_id=operands.corpus.records[media_id].artifact_id,
        epsilon_anchors=operands.epsilon_anchors,
        epsilon_sampling_seed=operands.epsilon_sampling_seed,
        epsilon_anchor_probability=operands.epsilon_anchor_probability,
        epsilon_minimum_log2=operands.epsilon_minimum_log2,
        epsilon_maximum_log2=operands.epsilon_maximum_log2,
        rejection_w_own=publication.rejection_w_own,
        rejection_w_sibling_deviation=(
            publication.rejection_w_sibling_deviation
        ),
        rejection_w_concentration=publication.rejection_w_concentration,
        rejection_budget=publication.rejection_budget,
        rejection_tiebreak_seed=publication.rejection_tiebreak_seed,
    )
    execution = AvcSparsePublicationWorkspace(
        color=arena.execution.color,
        scratch=bind_avc_sparse_publication_scratch(
            arena.execution.scratch, bricks
        ),
        output=AvcSparsePublicationOutput(
            geometry=batch.geometry,
            coefficients=batch.coefficients,
            document_count=bricks.active_document_count,
            active_scale_count=bricks.active_scale_count,
            work_group_ids=bricks.program.work.group_ids,
            work_local_units=bricks.program.work.local_units,
            work_group_offsets=bricks.program.work.group_offsets,
            haar=arena.execution.output.haar,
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

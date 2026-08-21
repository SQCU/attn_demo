"""One retained sparse-video coefficient publication leaf."""

from .video_decode_compiler import select_video_publication_batch
from .video_sparse_decode import bind_avc_sparse_publication_workspace
from .video_sparse_prepared_types import (
    VideoSparsePreparedPublication,
    VideoSparsePublicationProgramOperands,
)
from .video_sparse_publication_batch import (
    publish_video_sparse_batch_out,
    stage_video_sparse_publication_operands_out,
)
from .video_sparse_publication_workspace import (
    allocate_video_sparse_publication_batch_workspace,
    allocate_video_sparse_publication_output,
)


def prepare_video_sparse_publication_slot(
    local_publication: int,
    prior: VideoSparsePreparedPublication | None,
    operands: VideoSparsePublicationProgramOperands,
) -> VideoSparsePreparedPublication:
    """Fill one borrowed output slot and publish its counted coefficients."""

    publication_id = operands.first_publication + local_publication
    sample_rows = select_video_publication_batch(
        operands.decoding, publication_id
    )
    program_rows = operands.decoding.sample_program_rows[sample_rows]
    batch = (
        allocate_video_sparse_publication_batch_workspace(
            operands.resident.program.decoded.topology.macroblocks,
            query=operands.query,
            coefficient_budget=operands.coefficient_budget,
            scale_count=operands.scale_count,
            maximum_morton_bit_count=operands.maximum_morton_bit_count,
            target_coarsest_dimension=operands.target_coarsest_dimension,
            cells_per_brick=operands.cells_per_brick,
            rejection_minimum_threshold_scale=(
                operands.rejection.minimum_threshold_scale
            ),
            rejection_budget_minimum_scale=(
                operands.rejection.budget_minimum_scale
            ),
        )
        if prior is None
        else prior.batch
    )
    stage_video_sparse_publication_operands_out(
        batch,
        sample_ids=operands.scheduled_sample_ids[sample_rows],
        document_packet_ids=(
            operands.resident.plan.document_packet_ids[program_rows]
        ),
        sampled_packet_ids=(
            operands.resident.plan.demand.sampled_packet_ids[program_rows]
        ),
        image_height=int(
            operands.corpus.image_sizes[operands.resident.plan.media_id, 0]
        ),
        image_width=int(
            operands.corpus.image_sizes[operands.resident.plan.media_id, 1]
        ),
        media_id=operands.resident.plan.media_id,
        artifact_id=(
            operands.corpus.records[operands.resident.plan.media_id].artifact_id
        ),
        epsilon_anchors=operands.epsilon_anchors,
        epsilon_sampling_seed=operands.epsilon_sampling_seed,
        epsilon_anchor_probability=operands.epsilon_anchor_probability,
        epsilon_minimum_log2=operands.epsilon_minimum_log2,
        epsilon_maximum_log2=operands.epsilon_maximum_log2,
        rejection=operands.rejection,
    )
    execution = (
        bind_avc_sparse_publication_workspace(
            operands.scratch,
            allocate_video_sparse_publication_output(
                batch,
                rejection_minimum_threshold_scale=(
                    operands.rejection.minimum_threshold_scale
                ),
            ),
        )
        if prior is None
        else prior.execution
    )
    return VideoSparsePreparedPublication(
        batch=batch,
        execution=execution,
        result=publish_video_sparse_batch_out(
            operands.resident,
            operands.sample.samples,
            batch,
            execution,
            topology_macroblocks_per_packet=operands.topology_width,
        ),
    )


__all__ = ["prepare_video_sparse_publication_slot"]

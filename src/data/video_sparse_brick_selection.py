"""Project one compiled publication into compact coefficient-brick operands."""

from __future__ import annotations

import torch

from .video_source_plan import DirectVideoSourcePlan
from .video_sparse_corpus import DirectVideoCorpus
from .video_sparse_brick_schedule import select_publication_group_offsets


def select_video_sparse_brick_operands(
    plan: DirectVideoSourcePlan,
    corpus: DirectVideoCorpus,
    publication_id: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    int,
    int,
    int,
    int,
]:
    """Return only planned tensor views and scalar geometry for one issue."""

    begin = int(plan.decoding.publication_sample_offsets[publication_id])
    terminal = int(
        plan.decoding.publication_sample_offsets[publication_id + 1]
    )
    documents = terminal - begin
    program_slot = int(
        plan.decoding.publication_program_slot_ids[publication_id]
    )
    media_id = plan.resident_groups[program_slot].media_id
    publication = plan.publication
    return (
        publication.sample_ids.narrow(0, begin, documents),
        publication.levels.narrow(0, begin, documents),
        publication.document_packet_ids.narrow(0, begin, documents),
        select_publication_group_offsets(plan.bricks, publication_id),
        int(plan.bricks.publication_work_counts[publication_id]),
        documents,
        program_slot,
        int(corpus.image_sizes[media_id, 0]),
        int(corpus.image_sizes[media_id, 1]),
    )


__all__ = ["select_video_sparse_brick_operands"]
